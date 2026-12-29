// tests/engine/qwen4exp_storage_test.cpp —— 批4：真实存储读取器 + VD01 同步按需读真执行
// 反例套件（qwen4exp_storage_selftest）。
//
// 权威依据：v2/architecture.md §5（段地址/段长/校验值）、§6.1（R_inflight 与逐槽位
// 预留同口径）、§9.1（同步按需读：无槽位/无缓存，执行线程自己读工作集→提交→等完成→
// 还临时缓冲）、§10（同内核/同序/只读专家→逐位一致）、§11（读错七类/可重试一次/
// 损坏不重试/首差定位）。
//
// 覆盖：
//   A. 读取器：小文件逐段对独立 CPU 参照（ifstream 重读）；F_NOCACHE 绕页缓存；
//      越界/截断/异常对齐/校验错；七类注入 + 重试语义（可重试最多一次、损坏不重试）；
//      在途记账（inflight/peak）；SHA-256 与首差字节辅助。
//   B. VD01 同步按需读真执行：与全内存 moe_experts 逐位对照（含乱序/重复专家）；
//      工作集可 > top-k（层并集 4 专家、top-k=2）；失败不进缓存/不污染（临时缓冲全
//      归还、池回基线、修好后重读逐位一致）；首差定位到层/专家/字节（错误消息）；
//      读错注入（中断重试成功 / 短读两次失败）；R_inflight 峰值 == 层工作集 == 逐
//      槽位预留口径 (unique×b_l)。
//   C. runFfnBlock 路径选择矩阵：off→全内存；overmem+显式同步→SyncRead；overmem+
//      槽位可用→SlotDispatch；overmem+槽位/预取不可用→SyncRead（回退终点）。
//   D. 批3 评审③：slots(2) < 唯一路由专家数(4) 的 moe 级「驱逐→重读→逐位一致」
//      （storage 槽位重读 + 分波）；二次调用再驱逐重读；驱逐/重读计数可核。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "qwen4exp_moe.hpp"
#include "qwen4exp_prefetch_async.hpp"
#include "qwen4exp_storage.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "exit_codes.h"
#include "pipeline.hpp"
#include "queue.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using engine::MoeCode;
using engine::MoeExpertPathStats;
using engine::MoeExpertSlotGeom;
using engine::MoeStatus;
using engine::OverMemExpertGeom;
using engine::OverMemExpertPath;
using engine::OverMemStorage;
using engine::StorageErrorKind;
using engine::StorageReadRequest;
using engine::StorageReadResult;
using engine::StorageReader;
using engine::StorageShardInfo;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail = "") {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_storage_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_storage_selftest] FAIL %s: %s\n", name.c_str(),
                    detail.c_str());
    }
    std::fflush(stdout);
}

std::uint32_t bits(float v) {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

std::string hex(std::uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return std::string(buf);
}

std::string tempDir(const char* tag) {
    const std::string d = "/tmp/qwen4exp_storage_selftest-" + std::string(tag) + "-" +
                          std::to_string(static_cast<long>(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(d, ec);
    std::filesystem::create_directories(d, ec);
    return d;
}

std::vector<std::uint8_t> patternBytes(std::uint64_t n, std::uint64_t seed) {
    std::vector<std::uint8_t> v(static_cast<std::size_t>(n));
    for (std::uint64_t i = 0; i < n; ++i) {
        v[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(((i + seed) * 131 + 7) & 0xFFu);
    }
    return v;
}

bool writeFile(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(ofs);
}

bool readFileRange(const std::string& path, std::uint64_t off, std::uint64_t len,
                   std::vector<std::uint8_t>* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    out->assign(static_cast<std::size_t>(len), 0);
    in.read(reinterpret_cast<char*>(out->data()), static_cast<std::streamsize>(len));
    return in.gcount() == static_cast<std::streamsize>(len);
}

bool pokeByte(const std::string& path, std::uint64_t off, std::uint8_t value) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) return false;
    f.seekp(static_cast<std::streamoff>(off), std::ios::beg);
    f.put(static_cast<char>(value));
    return static_cast<bool>(f);
}

// ---------------------------------------------------------------------------
// A. 读取器
// ---------------------------------------------------------------------------

void test_reader_small_file_vs_cpu_reference() {
    const std::string dir = tempDir("reader-ref");
    const std::string path = dir + "/shard.bin";
    const std::vector<std::uint8_t> data = patternBytes(64 * 1024, 3);
    if (!writeFile(path, data)) {
        report("reader_small_file_vs_cpu_reference", false, "写临时文件失败");
        return;
    }
    StorageReader rd;
    StorageShardInfo info;
    info.path = path;
    info.expected_file_size = data.size();
    info.header_end = 0;
    info.alignment = 32;
    std::string err;
    const bool opened = rd.openShard(0, info, &err);
    const bool nocache = rd.nocacheEnabled(0);
    // 多个不同偏移/长度的段逐段读取，对比独立 CPU 参照（ifstream 重读整段）。
    const std::pair<std::uint64_t, std::uint64_t> segs[] = {
        {0, 144}, {144, 1152}, {4096, 4096}, {32768, 12345}, {65536 - 144, 144}};
    bool ok = opened && nocache;
    std::string why;
    for (const auto& sg : segs) {
        if (!ok) break;
        std::vector<std::uint8_t> got(static_cast<std::size_t>(sg.second), 0);
        StorageReadRequest req;
        req.shard_id = 0;
        req.offset = sg.first;
        req.length = sg.second;
        req.layer = 1;
        req.expert = 2;
        req.seg = 3;
        const std::uint8_t* expect_hash = nullptr;
        std::vector<std::uint8_t> wantHash;
        if (!readFileRange(path, sg.first, sg.second, &wantHash)) {
            ok = false;
            why = "CPU 参照读失败";
            break;
        }
        const auto h = engine::storageSha256(wantHash.data(), wantHash.size());
        expect_hash = h.data();
        req.expected_sha256 = expect_hash;
        const StorageReadResult res = rd.readSegment(req, got.data());
        if (!res.ok() || res.attempts != 1 || res.retried) {
            ok = false;
            why = "读失败 " + res.message;
            break;
        }
        if (got != wantHash) {
            ok = false;
            why = "字节与 CPU 参照不一致 off=" + std::to_string(sg.first);
            break;
        }
    }
    // 只读性：原文件字节未被改写；在途归零、峰值 = length（默认记账）。
    std::vector<std::uint8_t> back;
    const bool unchanged = readFileRange(path, 0, data.size(), &back) && back == data;
    const bool stOk = rd.inflightBytes() == 0 && rd.peakInflightBytes() >= 12345 &&
                      rd.totalReads() == 5 && rd.totalRetries() == 0;
    rd.closeAll();
    report("reader_small_file_vs_cpu_reference", ok && unchanged && stOk,
           why.empty() ? (stOk ? "" : "在途记账/只读性异常") : why);
}

void test_reader_boundary_and_alignment() {
    const std::string dir = tempDir("reader-bounds");
    const std::string path = dir + "/shard.bin";
    const std::vector<std::uint8_t> data = patternBytes(4096, 1);
    if (!writeFile(path, data)) {
        report("reader_boundary_and_alignment", false, "写文件失败");
        return;
    }
    StorageReader rd;
    StorageShardInfo info;
    info.path = path;
    info.expected_file_size = data.size();
    info.alignment = 32;
    std::string err;
    bool ok = rd.openShard(0, info, &err);
    std::vector<std::uint8_t> buf(4096, 0);
    // 越界：offset+length > file size → OutOfRange，不重试。
    StorageReadRequest req;
    req.shard_id = 0;
    req.offset = 4000;
    req.length = 200;
    StorageReadResult r = rd.readSegment(req, buf.data());
    ok = ok && r.kind == StorageErrorKind::OutOfRange && r.attempts == 1 && !r.retried;
    // 溢出：offset + length 回绕 → OutOfRange。
    req.offset = ~static_cast<std::uint64_t>(0) - 10;
    req.length = 100;
    r = rd.readSegment(req, buf.data());
    ok = ok && r.kind == StorageErrorKind::OutOfRange && r.attempts == 1;
    // 异常对齐：length % row_stride != 0 → Misaligned，不重试。
    req.offset = 0;
    req.length = 100;
    req.row_stride = 144;
    r = rd.readSegment(req, buf.data());
    ok = ok && r.kind == StorageErrorKind::Misaligned && r.attempts == 1 && !r.retried;
    // 零长 → Misaligned。
    req.length = 0;
    req.row_stride = 0;
    r = rd.readSegment(req, buf.data());
    ok = ok && r.kind == StorageErrorKind::Misaligned;
    // 未打开分片 → OutOfRange（确定性拒绝，不碰 I/O）。
    req.shard_id = 7;
    req.length = 16;
    r = rd.readSegment(req, buf.data());
    ok = ok && r.kind == StorageErrorKind::OutOfRange && r.attempts == 0;
    report("reader_boundary_and_alignment", ok, ok ? "" : "越界/溢出/对齐拒绝不符预期");
}

void test_reader_truncated_and_open_errors() {
    const std::string dir = tempDir("reader-trunc");
    const std::string path = dir + "/shard.bin";
    const std::vector<std::uint8_t> data = patternBytes(1024, 2);
    if (!writeFile(path, data)) {
        report("reader_truncated_and_open_errors", false, "写文件失败");
        return;
    }
    StorageReader rd;
    StorageShardInfo info;
    info.path = path;
    info.expected_file_size = 2048;  // 声明 2048 > 实际 1024 → 截断
    info.alignment = 32;
    std::string err;
    const bool opened = rd.openShard(0, info, &err);
    std::vector<std::uint8_t> buf(64, 0);
    StorageReadRequest req;
    req.shard_id = 0;
    req.offset = 0;
    req.length = 64;
    const StorageReadResult r = rd.readSegment(req, buf.data());
    const bool trunc = opened && r.kind == StorageErrorKind::Truncated && r.attempts == 1 &&
                       !r.retried && !r.retryable;
    // 不存在的文件 → openShard 失败给出原因。
    StorageReader rd2;
    StorageShardInfo bad;
    bad.path = dir + "/missing.bin";
    std::string err2;
    const bool missing = !rd2.openShard(0, bad, &err2) && !err2.empty();
    report("reader_truncated_and_open_errors", trunc && missing,
           !trunc ? "截断未按 Truncated 拒绝" : "缺文件未拒");
}

void test_reader_checksum_mismatch_first_diff_no_retry() {
    const std::string dir = tempDir("reader-cksum");
    const std::string path = dir + "/shard.bin";
    std::vector<std::uint8_t> data = patternBytes(8192, 5);
    if (!writeFile(path, data)) {
        report("reader_checksum_mismatch_first_diff_no_retry", false, "写文件失败");
        return;
    }
    const std::uint64_t off = 1024;
    const std::uint64_t len = 1152;
    std::vector<std::uint8_t> reference(data.begin() + off, data.begin() + off + len);
    const auto exp = engine::storageSha256(reference.data(), reference.size());
    // 篡改文件中段内第 37 字节。
    const std::uint64_t diff_idx = 37;
    const std::uint8_t orig = data[off + diff_idx];
    data[off + diff_idx] = static_cast<std::uint8_t>(orig ^ 0x5A);
    if (!writeFile(path, data)) {
        report("reader_checksum_mismatch_first_diff_no_retry", false, "改写文件失败");
        return;
    }
    StorageReader rd;
    StorageShardInfo info;
    info.path = path;
    info.expected_file_size = data.size();
    info.alignment = 32;
    std::string err;
    rd.openShard(0, info, &err);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(len), 0);
    StorageReadRequest req;
    req.shard_id = 0;
    req.offset = off;
    req.length = len;
    req.expected_sha256 = exp.data();
    req.reference = reference.data();
    req.layer = 3;
    req.expert = 11;
    req.seg = 2;
    const StorageReadResult r = rd.readSegment(req, buf.data());
    bool ok = r.kind == StorageErrorKind::ChecksumMismatch && r.attempts == 1 &&
              !r.retried && !r.retryable && engine::storageErrorCorrupt(r.kind);
    ok = ok && r.first_diff_byte == diff_idx;
    ok = ok && r.message.find("CHECKSUM_MISMATCH") != std::string::npos &&
         r.message.find("layer=3") != std::string::npos &&
         r.message.find("expert=11") != std::string::npos &&
         r.message.find("seg=2") != std::string::npos &&
         r.message.find("offset=1024") != std::string::npos &&
         r.message.find("first_diff_byte=37") != std::string::npos;
    // 首差字节绝对地址 = offset + first_diff_byte。
    const std::uint64_t abs_first_diff = r.offset + r.first_diff_byte;
    ok = ok && abs_first_diff == off + diff_idx;
    report("reader_checksum_mismatch_first_diff_no_retry", ok,
           ok ? "" : "校验错未拒/重试了/首差定位不符: " + r.message);
}

void test_reader_error_kinds_injected_and_retry() {
    const std::string dir = tempDir("reader-faults");
    const std::string path = dir + "/shard.bin";
    const std::vector<std::uint8_t> data = patternBytes(4096, 7);
    if (!writeFile(path, data)) {
        report("reader_error_kinds_injected_and_retry", false, "写文件失败");
        return;
    }
    StorageReader rd;
    StorageShardInfo info;
    info.path = path;
    info.expected_file_size = data.size();
    info.alignment = 32;
    std::string err;
    rd.openShard(0, info, &err);
    std::vector<std::uint8_t> buf(1024, 0);
    auto mkReq = [&](std::uint64_t off, std::uint64_t len) {
        StorageReadRequest req;
        req.shard_id = 0;
        req.offset = off;
        req.length = len;
        req.layer = 2;
        req.expert = 5;
        req.seg = 1;
        return req;
    };
    bool ok = true;
    std::string why;
    auto expectKind = [&](const char* nm, StorageErrorKind inject, bool retryable, uint32_t times,
                          StorageErrorKind finalKind, uint32_t attempts, bool retried,
                          bool success) -> bool {
        rd.clearFaultsForTest();
        StorageReader::Fault f;
        f.shard_id = 0;
        f.offset = 144;
        f.length = 288;
        f.kind = inject;
        f.retryable = retryable;
        f.times = times;
        rd.injectFaultForTest(f);
        const StorageReadResult r = rd.readSegment(mkReq(144, 288), buf.data());
        const bool good = r.kind == finalKind && r.attempts == attempts && r.retried == retried &&
                          r.ok() == success;
        if (!good) {
            why = std::string(nm) + " kind=" + engine::to_string(r.kind) + " attempts=" +
                  std::to_string(r.attempts) + " retried=" + std::to_string(r.retried);
        }
        return good;
    };
    // 中断（可重试，一次）：第一次中断 → 重读一次成功。
    ok = ok && expectKind("interrupt-retryable-once", StorageErrorKind::Interrupted, true, 1,
                          StorageErrorKind::Ok, 2, true, true);
    // 中断（两次）：重读一次仍失败 → 终态 Interrupted，attempts=2（最多再试一次）。
    ok = ok && expectKind("interrupt-twice-fails", StorageErrorKind::Interrupted, true, 2,
                          StorageErrorKind::Interrupted, 2, true, false);
    // 中断（不可重试）：直接失败，不重读。
    ok = ok && expectKind("interrupt-nonretryable", StorageErrorKind::Interrupted, false, 1,
                          StorageErrorKind::Interrupted, 1, false, false);
    // 短读（一次）：重读一次成功。
    ok = ok && expectKind("short-read-retry-once", StorageErrorKind::ShortRead, true, 1,
                          StorageErrorKind::Ok, 2, true, true);
    // 短读（两次）：失败，attempts=2。
    ok = ok && expectKind("short-read-twice-fails", StorageErrorKind::ShortRead, true, 2,
                          StorageErrorKind::ShortRead, 2, true, false);
    // 校验错：损坏不重试（attempts=1）。
    ok = ok && expectKind("checksum-no-retry", StorageErrorKind::ChecksumMismatch, true, 2,
                          StorageErrorKind::ChecksumMismatch, 1, false, false);
    // EOF / 越界 / 异常对齐 / 截断：不重试。
    ok = ok && expectKind("eof-no-retry", StorageErrorKind::Eof, true, 2, StorageErrorKind::Eof,
                          1, false, false);
    ok = ok && expectKind("out-of-range-no-retry", StorageErrorKind::OutOfRange, true, 2,
                          StorageErrorKind::OutOfRange, 1, false, false);
    ok = ok && expectKind("misaligned-no-retry", StorageErrorKind::Misaligned, true, 2,
                          StorageErrorKind::Misaligned, 1, false, false);
    ok = ok && expectKind("truncated-no-retry", StorageErrorKind::Truncated, true, 2,
                          StorageErrorKind::Truncated, 1, false, false);
    // 重试耗尽后清理干净：in-flight 归零。
    ok = ok && rd.inflightBytes() == 0;
    rd.clearFaultsForTest();
    report("reader_error_kinds_injected_and_retry", ok, ok ? "" : why);
}

void test_reader_inflight_accounting() {
    const std::string dir = tempDir("reader-inflight");
    const std::string path = dir + "/shard.bin";
    const std::vector<std::uint8_t> data = patternBytes(8192, 9);
    if (!writeFile(path, data)) {
        report("reader_inflight_accounting", false, "写文件失败");
        return;
    }
    StorageReader rd;
    StorageShardInfo info;
    info.path = path;
    info.expected_file_size = data.size();
    info.alignment = 32;
    std::string err;
    rd.openShard(0, info, &err);
    rd.resetTransferCounters();
    std::vector<std::uint8_t> buf(4096, 0);
    StorageReadRequest req;
    req.shard_id = 0;
    req.offset = 0;
    req.length = 1152;
    req.account_bytes = 1184;  // 对齐后缓冲字节（与逐槽位预留同口径）
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
        const StorageReadResult r = rd.readSegment(req, buf.data());
        ok = ok && r.ok() && rd.inflightBytes() == 0;
    }
    ok = ok && rd.peakInflightBytes() == 1184;
    // 工作集预留/归还（同步路径：hold 整块 unique×b_l）。
    rd.holdInflightBytes(3552);
    ok = ok && rd.inflightBytes() == 3552 && rd.peakInflightBytes() == 3552;
    rd.releaseInflightBytes(3552);
    ok = ok && rd.inflightBytes() == 0 && rd.peakInflightBytes() == 3552;
    report("reader_inflight_accounting", ok,
           ok ? "" : "inflight/peak 记账不符（peak=" + std::to_string(rd.peakInflightBytes()) + "）");
}

void test_sha256_helpers() {
    // FIPS 180-4 已知向量：SHA-256("abc")。
    const char* s = "abc";
    const std::string h = engine::storageSha256Hex(s, 3);
    const bool sha_ok = h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const std::uint8_t a[4] = {1, 2, 3, 4};
    const std::uint8_t b[4] = {1, 2, 9, 4};
    const bool diff_ok = engine::storageFirstDiffByte(a, b, 4) == 2 &&
                         engine::storageFirstDiffByte(a, a, 4) == 4;
    report("sha256_and_first_diff_helpers", sha_ok && diff_ok,
           !sha_ok ? "SHA-256 已知向量不符: " + h : "首差辅助不符");
}

// ---------------------------------------------------------------------------
// B. 同步按需读真执行（合成 Q4_K 夹具：与 moe_experts 全内存路径逐位对照）
// ---------------------------------------------------------------------------

std::uint32_t q4kRowStride(std::uint32_t in_dim) { return ((in_dim + 255u) / 256u) * 144u; }
std::uint32_t q8RowStride(std::uint32_t in_dim) { return ((in_dim + 31u) / 32u) * 34u; }

template <typename QFn>
std::vector<std::uint8_t> makeQ4K3D(std::uint32_t in_dim, std::uint32_t out_dim,
                                    std::uint32_t n_expert, QFn qv) {
    const std::uint32_t stride = q4kRowStride(in_dim);
    const std::uint32_t blocks = (in_dim + 255u) / 256u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n_expert) * out_dim * stride, 0u);
    for (std::uint32_t e = 0; e < n_expert; ++e) {
        for (std::uint32_t r = 0; r < out_dim; ++r) {
            std::uint8_t* row = buf.data() + (static_cast<std::size_t>(e) * out_dim + r) * stride;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                std::uint8_t* blk = row + static_cast<std::size_t>(b) * 144u;
                blk[0] = 0x00;
                blk[1] = 0x3C;
                blk[2] = 0x00;
                blk[3] = 0x00;
                for (std::uint32_t j = 0; j < 4u; ++j) {
                    blk[4u + j] = 1u;
                    blk[12u + j] = 1u;
                }
                for (std::uint32_t i = 0; i < 256u; ++i) {
                    const std::uint32_t col = b * 256u + i;
                    if (col >= in_dim) break;
                    const std::uint32_t q = static_cast<std::uint32_t>(qv(e, r, col)) & 0xFu;
                    if (q == 0u) continue;
                    const std::uint32_t g = i / 64u;
                    const std::uint32_t k = i % 64u;
                    std::uint8_t& byte = blk[16u + g * 32u + (k % 32u)];
                    byte = static_cast<std::uint8_t>(byte | ((k < 32u) ? q : (q << 4)));
                }
            }
        }
    }
    return buf;
}

template <typename QFn>
std::vector<std::uint8_t> makeQ8_0Matrix(std::uint32_t in_dim, std::uint32_t rows, QFn qv) {
    const std::uint32_t stride = q8RowStride(in_dim);
    const std::uint32_t blocks = (in_dim + 31u) / 32u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(rows) * stride, 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::uint8_t* row = buf.data() + static_cast<std::size_t>(r) * stride;
        for (std::uint32_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34u;
            blk[0] = 0x00;
            blk[1] = 0x3C;
            for (std::uint32_t j = 0; j < 32u; ++j) {
                const std::uint32_t col = b * 32u + j;
                if (col >= in_dim) break;
                const int q = static_cast<int>(qv(r, col));
                blk[2u + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }
    return buf;
}

struct FixtureWeights {
    std::uint32_t n_embd = 8, ff = 8, n_expert = 4;
    std::vector<std::uint8_t> gate, up, down;
    std::vector<std::uint8_t> sh_gate, sh_up, sh_down;
    std::vector<float> sh_gate_inp;
};

FixtureWeights buildWeights() {
    FixtureWeights w;
    auto gateQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 3u + r * 5u + i * 7u) % 4u);
    };
    auto upQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 5u + r * 3u + i * 11u + 1u) % 4u);
    };
    auto downQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 7u + r * 2u + i * 3u + 2u) % 4u);
    };
    w.gate = makeQ4K3D(w.n_embd, w.ff, w.n_expert, gateQ);
    w.up = makeQ4K3D(w.n_embd, w.ff, w.n_expert, upQ);
    w.down = makeQ4K3D(w.ff, w.n_embd, w.n_expert, downQ);
    w.sh_gate = makeQ8_0Matrix(w.n_embd, w.ff, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 3u + i * 5u + 1u) % 4u);
    });
    w.sh_up = makeQ8_0Matrix(w.n_embd, w.ff, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 2u + i * 7u + 2u) % 4u);
    });
    w.sh_down = makeQ8_0Matrix(w.ff, w.n_embd, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 5u + i * 3u + 1u) % 4u);
    });
    w.sh_gate_inp.assign(w.n_embd, 0.0f);
    for (std::uint32_t i = 0; i < w.n_embd; ++i) {
        w.sh_gate_inp[i] = static_cast<float>(static_cast<int>((i * 3u + 1u) % 3u) - 1);
    }
    return w;
}

struct StorageFixture {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::QueueSet queues;
    rt::PipelineCache cache;
    std::string dir;
    std::string shard_path;
    std::uint64_t slice_bytes = 0;   // 单专家单段字节（n_embd=ff=8 → 1152）
    std::uint64_t file_size = 0;
    std::uint64_t tensor_off[3] = {0, 8192, 16384};
    OverMemStorage storage;
    FixtureWeights w;

    StorageFixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue("q08.storage.selftest");
    }
};

bool setupStorageFixture(StorageFixture* fx, std::string* why) {
    if (!fx->device.available()) {
        *why = "设备不可用";
        return false;
    }
    fx->dir = tempDir("sync");
    fx->shard_path = fx->dir + "/shard.bin";
    fx->w = buildWeights();
    const std::uint32_t stride = q4kRowStride(fx->w.n_embd);
    fx->slice_bytes = static_cast<std::uint64_t>(fx->w.ff) * stride;  // 1152
    fx->file_size = fx->tensor_off[2] + fx->w.down.size();
    std::vector<std::uint8_t> file(static_cast<std::size_t>(fx->file_size), 0);
    std::memcpy(file.data() + fx->tensor_off[0], fx->w.gate.data(), fx->w.gate.size());
    std::memcpy(file.data() + fx->tensor_off[1], fx->w.up.data(), fx->w.up.size());
    std::memcpy(file.data() + fx->tensor_off[2], fx->w.down.data(), fx->w.down.size());
    if (!writeFile(fx->shard_path, file)) {
        *why = "写分片失败";
        return false;
    }
    StorageShardInfo info;
    info.path = fx->shard_path;
    info.expected_file_size = fx->file_size;
    info.header_end = 0;
    info.alignment = 32;
    info.data_base = 0;
    std::string err;
    if (!fx->storage.openShard(0, info, &err)) {
        *why = "openShard 失败: " + err;
        return false;
    }
    if (!fx->storage.setExpertCount(fx->w.n_expert)) {
        *why = "setExpertCount 失败";
        return false;
    }
    for (int seg = 0; seg < 3; ++seg) {
        OverMemExpertGeom g;
        g.shard_index = 0;
        g.header_end = 0;
        g.alignment = 32;
        g.file_size = fx->file_size;
        g.data_base = 0;
        g.tensor_offset = fx->tensor_off[seg];
        g.seg_bytes = fx->slice_bytes;
        g.seg_alloc_bytes = (fx->slice_bytes + 31u) / 32u * 32u;
        g.row_stride = 144;  // 1152 % 144 == 0
        g.valid = true;
        if (!fx->storage.setLayerGeom(0, seg, g, &err)) {
            *why = "setLayerGeom 失败: " + err;
            return false;
        }
    }
    if (!fx->storage.buildChecksumTable(1, fx->w.n_expert, &err)) {
        *why = "buildChecksumTable 失败: " + err;
        return false;
    }
    return true;
}

bool allocRaw(rt::BufferPool& pool, rt::Bytes bytes, rt::BufferId& id, void*& host,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, host, outBytes, "q08.storage.selftest");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败";
        return false;
    }
    return true;
}

bool allocBytesCopy(rt::BufferPool& pool, const std::vector<std::uint8_t>& data, rt::BufferId& id,
                    void*& host, std::string& err) {
    if (!allocRaw(pool, static_cast<rt::Bytes>(data.size()), id, host, err)) return false;
    if (!data.empty()) std::memcpy(host, data.data(), data.size());
    return true;
}

bool allocFloatsCopy(rt::BufferPool& pool, const std::vector<float>& data, rt::BufferId& id,
                     float*& host, std::string& err) {
    void* ptr = nullptr;
    if (!allocRaw(pool, static_cast<rt::Bytes>(data.size() * sizeof(float)), id, ptr, err)) {
        return false;
    }
    if (!data.empty()) std::memcpy(ptr, data.data(), data.size() * sizeof(float));
    host = static_cast<float*>(ptr);
    return true;
}

// 全内存路径（moe_experts）参照输出：返回 ffn_out 的位模式（float 列表）。
struct FullMemoryRun {
    bool ok = false;
    std::string why;
    std::vector<float> out;
};

FullMemoryRun runFullMemory(StorageFixture& fx, const std::vector<std::uint32_t>& ids,
                            const std::vector<float>& weights, std::uint32_t tokens,
                            std::uint32_t n_used) {
    FullMemoryRun r;
    const std::uint32_t n_embd = fx.w.n_embd, ff = fx.w.ff, n_expert = fx.w.n_expert;
    std::vector<float> cur(static_cast<std::size_t>(tokens) * n_embd);
    for (std::size_t i = 0; i < cur.size(); ++i) cur[i] = static_cast<float>((i % 5) - 2);
    std::vector<rt::BufferId> own;
    rt::BufferId curId = 0, gId = 0, uId = 0, dId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0,
                outId = 0;
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    bool ok = allocFloatsCopy(fx.pool, cur, curId, curHost, r.why);
    if (ok) own.push_back(curId);
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.gate, gId, host, r.why); if (ok) own.push_back(gId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.up, uId, host, r.why); if (ok) own.push_back(uId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.down, dId, host, r.why); if (ok) own.push_back(dId); }
    if (ok) { ok = allocFloatsCopy(fx.pool, fx.w.sh_gate_inp, giId, giHost, r.why); if (ok) own.push_back(giId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_gate, sgId, host, r.why); if (ok) own.push_back(sgId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_up, suId, host, r.why); if (ok) own.push_back(suId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_down, sdId, host, r.why); if (ok) own.push_back(sdId); }
    const rt::Bytes outBytes = static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * n_embd * sizeof(float));
    if (ok) { ok = allocRaw(fx.pool, outBytes, outId, reinterpret_cast<void*&>(outHost), r.why); if (ok) own.push_back(outId); }
    if (ok) {
        const MoeStatus st = engine::moe_experts(
            fx.cache, fx.queues, fx.pool, curId, gId, uId, dId, giId, sgId, suId, sdId, ids.data(),
            weights.data(), outId, n_embd, ff, tokens, n_expert, n_used, "q08.storage.selftest");
        ok = st.ok();
        if (!ok) r.why = std::string("moe_experts 失败: ") + engine::to_string(st.code) + " " + st.message;
    }
    if (ok) r.out.assign(outHost, outHost + static_cast<std::size_t>(tokens) * n_embd);
    for (rt::BufferId id : own) fx.pool.release(id, "q08.storage.selftest");
    r.ok = ok;
    return r;
}

// 一次同步按需读执行：返回状态 / 输出 / 统计 / 是否与全内存逐位一致。
struct SyncRun {
    MoeStatus st;
    std::vector<float> out;
    MoeExpertPathStats stats;
    bool poolBalanced = false;
};

SyncRun runSyncRead(StorageFixture& fx, const std::vector<std::uint32_t>& ids,
                    const std::vector<float>& weights, std::uint32_t tokens,
                    std::uint32_t n_used) {
    SyncRun r;
    const std::uint32_t n_embd = fx.w.n_embd, ff = fx.w.ff, n_expert = fx.w.n_expert;
    std::vector<float> cur(static_cast<std::size_t>(tokens) * n_embd);
    for (std::size_t i = 0; i < cur.size(); ++i) cur[i] = static_cast<float>((i % 5) - 2);
    const std::uint64_t liveBefore = fx.pool.stats().liveCount;
    std::vector<rt::BufferId> own;
    rt::BufferId curId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0, outId = 0;
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    std::string why;
    bool ok = allocFloatsCopy(fx.pool, cur, curId, curHost, why);
    if (ok) own.push_back(curId);
    if (ok) { ok = allocFloatsCopy(fx.pool, fx.w.sh_gate_inp, giId, giHost, why); if (ok) own.push_back(giId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_gate, sgId, host, why); if (ok) own.push_back(sgId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_up, suId, host, why); if (ok) own.push_back(suId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_down, sdId, host, why); if (ok) own.push_back(sdId); }
    const rt::Bytes outBytes = static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * n_embd * sizeof(float));
    if (ok) { ok = allocRaw(fx.pool, outBytes, outId, reinterpret_cast<void*&>(outHost), why); if (ok) own.push_back(outId); }
    if (!ok) {
        r.st.code = MoeCode::InvalidArgument;
        r.st.message = why;
        for (rt::BufferId id : own) fx.pool.release(id, "q08.storage.selftest");
        return r;
    }
    fx.storage.reader().resetTransferCounters();
    r.st = engine::moe_experts_sync_read_dispatch(
        fx.cache, fx.queues, fx.pool, /*layer=*/0, fx.storage, curId, giId, sgId, suId, sdId,
        ids.data(), weights.data(), outId, n_embd, ff, tokens, n_expert, n_used,
        "q08.storage.selftest", &r.stats);
    r.out.assign(outHost, outHost + static_cast<std::size_t>(tokens) * n_embd);
    for (rt::BufferId id : own) fx.pool.release(id, "q08.storage.selftest");
    r.poolBalanced = fx.pool.stats().liveCount == liveBefore;
    return r;
}

bool bitwiseEqual(const std::vector<float>& a, const std::vector<float>& b, std::string* detail) {
    if (a.size() != b.size()) {
        if (detail) *detail = "长度不等";
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (bits(a[i]) != bits(b[i])) {
            if (detail) {
                *detail = "首差下标 " + std::to_string(i) + " full=" + hex(bits(a[i])) +
                          " sync=" + hex(bits(b[i]));
            }
            return false;
        }
    }
    return true;
}

void test_sync_read_bitwise_out_of_order_duplicates() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("sync_read_bitwise_out_of_order_duplicates", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    // 乱序 + 重复专家：{2,0,2,1} → 唯一 {2,0,1}（原序去重，重复 2 只读一次）。
    const std::vector<std::uint32_t> ids = {2, 0, 2, 1};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    const SyncRun sync = runSyncRead(fx, ids, weights, tokens, n_used);
    std::string diff;
    const bool bitexact = full.ok && sync.st.ok() && bitwiseEqual(full.out, sync.out, &diff);
    const std::uint64_t b_l = 3u * ((fx.slice_bytes + 31u) / 32u * 32u);  // 3 × 1152
    bool statsOk = sync.stats.ok && sync.stats.unique_experts == 3 &&
                   sync.stats.inflight_bytes == 3u * b_l && sync.stats.temp_bytes == 3u * b_l &&
                   sync.stats.read_bytes == 3u * b_l && sync.stats.reads == 9 &&
                   sync.stats.retries == 0;
    statsOk = statsOk && fx.storage.reader().peakInflightBytes() == 3u * b_l &&
              fx.storage.reader().inflightBytes() == 0 &&
              fx.storage.layerWorkingSetBytes(0, 3) == 3u * b_l &&
              fx.storage.layerExpertBytes(0) == b_l;
    report("sync_read_bitwise_out_of_order_duplicates",
           bitexact && statsOk && sync.poolBalanced,
           !full.ok ? "全内存路径失败: " + full.why
                    : (!sync.st.ok() ? "同步读失败: " + sync.st.message
                                     : (!bitexact ? diff
                                                  : (!statsOk ? "统计/R_inflight 口径不符"
                                                              : "临时缓冲未回基线"))));
}

void test_sync_read_workset_exceeds_top_k() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("sync_read_workset_exceeds_top_k", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;  // top-k = 2，层并集 4 专家（> top-k）
    const std::vector<std::uint32_t> ids = {3, 2, 1, 0};
    const std::vector<float> weights = {0.25f, 0.25f, 0.25f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    const SyncRun sync = runSyncRead(fx, ids, weights, tokens, n_used);
    std::string diff;
    const bool bitexact = full.ok && sync.st.ok() && bitwiseEqual(full.out, sync.out, &diff);
    const std::uint64_t b_l = fx.storage.layerExpertBytes(0);
    const bool statsOk = sync.stats.ok && sync.stats.unique_experts == 4 &&
                         sync.stats.unique_experts > n_used &&
                         sync.stats.inflight_bytes == 4u * b_l &&
                         fx.storage.reader().peakInflightBytes() == 4u * b_l;
    report("sync_read_workset_exceeds_top_k",
           bitexact && statsOk && sync.poolBalanced,
           !bitexact ? (full.ok ? (sync.st.ok() ? diff : sync.st.message) : full.why)
                     : (!statsOk ? "工作集 > top-k 统计不符" : "临时缓冲未回基线"));
}

void test_sync_read_failure_no_cache_no_pollution() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("sync_read_failure_no_cache_no_pollution", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 3};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    if (!full.ok) {
        report("sync_read_failure_no_cache_no_pollution", false, "全内存参照失败: " + full.why);
        return;
    }
    // 篡改 expert 1 gate 段内第 10 字节（层 0 / expert 1 / seg 0）。
    const std::uint64_t seg_off = fx.tensor_off[0] + static_cast<std::uint64_t>(1) * fx.slice_bytes;
    const std::uint64_t tamper = 10;
    std::vector<std::uint8_t> orig_seg;
    readFileRange(fx.shard_path, seg_off, fx.slice_bytes, &orig_seg);
    const std::uint8_t orig_byte = orig_seg[static_cast<std::size_t>(tamper)];
    if (!pokeByte(fx.shard_path, seg_off + tamper,
                  static_cast<std::uint8_t>(orig_byte ^ 0xFF))) {
        report("sync_read_failure_no_cache_no_pollution", false, "篡改文件失败");
        return;
    }
    const std::uint64_t liveBefore = fx.pool.stats().liveCount;
    const SyncRun bad = runSyncRead(fx, ids, weights, tokens, n_used);
    const bool failed = bad.st.code == MoeCode::RuntimeError && bad.st.stage == "storage";
    // 错误带对象定位：层/专家/段/偏移/校验错（首差字节在参照比对时给出；此处核消息字段）。
    bool located = failed && bad.st.message.find("CHECKSUM_MISMATCH") != std::string::npos &&
                   bad.st.message.find("layer=0") != std::string::npos &&
                   bad.st.message.find("expert=1") != std::string::npos &&
                   bad.st.message.find("seg=0") != std::string::npos &&
                   bad.st.message.find("offset=" + std::to_string(seg_off)) != std::string::npos;
    // 直接对读取器复现并带参照 → 首差定位到字节（层/专家/段由请求字段给出）。
    std::vector<std::uint8_t> got(fx.slice_bytes, 0);
    StorageReadRequest req;
    req.shard_id = 0;
    req.offset = seg_off;
    req.length = fx.slice_bytes;
    req.expected_sha256 = fx.storage.expectedChecksum(0, 1, 0);
    req.reference = orig_seg.data();
    req.layer = 0;
    req.expert = 1;
    req.seg = 0;
    const StorageReadResult rr = fx.storage.reader().readSegment(req, got.data());
    located = located && rr.kind == StorageErrorKind::ChecksumMismatch &&
              rr.layer == 0 && rr.expert == 1 && rr.seg == 0 &&
              rr.first_diff_byte == tamper &&
              rr.offset + rr.first_diff_byte == seg_off + tamper;
    // 失败后：临时缓冲全归还（池回基线）、在途归零、不缓存失败结果。
    const bool cleanAfterFail = bad.poolBalanced && fx.pool.stats().liveCount == liveBefore &&
                                fx.storage.reader().inflightBytes() == 0;
    // 修复文件 → 重跑必须重新从文件读且逐位一致（无失败缓存/无污染）。
    if (!pokeByte(fx.shard_path, seg_off + tamper, orig_byte)) {
        report("sync_read_failure_no_cache_no_pollution", false, "恢复文件失败");
        return;
    }
    const SyncRun again = runSyncRead(fx, ids, weights, tokens, n_used);
    std::string diff;
    const bool recovered = again.st.ok() && bitwiseEqual(full.out, again.out, &diff) &&
                           again.stats.reads == 9 && again.stats.retries == 0 &&
                           again.stats.read_bytes == 3u * fx.storage.layerExpertBytes(0) &&
                           again.poolBalanced;
    report("sync_read_failure_no_cache_no_pollution",
           failed && located && cleanAfterFail && recovered,
           !failed ? (std::string("损坏未失败: ") + engine::to_string(bad.st.code))
                   : (!located ? (std::string("错误缺层/专家/段/字节定位: ") + bad.st.message)
                               : (!cleanAfterFail ? "失败后临时缓冲/在途未回基线"
                                                  : (!again.st.ok() ? "修复后仍失败: " + again.st.message
                                                                    : "修复后未逐位一致或重读计数不符 " + diff))));
}

void test_sync_read_read_error_injection() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("sync_read_read_error_injection", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 3};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    // 专家 1 gate 段：中断一次（可重试）→ 重读一次后成功，逐位一致。
    const std::uint64_t off = fx.tensor_off[0] + static_cast<std::uint64_t>(1) * fx.slice_bytes;
    StorageReader::Fault f;
    f.shard_id = 0;
    f.offset = off;
    f.length = fx.slice_bytes;
    f.kind = StorageErrorKind::Interrupted;
    f.retryable = true;
    f.times = 1;
    fx.storage.reader().injectFaultForTest(f);
    const SyncRun retried = runSyncRead(fx, ids, weights, tokens, n_used);
    std::string diff;
    const bool retryOk = full.ok && retried.st.ok() &&
                         bitwiseEqual(full.out, retried.out, &diff) &&
                         retried.stats.retries == 1 && retried.stats.reads == 9 &&
                         fx.storage.reader().totalRetries() == 1 &&
                         retried.poolBalanced;
    fx.storage.reader().clearFaultsForTest();
    // 短读两次（重试一次仍失败）→ 层失败；错误定位 expert=1/seg=0；临时缓冲回基线。
    StorageReader::Fault f2 = f;
    f2.kind = StorageErrorKind::ShortRead;
    f2.times = 2;
    fx.storage.reader().injectFaultForTest(f2);
    const SyncRun failed = runSyncRead(fx, ids, weights, tokens, n_used);
    const bool failOk = failed.st.code == MoeCode::RuntimeError &&
                        failed.st.message.find("SHORT_READ") != std::string::npos &&
                        failed.st.message.find("expert=1") != std::string::npos &&
                        failed.st.message.find("layer=0") != std::string::npos &&
                        failed.poolBalanced && fx.storage.reader().inflightBytes() == 0;
    fx.storage.reader().clearFaultsForTest();
    report("sync_read_read_error_injection", retryOk && failOk,
           !retryOk ? ("中断重试路径失败 " + diff)
                    : (!failOk ? "短读两次未按层失败/定位不符: " + failed.st.message
                               : "临时缓冲未回基线"));
}

void test_sync_read_reads_once_per_unique_expert() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("sync_read_reads_once_per_unique_expert", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    // 完全重复（{1,1,1,1} → 唯一 {1}）+ 乱序（{0,3,0,3}）。
    for (int c = 0; c < 2; ++c) {
        const std::vector<std::uint32_t> ids = c == 0 ? std::vector<std::uint32_t>{1, 1, 1, 1}
                                                      : std::vector<std::uint32_t>{0, 3, 0, 3};
        const std::vector<float> weights = {0.3f, 0.2f, 0.25f, 0.25f};
        const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
        const SyncRun sync = runSyncRead(fx, ids, weights, tokens, n_used);
        std::string diff;
        const std::uint32_t expectUniq = c == 0 ? 1u : 2u;
        const bool good = full.ok && sync.st.ok() &&
                          bitwiseEqual(full.out, sync.out, &diff) &&
                          sync.stats.unique_experts == expectUniq &&
                          sync.stats.reads == static_cast<std::uint64_t>(expectUniq) * 3u &&
                          sync.stats.read_bytes == expectUniq * fx.storage.layerExpertBytes(0) &&
                          sync.poolBalanced;
        if (!good) {
            report("sync_read_reads_once_per_unique_expert", false,
                   full.ok ? (sync.st.ok() ? diff : sync.st.message) : full.why);
            return;
        }
    }
    report("sync_read_reads_once_per_unique_expert", true);
}

// ---------------------------------------------------------------------------
// C. runFfnBlock 专家路径选择矩阵（off 不变 / 同步 / 槽位 / 回退终点）
// ---------------------------------------------------------------------------

void test_path_selection_matrix() {
    bool ok = true;
    // off（overmem 关）：任何 env/槽位/存储都走全内存（逐位不变）。
    ok = ok && engine::selectOverMemExpertPath(false, false, false, false) == OverMemExpertPath::FullMemory;
    ok = ok && engine::selectOverMemExpertPath(false, true, true, true) == OverMemExpertPath::FullMemory;
    // overmem 开 + 显式同步 env + 存储就绪 → 同步按需读（即使槽位可用）。
    ok = ok && engine::selectOverMemExpertPath(true, true, true, true) == OverMemExpertPath::SyncRead;
    ok = ok && engine::selectOverMemExpertPath(true, true, false, true) == OverMemExpertPath::SyncRead;
    // overmem 开 + 槽位可用（无同步 env）→ 槽位分派。
    ok = ok && engine::selectOverMemExpertPath(true, false, true, true) == OverMemExpertPath::SlotDispatch;
    ok = ok && engine::selectOverMemExpertPath(true, false, true, false) == OverMemExpertPath::SlotDispatch;
    // overmem 开 + 槽位/预取不可用 + 存储就绪 → 同步按需读（回退终点）。
    ok = ok && engine::selectOverMemExpertPath(true, false, false, true) == OverMemExpertPath::SyncRead;
    // overmem 开 + 槽位不可用 + 存储不就绪 → 全内存（无可用路径）。
    ok = ok && engine::selectOverMemExpertPath(true, false, false, false) == OverMemExpertPath::FullMemory;
    // 显式同步 env 但存储不就绪、槽位可用 → 槽位分派（不选不可用的同步）。
    ok = ok && engine::selectOverMemExpertPath(true, true, true, false) == OverMemExpertPath::SlotDispatch;
    const std::string s0 = engine::to_string(OverMemExpertPath::FullMemory);
    const std::string s1 = engine::to_string(OverMemExpertPath::SlotDispatch);
    const std::string s2 = engine::to_string(OverMemExpertPath::SyncRead);
    ok = ok && s0 == "full_memory" && s1 == "slot_dispatch" && s2 == "sync_read";
    report("path_selection_matrix", ok, ok ? "" : "路径选择矩阵不符");
}

// ---------------------------------------------------------------------------
// D. 批3 评审③：slots < 唯一路由专家数 → 驱逐→重读→逐位一致（moe 级）
// ---------------------------------------------------------------------------

void test_slot_dispatch_evict_reread_below_unique() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("slot_dispatch_evict_reread_below_unique", false, why);
        return;
    }
    const std::uint32_t n_embd = fx.w.n_embd, ff = fx.w.ff, n_expert = fx.w.n_expert;
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};  // 唯一 4 专家
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    if (!full.ok) {
        report("slot_dispatch_evict_reread_below_unique", false, "全内存参照失败: " + full.why);
        return;
    }
    // 槽位池：1 层 × 2 槽（< 唯一路由专家数 4）× 3 段；槽段缓冲按 slot_index 索引。
    const int slots_per_layer = 2;
    const std::uint64_t seg_alloc = (fx.slice_bytes + 31u) / 32u * 32u;
    auto pool_opt = std::unique_ptr<rt::VESlotPool>(
        new rt::VESlotPool(rt::VESlotPool::test_access::make()));
    if (!rt::VESlotPool::build(1, slots_per_layer, 3, seg_alloc, static_cast<int>(n_expert),
                               pool_opt.get(), nullptr)) {
        report("slot_dispatch_evict_reread_below_unique", false, "建池失败");
        return;
    }
    rt::VESlotPool& slot_pool = *pool_opt;
    MoeExpertSlotGeom geom;
    geom.slot_gate_bufs.assign(slots_per_layer, 0);
    geom.slot_up_bufs.assign(slots_per_layer, 0);
    geom.slot_down_bufs.assign(slots_per_layer, 0);
    std::vector<rt::BufferId> slotSegs;  // 槽段缓冲（随池生命周期归还）
    for (int si = 0; si < slots_per_layer; ++si) {
        for (int seg = 0; seg < 3; ++seg) {
            void* host = nullptr;
            rt::BufferId id = 0;
            if (!allocRaw(fx.pool, seg_alloc, id, host, why)) {
                report("slot_dispatch_evict_reread_below_unique", false, why);
                return;
            }
            slotSegs.push_back(id);
            if (seg == 0) geom.slot_gate_bufs[static_cast<std::size_t>(si)] = id;
            if (seg == 1) geom.slot_up_bufs[static_cast<std::size_t>(si)] = id;
            if (seg == 2) geom.slot_down_bufs[static_cast<std::size_t>(si)] = id;
        }
    }
    // 输入 / 共享专家 / 输出缓冲。
    std::vector<float> cur(static_cast<std::size_t>(tokens) * n_embd);
    for (std::size_t i = 0; i < cur.size(); ++i) cur[i] = static_cast<float>((i % 5) - 2);
    std::vector<rt::BufferId> own;
    rt::BufferId curId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0, outId = 0;
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    bool ok = allocFloatsCopy(fx.pool, cur, curId, curHost, why);
    if (ok) own.push_back(curId);
    if (ok) { ok = allocFloatsCopy(fx.pool, fx.w.sh_gate_inp, giId, giHost, why); if (ok) own.push_back(giId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_gate, sgId, host, why); if (ok) own.push_back(sgId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_up, suId, host, why); if (ok) own.push_back(suId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_down, sdId, host, why); if (ok) own.push_back(sdId); }
    const rt::Bytes outBytes = static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * n_embd * sizeof(float));
    if (ok) { ok = allocRaw(fx.pool, outBytes, outId, reinterpret_cast<void*&>(outHost), why); if (ok) own.push_back(outId); }
    if (!ok) {
        for (rt::BufferId id : own) fx.pool.release(id, "q08.storage.selftest");
        for (rt::BufferId id : slotSegs) fx.pool.release(id, "q08.storage.selftest");
        report("slot_dispatch_evict_reread_below_unique", false, why);
        return;
    }

    auto runSlot = [&](MoeExpertPathStats* st) -> MoeStatus {
        fx.storage.reader().resetTransferCounters();
        return engine::moe_experts_slot_dispatch(
            fx.cache, fx.queues, fx.pool, /*layer=*/0, slot_pool, geom, curId, giId, sgId, suId,
            sdId, ids.data(), weights.data(), outId, n_embd, ff, tokens, n_expert, n_used,
            "q08.storage.selftest", &fx.storage, st);
    };

    // 第一次调用：4 唯一专家 > 2 槽 → 2 波；每波 assign 未命中 → 存储真读入槽段缓冲。
    MoeExpertPathStats st1;
    MoeStatus ms = runSlot(&st1);
    std::vector<float> out1(outHost, outHost + static_cast<std::size_t>(tokens) * n_embd);
    std::string diff1;
    const bool firstOk = ms.ok() && bitwiseEqual(full.out, out1, &diff1);
    const std::uint64_t b_l = fx.storage.layerExpertBytes(0);
    const bool stat1Ok = st1.ok && st1.unique_experts == 4 && st1.waves == 2 &&
                         st1.evictions == 2 && st1.content_hits == 0 &&
                         st1.reads == 12 && st1.read_bytes == 4u * b_l &&
                         fx.storage.reader().totalBytesRead() == 4u * b_l &&
                         slot_pool.stats().evictCount == 2 && slot_pool.stats().reuseHits == 0;
    // 第二次同输入调用：槽里是上一轮最后两个专家（0,2）→ 首波要 3,1 → 再驱逐 2 槽并重读。
    MoeExpertPathStats st2;
    ms = runSlot(&st2);
    std::vector<float> out2(outHost, outHost + static_cast<std::size_t>(tokens) * n_embd);
    std::string diff2;
    const bool secondOk = ms.ok() && bitwiseEqual(full.out, out2, &diff2);
    const bool stat2Ok = st2.ok && st2.waves == 2 && st2.evictions >= 2 &&
                         st2.reads >= 12 && st2.read_bytes >= 4u * b_l &&
                         slot_pool.stats().evictCount >= 4;
    // 第三次调用只路由到波后仍驻留的 2 个专家（{0,2} 唯一 = slots 数）：全命中、零重读。
    MoeExpertPathStats st3;
    const std::vector<std::uint32_t> ids_hit = {0, 2, 2, 0};
    const std::vector<float> w_hit = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun fullHit = runFullMemory(fx, ids_hit, w_hit, tokens, n_used);
    fx.storage.reader().resetTransferCounters();
    ms = engine::moe_experts_slot_dispatch(
        fx.cache, fx.queues, fx.pool, 0, slot_pool, geom, curId, giId, sgId, suId, sdId,
        ids_hit.data(), w_hit.data(), outId, n_embd, ff, tokens, n_expert, n_used,
        "q08.storage.selftest", &fx.storage, &st3);
    std::vector<float> out3(outHost, outHost + static_cast<std::size_t>(tokens) * n_embd);
    std::string diff3;
    const bool hitOk = fullHit.ok && ms.ok() && bitwiseEqual(fullHit.out, out3, &diff3) &&
                       st3.ok && st3.content_hits == 2 && st3.evictions == 0 &&
                       st3.reads == 0 && st3.read_bytes == 0 &&
                       fx.storage.reader().totalReads() == 0;
    // 借还平衡：池 liveBytes == 0（assign/release 对称）。
    const bool drained = slot_pool.stats().liveBytes == 0;

    for (rt::BufferId id : own) fx.pool.release(id, "q08.storage.selftest");
    for (rt::BufferId id : slotSegs) fx.pool.release(id, "q08.storage.selftest");
    report("slot_dispatch_evict_reread_below_unique",
           firstOk && stat1Ok && secondOk && stat2Ok && hitOk && drained,
           !firstOk ? ("第一轮失败/不一致: " +
                       (ms.ok() ? diff1 : std::string("status ") + engine::to_string(ms.code) +
                                                    " " + ms.message))
                    : (!stat1Ok ? "第一轮驱逐/重读计数不符（evictions=" +
                                      std::to_string(st1.evictions) + " reads=" +
                                      std::to_string(st1.reads) + " waves=" +
                                      std::to_string(st1.waves) + "）"
                                : (!secondOk ? "第二轮不一致: " + diff2
                                             : (!stat2Ok ? "第二轮未再驱逐重读"
                                                         : (!hitOk ? "第三轮全命中路径不符: " + diff3
                                                                   : "借还未平衡")))));
}


// 批4：槽位重读/校验失败不进缓存（内容标记失效）——失败后同专家再路由不得误当命中
// 跳过重读；修好后重读并逐位一致。
void test_slot_dispatch_failure_no_stale_cache() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("slot_dispatch_failure_no_stale_cache", false, why);
        return;
    }
    const std::uint32_t n_embd = fx.w.n_embd, ff = fx.w.ff, n_expert = fx.w.n_expert;
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {0, 1, 0, 1};  // 唯一 {0,1}
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    if (!full.ok) {
        report("slot_dispatch_failure_no_stale_cache", false, "全内存参照失败: " + full.why);
        return;
    }
    const int slots_per_layer = 2;
    const std::uint64_t seg_alloc = (fx.slice_bytes + 31u) / 32u * 32u;
    auto pool_opt = std::unique_ptr<rt::VESlotPool>(
        new rt::VESlotPool(rt::VESlotPool::test_access::make()));
    if (!rt::VESlotPool::build(1, slots_per_layer, 3, seg_alloc, static_cast<int>(n_expert),
                               pool_opt.get(), nullptr)) {
        report("slot_dispatch_failure_no_stale_cache", false, "建池失败");
        return;
    }
    rt::VESlotPool& slot_pool = *pool_opt;
    MoeExpertSlotGeom geom;
    geom.slot_gate_bufs.assign(slots_per_layer, 0);
    geom.slot_up_bufs.assign(slots_per_layer, 0);
    geom.slot_down_bufs.assign(slots_per_layer, 0);
    std::vector<rt::BufferId> slotSegs;
    for (int si = 0; si < slots_per_layer; ++si) {
        for (int seg = 0; seg < 3; ++seg) {
            void* host = nullptr;
            rt::BufferId id = 0;
            if (!allocRaw(fx.pool, seg_alloc, id, host, why)) {
                report("slot_dispatch_failure_no_stale_cache", false, why);
                return;
            }
            slotSegs.push_back(id);
            if (seg == 0) geom.slot_gate_bufs[static_cast<std::size_t>(si)] = id;
            if (seg == 1) geom.slot_up_bufs[static_cast<std::size_t>(si)] = id;
            if (seg == 2) geom.slot_down_bufs[static_cast<std::size_t>(si)] = id;
        }
    }
    std::vector<float> cur(static_cast<std::size_t>(tokens) * n_embd);
    for (std::size_t i = 0; i < cur.size(); ++i) cur[i] = static_cast<float>((i % 5) - 2);
    std::vector<rt::BufferId> own;
    rt::BufferId curId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0, outId = 0;
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    bool ok = allocFloatsCopy(fx.pool, cur, curId, curHost, why);
    if (ok) own.push_back(curId);
    if (ok) { ok = allocFloatsCopy(fx.pool, fx.w.sh_gate_inp, giId, giHost, why); if (ok) own.push_back(giId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_gate, sgId, host, why); if (ok) own.push_back(sgId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_up, suId, host, why); if (ok) own.push_back(suId); }
    if (ok) { ok = allocBytesCopy(fx.pool, fx.w.sh_down, sdId, host, why); if (ok) own.push_back(sdId); }
    const rt::Bytes outBytes = static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * n_embd * sizeof(float));
    if (ok) { ok = allocRaw(fx.pool, outBytes, outId, reinterpret_cast<void*&>(outHost), why); if (ok) own.push_back(outId); }
    if (!ok) {
        for (rt::BufferId id : own) fx.pool.release(id, "q08.storage.selftest");
        for (rt::BufferId id : slotSegs) fx.pool.release(id, "q08.storage.selftest");
        report("slot_dispatch_failure_no_stale_cache", false, why);
        return;
    }
    // 篡改 expert 0 gate 段（槽位重读校验失败）。
    const std::uint64_t seg_off = fx.tensor_off[0];
    std::vector<std::uint8_t> orig;
    readFileRange(fx.shard_path, seg_off, fx.slice_bytes, &orig);
    const std::uint8_t origByte = orig[5];
    if (!pokeByte(fx.shard_path, seg_off + 5, static_cast<std::uint8_t>(origByte ^ 0x33))) {
        report("slot_dispatch_failure_no_stale_cache", false, "篡改文件失败");
        return;
    }
    MoeExpertPathStats stBad;
    const MoeStatus bad = engine::moe_experts_slot_dispatch(
        fx.cache, fx.queues, fx.pool, 0, slot_pool, geom, curId, giId, sgId, suId, sdId,
        ids.data(), weights.data(), outId, n_embd, ff, tokens, n_expert, n_used,
        "q08.storage.selftest", &fx.storage, &stBad);
    // 失败：storage 错；pins 全还（liveBytes==0）；槽位不得残留“已就绪”内容标记。
    bool noStale = bad.code == MoeCode::RuntimeError && bad.stage == "storage" &&
                   slot_pool.stats().liveBytes == 0 && !slot_pool.stats().liveCount;
    for (int si = 0; si < slots_per_layer && noStale; ++si) {
        const rt::VESlot* sl = slot_pool.getSlot(0, si);
        if (sl == nullptr) {
            noStale = false;
            break;
        }
        if (sl->hasContent() || sl->load == rt::VESlot::Load::Ready) noStale = false;
    }
    // 恢复文件 → 重跑：必须真正重读（content_hits==0, reads==2*3）且逐位一致。
    pokeByte(fx.shard_path, seg_off + 5, origByte);
    fx.storage.reader().resetTransferCounters();
    MoeExpertPathStats stGood;
    const MoeStatus good = engine::moe_experts_slot_dispatch(
        fx.cache, fx.queues, fx.pool, 0, slot_pool, geom, curId, giId, sgId, suId, sdId,
        ids.data(), weights.data(), outId, n_embd, ff, tokens, n_expert, n_used,
        "q08.storage.selftest", &fx.storage, &stGood);
    std::vector<float> out(outHost, outHost + static_cast<std::size_t>(tokens) * n_embd);
    std::string diff;
    const bool recovered = good.ok() && bitwiseEqual(full.out, out, &diff) &&
                           stGood.ok && stGood.content_hits == 0 && stGood.reads == 6 &&
                           stGood.unique_experts == 2;
    for (rt::BufferId id : own) fx.pool.release(id, "q08.storage.selftest");
    for (rt::BufferId id : slotSegs) fx.pool.release(id, "q08.storage.selftest");
    report("slot_dispatch_failure_no_stale_cache", noStale && recovered,
           !noStale ? ("失败后槽位残留内容标记/未还 pin: " + bad.message)
                    : (!good.ok() ? "修复后重跑失败: " + good.message
                                  : "恢复后未重读或未逐位一致: " + diff + " hits=" +
                                        std::to_string(stGood.content_hits) + " reads=" +
                                        std::to_string(stGood.reads)));
}


// ---------------------------------------------------------------------------
// E. 批5：VF02 异步预取/分波接真实执行路径（槽位分派）
// ---------------------------------------------------------------------------

struct SlotEnv {
    int slots = 0;
    std::uint32_t tokens = 0;
    std::unique_ptr<rt::VESlotPool> pool;
    MoeExpertSlotGeom geom;
    std::vector<rt::BufferId> slotSegs;
    std::vector<rt::BufferId> own;
    rt::BufferId curId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0, outId = 0;
    float* outHost = nullptr;
};

bool setupSlotEnv(StorageFixture& fx, int slots, std::uint32_t tokens, SlotEnv& env,
                  std::string& why) {
    env = SlotEnv{};
    env.slots = slots;
    env.tokens = tokens;
    const std::uint64_t seg_alloc = (fx.slice_bytes + 31u) / 32u * 32u;
    env.pool = std::unique_ptr<rt::VESlotPool>(
        new rt::VESlotPool(rt::VESlotPool::test_access::make()));
    if (!rt::VESlotPool::build(1, slots, 3, seg_alloc, static_cast<int>(fx.w.n_expert),
                               env.pool.get(), nullptr)) {
        why = "建池失败";
        return false;
    }
    env.geom.slot_gate_bufs.assign(static_cast<std::size_t>(slots), 0);
    env.geom.slot_up_bufs.assign(static_cast<std::size_t>(slots), 0);
    env.geom.slot_down_bufs.assign(static_cast<std::size_t>(slots), 0);
    for (int si = 0; si < slots; ++si) {
        for (int seg = 0; seg < 3; ++seg) {
            void* host = nullptr;
            rt::BufferId id = 0;
            if (!allocRaw(fx.pool, seg_alloc, id, host, why)) return false;
            env.slotSegs.push_back(id);
            if (seg == 0) env.geom.slot_gate_bufs[static_cast<std::size_t>(si)] = id;
            if (seg == 1) env.geom.slot_up_bufs[static_cast<std::size_t>(si)] = id;
            if (seg == 2) env.geom.slot_down_bufs[static_cast<std::size_t>(si)] = id;
        }
    }
    std::vector<float> cur(static_cast<std::size_t>(tokens) * fx.w.n_embd);
    for (std::size_t i = 0; i < cur.size(); ++i) cur[i] = static_cast<float>((i % 5) - 2);
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    bool ok = allocFloatsCopy(fx.pool, cur, env.curId, curHost, why);
    if (ok) env.own.push_back(env.curId);
    if (ok) {
        ok = allocFloatsCopy(fx.pool, fx.w.sh_gate_inp, env.giId, giHost, why);
        if (ok) env.own.push_back(env.giId);
    }
    if (ok) {
        ok = allocBytesCopy(fx.pool, fx.w.sh_gate, env.sgId, host, why);
        if (ok) env.own.push_back(env.sgId);
    }
    if (ok) {
        ok = allocBytesCopy(fx.pool, fx.w.sh_up, env.suId, host, why);
        if (ok) env.own.push_back(env.suId);
    }
    if (ok) {
        ok = allocBytesCopy(fx.pool, fx.w.sh_down, env.sdId, host, why);
        if (ok) env.own.push_back(env.sdId);
    }
    const rt::Bytes outBytes =
        static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * fx.w.n_embd * sizeof(float));
    if (ok) {
        ok = allocRaw(fx.pool, outBytes, env.outId, reinterpret_cast<void*&>(outHost), why);
        if (ok) env.own.push_back(env.outId);
    }
    env.outHost = ok ? outHost : nullptr;
    if (!ok) {
        for (rt::BufferId id : env.own) fx.pool.release(id, "q08.storage.selftest");
        for (rt::BufferId id : env.slotSegs) fx.pool.release(id, "q08.storage.selftest");
        return false;
    }
    return true;
}

void teardownSlotEnv(StorageFixture& fx, SlotEnv& env) {
    for (rt::BufferId id : env.own) fx.pool.release(id, "q08.storage.selftest");
    for (rt::BufferId id : env.slotSegs) fx.pool.release(id, "q08.storage.selftest");
    env.own.clear();
    env.slotSegs.clear();
}

MoeStatus runSlotEnv(StorageFixture& fx, SlotEnv& env, const std::vector<std::uint32_t>& ids,
                     const std::vector<float>& weights, std::uint32_t tokens, std::uint32_t n_used,
                     MoeExpertPathStats* st) {
    return engine::moe_experts_slot_dispatch(
        fx.cache, fx.queues, fx.pool, /*layer=*/0, *env.pool, env.geom, env.curId, env.giId,
        env.sgId, env.suId, env.sdId, ids.data(), weights.data(), env.outId, fx.w.n_embd,
        fx.w.ff, tokens, fx.w.n_expert, n_used, "q08.storage.selftest", &fx.storage, st);
}

std::vector<float> envOut(const SlotEnv& env) {
    return std::vector<float>(env.outHost,
                              env.outHost + static_cast<std::size_t>(env.tokens) * 8u);
}

// env 开关 + 测试钩子的 RAII 复位（每例独立，不泄露给下一例）。
struct PrefetchEnvGuard {
    PrefetchEnvGuard() { clear(); }
    ~PrefetchEnvGuard() { clear(); }
    static void clear() {
        ::unsetenv("QWEN4EXP_VF02_PREFETCH");
        ::unsetenv("QWEN4EXP_VF02_QUEUE_CAP");
        ::unsetenv("QWEN4EXP_VF02_WAVE_CAP");
        ::unsetenv("QWEN4EXP_VF02_WAIT_MS");
        ::unsetenv("QWEN4EXP_VF02_ENQ_MS");
        engine::setPrefetchTestHooks(engine::PrefetchTestHooks{});
    }
};


// E0：分波计划纯函数边界（确定性、连续位置贪心、唯一专家>槽数退化、>2N）。
void test_wave_plan_boundaries() {
    const std::uint32_t ids[] = {3, 1, 0, 2};  // T=2, n_used=2, n_expert=4
    bool fb = false;
    auto w4 = engine::planPrefetchWaves(ids, 2, 2, 4, 4, &fb);
    auto w2 = engine::planPrefetchWaves(ids, 2, 2, 4, 2, &fb);
    const bool w2fb = fb;
    auto w1 = engine::planPrefetchWaves(ids, 2, 2, 4, 1, &fb);
    const bool w1fb = fb;
    bool ok = !w2fb && w2.size() == 2 && w2[0].route_slots.size() == 2 &&
              w2[1].route_slots.size() == 2 && w2[0].experts == std::vector<std::uint32_t>({3, 1}) &&
              w2[1].experts == std::vector<std::uint32_t>({0, 2});
    ok = ok && w4.size() == 1 && w4[0].experts.size() == 4 && w4[0].route_slots.size() == 4;
    ok = ok && w1fb && w1.size() == 4 && w1[0].experts == std::vector<std::uint32_t>({3});
    // 重复专家不涨并集：{0,0,0,1} T=2,n_used=2 union {0,1} ≤ 2 → 1 波。
    const std::uint32_t idsrep[] = {0, 0, 0, 1};
    auto r = engine::planPrefetchWaves(idsrep, 2, 2, 4, 2, &fb);
    ok = ok && !fb && r.size() == 1 && r[0].experts.size() == 2 && r[0].route_slots.size() == 4;
    // 确定性：同输入两次同结果。
    auto w2b = engine::planPrefetchWaves(ids, 2, 2, 4, 2, &fb);
    ok = ok && w2b.size() == w2.size() && w2b[1].route_slots == w2[1].route_slots &&
         w2b[0].experts == w2[0].experts;
    report("wave_plan_boundaries", ok, ok ? "" : "分波计划边界不符");
}

// E1：三路逐位一致（全内存 / 同步按需读 / 异步预取+槽位分派），覆盖槽数边界：
//     N=4（双缓冲 C=2，2 波，预取跨波）、N=2（单缓冲 C=2，2 波）、N=1（4 波 > 2N，
//     C<n_used 退化按唯一专家切块）、N=8（单波、命中/未命中混合由重复路由覆盖）。
void test_async_prefetch_three_paths_bitexact() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("async_prefetch_three_paths_bitexact", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};  // 唯一 4 专家（> N=1 的 2N）
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    if (!full.ok) {
        report("async_prefetch_three_paths_bitexact", false, "全内存参照失败: " + full.why);
        return;
    }
    const SyncRun sync = runSyncRead(fx, ids, weights, tokens, n_used);
    std::string sd;
    bool ok = sync.st.ok() && bitwiseEqual(full.out, sync.out, &sd);
    std::string detail;
    const std::uint64_t b_l = fx.storage.layerExpertBytes(0);

    struct Case { int slots; bool expectDouble; std::uint32_t expectWaves; std::uint64_t expectEvict; };
    const Case cases[] = {{4, true, 2, 0}, {2, false, 2, 2}, {1, false, 4, 3}, {8, true, 1, 0}};
    for (const Case& c : cases) {
        PrefetchEnvGuard guard;
        ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
        SlotEnv env;
        if (!setupSlotEnv(fx, c.slots, tokens, env, why)) {
            ok = false;
            detail = why;
            break;
        }
        fx.storage.reader().resetTransferCounters();
        MoeExpertPathStats st;
        const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
        const std::vector<float> out = envOut(env);
        std::string diff;
        const bool bitexact = ms.ok() && bitwiseEqual(full.out, out, &diff);
        const bool statsOk = st.ok && st.prefetch_active && st.waves == c.expectWaves &&
                             st.wave_capacity <= static_cast<std::uint32_t>(c.slots) &&
                             st.prefetch_double_buffer == c.expectDouble &&
                             st.evictions == c.expectEvict && st.prefetch_fallback_sync == 0 &&
                             st.prefetch_cancelled == 0 && st.prefetch_isolated == 0 &&
                             st.prefetch_submitted == 4 && st.prefetch_claimed == 4 &&
                             st.prefetch_settled == 4 && st.unique_experts == 4 &&
                             st.content_hits == 0 && st.content_misses == 4 &&
                             st.reads == 12 && st.read_bytes == 4u * b_l;
        const bool drained = env.pool->stats().liveBytes == 0;
        const bool okCase = bitexact && statsOk && drained;
        if (!okCase) {
            ok = false;
            detail = "N=" + std::to_string(c.slots) +
                     (ms.ok() ? (bitexact ? std::string(" 统计不符") : (" 不一致: " + diff))
                              : (" 失败: " + ms.stage + "/" + ms.object + " " + ms.message + " rtobj=" + std::to_string(ms.runtime.object))) +
                     " waves=" + std::to_string(st.waves) + " sub=" +
                     std::to_string(st.prefetch_submitted) + " claimed=" +
                     std::to_string(st.prefetch_claimed) + " settled=" +
                     std::to_string(st.prefetch_settled) + " fb=" +
                     std::to_string(st.prefetch_fallback_sync) + " ev=" +
                     std::to_string(st.evictions) + " hits=" + std::to_string(st.content_hits) +
                     " reads=" + std::to_string(st.reads) + " double=" +
                     std::to_string(static_cast<int>(st.prefetch_double_buffer)) + " drained=" +
                     std::to_string(static_cast<int>(drained));
            teardownSlotEnv(fx, env);
            break;
        }
        teardownSlotEnv(fx, env);
    }
    report("async_prefetch_three_paths_bitexact", ok,
           ok ? "" : (sd.empty() ? detail : "同步路不一致: " + sd));
}

// E2：真实路由重放级反例——路由由 moe_route_logits 产出（多位置、含重复专家），
//     全内存/同步/异步（N=2 分波）逐位一致。
void test_async_prefetch_replay_route_bitexact() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("async_prefetch_replay_route_bitexact", false, why);
        return;
    }
    const std::uint32_t tokens = 4, n_expert = fx.w.n_expert, top_k = 2;
    std::vector<float> logits(static_cast<std::size_t>(tokens) * n_expert);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t i = 0; i < n_expert; ++i) {
            logits[static_cast<std::size_t>(t) * n_expert + i] =
                static_cast<float>(static_cast<int>((t * 3u + i * 5u) % 7u) - 3) * 0.5f +
                (i == (t % n_expert) ? 2.0f : 0.0f);
        }
    }
    engine::MoeRouteResult route;
    const MoeStatus rs = engine::moe_route_logits(logits.data(), tokens, n_expert, top_k,
                                                  route, "q08.storage.selftest");
    if (!rs.ok()) {
        report("async_prefetch_replay_route_bitexact", false, "路由失败: " + rs.message);
        return;
    }
    const FullMemoryRun full = runFullMemory(fx, route.expert_ids, route.weights, tokens, top_k);
    if (!full.ok) {
        report("async_prefetch_replay_route_bitexact", false, "全内存参照失败: " + full.why);
        return;
    }
    const SyncRun sync = runSyncRead(fx, route.expert_ids, route.weights, tokens, top_k);
    std::string d1, d2;
    bool ok = sync.st.ok() && bitwiseEqual(full.out, sync.out, &d1);
    PrefetchEnvGuard guard;
    ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
    SlotEnv env;
    if (ok && !setupSlotEnv(fx, /*slots=*/2, tokens, env, why)) {
        ok = false;
        d2 = why;
    }
    MoeExpertPathStats st;
    std::uint32_t uniqCount = 0;
    if (ok) {
        for (std::uint32_t e = 0; e < n_expert; ++e) {
            if (std::find(route.expert_ids.begin(), route.expert_ids.end(), e) !=
                route.expert_ids.end())
                ++uniqCount;
        }
        fx.storage.reader().resetTransferCounters();
        const MoeStatus ms = runSlotEnv(fx, env, route.expert_ids, route.weights, tokens, top_k, &st);
        const std::vector<float> out = envOut(env);
        ok = ms.ok() && bitwiseEqual(full.out, out, &d2) && st.ok && st.prefetch_active &&
             st.unique_experts == uniqCount && st.prefetch_fallback_sync == 0 &&
             st.prefetch_submitted == st.content_misses &&
             st.prefetch_settled == st.content_misses &&
             st.reads == 3u * st.content_misses && st.prefetch_isolated == 0 &&
             env.pool->stats().liveBytes == 0;
        if (!ok && d2.empty()) {
            d2 = "路由重放异步路统计/一致不符: waves=" + std::to_string(st.waves) +
                 " uniq=" + std::to_string(st.unique_experts) + "/" + std::to_string(uniqCount) +
                 " settled=" + std::to_string(st.prefetch_settled) + " misses=" +
                 std::to_string(st.content_misses) + " reads=" + std::to_string(st.reads) +
                 " fb=" + std::to_string(st.prefetch_fallback_sync) + " msg=" + ms.message;
        }
        teardownSlotEnv(fx, env);
    }
    report("async_prefetch_replay_route_bitexact", ok,
           ok ? "" : (!d1.empty() ? d1 : d2));
}

// E3：队满 → 预取不可用回退原槽同步补读（不改数值、不静默降级、计数可核）。
void test_async_prefetch_queue_full_fallback() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("async_prefetch_queue_full_fallback", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    std::string why2;
    bool ok = full.ok;
    const std::uint64_t b_l = fx.storage.layerExpertBytes(0);
    PrefetchEnvGuard guard;
    ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
    ::setenv("QWEN4EXP_VF02_QUEUE_CAP", "1", 1);
    ::setenv("QWEN4EXP_VF02_WAVE_CAP", "2", 1);  // 单缓冲 C=2（非双缓冲，便于计数确定）
    SlotEnv env;
    if (ok && !setupSlotEnv(fx, /*slots=*/2, tokens, env, why)) {
        ok = false;
        why2 = why;
    }
    if (ok) {
        fx.storage.reader().resetTransferCounters();
        MoeExpertPathStats st;
        const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
        const std::vector<float> out = envOut(env);
        std::string diff;
        // 波 0 两个未命中：第一个入队（读线程立即领取后队列空出）→ 第二个也入队；
        // 波 1 在波 0 计算前准备：队满（容量 1 被波 0 的第二条占着）→ 两条同步补读。
        const bool core = ms.ok() && bitwiseEqual(full.out, out, &diff) && st.ok &&
                          st.prefetch_active && st.prefetch_fallback_sync >= 1 &&
                          st.prefetch_submitted + st.prefetch_fallback_sync == 4 &&
                          st.prefetch_settled == st.prefetch_submitted &&
                          st.prefetch_queue_full + st.prefetch_enqueue_timeouts >= 1 &&
                          st.fallback_reason == "prefetch_queue_full" &&
                          st.prefetch_isolated == 0 && st.read_bytes == 4u * b_l &&
                          st.reads == 12 && env.pool->stats().liveBytes == 0;
        if (!core) {
            ok = false;
            why2 = "队满回退不符: msg=" + ms.message + " fb=" +
                   std::to_string(st.prefetch_fallback_sync) + " sub=" +
                   std::to_string(st.prefetch_submitted) + " settled=" +
                   std::to_string(st.prefetch_settled) + " qfull=" +
                   std::to_string(st.prefetch_queue_full) + " reason=" + st.fallback_reason +
                   " reads=" + std::to_string(st.reads) + " bytes=" +
                   std::to_string(st.read_bytes) + "/" + std::to_string(4u * b_l) + " diff=" + diff;
        } else {
            ok = true;
        }
        teardownSlotEnv(fx, env);
    }
    report("async_prefetch_queue_full_fallback", ok,
           ok ? "" : (why2.empty() ? "全内存参照失败: " + full.why : why2));
}

// E4：入队超时 → 预取不可用回退同步（慢读占用读线程 + 队满 + ENQ_MS 超时）。
void test_async_prefetch_enqueue_timeout_fallback() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("async_prefetch_enqueue_timeout_fallback", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    std::string why2;
    bool ok = full.ok;
    PrefetchEnvGuard guard;
    ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
    ::setenv("QWEN4EXP_VF02_QUEUE_CAP", "1", 1);
    ::setenv("QWEN4EXP_VF02_ENQ_MS", "30", 1);
    ::setenv("QWEN4EXP_VF02_WAIT_MS", "5000", 1);
    engine::PrefetchTestHooks hooks;
    hooks.slow_expert = 3;
    hooks.slow_delay_ms = 200;
    engine::setPrefetchTestHooks(hooks);
    SlotEnv env;
    if (ok && !setupSlotEnv(fx, /*slots=*/4, tokens, env, why)) {
        ok = false;
        why2 = why;
    }
    if (ok) {
        fx.storage.reader().resetTransferCounters();
        MoeExpertPathStats st;
        const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
        const std::vector<float> out = envOut(env);
        std::string diff;
        const bool core = ms.ok() && bitwiseEqual(full.out, out, &diff) && st.ok &&
                          st.prefetch_active && st.prefetch_enqueue_timeouts >= 1 &&
                          st.prefetch_fallback_sync >= 1 && st.prefetch_isolated == 0 &&
                          st.prefetch_late_writes == 0 &&
                          st.fallback_reason == "prefetch_enqueue_timeout" &&
                          st.prefetch_submitted + st.prefetch_fallback_sync == 4 &&
                          env.pool->stats().liveBytes == 0;
        ok = core;
        if (!core) {
            why2 = "入队超时回退不符: msg=" + ms.message + " enq=" +
                   std::to_string(st.prefetch_enqueue_timeouts) + " fb=" +
                   std::to_string(st.prefetch_fallback_sync) + " sub=" +
                   std::to_string(st.prefetch_submitted) + " reason=" + st.fallback_reason +
                   " diff=" + diff;
        }
        teardownSlotEnv(fx, env);
    }
    report("async_prefetch_enqueue_timeout_fallback", ok,
           ok ? "" : (why2.empty() ? "全内存参照失败: " + full.why : why2));
}

// E5：读线程退出 → 未领取请求撤销/孤儿（无旧写）→ 原槽同步补读；计数可核。
void test_async_prefetch_reader_exit_fallback() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("async_prefetch_reader_exit_fallback", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    std::string why2;
    bool ok = full.ok;
    const std::uint64_t b_l = fx.storage.layerExpertBytes(0);
    PrefetchEnvGuard guard;
    ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
    engine::PrefetchTestHooks hooks;
    hooks.reader_exit_after_jobs = 1;  // 领取 1 个作业后读线程退出
    hooks.slow_expert = 3;             // 让读线程在第一个作业上停留，保证 4 条请求先入队
    hooks.slow_delay_ms = 150;
    engine::setPrefetchTestHooks(hooks);
    SlotEnv env;
    if (ok && !setupSlotEnv(fx, /*slots=*/4, tokens, env, why)) {
        ok = false;
        why2 = why;
    }
    if (ok) {
        fx.storage.reader().resetTransferCounters();
        MoeExpertPathStats st;
        const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
        const std::vector<float> out = envOut(env);
        std::string diff;
        // 波序列（双缓冲 C=2）：波0 {3,1}、波1 {0,2}。job(3) 被领取并完成；job(1) 孤儿；
        // 波1 两个提交遇 ReaderExited → 同步补读（fb 3）；job(1) 等超时/孤儿 → 撤销后同步补读。
        const bool core = ms.ok() && bitwiseEqual(full.out, out, &diff) && st.ok &&
                          st.prefetch_active && st.prefetch_reader_exits == 1 &&
                          st.prefetch_submitted == 4 && st.prefetch_claimed == 1 &&
                          st.prefetch_settled == 1 && st.prefetch_fallback_sync == 3 &&
                          st.prefetch_cancelled == 3 && st.prefetch_isolated == 0 &&
                          st.prefetch_late_writes == 0 &&
                          st.fallback_reason == "prefetch_reader_exited" &&
                          st.reads == 12 && st.read_bytes == 4u * b_l &&
                          env.pool->stats().liveBytes == 0;
        ok = core;
        if (!core) {
            why2 = "读线程退出回退不符: msg=" + ms.message + " exits=" +
                   std::to_string(st.prefetch_reader_exits) + " sub=" +
                   std::to_string(st.prefetch_submitted) + " claimed=" +
                   std::to_string(st.prefetch_claimed) + " settled=" +
                   std::to_string(st.prefetch_settled) + " fb=" +
                   std::to_string(st.prefetch_fallback_sync) + " cancel=" +
                   std::to_string(st.prefetch_cancelled) + " reason=" + st.fallback_reason +
                   " diff=" + diff;
        }
        teardownSlotEnv(fx, env);
    }
    report("async_prefetch_reader_exit_fallback", ok,
           ok ? "" : (why2.empty() ? "全内存参照失败: " + full.why : why2));
}

// E6：等待就绪超时且请求已被领取（旧读未停）→ 隔离计费、零重写；迟到写/回收只一次。
void test_async_prefetch_isolate_late_write() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("async_prefetch_isolate_late_write", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    std::string why2;
    bool ok = true;
    PrefetchEnvGuard guard;
    ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
    ::setenv("QWEN4EXP_VF02_WAIT_MS", "30", 1);
    engine::PrefetchTestHooks hooks;
    hooks.slow_expert = 3;
    hooks.slow_delay_ms = 250;
    engine::setPrefetchTestHooks(hooks);
    SlotEnv env;
    if (ok && !setupSlotEnv(fx, /*slots=*/4, tokens, env, why)) {
        ok = false;
        why2 = why;
    }
    if (ok) {
        fx.storage.reader().resetTransferCounters();
        MoeExpertPathStats st;
        const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
        // 隔离：返回预取错误（不是存储错），零重写（无同步补读旧专家 3）。
        bool noStaleSlot = true;
        for (int si = 0; si < env.slots; ++si) {
            const rt::VESlot* sl = env.pool->getSlot(0, si);
            if (sl == nullptr) continue;
            if (sl->load == rt::VESlot::Load::Reading) noStaleSlot = false;
            if (sl->hasContent() && sl->content->second == 3 &&
                sl->load == rt::VESlot::Load::Ready)
                noStaleSlot = false;
        }
        const std::uint64_t readsAfter = fx.storage.reader().totalReads();
        const bool core = ms.code == MoeCode::RuntimeError && ms.stage == "prefetch" &&
                          st.prefetch_isolated == 1 && st.prefetch_late_writes == 1 &&
                          st.prefetch_reclaimed == 1 && st.prefetch_submitted == 4 &&
                          st.prefetch_claimed == 1 && st.prefetch_cancelled == 3 &&
                          st.prefetch_fallback_sync == 0 &&
                          st.fallback_reason == "prefetch_isolate_and_bill" && noStaleSlot &&
                          env.pool->stats().liveBytes == 0 && fx.pool.stats().liveCount ==
                          static_cast<std::uint64_t>(env.own.size() + env.slotSegs.size()) &&
                          // 只有被领取的那次旧读真实执行（专家 3 三段）；零同步重写/补读。
                          readsAfter == 3;
        ok = core;
        if (!core) {
            why2 = "隔离/迟到写不符: msg=" + ms.message + " isolate=" +
                   std::to_string(st.prefetch_isolated) + " late=" +
                   std::to_string(st.prefetch_late_writes) + " reclaim=" +
                   std::to_string(st.prefetch_reclaimed) + " claimed=" +
                   std::to_string(st.prefetch_claimed) + " cancelled=" +
                   std::to_string(st.prefetch_cancelled) + " fb=" +
                   std::to_string(st.prefetch_fallback_sync) + " reason=" +
                   st.fallback_reason + " reads=" + std::to_string(readsAfter) + " noStale=" +
                   std::to_string(static_cast<int>(noStaleSlot));
        }
        teardownSlotEnv(fx, env);
    }
    report("async_prefetch_isolate_late_write", ok, ok ? "" : why2);
}

// E7：损坏不掩盖 + VD02 读错类型注入（异步路径）：校验损坏不补读不改值直接失败；
//     可重试读（中断/短读）注入一次→重试成功逐位一致；两次均败→存储失败不重试。
void test_async_prefetch_read_errors() {
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        report("async_prefetch_read_errors", false, why);
        return;
    }
    const std::uint32_t tokens = 2, n_used = 2;
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f};
    const FullMemoryRun full = runFullMemory(fx, ids, weights, tokens, n_used);
    std::string why2;
    bool ok = full.ok;
    const std::uint64_t gateE0 = fx.tensor_off[0] + 0ull * fx.slice_bytes;
    const std::uint64_t gateE3 = fx.tensor_off[0] + 3ull * fx.slice_bytes;
    const std::uint64_t gateE1 = fx.tensor_off[0] + 1ull * fx.slice_bytes;

    // (a) 可重试一次成功：中断注入 times=1（专家 3 gate 段）→ 重试成功，逐位一致。
    if (ok) {
        PrefetchEnvGuard guard;
        ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
        SlotEnv env;
        if (!setupSlotEnv(fx, 4, tokens, env, why)) { ok = false; why2 = why; }
        if (ok) {
            fx.storage.reader().resetTransferCounters();
            StorageReader::Fault f;
            f.shard_id = 0;
            f.offset = gateE3;
            f.length = fx.slice_bytes;
            f.kind = StorageErrorKind::Interrupted;
            f.retryable = true;
            f.times = 1;
            fx.storage.reader().injectFaultForTest(f);
            MoeExpertPathStats st;
            const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
            const std::vector<float> out = envOut(env);
            std::string diff;
            const bool core = ms.ok() && bitwiseEqual(full.out, out, &diff) && st.ok &&
                              st.prefetch_active && st.prefetch_settled == 4 &&
                              st.prefetch_fallback_sync == 0 && st.prefetch_isolated == 0 &&
                              st.retries == 1 && st.reads == 12 &&
                              env.pool->stats().liveBytes == 0;
            if (!core) { ok = false; why2 = "中断重试一次成功不符: msg=" + ms.message + " retries=" + std::to_string(st.retries) + " settled=" + std::to_string(st.prefetch_settled) + " fb=" + std::to_string(st.prefetch_fallback_sync) + " diff=" + diff; }
            fx.storage.reader().clearFaultsForTest();
            teardownSlotEnv(fx, env);
        }
    }
    // (b) 两次均败（times=2）→ 存储失败，不补读不隔离。
    //     加固：确定性注入。单波（WAVE_CAP=1 → C=1、波容量 1 → 4 波）+ WAIT_MS=60000
    //     让 4 条请求串行被领取、无一被撤销 → prefetch_cancelled 恒 0（不再依赖并行高
    //     负载下的时序）；存储失败是终态（不重读、不补读、不隔离）的断言不变。
    if (ok) {
        PrefetchEnvGuard guard;
        ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
        ::setenv("QWEN4EXP_VF02_WAIT_MS", "60000", 1);
        ::setenv("QWEN4EXP_VF02_WAVE_CAP", "1", 1);
        SlotEnv env;
        if (!setupSlotEnv(fx, 4, tokens, env, why)) { ok = false; why2 = why; }
        if (ok) {
            fx.storage.reader().resetTransferCounters();
            StorageReader::Fault f;
            f.shard_id = 0; f.offset = gateE3; f.length = fx.slice_bytes;
            f.kind = StorageErrorKind::ShortRead; f.times = 2;
            fx.storage.reader().injectFaultForTest(f);
            MoeExpertPathStats st;
            const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
            const bool core = ms.code == MoeCode::RuntimeError && ms.stage == "storage" &&
                              st.prefetch_fallback_sync == 0 && st.prefetch_isolated == 0 &&
                              st.prefetch_cancelled == 0 && st.retries == 1 &&
                              env.pool->stats().liveBytes == 0;
            if (!core) { ok = false; why2 = "短读两次失败不符: msg=" + ms.message + " retries=" + std::to_string(st.retries) + " fb=" + std::to_string(st.prefetch_fallback_sync) + " cancel=" + std::to_string(st.prefetch_cancelled); }
            fx.storage.reader().clearFaultsForTest();
            teardownSlotEnv(fx, env);
        }
    }
    // (c) 七类注入（非可重试类 Eof/OutOfRange/Misaligned/Truncated/ChecksumMismatch）→
    //     均不重试、不补读、不隔离，返回存储失败。
    if (ok) {
        const StorageErrorKind kinds[] = {StorageErrorKind::Eof, StorageErrorKind::OutOfRange,
                                          StorageErrorKind::Misaligned,
                                          StorageErrorKind::ChecksumMismatch,
                                          StorageErrorKind::Truncated};
        for (const StorageErrorKind k : kinds) {
            PrefetchEnvGuard guard;
            ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
            SlotEnv env;
            if (!setupSlotEnv(fx, 4, tokens, env, why)) { ok = false; why2 = why; break; }
            fx.storage.reader().resetTransferCounters();
            StorageReader::Fault f;
            f.shard_id = 0; f.offset = gateE3; f.length = fx.slice_bytes;
            f.kind = k; f.times = 1;
            fx.storage.reader().injectFaultForTest(f);
            MoeExpertPathStats st;
            const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
            const bool core = ms.code == MoeCode::RuntimeError && ms.stage == "storage" &&
                              st.retries == 0 && st.prefetch_fallback_sync == 0 &&
                              st.prefetch_isolated == 0 &&
                              ms.message.find(engine::to_string(k)) != std::string::npos;
            if (!core) {
                ok = false;
                why2 = std::string("读错类型注入不符 ") + engine::to_string(k) + ": msg=" +
                       ms.message + " retries=" + std::to_string(st.retries) + " fb=" +
                       std::to_string(st.prefetch_fallback_sync);
            }
            fx.storage.reader().clearFaultsForTest();
            teardownSlotEnv(fx, env);
            if (!ok) break;
        }
    }
    // (d) 篡改文件（真实校验损坏，ChecksumMismatch）→ 损坏不掩盖：失败、不补读。
    if (ok) {
        PrefetchEnvGuard guard;
        ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
        SlotEnv env;
        if (!setupSlotEnv(fx, 4, tokens, env, why)) { ok = false; why2 = why; }
        if (ok) {
            std::vector<std::uint8_t> orig;
            readFileRange(fx.shard_path, gateE0, fx.slice_bytes, &orig);
            pokeByte(fx.shard_path, gateE0 + 5, static_cast<std::uint8_t>(orig[5] ^ 0x33));
            fx.storage.reader().resetTransferCounters();
            MoeExpertPathStats st;
            const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
            const bool core = ms.code == MoeCode::RuntimeError && ms.stage == "storage" &&
                              st.prefetch_fallback_sync == 0 && st.prefetch_isolated == 0 &&
                              st.retries == 0 && st.fallback_reason == "prefetch_corrupt_not_reread";
            pokeByte(fx.shard_path, gateE0 + 5, orig[5]);
            if (!core) { ok = false; why2 = "篡改损坏不符: msg=" + ms.message + " reason=" + st.fallback_reason + " fb=" + std::to_string(st.prefetch_fallback_sync); }
            teardownSlotEnv(fx, env);
        }
    }
    // (e) 修复后重跑：完整重读逐位一致（失败不污染缓存）。
    if (ok) {
        PrefetchEnvGuard guard;
        ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
        SlotEnv env;
        if (!setupSlotEnv(fx, 4, tokens, env, why)) { ok = false; why2 = why; }
        if (ok) {
            fx.storage.reader().resetTransferCounters();
            MoeExpertPathStats st;
            const MoeStatus ms = runSlotEnv(fx, env, ids, weights, tokens, n_used, &st);
            const std::vector<float> out = envOut(env);
            std::string diff;
            const bool core = ms.ok() && bitwiseEqual(full.out, out, &diff) && st.ok &&
                              st.prefetch_settled == 4 && st.prefetch_fallback_sync == 0 &&
                              st.content_hits == 0 && st.reads == 12;
            if (!core) { ok = false; why2 = "修复后重跑不符: msg=" + ms.message + " diff=" + diff; }
            teardownSlotEnv(fx, env);
        }
    }
    (void)gateE1;
    report("async_prefetch_read_errors", ok,
           ok ? "" : (why2.empty() ? "全内存参照失败: " + full.why : why2));
}

}  // namespace

int main() {
    test_reader_small_file_vs_cpu_reference();
    test_reader_boundary_and_alignment();
    test_reader_truncated_and_open_errors();
    test_reader_checksum_mismatch_first_diff_no_retry();
    test_reader_error_kinds_injected_and_retry();
    test_reader_inflight_accounting();
    test_sha256_helpers();
    test_sync_read_bitwise_out_of_order_duplicates();
    test_sync_read_workset_exceeds_top_k();
    test_sync_read_failure_no_cache_no_pollution();
    test_sync_read_read_error_injection();
    test_sync_read_reads_once_per_unique_expert();
    test_path_selection_matrix();
    test_slot_dispatch_evict_reread_below_unique();
    test_slot_dispatch_failure_no_stale_cache();
    // 批5：VF02 异步预取/分波接真实执行路径（三路逐位一致 + 回退/隔离/读错）
    test_wave_plan_boundaries();
    test_async_prefetch_three_paths_bitexact();
    test_async_prefetch_replay_route_bitexact();
    test_async_prefetch_queue_full_fallback();
    test_async_prefetch_enqueue_timeout_fallback();
    test_async_prefetch_reader_exit_fallback();
    test_async_prefetch_isolate_late_write();
    test_async_prefetch_read_errors();

    std::printf("[qwen4exp_storage_selftest] 总计：通过 %d / 失败 %d\n",
                g_ran - g_failures, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
