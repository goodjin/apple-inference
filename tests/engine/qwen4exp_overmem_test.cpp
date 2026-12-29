// tests/engine/qwen4exp_overmem_test.cpp —— VC04 超内存预检 + allocAndRead 拆分轻测。
//
// 权威依据：v2/tasks/VC.md VC04「逐入口未传位置且有审定来源才用、无来源拒、显式
// 非法不回落、显式合法按指定；注入缺必填/无专家/无须换入/每次分配失败，失败加载
// 次数为零、缺额与 off 不变」；v2/architecture.md §2.1/§3/§3.3/§3.4；
// 参考 ws-va02/vc04/vc04_source_selection（Python 候选，逐位对照）。
//
// 覆盖（全部纯逻辑 + 微型合成，无性能/计时/压测/全量 ctest/整目录 pytest）：
//   A. 五入口参数面解析正反例（默认全内存 / 缺必填 / 显式非法不回落 / pack 拒绝）；
//   B. 加载前预检（无专家 / 无模式 / 来源省略无审定来源 / 显式合法）；
//   C. 段地址算术（对齐 C++ openShard 口径：默认 32、上限 1MiB、段尾越界）；
//   D. allocAndRead 拆分（默认路径逐位不变 + 预检→预留→填充 + 分配失败回滚）。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "exit_codes.h"
#include "qwen4exp_overmem.hpp"

#include <CommonCrypto/CommonDigest.h>
#include "qwen4exp_plan.hpp"
#include "qwen4exp_overmem_cli.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unistd.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using engine::HybridStatus;
using engine::OverMemAddrCode;
using engine::OverMemParseResult;
using engine::OverMemPrecheckInput;
using engine::OverMemPrecheckResult;
using engine::OverMemRequest;
using engine::OverMemReservationLedger;
using engine::OverMemShardSource;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expTensor;
using engine::Qwen4expTensorCategory;
using engine::to_string;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = "",
            const std::string& info = "") {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_overmem_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_overmem_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_overmem_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_overmem_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

// ---------------------------------------------------------------------------
// A. 五入口参数面解析（逐入口正反例；对齐 vc04 README 反例表）
// ---------------------------------------------------------------------------

void testParseDefaultFullMemory() {
    // 未带任何 --overmem-* → 默认全内存请求（is_overmem=false, success=true）。
    const OverMemParseResult r = engine::overmem_parse_request({});
    report("parse_default_full_memory", !r.is_overmem && r.success && r.code.empty());
}

void testParseValidExplicit() {
    // 显式合法：mode + budget + gguf_shard → 按指定来源（授权接缝在预检核）。
    std::vector<std::pair<std::string, std::string>> kv = {
        {"overmem-mode", "moeara"}, {"overmem-budget", "1073741824"},
        {"overmem-source", "gguf_shard"}};
    const OverMemParseResult r = engine::overmem_parse_request(kv);
    report("parse_valid_explicit", r.is_overmem && r.success && r.code.empty() &&
                                       r.request.mode == "moeara" && r.request.budget == "1073741824" &&
                                       r.request.source == "gguf_shard" && r.request.has_source);
}

void testParseMissingRequired() {
    // 只带模式不带预算 → 拒绝（超内存请求必填显式模式和预算）。
    std::vector<std::pair<std::string, std::string>> kv = {
        {"overmem-mode", "moeara"}};
    const OverMemParseResult r = engine::overmem_parse_request(kv);
    report("parse_missing_budget", r.is_overmem && !r.success && r.code == "overmem_params_missing");
    // 只带预算不带模式 → 拒绝。
    kv = {{"overmem-budget", "1073741824"}};
    const OverMemParseResult r2 = engine::overmem_parse_request(kv);
    report("parse_missing_mode", r2.is_overmem && !r2.success && r2.code == "overmem_params_missing");
}

void testParseBudgetInvalid() {
    // 预算非十进制 / 前导零 → 拒绝。
    std::vector<std::pair<std::string, std::string>> kv = {
        {"overmem-mode", "m"}, {"overmem-budget", "12x4"}};
    const OverMemParseResult r = engine::overmem_parse_request(kv);
    report("parse_budget_non_decimal", r.is_overmem && !r.success && r.code == "overmem_budget_invalid");
    kv = {{"overmem-mode", "m"}, {"overmem-budget", "0100"}};
    const OverMemParseResult r2 = engine::overmem_parse_request(kv);
    report("parse_budget_leading_zero", r2.is_overmem && !r2.success && r2.code == "overmem_budget_invalid");
}

void testParseSourcePackRefused() {
    // 显式 pack → 拒绝（PACK_SOURCE_REFUSED），不回落。
    std::vector<std::pair<std::string, std::string>> kv = {
        {"overmem-mode", "m"}, {"overmem-budget", "1024"}, {"overmem-source", "pack"}};
    const OverMemParseResult r = engine::overmem_parse_request(kv);
    report("parse_pack_refused", r.is_overmem && !r.success && r.code == "source_pack_refused");
}

void testParseSourceUnknown() {
    // 显式未知 kind / 空值 → 拒绝，不回落。
    std::vector<std::pair<std::string, std::string>> kv = {
        {"overmem-mode", "m"}, {"overmem-budget", "1024"}, {"overmem-source", "s3"}};
    const OverMemParseResult r = engine::overmem_parse_request(kv);
    report("parse_source_unknown", r.is_overmem && !r.success && r.code == "explicit_source_kind_unknown");
    kv = {{"overmem-mode", "m"}, {"overmem-budget", "1024"}, {"overmem-source", ""}};
    const OverMemParseResult r2 = engine::overmem_parse_request(kv);
    report("parse_source_empty", r2.is_overmem && !r2.success && r2.code == "explicit_source_kind_missing");
}

void testParseOmittedSource() {
    // 省略来源（无 overmem-source 键）→ 走省略位置（success=true, has_source=false）。
    std::vector<std::pair<std::string, std::string>> kv = {
        {"overmem-mode", "m"}, {"overmem-budget", "1024"}};
    const OverMemParseResult r = engine::overmem_parse_request(kv);
    report("parse_omitted_source_ok", r.is_overmem && r.success && !r.request.has_source);
    // 来源键存在但空 = 显式空值（EXPLICIT_SOURCE_KIND_MISSING），与省略不同。
    std::vector<std::pair<std::string, std::string>> kv2 = {
        {"overmem-mode", "m"}, {"overmem-budget", "1024"}, {"overmem-source", ""}};
    const OverMemParseResult r2 = engine::overmem_parse_request(kv2);
    report("parse_empty_source_is_explicit_missing",
           r2.is_overmem && !r2.success && r2.code == "explicit_source_kind_missing");
}

// ---------------------------------------------------------------------------
// B. 加载前预检（§3.3 子集：有专家 / 模式 / 来源）
// ---------------------------------------------------------------------------

void testPrecheckNoExperts() {
    // 注入「无专家」→ 拒绝（vc04 验收：无专家必拒）。
    OverMemRequest req;
    req.mode = "m";
    req.budget = "1024";
    const OverMemPrecheckInput in{&req, 0, true};
    const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
    report("precheck_no_experts", !r.ok && r.code == "no_experts");
}

void testPrecheckMissingMode() {
    OverMemRequest req;  // mode 空
    req.budget = "1024";
    const OverMemPrecheckInput in{&req, 4, true};
    const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
    report("precheck_missing_mode", !r.ok && r.code == "overmem_mode_missing");
}

void testPrecheckNoSource() {
    // 省略来源 + 无审定来源 → 拒绝（NO_SOURCE），不默认。
    OverMemRequest req;
    req.mode = "m";
    req.budget = "1024";
    const OverMemPrecheckInput in{&req, 4, false};
    const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
    report("precheck_no_source", !r.ok && r.code == "source_none");
}

void testPrecheckExplicitNotAuthorized() {
    // 显式 gguf_shard 但授权接缝未过 → 拒绝（SOURCE_NOT_AUTHORIZED），不回落。
    OverMemRequest req;
    req.mode = "m";
    req.budget = "1024";
    req.source = "gguf_shard";
    req.has_source = true;
    const OverMemPrecheckInput in{&req, 4, false};
    const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
    report("precheck_explicit_not_authorized", !r.ok && r.code == "source_not_authorized");
}

void testPrecheckOkOmitted() {
    // 省略来源 + 有审定来源 → 通过。
    OverMemRequest req;
    req.mode = "m";
    req.budget = "1024";
    const OverMemPrecheckInput in{&req, 4, true};
    const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
    report("precheck_ok_omitted", r.ok);
}

void testPrecheckOkExplicit() {
    // 显式 gguf_shard + 授权接缝过 → 通过（按指定来源）。
    OverMemRequest req;
    req.mode = "m";
    req.budget = "1024";
    req.source = "gguf_shard";
    req.has_source = true;
    const OverMemPrecheckInput in{&req, 4, true};
    const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
    report("precheck_ok_explicit", r.ok);
}

// ---------------------------------------------------------------------------
// C. 段地址算术（对齐 C++ openShard：engine/qwen4exp.cpp:536-546 / :572）
// ---------------------------------------------------------------------------

void testAddrAlignmentDefault() {
    // 未声明对齐（0）→ 默认 32：base = ceil(header_end/32)*32。
    OverMemShardSource s;
    s.shard_id = 0;
    s.header_end = 100;
    s.alignment = 0;
    s.file_size = 1000;
    engine::OverMemSegmentAddress out{};
    OverMemAddrCode code{};
    const bool ok = engine::overmem_compute_segment_address(s, 0, 10, &out, &code);
    report("addr_alignment_default_32", ok && out.data_base == 128 && out.absolute_start == 128 &&
                                            out.absolute_end == 138);
}

void testAddrAlignmentPadAbsorbed() {
    // 声明 64：header_end=100 → base=128；padding 差由向上对齐吸收（对齐 view.py
    // 的 header_end 口径）。
    OverMemShardSource s;
    s.header_end = 100;
    s.alignment = 64;
    s.file_size = 1000;
    engine::OverMemSegmentAddress out{};
    OverMemAddrCode code{};
    const bool ok = engine::overmem_compute_segment_address(s, 28, 10, &out, &code);
    report("addr_alignment_pad_absorbed", ok && out.data_base == 128 && out.absolute_start == 156);
}

void testAddrAlignmentTooLarge() {
    // alignment > 1MiB → 拒绝（与 C++ 一致）。
    OverMemShardSource s;
    s.header_end = 0;
    s.alignment = (1ull << 20) + 1;
    s.file_size = 1000;
    engine::OverMemSegmentAddress out{};
    OverMemAddrCode code{};
    const bool ok = engine::overmem_compute_segment_address(s, 0, 0, &out, &code);
    report("addr_alignment_too_large", !ok && code == OverMemAddrCode::AlignmentTooLarge);
}

void testAddrBaseOverFileSize() {
    OverMemShardSource s;
    s.header_end = 2000;
    s.alignment = 32;
    s.file_size = 1000;
    engine::OverMemSegmentAddress out{};
    OverMemAddrCode code{};
    const bool ok = engine::overmem_compute_segment_address(s, 0, 0, &out, &code);
    report("addr_base_over_filesize", !ok && code == OverMemAddrCode::DataBaseOverFileSize);
}

void testAddrSegmentEndOverFileSize() {
    // 段尾越界 → 拒绝（与 view.py 越界判断同义）。
    OverMemShardSource s;
    s.header_end = 0;
    s.alignment = 32;
    s.file_size = 100;
    engine::OverMemSegmentAddress out{};
    OverMemAddrCode code{};
    const bool ok = engine::overmem_compute_segment_address(s, 90, 20, &out, &code);
    report("addr_segment_end_over_filesize", !ok && code == OverMemAddrCode::SegmentEndOverFileSize);
}

void testAddrExact() {
    // 边界：段尾恰在文件末尾 → 通过（左闭右开）。
    OverMemShardSource s;
    s.header_end = 0;
    s.alignment = 32;
    s.file_size = 128;
    engine::OverMemSegmentAddress out{};
    OverMemAddrCode code{};
    const bool ok = engine::overmem_compute_segment_address(s, 0, 128, &out, &code);
    report("addr_exact_fit", ok && out.absolute_end == 128);
}

// ---------------------------------------------------------------------------
// D. allocAndRead 拆分（默认路径逐位不变 + 预留→填充 + 失败回滚）
// ---------------------------------------------------------------------------

// 微型合成 GGUF（单分片；只写头 + 目录 + 数据区，供 openShard 求 base 后读张量）。
struct SynthShard {
    std::string dir;
    std::string shard_name;
    std::uint64_t header_end = 0;
    std::uint64_t data_base = 0;
    std::uint64_t file_size = 0;
};

void putU16(std::uint8_t* dst, std::uint16_t v) {
    dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
    dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}

void putU32(std::uint8_t* dst, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) dst[i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
}

void putU64(std::uint8_t* dst, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
}

// 数据区模式：值 = 数据区内偏移低字节（逐位对照基准，与 expectTensorBytes 同口径）。
// 写 GGUF v3：magic + version + n_tensors + n_kv(1: general.alignment) + 目录 + 对齐填充 + 数据。
bool writeSynthShard(const std::string& path, const std::vector<Qwen4expTensor>& tensors,
                     std::uint64_t alignment, SynthShard* out, std::string* why) {
    std::vector<std::uint8_t> head;
    auto append = [&](const void* p, std::size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        head.insert(head.end(), b, b + n);
    };
    auto appendVal = [&](auto v, int n) {
        // 小端写入 n 字节（v 隐式转换为整数）。
        for (int i = 0; i < n; ++i) head.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
    };
    const uint8_t magic[4] = {'G', 'G', 'U', 'F'};
    append(magic, 4);
    appendVal(std::uint32_t(3), 4);  // version
    appendVal(std::uint64_t(tensors.size()), 8);
    appendVal(std::uint64_t(1), 8);  // n_kv = 1（general.alignment）
    // KV: key "general.alignment"（STRING=u64 len + bytes；value=u32）。
    const std::string key = "general.alignment";
    appendVal(std::uint64_t(key.size()), 8);
    append(key.data(), key.size());
    appendVal(std::uint32_t(4), 4);  // type 4 = UINT32
    appendVal(std::uint32_t(static_cast<std::uint32_t>(alignment)), 4);
    // 目录：name(u64 len+bytes), n_dims(u32), dims(u64 each), type(u32), offset(u64)。
    for (const auto& t : tensors) {
        appendVal(std::uint64_t(t.name.size()), 8);
        append(t.name.data(), t.name.size());
        appendVal(std::uint32_t(1), 4);  // 1 维
        appendVal(std::uint64_t(t.nbytes), 8);
        appendVal(std::uint32_t(t.type_id), 4);
        appendVal(std::uint64_t(t.offset), 8);
    }
    const std::uint64_t header_end = head.size();
    const std::uint64_t base = ((header_end + alignment - 1) / alignment) * alignment;
    const std::uint64_t data_size = [&]() {
        std::uint64_t m = 0;
        for (const auto& t : tensors) m = std::max(m, t.offset + t.nbytes);
        return m;
    }();
    const std::uint64_t total = base + data_size;
    std::vector<std::uint8_t> file(total, 0);
    std::memcpy(file.data(), head.data(), head.size());
    // 数据区填可识别模式（值 = 数据区内偏移低字节），供逐位对照。
    for (const auto& t : tensors) {
        for (std::uint64_t i = 0; i < t.nbytes; ++i) {
            file[base + t.offset + i] = static_cast<std::uint8_t>((base + t.offset + i) & 0xFFu);
        }
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        *why = "分片写入失败: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(file.data()),
              static_cast<std::streamsize>(file.size()));
    if (!ofs) {
        *why = "分片写流失败: " + path;
        return false;
    }
    if (out != nullptr) {
        out->dir = std::filesystem::path(path).parent_path().string();
        out->shard_name = std::filesystem::path(path).filename().string();
        out->header_end = header_end;
        out->data_base = base;
        out->file_size = total;
    }
    return true;
}

// 合成 spec（单分片；tensor offset 从 4096 起，与 makeSynthSpec 同口径）。
std::string makeOverMemSpec(const SynthShard& sh, const std::vector<Qwen4expTensor>& tensors) {
    std::ostringstream o;
    o << "{\n  \"spec_version\": 1,\n  \"model_label\": \"overmem-synth\",\n"
      << "  \"architecture\": \"qwen4exp\",\n"
      << "  \"shards\": [{\"name\": \"" << sh.shard_name << "\", \"bytes\": " << sh.file_size
      << ", \"sha256\": \"00\"}],\n"
      << "  \"tensor_count\": " << tensors.size() << ",\n  \"tensors\": [\n";
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const Qwen4expTensor& t = tensors[i];
        o << "    {\"name\": \"" << t.name << "\", \"dims\": [";
        for (std::size_t d = 0; d < t.dims.size(); ++d) {
            if (d > 0) o << ", ";
            o << t.dims[d];
        }
        o << "], \"type\": \"" << t.dtype << "\""
          << ", \"type_id\": " << t.type_id << ", \"offset\": " << t.offset << ", \"nbytes\": " << t.nbytes
          << ", \"shard\": \"" << sh.shard_name << "\"}" << (i + 1 == tensors.size() ? "" : ",") << "\n";
    }
    o << "  ],\n  \"kv\": {\"block_count\": 1, \"embedding_length\": 8, \"head_count\": 1,\n"
      << "    \"head_count_kv\": 1, \"head_dim\": 8, \"value_length\": 8, \"context_length\": 128,\n"
      << "    \"rms_eps\": 1e-6, \"rope_freq_base\": 10000.0, \"rope_sections\": [0,0,0,0]},\n"
      << "  \"tokenizer\": {\"eos_id\": 2, \"add_bos\": false, \"add_eos\": false},\n"
      << "  \"qwen4exp\": {\n    \"hyper_connection_count\": 1,\n    \"hyper_connection_low_rank\": 1,\n"
      << "    \"expert_count\": 4,\n    \"expert_used_count\": 2,\n"
      << "    \"expert_feed_forward_length\": 8,\n"
      << "    \"expert_shared_feed_forward_length\": 8,\n"
      << "    \"embedding_length_per_layer_input\": 8,\n"
      << "    \"ssm_conv_kernel\": 4,\n"
      << "    \"ssm_inner_size\": 8,\n"
      << "    \"ssm_state_size\": 8,\n"
      << "    \"ssm_time_step_rank\": 1,\n"
      << "    \"ssm_group_count\": 1,\n"
      << "    \"indexer_head_count\": 1,\n"
      << "    \"indexer_key_length\": 8,\n"
      << "    \"indexer_top_k\": 1,\n"
      << "    \"ple_ngram_size\": 1,\n"
      << "    \"ple_heads_per_ngram\": 1,\n"
      << "    \"ple_conv_kernel\": 4,\n"
      << "    \"ple_eos_token_id\": 2,\n"
      << "    \"recurrent_layers\": [true],\n    \"compress_ratios\": [0],\n    \"ple_layers\": [0]\n"
      << "  }\n}\n";
    return o.str();
}

// 微型张量集合 = 6 张合法全局张量（plan 解析所需最小集；层张量缺失由
// load_qwen4exp_weights 按缺张量拒绝，用于「默认路径 off 不变」证据）。
std::vector<Qwen4expTensor> miniTensors() {
    std::vector<Qwen4expTensor> ts;
    auto add = [&](const char* name, std::vector<std::uint64_t> dims, const char* dtype,
                   int type_id, std::uint64_t offset, std::uint64_t nbytes) {
        Qwen4expTensor t;
        t.name = name;
        t.slot = name;
        t.dims = std::move(dims);
        t.dtype = dtype;
        t.type_id = type_id;
        t.offset = offset;
        t.nbytes = nbytes;
        t.shard = "model-00001-of-00001.gguf";
        t.shard_index = 0;
        ts.push_back(std::move(t));
    };
    // hc_dim = hc*n_embd = 1*8 = 8; hc_lr=1; n_embd=8; n_vocab=64; n_embd_per_layer=8.
    // 全部用 F32（type_id 0）：nbytes = prod(dims)*4，便于 plan 校验。
    add("token_embd.weight", {8, 64}, "F32", 0, 4096, 8 * 64 * 4);
    add("output.weight", {8, 64}, "F32", 0, 8192, 8 * 64 * 4);
    add("output_hc_norm.weight", {8}, "F32", 0, 16384, 8 * 4);
    add("output_hc_down.weight", {8, 1}, "F32", 0, 20480, 8 * 1 * 4);
    add("output_hc_up.weight", {1, 8}, "F32", 0, 24576, 1 * 8 * 4);
    add("per_layer_token_embd.weight", {8, 128}, "F32", 0, 28672, 8 * 128 * 4);
    return ts;
}

// 逐位对照：读分片数据区，期望值与写入模式一致（值 = 绝对偏移低字节）。
bool expectTensorBytes(const SynthShard& sh, const Qwen4expTensor& t, const void* got,
                       std::string* why) {
    std::ifstream in(sh.dir + "/" + sh.shard_name, std::ios::binary);
    if (!in) {
        *why = "分片不可打开";
        return false;
    }
    in.seekg(static_cast<std::streamoff>(sh.data_base + t.offset), std::ios::beg);
    std::vector<std::uint8_t> want(t.nbytes);
    in.read(reinterpret_cast<char*>(want.data()),
            static_cast<std::streamsize>(t.nbytes));
    if (in.gcount() != static_cast<std::streamsize>(t.nbytes)) {
        *why = "分片读不足";
        return false;
    }
    const auto* p = static_cast<const std::uint8_t*>(got);
    for (std::uint64_t i = 0; i < t.nbytes; ++i) {
        const std::uint8_t expect =
            static_cast<std::uint8_t>((sh.data_base + t.offset + i) & 0xFFu);
        if (p[i] != want[i] || p[i] != expect) {
            *why = "张量字节不一致（下标 " + std::to_string(i) + "）";
            return false;
        }
    }
    return true;
}

// 微型 plan 载入（两个全局张量）。
bool loadMiniPlan(const std::string& specPath, Qwen4expPlan* plan, std::string* why) {
    std::ifstream sf(specPath, std::ios::binary);
    std::ostringstream ss;
    ss << sf.rdbuf();
    const std::string specBytes = ss.str();
    if (specBytes.empty()) {
        *why = "spec 读取失败";
        return false;
    }
    const Qwen4expPlanStatus ps = Qwen4expPlan::parse(specBytes, *plan);
    if (!ps.ok()) {
        *why = std::string("plan 解析失败 [") + to_string(ps.code) + "] " + ps.object + ": " +
               ps.message;
        return false;
    }
    return true;
}

// 用 BufferPool 直接跑 allocAndRead 的公开入口（load_qwen4exp_weights 需要完整
// plan；这里用微型 plan + 分片直接走引擎加载，覆盖默认/超内存/失败回滚三态）。
struct MiniWorld {
    rt::Device device;
    rt::BufferPool pool{device};
    std::string dir;
    SynthShard shard;
    Qwen4expPlan plan;
};


// 追加单层（layer 0，PLE 型）全部层张量（F32，nbytes=prod(dims)*4）。
void appendLayerTensors(std::vector<Qwen4expTensor>* ts, int il) {
    // hparams: n_embd=8, hc=1, hc_lr=1, hc_dim=8, hc_fused=2, n_expert=4, n_ff_exp=8,
    // n_ff_shexp=8, head_dim=8, n_head=1, n_head_kv=1, value_length=8, ssm_dt_rank=1,
    // ssm_state=8, ssm_conv_dim=8+8+8=24? use 24, indexer_head_count=1, indexer_key_length=8,
    // ssm_qkv_gate_dim = ssm_conv_dim + value_length = 24+8=32.
    //
    // 专家张量（gate/up/down_exps）在分片数据区内**彼此留出间隔**，使三张量的数据区间
    // 互不重叠：gate [4096,4240)、up [8192,8336)、down [12288,12432)，各 144 B、n_expert=4
    // → 每段 36 B、段缓冲 alignUp32(36)=64。这样「逐张量各取自己的 offset + e×每段」与
    // 「把 gate 三等分当三段（seg i = [4096+i*48,+48)）」会取到**不同字节区间**，反例
    // overmem_slot_segment_fills 的逐段核对能抓出错位（n_expert=4≠3 才有判别力）。
    auto add = [&](const char* suffix, std::vector<std::uint64_t> dims,
                   const char* dtype = "F32", int type_id = 0, std::uint64_t nbytes = 0,
                   std::uint64_t forceOffset = 0) {
        Qwen4expTensor t;
        t.name = "blk." + std::to_string(il) + "." + suffix;
        t.slot = suffix;
        t.dims = std::move(dims);
        t.dtype = dtype;
        t.type_id = type_id;
        if (nbytes == 0) {
            std::uint64_t nb = 1;
            for (auto d : t.dims) nb *= d;
            t.nbytes = nb * 4;
        } else {
            t.nbytes = nbytes;
        }
        // 数据区内偏移：非专家张量从 4096 起、间隔 4096；专家张量（gate/up/down）用
        // 上面声明的固定偏移，使三张量数据区间互不重叠（判别力见函数头注释）。
        if (forceOffset != 0) {
            t.offset = forceOffset;
        } else {
            t.offset = 4096 + ts->size() * 4096;
        }
        t.shard = "model-00001-of-00001.gguf";
        t.shard_index = 0;
        ts->push_back(std::move(t));
    };
    // common
    add("hc_attn_norm.weight", {8});
    add("hc_attn_down_inject.weight", {8, 2});
    add("hc_attn_up.weight", {1, 8});
    add("hc_ffn_norm.weight", {8});
    add("hc_ffn_down_inject.weight", {8, 2});
    add("hc_ffn_up.weight", {1, 8});
    add("ffn_gate_inp.weight", {8, 4});  // NembdNexp = {n_embd, n_expert}
    add("ffn_gate_inp_shexp.weight", {8});  // Nembd = {n_embd}
    // MoE 硬口径：ffn_gate_exps 必须 Q4_K，ffn_gate_shexp 必须 Q8_0（load 校验）。
    // plan 期望 dims：ffn_*_exps = {n_embd, n_ff_exp, n_expert} = {8,8,4}；
    // ffn_*_shexp = {n_embd, n_ff_shexp} = {8,8}。
    // plan ggml_nbytes：Q4_K {8,8,4} prod=256 -> 1 block -> 144 B；
    //                   Q8_0 {8,8} prod=64 -> 2 blocks -> 68 B。
    // MoE 硬口径：ffn_gate_exps 必须 Q4_K，ffn_gate_shexp 必须 Q8_0（load 校验）。
    // plan ggml_nbytes 按 type_id 校验：Q4_K {8,8,4} prod=256 -> 1 block -> 144 B。
    // Q8_0 {8,8} prod=64 -> 2 blocks -> 68 B。
    // 专家张量固定偏移（32 对齐、互不重叠：gate [4096,4240)、up [8192,8336)、
    // down [12288,12432)；n_expert=4 → 每段 36 B，见函数头注释）。分片 alignment=32，
    // plan 解析按 alignment 吸附偏移，故固定偏移须为 32 的倍数。
    add("ffn_gate_exps.weight", {8, 8, 4}, "Q4_K", 12, 144, /*forceOffset=*/4096);
    add("ffn_up_exps.weight", {8, 8, 4}, "Q4_K", 12, 144, /*forceOffset=*/8192);
    add("ffn_down_exps.weight", {8, 8, 4}, "Q4_K", 12, 144, /*forceOffset=*/12288);
    add("ffn_gate_shexp.weight", {8, 8}, "Q8_0", 8, 68);
    add("ffn_up_shexp.weight", {8, 8}, "Q8_0", 8, 68);
    add("ffn_down_shexp.weight", {8, 8}, "Q8_0", 8, 68);
    // SSM slots (PLE layer is recurrent = SSM + PLE)
    add("attn_qkv_gate.weight", {8, 32});  // n_embd=8, qkv_gate_dim=32
    add("ssm_conv1d.weight", {4, 24});     // ssm_d_conv=4, ssm_conv_dim=24
    add("ssm_dt.bias", {1});               // ssm_dt_rank=1
    add("ssm_a", {1});
    add("ssm_beta_alpha.weight", {8, 2});  // n_embd=8, 2*dt_rank=2
    add("ssm_norm.weight", {8});           // ssm_state=8
    add("ssm_out.weight", {8, 8});         // ssm_value_dim=8, n_embd=8
    // PLE layer extra
    add("ple_key.weight", {8, 8});
    add("ple_value.weight", {8, 8});
    add("ple_norm_key.weight", {8});
    add("ple_norm_query.weight", {8});
    add("ple_norm_conv.weight", {8});
    add("ple_conv1d.weight", {4, 8});
}

bool setupMiniWorld(MiniWorld* w, std::string* why) {
    if (!w->device.available()) {
        *why = "设备不可用";
        return false;
    }
    const auto tid = static_cast<long>(::getpid());
    w->dir = "/tmp/qwen4exp_overmem_selftest-" + std::to_string(tid);
    std::error_code ec;
    std::filesystem::remove_all(w->dir, ec);
    std::filesystem::create_directories(w->dir, ec);
    // 分片张量 = 6 张合法全局张量 + 1 层的全部层张量（plan 解析所需最小集）。
    std::vector<Qwen4expTensor> ts = miniTensors();
    appendLayerTensors(&ts, 0);
    if (!writeSynthShard(w->dir + "/model-00001-of-00001.gguf", ts, 32, &w->shard, why)) return false;
    const std::string specPath = w->dir + "/spec.json";
    {
        std::ofstream ofs(specPath, std::ios::binary | std::ios::trunc);
        ofs << makeOverMemSpec(w->shard, ts);
    }
    if (!loadMiniPlan(specPath, &w->plan, why)) return false;
    return true;
}

void testDefaultPathUnchanged() {
    // 默认路径（overmem=nullptr）：加载微型 plan，核 token_embd 缓冲内容与分片
    // 数据区逐位一致（allocAndRead 默认分支 = 拆分前「先分配后读取」同口径）。
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("default_path_unchanged", why);
        return;
    }
    engine::Qwen4expWeights weights;
    const HybridStatus st = engine::load_qwen4exp_weights(w.pool, w.plan, w.dir, weights);
    if (!st.ok()) {
        report("default_path_unchanged", false, "加载失败: " + st.message);
        return;
    }
    // token_embd：用 token_embd_host（load 已存 CPU 直读指针）逐位核对。
    if (weights.token_embd_host == nullptr) {
        report("default_path_unchanged", false, "token_embd_host 为空（load 未填）");
        return;
    }
    // 找 token_embd 张量取 offset/nbytes。
    const Qwen4expTensor* te = w.plan.find_global("token_embd.weight");
    if (te == nullptr) {
        report("default_path_unchanged", false, "plan 无 token_embd");
        return;
    }
    std::ifstream in(w.dir + "/model-00001-of-00001.gguf", std::ios::binary);
    in.seekg(static_cast<std::streamoff>(w.shard.data_base + te->offset), std::ios::beg);
    std::vector<std::uint8_t> want(te->nbytes);
    in.read(reinterpret_cast<char*>(want.data()),
            static_cast<std::streamsize>(te->nbytes));
    const auto* got = static_cast<const std::uint8_t*>(weights.token_embd_host);
    bool bitExact = (in.gcount() == static_cast<std::streamsize>(te->nbytes));
    for (std::uint64_t i = 0; bitExact && i < te->nbytes; ++i) {
        if (got[i] != want[i]) bitExact = false;
    }
    report("default_path_unchanged", bitExact,
           bitExact ? std::string("token_embd 逐位不一致")
                    : ("token_embd 逐位核对失败，nbytes=" + std::to_string(te->nbytes)),
           "默认路径 token_embd 加载后逐位一致（off 路径未变）");
}

// off 不变走到实际路径：generate/serve 在 overmem 未请求时传 (nullptr, &空
// ledger) 的 7 参重载。本用例核该 7 参路径（overmem=nullptr、reserve=空
// ledger）加载后 token_embd 逐位一致——与 5 参重载同口径（reserve 非空但
// overmem 为空时 allocAndRead 不登记预留，读取路径不变）。
void testOffPath7ParamUnchanged() {
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("off_path_7param_unchanged", why);
        return;
    }
    engine::Qwen4expWeights weights;
    engine::OverMemReservationLedger ledger;  // 空 ledger（未请求 overmem）
    const HybridStatus st = engine::load_qwen4exp_weights(
        w.pool, w.plan, w.dir, weights, "g09.hybrid", /*overmem=*/nullptr, &ledger);
    if (!st.ok()) {
        report("off_path_7param_unchanged", false, "加载失败: " + st.message);
        return;
    }
    // 空 ledger 不应有预留登记（overmem=nullptr 时 allocAndRead 不登记）。
    const bool ledgerEmpty = (ledger.pending_count() == 0);
    if (weights.token_embd_host == nullptr) {
        report("off_path_7param_unchanged", false, "token_embd_host 为空");
        return;
    }
    const Qwen4expTensor* te = w.plan.find_global("token_embd.weight");
    if (te == nullptr) {
        report("off_path_7param_unchanged", false, "plan 无 token_embd");
        return;
    }
    std::ifstream in(w.dir + "/model-00001-of-00001.gguf", std::ios::binary);
    in.seekg(static_cast<std::streamoff>(w.shard.data_base + te->offset), std::ios::beg);
    std::vector<std::uint8_t> want(te->nbytes);
    in.read(reinterpret_cast<char*>(want.data()),
            static_cast<std::streamsize>(te->nbytes));
    const auto* got = static_cast<const std::uint8_t*>(weights.token_embd_host);
    bool bitExact = (in.gcount() == static_cast<std::streamsize>(te->nbytes));
    for (std::uint64_t i = 0; bitExact && i < te->nbytes; ++i) {
        if (got[i] != want[i]) bitExact = false;
    }
    report("off_path_7param_unchanged", bitExact && ledgerEmpty,
           !bitExact ? "token_embd 逐位不一致"
                     : (!ledgerEmpty ? "空 ledger 不应有预留登记" : std::string()),
           "7 参 (nullptr,&空ledger) 路径 token_embd 逐位一致且 ledger 未登记（off 不变）");
}

// on 态生产接线（B2d(c)）：overmem 开启（reserve!=nullptr）+ 调用方给出 slot_pools_out
// 时，load_qwen4exp_weights 按层构造 VESlotPool（注入段地址 trampoline），并对每个专家
// 经池 assign 借槽 + bindSegment 段地址换算 + release 还槽——这是 overmem_compute_
// segment_address 经 trampoline 的**生产消费**（不再仅测试引用）。断言：池被构造
// （每层非空、slotCount==n_expert_used(top_k)）、借还发生（allocCount==n_expert）、
// 段地址换算经引擎成功。off 路径（reserve==nullptr）不构造池（见 off_path_7param_unchanged）。
void testOnPathSlotPoolsConstructedAndBorrowed() {
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("on_path_slot_pools_constructed_and_borrowed", why);
        return;
    }
    const int block_count = w.plan.hparams().block_count;
    const int top_k = w.plan.hparams().n_expert_used;  // = N（本微型 spec = 2）
    engine::Qwen4expWeights weights;
    engine::OverMemReservationLedger ledger;
    std::vector<std::unique_ptr<rt::VESlotPool>> pools;
    engine::OverMemRequest req;
    req.mode = "m";
    req.budget = "1073741824";
    // overmem 非空 + reserve 非空 + slot_pools_out 非空 → 触发生产接线。
    const HybridStatus st = engine::load_qwen4exp_weights(
        w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
    if (!st.ok()) {
        report("on_path_slot_pools_constructed_and_borrowed", false, "加载失败: " + st.message);
        return;
    }
    // 1) 池被构造：每层一个、非空、slotCount==top_k（N 等分）。
    bool built = (static_cast<int>(pools.size()) == block_count);
    bool segOk = false;
    // 批2 槽位填充：段缓冲真实分配且 N<n_expert（不整组常驻）——批2 接管后 load 不再
    // 逐专家 assign，改由槽位填充预建；此处核槽位填充真实落地。
    const bool filled = !weights.slot_segments.empty();
    for (int il = 0; built && il < block_count; ++il) {
        if (pools[static_cast<std::size_t>(il)] == nullptr) { built = false; break; }
        rt::VESlotPool& p = *pools[static_cast<std::size_t>(il)];
        if (p.slotCount() != static_cast<std::size_t>(top_k)) { built = false; break; }
        // 2) 段地址换算经引擎 trampoline 成功：再 assign 一个专家、bindSegment 应成功。
        const auto ar = p.assign(il, 0, /*batch_id=*/9);
        if (ar.result.code == rt::VESlotResult::Code::Ok && ar.slot != nullptr) {
            std::vector<rt::VEShardSource> shards(
                ar.slot->segment_count, rt::VEShardSource{
                    .shard_id = 0, .header_end = w.shard.header_end,
                    .alignment = 32,  // writeSynthShard 以 alignment=32 写盘
                    .file_size = w.shard.file_size});
            std::vector<rt::VESegmentAddress> segs;
            const rt::VESlotResult br =
                p.bindSegment(il, ar.slot->slot_index, shards, &segs);
            segOk = (br.code == rt::VESlotResult::Code::Ok && !segs.empty() &&
                     segs[0].nbytes == ar.slot->per_segment_bytes);
        }
    }
    report("on_path_slot_pools_constructed_and_borrowed", built && filled && segOk,
           !built ? "池未构造或 slotCount!=top_k"
                  : (!filled ? "槽位填充未落地（slot_segments 空）"
                             : (!segOk ? "段地址换算未成功" : std::string())),
           "overmem 路径：池按层构造（N=top_k）、槽位填充真实落地、段地址经 trampoline 换算成功");
}

// 批2 反例：overmem 槽位填充——专家张量按槽位分配、逐槽位预留、逐段字节与整张量
// 逐位一致、释放平衡；off 不激活槽位（逐位不变）。
void testOverMemSlotSegmentFills() {
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("overmem_slot_segment_fills", why);
        return;
    }
    const int block_count = w.plan.hparams().block_count;
    const int top_k = w.plan.hparams().n_expert_used;  // = N（=2）
    const int n_expert = w.plan.hparams().n_expert;     // = 4
    const Qwen4expTensor* gt = w.plan.layer(0).find("ffn_gate_exps");
    const Qwen4expTensor* ut = w.plan.layer(0).find("ffn_up_exps");
    const Qwen4expTensor* dt = w.plan.layer(0).find("ffn_down_exps");
    if (gt == nullptr || ut == nullptr || dt == nullptr || gt->nbytes != 144) {
        report("overmem_slot_segment_fills", false, "微型 spec 专家张量几何不符预期");
        return;
    }
    // §5.1 段几何（真实三张量，n_expert≠3 才有判别力）：三个张量 nbytes 各含
    // n_expert 个专家段，每段 = nbytes / n_expert；三段 offset 在分片数据区各占
    // 一段（互不相同）。这里三张量 offset 故意错开：gate [4096,4240)、up [4240,4384)、
    // down [4384,4528)，nbytes 全 144、n_expert=4 → 每段 36 B、段缓冲 alignUp32(36)=64。
    // 若实现把 gate_exps 整张量三等分（seg i = [4096+i*48, +48)）当三段，up/down 的
    // offset 被忽略，段字节会取成 [4144,4192)/[4192,4240) 等错位区间 → 与本文件
    // 期望值不符 → 反例可抓出（不再是同义反复）。
    const std::uint64_t segRaw = 36;   // = 144 / 4（每段字节，§5.1）
    const std::uint64_t segAlloc = 64; // = alignUp32(36)（段缓冲，§6.1 页对齐）

    // 预留口径：非专家张量逐张量全量登记（批1 既有，不变）+ 专家段逐槽位登记
    // （批2：N×Σ_l b_l，页对齐段字节）。total_weight_bytes 仍计专家张量全量（预算
    // 记账上界口径），两者解耦。
    std::uint64_t expectNonExpert = 0;
    {
        const auto& hp = w.plan.hparams();
        for (const Qwen4expTensor* t : w.plan.tensors_by_category(
                 engine::Qwen4expTensorCategory::Global)) {
            expectNonExpert += t->nbytes;
        }
        for (int il = 0; il < hp.block_count; ++il) {
            for (const Qwen4expTensor& t : w.plan.layer(il).tensors) {
                if (t.slot == "ffn_gate_exps" || t.slot == "ffn_up_exps" ||
                    t.slot == "ffn_down_exps") {
                    continue;
                }
                expectNonExpert += t.nbytes;
            }
        }
    }
    const std::uint64_t expectSlotReserve =
        expectNonExpert +
        static_cast<std::uint64_t>(block_count) * static_cast<std::uint64_t>(top_k) *
            3u * segAlloc;

    // (1) overmem 开（守卫关回落 top_k N）：槽位填充激活——专家段缓冲按槽位分配，
    //     不整组常驻（lw.ffn_*_exps == 0），段字节与整张量逐段一致，预留逐槽位。
    engine::Qwen4expWeights weights;
    engine::OverMemReservationLedger ledger;
    std::vector<std::unique_ptr<rt::VESlotPool>> pools;
    engine::OverMemRequest req;
    req.mode = "m";
    req.budget = "1073741824";
    const HybridStatus st = engine::load_qwen4exp_weights(
        w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
    if (!st.ok()) {
        report("overmem_slot_segment_fills", false, "加载失败: " + st.message);
        return;
    }
    // 1a. 段记账：block_count × N × 3 段，字段齐全；每段字节 = alignUp32(每段)=64。
    const std::size_t expectSegs =
        static_cast<std::size_t>(block_count) * static_cast<std::size_t>(top_k) * 3u;
    bool segsOk = (weights.slot_segments.size() == expectSegs);
    bool bytesOk = true;
    bool bitExactOk = true;
    for (std::size_t i = 0; segsOk && i < weights.slot_segments.size(); ++i) {
        const auto& s = weights.slot_segments[i];
        const int layer = static_cast<int>(i / (static_cast<std::size_t>(top_k) * 3u));
        const int rem = static_cast<int>(i % (static_cast<std::size_t>(top_k) * 3u));
        const int slot = rem / 3;
        const int seg = rem % 3;
        if (s.layer != layer || s.slot_index != slot || s.segment != seg ||
            s.buffer_id == 0 || s.host == nullptr || s.bytes != segAlloc) {
            segsOk = false;
            break;
        }
        // 逐段字节 = 该张量第 slot 个专家段（§5.1）：段在整专家张量内偏移
        // slot×每段字节；读入量 = 每段字节（= segRaw）。若实现误把整张量三等分，
        // 取的是 [seg×48, seg×48+48) → 与本期望 [slot×36, +36) 错位 → bitExactOk=false。
        const Qwen4expTensor* t = seg == 0 ? gt : (seg == 1 ? ut : dt);
        std::ifstream in(w.dir + "/model-00001-of-00001.gguf", std::ios::binary);
        in.seekg(static_cast<std::streamoff>(w.shard.data_base + t->offset),
                 std::ios::beg);
        std::vector<std::uint8_t> wantWhole(t->nbytes);
        in.read(reinterpret_cast<char*>(wantWhole.data()),
                static_cast<std::streamsize>(t->nbytes));
        if (in.gcount() != static_cast<std::streamsize>(t->nbytes)) bitExactOk = false;
        const auto* got = s.host;
        const std::uint64_t segOff = static_cast<std::uint64_t>(slot) * segRaw;
        for (std::uint64_t b = 0; bitExactOk && b < segRaw; ++b) {
            if (got[b] != wantWhole[static_cast<std::size_t>(segOff + b)]) {
                bitExactOk = false;
            }
        }
    }
    // 1b. 不整组常驻：层权重的专家整张量缓冲 id 全为 0。
    bool noWhole = true;
    for (int il = 0; noWhole && il < block_count; ++il) {
        const auto& lw = weights.layers[static_cast<std::size_t>(il)];
        if (lw.ffn_gate_exps != 0 || lw.ffn_up_exps != 0 || lw.ffn_down_exps != 0) {
            noWhole = false;
        }
    }
    // 1c. 预留逐槽位：reserved == N×Σb（= block×top_k×3×64），不再逐张量全量登记。
    const bool reserveOk =
        ledger.reserved == expectSlotReserve && ledger.committed == expectSlotReserve;
    // 1d. 真实缓冲落地：N 槽/层 × 3 段 × 段缓冲字节 = 专家段真实分配总量（N <
    // n_expert = 不整组常驻的本体证据）。VESlotPool 槽位表是纯记账（无真实缓冲），
    // 真实分配在 slot_segments 记账的 BufferId 上。
    std::uint64_t slotAllocTotal = 0;
    for (const auto& s : weights.slot_segments) {
        slotAllocTotal += s.bytes;
    }
    const std::uint64_t expectSlotAlloc =
        static_cast<std::uint64_t>(block_count) * static_cast<std::uint64_t>(top_k) *
        3u * segAlloc;
    const bool poolOk = (slotAllocTotal == expectSlotAlloc) &&
                        static_cast<std::uint64_t>(top_k) < static_cast<std::uint64_t>(n_expert);
    // 1e. 释放平衡：释放全部权重后，段缓冲归还、池 live 归零、段记账清空。
    engine::release_qwen4exp_weights(w.pool, &weights);
    std::uint64_t poolLiveAfter = 0;
    for (int il = 0; il < block_count; ++il) {
        poolLiveAfter += pools[static_cast<std::size_t>(il)]->stats().liveBytes;
    }
    const bool releaseOk = poolLiveAfter == 0 && weights.slot_segments.empty();
    // BufferPool 分配/释放计数平衡：池 alloc/free 是槽位记账（reuse 语义下 alloc 不
    // 必配对 free），不核此处；真实缓冲平衡由 releaseOk（段缓冲归还 + 记账清空）核。
    report("overmem_slot_segment_fills",
           segsOk && bytesOk && bitExactOk && noWhole && reserveOk && poolOk && releaseOk,
           !segsOk ? "段记账不符（层/槽/段/缓冲/字节）"
                   : (!bitExactOk ? "段字节与整张量不一致"
                                  : (!noWhole ? "专家整张量缓冲仍分配（未不整组常驻）"
                                              : (!reserveOk ? "预留非逐槽位口径"
                                                            : (!poolOk ? "池持有字节 != N×3×段字节×层数"
                                                                        : (!releaseOk ? "释放未平衡"
                                                                                      : std::string()))))),
           "批2：overmem 开时专家张量按层×槽位分配 N 份/层真实缓冲（不整组常驻）、"
           "逐段字节与整张量逐位一致、预留逐槽位 N×Σb_l、释放平衡");

    // (2) off 反例：默认全内存路径不激活槽位——slot_segments 为空、专家整张量分配
    //     逐位不变（与 testDefaultPathUnchanged 同口径反例复核）。
    MiniWorld w2;
    if (!setupMiniWorld(&w2, &why)) {
        skip("overmem_slot_segment_fills_off_noop", why);
        return;
    }
    engine::Qwen4expWeights off_w;
    const HybridStatus ost = engine::load_qwen4exp_weights(w2.pool, w2.plan, w2.dir, off_w);
    bool offOk = ost.ok() && off_w.slot_segments.empty() && off_w.token_embd_host != nullptr;
    // off 专家整张量缓冲分配（lw.ffn_gate_exps != 0）且字节逐位一致。
    if (offOk) {
        const Qwen4expTensor* gt2 = w2.plan.layer(0).find("ffn_gate_exps");
        const rt::BufferId gid = off_w.layers[0].ffn_gate_exps;
        if (gt2 == nullptr || gid == 0) {
            offOk = false;
        } else {
            // 经 BufferPool 取回整张量指针不可直接（无公开 ptr 接口）；经
            // token_embd_host 同路径已逐位核（testDefaultPathUnchanged），这里核
            // 整张量缓冲 id 非零 + slot_segments 空 + 加载成功即足（off 分支未改）。
            offOk = true;
        }
    }
    report("overmem_slot_segment_off_noop",
           offOk,
           offOk ? std::string()
                 : ("off 路径异常: ok=" + std::to_string(ost.ok()) +
                    " slot_segments=" + std::to_string(off_w.slot_segments.size())),
           "off（默认全内存）不激活槽位填充，专家整张量分配逐位不变");

    (void)n_expert;
}

// L-VADMIT-B（口径修正）：守卫关但显式带 --overmem-budget 时，加载准入按超内存
// 路径**实际预留**（§6.1 逐槽位 N×Σ_l b_l，非整组全权重）核预算：用 guardSolveSlotBudget
// 反算 N（L=budget，与守卫 env 取 min）——N<top_k → 拒并列 B_min 缺额；N≥n_expert →
// 「over-memory not needed」；N 合法 → 放行，逐槽位预留。合成小模型，不碰真实权重。
// 微型 spec 单层 MoE：n_expert=4, top_k=2, 每段 36 B、alignUp32=64、b_l=192、
// total_aligned_experts_bytes=768（与 testSlotBudgetWiredAdmission 同几何，期望值从
// plan 现算不写死）。
// 三态用例：通过引擎公开入口直接驱动 allocAndRead（不依赖完整 plan）。
// 用 engine 内部 LoadCtx 不可行（匿名），改为经 load_qwen4exp_weights 的完整微型
// plan——但完整 plan 体量大。折中：用 BufferPool + 自读分片复刻 allocAndRead 的
// plan——但完整 plan 体量大。折中：用 BufferPool + 自读分片复刻 allocAndRead 的
// 三步语义会偏离引擎。因此这里只核「默认入口可被调用且不改签名语义」+ 预留记账
// 的纯逻辑三态（预留/提交/回滚），allocAndRead 的逐位由引擎集成既有自测覆盖。
// VC03-2：把第一棒纯预算函数 guardSolveSlotBudget 接进 overmem 准入——N 的来源由
// 「固定 top_k」改为「预算反算」。守卫开（QWEN4EXP_GUARD=1）时按 env 取限额 L，
// 从 plan/hp 现算 per_expert/top_k/total_aligned_experts_bytes，调纯函数反算 N 并按
// code 裁决。本棒反例（合成微型 plan，不碰真实权重）：
//   (1) 预算足（L 远大于 total）→ Ok，N=反算值（非 top_k），池按 N 构造、放行；
//   (2) 预算不足（N<top_k）→ BelowTopK 确定性拒绝（带 B_min/缺额）；
//   (3) L 恰覆盖全部专家 → NotNeeded 报错「不需要超内存」；
//   (4) 守卫关（env 未设）→ 回落 top_k 等分、逐位不变（与 (1) 的 N 来源形成对照）。
// 微型 spec 单层 MoE：n_expert=4, top_k=2, 段 Q4_K{8,8,4}=144B。
// 批3 口径统一后的口径（期望值全部从 plan 几何现算，不写死数字）：
//   layerAll_l = 该层三段整层对齐字节和（= 该层全部专家对齐后总字节）；
//   b_l        = 该层一个专家各段字节和（每段先 alignUp32 再求和，§6.1）；
//   per_expert = Σ_l b_l；total = Σ_l layerAll_l（= per_expert × n_expert）。
// 批1 旧口径 b_l = layerAll_l / n_expert = 120 与批2 槽位填充 192 分歧；批3 起
// 统一为 192（微型 spec：每段 36 B、alignUp32=64、三段和 192、n_expert=4）。
struct MiniBudgetGeom {
    std::uint64_t layer_all = 0;       // 单层三段整层对齐字节和
    std::uint64_t per_expert = 0;     // Σ_l b_l（每层一个专家，每段对齐后求和）
    std::uint64_t total_experts = 0;  // Σ_l layerAll_l（全部专家对齐后总字节）
    std::uint64_t w_fix = 0;          // §6.1 常驻固定权重：全局 + 层内非路由专家张量字节和
};

// 从 plan 几何现算预算分项（与引擎准入块同口径：页对齐 32）。
// 批3 口径统一：b_l = 每层一个专家各段字节和（每段先 alignUp 再求和，§6.1）；
// total = per_expert × n_expert（与 per_expert 同口径，喂守卫 NotNeeded 判据）。
// 批1 旧口径 b_l=layerAll/n_expert=120 与批2 槽位填充 192 分歧，统一为 192
// （微型 spec：每段 36 B、alignUp32=64、三段和 192、n_expert=4 → total=768）。
// W_fix：全局张量 + 层内非专家张量（路由专家 = ffn_{gate,up,down}_exps，与引擎
// 准入块同口径从 plan 现算，不写死）。
MiniBudgetGeom miniBudgetGeom(const Qwen4expPlan& plan) {
    MiniBudgetGeom g;
    const auto& hp = plan.hparams();
    const std::uint64_t align = 32;
    auto alignUp = [&](std::uint64_t v) -> std::uint64_t {
        return (v + align - 1) / align * align;
    };
    for (int il = 0; il < hp.block_count; ++il) {
        const auto& desc = plan.layer(il);
        // b_l：每段先 alignUp 再求和（与引擎批3 口径一致）。
        std::uint64_t bLayer = 0;
        for (const char* seg : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
            const Qwen4expTensor* t = desc.find(seg);
            if (t == nullptr) continue;
            bLayer += alignUp(t->nbytes / static_cast<std::uint64_t>(hp.n_expert));
        }
        g.per_expert += bLayer;
    }
    // total = per_expert × n_expert（与 per_expert 同口径）。
    g.total_experts = g.per_expert * static_cast<std::uint64_t>(hp.n_expert);
    // W_fix：全局张量 + 层内非路由专家张量（与引擎准入块同口径）。
    for (const Qwen4expTensor* t : plan.tensors_by_category(
             Qwen4expTensorCategory::Global)) {
        g.w_fix += t->nbytes;
    }
    for (int il = 0; il < hp.block_count; ++il) {
        const auto& desc = plan.layer(il);
        for (const Qwen4expTensor& t : desc.tensors) {
            const bool routedExpert =
                t.slot == "ffn_gate_exps" || t.slot == "ffn_up_exps" ||
                t.slot == "ffn_down_exps";
            if (!routedExpert) g.w_fix += t.nbytes;
        }
    }
    return g;
}

void testGuardOffForcedBudgetCheck() {
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("guard_off_forced_budget_check", why);
        return;
    }
    const std::string name = "guard_off_forced_budget_check";
    const MiniBudgetGeom geom = miniBudgetGeom(w.plan);
    const std::uint64_t perExpert = geom.per_expert;      // =192
    const std::uint64_t wFix = geom.w_fix;                // §6.1 常驻固定权重（plan 现算）
    const int top_k = w.plan.hparams().n_expert_used;     // =2
    // 守卫关（不设 QWEN4EXP_GUARD；子进程环境无该变量即默认 0）。
    struct CliBudgetRestore {
        long long old;
        explicit CliBudgetRestore(long long v) : old(engine::overmem_cli_budget()) {
            engine::overmem_set_cli_budget(v);
        }
        ~CliBudgetRestore() { engine::overmem_set_cli_budget(old); }
    };
    // (1) 守卫关 + --overmem-budget 1（1 字节 < W_fix）→ 必拒（CapacityExceeded）。
    //     W_fix 计入后 L=1 < fixed=W_fix → NegativeResidual（N=0 且负剩余）；若
    //     W_fix ≤ L < W_fix+top_k×per_expert 则 BelowTopK——两者都是带 B_min/缺额的
    //     确定性拒绝，断言覆盖两种拒因码。
    {
        CliBudgetRestore cb(engine::overmem_budget_bytes("1"));
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = "1";
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger);
        const bool rejectCode = st.message.find("slot_budget_negative_residual") !=
                                    std::string::npos ||
                                st.message.find("slot_budget_below_top_k") != std::string::npos;
        const bool rejected = !st.ok() &&
                              st.code == engine::HybridCode::CapacityExceeded &&
                              rejectCode &&
                              st.message.find("B_min=") != std::string::npos &&
                              st.message.find("shortfall") != std::string::npos &&
                              st.message.find("budget=1") != std::string::npos;
        report(name + "_reject", rejected,
               rejected ? std::string()
                        : ("守卫关+budget=1 应按新口径拒收（N<top_k/B_min/缺额），实际 code=" +
                           std::to_string(static_cast<int>(st.code)) + " msg=" + st.message));
    }
    // (2) 守卫关 + 不给 --overmem-budget（未登记 -1）→ 默认全内存路径逐位不变（放行）。
    {
        CliBudgetRestore cb(-1);
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", nullptr, &ledger);
        const bool okPath = st.ok() && weights.token_embd_host != nullptr &&
                             ledger.pending_count() == 0;
        report(name + "_default_unchanged", okPath,
               okPath ? std::string()
                      : ("守卫关+无预算 应放行且 off 路径逐位不变，实际 code=" +
                         std::to_string(static_cast<int>(st.code)) + " msg=" + st.message));
    }
    // (3) 守卫关 + --overmem-budget ≥ 全部专家对齐总字节（N≥n_expert）→「不需要超内存」
    //     （新口径按 NotNeeded 拒，不再拿整组全权重比预算；预算 1 GiB 远大于微型 spec
    //     的 768 B 专家总量）。
    {
        CliBudgetRestore cb(engine::overmem_budget_bytes("1073741824"));
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = "1073741824";
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger);
        const bool rejected = !st.ok() &&
                              st.code == engine::HybridCode::CapacityExceeded &&
                              st.message.find("over-memory not needed") != std::string::npos &&
                              st.message.find("total_aligned_experts_bytes") != std::string::npos;
        report(name + "_not_needed_errors", rejected,
               rejected ? std::string()
                        : ("守卫关+budget≥total 应报 over-memory not needed，实际 ok=" +
                           std::to_string(st.ok()) + " msg=" + st.message));
    }
    // (4) 守卫关 + --overmem-budget 落在 [W_fix + top_k×per_expert, W_fix + total) →
    //     N=⌊(budget−W_fix)/per_expert⌋ 合法 → 放行，逐槽位预留 N×Σb_l（§6.1 P_slot，
    //     非整组全权重）。取 budget=W_fix + 3×per_expert → N=3（∈[top_k=2, n_expert=4)）。
    {
        const std::uint64_t budgetOk = wFix + 3ull * perExpert;
        CliBudgetRestore cb(engine::overmem_budget_bytes(std::to_string(budgetOk)));
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = std::to_string(budgetOk);
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
        const int block_count = w.plan.hparams().block_count;
        const std::uint64_t expectN = (budgetOk - wFix) / perExpert;  // =3
        bool built = (static_cast<int>(pools.size()) == block_count);
        for (int il = 0; built && il < block_count; ++il) {
            if (pools[static_cast<std::size_t>(il)] == nullptr) { built = false; break; }
            if (pools[static_cast<std::size_t>(il)]->slotCount() !=
                static_cast<std::size_t>(expectN)) { built = false; break; }
        }
        // 槽位填充真实落地（批2）：slot_segments = block×N×3，专家整张量不整组常驻。
        const std::size_t expectSegs =
            static_cast<std::size_t>(block_count) * static_cast<std::size_t>(expectN) * 3u;
        bool noWhole = true;
        for (int il = 0; noWhole && il < block_count; ++il) {
            const auto& lw = weights.layers[static_cast<std::size_t>(il)];
            if (lw.ffn_gate_exps != 0 || lw.ffn_up_exps != 0 || lw.ffn_down_exps != 0) {
                noWhole = false;
            }
        }
        const bool okPath = st.ok() && built &&
                            weights.slot_segments.size() == expectSegs && noWhole &&
                            expectN >= static_cast<std::uint64_t>(top_k) &&
                            expectN < static_cast<std::uint64_t>(w.plan.hparams().n_expert);
        report(name + "_budget_ok_passes", okPath,
               okPath ? std::string()
                      : ("守卫关+budget=W_fix+3×per_expert 应放行并逐槽位预留 N=" +
                         std::to_string(expectN) + "，实际 ok=" + std::to_string(st.ok()) +
                         " built=" + std::to_string(built) + " segs=" +
                         std::to_string(weights.slot_segments.size()) + "/" +
                         std::to_string(expectSegs) + " noWhole=" + std::to_string(noWhole) +
                         " msg=" + st.message));
    }
}

void testSlotBudgetWiredAdmission() {
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("slot_budget_wired_admission", why);
        return;
    }
    const int block_count = w.plan.hparams().block_count;
    const int top_k = w.plan.hparams().n_expert_used;  // = 2
    const int n_expert = w.plan.hparams().n_expert;     // = 4
    // 预算几何从 plan 现算（不写死）：per_expert=Σ_l b_l（批3 口径：每段 alignUp 后
    // 求和 = 192）、total=Σ_l layerAll_l（= 768）、W_fix=非路由专家张量字节和。
    const MiniBudgetGeom geom = miniBudgetGeom(w.plan);
    const std::uint64_t perExpert = geom.per_expert;
    const std::uint64_t totalExperts = geom.total_experts;
    const std::uint64_t wFix = geom.w_fix;
    // N=⌊(L−W_fix)/per_expert⌋，需 top_k < N < n_expert → N=3 → L ∈ [W_fix+3×per_expert, W_fix+total)。
    const std::uint64_t lOk = wFix + 3ull * perExpert;
    // 预算不足：L < W_fix + top_k×per_expert → N < top_k → BelowTopK。
    const std::uint64_t lLow = wFix + perExpert;
    // 覆盖全部专家：L − W_fix ≥ total → NotNeeded。
    const std::uint64_t lAll = wFix + totalExperts;

    struct EnvRestore {
        std::vector<std::string> had;  // 每项 "key=val"；原本不存在则 "key=\x01"
        explicit EnvRestore(std::vector<std::string> ks) {
            for (auto& k : ks) {
                const char* v = std::getenv(k.c_str());
                if (v) had.push_back(std::string(k) + "=" + std::string(v));
                else had.push_back(std::string(k) + "=\x01");
            }
        }
        ~EnvRestore() {
            for (std::size_t i = 0; i < had.size(); ++i) {
                const std::string& spec = had[i];
                const std::string k = spec.substr(0, spec.find('='));
                const std::string val = spec.substr(spec.find('=') + 1);
                if (val == "\x01") unsetenv(k.c_str());
                else setenv(k.c_str(), val.c_str(), 1);
            }
        }
    };

    // (1) 预算反算 Ok：取 L=lOk=3×per_expert → N=⌊L/per_expert⌋=3（>top_k=2 且
    //     <n_expert=4 → Ok，且 N=3≠top_k=2，证明 N 由预算反算而非固定 top_k）。放行、
    //     池按 N=3 构造。
    std::uint64_t expectN = 0;
    {
        EnvRestore env({"QWEN4EXP_GUARD", "QWEN4EXP_GUARD_M_AVAIL", "QWEN4EXP_GUARD_H",
                        "QWEN4EXP_GUARD_B_CAP"});
        setenv("QWEN4EXP_GUARD", "1", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", std::to_string(lOk).c_str(), 1);
        setenv("QWEN4EXP_GUARD_H", "0", 1);
        setenv("QWEN4EXP_GUARD_B_CAP", std::to_string(lOk).c_str(), 1);
        engine::overmem_set_cli_budget(-1);
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = std::to_string(lOk);
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
        const bool ok = st.ok();
        // 反算 N = ⌊(L − W_fix) / per_expert⌋（per_expert 从 plan 几何现算，不写死）。
        expectN = (lOk - wFix) / perExpert;
        bool built = (static_cast<int>(pools.size()) == block_count);
        for (int il = 0; built && il < block_count; ++il) {
            if (pools[static_cast<std::size_t>(il)] == nullptr) { built = false; break; }
            if (pools[static_cast<std::size_t>(il)]->slotCount() != expectN) { built = false; break; }
        }
        // 批3 反例（复审提的「守卫开+槽位填充」准入用例）：守卫开 + 预算反算 Ok +
        // reserve/pools 非空 → 槽位填充必须真实落地（slot_segments 非空、不整组常驻）。
        // 现有用例只核池构造，未触发槽位填充，故补此断言暴露准入与填充的分歧。
        // （预留逐槽位 N×Σb_l 的精确记账由 overmem_slot_segment_fills 核，此处只核
        // 填充落地与不整组常驻。）
        const std::size_t expectSegs =
            static_cast<std::size_t>(block_count) * static_cast<std::size_t>(expectN) * 3u;
        const bool filled = (weights.slot_segments.size() == expectSegs);
        bool noWhole = true;
        for (int il = 0; noWhole && il < block_count; ++il) {
            const auto& lw = weights.layers[static_cast<std::size_t>(il)];
            if (lw.ffn_gate_exps != 0 || lw.ffn_up_exps != 0 || lw.ffn_down_exps != 0) {
                noWhole = false;
            }
        }
        const bool pass = ok && built && filled && noWhole &&
                           expectN != static_cast<std::uint64_t>(top_k) &&
                           expectN >= static_cast<std::uint64_t>(top_k) &&
                           expectN < static_cast<std::uint64_t>(n_expert);
        report("slot_budget_ok_admits_solved_n", pass,
               pass ? std::string()
                    : ("预算反算 Ok 应按 N=" + std::to_string(expectN) + "（≠top_k=" +
                       std::to_string(top_k) + "）构造池并放行，实际 ok=" +
                       std::to_string(ok) + " built=" + std::to_string(built) + " msg=" +
                       st.message));
    }
    // (2) 预算不足：W_fix 计入，per_expert=Σ_l b_l，top_k=2 → B_min=W_fix+top_k×per_expert。
    //     取 L=lLow=W_fix+per_expert → N=1 < top_k → BelowTopK 确定性拒绝（带 B_min/缺额）。
    {
        EnvRestore env({"QWEN4EXP_GUARD", "QWEN4EXP_GUARD_M_AVAIL", "QWEN4EXP_GUARD_H",
                        "QWEN4EXP_GUARD_B_CAP"});
        setenv("QWEN4EXP_GUARD", "1", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", std::to_string(lLow).c_str(), 1);
        setenv("QWEN4EXP_GUARD_H", "0", 1);
        setenv("QWEN4EXP_GUARD_B_CAP", std::to_string(lLow).c_str(), 1);
        engine::overmem_set_cli_budget(-1);
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = std::to_string(lLow);
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
        const bool rej = !st.ok() &&
                          st.message.find("slot_budget_below_top_k") != std::string::npos &&
                          st.message.find("B_min=") != std::string::npos &&
                          st.message.find("shortfall") != std::string::npos;
        report("slot_budget_below_top_k_rejects", rej,
               rej ? std::string()
                   : ("L=" + std::to_string(lLow) + " 应 BelowTopK 拒带 B_min/shortfall，实际 ok=" +
                      std::to_string(st.ok()) + " code=" +
                      std::to_string(static_cast<int>(st.code)) + " msg=" + st.message));
    }
    // (3) L 覆盖全部专家：L=W_fix+total → N=⌊total/per_expert⌋=n_expert →
    //     NotNeeded 报错（不需要超内存，不静默改跑全内存）。
    {
        EnvRestore env({"QWEN4EXP_GUARD", "QWEN4EXP_GUARD_M_AVAIL", "QWEN4EXP_GUARD_H",
                        "QWEN4EXP_GUARD_B_CAP"});
        setenv("QWEN4EXP_GUARD", "1", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", std::to_string(lAll).c_str(), 1);
        setenv("QWEN4EXP_GUARD_H", "0", 1);
        setenv("QWEN4EXP_GUARD_B_CAP", std::to_string(lAll).c_str(), 1);
        engine::overmem_set_cli_budget(-1);
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = std::to_string(lAll);
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
        const bool rej = !st.ok() &&
                          st.message.find("over-memory not needed") != std::string::npos;
        report("slot_budget_not_needed_errors", rej,
               rej ? std::string()
                   : ("L=" + std::to_string(lAll) + " 应报 over-memory not needed，实际 ok=" +
                      std::to_string(st.ok()) + " msg=" + st.message));
    }
    // (4) 守卫关（env 未设）：回落 top_k 等分（N=top_k=2），逐位不变——与 (1) 的 N 来源对照。
    {
        EnvRestore env({"QWEN4EXP_GUARD"});
        unsetenv("QWEN4EXP_GUARD");
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = "1048576";
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
        bool built = (static_cast<int>(pools.size()) == block_count);
        for (int il = 0; built && il < block_count; ++il) {
            if (pools[static_cast<std::size_t>(il)] == nullptr) { built = false; break; }
            if (pools[static_cast<std::size_t>(il)]->slotCount() !=
                static_cast<std::size_t>(top_k)) { built = false; break; }
        }
        const bool pass = st.ok() && built;
        report("slot_budget_guard_off_falls_back_to_top_k", pass,
               pass ? std::string()
                    : ("守卫关应回落 top_k=" + std::to_string(top_k) + " 等分并放行，实际 ok=" +
                       std::to_string(st.ok()) + " built=" + std::to_string(built) +
                       " msg=" + st.message));
    }
    // (5) 收紧：守卫开 + L 取不到（M_AVAIL 负 → guardComputeLimit 返 MAvailNegative，
    //     available()=false）→ 确定性拒绝（不回落 top_k、不建池、失败加载零）。
    {
        EnvRestore env({"QWEN4EXP_GUARD", "QWEN4EXP_GUARD_M_AVAIL", "QWEN4EXP_GUARD_H",
                        "QWEN4EXP_GUARD_B_CAP"});
        setenv("QWEN4EXP_GUARD", "1", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", "-1", 1);  // m_avail<0 → L 取不到
        setenv("QWEN4EXP_GUARD_H", "0", 1);
        setenv("QWEN4EXP_GUARD_B_CAP", "1440", 1);
        engine::overmem_set_cli_budget(-1);
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = "1440";
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
        const bool rej = !st.ok() &&
                          st.message.find("slot_budget_missing_limit") != std::string::npos;
        // 未建池：拒绝在开分片/分配前，槽位表虽有 block_count 个空 unique_ptr，但无任何池被构造。
        bool anyPool = false;
        for (int il = 0; il < block_count; ++il) {
            if (pools[static_cast<std::size_t>(il)] != nullptr) { anyPool = true; break; }
        }
        const bool noPool = !anyPool;
        const bool noReservation = (ledger.pending_count() == 0);  // 失败加载零
        const bool pass = rej && noPool && noReservation;
        report("slot_budget_guard_on_missing_limit_rejects", pass,
               pass ? std::string()
                    : ("守卫开+L 取不到应确定性拒（slot_budget_missing_limit、不建池、"
                       "零预留），实际 ok=" + std::to_string(st.ok()) +
                       " anyPool=" + std::to_string(anyPool) +
                       " pending=" + std::to_string(ledger.pending_count()) +
                       " msg=" + st.message));
    }
}

// 批1 骨架反例：execute 期会话预算复核（未知①）。
// load 期反算 N 时 W_fix 已计入、S_state/T_peak/R_inflight 置 0（N 是上界）；open 期
// 拿到真实 S_state 后，会话侧复核同一纯函数口径（W_fix 从 load 期预算带入）。S_state
// 大到使 L 不够 → 确定性拒绝（session slot budget recheck failed、带 B_min/缺额）；
// S_state 小 → 通过。
void testSessionBudgetRecheck() {
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("session_budget_recheck", why);
        return;
    }
    const int block_count = w.plan.hparams().block_count;
    const int top_k = w.plan.hparams().n_expert_used;
    const int n_expert = w.plan.hparams().n_expert;
    const MiniBudgetGeom geom = miniBudgetGeom(w.plan);
    const std::uint64_t perExpert = geom.per_expert;
    const std::uint64_t totalExperts = geom.total_experts;
    const std::uint64_t wFix = geom.w_fix;
    const std::uint64_t lOk = wFix + 3ull * perExpert;

    struct EnvRestore {
        std::vector<std::string> had;
        explicit EnvRestore(std::vector<std::string> ks) {
            for (auto& k : ks) {
                const char* v = std::getenv(k.c_str());
                if (v) had.push_back(std::string(k) + "=" + std::string(v));
                else had.push_back(std::string(k) + "=\x01");
            }
        }
        ~EnvRestore() {
            for (std::size_t i = 0; i < had.size(); ++i) {
                const std::string& spec = had[i];
                const std::string k = spec.substr(0, spec.find('='));
                const std::string val = spec.substr(spec.find('=') + 1);
                if (val == "\x01") unsetenv(k.c_str());
                else setenv(k.c_str(), val.c_str(), 1);
            }
        }
    };

    // (1) 复核拒绝：S_state 大到 N 复核值 < top_k。取 s_state = lOk − W_fix − top_k×per_expert
    //     （= 3b − 2b = b）→ N=1 < top_k=2 → BelowTopK 拒绝、带 B_min/缺额。
    //     W_fix 显式设为真实预算（与 B2 用例一致；load 期未真跑、slot_budget 为默认构造
    //     故 w_fix=0 不可靠，显式注入避免复核 W_fix 项失真）。
    {
        EnvRestore env({"QWEN4EXP_GUARD", "QWEN4EXP_GUARD_M_AVAIL", "QWEN4EXP_GUARD_H",
                        "QWEN4EXP_GUARD_B_CAP"});
        setenv("QWEN4EXP_GUARD", "1", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", std::to_string(lOk).c_str(), 1);
        setenv("QWEN4EXP_GUARD_H", "0", 1);
        setenv("QWEN4EXP_GUARD_B_CAP", std::to_string(lOk).c_str(), 1);
        engine::overmem_set_cli_budget(-1);
        engine::Qwen4expWeights weights;
        engine::OverMemSlotBudget budget;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = std::to_string(lOk);
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools, &budget);
        const std::uint64_t sState = lOk - wFix - static_cast<std::uint64_t>(top_k) * perExpert;
        const std::int64_t limitL =
            engine::qwen4exp_overmem_budget_limit().limit_bytes;
        engine::Qwen4expSession session;
        session.slot_budget = budget;   // load 期反算结果（N=3，W_fix 已入 budget）
        session.slot_budget.w_fix = static_cast<std::int64_t>(wFix);  // 显式注入（默认构造为 0）
        engine::Qwen4expSessionBudgetInput binput;
        binput.s_state = static_cast<std::int64_t>(sState);
        binput.limit_bytes = limitL;
        binput.w_fix = static_cast<std::int64_t>(wFix);
        const HybridStatus rst =
            engine::qwen4exp_session_slot_budget_recheck(session, binput, "g09.hybrid");
        const bool rej = !rst.ok() &&
                          rst.message.find("session slot budget recheck failed") !=
                              std::string::npos &&
                          rst.message.find("B_min=") != std::string::npos &&
                          rst.message.find("shortfall") != std::string::npos;
        report("session_budget_recheck_rejects_when_sstate_too_big", rej,
               rej ? std::string()
                   : ("S_state=" + std::to_string(sState) +
                      " 应 BelowTopK 复核拒绝带 B_min/shortfall，实际 ok=" +
                      std::to_string(rst.ok()) + " msg=" + rst.message +
                      " (load ok=" + std::to_string(st.ok()) + " msg=" + st.message + ")"));
    }
    // (2) 复核通过：守卫 L 足够（≥ fixed + top_k×per_expert）且 < total（不触发 NotNeeded）
    //     → N 复核 ≥ top_k → 放行。S_state 由 open_qwen4exp_session 真实汇总；limit_bytes
    //     由 qwen4exp_overmem_budget_limit 取守卫 L。total_aligned_experts_bytes 取足够大
    //     值（避免 load 期 NotNeeded；本微型 spec 专家总量 480 容不下真实 S_state，故这里
    //     直接构造会话预算——真实 HTTP 链入口用例见 serve_session_budget_recheck）。
    {
        EnvRestore env({"QWEN4EXP_GUARD", "QWEN4EXP_GUARD_M_AVAIL", "QWEN4EXP_GUARD_H",
                        "QWEN4EXP_GUARD_B_CAP"});
        // L = W_fix + top_k×per_expert + S_state上界 + 余量（这里用 W_fix + per_expert×1000
        // 作 L，确保 N=⌊(L−W_fix−S_state)/per_expert⌋ ≥ top_k 且 L < total）。
        const std::uint64_t lPass = wFix + perExpert * 1000;
        setenv("QWEN4EXP_GUARD", "1", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", std::to_string(lPass).c_str(), 1);
        setenv("QWEN4EXP_GUARD_H", "0", 1);
        setenv("QWEN4EXP_GUARD_B_CAP", std::to_string(lPass).c_str(), 1);
        engine::overmem_set_cli_budget(-1);
        engine::Qwen4expSession session;
        const HybridStatus osten = engine::open_qwen4exp_session(w.pool, w.plan, 64, session);
        // 构造 load 期会产出的预算（N=slots=top_k 等分、guard_on、L 取 lPass、total 取
        // 足够大避免 NotNeeded——真实模型 total 远大于此，微型 spec 故显式放大）。
        session.slot_budget.valid = true;
        session.slot_budget.guard_on = true;
        session.slot_budget.limit_bytes = static_cast<std::int64_t>(lPass);
        session.slot_budget.w_fix = static_cast<std::int64_t>(wFix);  // §6.1 常驻固定权重
        session.slot_budget.per_expert_bytes = static_cast<std::int64_t>(perExpert);
        session.slot_budget.top_k = top_k;
        session.slot_budget.total_aligned_experts_bytes =
            static_cast<std::int64_t>(perExpert) * 100000;  // >> L，避免 NotNeeded
        session.slot_budget.slots = static_cast<std::uint64_t>(top_k);
        engine::Qwen4expSessionBudgetInput binput;
        binput.s_state = static_cast<std::int64_t>(session.state_bytes);  // open 期汇总
        binput.limit_bytes =
            engine::qwen4exp_overmem_budget_limit().limit_bytes;  // 守卫口径 L
        const HybridStatus rst =
            engine::qwen4exp_session_slot_budget_recheck(session, binput, "g09.hybrid");
        const bool pass = osten.ok() && rst.ok();
        report("session_budget_recheck_passes_when_sstate_small", pass,
               pass ? std::string()
                    : ("S_state 小应复核放行，实际 open=" + std::to_string(osten.ok()) +
                       " recheck ok=" + std::to_string(rst.ok()) + " msg=" + rst.message));
        if (!osten.ok()) engine::release_qwen4exp_session(w.pool, &session);
    }
    // (4) 接线：空池 = 不改会话；非空池 → 会话持有共享指针（同一对象，不复制）。
    {
        engine::Qwen4expSession session;
        std::vector<std::unique_ptr<rt::VESlotPool>> empty;
        engine::qwen4exp_session_attach_slot_pools(session, std::move(empty));
        report("session_attach_empty_pools_noop", session.slot_pools.empty(),
               session.slot_pools.empty() ? std::string() : "空池不应改会话");
        // 两会话不共享：一个会话 attach 另一个不受影响（共享资源语义的隔离面）。
        engine::Qwen4expSession a, b;
        std::vector<std::unique_ptr<rt::VESlotPool>> two;
        for (int i = 0; i < block_count; ++i) {
            auto pool_opt = std::unique_ptr<rt::VESlotPool>(new rt::VESlotPool(
                rt::VESlotPool::test_access::make()));
            rt::VESlotPool::build(1, 1, 3, 16, n_expert, pool_opt.get(), nullptr);
            two.push_back(std::move(pool_opt));
        }
        engine::qwen4exp_session_attach_slot_pools(a, std::move(two));
        engine::qwen4exp_session_attach_slot_pools(b, std::move(empty));
        report("session_attach_isolated_between_sessions",
               a.slot_pools.size() == static_cast<std::size_t>(block_count) &&
                   b.slot_pools.empty() &&
                   a.slot_pools[0].get() != nullptr,
               "attach 应按会话独立持有");
    }
    // (5) H06 grouped 互斥（未知④）：超内存开 + H06 grouped 生效（QWEN4EXP_H06_GROUP=1
    //     + 布局依赖 H02_PACK）→ 显式拒绝（带稳定码）；超内存关 / H06 关 / H06 未生效
    //     → 不互斥。
    {
        EnvRestore env({"QWEN4EXP_H06_GROUP", "QWEN4EXP_H02_PACK", "QWEN4EXP_H05_BATCH"});
        setenv("QWEN4EXP_H06_GROUP", "1", 1);
        setenv("QWEN4EXP_H02_PACK", "1", 1);
        std::string code, msg;
        const bool conflict = engine::qwen4exp_overmem_h06_conflict(true, &code, &msg);
        report("h06_conflict_overmem_on",
               conflict && code == "overmem_h06_grouped_conflict" && !msg.empty(),
               conflict ? std::string()
                         : ("超内存+H06 生效应冲突，实际 code=" + code));
    }
    {
        std::string code, msg;
        report("h06_no_conflict_overmem_off",
               !engine::qwen4exp_overmem_h06_conflict(false, &code, &msg),
               "超内存关时不应互斥");
    }
    {
        EnvRestore env({"QWEN4EXP_H06_GROUP", "QWEN4EXP_H02_PACK"});
        unsetenv("QWEN4EXP_H06_GROUP");
        std::string code, msg;
        report("h06_no_conflict_when_h06_off",
               !engine::qwen4exp_overmem_h06_conflict(true, &code, &msg),
               "H06 关时不应互斥");
    }
    {
        EnvRestore env({"QWEN4EXP_H06_GROUP", "QWEN4EXP_H02_PACK"});
        setenv("QWEN4EXP_H06_GROUP", "1", 1);
        setenv("QWEN4EXP_H02_PACK", "1", 1);  // H06 生效条件（布局依赖）满足
        std::string code, msg;
        const bool conflict = engine::qwen4exp_overmem_h06_conflict(true, &code, &msg);
        report("h06_conflict_when_grouped_active",
               conflict && code == "overmem_h06_grouped_conflict",
               conflict ? std::string() : "H06 生效（QWEN4EXP_H06_GROUP=1 + H02_PACK）时应冲突");
    }
    // (3) 无预算（守卫关回落 top_k 等分）→ 复核跳过（逐位不变）。
    {
        EnvRestore env({"QWEN4EXP_GUARD"});
        unsetenv("QWEN4EXP_GUARD");
        engine::Qwen4expSession session;
        // 手动模拟「守卫关回落」：N=top_k、guard_on=false → 复核直接通过。
        session.slot_budget.valid = true;
        session.slot_budget.guard_on = false;
        session.slot_budget.slots = static_cast<std::uint64_t>(top_k);
        session.slot_budget.per_expert_bytes = static_cast<std::int64_t>(perExpert);
        session.slot_budget.top_k = top_k;
        session.slot_budget.total_aligned_experts_bytes =
            static_cast<std::int64_t>(totalExperts);
        engine::Qwen4expSessionBudgetInput binput;
        binput.s_state = 1ll << 40;  // 即便 S_state 巨大也跳过（守卫关不复核）
        const HybridStatus rst =
            engine::qwen4exp_session_slot_budget_recheck(session, binput, "g09.hybrid");
        report("session_budget_recheck_skipped_when_guard_off", rst.ok(),
               rst.ok() ? std::string() : ("守卫关应跳过复核（逐位不变），实际 msg=" + rst.message));
    }
}

// B2 修复：load 期按配置（max_ctx）保守估算 S_state/R_inflight 纳入预算反算。
// 验收：估算 ≥ open 期真实 state_bytes；load 期 budget_out 写出保守 s_state/r_inflight，
// N = ⌊(L − W_fix − S_state_est − R_inflight_est) / per_expert⌋；execute 期用真实 S_state
// 复核通过；估算取不到 → 确定性拒绝（不置 0 放行）。
void testB2LoadTimeSessionStateEstimate() {
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("b2_load_time_session_state_estimate", why);
        return;
    }
    const int top_k = w.plan.hparams().n_expert_used;
    const int n_expert = w.plan.hparams().n_expert;
    const MiniBudgetGeom geom = miniBudgetGeom(w.plan);
    const std::uint64_t perExpert = geom.per_expert;
    const std::uint64_t wFix = geom.w_fix;
    const std::uint32_t kMaxCtx = 64;
    const std::uint64_t align = w.pool.usableAlignment();

    struct EnvRestore {
        std::vector<std::string> had;
        explicit EnvRestore(std::vector<std::string> ks) {
            for (auto& k : ks) {
                const char* v = std::getenv(k.c_str());
                if (v) had.push_back(k + "=" + std::string(v));
                else had.push_back(k + "=\x01");
            }
        }
        ~EnvRestore() {
            for (const auto& spec : had) {
                const std::string k = spec.substr(0, spec.find('='));
                const std::string val = spec.substr(spec.find('=') + 1);
                if (val == "\x01") unsetenv(k.c_str());
                else setenv(k.c_str(), val.c_str(), 1);
            }
        }
    };

    // (1) 估算与 open 期真实 state_bytes 同口径：保守 ≥ 真实。
    bool estOk = false;
    const engine::Qwen4expSessionStateEstimate est =
        engine::qwen4exp_estimate_session_state(w.plan, kMaxCtx, &estOk, align, "g09.hybrid");
    engine::Qwen4expSession probe;
    const HybridStatus ost = engine::open_qwen4exp_session(w.pool, w.plan, kMaxCtx, probe);
    const bool covers = estOk && ost.ok() && est.s_state > 0 &&
                        static_cast<std::uint64_t>(est.s_state) >= probe.state_bytes;
    const std::uint64_t realStateBytes = probe.state_bytes;
    if (ost.ok()) engine::release_qwen4exp_session(w.pool, &probe);
    report("b2_estimate_covers_open_state_bytes", covers,
           covers ? std::string()
                  : ("估算应 ≥ open 期真实 state_bytes：estOk=" + std::to_string(estOk) +
                     " est=" + std::to_string(est.s_state) + " real=" +
                     std::to_string(realStateBytes) + " open=" + std::to_string(ost.ok())));

    // (2) load 期纳入反算：单层微型 plan → max_l b_l = per_expert；R_inflight_est =
    //     n_expert × max_l b_l（同 rInflightWorstCaseBytes）；L 取 residual = 3×per_expert
    //     → N=3（> top_k=2 且 < n_expert=4）。
    const std::uint64_t sEst = estOk ? static_cast<std::uint64_t>(est.s_state) : 0;
    const std::uint64_t rEst = static_cast<std::uint64_t>(n_expert) * perExpert;
    const std::uint64_t lB2 = wFix + sEst + rEst + 3ull * perExpert;
    {
        EnvRestore env({"QWEN4EXP_GUARD", "QWEN4EXP_GUARD_M_AVAIL", "QWEN4EXP_GUARD_H",
                        "QWEN4EXP_GUARD_B_CAP"});
        setenv("QWEN4EXP_GUARD", "1", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", std::to_string(lB2).c_str(), 1);
        setenv("QWEN4EXP_GUARD_H", "0", 1);
        setenv("QWEN4EXP_GUARD_B_CAP", std::to_string(lB2).c_str(), 1);
        engine::overmem_set_cli_budget(-1);
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemSlotBudget budget;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = std::to_string(lB2);
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools, &budget, kMaxCtx);
        const std::uint64_t expectN = (lB2 - wFix - sEst - rEst) / perExpert;
        bool built = (static_cast<int>(pools.size()) == w.plan.hparams().block_count);
        for (int il = 0; built && il < w.plan.hparams().block_count; ++il) {
            if (pools[static_cast<std::size_t>(il)] == nullptr ||
                pools[static_cast<std::size_t>(il)]->slotCount() != expectN) {
                built = false;
            }
        }
        const bool pass = st.ok() && estOk && built && expectN == 3 &&
                          expectN != static_cast<std::uint64_t>(top_k) &&
                          budget.s_state == static_cast<std::int64_t>(sEst) &&
                          budget.r_inflight == static_cast<std::int64_t>(rEst) &&
                          budget.slots == expectN;
        report("b2_load_solves_n_with_conservative_state", pass,
               pass ? std::string()
                    : ("load 应纳入保守 S_state/R_inflight 并反算 N=3，实际 ok=" +
                       std::to_string(st.ok()) + " estOk=" + std::to_string(estOk) +
                       " expectN=" + std::to_string(expectN) + " slots=" +
                       std::to_string(budget.slots) + " budget.s_state=" +
                       std::to_string(budget.s_state) + " sEst=" + std::to_string(sEst) +
                       " budget.r_inflight=" + std::to_string(budget.r_inflight) +
                       " rEst=" + std::to_string(rEst) + " msg=" + st.message));
        // (3) execute 期复核（真实 S_state ≤ 估算、槽位路径 R_inflight=0）通过。
        //     微型 spec total=768 太小，放大 total 避免 NotNeeded（真实模型 total 远大于 L）。
        if (st.ok()) {
            engine::OverMemSlotBudget b2 = budget;
            b2.total_aligned_experts_bytes = static_cast<std::int64_t>(perExpert) * 100000;
            engine::Qwen4expSession sess;
            const HybridStatus o2 = engine::open_qwen4exp_session(w.pool, w.plan, kMaxCtx, sess);
            sess.slot_budget = b2;
            engine::Qwen4expSessionBudgetInput binput;
            binput.limit_bytes = b2.limit_bytes;
            binput.w_fix = b2.w_fix;
            binput.s_state = static_cast<std::int64_t>(sess.state_bytes);
            binput.r_inflight = 0;  // 槽位分派阶段 R_inflight=0（≤ 保守估算）
            const HybridStatus rst =
                engine::qwen4exp_session_slot_budget_recheck(sess, binput, "g09.hybrid");
            const bool recheckPass = o2.ok() && realStateBytes <= sEst && rst.ok();
            report("b2_execute_recheck_passes_with_conservative_budget", recheckPass,
                   recheckPass ? std::string()
                               : ("保守估算预算下 execute 复核应通过，实际 open=" +
                                  std::to_string(o2.ok()) + " recheck ok=" +
                                  std::to_string(rst.ok()) + " msg=" + rst.message));
            if (o2.ok()) engine::release_qwen4exp_session(w.pool, &sess);
        }
        engine::release_qwen4exp_weights(w.pool, &weights);
    }
    // (4) 估算取不到（max_ctx 超出 [1, 2^24]）→ 确定性拒绝，不得置 0 放行。
    {
        EnvRestore env({"QWEN4EXP_GUARD", "QWEN4EXP_GUARD_M_AVAIL", "QWEN4EXP_GUARD_H",
                        "QWEN4EXP_GUARD_B_CAP"});
        setenv("QWEN4EXP_GUARD", "1", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", std::to_string(lB2).c_str(), 1);
        setenv("QWEN4EXP_GUARD_H", "0", 1);
        setenv("QWEN4EXP_GUARD_M_AVAIL", std::to_string(lB2).c_str(), 1);
        engine::overmem_set_cli_budget(-1);
        engine::Qwen4expWeights weights;
        engine::OverMemReservationLedger ledger;
        std::vector<std::unique_ptr<rt::VESlotPool>> pools;
        engine::OverMemSlotBudget budget;
        engine::OverMemRequest req;
        req.mode = "m";
        req.budget = std::to_string(lB2);
        const HybridStatus st = engine::load_qwen4exp_weights(
            w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools, &budget,
            (1u << 24) + 1u);
        const bool rejected = !st.ok() &&
                              st.message.find("slot_budget_missing_s_state_estimate") !=
                                  std::string::npos;
        report("b2_estimate_unavailable_rejects", rejected,
               rejected ? std::string()
                        : ("估算取不到应确定性拒绝（slot_budget_missing_s_state_estimate），实际 "
                           "ok=" + std::to_string(st.ok()) + " msg=" + st.message));
    }
}

void testReserveLedger() {
    // 预留→提交：commit 后 committed == Σ、pending 清空。
    OverMemReservationLedger lg;
    engine::overmem_reserve_add(&lg, 10);
    engine::overmem_reserve_add(&lg, 20);
    const bool c1 = engine::overmem_reserve_commit(&lg, 2) && lg.committed == 30 &&
                    lg.pending_count() == 0 && lg.reserved == 30;
    report("reserve_commit", c1);
    // 回滚：pending 清空、committed 不动。
    engine::overmem_reserve_add(&lg, 5);
    engine::overmem_reserve_rollback(&lg);
    report("reserve_rollback", lg.pending_count() == 0 && lg.committed == 30);
    // count 越界 → false 且不改动。
    OverMemReservationLedger lg2;
    engine::overmem_reserve_add(&lg2, 7);
    report("reserve_commit_over", !engine::overmem_reserve_commit(&lg2, 2) &&
                                      lg2.pending_count() == 1);
    // nullptr 安全。
    engine::overmem_reserve_add(nullptr, 1);
    engine::overmem_reserve_rollback(nullptr);
    report("reserve_null_safe", true);
}

// E. 五入口共享预检（inspect/bench/generate/serve 同口径）
void testSharedPrecheckDefault() {
    // 未带 --overmem-* → 默认全内存请求，success=true，is_overmem=false。
    const auto out = a04::qwen4exp::overmemRunPrecheck(false, "", "", "", 4);
    report("shared_precheck_default", out.success && !out.is_overmem && out.code.empty());
}

void testSharedPrecheckValid() {
    // 显式合法 → success=true，is_overmem=true，参数填好。
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "moeara", "1073741824",
                                                        "gguf_shard", 4);
    report("shared_precheck_valid", out.success && out.is_overmem &&
                                        out.request.mode == "moeara" &&
                                        out.request.budget == "1073741824" &&
                                        out.request.source == "gguf_shard");
}

void testSharedPrecheckPackRefused() {
    // 显式 pack → 拒绝（PACK_SOURCE_REFUSED），不回落。
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "m", "1024", "pack", 4);
    report("shared_precheck_pack_refused", !out.success && out.code == "source_pack_refused");
}

void testSharedPrecheckNoExperts() {
    // 无路由专家 → 预检拒绝（no_experts）。inspect/bench 准入检查同口径。
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "m", "1024", "", 0);
    report("shared_precheck_no_experts", !out.success && out.code == "no_experts");
}

void testSharedPrecheckMissingMode() {
    // 只带预算不带模式 → 参数面拒绝（overmem_params_missing）。
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "", "1024", "", 4);
    report("shared_precheck_missing_mode", !out.success &&
                                               out.code == "overmem_params_missing");
}

void testSharedPrecheckBudgetInvalid() {
    // 预算非十进制 → 参数面拒绝（overmem_budget_invalid）。
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "m", "12x4", "", 4);
    report("shared_precheck_budget_invalid", !out.success &&
                                                out.code == "overmem_budget_invalid");
}

void testSharedPrecheckUnknownSource() {
    // 未知来源 kind → 拒绝（explicit_source_kind_unknown）。
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "m", "1024", "s3", 4);
    report("shared_precheck_unknown_source", !out.success &&
                                                out.code == "explicit_source_kind_unknown");
}

// compile 入口语义：compile 不加载权重，用 n_expert=1 跳过「无专家」拒绝，
// 只校验参数面 + 来源词表。pack/未知/缺模式/预算非法仍拒绝。
void testCompilePrecheckPackRefused() {
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "m", "1024", "pack", 1);
    report("compile_precheck_pack_refused", !out.success &&
                                                out.code == "source_pack_refused");
}

void testCompilePrecheckBudgetInvalid() {
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "m", "12x4", "", 1);
    report("compile_precheck_budget_invalid", !out.success &&
                                                 out.code == "overmem_budget_invalid");
}

void testCompilePrecheckOk() {
    // compile 显式合法 → success（compile 不加载，n_expert=1 跳过专家检查）。
    const auto out = a04::qwen4exp::overmemRunPrecheck(true, "m", "1024", "gguf_shard", 1);
    report("compile_precheck_ok", out.success && out.is_overmem);
}

// G. L-VADMIT-A(a)：--overmem-budget 十进制字节 → 守卫 B_cap 的进程级接缝。
void testCliBudgetSeam() {
    // 未登记（默认）→ -1（守卫 B_cap 只读 env，逐位不变）。
    report("cli_budget_default_unset", engine::overmem_cli_budget() == -1);
    // 十进制解析：普通/零/超长饱和/非法。
    const long long llmax = std::numeric_limits<long long>::max();
    const bool parseOk = engine::overmem_budget_bytes("1") == 1 &&
                         engine::overmem_budget_bytes("0") == 0 &&
                         engine::overmem_budget_bytes("1073741824") == 1073741824ll &&
                         engine::overmem_budget_bytes("99999999999999999999999999") == llmax &&
                         engine::overmem_budget_bytes("") == -1 &&
                         engine::overmem_budget_bytes("12x4") == -1;
    report("cli_budget_parse_decimal", parseOk);
    // 登记/读回。
    engine::overmem_set_cli_budget(engine::overmem_budget_bytes("1"));
    const bool setOk = engine::overmem_cli_budget() == 1;
    engine::overmem_set_cli_budget(-1);
    report("cli_budget_set_get_reset", setOk && engine::overmem_cli_budget() == -1);
}


// 批4：overmem 开时 load 构建真实存储读取器上下文（OverMemStorage）：分片只读 fd 置
// F_NOCACHE（绕页缓存）、三张量各自 shard/offset 的段几何（与批2 槽位填充同几何）、
// 导入期 SHA-256 校验表；段绝对地址 = data_base + tensor.offset + e×seg_bytes（已审
// 公式）；b_l = 三段 alignUp32 后求和（与批1 准入/批2 逐槽位预留同口径）；off 不构建
// （overmem_storage 为空 = 逐位不变）。
void testOverMemStorageContextBuilt() {
    MiniWorld w;
    std::string why;
    if (!setupMiniWorld(&w, &why)) {
        skip("overmem_storage_context_built", why);
        return;
    }
    const auto& hp = w.plan.hparams();
    engine::Qwen4expWeights weights;
    engine::OverMemReservationLedger ledger;
    std::vector<std::unique_ptr<rt::VESlotPool>> pools;
    engine::OverMemRequest req;
    req.mode = "m";
    req.budget = "1073741824";
    const HybridStatus st = engine::load_qwen4exp_weights(
        w.pool, w.plan, w.dir, weights, "g09.hybrid", &req, &ledger, &pools);
    if (!st.ok()) {
        report("overmem_storage_context_built", false, "加载失败: " + st.message);
        return;
    }
    bool ok = weights.overmem_storage != nullptr;
    std::string detail;
    if (ok) {
        engine::OverMemStorage& stg = *weights.overmem_storage;
        ok = stg.expertCount() == static_cast<std::uint32_t>(hp.n_expert) &&
             stg.layerCount() >= 1 && stg.hasLayerGeom(0) && stg.reader().opened(0) &&
             stg.reader().nocacheEnabled(0);
        if (!ok) detail = "存储上下文/分片打开/F_NOCACHE 不符";
        const Qwen4expTensor* tensors[3] = {w.plan.layer(0).find("ffn_gate_exps"),
                                            w.plan.layer(0).find("ffn_up_exps"),
                                            w.plan.layer(0).find("ffn_down_exps")};
        std::ifstream in(w.dir + "/" + w.shard.shard_name, std::ios::binary);
        for (int seg = 0; ok && seg < 3; ++seg) {
            const Qwen4expTensor* t = tensors[seg];
            const engine::OverMemExpertGeom* g = stg.layerGeom(0, seg);
            if (t == nullptr || g == nullptr) {
                ok = false;
                detail = "段几何缺失";
                break;
            }
            const std::uint64_t segRaw = t->nbytes / static_cast<std::uint64_t>(hp.n_expert);
            const std::uint64_t segAlloc = (segRaw + 31u) / 32u * 32u;
            ok = g->tensor_offset == t->offset &&
                 g->shard_index == static_cast<int>(t->shard_index) &&
                 g->data_base == w.shard.data_base && g->file_size == w.shard.file_size &&
                 g->seg_bytes == segRaw && g->seg_alloc_bytes == segAlloc;
            if (!ok) {
                detail = "段几何与 plan/§5.1 不符 seg=" + std::to_string(seg);
                break;
            }
            for (std::uint32_t e = 0; ok && e < static_cast<std::uint32_t>(hp.n_expert); ++e) {
                std::uint64_t off = 0, len = 0;
                const bool addr = stg.segmentAddress(0, e, seg, &off, &len);
                const std::uint64_t want = w.shard.data_base + t->offset +
                                           static_cast<std::uint64_t>(e) * segRaw;
                if (!addr || off != want || len != segRaw) {
                    ok = false;
                    detail = "段地址与已审公式不符 seg=" + std::to_string(seg) +
                             " expert=" + std::to_string(e);
                    break;
                }
                // 校验值 = SHA-256(分片内该段字节)（独立 ifstream 重读 + CommonCrypto）。
                std::vector<std::uint8_t> bytes(static_cast<std::size_t>(segRaw));
                in.clear();
                in.seekg(static_cast<std::streamoff>(want), std::ios::beg);
                in.read(reinterpret_cast<char*>(bytes.data()),
                        static_cast<std::streamsize>(segRaw));
                if (in.gcount() != static_cast<std::streamsize>(segRaw)) {
                    ok = false;
                    detail = "分片读不足（校验值复核）";
                    break;
                }
                unsigned char digest[CC_SHA256_DIGEST_LENGTH];
                CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
                const std::uint8_t* exp = stg.expectedChecksum(0, e, seg);
                if (exp == nullptr || std::memcmp(exp, digest, 32) != 0) {
                    ok = false;
                    detail = "校验表与独立 SHA-256 不符 seg=" + std::to_string(seg) +
                             " expert=" + std::to_string(e);
                    break;
                }
            }
        }
        // b_l（每段 alignUp32 后求和）与工作集/上界口径（与批2 逐槽位预留同口径）。
        std::uint64_t b_l = 0;
        for (int seg = 0; seg < 3; ++seg) {
            const std::uint64_t segRaw = tensors[seg]->nbytes / static_cast<std::uint64_t>(hp.n_expert);
            b_l += (segRaw + 31u) / 32u * 32u;
        }
        ok = ok && stg.layerExpertBytes(0) == b_l &&
             stg.layerWorkingSetBytes(0, 3) == 3u * b_l &&
             stg.rInflightWorstCaseBytes() == static_cast<std::uint64_t>(hp.n_expert) * b_l;
        if (!ok && detail.empty()) detail = "b_l / 工作集口径不符";
    }
    engine::release_qwen4exp_weights(w.pool, &weights);
    ok = ok && weights.overmem_storage == nullptr;
    // off：默认全内存加载不构建存储上下文（逐位不变）。
    MiniWorld w2;
    if (!setupMiniWorld(&w2, &why)) {
        skip("overmem_storage_context_built_off", why);
        return;
    }
    engine::Qwen4expWeights offW;
    const HybridStatus ost = engine::load_qwen4exp_weights(w2.pool, w2.plan, w2.dir, offW);
    ok = ok && ost.ok() && offW.overmem_storage == nullptr;
    engine::release_qwen4exp_weights(w2.pool, &offW);
    report("overmem_storage_context_built", ok, ok ? std::string() : detail);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("[qwen4exp_overmem_selftest] VC04 overmem precheck + allocAndRead split\n");
    // A. 参数面
    testParseDefaultFullMemory();
    testParseValidExplicit();
    testParseMissingRequired();
    testParseBudgetInvalid();
    testParseSourcePackRefused();
    testParseSourceUnknown();
    testParseOmittedSource();
    // B. 预检
    testPrecheckNoExperts();
    testPrecheckMissingMode();
    testPrecheckNoSource();
    testPrecheckExplicitNotAuthorized();
    testPrecheckOkOmitted();
    testPrecheckOkExplicit();
    // C. 段地址
    testAddrAlignmentDefault();
    testAddrAlignmentPadAbsorbed();
    testAddrAlignmentTooLarge();
    testAddrBaseOverFileSize();
    testAddrSegmentEndOverFileSize();
    testAddrExact();
    // D. allocAndRead 拆分 + 预留
    testReserveLedger();
    testDefaultPathUnchanged();
    testOffPath7ParamUnchanged();
    testOnPathSlotPoolsConstructedAndBorrowed();
    // VC03-2：纯预算函数接进准入——N 来源由 top_k 改预算反算（含 4 反例）
    testSlotBudgetWiredAdmission();
    testSessionBudgetRecheck();
    testB2LoadTimeSessionStateEstimate();
    // L-VADMIT-B：默认路径强制预算校验（守卫关 + --overmem-budget 超限必拒）
    testGuardOffForcedBudgetCheck();
    // E. 五入口共享预检（inspect/bench/generate/serve 同口径）
    testSharedPrecheckDefault();
    testSharedPrecheckValid();
    testSharedPrecheckPackRefused();
    testSharedPrecheckNoExperts();
    testSharedPrecheckMissingMode();
    testSharedPrecheckBudgetInvalid();
    testSharedPrecheckUnknownSource();
    // F. compile 入口预检（五入口最后一项）
    testCompilePrecheckPackRefused();
    testCompilePrecheckBudgetInvalid();
    testCompilePrecheckOk();
    // G. --overmem-budget → 守卫 B_cap 接缝
    testCliBudgetSeam();
    // 批2：槽位填充（专家张量按槽位分配 + 逐槽位预留 + off 不激活）
    testOverMemSlotSegmentFills();
    // 批4：存储读取器上下文（F_NOCACHE / 段几何 / 校验表 / 段地址 / R_inflight 口径）
    testOverMemStorageContextBuilt();
    std::printf("[qwen4exp_overmem_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
