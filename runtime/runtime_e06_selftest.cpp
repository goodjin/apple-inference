// runtime/runtime_e06_selftest.cpp —— E06 gemm 自测（设计 E-gemm.md v3.2 §7）。
//
// 用例清单（本卡 .03 的范围：F32、BF16、Q8_0、IQ4_NL、Q4_K 五种格式）：
//   - 638 条数据用例（期望文件 tests/runtime/e06/expected/<name>.txt）：
//     F32 / BF16 各 80 条（族一 读取量 20、族二 A 2、族二 B 1、族二 C 1、
//     族C 7、族C-rows1 3、族F 1、族G 41、族H1/H2/H3 各 1、族K 1）；
//     Q8_0 87 条（上面 80 条 + 族二 A′ 1 + 族D 1 + 族E 1 + 族I 4）；
//     IQ4_NL 81 条（80 条 + 族二 A′ 1）；
//     Q4_K 310 条（族一 20、族二 A 2、族二 B 1、族二 C 1、族二 A′ 1、
//     族C 7、族C-rows1 3、族F 1、族G 265、族H1/H2/H3 各 1、族K 1、族D 1、
//     族I 4）。
//     名字按设计 §8.1 的命名规则 <族>_<格式>_n<n>_r<rows>_t<T>[_<变体>]，
//     按名字显式登记（不扫目录）。各族的 n 按格式的块元素数派生
//     （FormatSpec::blockN：Q8_0 / IQ4_NL / BF16 / F32 取 32，Q4_K 取 256）。
//   - 60 条非法用例（族J）：每格式 12 条 = n=0 / n>8192 / rows=0 /
//     rows>1048576 / T=0 / T>2097152 / rows·stride>2^30 / T·n=2^32 /
//     T·rows=2^32 / W==x / W==y / x==y。判定：InvalidArgument、stage=queue、
//     object=0、task 正确、缓存计数与在途计数不变（证明没碰 GPU）、拒收路径
//     不写 weightBytesRead。非法用例不分配大缓冲。
//   - 族二 A′（n 的尾块）只对有块格式存在：Q8_0 / IQ4_NL 各 1 条（n=33）、
//     Q4_K 1 条（n=257）；F32 / BF16 无块、跳过（设计 §8.1；证据里写明）。
//   - 族 D（大 tokens 串位）只有 Q8_0 + Q4_K；族 E 只有 Q8_0；
//     族 I（fp16 标度）Q8_0 与 Q4_K 各四条。
//   - 8 条解析器错路径用例（找茬 N1）：bad_unknown_kernel / bad_unknown_key /
//     bad_duplicate_key / bad_missing_key / bad_cross_with_atol /
//     bad_x_nnz_mismatch / bad_sparse_index_out_of_range /
//     bad_sparse_index_duplicate。每条在 TMPDIR 下的唯一子目录里写一个坏掉
//     的期望文件，断言 loadE06Expectation 返回 false 且 error 非空；临时文件
//     跑完就删，不写进期望目录。
// 合计 706 条（638 数据 + 60 非法 + 8 解析器错路径）。
//
// 判定口径：|double(actual) − expected| ≤ atol + rtol·|expected|（double 域），
// 两边都 NaN 算相等、±0 不区分、Inf 不测；期望、容差、输入全部来自期望文件
// （生成脚本现算冻结），自测不生成输入、不重算参照与容差。族 F 走「逐位相同」。
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误（缺期望目录 / 未知用例名）、
// 4=有失败、5=无用例。
// GPU 用例必须跑在真实 Metal 后端上（打印 deviceName 与 deviceKey），不做 CPU 回退。
#include "e06_test_support.hpp"
#include "gemm.hpp"
#include "gemv.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::BufferId;
using rt::BufferPool;
using rt::Device;
using rt::Status;

constexpr const char* kTask = "e06.selftest";

// 一个用例一份全新运行时：自己的 Device / BufferPool / QueueSet /
// PipelineCache。声明顺序不得调整，析构按逆序进行（cache → queues → pool →
// device）。
struct Fixture {
    Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue(kTask);
    }
};

std::string statusText(const Status& status) {
    return "code=" + std::to_string(static_cast<int>(status.code)) + " stage='" + status.stage +
           "' object=" + std::to_string(status.object);
}

// 本卡覆盖的五种格式（设计 §8.1：.01 是 F32 / BF16，.02 追加 Q8_0 / IQ4_NL，
// .03（本卡）追加 Q4_K）。
struct FormatSpec {
    const char* token;   // 用例名里的格式段
    const char* kernel;  // 期望文件头的 kernel 字段
    std::uint32_t famh3N;   // 族H3 的 n（设计 §7.2：各格式在主模型里的最大行长；
                            // IQ4_NL 没有走 gemm 的真实张量，取合成 n = 2048）
    std::uint32_t fam2apN;  // 族二 A′（n 的尾块）的 n；0 = 本格式无块、跳过
                            //（设计 §7.2：只有 Q8_0 / IQ4_NL / Q4_K 有块）
    bool hasFamD;           // 族D（大 tokens 不串位）只有 Q8_0 + Q4_K
    bool hasFamE;           // 族E（大 tokens 末位置 + 读取量）只有 Q8_0
    bool hasFamI;           // 族I（fp16 标度）Q8_0 四条 + Q4_K 四条
    std::uint32_t blockN;   // 本格式的「块元素数」口径（设计 §7.2）：Q8_0 / IQ4_NL /
                            // BF16 / F32 取 32，Q4_K 取 256。族一 / 族二 / 族C /
                            // 族C-rows1 / 族D / 族G / 族H1 / 族H2 / 族F / 族K 的 n
                            // 都按它派生（族一取 块−1 / 块 / 块+1 / 2块−1 / 2块）。
};
const FormatSpec kFormats[] = {
    {"f32", "gemm_f32", 8192, 0, false, false, false, 32},
    {"bf16", "gemm_bf16", 8192, 0, false, false, false, 32},
    {"q8_0", "gemm_q8_0", 8192, 33, true, true, true, 32},
    {"iq4_nl", "gemm_iq4_nl", 2048, 33, false, false, false, 32},
    {"q4_k", "gemm_q4_k", 2048, 257, true, false, true, 256},
};

// 用例名（设计 §8.1 的命名规则）：<族>_<格式>_n<n>_r<rows>_t<T>[_<变体>]。
std::string caseName(const char* family, const char* format, std::uint32_t n, std::uint32_t rows,
                     std::uint32_t tokens, const char* variant = nullptr) {
    std::string name = std::string(family) + "_" + format + "_n" + std::to_string(n) + "_r" +
                       std::to_string(rows) + "_t" + std::to_string(tokens);
    if (variant != nullptr && *variant != '\0') {
        name += "_";
        name += variant;
    }
    return name;
}

// 数值用例：装 W / x / y → 调产品入口 → 断言 weightBytesRead → 与期望文件逐元素
// 对照 → 断言哨兵尾未变。
bool runNumericCase(const std::string& directory, const std::string& name, e06test::E06Tail tail,
                     std::string& failure) {
    e06test::E06Expectation e;
    std::string error;
    if (!e06test::loadE06Expectation(directory, name, e, error)) {
        failure = error;
        return false;
    }

    Fixture fixture;
    BufferId wId = 0;
    BufferId xId = 0;
    BufferId yId = 0;
    float* xHost = nullptr;
    float* yHost = nullptr;
    if (!e06test::fillE06Buffers(fixture.device, fixture.pool, e, tail, wId, xId, yId, error, xHost,
                                 yHost)) {
        failure = error;
        return false;
    }

    std::uint64_t weightBytesRead = 0xDEADBEEFDEADBEEFull;
    const Status status = e06test::callGemm(e.kernel, fixture.cache, fixture.queues, wId, xId, yId,
                                            e.n, e.rows, e.tokens, &weightBytesRead, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "gemm entry returned non-Ok: " + statusText(status);
        return false;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
        return false;
    }
    const std::uint64_t wantRead =
        e06test::e06ExpectedRead(e.weightBytesRead, e.kernel, e.n, e.rows);
    if (weightBytesRead != wantRead) {
        failure = "weightBytesRead=" + std::to_string(weightBytesRead) + ", expected " +
                  std::to_string(wantRead);
        return false;
    }
    const std::size_t yCount =
        static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.rows);
    if (!e06test::compareE06Numeric(yHost, yCount, e, error)) {
        failure = error;
        return false;
    }
    const std::size_t xCount = static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.n);
    const std::size_t xTotal = xCount + (tail == e06test::E06Tail::Both
                                             ? e06test::kE06SentinelFloats
                                             : 0);
    const std::size_t yTotal = yCount + (tail == e06test::E06Tail::None
                                             ? 0
                                             : e06test::kE06SentinelFloats);
    if (!e06test::checkE06Sentinels(xHost, xTotal, yHost, yTotal, tail, error)) {
        failure = error;
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a completed batch";
        return false;
    }

    fixture.pool.release(yId, kTask);
    fixture.pool.release(xId, kTask);
    fixture.pool.release(wId, kTask);
    return true;
}

// 族 F：tokens=1 时 E06 与 E05 的结果必须逐位相同（设计 §4.5）。
bool runCrossCase(const std::string& directory, const std::string& name, std::string& failure) {
    e06test::E06Expectation e;
    std::string error;
    if (!e06test::loadE06Expectation(directory, name, e, error)) {
        failure = error;
        return false;
    }
    if (e.mode != "e05_cross") {
        failure = "expected mode e05_cross, got '" + e.mode + "'";
        return false;
    }
    Fixture fixture;
    if (!e06test::runE06Cross(fixture.device, fixture.pool, fixture.queues, fixture.cache, e,
                              error)) {
        failure = error;
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a completed batch";
        return false;
    }
    return true;
}

// 族 K：同一夹具连续两次调用同参。全新缓存下第一次必编译（compile +1、hit +0），
// 第二次必须命中（compile 不变、hit +1）；两次输出逐位一致，且都过数值判定。
bool caseCacheRepeat(const std::string& directory, const std::string& name, std::string& failure) {
    e06test::E06Expectation e;
    std::string error;
    if (!e06test::loadE06Expectation(directory, name, e, error)) {
        failure = error;
        return false;
    }
    Fixture fixture;
    BufferId wId = 0;
    BufferId xId = 0;
    BufferId firstId = 0;
    BufferId secondId = 0;
    float* xHost = nullptr;
    float* first = nullptr;
    float* second = nullptr;
    if (!e06test::fillE06Buffers(fixture.device, fixture.pool, e, e06test::E06Tail::Both, wId, xId,
                                 firstId, error, xHost, first)) {
        failure = error;
        return false;
    }
    if (!e06test::allocFloats(fixture.pool,
                              static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.rows),
                              secondId, second, error)) {
        failure = error;
        return false;
    }
    const std::size_t yCount =
        static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.rows);
    for (std::size_t i = 0; i < yCount; ++i) {
        second[i] = e06test::e06YSentinel();
    }

    const std::uint64_t compile0 = fixture.cache.compileCount();
    const std::uint64_t hit0 = fixture.cache.hitCount();
    std::uint64_t read1 = 0xDEADBEEFDEADBEEFull;
    std::uint64_t read2 = 0xDEADBEEFDEADBEEFull;

    const Status firstStatus = e06test::callGemm(e.kernel, fixture.cache, fixture.queues, wId, xId,
                                                 firstId, e.n, e.rows, e.tokens, &read1, kTask);
    if (firstStatus.code != Status::Code::Ok) {
        failure = "first call returned non-Ok: " + statusText(firstStatus);
        return false;
    }
    if (fixture.cache.compileCount() != compile0 + 1 || fixture.cache.hitCount() != hit0) {
        failure = "first call did not compile exactly once (compile " +
                  std::to_string(fixture.cache.compileCount()) + ", hit " +
                  std::to_string(fixture.cache.hitCount()) + ")";
        return false;
    }

    std::vector<unsigned char> snapshot(yCount * sizeof(float));
    std::memcpy(snapshot.data(), first, snapshot.size());

    const Status secondStatus = e06test::callGemm(e.kernel, fixture.cache, fixture.queues, wId, xId,
                                                  secondId, e.n, e.rows, e.tokens, &read2, kTask);
    if (secondStatus.code != Status::Code::Ok) {
        failure = "second call returned non-Ok: " + statusText(secondStatus);
        return false;
    }
    if (fixture.cache.compileCount() != compile0 + 1 || fixture.cache.hitCount() != hit0 + 1) {
        failure = "second call did not hit the cache exactly once (compile " +
                  std::to_string(fixture.cache.compileCount()) + ", hit " +
                  std::to_string(fixture.cache.hitCount()) + ")";
        return false;
    }
    if (std::memcmp(snapshot.data(), second, snapshot.size()) != 0) {
        failure = "repeated run differs bitwise";
        return false;
    }
    const std::uint64_t wantRead =
        e06test::e06ExpectedRead(e.weightBytesRead, e.kernel, e.n, e.rows);
    if (read1 != wantRead || read2 != wantRead) {
        failure = "weightBytesRead=" + std::to_string(read1) + "/" + std::to_string(read2) +
                  ", expected " + std::to_string(wantRead);
        return false;
    }
    if (!e06test::compareE06Numeric(second, yCount, e, error)) {
        failure = error;
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a completed batch";
        return false;
    }

    fixture.pool.release(secondId, kTask);
    fixture.pool.release(firstId, kTask);
    fixture.pool.release(xId, kTask);
    fixture.pool.release(wId, kTask);
    return true;
}

// 非法用例的共同判定（设计 §5.2 / §7.2 族J）：拒收在碰 GPU 之前。
bool checkRejected(const Fixture& fixture, std::uint64_t compileBefore, std::uint64_t hitBefore,
                   const Status& status, std::string& failure) {
    if (status.code != Status::Code::InvalidArgument) {
        failure = "expected InvalidArgument, got " + statusText(status);
        return false;
    }
    if (status.stage != "queue") {
        failure = "expected stage=queue, got " + statusText(status);
        return false;
    }
    if (status.object != 0) {
        failure = "expected object=0, got " + statusText(status);
        return false;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
        return false;
    }
    if (fixture.cache.compileCount() != compileBefore || fixture.cache.hitCount() != hitBefore) {
        failure = "cache counters changed (compile " +
                  std::to_string(fixture.cache.compileCount()) + ", hit " +
                  std::to_string(fixture.cache.hitCount()) + ")";
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a rejected call";
        return false;
    }
    return true;
}

// 族J 的十二种拒收形态（每格式一组）。
enum class IllegalKind {
    N0,
    NTooBig,
    Rows0,
    RowsTooBig,
    Tokens0,
    TokensTooBig,
    WeightTooBig,
    XIndexOverflow,
    YIndexOverflow,
    AliasWx,
    AliasWy,
    AliasXy,
};

bool runIllegalCase(const std::string& kernel, IllegalKind kind, std::string& failure) {
    Fixture fixture;
    // 小占位缓冲：拒收发生在碰 GPU 之前，参数越界不要求缓冲真实够大。
    BufferId wId = 0;
    float* w = nullptr;
    BufferId xId = 0;
    float* x = nullptr;
    BufferId yId = 0;
    float* y = nullptr;
    std::string error;
    if (!e06test::allocFloats(fixture.pool, 32, wId, w, error)) {
        failure = error;
        return false;
    }
    if (!e06test::allocFloats(fixture.pool, 32, xId, x, error)) {
        failure = error;
        return false;
    }
    if (!e06test::allocFloats(fixture.pool, 2, yId, y, error)) {
        failure = error;
        return false;
    }

    const std::uint64_t compile0 = fixture.cache.compileCount();
    const std::uint64_t hit0 = fixture.cache.hitCount();
    std::uint64_t weightBytesRead = 0xDEADBEEFDEADBEEFull;

    std::uint32_t n = 32;
    std::uint32_t rows = 2;
    std::uint32_t tokens = 2;
    BufferId callW = wId;
    BufferId callY = yId;
    switch (kind) {
        case IllegalKind::N0:
            n = 0;
            break;
        case IllegalKind::NTooBig:
            n = 8193;  // kGemmMaxN + 1。
            break;
        case IllegalKind::Rows0:
            rows = 0;
            break;
        case IllegalKind::RowsTooBig:
            rows = 1048577;  // kGemmMaxRows + 1。
            break;
        case IllegalKind::Tokens0:
            tokens = 0;
            break;
        case IllegalKind::TokensTooBig:
            tokens = 2097153;  // kGemmMaxTokens + 1。
            break;
        case IllegalKind::WeightTooBig:
            // n = 8192、rows 使 rows·stride 超过 2^30（64 位算；设计 §5.2）。
            // F32 stride = 32768 → rows 65536；BF16 stride = 16384 → rows 131072；
            // Q8_0 stride = 8704 → rows 300000（2.61 GB）；IQ4_NL stride = 4608 →
            // rows 300000（1.38 GB）。两种块格式都取 300000，rows 仍在
            // kGemmMaxRows = 1048576 之内。
            n = 8192;
            tokens = 1;
            if (kernel == "gemm_f32") {
                rows = 65536u;
            } else if (kernel == "gemm_bf16") {
                rows = 131072u;
            } else {
                rows = 300000u;
            }
            break;
        case IllegalKind::XIndexOverflow:
            // tokens·n = 2^32（n = 2048、tokens = 2^21）：32 位下会回绕成 0。
            n = 2048;
            rows = 1;
            tokens = 2097152;
            break;
        case IllegalKind::YIndexOverflow:
            // tokens·rows = 2^32（rows = 2048、tokens = 2^21）。
            n = 1;
            rows = 2048;
            tokens = 2097152;
            break;
        case IllegalKind::AliasWx:
            callW = xId;  // W == x。
            break;
        case IllegalKind::AliasWy:
            callW = yId;  // W == y。
            break;
        case IllegalKind::AliasXy:
            callY = xId;  // x == y。
            break;
    }

    const Status status = e06test::callGemm(kernel, fixture.cache, fixture.queues, callW, xId, callY,
                                            n, rows, tokens, &weightBytesRead, kTask);
    if (!checkRejected(fixture, compile0, hit0, status, failure)) {
        return false;
    }
    if (weightBytesRead != 0xDEADBEEFDEADBEEFull) {
        failure = "rejected call wrote weightBytesRead";
        return false;
    }

    fixture.pool.release(yId, kTask);
    fixture.pool.release(xId, kTask);
    fixture.pool.release(wId, kTask);
    return true;
}

// ---- 解析器错路径用例（找茬 N1）------------------------------------
// loadE06Expectation 的错误路径此前零覆盖。这里给八条内联用例：每条在临时
// 目录里写一个坏掉的期望文件，断言加载器返回 false 且 error 非空。临时文件
// 写在 TMPDIR 下的唯一子目录里，跑完就删；绝不写进期望目录。

// 一份最小可用的 numeric F32 期望文件（n=2、rows=1、tokens=2）。八条坏用例
// 各自拿它当底稿，只坏一处。
constexpr const char* kBadBase =
    "kernel gemm_f32\n"
    "mode numeric\n"
    "n 2\n"
    "rows 1\n"
    "tokens 2\n"
    "weight_bytes 8\n"
    "atol 0x1.0p-30\n"
    "rtol 0x1.0p-23\n"
    "weights\n"
    "0000000000000000\n"
    "input x\n"
    "0x1.0p+0\n"
    "0x1.8p+0\n"
    "0x1.0p+0\n"
    "0x1.8p+0\n"
    "expected\n"
    "0x1.0p+0\n"
    "0x1.8p+0\n";

// 稀疏写法：x_nnz 声明 + "index value" 行（tokens·n = 4，下标 0..3）。
constexpr const char* kBadSparseHead =
    "kernel gemm_f32\n"
    "mode numeric\n"
    "n 2\n"
    "rows 1\n"
    "tokens 2\n"
    "weight_bytes 8\n"
    "x_nnz 2\n"
    "atol 0x1.0p-30\n"
    "rtol 0x1.0p-23\n"
    "weights\n"
    "0000000000000000\n"
    "input x\n";

// e05_cross 写法（只有五项头 + weights / input x 两段，没有 expected 段）。
// 这里比合法 cross 文件多一行 atol，是它唯一的毛病。
constexpr const char* kBadCross =
    "kernel gemm_f32\n"
    "mode e05_cross\n"
    "n 2\n"
    "rows 1\n"
    "tokens 2\n"
    "atol 0x1.0p-30\n"
    "weights\n"
    "0000000000000000\n"
    "input x\n"
    "0x1.0p+0\n"
    "0x1.8p+0\n"
    "0x1.0p+0\n"
    "0x1.8p+0\n";

std::string replaceOnce(std::string text, const std::string& from, const std::string& to) {
    const auto pos = text.find(from);
    if (pos == std::string::npos) {
        return text;
    }
    text.replace(pos, from.size(), to);
    return text;
}

struct BadExpectation {
    const char* name;
    std::string content;
};

std::vector<BadExpectation> buildBadExpectations() {
    const std::string base = kBadBase;
    const std::string sparseHead = kBadSparseHead;
    const std::string tail = "expected\n0x1.0p+0\n0x1.8p+0\n";
    std::vector<BadExpectation> out;
    // 1. 头里的 kernel 不在清单内。
    out.push_back({"bad_unknown_kernel", replaceOnce(base, "kernel gemm_f32", "kernel gemm_q9_9")});
    // 2. 头里多一个清单外的 key。
    out.push_back({"bad_unknown_key", replaceOnce(base, "weights\n", "foo 1\nweights\n")});
    // 3. 同一个 key 出现两次。
    out.push_back({"bad_duplicate_key", replaceOnce(base, "n 2\n", "n 2\nn 32\n")});
    // 4. numeric 缺 atol。
    out.push_back({"bad_missing_key", replaceOnce(base, "atol 0x1.0p-30\n", "")});
    // 5. mode e05_cross 却带 atol 行。
    out.push_back({"bad_cross_with_atol", kBadCross});
    // 6. x_nnz 声明 3 行，input x 段一行也没有（声明与实际行数不一致）。
    out.push_back({"bad_x_nnz_mismatch", replaceOnce(sparseHead + tail, "x_nnz 2", "x_nnz 3")});
    // 7. 稀疏下标 4 ≥ tokens·n = 4。
    out.push_back({"bad_sparse_index_out_of_range",
                   sparseHead + "0 0x1.0p+0\n4 0x1.0p+0\n" + tail});
    // 8. 稀疏下标重复（0, 0），不是严格升序。
    out.push_back({"bad_sparse_index_duplicate",
                   sparseHead + "0 0x1.0p+0\n0 0x1.0p+0\n" + tail});
    return out;
}

bool runBadExpectationCase(const std::string& name, const std::string& content, std::string& failure) {
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::temp_directory_path(ec);
    if (ec) {
        failure = "temp_directory_path failed: " + ec.message();
        return false;
    }
    // 唯一子目录：TMPDIR 下的 e06-bad-<时刻>-<用例名>。
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path dir = base / ("e06-bad-" + std::to_string(stamp) + "-" + name);
    std::filesystem::remove_all(dir, ec);
    ec.clear();
    if (!std::filesystem::create_directory(dir, ec) || ec) {
        failure = "cannot create " + dir.string() + ": " + ec.message();
        return false;
    }
    {
        std::ofstream out(dir / (name + ".txt"), std::ios::binary);
        if (!out) {
            failure = "cannot write the bad expectation file";
            std::filesystem::remove_all(dir, ec);
            return false;
        }
        out << content;
    }
    e06test::E06Expectation parsed;
    std::string error;
    const bool loaded = e06test::loadE06Expectation(dir.string(), name, parsed, error);
    std::filesystem::remove_all(dir, ec);
    if (loaded) {
        failure = "loadE06Expectation accepted a malformed file";
        return false;
    }
    if (error.empty()) {
        failure = "loadE06Expectation returned false but the error text is empty";
        return false;
    }
    // 触发了哪条加载器检查：写 stderr，不干扰 stdout 的 PASS / FAIL 格式。
    std::fprintf(stderr, "note %s: %s\n", name.c_str(), error.c_str());
    return true;
}

struct Case {
    std::string name;
    std::function<bool(std::string&)> run;
};

std::vector<Case> buildCases(const std::string& directory) {
    std::vector<Case> cases;
    auto addNumeric = [&cases, &directory](const std::string& name, e06test::E06Tail tail) {
        cases.push_back(Case{name, [directory, name, tail](std::string& failure) {
                         return runNumericCase(directory, name, tail, failure);
                     }});
    };
    auto addCross = [&cases, &directory](const std::string& name) {
        cases.push_back(Case{name, [directory, name](std::string& failure) {
                         return runCrossCase(directory, name, failure);
                     }});
    };

    for (const FormatSpec& format : kFormats) {
        const std::string f = format.token;
        // 本格式的块元素数（设计 §7.2）：Q8_0 / IQ4_NL / BF16 / F32 取 32，
        // Q4_K 取 256。各族的 n 都按它派生，四个旧格式的取值与 .01 / .02 一致。
        const std::uint32_t blockN = format.blockN;
        // 族二 A 末位置不越读 x、不越写 y（哨兵尾；设计 §7.2）。放在最前面，
        // 变异验证（去掉 t >= tokens 守卫）时这些用例先跑、FAIL 行先出现。
        for (std::uint32_t tokens : {2u, 4u}) {
            addNumeric(caseName("fam2a", f.c_str(), blockN, 2, tokens), e06test::E06Tail::Both);
        }
        // 族二 A′ n 的尾块（只有有块格式有；F32 / BF16 无块、跳过）。
        // x 恰为 tokens·n 个 float、y 带哨兵尾（设计 §7.2 的 E06Tail::YOnly）。
        if (format.fam2apN != 0) {
            addNumeric(caseName("fam2ap", f.c_str(), format.fam2apN, 2, 2), e06test::E06Tail::YOnly);
        }
        // 族二 B 矩阵后毒：权重段 = 矩阵 + 256 字节毒；x / y 带哨兵尾。
        addNumeric(caseName("fam2b", f.c_str(), blockN, 2, 2), e06test::E06Tail::Both);
        // 族二 C 恰好长度：x / y 都恰为有效长度。
        addNumeric(caseName("fam2c", f.c_str(), blockN, 2, 2), e06test::E06Tail::None);
        // 族一 读取量：n ∈ {块−1, 块, 块+1, 2块−1, 2块} × rows ∈ {1,2} ×
        // tokens ∈ {1,2}（设计 §7.2）。
        const std::uint32_t readN[5] = {blockN - 1u, blockN, blockN + 1u, 2u * blockN - 1u,
                                        2u * blockN};
        for (std::uint32_t n : readN) {
            for (std::uint32_t rows : {1u, 2u}) {
                for (std::uint32_t tokens : {1u, 2u}) {
                    addNumeric(caseName("fam1", f.c_str(), n, rows, tokens), e06test::E06Tail::Both);
                }
            }
        }
        // 族C 位置数落在线程组边界前后（rows=2）：tokens ∈ {1,2,255,256,257,511,512}。
        for (std::uint32_t tokens : {1u, 2u, 255u, 256u, 257u, 511u, 512u}) {
            addNumeric(caseName("famc", f.c_str(), blockN, 2, tokens), e06test::E06Tail::Both);
        }
        // 族C-rows1 位置数本身跨线程组边界（rows=1）。
        for (std::uint32_t tokens : {255u, 256u, 257u}) {
            addNumeric(caseName("famc1", f.c_str(), blockN, 1, tokens), e06test::E06Tail::Both);
        }
        // 族D 大 tokens 下不跨位置串位（只有 Q8_0 + Q4_K；设计 §7.2）。
        if (format.hasFamD) {
            addNumeric(caseName("famd", f.c_str(), blockN, 2, 4096), e06test::E06Tail::Both);
        }
        // 族E 大 tokens 的末位置 + 读取量（只有 Q8_0；设计 §7.2）。
        if (format.hasFamE) {
            addNumeric(caseName("fame", f.c_str(), blockN, 1, 8192), e06test::E06Tail::Both);
        }
        // 族G 冲激扫描：n=块 扫 p=0..块−1；n=2块 八个点；n=块+1 的 p=块。
        for (std::uint32_t p = 0; p <= blockN - 1u; ++p) {
            addNumeric(caseName("famg", f.c_str(), blockN, 2, 2, ("p" + std::to_string(p)).c_str()),
                       e06test::E06Tail::Both);
        }
        static const std::uint32_t kImpulse2P[] = {0, 15, 31, 32, 33, 47, 48, 63};
        for (std::uint32_t p : kImpulse2P) {
            addNumeric(caseName("famg", f.c_str(), 2u * blockN, 2, 2,
                                ("p" + std::to_string(p)).c_str()),
                       e06test::E06Tail::Both);
        }
        addNumeric(caseName("famg", f.c_str(), blockN + 1u, 2, 2,
                            ("p" + std::to_string(blockN)).c_str()),
                   e06test::E06Tail::Both);
        // 族H1 稀疏多点 / 族H2 稠密小 n / 族H3 稠密真实 n。
        addNumeric(caseName("famh1", f.c_str(), blockN, 2, 2), e06test::E06Tail::Both);
        addNumeric(caseName("famh2", f.c_str(), blockN, 4, 2), e06test::E06Tail::Both);
        addNumeric(caseName("famh3", f.c_str(), format.famh3N, 1, 128), e06test::E06Tail::Both);
        // 族I fp16 标度：Q8_0 与 Q4_K 的 d 覆盖 0 / 次正规 2^-24 / 负值 -0.5 /
        // 最大有限 65504，四条独立用例（设计 §7.2；n 一律 256）。
        if (format.hasFamI) {
            for (int j = 0; j < 4; ++j) {
                addNumeric(caseName("fami", f.c_str(), 256, 2, 2, ("d" + std::to_string(j)).c_str()),
                           e06test::E06Tail::Both);
            }
        }
        // 族F 与 E05 交叉对照（tokens=1，逐位相同）。
        addCross(caseName("famf", f.c_str(), blockN, 2, 1));
        // 族K 缓存命中不重编 / 重复提交结果一致。
        {
            const std::string name = caseName("famk", f.c_str(), blockN, 2, 2);
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                             return caseCacheRepeat(directory, name, failure);
                         }});
        }
    }

    // 非法用例：60 条（族J，每格式 12 条 × 5 格式）。
    const std::pair<const char*, IllegalKind> kRejects[] = {
        {"_n0", IllegalKind::N0},
        {"_ntoo_big", IllegalKind::NTooBig},
        {"_rows0", IllegalKind::Rows0},
        {"_rows_too_big", IllegalKind::RowsTooBig},
        {"_tokens0", IllegalKind::Tokens0},
        {"_tokens_too_big", IllegalKind::TokensTooBig},
        {"_weight_too_big", IllegalKind::WeightTooBig},
        {"_x_index_overflow", IllegalKind::XIndexOverflow},
        {"_y_index_overflow", IllegalKind::YIndexOverflow},
        {"_alias_wx", IllegalKind::AliasWx},
        {"_alias_wy", IllegalKind::AliasWy},
        {"_alias_xy", IllegalKind::AliasXy},
    };
    for (const FormatSpec& format : kFormats) {
        for (const auto& reject : kRejects) {
            const std::string name =
                std::string("famj_") + format.token + reject.first;
            const std::string kernel = format.kernel;
            const IllegalKind kind = reject.second;
            cases.push_back(Case{name, [kernel, kind](std::string& failure) {
                             return runIllegalCase(kernel, kind, failure);
                         }});
        }
    }
    // 解析器错路径用例：8 条（找茬 N1）。每条喂一个坏文件，断言加载器拒绝。
    for (const BadExpectation& bad : buildBadExpectations()) {
        const std::string name = bad.name;
        const std::string content = bad.content;
        cases.push_back(Case{name, [name, content](std::string& failure) {
                         return runBadExpectationCase(name, content, failure);
                     }});
    }
    return cases;
}

int g_ran = 0;
int g_failures = 0;

}  // namespace

int main(int argc, char** argv) {
    // 真实后端证明（设计 §7 / verification.md）：打印设备名与 deviceKey。
    {
        Device probe;
        std::printf("device: name=%s key=%s available=%d\n", probe.deviceName().c_str(),
                    probe.deviceKey().c_str(), probe.available() ? 1 : 0);
    }

    if (argc < 2) {
        std::printf("usage: runtime_e06_selftest <expectation-dir> [case-name ...]\n");
        return a04::kExitInvalidUsage;
    }
    const std::string directory = argv[1];

    const std::vector<Case> cases = buildCases(directory);

    std::vector<std::string> wanted;
    for (int i = 2; i < argc; ++i) wanted.emplace_back(argv[i]);
    for (const std::string& name : wanted) {
        bool known = false;
        for (const Case& entry : cases) {
            if (name == entry.name) {
                known = true;
                break;
            }
        }
        if (!known) {
            std::printf("unknown case name: %s\n", name.c_str());
            return a04::kExitInvalidUsage;
        }
    }

    for (const Case& entry : cases) {
        if (!wanted.empty()) {
            bool selected = false;
            for (const std::string& name : wanted) {
                if (name == entry.name) {
                    selected = true;
                    break;
                }
            }
            if (!selected) continue;
        }

        std::string failure;
        const bool passed = entry.run(failure);
        ++g_ran;
        if (passed) {
            std::printf("PASS %s\n", entry.name.c_str());
        } else {
            ++g_failures;
            std::printf("FAIL %s: %s\n", entry.name.c_str(), failure.c_str());
        }
        std::fflush(stdout);
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
