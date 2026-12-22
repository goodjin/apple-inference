// runtime/runtime_q4_1_selftest.cpp —— F03-pre.Q4_1.gemm.01 的自测。
//
// 权威设计：docs/engine/design/F-engine.md（v2.1）§5.1（Q4_1 内核决策与验收
// 两句）、§1.4（CPU 解码辅助的落点与验收）、§7.1.1（swiglu 分块不改 E04）。
//
// 用例清单：
//   - 17 条数值用例（期望文件 tests/runtime/q4_1/expected/q4_1_n<n>_r<rows>_t<T>.txt）：
//     n ∈ {32, 64, 896, 2560}、rows ∈ {1, 2, 14, 896, 2560}、T ∈ {1, 2, 5, 16}
//     的一个覆盖矩阵（重量大的形状受期望目录 ≤ 2 MB 的预算限制，见生成脚本
//     的 CASES 表与说明）。
//   - 1 条 CPU 解码辅助用例（dequant 模式，合成块，覆盖 d=0 / m 负 / nibble 极值）。
//   - 1 条确定性用例（同一夹具连跑两次：首次编译、第二次命中缓存，两次输出
//     逐位相同）。
//   - 13 条非法参数用例：n=0 / n 非 32 倍数 / n>8192 / rows=0 / rows>1048576 /
//     T=0 / T>2097152 / 权重过大 / T·n 溢出 / T·rows 溢出 / W==x / W==y /
//     x==y。判定：InvalidArgument、stage=queue、object=0、task 正确、缓存计数
//     与在途计数不变（证明没碰 GPU）、拒收路径不写 weightBytesRead。
//   - 可选的真权重对拍（argv[2] 指向一个目录）：小模型 token_embd.weight 的
//     前若干行（Q4_1，896 元素/行）——CPU 解码辅助与 Python
//     gguf.types.q4_1.dequantize_row_q4_1 逐值对照，并用同样的真权重跑一次
//     gemm_q4_1，与 Python gguf.scalar.matmul 的结果对照。
//
// 判定口径：|double(actual) − expected| ≤ atol + rtol·|expected|（double 域），
// 两边都 NaN 算相等、±0 不区分、Inf 不测；期望、容差、输入全部来自期望文件
// （生成脚本现算冻结），自测不生成输入、不重算参照与容差。
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误（缺期望目录）、
// 4=有失败、5=无用例。
// GPU 用例必须跑在真实 Metal 后端上（打印 deviceName 与缓存计数），不做 CPU 回退。
#include "q4_1_test_support.hpp"

#include "gemm.hpp"
#include "pipeline.hpp"
#include "q4_1_cpu.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::BufferId;
using rt::BufferPool;
using rt::Device;
using rt::Status;

constexpr const char* kTask = "q4_1.selftest";

// 一个用例一份全新运行时：Device / BufferPool / QueueSet / PipelineCache。
// 析构按逆序进行（cache → queues → pool → device）。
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

// 数值用例的形状矩阵（n / rows / tokens）。
struct Shape {
    std::uint32_t n;
    std::uint32_t rows;
    std::uint32_t tokens;
};

const Shape kNumericShapes[] = {
    {32, 1, 1},     {32, 2, 2},     {32, 14, 5},   {32, 896, 1},   {32, 2560, 1},
    {64, 1, 1},     {64, 2, 16},    {64, 14, 2},   {64, 896, 1},   {64, 2560, 1},
    {896, 1, 1},    {896, 2, 5},    {896, 14, 16},
    {2560, 1, 1},   {2560, 2, 2},   {2560, 14, 5}, {2560, 896, 1},
};

std::string caseName(std::uint32_t n, std::uint32_t rows, std::uint32_t tokens) {
    return "q4_1_n" + std::to_string(n) + "_r" + std::to_string(rows) + "_t" +
           std::to_string(tokens);
}

// 数值用例：装 W / x / y → 调 gemm_q4_1 → 断言 weightBytesRead → 与期望逐元素
// 对照 → 断言哨兵尾未变。
bool runNumericCase(const std::string& directory, const std::string& name, std::string& failure) {
    q41test::Q41Expectation e;
    std::string error;
    if (!q41test::loadQ41Expectation(directory, name, e, error)) {
        failure = error;
        return false;
    }
    if (e.mode != "numeric") {
        failure = "expected mode numeric, got '" + e.mode + "'";
        return false;
    }
    Fixture fixture;
    BufferId wId = 0;
    BufferId xId = 0;
    BufferId yId = 0;
    float* xHost = nullptr;
    float* yHost = nullptr;
    if (!q41test::fillQ41Buffers(fixture.pool, e, wId, xId, yId, error, xHost, yHost)) {
        failure = error;
        return false;
    }
    std::uint64_t weightBytesRead = 0xDEADBEEFDEADBEEFull;
    const Status status = rt::gemm_q4_1(fixture.cache, fixture.queues, wId, xId, yId, e.n, e.rows,
                                         e.tokens, &weightBytesRead, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "gemm_q4_1 returned non-Ok: " + statusText(status);
        return false;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
        return false;
    }
    const std::uint64_t wantRead =
        e.weightBytesRead != 0 ? e.weightBytesRead
                               : q41test::q41StrideBytes(e.n) * static_cast<std::uint64_t>(e.rows);
    if (weightBytesRead != wantRead) {
        failure = "weightBytesRead=" + std::to_string(weightBytesRead) + ", expected " +
                  std::to_string(wantRead);
        return false;
    }
    const std::size_t yCount =
        static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.rows);
    if (!q41test::compareQ41Numeric(yHost, yCount, e, error)) {
        failure = error;
        return false;
    }
    const std::size_t xCount = static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.n);
    if (!q41test::checkQ41Sentinels(xHost, xCount + q41test::kQ41SentinelFloats, yHost,
                                     yCount + q41test::kQ41SentinelFloats, error)) {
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

// 确定性用例：同一夹具连跑两次，首次编译、第二次命中缓存，两次输出逐位相同。
bool runDeterminismCase(const std::string& directory, const std::string& name,
                         std::string& failure) {
    q41test::Q41Expectation e;
    std::string error;
    if (!q41test::loadQ41Expectation(directory, name, e, error)) {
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
    if (!q41test::fillQ41Buffers(fixture.pool, e, wId, xId, firstId, error, xHost, first)) {
        failure = error;
        return false;
    }
    const std::size_t yCount =
        static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.rows);
    if (!q41test::allocFloats(fixture.pool, yCount, secondId, second, error)) {
        failure = error;
        return false;
    }
    for (std::size_t i = 0; i < yCount; ++i) {
        second[i] = q41test::q41YSentinel();
    }
    const std::uint64_t compile0 = fixture.cache.compileCount();
    const std::uint64_t hit0 = fixture.cache.hitCount();
    const Status firstStatus = rt::gemm_q4_1(fixture.cache, fixture.queues, wId, xId, firstId, e.n,
                                              e.rows, e.tokens, nullptr, kTask);
    if (firstStatus.code != Status::Code::Ok) {
        failure = "first call returned non-Ok: " + statusText(firstStatus);
        return false;
    }
    if (fixture.cache.compileCount() != compile0 + 1 || fixture.cache.hitCount() != hit0) {
        failure = "first call did not compile exactly once";
        return false;
    }
    std::vector<unsigned char> snapshot(yCount * sizeof(float));
    std::memcpy(snapshot.data(), first, snapshot.size());
    const Status secondStatus = rt::gemm_q4_1(fixture.cache, fixture.queues, wId, xId, secondId, e.n,
                                               e.rows, e.tokens, nullptr, kTask);
    if (secondStatus.code != Status::Code::Ok) {
        failure = "second call returned non-Ok: " + statusText(secondStatus);
        return false;
    }
    if (fixture.cache.compileCount() != compile0 + 1 || fixture.cache.hitCount() != hit0 + 1) {
        failure = "second call did not hit the cache exactly once";
        return false;
    }
    if (std::memcmp(snapshot.data(), second, snapshot.size()) != 0) {
        failure = "repeated run differs bitwise";
        return false;
    }
    fixture.pool.release(secondId, kTask);
    fixture.pool.release(firstId, kTask);
    fixture.pool.release(xId, kTask);
    fixture.pool.release(wId, kTask);
    return true;
}

// 非法参数用例的形态。
enum class IllegalKind {
    N0,
    NNotMultiple32,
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

bool runIllegalCase(IllegalKind kind, std::string& failure) {
    Fixture fixture;
    BufferId wId = 0;
    float* w = nullptr;
    BufferId xId = 0;
    float* x = nullptr;
    BufferId yId = 0;
    float* y = nullptr;
    std::string error;
    if (!q41test::allocFloats(fixture.pool, 32, wId, w, error)) {
        failure = error;
        return false;
    }
    if (!q41test::allocFloats(fixture.pool, 32, xId, x, error)) {
        failure = error;
        return false;
    }
    if (!q41test::allocFloats(fixture.pool, 2, yId, y, error)) {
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
        case IllegalKind::NNotMultiple32:
            n = 33;  // Q4_1 的权威解码以整块为前提。
            break;
        case IllegalKind::NTooBig:
            n = 8193;
            break;
        case IllegalKind::Rows0:
            rows = 0;
            break;
        case IllegalKind::RowsTooBig:
            rows = 1048577;
            break;
        case IllegalKind::Tokens0:
            tokens = 0;
            break;
        case IllegalKind::TokensTooBig:
            tokens = 2097153;
            break;
        case IllegalKind::WeightTooBig:
            // n = 8192 → stride = 256·20 = 5120；rows 300000 → 1.536 GB > 2^30。
            n = 8192;
            rows = 300000;
            tokens = 1;
            break;
        case IllegalKind::XIndexOverflow:
            // tokens·n = 2^32（n = 2048、tokens = 2^21）。
            n = 2048;
            rows = 1;
            tokens = 2097152;
            break;
        case IllegalKind::YIndexOverflow:
            // tokens·rows = 2^32（rows = 2048、tokens = 2^21）。
            n = 32;
            rows = 2048;
            tokens = 2097152;
            break;
        case IllegalKind::AliasWx:
            callW = xId;
            break;
        case IllegalKind::AliasWy:
            callW = yId;
            break;
        case IllegalKind::AliasXy:
            callY = xId;
            break;
    }
    const Status status =
        rt::gemm_q4_1(fixture.cache, fixture.queues, callW, xId, callY, n, rows, tokens,
                      &weightBytesRead, kTask);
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
    if (fixture.cache.compileCount() != compile0 || fixture.cache.hitCount() != hit0) {
        failure = "cache counters changed on a rejected call";
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a rejected call";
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

// ---- 真权重对拍（可选，argv[2] 指向一个目录）----------------------------
//
// 目录里的文件（都由生成脚本从真实 GGUF 产出）：
//   weights.bin      —— K 行 × 560 字节（n = 896）的 Q4_1 原始字节
//   dequant.txt      —— K×896 行，每行一个十六进制浮点（Python 解码参照）
//   x.bin            —— n 个 float32 的原始字节（little-endian）
//   y.txt            —— K 行，每行一个十六进制浮点（Python matmul 参照）
//   tolerance.txt    —— 两行：atol <hex> / rtol <hex>
bool readBinary(const std::string& path, std::vector<unsigned char>& out, std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot open " + path;
        return false;
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    if (size < 0) {
        error = "cannot size " + path;
        return false;
    }
    out.resize(static_cast<std::size_t>(size));
    if (size > 0) {
        stream.read(reinterpret_cast<char*>(out.data()), size);
        if (static_cast<std::streamoff>(stream.gcount()) != size) {
            error = "short read on " + path;
            return false;
        }
    }
    return true;
}

bool readHexFloats(const std::string& path, std::vector<float>& out, std::string& error) {
    std::ifstream stream(path);
    if (!stream) {
        error = "cannot open " + path;
        return false;
    }
    std::string line;
    int lineNumber = 0;
    while (std::getline(stream, line)) {
        ++lineNumber;
        const std::string text = q41test::trim(line);
        if (text.empty()) {
            continue;
        }
        char* end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        if (end == text.c_str() || *end != '\0') {
            error = path + ":" + std::to_string(lineNumber) + ": bad float token";
            return false;
        }
        out.push_back(static_cast<float>(value));
    }
    return true;
}

bool runRealWeightCheck(const std::string& directory, std::string& failure) {
    std::vector<unsigned char> weights;
    std::vector<float> dequantExpected;
    std::vector<unsigned char> xBytes;
    std::vector<float> yExpected;
    std::string error;
    if (!readBinary(directory + "/weights.bin", weights, error)) {
        failure = error;
        return false;
    }
    if (!readHexFloats(directory + "/dequant.txt", dequantExpected, error)) {
        failure = error;
        return false;
    }
    if (!readBinary(directory + "/x.bin", xBytes, error)) {
        failure = error;
        return false;
    }
    if (!readHexFloats(directory + "/y.txt", yExpected, error)) {
        failure = error;
        return false;
    }
    // 容差。
    double atol = 0.0;
    double rtol = 0.0;
    {
        std::ifstream stream(directory + "/tolerance.txt");
        if (!stream) {
            failure = "cannot open " + directory + "/tolerance.txt";
            return false;
        }
        std::string key;
        double value = 0.0;
        while (stream >> key >> value) {
            if (key == "atol") {
                atol = value;
            } else if (key == "rtol") {
                rtol = value;
            }
        }
    }
    const std::uint32_t n = 896;
    const std::uint64_t rowBytes = q41test::q41StrideBytes(n);
    if (weights.size() % rowBytes != 0 || weights.empty()) {
        failure = "weights.bin size is not a multiple of the row size";
        return false;
    }
    const std::size_t rows = static_cast<std::size_t>(weights.size() / rowBytes);
    if (dequantExpected.size() != rows * n) {
        failure = "dequant.txt has " + std::to_string(dequantExpected.size()) +
                  " values, expected rows·n = " + std::to_string(rows * n);
        return false;
    }
    if (yExpected.size() != rows) {
        failure = "y.txt has " + std::to_string(yExpected.size()) + " values, expected rows = " +
                  std::to_string(rows);
        return false;
    }
    if (xBytes.size() != n * sizeof(float)) {
        failure = "x.bin size mismatch";
        return false;
    }

    // 1) CPU 解码辅助与 Python 解码参照逐值对照。
    for (std::size_t r = 0; r < rows; ++r) {
        std::vector<float> decoded(n, 0.0f);
        if (!rt::q4_1_dequantize_row(weights.data() + r * rowBytes, rowBytes, n, decoded.data())) {
            failure = "q4_1_dequantize_row returned false";
            return false;
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            const double want = static_cast<double>(dequantExpected[r * n + i]);
            const double got = static_cast<double>(decoded[i]);
            const double limit = atol + rtol * std::fabs(want);
            if (!(std::fabs(got - want) <= limit)) {
                std::ostringstream text;
                text << "row " << r << " element " << i << ": cpu=" << got << " python=" << want
                     << " limit=" << limit;
                failure = text.str();
                return false;
            }
        }
    }

    // 2) 同一份真权重跑一次 gemm_q4_1（T=1），与 Python matmul 参照对照。
    Fixture fixture;
    BufferId wId = 0;
    BufferId xId = 0;
    BufferId yId = 0;
    void* wCpu = nullptr;
    float* xHost = nullptr;
    float* yHost = nullptr;
    if (!q41test::allocBytes(fixture.pool, weights.size(), wId, wCpu, error)) {
        failure = error;
        return false;
    }
    std::memcpy(wCpu, weights.data(), weights.size());
    if (!q41test::allocFloats(fixture.pool, n + q41test::kQ41SentinelFloats, xId, xHost, error)) {
        failure = error;
        return false;
    }
    std::memcpy(xHost, xBytes.data(), xBytes.size());
    for (std::size_t i = 0; i < q41test::kQ41SentinelFloats; ++i) {
        xHost[n + i] = q41test::q41XSentinel();
    }
    if (!q41test::allocFloats(fixture.pool, rows + q41test::kQ41SentinelFloats, yId, yHost, error)) {
        failure = error;
        return false;
    }
    for (std::size_t i = 0; i < rows + q41test::kQ41SentinelFloats; ++i) {
        yHost[i] = q41test::q41YSentinel();
    }
    const Status status = rt::gemm_q4_1(fixture.cache, fixture.queues, wId, xId, yId, n,
                                         static_cast<std::uint32_t>(rows), 1, nullptr, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "gemm_q4_1 returned non-Ok on real weights: " + statusText(status);
        return false;
    }
    for (std::size_t r = 0; r < rows; ++r) {
        const double want = static_cast<double>(yExpected[r]);
        const double got = static_cast<double>(yHost[r]);
        const double limit = atol + rtol * std::fabs(want);
        if (!(std::fabs(got - want) <= limit)) {
            std::ostringstream text;
            text << "row " << r << ": gpu=" << got << " python=" << want << " limit=" << limit;
            failure = text.str();
            return false;
        }
    }
    std::printf("real-weights check: rows=%zu n=%u atol=%g rtol=%g device=%s\n", rows, n, atol,
                rtol, fixture.device.deviceName().c_str());
    fixture.pool.release(yId, kTask);
    fixture.pool.release(xId, kTask);
    fixture.pool.release(wId, kTask);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <expectation-dir> [real-weight-dir]\n", argv[0]);
        return a04::kExitInvalidUsage;
    }
    const std::string directory = argv[1];
    int cases = 0;
    int failures = 0;

    {
        Fixture probe;
        std::printf("device=%s\n", probe.device.deviceName().c_str());
    }

    // 数值用例。
    for (const Shape& shape : kNumericShapes) {
        const std::string name = caseName(shape.n, shape.rows, shape.tokens);
        std::string failure;
        ++cases;
        if (!runNumericCase(directory, name, failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), failure.c_str());
        }
    }

    // CPU 解码辅助用例。
    {
        const std::string name = "dequant_synth_n96";
        std::string failure;
        ++cases;
        q41test::Q41Expectation e;
        std::string error;
        if (!q41test::loadQ41Expectation(directory, name, e, error)) {
            ++failures;
            std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), error.c_str());
        } else if (e.mode != "dequant") {
            ++failures;
            std::fprintf(stderr, "FAIL %s: expected mode dequant\n", name.c_str());
        } else if (!q41test::runQ41DequantCheck(e, failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), failure.c_str());
        }
    }

    // 确定性用例（复用一条数值用例的形状）。
    {
        const std::string name = caseName(64, 14, 2);
        std::string failure;
        ++cases;
        if (!runDeterminismCase(directory, name, failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL determinism(%s): %s\n", name.c_str(), failure.c_str());
        }
    }

    // 非法参数用例。
    const IllegalKind illegalKinds[] = {
        IllegalKind::N0,          IllegalKind::NNotMultiple32, IllegalKind::NTooBig,
        IllegalKind::Rows0,       IllegalKind::RowsTooBig,     IllegalKind::Tokens0,
        IllegalKind::TokensTooBig, IllegalKind::WeightTooBig,  IllegalKind::XIndexOverflow,
        IllegalKind::YIndexOverflow, IllegalKind::AliasWx,     IllegalKind::AliasWy,
        IllegalKind::AliasXy,
    };
    for (IllegalKind kind : illegalKinds) {
        std::string failure;
        ++cases;
        if (!runIllegalCase(kind, failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL illegal(%d): %s\n", static_cast<int>(kind), failure.c_str());
        }
    }

    // 真权重对拍（可选）。
    if (argc >= 3) {
        std::string failure;
        ++cases;
        if (!runRealWeightCheck(argv[2], failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL real-weights: %s\n", failure.c_str());
        }
    }

    std::printf("cases=%d failures=%d\n", cases, failures);
    if (cases == 0) {
        return a04::kExitNoTestsRun;
    }
    return failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
