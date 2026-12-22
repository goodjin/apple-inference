// runtime/runtime_q4_1_gemv_selftest.cpp —— F03-pre.Q4_1.gemv.01 的自测。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§5.1（Q4_1 内核决策与验收
// 两句：对 Python 参照落在冻结容差内；与 gemm_q4_1 T=1 逐位相同）、§11.1
// （F03-pre.Q4_1.gemv.01 行）。
//
// 用例清单：
//   - 17 条数值用例（期望文件 tests/runtime/q4_1_gemv/expected/q4_1_gemv_n<n>_r<rows>.txt）：
//     n ∈ {32, 64, 896, 2560}、rows ∈ {1, 2, 14, 896, 2560} 的 4×5 网格代表点：
//       n=32  rows ∈ {1, 2, 14, 896, 2560}
//       n=64  rows ∈ {1, 2, 14, 896, 2560}
//       n=896 rows ∈ {1, 2, 14, 896}
//       n=2560 rows ∈ {1, 2, 14}
//     （(2560,896) 的权重 1.43 MB 超过期望目录 ≤1 MB 预算，改由真权重对拍的
//     blk.0.ffn_down.weight 覆盖；见生成脚本 CASES 说明。）
//     每条用例：调 gemv_q4_1 → 对 Python 参照的冻结容差 → 哨兵尾未变 → 同一
//     份 W/x 再调 gemm_q4_1（T=1）→ 两个 y 逐字节相同（本卡验收核心）。
//   - 1 条确定性用例（同一夹具连跑两次：首次编译、第二次命中缓存，两次输出
//     逐位相同）。
//   - 9 条非法参数用例：n=0 / n 非 32 倍数 / n>8192 / rows=0 / rows>1048576 /
//     权重过大 / W==x / W==y / x==y。判定：InvalidArgument、stage=queue、
//     object=0、task 正确、缓存计数与在途计数不变（证明没碰 GPU）、拒收路径
//     不写 weightBytesRead。gemv 接口没有 tokens 参数（T 固定 1）也没有缓冲
//     字节数参数（与 E05 五格式相同），故这两类不可测。
//   - 可选的真权重对拍（argv[2] 指向一个目录，由生成脚本 --real-check 产出）：
//     token_embd.weight（n=896）前几行与/或 blk.0.ffn_down.weight（n=2560、
//     rows=896）；CPU 解码辅助对 Python 解码、gemv_q4_1 对 Python matmul、
//     gemv_q4_1 与 gemm_q4_1 T=1 逐字节相同。
//
// 判定口径：|double(actual) − expected| ≤ atol + rtol·|expected|（double 域），
// 两边都 NaN 算相等、±0 不区分、Inf 不测；期望、容差、输入全部来自期望文件
// （生成脚本现算冻结），自测不生成输入、不重算参照与容差。
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误（缺期望目录）、
// 4=有失败、5=无用例。
// GPU 用例必须跑在真实 Metal 后端上（打印 deviceName），不做 CPU 回退。
#include "q4_1_gemv_test_support.hpp"

// 产品头用途（评审 N1：只留实际用到的）：
//   gemm.hpp     —— rt::gemm_q4_1（T=1 逐字节对照）
//   gemv.hpp     —— rt::gemv_q4_1（被测入口）
//   pipeline.hpp —— rt::PipelineCache（Fixture 持有）
//   q4_1_cpu.hpp —— rt::q4_1_dequantize_row / rt::q4_1_row_bytes（真权重对拍）
//   queue.hpp    —— rt::QueueSet（Fixture 持有）
//   runtime.hpp  —— rt::Device / rt::BufferPool / rt::Status（Fixture 与分配）
#include "gemm.hpp"
#include "gemv.hpp"
#include "pipeline.hpp"
#include "q4_1_cpu.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

constexpr const char* kTask = "q4_1.gemv.selftest";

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

struct Shape {
    std::uint32_t n;
    std::uint32_t rows;
};

const Shape kNumericShapes[] = {
    {32, 1},     {32, 2},     {32, 14},   {32, 896},  {32, 2560},
    {64, 1},     {64, 2},     {64, 14},   {64, 896},  {64, 2560},
    {896, 1},    {896, 2},    {896, 14},  {896, 896},
    {2560, 1},   {2560, 2},   {2560, 14},
};

std::string caseName(std::uint32_t n, std::uint32_t rows) {
    return "q4_1_gemv_n" + std::to_string(n) + "_r" + std::to_string(rows);
}

// 逐字节比较两个长度相同的 float 数组；不同则给出第一个不同的下标与位模式。
bool compareBitwise(const float* a, const float* b, std::size_t count, std::string& failure) {
    for (std::size_t i = 0; i < count; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            std::uint32_t bitsA = 0;
            std::uint32_t bitsB = 0;
            std::memcpy(&bitsA, &a[i], sizeof(bitsA));
            std::memcpy(&bitsB, &b[i], sizeof(bitsB));
            std::ostringstream text;
            text << "bitwise mismatch at index " << i << ": gemv=0x" << std::hex << bitsA
                 << " gemm_t1=0x" << bitsB << std::dec << " (" << a[i] << " vs " << b[i] << ")";
            failure = text.str();
            return false;
        }
    }
    return true;
}

// 数值用例：装 W / x / y → 调 gemv_q4_1 → 对 Python 参照 → 哨兵尾 → 同 W/x
// 调 gemm_q4_1（T=1）→ 两个 y 逐字节相同。
bool runNumericCase(const std::string& directory, const std::string& name, std::string& failure) {
    q41gemvtest::Q41GemvExpectation e;
    std::string error;
    if (!q41gemvtest::loadQ41GemvExpectation(directory, name, e, error)) {
        failure = error;
        return false;
    }
    Fixture fixture;
    BufferId wId = 0;
    BufferId xId = 0;
    BufferId yId = 0;
    BufferId yGemmId = 0;
    float* xHost = nullptr;
    float* yHost = nullptr;
    float* yGemmHost = nullptr;
    if (!q41gemvtest::fillQ41GemvBuffers(fixture.pool, e, wId, xId, yId, error, xHost, yHost)) {
        failure = error;
        return false;
    }
    const std::size_t yCount =
        static_cast<std::size_t>(e.rows) + q41gemvtest::kQ41GemvSentinelFloats;
    if (!q41gemvtest::allocFloats(fixture.pool, yCount, yGemmId, yGemmHost, error)) {
        fixture.pool.release(yId, kTask);
        fixture.pool.release(xId, kTask);
        fixture.pool.release(wId, kTask);
        failure = error;
        return false;
    }
    for (std::size_t i = 0; i < yCount; ++i) {
        yGemmHost[i] = q41gemvtest::q41GemvYSentinel();
    }

    // 1) gemv_q4_1（产品入口）。
    const Status status =
        rt::gemv_q4_1(fixture.cache, fixture.queues, wId, xId, yId, e.n, e.rows, nullptr, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "gemv_q4_1 returned non-Ok: " + statusText(status);
        return false;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
        return false;
    }
    if (!q41gemvtest::compareQ41GemvNumeric(yHost, e.rows, e, error)) {
        failure = "vs python reference: " + error;
        return false;
    }
    if (!q41gemvtest::checkQ41GemvSentinels(xHost, e.n + q41gemvtest::kQ41GemvSentinelFloats, yHost,
                                             yCount, error)) {
        failure = error;
        return false;
    }

    // 2) 同一份 W/x 走 gemm_q4_1（T=1），与 gemv_q4_1 逐字节相同（验收核心）。
    const Status gemmStatus = rt::gemm_q4_1(fixture.cache, fixture.queues, wId, xId, yGemmId, e.n,
                                             e.rows, 1, nullptr, kTask);
    if (gemmStatus.code != Status::Code::Ok) {
        failure = "gemm_q4_1(T=1) returned non-Ok: " + statusText(gemmStatus);
        return false;
    }
    if (gemmStatus.task != std::string(kTask)) {
        failure = "gemm_q4_1(T=1) expected task=" + std::string(kTask) + ", got " +
                  gemmStatus.task;
        return false;
    }
    if (!compareBitwise(yHost, yGemmHost, e.rows, error)) {
        failure = error;
        return false;
    }
    if (!q41gemvtest::checkQ41GemvSentinels(xHost, e.n + q41gemvtest::kQ41GemvSentinelFloats,
                                             yGemmHost, yCount, error)) {
        failure = "gemm T=1 " + error;
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a completed batch";
        return false;
    }
    fixture.pool.release(yGemmId, kTask);
    fixture.pool.release(yId, kTask);
    fixture.pool.release(xId, kTask);
    fixture.pool.release(wId, kTask);
    return true;
}

// 确定性用例：同一夹具连跑两次，首次编译、第二次命中缓存，两次输出逐位相同。
bool runDeterminismCase(const std::string& directory, const std::string& name,
                         std::string& failure) {
    q41gemvtest::Q41GemvExpectation e;
    std::string error;
    if (!q41gemvtest::loadQ41GemvExpectation(directory, name, e, error)) {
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
    if (!q41gemvtest::fillQ41GemvBuffers(fixture.pool, e, wId, xId, firstId, error, xHost, first)) {
        failure = error;
        return false;
    }
    const std::size_t yCount =
        static_cast<std::size_t>(e.rows) + q41gemvtest::kQ41GemvSentinelFloats;
    if (!q41gemvtest::allocFloats(fixture.pool, yCount, secondId, second, error)) {
        fixture.pool.release(firstId, kTask);
        fixture.pool.release(xId, kTask);
        fixture.pool.release(wId, kTask);
        failure = error;
        return false;
    }
    for (std::size_t i = 0; i < yCount; ++i) {
        second[i] = q41gemvtest::q41GemvYSentinel();
    }
    const std::uint64_t compile0 = fixture.cache.compileCount();
    const std::uint64_t hit0 = fixture.cache.hitCount();
    const Status firstStatus =
        rt::gemv_q4_1(fixture.cache, fixture.queues, wId, xId, firstId, e.n, e.rows, nullptr, kTask);
    if (firstStatus.code != Status::Code::Ok) {
        failure = "first call returned non-Ok: " + statusText(firstStatus);
        return false;
    }
    if (fixture.cache.compileCount() != compile0 + 1 || fixture.cache.hitCount() != hit0) {
        failure = "first call did not compile exactly once";
        return false;
    }
    std::vector<unsigned char> snapshot(static_cast<std::size_t>(e.rows) * sizeof(float));
    std::memcpy(snapshot.data(), first, snapshot.size());
    const Status secondStatus = rt::gemv_q4_1(fixture.cache, fixture.queues, wId, xId, secondId,
                                               e.n, e.rows, nullptr, kTask);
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
    WeightTooBig,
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
    if (!q41gemvtest::allocFloats(fixture.pool, 32, wId, w, error)) {
        failure = error;
        return false;
    }
    if (!q41gemvtest::allocFloats(fixture.pool, 32, xId, x, error)) {
        failure = error;
        return false;
    }
    if (!q41gemvtest::allocFloats(fixture.pool, 2, yId, y, error)) {
        failure = error;
        return false;
    }
    const std::uint64_t compile0 = fixture.cache.compileCount();
    const std::uint64_t hit0 = fixture.cache.hitCount();
    std::uint64_t weightBytesRead = 0xDEADBEEFDEADBEEFull;

    std::uint32_t n = 32;
    std::uint32_t rows = 2;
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
        case IllegalKind::WeightTooBig:
            // n = 8192 → stride = 256·20 = 5120；rows 300000 → 1.536 GB > 2^30。
            n = 8192;
            rows = 300000;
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
    const Status status = rt::gemv_q4_1(fixture.cache, fixture.queues, callW, xId, callY, n, rows,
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
// 目录里的文件（都由生成脚本 --real-check 产出）：
//   meta.txt      —— n / rows / tensor 三行
//   weights.bin   —— rows 行 × (n/32)·20 字节的 Q4_1 原始字节
//   dequant.txt   —— rows×n 行，每行一个十六进制浮点（Python 解码参照）
//   x.bin         —— n 个 float32 的原始字节（little-endian）
//   y.txt         —— rows 行，每行一个十六进制浮点（Python matmul 参照）
//   tolerance.txt —— 两行：atol <hex> / rtol <hex>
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
        const std::string text = q41gemvtest::trim(line);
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
    // meta.txt：n / rows / tensor。
    std::uint32_t n = 0;
    std::uint32_t rows = 0;
    std::string tensor = "?";
    {
        std::ifstream stream(directory + "/meta.txt");
        if (!stream) {
            failure = "cannot open " + directory + "/meta.txt";
            return false;
        }
        std::string key;
        while (stream >> key) {
            if (key == "n") {
                unsigned long long value = 0;
                stream >> value;
                n = static_cast<std::uint32_t>(value);
            } else if (key == "rows") {
                unsigned long long value = 0;
                stream >> value;
                rows = static_cast<std::uint32_t>(value);
            } else if (key == "tensor") {
                stream >> tensor;
            }
        }
    }
    if (n == 0 || n % 32u != 0u || rows == 0) {
        failure = "meta.txt has bad n / rows";
        return false;
    }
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
    const std::uint64_t rowBytes = rt::q4_1_row_bytes(n);
    if (weights.size() != static_cast<std::size_t>(rowBytes) * rows) {
        failure = "weights.bin size != rows·row_bytes";
        return false;
    }
    if (dequantExpected.size() != static_cast<std::size_t>(rows) * n) {
        failure = "dequant.txt size != rows·n";
        return false;
    }
    if (yExpected.size() != rows) {
        failure = "y.txt size != rows";
        return false;
    }
    if (xBytes.size() != static_cast<std::size_t>(n) * sizeof(float)) {
        failure = "x.bin size mismatch";
        return false;
    }

    // 1) CPU 解码辅助与 Python 解码参照逐值对照。
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::vector<float> decoded(n, 0.0f);
        if (!rt::q4_1_dequantize_row(weights.data() + static_cast<std::size_t>(r) * rowBytes,
                                     rowBytes, n, decoded.data())) {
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

    // 2) gemv_q4_1 与 Python matmul 参照对照；同时与 gemm_q4_1（T=1）逐字节对照。
    Fixture fixture;
    BufferId wId = 0;
    BufferId xId = 0;
    BufferId yId = 0;
    BufferId yGemmId = 0;
    void* wCpu = nullptr;
    float* xHost = nullptr;
    float* yHost = nullptr;
    float* yGemmHost = nullptr;
    if (!q41gemvtest::allocBytes(fixture.pool, weights.size(), wId, wCpu, error)) {
        failure = error;
        return false;
    }
    std::memcpy(wCpu, weights.data(), weights.size());
    if (!q41gemvtest::allocFloats(fixture.pool, n + q41gemvtest::kQ41GemvSentinelFloats, xId, xHost,
                                   error)) {
        failure = error;
        return false;
    }
    std::memcpy(xHost, xBytes.data(), xBytes.size());
    for (std::size_t i = 0; i < q41gemvtest::kQ41GemvSentinelFloats; ++i) {
        xHost[n + i] = q41gemvtest::q41GemvXSentinel();
    }
    const std::size_t yCount =
        static_cast<std::size_t>(rows) + q41gemvtest::kQ41GemvSentinelFloats;
    if (!q41gemvtest::allocFloats(fixture.pool, yCount, yId, yHost, error)) {
        failure = error;
        return false;
    }
    for (std::size_t i = 0; i < yCount; ++i) {
        yHost[i] = q41gemvtest::q41GemvYSentinel();
    }
    if (!q41gemvtest::allocFloats(fixture.pool, yCount, yGemmId, yGemmHost, error)) {
        failure = error;
        return false;
    }
    for (std::size_t i = 0; i < yCount; ++i) {
        yGemmHost[i] = q41gemvtest::q41GemvYSentinel();
    }
    const Status status =
        rt::gemv_q4_1(fixture.cache, fixture.queues, wId, xId, yId, n, rows, nullptr, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "gemv_q4_1 returned non-Ok on real weights: " + statusText(status);
        return false;
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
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
    if (!q41gemvtest::checkQ41GemvSentinels(xHost, n + q41gemvtest::kQ41GemvSentinelFloats, yHost,
                                             yCount, error)) {
        failure = error;
        return false;
    }
    const Status gemmStatus = rt::gemm_q4_1(fixture.cache, fixture.queues, wId, xId, yGemmId, n,
                                             rows, 1, nullptr, kTask);
    if (gemmStatus.code != Status::Code::Ok) {
        failure = "gemm_q4_1(T=1) returned non-Ok on real weights: " + statusText(gemmStatus);
        return false;
    }
    if (!compareBitwise(yHost, yGemmHost, rows, error)) {
        failure = "real weights " + error;
        return false;
    }
    std::printf("real-weights check: tensor=%s rows=%u n=%u atol=%g rtol=%g device=%s\n",
                tensor.c_str(), rows, n, atol, rtol, fixture.device.deviceName().c_str());
    fixture.pool.release(yGemmId, kTask);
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
    std::printf("gemv_q4_1 numeric shapes: 32x{1,2,14,896,2560} 64x{1,2,14,896,2560} "
                "896x{1,2,14,896} 2560x{1,2,14}\n");

    // 数值用例（含与 gemm_q4_1 T=1 的逐字节对照）。
    for (const Shape& shape : kNumericShapes) {
        const std::string name = caseName(shape.n, shape.rows);
        std::string failure;
        ++cases;
        if (!runNumericCase(directory, name, failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), failure.c_str());
        }
    }

    // 确定性用例（复用一条数值用例的形状）。
    {
        const std::string name = caseName(64, 14);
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
        IllegalKind::Rows0,       IllegalKind::RowsTooBig,     IllegalKind::WeightTooBig,
        IllegalKind::AliasWx,     IllegalKind::AliasWy,        IllegalKind::AliasXy,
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
