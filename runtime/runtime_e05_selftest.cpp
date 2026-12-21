// runtime/runtime_e05_selftest.cpp —— E05 gemv 自测（设计 E-gemv.md v2.3 §7）。
//
// 用例清单（570 条，注册表见 buildCases）：
//   - 530 条数值用例：期望文件 tests/runtime/e05/expected/<name>.txt，按文件头
//     kernel 字段路由到 rt::gemv_f32 / rt::gemv_bf16 / rt::gemv_q8_0 /
//     rt::gemv_iq4_nl / rt::gemv_q4_k；其中 *_cache_repeat 五条走
//     族九专用路径（同一夹具两次调用：全新缓存首次必编译、第二次必须命中、
//     两次输出逐位一致且都过数值判定）。
//   - 40 条非法用例（族八）：每格式 8 条 = n=0 / n>8192 / rows=0 / rows>1048576 /
//     rows·stride>2^30（64 位算）+ W==x / W==y / x==y。判定：InvalidArgument、
//     stage=queue、object=0、task 正确、缓存计数与在途计数不变（证明没碰 GPU）、
//     拒收路径不写 weightBytesRead（哨兵值不变）。不分配大缓冲（W / x / y 用
//     小占位缓冲）。Status::message 只作诊断，不断言其文本（runtime.hpp N25）。
// 判定口径：|double(actual) − expected| ≤ atol + rtol·|expected|（double 域），
// 两边都 NaN 算相等、±0 不区分、Inf 不测；期望、容差、输入全部来自期望文件
// （生成脚本现算冻结），自测不生成输入、不重算参照与容差。
// weightBytesRead 断言：期望文件头带 weight_bytes_read 的用例（族一 / 族二）
// 对照文件值；不带的（族三 / 四 / 五 / 六 / 九）对照现算 rows·n·元素大小。
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误（缺期望目录 / 未知用例名）、
// 4=有失败、5=无用例。
// GPU 用例必须跑在真实 Metal 后端上（打印 deviceName 与 deviceKey），不做 CPU 回退。
#include "e05_test_support.hpp"
#include "gemv.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::Access;
using rt::BufferDesc;
using rt::BufferId;
using rt::BufferPool;
using rt::Bytes;
using rt::Device;
using rt::Status;

constexpr const char* kTask = "e05.selftest";

// 一个用例一份全新运行时：自己的 Device / BufferPool / QueueSet /
// PipelineCache。声明顺序不得调整，析构按逆序进行（cache → queues → pool →
// device）。
struct Fixture {
    Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    rt::QueueId queue = 0;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queue = queues.createQueue(kTask);
    }
};

std::string statusText(const Status& status) {
    return "code=" + std::to_string(static_cast<int>(status.code)) + " stage='" + status.stage +
           "' object=" + std::to_string(status.object);
}

bool allocFloats(rt::BufferPool& pool, std::size_t count, BufferId& id, float*& pointer,
                 std::string& failure) {
    BufferDesc desc;
    desc.bytes = static_cast<Bytes>(count * sizeof(float));
    desc.access = Access::ReadWrite;
    void* cpu = nullptr;
    Bytes bytes = 0;
    const Status status = pool.allocate(desc, id, cpu, bytes, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "allocate failed: " + statusText(status);
        return false;
    }
    pointer = static_cast<float*>(cpu);
    return true;
}

// 权重缓冲按字节数分配（族二族 B 的权重段含矩阵后的 256 个毒字节）。
bool allocBytes(rt::BufferPool& pool, std::size_t byteCount, BufferId& id, void*& cpu,
                std::string& failure) {
    BufferDesc desc;
    desc.bytes = static_cast<Bytes>(byteCount);
    desc.access = Access::ReadWrite;
    Bytes bytes = 0;
    const Status status = pool.allocate(desc, id, cpu, bytes, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "allocate failed: " + statusText(status);
        return false;
    }
    return true;
}

// 被测格式（设计 §7.3 的 kernel 头字段）。
enum class GemvFormat { F32, Bf16, Q8_0, Iq4Nl, Q4K };

// 从期望文件头的 kernel 字段认格式；未知格式返回 false。
bool formatFromKernel(const std::string& kernel, GemvFormat& out) {
    if (kernel == "gemv_f32") {
        out = GemvFormat::F32;
        return true;
    }
    if (kernel == "gemv_bf16") {
        out = GemvFormat::Bf16;
        return true;
    }
    if (kernel == "gemv_q8_0") {
        out = GemvFormat::Q8_0;
        return true;
    }
    if (kernel == "gemv_iq4_nl") {
        out = GemvFormat::Iq4Nl;
        return true;
    }
    if (kernel == "gemv_q4_k") {
        out = GemvFormat::Q4K;
        return true;
    }
    return false;
}

// 每个量化块覆盖的元素数（块元素数）：F32 / BF16 = 1（没有块）；Q8_0 / IQ4_NL = 32；
// Q4_K = 256（.03 直接复用这一行）。按 kernel 名查表，不把 32 写死。
std::uint32_t blockElemsForKernel(const std::string& kernel) {
    if (kernel == "gemv_q8_0" || kernel == "gemv_iq4_nl") return 32u;
    if (kernel == "gemv_q4_k") return 256u;
    return 1u;
}

// 调产品入口（四个格式走同一条调用路径）。
Status callGemv(GemvFormat format, rt::PipelineCache& cache, rt::QueueSet& queues, BufferId w,
                BufferId x, BufferId y, std::uint32_t n, std::uint32_t rows,
                std::uint64_t* weightBytesRead, std::string_view task) {
    switch (format) {
        case GemvFormat::F32:
            return rt::gemv_f32(cache, queues, w, x, y, n, rows, weightBytesRead, task);
        case GemvFormat::Bf16:
            return rt::gemv_bf16(cache, queues, w, x, y, n, rows, weightBytesRead, task);
        case GemvFormat::Q8_0:
            return rt::gemv_q8_0(cache, queues, w, x, y, n, rows, weightBytesRead, task);
        case GemvFormat::Iq4Nl:
            return rt::gemv_iq4_nl(cache, queues, w, x, y, n, rows, weightBytesRead, task);
        case GemvFormat::Q4K:
            return rt::gemv_q4_k(cache, queues, w, x, y, n, rows, weightBytesRead, task);
    }
    Status unknown;
    unknown.code = Status::Code::InvalidArgument;
    unknown.stage = "queue";
    unknown.task = std::string(task);
    unknown.message = "unknown gemv format";
    return unknown;
}

// weightBytesRead 的期望值：期望文件头给了 weight_bytes_read 就用文件值，
// 没给就按设计 §6.1 现算 rows·stride（量化格式是 ceil(n/块元素数)·块字节，不是
// rows·n·元素大小）——这是字节计数断言，不是数值参照。
std::uint64_t expectedRead(std::uint64_t readFromFile, const std::string& kernel,
                           std::uint32_t n, std::uint32_t rows) {
    return e05test::gemvExpectedRead(readFromFile, kernel, n, rows);
}

// 数值用例：装 W / x → 调产品入口 → 断言 weightBytesRead → 与期望文件逐元素对照。
bool runNumericCase(const std::string& directory, const std::string& name, std::string& failure) {
    e05test::Expectation expected;
    std::string error;
    if (!e05test::loadExpectation(directory, name, expected, error)) {
        failure = error;
        return false;
    }
    GemvFormat format = GemvFormat::F32;
    if (!formatFromKernel(expected.kernel, format)) {
        failure = "unknown kernel in expectation file: " + expected.kernel;
        return false;
    }

    Fixture fixture;
    BufferId wId = 0;
    void* wCpu = nullptr;
    if (!allocBytes(fixture.pool, expected.weights.size(), wId, wCpu, failure)) return false;
    e05test::copyWeights(wCpu, expected.weights);

    BufferId xId = 0;
    float* x = nullptr;
    // 族 A（尾块毒，设计 v2.2 §7.2）：x 缓冲按块元素数补齐到整数倍，下标 ≥ n 的
    // 位置填 1.0e18f。内核若越过 i<n 读了末块的毒元素，就会把这一个大数乘进 y，
    // 与「期望只按矩阵算」差一个量级 → 族 A 由此有判别力。
    // 其它用例（族九、非法用例等）的 x 仍恰好 n 个。
    const std::string kFamilyASuffix = "_tail_poison";
    const bool familyA = name.size() > kFamilyASuffix.size() &&
                         name.compare(name.size() - kFamilyASuffix.size(), kFamilyASuffix.size(),
                                      kFamilyASuffix) == 0;
    const std::uint32_t blockElems = blockElemsForKernel(expected.kernel);
    const std::uint32_t xCount =
        familyA ? ((expected.n + blockElems - 1u) / blockElems) * blockElems : expected.n;
    if (!allocFloats(fixture.pool, xCount, xId, x, failure)) return false;
    e05test::copyInput(x, expected.x);
    if (familyA) {
        for (std::uint32_t i = expected.n; i < xCount; ++i) x[i] = 1.0e18f;
    }

    BufferId yId = 0;
    float* y = nullptr;
    if (!allocFloats(fixture.pool, expected.rows, yId, y, failure)) return false;
    // 先填哨兵值：核若没写满输出缓冲，比对会立刻发现。
    for (std::uint32_t r = 0; r < expected.rows; ++r) y[r] = -12345.0f;

    std::uint64_t weightBytesRead = 0xDEADBEEFDEADBEEFull;
    const Status status = callGemv(format, fixture.cache, fixture.queues, wId, xId, yId, expected.n,
                                   expected.rows, &weightBytesRead, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "gemv entry returned non-Ok: " + statusText(status);
        return false;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
        return false;
    }
    if (weightBytesRead !=
        expectedRead(expected.weight_bytes_read, expected.kernel, expected.n, expected.rows)) {
        failure = "weightBytesRead=" + std::to_string(weightBytesRead) + ", expected " +
                  std::to_string(expectedRead(expected.weight_bytes_read, expected.kernel, expected.n,
                                              expected.rows));
        return false;
    }
    if (!e05test::compareBuffers(y, expected.expected, expected.atol, expected.rtol, error)) {
        failure = error;
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a completed batch";
        return false;
    }

    fixture.pool.release(yId, kTask);
    fixture.pool.release(wId, kTask);
    fixture.pool.release(xId, kTask);
    return true;
}

// 族九：同一夹具连续两次调用同参。全新缓存下第一次必编译（compile +1、hit +0），
// 第二次必须命中（compile 不变、hit +1）；两次输出逐位一致，且都过数值判定。
bool caseCacheRepeat(const std::string& directory, const std::string& name, std::string& failure) {
    e05test::Expectation expected;
    std::string error;
    if (!e05test::loadExpectation(directory, name, expected, error)) {
        failure = error;
        return false;
    }
    GemvFormat format = GemvFormat::F32;
    if (!formatFromKernel(expected.kernel, format)) {
        failure = "unknown kernel in expectation file: " + expected.kernel;
        return false;
    }

    Fixture fixture;
    BufferId wId = 0;
    void* wCpu = nullptr;
    if (!allocBytes(fixture.pool, expected.weights.size(), wId, wCpu, failure)) return false;
    e05test::copyWeights(wCpu, expected.weights);
    BufferId xId = 0;
    float* x = nullptr;
    if (!allocFloats(fixture.pool, expected.n, xId, x, failure)) return false;
    e05test::copyInput(x, expected.x);
    BufferId firstId = 0;
    float* first = nullptr;
    BufferId secondId = 0;
    float* second = nullptr;
    if (!allocFloats(fixture.pool, expected.rows, firstId, first, failure)) return false;
    if (!allocFloats(fixture.pool, expected.rows, secondId, second, failure)) return false;
    for (std::uint32_t r = 0; r < expected.rows; ++r) {
        first[r] = -12345.0f;
        second[r] = -12345.0f;
    }

    const std::uint64_t compile0 = fixture.cache.compileCount();
    const std::uint64_t hit0 = fixture.cache.hitCount();
    std::uint64_t read1 = 0xDEADBEEFDEADBEEFull;
    std::uint64_t read2 = 0xDEADBEEFDEADBEEFull;

    const Status firstStatus = callGemv(format, fixture.cache, fixture.queues, wId, xId, firstId,
                                        expected.n, expected.rows, &read1, kTask);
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

    std::vector<unsigned char> snapshot(static_cast<std::size_t>(expected.rows) * sizeof(float));
    std::memcpy(snapshot.data(), first, snapshot.size());

    const Status secondStatus = callGemv(format, fixture.cache, fixture.queues, wId, xId, secondId,
                                         expected.n, expected.rows, &read2, kTask);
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
    const std::uint64_t wantRead = expectedRead(expected.weight_bytes_read, expected.kernel, expected.n,
                                              expected.rows);
    if (read1 != wantRead || read2 != wantRead) {
        failure = "weightBytesRead=" + std::to_string(read1) + "/" + std::to_string(read2) +
                  ", expected " + std::to_string(wantRead);
        return false;
    }
    if (!e05test::compareBuffers(second, expected.expected, expected.atol, expected.rtol, error)) {
        failure = error;
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a completed batch";
        return false;
    }

    fixture.pool.release(secondId, kTask);
    fixture.pool.release(firstId, kTask);
    fixture.pool.release(wId, kTask);
    fixture.pool.release(xId, kTask);
    return true;
}

// 非法用例的共同判定（设计 §5.2 / §7.2 族八）：拒收在碰 GPU 之前。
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

// 族八的八种拒收形态（每格式一组）。
enum class IllegalKind { N0, NTooBig, Rows0, RowsTooBig, WeightTooBig, AliasWx, AliasWy, AliasXy };

bool runIllegalCase(GemvFormat format, IllegalKind kind, std::string& failure) {
    Fixture fixture;
    // 小占位缓冲：拒收发生在碰 GPU 之前，参数越界不要求缓冲真实够大。
    BufferId wId = 0;
    float* w = nullptr;
    BufferId xId = 0;
    float* x = nullptr;
    BufferId yId = 0;
    float* y = nullptr;
    if (!allocFloats(fixture.pool, 32, wId, w, failure)) return false;
    if (!allocFloats(fixture.pool, 32, xId, x, failure)) return false;
    if (!allocFloats(fixture.pool, 2, yId, y, failure)) return false;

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
        case IllegalKind::NTooBig:
            n = 8193;  // kGemvMaxN + 1。
            break;
        case IllegalKind::Rows0:
            rows = 0;
            break;
        case IllegalKind::RowsTooBig:
            rows = 1048577;  // kGemvMaxRows + 1。
            break;
        case IllegalKind::WeightTooBig:
            // n = 8192、rows 使 rows·stride 超过 2^30（64 位算；设计 §5.2）。
            // F32 stride = 32768 → rows 65536；BF16 stride = 16384 → rows 131072；
            // Q8_0 stride = 8704 → rows 123362（123362·8704 = 1073742848 > 2^30）；
            // IQ4_NL stride = 4608 → rows 233017（233017·4608 = 1073742336 > 2^30）；
            // Q4_K stride = 4608（ceil(8192/256)·144 = 32·144，与 IQ4_NL 同）→ rows 233017。
            n = 8192;
            switch (format) {
                case GemvFormat::F32:
                    rows = 65536u;
                    break;
                case GemvFormat::Bf16:
                    rows = 131072u;
                    break;
                case GemvFormat::Q8_0:
                    rows = 123362u;
                    break;
                case GemvFormat::Iq4Nl:
                    rows = 233017u;
                    break;
                case GemvFormat::Q4K:
                    rows = 233017u;
                    break;
            }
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

    const Status status = callGemv(format, fixture.cache, fixture.queues, callW, xId, callY, n, rows,
                                   &weightBytesRead, kTask);
    if (!checkRejected(fixture, compile0, hit0, status, failure)) return false;
    if (weightBytesRead != 0xDEADBEEFDEADBEEFull) {
        failure = "rejected call wrote weightBytesRead";
        return false;
    }

    fixture.pool.release(yId, kTask);
    fixture.pool.release(wId, kTask);
    fixture.pool.release(xId, kTask);
    return true;
}

struct Case {
    std::string name;
    std::function<bool(std::string&)> run;
};

std::vector<Case> buildCases(const std::string& directory) {
    std::vector<Case> cases;
    // 数值用例：118 条，名字与期望文件同名，按设计 §7.2 的族表循环生成。
    for (const char* fmt : {"f32", "bf16"}) {
        const std::string f(fmt);
        // 族一 读取量：n ∈ {31,32,33,63,64} × rows ∈ {1,2}，加 rows=257 的 n ∈ {31,32}。
        static const std::uint32_t kReadN[] = {31, 32, 33, 63, 64};
        for (std::uint32_t n : kReadN) {
            for (std::uint32_t rows : {1u, 2u}) {
                const std::string name = f + "_read_n" + std::to_string(n) + "_r" +
                                         std::to_string(rows);
                cases.push_back(Case{name, [directory, name](std::string& failure) {
                                     return runNumericCase(directory, name, failure);
                                 }});
            }
        }
        for (std::uint32_t n : {31u, 32u}) {
            const std::string name = f + "_read_n" + std::to_string(n) + "_r257";
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                                 return runNumericCase(directory, name, failure);
                             }});
        }
        // 族二（F32 / BF16 无尾块，族 A 跳过）：族 B 矩阵后毒 + 族 C 恰好长度。
        for (const char* suffix : {"_poison_after", "_exact_len"}) {
            const std::string name = f + suffix;
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                                 return runNumericCase(directory, name, failure);
                             }});
        }
        // 族三 冲激扫描：n=32 rows=2 扫 p=0..31；n=64 rows=2 八个位置；n=33 rows=2 的 p=32。
        for (std::uint32_t p = 0; p <= 31; ++p) {
            const std::string name = f + "_impulse_p" + std::to_string(p);
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                                 return runNumericCase(directory, name, failure);
                             }});
        }
        static const std::uint32_t kImpulse2P[] = {0, 15, 31, 32, 33, 47, 48, 63};
        for (std::uint32_t p : kImpulse2P) {
            const std::string name = f + "_impulse2_p" + std::to_string(p);
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                                 return runNumericCase(directory, name, failure);
                             }});
        }
        {
            const std::string name = f + "_impulse_tail_p32";
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                                 return runNumericCase(directory, name, failure);
                             }});
        }
        // 族四 稀疏多点 / 族五 稠密小 n / 族六 稠密真实 n / 族九 缓存与重复。
        for (const char* suffix : {"_sparse_multi", "_dense_small", "_dense_real",
                                   "_cache_repeat"}) {
            const std::string name = f + suffix;
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                                 if (name.size() >= 13 &&
                                     name.compare(name.size() - 13, 13, "_cache_repeat") == 0) {
                                     return caseCacheRepeat(directory, name, failure);
                                 }
                                 return runNumericCase(directory, name, failure);
                             }});
        }
    }
    // 数值用例（量化格式）：Q8_0 + IQ4_NL 共 124 条（族一 12×2、族二 3×2、
    // 族三 41×2、族四 1×2、族五 1×2、族六 1×2、族七 4（只 Q8_0 的 d）、
    // 族九 1×2）。名字与期望文件同名，形状照设计 §7.2。
    for (const char* fmt : {"q8_0", "iq4_nl"}) {
        const std::string f(fmt);
        const bool isQ8_0 = (f == "q8_0");
        auto addNumeric = [&cases, &directory](const std::string& name) {
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                         return runNumericCase(directory, name, failure);
                     }});
        };
        // 族一 读取量：n ∈ {31,32,33,63,64} × rows ∈ {1,2}，加 rows=257 的 n ∈ {31,32}。
        static const std::uint32_t kReadN[] = {31, 32, 33, 63, 64};
        for (std::uint32_t n : kReadN) {
            for (std::uint32_t rows : {1u, 2u}) {
                addNumeric(f + "_read_n" + std::to_string(n) + "_r" + std::to_string(rows));
            }
        }
        for (std::uint32_t n : {31u, 32u}) {
            addNumeric(f + "_read_n" + std::to_string(n) + "_r257");
        }
        // 族二 越界：族 A 尾块毒 + 族 B 矩阵后毒 + 族 C 恰好长度。
        for (const char* suffix : {"_tail_poison", "_poison_after", "_exact_len"}) {
            addNumeric(f + suffix);
        }
        // 族三 冲激扫描：n=32 rows=2 扫 p=0..31；n=64 rows=2 八个位置；n=33 rows=2 的 p=32。
        for (std::uint32_t p = 0; p <= 31; ++p) {
            addNumeric(f + "_impulse_p" + std::to_string(p));
        }
        static const std::uint32_t kImpulse2P[] = {0, 15, 31, 32, 33, 47, 48, 63};
        for (std::uint32_t p : kImpulse2P) {
            addNumeric(f + "_impulse2_p" + std::to_string(p));
        }
        addNumeric(f + "_impulse_tail_p32");
        // 族四 稀疏多点 / 族五 稠密小 n / 族六 稠密真实 n。
        for (const char* suffix : {"_sparse_multi", "_dense_small", "_dense_real"}) {
            addNumeric(f + suffix);
        }
        // 族七 fp16 标度（设计 §4.2 R13；只 Q8_0 的 d）：0 / 次正规 / 负值 / 最大有限。
        if (isQ8_0) {
            for (const char* suffix : {"_scale_zero", "_scale_subnormal", "_scale_negative",
                                       "_scale_max"}) {
                addNumeric(f + suffix);
            }
        }
        // 族九 缓存命中与重复提交。
        {
            const std::string name = f + "_cache_repeat";
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                         return caseCacheRepeat(directory, name, failure);
                     }});
        }
    }
    // 数值用例（量化格式）：Q4_K 共 288 条（族一 12、族二 3、族三 265、族四 1、
    // 族五 1、族六 1、族九 1、族七 4）。主体形状 n=256 rows=2（256 元素 / 144
    // 字节块）；族七是 d 与 dmin 的交叉配对（设计 v2.3 §7.2），名字与 Q8_0 的
    // _scale_* 模式不同。
    {
        auto addNumeric = [&cases, &directory](const std::string& name) {
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                         return runNumericCase(directory, name, failure);
                     }});
        };
        // 族一 读取量：n ∈ {255,256,257,511,512} × rows ∈ {1,2}，加 rows=257 的 n ∈ {255,256}。
        static const std::uint32_t kReadNQ4K[] = {255, 256, 257, 511, 512};
        for (std::uint32_t n : kReadNQ4K) {
            for (std::uint32_t rows : {1u, 2u}) {
                addNumeric("q4_k_read_n" + std::to_string(n) + "_r" + std::to_string(rows));
            }
        }
        for (std::uint32_t n : {255u, 256u}) {
            addNumeric("q4_k_read_n" + std::to_string(n) + "_r257");
        }
        // 族二 越界：族 A 尾块毒（n=255）+ 族 B 矩阵后毒 + 族 C 恰好长度。
        for (const char* suffix : {"_tail_poison", "_poison_after", "_exact_len"}) {
            addNumeric(std::string("q4_k") + suffix);
        }
        // 族三 冲激扫描：n=256 rows=2 扫 p=0..255；n=512 rows=2 八个位置；
        // n=257 rows=2 的 p=256（第二块首元素）。
        for (std::uint32_t p = 0; p <= 255; ++p) {
            addNumeric("q4_k_impulse_p" + std::to_string(p));
        }
        static const std::uint32_t kImpulse2PQ4K[] = {0, 15, 31, 32, 33, 47, 48, 63};
        for (std::uint32_t p : kImpulse2PQ4K) {
            addNumeric("q4_k_impulse2_p" + std::to_string(p));
        }
        addNumeric("q4_k_impulse_tail_p256");
        // 族四 稀疏多点 / 族五 稠密小 n / 族六 稠密真实 n。
        for (const char* suffix : {"_sparse_multi", "_dense_small", "_dense_real"}) {
            addNumeric(std::string("q4_k") + suffix);
        }
        // 族七 fp16 标度（设计 §4.2 R13）：d 与 dmin 交叉配对，四象限各一条。
        for (const char* suffix : {"_scale_d_zero_dmin_subnormal",
                                   "_scale_d_subnormal_dmin_negative",
                                   "_scale_d_negative_dmin_max", "_scale_d_max_dmin_zero"}) {
            addNumeric(std::string("q4_k") + suffix);
        }
        // 族九 缓存命中与重复提交。
        {
            const std::string name = "q4_k_cache_repeat";
            cases.push_back(Case{name, [directory, name](std::string& failure) {
                         return caseCacheRepeat(directory, name, failure);
                     }});
        }
    }
    // 非法用例：40 条（族八，每格式 8 条 = 5 参数 + 3 别名）。
    const std::pair<const char*, IllegalKind> kRejects[] = {
        {"_n0", IllegalKind::N0},
        {"_ntoo_big", IllegalKind::NTooBig},
        {"_rows0", IllegalKind::Rows0},
        {"_rows_too_big", IllegalKind::RowsTooBig},
        {"_weight_too_big", IllegalKind::WeightTooBig},
        {"_alias_wx", IllegalKind::AliasWx},
        {"_alias_wy", IllegalKind::AliasWy},
        {"_alias_xy", IllegalKind::AliasXy},
    };
    const std::pair<const char*, GemvFormat> kFormats[] = {
        {"f32", GemvFormat::F32},
        {"bf16", GemvFormat::Bf16},
        {"q8_0", GemvFormat::Q8_0},
        {"iq4_nl", GemvFormat::Iq4Nl},
        {"q4_k", GemvFormat::Q4K},
    };
    for (const auto& entry : kFormats) {
        const std::string f = entry.first;
        const GemvFormat format = entry.second;
        for (const auto& reject : kRejects) {
            const std::string name = f + reject.first;
            const IllegalKind kind = reject.second;
            cases.push_back(Case{name, [format, kind](std::string& failure) {
                                 return runIllegalCase(format, kind, failure);
                             }});
        }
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
        std::printf("usage: runtime_e05_selftest <expectation-dir> [case-name ...]\n");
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
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
