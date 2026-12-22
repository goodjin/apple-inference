// runtime/runtime_e07_selftest.cpp —— E07 压力自测（卡 E07.01：重复提交压力）。
//
// 权威设计：docs/engine/design/E-stress.md（v2.1）§1.1–§1.3（负载、几何、循环
// 结构）、§2.1（压力一的造法与判据）、§3.1–§3.3（计数字段、采样点、编译缓存
// 计数）、§6.1–§6.2（文件与用例表）、§8（三张顺序卡共用本文件）、§9（定案）。
//
// 用例清单（14 条，按名字显式登记，不扫目录）：
//   1) stress_repeat_100_loops                     100 轮 × 4 批 gemv_f32
//   2)–12) stress_repeat_distinct_payloads_<load>  11 条（E04 六入口 + E05 五入口）
//   13) stress_repeat_pipeline_cache               编译缓存计数
//   14) stress_repeat_release_all                  轮内全 release 与复用节奏
//
// 轮循环（设计 §1.3）：每轮固定 4 批；第 r 轮第 b 批的变体下标
// vv =（r × 8 + b）mod 16（设计 §9 定案 3）；每批用变体 vv 的输入与参照。
// 采样点在「release 之后」（设计 §1.3：块在完成回调与 release 都到位后才入桶，
// 采样必须看到块回桶）。
//
// 判据只用计数与状态（设计 §3）：BufferStats 十个字段、批次状态、提交号序列、
// 编译缓存计数；不做计时、不做 GPU 性能测量。逐采样点断言守恒式
//     allocCount − reuseHits == liveCount + idleCount + freeCount
//     inFlightCount ≤ liveCount
//
// 与设计稿的一处实现差异（写在这里，便于评审照读）：产品入口
// （rt::gemv_* / rt::rmsnorm 等）内部自带「submit → wait → forget」，不暴露批号
// 与提交号；因此本卡用 E02 已暴露的完成观察器钩子（只读直调，
// rt::test_support_access::setQueueCompletionObserver）取每批的批号（= 提交号，
// E02 §1.2：批次号就是提交号），据此断言「提交号序列严格递增」与「每批恰好一次
// 完成回调」。轮内的「提交 + 等真实完成」由入口内部完成；轮末仍是「四批全部完成
// → 统一 release → 采样」。
//
// 参照独立性：输入、期望值、容差全部来自期望文件
// tests/runtime/e07/expected/<load>_v<00..15>，由
// tests/runtime/e07/gen_e07_expectations.py 复用 E04 / E05 的现成参照与冻结容差
// 现算。自测不生成输入、不重算参照、不重算容差。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误（缺期望目录 / 未知用例名）、
// 4=有失败、5=无用例。
#include "gemv.hpp"
#include "kernels.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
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

constexpr const char* kTask = "e07.selftest";

// 设计 §1.3：100 轮、每轮固定 4 批、16 个变体。
constexpr int kRounds = 100;
constexpr int kBatchesPerRound = 4;
constexpr int kVariants = 16;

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

// ---------------------------------------------------------------- 期望文件读取

namespace e07test {

// 一个期望文件的内容（tests/runtime/e07/expected/<load>_v<00..15>）。
struct Expectation {
    std::string name;
    std::string load;
    std::string kernel;
    std::uint32_t n = 0;
    std::uint32_t rows = 0;
    double eps = 0.0;
    double atol = 0.0;
    double rtol = 0.0;
    std::uint32_t n_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t n_dims_rot = 0;
    std::array<std::uint32_t, 4> sections{};
    std::array<std::uint32_t, 4> pos{};
    double freq_base = 0.0;
    std::vector<std::string> input_names;
    std::vector<std::vector<double>> inputs;
    std::vector<unsigned char> weights;
    std::vector<double> expected;
};

// 解析一个浮点记号：十六进制浮点（Python 的 float.hex()）、nan、inf。
inline bool parseFloatToken(const std::string& token, double& out, std::string& error) {
    if (token.empty()) {
        error = "empty float token";
        return false;
    }
    if (token == "nan") {
        out = std::nan("");
        return true;
    }
    if (token == "inf" || token == "+inf") {
        out = HUGE_VAL;
        return true;
    }
    if (token == "-inf") {
        out = -HUGE_VAL;
        return true;
    }
    const char* begin = token.c_str();
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin || *end != '\0') {
        error = "cannot parse float token: " + token;
        return false;
    }
    out = value;
    return true;
}

inline std::string trim(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r");
    if (first == std::string::npos) return std::string();
    const std::size_t last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

inline bool parseUnsignedList(const std::string& value, std::array<std::uint32_t, 4>& out,
                              std::string& error) {
    const char* cursor = value.c_str();
    std::size_t count = 0;
    while (count < out.size()) {
        char* end = nullptr;
        const unsigned long item = std::strtoul(cursor, &end, 10);
        if (end == cursor) {
            error = "bad unsigned list: " + value;
            return false;
        }
        out[count++] = static_cast<std::uint32_t>(item);
        cursor = end;
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
    }
    return true;
}

// 读一个期望文件（文件名没有扩展名，照设计 §6.1 的 <load>_v<00..15>）。
inline bool loadExpectation(const std::string& dir, const std::string& name, Expectation& out,
                            std::string& error) {
    const std::string path = dir + "/" + name;
    std::ifstream file(path);
    if (!file) {
        error = "cannot open expectation file: " + path;
        return false;
    }
    out = Expectation();
    out.name = name;

    enum class Section { None, Input, Weights, Expected };
    Section section = Section::None;

    std::string line;
    int lineNumber = 0;
    while (std::getline(file, line)) {
        ++lineNumber;
        const std::string text = trim(line);
        if (text.empty()) continue;

        if (text == "expected") {
            section = Section::Expected;
            continue;
        }
        if (text == "weights") {
            section = Section::Weights;
            continue;
        }
        if (text.rfind("input ", 0) == 0) {
            out.input_names.push_back(trim(text.substr(6)));
            out.inputs.emplace_back();
            section = Section::Input;
            continue;
        }

        if (section == Section::None) {
            const std::size_t space = text.find(' ');
            if (space == std::string::npos) {
                error = path + ":" + std::to_string(lineNumber) + ": data line before any section";
                return false;
            }
            const std::string key = trim(text.substr(0, space));
            const std::string value = trim(text.substr(space + 1));
            if (key == "name") {
                out.name = value;
            } else if (key == "load") {
                out.load = value;
            } else if (key == "kernel") {
                out.kernel = value;
            } else if (key == "n") {
                out.n = static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
            } else if (key == "rows") {
                out.rows = static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
            } else if (key == "n_heads") {
                out.n_heads = static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
            } else if (key == "head_dim") {
                out.head_dim = static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
            } else if (key == "n_dims_rot") {
                out.n_dims_rot = static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
            } else if (key == "sections") {
                if (!parseUnsignedList(value, out.sections, error)) {
                    error = path + ":" + std::to_string(lineNumber) + ": " + error;
                    return false;
                }
            } else if (key == "pos") {
                if (!parseUnsignedList(value, out.pos, error)) {
                    error = path + ":" + std::to_string(lineNumber) + ": " + error;
                    return false;
                }
            } else if (key == "eps" || key == "atol" || key == "rtol" || key == "freq_base") {
                double parsed = 0.0;
                std::string reason;
                if (!parseFloatToken(value, parsed, reason)) {
                    error = path + ":" + std::to_string(lineNumber) + ": " + reason;
                    return false;
                }
                if (key == "eps") {
                    out.eps = parsed;
                } else if (key == "atol") {
                    out.atol = parsed;
                } else if (key == "rtol") {
                    out.rtol = parsed;
                } else {
                    out.freq_base = parsed;
                }
            } else {
                error = path + ":" + std::to_string(lineNumber) + ": unknown header key '" + key +
                        "'";
                return false;
            }
            continue;
        }

        if (section == Section::Input) {
            if (out.inputs.empty()) {
                error = path + ":" + std::to_string(lineNumber) + ": input data without a name";
                return false;
            }
            double parsed = 0.0;
            std::string reason;
            if (!parseFloatToken(text, parsed, reason)) {
                error = path + ":" + std::to_string(lineNumber) + ": " + reason;
                return false;
            }
            out.inputs.back().push_back(parsed);
            continue;
        }

        if (section == Section::Weights) {
            if (text.size() % 2 != 0) {
                error = path + ":" + std::to_string(lineNumber) + ": weights line has odd length";
                return false;
            }
            for (std::size_t i = 0; i < text.size(); i += 2) {
                const std::string byteText = text.substr(i, 2);
                char* end = nullptr;
                const unsigned long byte = std::strtoul(byteText.c_str(), &end, 16);
                if (end != byteText.c_str() + 2) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad weights hex '" +
                            byteText + "'";
                    return false;
                }
                out.weights.push_back(static_cast<unsigned char>(byte));
            }
            continue;
        }

        // Section::Expected
        double parsed = 0.0;
        std::string reason;
        if (!parseFloatToken(text, parsed, reason)) {
            error = path + ":" + std::to_string(lineNumber) + ": " + reason;
            return false;
        }
        out.expected.push_back(parsed);
    }

    if (out.kernel.empty()) {
        error = path + ": missing kernel header";
        return false;
    }
    if (out.n == 0) {
        error = path + ": missing n";
        return false;
    }
    if (out.expected.empty()) {
        error = path + ": missing expected section";
        return false;
    }
    for (std::size_t i = 0; i < out.inputs.size(); ++i) {
        if (out.inputs[i].size() != out.n) {
            error = path + ": input section '" + out.input_names[i] + "' has " +
                    std::to_string(out.inputs[i].size()) + " values, n is " + std::to_string(out.n);
            return false;
        }
    }
    return true;
}

// 把一段输入装进 float32 缓冲（期望文件里的值已是 float32 精确可表示的）。
inline void copyInput(void* destination, const std::vector<double>& values) {
    float* out = static_cast<float*>(destination);
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[i] = static_cast<float>(values[i]);
    }
}

// 权重字节按原样 memcpy（小端字节流，内核按格式自行解码）。
inline void copyWeights(void* destination, const std::vector<unsigned char>& weights) {
    if (!weights.empty()) {
        std::memcpy(destination, weights.data(), weights.size());
    }
}

// double 域逐元素比对（设计 §3：阈值一律是精确相等或有界整数比较）。
inline bool compareBuffers(const float* actual, const std::vector<double>& expected, double atol,
                           double rtol, std::string& error) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double want = expected[i];
        const double got = static_cast<double>(actual[i]);
        if (std::isnan(want) && std::isnan(got)) continue;
        if (std::isnan(want) || std::isnan(got)) {
            error = "index " + std::to_string(i) + ": NaN mismatch (actual=" + std::to_string(got) +
                    ", expected=" + std::to_string(want) + ")";
            return false;
        }
        const double limit = atol + rtol * std::fabs(want);
        const double diff = std::fabs(got - want);
        if (!(diff <= limit)) {
            std::ostringstream message;
            message << "index " << i << ": actual=" << got << " expected=" << want
                    << " diff=" << diff << " limit=" << limit;
            error = message.str();
            return false;
        }
    }
    return true;
}

}  // namespace e07test

// ------------------------------------------------------------------ 负载清单

enum class LoadKind { Rmsnorm, L2norm, Silu, Swiglu, Residual, Rope, GemvF32, GemvBf16, GemvQ8_0, GemvIq4Nl, GemvQ4K };

// 负载描述（设计 §1.1 / §1.2）：名字（期望文件前缀）、入口种类、每批块数。
struct LoadSpec {
    const char* name;
    LoadKind kind;
    bool gemv;
    int blocks;  // 每批块数（2 或 3）
};

// 11 个负载：E04 六个逐点内核 + E05 五个 gemv 入口（设计 §1.1、§6.2）。
const LoadSpec kLoads[] = {
    {"rmsnorm", LoadKind::Rmsnorm, false, 3},
    {"l2norm", LoadKind::L2norm, false, 2},
    {"silu", LoadKind::Silu, false, 2},
    {"swiglu", LoadKind::Swiglu, false, 3},
    {"residual", LoadKind::Residual, false, 3},
    {"rope", LoadKind::Rope, false, 2},
    {"gemv_f32", LoadKind::GemvF32, true, 3},
    {"gemv_bf16", LoadKind::GemvBf16, true, 3},
    {"gemv_q8_0", LoadKind::GemvQ8_0, true, 3},
    {"gemv_iq4_nl", LoadKind::GemvIq4Nl, true, 3},
    {"gemv_q4_k", LoadKind::GemvQ4K, true, 3},
};
constexpr int kLoadCount = static_cast<int>(sizeof(kLoads) / sizeof(kLoads[0]));

// 每条用例要查的项（设计 §2.1 与 §6.2 的用例表）。
struct CaseOptions {
    bool numeric = true;      // 每批输出对各自参照（设计 §2.1 判据④）
    bool baseline = true;     // 轮末全字段回基线 + peakBytes 恒定（判据②）
    bool submission = true;   // 提交号序列严格递增（判据③）
    bool cache = false;       // 编译缓存计数（设计 §3.3）
    bool reuse = false;       // reuseHits 每轮增量（设计 §6.2 的 release_all 用例）
};

// 调产品入口：11 个负载走各自的公开入口（设计 §1.1）。
Status callLoad(const LoadSpec& spec, Fixture& fixture, const e07test::Expectation& expected,
                BufferId first, BufferId second, BufferId third, std::string& failure) {
    Status status;
    switch (spec.kind) {
        case LoadKind::Rmsnorm:
            status = rt::rmsnorm(fixture.cache, fixture.queues, first, second, third, expected.n,
                                 static_cast<float>(expected.eps), kTask);
            break;
        case LoadKind::L2norm:
            status = rt::l2norm(fixture.cache, fixture.queues, first, second, expected.n,
                                static_cast<float>(expected.eps), kTask);
            break;
        case LoadKind::Silu:
            status = rt::silu(fixture.cache, fixture.queues, first, second, expected.n, kTask);
            break;
        case LoadKind::Swiglu:
            status = rt::swiglu(fixture.cache, fixture.queues, first, third, second, expected.n,
                                 kTask);
            break;
        case LoadKind::Residual:
            status = rt::residual(fixture.cache, fixture.queues, first, third, second, expected.n,
                                  kTask);
            break;
        case LoadKind::Rope: {
            rt::RopeParams params;
            params.n_heads = expected.n_heads;
            params.head_dim = expected.head_dim;
            params.n_dims_rot = expected.n_dims_rot;
            params.freq_base = expected.freq_base;
            params.sections = expected.sections;
            params.pos = expected.pos;
            status = rt::rope(fixture.cache, fixture.queues, first, second, params, kTask);
            break;
        }
        case LoadKind::GemvF32:
            status = rt::gemv_f32(fixture.cache, fixture.queues, first, second, third, expected.n,
                                  expected.rows, nullptr, kTask);
            break;
        case LoadKind::GemvBf16:
            status = rt::gemv_bf16(fixture.cache, fixture.queues, first, second, third, expected.n,
                                   expected.rows, nullptr, kTask);
            break;
        case LoadKind::GemvQ8_0:
            status = rt::gemv_q8_0(fixture.cache, fixture.queues, first, second, third, expected.n,
                                   expected.rows, nullptr, kTask);
            break;
        case LoadKind::GemvIq4Nl:
            status = rt::gemv_iq4_nl(fixture.cache, fixture.queues, first, second, third,
                                     expected.n, expected.rows, nullptr, kTask);
            break;
        case LoadKind::GemvQ4K:
            status = rt::gemv_q4_k(fixture.cache, fixture.queues, first, second, third, expected.n,
                                   expected.rows, nullptr, kTask);
            break;
    }
    if (status.code != Status::Code::Ok) {
        failure = "entry returned non-Ok: " + statusText(status);
        return status;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
    }
    return status;
}

// 分配一块（按字节数；块大小向上对齐由池负责）。
bool allocBytes(rt::BufferPool& pool, std::size_t byteCount, BufferId& id, void*& pointer,
                std::string& failure) {
    BufferDesc desc;
    desc.bytes = static_cast<Bytes>(byteCount);
    desc.access = Access::ReadWrite;
    Bytes bytes = 0;
    const Status status = pool.allocate(desc, id, pointer, bytes, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "allocate failed: " + statusText(status);
        return false;
    }
    return true;
}

// 分配一块 float32 缓冲。
bool allocFloats(rt::BufferPool& pool, std::size_t count, BufferId& id, float*& pointer,
                  std::string& failure) {
    void* cpu = nullptr;
    if (!allocBytes(pool, count * sizeof(float), id, cpu, failure)) return false;
    pointer = static_cast<float*>(cpu);
    return true;
}

// 轮内一批用到的块（ids[0] = 入口的第一个缓冲，ids[1] = 输出，ids[2] = 第二个
// 输入；gemv 的顺序是 w / x / y）。
struct BatchBuffers {
    BufferId ids[3] = {0, 0, 0};
    float* ptrs[3] = {nullptr, nullptr, nullptr};
    int count = 0;
};

// 跑一批：分配 → 装输入 → 调入口 → 比对输出。
bool runBatch(const LoadSpec& spec, Fixture& fixture, const e07test::Expectation& expected,
              BatchBuffers& buffers, std::string& failure) {
    buffers.count = spec.blocks;
    std::vector<BufferId> allocated;

    if (spec.gemv) {
        // w（字节）→ ids[0]，x（n 个 float）→ ids[1]，y（rows 个 float）→ ids[2]。
        void* weightCpu = nullptr;
        if (!allocBytes(fixture.pool, expected.weights.size(), buffers.ids[0], weightCpu,
                        failure)) {
            return false;
        }
        allocated.push_back(buffers.ids[0]);
        e07test::copyWeights(weightCpu, expected.weights);

        if (!allocFloats(fixture.pool, expected.n, buffers.ids[1], buffers.ptrs[1], failure)) {
            return false;
        }
        allocated.push_back(buffers.ids[1]);
        e07test::copyInput(buffers.ptrs[1], expected.inputs[0]);

        if (!allocFloats(fixture.pool, expected.rows, buffers.ids[2], buffers.ptrs[2], failure)) {
            return false;
        }
        allocated.push_back(buffers.ids[2]);
        for (std::uint32_t r = 0; r < expected.rows; ++r) buffers.ptrs[2][r] = -12345.0f;
    } else {
        // x（第一个输入）→ ids[0]，y（输出）→ ids[1]，第二个输入 → ids[2]。
        if (!allocFloats(fixture.pool, expected.n, buffers.ids[0], buffers.ptrs[0], failure)) {
            return false;
        }
        allocated.push_back(buffers.ids[0]);
        e07test::copyInput(buffers.ptrs[0], expected.inputs[0]);

        if (!allocFloats(fixture.pool, expected.n, buffers.ids[1], buffers.ptrs[1], failure)) {
            return false;
        }
        allocated.push_back(buffers.ids[1]);
        for (std::uint32_t i = 0; i < expected.n; ++i) buffers.ptrs[1][i] = -12345.0f;

        if (spec.blocks == 3) {
            if (!allocFloats(fixture.pool, expected.n, buffers.ids[2], buffers.ptrs[2], failure)) {
                return false;
            }
            allocated.push_back(buffers.ids[2]);
            e07test::copyInput(buffers.ptrs[2], expected.inputs[1]);
        }
    }

    std::string entryFailure;
    callLoad(spec, fixture, expected, buffers.ids[0], buffers.ids[1], buffers.ids[2], entryFailure);
    if (!entryFailure.empty()) {
        failure = entryFailure;
        return false;
    }

    if (expected.expected.size() !=
        (spec.gemv ? static_cast<std::size_t>(expected.rows) : static_cast<std::size_t>(expected.n))) {
        failure = "expectation file has " + std::to_string(expected.expected.size()) +
                  " expected values, the buffer holds " +
                  std::to_string(spec.gemv ? expected.rows : expected.n);
        return false;
    }
    std::string error;
    if (!e07test::compareBuffers(spec.gemv ? buffers.ptrs[2] : buffers.ptrs[1], expected.expected,
                                expected.atol, expected.rtol, error)) {
        failure = error;
        return false;
    }
    return true;
}

// 逐字段比对两轮末的池计数（设计 §3.2 的 statsEqual 范式）。
bool statsEqual(const rt::BufferStats& a, const rt::BufferStats& b, std::string& failure) {
    if (a.liveBytes != b.liveBytes || a.liveCount != b.liveCount) {
        failure = "live differs (baseline " + std::to_string(b.liveCount) + "/" +
                  std::to_string(b.liveBytes) + ", now " + std::to_string(a.liveCount) + "/" +
                  std::to_string(a.liveBytes) + ")";
        return false;
    }
    if (a.idleBytes != b.idleBytes || a.idleCount != b.idleCount) {
        failure = "idle differs (baseline " + std::to_string(b.idleCount) + "/" +
                  std::to_string(b.idleBytes) + ", now " + std::to_string(a.idleCount) + "/" +
                  std::to_string(a.idleBytes) + ")";
        return false;
    }
    if (a.inFlightBytes != b.inFlightBytes || a.inFlightCount != b.inFlightCount) {
        failure = "in-flight differs (baseline " + std::to_string(b.inFlightCount) + "/" +
                  std::to_string(b.inFlightBytes) + ", now " + std::to_string(a.inFlightCount) +
                  "/" + std::to_string(a.inFlightBytes) + ")";
        return false;
    }
    if (a.peakBytes != b.peakBytes) {
        failure = "peakBytes differs (baseline " + std::to_string(b.peakBytes) + ", now " +
                  std::to_string(a.peakBytes) + ")";
        return false;
    }
    return true;
}

// 完成观察器收集到的批号序列（E02 的只读钩子；批号 = 提交号）。
class BatchIdLog {
  public:
    void onBatch(rt::BatchId id) {
        std::lock_guard<std::mutex> lock(mutex_);
        ids_.push_back(id);
    }
    std::vector<rt::BatchId> snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ids_;
    }
    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ids_.size();
    }

  private:
    mutable std::mutex mutex_;
    std::vector<rt::BatchId> ids_;
};

// 一条用例：100 轮 × 4 批的重复提交压力（设计 §1.3 / §2.1）。
bool runRepeatCase(const std::string& dir, const LoadSpec& spec, const CaseOptions& options,
                    std::string& failure) {
    // 16 个变体的期望文件（设计 §9 定案 3）。
    std::vector<e07test::Expectation> variants;
    variants.reserve(kVariants);
    for (int variant = 0; variant < kVariants; ++variant) {
        char suffix[8];
        std::snprintf(suffix, sizeof(suffix), "_v%02d", variant);
        e07test::Expectation expected;
        std::string error;
        if (!e07test::loadExpectation(dir, std::string(spec.name) + suffix, expected, error)) {
            failure = error;
            return false;
        }
        if (expected.kernel != spec.name) {
            failure = "expectation file kernel '" + expected.kernel + "' != load '" +
                      std::string(spec.name) + "'";
            return false;
        }
        variants.push_back(std::move(expected));
    }

    Fixture fixture;
    BatchIdLog log;
    rt::test_support_access::setQueueCompletionObserver(
        fixture.queues, [&log](rt::BatchId id, const rt::Completion&) { log.onBatch(id); });

    rt::BufferStats baseline;
    bool haveBaseline = false;
    std::uint64_t compileAfterFirstRound = 0;
    std::uint64_t hitAfterFirstRound = 0;

    for (int round = 0; round < kRounds; ++round) {
        const std::size_t idsBefore = log.size();
        const std::uint64_t reuseBefore = fixture.pool.stats().reuseHits;

        std::vector<BatchBuffers> batches;
        batches.reserve(kBatchesPerRound);
        std::vector<BufferId> roundBlocks;
        for (int b = 0; b < kBatchesPerRound; ++b) {
            const int variant = (round * 8 + b) % kVariants;
            BatchBuffers buffers;
            if (!runBatch(spec, fixture, variants[static_cast<std::size_t>(variant)], buffers,
                          failure)) {
                failure = "round " + std::to_string(round) + " batch " + std::to_string(b) +
                          " (variant " + std::to_string(variant) + "): " + failure;
                return false;
            }
            for (int i = 0; i < buffers.count; ++i) roundBlocks.push_back(buffers.ids[i]);
            batches.push_back(buffers);
        }

        // 轮末统一 release（设计 §1.3：release_all 之后才采样）。
        for (BufferId id : roundBlocks) {
            const Status status = fixture.pool.release(id, kTask);
            if (status.code != Status::Code::Ok) {
                failure = "release failed: " + statusText(status);
                return false;
            }
        }

        const rt::BufferStats stats = fixture.pool.stats();

        // 判据①：结束时 inFlight 归 0。
        if (stats.inFlightCount != 0 || stats.inFlightBytes != 0) {
            failure = "round " + std::to_string(round) + ": in-flight not zero (" +
                      std::to_string(stats.inFlightCount) + "/" +
                      std::to_string(stats.inFlightBytes) + ")";
            return false;
        }
        // 判据：全部 release 后没有活块。
        if (stats.liveCount != 0 || stats.liveBytes != 0) {
            failure = "round " + std::to_string(round) + ": live not zero (" +
                      std::to_string(stats.liveCount) + "/" + std::to_string(stats.liveBytes) + ")";
            return false;
        }
        // 守恒式（设计 §3.1）：allocCount − reuseHits == liveCount + idleCount + freeCount。
        if (stats.allocCount - stats.reuseHits !=
            stats.liveCount + stats.idleCount + stats.freeCount) {
            failure = "round " + std::to_string(round) + ": accounting does not balance (" +
                      std::to_string(stats.allocCount) + " − " + std::to_string(stats.reuseHits) +
                      " != " + std::to_string(stats.liveCount) + " + " +
                      std::to_string(stats.idleCount) + " + " + std::to_string(stats.freeCount) + ")";
            return false;
        }
        // inFlightCount ≤ liveCount（每个采样点）。
        if (stats.inFlightCount > stats.liveCount) {
            failure = "round " + std::to_string(round) + ": in-flight count exceeds live count";
            return false;
        }

        // 判据②：第 2–100 轮末与第 1 轮末逐字段相等；peakBytes 恒定。
        if (options.baseline) {
            if (!haveBaseline) {
                baseline = stats;
                haveBaseline = true;
            } else if (!statsEqual(stats, baseline, failure)) {
                failure = "round " + std::to_string(round) + ": " + failure;
                return false;
            }
        }

        // 判据：reuseHits 每轮增量 == 轮内命中复用的块数（第 1 轮为 0，之后是轮内
        // 块数）。设计 §6.2 的 release_all 用例。
        if (options.reuse) {
            const std::uint64_t delta = stats.reuseHits - reuseBefore;
            const std::uint64_t expectedDelta =
                (round == 0) ? 0u : static_cast<std::uint64_t>(spec.blocks * kBatchesPerRound);
            if (delta != expectedDelta) {
                failure = "round " + std::to_string(round) + ": reuseHits delta " +
                          std::to_string(delta) + ", expected " + std::to_string(expectedDelta);
                return false;
            }
        }

        // 判据③：提交号序列严格递增（批号 = 提交号）；每批恰好一次完成回调。
        if (options.submission) {
            const std::vector<rt::BatchId> ids = log.snapshot();
            if (ids.size() != idsBefore + static_cast<std::size_t>(kBatchesPerRound)) {
                failure = "round " + std::to_string(round) + ": completion callbacks " +
                          std::to_string(ids.size() - idsBefore) + ", expected " +
                          std::to_string(kBatchesPerRound);
                return false;
            }
            for (std::size_t i = idsBefore + 1; i < ids.size(); ++i) {
                if (ids[i] <= ids[i - 1]) {
                    failure = "round " + std::to_string(round) + ": batch id " +
                              std::to_string(ids[i]) + " does not follow " + std::to_string(ids[i - 1]);
                    return false;
                }
            }
        }

        // 设计 §3.3：同一 PipelineCache 跑完全部压力；第 1 轮结束后的 compileCount
        // 是常量，之后不增；hitCount 单调增，每轮增量 = 轮内 get 次数。
        if (options.cache) {
            if (round == 0) {
                compileAfterFirstRound = fixture.cache.compileCount();
                hitAfterFirstRound = fixture.cache.hitCount();
                if (compileAfterFirstRound != 1) {
                    failure = "first round compiled " + std::to_string(compileAfterFirstRound) +
                              " times, expected 1";
                    return false;
                }
                if (hitAfterFirstRound != static_cast<std::uint64_t>(kBatchesPerRound - 1)) {
                    failure = "first round hit the cache " + std::to_string(hitAfterFirstRound) +
                              " times, expected " + std::to_string(kBatchesPerRound - 1);
                    return false;
                }
            } else {
                if (fixture.cache.compileCount() != compileAfterFirstRound) {
                    failure = "round " + std::to_string(round) + ": compileCount grew to " +
                              std::to_string(fixture.cache.compileCount()) + ", expected " +
                              std::to_string(compileAfterFirstRound);
                    return false;
                }
                const std::uint64_t hitDelta =
                    fixture.cache.hitCount() - hitAfterFirstRound;
                if (hitDelta != static_cast<std::uint64_t>(kBatchesPerRound)) {
                    failure = "round " + std::to_string(round) + ": hitCount delta " +
                              std::to_string(hitDelta) + ", expected " +
                              std::to_string(kBatchesPerRound);
                    return false;
                }
                hitAfterFirstRound = fixture.cache.hitCount();
            }
        }
    }
    return true;
}

struct Case {
    std::string name;
    std::function<bool(std::string&)> run;
};

std::vector<Case> buildCases(const std::string& directory) {
    std::vector<Case> cases;
    // 用例 1：100 轮 × 4 批 gemv_f32。
    {
        const LoadSpec* spec = &kLoads[6];  // gemv_f32
        CaseOptions options;  // 数值 + 基线 + 提交号
        cases.push_back(Case{"stress_repeat_100_loops",
                             [directory, spec, options](std::string& failure) {
                                 return runRepeatCase(directory, *spec, options, failure);
                             }});
    }
    // 用例 2–12：每个负载一条（E04 六入口 + E05 五入口）。
    for (int i = 0; i < kLoadCount; ++i) {
        const LoadSpec* spec = &kLoads[i];
        const std::string name =
            std::string("stress_repeat_distinct_payloads_") + spec->name;
        CaseOptions options;
        cases.push_back(Case{name, [directory, spec, options](std::string& failure) {
                             return runRepeatCase(directory, *spec, options, failure);
                         }});
    }
    // 用例 13：编译缓存计数。
    {
        const LoadSpec* spec = &kLoads[6];  // gemv_f32
        CaseOptions options;
        options.cache = true;
        cases.push_back(Case{"stress_repeat_pipeline_cache",
                             [directory, spec, options](std::string& failure) {
                                 return runRepeatCase(directory, *spec, options, failure);
                             }});
    }
    // 用例 14：轮内全 release 与复用节奏。
    {
        const LoadSpec* spec = &kLoads[6];  // gemv_f32
        CaseOptions options;
        options.reuse = true;
        cases.push_back(Case{"stress_repeat_release_all",
                             [directory, spec, options](std::string& failure) {
                                 return runRepeatCase(directory, *spec, options, failure);
                             }});
    }
    return cases;
}

int g_ran = 0;
int g_failures = 0;

}  // namespace

int main(int argc, char** argv) {
    // 真实后端证明（设计 §6 / verification.md）：打印设备名与 deviceKey。
    {
        Device probe;
        std::printf("device: name=%s key=%s available=%d\n", probe.deviceName().c_str(),
                    probe.deviceKey().c_str(), probe.available() ? 1 : 0);
    }

    if (argc < 2) {
        std::printf("usage: runtime_e07_selftest <expectation-dir> [case-name ...]\n");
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
