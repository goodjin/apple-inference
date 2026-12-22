// runtime/runtime_e07_selftest.cpp —— E07 压力自测（卡 E07.01：重复提交压力）。
//
// 权威设计：docs/engine/design/E-stress.md（v2.2）§1.1–§1.3（负载、几何、循环
// 结构）、§2.1（压力一的造法与判据）、§3.1–§3.3（计数字段、采样点、编译缓存
// 计数）、§6.1–§6.2（文件与用例表）、§8（三张顺序卡共用本文件）、§9（定案）。
//
// 用例清单（30 条，按名字显式登记，不扫目录）：
//   1) stress_repeat_100_loops                     100 轮 × 4 批 gemv_f32
//   2)–12) stress_repeat_distinct_payloads_<load>  11 条（E04 六入口 + E05 五入口）
//   13) stress_repeat_pipeline_cache               编译缓存计数
//   14) stress_repeat_release_all                  轮内全 release 与复用节奏
//   15)–21) stress_cancel_* / stress_error_taxonomy（卡 E07.02，7 条）
//   22) stress_oom_quota                           配额耗尽（卡 E07.03）
//   23) stress_oom_maxlen                          超设备上限（卡 E07.03）
//   24) stress_oom_quota_restore                   配额恢复（卡 E07.03）
//   25) stress_ledger_accounting                   三条总账（卡 E07.03）
//   26)–30) stress_gemm_adapter_<fmt>              E06 gemm 适配（卡 E07.03）
//
// 轮循环（设计 §1.3）：每轮固定 4 批；第 r 轮第 b 批的变体下标
// vv =（r × 4 + b）mod 16（设计 §9 定案 3，v2.2：原式「轮 × 8」在每轮 4 批时
// 只用到 8 个变体；16 个变体全部用到，参照文件不增不减）；每批用变体 vv 的
// 输入与参照。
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
#include "e06_test_support.hpp"
#include "gemv.hpp"
#include "kernels.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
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
            const int variant = (round * 4 + b) % kVariants;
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

// ---------------------------------------------------------------- E07.02 取消族
//
// 设计：docs/engine/design/E-stress.md（v2.2）§2.2（压力二：取消含在途）、
// §3.2（错误分档表）、§4.1（事件×对象回收矩阵）、§4.2（三条总账）、§5（与
// E-runtime-core v5.4 的取消语义逐条对照）、§6.2（用例表）。
//
// 本节由卡 E07.02 追加：.01 的 14 条用例与其判定逻辑未改（本节只新增独立的
// fixture / helper / 用例注册）。
//
// 造法（设计 §2.2）：提交 1 个自旋批（rt::test_support::compileSpinKernel，有界
// 自旋；上界 kSpinCap，本机约 14 s、机器忙时约 20 s），自旋窗口 ≤ 等待上限的
// 1/3：等待上限取公开常量 rt::test_support::kCompletionWaitMs（60 s），短超时
// 取 rt::test_support::kShortWaitTimeoutMs（100 ms），不写等待字面量；自旋窗口
// 的墙钟上界由 test_support.hpp 记录的实测速率（3.0e7–5.0e7 次/秒）保证
// ≤ 60 s / 3。
//
// 判据只用计数与状态（设计 §3）：池的十个计数字段、批次状态、完成回调次数、
// 批次记录数；不做计时、不做 GPU 性能测量。
namespace cancel {

using rt::Dispatch;
using rt::KernelArgDesc;

// 自旋批的块尺寸（自旋核读 words[0]、写 words[1..2]；页对齐后 16 KiB）。
constexpr Bytes kSpinBlockBytes = 8192;
// 探针块尺寸：与自旋块的对齐后尺寸不同，免得进同一个复用桶、干扰「同尺寸
// 重新 allocate 命中复用」的判定。
constexpr Bytes kProbeBlockBytes = 32768;
// 正常路径的轮次数：验证批次记录数不随轮次增长（设计 §4.2 第 2 条）。
constexpr int kForgetRounds = 4;

// 取消族的 fixture：自己的 Device / BufferPool / QueueSet 与两个测试内核。
// 声明顺序不得调整：device → pool → 内核 → queues，析构按逆序进行
//（queues 先 drain 在途批次，内核句柄比队列活得久，pool/device 后析构）。
struct CancelFixture {
    Device device;
    rt::BufferPool pool;
    rt::Kernel spinKernel;   // 有界自旋核（制造在途窗口）
    rt::Kernel quickKernel;  // 立即完成核（已完成批的取消路径）
    rt::QueueSet queues;
    rt::QueueId queue = 0;
    Status setup = rt::ok();  // 内核编译结果（失败时用例直接报这个原因）

    CancelFixture() : pool(device), queues(device, pool) {
        const Status spin = rt::test_support::compileSpinKernel(device, spinKernel, kTask);
        const Status quick = rt::test_support::compileQuickKernel(device, quickKernel, kTask);
        setup = spin.code == Status::Code::Ok ? quick : spin;
        queue = queues.createQueue(kTask);
    }
};

// 钩子清理守卫（E02 同形）：析构时清空装过的钩子。钩子在 finished 置位之后、
// 锁外调用，队列析构返回并不蕴含钩子已调完（E02 §10.2 注），所以离开用例前
// 先摘钩子。守卫声明在 fixture 与计数器之后 → 析构逆序让它先跑。
struct HookCleanup {
    rt::QueueSet& queues;
    ~HookCleanup() {
        rt::test_support_access::setQueueCompletionObserver(queues, {});
        rt::test_support_access::setQueueCompletionTransform(queues, {});
    }
};

// 完成回调计数器（E02 §10.2 的观察钩子）：wait 返回不蕴含钩子已调，所以用有界
// 等待把回调次数读准；同时记下观察到的完成事实（rawStatus / completed），
// 用来区分「真实完成」与「合成失败」。
class CompletionCounter {
  public:
    struct Observed {
        std::int64_t rawStatus = 0;
        bool completed = false;
    };

    void onDone(rt::BatchId id, const rt::Completion& completion) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ids_.push_back(id);
            observed_.push_back(Observed{completion.rawStatus, completion.completed});
        }
        cv_.notify_all();
    }
    bool waitForCalls(std::size_t n, std::uint64_t timeoutMs) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                             [this, n] { return ids_.size() >= n; });
    }
    std::size_t count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ids_.size();
    }
    // 不同批号的数量：等于回调总数即「每批恰好一次回调」。
    std::size_t distinctCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t distinct = 0;
        for (std::size_t i = 0; i < ids_.size(); ++i) {
            bool seen = false;
            for (std::size_t j = 0; j < i; ++j) {
                if (ids_[j] == ids_[i]) {
                    seen = true;
                    break;
                }
            }
            if (!seen) ++distinct;
        }
        return distinct;
    }
    // 最后一次回调看到的完成事实（调用前先用 waitForCalls 等到回调到达）。
    Observed last() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return observed_.empty() ? Observed{} : observed_.back();
    }

  private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<rt::BatchId> ids_;
    std::vector<Observed> observed_;
};

// 单缓冲单线程的 dispatch 几何（自旋核只有 tid 0 写结果字）。
Dispatch unitDispatch() {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = 1;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

// 缓冲实参（自旋核要读写这块）。
KernelArgDesc bufferArg(BufferId id, Access access) {
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

bool expectOk(const Status& status, const char* what, std::string& failure) {
    if (status.code != Status::Code::Ok) {
        failure = std::string(what) + ": " + statusText(status);
        return false;
    }
    return true;
}

// 断言状态码；stage 传 nullptr 表示不校验 stage（E02 checkStatus 同口径）。
bool expectStatus(const Status& status, Status::Code code, const char* stage, const char* what,
                  std::string& failure) {
    if (status.code != code) {
        failure = std::string(what) + ": expected code=" + std::to_string(static_cast<int>(code)) +
                  ", got " + statusText(status);
        return false;
    }
    if (stage != nullptr && status.stage != stage) {
        failure = std::string(what) + ": expected stage=" + stage + ", got " + statusText(status);
        return false;
    }
    return true;
}

bool expectTrue(bool condition, const char* what, std::string& failure) {
    if (!condition) {
        failure = what;
        return false;
    }
    return true;
}

// 池的十个计数字段逐字段比对（设计 §3.1：cancel 不得碰池、失败不得涨计数）。
bool statsEqualAll(const rt::BufferStats& a, const rt::BufferStats& b, const char* what,
                    std::string& failure) {
    if (a.liveBytes != b.liveBytes || a.liveCount != b.liveCount || a.idleBytes != b.idleBytes ||
        a.idleCount != b.idleCount || a.inFlightBytes != b.inFlightBytes ||
        a.inFlightCount != b.inFlightCount || a.allocCount != b.allocCount ||
        a.freeCount != b.freeCount || a.reuseHits != b.reuseHits || a.peakBytes != b.peakBytes) {
        failure = what;
        return false;
    }
    return true;
}

// 分配一块（返回对齐后的实际字节数；自测用它在途字节做判据）。
bool allocBlock(rt::BufferPool& pool, Bytes bytes, BufferId& id, void*& cpu, Bytes& outBytes,
                std::string& failure) {
    BufferDesc desc;
    desc.bytes = bytes;
    desc.access = Access::ReadWrite;
    outBytes = 0;
    const Status status = pool.allocate(desc, id, cpu, outBytes, kTask);
    if (!expectOk(status, "allocate", failure)) return false;
    return true;
}

// fixture 前提：设备可用、内核编译成功、队列建起来（不成立就别往下跑）。
bool fixtureReady(const CancelFixture& fixture, std::string& failure) {
    if (!expectTrue(fixture.device.available(), "device unavailable", failure)) return false;
    if (!expectOk(fixture.setup, "compile the test kernels", failure)) return false;
    if (!expectTrue(fixture.queue == 1, "createQueue did not return 1", failure)) return false;
    return true;
}

// 1. stress_cancel_inflight_no_early_reclaim（设计 §2.2 判据①–⑦）：
//    提交自旋批 → 不 wait 先 cancel → 短超时 wait 返 Timeout、批仍在途、块未
//    入桶（在途计数/字节不变、idle 桶不含它、同尺寸 allocate 拿不到在途块、
//    reuseHits 不涨）→ 长超时 wait 返 Cancelled、finished → 在途归零 →
//    release 后块回 idle 桶 → 同尺寸重新 allocate 命中复用（reuseHits+1）→
//    全程完成回调只触发一次。
bool runCancelInflightNoEarlyReclaim(std::string& failure) {
    // 声明顺序：counter 先于 fixture → 析构逆序下 counter 比队列活得久
    // （完成回调在锁外调观察器，队列析构返回不蕴含钩子已调完）。
    CompletionCounter counter;
    CancelFixture fixture;
    HookCleanup cleanup{fixture.queues};
    if (!fixtureReady(fixture, failure)) return false;

    rt::test_support_access::setQueueCompletionObserver(
        fixture.queues, [&counter](rt::BatchId id, const rt::Completion& completion) {
            counter.onDone(id, completion);
        });

    BufferId block = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, block, cpu, bytes, failure)) return false;

    std::vector<KernelArgDesc> args{bufferArg(block, Access::ReadWrite)};
    rt::BatchId batch = 0;
    const Status submitted =
        fixture.queues.submit(fixture.queue, args, fixture.spinKernel, unitDispatch(), batch, kTask);
    if (!expectOk(submitted, "submit spin batch", failure)) return false;
    if (!expectTrue(batch != 0, "submit returned batch id 0", failure)) return false;

    // 提交后：在途 1、字节为块字节；idle 不含它（块还在调用方手里）。
    const rt::BufferStats afterSubmit = fixture.pool.stats();
    if (!expectTrue(afterSubmit.inFlightCount == 1, "in-flight count is not 1 after submit",
                    failure)) {
        return false;
    }
    if (!expectTrue(afterSubmit.inFlightBytes == bytes, "in-flight bytes are not the block bytes",
                    failure)) {
        return false;
    }
    if (!expectTrue(afterSubmit.idleCount == 0, "the submitted block is already in the idle bucket",
                    failure)) {
        return false;
    }

    // cancel（在途、Committed → Cancelled）：只改批次状态，不碰池（设计 §5.1）。
    const rt::BufferStats beforeCancel = fixture.pool.stats();
    const Status cancelled = fixture.queues.cancel(batch, kTask);
    if (!expectOk(cancelled, "cancel in-flight batch", failure)) return false;
    if (!statsEqualAll(fixture.pool.stats(), beforeCancel, "cancel changed the pool counters",
                       failure)) {
        return false;
    }
    rt::BatchInfo afterCancel;
    const Status infoStatus = fixture.queues.batchInfo(batch, afterCancel);
    if (!expectOk(infoStatus, "batchInfo after cancel", failure)) return false;
    if (!expectTrue(afterCancel.state == rt::BatchState::Cancelled,
                    "batch state is not Cancelled right after cancel", failure)) {
        return false;
    }
    if (!expectTrue(!afterCancel.finished, "cancelled in-flight batch reported finished",
                    failure)) {
        return false;
    }

    // 短超时 wait：返 Timeout（Cancelled 批不提前返），批仍在途、块未入桶。
    rt::BatchInfo shortInfo;
    const Status timedOut =
        fixture.queues.wait(batch, rt::test_support::kShortWaitTimeoutMs, shortInfo);
    if (!expectStatus(timedOut, Status::Code::Timeout, "queue", "short wait after cancel",
                      failure)) {
        return false;
    }
    if (!expectTrue(!shortInfo.finished, "short wait reported the batch finished", failure)) {
        return false;
    }
    if (!expectTrue(shortInfo.state == rt::BatchState::Cancelled,
                    "timeout snapshot state is not Cancelled", failure)) {
        return false;
    }
    const rt::BufferStats inFlight = fixture.pool.stats();
    if (!expectTrue(inFlight.inFlightCount == 1, "in-flight count is not 1 while the batch runs",
                    failure)) {
        return false;
    }
    if (!expectTrue(inFlight.inFlightBytes == bytes, "in-flight bytes changed while in flight",
                    failure)) {
        return false;
    }
    if (!expectTrue(inFlight.idleCount == 0, "the in-flight block entered the idle bucket",
                    failure)) {
        return false;
    }
    if (!expectTrue(inFlight.idleBytes == 0, "the idle bucket is not empty while the batch runs",
                    failure)) {
        return false;
    }

    // 无在途块外发（设计 §4.2 第 3 条）：在途窗口内同尺寸 allocate 拿不到在途
    // 那块、reuseHits 也不涨。
    BufferId other = 0;
    void* otherCpu = nullptr;
    Bytes otherBytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, other, otherCpu, otherBytes, failure)) {
        return false;
    }
    if (!expectTrue(other != block, "allocate returned the in-flight block", failure)) return false;
    if (!expectTrue(fixture.pool.stats().reuseHits == inFlight.reuseHits,
                    "reuseHits changed while the block was in flight", failure)) {
        return false;
    }

    // 真实完成：wait 返 Cancelled、finished 置位；之后在途归零。
    rt::BatchInfo finalInfo;
    const Status finished =
        fixture.queues.wait(batch, rt::test_support::kCompletionWaitMs, finalInfo);
    if (!expectStatus(finished, Status::Code::Cancelled, "queue",
                      "final wait after the real completion", failure)) {
        return false;
    }
    if (!expectTrue(finalInfo.finished, "cancelled batch is not finished after real completion",
                    failure)) {
        return false;
    }
    if (!expectTrue(finalInfo.state == rt::BatchState::Cancelled,
                    "the real completion overrode the Cancelled state", failure)) {
        return false;
    }
    const rt::BufferStats afterComplete = fixture.pool.stats();
    if (!expectTrue(afterComplete.inFlightCount == 0, "in-flight count is not 0 after completion",
                    failure)) {
        return false;
    }
    if (!expectTrue(afterComplete.inFlightBytes == 0, "in-flight bytes are not 0 after completion",
                    failure)) {
        return false;
    }

    // release 后块回 idle 桶 → 同尺寸重新 allocate 命中复用（reuseHits + 1）。
    const std::uint64_t reuseBefore = afterComplete.reuseHits;
    const Status released = fixture.pool.release(block, kTask);
    if (!expectOk(released, "release the block", failure)) return false;
    const rt::BufferStats afterRelease = fixture.pool.stats();
    if (!expectTrue(afterRelease.idleCount == 1, "the released block did not enter the idle bucket",
                    failure)) {
        return false;
    }
    if (!expectTrue(afterRelease.idleBytes == bytes, "idle bytes are not the block bytes",
                    failure)) {
        return false;
    }
    BufferId again = 0;
    void* againCpu = nullptr;
    Bytes againBytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, again, againCpu, againBytes, failure)) {
        return false;
    }
    if (!expectTrue(again == block, "the same-size allocate did not reuse the released block",
                    failure)) {
        return false;
    }
    if (!expectTrue(fixture.pool.stats().reuseHits == reuseBefore + 1,
                    "reuseHits did not advance by exactly 1", failure)) {
        return false;
    }

    // 全程完成回调只触发一次（设计 §2.2 判据⑥）。
    if (!expectTrue(counter.waitForCalls(1, rt::test_support::kCompletionWaitMs),
                    "the completion callback never fired", failure)) {
        return false;
    }
    if (!expectTrue(counter.count() == 1, "the completion callback fired more than once",
                    failure)) {
        return false;
    }
    if (!expectTrue(counter.distinctCount() == 1, "the batch got more than one completion callback",
                    failure)) {
        return false;
    }
    const CompletionCounter::Observed observed = counter.last();
    if (!expectTrue(observed.rawStatus == 4 && observed.completed,
                    "the completion callback did not report a real Completed status", failure)) {
        return false;
    }

    // 收尾：不留活块。
    if (!expectOk(fixture.pool.release(again, kTask), "release the reused block", failure)) {
        return false;
    }
    if (!expectOk(fixture.pool.release(other, kTask), "release the second block", failure)) {
        return false;
    }
    return true;
}

// 2. stress_cancel_sticky（设计 §6.2 用例表 / §5.1 第 3 行）：cancel 返 Ok 后
//    快照状态即 Cancelled；再 cancel 幂等返 Ok、状态不变；wait 不提前返——
//    短超时先返 Timeout，真实完成后才返 Cancelled。
bool runCancelSticky(std::string& failure) {
    // 声明顺序：counter 先于 fixture → 析构逆序下 counter 比队列活得久
    // （完成回调在锁外调观察器，队列析构返回不蕴含钩子已调完）。
    CompletionCounter counter;
    CancelFixture fixture;
    HookCleanup cleanup{fixture.queues};
    if (!fixtureReady(fixture, failure)) return false;

    rt::test_support_access::setQueueCompletionObserver(
        fixture.queues, [&counter](rt::BatchId id, const rt::Completion& completion) {
            counter.onDone(id, completion);
        });

    BufferId block = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, block, cpu, bytes, failure)) return false;

    std::vector<KernelArgDesc> args{bufferArg(block, Access::ReadWrite)};
    rt::BatchId batch = 0;
    const Status submitted =
        fixture.queues.submit(fixture.queue, args, fixture.spinKernel, unitDispatch(), batch, kTask);
    if (!expectOk(submitted, "submit spin batch", failure)) return false;

    const Status cancelled = fixture.queues.cancel(batch, kTask);
    if (!expectOk(cancelled, "cancel", failure)) return false;

    rt::BatchInfo afterCancel;
    if (!expectOk(fixture.queues.batchInfo(batch, afterCancel), "batchInfo after cancel",
                  failure)) {
        return false;
    }
    if (!expectTrue(afterCancel.state == rt::BatchState::Cancelled,
                    "the snapshot right after cancel is not Cancelled", failure)) {
        return false;
    }
    if (!expectTrue(!afterCancel.finished, "cancelled in-flight batch reported finished",
                    failure)) {
        return false;
    }

    // 幂等：再 cancel 仍返 Ok，状态与 finished 标志都不变。
    const Status again = fixture.queues.cancel(batch, kTask);
    if (!expectOk(again, "second cancel", failure)) return false;
    rt::BatchInfo afterSecond;
    if (!expectOk(fixture.queues.batchInfo(batch, afterSecond), "batchInfo after second cancel",
                  failure)) {
        return false;
    }
    if (!expectTrue(afterSecond.state == rt::BatchState::Cancelled,
                    "the second cancel changed the state", failure)) {
        return false;
    }
    if (!expectTrue(!afterSecond.finished, "the second cancel set finished", failure)) return false;

    // wait 不提前返：短超时返 Timeout（Cancelled 批也等真实完成）。
    rt::BatchInfo shortInfo;
    const Status timedOut =
        fixture.queues.wait(batch, rt::test_support::kShortWaitTimeoutMs, shortInfo);
    if (!expectStatus(timedOut, Status::Code::Timeout, "queue", "short wait after cancel",
                      failure)) {
        return false;
    }
    if (!expectTrue(!shortInfo.finished, "the short wait reported the batch finished", failure)) {
        return false;
    }
    if (!expectTrue(shortInfo.state == rt::BatchState::Cancelled,
                    "the timeout snapshot state is not Cancelled", failure)) {
        return false;
    }

    // 真实完成后才返 Cancelled，且状态粘住不被覆盖。
    rt::BatchInfo finalInfo;
    const Status finished =
        fixture.queues.wait(batch, rt::test_support::kCompletionWaitMs, finalInfo);
    if (!expectStatus(finished, Status::Code::Cancelled, "queue", "final wait", failure)) {
        return false;
    }
    if (!expectTrue(finalInfo.finished, "the batch is not finished after the real completion",
                    failure)) {
        return false;
    }
    if (!expectTrue(finalInfo.state == rt::BatchState::Cancelled,
                    "the real completion overrode the Cancelled state", failure)) {
        return false;
    }
    if (!expectTrue(fixture.pool.stats().inFlightCount == 0,
                    "in-flight count is not 0 after the real completion", failure)) {
        return false;
    }
    if (!expectTrue(counter.waitForCalls(1, rt::test_support::kCompletionWaitMs),
                    "the completion callback never fired", failure)) {
        return false;
    }
    if (!expectTrue(counter.count() == 1, "the completion callback fired more than once",
                    failure)) {
        return false;
    }

    // 收尾：不留活块。
    if (!expectOk(fixture.pool.release(block, kTask), "release the block", failure)) return false;
    return true;
}

// 3. stress_cancel_then_rebind（设计 §2.2 组合场景 1 / §5.2）：取消后立刻复用同块
//    —— 在途窗口内对该块再 bind 必被拒（bindOneLocked 的判定顺序：未知 id →
//    NotFound、callerReleased → InvalidArgument、写冲突 → InvalidArgument）；公开
//    提交路径同样被拒且不产生批号、不留批次记录；已 release 的块再 release 返
//    NotFound；真实完成并 release 后再 allocate 同尺寸命中复用、reuseHits + 1。
bool runCancelThenRebind(std::string& failure) {
    // 声明顺序：counter 先于 fixture → 析构逆序下 counter 比队列活得久
    // （完成回调在锁外调观察器，队列析构返回不蕴含钩子已调完）。
    CompletionCounter counter;
    CancelFixture fixture;
    HookCleanup cleanup{fixture.queues};
    if (!fixtureReady(fixture, failure)) return false;

    rt::test_support_access::setQueueCompletionObserver(
        fixture.queues, [&counter](rt::BatchId id, const rt::Completion& completion) {
            counter.onDone(id, completion);
        });

    BufferId block = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, block, cpu, bytes, failure)) return false;

    std::vector<KernelArgDesc> args{bufferArg(block, Access::ReadWrite)};
    rt::BatchId batch = 0;
    const Status submitted =
        fixture.queues.submit(fixture.queue, args, fixture.spinKernel, unitDispatch(), batch, kTask);
    if (!expectOk(submitted, "submit spin batch", failure)) return false;

    // 取消（设计 §5.2：取消后立刻复用同块）。
    const Status cancelled = fixture.queues.cancel(batch, kTask);
    if (!expectOk(cancelled, "cancel", failure)) return false;

    // 探针块：与自旋块的对齐后尺寸不同，免得进同一个复用桶。用来验「调用方已
    // release 的块」的判定分支，并顺带验「已 release 再 release → NotFound」。
    BufferId probe = 0;
    void* probeCpu = nullptr;
    Bytes probeBytes = 0;
    if (!allocBlock(fixture.pool, kProbeBlockBytes, probe, probeCpu, probeBytes, failure)) {
        return false;
    }
    if (!expectOk(fixture.pool.release(probe, kTask), "release the probe block", failure)) {
        return false;
    }
    const Status releasedAgain = fixture.pool.release(probe, kTask);
    if (!expectStatus(releasedAgain, Status::Code::NotFound, "buffer",
                      "release an already-released block", failure)) {
        return false;
    }

    // 计数基线取在探针块处理完之后：下面几步都是「必被拒」的尝试，前后池计数
    // 必须逐字段相同。
    const rt::BufferStats before = fixture.pool.stats();

    // (1) 未知 id → NotFound。
    const Status unknown =
        rt::test_support_access::bufferBindForSubmit(fixture.pool, 987654321ull, 999001ull,
                                                     Access::Write, kTask);
    if (!expectStatus(unknown, Status::Code::NotFound, "buffer", "bind an unknown buffer id",
                      failure)) {
        return false;
    }
    if (!expectTrue(unknown.object == 987654321ull, "the unknown-id rejection object is not the id",
                    failure)) {
        return false;
    }

    // (2) 调用方已 release 的块 → InvalidArgument（callerReleased 分支）。
    const Status released =
        rt::test_support_access::bufferBindForSubmit(fixture.pool, probe, 999002ull, Access::Write,
                                                     kTask);
    if (!expectStatus(released, Status::Code::InvalidArgument, "buffer",
                      "bind a caller-released block", failure)) {
        return false;
    }

    // (3) 在途块的写冲突 → InvalidArgument（写冲突分支）。
    const Status conflict =
        rt::test_support_access::bufferBindForSubmit(fixture.pool, block, 999003ull, Access::Write,
                                                     kTask);
    if (!expectStatus(conflict, Status::Code::InvalidArgument, "buffer",
                      "bind the in-flight block again", failure)) {
        return false;
    }

    // 公开提交路径：同一块在途时再提交一批 → 被拒、不产生批号、不留批次记录、
    // 计数不变。
    const std::size_t recordsBefore = rt::test_support_access::queueBatchCount(fixture.queues);
    rt::BatchId second = 0;
    const Status resubmitted = fixture.queues.submit(fixture.queue, args, fixture.quickKernel,
                                                      unitDispatch(), second, kTask);
    if (!expectStatus(resubmitted, Status::Code::InvalidArgument, "buffer",
                      "submit another batch on the in-flight block", failure)) {
        return false;
    }
    if (!expectTrue(second == 0, "the rejected submit produced a batch id", failure)) return false;
    if (!expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) == recordsBefore,
                    "the rejected submit left a batch record", failure)) {
        return false;
    }
    if (!statsEqualAll(fixture.pool.stats(), before,
                       "the rejected binds changed the pool counters", failure)) {
        return false;
    }

    // 真实完成 → 块回收 → release → 同尺寸重新 allocate 命中复用。
    rt::BatchInfo finalInfo;
    const Status finished =
        fixture.queues.wait(batch, rt::test_support::kCompletionWaitMs, finalInfo);
    if (!expectStatus(finished, Status::Code::Cancelled, "queue", "final wait", failure)) {
        return false;
    }
    if (!expectTrue(finalInfo.finished, "the batch is not finished after the real completion",
                    failure)) {
        return false;
    }
    const rt::BufferStats afterComplete = fixture.pool.stats();
    if (!expectTrue(afterComplete.inFlightCount == 0, "in-flight count is not 0 after completion",
                    failure)) {
        return false;
    }
    const std::uint64_t reuseBefore = afterComplete.reuseHits;
    if (!expectOk(fixture.pool.release(block, kTask), "release the block", failure)) return false;
    BufferId again = 0;
    void* againCpu = nullptr;
    Bytes againBytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, again, againCpu, againBytes, failure)) {
        return false;
    }
    if (!expectTrue(again == block, "the same-size allocate did not reuse the released block",
                    failure)) {
        return false;
    }
    if (!expectTrue(fixture.pool.stats().reuseHits == reuseBefore + 1,
                    "reuseHits did not advance by exactly 1", failure)) {
        return false;
    }

    // 回调只触发一次（这一批只有一次真实完成）。
    if (!expectTrue(counter.waitForCalls(1, rt::test_support::kCompletionWaitMs),
                    "the completion callback never fired", failure)) {
        return false;
    }
    if (!expectTrue(counter.count() == 1, "the completion callback fired more than once",
                    failure)) {
        return false;
    }

    // 收尾：不留活块。
    if (!expectOk(fixture.pool.release(again, kTask), "release the reused block", failure)) {
        return false;
    }
    return true;
}

// 4. stress_cancel_with_failure（设计 §2.2 组合场景 2 / §5.2）：用完成变换钩子把
//    回调合成失败（E02 先例：completed=false、rawStatus=11、errorCode=11）并同时
//    对该批 cancel → 最终状态必须是 Cancelled（粘住压过失败）、finished 只由回调
//    写一次、块只回收一次。
bool runCancelWithFailure(std::string& failure) {
    // 声明顺序：counter 先于 fixture → 析构逆序下 counter 比队列活得久
    // （完成回调在锁外调观察器，队列析构返回不蕴含钩子已调完）。
    CompletionCounter counter;
    CancelFixture fixture;
    HookCleanup cleanup{fixture.queues};
    if (!fixtureReady(fixture, failure)) return false;

    rt::test_support_access::setQueueCompletionObserver(
        fixture.queues, [&counter](rt::BatchId id, const rt::Completion& completion) {
            counter.onDone(id, completion);
        });
    // 变换钩子是队列级的：这一批只提交一批，合成事实不会波及其它批。
    rt::test_support_access::setQueueCompletionTransform(
        fixture.queues, [](const rt::Completion&) {
            rt::Completion synthetic;
            synthetic.completed = false;
            synthetic.rawStatus = 11;  // MTLCommandBufferStatus Error
            synthetic.errorCode = 11;  // DeviceRemoved
            return synthetic;
        });

    BufferId block = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, block, cpu, bytes, failure)) return false;

    std::vector<KernelArgDesc> args{bufferArg(block, Access::ReadWrite)};
    rt::BatchId batch = 0;
    const Status submitted =
        fixture.queues.submit(fixture.queue, args, fixture.spinKernel, unitDispatch(), batch, kTask);
    if (!expectOk(submitted, "submit spin batch", failure)) return false;

    // 与失败同时发生：cancel 先落状态，真实完成（被变换成失败）后到。
    const Status cancelled = fixture.queues.cancel(batch, kTask);
    if (!expectOk(cancelled, "cancel", failure)) return false;

    rt::BatchInfo finalInfo;
    const Status finished =
        fixture.queues.wait(batch, rt::test_support::kCompletionWaitMs, finalInfo);
    // Cancelled 粘住压过失败：wait 返 Cancelled（不是失败分档）。
    if (!expectStatus(finished, Status::Code::Cancelled, "queue", "final wait", failure)) {
        return false;
    }
    if (!expectTrue(finalInfo.finished, "the batch is not finished after the real completion",
                    failure)) {
        return false;
    }
    if (!expectTrue(finalInfo.state == rt::BatchState::Cancelled,
                    "the failure overrode the Cancelled state", failure)) {
        return false;
    }
    // 失败事实仍记进 error 供诊断（classify(11, 11) → DeviceLost）。
    if (!expectTrue(finalInfo.error.code == Status::Code::DeviceLost,
                    "the synthesised failure was not recorded as a diagnostic error", failure)) {
        return false;
    }

    // 块只回收一次：在途归零；release 后 idle 桶里只有这一块。
    const rt::BufferStats afterComplete = fixture.pool.stats();
    if (!expectTrue(afterComplete.inFlightCount == 0, "in-flight count is not 0 after completion",
                    failure)) {
        return false;
    }
    if (!expectTrue(afterComplete.inFlightBytes == 0, "in-flight bytes are not 0 after completion",
                    failure)) {
        return false;
    }
    if (!expectOk(fixture.pool.release(block, kTask), "release the block", failure)) return false;
    const rt::BufferStats afterRelease = fixture.pool.stats();
    if (!expectTrue(afterRelease.idleCount == 1, "the block was not reclaimed exactly once",
                    failure)) {
        return false;
    }
    const std::uint64_t reuseBefore = afterRelease.reuseHits;
    BufferId again = 0;
    void* againCpu = nullptr;
    Bytes againBytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, again, againCpu, againBytes, failure)) {
        return false;
    }
    if (!expectTrue(again == block, "the same-size allocate did not reuse the released block",
                    failure)) {
        return false;
    }
    if (!expectTrue(fixture.pool.stats().reuseHits == reuseBefore + 1,
                    "reuseHits did not advance by exactly 1", failure)) {
        return false;
    }

    // finished 只由回调写一次；观察到的完成事实就是合成的那一份。
    if (!expectTrue(counter.waitForCalls(1, rt::test_support::kCompletionWaitMs),
                    "the completion callback never fired", failure)) {
        return false;
    }
    if (!expectTrue(counter.count() == 1, "the completion callback fired more than once",
                    failure)) {
        return false;
    }
    const CompletionCounter::Observed observed = counter.last();
    if (!expectTrue(observed.rawStatus == 11 && !observed.completed,
                    "the completion callback did not report the synthesised failure", failure)) {
        return false;
    }

    // 收尾：不留活块。
    if (!expectOk(fixture.pool.release(again, kTask), "release the reused block", failure)) {
        return false;
    }
    return true;
}

// 5. stress_wait_timeout_then_cancel（设计 §2.2 组合场景 3 / §5.2）：短超时 wait
//    返 Timeout（批仍在途；该分支不调用 forget，在途记录留在表里）→ cancel 返 Ok
//    改 Cancelled → 真实完成后 finished、块回收；正常路径 wait 成功后 forget，
//    批次记录数不随轮次增长（设计 §4.2 第 2 条；forget 的返回值不纳入判据，只看
//    记录数与记录是否还在）。
bool runWaitTimeoutThenCancel(std::string& failure) {
    // 声明顺序：counter 先于 fixture → 析构逆序下 counter 比队列活得久
    // （完成回调在锁外调观察器，队列析构返回不蕴含钩子已调完）。
    CompletionCounter counter;
    CancelFixture fixture;
    HookCleanup cleanup{fixture.queues};
    if (!fixtureReady(fixture, failure)) return false;

    rt::test_support_access::setQueueCompletionObserver(
        fixture.queues, [&counter](rt::BatchId id, const rt::Completion& completion) {
            counter.onDone(id, completion);
        });

    const std::size_t recordsBefore = rt::test_support_access::queueBatchCount(fixture.queues);

    BufferId block = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, block, cpu, bytes, failure)) return false;

    std::vector<KernelArgDesc> args{bufferArg(block, Access::ReadWrite)};
    rt::BatchId batch = 0;
    const Status submitted =
        fixture.queues.submit(fixture.queue, args, fixture.spinKernel, unitDispatch(), batch, kTask);
    if (!expectOk(submitted, "submit spin batch", failure)) return false;

    // 短超时 wait → Timeout，批仍在途。
    rt::BatchInfo shortInfo;
    const Status timedOut =
        fixture.queues.wait(batch, rt::test_support::kShortWaitTimeoutMs, shortInfo);
    if (!expectStatus(timedOut, Status::Code::Timeout, "queue", "short wait", failure)) return false;
    if (!expectTrue(!shortInfo.finished, "the timed-out batch reported finished", failure)) {
        return false;
    }
    if (!expectTrue(shortInfo.state == rt::BatchState::Committed,
                    "the timed-out batch state is not Committed", failure)) {
        return false;
    }
    if (!expectTrue(fixture.pool.stats().inFlightCount == 1,
                    "in-flight count is not 1 after the timeout", failure)) {
        return false;
    }

    // 超时分支不调用 forget：在途记录留在表里。
    if (!expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) == recordsBefore + 1,
                    "the in-flight batch record is not in the table", failure)) {
        return false;
    }
    // 在途时 forget 不生效：记录留表（forget 的返回值不纳入判据）。
    fixture.queues.forget(batch, kTask);
    if (!expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) == recordsBefore + 1,
                    "forget dropped the in-flight batch record", failure)) {
        return false;
    }
    rt::BatchInfo stillThere;
    if (!expectOk(fixture.queues.batchInfo(batch, stillThere),
                  "batchInfo for the in-flight batch after forget", failure)) {
        return false;
    }

    // cancel 返 Ok → 状态改 Cancelled。
    const Status cancelled = fixture.queues.cancel(batch, kTask);
    if (!expectOk(cancelled, "cancel after the timeout", failure)) return false;
    rt::BatchInfo afterCancel;
    if (!expectOk(fixture.queues.batchInfo(batch, afterCancel), "batchInfo after cancel",
                  failure)) {
        return false;
    }
    if (!expectTrue(afterCancel.state == rt::BatchState::Cancelled,
                    "the timeout was not overridden by the cancel", failure)) {
        return false;
    }

    // 真实完成后：finished、块回收。
    rt::BatchInfo finalInfo;
    const Status finished =
        fixture.queues.wait(batch, rt::test_support::kCompletionWaitMs, finalInfo);
    if (!expectStatus(finished, Status::Code::Cancelled, "queue", "final wait", failure)) {
        return false;
    }
    if (!expectTrue(finalInfo.finished, "the batch is not finished after the real completion",
                    failure)) {
        return false;
    }
    const rt::BufferStats afterComplete = fixture.pool.stats();
    if (!expectTrue(afterComplete.inFlightCount == 0, "in-flight count is not 0 after completion",
                    failure)) {
        return false;
    }
    if (!expectTrue(afterComplete.inFlightBytes == 0, "in-flight bytes are not 0 after completion",
                    failure)) {
        return false;
    }

    // 正常路径：wait 成功后 forget → 记录数回到基线。
    fixture.queues.forget(batch, kTask);
    if (!expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) == recordsBefore,
                    "the finished batch record was not forgotten", failure)) {
        return false;
    }

    // 轮次判据：正常路径（等真实完成 → forget）下记录数不随轮次增长。
    for (int round = 0; round < kForgetRounds; ++round) {
        BufferId roundBlock = 0;
        void* roundCpu = nullptr;
        Bytes roundBytes = 0;
        if (!allocBlock(fixture.pool, kSpinBlockBytes, roundBlock, roundCpu, roundBytes,
                        failure)) {
            return false;
        }
        std::vector<KernelArgDesc> roundArgs{bufferArg(roundBlock, Access::ReadWrite)};
        rt::BatchId roundBatch = 0;
        const Status roundSubmit = fixture.queues.submit(fixture.queue, roundArgs,
                                                          fixture.quickKernel, unitDispatch(),
                                                          roundBatch, kTask);
        if (!expectOk(roundSubmit, "submit the round batch", failure)) return false;
        rt::BatchInfo roundInfo;
        const Status roundWait =
            fixture.queues.wait(roundBatch, rt::test_support::kCompletionWaitMs, roundInfo);
        if (!expectOk(roundWait, "wait the round batch", failure)) return false;
        if (!expectTrue(roundInfo.finished, "the round batch is not finished", failure)) {
            return false;
        }
        fixture.queues.forget(roundBatch, kTask);
        if (!expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) == recordsBefore,
                        "the batch record count grew across rounds", failure)) {
            return false;
        }
        if (!expectOk(fixture.pool.release(roundBlock, kTask), "release the round block",
                      failure)) {
            return false;
        }
    }

    // 回调每批恰好一次：本批 + 4 轮 = 5 次、5 个不同批号。
    if (!expectTrue(counter.waitForCalls(5, rt::test_support::kCompletionWaitMs),
                    "the completion callbacks did not all arrive", failure)) {
        return false;
    }
    if (!expectTrue(counter.count() == 5, "the completion callback fired more than once",
                    failure)) {
        return false;
    }
    if (!expectTrue(counter.distinctCount() == 5,
                    "some batch got more than one completion callback", failure)) {
        return false;
    }

    // 收尾：不留活块。
    if (!expectOk(fixture.pool.release(block, kTask), "release the block", failure)) return false;
    return true;
}

// 6. stress_cancel_completed_is_noop（设计 §6.2 用例表 / §2.2 组合场景）：对已完成
//    的批再 cancel → 返 Status{Cancelled}，批次状态与池计数都不变。
bool runCancelCompletedIsNoop(std::string& failure) {
    // 声明顺序：counter 先于 fixture → 析构逆序下 counter 比队列活得久
    // （完成回调在锁外调观察器，队列析构返回不蕴含钩子已调完）。
    CompletionCounter counter;
    CancelFixture fixture;
    HookCleanup cleanup{fixture.queues};
    if (!fixtureReady(fixture, failure)) return false;

    rt::test_support_access::setQueueCompletionObserver(
        fixture.queues, [&counter](rt::BatchId id, const rt::Completion& completion) {
            counter.onDone(id, completion);
        });

    BufferId block = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    if (!allocBlock(fixture.pool, kSpinBlockBytes, block, cpu, bytes, failure)) return false;

    std::vector<KernelArgDesc> args{bufferArg(block, Access::ReadWrite)};
    rt::BatchId batch = 0;
    const Status submitted =
        fixture.queues.submit(fixture.queue, args, fixture.quickKernel, unitDispatch(), batch, kTask);
    if (!expectOk(submitted, "submit quick batch", failure)) return false;

    rt::BatchInfo done;
    const Status waited = fixture.queues.wait(batch, rt::test_support::kCompletionWaitMs, done);
    if (!expectOk(waited, "wait the quick batch", failure)) return false;
    if (!expectTrue(done.finished && done.state == rt::BatchState::Completed,
                    "the quick batch is not finished Completed", failure)) {
        return false;
    }

    const rt::BufferStats before = fixture.pool.stats();
    const Status cancelled = fixture.queues.cancel(batch, kTask);
    // 已完成批的 cancel 是 no-op：返 Status{Cancelled}（stage=queue、object=批号）。
    if (!expectStatus(cancelled, Status::Code::Cancelled, "queue", "cancel the completed batch",
                      failure)) {
        return false;
    }
    if (!expectTrue(cancelled.object == batch, "the cancel status object is not the batch id",
                    failure)) {
        return false;
    }

    // 状态与计数都不变。
    rt::BatchInfo afterCancel;
    if (!expectOk(fixture.queues.batchInfo(batch, afterCancel), "batchInfo after cancel",
                  failure)) {
        return false;
    }
    if (!expectTrue(afterCancel.state == rt::BatchState::Completed && afterCancel.finished,
                    "cancel changed the completed batch state", failure)) {
        return false;
    }
    if (!statsEqualAll(fixture.pool.stats(), before, "cancel changed the pool counters",
                       failure)) {
        return false;
    }

    // 回调只触发一次。
    if (!expectTrue(counter.waitForCalls(1, rt::test_support::kCompletionWaitMs),
                    "the completion callback never fired", failure)) {
        return false;
    }
    if (!expectTrue(counter.count() == 1, "the completion callback fired more than once",
                    failure)) {
        return false;
    }

    // 收尾：不留活块。
    if (!expectOk(fixture.pool.release(block, kTask), "release the block", failure)) return false;
    return true;
}

// 7. stress_error_taxonomy（设计 §3.2 的分档表 / §6.2 用例表）：classify 是纯函数，
//    分类表逐条对拍——status == Completed → Ok（压过任何 errorCode）；status ≠
//    Completed 时 errorCode 2 → Timeout（可重试）、8 → OutOfMemory（可重试）、
//    11 → DeviceLost、0 与其余 → Internal（不可重试）。
bool runErrorTaxonomy(std::string& failure) {
    // MTLCommandBufferStatus：Completed=4、Error=5（与 E02 自测同口径）。
    constexpr std::int64_t kCompleted = 4;
    constexpr std::int64_t kNotCompleted = 5;

    // status ≠ Completed：逐个 errorCode 对拍。
    for (std::uint64_t errorCode = 0; errorCode <= 12; ++errorCode) {
        Status::Code expected = Status::Code::Internal;
        bool retryableExpected = false;
        if (errorCode == 2) {
            expected = Status::Code::Timeout;  // MTLCommandBufferErrorTimeout
            retryableExpected = true;
        } else if (errorCode == 8) {
            expected = Status::Code::OutOfMemory;  // MTLCommandBufferErrorOutOfMemory
            retryableExpected = true;
        } else if (errorCode == 11) {
            expected = Status::Code::DeviceLost;  // MTLCommandBufferErrorDeviceRemoved
        }
        const Status classified = rt::classify(kNotCompleted, errorCode);
        if (!expectStatus(classified, expected, "queue", "classify(status≠Completed)", failure)) {
            return false;
        }
        if (!expectTrue(classified.retryable() == retryableExpected,
                        "classify retryable flag disagrees with the table", failure)) {
            return false;
        }
    }
    // 未知码 → Internal、不可重试。
    const Status unknown = rt::classify(kNotCompleted, 999);
    if (!expectStatus(unknown, Status::Code::Internal, "queue",
                      "classify with an unknown error code", failure)) {
        return false;
    }
    if (!expectTrue(!unknown.retryable(), "an unknown error code was marked retryable", failure)) {
        return false;
    }

    // status == Completed：压过任何 errorCode → Ok、不可重试。
    const std::uint64_t okCodes[] = {2, 8, 11, 999};
    for (std::uint64_t errorCode : okCodes) {
        const Status classified = rt::classify(kCompleted, errorCode);
        if (!expectStatus(classified, Status::Code::Ok, "queue", "classify(status=Completed)",
                          failure)) {
            return false;
        }
        if (!expectTrue(!classified.retryable(), "the Ok row was marked retryable", failure)) {
            return false;
        }
    }
    return true;
}

}  // namespace cancel

// ---------------------------------------------------------------- E07.03 资源不足与总账
//
// 设计：docs/engine/design/E-stress.md（v2.2）§2.3（压力三：强制资源不足）、
// §3.1（计数字段与记账守恒）、§3.2（采样点与轮基线）、§4.1–§4.2（事件×对象
// 回收矩阵、三条总账）、§1.4（E06 gemm 适配函数）、§6.2（用例表）、§8（拆卡）。
//
// 本节由卡 E07.03 追加：.01 的 14 条与 .02 的 7 条用例的判定逻辑一字不改
// （.03 只按设计 §9 定案 3 把 .01 的变体下标公式从（轮 × 8 + 批序号）改成
// （轮 × 4 + 批序号）mod 16；16 个变体全部用到，参照文件不增不减）。
//
// 本节复用 E07.02 的 fixture / helper（同一文件、同一个匿名命名空间内）：
// cancel::CancelFixture（自带设备、池、队列、自旋核与快核）、cancel::allocBlock、
// cancel::expectOk / expectStatus / expectTrue、cancel::statsEqualAll、
// cancel::CompletionCounter、cancel::HookCleanup、cancel::fixtureReady。
//
// 判据只用计数与状态（设计 §3）：池的十个计数字段、批次状态、完成回调次数、
// 批次记录数；不做计时、不做 GPU 性能测量。
namespace ledger {

// 正常路径小批的块尺寸（快核写块内第 1、2 个字，4 KiB 足够）。
constexpr Bytes kLedgerBlockBytes = 4096;
// 正常路径的轮次数（判据：批次记录数不随轮次增长）。
constexpr int kLedgerRounds = 6;
// 多批同时在途的自旋批数（设计 §4.2 第 3 条：2–3 个）。
constexpr int kInFlightBatches = 2;

// 记账守恒（设计 §3.1）：allocCount − reuseHits == liveCount + idleCount + freeCount；
// inFlightCount ≤ liveCount。每个采样点都查。
bool checkConservation(const rt::BufferStats& stats, const char* where, std::string& failure) {
    if (stats.allocCount - stats.reuseHits !=
        stats.liveCount + stats.idleCount + stats.freeCount) {
        failure = std::string(where) + ": accounting does not balance (" +
                  std::to_string(stats.allocCount) + " − " + std::to_string(stats.reuseHits) +
                  " != " + std::to_string(stats.liveCount) + " + " +
                  std::to_string(stats.idleCount) + " + " + std::to_string(stats.freeCount) + ")";
        return false;
    }
    if (stats.inFlightCount > stats.liveCount) {
        failure = std::string(where) + ": in-flight count exceeds live count (" +
                  std::to_string(stats.inFlightCount) + " > " +
                  std::to_string(stats.liveCount) + ")";
        return false;
    }
    return true;
}

// 一页 = 池的对齐后块尺寸（E01 按 sysconf 取页大小；usableAlignment 是公开转发
// 接口）。块尺寸取一页 → 对齐后不变，配额与上限好算。
bool blockBytesFor(const rt::BufferPool& pool, Bytes& out, std::string& failure) {
    const Bytes align = pool.usableAlignment();
    if (align == 0) {
        failure = "usable alignment is 0";
        return false;
    }
    out = align;
    return true;
}

// 失败的 allocate 的五要素（contracts §1）：code、stage、task 可读、retryable 为真、
// 且不产生块 id。
bool checkOomStatus(const Status& failed, BufferId produced, const char* what,
                    std::string& failure) {
    if (!cancel::expectStatus(failed, Status::Code::OutOfMemory, "buffer", what, failure)) {
        return false;
    }
    if (!cancel::expectTrue(failed.retryable(), "the OutOfMemory status is not retryable",
                            failure)) {
        return false;
    }
    if (!cancel::expectTrue(failed.stage == "buffer", "the status stage field is not 'buffer'",
                            failure)) {
        return false;
    }
    if (!cancel::expectTrue(failed.task == std::string(kTask),
                            "the status task field is not the caller's task", failure)) {
        return false;
    }
    if (!cancel::expectTrue(produced == 0, "the failed allocate produced a buffer id", failure)) {
        return false;
    }
    return true;
}

// 1. stress_oom_quota（设计 §2.3 首选造法 + 判据①–④）：新建独立 BufferPool →
//    setQuotaBytes(3 块容量) → 连续 allocate 3 块（先不 release）→ 第 4 块必返
//    OutOfMemory（可重试、stage/task 可读）→ 失败那次 liveBytes/liveCount、
//    allocCount、reuseHits、peakBytes 全部不涨 → 之后正常 release 并清理。
bool runOomQuota(std::string& failure) {
    // 独立 fixture（本用例自带池，与别的用例互不干扰）。
    cancel::CancelFixture fixture;
    if (!cancel::fixtureReady(fixture, failure)) return false;

    Bytes blockBytes = 0;
    if (!blockBytesFor(fixture.pool, blockBytes, failure)) return false;
    if (!cancel::expectOk(fixture.pool.setQuotaBytes(3 * blockBytes), "setQuotaBytes", failure)) {
        return false;
    }

    std::vector<BufferId> blocks;
    for (int i = 0; i < 3; ++i) {
        BufferId id = 0;
        void* cpu = nullptr;
        Bytes bytes = 0;
        if (!cancel::allocBlock(fixture.pool, blockBytes, id, cpu, bytes, failure)) return false;
        blocks.push_back(id);
    }
    const rt::BufferStats before = fixture.pool.stats();
    if (!checkConservation(before, "after three allocations", failure)) return false;
    if (!cancel::expectTrue(before.liveCount == 3,
                            "the pool does not hold three live blocks", failure)) {
        return false;
    }

    // 第 4 块：必失败。
    BufferDesc desc;
    desc.bytes = blockBytes;
    desc.access = Access::ReadWrite;
    BufferId fourth = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    const Status failed = fixture.pool.allocate(desc, fourth, cpu, bytes, kTask);
    if (!checkOomStatus(failed, fourth, "the fourth allocate over the quota", failure)) return false;

    // 失败那次：十个字段逐字段不涨。
    const rt::BufferStats after = fixture.pool.stats();
    if (!cancel::statsEqualAll(after, before, "the failed allocate changed the pool counters",
                               failure)) {
        return false;
    }
    if (!checkConservation(after, "after the failed allocate", failure)) return false;

    // 收尾：正常 release → 三块回 idle 桶。
    for (BufferId id : blocks) {
        if (!cancel::expectOk(fixture.pool.release(id, kTask), "release a block", failure)) {
            return false;
        }
    }
    const rt::BufferStats cleaned = fixture.pool.stats();
    if (!cancel::expectTrue(cleaned.liveCount == 0 && cleaned.idleCount == 3,
                            "the released blocks did not go back to the idle bucket", failure)) {
        return false;
    }
    return checkConservation(cleaned, "after releasing the three blocks", failure);
}

// 2. stress_oom_maxlen（设计 §2.3 次选造法，独立 fixture、互相隔离）：请求
//    deviceMaxBufferLength()+1 字节 → 必返 OutOfMemory（可重试）；仅当设备上限
//    大于本轮块尺寸时启用（上限未知或不大于块尺寸时按设计不适用，打印原因）。
bool runOomMaxLen(std::string& failure) {
    // 独立 fixture（与配额用例是两个池，互不影响）。
    cancel::CancelFixture fixture;
    if (!cancel::fixtureReady(fixture, failure)) return false;

    Bytes blockBytes = 0;
    if (!blockBytesFor(fixture.pool, blockBytes, failure)) return false;
    const Bytes limit = rt::test_support_access::deviceMaxBufferLength(fixture.device);
    if (limit == 0 || limit <= blockBytes) {
        std::printf("note stress_oom_maxlen: device maxBufferLength=%llu is not above the "
                    "block size=%llu, the case does not apply\n",
                    static_cast<unsigned long long>(limit),
                    static_cast<unsigned long long>(blockBytes));
        return true;
    }

    BufferDesc desc;
    desc.bytes = limit + 1;
    desc.access = Access::ReadWrite;
    BufferId id = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    const Status failed = fixture.pool.allocate(desc, id, cpu, bytes, kTask);
    if (!checkOomStatus(failed, id, "an allocation above the device limit", failure)) return false;

    const rt::BufferStats stats = fixture.pool.stats();
    if (!cancel::expectTrue(stats.allocCount == 0 && stats.liveCount == 0 && stats.reuseHits == 0 &&
                                stats.peakBytes == 0 && stats.idleCount == 0,
                            "the rejected allocation changed the pool counters", failure)) {
        return false;
    }
    return checkConservation(stats, "after the over-limit allocate", failure);
}

// 3. stress_oom_quota_restore（设计 §2.3 判据③④）：失败后把配额调大 →
//    allocate 立即成功、liveCount 较失败那次 +1、reuseHits 不变；之后正常的
//    allocate / submit / wait / release 计数照常（失败未污染池）。
bool runOomQuotaRestore(std::string& failure) {
    cancel::CancelFixture fixture;
    if (!cancel::fixtureReady(fixture, failure)) return false;

    Bytes blockBytes = 0;
    if (!blockBytesFor(fixture.pool, blockBytes, failure)) return false;
    if (!cancel::expectOk(fixture.pool.setQuotaBytes(3 * blockBytes), "setQuotaBytes", failure)) {
        return false;
    }

    std::vector<BufferId> blocks;
    for (int i = 0; i < 3; ++i) {
        BufferId id = 0;
        void* cpu = nullptr;
        Bytes bytes = 0;
        if (!cancel::allocBlock(fixture.pool, blockBytes, id, cpu, bytes, failure)) return false;
        blocks.push_back(id);
    }
    const rt::BufferStats beforeFail = fixture.pool.stats();

    // 触发失败。
    BufferDesc desc;
    desc.bytes = blockBytes;
    desc.access = Access::ReadWrite;
    BufferId fourth = 0;
    void* cpu = nullptr;
    Bytes bytes = 0;
    const Status failed = fixture.pool.allocate(desc, fourth, cpu, bytes, kTask);
    if (!checkOomStatus(failed, fourth, "the fourth allocate over the quota", failure)) return false;
    const rt::BufferStats afterFail = fixture.pool.stats();
    if (!cancel::statsEqualAll(afterFail, beforeFail,
                               "the failed allocate changed the pool counters", failure)) {
        return false;
    }

    // 恢复配额（设计 §2.3 判据③：调大或新建池）。
    if (!cancel::expectOk(fixture.pool.setQuotaBytes(16 * blockBytes), "raise the quota",
                          failure)) {
        return false;
    }

    // allocate 立即成功、liveCount +1、reuseHits 不变。
    BufferId restored = 0;
    void* restoredCpu = nullptr;
    Bytes restoredBytes = 0;
    if (!cancel::allocBlock(fixture.pool, blockBytes, restored, restoredCpu, restoredBytes,
                            failure)) {
        return false;
    }
    blocks.push_back(restored);
    const rt::BufferStats afterRestore = fixture.pool.stats();
    if (!cancel::expectTrue(afterRestore.liveCount == afterFail.liveCount + 1,
                            "liveCount did not grow by exactly one after the quota was raised",
                            failure)) {
        return false;
    }
    if (!cancel::expectTrue(afterRestore.reuseHits == afterFail.reuseHits,
                            "reuseHits changed after the quota was raised", failure)) {
        return false;
    }
    if (!cancel::expectTrue(afterRestore.allocCount == afterFail.allocCount + 1,
                            "allocCount did not grow by exactly one after the quota was raised",
                            failure)) {
        return false;
    }
    if (!checkConservation(afterRestore, "after the restored allocate", failure)) return false;

    // 释放四块。
    for (BufferId id : blocks) {
        if (!cancel::expectOk(fixture.pool.release(id, kTask), "release a block", failure)) {
            return false;
        }
    }

    // 判据④：失败未污染池——正常一轮 allocate → submit → wait → forget → release。
    const std::size_t recordsBefore = rt::test_support_access::queueBatchCount(fixture.queues);
    BufferId normal = 0;
    void* normalCpu = nullptr;
    Bytes normalBytes = 0;
    if (!cancel::allocBlock(fixture.pool, blockBytes, normal, normalCpu, normalBytes, failure)) {
        return false;
    }
    std::vector<rt::KernelArgDesc> args{cancel::bufferArg(normal, Access::ReadWrite)};
    rt::BatchId batch = 0;
    const Status submitted = fixture.queues.submit(fixture.queue, args, fixture.quickKernel,
                                                  cancel::unitDispatch(), batch, kTask);
    if (!cancel::expectOk(submitted, "submit the batch after the failure", failure)) return false;
    rt::BatchInfo info;
    const Status waited =
        fixture.queues.wait(batch, rt::test_support::kCompletionWaitMs, info);
    if (!cancel::expectOk(waited, "wait the batch after the failure", failure)) return false;
    if (!cancel::expectTrue(info.finished, "the batch after the failure is not finished",
                            failure)) {
        return false;
    }
    fixture.queues.forget(batch, kTask);
    if (!cancel::expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) == recordsBefore,
                            "the batch record count grew after the failure", failure)) {
        return false;
    }
    const rt::BufferStats afterBatch = fixture.pool.stats();
    if (!cancel::expectTrue(afterBatch.inFlightCount == 0 && afterBatch.inFlightBytes == 0,
                            "the in-flight counters did not go back to zero after the failure",
                            failure)) {
        return false;
    }
    if (!cancel::expectOk(fixture.pool.release(normal, kTask), "release the block", failure)) {
        return false;
    }
    const rt::BufferStats finalStats = fixture.pool.stats();
    if (!cancel::expectTrue(finalStats.liveCount == 0, "the pool still holds a live block",
                            failure)) {
        return false;
    }
    return checkConservation(finalStats, "after the normal round", failure);
}

// 重复完成回调注入的记录（回调线程写、用例线程读 → 用原子量）。
struct DupInjection {
    rt::BufferPool* pool = nullptr;
    BufferId block = 0;
    std::atomic<rt::BatchId> batch{0};
    std::atomic<int> calls{0};       // 变换钩子被调次数
    std::atomic<int> notFound{0};    // 重复完成回调被判「无在途条目」
    std::atomic<int> unexpected{0};  // 其它结果（应为 0）
};

// 4. stress_ledger_accounting（设计 §4.2 三条总账，一条用例覆盖）：
//    a) 全字段 + 守恒式在每个采样点成立；
//    b) 回调计数 == 批数（E02 完成观察器只读计数）；
//    c) 重复完成回调注入：计数与状态不变（E02 failed_completion_reclaims 先例）；
//    d) forget 时序：正常路径 wait 成功后 forget；在途 forget 返 InvalidArgument、
//       记录留表；queueBatchCount 不随轮次增长；
//    e) 多批同时在途时的分配：2 个自旋批同时在途（各自绑定自己的块）→
//       allocate 同尺寸拿不到任何在途块（reuseHits 不增）→ 全部 release 并等真实
//       完成 → 再 allocate 同尺寸命中复用（reuseHits + 1）→ 计数回基线；
//    f) 析构总账：析构前断言全部已 release 且 inFlightCount == 0（此时
//       allocCount − reuseHits == idleCount、liveCount == 0）。
bool runLedgerAccounting(std::string& failure) {
    // 声明顺序：counter 先于 fixture → 析构逆序下 counter 比队列活得久
    // （完成回调在锁外调观察器，队列析构返回不蕴含钩子已调完）。
    cancel::CompletionCounter counter;
    cancel::CancelFixture fixture;
    cancel::HookCleanup cleanup{fixture.queues};
    if (!cancel::fixtureReady(fixture, failure)) return false;

    rt::test_support_access::setQueueCompletionObserver(
        fixture.queues, [&counter](rt::BatchId id, const rt::Completion& completion) {
            counter.onDone(id, completion);
        });

    const std::size_t recordsBefore = rt::test_support_access::queueBatchCount(fixture.queues);
    std::size_t expectedCallbacks = 0;

    // ---- 段 a / b / d：正常路径的轮（wait 成功后 forget；记录数不随轮次增长） ----
    for (int round = 0; round < kLedgerRounds; ++round) {
        BufferId block = 0;
        void* cpu = nullptr;
        Bytes bytes = 0;
        if (!cancel::allocBlock(fixture.pool, kLedgerBlockBytes, block, cpu, bytes, failure)) {
            return false;
        }
        std::vector<rt::KernelArgDesc> args{cancel::bufferArg(block, Access::ReadWrite)};
        rt::BatchId batch = 0;
        const Status submitted = fixture.queues.submit(fixture.queue, args, fixture.quickKernel,
                                                      cancel::unitDispatch(), batch, kTask);
        if (!cancel::expectOk(submitted, "submit the round batch", failure)) return false;
        ++expectedCallbacks;

        rt::BatchInfo info;
        const Status waited =
            fixture.queues.wait(batch, rt::test_support::kCompletionWaitMs, info);
        if (!cancel::expectOk(waited, "wait the round batch", failure)) return false;
        if (!cancel::expectTrue(info.finished, "the round batch is not finished", failure)) {
            return false;
        }
        const rt::BufferStats afterComplete = fixture.pool.stats();
        if (!cancel::expectTrue(afterComplete.inFlightCount == 0,
                                "the in-flight count is not zero after the round completed",
                                failure)) {
            return false;
        }
        if (!checkConservation(afterComplete, "after the round completion", failure)) return false;

        // 正常路径：wait 成功后 forget → 批次记录数回到基线。
        fixture.queues.forget(batch, kTask);
        if (!cancel::expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) ==
                                    recordsBefore,
                                "the batch record count grew across rounds", failure)) {
            return false;
        }
        if (!cancel::expectOk(fixture.pool.release(block, kTask), "release the round block",
                              failure)) {
            return false;
        }
        const rt::BufferStats afterRelease = fixture.pool.stats();
        if (!cancel::expectTrue(afterRelease.liveCount == 0, "the round left a live block",
                                failure)) {
            return false;
        }
        if (!checkConservation(afterRelease, "after the round release", failure)) return false;
    }

    // ---- 段 e：多批同时在途（2 个自旋批，各自绑定自己的块，不 wait） ----
    std::vector<BufferId> inflightBlocks;
    std::vector<rt::BatchId> inflightBatches;
    std::vector<Bytes> inflightBlockBytes;
    for (int i = 0; i < kInFlightBatches; ++i) {
        BufferId block = 0;
        void* cpu = nullptr;
        Bytes bytes = 0;
        if (!cancel::allocBlock(fixture.pool, cancel::kSpinBlockBytes, block, cpu, bytes,
                                failure)) {
            return false;
        }
        inflightBlocks.push_back(block);
        inflightBlockBytes.push_back(bytes);
        std::vector<rt::KernelArgDesc> args{cancel::bufferArg(block, Access::ReadWrite)};
        rt::BatchId batch = 0;
        const Status submitted = fixture.queues.submit(fixture.queue, args, fixture.spinKernel,
                                                      cancel::unitDispatch(), batch, kTask);
        if (!cancel::expectOk(submitted, "submit an in-flight spin batch", failure)) return false;
        ++expectedCallbacks;
        inflightBatches.push_back(batch);
    }
    const rt::BufferStats inflight = fixture.pool.stats();
    if (!cancel::expectTrue(inflight.inFlightCount == kInFlightBatches,
                            "the in-flight count is not the number of submitted batches", failure)) {
        return false;
    }
    Bytes inflightBytesTotal = 0;
    for (Bytes b : inflightBlockBytes) inflightBytesTotal += b;
    if (!cancel::expectTrue(inflight.inFlightBytes == inflightBytesTotal,
                            "the in-flight byte total is not the sum of the in-flight blocks' "
                            "aligned bytes",
                            failure)) {
        return false;
    }
    if (!checkConservation(inflight, "with two batches in flight", failure)) return false;

    // ---- 段 d：在途 forget 返 InvalidArgument、记录留表 ----
    const Status forgotten = fixture.queues.forget(inflightBatches[0], kTask);
    if (!cancel::expectStatus(forgotten, Status::Code::InvalidArgument, "queue",
                              "forget an in-flight batch", failure)) {
        return false;
    }
    if (!cancel::expectTrue(forgotten.object == inflightBatches[0],
                            "the forget status object is not the batch id", failure)) {
        return false;
    }
    if (!cancel::expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) ==
                                recordsBefore + kInFlightBatches,
                            "the in-flight forget dropped the batch record", failure)) {
        return false;
    }
    rt::BatchInfo stillThere;
    if (!cancel::expectOk(fixture.queues.batchInfo(inflightBatches[0], stillThere),
                          "batchInfo for the in-flight batch after forget", failure)) {
        return false;
    }

    // ---- 段 e：无在途块外发（设计 §4.2 第 3 条）----
    const std::uint64_t reuseBefore = inflight.reuseHits;
    BufferId probe = 0;
    void* probeCpu = nullptr;
    Bytes probeBytes = 0;
    if (!cancel::allocBlock(fixture.pool, cancel::kSpinBlockBytes, probe, probeCpu, probeBytes,
                            failure)) {
        return false;
    }
    for (BufferId id : inflightBlocks) {
        if (!cancel::expectTrue(probe != id, "the same-size allocate returned an in-flight block",
                                failure)) {
            return false;
        }
    }
    if (!cancel::expectTrue(fixture.pool.stats().reuseHits == reuseBefore,
                            "reuseHits grew while blocks were in flight", failure)) {
        return false;
    }
    if (!checkConservation(fixture.pool.stats(), "after the probe allocate", failure)) {
        return false;
    }

    // 等真实完成（自旋批：等待上限取公开常量 kCompletionWaitMs，不写等待字面量）。
    for (std::size_t i = 0; i < inflightBatches.size(); ++i) {
        rt::BatchInfo info;
        const Status waited =
            fixture.queues.wait(inflightBatches[i], rt::test_support::kCompletionWaitMs, info);
        if (!cancel::expectOk(waited, "wait the in-flight spin batch", failure)) return false;
        if (!cancel::expectTrue(info.finished, "the in-flight spin batch is not finished",
                                failure)) {
            return false;
        }
        fixture.queues.forget(inflightBatches[i], kTask);
        // 还没 forget 的在途批仍占着记录（记录数 = 基线 + 还在册的批数）。
        if (!cancel::expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) ==
                                    recordsBefore + (kInFlightBatches - i - 1),
                                "the batch record count is not the number of batches still on record",
                                failure)) {
            return false;
        }
        const rt::BufferStats stats = fixture.pool.stats();
        if (!cancel::expectTrue(stats.inFlightCount == kInFlightBatches - i - 1,
                                "the in-flight count is not the number of batches still running",
                                failure)) {
            return false;
        }
        if (!checkConservation(stats, "after an in-flight batch completed", failure)) return false;
    }
    // 全部 forget 完 → 记录数回到基线（不随轮次增长）。
    if (!cancel::expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) == recordsBefore,
                            "the batch record count grew after the in-flight rounds", failure)) {
        return false;
    }

    // 全部 release → 块回 idle 桶 → 再 allocate 同尺寸命中复用（reuseHits + 1）。
    for (BufferId id : inflightBlocks) {
        if (!cancel::expectOk(fixture.pool.release(id, kTask), "release an in-flight block",
                              failure)) {
            return false;
        }
    }
    if (!cancel::expectOk(fixture.pool.release(probe, kTask), "release the probe block", failure)) {
        return false;
    }
    const std::uint64_t reuseBeforeReuse = fixture.pool.stats().reuseHits;
    BufferId again = 0;
    void* againCpu = nullptr;
    Bytes againBytes = 0;
    if (!cancel::allocBlock(fixture.pool, cancel::kSpinBlockBytes, again, againCpu, againBytes,
                            failure)) {
        return false;
    }
    if (!cancel::expectTrue(fixture.pool.stats().reuseHits == reuseBeforeReuse + 1,
                            "the same-size allocate did not hit the reuse bucket exactly once",
                            failure)) {
        return false;
    }
    if (!cancel::expectOk(fixture.pool.release(again, kTask), "release the reused block", failure)) {
        return false;
    }

    // ---- 段 c：重复完成回调注入（设计 §4.2 第 1 条）----
    // 完成变换钩子（E02 §3.5）：把真实完成换成合成的失败完成（E02
    // failed_completion_reclaims 先例：completed=false、rawStatus=11、
    // errorCode=11），并对同一批再合成一次完成回调的「块回收」步骤
    // （test_support_access::bufferOnLastComplete：重复条目不存在 → NotFound、
    // 计数不变）。用自旋批：回调在 submit 返回之后才到，钩子里读得到批号。
    DupInjection injection;
    injection.pool = &fixture.pool;
    BufferId dupBlock = 0;
    void* dupCpu = nullptr;
    Bytes dupBytes = 0;
    if (!cancel::allocBlock(fixture.pool, cancel::kSpinBlockBytes, dupBlock, dupCpu, dupBytes,
                            failure)) {
        return false;
    }
    injection.block = dupBlock;
    rt::test_support_access::setQueueCompletionTransform(
        fixture.queues, [&injection](const rt::Completion&) {
            rt::Completion synthetic;
            synthetic.completed = false;
            synthetic.rawStatus = 11;  // MTLCommandBufferStatus Error
            synthetic.errorCode = 11;  // DeviceRemoved
            injection.calls.fetch_add(1);
            const rt::BatchId id = injection.batch.load();
            if (id == 0 || injection.pool == nullptr) {
                injection.unexpected.fetch_add(1);
                return synthetic;
            }
            // 重复完成回调：再走一次「块回收」（条目已不存在 → NotFound、计数不变）。
            const Status again = rt::test_support_access::bufferOnLastComplete(
                *injection.pool, injection.block, id, kTask);
            if (again.code == rt::Status::Code::NotFound) {
                injection.notFound.fetch_add(1);
            } else {
                injection.unexpected.fetch_add(1);
            }
            return synthetic;
        });

    std::vector<rt::KernelArgDesc> dupArgs{cancel::bufferArg(dupBlock, Access::ReadWrite)};
    rt::BatchId dupBatch = 0;
    const Status dupSubmitted = fixture.queues.submit(fixture.queue, dupArgs, fixture.spinKernel,
                                                       cancel::unitDispatch(), dupBatch, kTask);
    if (!cancel::expectOk(dupSubmitted, "submit the duplicated-completion batch", failure)) {
        return false;
    }
    ++expectedCallbacks;
    injection.batch.store(dupBatch);

    rt::BatchInfo dupInfo;
    const Status dupWaited =
        fixture.queues.wait(dupBatch, rt::test_support::kCompletionWaitMs, dupInfo);
    if (!cancel::expectStatus(dupWaited, Status::Code::DeviceLost, "queue",
                              "wait the batch whose completion was synthesised", failure)) {
        return false;
    }
    if (!cancel::expectTrue(dupInfo.finished && dupInfo.state == rt::BatchState::Failed,
                            "the synthesised failure did not finish the batch Failed", failure)) {
        return false;
    }
    if (!cancel::expectTrue(injection.calls.load() == 1,
                            "the completion transform hook did not run exactly once", failure)) {
        return false;
    }
    if (!cancel::expectTrue(injection.notFound.load() == 1 && injection.unexpected.load() == 0,
                            "the duplicated completion callback was not rejected as a duplicate",
                            failure)) {
        return false;
    }

    // 重复完成回调不改计数、不改状态：再注入一次（从用例线程），逐字段比对。
    const rt::BufferStats afterComplete = fixture.pool.stats();
    const Status dupAgain = rt::test_support_access::bufferOnLastComplete(fixture.pool, dupBlock,
                                                                          dupBatch, kTask);
    if (!cancel::expectStatus(dupAgain, Status::Code::NotFound, "buffer",
                              "a duplicated completion callback for the same batch", failure)) {
        return false;
    }
    const rt::BufferStats afterDuplicate = fixture.pool.stats();
    if (!cancel::statsEqualAll(afterDuplicate, afterComplete,
                               "the duplicated completion callback changed the pool counters",
                               failure)) {
        return false;
    }
    rt::BatchInfo afterDup;
    if (!cancel::expectOk(fixture.queues.batchInfo(dupBatch, afterDup),
                          "batchInfo after the duplicated callback", failure)) {
        return false;
    }
    if (!cancel::expectTrue(afterDup.state == rt::BatchState::Failed && afterDup.finished,
                            "the duplicated completion callback changed the batch state", failure)) {
        return false;
    }
    rt::BatchInfo dupInfo2;
    const Status dupWaited2 =
        fixture.queues.wait(dupBatch, rt::test_support::kCompletionWaitMs, dupInfo2);
    if (!cancel::expectStatus(dupWaited2, Status::Code::DeviceLost, "queue",
                              "wait the failed batch again after the duplicated callback",
                              failure)) {
        return false;
    }
    fixture.queues.forget(dupBatch, kTask);
    if (!cancel::expectTrue(rt::test_support_access::queueBatchCount(fixture.queues) == recordsBefore,
                            "the batch record count grew after the duplicated callback", failure)) {
        return false;
    }
    if (!cancel::expectOk(fixture.pool.release(dupBlock, kTask), "release the duplicated block",
                          failure)) {
        return false;
    }

    // ---- 段 b：回调计数 == 批数 ----
    if (!cancel::expectTrue(
            counter.waitForCalls(expectedCallbacks, rt::test_support::kCompletionWaitMs),
            "the completion callbacks did not all arrive", failure)) {
        return false;
    }
    if (!cancel::expectTrue(counter.count() == expectedCallbacks,
                            "the completion callback count does not match the batch count",
                            failure)) {
        return false;
    }
    if (!cancel::expectTrue(counter.distinctCount() == expectedCallbacks,
                            "some batch got more than one completion callback", failure)) {
        return false;
    }

    // ---- 段 f：析构总账 ----
    // 析构前：全部块已 release、无在途引用 → allocCount − reuseHits == idleCount、
    // liveCount == 0。「析构后 freeCount == allocCount − reuseHits」这条判据在公开
    // API 下拿不到（池析构后没有 stats 入口），用上面的等价判据代替（见证据）。
    const rt::BufferStats finalStats = fixture.pool.stats();
    if (!cancel::expectTrue(finalStats.inFlightCount == 0 && finalStats.inFlightBytes == 0,
                            "the pool still holds in-flight references before destruction",
                            failure)) {
        return false;
    }
    if (!cancel::expectTrue(finalStats.liveCount == 0 && finalStats.liveBytes == 0,
                            "the pool still holds live blocks before destruction", failure)) {
        return false;
    }
    if (!cancel::expectTrue(finalStats.allocCount - finalStats.reuseHits == finalStats.idleCount,
                            "the idle bucket does not hold every block the pool ever created",
                            failure)) {
        return false;
    }
    if (!cancel::expectTrue(finalStats.freeCount == 0,
                            "the pool reports freed blocks before destruction", failure)) {
        return false;
    }
    return checkConservation(finalStats, "before destruction", failure);
}

// E06 gemm 适配用例（设计 §1.4 / 定案②：必跑）：读一个小的 fam1 参照 → 按 E06 的
// 口径装 W / x / y → 调 rt::gemm_<fmt> → 输出对参照相等（E06 冻结容差）→ 每批后
// inFlightCount == 0、守恒式成立 → 轮基线不回退。
bool runGemmAdapter(const std::string& kernel, const std::string& expectationName,
                    const std::string& e06Directory, std::string& failure) {
    e06test::E06Expectation expected;
    std::string error;
    if (!e06test::loadE06Expectation(e06Directory, expectationName, expected, error)) {
        failure = error;
        return false;
    }
    if (expected.kernel != kernel) {
        failure = "expectation file kernel '" + expected.kernel + "' != '" + kernel + "'";
        return false;
    }

    Fixture fixture;
    if (!fixture.device.available()) {
        failure = "device unavailable";
        return false;
    }

    rt::BufferStats roundBaseline;
    bool haveBaseline = false;
    for (int round = 0; round < 2; ++round) {
        BufferId w = 0;
        BufferId x = 0;
        BufferId y = 0;
        float* xHost = nullptr;
        float* yHost = nullptr;
        if (!e06test::fillE06Buffers(fixture.device, fixture.pool, expected, e06test::E06Tail::Both,
                                     w, x, y, error, xHost, yHost)) {
            failure = error;
            return false;
        }

        std::uint64_t weightBytesRead = 0xDEADBEEFDEADBEEFull;
        const Status status = e06test::callGemm(expected.kernel, fixture.cache, fixture.queues, w,
                                                x, y, expected.n, expected.rows, expected.tokens,
                                                &weightBytesRead, kTask);
        if (status.code != Status::Code::Ok) {
            failure = "gemm entry returned non-Ok: " + statusText(status);
            fixture.pool.release(y, kTask);
            fixture.pool.release(x, kTask);
            fixture.pool.release(w, kTask);
            return false;
        }
        if (status.task != std::string(kTask)) {
            failure = "expected task=" + std::string(kTask) + ", got " + status.task;
            fixture.pool.release(y, kTask);
            fixture.pool.release(x, kTask);
            fixture.pool.release(w, kTask);
            return false;
        }
        const std::uint64_t wantRead =
            e06test::e06ExpectedRead(expected.weightBytesRead, expected.kernel, expected.n,
                                     expected.rows);
        if (weightBytesRead != wantRead) {
            failure = "weightBytesRead=" + std::to_string(weightBytesRead) + ", expected " +
                      std::to_string(wantRead);
            fixture.pool.release(y, kTask);
            fixture.pool.release(x, kTask);
            fixture.pool.release(w, kTask);
            return false;
        }

        const std::size_t yCount = static_cast<std::size_t>(expected.tokens) *
                                   static_cast<std::size_t>(expected.rows);
        if (!e06test::compareE06Numeric(yHost, yCount, expected, error)) {
            failure = error;
            fixture.pool.release(y, kTask);
            fixture.pool.release(x, kTask);
            fixture.pool.release(w, kTask);
            return false;
        }
        const std::size_t xCount = static_cast<std::size_t>(expected.tokens) *
                                   static_cast<std::size_t>(expected.n);
        if (!e06test::checkE06Sentinels(xHost, xCount + e06test::kE06SentinelFloats, yHost,
                                        yCount + e06test::kE06SentinelFloats,
                                        e06test::E06Tail::Both, error)) {
            failure = error;
            fixture.pool.release(y, kTask);
            fixture.pool.release(x, kTask);
            fixture.pool.release(w, kTask);
            return false;
        }

        // 每批后在途归零、守恒式成立。
        const rt::BufferStats stats = fixture.pool.stats();
        if (!cancel::expectTrue(stats.inFlightCount == 0 && stats.inFlightBytes == 0,
                                "the in-flight counters are not zero after a completed gemm batch",
                                failure)) {
            fixture.pool.release(y, kTask);
            fixture.pool.release(x, kTask);
            fixture.pool.release(w, kTask);
            return false;
        }
        if (!checkConservation(stats, "after a completed gemm batch", failure)) {
            fixture.pool.release(y, kTask);
            fixture.pool.release(x, kTask);
            fixture.pool.release(w, kTask);
            return false;
        }

        fixture.pool.release(y, kTask);
        fixture.pool.release(x, kTask);
        fixture.pool.release(w, kTask);

        // 轮基线不回退：第 2 轮末与第 1 轮末的非累计字段相等。
        const rt::BufferStats afterRelease = fixture.pool.stats();
        if (!cancel::expectTrue(afterRelease.liveCount == 0, "the round left a live block",
                                failure)) {
            return false;
        }
        if (!checkConservation(afterRelease, "after releasing the gemm buffers", failure)) {
            return false;
        }
        if (!haveBaseline) {
            roundBaseline = afterRelease;
            haveBaseline = true;
        } else {
            if (!cancel::expectTrue(afterRelease.idleCount == roundBaseline.idleCount &&
                                        afterRelease.idleBytes == roundBaseline.idleBytes &&
                                        afterRelease.peakBytes == roundBaseline.peakBytes,
                                    "the gemm round baseline regressed", failure)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace ledger

struct Case {
    std::string name;
    std::function<bool(std::string&)> run;
};

std::vector<Case> buildCases(const std::string& directory, const std::string& e06Directory) {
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
    // 用例 15–21：取消含在途（卡 E07.02；设计 §2.2、§4.1–§4.2、§5、§6.2）。
    cases.push_back(Case{"stress_cancel_inflight_no_early_reclaim",
                         [](std::string& failure) {
                             return cancel::runCancelInflightNoEarlyReclaim(failure);
                         }});
    cases.push_back(Case{"stress_cancel_sticky", [](std::string& failure) {
                             return cancel::runCancelSticky(failure);
                         }});
    cases.push_back(Case{"stress_cancel_then_rebind", [](std::string& failure) {
                             return cancel::runCancelThenRebind(failure);
                         }});
    cases.push_back(Case{"stress_cancel_with_failure", [](std::string& failure) {
                             return cancel::runCancelWithFailure(failure);
                         }});
    cases.push_back(Case{"stress_wait_timeout_then_cancel", [](std::string& failure) {
                             return cancel::runWaitTimeoutThenCancel(failure);
                         }});
    cases.push_back(Case{"stress_cancel_completed_is_noop", [](std::string& failure) {
                             return cancel::runCancelCompletedIsNoop(failure);
                         }});
    cases.push_back(Case{"stress_error_taxonomy", [](std::string& failure) {
                             return cancel::runErrorTaxonomy(failure);
                         }});
    // 用例 22–30：资源不足与回收总账（卡 E07.03；设计 §2.3、§4.2、§1.4、§6.2）。
    cases.push_back(Case{"stress_oom_quota", [](std::string& failure) {
                             return ledger::runOomQuota(failure);
                         }});
    cases.push_back(Case{"stress_oom_maxlen", [](std::string& failure) {
                             return ledger::runOomMaxLen(failure);
                         }});
    cases.push_back(Case{"stress_oom_quota_restore", [](std::string& failure) {
                             return ledger::runOomQuotaRestore(failure);
                         }});
    cases.push_back(Case{"stress_ledger_accounting", [](std::string& failure) {
                             return ledger::runLedgerAccounting(failure);
                         }});
    // 五条 gemm 适配用例（设计 §1.4 / 定案②：必跑）。参照取 E06 的小 fam1：
    // f32 / bf16 / q8_0 / iq4_nl 用 n31，q4_k 用 n255（Q4_K 的块是 256 元素）。
    const struct {
        const char* kernel;
        const char* name;
        const char* expectation;
    } kGemmAdapters[] = {
        {"gemm_f32", "stress_gemm_adapter_f32", "fam1_f32_n31_r1_t1"},
        {"gemm_bf16", "stress_gemm_adapter_bf16", "fam1_bf16_n31_r1_t1"},
        {"gemm_q8_0", "stress_gemm_adapter_q8_0", "fam1_q8_0_n31_r1_t1"},
        {"gemm_iq4_nl", "stress_gemm_adapter_iq4_nl", "fam1_iq4_nl_n31_r1_t1"},
        {"gemm_q4_k", "stress_gemm_adapter_q4_k", "fam1_q4_k_n255_r1_t1"},
    };
    for (const auto& adapter : kGemmAdapters) {
        const std::string kernel = adapter.kernel;
        const std::string name = adapter.name;
        const std::string expectation = adapter.expectation;
        cases.push_back(Case{name, [e06Directory, kernel, expectation](std::string& failure) {
                             return ledger::runGemmAdapter(kernel, expectation, e06Directory, failure);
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
    // E06 的期望目录从 argv[1] 推（tests/runtime/e07/expected → tests/runtime/e06/
    // expected）：gemm 适配用例复用 E06 的小 fam1 参照与冻结容差（设计 §1.4）。
    const std::string e06Directory = directory + "/../../e06/expected";

    const std::vector<Case> cases = buildCases(directory, e06Directory);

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
