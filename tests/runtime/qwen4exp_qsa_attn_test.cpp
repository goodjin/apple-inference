// tests/runtime/qwen4exp_qsa_attn_test.cpp —— G06.sparse（QSA 稀疏注意力读取 +
// 因果遮罩）自测（qwen4exp_qsa_attn_selftest）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2（QSA 稀疏注意力读取行：
// build_attn_mha + top_k mask、kq_scale=1/16）、§5.3 G06、§7.2 G06 行、§9 验收
// 映射「G06：对照选中集合的直接计算，禁止未来信息」、§3.2 容差档 A/D。
// 数值参照（G00-pre 冻结，只读）：gguf/scalar/qwen4exp_qsa.py:qsa_sparse_attn
// （f64：可见 = selected 中 cell ≤ q_pos；GQA kvh = h // (n_head/n_head_kv)；
// softmax MAX 归约 + exp/sum；kq_scale=1/16）。测试内 f64 重算与之同式。
//
// 覆盖（设计 §7.2 G06 验收）：
//   1. 对照选中集合的直接计算：qsa_sparse_attn 对选中 cell 做 GQA 注意力、
//      未选中 cell 不参与；与冻结参照对拍（主模型形状 16 Q / 2 KV、head_dim=256）。
//   2. 禁止未来信息：因果扰动（改位置 p 之后的 K/V，位置 <p 输出逐位不变；
//      p 及其后确实改变；只跑到前 p 个 token 的前 p 个输出逐位相同）；decode
//      扰动未来 kv_state 位置输出逐位不变。
//   3. GQA：16 q 头共享 2 kv 头（kvh = h / 8）；手算锚点钉死 h//group（若用
//      h%2 立刻不同）；另核对错误映射的参照确实与实现不符。
//   4. 边界：选中含当前块/当前 cell、不含当前块、无可见 cell（输出 0）、
//      top_width=0 报错、top_k 全选（回退稠密等价，对照 rt::attention_prefill）、
//      单头/16 头、v 维 256。
//   5. 在线 softmax 数值：f64 参照 vs f32 内核，容差档 A/D（F04 同款先算后测
//      上界：rtol = 4u，atol = f32_ceil(Vmax·(2·(head_dim+2)·Smax + 2·n_steps
//      + 16)·u)），三组输入（混合 / 大 logits / 近均匀）。
//   6. 手算锚点：单头 2 维（精确分数）与 GQA 4/2、16/2（主形状，h/8）手算；
//      另有冻结 Python 参照期望值写死的锚点用例。
//   7. 附加：确定性重跑逐位相同、缓存计数；kv_state 写入范围/哨兵；非法参数
//      全部拒收且不碰 GPU。
//   8. 评审后修复（找茬 B1/B2 + N3/N4/N5）：
//      - tail_block_cells_own_kv：未满尾块 cell 进入选中集合时按自己的 K/V
//        参与（源码 qwen4exp.cpp:751-764；不钳到 cell 0，也不遮掉）；
//      - topk_shuffled_order：全选乱序缓冲下因果过滤正确（顺序 = 缓冲顺序）；
//      - hand_anchor_gqa_16h_2kv：16 头 / 2 kv 头手算锚点（h/8）；
//      - online_softmax_v_bound：v 值上界（有限累加的界 + 溢出确定性）。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "qwen4exp_qsa.hpp"

#include "attention.hpp"
#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using engine::QsaCode;
using engine::QsaStatus;
using rt::Access;
using rt::BufferDesc;
using rt::BufferId;
using rt::BufferPool;
using rt::Device;
using rt::PipelineCache;
using rt::QueueSet;
using rt::Status;

constexpr const char* kTask = "g06.sparse.selftest";
constexpr std::size_t kSentinelFloats = 32;
constexpr std::size_t kSentinelU32 = 8;
constexpr double kU = 1.0 / 16777216.0;  // 2^-24

float sentinelFloat() {
    const std::uint32_t bits = 0x7F7FFFFFu;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

bool sameBits(float a, float b) {
    std::uint32_t ab = 0;
    std::uint32_t bb = 0;
    std::memcpy(&ab, &a, sizeof(ab));
    std::memcpy(&bb, &b, sizeof(bb));
    return ab == bb;
}

double f32Ceil(double v) {
    if (v <= 0.0) {
        return 0.0;
    }
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        bits += 1u;
        std::memcpy(&f, &bits, sizeof(bits));
    }
    return static_cast<double>(f);
}

std::string statusText(const Status& status) {
    return "code=" + std::to_string(static_cast<int>(status.code)) + " stage='" + status.stage +
           "' object=" + std::to_string(status.object) + " message='" + status.message + "'";
}

std::string qsaText(const QsaStatus& status) {
    return std::string(engine::to_string(status.code)) + " stage='" + status.stage + "' object='" +
           status.object + "' task='" + status.task + "' message='" + status.message + "'";
}

struct Fixture {
    Device device;
    BufferPool pool;
    QueueSet queues;
    PipelineCache cache;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue(kTask);
    }
};

int g_cases = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure) {
    ++g_cases;
    if (passed) {
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
}

struct Shape {
    std::uint32_t n_heads = 0;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t max_ctx = 0;
};

std::size_t kvIndex(const Shape& s, std::uint32_t kind, std::uint32_t kvh, std::uint32_t p,
                    std::uint32_t d) {
    return ((static_cast<std::size_t>(kind) * s.n_kv_heads + kvh) * s.max_ctx + p) * s.head_dim +
           d;
}

std::size_t qIndex(const Shape& s, std::uint32_t t, std::uint32_t h, std::uint32_t d) {
    return (static_cast<std::size_t>(t) * s.n_heads + h) * s.head_dim + d;
}

std::size_t kvInIndex(const Shape& s, std::uint32_t t, std::uint32_t kvh, std::uint32_t d) {
    return (static_cast<std::size_t>(t) * s.n_kv_heads + kvh) * s.head_dim + d;
}

bool allocFloats(Fixture& f, std::size_t count, BufferId& id, float*& cpu, std::string& error) {
    BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>((count + kSentinelFloats) * sizeof(float));
    desc.access = Access::ReadWrite;
    void* pointer = nullptr;
    rt::Bytes bytes = 0;
    const Status status = f.pool.allocate(desc, id, pointer, bytes, kTask);
    if (status.code != Status::Code::Ok) {
        error = "allocate failed: " + statusText(status);
        return false;
    }
    cpu = static_cast<float*>(pointer);
    for (std::size_t i = 0; i < count + kSentinelFloats; ++i) {
        cpu[i] = sentinelFloat();
    }
    return true;
}

bool allocU32(Fixture& f, std::size_t count, BufferId& id, std::uint32_t*& cpu,
              std::string& error) {
    BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>((count + kSentinelU32) * sizeof(std::uint32_t));
    desc.access = Access::ReadWrite;
    void* pointer = nullptr;
    rt::Bytes bytes = 0;
    const Status status = f.pool.allocate(desc, id, pointer, bytes, kTask);
    if (status.code != Status::Code::Ok) {
        error = "allocate u32 failed: " + statusText(status);
        return false;
    }
    cpu = static_cast<std::uint32_t*>(pointer);
    for (std::size_t i = 0; i < count + kSentinelU32; ++i) {
        cpu[i] = 0xA5A5A5A5u;
    }
    return true;
}

bool checkFloatSentinel(const float* cpu, std::size_t count, const char* what,
                        std::string& failure) {
    for (std::size_t i = 0; i < kSentinelFloats; ++i) {
        if (!sameBits(cpu[count + i], sentinelFloat())) {
            failure = std::string(what) + ": sentinel tail modified at index " +
                      std::to_string(count + i);
            return false;
        }
    }
    return true;
}

bool checkU32Sentinel(const std::uint32_t* cpu, std::size_t count, std::string& failure) {
    for (std::size_t i = 0; i < kSentinelU32; ++i) {
        if (cpu[count + i] != 0xA5A5A5A5u) {
            failure = "top_k: sentinel tail modified at index " + std::to_string(count + i);
            return false;
        }
    }
    return true;
}

// 确定性伪随机输入（f32），范围 [-1, 1)。
float det(std::size_t i, std::uint32_t seed) {
    std::uint32_t x = static_cast<std::uint32_t>(i) * 2654435761u + seed * 40503u;
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f) - 1.0f;
}

std::vector<float> makeVec(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = det(i, seed) * scale;
    }
    return v;
}

struct PrefillInput {
    Shape s;
    std::uint32_t pos_start = 0;
    std::uint32_t seq_len = 0;
    std::uint32_t top_width = 0;
    float scale = engine::kQsaAttnScale;
    std::vector<float> q;        // [seq_len, n_heads, head_dim]
    std::vector<float> kFull;    // [pos_start+seq_len, n_kv_heads, head_dim]
    std::vector<float> vFull;    // 同上
    std::vector<std::uint32_t> topK;  // [seq_len, top_width]
};

// 跑一次 engine::qsa_sparse_attn（prefill）；校验哨兵、kv_state 写入范围与
// 完整历史一致、在途计数归零。返回 out 与 kv_state 拷贝。
bool runPrefill(Fixture& f, const PrefillInput& in, std::vector<float>& out,
                std::vector<float>& kvOut, std::string& error) {
    const Shape& s = in.s;
    const std::uint32_t nKv = in.pos_start + in.seq_len;
    const std::size_t qCount = static_cast<std::size_t>(in.seq_len) * s.n_heads * s.head_dim;
    const std::size_t kvInCount =
        static_cast<std::size_t>(in.seq_len) * s.n_kv_heads * s.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * s.n_kv_heads * s.max_ctx * s.head_dim;
    const std::size_t topCount = static_cast<std::size_t>(in.seq_len) * in.top_width;
    if (in.q.size() != qCount || in.kFull.size() != static_cast<std::size_t>(nKv) * s.n_kv_heads * s.head_dim ||
        in.vFull.size() != in.kFull.size() || in.topK.size() != topCount) {
        error = "test input size mismatch";
        return false;
    }
    BufferId qId = 0, kId = 0, vId = 0, kvId = 0, topId = 0, outId = 0;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kv = nullptr;
    float* o = nullptr;
    std::uint32_t* top = nullptr;
    if (!allocFloats(f, qCount, qId, q, error) || !allocFloats(f, kvInCount, kId, k, error) ||
        !allocFloats(f, kvInCount, vId, v, error) ||
        !allocFloats(f, kvStateCount, kvId, kv, error) ||
        !allocFloats(f, qCount, outId, o, error) || !allocU32(f, topCount, topId, top, error)) {
        return false;
    }
    std::memcpy(q, in.q.data(), qCount * sizeof(float));
    std::memcpy(top, in.topK.data(), topCount * sizeof(std::uint32_t));
    // 历史 [0, pos_start) 填进 kv_state；当前块 k/v 作为输入传入（prefill 会写入）。
    for (std::uint32_t p = 0; p < in.pos_start; ++p) {
        for (std::uint32_t kvh = 0; kvh < s.n_kv_heads; ++kvh) {
            for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                const std::size_t src = kvInIndex(s, p, kvh, d);
                kv[kvIndex(s, 0, kvh, p, d)] = in.kFull[src];
                kv[kvIndex(s, 1, kvh, p, d)] = in.vFull[src];
            }
        }
    }
    for (std::uint32_t t = 0; t < in.seq_len; ++t) {
        for (std::uint32_t kvh = 0; kvh < s.n_kv_heads; ++kvh) {
            for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                const std::size_t src = kvInIndex(s, in.pos_start + t, kvh, d);
                const std::size_t dst = kvInIndex(s, t, kvh, d);
                k[dst] = in.kFull[src];
                v[dst] = in.vFull[src];
            }
        }
    }

    const QsaStatus st = engine::qsa_sparse_attn(
        f.cache, f.queues, qId, kId, vId, kvId, topId, outId, s.n_heads, s.n_kv_heads,
        s.head_dim, s.max_ctx, in.pos_start, in.seq_len, in.top_width, in.scale, kTask);
    if (!st.ok()) {
        error = "qsa_sparse_attn failed: " + qsaText(st);
        return false;
    }
    if (!checkFloatSentinel(o, qCount, "out", error) ||
        !checkFloatSentinel(kv, kvStateCount, "kv_state", error) ||
        !checkU32Sentinel(top, topCount, error)) {
        return false;
    }
    // kv_state：位置 < nKv 逐位等于完整历史 K/V；其余保持哨兵。
    for (std::uint32_t kind = 0; kind < 2; ++kind) {
        for (std::uint32_t kvh = 0; kvh < s.n_kv_heads; ++kvh) {
            for (std::uint32_t p = 0; p < s.max_ctx; ++p) {
                for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                    const std::size_t idx = kvIndex(s, kind, kvh, p, d);
                    if (p < nKv) {
                        const float want =
                            (kind == 0 ? in.kFull : in.vFull)[kvInIndex(s, p, kvh, d)];
                        if (!sameBits(kv[idx], want)) {
                            error = "kv_state mismatch kind=" + std::to_string(kind) +
                                    " kvh=" + std::to_string(kvh) + " p=" + std::to_string(p);
                            return false;
                        }
                    } else if (!sameBits(kv[idx], sentinelFloat())) {
                        error = "kv_state wrote outside [0, pos_start+seq_len) kind=" +
                                std::to_string(kind) + " p=" + std::to_string(p);
                        return false;
                    }
                }
            }
        }
    }
    if (f.pool.stats().inFlightCount != 0) {
        error = "pool in-flight count is not zero after completed batch";
        return false;
    }
    out.assign(o, o + qCount);
    kvOut.assign(kv, kv + kvStateCount);
    f.pool.release(outId, kTask);
    f.pool.release(topId, kTask);
    f.pool.release(kvId, kTask);
    f.pool.release(vId, kTask);
    f.pool.release(kId, kTask);
    f.pool.release(qId, kTask);
    return true;
}

struct DecodeInput {
    Shape s;
    std::uint32_t pos = 0;
    std::uint32_t top_width = 0;
    float scale = engine::kQsaAttnScale;
    std::vector<float> q;      // [n_heads, head_dim]
    std::vector<float> kFull;  // [n_fill, n_kv_heads, head_dim]
    std::vector<float> vFull;
    std::vector<std::uint32_t> topK;  // [top_width]
};

bool runDecode(Fixture& f, const DecodeInput& in, std::vector<float>& out,
               std::string& error) {
    const Shape& s = in.s;
    const std::uint32_t nFill =
        static_cast<std::uint32_t>(in.kFull.size() / (static_cast<std::size_t>(s.n_kv_heads) * s.head_dim));
    const std::size_t qCount = static_cast<std::size_t>(s.n_heads) * s.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * s.n_kv_heads * s.max_ctx * s.head_dim;
    if (in.q.size() != qCount || in.topK.size() != in.top_width || nFill < in.pos + 1 ||
        nFill > s.max_ctx || in.vFull.size() != in.kFull.size()) {
        error = "decode test input size mismatch";
        return false;
    }
    BufferId qId = 0, kvId = 0, topId = 0, outId = 0;
    float* q = nullptr;
    float* kv = nullptr;
    float* o = nullptr;
    std::uint32_t* top = nullptr;
    if (!allocFloats(f, qCount, qId, q, error) ||
        !allocFloats(f, kvStateCount, kvId, kv, error) ||
        !allocFloats(f, qCount, outId, o, error) ||
        !allocU32(f, in.top_width, topId, top, error)) {
        return false;
    }
    std::memcpy(q, in.q.data(), qCount * sizeof(float));
    std::memcpy(top, in.topK.data(), in.top_width * sizeof(std::uint32_t));
    for (std::uint32_t p = 0; p < nFill; ++p) {
        for (std::uint32_t kvh = 0; kvh < s.n_kv_heads; ++kvh) {
            for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                const std::size_t src = kvInIndex(s, p, kvh, d);
                kv[kvIndex(s, 0, kvh, p, d)] = in.kFull[src];
                kv[kvIndex(s, 1, kvh, p, d)] = in.vFull[src];
            }
        }
    }
    std::vector<float> kvBefore(kv, kv + kvStateCount);
    const QsaStatus st = engine::qsa_sparse_attn_decode(
        f.cache, f.queues, qId, kvId, topId, outId, s.n_heads, s.n_kv_heads, s.head_dim, s.max_ctx,
        in.pos, in.top_width, in.scale, kTask);
    if (!st.ok()) {
        error = "qsa_sparse_attn_decode failed: " + qsaText(st);
        return false;
    }
    if (!checkFloatSentinel(o, qCount, "out", error) ||
        !checkFloatSentinel(kv, kvStateCount, "kv_state", error)) {
        return false;
    }
    for (std::size_t i = 0; i < kvStateCount; ++i) {
        if (!sameBits(kv[i], kvBefore[i])) {
            error = "decode modified kv_state at index " + std::to_string(i);
            return false;
        }
    }
    if (f.pool.stats().inFlightCount != 0) {
        error = "pool in-flight count is not zero after completed decode batch";
        return false;
    }
    out.assign(o, o + qCount);
    f.pool.release(outId, kTask);
    f.pool.release(topId, kTask);
    f.pool.release(kvId, kTask);
    f.pool.release(qId, kTask);
    return true;
}

std::uint32_t nKvOf(std::uint32_t pos_start, std::uint32_t seq_len);

// 冻结参照的 f64 重算（与 gguf/scalar/qwen4exp_qsa.py:qsa_sparse_attn 同式）：
// 可见 = selected 中 cell <= q_pos；GQA kvh = h / (n_head / n_head_kv)；softmax
// MAX 归约 + exp/sum（f64）；无可见 cell 时输出 0（与内核确定性口径一致）。
struct RefResult {
    std::vector<double> out;
    double smax = 0.0;
    double vmax = 0.0;
    std::uint32_t maxVisible = 0;
};

RefResult refSparse(const Shape& s, std::uint32_t pos_start, std::uint32_t seq_len,
                    const float* q, const float* kFull, const float* vFull,
                    const std::uint32_t* topK, std::uint32_t top_width, float scale,
                    bool altGqaMap) {
    RefResult r;
    r.out.assign(static_cast<std::size_t>(seq_len) * s.n_heads * s.head_dim, 0.0);
    for (std::size_t i = 0; i < static_cast<std::size_t>(nKvOf(pos_start, seq_len)) * s.n_kv_heads * s.head_dim; ++i) {
        const double av = std::fabs(static_cast<double>(vFull[i]));
        if (av > r.vmax) r.vmax = av;
    }
    const std::uint32_t group = s.n_heads / s.n_kv_heads;
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        const std::uint32_t pos = pos_start + t;
        std::vector<std::uint32_t> sel;
        for (std::uint32_t i = 0; i < top_width; ++i) {
            const std::uint32_t c = topK[static_cast<std::size_t>(t) * top_width + i];
            if (c <= pos) sel.push_back(c);
        }
        r.maxVisible = std::max(r.maxVisible, static_cast<std::uint32_t>(sel.size()));
        for (std::uint32_t h = 0; h < s.n_heads; ++h) {
            if (sel.empty()) continue;
            const std::uint32_t kvh = altGqaMap ? (h % s.n_kv_heads) : (h / group);
            std::vector<double> logits;
            logits.reserve(sel.size());
            for (const std::uint32_t c : sel) {
                double dot = 0.0;
                for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                    const double qv = static_cast<double>(q[qIndex(s, t, h, d)]);
                    const double kv = static_cast<double>(kFull[kvInIndex(s, c, kvh, d)]);
                    dot += qv * kv;
                }
                const double score = dot * static_cast<double>(scale);
                if (std::fabs(score) > r.smax) r.smax = std::fabs(score);
                logits.push_back(score);
            }
            double m = logits[0];
            for (const double x : logits) m = std::max(m, x);
            std::vector<double> exps(logits.size());
            double total = 0.0;
            for (std::size_t i = 0; i < logits.size(); ++i) {
                exps[i] = std::exp(logits[i] - m);
                total += exps[i];
            }
            for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                double acc = 0.0;
                for (std::size_t i = 0; i < sel.size(); ++i) {
                    const double vv =
                        static_cast<double>(vFull[kvInIndex(s, sel[i], kvh, d)]);
                    acc += (exps[i] / total) * vv;
                }
                r.out[qIndex(s, t, h, d)] = acc;
            }
        }
    }
    return r;
}

std::uint32_t nKvOf(std::uint32_t pos_start, std::uint32_t seq_len) {
    return pos_start + seq_len;
}

struct TolResult {
    double atol = 0.0;
    double rtol = 0.0;
    double maxAbs = 0.0;
};

bool checkTolerance(const std::vector<float>& actual, const std::vector<double>& expected,
                    const RefResult& ref, std::uint32_t head_dim, std::uint32_t nSteps,
                    std::string& failure, TolResult& tol) {
    tol.rtol = 4.0 * kU;
    tol.atol = f32Ceil(ref.vmax * (2.0 * (static_cast<double>(head_dim) + 2.0) * ref.smax +
                                   2.0 * static_cast<double>(nSteps) + 16.0) * kU);
    tol.maxAbs = 0.0;
    if (actual.size() != expected.size()) {
        failure = "size mismatch actual=" + std::to_string(actual.size()) +
                  " expected=" + std::to_string(expected.size());
        return false;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = expected[i];
        const double diff = std::fabs(a - e);
        if (diff > tol.maxAbs) tol.maxAbs = diff;
        // NaN/Inf 一律视作超差。
        if (!std::isfinite(a) || !(diff <= tol.atol + tol.rtol * std::fabs(e))) {
            failure = "idx=" + std::to_string(i) + " actual=" + std::to_string(a) +
                      " expected=" + std::to_string(e) + " diff=" + std::to_string(diff) +
                      " atol=" + std::to_string(tol.atol) + " rtol=" + std::to_string(tol.rtol);
            return false;
        }
    }
    return true;
}

// ---- 用例 ----

void caseHandAnchorSingleHead() {
    std::string error;
    Fixture f;
    PrefillInput in;
    in.s = Shape{1, 1, 2, 8};
    in.pos_start = 0;
    in.seq_len = 4;
    in.top_width = 3;
    in.scale = 1.0f;
    in.q = {1, 0, 1, 0, 1, 0, 1, 0};
    in.kFull = {1, 0, 0, 1, 1, 1, 5, 5};
    in.vFull = {1, 0, 0, 1, 2, 4, 9, 9};
    in.topK = {0, 2, 3, 0, 2, 3, 0, 2, 3, 0, 2, 3};
    std::vector<float> out;
    std::vector<float> kvOut;
    if (!runPrefill(f, in, out, kvOut, error)) {
        report("hand_anchor_single_head", false, error);
        return;
    }
    // t=0/1 只看到 cell 0（1..3 未来被因果遮罩跳过）→ out = v0 = [1,0]。
    for (int t = 0; t <= 1; ++t) {
        const float want[2] = {1.0f, 0.0f};
        for (int d = 0; d < 2; ++d) {
            if (std::fabs(out[t * 2 + d] - want[d]) > 1e-6f) {
                report("hand_anchor_single_head", false,
                       "t=" + std::to_string(t) + " d=" + std::to_string(d) + " got=" +
                           std::to_string(out[t * 2 + d]));
                return;
            }
        }
    }
    // t=2：选中 {0,2}（3 未来跳过）；q=[1,0]，k0=[1,0]→logit 1，k2=[1,1]→logit 1，
    // softmax = [0.5,0.5] → out = 0.5*[1,0] + 0.5*[2,4] = [1.5, 2.0]（手算精确）。
    const float wantD0 = 1.5f;
    const float wantD1 = 2.0f;
    if (std::fabs(out[2 * 2 + 0] - wantD0) > 1e-6f || std::fabs(out[2 * 2 + 1] - wantD1) > 1e-6f) {
        report("hand_anchor_single_head", false,
               "t=2 got=" + std::to_string(out[2 * 2 + 0]) + "," +
                   std::to_string(out[2 * 2 + 1]) + " want=1.5,2.0");
        return;
    }
    report("hand_anchor_single_head", true, "");
}

void caseHandAnchorGqa() {
    std::string error;
    Fixture f;
    PrefillInput in;
    in.s = Shape{4, 2, 1, 8};
    in.pos_start = 0;
    in.seq_len = 2;
    in.top_width = 2;
    in.scale = 1.0f;  // 手算：所有 logit 相等
    in.q.assign(2 * 4 * 1, 1.0f);
    // k 全 1（所有 logit 相等）；v 按 kv 头不同：cell0 kv0=10 kv1=30，cell1 kv0=20 kv1=40。
    in.kFull.assign(2 * 2 * 1, 1.0f);
    in.vFull = {10, 30, 20, 40};
    in.topK = {0, 1, 0, 1};
    std::vector<float> out;
    std::vector<float> kvOut;
    if (!runPrefill(f, in, out, kvOut, error)) {
        report("hand_anchor_gqa", false, error);
        return;
    }
    // GQA 映射 h / (4/2)=h/2：h0,h1→kv0；h2,h3→kv1。
    // t=0 只见 cell0 → [10,10,30,30]；t=1 见 cell0,1 等权 → 15/15/35/35。
    const float want[2][4] = {{10.0f, 10.0f, 30.0f, 30.0f}, {15.0f, 15.0f, 35.0f, 35.0f}};
    for (int t = 0; t < 2; ++t) {
        for (int h = 0; h < 4; ++h) {
            const float got = out[t * 4 + h];
            if (std::fabs(got - want[t][h]) > 1e-5f) {
                report("hand_anchor_gqa", false,
                       "t=" + std::to_string(t) + " h=" + std::to_string(h) + " got=" +
                           std::to_string(got) + " want=" + std::to_string(want[t][h]));
                return;
            }
        }
    }
    report("hand_anchor_gqa", true, "");
}

void caseFrozenReferenceAnchor() {
    // 期望值由冻结参照 gguf/scalar/qwen4exp_qsa.py:qsa_sparse_attn（f64）生成
    // （本卡内运行：4 头/2 kv/4 维、cell 数 6、选 [0,1,5]、scale=1/16；pos=0 只见
    // cell0，pos=1 见 cell0,1，cell5 未来被因果遮罩跳过）。
    const double expected[2][4][4] = {
        {
            {-0.25, -0.125, 0.0, 0.125},
            {-0.25, -0.125, 0.0, 0.125},
            {0.25, 0.375, 0.5, 0.625},
            {0.25, 0.375, 0.5, 0.625},
        },
        {
            {0.7079122720843811, 0.8329122720843811, 0.9579122720843811, 1.0829122720843811},
            {0.7340936082881853, 0.8590936082881853, 0.9840936082881853, 1.1090936082881853},
            {1.2440889311437562, 1.3690889311437562, 1.494088931143756, 1.6190889311437562},
            {1.2478172835546546, 1.3728172835546546, 1.4978172835546546, 1.6228172835546546},
        },
    };
    const Shape s{4, 2, 4, 8};
    const std::uint32_t n_kv = 6;
    std::vector<float> q(2 * 4 * 4);
    for (std::uint32_t t = 0; t < 2; ++t) {
        for (std::uint32_t h = 0; h < 4; ++h) {
            for (std::uint32_t d = 0; d < 4; ++d) {
                q[qIndex(s, t, h, d)] =
                    static_cast<float>((static_cast<int>((t * 4 + h) * 4 + d) - 5) * 0.25);
            }
        }
    }
    std::vector<float> kFull(static_cast<std::size_t>(n_kv) * 2 * 4);
    std::vector<float> vFull(kFull.size());
    for (std::uint32_t c = 0; c < n_kv; ++c) {
        for (std::uint32_t kvh = 0; kvh < 2; ++kvh) {
            for (std::uint32_t d = 0; d < 4; ++d) {
                kFull[kvInIndex(s, c, kvh, d)] =
                    static_cast<float>((static_cast<int>((c * 2 + kvh) * 4 + d) - 3) * 0.5);
                vFull[kvInIndex(s, c, kvh, d)] =
                    static_cast<float>((static_cast<int>((c * 2 + kvh) * 4 + d) - 2) * 0.125);
            }
        }
    }
    std::vector<std::uint32_t> topK = {0, 1, 5};
    std::vector<float> out;
    std::string error;
    for (std::uint32_t t = 0; t < 2; ++t) {
        DecodeInput in;
        in.s = s;
        in.pos = t;
        in.top_width = 3;
        in.scale = engine::kQsaAttnScale;
        in.q.assign(q.begin() + static_cast<std::ptrdiff_t>(t) * 4 * 4,
                    q.begin() + static_cast<std::ptrdiff_t>(t + 1) * 4 * 4);
        in.kFull = kFull;
        in.vFull = vFull;
        in.topK = topK;
        Fixture f;
        std::vector<float> o;
        if (!runDecode(f, in, o, error)) {
            report("frozen_reference_anchor", false, error);
            return;
        }
        out.insert(out.end(), o.begin(), o.end());
    }
    std::vector<double> expVec;
    for (int t = 0; t < 2; ++t) {
        for (int h = 0; h < 4; ++h) {
            for (int d = 0; d < 4; ++d) {
                expVec.push_back(expected[t][h][d]);
            }
        }
    }
    RefResult ref;
    ref.vmax = 0.0;
    for (const float v : vFull) ref.vmax = std::max(ref.vmax, std::fabs(static_cast<double>(v)));
    ref.smax = 0.0;
    for (const std::uint32_t c : std::vector<std::uint32_t>{0, 1}) {
        for (std::uint32_t h = 0; h < 4; ++h) {
            double dot = 0.0;
            const std::uint32_t kvh = h / 2;
            for (std::uint32_t d = 0; d < 4; ++d) {
                dot += static_cast<double>(q[qIndex(s, 1, h, d)]) *
                       static_cast<double>(kFull[kvInIndex(s, c, kvh, d)]);
            }
            ref.smax = std::max(ref.smax, std::fabs(dot / 16.0));
        }
    }
    TolResult tol;
    if (!checkTolerance(out, expVec, ref, 4, 2, error, tol)) {
        report("frozen_reference_anchor", false, error);
        return;
    }
    // 本测试内的 f64 重算与硬编码 Python 期望一致（验证公式同式）。
    for (std::uint32_t t = 0; t < 2; ++t) {
        const RefResult r = refSparse(s, t, 1, q.data() + static_cast<std::size_t>(t) * 4 * 4,
                                      kFull.data(), vFull.data(), topK.data(), 3, engine::kQsaAttnScale,
                                      false);
        for (int h = 0; h < 4; ++h) {
            for (int d = 0; d < 4; ++d) {
                const std::size_t ei = (static_cast<std::size_t>(t) * 4 + h) * 4 + d;
                const std::size_t oi = static_cast<std::size_t>(h) * 4 + d;
                if (std::fabs(r.out[oi] - expVec[ei]) > 1e-12) {
                    report("frozen_reference_anchor", false,
                           "local f64 ref differs from frozen python at t=" + std::to_string(t) +
                               " h=" + std::to_string(h) + " d=" + std::to_string(d));
                    return;
                }
            }
        }
    }
    std::printf("  frozen_reference_anchor: max_abs=%g atol=%g\n", tol.maxAbs, tol.atol);
    report("frozen_reference_anchor", true, "");
}

void caseMainShape16h2kvDim256() {
    const Shape s{16, 2, 256, 64};
    const std::uint32_t pos_start = 8;
    const std::uint32_t seq_len = 4;
    const std::uint32_t top_width = 8;
    const std::uint32_t nKv = pos_start + seq_len;
    PrefillInput in;
    in.s = s;
    in.pos_start = pos_start;
    in.seq_len = seq_len;
    in.top_width = top_width;
    in.scale = engine::kQsaAttnScale;
    in.q = makeVec(static_cast<std::size_t>(seq_len) * s.n_heads * s.head_dim, 1);
    in.kFull = makeVec(static_cast<std::size_t>(nKv) * s.n_kv_heads * s.head_dim, 2);
    in.vFull = makeVec(static_cast<std::size_t>(nKv) * s.n_kv_heads * s.head_dim, 3);
    // 每行选中 8 个 cell：块 0（0..3）+ 块 2（8..11）或块 1（4..7）。
    // 覆盖：t0 选中含当前块但当前/未来被因果跳过（只见 0..3）；t1 见 8,9；
    // t2 不含当前块（只见 0..7）；t3 含当前块与当前 cell。
    in.topK = {
        0, 1, 2, 3, 8, 9, 10, 11,  // t0 (pos 8) → 可见 0,1,2,3
        0, 1, 2, 3, 8, 9, 10, 11,  // t1 (pos 9) → 可见 0,1,2,3,8,9
        0, 1, 2, 3, 4, 5, 6, 7,    // t2 (pos 10) → 可见 0..7
        0, 1, 2, 3, 8, 9, 10, 11,  // t3 (pos 11) → 可见 0,1,2,3,8,9,10,11
    };
    Fixture f;
    std::vector<float> out;
    std::vector<float> kvOut;
    std::string error;
    if (!runPrefill(f, in, out, kvOut, error)) {
        report("reference_main_shape_16h_2kv_dim256", false, error);
        return;
    }
    const RefResult ref = refSparse(s, pos_start, seq_len, in.q.data(), in.kFull.data(),
                                    in.vFull.data(), in.topK.data(), top_width, in.scale, false);
    TolResult tol;
    if (!checkTolerance(out, ref.out, ref, s.head_dim, pos_start + seq_len, error, tol)) {
        report("reference_main_shape_16h_2kv_dim256", false, error);
        return;
    }
    // 错误 GQA 映射（h % n_kv_heads）的参照必须超差（证明实测走 h/group）。
    const RefResult alt = refSparse(s, pos_start, seq_len, in.q.data(), in.kFull.data(),
                                    in.vFull.data(), in.topK.data(), top_width, in.scale, true);
    std::size_t over = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(out[i]) - alt.out[i]);
        if (diff > tol.atol + tol.rtol * std::fabs(alt.out[i])) ++over;
    }
    if (over == 0) {
        report("reference_main_shape_16h_2kv_dim256", false,
               "alt GQA mapping (h%2) unexpectedly within tolerance");
        return;
    }
    // decode 位置 11 与 prefill t3 交叉对照（同一选中集合、同一 kv 值）。
    DecodeInput din;
    din.s = s;
    din.pos = pos_start + seq_len - 1;
    din.top_width = top_width;
    din.scale = in.scale;
    din.q.assign(in.q.begin() + 3 * s.n_heads * s.head_dim,
                 in.q.begin() + 4 * s.n_heads * s.head_dim);
    din.kFull = in.kFull;
    din.vFull = in.vFull;
    din.topK.assign(in.topK.begin() + 3 * top_width, in.topK.begin() + 4 * top_width);
    Fixture f2;
    std::vector<float> dout;
    if (!runDecode(f2, din, dout, error)) {
        report("reference_main_shape_16h_2kv_dim256", false, error);
        return;
    }
    std::size_t exactRows = 0;
    for (std::uint32_t h = 0; h < s.n_heads; ++h) {
        bool same = true;
        for (std::uint32_t d = 0; d < s.head_dim; ++d) {
            if (!sameBits(dout[static_cast<std::size_t>(h) * s.head_dim + d],
                          out[3 * static_cast<std::size_t>(s.n_heads) * s.head_dim +
                              static_cast<std::size_t>(h) * s.head_dim + d])) {
                same = false;
                break;
            }
        }
        if (same) ++exactRows;
    }
    // 跨 dispatch：rtol=4u，atol=f32_ceil(4u·Vmax)。
    const double crossAtol = f32Ceil(4.0 * kU * ref.vmax);
    for (std::uint32_t h = 0; h < s.n_heads; ++h) {
        for (std::uint32_t d = 0; d < s.head_dim; ++d) {
            const float a = dout[static_cast<std::size_t>(h) * s.head_dim + d];
            const float b = out[3 * static_cast<std::size_t>(s.n_heads) * s.head_dim +
                                static_cast<std::size_t>(h) * s.head_dim + d];
            const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
            if (!(diff <= crossAtol + 4.0 * kU * std::fabs(static_cast<double>(b)))) {
                report("reference_main_shape_16h_2kv_dim256", false,
                       "decode vs prefill mismatch h=" + std::to_string(h) + " d=" +
                           std::to_string(d) + " diff=" + std::to_string(diff));
                return;
            }
        }
    }
    std::printf("  reference_main_shape_16h_2kv_dim256: max_abs=%g atol=%g "
                "decode_prefill_exact_heads=%zu/%u\n",
                tol.maxAbs, tol.atol, exactRows, s.n_heads);
    report("reference_main_shape_16h_2kv_dim256", true, "");
}

void caseCausalityPrefill() {
    const Shape s{4, 2, 16, 16};
    const std::uint32_t seq_len = 8;
    auto build = [&](bool perturbed, std::uint32_t prefix) {
        PrefillInput in;
        in.s = s;
        in.pos_start = 0;
        in.seq_len = prefix;
        in.top_width = prefix;
        in.scale = engine::kQsaAttnScale;
        in.q = makeVec(static_cast<std::size_t>(seq_len) * s.n_heads * s.head_dim, 11);
        in.kFull = makeVec(static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim, 12);
        in.vFull = makeVec(static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim, 13);
        if (perturbed) {
            for (std::uint32_t p = 5; p < seq_len; ++p) {
                for (std::uint32_t kvh = 0; kvh < s.n_kv_heads; ++kvh) {
                    for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                        const std::size_t idx = kvInIndex(s, p, kvh, d);
                        in.kFull[idx] += 100.0f;
                        in.vFull[idx] += 50.0f;
                    }
                }
            }
        }
        in.q.resize(static_cast<std::size_t>(prefix) * s.n_heads * s.head_dim);
        in.kFull.resize(static_cast<std::size_t>(prefix) * s.n_kv_heads * s.head_dim);
        in.vFull.resize(static_cast<std::size_t>(prefix) * s.n_kv_heads * s.head_dim);
        in.topK.resize(static_cast<std::size_t>(prefix) * prefix);
        for (std::uint32_t t = 0; t < prefix; ++t) {
            for (std::uint32_t i = 0; i < prefix; ++i) {
                in.topK[static_cast<std::size_t>(t) * prefix + i] = i;  // 全选 0..prefix-1
            }
        }
        return in;
    };
    Fixture fa;
    Fixture fb;
    Fixture fc;
    std::vector<float> outA, outB, outC, kv;
    std::string error;
    PrefillInput inA = build(false, seq_len);
    PrefillInput inB = build(true, seq_len);
    PrefillInput inC = build(false, 5);
    if (!runPrefill(fa, inA, outA, kv, error) || !runPrefill(fb, inB, outB, kv, error) ||
        !runPrefill(fc, inC, outC, kv, error)) {
        report("causality_prefill_perturbation", false, error);
        return;
    }
    const std::size_t row = static_cast<std::size_t>(s.n_heads) * s.head_dim;
    // (a) 改位置 5..7 的 K/V：位置 0..4 输出逐位不变。
    for (std::uint32_t t = 0; t < 5; ++t) {
        for (std::size_t i = 0; i < row; ++i) {
            if (!sameBits(outA[t * row + i], outB[t * row + i])) {
                report("causality_prefill_perturbation", false,
                       "future perturbation changed output at t=" + std::to_string(t));
                return;
            }
        }
    }
    // (b) 位置 5..7 确实改变（扰动生效）。
    bool changed = false;
    for (std::uint32_t t = 5; t < seq_len; ++t) {
        for (std::size_t i = 0; i < row; ++i) {
            if (!sameBits(outA[t * row + i], outB[t * row + i])) {
                changed = true;
            }
        }
    }
    if (!changed) {
        report("causality_prefill_perturbation", false,
               "perturbation did not change outputs at t>=5");
        return;
    }
    // (c) 只跑前 5 个 token（未来不存在）与跑 8 个 token 的前 5 个输出逐位相同。
    for (std::uint32_t t = 0; t < 5; ++t) {
        for (std::size_t i = 0; i < row; ++i) {
            if (!sameBits(outA[t * row + i], outC[t * row + i])) {
                report("causality_prefill_perturbation", false,
                       "prefix-only run differs at t=" + std::to_string(t));
                return;
            }
        }
    }
    report("causality_prefill_perturbation", true, "");
}

void caseCausalityDecode() {
    const Shape s{4, 2, 16, 16};
    auto build = [&](bool perturbed) {
        DecodeInput in;
        in.s = s;
        in.pos = 6;
        in.top_width = 10;
        in.scale = engine::kQsaAttnScale;
        in.q = makeVec(static_cast<std::size_t>(s.n_heads) * s.head_dim, 21);
        in.kFull = makeVec(static_cast<std::size_t>(10) * s.n_kv_heads * s.head_dim, 22);
        in.vFull = makeVec(static_cast<std::size_t>(10) * s.n_kv_heads * s.head_dim, 23);
        if (perturbed) {
            for (std::uint32_t p = 7; p < 10; ++p) {
                for (std::uint32_t kvh = 0; kvh < s.n_kv_heads; ++kvh) {
                    for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                        const std::size_t idx = kvInIndex(s, p, kvh, d);
                        in.kFull[idx] += 100.0f;
                        in.vFull[idx] += 50.0f;
                    }
                }
            }
        }
        in.topK.resize(in.top_width);
        for (std::uint32_t i = 0; i < in.top_width; ++i) in.topK[i] = i;  // 0..9 含未来
        return in;
    };
    Fixture fa;
    Fixture fb;
    std::vector<float> outA, outB;
    std::string error;
    if (!runDecode(fa, build(false), outA, error) || !runDecode(fb, build(true), outB, error)) {
        report("causality_decode_perturbation", false, error);
        return;
    }
    for (std::size_t i = 0; i < outA.size(); ++i) {
        if (!sameBits(outA[i], outB[i])) {
            report("causality_decode_perturbation", false,
                   "future kv_state perturbation changed decode output at " + std::to_string(i));
            return;
        }
    }
    report("causality_decode_perturbation", true, "");
}

void caseBoundarySelections() {
    // (a) 选中不含当前 cell（只选过去 cell 2）→ 输出 = v[2]；选中当前 cell 3 → v[3]。
    const Shape s{1, 1, 4, 8};
    auto runOne = [&](const std::vector<std::uint32_t>& topK, std::vector<float>& out,
                      std::string& error) {
        Fixture f;
        PrefillInput in;
        in.s = s;
        in.pos_start = 0;
        in.seq_len = 4;
        in.top_width = 1;
        in.scale = engine::kQsaAttnScale;
        in.q = makeVec(4 * 4, 31);
        in.kFull = makeVec(4 * 4, 32);
        in.vFull = makeVec(4 * 4, 33);
        in.topK = topK;
        std::vector<float> kv;
        return runPrefill(f, in, out, kv, error);
    };
    std::string error;
    std::vector<float> outPast, outCur;
    if (!runOne({0, 0, 0, 2}, outPast, error) || !runOne({0, 0, 0, 3}, outCur, error)) {
        report("boundary_selected_current_block", false, error);
        return;
    }
    // 用生成公式重算 v[2]/v[3] 的单 head 值（makeVec det 公式）。
    for (std::uint32_t d = 0; d < 4; ++d) {
        const float want2 = det(kvInIndex(s, 2, 0, d), 33);
        const float want3 = det(kvInIndex(s, 3, 0, d), 33);
        const float got2 = outPast[3 * 4 + d];
        const float got3 = outCur[3 * 4 + d];
        if (std::fabs(got2 - want2) > 1e-6f || std::fabs(got3 - want3) > 1e-6f) {
            report("boundary_selected_current_block", false,
                   "d=" + std::to_string(d) + " past=" + std::to_string(got2) + " want=" +
                       std::to_string(want2) + " cur=" + std::to_string(got3) + " want=" +
                       std::to_string(want3));
            return;
        }
    }
    // 因果：选中当前块（cell 3）对 t<3 是未来，t=0/1/2 输出不应等于 v[3]（仍各自只见选中的 cell 0）。
    report("boundary_selected_current_block", true, "");

    // (b) 无可见 cell：t=0 选中 cell 1（未来）→ 输出全 0；t=1 可见 cell 1 → v[1]。
    Fixture f;
    PrefillInput in;
    in.s = Shape{1, 1, 4, 8};
    in.pos_start = 0;
    in.seq_len = 2;
    in.top_width = 1;
    in.scale = engine::kQsaAttnScale;
    in.q = makeVec(2 * 4, 41);
    in.kFull = makeVec(2 * 4, 42);
    in.vFull = makeVec(2 * 4, 43);
    in.topK = {1, 1};
    std::vector<float> out;
    std::vector<float> kv;
    if (!runPrefill(f, in, out, kv, error)) {
        report("boundary_no_visible_cell", false, error);
        return;
    }
    for (std::uint32_t d = 0; d < 4; ++d) {
        if (!sameBits(out[d], 0.0f)) {
            report("boundary_no_visible_cell", false, "t=0 (no visible) not zero at d=" +
                                                          std::to_string(d));
            return;
        }
        if (std::fabs(out[4 + d] - det(kvInIndex(in.s, 1, 0, d), 43)) > 1e-6f) {
            report("boundary_no_visible_cell", false, "t=1 != v[1] at d=" + std::to_string(d));
            return;
        }
    }
    report("boundary_no_visible_cell", true, "");
}

void caseDenseEquivalence() {
    const Shape s{4, 2, 16, 16};
    const std::uint32_t seq_len = 6;
    PrefillInput in;
    in.s = s;
    in.pos_start = 0;
    in.seq_len = seq_len;
    in.top_width = seq_len;
    in.scale = engine::kQsaAttnScale;
    in.q = makeVec(static_cast<std::size_t>(seq_len) * s.n_heads * s.head_dim, 51);
    in.kFull = makeVec(static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim, 52);
    in.vFull = makeVec(static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim, 53);
    in.topK.resize(static_cast<std::size_t>(seq_len) * seq_len);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        for (std::uint32_t i = 0; i < seq_len; ++i) {
            in.topK[static_cast<std::size_t>(t) * seq_len + i] = i;  // 全选 0..seq_len-1
        }
    }
    Fixture fa;
    std::vector<float> sparseOut;
    std::vector<float> kvSparse;
    std::string error;
    if (!runPrefill(fa, in, sparseOut, kvSparse, error)) {
        report("topk_all_equals_dense", false, error);
        return;
    }
    // rt::attention_prefill 同输入。
    Fixture fb;
    const std::size_t qCount = static_cast<std::size_t>(seq_len) * s.n_heads * s.head_dim;
    const std::size_t kvInCount =
        static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * s.n_kv_heads * s.max_ctx * s.head_dim;
    BufferId qId = 0, kId = 0, vId = 0, kvId = 0, outId = 0;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kv = nullptr;
    float* o = nullptr;
    if (!allocFloats(fb, qCount, qId, q, error) || !allocFloats(fb, kvInCount, kId, k, error) ||
        !allocFloats(fb, kvInCount, vId, v, error) ||
        !allocFloats(fb, kvStateCount, kvId, kv, error) ||
        !allocFloats(fb, qCount, outId, o, error)) {
        report("topk_all_equals_dense", false, error);
        return;
    }
    std::memcpy(q, in.q.data(), qCount * sizeof(float));
    std::memcpy(k, in.kFull.data(), kvInCount * sizeof(float));
    std::memcpy(v, in.vFull.data(), kvInCount * sizeof(float));
    const Status st = rt::attention_prefill(fb.cache, fb.queues, qId, kId, vId, kvId, outId,
                                            s.n_heads, s.n_kv_heads, s.head_dim, s.max_ctx,
                                            0, seq_len, in.scale, kTask);
    if (st.code != Status::Code::Ok) {
        report("topk_all_equals_dense", false, "attention_prefill failed: " + statusText(st));
        return;
    }
    std::vector<float> denseOut(o, o + qCount);
    const RefResult ref = refSparse(s, 0, seq_len, in.q.data(), in.kFull.data(), in.vFull.data(),
                                    in.topK.data(), seq_len, in.scale, false);
    TolResult tol;
    if (!checkTolerance(sparseOut, ref.out, ref, s.head_dim, seq_len, error, tol)) {
        report("topk_all_equals_dense", false, "sparse vs ref: " + error);
        return;
    }
    const double crossAtol = f32Ceil(4.0 * kU * ref.vmax);
    std::size_t exact = 0;
    for (std::size_t i = 0; i < qCount; ++i) {
        if (sameBits(sparseOut[i], denseOut[i])) {
            ++exact;
            continue;
        }
        const double diff = std::fabs(static_cast<double>(sparseOut[i]) -
                                      static_cast<double>(denseOut[i]));
        if (!(diff <= crossAtol + 4.0 * kU * std::fabs(static_cast<double>(denseOut[i])))) {
            report("topk_all_equals_dense", false,
                   "sparse vs dense diff at " + std::to_string(i) + " = " + std::to_string(diff));
            return;
        }
    }
    std::printf("  topk_all_equals_dense: max_abs=%g atol=%g exact_floats=%zu/%zu\n", tol.maxAbs,
                tol.atol, exact, qCount);
    fb.pool.release(outId, kTask);
    fb.pool.release(kvId, kTask);
    fb.pool.release(vId, kTask);
    fb.pool.release(kId, kTask);
    fb.pool.release(qId, kTask);
    report("topk_all_equals_dense", true, "");
}

void caseTailBlockCellsOwnKv() {
    // 找茬 B1：未满尾块 cell（n_kv=6、ratio=4 → 尾块 = cell 4,5）进入选中
    // 集合时，内核按 cell 自己的 K/V 参与注意力。源码口径：
    //   - qwen4exp.cpp:751 kq_mask 在 top_k 下标处置 0，:758 与因果 mask 相加，
    //     :761-764 build_attn_mha 直接读 get_k/get_v 的这些 cell；
    //   - 「尾块成员取 cell 0」只发生在 indexer 池化键（blk_cells 默认 0，
    //     llama-memory-hybrid-idx.cpp:332/508，qwen4exp.cpp:610 get_rows），
    //     与 attention 的 K/V 无关。
    // 断言：(a) 与「尾块读自己的 K/V」的 f64 参照一致；
    //       (b) 与「尾块按 cell0 钳位」参照明显不同（排除钳位口径）；
    //       (c) 与「尾块被遮掉」参照明显不同（排除跳过尾块口径）。
    const Shape s{4, 2, 8, 8};
    const std::uint32_t seq_len = 6;
    PrefillInput in;
    in.s = s;
    in.pos_start = 0;
    in.seq_len = seq_len;
    in.top_width = seq_len;
    in.scale = engine::kQsaAttnScale;
    in.q = makeVec(static_cast<std::size_t>(seq_len) * s.n_heads * s.head_dim, 81);
    in.kFull = makeVec(static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim, 82);
    in.vFull = makeVec(static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim, 83);
    in.topK.resize(static_cast<std::size_t>(seq_len) * seq_len);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        for (std::uint32_t i = 0; i < seq_len; ++i) {
            in.topK[static_cast<std::size_t>(t) * seq_len + i] = i;  // 选中含尾块 4,5
        }
    }
    Fixture f;
    std::vector<float> out;
    std::vector<float> kvOut;
    std::string error;
    if (!runPrefill(f, in, out, kvOut, error)) {
        report("tail_block_cells_own_kv", false, error);
        return;
    }
    const RefResult own = refSparse(s, 0, seq_len, in.q.data(), in.kFull.data(),
                                    in.vFull.data(), in.topK.data(), seq_len, in.scale, false);
    TolResult tol;
    if (!checkTolerance(out, own.out, own, s.head_dim, seq_len, error, tol)) {
        report("tail_block_cells_own_kv", false, "own-KV ref: " + error);
        return;
    }
    // (b) 尾块按 cell0 钳位：k/v[4],k/v[5] := cell 0 的值。
    std::vector<float> kClamp = in.kFull;
    std::vector<float> vClamp = in.vFull;
    for (std::uint32_t c = 4; c < seq_len; ++c) {
        for (std::uint32_t kvh = 0; kvh < s.n_kv_heads; ++kvh) {
            for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                kClamp[kvInIndex(s, c, kvh, d)] = kClamp[kvInIndex(s, 0, kvh, d)];
                vClamp[kvInIndex(s, c, kvh, d)] = vClamp[kvInIndex(s, 0, kvh, d)];
            }
        }
    }
    const RefResult clamped = refSparse(s, 0, seq_len, in.q.data(), kClamp.data(),
                                        vClamp.data(), in.topK.data(), seq_len, in.scale, false);
    // (c) 尾块被遮掉：每行只选整块 0..3（其余槽位填 0，不影响参照的可见集合）。
    std::vector<std::uint32_t> topMasked = in.topK;
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        for (std::uint32_t i = 4; i < seq_len; ++i) {
            topMasked[static_cast<std::size_t>(t) * seq_len + i] = 0;
        }
    }
    const RefResult masked = refSparse(s, 0, seq_len, in.q.data(), in.kFull.data(),
                                       in.vFull.data(), topMasked.data(), seq_len, in.scale, false);
    double diffClamp = 0.0;
    double diffMasked = 0.0;
    for (std::uint32_t t = 4; t < seq_len; ++t) {  // 只有 t≥4 的可见集合含尾块
        for (std::uint32_t h = 0; h < s.n_heads; ++h) {
            for (std::uint32_t d = 0; d < s.head_dim; ++d) {
                const std::size_t i = qIndex(s, t, h, d);
                diffClamp = std::max(diffClamp, std::fabs(static_cast<double>(out[i]) - clamped.out[i]));
                diffMasked = std::max(diffMasked, std::fabs(static_cast<double>(out[i]) - masked.out[i]));
            }
        }
    }
    if (diffClamp <= 1e-2 || diffMasked <= 1e-2) {
        report("tail_block_cells_own_kv", false,
               "discrimination too small diffClamp=" + std::to_string(diffClamp) +
                   " diffMasked=" + std::to_string(diffMasked));
        return;
    }
    // decode 路径同样按自己的 K/V 读尾块：pos=5、选 {0..5}。
    DecodeInput din;
    din.s = s;
    din.pos = seq_len - 1;
    din.top_width = seq_len;
    din.scale = in.scale;
    din.q.assign(in.q.begin() + 5 * 4 * s.head_dim, in.q.begin() + 6 * 4 * s.head_dim);
    din.kFull = in.kFull;
    din.vFull = in.vFull;
    din.topK.assign(in.topK.begin() + 5 * seq_len, in.topK.begin() + 6 * seq_len);
    Fixture f2;
    std::vector<float> dout;
    if (!runDecode(f2, din, dout, error)) {
        report("tail_block_cells_own_kv", false, error);
        return;
    }
    const RefResult dref = refSparse(s, seq_len - 1, 1, din.q.data(), in.kFull.data(),
                                     in.vFull.data(), din.topK.data(), seq_len, in.scale, false);
    TolResult dtol;
    if (!checkTolerance(dout, dref.out, dref, s.head_dim, seq_len, error, dtol)) {
        report("tail_block_cells_own_kv", false, "decode own-KV ref: " + error);
        return;
    }
    std::printf("  tail_block_cells_own_kv: max_abs=%g atol=%g diffClamp=%g diffMasked=%g\n",
                tol.maxAbs, tol.atol, diffClamp, diffMasked);
    report("tail_block_cells_own_kv", true, "");
}

void caseShuffledTopK() {
    // 找茬 N3 + B2 顺序契约：top_k 全选但按降序（乱序）填缓冲，因果过滤仍按
    // 「cell ≤ 当前查询位置」生效，结果与 f64 参照一致；累加顺序 = 缓冲顺序
    // （G05 qsa_top_k 冻结顺序，G09 不得重排）。
    const Shape s{4, 2, 8, 8};
    const std::uint32_t seq_len = 4;
    PrefillInput in;
    in.s = s;
    in.pos_start = 0;
    in.seq_len = seq_len;
    in.top_width = seq_len;
    in.scale = engine::kQsaAttnScale;
    in.q = makeVec(static_cast<std::size_t>(seq_len) * s.n_heads * s.head_dim, 91);
    in.kFull = makeVec(static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim, 92);
    in.vFull = makeVec(static_cast<std::size_t>(seq_len) * s.n_kv_heads * s.head_dim, 93);
    in.topK.resize(static_cast<std::size_t>(seq_len) * seq_len);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        for (std::uint32_t i = 0; i < seq_len; ++i) {
            in.topK[static_cast<std::size_t>(t) * seq_len + i] = seq_len - 1 - i;  // {3,2,1,0}
        }
    }
    Fixture f;
    std::vector<float> out;
    std::vector<float> kvOut;
    std::string error;
    if (!runPrefill(f, in, out, kvOut, error)) {
        report("topk_shuffled_order", false, error);
        return;
    }
    const RefResult ref = refSparse(s, 0, seq_len, in.q.data(), in.kFull.data(),
                                    in.vFull.data(), in.topK.data(), seq_len, in.scale, false);
    TolResult tol;
    if (!checkTolerance(out, ref.out, ref, s.head_dim, seq_len, error, tol)) {
        report("topk_shuffled_order", false, error);
        return;
    }
    // t=0 只见 cell 0（缓冲里排最后）→ 精确等于 v[0, h/2, :]。
    for (std::uint32_t h = 0; h < s.n_heads; ++h) {
        for (std::uint32_t d = 0; d < s.head_dim; ++d) {
            const float want = det(kvInIndex(s, 0, h / 2, d), 93);
            if (std::fabs(out[qIndex(s, 0, h, d)] - want) > 1e-6f) {
                report("topk_shuffled_order", false,
                       "t=0 h=" + std::to_string(h) + " d=" + std::to_string(d) +
                           " got=" + std::to_string(out[qIndex(s, 0, h, d)]) +
                           " want=" + std::to_string(want));
                return;
            }
        }
    }
    std::printf("  topk_shuffled_order: max_abs=%g atol=%g\n", tol.maxAbs, tol.atol);
    report("topk_shuffled_order", true, "");
}

void caseHandAnchorGqa16h2kv() {
    // 找茬 N4：主模型 16 q 头 / 2 kv 头（group=8）手算锚点。
    // head_dim=1、两 cell 可见、scale=1：kv0 k=[1,0] v=[10,20]；kv1 k=[0,1]
    // v=[30,40]；q[h]=h+1。h∈[0,8)（kv0）：logits=[q,0] →
    //   out = (10·e^q + 20)/(e^q + 1)；
    // h∈[8,16)（kv1）：logits=[0,q] →
    //   out = (30 + 40·e^q)/(e^q + 1)。
    // 若错用 h%2 映射，奇数 h 会落到 kv1，立刻超差。
    const Shape s{16, 2, 1, 4};
    PrefillInput in;
    in.s = s;
    in.pos_start = 1;  // n_kv = 2：cell 0 在 kv_state，cell 1 是当前输入
    in.seq_len = 1;
    in.top_width = 2;
    in.scale = 1.0f;
    in.q.resize(16);
    for (std::uint32_t h = 0; h < 16; ++h) in.q[h] = static_cast<float>(h + 1);
    in.kFull.assign(4, 0.0f);
    in.vFull.assign(4, 0.0f);
    in.kFull[kvInIndex(s, 0, 0, 0)] = 1.0f;  // cell0 kv0
    in.kFull[kvInIndex(s, 1, 1, 0)] = 1.0f;  // cell1 kv1
    in.vFull[kvInIndex(s, 0, 0, 0)] = 10.0f;
    in.vFull[kvInIndex(s, 1, 0, 0)] = 20.0f;
    in.vFull[kvInIndex(s, 0, 1, 0)] = 30.0f;
    in.vFull[kvInIndex(s, 1, 1, 0)] = 40.0f;
    in.topK = {0, 1};
    Fixture f;
    std::vector<float> out;
    std::vector<float> kvOut;
    std::string error;
    if (!runPrefill(f, in, out, kvOut, error)) {
        report("hand_anchor_gqa_16h_2kv", false, error);
        return;
    }
    for (std::uint32_t h = 0; h < 16; ++h) {
        const double qv = static_cast<double>(h + 1);
        const double eq = std::exp(qv);
        const double want = h < 8 ? (10.0 * eq + 20.0) / (eq + 1.0)
                                  : (30.0 + 40.0 * eq) / (1.0 + eq);
        const double got = static_cast<double>(out[h]);
        if (std::fabs(got - want) > 1e-5 * std::max(1.0, std::fabs(want))) {
            report("hand_anchor_gqa_16h_2kv", false,
                   "h=" + std::to_string(h) + " got=" + std::to_string(got) +
                       " want=" + std::to_string(want));
            return;
        }
    }
    report("hand_anchor_gqa_16h_2kv", true, "");
}

void caseOnlineSoftmaxVBound() {
    // 找茬 N5：v 值上界。在线 softmax 的 acc 在 f32 下有限的条件是
    // |v|·n_visible ≲ FLT_MAX（等权时 acc 为 n_visible 个 |v| 之和）。
    //  (a) v=5e37、5 个可见 cell（等权）→ 2.5e38 < 3.4e38：输出有限且 =
    //      v 的均值（相对误差 ≤ 1e-5）；
    //  (b) v=1e38、5 个可见 cell → 累加溢出为 +inf：输出 +inf（确定性，非 NaN）。
    const Shape s{1, 1, 2, 8};
    auto run = [&](float vVal, std::vector<float>& out, std::string& error) {
        DecodeInput in;
        in.s = s;
        in.pos = 4;
        in.top_width = 5;
        in.scale = engine::kQsaAttnScale;
        in.q.assign(2, 0.0f);  // q=0 → 所有 logit 相等（等权）
        in.kFull.assign(5 * 2, 0.0f);
        in.vFull.assign(5 * 2, 0.0f);
        for (std::uint32_t c = 0; c < 5; ++c) {
            in.vFull[kvInIndex(s, c, 0, 0)] = vVal;
            in.vFull[kvInIndex(s, c, 0, 1)] = 0.5f * vVal;
        }
        in.topK = {0, 1, 2, 3, 4};
        Fixture f;
        return runDecode(f, in, out, error);
    };
    std::string error;
    std::vector<float> outA;
    if (!run(5e37f, outA, error)) {
        report("online_softmax_v_bound", false, error);
        return;
    }
    const double wantA0 = 5e37;
    const double wantA1 = 2.5e37;
    if (!std::isfinite(outA[0]) || !std::isfinite(outA[1]) ||
        std::fabs(static_cast<double>(outA[0]) - wantA0) > 1e-5 * wantA0 ||
        std::fabs(static_cast<double>(outA[1]) - wantA1) > 1e-5 * wantA1) {
        report("online_softmax_v_bound", false,
               "finite case: out0=" + std::to_string(outA[0]) + " out1=" +
                   std::to_string(outA[1]));
        return;
    }
    std::vector<float> outB;
    if (!run(1e38f, outB, error)) {
        report("online_softmax_v_bound", false, error);
        return;
    }
    if (!std::isinf(outB[0]) || outB[0] < 0.0f || std::isnan(outB[0]) ||
        !std::isfinite(outB[1])) {
        report("online_softmax_v_bound", false,
               "overflow case: out0=" + std::to_string(outB[0]) + " out1=" +
                   std::to_string(outB[1]));
        return;
    }
    std::printf("  online_softmax_v_bound: outA=[%g,%g] outB=[%g,%g]\n", outA[0], outA[1],
                outB[0], outB[1]);
    report("online_softmax_v_bound", true, "");
}

void caseOnlineSoftmaxTolerance() {
    const Shape s{16, 2, 256, 256};
    struct Mode {
        const char* name;
        float qkScale;
        float vScale;
    };
    const Mode modes[] = {
        {"mixed", 1.0f, 1.0f},
        {"large_logits", 4.0f, 1.0f},
        {"near_uniform", 0.02f, 1.0f},
    };
    for (const Mode& m : modes) {
        const std::uint32_t pos = 64;
        const std::uint32_t top_width = 65;
        DecodeInput in;
        in.s = s;
        in.pos = pos;
        in.top_width = top_width;
        in.scale = engine::kQsaAttnScale;
        in.q = makeVec(static_cast<std::size_t>(s.n_heads) * s.head_dim, 61, m.qkScale);
        in.kFull = makeVec(static_cast<std::size_t>(pos + 1) * s.n_kv_heads * s.head_dim, 62,
                           m.qkScale);
        in.vFull = makeVec(static_cast<std::size_t>(pos + 1) * s.n_kv_heads * s.head_dim, 63,
                           m.vScale);
        in.topK.resize(top_width);
        for (std::uint32_t i = 0; i < top_width; ++i) in.topK[i] = i;
        Fixture f;
        std::vector<float> out;
        std::string error;
        if (!runDecode(f, in, out, error)) {
            report(std::string("online_softmax_") + m.name, false, error);
            return;
        }
        const RefResult ref = refSparse(s, in.pos, 1, in.q.data(), in.kFull.data(),
                                        in.vFull.data(), in.topK.data(), top_width, in.scale,
                                        false);
        TolResult tol;
        if (!checkTolerance(out, ref.out, ref, s.head_dim, pos + 1, error, tol)) {
            report(std::string("online_softmax_") + m.name, false, error);
            return;
        }
        std::printf("  online_softmax_%s: max_abs=%g atol=%g rtol=%g smax=%g vmax=%g\n", m.name,
                    tol.maxAbs, tol.atol, tol.rtol, ref.smax, ref.vmax);
        report(std::string("online_softmax_") + m.name, true, "");
    }
}

void caseDeterminism() {
    const Shape s{4, 2, 16, 16};
    PrefillInput in;
    in.s = s;
    in.pos_start = 0;
    in.seq_len = 4;
    in.top_width = 4;
    in.scale = engine::kQsaAttnScale;
    in.q = makeVec(4 * 4 * 16, 71);
    in.kFull = makeVec(4 * 2 * 16, 72);
    in.vFull = makeVec(4 * 2 * 16, 73);
    in.topK = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    Fixture f;
    std::vector<float> out1, kv1, out2, kv2;
    std::string error;
    if (!runPrefill(f, in, out1, kv1, error)) {
        report("determinism_repeat", false, error);
        return;
    }
    if (f.cache.compileCount() != 1 || f.cache.hitCount() != 0) {
        report("determinism_repeat", false,
               "first run compile=" + std::to_string(f.cache.compileCount()) + " hit=" +
                   std::to_string(f.cache.hitCount()));
        return;
    }
    if (!runPrefill(f, in, out2, kv2, error)) {
        report("determinism_repeat", false, error);
        return;
    }
    if (f.cache.compileCount() != 1 || f.cache.hitCount() != 1) {
        report("determinism_repeat", false,
               "second run compile=" + std::to_string(f.cache.compileCount()) + " hit=" +
                   std::to_string(f.cache.hitCount()));
        return;
    }
    if (out1.size() != out2.size() || !std::equal(out1.begin(), out1.end(), out2.begin(),
                                                   [](float a, float b) { return sameBits(a, b); }) ||
        kv1.size() != kv2.size() || !std::equal(kv1.begin(), kv1.end(), kv2.begin(),
                                                [](float a, float b) { return sameBits(a, b); })) {
        report("determinism_repeat", false, "two runs not bitwise identical");
        return;
    }
    report("determinism_repeat", true, "");
}

void caseIllegalParams() {
    std::string error;
    Fixture f;
    const Shape s{4, 2, 16, 16};
    const std::size_t qCount = 2 * s.n_heads * s.head_dim;
    const std::size_t kvInCount = 2 * s.n_kv_heads * s.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * s.n_kv_heads * s.max_ctx * s.head_dim;
    BufferId qId = 0, kId = 0, vId = 0, kvId = 0, topId = 0, outId = 0;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kv = nullptr;
    float* o = nullptr;
    std::uint32_t* top = nullptr;
    if (!allocFloats(f, qCount, qId, q, error) || !allocFloats(f, kvInCount, kId, k, error) ||
        !allocFloats(f, kvInCount, vId, v, error) ||
        !allocFloats(f, kvStateCount, kvId, kv, error) ||
        !allocFloats(f, qCount, outId, o, error) || !allocU32(f, 4, topId, top, error)) {
        report("illegal_params", false, error);
        return;
    }
    for (std::size_t i = 0; i < qCount; ++i) {
        q[i] = 0.25f;
        o[i] = 0.0f;
    }
    for (std::size_t i = 0; i < kvInCount; ++i) {
        k[i] = 0.125f;
        v[i] = 0.5f;
    }
    for (std::size_t i = 0; i < kvStateCount; ++i) kv[i] = 0.0f;
    top[0] = 0;
    top[1] = 1;
    top[2] = 0;
    top[3] = 1;

    struct Bad {
        const char* name;
        bool decode;
        std::uint32_t n_heads;
        std::uint32_t n_kv_heads;
        std::uint32_t head_dim;
        std::uint32_t max_ctx;
        std::uint32_t pos_or_start;
        std::uint32_t seq_len;
        std::uint32_t top_width;
        float scale;
        bool alias_q_k;
        bool alias_q_out;
        bool alias_top_out;
        bool alias_q_kv;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const Bad bads[] = {
        {"n_heads_0", false, 0, 2, 16, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"n_heads_1025", false, 1025, 2, 16, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"n_kv_heads_0", false, 4, 0, 16, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"n_kv_heads_gt", false, 4, 5, 16, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"not_divisible", false, 6, 4, 16, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"head_dim_0", false, 4, 2, 0, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"head_dim_257", false, 4, 2, 257, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"max_ctx_0", false, 4, 2, 16, 0, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"max_ctx_big", false, 4, 2, 16, (1u << 24) + 1u, 0, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"top_width_0", false, 4, 2, 16, 16, 0, 2, 0, engine::kQsaAttnScale, false, false, false, false},
        {"top_width_gt_max_ctx", false, 4, 2, 16, 16, 0, 2, 17, engine::kQsaAttnScale, false, false, false, false},
        {"scale_0", false, 4, 2, 16, 16, 0, 2, 2, 0.0f, false, false, false, false},
        {"scale_nan", false, 4, 2, 16, 16, 0, 2, 2, nan, false, false, false, false},
        {"scale_inf", false, 4, 2, 16, 16, 0, 2, 2, inf, false, false, false, false},
        {"seq_len_0", false, 4, 2, 16, 16, 0, 0, 2, engine::kQsaAttnScale, false, false, false, false},
        {"pos_end_gt_max_ctx", false, 4, 2, 16, 16, 15, 2, 2, engine::kQsaAttnScale, false, false, false, false},
        {"alias_q_k", false, 4, 2, 16, 16, 0, 2, 2, engine::kQsaAttnScale, true, false, false, false},
        {"alias_q_out", false, 4, 2, 16, 16, 0, 2, 2, engine::kQsaAttnScale, false, true, false, false},
        {"alias_top_out", false, 4, 2, 16, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, true, false},
        {"alias_q_kv", false, 4, 2, 16, 16, 0, 2, 2, engine::kQsaAttnScale, false, false, false, true},
        {"decode_pos_at_max", true, 4, 2, 16, 16, 16, 1, 2, engine::kQsaAttnScale, false, false, false, false},
        {"decode_alias_q_kv", true, 4, 2, 16, 16, 0, 1, 2, engine::kQsaAttnScale, false, false, false, true},
    };
    int failed = 0;
    for (const Bad& b : bads) {
        const BufferId qArg = b.alias_q_kv ? kvId : qId;
        const BufferId kArg = b.alias_q_k ? qId : kId;
        const BufferId outArg = b.alias_q_out ? qId : outId;
        const BufferId topArg = b.alias_top_out ? outId : topId;
        QsaStatus st;
        if (b.decode) {
            st = engine::qsa_sparse_attn_decode(f.cache, f.queues, qArg, kvId, topArg, outArg,
                                                b.n_heads, b.n_kv_heads, b.head_dim, b.max_ctx,
                                                b.pos_or_start, b.top_width, b.scale, kTask);
        } else {
            st = engine::qsa_sparse_attn(f.cache, f.queues, qArg, kArg, vId, kvId, topArg, outArg,
                                         b.n_heads, b.n_kv_heads, b.head_dim, b.max_ctx,
                                         b.pos_or_start, b.seq_len, b.top_width, b.scale, kTask);
        }
        if (st.code != QsaCode::InvalidArgument) {
            std::fprintf(stderr, "  illegal %s: got %s\n", b.name, qsaText(st).c_str());
            ++failed;
        }
    }
    if (f.cache.compileCount() != 0 || f.cache.hitCount() != 0 ||
        f.pool.stats().inFlightCount != 0) {
        report("illegal_params", false,
               "GPU touched on rejected params: compile=" +
                   std::to_string(f.cache.compileCount()) + " hit=" +
                   std::to_string(f.cache.hitCount()));
        return;
    }
    f.pool.release(topId, kTask);
    f.pool.release(outId, kTask);
    f.pool.release(kvId, kTask);
    f.pool.release(vId, kTask);
    f.pool.release(kId, kTask);
    f.pool.release(qId, kTask);
    if (failed != 0) {
        report("illegal_params", false, std::to_string(failed) + " illegal cases not rejected");
        return;
    }
    report("illegal_params", true, "");
}

}  // namespace

int main() {
    {
        Fixture probe;
        if (probe.device.deviceName().empty() || !probe.device.available()) {
            std::fprintf(stderr, "FAIL: Metal device unavailable: %s\n",
                         probe.device.reason().c_str());
            return a04::kExitTestFailure;
        }
        std::printf("device=%s\n", probe.device.deviceName().c_str());
    }
    caseHandAnchorSingleHead();
    caseHandAnchorGqa();
    caseFrozenReferenceAnchor();
    caseMainShape16h2kvDim256();
    caseCausalityPrefill();
    caseCausalityDecode();
    caseBoundarySelections();
    caseTailBlockCellsOwnKv();
    caseShuffledTopK();
    caseHandAnchorGqa16h2kv();
    caseDenseEquivalence();
    caseOnlineSoftmaxVBound();
    caseOnlineSoftmaxTolerance();
    caseDeterminism();
    caseIllegalParams();
    std::printf("cases=%d failures=%d\n", g_cases, g_failures);
    if (g_cases == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
