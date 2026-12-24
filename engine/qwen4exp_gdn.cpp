// engine/qwen4exp_gdn.cpp —— G03.01 GDN 输入变换 + 短卷积调度实现。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2 / §5.3 G03.01 / §7.2 G03；
// 冻结参照 gguf/scalar/qwen4exp_gdn.py:gdn_input_project / gdn_conv_step。
//
// 实现要点：
//   - gemm 走 E06 现有内核（rt::gemm_f32 / gemm_bf16 / gemm_q8_0，档 B 容差）；
//     gemm 入口是同步的（submit + wait 真实完成），返回后 Shared 缓冲的主机
//     指针可直接读，因此 qkvz 切分与 beta/gate 在主机侧做（小算子，不新开
//     内核；与设计 §10.2-⑬ 的 256 路 softmax 走 CPU 同一口径）。
//   - 临时缓冲（qkvz [T, 12288]、ba [T, 64]）在函数内分配、用完即 release；
//     四个输出缓冲由本函数分配并交回调用方（失败时全部释放、out 清零）。
//   - 错误：先做纯参数校验（不分配、不碰 GPU），底层 Status 透传 stage /
//     object，message 带算子名。
#include "qwen4exp_gdn.hpp"

#include "qwen4exp_kernels_gdn.hpp"

#include "gemm.hpp"
#include "profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace engine {
namespace {

// gemm 的硬上限（runtime/gemm.hpp 的提交前校验，与 E06 §5.2 一致）。
constexpr std::uint64_t kGemmMaxN = 8192;
constexpr std::uint64_t kGemmMaxRows = 1048576;
constexpr std::uint64_t kGemmMaxTokens = 2097152;
constexpr std::uint32_t kGdnWeightTypeCount = 3;

GdnStatus invalidArgument(std::string_view task, std::string message) {
    GdnStatus st;
    st.code = GdnCode::InvalidArgument;
    st.stage = "engine";
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

GdnStatus bufferError(std::string_view task, std::string message) {
    GdnStatus st;
    st.code = GdnCode::RtError;
    st.stage = "buffer";
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

GdnStatus fromRt(const rt::Status& rs, std::string_view task, const char* what) {
    GdnStatus st;
    st.code = GdnCode::RtError;
    st.stage = rs.stage.empty() ? std::string("engine") : rs.stage;
    st.object = std::to_string(rs.object);
    st.task = std::string(task);
    st.message = std::string(what) + ": " + rs.message;
    return st;
}

bool validWeightType(GdnWeightType type) {
    return static_cast<std::uint32_t>(type) < kGdnWeightTypeCount;
}

bool allocFloats(rt::BufferPool& pool, std::uint64_t count, rt::BufferId& id, float*& host,
                 std::string& error, std::string_view task) {
    rt::BufferDesc desc;
    desc.bytes = count * sizeof(float);
    desc.access = rt::Access::ReadWrite;
    void* cpu = nullptr;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, cpu, outBytes, task);
    if (st.code != rt::Status::Code::Ok) {
        error = "allocate " + std::to_string(count) + " f32 failed: " + st.message;
        return false;
    }
    host = static_cast<float*>(cpu);
    return true;
}

void releaseAll(rt::BufferPool& pool, const std::vector<rt::BufferId>& ids, std::string_view task) {
    for (rt::BufferId id : ids) {
        if (id != 0) {
            (void)pool.release(id, task);
        }
    }
}

GdnStatus runGemm(GdnWeightType type, rt::PipelineCache& cache, rt::QueueSet& queues,
                  rt::BufferId w, rt::BufferId x, rt::BufferId y,
                  std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                  std::string_view task, const char* what) {
    rt::Status rs;
    switch (type) {
        case GdnWeightType::F32:
            rs = rt::gemm_f32(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            break;
        case GdnWeightType::BF16:
            rs = rt::gemm_bf16(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            break;
        case GdnWeightType::Q8_0:
            rs = rt::gemm_q8_0(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            break;
        default:
            return invalidArgument(task, std::string(what) + ": unknown weight type");
    }
    if (rs.code != rt::Status::Code::Ok) {
        return fromRt(rs, task, what);
    }
    return GdnStatus{};
}

// 与 gguf/scalar/qwen4exp_gdn.py 的 _sigmoid / _softplus 同式（f64）。
double sigmoid64(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double softplus64(double x) {
    if (x > 20.0) return x;
    return std::log1p(std::exp(x));
}

}  // namespace

const char* to_string(GdnWeightType type) {
    switch (type) {
        case GdnWeightType::F32: return "F32";
        case GdnWeightType::BF16: return "BF16";
        case GdnWeightType::Q8_0: return "Q8_0";
    }
    return "UNKNOWN";
}

const char* to_string(GdnCode code) {
    switch (code) {
        case GdnCode::Ok: return "OK";
        case GdnCode::InvalidArgument: return "INVALID_ARGUMENT";
        case GdnCode::RtError: return "RT_ERROR";
    }
    return "UNKNOWN";
}

std::uint64_t GdnDims::qkv_dim() const {
    return 2ull * n_k_heads * head_dim + static_cast<std::uint64_t>(n_v_heads) * head_dim;
}

std::uint64_t GdnDims::z_dim() const {
    return static_cast<std::uint64_t>(n_v_heads) * head_dim;
}

void gdn_split_qkvz(const float* qkvz, std::uint32_t tokens, std::uint32_t qkv_dim,
                    std::uint32_t z_dim, float* qkv, float* z) {
    const std::uint64_t rows = static_cast<std::uint64_t>(qkv_dim) + z_dim;
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const float* src = qkvz + static_cast<std::uint64_t>(t) * rows;
        std::copy_n(src, qkv_dim, qkv + static_cast<std::uint64_t>(t) * qkv_dim);
        std::copy_n(src + qkv_dim, z_dim, z + static_cast<std::uint64_t>(t) * z_dim);
    }
}

void gdn_beta_gate(const float* ba, const float* ssm_dt, const float* ssm_a,
                   std::uint32_t tokens, std::uint32_t n_v_heads,
                   float* beta, float* gate) {
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const float* row = ba + static_cast<std::uint64_t>(t) * 2u * n_v_heads;
        for (std::uint32_t h = 0; h < n_v_heads; ++h) {
            const double b = sigmoid64(static_cast<double>(row[h]));
            const double a = static_cast<double>(row[n_v_heads + h]) +
                             static_cast<double>(ssm_dt[h]);
            const double g = softplus64(a) * static_cast<double>(ssm_a[h]);
            const std::uint64_t idx = static_cast<std::uint64_t>(t) * n_v_heads + h;
            beta[idx] = static_cast<float>(b);
            gate[idx] = static_cast<float>(g);
        }
    }
}

GdnStatus gdn_input_project(rt::PipelineCache& cache, rt::QueueSet& queues,
                            rt::BufferPool& pool,
                            rt::BufferId x,
                            rt::BufferId w_qkv_gate, GdnWeightType qkv_weight_type,
                            rt::BufferId w_beta_alpha, GdnWeightType beta_alpha_weight_type,
                            const float* ssm_dt, const float* ssm_a,
                            const GdnDims& dims, GdnInputProjectOutputs& out,
                            std::string_view task) {
    out = GdnInputProjectOutputs{};

    if (dims.n_embd == 0 || dims.n_k_heads == 0 || dims.n_v_heads == 0 ||
        dims.head_dim == 0 || dims.tokens == 0) {
        return invalidArgument(task,
                               "gdn_input_project: dims n_embd/n_k_heads/n_v_heads/"
                               "head_dim/tokens must all be >= 1");
    }
    if (!validWeightType(qkv_weight_type) || !validWeightType(beta_alpha_weight_type)) {
        return invalidArgument(task, "gdn_input_project: unknown weight type");
    }
    const std::uint64_t qkv_dim64 = dims.qkv_dim();
    const std::uint64_t z_dim64 = dims.z_dim();
    const std::uint64_t rows64 = qkv_dim64 + z_dim64;
    const std::uint64_t ba_rows64 = 2ull * dims.n_v_heads;
    if (qkv_dim64 > 0xFFFFFFFFull || z_dim64 > 0xFFFFFFFFull || rows64 > 0xFFFFFFFFull ||
        ba_rows64 > 0xFFFFFFFFull) {
        return invalidArgument(task, "gdn_input_project: dims overflow 32-bit row count");
    }
    if (dims.n_embd > kGemmMaxN) {
        return invalidArgument(task, "gdn_input_project: n_embd > gemm limit 8192");
    }
    if (rows64 > kGemmMaxRows || ba_rows64 > kGemmMaxRows) {
        return invalidArgument(task, "gdn_input_project: rows > gemm limit 1048576");
    }
    if (dims.tokens > kGemmMaxTokens) {
        return invalidArgument(task, "gdn_input_project: tokens > gemm limit 2097152");
    }
    if (ssm_dt == nullptr || ssm_a == nullptr) {
        return invalidArgument(task, "gdn_input_project: ssm_dt and ssm_a must not be null");
    }

    const std::uint32_t qkv_dim = static_cast<std::uint32_t>(qkv_dim64);
    const std::uint32_t z_dim = static_cast<std::uint32_t>(z_dim64);
    const std::uint32_t rows = static_cast<std::uint32_t>(rows64);
    const std::uint32_t ba_rows = static_cast<std::uint32_t>(ba_rows64);
    const std::uint64_t t64 = dims.tokens;

    std::vector<rt::BufferId> held;
    rt::BufferId qkvz_id = 0;
    rt::BufferId ba_id = 0;
    rt::BufferId qkv_id = 0;
    rt::BufferId z_id = 0;
    rt::BufferId beta_id = 0;
    rt::BufferId gate_id = 0;
    float* qkvz_host = nullptr;
    float* ba_host = nullptr;
    float* qkv_host = nullptr;
    float* z_host = nullptr;
    float* beta_host = nullptr;
    float* gate_host = nullptr;

    auto alloc = [&](std::uint64_t count, rt::BufferId& id, float*& host) -> GdnStatus {
        std::string error;
        if (!allocFloats(pool, count, id, host, error, task)) {
            releaseAll(pool, held, task);
            return bufferError(task, "gdn_input_project: " + error);
        }
        held.push_back(id);
        return GdnStatus{};
    };

    GdnStatus st = alloc(t64 * rows, qkvz_id, qkvz_host);
    if (!st.ok()) return st;
    st = alloc(t64 * ba_rows, ba_id, ba_host);
    if (!st.ok()) return st;
    st = alloc(t64 * qkv_dim, qkv_id, qkv_host);
    if (!st.ok()) return st;
    st = alloc(t64 * z_dim, z_id, z_host);
    if (!st.ok()) return st;
    st = alloc(t64 * dims.n_v_heads, beta_id, beta_host);
    if (!st.ok()) return st;
    st = alloc(t64 * dims.n_v_heads, gate_id, gate_host);
    if (!st.ok()) return st;

    {
        RT_PROFILE_SCOPE("gdn.in_proj.gemm_qkv");
        st = runGemm(qkv_weight_type, cache, queues, w_qkv_gate, x, qkvz_id,
                     dims.n_embd, rows, dims.tokens, task,
                     "gdn_input_project: gemm(attn_qkv_gate)");
    }
    if (!st.ok()) {
        releaseAll(pool, held, task);
        return st;
    }
    {
        RT_PROFILE_SCOPE("gdn.in_proj.gemm_ba");
        st = runGemm(beta_alpha_weight_type, cache, queues, w_beta_alpha, x, ba_id,
                     dims.n_embd, ba_rows, dims.tokens, task,
                     "gdn_input_project: gemm(ssm_beta_alpha)");
    }
    if (!st.ok()) {
        releaseAll(pool, held, task);
        return st;
    }

    // gemm 已真实完成，Shared 缓冲主机可读：主机侧切分 + beta/gate。
    {
        RT_PROFILE_SCOPE("gdn.in_proj.cpu_split");
        gdn_split_qkvz(qkvz_host, dims.tokens, qkv_dim, z_dim, qkv_host, z_host);
        gdn_beta_gate(ba_host, ssm_dt, ssm_a, dims.tokens, dims.n_v_heads, beta_host, gate_host);

        // 释放两个临时缓冲；四个输出交回调用方。
        (void)pool.release(qkvz_id, task);
        (void)pool.release(ba_id, task);
    }

    out.qkv = qkv_id;
    out.qkv_host = qkv_host;
    out.z = z_id;
    out.z_host = z_host;
    out.beta = beta_id;
    out.beta_host = beta_host;
    out.gate = gate_id;
    out.gate_host = gate_host;
    return GdnStatus{};
}

GdnStatus gdn_conv_step(rt::PipelineCache& cache, rt::QueueSet& queues,
                        rt::BufferId qkv, rt::BufferId conv_state,
                        rt::BufferId kernel, rt::BufferId conv_out,
                        rt::BufferId new_conv_state,
                        std::uint32_t channels, std::uint32_t kernel_size,
                        std::uint32_t tokens, std::string_view task) {
    if (channels == 0) {
        return invalidArgument(task, "gdn_conv_step: channels must be >= 1");
    }
    if (kernel_size < 2 || kernel_size > rt::kGdnConvMaxKernel) {
        return invalidArgument(task, "gdn_conv_step: kernel_size must be in 2..8");
    }
    if (tokens == 0) {
        return invalidArgument(task, "gdn_conv_step: tokens must be >= 1");
    }
    rt::GdnConvParams params;
    params.channels = channels;
    params.kernel_size = kernel_size;
    params.tokens = tokens;
    const rt::Status rs = rt::gdn_conv_step(cache, queues, qkv, conv_state, kernel,
                                            conv_out, new_conv_state, params, task);
    if (rs.code != rt::Status::Code::Ok) {
        return fromRt(rs, task, "gdn_conv_step");
    }
    return GdnStatus{};
}

// ===========================================================================
// G04：GDN 递推（q/k 准备 + 状态更新 + 输出门控归一）
// ===========================================================================

namespace {

bool positiveFinite(double x) { return std::isfinite(x) && x > 0.0; }

}  // namespace

GdnStatus gdn_prepare_qkv(const float* conv_out, const GdnDims& dims, double eps,
                          float* q, float* k, float* v, std::string_view task) {
    if (dims.tokens == 0 || dims.n_k_heads == 0 || dims.n_v_heads == 0 || dims.head_dim == 0) {
        return invalidArgument(task,
                               "gdn_prepare_qkv: dims tokens/n_k_heads/n_v_heads/head_dim "
                               "must all be >= 1");
    }
    if (dims.n_v_heads % dims.n_k_heads != 0) {
        return invalidArgument(task,
                               "gdn_prepare_qkv: n_v_heads must be a multiple of n_k_heads");
    }
    if (!positiveFinite(eps)) {
        return invalidArgument(task, "gdn_prepare_qkv: eps must be finite and > 0");
    }
    if (conv_out == nullptr || q == nullptr || k == nullptr || v == nullptr) {
        return invalidArgument(task, "gdn_prepare_qkv: output pointers must not be null");
    }

    const std::uint64_t hd = dims.head_dim;
    const std::uint64_t key_dim = static_cast<std::uint64_t>(dims.n_k_heads) * hd;
    const std::uint64_t conv_dim = 2u * key_dim + static_cast<std::uint64_t>(dims.n_v_heads) * hd;
    const std::uint64_t heads = dims.n_v_heads;
    const std::uint64_t k_heads = dims.n_k_heads;

    // l2_norm：sum(Σx²) 与开方在 double 下按参照同序，结果落 float。
    // 闭式 x/sqrt(Σx²+eps) 与源码两步式 build_gdn_l2_norm =
    // scale(rms_norm(x, eps/n), 1/√n)（models.h:14-19）数学恒等且更稳
    // （findings N8）：源码两步式把 eps/n ≈ 7.8e-9 加到 mean≈1.0 上，低于
    // f32 在 1.0 处的 ulp（~1.2e-7）会被舍入吃掉（ops.cpp:3963-3964）；
    // 本闭式把 eps 加在 Σx²≈128 上。q/k 恒 L2 归一，eps 只在 Σx²→0 时起
    // 作用，真实路径不触发。
    auto l2NormHead = [eps](const float* src, float* dst, std::uint64_t n) {
        double sum = 0.0;
        for (std::uint64_t i = 0; i < n; ++i) {
            const double x = static_cast<double>(src[i]);
            sum += x * x;
        }
        const double inv = 1.0 / std::sqrt(sum + eps);
        for (std::uint64_t i = 0; i < n; ++i) {
            dst[i] = static_cast<float>(static_cast<double>(src[i]) * inv);
        }
    };

    for (std::uint32_t t = 0; t < dims.tokens; ++t) {
        const float* row = conv_out + static_cast<std::uint64_t>(t) * conv_dim;
        for (std::uint64_t h = 0; h < heads; ++h) {
            const std::uint64_t kh = h % k_heads;  // 周期重复：v 头 h 用 k 头 h % n_k_heads
            const std::uint64_t dst = (static_cast<std::uint64_t>(t) * heads + h) * hd;
            l2NormHead(row + kh * hd, q + dst, hd);
            l2NormHead(row + key_dim + kh * hd, k + dst, hd);
            std::copy_n(row + 2u * key_dim + h * hd, hd, v + dst);
        }
    }
    return GdnStatus{};
}

GdnStatus gdn_recurrent_step(rt::PipelineCache& cache, rt::QueueSet& queues,
                             rt::BufferId q, rt::BufferId k, rt::BufferId v,
                             rt::BufferId gate, rt::BufferId beta,
                             rt::BufferId state, rt::BufferId out,
                             rt::BufferId new_state,
                             const GdnDims& dims, std::string_view task) {
    if (dims.n_v_heads == 0 || dims.head_dim == 0) {
        return invalidArgument(task,
                               "gdn_recurrent_step: n_v_heads and head_dim must be >= 1");
    }
    if (dims.tokens != 1) {
        return invalidArgument(task,
                               "gdn_recurrent_step: dims.tokens must be 1 (single-token AR; "
                               "T>1 loops per token)");
    }
    if (dims.head_dim > rt::kGdnRecurrentMaxHeadDim) {
        return invalidArgument(task,
                               "gdn_recurrent_step: head_dim must be <= 1024 (threadgroup limit)");
    }
    rt::GdnRecurrentParams params;
    params.heads = dims.n_v_heads;
    params.s_k = dims.head_dim;
    params.s_v = dims.head_dim;  // 源码 GGML_ASSERT(S_k == S_v)
    const rt::Status rs = rt::gdn_recurrent(cache, queues, q, k, v, gate, beta, state, out,
                                            new_state, params, task);
    if (rs.code != rt::Status::Code::Ok) {
        return fromRt(rs, task, "gdn_recurrent_step");
    }
    return GdnStatus{};
}

GdnStatus gdn_norm_gated(const float* output, const float* ssm_norm, const float* z,
                         const GdnDims& dims, double eps, float* out,
                         std::string_view task) {
    if (dims.tokens == 0 || dims.n_v_heads == 0 || dims.head_dim == 0) {
        return invalidArgument(task,
                               "gdn_norm_gated: dims tokens/n_v_heads/head_dim must all be >= 1");
    }
    if (!positiveFinite(eps)) {
        return invalidArgument(task, "gdn_norm_gated: eps must be finite and > 0");
    }
    if (output == nullptr || ssm_norm == nullptr || z == nullptr || out == nullptr) {
        return invalidArgument(task, "gdn_norm_gated: pointers must not be null");
    }

    const std::uint64_t hd = dims.head_dim;
    const std::uint64_t heads = dims.n_v_heads;
    for (std::uint32_t t = 0; t < dims.tokens; ++t) {
        for (std::uint64_t h = 0; h < heads; ++h) {
            const std::uint64_t base = (static_cast<std::uint64_t>(t) * heads + h) * hd;
            const float* x = output + base;
            double sum = 0.0;
            for (std::uint64_t d = 0; d < hd; ++d) {
                const double xv = static_cast<double>(x[d]);
                sum += xv * xv;
            }
            const double scale = 1.0 / std::sqrt(sum / static_cast<double>(hd) + eps);
            const float* zr = z + base;  // z[t, h*head_dim + d] 与 [t, h, d] 同一线性排布
            float* dst = out + base;
            for (std::uint64_t d = 0; d < hd; ++d) {
                const double normed = static_cast<double>(x[d]) * scale *
                                      static_cast<double>(ssm_norm[d]);
                dst[d] = static_cast<float>(normed * sigmoid64(static_cast<double>(zr[d])));
            }
        }
    }
    return GdnStatus{};
}

}  // namespace engine
