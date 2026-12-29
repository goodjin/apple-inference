// engine/qwen4exp_hc.cpp —— G02：HC mix / combine 的 engine 层实现。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2 / §7.2 G02 / §9 G02 验收。
// 参照：gguf/scalar/hc.py:hc_mix / hc_combine（D06 冻结）。
//
// 实现只做「组合」：grouped RMSNorm（rt::grouped_rmsnorm，runtime/
// qwen4exp_kernels_hc.cpp）、矩阵乘（E06 rt::gemm_*，经 gemm_apply 按 dtype
// 分派）、silu·scale（rt::silu_scale）、sigmoid 门均值（rt::hc_gate_mean）、
// combine（rt::hc_combine）。不在本文件重写任何内核公式。
#include "qwen4exp_hc.hpp"
#include "deferred_batch.hpp"
#include "profile.hpp"

#include "gemm.hpp"
#include "gemm_q4_k_simdgroup.hpp"
#include "gemm_q8_0_simdgroup.hpp"
#include "force_baseline.hpp"
#include "h04_switch.hpp"
#include "qwen4exp_kernels_hc.hpp"

#include <cstddef>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace engine {
namespace {

Qwen4expStatus okStatus(std::string_view task) {
    Qwen4expStatus st;
    st.task = std::string(task);
    return st;
}

Qwen4expStatus invalidArg(std::string object, std::string message, std::string_view task) {
    Qwen4expStatus st;
    st.code = Qwen4expCode::InvalidArgument;
    st.stage = "engine";
    st.object = std::move(object);
    st.message = std::move(message);
    st.task = std::string(task);
    return st;
}

Qwen4expStatus runtimeError(const rt::Status& rtStatus, std::string object,
                            std::string_view task) {
    Qwen4expStatus st;
    st.code = Qwen4expCode::RuntimeError;
    st.stage = "engine";
    st.object = std::move(object);
    st.message = "runtime: " + rtStatus.message;
    st.task = std::string(task);
    st.runtime = rtStatus;
    return st;
}

// 临时缓冲 RAII（照 engine/dense.cpp 的 TempAlloc）。
struct TempAlloc {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;

    ~TempAlloc() {
        if (pool != nullptr) {
            for (rt::BufferId id : ids) {
                if (id != 0) {
                    pool->release(id, "engine.qwen4exp.tmp");
                }
            }
        }
    }

    Qwen4expStatus allocFloats(std::uint64_t count, rt::BufferId* outId, const char* object,
                               std::string_view task, void** outPtr = nullptr) {
        if (count == 0) {
            return invalidArg(object, "内部缓冲元素数为 0", task);
        }
        rt::BufferDesc desc;
        desc.bytes = static_cast<rt::Bytes>(count) * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* pointer = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = pool->allocate(desc, id, pointer, outBytes, task);
        if (st.code != rt::Status::Code::Ok) {
            return runtimeError(st, object, task);
        }
        ids.push_back(id);
        *outId = id;
        if (outPtr != nullptr) *outPtr = pointer;
        return okStatus(task);
    }
};

std::uint64_t mulU64(std::uint32_t a, std::uint32_t b) {
    return static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
}

}  // namespace

const char* to_string(Qwen4expCode code) {
    switch (code) {
        case Qwen4expCode::Ok:
            return "OK";
        case Qwen4expCode::InvalidArgument:
            return "INVALID_ARGUMENT";
        case Qwen4expCode::RuntimeError:
            return "RUNTIME_ERROR";
    }
    return "RUNTIME_ERROR";
}

// ---- H03 fusion 开关（env 解析一次并缓存；h03_set_switch 供测试覆盖）----
namespace {
struct H03FlagState {
    int v[5] = {-1, -1, -1, -1, -1};
};
H03FlagState& h03FlagState() {
    static H03FlagState s;
    return s;
}
}  // namespace

bool h03_enabled(H03Switch sw) {
    if (rt::forceBaselineEnabled()) return false;  // K04 强制基线：全部优化关闭（不写缓存）
    const int i = static_cast<int>(sw);
    if (i < 0 || i >= 5) return false;
    int& v = h03FlagState().v[i];
    if (v < 0) {
        static const char* const kEnv[5] = {
            "QWEN4EXP_H03_FUSE_HC", "QWEN4EXP_H03_FUSE_RESNORM", "QWEN4EXP_H03_FUSE_GATE",
            "QWEN4EXP_H03_FUSE_ROPE_CACHE", "QWEN4EXP_H03_FUSE_OUTARGMAX"};
        const char* e = std::getenv(kEnv[i]);
        v = (e != nullptr && e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }
    return v != 0;
}

void h03_set_switch(H03Switch sw, int value) {
    const int i = static_cast<int>(sw);
    if (i >= 0 && i < 5) h03FlagState().v[i] = value < 0 ? -1 : (value != 0 ? 1 : 0);
}

// ---- H03 测试观察钩子（默认空 = 零开销）----
namespace {
struct H03ObserverState {
    H03Observer observer = nullptr;
    void* ctx = nullptr;
    int armLayer = -1;
    H03ObsKind armKind = H03ObsKind::MixAttnXn;
};
H03ObserverState& h03ObserverState() {
    static H03ObserverState s;
    return s;
}
void h03ReportArmed(const float* data, std::uint32_t count) {
    H03ObserverState& st = h03ObserverState();
    const int layer = st.armLayer;
    const H03ObsKind kind = st.armKind;
    st.armLayer = -1;
    if (st.observer != nullptr && layer >= 0 && data != nullptr) {
        st.observer(st.ctx, layer, kind, data, count);
    }
}
}  // namespace

void h03_set_observer(H03Observer observer, void* ctx) {
    H03ObserverState& st = h03ObserverState();
    st.observer = observer;
    st.ctx = ctx;
    st.armLayer = -1;
}

void h03_observer_arm(int layer, H03ObsKind kind) {
    H03ObserverState& st = h03ObserverState();
    st.armLayer = layer;
    st.armKind = kind;
}

void h03_observer_report(int layer, H03ObsKind kind, const float* data, std::uint32_t count) {
    H03ObserverState& st = h03ObserverState();
    if (st.observer != nullptr && data != nullptr) {
        st.observer(st.ctx, layer, kind, data, count);
    }
}

Qwen4expStatus gemm_apply(WeightDtype dtype, rt::PipelineCache& cache, rt::QueueSet& queues,
                          rt::BufferId w, rt::BufferId x, rt::BufferId y, std::uint32_t n,
                          std::uint32_t rows, std::uint32_t tokens, std::string_view task) {
    if (w == 0 || x == 0 || y == 0) {
        return invalidArg(w == 0 ? "w" : (x == 0 ? "x" : "y"), "gemm 缓冲不能为 0", task);
    }
    rt::Status st;
    switch (dtype) {
        case WeightDtype::F32:
            st = rt::gemm_f32(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            break;
        case WeightDtype::BF16:
            st = rt::gemm_bf16(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            break;
        case WeightDtype::Q8_0:
            // H04 开关（默认 0）：开时切到 simdgroup 矩阵原语内核，关时现路径。
            if (rt::h04SimdgroupEnabled()) {
                st = rt::gemm_q8_0_simdgroup(cache, queues, w, x, y, n, rows, tokens, nullptr,
                                             task);
            } else {
                st = rt::gemm_q8_0(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            }
            break;
        case WeightDtype::IQ4_NL:
            st = rt::gemm_iq4_nl(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            break;
        case WeightDtype::Q4_K:
            // H04 开关（默认 0）：开时切到 simdgroup 矩阵原语内核，关时现路径。
            if (rt::h04SimdgroupEnabled()) {
                st = rt::gemm_q4_k_simdgroup(cache, queues, w, x, y, n, rows, tokens, nullptr,
                                             task);
            } else {
                st = rt::gemm_q4_k(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            }
            break;
        case WeightDtype::Q4_1:
            st = rt::gemm_q4_1(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
            break;
        default:
            return invalidArg("dtype", "未知权重 dtype", task);
    }
    if (st.code == rt::Status::Code::Ok) {
        return okStatus(task);
    }
    if (st.code == rt::Status::Code::InvalidArgument) {
        Qwen4expStatus out;
        out.code = Qwen4expCode::InvalidArgument;
        out.stage = "engine";
        out.object = "gemm";
        out.message = "gemm 参数被拒：" + st.message;
        out.task = std::string(task);
        out.runtime = st;
        return out;
    }
    return runtimeError(st, "gemm", task);
}

Qwen4expStatus hc_mix(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      const HcMixParams& params, rt::BufferId x, const HcMixWeights& weights,
                      rt::BufferId mixed, rt::BufferId inject, const HcMixTrace* trace,
                      std::string_view task) {
    // ---- 几何校验 ----
    if (params.n_embd == 0) {
        return invalidArg("n_embd", "n_embd 必须 >= 1", task);
    }
    if (params.hc < 2) {
        return invalidArg("hc", "hc 必须 >= 2（源码 qwen4exp.cpp:49 要求 hc > 1）", task);
    }
    if (params.hc_lr == 0) {
        return invalidArg("hc_lr", "hc_lr 必须 >= 1", task);
    }
    if (params.tokens == 0) {
        return invalidArg("tokens", "tokens 必须 >= 1（空输入不接受）", task);
    }
    if (params.n_embd > rt::kRmsnormLongMaxN) {
        return invalidArg("n_embd", "n_embd 超过 rmsnorm_long 上限 8192", task);
    }
    if (!(params.eps > 0.0f && params.eps == params.eps && params.eps <= 3.402823466e38f)) {
        return invalidArg("eps", "eps 必须为有限正数", task);
    }
    const std::uint64_t hcDim64 = mulU64(params.hc, params.n_embd);
    if (hcDim64 > rt::kRmsnormLongMaxN) {
        return invalidArg("hc_dim", "hc*n_embd 超过 8192（gemm/rmsnorm_long 的 n 上限）", task);
    }
    if (mulU64(params.tokens, params.hc) > 0xFFFFFFFFull ||
        static_cast<std::uint64_t>(params.tokens) * hcDim64 > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens 使内部下标超出 uint32 范围", task);
    }
    const std::uint32_t hc_dim = static_cast<std::uint32_t>(hcDim64);

    // ---- 开关（H03 ① / ③ / ② prenorm）----
    const bool fuseHc = h03_enabled(H03Switch::FuseHc) && weights.w_down_inject != 0;
    const bool fuseGate =
        !fuseHc && h03_enabled(H03Switch::FuseGate) &&
        (weights.down_dtype == WeightDtype::F32 || weights.down_dtype == WeightDtype::Q8_0 ||
         weights.down_dtype == WeightDtype::BF16);
    const bool prenorm = params.prenorm_xn != 0;

    // ---- 缓冲配对与别名 ----
    if (x == 0) {
        return invalidArg("x", "输入缓冲 x 不能为 0", task);
    }
    if (mixed == 0) {
        return invalidArg("mixed", "输出缓冲 mixed 不能为 0", task);
    }
    if (weights.w_norm == 0) {
        return invalidArg("weights.w_norm", "w_norm 不能为 0", task);
    }
    if (weights.w_up == 0) {
        return invalidArg("weights.w_up", "w_up 不能为 0", task);
    }
    if (!fuseHc && weights.w_down == 0) {
        return invalidArg("weights.w_down", "w_down 不能为 0", task);
    }
    if (fuseHc) {
        if (inject == 0) {
            return invalidArg("inject", "H03 FUSE_HC 路径需要 inject 缓冲（融合张量含 inject 行）",
                              task);
        }
    } else {
        if (weights.w_inject != 0 && inject == 0) {
            return invalidArg("inject", "w_inject != 0 时 inject 缓冲必填", task);
        }
        if (weights.w_inject == 0 && inject != 0) {
            return invalidArg("inject", "w_inject == 0 时不得传 inject（输出头最终 mix 只产 mixed）",
                              task);
        }
    }
    const rt::BufferId traceNorm = trace != nullptr ? trace->norm : 0;
    const rt::BufferId traceGate = trace != nullptr ? trace->gate : 0;
    if (prenorm && traceNorm != 0 && traceNorm != params.prenorm_xn) {
        return invalidArg("trace", "prenorm_xn 与 trace.norm 不同时，trace.norm 必须为 0 或等于 prenorm_xn",
                          task);
    }
    std::vector<rt::BufferId> all;
    all.push_back(x);
    all.push_back(mixed);
    if (inject != 0) all.push_back(inject);
    if (traceNorm != 0) all.push_back(traceNorm);
    if (traceGate != 0) all.push_back(traceGate);
    if (prenorm && params.prenorm_xn != traceNorm) all.push_back(params.prenorm_xn);
    all.push_back(weights.w_norm);
    if (fuseHc) {
        all.push_back(weights.w_down_inject);
    } else {
        all.push_back(weights.w_down);
        if (weights.w_inject != 0) all.push_back(weights.w_inject);
    }
    all.push_back(weights.w_up);
    for (std::size_t i = 0; i < all.size(); ++i) {
        for (std::size_t j = i + 1; j < all.size(); ++j) {
            if (all[i] == all[j]) {
                return invalidArg("buffers", "HC mix 的输入/输出/权重/中间出口缓冲必须两两不同",
                                  task);
            }
        }
    }

    // ---- 临时缓冲 ----
    TempAlloc temps;
    temps.pool = &pool;
    rt::BufferId xn = traceNorm;
    void* xnPtr = nullptr;
    if (prenorm) {
        xn = params.prenorm_xn;
    } else if (xn == 0) {
        Qwen4expStatus st =
            temps.allocFloats(mulU64(params.tokens, hc_dim), &xn, "xn", task, &xnPtr);
        if (!st.ok()) return st;
    }
    rt::BufferId gate = traceGate;
    if (gate == 0) {
        Qwen4expStatus st =
            temps.allocFloats(mulU64(params.tokens, hc_dim), &gate, "gate", task);
        if (!st.ok()) return st;
    }
    rt::BufferId loAct = 0;
    {
        Qwen4expStatus st =
            temps.allocFloats(mulU64(params.tokens, params.hc_lr), &loAct, "lo_act", task);
        if (!st.ok()) return st;
    }

    // 延迟批次（仅超内存路径 allowed）：rmsnorm → gemm_down → silu → gemm_up →
    // gate_mean → gemm_inject 全程 GPU 链、无 CPU 读，合并为一个 submitBatch，
    // 末尾一次 wait（同核同序，逐位一致）。
    rt::deferred::BatchScope batchScope(cache, queues, pool, task);

    // ---- ① grouped RMSNorm（qwen4exp.cpp:281-283；prenorm 时由调用方在前一步算好）----
    if (!prenorm) {
        RT_PROFILE_SCOPE("hc.mix.rmsnorm");
        const rt::Status st = rt::grouped_rmsnorm(cache, queues, x, xn, weights.w_norm,
                                                  params.n_embd, params.hc,
                                                  params.tokens * params.hc, params.eps, task);
        if (st.code != rt::Status::Code::Ok) {
            return runtimeError(st, "grouped_rmsnorm", task);
        }
        // 测试观察钩子：报告本调用实际使用的 xn（rmsnorm 输出；trace 缓冲无主机指针时跳过）。
        h03ReportArmed(static_cast<const float*>(xnPtr), params.tokens * hc_dim);
    } else {
        h03ObserverState().armLayer = -1;  // prenorm 路径由层侧显式报告
    }
    // ---- ② lo = silu(w_down · xn × 1/hc)（:285-286）----
    // ①H03 FUSE_HC：down 与 inject 一次 rows=hc_lr+hc gemm，再分段拆（前 hc_lr 列 silu、
    //  后 hc 列原样），分段语义由 hc_split_silu 保证。
    // ③H03 FUSE_GATE：未融合权重时把 silu 并进 down 投影尾端（F32/Q8_0）。
    if (fuseHc) {
        rt::BufferId fusedOut = 0;
        {
            Qwen4expStatus st = temps.allocFloats(
                mulU64(params.tokens, static_cast<std::uint32_t>(params.hc_lr + params.hc)),
                &fusedOut, "down_inject", task);
            if (!st.ok()) return st;
        }
        {
            RT_PROFILE_SCOPE("hc.mix.gemm_down_inject");
            Qwen4expStatus st = gemm_apply(weights.down_inject_dtype, cache, queues,
                                           weights.w_down_inject, xn, fusedOut, hc_dim,
                                           params.hc_lr + params.hc, params.tokens, task);
            if (!st.ok()) return st;
        }
        {
            RT_PROFILE_SCOPE("hc.mix.split_silu");
            const rt::Status st = rt::hc_split_silu(
                cache, queues, fusedOut, loAct, inject, params.hc_lr, params.hc, params.tokens,
                1.0f / static_cast<float>(params.hc), task);
            if (st.code != rt::Status::Code::Ok) {
                return runtimeError(st, "hc_split_silu", task);
            }
        }
    } else if (fuseGate) {
        RT_PROFILE_SCOPE("hc.mix.down_silu");
        const float scale = 1.0f / static_cast<float>(params.hc);
        rt::Status st;
        if (weights.down_dtype == WeightDtype::Q8_0) {
            st = rt::hc_down_silu_q8_0(cache, queues, weights.w_down, xn, loAct, hc_dim,
                                       params.hc_lr, params.tokens, scale, task);
        } else if (weights.down_dtype == WeightDtype::BF16) {
            st = rt::hc_down_silu_bf16(cache, queues, weights.w_down, xn, loAct, hc_dim,
                                       params.hc_lr, params.tokens, scale, task);
        } else {
            st = rt::hc_down_silu_f32(cache, queues, weights.w_down, xn, loAct, hc_dim,
                                      params.hc_lr, params.tokens, scale, task);
        }
        if (st.code != rt::Status::Code::Ok) {
            return runtimeError(st, "hc_down_silu", task);
        }
    } else {
        rt::BufferId lo = 0;
        {
            Qwen4expStatus st =
                temps.allocFloats(mulU64(params.tokens, params.hc_lr), &lo, "lo", task);
            if (!st.ok()) return st;
        }
        {
            RT_PROFILE_SCOPE("hc.mix.gemm_down");
            Qwen4expStatus st = gemm_apply(weights.down_dtype, cache, queues, weights.w_down, xn,
                                           lo, hc_dim, params.hc_lr, params.tokens, task);
            if (!st.ok()) return st;
        }
        {
            RT_PROFILE_SCOPE("hc.mix.silu_scale");
            const rt::Status st =
                rt::silu_scale(cache, queues, lo, loAct, params.tokens * params.hc_lr,
                               1.0f / static_cast<float>(params.hc), task);
            if (st.code != rt::Status::Code::Ok) {
                return runtimeError(st, "silu_scale", task);
            }
        }
    }
    // ---- ③ gate = w_up · lo（:287）----
    {
        RT_PROFILE_SCOPE("hc.mix.gemm_up");
        Qwen4expStatus st = gemm_apply(weights.up_dtype, cache, queues, weights.w_up, loAct, gate,
                                       params.hc_lr, hc_dim, params.tokens, task);
        if (!st.ok()) return st;
    }
    // ---- ④ mixed = mean_hc(xn × sigmoid(gate))（:298-311）----
    {
        RT_PROFILE_SCOPE("hc.mix.gate_mean");
        const rt::Status st = rt::hc_gate_mean(cache, queues, xn, gate, mixed, params.n_embd,
                                               params.hc, params.tokens, task);
        if (st.code != rt::Status::Code::Ok) {
            return runtimeError(st, "hc_gate_mean", task);
        }
    }
    // ---- ⑤ inject = w_inject · xn（:315-318，可选）----
    if (!fuseHc && weights.w_inject != 0) {
        RT_PROFILE_SCOPE("hc.mix.gemm_inject");
        Qwen4expStatus st =
            gemm_apply(weights.inject_dtype, cache, queues, weights.w_inject, xn, inject, hc_dim,
                       params.hc, params.tokens, task);
        if (!st.ok()) return st;
    }
    {
        const rt::Status bs = batchScope.commit();
        if (bs.code != rt::Status::Code::Ok) {
            return runtimeError(bs, "hc_mix.batch", task);
        }
    }
    return okStatus(task);
}

Qwen4expStatus hc_combine(rt::PipelineCache& cache, rt::QueueSet& queues,
                          const HcCombineParams& params, rt::BufferId residual,
                          rt::BufferId block_out, rt::BufferId inject, rt::BufferId cur,
                          std::string_view task) {
    if (params.n_embd == 0) {
        return invalidArg("n_embd", "n_embd 必须 >= 1", task);
    }
    if (params.hc < 2) {
        return invalidArg("hc", "hc 必须 >= 2（源码 qwen4exp.cpp:49 要求 hc > 1）", task);
    }
    if (params.tokens == 0) {
        return invalidArg("tokens", "tokens 必须 >= 1（空输入不接受）", task);
    }
    if (residual == 0 || block_out == 0 || inject == 0 || cur == 0) {
        return invalidArg(residual == 0 ? "residual"
                                        : (block_out == 0 ? "block_out"
                                                          : (inject == 0 ? "inject" : "cur")),
                          "HC combine 缓冲不能为 0", task);
    }
    if (residual == block_out || residual == inject || residual == cur || block_out == inject ||
        block_out == cur || inject == cur) {
        return invalidArg("buffers",
                          "HC combine 的 residual/block_out/inject/cur 必须两两不同", task);
    }
    const std::uint64_t total = mulU64(params.tokens, params.hc) * params.n_embd;
    if (total > 0xFFFFFFFFull || mulU64(params.tokens, params.hc) > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens 使内部下标超出 uint32 范围", task);
    }
    const rt::Status st = [&] {
        RT_PROFILE_SCOPE("hc.combine.gpu");
        return rt::hc_combine(cache, queues, residual, block_out, inject, cur, params.n_embd,
                              params.hc, params.tokens, task);
    }();
    if (st.code != rt::Status::Code::Ok) {
        return runtimeError(st, "hc_combine", task);
    }
    return okStatus(task);
}

Qwen4expStatus hc_combine_norm(rt::PipelineCache& cache, rt::QueueSet& queues,
                               const HcCombineParams& params, float eps, rt::BufferId residual,
                               rt::BufferId block_out, rt::BufferId inject, rt::BufferId gamma,
                               rt::BufferId cur, rt::BufferId xn, std::string_view task) {
    if (params.n_embd == 0) {
        return invalidArg("n_embd", "n_embd 必须 >= 1", task);
    }
    if (params.n_embd > rt::kRmsnormLongMaxN) {
        return invalidArg("n_embd", "n_embd 超过 rmsnorm_long 上限 8192", task);
    }
    if (params.hc < 2) {
        return invalidArg("hc", "hc 必须 >= 2（源码要求 hc > 1）", task);
    }
    if (params.tokens == 0) {
        return invalidArg("tokens", "tokens 必须 >= 1（空输入不接受）", task);
    }
    if (!(eps > 0.0f && eps == eps && eps <= 3.402823466e38f)) {
        return invalidArg("eps", "eps 必须为有限正数", task);
    }
    if (residual == 0 || block_out == 0 || inject == 0 || gamma == 0 || cur == 0 || xn == 0) {
        return invalidArg("buffers", "HC combine_norm 的 residual/block_out/inject/gamma/cur/xn 不能为 0",
                          task);
    }
    const std::uint64_t total = mulU64(params.tokens, params.hc) * params.n_embd;
    if (total > 0xFFFFFFFFull || mulU64(params.tokens, params.hc) > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens 使内部下标超出 uint32 范围", task);
    }
    const rt::Status st = [&] {
        RT_PROFILE_SCOPE("hc.combine_norm");
        return rt::hc_combine_norm(cache, queues, residual, block_out, inject, gamma, cur, xn,
                                   params.n_embd, params.hc, params.tokens, eps, task);
    }();
    if (st.code != rt::Status::Code::Ok) {
        return runtimeError(st, "hc_combine_norm", task);
    }
    return okStatus(task);
}

}  // namespace engine
