// engine/qwen4exp_moe.cpp —— G07：MoE 路由（gemm/gemv → CPU softmax/top-8/
// 重归一）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2、§5.3 G07、§7.2 G07、
// §10.1-⑦、§10.2-⑬、§10.2-⑳、§3.2 档 E。

#include "qwen4exp_moe.hpp"

#include "gemm.hpp"
#include "gemv.hpp"
#include "qwen4exp_kernels_moe.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

namespace engine {

namespace {

MoeStatus okStatus(std::string_view task) {
    MoeStatus st;
    st.task = std::string(task);
    return st;
}

MoeStatus invalidArg(std::string object, std::string message, std::string_view task) {
    MoeStatus st;
    st.code = MoeCode::InvalidArgument;
    st.stage = "engine";
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

MoeStatus runtimeError(const rt::Status& rs, std::string object, std::string_view task) {
    MoeStatus st;
    st.code = MoeCode::RuntimeError;
    st.stage = "gpu";
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = rs.message;
    st.runtime = rs;
    return st;
}

// 结果清空（失败路径不留半成品）。
void clearResult(MoeRouteResult& out) { out = MoeRouteResult{}; }

}  // namespace

const char* to_string(MoeCode code) {
    switch (code) {
        case MoeCode::Ok:
            return "OK";
        case MoeCode::InvalidArgument:
            return "INVALID_ARGUMENT";
        case MoeCode::RuntimeError:
            return "RUNTIME_ERROR";
    }
    return "UNKNOWN";
}

MoeStatus moe_route_logits(const float* logits, std::uint32_t tokens, std::uint32_t n_expert,
                           std::uint32_t top_k, MoeRouteResult& out, std::string_view task) {
    clearResult(out);
    if (logits == nullptr) {
        return invalidArg("logits", "logits 指针为空", task);
    }
    if (tokens == 0) {
        return invalidArg("tokens", "tokens 必须 ≥ 1", task);
    }
    if (n_expert == 0) {
        return invalidArg("n_expert", "n_expert 必须 ≥ 1", task);
    }
    if (top_k == 0 || top_k > n_expert) {
        return invalidArg("top_k",
                          "top_k 必须在 1..n_expert 内（n_expert=" +
                              std::to_string(n_expert) + "，top_k=" +
                              std::to_string(top_k) + "）",
                          task);
    }
    const std::uint64_t totalIn =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(n_expert);
    const std::uint64_t totalOut =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(top_k);
    if (totalIn > std::numeric_limits<std::size_t>::max() ||
        totalOut > std::numeric_limits<std::size_t>::max()) {
        return invalidArg("tokens", "tokens·n_expert / tokens·top_k 超出 size_t", task);
    }
    out.tokens = tokens;
    out.n_expert = n_expert;
    out.top_k = top_k;
    out.expert_ids.resize(static_cast<std::size_t>(totalOut));
    out.weights.resize(static_cast<std::size_t>(totalOut));
    rt::moe_route_cpu(logits, tokens, n_expert, top_k, out.expert_ids.data(),
                      out.weights.data());
    return okStatus(task);
}

MoeStatus moe_route(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                    rt::BufferId cur, rt::BufferId ffn_gate_inp, std::uint32_t n_embd,
                    std::uint32_t tokens, MoeRouteResult& out, std::uint32_t n_expert,
                    std::uint32_t top_k, std::string_view task) {
    clearResult(out);
    // ---- 参数校验（不碰 GPU）----
    if (n_embd == 0 || n_embd > 8192) {
        return invalidArg("n_embd",
                          "n_embd 必须在 1..8192 内（实际 " + std::to_string(n_embd) + "）",
                          task);
    }
    if (tokens == 0 || tokens > 2097152u) {
        return invalidArg("tokens",
                          "tokens 必须在 1..2097152 内（实际 " + std::to_string(tokens) + "）",
                          task);
    }
    if (n_expert == 0 || n_expert > 1048576u) {
        return invalidArg("n_expert",
                          "n_expert 必须在 1..1048576 内（实际 " + std::to_string(n_expert) +
                              "）",
                          task);
    }
    if (top_k == 0 || top_k > n_expert) {
        return invalidArg("top_k",
                          "top_k 必须在 1..n_expert 内（n_expert=" +
                              std::to_string(n_expert) + "，top_k=" + std::to_string(top_k) +
                              "）",
                          task);
    }
    if (static_cast<std::uint64_t>(tokens) * n_embd > 0xFFFFFFFFull ||
        static_cast<std::uint64_t>(tokens) * n_expert > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens·n_embd 或 tokens·n_expert 超过 2^32−1", task);
    }
    if (cur == 0) {
        return invalidArg("cur", "cur 缓冲 id 为 0", task);
    }
    if (ffn_gate_inp == 0) {
        return invalidArg("ffn_gate_inp", "ffn_gate_inp 缓冲 id 为 0", task);
    }

    // ---- logits 临时缓冲 [tokens, n_expert] f32 ----
    const std::uint64_t logitsBytes =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(n_expert) * sizeof(float);
    rt::BufferId logitsId = 0;
    void* logitsPtr = nullptr;
    rt::Bytes outBytes = 0;
    {
        rt::BufferDesc desc;
        desc.bytes = logitsBytes;
        desc.access = rt::Access::ReadWrite;
        const rt::Status alloc = pool.allocate(desc, logitsId, logitsPtr, outBytes, task);
        if (alloc.code != rt::Status::Code::Ok) {
            return runtimeError(alloc, "logits", task);
        }
    }

    // ---- 路由 logits：T=1 gemv_f32（E05），T>1 gemm_f32（E06）----
    rt::Status rs;
    if (tokens == 1) {
        rs = rt::gemv_f32(cache, queues, ffn_gate_inp, cur, logitsId, n_embd, n_expert, nullptr,
                          task);
    } else {
        rs = rt::gemm_f32(cache, queues, ffn_gate_inp, cur, logitsId, n_embd, n_expert, tokens,
                          nullptr, task);
    }
    if (rs.code != rt::Status::Code::Ok) {
        pool.release(logitsId, task);
        return runtimeError(rs, "logits", task);
    }

    // ---- CPU：softmax → top-8 → 重归一（共享存储，gemv/gemm 返回即完成）----
    out.tokens = tokens;
    out.n_expert = n_expert;
    out.top_k = top_k;
    const std::uint64_t totalOut =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(top_k);
    out.expert_ids.resize(static_cast<std::size_t>(totalOut));
    out.weights.resize(static_cast<std::size_t>(totalOut));
    const float* logits = static_cast<const float*>(logitsPtr);
    rt::moe_route_cpu(logits, tokens, n_expert, top_k, out.expert_ids.data(), out.weights.data());

    pool.release(logitsId, task);
    return okStatus(task);
}

}  // namespace engine
