// engine/qwen4exp_moe.cpp —— G07：MoE 路由（gemm/gemv → CPU softmax/top-8/
// 重归一）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2、§5.3 G07、§7.2 G07、
// §10.1-⑦、§10.2-⑬、§10.2-⑳、§3.2 档 E。

#include "qwen4exp_moe.hpp"

#include "gemm.hpp"
#include "gemm_q4_k_simdgroup.hpp"
#include "gemm_q8_0_simdgroup.hpp"
#include "gemv.hpp"
#include "h04_switch.hpp"
#include "h06_switch.hpp"
#include "mul_mat_id_q4_k_simdgroup.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "profile.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

// H06 grouped：调用侧按 expert_id 聚合 ids（组按 expert_id 升序，组内 slot 升序，
// 每个 slot 恰好一次；slot = t*n_used + k）。稳定排序 O(S log S)，S = tokens*n_used。
// 纯 CPU，不碰 GPU；耗时由调用点记在 profile 的 moe.h06.group_plan。
void buildMoeGroupPlan(const std::uint32_t* ids, std::uint32_t tokens, std::uint32_t n_used,
                       rt::MoeGroupPlan& out) {
    const std::size_t total = static_cast<std::size_t>(tokens) * n_used;
    out.groups.clear();
    out.slots.resize(total);
    for (std::size_t s = 0; s < total; ++s) {
        out.slots[s] = static_cast<std::uint32_t>(s);
    }
    std::stable_sort(out.slots.begin(), out.slots.end(),
                     [ids](std::uint32_t a, std::uint32_t b) { return ids[a] < ids[b]; });
    std::size_t i = 0;
    while (i < total) {
        const std::uint32_t id = ids[out.slots[i]];
        std::size_t j = i + 1;
        while (j < total && ids[out.slots[j]] == id) {
            ++j;
        }
        rt::MoeExpertGroup g;
        g.expert_id = id;
        g.offset = static_cast<std::uint32_t>(i);
        g.count = static_cast<std::uint32_t>(j - i);
        out.groups.push_back(g);
        i = j;
    }
}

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
    {
        RT_PROFILE_SCOPE("moe.route.gemm");
        if (tokens == 1) {
            rs = rt::gemv_f32(cache, queues, ffn_gate_inp, cur, logitsId, n_embd, n_expert,
                              nullptr, task);
        } else {
            rs = rt::gemm_f32(cache, queues, ffn_gate_inp, cur, logitsId, n_embd, n_expert, tokens,
                              nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) {
        pool.release(logitsId, task);
        return runtimeError(rs, "logits", task);
    }

    // ---- CPU：softmax → top-8 → 重归一（共享存储，gemv/gemm 返回即完成）----
    {
        RT_PROFILE_SCOPE("moe.route.cpu_top8");
        out.tokens = tokens;
        out.n_expert = n_expert;
        out.top_k = top_k;
        const std::uint64_t totalOut =
            static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(top_k);
        out.expert_ids.resize(static_cast<std::size_t>(totalOut));
        out.weights.resize(static_cast<std::size_t>(totalOut));
        const float* logits = static_cast<const float*>(logitsPtr);
        rt::moe_route_cpu(logits, tokens, n_expert, top_k, out.expert_ids.data(),
                          out.weights.data());
    }

    pool.release(logitsId, task);
    return okStatus(task);
}

MoeStatus moe_experts(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      rt::BufferId cur, rt::BufferId ffn_gate_exps,
                      rt::BufferId ffn_up_exps, rt::BufferId ffn_down_exps,
                      rt::BufferId ffn_gate_inp_shexp, rt::BufferId ffn_gate_shexp,
                      rt::BufferId ffn_up_shexp, rt::BufferId ffn_down_shexp,
                      const std::uint32_t* expert_ids, const float* weights,
                      rt::BufferId ffn_out, std::uint32_t n_embd, std::uint32_t ff,
                      std::uint32_t tokens, std::uint32_t n_expert, std::uint32_t n_used,
                      std::string_view task) {
    // ---- 参数校验（不碰 GPU / 不借缓冲）----
    if (n_embd == 0 || n_embd > 8192) {
        return invalidArg("n_embd",
                          "n_embd 必须在 1..8192 内（实际 " + std::to_string(n_embd) + "）",
                          task);
    }
    if (ff == 0 || ff > 8192) {
        return invalidArg("ff", "ff 必须在 1..8192 内（实际 " + std::to_string(ff) + "）", task);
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
    if (n_used == 0 || n_used > 1024u) {
        return invalidArg("n_used",
                          "n_used 必须在 1..1024 内（实际 " + std::to_string(n_used) + "）", task);
    }
    const std::uint64_t T = tokens;
    const std::uint64_t used = n_used;
    if (T * n_embd > 0xFFFFFFFFull || T * ff > 0xFFFFFFFFull ||
        T * used * ff > 0xFFFFFFFFull || T * used * n_embd > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens·n_embd / tokens·ff / tokens·n_used·out 超过 2^32−1",
                          task);
    }
    if (cur == 0) return invalidArg("cur", "cur 缓冲 id 为 0", task);
    if (ffn_gate_exps == 0) return invalidArg("ffn_gate_exps", "ffn_gate_exps 缓冲 id 为 0", task);
    if (ffn_up_exps == 0) return invalidArg("ffn_up_exps", "ffn_up_exps 缓冲 id 为 0", task);
    if (ffn_down_exps == 0) {
        return invalidArg("ffn_down_exps", "ffn_down_exps 缓冲 id 为 0", task);
    }
    if (ffn_gate_inp_shexp == 0) {
        return invalidArg("ffn_gate_inp_shexp", "ffn_gate_inp_shexp 缓冲 id 为 0", task);
    }
    if (ffn_gate_shexp == 0) {
        return invalidArg("ffn_gate_shexp", "ffn_gate_shexp 缓冲 id 为 0", task);
    }
    if (ffn_up_shexp == 0) return invalidArg("ffn_up_shexp", "ffn_up_shexp 缓冲 id 为 0", task);
    if (ffn_down_shexp == 0) {
        return invalidArg("ffn_down_shexp", "ffn_down_shexp 缓冲 id 为 0", task);
    }
    if (ffn_out == 0) return invalidArg("ffn_out", "ffn_out 缓冲 id 为 0", task);
    if (expert_ids == nullptr) return invalidArg("expert_ids", "expert_ids 指针为空", task);
    if (weights == nullptr) return invalidArg("weights", "weights 指针为空", task);
    // 专家 id 越界（逐个查，带 (t, k)）。
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t id = expert_ids[static_cast<std::size_t>(t) * n_used + k];
            if (id >= n_expert) {
                return invalidArg("expert_ids",
                                  "expert_ids[" + std::to_string(t) + "][" +
                                      std::to_string(k) + "] = " + std::to_string(id) +
                                      " 越界：专家号必须在 [0, " + std::to_string(n_expert) +
                                      ") 内",
                                  task);
            }
        }
    }

    // ---- H06 grouped：调用侧按 expert_id 聚合 ids（一次性，gate/up/down 共用）----
    // H06 生效且 tokens ≥ 阈值（设计 N2：T=5 默认关）才分组；关态/低 T 不建计划，
    // 下面 mulMatIdQ4K 仍走 H05/H04/G10 原路径（零变化）。
    // 阈值语义（找茬 N2）：这里的 tokens 是**单次 moe_experts 调用（一次 append /
    // 一个 prefill chunk）的 tokens**，不是会话绝对位置；J04 分块预填的块大小
    // 建议 ≥8（块 = append 调用）才能启用聚组，否则静默走 H05 路径。
    rt::MoeGroupPlan groupPlan;
    const bool grouped = rt::h06GroupActive(tokens);
    if (grouped) {
        RT_PROFILE_SCOPE("moe.h06.group_plan");
        buildMoeGroupPlan(expert_ids, tokens, n_used, groupPlan);
    }

    // ---- 临时缓冲（10 块；任一失败按已借列表逆序归还）----
    std::vector<rt::BufferId> temps;
    const std::string_view poolTask = task;
    auto allocTemp = [&](std::uint64_t bytes, const char* what, rt::BufferId& outId) -> rt::Status {
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        rt::Status st = pool.allocate(desc, outId, ptr, outBytes, poolTask);
        if (st.code == rt::Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            st.message = std::string("moe_experts: 临时缓冲 ") + what + " 分配失败：" + st.message;
        }
        return st;
    };
    auto releaseTemps = [&]() {
        for (auto it = temps.rbegin(); it != temps.rend(); ++it) {
            pool.release(*it, poolTask);
        }
        temps.clear();
    };

    const std::uint64_t ffnSlots = T * used * ff;    // gate/up/swiglu：每 (t,k) 行
    const std::uint64_t downSlots = T * used * n_embd;
    const std::uint64_t shexpSlots = T * ff;
    const std::uint64_t outElems = T * n_embd;
    rt::BufferId gateE = 0, upE = 0, hE = 0, downE = 0;
    rt::BufferId sGate = 0, sUp = 0, sH = 0, sVal = 0;
    rt::BufferId sigBuf = 0, wBuf = 0;
    rt::Status rs = allocTemp(ffnSlots * sizeof(float), "gateE", gateE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(ffnSlots * sizeof(float), "upE", upE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(ffnSlots * sizeof(float), "hE", hE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(downSlots * sizeof(float), "downE", downE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sGate", sGate);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sUp", sUp);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sH", sH);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(outElems * sizeof(float), "sVal", sVal);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(T * sizeof(float), "sig", sigBuf);
    void* wPtr = nullptr;
    if (rs.code == rt::Status::Code::Ok) {
        rt::BufferDesc desc;
        desc.bytes = T * used * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::Bytes outBytes = 0;
        rs = pool.allocate(desc, wBuf, wPtr, outBytes, poolTask);
        if (rs.code == rt::Status::Code::Ok) {
            temps.push_back(wBuf);
            std::memcpy(wPtr, weights, static_cast<std::size_t>(T * used) * sizeof(float));
        } else {
            rs.message = "moe_experts: 临时缓冲 wBuf 分配失败：" + rs.message;
        }
    }
    if (rs.code != rt::Status::Code::Ok) {
        releaseTemps();
        return runtimeError(rs, "temps", task);
    }

    auto fail = [&](const rt::Status& err, const char* object) -> MoeStatus {
        releaseTemps();
        return runtimeError(err, object, task);
    };

    // H04 开关（默认 0）：开时 mul_mat_id 的内层 Q4_K 内核换成 simdgroup 矩阵原语
    // （同样的切片/拷贝调度，只换内核，见 runtime/gemm_q4_k_simdgroup.hpp）。
    auto mulMatIdQ4K = [&](rt::BufferId w, rt::BufferId xs, rt::BufferId ys, std::uint32_t inDim,
                           std::uint32_t outDim, std::uint32_t xUsed) {
        // H06 grouped 优先：聚组路径取代逐 (token×专家) 派发（与 H05 合批是两个
        // 互斥的 MoE 调度模式；H06 关时下面 H04 / H05 / G10 路径逐句不变）。
        if (grouped) {
            return rt::mul_mat_id_q4_k_grouped(cache, queues, pool, w, xs, ys, groupPlan, inDim,
                                               outDim, n_expert, n_used, tokens, xUsed, task);
        }
        if (rt::h04SimdgroupEnabled()) {
            return rt::mul_mat_id_q4_k_simdgroup(cache, queues, pool, w, xs, ys, expert_ids,
                                                 inDim, outDim, n_expert, n_used, tokens, xUsed,
                                                 task);
        }
        return rt::mul_mat_id_q4_k(cache, queues, pool, w, xs, ys, expert_ids, inDim, outDim,
                                   n_expert, n_used, tokens, xUsed, task);
    };

    // ---- 1. 被选专家 gate / up（Q4_K mul_mat_id，x_used=1：所有 slot 共用 cur 行）----
    {
        RT_PROFILE_SCOPE("moe.mulmatid.gate");
        rs = mulMatIdQ4K(ffn_gate_exps, cur, gateE, n_embd, ff, 1u);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_exps");
    {
        RT_PROFILE_SCOPE("moe.mulmatid.up");
        rs = mulMatIdQ4K(ffn_up_exps, cur, upE, n_embd, ff, 1u);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_up_exps");

    // ---- 2. swiglu（无 clamp）----
    {
        RT_PROFILE_SCOPE("moe.swiglu");
        rs = rt::moe_swiglu(cache, queues, gateE, upE, hE, static_cast<std::uint32_t>(ffnSlots),
                            task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "swiglu");

    // ---- 3. 被选专家 down（x_used=n_used：每 slot 一行 swiglu 输出）----
    {
        RT_PROFILE_SCOPE("moe.mulmatid.down");
        rs = mulMatIdQ4K(ffn_down_exps, hE, downE, ff, n_embd, n_used);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_down_exps");

    // ---- 4. 共享专家（Q8_0 二维权重；T=1 gemv / T>1 gemm，照 G07 分派）----
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_gate");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff, nullptr,
                               task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff, tokens,
                               nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_up");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, tokens, nullptr,
                               task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_up_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.swiglu");
        rs = rt::moe_swiglu(cache, queues, sGate, sUp, sH,
                            static_cast<std::uint32_t>(shexpSlots), task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "shexp_swiglu");
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_down");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd, tokens,
                               nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_down_shexp");

    // ---- 5. 共享门：sigmoid(ffn_gate_inp_shexp · cur)（无 clamp）----
    {
        RT_PROFILE_SCOPE("moe.shexp.sigmoid");
        rs = rt::moe_shexp_gate(cache, queues, cur, ffn_gate_inp_shexp, sigBuf, n_embd, tokens,
                                task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_inp_shexp");

    // ---- 6. 加权合并（slot 0→n_used−1，路由顺序）+ 共享项 ----
    {
        RT_PROFILE_SCOPE("moe.merge");
        rs = rt::moe_merge(cache, queues, downE, wBuf, sVal, sigBuf, ffn_out, n_embd, n_used,
                           tokens, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_out");

    releaseTemps();
    return okStatus(task);
}

}  // namespace engine
