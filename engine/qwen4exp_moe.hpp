// engine/qwen4exp_moe.hpp —— G07：MoE 路由（分数 + 选取 + 权重归一）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.2（ffn_gate_inp [2048,256]
// F32）、§5.2 MoE 路由行、§5.3 G07 行、§7.2 G07 行、§10.1-⑦（并列冻结规则）、
// §10.2-⑬（softmax 在 CPU 算）、§10.2-⑳（手算锚点）、§3.2 档 E（精确比较）。
//
// 范围：路由分数（gemm/gemv 2048→256）+ softmax（256 路）+ top-8 选取 +
// 重归一（权重和 clamp 2^-14）。**不做**专家前向/合 并（G08）、不做共享专家
// （G08）、不读 GGUF（权重缓冲由调用方持有，G09 传入）。
//
// 流程（moe_route）：
//   1. 路由 logits：T=1 走 E05 rt::gemv_f32，T>1 走 E06 rt::gemm_f32
//      （ffn_gate_inp [n_expert, n_embd] F32 权重 × cur [T, n_embd] → logits
//      [T, n_expert]，缓冲池临时缓冲，Shared 存储，gemm/gemv 返回即完成）；
//   2. softmax + top-8 + 重归一在 CPU（v1 决策，见 runtime/qwen4exp_kernels_moe
//      .hpp），按冻结参照 gguf/scalar/moe_route.py 的 f64 运算顺序复刻，输出
//      float32 权重（= float32(参照) 逐位一致）与整数专家 ID。
//
// 并列规则（§10.1-⑦）：按 (-prob, index) 排序 —— 权重降序、并列索引小者
// 优先（冻结，与 moe_route.py 一致）。llama.cpp ggml_argsort_top_k 用
// std::sort(DESC)，对并列元素的相对顺序未定义（实测选索引大者），与冻结规则
// 「索引小者优先」不一致；G07/G08 不走 llama.cpp 式 argsort（本实现用显式
// (-prob, index) comparator + partial_sort，参照用 key=(-prob, index)），若将来
// 改走 llama.cpp 式 argsort 需先钉死并列口径。
//
// 档 E「逐位相等」的前提声明（评审 N1 / 找茬观察1）：
//   - 逐位相等只承诺「给定 logits 之后的路由数学段」（softmax / top-8 / 重归一），
//     且成立前提是输入 logits 为精确值——本卡测试用整数权重与输入把点积钉成
//     精确整数（|logit| ≤ 2048·6 = 12288 < 2^24，f32 乘加无舍入），GPU gemv/gemm
//     算出的 f32 logits 与参照对同一组 f32 logits 现算的 logits 逐位相同；
//   - 真实推理路径（G09 传入真实量化权重）上 logits 由 GPU 按量化权重做 f32 分块
//     累加得到，与参照 f32 顺序累加舍入路径不同 → logits 不会逐位相等，那条路径
//     按档 A（rtol/atol）比对，属 G09 端到端对拍，不在本卡承诺内；
//   - 等价性论证依赖 softmax 概率全正且同量级。参照 weights_sum 用 Python 内置
//     sum（CPython 3.12+ 对浮点做 Neumaier 补偿求和），本实现按选中顺序累加；
//     两者在本卡覆盖的测试向量上一致（测试逐位验证），一般输入下末位可能不同，
//     届时按档 A。若将来 MoE 权重分布出现负概率或异量级，等价性论证需重做。
//
// 错误返回（contracts.md「错误带对象定位」）：MoeStatus{code, stage, object,
// task="g07.moe", message, runtime}；来自底层 rt 的错误原样保留在 runtime。
#ifndef ENGINE_QWEN4EXP_MOE_HPP
#define ENGINE_QWEN4EXP_MOE_HPP

#include "buffer.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// 主模型常量（模型 KV：expert_count=256、expert_used_count=8）。
inline constexpr std::uint32_t kQwen4NExpert = 256;
inline constexpr std::uint32_t kQwen4NExpertUsed = 8;

enum class MoeCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    RuntimeError,
};

// "OK" / "INVALID_ARGUMENT" / "RUNTIME_ERROR"。
const char* to_string(MoeCode code);

struct MoeStatus {
    MoeCode code = MoeCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task = "g07.moe";
    std::string message;
    rt::Status runtime;  // 来自 rt 的错误原样保留（否则为默认 Ok）

    bool ok() const { return code == MoeCode::Ok; }
};

// 路由输出：[tokens, top_k] 行主序。expert_ids 为 uint32（0..n_expert-1），
// weights 为 f32（已重归一并 clamp）；每行按权重降序、并列索引升序。
struct MoeRouteResult {
    std::uint32_t tokens = 0;
    std::uint32_t n_expert = 0;
    std::uint32_t top_k = 0;
    std::vector<std::uint32_t> expert_ids;  // [tokens * top_k]
    std::vector<float> weights;             // [tokens * top_k]
};

// 纯 CPU 入口（host logits 指针，不碰 GPU）：对每个 token 做 softmax →
// top-k（并列索引小者优先）→ 重归一（权重和 clamp 2^-14）。logits 为
// [tokens, n_expert] 行主序 float32。失败（空指针/维度非法/溢出）返回
// InvalidArgument（stage="engine"，object 指出参数名），out 清空。
MoeStatus moe_route_logits(const float* logits, std::uint32_t tokens, std::uint32_t n_expert,
                           std::uint32_t top_k, MoeRouteResult& out,
                           std::string_view task = "g07.moe");

// GPU 调度入口：cur [tokens, n_embd] f32（路由输入，G09 传 ffn 侧 hc_mixed）、
// ffn_gate_inp [n_expert, n_embd] f32；输出 out（见上）。内部向 pool 借一块
// [tokens, n_expert] f32 的 logits 缓冲，返回前归还。
// 参数约束：1 ≤ n_embd ≤ 8192、1 ≤ tokens ≤ 2097152、1 ≤ n_expert ≤ 1048576、
// 1 ≤ top_k ≤ n_expert、tokens·n_embd / tokens·n_expert ≤ 2^32−1；
// 违反返回 InvalidArgument，不碰 GPU。底层 gemv/gemm 失败返回 RuntimeError
// （runtime 字段保留原错误）。
MoeStatus moe_route(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                    rt::BufferId cur, rt::BufferId ffn_gate_inp,
                    std::uint32_t n_embd, std::uint32_t tokens, MoeRouteResult& out,
                    std::uint32_t n_expert = kQwen4NExpert,
                    std::uint32_t top_k = kQwen4NExpertUsed,
                    std::string_view task = "g07.moe");

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_MOE_HPP
