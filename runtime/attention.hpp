// runtime/attention.hpp —— F04 因果注意力的产品入口（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§6.1（语义）、§6.2（内核
// 策略：新建 MSL 内核、在线 softmax）、§6.3（KV 布局）、§9.1（分层判据）。
//
// 两个内核：
//   - attention_prefill：seq_len ≥ 1 个查询位置（pos_start .. pos_start+seq_len−1）。
//     先把本块的 k/v 逐位写进 kv_state 的 [pos_start, pos_start+seq_len) 段，再对
//     每个位置 t 做因果注意力：只看 kv 位置 p ≤ pos_start+t。p < pos_start 的
//     K/V 读 kv_state；p ∈ [pos_start, pos_start+t] 的 K/V 读入参 k/v（与写入
//     kv_state 的值逐位相同）。同一 dispatch 内写区段 [pos_start, pos_start+seq_len)
//     与读区段 [0, pos_start) 不重叠，无数据竞争。
//   - attention_decode：单 token（位置 pos），只读 kv_state[0..pos]（含 pos），
//     不写 kv_state（追加由调用方 / 后续 Append 完成）。
//
// kv_state 是 Session 资源，不是 Plan 的 Scratch 槽位（设计 §6.2 N7）：由 engine
// 持有并作为实参传给本模块；本模块不分配、不释放任何缓冲。布局（§6.3）：
//   [2, n_kv_heads, max_ctx, head_dim] f32 行主序，kind 0 = K、kind 1 = V；
//   元素 (kind, kv_head, pos, d) 的线性下标 =
//     (((kind * n_kv_heads + kv_head) * max_ctx + pos) * head_dim + d)。
// 小模型：[2, 2, 40960, 64] f32 = 40 MB。
//
// q/k/v/out 的布局：
//   q   [seq_len, n_heads, head_dim] f32（已 norm + rope）
//   k/v [seq_len, n_kv_heads, head_dim] f32（已 norm + rope）
//   out [seq_len, n_heads, head_dim] f32
//   decode 的 q / out 是 [1, n_heads, head_dim]（等价 [n_heads, head_dim]）。
//
// 数值口径（§6.1）：在线 softmax（MAX 归约 + exp/sum，f32 累加，在线重标定；
// 与 gguf/scalar/softmax.py 的「MAX 归约 + exp/sum」定义一致，f64 参照见
// tests/runtime/f04_attention/）；因果掩码 p ≤ pos_start+t（j ≤ i）；GQA 映射
// kv_head = q_head / (n_heads / n_kv_heads)；scale 由调用方传（小模型
// 1/sqrt(64) = 0.125）。head_dim 通用（1..256），内核内不做 norm / rope。
//
// 缓冲由调用方持有：调用方向 BufferPool 借（allocate），入口返回后才 release；
// 入口返回非 Ok 时输出缓冲内容无意义、不得读（与 E04/E06 同口径）。
#ifndef RT_ATTENTION_HPP
#define RT_ATTENTION_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>

namespace rt {

// 等真实完成的等待上限（与 E04/E06 同口径）。
inline constexpr std::uint64_t kAttentionWaitTimeoutMs = 60000;

// 参数上限（提交前校验用；全部在碰 GPU 之前以 InvalidArgument(stage="queue")
// 拒收）：n_heads / n_kv_heads ∈ [1, 1024] 且 n_kv_heads ≤ n_heads、
// n_heads % n_kv_heads == 0；head_dim ∈ [1, 256]；max_ctx ∈ [1, 2^24]；
// scale 有限且 > 0；q/k/v/out 与 kv_state 的元素数 ≤ 2^32−1（MSL 用 uint 下标）。
//
// 因果 prefill（含 KV 追加）：对 t ∈ [0, seq_len) 计算
//   out[t, h, :] = softmax_{p ≤ pos_start+t}( scale · q[t,h,:] · K[p, kvh, :] ) · V[p, kvh, :]
// 其中 kvh = h / (n_heads / n_kv_heads)，K/V 在 p ≥ pos_start 时取入参 k/v，
// 在 p < pos_start 时取 kv_state；同时把 k/v[t] 写入 kv_state[pos_start+t]。
//   - 校验（InvalidArgument(stage="queue")）：n_heads / n_kv_heads 整除与上限、
//     head_dim、max_ctx、scale、seq_len ≥ 1、pos_start+seq_len ≤ max_ctx（64 位
//     算）、元素数上限、q / k / v / kv_state / out 五块两两不同。
//   - 失败路径不碰 GPU（缓存计数与在途计数不变）。
Status attention_prefill(PipelineCache& cache, QueueSet& queues,
                         BufferId q, BufferId k, BufferId v, BufferId kv_state, BufferId out,
                         std::uint32_t n_heads, std::uint32_t n_kv_heads,
                         std::uint32_t head_dim, std::uint32_t max_ctx,
                         std::uint32_t pos_start, std::uint32_t seq_len, float scale,
                         std::string_view task = {});

// 单 token 因果注意力（decode）：位置 pos，只读 kv_state[0..pos]（含 pos），
// 不写 kv_state。
//   out[h, :] = softmax_{p ≤ pos}( scale · q[h,:] · K[p, kvh, :] ) · V[p, kvh, :]
//   - 校验（InvalidArgument(stage="queue")）：同上的形状 / scale 规则、pos < max_ctx、
//     q / kv_state / out 三块两两不同。
Status attention_decode(PipelineCache& cache, QueueSet& queues,
                        BufferId q, BufferId kv_state, BufferId out,
                        std::uint32_t n_heads, std::uint32_t n_kv_heads,
                        std::uint32_t head_dim, std::uint32_t max_ctx, std::uint32_t pos,
                        float scale, std::string_view task = {});

}  // namespace rt

#endif  // RT_ATTENTION_HPP
