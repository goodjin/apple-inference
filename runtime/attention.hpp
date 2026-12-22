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
// §14.2 实测（本卡 selftest 的 rope-neox-imrope 用例）：E04 `rope_imrope` 在
// sections 退化 [32,0,0,0]、四轴同位置（pos = {p,p,p,p}，文本流广播口径）下
// 对 qwen3 全 64 维 NEOX（freq_base=1e6，p=0/1/7/100）与 Python NEOX 参照
// 一致（max_abs ≈ 9e-7，在冻结容差内）；sections=[11,11,10,0] 四轴同位置也
// 一致。qwen3 的 rope 走该退化调用即可，无需新内核。
//
// kv_state 交接约定（给 F05/F06）：
//   - 分配：由 Session / engine 按 Plan 的 kv 声明向 BufferPool 分配（大小 =
//     2·n_kv_heads·max_ctx·head_dim·4 字节；小模型 40 MB）；本模块不分配、不释放。
//   - 初始化 / 清空：Session 创建时与 Session::clear() 时把整块填 0（或 NaN
//     哨兵，F05 定），并把 position 归 0。未写入的位置不得被读到：decode 只读
//     [0..pos]，prefill 只读 [0, pos_start) 并写 [pos_start, pos_start+seq_len)。
//   - 单会话单写者：同一 Session 的写入（prefill 的追加与 F05 Append 的单 token
//     追加）必须串行，同一时刻不得有两个在途 dispatch 写同一 kv_state 区段。
//   - 并发只读：decode 只读 kv_state[0..pos]，在没有写入在途时可与其他只读
//     dispatch 并发（BufferRef 的 Access 记账由 QueueSet / BufferPool 管）。
//   - pos 范围：0 ≤ pos < max_ctx；prefill 要求 pos_start + seq_len ≤ max_ctx；
//     max_ctx 上限 2^24（小模型 context_length = 40960），元素数 ≤ 2^32−1。
//
// 缓冲归属与等待（Timeout 契约）：q / k / v / out / kv_state 都由调用方借还；
// 入口返回非 Ok（含 Timeout）时输出内容无意义、不得读。wait 返回 Timeout 时
// 批次仍在途、未 forget，**不代表 GPU 已停止写 out / kv_state**——调用方必须
// 等真实完成（再次 wait 或经批次完成回调）后才能 release out / kv_state，否则
// GPU 可能继续写已回收的缓冲。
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
// 注意：1024 / 256 / 2^24 是入口自设上限（保 uint32 下标与线程组宽度），不是
// 硬件约束；小模型实际值 14 Q / 2 KV、head_dim=64、max_ctx=40960 远低于它们。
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
