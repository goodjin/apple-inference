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


// ---- G06：QSA 稀疏注意力读取（top_k 选中集合 ∩ 因果遮罩） ----
//
// 语义同 attention_prefill / attention_decode 的在线 softmax（f32 累加、MAX
// 归约 + exp/sum、GQA kvh = h / (n_heads / n_kv_heads)），只把可见集合改为
// 「top_k 选中 cell ∩ 因果可见（cell ≤ 当前查询位置）」：
//   - 稀疏遮罩（块边界 mask）：只有 top_k 选中的 cell 参与（G05 的整块选择
//     保证选中集合落在块边界上；内核按 cell 下标读取，不重算块）；
//   - 因果遮罩：选中 cell 里 > 当前查询位置的被跳过——未来 token 不影响过去。
//   top_k 布局：u32 下标，prefill [seq_len, top_width]（行 t 是查询位置
//   pos_start+t 的选中 cell 列表，按 qsa_top_k 输出顺序），decode [top_width]。
//   - 顺序契约（G06 找茬 B2）：top_k 缓冲的行顺序 = G05 qsa_top_k 的输出顺序
//     （std::sort 冻结、同分取低 index）；在线 softmax 按该顺序做 f32 累加，
//     结果对累加顺序敏感。调用方（G09）不得重排或去重选中集合。
//   - 未满尾块 cell（G06 找茬 B1）：选中集合里的 cell 一律按自己的下标读
//     K/V；尾块 cell 也读它自己写入的真实 K/V，**不钳到 cell 0**（源码
//     qwen4exp.cpp:751-764 在 mask 上置 0 后直接读 get_k/get_v 的这些 cell；
//     「尾块成员取 cell 0」只发生在 indexer 池化键的 blk_cells，与 attention
//     无关）。
//   - kv_state 写一致性（找茬 N1）：prefill 写 kv_state[pos_start, pos_start+
//     seq_len) 并读 [0, pos_start+seq_len)；调用方保证 [0, pos_start) 已由先前
//     prefill 填好且 pos_start 单调递增不重叠。decode 只读不写，要求 [0, pos]
//     已填好。
//   - 分层校验（评审 N1）：engine/qwen4exp_qsa.cpp 的 validateSparseGeom 与本
//     文件 qsaValidate 规则重复是信任边界（stage="engine" / "queue"），有意为之。
//   cell < pos_start 的 K/V 读 kv_state；cell ∈ [pos_start, pos_start+seq_len)
//   的 K/V 读入参 k/v（同 attention_prefill，写区 [pos_start, pos_start+seq_len)
//   与读区 [0, pos_start) 不重叠，无数据竞争）。prefill 仍把 k/v 写入
//   kv_state[pos_start, pos_start+seq_len)；decode 只读 kv_state、不写。
//   无可见 cell 的 (t, h) 输出 0（确定性；正常 G05 选择下当前或过去 cell
//   总在选中集里；engine 层已先拒收 top_width == 0）。
//   校验：同 attention_prefill/decode（形状 / scale / 元素数上限），另加
//   top_width ∈ [1, max_ctx]、缓冲两两不同（含 top_k）。
Status attention_qsa_prefill(PipelineCache& cache, QueueSet& queues,
                             BufferId q, BufferId k, BufferId v, BufferId kv_state,
                             BufferId top_k, BufferId out,
                             std::uint32_t n_heads, std::uint32_t n_kv_heads,
                             std::uint32_t head_dim, std::uint32_t max_ctx,
                             std::uint32_t pos_start, std::uint32_t seq_len,
                             std::uint32_t top_width, float scale,
                             std::string_view task = {});

// QSA 稀疏注意力单 token（decode）：位置 pos，只读 kv_state[0..pos] 中
// top_k 选中的 cell（cell > pos 跳过），不写 kv_state。
//   out[h, :] = softmax_{c ∈ top_k, c ≤ pos}( scale · q[h,:] · K[c, kvh, :] ) · V[c, kvh, :]
Status attention_qsa_decode(PipelineCache& cache, QueueSet& queues,
                            BufferId q, BufferId kv_state, BufferId top_k, BufferId out,
                            std::uint32_t n_heads, std::uint32_t n_kv_heads,
                            std::uint32_t head_dim, std::uint32_t max_ctx, std::uint32_t pos,
                            std::uint32_t top_width, float scale,
                            std::string_view task = {});

// ---- J01：QSA 稀疏注意力的分页变体（纯追加；E 冻结路径零改动） ----
//
// 背景（design/J-engine.md v2 §2.2）：既有 QSA 内核对 kv_state 的行跨距是整块
// 缓冲的 max_ctx。页化后一页只有 row_stride 个 token 行（页内布局同整块缓冲的
// 前缀：[2, n_kv_heads, row_stride, head_dim] f32，行主序），跨距由 row_stride
// 给出；既有入口/内核一行不动，本段全部是新函数与新 MSL 内核。
//
// 页化稀疏注意力按「top_k 选中集合的原始顺序」逐段累加（G06 冻结顺序：在线
// softmax 对累加顺序敏感，不得按页重排）。调用方把 top_k 按「连续落在同一页」
// 切成若干段（run），每段调用一次：
//   - 第一段：attention_qsa_prefill_paged（把当前 token 的 k/v 行写入 kv_page 的
//     页内行 pos − page_base，然后对 top_k[top_start, top_start+top_count) 累加）；
//   - 后续段：attention_qsa_decode_paged（不写 kv_page，只对下一段 top_k 累加）。
// 跨段状态放在调用方提供的 state 缓冲 [n_heads, 3, head_dim] f32（每头三行：
// acc / m / l，均按线程列 d 独立存放——同一线程只读写自己的列，段间无需屏障；
// l==0 表示尚无可见 cell）。flags 位：
//   kAttentionQsaPagedFirst：本段是首段（state 初始化，不读旧 state）；
//   kAttentionQsaPagedLast ：本段是末段（写 out[h, :] = have ? acc/l : 0）。
// 段内累加顺序、在线 softmax 公式、GQA 映射、点积 dd 升序与既有 QSA 内核一致；
// 单段覆盖全部 top_k 时（row_stride=max_ctx、page_base=0）与既有内核逐位一致。
inline constexpr std::uint32_t kAttentionQsaPagedFirst = 1u << 0;
inline constexpr std::uint32_t kAttentionQsaPagedLast = 1u << 1;

// 把单 token 的 k/v（[n_kv_heads, head_dim] f32）写入 KV 页的第 row 行
// （0 ≤ row < row_stride；页布局 [2, n_kv_heads, row_stride, head_dim]）。
Status attention_qsa_kv_write_paged(PipelineCache& cache, QueueSet& queues, BufferId k,
                                    BufferId v, BufferId kv_page, std::uint32_t n_kv_heads,
                                    std::uint32_t head_dim, std::uint32_t row_stride,
                                    std::uint32_t row, std::string_view task = {});

// 页化 QSA prefill（单查询位置 seq_len==1）：写 k/v 行 + 对一段 top_k 累加。
Status attention_qsa_prefill_paged(PipelineCache& cache, QueueSet& queues, BufferId q,
                                   BufferId k, BufferId v, BufferId kv_page, BufferId top_k,
                                   BufferId out, BufferId state, std::uint32_t n_heads,
                                   std::uint32_t n_kv_heads, std::uint32_t head_dim,
                                   std::uint32_t row_stride, std::uint32_t page_base,
                                   std::uint32_t pos, std::uint32_t top_start,
                                   std::uint32_t top_count, std::uint32_t top_width,
                                   std::uint32_t flags, float scale,
                                   std::string_view task = {});

// 页化 QSA decode / 后续段累加：不写 kv_page，只对 top_k 一段累加。
Status attention_qsa_decode_paged(PipelineCache& cache, QueueSet& queues, BufferId q,
                                  BufferId kv_page, BufferId top_k, BufferId out,
                                  BufferId state, std::uint32_t n_heads,
                                  std::uint32_t n_kv_heads, std::uint32_t head_dim,
                                  std::uint32_t row_stride, std::uint32_t page_base,
                                  std::uint32_t pos, std::uint32_t top_start,
                                  std::uint32_t top_count, std::uint32_t top_width,
                                  std::uint32_t flags, float scale,
                                  std::string_view task = {});

}  // namespace rt

#endif  // RT_ATTENTION_HPP
