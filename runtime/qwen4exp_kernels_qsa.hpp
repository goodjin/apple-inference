// runtime/qwen4exp_kernels_qsa.hpp —— G05：QSA 块池化 / 索引打分 / top_k 选择内核
// （纯 C++20 头，MSL 运行期编译；不含 Objective-C 类型）。
//
// 权威设计：docs/engine/design/G-engine.md v2（md5 c5d7d6a621a4f073e13039af6f9575fa）
// §2.1（ATTN 层内部步骤 2/4）、§2.2（ATTN 层专属 indexer.q_proj/k_proj/q_norm/
// k_norm）、§5.2（qsa_pool / qsa_score / qsa_top_k 三行）、§7.2 G05 行、
// §10.1-③⑧、§10.2-⑱⑳、§3.2（容差档 D + 整数精确）。
// 数值参照（只读消费，G00-pre 冻结）：gguf/scalar/qwen4exp_qsa.py。
//
// 范围（本卡只做这三件；稀疏注意力读取与因果遮罩归 G06，KV cache 写入编排归 G09）：
//   1. qsa_pool  —— 块均值池化（r = compress_ratios[il] = 4）：对每个**凑满 r 个
//      cell 的整块** b，块内 r 个成员逐元素求和后乘 1/r；未满尾块（n_kv % r 个
//      cell）**不池化**（参照 qsa_pool 只返回 n_blocks = n_kv / r 行；尾块语义
//      由调用方在图里用 +1e9 bias 标成恒可见，见 engine/qwen4exp_qsa.hpp 的
//      qsa_expand_scores）。
//   2. qsa_score —— lightning indexer 打分：score[t,b] = Σ_h relu(Σ_d q[t,h,d] ·
//      k_pooled[b,d])。**relu 在按头求和之前，非 softmax，无头权重**（dump 旁证：
//      indexer_score-3 = LIGHTNING_INDEXER(indexer_q-3{128,4,1,1},
//      indexer_k-3{128,1,64,1})，只有两个输入、无权重张量，gen-clean.out:4951）。
//      输入按参照口径：q 已做过 indexer.q_norm + IMROPE（位置 = token 位置），
//      k_pooled 是 **qsa_pool 先对 raw k 池化、再对 pooled 结果做
//      indexer.k_norm + IMROPE（位置 = 块起始位置 block*r）** 的结果——
//      **不是先 norm 再池化**（qwen4exp.cpp:598 "cached indexer keys are raw:
//      pooling precedes norm and rotation"；:610-621 池化 → :626 build_norm →
//      :630 ggml_rope_multi）。norm 与 rope 由调用方复用 E04 rmsnorm / rope，
//      本模块只做池化、打分与选择。
//   3. qsa_top_k_select —— 对展开后的每 cell 分数做整数选择，预算
//      width = min(n_kv, indexer_top_k + r − 1) = min(n_kv, 2051)。**冻结并列
//      规则：同分取低 index**（排序键 (-score, index)，与 gguf/scalar/moe_route.py
//      及 qwen4exp_qsa.py:qsa_top_k 同口径；设计 §10.2-⑱ 已闭合）。
//      注意：llama.cpp ggml_top_k 的 CPU 实现用 std::partial_sort +
//      cmp_top_k{data[a] > data[b]}（ops.cpp:8550-8583），对同分元素的顺序是
//      未定义行为；端到端 logits 精对（G09，§3.2 档 F）兜底。真实 dump 旁证：
//      gen-clean.out:4958 indexer_top_k-3 的 64 个值 sum=2016（= Σ0..63，全选），
//      前三个 39/47/23 不是低 index 序——那是 -inf 同分（掩码空块）下
//      partial_sort 的任意顺序；宽预算下全员入选，成员集合不受并列影响，无损
//      冻结规则（无同分落在选择边界上的真实样本，见 REPORT）。
//
// 缓冲布局（全部 f32 行主序，调用方借还；本模块不分配、不释放）：
//   k_raw    [n_kv, idx_dim]      indexer cache 里的 raw k（未归一未旋转，
//                                 qwen4exp.cpp:598；按 cell 行主序：cell c 的
//                                 128 维在 c*idx_dim .. (c+1)*idx_dim-1）。
//   pooled   [n_blocks, idx_dim]  n_blocks = n_kv / r；未满尾块不写。
//   q        [n_tokens, n_idx_h, idx_dim]
//   score    [n_tokens, n_blocks]（每个 (token, 整块) 一个分数）
//   scores   （top_k 选择）是 host 侧展开后的 [n_kv] 每 cell 分数（已含尾块
//            +1e9 bias / 遮罩加数），纯 CPU 整数选择，不碰 GPU。
//
// 调度几何（与设计 §5.2 并行划分一致）：
//   - qsa_pool：grid = {n_blocks,1,1}，每块一个线程组，threads = min(256, idx_dim)；
//     线程 d 负责本块的列 d（grid-stride），块内 r 项按成员下标升序累加后乘
//     1/r（f32 累加，顺序固定，逐位可复现）。
//   - qsa_score：grid = {n_blocks, n_tokens, 1}，每 (block, token) 一个线程组，
//     threads = {1,1,1}；单线程按 h 升序、d 升序串行点积 → relu → 按头求和
//     （顺序固定、无归约/屏障、逐位可复现；relu 在头求和前）。
//   - qsa_top_k_select：CPU 排序，键 (-score, index)。
//
// 入口内部顺序同 E04/F04：提交前校验（InvalidArgument(stage="queue")，不碰
// GPU）→ cache.get（源码在前）→ 栈上参数块 → args（顺序 = buffer 索引）→
// submit → wait → forget。wait 返回 Timeout 时批次仍在途、不 forget，原样
// 返回（调用方不得 release 缓冲）。
//
// 错误返回同 rt 口径：Status{code, stage, task, object, message}；object 为 0。
#ifndef RT_QWEN4EXP_KERNELS_QSA_HPP
#define RT_QWEN4EXP_KERNELS_QSA_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace rt {

// 等真实完成的等待上限（与 E04/F04 同口径）。
inline constexpr std::uint64_t kQsaWaitTimeoutMs = 60000;

// 入口自设上限（保 uint32 下标与线程组宽度；主模型 idx_dim=128、r=4 远低于它们）。
inline constexpr std::uint32_t kQsaMaxIdxDim = 4096;
inline constexpr std::uint32_t kQsaMaxHeads = 1024;
inline constexpr std::uint32_t kQsaMaxRatio = 1024;
inline constexpr std::uint32_t kQsaThreads = 256;
inline constexpr std::uint64_t kQsaMaxUintIndex = 0xFFFFFFFFull;

// 块均值池化（整块才池化；未满尾块不写）。
//   对 b ∈ [0, n_blocks)（n_blocks = n_kv / ratio），列 d ∈ [0, idx_dim)：
//     pooled[b,d] = (Σ_{i=0}^{ratio-1} k_raw[(b*ratio + i), d]) * (1/ratio)
//   输入 k_raw **是 indexer cache 里的 raw k（未归一未旋转，直接读 cache）**；
//   池化是第一步：调用方随后对 **pooled 结果** 施加 indexer.k_norm（E04 rmsnorm）
//   与 IMROPE（位置 = 块起始位置 block*r），再送 qsa_score——**不是先 norm 再
//   池化**（qwen4exp.cpp:598 注释 "cached indexer keys are raw: pooling precedes
//   norm and rotation"；:610-621 池化 → :626 build_norm → :630 ggml_rope_multi）。
//   1.1.1 二进制额外把池化+norm+rope 后的键（indexer_pool_k_new-N）写回 cache
//   （SET_ROWS，gen-clean.out:4550 / qsa-multitok.out:10156），那是它的布局优化，
//   不影响本内核的输入口径（本内核只吃 raw k）。
//   校验（InvalidArgument(stage="queue")）：idx_dim ∈ [1,4096]、ratio ∈
//   [1,1024]、n_kv ≥ 1、k_raw != pooled、各缓冲元素数 ≤ 2^32−1。
//   n_kv < ratio（无整块，n_blocks == 0）时**不提交 GPU、直接返回 Ok**（pooled
//   一个字节都不写；与参照 qsa_pool 返回空列表一致）。
Status qsa_pool(PipelineCache& cache, QueueSet& queues, BufferId k_raw, BufferId pooled,
                std::uint32_t idx_dim, std::uint32_t n_kv, std::uint32_t ratio,
                std::string_view task = {});

// lightning indexer 打分：score[t,b] = Σ_h relu(Σ_d q[t,h,d] · k_pooled[b,d])。
//   校验（InvalidArgument(stage="queue")）：n_tokens ≥ 1、n_idx_h ∈ [1,1024]、
//   idx_dim ∈ [1,4096]、n_blocks ≥ 1（空块集报错）、q / k_pooled / score 三块
//   两两不同、元素数 ≤ 2^32−1。
Status qsa_score(PipelineCache& cache, QueueSet& queues, BufferId q, BufferId k_pooled,
                 BufferId score, std::uint32_t n_tokens, std::uint32_t n_idx_h,
                 std::uint32_t idx_dim, std::uint32_t n_blocks, std::string_view task = {});

// CPU 整数选择（不碰 GPU）：对 host 侧 scores[0..n_kv) 取前 width 个下标。
//   width = min(n_kv, top_k + ratio − 1)（64 位算，默认 min(n_kv, 2051)）。
//   排序键 (-score, index)：分数降序，**同分取低 index**（冻结规则）；
//   -0.0 与 +0.0 视为同分；-inf（遮罩）可接受并排在最后、同分取低 index。
//   返回 out 长度 width（分数降序、同分 index 升序）。
//   校验（InvalidArgument(stage="queue")）：scores == nullptr、n_kv == 0（空
//   score 报错）、top_k <= 0、ratio 不在 [1,1024]、任一 score 为 NaN（NaN 无
//   排序语义，显式拒收）。
Status qsa_top_k_select(const float* scores, std::uint32_t n_kv, std::uint32_t top_k,
                        std::uint32_t ratio, std::vector<std::uint32_t>& out,
                        std::string_view task = {});

// ---- J01：分页 indexer cache 的块池化（纯追加） ----
//
// 页化后 indexer cache 按页存放（每页 row_stride 行、行跨距 idx_dim 不变）；一页
// 内的整块池化 = 对页内 row 0..n_blocks*ratio-1 做与 qsa_pool 相同的块均值，写到
// pooled 的第 block_offset 块起：
//   pooled[(block_offset+b), d] = (Σ_{i=0}^{ratio-1} k_raw_page[(b*ratio+i), d]) * (1/ratio)
// 调用方保证 n_blocks >= 1（无整块时按既有 qsa_pool 口径不提交）、页布局与前
// ratio 一致（页 token 数 % ratio == 0）。校验（InvalidArgument(stage="queue")）：
// idx_dim ∈ [1,4096]、ratio ∈ [1,1024]、n_blocks ≥ 1、k_raw_page != pooled、
// (block_offset+n_blocks)*idx_dim 与 n_blocks*ratio*idx_dim ≤ 2^32−1。
Status qsa_pool_paged(PipelineCache& cache, QueueSet& queues, BufferId k_raw_page,
                      BufferId pooled, std::uint32_t idx_dim, std::uint32_t ratio,
                      std::uint32_t n_blocks, std::uint32_t block_offset,
                      std::string_view task = {});

}  // namespace rt

#endif  // RT_QWEN4EXP_KERNELS_QSA_HPP
