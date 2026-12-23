// engine/qwen4exp_qsa.hpp —— G05.index：QSA 压缩（块池化）+ 索引打分
// （lightning indexer）+ top_k 选择的 engine 调度层（纯 C++20 头）。
//
// 权威设计：docs/engine/design/G-engine.md v2（md5 c5d7d6a621a4f073e13039af6f9575fa）
// §2.1（ATTN 层内部 1)–4) 步）、§2.2（indexer.q_proj/k_proj/q_norm/k_norm）、
// §5.2（qsa_pool / qsa_score / qsa_top_k 三行：公式、并行划分、验收）、
// §7.2 G05 行、§10.1-③⑧、§10.2-⑱⑳、§3.2（容差档 D + 整数精确）。
// 数值参照（G00-pre 冻结，只读消费）：gguf/scalar/qwen4exp_qsa.py。
//
// 本模块是三个算子的调度层：
//   - qsa_pool        : GPU 调用 rt::qsa_pool（块均值池化，r=4，每块一个线程组）；
//   - qsa_score       : GPU 调用 rt::qsa_score（逐头点积→relu→头求和，每 (block,
//                       token) 一个线程组）；
//   - qsa_expand_scores / qsa_top_k / qsa_select : CPU 展开（未满尾块 +1e9 恒
//     可见 bias）与整数选择（width=min(n_kv, 2051)，同分取低 index）。
// 缓冲全部由调用方持有（BufferPool 借还）；本模块不分配、不释放，也不改权重。
//
// 语义口径（对应设计 §10.1-⑧ 与 §10.2-⑱）：
//   - 数学链固定为 **raw k → 池化 → norm → rope → score**：
//     ① indexer cache 存的是 **raw k**（未归一、未旋转；qwen4exp.cpp:598 注释
//        "cached indexer keys are raw: pooling precedes norm and rotation"，
//        :603 cpy_k(k_raw)）；**qsa_pool 的输入就是从 cache 读出的 raw k**。
//     ② **先池化**（块均值，qwen4exp.cpp:610-621：get_rows 取块成员 → 逐成员
//        相加 → ×1/r）。
//     ③ 调用方再对 **pooled 结果** 施加 indexer.k_norm（RMSNorm，E04 rmsnorm）
//        与 IMROPE（位置 = 块起始位置 block*r）（qwen4exp.cpp:626 build_norm →
//        :630 ggml_rope_multi），然后才送 qsa_score。**不是先 norm 再池化。**
//     ④ q 由 indexer.q_proj 出 4 头 × 128 维，做 q_norm + IMROPE（位置 = token
//        位置）后送 qsa_score。norm/rope 由调用方复用 E04 rmsnorm / rope，
//        本模块只做池化、打分与选择（qsa_score 收到的两路输入都已 norm+rope）。
//   - 1.1.1 布局细节（实测，仅作 G09 布线参考）：llama.cpp 1.1.1 把池化+norm+
//     rope 之后的键（`indexer_pool_k_new-N`，RESHAPE(ROPE(…))）也写回 indexer
//     cache（SET_ROWS；gen-clean.out:4550，qsa-multitok.out:10148/10156），随后
//     打分用的 `indexer_k-N` 由 cache GET_ROWS 直读（qsa-multitok.out:10289）；
//     甚至用 n_blocks=ceil(n_kv/r) 把未满尾块也池化（尾块成员取 cell 0，得分被
//     +1e9 bias 遮掉，不影响选择）。**这是 1.1.1 的布局/调度优化：我方引擎的
//     cache 布局自由（可照源码快照存 raw k、读时池化），但数学链
//     raw→pool→norm→rope→score 必须与源码一致；池化只对整块（n_blocks =
//     n_kv/r），尾块由 +1e9 展开遮罩等价处理（见 REPORT 真值锚点一节）。**
//   - indexer cache 的 dtype = **params.type_k**（llama-model.cpp:2616 创建
//     idx cache 时传 `/* attn_type_k */ params.type_k`，与 attention K cache
//     同型；主模型即 f16；dump 旁证：`cache_idx_k_l3 (view) = (f16) SET_ROWS(...)`，
//     gen-clean.out:4550；`indexer_sel-3 = (f16) TOP_K_MASK(...)`，
//     gen-clean.out:4965）。
//     生命周期 = 与 attention cache cell 对齐（`mctx_idx->n_kv == attn n_kv`，
//     qwen4exp.cpp:376）：n_kv 就是已缓存 token 数，cell index == token 位置
//     （单序列连续生成；多序列 / §4.3 回滚需改真实位置表，见 G06）。
//   - 打分公式 score[b] = Σ_h relu(Σ_d q[h][d] · k_pooled[b][d])：**relu 在按头
//     求和之前，非 softmax，无头权重**（dump 旁证 indexer_score-3 =
//     LIGHTNING_INDEXER(indexer_q-3{128,4,1,1}, indexer_k-3{128,1,64,1})，
//     只有两个输入，gen-clean.out:4951）。
//   - 未满尾块（n_kv % r 个 cell，n_kv < r 时是全部 cell）不池化、不产生 block
//     score，展开时填 +1e9 恒可见；top_k 预算含整块 + r−1 个尾巴名额
//     （width = min(n_kv, indexer_top_k + r − 1) = min(n_kv, 2051)），切在块边界。
//   - top_k 并列冻结规则：**同分取低 index**（排序键 (-score, index)，与
//     gguf/scalar/moe_route.py 及 qwen4exp_qsa.py:qsa_top_k 同口径；设计
//     §10.2-⑱ 已闭合）。llama.cpp ggml_top_k 用 std::partial_sort 对同分是
//     未定义行为（ops.cpp:8550-8583）；端到端 logits 精对（G09，§3.2 档 F）兜底。
//     真实 dump 旁证见 runtime/qwen4exp_kernels_qsa.hpp 文件头（gen-clean.out:4958）。
//
// 容差（§3.2 档 D）：打分对比 f64 参照按 E06 档 B 公式（nnz = idx_dim = 128；
// atol = 4u·(nnz+1)·S_A、rtol = 2u，另叠加池化舍入项，见测试与 REPORT）；
// top_k 选择是整数精确比较（逐位相同）。
//
// 范围边界：不做稀疏注意力读取与因果遮罩（G06）；不做 KV cache 写入编排
// （G09 总装接）。
#ifndef ENGINE_QWEN4EXP_QSA_HPP
#define ENGINE_QWEN4EXP_QSA_HPP

#include "qwen4exp_kernels_qsa.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// 主模型实测常量（§2、§5.2 与模型 KV / 参照 qwen4exp_qsa.py 同值）
inline constexpr std::uint32_t kQsaRatio = 4;            // compress_ratios 在 ATTN 层
inline constexpr std::uint32_t kQsaTopK = 2048;          // attention.indexer.top_k
inline constexpr std::uint32_t kQsaIndexerHeads = 4;     // attention.indexer.head_count
inline constexpr std::uint32_t kQsaIndexerDim = 128;     // attention.indexer.key_length
inline constexpr float kQsaTailBias = 1.0e9f;            // 未满尾块/备用块 bias
inline constexpr std::uint32_t kQsaWidthBudget = kQsaTopK + kQsaRatio - 1;  // 2051

enum class QsaCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    RuntimeError,
};

// "OK" / "INVALID_ARGUMENT" / "RUNTIME_ERROR"。
const char* to_string(QsaCode code);

struct QsaStatus {
    QsaCode code = QsaCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task = "g05.index";
    std::string message;
    rt::Status runtime;  // 来自 rt 的错误原样保留（否则为默认 Ok）

    bool ok() const { return code == QsaCode::Ok; }
};

// 块均值池化（GPU 调度）：调用 rt::qsa_pool。
//   布局：k_raw [n_kv, idx_dim] f32（**从 indexer cache 读出的 raw k**，未归一
//         未旋转；本函数之前不做任何 norm/rope）；
//         pooled [n_blocks, idx_dim] f32，n_blocks = n_kv / ratio（未满尾块不写；
//         尾块的 +1e9 可见性由 qsa_expand_scores 负责）。
//   **池化在前、norm/rope 在后**：调用方对 pooled 结果施加 indexer.k_norm
//   （E04 rmsnorm）与 IMROPE（位置 = 块起始位置 block*r）后，再送 qsa_score；
//   不是先 norm 再池化。
//   n_kv < ratio（无整块）时直接返回 Ok，不提交 GPU；n_kv == 0 非法。
QsaStatus qsa_pool(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferId k_raw,
                   rt::BufferId pooled, std::uint32_t idx_dim, std::uint32_t n_kv,
                   std::uint32_t ratio = kQsaRatio, std::string_view task = {});

// lightning indexer 打分（GPU 调度）：调用 rt::qsa_score。
//   布局：q [n_tokens, n_idx_h, idx_dim]（q_norm + IMROPE 后，位置 = token 位置）；
//         k_pooled [n_blocks, idx_dim]（**先由 qsa_pool 池化，再对 pooled 结果做
//         k_norm + IMROPE**，位置 = 块起始位置 block*r；不是先 norm 再池化）；
//         score [n_tokens, n_blocks]，score[t,b] = Σ_h relu(Σ_d q·k_pooled)。
//   n_blocks == 0（没有整块）或 n_tokens == 0 均报 InvalidArgument（空 score 集）。
QsaStatus qsa_score(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferId q,
                    rt::BufferId k_pooled, rt::BufferId score, std::uint32_t n_tokens,
                    std::uint32_t n_idx_h, std::uint32_t idx_dim, std::uint32_t n_blocks,
                    std::string_view task = {});

// 展开块分数到每 cell（CPU）：expanded[c] = block_scores[c / ratio]（c < n_blocks*
// ratio），否则 tail_bias（+1e9）。对应参照 qsa_expand_scores（不含可选 mask 加数；
// G06 的因果过滤用 q_pos 直接剔除，与 -inf 加数等价）。校验：n_kv ≥ 1、
// n_blocks == n_kv / ratio、ratio ∈ [1,1024]、指针非空、block_scores 不含 NaN。
QsaStatus qsa_expand_scores(const float* block_scores, std::uint32_t n_blocks,
                            std::uint32_t n_kv, float* expanded,
                            std::uint32_t ratio = kQsaRatio, float tail_bias = kQsaTailBias,
                            std::string_view task = {});

// top_k 选择（CPU 整数选择）：调用 rt::qsa_top_k_select。
//   scores = 展开后每 cell 分数 [n_kv]；width = min(n_kv, top_k + ratio − 1)；
//   同分取低 index；输出按分数降序、同分 index 升序。
QsaStatus qsa_top_k(const float* scores, std::uint32_t n_kv, std::vector<std::uint32_t>& out,
                    std::uint32_t top_k = kQsaTopK, std::uint32_t ratio = kQsaRatio,
                    std::string_view task = {});

// 端到端 CPU 尾段（G05 范围）：块分数 → 展开（+1e9 尾块 bias）→ top_k 选择。
// 等价于 qsa_expand_scores 后接 qsa_top_k（不保留中间展开数组的接口简化）；
// 行为与参照 qsa_top_k(qsa_expand_scores(scores, n_kv, ratio), top_k, ratio) 一致。
QsaStatus qsa_select(const float* block_scores, std::uint32_t n_blocks, std::uint32_t n_kv,
                     std::vector<std::uint32_t>& out, std::uint32_t top_k = kQsaTopK,
                     std::uint32_t ratio = kQsaRatio, float tail_bias = kQsaTailBias,
                     std::string_view task = {});


// ---- G06：QSA 稀疏注意力读取（top_k 选中集合 ∩ 因果遮罩） ----
//
// 对应设计 G-engine.md v2 §5.2「QSA 稀疏注意力读取」行与 §7.2 G06 行，参照
// gguf/scalar/qwen4exp_qsa.py:qsa_sparse_attn（只读冻结）。本模块是引擎侧
// 调度/校验：把几何校验放在 engine 层（失败 stage="engine"，不碰 GPU）后
// 转调 rt::attention_qsa_prefill / rt::attention_qsa_decode；数值口径与在线
// softmax 在 runtime 内核里。
//
// 选中集合与顺序契约（G06 找茬 B2）：
//   - top_k buffer 是 u32 cell 下标（G05 的 qsa_top_k 输出，整块选择落在块
//     边界上 = 块边界稀疏 mask）。prefill 布局 [seq_len, top_width]（行 t 为
//     查询位置 pos_start+t 的选中列表），decode 布局 [top_width]；内核按
//     「选中 ∩ cell ≤ 当前查询位置」的可见集合算 GQA 注意力（16 q 头共享 2
//     kv 头：kvh = h / (n_heads / n_kv_heads)）。因果遮罩保证未来 token 不
//     影响过去。
//   - **选中集合顺序 = G05 qsa_top_k 的输出顺序**（qsa_top_k 用 std::sort +
//     排序键 (-score, index)、同分取低 index，顺序已冻结）。内核按缓冲行顺序
//     遍历，在线 softmax 按该顺序做 f32 累加，f32 累加顺序敏感；**G09 不得对
//     选中集合重排或去重**（重排会改变末位舍入，端到端 logits 对不上）。
//
// 未满尾块（未凑满 ratio 的尾块）cell 的读取口径（G06 找茬 B1；按 llama.cpp
// 源码核对，不钳位）：
//   - 源码里「尾块成员取 cell 0」只发生在 **indexer 池化键**：blk_cells 只
//     填满块成员（llama-memory-hybrid-idx.cpp:508），其余初始化成 0（:332），
//     所以备用块（dead_bid，:498/:511）的池化键 = get_rows 取到 cell 0
//     （qwen4exp.cpp:610）；尾块得分再被 +1e9 bias 顶成恒可见（:544-565）。
//   - attention 侧**不做钳位**：selected 是真实 cell 下标，kq_mask 在 top_k
//     下标处置 0（qwen4exp.cpp:751 ggml_set_rows），再与因果 mask 相加
//     （:758），build_attn_mha 直接读这些 cell 的真实 K/V（:761-764
//     mctx_cur->get_k/get_v），尾块 cell 的 K/V 就是该 token 自己写入的真实
//     值（cpy_k/cpy_v :728-729），不是 cell 0 的值。
//   - 因此本模块与内核**按 cell 下标读该 cell 自己的 K/V**（尾块 cell 亦同），
//     与 1.1.1 一致；测试 tail_block_cells_own_kv 同时断言与「尾块按 cell0
//     钳位」「尾块被遮掉」两种口径均不同。
//
// 分层校验：engine 层 validateSparseGeom 与 rt 层 qsaValidate 规则重复是
// **信任边界**（engine 拦 stage="engine"，runtime 拦 stage="queue"，两处
// 匿名 namespace 互不可见），有意为之；后续收敛归 G09（评审 N1）。
//
// kq_scale：主模型无 attention.scale KV，恒为 1/√head_dim = 1/16
// （qwen4exp.cpp:838：f_attention_scale == 0 → 1/sqrt(n_embd_head)；参照
// QSA_KQ_SCALE）。参数只为主模型之外的形状/单测保留，**G09 总装必须用默认
// kQsaAttnScale，不得覆盖**（覆盖后结果静默错，找茬 N2）。
inline constexpr float kQsaAttnScale = 1.0f / 16.0f;

// QSA 稀疏注意力 prefill（seq_len ≥ 1，位置 pos_start..pos_start+seq_len−1）。
//   布局同 rt::attention_prefill：q [seq_len, n_heads, head_dim] f32、
//   k/v [seq_len, n_kv_heads, head_dim] f32、kv_state [2, n_kv_heads, max_ctx,
//   head_dim] f32、out [seq_len, n_heads, head_dim] f32、top_k [seq_len,
//   top_width] u32。prefill 把 k/v 写入 kv_state[pos_start, pos_start+seq_len)，
//   并在「top_k 选中 ∩ 因果可见」的 cell 上做在线 softmax。
//   校验（QsaCode::InvalidArgument，stage="engine"，不碰 GPU）：n_heads ∈
//   [1,1024]、n_kv_heads ∈ [1,n_heads] 且整除、head_dim ∈ [1,256]、max_ctx ∈
//   [1,2^24]、scale 有限且 > 0、seq_len ≥ 1、pos_start+seq_len ≤ max_ctx、
//   top_width ∈ [1, max_ctx]、六个缓冲两两不同。
QsaStatus qsa_sparse_attn(rt::PipelineCache& cache, rt::QueueSet& queues,
                          rt::BufferId q, rt::BufferId k, rt::BufferId v,
                          rt::BufferId kv_state, rt::BufferId top_k, rt::BufferId out,
                          std::uint32_t n_heads, std::uint32_t n_kv_heads,
                          std::uint32_t head_dim, std::uint32_t max_ctx,
                          std::uint32_t pos_start, std::uint32_t seq_len,
                          std::uint32_t top_width, float kq_scale = kQsaAttnScale,
                          std::string_view task = {});

// QSA 稀疏注意力单 token（decode）：位置 pos < max_ctx，只读 kv_state[0..pos]
// 中 top_k 选中的 cell（cell > pos 跳过），不写 kv_state。top_k [top_width] u32。
//   校验同 qsa_sparse_attn（另加 pos < max_ctx；q/kv_state/top_k/out 两两不同）。
QsaStatus qsa_sparse_attn_decode(rt::PipelineCache& cache, rt::QueueSet& queues,
                                 rt::BufferId q, rt::BufferId kv_state, rt::BufferId top_k,
                                 rt::BufferId out, std::uint32_t n_heads,
                                 std::uint32_t n_kv_heads, std::uint32_t head_dim,
                                 std::uint32_t max_ctx, std::uint32_t pos,
                                 std::uint32_t top_width, float kq_scale = kQsaAttnScale,
                                 std::string_view task = {});

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_QSA_HPP
