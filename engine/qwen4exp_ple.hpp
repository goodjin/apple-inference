// engine/qwen4exp_ple.hpp —— G02：PLE（per-layer embedding）n-gram 哈希 + 注入图
// 的 engine 层（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/G-engine.md v2
//   §2.1（PLE 只在层 1，在 attn 之前对 res_hc 注入）、§2.4（PLE 注入 8 步）、
//   §5.2（PLE n-gram 哈希 + PLE 注入两个新算子）、§7.2 G02 行、§10.1-⑥、
//   §10.2-⑰（位置 0 前导 token 口径）。
// 参照（已冻结）：gguf/scalar/qwen4exp_ple.py（G00-pre；ple_context /
//   ple_hash_rows / ple_conv_step / ple_inject；位置 0/1 真值已钉死）。
// 权威源码（本机 llama.cpp 树，2026-12-23 复核）：
//   qwen4exp.cpp:1066-1127（n-gram 窗口 + 哈希）、:1206-1294（build_ple）。
//
// 两段职责：
//  1) CPU（不碰 GPU）：
//       ple_context    — 构造 n-gram 窗口 ctx[0..n_gram-1]（含 PLE EOS 截断）。
//       ple_hash_rows  — mixed_n = ⊕(ctx[j]·m[j])（uint64 回绕），
//                        row[h] = mixed_n % vocab[h] + offset[h]（整数精确，§3.2 档 E）。
//  2) GPU（rt::gemm_* + runtime/qwen4exp_kernels_hc.*）：
//       ple_inject     — key/value 投影 → 三路 grouped RMSNorm → signed-sqrt 门 →
//                        value 加权 → 卷积归一 → depthwise 因果膨胀卷积（核宽 4、
//                        膨胀 3、历史 9 步）→ 三路相加（§2.4 的 8 步）。
//
// 数据布局与逐字段摊平公式（找茬 N3，G09 接口契约，与 hc.hpp 同一写法——不得按
//   [hc, T, n_embd] 喂入；T 维口径：gemm 的 x 按 token 行，grouped_rmsnorm 的
//   rows=tokens*hc，add3 的 n_total=tokens*hc_dim，三处都由下面的同一摊平导出）：
//   hidden / out_hidden / x : [T, hc, n_embd]，元素 (t,c,e) → (t*hc + c)*n_embd + e
//     （= ggml [n_embd, hc, T] 内存摊平：e 最快、c 次之、t 最慢）
//   ple_emb                 : [T, ple_dim]（16 头 × 128 维拼接，ple_dim=2048），
//     (t,d) → t*ple_dim + d
//   key = gemm(ple_key, ple_emb)：x=ple_emb [T, ple_dim]（tokens=T, n=ple_dim），
//     W=ple_key [hc*n_embd 行, ple_dim 列]，y=key [T, hc*n_embd]，
//     (t,k) → t*(hc*n_embd) + k，k = c*n_embd + e
//   value = gemm(ple_value, ple_emb)：W=ple_value [n_embd 行, ple_dim 列]，
//     y=value [T, n_embd]，(t,e) → t*n_embd + e
//   grouped_rmsnorm（key_norm/query_norm/normalized 三路）：rows = T*hc，行号
//     r = t*hc + c，行内 n_embd（流 c 乘 gamma 段 [c*n_embd,(c+1)*n_embd)）；
//     行内元素即 hidden 的 (t*hc+c)*n_embd + e
//   key_norm / gated / normalized / conv_out（trace）: [T, hc*n_embd]（行 = t*hc+c）
//   gate（trace）       : [T, hc]，下标 t*hc + c
//   conv_hist           : [hist_len, hc*n_embd]，最旧在前（hist[0] 最旧）；
//     hist_len = (K-1)·dilation；行内下标 = c*n_embd + e
//   out_hidden = hidden + (gated + conv_out)：ple_add3 下标 (t*hc+c)*n_embd+e
//     （与 hidden 同摊平）
//
// 哈希与查行是两步（找茬 N6）：ple_hash_rows 只算行号（不校验 head_offsets 单调，
//   也不校验 offset[h]+vocab[h] <= table_rows）；ple_check_rows 是独立的
//   [0, table_rows) 越界守卫。head_offsets 的正确性靠主模型常量
//   （kQwen4PleHeadOffsets，来自 GGUF KV qwen4exp.ple.head_offsets）——G09 传参
//   须取同一来源。
//   权重（ggml 行主序 = [输出行, 收缩维]）：
//     key   : [hc*n_embd 行, ple_dim 列]（GGUF ple_key.weight dims {2048, 8192}）
//     value : [n_embd 行, ple_dim 列]（GGUF ple_value.weight dims {2048, 2048}）
//     norm_key / norm_query / norm_conv : F32 [hc*n_embd]（折叠 gamma，流优先）
//     conv1d: [hc*n_embd, kernel_size] 行主序（tap 连续；GGUF dims {4, 8192}，
//             真模型 BF16 → conv_bf16=true）
//
// 计算顺序（与 gguf/scalar/qwen4exp_ple.py:ple_inject 与源码逐行对应）：
//   key     = gemm(ple_key, ple_emb)                    # qwen4exp.cpp:1211
//   value   = gemm(ple_value, ple_emb)                  # :1212
//   key_n   = grouped_rmsnorm(key, norm_key)            # :1218-1221
//   query_n = grouped_rmsnorm(hidden, norm_query)       # :1221-1223
//   s       = (Σ_d key_n·query_n) / √n_embd             # :1225-1228
//   gate    = sigmoid(sgn(s)·sqrt(max(|s|, 1e-6)))      # :1229-1233
//   gated   = value · gate（广播到 hc 流）              # :1236-1241
//   normed  = grouped_rmsnorm(gated, norm_conv)         # :1243-1248
//   conv    = silu(depthwise_dilated_conv(normed))      # :1250-1289
//   out     = hidden + (gated + conv)                   # :1294
//
// 失败方式：InvalidArgument（object 为字段名/缓冲名，stage="engine"）；
// 底层 rt 错误 → RuntimeError（object 为内核名或 "gemm"，runtime 原样保留）。
#ifndef ENGINE_QWEN4EXP_PLE_HPP
#define ENGINE_QWEN4EXP_PLE_HPP

#include "qwen4exp_hc.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace engine {

// ---- 真实主模型 PLE 常量（Qwen4-35B-A3B-Q4_K_M，只读核对 2026-12-23，
//      与 gguf/scalar/qwen4exp_ple.py 的常量逐项一致）----
inline constexpr std::uint64_t kQwen4PleEosTokenId = 248044;   // ple.eos_token_id（≠ tokenizer eos 248046）
inline constexpr std::uint64_t kQwen4PleImageTokenId = 248056;
inline constexpr std::uint32_t kQwen4PleNgramSize = 3;
inline constexpr std::uint32_t kQwen4PleHeadsPerNgram = 8;
inline constexpr std::uint32_t kQwen4PleConvKernel = 4;
inline constexpr std::uint32_t kQwen4PleNEmbd = 2048;
inline constexpr std::uint32_t kQwen4PleHc = 4;

inline constexpr std::uint64_t kQwen4PleLayerMultipliers[3] = {
    23703573157769ull, 20109073645365ull, 8052911324071ull};
inline constexpr std::uint64_t kQwen4PleHeadOffsets[16] = {
    0ull,        10000019ull, 20000098ull, 30000201ull, 40000322ull, 50000461ull,
    60000602ull, 70000771ull, 80000960ull, 90001183ull, 100001412ull, 110001659ull,
    120001912ull, 130002173ull, 140002444ull, 150002747ull};
inline constexpr std::uint64_t kQwen4PleHeadVocabSizes[16] = {
    10000019ull, 10000079ull, 10000103ull, 10000121ull, 10000139ull, 10000141ull,
    10000169ull, 10000189ull, 10000223ull, 10000229ull, 10000247ull, 10000253ull,
    10000261ull, 10000271ull, 10000303ull, 10000339ull};

// ---- CPU：n-gram 窗口 ----

inline constexpr std::uint32_t kPleMinNgram = 2;
inline constexpr std::uint32_t kPleMaxNgram = 64;

// 构造 n-gram 窗口 ctx[0..n_gram-1]（qwen4exp.cpp:1099-1110）。
//   token       — 当前 token id。
//   prev_tokens — 前驱 token，**由近到远**（prev_tokens[0] 是前一个 token）；
//                 缺失位置可少传（n_prev 截短），或传负数表示无 cell。
//                 与 get_prev_tokens（llama-kv-cache.cpp:1836-1889）的换算：
//                 原始缓冲 res[i*n+j] 最旧在前（d = n - j），set_input 取
//                 prev[i*n_prev + (n_prev - s)]；本接口取 nearest-first：
//                 prev_tokens[s-1] == res[i*n_prev + (n_prev - s)]。
//   n_gram      — 窗口长度（主模型 3）。
//   eos         — PLE EOS token id（主模型 248044；不是 tokenizer eos 248046）。
//   ctx_out     — 调用方提供 n_gram 个 int64。
// 语义：位置 0 无历史（n_prev=0）→ [token, eos, eos, ...]（t < 0 视为 cut）。
//       前驱为 eos 或缺失 → 从该位起及更早全部写 eos；当前 token 自身是 eos
//       不截断自己的上下文。
// 失败（InvalidArgument）：n_gram ∉ [2, 64] / ctx_out 为空 / n_prev>0 且
// prev_tokens 为空 / n_prev > 2^31（防越界）。
Qwen4expStatus ple_context(std::int64_t token, const std::int64_t* prev_tokens,
                           std::size_t n_prev, std::uint32_t n_gram, std::int64_t eos,
                           std::int64_t* ctx_out, std::string_view task = {});

// ---- CPU：哈希行号 ----

struct PleHashConfig {
    std::vector<std::uint64_t> layer_multipliers;  // 长度 >= n_gram
    std::vector<std::uint64_t> head_vocab_sizes;   // 长度 = (n_gram-1)*heads_per_ngram
    std::vector<std::uint64_t> head_offsets;       // 同长；每项 >= 0
    std::uint32_t n_gram = kQwen4PleNgramSize;
    std::uint32_t heads_per_ngram = kQwen4PleHeadsPerNgram;
};

// 主模型配置（真实 KV 常量，见上）。
PleHashConfig ple_main_model_hash_config();

// 哈希行号（qwen4exp.cpp:1112-1122）：对 n = 2..n_gram，
//   mixed_n = (ctx[0]*m[0]) ^ ... ^ (ctx[n-1]*m[n-1])（uint64 回绕），
//   第 n 档占 heads_per_ngram 个头（基址 (n-2)*heads_per_ngram），
//   rows[h] = mixed_n % head_vocab_sizes[h] + head_offsets[h]。
// 返回行数 n_heads = (n_gram-1)*heads_per_ngram（主模型 16）；rows_out 由调用方
// 提供 n_heads 个 int64。整数运算精确（§3.2 档 E）。
// 注意（找茬 N6）：本函数只算行号，不校验 head_offsets 的单调性，也不校验
// offset[h]+vocab[h] <= table_rows——越界由下一步的 ple_check_rows 独立守卫。
// offsets/vocab 的正确性靠主模型常量（kQwen4PleHeadOffsets / kQwen4PleHeadVocabSizes）。
// 失败（InvalidArgument）：ctx 为空 / multipliers 长度 < n_gram / vocab 或 offsets
// 长度 != n_heads / vocab 含 0 / 权重长度或 n_gram 越界 / rows_out 为空。
Qwen4expStatus ple_hash_rows(const std::int64_t* ctx, const PleHashConfig& config,
                             std::int64_t* rows_out, std::string_view task = {});

// 校验哈希行号落在 PLE 表行数范围内（[0, table_rows)）——G09 按行号查表前的
// 越界守卫（主模型 per_layer_token_embd 行数 160003584）。任何一行 < 0 或
// >= table_rows → InvalidArgument(object="rows")；rows 为空 / n_rows == 0 /
// table_rows == 0 同样拒收（object="rows"/"table_rows"）。
Qwen4expStatus ple_check_rows(const std::int64_t* rows, std::size_t n_rows,
                              std::uint64_t table_rows, std::string_view task = {});

// ---- GPU：PLE 注入 ----

struct PleInjectParams {
    std::uint32_t n_embd = kQwen4PleNEmbd;
    std::uint32_t hc = kQwen4PleHc;
    std::uint32_t ple_dim = 2048;  // n_heads*head_dim（主模型 16*128）
    std::uint32_t kernel_size = kQwen4PleConvKernel;
    std::uint32_t dilation = kQwen4PleNgramSize;
    std::uint32_t tokens = 0;
    std::uint32_t hist_len = 0;  // 必须 = (kernel_size-1)*dilation（主模型 9）
    float eps = 1e-6f;
};

struct PleInjectWeights {
    rt::BufferId key = 0;
    rt::BufferId value = 0;
    rt::BufferId norm_key = 0;
    rt::BufferId norm_query = 0;
    rt::BufferId norm_conv = 0;
    rt::BufferId conv1d = 0;
    WeightDtype key_dtype = WeightDtype::Q8_0;
    WeightDtype value_dtype = WeightDtype::Q8_0;
    bool conv_bf16 = false;  // 真模型 ple_conv1d 是 BF16；对拍用 F32 时置 false
};

// 可选中间结果出口（每处单独比中间结果，§9 G02 验收）：缓冲非 0 即写出。
//   key_norm  — [T, hc*n_embd]    key 的 grouped RMSNorm 输出
//   gate      — [T, hc]           signed-sqrt 门
//   gated     — [T, hc*n_embd]    value × gate（广播到流）
//   normalized— [T, hc*n_embd]    gated 的 grouped RMSNorm（卷积输入）
//   conv_out  — [T, hc*n_embd]    卷积 + silu 输出
struct PleInjectTrace {
    rt::BufferId key_norm = 0;
    rt::BufferId gate = 0;
    rt::BufferId gated = 0;
    rt::BufferId normalized = 0;
    rt::BufferId conv_out = 0;
};

// PLE 注入图（qwen4exp.cpp:1206-1294）：
//   hidden       — [T, hc, n_embd] f32
//   ple_emb      — [T, ple_dim] f32（查表结果，行号由 ple_hash_rows 给出）
//   conv_hist_in — [hist_len, hc*n_embd] f32（最旧在前；全零 = 无历史）
//   conv_hist_out— [hist_len, hc*n_embd] f32（滚动后的新历史，供下一块续接）
//   out_hidden   — [T, hc, n_embd] f32 = hidden + (gated + conv_out)
//   trace        — 可空；非空时按上表写出中间结果
// 切块 prefill：同一实现按任意 T 分块调用，conv 历史跨块滚动，单块跑与分块跑
// 逐位一致（同一组内核、同一累加顺序）；清零历史重放一致。
// 内部向 pool 借临时缓冲（key/value/query_n 及未由 trace 提供的中间张量），
// 返回前释放。
// 失败（InvalidArgument，object 为字段名/缓冲名）：几何非法（n_embd ∉ [1,8192]、
// hc < 2、ple_dim ∉ [1,8192]、kernel_size/dilation == 0、hist_len !=
// (kernel_size-1)*dilation、tokens == 0、eps 非有限正数、hc*n_embd > 8192）/
// 缓冲为 0 / 输入输出与权重两两同名。
Qwen4expStatus ple_inject(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                          const PleInjectParams& params, const PleInjectWeights& weights,
                          rt::BufferId hidden, rt::BufferId ple_emb, rt::BufferId conv_hist_in,
                          rt::BufferId conv_hist_out, rt::BufferId out_hidden,
                          const PleInjectTrace* trace = nullptr, std::string_view task = {});

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_PLE_HPP
