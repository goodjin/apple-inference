// runtime/qwen4exp_kernels_hc.hpp —— G02 的 HC/PLE 逐点与归约内核（产品入口，
// 纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/G-engine.md v2
//   §5.2 HC mix / HC combine / PLE 注入（新算子与新内核）、§10.2-⑪（rmsnorm_long
//   决策）、§7.2 G02 行、§9 验收映射「G02：每处单独比中间结果，不用普通相加
//   替代」。
// 参照：gguf/scalar/hc.py（D06 冻结，hc_mix/hc_combine）、
//   gguf/scalar/qwen4exp_ple.py（G00-pre 冻结，ple_inject/ple_conv_step）。
//
// 本文件只放「逐点 / 归约」类内核；矩阵乘走 E05/E06（rt::gemm_*），由
// engine/qwen4exp_hc.cpp、engine/qwen4exp_ple.cpp 组合。内核清单：
//   rmsnorm_long      单向量 RMSNorm，n ∈ [1, 8192]（超 E04 的 2049 上限）。
//                     归约算法与 E04 rmsnorm 逐操作相同 → n ≤ 2049 时与 E04
//                     rmsnorm 逐位相同（见 qwen4exp_hc_selftest）。
//   grouped_rmsnorm   分组 RMSNorm：x/y 是 [rows, n] 连续行，行 r 的 gamma
//                     段 = w[(r % hc) * n .. +n]（HC/PLE 的 grouped norm；
//                     qwen4exp.cpp:281-283 / :1218-1221 按 ne0=n_embd 逐流归约，
//                     与 rmsnorm_long 同一归约顺序）。
//   hc_gate_mean      HC mixed：mixed[t,e] = (1/hc)·Σ_c xn[t,c,e]·sigmoid(gate[t,c,e])
//                     （qwen4exp.cpp:298-311 非融合路径；累加按 c 升序，最后乘 1/hc）。
//   hc_combine        HC combine：w = 2·sigmoid(inject/hc)，
//                     cur = residual + block_out·w（:323-351 非融合路径）。
//   silu_scale        y = silu(x · scale)（HC lo = silu(lo·1/hc)，:286）。
//   ple_gate          PLE signed-sqrt 门：s = (Σ_d key_n·query_n)/√n_embd，
//                     gate = sigmoid(sgn(s)·sqrt(clamp(|s|, 1e-6, inf)))（:1225-1233）。
//   ple_gated         gated[t,c,e] = value[t,e]·gate[t,c]（:1236-1241，value 广播到流）。
//   ple_conv          PLE depthwise 因果膨胀卷积 + silu（核宽 K、膨胀 dil，历史
//                     hist_len=(K-1)·dil 最旧在前；:1250-1289）。
//   ple_conv_history  卷积历史滚动：new_hist = padded[T .. T+hist_len-1]
//                     （padded = hist + x），供切块 prefill 跨块续接。
//   ple_add3          out = hidden + (gated + conv_out)（:1294）。
//
// 缓冲由调用方持有（BufferPool 借、入口返回后 release）；入口返回非 Ok 时输出
// 缓冲内容无意义。所有参数块按「字节数组 + memcpy」写入（MSL 侧逐字节读出，
// 不做对齐假设），布局见 qwen4exp_kernels_hc.cpp 顶部注释。
#ifndef RT_QWEN4EXP_KERNELS_HC_HPP
#define RT_QWEN4EXP_KERNELS_HC_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <array>
#include <cstdint>
#include <string_view>

namespace rt {

// 等真实完成的等待上限（与 E04 kKernelWaitTimeoutMs 同口径）。
inline constexpr std::uint64_t kQwen4expHcWaitTimeoutMs = 60000;

// rmsnorm_long 的 n 上限（设计 §10.2-⑪ v1 决策：新内核 n ≤ 8192）。
inline constexpr std::uint32_t kRmsnormLongMaxN = 8192;

// 单向量 RMSNorm：y[i] = x[i] * (1/sqrt(mean(x²)+eps)) * w[i]，n ∈ [1, 8192]。
//   - eps 有限正数；x / y / w 三个缓冲互不相同。
//   - 归约与 E04 rmsnorm 同序（256 线程、stride 256 累加、树形归约）：
//     n ≤ 2049 时输出与 rt::rmsnorm 逐位相同。
Status rmsnorm_long(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y, BufferId w,
                    std::uint32_t n, float eps, std::string_view task = {});

// 分组 RMSNorm：x / y 是 [rows, n] 连续行（f32），w 是 [hc, n] 连续 gamma 段。
// 第 r 行用 gamma 段 (r % hc)，y[r][i] = x[r][i] * scale_r * w[(r%hc)*n+i]。
//   - n ∈ [1, 8192]；rows ≥ 1；hc ≥ 1；eps 有限正数；x / y / w 互不相同。
//   - 行布局对应 [T, hc, n_embd] 摊平（行号 = t*hc + c）。
Status grouped_rmsnorm(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
                       BufferId w, std::uint32_t n, std::uint32_t hc, std::uint32_t rows,
                       float eps, std::string_view task = {});

// HC mixed：xn / gate 都是 [tokens, hc, n_embd] 摊平（行 = t*hc+c，行内 n_embd），
// mixed 是 [tokens, n_embd]。mixed[t,e] = (1/hc)·Σ_c xn·sigmoid(gate)，按 c 升序。
//   - n_embd ≥ 1；hc ≥ 2；tokens ≥ 1；xn / gate / mixed 互不相同。
Status hc_gate_mean(PipelineCache& cache, QueueSet& queues, BufferId xn, BufferId gate,
                    BufferId mixed, std::uint32_t n_embd, std::uint32_t hc, std::uint32_t tokens,
                    std::string_view task = {});

// HC combine：[tokens, hc, n_embd] 摊平的 residual → cur；block_out 是 [tokens, n_embd]，
// inject 是 [tokens, hc]。w = 2·sigmoid(inject/hc)；cur = residual + block_out·w。
//   - n_embd ≥ 1；hc ≥ 2；tokens ≥ 1；residual / block_out / inject / cur 两两不同。
Status hc_combine(PipelineCache& cache, QueueSet& queues, BufferId residual, BufferId block_out,
                  BufferId inject, BufferId cur, std::uint32_t n_embd, std::uint32_t hc,
                  std::uint32_t tokens, std::string_view task = {});

// y[i] = silu(x[i] · scale)，n ≥ 1；x / y 互不相同。
Status silu_scale(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y, std::uint32_t n,
                  float scale, std::string_view task = {});

// PLE signed-sqrt 门：key_norm / query_norm 是 [tokens, hc, n_embd] 摊平，gate 是
// [tokens, hc]。每个 (t,c)：s = (Σ_d key_n·query_n)·(1/√n_embd)（d 升序 f32 累加），
// gate = sigmoid(sgn(s)·sqrt(max(|s|, 1e-6)))。n_embd ∈ [1, 8192]；hc ≥ 1；tokens ≥ 1。
Status ple_gate(PipelineCache& cache, QueueSet& queues, BufferId key_norm, BufferId query_norm,
                BufferId gate, std::uint32_t n_embd, std::uint32_t hc, std::uint32_t tokens,
                std::string_view task = {});

// gated[t,c,e] = value[t,e] · gate[t,c]；gated 是 [tokens, hc, n_embd] 摊平。
Status ple_gated(PipelineCache& cache, QueueSet& queues, BufferId value, BufferId gate,
                 BufferId gated, std::uint32_t n_embd, std::uint32_t hc, std::uint32_t tokens,
                 std::string_view task = {});

// PLE depthwise 因果膨胀卷积 + silu：x 是 [tokens, channels]，hist 是
// [hist_len, channels]（最旧在前，hist_len = (kernel_size-1)·dilation），
// kernel 是 [channels, kernel_size] 行主序（tap 连续，F32 或 BF16），out 是
// [tokens, channels]。padded = hist + x；
//   out[t,ch] = silu(Σ_{k=0}^{K-1} kernel[ch][k] · padded[t + k·dil][ch])。
// 累加按 k 升序（与 gguf/scalar/qwen4exp_ple.py:ple_conv_step 同序）。
Status ple_conv(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId hist, BufferId kernel,
                BufferId out, std::uint32_t channels, std::uint32_t tokens,
                std::uint32_t kernel_size, std::uint32_t dilation, bool kernel_is_bf16,
                std::string_view task = {});

// 卷积历史滚动：new_hist[j] = padded[tokens + j]（j ∈ [0, hist_len)），
// padded = hist + x（行 = [tokens, channels] / [hist_len, channels]）。
// hist 与 new_hist 必须是不同缓冲（读旧写新）；x 与两者也不同。
Status ple_conv_history(PipelineCache& cache, QueueSet& queues, BufferId hist, BufferId x,
                        BufferId new_hist, std::uint32_t channels, std::uint32_t tokens,
                        std::uint32_t hist_len, std::string_view task = {});

// out[i] = hidden[i] + (gated[i] + conv_out[i])（源码 :1294 的嵌套 add 顺序），
// n_total ≥ 1；hidden / gated / conv_out / out 两两不同。
Status ple_add3(PipelineCache& cache, QueueSet& queues, BufferId hidden, BufferId gated,
                BufferId conv_out, BufferId out, std::uint32_t n_total,
                std::string_view task = {});

// ---------------------------------------------------------------------------
// H03（fusion）新增内核（默认关，只由 engine 的 H03 开关路径调用）
// ---------------------------------------------------------------------------

// 融合 gemm 输出 [tokens, hc_lr+hc] 按行段拆：lo_act[t, r] = silu(fused[t, r]·scale)
// （r < hc_lr），inject[t, j] = fused[t, hc_lr+j]（后 hc 列原样、不缩放）。
//   - hc_lr ≥ 1；hc ≥ 1；tokens ≥ 1；scale 有限；fused/lo_act/inject 三者互异。
Status hc_split_silu(PipelineCache& cache, QueueSet& queues, BufferId fused, BufferId lo_act,
                     BufferId inject, std::uint32_t hc_lr, std::uint32_t hc,
                     std::uint32_t tokens, float scale, std::string_view task = {});

// HC combine + 下一趟 grouped RMSNorm 合批（一个 kernel 两个输出）：
//   cur[row] = residual[row] + block_out[t]·w，w = 2·sigmoid(inject[t,c]/hc)
//   xn[row]  = cur[row] · scale_row · gamma[c]（row = t·hc+c；归约序同 grouped_rmsnorm）
// 数值与「rt::hc_combine 后接 rt::grouped_rmsnorm(n_embd, hc, rows=tokens·hc)」逐位相同。
Status hc_combine_norm(PipelineCache& cache, QueueSet& queues, BufferId residual,
                       BufferId block_out, BufferId inject, BufferId gamma, BufferId cur,
                       BufferId xn, std::uint32_t n_embd, std::uint32_t hc,
                       std::uint32_t tokens, float eps, std::string_view task = {});

// down 投影 + silu(·scale) 单内核（门控激活并入矩阵乘尾端）：
//   y[t, r] = silu((W[r]·x[t])·scale)；F32 / Q8_0 / BF16 三种权重格式。
// 数值与「rt::gemm_f32/gemm_q8_0 后接 rt::silu_scale」逐位相同（同一累加顺序/表达式）。
Status hc_down_silu_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                        BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                        float scale, std::string_view task = {});
Status hc_down_silu_q8_0(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                         BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                         float scale, std::string_view task = {});
Status hc_down_silu_bf16(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                         BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                         float scale, std::string_view task = {});

// 输出头 argmax 融合：W [rows, n]·x（单向量）的逐行点积 + 最大值/行号。
// partials 为调用方持有的 uint32 缓冲，长度 ≥ 2·ceil(rows/256)（每线程组 256 行，
// 写 [value 位模式, 行号]）。组间归约由调用方对部分量做（值比较、并列取小行号 ==
// CPU argmax 扫描语义；NaN：行 0 视为 +inf，其余视为 -inf）。
//   - n ∈ [1, 8192]；rows ≥ 1；w/x/partials 互异。
Status output_argmax_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                         BufferId partials, std::uint32_t n, std::uint32_t rows,
                         std::string_view task = {});
Status output_argmax_q8_0(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                          BufferId partials, std::uint32_t n, std::uint32_t rows,
                          std::string_view task = {});

// ---------------------------------------------------------------------------
// H05 submit 新增内核（默认关，只由 engine 的 QWEN4EXP_H05_BATCH=1 路径调用）
// ---------------------------------------------------------------------------

// 批量 IMROPE：x / y 是 [n_rows, n_heads_per_row, head_dim] 连续 f32（每 row
// 有 n_heads_per_row 个头、每头 head_dim 维）。第 r 个 row 的每个头用同一个
// 位置 pos_r = pos0 + r·pos_step（四轴同值——engine 的 makeRopeParams 即把四个
// 轴都设成该 token/块的位置）。每个头 (r, h) 的旋转与
//   rt::rope(n_heads = n_heads_per_row, head_dim, n_dims_rot, freq_base,
//            sections, pos = {pos_r, pos_r, pos_r, pos_r})
// 逐语句相同（同一频率算法 f64 pow 后转 f32、同一 theta = float(pos_r)·freq、
// 同一 cos/sin 与乘加表达式）→ **逐位相同**（h05_submit_selftest 逐位断言）。
// 一次核调用覆盖全部 n_rows×n_heads_per_row 个头：按头切块、每块 ≤ 65535 个头
// （Apple GPU grid 每维上限；head = tid.y + head_base），多块编进同一个
// submitBatch（一次 wait）；单块时 grid = {1, chunk_heads, 1}、
// threadsPerGroup = {min(256, head_dim), 1, 1}。
// 校验（InvalidArgument, stage="queue"）：n_rows == 0；n_heads_per_row == 0；
// head_dim 不在 [1, 256]；n_dims_rot 为奇数 / < 2 / > head_dim；sections 之和
// 不等于 n_dims_rot/2；freq_base 非有限正数；pos0 或最大位置
// pos0 + (n_rows−1)·pos_step 超过 2^24；x == y；总头数超过 uint32。
struct RopeBatchParams {
    std::uint32_t n_heads_per_row = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t n_dims_rot = 0;
    double freq_base = 0.0;
    std::array<std::uint32_t, 4> sections{};
    std::uint32_t pos0 = 0;
    std::uint32_t pos_step = 0;
};
Status rope_batch(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
                  const RopeBatchParams& p, std::uint32_t n_rows,
                  std::string_view task = {});

}  // namespace rt

#endif  // RT_QWEN4EXP_KERNELS_HC_HPP
