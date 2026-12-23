// runtime/qwen4exp_kernels_gdn.hpp —— GDN 内核的产品入口（纯 C++20，不含 ObjC 类型）：
// G03.01 短卷积 gdn_conv_step 与 G04.02 递推状态更新 gdn_recurrent。
//
// 权威设计：docs/engine/design/G-engine.md v2 §4.1（SSM conv 历史 30 层 ×
// 8192 通道 × 3 步）、§5.2「GDN 短卷积」行 /「GDN 递推状态更新」行、
// §5.3 G03.01 / G04.02 行、§7.2 G03 / G04 行；
// 冻结公式参照 gguf/scalar/qwen4exp_gdn.py:gdn_conv_step（G00-pre）：
//
//   padded = conv_state (K-1 = 3 步，最旧在前) ++ qkv (T 个 token)
//   raw[t][c] = Σ_{k=0..K-1} kernel[c][k] * padded[t + k][c]
//   conv_out[t][c] = silu(raw[t][c]) = raw / (1 + exp(-raw))
//   new_conv_state[r][c] = padded[T + r][c]（r = 0..K-2，即最后 K-1 行）
//
// 无 dilation：dilation=1，逐行滑窗、历史 K-1=3 步（qwen4exp.cpp:232 的
// ssm_conv1d 无膨胀）。同模型 PLE conv 是核 4、膨胀 3、历史 9 步
// （qwen4exp.cpp:1259-1267），是两个不同的卷积，勿混（findings N2）。
// silu 在本内核 MSL 里内联（raw/(1+exp(-raw))），与 E04 的 silu_main 是两条
// 实现、同式同 f32 口径（fastMathEnabled=false），改一处需同步另一处
// （findings N7）。
//
// 数据布局（行主序，与冻结参照一致）：
//   qkv            [tokens, channels] f32（当前块，T >= 1）
//   conv_state     [kernel_size - 1, channels] f32（历史，最旧在前；清零可重放）
//   kernel         [channels, kernel_size] f32（GGUF ssm_conv1d.weight dims
//                  {K, 8192}：ne0=K 最快 → 内存即 [channel][tap] 行主序；
//                  tap k=0 作用在最旧历史，tap k=K-1 作用在当前 token）。
//                  契约（评审 N1）：调用方/G09 负责分配 channels*kernel_size
//                  个 f32（字节数 == channels*kernel_size*4）；本入口不校验
//                  kernel 缓冲实际大小，分配不足会越界读
//   conv_out       [tokens, channels] f32（已过 silu）
//   new_conv_state [kernel_size - 1, channels] f32（滚动后的新历史；与输入
//                  conv_state 不是同一块，调用方随后自行换用）
//
// 调度几何：每个 (通道, 行) 一个线程。grid = {ceil(channels/256),
// tokens + kernel_size - 1, 1} × {256, 1, 1}。**tokens 上界**（评审 N2）：
// Metal grid y 维上限 65535 ⇒ tokens + kernel_size - 1 <= 65535，主模型 K=4
// 时 tokens <= 65532；当前 max_ctx=4096 不触发，G09 若放宽 max_ctx 需按
// <=4096/块 分块 prefill。行号 row < tokens 的线程算
// conv_out[row]；row >= tokens 的线程写 new_conv_state[row - tokens]（滚动
// 在同一趟里顺手做完）。每通道内 K 项按 k=0..K-1 串行 f32 累加（与
// ggml_ssm_conv 的 sumf 累加顺序一致，参照 f64 同序）。
//
// 缓冲由调用方持有（BufferPool allocate / release）；入口返回非 Ok 时输出
// 缓冲内容无意义、不得读。五个缓冲必须互不相同。
#ifndef RT_QWEN4EXP_KERNELS_GDN_HPP
#define RT_QWEN4EXP_KERNELS_GDN_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>

namespace rt {

// 等真实完成的等待上限（与 rt::kKernelWaitTimeoutMs 同口径）。
inline constexpr std::uint64_t kGdnConvWaitTimeoutMs = 60000;

// 核宽上限（主模型 ssm.conv_kernel=4；下界 2：历史 K-1 >= 1 行）。
inline constexpr std::uint32_t kGdnConvMaxKernel = 8;

// gdn_conv_step 的调用方参数。
struct GdnConvParams {
    std::uint32_t channels = 0;     // conv 通道数（主模型 8192）
    std::uint32_t kernel_size = 0;  // 核宽 K（主模型 4；2..kGdnConvMaxKernel）
    std::uint32_t tokens = 0;       // 当前块 token 数 T（>= 1）
};

// depthwise 因果短卷积 + silu + 历史滚动（G03.01）。
//   - 校验（提交前，InvalidArgument(stage="queue")）：channels >= 1、
//     2 <= kernel_size <= kGdnConvMaxKernel、tokens >= 1；五个缓冲两两不同。
//   - 数值：每 (t, c) 的 K 项乘加按 k 递增串行 f32；参照 f64 同序（档 A）。
Status gdn_conv_step(PipelineCache& cache, QueueSet& queues,
                     BufferId qkv, BufferId conv_state, BufferId kernel,
                     BufferId conv_out, BufferId new_conv_state,
                     const GdnConvParams& params, std::string_view task = {});

// ===========================================================================
// G04.02：GDN 递推状态更新（单 token autoregressive，delta-net-base.cpp:289-372）
//
// 冻结公式参照 gguf/scalar/qwen4exp_gdn.py:gdn_recurrent_step（G00-pre）与
// 设计 §5.2「GDN 递推状态更新」行 / §5.3 G04.02 行 / §7.2 G04 行（v1 的
// chunk 近似公式 state×(1−beta)+outer(k,v)×beta 已作废，不得使用）：
//
//   scale = 1/√S_k（S_k = head_dim = 128）          # delta-net-base.cpp:319
//   q ← q × scale                                    # :321
//   g = exp(gate)（每 v 头一个标量）                 # :339
//   state ← state × g（逐元素）                       # :340
//   sk = Σ_rows(state · k)  → sk[j] = Σ_i state[i,j]·k[i]   # :343-344
//   d = (v − sk) × beta                              # :347-348
//   state ← state + k ⊗ d   → state[i,j] += k[i]·d[j]       # :351-355
//   out = Σ_rows(state · (q×scale)) → out[j] = Σ_i state[i,j]·(q[i]·scale)  # :358-359
//
// 注意：先更新状态、再用更新后的状态算输出（源码 :351-359）；gate 在递推里
// 是 exp(gate) 乘状态（主模型 ssm_a 恒负 ⇒ gate 恒负 ⇒ exp(gate)<1 是衰减
// 因子，见 engine/qwen4exp_gdn.hpp 文件头「gate 符号约定」）；beta 门控 delta
// 项。T>1 的 prefill 在本阶段统一按 AR 逐步（设计 §5.2 末列），chunk 并行
// fused 路径不做。
//
// 数据布局（行主序 f32，与冻结参照一致）：
//   q, k        [heads, s_k]        f32（已 L2 归一 + 已按周期重复到 v 头；
//                                    q 的 1/√S_k 缩放在内核内做，调用方不预乘）
//   v           [heads, s_v]        f32
//   gate, beta  [heads]             f32（每 v 头一个标量；gate = 递推衰减对数率）
//   state       [heads, s_k, s_v]   f32（state[h][i][j]，i = 源码 ne0 维、
//                                    j = ne1 维；输入，不被本内核修改）
//   out         [heads, s_v]        f32（输出）
//   new_state   [heads, s_k, s_v]   f32（更新后的状态，与 state 不是同一块）
// 契约：八个缓冲由调用方分配（BufferPool）；本入口只校验两两不同，不校验
// 实际字节数（分配不足会越界读写）——**缓冲字节数契约由 G09 集成断言**
// （按 params 算期望字节数：q/k=heads*s_k*4、v=heads*s_v*4、
// gate/beta=heads*4、state/new_state=heads*s_k*s_v*4、out=heads*s_v*4）。
// 多 token AR：调用方逐 token 调用本入口，每步把 new_state 换作下一步的
// state（缓冲交换约定由 G09 编排并断言，findings N9）。
//
// 调度几何：每个 (v 头, 状态列 j) 一个线程——threadgroup x = s_v（≤1024），
// 线程组 = v 头。每个线程独占 state 的第 j 列，因此 sk / 列更新 / out 都是
// 线程内串行累加（i = 0..s_k-1，与参照 f64 同序），无需跨线程归约或屏障；
// 头与头之间无共享数据（无串扰）。
//
// 溢出语义：gate 过大时 exp 在 f32/Metal 下溢出为 +inf（不报错），随后
// 0×inf = NaN 与源码 f32 一致（参照 G00-pre 修复语义，评审①）。主模型
// gate = softplus(alpha+dt)·ssm_a 恒负，不触发。NaN 输入按 IEEE-754 传播
// （不拒绝）。
inline constexpr std::uint64_t kGdnRecurrentWaitTimeoutMs = 60000;

// 状态列数（s_v）的线程组上限：s_v 个线程组成一个 threadgroup（Metal 上限
// 1024 线程）。主模型 s_v=128 远低于上限。
inline constexpr std::uint32_t kGdnRecurrentMaxHeadDim = 1024;

// gdn_recurrent 的调用方参数。
struct GdnRecurrentParams {
    std::uint32_t heads = 0;  // v 头数（主模型 32）
    std::uint32_t s_k = 0;    // 状态行数 / k 维（主模型 128）
    std::uint32_t s_v = 0;    // 状态列数 / v 维（主模型 128；须 == s_k）
};

// GDN 单 token 递推状态更新（G04.02）。
//   - 校验（提交前，InvalidArgument(stage="queue")，不编译内核、不碰 GPU）：
//     heads >= 1、s_k >= 1、s_v >= 1、s_v <= kGdnRecurrentMaxHeadDim、
//     s_k == s_v（源码 GGML_ASSERT(S_k == S_v)）；八个缓冲两两不同。
//   - 数值：每 (h, j) 线程内 i 递增串行 f32；参照 f64（档 C，容差见设计
//     §3.2：128 步实测 max_abs 作 atol、rtol = 2u）。fastMathEnabled 恒
//     false（与 E04/G03 一致）。
Status gdn_recurrent(PipelineCache& cache, QueueSet& queues,
                     BufferId q, BufferId k, BufferId v,
                     BufferId gate, BufferId beta,
                     BufferId state, BufferId out, BufferId new_state,
                     const GdnRecurrentParams& params, std::string_view task = {});

}  // namespace rt

#endif  // RT_QWEN4EXP_KERNELS_GDN_HPP
