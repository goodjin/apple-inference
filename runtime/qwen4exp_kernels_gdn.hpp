// runtime/qwen4exp_kernels_gdn.hpp —— G03.01 GDN 短卷积内核的产品入口（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §4.1（SSM conv 历史 30 层 ×
// 8192 通道 × 3 步）、§5.2「GDN 短卷积」行、§5.3 G03.01 行、§7.2 G03 行；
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

}  // namespace rt

#endif  // RT_QWEN4EXP_KERNELS_GDN_HPP
