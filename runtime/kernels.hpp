// runtime/kernels.hpp —— E04 逐点内核的产品入口（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-kernels.md（v3.4）。本头声明六个内核：rmsnorm、
// l2norm、silu、swiglu、residual、rope。
//
// 缓冲由调用方持有：调用方向 BufferPool 借（allocate），入口返回后才 release；
// 入口返回非 Ok 时输出缓冲内容无意义、不得读（设计 §6.5）。
#ifndef RT_KERNELS_HPP
#define RT_KERNELS_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <array>
#include <cstdint>
#include <string_view>

namespace rt {

// 等真实完成的等待上限（设计 §6.5 的 kKernelWaitTimeoutMs）。
inline constexpr std::uint64_t kKernelWaitTimeoutMs = 60000;

// RMSNorm：y[i] = x[i] * (1 / sqrt(mean(x²) + eps)) * w[i]。
//   - eps 加在 mean 上（不是加在平方和上），必须为有限正数。
//   - weight 不可缺（设计 §2.2 的 B 定案：Metal 要求函数声明的每个 buffer 索引
//     都有绑定；纯归一化由调用方传全 1 块）。
//   - x / y / w 三个缓冲必须互不相同（设计 §5.2 K5）。
Status rmsnorm(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y, BufferId w,
               std::uint32_t n, float eps, std::string_view task = {});

// L2 归一：y[i] = x[i] / sqrt(Σx² + eps)。
//   - eps 直接加在平方和上（闭式，参照 gguf/scalar/l2norm.py）。
//   - x / y 两个缓冲必须互不相同（设计 §5.2 K5）。
Status l2norm(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
              std::uint32_t n, float eps, std::string_view task = {});

// SiLU：y[i] = x[i] / (1 + exp(-x[i]))（设计 §1.5；参照 gguf/scalar/activation.py）。
//   - x / y 必须互不相同；n 取 1..2049（设计 §5.2 K7）。
Status silu(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
            std::uint32_t n, std::string_view task = {});

// SwiGLU：y[i] = silu(gate[i]) * up[i]（设计 §1.5）。
//   - gate / up / y 三个缓冲必须互不相同；n 取 1..2049。
Status swiglu(PipelineCache& cache, QueueSet& queues, BufferId gate, BufferId up, BufferId y,
              std::uint32_t n, std::string_view task = {});

// 残差加法：y[i] = a[i] + b[i]（设计 §1.6；HC 的带权残差不在 E04 范围）。
//   - a / b / y 三个缓冲必须互不相同；n 取 1..2049。
Status residual(PipelineCache& cache, QueueSet& queues, BufferId a, BufferId b, BufferId y,
                std::uint32_t n, std::string_view task = {});

// rope 的调用方参数（按模型 KV 填；设计 §6.5 的 RopeParams）。
//   - sections 四项之和必须等于 n_dims_rot / 2；pos 每项 ≤ 2^24；
//   - freq_base 必须有限且 > 0；频率与 IMROPE 轴映射都由入口算（设计 §1.4）。
//   - pos 是无符号数：调用方传负数会回绕成很大的值，被「pos ≤ 2^24」校验拒收
//     （错误信息说的是上界，不是「负数」）。
struct RopeParams {
    std::uint32_t n_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t n_dims_rot = 0;
    double freq_base = 0.0;
    std::array<std::uint32_t, 4> sections{};
    std::array<std::uint32_t, 4> pos{};
};

// IMROPE（设计 §1.4）：只旋转每个 head 的前 n_dims_rot 维，半分对
// (j, j + n_dims_rot/2)；其余维原样拷贝。x / y 必须互不相同。
Status rope(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
            const RopeParams& p, std::string_view task = {});

}  // namespace rt

#endif  // RT_KERNELS_HPP
