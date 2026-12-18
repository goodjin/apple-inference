// runtime/kernels.hpp —— E04 逐点内核的产品入口（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-kernels.md（v3.1，§1 数学定义、§2.2 MSL 签名与
// buffer 索引、§2.3 参数块字节布局、§3 调度几何、§5 提交期拒收清单、§6.5 入口
// 签名与收尾语义）。实现卡 E04.01。
//
// 本卡只实现 rmsnorm 与 l2norm（设计 §8.1 的 E04.01）；silu / swiglu / residual /
// rope 由 E04.02 在同一分支、同一自测文件里追加，本头不声明它们。
//
// 调用约定（设计 §6.1 / §6.5）：
//   - 缓冲由调用方持有：调用方向 rt::BufferPool 借 x / y / w（rmsnorm）或 x / y
//     （l2norm），入口返回后（Ok）才 release；任何非 Ok 返回时输出内容无意义。
//   - 缓冲长度是调用方前提：各至少 n·4 字节。rt::BufferPool 没有按 id 查长度的
//     接口（公开面只有 setQuotaBytes / stats / allocate / release /
//     usableAlignment），入口不检查、也不为此加 API（设计 §5）。
//   - 入口内部顺序固定：提交前校验（全部 InvalidArgument(stage=queue)）→
//     PipelineCache::get（源码在前，默认 CompileOptions{}）→ 栈上拼参数块 →
//     构造 args → QueueSet::submit → QueueSet::wait → 收尾。
//   - 锁纪律照 E-runtime-core v5.4：get 在任何锁之外调用，入口不在完成回调里调用。
#ifndef RT_KERNELS_HPP
#define RT_KERNELS_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>

namespace rt {

// 等真实完成的等待上限（设计 §6.5 的 kKernelWaitTimeoutMs）。E04 不用测试专用
// 头里的 kCompletionWaitMs（那属于 runtime_test_support）。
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

}  // namespace rt

#endif  // RT_KERNELS_HPP
