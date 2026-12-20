// runtime/gemv.hpp —— E05 gemv 的产品入口（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-gemv.md（v2）。gemv：边读边解量化的单向量乘
// y[r] = Σ_{i<n} dequant(W[r][i])·x[i]（设计 §1.1）。本头声明两个入口：
// gemv_f32（F32 权重）、gemv_bf16（BF16 权重）；Q8_0 / IQ4_NL / Q4_K 由后续
// 实现卡各自追加。
//
// 缓冲由调用方持有：调用方向 BufferPool 借（allocate），入口返回后才 release；
// 入口返回非 Ok 时输出缓冲内容无意义、不得读（设计 §6.1）。
#ifndef RT_GEMV_HPP
#define RT_GEMV_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>

namespace rt {

// 等真实完成的等待上限（设计 §6.1 的 kGemvWaitTimeoutMs）。
inline constexpr std::uint64_t kGemvWaitTimeoutMs = 60000;

// F32 权重的 gemv（设计 §1.1 / §6.3.1）：y[r] = Σ_i W[r][i]·x[i]，元素是行内
// 偏移 4·i 处的 float32，免解码。
//   - 校验（设计 §5.2，全部 InvalidArgument(stage=queue)）：1 ≤ n ≤ 8192、
//     1 ≤ rows ≤ 1048576、rows·(n·4) ≤ 2^30（64 位算）、W / x / y 两两不同。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·n·4（拒收路径不写）。
Status gemv_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                std::uint32_t n, std::uint32_t rows,
                std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// BF16 权重的 gemv（设计 §1.1 / §6.3.2）：元素是行内偏移 2·i 处的 2 字节小端
// uint16，位模式左移 16 位塞进 float32 高位（转换精确，先转 float32 再算）。
//   - 校验同 gemv_f32，stride 换成 n·2。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·n·2（拒收路径不写）。
Status gemv_bf16(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows,
                 std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

}  // namespace rt

#endif  // RT_GEMV_HPP
