// runtime/gemv.hpp —— E05 gemv 的产品入口（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-gemv.md（v2.3）。gemv：边读边解量化的单向量乘
// y[r] = Σ_{i<n} dequant(W[r][i])·x[i]（设计 §1.1）。本头声明已实现的六个入口：
// gemv_f32（F32 权重）、gemv_bf16（BF16 权重）、gemv_q8_0（Q8_0 权重）、
// gemv_iq4_nl（IQ4_NL 权重）、gemv_q4_k（Q4_K 权重）、gemv_q4_1（Q4_1 权重，
// 卡 F03-pre.Q4_1.gemv.01，设计 F-engine.md v2.3 §5.1 / §11.1）。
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

// Q8_0 权重的 gemv（设计 §1.1 / §6.3.3）：块 34 字节 / 32 元素；d = 块内
// [0:2] 的小端 fp16（先转 float32），元素 j = 块内 [2+j] 的有符号 int8，
// 值 = d·q；stride = ceil(n/32)·34。
//   - 校验同 gemv_f32，stride 换成 ceil(n/32)·34。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·stride（拒收路径不写）。
Status gemv_q8_0(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows,
                 std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// IQ4_NL 权重的 gemv（设计 §1.1 / §6.3.4）：块 18 字节 / 32 元素；d = 块内
// [0:2] 的小端 fp16（先转 float32）；块内 j < 16 取 qs[j] 低 nibble、
// j ≥ 16 取 qs[j−16] 高 nibble；值 = d·LUT[nibble]，LUT 是 MSL 源码里的
// 16 项常量（设计 §6.3.4）；stride = ceil(n/32)·18。
//   - 校验同 gemv_f32，stride 换成 ceil(n/32)·18。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·stride（拒收路径不写）。
Status gemv_iq4_nl(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                   std::uint32_t n, std::uint32_t rows,
                   std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// Q4_K 权重的 gemv（设计 §1.1 / §6.3.5）：块 144 字节 / 256 元素；d = 块内
// [0:2] 与 dmin = 块内 [2:4] 的小端 fp16（先转 float32）；块内 [4:16] 的 12 字节
// scales 解包成 8 个 6 位刻度 sc[0..7] 与 8 个 6 位极小值 m[0..7]（照设计
// §6.3.5）；值 = d·sc·q − dmin·m；stride = ceil(n/256)·144。
//   - 校验同 gemv_f32，stride 换成 ceil(n/256)·144。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·stride（拒收路径不写）。
Status gemv_q4_k(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows,
                 std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// Q4_1 权重的 gemv（卡 F03-pre.Q4_1.gemv.01；设计 F-engine.md v2.3 §5.1 / §11.1）：
// 块 20 字节 / 32 元素；d = 块内 [0:2]、m = 块内 [2:4] 的小端 fp16（先转
// float32）；块内 [4:20] 是 16 字节 qs：前 16 个元素取 qs[j] 的低 nibble
// （值 = (qs[j]&0xF)·d + m），后 16 个元素取 qs[j] 的高 nibble
// （值 = (qs[j]>>4)·d + m）；按元素序（低 nibble 0..15、高 nibble 16..31）
// 累加。stride = (n/32)·20（n 必须是 32 的整数倍）。
//   - 校验（设计 §5.2，全部 InvalidArgument(stage=queue)）：同 gemv_f32
//     （1 ≤ n ≤ 8192、1 ≤ rows ≤ 1048576、rows·stride ≤ 2^30、W / x / y
//     两两不同），再要求 n % 32 == 0（Q4_1 的权威解码以整块为前提，非整块
//     在碰 GPU 之前拒收）。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·stride（拒收路径不写）。
//   - 与 gemm_q4_1 的 T=1 路径逐位相同（共用 runtime/q4_1_msl.hpp 的同一段
//     MSL 解码与累加片段，同一累加顺序；F03-pre.Q4_1.gemv.01 验收核心）。
Status gemv_q4_1(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows,
                 std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

}  // namespace rt

#endif  // RT_GEMV_HPP
