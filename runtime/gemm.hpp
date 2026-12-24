// runtime/gemm.hpp —— E06 gemm 的产品入口（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-gemm.md（v3.2）。gemm：边读边解量化的多位置矩阵乘
// y[t][r] = Σ_{i<n} dequant(W[r][i])·x[t][i]（设计 §1.1）。x 是 [tokens][n]
// 行主序 float32，y 是 [tokens][rows] 行主序 float32，T 个位置共用一份 W。
//
// .01 实现 F32 与 BF16 两个入口；.02 追加 Q8_0 与 IQ4_NL 两个入口；.03（本卡）
// 追加 Q4_K 的声明与实现（设计 §8.1 的文件归属表）。
//
// 缓冲由调用方持有：调用方向 BufferPool 借（allocate），入口返回后才 release；
// 入口返回非 Ok 时输出缓冲内容无意义、不得读（设计 §6.1）。
#ifndef RT_GEMM_HPP
#define RT_GEMM_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace rt {

// 等真实完成的等待上限（设计 §6.1 的 kGemmWaitTimeoutMs）。
inline constexpr std::uint64_t kGemmWaitTimeoutMs = 60000;

// F32 权重的 gemm（设计 §1.1 / §6.3.1）：y[t][r] = Σ_i W[r][i]·x[t][i]，元素是
// 行内偏移 4·i 处的 float32，免解码。
//   - 校验（设计 §5.2，全部 InvalidArgument(stage=queue)）：1 ≤ n ≤ 8192、
//     1 ≤ rows ≤ 1048576、1 ≤ tokens ≤ 2097152、rows·stride ≤ 2^30（64 位算）、
//     tokens·n ≤ 2^32−1、tokens·rows ≤ 2^32−1（64 位算）、W / x / y 两两不同。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·n·4（拒收路径不写；与
//     tokens 无关——T 个位置共用一份 W，设计 §6.1 R11）。
Status gemm_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// BF16 权重的 gemm（设计 §1.1 / §6.3.2）：元素是行内偏移 2·i 处的 2 字节小端
// uint16，位模式左移 16 位塞进 float32 高位（转换精确，先转 float32 再算）。
//   - 校验同 gemm_f32，stride 换成 n·2。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·n·2（拒收路径不写）。
Status gemm_bf16(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                 std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// Q8_0 权重的 gemm（设计 §1.1 / §6.3.3）：块 34 字节 / 32 元素；d = 块内 [0:2]
// 的小端 fp16（先转 float32），元素 j = 块内 [2+j] 的有符号 int8，值 = d·q。
//   - 校验同 gemm_f32，stride 换成 ceil(n/32)·34。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·stride（与 tokens 无关）。
Status gemm_q8_0(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                 std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// IQ4_NL 权重的 gemm（设计 §1.1 / §6.3.4）：块 18 字节 / 32 元素；d = 块内
// [0:2] 的小端 fp16（先转 float32）；块内 j < 16 取 qs[j] 低 nibble、j ≥ 16 取
// qs[j−16] 高 nibble；值 = d·LUT[nibble]（LUT 是 MSL 源码里的常量）。
//   - 校验同 gemm_f32，stride 换成 ceil(n/32)·18。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·stride（与 tokens 无关）。
Status gemm_iq4_nl(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                   std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                   std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// Q4_K 权重的 gemm（设计 §1.1 / §6.3.5）：块 144 字节 / 256 元素；d = 块内
// [0:2]、dmin = 块内 [2:4] 的小端 fp16（先转 float32）；块内 [4:16] 的 12 字节
// scales 解包成 8 个 6 位刻度 sc[0..7] 与 8 个 6 位极小值 m[0..7]；一行 256 个
// 元素分 4 组（每组 64 个），组内前 32 个用低 nibble（sc[2g]/m[2g]）、后 32 个
// 用高 nibble（sc[2g+1]/m[2g+1]）；值 = d·sc·q − dmin·m（两步乘法，位置照 E05）。
//   - 校验同 gemm_f32，stride 换成 ceil(n/256)·144。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·stride（与 tokens 无关）。
Status gemm_q4_k(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                 std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// Q4_1 权重的 gemm（卡 F03-pre.Q4_1.gemm.01；设计 F-engine.md v2.1 §5.1）：
// 块 20 字节 / 32 元素；d = 块内 [0:2]、m = 块内 [2:4] 的小端 fp16（先转
// float32）；块内前 16 个元素取 qs[j] 的低 nibble、后 16 个取 qs[j] 的高
// nibble；值 = nibble·d + m。累加按元素序（块内 0..15 低、16..31 高）。
//   - 校验同 gemm_f32，stride 换成 ceil(n/32)·20；额外要求 n 是 32 的整数倍
//     （Q4_1 的权威解码以整块为前提，非整块按 InvalidArgument(stage=queue)
//     拒收，在碰 GPU 之前）。
//   - weightBytesRead 非空时：通过全部校验后赋 rows·stride（与 tokens 无关）。
Status gemm_q4_1(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                 std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

// H06 grouped（E06 纯追加；既有 gemm_* 入口的签名与实现一行不动）：不提交，只
// 构造一条 Q4_K 多位置 gemm 的 BatchCommand（见 runtime.hpp），供
// QueueSet::submitBatch 把「按专家聚组的多位置 gemm + 聚集/散射拷贝」编进同一个
// 命令缓冲。
//   - 内核 `gemm_q4_k_offset`：算术与 gemm_q4_k / gemv_q4_k_offset 逐语句相同
//     （同一 Q4_K 解码、同一行内累加顺序），只在寻址上加三个偏移：
//       w 的 64 位字节偏移 weightOffset（专家切片 id×sliceBytes，须 144 字节块
//       对齐）；x 的 64 位元素偏移 xElemOffset；y 的 64 位元素偏移 yElemOffset。
//     内核源码串 = kGemmQ4KMsl + 偏移扩展段（既有 kGemmQ4KMsl 一字未改，两者
//     缓存键不同）。因此同一 x 行、同一权重切片下，结果与 gemv_q4_k_offset /
//     gemm_q4_k 逐位相同（H06 硬门「聚组后逐 token 输出与未聚组逐位一致」）。
//   - 校验：validateGemm（n/rows/tokens/体积/别名）→ weightOffset % 144 == 0 →
//     weightOffset + rows·stride 不溢出 uint64 → xElemOffset + tokens·n、
//     yElemOffset + tokens·rows 不溢出 uint64 → **单条命令网格上限**：
//     groupsPerGrid[0] = ceil(tokens·rows/256) ≤ 65535（Apple GPU 每维上限；即
//     tokens·rows ≤ 16,776,960），超限拒收（InvalidArgument(stage=queue)，提示改用
//     gemm_q4_k_offset_commands 切块）；全部失败发生在 cache.get 之前，out 置空。
//   - args = W(Read) / x(Read) / y(ReadWrite) / 40 字节参数块 ConstBytes
//     （n(u32)@0 + rows(u32)@4 + tokens(u32)@8 + 0(u32)@12 + weightOffset(u64)@16 +
//     xElemOffset(u64)@24 + yElemOffset(u64)@32，小端，字节写进 out.constBytes）；
//     dispatch = gemmDispatch(tokens, rows)（256 线程 / 组，每 (行, 位置) 一线程）。
Status gemm_q4_k_offset_command(PipelineCache& cache, BufferId w, BufferId x, BufferId y,
                                std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                                std::uint64_t weightOffset, std::uint64_t xElemOffset,
                                std::uint64_t yElemOffset, BatchCommand& out,
                                std::string_view task = {});

// H06 grouped（B1 修复；E06 纯追加）：与 gemm_q4_k_offset_command 同一条命令
// 形状，但按 T 维**切块**——把 tokens 拆成若干段（每段 tokens·rows ≤
// 65535·256 = 16,776,960，即单条命令 groupsPerGrid[0] ≤ 65535），每段一条
// gemm_q4_k_offset 命令**追加**到 out（不清空 out；同一批 submitBatch 内按序
// 串行 + buffer 屏障）。段内 xElemOffset/yElemOffset 自动加 done·n / done·rows；
// 权重切片偏移不变。每行输出独立计算（同内核/同参数/同调度）→ 切块与不切块
// 逐位相同。校验同 gemm_q4_k_offset_command（对完整 tokens 做溢出检查；rows ≤
// 1048576 → 每段至少 16 行）。失败时 out 可能已追加部分命令（调用方丢弃即可），
// 不碰 GPU。
Status gemm_q4_k_offset_commands(PipelineCache& cache, BufferId w, BufferId x, BufferId y,
                                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                                 std::uint64_t weightOffset, std::uint64_t xElemOffset,
                                 std::uint64_t yElemOffset, std::vector<BatchCommand>& out,
                                 std::string_view task = {});

}  // namespace rt

#endif  // RT_GEMM_HPP
