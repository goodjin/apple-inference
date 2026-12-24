// runtime/gemm_q8_0_simdgroup.hpp —— H04 tensor：Q8_0 矩阵乘的 Metal simdgroup
// 矩阵原语试验内核（E05 纯追加新文件；不改 runtime/gemm.cpp / gemv.cpp 任何既有行）。
//
// 权威设计：docs/engine/design/H-engine.md v2 §2③ H04 行（「runtime/gemm_q4_k_simdgroup.
// {hpp,cpp} 等」新文件）与 H01 报告的「kernel 形状受限项」：attn.out_proj（2048×4096）、
// ssm.out_proj（2048×4096）、attn.proj.k/v（512×2048）、ple.inject.gemm_value
// （2048×2048）、moe.shexp.gemm_{gate,up,down}（512×2048 / 2048×512）在本模型里
// 都是 **Q8_0** 权重而非 Q4_K，所以另起一个同型新文件覆盖这些形状。
//
// 入口：gemm_q8_0_simdgroup，数学式与块几何同 rt::gemm_q8_0（块 34 字节 /
// 32 元素；d = 块内 [0:2] 小端 fp16 转 f32；32 个有符号 int8；值 = d·q），
// 校验与 weightBytesRead 口径同 rt::gemm_q8_0。累加顺序由 simdgroup_matrix
// 8x8 片块决定 → 与既有内核不逐位，按档 B 容差对拍。
#ifndef RT_GEMM_Q8_0_SIMDGROUP_HPP
#define RT_GEMM_Q8_0_SIMDGROUP_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>

namespace rt {

inline constexpr std::uint64_t kGemmQ8_0SimdgroupWaitTimeoutMs = 60000;

Status gemm_q8_0_simdgroup(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                           BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                           std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

}  // namespace rt

#endif  // RT_GEMM_Q8_0_SIMDGROUP_HPP
