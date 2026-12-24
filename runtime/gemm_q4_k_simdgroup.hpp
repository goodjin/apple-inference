// runtime/gemm_q4_k_simdgroup.hpp —— H04 tensor：Q4_K 矩阵乘的 Metal simdgroup
// 矩阵原语试验内核（E05 纯追加新文件；不改 runtime/gemm.cpp / gemv.cpp 任何既有行）。
//
// 权威设计：docs/engine/design/H-engine.md v2 §2③ H04 行、§6.1 写锁、§3.1 对照协议、
// §4.1 开关 QWEN4EXP_H04_SIMDGROUP、§7① 待核实。
//
// 入口（与既有 gemm_q4_k 同形、同校验，结果按档 B 容差等价——simdgroup 8x8 片块
// 改变累加顺序，不逐位）：
//   - gemm_q4_k_simdgroup：边读边解 Q4_K，用 Metal simdgroup_matrix<float,8,8>
//     的 8x8 矩阵乘算 y[t][r] = Σ_i dequant(W[r][i])·x[t][i]；支持任意 T（含
//     T=1 / 2 / 4 / 8 小批量与预填 T>1 的 gemm 形状），走残块路径（rows / cols
//     不整除 8 时越界行/列补零、写回加边界守卫）。
//   - mul_mat_id_q4_k_simdgroup（runtime/mul_mat_id_q4_k_simdgroup.hpp，单独新
//     文件）：mul_mat_id_q4_k 的镜像，只把内层 gemv_q4_k 换成本内核。
// 开关：QWEN4EXP_H04_SIMDGROUP（默认 0 = 现路径）；调用侧分派在
// engine/qwen4exp_hc.cpp（gemm_apply 的 Q4_K 分支）与 engine/qwen4exp_moe.cpp
// （mul_mat_id 的三处调用）。
#ifndef RT_GEMM_Q4_K_SIMDGROUP_HPP
#define RT_GEMM_Q4_K_SIMDGROUP_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>

namespace rt {

// 等真实完成的等待上限（照 kGemmWaitTimeoutMs / kMoeWaitTimeoutMs）。
inline constexpr std::uint64_t kGemmQ4KSimdgroupWaitTimeoutMs = 60000;

// Q4_K 权重的 simdgroup 矩阵原语 gemm（H04 试验内核）：数学式与块几何同
// rt::gemm_q4_k（块 144 字节 / 256 元素；d / dmin 小端 fp16；scales 12 字节
// 解包 8 个 6 位 sc 与 8 个 6 位 m；4 组 × 64 元素，组内前 32 低 nibble、
// 后 32 高 nibble；值 = d·sc·q − dmin·m），校验与 weightBytesRead 口径同
// rt::gemm_q4_k（1 ≤ n ≤ 8192、1 ≤ rows ≤ 1048576、1 ≤ tokens ≤ 2097152、
// rows·stride ≤ 2^30、tokens·n / tokens·rows ≤ 2^32−1、W/x/y 两两不同）。
// 累加顺序由 simdgroup_matrix 的 8x8 片块与 4 个 simdgroup 的 K 分片决定，
// 与既有 gemm_q4_k（每线程一行、串行 i）不同 → 不逐位，按档 B 容差对拍。
Status gemm_q4_k_simdgroup(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                           BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                           std::uint64_t* weightBytesRead = nullptr, std::string_view task = {});

}  // namespace rt

#endif  // RT_GEMM_Q4_K_SIMDGROUP_HPP
