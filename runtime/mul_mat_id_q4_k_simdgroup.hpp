// runtime/mul_mat_id_q4_k_simdgroup.hpp —— H04 tensor：mul_mat_id_q4_k 的
// simdgroup 内核镜像（E05 纯追加新文件）。
//
// 与 rt::mul_mat_id_q4_k（runtime/qwen4exp_kernels_moe.cpp）完全同调度：
// 校验、id 合法性、临时缓冲（一个专家切片 + 一行输入 + 一行输出）、按 (t, k)
// 循环里的 blit 切片 → 内核 → blit 写回；唯一区别是内层 Q4_K 矩阵向量乘换成
// rt::gemm_q4_k_simdgroup(tokens=1)。不消除 copy_w/copy_x/copy_y（那是
// H02/H05/H06 的范围），使端到端 A/B 只反映内核替换。
#ifndef RT_MUL_MAT_ID_Q4_K_SIMDGROUP_HPP
#define RT_MUL_MAT_ID_Q4_K_SIMDGROUP_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>

namespace rt {

// mul_mat_id_q4_k 的 simdgroup 镜像：校验、id 合法性、切片/拷贝调度、临时缓冲
// 与 mul_mat_id_q4_k 完全一致，只有内层 Q4_K 矩阵向量乘换成
// gemm_q4_k_simdgroup(tokens=1)。y 的 slot 布局 [t][k][out_dim] 与
// mul_mat_id_q4_k 相同。
Status mul_mat_id_q4_k_simdgroup(PipelineCache& cache, QueueSet& queues, BufferPool& pool,
                                 BufferId w, BufferId x, BufferId y, const std::uint32_t* ids,
                                 std::uint32_t in_dim, std::uint32_t out_dim,
                                 std::uint32_t n_expert, std::uint32_t n_used,
                                 std::uint32_t n_tokens, std::uint32_t x_used,
                                 std::string_view task = {});

}  // namespace rt

#endif  // RT_MUL_MAT_ID_Q4_K_SIMDGROUP_HPP
