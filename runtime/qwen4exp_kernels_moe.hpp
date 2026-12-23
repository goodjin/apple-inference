// runtime/qwen4exp_kernels_moe.hpp —— G07 MoE 路由的 CPU 数值辅助（纯 C++20）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2（MoE 路由行）、§5.3 G07 行、
// §10.2-⑬（v1 决策：256 路 softmax 在 CPU 算，不写 GPU softmax 内核）。
//
// 决策（G07 报告「softmax 位置」）：本卡**不新增 GPU 内核**。
//   - 路由 logits 的矩阵乘复用 E05 gemv_f32（T=1）/ E06 gemm_f32（T>1）；
//   - softmax（256 路）+ top-8 选取 + 重归一全部在 CPU 完成（256 路小，
//     CPU 微秒级，GPU dispatch 开销更大；§10.2-⑬ v1 决策）。
// 因此本文件只放 CPU 辅助函数（无 MSL / Metal 依赖）；G08 的 mul_mat_id
// GPU 内核在后续卡追加到本文件。
//
// 数值口径（与冻结参照 gguf/scalar/moe_route.py 逐位一致，档 E 精确比较）：
// 内部用 double（f64）复刻 Python float 运算顺序，输出权重转 float32：
//   1. max = 首个元素起顺序取最大（与 Python max 一致）；
//   2. e[i] = exp(logits[i] - max)（f64）；sum_exp = 顺序 Σ e[i]；
//      inv = 1.0 / sum_exp；probs[i] = e[i] * inv（**乘逆和**，与参照一致）；
//   3. 选取：按 (-prob, index) 升序 —— 权重降序、并列索引小者优先（冻结规则
//      §10.1-⑦），取前 top_k 个；输出顺序 = 该排序顺序；
//   4. 重归一：weights_sum = 顺序 Σ 选中 prob；clamp 到 ≥ 2^-14
//      （6.103515625e-5 = F16 最小正规数，moe_route.py:67-69）；inv = 1.0 /
//      weights_sum；weights[i] = prob * inv（乘逆和）；转 float32 存储。
//
// 档 E「逐位相等」的前提声明（评审 N1 / 找茬观察1）：
//   - 逐位相等只承诺「给定 logits 之后的路由数学段」，前提是输入 logits 为精确值
//     （测试用整数权重/输入使点积为精确整数）。真实量化权重路径上 logits 由 GPU
//     f32 分块累加得到，与参照 f32 顺序累加舍入不同 → 不逐位，按档 A（rtol/atol）
//     比对，属 G09 端到端对拍。
//   - 本文件 weights_sum 按选中顺序累加；参照 moe_route.py 用 Python 内置 sum
//     （CPython 3.12+ 对浮点做 Neumaier 补偿求和）。本卡测试向量（等值/下溢/
//     并列/二进有理混合）上两者逐位一致（测试验证），一般输入下末位可能不同。
//   - 上述等价性论证依赖 softmax 概率全正且同量级；若权重分布出现负概率或
//     异量级，等价性论证需重做。
//
// 并列口径：llama.cpp ggml_argsort_top_k 用 std::sort(DESC)，对并列顺序未定义
// （实测选索引大者），与冻结规则「索引小者优先」（§10.1-⑦）不一致；本实现不走
// 该路径（显式 (-prob, index) comparator + partial_sort），若未来改走 llama.cpp
// 式 argsort，需先钉死并列口径。
#ifndef RT_QWEN4EXP_KERNELS_MOE_HPP
#define RT_QWEN4EXP_KERNELS_MOE_HPP

#include <cstdint>

namespace rt {

// 重归一权重和的下界（= 2^-14，F16 min normal；llama.cpp ggml_clamp
// (weights_sum, 6.103515625e-5, INFINITY)，与 moe_route.py:_CLAMP_MIN 一致）。
inline constexpr double kMoeWeightSumClampMin = 6.103515625e-05;

// 单 token 路由（host 指针）。logits 长度 n_expert（float32，与 gemm/gemv
// 输出同口径）；n_expert ≥ 1，1 ≤ top_k ≤ n_expert。输出写
// expert_ids[top_k]（权重降序、并列索引升序）与 weights[top_k]（已重归一）。
void moe_route_cpu_row(const float* logits, std::uint32_t n_expert, std::uint32_t top_k,
                       std::uint32_t* expert_ids, float* weights);

// 批量路由：tokens 行各自独立，行主序输入 logits[t*n_expert + e]，输出
// expert_ids[t*top_k + j]、weights[t*top_k + j]。tokens ≥ 1。
void moe_route_cpu(const float* logits, std::uint32_t tokens, std::uint32_t n_expert,
                   std::uint32_t top_k, std::uint32_t* expert_ids, float* weights);

}  // namespace rt

#endif  // RT_QWEN4EXP_KERNELS_MOE_HPP
