// runtime/qwen4exp_kernels_moe.cpp —— G07 MoE 路由 CPU 辅助实现。
//
// 与 gguf/scalar/moe_route.py:moe_route 逐运算一致（f64 内部、float32 输出），
// 见头文件数值口径。

#include "qwen4exp_kernels_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rt {

namespace {

void routeRow(const float* logits, std::uint32_t n_expert, std::uint32_t top_k,
              std::uint32_t* expert_ids, float* weights, std::vector<double>& probs,
              std::vector<std::uint32_t>& order) {
    probs.resize(n_expert);
    order.resize(n_expert);

    // 1. max（顺序归约，同 Python max：仅在严格大于时替换）。
    double max_val = static_cast<double>(logits[0]);
    for (std::uint32_t i = 1; i < n_expert; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (v > max_val) {
            max_val = v;
        }
    }

    // 2. softmax（f64；probs = e * (1 / sum)，与参照相同顺序）。
    double sum_exp = 0.0;
    for (std::uint32_t i = 0; i < n_expert; ++i) {
        const double e = std::exp(static_cast<double>(logits[i]) - max_val);
        probs[i] = e;
        sum_exp += e;
    }
    const double inv_sum = 1.0 / sum_exp;
    for (std::uint32_t i = 0; i < n_expert; ++i) {
        probs[i] = probs[i] * inv_sum;
        order[i] = i;
    }

    // 3. top-k：按 (-prob, index) 排序，取前 top_k（并列索引小者优先）。
    auto cmp = [&probs](std::uint32_t a, std::uint32_t b) {
        if (probs[a] != probs[b]) {
            return probs[a] > probs[b];
        }
        return a < b;
    };
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), cmp);

    // 4. 重归一：顺序求选中权重和 → clamp 到 2^-14 → 乘逆和。
    double weights_sum = 0.0;
    for (std::uint32_t j = 0; j < top_k; ++j) {
        weights_sum += probs[order[j]];
    }
    if (weights_sum < kMoeWeightSumClampMin) {
        weights_sum = kMoeWeightSumClampMin;
    }
    const double inv_w = 1.0 / weights_sum;
    for (std::uint32_t j = 0; j < top_k; ++j) {
        expert_ids[j] = order[j];
        weights[j] = static_cast<float>(probs[order[j]] * inv_w);
    }
}

}  // namespace

void moe_route_cpu_row(const float* logits, std::uint32_t n_expert, std::uint32_t top_k,
                       std::uint32_t* expert_ids, float* weights) {
    std::vector<double> probs;
    std::vector<std::uint32_t> order;
    routeRow(logits, n_expert, top_k, expert_ids, weights, probs, order);
}

void moe_route_cpu(const float* logits, std::uint32_t tokens, std::uint32_t n_expert,
                   std::uint32_t top_k, std::uint32_t* expert_ids, float* weights) {
    std::vector<double> probs;
    std::vector<std::uint32_t> order;
    for (std::uint32_t t = 0; t < tokens; ++t) {
        routeRow(logits + static_cast<std::size_t>(t) * n_expert, n_expert, top_k,
                 expert_ids + static_cast<std::size_t>(t) * top_k,
                 weights + static_cast<std::size_t>(t) * top_k, probs, order);
    }
}

}  // namespace rt
