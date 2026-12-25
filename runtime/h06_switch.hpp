// runtime/h06_switch.hpp —— H06 grouped 卡的 env 开关（header-only）。
//
// 开关：环境变量 QWEN4EXP_H06_GROUP=1（默认关；关 = H05/G10 路径零变化）。
// 设计稿 H-engine.md v2 §2① H06 行、§4.1 开关表、§5.1 分尺寸决策表（N2）、§6.1 写锁。
//
// 生效条件（卡层守卫，设计开关矩阵）：
//   1. QWEN4EXP_H06_GROUP=1；
//   2. 布局依赖满足：QWEN4EXP_H02_PACK=1 或 QWEN4EXP_H05_BATCH=1
//      （H05 开隐含 H02 偏移直取切片布局生效）——H02/H05 都关时 H06 无效；
//   3. 位置数 tokens ≥ QWEN4EXP_H06_MIN_TOKENS（默认 kH06DefaultMinTokens=8；
//      设计 N2：T=5 默认不开 H06；阈值按 H06 A/B 定：T=5 强制聚组 wall 配对中位
//      −16% 但 2/3 对为负（噪声内）、T=14 强制聚组 −39% 3/3 对为负 → 取 8，
//      即 T<8 默认关、T≥8 默认开；dec128 强制聚组 +9.8% wall（1/3 负）证实
//      decode 默认必须关）。
//
// **tokens 语义（找茬 N2 钉死）**：这里的 tokens 是**单次 moe_experts 调用（即
// 一次 append / 一个 prefill chunk）的 tokens 参数**，不是会话绝对位置。分块
// 预填（J04）把一个长 prompt 拆成多次 append 时，每次调用的 T 就是该块大小——
// 若块大小 < 8，聚组在分块预填里不会触发（静默走 H05 路径，无报错）。因此
// J04 的分块预填块大小建议 ≥ 8（块 = append 调用）；单次大 T 的 prefill 不受
// 影响（H01/H06 A/B 的 pre64/pre256 即单次 append）。
//
// 每次调用现读环境变量（照 h05BatchEnabled / h04SimdgroupEnabled 的口径）：
// 每层 moe_experts 只读一次，相对单次 submitBatch+wait 可忽略；好处是同一进程
// 内自测可以 setenv/unsetenv 切换两态对拍，不必起子进程。
#ifndef RT_H06_SWITCH_HPP
#define RT_H06_SWITCH_HPP

#include "h05_switch.hpp"

#include <cstdint>
#include <cstdlib>

namespace rt {

// T < 该阈值默认不开 H06（env QWEN4EXP_H06_MIN_TOKENS 可覆盖；按 A/B 定，见 H06 报告）。
inline constexpr std::uint32_t kH06DefaultMinTokens = 8;

// 只认 "1"（与 QWEN4EXP_H05_BATCH 的判定同形）。
inline bool h06GroupRequested() {
    if (forceBaselineEnabled()) return false;  // K04 强制基线：全部优化关闭
    const char* v = std::getenv("QWEN4EXP_H06_GROUP");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// H02 pack 布局开关的只读副本（与 qwen4exp_kernels_moe.cpp 的 h02PackEnabled 同形；
// 这里放在 header 里供 engine 侧做 H06 的卡层守卫，不改变 H02 的既有语义）。
inline bool h02PackRequested() {
    const char* v = std::getenv("QWEN4EXP_H02_PACK");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// H06 请求开且布局依赖满足（不含 tokens 阈值）。
inline bool h06GroupEnabled() {
    return h06GroupRequested() && (h02PackRequested() || h05BatchEnabled());
}

// 位置数阈值：QWEN4EXP_H06_MIN_TOKENS 十进制非负整数（≤ 2^32−1）；未设/非法 →
// 默认 kH06DefaultMinTokens=8。0 表示不设阈值（任意 tokens 都启用聚组，测试用）。
inline std::uint32_t h06MinTokens() {
    const char* v = std::getenv("QWEN4EXP_H06_MIN_TOKENS");
    if (v == nullptr || v[0] == '\0') {
        return kH06DefaultMinTokens;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0' || v[0] == '-' || parsed > 0xFFFFFFFFull) {
        return kH06DefaultMinTokens;
    }
    return static_cast<std::uint32_t>(parsed);
}

// 本层 moe_experts 是否走聚组路径：H06 生效且 tokens ≥ 阈值。
inline bool h06GroupActive(std::uint32_t tokens) {
    return h06GroupEnabled() && tokens >= h06MinTokens();
}

}  // namespace rt

#endif  // RT_H06_SWITCH_HPP
