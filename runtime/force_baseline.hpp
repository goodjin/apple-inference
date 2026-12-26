// runtime/force_baseline.hpp —— K04 强制基线全局开关（header-only）。
//
// 开关：环境变量 QWEN4EXP_FORCE_BASELINE=1（默认未设 = 零变化；只认 "1"）。
// 语义（K04 任务卡 / K06 fallback 锚点）：全部优化关闭——H02/H03/H04/H05/H06 各卡开关、
// H03 开关缓存、H07 tune 组合、CLI 投机（QWEN4EXP_SPEC）、J01 分页、J02 前缀、
// J04 调度器/分块预填、J03 驱逐/压力、serve 前缀接线一律按「关」处理，回到已验证的
// 基线路径（G10 / main 现状）。优先级最高：显式优化 env 也不能把它重新打开。
// 每个开关读取点在读自己的 env 之前先问 forceBaselineEnabled()（与 QWEN4EXP_PROFILE
// 同形：v[0]=='1' && v[1]=='\0'）。
#ifndef RT_FORCE_BASELINE_HPP
#define RT_FORCE_BASELINE_HPP

#include <cstdlib>

namespace rt {
inline bool forceBaselineEnabled() {
    const char* v = std::getenv("QWEN4EXP_FORCE_BASELINE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
}  // namespace rt

#endif  // RT_FORCE_BASELINE_HPP
