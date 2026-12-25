// runtime/h04_switch.hpp —— H04 tensor 卡的 env 开关（header-only）。
//
// 开关：环境变量 QWEN4EXP_H04_SIMDGROUP=1（默认关；关 = 现路径 = G10 路径）。
// 设计稿 H-engine.md v2 §4.1（开关表：QWEN4EXP_H04_SIMDGROUP 默认 0，关时行为
// 「现状 gemv_q4_k / gemm」，独立，无依赖/互斥）。
//
// 每次调用现读环境变量（不是首次调用缓存）：每次 gemm/mul_mat_id 调用只读一次，
// 相对单次 submit+wait（~144 µs 固定开销）可忽略；好处是同一进程内自测可以
// setenv/unsetenv 切换两条路径对拍，不必起子进程。
#ifndef RT_H04_SWITCH_HPP
#define RT_H04_SWITCH_HPP

#include "force_baseline.hpp"

#include <cstdlib>

namespace rt {

// 只认 "1"（与 QWEN4EXP_PROFILE 的判定同形：v[0]=='1' && v[1]=='\0'）。
inline bool h04SimdgroupEnabled() {
    if (forceBaselineEnabled()) return false;  // K04 强制基线：全部优化关闭
    const char* v = std::getenv("QWEN4EXP_H04_SIMDGROUP");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace rt

#endif  // RT_H04_SWITCH_HPP
