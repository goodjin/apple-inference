// runtime/vd01_switch.hpp —— VD01 同步按需读的 env 开关（header-only）。
//
// 开关：环境变量 QWEN4EXP_VD01_SYNCREAD=1（默认关；关 = v1 现路径 = G10 路径）。
// 设计：VD01 云端卡「同步按需读（基线）」的纯逻辑层——按全局专家号选槽、以已审
// 段地址单段局部寻址，按工作集只读定位各段、校验后按原序合并。本开关只门控该
// 纯逻辑层（VD01.01）；接入执行（VD01.02/VD01.03 与原生侧）为独立卡，本开关不
// 触发任何 GPU 提交。
//
// 与 H04/H05/H06 的关系：独立开关，无依赖、无互斥（同 h04_switch.hpp 的设计）。
// 默认关时 moe_experts 读段逐句保持 v1 原样（零变化），VD02 聚组读段是另一互斥
// 模式，二者不叠加。
//
// 每次调用现读环境变量（不是首次调用缓存）：与 h04_switch.hpp 同形，好处是同一
// 进程内自测可 setenv/unsetenv 切换两条路径对拍，不必起子进程。
#ifndef RT_VD01_SWITCH_HPP
#define RT_VD01_SWITCH_HPP

#include "force_baseline.hpp"

#include <cstdlib>

namespace rt {

// 只认 "1"（与 QWEN4EXP_H04_SIMDGROUP 的判定同形：v[0]=='1' && v[1]=='\0'）。
// K04 强制基线（QWEN4EXP_FORCE_BASELINE=1）时全部优化关闭 → 同步按需读也关。
inline bool vd01SyncReadEnabled() {
    if (forceBaselineEnabled()) return false;
    const char* v = std::getenv("QWEN4EXP_VD01_SYNCREAD");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace rt

#endif  // RT_VD01_SWITCH_HPP
