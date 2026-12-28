// runtime/vd02_switch.hpp —— VD02 整组偏移 + 读错分类的 env 开关（header-only）。
//
// 开关：环境变量 QWEN4EXP_VD02_GROUPED=1（默认关；关 = H06 grouped 路径逐句保持 v1
// 原样 = 零变化）。设计：VD02 云端卡「整组偏移 + 读错分类」的**纯逻辑层**——对一次
// moe_experts 调用的路由专家号，按 H06 分组语义校验聚组计划与 rt::MoeGroupPlan
// 逐项一致、算每组的源切片读取位置（组内偏移 / 跨组偏移）并做预算上限判定
// （groupoffset）；再把聚组读取的读失败按 architecture.md §11「存储读失败 / 校验
// 不符 / 文件被改·截断·越界」分类成可观察的错误表与发布前裁决（errpath）。本开关
// 只门控该纯逻辑层（VD02.01/02.03）；不触发任何 GPU 提交、不替换 v1 聚组内核算术。
//
// 与 H06 的关系：独立开关，无依赖、无互斥（同 h06_switch.hpp / vd01_switch.hpp 的
// 设计）。默认关时 mul_mat_id_q4_k_grouped 逐句保持 v1 原样（零变化），VD01 同步
// 按需读是另一互斥模式，三者不叠加。
//
// 每次调用现读环境变量（不是首次调用缓存）：与 h06_switch.hpp / vd01_switch.hpp
// 同形，好处是同一进程内自测可 setenv/unsetenv 切换两条路径对拍，不必起子进程。
#ifndef RT_VD02_SWITCH_HPP
#define RT_VD02_SWITCH_HPP

#include "force_baseline.hpp"

#include <cstdlib>

namespace rt {

// 只认 "1"（与 QWEN4EXP_H06_GROUP / QWEN4EXP_VD01_SYNCREAD 的判定同形：
// v[0]=='1' && v[1]=='\0'）。K04 强制基线（QWEN4EXP_FORCE_BASELINE=1）时关闭。
inline bool vd02GroupedEnabled() {
    if (forceBaselineEnabled()) return false;
    const char* v = std::getenv("QWEN4EXP_VD02_GROUPED");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace rt

#endif  // RT_VD02_SWITCH_HPP
