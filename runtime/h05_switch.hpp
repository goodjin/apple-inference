// runtime/h05_switch.hpp —— H05 submit 卡的 env 开关（header-only）。
//
// 开关：环境变量 QWEN4EXP_H05_BATCH=1（默认关；关 = 现 main 路径零变化）。
// 设计稿 H-engine.md v2 §2① H05 行、§4.1 开关表、§6.1 写锁。
//
// 开时两处生效：
//   1. mul_mat_id_q4_k 的 MoE 合批入口（runtime/qwen4exp_kernels_moe.cpp）：
//      每 (token×专家) 的 copy_x → gemv_q4_k_offset → copy_y 编进同一个
//      submitBatch 批次、整批一次 wait；H05 开隐含 H02 偏移直取切片布局生效
//      （QWEN4EXP_H02_PACK 在 H05 开时不再改变行为）。
//   2. pool rope 批处理（runtime/qwen4exp_kernels_hc.cpp 的 rope_batch +
//      engine/qwen4exp.cpp 的 attn.rope.{q,k,idxq} / attn.qsa.pooled_rope）：
//      多 token / 多块一次 dispatch。H03 ④ rope 位置缓存（QWEN4EXP_H03_FUSE_ROPE_CACHE）
//      与 pooled rope 合批互斥：两者同开时缓存路径优先（不做 pooled rope 合批）。
//
// 每次调用现读环境变量（照 h02PackEnabled / h04SimdgroupEnabled 的口径）：
// 每次 mul_mat_id / 每层 rope 只读一次，相对单次 submit+wait 可忽略；好处是
// 同一进程内自测可以 setenv/unsetenv 切换两条路径对拍，不必起子进程。
#ifndef RT_H05_SWITCH_HPP
#define RT_H05_SWITCH_HPP

#include "force_baseline.hpp"

#include <cstdlib>

namespace rt {

// 只认 "1"（与 QWEN4EXP_PROFILE / QWEN4EXP_H04_SIMDGROUP 的判定同形）。
inline bool h05BatchEnabled() {
    if (forceBaselineEnabled()) return false;  // K04 强制基线：全部优化关闭
    const char* v = std::getenv("QWEN4EXP_H05_BATCH");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace rt

#endif  // RT_H05_SWITCH_HPP
