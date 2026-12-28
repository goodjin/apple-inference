// engine/qwen4exp_prefetch.hpp —— VF02 异步预取的引擎侧读取器与守卫（B2f）。
//
// 权威：architecture.md §9.3「异步预取」/§4「读取器：有界请求队列 + 固定个数
// 线程」/§7.6「旧读未停…隔离计费」。已 ACCEPTED 的 Python 候选 vf02
// （vf02/ve02_prefetch/prefetch.py，逐位对照用）实现同一套纯逻辑裁决；本头是
// 该纯逻辑层（runtime/queue.hpp 的 rt::PrefetchController + runtime/prefetch.cpp）
// 在 v1 引擎侧的**真实调用点守卫**，不作运行时依赖（B0 形态：Python 候选降参考）。
//
// 写界（硬约束）：本头/本文件是 B2f 新增的引擎侧读取器文件（engine/qwen4exp_prefetch.*
// 不与别卡冲突）。守卫只做「是否可受理」的前置判据——执行线程在分波边界、撤销旧
// 请求、收尾排空时调用本守卫，由守卫决定是否走异步预取路径；**不**在守卫里改任何
// 引擎状态（不改槽位、不碰批次、不动缓冲池、不提交 GPU）。真实读线程与槽位记账
// 的接入由后续卡（VE03 并发纪律 / 分波执行卡）在 queue.hpp 已有契约上扩展；本卡
// 先把守卫与纯逻辑层落到可被真实入口调用的形态。
//
// 默认关（QWEN4EXP_VF02_PREFETCH 未设 = 0）：守卫返回 false/不受理，调用方走
// v1 现路径，逐位不变。开启后：守卫只做受理判据（队满/读线程退出/容量非法等
// 确定性拒绝），不改任何引擎状态。
#ifndef ENGINE_QWEN4EXP_PREFETCH_HPP
#define ENGINE_QWEN4EXP_PREFETCH_HPP

#include "qwen4exp.hpp"  // HybridCode/HybridStatus（与 qwen4exp_scheduler 同口径）
#include "queue.hpp"  // PrefetchController 等纯逻辑类型（单一来源）

#include <cstdint>
#include <string>

namespace engine {

// 开关判定（与 qwen4exp_scheduler_enabled 同形：只认 "1"/"0"/"on"/"off"；默认关）。
// K04 强制基线（QWEN4EXP_FORCE_BASELINE=1）时关闭。每次调用现读环境变量（不是
// 首次调用缓存）：与 qwen4exp_scheduler_enabled 同形，好处是同一进程内自测可
// setenv/unsetenv 切换两条路径对拍，不必起子进程。out 为 true = 开关开。
HybridStatus vf02PrefetchEnabledFromEnv(bool* out, std::string_view task = "vf02.prefetch");

// 守卫：执行线程在分波边界调用，判断本波能否受理异步预取。可受理 → 返回 true
// 并给出建议队列容量（波容量相关，调用方据此建 rt::PrefetchController）；不可
// 受理（开关关/容量非法/读线程已退出）→ 返回 false，detail 给出原因。本入口只读
// 环境变量与控制器状态，不碰设备/缓冲池/批次，不改任何引擎状态。
bool vf02GuardAcceptWave(std::uint32_t wave_capacity, std::string* detail);

// 守卫：执行线程在撤销旧请求时调用，判断该请求能否被撤销（只作用未领取）。可撤销
// → 返回 true；已领取（在途）/读线程已退出 → 返回 false，detail 给出原因（等旧
// 读真实返回）。本入口只读环境变量与控制器状态，不改任何引擎状态。逐请求的
// 「已领取/未领取」判据在 rt::PrefetchController::cancel 内（纯逻辑层）。
bool vf02GuardCancelRequest(std::uint64_t request_id, std::string* detail);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_PREFETCH_HPP
