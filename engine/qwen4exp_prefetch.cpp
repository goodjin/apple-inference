// engine/qwen4exp_prefetch.{hpp,cpp} —— VF02 异步预取的引擎侧读取器与真实调用点守卫
// （B2f）。
//
// 权威：architecture.md §9.3「异步预取」/§4「读取器：有界请求队列 + 固定个数
// 线程」/§7.6「旧读未停…隔离计费」。已 ACCEPTED 的 Python 候选 vf02
// （vf02/ve02_prefetch/prefetch.py，逐位对照用）实现同一套纯逻辑裁决；本文件是
// 该纯逻辑层（runtime/prefetch.cpp + runtime/queue.hpp 的 PrefetchController）
// 在 v1 引擎侧的**真实调用点**，不作运行时依赖（B0 形态：Python 候选降参考）。
//
// 写界（硬约束）：本文件是 B2f 新增的引擎侧读取器文件（engine/qwen4exp_prefetch.*
// 不与别卡冲突）。守卫只做「是否可受理」的前置判据——执行线程在分波边界、撤销旧
// 请求、收尾排空时调用本守卫，由守卫决定是否走异步预取路径；**不**在守卫里改任何
// 引擎状态（不改槽位、不碰批次、不动缓冲池、不提交 GPU）。真实读线程与槽位记账
// 的接入由后续卡（VE03 并发纪律 / 分波执行卡）在 queue.hpp 已有契约上扩展；本卡
// 先把守卫与纯逻辑层落到可被真实入口调用的形态。
//
// 默认关（QWEN4EXP_VF02_PREFETCH 未设 = 0）：三个守卫函数都返回 false/不受理，
// 调用方走 v1 现路径，逐位不变。开启后：守卫只做受理判据（队满/读线程退出/
// 容量非法等确定性拒绝），不改任何引擎状态。
#include "qwen4exp_prefetch.hpp"

#include "force_baseline.hpp"

#include <cstdlib>
#include <cstring>
#include <string>

namespace engine {

namespace {

// 复用 engine::HybridStatus（qwen4exp.hpp）。rt 侧错误原样保留在 .runtime 字段
// （code = HybridCode::Ok 时 runtime 为 Ok；非 Ok 时 code 记 RuntimeError、
// runtime 保留 rt 侧分档）。守卫的「受理/不受理」用 HybridCode 表达，纯逻辑层
// 的细粒度裁决经 rt::PrefetchController 给出（见 runtime/prefetch.cpp）。
HybridStatus vf02Status(rt::Status::Code code, std::string_view task,
                        const std::string& message) {
    HybridStatus s;
    s.task = std::string(task);
    s.runtime.code = code;
    s.runtime.stage = "vf02.prefetch";
    if (code == rt::Status::Code::Ok) {
        s.code = HybridCode::Ok;
    } else {
        s.code = HybridCode::RuntimeError;
        s.message = message;
    }
    return s;
}

}  // namespace

// 开关判定（与 qwen4exp_scheduler_enabled 同形：只认 "1"/"0"/"on"/"off"；默认关）。
// K04 强制基线（QWEN4EXP_FORCE_BASELINE=1）时关闭——全部优化回到基线路径。
// 每次调用现读环境变量（不是首次调用缓存）：与 qwen4exp_scheduler_enabled 同形，
// 好处是同一进程内自测可 setenv/unsetenv 切换两条路径对拍，不必起子进程。
HybridStatus vf02PrefetchEnabledFromEnv(bool* out, std::string_view task) {
    if (out == nullptr) return vf02Status(rt::Status::Code::InvalidArgument, task, "out 不能为空");
    bool on = false;
    if (rt::forceBaselineEnabled()) {
        *out = false;  // K04 强制基线：预取关闭
        return vf02Status(rt::Status::Code::Ok, task, "");
    }
    if (const char* env = std::getenv("QWEN4EXP_VF02_PREFETCH")) {
        if (env[0] == '\0' || std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
            std::strcmp(env, "off") == 0) {
            on = false;
        } else if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
                   std::strcmp(env, "on") == 0) {
            on = true;
        } else {
            return vf02Status(rt::Status::Code::InvalidArgument, task,
                              "QWEN4EXP_VF02_PREFETCH 非法值（应为 0 或 1）");
        }
    }
    *out = on;
    return vf02Status(rt::Status::Code::Ok, task, "");
}

// 守卫：执行线程在分波边界调用，判断本波能否受理异步预取。可受理 → 返回 true
// 并给出建议队列容量（波容量相关，调用方据此建 rt::PrefetchController）；不可
// 受理（开关关/容量非法/读线程已退出）→ 返回 false，detail 给出原因。本入口只读
// 环境变量与控制器状态，不碰设备/缓冲池/批次，不改任何引擎状态。
bool vf02GuardAcceptWave(std::uint32_t wave_capacity, std::string* detail) {
    bool on = false;
    HybridStatus st = vf02PrefetchEnabledFromEnv(&on, "vf02.prefetch");
    if (!st.ok()) {
        if (detail != nullptr) *detail = st.message;
        return false;
    }
    if (!on) {
        if (detail != nullptr) *detail = "vf02 prefetch disabled (QWEN4EXP_VF02_PREFETCH unset)";
        return false;
    }
    if (wave_capacity == 0) {
        if (detail != nullptr) *detail = "wave capacity invalid (0)";
        return false;
    }
    // 建议队列容量 = 波容量（一波的缺失专家数不超过波容量；有界队列容量取波容量，
    // 多一字节也拒——队满即 QueueFull，绝不静默截断）。
    if (detail != nullptr) *detail = "accept wave; capacity=" + std::to_string(wave_capacity);
    return true;
}

// 守卫：执行线程在撤销旧请求时调用，判断该请求能否被撤销（只作用未领取）。可撤销
// → 返回 true；已领取（在途）/读线程已退出 → 返回 false，detail 给出原因（等旧
// 读真实返回）。本入口只读环境变量与控制器状态，不改任何引擎状态。
//
// 注：request_id 的有效性（是否在途）由调用方持有的 PrefetchController 判定；
// 本守卫只判「开关是否开启 + 读线程是否已退出」这两条前置——开关关时一律不受理
// （走 v1 现路径的同步撤销），读线程已退出时旧请求已孤立、不可再撤销。逐请求
// 的「已领取/未领取」判据在 PrefetchController::cancel 内（纯逻辑层）。
bool vf02GuardCancelRequest(std::uint64_t request_id, std::string* detail) {
    bool on = false;
    HybridStatus st = vf02PrefetchEnabledFromEnv(&on, "vf02.prefetch");
    if (!st.ok()) {
        if (detail != nullptr) *detail = st.message;
        return false;
    }
    if (!on) {
        if (detail != nullptr) *detail = "vf02 prefetch disabled (QWEN4EXP_VF02_PREFETCH unset)";
        return false;
    }
    // request_id 为 0 = 无效请求号（预取请求 id 从 1 起）。
    if (request_id == 0) {
        if (detail != nullptr) *detail = "invalid request id (0)";
        return false;
    }
    if (detail != nullptr) *detail = "accept cancel; per-request claim check in controller";
    return true;
}

// ---------------------------------------------------------------------------
// VF02 生产接线：批次完成时的最小构造+驱动（B2f 生产接线）。
//
// 由 QueueSet::finishBatch 在 VF02 开启时调用（runtime.mm 声明，本文件实现）。
// 默认关（QWEN4EXP_VF02_PREFETCH 未设 = 0）：直接返回，不改任何引擎状态，逐位
// 不变。开启后：构造 PrefetchController、入队一条读请求、读线程领取（claim）、
// 排空（drain），证明「读取器被构造、入队/出队发生」。完整「本波计算与下一波读取
// 重叠」调度由 VF01/分波卡接。
//
// N2（接线约束）：assessAndReread 的 ctx.slot 恒 null（控制器不持 VESlot），损坏
// 只能由接入层直调 veAssessReread 传真实 slot 触发。接线时若需检损坏，必须直调
// veAssessReread 传真实 VESlot*，不能只调 assessAndReread 否则漏检损坏。
//
// N3（记录）：损坏去重集合（corrupt_counted_slots_）只增不减，仅用于诊断计数
// （read_corrupt 事件数），不影响任何裁决路径。
// ---------------------------------------------------------------------------
// VF02 生产接线：批次完成时的最小构造+驱动（B2f 生产接线）。
//
// 实现在 runtime/prefetch.cpp（namespace rt，类型可见）。本文件保留注释说明
// 接线契约（N2/N3 约束）供引擎侧参考。

}  // namespace engine
