// engine/qwen4exp_guard.cpp —— VG01：统一预算守卫（总预留 / 压力动作 / 失效采样）。
//
// 实现 ws-va02/vg01/guard.py + trace.py（已 ACCEPTED 的 Python 候选，逐位对照，
// 不作运行时依赖）。本文件只做守卫编排 + 不变式断言 + 分项/压力记录，绝不另造
// 限额 / 分项 / 在途 / 终态机制。数值正确性底线：任何路径无法证明与原路径一致
// 即停该接入、上报。
#include "qwen4exp_guard.hpp"
#include "qwen4exp_profile.hpp"

#include "qwen4exp.hpp"  // HybridStatus（守卫 env 开关返回裁决；仅 .cpp 引用，头仍前向声明）

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace engine {

// ---------------------------------------------------------------------------
// 限额 L 单一来源（VB02 口径：L = min(M_avail − H, B_cap)；缺采样/缺 H/缺 B_cap
// 即拒，绝不默认 0）。与 ws-va02/vb02/budget.py compute_limit 逐位一致。
// ---------------------------------------------------------------------------

GuardLimit guardComputeLimit(long long m_avail, long long h_bytes, long long b_cap_bytes,
                             bool memory_available) {
    GuardLimit out;
    if (!memory_available) {
        out.code = GuardBudgetCode::SnapshotMemoryUnavailable;
        return out;
    }
    // m_avail 有限性校验（系统快照可用内存 = free + inactive）。
    if (m_avail < 0) {
        out.code = GuardBudgetCode::MAvailNegative;
        return out;
    }
    // H 与 B_cap 有限性校验（与 compute_limit 一致；非法即拒，绝不带入 min）。
    if (h_bytes < 0) {
        out.code = GuardBudgetCode::HeadroomNegative;
        return out;
    }
    if (b_cap_bytes < 0) {
        out.code = GuardBudgetCode::BcapNegative;
        return out;
    }
    // H 超过 M_avail：容量不足以留出余量。
    if (h_bytes > m_avail) {
        out.code = GuardBudgetCode::HeadroomExceedsAvailable;
        return out;
    }
    // 上一步已保证 m_avail − h >= 0；此处兜底任何边界残余。
    long long residual_ll = m_avail - h_bytes;
    if (residual_ll < 0) {
        out.code = GuardBudgetCode::LimitLessThanHeadroom;
        return out;
    }
    unsigned long long residual = static_cast<unsigned long long>(residual_ll);
    unsigned long long b_cap = static_cast<unsigned long long>(b_cap_bytes);
    unsigned long long limit = std::min(residual, b_cap);
    if (limit > static_cast<unsigned long long>(m_avail)) {  // 兜底（不应发生）
        out.code = GuardBudgetCode::LimitNegative;
        return out;
    }
    out.limit = limit;
    out.code = GuardBudgetCode::Ok;
    return out;
}

// ---------------------------------------------------------------------------
// 字符串码（稳定值，供日志/报告按码引用）
// ---------------------------------------------------------------------------

const char* toString(GuardBudgetCode c) {
    switch (c) {
        case GuardBudgetCode::Ok: return "budget_ok";
        case GuardBudgetCode::SnapshotMemoryUnavailable: return "budget_snapshot_memory_unavailable";
        case GuardBudgetCode::MAvailMissing: return "budget_m_avail_missing";
        case GuardBudgetCode::MAvailNotFinite: return "budget_m_avail_not_finite";
        case GuardBudgetCode::MAvailNegative: return "budget_m_avail_negative";
        case GuardBudgetCode::HeadroomMissing: return "budget_headroom_missing";
        case GuardBudgetCode::HeadroomNotFinite: return "budget_headroom_not_finite";
        case GuardBudgetCode::HeadroomNegative: return "budget_headroom_negative";
        case GuardBudgetCode::HeadroomExceedsAvailable: return "budget_headroom_exceeds_available";
        case GuardBudgetCode::BcapMissing: return "budget_bcap_missing";
        case GuardBudgetCode::BcapNotFinite: return "budget_bcap_not_finite";
        case GuardBudgetCode::BcapNegative: return "budget_bcap_negative";
        case GuardBudgetCode::LimitLessThanHeadroom: return "budget_limit_below_headroom";
        case GuardBudgetCode::LimitNegative: return "budget_limit_negative";
    }
    return "budget_unknown";
}

const char* toString(GuardCode c) {
    switch (c) {
        case GuardCode::Ok: return "guard_ok";
        case GuardCode::LimitUnavailable: return "guard_limit_unavailable";
        case GuardCode::BreakdownIncomplete: return "guard_breakdown_incomplete";
        case GuardCode::OverBudget: return "guard_over_budget";
        case GuardCode::OverBudgetTerminated: return "guard_over_budget_terminated";
        case GuardCode::PressureEvicted: return "guard_pressure_evicted";
        case GuardCode::PressureShrunk: return "guard_pressure_shrunk";
        case GuardCode::PressurePaused: return "guard_pressure_paused";
        case GuardCode::PressureTerminated: return "guard_pressure_terminated";
        case GuardCode::SampleDrift: return "guard_sample_drift";
        case GuardCode::SampleInflightDrift: return "guard_sample_inflight_drift";
        case GuardCode::UnconfirmedOutput: return "guard_unconfirmed_output";
    }
    return "guard_unknown";
}

const char* toString(GuardStage s) {
    switch (s) {
        case GuardStage::Admit: return "admit";
        case GuardStage::Pressure: return "pressure";
        case GuardStage::Sample: return "sample";
    }
    return "unknown";
}

const char* toString(GuardPressureKind k) {
    switch (k) {
        case GuardPressureKind::EvictNoref: return "evict_noref";
        case GuardPressureKind::ShrinkBatch: return "shrink_batch";
        case GuardPressureKind::PauseAdmit: return "pause_admit";
        case GuardPressureKind::Terminate: return "terminate";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// 分项快照
// ---------------------------------------------------------------------------

bool GuardDecision::ok() const {
    return code == GuardCode::Ok || code == GuardCode::PressureEvicted ||
           code == GuardCode::PressureShrunk || code == GuardCode::PressurePaused;
}

bool GuardDecision::terminated() const {
    return code == GuardCode::OverBudgetTerminated ||
           code == GuardCode::PressureTerminated;
}

void GuardBreakdown::shortfallTo(long long limit_bytes, std::uint64_t out[kGuardCategoryCount]) const {
    const std::uint64_t vals[kGuardCategoryCount] = {w_fix, s_state, t_peak, r_inflight, p_slot};
    long long lim = limit_bytes < 0 ? 0 : limit_bytes;
    for (int i = 0; i < kGuardCategoryCount; ++i) {
        // max(需求 − L, 0)；需求/L 均非负，差值用有符号算避免回绕。
        long long need = static_cast<long long>(vals[i]);
        long long sf = need - lim;
        out[i] = sf > 0 ? static_cast<std::uint64_t>(sf) : 0;
    }
}

std::vector<std::uint64_t> GuardBreakdown::shortfallToLimit(long long limit_bytes) const {
    std::uint64_t buf[kGuardCategoryCount];
    shortfallTo(limit_bytes, buf);
    return std::vector<std::uint64_t>(buf, buf + kGuardCategoryCount);
}

// ---------------------------------------------------------------------------
// 压力动作序列
// ---------------------------------------------------------------------------

std::vector<GuardPressureKind> GuardPressureTrace::kinds() const {
    std::vector<GuardPressureKind> ks;
    ks.reserve(actions_.size());
    for (const auto& a : actions_) ks.push_back(a.kind);
    return ks;
}

std::uint64_t GuardPressureTrace::freedTotal() const {
    std::uint64_t s = 0;
    for (const auto& a : actions_) s += a.freed_bytes;
    return s;
}

std::uint64_t GuardPressureTrace::shrunkTotal() const {
    std::uint64_t s = 0;
    for (const auto& a : actions_) s += a.shrunk_bytes;
    return s;
}

bool GuardPressureTrace::escalatedToTerminate() const {
    for (const auto& a : actions_) {
        if (a.kind == GuardPressureKind::Terminate) return true;
    }
    return false;
}

bool GuardPressureTrace::finalSufficient() const {
    if (actions_.empty()) return false;
    return actions_.back().sufficient_after;
}

bool GuardPressureTrace::isMonotonicOrder() const {
    // 次序严格按 kGuardPressureOrder 递增（不跳步、不回头）。
    int last = -1;
    for (const auto& a : actions_) {
        int idx = -1;
        for (int i = 0; i < 4; ++i) {
            if (kGuardPressureOrder[i] == a.kind) { idx = i; break; }
        }
        if (idx < 0 || idx < last) return false;
        last = idx;
    }
    return true;
}

const GuardPressureKind kGuardPressureOrder[4] = {
    GuardPressureKind::EvictNoref,
    GuardPressureKind::ShrinkBatch,
    GuardPressureKind::PauseAdmit,
    GuardPressureKind::Terminate,
};

// ---------------------------------------------------------------------------
// 分项追踪器
// ---------------------------------------------------------------------------

int GuardBreakdownTracker::snapshot(const GuardBreakdown& b) {
    snapshots_.push_back(b);
    return static_cast<int>(snapshots_.size());
}

GuardBreakdown GuardBreakdownTracker::latest() const {
    if (snapshots_.empty()) return GuardBreakdown{};
    return snapshots_.back();
}

std::vector<std::uint64_t> GuardBreakdownTracker::categorySeries(GuardCategory c) const {
    std::vector<std::uint64_t> out;
    out.reserve(snapshots_.size());
    for (const auto& b : snapshots_) {
        switch (c) {
            case GuardCategory::WFix: out.push_back(b.w_fix); break;
            case GuardCategory::SState: out.push_back(b.s_state); break;
            case GuardCategory::TPeak: out.push_back(b.t_peak); break;
            case GuardCategory::RInflight: out.push_back(b.r_inflight); break;
            case GuardCategory::PSlot: out.push_back(b.p_slot); break;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 统一预算守卫
// ---------------------------------------------------------------------------

MemoryGuard::MemoryGuard(long long m_avail, long long h_bytes, long long b_cap_bytes,
                         bool memory_available) {
    limit_ = guardComputeLimit(m_avail, h_bytes, b_cap_bytes, memory_available);
}

bool MemoryGuard::breakdown(std::uint64_t w_fix, std::uint64_t s_state, std::uint64_t t_peak,
                            std::uint64_t r_inflight, std::uint64_t p_slot,
                            GuardBreakdown* out) const {
    // 只读引用调用方给的字节（分项已是 uint64_t = 有限非负整数）；本方法只装配。
    if (out == nullptr) return false;
    out->w_fix = w_fix;
    out->s_state = s_state;
    out->t_peak = t_peak;
    out->r_inflight = r_inflight;
    out->p_slot = p_slot;
    return true;
}

bool MemoryGuard::breakdownFromPlan(std::uint64_t w_fix, std::uint64_t s_state,
                                    std::uint64_t t_peak, std::uint64_t r_inflight,
                                    std::uint64_t per_expert, std::uint64_t n_value,
                                    std::uint64_t slot_pool_bytes, GuardBreakdown* out) const {
    // p_slot = n_value × per_expert（防漂移）；不一致即拒。
    if (per_expert == 0) return false;
    unsigned long long expected = static_cast<unsigned long long>(n_value) * per_expert;
    if (static_cast<unsigned long long>(slot_pool_bytes) != expected) return false;
    return breakdown(w_fix, s_state, t_peak, r_inflight, slot_pool_bytes, out);
}

GuardDecision MemoryGuard::admit(const GuardBreakdown& breakdown) {
    GuardDecision d = admitImpl(breakdown);
    rt::qprof::noteGuard("admit", toString(d.code), d.total, d.limit_bytes, d.ok());
    return d;
}

GuardDecision MemoryGuard::admitImpl(const GuardBreakdown& breakdown) {
    // 1. 限额 L 算不出：拒绝（缺采样/缺 H/缺 B_cap，绝不当 0 放行）。
    if (!limit_.available()) {
        GuardDecision d;
        d.code = GuardCode::LimitUnavailable;
        d.stage = toString(GuardStage::Admit);
        d.total = breakdown.total();
        d.has_limit = false;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        d.detail = std::string("limit L unavailable: ") + toString(limit_.code);
        return d;
    }
    // 2. 终止标志：升级到 Terminate 后新准入一律拒绝（超支不继续）。
    if (terminated_) {
        GuardDecision d;
        d.code = GuardCode::OverBudgetTerminated;
        d.stage = toString(GuardStage::Admit);
        d.total = breakdown.total();
        d.has_limit = true;
        d.limit_bytes = limit_.limit;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        d.detail = "session terminated by guard (超支不继续); new admit rejected";
        return d;
    }
    // 3. 暂停接收标志：PauseAdmit 后新准入一律拒绝（已在途不动、不强收）。
    if (admit_paused_) {
        GuardDecision d;
        d.code = GuardCode::PressurePaused;
        d.stage = toString(GuardStage::Admit);
        d.total = breakdown.total();
        d.has_limit = true;
        d.limit_bytes = limit_.limit;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        d.detail = "admissions paused by pressure action; new admit rejected (in-flight untouched)";
        return d;
    }
    // 4. 总预留 > L：拒绝（多一字节即拒，严格 ≤）。
    std::uint64_t total = breakdown.total();
    if (total > limit_.limit) {
        GuardDecision d;
        d.code = GuardCode::OverBudget;
        d.stage = toString(GuardStage::Admit);
        d.total = total;
        d.has_limit = true;
        d.limit_bytes = limit_.limit;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        // 缺额分项沿用现有分项字段：total reservation / limit L / 缺额（总量差 +
        // 五分项各自对 L 的缺额，shortfallToLimit 口径，不另造分项算法）。
        std::uint64_t sf[kGuardCategoryCount];
        breakdown.shortfallTo(static_cast<long long>(limit_.limit), sf);
        d.detail = "total reservation " + std::to_string(total) +
                   " exceeds limit L(" + std::to_string(limit_.limit) +
                   "); strict <= violated; pressure action required; shortfall " +
                   std::to_string(total - limit_.limit) + " (W_FIX=" + std::to_string(sf[0]) +
                   " S_STATE=" + std::to_string(sf[1]) + " T_PEAK=" + std::to_string(sf[2]) +
                   " R_INFLIGHT=" + std::to_string(sf[3]) + " P_SLOT=" + std::to_string(sf[4]) +
                   ")";
        return d;
    }
    // 5. 全通过：登记快照、放行（无未确认输出——本方法只返裁决）。
    tracker_.snapshot(breakdown);
    GuardDecision d;
    d.code = GuardCode::Ok;
    d.stage = toString(GuardStage::Admit);
    d.total = total;
    d.has_limit = true;
    d.limit_bytes = limit_.limit;
    d.has_breakdown = true;
    d.breakdown = breakdown;
    d.detail = "total reservation " + std::to_string(total) + " <= limit L(" +
               std::to_string(limit_.limit) + ")";
    return d;
}

GuardDecision MemoryGuard::pressureCheck(const GuardBreakdown& breakdown,
                                        std::uint64_t evictable_bytes,
                                        std::uint64_t shrinkable_bytes,
                                        const std::function<std::uint64_t()>& evict_fn,
                                        const std::function<std::uint64_t()>& shrink_fn) {
    GuardDecision d = pressureCheckImpl(breakdown, evictable_bytes, shrinkable_bytes, evict_fn,
                                        shrink_fn);
    rt::qprof::noteGuard("pressure", toString(d.code), d.total, d.limit_bytes, d.ok());
    return d;
}

GuardDecision MemoryGuard::pressureCheckImpl(const GuardBreakdown& breakdown,
                                        std::uint64_t evictable_bytes,
                                        std::uint64_t shrinkable_bytes,
                                        const std::function<std::uint64_t()>& evict_fn,
                                        const std::function<std::uint64_t()>& shrink_fn) {
    // 1. 限额 L 算不出：拒绝。
    if (!limit_.available()) {
        GuardDecision d;
        d.code = GuardCode::LimitUnavailable;
        d.stage = toString(GuardStage::Pressure);
        d.total = breakdown.total();
        d.has_limit = false;
        d.has_pressure = true;
        d.detail = std::string("limit L unavailable: ") + toString(limit_.code);
        return d;
    }
    // 2. 终止优先前置：升级到 Terminate 后，任何 pressure_check 一律返
    //    OverBudgetTerminated（与 admit 口径一致：终止后新判定不再放行——即便
    //    本次 breakdown 在限内）。**超支不继续**。
    if (terminated_) {
        GuardDecision d;
        d.code = GuardCode::OverBudgetTerminated;
        d.stage = toString(GuardStage::Pressure);
        d.total = breakdown.total();
        d.has_limit = true;
        d.limit_bytes = limit_.limit;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        d.has_pressure = true;
        d.detail = "session terminated by guard (超支不继续); pressure_check "
                   "short-circuits to TERMINATED (consistent with admit); no pressure action";
        return d;
    }
    std::uint64_t limit = limit_.limit;
    std::uint64_t total = breakdown.total();
    GuardPressureTrace trace;

    // 已在限内：无需压力动作（直通）。
    if (total <= limit) {
        tracker_.snapshot(breakdown);
        GuardDecision d;
        d.code = GuardCode::Ok;
        d.stage = toString(GuardStage::Pressure);
        d.total = total;
        d.has_limit = true;
        d.limit_bytes = limit;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        d.detail = "total reservation " + std::to_string(total) +
                   " within limit L(" + std::to_string(limit) + "); no pressure action";
        return d;
    }

    std::uint64_t current_total = total;

    // 步骤 1：去无引用副本（不杀其他进程）。
    GuardPressureAction a1;
    a1.kind = GuardPressureKind::EvictNoref;
    a1.seq = 1;
    std::uint64_t freed = evict_fn ? evict_fn() : evictable_bytes;
    current_total = current_total > freed ? current_total - freed : 0;
    a1.freed_bytes = freed;
    a1.after_total = current_total;
    a1.sufficient_after = current_total <= limit;
    a1.detail = "evicted no-reference copies: freed " + std::to_string(freed) +
                " bytes (no process killed)";
    trace.add(a1);
    if (current_total <= limit) {
        tracker_.snapshot(breakdown);
        GuardDecision d;
        d.code = GuardCode::PressureEvicted;
        d.stage = toString(GuardStage::Pressure);
        d.total = current_total;
        d.has_limit = true;
        d.limit_bytes = limit;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        d.has_pressure = true;
        d.pressure = trace;
        d.detail = "after evict-noref: total " + std::to_string(current_total) +
                   " <= L(" + std::to_string(limit) + ")";
        return d;
    }

    // 步骤 2：缩批（不杀进程；只缩预填块/波容量/合批大小）。
    GuardPressureAction a2;
    a2.kind = GuardPressureKind::ShrinkBatch;
    a2.seq = 2;
    std::uint64_t shrunk = shrink_fn ? shrink_fn() : shrinkable_bytes;
    current_total = current_total > shrunk ? current_total - shrunk : 0;
    a2.shrunk_bytes = shrunk;
    a2.after_total = current_total;
    a2.sufficient_after = current_total <= limit;
    a2.detail = "shrunk batch: reduced " + std::to_string(shrunk) +
                " bytes (prefill/wave/merge; no process killed)";
    trace.add(a2);
    if (current_total <= limit) {
        tracker_.snapshot(breakdown);
        GuardDecision d;
        d.code = GuardCode::PressureShrunk;
        d.stage = toString(GuardStage::Pressure);
        d.total = current_total;
        d.has_limit = true;
        d.limit_bytes = limit;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        d.has_pressure = true;
        d.pressure = trace;
        d.detail = "after shrink-batch: total " + std::to_string(current_total) +
                   " <= L(" + std::to_string(limit) + ")";
        return d;
    }

    // 步骤 3：暂停接收（停新准入，已在途不动）。暂停接收本身不降总预留，故
    //        after_total 不变；但它是「仍不足」的升级步骤——若此前步骤已把可
    //        释放的都释放了，暂停接收后等新准入的自然结束/完成才回落到 ≤ L。
    admit_paused_ = true;
    GuardPressureAction a3;
    a3.kind = GuardPressureKind::PauseAdmit;
    a3.seq = 3;
    a3.after_total = current_total;
    a3.sufficient_after = current_total <= limit;
    a3.detail = "paused admissions (new admit rejected; in-flight untouched; await natural completion)";
    trace.add(a3);
    // 暂停接收后若总预留已 ≤ L（例如前面释放+缩批已足够，只是顺序上到了暂停步），
    // 判 sufficient；否则升级到终止。
    if (current_total <= limit) {
        tracker_.snapshot(breakdown);
        GuardDecision d;
        d.code = GuardCode::PressurePaused;
        d.stage = toString(GuardStage::Pressure);
        d.total = current_total;
        d.has_limit = true;
        d.limit_bytes = limit;
        d.has_breakdown = true;
        d.breakdown = breakdown;
        d.has_pressure = true;
        d.pressure = trace;
        d.detail = "after pause-admit: total " + std::to_string(current_total) +
                   " <= L(" + std::to_string(limit) + ")";
        return d;
    }

    // 步骤 4：仍不足，终止会话并报错（不静默降级、不切回全内存）。终止后新准入
    //        一律拒绝（超支不继续）。
    terminated_ = true;
    GuardPressureAction a4;
    a4.kind = GuardPressureKind::Terminate;
    a4.seq = 4;
    a4.after_total = current_total;
    a4.sufficient_after = false;
    a4.detail = "still over limit after evict+shrink+pause; terminating session "
                "(no silent degrade, no switch to full-resident; §14)";
    trace.add(a4);
    GuardDecision d;
    d.code = GuardCode::OverBudgetTerminated;
    d.stage = toString(GuardStage::Pressure);
    d.total = current_total;
    d.has_limit = true;
    d.limit_bytes = limit;
    d.has_breakdown = true;
    d.breakdown = breakdown;
    d.has_pressure = true;
    d.pressure = trace;
    d.detail = "over budget after pressure actions: total " + std::to_string(current_total) +
               " > L(" + std::to_string(limit) + "); terminating session (超支不继续)";
    return d;
}

// ---------------------------------------------------------------------------
// 失效采样：按可观察口径核「采样计数 = 实际登记数」无漂移
// ---------------------------------------------------------------------------

bool FailureSampler::sample(std::uint64_t* latest_total_out) {
    GuardBreakdown latest = tracker_ ? tracker_->latest() : GuardBreakdown{};
    std::uint64_t snap_count = tracker_ ? static_cast<std::uint64_t>(tracker_->count()) : 0;
    // 一笔采样记录：snapshot_count 与 tracker_count_at_sample 同源（都取 tracker.count），
    // 正常形态两者恒等；不一致即采样器另记一份（不读 tracker）→ 漂移。
    Sample s;
    s.snapshot_count = snap_count;
    s.latest_total = latest.total();
    s.tracker_count_at_sample = snap_count;
    s.has_inflight = false;
    samples_.push_back(s);
    if (latest_total_out) *latest_total_out = s.latest_total;
    return true;
}

bool FailureSampler::sampleWithPool(const GuardSlotStats& stats, std::uint64_t* latest_total_out) {
    std::uint64_t t = 0;
    sample(&t);
    samples_.back().has_inflight = true;
    samples_.back().inflight_slots = stats.inflight_slots;
    if (latest_total_out) *latest_total_out = t;
    return true;
}

bool FailureSampler::checkCount(bool* ok_out, std::vector<std::string>* drift_out) {
    std::vector<std::string> drift;
    // 采样器见过的最大登记数（先登记后采样时，一笔采样即读到当时全部登记数）。
    std::uint64_t max_seen = 0;
    for (std::size_t i = 0; i < samples_.size(); ++i) {
        const Sample& s = samples_[i];
        max_seen = std::max(std::max(max_seen, s.snapshot_count), s.tracker_count_at_sample);
        // 单一来源核对：采样器读到的登记数（snapshot_count）应等于追踪器在采样
        // 时刻的登记数（tracker_count_at_sample）。两者同源（都取 tracker.count），
        // 恒等；不一致即采样器另记一份（不读 tracker）。
        if (s.snapshot_count != s.tracker_count_at_sample) {
            drift.push_back("sample #" + std::to_string(i) + ": snapshot_count " +
                            std::to_string(s.snapshot_count) + " != tracker_count_at_sample " +
                            std::to_string(s.tracker_count_at_sample) + " (sample/register drift)");
        }
    }
    // 覆盖完整：每登记一笔被采过至少一次。tracker 当前登记数若大于采样器见过的最大
    // 登记数，说明有登记从未被采样（登记了没采）→ 漂移。等号不算；采样器见过的更大
    // （追踪器被重置/缩短）不算（防把收缩误判为漂移）。
    std::uint64_t tracker_count = tracker_ ? static_cast<std::uint64_t>(tracker_->count()) : 0;
    if (tracker_count > max_seen) {
        drift.push_back("samples " + std::to_string(samples_.size()) +
                        " last-seen registration " + std::to_string(max_seen) +
                        " < tracker count " + std::to_string(tracker_count) +
                        " (sampling incomplete: registered but not sampled)");
    }
    drift_ = drift;
    if (ok_out) *ok_out = drift.empty();
    if (drift_out) *drift_out = drift;
    return drift.empty();
}

bool FailureSampler::checkInflight(const GuardSlotStats& stats, bool* ok_out,
                                   std::vector<std::string>* drift_out) {
    std::vector<std::string> drift;
    for (std::size_t i = 0; i < samples_.size(); ++i) {
        if (!samples_[i].has_inflight) continue;
        if (samples_[i].inflight_slots != stats.inflight_slots) {
            drift.push_back("sample #" + std::to_string(i) + ": inflight_slots " +
                            std::to_string(samples_[i].inflight_slots) + " != pool inflight_slots " +
                            std::to_string(stats.inflight_slots) + " (inflight drift)");
        }
    }
    // N1 修复：无条件写 drift_（最后一次检查为权威），保持 ok ⟺ drift_.empty() 自洽。
    // 修复前 `if (!drift.empty()) drift_ = drift;` 会在「先 checkCount 检出 count 漂移
    // （drift_ 有值、ok=false），再 checkInflight 无在途漂移（drift 空、ok_out=true）」时，
    // 出现 ok_out=true 但 drift_ 仍是陈旧 count 漂移的不一致。无条件写后，本方法自身
    // ok 与 drift_ 恒一致；调用方要聚合两者时按 guardSampleCheck 口径合并。
    drift_ = drift;
    if (ok_out) *ok_out = drift.empty();
    if (drift_out) *drift_out = drift;
    return drift.empty();
}

// ---------------------------------------------------------------------------
// 模块级便捷核查函数（VG01「云端验证」逐条入口）
// ---------------------------------------------------------------------------

bool guardAdmit(MemoryGuard& guard, const GuardBreakdown& b, bool* ok_out,
                std::string* detail_out) {
    GuardDecision d = guard.admit(b);
    if (ok_out) *ok_out = d.ok();
    if (detail_out) {
        *detail_out = "admit -> " + std::string(toString(d.code)) + ": " + d.detail +
                      " (total=" + std::to_string(d.total) +
                      ", limit=" + (d.has_limit ? std::to_string(d.limit_bytes) : std::string("n/a")) +
                      ")";
    }
    return d.ok();
}

bool guardPressureCheck(MemoryGuard& guard, const GuardBreakdown& b,
                        std::uint64_t evictable_bytes, std::uint64_t shrinkable_bytes,
                        bool* ok_out, std::string* detail_out) {
    GuardDecision d = guard.pressureCheck(b, evictable_bytes, shrinkable_bytes);
    if (ok_out) *ok_out = d.ok();
    std::string order;
    if (d.has_pressure) {
        std::vector<GuardPressureKind> ks = d.pressure.kinds();
        order = " order=";
        for (std::size_t i = 0; i < ks.size(); ++i) {
            if (i) order += "->";
            order += toString(ks[i]);
        }
    }
    if (detail_out) {
        *detail_out = "pressure -> " + std::string(toString(d.code)) + ":" + d.detail + order;
    }
    return d.ok();
}

bool guardSampleCheck(FailureSampler& sampler, bool* ok_out, std::string* detail_out) {
    bool ok = false;
    std::vector<std::string> drift;
    sampler.checkCount(&ok, &drift);
    if (ok_out) *ok_out = ok;
    if (detail_out) {
        if (ok) {
            *detail_out = "sample check ok (" + std::to_string(sampler.sampleCount()) +
                          " samples, no drift)";
        } else {
            *detail_out = "sample drift detected: ";
            for (std::size_t i = 0; i < drift.size(); ++i) {
                if (i) *detail_out += "; ";
                *detail_out += drift[i];
            }
        }
    }
    return ok;
}

bool guardSampleCheck(FailureSampler& sampler, const GuardSlotStats& pool_stats, bool* ok_out,
                      std::string* detail_out) {
    // 聚合口径（N1 修复配套）：同时调 checkCount + checkInflight。两者各自无条件写
    // drift_（ok ⟺ drift_.empty() 自洽）；本入口再合并：ok = count 与 inflight 皆无
    // 漂移，drift 合并两者清单。drift_ 取合并后的清单（最后一次核对为权威）。
    bool okCount = false;
    std::vector<std::string> driftCount;
    sampler.checkCount(&okCount, &driftCount);
    bool okInflight = false;
    std::vector<std::string> driftInflight;
    sampler.checkInflight(pool_stats, &okInflight, &driftInflight);
    const bool ok = okCount && okInflight;
    std::vector<std::string> merged;
    merged.reserve(driftCount.size() + driftInflight.size());
    for (const auto& s : driftCount) merged.push_back(s);
    for (const auto& s : driftInflight) merged.push_back(s);
    // 合并后写回 drift_（守卫暴露的失效清单），保持 drift() 与 ok 一致。
    sampler.setDrift(merged);
    if (ok_out) *ok_out = ok;
    if (detail_out) {
        if (ok) {
            *detail_out = "sample check ok (" + std::to_string(sampler.sampleCount()) +
                          " samples, no drift; count+inflight)";
        } else {
            *detail_out = "sample drift detected: ";
            for (std::size_t i = 0; i < merged.size(); ++i) {
                if (i) *detail_out += "; ";
                *detail_out += merged[i];
            }
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 守卫开关（env QWEN4EXP_GUARD，默认 0 = 关）。语义与 qwen4exp_scheduler_enabled
// 同口径：未设/空/"0"/"false"/"off" → 关；"1"/"true"/"on" → 开；其它非法值 → ok=false
// （调用方以 invalidArg 拒收，不静默）。开态下 submit 在准入侧调用守卫核总预留 ≤ L。
// ---------------------------------------------------------------------------

HybridStatus guardEnabledFromEnv(bool* out, std::string_view task) {
    HybridStatus ok_st;
    ok_st.task = std::string(task);
    if (out == nullptr) {
        ok_st.code = HybridCode::InvalidArgument;
        ok_st.stage = "engine";
        ok_st.object = "out";
        ok_st.message = "out 不能为空";
        return ok_st;
    }
    bool on = false;
    if (const char* env = std::getenv("QWEN4EXP_GUARD")) {
        if (env[0] == '\0' || std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
            std::strcmp(env, "off") == 0) {
            on = false;
        } else if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
                   std::strcmp(env, "on") == 0) {
            on = true;
        } else {
            ok_st.code = HybridCode::InvalidArgument;
            ok_st.stage = "engine";
            ok_st.object = "QWEN4EXP_GUARD";
            ok_st.message = "QWEN4EXP_GUARD 非法值（应为 0 或 1）";
            return ok_st;
        }
    }
    *out = on;
    return ok_st;
}

// ---------------------------------------------------------------------------
// VC03 §6.1 槽位预算纯函数（N 求解 + 边界拒绝）。只做十进制整数算术：不读
// 时钟/系统状态、不分配资源、不接准入。
// ---------------------------------------------------------------------------

const char* toString(GuardSlotBudgetCode c) {
    switch (c) {
        case GuardSlotBudgetCode::Ok: return "slot_budget_ok";
        case GuardSlotBudgetCode::BelowTopK: return "slot_budget_below_top_k";
        case GuardSlotBudgetCode::NegativeResidual: return "slot_budget_negative_residual";
        case GuardSlotBudgetCode::NotNeeded: return "slot_budget_not_needed";
        case GuardSlotBudgetCode::MissingField: return "slot_budget_missing_field";
        case GuardSlotBudgetCode::InvalidField: return "slot_budget_invalid_field";
        case GuardSlotBudgetCode::Overflow: return "slot_budget_overflow";
    }
    return "slot_budget_unknown";
}

namespace {

// 无符号加溢出检测（a + b 是否超出 uint64）。
bool addOverflowU64(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
    if (a > UINT64_MAX - b) return true;
    *out = a + b;
    return false;
}

// 无符号乘溢出检测（a × b 是否超出 uint64）。
bool mulOverflowU64(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
    if (a != 0 && b > UINT64_MAX / a) return true;
    *out = a * b;
    return false;
}

}  // namespace

GuardSlotBudgetResult guardSolveSlotBudget(const GuardSlotBudgetInput& in) {
    GuardSlotBudgetResult r;
    // 1. 缺字段：任一项 has_* = false 即拒，绝不默认 0 放行。
    struct Field {
        const char* name;
        bool has;
    };
    const Field fields[] = {
        {"limit_bytes", in.has_limit},
        {"w_fix", in.has_w_fix},
        {"s_state", in.has_s_state},
        {"t_peak", in.has_t_peak},
        {"r_inflight", in.has_r_inflight},
        {"per_expert_bytes", in.has_per_expert_bytes},
        {"top_k", in.has_top_k},
        {"total_aligned_experts_bytes", in.has_total_aligned_experts_bytes},
    };
    for (const Field& f : fields) {
        if (!f.has) {
            r.code = GuardSlotBudgetCode::MissingField;
            r.detail = std::string(toString(r.code)) + ": missing field " + f.name;
            return r;
        }
    }
    // 2. 字段非法：负值、per_expert<=0、top_k<=0、无路由专家（总字节<=0）。
    if (in.limit_bytes < 0 || in.w_fix < 0 || in.s_state < 0 || in.t_peak < 0 ||
        in.r_inflight < 0) {
        r.code = GuardSlotBudgetCode::InvalidField;
        r.detail = std::string(toString(r.code)) + ": negative byte field";
        return r;
    }
    if (in.per_expert_bytes <= 0) {
        r.code = GuardSlotBudgetCode::InvalidField;
        r.detail = std::string(toString(r.code)) + ": per_expert_bytes must be > 0";
        return r;
    }
    if (in.top_k <= 0) {
        r.code = GuardSlotBudgetCode::InvalidField;
        r.detail = std::string(toString(r.code)) + ": top_k must be > 0";
        return r;
    }
    if (in.total_aligned_experts_bytes <= 0) {
        r.code = GuardSlotBudgetCode::InvalidField;
        r.detail = std::string(toString(r.code)) + ": no routed experts";
        return r;
    }

    const std::uint64_t limit = static_cast<std::uint64_t>(in.limit_bytes);
    const std::uint64_t w_fix = static_cast<std::uint64_t>(in.w_fix);
    const std::uint64_t s_state = static_cast<std::uint64_t>(in.s_state);
    const std::uint64_t t_peak = static_cast<std::uint64_t>(in.t_peak);
    const std::uint64_t r_inflight = static_cast<std::uint64_t>(in.r_inflight);
    const std::uint64_t per_expert = static_cast<std::uint64_t>(in.per_expert_bytes);
    const std::uint64_t top_k = static_cast<std::uint64_t>(in.top_k);
    const std::uint64_t total_experts = static_cast<std::uint64_t>(in.total_aligned_experts_bytes);

    // 3. 乘加溢出：fixed 与 top-k × per_expert 均须在 int64 可表示范围内
    //    （输入域是有符号十进制字节；超出即确定性拒绝，不静默回绕）。
    const std::uint64_t kMaxI64 = static_cast<std::uint64_t>(INT64_MAX);
    std::uint64_t fixed = 0;
    std::uint64_t part = 0;
    if (addOverflowU64(w_fix, s_state, &part) || addOverflowU64(part, t_peak, &part) ||
        addOverflowU64(part, r_inflight, &part) || part > kMaxI64) {
        r.code = GuardSlotBudgetCode::Overflow;
        r.detail = std::string(toString(r.code)) + ": fixed components overflow";
        return r;
    }
    fixed = part;
    r.fixed_bytes = fixed;

    std::uint64_t slot_min = 0;  // top-k × Σ_l b_l
    if (mulOverflowU64(top_k, per_expert, &slot_min) || slot_min > kMaxI64) {
        r.code = GuardSlotBudgetCode::Overflow;
        r.detail = std::string(toString(r.code)) + ": top_k * per_expert_bytes overflow";
        return r;
    }
    std::uint64_t b_min = 0;
    if (addOverflowU64(fixed, slot_min, &b_min) || b_min > kMaxI64) {
        r.code = GuardSlotBudgetCode::Overflow;
        r.detail = std::string(toString(r.code)) + ": B_min overflow";
        return r;
    }

    // B_min 五分项（复用 GuardBreakdown 口径；p_slot = top-k × Σ_l b_l）。
    r.has_min_breakdown = true;
    r.min_breakdown.w_fix = w_fix;
    r.min_breakdown.s_state = s_state;
    r.min_breakdown.t_peak = t_peak;
    r.min_breakdown.r_inflight = r_inflight;
    r.min_breakdown.p_slot = slot_min;
    r.b_min = b_min;
    r.shortfall = r.min_breakdown.shortfallToLimit(in.limit_bytes);

    // 4. 负剩余：L < fixed → N 按 0 处理并走拒绝分支。
    if (fixed > limit) {
        r.code = GuardSlotBudgetCode::NegativeResidual;
        r.n = 0;
        r.residual_bytes = 0;
        r.detail = std::string(toString(r.code)) + ": L=" + std::to_string(limit) +
                   " < fixed=" + std::to_string(fixed) + "; B_min=" + std::to_string(b_min);
        return r;
    }
    const std::uint64_t residual = limit - fixed;
    r.residual_bytes = residual;
    r.n = residual / per_expert;

    // 5. 刚好全驻留：剩余足以驻留全部对齐路由专家 → 报错「不需要超内存」。
    if (residual >= total_experts) {
        r.code = GuardSlotBudgetCode::NotNeeded;
        r.detail = std::string(toString(r.code)) + ": residual=" + std::to_string(residual) +
                   " >= total_aligned_experts_bytes=" + std::to_string(total_experts) +
                   "; N=" + std::to_string(r.n) + "; over-memory not needed";
        return r;
    }

    // 6. N < top-k：拒绝并带 B_min 与缺额分项。
    if (r.n < top_k) {
        r.code = GuardSlotBudgetCode::BelowTopK;
        r.detail = std::string(toString(r.code)) + ": N=" + std::to_string(r.n) +
                   " < top_k=" + std::to_string(top_k) + "; B_min=" + std::to_string(b_min);
        return r;
    }

    // 7. 可行：N ≥ top-k 且未覆盖全部专家。
    r.code = GuardSlotBudgetCode::Ok;
    r.detail = std::string(toString(r.code)) + ": N=" + std::to_string(r.n) +
               " >= top_k=" + std::to_string(top_k);
    return r;
}

}  // namespace engine
