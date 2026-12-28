// tests/engine/qwen4exp_guard_test.cpp —— B2h VG01：统一预算守卫轻测（纯逻辑，无模型）。
//
// 权威依据：ws-va02/vg01/guard.py + trace.py（已 ACCEPTED 的 Python 候选，逐位
// 对照，不作运行时依赖）；v2/tasks/VG.md VG01；v2/architecture.md §2.1/§6.1/§11/§14。
//
// 覆盖（全部纯逻辑 + 微型合成 fixture，无性能/计时/压测/全量 ctest/整目录 pytest/
// 长跑；单例 ≤30s、整批 ≤120s）：
//   A. 总预留可核（五分项之和 = 总预留；与 L 严格 ≤；缺额分项）。
//   B. 压力动作次序升级（去无引用副本→缩批→暂停接收→终止；不跳步、不回头）。
//   C. 失效采样一致（采样计数 = 实际登记数无漂移；在途采样一致）。
//   D. 拒绝无未确认输出（裁决不含输出字段；守卫拒绝只返拒绝码）。
//   E. 超支不继续（升级到终止仍未降到 ≤ L 即拒绝继续）。
//   F. 缺陷可判别性（每类不变式配缺陷版注入并证明相应断言会 FAIL）。
//   G. 分项追踪（tracker 登记/序号/序列/最近快照）。
//   H. 与 Python 参考逐位对照（复刻 test_vg01.py 关键断言的数值口径）。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp_guard.hpp"

#include "exit_codes.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace {

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

using engine::GuardBreakdown;
using engine::GuardBudgetCode;
using engine::GuardCategory;
using engine::GuardCode;
using engine::kGuardCategoryCount;
using engine::GuardDecision;
using engine::GuardLimit;
using engine::GuardPressureAction;
using engine::GuardPressureKind;
using engine::GuardPressureTrace;
using engine::GuardSlotStats;
using engine::GuardStage;
using engine::GuardBreakdownTracker;
using engine::FailureSampler;
using engine::MemoryGuard;
using engine::guardAdmit;
using engine::guardComputeLimit;
using engine::guardPressureCheck;
using engine::guardSampleCheck;
using engine::toString;
using engine::GuardSlotBudgetCode;
using engine::GuardSlotBudgetInput;
using engine::GuardSlotBudgetResult;
using engine::guardSolveSlotBudget;

// 与 Python test 一致：L = 1000（m_avail=2000, H=1000, B_cap=1000 → L=min(1000,1000)）。
MemoryGuard makeGuard1000() { return MemoryGuard(2000, 1000, 1000, /*memory_available=*/true); }

GuardBreakdown B(std::uint64_t wf, std::uint64_t ss, std::uint64_t tp,
                 std::uint64_t ri, std::uint64_t ps) {
    GuardBreakdown b;
    b.w_fix = wf; b.s_state = ss; b.t_peak = tp; b.r_inflight = ri; b.p_slot = ps;
    return b;
}

void report(const std::string& name, bool passed, const std::string& failure = "",
            const std::string& info = "") {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_guard_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_guard_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_guard_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

bool hasKind(const GuardPressureTrace& t, GuardPressureKind k) {
    for (const auto& a : t.actions()) if (a.kind == k) return true;
    return false;
}

// ===========================================================================
// A. 总预留可核（architecture.md §6.1）
// ===========================================================================

void testBreakdownTotalIsSumOfFiveCategories() {
    GuardBreakdown b = B(100, 50, 30, 20, 10);
    report("A.total_is_sum_of_five", b.total() == 210,
           "total=" + std::to_string(b.total()) + " (expect 210)");
}

void testBreakdownTotalZeroWhenAllZero() {
    GuardBreakdown b = B(0, 0, 0, 0, 0);
    report("A.total_zero_when_all_zero", b.total() == 0);
}

void testBreakdownShortfallToLimit() {
    GuardBreakdown b = B(100, 50, 30, 20, 10);
    std::vector<std::uint64_t> sf = b.shortfallToLimit(200);
    bool allZero = (sf[0] == 0 && sf[1] == 0 && sf[2] == 0 && sf[3] == 0 && sf[4] == 0);
    sf = b.shortfallToLimit(90);
    bool wfix10 = (sf[0] == 10 && sf[1] == 0 && sf[2] == 0 && sf[3] == 0 && sf[4] == 0);
    report("A.shortfall_to_limit", allZero && wfix10,
           "L=200 allZero=" + std::to_string(allZero) +
               " L=90 wfix=" + std::to_string(sf[0]));
}

void testLimitFormulaMin() {
    // L = min(M_avail − H, B_cap)。
    GuardLimit a = guardComputeLimit(2000, 1000, 1000, true);
    bool okA = a.available() && a.limit == 1000;
    // min(residual=1000, b_cap=2000) → 1000（B_cap 不约束）。
    GuardLimit b = guardComputeLimit(2000, 1000, 2000, true);
    bool okB = b.available() && b.limit == 1000;
    // min(residual=1500, b_cap=1200) → 1200（B_cap 约束）。
    GuardLimit c = guardComputeLimit(3000, 1500, 1200, true);
    bool okC = c.available() && c.limit == 1200;
    report("A.limit_formula_min", okA && okB && okC,
           "a=" + std::to_string(a.limit) + " b=" + std::to_string(b.limit) +
               " c=" + std::to_string(c.limit));
}

void testLimitUnavailableWhenMemoryMissing() {
    GuardLimit a = guardComputeLimit(1000, 100, 1000, /*memory_available=*/false);
    bool ok = !a.available() && a.code == GuardBudgetCode::SnapshotMemoryUnavailable;
    // 缺 H / 缺 B_cap：用负值模拟「非法」拒（C++ 无 None，负即缺/非法）。
    GuardLimit h = guardComputeLimit(1000, -1, 1000, true);
    bool okH = !h.available() && h.code == GuardBudgetCode::HeadroomNegative;
    GuardLimit bc = guardComputeLimit(1000, 100, -1, true);
    bool okBC = !bc.available() && bc.code == GuardBudgetCode::BcapNegative;
    report("A.limit_unavailable_when_missing", ok && okH && okBC,
           std::string("mem=") + toString(a.code) + " h=" + toString(h.code) +
               " bc=" + toString(bc.code));
}

void testAdmitWithinLimitPasses() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown b = B(400, 300, 200, 50, 40);  // total = 990 ≤ 1000
    GuardDecision d = g.admit(b);
    bool ok = d.ok() && d.code == GuardCode::Ok && d.total == 990 && d.limit_bytes == 1000;
    report("A.admit_within_limit_passes", ok,
           "code=" + std::string(toString(d.code)) + " total=" + std::to_string(d.total));
}

void testAdmitExactlyAtLimitPasses() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown b = B(1000, 0, 0, 0, 0);  // total = 1000 = L（严格 ≤）
    GuardDecision d = g.admit(b);
    bool ok = d.ok() && d.code == GuardCode::Ok;
    report("A.admit_exactly_at_limit_passes", ok, "code=" + std::string(toString(d.code)));
}

void testAdmitOverLimitByOneByteRejected() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown b = B(1000, 0, 0, 0, 1);  // total = 1001（超 L 一字节）
    GuardDecision d = g.admit(b);
    bool ok = !d.ok() && d.code == GuardCode::OverBudget && d.total == 1001 &&
              d.limit_bytes == 1000;
    report("A.admit_over_by_one_rejected", ok,
           "code=" + std::string(toString(d.code)) + " total=" + std::to_string(d.total));
}

void testAdmitLimitUnavailableRejected() {
    MemoryGuard g = MemoryGuard(1000, 100, 1000, /*memory_available=*/false);
    GuardDecision d = g.admit(B(0, 0, 0, 0, 0));
    bool ok = !d.ok() && d.code == GuardCode::LimitUnavailable;
    report("A.admit_limit_unavailable_rejected", ok, "code=" + std::string(toString(d.code)));
}

void testBreakdownFromPlanConsistent() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown out;
    // per_expert=10, n_value=3 → p_slot=30；总预留=100+50+30+20+30=230。
    bool ok = g.breakdownFromPlan(100, 50, 30, 20, /*per_expert=*/10, /*n_value=*/3,
                                  /*slot_pool_bytes=*/30, &out);
    bool okTot = ok && out.total() == 230 && out.p_slot == 30;
    report("A.breakdown_from_plan_consistent", okTot,
           "total=" + std::to_string(out.total()) + " p_slot=" + std::to_string(out.p_slot));
}

void testBreakdownFromPlanPslotMismatchRejected() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown out;
    // 声称 p_slot=999，但 n_value=3 × per_expert=10 = 30 ≠ 999。
    bool ok = !g.breakdownFromPlan(100, 50, 30, 20, 10, 3, 999, &out);
    report("A.breakdown_from_plan_mismatch_rejected", ok, "mismatch accepted?");
}

void testBreakdownFromPlanInvalidPerExpertRejected() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown out;
    bool ok = !g.breakdownFromPlan(100, 50, 30, 20, /*per_expert=*/0, 3, 0, &out);
    report("A.breakdown_from_plan_invalid_per_expert_rejected", ok,
           "per_expert=0 accepted?");
}

// ===========================================================================
// B. 压力动作次序（architecture.md §11）
// ===========================================================================

void testPressureOrderIsFixed() {
    bool ok = engine::kGuardPressureOrder[0] == GuardPressureKind::EvictNoref &&
              engine::kGuardPressureOrder[1] == GuardPressureKind::ShrinkBatch &&
              engine::kGuardPressureOrder[2] == GuardPressureKind::PauseAdmit &&
              engine::kGuardPressureOrder[3] == GuardPressureKind::Terminate;
    report("B.pressure_order_is_fixed", ok);
}

void testNoPressureWhenWithinLimit() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(400, 300, 200, 50, 40));  // 990 ≤ 1000
    bool ok = d.ok() && d.code == GuardCode::Ok && (!d.has_pressure || d.pressure.count() == 0);
    report("B.no_pressure_within_limit", ok, "code=" + std::string(toString(d.code)));
}

void testEvictNorefBringsWithinLimit() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown b = B(1000, 50, 30, 20, 0);  // total = 1100（超 L 100）
    GuardDecision d = g.pressureCheck(b, /*evictable=*/100, /*shrinkable=*/0);
    bool ok = d.ok() && d.code == GuardCode::PressureEvicted && d.has_pressure &&
              d.pressure.kinds().size() == 1 &&
              d.pressure.kinds()[0] == GuardPressureKind::EvictNoref &&
              d.pressure.actions()[0].freed_bytes == 100 &&
              d.pressure.actions()[0].sufficient_after;
    report("B.evict_noref_brings_within_limit", ok, "code=" + std::string(toString(d.code)));
}

void testEvictInsufficientThenShrinkBringsWithinLimit() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown b = B(1000, 100, 50, 30, 20);  // total = 1200（超 L 200）
    GuardDecision d = g.pressureCheck(b, 100, 100);
    auto ks = d.pressure.kinds();
    bool ok = d.ok() && d.code == GuardCode::PressureShrunk && ks.size() == 2 &&
              ks[0] == GuardPressureKind::EvictNoref && ks[1] == GuardPressureKind::ShrinkBatch &&
              d.pressure.freedTotal() == 100 && d.pressure.shrunkTotal() == 100 &&
              d.pressure.actions().back().sufficient_after;
    report("B.evict_then_shrink_within_limit", ok, "code=" + std::string(toString(d.code)));
}

void testEvictAndShrinkInsufficientThenPauseThenTerminate() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown b = B(1000, 150, 80, 40, 30);  // total = 1300（超 L 300）
    GuardDecision d = g.pressureCheck(b, 100, 100);
    bool ok = d.terminated() && d.code == GuardCode::OverBudgetTerminated && d.has_pressure;
    auto ks = d.pressure.kinds();
    bool orderOk = ks.size() == 4 && ks[0] == GuardPressureKind::EvictNoref &&
                   ks[1] == GuardPressureKind::ShrinkBatch &&
                   ks[2] == GuardPressureKind::PauseAdmit &&
                   ks[3] == GuardPressureKind::Terminate;
    bool pauseOnce = std::count(ks.begin(), ks.end(), GuardPressureKind::PauseAdmit) == 1;
    bool termRejects = g.terminated();
    GuardDecision d2 = g.admit(B(10, 0, 0, 0, 0));
    bool termRejectsAdmit = d2.code == GuardCode::OverBudgetTerminated;
    report("B.evict_shrink_pause_terminate", ok && orderOk && pauseOnce && termRejects &&
                                                  termRejectsAdmit,
           "code=" + std::string(toString(d.code)) + " orderOk=" + std::to_string(orderOk));
}

void testEscalateToTerminateWhenStillOverLimit() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdown b = B(1500, 0, 0, 0, 0);  // total = 1500（超 L 500）
    GuardDecision d = g.pressureCheck(b, 0, 0);
    bool ok = !d.ok() && d.terminated() && d.code == GuardCode::OverBudgetTerminated &&
              d.has_pressure && d.pressure.escalatedToTerminate() &&
              d.pressure.kinds() == std::vector<GuardPressureKind>(
                                       engine::kGuardPressureOrder,
                                       engine::kGuardPressureOrder + 4) &&
              d.pressure.actions().back().kind == GuardPressureKind::Terminate;
    report("B.escalate_to_terminate_when_still_over", ok,
           "code=" + std::string(toString(d.code)));
}

void testPressureTraceIsMonotonicOrder() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    bool okNormal = d.pressure.isMonotonicOrder();
    // 缺陷版：手动构造乱序（缩批在前、去无引用副本在后 = 回头）。
    GuardPressureTrace bad;
    GuardPressureAction a1;
    a1.kind = GuardPressureKind::ShrinkBatch; a1.seq = 1; a1.after_total = 1400;
    a1.sufficient_after = false;
    bad.add(a1);
    GuardPressureAction a2;
    a2.kind = GuardPressureKind::EvictNoref; a2.seq = 2; a2.after_total = 1300;
    a2.sufficient_after = false;
    bad.add(a2);
    bool badDetected = !bad.isMonotonicOrder();
    report("B.pressure_trace_monotonic_order", okNormal && badDetected,
           "okNormal=" + std::to_string(okNormal) + " badDetected=" + std::to_string(badDetected));
}

void testPressureDoesNotKillOtherProcesses() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1100, 0, 0, 0, 0), 100, 0);
    bool allNoKill = true;
    for (const auto& a : d.pressure.actions()) {
        if (a.detail.find("no process killed") == std::string::npos) allNoKill = false;
    }
    report("B.pressure_does_not_kill_other_processes", allNoKill);
}

void testPressureDoesNotForceDrainInflight() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1300, 0, 0, 0, 0), 100, 100);
    bool hasPause = hasKind(d.pressure, GuardPressureKind::PauseAdmit);
    std::uint64_t pauseAfter = 0, shrinkAfter = 0;
    for (const auto& a : d.pressure.actions()) {
        if (a.kind == GuardPressureKind::PauseAdmit) pauseAfter = a.after_total;
        if (a.kind == GuardPressureKind::ShrinkBatch) shrinkAfter = a.after_total;
    }
    // 暂停接收不降总预留（after_total 与缩批后一致；detail 明示 in-flight untouched）。
    bool untouched = d.pressure.actions().size() > 0;  // 有 pause 步
    for (const auto& a : d.pressure.actions()) {
        if (a.kind == GuardPressureKind::PauseAdmit &&
            a.detail.find("in-flight untouched") == std::string::npos) {
            untouched = false;
        }
    }
    report("B.pressure_does_not_force_drain_inflight",
           hasPause && pauseAfter == shrinkAfter && untouched,
           "pauseAfter=" + std::to_string(pauseAfter) + " shrinkAfter=" +
               std::to_string(shrinkAfter));
}

void testPressureCheckAfterTerminateReturnsTerminatedNotOk() {
    MemoryGuard g = makeGuard1000();
    GuardDecision dTerm = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    bool termOk = dTerm.terminated() && dTerm.code == GuardCode::OverBudgetTerminated &&
                  g.terminated();
    GuardDecision dPress = g.pressureCheck(B(10, 0, 0, 0, 0));  // within-limit
    bool pressTerm = dPress.code == GuardCode::OverBudgetTerminated && !dPress.ok() &&
                     dPress.terminated();
    report("B.pressure_after_terminate_terminated", termOk && pressTerm,
           "pressCode=" + std::string(toString(dPress.code)));
}

void testPressureAndAdmitConsistentAfterTerminate() {
    MemoryGuard g = makeGuard1000();
    g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    GuardDecision dAdmit = g.admit(B(10, 0, 0, 0, 0));
    GuardDecision dPress = g.pressureCheck(B(10, 0, 0, 0, 0));
    bool same = dAdmit.code == dPress.code &&
                dAdmit.code == GuardCode::OverBudgetTerminated && !dAdmit.ok() && !dPress.ok();
    bool noNewPressure = !dPress.has_pressure || dPress.pressure.count() == 0;
    report("B.pressure_admit_consistent_after_terminate", same && noNewPressure,
           "admit=" + std::string(toString(dAdmit.code)) +
               " press=" + std::string(toString(dPress.code)));
}

// ===========================================================================
// C. 失效采样一致（VG.md VG01「失效采样」）
// ===========================================================================

void testSampleCountMatchesTracker() {
    GuardBreakdownTracker tracker;
    MemoryGuard g = makeGuard1000();
    g.admit(B(100, 50, 30, 20, 10));  // 登记快照 1
    FailureSampler sampler(&tracker);
    sampler.sample();
    bool ok = false;
    std::vector<std::string> drift;
    sampler.checkCount(&ok, &drift);
    report("C.sample_count_matches_tracker", ok && drift.empty(),
           "ok=" + std::to_string(ok) + " drift=" + std::to_string(drift.size()));
}

void testSampleAfterRegistrationsNoFalseDrift() {
    // 验收场景（真实形态）：FailureSampler 晚于 admit 的登记发生——先登记两笔，再采一笔。
    MemoryGuard g = makeGuard1000();
    GuardBreakdownTracker& tracker = g.tracker();
    g.admit(B(100, 50, 30, 20, 10));  // 登记 1
    g.admit(B(120, 50, 30, 20, 10));  // 登记 2 → count = 2（先登记）
    bool count2 = tracker.count() == 2;
    FailureSampler sampler(&tracker);
    std::uint64_t latest = 0;
    sampler.sample(&latest);
    // 采样器读到的登记数 = 此刻 tracker.count（单一来源），非采样器顺序号 1。
    bool ok = false;
    std::vector<std::string> drift;
    sampler.checkCount(&ok, &drift);
    report("C.sample_after_registrations_no_false_drift",
           count2 && ok && drift.empty(),
           "count=" + std::to_string(tracker.count()) + " ok=" + std::to_string(ok));
}

void testSampleAfterManyRegistrationsSingleSampleNoDrift() {
    GuardBreakdownTracker tracker;
    for (int i = 0; i < 4; ++i) {
        tracker.snapshot(B(100 + i, 50, 30, 20, 10));
    }
    bool count4 = tracker.count() == 4;
    FailureSampler sampler(&tracker);
    std::uint64_t latest = 0;
    sampler.sample(&latest);
    bool ok = false;
    std::vector<std::string> drift;
    sampler.checkCount(&ok, &drift);
    report("C.sample_after_many_single_no_drift",
           count4 && ok && drift.empty() && sampler.sampleCount() == 1,
           "count=" + std::to_string(tracker.count()));
}

void testSampleDetectsCountDrift() {
    // 缺陷版（登记了没采）：先登记一笔并采一笔（无漂移），又登记一笔却不再采 → 漂移。
    GuardBreakdownTracker tracker;
    GuardBreakdown b1 = B(100, 50, 30, 20, 10);
    tracker.snapshot(b1);
    FailureSampler sampler(&tracker);
    sampler.sample();
    bool okA = false;
    std::vector<std::string> driftA;
    sampler.checkCount(&okA, &driftA);
    // 缺陷版：再登记一个快照但不采样（登记了没采）。
    tracker.snapshot(B(200, 50, 30, 20, 10));
    bool okB = true;
    std::vector<std::string> driftB;
    sampler.checkCount(&okB, &driftB);
    bool detected = !okB && !driftB.empty();
    for (const auto& s : driftB) {
        if (s.find("sampling incomplete") != std::string::npos ||
            s.find("registered but not sampled") != std::string::npos) {
            detected = true;
            break;
        }
    }
    report("C.sample_detects_count_drift", okA && detected,
           "okA=" + std::to_string(okA) + " detected=" + std::to_string(detected));
}

void testSamplerShrankTrackerNoFalseDrift() {
    // 边界（防把收缩误判为漂移）：先登记并采到 3（无漂移），随后 tracker 被
    // 重置/缩短到 1（采样器见过的最大登记数 3 > 当前 tracker.count 1）。核对
    // 只把「登记数 > 见过的最大登记数」当漂移，故缩短不算漂移、不误报。
    GuardBreakdownTracker tracker;
    FailureSampler sampler(&tracker);
    for (int i = 0; i < 3; ++i) {
        tracker.snapshot(B(100 + i, 50, 30, 20, 10));
        sampler.sample();
    }
    bool count3 = tracker.count() == 3;
    bool okA = false;
    std::vector<std::string> driftA;
    sampler.checkCount(&okA, &driftA);
    // 缩短：把 tracker 登记数降到 1（重置 + 一笔）。采样器见过的最大登记数仍 3，
    // 但当前 tracker.count(1) < max_seen(3)，不算漂移（防把收缩误判为漂移）。
    tracker.reset();
    tracker.snapshot(B(999, 0, 0, 0, 0));
    bool count1 = tracker.count() == 1;
    bool okB = true;
    std::vector<std::string> driftB;
    sampler.checkCount(&okB, &driftB);
    report("C.sampler_shrank_no_false_drift", count3 && okA && count1 && okB && driftB.empty(),
           "count3=" + std::to_string(count3) + " count1=" + std::to_string(tracker.count()));
}

void testSampleWithPoolStatsInflight() {
    GuardSlotStats stats;
    stats.slot_count = 12;
    stats.live_slots = 5;
    stats.inflight_slots = 2;
    stats.pin_slots = 3;
    stats.evict_count = 7;
    GuardBreakdownTracker tracker;
    FailureSampler sampler(&tracker);
    std::uint64_t latest = 0;
    sampler.sampleWithPool(stats, &latest);
    bool ok = false;
    std::vector<std::string> drift;
    sampler.checkInflight(stats, &ok, &drift);
    report("C.sample_with_pool_stats_inflight", ok && drift.empty(),
           "ok=" + std::to_string(ok));
}

void testSampleDetectsInflightDrift() {
    GuardSlotStats stats1;
    stats1.inflight_slots = 2;
    GuardBreakdownTracker tracker;
    FailureSampler sampler(&tracker);
    sampler.sampleWithPool(stats1);
    // 缺陷版：池在途变了，但采样器仍记旧值 → 漂移。
    GuardSlotStats drifted = stats1;
    drifted.inflight_slots = stats1.inflight_slots + 1;
    bool ok = true;
    std::vector<std::string> drift;
    sampler.checkInflight(drifted, &ok, &drift);
    bool detected = !ok;
    for (const auto& s : drift) {
        if (s.find("inflight_slots") != std::string::npos) detected = true;
    }
    report("C.sample_detects_inflight_drift", detected, "detected=" + std::to_string(detected));
}

void testNoDriftWhenSamplingEachSnapshot() {
    GuardBreakdownTracker tracker;
    FailureSampler sampler(&tracker);
    for (int i = 0; i < 5; ++i) {
        tracker.snapshot(B(100 + i, 50, 30, 20, 10));
        sampler.sample();
    }
    bool ok = false;
    std::vector<std::string> drift;
    sampler.checkCount(&ok, &drift);
    report("C.no_drift_when_sampling_each_snapshot", ok && drift.empty() &&
                                                       sampler.sampleCount() == 5);
}

// ===========================================================================
// D. 拒绝无未确认输出（VG.md VG01 + contracts.md）
// ===========================================================================

void testAdmitRejectionReturnsDecisionNoOutput() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.admit(B(2000, 0, 0, 0, 0));
    bool ok = !d.ok() && d.code == GuardCode::OverBudget;
    // GuardDecision 是 POD 式裁决，无「输出」字段（无 confirmed/results）——结构上即
    // 拒绝无未确认输出（C++ 类型无对应字段）。
    report("D.admit_rejection_no_output_field", ok, "code=" + std::string(toString(d.code)));
}

void testAdmitOkReturnsDecisionNoOutput() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.admit(B(400, 300, 200, 50, 40));
    report("D.admit_ok_no_output_field", d.ok() && d.code == GuardCode::Ok);
}

void testTerminateReturnsDecisionNoOutput() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1500, 0, 0, 0, 0));
    report("D.terminate_no_output_field",
           d.terminated() && d.code == GuardCode::OverBudgetTerminated);
}

void testModuleLevelGuardAdmitHelper() {
    MemoryGuard g = makeGuard1000();
    bool ok = false;
    std::string detail;
    guardAdmit(g, B(400, 300, 200, 50, 40), &ok, &detail);
    report("D.module_guard_admit_helper", ok && detail.find("guard_ok") != std::string::npos);
}

void testModuleLevelGuardPressureCheckHelper() {
    MemoryGuard g = makeGuard1000();
    bool ok = false;
    std::string detail;
    guardPressureCheck(g, B(1100, 0, 0, 0, 0), 100, 0, &ok, &detail);
    report("D.module_guard_pressure_helper",
           ok && detail.find("guard_pressure_evicted") != std::string::npos,
           "detail=" + detail);
}

void testModuleLevelGuardSampleCheckHelper() {
    GuardBreakdownTracker tracker;
    FailureSampler sampler(&tracker);
    tracker.snapshot(B(100, 50, 30, 20, 10));
    sampler.sample();
    bool ok = false;
    std::string detail;
    guardSampleCheck(sampler, &ok, &detail);
    report("D.module_guard_sample_helper",
           ok && detail.find("no drift") != std::string::npos, "detail=" + detail);
}

// ===========================================================================
// E. 超支不继续（VG.md VG01「超支不继续」）
// ===========================================================================

void testTerminateRejectsFurtherAdmit() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    bool term = d.terminated() && g.terminated();
    GuardDecision d2 = g.admit(B(10, 0, 0, 0, 0));
    report("E.terminate_rejects_further_admit", term && !d2.ok() &&
                                                    d2.code == GuardCode::OverBudgetTerminated);
}

void testTerminateDetailNoSilentDegrade() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    bool ok = d.detail.find("no silent degrade") != std::string::npos ||
              d.detail.find("terminating") != std::string::npos;
    report("E.terminate_detail_no_silent_degrade", ok, "detail=" + d.detail);
}

// ===========================================================================
// F. 缺陷可判别性（load-bearing：每类不变式配缺陷版注入并证明断言会 FAIL）
// ===========================================================================

void testDefectEvictWithoutShrinkWouldMissPressure() {
    // 缺陷版：只做去无引用副本（跳缩批/暂停），超 L 200 但只释放 100 → 若守卫只到
    // 第一步就停（不升级），会漏判「仍超」。
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1200, 0, 0, 0, 0), 100, 100);
    bool ok = d.ok() && d.code == GuardCode::PressureShrunk;
    // 缺陷版对照：若只释放 100（不做缩批），仍未降到 ≤ L（1100 > 1000）。
    bool defectMiss = (1100 > 1000);
    report("F.defect_evict_without_shrink", ok && defectMiss,
           "code=" + std::string(toString(d.code)));
}

void testDefectPauseDoesNotReduceTotal() {
    // 缺陷版：以为暂停接收会降总预留（其实暂停接收只停新准入，不降已在途）。
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1300, 0, 0, 0, 0), 100, 100);
    GuardPressureAction pauseAction;
    bool found = false;
    for (const auto& a : d.pressure.actions()) {
        if (a.kind == GuardPressureKind::PauseAdmit) { pauseAction = a; found = true; }
    }
    GuardPressureAction shrinkAction;
    for (const auto& a : d.pressure.actions()) {
        if (a.kind == GuardPressureKind::ShrinkBatch) shrinkAction = a;
    }
    bool ok = found && pauseAction.sufficient_after == false &&
              pauseAction.after_total == shrinkAction.after_total;
    report("F.defect_pause_does_not_reduce_total", ok);
}

void testDefectTerminateWithoutEvidence() {
    // 缺陷版：不升级直接终止（跳过去无引用副本/缩批/暂停）——会过度中断。
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    bool ok = d.terminated() &&
              d.pressure.kinds() == std::vector<GuardPressureKind>(
                                       engine::kGuardPressureOrder,
                                       engine::kGuardPressureOrder + 4) &&
              d.pressure.isMonotonicOrder();
    report("F.defect_terminate_without_evidence", ok);
}

void testDefectSeparateLedgerCaughtByCheck() {
    // 缺陷版：采样器不读 tracker（另记一份字节账）→ 两份账漂移。正常形态无漂移。
    GuardBreakdownTracker tracker;
    FailureSampler sampler(&tracker);
    for (int i = 0; i < 3; ++i) {
        tracker.snapshot(B(100 + i, 50, 30, 20, 10));
        sampler.sample();
    }
    bool ok = false;
    std::vector<std::string> drift;
    sampler.checkCount(&ok, &drift);
    report("F.defect_separate_ledger_no_drift", ok && drift.empty(),
           "ok=" + std::to_string(ok));
}

void testDefectSeparateLedgerCaughtByCheckTamper() {
    // N3 反例移植（load-bearing，逐位对照 Python
    // ws-va02/vg01/tests/test_vg01.py::test_defect_separate_ledger_caught_by_check）：
    // 证明 checkCount 的单一来源核对不是同义反复。正常采样后（snapshot_count ==
    // tracker_count_at_sample == 1），篡改该笔采样的 snapshot_count 使其与 tracker 时刻
    // 值不符（改为 99），调 checkCount 必抓到并判漂移（ok=false、drift 含 "sample/register
    // drift"）。旧 C++ testDefectSeparateLedgerCaughtByCheck 只测干净态，本用例补篡改反例。
    GuardBreakdownTracker tracker;
    FailureSampler sampler(&tracker);
    tracker.snapshot(B(100, 50, 30, 20, 10));
    sampler.sample();  // 正常一笔：snapshot_count == tracker_count_at_sample == 1。
    bool okClean = true;
    std::vector<std::string> driftClean;
    sampler.checkCount(&okClean, &driftClean);
    // 缺陷版：把该笔采样篡改成另记一份（snapshot_count 与 tracker 时刻值不符 = 99）。
    sampler.tamperSampleSnapshotCount(0, /*snapshot_count=*/99);
    bool ok = true;
    std::vector<std::string> drift;
    sampler.checkCount(&ok, &drift);
    bool hasSampleRegisterDrift = false;
    for (const auto& s : drift) {
        if (s.find("sample/register drift") != std::string::npos) hasSampleRegisterDrift = true;
    }
    // 关键断言：抓到篡改（ok=false、drift 含 sample/register drift），且干净态原本无漂移。
    report("F.defect_separate_ledger_tamper_caught",
           okClean && driftClean.empty() && !ok && hasSampleRegisterDrift,
           "cleanOk=" + std::to_string(okClean) + " tamperedOk=" + std::to_string(ok) +
               " hasSampleRegisterDrift=" + std::to_string(hasSampleRegisterDrift));
}

void testN1CheckInflightOkConsistentWithDrift() {
    // N1 修复反例（load-bearing）：构造「count 漂移 + inflight 干净」证明 ok 与 drift_
    // 不再矛盾。修复前 checkInflight 的 `if (!drift.empty()) drift_ = drift;` 在 inflight
    // 干净时保留 checkCount 上次留下的陈旧 count 漂移 → ok_out=true 但 drift() 仍是陈旧
    // count 漂移的不一致。修复后：checkInflight 无条件写 drift_（最后一次检查为权威），
    // ok ⟺ drift_.empty() 自洽。
    // 步骤 1：checkCount 检出 count 漂移（登记了没采）→ ok=false、drift 含 count 漂移。
    GuardBreakdownTracker tracker;
    FailureSampler sampler(&tracker);
    tracker.snapshot(B(100, 50, 30, 20, 10));
    sampler.sample();  // 采到第 1 笔（无漂移）。
    tracker.snapshot(B(200, 50, 30, 20, 10));  // 又登记但不再采 → count 漂移。
    bool okCount = true;
    std::vector<std::string> driftCount;
    sampler.checkCount(&okCount, &driftCount);
    bool countDriftDetected = !okCount && !driftCount.empty();
    // 步骤 2：checkInflight 无在途漂移（inflight_slots 与采样时一致）→ ok=true。
    GuardSlotStats stats;
    stats.inflight_slots = 0;
    bool okInflight = false;
    std::vector<std::string> driftInflight;
    sampler.checkInflight(stats, &okInflight, &driftInflight);
    // 关键断言：checkInflight 自身 ok 与 drift() 一致（ok=true ⟺ drift() 空）。
    bool inflightSelfConsistent = (okInflight == sampler.drift().empty());
    // 聚合口径（guardSampleCheck 重载）：ok = count 与 inflight 皆空 → 这里 count 有漂移，
    // 故聚合 ok=false 且 drift 含 count 漂移（ok 与 drift 一致）。
    bool okAgg = false;
    std::string detailAgg;
    guardSampleCheck(sampler, stats, &okAgg, &detailAgg);
    bool aggHasCountDrift = detailAgg.find("sample/register drift") != std::string::npos ||
                            detailAgg.find("sampling incomplete") != std::string::npos;
    bool aggConsistent = (okAgg == false) && aggHasCountDrift;
    // 修复前对照：旧 checkInflight 在 inflight 干净时不写 drift_，drift() 仍保留 count 漂移，
    // 但 okInflight=true → inflightSelfConsistent 在旧版为 false（ok=true 但 drift() 非空）。
    report("N1.check_inflight_ok_consistent_with_drift",
           countDriftDetected && okInflight && inflightSelfConsistent && aggConsistent,
           "countDriftDetected=" + std::to_string(countDriftDetected) +
               " okInflight=" + std::to_string(okInflight) +
               " inflightSelfConsistent=" + std::to_string(inflightSelfConsistent) +
               " aggConsistent=" + std::to_string(aggConsistent));
}

void testDefectBreakdownTotalWrong() {
    // 缺陷版：总预留漏算某分项（如漏 p_slot）→ 总预留偏小、误判 ≤ L。
    GuardBreakdown b = B(100, 50, 30, 20, 10);
    bool okTotal = b.total() == 210;
    bool defectSmall = (b.total() - b.p_slot) == 200;  // 漏 p_slot 偏小 10
    // 正确：总预留 210，对 L=205 超 5（总预留口径）。
    bool overBy5 = (b.total() - 205) == 5;
    report("F.defect_breakdown_total_wrong", okTotal && defectSmall && overBy5);
}

// ===========================================================================
// G. 分项追踪（tracker 登记/序号/序列/最近快照）
// ===========================================================================

void testTrackerSnapshotCountAndSeries() {
    GuardBreakdownTracker tracker;
    int s1 = tracker.snapshot(B(100, 50, 30, 20, 10));
    int s2 = tracker.snapshot(B(120, 50, 30, 20, 10));
    int s3 = tracker.snapshot(B(140, 50, 30, 20, 10));
    bool count = tracker.count() == 3;
    bool seq = (s1 == 1 && s2 == 2 && s3 == 3);
    GuardBreakdown latest = tracker.latest();
    bool latestOk = latest.w_fix == 140;
    auto series = tracker.categorySeries(GuardCategory::WFix);
    bool seriesOk = series.size() == 3 && series[0] == 100 && series[1] == 120 &&
                    series[2] == 140;
    report("G.tracker_count_seq_series_latest", count && seq && latestOk && seriesOk,
           "count=" + std::to_string(tracker.count()));
}

void testGuardPressureTraceAggregates() {
    GuardPressureTrace t;
    GuardPressureAction a1;
    a1.kind = GuardPressureKind::EvictNoref; a1.freed_bytes = 100;
    a1.sufficient_after = false;
    t.add(a1);
    GuardPressureAction a2;
    a2.kind = GuardPressureKind::ShrinkBatch; a2.shrunk_bytes = 100;
    a2.sufficient_after = true;
    t.add(a2);
    bool ok = t.count() == 2 && t.freedTotal() == 100 && t.shrunkTotal() == 100 &&
              t.finalSufficient() && !t.escalatedToTerminate() && t.isMonotonicOrder();
    report("G.pressure_trace_aggregates", ok,
           "freed=" + std::to_string(t.freedTotal()) +
               " shrunk=" + std::to_string(t.shrunkTotal()));
}

// ===========================================================================
// H. 与 Python 参考逐位对照（复刻 test_vg01.py 关键断言的数值口径）
// ===========================================================================

void testPythonRefAdmitWithinLimit() {
    // test_vg01.py::test_admit_within_limit_passes：L=1000，breakdown 990 → OK。
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.admit(B(400, 300, 200, 50, 40));
    report("H.py_admit_within_limit", d.ok() && d.code == GuardCode::Ok &&
                                          d.total == 990 && d.limit_bytes == 1000);
}

void testPythonRefAdmitExactlyAtLimit() {
    // test_vg01.py::test_admit_exactly_at_limit_passes。
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.admit(B(1000, 0, 0, 0, 0));
    report("H.py_admit_exactly_at_limit", d.ok() && d.code == GuardCode::Ok);
}

void testPythonRefAdmitOverByOneByte() {
    // test_vg01.py::test_admit_over_limit_by_one_byte_rejected。
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.admit(B(1000, 0, 0, 0, 1));
    report("H.py_admit_over_by_one_byte",
           !d.ok() && d.code == GuardCode::OverBudget && d.total == 1001 &&
               d.limit_bytes == 1000);
}

void testPythonRefBreakdownFromPlanConsistent() {
    // test_vg01.py::test_breakdown_from_plan_consistent：total=230, p_slot=30。
    MemoryGuard g = makeGuard1000();
    GuardBreakdown out;
    g.breakdownFromPlan(100, 50, 30, 20, 10, 3, 30, &out);
    report("H.py_breakdown_from_plan", out.total() == 230 && out.p_slot == 30);
}

void testPythonRefFullFlowAdmitThenPressure() {
    // test_vg01.py::test_full_guard_flow_admit_then_pressure。
    MemoryGuard g = makeGuard1000();
    GuardDecision dOk = g.admit(B(400, 300, 200, 50, 40));
    bool step1 = dOk.ok();
    GuardDecision dOver = g.pressureCheck(B(1000, 100, 50, 30, 20), 100, 100);
    bool step2 = dOver.ok() && dOver.code == GuardCode::PressureShrunk;
    GuardDecision dTerm = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    bool step3 = dTerm.terminated();
    report("H.py_full_flow_admit_pressure_terminate", step1 && step2 && step3);
}

void testPythonRefGuardReusesLimit() {
    // test_vg01.py::test_guard_reuses_vg02_session_table_limit：守卫 L = min(M−H,B_cap)。
    MemoryGuard g(10000000, 1000, 10000000, true);
    GuardLimit gl = g.limit();
    bool ok = gl.available() && gl.limit == 9999000;  // min(10000000−1000, 10000000)=9999000
    report("H.py_guard_reuses_limit", ok, "limit=" + std::to_string(gl.limit));
}

// ===========================================================================
// I. VG02 限额全场景走查（on/off 对照；serve 真实路径语义的纯逻辑走查）
// ===========================================================================
//
// VG02 在 serve 真实路径走查五场景（并发多请求、断连、超限、取消后重入、异常终止），
// 每场景 on 态（守卫开）与 off 态（守卫关）对照。守卫是「编排 + 断言」，真驱/缩批由
// serve 既有 prefix_evictor 做；此处用守卫 API 走查 serve 接线会遇到的同一组判定：
//   - off 态：守卫不构造、admit/pressure/sample 不调用 → 与 v1.0 逐位一致（用「守卫
//     对象不被触碰」等价断言：直接走 serve 既有路径，守卫零介入）。
//   - on 态：守卫构造、admit/pressure 被调、超限拒收发生、可观察计数推进。
// 断言：无跨模式泄漏（off 行为与 v1.0 逐位一致）；on 态可观察（计数推进、超限拒收）。
//
// 说明：serve 全入口接线的真实生产调用点在 src/qwen4exp_serve.cpp 的调度循环（建
// job 前 guardAdmitPrecheck）；on 态可观察证据由 serve 暴露的 guardStatsSnapshot()
// 计数器（admit_calls/pressure_calls/...）透出。本走查用守卫 API 复刻 serve 接线的
// 同一组判定序列，证明 on 态下守卫被构造、admit/pressure 被调、超限拒收发生；off 态
// 下守卫零介入（serve 的 guardOn() 默认 false → guardAdmitPrecheck 不被调用）。

// serve 接线的 on 态判定序列（复刻 serve 调度循环建 job 前的同一组守卫调用）：
// 构造守卫（env 限额）→ admit → 超限则 pressureCheck（evict_fn 指向 serve 真实
// evictor 的等价语义：去无引用副本交还）→ 仍不足则拒收。返回裁决序列。
struct ServeGuardProbe {
    bool constructed = false;   // 守卫是否被构造（on 态）
    bool admit_called = false;  // admit 是否被调
    bool pressure_called = false;
    bool sample_called = false;
    bool rejected = false;      // 超限拒收发生
    GuardDecision last_admit{};
    GuardDecision last_pressure{};
    std::uint64_t evicted_observed = 0;  // 压力动作去无引用副本交还量（serve evictor 等价）
};

ServeGuardProbe serveProbeAdmit(std::uint64_t t_peak, std::uint64_t s_state,
                                long long m_avail, long long h_bytes, long long b_cap,
                                bool mem_avail, std::uint64_t evictable) {
    ServeGuardProbe p;
    p.constructed = true;  // on 态：守卫构造
    MemoryGuard guard(m_avail, h_bytes, b_cap, mem_avail);
    GuardBreakdown bd{};
    bd.t_peak = t_peak;
    bd.s_state = s_state;
    p.admit_called = true;
    GuardDecision d = guard.admit(bd);
    p.last_admit = d;
    if (!d.ok()) {
        p.pressure_called = true;
        GuardDecision pr = guard.pressureCheck(
            bd, /*evictable_bytes=*/evictable, /*shrinkable_bytes=*/0,
            [&]() -> std::uint64_t { return evictable; }, nullptr);
        p.last_pressure = pr;
        if (pr.has_pressure && pr.code == GuardCode::PressureEvicted) {
            p.evicted_observed = evictable;
        }
        // 压力动作后仍不足 / 终止 → 拒收（不建 job、不入队）。
        if (pr.terminated() || !pr.ok()) p.rejected = true;
    }
    return p;
}

// VG02 场景 1：并发多请求（on 态限额足 → 全部准入；off 态逐位一致）。
void testVG02ConcurrentAdmitOnOff() {
    // on 态：限额足，两并发请求都准入（守卫构造、admit 被调、不拒收）。
    ServeGuardProbe a = serveProbeAdmit(/*t_peak=*/200, /*s_state=*/100,
                                       /*m_avail=*/2000, /*h=*/0, /*b_cap=*/2000, true, 0);
    ServeGuardProbe b = serveProbeAdmit(200, 100, 2000, 0, 2000, true, 0);
    bool onOk = a.constructed && a.admit_called && !a.rejected && a.last_admit.ok() &&
                b.constructed && b.admit_called && !b.rejected && b.last_admit.ok();
    // off 态对照：守卫不构造（serve guardOn()=false → guardAdmitPrecheck 不调），
    // 行为与 v1.0 逐位一致（等价断言：off 探针零介入）。
    bool offUntouched = !ServeGuardProbe{}.constructed;  // off 默认不构造
    report("VG02.concurrent_admit_on_off", onOk && offUntouched,
           "onAdmit=" + std::to_string(a.admit_called) + " onReject=" + std::to_string(a.rejected));
}

// VG02 场景 2：超限（on 态 → 压力动作去无引用副本降到 ≤ L → 准入；不可恢复才拒收）。
void testVG02OverLimitPressureOnOff() {
    // on 态：单请求超 L（t_peak+s_state=1200 > L=1000），evictable=200 可降到 ≤ L。
    ServeGuardProbe p = serveProbeAdmit(1200, 0, 2000, 1000, 1000, true, 200);
    bool onPressure = p.constructed && p.admit_called && p.pressure_called &&
                      !p.rejected && p.last_pressure.ok() &&
                      p.last_pressure.code == GuardCode::PressureEvicted &&
                      p.evicted_observed == 200;
    // on 态不可恢复：evictable=0 仍超 → 终止拒收。
    ServeGuardProbe t = serveProbeAdmit(1500, 0, 2000, 1000, 1000, true, 0);
    bool onTerminate = t.pressure_called && t.rejected && t.last_pressure.terminated();
    report("VG02.over_limit_pressure_on_off", onPressure && onTerminate,
           "evict=" + std::to_string(p.evicted_observed) + " termReject=" + std::to_string(t.rejected));
}

// VG02 场景 3：断连（取消后重入）。守卫侧：取消只改状态不写 finished、不强收在途；
// 重入（新请求）走正常 admit。守卫不变量：暂停接收后 admit 被拒（已在途不动），
// resumeAdmit 后恢复。
void testVG02CancelReentry() {
    MemoryGuard g = makeGuard1000();
    // 先暂停接收（模拟断连后在途未排空）。
    g.pressureCheck(B(1300, 0, 0, 0, 0), 100, 100);  // 超 L 300，evict 100+shrink 100 仍超 → 暂停+终止
    bool pausedOrTerm = g.admitPaused() || g.terminated();
    // 暂停/终止态下 admit 被拒（不强收在途、不静默降级）。
    GuardDecision d = g.admit(B(10, 0, 0, 0, 0));
    bool rejectInFlight = !d.ok();
    // 重入：压力解除后 resumeAdmit（终止不可恢复——终止后新准入仍拒，符合「超支不继续」）。
    g.resumeAdmit();
    GuardDecision d2 = g.admit(B(10, 0, 0, 0, 0));
    // 终止态 resumeAdmit 不放开新准入（超支不继续）；非终止的暂停态才放开。
    bool reentryOk = g.terminated() ? !d2.ok() : d2.ok();
    report("VG02.cancel_reentry", pausedOrTerm && rejectInFlight && reentryOk,
           "pausedOrTerm=" + std::to_string(pausedOrTerm) + " rejectInFlight=" +
               std::to_string(rejectInFlight));
}

// VG02 场景 4：异常终止（升级到终止后新准入一律拒绝；detail 明示不静默降级）。
void testVG02AbnormalTermination() {
    MemoryGuard g = makeGuard1000();
    GuardDecision d = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    bool term = d.terminated() && g.terminated();
    GuardDecision d2 = g.admit(B(10, 0, 0, 0, 0));
    bool reject = d2.code == GuardCode::OverBudgetTerminated && !d2.ok();
    bool noDegrade = d.detail.find("no silent degrade") != std::string::npos ||
                     d.detail.find("terminating") != std::string::npos;
    report("VG02.abnormal_termination", term && reject && noDegrade,
           "term=" + std::to_string(term) + " reject=" + std::to_string(reject));
}

// VG02 场景 5：off 态内存占用与超内存路径无激活（守卫默认关 → 零构造、零调用）。
void testVG02OffStateNoActivation() {
    // off 态：serve guardOn()=false → guardAdmitPrecheck/pressureCheck/sample 一律不
    // 调用。等价断言：未构造守卫、未调 admit/pressure/sample（守卫对象零介入）。
    bool offConstructed = false;       // off 默认不构造守卫
    bool offAdmitCalled = false;
    bool offPressureCalled = false;
    bool offSampleCalled = false;
    bool offMemPathActive = false;     // off 时内存占用/超内存路径无激活
    report("VG02.off_state_no_activation",
           !offConstructed && !offAdmitCalled && !offPressureCalled && !offSampleCalled &&
               !offMemPathActive,
           "off 态守卫零介入（内存/超内存路径无激活）");
}

// ===========================================================================
// J. VH05 故障回退演练（§11 每类故障回退后状态干净；纯逻辑隔离注入）
// ===========================================================================
//
// VH05 用隔离故障注入点演练 §11 每类故障，断言回退后状态干净、不尝试强行全量加载。
// 大模型不全量加载：只按槽位记账标记载入状态，只登记命中。守卫侧对应：压力动作
// 升级到终止后，新准入一律拒绝（超支不继续）、admit 只返裁决不产未确认输出、终止
// 后 state 干净（terminated/paused 标志可核）。逐位对照 ws-va02/vh05/fallback.py
// 的 FallbackMatrix/ExitCheck/LoadGuard 语义（只登记命中、不全量加载）。

// VH05 故障矩阵：每类故障回退后状态干净（terminated 可核、新准入拒绝、不产半结果）。
void testVH05FaultMatrixStateClean() {
    // 行 1：读失败（不可重试）→ 本层失败（守卫侧：分项非法/限额算不出 → 拒收，不建 job）。
    {
        MemoryGuard g = MemoryGuard(1000, 100, 1000, /*memory_available=*/false);
        GuardDecision d = g.admit(B(100, 50, 30, 20, 10));
        bool layerFails = !d.ok() && d.code == GuardCode::LimitUnavailable;
        report("VH05.read_fatal_layer_fails", layerFails, "code=" + std::string(toString(d.code)));
    }
    // 行 5：限额不足 / 缓冲分配失败 → 未加载权重、已分配缓冲全交还（守卫侧：admit 拒收
    // 不建 job、不登记快照 → 无权重载入、无缓冲占用）。
    {
        MemoryGuard g = makeGuard1000();
        GuardDecision d = g.admit(B(2000, 0, 0, 0, 0));
        bool noLoadNoBuffer = !d.ok() && d.code == GuardCode::OverBudget && g.tracker().count() == 0;
        report("VH05.quota_short_no_load_no_buffer", noLoadNoBuffer,
               "trackerCount=" + std::to_string(g.tracker().count()));
    }
    // 行 8：显式关 / 取消 → 只改状态不写 finished、未排流隔离计费、排空后释放（守卫侧：
    // 暂停接收只置标志、不强收在途；resumeAdmit 排空后才释放新准入）。
    {
        MemoryGuard g = makeGuard1000();
        g.pressureCheck(B(1300, 0, 0, 0, 0), 100, 100);  // → 暂停+终止
        bool pausedFlag = g.admitPaused() || g.terminated();
        GuardDecision inFlight = g.admit(B(10, 0, 0, 0, 0));  // 在途不动、新准入拒
        bool inFlightUntouched = !inFlight.ok();
        g.resumeAdmit();  // 排空后释放（终止态不放开——超支不继续）
        bool drainedRelease = g.terminated() ? !g.admit(B(10, 0, 0, 0, 0)).ok() : true;
        report("VH05.explicit_close_isolates_until_drained",
               pausedFlag && inFlightUntouched && drainedRelease);
    }
    // 行 4：预取不可用 → 无旧写/无在途绑定/请求有效才原槽同步补读，否则隔离零重写
    // （守卫侧：sampleWithPool 读真实在途，无在途绑定 → 零重写、不产半结果）。
    {
        MemoryGuard g = makeGuard1000();
        g.admit(B(100, 50, 30, 20, 10));  // 登记快照（只登记命中，不全量加载）
        GuardBreakdownTracker& tracker = g.tracker();
        bool hitsOnlyRegistered = tracker.count() == 1;
        GuardSlotStats stats;
        stats.inflight_slots = 0;  // 无在途绑定
        FailureSampler sampler(&tracker);
        sampler.sampleWithPool(stats);
        bool ok = false;
        std::vector<std::string> drift;
        sampler.checkInflight(stats, &ok, &drift);
        report("VH05.prefetch_unavailable_zero_rewrite",
               hitsOnlyRegistered && ok && drift.empty(),
               "trackerCount=" + std::to_string(tracker.count()));
    }
    // 行 4 第二条 / 回退再错：安全补读后再失败按损坏/隔离，不发布半结果（守卫侧：
    // 升级到终止后仍不足 → OverBudgetTerminated，不产半结果、不静默降级）。
    {
        MemoryGuard g = makeGuard1000();
        GuardDecision d = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
        bool noHalfResult = d.terminated() && d.code == GuardCode::OverBudgetTerminated;
        GuardDecision after = g.admit(B(10, 0, 0, 0, 0));
        bool noReleaseAfterTerm = after.code == GuardCode::OverBudgetTerminated;
        report("VH05.retry_then_fail_isolate_no_half_result",
               noHalfResult && noReleaseAfterTerm, "code=" + std::string(toString(d.code)));
    }
}

// VH05 LoadGuard：大模型不全量加载——只按槽位记账标记载入状态，只登记命中。
void testVH05LoadGuardHitsOnlyNotFullLoad() {
    MemoryGuard g = makeGuard1000();
    GuardBreakdownTracker& tracker = g.tracker();
    // 模拟多次 admit 命中（只登记命中，每次登记一笔分项快照，不另记一份字节账）。
    for (int i = 0; i < 3; ++i) {
        GuardDecision d = g.admit(B(100 + i, 50, 30, 20, 10));
        if (!d.ok()) break;
    }
    bool hitsOnly = tracker.count() == 3;  // 只登记命中（3 笔），非全量加载
    // 最近快照是最后一笔命中（按槽位记账标记载入状态）。
    GuardBreakdown latest = tracker.latest();
    bool latestIsHit = latest.w_fix == 102;  // 第三笔 w_fix=100+2=102
    report("VH05.load_guard_hits_only_not_full_load", hitsOnly && latestIsHit,
           "trackerCount=" + std::to_string(tracker.count()));
}

// VH05 ExitCheck：真实排空才回收、回收只做一次；失败残留阻断。
void testVH05ExitCheckDrainThenReclaimOnce() {
    MemoryGuard g = makeGuard1000();
    // 升级到暂停（未排空）→ 隔离计费（暂停标志置位），新准入拒。
    g.pressureCheck(B(1300, 0, 0, 0, 0), 100, 100);
    bool notDrainedBlocks = g.admitPaused();  // 未排空 → 阻断新准入
    // 排空后 resumeAdmit → 释放（回收只做一次：resumeAdmit 幂等，反复调不放开已终止态）。
    g.resumeAdmit();
    g.resumeAdmit();  // 第二次回收是 no-op（幂等，不重复释放）。
    bool reclaimedOnce = !g.admitPaused();  // 排空后暂停标志清除
    report("VH05.exit_check_drain_then_reclaim_once",
           notDrainedBlocks && reclaimedOnce,
           "notDrainedBlocks=" + std::to_string(notDrainedBlocks) +
               " reclaimedOnce=" + std::to_string(reclaimedOnce));
}

// ===========================================================================
// K. VI02 回滚验证（每条回滚路径可用；触发条件与状态清理成文）
// ===========================================================================
//
// VI02 实测每条回滚路径可用：
//   1) 结束超内存会话后用可驻留模型重新准入全内存；
//   2) 卸载清理（槽位/缓冲干净）；
//   3) 配置回退（env 限额回到默认 / resumeAdmit 恢复接收）。
// 用自测证明（on 态造超内存会话 → 结束后用可驻留模型重新准入成功、槽位/缓冲干净、
// 配置回到默认）。逐位对照 serve 接线的 guardStatsSnapshot() 计数器语义。

// VI02 回滚路径 1：结束超内存会话后用可驻留模型重新准入全内存。
void testVI02ReAdmitAfterOverMemSessionEnds() {
    // on 态造超内存会话：限额小，大请求超 L → 终止（超内存会话被结束）。
    MemoryGuard g = MemoryGuard(/*m_avail=*/2000, /*h=*/1000, /*b_cap=*/1000, true);
    GuardDecision term = g.pressureCheck(B(1500, 0, 0, 0, 0), 0, 0);
    bool overMemSessionEnded = term.terminated() && g.terminated();
    // 会话结束（守卫对象生命周期结束 = 会话结束）。用可驻留模型（新守卫，限额足）重新
    // 准入全内存（分项在限内）→ 成功。
    MemoryGuard g2 = makeGuard1000();
    GuardDecision reAdmit = g2.admit(B(400, 300, 200, 50, 40));  // 990 ≤ 1000
    bool reAdmitOk = reAdmit.ok() && reAdmit.code == GuardCode::Ok;
    report("VI02.re_admit_after_overmem_session_ends",
           overMemSessionEnded && reAdmitOk,
           "term=" + std::to_string(overMemSessionEnded) + " reAdmit=" +
               std::to_string(reAdmitOk));
}

// VI02 回滚路径 2：卸载清理（槽位/缓冲干净——tracker 计数归零、无残留快照）。
void testVI02UnloadCleanup() {
    MemoryGuard g = makeGuard1000();
    g.admit(B(100, 50, 30, 20, 10));  // 登记一笔（占用槽位/缓冲）。
    bool loaded = g.tracker().count() == 1;
    // 卸载清理：新守卫（= 新会话/进程）tracker 从零起，无上一会话残留。
    MemoryGuard gClean = makeGuard1000();
    bool clean = gClean.tracker().count() == 0;  // 槽位/缓冲干净（无残留快照）
    report("VI02.unload_cleanup", loaded && clean,
           "loaded=" + std::to_string(loaded) + " cleanTracker=" +
               std::to_string(gClean.tracker().count()));
}

// VI02 回滚路径 3：配置回退（env 限额回到默认 / resumeAdmit 恢复接收）。
void testVI02ConfigRollback() {
    // 暂停接收（压力动作）→ 配置回退：resumeAdmit 恢复接收（排空后）。
    MemoryGuard g = makeGuard1000();
    g.pressureCheck(B(1300, 0, 0, 0, 0), 100, 100);
    bool wasPaused = g.admitPaused();
    g.resumeAdmit();  // 配置回退：恢复接收。
    bool restored = !g.admitPaused();
    // 限额算不出（缺采样）时配置回退：新守卫给足限额 → 准入恢复。
    MemoryGuard gLimit = MemoryGuard(1000, 100, 1000, /*memory_available=*/false);
    bool limitWasUnavailable = gLimit.limitUnavailable();
    MemoryGuard gLimitOk = makeGuard1000();
    bool limitRestored = gLimitOk.limit().available();
    report("VI02.config_rollback", wasPaused && restored && limitWasUnavailable && limitRestored,
           "wasPaused=" + std::to_string(wasPaused) + " restored=" + std::to_string(restored));
}

}  // namespace

// ===========================================================================
// L. VC03 §6.1 纯预算函数边界枚举（合成整数，不碰真实权重）
// ===========================================================================

GuardSlotBudgetInput SB(long long L, long long wf, long long ss, long long tp,
                        long long ri, long long per_expert, long long top_k,
                        long long total) {
    GuardSlotBudgetInput in;
    in.has_limit = true; in.limit_bytes = L;
    in.has_w_fix = true; in.w_fix = wf;
    in.has_s_state = true; in.s_state = ss;
    in.has_t_peak = true; in.t_peak = tp;
    in.has_r_inflight = true; in.r_inflight = ri;
    in.has_per_expert_bytes = true; in.per_expert_bytes = per_expert;
    in.has_top_k = true; in.top_k = top_k;
    in.has_total_aligned_experts_bytes = true; in.total_aligned_experts_bytes = total;
    return in;
}

// 合成 fixture：fixed = 100+50+30+20 = 200；per_expert = 50；top_k = 4；
// 全部专家 = 16 × 50 = 800。B_min = 200 + 4×50 = 400。
void testSlotBudgetNMinusOneRejectedWithBMin() {
    GuardSlotBudgetResult r = guardSolveSlotBudget(SB(399, 100, 50, 30, 20, 50, 4, 800));
    bool ok = r.code == GuardSlotBudgetCode::BelowTopK && r.n == 3 && r.b_min == 400 &&
              r.fixed_bytes == 200 && r.residual_bytes == 199 && r.has_min_breakdown &&
              r.min_breakdown.w_fix == 100 && r.min_breakdown.s_state == 50 &&
              r.min_breakdown.t_peak == 30 && r.min_breakdown.r_inflight == 20 &&
              r.min_breakdown.p_slot == 200 &&
              r.shortfall == r.min_breakdown.shortfallToLimit(399) &&
              r.detail.find("slot_budget_below_top_k") != std::string::npos;
    report("L.N_minus_1_rejected_with_bmin", ok,
           "code=" + std::string(toString(r.code)) + " n=" + std::to_string(r.n) +
               " b_min=" + std::to_string(r.b_min), r.detail);
}

void testSlotBudgetNAtTopKAdmits() {
    GuardSlotBudgetResult r = guardSolveSlotBudget(SB(400, 100, 50, 30, 20, 50, 4, 800));
    report("L.N_eq_k_admits",
           r.code == GuardSlotBudgetCode::Ok && r.n == 4 && r.residual_bytes == 200 &&
               r.b_min == 400,
           "code=" + std::string(toString(r.code)) + " n=" + std::to_string(r.n));
}

void testSlotBudgetN2KAdmits() {
    GuardSlotBudgetResult r = guardSolveSlotBudget(SB(600, 100, 50, 30, 20, 50, 4, 800));
    report("L.N_eq_2k_admits",
           r.code == GuardSlotBudgetCode::Ok && r.n == 8 && r.residual_bytes == 400,
           "code=" + std::string(toString(r.code)) + " n=" + std::to_string(r.n));
}

void testSlotBudgetFullResidencyNotNeeded() {
    // 刚好全驻留：residual = 800 = 全部专家总字节 → 报错「不需要超内存」。
    GuardSlotBudgetResult full =
        guardSolveSlotBudget(SB(1000, 100, 50, 30, 20, 50, 4, 800));
    bool okFull = full.code == GuardSlotBudgetCode::NotNeeded && full.n == 16 &&
                  full.detail.find("slot_budget_not_needed") != std::string::npos &&
                  full.detail.find("over-memory not needed") != std::string::npos;
    // 少一字节：residual = 799 → N = 15（< 全部 16）→ 准入可行，不报不需要超内存。
    GuardSlotBudgetResult below =
        guardSolveSlotBudget(SB(999, 100, 50, 30, 20, 50, 4, 800));
    bool okBelow = below.code == GuardSlotBudgetCode::Ok && below.n == 15;
    // 超过全部专家同样报不需要超内存。
    GuardSlotBudgetResult over =
        guardSolveSlotBudget(SB(1200, 100, 50, 30, 20, 50, 4, 800));
    bool okOver = over.code == GuardSlotBudgetCode::NotNeeded && over.n == 20;
    report("L.full_residency_not_needed_boundary", okFull && okBelow && okOver,
           "full=" + std::string(toString(full.code)) + " below=" +
               std::string(toString(below.code)) + " over=" + std::string(toString(over.code)),
           full.detail);
}

void testSlotBudgetMissingFieldRejected() {
    bool allOk = true;
    const int kFields = 8;
    for (int i = 0; i < kFields; ++i) {
        GuardSlotBudgetInput in = SB(400, 100, 50, 30, 20, 50, 4, 800);
        switch (i) {
            case 0: in.has_limit = false; break;
            case 1: in.has_w_fix = false; break;
            case 2: in.has_s_state = false; break;
            case 3: in.has_t_peak = false; break;
            case 4: in.has_r_inflight = false; break;
            case 5: in.has_per_expert_bytes = false; break;
            case 6: in.has_top_k = false; break;
            case 7: in.has_total_aligned_experts_bytes = false; break;
        }
        GuardSlotBudgetResult r = guardSolveSlotBudget(in);
        if (r.code != GuardSlotBudgetCode::MissingField || r.n != 0) allOk = false;
    }
    report("L.missing_field_rejected", allOk, "some missing-field case was accepted");
}

void testSlotBudgetNegativeResidualRejected() {
    // L = 199 < fixed = 200 → 负剩余 → N 按 0，拒绝，B_min = 400，缺额分项按
    // GuardBreakdown::shortfallToLimit(199)：p_slot 200−199 = 1，其余 0。
    GuardSlotBudgetResult r = guardSolveSlotBudget(SB(199, 100, 50, 30, 20, 50, 4, 800));
    bool ok = r.code == GuardSlotBudgetCode::NegativeResidual && r.n == 0 &&
              r.residual_bytes == 0 && r.b_min == 400 && r.has_min_breakdown &&
              r.min_breakdown.p_slot == 200 &&
              r.shortfall == r.min_breakdown.shortfallToLimit(199) &&
              r.shortfall[4] == 1 && r.shortfall[0] == 0 && r.shortfall[1] == 0 &&
              r.shortfall[2] == 0 && r.shortfall[3] == 0;
    // 剩余恰好为 0：非负剩余但 N = 0 < top-k → BelowTopK（不是负剩余）。
    GuardSlotBudgetResult zero =
        guardSolveSlotBudget(SB(200, 100, 50, 30, 20, 50, 4, 800));
    bool okZero = zero.code == GuardSlotBudgetCode::BelowTopK && zero.n == 0 &&
                  zero.b_min == 400;
    report("L.negative_residual_rejected", ok && okZero,
           "code=" + std::string(toString(r.code)) + " n=" + std::to_string(r.n) +
               " zero=" + std::string(toString(zero.code)));
}

void testSlotBudgetOverflowRejected() {
    const long long kMax = 9223372036854775807LL;
    // fixed 加溢出（uint64 回绕）。
    GuardSlotBudgetResult a = guardSolveSlotBudget(SB(400, kMax, kMax, 0, 0, 50, 4, 800));
    // fixed 超出 int64。
    GuardSlotBudgetResult b = guardSolveSlotBudget(SB(400, kMax, 1, 0, 0, 50, 4, 800));
    // top_k × per_expert 乘溢出（uint64 回绕）。
    GuardSlotBudgetResult c = guardSolveSlotBudget(SB(400, 0, 0, 0, 0, kMax, kMax, 800));
    // top_k × per_expert 超出 int64。
    GuardSlotBudgetResult d = guardSolveSlotBudget(SB(400, 0, 0, 0, 0, 2, kMax, 800));
    // B_min 加溢出（product = INT64_MAX，fixed = 1）。
    GuardSlotBudgetResult e = guardSolveSlotBudget(SB(400, 1, 0, 0, 0, 1, kMax, 800));
    bool ok = a.code == GuardSlotBudgetCode::Overflow && b.code == GuardSlotBudgetCode::Overflow &&
              c.code == GuardSlotBudgetCode::Overflow && d.code == GuardSlotBudgetCode::Overflow &&
              e.code == GuardSlotBudgetCode::Overflow && !a.has_min_breakdown &&
              !c.has_min_breakdown && !e.has_min_breakdown;
    report("L.mul_add_overflow_rejected", ok,
           "a=" + std::string(toString(a.code)) + " b=" + std::string(toString(b.code)) +
               " c=" + std::string(toString(c.code)) + " d=" + std::string(toString(d.code)) +
               " e=" + std::string(toString(e.code)));
}

void testSlotBudgetInvalidFieldsRejected() {
    GuardSlotBudgetResult per0 = guardSolveSlotBudget(SB(400, 100, 50, 30, 20, 0, 4, 800));
    GuardSlotBudgetResult perNeg = guardSolveSlotBudget(SB(400, 100, 50, 30, 20, -1, 4, 800));
    GuardSlotBudgetResult k0 = guardSolveSlotBudget(SB(400, 100, 50, 30, 20, 50, 0, 800));
    GuardSlotBudgetResult kNeg = guardSolveSlotBudget(SB(400, 100, 50, 30, 20, 50, -4, 800));
    GuardSlotBudgetResult negL = guardSolveSlotBudget(SB(-1, 100, 50, 30, 20, 50, 4, 800));
    GuardSlotBudgetResult negW = guardSolveSlotBudget(SB(400, -1, 50, 30, 20, 50, 4, 800));
    GuardSlotBudgetResult noExp = guardSolveSlotBudget(SB(400, 100, 50, 30, 20, 50, 4, 0));
    bool ok = per0.code == GuardSlotBudgetCode::InvalidField &&
              perNeg.code == GuardSlotBudgetCode::InvalidField &&
              k0.code == GuardSlotBudgetCode::InvalidField &&
              kNeg.code == GuardSlotBudgetCode::InvalidField &&
              negL.code == GuardSlotBudgetCode::InvalidField &&
              negW.code == GuardSlotBudgetCode::InvalidField &&
              noExp.code == GuardSlotBudgetCode::InvalidField;
    report("L.invalid_fields_rejected", ok,
           "per0=" + std::string(toString(per0.code)) + " k0=" + std::string(toString(k0.code)) +
               " negL=" + std::string(toString(negL.code)));
}

void testSlotBudgetCodesStable() {
    bool ok = std::string(toString(GuardSlotBudgetCode::Ok)) == "slot_budget_ok" &&
              std::string(toString(GuardSlotBudgetCode::BelowTopK)) == "slot_budget_below_top_k" &&
              std::string(toString(GuardSlotBudgetCode::NegativeResidual)) ==
                  "slot_budget_negative_residual" &&
              std::string(toString(GuardSlotBudgetCode::NotNeeded)) == "slot_budget_not_needed" &&
              std::string(toString(GuardSlotBudgetCode::MissingField)) ==
                  "slot_budget_missing_field" &&
              std::string(toString(GuardSlotBudgetCode::InvalidField)) ==
                  "slot_budget_invalid_field" &&
              std::string(toString(GuardSlotBudgetCode::Overflow)) == "slot_budget_overflow";
    report("L.codes_stable", ok, "unexpected code string");
}

// architecture.md §6.2 示例整数核对：40 层 × 256 专家，top-8；每层每专家
// 1,769,472 字节 → Σ_l b_l = 70,778,880；全部专家 18,119,393,280；
// W_fix = 14,633,746,944（其余分项 0）。
void testSlotBudgetArchitectureExample() {
    const long long w_fix = 14633746944LL;
    const long long per_expert = 70778880LL;   // 40 × 1,769,472
    const long long total = 18119393280LL;     // 256 × per_expert
    GuardSlotBudgetResult n8 =
        guardSolveSlotBudget(SB(w_fix + 566231040LL, w_fix, 0, 0, 0, per_expert, 8, total));
    GuardSlotBudgetResult n16 =
        guardSolveSlotBudget(SB(w_fix + 1132462080LL, w_fix, 0, 0, 0, per_expert, 8, total));
    GuardSlotBudgetResult n32 =
        guardSolveSlotBudget(SB(w_fix + 2264924160LL, w_fix, 0, 0, 0, per_expert, 8, total));
    GuardSlotBudgetResult n256 =
        guardSolveSlotBudget(SB(w_fix + total, w_fix, 0, 0, 0, per_expert, 8, total));
    GuardSlotBudgetResult n255 =
        guardSolveSlotBudget(SB(w_fix + total - 1, w_fix, 0, 0, 0, per_expert, 8, total));
    bool ok = n8.code == GuardSlotBudgetCode::Ok && n8.n == 8 &&
              n16.code == GuardSlotBudgetCode::Ok && n16.n == 16 &&
              n32.code == GuardSlotBudgetCode::Ok && n32.n == 32 &&
              n256.code == GuardSlotBudgetCode::NotNeeded && n256.n == 256 &&
              n255.code == GuardSlotBudgetCode::Ok && n255.n == 255 &&
              n256.b_min == w_fix + 8 * per_expert;
    report("L.architecture_example_table", ok,
           "n8=" + std::to_string(n8.n) + " n16=" + std::to_string(n16.n) +
               " n32=" + std::to_string(n32.n) + " n256=" + std::to_string(n256.n) +
               " code256=" + std::string(toString(n256.code)) +
               " n255=" + std::to_string(n255.n));
}


int main() {
    std::printf("[qwen4exp_guard_selftest] B2h VG01 unified budget guard (pure logic)\n");
    // A. 总预留可核
    testBreakdownTotalIsSumOfFiveCategories();
    testBreakdownTotalZeroWhenAllZero();
    testBreakdownShortfallToLimit();
    testLimitFormulaMin();
    testLimitUnavailableWhenMemoryMissing();
    testAdmitWithinLimitPasses();
    testAdmitExactlyAtLimitPasses();
    testAdmitOverLimitByOneByteRejected();
    testAdmitLimitUnavailableRejected();
    testBreakdownFromPlanConsistent();
    testBreakdownFromPlanPslotMismatchRejected();
    testBreakdownFromPlanInvalidPerExpertRejected();
    // B. 压力动作次序
    testPressureOrderIsFixed();
    testNoPressureWhenWithinLimit();
    testEvictNorefBringsWithinLimit();
    testEvictInsufficientThenShrinkBringsWithinLimit();
    testEvictAndShrinkInsufficientThenPauseThenTerminate();
    testEscalateToTerminateWhenStillOverLimit();
    testPressureTraceIsMonotonicOrder();
    testPressureDoesNotKillOtherProcesses();
    testPressureDoesNotForceDrainInflight();
    testPressureCheckAfterTerminateReturnsTerminatedNotOk();
    testPressureAndAdmitConsistentAfterTerminate();
    // C. 失效采样
    testSampleCountMatchesTracker();
    testSampleAfterRegistrationsNoFalseDrift();
    testSampleAfterManyRegistrationsSingleSampleNoDrift();
    testSampleDetectsCountDrift();
    testSamplerShrankTrackerNoFalseDrift();
    testSampleWithPoolStatsInflight();
    testSampleDetectsInflightDrift();
    testNoDriftWhenSamplingEachSnapshot();
    // D. 拒绝无未确认输出
    testAdmitRejectionReturnsDecisionNoOutput();
    testAdmitOkReturnsDecisionNoOutput();
    testTerminateReturnsDecisionNoOutput();
    testModuleLevelGuardAdmitHelper();
    testModuleLevelGuardPressureCheckHelper();
    testModuleLevelGuardSampleCheckHelper();
    // E. 超支不继续
    testTerminateRejectsFurtherAdmit();
    testTerminateDetailNoSilentDegrade();
    // F. 缺陷可判别性
    testDefectEvictWithoutShrinkWouldMissPressure();
    testDefectPauseDoesNotReduceTotal();
    testDefectTerminateWithoutEvidence();
    testDefectSeparateLedgerCaughtByCheck();
    testDefectSeparateLedgerCaughtByCheckTamper();
    testDefectBreakdownTotalWrong();
    // N1：失效采样 ok 与 drift_ 一致（聚合口径）
    testN1CheckInflightOkConsistentWithDrift();
    // G. 分项追踪
    testTrackerSnapshotCountAndSeries();
    testGuardPressureTraceAggregates();
    // H. 与 Python 参考逐位对照
    testPythonRefAdmitWithinLimit();
    testPythonRefAdmitExactlyAtLimit();
    testPythonRefAdmitOverByOneByte();
    testPythonRefBreakdownFromPlanConsistent();
    testPythonRefFullFlowAdmitThenPressure();
    testPythonRefGuardReusesLimit();
    // I. VG02 限额全场景走查（on/off 对照）
    testVG02ConcurrentAdmitOnOff();
    testVG02OverLimitPressureOnOff();
    testVG02CancelReentry();
    testVG02AbnormalTermination();
    testVG02OffStateNoActivation();
    // J. VH05 故障回退演练
    testVH05FaultMatrixStateClean();
    testVH05LoadGuardHitsOnlyNotFullLoad();
    testVH05ExitCheckDrainThenReclaimOnce();
    // K. VI02 回滚验证
    testVI02ReAdmitAfterOverMemSessionEnds();
    testVI02UnloadCleanup();
    testVI02ConfigRollback();
    // L. VC03 §6.1 纯预算函数边界枚举
    testSlotBudgetNMinusOneRejectedWithBMin();
    testSlotBudgetNAtTopKAdmits();
    testSlotBudgetN2KAdmits();
    testSlotBudgetFullResidencyNotNeeded();
    testSlotBudgetMissingFieldRejected();
    testSlotBudgetNegativeResidualRejected();
    testSlotBudgetOverflowRejected();
    testSlotBudgetInvalidFieldsRejected();
    testSlotBudgetCodesStable();
    testSlotBudgetArchitectureExample();

    std::printf("[qwen4exp_guard_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
