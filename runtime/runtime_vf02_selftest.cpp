// VF02 异步预取有界队列 + 原槽补读判据自测（B2f）。把已 ACCEPTED 的 Python 候选
// vf02（vf02/ve02_prefetch/prefetch.py，逐位对照用）的纯逻辑裁决，落到 v1 原生
// C++ 的 rt::PrefetchController + runtime/prefetch.cpp，做确定性、无 GPU 计时依赖
// 的轻量正确性测试。
//
// 落点（写界）：runtime/runtime_vf02_selftest.cpp（新文件，不与别卡冲突）。
// 默认关 QWEN4EXP_VF02_PREFETCH 用例内 setenv 开启；off 默认路径逐位不变用例
// 单独 unsetenv 验证。用合成事件（PrefetchReadEvent）与注入时钟（submitWithWatchdog）
// 驱动纯逻辑状态转移，与 Python 参考逐位对照——队满/撤销未领取/读线程退出隔离/
// 补读准入/真实排空回收/迟到写只清一次各阶段按注入事件核对可观察裁决。不跑真机
// 计时/压测，单例远在预算内。
//
// 断言口径：不断言 message 文本（N25）；裁决按 code/stage/kind 逐条核对，对齐
// Python test_ve02_prefetch.py 的 check_* 函数。
#include "queue.hpp"
#include "qwen4exp_prefetch.hpp"  // engine::vf02Guard* 守卫（真实调用点）

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::PrefetchCode;
using rt::PrefetchController;
using rt::PrefetchDecision;
using rt::PrefetchEvent;
using rt::PrefetchEventKind;
using rt::PrefetchReadEvent;
using rt::PrefetchRequest;
using rt::PrefetchState;
using rt::RereadAssessment;
using rt::RereadContext;
using rt::RereadVerdict;
using rt::Status;
using rt::VESlot;
using rt::veAssessReread;
using rt::veDrainReady;

// ---- 断言小工具（与 runtime_vd03_selftest 同口径）--------------------

int g_failures = 0;
int g_ran = 0;

bool check(bool cond, const char* what, std::string& failure) {
    if (cond) return true;
    failure = what;
    return false;
}

bool checkStatus(const Status& s, Status::Code code, const char* stage, const char* what,
                 std::string& failure) {
    if (s.code != code) {
        failure = std::string(what) + ": expected code=" + std::to_string(static_cast<int>(code)) +
                  " got=" + std::to_string(static_cast<int>(s.code));
        return false;
    }
    if (code != Status::Code::Ok && stage != nullptr && s.stage != stage) {
        failure = std::string(what) + ": expected stage=" + stage + " got=" + s.stage;
        return false;
    }
    return true;
}

// 重载：PrefetchDecision（比 d.code + d.stage）。
bool checkStatus(const rt::PrefetchDecision& d, Status::Code code, const char* stage,
                 const char* what, std::string& failure) {
    return checkStatus(d.code, code, stage, what, failure);
}

// 比对 PrefetchDecision 的 Status::Code + stage（本层所有非 Ok 裁决都带
// Internal/NotFound/Timeout/InvalidArgument/Cancelled，按 Status::Code 比对）。
bool checkDecision(const PrefetchDecision& d, Status::Code code, const char* stage,
                   const char* what, std::string& failure) {
    return checkStatus(d.code, code, stage, what, failure);
}

// ---- 共享上下文 -------------------------------------------------------

// 合成槽位（VE01 VESlot 的最小子集：只填 load + inflight，供补读判据用）。
// 槽位身份 (layer, slot_index) 与 VESlot 一致。
VESlot makeSlot(int layer, int slot_index, VESlot::Load load,
                std::vector<std::uint64_t> inflight = {}) {
    VESlot s;
    s.layer = layer;
    s.slot_index = slot_index;
    s.load = load;
    s.inflight = std::move(inflight);
    return s;
}

// 合成请求（request_id/layer/expert/slot_index）。
PrefetchRequest makeRequest(std::uint64_t rid, int layer, int expert, int slot_index) {
    PrefetchRequest r;
    r.request_id = rid;
    r.layer = layer;
    r.expert = expert;
    r.slot_index = slot_index;
    return r;
}

// ===========================================================================
// 1. 有界队列：队满拒绝、多一字节也拒（VF02 项①「队满」/ Python check_queue_full_reject）
// ===========================================================================

bool testQueueFullRejectsExtraByte(std::string& failure) {
    // capacity=2：投 3 条，前 2 条入队、第 3 条 QueueFull（不入队、pending 停在 2）。
    PrefetchController c(2);
    std::vector<std::uint64_t> ids = {1, 2, 3};
    std::uint64_t enqueued = 0, rejected = 0;
    for (std::uint64_t rid : ids) {
        PrefetchDecision d = c.submit(makeRequest(rid, 0, static_cast<int>(rid), 0));
        if (d.code.code == Status::Code::Ok) {
            ++enqueued;
        } else {
            ++rejected;
            // 队满 → Internal（本层把 QueueFull 编成 Internal + 语义 message）。
            if (!checkStatus(d, Status::Code::Internal, rt::kStagePrefetchEnqueue,
                             "queue full code", failure)) {
                return false;
            }
        }
    }
    if (!check(enqueued == 2, "two enqueued", failure)) return false;
    if (!check(rejected == 1, "one rejected", failure)) return false;
    if (!check(c.pendingCount() == 2, "pending stays at capacity", failure)) return false;
    if (!check(c.inflightCount() == 0, "no inflight", failure)) return false;
    return true;
}

bool testQueueFullRejectsExactlyOneOver(std::string& failure) {
    // capacity=1：投 2 条，第 2 条必拒（多一字节也拒）。
    PrefetchController c(1);
    PrefetchDecision d1 = c.submit(makeRequest(1, 0, 1, 0));
    PrefetchDecision d2 = c.submit(makeRequest(2, 0, 2, 0));
    if (!checkStatus(d1, Status::Code::Ok, rt::kStagePrefetchEnqueue, "first enqueued",
                     failure)) {
        return false;
    }
    if (!checkStatus(d2, Status::Code::Internal, rt::kStagePrefetchEnqueue, "second rejected",
                     failure)) {
        return false;
    }
    if (!check(c.pendingCount() == 1, "pending stays at 1", failure)) return false;
    return true;
}

// ===========================================================================
// 2. 撤销与排空：撤销只作用未领取、已领取 CANNOT_CANCEL_INFLIGHT 不改状态
//    （VF02 项①「撤销未领取旧请求或等旧读真实返回」/ Python check_cancel_unclaimed_only）
// ===========================================================================

bool testCancelUnclaimedOnly(std::string& failure) {
    // 入队 r1/r2；领取 r1（在途）后撤销 r1 → 不能撤销（NotClaimed，状态不变）；
    // 撤销 r2（未领取）→ 成功（Ok，状态 Cancelled、移出队）。
    PrefetchController c(4);
    c.submit(makeRequest(1, 0, 0, 0));
    c.submit(makeRequest(2, 0, 1, 1));
    std::uint64_t claimed = c.readerClaim();  // 领取 r1（队头）
    if (!check(claimed == 1, "claim returns r1", failure)) return false;
    PrefetchDecision cancelInflight = c.cancel(1);  // 撤销在途 r1
    PrefetchDecision cancelUnclaimed = c.cancel(2);  // 撤销未领取 r2
    // r1 仍可在 inflight 查到且仍 Reading。
    if (!check(c.inflightCount() == 1, "r1 still inflight", failure)) return false;
    if (!check(c.inflightIds()[0] == 1, "r1 is the inflight one", failure)) return false;
    PrefetchState st1 = PrefetchState::Queued;
    if (!check(c.requestState(1, &st1), "r1 state readable", failure)) return false;
    if (!check(st1 == PrefetchState::Reading, "r1 still Reading", failure)) return false;
    // r2 不在 pending。
    if (!check(c.pendingCount() == 0, "r2 removed from pending", failure)) return false;
    PrefetchState st2 = PrefetchState::Queued;
    if (!check(c.requestState(2, &st2), "r2 state readable", failure)) return false;
    if (!check(st2 == PrefetchState::Cancelled, "r2 Cancelled", failure)) return false;
    // 在途撤销 → Cancelled（本层把 CANNOT_CANCEL_INFLIGHT 编成 Cancelled + 语义 message）。
    if (!checkStatus(cancelInflight.code, Status::Code::Cancelled, rt::kStagePrefetchCancel,
                     "cancel inflight code", failure)) {
        return false;
    }
    // 未领取撤销 → Ok。
    if (!checkStatus(cancelUnclaimed.code, Status::Code::Ok, rt::kStagePrefetchCancel,
                     "cancel unclaimed code", failure)) {
        return false;
    }
    return true;
}

bool testCancelUnknownRequestNotFound(std::string& failure) {
    PrefetchController c(4);
    PrefetchDecision d = c.cancel(99);
    if (!checkStatus(d.code, Status::Code::NotFound, rt::kStagePrefetchCancel, "unknown cancel",
                     failure)) {
        return false;
    }
    return true;
}

bool testCancelIdempotentAlreadyCancelled(std::string& failure) {
    // 未领取撤销后再次撤销 → 幂等（AlreadyCancelled，不计第二次 Cancel）。
    PrefetchController c(4);
    c.submit(makeRequest(1, 0, 0, 0));
    PrefetchDecision first = c.cancel(1);
    PrefetchDecision second = c.cancel(1);
    if (!checkStatus(first.code, Status::Code::Ok, rt::kStagePrefetchCancel, "first cancel",
                     failure)) {
        return false;
    }
    // 第二次撤销：已取消 → AlreadyCancelled（Python: ALREADY_CANCELLED，幂等不计）。
    if (!checkStatus(second.code, Status::Code::Cancelled, rt::kStagePrefetchCancel,
                     "second cancel", failure)) {
        return false;
    }
    // 计数：cancelled == 1（不计第二次）。
    if (!check(c.stats().cancelled == 1, "cancelled counted once", failure)) return false;
    return true;
}

// ===========================================================================
// 3. 读线程退出隔离未处理请求、零重写（VF02 项①「读线程退出」/ Python
//    check_reader_exit_isolate）
// ===========================================================================

bool testReaderExitOrphansPending(std::string& failure) {
    // 入队两条，读线程退出：两条 Orphaned（隔离），pending 清空；已领取的在途
    // 读不被当完成（inflight 保留）。
    PrefetchController c(4);
    c.submit(makeRequest(1, 0, 0, 0));
    c.submit(makeRequest(2, 0, 1, 1));
    PrefetchDecision exitDec = c.readerExit();
    if (!checkStatus(exitDec.code, Status::Code::Ok, rt::kStagePrefetchRead, "reader exit",
                     failure)) {
        return false;
    }
    PrefetchState st1 = PrefetchState::Queued, st2 = PrefetchState::Queued;
    if (!check(c.requestState(1, &st1), "r1 state", failure)) return false;
    if (!check(c.requestState(2, &st2), "r2 state", failure)) return false;
    if (!check(st1 == PrefetchState::Orphaned, "r1 Orphaned", failure)) return false;
    if (!check(st2 == PrefetchState::Orphaned, "r2 Orphaned", failure)) return false;
    if (!check(c.pendingCount() == 0, "pending cleared", failure)) return false;
    if (!check(c.readerExited(), "reader_exited flag", failure)) return false;
    return true;
}

bool testReaderExitKeepsInflight(std::string& failure) {
    // 入队两条，领取 r1（在途），读线程退出：r1 仍在 inflight（在途读未被错误清掉），
    // r2 Orphaned。
    PrefetchController c(4);
    c.submit(makeRequest(1, 0, 0, 0));
    c.submit(makeRequest(2, 0, 1, 1));
    c.readerClaim();  // 领取 r1
    PrefetchDecision exitDec = c.readerExit();
    if (!checkStatus(exitDec.code, Status::Code::Ok, rt::kStagePrefetchRead, "reader exit",
                     failure)) {
        return false;
    }
    if (!check(c.inflightCount() == 1, "r1 still inflight after exit", failure)) return false;
    if (!check(c.inflightIds()[0] == 1, "r1 is the inflight one", failure)) return false;
    PrefetchState st2 = PrefetchState::Queued;
    if (!check(c.requestState(2, &st2), "r2 state", failure)) return false;
    if (!check(st2 == PrefetchState::Orphaned, "r2 Orphaned", failure)) return false;
    return true;
}

// ===========================================================================
// 4. 原槽补读判据：损坏优先（VF02 项①「损坏不掩盖」/ Python check_corrupt_not_reread）
// ===========================================================================

bool testCorruptNotReread(std::string& failure) {
    // 目标槽 FAILED → 裁决 CorruptNotReread（不掩盖，不补读不重试）。
    VESlot slot = makeSlot(0, 0, VESlot::Load::Failed);
    RereadContext ctx;
    ctx.slot = &slot;
    ctx.request_valid = true;
    RereadAssessment a = veAssessReread(ctx);
    if (!check(a.verdict == RereadVerdict::CorruptNotReread, "verdict CorruptNotReread",
               failure)) {
        return false;
    }
    if (!check(a.code == PrefetchCode::CorruptNotReread, "code CorruptNotReread", failure)) {
        return false;
    }
    return true;
}

bool testCorruptTakesPriorityOverRequestInvalid(std::string& failure) {
    // 槽 FAILED ∧ request_valid=false → 仍 CorruptNotReread（损坏优先于请求失效）。
    VESlot slot = makeSlot(0, 0, VESlot::Load::Failed);
    RereadContext ctx;
    ctx.slot = &slot;
    ctx.request_valid = false;
    RereadAssessment a = veAssessReread(ctx);
    if (!check(a.verdict == RereadVerdict::CorruptNotReread, "corrupt beats request-invalid",
               failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 5. 原槽补读判据：请求失效（VF02 项① / Python assess_and_reread）
// ===========================================================================

bool testRequestInvalidNoReread(std::string& failure) {
    VESlot slot = makeSlot(0, 0, VESlot::Load::Ready);
    RereadContext ctx;
    ctx.slot = &slot;
    ctx.request_valid = false;
    RereadAssessment a = veAssessReread(ctx);
    if (!check(a.verdict == RereadVerdict::RequestInvalid, "verdict RequestInvalid",
               failure)) {
        return false;
    }
    if (!check(a.code == PrefetchCode::RequestInvalid, "code RequestInvalid", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 6. 原槽补读判据：旧读未停 / 在途绑定 / 归属不明（VF02 项①「旧读未停隔离计费零重写」）
// ===========================================================================

bool testInFlightWriterIsolates(std::string& failure) {
    VESlot slot = makeSlot(0, 0, VESlot::Load::Ready);
    int dummy = 0;
    RereadContext ctx;
    ctx.slot = &slot;
    ctx.request_valid = true;
    ctx.in_flight_writer = &dummy;  // 旧读未停
    RereadAssessment a = veAssessReread(ctx);
    if (!check(a.verdict == RereadVerdict::IsolateAndBill, "verdict IsolateAndBill",
               failure)) {
        return false;
    }
    if (!check(a.code == PrefetchCode::IsolateAndBill, "code IsolateAndBill", failure)) {
        return false;
    }
    return true;
}

bool testSlotInflightBoundIsolates(std::string& failure) {
    VESlot slot = makeSlot(0, 0, VESlot::Load::Ready, {42});  // 有在途批次绑定
    RereadContext ctx;
    ctx.slot = &slot;
    ctx.request_valid = true;
    RereadAssessment a = veAssessReread(ctx);
    if (!check(a.verdict == RereadVerdict::IsolateAndBill, "verdict IsolateAndBill",
               failure)) {
        return false;
    }
    if (!check(a.code == PrefetchCode::SlotInflightBound, "code SlotInflightBound",
               failure)) {
        return false;
    }
    return true;
}

bool testUnknownSlotIsolates(std::string& failure) {
    RereadContext ctx;
    ctx.slot = nullptr;  // 归属不明
    ctx.request_valid = true;
    RereadAssessment a = veAssessReread(ctx);
    if (!check(a.verdict == RereadVerdict::IsolateAndBill, "verdict IsolateAndBill",
               failure)) {
        return false;
    }
    if (!check(a.code == PrefetchCode::IsolateAndBill, "code IsolateAndBill", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 7. 原槽补读判据：三条件全满足 → 安全补读，与同步一致且有原因（VF02 项①
//    「安全补读与同步一致且有原因」/ Python check_safe_reread_matches_sync）
// ===========================================================================

bool testSafeRereadMatchesSync(std::string& failure) {
    VESlot slot = makeSlot(0, 0, VESlot::Load::Ready);
    RereadContext ctx;
    ctx.slot = &slot;
    ctx.request_valid = true;
    RereadAssessment a = veAssessReread(ctx);
    if (!check(a.verdict == RereadVerdict::SafeReread, "verdict SafeReread", failure)) {
        return false;
    }
    if (!check(a.code == PrefetchCode::SafeReread, "code SafeReread", failure)) {
        return false;
    }
    // 原因含「no in-flight」（对齐 Python 的 "no in-flight" 子串断言）。
    if (!check(a.detail.find("no in-flight") != std::string::npos,
               "detail mentions no in-flight", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 8. 真实排空才回收（VF02 项①「真实排空才回收」/ Python check_real_drain_reclaims）
// ===========================================================================

bool testRealDrainReclaims(std::string& failure) {
    // 入队一条并领取（在途）→ drain 必 NotDrained（在途未停，不回收）；读线程退出
    // 且该在途读 settle 为完成（真实返回）后队列空 → drain 必 Ok（回收一次）；
    // 再 drain 必 DoubleReclaim（回收只做一次）。
    PrefetchController c(2);
    c.submit(makeRequest(1, 0, 0, 0));
    c.readerClaim();  // 领取 r1（在途）
    PrefetchDecision drainInflight = c.drain();  // 在途未停 → 不回收
    PrefetchDecision settle = c.readerSettle(1, PrefetchReadEvent::Complete);  // 旧读真实返回
    PrefetchDecision exitDec = c.readerExit();   // 读线程退出
    PrefetchDecision drainOk = c.drain();        // 真实排空 → 回收
    PrefetchDecision drainDouble = c.drain();    // 重复回收 → 拒绝
    if (!checkStatus(drainInflight.code, Status::Code::Internal, rt::kStagePrefetchDrain,
                     "inflight drain not drained", failure)) {
        return false;
    }
    if (!checkStatus(settle.code, Status::Code::Ok, rt::kStagePrefetchRead, "settle complete",
                     failure)) {
        return false;
    }
    if (!checkStatus(exitDec.code, Status::Code::Ok, rt::kStagePrefetchRead, "reader exit",
                     failure)) {
        return false;
    }
    if (!checkStatus(drainOk.code, Status::Code::Ok, rt::kStagePrefetchDrain, "drain ok",
                     failure)) {
        return false;
    }
    if (!checkStatus(drainDouble.code, Status::Code::Internal, rt::kStagePrefetchDrain,
                     "double reclaim", failure)) {
        return false;
    }
    if (!check(c.stats().reclaims == 1, "reclaims counted once", failure)) return false;
    return true;
}

bool testDrainNotReadyWhenReaderNotExited(std::string& failure) {
    // 队列空但读线程未退出 → NotDrained（回收前提之一是读线程已退出）。
    PrefetchController c(2);
    PrefetchDecision d = c.drain();
    if (!checkStatus(d.code, Status::Code::Internal, rt::kStagePrefetchDrain,
                     "drain not ready when reader not exited", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 9. 迟到写只回收一次（VF02 项①「迟到写」/ Python check_late_write_billed）
// ===========================================================================

bool testLateWriteBilledOnce(std::string& failure) {
    // 入队一条，撤销它（未领取），再让它「迟到返回」：记 LATE_WRITE 一次、
    // 隔离；重复 note_late_write 幂等（不重复记、不重复终结）。
    PrefetchController c(2);
    c.submit(makeRequest(1, 0, 0, 0));
    c.cancel(1);  // 撤销未领取请求
    PrefetchDecision late1 = c.noteLateWrite(1);  // 迟到写
    PrefetchDecision late2 = c.noteLateWrite(1);  // 重复迟到写（幂等）
    if (!checkStatus(late1.code, Status::Code::Ok, rt::kStagePrefetchRead, "late write 1",
                     failure)) {
        return false;
    }
    if (!checkStatus(late2.code, Status::Code::Ok, rt::kStagePrefetchRead, "late write 2",
                     failure)) {
        return false;
    }
    if (!check(c.stats().late_writes == 1, "late writes counted once", failure)) return false;
    return true;
}

bool testLateWriteOnInflightIsInvalid(std::string& failure) {
    // 请求仍在途（claimed）→ noteLateWrite 返 InvalidArgument（不是迟到写，走 settle）。
    PrefetchController c(2);
    c.submit(makeRequest(1, 0, 0, 0));
    c.readerClaim();  // 领取 r1（在途）
    PrefetchDecision d = c.noteLateWrite(1);
    if (!checkStatus(d.code, Status::Code::InvalidArgument, rt::kStagePrefetchRead,
                     "late write on inflight", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 10. 入队超时（预取不可用；用注入时钟判，不读墙钟）
// ===========================================================================

bool testEnqueueTimeout(std::string& failure) {
    // capacity=1，队满时 next_clock_ms > deadline_ms → EnqueueTimeout（记一次）。
    PrefetchController c(1);
    c.submit(makeRequest(1, 0, 0, 0));  // 队满
    PrefetchDecision d = c.submitWithWatchdog(makeRequest(2, 0, 1, 1),
                                              /*deadline_ms=*/100,
                                              /*next_clock_ms=*/200);
    if (!checkStatus(d.code, Status::Code::Timeout, rt::kStagePrefetchEnqueue, "enqueue timeout",
                     failure)) {
        return false;
    }
    if (!check(c.stats().enqueue_timeout == 1, "enqueue_timeout counted once", failure)) {
        return false;
    }
    return true;
}

bool testEnqueueFullNoTimeout(std::string& failure) {
    // capacity=1，队满但 next_clock_ms <= deadline_ms → 直接拒（QueueFull，不超时）。
    PrefetchController c(1);
    c.submit(makeRequest(1, 0, 0, 0));  // 队满
    PrefetchDecision d = c.submitWithWatchdog(makeRequest(2, 0, 1, 1),
                                              /*deadline_ms=*/200,
                                              /*next_clock_ms=*/100);
    if (!checkStatus(d.code, Status::Code::Internal, rt::kStagePrefetchEnqueue, "queue full",
                     failure)) {
        return false;
    }
    if (!check(c.stats().enqueue_timeout == 0, "no enqueue_timeout", failure)) return false;
    return true;
}

// ===========================================================================
// 11. 校验失败（损坏）不掩盖、不补读不重试（VF02 项①「损坏不掩盖」）
// ===========================================================================

bool testCorruptSettleNoRereadNoRetry(std::string& failure) {
    // 领取 r1，settle(Corrupt) → 槽 FAILED（接入层据 code 置），不补读不重试；
    // assessAndReread 对 FAILED 槽判 CorruptNotReread（优先）。
    PrefetchController c(2);
    c.submit(makeRequest(1, 0, 0, 0));
    c.readerClaim();
    PrefetchDecision settle = c.readerSettle(1, PrefetchReadEvent::Corrupt);
    if (!checkStatus(settle.code, Status::Code::Ok, rt::kStagePrefetchRead, "corrupt settle",
                     failure)) {
        return false;
    }
    PrefetchState st = PrefetchState::Queued;
    if (!check(c.requestState(1, &st), "r1 state", failure)) return false;
    if (!check(st == PrefetchState::Failed, "r1 Failed", failure)) return false;
    // 损坏计数：read_corrupt == 1（settle 计一次）。
    if (!check(c.stats().read_corrupt == 1, "read_corrupt counted once", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 12. 事件计数可核（VF02 项①「事件计数」）：每次入队/撤销/拒绝/读/补读/回收都记一条
// ===========================================================================

bool testEventCountsAreAuditable(std::string& failure) {
    PrefetchController c(4);
    c.submit(makeRequest(1, 0, 0, 0));  // Enqueue
    c.submit(makeRequest(2, 0, 1, 1));  // Enqueue
    c.submit(makeRequest(3, 0, 2, 2));  // Enqueue
    c.readerClaim();                    // ReadBegin（r1）
    c.readerSettle(1, PrefetchReadEvent::Complete);  // ReadDone
    c.cancel(2);                        // Cancel（r2 未领取）
    c.readerExit();                     // Isolate（r3 Orphaned）
    // 事件流：Enqueue×3, ReadBegin, ReadDone, Cancel, Isolate = 7 条。
    if (!check(c.events().size() == 7, "seven events", failure)) return false;
    // 计数快照可核。
    auto s = c.stats();
    if (!check(s.enqueued == 3, "enqueued==3", failure)) return false;
    if (!check(s.read_done == 1, "read_done==1", failure)) return false;
    if (!check(s.cancelled == 1, "cancelled==1", failure)) return false;
    if (!check(s.isolates == 1, "isolates==1", failure)) return false;
    if (!check(s.pending == 0, "pending==0", failure)) return false;
    if (!check(s.inflight == 0, "inflight==0", failure)) return false;
    return true;
}

// ===========================================================================
// 13. off 默认路径逐位不变（VF02 项③）：开关未设时守卫不受理，调用方走 v1 现路径。
// 这里只验守卫的「关态」语义——真实逐位证据由接入卡（VE03/分波执行）的 off 路径
// 对拍给出（本卡的纯逻辑层不碰任何引擎执行路径，故 off 默认路径逐位不变由「本层零
// 介入」保证：默认关时 PrefetchController 不被任何生产路径构造/调用）。
// ===========================================================================

bool testGuardDisabledByDefault(std::string& failure) {
    // 用例内 unsetenv：守卫返回 false（不受理），detail 给出「disabled」原因。
    ::unsetenv("QWEN4EXP_VF02_PREFETCH");
    std::string detail = "untouched";
    bool accepted = engine::vf02GuardAcceptWave(4, &detail);
    if (!check(!accepted, "guard rejects when disabled", failure)) return false;
    if (!check(detail.find("disabled") != std::string::npos,
               "detail mentions disabled", failure)) {
        return false;
    }
    // 撤销守卫同样不受理。
    std::string cdetail = "untouched";
    bool cancelled = engine::vf02GuardCancelRequest(1, &cdetail);
    if (!check(!cancelled, "cancel guard rejects when disabled", failure)) return false;
    return true;
}

bool testGuardEnabledAcceptsWave(std::string& failure) {
    // 用例内 setenv 开启：守卫受理（capacity>0），detail 给出建议容量。
    ::setenv("QWEN4EXP_VF02_PREFETCH", "1", /*overwrite=*/1);
    std::string detail = "untouched";
    bool accepted = engine::vf02GuardAcceptWave(4, &detail);
    if (!check(accepted, "guard accepts when enabled", failure)) return false;
    if (!check(detail.find("capacity=4") != std::string::npos,
               "detail mentions capacity=4", failure)) {
        return false;
    }
    // 容量 0 → 不受理（确定性拒绝）。
    std::string d0 = "untouched";
    bool acc0 = engine::vf02GuardAcceptWave(0, &d0);
    if (!check(!acc0, "guard rejects zero capacity", failure)) return false;
    // 撤销守卫受理（request_id>0）。
    std::string cd = "untouched";
    bool canc = engine::vf02GuardCancelRequest(7, &cd);
    if (!check(canc, "cancel guard accepts when enabled", failure)) return false;
    // request_id=0 → 不受理（无效请求号）。
    std::string cd0 = "untouched";
    bool canc0 = engine::vf02GuardCancelRequest(0, &cd0);
    if (!check(!canc0, "cancel guard rejects zero id", failure)) return false;
    // 恢复 unset（避免污染后续用例）。
    ::unsetenv("QWEN4EXP_VF02_PREFETCH");
    return true;
}

bool testGuardForceBaselineDisables(std::string& failure) {
    // K04 强制基线（QWEN4EXP_FORCE_BASELINE=1）→ 预取关闭（即使 QWEN4EXP_VF02_PREFETCH=1）。
    ::setenv("QWEN4EXP_VF02_PREFETCH", "1", /*overwrite=*/1);
    ::setenv("QWEN4EXP_FORCE_BASELINE", "1", /*overwrite=*/1);
    std::string detail = "untouched";
    bool accepted = engine::vf02GuardAcceptWave(4, &detail);
    if (!check(!accepted, "force baseline disables prefetch", failure)) return false;
    if (!check(detail.find("disabled") != std::string::npos,
               "detail mentions disabled", failure)) {
        return false;
    }
    ::unsetenv("QWEN4EXP_FORCE_BASELINE");
    ::unsetenv("QWEN4EXP_VF02_PREFETCH");
    return true;
}

// ===========================================================================
// 14. 纯函数 veDrainReady 直接核对（VF02 项①「真实排空才回收」）
// ===========================================================================

bool testVeDrainReadyDirect(std::string& failure) {
    std::vector<std::uint64_t> empty;
    std::vector<std::uint64_t> one = {1};
    // 有 pending → NotDrained。
    PrefetchDecision d1 = veDrainReady(one, empty, /*reader_exited=*/true);
    if (!checkStatus(d1.code, Status::Code::Internal, rt::kStagePrefetchDrain,
                     "pending not drained", failure)) {
        return false;
    }
    // 有 inflight → NotDrained。
    PrefetchDecision d2 = veDrainReady(empty, one, /*reader_exited=*/true);
    if (!checkStatus(d2.code, Status::Code::Internal, rt::kStagePrefetchDrain,
                     "inflight not drained", failure)) {
        return false;
    }
    // 读线程未退出 → NotDrained。
    PrefetchDecision d3 = veDrainReady(empty, empty, /*reader_exited=*/false);
    if (!checkStatus(d3.code, Status::Code::Internal, rt::kStagePrefetchDrain,
                     "reader not exited", failure)) {
        return false;
    }
    // 全空 ∧ 读线程已退出 → Ok。
    PrefetchDecision d4 = veDrainReady(empty, empty, /*reader_exited=*/true);
    if (!checkStatus(d4.code, Status::Code::Ok, rt::kStagePrefetchDrain, "drained ok",
                     failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 用例表
// ===========================================================================

struct Case {
    const char* name;
    bool (*run)(std::string&);
};

const Case kCases[] = {
    {"queue_full_rejects_extra_byte", testQueueFullRejectsExtraByte},
    {"queue_full_rejects_exactly_one_over", testQueueFullRejectsExactlyOneOver},
    {"cancel_unclaimed_only", testCancelUnclaimedOnly},
    {"cancel_unknown_request_not_found", testCancelUnknownRequestNotFound},
    {"cancel_idempotent_already_cancelled", testCancelIdempotentAlreadyCancelled},
    {"reader_exit_orphans_pending", testReaderExitOrphansPending},
    {"reader_exit_keeps_inflight", testReaderExitKeepsInflight},
    {"corrupt_not_reread", testCorruptNotReread},
    {"corrupt_takes_priority_over_request_invalid", testCorruptTakesPriorityOverRequestInvalid},
    {"request_invalid_no_reread", testRequestInvalidNoReread},
    {"in_flight_writer_isolates", testInFlightWriterIsolates},
    {"slot_inflight_bound_isolates", testSlotInflightBoundIsolates},
    {"unknown_slot_isolates", testUnknownSlotIsolates},
    {"safe_reread_matches_sync", testSafeRereadMatchesSync},
    {"real_drain_reclaims", testRealDrainReclaims},
    {"drain_not_ready_when_reader_not_exited", testDrainNotReadyWhenReaderNotExited},
    {"late_write_billed_once", testLateWriteBilledOnce},
    {"late_write_on_inflight_is_invalid", testLateWriteOnInflightIsInvalid},
    {"enqueue_timeout", testEnqueueTimeout},
    {"enqueue_full_no_timeout", testEnqueueFullNoTimeout},
    {"corrupt_settle_no_reread_no_retry", testCorruptSettleNoRereadNoRetry},
    {"event_counts_are_auditable", testEventCountsAreAuditable},
    {"guard_disabled_by_default", testGuardDisabledByDefault},
    {"guard_enabled_accepts_wave", testGuardEnabledAcceptsWave},
    {"guard_force_baseline_disables", testGuardForceBaselineDisables},
    {"ve_drain_ready_direct", testVeDrainReadyDirect},
};

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> wanted;
    for (int i = 1; i < argc; ++i) wanted.emplace_back(argv[i]);
    if (!wanted.empty()) {
        for (const std::string& name : wanted) {
            bool known = false;
            for (const Case& c : kCases) {
                if (name == c.name) {
                    known = true;
                    break;
                }
            }
            if (!known) {
                std::printf("unknown case name: %s\n", name.c_str());
                return a04::kExitInvalidUsage;
            }
        }
    }

    for (const Case& c : kCases) {
        if (!wanted.empty()) {
            bool selected = false;
            for (const std::string& name : wanted) {
                if (name == c.name) {
                    selected = true;
                    break;
                }
            }
            if (!selected) continue;
        }
        std::string failure;
        const bool passed = c.run(failure);
        ++g_ran;
        if (passed) {
            std::printf("PASS %s\n", c.name);
        } else {
            ++g_failures;
            std::printf("FAIL %s: %s\n", c.name, failure.c_str());
        }
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
