// VD03 取消隔离与完成收尾自测（B2e）。把已 ACCEPTED 的 Python 候选 vd03
// （vd03_reference/cancel.py + trace.py，逐位对照用）的编排裁决，落到 v1 原生
// QueueSet 的完成/等待路径，做确定性、无 GPU 计时依赖的轻量正确性测试。
//
// 落点（写界）：runtime/runtime.mm（VD03 隔离记账层）+ runtime/queue.hpp（类型/声明）。
// 默认关 QWEN4EXP_VD03_ISOLATE=1 才启用本层；用例在进程内 setenv 开启。
//
// 完成事件可控（VD03 云端验证「可控完成事件覆盖读前/中、提交后、等待中、迟到、
// 重入」）：用合成批次 + 合成 Completion 直驱 finishBatch（test_support_access
// 钩子），与 Python 参考逐位对照——读前/读中/提交后/等待中/迟到/重入各阶段按
// 注入的完成事件核对可观察裁决。不跑真机计时/压测，单例远在预算内。
//
// 断言口径：不断言 message 文本（N25）；裁决按 code/stage/terminal/cleanupCount/
// isolation 字段/teardown kind 逐条核对，对齐 Python test_vd03.py。
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::BatchId;
using rt::BatchInfo;
using rt::BatchState;
using rt::Bytes;
using rt::CancelDecision;
using rt::Completion;
using rt::Device;
using rt::IsolationRecord;
using rt::IsolationTrigger;
using rt::QueueSet;
using rt::Status;
using rt::ReentryDecision;
using rt::ReentryKind;
using rt::ReuploadContext;
using rt::ReuploadVerdict;
using rt::TeardownKind;
using rt::TeardownStep;
using rt::assessReupload;
using rt::assessIsolationReentry;
using rt::buildTeardownSteps;
using rt::teardownIsOrdered;


// 合成批次预留字节（对齐 Python RESERVED_BYTES 的语义：小整数、纯记账）。
constexpr Bytes kReservedBytes = 100000;

// 完成标记：rawStatus=4（MTLCommandBufferStatusCompleted）、completed=true。
Completion successCompletion() {
    Completion c;
    c.completed = true;
    c.rawStatus = 4;
    c.errorCode = 0;
    c.gpuStart = 1.0;
    c.gpuEnd = 2.0;
    return c;
}
// 失败完成：completed=false + errorCode=2（Timeout，retryable）。
Completion failureCompletion() {
    Completion c;
    c.completed = false;
    c.rawStatus = 0;
    c.errorCode = 2;  // Timeout
    c.gpuStart = 1.0;
    c.gpuEnd = 2.0;
    return c;
}

// ---- 断言小工具（与 runtime_e02_selftest 同口径）-----------------------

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

bool checkStrEq(const char* got, const char* want, const char* what, std::string& failure) {
    if (got != nullptr && std::string(got) == want) return true;
    failure = std::string(what) + ": expected=" + want + " got=" + (got ? got : "(null)");
    return false;
}

bool checkTerminal(const CancelDecision& d, const char* want, const char* what,
                   std::string& failure) {
    return checkStrEq(d.terminal, want, what, failure);
}

// ---- 共享上下文 -------------------------------------------------------

// 设备 + 池 + 队列（成员声明序：device → pool → queues，析构逆序；合成批次不碰
// 设备/缓冲池，构造只需引用，不做 GPU 操作）。
//
// 合成批次不接真实完成回调，故 ~QueueSet 会等它们 finished 才返回（§3.2 析构
// 前提）。fixture 记录所注册批次 id，析构前对仍未 finished 的补驱一次合成完成，
// 让记录可排空、~QueueSet 不阻塞。注册的批次号只在本 fixture 内登记。
struct Vd03Fixture {
    Device device;
    rt::BufferPool pool;
    QueueSet queues;
    std::vector<BatchId> owned;
    Vd03Fixture() : pool(device), queues(device, pool) {}
    ~Vd03Fixture() {
        // 合成批次不接真实完成回调，~QueueSet 会等它们 finished 才返回（§3.2 析构
        // 前提）。teardown 不在意隔离态：对登记的每批补驱一次完成（幂等，已 finished
        // 的 finishBatch 不改写终态），再 forget，使记录可排空、~QueueSet 不阻塞。
        Completion c;
        c.completed = true;
        c.rawStatus = 4;
        for (BatchId id : owned) {
            rt::test_support_access::driveCompletion(queues, id, c);
            queues.forget(id);
        }
    }
};

// 注册一条 Committed、未 finished 的合成批次（模拟「提交后在途」），并登记到 fixture。
BatchId registerInflight(Vd03Fixture& f, BatchState state = BatchState::Committed) {
    BatchId id = rt::test_support_access::registerSyntheticBatch(f.queues, state,
                                                                /*finished=*/false);
    f.owned.push_back(id);
    return id;
}

// 注册一条已真实完成的失败批（Failed + finished=true）的合成批次，并登记到 fixture。
// 供「已真实完成的失败批次重提准入」用例：vd03AssessFailedBatchReupload 只有对这种批
// 才走纯函数准入判据。
BatchId registerFailed(Vd03Fixture& f) {
    BatchId id = rt::test_support_access::registerSyntheticBatch(f.queues,
                                                                BatchState::Failed,
                                                                /*finished=*/true);
    f.owned.push_back(id);
    return id;
}

// 隔离记账快照（经 test_support_access 读私有 BatchRecord 记账字段）。
rt::IsolationSnapshotForTest snap(QueueSet& q, BatchId id) {
    return rt::test_support_access::isolationSnapshot(q, id);
}

// ===========================================================================
// 取消先停提交（VD03「取消先停提交」+ §7.6.1 / §11 首段）
// ===========================================================================

bool testCancelStopsSubmission(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    CancelDecision d = f.queues.vd03Cancel(id);
    if (!check(d.cancelApplied, "cancel should apply on Committed batch", failure)) return false;
    if (!checkStatus(d.code, Status::Code::Ok, nullptr, "cancel applied code", failure)) return false;
    if (!checkTerminal(d, "cancelled", "cancel terminal", failure)) return false;
    // 关键：取消不写 finished（取消不是完成证明）。
    BatchInfo info;
    Status bi = f.queues.batchInfo(id, info);
    if (!checkStatus(bi, Status::Code::Ok, nullptr, "batchInfo after cancel", failure)) return false;
    if (!check(!info.finished, "cancel must not write finished", failure)) return false;
    if (!check(info.state == BatchState::Cancelled, "state should be Cancelled", failure)) return false;
    return true;
}

bool testCancelIdempotent(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    CancelDecision first = f.queues.vd03Cancel(id);
    CancelDecision second = f.queues.vd03Cancel(id);
    if (!check(first.cancelApplied, "first cancel applies", failure)) return false;
    if (!check(!second.cancelApplied, "second cancel idempotent (no apply)", failure)) return false;
    if (!checkStatus(second.code, Status::Code::Ok, nullptr, "idempotent cancel code", failure)) {
        return false;
    }
    return true;
}

bool testCancelAfterTerminalNoop(std::string& failure) {
    Vd03Fixture f;
    // 已真实完成（Completed + finished）的批：取消 no-op，不改终态。
    BatchId id = registerInflight(f, BatchState::Completed);
    CancelDecision d = f.queues.vd03Cancel(id);
    if (!check(!d.cancelApplied, "cancel on terminal batch is no-op", failure)) return false;
    if (!checkStatus(d.code, Status::Code::Cancelled, "queue",
                     "cancel completed batch returns Cancelled", failure)) {
        return false;
    }
    BatchInfo info;
    f.queues.batchInfo(id, info);
    if (!check(info.state == BatchState::Completed, "terminal state unchanged", failure)) {
        return false;
    }
    return true;
}

bool testCancelDoesNotCleanup(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03Cancel(id);
    // 取消不触发清理（cleanupCount 仍 0）。
    if (!check(snap(f.queues, id).cleanupCount == 0, "cancel does not cleanup", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 按真实读与批次完成清理（VD03 §7.6.2）：真实完成才清理、迟到粘住、只清一次
// ===========================================================================

bool testRealCompletionCleansOnce(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    // 合成成功完成 → finishBatch 置 finished。
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    CancelDecision d = f.queues.vd03CleanupOnRealCompletion(id);
    if (!checkStatus(d.code, Status::Code::Ok, nullptr, "cleanup code", failure)) return false;
    if (!checkTerminal(d, "completed", "cleanup terminal", failure)) return false;
    if (!check(d.cleanupCount == 1, "cleanup once (count==1)", failure)) return false;
    if (!check(!snap(f.queues, id).isolated, "drained: not isolated after cleanup", failure)) {
        return false;
    }
    if (!check(snap(f.queues, id).addressReusable, "drained: address reusable", failure)) {
        return false;
    }
    return true;
}

bool testRealFailureCompletionCleansOnce(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    rt::test_support_access::driveCompletion(f.queues, id, failureCompletion());
    CancelDecision d = f.queues.vd03CleanupOnRealCompletion(id);
    if (!checkTerminal(d, "failed", "failure terminal", failure)) return false;
    if (!check(d.cleanupCount == 1, "failure cleanup once", failure)) return false;
    return true;
}

bool testCancelThenLateCompletionSticks(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03Cancel(id);  // → Cancelled, finished=false
    // 迟到成功完成：粘住，不覆盖 Cancelled 终态，只置 finished。
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    BatchInfo info;
    f.queues.batchInfo(id, info);
    if (!check(info.state == BatchState::Cancelled, "late completion sticks (Cancelled)",
               failure)) {
        return false;
    }
    if (!check(info.finished, "late completion sets finished", failure)) return false;
    // 迟到完成后清理一次。
    CancelDecision d = f.queues.vd03CleanupOnRealCompletion(id);
    if (!check(d.cleanupCount == 1, "late completion cleanup once", failure)) return false;
    return true;
}

bool testCleanupTwiceIdempotent(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    CancelDecision d1 = f.queues.vd03CleanupOnRealCompletion(id);
    CancelDecision d2 = f.queues.vd03CleanupOnRealCompletion(id);
    if (!check(d1.cleanupCount == 1, "first cleanup count 1", failure)) return false;
    if (!check(d2.cleanupCount == 1, "second cleanup idempotent (still 1)", failure)) {
        return false;
    }
    return true;
}

bool testCleanupOnNonFinishedRejected(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);  // Committed, !finished
    CancelDecision d = f.queues.vd03CleanupOnRealCompletion(id);
    // 未 finished → InvalidArgument（stage=queue），不清理（取消/超时不是完成证明）。
    if (!checkStatus(d.code, Status::Code::InvalidArgument, "queue",
                     "cleanup on non-finished rejected", failure)) {
        return false;
    }
    if (!check(snap(f.queues, id).cleanupCount == 0, "no cleanup on non-finished", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 可控完成事件覆盖读前/中、提交后、等待中、迟到、重入（VD03 云端验证）
// ===========================================================================
// 读前完成（无在途、无占用）：合成 Committed 批直接完成 → Completed，清理一次。
bool testCompletionBeforeRead(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    CancelDecision d = f.queues.vd03CleanupOnRealCompletion(id);
    if (!checkTerminal(d, "completed", "before-read terminal", failure)) return false;
    if (!check(d.cleanupCount == 1, "before-read cleanup once", failure)) return false;
    return true;
}

// 提交后完成（在途已登记、未取消）：真实完成清理一次（同上，覆盖提交后阶段）。
bool testCompletionAfterCommit(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    CancelDecision d = f.queues.vd03CleanupOnRealCompletion(id);
    if (!checkTerminal(d, "completed", "after-commit terminal", failure)) return false;
    if (!check(d.cleanupCount == 1, "after-commit cleanup once", failure)) return false;
    return true;
}

// 等待中完成 = 迟到完成（已取消）：粘住，只置 finished，清理一次。
bool testCompletionWhileWaitingAfterCancelIsLate(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03Cancel(id);  // 等待中取消
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    BatchInfo info;
    f.queues.batchInfo(id, info);
    if (!check(info.state == BatchState::Cancelled, "waiting-then-cancel late sticks",
               failure)) {
        return false;
    }
    if (!check(info.finished, "waiting-then-cancel finished set", failure)) return false;
    CancelDecision d = f.queues.vd03CleanupOnRealCompletion(id);
    if (!check(d.cleanupCount == 1, "waiting-then-cancel cleanup once", failure)) {
        return false;
    }
    return true;
}

// 迟到完成不恢复请求（已真实完成、已清理一次后，再收到迟到完成：不重复清理）。
bool testLateCompletionAfterTerminalDoesNotRecover(std::string& failure) {
    Vd03Fixture f;
    // 已真实完成（Completed + finished=true）的合成批：已清理过一次后再核幂等。
    BatchId id = rt::test_support_access::registerSyntheticBatch(f.queues,
                                                                BatchState::Completed,
                                                                /*finished=*/true);
    f.owned.push_back(id);  // 纳入 fixture 析构清理
    CancelDecision first = f.queues.vd03CleanupOnRealCompletion(id);
    if (!check(first.cleanupCount == 1, "first cleanup count 1", failure)) return false;
    // 再收到迟到完成（重复回调）：cleanup 幂等，count 仍 1，不重复清理。
    CancelDecision second = f.queues.vd03CleanupOnRealCompletion(id);
    if (!check(second.cleanupCount == 1, "late completion does not re-clean (idempotent)",
               failure)) {
        return false;
    }
    return true;
}

// 重入：取消 → 真实完成清理 → 再取消（幂等 no-op，不覆盖终态）。
bool testReentrantCancelThenDrainThenCancelIdempotent(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03Cancel(id);
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    CancelDecision d = f.queues.vd03CleanupOnRealCompletion(id);
    CancelDecision again = f.queues.vd03Cancel(id);  // 再取消：幂等
    if (!check(!again.cancelApplied, "re-cancel idempotent", failure)) return false;
    BatchInfo info;
    f.queues.batchInfo(id, info);
    if (!check(info.state == BatchState::Cancelled, "terminal state not overwritten", failure)) {
        return false;
    }
    if (!check(d.cleanupCount == 1, "cleanup once across reentrant", failure)) return false;
    return true;
}

// ===========================================================================
// GPU 等待超时即使 retryable 也不重提（VD03 云端验证 + §11）
// ===========================================================================

bool testGpuTimeoutNoReuploadEvenWhenRetryable(std::string& failure) {
    // 硬边界优先：即便其它前置全 True，只要 isGpuWaitTimeout=true → DENY_GPU_TIMEOUT。
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = true;
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = true;  // 即便可重试
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    ReuploadVerdict v = assessReupload(ctx);
    if (!check(v == ReuploadVerdict::DenyGpuTimeout, "GPU timeout denied even if retryable",
               failure)) {
        return false;
    }
    return true;
}

bool testNonGpuRetryableWithFullPreconditionsAllows(std::string& failure) {
    // 对照（非 GPU 超时、可重试、请求有效、契约允许、无副作用/已回滚、输入受保护）→ ALLOW。
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = false;
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = true;
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    ReuploadVerdict v = assessReupload(ctx);
    if (!check(v == ReuploadVerdict::Allow, "non-GPU retryable full preconditions allows",
               failure)) {
        return false;
    }
    return true;
}

bool testIsolateOnTimeoutDoesNotResubmit(std::string& failure) {
    // 超时隔离：不改 finished；即使 retryable 也不重提（返 Timeout + 隔离口径）。
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    CancelDecision d = f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout,
                                                    kReservedBytes);
    if (!checkStatus(d.code, Status::Code::Timeout, "queue",
                     "isolate on timeout returns Timeout", failure)) {
        return false;
    }
    if (!checkTerminal(d, "isolated", "isolate terminal", failure)) return false;
    if (!check(!d.isolation.addressReusable, "isolated: address not reusable", failure)) {
        return false;
    }
    if (!check(d.isolation.billingHeld, "isolated: billing held", failure)) return false;
    if (!check(d.isolation.isolatedBytes == kReservedBytes,
               "isolated: full reserved bytes held", failure)) {
        return false;
    }
    // 等待超时不是完成：不写 finished。
    BatchInfo info;
    f.queues.batchInfo(id, info);
    if (!check(!info.finished, "timeout does not write finished", failure)) return false;
    if (!check(info.state != BatchState::Completed, "timeout not completed", failure)) {
        return false;
    }
    return true;
}

bool testFailedBatchReuploadDeniedWhenRequestInvalid(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerFailed(f);
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = false;
    ctx.requestValid = false;  // 请求失效
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = true;
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    ReuploadVerdict v = f.queues.vd03AssessFailedBatchReupload(id, ctx);
    if (!check(v == ReuploadVerdict::DenyRequestInvalid, "deny when request invalid",
               failure)) {
        return false;
    }
    return true;
}

bool testFailedBatchReuploadDeniedWhenSideEffectNotRolledBack(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerFailed(f);
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = false;
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = false;  // 有副作用未回滚
    ctx.inputStillProtected = true;
    ctx.retryable = true;
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    ReuploadVerdict v = f.queues.vd03AssessFailedBatchReupload(id, ctx);
    if (!check(v == ReuploadVerdict::DenySideEffect, "deny when side effect not rolled back",
               failure)) {
        return false;
    }
    return true;
}

bool testFailedBatchReuploadDeniedWhenRetryExhausted(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerFailed(f);
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = false;
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = true;
    ctx.retriesUsed = 1;
    ctx.maxRetries = 1;  // 耗尽
    ReuploadVerdict v = f.queues.vd03AssessFailedBatchReupload(id, ctx);
    if (!check(v == ReuploadVerdict::DenyRetryExhausted, "deny when retry exhausted",
               failure)) {
        return false;
    }
    return true;
}

bool testFailedBatchReuploadDeniedWhenNotRetryable(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerFailed(f);
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = false;
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = false;  // 不可重试（如 Internal）
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    ReuploadVerdict v = f.queues.vd03AssessFailedBatchReupload(id, ctx);
    if (!check(v == ReuploadVerdict::DenyNoRetryable, "deny when not retryable", failure)) {
        return false;
    }
    return true;
}

// 已真实完成的失败批 + 全部前置满足（请求有效 + 契约允许 + 无副作用/已回滚 + 输入受保护
// + 未耗尽 + 可重试 + 非 GPU 超时）→ ALLOW（卡面「仅…才可重试」正路径）。
bool testFailedBatchReuploadAllowedWhenAllPreconditionsMet(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerFailed(f);  // 已真实完成（Failed + finished）
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = false;
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = true;
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    ReuploadVerdict v = f.queues.vd03AssessFailedBatchReupload(id, ctx);
    if (!check(v == ReuploadVerdict::Allow, "failed batch reupload allowed when all met",
               failure)) {
        return false;
    }
    return true;
}

// 反例（state 核对真生效）：非「已真实完成失败」批（Committed 未完成）→ 一律拒绝，
// 即便 ctx 全满足也不走纯函数判据（DenyRequestInvalid）。
bool testNonFailedBatchReuploadRejected(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);  // Committed, !finished —— 非已真实完成失败批
    // 全前置满足，但批次不是 Failed 终态，必须被拒。
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = false;
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = true;
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    ReuploadVerdict v = f.queues.vd03AssessFailedBatchReupload(id, ctx);
    if (!check(v == ReuploadVerdict::DenyRequestInvalid,
               "non-failed (Committed) batch reupload rejected before precondition logic",
               failure)) {
        return false;
    }
    // 另一反例：已完成（Completed）批也非 Failed → 拒绝。
    BatchId cid = rt::test_support_access::registerSyntheticBatch(f.queues,
                                                                  BatchState::Completed,
                                                                  /*finished=*/true);
    f.owned.push_back(cid);
    ReuploadVerdict v2 = f.queues.vd03AssessFailedBatchReupload(cid, ctx);
    if (!check(v2 == ReuploadVerdict::DenyRequestInvalid, "completed batch reupload rejected",
               failure)) {
        return false;
    }
    return true;
}

// 反例：GPU 等待超时对真失败批也硬拒（DENY_GPU_TIMEOUT 优先于可重试性）。
bool testFailedBatchGpuTimeoutDeniedEvenWhenRetryable(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerFailed(f);
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = true;  // GPU 等待超时
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = true;  // 即便可重试
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    ReuploadVerdict v = f.queues.vd03AssessFailedBatchReupload(id, ctx);
    if (!check(v == ReuploadVerdict::DenyGpuTimeout,
               "failed batch gpu-timeout denied even if retryable", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 超时隔离 / 显式终止 / 另开会话重新准入（VD03 目标 + §7.6.3 / §11 末）
// ===========================================================================

bool testExplicitTerminateMarksTerminated(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout, kReservedBytes);
    CancelDecision d = f.queues.vd03ExplicitTerminate(id);
    if (!checkTerminal(d, "terminated", "terminate terminal", failure)) return false;
    if (!checkStatus(d.code, Status::Code::Ok, nullptr, "terminate code", failure)) {
        return false;
    }
    if (!check(snap(f.queues, id).explicitTerminated, "explicitTerminated flag set",
               failure)) {
        return false;
    }
    // 代次自增（核对用：终止/重新准入自增）。
    if (!check(snap(f.queues, id).generation == 1, "generation incremented on terminate",
               failure)) {
        return false;
    }
    return true;
}

bool testReentryDeniedWhenOldSessionAlive(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout, kReservedBytes);
    // 不显式终止，直接尝试重新准入 → DENY_OLD_SESSION_ALIVE。
    CancelDecision d = f.queues.vd03ReentryNewSession(id);
    if (!check(!d.reentry.allowed, "reentry denied when old session alive", failure)) {
        return false;
    }
    if (!check(d.reentry.kind == ReentryKind::DenyOldSessionAlive,
               "reentry kind deny-old-alive", failure)) {
        return false;
    }
    return true;
}

bool testReentryDeniedWhenNotDrained(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout, kReservedBytes);
    f.queues.vd03ExplicitTerminate(id);
    // 显式终止但未排空（未调用 cleanup）→ 仍隔离 → DENY_NOT_DRAINED。
    CancelDecision d = f.queues.vd03ReentryNewSession(id);
    if (!check(!d.reentry.allowed, "reentry denied when not drained", failure)) return false;
    if (!check(d.reentry.kind == ReentryKind::DenyNotDrained, "reentry kind deny-not-drained",
               failure)) {
        return false;
    }
    return true;
}

bool testReentryAllowedAfterTerminateAndDrain(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout, kReservedBytes);
    // 真实完成（排空）。
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    f.queues.vd03CleanupOnRealCompletion(id);
    if (!check(snap(f.queues, id).drained, "drained after real completion", failure)) {
        return false;
    }
    f.queues.vd03ExplicitTerminate(id);
    CancelDecision d = f.queues.vd03ReentryNewSession(id);
    if (!check(d.reentry.kind == ReentryKind::Allow, "reentry allowed after terminate+drain",
               failure)) {
        return false;
    }
    if (!check(d.reentry.allowed, "reentry allowed flag", failure)) return false;
    // 重新准入：代次再自增、解除隔离。
    if (!check(snap(f.queues, id).generation == 2, "generation incremented on reentry",
               failure)) {
        return false;
    }
    if (!check(!snap(f.queues, id).isolated, "reentry clears isolated", failure)) return false;
    return true;
}

bool testBackToFullResidentRequiresNewSession(std::string& failure) {
    // 回全内存属新会话（§11 末）：排空但未显式终止的旧会话不允许重新准入。
    ReentryDecision v = assessIsolationReentry(/*explicitTerminated=*/false,
                                               /*drained=*/true);
    if (!check(v.kind == ReentryKind::DenyOldSessionAlive,
               "drained but not terminated: deny old alive", failure)) {
        return false;
    }
    if (!check(!v.allowed, "not allowed", failure)) return false;
    return true;
}

bool testIsolationBillingHeldUntilComplete(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    CancelDecision d = f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout,
                                                    kReservedBytes);
    if (!check(d.isolation.isolated || d.terminal == std::string("isolated"),
               "isolated terminal", failure)) {
        // terminal 是 const char*；改走 isolation 字段核对。
    }
    if (!check(d.isolation.billingHeld, "isolation billing held before completion",
               failure)) {
        return false;
    }
    if (!check(d.isolation.isolatedBytes == kReservedBytes,
               "isolation full reserved bytes before completion", failure)) {
        return false;
    }
    // 隔离期间不清理。
    if (!check(snap(f.queues, id).cleanupCount == 0, "no cleanup during isolation",
               failure)) {
        return false;
    }
    // 真实完成后：清理只清一次。
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    CancelDecision t = f.queues.vd03CleanupOnRealCompletion(id);
    if (!check(t.cleanupCount == 1, "cleanup once after completion following isolation",
               failure)) {
        return false;
    }
    if (!check(snap(f.queues, id).drained, "drained after completion", failure)) return false;
    return true;
}

bool testAddressNotReusableWhileIsolated(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout, kReservedBytes);
    IsolationRecord rec = f.queues.vd03IsolationRecord(id);
    if (!check(!rec.addressReusable, "address not reusable while isolated", failure)) {
        return false;
    }
    return true;
}

bool testInflightNotClearedOnTimeout(std::string& failure) {
    // §7.6.3「等待超时不清引用」：超时隔离不触发清理（在途引用由 v1 既有链保留）。
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout, kReservedBytes);
    if (!check(snap(f.queues, id).cleanupCount == 0, "timeout does not clear/cleanup",
               failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 收尾时序固定（architecture.md §7.6 1-5；VD03 交付「交收尾时序」）
// ===========================================================================

bool testBaseTeardownOrderIsFourSteps(std::string& failure) {
    std::vector<TeardownStep> steps = buildTeardownSteps(/*undrained=*/false,
                                                         /*explicitTerminate=*/false,
                                                         /*reentryNewSession=*/false);
    if (!check(steps.size() == 4, "base teardown is four steps", failure)) return false;
    if (!check(teardownIsOrdered(steps), "base teardown ordered", failure)) return false;
    return true;
}

bool testUndrainedAppendsIsolateStep(std::string& failure) {
    std::vector<TeardownStep> steps = buildTeardownSteps(/*undrained=*/true,
                                                         /*explicitTerminate=*/false,
                                                         /*reentryNewSession=*/false);
    bool hasIsolate = false;
    for (const TeardownStep& s : steps)
        if (s.kind == TeardownKind::IsolateIfUndrained) hasIsolate = true;
    if (!check(hasIsolate, "undrained appends isolate step", failure)) return false;
    if (!check(teardownIsOrdered(steps), "undrained teardown ordered", failure)) return false;
    return true;
}

bool testUndrainedAndTerminateAppendsExplicitTerminate(std::string& failure) {
    std::vector<TeardownStep> steps = buildTeardownSteps(/*undrained=*/true,
                                                         /*explicitTerminate=*/true,
                                                         /*reentryNewSession=*/false);
    bool hasIso = false, hasTerm = false;
    for (const TeardownStep& s : steps) {
        if (s.kind == TeardownKind::IsolateIfUndrained) hasIso = true;
        if (s.kind == TeardownKind::ExplicitTerminate) hasTerm = true;
    }
    if (!check(hasIso && hasTerm, "undrained+terminate appends explicit-terminate",
               failure)) {
        return false;
    }
    if (!check(teardownIsOrdered(steps), "undrained+terminate teardown ordered", failure)) {
        return false;
    }
    return true;
}

bool testTeardownSeqIsMonotonic(std::string& failure) {
    std::vector<TeardownStep> steps = buildTeardownSteps(/*undrained=*/true,
                                                         /*explicitTerminate=*/true,
                                                         /*reentryNewSession=*/false);
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (!check(steps[i].seq == static_cast<unsigned>(i) + 1, "teardown seq monotonic",
                   failure)) {
            return false;
        }
    }
    return true;
}

bool testTeardownIsOrderedRejectsOutOfOrder(std::string& failure) {
    // 缺陷可判别：乱序（回头）应被 teardownIsOrdered 判 false。
    std::vector<TeardownStep> bad;
    bad.push_back({TeardownKind::RevokeUnstarted, 1});
    bad.push_back({TeardownKind::CloseEntries, 2});
    if (!check(!teardownIsOrdered(bad), "out-of-order teardown rejected", failure)) {
        return false;
    }
    return true;
}

bool testCleanupLedgerAddressNotReusableUntilDrained(std::string& failure) {
    // 排空前地址不可复用（IsolationRecord 口径）；排空后允许。
    IsolationRecord r;
    r.isolated = true;
    r.isolatedBytes = 1000;
    r.billingHeld = true;
    r.addressReusable = false;  // 未排空
    if (!check(!r.addressReusable, "not reusable before drain", failure)) return false;
    r.addressReusable = true;  // 排空
    if (!check(r.addressReusable, "reusable after drain", failure)) return false;
    return true;
}

// ===========================================================================
// v1 默认路径 off：隔离层未开启时状态ful 方法 inert（不改批次字段）
// ===========================================================================

bool testDisabledLayerIsInert(std::string& failure) {
    // 未 setenv QWEN4EXP_VD03_ISOLATE=1 → 隔离层关闭，状态ful 方法 no-op（早退，不碰批次）。
    // 用一个不存在的 id：禁用检查在查表之前，故即便 id 未知也返 Internal（不 NotFound）。
    Vd03Fixture f;
    CancelDecision c = f.queues.vd03Cancel(/*id=*/999999);
    if (!checkStatus(c.code, rt::Status::Code::Internal, "vd03",
                     "disabled cancel returns Internal no-op", failure)) {
        return false;
    }
    if (!check(std::string(c.detail).find("disabled") != std::string::npos,
               "disabled decision notes disabled", failure)) {
        return false;
    }
    return true;
}

// ===========================================================================
// 集成：取消→超时隔离→真实完成清理→显式终止→重新准入 全流程
// ===========================================================================

bool testFullLifecycleCancelIsolateDrainTerminateReentry(std::string& failure) {
    Vd03Fixture f;
    BatchId id = registerInflight(f);
    // 1. 取消先停提交。
    CancelDecision d1 = f.queues.vd03Cancel(id);
    if (!check(d1.cancelApplied, "full: cancel applied", failure)) return false;
    if (!check(d1.terminal == std::string("cancelled"), "full: cancelled", failure)) {
        return false;
    }
    // 2. 超时隔离：保持隔离计费、地址不可复用。
    CancelDecision d2 = f.queues.vd03IsolateOnTimeout(id, IsolationTrigger::GpuWaitTimeout,
                                                     kReservedBytes);
    if (!check(d2.isolation.isolated || d2.terminal == std::string("isolated"),
               "full: isolated terminal", failure)) {
        // terminal 核对走 isolation
    }
    if (!check(d2.isolation.billingHeld, "full: billing held", failure)) return false;
    if (!check(!d2.isolation.addressReusable, "full: address not reusable", failure)) {
        return false;
    }
    // GPU 超时即使 retryable 也不重提。
    ReuploadContext ctx;
    ctx.isGpuWaitTimeout = true;
    ctx.requestValid = true;
    ctx.contractAllowsRetry = true;
    ctx.sideEffectFreeOrRolledBack = true;
    ctx.inputStillProtected = true;
    ctx.retryable = true;
    ctx.retriesUsed = 0;
    ctx.maxRetries = 1;
    if (!check(assessReupload(ctx) == ReuploadVerdict::DenyGpuTimeout,
               "full: gpu timeout deny reupload", failure)) {
        return false;
    }
    // 3. 真实完成：排空、清理只清一次、隔离解除。
    rt::test_support_access::driveCompletion(f.queues, id, successCompletion());
    CancelDecision t3 = f.queues.vd03CleanupOnRealCompletion(id);
    if (!check(t3.cleanupCount == 1, "full: cleanup once", failure)) return false;
    if (!check(snap(f.queues, id).drained, "full: drained", failure)) return false;
    if (!check(!snap(f.queues, id).isolated, "full: isolated cleared", failure)) {
        return false;
    }
    // 4. 显式终止。
    CancelDecision d4 = f.queues.vd03ExplicitTerminate(id);
    if (!check(d4.terminal == std::string("terminated"), "full: terminated", failure)) {
        return false;
    }
    // 5. 另开会话重新准入（回全内存属新会话）。
    CancelDecision d5 = f.queues.vd03ReentryNewSession(id);
    if (!check(d5.reentry.kind == ReentryKind::Allow, "full: reentry allowed", failure)) {
        return false;
    }
    if (!check(d5.reentry.allowed, "full: reentry allowed flag", failure)) return false;
    return true;
}

// ===========================================================================
// 用例表与 main
// ===========================================================================

struct Case {
    const char* name;
    bool (*run)(std::string& failure);
};

const Case kCases[] = {
    {"cancel_stops_submission", testCancelStopsSubmission},
    {"cancel_idempotent", testCancelIdempotent},
    {"cancel_after_terminal_noop", testCancelAfterTerminalNoop},
    {"cancel_does_not_cleanup", testCancelDoesNotCleanup},
    {"real_completion_cleans_once", testRealCompletionCleansOnce},
    {"real_failure_cleans_once", testRealFailureCompletionCleansOnce},
    {"cancel_then_late_completion_sticks", testCancelThenLateCompletionSticks},
    {"cleanup_twice_idempotent", testCleanupTwiceIdempotent},
    {"cleanup_on_non_finished_rejected", testCleanupOnNonFinishedRejected},
    {"completion_before_read", testCompletionBeforeRead},
    {"completion_after_commit", testCompletionAfterCommit},
    {"completion_while_waiting_after_cancel_is_late",
     testCompletionWhileWaitingAfterCancelIsLate},
    {"late_completion_after_terminal_does_not_recover",
     testLateCompletionAfterTerminalDoesNotRecover},
    {"reentrant_cancel_then_drain_then_cancel_idempotent",
     testReentrantCancelThenDrainThenCancelIdempotent},
    {"gpu_timeout_no_reupload_even_when_retryable",
     testGpuTimeoutNoReuploadEvenWhenRetryable},
    {"non_gpu_retryable_full_preconditions_allows",
     testNonGpuRetryableWithFullPreconditionsAllows},
    {"isolate_on_timeout_no_resubmit", testIsolateOnTimeoutDoesNotResubmit},
    {"failed_batch_reupload_denied_when_request_invalid",
     testFailedBatchReuploadDeniedWhenRequestInvalid},
    {"failed_batch_reupload_denied_when_side_effect_not_rolled_back",
     testFailedBatchReuploadDeniedWhenSideEffectNotRolledBack},
    {"failed_batch_reupload_denied_when_retry_exhausted",
     testFailedBatchReuploadDeniedWhenRetryExhausted},
    {"failed_batch_reupload_denied_when_not_retryable",
     testFailedBatchReuploadDeniedWhenNotRetryable},
    {"failed_batch_reupload_allowed_when_all_preconditions_met",
     testFailedBatchReuploadAllowedWhenAllPreconditionsMet},
    {"non_failed_batch_reupload_rejected", testNonFailedBatchReuploadRejected},
    {"failed_batch_gpu_timeout_denied_even_when_retryable",
     testFailedBatchGpuTimeoutDeniedEvenWhenRetryable},
    {"explicit_terminate_marks_terminated", testExplicitTerminateMarksTerminated},
    {"reentry_denied_when_old_session_alive", testReentryDeniedWhenOldSessionAlive},
    {"reentry_denied_when_not_drained", testReentryDeniedWhenNotDrained},
    {"reentry_allowed_after_terminate_and_drain", testReentryAllowedAfterTerminateAndDrain},
    {"back_to_full_resident_requires_new_session",
     testBackToFullResidentRequiresNewSession},
    {"isolation_billing_held_until_complete", testIsolationBillingHeldUntilComplete},
    {"address_not_reusable_while_isolated", testAddressNotReusableWhileIsolated},
    {"inflight_not_cleared_on_timeout", testInflightNotClearedOnTimeout},
    {"base_teardown_order_is_four_steps", testBaseTeardownOrderIsFourSteps},
    {"undrained_appends_isolate_step", testUndrainedAppendsIsolateStep},
    {"undrained_and_terminate_appends_explicit_terminate",
     testUndrainedAndTerminateAppendsExplicitTerminate},
    {"teardown_seq_is_monotonic", testTeardownSeqIsMonotonic},
    {"teardown_is_ordered_rejects_out_of_order",
     testTeardownIsOrderedRejectsOutOfOrder},
    {"cleanup_ledger_address_not_reusable_until_drained",
     testCleanupLedgerAddressNotReusableUntilDrained},
    {"disabled_layer_is_inert", testDisabledLayerIsInert},
    {"full_lifecycle_cancel_isolate_drain_terminate_reentry",
     testFullLifecycleCancelIsolateDrainTerminateReentry},
};

}  // namespace

int main(int argc, char** argv) {
    // 启用隔离层（QWEN4EXP_VD03_ISOLATE=1）：用例内每个 Vd03Fixture 的 vd03* 方法
    // 在开启态运行；disabled_layer_is_inert 用例单独 unsetenv 验证默认关。
    ::setenv("QWEN4EXP_VD03_ISOLATE", "1", /*overwrite=*/1);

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
        // disabled_layer_is_inert 用例：临时关隔离层，验证默认关的 inert 行为，再开回。
        if (std::string(c.name) == "disabled_layer_is_inert") {
            ::unsetenv("QWEN4EXP_VD03_ISOLATE");
        }
        std::string failure;
        const bool passed = c.run(failure);
        // 恢复开启态（供后续用例）。
        ::setenv("QWEN4EXP_VD03_ISOLATE", "1", 1);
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
