// E02 批次层（QueueSet：单队列的提交 / 完成 / 等待 / 取消）与纯函数错误分档。
//
// 权威设计：docs/engine/design/E-runtime-core.md（v5.3）。本卡链（E02.core.01
// + E02.cancel.01 + E02.tidy.01）实现 §1.2 的 QueueSet 形状、§3.0–§3.5 与
// §10.2 全部 13 条用例（1–9 + failed_completion_reclaims /
// callback_before_registration / forget_finished_batch /
// destructor_drains_inflight）。不做：多队列（E02.multiqueue.01）、PipelineCache
// （E03）。也不改 E01 自测（它直测提交原语，是下层单测）。
//
// 与 E01 的分工（§3.0）：QueueSet = 批次记账 + 转调 Submitter::submitOnce。
// 编码 / commit / 回调注册 / 提交号分配都只在 E01 的原语里做一次，这里
// 不重复实现；onDone 只做记账与通知，回调里不得再提交（§1.3）。
//
// 锁纪律（§1.3）：三把锁（池 / 提交器 / 队列）任何路径不同时持两把。
//   - submit 在调 submitOnce 时不持队列锁；
//   - finishBatch（回调线程进入，无锁进入）只拿队列锁，绝不碰池锁；
//   - wait 用条件变量等待，等待期间不持锁，绝不调 waitUntilCompleted；
//   - cancel 只短暂持队列锁改状态，锁内不碰池（§3.3）。
//
// 批次号 = 提交号（§1.2）：submit 返回的 BatchId 就是 submitOnce 的
// SubmissionId，单调从 1 起。
//
// 批次记录的生命周期（§3.2）：记录在 submit 成功时登记，默认保留到 QueueSet
// 析构；forget 让调用方丢弃一条**已结束**批次的记录，长循环里每批 wait 后
// forget，记录数就不随批次数增长。
//
// 析构前提（§3.2）：~QueueSet 等所有已登记批次 finished 后才返回（不设超时）。
//   - **析构期间不得有任何线程正在调用 QueueSet 的方法**（包括尚未返回的
//     submit：它登记之前完成回调可能已在路上，析构看不到这条批次）；
//   - 禁止在完成回调或观察/变换钩子里析构 QueueSet（会自己等自己）。
// 为此 finishBatch 的 queueCv_.notify_all() 在临界区内做：析构观察到全部
// finished 之后，唤醒等待者的回调线程已经交还队列锁，此后只碰堆上的批次
// 记录与钩子副本，不再访问本对象的任何成员。析构返回不蕴含观察钩子已经调完
// （钩子在 finished 置位并通知之后、锁外调用）；钩子契约：只访问堆上的批次
// 记录与自己的副本，不碰 QueueSet 成员。
#ifndef RT_QUEUE_HPP
#define RT_QUEUE_HPP

#include "runtime.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace rt {

// 批次状态机（§3.1）。Committed 在 submit 返回前；Completed / Failed 只由
// 完成回调置；Cancelled 只由 cancel 置（粘住：完成回调到达时不覆盖，§3.3）。
enum class BatchState : std::uint8_t { Committed, Completed, Failed, Cancelled };

// 批次快照（§1.2）。wait 与 batchInfo 都填这个结构。
struct BatchInfo {
    BatchId id = 0;
    BatchState state = BatchState::Committed;
    bool finished = false;
    Status error;  // Failed 时是分档后的错误（object 在快照点填本批 id）
    double gpuStart = 0.0;
    double gpuEnd = 0.0;
};

// ---------------------------------------------------------------------------
// VD03 取消隔离与完成收尾：会话级隔离记账层（B2e）。
//
// 权威：已 ACCEPTED 的 Python 候选 vd03（cancel.py CancelController + trace.py
// 记录/裁决；随本卡参考置于 vd03_reference/）。本层只消费并如实记录 BatchRecord
// 的既有事实（state/finished 由 cancel/finishBatch 置位），**不另造**批次/在途/
// 缓冲回收机制，也不改 submit/wait/cancel/forget/finishBatch 任一行的行为。
//
// 默认关（QWEN4EXP_VD03_ISOLATE 未设 = 0）：下面所有新方法与字段都不被既有
// 路径触碰，默认路径逐位不变。开启后提供「保存批次 ID 与代次、核 finished 再
// forget、取消先停提交、超时隔离、GPU 超时不重提、延迟回调只清一次」的会话级
// 记账与裁决，供完成/等待路径的编排层消费。
// ---------------------------------------------------------------------------

// 隔离触发原因（architecture.md §11：取消 / GPU 等待超时 / API 等待超时）。
enum class IsolationTrigger : std::uint8_t { Cancel, GpuWaitTimeout, ApiTimeout };
inline const char* isolationTriggerName(IsolationTrigger t) {
    switch (t) {
        case IsolationTrigger::Cancel: return "cancel";
        case IsolationTrigger::GpuWaitTimeout: return "gpu_wait_timeout";
        case IsolationTrigger::ApiTimeout: return "api_timeout";
    }
    return "cancel";
}

// 终态标签（跨模块稳定字符串；与 BatchState 对齐但独立成码，便于报告引用）。
inline constexpr const char* kTermCancelled = "cancelled";
inline constexpr const char* kTermCompleted = "completed";
inline constexpr const char* kTermFailed = "failed";
inline constexpr const char* kTermIsolated = "isolated";
inline constexpr const char* kTermTerminated = "terminated";

// 隔离记录（architecture.md §7.6.3 / §11「GPU 等待超时」行）。隔离期间全额保留
// 原预留、计入并发总限额、不可驱逐/重写/复用/重提。
struct IsolationRecord {
    bool isolated = false;
    Bytes isolatedBytes = 0;    // 隔离保留字节（= 原预留全额，不因超时减免）
    bool billingHeld = false;   // 未排空期间保持隔离计费（恒 = isolated）
    bool addressReusable = false;  // 未排空恒 false——未排空不得复用地址
    IsolationTrigger trigger = IsolationTrigger::Cancel;
};

// 重提准入裁决码（与 Python vd01_02 ReuploadVerdict 同形）。
enum class ReuploadVerdict : std::uint8_t {
    Allow,
    DenyGpuTimeout,       // 硬边界：GPU 等待超时即使 retryable 也不重提（优先）
    DenyRequestInvalid,
    DenyNoRetryable,
    DenySideEffect,
    DenyRetryExhausted,
    DenyContractDenied,
};
inline const char* reuploadVerdictName(ReuploadVerdict v) {
    switch (v) {
        case ReuploadVerdict::Allow: return "allow";
        case ReuploadVerdict::DenyGpuTimeout: return "deny_gpu_timeout";
        case ReuploadVerdict::DenyRequestInvalid: return "deny_request_invalid";
        case ReuploadVerdict::DenyNoRetryable: return "deny_no_retryable";
        case ReuploadVerdict::DenySideEffect: return "deny_side_effect";
        case ReuploadVerdict::DenyRetryExhausted: return "deny_retry_exhausted";
        case ReuploadVerdict::DenyContractDenied: return "deny_contract_denied";
    }
    return "allow";
}

// 重提准入上下文（仅 assessFailedBatchReupload 纯函数消费）。
struct ReuploadContext {
    bool isGpuWaitTimeout = false;  // GPU 等待超时（硬边界优先）
    bool requestValid = true;
    bool contractAllowsRetry = true;
    bool sideEffectFreeOrRolledBack = true;
    bool inputStillProtected = true;
    bool retryable = false;         // 错误本身是否可重试（GPU 超时即使为真也 DENY）
    std::uint64_t retriesUsed = 0;
    std::uint64_t maxRetries = 1;
};

// 重提准入纯裁决（严格对齐 Python assess_reupload 优先级：GPU 超时 > 请求失效 >
// 契约不允许 > 有副作用未回滚 > 重试耗尽 > 不可重试 > 输入未保护 > ALLOW）。
ReuploadVerdict assessReupload(const ReuploadContext& ctx);

// 收尾时序步骤（architecture.md §7.6 1-5 固定顺序；有序、可核）。
enum class TeardownKind : std::uint8_t {
    CloseEntries,          // 1. 关闭新读/提交/输出入口（先停提交）
    RevokeUnstarted,       // 1. 锁内撤销未开始的请求（防迟到领取）
    AwaitRealCompletion,   // 2. 锁外有界等待读线程退出与在途真实完成
    CleanupOnDrain,        // 2. 排空后才清占用/清表/归还缓冲/解预算（只做一次）
    IsolateIfUndrained,    // 3. 未排空 → 保持隔离计费（不可复用/重提）
    ExplicitTerminate,     // 显式终止（不能安全收尾时）
    ReentryNewSession,     // 另开会话重新准入回全内存
};
struct TeardownStep {
    TeardownKind kind = TeardownKind::CloseEntries;
    unsigned seq = 0;
};

// 按 §7.6 固定顺序构造收尾时序（基础 4 步 + 未排空追加 IsolateIfUndrained，
// 未排空+显式终止追加 ExplicitTerminate，排空+另开会话追加 ReentryNewSession）。
std::vector<TeardownStep> buildTeardownSteps(bool undrained, bool explicitTerminate,
                                             bool reentryNewSession);
// 核收尾时序单调对齐 §7.6（seq 严格递增；kind 序列为固定前缀 + 可选分支）。
bool teardownIsOrdered(const std::vector<TeardownStep>& steps);

// 重准入裁决（另开会话重新准入才可回全内存）。
enum class ReentryKind : std::uint8_t {
    Allow,                     // 旧会话已显式终止且排空 → 允许
    DenyOldSessionAlive,       // 旧隔离会话未显式终止（含仍在隔离计费）→ 拒绝
    DenyNotDrained,            // 显式终止但未排空 → 拒绝（未排空不得复用地址）
};
struct ReentryDecision {
    ReentryKind kind = ReentryKind::DenyOldSessionAlive;
    bool allowed = false;
    std::string detail;
};

// 纯函数重准入判据（不触设备/锁）：旧会话必须先显式终止、且已排空，才允许另开
// 会话重新准入回全内存。优先级：未显式终止 > 未排空 > ALLOW。
ReentryDecision assessIsolationReentry(bool explicitTerminated, bool drained);

// 取消/超时收尾的可观察裁决（一次操作的结果，供报告与测试逐位核对）。
struct CancelDecision {
    Status code;                 // Ok / Cancelled / Timeout / InvalidArgument
    std::string stage;           // "cancel" / "complete" / "isolate" / "teardown" / "reentry"
    const char* terminal = kTermCancelled;  // CANCELLED/COMPLETED/FAILED/ISOLATED/TERMINATED
    bool cancelApplied = false;  // 取消是否生效（先停提交）
    unsigned cleanupCount = 0;   // 清理次数（完成后只清一次 → 至多 1）
    IsolationRecord isolation;   // 隔离记录（未排空时有）
    bool hasReentry = false;     // 是否带重准入裁决
    ReentryDecision reentry;     // hasReentry 时有效
    std::vector<TeardownStep> teardownSteps;
    std::string detail;
};

// 纯函数错误分档（§3.5 表）。入参是命令缓冲事实：
//   commandBufferStatus：MTLCommandBufferStatus 数值（Completed = 4）；
//   commandBufferError：  MTLCommandBufferError 码。
// status==Completed → Ok（压过任何 errorCode）；否则按 errorCode 分档：
//   2 → Timeout（可重试）；8 → OutOfMemory（可重试）；11 → DeviceLost；
//   其余（1/3/4/7/9/10/12 与所有未知码）→ Internal（不可重试）。
// stage 一律 "queue"；快照点只给 Failed 批补 object（§3.5），task 不在此填。
// status≠Completed 且 errorCode=0（未知码）→ Internal，不可重试（保守）。
Status classify(std::int64_t commandBufferStatus, std::uint64_t commandBufferError);

// E02 批次层（单队列）：内部持一个 rt::Submitter，批次号复用提交号。
struct IsolationSnapshotForTest;  // 完整定义在 QueueSet 之后（测试支撑类型）
class QueueSet {
  public:
    QueueSet(Device& device, BufferPool& pool);
    ~QueueSet();

    QueueSet(const QueueSet&) = delete;
    QueueSet& operator=(const QueueSet&) = delete;
    QueueSet(QueueSet&&) = delete;
    QueueSet& operator=(QueueSet&&) = delete;

    // 创建唯一的队列。首次调用返回 1；再次调用返回 0（0 = 无效队列 id，
    // 不得直接用）。不调用也能 submit(1)（单队列恒在）；本方法不碰设备
    // （§1.0：设备可用性只在提交路径判）。
    // §1.2 的「再次 → InvalidArgument」以返回 0 编码：QueueId 带不了 Status
    // （实现注记，记入本卡证据）。
    QueueId createQueue(std::string_view task = {});

    // 提交一个批次 = 批次记账 + 转调 submitOnce（§3.0）。队列层校验
    // （queue != 1、空 Kernel、dispatch 任一维为 0 → InvalidArgument，
    // stage="queue"）全部在碰缓冲池之前拒绝。提交失败时 out==0，不留下任何
    // 批次记录（§3.2：提交失败不得留下永远 finished=false 的孤儿）。
    // 提交成功后批次立即以 Committed 在册；完成回调可能早于本调用返回，
    // 完成事件不丢（§3.2）。
    Status submit(QueueId queue, const std::vector<KernelArgDesc>& args,
                  const Kernel& kernel, const Dispatch& dispatch, BatchId& out,
                  std::string_view task = {});

    // H05 submit（纯追加；既有 submit 一行不动）：批量提交 = 多条命令编进同一个
    // 命令缓冲、一次 commit、一次 wait。批次语义与 submit 完全一致——一个批次
    // 记录、一个 BatchId（= 提交号）、wait / cancel / batchInfo / forget 照旧；
    // 完成回调（观察/变换测试钩子）对该批只触发一次，Completion 是整批的完成
    // 事实与整批 GPU 起止时间戳；preRegistrationHook 只挂在 submit 路径，
    // 本入口不调用它。
    // 校验与失败语义（stage="queue"）：
    //   - 设备不可用 → DeviceLost（优先于其它校验，同 submit）；
    //   - queue != 1、commands 为空、任一命令空 kernel / dispatch 任一维为 0 →
    //     InvalidArgument；
    //   - 其余提交前校验（threadsPerGroup 超流水线上限、ConstBytes 实参 > 4 KiB、
    //     ConstBytes 长度和 != constBytes.size()）由 Submitter::submitBatchOnce
    //     做，任一失败都返回 InvalidArgument；失败不绑任何块、不留批次记录、
    //     out == 0。
    // 资源绑定与执行序（契约细则见 Submitter::submitBatchOnce）：
    //   - 绑定复用：整批按缓冲 id 去重后只绑一次（Access 取并，Read + 写 →
    //     ReadWrite）；批内同一缓冲的写后读/读后写合法且按 commands 顺序串行
    //     （相邻命令之间有 buffer 屏障）；
    //   - 批内所有缓冲共享同一个提交号的在途条目：批完成（回调）后一起减在途；
    //     批在途期间别的提交对同一缓冲的写仍按既有不变式被拒。
    // 执行失败语义（找茬 N2 限制，调用方必读）：批内任一命令 GPU 执行失败 → 整批
    // 完成回调带失败事实（completed=false），wait 返回分档错误、state=Failed；此
    // 时已提交的命令可能已部分或全部执行，**批内所有输出缓冲处于未定义的部分写
    // 状态，调用方不得消费**。与逐条 submit 的差别：逐条路径第 k 条失败时前 k−1
    // 条已落盘（部分写范围按条递增），批路径的部分写范围以「整批」为单位——合批
    // 只保证成功路径逐位等价，不保证失败后输出缓冲的部分写范围与逐条一致。
    // wait 超时（Timeout）不在此列：批次仍在途，调用方可稍后自行 wait / forget，
    // 超时期间同样不得消费输出。
    // 批内不可单独取消某条命令（找茬 N3 限制）：cancel 只改整个批次的状态；合批
    // 调用点（mul_mat_id / rope_batch）是同步 submitBatch+wait，不暴露中途 cancel，
    // 要中止只能等整批完成或 wait 超时——合批牺牲了批内可取消性。
    // grid 维上限（H06 找茬 B1）：每条命令的 groupsPerGrid[0..2] 都必须 ≤ 65535
    // （Apple GPU 上限），越界整批拒收 InvalidArgument(stage="queue")、out==0、
    // 不绑任何块、不留批次记录。调用方需自行按形状切块（如 rope_batch 按头切、
    // gemm_q4_k_offset_commands 按 T 切）。
    Status submitBatch(QueueId queue, const std::vector<BatchCommand>& commands, BatchId& out,
                       std::string_view task = {});

    // 等到批次真实完成或超时（§3.3）。等待用条件变量，等待期间不持锁（§3.4）。
    //   完成 → Ok；失败 → out.error（object=本批 id）；取消 → Cancelled；
    //   超时 → Timeout（retryable=true，object=本批 id）并填当前快照；
    //   未知批次 → NotFound（stage="queue"，object=id）。
    // 对 Cancelled 批不提前返回：只有真实完成回调把 finished 置位后才返回
    // Status{Cancelled, stage="queue", object=id}（不是 Ok，§3.3）。
    Status wait(BatchId id, std::uint64_t timeoutMs, BatchInfo& out);

    // 取消（§3.3）：只改批次状态，不动缓冲池、不碰在途引用、不写 finished。
    //   未知 id → NotFound（stage="queue"，object=id）；
    //   Committed → 置 Cancelled，返 Ok；
    //   已是 Cancelled（含 finished 后）→ 状态不变，幂等返 Ok；
    //   已 Completed / Failed → 不改状态，返
    //   Status{Cancelled, stage="queue", object=id}。
    // 真实完成回调照常到达：置 finished 与 gpu 时间；Cancelled 粘住不被覆盖
    // （失败回调才补 error 供诊断，§3.1）。只短暂持队列锁，锁内不碰池。
    Status cancel(BatchId id, std::string_view task = {});

    // 当前快照，不等待。未知批次 → NotFound（stage="queue"，object=id）。
    Status batchInfo(BatchId id, BatchInfo& out) const;

    // 丢弃一条已结束批次的记录（§3.2 批次记录的生命周期）。只持队列锁，
    // 不碰缓冲池：
    //   未知 id → NotFound（stage="queue"，object=id）；
    //   仍在途（!finished，任何状态）→ InvalidArgument（stage="queue"，
    //     object=id），**不丢弃**（在途记录不能丢，否则完成事件无处可落）；
    //   已 finished → 从批次表移除、返 Ok；之后 wait / batchInfo / cancel /
    //     forget 都返 NotFound（已经开始的 wait 不受影响：它持有记录的引用）。
    Status forget(BatchId id, std::string_view task = {});

    // ---- VD03 隔离收尾编排层（B2e；默认关 QWEN4EXP_VD03_ISOLATE）。----
    // 只消费并如实记录 BatchRecord 既有事实（state/finished 由 cancel/finishBatch
    // 置位），**不改** submit/wait/cancel/forget/finishBatch 任一行为。每个方法
    // 都先取队列锁读一份记录快照，锁外组裁决返回（与既有方法的锁纪律一致）。
    //
    // 取消先停提交：复用 cancel（不写 finished、Cancelled 粘住），再记隔离账。
    //   Committed → Cancelled（cancelApplied=true）；已 Cancelled 幂等；已终态 no-op。
    CancelDecision vd03Cancel(BatchId id, IsolationTrigger trigger = IsolationTrigger::Cancel);

    // 真实完成清理：核 finished 后再清理、只清一次、排空后允许复用地址。仅在
    // 记录已 finished（真实完成回调已到）时清理（cleanupCount 0→1）；未 finished
    // 返 InvalidArgument 不清理（取消/超时不是完成证明）。迟到完成粘住由 finishBatch
    // 保证（不改写 Cancelled 终态），本方法只读已置位的 finished。
    CancelDecision vd03CleanupOnRealCompletion(BatchId id);

    // 超时隔离：即使 retryable 也不重提；未排空全额保留预留、保持隔离计费、地
    // 址不可复用。GPU/API 等待超时触发；不改 finished（等待超时不是完成）。
    CancelDecision vd03IsolateOnTimeout(BatchId id, IsolationTrigger trigger,
                                        Bytes reservedBytes = 0);

    // 显式终止：不能安全收尾时显式终止（不靠析构强收）。终止不清理、不复用地址
    // （须先排空）；代次自增。返 EXPLICIT_TERMINATED。
    CancelDecision vd03ExplicitTerminate(BatchId id);

    // 另开会话重新准入：回全内存属新会话（重新加载与重新校验）。旧会话必须先
    // 显式终止且已排空才允许；未满足拒绝（REENTRY_DENIED_OLD_ALIVE / UNDRAINED）。
    CancelDecision vd03ReentryNewSession(BatchId id);

    // 已真实完成的失败批次重提准入（纯函数 + 状态读）：仅请求有效、契约允许且
    // 验证无副作用或完整回滚、输入受保护、未耗尽、错误可重试才 ALLOW；GPU 等待
    // 超时即使 retryable 也硬拒（DENY_GPU_TIMEOUT）。不重提不改批次状态。
    ReuploadVerdict vd03AssessFailedBatchReupload(BatchId id, const ReuploadContext& ctx);

    // 隔离记账只读快照（诊断/核对用；未开启隔离层也可读，全 0 = 未隔离）。
    IsolationRecord vd03IsolationRecord(BatchId id) const;

  private:
    friend struct test_support_access;  // 只开两个测试钩子的私有 setter 入口

    // 批次记录。只有持队列锁的路径写它；回调线程经 finishBatch 进入。
    struct BatchRecord {
        BatchId id = 0;
        BatchState state = BatchState::Committed;
        bool finished = false;    // 发布点（§3.4）：置位时块条目必已清空
        bool registered = false;  // 已在 batches_ 登记（submit 在队列锁内置位）
        Status error;
        double gpuStart = 0.0;
        double gpuEnd = 0.0;
        // §3.2：回调早于 submit 登记时，观察钩子推迟到登记后调用。
        // 两标志在同一把队列锁下串行，保证钩子恰调一次、且拿到真实批次号。
        bool pendingHook = false;
        Completion pendingCompletion;
        // ---- VD03 会话级隔离记账（B2e，默认关：QWEN4EXP_VD03_ISOLATE）。----
        // 下列字段只被 VD03 隔离层读写，既有 submit/wait/cancel/forget/finishBatch
        // 一行不碰，默认路径逐位不变。代次（generation）每次显式终止/重新准入
        // 自增，保存批次 ID 与代次用于核对（§VD03「保存批次 ID 与代次」）。
        Bytes reservedBytes = 0;      // 本批原预留字节（隔离期间全额保留）
        Bytes isolatedBytes = 0;      // 当前隔离保留字节（0 = 未隔离）
        bool isolated = false;        // 是否处于隔离（未排空）
        bool explicitTerminated = false;  // 是否已显式终止（不靠析构强收）
        bool drained = false;         // 是否已排空（排空后才可复用地址/重新准入）
        unsigned cleanupCount = 0;    // 清理次数（完成后只清一次 → 至多 1）
        std::uint64_t generation = 0; // 代次（终止/重新准入自增，用于核对）
    };

  public:
    // 登记前闸门句柄（只给测试用；设计 §3.2「批次登记与回调的先后」）。
    //
    // submit 在 submitOnce 成功返回之后、取队列锁登记之前，把本句柄交给
    // 「登记前闸门钩子」（只给测试用）。此刻批次记录还没登记：完成回调若已
    // 经到达，会走「推迟分支」（记录置 pendingHook），登记段再把观察钩子
    // 补派一次。钩子用本句柄等「该批的真实完成回调已经进入 finishBatch」。
    //
    // 闸门契约（只给测试）：
    //   - 不得抛异常；
    //   - 钩子运行期间不持队列锁、不碰缓冲池，所以不会死锁；但此刻这一批还
    //     没登记，在钩子里调用 QueueSet 的公开方法看不到这一批（wait /
    //     batchInfo / cancel / forget 都返 NotFound，见 §10.2 用例 11）；
    //     不得在钩子里再调用 submit；
    //   - 只能在没有在途批次时设置；
    //   - 设置与读取都在队列锁内取副本，调用在锁外。
    //
    // 本类型只作为 submit 内部的栈上临时对象存在（构造是私有的）；不得在任何
    // 公开接口里持有或传递。
    class PreRegistrationGate {
      public:
        // 本批的批次号（= submitOnce 的提交号）。
        BatchId id() const { return id_; }

        // 有界等该批的真实完成回调进入 finishBatch（记录已置 finished，或已
        // 走推迟分支置 pendingHook）。等待期间不持队列锁；超时返回 false。
        bool waitForCompletionEntered(std::uint64_t timeoutMs) const;

      private:
        friend class QueueSet;
        PreRegistrationGate(QueueSet& owner, BatchId id, std::shared_ptr<BatchRecord> record)
            : owner_(owner), id_(id), record_(std::move(record)) {}
        QueueSet& owner_;
        BatchId id_ = 0;
        std::shared_ptr<BatchRecord> record_;
    };

  private:
    // 完成处理体（回调线程直调，进入时无锁）：按 §3.1 置态、置 finished、
    // notify_all；观察钩子在锁外调。Cancelled 粘住：原状态是 Cancelled 时
    // 不改写终态，只置 finished / gpu 时间（失败回调补 error 供诊断，§3.1）。
    void finishBatch(const std::shared_ptr<BatchRecord>& record, const Completion& c);

    // 快照：持锁时把记录字段拷进 BatchInfo；error.object 只给 Failed 批补
    // 本批 id（§3.5 快照点口径：Ok / Cancelled 的 error 不带 object）。
    static void snapshotLocked(const BatchRecord& record, BatchInfo& out);

    Device& device_;  // 只在 submit 入口查可用性（用例 8）；其它方法不碰设备
    Submitter submitter_;
    mutable std::mutex queueMutex_;  // 队列锁：批次记录的唯一写锁（三锁之一）
    std::condition_variable queueCv_;
    bool queueCreated_ = false;
    std::map<BatchId, std::shared_ptr<BatchRecord>> batches_;
    // 钩子契约（§3.5 / N3）：只给测试用，默认空，只有 test_support_access 能
    // 设。两个钩子都不得抛异常、不得回调进 QueueSet 的任何方法、只能在没有
    // 在途批次时设置。设置与读取都在队列锁内取副本，调用一律在锁外：
    //   - 完成观察钩子：finishBatch 置 finished 并 notify_all 之后以
    //     (BatchId, Completion) 调用（wait 返回不蕴含钩子已调）。
    //   - 完成事实变换钩子：回调入口（finishBatch 之前）把真实 Completion
    //     换成钩子返回的合成 Completion 再交给 finishBatch；真实回调链
    //     （块回收 → onDone → 置态）照常执行。
    //   - 变换钩子的类型是 std::function<Completion(const Completion&)>：不
    //     返回 Completion 的可调用对象存不进这个钩子（编译期拒绝）；调用点先
    //     判空，置空等于不变换。
    std::function<void(BatchId, const Completion&)> completionObserver_;
    std::function<Completion(const Completion&)> completionTransform_;
    // 登记前闸门钩子（只给测试用，默认空；契约见 PreRegistrationGate）。
    std::function<void(const PreRegistrationGate&)> preRegistrationHook_;
    // 推迟路径计数：登记段从记录里取走 pendingHook 的次数（只给测试读）。
    std::uint64_t deferredHookCount_ = 0;

    // 测试入口（friend test_support_access 专用）：持队列锁写钩子，防止与
    // 回调线程的锁内读取竞争。
    void setCompletionObserverForTest(std::function<void(BatchId, const Completion&)> hook);
    void setCompletionTransformForTest(std::function<Completion(const Completion&)> hook);
    void setPreRegistrationHookForTest(std::function<void(const PreRegistrationGate&)> hook);
    // 只读入口（锁内读）：推迟路径计数、当前批次记录数。
    std::uint64_t deferredHookCountForTest() const;
    std::size_t batchCountForTest() const;

    // ---- VD03 测试钩子（只给 test_support_access，默认路径不调用）。----
    // 注册一条合成批次记录（不碰设备/缓冲池/提交器），供隔离层做确定性测试：
    // 可控完成事件（合成 Completion 直驱 finishBatch）覆盖读前/中、提交后、
    // 等待中、迟到、重入。返回登记的批次号；未知/已存在 id 返 0。
    BatchId registerSyntheticBatchForTest(BatchState state, bool finished);
    // 用合成 Completion 驱动 finishBatch（等价完成回调已进入）：置态/置 finished/
    // notify_all，Cancelled 粘住。供可控完成事件测试；返回 false 表示 id 未知。
    bool driveCompletionForTest(BatchId id, const Completion& c);
    // 读 VD03 隔离记账快照（锁内读副本）：isolated/isolatedBytes/billingHeld/
    // addressReusable/cleanupCount/drained/explicitTerminated/generation。
    IsolationSnapshotForTest isolationSnapshotForTest(BatchId id) const;
};

// VD03 隔离记账快照（测试支撑类型；只给 test_support_access 与隔离层自测）。
struct IsolationSnapshotForTest {
    bool isolated = false;
    Bytes isolatedBytes = 0;
    bool billingHeld = false;
    bool addressReusable = false;
    unsigned cleanupCount = 0;
    bool drained = false;
    bool explicitTerminated = false;
    std::uint64_t generation = 0;
};

// ---------------------------------------------------------------------------
// VF02 异步预取有界队列 + 原槽补读判据（B2f）。
//
// 权威：architecture.md §9.3「异步预取」/§4「读取器：有界请求队列 + 固定个数
// 线程」/§7.6「旧读未停…隔离计费」/§11「校验不符…不再重试，本层失败」。已 ACCEPTED
// 的 Python 候选 vf02（vf02/ve02_prefetch/prefetch.py，逐位对照用）实现同一套纯
// 逻辑裁决。落点：runtime/queue.hpp（本段，与 VD03 取消隔离不同段）+ runtime/
// qwen4exp_prefetch.{hpp,cpp}（读取器 + 真实调用点）+ runtime/prefetch.cpp（纯
// 逻辑实现）+ runtime/runtime_vf02_selftest.cpp（轻量正确性自测）。
//
// 默认关（QWEN4EXP_VF02_PREFETCH 未设 = 0）：PrefetchController 的一切方法与字段
// 都不被既有路径触碰，v1 默认路径逐位不变。开启后提供「有界队列 + 撤销未领取旧
// 请求 + 原槽同步补读判据 + 真实排空回收 + 迟到写只清一次」的纯逻辑记账与裁决。
//
// 单一来源：不另造槽位记账（VE01 的 VESlot/VESlotPool 已定稿于 buffer.hpp）、
// 不另造取消状态机（VD03 的 BatchState/IsolationRecord 已定稿于 queue.hpp 上半
// 段）、不另造时钟（超时判据由调用方注入，本层只读注入值）。所有裁决纯记账：
// 不改槽位内容、不碰 GPU、不读墙钟。
//
// 与 Python 参考的位对齐：本层的裁决优先级（损坏 > 请求失效 > 旧读未停 > 在途
// 绑定 > 安全补读）、撤销只作用未领取、排空需 pending∧inflight 双空且读线程已
// 退出、迟到写只回收一次，逐条对应 prefetch.py 的 ve_assess_reread /
// BoundedReadQueue.cancel / PrefetchController.drain / note_late_write。
// ---------------------------------------------------------------------------

// 预取裁决码（与 Python PrefetchCode 同形；稳定字符串值供日志/报告引用）。
enum class PrefetchCode : std::uint8_t {
    Ok = 0,                       // 操作成功
    QueueFull,                    // 有界队列队满，入队被拒（多一字节也拒）
    EnqueueTimeout,               // 入队超时（预取不可用）
    ReaderExited,                 // 读线程已退出（预取不可用）
    RequestInvalid,               // 请求失效（已取消/已结束）——不得补读/重提
    NotClaimed,                   // 请求已被领取（在途），不可撤销
    CannotCancelInflight,         // 撤销撞上在途读（已领取）
    AlreadyCancelled,             // 撤销撞上已 CANCELLED（幂等，不计 CANCEL）
    NotDrained,                   // 队列尚有在途读/待处理，未真实排空
    SlotHasInflightWriter,        // 目标槽有在途写者，不得原槽补读
    SlotInflightBound,            // 目标槽有在途批次绑定，不得补读
    CorruptNotReread,             // 校验失败（损坏），不是预取不可用，不补读不重试
    IsolateAndBill,               // 旧读未停/归属不明，隔离并持续计费，零重写
    SafeReread,                   // 无旧写/无在途绑定/请求有效，原槽同步补读安全
    DoubleReclaim,                // 重复回收（回收只做一次）
    RequestNotFound,              // 未知请求 id
};
inline const char* prefetchCodeName(PrefetchCode c) {
    switch (c) {
        case PrefetchCode::Ok: return "prefetch_ok";
        case PrefetchCode::QueueFull: return "prefetch_queue_full";
        case PrefetchCode::EnqueueTimeout: return "prefetch_enqueue_timeout";
        case PrefetchCode::ReaderExited: return "prefetch_reader_exited";
        case PrefetchCode::RequestInvalid: return "prefetch_request_invalid";
        case PrefetchCode::NotClaimed: return "prefetch_not_claimed";
        case PrefetchCode::CannotCancelInflight: return "prefetch_cannot_cancel_inflight";
        case PrefetchCode::AlreadyCancelled: return "prefetch_already_cancelled";
        case PrefetchCode::NotDrained: return "prefetch_not_drained";
        case PrefetchCode::SlotHasInflightWriter: return "prefetch_slot_has_inflight_writer";
        case PrefetchCode::SlotInflightBound: return "prefetch_slot_inflight_bound";
        case PrefetchCode::CorruptNotReread: return "prefetch_corrupt_not_reread";
        case PrefetchCode::IsolateAndBill: return "prefetch_isolate_and_bill";
        case PrefetchCode::SafeReread: return "prefetch_safe_reread";
        case PrefetchCode::DoubleReclaim: return "prefetch_double_reclaim";
        case PrefetchCode::RequestNotFound: return "prefetch_request_not_found";
    }
    return "prefetch_unknown";
}

// 阶段标签（诊断用；与 Python STAGE_* 同口径）。
inline constexpr const char* kStagePrefetchEnqueue = "enqueue";
inline constexpr const char* kStagePrefetchCancel = "cancel";
inline constexpr const char* kStagePrefetchReread = "reread";
inline constexpr const char* kStagePrefetchDrain = "drain";
inline constexpr const char* kStagePrefetchRead = "read";

// 预取请求状态（architecture.md §7.6/§9.3；撤销只改自身状态，不写批次 finished）。
enum class PrefetchState : std::uint8_t {
    Queued,      // 已入队、未被领取（可撤销）
    Reading,     // 已被读线程领取、读进行中（不可撤销）
    Done,        // 读完成且校验通过、已通知
    Failed,      // 读失败/校验失败（损坏不掩盖，不补读不重试）
    Cancelled,   // 被撤销（未领取时撤销）
    Orphaned,    // 读线程退出时仍留在队里的未处理请求（隔离，不补读）
};
inline const char* prefetchStateName(PrefetchState s) {
    switch (s) {
        case PrefetchState::Queued: return "queued";
        case PrefetchState::Reading: return "reading";
        case PrefetchState::Done: return "done";
        case PrefetchState::Failed: return "failed";
        case PrefetchState::Cancelled: return "cancelled";
        case PrefetchState::Orphaned: return "orphaned";
    }
    return "unknown";
}

// 读线程动作（合成事件用；真实 I/O 由接入层驱动，本层只记账）。
enum class PrefetchReadEvent : std::uint8_t {
    Claim,      // 读线程领取请求（dequeue；从队里移除、置 READING、不可撤销）
    Complete,   // 读线程读出且校验通过（置 DONE、通知）
    Fail,       // 读线程读失败（置 FAILED）
    Corrupt,    // 读线程校验失败（置 FAILED、损坏不掩盖，不补读不重试）
    ReaderExit, // 读线程退出（仍留队里的未处理请求置 ORPHANED、隔离）
};
inline const char* prefetchReadEventName(PrefetchReadEvent e) {
    switch (e) {
        case PrefetchReadEvent::Claim: return "claim";
        case PrefetchReadEvent::Complete: return "complete";
        case PrefetchReadEvent::Fail: return "fail";
        case PrefetchReadEvent::Corrupt: return "corrupt";
        case PrefetchReadEvent::ReaderExit: return "reader_exit";
    }
    return "unknown";
}

// 事件种类（计数口径，VF02 项①「事件计数」）。
enum class PrefetchEventKind : std::uint8_t {
    Enqueue,            // 成功入队
    SubmitRejected,     // 队满，入队被拒（QUEUE_FULL）
    EnqueueTimeout,     // 入队超时（预取不可用）
    Cancel,             // 成功撤销一条未领取请求
    CancelRejected,     // 撤销撞在途读被拒（CANNOT_CANCEL_INFLIGHT）
    ReadBegin,          // 读线程领取并开始读
    ReadDone,           // 读完成且校验通过
    ReadFailed,         // 读失败（非校验）
    ReadCorrupt,        // 校验失败（损坏，不掩盖）
    LateWrite,          // 迟到写（旧读在撤销/退出后才返回）
    SafeReread,         // 原槽同步补读（安全，记原因）
    Isolate,            // 隔离并持续计费（零重写）
    Reclaim,            // 真实排空后回收（只做一次）
};
inline const char* prefetchEventKindName(PrefetchEventKind k) {
    switch (k) {
        case PrefetchEventKind::Enqueue: return "enqueue";
        case PrefetchEventKind::SubmitRejected: return "submit_rejected";
        case PrefetchEventKind::EnqueueTimeout: return "enqueue_timeout";
        case PrefetchEventKind::Cancel: return "cancel";
        case PrefetchEventKind::CancelRejected: return "cancel_rejected";
        case PrefetchEventKind::ReadBegin: return "read_begin";
        case PrefetchEventKind::ReadDone: return "read_done";
        case PrefetchEventKind::ReadFailed: return "read_failed";
        case PrefetchEventKind::ReadCorrupt: return "read_corrupt";
        case PrefetchEventKind::LateWrite: return "late_write";
        case PrefetchEventKind::SafeReread: return "safe_reread";
        case PrefetchEventKind::Isolate: return "isolate";
        case PrefetchEventKind::Reclaim: return "reclaim";
    }
    return "unknown";
}

// 可观察事件（计数用；detail 只作诊断，自测不断言其文本）。
struct PrefetchEvent {
    std::uint64_t seq = 0;             // 事件序号（从 1 起，单调）
    PrefetchEventKind kind = PrefetchEventKind::Enqueue;
    std::uint64_t request_id = 0;      // 关联请求 id（0 = 无关联，如补读/排空裁决）
    int slot_index = -1;               // 关联目标槽（-1 = 无关联）
    std::string detail;
};

// 一次预取操作（入队/撤销/补读判据/排空）的裁决（与 Python PrefetchDecision 同形）。
struct PrefetchDecision {
    Status code;                 // Ok / 分档后的预取码（见 prefetchCodeName）
    std::string stage;           // "enqueue" / "cancel" / "reread" / "drain" / "read"
    std::uint64_t request_id = 0;
    int slot_index = -1;
    std::string detail;
};

// 预取读请求（纯逻辑记账）。(layer, expert) 与 VE01 VESlot 槽位身份一致；slot_index
// 是执行线程预先选定的目标槽（读线程只读、不选槽，§4「读取器不占用槽位」——submit
// 只收执行线程给的 slot_index，不自行挑槽）。generation 是请求代号次（撤销后重投
// 新号，不重用旧号）。state 由读线程动作驱动；cancelled 与批次 finished 无关。
struct PrefetchRequest {
    std::uint64_t request_id = 0;
    int layer = 0;
    int expert = 0;
    int slot_index = 0;
    std::uint64_t generation = 0;
    PrefetchState state = PrefetchState::Queued;
    bool claimed = false;                 // 是否已被读线程领取（= state==Reading）
    bool write_published = false;         // 旧读是否已把结果写回（迟到写标记）
};

// 原槽补读准入裁决（三类：安全补读 / 隔离 / 损坏，VF 项①）。
enum class RereadVerdict : std::uint8_t {
    SafeReread,          // 三条件全满足：原槽同步补读安全（记原因）
    IsolateAndBill,      // 旧读未停/归属不明：隔离并持续计费，零重写
    CorruptNotReread,    // 校验失败（损坏）：不补读、不重试、不发布半结果
    RequestInvalid,      // 请求失效（已取消/已结束）：不得补读
};
inline const char* rereadVerdictName(RereadVerdict v) {
    switch (v) {
        case RereadVerdict::SafeReread: return "safe_reread";
        case RereadVerdict::IsolateAndBill: return "isolate_and_bill";
        case RereadVerdict::CorruptNotReread: return "corrupt_not_reread";
        case RereadVerdict::RequestInvalid: return "request_invalid";
    }
    return "unknown";
}

// 补读判据输入（architecture.md §9.3「无旧写、无在途绑定且请求有效才原槽同步补读」）。
// slot 为空指针 = 目标槽不存在（归属不明，隔离）；in_flight_writer 非空 = 有旧读
// 仍持有该槽（旧读未停）；slot->load == Failed = 校验损坏（损坏不掩盖优先）。
struct RereadContext {
    const VESlot* slot = nullptr;
    const void* in_flight_writer = nullptr;  // 非空 = 旧读未停（指向写者标识）
    bool request_valid = true;
    bool reader_exited = false;
    bool enqueue_timed_out = false;
    bool prefetch_unavailable = false;
};

// 补读判据裁决（带原因，VF 项①「安全补读与同步一致且有原因」）。
struct RereadAssessment {
    RereadVerdict verdict = RereadVerdict::IsolateAndBill;
    PrefetchCode code = PrefetchCode::IsolateAndBill;
    std::string stage = kStagePrefetchReread;
    int slot_index = -1;
    std::string detail;
};

// 预取计数快照（全部由事件流水派生，可逐位核对）。
struct PrefetchStats {
    std::uint64_t enqueued = 0;
    std::uint64_t submit_rejected = 0;
    std::uint64_t enqueue_timeout = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t cancel_rejected = 0;
    std::uint64_t read_done = 0;
    std::uint64_t read_failed = 0;
    std::uint64_t read_corrupt = 0;
    std::uint64_t late_writes = 0;
    std::uint64_t safe_rereads = 0;
    std::uint64_t isolates = 0;
    std::uint64_t reclaims = 0;
    std::uint64_t pending = 0;    // 当前队里待处理（QUEUED）请求数
    std::uint64_t inflight = 0;   // 当前在途读（READING）请求数
};

// 纯函数：原槽补读准入判据（architecture.md §9.3「预取不可用」第二条 + VF 项①）。
// 裁决优先级（先判最硬边界，绝不放宽）：
//   1. 损坏不掩盖（slot->load == Failed）→ CorruptNotReread
//   2. 请求失效（!request_valid）→ RequestInvalid
//   3. 旧读未停（in_flight_writer 非空）→ IsolateAndBill
//   4. 在途绑定 / 归属不明（slot 为空或 slot->inflight 非空）→ IsolateAndBill
//   5. 以上都不满足且请求有效 → SafeReread
// 只读 ctx 字段，不写任何槽位/请求状态；无 I/O、无时钟。
RereadAssessment veAssessReread(const RereadContext& ctx);

// 纯函数：真实排空才回收的前置判据（VF 项①「真实排空才回收」）。队列尚有 pending
// 或 inflight、或读线程未退出 → NotDrained；否则 Ok（可真实排空回收，回收只做一
// 次由 PrefetchController::drain 保证）。
PrefetchDecision veDrainReady(const std::vector<std::uint64_t>& pending_ids,
                              const std::vector<std::uint64_t>& inflight_ids,
                              bool reader_exited);

// 异步预取编排控制器（architecture.md §9.3「本波计算时读下一波」）。维护一个有界
// 队列、一组目标槽位（VE01 VESlot，只读引用）、读线程退出标志、事件流水与计数。
// 所有状态转移都是纯记账：不写槽位内容、不碰 GPU、不读墙钟；等待超时用调用方
// 注入的时钟值判（submitWithWatchdog）。
//
// 锁纪律：本类不持锁（纯记账，单写者 = 执行线程；读线程动作经 submit 的
// claimed 转移由调用方保证串行）。接入层若多线程并发调用，须自行加锁（§1.3）。
class PrefetchController {
  public:
    // capacity ≥ 1（有界队列容量）。非法 capacity → InvalidArgument(stage=
    // "prefetch")，控制器不建。构造不分配动态内存以外的资源；无设备/池依赖。
    PrefetchController(std::size_t capacity);
    PrefetchController(const PrefetchController&) = delete;
    PrefetchController& operator=(const PrefetchController&) = delete;
    PrefetchController(PrefetchController&&) = delete;
    PrefetchController& operator=(PrefetchController&&) = delete;
    ~PrefetchController();

    std::size_t capacity() const { return capacity_; }

    // ---- 入队（执行线程）----
    // 队满 → QueueFull（记 SubmitRejected，不入队、不静默截断，多一字节也拒）。
    // 成功 → 记 Enqueue。请求代号次 generation 由调用方给（撤销后重投用新号）。
    PrefetchDecision submit(const PrefetchRequest& req);

    // 带看门狗的入队：等待空位期间用注入时钟判超时（§8「条件等待均有期限」/
    // §9.3「入队超时」属预取不可用）。队满且 nextClockMs > deadlineMs →
    // EnqueueTimeout（记 EnqueueTimeout，属预取不可用）；否则与 submit 同口径
    // （队满直接拒 QueueFull）。本方法不真的等待，只比较注入的时钟值。
    PrefetchDecision submitWithWatchdog(const PrefetchRequest& req,
                                        std::uint64_t deadline_ms,
                                        std::uint64_t next_clock_ms);

    // ---- 撤销（执行线程，封住旧请求）----
    // 未领取 → 成功撤销（记 Cancel，置 CANCELLED、移出队）；已领取（在途）→
    // CannotCancelInflight（记 CancelRejected，等旧读真实返回，不改状态）；
    // 未知 → RequestNotFound；已终态/已撤销 → AlreadyCancelled（幂等，不计）。
    PrefetchDecision cancel(std::uint64_t request_id);

    // ---- 读线程动作（合成事件驱动；真实 I/O 由接入层驱动）----
    // 领取队头一条待处理请求：从 pending 移到 inflight、置 Reading、claimed=true。
    // 返回被领取的请求 id（供接入层驱动真实读）；队列空或读线程已退出 → 0。
    std::uint64_t readerClaim();

    // 对一条在途读做终态标记：仅接受已被领取的请求（未领取/非在途 → RequestInvalid，
    // 防迟到领取）。Complete → Done（可触发迟到写回收）；Fail/Corrupt → Failed
    // （损坏置槽 FAILED，不掩盖）。读已返回即从「在写哪个槽」登记移除。
    PrefetchDecision readerSettle(std::uint64_t request_id, PrefetchReadEvent event);

    // 读线程退出：仍 pending 的未处理请求置 Orphaned（隔离，不补读）；记一条
    // Isolate（每孤立一条记一次）。在途读不在此处理（读线程退出不等于在途读已
    // 返回）。退出后 readerExited() 为 true，是 drain 回收的前提之一。
    PrefetchDecision readerExit();

    // 迟到写：旧读在请求被撤销/孤立后才真实返回。只回收一次、只隔离计费、不重复
    // 终结、不触发二次补读。重复迟到写幂等（不再记事件）。请求仍在途 → RequestInvalid
    // （不是迟到写，走 readerSettle）。
    PrefetchDecision noteLateWrite(std::uint64_t request_id);

    // ---- 补读判据（执行线程，预取不可用时）----
    // 判是否预取不可用（读线程退出/入队超时/槽位仍 Reading），按 veAssessReread 出
    // 补读裁决；安全 → 记 SafeReread、隔离 → 记 Isolate、损坏 → 记 ReadCorrupt。
    // in_flight_writer 传 nullptr 表示显式无在途写者（覆盖 auto）；传非空表示显式
    // 有旧读未停。auto 时查本控制器登记的「读线程正在写哪个槽」。
    RereadAssessment assessAndReread(int layer, int slot_index, bool request_valid = true,
                                     const void* in_flight_writer = nullptr,
                                     bool prefetch_unavailable = false);

    // ---- 排空 / 回收 ----
    // 真实排空后回收（§7.6「只有读写及批次引用均已排空…且只做一次」）。先判
    // veDrainReady（pending 空 ∧ inflight 空 ∧ 读线程已退出）；未排空 → NotDrained
    // 不回收；已排空且未回收过 → 记 Reclaim、返 Ok；重复回收 → DoubleReclaim。
    PrefetchDecision drain();

    // ---- 只读查询 ----
    bool readerExited() const { return reader_exited_; }
    std::uint64_t pendingCount() const { return pending_.size(); }
    std::uint64_t inflightCount() const { return inflight_.size(); }
    bool queueDrained() const { return pending_.empty() && inflight_.empty(); }
    const std::vector<std::uint64_t>& pendingIds() const { return pending_; }
    const std::vector<std::uint64_t>& inflightIds() const { return inflight_; }
    const std::vector<PrefetchEvent>& events() const { return events_; }
    PrefetchStats stats() const;
    // 查某请求的当前状态（未知 id → Orphaned 之外返回 false；供接入层核对）。
    bool requestState(std::uint64_t request_id, PrefetchState* out) const;

  private:
    std::size_t capacity_;
    std::vector<std::uint64_t> pending_;        // 待处理请求 id（入队顺序）
    std::vector<std::uint64_t> inflight_;       // 在途读请求 id（领取顺序）
    std::vector<PrefetchRequest> members_;      // 请求登记表（登记顺序）
    std::vector<std::uint64_t> writer_of_;      // 读线程「正在写哪个槽」：下标 = 在
                                                 // inflight_ 序，值 = slot_index
    std::vector<std::uint64_t> late_writes_;    // 迟到写请求 id（去重，只回收一次）
    std::vector<std::uint64_t> corrupt_counted_slots_;  // 损坏计数去重（(layer,slot) 键）
    bool reader_exited_ = false;
    bool reclaimed_ = false;
    // 事件流水与计数。
    std::vector<PrefetchEvent> events_;
    std::uint64_t seq_ = 0;
    std::uint64_t c_enqueued_ = 0;
    std::uint64_t c_submit_rejected_ = 0;
    std::uint64_t c_enqueue_timeout_ = 0;
    std::uint64_t c_cancelled_ = 0;
    std::uint64_t c_cancel_rejected_ = 0;
    std::uint64_t c_read_done_ = 0;
    std::uint64_t c_read_failed_ = 0;
    std::uint64_t c_read_corrupt_ = 0;
    std::uint64_t c_late_writes_ = 0;
    std::uint64_t c_safe_rereads_ = 0;
    std::uint64_t c_isolates_ = 0;
    std::uint64_t c_reclaims_ = 0;

    // 查登记项（线性；成员数受队列容量约束，纯记账规模有界）。
    PrefetchRequest* find(std::uint64_t request_id);
    const PrefetchRequest* find(std::uint64_t request_id) const;
    // 事件记录。
    void emit(PrefetchEventKind kind, std::uint64_t request_id, int slot_index,
              const std::string& detail);
    // 重建「读线程正在写哪个槽」登记（与 inflight_ 平行）。在 inflight_ 变化后调用。
    void rebuildWriterOf();
};

// VF02 生产接线守卫：真实调用点（runtime/qwen4exp_prefetch.cpp 实现）。默认关
// （QWEN4EXP_VF02_PREFETCH 未设 = 0）：返回 false，调用方走 v1 现路径，逐位不变。
// 开启后：把下一波缺失专家的读请求投进有界队列、由固定读线程重叠本波计算与下一波
// 读取（§9.3「本波计算时读下一波」）。守卫只做「是否可受理」的前置判据：队满/
// 读线程退出/容量非法等确定性拒绝，不改任何引擎状态。
bool vf02PrefetchEnabled();

// 守卫入口：执行线程在分波边界调用，判断本波能否受理异步预取。可受理 → 返回
// true 并给出建议队列容量（波容量相关，调用方据此建 PrefetchController）；不
// 可受理（开关关/容量非法/读线程已退出）→ 返回 false，detail 给出原因。本入口
// 只读环境变量与控制器状态，不碰设备/缓冲池/批次，不改任何引擎状态。
bool vf02GuardAcceptWave(std::uint32_t wave_capacity, std::string* detail);

// 守卫入口：执行线程在撤销旧请求时调用，判断该请求能否被撤销（只作用未领取）。
// 可撤销 → 返回 true；已领取（在途）/读线程已退出 → 返回 false，detail 给出
// 原因（等旧读真实返回）。本入口只读控制器状态，不改任何引擎状态。
bool vf02GuardCancelRequest(std::uint64_t request_id, std::string* detail);

// VF02 生产接线：批次完成时的最小构造+驱动（B2f 生产接线）。由 QueueSet::finishBatch
// 在 VF02 开启时调用。默认关（QWEN4EXP_VF02_PREFETCH 未设 = 0）：直接返回，不改任何
// 引擎状态，逐位不变。开启后：构造 PrefetchController、入队一条读请求、读线程领取
// （claim）、排空（drain），证明「读取器被构造、入队/出队发生」。完整「本波计算与
// 下一波读取重叠」调度由 VF01/分波卡接（N2：assessAndReread 的 ctx.slot 恒 null，
// 损坏只能由接入层直调 veAssessReread 传真实 slot 触发；N3：损坏去重集合只增不减
// 仅诊断计数）。
void vf02WireOnBatchComplete(BatchId id, BatchState state);

}  // namespace rt

#endif  // RT_QUEUE_HPP
