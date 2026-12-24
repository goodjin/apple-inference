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
};

}  // namespace rt

#endif  // RT_QUEUE_HPP
