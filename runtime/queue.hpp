// E02 批次层（QueueSet：单队列的提交 / 完成 / 等待）与纯函数错误分档。
//
// 权威设计：docs/engine/design/E-runtime-core.md（v5）。本卡（E02.core.01）
// 实现 §1.2 的 QueueSet 形状、§3.0–§3.5 与 §10.2 的用例 1/2/3/4/7/9。
// 不做：cancel（BatchState::Cancelled 只声明不落，用例 5/6 与失败回调的
// 合成测试归下一张卡 E02.cancel.01）、多队列（E02.multiqueue.01）、
// PipelineCache（E03）。也不改 E01 自测（它直测提交原语，是下层单测）。
//
// 与 E01 的分工（§3.0）：QueueSet = 批次记账 + 转调 Submitter::submitOnce。
// 编码 / commit / 回调注册 / 提交号分配都只在 E01 的原语里做一次，这里
// 不重复实现；onDone 只做记账与通知，回调里不得再提交（§1.3）。
//
// 锁纪律（§1.3）：三把锁（池 / 提交器 / 队列）任何路径不同时持两把。
//   - submit 在调 submitOnce 时不持队列锁；
//   - finishBatch（回调线程进入，无锁进入）只拿队列锁，绝不碰池锁；
//   - wait 用条件变量等待，等待期间不持锁，绝不调 waitUntilCompleted。
//
// 批次号 = 提交号（§1.2）：submit 返回的 BatchId 就是 submitOnce 的
// SubmissionId，单调从 1 起。
#ifndef RT_QUEUE_HPP
#define RT_QUEUE_HPP

#include "runtime.hpp"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace rt {

// 批次状态机（§3.1）。本卡的落法：Committed 在 submit 返回前、Completed /
// Failed 只由完成回调置；Cancelled 本卡没有任何代码路径写入。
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
// stage 一律 "queue"；object / task 不在此填（快照点按批次 id 补 object）。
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

    // 创建唯一的队列。首次调用返回 1；再次调用返回 0（0 = 无效队列 id）。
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

    // 等到批次真实完成或超时（§3.3）。等待用条件变量，等待期间不持锁（§3.4）。
    //   完成 → Ok；失败 → out.error（object=本批 id）；取消 → Cancelled；
    //   超时 → Timeout（retryable=true，object=本批 id）并填当前快照；
    //   未知批次 → NotFound（stage="queue"，object=id）。
    Status wait(BatchId id, std::uint64_t timeoutMs, BatchInfo& out);

    // 当前快照，不等待。未知批次 → NotFound（stage="queue"，object=id）。
    Status batchInfo(BatchId id, BatchInfo& out) const;

  private:
    friend struct test_support_access;  // 只开 §10.2 用例 3 的观察钩子入口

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

    // 快照：持锁时把记录字段拷进 BatchInfo，并把 error.object 填成本批 id。
    static void snapshotLocked(const BatchRecord& record, BatchInfo& out);

    // 完成处理体（回调线程直调，进入时无锁）：按 §3.1 置态、置 finished、
    // notify_all；观察钩子在锁外调。
    void finishBatch(const std::shared_ptr<BatchRecord>& record, const Completion& c);

    Submitter submitter_;
    mutable std::mutex queueMutex_;  // 队列锁：批次记录的唯一写锁（三锁之一）
    std::condition_variable queueCv_;
    bool queueCreated_ = false;
    std::map<BatchId, std::shared_ptr<BatchRecord>> batches_;
    // §10.2 用例 3 的完成观察钩子（只给测试）：finishBatch 置 finished 之后
    // 以 (BatchId, Completion) 调用；默认空，只有 test_support_access 能设。
    std::function<void(BatchId, const Completion&)> completionObserver_;
};

}  // namespace rt

#endif  // RT_QUEUE_HPP
