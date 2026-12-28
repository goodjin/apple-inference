// E01 测试支撑（设计 §1.1 / §5.4 / §6）。
//
// 本头是纯 C++20，不含任何 Objective-C 类型。Metal 侧的实现（运行时编译 MSL、
// 直编测试内核）在 test_support.mm 里。
//
// 归属与隔离（设计 §5.4 / B3）：测试支撑自持测试 library 与 pipeline，测试内核
// **不经** PipelineCache::get、**不进** runtime_core 目标，也不污染生产路径的
// 编译计数。
//
// 在途制造方式（设计 §6 v5 的落地形态）：
//   测试内核是**纯有界自旋核** —— 自旋到编译期常量上界后写完成标记并正常退出。
//   宿主不写闸门字、不做握手、没有 RAII 守卫。
//   用例靠「提交后完成钩子还没来」判定「在途」，等真实完成用大于上界墙钟的超时。
//
// 设计 §6（v5）已改为纯有界自旋，本头与 v5 一致。下面保留当初「宿主放行不可靠」
// 的原因作为历史记录（当时的设计 §6 原文要求「自旋等 gate==0，宿主因果开关放行
// 才继续」）：
//   本机 Metal 端读 Shared 缓冲会命中 GPU 自己的缓存副本：核一旦读过那一行，
//   宿主后续的写（带 release 语义、刷 cache line、加屏障都试过）不会被 GPU 重新
//   取到；同一份 MSL 两次跑得出相反结果。宿主放行因此不可靠，改为纯有界自旋。
//   依据见 .runs/E01.runtime.01/gate-findings.md（探针 probe_gate_volatile_atomic /
//   probe_gate_barrier / probe_gate_ordering）。
//
// 上界常量与本机实测（.runs/E01.runtime.01/）：
//   cap = 6e8 次自旋；`device volatile uint*` 实参形式下本机速率约
//   3.0e7–5.0e7 次/秒 → 上界墙钟约 12–20 s（实测 14.4 s），落在设计 §6（v5）
//   要求的 [10 s, 120 s] 内。E01 自测只等真实完成，等待器超时取上界墙钟的
//   约 3 倍（60 s）；「特意等超时」的用例用 100 ms 量级的短超时（E02 落地）。
#ifndef RT_TEST_SUPPORT_HPP
#define RT_TEST_SUPPORT_HPP

#include "queue.hpp"
#include "runtime.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>

namespace rt {

// E02 批次层类型（定义在 queue.hpp）。本卡新增的测试后门要提到
// QueueSet::PreRegistrationGate（登记前闸门句柄）与批次计数的只读入口，
// 需要 QueueSet 的完整类型，故直接引该头（E02 自测本来就引它）。

// 测试后门（设计 §1.2 注：BufferPool 的三个 private 方法只给 Submitter、
// QueueSet、test_support_access 用）。核心头里只前置声明并授权为 friend。
struct test_support_access {
    // 直调 BufferPool 的 private 入口。
    static Status bufferBindForSubmit(BufferPool& pool, BufferId id, SubmissionId submit,
                                      Access access, std::string_view task = {});
    static Status bufferUnbindForSubmit(BufferPool& pool, BufferId id, SubmissionId submit,
                                        std::string_view task = {});
    static Status bufferOnLastComplete(BufferPool& pool, BufferId id, SubmissionId submit,
                                        std::string_view task = {});
    // 直调 Device 的 private 入口（测试支撑要自己编 MSL，需要原生设备）。
    static void* deviceNative(Device& device);
    static Bytes deviceMaxBufferLength(Device& device);
    // 直调 Kernel 的 private 构造（测试支撑直编的原生句柄 → rt::Kernel）。
    static Kernel makeKernel(std::shared_ptr<void> handle);
    // 给 QueueSet 装只给测试用的完成观察钩子（设计 §10.2 用例 3：数回调次数、
    // 读 rawStatus；生产路径不设置）。
    static void setQueueCompletionObserver(
        QueueSet& queueSet,
        std::function<void(BatchId, const Completion&)> observer);
    // 给 QueueSet 装只给测试用的完成事实变换钩子（设计 §3.5，v5.1：把回调
    // 送来的 Completion 换成合成 Completion 再走真实 finishBatch 链；用于
    // 失败回调路径的确定性测试与取消粘住验证）。
    static void setQueueCompletionTransform(
        QueueSet& queueSet, std::function<Completion(const Completion&)> transform);
    // 给 QueueSet 装只给测试用的登记前闸门钩子（设计 §3.2：submitOnce 成功
    // 返回后、取队列锁登记之前调用；钩子里可等「该批的真实完成回调已进入
    // finishBatch」，用来确定性覆盖「回调早于登记」这条路径）。
    static void setQueuePreRegistrationHook(
        QueueSet& queueSet,
        std::function<void(const QueueSet::PreRegistrationGate&)> hook);
    // 只读入口（锁内读）：登记段走过推迟路径的次数、当前批次记录数。
    static std::uint64_t queueDeferredHookCount(QueueSet& queueSet);
    static std::size_t queueBatchCount(QueueSet& queueSet);
    // VD03 测试钩子：注册合成批次 / 驱合成完成 / 读隔离记账快照（默认路径不调用）。
    static BatchId registerSyntheticBatch(QueueSet& queueSet, BatchState state,
                                                    bool finished);
    static bool driveCompletion(QueueSet& queueSet, BatchId id,
                                const Completion& completion);
    static IsolationSnapshotForTest isolationSnapshot(QueueSet& queueSet,
                                                                BatchId id);
};

namespace test_support {

// 自旋核的编译期自旋上界（自旋次数）。
inline constexpr std::uint64_t kSpinCap = 600000000ull;

// 块内字的下标（偏移以 4 字节为单位；三个字都在同一块里，一次提交只绑这一块）。
inline constexpr std::uint32_t kSpinWordIndex = 0;      // 自旋读的字（无握手，保持为 0）
inline constexpr std::uint32_t kResultWordIndex = 1;     // 结果字：核写完成标记
inline constexpr std::uint32_t kSpinCountWordIndex = 2;  // 自旋次数：核写

// 完成标记：自旋核正常退出（撞上界）时写这个值。
inline constexpr std::uint32_t kCompletedMarker = 42u;

// 自测等待器超时（毫秒）。取自旋上界墙钟的 3 倍（主管定案：上界墙钟实测 14.4 s，
// 机器忙时 19.9 s → 60 s），机器忙时自旋会变慢，留出余量，这样「在途」断言之后
// 等的是真实完成，不会误判成超时失败。需要「特意等超时」的用例另取 100 ms 量级的
// 短超时。
inline constexpr std::uint64_t kCompletionWaitMs = 60000;

// 「特意等超时」用例的短超时档（设计 §6 v5 第三条：短超时必须紧跟在提交之后
// 开始；自旋上界墙钟 ≥10 s，远大于从提交到短超时结束的时间，所以必然超时）。
// 短超时档（特意等超时的用例用）：设计上界墙钟的保守下界是 10 s（设计 §6 第 1 条），
// 短超时必须远小于它，「等超时」才是确定的（§6 第 3 条）。改 kSpinCap 时一并核这条。
inline constexpr std::uint64_t kShortWaitTimeoutMs = 100;
static_assert(kShortWaitTimeoutMs <= 1000,
              "短超时档必须远小于上界墙钟的保守下界（10 s）");

// 完成钩子 + 带超时的等待器（设计 §1.1 / §3.4 G5）。
class CompletionWaiter {
  public:
    // 完成钩子：交给 Submitter::submitOnce 的 onDone。
    void onDone(const Completion& completion);

    // 等完成钩子；超时返 false。
    bool waitFor(std::uint64_t timeoutMs);

    bool completed() const;
    const Completion& completion() const;

  private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool done_ = false;
    Completion completion_{};
};

// 直编测试内核 → rt::Kernel（设计 §5.4：不经 PipelineCache）。
//   compileSpinKernel：纯有界自旋核（自旋到上界后写完成标记并正常退出）。
//   compileQuickKernel：立即写完成标记并退出的核（用于「正常完成」路径）。
//   compileCopyWordKernel：把源块结果字拷到输出块结果字的核（E02 用例 1/2 的
//     第二批，Read 源块 + Write 输出块，E02 落地）。
// 失败按设计 §4 归类：stage="pipeline"。
Status compileSpinKernel(Device& device, Kernel& out, std::string_view task = {});
Status compileQuickKernel(Device& device, Kernel& out, std::string_view task = {});
Status compileCopyWordKernel(Device& device, Kernel& out, std::string_view task = {});

// 读 GPU 写过的字之前刷掉 CPU 侧的 cache line（保证读到命令缓冲完成边界上的值）。
void flushSharedCacheLine(const void* addr);

}  // namespace test_support
}  // namespace rt

#endif  // RT_TEST_SUPPORT_HPP
