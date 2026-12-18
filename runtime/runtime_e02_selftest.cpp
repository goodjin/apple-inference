// E02 自测主体（设计 §10.2 的用例 1/2/3/4/7/9 + 设计 §7 的退出码）。
//
// 权威设计：docs/engine/design/E-runtime-core.md（v5 定稿）。本文件只测 E02
// 批次层：rt::QueueSet 的提交 / 完成 / 等待与 rt::classify 的错误分档。不测
// 取消、失败回调合成与设备注入缝（§10.2 用例 5/6/8，归 E02.cancel.01），不改
// E01 自测（§3.0：E01 自测直测提交原语，是下层单测）。
//
// 用例名里的数字对应设计 §10.2 的编号；表驱动、退出码 0/2/4/5（设计 §7）：
//   0 = 全过；2 = 未知用例名（用法错误）；4 = 有失败；5 = 无用例。
// 退出码取自 src/exit_codes.h（不改该文件）。
//
// GPU 用例须真实后端（设计 §7 / verification.md）：本文件打印设备名与
// deviceKey，设备不可用时显式失败，不做 CPU 回退。
//
// 断言口径（设计 §10 / N25）：不断言 message 文本；队列层方法（submit/wait/
// batchInfo）按 E01 口径——失败断言 code/stage/object/retryable，成功状态
// （ok()）不填 stage 故不校验。classify 按 §3.5 表所有行 stage 都是 "queue"
//（含 Completed→Ok 行），对它单独断 stage。
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::Access;
using rt::BatchId;
using rt::BatchInfo;
using rt::BufferDesc;
using rt::BufferId;
using rt::Bytes;
using rt::Completion;
using rt::Device;
using rt::Dispatch;
using rt::Kernel;
using rt::KernelArgDesc;
using rt::QueueId;
using rt::Status;

const char* kTask = "runtime_e02_selftest";

// 块大小：8192 B（2048 个 uint32），只用结果字与自旋计数字两个下标。
constexpr Bytes kBlockBytes = 8192;

// 用例 1/2 的种子（A=共享块结果字初值，C=输出块结果字初值）：
// 共享块被批 1（自旋核）写成 42；输出块只被批 2（拷贝核）写。
constexpr std::uint32_t kSeedA = 1000;
constexpr std::uint32_t kSeedC = 7;

// 用例表项：一个用例的名字 + 跑它的函数 + 是否带闸门核。
//
// usesGate=true 的用例要等自旋核转到上界才完成，单条约花上界墙钟（设计 §6）。
struct Case {
    const char* name;
    bool usesGate;
    bool (*run)(std::string& failure);
};

int g_failures = 0;
int g_ran = 0;

// ---- 断言小工具 -------------------------------------------------------

bool check(bool cond, const char* what, std::string& failure) {
    if (cond) return true;
    failure = what;
    return false;
}

bool check(bool cond, const std::string& what, std::string& failure) {
    if (cond) return true;
    failure = what;
    return false;
}

// E01 口径：失败状态断言 code 与 stage；成功状态（Ok）不填 stage，不校验。
bool checkStatus(const Status& s, rt::Status::Code code, const char* stage, const char* what,
                 std::string& failure) {
    if (s.code != code) {
        failure = std::string(what) + ": expected code=" +
                  std::to_string(static_cast<int>(code)) + " got=" +
                  std::to_string(static_cast<int>(s.code));
        return false;
    }
    if (code != rt::Status::Code::Ok && stage != nullptr && s.stage != stage) {
        failure = std::string(what) + ": expected stage=" + stage + " got=" + s.stage;
        return false;
    }
    return true;
}

// classify 专用：§3.5 表所有行 stage 都是 "queue"（含 Ok 行），并断 retryable。
bool checkClassify(const Status& s, rt::Status::Code code, bool retryableExpected,
                   const std::string& what, std::string& failure) {
    if (s.code != code) {
        failure = what + ": expected code=" + std::to_string(static_cast<int>(code)) +
                  " got=" + std::to_string(static_cast<int>(s.code));
        return false;
    }
    if (s.stage != "queue") {
        failure = what + ": expected stage=queue got=" + s.stage;
        return false;
    }
    if (s.retryable() != retryableExpected) {
        failure = what + ": expected retryable=" + (retryableExpected ? "true" : "false") +
                  " got=" + (s.retryable() ? "true" : "false");
        return false;
    }
    return true;
}

// ---- 共享上下文 -------------------------------------------------------

// 每个用例各自建一套设备 / 池 / 队列（用例之间互不影响计数）。
//
// 成员声明顺序不得调整：device → pool → queues → 三个测试内核，析构按逆序进行
//（队列先于池先于设备释放）；带自旋核的用例等真实完成后才出作用域（§6）。
struct QueueFixture {
    Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    Kernel spinKernel;   // 纯有界自旋核（制造 ≥10 s 的在途窗口）
    Kernel quickKernel;  // 立即完成核（正常完成路径）
    Kernel copyKernel;   // 拷贝结果字核（用例 1/2 的批 2）

    QueueFixture()
        : pool(device), queues(device, pool) {
        rt::test_support::compileSpinKernel(device, spinKernel, kTask);
        rt::test_support::compileQuickKernel(device, quickKernel, kTask);
        rt::test_support::compileCopyWordKernel(device, copyKernel, kTask);
    }
};

struct Block {
    BufferId id = 0;
    void* cpu = nullptr;
    std::uint32_t* words = nullptr;  // Shared 内存按 uint32 读
};

bool allocateBlock(QueueFixture& f, Block& out, std::string& failure) {
    BufferDesc desc;
    desc.bytes = kBlockBytes;
    desc.access = Access::ReadWrite;
    Bytes gotBytes = 0;
    const Status s = f.pool.allocate(desc, out.id, out.cpu, gotBytes, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;
    if (!check(out.id != 0 && out.cpu != nullptr, "allocate returned null block", failure)) {
        return false;
    }
    out.words = static_cast<std::uint32_t*>(out.cpu);
    return true;
}

// 单缓冲单线程的 dispatch 几何。
Dispatch unitDispatch() {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = 1;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

KernelArgDesc bufferArg(BufferId id, Access access) {
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

// 提交前后池计数必须逐字段一致（被拒提交不得碰缓冲池）。
bool statsEqual(const rt::BufferStats& before, const rt::BufferStats& after, const char* what,
                std::string& failure) {
    if (before.liveBytes == after.liveBytes && before.liveCount == after.liveCount &&
        before.idleBytes == after.idleBytes && before.idleCount == after.idleCount &&
        before.inFlightBytes == after.inFlightBytes &&
        before.inFlightCount == after.inFlightCount && before.allocCount == after.allocCount &&
        before.freeCount == after.freeCount && before.reuseHits == after.reuseHits &&
        before.peakBytes == after.peakBytes) {
        return true;
    }
    failure = what;
    return false;
}

// 用例 1/2 共用的构造：同一共享块先后绑两批（批 1 自旋核 RW，批 2 拷贝核
// Read+Write），输出块只被批 2 绑。两块同尺寸 8192 B 来自同一个桶——v5 池对
// 同尺寸块用桶复用，两块同时 live 各自独立，构造与用例 1 完全同型。
struct SharedPair {
    Block shared;
    Block out;
    BatchId first = 0;
    BatchId second = 0;
};

bool submitTwoBatches(QueueFixture& f, QueueId queue, SharedPair& pair, std::string& failure) {
    if (!allocateBlock(f, pair.shared, failure)) return false;
    if (!allocateBlock(f, pair.out, failure)) return false;
    pair.shared.words[rt::test_support::kResultWordIndex] = kSeedA;
    pair.shared.words[rt::test_support::kResultWordIndex + 1] = 0;  // 自旋计数字清零
    pair.out.words[rt::test_support::kResultWordIndex] = kSeedC;

    std::vector<KernelArgDesc> spinArgs{bufferArg(pair.shared.id, Access::ReadWrite)};
    const Status s1 = f.queues.submit(queue, spinArgs, f.spinKernel, unitDispatch(), pair.first,
                                      kTask);
    if (!checkStatus(s1, rt::Status::Code::Ok, "queue", "submit batch1", failure)) return false;
    if (!check(pair.first != 0, "submit batch1 returned batch id 0", failure)) return false;

    std::vector<KernelArgDesc> copyArgs{bufferArg(pair.shared.id, Access::Read),
                                        bufferArg(pair.out.id, Access::Write)};
    const Status s2 = f.queues.submit(queue, copyArgs, f.copyKernel, unitDispatch(), pair.second,
                                      kTask);
    if (!checkStatus(s2, rt::Status::Code::Ok, "queue", "submit batch2", failure)) return false;
    if (!check(pair.second == pair.first + 1, "batch ids are not consecutive", failure)) {
        return false;
    }
    return true;
}

// ---- 用例 1/2/3/4/7/9（设计 §10.2）-----------------------------------

// 1. same_buffer_two_batches：同一共享块先后绑两批，同队列串行执行。
//    批 2 提交后立刻断言输出块仍是初值 C（在途窗口，§3.2）：批 1 是自旋核
//    （上界墙钟 ≥10 s），此刻不可能完成；若批 2 抢跑，它会把共享块初值 A 拷进
//    输出块，断言即失败。随后逐批等真实完成：两批 Ok/finished/Completed，
//    终值 输出=42（拷自共享块）、共享=42（自旋核写的完成标记）。
bool runSameBufferTwoBatches(std::string& failure) {
    QueueFixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
        return false;
    }

    SharedPair pair;
    if (!submitTwoBatches(f, 1, pair, failure)) return false;

    const std::uint32_t outNow = pair.out.words[rt::test_support::kResultWordIndex];
    if (!check(outNow == kSeedC,
              "out word changed while batch1 in flight (batch2 ran ahead): got " +
                  std::to_string(outNow),
              failure)) {
        return false;
    }

    BatchInfo info1;
    const Status w1 = f.queues.wait(pair.first, rt::test_support::kCompletionWaitMs, info1);
    if (!checkStatus(w1, rt::Status::Code::Ok, "queue", "wait batch1", failure)) return false;
    if (!check(info1.finished, "batch1 not finished after wait", failure)) return false;
    if (!check(info1.state == rt::BatchState::Completed, "batch1 state is not Completed",
               failure)) {
        return false;
    }

    BatchInfo info2;
    const Status w2 = f.queues.wait(pair.second, rt::test_support::kCompletionWaitMs, info2);
    if (!checkStatus(w2, rt::Status::Code::Ok, "queue", "wait batch2", failure)) return false;
    if (!check(info2.finished, "batch2 not finished after wait", failure)) return false;
    if (!check(info2.state == rt::BatchState::Completed, "batch2 state is not Completed",
               failure)) {
        return false;
    }

    if (!check(pair.out.words[rt::test_support::kResultWordIndex] ==
                   rt::test_support::kCompletedMarker,
               "out word is not the copied marker", failure)) {
        return false;
    }
    if (!check(pair.shared.words[rt::test_support::kResultWordIndex] ==
                   rt::test_support::kCompletedMarker,
               "shared word is not the spin marker", failure)) {
        return false;
    }
    return true;
}

// 2. same_buffer_two_batches_inflight：与用例 1 同型，但只等批 2。同队列串行
//   （§3.4）⇒ 批 2 完成蕴含批 1 完成；若批 2 抢先执行，输出块此刻是 A 不是 42。
//    再等批 1（应立即返回）核对两批 finished/Completed 与共享块终值。
bool runSameBufferTwoBatchesInflight(std::string& failure) {
    QueueFixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
        return false;
    }

    SharedPair pair;
    if (!submitTwoBatches(f, 1, pair, failure)) return false;

    BatchInfo info2;
    const Status w2 = f.queues.wait(pair.second, rt::test_support::kCompletionWaitMs, info2);
    if (!checkStatus(w2, rt::Status::Code::Ok, "queue", "wait batch2", failure)) return false;
    if (!check(info2.finished, "batch2 not finished after wait", failure)) return false;
    if (!check(info2.state == rt::BatchState::Completed, "batch2 state is not Completed",
               failure)) {
        return false;
    }
    const std::uint32_t outNow = pair.out.words[rt::test_support::kResultWordIndex];
    if (!check(outNow == rt::test_support::kCompletedMarker,
              "out word wrong when batch2 finished (serialization violated): got " +
                  std::to_string(outNow),
              failure)) {
        return false;
    }

    BatchInfo info1;
    const Status w1 = f.queues.wait(pair.first, rt::test_support::kCompletionWaitMs, info1);
    if (!checkStatus(w1, rt::Status::Code::Ok, "queue", "wait batch1", failure)) return false;
    if (!check(info1.finished, "batch1 not finished after batch2 finished", failure)) {
        return false;
    }
    if (!check(info1.state == rt::BatchState::Completed, "batch1 state is not Completed",
               failure)) {
        return false;
    }
    if (!check(pair.shared.words[rt::test_support::kResultWordIndex] ==
                   rt::test_support::kCompletedMarker,
               "shared word is not the spin marker", failure)) {
        return false;
    }
    return true;
}

// 3. completed_handler_fires_once：完成观察钩子恰触发一次、批次号正确（覆盖
//    「回调早于登记」路径）、rawStatus==4（§3.1 待核验项收口：观察到别的值在
//    此判失败并原样报出）、completed 为真；batchInfo 终态 Completed。
bool runCompletedHandlerFiresOnce(std::string& failure) {
    QueueFixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
        return false;
    }

    // 局部钩子状态；观察者必须在提交前设置（QueueSet 在提交时读观察者）。
    struct HookState {
        std::mutex mutex;
        std::vector<BatchId> ids;
        std::vector<std::int64_t> rawStatus;
        std::vector<bool> completed;
    } hook;
    rt::test_support_access::setQueueCompletionObserver(
        f.queues, [&hook](BatchId id, const Completion& c) {
            std::lock_guard<std::mutex> lock(hook.mutex);
            hook.ids.push_back(id);
            hook.rawStatus.push_back(c.rawStatus);
            hook.completed.push_back(c.completed);
        });

    Block block;
    if (!allocateBlock(f, block, failure)) return false;
    std::vector<KernelArgDesc> args{bufferArg(block.id, Access::ReadWrite)};
    BatchId batch = 0;
    const Status s = f.queues.submit(1, args, f.quickKernel, unitDispatch(), batch, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submit", failure)) return false;

    BatchInfo info;
    const Status w = f.queues.wait(batch, rt::test_support::kCompletionWaitMs, info);
    if (!checkStatus(w, rt::Status::Code::Ok, "queue", "wait", failure)) return false;
    if (!check(info.finished, "batch not finished after wait", failure)) return false;
    if (!check(info.state == rt::BatchState::Completed, "batch state is not Completed",
               failure)) {
        return false;
    }

    std::size_t calls = 0;
    BatchId hookId = 0;
    std::int64_t raw = -1;
    bool completed = false;
    {
        std::lock_guard<std::mutex> lock(hook.mutex);
        calls = hook.ids.size();
        if (calls == 1) {
            hookId = hook.ids[0];
            raw = hook.rawStatus[0];
            completed = hook.completed[0];
        }
    }
    if (!check(calls == 1, "completion observer fired " + std::to_string(calls) + " times",
               failure)) {
        return false;
    }
    if (!check(hookId == batch, "observer batch id does not match submit out id", failure)) {
        return false;
    }
    if (!check(raw == 4,
              "observer rawStatus expected 4 (Completed), got " + std::to_string(raw),
              failure)) {
        return false;
    }
    if (!check(completed, "observer completion flag is false", failure)) return false;

    BatchInfo finalInfo;
    const Status bi = f.queues.batchInfo(batch, finalInfo);
    if (!checkStatus(bi, rt::Status::Code::Ok, "queue", "batchInfo", failure)) return false;
    if (!check(finalInfo.state == rt::BatchState::Completed,
               "batchInfo state is not Completed", failure)) {
        return false;
    }
    if (!check(block.words[rt::test_support::kResultWordIndex] ==
                   rt::test_support::kCompletedMarker,
               "quick kernel marker missing", failure)) {
        return false;
    }
    return true;
}

// 4. wait_timeout_expected：提交自旋核后紧跟 100 ms 短超时等待（§6 规则 3：
//    等待必须紧跟提交；上界墙钟下界 10 s 远大于「提交到等待结束」的时间，
//    超时是预期路径）。断言 Timeout 可重试、对象为本批 id、快照未完成且处于
//    Committed；随后等真实完成再拆（§6：用过自旋核的用例必须等真实完成）。
bool runWaitTimeoutExpected(std::string& failure) {
    QueueFixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
        return false;
    }

    Block block;
    if (!allocateBlock(f, block, failure)) return false;
    std::vector<KernelArgDesc> args{bufferArg(block.id, Access::ReadWrite)};
    BatchId batch = 0;
    const Status s = f.queues.submit(1, args, f.spinKernel, unitDispatch(), batch, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submit", failure)) return false;

    BatchInfo info;
    const Status t = f.queues.wait(batch, rt::test_support::kShortWaitTimeoutMs, info);
    if (!checkStatus(t, rt::Status::Code::Timeout, "queue", "short wait", failure)) return false;
    if (!check(t.object == batch, "timeout status object is not the batch id", failure)) {
        return false;
    }
    if (!check(t.retryable(), "timeout status is not retryable", failure)) return false;
    if (!check(!info.finished, "in-flight batch reported finished", failure)) return false;
    if (!check(info.state == rt::BatchState::Committed, "in-flight state is not Committed",
               failure)) {
        return false;
    }

    BatchInfo done;
    const Status w = f.queues.wait(batch, rt::test_support::kCompletionWaitMs, done);
    if (!checkStatus(w, rt::Status::Code::Ok, "queue", "final wait", failure)) return false;
    if (!check(done.finished, "batch not finished after final wait", failure)) return false;
    if (!check(done.state == rt::BatchState::Completed, "batch state is not Completed",
               failure)) {
        return false;
    }
    return true;
}

// 7. empty_kernel_rejected：空核与零维 dispatch 都在碰缓冲池之前被拒
//   （§3.4/G9）：InvalidArgument、stage="queue"、不产生批次号、池计数不变。
//    另对 classify 做 §3.5 表穷举：已知码 0..12 + 未知码 999（rawStatus 取非
//    Completed 的 5=Error）；Completed(4) 压过任何 errorCode → Ok。
bool runEmptyKernelRejected(std::string& failure) {
    QueueFixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
        return false;
    }

    Block block;
    if (!allocateBlock(f, block, failure)) return false;
    const rt::BufferStats before = f.pool.stats();

    const Kernel empty;  // 空句柄：operator bool 为 false
    std::vector<KernelArgDesc> args{bufferArg(block.id, Access::ReadWrite)};
    BatchId out = 0;
    const Status s1 = f.queues.submit(1, args, empty, unitDispatch(), out, kTask);
    if (!checkStatus(s1, rt::Status::Code::InvalidArgument, "queue", "empty kernel submit",
                     failure)) {
        return false;
    }
    if (!check(out == 0, "empty kernel submit produced a batch id", failure)) return false;

    Dispatch zero = unitDispatch();
    zero.groupsPerGrid[0] = 0;  // 任一维 0 都拒绝；取第 0 维
    BatchId out2 = 0;
    const Status s2 = f.queues.submit(1, args, f.quickKernel, zero, out2, kTask);
    if (!checkStatus(s2, rt::Status::Code::InvalidArgument, "queue",
                     "zero-dimension dispatch submit", failure)) {
        return false;
    }
    if (!check(out2 == 0, "zero-dimension submit produced a batch id", failure)) return false;

    if (!statsEqual(before, f.pool.stats(), "pool stats changed after rejected submits",
                    failure)) {
        return false;
    }

    // §3.5 表（数字写死在这里与实现对拍：Timeout=2、OutOfMemory=8、
    // DeviceRemoved=11；其余含未知码 → Internal 不可重试）。
    for (std::uint64_t errorCode = 0; errorCode <= 12; ++errorCode) {
        rt::Status::Code expected = rt::Status::Code::Internal;
        bool retryableExpected = false;
        if (errorCode == 2) {
            expected = rt::Status::Code::Timeout;
            retryableExpected = true;
        } else if (errorCode == 8) {
            expected = rt::Status::Code::OutOfMemory;
            retryableExpected = true;
        } else if (errorCode == 11) {
            expected = rt::Status::Code::DeviceLost;
            retryableExpected = false;
        }
        const Status c = rt::classify(5, errorCode);
        if (!checkClassify(c, expected, retryableExpected,
                           "classify(status=5, error=" + std::to_string(errorCode) + ")",
                           failure)) {
            return false;
        }
    }
    const Status unknown = rt::classify(5, 999);
    if (!checkClassify(unknown, rt::Status::Code::Internal, false,
                       "classify(status=5, error=999)", failure)) {
        return false;
    }

    // §3.5 首行：Completed(4) 是完成事实，压过任何 errorCode → Ok，stage="queue"。
    const Status c42 = rt::classify(4, 2);
    if (!checkClassify(c42, rt::Status::Code::Ok, false, "classify(status=4, error=2)",
                       failure)) {
        return false;
    }
    const Status c4999 = rt::classify(4, 999);
    if (!checkClassify(c4999, rt::Status::Code::Ok, false, "classify(status=4, error=999)",
                       failure)) {
        return false;
    }
    return true;
}

// 9. multiqueue_rejected：单队列集合——createQueue 首次返 1、再次返 0；
//    queue=2/0 的提交被拒（object=2）；未知批次 wait/batchInfo 返 NotFound
//    且 object 为查询 id。
bool runMultiqueueRejected(std::string& failure) {
    QueueFixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue("e02_selftest") == 1,
              "first createQueue did not return 1", failure)) {
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 0, "second createQueue did not return 0",
               failure)) {
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 0, "third createQueue did not return 0",
               failure)) {
        return false;
    }

    Block block;
    if (!allocateBlock(f, block, failure)) return false;
    const rt::BufferStats before = f.pool.stats();

    std::vector<KernelArgDesc> args{bufferArg(block.id, Access::ReadWrite)};
    BatchId out2 = 0;
    const Status s2 = f.queues.submit(2, args, f.quickKernel, unitDispatch(), out2, kTask);
    if (!checkStatus(s2, rt::Status::Code::InvalidArgument, "queue", "submit on queue 2",
                     failure)) {
        return false;
    }
    if (!check(s2.object == 2, "queue-2 rejection object is not 2", failure)) return false;
    if (!check(out2 == 0, "queue-2 submit produced a batch id", failure)) return false;

    BatchId out0 = 0;
    const Status s0 = f.queues.submit(0, args, f.quickKernel, unitDispatch(), out0, kTask);
    if (!checkStatus(s0, rt::Status::Code::InvalidArgument, "queue", "submit on queue 0",
                     failure)) {
        return false;
    }
    if (!check(out0 == 0, "queue-0 submit produced a batch id", failure)) return false;

    if (!statsEqual(before, f.pool.stats(), "pool stats changed after rejected submits",
                    failure)) {
        return false;
    }

    BatchInfo info;
    const Status w = f.queues.wait(424242, 10, info);
    if (!checkStatus(w, rt::Status::Code::NotFound, "queue", "wait unknown batch", failure)) {
        return false;
    }
    if (!check(w.object == 424242, "wait unknown-batch object mismatch", failure)) return false;

    BatchInfo info2;
    const Status bi = f.queues.batchInfo(424242, info2);
    if (!checkStatus(bi, rt::Status::Code::NotFound, "queue", "batchInfo unknown batch",
                     failure)) {
        return false;
    }
    if (!check(bi.object == 424242, "batchInfo unknown-batch object mismatch", failure)) {
        return false;
    }
    return true;
}

const Case kCases[] = {
    {"same_buffer_two_batches", true, runSameBufferTwoBatches},
    {"same_buffer_two_batches_inflight", true, runSameBufferTwoBatchesInflight},
    {"completed_handler_fires_once", false, runCompletedHandlerFiresOnce},
    {"wait_timeout_expected", true, runWaitTimeoutExpected},
    {"empty_kernel_rejected", false, runEmptyKernelRejected},
    {"multiqueue_rejected", false, runMultiqueueRejected},
};

}  // namespace

int main(int argc, char** argv) {
    // 真实后端证明（设计 §7 / verification.md）：打印设备名与 deviceKey。
    {
        Device probe;
        std::printf("device: name=%s key=%s available=%d\n", probe.deviceName().c_str(),
                    probe.deviceKey().c_str(), probe.available() ? 1 : 0);
    }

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
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        const bool passed = c.run(failure);
        const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
        const double wall = std::chrono::duration<double>(t1 - t0).count();
        ++g_ran;
        if (passed) {
            std::printf("PASS %s gate=%d wall_seconds=%.3f\n", c.name, c.usesGate ? 1 : 0, wall);
        } else {
            ++g_failures;
            std::printf("FAIL %s gate=%d wall_seconds=%.3f: %s\n", c.name, c.usesGate ? 1 : 0,
                        wall, failure.c_str());
        }
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
