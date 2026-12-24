// E02 自测主体（设计 §10.2 全部 13 条用例：1–9 + failed_completion_reclaims
// + callback_before_registration + forget_finished_batch +
// destructor_drains_inflight；外加设计 §7 的退出码）。
//
// 权威设计：docs/engine/design/E-runtime-core.md（v5.3）。本文件只测 E02
// 批次层：rt::QueueSet 的提交 / 完成 / 等待 / 取消（§3.3）、失败回调合成
//（完成事实变换钩子，§3.5）、设备工厂注入缝下的设备不可用（§10.2 用例 8），
// 以及 rt::classify 的错误分档。不改 E01 自测（§3.0：E01 自测直测提交原语，
// 是下层单测）。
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
#include <condition_variable>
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

// 完成观察钩子的测试状态（§10.2 观察手段）：观察钩子在 finished 置位并
// notify_all 之后才调（§3.4 发布点之后），所以 wait 返回不蕴含钩子已调——
// 用例先 waitForCalls 有界等待（超时 kCompletionWaitMs），钩子从未触发时
// 显式报 "observer never fired"，再读计数 / 批次号 / rawStatus。
struct ObserverHook {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<BatchId> ids;
    std::vector<std::int64_t> rawStatus;
    std::vector<bool> completed;

    void record(BatchId id, const Completion& c) {
        std::lock_guard<std::mutex> lock(mutex);
        ids.push_back(id);
        rawStatus.push_back(c.rawStatus);
        completed.push_back(c.completed);
        cv.notify_all();
    }

    // 有界等钩子被调到 n 次；返回 false 表示等到超时仍不足（钩子没触发）。
    bool waitForCalls(std::size_t n,
                      std::uint64_t timeoutMs = rt::test_support::kCompletionWaitMs) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                           [&] { return ids.size() >= n; });
    }
};

// 钩子清理守卫：离开用例时清空装过的钩子。钩子按引用捕获了用例的局部对象
//（观察钩子捕获 ObserverHook、变换钩子捕获局部门闩），提前返回时若不清空，
// 之后到达的回调会碰到已销毁的局部对象。守卫声明在局部对象之后 → 析构逆序
// 让守卫先跑，清理时局部对象还活着。
struct HookCleanup {
    rt::QueueSet& queues;
    ~HookCleanup() {
        rt::test_support_access::setQueueCompletionObserver(queues, {});
        rt::test_support_access::setQueueCompletionTransform(queues, {});
        rt::test_support_access::setQueuePreRegistrationHook(queues, {});
    }
};

// 失败信息补充（设计 §6 的可判定口径）：断言失败时要能区分「真抢跑」与
// 「窗口被拖过闸门上界」。做法：取一次 batchInfo 看该批是否已经 finished，
// 并把「提交到此刻的墙钟秒数」写进失败信息。**不改判定逻辑、不加等待。**
double secondsSince(std::chrono::steady_clock::time_point t0) {
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(now - t0).count();
}

std::string timingNote(rt::QueueSet& queues, BatchId id, double elapsedSeconds) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", elapsedSeconds);
    std::string note = " [batch=" + std::to_string(id) + " elapsed_s=" + buf;
    BatchInfo info;
    const Status st = queues.batchInfo(id, info);
    if (st.code == rt::Status::Code::Ok) {
        note += info.finished ? " finished=1" : " finished=0";
        note += " state=";
        if (info.state == rt::BatchState::Completed) {
            note += "Completed";
        } else if (info.state == rt::BatchState::Failed) {
            note += "Failed";
        } else if (info.state == rt::BatchState::Cancelled) {
            note += "Cancelled";
        } else {
            note += "Committed";
        }
    } else {
        note += " batchInfo=NotFound";
    }
    note += "]";
    return note;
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

    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    SharedPair pair;
    if (!submitTwoBatches(f, 1, pair, failure)) return false;

    const std::uint32_t outNow = pair.out.words[rt::test_support::kResultWordIndex];
    if (!check(outNow == kSeedC,
              "out word changed while batch1 in flight (batch2 ran ahead): got " +
                  std::to_string(outNow) +
                  timingNote(f.queues, pair.first, secondsSince(t0)),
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
    // 批 1 绑的那块必须带着自旋核的自旋次数（恰为 cap；快核写 1）→ 区分
    // 「批 1 跑的是自旋核」与「误用了快核」。批 2 的拷贝核只拷 src[1]→dst[1]，
    // 不碰这个字，所以它此刻仍是批 1 写的值。
    if (!check(pair.shared.words[rt::test_support::kSpinCountWordIndex] ==
                   static_cast<std::uint32_t>(rt::test_support::kSpinCap),
               "batch1's block does not carry the spin kernel's spin count (cap): got " +
                   std::to_string(pair.shared.words[rt::test_support::kSpinCountWordIndex]),
               failure)) {
        return false;
    }
    // 两批都真实完成后，它们绑定的块都不再在途（§1.3）。
    if (!check(f.pool.stats().inFlightCount == 0,
               "in-flight count is not 0 after both batches finished, got " +
                   std::to_string(f.pool.stats().inFlightCount),
               failure)) {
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

    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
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
                  std::to_string(outNow) +
                  timingNote(f.queues, pair.second, secondsSince(t0)),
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
    // 批 1 绑的那块必须带着自旋核的自旋次数（恰为 cap；快核写 1）。
    if (!check(pair.shared.words[rt::test_support::kSpinCountWordIndex] ==
                   static_cast<std::uint32_t>(rt::test_support::kSpinCap),
               "batch1's block does not carry the spin kernel's spin count (cap): got " +
                   std::to_string(pair.shared.words[rt::test_support::kSpinCountWordIndex]),
               failure)) {
        return false;
    }
    // 两批都真实完成后，它们绑定的块都不再在途（§1.3）。
    if (!check(f.pool.stats().inFlightCount == 0,
               "in-flight count is not 0 after both batches finished, got " +
                   std::to_string(f.pool.stats().inFlightCount),
               failure)) {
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

    // 观察钩子（ObserverHook 自带条件变量）；观察者必须在提交前设置
    //（QueueSet 在提交时读观察者）。钩子在 finished 置位并 notify_all 之后
    // 才调，wait 返回不蕴含钩子已调；wait 成功后先 waitForCalls 再断言。
    ObserverHook hook;
    rt::test_support_access::setQueueCompletionObserver(
        f.queues, [&hook](BatchId id, const Completion& c) { hook.record(id, c); });
    HookCleanup cleanup{f.queues};  // 声明在 hook 之后 → 析构时先清钩子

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

    // 有界等钩子被调（§10.2 观察手段）：钩子从未触发要显式报出，不能把
    // 「wait 返回但钩子没跑」当成恰一次通过。
    if (!hook.waitForCalls(1)) {
        failure = "observer never fired";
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

// callback_before_registration（§3.2 / §10.2 用例 3 的登记前闸门）：确定性覆盖
//    「完成回调早于批次登记」这条路径——过去只是碰巧，现在由登记前闸门强制。
//    闸门钩子在 submitOnce 成功返回之后、取队列锁登记之前被调用；钩子里等
//    该批的真实完成回调已进入 finishBatch（此刻记录还没登记 → 走推迟分支）。
//    断言：submit 返 Ok、wait 返 Ok、观察钩子恰一次且批次号是本批、
//    rawStatus==4、推迟路径计数恰为 1、batchInfo 是 finished Completed。
bool runCallbackBeforeRegistration(std::string& failure) {
    QueueFixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
        return false;
    }

    ObserverHook hook;
    rt::test_support_access::setQueueCompletionObserver(
        f.queues, [&hook](BatchId id, const Completion& c) { hook.record(id, c); });
    HookCleanup cleanup{f.queues};  // 声明在 hook 之后 → 析构时先清钩子

    bool gateEntered = false;
    bool gateCompleted = false;
    // 闸门内的探测结果：此刻这一批还没登记（§3.2 闸门契约），公开方法看不到它。
    bool gateProbeOk = true;
    std::string gateProbeFailure;
    rt::test_support_access::setQueuePreRegistrationHook(
        f.queues,
        [&gateEntered, &gateCompleted, &gateProbeOk, &gateProbeFailure,
         &f](const rt::QueueSet::PreRegistrationGate& gate) {
            gateEntered = true;
            // 等「该批的真实完成回调已进入 finishBatch」：等待期间不持队列锁
            // （句柄自带的等待原语，§3.2 闸门契约）。
            gateCompleted = gate.waitForCompletionEntered(rt::test_support::kCompletionWaitMs);
            if (!gateCompleted) return;
            // 钩子运行期间不持队列锁、不碰缓冲池：这三个调用不会死锁。批次此刻
            // 尚未登记 → cancel / forget / batchInfo 都 NotFound 且 object=id。
            const BatchId id = gate.id();
            const Status c = f.queues.cancel(id, kTask);
            if (c.code != rt::Status::Code::NotFound || c.object != id) {
                gateProbeOk = false;
                gateProbeFailure =
                    "cancel inside the registration gate: expected NotFound with "
                    "object=batch id (批次此刻尚未登记)";
            }
            const Status fo = f.queues.forget(id, kTask);
            if (fo.code != rt::Status::Code::NotFound || fo.object != id) {
                gateProbeOk = false;
                gateProbeFailure =
                    "forget inside the registration gate: expected NotFound with "
                    "object=batch id (批次此刻尚未登记)";
            }
            BatchInfo probeInfo;
            const Status bi = f.queues.batchInfo(id, probeInfo);
            if (bi.code != rt::Status::Code::NotFound || bi.object != id) {
                gateProbeOk = false;
                gateProbeFailure =
                    "batchInfo inside the registration gate: expected NotFound with "
                    "object=batch id (批次此刻尚未登记)";
            }
        });

    Block block;
    if (!allocateBlock(f, block, failure)) return false;
    std::vector<KernelArgDesc> args{bufferArg(block.id, Access::ReadWrite)};
    BatchId batch = 0;
    const Status s = f.queues.submit(1, args, f.quickKernel, unitDispatch(), batch, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submit", failure)) return false;
    if (!check(gateEntered, "registration-before gate hook was never called", failure)) {
        return false;
    }
    if (!check(gateCompleted,
               "completion callback never entered finishBatch before registration", failure)) {
        return false;
    }
    // 闸门内的三次调用都必须 NotFound（批次此刻尚未登记）；登记之后这次 cancel
    // 没有生效——下面 state=Completed、推迟计数=1 的断言覆盖这一点。
    if (!check(gateProbeOk, "registration gate probe failed: " + gateProbeFailure, failure)) {
        return false;
    }

    BatchInfo info;
    const Status w = f.queues.wait(batch, rt::test_support::kCompletionWaitMs, info);
    if (!checkStatus(w, rt::Status::Code::Ok, "queue", "wait", failure)) return false;
    if (!check(info.finished, "batch not finished after wait", failure)) return false;
    if (!check(info.state == rt::BatchState::Completed, "batch state is not Completed",
               failure)) {
        return false;
    }

    // 观察钩子：推迟分支在登记段补派一次 → 恰一次、批次号正确、rawStatus==4。
    if (!hook.waitForCalls(1)) {
        failure = "observer never fired";
        return false;
    }
    std::size_t calls = 0;
    BatchId hookId = 0;
    std::int64_t raw = -1;
    {
        std::lock_guard<std::mutex> lock(hook.mutex);
        calls = hook.ids.size();
        if (calls >= 1) {
            hookId = hook.ids[0];
            raw = hook.rawStatus[0];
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

    // 推迟路径计数恰为 1（登记段从记录里取走 pendingHook 一次）。
    const std::uint64_t deferred = rt::test_support_access::queueDeferredHookCount(f.queues);
    if (!check(deferred == 1, "deferred hook count expected 1, got " + std::to_string(deferred),
               failure)) {
        return false;
    }

    BatchInfo finalInfo;
    const Status bi = f.queues.batchInfo(batch, finalInfo);
    if (!checkStatus(bi, rt::Status::Code::Ok, "queue", "batchInfo", failure)) return false;
    if (!check(finalInfo.finished && finalInfo.state == rt::BatchState::Completed,
               "batchInfo is not finished Completed", failure)) {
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
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    BatchId batch = 0;
    const Status s = f.queues.submit(1, args, f.spinKernel, unitDispatch(), batch, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submit", failure)) return false;

    BatchInfo info;
    const Status t = f.queues.wait(batch, rt::test_support::kShortWaitTimeoutMs, info);
    // 失败信息带上「提交到此刻的墙钟秒数」与该批是否已 finished → 区分
    // 「真抢跑」（自旋核提前结束，在途窗口没了）与「窗口被拖过闸门上界」。
    if (!checkStatus(t, rt::Status::Code::Timeout, "queue",
                     ("short wait" + timingNote(f.queues, batch, secondsSince(t0))).c_str(),
                     failure)) {
        return false;
    }
    if (!check(t.object == batch, "timeout status object is not the batch id", failure)) {
        return false;
    }
    if (!check(t.retryable(), "timeout status is not retryable", failure)) return false;
    if (!check(!info.finished,
               "in-flight batch reported finished" +
                   timingNote(f.queues, batch, secondsSince(t0)),
               failure)) {
        return false;
    }
    if (!check(info.state == rt::BatchState::Committed,
               "in-flight state is not Committed" +
                   timingNote(f.queues, batch, secondsSince(t0)),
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

// 5. cancel_no_double_reclaim（§3.3）：取消只改批次状态、真实完成前不回收。
//    cancel 后 batchInfo 立刻 Cancelled 且 finished==false；再 cancel 幂等返 Ok；
//    短超时 wait 仍 Timeout（Cancelled 批不提前返，§3.3）；在途块的桶里拿不到
//   （同尺寸 allocate 拿另一块）；真实完成回调到达后 finished 置位、在途引用
//    清空、wait 返 Cancelled；release 后同尺寸 allocate 的 reuseHits 恰 +1
//   （不双重回收）。
bool runCancelNoDoubleReclaim(std::string& failure) {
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
    const rt::BufferStats s0 = f.pool.stats();

    std::vector<KernelArgDesc> args{bufferArg(block.id, Access::ReadWrite)};
    // 提交时刻：短超时窗口的失败信息要能区分「机器忙把窗口拖过自旋上界」与
    // 「状态机真的提前返回」（§6）。
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    BatchId batch = 0;
    const Status s = f.queues.submit(1, args, f.spinKernel, unitDispatch(), batch, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submit", failure)) return false;

    // cancel 在途批：Committed → Cancelled，返 Ok（§3.3 第一分支）。
    const Status c1 = f.queues.cancel(batch, kTask);
    if (!checkStatus(c1, rt::Status::Code::Ok, nullptr, "cancel in-flight batch", failure)) {
        return false;
    }
    BatchInfo info;
    const Status bi1 = f.queues.batchInfo(batch, info);
    if (!checkStatus(bi1, rt::Status::Code::Ok, nullptr, "batchInfo after cancel", failure)) {
        return false;
    }
    if (!check(info.state == rt::BatchState::Cancelled,
               "batchInfo state is not Cancelled right after cancel", failure)) {
        return false;
    }
    if (!check(!info.finished, "cancelled in-flight batch reported finished", failure)) {
        return false;
    }

    // 幂等：立刻再 cancel 仍返 Ok、状态不变（§3.3 第二分支）。
    const Status c2 = f.queues.cancel(batch, kTask);
    if (!checkStatus(c2, rt::Status::Code::Ok, nullptr, "second cancel", failure)) {
        return false;
    }
    BatchInfo info2;
    const Status bi2 = f.queues.batchInfo(batch, info2);
    if (!checkStatus(bi2, rt::Status::Code::Ok, nullptr, "batchInfo after second cancel",
                     failure)) {
        return false;
    }
    if (!check(info2.state == rt::BatchState::Cancelled && !info2.finished,
               "second cancel changed the batch state", failure)) {
        return false;
    }

    // 短超时 wait（100 ms，紧跟 cancel）：Cancelled 批不提前返（§3.3）。
    BatchInfo tinfo;
    const Status t = f.queues.wait(batch, rt::test_support::kShortWaitTimeoutMs, tinfo);
    if (!checkStatus(t, rt::Status::Code::Timeout, "queue",
                     ("short wait after cancel" +
                      timingNote(f.queues, batch, secondsSince(t0)))
                         .c_str(),
                     failure)) {
        return false;
    }
    if (!check(t.object == batch, "timeout status object is not the batch id", failure)) {
        return false;
    }
    if (!check(t.retryable(), "timeout status is not retryable", failure)) return false;
    if (!check(tinfo.state == rt::BatchState::Cancelled,
               "timeout snapshot state is not Cancelled", failure)) {
        return false;
    }
    if (!check(!tinfo.finished, "timeout snapshot reported finished", failure)) return false;

    // 仍在途：在途计数 1、复用计数不变；同尺寸 allocate 拿另一块（原块不在
    // 桶里，取消不回收在途引用）。
    const rt::BufferStats s1 = f.pool.stats();
    if (!check(s1.inFlightCount == 1, "in-flight count is not 1 while cancelled batch runs",
               failure)) {
        return false;
    }
    if (!check(s1.reuseHits == s0.reuseHits, "reuseHits changed while block in flight",
               failure)) {
        return false;
    }
    Block second;
    if (!allocateBlock(f, second, failure)) return false;
    if (!check(second.id != block.id, "allocate returned the in-flight block", failure)) {
        return false;
    }
    const rt::BufferStats s2 = f.pool.stats();
    if (!check(s2.liveCount == 2, "live count is not 2 after second allocate", failure)) {
        return false;
    }
    if (!check(s2.reuseHits == s0.reuseHits, "second allocate hit reuse", failure)) {
        return false;
    }

    // 等真实完成（60 s）：wait 返 Cancelled（不是 Ok）、finished 置位、状态
    // 粘住 Cancelled（§3.1 取消粘住）。
    BatchInfo fin;
    const Status w = f.queues.wait(batch, rt::test_support::kCompletionWaitMs, fin);
    if (!checkStatus(w, rt::Status::Code::Cancelled, "queue", "wait cancelled batch",
                     failure)) {
        return false;
    }
    if (!check(w.object == batch, "cancelled wait object is not the batch id", failure)) {
        return false;
    }
    if (!check(fin.finished, "cancelled batch not finished after real completion", failure)) {
        return false;
    }
    if (!check(fin.state == rt::BatchState::Cancelled,
               "real completion overrode the Cancelled state", failure)) {
        return false;
    }

    // 回调清了在途引用（§3.4：finished ⇒ 条目已清空）。
    if (!check(f.pool.stats().inFlightCount == 0, "in-flight count is not 0 after completion",
               failure)) {
        return false;
    }

    // release 原块后同尺寸 allocate：恰复用一次、拿到原块（不重复回收）。
    const rt::BufferStats s3 = f.pool.stats();
    const Status r = f.pool.release(block.id, kTask);
    if (!checkStatus(r, rt::Status::Code::Ok, "buffer", "release original block", failure)) {
        return false;
    }
    Block again;
    if (!allocateBlock(f, again, failure)) return false;
    if (!check(again.id == block.id, "allocate did not reuse the released block", failure)) {
        return false;
    }
    // 本用例单线程顺序提交、期间没有其它同尺寸 allocate，所以 reuseHits 恰 +1。
    if (!check(f.pool.stats().reuseHits == s3.reuseHits + 1,
               "reuseHits did not advance by exactly 1", failure)) {
        return false;
    }

    // 收尾：不留活块、不留批次在途（§6）。
    const Status r1 = f.pool.release(again.id, kTask);
    const Status r2 = f.pool.release(second.id, kTask);
    if (!checkStatus(r1, rt::Status::Code::Ok, "buffer", "release reused block", failure)) {
        return false;
    }
    if (!checkStatus(r2, rt::Status::Code::Ok, "buffer", "release second block", failure)) {
        return false;
    }
    return true;
}

// 6. cancel_completed_is_noop（§3.3）：已有终态（Completed / Failed）的批
//    cancel 不改状态，返 Status{Cancelled, stage=queue, object=本批}；未知 id
//    返 NotFound(object=id)。Failed 批用完成事实变换钩子合成（§3.5），
//    不在 GPU 上真造错误。
bool runCancelCompletedIsNoop(std::string& failure) {
    QueueFixture f;
    HookCleanup cleanup{f.queues};  // 用例结束清空变换钩子（无在途批次时清）
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
        return false;
    }

    // Completed 批：等真实完成后 cancel——不改状态、返 Cancelled。
    Block block;
    if (!allocateBlock(f, block, failure)) return false;
    std::vector<KernelArgDesc> args{bufferArg(block.id, Access::ReadWrite)};
    BatchId batch = 0;
    const Status s = f.queues.submit(1, args, f.quickKernel, unitDispatch(), batch, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submit", failure)) return false;
    BatchInfo done;
    const Status w = f.queues.wait(batch, rt::test_support::kCompletionWaitMs, done);
    if (!checkStatus(w, rt::Status::Code::Ok, "queue", "wait", failure)) return false;
    if (!check(done.finished && done.state == rt::BatchState::Completed,
               "completed batch is not finished Completed", failure)) {
        return false;
    }

    const rt::BufferStats s1 = f.pool.stats();
    const Status c1 = f.queues.cancel(batch, kTask);
    if (!checkStatus(c1, rt::Status::Code::Cancelled, "queue", "cancel completed batch",
                     failure)) {
        return false;
    }
    if (!check(c1.object == batch, "cancel completed-batch object mismatch", failure)) {
        return false;
    }
    BatchInfo info1;
    const Status bi1 = f.queues.batchInfo(batch, info1);
    if (!checkStatus(bi1, rt::Status::Code::Ok, nullptr, "batchInfo after cancel completed",
                     failure)) {
        return false;
    }
    if (!check(info1.state == rt::BatchState::Completed && info1.finished,
               "cancel changed the completed batch state", failure)) {
        return false;
    }
    if (!statsEqual(s1, f.pool.stats(), "pool stats changed by cancel on completed batch",
                    failure)) {
        return false;
    }

    // Failed 批（变换钩子合成 DeviceRemoved 11/11）：cancel 同样不改状态。
    Block fblock;
    if (!allocateBlock(f, fblock, failure)) return false;
    rt::test_support_access::setQueueCompletionTransform(
        f.queues, [](const Completion&) {
            Completion synthetic;
            synthetic.completed = false;
            synthetic.rawStatus = 11;  // MTLCommandBufferStatus Error
            synthetic.errorCode = 11;  // DeviceRemoved
            return synthetic;
        });
    std::vector<KernelArgDesc> fargs{bufferArg(fblock.id, Access::ReadWrite)};
    BatchId fbatch = 0;
    const Status fs = f.queues.submit(1, fargs, f.quickKernel, unitDispatch(), fbatch, kTask);
    if (!checkStatus(fs, rt::Status::Code::Ok, "queue", "submit failed batch", failure)) {
        return false;
    }
    BatchInfo finfo;
    const Status fw = f.queues.wait(fbatch, rt::test_support::kCompletionWaitMs, finfo);
    // wait 对 Failed 批返回快照 error（§3.5：object 已补本批 id）。
    if (!checkStatus(fw, rt::Status::Code::DeviceLost, "queue", "wait failed batch", failure)) {
        return false;
    }
    if (!check(fw.object == fbatch, "failed wait object is not the batch id", failure)) {
        return false;
    }
    if (!check(!fw.retryable(), "DeviceLost wait status is retryable", failure)) return false;
    if (!check(finfo.finished && finfo.state == rt::BatchState::Failed,
               "failed batch is not finished Failed", failure)) {
        return false;
    }

    const rt::BufferStats s2 = f.pool.stats();
    const Status c2 = f.queues.cancel(fbatch, kTask);
    if (!checkStatus(c2, rt::Status::Code::Cancelled, "queue", "cancel failed batch",
                     failure)) {
        return false;
    }
    if (!check(c2.object == fbatch, "cancel failed-batch object mismatch", failure)) {
        return false;
    }
    BatchInfo info2;
    const Status bi2 = f.queues.batchInfo(fbatch, info2);
    if (!checkStatus(bi2, rt::Status::Code::Ok, nullptr, "batchInfo after cancel failed",
                     failure)) {
        return false;
    }
    if (!check(info2.state == rt::BatchState::Failed && info2.finished,
               "cancel changed the failed batch state", failure)) {
        return false;
    }
    if (!statsEqual(s2, f.pool.stats(), "pool stats changed by cancel on failed batch",
                    failure)) {
        return false;
    }

    // 未知 id：NotFound（object=查询 id，§3.3）。
    const Status c3 = f.queues.cancel(424242, kTask);
    if (!checkStatus(c3, rt::Status::Code::NotFound, "queue", "cancel unknown batch",
                     failure)) {
        return false;
    }
    if (!check(c3.object == 424242, "cancel unknown-batch object mismatch", failure)) {
        return false;
    }

    // 收尾：释放两块，不留活块。
    const Status r1 = f.pool.release(block.id, kTask);
    const Status r2 = f.pool.release(fblock.id, kTask);
    if (!checkStatus(r1, rt::Status::Code::Ok, "buffer", "release block", failure)) {
        return false;
    }
    if (!checkStatus(r2, rt::Status::Code::Ok, "buffer", "release fblock", failure)) {
        return false;
    }
    return true;
}

// 8. no_device_explicit_fail（§1.0 / §10.2 用例 8，v5.1 走设备工厂注入缝）：
//    注入返回 nil 的工厂造 available()==false 的 Device；BufferPool::allocate
//    与 QueueSet::submit 都显式失败（DeviceLost）；submit 的设备检查优先于
//    队列层其它校验（queue=2 仍 DeviceLost）；cancel/wait/batchInfo 不做设备
//    检查（未知 id 仍 NotFound）。用例不留任何在途批次。
bool runNoDeviceExplicitFail(std::string& failure) {
    // 声明顺序即析构逆序：quickKernel 最先析构，badQueues 先于 realPool，
    // 两个池都先于各自的 Device（§3.4 析构顺序）。
    Device badDevice(::sysconf_page_size, []() -> void* { return nullptr; });
    Device realDevice;
    rt::BufferPool badPool(badDevice);
    rt::BufferPool realPool(realDevice);
    rt::QueueSet badQueues(badDevice, realPool);
    Kernel quickKernel;
    rt::test_support::compileQuickKernel(realDevice, quickKernel, kTask);

    if (!check(!badDevice.available(), "bad device unexpectedly available", failure)) {
        return false;
    }
    if (!check(!badDevice.reason().empty(), "bad device reason is empty", failure)) {
        return false;
    }
    if (!check(realDevice.available(), "real device unavailable: " + realDevice.reason(),
               failure)) {
        return false;
    }

    // BufferPool：设备不可用 → DeviceLost(stage=buffer)，计数逐字段不变。
    BufferDesc desc;
    desc.bytes = kBlockBytes;
    desc.access = Access::ReadWrite;
    const rt::BufferStats badBefore = badPool.stats();
    BufferId badId = 0;
    void* badCpu = nullptr;
    Bytes badBytes = 0;
    const Status a = badPool.allocate(desc, badId, badCpu, badBytes, kTask);
    if (!checkStatus(a, rt::Status::Code::DeviceLost, "buffer", "allocate on bad pool",
                     failure)) {
        return false;
    }
    if (!check(badId == 0 && badCpu == nullptr, "allocate on bad pool returned a block",
               failure)) {
        return false;
    }
    if (!statsEqual(badBefore, badPool.stats(), "bad pool stats changed on failed allocate",
                    failure)) {
        return false;
    }

    // QueueSet::submit：设备检查在最前面（§1.0），看起来合法的实参也显式失败。
    BufferId realId = 0;
    void* realCpu = nullptr;
    Bytes realBytes = 0;
    const Status ra = realPool.allocate(desc, realId, realCpu, realBytes, kTask);
    if (!checkStatus(ra, rt::Status::Code::Ok, "buffer", "allocate on real pool", failure)) {
        return false;
    }
    if (!check(realId != 0 && realCpu != nullptr, "real allocate returned a null block",
               failure)) {
        return false;
    }
    const rt::BufferStats realBefore = realPool.stats();

    std::vector<KernelArgDesc> args{bufferArg(realId, Access::ReadWrite)};
    BatchId out = 0;
    const Status s1 = badQueues.submit(1, args, quickKernel, unitDispatch(), out, kTask);
    if (!checkStatus(s1, rt::Status::Code::DeviceLost, "queue", "submit on bad queues",
                     failure)) {
        return false;
    }
    if (!check(out == 0, "submit on bad queues produced a batch id", failure)) return false;

    // 设备检查优先于队列校验：queue=2（非法队列）也先报 DeviceLost。
    BatchId out2 = 0;
    const Status s2 = badQueues.submit(2, args, quickKernel, unitDispatch(), out2, kTask);
    if (!checkStatus(s2, rt::Status::Code::DeviceLost, "queue", "submit queue=2 on bad queues",
                     failure)) {
        return false;
    }
    if (!check(out2 == 0, "queue-2 submit on bad queues produced a batch id", failure)) {
        return false;
    }

    // 设备检查同样优先于队列层的其它校验：空 Kernel 与含 0 的几何都先报
    // DeviceLost（§1.0 / v5.3 §10.2 用例 8）。
    const Kernel emptyKernel;  // 空句柄：operator bool 为 false
    BatchId out3 = 0;
    const Status s3 = badQueues.submit(1, args, emptyKernel, unitDispatch(), out3, kTask);
    if (!checkStatus(s3, rt::Status::Code::DeviceLost, "queue",
                     "submit with empty kernel on bad queues", failure)) {
        return false;
    }
    if (!check(out3 == 0, "empty-kernel submit on bad queues produced a batch id", failure)) {
        return false;
    }
    Dispatch zeroDispatch = unitDispatch();
    zeroDispatch.groupsPerGrid[0] = 0;  // 任一维 0 都拒绝；取第 0 维
    BatchId out4 = 0;
    const Status s4 = badQueues.submit(1, args, quickKernel, zeroDispatch, out4, kTask);
    if (!checkStatus(s4, rt::Status::Code::DeviceLost, "queue",
                     "submit with zero geometry on bad queues", failure)) {
        return false;
    }
    if (!check(out4 == 0, "zero-geometry submit on bad queues produced a batch id", failure)) {
        return false;
    }

    // 被拒提交不碰缓冲池：realPool 计数逐字段不变。
    if (!statsEqual(realBefore, realPool.stats(), "real pool stats changed on rejected submits",
                    failure)) {
        return false;
    }

    // cancel/wait/batchInfo 不做设备检查（§1.0）：未知 id 仍 NotFound。
    const Status c = badQueues.cancel(424242, kTask);
    if (!checkStatus(c, rt::Status::Code::NotFound, "queue", "cancel unknown on bad queues",
                     failure)) {
        return false;
    }
    if (!check(c.object == 424242, "cancel unknown-batch object mismatch on bad queues",
               failure)) {
        return false;
    }
    BatchInfo winfo;
    const Status w = badQueues.wait(424242, 10, winfo);
    if (!checkStatus(w, rt::Status::Code::NotFound, "queue", "wait unknown on bad queues",
                     failure)) {
        return false;
    }
    BatchInfo binfo;
    const Status bi = badQueues.batchInfo(424242, binfo);
    if (!checkStatus(bi, rt::Status::Code::NotFound, "queue", "batchInfo unknown on bad queues",
                     failure)) {
        return false;
    }

    // 收尾：不留活块；提交全被拒，无批次在途（§6）。
    const Status rr = realPool.release(realId, kTask);
    if (!checkStatus(rr, rt::Status::Code::Ok, "buffer", "release real block", failure)) {
        return false;
    }
    return true;
}

// failed_completion_reclaims（§3.5，v5.1 变换钩子）：status≠Completed 的
//    确定性测试——变换钩子在回调入口把真实 Completion 换成合成的再走真实
//    finishBatch 链（块回收 → 批次置态 → notify → 观察钩子，§3.4）。三段：
//    a) DeviceRemoved(11/11)：wait 返 DeviceLost、失败也回收（在途归零、
//       release 后复用）；b) Timeout(11/2)：wait 返 Timeout 可重试；
//    c) 先 cancel 再让合成失败到达：取消粘住不被失败覆盖（§3.1）。
bool runFailedCompletionReclaims(std::string& failure) {
    QueueFixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }
    if (!check(f.queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
        return false;
    }

    ObserverHook hook;
    rt::test_support_access::setQueueCompletionObserver(
        f.queues, [&hook](BatchId id, const Completion& c) { hook.record(id, c); });
    // 钩子自清守卫：整条用例只有这一处（a/b/c 三段共用）。声明在 hook 之后 →
    // 析构逆序让它先跑，出作用域时钩子还指着活的局部对象时就被清空。
    HookCleanup cleanup{f.queues};

    // a) 11/11（DeviceRemoved → DeviceLost）。
    Block block;
    if (!allocateBlock(f, block, failure)) return false;
    rt::test_support_access::setQueueCompletionTransform(
        f.queues, [](const Completion&) {
            Completion synthetic;
            synthetic.completed = false;
            synthetic.rawStatus = 11;
            synthetic.errorCode = 11;  // DeviceRemoved
            return synthetic;
        });
    std::vector<KernelArgDesc> args{bufferArg(block.id, Access::ReadWrite)};
    BatchId batch = 0;
    const Status s = f.queues.submit(1, args, f.quickKernel, unitDispatch(), batch, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submit", failure)) return false;

    BatchInfo info;
    const Status w = f.queues.wait(batch, rt::test_support::kCompletionWaitMs, info);
    if (!checkStatus(w, rt::Status::Code::DeviceLost, "queue", "wait failed batch", failure)) {
        return false;
    }
    if (!check(w.object == batch, "failed wait object is not the batch id", failure)) {
        return false;
    }
    if (!check(!w.retryable(), "DeviceLost wait status is retryable", failure)) return false;
    BatchInfo info2;
    const Status bi = f.queues.batchInfo(batch, info2);
    if (!checkStatus(bi, rt::Status::Code::Ok, nullptr, "batchInfo failed batch", failure)) {
        return false;
    }
    if (!check(info2.finished && info2.state == rt::BatchState::Failed,
               "failed batch is not finished Failed", failure)) {
        return false;
    }

    // 有界等钩子：观察到的是合成后的 Completion（rawStatus=11、completed=false）。
    if (!hook.waitForCalls(1)) {
        failure = "observer never fired";
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(hook.mutex);
        if (!check(hook.ids.size() == 1, "observer fired more than once", failure)) {
            return false;
        }
        if (!check(hook.ids[0] == batch, "observer batch id mismatch", failure)) {
            return false;
        }
        if (!check(hook.rawStatus[0] == 11,
                   "observer rawStatus is not the synthetic 11, got " +
                       std::to_string(hook.rawStatus[0]),
                   failure)) {
            return false;
        }
        if (!check(!hook.completed[0], "observer completion flag is true", failure)) {
            return false;
        }
    }

    // 失败也回收：在途归零；release 后同尺寸 allocate 命中复用（reuseHits +1）。
    const rt::BufferStats s1 = f.pool.stats();
    if (!check(s1.inFlightCount == 0, "in-flight count is not 0 after failed completion",
               failure)) {
        return false;
    }
    const Status r0 = f.pool.release(block.id, kTask);
    if (!checkStatus(r0, rt::Status::Code::Ok, "buffer", "release failed-batch block",
                     failure)) {
        return false;
    }
    Block again;
    if (!allocateBlock(f, again, failure)) return false;
    if (!check(again.id == block.id, "allocate did not reuse the failed batch block",
               failure)) {
        return false;
    }
    if (!check(f.pool.stats().reuseHits == s1.reuseHits + 1,
               "reuseHits did not advance by exactly 1 after failed batch", failure)) {
        return false;
    }

    // b) 11/2（Timeout → Timeout 可重试）。
    rt::test_support_access::setQueueCompletionTransform(
        f.queues, [](const Completion&) {
            Completion synthetic;
            synthetic.completed = false;
            synthetic.rawStatus = 11;
            synthetic.errorCode = 2;  // Timeout
            return synthetic;
        });
    Block tblock;
    if (!allocateBlock(f, tblock, failure)) return false;
    std::vector<KernelArgDesc> targs{bufferArg(tblock.id, Access::ReadWrite)};
    BatchId tbatch = 0;
    const Status ts = f.queues.submit(1, targs, f.quickKernel, unitDispatch(), tbatch, kTask);
    if (!checkStatus(ts, rt::Status::Code::Ok, "queue", "submit timeout batch", failure)) {
        return false;
    }
    BatchInfo tinfo;
    const Status tw = f.queues.wait(tbatch, rt::test_support::kCompletionWaitMs, tinfo);
    if (!checkStatus(tw, rt::Status::Code::Timeout, "queue", "wait timeout batch", failure)) {
        return false;
    }
    if (!check(tw.retryable(), "Timeout wait status is not retryable", failure)) return false;
    if (!check(tw.object == tbatch, "timeout wait object is not the batch id", failure)) {
        return false;
    }
    if (!check(tinfo.finished && tinfo.state == rt::BatchState::Failed,
               "timeout batch is not finished Failed", failure)) {
        return false;
    }
    const Status rt0 = f.pool.release(tblock.id, kTask);
    if (!checkStatus(rt0, rt::Status::Code::Ok, "buffer", "release timeout-batch block",
                     failure)) {
        return false;
    }

    // c) 先 cancel 再让合成失败到达：变换钩子先发「回调已到」信号、再阻塞等
    //    测试放行（钩子在队列锁外调用，cancel 能拿锁、无死锁，§3.4 钩子契约）。
    Block cblock;
    if (!allocateBlock(f, cblock, failure)) return false;
    struct Gate {
        std::mutex mutex;
        std::condition_variable cv;
        bool arrived = false;
        bool released = false;
    } gate;
    // 钩子由用例开头那一处 HookCleanup 统一清理（不再在 c 段另设一处）。变换钩子
    // 按引用捕获 gate：本用例返回前已等过观察钩子三次（下面），此刻没有待处理
    // 的回调，gate 析构与守卫清钩子之间不会有回调插进来。
    rt::test_support_access::setQueueCompletionTransform(
        f.queues, [&gate](const Completion&) {
            {
                std::lock_guard<std::mutex> lock(gate.mutex);
                gate.arrived = true;
            }
            gate.cv.notify_all();
            std::unique_lock<std::mutex> lock(gate.mutex);
            gate.cv.wait(lock, [&gate] { return gate.released; });
            Completion synthetic;
            synthetic.completed = false;
            synthetic.rawStatus = 11;
            synthetic.errorCode = 11;
            return synthetic;
        });
    std::vector<KernelArgDesc> cargs{bufferArg(cblock.id, Access::ReadWrite)};
    BatchId cbatch = 0;
    const Status cs = f.queues.submit(1, cargs, f.quickKernel, unitDispatch(), cbatch, kTask);
    if (!checkStatus(cs, rt::Status::Code::Ok, "queue", "submit gated batch", failure)) {
        return false;
    }

    // 有界等「回调已到」：此刻合成 Completion 还没交给 finishBatch，批次仍是
    // Committed——「回调早于登记」路径同样被挡在变换钩子之后。
    {
        std::unique_lock<std::mutex> lock(gate.mutex);
        if (!gate.cv.wait_for(
                lock, std::chrono::milliseconds(rt::test_support::kCompletionWaitMs),
                [&gate] { return gate.arrived; })) {
            failure = "synthetic failure never arrived at the transform hook";
            return false;
        }
    }

    const Status cc = f.queues.cancel(cbatch, kTask);
    if (!checkStatus(cc, rt::Status::Code::Ok, nullptr, "cancel gated batch", failure)) {
        return false;
    }
    BatchInfo cinfo;
    const Status cbi = f.queues.batchInfo(cbatch, cinfo);
    if (!checkStatus(cbi, rt::Status::Code::Ok, nullptr, "batchInfo gated batch", failure)) {
        return false;
    }
    if (!check(cinfo.state == rt::BatchState::Cancelled && !cinfo.finished,
               "gated batch not Cancelled in-flight after cancel", failure)) {
        return false;
    }

    // 放行：合成失败继续走真实链（块回收 → 批次置态）。状态粘住 Cancelled，
    // error 补 DeviceLost 供诊断（§3.1）；wait 返 Cancelled（§3.3）。
    {
        std::lock_guard<std::mutex> lock(gate.mutex);
        gate.released = true;
    }
    gate.cv.notify_all();

    BatchInfo cfin;
    const Status cw = f.queues.wait(cbatch, rt::test_support::kCompletionWaitMs, cfin);
    if (!checkStatus(cw, rt::Status::Code::Cancelled, "queue",
                     "wait cancelled-after-failure batch", failure)) {
        return false;
    }
    if (!check(cw.object == cbatch, "cancelled wait object is not the gated batch id",
               failure)) {
        return false;
    }
    if (!check(cfin.finished && cfin.state == rt::BatchState::Cancelled,
               "synthetic failure overrode the Cancelled state", failure)) {
        return false;
    }
    if (!check(cfin.error.code == rt::Status::Code::DeviceLost,
               "diagnostic error after cancel is not DeviceLost", failure)) {
        return false;
    }

    // 收尾（返回前）：三次回调 a/b/c 各恰一次——钩子线程已静默，局部 hook
    // 对象析构安全；释放剩余活块，不留批次在途（§6）。
    if (!hook.waitForCalls(3)) {
        failure = "observer never fired for all three completions";
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(hook.mutex);
        if (!check(hook.ids.size() == 3 && hook.ids[2] == cbatch,
                   "observer did not see the gated batch last", failure)) {
            return false;
        }
    }
    const Status r1 = f.pool.release(again.id, kTask);
    const Status r2 = f.pool.release(cblock.id, kTask);
    if (!checkStatus(r1, rt::Status::Code::Ok, "buffer", "release reused block", failure)) {
        return false;
    }
    if (!checkStatus(r2, rt::Status::Code::Ok, "buffer", "release gated-batch block",
                     failure)) {
        return false;
    }
    return true;
}


// forget_finished_batch（§3.2 批次记录的生命周期）：forget 的四段语义。
//    a) 已 finished 的批：forget 返 Ok → 之后 wait / batchInfo / cancel /
//       forget 都 NotFound，批次记录数 −1；
//    b) 未知 id → NotFound（object=id）；
//    c) 仍在途的批：forget 返 InvalidArgument（stage=queue、object=id）且记录
//       仍在（batchInfo 仍 Ok、state=Committed、finished==false）。在途用变换
//       钩子把回调挡在 finishBatch 之前来确定性制造（< 1 s，不用自旋核）；
//       放行后 wait 正常结束，再 forget 返 Ok；
//    d) 长循环：连提 50 个快核批，逐批 wait 后 forget，结束后记录数回到 0。
bool runForgetFinishedBatch(std::string& failure) {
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

    // a) 已 finished 的批。
    BatchId done = 0;
    const Status s = f.queues.submit(1, args, f.quickKernel, unitDispatch(), done, kTask);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submit", failure)) return false;
    BatchInfo info;
    const Status w = f.queues.wait(done, rt::test_support::kCompletionWaitMs, info);
    if (!checkStatus(w, rt::Status::Code::Ok, "queue", "wait", failure)) return false;
    const std::size_t before = rt::test_support_access::queueBatchCount(f.queues);
    const Status fg = f.queues.forget(done, kTask);
    if (!checkStatus(fg, rt::Status::Code::Ok, nullptr, "forget finished batch", failure)) {
        return false;
    }
    const std::size_t after = rt::test_support_access::queueBatchCount(f.queues);
    if (!check(after + 1 == before, "batch record count did not drop by 1 after forget",
               failure)) {
        return false;
    }
    BatchInfo gone;
    const Status bi = f.queues.batchInfo(done, gone);
    if (!checkStatus(bi, rt::Status::Code::NotFound, "queue", "batchInfo after forget",
                     failure)) {
        return false;
    }
    BatchInfo gone2;
    const Status w2 = f.queues.wait(done, rt::test_support::kShortWaitTimeoutMs, gone2);
    if (!checkStatus(w2, rt::Status::Code::NotFound, "queue", "wait after forget", failure)) {
        return false;
    }
    const Status c2 = f.queues.cancel(done, kTask);
    if (!checkStatus(c2, rt::Status::Code::NotFound, "queue", "cancel after forget", failure)) {
        return false;
    }
    const Status f2 = f.queues.forget(done, kTask);
    if (!checkStatus(f2, rt::Status::Code::NotFound, "queue", "forget twice", failure)) {
        return false;
    }

    // b) 未知 id。
    const Status f3 = f.queues.forget(987654, kTask);
    if (!checkStatus(f3, rt::Status::Code::NotFound, "queue", "forget unknown batch", failure)) {
        return false;
    }
    if (!check(f3.object == 987654, "forget unknown-batch object mismatch", failure)) {
        return false;
    }

    // c) 在途的批：变换钩子把回调挡在 finishBatch 之前，确定性制造在途。
    struct Gate {
        std::mutex mutex;
        std::condition_variable cv;
        bool arrived = false;
        bool released = false;
    } gate;
    HookCleanup cleanup{f.queues};  // 声明在 gate 之后 → 析构时先清钩子再析构 gate
    rt::test_support_access::setQueueCompletionTransform(
        f.queues, [&gate](const Completion& c) {
            {
                std::lock_guard<std::mutex> lock(gate.mutex);
                gate.arrived = true;
            }
            gate.cv.notify_all();
            std::unique_lock<std::mutex> lock(gate.mutex);
            gate.cv.wait(lock, [&gate] { return gate.released; });
            return c;  // 放行真实完成事实（不合成失败）
        });
    BatchId inflight = 0;
    const Status s2 = f.queues.submit(1, args, f.quickKernel, unitDispatch(), inflight, kTask);
    if (!checkStatus(s2, rt::Status::Code::Ok, "queue", "submit gated batch", failure)) {
        return false;
    }
    {
        std::unique_lock<std::mutex> lock(gate.mutex);
        if (!gate.cv.wait_for(lock, std::chrono::milliseconds(rt::test_support::kCompletionWaitMs),
                              [&gate] { return gate.arrived; })) {
            failure = "completion callback never arrived at the transform hook";
            return false;
        }
    }
    const Status fg2 = f.queues.forget(inflight, kTask);
    if (!checkStatus(fg2, rt::Status::Code::InvalidArgument, "queue", "forget in-flight batch",
                     failure)) {
        return false;
    }
    if (!check(fg2.object == inflight, "forget in-flight object is not the batch id", failure)) {
        return false;
    }
    BatchInfo iinfo;
    const Status ibi = f.queues.batchInfo(inflight, iinfo);
    if (!checkStatus(ibi, rt::Status::Code::Ok, "queue", "batchInfo in-flight batch", failure)) {
        return false;
    }
    if (!check(iinfo.state == rt::BatchState::Committed && !iinfo.finished,
               "in-flight batch record changed after the rejected forget", failure)) {
        return false;
    }

    // 放行：回调继续走真实链，wait 正常结束，再 forget 返 Ok。
    {
        std::lock_guard<std::mutex> lock(gate.mutex);
        gate.released = true;
    }
    gate.cv.notify_all();
    BatchInfo fin;
    const Status fw = f.queues.wait(inflight, rt::test_support::kCompletionWaitMs, fin);
    if (!checkStatus(fw, rt::Status::Code::Ok, "queue", "wait released batch", failure)) {
        return false;
    }
    const Status fg3 = f.queues.forget(inflight, kTask);
    if (!checkStatus(fg3, rt::Status::Code::Ok, nullptr, "forget after completion", failure)) {
        return false;
    }
    // 变换钩子不再需要：清空它，后面的循环走真实完成事实。
    rt::test_support_access::setQueueCompletionTransform(f.queues, {});

    // d) 长循环：50 个快核批，逐批 wait 后 forget；记录数回到 0。
    for (int i = 0; i < 50; ++i) {
        BatchId b = 0;
        const Status ss = f.queues.submit(1, args, f.quickKernel, unitDispatch(), b, kTask);
        if (!checkStatus(ss, rt::Status::Code::Ok, "queue", "submit loop batch", failure)) {
            return false;
        }
        BatchInfo bi2;
        const Status ww = f.queues.wait(b, rt::test_support::kCompletionWaitMs, bi2);
        if (!checkStatus(ww, rt::Status::Code::Ok, "queue", "wait loop batch", failure)) {
            return false;
        }
        const Status ff = f.queues.forget(b, kTask);
        if (!checkStatus(ff, rt::Status::Code::Ok, nullptr, "forget loop batch", failure)) {
            return false;
        }
    }
    const std::size_t left = rt::test_support_access::queueBatchCount(f.queues);
    if (!check(left == 0,
               "batch record count did not return to 0 after the loop, got " +
                   std::to_string(left),
               failure)) {
        return false;
    }
    return true;
}

// destructor_drains_inflight（§3.2 析构）：~QueueSet 等所有已登记批次 finished
//    后才返回（不设超时）。自建 Device + BufferPool，在块作用域里建 QueueSet
//    并提交一个自旋核批（不 wait）→ 作用域结束、析构返回 → 断言池的在途计数
//    归零；release 那块后同尺寸 allocate 命中复用（reuseHits +1）。
//    声明顺序：device → pool → 内核 →（块作用域内的）队列；析构逆序 → 队列
//    先析构（drain），再内核、再池、最后设备。
bool runDestructorDrainsInflight(std::string& failure) {
    Device device;
    if (!device.available()) {
        failure = "device unavailable: " + device.reason();
        return false;
    }
    rt::BufferPool pool(device);
    Kernel spinKernel;  // 声明在队列作用域之外 → 内核句柄比队列活得久
    if (!checkStatus(rt::test_support::compileSpinKernel(device, spinKernel, kTask),
                     rt::Status::Code::Ok, "pipeline", "compile spin kernel", failure)) {
        return false;
    }

    BufferDesc desc;
    desc.bytes = kBlockBytes;
    desc.access = Access::ReadWrite;
    BufferId blockId = 0;
    void* cpu = nullptr;
    Bytes gotBytes = 0;
    {
        rt::QueueSet queues(device, pool);
        if (!check(queues.createQueue(kTask) == 1, "createQueue did not return 1", failure)) {
            return false;
        }
        const Status as = pool.allocate(desc, blockId, cpu, gotBytes, kTask);
        if (!checkStatus(as, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;
        std::vector<KernelArgDesc> args{bufferArg(blockId, Access::ReadWrite)};
        BatchId batch = 0;
        const Status ss = queues.submit(1, args, spinKernel, unitDispatch(), batch, kTask);
        if (!checkStatus(ss, rt::Status::Code::Ok, "queue", "submit spin batch", failure)) {
            return false;
        }
        // 故意不 wait：块作用域结束 → ~QueueSet drain（等真实完成，约 14 s）。
    }  // ← 析构在这里发生：drain 等这一批真实完成

    const rt::BufferStats st = pool.stats();
    if (!check(st.inFlightCount == 0,
               "in-flight count is not 0 after QueueSet destruction, got " +
                   std::to_string(st.inFlightCount),
               failure)) {
        return false;
    }
    const Status rs = pool.release(blockId, kTask);
    if (!checkStatus(rs, rt::Status::Code::Ok, "buffer", "release drained block", failure)) {
        return false;
    }
    BufferId againId = 0;
    void* againCpu = nullptr;
    Bytes againBytes = 0;
    const Status as2 = pool.allocate(desc, againId, againCpu, againBytes, kTask);
    if (!checkStatus(as2, rt::Status::Code::Ok, "buffer", "allocate again", failure)) {
        return false;
    }
    if (!check(againId == blockId, "allocate did not reuse the drained block", failure)) {
        return false;
    }
    if (!check(pool.stats().reuseHits == st.reuseHits + 1,
               "reuseHits did not advance by exactly 1 after the drain", failure)) {
        return false;
    }
    const Status rs2 = pool.release(againId, kTask);
    if (!checkStatus(rs2, rt::Status::Code::Ok, "buffer", "release reused block", failure)) {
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
    {"callback_before_registration", false, runCallbackBeforeRegistration},
    {"wait_timeout_expected", true, runWaitTimeoutExpected},
    {"cancel_no_double_reclaim", true, runCancelNoDoubleReclaim},
    {"cancel_completed_is_noop", false, runCancelCompletedIsNoop},
    {"no_device_explicit_fail", false, runNoDeviceExplicitFail},
    {"failed_completion_reclaims", false, runFailedCompletionReclaims},
    {"forget_finished_batch", false, runForgetFinishedBatch},
    {"destructor_drains_inflight", true, runDestructorDrainsInflight},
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
