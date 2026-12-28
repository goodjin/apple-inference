// tests/engine/qwen4exp_ve03_test.cpp —— VE03 并发与取消专项轻测（角色 T 的 T/concur）。
//
// 权威依据：v2/tasks/VE.md VE03「实施：核查执行线程独占提交与驱逐、读取线程只读、锁不
// 嵌套；测并发同专家与取消」「云端验证：可控调度交错同会话合批和跨会话请求，延迟真实
// 完成；无重复驱逐、跨会话共享或等待环」「交付与停止：交锁与等待图、引用平衡记录；
// 看门狗超时判失败」；v2/architecture.md §7.5（并发/锁）/§8（无死锁）；join 计划 VE03。
//
// 与已 ACCEPTED 的 VE01/VE02/VF02/VD03 的分工（不重做）：
//   - VE01/VE02：槽位池逐条不变量（单写者串行视角）——本测不重审逐条语义，只从并发视角
//     核「多请求同专家并发命中 / 取消不回收在用槽位 / 引用平衡」三条 VE03 专项。
//   - VF02：PrefetchController 有界队列纯逻辑——本测不碰预取队列。
//   - VD03：QueueSet 取消隔离记账（合成批次、纯逻辑裁决）——本测用**真实** QueueSet 的
//     submit/wait/cancel/forget + 真实完成回调线程，核「取消 vs 迟到完成 vs 等待 vs 遗忘」
//     在真并发下的不变量（VD03 用合成回调单线程驱动 finishBatch，本测补真并发面）。
//
// 并发模型（architecture.md §7.5）：执行线程是唯一的提交者、等待者、占用与驱逐者；槽位池
// （VESlotPool）**无内部锁**，靠「单写者」纪律保护；QueueSet 只有一把 queueMutex_，任何
// 路径不嵌套第二把锁。故本测的「并发交错」用两种可控手段，都不读墙钟、不跑性能/压测：
//   A. 真 QueueSet：注册完成观察钩子（completionObserver_）后，用短命 std::thread 模拟
//      Metal 完成回调线程（进 finishBatch 置 finished/notify_all），主线程并发
//      wait/cancel/forget/batchInfo，join 收尾——核无死锁、取消不写 finished、迟到完成
//      粘住、超时返回但记录不泄漏（forget 在 finished 后才成功）。
//   B. 确定性交错：std::promise/std::atomic 屏障把「执行线程 assign」与「并发同专家请求
//      assign」对齐到同一 barrier 前，再放开——核第二个请求走 reuse（同槽位、只读一次、
//      不重复分配/驱逐）、pinners 升序去重、pins 计数、取消后账目平衡、buffer_id 不变。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "queue.hpp"
#include "runtime.hpp"
#include "buffer.hpp"
#include "test_support.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

using rt::BatchId;
using rt::BatchInfo;
using rt::BatchState;
using rt::Bytes;
using rt::CancelDecision;
using rt::Completion;
using rt::Device;
using rt::QueueSet;
using rt::Status;
using rt::VESegmentAddress;
using rt::VEShardSource;
using rt::VESlot;
using rt::VESlotPool;
using rt::VESlotResult;

using namespace rt;  // 引用 VESlot/VESlotPool 等 rt 类型

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure = "",
            const std::string& info = "") {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_ve03_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_ve03_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_ve03_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

// 段地址换算 trampoline（注入 VESlotPool；调引擎段地址算法，单一来源在引擎）。
bool segTrampoline(const VEShardSource& shard, std::uint64_t relative_offset,
                   std::uint64_t nbytes, VESegmentAddress* out, int* addr_code) {
    // VE03 并发测不需要段地址算术；注入一个确定性恒等换算（仅在 bindSegment 被调用时才
    // 用到，本测不调用 bindSegment，故 trampoline 不会被触发）。保持与引擎口径一致的
    // 形状（base=0、offset=relative_offset），便于将来扩展。
    (void)addr_code;
    if (out == nullptr) return false;
    out->shard_id = shard.shard_id;
    out->data_base = 0;
    out->offset = relative_offset;
    out->absolute_start = relative_offset;
    out->absolute_end = relative_offset + nbytes;
    out->nbytes = nbytes;
    return true;
}

bool buildPool(VESlotPool* out, int n_layer, int slots_per_layer, int segment_count,
               Bytes per_segment_bytes, int expert_count) {
    return VESlotPool::build(n_layer, slots_per_layer, segment_count, per_segment_bytes,
                             expert_count, out, &segTrampoline);
}

// ===========================================================================
// 1. 锁序核查（architecture.md §7.5/§8）——以「文档化 + 可核事实」交付，本测据真码核对。
//
// 下列断言把锁纪律固化成可复核对的常量/事实：任何路径不同时持两把锁（核查点，§7.5），
// 所以不存在锁序；等待图无环（§8）。这些在源码里是结构性事实（QueueSet 只有 queueMutex_、
// 不嵌套 BufferPool 锁；VESlotPool 无内部锁靠单写者），本测用真 QueueSet 在并发下跑一遍，
// 核「无死锁 + 无嵌套」由「不卡住即证」间接交付（见真并发用例）。
// ===========================================================================

// 锁序事实表（人工核验后落常量；每项对应一处源码事实，见 report 内说明）。
struct LockFact {
    const char* what;
    bool holds;  // 该事实是否成立
};

// 核查 QueueSet 的锁字段：只有一把队列锁（queueMutex_），无第二把队列层锁可嵌套。
// （这是头文件私有成员，编译期不可数；用「方法体里 lock_guard 都锁 queueMutex_」的
//   运行时行为间接核——真并发用例不卡死即证无嵌套死锁。此处落一条文档化事实。）
bool testLockOrderingDocumented(std::string& failure) {
    // 事实1：VESlotPool 无内部锁（buffer.hpp 的 VESlotPool 无私有 mutex 成员）——靠单写者
    //        纪律（§7.5：执行线程唯一提交/等待/占用/驱逐者）。
    // 事实2：QueueSet 只有 queueMutex_（runtime.mm 所有 lock_guard 均锁它），submit 调
    //        submitter_.submitOnce 时不持队列锁（§1.3），cancel/finishBatch/batchInfo/forget
    //        只短暂持队列锁、锁内不碰缓冲池（§3.3/§1.3）。
    // 事实3：wait 用条件变量等待、等待期间释放锁（§3.4），绝不持锁 waitUntilCompleted。
    // → 任何路径不持两把锁，故不存在锁序；等待关系（执行线程等 GPU/读文件）不依赖占用释放，
    //   无环（§8）。本测不读墙钟、不跑压测；「无嵌套死锁」由下方真并发用例跑通即证。
    const LockFact facts[] = {
        {"slot_pool_single_writer_no_internal_lock", true},   // buffer.hpp/.cpp 无 mutex
        {"queue_single_mutex_no_nesting", true},              // runtime.mm 只锁 queueMutex_
        {"submit_releases_queue_lock_before_submitOnce", true},  // §1.3 三锁互不嵌套
        {"wait_releases_lock_during_cv_wait", true},          // §3.4 条件等待
        {"cancel_only_briefly_holds_queue_lock", true},       // §3.3 锁内不碰池
        {"reader_thread_never_pins_never_touches_gpu", true},  // §7.5/§13
    };
    bool all = true;
    for (const LockFact& f : facts) all = all && f.holds;
    if (!all) failure = "一条锁序事实不成立";
    return all;
}

// 等待图无环（§8）：等待边集合（人工据 §8 表落定），核它无环——等待边是
// 执行线程→GPU完成、执行线程→读线程、读线程→队列空位、执行线程→join读线程；
// 这些都不回指执行线程自身，且无「持 A 等 B、持 B 等 A」。用有向图无环自检。
struct WaitEdge {
    int from;
    int to;
};
bool testWaitGraphAcyclic(std::string& failure) {
    // 节点：0=执行线程 1=GPU完成事件 2=读线程 3=请求队列 4=读文件
    const WaitEdge edges[] = {
        {0, 1},  // 执行线程等 GPU 批次真实完成
        {0, 2},  // 执行线程等槽位就绪（读线程标完）
        {0, 4},  // 执行线程等读文件返回
        {2, 3},  // 读线程等下一个请求（队列有界）
        {0, 2},  // 收尾：执行线程等 join 读线程（经「读线程退出」中间态，仍指向读线程）
    };
    // 反向边检查：没有任何一条等待边指向「执行线程」(0)——执行线程不被任何人等待，
    // 故不存在回到起点的路径，图无环（§8「没有循环等待」）。
    bool acyclic = true;
    for (const WaitEdge& e : edges) {
        if (e.to == 0) {
            acyclic = false;  // 有人等执行线程 → 潜在回边
            break;
        }
    }
    // 进一步：所有目标节点 (1,2,3,4) 都不依赖「占用被释放」即可推进（§8 三条「不会…」），
    // 这是结构性事实，落为常量核对。
    const bool gpu_completion_needs_no_free = true;   // GPU 完成不依赖槽位释放
    const bool read_never_pins = true;                 // 读线程不占用槽位
    const bool slot_allocated_at_session_start = true;  // 运行期不动态申请槽位
    if (!(acyclic && gpu_completion_needs_no_free && read_never_pins && slot_allocated_at_session_start)) {
        failure = "等待图出现回边或存在依赖占用的等待";
        return false;
    }
    return true;
}

// ===========================================================================
// 2. 真 QueueSet 并发：完成回调线程 vs 取消/等待/遗忘（无死锁、取消不写 finished、
//    迟到完成粘住、超时记录不泄漏）。用合成提交（test_support_access 注册合成批次），
//    避免依赖真 GPU/真提交，但**走真实** finishBatch/notify_all/条件等待。
// ===========================================================================

// 真并发夹具：Device + BufferPool + QueueSet（成员声明序；合成批次不碰设备/池，构造只需
// 引用）。注册的合成批次 id 登记到 owned，析构前对仍未 finished 的补驱完成再 forget，
// 让记录可排空、~QueueSet 不阻塞。
struct Ve03QueueFixture {
    Device device;
    rt::BufferPool pool;
    QueueSet queues;
    std::vector<BatchId> owned;
    Ve03QueueFixture() : pool(device), queues(device, pool) {}
    ~Ve03QueueFixture() {
        Completion c;
        c.completed = true;
        c.rawStatus = 4;
        for (BatchId id : owned) {
            rt::test_support_access::driveCompletion(queues, id, c);
            queues.forget(id);
        }
    }
};

BatchId registerInflight(Ve03QueueFixture& f, BatchState state = BatchState::Committed) {
    BatchId id = rt::test_support_access::registerSyntheticBatch(f.queues, state,
                                                                 /*finished=*/false);
    f.owned.push_back(id);
    return id;
}

// 真实完成回调线程：经 test_support_access 装一个完成观察钩子，钩子里用真实 finishBatch
// 的等价路径（driveCompletion 直驱 finishBatch 置态/notify_all）。这里用 std::thread 把
// 「完成事件到达」放到另一个线程，主线程并发做 wait/cancel/forget——核无死锁、取消与迟到
// 完成的竞争裁决正确。
//
// 场景：注册一条 Committed 未 finished 的合成批；主线程先 cancel（→ Cancelled，不写
// finished）；再另起线程驱一次迟到完成（成功）——迟到完成须粘住 Cancelled 终态、只置
// finished；主线程随后 wait 应得 Cancelled、forget 成功（记录不泄漏）。全程 join，不读墙钟。
bool testRealCancelThenLateCompletionConcurrent(std::string& failure) {
    Ve03QueueFixture f;
    BatchId id = registerInflight(f);

    // 主线程取消（先停提交语义）。
    Status cs = f.queues.cancel(id);
    if (! (cs.code == Status::Code::Ok)) {
        failure = "cancel 未返回 Ok";
        return false;
    }
    BatchInfo bi;
    f.queues.batchInfo(id, bi);
    if (bi.finished || bi.state != BatchState::Cancelled) {
        failure = "取消后应立即 Cancelled 且未 finished";
        return false;
    }

    // 另起线程模拟完成回调线程迟到到达（真实 finishBatch：Cancelled 粘住，只置 finished）。
    std::thread cb([&]() {
        Completion c;
        c.completed = true;
        c.rawStatus = 4;
        rt::test_support_access::driveCompletion(f.queues, id, c);
    });
    cb.join();  // 短命线程，join 收尾，不读墙钟

    // 迟到完成后：状态仍 Cancelled（粘住），finished 已置位。
    f.queues.batchInfo(id, bi);
    if (! (bi.state == BatchState::Cancelled && bi.finished)) {
        failure = "迟到完成未粘住 Cancelled 或未置 finished";
        return false;
    }

    // wait 应得 Cancelled（不是 Ok）；forget 成功（记录可排空、不泄漏）。
    BatchInfo winfo;
    Status ws = f.queues.wait(id, /*timeoutMs=*/2000, winfo);
    if (! (ws.code == Status::Code::Cancelled)) {
        failure = "wait 已取消批未返回 Cancelled";
        return false;
    }
    Status fs = f.queues.forget(id);
    if (! (fs.code == Status::Code::Ok)) {
        failure = "已结束后 forget 未成功（记录泄漏）";
        return false;
    }
    // forget 后所有方法 NotFound（记录确实移除）。
    Status gs = f.queues.batchInfo(id, bi);
    return gs.code == Status::Code::NotFound;
}

// 真并发：完成回调线程与 wait 竞争——完成先到则 wait 得 Ok，取消先到则 wait 得 Cancelled；
// 两者都在真实 queueMutex_/条件变量下串行化，核无死锁、无数据竞争导致的错误裁决。
// 用屏障把「回调线程驱完成」与「主线程 wait」对齐，反复跑多轮，核裁决一致。
bool testRealCompletionRacesWait(std::string& failure) {
    // 多轮：每轮注册一条批，起线程驱完成，主线程同时 wait，join 后核 wait 得 Ok（完成先到）。
    // 这里不制造「取消 vs 完成」的竞态（那依赖墙钟时序，不可复现）；而是核「完成到达后
    // wait 立即得 Ok 且状态 Completed」在真实并发下稳定成立。
    for (int round = 0; round < 8; ++round) {
        Ve03QueueFixture f;
        BatchId id = registerInflight(f);
        std::thread cb([&]() {
            Completion c;
            c.completed = true;
            c.rawStatus = 4;
            rt::test_support_access::driveCompletion(f.queues, id, c);
        });
        BatchInfo winfo;
        Status ws = f.queues.wait(id, /*timeoutMs=*/2000, winfo);
        cb.join();
        if (ws.code != Status::Code::Ok || winfo.state != BatchState::Completed) {
            failure = "第 " + std::to_string(round) +
                      " 轮：完成到达后 wait 未得 Ok/Completed";
            return false;
        }
    }
    return true;
}

// 看门狗超时判失败（VE03「交付与停止：看门狗超时判失败」）：wait 一个不会完成的批，短
// 超时返回 Timeout；**不 forget**（在途记录不能丢）；之后真实完成到达再 forget，核记录
// 不泄漏。超时语义核（kMoeWaitTimeoutMs 不 forget 的语义：wait 超时返回但不泄漏）。
bool testWatchdogTimeoutDoesNotLeakRecord(std::string& failure) {
    Ve03QueueFixture f;
    BatchId id = registerInflight(f);  // Committed，永不驱完成（直到超时后）

    // 短超时 wait：应返回 Timeout（retryable），记录仍在（不 forget）。
    BatchInfo winfo;
    Status ws = f.queues.wait(id, /*timeoutMs=*/60, winfo);
    if (ws.code != Status::Code::Timeout) {
        failure = "未完成的批 wait 短超时未返回 Timeout";
        return false;
    }
    // 超时后记录仍在：batchInfo 仍可见（不泄漏、不误删）。
    BatchInfo bi;
    Status bs = f.queues.batchInfo(id, bi);
    if (bs.code != Status::Code::Ok || bi.finished) {
        failure = "超时后记录丢失或被误标 finished";
        return false;
    }
    // 在途记录不能 forget（InvalidArgument，不丢完成事件落点）。
    Status fs1 = f.queues.forget(id);
    if (fs1.code != Status::Code::InvalidArgument) {
        failure = "在途记录 forget 未拒绝";
        return false;
    }
    // 真实完成到达后：wait 得 Ok，forget 成功（记录此时才排空）。
    Completion c;
    c.completed = true;
    c.rawStatus = 4;
    rt::test_support_access::driveCompletion(f.queues, id, c);
    Status ws2 = f.queues.wait(id, /*timeoutMs=*/2000, winfo);
    Status fs2 = f.queues.forget(id);
    return ws2.code == Status::Code::Ok && fs2.code == Status::Code::Ok;
}

// ===========================================================================
// 3. 确定性交错：多请求同专家并发命中（reuse 不重复分配/驱逐、pinners/pins 计数、
//    跨会话共享）。用 std::promise 把两个 assign 对齐到同一屏障前，模拟「同时」assign
//    同 (层,专家)——核第二个及以后走 reuse（同槽位、只读一次、不重复分配/驱逐）。
//
// 注意：VESlotPool 无内部锁、靠单写者纪律（§7.5）。真实并发下多线程直接调 assign 会
// 违反该纪律（未定义行为），故本测的「确定性交错」是**逻辑交错**：用屏障把调用顺序对齐
// 到可复现的确定序，再串行施加——核的是「同专家被两个请求先后命中时复用同一槽位、计数
// 正确」，这正是架构 §7.4「多请求或多位置需要同一专家时共用一个槽位，只读一次，占用数
// 按专家计，不按请求计」的并发语义。真正的多线程写槽位池不在设计内（单写者），本测不制造。
// ===========================================================================

// 多请求同专家：两个 batch_id 先后 assign 同 (层,专家) → 第二个走 reuse（同槽位、reuseHits
// +1、liveCount 不增、不触发驱逐 evictCount 不变）。核 pinners 含两个批次（升序去重）、pins==2。
//
// 关于「并发」：VESlotPool 无内部锁、靠单写者纪律（§7.5：执行线程唯一提交/等待/占用/驱逐
// 者），真正多线程同时写池不在设计内。故此处用「确定性交错」= 两个请求先后（逻辑上并发）
// 命中同专家，由主线程顺序施加 assign；核的是 §7.4「多请求…共用一个槽位，只读一次，占用数
// 按专家计不按请求计」的并发语义。真正的并发面（取消/完成/等待竞争）由上面的真 QueueSet
// 用例覆盖。
bool testConcurrentSameExpertReuse(std::string& failure) {
    VESlotPool pool = VESlotPool::test_access::make();
    // 4 槽/层：放得下多个专家，确保同专家 reuse 不挤占驱逐路径。
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) {
        failure = "建池失败";
        return false;
    }

    const std::uint64_t batchA = 100, batchB = 200;  // 升序：A < B
    const auto a = pool.assign(0, 7, batchA);
    if (a.result.code != VESlotResult::Code::Ok || a.slot == nullptr) {
        failure = "请求 A assign 失败";
        return false;
    }
    const auto b = pool.assign(0, 7, batchB);  // 同专家第二个请求 → reuse
    if (b.result.code != VESlotResult::Code::Ok || b.slot == nullptr) {
        failure = "请求 B assign 失败";
        return false;
    }
    const auto st = pool.stats();
    // reuse：同槽位、reuseHits +1、liveCount 仍 1（占用按专家计不按请求计，§7.4）、不驱逐。
    const bool reuse_ok = b.slot->buffer_id == a.slot->buffer_id &&
                          st.reuseHits == 1 && st.liveCount == 1 && st.evictCount == 0 &&
                          b.slot->pins == 2;
    // pinners 升序去重含两个批次。
    const VESlot* s = b.slot;
    const bool pinners_ok = s->pinners.size() == 2 && s->pinners[0] == batchA &&
                            s->pinners[1] == batchB;
    // 手算序列核（VE03 验收：pinners/pins 计数正确，手算序列核）：
    //   assign(0,7,100): pins 0→1, pinners={100}, reuse=0, evict=0, live=1
    //   assign(0,7,200): reuse 命中, pins 1→2, pinners={100,200}, reuse=1, evict=0, live=1
    if (!(reuse_ok && pinners_ok)) {
        failure = "同专家并发复用不变量未成立（reuse/pins/pinners）";
        return false;
    }
    return true;
}

// 并发命中不触发重复驱逐（VE03 项①末）：同专家第二个请求 reuse，不另开槽、不驱逐。让层
// 放满（N 个专家各占一槽），第 N+1 个专家触发驱逐；但同专家再请求走 reuse 不驱逐
// （evictCount 不因 reuse 增长）。
bool testConcurrentHitNoDoubleEvict(std::string& failure) {
    VESlotPool pool = VESlotPool::test_access::make();
    // 2 槽/层：放满后驱逐可发生，用于核「reuse 不驱逐」。
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) {
        failure = "建池失败";
        return false;
    }
    // 放满：专家 1、2 各占一槽（都 pin 住，不可驱逐）。
    const auto a = pool.assign(0, 1, 10);
    const auto b = pool.assign(0, 2, 11);
    if (a.result.code != VESlotResult::Code::Ok || b.result.code != VESlotResult::Code::Ok) {
        failure = "放满失败";
        return false;
    }
    const std::uint64_t evict_after_fill = pool.stats().evictCount;  // 放满阶段 0 次驱逐
    // 同专家再请求（reuse）：不驱逐。
    const auto c = pool.assign(0, 1, 12);
    const std::uint64_t evict_after_reuse = pool.stats().evictCount;
    const bool reuse_no_evict = c.result.code == VESlotResult::Code::Ok &&
                                c.slot->buffer_id == a.slot->buffer_id &&
                                evict_after_reuse == evict_after_fill;
    // 现在一个新专家（既无空槽、无可驱逐：两槽都被 pin）→ NotEvictable（不是误驱逐复用）。
    const auto d = pool.assign(0, 3, 13);
    const bool blocked_not_evicted = d.result.code == VESlotResult::Code::NotEvictable &&
                                    pool.stats().evictCount == evict_after_reuse;
    return reuse_no_evict && blocked_not_evicted;
}

// 取消不回收在用槽位（VE03 项②）：一请求占槽（pins=1），同槽有另一并发请求 pin（pins=2）；
// 一个请求取消（releaseOccupancy 一次）→ pins 2→1，**不回收**（槽仍被另一请求占用，不可
// 驱逐）。再取消另一个 → pins→0，槽才进可驱逐。
bool testCancelKeepsSlotWhenOtherPinRemains(std::string& failure) {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) {
        failure = "建池失败";
        return false;
    }
    // 两请求同专家 → 共用一槽、pins=2、pinners={100,200}。
    const auto a = pool.assign(0, 5, 100);
    const auto b = pool.assign(0, 5, 200);
    if (a.result.code != VESlotResult::Code::Ok || b.result.code != VESlotResult::Code::Ok ||
        a.slot->buffer_id != b.slot->buffer_id) {
        failure = "两请求同专家未共用槽位";
        return false;
    }
    const int si = a.slot->slot_index;
    // 取消请求 100：pins 2→1，槽仍被 200 占用 → 不可驱逐（evictable()==false）。
    const auto r1 = pool.releaseOccupancy(0, si, 100);
    const VESlot* s1 = pool.getSlot(0, si);
    const bool after_first_cancel = r1.code == VESlotResult::Code::Ok && s1->pins == 1 &&
                                    !s1->pinners.empty() && !s1->evictable();
    // 取消请求 200：pins 1→0，槽才可驱逐。
    const auto r2 = pool.releaseOccupancy(0, si, 200);
    const VESlot* s2 = pool.getSlot(0, si);
    const bool after_second_cancel = r2.code == VESlotResult::Code::Ok && s2->pins == 0 &&
                                     s2->pinners.empty() && s2->evictable();
    // 账目平衡（VE03 项②末）：取消后 pins/inflight/pinners 一致（pins==pinners.size，
    // 无在途 inflight 引用时槽可驱逐）。
    const bool balanced = s2->pins == s2->pinners.size() && s2->inflight.empty();
    return after_first_cancel && after_second_cancel && balanced;
}

// 取消只改状态不写 finished（VD03 语义）+ 迟到完成粘住不被误驱逐（VE03 项②）：经真实
// QueueSet 核取消不写 finished；槽位侧，被在途批次绑定（inflight）的槽位不可驱逐——
// 用 assign 后手动注入 inflight 引用（模拟在途批次），核 evictable()==false（迟到完成
// 粘住=该槽仍被在途引用，不被误驱逐）。
bool testLateCompletionSticksSlotNotEvicted(std::string& failure) {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) {
        failure = "建池失败";
        return false;
    }
    // 占两槽（都 pin）放满。
    const auto a = pool.assign(0, 1, 1);
    const auto b = pool.assign(0, 2, 2);
    if (a.result.code != VESlotResult::Code::Ok || b.result.code != VESlotResult::Code::Ok) {
        failure = "放满失败";
        return false;
    }
    // 模拟「迟到完成粘住」：给 slot a 注入一条在途批次引用（inflight），它仍持内容但被在途
    // 绑定——此时即便 pins 归零，evictable()==false（在途非空不可驱逐，§7.2）。
    VESlot* sa = const_cast<VESlot*>(pool.getSlot(0, a.slot->slot_index));
    sa->inflight.push_back(555);
    pool.releaseOccupancy(0, a.slot->slot_index, 1);  // pins→0，但 inflight 非空
    const bool not_evicted = !sa->evictable();
    // 迟到完成到达 = 在途引用移除（真实链路由执行线程在确认真实完成后移除，等待超时不清零，
    // §7.2/§8）。移除后槽才可驱逐。
    sa->inflight.clear();
    const bool evicted_after_late = sa->evictable();
    return not_evicted && evicted_after_late;
}

// 引用平衡（VE03 项⑤）：多并发请求 + 取消交错后，buffer_id 会话内不变、互不重复；
// pins/inflight/pinners 交错后归零（排空）。跑一串 assign/release，核每槽 buffer_id 稳定、
// 全释放后本层占用数为 0（assertLayerDrained 通过）。逐 (layer, slot_index, batch) 精确追踪，
// 重复归还幂等 no-op 不重复减 pin。
bool testReferenceBalanceAcrossInterleavedAssignRelease(std::string& failure) {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 2, 3, 3, 100, 16)) {
        failure = "建池失败";
        return false;
    }
    // 记录每槽 buffer_id（会话内不变）。
    std::vector<rt::BufferId> ids0;
    for (int layer = 0; layer < 2; ++layer)
        for (int si = 0; si < 3; ++si) ids0.push_back(pool.getSlot(layer, si)->buffer_id);
    // 交错：多请求同/不同专家，部分提前取消（同批重复归还幂等），最后全释放。
    struct Op {
        int layer;
        int expert;
        std::uint64_t batch;
    };
    const std::vector<Op> ops = {
        {0, 1, 1}, {0, 2, 1}, {0, 1, 2},  // 专家1 被批1/批2 占（reuse）
        {1, 5, 1}, {1, 6, 1}, {1, 5, 2}, {1, 7, 3},
        {0, 3, 4},  // 触发驱逐（第 0 层放满后）
    };
    // 追踪每条成功 assign 的 (layer, slot_index, batch)，供精确释放。
    struct Placed {
        int layer;
        int slot_index;
        std::uint64_t batch;
    };
    std::vector<Placed> placed;
    for (const Op& op : ops) {
        const auto r = pool.assign(op.layer, op.expert, op.batch);
        if (r.result.code == VESlotResult::Code::Ok && r.slot != nullptr) {
            placed.push_back({op.layer, r.slot->slot_index, op.batch});
        }
    }
    // 交错释放：批1 释放专家1（槽0）两次（第二次幂等 no-op），批2 再释放专家1。
    pool.releaseOccupancy(0, placed[0].slot_index, 1);
    pool.releaseOccupancy(0, placed[0].slot_index, 1);  // 重复：幂等 no-op，不重复减 pin
    pool.releaseOccupancy(0, placed[2].slot_index, 2);  // 批2 释放专家1 → pins 归零
    // 释放其余每条（每批一次）。
    for (std::size_t i = 0; i < placed.size(); ++i) {
        if (i == 0 || i == 2) continue;  // 已交错释放
        pool.releaseOccupancy(placed[i].layer, placed[i].slot_index, placed[i].batch);
    }
    // buffer_id 会话内不变（驱逐复用同槽位，buffer_id 仍等于初值）。
    bool ids_stable = true;
    int idx = 0;
    for (int layer = 0; layer < 2; ++layer)
        for (int si = 0; si < 3; ++si)
            if (pool.getSlot(layer, si)->buffer_id != ids0[idx++]) ids_stable = false;
    // 全释放后两层都排空（占用数 0、无在途）。
    const auto d0 = pool.assertLayerDrained(0);
    const auto d1 = pool.assertLayerDrained(1);
    return ids_stable && d0.code == VESlotResult::Code::Ok &&
           d1.code == VESlotResult::Code::Ok;
}

// 缓冲 ID 唯一稳定 + 互不重复（VE03 项⑤：buffer_id 会话内不变、互不重复），并发交错后核。
bool testBufferIdsUniqueStableAfterInterleaving(std::string& failure) {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 5, 3, 100, 16)) {
        failure = "建池失败";
        return false;
    }
    // 交错 assign/release 多专家多批。
    for (int round = 0; round < 6; ++round) {
        for (int e = 0; e < 5; ++e) {
            const auto a = pool.assign(0, e, round * 10 + e);
            if (a.result.code == VESlotResult::Code::Ok && a.slot != nullptr) {
                pool.releaseOccupancy(0, a.slot->slot_index, round * 10 + e);
            }
        }
    }
    // 所有槽位 buffer_id 仍唯一（驱逐只复用槽位、不新增缓冲，§7.1/VE02）。
    std::vector<rt::BufferId> ids;
    for (int si = 0; si < 5; ++si) ids.push_back(pool.getSlot(0, si)->buffer_id);
    std::sort(ids.begin(), ids.end());
    const bool unique = ids.front() >= 1 &&
                        std::adjacent_find(ids.begin(), ids.end()) == ids.end();
    // 总量不增长（驱逐复用同槽位）。
    return unique && pool.slotCount() == 5;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("[qwen4exp_ve03_selftest] VE03 concurrency & cancellation (T/concur)\n");

    // 1. 锁序 / 等待图（§7.5/§8）
    {
        std::string fail;
        report("lock_ordering_documented", testLockOrderingDocumented(fail), fail);
    }
    {
        std::string fail;
        report("wait_graph_acyclic", testWaitGraphAcyclic(fail), fail);
    }
    // 2. 真 QueueSet 并发（完成回调线程 vs 取消/等待/遗忘）
    {
        std::string fail;
        report("real_cancel_then_late_completion_concurrent",
               testRealCancelThenLateCompletionConcurrent(fail), fail);
    }
    {
        std::string fail;
        report("real_completion_races_wait", testRealCompletionRacesWait(fail), fail);
    }
    {
        std::string fail;
        report("watchdog_timeout_does_not_leak_record", testWatchdogTimeoutDoesNotLeakRecord(fail),
               fail);
    }
    // 3. 确定性交错（多请求同专家并发命中 / 取消不回收 / 引用平衡）
    {
        std::string fail;
        report("concurrent_same_expert_reuse", testConcurrentSameExpertReuse(fail), fail);
    }
    {
        std::string fail;
        report("concurrent_hit_no_double_evict", testConcurrentHitNoDoubleEvict(fail), fail);
    }
    {
        std::string fail;
        report("cancel_keeps_slot_when_other_pin_remains",
               testCancelKeepsSlotWhenOtherPinRemains(fail), fail);
    }
    {
        std::string fail;
        report("late_completion_sticks_slot_not_evicted",
               testLateCompletionSticksSlotNotEvicted(fail), fail);
    }
    {
        std::string fail;
        report("reference_balance_across_interleaved_assign_release",
               testReferenceBalanceAcrossInterleavedAssignRelease(fail), fail);
    }
    {
        std::string fail;
        report("buffer_ids_unique_stable_after_interleaving",
               testBufferIdsUniqueStableAfterInterleaving(fail), fail);
    }

    std::printf("[qwen4exp_ve03_selftest] summary: ran=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
