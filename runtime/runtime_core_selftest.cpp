// E01 自测主体（设计 §10.1 的 11 条用例 + 设计 §7 的退出码）。
//
// 权威设计：docs/engine/design/E-runtime-core.md（v4 定稿）。本文件只测 E01
// 段：rt::Device、rt::BufferPool、rt::Submitter 的回调式提交原语，以及测试支撑
// （直编测试内核 + 完成等待器）。不测 E02 的批次层与 E03 的流水线缓存。
//
// 表驱动、退出码 0/4/5（设计 §7）：
//   0 = 11 条全过；4 = 有失败；5 = 无用例（不能算通过）。
// 退出码取自 src/exit_codes.h（不改该文件）。
//
// GPU 用例须真实后端（设计 §7 / verification.md）：本文件打印设备名与
// deviceKey，设备不可用时显式失败，不做 CPU 回退。
//
// 断言口径（设计 §10）：只断言 code / stage / object / retryable，不断言 message
// 文本（N25）。
#include "runtime.hpp"
#include "test_support.hpp"

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::Access;
using rt::BufferDesc;
using rt::BufferId;
using rt::Bytes;
using rt::Completion;
using rt::Device;
using rt::Dispatch;
using rt::Kernel;
using rt::KernelArgDesc;
using rt::Status;
using rt::SubmissionId;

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

// 设计 §4 只规定失败分档的 stage；成功状态（ok()）不填 stage，故成功时不校验 stage。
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

// ---- 共享上下文 -------------------------------------------------------

// 每个用例各自建一套设备 / 池 / 提交器（用例之间互不影响计数）。
//
// 成员声明顺序不得调整：device → pool → submitter，析构按逆序进行（submitter 先于
// pool 先于 device 释放），保证提交器先停、池再回收、最后设备出作用域。
struct Fixture {
    Device device;
    rt::BufferPool pool;
    rt::Submitter submitter;
    Kernel spinKernel;   // 纯有界自旋核（制造在途）
    Kernel quickKernel;  // 立即完成核（正常完成路径）

    Fixture()
        : pool(device), submitter(device, pool) {
        rt::test_support::compileSpinKernel(device, spinKernel, "runtime_core_selftest");
        rt::test_support::compileQuickKernel(device, quickKernel, "runtime_core_selftest");
    }
};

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

// 提交一个内核绑一块（块声明为 ReadWrite）。
Status submitBuffer(rt::Submitter& submitter, const Kernel& kernel, BufferId buffer,
                    std::function<void(const Completion&)> onDone, SubmissionId& out) {
    std::vector<KernelArgDesc> args;
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = buffer;
    arg.access = Access::ReadWrite;
    args.push_back(arg);

    return submitter.submitOnce(kernel, args, unitDispatch(), std::move(onDone), out,
                                "runtime_core_selftest");
}

// ---- 11 条用例（设计 §10.1）------------------------------------------

// 1. alloc_basic_shared：allocate 返 Ok，cpuPtr 非空、outBytes≥请求；
//    liveCount+1、allocCount+1、idleCount 不变。
bool case_alloc_basic_shared(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    const rt::BufferStats before = f.pool.stats();
    BufferDesc desc;
    desc.bytes = 4096;
    desc.access = Access::ReadWrite;

    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;
    const Status s = f.pool.allocate(desc, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;
    if (!check(id != 0, "allocate returned buffer id 0", failure)) return false;
    if (!check(cpu != nullptr, "allocate returned null cpuPtr", failure)) return false;
    if (!check(outBytes >= desc.bytes, "outBytes smaller than requested", failure)) return false;

    const rt::BufferStats after = f.pool.stats();
    if (!check(after.liveCount == before.liveCount + 1, "liveCount did not grow by 1", failure)) {
        return false;
    }
    if (!check(after.allocCount == before.allocCount + 1, "allocCount did not grow by 1", failure)) {
        return false;
    }
    if (!check(after.idleCount == before.idleCount, "idleCount changed", failure)) return false;
    return true;
}

// 2. align_from_usable：usableAlignment()==sysconf(_SC_PAGESIZE) 且为 2 的幂；
//    allocate(bytes=1) 后 outBytes % usableAlignment()==0。
bool case_align_from_usable(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    const Bytes align = f.pool.usableAlignment();
    const long page = ::sysconf(_SC_PAGESIZE);
    if (!check(align == static_cast<Bytes>(page), "usableAlignment differs from sysconf page size",
               failure)) {
        return false;
    }
    if (!check(align != 0 && (align & (align - 1)) == 0, "usableAlignment is not a power of two",
               failure)) {
        return false;
    }

    BufferDesc desc;
    desc.bytes = 1;
    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;
    const Status s = f.pool.allocate(desc, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate(bytes=1)", failure)) return false;
    if (!check(outBytes % align == 0, "outBytes is not a multiple of usableAlignment", failure)) {
        return false;
    }
    return true;
}

// 3. inflight_not_reusable（一直持有）：submitOnce 后同尺寸新 allocate 得**另一块**、
//    inFlightCount==1；等完成钩子到（原块回 Allocated，调用方仍持有）→ 读结果 →
//    release → 入桶 → 同尺寸 allocate 命中复用（reuseHits+1）。
bool case_inflight_not_reusable(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    BufferDesc desc;
    desc.bytes = 8192;
    desc.access = Access::ReadWrite;

    BufferId first = 0;
    void* firstCpu = nullptr;
    Bytes firstBytes = 0;
    Status s = f.pool.allocate(desc, first, firstCpu, firstBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;

    // 提交自旋核：在途窗口 = 核自旋到上界之前（宿主不握手，纯有界自旋）。
    rt::test_support::CompletionWaiter waiter;
    SubmissionId submit = 0;
    s = submitBuffer(f.submitter, f.spinKernel, first,
                     [&waiter](const Completion& c) { waiter.onDone(c); }, submit);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submitOnce", failure)) return false;

    // 在途断言：计数在途 1 + 同尺寸新分配得另一块。
    const rt::BufferStats inflight = f.pool.stats();
    if (!check(inflight.inFlightCount == 1, "inFlightCount is not 1 during the submission", failure)) {
        return false;
    }
    BufferId second = 0;
    void* secondCpu = nullptr;
    Bytes secondBytes = 0;
    s = f.pool.allocate(desc, second, secondCpu, secondBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate during flight", failure)) {
        return false;
    }
    if (!check(second != first, "same-size allocate returned the in-flight buffer", failure)) {
        return false;
    }

    // 等真实完成（等待器超时大于自旋上界墙钟）。
    if (!check(waiter.waitFor(rt::test_support::kCompletionWaitMs),
               "completion hook did not arrive within the wait timeout", failure)) {
        return false;
    }

    // 完成钩子已把在途条目清掉：块回 Allocated（调用方仍持有）。
    const rt::BufferStats afterDone = f.pool.stats();
    if (!check(afterDone.inFlightCount == 0, "inFlightCount did not drop to 0 after completion",
               failure)) {
        return false;
    }

    // 读结果：核写的完成标记（块仍由调用方持有，有读取权）。
    rt::test_support::flushSharedCacheLine(firstCpu);
    const std::uint32_t* words = static_cast<const std::uint32_t*>(firstCpu);
    const std::uint32_t marker = words[rt::test_support::kResultWordIndex];
    if (!check(marker == rt::test_support::kCompletedMarker, "result marker mismatch", failure)) {
        return false;
    }

    // release → 入桶；同尺寸 allocate 命中复用。
    s = f.pool.release(first, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "release", failure)) return false;

    const rt::BufferStats beforeReuse = f.pool.stats();
    BufferId reused = 0;
    void* reusedCpu = nullptr;
    Bytes reusedBytes = 0;
    s = f.pool.allocate(desc, reused, reusedCpu, reusedBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate after release", failure)) {
        return false;
    }
    if (!check(reused == first, "allocate after release did not reuse the released buffer", failure)) {
        return false;
    }
    const rt::BufferStats afterReuse = f.pool.stats();
    if (!check(afterReuse.reuseHits == beforeReuse.reuseHits + 1, "reuseHits did not grow by 1",
               failure)) {
        return false;
    }
    return true;
}

// 4. overflow_revocable：setQuotaBytes(Q) 后请求 >Q 返 OutOfMemory(retryable=true)，
//    live/alloc/peak 不增长。
bool case_overflow_revocable(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    const Bytes quota = 4096;
    const Status q = f.pool.setQuotaBytes(quota);
    if (!checkStatus(q, rt::Status::Code::Ok, "buffer", "setQuotaBytes", failure)) return false;

    const rt::BufferStats before = f.pool.stats();
    BufferDesc desc;
    desc.bytes = quota * 4;
    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;
    const Status s = f.pool.allocate(desc, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::OutOfMemory, "buffer", "allocate over quota", failure)) {
        return false;
    }
    if (!check(s.retryable(), "OutOfMemory is not retryable", failure)) return false;

    const rt::BufferStats after = f.pool.stats();
    if (!check(after.liveCount == before.liveCount, "liveCount grew on a refused allocation",
               failure)) {
        return false;
    }
    if (!check(after.allocCount == before.allocCount, "allocCount grew on a refused allocation",
               failure)) {
        return false;
    }
    if (!check(after.peakBytes == before.peakBytes, "peakBytes grew on a refused allocation",
               failure)) {
        return false;
    }
    return true;
}

// 5. alloc_exceeds_max_buffer_length：请求 maxBufferLength+1 返 OutOfMemory 且计数不涨。
bool case_alloc_exceeds_max_buffer_length(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    const Bytes limit = rt::test_support_access::deviceMaxBufferLength(f.device);
    if (!check(limit != 0, "device maxBufferLength is zero", failure)) return false;

    const rt::BufferStats before = f.pool.stats();
    BufferDesc desc;
    desc.bytes = limit + 1;
    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;
    const Status s = f.pool.allocate(desc, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::OutOfMemory, "buffer", "allocate over device limit",
                     failure)) {
        return false;
    }
    if (!check(s.retryable(), "OutOfMemory is not retryable", failure)) return false;

    const rt::BufferStats after = f.pool.stats();
    if (!check(after.liveCount == before.liveCount, "liveCount grew on a refused allocation",
               failure)) {
        return false;
    }
    if (!check(after.allocCount == before.allocCount, "allocCount grew on a refused allocation",
               failure)) {
        return false;
    }
    return true;
}

// 6. alloc_zero_and_overflow_guard：bytes=0 → InvalidArgument；极大致取整溢出 →
//    InvalidArgument 不回绕；setQuotaBytes(0) = 零上限。
bool case_alloc_zero_and_overflow_guard(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;

    BufferDesc zero;
    zero.bytes = 0;
    Status s = f.pool.allocate(zero, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::InvalidArgument, "buffer", "allocate(bytes=0)", failure)) {
        return false;
    }

    // 取整溢出：bytes + (align-1) 回绕。
    BufferDesc huge;
    huge.bytes = ~static_cast<Bytes>(0);
    s = f.pool.allocate(huge, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::InvalidArgument, "buffer", "allocate(overflow)", failure)) {
        return false;
    }

    // 零上限：任何非零分配都 OutOfMemory。
    const Status q = f.pool.setQuotaBytes(0);
    if (!checkStatus(q, rt::Status::Code::Ok, "buffer", "setQuotaBytes(0)", failure)) return false;
    BufferDesc small;
    small.bytes = 64;
    s = f.pool.allocate(small, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::OutOfMemory, "buffer", "allocate with zero quota",
                     failure)) {
        return false;
    }
    return true;
}

// 7. write_region_no_overlap（G3；E01 走 submitOnce）：同块在同一 args 出现两次
//    （含一次 Write）→ bindForSubmit InvalidArgument；某块是另一在途提交的写块时
//    再绑写 → InvalidArgument（stage=buffer）。
bool case_write_region_no_overlap(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    BufferDesc desc;
    desc.bytes = 4096;
    desc.access = Access::ReadWrite;
    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;
    Status s = f.pool.allocate(desc, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;

    // (a) 同一提交里同一块出现两次（含一次 Write）。
    {
        std::vector<KernelArgDesc> args;
        KernelArgDesc readArg;
        readArg.kind = KernelArgDesc::Kind::BufferRef;
        readArg.buffer = id;
        readArg.access = Access::Read;
        args.push_back(readArg);
        KernelArgDesc writeArg = readArg;
        writeArg.access = Access::Write;
        args.push_back(writeArg);

        SubmissionId submit = 0;
        const Status bind = f.submitter.submitOnce(f.quickKernel, args, unitDispatch(),
                                                    [](const Completion&) {}, submit,
                                                    "runtime_core_selftest");
        if (!checkStatus(bind, rt::Status::Code::InvalidArgument, "buffer",
                         "duplicate buffer in one submission", failure)) {
            return false;
        }
        if (!check(bind.object == id, "error object is not the offending buffer id", failure)) {
            return false;
        }
    }

    // (b) 某块是另一在途提交的写块时再绑写。
    {
        // 用 test_support_access 直调 private 入口造一个在途写条目（不提交 GPU）。
        const SubmissionId fake = 4242;
        const Status bound = rt::test_support_access::bufferBindForSubmit(
            f.pool, id, fake, Access::Write, "runtime_core_selftest");
        if (!checkStatus(bound, rt::Status::Code::Ok, "buffer", "seed in-flight write entry",
                         failure)) {
            return false;
        }

        std::vector<KernelArgDesc> args;
        KernelArgDesc writeArg;
        writeArg.kind = KernelArgDesc::Kind::BufferRef;
        writeArg.buffer = id;
        writeArg.access = Access::Write;
        args.push_back(writeArg);

        SubmissionId submit = 0;
        const Status overlap = f.submitter.submitOnce(f.quickKernel, args, unitDispatch(),
                                                       [](const Completion&) {}, submit,
                                                       "runtime_core_selftest");
        if (!checkStatus(overlap, rt::Status::Code::InvalidArgument, "buffer",
                         "overlapping write region with in-flight submission", failure)) {
            return false;
        }
        if (!check(overlap.object == id, "error object is not the offending buffer id", failure)) {
            return false;
        }

        // 清掉造的条目，避免影响后面的计数断言。
        const Status unbound = rt::test_support_access::bufferUnbindForSubmit(
            f.pool, id, fake, "runtime_core_selftest");
        if (!checkStatus(unbound, rt::Status::Code::Ok, "buffer", "unbind seeded entry", failure)) {
            return false;
        }
    }
    return true;
}

// 8. release_inflight_then_reuse（G6 用例 8）：submitOnce（闸门在途）→ release →
//    块仍 InFlight（带 released 标记）、不进桶、同尺寸新 allocate 不得拿它 →
//    放行完成 → 入桶 → 同尺寸 allocate 命中复用。
bool case_release_inflight_then_reuse(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    BufferDesc desc;
    desc.bytes = 8192;
    desc.access = Access::ReadWrite;
    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;
    Status s = f.pool.allocate(desc, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;

    rt::test_support::CompletionWaiter waiter;
    SubmissionId submit = 0;
    s = submitBuffer(f.submitter, f.spinKernel, id, [&waiter](const Completion& c) {
        waiter.onDone(c);
    }, submit);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submitOnce", failure)) return false;

    // 在途时 release：块保持 InFlight，不进桶。
    s = f.pool.release(id, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "release while in flight", failure)) {
        return false;
    }
    const rt::BufferStats afterRelease = f.pool.stats();
    if (!check(afterRelease.inFlightCount == 1, "inFlightCount dropped after release", failure)) {
        return false;
    }
    if (!check(afterRelease.idleCount == 0, "released in-flight buffer entered the idle bucket",
               failure)) {
        return false;
    }

    // 在途期间同尺寸新 allocate 不得拿到它。
    BufferId other = 0;
    void* otherCpu = nullptr;
    Bytes otherBytes = 0;
    s = f.pool.allocate(desc, other, otherCpu, otherBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate during flight", failure)) {
        return false;
    }
    if (!check(other != id, "released in-flight buffer was handed out again", failure)) {
        return false;
    }

    // 等真实完成 → 块入桶。
    if (!check(waiter.waitFor(rt::test_support::kCompletionWaitMs),
               "completion hook did not arrive within the wait timeout", failure)) {
        return false;
    }
    const rt::BufferStats afterDone = f.pool.stats();
    if (!check(afterDone.inFlightCount == 0, "inFlightCount did not drop to 0 after completion",
               failure)) {
        return false;
    }
    if (!check(afterDone.idleCount == 1, "completed released buffer did not enter the idle bucket",
               failure)) {
        return false;
    }

    // 同尺寸 allocate 命中复用。
    const rt::BufferStats beforeReuse = f.pool.stats();
    BufferId reused = 0;
    void* reusedCpu = nullptr;
    Bytes reusedBytes = 0;
    s = f.pool.allocate(desc, reused, reusedCpu, reusedBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate after completion", failure)) {
        return false;
    }
    if (!check(reused == id, "allocate after completion did not reuse the released buffer",
               failure)) {
        return false;
    }
    const rt::BufferStats afterReuse = f.pool.stats();
    if (!check(afterReuse.reuseHits == beforeReuse.reuseHits + 1, "reuseHits did not grow by 1",
               failure)) {
        return false;
    }
    return true;
}

// 9. double_release_and_double_complete（不变式 5 / G3）：对已 released 块再 release →
//    NotFound、不改；对同一 (块,提交号) 重复 onLastComplete → 第二次 NotFound、条目表与
//    计数不变、块仍可被复用且只复用一次。
bool case_double_release_and_double_complete(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    // (a) 重复 release。
    BufferDesc descA;
    descA.bytes = 4096;
    descA.access = Access::ReadWrite;
    BufferId idA = 0;
    void* cpuA = nullptr;
    Bytes bytesA = 0;
    Status s = f.pool.allocate(descA, idA, cpuA, bytesA, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;

    s = f.pool.release(idA, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "first release", failure)) return false;
    const rt::BufferStats afterFirst = f.pool.stats();
    const Status again = f.pool.release(idA, "runtime_core_selftest");
    if (!checkStatus(again, rt::Status::Code::NotFound, "buffer", "second release", failure)) {
        return false;
    }
    if (!check(again.object == idA, "error object is not the buffer id", failure)) return false;
    const rt::BufferStats afterSecond = f.pool.stats();
    if (!check(afterSecond.idleCount == afterFirst.idleCount, "idleCount changed on double release",
               failure)) {
        return false;
    }
    if (!check(afterSecond.liveCount == afterFirst.liveCount, "liveCount changed on double release",
               failure)) {
        return false;
    }

    // (b) 重复 onLastComplete。用另一块（尺寸不同，避免与上面的桶混在一起）。
    BufferDesc descB;
    descB.bytes = 8192;
    descB.access = Access::ReadWrite;
    BufferId idB = 0;
    void* cpuB = nullptr;
    Bytes bytesB = 0;
    s = f.pool.allocate(descB, idB, cpuB, bytesB, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;

    const SubmissionId fake = 777;
    const Status bound = rt::test_support_access::bufferBindForSubmit(
        f.pool, idB, fake, Access::Read, "runtime_core_selftest");
    if (!checkStatus(bound, rt::Status::Code::Ok, "buffer", "seed in-flight entry", failure)) {
        return false;
    }
    const rt::BufferStats withEntry = f.pool.stats();

    const Status first = rt::test_support_access::bufferOnLastComplete(f.pool, idB, fake,
                                                                       "runtime_core_selftest");
    if (!checkStatus(first, rt::Status::Code::Ok, "buffer", "first onLastComplete", failure)) {
        return false;
    }
    const rt::BufferStats afterFirstComplete = f.pool.stats();
    if (!check(afterFirstComplete.inFlightCount == withEntry.inFlightCount - 1,
               "inFlightCount did not drop on completion", failure)) {
        return false;
    }

    const Status second = rt::test_support_access::bufferOnLastComplete(f.pool, idB, fake,
                                                                        "runtime_core_selftest");
    if (!checkStatus(second, rt::Status::Code::NotFound, "buffer", "second onLastComplete",
                     failure)) {
        return false;
    }
    if (!check(second.object == idB, "error object is not the buffer id", failure)) return false;
    const rt::BufferStats afterSecondComplete = f.pool.stats();
    if (!check(afterSecondComplete.inFlightCount == afterFirstComplete.inFlightCount,
               "inFlightCount changed on duplicate completion", failure)) {
        return false;
    }
    if (!check(afterSecondComplete.idleCount == afterFirstComplete.idleCount,
               "idleCount changed on duplicate completion", failure)) {
        return false;
    }
    if (!check(afterSecondComplete.liveCount == afterFirstComplete.liveCount,
               "liveCount changed on duplicate completion", failure)) {
        return false;
    }

    // (c) 块仍可被复用，且只复用一次。
    s = f.pool.release(idB, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "release", failure)) return false;

    const rt::BufferStats beforeReuse = f.pool.stats();
    BufferId reused = 0;
    void* reusedCpu = nullptr;
    Bytes reusedBytes = 0;
    s = f.pool.allocate(descA, reused, reusedCpu, reusedBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate after completion", failure)) {
        return false;
    }
    if (!check(reused == idA, "released buffer was not reusable", failure)) return false;
    const rt::BufferStats afterReuse = f.pool.stats();
    if (!check(afterReuse.reuseHits == beforeReuse.reuseHits + 1, "reuseHits did not grow by 1",
               failure)) {
        return false;
    }

    // 再要一块同尺寸：不能再次复用同一块（只复用一次）。
    const rt::BufferStats beforeSecond = f.pool.stats();
    BufferId again2 = 0;
    void* cpu2 = nullptr;
    Bytes bytes2 = 0;
    s = f.pool.allocate(descA, again2, cpu2, bytes2, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "second allocate after reuse", failure)) {
        return false;
    }
    if (!check(again2 != reused, "the same buffer was handed out twice in a row", failure)) {
        return false;
    }
    const rt::BufferStats afterThird = f.pool.stats();
    if (!check(afterThird.reuseHits == beforeSecond.reuseHits,
               "reuseHits grew on a second reuse of the same buffer", failure)) {
        return false;
    }
    return true;
}

// 10. completion_reclaims：正常完成 + release 后块回桶，命中复用（reuseHits+1）。
bool case_completion_reclaims(std::string& failure) {
    Fixture f;
    if (!f.device.available()) {
        failure = "device unavailable: " + f.device.reason();
        return false;
    }

    BufferDesc desc;
    desc.bytes = 4096;
    desc.access = Access::ReadWrite;
    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;
    Status s = f.pool.allocate(desc, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate", failure)) return false;

    rt::test_support::CompletionWaiter waiter;
    SubmissionId submit = 0;
    s = submitBuffer(f.submitter, f.quickKernel, id,
                     [&waiter](const Completion& c) { waiter.onDone(c); }, submit);
    if (!checkStatus(s, rt::Status::Code::Ok, "queue", "submitOnce", failure)) return false;
    if (!check(waiter.waitFor(rt::test_support::kCompletionWaitMs),
               "completion hook did not arrive within the wait timeout", failure)) {
        return false;
    }
    if (!check(waiter.completion().completed, "completion did not report success", failure)) {
        return false;
    }

    s = f.pool.release(id, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "release", failure)) return false;

    const rt::BufferStats beforeReuse = f.pool.stats();
    BufferId reused = 0;
    void* reusedCpu = nullptr;
    Bytes reusedBytes = 0;
    s = f.pool.allocate(desc, reused, reusedCpu, reusedBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Ok, "buffer", "allocate after release", failure)) {
        return false;
    }
    if (!check(reused == id, "released buffer was not reused", failure)) return false;
    const rt::BufferStats afterReuse = f.pool.stats();
    if (!check(afterReuse.reuseHits == beforeReuse.reuseHits + 1, "reuseHits did not grow by 1",
               failure)) {
        return false;
    }
    return true;
}

// 11. sysconf_fail_no_silent_align1（G6 注入缝）：Device(pageSizeQuery 返回 ≤0) 构造，
//     usableAlignment()==0，allocate 返 Internal(stage=buffer)，不按 1 兜底。
bool case_sysconf_fail_no_silent_align1(std::string& failure) {
    Device badDevice([]() -> long { return 0; });
    if (!check(badDevice.usableAlignment() == 0, "usableAlignment is not 0 after a failed query",
               failure)) {
        return false;
    }

    rt::BufferPool pool(badDevice);
    BufferDesc desc;
    desc.bytes = 4096;
    desc.access = Access::ReadWrite;
    BufferId id = 0;
    void* cpu = nullptr;
    Bytes outBytes = 0;
    const Status s = pool.allocate(desc, id, cpu, outBytes, "runtime_core_selftest");
    if (!checkStatus(s, rt::Status::Code::Internal, "buffer", "allocate with failed page-size query",
                     failure)) {
        return false;
    }
    if (!check(id == 0 && cpu == nullptr, "allocate handed out a buffer despite Internal", failure)) {
        return false;
    }
    return true;
}

const Case kCases[] = {
    {"alloc_basic_shared", false, case_alloc_basic_shared},
    {"align_from_usable", false, case_align_from_usable},
    {"inflight_not_reusable", true, case_inflight_not_reusable},
    {"overflow_revocable", false, case_overflow_revocable},
    {"alloc_exceeds_max_buffer_length", false, case_alloc_exceeds_max_buffer_length},
    {"alloc_zero_and_overflow_guard", false, case_alloc_zero_and_overflow_guard},
    {"write_region_no_overlap", false, case_write_region_no_overlap},
    {"release_inflight_then_reuse", true, case_release_inflight_then_reuse},
    {"double_release_and_double_complete", false, case_double_release_and_double_complete},
    {"completion_reclaims", false, case_completion_reclaims},
    {"sysconf_fail_no_silent_align1", false, case_sysconf_fail_no_silent_align1},
};

}  // namespace

// 命令行：可选的用例名列表（空格分隔）。给了名字就只跑这些用例，
// 便于把「带闸门（要等自旋上界）」和「不带闸门」的用例分开跑，
// 每次命令的时长控制在单步一分钟以内。不给名字就跑全部。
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
        const double wall =
            std::chrono::duration<double>(t1 - t0).count();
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
