// E01 测试支撑的实现（设计 §1.1 / §5.4 / §6）。
//
// 本文件是 ObjC++（ARC）：Metal / Foundation 类型只出现在这里。公开头
// （test_support.hpp）是纯 C++20。
//
// 归属（设计 §1.1 / §5.4）：本文件属 runtime_test_support 目标，**不进**
// runtime_core 目标；它依赖 runtime_core 的对象文件，但自持测试 library 与
// pipeline，与 PipelineCache 完全隔离（不调用 PipelineCache::get）。
//
// 编译方式：ARC（-fobjc-arc，由 CMake 的 E01 块指定）。仓库其它 .mm 不带 ARC，
// 本文件不引用它们的任何头。
//
// 两个测试内核（MSL 源码在运行时编译，本机没有离线 Metal 编译器）：
//   rt_spin_kernel  —— 纯有界自旋核：自旋到编译期常量上界后写完成标记并退出。
//                      实参是 `device volatile uint*`（设计 §6 的字面形式），
//                      保证每次自旋都真读内存、循环不被编译器优化掉。
//   rt_quick_kernel —— 立即写完成标记并退出，用于「正常完成」路径。
//   rt_copy_word_kernel —— 把源块的结果字拷到输出块的结果字（E02 用例 1/2 的
//                      第二批：Read 源块 + Write 输出块，验证同队列串行）。
//
// 与设计 §6 的一处偏离（已在 E01 报告写明，理由与探针依据见
// .runs/E01.runtime.01/gate-findings.md）：§6 要求宿主用因果开关放行闸门；
// 本机 Metal 端读 Shared 缓冲会命中 GPU 自己的缓存副本，宿主写闸门不被正在
// 自旋的核看到（同��份 MSL 两次跑得出相反结果），故改为纯有界自旋。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "test_support.hpp"
#include "queue.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace rt {
namespace test_support {
namespace {

constexpr const char* kStagePipeline = "pipeline";

Status makeStatus(Status::Code code, const char* stage, std::string_view task,
                  std::uint64_t object, std::string message) {
    Status s;
    s.code = code;
    s.stage = stage;
    s.task = std::string(task);
    s.object = object;
    s.message = std::move(message);
    return s;
}

// 自旋核的 MSL：纯有界自旋。cap 是编译期常量（设计 §6 的上界规则）。
// 实参用 `device volatile uint*`：每次自旋都真读一次内存，循环不会被优化掉，
// 同时给出本机可预测的自旋速率（约 3.0e7–5.0e7 次/秒）。
constexpr const char* kSpinMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void rt_spin_kernel(device volatile uint* words [[buffer(0)]],
                            uint tid [[thread_position_in_grid]]) {
    const uint64_t cap = 600000000ull;
    uint64_t spins = 0;
    uint64_t acc = 0;
    for (;;) {
        acc += (uint64_t)words[0];
        spins += 1;
        if (spins >= cap) break;
    }
    if (tid == 0) {
        words[1] = 42u;          // 完成标记
        words[2] = (uint)spins;  // 自旋次数
    }
}
)MSL";

// 快核：立即写完成标记并退出（正常完成路径）。
constexpr const char* kQuickMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void rt_quick_kernel(device uint* words [[buffer(0)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        words[1] = 42u;
        words[2] = 1u;
    }
}
)MSL";

// 拷贝核的 MSL：把源块的结果字（kResultWordIndex）拷进输出块的结果字。
// E02 用例 1/2 的第二批：同一命令队列上排在自旋核之后，若在途重叠抢跑，
// 拷到的就是自旋核写入前的值，会被断言抓住。
constexpr const char* kCopyWordMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void rt_copy_word_kernel(device const uint* src [[buffer(0)]],
                                device uint* dst [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        dst[1] = src[1];
    }
}
)MSL";

// 运行时编译一个 MSL 源并直编为 rt::Kernel（不经 PipelineCache）。
// 三个原生对象各持 +1，交给 detail::makeKernelHandle 统一接管。
Status compileMsl(Device& device, const char* source, const char* functionName, Kernel& out,
                  std::string_view task) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)test_support_access::deviceNative(device);
    if (dev == nil) {
        return makeStatus(Status::Code::DeviceLost, kStagePipeline, task, 0,
                          "no Metal device for test kernel compilation");
    }

    NSError* error = nil;
    id<MTLLibrary> library = [dev newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                options:nil
                                                  error:&error];
    if (library == nil) {
        NSString* why = error != nil ? error.localizedDescription : @"unknown error";
        return makeStatus(Status::Code::Internal, kStagePipeline, task, 0,
                          "test kernel library compilation failed: " +
                              std::string(why.UTF8String != nullptr ? why.UTF8String : "?"));
    }

    id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:functionName]];
    if (function == nil) {
        return makeStatus(Status::Code::Internal, kStagePipeline, task, 0,
                          "test kernel function not found in compiled library");
    }

    id<MTLComputePipelineState> pipeline = [dev newComputePipelineStateWithFunction:function
                                                                                error:&error];
    if (pipeline == nil) {
        NSString* why = error != nil ? error.localizedDescription : @"unknown error";
        return makeStatus(Status::Code::Internal, kStagePipeline, task, 0,
                          "test kernel pipeline creation failed: " +
                              std::string(why.UTF8String != nullptr ? why.UTF8String : "?"));
    }

    // 各 +1 交给 makeKernelHandle 的删除器释放。
    std::shared_ptr<void> handle = detail::makeKernelHandle((__bridge_retained void*)pipeline,
                                                            (__bridge_retained void*)library,
                                                            (__bridge_retained void*)function);
    out = test_support_access::makeKernel(handle);
    if (!out) {
        return makeStatus(Status::Code::Internal, kStagePipeline, task, 0,
                          "test kernel handle construction failed");
    }
    return ok();
}

}  // namespace

void CompletionWaiter::onDone(const Completion& completion) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        completion_ = completion;
        done_ = true;
    }
    cv_.notify_all();
}

bool CompletionWaiter::waitFor(std::uint64_t timeoutMs) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::milliseconds(timeoutMs), [this] { return done_; });
}

bool CompletionWaiter::completed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return done_;
}

const Completion& CompletionWaiter::completion() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return completion_;
}

Status compileSpinKernel(Device& device, Kernel& out, std::string_view task) {
    return compileMsl(device, kSpinMsl, "rt_spin_kernel", out, task);
}

Status compileQuickKernel(Device& device, Kernel& out, std::string_view task) {
    return compileMsl(device, kQuickMsl, "rt_quick_kernel", out, task);
}

Status compileCopyWordKernel(Device& device, Kernel& out, std::string_view task) {
    return compileMsl(device, kCopyWordMsl, "rt_copy_word_kernel", out, task);
}

void flushSharedCacheLine(const void* addr) {
    if (addr == nullptr) return;
    // ARM64：清数据缓存到 PoC（清理 + 作废），保证随后读到的是 GPU 写进内存的值。
    // 非 ARM64（如 Intel）没有这条指令，做不到就跳过（Apple Silicon 才是目标平台）。
#if defined(__aarch64__) || defined(__arm64__)
    asm volatile("dc civac, %0" : : "r"(addr) : "memory");
#else
    (void)addr;
#endif
}

}  // namespace test_support

// ---------------------------------------------------------------------------
// test_support_access：核心 private 入口的测试后门
// ---------------------------------------------------------------------------

Status test_support_access::bufferBindForSubmit(BufferPool& pool, BufferId id, SubmissionId submit,
                                                 Access access, std::string_view task) {
    const void* native = nullptr;
    return pool.bindForSubmit(id, submit, access, task, &native);
}

Status test_support_access::bufferUnbindForSubmit(BufferPool& pool, BufferId id,
                                                   SubmissionId submit, std::string_view task) {
    return pool.unbindForSubmit(id, submit, task);
}

Status test_support_access::bufferOnLastComplete(BufferPool& pool, BufferId id,
                                                 SubmissionId submit, std::string_view task) {
    return pool.onLastComplete(id, submit, task);
}

void* test_support_access::deviceNative(Device& device) { return device.nativeDevice(); }

Bytes test_support_access::deviceMaxBufferLength(Device& device) { return device.maxBufferLength(); }

Kernel test_support_access::makeKernel(std::shared_ptr<void> handle) { return Kernel(handle); }

void test_support_access::setQueueCompletionObserver(
    QueueSet& queueSet, std::function<void(BatchId, const Completion&)> observer) {
    queueSet.setCompletionObserverForTest(std::move(observer));
}

void test_support_access::setQueueCompletionTransform(
    QueueSet& queueSet, std::function<Completion(const Completion&)> transform) {
    queueSet.setCompletionTransformForTest(std::move(transform));
}

void test_support_access::setQueuePreRegistrationHook(
    QueueSet& queueSet, std::function<void(const QueueSet::PreRegistrationGate&)> hook) {
    queueSet.setPreRegistrationHookForTest(std::move(hook));
}

std::uint64_t test_support_access::queueDeferredHookCount(QueueSet& queueSet) {
    return queueSet.deferredHookCountForTest();
}

std::size_t test_support_access::queueBatchCount(QueueSet& queueSet) {
    return queueSet.batchCountForTest();
}

}  // namespace rt
