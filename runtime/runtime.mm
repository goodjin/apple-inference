// E 阶段运行时核心（E01 提交原语 + E02 批次层）的实现，单一 Objective-C++
// 翻译单元。
//
// 权威设计：docs/engine/design/E-runtime-core.md（v5）。本文件实现设计
// §1.0–§1.4、§2、§3.0/§3.4（到 Submitter 为止）、§4，以及 E02 批次层
// （§3.0–§3.5 的 QueueSet / classify；本卡不做 cancel——那是 E02.cancel.01）。
// 不做 E03 的流水线缓存。
//
// 所有 Metal / Foundation 类型只出现在本文件内；公开头文件是纯 C++20。
// 编译方式：ARC（-fobjc-arc，由 CMake 的 E01 块指定；仓库其它 .mm 不带 ARC，
// 本文件不引用它们的任何头）。
//
// 线程安全（设计 §1.3）：三把锁（池锁 / 提交器锁 / 队列锁）任何路径都不同时
// 持有两把。提交固定序：分配提交号 → 池锁逐块校验绑定并取原生副本 → 提交器锁
// 建命令缓冲、编码、注册回调、commit；失败时先放提交器锁再回滚池绑定。
// 回调进入时不持任何锁：读 status/error → 池锁减在途 → 释放 → 调 onDone。
// 绝不持锁调 waitUntilCompleted。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "runtime.hpp"
#include "queue.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// 页大小查询（设计 §1.0 / §2.2 的唯一注入缝的默认实现）。
long sysconf_page_size() { return ::sysconf(_SC_PAGESIZE); }

namespace rt {
namespace {

constexpr const char* kStageBuffer = "buffer";
constexpr const char* kStageQueue = "queue";

Status makeStatus(Status::Code code, const char* stage, std::string_view task, std::uint64_t object,
                  std::string message) {
    Status s;
    s.code = code;
    s.stage = stage;
    s.task = std::string(task);
    s.object = object;
    s.message = std::move(message);
    return s;
}

// Access 的能力判断：Write 与 ReadWrite 都含写。
bool hasWrite(Access a) { return a == Access::Write || a == Access::ReadWrite; }

// 把一个 +1 的 ObjC 指针包进 shared_ptr<void>；删除器在 .mm 内释放它。
std::shared_ptr<void> makeObjHandle(void* retained) {
    return std::shared_ptr<void>(retained, [](void* p) {
        id obj = (__bridge_transfer id)p;
        (void)obj;
    });
}

std::string nsToStd(NSString* s) {
    if (s == nil) return std::string();
    const char* utf8 = s.UTF8String;
    if (utf8 == nullptr) return std::string();
    return std::string(utf8);
}

}  // namespace

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

Status ok() {
    Status s;
    s.code = Status::Code::Ok;
    return s;
}

bool Status::retryable() const {
    // 设计 §3.5：只有 OutOfMemory / Timeout 可重试，未知保守为不可重试。
    return code == Code::OutOfMemory || code == Code::Timeout;
}

// ---------------------------------------------------------------------------
// detail：原生句柄的共享所有权
// ---------------------------------------------------------------------------

namespace detail {

std::shared_ptr<void> makeKernelHandle(void* pipelineState, void* library, void* function) {
    auto* native = new KernelNative();
    native->pipelineState = pipelineState;
    native->library = library;
    native->function = function;

    // 线程组上限取流水线上限本身（id<MTLComputePipelineState> 的只读属性），
    // 不是编译选项里的同名参数。
    id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>)pipelineState;
    native->maxTotalThreadsPerThreadgroup =
        ps != nil ? static_cast<std::uint32_t>(ps.maxTotalThreadsPerThreadgroup) : 0u;

    return std::shared_ptr<void>(native, [](void* p) {
        KernelNative* n = static_cast<KernelNative*>(p);
        id ps = (__bridge_transfer id<MTLComputePipelineState>)n->pipelineState;
        id lib = (__bridge_transfer id<MTLLibrary>)n->library;
        id fn = (__bridge_transfer id<MTLFunction>)n->function;
        (void)ps;
        (void)lib;
        (void)fn;
        delete n;
    });
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

namespace {

// 设备工厂的默认实现（v5.1 注入缝）：取系统默认设备，以 +1（bridge
// retained）的 void* 返回；Device 构造用 __bridge_transfer 接管所有权。
void* system_device_retained() {
    return (__bridge_retained void*)MTLCreateSystemDefaultDevice();
}

}  // namespace

Device::Device(std::function<long()> pageSizeQuery, std::function<void*()> deviceFactory) {
    // 页大小注入缝（设计 G6）：构造时查一次；失败返回 0，不按 1 兜底。
    long page = -1;
    if (pageSizeQuery) page = pageSizeQuery();
    alignment_ = page > 0 ? static_cast<Bytes>(page) : 0;

    // 设备工厂注入缝（v5.1 §10.2 用例 8）：缺省取系统默认设备（默认路径行为
    // 不变）；测试注入返回 nullptr 的工厂造 available()==false。nil 时
    // deviceKey / deviceName 留空，不解引用空指针。
    void* retained = deviceFactory ? deviceFactory() : system_device_retained();
    id<MTLDevice> dev = (__bridge_transfer id<MTLDevice>)retained;
    if (dev == nil) {
        available_ = false;
        reason_ = deviceFactory ? "injected device factory returned nil - no Metal device"
                                : "MTLCreateSystemDefaultDevice returned nil - no Metal device";
        return;
    }

    native_ = makeObjHandle((__bridge_retained void*)dev);
    available_ = true;
    deviceName_ = nsToStd(dev.name);

    // deviceKey = registryID + 名称 + 系统/SDK 版本串（设计 §1.0 / F3）。
    NSString* osVersion = [[NSProcessInfo processInfo] operatingSystemVersionString];
    const std::uint32_t sdk = static_cast<std::uint32_t>(__MAC_OS_X_VERSION_MAX_ALLOWED);
    const std::string sdkString = std::to_string(sdk / 10000) + "." +
                                  std::to_string((sdk / 100) % 100) + "." + std::to_string(sdk % 100);
    deviceKey_ = "registryID=" + std::to_string(static_cast<std::uint64_t>(dev.registryID)) +
                 ";name=" + deviceName_ + ";os=" + nsToStd(osVersion) + ";sdk=" + sdkString;
}

Device::~Device() {
    native_.reset();
}

Bytes Device::maxBufferLength() const {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)native_.get();
    if (dev == nil) return 0;
    return static_cast<Bytes>(dev.maxBufferLength);
}

// ---------------------------------------------------------------------------
// BufferPool
// ---------------------------------------------------------------------------

struct BufferPool::Impl {
    struct Entry {
        SubmissionId submit = 0;
        Access access = Access::Read;
    };

    struct Block {
        BufferId id = 0;
        Bytes bytes = 0;               // 对齐后的实际字节数
        std::shared_ptr<void> native;  // id<MTLBuffer>（+1）
        void* cpu = nullptr;           // contents（Shared 存储，CPU 可见）
        Access declared = Access::ReadWrite;
        bool callerReleased = false;
        bool inBucket = false;
        std::vector<Entry> entries;  // 在途条目表：(提交号, 访问模式)
    };

    explicit Impl(Device& dev) : device(dev) {}

    Device& device;
    std::mutex mutex;
    std::unordered_map<BufferId, Block> blocks;
    std::vector<BufferId> bucket;  // 空闲桶（只有 Idle 块在桶里）
    BufferId nextId = 1;
    bool quotaSet = false;
    Bytes quota = 0;
    BufferStats st;

    // 块进入空闲桶：live 减、idle 加（设计 §2.4 转移表）。
    void enterBucket(Block& b) {
        b.inBucket = true;
        bucket.push_back(b.id);
        st.idleBytes += b.bytes;
        st.idleCount += 1;
        st.liveBytes -= b.bytes;
        st.liveCount -= 1;
    }

    // 块离开空闲桶：idle 减、live 加。
    void leaveBucket(Block& b) {
        b.inBucket = false;
        st.idleBytes -= b.bytes;
        st.idleCount -= 1;
        st.liveBytes += b.bytes;
        st.liveCount += 1;
    }

    // 回滚本次提交已绑定的条目（设计 §1.3 步骤 ②：任一校验失败就回滚）。
    // 只删条目，不做「已释放 → 入桶」的转移：调用方仍持有该块。
    void rollbackLocked(const std::vector<BufferId>& bound, SubmissionId submit) {
        for (BufferId id : bound) {
            auto it = blocks.find(id);
            if (it == blocks.end()) continue;
            Block& b = it->second;
            for (size_t i = 0; i < b.entries.size(); ++i) {
                if (b.entries[i].submit == submit) {
                    b.entries.erase(b.entries.begin() + static_cast<long>(i));
                    if (b.entries.empty()) {
                        st.inFlightBytes -= b.bytes;
                        st.inFlightCount -= 1;
                    }
                    break;
                }
            }
        }
    }

    // 单块绑定校验 + 绑定（池锁内调用）。失败返 Status，不改任何状态。
    Status bindOneLocked(BufferId id, SubmissionId submit, Access access, std::string_view task,
                         const void** outNative) {
        auto it = blocks.find(id);
        if (it == blocks.end()) {
            return makeStatus(Status::Code::NotFound, kStageBuffer, task, id, "unknown buffer id");
        }
        Block& b = it->second;

        if (b.callerReleased) {
            return makeStatus(Status::Code::InvalidArgument, kStageBuffer, task, id,
                              "buffer already released by caller");
        }
        // 不变式 3：声明只读的块不得被绑成写块。
        if (b.declared == Access::Read && hasWrite(access)) {
            return makeStatus(Status::Code::InvalidArgument, kStageBuffer, task, id,
                              "write binding on a read-only buffer");
        }
        // 不变式 3：一个块在同一提交内出现两次。
        for (const Entry& e : b.entries) {
            if (e.submit == submit) {
                return makeStatus(Status::Code::InvalidArgument, kStageBuffer, task, id,
                                  "buffer bound twice in one submission");
            }
        }
        // 不变式 6：某块是未完成提交的写块时，另一提交不能再把它当写块。
        if (hasWrite(access)) {
            for (const Entry& e : b.entries) {
                if (hasWrite(e.access)) {
                    return makeStatus(Status::Code::InvalidArgument, kStageBuffer, task, id,
                                      "overlapping write region with an in-flight submission");
                }
            }
        }

        if (b.entries.empty()) {
            st.inFlightBytes += b.bytes;
            st.inFlightCount += 1;
        }
        Entry entry;
        entry.submit = submit;
        entry.access = access;
        b.entries.push_back(entry);

        if (outNative != nullptr) *outNative = b.native.get();
        return ok();
    }
};

BufferPool::BufferPool(Device& device)
    : impl_(std::make_unique<Impl>(device)), device_(device) {}

BufferPool::~BufferPool() {
    // 池析构：释放所有原生缓冲。桶里空闲块按设计 §2.4 记 freeCount 并回退
    // idle 计数；live 口径不动（块随池一起消失）。
    for (auto& kv : impl_->blocks) {
        if (kv.second.inBucket) {
            impl_->st.freeCount += 1;
            impl_->st.idleBytes -= kv.second.bytes;
            impl_->st.idleCount -= 1;
        }
        kv.second.native.reset();
    }
}

Status BufferPool::setQuotaBytes(Bytes quota) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->quotaSet = true;
    impl_->quota = quota;
    return ok();
}

BufferStats BufferPool::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->st;
}

Bytes BufferPool::usableAlignment() const { return impl_->device.usableAlignment(); }

Status BufferPool::allocate(const BufferDesc& desc, BufferId& out, void*& cpuPtr, Bytes& outBytes,
                            std::string_view task) {
    out = 0;
    cpuPtr = nullptr;
    outBytes = 0;

    if (!impl_->device.available()) {
        return makeStatus(Status::Code::DeviceLost, kStageBuffer, task, 0,
                          "device unavailable: " + impl_->device.reason());
    }
    if (desc.bytes == 0) {
        return makeStatus(Status::Code::InvalidArgument, kStageBuffer, task, 0,
                          "zero-sized allocation requested");
    }

    // 对齐（设计 §2.2）：一律用 Device::usableAlignment()，失败显式 Internal。
    const Bytes align = impl_->device.usableAlignment();
    if (align == 0) {
        return makeStatus(Status::Code::Internal, kStageBuffer, task, 0,
                          "usable alignment unavailable (page size query failed)");
    }

    // 取整溢出检查：bytes + (align-1) 不能回绕（设计 §4）。
    const Bytes maxBytes = std::numeric_limits<Bytes>::max();
    if (desc.bytes > maxBytes - (align - 1)) {
        return makeStatus(Status::Code::InvalidArgument, kStageBuffer, task, 0,
                          "alignment rounding overflows");
    }
    const Bytes aligned = ((desc.bytes + (align - 1)) / align) * align;

    // 设备侧上限：超过 maxBufferLength 一律 OutOfMemory，计数不增长（设计 §4）。
    const Bytes deviceLimit = impl_->device.maxBufferLength();
    if (deviceLimit != 0 && aligned > deviceLimit) {
        return makeStatus(Status::Code::OutOfMemory, kStageBuffer, task, 0,
                          "allocation exceeds device maxBufferLength");
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);

    // 配额（设计 §2.4）：未设 = 不限；0 = 零上限；超限 OutOfMemory 可重试。
    if (impl_->quotaSet) {
        const Bytes live = impl_->st.liveBytes;
        if (live > maxBytes - aligned || live + aligned > impl_->quota) {
            return makeStatus(Status::Code::OutOfMemory, kStageBuffer, task, 0,
                              "allocation exceeds pool quota");
        }
    }

    // 复用桶里同尺寸、同声明模式的 Idle 块（设计 §2.3）。
    Impl::Block* reuse = nullptr;
    for (BufferId id : impl_->bucket) {
        auto it = impl_->blocks.find(id);
        if (it == impl_->blocks.end()) continue;
        Impl::Block& b = it->second;
        if (b.bytes != aligned || b.declared != desc.access) continue;
        if (!b.entries.empty() || !b.callerReleased) continue;  // 只有 Idle 块可复用
        reuse = &b;
        break;
    }

    if (reuse != nullptr) {
        Impl::Block& b = *reuse;
        impl_->leaveBucket(b);
        b.callerReleased = false;
        impl_->st.reuseHits += 1;
        impl_->st.allocCount += 1;
        impl_->st.peakBytes = std::max(impl_->st.peakBytes, impl_->st.liveBytes);
        out = b.id;
        cpuPtr = b.cpu;
        outBytes = b.bytes;
        return ok();
    }

    // 新建块。
    id<MTLDevice> dev = (__bridge id<MTLDevice>)impl_->device.nativeDevice();
    id<MTLBuffer> buffer = [dev newBufferWithLength:aligned
                                             options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        return makeStatus(Status::Code::OutOfMemory, kStageBuffer, task, 0,
                          "Metal buffer allocation rejected");
    }

    Impl::Block b;
    b.id = impl_->nextId++;
    b.bytes = aligned;
    b.native = makeObjHandle((__bridge_retained void*)buffer);
    b.cpu = buffer.contents;
    b.declared = desc.access;
    b.callerReleased = false;
    b.inBucket = false;

    const BufferId newId = b.id;
    impl_->blocks.emplace(newId, std::move(b));
    impl_->st.allocCount += 1;
    impl_->st.liveBytes += aligned;
    impl_->st.liveCount += 1;
    impl_->st.peakBytes = std::max(impl_->st.peakBytes, impl_->st.liveBytes);

    out = newId;
    cpuPtr = impl_->blocks.at(newId).cpu;
    outBytes = aligned;
    return ok();
}

Status BufferPool::release(BufferId id, std::string_view task) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->blocks.find(id);
    if (it == impl_->blocks.end()) {
        return makeStatus(Status::Code::NotFound, kStageBuffer, task, id, "unknown buffer id");
    }
    Impl::Block& b = it->second;
    if (b.callerReleased) {
        // 设计 §2.4 转移表补行：release 已 released 的块返 NotFound，不改任何东西。
        return makeStatus(Status::Code::NotFound, kStageBuffer, task, id, "buffer already released");
    }

    b.callerReleased = true;
    if (b.entries.empty()) {
        impl_->enterBucket(b);  // release 不等于可复用：在途时保持 InFlight
    }
    return ok();
}

Status BufferPool::bindForSubmit(BufferId id, SubmissionId submit, Access access,
                                 std::string_view task, const void** outNative) {
    if (outNative != nullptr) *outNative = nullptr;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->bindOneLocked(id, submit, access, task, outNative);
}

Status BufferPool::bindAllForSubmit(const std::vector<BindRequest>& requests, SubmissionId submit,
                                    std::string_view task, std::vector<const void*>& outNative) {
    outNative.clear();
    outNative.reserve(requests.size());

    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<BufferId> bound;

    for (const BindRequest& req : requests) {
        const void* native = nullptr;
        Status s = impl_->bindOneLocked(req.buffer, submit, req.access, task, &native);
        if (s.code != Status::Code::Ok) {
            // 任一块校验失败：回滚本次已绑定的块（设计 §1.3 步骤 ②）。
            impl_->rollbackLocked(bound, submit);
            return s;
        }
        bound.push_back(req.buffer);
        outNative.push_back(native);
    }

    return ok();
}

Status BufferPool::unbindForSubmit(BufferId id, SubmissionId submit, std::string_view task) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->blocks.find(id);
    if (it == impl_->blocks.end()) {
        return makeStatus(Status::Code::NotFound, kStageBuffer, task, id, "unknown buffer id");
    }
    Impl::Block& b = it->second;
    for (size_t i = 0; i < b.entries.size(); ++i) {
        if (b.entries[i].submit == submit) {
            b.entries.erase(b.entries.begin() + static_cast<long>(i));
            if (b.entries.empty()) {
                impl_->st.inFlightBytes -= b.bytes;
                impl_->st.inFlightCount -= 1;
            }
            return ok();
        }
    }
    return makeStatus(Status::Code::NotFound, kStageBuffer, task, id,
                      "no in-flight entry for this submission");
}

Status BufferPool::onLastComplete(BufferId id, SubmissionId submit, std::string_view task) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->blocks.find(id);
    if (it == impl_->blocks.end()) {
        return makeStatus(Status::Code::NotFound, kStageBuffer, task, id, "unknown buffer id");
    }
    Impl::Block& b = it->second;
    for (size_t i = 0; i < b.entries.size(); ++i) {
        if (b.entries[i].submit == submit) {
            b.entries.erase(b.entries.begin() + static_cast<long>(i));
            if (b.entries.empty()) {
                impl_->st.inFlightBytes -= b.bytes;
                impl_->st.inFlightCount -= 1;
                if (b.callerReleased) {
                    impl_->enterBucket(b);  // 已 release：完成事件到达才入桶
                }
            }
            return ok();
        }
    }
    // 不变式 5：条目不存在（含重复调用）返 NotFound，计数不变。
    return makeStatus(Status::Code::NotFound, kStageBuffer, task, id,
                      "no in-flight entry for this submission");
}

// ---------------------------------------------------------------------------
// Submitter
// ---------------------------------------------------------------------------

namespace {

// 完成回调要用的状态：跨线程传递，靠 shared_ptr 保活。
struct CompletionState {
    BufferPool* pool = nullptr;
    std::vector<BufferId> bound;
    SubmissionId submit = 0;
    std::string task;
    std::function<void(const Completion&)> onDone;
};

}  // namespace

Submitter::Submitter(Device& device, BufferPool& pool) : device_(device), pool_(pool) {
    if (!device_.available()) return;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_.nativeDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (queue != nil) queue_ = makeObjHandle((__bridge_retained void*)queue);
}

Submitter::~Submitter() {
    queue_.reset();
}

Status Submitter::submitOnce(const Kernel& kernel, const std::vector<KernelArgDesc>& args,
                             const Dispatch& dispatch, std::function<void(const Completion&)> onDone,
                             SubmissionId& out, std::string_view task) {
    out = 0;

    if (!device_.available()) {
        return makeStatus(Status::Code::DeviceLost, kStageQueue, task, 0,
                          "device unavailable: " + device_.reason());
    }
    if (!kernel) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0, "empty kernel handle");
    }

    const detail::KernelNative* native =
        static_cast<const detail::KernelNative*>(kernel.nativeHandle());
    if (native == nullptr || native->pipelineState == nullptr) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                          "kernel handle has no pipeline state");
    }

    // 调度几何校验（设计 §3.4 / G9）：任一维为 0、线程组超出流水线上限都拒绝。
    for (int i = 0; i < 3; ++i) {
        if (dispatch.groupsPerGrid[i] == 0 || dispatch.threadsPerGroup[i] == 0) {
            return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                              "dispatch geometry has a zero dimension");
        }
    }
    const std::uint64_t threadsPerGroup =
        static_cast<std::uint64_t>(dispatch.threadsPerGroup[0]) *
        static_cast<std::uint64_t>(dispatch.threadsPerGroup[1]) *
        static_cast<std::uint64_t>(dispatch.threadsPerGroup[2]);
    if (threadsPerGroup > static_cast<std::uint64_t>(native->maxTotalThreadsPerThreadgroup)) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                          "threadsPerGroup exceeds the pipeline limit");
    }

    // ConstBytes 实参长度上限 4 KiB（设计 §9）。
    for (const KernelArgDesc& arg : args) {
        if (arg.kind == KernelArgDesc::Kind::ConstBytes && arg.byteLen > 4096) {
            return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                              "constant argument larger than 4 KiB");
        }
    }

    // ① 分配提交号（单调，从 1 起）。
    const SubmissionId submit = nextSubmit_.fetch_add(1);

    // ② 池锁：逐块校验 + 绑定，并把原生缓冲对象取到本地副本。
    std::vector<BufferPool::BindRequest> requests;
    std::vector<const void*> boundNative;
    requests.reserve(args.size());
    boundNative.reserve(args.size());
    for (const KernelArgDesc& arg : args) {
        if (arg.kind != KernelArgDesc::Kind::BufferRef) continue;
        BufferPool::BindRequest req;
        req.buffer = arg.buffer;
        req.access = arg.access;
        requests.push_back(req);
    }

    Status bindStatus = pool_.bindAllForSubmit(requests, submit, task, boundNative);
    if (bindStatus.code != Status::Code::Ok) return bindStatus;

    // ③ 提交器锁：建命令缓冲、编码、注册回调、commit。
    auto state = std::make_shared<CompletionState>();
    state->pool = &pool_;
    state->submit = submit;
    state->task = std::string(task);
    state->onDone = std::move(onDone);
    for (const KernelArgDesc& arg : args) {
        if (arg.kind == KernelArgDesc::Kind::BufferRef) state->bound.push_back(arg.buffer);
    }

    bool encoded = false;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_.get();
        id<MTLCommandBuffer> cmdBuf = queue != nil ? [queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> encoder = cmdBuf != nil ? [cmdBuf computeCommandEncoder] : nil;
        if (encoder == nil) {
            encoded = false;
        } else {
            id<MTLComputePipelineState> pipeline =
                (__bridge id<MTLComputePipelineState>)native->pipelineState;
            [encoder setComputePipelineState:pipeline];
            size_t nativeIndex = 0;
            for (size_t i = 0; i < args.size(); ++i) {
                const KernelArgDesc& arg = args[i];
                if (arg.kind == KernelArgDesc::Kind::BufferRef) {
                    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)boundNative[nativeIndex++];
                    [encoder setBuffer:buffer offset:0 atIndex:i];
                } else {
                    [encoder setBytes:arg.bytes length:arg.byteLen atIndex:i];
                }
            }
            const MTLSize grid = MTLSizeMake(dispatch.groupsPerGrid[0], dispatch.groupsPerGrid[1],
                                             dispatch.groupsPerGrid[2]);
            const MTLSize group = MTLSizeMake(dispatch.threadsPerGroup[0], dispatch.threadsPerGroup[1],
                                              dispatch.threadsPerGroup[2]);
            [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
            [encoder endEncoding];

            // 回调先注册，再 commit（设计 §3.1 / §11.9）。
            [cmdBuf addCompletedHandler:^(id<MTLCommandBuffer> finished) {
                Completion c;
                const MTLCommandBufferStatus status = finished.status;
                c.rawStatus = static_cast<std::int64_t>(status);
                c.completed = (status == MTLCommandBufferStatusCompleted);
                if (finished.error != nil) {
                    c.errorCode = static_cast<std::uint64_t>(finished.error.code);
                }
                c.gpuStart = finished.GPUStartTime;
                c.gpuEnd = finished.GPUEndTime;

                // 回调顺序（设计 §1.3）：池锁减在途 → 释放 → 调 onDone。
                if (state->pool != nullptr) {
                    for (BufferId id : state->bound) {
                        state->pool->onLastComplete(id, state->submit, state->task);
                    }
                }
                if (state->onDone) state->onDone(c);
            }];
            [cmdBuf commit];
            encoded = true;
        }
    }

    if (!encoded) {
        // 回滚前先放提交器锁（设计 §1.3 / G2）。
        for (BufferId id : state->bound) {
            pool_.unbindForSubmit(id, submit, task);
        }
        return makeStatus(Status::Code::Internal, kStageQueue, task, 0,
                          "command buffer encoding or commit failed");
    }

    out = submit;
    return ok();
}

// ---------------------------------------------------------------------------
// E02 批次层（设计 §3.0–§3.5，v5；本卡 = E02.core.01，不含 cancel）
// ---------------------------------------------------------------------------

Status classify(std::int64_t commandBufferStatus, std::uint64_t commandBufferError) {
    // §3.5 首行：Completed(4) 是完成事实，压过任何 errorCode。§3.5 表规定
    // classify 的所有行 stage 都是 "queue"（含 Ok 行），不走 ok()（stage 空串）。
    if (commandBufferStatus == static_cast<std::int64_t>(MTLCommandBufferStatusCompleted)) {
        return makeStatus(Status::Code::Ok, kStageQueue, "", 0, "");
    }
    Status s;
    s.stage = kStageQueue;
    if (commandBufferError == static_cast<std::uint64_t>(MTLCommandBufferErrorTimeout)) {
        s.code = Status::Code::Timeout;          // 可重试（retryable() 推出）
    } else if (commandBufferError ==
               static_cast<std::uint64_t>(MTLCommandBufferErrorOutOfMemory)) {
        s.code = Status::Code::OutOfMemory;      // 可重试（retryable() 推出）
    } else if (commandBufferError ==
               static_cast<std::uint64_t>(MTLCommandBufferErrorDeviceRemoved)) {
        s.code = Status::Code::DeviceLost;
    } else {
        // 资源/用法（3 PageFault、9 InvalidResource、10 Memoryless）、权限
        // （4 AccessRevoked、7 NotPermitted）、实现内部（1 Internal、
        // 12 StackOverflow）与其余全部未知码 → Internal（不可重试，§3.5 表）。
        s.code = Status::Code::Internal;
    }
    return s;
}

QueueSet::QueueSet(Device& device, BufferPool& pool) : device_(device), submitter_(device, pool) {}

QueueSet::~QueueSet() {
    // 析构 drain（§3.2）：等所有已登记批次 finished 后才返回（不设超时）——
    // 调用方不必先等在途批次，但析构会阻塞到它们真实完成。前提：析构期间
    // 没有线程正在调用本类的任何方法（含尚未返回的 submit），且不在完成回调
    // 或钩子里析构（见 queue.hpp 的析构前提）。
    // finishBatch 的 notify_all 在临界区内做，所以本函数一旦观察到全部
    // finished，唤醒它的回调线程已经交还队列锁，不会再访问本对象。
    std::unique_lock<std::mutex> lock(queueMutex_);
    queueCv_.wait(lock, [this] {
        for (const auto& entry : batches_) {
            if (!entry.second->finished) return false;
        }
        return true;
    });
}

QueueId QueueSet::createQueue(std::string_view task) {
    (void)task;  // 只为签名齐备；单队列的创建不使用
    std::lock_guard<std::mutex> lock(queueMutex_);
    if (queueCreated_) return 0;  // 再次创建：0 = 无效队列 id（§1.2 注的编码）
    queueCreated_ = true;
    return 1;
}

Status QueueSet::submit(QueueId queue, const std::vector<KernelArgDesc>& args,
                        const Kernel& kernel, const Dispatch& dispatch, BatchId& out,
                        std::string_view task) {
    out = 0;

    // 设备检查（§10.2 用例 8）：优先于队列层其它校验。createQueue / wait /
    // batchInfo / cancel 不做设备校验（§1.0：设备只在提交路径判）。
    if (!device_.available()) {
        return makeStatus(Status::Code::DeviceLost, kStageQueue, task, 0,
                          "device unavailable: " + device_.reason());
    }

    // 队列层校验（§3.4/G9）：全部在碰缓冲池之前拒绝；失败不绑任何块、
    // 不留下批次记录。
    if (queue != 1) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, queue,
                          "queue set holds a single queue (id 1)");
    }
    if (!kernel) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                          "empty kernel handle");
    }
    for (int i = 0; i < 3; ++i) {
        if (dispatch.groupsPerGrid[i] == 0 || dispatch.threadsPerGroup[i] == 0) {
            return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                              "dispatch geometry has a zero dimension");
        }
    }

    // 批次槽：先建记录，回调闭包只捕获槽。submitOnce 成功后在队列锁内填
    // 批次号并登记；失败则丢弃（§3.2：不留 finished=false 的孤儿记录）。
    // 调 submitOnce 时不持队列锁（三锁互不嵌套，§1.3）。
    auto record = std::make_shared<BatchRecord>();
    Status s = submitter_.submitOnce(
        kernel, args, dispatch,
        [this, record](const Completion& c) {
            // 完成事实变换钩子（§3.5，只给测试）：回调入口先按队列锁取
            // 副本，锁外把真实 Completion 换成合成 Completion 再交给
            // finishBatch；真实回调链（块回收 → onDone → 置态）照常。
            std::function<Completion(const Completion&)> transform;
            {
                std::lock_guard<std::mutex> lock(queueMutex_);
                transform = completionTransform_;
            }
            const Completion effective = transform ? transform(c) : c;
            finishBatch(record, effective);
        },
        out, task);
    if (s.code != Status::Code::Ok) return s;

    // 登记前闸门（只给测试用，§3.2）：submitOnce 成功返回之后、取队列锁登记
    // 之前调用。此刻不持队列锁、批次记录还没登记；钩子在这里等「该批的真
    // 实完成回调已进入 finishBatch」，返回后本调用才登记。
    {
        std::function<void(const PreRegistrationGate&)> gateHook;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            gateHook = preRegistrationHook_;
        }
        if (gateHook) {
            PreRegistrationGate gate(*this, out, record);
            gateHook(gate);
        }
    }

    // 登记批次（§3.2）：registered 与 pendingHook 在同一把锁下串行，
    // 「回调早于登记」时把观察钩子推迟到这里调（恰一次、批次号正确）。
    // 钩子在锁内取副本、锁外调用（N3）。
    bool deferredHook = false;
    Completion deferredCompletion;
    std::function<void(BatchId, const Completion&)> deferredObserver;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        record->id = out;
        batches_[out] = record;
        record->registered = true;
        deferredHook = record->pendingHook;
        if (deferredHook) ++deferredHookCount_;  // 推迟路径计数（只给测试读）
        record->pendingHook = false;  // 取走：此后 finishBatch 自己派钩子
        deferredCompletion = record->pendingCompletion;
        deferredObserver = completionObserver_;
    }
    if (deferredHook && deferredObserver) {
        deferredObserver(out, deferredCompletion);
    }
    return ok();
}

void QueueSet::finishBatch(const std::shared_ptr<BatchRecord>& record,
                           const Completion& c) {
    // 回调线程进入时无锁（§1.3）。此处绝不提交新批次（onDone 只记账）。
    bool callHook = false;
    std::function<void(BatchId, const Completion&)> hook;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        if (record->state == BatchState::Cancelled) {
            // 取消粘住（§3.1 / §3.3）：不覆盖终态，只置 finished 与 gpu 时间；
            // 失败回调补 error 供诊断（成功回调不动 error）。块条目此时已由
            // 回调体清空，finished 是发布点（§3.4）。
            if (!c.completed) record->error = classify(c.rawStatus, c.errorCode);
        } else if (c.completed) {
            record->state = BatchState::Completed;
        } else {
            record->state = BatchState::Failed;
            record->error = classify(c.rawStatus, c.errorCode);
        }
        record->gpuStart = c.gpuStart;
        record->gpuEnd = c.gpuEnd;
        record->finished = true;  // 发布点（§3.4）：此时块条目必已清空
        if (record->registered) {
            callHook = true;
            hook = completionObserver_;  // 锁内取副本（N3）
        } else if (!record->pendingHook) {
            record->pendingHook = true;  // 回调早于登记：钩子推迟到 submit
            record->pendingCompletion = c;
        }
        // 通知放在临界区内（§3.2 析构前提）：析构 drain 观察到全部 finished
        // 之后，唤醒等待者的回调线程已经交还队列锁，不会再访问 queueCv_。
        queueCv_.notify_all();
    }
    if (callHook && hook) {
        // 锁外派钩子（观察代码不得经由本类加锁）。
        hook(record->id, c);
    }
}

void QueueSet::snapshotLocked(const BatchRecord& record, BatchInfo& out) {
    out.id = record.id;
    out.state = record.state;
    out.finished = record.finished;
    out.error = record.error;
    // 快照点的 error.object 只给 Failed 批补本批 id（§3.5）：Ok / Cancelled
    // 的 error 不带对象。
    if (record.state == BatchState::Failed) out.error.object = record.id;
    out.gpuStart = record.gpuStart;
    out.gpuEnd = record.gpuEnd;
}

Status QueueSet::wait(BatchId id, std::uint64_t timeoutMs, BatchInfo& out) {
    out = BatchInfo{};
    std::unique_lock<std::mutex> lock(queueMutex_);
    const auto it = batches_.find(id);
    if (it == batches_.end()) {
        return makeStatus(Status::Code::NotFound, kStageQueue, "", id, "no such batch");
    }
    const std::shared_ptr<BatchRecord> record = it->second;
    // 等待期间释放锁（条件变量语义；绝不持锁 waitUntilCompleted，§3.4）。
    const bool done = queueCv_.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                                        [&record] { return record->finished; });
    snapshotLocked(*record, out);
    if (!done) {
        // 超时：Timeout（retryable=true 由 retryable() 推出）+ 当前快照。
        return makeStatus(Status::Code::Timeout, kStageQueue, "", id,
                          "wait timed out before completion");
    }
    switch (record->state) {
        case BatchState::Completed:
            return ok();
        case BatchState::Failed:
            return out.error;  // 分档后的错误，object 已在快照里填本批 id
        case BatchState::Cancelled:
            return makeStatus(Status::Code::Cancelled, kStageQueue, "", id,
                              "batch was cancelled");
        case BatchState::Committed:
        default:
            // finished 为真但状态仍是 Committed：不可能路径（§3.1 不变式）。
            return makeStatus(Status::Code::Internal, kStageQueue, "", id,
                              "finished batch without a terminal state");
    }
}

Status QueueSet::cancel(BatchId id, std::string_view task) {
    // cancel 只短暂持队列锁改批次状态；锁内不碰缓冲池、不碰在途引用、
    // 不写 finished（§3.3）。返回值四分支见 §3.3「cancel 的返回值」。
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        const auto it = batches_.find(id);
        if (it == batches_.end()) {
            return makeStatus(Status::Code::NotFound, kStageQueue, task, id,
                              "no such batch");
        }
        const std::shared_ptr<BatchRecord>& record = it->second;
        switch (record->state) {
            case BatchState::Committed:
                record->state = BatchState::Cancelled;  // 粘住的起点（§3.1）
                return ok();
            case BatchState::Cancelled:
                // 幂等：在途或已 finished-Cancelled 都不变、返 Ok。
                return ok();
            case BatchState::Completed:
            case BatchState::Failed:
                break;  // 已有终态：不改状态，返回 Cancelled 说明没取消成
        }
    }
    return makeStatus(Status::Code::Cancelled, kStageQueue, task, id,
                      "batch already finished; cancel is a no-op");
}

Status QueueSet::batchInfo(BatchId id, BatchInfo& out) const {
    out = BatchInfo{};
    std::lock_guard<std::mutex> lock(queueMutex_);
    const auto it = batches_.find(id);
    if (it == batches_.end()) {
        return makeStatus(Status::Code::NotFound, kStageQueue, "", id, "no such batch");
    }
    snapshotLocked(*it->second, out);
    return ok();
}

bool QueueSet::PreRegistrationGate::waitForCompletionEntered(std::uint64_t timeoutMs) const {
    // 闸门等待：只等「完成回调已进入 finishBatch」这一个事实。等待期间不持
    // 队列锁（条件变量语义）；finishBatch 在队列锁内置 finished/pendingHook
    // 并 notify_all（§3.2 登记前闸门）。
    std::unique_lock<std::mutex> lock(owner_.queueMutex_);
    return owner_.queueCv_.wait_for(lock, std::chrono::milliseconds(timeoutMs), [this] {
        return record_->finished || record_->pendingHook;
    });
}

void QueueSet::setPreRegistrationHookForTest(
    std::function<void(const PreRegistrationGate&)> hook) {
    // 只给测试（§3.2）：持队列锁写副本；调用在锁外（submit 的登记前闸门）。
    std::lock_guard<std::mutex> lock(queueMutex_);
    preRegistrationHook_ = std::move(hook);
}

std::uint64_t QueueSet::deferredHookCountForTest() const {
    std::lock_guard<std::mutex> lock(queueMutex_);
    return deferredHookCount_;
}

std::size_t QueueSet::batchCountForTest() const {
    std::lock_guard<std::mutex> lock(queueMutex_);
    return batches_.size();
}

Status QueueSet::forget(BatchId id, std::string_view task) {
    // forget（§3.2）：只持队列锁、不碰缓冲池。在途记录不能丢（完成事件无处
    // 可落），所以仍在途时返 InvalidArgument 且保留记录。
    std::lock_guard<std::mutex> lock(queueMutex_);
    const auto it = batches_.find(id);
    if (it == batches_.end()) {
        return makeStatus(Status::Code::NotFound, kStageQueue, task, id, "no such batch");
    }
    if (!it->second->finished) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, id,
                          "batch is still in flight; its record cannot be forgotten");
    }
    batches_.erase(it);
    return ok();
}

void QueueSet::setCompletionObserverForTest(
    std::function<void(BatchId, const Completion&)> hook) {
    // 只给测试（§3.5）：持队列锁写副本，防与回调线程的锁内读取竞争。
    // 调用方须保证没有在途批次；钩子不得抛异常、不得回调进本类。
    std::lock_guard<std::mutex> lock(queueMutex_);
    completionObserver_ = std::move(hook);
}

void QueueSet::setCompletionTransformForTest(
    std::function<Completion(const Completion&)> hook) {
    // 只给测试（§3.5）：同观察钩子的锁纪律。设置在队列锁内写副本，
    // 回调入口锁内取副本、锁外调用。
    std::lock_guard<std::mutex> lock(queueMutex_);
    completionTransform_ = std::move(hook);
}

}  // namespace rt
