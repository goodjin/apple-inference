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
#include "pipeline.hpp"
#include "profile.hpp"
#include "qwen4exp_profile.hpp"
#include "force_baseline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <CommonCrypto/CommonDigest.h>

// 页大小查询（设计 §1.0 / §2.2 的唯一注入缝的默认实现）。
long sysconf_page_size() { return ::sysconf(_SC_PAGESIZE); }

namespace rt {
namespace {

constexpr const char* kStageBuffer = "buffer";
constexpr const char* kStageQueue = "queue";
constexpr const char* kStagePipeline = "pipeline";
// Apple GPU 每个 grid 维的线程组上限（H06 找茬 B1 防线前移；H05 rope_batch 与
// H06 gemm_q4_k_offset_commands 各自在构造侧切块，这里在 submitBatchOnce 统一拒收
// 越界命令，避免任何调用方把越界网格下传 Metal）。
constexpr std::uint32_t kMaxThreadgroupsPerGridDim = 65535;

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
// PipelineCache：编译选项校验与缓存键（E03）
// ---------------------------------------------------------------------------

namespace {

// 编译选项预检（不碰设备）：四个 uint32 选项的非 0 值必须落在 SDK 枚举
// 白名单内，且 macOS 15+ 的选项（mathMode / mathFloatingPointFunctions）在
// 低版本系统上直接拒收（InvalidArgument），不静默忽略——静默降级会让同一
// 份选项在不同系统上产生不同的编译产物，破坏缓存键语义。
Status validateCompileOptions(const CompileOptions& options, std::string_view task) {
    // MTLLanguageVersion（SDK MTLCompiler.h）全量枚举；1_0 标
    // API_UNAVAILABLE(macos)，白名单排除。
    static constexpr std::uint32_t kAllowedLanguageVersions[] = {
        65537u,   // 1_1
        65538u,   // 1_2
        131072u,  // 2_0
        131073u,  // 2_1
        131074u,  // 2_2
        131075u,  // 2_3
        131076u,  // 2_4
        196608u,  // 3_0
        196609u,  // 3_1
        196610u,  // 3_2
        262144u,  // 4_0
    };
    if (options.languageVersion != 0) {
        bool known = false;
        for (std::uint32_t v : kAllowedLanguageVersions) {
            if (options.languageVersion == v) {
                known = true;
                break;
            }
        }
        if (!known) {
            return makeStatus(
                Status::Code::InvalidArgument, kStagePipeline, task, 0,
                "compile options: languageVersion " +
                    std::to_string(options.languageVersion) +
                    " is not a valid MTLLanguageVersion");
        }
    }
    // MTLMathMode：Safe=0（与「不设置」同义）、Relaxed=1、Fast=2（macOS 15+）。
    if (options.mathMode != 0) {
        if (options.mathMode != 1u && options.mathMode != 2u) {
            return makeStatus(Status::Code::InvalidArgument, kStagePipeline, task, 0,
                              "compile options: mathMode must be 0, 1 (Relaxed) or 2 (Fast)");
        }
        if (@available(macOS 15.0, *)) {
            // 当前系统满足版本要求。
        } else {
            return makeStatus(Status::Code::InvalidArgument, kStagePipeline, task, 0,
                              "compile options: mathMode requires macOS 15.0 or newer");
        }
    }
    // MTLMathFloatingPointFunctions：Fast=0（默认）、Precise=1（macOS 15+）。
    if (options.mathFloatingPointFunctions != 0) {
        if (options.mathFloatingPointFunctions != 1u) {
            return makeStatus(
                Status::Code::InvalidArgument, kStagePipeline, task, 0,
                "compile options: mathFloatingPointFunctions must be 0 or 1 (Precise)");
        }
        if (@available(macOS 15.0, *)) {
            // 当前系统满足版本要求。
        } else {
            return makeStatus(
                Status::Code::InvalidArgument, kStagePipeline, task, 0,
                "compile options: mathFloatingPointFunctions requires macOS 15.0 or newer");
        }
    }
    // MTLLibraryOptimizationLevel：Default=0（默认）、Size=1（macOS 13+）。
    if (options.optimizationLevel != 0) {
        if (options.optimizationLevel != 1u) {
            return makeStatus(
                Status::Code::InvalidArgument, kStagePipeline, task, 0,
                "compile options: optimizationLevel must be 0 or 1 (Size)");
        }
        if (@available(macOS 13.0, *)) {
            // 当前系统满足版本要求。
        } else {
            return makeStatus(
                Status::Code::InvalidArgument, kStagePipeline, task, 0,
                "compile options: optimizationLevel requires macOS 13.0 or newer");
        }
    }
    return ok();
}

// 重复的预处理宏 key 无法在 MSLCompileOptions 里如实表达（NSDictionary 同
// key 装箱两次只留最后一次，调用方无从得知）。get 层用它拒收并在错误里点
// 名重复的 key；O(n²) 但宏表规模小。
bool findDuplicateMacroKey(const CompileOptions& options, std::string& duplicate) {
    const auto& macros = options.preprocessorMacros;
    for (std::size_t i = 0; i < macros.size(); ++i) {
        for (std::size_t j = i + 1; j < macros.size(); ++j) {
            if (macros[i].first == macros[j].first) {
                duplicate = macros[i].first;
                return true;
            }
        }
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// detail：原生句柄的共享所有权
// ---------------------------------------------------------------------------

namespace detail {

// ---------------------------------------------------------------------------
// detail：缓存键（PipelineCache 用，E03）
// ---------------------------------------------------------------------------

std::string makeKey(const std::string& deviceKey, const std::string& kernelName,
                    const std::string& kernelSource, const CompileOptions& options) {
    // 键成分序列化（设计 §2.6）：deviceKey / kernelName / kernelSource 与宏
    // 的 key、value 各写成 8 字节小端长度 + 内容；四个 uint32 选项各 4 字节
    // 小端；fastMathEnabled 1 字节；宏表按 (key, value) 字典序排序后先写
    // 8 字节小端对数再逐对（同一集合的任意排列顺序得到同一个键）。形状
    // （Dispatch 几何）永不进键。SHA-256（系统 CommonCrypto）摘要渲染成
    // 64 个小写 hex 字符。deviceKey 应来自 Device::deviceKey()（含 registryID /
    // 名称 / OS / SDK 版本串）；直接调用本函数时由调用方保证键里含系统标识。
    std::string buf;
    auto appendLenString = [&buf](const std::string& s) {
        std::uint64_t n = s.size();
        for (int i = 0; i < 8; ++i) {
            buf.push_back(static_cast<char>((n >> (8 * i)) & 0xFFu));
        }
        buf.append(s);
    };
    auto appendU32 = [&buf](std::uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            buf.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
        }
    };
    appendLenString(deviceKey);
    appendLenString(kernelName);
    appendLenString(kernelSource);
    appendU32(options.languageVersion);
    appendU32(options.mathMode);
    appendU32(options.mathFloatingPointFunctions);
    appendU32(options.optimizationLevel);
    buf.push_back(options.fastMathEnabled ? '\x01' : '\x00');

    std::vector<std::pair<std::string, std::string>> macros = options.preprocessorMacros;
    std::sort(macros.begin(), macros.end());
    std::uint64_t macroCount = macros.size();
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<char>((macroCount >> (8 * i)) & 0xFFu));
    }
    for (const auto& macro : macros) {
        appendLenString(macro.first);
        appendLenString(macro.second);
    }

    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(buf.data(), static_cast<CC_LONG>(buf.size()), digest);
    static const char kHexDigits[] = "0123456789abcdef";
    std::string key;
    key.reserve(2 * CC_SHA256_DIGEST_LENGTH);
    for (unsigned char byte : digest) {
        key.push_back(kHexDigits[byte >> 4]);
        key.push_back(kHexDigits[byte & 0x0Fu]);
    }
    return key;
}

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

// ---------------------------------------------------------------------------
// detail：MSL → Kernel 的唯一编译例程（E03 起测试支撑与 PipelineCache 共用）
// ---------------------------------------------------------------------------

Status compileKernel(Device& device, const std::string& kernelSource,
                     const std::string& kernelName, const CompileOptions& options,
                     std::shared_ptr<void>& outHandle, std::string_view task, bool* attempted) {
    // 出参：本例程是否真正发起了 newLibraryWithSource（PipelineCache::get 用它
    // 决定 compileCount 是否 +1）。进函数先写 false，发起编译前写 true。
    if (attempted) *attempted = false;
    outHandle = nullptr;
    if (!device.available()) {
        return makeStatus(Status::Code::DeviceLost, kStagePipeline, task, 0,
                          "device unavailable: cannot compile kernel");
    }
    if (Status st = validateCompileOptions(options, task); st.code != Status::Code::Ok) {
        return st;
    }

    // friend 授权（device.hpp）：取原生 MTLDevice。
    id<MTLDevice> mtl = (__bridge id<MTLDevice>)device.nativeDevice();

    NSString* source = [NSString stringWithUTF8String:kernelSource.c_str()];
    NSString* name = [NSString stringWithUTF8String:kernelName.c_str()];
    if (source == nil || name == nil) {
        return makeStatus(Status::Code::InvalidArgument, kStagePipeline, task, 0,
                          "kernel source or name is not valid UTF-8");
    }

    MTLCompileOptions* opts = [MTLCompileOptions new];
    // fastMathEnabled：deprecated（macOS 10.11–15.0，SDK 默认 YES）；恒显式
    // 设置，false→NO 是真实变化。
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = options.fastMathEnabled ? YES : NO;
#pragma clang diagnostic pop
    if (options.languageVersion != 0) {
        opts.languageVersion = static_cast<MTLLanguageVersion>(options.languageVersion);
    }
    if (options.mathMode != 0) {
        if (@available(macOS 15.0, *)) {
            opts.mathMode = static_cast<MTLMathMode>(options.mathMode);
        } else {
            // 防御路径：validateCompileOptions 已在低版本系统上拒收非 0。
            return makeStatus(Status::Code::InvalidArgument, kStagePipeline, task, 0,
                              "compile options: mathMode requires macOS 15.0 or newer");
        }
    }
    if (options.mathFloatingPointFunctions != 0) {
        if (@available(macOS 15.0, *)) {
            opts.mathFloatingPointFunctions = static_cast<MTLMathFloatingPointFunctions>(
                options.mathFloatingPointFunctions);
        } else {
            return makeStatus(
                Status::Code::InvalidArgument, kStagePipeline, task, 0,
                "compile options: mathFloatingPointFunctions requires macOS 15.0 or newer");
        }
    }
    if (options.optimizationLevel != 0) {
        if (@available(macOS 13.0, *)) {
            opts.optimizationLevel =
                static_cast<MTLLibraryOptimizationLevel>(options.optimizationLevel);
        } else {
            return makeStatus(
                Status::Code::InvalidArgument, kStagePipeline, task, 0,
                "compile options: optimizationLevel requires macOS 13.0 or newer");
        }
    }
    // 空宏表也显式传（字典而非 nil），语义与 CompileOptions 字段注释一致；
    // 值装箱 NSString（SDK :300：NSDictionary<NSString*, NSObject*>）。
    NSMutableDictionary<NSString*, NSObject*>* macros =
        [NSMutableDictionary<NSString*, NSObject*> dictionary];
    for (const auto& macro : options.preprocessorMacros) {
        NSString* key = [NSString stringWithUTF8String:macro.first.c_str()];
        NSString* value = [NSString stringWithUTF8String:macro.second.c_str()];
        if (key == nil || value == nil) {
            return makeStatus(Status::Code::InvalidArgument, kStagePipeline, task, 0,
                              "compile options: preprocessor macro is not valid UTF-8");
        }
        macros[key] = value;
    }
    opts.preprocessorMacros = macros;

    if (attempted) *attempted = true;
    NSError* err = nil;
    id<MTLLibrary> lib = [mtl newLibraryWithSource:source options:opts error:&err];
    if (lib == nil) {
        // message 固定文案：NSError description 可能内嵌用户源码（contracts.md
        // 不记录原始私有文本）。
        return makeStatus(Status::Code::InvalidArgument, kStagePipeline, task, 0,
                          "MSL compilation failed: source or options rejected");
    }
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        return makeStatus(Status::Code::InvalidArgument, kStagePipeline, task, 0,
                          "MSL compilation failed: kernel function not found");
    }
    id<MTLComputePipelineState> ps = [mtl newComputePipelineStateWithFunction:fn error:&err];
    if (ps == nil) {
        return makeStatus(Status::Code::Internal, kStagePipeline, task, 0,
                          "compute pipeline state creation failed");
    }
    // 三个原生对象按「new… 返回 +1」约定用 __bridge_retained 一次性移交共享
    // 句柄（ARC：局部强引用出作用域释放的那一次留给 ARC，deleter 里
    // __bridge_transfer 释放移交这一次）。
    outHandle = makeKernelHandle((__bridge_retained void*)ps, (__bridge_retained void*)lib,
                                 (__bridge_retained void*)fn);
    if (!outHandle) {
        return makeStatus(Status::Code::Internal, kStagePipeline, task, 0,
                          "compute pipeline handle assembly failed");
    }
    return ok();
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

Bytes BufferPool::bufferBytes(BufferId id) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->blocks.find(id);
    return it == impl_->blocks.end() ? 0 : it->second.bytes;
}

void* BufferPool::bufferCpuPtr(BufferId id) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->blocks.find(id);
    return it == impl_->blocks.end() ? nullptr : it->second.cpu;
}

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

// H05 submit（纯追加；既有 submitOnce 一行不动）：整批命令编进同一个命令缓冲
// （一个 compute encoder、按 commands 顺序编码、相邻命令间插 buffer 屏障），
// 一次 commit、一个完成回调。资源绑定按缓冲 id 去重后只绑一次（Access 取并）。
// 契约见 submitter.hpp。
Status Submitter::submitBatchOnce(const std::vector<BatchCommand>& commands,
                                  std::function<void(const Completion&)> onDone,
                                  SubmissionId& out, std::string_view task) {
    out = 0;

    if (!device_.available()) {
        return makeStatus(Status::Code::DeviceLost, kStageQueue, task, 0,
                          "device unavailable: " + device_.reason());
    }
    if (commands.empty()) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                          "empty command batch");
    }

    // ① 整批提交前校验：全部在分配提交号、碰缓冲池之前拒绝。
    std::vector<const detail::KernelNative*> natives;
    natives.reserve(commands.size());
    for (std::size_t ci = 0; ci < commands.size(); ++ci) {
        const BatchCommand& cmd = commands[ci];
        const std::string where = "command[" + std::to_string(ci) + "]: ";
        if (!cmd.kernel) {
            return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                              where + "empty kernel handle");
        }
        const detail::KernelNative* native =
            static_cast<const detail::KernelNative*>(cmd.kernel.nativeHandle());
        if (native == nullptr || native->pipelineState == nullptr) {
            return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                              where + "kernel handle has no pipeline state");
        }
        for (int i = 0; i < 3; ++i) {
            if (cmd.dispatch.groupsPerGrid[i] == 0 || cmd.dispatch.threadsPerGroup[i] == 0) {
                return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                                  where + "dispatch geometry has a zero dimension");
            }
        }
        // H06 找茬 B1：grid 各维 ≤ 65535（Apple GPU 上限）；越界命令整批拒收，
        // 不分配提交号、不绑任何块、不留批次记录（与其它校验失败同形）。
        for (int i = 0; i < 3; ++i) {
            if (cmd.dispatch.groupsPerGrid[i] > kMaxThreadgroupsPerGridDim) {
                return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                                  where + "dispatch grid dimension exceeds 65535");
            }
        }
        const std::uint64_t threadsPerGroup =
            static_cast<std::uint64_t>(cmd.dispatch.threadsPerGroup[0]) *
            static_cast<std::uint64_t>(cmd.dispatch.threadsPerGroup[1]) *
            static_cast<std::uint64_t>(cmd.dispatch.threadsPerGroup[2]);
        if (threadsPerGroup > static_cast<std::uint64_t>(native->maxTotalThreadsPerThreadgroup)) {
            return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                              where + "threadsPerGroup exceeds the pipeline limit");
        }
        std::uint64_t constLen = 0;
        for (const KernelArgDesc& arg : cmd.args) {
            if (arg.kind != KernelArgDesc::Kind::ConstBytes) continue;
            if (arg.byteLen > 4096) {
                return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                                  where + "constant argument larger than 4 KiB");
            }
            constLen += arg.byteLen;
        }
        if (constLen != cmd.constBytes.size()) {
            return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                              where + "constant argument bytes length mismatch");
        }
        natives.push_back(native);
    }

    // ② 分配提交号（与 submitOnce 共用同一计数器，全局单调不重复）。
    const SubmissionId submit = nextSubmit_.fetch_add(1);

    // ③ 资源绑定复用：整批按缓冲 id 去重（首次出现顺序），每块只绑一次；
    //    同一块被多条命令以不同访问模式引用时取并（Read + 写 → ReadWrite）。
    struct UniqueBind {
        BufferId id = 0;
        Access access = Access::Read;
    };
    std::vector<UniqueBind> uniques;
    std::unordered_map<BufferId, std::size_t> uniqueIndex;
    for (const BatchCommand& cmd : commands) {
        for (const KernelArgDesc& arg : cmd.args) {
            if (arg.kind != KernelArgDesc::Kind::BufferRef) continue;
            auto it = uniqueIndex.find(arg.buffer);
            if (it == uniqueIndex.end()) {
                uniqueIndex.emplace(arg.buffer, uniques.size());
                UniqueBind u;
                u.id = arg.buffer;
                u.access = arg.access;
                uniques.push_back(u);
            } else {
                Access& a = uniques[it->second].access;
                if (a != arg.access) a = Access::ReadWrite;
            }
        }
    }
    std::vector<BufferPool::BindRequest> requests;
    requests.reserve(uniques.size());
    for (const UniqueBind& u : uniques) {
        BufferPool::BindRequest req;
        req.buffer = u.id;
        req.access = u.access;
        requests.push_back(req);
    }
    std::vector<const void*> boundNative;
    Status bindStatus = pool_.bindAllForSubmit(requests, submit, task, boundNative);
    if (bindStatus.code != Status::Code::Ok) return bindStatus;

    std::unordered_map<BufferId, const void*> nativeByBuffer;
    nativeByBuffer.reserve(uniques.size());
    for (std::size_t i = 0; i < uniques.size(); ++i) {
        nativeByBuffer.emplace(uniques[i].id, boundNative[i]);
    }

    // ④ 提交器锁：一个命令缓冲、一个 compute encoder、按顺序编码 + 缓冲屏障、
    //    注册回调、commit。失败先放锁再回滚池绑定（与 submitOnce 同序）。
    auto state = std::make_shared<CompletionState>();
    state->pool = &pool_;
    state->submit = submit;
    state->task = std::string(task);
    state->onDone = std::move(onDone);
    state->bound.reserve(uniques.size());
    for (const UniqueBind& u : uniques) state->bound.push_back(u.id);

    bool encoded = false;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_.get();
        id<MTLCommandBuffer> cmdBuf = queue != nil ? [queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> encoder =
            cmdBuf != nil ? [cmdBuf computeCommandEncoder] : nil;
        if (encoder == nil) {
            encoded = false;
        } else {
            for (std::size_t ci = 0; ci < commands.size(); ++ci) {
                const BatchCommand& cmd = commands[ci];
                // 批内依赖：相邻命令之间加缓冲内存屏障（同一 encoder 内 dispatch
                // 按编码顺序串行；屏障显式保证写后读/读后写对后续 kernel 可见）。
                if (ci > 0) {
                    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                id<MTLComputePipelineState> pipeline =
                    (__bridge id<MTLComputePipelineState>)natives[ci]->pipelineState;
                [encoder setComputePipelineState:pipeline];
                std::size_t constOff = 0;
                for (std::size_t i = 0; i < cmd.args.size(); ++i) {
                    const KernelArgDesc& arg = cmd.args[i];
                    if (arg.kind == KernelArgDesc::Kind::BufferRef) {
                        auto it = nativeByBuffer.find(arg.buffer);
                        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)it->second;
                        [encoder setBuffer:buffer offset:0 atIndex:i];
                    } else {
                        const unsigned char* ptr =
                            cmd.constBytes.empty() ? nullptr : cmd.constBytes.data() + constOff;
                        [encoder setBytes:ptr length:static_cast<NSUInteger>(arg.byteLen) atIndex:i];
                        constOff += static_cast<std::size_t>(arg.byteLen);
                    }
                }
                const MTLSize grid = MTLSizeMake(cmd.dispatch.groupsPerGrid[0],
                                                 cmd.dispatch.groupsPerGrid[1],
                                                 cmd.dispatch.groupsPerGrid[2]);
                const MTLSize group = MTLSizeMake(cmd.dispatch.threadsPerGroup[0],
                                                  cmd.dispatch.threadsPerGroup[1],
                                                  cmd.dispatch.threadsPerGroup[2]);
                [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
            }
            [encoder endEncoding];

            // 回调先注册，再 commit（与 submitOnce 同形）。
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

                // 回调顺序：池锁减在途（去重后的绑定表，每块一次）→ 释放 → onDone。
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
        for (const UniqueBind& u : uniques) {
            pool_.unbindForSubmit(u.id, submit, task);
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
    // H01 插桩（默认关）：本次 submit 的墙钟；只记成功提交（返回 Ok 的路径）。
    const bool profOn = profile::enabled();
    const std::int64_t profT0 = profOn ? profile::now_ns() : 0;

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
    if (profOn) profile::note_submit(profile::now_ns() - profT0);
    qprof::noteSubmit(profile::now_ns() - profT0);
    return ok();
}

// H05 submit（纯追加；既有 submit 一行不动）：批量提交入口。与 submit 同形：
// 设备检查 → 队列层校验 → submitBatchOnce → 登记批次记录；一个 BatchId、一个
// 批次记录、一次完成回调（观察/变换钩子同 submit；preRegistrationHook 不调用）。
Status QueueSet::submitBatch(QueueId queue, const std::vector<BatchCommand>& commands,
                             BatchId& out, std::string_view task) {
    out = 0;
    // H01 插桩（默认关）：整批编码 + commit 的墙钟；只记成功提交。
    const bool profOn = profile::enabled();
    const std::int64_t profT0 = profOn ? profile::now_ns() : 0;

    if (!device_.available()) {
        return makeStatus(Status::Code::DeviceLost, kStageQueue, task, 0,
                          "device unavailable: " + device_.reason());
    }
    if (queue != 1) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, queue,
                          "queue set holds a single queue (id 1)");
    }
    if (commands.empty()) {
        return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                          "empty command batch");
    }
    // 队列层校验与 submit 同款：任一命令空 kernel / 几何含 0 → 在碰缓冲池之前拒绝。
    for (const BatchCommand& cmd : commands) {
        if (!cmd.kernel) {
            return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                              "empty kernel handle");
        }
        for (int i = 0; i < 3; ++i) {
            if (cmd.dispatch.groupsPerGrid[i] == 0 || cmd.dispatch.threadsPerGroup[i] == 0) {
                return makeStatus(Status::Code::InvalidArgument, kStageQueue, task, 0,
                                  "dispatch geometry has a zero dimension");
            }
        }
    }

    // 批次槽：先建记录，回调闭包只捕获槽；submitBatchOnce 成功后在队列锁内填
    // 批次号并登记；失败则丢弃（不留 finished=false 的孤儿记录）。
    auto record = std::make_shared<BatchRecord>();
    Status s = submitter_.submitBatchOnce(
        commands,
        [this, record](const Completion& c) {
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

    // 登记批次（与 submit 同形：registered 与 pendingHook 在同一把锁下串行，
    // 回调早于登记时把观察钩子推迟到这里调，恰一次、批次号正确）。
    bool deferredHook = false;
    Completion deferredCompletion;
    std::function<void(BatchId, const Completion&)> deferredObserver;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        record->id = out;
        batches_[out] = record;
        record->registered = true;
        deferredHook = record->pendingHook;
        if (deferredHook) ++deferredHookCount_;
        record->pendingHook = false;
        deferredCompletion = record->pendingCompletion;
        deferredObserver = completionObserver_;
    }
    if (deferredHook && deferredObserver) {
        deferredObserver(out, deferredCompletion);
    }
    if (profOn) profile::note_submit(profile::now_ns() - profT0);
    qprof::noteSubmit(profile::now_ns() - profT0);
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
    // VF02 生产接线：批次完成时的最小构造+驱动（默认关，逐位不变）。
    vf02WireOnBatchComplete(record->id, record->state);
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
    // H01 插桩（默认关）：wait 墙钟 + 完成回调里的 GPU 时间戳。
    const bool profOn = profile::enabled();
    const std::int64_t profT0 = profOn ? profile::now_ns() : 0;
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
    if (profOn) profile::note_wait(profile::now_ns() - profT0, out.gpuStart, out.gpuEnd);
    {
        const std::int64_t wns = profile::now_ns() - profT0;
        double gns = 0.0;
        if (out.gpuEnd > out.gpuStart && out.gpuStart > 0.0) gns = (out.gpuEnd - out.gpuStart) * 1e9;
        qprof::noteWait(wns, gns);
    }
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

// ---------------------------------------------------------------------------
// VD03 取消隔离与完成收尾（B2e）：会话级隔离记账层。
//
// 本层只消费并如实记录 BatchRecord 既有事实（state/finished 由 cancel/finishBatch
// 置位），不改 submit/wait/cancel/forget/finishBatch 任一行为。默认关
// （QWEN4EXP_VD03_ISOLATE 未设 = 0）：既有路径一行不碰，逐位不变。权威是
// 已 ACCEPTED 的 Python 候选 vd03（随本卡参考置于 vd03_reference/）。
// ---------------------------------------------------------------------------

namespace {

// 隔离层总开关（与 force_baseline / profile 同形：只认 "1"）。默认关 → 本层
// 方法与字段不被既有路径触碰，默认路径逐位不变。
inline bool vd03IsolateEnabled() {
    const char* v = std::getenv("QWEN4EXP_VD03_ISOLATE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// 派生终态标签（与 Python drain_and_cleanup 的 terminal 分支一致）：cleanup==1
// 且非隔离 → 按 state 取 FAILED/CANCELLED/COMPLETED；否则 ISOLATED。
const char* deriveTerminal(BatchState state, unsigned cleanupCount, bool isolated) {
    if (cleanupCount == 1 && !isolated) {
        switch (state) {
            case BatchState::Failed: return kTermFailed;
            case BatchState::Cancelled: return kTermCancelled;
            case BatchState::Completed: return kTermCompleted;
            case BatchState::Committed:
            default: return kTermCompleted;
        }
    }
    return kTermIsolated;  // 隔离或未清理：隔离口径（architecture.md §7.6.3）
}

// 组 IsolationRecord（未排空 → 全额保留预留、保持计费、地址不可复用）。
IsolationRecord makeIsolationRecord(bool isolated, Bytes reservedBytes, bool drained) {
    IsolationRecord r;
    r.isolated = isolated;
    r.isolatedBytes = isolated ? reservedBytes : 0;  // 全额保留原预留
    r.billingHeld = isolated;                        // 未排空保持计费
    r.addressReusable = !isolated || drained;        // 未排空不可复用
    return r;
}

// 默认关（QWEN4EXP_VD03_ISOLATE 未设）时，状态ful 编排方法一律早退成这个「禁用」
// 裁决：不改任何批次字段（inert），code=Internal / stage=vd03、terminal 空。
// 这样既有默认路径即便误调本层也零副作用；纯决策函数不受此门限。
inline CancelDecision vd03DisabledDecision() {
    CancelDecision d;
    d.code = makeStatus(Status::Code::Internal, "vd03", "", 0, "vd03 isolate disabled");
    d.terminal = "";
    d.detail = "vd03 isolation layer disabled (QWEN4EXP_VD03_ISOLATE unset); no-op";
    return d;
}

}  // namespace

// 纯函数错误分档（§3.5 表）已在上方 classify(...) 定义；本层直接复用，不另造。

// VD03 隔离层纯函数（architecture.md §7.6 / §11）：只决策、不触设备/锁/批次。

ReuploadVerdict assessReupload(const ReuploadContext& ctx) {
    // 优先级（硬边界优先于可重试性）：GPU 超时 > 请求失效 > 契约不允许 > 有副作用
    // 未回滚 > 重试耗尽 > 不可重试 > 输入未保护 > ALLOW。
    if (ctx.isGpuWaitTimeout) return ReuploadVerdict::DenyGpuTimeout;
    if (!ctx.requestValid) return ReuploadVerdict::DenyRequestInvalid;
    if (!ctx.contractAllowsRetry) return ReuploadVerdict::DenyContractDenied;
    if (!ctx.sideEffectFreeOrRolledBack) return ReuploadVerdict::DenySideEffect;
    if (ctx.retriesUsed >= ctx.maxRetries) return ReuploadVerdict::DenyRetryExhausted;
    if (!ctx.retryable) return ReuploadVerdict::DenyNoRetryable;
    if (!ctx.inputStillProtected) return ReuploadVerdict::DenyRequestInvalid;
    return ReuploadVerdict::Allow;
}

ReentryDecision assessIsolationReentry(bool explicitTerminated, bool drained) {
    // 旧会话必须先显式终止、且已排空，才允许另开会话重新准入回全内存（§11 末）。
    if (!explicitTerminated) {
        return ReentryDecision{ReentryKind::DenyOldSessionAlive, false,
                                "old isolated session not explicitly terminated"};
    }
    if (!drained) {
        return ReentryDecision{ReentryKind::DenyNotDrained, false,
                                "undrained: address not reusable, isolation billing held"};
    }
    return ReentryDecision{ReentryKind::Allow, true,
                            "old session terminated and drained; new session may re-admit"};
}

std::vector<TeardownStep> buildTeardownSteps(bool undrained, bool explicitTerminate,
                                             bool reentryNewSession) {
    // §7.6 固定顺序：关入口 → 撤销未开始 → 等真实完成 → 排空后清理。之后按状态分支。
    std::vector<TeardownStep> steps;
    unsigned seq = 0;
    steps.push_back({TeardownKind::CloseEntries, ++seq});
    steps.push_back({TeardownKind::RevokeUnstarted, ++seq});
    steps.push_back({TeardownKind::AwaitRealCompletion, ++seq});
    steps.push_back({TeardownKind::CleanupOnDrain, ++seq});
    if (undrained) {
        steps.push_back({TeardownKind::IsolateIfUndrained, ++seq});
        if (explicitTerminate) {
            steps.push_back({TeardownKind::ExplicitTerminate, ++seq});
        }
    } else if (reentryNewSession) {
        steps.push_back({TeardownKind::ReentryNewSession, ++seq});
    }
    return steps;
}

bool teardownIsOrdered(const std::vector<TeardownStep>& steps) {
    if (steps.empty()) return false;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (steps[i].seq != static_cast<unsigned>(i) + 1) return false;  // seq 从 1 起
    }
    // kind 序列必须是固定四步前缀 + 可选分支。
    const TeardownKind prefix[] = {TeardownKind::CloseEntries, TeardownKind::RevokeUnstarted,
                                   TeardownKind::AwaitRealCompletion, TeardownKind::CleanupOnDrain};
    for (std::size_t i = 0; i < 4 && i < steps.size(); ++i) {
        if (steps[i].kind != prefix[i]) return false;
    }
    if (steps.size() > 4) {
        const TeardownKind k = steps[4].kind;
        if (k != TeardownKind::IsolateIfUndrained && k != TeardownKind::ReentryNewSession) {
            return false;
        }
        // IsolateIfUndrained 后可接 ExplicitTerminate（第 6 步）。
        if (steps.size() > 5 && !(steps[4].kind == TeardownKind::IsolateIfUndrained &&
                                  steps[5].kind == TeardownKind::ExplicitTerminate)) {
            return false;
        }
    }
    return true;
}

// ---- VD03 隔离收尾编排（QueueSet 方法实现）。----
// 统一约定：方法先取队列锁读一份 BatchRecord 快照（含 shared_ptr 保活），锁外组裁决
// 返回。凡需改状态的（cancel/isolate/terminate/cleanup）在锁内改记录字段，锁外
// 触发既有的 wait 语义所需的 notify（cancel/finishBatch 自己会 notify；本层改完
// 状态后也 notify_all 以唤醒可能在 wait 的调用方）。

CancelDecision QueueSet::vd03Cancel(BatchId id, IsolationTrigger trigger) {
    if (!vd03IsolateEnabled()) return vd03DisabledDecision();
    CancelDecision d;
    d.stage = "cancel";
    std::shared_ptr<BatchRecord> record;
    BatchState seenState = BatchState::Committed;
    bool seenFinished = false;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        const auto it = batches_.find(id);
        if (it == batches_.end()) {
            d.code = makeStatus(Status::Code::NotFound, kStageQueue, "", id, "no such batch");
            d.terminal = kTermCancelled;
            d.detail = "unknown batch";
            return d;
        }
        record = it->second;
        seenState = record->state;
        seenFinished = record->finished;
        // 取消先停提交（复用 cancel 语义，不写 finished、Cancelled 粘住）。
        switch (record->state) {
            case BatchState::Committed:
                record->state = BatchState::Cancelled;  // 粘住起点（§3.1）
                d.cancelApplied = true;
                break;
            case BatchState::Cancelled:
                // 幂等：再取消不变。
                d.cancelApplied = false;
                break;
            case BatchState::Completed:
            case BatchState::Failed:
            default:
                // 已终态：取消 no-op，不改状态。
                d.cancelApplied = false;
                break;
        }
        // 记账：本批进入取消收尾口径；代次不因取消自增（取消不是新会话）。
        record->isolated = true;               // 取消后未排空 → 隔离口径
        record->isolatedBytes = record->reservedBytes;
        d.cleanupCount = record->cleanupCount;
        queueCv_.notify_all();
    }
    // 裁决字段（锁外，读快照值）。
    d.isolation = IsolationRecord{true, record->reservedBytes, true, false, trigger};
    if (d.cancelApplied) {
        d.code = ok();
        d.terminal = kTermCancelled;
        d.detail = "cancel applied; submission stopped; not finished";
    } else if (seenState == BatchState::Cancelled) {
        d.code = ok();
        d.terminal = kTermCancelled;
        d.detail = "already cancelled (idempotent)";
    } else {
        // 已终态：Status{Cancelled, object=id}（与既有 cancel 一致）。
        d.code = makeStatus(Status::Code::Cancelled, kStageQueue, "", id,
                            "batch already finished; cancel is a no-op");
        d.terminal = seenState == BatchState::Failed ? kTermFailed : kTermCompleted;
        d.detail = "terminal batch; cancel no-op";
    }
    (void)seenFinished;
    d.teardownSteps = buildTeardownSteps(/*undrained=*/true, /*explicitTerminate=*/false,
                                         /*reentryNewSession=*/false);
    return d;
}

CancelDecision QueueSet::vd03CleanupOnRealCompletion(BatchId id) {
    if (!vd03IsolateEnabled()) return vd03DisabledDecision();
    CancelDecision d;
    d.stage = "complete";
    std::shared_ptr<BatchRecord> record;
    bool didCleanup = false;
    BatchState seenState = BatchState::Committed;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        const auto it = batches_.find(id);
        if (it == batches_.end()) {
            d.code = makeStatus(Status::Code::NotFound, kStageQueue, "", id, "no such batch");
            d.terminal = kTermCancelled;
            d.detail = "unknown batch";
            return d;
        }
        record = it->second;
        seenState = record->state;
        // 核 finished 后再清理：只有真实完成回调把 finished 置位才可清理（取消/
        // 超时不是完成证明）。未 finished → InvalidArgument 不清理。
        if (!record->finished) {
            d.code = makeStatus(Status::Code::InvalidArgument, kStageQueue, "", id,
                                "batch not finished; cannot clean up on non-completion");
            d.terminal = record->isolated ? kTermIsolated : kTermCancelled;
            d.isolation = makeIsolationRecord(record->isolated, record->reservedBytes, record->drained);
            d.cleanupCount = record->cleanupCount;
            d.detail = "not a real completion; no cleanup";
            return d;
        }
        // 真实完成才清理，且只清一次（幂等）。
        if (record->cleanupCount < 1) {
            record->cleanupCount = 1;
            didCleanup = true;
        }
        // 排空口径：真实完成 → 视为已排空，解除隔离、允许复用地址。
        record->drained = true;
        record->isolated = false;
        record->isolatedBytes = 0;
        d.cleanupCount = record->cleanupCount;
        queueCv_.notify_all();
    }
    d.code = ok();
    d.terminal = deriveTerminal(record->state, record->cleanupCount, record->isolated);
    d.isolation = makeIsolationRecord(record->isolated, record->reservedBytes, record->drained);
    d.detail = didCleanup ? "real completion cleaned once on drain"
                          : "real completion already cleaned once (idempotent)";
    d.teardownSteps = buildTeardownSteps(/*undrained=*/false, /*explicitTerminate=*/false,
                                         /*reentryNewSession=*/false);
    (void)seenState;
    return d;
}

CancelDecision QueueSet::vd03IsolateOnTimeout(BatchId id, IsolationTrigger trigger,
                                              Bytes reservedBytes) {
    if (!vd03IsolateEnabled()) return vd03DisabledDecision();
    CancelDecision d;
    d.stage = "isolate";
    std::shared_ptr<BatchRecord> record;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        const auto it = batches_.find(id);
        if (it == batches_.end()) {
            d.code = makeStatus(Status::Code::NotFound, kStageQueue, "", id, "no such batch");
            d.terminal = kTermIsolated;
            d.detail = "unknown batch";
            return d;
        }
        record = it->second;
        // 超时隔离：不改 finished（等待超时不是完成）；即使 retryable 也不重提。
        if (reservedBytes != 0) record->reservedBytes = reservedBytes;
        record->isolated = true;
        record->isolatedBytes = record->reservedBytes;  // 全额保留原预留
        d.cleanupCount = record->cleanupCount;
        d.isolation = makeIsolationRecord(record->isolated, record->reservedBytes, record->drained);
        queueCv_.notify_all();
    }
    // 超时是 retryable 的等待超时，但 GPU 等待超时即使 retryable 也不重提：返 Timeout
    // （retryable=true，object=id）+ 隔离口径，调用方据此不再重提。
    d.code = makeStatus(Status::Code::Timeout, kStageQueue, "", id,
                        "wait timed out; isolated (no re-submit even if retryable)");
    d.terminal = kTermIsolated;
    d.detail = std::string("isolated on ") + isolationTriggerName(trigger) +
               ": billing held, address not reusable, no re-submit";
    d.teardownSteps = buildTeardownSteps(/*undrained=*/true, /*explicitTerminate=*/false,
                                         /*reentryNewSession=*/false);
    return d;
}

CancelDecision QueueSet::vd03ExplicitTerminate(BatchId id) {
    if (!vd03IsolateEnabled()) return vd03DisabledDecision();
    CancelDecision d;
    d.stage = "teardown";
    std::shared_ptr<BatchRecord> record;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        const auto it = batches_.find(id);
        if (it == batches_.end()) {
            d.code = makeStatus(Status::Code::NotFound, kStageQueue, "", id, "no such batch");
            d.terminal = kTermTerminated;
            d.detail = "unknown batch";
            return d;
        }
        record = it->second;
        // 显式终止：不清理、不复用地址（须先排空）；代次自增（核对用）。
        record->explicitTerminated = true;
        record->generation += 1;
        d.cleanupCount = record->cleanupCount;
        d.isolation = makeIsolationRecord(record->isolated, record->reservedBytes, record->drained);
        queueCv_.notify_all();
    }
    d.code = ok();
    d.terminal = kTermTerminated;
    d.detail = "explicitly terminated isolated session (no destructor force-reap)";
    d.teardownSteps = buildTeardownSteps(/*undrained=*/record->isolated,
                                         /*explicitTerminate=*/true,
                                         /*reentryNewSession=*/false);
    return d;
}

CancelDecision QueueSet::vd03ReentryNewSession(BatchId id) {
    if (!vd03IsolateEnabled()) return vd03DisabledDecision();
    CancelDecision d;
    d.stage = "reentry";
    std::shared_ptr<BatchRecord> record;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        const auto it = batches_.find(id);
        if (it == batches_.end()) {
            d.code = makeStatus(Status::Code::NotFound, kStageQueue, "", id, "no such batch");
            d.terminal = kTermIsolated;
            d.detail = "unknown batch";
            return d;
        }
        record = it->second;
    }
    // 锁外做纯函数判据（不触锁/设备）。
    ReentryDecision rd = assessIsolationReentry(record->explicitTerminated, record->drained);
    // 回全内存属新会话：重新准入则代次自增、解除隔离。
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        if (rd.allowed) {
            record->generation += 1;
            record->isolated = false;
            record->isolatedBytes = 0;
            record->drained = true;
        }
        d.isolation = makeIsolationRecord(record->isolated, record->reservedBytes, record->drained);
        queueCv_.notify_all();
    }
    d.code = rd.allowed ? ok()
                        : makeStatus(Status::Code::Cancelled, kStageQueue, "", id,
                                     "reentry not allowed; old session must be terminated and drained");
    d.terminal = kTermIsolated;
    d.hasReentry = true;
    d.reentry = rd;
    d.cleanupCount = record->cleanupCount;
    d.detail = rd.detail;
    d.teardownSteps = buildTeardownSteps(/*undrained=*/!rd.allowed,
                                         /*explicitTerminate=*/record->explicitTerminated,
                                         /*reentryNewSession=*/rd.allowed);
    return d;
}

ReuploadVerdict QueueSet::vd03AssessFailedBatchReupload(BatchId id, const ReuploadContext& ctx) {
    // 已真实完成的失败批次重提准入（卡面 VD03「已真实完成的失败批次」）。先核该批
    // 确为 **Failed 终态**（已真实完成：finished 且 state==Failed），只有真失败批才
    // 走纯函数准入判据；未知 id / 未完成（!finished）/ 非 Failed（Committed /
    // Cancelled / Completed）一律拒（DenyRequestInvalid）。GPU 等待超时即使 retryable
    // 也由纯函数硬拒（DENY_GPU_TIMEOUT 优先于可重试性）。
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        const auto it = batches_.find(id);
        if (it == batches_.end()) return ReuploadVerdict::DenyRequestInvalid;
        const BatchRecord& rec = *it->second;
        if (!rec.finished || rec.state != BatchState::Failed) {
            return ReuploadVerdict::DenyRequestInvalid;  // 非「已真实完成失败」→ 不重提
        }
    }
    return assessReupload(ctx);
}

IsolationRecord QueueSet::vd03IsolationRecord(BatchId id) const {
    std::lock_guard<std::mutex> lock(queueMutex_);
    const auto it = batches_.find(id);
    if (it == batches_.end()) return IsolationRecord{};
    return makeIsolationRecord(it->second->isolated, it->second->reservedBytes, it->second->drained);
}

// ---- VD03 测试钩子实现。----
BatchId QueueSet::registerSyntheticBatchForTest(BatchState state, bool finished) {
    std::lock_guard<std::mutex> lock(queueMutex_);
    // 取下一个批次号（与 submitOnce 的单调号不同源：合成批次从独立序列，仅供测试
    // 隔离记账；不影响真实提交号——真实提交号由 submitter_ 分配）。
    static std::atomic<BatchId> syntheticSeq{1000000};
    BatchId id = syntheticSeq.fetch_add(1);
    auto record = std::make_shared<BatchRecord>();
    record->id = id;
    record->state = state;
    record->finished = finished;
    record->registered = true;
    batches_[id] = record;
    return id;
}

bool QueueSet::driveCompletionForTest(BatchId id, const Completion& c) {
    std::shared_ptr<BatchRecord> record;
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        const auto it = batches_.find(id);
        if (it == batches_.end()) return false;
        record = it->second;
    }
    finishBatch(record, c);  // 等价真实完成回调进入（置态/置 finished/notify）
    return true;
}

IsolationSnapshotForTest QueueSet::isolationSnapshotForTest(BatchId id) const {
    std::lock_guard<std::mutex> lock(queueMutex_);
    IsolationSnapshotForTest s;
    const auto it = batches_.find(id);
    if (it == batches_.end()) return s;
    const BatchRecord& r = *it->second;
    s.isolated = r.isolated;
    s.isolatedBytes = r.isolatedBytes;
    s.billingHeld = r.isolated;
    s.addressReusable = !r.isolated || r.drained;
    s.cleanupCount = r.cleanupCount;
    s.drained = r.drained;
    s.explicitTerminated = r.explicitTerminated;
    s.generation = r.generation;
    return s;
}

// ---------------------------------------------------------------------------
// PipelineCache：MSL 编译缓存（E03）
// ---------------------------------------------------------------------------

PipelineCache::PipelineCache(Device& device) : device_(device) {}

PipelineCache::~PipelineCache() = default;

Status PipelineCache::get(const std::string& kernelSource, const std::string& kernelName,
                          const CompileOptions& options, Kernel& out) {
    // 一把 mutex_ 保护全程（查找 → 未命中时编译 → 入表）：编译不碰缓冲池 /
    // 提交器 / 队列（§1.3 锁纪律），锁内编译不引入嵌套锁。get 无 task 形参
    // （设计 §1.2），错误与 compileKernel 都传空 task。
    out = Kernel{};
    std::lock_guard<std::mutex> lock(mutex_);

    // 设备优先于输入校验：设备不可用属「Device 创建失败」一类，早退且不动
    // 计数器（§2.6：DeviceLost 不计编译、不计命中）。
    if (!device_.available()) {
        return makeStatus(Status::Code::DeviceLost, kStagePipeline, "", 0,
                          "device unavailable: cannot compile kernel");
    }

    const std::string key =
        detail::makeKey(device_.deviceKey(), kernelName, kernelSource, options);
    const auto it = entries_.find(key);
    if (it != entries_.end()) {
        ++hitCount_;
        out = it->second.kernel;
        return ok();
    }

    // 未命中：先做不发起编译就能判定的拒收（重复宏 key / 选项越界）。这类
    // 失败不算「真正发起编译」，compileCount 不 +1（§2.6 计数口径）。
    std::string duplicate;
    if (findDuplicateMacroKey(options, duplicate)) {
        return makeStatus(
            Status::Code::InvalidArgument, kStagePipeline, "", 0,
            "compile options: duplicate preprocessor macro key '" + duplicate + "'");
    }
    if (Status st = validateCompileOptions(options, ""); st.code != Status::Code::Ok) {
        return st;
    }

    // 进入编译例程后，只有真正发起 newLibraryWithSource 才算「真正发起编译」
    // （compileCount +1）；例程内因输入不是合法 UTF-8 而在发起编译前早退的不算。
    // DeviceLost 仍直接透传（计数器不动）；失败不入缓存、out 保持空（开头已置）。
    std::shared_ptr<void> handle;
    bool attempted = false;
    Status st = detail::compileKernel(device_, kernelSource, kernelName, options, handle, "",
                                      &attempted);
    if (st.code == Status::Code::DeviceLost) {
        return st;
    }
    if (attempted) ++compileCount_;
    if (st.code != Status::Code::Ok) {
        return st;
    }
    Kernel kernel{std::move(handle)};
    out = kernel;
    entries_[key] = CacheEntry{std::move(kernel), kernelName};
    return ok();
}

Status PipelineCache::invalidate(const std::string& kernelName) {
    // 删除该内核名下所有键的缓存项（键是纯哈希、不含明文名，靠表项存的
    // kernelName 比对）；名字不存在也返 Ok（幂等，§2.6）。
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->second.kernelName == kernelName) {
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
    return ok();
}

std::uint64_t PipelineCache::compileCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return compileCount_;
}

std::uint64_t PipelineCache::hitCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return hitCount_;
}

}  // namespace rt
