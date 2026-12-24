// E 阶段运行时核心（E01 段）的总头。
//
// 权威设计：docs/engine/design/E-runtime-core.md（v4 定稿）。本卡只实现
// §1.0–§1.4、§2、§3.0/§3.4（到 Submitter 为止）、§4、§6、§7 与 §10.1 的
// 11 条用例；不做 E02 的批次层（QueueSet/wait/cancel/batchInfo）与 E03 的
// 流水线缓存，也不为它们留桩。
//
// 头文件是纯 C++20，不含任何 Objective-C 类型：所有 Metal 对象都挡在
// runtime.mm / test_support.mm 两个实现文件里。
//
// 包含顺序：三个子头各自 include 本文件；本文件在基础类型定义之后才 include
// 子头。include guard 保证无论从哪个入口进来，基础类型都先于子头可见。
#ifndef RT_RUNTIME_HPP
#define RT_RUNTIME_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

using Bytes = std::uint64_t;
using BufferId = std::uint64_t;      // 缓冲池内单调、从 1 起；0 = 无效
using SubmissionId = std::uint64_t;  // 提交号，单调从 1 起
using BatchId = SubmissionId;        // E02 批次号就是提交号（本卡不做批次层）
using QueueId = std::uint64_t;       // 首队列 = 1；0 = 无效（本卡不做队列层）

// 结构化错误五要素（设计 §1.4）。跨模块只填稳定字段（code/stage/object/
// retryable）；message 只作诊断，自测不断言其文本（N25）。
struct Status {
    enum class Code : std::uint16_t {
        Ok = 0,
        InvalidArgument = 1,
        NotFound = 2,
        OutOfMemory = 3,
        DeviceLost = 4,
        Cancelled = 5,
        Internal = 7,
        Timeout = 8,
    };

    Code code = Code::Ok;
    std::string stage;         // "buffer" | "queue" | "pipeline"
    std::string task;          // 调用方任务名；std::string，不是 string_view
    std::uint64_t object = 0;  // 数值 id / 句柄值；不暴露 ObjC 指针
    std::string message;       // 只作诊断；自测不断言其文本（N25）

    // 只有 OutOfMemory / Timeout 可重试；未知一律保守为不可重试（设计 §3.5）。
    bool retryable() const;
};

Status ok();

// 读写模式（设计 F9）。
enum class Access : std::uint8_t { Read, Write, ReadWrite };

// 调度几何（设计 G9）：提交期参数，不进缓存键。
struct Dispatch {
    std::uint32_t groupsPerGrid[3] = {1, 1, 1};
    std::uint32_t threadsPerGroup[3] = {1, 1, 1};
};

namespace detail {

// 内核的原生载荷：类型擦除的持有者。头里只有不透明指针，具体含义
// （id<MTLComputePipelineState> / id<MTLLibrary> / id<MTLFunction>）由
// runtime.mm 解释；删除器负责释放原生对象。
struct KernelNative {
    void* pipelineState = nullptr;  // id<MTLComputePipelineState>
    void* library = nullptr;        // id<MTLLibrary>
    void* function = nullptr;       // id<MTLFunction>
    std::uint32_t maxTotalThreadsPerThreadgroup = 0;
};

// 接管三个原生对象（各 +1）的所有权，产出可共享的 Kernel 句柄。
// 线程组上限取流水线上限本身（id<MTLComputePipelineState> 的只读属性）。
// 由 runtime.mm 实现（那里才有读取/释放原生对象的能力）。
std::shared_ptr<void> makeKernelHandle(void* pipelineState, void* library, void* function);

}  // namespace detail

// 内核句柄（设计 G3）：共享所有权、可复制、默认空。
class Kernel {
  public:
    Kernel() = default;
    Kernel(const Kernel&) = default;
    Kernel& operator=(const Kernel&) = default;
    Kernel(Kernel&&) = default;
    Kernel& operator=(Kernel&&) = default;
    ~Kernel() = default;

    explicit operator bool() const { return bool(handle_); }

  private:
    friend class PipelineCache;
    friend class Submitter;  // 提交期要读原生载荷（编码命令缓冲）
    friend struct test_support_access;

    explicit Kernel(std::shared_ptr<void> h) : handle_(std::move(h)) {}

    // 类型擦除的原生句柄（detail::KernelNative*），只有实现文件与
    // test_support_access 能取。
    const void* nativeHandle() const { return handle_.get(); }

    std::shared_ptr<void> handle_;
};

// 实参描述（设计 F4）：带类型的实参，读写归属的唯一来源。
struct KernelArgDesc {
    enum class Kind : std::uint8_t { BufferRef, ConstBytes };
    Kind kind = Kind::BufferRef;
    BufferId buffer = 0;                // BufferRef 时用
    Access access = Access::ReadWrite;  // BufferRef 时用
    const void* bytes = nullptr;        // ConstBytes 时用
    Bytes byteLen = 0;
};

// H05 submit（纯追加）：QueueSet::submitBatch 的一条命令。多条命令编进同一个
// 命令缓冲、一次 commit、一次完成回调、一次 wait（契约见 queue.hpp 的
// QueueSet::submitBatch）。
//   - kernel / args / dispatch 的语义与 QueueSet::submit 相同（同一套校验：
//     空 kernel、dispatch 任一维为 0、threadsPerGroup 超流水线上限、ConstBytes
//     实参 > 4 KiB 都拒绝）；args 的下标就是内核的 buffer 索引。
//   - BufferRef 实参跨命令引用同一缓冲时，整批只向 BufferPool 绑定一次，访问
//     模式取该批内所有引用的并（Read + 写 → ReadWrite）。
//   - ConstBytes 实参的字节**不读 args[i].bytes**：按 args 中出现顺序依次拼接在
//     本结构的 constBytes 里（长度和必须等于各 ConstBytes 实参 byteLen 之和，
//     否则拒收）。这样命令自持数据、可安全拷贝/移动，不依赖调用方栈上字节的
//     生存期。
struct BatchCommand {
    Kernel kernel;
    std::vector<KernelArgDesc> args;
    Dispatch dispatch;
    std::vector<unsigned char> constBytes;
};

// 完成事实用中性结构交给 onDone（G5：E01 不分档，分档是 E02 的纯函数）。
struct Completion {
    bool completed = false;      // rawStatus == MTLCommandBufferStatusCompleted(4)
    std::int64_t rawStatus = 0;  // MTLCommandBufferStatus 数值
    std::uint64_t errorCode = 0; // 失败时的 MTLCommandBufferError 码
    double gpuStart = 0.0;
    double gpuEnd = 0.0;
};

// 测试后门：直调 Device / BufferPool 的私有入口。只在 test_support.hpp 里
// 给出定义，核心头里只前置声明并授权为 friend。
struct test_support_access;

class Device;
class BufferPool;
class Submitter;

}  // namespace rt

#include "device.hpp"
#include "buffer.hpp"
#include "submitter.hpp"

#endif  // RT_RUNTIME_HPP
