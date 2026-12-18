// runtime/kernels.cpp —— E04 逐点内核产品入口的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-kernels.md（v3.1）。本卡（E04.01）只实现
// rmsnorm 与 l2norm；silu / swiglu / residual / rope 由 E04.02 在同一分支追加。
//
// 入口内部顺序（设计 §6.5，固定）：
//   提交前校验（InvalidArgument(stage=queue)）→ cache.get（源码在前）→
//   栈上拼参数块 → 构造 args（顺序 = buffer 索引顺序）→ submit → wait → 收尾。
//
// 参数块（设计 §2.3 的 P_NORM）：8 字节 = n（uint32）+ eps 的 float32 位模式
// （uint32）。C++ 侧用字节数组 + memcpy 写入（不用 reinterpret_cast 严格别名）；
// MSL 侧按偏移逐字节读出，避免对齐假设。
//
// 调度几何（设计 §3.1）：grid = {1,1,1}、threadsPerGroup = {256,1,1}，单线程组
// 内完成归约；MSL 里不用 simd_sum（SIMD 组内归约顺序规范未定义，误差界写不死）。
#include "kernels.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rt {
namespace {

// ---- MSL 源码（运行时编译；E04 不用任何编译期宏，宏会进缓存键） ----

constexpr const char* kRmsnormMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = eps 的 float32 位模式（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint e04_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void rmsnorm_main(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         device const float* w [[buffer(2)]],
                         device const uchar* pbuf [[buffer(3)]],
                         uint idx [[thread_position_in_grid]]) {
    const uint n = e04_load_u32(pbuf, 0);
    const float eps = as_type<float>(e04_load_u32(pbuf, 4));

    threadgroup float partial[256];

    // 每线程累加自己那 c = ceil(n/256) 项的平方和（各项非负，条件数 1）。
    float acc = 0.0f;
    for (uint i = idx; i < n; i += 256) {
        acc += x[i] * x[i];
    }
    partial[idx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 树形归约：256 → 1 共 8 层；每层之后一个屏障（所有线程都会走到）。
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (idx < stride) {
            partial[idx] += partial[idx + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float total = partial[0];
    const float scale = 1.0f / metal::sqrt(total / static_cast<float>(n) + eps);

    for (uint i = idx; i < n; i += 256) {
        y[i] = x[i] * scale * w[i];
    }
}
)METAL";

constexpr const char* kL2normMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = eps 的 float32 位模式（uint32）。
uint e04_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void l2norm_main(device const float* x [[buffer(0)]],
                        device float* y [[buffer(1)]],
                        device const uchar* pbuf [[buffer(2)]],
                        uint idx [[thread_position_in_grid]]) {
    const uint n = e04_load_u32(pbuf, 0);
    const float eps = as_type<float>(e04_load_u32(pbuf, 4));

    threadgroup float partial[256];

    float acc = 0.0f;
    for (uint i = idx; i < n; i += 256) {
        acc += x[i] * x[i];
    }
    partial[idx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (idx < stride) {
            partial[idx] += partial[idx + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float total = partial[0];
    // l2norm：eps 直接加在平方和上（闭式，参照 gguf/scalar/l2norm.py）。
    const float scale = 1.0f / metal::sqrt(total + eps);

    for (uint i = idx; i < n; i += 256) {
        y[i] = x[i] * scale;
    }
}
)METAL";

// ---- 参数块与常量 ----

constexpr std::size_t kNormParamBytes = 8;

struct NormParamBlock {
    std::uint32_t n;       // offset 0：归约长度
    std::uint32_t epsBits; // offset 4：eps 的 float32 位模式
};
static_assert(sizeof(NormParamBlock) == kNormParamBytes, "P_NORM 必须是 8 字节");
static_assert(offsetof(NormParamBlock, n) == 0, "P_NORM.n 必须在 offset 0");
static_assert(offsetof(NormParamBlock, epsBits) == 4, "P_NORM.epsBits 必须在 offset 4");

// 设计 §5.2 K7：n 取 1..2049。
constexpr std::uint32_t kNormMaxLen = 2049;
// 设计 §3.1：线程组宽度固定 256（产品代码读不到流水线上限，由提交期兜底）。
constexpr std::uint32_t kNormThreads = 256;

// ---- 通用辅助 ----

Status invalidArgument(std::string_view task, std::string message) {
    Status st;
    st.code = Status::Code::InvalidArgument;
    st.stage = "queue";
    st.task = std::string(task);
    st.object = 0;
    st.message = std::move(message);
    return st;
}

KernelArgDesc bufferArg(BufferId id, Access access) {
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

// 提交 + 等真实完成 + 收尾（设计 §6.5）。
//   - args 的顺序 = MSL 的 buffer 索引顺序；参数块作为最后一个 ConstBytes 实参
//     追加在 args 末尾（设计 §2.2 的索引约定）。
//   - 参数块在入口的栈上，submit 返回后即可丢（setBytes 在编码时已拷贝字节）。
//   - wait 返 Ok 或失败（批次已结束）→ forget 清批次记录；forget 的返回值不影响
//     入口返回。
//   - wait 返 Timeout → 不 forget（批次仍在途），原样返回 wait 给的状态。
Status submitAndWait(PipelineCache& cache, QueueSet& queues, const char* kernelSource,
                      const char* kernelName, std::vector<KernelArgDesc> args,
                      const unsigned char* paramBytes, std::size_t paramLen,
                      std::string_view task) {
    Kernel kernel;
    Status st = cache.get(kernelSource, kernelName, CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    KernelArgDesc param;
    param.kind = KernelArgDesc::Kind::ConstBytes;
    param.buffer = 0;
    param.access = Access::Read;
    param.bytes = paramBytes;
    param.byteLen = static_cast<Bytes>(paramLen);
    args.push_back(param);

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = kNormThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    BatchId batch = 0;
    st = queues.submit(1, args, kernel, dispatch, batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    BatchInfo info;
    st = queues.wait(batch, kKernelWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途：调用方不得 release 缓冲，可稍后自行 wait + forget。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

}  // namespace

Status rmsnorm(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y, BufferId w,
               std::uint32_t n, float eps, std::string_view task) {
    // 提交前校验（设计 §5.2）：全部 InvalidArgument(stage=queue)，不碰 GPU。
    if (n == 0) {
        return invalidArgument(task, "rmsnorm: n must be >= 1");
    }
    if (n > kNormMaxLen) {
        return invalidArgument(task, "rmsnorm: n must be <= 2049");
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return invalidArgument(task, "rmsnorm: eps must be a finite positive number");
    }
    if (x == y || x == w || y == w) {
        return invalidArgument(task, "rmsnorm: x, y and w must be three distinct buffers");
    }

    NormParamBlock block;
    block.n = n;
    std::memcpy(&block.epsBits, &eps, sizeof(block.epsBits));

    unsigned char bytes[kNormParamBytes];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));
    args.push_back(bufferArg(w, Access::Read));

    return submitAndWait(cache, queues, kRmsnormMsl, "rmsnorm_main", std::move(args), bytes,
                         kNormParamBytes, task);
}

Status l2norm(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
              std::uint32_t n, float eps, std::string_view task) {
    if (n == 0) {
        return invalidArgument(task, "l2norm: n must be >= 1");
    }
    if (n > kNormMaxLen) {
        return invalidArgument(task, "l2norm: n must be <= 2049");
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return invalidArgument(task, "l2norm: eps must be a finite positive number");
    }
    if (x == y) {
        return invalidArgument(task, "l2norm: x and y must be two distinct buffers");
    }

    NormParamBlock block;
    block.n = n;
    std::memcpy(&block.epsBits, &eps, sizeof(block.epsBits));

    unsigned char bytes[kNormParamBytes];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));

    return submitAndWait(cache, queues, kL2normMsl, "l2norm_main", std::move(args), bytes,
                         kNormParamBytes, task);
}

}  // namespace rt
