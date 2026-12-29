// runtime/kernels.cpp —— E04 逐点内核产品入口的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-kernels.md（v3.4）。本文件实现六个内核：
// rmsnorm、l2norm（E04.01）、silu、swiglu、residual、rope（E04.02）。
//
// 入口内部顺序（设计 §6.5，固定）：
//   提交前校验（InvalidArgument(stage=queue)）→ cache.get（源码在前）→
//   栈上拼参数块 → 构造 args（顺序 = buffer 索引顺序）→ submit → wait → 收尾。
//
// 参数块（设计 §2.3）：全部是「字节数组 + memcpy」写入（不用 reinterpret_cast
// 严格别名）；MSL 侧按偏移逐字节读出，避免对齐假设。
//   - P_NORM（rmsnorm / l2norm）：8 字节 = n（uint32）+ eps 的 float32 位模式。
//   - P_POINT（silu / swiglu / residual）：8 字节 = n（uint32）。
//     【偏离设计 §2.2 的签名表】那张表里这三个内核没有参数块，但设计 §3.2 要求
//     内核做「if (idx < n) 守卫」、并说「最后一个线程组只有 n % 256 个线程有效」，
//     内核必须知道 n，而 grid 只给得出补齐后的 ceil(n/256)*256 个线程；照 §2.2
//     字面实现会越界写 y。这里给它们各加一个 8 字节参数块（沿用 P_NORM 的惯例：
//     参数块放在最后一个 buffer 索引），数据缓冲的索引不变。
//   - rope 参数块：8 字节头（n_dims_rot、head_dim）+ freq[n_pairs]（float32）
//     + pos_p[n_pairs]（uint32），总长 8 + 8*n_pairs（n_pairs ≤ 128 → ≤ 1032 字节）。
//
// 调度几何（设计 §3.1–§3.4）：由各入口算好后传给 submitAndWait。
//   - rmsnorm / l2norm：grid = {1,1,1}、threadsPerGroup = {256,1,1}（单线程组内归约）。
//   - silu / swiglu / residual：grid = {ceil(n/256),1,1}、threadsPerGroup = {256,1,1}。
//   - rope：grid = {1,n_heads,1}、threadsPerGroup = {min(256,head_dim),1,1}。
// MSL 里不用 simd_sum（SIMD 组内归约顺序规范未定义，误差界写不死）。
#include "kernels.hpp"
#include "deferred_batch.hpp"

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

// SiLU：y = x / (1 + exp(-x))（设计 §1.5；参照 gguf/scalar/activation.py 的 silu）。
constexpr const char* kSiluMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），用于「if (idx < n)」守卫（设计 §3.2）。
uint e04_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void silu_main(device const float* x [[buffer(0)]],
                      device float* y [[buffer(1)]],
                      device const uchar* pbuf [[buffer(2)]],
                      uint idx [[thread_position_in_grid]]) {
    const uint n = e04_load_u32(pbuf, 0);
    if (idx >= n) {
        return;
    }
    const float v = x[idx];
    y[idx] = v / (1.0f + metal::exp(-v));
}
)METAL";

// SwiGLU：y = silu(gate) * up（设计 §1.5；silu 那一式在核内内联，不另调 silu 核）。
constexpr const char* kSwigluMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），用于「if (idx < n)」守卫（设计 §3.2）。
uint e04_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void swiglu_main(device const float* gate [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         device const float* up [[buffer(2)]],
                         device const uchar* pbuf [[buffer(3)]],
                         uint idx [[thread_position_in_grid]]) {
    const uint n = e04_load_u32(pbuf, 0);
    if (idx >= n) {
        return;
    }
    const float g = gate[idx];
    const float s = g / (1.0f + metal::exp(-g));
    y[idx] = s * up[idx];
}
)METAL";

// 残差加法：y = a + b（设计 §1.6）。
constexpr const char* kResidualMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），用于「if (idx < n)」守卫（设计 §3.2）。
uint e04_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void residual_add(device const float* a [[buffer(0)]],
                          device float* y [[buffer(1)]],
                          device const float* b [[buffer(2)]],
                          device const uchar* pbuf [[buffer(3)]],
                          uint idx [[thread_position_in_grid]]) {
    const uint n = e04_load_u32(pbuf, 0);
    if (idx >= n) {
        return;
    }
    y[idx] = a[idx] + b[idx];
}
)METAL";

// IMROPE（设计 §1.4）：半分对 (j, j + n_dims_rot/2)，只旋转前 n_dims_rot 维。
// 参数块布局：offset 0 = n_dims_rot（uint32）、offset 4 = head_dim（uint32）、
// offset 8 起 freq[n_pairs]（float32）、再接 pos_p[n_pairs]（uint32）。
// 内核里不出现 sections / freq_base / pow：频率与轴映射都在 C++ 入口算好。
constexpr const char* kRopeMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint e04_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void rope_imrope(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         device const uchar* pbuf [[buffer(2)]],
                         uint3 tid [[thread_position_in_grid]]) {
    const uint n_dims_rot = e04_load_u32(pbuf, 0);
    const uint head_dim = e04_load_u32(pbuf, 4);
    const uint n_pairs = n_dims_rot / 2u;
    const uint head = tid.y;
    // 头内步长 = min(256, head_dim)，与入口传的 threadsPerGroup 相同。
    const uint stride = head_dim < 256u ? head_dim : 256u;
    const uint base = head * head_dim;

    for (uint i = tid.x; i < head_dim; i += stride) {
        if (i < n_pairs) {
            // 旋转对 (i, i + n_pairs)。
            const float x0 = x[base + i];
            const float x1 = x[base + i + n_pairs];
            const float freq = as_type<float>(e04_load_u32(pbuf, 8u + 4u * i));
            const uint pos_p = e04_load_u32(pbuf, 8u + 4u * n_pairs + 4u * i);
            const float theta = static_cast<float>(pos_p) * freq;
            const float c = metal::cos(theta);
            const float s = metal::sin(theta);
            y[base + i] = x0 * c - x1 * s;
            y[base + i + n_pairs] = x0 * s + x1 * c;
        } else if (i >= n_dims_rot) {
            // 未旋转的维原样拷贝。
            y[base + i] = x[base + i];
        }
        // n_pairs ≤ i < n_dims_rot 的位置由配对线程写（上半段的 i1 = i + n_pairs）。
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

// 逐点内核的参数块（P_POINT）：布局与 P_NORM 完全相同——偏移 0 是 n（uint32），
// 偏移 4 恒为 0（逐点内核不读第二个字段）。
//
// 这是设计缺口，按主管裁定补齐：设计 v3.2 §3.2 要求逐点内核做「if (idx < n)」
// 守卫、并写明「最后一个线程组只有 n % 256 个线程有效」，内核必须知道 n；
// 但 §2.2 的 MSL 签名表里 silu / swiglu / residual 没有参数块，grid 也只给得出
// 补齐后的 ceil(n/256)*256 个线程。照 §2.2 字面实现会越界写调用方的输出缓冲
// （最多多写 255 个 float）。n 不进编译期宏（那会让每种长度都重编一次）。
constexpr std::size_t kPointParamBytes = 8;

struct PointParamBlock {
    std::uint32_t n = 0;       // offset 0：逐点内核的元素个数（守卫用）
    std::uint32_t unused = 0;  // offset 4：恒为 0（与 P_NORM 同布局）
};
static_assert(sizeof(PointParamBlock) == kPointParamBytes, "P_POINT 必须是 8 字节");
static_assert(offsetof(PointParamBlock, n) == 0, "P_POINT.n 必须在 offset 0");
static_assert(offsetof(PointParamBlock, unused) == 4, "P_POINT.unused 必须在 offset 4");

// rope 参数块：8 字节头 + 8 字节 × n_pairs；n_pairs ≤ head_dim/2 ≤ 128。
constexpr std::size_t kRopeHeadBytes = 8;
constexpr std::uint32_t kRopeMaxPairs = 128;
constexpr std::size_t kRopeParamMaxBytes = kRopeHeadBytes + 8 * kRopeMaxPairs;

// 设计 §5.2 K7：n 取 1..2049。
constexpr std::uint32_t kNormMaxLen = 2049;
// 设计 §3.1：线程组宽度固定 256（产品代码读不到流水线上限，由提交期兜底）。
constexpr std::uint32_t kNormThreads = 256;
// 设计 §5.2 K6：rope 的 pos 上界（保证 float32(pos) 精确）。
constexpr std::uint32_t kRopeMaxPos = 1u << 24;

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

// 调度几何（设计 §3.1–§3.4）。
Dispatch normDispatch() {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = kNormThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

Dispatch pointDispatch(std::uint32_t n) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = (n + kNormThreads - 1) / kNormThreads;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = kNormThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

Dispatch ropeDispatch(std::uint32_t n_heads, std::uint32_t head_dim) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = n_heads;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = head_dim < kNormThreads ? head_dim : kNormThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

// 提交 + 等真实完成 + 收尾（设计 §6.5）。
//   - args 的顺序 = MSL 的 buffer 索引顺序；参数块作为最后一个 ConstBytes 实参
//     追加在 args 末尾（设计 §2.2 的索引约定）。
//   - 参数块在入口的栈上，submit 返回后即可丢（setBytes 在编码时已拷贝字节）。
//   - 调度几何由调用方给（设计 §3.1–§3.4）。
//   - wait 返 Ok 或失败（批次已结束）→ forget 清批次记录；forget 的返回值不影响
//     入口返回。
//   - wait 返 Timeout → 不 forget（批次仍在途），原样返回 wait 给的状态。
Status submitAndWait(PipelineCache& cache, QueueSet& queues, const char* kernelSource,
                      const char* kernelName, std::vector<KernelArgDesc> args,
                      const unsigned char* paramBytes, std::size_t paramLen,
                      const Dispatch& dispatch, std::string_view task) {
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
    if (deferred::tryAppendCommand(kernel, args, dispatch)) {
        return ok();
    }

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
                         kNormParamBytes, normDispatch(), task);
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
                         kNormParamBytes, normDispatch(), task);
}

Status silu(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
            std::uint32_t n, std::string_view task) {
    if (n == 0) {
        return invalidArgument(task, "silu: n must be >= 1");
    }
    if (n > kNormMaxLen) {
        return invalidArgument(task, "silu: n must be <= 2049");
    }
    if (x == y) {
        return invalidArgument(task, "silu: x and y must be two distinct buffers");
    }

    PointParamBlock block;
    block.n = n;
    unsigned char bytes[kPointParamBytes];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));

    return submitAndWait(cache, queues, kSiluMsl, "silu_main", std::move(args), bytes,
                         kPointParamBytes, pointDispatch(n), task);
}

Status swiglu(PipelineCache& cache, QueueSet& queues, BufferId gate, BufferId up, BufferId y,
              std::uint32_t n, std::string_view task) {
    if (n == 0) {
        return invalidArgument(task, "swiglu: n must be >= 1");
    }
    if (n > kNormMaxLen) {
        return invalidArgument(task, "swiglu: n must be <= 2049");
    }
    if (gate == up || gate == y || up == y) {
        return invalidArgument(task, "swiglu: gate, up and y must be three distinct buffers");
    }

    PointParamBlock block;
    block.n = n;
    unsigned char bytes[kPointParamBytes];
    std::memcpy(bytes, &block, sizeof(bytes));

    // buffer 索引顺序：buffer(0)=gate、buffer(1)=y、buffer(2)=up（设计 §2.2）。
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(gate, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));
    args.push_back(bufferArg(up, Access::Read));

    return submitAndWait(cache, queues, kSwigluMsl, "swiglu_main", std::move(args), bytes,
                         kPointParamBytes, pointDispatch(n), task);
}

Status residual(PipelineCache& cache, QueueSet& queues, BufferId a, BufferId b, BufferId y,
                std::uint32_t n, std::string_view task) {
    if (n == 0) {
        return invalidArgument(task, "residual: n must be >= 1");
    }
    if (n > kNormMaxLen) {
        return invalidArgument(task, "residual: n must be <= 2049");
    }
    if (a == b || a == y || b == y) {
        return invalidArgument(task, "residual: a, b and y must be three distinct buffers");
    }

    PointParamBlock block;
    block.n = n;
    unsigned char bytes[kPointParamBytes];
    std::memcpy(bytes, &block, sizeof(bytes));

    // buffer 索引顺序：buffer(0)=a、buffer(1)=y、buffer(2)=b（设计 §2.2）。
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(a, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));
    args.push_back(bufferArg(b, Access::Read));

    return submitAndWait(cache, queues, kResidualMsl, "residual_add", std::move(args), bytes,
                         kPointParamBytes, pointDispatch(n), task);
}

Status rope(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y, const RopeParams& p,
            std::string_view task) {
    // 提交前校验（设计 §5.2 的 rope 清单）：全部 InvalidArgument(stage=queue)，不碰 GPU。
    if (p.n_heads == 0) {
        return invalidArgument(task, "rope: n_heads must be >= 1");
    }
    if (p.head_dim == 0 || p.head_dim > 256) {
        return invalidArgument(task, "rope: head_dim must be in [1, 256]");
    }
    const std::uint64_t total = static_cast<std::uint64_t>(p.n_heads) *
                                static_cast<std::uint64_t>(p.head_dim);
    if (total > 2049) {
        return invalidArgument(task, "rope: n_heads * head_dim must be <= 2049");
    }
    if (p.n_dims_rot < 2) {
        return invalidArgument(task, "rope: n_dims_rot must be >= 2");
    }
    if (p.n_dims_rot > p.head_dim) {
        return invalidArgument(task, "rope: n_dims_rot must be <= head_dim");
    }
    if ((p.n_dims_rot % 2u) != 0u) {
        return invalidArgument(task, "rope: n_dims_rot must be even");
    }
    const std::uint32_t n_pairs = p.n_dims_rot / 2u;
    const std::uint64_t section_sum = static_cast<std::uint64_t>(p.sections[0]) +
                                      static_cast<std::uint64_t>(p.sections[1]) +
                                      static_cast<std::uint64_t>(p.sections[2]) +
                                      static_cast<std::uint64_t>(p.sections[3]);
    if (section_sum != static_cast<std::uint64_t>(n_pairs)) {
        return invalidArgument(task, "rope: sections sum must equal n_dims_rot / 2");
    }
    if (!std::isfinite(p.freq_base) || p.freq_base <= 0.0) {
        return invalidArgument(task, "rope: freq_base must be a finite positive number");
    }
    for (std::size_t i = 0; i < p.pos.size(); ++i) {
        if (p.pos[i] > kRopeMaxPos) {
            return invalidArgument(task, "rope: pos entries must be <= 2^24");
        }
    }
    if (x == y) {
        return invalidArgument(task, "rope: x and y must be two distinct buffers");
    }

    // 频率与 IMROPE 轴映射（设计 §1.4，规则逐字照 gguf/scalar/rope.py 的
    // _axis_for_sector）：freq[j] 用 float64 算 pow 再舍入到 float32；
    // sector = j % Σsections，轴由三条件选出（带上限，不是只 mod 3）。
    float freq[kRopeMaxPairs];
    std::uint32_t pos_p[kRopeMaxPairs];
    for (std::uint32_t j = 0; j < n_pairs; ++j) {
        const double exponent =
            -2.0 * static_cast<double>(j) / static_cast<double>(p.n_dims_rot);
        freq[j] = static_cast<float>(std::pow(p.freq_base, exponent));
        const std::uint64_t sector = static_cast<std::uint64_t>(j) % section_sum;
        std::uint32_t axis = 3;
        if (sector % 3 == 0 && sector < 3 * static_cast<std::uint64_t>(p.sections[0])) {
            axis = 0;
        } else if (sector % 3 == 1 && sector < 3 * static_cast<std::uint64_t>(p.sections[1])) {
            axis = 1;
        } else if (sector % 3 == 2 && sector < 3 * static_cast<std::uint64_t>(p.sections[2])) {
            axis = 2;
        }
        pos_p[j] = p.pos[axis];
    }

    // 参数块：8 字节头（n_dims_rot、head_dim）+ freq[n_pairs] + pos_p[n_pairs]。
    unsigned char bytes[kRopeParamMaxBytes];
    const std::uint32_t head[2] = {p.n_dims_rot, p.head_dim};
    std::memcpy(bytes, head, sizeof(head));
    for (std::uint32_t j = 0; j < n_pairs; ++j) {
        const float value = freq[j];
        std::memcpy(bytes + kRopeHeadBytes + 4 * j, &value, sizeof(value));
    }
    for (std::uint32_t j = 0; j < n_pairs; ++j) {
        std::memcpy(bytes + kRopeHeadBytes + 4 * n_pairs + 4 * j, &pos_p[j], sizeof(pos_p[j]));
    }
    const std::size_t param_len = kRopeHeadBytes + 8 * static_cast<std::size_t>(n_pairs);

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));

    return submitAndWait(cache, queues, kRopeMsl, "rope_imrope", std::move(args), bytes, param_len,
                         ropeDispatch(p.n_heads, p.head_dim), task);
}

}  // namespace rt
