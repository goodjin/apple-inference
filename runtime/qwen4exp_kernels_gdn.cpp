// runtime/qwen4exp_kernels_gdn.cpp —— G03.01 GDN 短卷积内核产品入口的实现。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2「GDN 短卷积」、§5.3
// G03.01、§7.2 G03；冻结公式 gguf/scalar/qwen4exp_gdn.py:gdn_conv_step。
//
// 入口内部顺序（照 E04 kernels.cpp 的固定顺序）：提交前校验
// （InvalidArgument(stage="queue")）→ cache.get（源码在前）→ 栈上拼参数块
// → 构造 args → submit → wait → 收尾（Ok/失败 forget；Timeout 不 forget）。
//
// 参数块（12 字节，全部 memcpy 写入、MSL 侧逐字节读，不做对齐假设）：
//   offset 0 = channels（uint32）、offset 4 = kernel_size（uint32）、
//   offset 8 = tokens（uint32）。
//
// MSL 内核 gdn_conv_main：grid = {ceil(channels/256), tokens+K-1, 1} ×
// {256,1,1}；gid.x = 通道 c，gid.y = 行 row。
//   - row < tokens：raw = Σ_k padded[row+k][c] * kernel[c][k]，
//       padded[p][c] = p < K-1 ? state[p][c] : qkv[p-(K-1)][c]；
//       out[row][c] = raw / (1 + exp(-raw))（silu）。
//   - row >= tokens：r = row - tokens，new_state[r][c] = padded[tokens+r][c]
//       （即 padded 最后 K-1 行），同一趟完成滚动。
// 加法顺序与参照一致（k 递增）；fastMathEnabled 恒 false（与 E04 一致）。
#include "qwen4exp_kernels_gdn.hpp"
#include "deferred_batch.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rt {
namespace {

constexpr const char* kGdnConvMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块逐字节读取（小端），不做对齐或严格别名假设。
uint gdn_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void gdn_conv_main(device const float* qkv [[buffer(0)]],
                          device const float* conv_state [[buffer(1)]],
                          device const float* kern [[buffer(2)]],
                          device float* conv_out [[buffer(3)]],
                          device float* new_conv_state [[buffer(4)]],
                          device const uchar* pbuf [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint channels = gdn_load_u32(pbuf, 0);
    const uint ksize = gdn_load_u32(pbuf, 4);
    const uint tokens = gdn_load_u32(pbuf, 8);
    const uint c = gid.x;
    const uint row = gid.y;
    if (c >= channels) return;
    const uint hist = ksize - 1;

    if (row < tokens) {
        float acc = 0.0f;
        for (uint k = 0; k < ksize; ++k) {
            const uint p = row + k;
            const float v = (p < hist) ? conv_state[p * channels + c]
                                       : qkv[(p - hist) * channels + c];
            acc += v * kern[c * ksize + k];
        }
        conv_out[row * channels + c] = acc / (1.0f + metal::exp(-acc));
    } else {
        const uint r = row - tokens;
        const uint p = tokens + r;
        new_conv_state[r * channels + c] = (p < hist) ? conv_state[p * channels + c]
                                                      : qkv[(p - hist) * channels + c];
    }
}
)METAL";


// ---- G04.02：GDN 递推状态更新（单 token autoregressive）--------------------
// 每个 (v 头 h, 状态列 j) 一个线程（threadgroup x = s_v，组 = v 头）。
// 线程独占 state 的第 j 列：读 state[i,j] → 写 new_state[i,j]（同线程读回，
// 无跨线程依赖）；i 递增串行 f32，顺序与冻结参照 f64 一致。
constexpr const char* kGdnRecurrentMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块逐字节读取（小端），不做对齐或严格别名假设。
uint gdn_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void gdn_recurrent_main(device const float* q [[buffer(0)]],
                               device const float* k [[buffer(1)]],
                               device const float* v [[buffer(2)]],
                               device const float* gate [[buffer(3)]],
                               device const float* beta [[buffer(4)]],
                               device const float* state [[buffer(5)]],
                               device float* out [[buffer(6)]],
                               device float* new_state [[buffer(7)]],
                               device const uchar* pbuf [[buffer(8)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint heads = gdn_load_u32(pbuf, 0);
    const uint s_k = gdn_load_u32(pbuf, 4);
    const uint s_v = gdn_load_u32(pbuf, 8);
    // 1D 网格：总线程数 heads*s_v，gid = h*s_v + j（groups = heads,
    // threads = s_v）。
    const uint h = gid / s_v;
    const uint j = gid % s_v;
    if (h >= heads) return;

    const uint base = h * s_k * s_v;
    const uint qk_base = h * s_k;
    const uint v_base = h * s_v;
    const float g = metal::exp(gate[h]);
    const float b = beta[h];
    const float scale = 1.0f / metal::sqrt(static_cast<float>(s_k));

    float sk = 0.0f;
    for (uint i = 0; i < s_k; ++i) {
        const uint idx = base + i * s_v + j;
        const float s = state[idx] * g;
        new_state[idx] = s;
        sk += s * k[qk_base + i];
    }
    const float d = (v[v_base + j] - sk) * b;

    float acc = 0.0f;
    for (uint i = 0; i < s_k; ++i) {
        const uint idx = base + i * s_v + j;
        const float s = new_state[idx] + k[qk_base + i] * d;
        new_state[idx] = s;
        acc += s * (q[qk_base + i] * scale);
    }
    out[v_base + j] = acc;
}
)METAL";

constexpr std::size_t kGdnRecurrentParamBytes = 12;

struct GdnRecurrentParamBlock {
    std::uint32_t heads = 0;  // offset 0
    std::uint32_t s_k = 0;    // offset 4
    std::uint32_t s_v = 0;    // offset 8
};
static_assert(sizeof(GdnRecurrentParamBlock) == kGdnRecurrentParamBytes,
              "参数块必须是 12 字节");

Dispatch recurrentDispatch(std::uint32_t heads, std::uint32_t s_v) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = heads;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = s_v;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

constexpr std::size_t kGdnConvParamBytes = 12;

struct GdnConvParamBlock {
    std::uint32_t channels = 0;     // offset 0
    std::uint32_t kernelSize = 0;   // offset 4
    std::uint32_t tokens = 0;       // offset 8
};
static_assert(sizeof(GdnConvParamBlock) == kGdnConvParamBytes, "参数块必须是 12 字节");

constexpr std::uint32_t kGdnConvThreads = 256;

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

Dispatch convDispatch(std::uint32_t channels, std::uint32_t tokens, std::uint32_t kernelSize) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = (channels + kGdnConvThreads - 1) / kGdnConvThreads;
    dispatch.groupsPerGrid[1] = tokens + kernelSize - 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = kGdnConvThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

}  // namespace

Status gdn_conv_step(PipelineCache& cache, QueueSet& queues,
                     BufferId qkv, BufferId conv_state, BufferId kernel,
                     BufferId conv_out, BufferId new_conv_state,
                     const GdnConvParams& params, std::string_view task) {
    // 提交前校验（全部 InvalidArgument，不碰 GPU）。
    if (params.channels == 0) {
        return invalidArgument(task, "gdn_conv_step: channels must be >= 1");
    }
    if (params.kernel_size < 2 || params.kernel_size > kGdnConvMaxKernel) {
        return invalidArgument(task, "gdn_conv_step: kernel_size must be in 2..8");
    }
    if (params.tokens == 0) {
        return invalidArgument(task, "gdn_conv_step: tokens must be >= 1");
    }
    if (qkv == conv_state || qkv == kernel || qkv == conv_out || qkv == new_conv_state ||
        conv_state == kernel || conv_state == conv_out || conv_state == new_conv_state ||
        kernel == conv_out || kernel == new_conv_state || conv_out == new_conv_state) {
        return invalidArgument(task,
                               "gdn_conv_step: qkv, conv_state, kernel, conv_out and "
                               "new_conv_state must be five distinct buffers");
    }

    GdnConvParamBlock block;
    block.channels = params.channels;
    block.kernelSize = params.kernel_size;
    block.tokens = params.tokens;
    unsigned char bytes[kGdnConvParamBytes];
    std::memcpy(bytes, &block, sizeof(bytes));

    Kernel kernelHandle;
    Status st = cache.get(kGdnConvMsl, "gdn_conv_main", CompileOptions{}, kernelHandle);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(qkv, Access::Read));
    args.push_back(bufferArg(conv_state, Access::Read));
    args.push_back(bufferArg(kernel, Access::Read));
    args.push_back(bufferArg(conv_out, Access::ReadWrite));
    args.push_back(bufferArg(new_conv_state, Access::ReadWrite));
    KernelArgDesc param;
    param.kind = KernelArgDesc::Kind::ConstBytes;
    param.buffer = 0;
    param.access = Access::Read;
    param.bytes = bytes;
    param.byteLen = static_cast<Bytes>(kGdnConvParamBytes);
    args.push_back(param);
    if (deferred::tryAppendCommand(
            kernelHandle, args,
            convDispatch(params.channels, params.tokens, params.kernel_size))) {
        return ok();
    }

    BatchId batch = 0;
    st = queues.submit(1, args, kernelHandle,
                       convDispatch(params.channels, params.tokens, params.kernel_size), batch,
                       task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    BatchInfo info;
    st = queues.wait(batch, kGdnConvWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途：不 forget，原样返回。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

Status gdn_recurrent(PipelineCache& cache, QueueSet& queues,
                     BufferId q, BufferId k, BufferId v,
                     BufferId gate, BufferId beta,
                     BufferId state, BufferId out, BufferId new_state,
                     const GdnRecurrentParams& params, std::string_view task) {
    // 提交前校验（全部 InvalidArgument，不碰 GPU）。
    if (params.heads == 0) {
        return invalidArgument(task, "gdn_recurrent: heads must be >= 1");
    }
    if (params.s_k == 0 || params.s_v == 0) {
        return invalidArgument(task, "gdn_recurrent: s_k and s_v must be >= 1");
    }
    if (params.s_v > kGdnRecurrentMaxHeadDim) {
        return invalidArgument(task, "gdn_recurrent: s_v must be <= 1024 (threadgroup limit)");
    }
    if (params.s_k != params.s_v) {
        return invalidArgument(task, "gdn_recurrent: s_k must equal s_v (source assert)");
    }
    BufferId bufs[8] = {q, k, v, gate, beta, state, out, new_state};
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            if (bufs[i] == bufs[j]) {
                return invalidArgument(task,
                                       "gdn_recurrent: q, k, v, gate, beta, state, out and "
                                       "new_state must be eight distinct buffers");
            }
        }
    }

    GdnRecurrentParamBlock block;
    block.heads = params.heads;
    block.s_k = params.s_k;
    block.s_v = params.s_v;
    unsigned char bytes[kGdnRecurrentParamBytes];
    std::memcpy(bytes, &block, sizeof(bytes));

    Kernel kernelHandle;
    Status st = cache.get(kGdnRecurrentMsl, "gdn_recurrent_main", CompileOptions{}, kernelHandle);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(q, Access::Read));
    args.push_back(bufferArg(k, Access::Read));
    args.push_back(bufferArg(v, Access::Read));
    args.push_back(bufferArg(gate, Access::Read));
    args.push_back(bufferArg(beta, Access::Read));
    args.push_back(bufferArg(state, Access::Read));
    args.push_back(bufferArg(out, Access::ReadWrite));
    args.push_back(bufferArg(new_state, Access::ReadWrite));
    KernelArgDesc param;
    param.kind = KernelArgDesc::Kind::ConstBytes;
    param.buffer = 0;
    param.access = Access::Read;
    param.bytes = bytes;
    param.byteLen = static_cast<Bytes>(kGdnRecurrentParamBytes);
    args.push_back(param);
    if (deferred::tryAppendCommand(kernelHandle, args,
                                   recurrentDispatch(params.heads, params.s_v))) {
        return ok();
    }

    BatchId batch = 0;
    st = queues.submit(1, args, kernelHandle, recurrentDispatch(params.heads, params.s_v),
                       batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    BatchInfo info;
    st = queues.wait(batch, kGdnRecurrentWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途：不 forget，原样返回。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

}  // namespace rt
