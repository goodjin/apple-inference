// runtime/qwen4exp_kernels_hc.cpp —— G02 的 HC/PLE 逐点与归约内核实现。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2 / §10.2-⑪ / §7.2 G02。
// 入口内部顺序照 E04（runtime/kernels.cpp）：提交前校验（InvalidArgument,
// stage="queue"）→ cache.get → 参数块（字节数组 + memcpy）→ submit → wait →
// forget → 收尾。
//
// 参数块布局（全部小端 u32 序列；MSL 侧逐字节读出，不做对齐/严格别名假设）：
//   rmsnorm_long     [0] n            [4] eps（f32 位模式）
//   grouped_rmsnorm  [0] n            [4] hc           [8] eps（f32 位模式）
//   hc_gate_mean     [0] n_embd       [4] hc           [8] tokens
//   hc_combine       [0] n_embd       [4] hc           [8] tokens
//   silu_scale       [0] n            [4] scale（f32 位模式）
//   ple_gate         [0] n_embd       [4] hc           [8] tokens
//                    [12] inv_sqrt（f32 位模式，1/√n_embd，c 侧按 double 算后转 f32）
//   ple_gated        [0] n_embd       [4] hc           [8] tokens
//   ple_conv         [0] channels     [4] tokens       [8] kernel_size
//                    [12] dilation    [16] hist_len    [20] is_bf16（0/1）
//   ple_conv_history [0] channels     [4] tokens       [8] hist_len
//   ple_add3         [0] n_total      [4] 保留（0）
//
// 调度几何：
//   rmsnorm_long / grouped_rmsnorm：threadsPerGroup = {256,1,1}，grid = {1,1,1}
//     （grouped：grid = {rows,1,1}，每个线程组一行，组内 256 宽树形归约）。
//   逐点内核（hc_gate_mean / hc_combine / silu_scale / ple_gated / ple_add3 /
//     ple_conv / ple_conv_history）：grid = {ceil(total/256),1,1}，
//     threadsPerGroup = {256,1,1}，核内 idx >= total 守卫。
//   ple_gate：total = tokens*hc，每个线程一个 (t,c)，d 维串行累加（固定顺序）。
#include "qwen4exp_kernels_hc.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rt {
namespace {

constexpr const char* kHcMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 逐字节读小端 u32 / f32 / bf16（参数块与权重字节都用这套助手）。
static inline uint hc_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}
static inline float hc_f32(device const uchar* p, uint off) {
    return as_type<float>(hc_u32(p, off));
}
static inline float hc_bf16(device const uchar* p, uint off) {
    const uint v = uint(p[off]) | (uint(p[off + 1]) << 8);
    return as_type<float>(v << 16);
}
static inline float hc_sigmoid(float v) {
    return 1.0f / (1.0f + metal::exp(-v));
}

// ---- rmsnorm_long：单向量 y[i] = x[i] * (1/sqrt(mean(x^2)+eps)) * w[i] ----
kernel void q4_rmsnorm_long_main(device const float* x [[buffer(0)]],
                                  device float* y [[buffer(1)]],
                                  device const float* w [[buffer(2)]],
                                  device const uchar* pbuf [[buffer(3)]],
                                  uint idx [[thread_position_in_grid]]) {
    const uint n = hc_u32(pbuf, 0);
    const float eps = hc_f32(pbuf, 4);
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
    const float scale = 1.0f / metal::sqrt(partial[0] / static_cast<float>(n) + eps);
    for (uint i = idx; i < n; i += 256) {
        y[i] = x[i] * scale * w[i];
    }
}

// ---- grouped_rmsnorm：每线程组一行（行 r 用 gamma 段 r % hc）----
kernel void q4_grouped_rmsnorm_main(device const float* x [[buffer(0)]],
                                     device float* y [[buffer(1)]],
                                     device const float* w [[buffer(2)]],
                                     device const uchar* pbuf [[buffer(3)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const uint n = hc_u32(pbuf, 0);
    const uint hc = hc_u32(pbuf, 4);
    const float eps = hc_f32(pbuf, 8);
    device const float* xr = x + ulong(row) * ulong(n);
    device float* yr = y + ulong(row) * ulong(n);
    device const float* wr = w + ulong(row % hc) * ulong(n);
    threadgroup float partial[256];
    float acc = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        acc += xr[i] * xr[i];
    }
    partial[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float scale = 1.0f / metal::sqrt(partial[0] / static_cast<float>(n) + eps);
    for (uint i = tid; i < n; i += 256) {
        yr[i] = xr[i] * scale * wr[i];
    }
}

// ---- hc_gate_mean：mixed[t,e] = (1/hc) * sum_c xn * sigmoid(gate) ----
kernel void q4_hc_gate_mean_main(device const float* xn [[buffer(0)]],
                                  device const float* gate [[buffer(1)]],
                                  device float* mixed [[buffer(2)]],
                                  device const uchar* pbuf [[buffer(3)]],
                                  uint idx [[thread_position_in_grid]]) {
    const uint n_embd = hc_u32(pbuf, 0);
    const uint hc = hc_u32(pbuf, 4);
    const uint tokens = hc_u32(pbuf, 8);
    const uint total = tokens * n_embd;
    if (idx >= total) {
        return;
    }
    const uint t = idx / n_embd;
    const uint e = idx % n_embd;
    float acc = 0.0f;
    for (uint c = 0; c < hc; ++c) {
        const ulong pos = (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd) + ulong(e);
        acc += xn[pos] * hc_sigmoid(gate[pos]);
    }
    mixed[idx] = acc * (1.0f / static_cast<float>(hc));
}

// ---- hc_combine：w = 2*sigmoid(inject/hc); cur = residual + block_out*w ----
kernel void q4_hc_combine_main(device const float* residual [[buffer(0)]],
                                device const float* block_out [[buffer(1)]],
                                device const float* inject [[buffer(2)]],
                                device float* cur [[buffer(3)]],
                                device const uchar* pbuf [[buffer(4)]],
                                uint idx [[thread_position_in_grid]]) {
    const uint n_embd = hc_u32(pbuf, 0);
    const uint hc = hc_u32(pbuf, 4);
    const uint tokens = hc_u32(pbuf, 8);
    const ulong total = ulong(tokens) * ulong(hc) * ulong(n_embd);
    if (ulong(idx) >= total) {
        return;
    }
    const uint e = idx % n_embd;
    const uint c = (idx / n_embd) % hc;
    const uint t = idx / (n_embd * hc);
    const float w = 2.0f * hc_sigmoid(inject[ulong(t) * hc + c] / static_cast<float>(hc));
    cur[idx] = residual[idx] + block_out[ulong(t) * n_embd + e] * w;
}

// ---- silu_scale：y = silu(x * scale) ----
kernel void q4_silu_scale_main(device const float* x [[buffer(0)]],
                                device float* y [[buffer(1)]],
                                device const uchar* pbuf [[buffer(2)]],
                                uint idx [[thread_position_in_grid]]) {
    const uint n = hc_u32(pbuf, 0);
    const float scale = hc_f32(pbuf, 4);
    if (idx >= n) {
        return;
    }
    const float v = x[idx] * scale;
    y[idx] = v / (1.0f + metal::exp(-v));
}

// ---- ple_gate：signed-sqrt 门 ----
kernel void q4_ple_gate_main(device const float* key_norm [[buffer(0)]],
                              device const float* query_norm [[buffer(1)]],
                              device float* gate [[buffer(2)]],
                              device const uchar* pbuf [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    const uint n_embd = hc_u32(pbuf, 0);
    const uint hc = hc_u32(pbuf, 4);
    const uint tokens = hc_u32(pbuf, 8);
    const float inv_sqrt = hc_f32(pbuf, 12);
    const uint total = tokens * hc;
    if (idx >= total) {
        return;
    }
    const uint t = idx / hc;
    const uint c = idx % hc;
    const ulong base = (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    float acc = 0.0f;
    for (uint d = 0; d < n_embd; ++d) {
        acc += key_norm[base + d] * query_norm[base + d];
    }
    const float s = acc * inv_sqrt;
    const float a = metal::fabs(s);
    const float mag = metal::sqrt(a < 1e-6f ? 1e-6f : a);
    const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    gate[idx] = hc_sigmoid(sgn * mag);
}

// ---- ple_gated：gated[t,c,e] = value[t,e] * gate[t,c] ----
kernel void q4_ple_gated_main(device const float* value [[buffer(0)]],
                               device const float* gate [[buffer(1)]],
                               device float* gated [[buffer(2)]],
                               device const uchar* pbuf [[buffer(3)]],
                               uint idx [[thread_position_in_grid]]) {
    const uint n_embd = hc_u32(pbuf, 0);
    const uint hc = hc_u32(pbuf, 4);
    const uint tokens = hc_u32(pbuf, 8);
    const ulong total = ulong(tokens) * ulong(hc) * ulong(n_embd);
    if (ulong(idx) >= total) {
        return;
    }
    const uint e = idx % n_embd;
    const uint c = (idx / n_embd) % hc;
    const uint t = idx / (n_embd * hc);
    gated[idx] = value[ulong(t) * n_embd + e] * gate[ulong(t) * hc + c];
}

// ---- ple_conv：depthwise 因果膨胀卷积 + silu ----
kernel void q4_ple_conv_main(device const float* x [[buffer(0)]],
                              device const float* hist [[buffer(1)]],
                              device const uchar* kern [[buffer(2)]],
                              device float* out [[buffer(3)]],
                              device const uchar* pbuf [[buffer(4)]],
                              uint idx [[thread_position_in_grid]]) {
    const uint channels = hc_u32(pbuf, 0);
    const uint tokens = hc_u32(pbuf, 4);
    const uint kernel_size = hc_u32(pbuf, 8);
    const uint dilation = hc_u32(pbuf, 12);
    const uint hist_len = hc_u32(pbuf, 16);
    const uint is_bf16 = hc_u32(pbuf, 20);
    const ulong total = ulong(tokens) * ulong(channels);
    if (ulong(idx) >= total) {
        return;
    }
    const uint t = idx / channels;
    const uint ch = idx % channels;
    float acc = 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        const uint p = t + k * dilation;
        const ulong pch = ulong(p) * ulong(channels) + ulong(ch);
        const ulong xch = ulong(p - hist_len) * ulong(channels) + ulong(ch);
        const float xv = p < hist_len ? hist[pch] : x[xch];
        const uint byteOff = is_bf16 ? (ch * kernel_size + k) * 2u : (ch * kernel_size + k) * 4u;
        const float kv = is_bf16 ? hc_bf16(kern, byteOff) : hc_f32(kern, byteOff);
        acc += xv * kv;
    }
    out[idx] = acc / (1.0f + metal::exp(-acc));
}

// ---- ple_conv_history：new_hist[j] = padded[tokens + j] ----
kernel void q4_ple_conv_history_main(device const float* hist [[buffer(0)]],
                                      device const float* x [[buffer(1)]],
                                      device float* new_hist [[buffer(2)]],
                                      device const uchar* pbuf [[buffer(3)]],
                                      uint idx [[thread_position_in_grid]]) {
    const uint channels = hc_u32(pbuf, 0);
    const uint tokens = hc_u32(pbuf, 4);
    const uint hist_len = hc_u32(pbuf, 8);
    const ulong total = ulong(hist_len) * ulong(channels);
    if (ulong(idx) >= total) {
        return;
    }
    const uint j = idx / channels;
    const uint ch = idx % channels;
    const uint p = tokens + j;
    new_hist[idx] = p < hist_len ? hist[ulong(p) * channels + ch]
                                 : x[ulong(p - hist_len) * channels + ch];
}

// ---- ple_add3：out = hidden + (gated + conv_out) ----
kernel void q4_ple_add3_main(device const float* hidden [[buffer(0)]],
                              device const float* gated [[buffer(1)]],
                              device const float* conv_out [[buffer(2)]],
                              device float* out [[buffer(3)]],
                              device const uchar* pbuf [[buffer(4)]],
                              uint idx [[thread_position_in_grid]]) {
    const uint n = hc_u32(pbuf, 0);
    if (idx >= n) {
        return;
    }
    out[idx] = hidden[idx] + (gated[idx] + conv_out[idx]);
}
)METAL";

Status invalidArg(std::string_view task, std::string message) {
    Status st;
    st.code = Status::Code::InvalidArgument;
    st.stage = "queue";
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

KernelArgDesc bufArg(BufferId id, Access access) {
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

struct ParamBlock {
    unsigned char bytes[32] = {0};
    std::size_t len = 0;
};

void putU32(ParamBlock* block, std::uint32_t value) {
    const std::size_t off = block->len;
    block->bytes[off] = static_cast<unsigned char>(value & 0xFFu);
    block->bytes[off + 1] = static_cast<unsigned char>((value >> 8) & 0xFFu);
    block->bytes[off + 2] = static_cast<unsigned char>((value >> 16) & 0xFFu);
    block->bytes[off + 3] = static_cast<unsigned char>((value >> 24) & 0xFFu);
    block->len += 4;
}

void putF32(ParamBlock* block, float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    putU32(block, bits);
}

Dispatch groupsDispatch(std::uint64_t totalGroups, std::uint32_t threads) {
    Dispatch dispatch;
    const std::uint64_t groups = (totalGroups + threads - 1) / threads;
    dispatch.groupsPerGrid[0] = static_cast<std::uint32_t>(groups);
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = threads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

Dispatch normDispatch() {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = 256;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

Dispatch rowGroupDispatch(std::uint32_t rows) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = rows;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = 256;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

Status submitAndWait(PipelineCache& cache, QueueSet& queues, const char* kernelName,
                     std::vector<KernelArgDesc> args, const ParamBlock& block,
                     const Dispatch& dispatch, std::string_view task) {
    Kernel kernel;
    Status st = cache.get(kHcMsl, kernelName, CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    KernelArgDesc param;
    param.kind = KernelArgDesc::Kind::ConstBytes;
    param.buffer = 0;
    param.access = Access::Read;
    param.bytes = block.bytes;
    param.byteLen = static_cast<Bytes>(block.len);
    args.push_back(param);

    BatchId batch = 0;
    st = queues.submit(1, args, kernel, dispatch, batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    BatchInfo info;
    st = queues.wait(batch, kQwen4expHcWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

}  // namespace

Status rmsnorm_long(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y, BufferId w,
                    std::uint32_t n, float eps, std::string_view task) {
    if (n == 0) {
        return invalidArg(task, "rmsnorm_long: n must be >= 1");
    }
    if (n > kRmsnormLongMaxN) {
        return invalidArg(task, "rmsnorm_long: n must be <= 8192");
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return invalidArg(task, "rmsnorm_long: eps must be a finite positive number");
    }
    if (x == y || x == w || y == w) {
        return invalidArg(task, "rmsnorm_long: x, y and w must be three distinct buffers");
    }
    ParamBlock block;
    putU32(&block, n);
    putF32(&block, eps);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(x, Access::Read));
    args.push_back(bufArg(y, Access::ReadWrite));
    args.push_back(bufArg(w, Access::Read));
    return submitAndWait(cache, queues, "q4_rmsnorm_long_main", std::move(args), block,
                         normDispatch(), task);
}

Status grouped_rmsnorm(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
                       BufferId w, std::uint32_t n, std::uint32_t hc, std::uint32_t rows,
                       float eps, std::string_view task) {
    if (n == 0) {
        return invalidArg(task, "grouped_rmsnorm: n must be >= 1");
    }
    if (n > kRmsnormLongMaxN) {
        return invalidArg(task, "grouped_rmsnorm: n must be <= 8192");
    }
    if (hc == 0) {
        return invalidArg(task, "grouped_rmsnorm: hc must be >= 1");
    }
    if (rows == 0) {
        return invalidArg(task, "grouped_rmsnorm: rows must be >= 1");
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return invalidArg(task, "grouped_rmsnorm: eps must be a finite positive number");
    }
    if (x == y || x == w || y == w) {
        return invalidArg(task, "grouped_rmsnorm: x, y and w must be three distinct buffers");
    }
    ParamBlock block;
    putU32(&block, n);
    putU32(&block, hc);
    putF32(&block, eps);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(x, Access::Read));
    args.push_back(bufArg(y, Access::ReadWrite));
    args.push_back(bufArg(w, Access::Read));
    return submitAndWait(cache, queues, "q4_grouped_rmsnorm_main", std::move(args), block,
                         rowGroupDispatch(rows), task);
}

Status hc_gate_mean(PipelineCache& cache, QueueSet& queues, BufferId xn, BufferId gate,
                    BufferId mixed, std::uint32_t n_embd, std::uint32_t hc, std::uint32_t tokens,
                    std::string_view task) {
    if (n_embd == 0) {
        return invalidArg(task, "hc_gate_mean: n_embd must be >= 1");
    }
    if (hc < 2) {
        return invalidArg(task, "hc_gate_mean: hc must be >= 2 (source requires hc > 1)");
    }
    if (tokens == 0) {
        return invalidArg(task, "hc_gate_mean: tokens must be >= 1");
    }
    if (xn == gate || xn == mixed || gate == mixed) {
        return invalidArg(task, "hc_gate_mean: xn, gate and mixed must be three distinct buffers");
    }
    const std::uint64_t total = static_cast<std::uint64_t>(tokens) * n_embd;
    if (total > 0xFFFFFFFFull) {
        return invalidArg(task, "hc_gate_mean: tokens*n_embd exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, n_embd);
    putU32(&block, hc);
    putU32(&block, tokens);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(xn, Access::Read));
    args.push_back(bufArg(gate, Access::Read));
    args.push_back(bufArg(mixed, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_hc_gate_mean_main", std::move(args), block,
                         groupsDispatch(total, 256), task);
}

Status hc_combine(PipelineCache& cache, QueueSet& queues, BufferId residual, BufferId block_out,
                  BufferId inject, BufferId cur, std::uint32_t n_embd, std::uint32_t hc,
                  std::uint32_t tokens, std::string_view task) {
    if (n_embd == 0) {
        return invalidArg(task, "hc_combine: n_embd must be >= 1");
    }
    if (hc < 2) {
        return invalidArg(task, "hc_combine: hc must be >= 2 (source requires hc > 1)");
    }
    if (tokens == 0) {
        return invalidArg(task, "hc_combine: tokens must be >= 1");
    }
    if (residual == block_out || residual == inject || residual == cur || block_out == inject ||
        block_out == cur || inject == cur) {
        return invalidArg(task,
                          "hc_combine: residual, block_out, inject and cur must be four distinct buffers");
    }
    const std::uint64_t total =
        static_cast<std::uint64_t>(tokens) * hc * static_cast<std::uint64_t>(n_embd);
    if (total > 0xFFFFFFFFull) {
        return invalidArg(task, "hc_combine: tokens*hc*n_embd exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, n_embd);
    putU32(&block, hc);
    putU32(&block, tokens);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(residual, Access::Read));
    args.push_back(bufArg(block_out, Access::Read));
    args.push_back(bufArg(inject, Access::Read));
    args.push_back(bufArg(cur, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_hc_combine_main", std::move(args), block,
                         groupsDispatch(total, 256), task);
}

Status silu_scale(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
                  std::uint32_t n, float scale, std::string_view task) {
    if (n == 0) {
        return invalidArg(task, "silu_scale: n must be >= 1");
    }
    if (!std::isfinite(scale)) {
        return invalidArg(task, "silu_scale: scale must be finite");
    }
    if (x == y) {
        return invalidArg(task, "silu_scale: x and y must be two distinct buffers");
    }
    ParamBlock block;
    putU32(&block, n);
    putF32(&block, scale);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(x, Access::Read));
    args.push_back(bufArg(y, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_silu_scale_main", std::move(args), block,
                         groupsDispatch(n, 256), task);
}

Status ple_gate(PipelineCache& cache, QueueSet& queues, BufferId key_norm, BufferId query_norm,
                BufferId gate, std::uint32_t n_embd, std::uint32_t hc, std::uint32_t tokens,
                std::string_view task) {
    if (n_embd == 0 || n_embd > kRmsnormLongMaxN) {
        return invalidArg(task, "ple_gate: n_embd must be in [1, 8192]");
    }
    if (hc == 0) {
        return invalidArg(task, "ple_gate: hc must be >= 1");
    }
    if (tokens == 0) {
        return invalidArg(task, "ple_gate: tokens must be >= 1");
    }
    if (key_norm == query_norm || key_norm == gate || query_norm == gate) {
        return invalidArg(task, "ple_gate: key_norm, query_norm and gate must be distinct buffers");
    }
    const std::uint64_t total = static_cast<std::uint64_t>(tokens) * hc;
    if (total > 0xFFFFFFFFull) {
        return invalidArg(task, "ple_gate: tokens*hc exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, n_embd);
    putU32(&block, hc);
    putU32(&block, tokens);
    putF32(&block, static_cast<float>(1.0 / std::sqrt(static_cast<double>(n_embd))));
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(key_norm, Access::Read));
    args.push_back(bufArg(query_norm, Access::Read));
    args.push_back(bufArg(gate, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_ple_gate_main", std::move(args), block,
                         groupsDispatch(total, 256), task);
}

Status ple_gated(PipelineCache& cache, QueueSet& queues, BufferId value, BufferId gate,
                 BufferId gated, std::uint32_t n_embd, std::uint32_t hc, std::uint32_t tokens,
                 std::string_view task) {
    if (n_embd == 0) {
        return invalidArg(task, "ple_gated: n_embd must be >= 1");
    }
    if (hc == 0) {
        return invalidArg(task, "ple_gated: hc must be >= 1");
    }
    if (tokens == 0) {
        return invalidArg(task, "ple_gated: tokens must be >= 1");
    }
    if (value == gate || value == gated || gate == gated) {
        return invalidArg(task, "ple_gated: value, gate and gated must be three distinct buffers");
    }
    const std::uint64_t total =
        static_cast<std::uint64_t>(tokens) * hc * static_cast<std::uint64_t>(n_embd);
    if (total > 0xFFFFFFFFull) {
        return invalidArg(task, "ple_gated: tokens*hc*n_embd exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, n_embd);
    putU32(&block, hc);
    putU32(&block, tokens);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(value, Access::Read));
    args.push_back(bufArg(gate, Access::Read));
    args.push_back(bufArg(gated, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_ple_gated_main", std::move(args), block,
                         groupsDispatch(total, 256), task);
}

Status ple_conv(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId hist, BufferId kernel,
                BufferId out, std::uint32_t channels, std::uint32_t tokens,
                std::uint32_t kernel_size, std::uint32_t dilation, bool kernel_is_bf16,
                std::string_view task) {
    if (channels == 0) {
        return invalidArg(task, "ple_conv: channels must be >= 1");
    }
    if (tokens == 0) {
        return invalidArg(task, "ple_conv: tokens must be >= 1");
    }
    if (kernel_size == 0) {
        return invalidArg(task, "ple_conv: kernel_size must be >= 1");
    }
    if (dilation == 0) {
        return invalidArg(task, "ple_conv: dilation must be >= 1");
    }
    const std::uint64_t hist_len64 =
        static_cast<std::uint64_t>(kernel_size - 1) * static_cast<std::uint64_t>(dilation);
    if (hist_len64 > 0xFFFFFFFFull) {
        return invalidArg(task, "ple_conv: (kernel_size-1)*dilation exceeds uint32 range");
    }
    if (x == hist || x == kernel || x == out || hist == kernel || hist == out || kernel == out) {
        return invalidArg(task, "ple_conv: x, hist, kernel and out must be four distinct buffers");
    }
    const std::uint64_t total = static_cast<std::uint64_t>(tokens) * channels;
    if (total > 0xFFFFFFFFull) {
        return invalidArg(task, "ple_conv: tokens*channels exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, channels);
    putU32(&block, tokens);
    putU32(&block, kernel_size);
    putU32(&block, dilation);
    putU32(&block, static_cast<std::uint32_t>(hist_len64));
    putU32(&block, kernel_is_bf16 ? 1u : 0u);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(x, Access::Read));
    args.push_back(bufArg(hist, Access::Read));
    args.push_back(bufArg(kernel, Access::Read));
    args.push_back(bufArg(out, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_ple_conv_main", std::move(args), block,
                         groupsDispatch(total, 256), task);
}

Status ple_conv_history(PipelineCache& cache, QueueSet& queues, BufferId hist, BufferId x,
                        BufferId new_hist, std::uint32_t channels, std::uint32_t tokens,
                        std::uint32_t hist_len, std::string_view task) {
    if (channels == 0) {
        return invalidArg(task, "ple_conv_history: channels must be >= 1");
    }
    if (tokens == 0) {
        return invalidArg(task, "ple_conv_history: tokens must be >= 1");
    }
    if (hist_len == 0) {
        return invalidArg(task, "ple_conv_history: hist_len must be >= 1");
    }
    if (hist == x || hist == new_hist || x == new_hist) {
        return invalidArg(task, "ple_conv_history: hist, x and new_hist must be three distinct buffers");
    }
    const std::uint64_t total = static_cast<std::uint64_t>(hist_len) * channels;
    if (total > 0xFFFFFFFFull) {
        return invalidArg(task, "ple_conv_history: hist_len*channels exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, channels);
    putU32(&block, tokens);
    putU32(&block, hist_len);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(hist, Access::Read));
    args.push_back(bufArg(x, Access::Read));
    args.push_back(bufArg(new_hist, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_ple_conv_history_main", std::move(args), block,
                         groupsDispatch(total, 256), task);
}

Status ple_add3(PipelineCache& cache, QueueSet& queues, BufferId hidden, BufferId gated,
                BufferId conv_out, BufferId out, std::uint32_t n_total,
                std::string_view task) {
    if (n_total == 0) {
        return invalidArg(task, "ple_add3: n_total must be >= 1");
    }
    if (hidden == gated || hidden == conv_out || hidden == out || gated == conv_out ||
        gated == out || conv_out == out) {
        return invalidArg(task, "ple_add3: hidden, gated, conv_out and out must be four distinct buffers");
    }
    ParamBlock block;
    putU32(&block, n_total);
    putU32(&block, 0);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(hidden, Access::Read));
    args.push_back(bufArg(gated, Access::Read));
    args.push_back(bufArg(conv_out, Access::Read));
    args.push_back(bufArg(out, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_ple_add3_main", std::move(args), block,
                         groupsDispatch(n_total, 256), task);
}

}  // namespace rt
