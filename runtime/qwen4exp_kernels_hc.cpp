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
#include "deferred_batch.hpp"

#include <algorithm>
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

// ---- H03 ① hc_split_silu：融合 gemm 输出 [T, hc_lr+hc] 按行段拆成
// lo_act[t, r] = silu(fused[t, r] * scale)（r < hc_lr）与
// inject[t, j] = fused[t, hc_lr + j]（后 hc 列，不缩放，分段语义硬约束）。
kernel void q4_hc_split_silu_main(device const float* fused [[buffer(0)]],
                                   device float* lo_act [[buffer(1)]],
                                   device float* inject [[buffer(2)]],
                                   device const uchar* pbuf [[buffer(3)]],
                                   uint idx [[thread_position_in_grid]]) {
    const uint hc_lr = hc_u32(pbuf, 0);
    const uint hc = hc_u32(pbuf, 4);
    const uint tokens = hc_u32(pbuf, 8);
    const float scale = hc_f32(pbuf, 12);
    const ulong total_rows = ulong(hc_lr) + ulong(hc);
    const ulong total = ulong(tokens) * total_rows;
    if (ulong(idx) >= total) {
        return;
    }
    const ulong t = ulong(idx) / total_rows;
    const uint r = uint(ulong(idx) % total_rows);
    const float v0 = fused[idx];
    if (r < hc_lr) {
        const float v = v0 * scale;
        lo_act[t * ulong(hc_lr) + ulong(r)] = v / (1.0f + metal::exp(-v));
    } else {
        inject[t * ulong(hc) + ulong(r - hc_lr)] = v0;
    }
}

// ---- H03 ② hc_combine_norm：combine 与下一趟 grouped RMSNorm 合批 ----
// 每线程组一行 row = t*hc + c：
//   cur[row, e] = residual[row, e] + block_out[t, e] * w, w = 2*sigmoid(inject[t,c]/hc)
//   xn[row, e]  = cur[row, e] * scale_r * gamma[c, e]（归约序与 grouped_rmsnorm 同）
kernel void q4_hc_combine_norm_main(device const float* residual [[buffer(0)]],
                                     device const float* block_out [[buffer(1)]],
                                     device const float* inject [[buffer(2)]],
                                     device const float* gamma [[buffer(3)]],
                                     device float* cur [[buffer(4)]],
                                     device float* xn [[buffer(5)]],
                                     device const uchar* pbuf [[buffer(6)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const uint n = hc_u32(pbuf, 0);
    const uint hc = hc_u32(pbuf, 4);
    const float eps = hc_f32(pbuf, 8);
    const uint rows = hc_u32(pbuf, 12);
    if (row >= rows) {
        return;
    }
    const uint t = row / hc;
    const uint c = row % hc;
    const float w = 2.0f * hc_sigmoid(inject[ulong(t) * ulong(hc) + ulong(c)] /
                                      static_cast<float>(hc));
    device const float* rr = residual + ulong(row) * ulong(n);
    device const float* bo = block_out + ulong(t) * ulong(n);
    device float* cr = cur + ulong(row) * ulong(n);
    device float* xr = xn + ulong(row) * ulong(n);
    device const float* gr = gamma + ulong(c) * ulong(n);
    threadgroup float partial[256];
    float acc = 0.0f;
    for (uint e = tid; e < n; e += 256) {
        const float v = rr[e] + bo[e] * w;
        cr[e] = v;
        acc += v * v;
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
    for (uint e = tid; e < n; e += 256) {
        xr[e] = cr[e] * scale * gr[e];
    }
}

// ---- H03 ③ hc_down_silu：down 投影 + silu(·*scale) 融合（门控激活并入 gemm 尾端）----
kernel void q4_hc_down_silu_f32_main(device const float* w [[buffer(0)]],
                                      device const float* x [[buffer(1)]],
                                      device float* y [[buffer(2)]],
                                      device const uchar* pbuf [[buffer(3)]],
                                      uint tid [[thread_position_in_grid]]) {
    const uint n = hc_u32(pbuf, 0);
    const uint rows = hc_u32(pbuf, 4);
    const uint tokens = hc_u32(pbuf, 8);
    const float scale = hc_f32(pbuf, 12);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    device const float* wrow = w + ulong(r) * ulong(n);
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        acc += wrow[i] * x[t * n + i];
    }
    const float v = acc * scale;
    y[t * rows + r] = v / (1.0f + metal::exp(-v));
}

static inline float hc_f16_to_f32(uint bits) {
    const uint sign = (bits >> 15) & 1u;
    const uint exponent = (bits >> 10) & 0x1Fu;
    const uint mantissa = bits & 0x3FFu;
    uint out;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            out = sign << 31;
        } else {
            uint m = mantissa;
            int e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            out = (sign << 31) | (uint(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exponent == 0x1Fu) {
        out = (sign << 31) | (0xFFu << 23) | (mantissa << 13);
    } else {
        out = (sign << 31) | ((exponent - 15u + 127u) << 23) | (mantissa << 13);
    }
    return as_type<float>(out);
}

kernel void q4_hc_down_silu_q8_0_main(device const uchar* w [[buffer(0)]],
                                       device const float* x [[buffer(1)]],
                                       device float* y [[buffer(2)]],
                                       device const uchar* pbuf [[buffer(3)]],
                                       uint tid [[thread_position_in_grid]]) {
    const uint n = hc_u32(pbuf, 0);
    const uint rows = hc_u32(pbuf, 4);
    const uint tokens = hc_u32(pbuf, 8);
    const float scale = hc_f32(pbuf, 12);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    const uint blocks = (n + 31u) / 32u;
    const uint stride = blocks * 34u;
    device const uchar* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 34u;
        const float d = hc_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
        const uint first = b * 32u;
        uint count = n - first;
        if (count > 32u) {
            count = 32u;
        }
        for (uint j = 0; j < count; ++j) {
            const uint raw = uint(block[2u + j]);
            const int q = int(raw & 0x7Fu) - int(raw & 0x80u);
            acc += (d * float(q)) * x[t * n + first + j];
        }
    }
    const float v = acc * scale;
    y[t * rows + r] = v / (1.0f + metal::exp(-v));
}

kernel void q4_hc_down_silu_bf16_main(device const uchar* w [[buffer(0)]],
                                        device const float* x [[buffer(1)]],
                                        device float* y [[buffer(2)]],
                                        device const uchar* pbuf [[buffer(3)]],
                                        uint tid [[thread_position_in_grid]]) {
    const uint n = hc_u32(pbuf, 0);
    const uint rows = hc_u32(pbuf, 4);
    const uint tokens = hc_u32(pbuf, 8);
    const float scale = hc_f32(pbuf, 12);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    device const uchar* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(n) * 2u;
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        const uint lo = uint(wrow[2u * i]);
        const uint hi = uint(wrow[2u * i + 1u]);
        const uint bits16 = lo | (hi << 8);
        acc += as_type<float>(bits16 << 16) * x[t * n + i];
    }
    const float v = acc * scale;
    y[t * rows + r] = v / (1.0f + metal::exp(-v));
}

// ---- H03 ⑤ 输出头 argmax 融合：每线程组 256 行，组内归约后写 (value,row) 部分量；
// 组间归约由主机侧对 ceil(rows/256) 个部分量做（值比较 + 并列取小行号）。
// NaN 处理与 CPU argmax 扫描等价：行 0 的 NaN 视为 +inf（结果为 0），其余位置视为 -inf。
kernel void q4_output_argmax_f32_main(device const float* w [[buffer(0)]],
                                       device const float* x [[buffer(1)]],
                                       device uint* out [[buffer(2)]],
                                       device const uchar* pbuf [[buffer(3)]],
                                       uint gid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const uint n = hc_u32(pbuf, 0);
    const uint rows = hc_u32(pbuf, 4);
    const uint r = gid * 256u + tid;
    threadgroup float tv[256];
    threadgroup uint ti[256];
    float acc = 0.0f;
    uint idx = 0xFFFFFFFFu;
    if (r < rows) {
        device const float* wrow = w + ulong(r) * ulong(n);
        for (uint i = 0; i < n; ++i) {
            acc += wrow[i] * x[i];
        }
        if (acc != acc) {
            acc = (r == 0) ? as_type<float>(0x7F800000u) : as_type<float>(0xFF800000u);
        }
        idx = r;
    } else {
        acc = as_type<float>(0xFF800000u);
    }
    tv[tid] = acc;
    ti[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float bv = tv[tid + stride];
            const uint bi = ti[tid + stride];
            if (bv > tv[tid] || (bv == tv[tid] && bi < ti[tid])) {
                tv[tid] = bv;
                ti[tid] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out[gid * 2u] = as_type<uint>(tv[0]);
        out[gid * 2u + 1u] = ti[0];
    }
}

kernel void q4_output_argmax_q8_0_main(device const uchar* w [[buffer(0)]],
                                        device const float* x [[buffer(1)]],
                                        device uint* out [[buffer(2)]],
                                        device const uchar* pbuf [[buffer(3)]],
                                        uint gid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint n = hc_u32(pbuf, 0);
    const uint rows = hc_u32(pbuf, 4);
    const uint r = gid * 256u + tid;
    threadgroup float tv[256];
    threadgroup uint ti[256];
    float acc = 0.0f;
    uint idx = 0xFFFFFFFFu;
    if (r < rows) {
        const uint blocks = (n + 31u) / 32u;
        const uint stride = blocks * 34u;
        device const uchar* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(stride);
        for (uint b = 0; b < blocks; ++b) {
            device const uchar* block = wrow + static_cast<size_t>(b) * 34u;
            const float d = hc_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
            const uint first = b * 32u;
            uint count = n - first;
            if (count > 32u) {
                count = 32u;
            }
            for (uint j = 0; j < count; ++j) {
                const uint raw = uint(block[2u + j]);
                const int q = int(raw & 0x7Fu) - int(raw & 0x80u);
                acc += (d * float(q)) * x[first + j];
            }
        }
        if (acc != acc) {
            acc = (r == 0) ? as_type<float>(0x7F800000u) : as_type<float>(0xFF800000u);
        }
        idx = r;
    } else {
        acc = as_type<float>(0xFF800000u);
    }
    tv[tid] = acc;
    ti[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float bv = tv[tid + stride];
            const uint bi = ti[tid + stride];
            if (bv > tv[tid] || (bv == tv[tid] && bi < ti[tid])) {
                tv[tid] = bv;
                ti[tid] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out[gid * 2u] = as_type<uint>(tv[0]);
        out[gid * 2u + 1u] = ti[0];
    }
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

Status hc_split_silu(PipelineCache& cache, QueueSet& queues, BufferId fused, BufferId lo_act,
                     BufferId inject, std::uint32_t hc_lr, std::uint32_t hc,
                     std::uint32_t tokens, float scale, std::string_view task) {
    if (hc_lr == 0) {
        return invalidArg(task, "hc_split_silu: hc_lr must be >= 1");
    }
    if (hc == 0) {
        return invalidArg(task, "hc_split_silu: hc must be >= 1");
    }
    if (tokens == 0) {
        return invalidArg(task, "hc_split_silu: tokens must be >= 1");
    }
    if (!std::isfinite(scale)) {
        return invalidArg(task, "hc_split_silu: scale must be finite");
    }
    if (fused == lo_act || fused == inject || lo_act == inject) {
        return invalidArg(task, "hc_split_silu: fused, lo_act and inject must be three distinct buffers");
    }
    const std::uint64_t total =
        static_cast<std::uint64_t>(tokens) *
        (static_cast<std::uint64_t>(hc_lr) + static_cast<std::uint64_t>(hc));
    if (total > 0xFFFFFFFFull) {
        return invalidArg(task, "hc_split_silu: tokens*(hc_lr+hc) exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, hc_lr);
    putU32(&block, hc);
    putU32(&block, tokens);
    putF32(&block, scale);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(fused, Access::Read));
    args.push_back(bufArg(lo_act, Access::ReadWrite));
    args.push_back(bufArg(inject, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_hc_split_silu_main", std::move(args), block,
                         groupsDispatch(total, 256), task);
}

Status hc_combine_norm(PipelineCache& cache, QueueSet& queues, BufferId residual,
                       BufferId block_out, BufferId inject, BufferId gamma, BufferId cur,
                       BufferId xn, std::uint32_t n_embd, std::uint32_t hc,
                       std::uint32_t tokens, float eps, std::string_view task) {
    if (n_embd == 0 || n_embd > kRmsnormLongMaxN) {
        return invalidArg(task, "hc_combine_norm: n_embd must be in [1, 8192]");
    }
    if (hc < 2) {
        return invalidArg(task, "hc_combine_norm: hc must be >= 2 (source requires hc > 1)");
    }
    if (tokens == 0) {
        return invalidArg(task, "hc_combine_norm: tokens must be >= 1");
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return invalidArg(task, "hc_combine_norm: eps must be a finite positive number");
    }
    BufferId bufs[6] = {residual, block_out, inject, gamma, cur, xn};
    for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
            if (bufs[i] == bufs[j]) {
                return invalidArg(task,
                                  "hc_combine_norm: residual, block_out, inject, gamma, cur and xn must be six distinct buffers");
            }
        }
    }
    const std::uint64_t rows = static_cast<std::uint64_t>(tokens) * hc;
    if (rows > 0xFFFFFFFFull || static_cast<std::uint64_t>(tokens) * hc * n_embd > 0xFFFFFFFFull) {
        return invalidArg(task, "hc_combine_norm: tokens*hc*n_embd exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, n_embd);
    putU32(&block, hc);
    putF32(&block, eps);
    putU32(&block, static_cast<std::uint32_t>(rows));
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(residual, Access::Read));
    args.push_back(bufArg(block_out, Access::Read));
    args.push_back(bufArg(inject, Access::Read));
    args.push_back(bufArg(gamma, Access::Read));
    args.push_back(bufArg(cur, Access::ReadWrite));
    args.push_back(bufArg(xn, Access::ReadWrite));
    return submitAndWait(cache, queues, "q4_hc_combine_norm_main", std::move(args), block,
                         rowGroupDispatch(static_cast<std::uint32_t>(rows)), task);
}

namespace {

// down + silu 两种权重格式共用的校验与派发。
Status hcDownSiluRun(PipelineCache& cache, QueueSet& queues, const char* kernelName,
                     BufferId w, BufferId x, BufferId y, std::uint32_t n, std::uint32_t rows,
                     std::uint32_t tokens, float scale, std::string_view task) {
    if (n == 0 || n > kRmsnormLongMaxN) {
        return invalidArg(task, "hc_down_silu: n must be in [1, 8192]");
    }
    if (rows == 0) {
        return invalidArg(task, "hc_down_silu: rows must be >= 1");
    }
    if (tokens == 0) {
        return invalidArg(task, "hc_down_silu: tokens must be >= 1");
    }
    if (!std::isfinite(scale)) {
        return invalidArg(task, "hc_down_silu: scale must be finite");
    }
    if (w == x || w == y || x == y) {
        return invalidArg(task, "hc_down_silu: w, x and y must be three distinct buffers");
    }
    const std::uint64_t total = static_cast<std::uint64_t>(tokens) * rows;
    if (total > 0xFFFFFFFFull) {
        return invalidArg(task, "hc_down_silu: tokens*rows exceeds uint32 index range");
    }
    ParamBlock block;
    putU32(&block, n);
    putU32(&block, rows);
    putU32(&block, tokens);
    putF32(&block, scale);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(w, Access::Read));
    args.push_back(bufArg(x, Access::Read));
    args.push_back(bufArg(y, Access::ReadWrite));
    return submitAndWait(cache, queues, kernelName, std::move(args), block,
                         groupsDispatch(total, 256), task);
}

Status outputArgmaxRun(PipelineCache& cache, QueueSet& queues, const char* kernelName,
                       BufferId w, BufferId x, BufferId partials, std::uint32_t n,
                       std::uint32_t rows, std::string_view task) {
    if (n == 0 || n > kRmsnormLongMaxN) {
        return invalidArg(task, "output_argmax: n must be in [1, 8192]");
    }
    if (rows == 0) {
        return invalidArg(task, "output_argmax: rows must be >= 1");
    }
    if (w == x || w == partials || x == partials) {
        return invalidArg(task, "output_argmax: w, x and partials must be three distinct buffers");
    }
    const std::uint64_t groups = (static_cast<std::uint64_t>(rows) + 255u) / 256u;
    if (groups > 0xFFFFFFull) {
        return invalidArg(task, "output_argmax: rows too large for group grid");
    }
    ParamBlock block;
    putU32(&block, n);
    putU32(&block, rows);
    std::vector<KernelArgDesc> args;
    args.push_back(bufArg(w, Access::Read));
    args.push_back(bufArg(x, Access::Read));
    args.push_back(bufArg(partials, Access::ReadWrite));
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = static_cast<std::uint32_t>(groups);
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = 256;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return submitAndWait(cache, queues, kernelName, std::move(args), block, dispatch, task);
}

}  // namespace

Status hc_down_silu_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                        BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                        float scale, std::string_view task) {
    return hcDownSiluRun(cache, queues, "q4_hc_down_silu_f32_main", w, x, y, n, rows, tokens,
                         scale, task);
}

Status hc_down_silu_q8_0(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                         BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                         float scale, std::string_view task) {
    return hcDownSiluRun(cache, queues, "q4_hc_down_silu_q8_0_main", w, x, y, n, rows, tokens,
                         scale, task);
}

Status hc_down_silu_bf16(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                         BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                         float scale, std::string_view task) {
    return hcDownSiluRun(cache, queues, "q4_hc_down_silu_bf16_main", w, x, y, n, rows, tokens,
                         scale, task);
}

Status output_argmax_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                         BufferId partials, std::uint32_t n, std::uint32_t rows,
                         std::string_view task) {
    return outputArgmaxRun(cache, queues, "q4_output_argmax_f32_main", w, x, partials, n, rows,
                           task);
}

Status output_argmax_q8_0(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                          BufferId partials, std::uint32_t n, std::uint32_t rows,
                          std::string_view task) {
    return outputArgmaxRun(cache, queues, "q4_output_argmax_q8_0_main", w, x, partials, n, rows,
                           task);
}

// ---------------------------------------------------------------------------
// H05 submit：批量 IMROPE 内核（独立 MSL 源码串，不改 kHcMsl —— 既有内核的
// 缓存键 / 行为不变）。算术与 E04 runtime/kernels.cpp 的 rope_imrope 逐语句相同：
//   base = head * head_dim（head = tid.y）；head 内 stride = min(256, head_dim)；
//   theta = static_cast<float>(pos) * freq；c/s = cos/sin(theta)；
//   y[i] = x0·c − x1·s，y[i+n_pairs] = x0·s + x1·c；i ≥ n_dims_rot 原样拷贝。
// 唯一差别：位置来自 params 的 pos0 + (head / n_heads_per_row) · pos_step
// （四轴同值，等价于 rt::rope 的 pos 四项全等）；参数块布局：
//   [0] n_dims_rot  [4] head_dim  [8] n_heads_per_row  [12] pos0  [16] pos_step
//   [20] head_base（本次 dispatch 的全局头起点）  [24..] freq[n_pairs]（f32 小端）
// 大 prefill（n_rows·n_heads_per_row > 65535＝Apple GPU grid 每维上限）时按头
// 切块：每块 ≤ kH05RopeMaxGridY 个头、head = tid.y + head_base，全部块编进同一个
// submitBatch（一次 wait；批内块间 buffer 屏障，写区间互不相交）。逐位结果与
// 不切块/逐 row rt::rope 相同。
// ---------------------------------------------------------------------------
namespace {

constexpr const char* kH05RopeBatchMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint h05_rope_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void q4_rope_batch_main(device const float* x [[buffer(0)]],
                               device float* y [[buffer(1)]],
                               device const uchar* pbuf [[buffer(2)]],
                               uint3 tid [[thread_position_in_grid]]) {
    const uint n_dims_rot = h05_rope_load_u32(pbuf, 0);
    const uint head_dim = h05_rope_load_u32(pbuf, 4);
    const uint n_heads_per_row = h05_rope_load_u32(pbuf, 8);
    const uint pos0 = h05_rope_load_u32(pbuf, 12);
    const uint pos_step = h05_rope_load_u32(pbuf, 16);
    const uint head_base = h05_rope_load_u32(pbuf, 20);
    const uint n_pairs = n_dims_rot / 2u;
    const uint head = tid.y + head_base;
    const uint stride = head_dim < 256u ? head_dim : 256u;
    const uint base = head * head_dim;
    const uint row = head / n_heads_per_row;
    const uint pos = pos0 + row * pos_step;
    for (uint i = tid.x; i < head_dim; i += stride) {
        if (i < n_pairs) {
            const float x0 = x[base + i];
            const float x1 = x[base + i + n_pairs];
            const float freq = as_type<float>(h05_rope_load_u32(pbuf, 24u + 4u * i));
            const float theta = static_cast<float>(pos) * freq;
            const float c = metal::cos(theta);
            const float s = metal::sin(theta);
            y[base + i] = x0 * c - x1 * s;
            y[base + i + n_pairs] = x0 * s + x1 * c;
        } else if (i >= n_dims_rot) {
            y[base + i] = x[base + i];
        }
    }
}
)METAL";

constexpr std::uint32_t kH05RopeMaxPos = 1u << 24;
constexpr std::uint32_t kH05RopeMaxPairs = 128;
// Apple GPU 的 grid 每个维度上限 65535（关态 rt::rope 每次 ≤8 头一片所以碰不到；
// 开态一次覆盖 tokens×n_heads 个头，大 prefill 必须切块）。
constexpr std::uint32_t kH05RopeMaxGridY = 65535;

void h05StoreU32(unsigned char* dst, std::size_t off, std::uint32_t v) {
    dst[off] = static_cast<unsigned char>(v & 0xFFu);
    dst[off + 1] = static_cast<unsigned char>((v >> 8) & 0xFFu);
    dst[off + 2] = static_cast<unsigned char>((v >> 16) & 0xFFu);
    dst[off + 3] = static_cast<unsigned char>((v >> 24) & 0xFFu);
}

}  // namespace

Status rope_batch(PipelineCache& cache, QueueSet& queues, BufferId x, BufferId y,
                  const RopeBatchParams& p, std::uint32_t n_rows, std::string_view task) {
    if (n_rows == 0) {
        return invalidArg(task, "rope_batch: n_rows must be >= 1");
    }
    if (p.n_heads_per_row == 0) {
        return invalidArg(task, "rope_batch: n_heads_per_row must be >= 1");
    }
    if (p.head_dim == 0 || p.head_dim > 256) {
        return invalidArg(task, "rope_batch: head_dim must be in [1, 256]");
    }
    if (p.n_dims_rot < 2) {
        return invalidArg(task, "rope_batch: n_dims_rot must be >= 2");
    }
    if (p.n_dims_rot > p.head_dim) {
        return invalidArg(task, "rope_batch: n_dims_rot must be <= head_dim");
    }
    if ((p.n_dims_rot % 2u) != 0u) {
        return invalidArg(task, "rope_batch: n_dims_rot must be even");
    }
    const std::uint32_t n_pairs = p.n_dims_rot / 2u;
    const std::uint64_t section_sum = static_cast<std::uint64_t>(p.sections[0]) +
                                      static_cast<std::uint64_t>(p.sections[1]) +
                                      static_cast<std::uint64_t>(p.sections[2]) +
                                      static_cast<std::uint64_t>(p.sections[3]);
    if (section_sum != static_cast<std::uint64_t>(n_pairs)) {
        return invalidArg(task, "rope_batch: sections sum must equal n_dims_rot / 2");
    }
    if (!std::isfinite(p.freq_base) || p.freq_base <= 0.0) {
        return invalidArg(task, "rope_batch: freq_base must be a finite positive number");
    }
    if (p.pos0 > kH05RopeMaxPos) {
        return invalidArg(task, "rope_batch: pos0 must be <= 2^24");
    }
    const std::uint64_t posMax = static_cast<std::uint64_t>(p.pos0) +
                                 static_cast<std::uint64_t>(n_rows - 1u) * p.pos_step;
    if (posMax > kH05RopeMaxPos) {
        return invalidArg(task, "rope_batch: pos0 + (n_rows-1)*pos_step must be <= 2^24");
    }
    if (x == y) {
        return invalidArg(task, "rope_batch: x and y must be two distinct buffers");
    }
    const std::uint64_t totalHeads = static_cast<std::uint64_t>(n_rows) * p.n_heads_per_row;
    if (totalHeads > 0xFFFFFFFFull) {
        return invalidArg(task, "rope_batch: n_rows * n_heads_per_row exceeds uint32");
    }

    // 频率：与 rt::rope（runtime/kernels.cpp）同一算法 —— exponent = -2j/n_dims_rot，
    // f64 pow 后舍入到 float32。
    float freq[kH05RopeMaxPairs];
    for (std::uint32_t j = 0; j < n_pairs; ++j) {
        const double exponent =
            -2.0 * static_cast<double>(j) / static_cast<double>(p.n_dims_rot);
        freq[j] = static_cast<float>(std::pow(p.freq_base, exponent));
    }
    Kernel kernel;
    Status st = cache.get(kH05RopeBatchMsl, "q4_rope_batch_main", CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    // 按头切块（每块 ≤ 65535 个头 = grid.y 上限），全部块编进同一个 submitBatch：
    // 一次 commit、一次 wait（典型 T≤4096 时就是 1 块 1 条命令）。
    const std::uint64_t chunkCount =
        (totalHeads + kH05RopeMaxGridY - 1u) / kH05RopeMaxGridY;
    std::vector<BatchCommand> commands;
    commands.reserve(static_cast<std::size_t>(chunkCount));
    for (std::uint64_t headBase = 0; headBase < totalHeads; headBase += kH05RopeMaxGridY) {
        const std::uint32_t chunk = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(kH05RopeMaxGridY, totalHeads - headBase));
        unsigned char bytes[24 + 4 * kH05RopeMaxPairs];
        h05StoreU32(bytes, 0, p.n_dims_rot);
        h05StoreU32(bytes, 4, p.head_dim);
        h05StoreU32(bytes, 8, p.n_heads_per_row);
        h05StoreU32(bytes, 12, p.pos0);
        h05StoreU32(bytes, 16, p.pos_step);
        h05StoreU32(bytes, 20, static_cast<std::uint32_t>(headBase));
        for (std::uint32_t j = 0; j < n_pairs; ++j) {
            std::memcpy(bytes + 24 + 4 * j, &freq[j], sizeof(freq[j]));
        }
        const std::size_t paramLen = 24 + 4 * static_cast<std::size_t>(n_pairs);
        KernelArgDesc param;
        param.kind = KernelArgDesc::Kind::ConstBytes;
        param.buffer = 0;
        param.access = Access::Read;
        param.bytes = nullptr;  // 批量路径不读该指针：字节在 constBytes 里
        param.byteLen = static_cast<Bytes>(paramLen);
        BatchCommand cmd;
        cmd.kernel = kernel;
        cmd.args.push_back(bufArg(x, Access::Read));
        cmd.args.push_back(bufArg(y, Access::ReadWrite));
        cmd.args.push_back(param);
        cmd.constBytes.assign(bytes, bytes + paramLen);
        cmd.dispatch.groupsPerGrid[0] = 1;
        cmd.dispatch.groupsPerGrid[1] = chunk;
        cmd.dispatch.groupsPerGrid[2] = 1;
        cmd.dispatch.threadsPerGroup[0] = p.head_dim < 256u ? p.head_dim : 256u;
        cmd.dispatch.threadsPerGroup[1] = 1;
        cmd.dispatch.threadsPerGroup[2] = 1;
        commands.push_back(std::move(cmd));
    }

    if (deferred::appendCommands(commands)) {
        return ok();
    }
    BatchId batch = 0;
    st = queues.submitBatch(1, commands, batch, task);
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

}  // namespace rt
