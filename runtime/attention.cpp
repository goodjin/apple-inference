// runtime/attention.cpp —— F04 因果注意力产品入口的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§6.1–§6.3、§9.1。
//
// 两个 MSL 内核（运行时编译，走 rt::PipelineCache）：
//   - attention_prefill_main：grid = {seq_len, n_heads, 1}、threads = {head_dim,1,1}；
//     每组 (t, h) 的线程 d 负责输出 out[t, h, d]。h < n_kv_heads 的组顺带把
//     k/v[t, h, :] 追加进 kv_state[pos_start+t]（每个 (t, kvh, d) 只写一次）。
//     注意力读 p < pos_start 的 K/V 来自 kv_state、p ≥ pos_start 来自入参 k/v，
//     与本 dispatch 的写入区段不重叠（无数据竞争）。
//   - attention_decode_main：grid = {1, n_heads, 1}、threads = {head_dim,1,1}；
//     只读 kv_state[0..pos]。
//
// 在线 softmax（FlashAttention 风格）：按 p 递增，维护 m（当前最大分数）、l
// （exp 和）、acc（加权 V 累加）；新最大值时用 alpha = exp(m_old − m_new)
// 重标定 acc 与 l，再加入当前项。首个位置 p=0 直接初始化（m=s0、l=1、
// acc=v0），不经过 −INF。每个线程自己算完整点积（head_dim 项顺序累加），
// 同一组内各线程的 m/l/分支完全相同，不需要 threadgroup 归约或屏障；无
// simd_sum，归约顺序固定，逐位可复现。exp 用 metal::exp（fastMath 关闭）。
//
// 参数块（28 字节，全部按字节小端读出，与 E04 同惯例）：
//   offset 0  n_heads   u32
//   offset 4  n_kv_heads u32
//   offset 8  head_dim  u32
//   offset 12 max_ctx   u32
//   offset 16 pos_start u32（decode：pos）
//   offset 20 seq_len   u32（decode：1）
//   offset 24 scale     f32 位模式
//
// 入口内部顺序（与 E04 一致）：提交前校验（InvalidArgument(stage=queue)）→
// cache.get（源码在前）→ 栈上拼参数块 → 构造 args（顺序 = buffer 索引顺序）
// → submit → wait → 收尾（forget）。
#include "attention.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rt {
namespace {

constexpr std::uint32_t kAttentionMaxHeads = 1024;
constexpr std::uint32_t kAttentionMaxHeadDim = 256;
constexpr std::uint32_t kAttentionMaxCtx = 1u << 24;
constexpr std::uint64_t kMaxUintIndex = 0xFFFFFFFFull;

// ---- MSL 源码（运行时编译；不用编译期宏，宏会进缓存键） ----

constexpr const char* kAttentionPrefillMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块逐字节小端读出（offset 0..27，见 attention.cpp 文件头）。
uint f04_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void attention_prefill_main(device const float* q [[buffer(0)]],
                                   device const float* k [[buffer(1)]],
                                   device const float* v [[buffer(2)]],
                                   device float* kv [[buffer(3)]],
                                   device float* out [[buffer(4)]],
                                   device const uchar* pbuf [[buffer(5)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint3 tpos [[thread_position_in_threadgroup]]) {
    const uint n_heads = f04_load_u32(pbuf, 0);
    const uint n_kv_heads = f04_load_u32(pbuf, 4);
    const uint head_dim = f04_load_u32(pbuf, 8);
    const uint max_ctx = f04_load_u32(pbuf, 12);
    const uint pos_start = f04_load_u32(pbuf, 16);
    const uint seq_len = f04_load_u32(pbuf, 20);
    const float scale = as_type<float>(f04_load_u32(pbuf, 24));

    const uint t = tgid.x;
    const uint h = tgid.y;
    const uint d = tpos.x;
    if (t >= seq_len || h >= n_heads || d >= head_dim) {
        return;
    }

    // 追加本块 K/V：每个 (t, kv_head, d) 只由 h == kv_head 的组写一次。
    if (h < n_kv_heads) {
        const uint src = (t * n_kv_heads + h) * head_dim + d;
        const uint dst_k = (h * max_ctx + (pos_start + t)) * head_dim + d;
        const uint dst_v = ((n_kv_heads + h) * max_ctx + (pos_start + t)) * head_dim + d;
        kv[dst_k] = k[src];
        kv[dst_v] = v[src];
    }

    const uint group = n_heads / n_kv_heads;
    const uint kvh = h / group;
    const uint q_base = (t * n_heads + h) * head_dim;
    const uint last = pos_start + t;

    float acc = 0.0f;
    float m = 0.0f;
    float l = 0.0f;
    for (uint p = 0; p <= last; ++p) {
        // 点积按 dd 递增顺序累加（固定顺序，逐位可复现）。
        float dot = 0.0f;
        if (p < pos_start) {
            const uint k_base = (kvh * max_ctx + p) * head_dim;
            for (uint dd = 0; dd < head_dim; ++dd) {
                dot += q[q_base + dd] * kv[k_base + dd];
            }
        } else {
            const uint k_base = ((p - pos_start) * n_kv_heads + kvh) * head_dim;
            for (uint dd = 0; dd < head_dim; ++dd) {
                dot += q[q_base + dd] * k[k_base + dd];
            }
        }
        const float s = dot * scale;

        float v_val;
        if (p < pos_start) {
            const uint v_base = ((n_kv_heads + kvh) * max_ctx + p) * head_dim;
            v_val = kv[v_base + d];
        } else {
            const uint v_base = ((p - pos_start) * n_kv_heads + kvh) * head_dim;
            v_val = v[v_base + d];
        }

        if (p == 0) {
            m = s;
            l = 1.0f;
            acc = v_val;
        } else if (s > m) {
            const float alpha = metal::exp(m - s);
            acc = acc * alpha + v_val;
            l = l * alpha + 1.0f;
            m = s;
        } else {
            const float w = metal::exp(s - m);
            acc += w * v_val;
            l += w;
        }
    }
    out[q_base + d] = acc / l;
}
)METAL";

constexpr const char* kAttentionDecodeMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint f04_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void attention_decode_main(device const float* q [[buffer(0)]],
                                  device const float* kv [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  device const uchar* pbuf [[buffer(3)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint3 tpos [[thread_position_in_threadgroup]]) {
    const uint n_heads = f04_load_u32(pbuf, 0);
    const uint n_kv_heads = f04_load_u32(pbuf, 4);
    const uint head_dim = f04_load_u32(pbuf, 8);
    const uint max_ctx = f04_load_u32(pbuf, 12);
    const uint pos = f04_load_u32(pbuf, 16);
    const float scale = as_type<float>(f04_load_u32(pbuf, 24));

    const uint h = tgid.y;
    const uint d = tpos.x;
    if (h >= n_heads || d >= head_dim) {
        return;
    }

    const uint group = n_heads / n_kv_heads;
    const uint kvh = h / group;
    const uint q_base = h * head_dim;

    float acc = 0.0f;
    float m = 0.0f;
    float l = 0.0f;
    for (uint p = 0; p <= pos; ++p) {
        const uint k_base = (kvh * max_ctx + p) * head_dim;
        float dot = 0.0f;
        for (uint dd = 0; dd < head_dim; ++dd) {
            dot += q[q_base + dd] * kv[k_base + dd];
        }
        const float s = dot * scale;
        const uint v_base = ((n_kv_heads + kvh) * max_ctx + p) * head_dim;
        const float v_val = kv[v_base + d];

        if (p == 0) {
            m = s;
            l = 1.0f;
            acc = v_val;
        } else if (s > m) {
            const float alpha = metal::exp(m - s);
            acc = acc * alpha + v_val;
            l = l * alpha + 1.0f;
            m = s;
        } else {
            const float w = metal::exp(s - m);
            acc += w * v_val;
            l += w;
        }
    }
    out[q_base + d] = acc / l;
}
)METAL";

// ---- 参数块与通用辅助 ----

struct AttentionParamBlock {
    std::uint32_t n_heads = 0;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t max_ctx = 0;
    std::uint32_t pos = 0;      // prefill: pos_start；decode: pos
    std::uint32_t seq_len = 0;  // prefill: seq_len；decode: 1
    std::uint32_t scaleBits = 0;
};
static_assert(sizeof(AttentionParamBlock) == 28, "参数块必须是 28 字节");
static_assert(offsetof(AttentionParamBlock, n_heads) == 0, "n_heads 必须在 offset 0");
static_assert(offsetof(AttentionParamBlock, n_kv_heads) == 4, "n_kv_heads 必须在 offset 4");
static_assert(offsetof(AttentionParamBlock, head_dim) == 8, "head_dim 必须在 offset 8");
static_assert(offsetof(AttentionParamBlock, max_ctx) == 12, "max_ctx 必须在 offset 12");
static_assert(offsetof(AttentionParamBlock, pos) == 16, "pos 必须在 offset 16");
static_assert(offsetof(AttentionParamBlock, seq_len) == 20, "seq_len 必须在 offset 20");
static_assert(offsetof(AttentionParamBlock, scaleBits) == 24, "scaleBits 必须在 offset 24");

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

// 提交前形状校验（两个入口共用；全部在碰 GPU 之前拒绝）。
Status validateShape(const char* kernel, std::string_view task, std::uint32_t n_heads,
                     std::uint32_t n_kv_heads, std::uint32_t head_dim, std::uint32_t max_ctx,
                     float scale) {
    if (n_heads == 0) {
        return invalidArgument(task, std::string(kernel) + ": n_heads must be >= 1");
    }
    if (n_heads > kAttentionMaxHeads) {
        return invalidArgument(task, std::string(kernel) + ": n_heads must be <= 1024");
    }
    if (n_kv_heads == 0) {
        return invalidArgument(task, std::string(kernel) + ": n_kv_heads must be >= 1");
    }
    if (n_kv_heads > n_heads) {
        return invalidArgument(task, std::string(kernel) + ": n_kv_heads must be <= n_heads");
    }
    if ((n_heads % n_kv_heads) != 0u) {
        return invalidArgument(task,
                               std::string(kernel) + ": n_heads must be divisible by n_kv_heads");
    }
    if (head_dim == 0) {
        return invalidArgument(task, std::string(kernel) + ": head_dim must be >= 1");
    }
    if (head_dim > kAttentionMaxHeadDim) {
        return invalidArgument(task, std::string(kernel) + ": head_dim must be <= 256");
    }
    if (max_ctx == 0) {
        return invalidArgument(task, std::string(kernel) + ": max_ctx must be >= 1");
    }
    if (max_ctx > kAttentionMaxCtx) {
        return invalidArgument(task, std::string(kernel) + ": max_ctx must be <= 2^24");
    }
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return invalidArgument(task,
                               std::string(kernel) + ": scale must be a finite positive number");
    }
    const std::uint64_t kvElements = 2ull * static_cast<std::uint64_t>(n_kv_heads) *
                                     static_cast<std::uint64_t>(max_ctx) *
                                     static_cast<std::uint64_t>(head_dim);
    if (kvElements > kMaxUintIndex) {
        return invalidArgument(task, std::string(kernel) +
                                         ": kv_state element count exceeds 2^32-1");
    }
    return ok();
}

// 提交 + 等真实完成 + 收尾（与 E04 的 submitAndWait 同型）。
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

    BatchId batch = 0;
    st = queues.submit(1, args, kernel, dispatch, batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    BatchInfo info;
    st = queues.wait(batch, kAttentionWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途、未 forget。Timeout 不代表 GPU 已停止写：调用方仍须等真实
        // 完成（再次 wait 或经批次完成回调）后才能 release out / kv_state，
        // 否则 GPU 可能继续写已回收的缓冲（见 attention.hpp 的 Timeout 契约）。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

}  // namespace

Status attention_prefill(PipelineCache& cache, QueueSet& queues, BufferId q, BufferId k,
                         BufferId v, BufferId kv_state, BufferId out, std::uint32_t n_heads,
                         std::uint32_t n_kv_heads, std::uint32_t head_dim, std::uint32_t max_ctx,
                         std::uint32_t pos_start, std::uint32_t seq_len, float scale,
                         std::string_view task) {
    const char* kernel = "attention_prefill";
    Status st = validateShape(kernel, task, n_heads, n_kv_heads, head_dim, max_ctx, scale);
    if (st.code != Status::Code::Ok) {
        return st;
    }
    if (seq_len == 0) {
        return invalidArgument(task, "attention_prefill: seq_len must be >= 1");
    }
    const std::uint64_t pos_end =
        static_cast<std::uint64_t>(pos_start) + static_cast<std::uint64_t>(seq_len);
    if (pos_end > static_cast<std::uint64_t>(max_ctx)) {
        return invalidArgument(task,
                               "attention_prefill: pos_start + seq_len must be <= max_ctx");
    }
    const std::uint64_t qElements = static_cast<std::uint64_t>(seq_len) *
                                    static_cast<std::uint64_t>(n_heads) *
                                    static_cast<std::uint64_t>(head_dim);
    if (qElements > kMaxUintIndex) {
        return invalidArgument(task,
                               "attention_prefill: q/out element count exceeds 2^32-1");
    }
    const std::uint64_t kvInputElements = static_cast<std::uint64_t>(seq_len) *
                                          static_cast<std::uint64_t>(n_kv_heads) *
                                          static_cast<std::uint64_t>(head_dim);
    if (kvInputElements > kMaxUintIndex) {
        return invalidArgument(task, "attention_prefill: k/v element count exceeds 2^32-1");
    }
    if (q == k || q == v || q == kv_state || q == out || k == v || k == kv_state || k == out ||
        v == kv_state || v == out || kv_state == out) {
        return invalidArgument(task,
                               "attention_prefill: q, k, v, kv_state and out must be distinct");
    }

    AttentionParamBlock block;
    block.n_heads = n_heads;
    block.n_kv_heads = n_kv_heads;
    block.head_dim = head_dim;
    block.max_ctx = max_ctx;
    block.pos = pos_start;
    block.seq_len = seq_len;
    std::memcpy(&block.scaleBits, &scale, sizeof(block.scaleBits));
    unsigned char bytes[sizeof(AttentionParamBlock)];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(q, Access::Read));
    args.push_back(bufferArg(k, Access::Read));
    args.push_back(bufferArg(v, Access::Read));
    args.push_back(bufferArg(kv_state, Access::ReadWrite));
    args.push_back(bufferArg(out, Access::ReadWrite));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = seq_len;
    dispatch.groupsPerGrid[1] = n_heads;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = head_dim;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kAttentionPrefillMsl, "attention_prefill_main",
                         std::move(args), bytes, sizeof(bytes), dispatch, task);
}

Status attention_decode(PipelineCache& cache, QueueSet& queues, BufferId q, BufferId kv_state,
                        BufferId out, std::uint32_t n_heads, std::uint32_t n_kv_heads,
                        std::uint32_t head_dim, std::uint32_t max_ctx, std::uint32_t pos,
                        float scale, std::string_view task) {
    const char* kernel = "attention_decode";
    Status st = validateShape(kernel, task, n_heads, n_kv_heads, head_dim, max_ctx, scale);
    if (st.code != Status::Code::Ok) {
        return st;
    }
    if (pos >= max_ctx) {
        return invalidArgument(task, "attention_decode: pos must be < max_ctx");
    }
    if (q == kv_state || q == out || kv_state == out) {
        return invalidArgument(task, "attention_decode: q, kv_state and out must be distinct");
    }

    AttentionParamBlock block;
    block.n_heads = n_heads;
    block.n_kv_heads = n_kv_heads;
    block.head_dim = head_dim;
    block.max_ctx = max_ctx;
    block.pos = pos;
    block.seq_len = 1;
    std::memcpy(&block.scaleBits, &scale, sizeof(block.scaleBits));
    unsigned char bytes[sizeof(AttentionParamBlock)];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(q, Access::Read));
    args.push_back(bufferArg(kv_state, Access::Read));
    args.push_back(bufferArg(out, Access::ReadWrite));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = n_heads;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = head_dim;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kAttentionDecodeMsl, "attention_decode_main", std::move(args),
                         bytes, sizeof(bytes), dispatch, task);
}

}  // namespace rt
