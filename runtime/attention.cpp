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


// ---- G06：QSA 稀疏注意力（top_k 选中集合 ∩ 因果遮罩） ----
//
// 两个新 MSL 内核照 attention_prefill_main / attention_decode_main 改 mask
// 来源：不再扫描 p = 0..last 的全部位置，而是按 top_k 选中 cell 列表逐个
// 处理（cell > 当前查询位置跳过 = 因果遮罩；未选中的 cell 不参与 = 块边界
// 稀疏 mask）。在线 softmax 逻辑、GQA 映射（kvh = h / (n_heads/n_kv_heads)）、
// f32 累加顺序（点积 dd 升序、选中列表顺序）与 F04 内核一致；每个线程自己
// 算完整点积，无 threadgroup 归约或屏障，逐位可复现。
//
// 参数块（32 字节，小端）：
//   offset 0  n_heads   u32
//   offset 4  n_kv_heads u32
//   offset 8  head_dim  u32
//   offset 12 max_ctx   u32
//   offset 16 pos       u32（prefill: pos_start；decode: pos）
//   offset 20 seq_len   u32（decode: 1）
//   offset 24 top_width u32（每查询行的选中 cell 数）
//   offset 28 scale     f32 位模式
//
// prefill 的 top_k 布局 [seq_len, top_width] u32 行主序（行 t = 查询位置
// pos_start+t 的选中 cell 列表）。可见性：cell ≤ pos_start+t。cell < pos_start
// 的 K/V 读 kv_state；cell ∈ [pos_start, pos_start+t] 的 K/V 读入参 k/v（同
// attention_prefill，无数据竞争）。prefill 仍把 k/v 写入 kv_state。无可见
// cell 的 (t, h) 输出 0（确定性）。decode 只读 kv_state，不写。
// QSA 稀疏注意力（G06）两条硬口径（详见 attention.hpp 的 G06 段）：
//   - 选中集合顺序 = top_k 缓冲顺序（G05 qsa_top_k 冻结顺序），在线 softmax
//     按该顺序 f32 累加，G09 不得重排（找茬 B2）。
//   - 尾块 cell 读自己的 K/V，不钳到 cell 0（找茬 B1）：qwen4exp.cpp:751 把
//     top_k 下标在 mask 上置 0、:758 与因果 mask 相加、:761-764 直接读
//     get_k/get_v 的这些 cell；「尾块成员取 cell 0」只发生在 indexer 池化键
//     （blk_cells 默认 0，llama-memory-hybrid-idx.cpp:332/508）。
constexpr const char* kAttentionQsaPrefillMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint f04_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void attention_qsa_prefill_main(device const float* q [[buffer(0)]],
                                       device const float* k [[buffer(1)]],
                                       device const float* v [[buffer(2)]],
                                       device float* kv [[buffer(3)]],
                                       device const uint* top_k [[buffer(4)]],
                                       device float* out [[buffer(5)]],
                                       device const uchar* pbuf [[buffer(6)]],
                                       uint3 tgid [[threadgroup_position_in_grid]],
                                       uint3 tpos [[thread_position_in_threadgroup]]) {
    const uint n_heads = f04_load_u32(pbuf, 0);
    const uint n_kv_heads = f04_load_u32(pbuf, 4);
    const uint head_dim = f04_load_u32(pbuf, 8);
    const uint max_ctx = f04_load_u32(pbuf, 12);
    const uint pos_start = f04_load_u32(pbuf, 16);
    const uint seq_len = f04_load_u32(pbuf, 20);
    const uint top_width = f04_load_u32(pbuf, 24);
    const float scale = as_type<float>(f04_load_u32(pbuf, 28));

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
    bool have = false;
    const uint sel_base = t * top_width;
    for (uint i = 0; i < top_width; ++i) {
        const uint c = top_k[sel_base + i];
        if (c > last) {
            continue;  // 因果遮罩：未来 cell 不可见（即使被 top_k 选中）
        }
        float dot = 0.0f;
        if (c < pos_start) {
            const uint k_base = (kvh * max_ctx + c) * head_dim;
            for (uint dd = 0; dd < head_dim; ++dd) {
                dot += q[q_base + dd] * kv[k_base + dd];
            }
        } else {
            const uint tc = c - pos_start;
            const uint k_base = (tc * n_kv_heads + kvh) * head_dim;
            for (uint dd = 0; dd < head_dim; ++dd) {
                dot += q[q_base + dd] * k[k_base + dd];
            }
        }
        const float s = dot * scale;

        float v_val;
        if (c < pos_start) {
            const uint v_base = ((n_kv_heads + kvh) * max_ctx + c) * head_dim;
            v_val = kv[v_base + d];
        } else {
            const uint tc = c - pos_start;
            const uint v_base = (tc * n_kv_heads + kvh) * head_dim;
            v_val = v[v_base + d];
        }

        if (!have) {
            m = s;
            l = 1.0f;
            acc = v_val;
            have = true;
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
    out[q_base + d] = have ? acc / l : 0.0f;
}
)METAL";

constexpr const char* kAttentionQsaDecodeMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint f04_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void attention_qsa_decode_main(device const float* q [[buffer(0)]],
                                      device const float* kv [[buffer(1)]],
                                      device const uint* top_k [[buffer(2)]],
                                      device float* out [[buffer(3)]],
                                      device const uchar* pbuf [[buffer(4)]],
                                      uint3 tgid [[threadgroup_position_in_grid]],
                                      uint3 tpos [[thread_position_in_threadgroup]]) {
    const uint n_heads = f04_load_u32(pbuf, 0);
    const uint n_kv_heads = f04_load_u32(pbuf, 4);
    const uint head_dim = f04_load_u32(pbuf, 8);
    const uint max_ctx = f04_load_u32(pbuf, 12);
    const uint pos = f04_load_u32(pbuf, 16);
    const uint top_width = f04_load_u32(pbuf, 24);
    const float scale = as_type<float>(f04_load_u32(pbuf, 28));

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
    bool have = false;
    for (uint i = 0; i < top_width; ++i) {
        const uint c = top_k[i];
        if (c > pos) {
            continue;  // 因果遮罩
        }
        const uint k_base = (kvh * max_ctx + c) * head_dim;
        float dot = 0.0f;
        for (uint dd = 0; dd < head_dim; ++dd) {
            dot += q[q_base + dd] * kv[k_base + dd];
        }
        const float s = dot * scale;
        const uint v_base = ((n_kv_heads + kvh) * max_ctx + c) * head_dim;
        const float v_val = kv[v_base + d];

        if (!have) {
            m = s;
            l = 1.0f;
            acc = v_val;
            have = true;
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
    out[q_base + d] = have ? acc / l : 0.0f;
}
)METAL";

// J01：参数块尾部追加字段（既有字段与 offset 0..31 一字不动；旧内核只读 0..31，
// 旧路径 row_stride 默认 = max_ctx，语义不变）。
//   offset 32 row_stride u32（KV 行跨距：旧路径 = max_ctx；页化 = 页 token 数）
//   offset 36 page_base  u32（页化：kv_page 的全局起始位置）
//   offset 40 top_start  u32（页化：本段 top_k 起点）
//   offset 44 top_count  u32（页化：本段 top_k 项数）
//   offset 48 flags      u32（页化：kAttentionQsaPagedFirst / Last）
struct QsaAttentionParamBlock {
    std::uint32_t n_heads = 0;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t max_ctx = 0;
    std::uint32_t pos = 0;        // prefill: pos_start；decode: pos
    std::uint32_t seq_len = 0;    // prefill: seq_len；decode: 1
    std::uint32_t top_width = 0;
    std::uint32_t scaleBits = 0;
    std::uint32_t row_stride = 0;
    std::uint32_t page_base = 0;
    std::uint32_t top_start = 0;
    std::uint32_t top_count = 0;
    std::uint32_t flags = 0;
};
static_assert(sizeof(QsaAttentionParamBlock) == 52, "QSA 参数块必须是 52 字节");
static_assert(offsetof(QsaAttentionParamBlock, n_heads) == 0, "n_heads 必须在 offset 0");
static_assert(offsetof(QsaAttentionParamBlock, n_kv_heads) == 4, "n_kv_heads 必须在 offset 4");
static_assert(offsetof(QsaAttentionParamBlock, head_dim) == 8, "head_dim 必须在 offset 8");
static_assert(offsetof(QsaAttentionParamBlock, max_ctx) == 12, "max_ctx 必须在 offset 12");
static_assert(offsetof(QsaAttentionParamBlock, pos) == 16, "pos 必须在 offset 16");
static_assert(offsetof(QsaAttentionParamBlock, seq_len) == 20, "seq_len 必须在 offset 20");
static_assert(offsetof(QsaAttentionParamBlock, top_width) == 24, "top_width 必须在 offset 24");
static_assert(offsetof(QsaAttentionParamBlock, scaleBits) == 28, "scaleBits 必须在 offset 28");
static_assert(offsetof(QsaAttentionParamBlock, row_stride) == 32, "row_stride 必须在 offset 32");
static_assert(offsetof(QsaAttentionParamBlock, page_base) == 36, "page_base 必须在 offset 36");
static_assert(offsetof(QsaAttentionParamBlock, top_start) == 40, "top_start 必须在 offset 40");
static_assert(offsetof(QsaAttentionParamBlock, top_count) == 44, "top_count 必须在 offset 44");
static_assert(offsetof(QsaAttentionParamBlock, flags) == 48, "flags 必须在 offset 48");

// 分层校验（评审 N1）：engine/qwen4exp_qsa.cpp:validateSparseGeom 与本函数的
// 规则重复是信任边界（engine 拦 stage="engine"、runtime 拦 stage="queue"，
// 两处匿名 namespace 互不可见），有意为之；后续收敛归 G09。
Status qsaValidate(const char* kernel, std::string_view task, std::uint32_t n_heads,
                   std::uint32_t n_kv_heads, std::uint32_t head_dim, std::uint32_t max_ctx,
                   std::uint32_t top_width, float scale) {
    Status st = validateShape(kernel, task, n_heads, n_kv_heads, head_dim, max_ctx, scale);
    if (st.code != Status::Code::Ok) {
        return st;
    }
    if (top_width == 0) {
        return invalidArgument(task, std::string(kernel) + ": top_width must be >= 1");
    }
    if (top_width > max_ctx) {
        return invalidArgument(task, std::string(kernel) + ": top_width must be <= max_ctx");
    }
    return ok();
}

bool allDistinct(const BufferId* ids, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            if (ids[i] == ids[j]) {
                return false;
            }
        }
    }
    return true;
}

Status attention_qsa_prefill(PipelineCache& cache, QueueSet& queues, BufferId q, BufferId k,
                             BufferId v, BufferId kv_state, BufferId top_k, BufferId out,
                             std::uint32_t n_heads, std::uint32_t n_kv_heads,
                             std::uint32_t head_dim, std::uint32_t max_ctx,
                             std::uint32_t pos_start, std::uint32_t seq_len,
                             std::uint32_t top_width, float scale, std::string_view task) {
    const char* kernel = "attention_qsa_prefill";
    Status st = qsaValidate(kernel, task, n_heads, n_kv_heads, head_dim, max_ctx, top_width,
                            scale);
    if (st.code != Status::Code::Ok) {
        return st;
    }
    if (seq_len == 0) {
        return invalidArgument(task, "attention_qsa_prefill: seq_len must be >= 1");
    }
    const std::uint64_t pos_end =
        static_cast<std::uint64_t>(pos_start) + static_cast<std::uint64_t>(seq_len);
    if (pos_end > static_cast<std::uint64_t>(max_ctx)) {
        return invalidArgument(
            task, "attention_qsa_prefill: pos_start + seq_len must be <= max_ctx");
    }
    const std::uint64_t qElements = static_cast<std::uint64_t>(seq_len) *
                                    static_cast<std::uint64_t>(n_heads) *
                                    static_cast<std::uint64_t>(head_dim);
    if (qElements > kMaxUintIndex) {
        return invalidArgument(
            task, "attention_qsa_prefill: q/out element count exceeds 2^32-1");
    }
    const std::uint64_t kvInputElements = static_cast<std::uint64_t>(seq_len) *
                                          static_cast<std::uint64_t>(n_kv_heads) *
                                          static_cast<std::uint64_t>(head_dim);
    if (kvInputElements > kMaxUintIndex) {
        return invalidArgument(
            task, "attention_qsa_prefill: k/v element count exceeds 2^32-1");
    }
    const std::uint64_t topElements = static_cast<std::uint64_t>(seq_len) *
                                      static_cast<std::uint64_t>(top_width);
    if (topElements > kMaxUintIndex) {
        return invalidArgument(
            task, "attention_qsa_prefill: top_k element count exceeds 2^32-1");
    }
    const BufferId ids[6] = {q, k, v, kv_state, top_k, out};
    if (!allDistinct(ids, 6)) {
        return invalidArgument(
            task, "attention_qsa_prefill: q, k, v, kv_state, top_k and out must be distinct");
    }

    QsaAttentionParamBlock block;
    block.n_heads = n_heads;
    block.n_kv_heads = n_kv_heads;
    block.head_dim = head_dim;
    block.max_ctx = max_ctx;
    block.pos = pos_start;
    block.seq_len = seq_len;
    block.top_width = top_width;
    block.row_stride = max_ctx;  // J01：旧路径行跨距 = max_ctx（语义不变）
    std::memcpy(&block.scaleBits, &scale, sizeof(block.scaleBits));
    unsigned char bytes[sizeof(QsaAttentionParamBlock)];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(q, Access::Read));
    args.push_back(bufferArg(k, Access::Read));
    args.push_back(bufferArg(v, Access::Read));
    args.push_back(bufferArg(kv_state, Access::ReadWrite));
    args.push_back(bufferArg(top_k, Access::Read));
    args.push_back(bufferArg(out, Access::ReadWrite));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = seq_len;
    dispatch.groupsPerGrid[1] = n_heads;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = head_dim;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kAttentionQsaPrefillMsl, "attention_qsa_prefill_main",
                         std::move(args), bytes, sizeof(bytes), dispatch, task);
}

Status attention_qsa_decode(PipelineCache& cache, QueueSet& queues, BufferId q, BufferId kv_state,
                            BufferId top_k, BufferId out, std::uint32_t n_heads,
                            std::uint32_t n_kv_heads, std::uint32_t head_dim,
                            std::uint32_t max_ctx, std::uint32_t pos, std::uint32_t top_width,
                            float scale, std::string_view task) {
    const char* kernel = "attention_qsa_decode";
    Status st = qsaValidate(kernel, task, n_heads, n_kv_heads, head_dim, max_ctx, top_width,
                            scale);
    if (st.code != Status::Code::Ok) {
        return st;
    }
    if (pos >= max_ctx) {
        return invalidArgument(task, "attention_qsa_decode: pos must be < max_ctx");
    }
    const std::uint64_t qElements = static_cast<std::uint64_t>(n_heads) *
                                    static_cast<std::uint64_t>(head_dim);
    if (qElements > kMaxUintIndex) {
        return invalidArgument(task, "attention_qsa_decode: q/out element count exceeds 2^32-1");
    }
    const BufferId ids[4] = {q, kv_state, top_k, out};
    if (!allDistinct(ids, 4)) {
        return invalidArgument(task, "attention_qsa_decode: q, kv_state, top_k and out must be distinct");
    }

    QsaAttentionParamBlock block;
    block.n_heads = n_heads;
    block.n_kv_heads = n_kv_heads;
    block.head_dim = head_dim;
    block.max_ctx = max_ctx;
    block.pos = pos;
    block.seq_len = 1;
    block.top_width = top_width;
    block.row_stride = max_ctx;  // J01：旧路径行跨距 = max_ctx（语义不变）
    std::memcpy(&block.scaleBits, &scale, sizeof(block.scaleBits));
    unsigned char bytes[sizeof(QsaAttentionParamBlock)];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(q, Access::Read));
    args.push_back(bufferArg(kv_state, Access::Read));
    args.push_back(bufferArg(top_k, Access::Read));
    args.push_back(bufferArg(out, Access::ReadWrite));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = n_heads;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = head_dim;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kAttentionQsaDecodeMsl, "attention_qsa_decode_main",
                         std::move(args), bytes, sizeof(bytes), dispatch, task);
}

// ---- J01：QSA 稀疏注意力的分页变体（纯追加；见 attention.hpp 的 J01 段） ----

constexpr const char* kAttentionQsaKvWritePagedMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint f04_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

// 参数块（偏移）：0 n_kv_heads、4 head_dim、8 row_stride、12 row。
// 页布局 [2, n_kv_heads, row_stride, head_dim] f32（行主序）；把 k/v 的第 row 行写进页。
kernel void attention_qsa_kv_write_paged_main(device const float* k [[buffer(0)]],
                                              device const float* v [[buffer(1)]],
                                              device float* kv_page [[buffer(2)]],
                                              device const uchar* pbuf [[buffer(3)]],
                                              uint3 tgid [[threadgroup_position_in_grid]],
                                              uint3 tpos [[thread_position_in_threadgroup]]) {
    const uint n_kv_heads = f04_load_u32(pbuf, 0);
    const uint head_dim = f04_load_u32(pbuf, 4);
    const uint row_stride = f04_load_u32(pbuf, 8);
    const uint row = f04_load_u32(pbuf, 12);
    const uint h = tgid.y;
    const uint d = tpos.x;
    if (h >= n_kv_heads || d >= head_dim || row >= row_stride) {
        return;
    }
    const uint src = h * head_dim + d;
    const uint dst_k = (h * row_stride + row) * head_dim + d;
    const uint dst_v = ((n_kv_heads + h) * row_stride + row) * head_dim + d;
    kv_page[dst_k] = k[src];
    kv_page[dst_v] = v[src];
}
)METAL";

constexpr const char* kAttentionQsaPagedMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint f04_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

// 页化稀疏注意力的一段：对 top_k[top_start, top_start+top_count) 顺序累加到
// state（[n_heads, 3, head_dim] f32：每头 acc/m/l 三行按列 d 独立存放，线程 d 只
// 读写自己的列，段间无跨线程共享；l==0 表示无可见 cell）。
// 页内寻址：行 = cell − page_base；跨距 row_stride。flags bit0=First、bit1=Last。
kernel void attention_qsa_paged_main(device const float* q [[buffer(0)]],
                                     device const float* kv_page [[buffer(1)]],
                                     device const uint* top_k [[buffer(2)]],
                                     device float* state [[buffer(3)]],
                                     device float* out [[buffer(4)]],
                                     device const uchar* pbuf [[buffer(5)]],
                                     uint3 tgid [[threadgroup_position_in_grid]],
                                     uint3 tpos [[thread_position_in_threadgroup]]) {
    const uint n_heads = f04_load_u32(pbuf, 0);
    const uint n_kv_heads = f04_load_u32(pbuf, 4);
    const uint head_dim = f04_load_u32(pbuf, 8);
    const uint pos = f04_load_u32(pbuf, 16);
    const float scale = as_type<float>(f04_load_u32(pbuf, 28));
    const uint row_stride = f04_load_u32(pbuf, 32);
    const uint page_base = f04_load_u32(pbuf, 36);
    const uint top_start = f04_load_u32(pbuf, 40);
    const uint top_count = f04_load_u32(pbuf, 44);
    const uint flags = f04_load_u32(pbuf, 48);

    const uint h = tgid.y;
    const uint d = tpos.x;
    if (h >= n_heads || d >= head_dim) {
        return;
    }
    const bool first = (flags & 1u) != 0u;
    const bool last = (flags & 2u) != 0u;

    const uint group = n_heads / n_kv_heads;
    const uint kvh = h / group;
    const uint q_base = h * head_dim;
    const uint st_base = h * 3 * head_dim;

    float acc = 0.0f;
    float m = 0.0f;
    float l = 0.0f;
    bool have = false;
    if (!first) {
        acc = state[st_base + d];
        m = state[st_base + head_dim + d];
        l = state[st_base + 2 * head_dim + d];
        have = l != 0.0f;
    }

    for (uint i = 0; i < top_count; ++i) {
        const uint c = top_k[top_start + i];
        if (c > pos) {
            continue;  // 因果遮罩（与既有内核一致）
        }
        const uint row = c - page_base;
        const uint k_base = (kvh * row_stride + row) * head_dim;
        float dot = 0.0f;
        for (uint dd = 0; dd < head_dim; ++dd) {
            dot += q[q_base + dd] * kv_page[k_base + dd];
        }
        const float s = dot * scale;
        const uint v_base = ((n_kv_heads + kvh) * row_stride + row) * head_dim;
        const float v_val = kv_page[v_base + d];

        if (!have) {
            m = s;
            l = 1.0f;
            acc = v_val;
            have = true;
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

    state[st_base + d] = acc;
    state[st_base + head_dim + d] = m;
    state[st_base + 2 * head_dim + d] = have ? l : 0.0f;
    if (last) {
        out[q_base + d] = have ? acc / l : 0.0f;
    }
}
)METAL";

struct QsaKvWritePagedParamBlock {
    std::uint32_t n_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t row_stride = 0;
    std::uint32_t row = 0;
};
static_assert(sizeof(QsaKvWritePagedParamBlock) == 16, "KV 页写参数块必须是 16 字节");

Status qsaPagedValidate(std::string_view task, const char* kernel, std::uint32_t n_heads,
                        std::uint32_t n_kv_heads, std::uint32_t head_dim,
                        std::uint32_t row_stride, std::uint32_t page_base, std::uint32_t pos,
                        std::uint32_t top_start, std::uint32_t top_count,
                        std::uint32_t top_width, std::uint32_t flags, float scale) {
    if (n_heads == 0 || n_heads > kAttentionMaxHeads || n_kv_heads == 0 ||
        n_kv_heads > n_heads || (n_heads % n_kv_heads) != 0u || head_dim == 0 ||
        head_dim > kAttentionMaxHeadDim) {
        return invalidArgument(task, std::string(kernel) + ": invalid attention shape");
    }
    if (row_stride == 0 || row_stride > kAttentionMaxCtx) {
        return invalidArgument(task, std::string(kernel) + ": row_stride must be in [1, 2^24]");
    }
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return invalidArgument(task, std::string(kernel) + ": scale must be finite and > 0");
    }
    if ((flags & ~(kAttentionQsaPagedFirst | kAttentionQsaPagedLast)) != 0u) {
        return invalidArgument(task, std::string(kernel) + ": unknown flags");
    }
    if (top_count == 0 || top_start > top_width || top_count > top_width - top_start) {
        return invalidArgument(task,
                               std::string(kernel) + ": top_start + top_count must be <= top_width");
    }
    if (page_base > pos) {
        return invalidArgument(task, std::string(kernel) + ": page_base must be <= pos");
    }
    const std::uint64_t kvElements = 2ull * static_cast<std::uint64_t>(n_kv_heads) *
                                     static_cast<std::uint64_t>(row_stride) *
                                     static_cast<std::uint64_t>(head_dim);
    const std::uint64_t qElements = static_cast<std::uint64_t>(n_heads) *
                                    static_cast<std::uint64_t>(head_dim);
    const std::uint64_t stElements = 3ull * static_cast<std::uint64_t>(n_heads) *
                                     static_cast<std::uint64_t>(head_dim);
    if (kvElements > kMaxUintIndex || qElements > kMaxUintIndex || stElements > kMaxUintIndex) {
        return invalidArgument(task, std::string(kernel) + ": element count exceeds 2^32-1");
    }
    return ok();
}

Status qsaPagedAttend(PipelineCache& cache, QueueSet& queues, const char* kernelName,
                      BufferId q, BufferId kv_page, BufferId top_k, BufferId out,
                      BufferId state, std::uint32_t n_heads, std::uint32_t n_kv_heads,
                      std::uint32_t head_dim, std::uint32_t row_stride,
                      std::uint32_t page_base, std::uint32_t pos, std::uint32_t top_start,
                      std::uint32_t top_count, std::uint32_t top_width, std::uint32_t flags,
                      float scale, std::string_view task) {
    QsaAttentionParamBlock block;
    block.n_heads = n_heads;
    block.n_kv_heads = n_kv_heads;
    block.head_dim = head_dim;
    block.max_ctx = row_stride;  // 页化：容量 = 页 token 数（旧内核不用此字段做跨距以外的解释）
    block.pos = pos;
    block.seq_len = 1;
    block.top_width = top_width;
    std::memcpy(&block.scaleBits, &scale, sizeof(block.scaleBits));
    block.row_stride = row_stride;
    block.page_base = page_base;
    block.top_start = top_start;
    block.top_count = top_count;
    block.flags = flags;
    unsigned char bytes[sizeof(QsaAttentionParamBlock)];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(q, Access::Read));
    args.push_back(bufferArg(kv_page, Access::Read));
    args.push_back(bufferArg(top_k, Access::Read));
    args.push_back(bufferArg(state, Access::ReadWrite));
    args.push_back(bufferArg(out, Access::ReadWrite));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = n_heads;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = head_dim;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kAttentionQsaPagedMsl, kernelName, std::move(args), bytes,
                         sizeof(bytes), dispatch, task);
}

Status attention_qsa_kv_write_paged(PipelineCache& cache, QueueSet& queues, BufferId k,
                                    BufferId v, BufferId kv_page, std::uint32_t n_kv_heads,
                                    std::uint32_t head_dim, std::uint32_t row_stride,
                                    std::uint32_t row, std::string_view task) {
    const char* kernel = "attention_qsa_kv_write_paged";
    if (n_kv_heads == 0 || n_kv_heads > kAttentionMaxHeads) {
        return invalidArgument(task, std::string(kernel) + ": n_kv_heads must be in [1, 1024]");
    }
    if (head_dim == 0 || head_dim > kAttentionMaxHeadDim) {
        return invalidArgument(task, std::string(kernel) + ": head_dim must be in [1, 256]");
    }
    if (row_stride == 0 || row_stride > kAttentionMaxCtx) {
        return invalidArgument(task, std::string(kernel) + ": row_stride must be in [1, 2^24]");
    }
    if (row >= row_stride) {
        return invalidArgument(task, std::string(kernel) + ": row must be < row_stride");
    }
    const BufferId ids[3] = {k, v, kv_page};
    if (!allDistinct(ids, 3)) {
        return invalidArgument(task, std::string(kernel) + ": k, v and kv_page must be distinct");
    }
    const std::uint64_t kvElements = 2ull * static_cast<std::uint64_t>(n_kv_heads) *
                                     static_cast<std::uint64_t>(row_stride) *
                                     static_cast<std::uint64_t>(head_dim);
    if (kvElements > kMaxUintIndex) {
        return invalidArgument(task, std::string(kernel) + ": element count exceeds 2^32-1");
    }

    QsaKvWritePagedParamBlock block;
    block.n_kv_heads = n_kv_heads;
    block.head_dim = head_dim;
    block.row_stride = row_stride;
    block.row = row;
    unsigned char bytes[sizeof(QsaKvWritePagedParamBlock)];
    std::memcpy(bytes, &block, sizeof(bytes));

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(k, Access::Read));
    args.push_back(bufferArg(v, Access::Read));
    args.push_back(bufferArg(kv_page, Access::ReadWrite));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = n_kv_heads;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = head_dim;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kAttentionQsaKvWritePagedMsl,
                         "attention_qsa_kv_write_paged_main", std::move(args), bytes, sizeof(bytes),
                         dispatch, task);
}

Status attention_qsa_prefill_paged(PipelineCache& cache, QueueSet& queues, BufferId q,
                                   BufferId k, BufferId v, BufferId kv_page, BufferId top_k,
                                   BufferId out, BufferId state, std::uint32_t n_heads,
                                   std::uint32_t n_kv_heads, std::uint32_t head_dim,
                                   std::uint32_t row_stride, std::uint32_t page_base,
                                   std::uint32_t pos, std::uint32_t top_start,
                                   std::uint32_t top_count, std::uint32_t top_width,
                                   std::uint32_t flags, float scale, std::string_view task) {
    const char* kernel = "attention_qsa_prefill_paged";
    Status st = qsaPagedValidate(task, kernel, n_heads, n_kv_heads, head_dim, row_stride,
                                 page_base, pos, top_start, top_count, top_width, flags, scale);
    if (st.code != Status::Code::Ok) return st;
    const BufferId all[7] = {q, k, v, kv_page, top_k, out, state};
    if (!allDistinct(all, 7)) {
        return invalidArgument(task, std::string(kernel) + ": buffers must be distinct");
    }
    if ((pos - page_base) >= row_stride) {
        return invalidArgument(task, std::string(kernel) +
                                         ": pos must lie inside the page [page_base, page_base+row_stride)");
    }
    // 1) 写本 token 的 k/v 行（页内行 = pos − page_base）。
    st = attention_qsa_kv_write_paged(cache, queues, k, v, kv_page, n_kv_heads, head_dim,
                                      row_stride, pos - page_base, task);
    if (st.code != Status::Code::Ok) return st;
    // 2) 对 top_k 段做稀疏注意力累加。
    return qsaPagedAttend(cache, queues, "attention_qsa_paged_main", q, kv_page, top_k, out,
                          state, n_heads, n_kv_heads, head_dim, row_stride, page_base, pos,
                          top_start, top_count, top_width, flags, scale, task);
}

Status attention_qsa_decode_paged(PipelineCache& cache, QueueSet& queues, BufferId q,
                                  BufferId kv_page, BufferId top_k, BufferId out,
                                  BufferId state, std::uint32_t n_heads,
                                  std::uint32_t n_kv_heads, std::uint32_t head_dim,
                                  std::uint32_t row_stride, std::uint32_t page_base,
                                  std::uint32_t pos, std::uint32_t top_start,
                                  std::uint32_t top_count, std::uint32_t top_width,
                                  std::uint32_t flags, float scale, std::string_view task) {
    const char* kernel = "attention_qsa_decode_paged";
    Status st = qsaPagedValidate(task, kernel, n_heads, n_kv_heads, head_dim, row_stride,
                                 page_base, pos, top_start, top_count, top_width, flags, scale);
    if (st.code != Status::Code::Ok) return st;
    const BufferId ids[5] = {q, kv_page, top_k, out, state};
    if (!allDistinct(ids, 5)) {
        return invalidArgument(task, std::string(kernel) + ": buffers must be distinct");
    }
    return qsaPagedAttend(cache, queues, "attention_qsa_paged_main", q, kv_page, top_k, out,
                          state, n_heads, n_kv_heads, head_dim, row_stride, page_base, pos,
                          top_start, top_count, top_width, flags, scale, task);
}

}  // namespace rt
