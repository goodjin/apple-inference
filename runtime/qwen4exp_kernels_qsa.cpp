// runtime/qwen4exp_kernels_qsa.cpp —— G05 QSA 池化/打分/top_k 内核实现
// （纯 C++20；MSL 源码在运行期编译，走 rt::PipelineCache）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2（qsa_pool/qsa_score/qsa_top_k
// 三行的算法与并行划分）、§7.2 G05 行、§3.2 档 D（打分容差，nnz=idx_dim）。
// 数值参照：gguf/scalar/qwen4exp_qsa.py（qsa_pool / qsa_score / qsa_top_k）。
// 头文件/文件头见 qwen4exp_kernels_qsa.hpp 的完整口径说明。
//
// 参数块（16 字节，全部按字节小端读出，与 E04/F04 同惯例）：
//   qsa_pool : offset 0 idx_dim u32，4 n_kv u32，8 ratio u32，12 n_blocks u32
//   qsa_score: offset 0 n_tokens u32，4 n_idx_h u32，8 idx_dim u32，12 n_blocks u32
//
// MSL 侧无 simd_sum、无 threadgroup 归约/屏障：pool 的每个线程各自按成员下标
// 升序累加 r 项；score 每线程组单线程按 h 升序、d 升序串行累加（relu 在头求和
// 前）。f32 加乘顺序固定，逐位可复现。
#include "qwen4exp_kernels_qsa.hpp"
#include "deferred_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace rt {
namespace {

// ---- MSL 源码（运行时编译；不用编译期宏，宏会进缓存键） ----

constexpr const char* kQsaPoolMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块逐字节小端读出（offset 0..15，见 .cpp 文件头）。
uint qsa_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void qwen4exp_qsa_pool_main(device const float* k_raw [[buffer(0)]],
                                   device float* pooled [[buffer(1)]],
                                   device const uchar* pbuf [[buffer(2)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint3 tpos [[thread_position_in_threadgroup]],
                                   uint3 tgsize [[threads_per_threadgroup]]) {
    const uint idx_dim = qsa_load_u32(pbuf, 0);
    const uint ratio = qsa_load_u32(pbuf, 8);
    const uint n_blocks = qsa_load_u32(pbuf, 12);

    const uint b = tgid.x;
    if (b >= n_blocks) {
        return;
    }
    const uint tid = tpos.x;
    const uint stride = tgsize.x;
    const float inv = 1.0f / static_cast<float>(ratio);
    for (uint d = tid; d < idx_dim; d += stride) {
        float acc = 0.0f;
        for (uint i = 0; i < ratio; ++i) {
            acc += k_raw[(b * ratio + i) * idx_dim + d];
        }
        pooled[b * idx_dim + d] = acc * inv;
    }
}
)METAL";

constexpr const char* kQsaScoreMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint qsa_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

// 每个 (block, token) 一个线程组（threads = {1,1,1}）：按 h 升序、d 升序串行
// 点积，relu 在按头求和之前（qwen4exp.cpp:636-685 LIGHTNING_INDEXER）。
kernel void qwen4exp_qsa_score_main(device const float* q [[buffer(0)]],
                                    device const float* k_pooled [[buffer(1)]],
                                    device float* score [[buffer(2)]],
                                    device const uchar* pbuf [[buffer(3)]],
                                    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint n_tokens = qsa_load_u32(pbuf, 0);
    const uint n_idx_h = qsa_load_u32(pbuf, 4);
    const uint idx_dim = qsa_load_u32(pbuf, 8);
    const uint n_blocks = qsa_load_u32(pbuf, 12);

    const uint b = tgid.x;
    const uint t = tgid.y;
    if (b >= n_blocks || t >= n_tokens) {
        return;
    }
    float total = 0.0f;
    for (uint h = 0; h < n_idx_h; ++h) {
        const uint q_base = (t * n_idx_h + h) * idx_dim;
        const uint k_base = b * idx_dim;
        float dot = 0.0f;
        for (uint d = 0; d < idx_dim; ++d) {
            dot += q[q_base + d] * k_pooled[k_base + d];
        }
        if (dot > 0.0f) {
            total += dot;
        }
    }
    score[t * n_blocks + b] = total;
}
)METAL";

// ---- 参数块 ----

constexpr std::size_t kQsaParamBytes = 16;

// ---- 通用辅助（与 E04 kernels.cpp 同口径） ----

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

bool elemCountFits(std::uint64_t count) { return count <= kQsaMaxUintIndex; }

// 提交 + 等真实完成 + 收尾（同 E04 submitAndWait；wait 超时不 forget）。
Status submitAndWait(PipelineCache& cache, QueueSet& queues, const char* kernelSource,
                     const char* kernelName, std::vector<KernelArgDesc> args,
                     const unsigned char* paramBytes, const Dispatch& dispatch,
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
    param.byteLen = static_cast<Bytes>(kQsaParamBytes);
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
    st = queues.wait(batch, kQsaWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

void storeU32(unsigned char* dst, std::size_t off, std::uint32_t v) {
    dst[off] = static_cast<unsigned char>(v & 0xFFu);
    dst[off + 1] = static_cast<unsigned char>((v >> 8) & 0xFFu);
    dst[off + 2] = static_cast<unsigned char>((v >> 16) & 0xFFu);
    dst[off + 3] = static_cast<unsigned char>((v >> 24) & 0xFFu);
}

}  // namespace

Status qsa_pool(PipelineCache& cache, QueueSet& queues, BufferId k_raw, BufferId pooled,
                std::uint32_t idx_dim, std::uint32_t n_kv, std::uint32_t ratio,
                std::string_view task) {
    if (idx_dim == 0 || idx_dim > kQsaMaxIdxDim) {
        return invalidArgument(task, "qsa_pool: idx_dim must be in [1, 4096]");
    }
    if (ratio == 0 || ratio > kQsaMaxRatio) {
        return invalidArgument(task, "qsa_pool: ratio must be in [1, 1024]");
    }
    if (n_kv == 0) {
        return invalidArgument(task, "qsa_pool: n_kv must be >= 1");
    }
    if (k_raw == pooled) {
        return invalidArgument(task, "qsa_pool: k_raw and pooled must be distinct buffers");
    }
    const std::uint64_t n_blocks64 = static_cast<std::uint64_t>(n_kv) / ratio;
    if (n_blocks64 == 0) {
        // 没有凑满 ratio 个 cell 的整块：不池化（不提交 GPU，不写 pooled）。
        return ok();
    }
    if (!elemCountFits(static_cast<std::uint64_t>(n_kv) * idx_dim) ||
        !elemCountFits(n_blocks64 * idx_dim)) {
        return invalidArgument(task, "qsa_pool: buffer element count exceeds 2^32-1");
    }
    const std::uint32_t n_blocks = static_cast<std::uint32_t>(n_blocks64);

    unsigned char bytes[kQsaParamBytes];
    std::memset(bytes, 0, sizeof(bytes));
    storeU32(bytes, 0, idx_dim);
    storeU32(bytes, 4, n_kv);
    storeU32(bytes, 8, ratio);
    storeU32(bytes, 12, n_blocks);

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(k_raw, Access::Read));
    args.push_back(bufferArg(pooled, Access::Write));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = n_blocks;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = idx_dim < kQsaThreads ? idx_dim : kQsaThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kQsaPoolMsl, "qwen4exp_qsa_pool_main", std::move(args),
                         bytes, dispatch, task);
}

Status qsa_score(PipelineCache& cache, QueueSet& queues, BufferId q, BufferId k_pooled,
                 BufferId score, std::uint32_t n_tokens, std::uint32_t n_idx_h,
                 std::uint32_t idx_dim, std::uint32_t n_blocks, std::string_view task) {
    if (n_tokens == 0) {
        return invalidArgument(task, "qsa_score: n_tokens must be >= 1");
    }
    if (n_idx_h == 0 || n_idx_h > kQsaMaxHeads) {
        return invalidArgument(task, "qsa_score: n_idx_h must be in [1, 1024]");
    }
    if (idx_dim == 0 || idx_dim > kQsaMaxIdxDim) {
        return invalidArgument(task, "qsa_score: idx_dim must be in [1, 4096]");
    }
    if (n_blocks == 0) {
        return invalidArgument(task, "qsa_score: n_blocks must be >= 1 (empty score set)");
    }
    if (q == k_pooled || q == score || k_pooled == score) {
        return invalidArgument(task,
                               "qsa_score: q, k_pooled and score must be three distinct buffers");
    }
    const std::uint64_t q_count =
        static_cast<std::uint64_t>(n_tokens) * n_idx_h * idx_dim;
    const std::uint64_t k_count = static_cast<std::uint64_t>(n_blocks) * idx_dim;
    const std::uint64_t s_count = static_cast<std::uint64_t>(n_tokens) * n_blocks;
    if (!elemCountFits(q_count) || !elemCountFits(k_count) || !elemCountFits(s_count)) {
        return invalidArgument(task, "qsa_score: buffer element count exceeds 2^32-1");
    }

    unsigned char bytes[kQsaParamBytes];
    std::memset(bytes, 0, sizeof(bytes));
    storeU32(bytes, 0, n_tokens);
    storeU32(bytes, 4, n_idx_h);
    storeU32(bytes, 8, idx_dim);
    storeU32(bytes, 12, n_blocks);

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(q, Access::Read));
    args.push_back(bufferArg(k_pooled, Access::Read));
    args.push_back(bufferArg(score, Access::Write));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = n_blocks;
    dispatch.groupsPerGrid[1] = n_tokens;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = 1;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kQsaScoreMsl, "qwen4exp_qsa_score_main", std::move(args),
                         bytes, dispatch, task);
}

Status qsa_top_k_select(const float* scores, std::uint32_t n_kv, std::uint32_t top_k,
                        std::uint32_t ratio, std::vector<std::uint32_t>& out,
                        std::string_view task) {
    if (scores == nullptr) {
        return invalidArgument(task, "qsa_top_k: scores must not be null");
    }
    if (n_kv == 0) {
        return invalidArgument(task, "qsa_top_k: scores must not be empty (n_kv == 0)");
    }
    if (top_k == 0) {
        return invalidArgument(task, "qsa_top_k: top_k must be >= 1");
    }
    if (ratio == 0 || ratio > kQsaMaxRatio) {
        return invalidArgument(task, "qsa_top_k: ratio must be in [1, 1024]");
    }
    for (std::uint32_t i = 0; i < n_kv; ++i) {
        if (std::isnan(scores[i])) {
            return invalidArgument(task,
                                   "qsa_top_k: NaN score at index " + std::to_string(i));
        }
    }
    const std::uint64_t budget =
        static_cast<std::uint64_t>(top_k) + static_cast<std::uint64_t>(ratio) - 1;
    const std::uint32_t width = static_cast<std::uint32_t>(
        budget < static_cast<std::uint64_t>(n_kv) ? budget : static_cast<std::uint64_t>(n_kv));

    std::vector<std::uint32_t> order(n_kv);
    std::iota(order.begin(), order.end(), 0u);
    // 冻结规则：分数降序，同分取低 index（-0.0 == +0.0 视为同分）。
    std::sort(order.begin(), order.end(), [scores](std::uint32_t a, std::uint32_t b) {
        const float sa = scores[a];
        const float sb = scores[b];
        if (sa != sb) {
            return sa > sb;
        }
        return a < b;
    });
    order.resize(width);
    out = std::move(order);
    return ok();
}

// ---- J01：分页 indexer cache 的块池化（纯追加；见 hpp 的 J01 段） ----

namespace {
constexpr const char* kQsaPoolPagedMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint qsa_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

// 参数块（16 字节）：0 idx_dim、4 ratio、8 n_blocks、12 block_offset。
kernel void qwen4exp_qsa_pool_paged_main(device const float* k_raw_page [[buffer(0)]],
                                         device float* pooled [[buffer(1)]],
                                         device const uchar* pbuf [[buffer(2)]],
                                         uint3 tgid [[threadgroup_position_in_grid]],
                                         uint3 tpos [[thread_position_in_threadgroup]],
                                         uint3 tgsize [[threads_per_threadgroup]]) {
    const uint idx_dim = qsa_load_u32(pbuf, 0);
    const uint ratio = qsa_load_u32(pbuf, 4);
    const uint n_blocks = qsa_load_u32(pbuf, 8);
    const uint block_offset = qsa_load_u32(pbuf, 12);

    const uint b = tgid.x;
    if (b >= n_blocks) {
        return;
    }
    const uint tid = tpos.x;
    const uint stride = tgsize.x;
    const float inv = 1.0f / static_cast<float>(ratio);
    for (uint d = tid; d < idx_dim; d += stride) {
        float acc = 0.0f;
        for (uint i = 0; i < ratio; ++i) {
            acc += k_raw_page[(b * ratio + i) * idx_dim + d];
        }
        pooled[(block_offset + b) * idx_dim + d] = acc * inv;
    }
}
)METAL";
}  // namespace

Status qsa_pool_paged(PipelineCache& cache, QueueSet& queues, BufferId k_raw_page,
                      BufferId pooled, std::uint32_t idx_dim, std::uint32_t ratio,
                      std::uint32_t n_blocks, std::uint32_t block_offset,
                      std::string_view task) {
    if (idx_dim == 0 || idx_dim > kQsaMaxIdxDim) {
        return invalidArgument(task, "qsa_pool_paged: idx_dim must be in [1, 4096]");
    }
    if (ratio == 0 || ratio > kQsaMaxRatio) {
        return invalidArgument(task, "qsa_pool_paged: ratio must be in [1, 1024]");
    }
    if (n_blocks == 0) {
        return invalidArgument(task, "qsa_pool_paged: n_blocks must be >= 1");
    }
    if (k_raw_page == pooled) {
        return invalidArgument(task, "qsa_pool_paged: k_raw_page and pooled must be distinct buffers");
    }
    const std::uint64_t outBlocks = static_cast<std::uint64_t>(block_offset) + n_blocks;
    if (!elemCountFits(static_cast<std::uint64_t>(n_blocks) * ratio * idx_dim) ||
        !elemCountFits(outBlocks * idx_dim)) {
        return invalidArgument(task, "qsa_pool_paged: buffer element count exceeds 2^32-1");
    }
    unsigned char bytes[kQsaParamBytes];
    std::memset(bytes, 0, sizeof(bytes));
    storeU32(bytes, 0, idx_dim);
    storeU32(bytes, 4, ratio);
    storeU32(bytes, 8, n_blocks);
    storeU32(bytes, 12, block_offset);

    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(k_raw_page, Access::Read));
    args.push_back(bufferArg(pooled, Access::Write));

    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = n_blocks;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = idx_dim < kQsaThreads ? idx_dim : kQsaThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    return submitAndWait(cache, queues, kQsaPoolPagedMsl, "qwen4exp_qsa_pool_paged_main",
                         std::move(args), bytes, dispatch, task);
}

}  // namespace rt
