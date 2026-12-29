// runtime/qwen4exp_kernels_moe.cpp —— G07 MoE 路由 CPU 辅助实现。
//
// 与 gguf/scalar/moe_route.py:moe_route 逐运算一致（f64 内部、float32 输出），
// 见头文件数值口径。

#include "qwen4exp_kernels_moe.hpp"

#include "gemm.hpp"
#include "gemv.hpp"
#include "force_baseline.hpp"
#include "h05_switch.hpp"
#include "deferred_batch.hpp"
#include "profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace rt {

namespace {

void routeRow(const float* logits, std::uint32_t n_expert, std::uint32_t top_k,
              std::uint32_t* expert_ids, float* weights, std::vector<double>& probs,
              std::vector<std::uint32_t>& order) {
    probs.resize(n_expert);
    order.resize(n_expert);

    // 1. max（顺序归约，同 Python max：仅在严格大于时替换）。
    double max_val = static_cast<double>(logits[0]);
    for (std::uint32_t i = 1; i < n_expert; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (v > max_val) {
            max_val = v;
        }
    }

    // 2. softmax（f64；probs = e * (1 / sum)，与参照相同顺序）。
    double sum_exp = 0.0;
    for (std::uint32_t i = 0; i < n_expert; ++i) {
        const double e = std::exp(static_cast<double>(logits[i]) - max_val);
        probs[i] = e;
        sum_exp += e;
    }
    const double inv_sum = 1.0 / sum_exp;
    for (std::uint32_t i = 0; i < n_expert; ++i) {
        probs[i] = probs[i] * inv_sum;
        order[i] = i;
    }

    // 3. top-k：按 (-prob, index) 排序，取前 top_k（并列索引小者优先）。
    auto cmp = [&probs](std::uint32_t a, std::uint32_t b) {
        if (probs[a] != probs[b]) {
            return probs[a] > probs[b];
        }
        return a < b;
    };
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), cmp);

    // 4. 重归一：顺序求选中权重和 → clamp 到 2^-14 → 乘逆和。
    double weights_sum = 0.0;
    for (std::uint32_t j = 0; j < top_k; ++j) {
        weights_sum += probs[order[j]];
    }
    if (weights_sum < kMoeWeightSumClampMin) {
        weights_sum = kMoeWeightSumClampMin;
    }
    const double inv_w = 1.0 / weights_sum;
    for (std::uint32_t j = 0; j < top_k; ++j) {
        expert_ids[j] = order[j];
        weights[j] = static_cast<float>(probs[order[j]] * inv_w);
    }
}

}  // namespace

void moe_route_cpu_row(const float* logits, std::uint32_t n_expert, std::uint32_t top_k,
                       std::uint32_t* expert_ids, float* weights) {
    std::vector<double> probs;
    std::vector<std::uint32_t> order;
    routeRow(logits, n_expert, top_k, expert_ids, weights, probs, order);
}

void moe_route_cpu(const float* logits, std::uint32_t tokens, std::uint32_t n_expert,
                   std::uint32_t top_k, std::uint32_t* expert_ids, float* weights) {
    std::vector<double> probs;
    std::vector<std::uint32_t> order;
    for (std::uint32_t t = 0; t < tokens; ++t) {
        routeRow(logits + static_cast<std::size_t>(t) * n_expert, n_expert, top_k,
                 expert_ids + static_cast<std::size_t>(t) * top_k,
                 weights + static_cast<std::size_t>(t) * top_k, probs, order);
    }
}

// ===========================================================================
// G08 内核（MSL 运行期编译 + 调度；解码/累加复用 E05 gemv_q4_k）
// ===========================================================================

namespace {

// ---- MSL 源码（运行时编译；不用编译期宏，宏会进缓存键） ----

// 通用字节拷贝：dst[dstOff + i] = src[srcOff + i]（i < nbytes）；参数块 24 字节
// = srcOff(u64) + dstOff(u64) + nbytes(u64)。
constexpr const char* kMoeCopyKernelMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

ulong moe_load_u64(device const uchar* p, uint off) {
    ulong v = 0;
    for (uint i = 0; i < 8u; ++i) {
        v |= ulong(p[off + i]) << (8u * i);
    }
    return v;
}

kernel void q4_moe_copy_bytes(device const uchar* src [[buffer(0)]],
                              device uchar* dst [[buffer(1)]],
                              device const uchar* params [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
    const ulong srcOff = moe_load_u64(params, 0);
    const ulong dstOff = moe_load_u64(params, 8);
    const ulong nbytes = moe_load_u64(params, 16);
    if (ulong(tid) >= nbytes) {
        return;
    }
    dst[dstOff + ulong(tid)] = src[srcOff + ulong(tid)];
}
)METAL";

// SwiGLU：y[i] = silu(gate[i]) * up[i]，silu(x) = x / (1 + exp(-x))（无 clamp）。
constexpr const char* kMoeSwigluMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint moe_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void q4_moe_swiglu(device const float* gate [[buffer(0)]],
                          device const float* up [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          device const uchar* params [[buffer(3)]],
                          uint tid [[thread_position_in_grid]]) {
    const uint total = moe_load_u32(params, 0);
    if (tid >= total) {
        return;
    }
    const float g = gate[tid];
    const float s = g / (1.0f + exp(-g));
    y[tid] = s * up[tid];
}
)METAL";

// 共享专家门：sig[t] = sigmoid(Σ_i gate_inp[i] · cur[t*n_embd + i])（无 clamp）。
constexpr const char* kMoeShexpGateMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint moe_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void q4_moe_shexp_gate(device const float* cur [[buffer(0)]],
                              device const float* gate_inp [[buffer(1)]],
                              device float* sig [[buffer(2)]],
                              device const uchar* params [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
    const uint n_embd = moe_load_u32(params, 0);
    const uint tokens = moe_load_u32(params, 4);
    if (tid >= tokens) {
        return;
    }
    const ulong base = ulong(tid) * ulong(n_embd);
    float acc = 0.0f;
    for (uint i = 0; i < n_embd; ++i) {
        acc += gate_inp[i] * cur[base + ulong(i)];
    }
    sig[tid] = 1.0f / (1.0f + exp(-acc));
}
)METAL";

// 加权合并 + 共享合并：out = Σ_k down[t,k,j]·weights[t,k] + shared_val[t,j]·sig[t]。
constexpr const char* kMoeMergeMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint moe_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void q4_moe_merge(device const float* down [[buffer(0)]],
                         device const float* weights [[buffer(1)]],
                         device const float* shared_val [[buffer(2)]],
                         device const float* sig [[buffer(3)]],
                         device float* out [[buffer(4)]],
                         device const uchar* params [[buffer(5)]],
                         uint tid [[thread_position_in_grid]]) {
    const uint n_embd = moe_load_u32(params, 0);
    const uint n_used = moe_load_u32(params, 4);
    const uint tokens = moe_load_u32(params, 8);
    const ulong total = ulong(tokens) * ulong(n_embd);
    if (ulong(tid) >= total) {
        return;
    }
    const ulong t = ulong(tid) / ulong(n_embd);
    const ulong j = ulong(tid) % ulong(n_embd);
    float acc = 0.0f;
    // 累加顺序 = slot 0→n_used−1（路由顺序，不排序不去重，§10.2-⑲）。
    for (uint k = 0; k < n_used; ++k) {
        const ulong idx = (t * ulong(n_used) + ulong(k)) * ulong(n_embd) + j;
        acc += down[idx] * weights[t * ulong(n_used) + ulong(k)];
    }
    const ulong oi = t * ulong(n_embd) + j;
    out[oi] = acc + shared_val[oi] * sig[t];
}
)METAL";

// ---- 公共辅助（与 E04/qsa 同口径） ----

constexpr std::uint32_t kMoeThreads = 256;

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

void storeU32(unsigned char* dst, std::size_t off, std::uint32_t v) {
    dst[off] = static_cast<unsigned char>(v & 0xFFu);
    dst[off + 1] = static_cast<unsigned char>((v >> 8) & 0xFFu);
    dst[off + 2] = static_cast<unsigned char>((v >> 16) & 0xFFu);
    dst[off + 3] = static_cast<unsigned char>((v >> 24) & 0xFFu);
}

void storeU64(unsigned char* dst, std::size_t off, std::uint64_t v) {
    for (std::size_t i = 0; i < 8; ++i) {
        dst[off + i] = static_cast<unsigned char>((v >> (8 * i)) & 0xFFu);
    }
}

std::uint32_t ceilDiv(std::uint32_t a, std::uint32_t b) { return (a + b - 1u) / b; }

// H02 pack 开关：QWEN4EXP_H02_PACK=1 开（默认关 = G10 路径零变化，照
// QWEN4EXP_PROFILE 的取值口径）。每次 mul_mat_id 调用现读环境（每层每 token
// 只调 3 次，开销可忽略），测试可在同一进程内切换两态对拍。
bool h02PackEnabled() {
    if (rt::forceBaselineEnabled()) return false;  // K04 强制基线：全部优化关闭
    const char* v = std::getenv("QWEN4EXP_H02_PACK");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// 提交 + 等真实完成 + 收尾（同 E04 submitAndWait；wait 超时不 forget）。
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
    st = queues.wait(batch, kMoeWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

Dispatch linearDispatch(std::uint64_t total) {
    Dispatch dispatch;
    const std::uint64_t groups = (total + kMoeThreads - 1u) / kMoeThreads;
    dispatch.groupsPerGrid[0] = static_cast<std::uint32_t>(groups);
    dispatch.threadsPerGroup[0] = kMoeThreads;
    return dispatch;
}

// 释放一组临时缓冲（逆序），吞掉 release 的错误（只用于收尾）。
void releaseAll(BufferPool& pool, std::vector<BufferId>& ids, std::string_view task) {
    for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
        pool.release(*it, task);
    }
    ids.clear();
}

// H05 submit：MoE mul_mat_id 的合批入口（QWEN4EXP_H05_BATCH=1；默认关 = 现路径
// 零变化）。每个 (t, k) slot 用**独立**的两块临时缓冲（xRow_s / yRow_s；B2：
// 不再跨 slot 复用同一块，批内依赖只靠命令顺序 + buffer 屏障，不靠逐次 wait
// 串行化）。每个 slot 的 copy_x → gemv_q4_k_offset（H02 偏移直取切片；H05 开
// 隐含 H02 布局生效，不再依赖 QWEN4EXP_H02_PACK）→ copy_y 按序进入同一个
// BatchCommand 列表；整批一次 QueueSet::submitBatch、一次 wait，结束后统一归还
// 临时缓冲。输出与关态（逐 op submit+wait）逐位相同：每条命令的内核/实参/
// 调度与关态路径逐项相同，批内按同一顺序串行执行。
//
// 批大小上限 kMaxBatchSlots：一次 submitBatch 最多覆盖这么多个 (t, k) slot
// （每 slot 3 条命令、2 块临时缓冲；512 slot → 1536 条命令、1024 块临时缓冲，
// 页对齐 16 KiB 时峰值 live ≈ 16 MiB）。decode T=1 n_used=8 → 8 slot，
// 一次 mul_mat_id 一个批次；prefill T=64 → 512 slot，一个批次；T=256 → 2048
// slot，切成 4 个批次（临时缓冲峰值不随 T 线性涨，仍只有 16 MiB）。
constexpr std::uint64_t kMaxBatchSlots = 512;

Status mulMatIdBatch(PipelineCache& cache, QueueSet& queues, BufferPool& pool, BufferId w,
                     BufferId x, BufferId y, const std::uint32_t* ids, std::uint32_t in_dim,
                     std::uint32_t out_dim, std::uint32_t n_used, std::uint32_t n_tokens,
                     std::uint32_t x_used, std::uint64_t xRowBytes, std::uint64_t yRowBytes,
                     std::uint64_t sliceBytes, std::string_view task) {
    RT_PROFILE_SCOPE("mulmatid.batch");
    Kernel copyKernel;
    Status st = cache.get(kMoeCopyKernelMsl, "q4_moe_copy_bytes", CompileOptions{}, copyKernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    const std::uint64_t totalSlots = static_cast<std::uint64_t>(n_tokens) * n_used;
    std::vector<BufferId> temps;
    std::vector<BufferId> xRows;
    std::vector<BufferId> yRows;
    std::vector<BatchCommand> commands;
    temps.reserve(static_cast<std::size_t>(kMaxBatchSlots * 2));
    xRows.reserve(static_cast<std::size_t>(kMaxBatchSlots));
    yRows.reserve(static_cast<std::size_t>(kMaxBatchSlots));
    commands.reserve(static_cast<std::size_t>(kMaxBatchSlots * 3));

    auto fail = [&](const Status& err) -> Status {
        releaseAll(pool, temps, task);
        Status out = err;
        out.task = std::string(task);
        return out;
    };
    auto allocTemp = [&](std::uint64_t bytes, std::string_view what, BufferId& outId) -> Status {
        BufferDesc desc;
        desc.bytes = bytes;
        desc.access = Access::ReadWrite;
        void* ptr = nullptr;
        Bytes outBytes = 0;
        Status s = pool.allocate(desc, outId, ptr, outBytes, task);
        if (s.code == Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            s.message = "mul_mat_id: 临时缓冲 " + std::string(what) + " 分配失败：" + s.message;
        }
        return s;
    };
    // 拷贝命令（与 moe_copy_bytes 同一内核 / 参数块布局 / 调度：24 字节
    // srcOff + dstOff + nbytes，grid = ceil(nbytes/256) 组 × 256 线程）。
    auto makeCopy = [&](BufferId src, BufferId dst, std::uint64_t srcOff, std::uint64_t dstOff,
                        std::uint64_t nbytes) -> BatchCommand {
        BatchCommand cmd;
        cmd.kernel = copyKernel;
        unsigned char bytes[24];
        storeU64(bytes, 0, srcOff);
        storeU64(bytes, 8, dstOff);
        storeU64(bytes, 16, nbytes);
        KernelArgDesc param;
        param.kind = KernelArgDesc::Kind::ConstBytes;
        param.buffer = 0;
        param.access = Access::Read;
        param.bytes = nullptr;  // 批量路径不读该指针：字节在 constBytes 里
        param.byteLen = 24;
        cmd.args.push_back(bufferArg(src, Access::Read));
        cmd.args.push_back(bufferArg(dst, Access::ReadWrite));
        cmd.args.push_back(param);
        cmd.constBytes.assign(bytes, bytes + sizeof(bytes));
        cmd.dispatch = linearDispatch(nbytes);
        return cmd;
    };

    for (std::uint64_t base = 0; base < totalSlots; base += kMaxBatchSlots) {
        const std::uint64_t chunk =
            std::min<std::uint64_t>(kMaxBatchSlots, totalSlots - base);
        xRows.clear();
        yRows.clear();
        commands.clear();
        for (std::uint64_t i = 0; i < chunk; ++i) {
            BufferId xRow = 0, yRow = 0;
            st = allocTemp(xRowBytes, "xRow", xRow);
            if (st.code == Status::Code::Ok) {
                xRows.push_back(xRow);
                st = allocTemp(yRowBytes, "yRow", yRow);
            }
            if (st.code == Status::Code::Ok) yRows.push_back(yRow);
            if (st.code != Status::Code::Ok) return fail(st);
        }
        for (std::uint64_t i = 0; i < chunk; ++i) {
            const std::uint64_t slot = base + i;
            const std::uint32_t t = static_cast<std::uint32_t>(slot / n_used);
            const std::uint32_t k = static_cast<std::uint32_t>(slot % n_used);
            const std::uint32_t id = ids[slot];
            const std::uint64_t wOff = static_cast<std::uint64_t>(id) * sliceBytes;
            const std::uint32_t xRowIdx = t * x_used + (x_used == 1u ? 0u : k);
            const std::uint64_t xOff = static_cast<std::uint64_t>(xRowIdx) * xRowBytes;
            const std::uint64_t yOff = slot * yRowBytes;
            commands.push_back(makeCopy(x, xRows[i], xOff, 0, xRowBytes));
            BatchCommand gemvCmd;
            st = gemv_q4_k_offset_command(cache, w, xRows[i], yRows[i], in_dim, out_dim, wOff,
                                          gemvCmd, task);
            if (st.code != Status::Code::Ok) return fail(st);
            commands.push_back(std::move(gemvCmd));
            commands.push_back(makeCopy(yRows[i], y, 0, yOff, yRowBytes));
        }
        if (deferred::appendCommands(commands)) {
            // 延迟批次：命令移入当前作用域，临时缓冲由作用域在批完成后统一归还。
            deferred::adoptTemps(temps);
            st = ok();
        } else {
            BatchId batch = 0;
            st = queues.submitBatch(1, commands, batch, task);
            if (st.code == Status::Code::Ok) {
                BatchInfo info;
                st = queues.wait(batch, kMoeWaitTimeoutMs, info);
                if (st.code != Status::Code::Timeout) {
                    queues.forget(batch, task);
                }
            }
            releaseAll(pool, temps, task);
        }
        st.task = std::string(task);
        if (st.code != Status::Code::Ok) return st;
    }
    return ok();
}

}  // namespace

Status moe_copy_bytes(PipelineCache& cache, QueueSet& queues, BufferId src, BufferId dst,
                      std::uint64_t srcOffset, std::uint64_t dstOffset, std::uint64_t nbytes,
                      std::string_view task) {
    if (src == 0 || dst == 0) {
        return invalidArgument(task, "moe_copy_bytes: src/dst buffer id must be non-zero");
    }
    if (src == dst) {
        return invalidArgument(task, "moe_copy_bytes: src and dst must be distinct buffers");
    }
    if (srcOffset > 0xFFFFFFFFFFFFFFFFull - nbytes ||
        dstOffset > 0xFFFFFFFFFFFFFFFFull - nbytes) {
        return invalidArgument(task, "moe_copy_bytes: offset + nbytes overflows uint64");
    }
    if (nbytes == 0) {
        return ok();
    }
    if (nbytes > 0xFFFFFFFFull) {
        return invalidArgument(task, "moe_copy_bytes: nbytes exceeds 2^32-1");
    }
    unsigned char bytes[24];
    storeU64(bytes, 0, srcOffset);
    storeU64(bytes, 8, dstOffset);
    storeU64(bytes, 16, nbytes);
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(src, Access::Read));
    args.push_back(bufferArg(dst, Access::ReadWrite));
    return submitAndWait(cache, queues, kMoeCopyKernelMsl, "q4_moe_copy_bytes", std::move(args),
                         bytes, sizeof(bytes), linearDispatch(nbytes), task);
}

Status mul_mat_id_q4_k(PipelineCache& cache, QueueSet& queues, BufferPool& pool, BufferId w,
                       BufferId x, BufferId y, const std::uint32_t* ids, std::uint32_t in_dim,
                       std::uint32_t out_dim, std::uint32_t n_expert, std::uint32_t n_used,
                       std::uint32_t n_tokens, std::uint32_t x_used, std::string_view task) {
    if (ids == nullptr) {
        return invalidArgument(task, "mul_mat_id: ids must not be null");
    }
    if (in_dim == 0 || in_dim > 8192) {
        return invalidArgument(task, "mul_mat_id: in_dim must be in [1, 8192]");
    }
    if (out_dim == 0 || out_dim > 1048576u) {
        return invalidArgument(task, "mul_mat_id: out_dim must be in [1, 1048576]");
    }
    if (n_expert == 0) {
        return invalidArgument(task, "mul_mat_id: n_expert must be >= 1");
    }
    if (n_used == 0) {
        return invalidArgument(task, "mul_mat_id: n_used must be >= 1");
    }
    if (n_tokens == 0 || n_tokens > 2097152u) {
        return invalidArgument(task, "mul_mat_id: n_tokens must be in [1, 2097152]");
    }
    if (x_used != 1u && x_used != n_used) {
        return invalidArgument(task, "mul_mat_id: x_used must be 1 or n_used");
    }
    if (w == 0 || x == 0 || y == 0) {
        return invalidArgument(task, "mul_mat_id: w/x/y buffer id must be non-zero");
    }
    if (w == x || w == y || x == y) {
        return invalidArgument(task, "mul_mat_id: w, x and y must be distinct buffers");
    }
    // id 合法性（逐个检查，报错带 (t, k) 与 n_expert）。
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t id = ids[static_cast<std::size_t>(t) * n_used + k];
            if (id >= n_expert) {
                return invalidArgument(
                    task, "mul_mat_id: ids[" + std::to_string(t) + "][" + std::to_string(k) +
                              "] = " + std::to_string(id) + " 越界：专家号必须在 [0, " +
                              std::to_string(n_expert) + ") 内");
            }
        }
    }
    // 行步长 / 专家切片字节（Q4_K：块 144 字节 / 256 元素）。
    const std::uint64_t rowStride =
        static_cast<std::uint64_t>(ceilDiv(in_dim, 256u)) * 144u;
    const std::uint64_t sliceBytes = static_cast<std::uint64_t>(out_dim) * rowStride;
    if (sliceBytes > (1ull << 30)) {
        return invalidArgument(task, "mul_mat_id: expert slice exceeds 2^30 bytes");
    }
    const std::uint64_t xRowBytes = static_cast<std::uint64_t>(in_dim) * sizeof(float);
    const std::uint64_t yRowBytes = static_cast<std::uint64_t>(out_dim) * sizeof(float);
    const std::uint64_t xRows = static_cast<std::uint64_t>(n_tokens) * x_used;
    const std::uint64_t ySlots = static_cast<std::uint64_t>(n_tokens) * n_used;
    if (xRows * in_dim > 0xFFFFFFFFull || ySlots * out_dim > 0xFFFFFFFFull) {
        return invalidArgument(task, "mul_mat_id: element count exceeds 2^32-1");
    }

    // H05 submit（QWEN4EXP_H05_BATCH=1，默认关 = 下面这条路径零变化）：整批
    // 合批入口，一次 submitBatch + 一次 wait（每个 slot 独立临时缓冲，偏移
    // 直取切片）。关态继续走既有逐 op 路径（H02 开关照旧）。
    if (h05BatchEnabled()) {
        return mulMatIdBatch(cache, queues, pool, w, x, y, ids, in_dim, out_dim, n_used,
                             n_tokens, x_used, xRowBytes, yRowBytes, sliceBytes, task);
    }

    // H02 pack（QWEN4EXP_H02_PACK=1，默认关）：专家切片本就是缓冲里按
    // id×sliceBytes 连续存放的块（布局契约见头文件），开态直接用
    // gemv_q4_k_offset 从 w 的 id×sliceBytes 处读，省掉 copy_w 的一次拷贝与
    // 一次同步（也不再借 wSlice 临时缓冲）。copy_x / copy_y 保留：gemv 入口
    // 没有 x/y 字节偏移参数，x 行与 y 行仍经临时缓冲与 blit 搬运（本次不改
    // E05 的 x/y 寻址；H05 合批时再按批处理）。关态路径逐句保持 G10 原样。
    const bool pack = h02PackEnabled();
    // 临时缓冲：一个专家切片（仅关态）+ 一行输入 + 一行输出（按 (t, k) 反复复用）。
    std::vector<BufferId> temps;
    auto allocTemp = [&](std::uint64_t bytes, std::string_view what, BufferId& outId) -> Status {
        BufferDesc desc;
        desc.bytes = bytes;
        desc.access = Access::ReadWrite;
        void* ptr = nullptr;
        Bytes outBytes = 0;
        Status st = pool.allocate(desc, outId, ptr, outBytes, task);
        if (st.code == Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            st.message = "mul_mat_id: 临时缓冲 " + std::string(what) + " 分配失败：" + st.message;
        }
        return st;
    };
    BufferId wSlice = 0, xRow = 0, yRow = 0;
    Status st = ok();
    if (!pack) st = allocTemp(sliceBytes, "wSlice", wSlice);
    if (st.code == Status::Code::Ok) st = allocTemp(xRowBytes, "xRow", xRow);
    if (st.code == Status::Code::Ok) st = allocTemp(yRowBytes, "yRow", yRow);
    if (st.code != Status::Code::Ok) {
        releaseAll(pool, temps, task);
        st.task = std::string(task);
        return st;
    }

    // 按 id 循环：关态 = blit 切片 → gemv_q4_k；开态（H02）= 直取偏移切片
    // （gemv_q4_k_offset）跳过 copy_w（mulmatid.copy_w 作用域随之不出现；
    // mulmatid.gemv 作用域名两态相同）。之后两态都是 blit 写回 y[t][k]。
    for (std::uint32_t t = 0; t < n_tokens && st.code == Status::Code::Ok; ++t) {
        for (std::uint32_t k = 0; k < n_used && st.code == Status::Code::Ok; ++k) {
            const std::uint32_t id = ids[static_cast<std::size_t>(t) * n_used + k];
            const std::uint64_t wOff = static_cast<std::uint64_t>(id) * sliceBytes;
            if (!pack) {
                RT_PROFILE_SCOPE("mulmatid.copy_w");
                st = moe_copy_bytes(cache, queues, w, wSlice, wOff, 0, sliceBytes, task);
            }
            if (st.code != Status::Code::Ok) break;
            const std::uint32_t xRowIdx = t * x_used + (x_used == 1u ? 0u : k);
            const std::uint64_t xOff = static_cast<std::uint64_t>(xRowIdx) * xRowBytes;
            {
                RT_PROFILE_SCOPE("mulmatid.copy_x");
                st = moe_copy_bytes(cache, queues, x, xRow, xOff, 0, xRowBytes, task);
            }
            if (st.code != Status::Code::Ok) break;
            {
                RT_PROFILE_SCOPE("mulmatid.gemv");
                if (pack) {
                    st = gemv_q4_k_offset(cache, queues, w, xRow, yRow, in_dim, out_dim, wOff,
                                          nullptr, task);
                } else {
                    st = gemv_q4_k(cache, queues, wSlice, xRow, yRow, in_dim, out_dim, nullptr,
                                   task);
                }
            }
            if (st.code != Status::Code::Ok) break;
            const std::uint64_t yOff =
                (static_cast<std::uint64_t>(t) * n_used + k) * yRowBytes;
            {
                RT_PROFILE_SCOPE("mulmatid.copy_y");
                st = moe_copy_bytes(cache, queues, yRow, y, 0, yOff, yRowBytes, task);
            }
        }
    }
    releaseAll(pool, temps, task);
    st.task = std::string(task);
    return st;
}

// H06 grouped：跨位置聚合同层专家的执行入口（见头文件契约）。每批最多
// kMaxGroupSlots 个 slot（与 H05 kMaxBatchSlots 同值）：聚集拷贝 + 每组一次
// 多位置 gemm_q4_k_offset + 散射拷贝编进同一个 submitBatch，一次 submit、一次
// wait；临时缓冲每批 2 块（聚集 x / 输出 y），批结束统一归还。
Status mul_mat_id_q4_k_grouped(PipelineCache& cache, QueueSet& queues, BufferPool& pool,
                               BufferId w, BufferId x, BufferId y, const MoeGroupPlan& plan,
                               std::uint32_t in_dim, std::uint32_t out_dim,
                               std::uint32_t n_expert, std::uint32_t n_used,
                               std::uint32_t n_tokens, std::uint32_t x_used,
                               std::string_view task) {
    if (in_dim == 0 || in_dim > 8192) {
        return invalidArgument(task, "mul_mat_id_grouped: in_dim must be in [1, 8192]");
    }
    if (out_dim == 0 || out_dim > 1048576u) {
        return invalidArgument(task, "mul_mat_id_grouped: out_dim must be in [1, 1048576]");
    }
    if (n_expert == 0) {
        return invalidArgument(task, "mul_mat_id_grouped: n_expert must be >= 1");
    }
    if (n_used == 0) {
        return invalidArgument(task, "mul_mat_id_grouped: n_used must be >= 1");
    }
    if (n_tokens == 0 || n_tokens > 2097152u) {
        return invalidArgument(task, "mul_mat_id_grouped: n_tokens must be in [1, 2097152]");
    }
    if (x_used != 1u && x_used != n_used) {
        return invalidArgument(task, "mul_mat_id_grouped: x_used must be 1 or n_used");
    }
    if (w == 0 || x == 0 || y == 0) {
        return invalidArgument(task, "mul_mat_id_grouped: w/x/y buffer id must be non-zero");
    }
    if (w == x || w == y || x == y) {
        return invalidArgument(task, "mul_mat_id_grouped: w, x and y must be distinct buffers");
    }
    const std::uint64_t totalSlots = static_cast<std::uint64_t>(n_tokens) * n_used;
    // 聚组计划形状校验（调用方 engine 构造；公开入口不信任输入）。
    if (plan.slots.size() != totalSlots) {
        return invalidArgument(task, "mul_mat_id_grouped: plan.slots.size() != n_tokens*n_used");
    }
    if (plan.groups.empty()) {
        return invalidArgument(task, "mul_mat_id_grouped: plan.groups must not be empty");
    }
    std::uint64_t expectedOffset = 0;
    for (const MoeExpertGroup& g : plan.groups) {
        if (g.count == 0) {
            return invalidArgument(task, "mul_mat_id_grouped: group count must be >= 1");
        }
        if (g.expert_id >= n_expert) {
            return invalidArgument(task, "mul_mat_id_grouped: group expert_id " +
                                             std::to_string(g.expert_id) + " out of range [0, " +
                                             std::to_string(n_expert) + ")");
        }
        if (g.offset != expectedOffset) {
            return invalidArgument(task,
                                   "mul_mat_id_grouped: group offsets must be contiguous from 0");
        }
        expectedOffset += g.count;
        if (expectedOffset > totalSlots) {
            return invalidArgument(task,
                                   "mul_mat_id_grouped: group counts exceed n_tokens*n_used");
        }
    }
    if (expectedOffset != totalSlots) {
        return invalidArgument(task, "mul_mat_id_grouped: group counts must sum to n_tokens*n_used");
    }
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(totalSlots), 0);
    for (std::uint32_t slot : plan.slots) {
        if (slot >= totalSlots) {
            return invalidArgument(task, "mul_mat_id_grouped: slot " + std::to_string(slot) +
                                             " out of range [0, " +
                                             std::to_string(totalSlots) + ")");
        }
        if (seen[slot] != 0) {
            return invalidArgument(task, "mul_mat_id_grouped: duplicate slot " +
                                             std::to_string(slot) + " in plan");
        }
        seen[slot] = 1;
    }
    // 行步长 / 专家切片字节（Q4_K：块 144 字节 / 256 元素；与 mul_mat_id_q4_k 同式）。
    const std::uint64_t rowStride =
        static_cast<std::uint64_t>(ceilDiv(in_dim, 256u)) * 144u;
    const std::uint64_t sliceBytes = static_cast<std::uint64_t>(out_dim) * rowStride;
    if (sliceBytes > (1ull << 30)) {
        return invalidArgument(task, "mul_mat_id_grouped: expert slice exceeds 2^30 bytes");
    }
    const std::uint64_t xRowBytes = static_cast<std::uint64_t>(in_dim) * sizeof(float);
    const std::uint64_t yRowBytes = static_cast<std::uint64_t>(out_dim) * sizeof(float);
    const std::uint64_t xRows = static_cast<std::uint64_t>(n_tokens) * x_used;
    if (xRows * in_dim > 0xFFFFFFFFull || totalSlots * out_dim > 0xFFFFFFFFull) {
        return invalidArgument(task, "mul_mat_id_grouped: element count exceeds 2^32-1");
    }

    RT_PROFILE_SCOPE("mulmatid.grouped");
    Kernel copyKernel;
    Status st = cache.get(kMoeCopyKernelMsl, "q4_moe_copy_bytes", CompileOptions{}, copyKernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    // 每批 slot 预算（与 H05 kMaxBatchSlots 同值）：全分散时每 slot 2 拷贝 +
    // 1 gemm → ≤1536 条命令/批；聚集缓冲峰值 = 512·(in_dim+out_dim)·4 字节。
    constexpr std::uint64_t kMaxGroupSlots = 512;
    std::vector<BufferId> temps;
    std::vector<BatchCommand> commands;
    commands.reserve(static_cast<std::size_t>(kMaxGroupSlots * 3));
    auto fail = [&](const Status& err) -> Status {
        releaseAll(pool, temps, task);
        Status out = err;
        out.task = std::string(task);
        return out;
    };
    auto allocTemp = [&](std::uint64_t bytes, std::string_view what, BufferId& outId) -> Status {
        BufferDesc desc;
        desc.bytes = bytes;
        desc.access = Access::ReadWrite;
        void* ptr = nullptr;
        Bytes outBytes = 0;
        Status s = pool.allocate(desc, outId, ptr, outBytes, task);
        if (s.code == Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            s.message = "mul_mat_id_grouped: 临时缓冲 " + std::string(what) +
                        " 分配失败：" + s.message;
        }
        return s;
    };
    // 拷贝命令（与 moe_copy_bytes 同一内核 / 参数块布局 / 调度）。
    auto makeCopy = [&](BufferId src, BufferId dst, std::uint64_t srcOff, std::uint64_t dstOff,
                        std::uint64_t nbytes) -> BatchCommand {
        BatchCommand cmd;
        cmd.kernel = copyKernel;
        unsigned char bytes[24];
        storeU64(bytes, 0, srcOff);
        storeU64(bytes, 8, dstOff);
        storeU64(bytes, 16, nbytes);
        KernelArgDesc param;
        param.kind = KernelArgDesc::Kind::ConstBytes;
        param.buffer = 0;
        param.access = Access::Read;
        param.bytes = nullptr;  // 批量路径不读该指针：字节在 constBytes 里
        param.byteLen = 24;
        cmd.args.push_back(bufferArg(src, Access::Read));
        cmd.args.push_back(bufferArg(dst, Access::ReadWrite));
        cmd.args.push_back(param);
        cmd.constBytes.assign(bytes, bytes + sizeof(bytes));
        cmd.dispatch = linearDispatch(nbytes);
        return cmd;
    };

    std::uint64_t cursor = 0;
    while (cursor < totalSlots) {
        const std::uint64_t chunkSlots =
            std::min<std::uint64_t>(kMaxGroupSlots, totalSlots - cursor);
        BufferId xGather = 0, yGather = 0;
        st = allocTemp(chunkSlots * xRowBytes, "xGather", xGather);
        if (st.code == Status::Code::Ok) {
            st = allocTemp(chunkSlots * yRowBytes, "yGather", yGather);
        }
        if (st.code != Status::Code::Ok) return fail(st);
        commands.clear();
        const std::uint64_t chunkEnd = cursor + chunkSlots;
        for (const MoeExpertGroup& g : plan.groups) {
            const std::uint64_t gBegin = g.offset;
            const std::uint64_t gEnd = static_cast<std::uint64_t>(g.offset) + g.count;
            if (gEnd <= cursor) continue;
            if (gBegin >= chunkEnd) break;
            const std::uint64_t segBegin = std::max<std::uint64_t>(gBegin, cursor);
            const std::uint64_t segEnd = std::min<std::uint64_t>(gEnd, chunkEnd);
            const std::uint64_t rowBase = segBegin - cursor;
            const std::uint64_t segCount = segEnd - segBegin;
            // 1. 聚集：x 行 → 聚集缓冲（组内行按 slot 升序）。
            for (std::uint64_t j = 0; j < segCount; ++j) {
                const std::uint32_t slot = plan.slots[segBegin + j];
                const std::uint32_t t = slot / n_used;
                const std::uint32_t k = slot % n_used;
                const std::uint32_t xRowIdx = t * x_used + (x_used == 1u ? 0u : k);
                commands.push_back(makeCopy(x, xGather,
                                            static_cast<std::uint64_t>(xRowIdx) * xRowBytes,
                                            (rowBase + j) * xRowBytes, xRowBytes));
            }
            // 2. 每专家一次多位置 gemm（T 维 = 本段行数；权重偏移直取切片）。
            //    用 _commands 版本：单条命令网格 groupsPerGrid[0] =
            //    ceil(segCount·out_dim/256) 必须 ≤ 65535；极端大 out_dim/行数时自动
            //    按 T 切块成多条命令追加进同一批（每行独立 → 逐位不变）。主模型
            //    形状（out_dim ≤ 2048、segCount ≤ 512 → grid ≤ 4096）不触发切块。
            st = gemm_q4_k_offset_commands(
                cache, w, xGather, yGather, in_dim, out_dim,
                static_cast<std::uint32_t>(segCount),
                static_cast<std::uint64_t>(g.expert_id) * sliceBytes, rowBase * in_dim,
                rowBase * out_dim, commands, task);
            if (st.code != Status::Code::Ok) return fail(st);
            // 3. 散射：输出行 → y[(t*n_used + k)*out_dim + j]（原逐 slot 布局，B3 红线）。
            for (std::uint64_t j = 0; j < segCount; ++j) {
                const std::uint32_t slot = plan.slots[segBegin + j];
                commands.push_back(makeCopy(yGather, y, (rowBase + j) * yRowBytes,
                                            static_cast<std::uint64_t>(slot) * yRowBytes,
                                            yRowBytes));
            }
        }
        if (deferred::appendCommands(commands)) {
            // 延迟批次：命令移入当前作用域，临时缓冲由作用域在批完成后统一归还。
            deferred::adoptTemps(temps);
            st = ok();
        } else {
            BatchId batch = 0;
            st = queues.submitBatch(1, commands, batch, task);
            if (st.code == Status::Code::Ok) {
                BatchInfo info;
                st = queues.wait(batch, kMoeWaitTimeoutMs, info);
                if (st.code != Status::Code::Timeout) {
                    queues.forget(batch, task);
                }
            }
            releaseAll(pool, temps, task);
        }
        st.task = std::string(task);
        if (st.code != Status::Code::Ok) return st;
        cursor += chunkSlots;
    }
    return ok();
}

// 批3 VE01/VE02：按专家分派的 mul_mat_id（VE 槽位路径）。w_bufs[slot] 是第
// slot 个被选专家的权重切片缓冲（整段 = out_dim 行 Q4_K，已在槽位段内），w_offs
// [slot] 是该切片在 w_bufs[slot] 内的字节偏移（= 段内偏移，通常 0；整张量
// 复用时 = expert×sliceBytes）；x/y 与逐 slot gemv 同口径。每 slot 用 w_bufs
// [slot] 作 W、xRow/yRow 复用（拷进拷出），gemv_q4_k_offset 编进同一批，一次
// submit+wait。输出与「逐 slot 拷 w→wSlice + gemv_q4_k(wSlice)」逐位相同（同一
// 内核、同一参数、同一调度）。校验同 mul_mat_id_q4_k（in/out/n_expert/n_used/
// n_tokens/x_used 范围 + w/x/y 互异）；另要求 w_bufs 非空、ids 在界、w_offs 块
// 对齐（144）。失败在碰 GPU 前拒绝（InvalidArgument, stage=queue）。
Status mul_mat_id_q4_k_per_expert(PipelineCache& cache, QueueSet& queues, BufferPool& pool,
                                  const std::vector<BufferId>& w_bufs,
                                  const std::vector<std::uint64_t>& w_offs,
                                  const std::uint32_t* ids, BufferId x, BufferId y,
                                  std::uint32_t in_dim, std::uint32_t out_dim,
                                  std::uint32_t n_expert, std::uint32_t n_used,
                                  std::uint32_t n_tokens, std::uint32_t x_used,
                                  std::string_view task) {
    if (in_dim == 0 || in_dim > 8192) {
        return invalidArgument(task, "mul_mat_id_per_expert: in_dim must be in [1, 8192]");
    }
    if (out_dim == 0 || out_dim > 1048576u) {
        return invalidArgument(task, "mul_mat_id_per_expert: out_dim must be in [1, 1048576]");
    }
    if (n_expert == 0) {
        return invalidArgument(task, "mul_mat_id_per_expert: n_expert must be >= 1");
    }
    if (n_used == 0) {
        return invalidArgument(task, "mul_mat_id_per_expert: n_used must be >= 1");
    }
    if (n_tokens == 0 || n_tokens > 2097152u) {
        return invalidArgument(task, "mul_mat_id_per_expert: n_tokens must be in [1, 2097152]");
    }
    if (x_used != 1u && x_used != n_used) {
        return invalidArgument(task, "mul_mat_id_per_expert: x_used must be 1 or n_used");
    }
    if (x == 0 || y == 0) {
        return invalidArgument(task, "mul_mat_id_per_expert: x/y buffer id must be non-zero");
    }
    if (x == y) {
        return invalidArgument(task, "mul_mat_id_per_expert: x and y must be distinct buffers");
    }
    const std::uint64_t totalSlots = static_cast<std::uint64_t>(n_tokens) * n_used;
    if (w_bufs.size() != totalSlots || w_offs.size() != totalSlots) {
        return invalidArgument(task, "mul_mat_id_per_expert: w_bufs/w_offs size != n_tokens*n_used");
    }
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t id = ids[static_cast<std::size_t>(t) * n_used + k];
            if (id >= n_expert) {
                return invalidArgument(
                    task, "mul_mat_id_per_expert: ids[" + std::to_string(t) + "][" +
                              std::to_string(k) + "] = " + std::to_string(id) +
                              " 越界：专家号必须在 [0, " + std::to_string(n_expert) + ") 内");
            }
            if (w_bufs[static_cast<std::size_t>(t) * n_used + k] == 0) {
                return invalidArgument(task, "mul_mat_id_per_expert: w_bufs slot 缓冲 id 为 0");
            }
            if (w_offs[static_cast<std::size_t>(t) * n_used + k] % 144u != 0u) {
                return invalidArgument(task, "mul_mat_id_per_expert: w_offs slot 非 144 字节块对齐");
            }
        }
    }
    // 行步长 / 专家切片字节（Q4_K：块 144 字节 / 256 元素；与 mul_mat_id_q4_k 同式）。
    const std::uint64_t rowStride =
        static_cast<std::uint64_t>(ceilDiv(in_dim, 256u)) * 144u;
    const std::uint64_t sliceBytes = static_cast<std::uint64_t>(out_dim) * rowStride;
    if (sliceBytes > (1ull << 30)) {
        return invalidArgument(task, "mul_mat_id_per_expert: expert slice exceeds 2^30 bytes");
    }
    // 批4（批3 评审非阻断①）：w_offs[slot] + sliceBytes ≤ 该槽缓冲实际字节（按 allocate
    // 返回的 outBytes 记账口径，BufferPool::bufferBytes）。与参考路径同口径的边界校验：
    // 越界/过小缓冲在碰 GPU 前确定性拒绝（InvalidArgument），绝不越界拷贝。
    for (std::uint64_t slot = 0; slot < totalSlots; ++slot) {
        const BufferId wb = w_bufs[static_cast<std::size_t>(slot)];
        const std::uint64_t wo = w_offs[static_cast<std::size_t>(slot)];
        const Bytes wbBytes = pool.bufferBytes(wb);
        if (wo > std::numeric_limits<std::uint64_t>::max() - sliceBytes ||
            wo + sliceBytes > static_cast<std::uint64_t>(wbBytes)) {
            return invalidArgument(
                task, "mul_mat_id_per_expert: slot " + std::to_string(slot) + " w_offs(" +
                          std::to_string(wo) + ")+sliceBytes(" + std::to_string(sliceBytes) +
                          ") 超出缓冲字节 " + std::to_string(wbBytes) +
                          "（上界校验，上界 = w_offs+sliceBytes ≤ 缓冲字节）");
        }
    }
    const std::uint64_t xRowBytes = static_cast<std::uint64_t>(in_dim) * sizeof(float);
    const std::uint64_t yRowBytes = static_cast<std::uint64_t>(out_dim) * sizeof(float);
    const std::uint64_t xRows = static_cast<std::uint64_t>(n_tokens) * x_used;
    if (xRows * in_dim > 0xFFFFFFFFull || totalSlots * out_dim > 0xFFFFFFFFull) {
        return invalidArgument(task, "mul_mat_id_per_expert: element count exceeds 2^32-1");
    }

    RT_PROFILE_SCOPE("mulmatid.per_expert");
    Kernel copyKernel;
    Status st = cache.get(kMoeCopyKernelMsl, "q4_moe_copy_bytes", CompileOptions{}, copyKernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }

    std::vector<BufferId> temps;
    std::vector<BatchCommand> commands;
    commands.reserve(static_cast<std::size_t>(totalSlots) * 3u);
    auto fail = [&](const Status& err) -> Status {
        releaseAll(pool, temps, task);
        Status out = err;
        out.task = std::string(task);
        return out;
    };
    auto allocTemp = [&](std::uint64_t bytes, std::string_view what, BufferId& outId) -> Status {
        BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        void* ptr = nullptr;
        Bytes outBytes = 0;
        Status s = pool.allocate(desc, outId, ptr, outBytes, task);
        if (s.code == Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            s.message = "mul_mat_id_per_expert: 临时缓冲 " + std::string(what) +
                        " 分配失败：" + s.message;
        }
        return s;
    };
    auto makeCopy = [&](BufferId src, BufferId dst, std::uint64_t srcOff, std::uint64_t dstOff,
                        std::uint64_t nbytes) -> BatchCommand {
        BatchCommand cmd;
        cmd.kernel = copyKernel;
        unsigned char bytes[24];
        storeU64(bytes, 0, srcOff);
        storeU64(bytes, 8, dstOff);
        storeU64(bytes, 16, nbytes);
        KernelArgDesc param;
        param.kind = KernelArgDesc::Kind::ConstBytes;
        param.buffer = 0;
        param.access = Access::Read;
        param.bytes = nullptr;
        param.byteLen = 24;
        cmd.args.push_back(bufferArg(src, Access::Read));
        cmd.args.push_back(bufferArg(dst, Access::ReadWrite));
        cmd.args.push_back(param);
        cmd.constBytes.assign(bytes, bytes + sizeof(bytes));
        cmd.dispatch = linearDispatch(nbytes);
        return cmd;
    };

    for (std::uint64_t slot = 0; slot < totalSlots && st.code == Status::Code::Ok; ++slot) {
        BufferId wSlice = 0, xRow = 0, yRow = 0;
        st = allocTemp(sliceBytes, "wSlice", wSlice);
        if (st.code == Status::Code::Ok) st = allocTemp(xRowBytes, "xRow", xRow);
        if (st.code == Status::Code::Ok) st = allocTemp(yRowBytes, "yRow", yRow);
        if (st.code != Status::Code::Ok) return fail(st);
        // 1. 拷权重切片（w_bufs[slot] 的 w_offs[slot] 处 sliceBytes → wSlice）。
        commands.push_back(makeCopy(w_bufs[slot], wSlice, w_offs[slot], 0, sliceBytes));
        // 2. 拷输入行（x 的 xRowIdx×xRowBytes → xRow）。
        const std::uint32_t t = static_cast<std::uint32_t>(slot / n_used);
        const std::uint32_t k = static_cast<std::uint32_t>(slot % n_used);
        const std::uint32_t xRowIdx = t * x_used + (x_used == 1u ? 0u : k);
        commands.push_back(
            makeCopy(x, xRow, static_cast<std::uint64_t>(xRowIdx) * xRowBytes, 0, xRowBytes));
        // 3. gemv（wSlice 偏移 0 → yRow）：与逐 slot gemv_q4_k(wSlice,…) 逐位相同。
        {
            BatchCommand gemvCmd;
            st = gemv_q4_k_offset_command(cache, wSlice, xRow, yRow, in_dim, out_dim, 0, gemvCmd,
                                         task);
            if (st.code != Status::Code::Ok) return fail(st);
            commands.push_back(std::move(gemvCmd));
        }
        // 4. 拷输出行（yRow → y 的 slot×yRowBytes）。
        commands.push_back(makeCopy(yRow, y, 0, slot * yRowBytes, yRowBytes));
    }
    if (st.code != Status::Code::Ok) return fail(st);
    if (deferred::appendCommands(commands)) {
        deferred::adoptTemps(temps);
        st.task = std::string(task);
        return st;
    }

    BatchId batch = 0;
    st = queues.submitBatch(1, commands, batch, task);
    if (st.code == Status::Code::Ok) {
        BatchInfo info;
        st = queues.wait(batch, kMoeWaitTimeoutMs, info);
        if (st.code == Status::Code::Timeout) {
            queues.forget(batch, task);
        }
    }
    releaseAll(pool, temps, task);
    st.task = std::string(task);
    return st;
}

Status moe_swiglu(PipelineCache& cache, QueueSet& queues, BufferId gate, BufferId up,
                  BufferId y, std::uint32_t total, std::string_view task) {
    if (total == 0) {
        return invalidArgument(task, "moe_swiglu: total must be >= 1");
    }
    if (gate == 0 || up == 0 || y == 0) {
        return invalidArgument(task, "moe_swiglu: gate/up/y buffer id must be non-zero");
    }
    if (gate == up || gate == y || up == y) {
        return invalidArgument(task, "moe_swiglu: gate, up and y must be distinct buffers");
    }
    unsigned char bytes[4];
    storeU32(bytes, 0, total);
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(gate, Access::Read));
    args.push_back(bufferArg(up, Access::Read));
    args.push_back(bufferArg(y, Access::Write));
    return submitAndWait(cache, queues, kMoeSwigluMsl, "q4_moe_swiglu", std::move(args), bytes,
                         sizeof(bytes), linearDispatch(total), task);
}

Status moe_shexp_gate(PipelineCache& cache, QueueSet& queues, BufferId cur, BufferId gate_inp,
                      BufferId sig, std::uint32_t n_embd, std::uint32_t tokens,
                      std::string_view task) {
    if (n_embd == 0 || n_embd > 8192) {
        return invalidArgument(task, "moe_shexp_gate: n_embd must be in [1, 8192]");
    }
    if (tokens == 0 || tokens > 2097152u) {
        return invalidArgument(task, "moe_shexp_gate: tokens must be in [1, 2097152]");
    }
    if (static_cast<std::uint64_t>(tokens) * n_embd > 0xFFFFFFFFull) {
        return invalidArgument(task, "moe_shexp_gate: tokens*n_embd exceeds 2^32-1");
    }
    if (cur == 0 || gate_inp == 0 || sig == 0) {
        return invalidArgument(task, "moe_shexp_gate: cur/gate_inp/sig buffer id must be non-zero");
    }
    if (cur == gate_inp || cur == sig || gate_inp == sig) {
        return invalidArgument(task, "moe_shexp_gate: cur, gate_inp and sig must be distinct");
    }
    unsigned char bytes[8];
    storeU32(bytes, 0, n_embd);
    storeU32(bytes, 4, tokens);
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(cur, Access::Read));
    args.push_back(bufferArg(gate_inp, Access::Read));
    args.push_back(bufferArg(sig, Access::Write));
    return submitAndWait(cache, queues, kMoeShexpGateMsl, "q4_moe_shexp_gate", std::move(args),
                         bytes, sizeof(bytes), linearDispatch(tokens), task);
}

Status moe_merge(PipelineCache& cache, QueueSet& queues, BufferId down, BufferId weights,
                 BufferId shared_val, BufferId sig, BufferId out, std::uint32_t n_embd,
                 std::uint32_t n_used, std::uint32_t tokens, std::string_view task) {
    if (n_embd == 0 || n_embd > 1048576u) {
        return invalidArgument(task, "moe_merge: n_embd must be in [1, 1048576]");
    }
    if (n_used == 0) {
        return invalidArgument(task, "moe_merge: n_used must be >= 1");
    }
    if (tokens == 0 || tokens > 2097152u) {
        return invalidArgument(task, "moe_merge: tokens must be in [1, 2097152]");
    }
    const std::uint64_t total = static_cast<std::uint64_t>(tokens) * n_embd;
    const std::uint64_t slots = static_cast<std::uint64_t>(tokens) * n_used;
    if (total > 0xFFFFFFFFull || slots * n_embd > 0xFFFFFFFFull || slots > 0xFFFFFFFFull) {
        return invalidArgument(task, "moe_merge: element count exceeds 2^32-1");
    }
    if (down == 0 || weights == 0 || shared_val == 0 || sig == 0 || out == 0) {
        return invalidArgument(task, "moe_merge: buffer id must be non-zero");
    }
    if (down == weights || down == shared_val || down == sig || down == out ||
        weights == shared_val || weights == sig || weights == out || shared_val == sig ||
        shared_val == out || sig == out) {
        return invalidArgument(task, "moe_merge: down/weights/shared_val/sig/out must be distinct");
    }
    unsigned char bytes[16];
    storeU32(bytes, 0, n_embd);
    storeU32(bytes, 4, n_used);
    storeU32(bytes, 8, tokens);
    storeU32(bytes, 12, 0);
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(down, Access::Read));
    args.push_back(bufferArg(weights, Access::Read));
    args.push_back(bufferArg(shared_val, Access::Read));
    args.push_back(bufferArg(sig, Access::Read));
    args.push_back(bufferArg(out, Access::Write));
    return submitAndWait(cache, queues, kMoeMergeMsl, "q4_moe_merge", std::move(args), bytes,
                         sizeof(bytes), linearDispatch(total), task);
}

}  // namespace rt
