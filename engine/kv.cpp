// engine/kv.cpp —— F05.kv.01 的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§6.3、§6.4、§9.1、§11.2。
// 详细方案（KV 布局、decode 写 KV 的拷贝内核、clear 选 0、失败 / 取消 /
// Timeout 语义）见 engine/kv.hpp 的文件头注释。
#include "kv.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace engine {
namespace {

constexpr std::uint32_t kKvMaxHeads = 1024;
constexpr std::uint32_t kKvMaxHeadDim = 256;
constexpr std::uint32_t kKvMaxCtx = 1u << 24;
constexpr std::uint64_t kKvMaxUintIndex = 0xFFFFFFFFull;

// ---- MSL：decode 的 KV 追加拷贝内核 ----
// grid = {n_kv_heads, 1, 1}、threads = {head_dim, 1, 1}；线程 (kvh, d) 把
// k[kvh, d] / v[kvh, d] 逐位拷进 kv_state[K/V, kvh, pos, d]。
// 参数块 16 字节（小端，与 E04 / F04 同惯例）：
//   offset 0  n_kv_heads u32
//   offset 4  head_dim   u32
//   offset 8  max_ctx    u32
//   offset 12 pos        u32
constexpr const char* kKvAppendMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint f05_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void kv_append_main(device const float* k [[buffer(0)]],
                           device const float* v [[buffer(1)]],
                           device float* kv [[buffer(2)]],
                           device const uchar* pbuf [[buffer(3)]],
                           uint3 tgid [[threadgroup_position_in_grid]],
                           uint3 tpos [[thread_position_in_threadgroup]]) {
    const uint n_kv_heads = f05_load_u32(pbuf, 0);
    const uint head_dim = f05_load_u32(pbuf, 4);
    const uint max_ctx = f05_load_u32(pbuf, 8);
    const uint pos = f05_load_u32(pbuf, 12);
    const uint kvh = tgid.x;
    const uint d = tpos.x;
    if (kvh >= n_kv_heads || d >= head_dim) {
        return;
    }
    const uint src = kvh * head_dim + d;
    kv[(kvh * max_ctx + pos) * head_dim + d] = k[src];
    kv[((n_kv_heads + kvh) * max_ctx + pos) * head_dim + d] = v[src];
}
)METAL";

struct KvAppendParamBlock {
    std::uint32_t n_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t max_ctx = 0;
    std::uint32_t pos = 0;
};
static_assert(sizeof(KvAppendParamBlock) == 16, "参数块必须是 16 字节");
static_assert(offsetof(KvAppendParamBlock, n_kv_heads) == 0, "n_kv_heads 必须在 offset 0");
static_assert(offsetof(KvAppendParamBlock, head_dim) == 4, "head_dim 必须在 offset 4");
static_assert(offsetof(KvAppendParamBlock, max_ctx) == 8, "max_ctx 必须在 offset 8");
static_assert(offsetof(KvAppendParamBlock, pos) == 12, "pos 必须在 offset 12");

KvStatus okStatus(std::string_view task) {
    KvStatus st;
    st.code = KvCode::Ok;
    st.task = std::string(task);
    return st;
}

KvStatus errorStatus(KvCode code, std::string object, std::string_view task,
                     std::string message) {
    KvStatus st;
    st.code = code;
    st.stage = "engine";
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

KvStatus fromRuntime(const rt::Status& rs, std::string object, std::string_view task) {
    KvStatus st = errorStatus(KvCode::RuntimeError, std::move(object), task, rs.message);
    st.runtime = rs;
    return st;
}

rt::KernelArgDesc bufferArg(rt::BufferId id, rt::Access access) {
    rt::KernelArgDesc arg;
    arg.kind = rt::KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

// 校验一个配置字段，返回出错对象名（空 = 通过）。
const char* validateConfig(const KvConfig& c) {
    if (c.n_heads == 0 || c.n_heads > kKvMaxHeads) {
        return "n_heads";
    }
    if (c.n_kv_heads == 0 || c.n_kv_heads > c.n_heads) {
        return "n_kv_heads";
    }
    if ((c.n_heads % c.n_kv_heads) != 0u) {
        return "n_kv_heads";
    }
    if (c.head_dim == 0 || c.head_dim > kKvMaxHeadDim) {
        return "head_dim";
    }
    if (c.max_ctx == 0 || c.max_ctx > kKvMaxCtx) {
        return "max_ctx";
    }
    if (!std::isfinite(c.scale) || c.scale <= 0.0f) {
        return "scale";
    }
    const std::uint64_t elements = 2ull * static_cast<std::uint64_t>(c.n_kv_heads) *
                                   static_cast<std::uint64_t>(c.max_ctx) *
                                   static_cast<std::uint64_t>(c.head_dim);
    if (elements > kKvMaxUintIndex) {
        return "max_ctx";
    }
    return "";
}

bool pairwiseDistinct(std::initializer_list<rt::BufferId> ids) {
    for (auto it = ids.begin(); it != ids.end(); ++it) {
        if (*it == 0) {
            return false;
        }
        for (auto jt = it + 1; jt != ids.end(); ++jt) {
            if (*it == *jt) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

const char* to_string(KvCode code) {
    switch (code) {
        case KvCode::Ok:
            return "OK";
        case KvCode::InvalidArgument:
            return "INVALID_ARGUMENT";
        case KvCode::CapacityExceeded:
            return "CAPACITY_EXCEEDED";
        case KvCode::RuntimeError:
            return "RUNTIME_ERROR";
    }
    return "UNKNOWN";
}

KvSession::KvSession(rt::BufferPool& pool, rt::PipelineCache& cache, rt::QueueSet& queues)
    : pool_(pool), cache_(cache), queues_(queues) {}

KvSession::~KvSession() {
    close();
}

KvStatus KvSession::open(const KvConfig& config, std::string_view task) {
    if (kv_state_ != 0) {
        return errorStatus(KvCode::InvalidArgument, "session", task,
                           "session already open; call close() before re-opening");
    }
    const char* badField = validateConfig(config);
    if (badField[0] != '\0') {
        return errorStatus(KvCode::InvalidArgument, badField, task,
                           std::string("invalid kv config field: ") + badField);
    }
    const std::uint64_t elements = 2ull * static_cast<std::uint64_t>(config.n_kv_heads) *
                                   static_cast<std::uint64_t>(config.max_ctx) *
                                   static_cast<std::uint64_t>(config.head_dim);
    rt::BufferDesc desc;
    desc.bytes = elements * sizeof(float);
    desc.access = rt::Access::ReadWrite;
    rt::BufferId id = 0;
    void* pointer = nullptr;
    rt::Bytes outBytes = 0;
    const rt::Status alloc = pool_.allocate(desc, id, pointer, outBytes, task);
    if (alloc.code != rt::Status::Code::Ok) {
        return fromRuntime(alloc, "kv_state", task);
    }
    config_ = config;
    kv_state_ = id;
    cpu_ = static_cast<float*>(pointer);
    elements_ = elements;
    position_ = 0;
    inflight_.store(false);
    std::memset(cpu_, 0, static_cast<std::size_t>(desc.bytes));
    return okStatus(task);
}

KvStatus KvSession::clear(std::string_view task) {
    if (kv_state_ == 0) {
        return errorStatus(KvCode::InvalidArgument, "session", task, "session is not open");
    }
    if (inflight_.load()) {
        return errorStatus(KvCode::RuntimeError, "session", task,
                           "GPU write may still be in flight (append running or previous "
                           "Timeout); clear() rejected, create a new session");
    }
    std::memset(cpu_, 0, static_cast<std::size_t>(elements_ * sizeof(float)));
    position_ = 0;
    return okStatus(task);
}

void KvSession::close() {
    if (kv_state_ != 0) {
        pool_.release(kv_state_, "engine.kv.close");
        kv_state_ = 0;
    }
    cpu_ = nullptr;
    elements_ = 0;
    position_ = 0;
    inflight_.store(false);
}

KvStatus KvSession::copyKvAppend(rt::BufferId k, rt::BufferId v, std::uint32_t pos,
                                 std::string_view task) {
    rt::Kernel kernel;
    rt::Status st = cache_.get(kKvAppendMsl, "kv_append_main", rt::CompileOptions{}, kernel);
    if (st.code != rt::Status::Code::Ok) {
        st.task = std::string(task);
        return fromRuntime(st, "kv_state", task);
    }

    KvAppendParamBlock block;
    block.n_kv_heads = config_.n_kv_heads;
    block.head_dim = config_.head_dim;
    block.max_ctx = config_.max_ctx;
    block.pos = pos;
    unsigned char paramBytes[sizeof(KvAppendParamBlock)];
    std::memcpy(paramBytes, &block, sizeof(paramBytes));

    std::vector<rt::KernelArgDesc> args;
    args.push_back(bufferArg(k, rt::Access::Read));
    args.push_back(bufferArg(v, rt::Access::Read));
    args.push_back(bufferArg(kv_state_, rt::Access::ReadWrite));
    rt::KernelArgDesc param;
    param.kind = rt::KernelArgDesc::Kind::ConstBytes;
    param.buffer = 0;
    param.access = rt::Access::Read;
    param.bytes = paramBytes;
    param.byteLen = static_cast<rt::Bytes>(sizeof(paramBytes));
    args.push_back(param);

    rt::Dispatch dispatch;
    dispatch.groupsPerGrid[0] = config_.n_kv_heads;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = config_.head_dim;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;

    rt::BatchId batch = 0;
    st = queues_.submit(1, args, kernel, dispatch, batch, task);
    if (st.code != rt::Status::Code::Ok) {
        st.task = std::string(task);
        return fromRuntime(st, "kv_state", task);
    }

    rt::BatchInfo info;
    st = queues_.wait(batch, rt::kAttentionWaitTimeoutMs, info);
    if (st.code == rt::Status::Code::Timeout) {
        // 批次仍在途、未 forget；GPU 可能继续写 kv_state。调用方置 inflight。
        st.task = std::string(task);
        return fromRuntime(st, "kv_state", task);
    }
    queues_.forget(batch, task);
    if (st.code != rt::Status::Code::Ok) {
        st.task = std::string(task);
        return fromRuntime(st, "kv_state", task);
    }
    return okStatus(task);
}

KvStatus KvSession::append_prefill(rt::BufferId q, rt::BufferId k, rt::BufferId v,
                                   rt::BufferId out, std::uint32_t seq_len,
                                   std::string_view task) {
    if (kv_state_ == 0) {
        return errorStatus(KvCode::InvalidArgument, "session", task, "session is not open");
    }
    if (inflight_.load()) {
        return errorStatus(KvCode::RuntimeError, "session", task,
                           "GPU write may still be in flight (append running or previous "
                           "Timeout); create a new session");
    }
    if (seq_len == 0) {
        return errorStatus(KvCode::InvalidArgument, "seq_len", task,
                           "seq_len must be >= 1");
    }
    // 长度检查先于任何 GPU 提交（旧状态逐位不变）。
    const std::uint64_t end = static_cast<std::uint64_t>(position_) +
                              static_cast<std::uint64_t>(seq_len);
    if (end > static_cast<std::uint64_t>(config_.max_ctx)) {
        return errorStatus(KvCode::CapacityExceeded, "position", task,
                           "CAPACITY_EXCEEDED: position " + std::to_string(position_) +
                               " + seq_len " + std::to_string(seq_len) + " > max_ctx " +
                               std::to_string(config_.max_ctx));
    }
    if (!pairwiseDistinct({q, k, v, out, kv_state_})) {
        return errorStatus(KvCode::InvalidArgument, "buffers", task,
                           "q, k, v, out and kv_state must be non-zero and pairwise distinct");
    }

    // 进入 GPU 提交阶段：inflight 置真，直到确认真实完成（非 Timeout 返回）。
    inflight_.store(true);
    const rt::Status rs = rt::attention_prefill(
        cache_, queues_, q, k, v, kv_state_, out, config_.n_heads, config_.n_kv_heads,
        config_.head_dim, config_.max_ctx, position_, seq_len, config_.scale, task);
    if (rs.code != rt::Status::Code::Ok) {
        if (rs.code != rt::Status::Code::Timeout) {
            // wait 已等到真实完成（Cancelled / Failed / 提交前拒收）：无在途写入。
            inflight_.store(false);
        }
        return fromRuntime(rs, "kv_state", task);
    }
    inflight_.store(false);
    position_ += seq_len;
    return okStatus(task);
}

KvStatus KvSession::append_decode(rt::BufferId q, rt::BufferId k, rt::BufferId v,
                                  rt::BufferId out, std::string_view task) {
    if (kv_state_ == 0) {
        return errorStatus(KvCode::InvalidArgument, "session", task, "session is not open");
    }
    if (inflight_.load()) {
        return errorStatus(KvCode::RuntimeError, "session", task,
                           "GPU write may still be in flight (append running or previous "
                           "Timeout); create a new session");
    }
    if (position_ >= config_.max_ctx) {
        return errorStatus(KvCode::CapacityExceeded, "position", task,
                           "CAPACITY_EXCEEDED: position " + std::to_string(position_) +
                               " >= max_ctx " + std::to_string(config_.max_ctx));
    }
    if (!pairwiseDistinct({q, k, v, out, kv_state_})) {
        return errorStatus(KvCode::InvalidArgument, "buffers", task,
                           "q, k, v, out and kv_state must be non-zero and pairwise distinct");
    }

    // 进入 GPU 提交阶段：inflight 置真，直到确认真实完成（非 Timeout 返回）。
    inflight_.store(true);
    // 1) 把本步 k/v 逐位拷进 kv_state[position]（GPU 拷贝内核，等真实完成）。
    KvStatus copy = copyKvAppend(k, v, position_, task);
    if (!copy.ok()) {
        if (copy.runtime.code != rt::Status::Code::Timeout) {
            inflight_.store(false);
        }
        return copy;
    }
    // 2) 单步因果注意力：attention_decode 只读 kv_state[0..position]。
    const rt::Status rs = rt::attention_decode(
        cache_, queues_, q, kv_state_, out, config_.n_heads, config_.n_kv_heads,
        config_.head_dim, config_.max_ctx, position_, config_.scale, task);
    if (rs.code != rt::Status::Code::Ok) {
        if (rs.code != rt::Status::Code::Timeout) {
            inflight_.store(false);
        }
        return fromRuntime(rs, "kv_state", task);
    }
    inflight_.store(false);
    position_ += 1;
    return okStatus(task);
}

}  // namespace engine
