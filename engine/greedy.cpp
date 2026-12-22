// engine/greedy.cpp —— F07.greedy.01 的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§1.4 / §4.7 / §8.1–§8.3 /
// §9.1 / §14.6 / §14.7；实现说明（分层、会话状态、decode 前向、错误码）见
// engine/greedy.hpp 的文件头注释。
#include "greedy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace engine {

const char* to_string(GreedyCode code) {
    switch (code) {
        case GreedyCode::Ok:
            return "OK";
        case GreedyCode::InvalidArgument:
            return "INVALID_ARGUMENT";
        case GreedyCode::IoError:
            return "IO_ERROR";
        case GreedyCode::RuntimeError:
            return "RUNTIME_ERROR";
        case GreedyCode::Cancelled:
            return "CANCELLED";
    }
    return "UNKNOWN";
}

namespace {

GreedyStatus okStatus(std::string_view task) {
    GreedyStatus st;
    st.task = std::string(task);
    return st;
}

GreedyStatus makeError(GreedyCode code, std::string stage, std::string object,
                       std::string_view task, std::string message) {
    GreedyStatus st;
    st.code = code;
    st.stage = std::move(stage);
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

GreedyStatus invalidArg(std::string object, std::string message, std::string_view task) {
    return makeError(GreedyCode::InvalidArgument, "engine", std::move(object), task,
                     std::move(message));
}

GreedyStatus runtimeError(const rt::Status& rs, std::string object, std::string_view task) {
    GreedyStatus st =
        makeError(GreedyCode::RuntimeError, "gpu", std::move(object), task, rs.message);
    st.runtime = rs;
    return st;
}

// DenseStatus / KvStatus → GreedyStatus（底层 rt 错误原样保留）。
GreedyStatus fromDense(const DenseStatus& ds, std::string_view task) {
    GreedyStatus st;
    st.stage = ds.stage;
    st.object = ds.object;
    st.task = std::string(task);
    st.message = ds.message;
    st.runtime = ds.runtime;
    switch (ds.code) {
        case DenseCode::Ok:
            st.code = GreedyCode::Ok;
            break;
        case DenseCode::InvalidArgument:
            st.code = GreedyCode::InvalidArgument;
            break;
        case DenseCode::IoError:
            st.code = GreedyCode::IoError;
            break;
        case DenseCode::RuntimeError:
            st.code = (ds.runtime.code == rt::Status::Code::Cancelled) ? GreedyCode::Cancelled
                                                                      : GreedyCode::RuntimeError;
            break;
    }
    return st;
}

GreedyStatus fromKv(const KvStatus& ks, std::string_view task) {
    return fromDense(dense_from_kv(ks, task), task);
}

}  // namespace

// ---- 纯逻辑：argmax / top-k / 状态 ----

std::uint32_t argmax_token(const float* logits, std::size_t count) {
    if (logits == nullptr || count == 0) {
        return 0;
    }
    // std::max_element：左到右扫描，用 `*best < *it` 比较，返回首个最大值
    // → 并列取最小 token id（§8.1）。
    const float* best = std::max_element(logits, logits + count);
    return static_cast<std::uint32_t>(best - logits);
}

std::vector<TopKEntry> top_k_tokens(const float* logits, std::size_t count, std::size_t k) {
    std::vector<TopKEntry> out;
    if (logits == nullptr || count == 0 || k == 0) {
        return out;
    }
    if (k > count) {
        k = count;
    }
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i].token = static_cast<std::uint32_t>(i);
        out[i].score = logits[i];
    }
    // 稳定排序：输入按 token id 升序；按分数降序稳定排序 → 同分保持 id 升序。
    std::stable_sort(out.begin(), out.end(),
                     [](const TopKEntry& a, const TopKEntry& b) { return a.score > b.score; });
    out.resize(k);
    return out;
}

bool GreedyState::append_token(std::string* err) {
    if (pending_token < 0) {
        if (err != nullptr) {
            *err = "无 pending_token（先采样再 append）";
        }
        return false;
    }
    if (pending_token > 0x7FFFFFFFLL) {
        if (err != nullptr) {
            *err = "pending_token 超出 int32 范围";
        }
        return false;
    }
    consumed_ids.push_back(static_cast<std::uint32_t>(pending_token));
    pending_token = -1;
    return true;
}

GreedyStatus run_generate_loop(const std::vector<std::uint32_t>& prompt_ids,
                               const GenerateOptions& options,
                               const InitialLogitsFn& initial_logits,
                               const DecodeLogitsFn& decode_logits, GenerateOutcome* out,
                               std::string_view task) {
    if (out == nullptr) {
        return invalidArg("out", "out 为空指针", task);
    }
    if (prompt_ids.empty()) {
        return invalidArg("prompt_ids", "空输入（add_bos=False，不暗补）", task);
    }
    if (options.max_tokens == 0) {
        return invalidArg("max_tokens", "max_tokens 必须 >= 1", task);
    }
    if (options.eos_id < 0) {
        return invalidArg("eos_id", "eos_id 必须 >= 0（缺省解析在调用方完成）", task);
    }
    if (!initial_logits) {
        return invalidArg("initial_logits", "initial_logits 回调为空", task);
    }
    if (!decode_logits) {
        return invalidArg("decode_logits", "decode_logits 回调为空", task);
    }

    GenerateOutcome result;
    result.prompt_tokens = static_cast<std::uint32_t>(prompt_ids.size());
    result.state.reset();
    result.state.consumed_ids = prompt_ids;

    std::vector<float> logits;
    GreedyStatus st = initial_logits(&logits);
    if (!st.ok()) {
        return st;
    }
    if (logits.empty()) {
        return invalidArg("logits", "logits 为空（vocab 维缺失）", task);
    }

    for (;;) {
        // 取消安全点：上一步 GPU 已完成、KV 无在途写入（§8.1）。
        if (options.should_cancel && options.should_cancel()) {
            result.finish_reason = "cancelled";
            break;
        }
        const std::uint32_t token = argmax_token(logits.data(), logits.size());
        const float score = logits[token];
        if (!options.ignore_eos && static_cast<std::int64_t>(token) == options.eos_id) {
            result.finish_reason = "eos";
            break;
        }
        GeneratedToken g;
        g.step = static_cast<std::uint32_t>(result.tokens.size());
        g.token = token;
        g.score = score;
        if (options.top_k > 0) {
            g.logits_top = top_k_tokens(logits.data(), logits.size(), options.top_k);
        }
        result.tokens.push_back(std::move(g));

        // pending_token = 刚采样、下一步才送入；append_token 把 pending 移入
        // consumed_ids（§8.1 / contracts.md:11）。
        result.state.pending_token = token;
        std::string appendErr;
        if (!result.state.append_token(&appendErr)) {
            return invalidArg("pending_token", appendErr, task);
        }
        if (result.tokens.size() >= options.max_tokens) {
            result.finish_reason = "length";
            break;
        }
        // 取消安全点：在把 token 送入 GPU 之前再查一次，避免多做一步。
        if (options.should_cancel && options.should_cancel()) {
            result.finish_reason = "cancelled";
            break;
        }
        st = decode_logits(token, &logits);
        if (!st.ok()) {
            return st;
        }
        if (logits.empty()) {
            return invalidArg("logits", "logits 为空（vocab 维缺失）", task);
        }
    }
    result.completion_tokens = static_cast<std::uint32_t>(result.tokens.size());
    *out = std::move(result);
    return okStatus(task);
}

// ---- GPU 执行：GreedyGenerator ----

struct GreedyGenerator::Impl {
    struct Buf {
        rt::BufferId id = 0;
        float* p = nullptr;
    };

    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    DenseWeights weights;
    LayerSessions sessions;

    // decode 临时缓冲（open 时分配，close 时释放；全部 Shared 存储，经
    // cpuPtr 做切片拷贝，与 dense.cpp 的暂存策略一致）。
    Buf stageA;    // 三块暂存：≥ max(2048, n_embd, n_heads*head_dim)
    Buf stageB;
    Buf stageC;
    Buf q;         // [n_heads * head_dim]
    Buf k;         // [n_kv_heads * head_dim]
    Buf v;         // [n_kv_heads * head_dim]
    Buf ctx;       // [n_heads * head_dim]
    Buf attnOut;   // [n_embd]
    Buf h1;        // [n_embd]
    Buf gate;      // [n_ff]
    Buf up;        // [n_ff]
    Buf act;       // [n_ff]
    Buf ffnOut;    // [n_embd]

    Impl() : device(), pool(device), queues(device, pool), cache(device) {}
};

namespace {

GreedyStatus allocFloats(rt::BufferPool& pool, std::size_t count, rt::BufferId* id, float** ptr,
                         std::string_view object, std::string_view task) {
    rt::BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>(count) * sizeof(float);
    desc.access = rt::Access::ReadWrite;
    rt::BufferId bid = 0;
    void* pointer = nullptr;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, bid, pointer, outBytes, task);
    if (st.code != rt::Status::Code::Ok) {
        return runtimeError(st, std::string(object), task);
    }
    *id = bid;
    *ptr = static_cast<float*>(pointer);
    return okStatus(task);
}

void releaseBuf(rt::BufferPool& pool, rt::BufferId* id, float** ptr) {
    if (*id != 0) {
        pool.release(*id, "engine.greedy.close");
        *id = 0;
    }
    *ptr = nullptr;
}

}  // namespace

GreedyGenerator::GreedyGenerator() : impl_(new Impl()) {}

GreedyGenerator::~GreedyGenerator() { close(); }

void GreedyGenerator::close() {
    if (!impl_) {
        return;
    }
    Impl& m = *impl_;
    close_layer_sessions(&m.sessions);
    releaseBuf(m.pool, &m.stageA.id, &m.stageA.p);
    releaseBuf(m.pool, &m.stageB.id, &m.stageB.p);
    releaseBuf(m.pool, &m.stageC.id, &m.stageC.p);
    releaseBuf(m.pool, &m.q.id, &m.q.p);
    releaseBuf(m.pool, &m.k.id, &m.k.p);
    releaseBuf(m.pool, &m.v.id, &m.v.p);
    releaseBuf(m.pool, &m.ctx.id, &m.ctx.p);
    releaseBuf(m.pool, &m.attnOut.id, &m.attnOut.p);
    releaseBuf(m.pool, &m.h1.id, &m.h1.p);
    releaseBuf(m.pool, &m.gate.id, &m.gate.p);
    releaseBuf(m.pool, &m.up.id, &m.up.p);
    releaseBuf(m.pool, &m.act.id, &m.act.p);
    releaseBuf(m.pool, &m.ffnOut.id, &m.ffnOut.p);
    release_dense_weights(m.pool, &m.weights);
    opened_ = false;
}

const rt::Device& GreedyGenerator::device() const { return impl_->device; }

std::uint32_t GreedyGenerator::position() const {
    if (!impl_ || impl_->sessions.layers.empty() || !impl_->sessions.layers[0]) {
        return 0;
    }
    return impl_->sessions.layers[0]->position();
}

GreedyStatus GreedyGenerator::open(const std::string& spec_path, const std::string& gguf_path,
                                   std::string_view task) {
    if (opened_) {
        return invalidArg("generator", "GreedyGenerator 已打开（先 close）", task);
    }
    if (spec_path.empty()) {
        return invalidArg("spec_path", "spec 路径为空", task);
    }
    if (gguf_path.empty()) {
        return invalidArg("gguf_path", "GGUF 路径为空", task);
    }
    Impl& m = *impl_;
    if (!m.device.available()) {
        return makeError(GreedyCode::RuntimeError, "gpu", "device", task,
                         "设备不可用: " + m.device.reason());
    }
    m.queues.createQueue(task);

    DenseStatus ds = load_dense_model(spec_path, gguf_path, &model_, task);
    if (!ds.ok()) {
        return fromDense(ds, task);
    }
    ds = load_dense_weights(m.pool, model_, &m.weights, task);
    if (!ds.ok()) {
        return fromDense(ds, task);
    }
    ds = open_layer_sessions(m.pool, m.cache, m.queues, model_, &m.sessions, task);
    if (!ds.ok()) {
        release_dense_weights(m.pool, &m.weights);
        return fromDense(ds, task);
    }

    const Layer0Geometry& g = model_.geometry;
    const std::uint32_t qWidth = g.n_heads * g.head_dim;
    const std::uint32_t kvWidth = g.n_kv_heads * g.head_dim;
    std::size_t stageCount = 2048;  // swiglu 分块宽度（§7.1.1）
    if (g.n_embd > stageCount) stageCount = g.n_embd;
    if (qWidth > stageCount) stageCount = qWidth;
    if (kvWidth > stageCount) stageCount = kvWidth;

    struct Req {
        std::size_t count;
        Impl::Buf* buf;
        const char* name;
    };
    const Req reqs[] = {
        {stageCount, &m.stageA, "buffers"},
        {stageCount, &m.stageB, "buffers"},
        {stageCount, &m.stageC, "buffers"},
        {qWidth, &m.q, "buffers"},
        {kvWidth, &m.k, "buffers"},
        {kvWidth, &m.v, "buffers"},
        {qWidth, &m.ctx, "buffers"},
        {g.n_embd, &m.attnOut, "buffers"},
        {g.n_embd, &m.h1, "buffers"},
        {g.n_ff, &m.gate, "buffers"},
        {g.n_ff, &m.up, "buffers"},
        {g.n_ff, &m.act, "buffers"},
        {g.n_embd, &m.ffnOut, "buffers"},
    };
    for (const Req& r : reqs) {
        const GreedyStatus st = allocFloats(m.pool, r.count, &r.buf->id, &r.buf->p, r.name, task);
        if (!st.ok()) {
            close();
            return st;
        }
    }
    opened_ = true;
    return okStatus(task);
}

GreedyStatus GreedyGenerator::reset(std::string_view task) {
    if (!opened_) {
        return invalidArg("generator", "GreedyGenerator 未打开", task);
    }
    const DenseStatus ds = clear_layer_sessions(impl_->sessions, task);
    if (!ds.ok()) {
        return fromDense(ds, task);
    }
    return okStatus(task);
}

GreedyStatus GreedyGenerator::prefill(const std::vector<std::uint32_t>& ids,
                                      std::vector<float>* logits, std::string_view task) {
    if (!opened_) {
        return invalidArg("generator", "GreedyGenerator 未打开", task);
    }
    if (logits == nullptr) {
        return invalidArg("logits", "logits 为空指针", task);
    }
    if (ids.empty()) {
        return invalidArg("ids", "空输入（add_bos=False，不暗补）", task);
    }
    Impl& m = *impl_;
    const Layer0Geometry& g = model_.geometry;
    if (ids.size() > g.context_length) {
        return invalidArg("ids", "prompt 长度 " + std::to_string(ids.size()) +
                                     " 超过 context_length " + std::to_string(g.context_length),
                          task);
    }
    if (position() != 0) {
        return invalidArg("position", "prefill 要求空会话（position=0）；先 reset()", task);
    }
    const std::uint32_t n = static_cast<std::uint32_t>(ids.size());
    std::vector<float> emb(static_cast<std::size_t>(n) * g.n_embd, 0.0f);
    DenseStatus ds = gather_embedding(model_, ids.data(), n, emb.data(), task);
    if (!ds.ok()) {
        return fromDense(ds, task);
    }
    std::vector<float> hidden(static_cast<std::size_t>(n) * g.n_embd, 0.0f);
    const std::uint32_t nLayers = static_cast<std::uint32_t>(model_.layers.size());
    ds = run_layers(m.cache, m.queues, m.pool, model_, m.weights, m.sessions, emb.data(),
                    emb.size(), n, nLayers, hidden.data(), hidden.size(), {}, task);
    if (!ds.ok()) {
        return fromDense(ds, task);
    }
    const std::size_t vocab = g.vocab_size;
    std::vector<float> all(static_cast<std::size_t>(n) * vocab, 0.0f);
    ds = run_final(m.cache, m.queues, m.pool, model_, m.weights, hidden.data(), n, all.data(),
                   nullptr, task);
    if (!ds.ok()) {
        return fromDense(ds, task);
    }
    logits->assign(all.begin() + static_cast<std::ptrdiff_t>((n - 1) * vocab),
                   all.begin() + static_cast<std::ptrdiff_t>(n * vocab));
    return okStatus(task);
}

GreedyStatus GreedyGenerator::decode_step(std::uint32_t token, std::vector<float>* logits,
                                          std::string_view task) {
    if (!opened_) {
        return invalidArg("generator", "GreedyGenerator 未打开", task);
    }
    if (logits == nullptr) {
        return invalidArg("logits", "logits 为空指针", task);
    }
    Impl& m = *impl_;
    const Layer0Geometry& g = model_.geometry;
    if (m.sessions.layers.empty()) {
        return invalidArg("sessions", "无 KV 会话", task);
    }
    const std::uint32_t pos = m.sessions.layers[0]->position();
    for (std::size_t l = 1; l < m.sessions.layers.size(); ++l) {
        if (m.sessions.layers[l]->position() != pos) {
            return makeError(GreedyCode::RuntimeError, "engine", "sessions", task,
                             "28 层 KvSession 的 position 不一致（layer 0 = " +
                                 std::to_string(pos) + "，layer " + std::to_string(l) + " = " +
                                 std::to_string(m.sessions.layers[l]->position()) + "）");
        }
    }
    if (pos == 0) {
        return invalidArg("position", "decode 要求先 prefill（position >= 1）", task);
    }
    if (pos >= g.context_length) {
        return invalidArg("position", "position " + std::to_string(pos) +
                                          " 已达 context_length " + std::to_string(g.context_length),
                          task);
    }
    if (static_cast<std::uint64_t>(token) >= g.vocab_size) {
        return invalidArg("token", "token id " + std::to_string(token) + " 越界（vocab_size=" +
                                       std::to_string(g.vocab_size) + "）",
                          task);
    }

    std::vector<float> emb(g.n_embd, 0.0f);
    DenseStatus ds = gather_embedding(model_, &token, 1, emb.data(), task);
    if (!ds.ok()) {
        return fromDense(ds, task);
    }

    // ---- 28 层 T=1 decode 前向（与 dense.cpp run_layer_core 同一算子顺序） ----
    const std::uint32_t n_embd = g.n_embd;
    const std::uint32_t n_ff = g.n_ff;
    const std::uint32_t n_heads = g.n_heads;
    const std::uint32_t n_kv_heads = g.n_kv_heads;
    const std::uint32_t head_dim = g.head_dim;
    const std::uint32_t q_width = n_heads * head_dim;
    const std::uint32_t kv_width = n_kv_heads * head_dim;
    const float eps = g.rms_eps;
    const std::size_t embBytes = static_cast<std::size_t>(n_embd) * sizeof(float);

    std::vector<float> cur = emb;
    std::vector<float> next(n_embd, 0.0f);
    for (std::uint32_t l = 0; l < static_cast<std::uint32_t>(model_.layers.size()); ++l) {
        const LayerWeights& w = m.weights.layers[l];
        KvSession* session = m.sessions.layers[l].get();
        const std::string prefix = "layer." + std::to_string(l) + ".";
        auto gpuFail = [&](const rt::Status& rs, const char* op) {
            return runtimeError(rs, prefix + op, task);
        };

        // 1) attn_norm = rmsnorm(cur, eps) * w_attn_norm（n=n_embd）。
        std::memcpy(m.stageA.p, cur.data(), embBytes);
        rt::Status rs = rt::rmsnorm(m.cache, m.queues, m.stageA.id, m.stageB.id, w.attn_norm,
                                    n_embd, eps, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "rmsnorm");

        // 2) q/k/v 投影（T=1 走 gemv_q4_1）。
        rs = rt::gemv_q4_1(m.cache, m.queues, w.attn_q, m.stageB.id, m.q.id, n_embd, q_width,
                           nullptr, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "attn_q");
        rs = rt::gemv_q4_1(m.cache, m.queues, w.attn_k, m.stageB.id, m.k.id, n_embd, kv_width,
                           nullptr, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "attn_k");
        rs = rt::gemv_q4_1(m.cache, m.queues, w.attn_v, m.stageB.id, m.v.id, n_embd, kv_width,
                           nullptr, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "attn_v");

        // 3) q/k per-head RMSNorm（rope 之前，n=head_dim，权重 [head_dim] 按头广播）。
        for (std::uint32_t h = 0; h < n_heads; ++h) {
            const std::size_t off = static_cast<std::size_t>(h) * head_dim;
            std::memcpy(m.stageA.p, m.q.p + off, head_dim * sizeof(float));
            rs = rt::rmsnorm(m.cache, m.queues, m.stageA.id, m.stageB.id, w.attn_q_norm, head_dim,
                             eps, task);
            if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "attn_q_norm");
            std::memcpy(m.q.p + off, m.stageB.p, head_dim * sizeof(float));
        }
        for (std::uint32_t h = 0; h < n_kv_heads; ++h) {
            const std::size_t off = static_cast<std::size_t>(h) * head_dim;
            std::memcpy(m.stageA.p, m.k.p + off, head_dim * sizeof(float));
            rs = rt::rmsnorm(m.cache, m.queues, m.stageA.id, m.stageB.id, w.attn_k_norm, head_dim,
                             eps, task);
            if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "attn_k_norm");
            std::memcpy(m.k.p + off, m.stageB.p, head_dim * sizeof(float));
        }

        // 4) RoPE（全 head_dim 维 NEOX；sections 退化 [head_dim/2,0,0,0]，
        //    pos = 该层会话的 position；§6.1 / §14.2）。
        rt::RopeParams rp;
        rp.n_heads = n_heads;
        rp.head_dim = head_dim;
        rp.n_dims_rot = head_dim;
        rp.freq_base = g.rope_freq_base;
        rp.sections = {head_dim / 2u, 0u, 0u, 0u};
        rp.pos = {pos, pos, pos, pos};
        std::memcpy(m.stageA.p, m.q.p, static_cast<std::size_t>(q_width) * sizeof(float));
        rs = rt::rope(m.cache, m.queues, m.stageA.id, m.stageB.id, rp, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "rope_q");
        std::memcpy(m.q.p, m.stageB.p, static_cast<std::size_t>(q_width) * sizeof(float));
        rt::RopeParams rk = rp;
        rk.n_heads = n_kv_heads;
        std::memcpy(m.stageA.p, m.k.p, static_cast<std::size_t>(kv_width) * sizeof(float));
        rs = rt::rope(m.cache, m.queues, m.stageA.id, m.stageB.id, rk, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "rope_k");
        std::memcpy(m.k.p, m.stageB.p, static_cast<std::size_t>(kv_width) * sizeof(float));

        // 5) 单步因果注意力：KvSession::append_decode 把 k/v 拷进 kv_state[pos]
        //    并算 out（F05）。
        const KvStatus ks =
            session->append_decode(m.q.id, m.k.id, m.v.id, m.ctx.id, task);
        if (!ks.ok()) {
            GreedyStatus st = fromKv(ks, task);
            st.object = prefix + st.object;
            return st;
        }

        // 6) attn_output 投影 + residual（h1 = cur + attn_out）。
        rs = rt::gemv_q4_1(m.cache, m.queues, w.attn_output, m.ctx.id, m.attnOut.id, q_width,
                           n_embd, nullptr, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "attn_output");
        std::memcpy(m.stageA.p, cur.data(), embBytes);
        std::memcpy(m.stageB.p, m.attnOut.p, embBytes);
        rs = rt::residual(m.cache, m.queues, m.stageA.id, m.stageB.id, m.stageC.id, n_embd, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "residual_attn");
        std::memcpy(m.h1.p, m.stageC.p, embBytes);

        // 7) ffn_norm = rmsnorm(h1, eps) * w_ffn_norm。
        std::memcpy(m.stageA.p, m.h1.p, embBytes);
        rs = rt::rmsnorm(m.cache, m.queues, m.stageA.id, m.stageB.id, w.ffn_norm, n_embd, eps,
                         task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "ffn_norm");

        // 8) gate/up 投影 + 分块 swiglu（§7.1.1：n_ff=2560 → [0,2048)+[2048,2560)）。
        rs = rt::gemv_q4_1(m.cache, m.queues, w.ffn_gate, m.stageB.id, m.gate.id, n_embd, n_ff,
                           nullptr, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "ffn_gate");
        rs = rt::gemv_q4_1(m.cache, m.queues, w.ffn_up, m.stageB.id, m.up.id, n_embd, n_ff,
                           nullptr, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "ffn_up");
        for (std::uint32_t off = 0; off < n_ff; off += 2048) {
            const std::uint32_t len = (n_ff - off) < 2048 ? (n_ff - off) : 2048;
            std::memcpy(m.stageA.p, m.gate.p + off, len * sizeof(float));
            std::memcpy(m.stageB.p, m.up.p + off, len * sizeof(float));
            rs = rt::swiglu(m.cache, m.queues, m.stageA.id, m.stageB.id, m.stageC.id, len, task);
            if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "swiglu");
            std::memcpy(m.act.p + off, m.stageC.p, len * sizeof(float));
        }

        // 9) down 投影 + residual（next = h1 + ffn_out）。
        rs = rt::gemv_q4_1(m.cache, m.queues, w.ffn_down, m.act.id, m.ffnOut.id, n_ff, n_embd,
                           nullptr, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "ffn_down");
        std::memcpy(m.stageA.p, m.h1.p, embBytes);
        std::memcpy(m.stageB.p, m.ffnOut.p, embBytes);
        rs = rt::residual(m.cache, m.queues, m.stageA.id, m.stageB.id, m.stageC.id, n_embd, task);
        if (rs.code != rt::Status::Code::Ok) return gpuFail(rs, "residual_ffn");
        std::memcpy(next.data(), m.stageC.p, embBytes);
        cur.swap(next);
    }

    // 最终 norm + 输出头（tied token_embd；F06.03 run_final，T=1 走 gemv_q4_1）。
    const std::size_t vocab = g.vocab_size;
    logits->assign(vocab, 0.0f);
    const DenseStatus fs =
        run_final(m.cache, m.queues, m.pool, model_, m.weights, cur.data(), 1, logits->data(),
                  nullptr, task);
    if (!fs.ok()) {
        return fromDense(fs, task);
    }
    return okStatus(task);
}

GreedyStatus GreedyGenerator::generate(const std::vector<std::uint32_t>& prompt_ids,
                                       const GenerateOptions& options, GenerateOutcome* out,
                                       std::string_view task) {
    if (!opened_) {
        return invalidArg("generator", "GreedyGenerator 未打开", task);
    }
    GreedyStatus st = reset(task);
    if (!st.ok()) {
        return st;
    }
    const InitialLogitsFn initial = [this, &prompt_ids, task](std::vector<float>* logits) {
        return this->prefill(prompt_ids, logits, task);
    };
    const DecodeLogitsFn decode = [this, task](std::uint32_t token, std::vector<float>* logits) {
        return this->decode_step(token, logits, task);
    };
    return run_generate_loop(prompt_ids, options, initial, decode, out, task);
}

}  // namespace engine
