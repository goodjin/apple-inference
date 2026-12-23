// engine/qwen4exp_qsa.cpp —— G05.index 的 engine 调度实现（纯 C++20）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2、§7.2 G05 行、§10.1-③⑧、
// §10.2-⑱⑳；参照 gguf/scalar/qwen4exp_qsa.py（qsa_pool / qsa_score /
// qsa_expand_scores / qsa_top_k）。
//
// 分工：参数几何校验在 engine 层（失败 stage="engine"，不碰 GPU），通过后
// 转调 rt::qwen4exp_kernels_qsa（GPU 内核 / 整数选择）；rt 的错误原样保存在
// QsaStatus::runtime，并按错误种类映射 QsaCode。
#include "qwen4exp_qsa.hpp"

#include "attention.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace engine {
namespace {

QsaStatus invalid(std::string object, std::string message, std::string_view task) {
    QsaStatus st;
    st.code = QsaCode::InvalidArgument;
    st.stage = "engine";
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

QsaStatus fromRuntime(const rt::Status& status, std::string object, std::string_view task) {
    if (status.code == rt::Status::Code::Ok) {
        return QsaStatus{};
    }
    QsaStatus st;
    st.code = status.code == rt::Status::Code::InvalidArgument ? QsaCode::InvalidArgument
                                                                : QsaCode::RuntimeError;
    st.stage = status.stage.empty() ? "engine" : status.stage;
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = status.message;
    st.runtime = status;
    return st;
}

bool validRatio(std::uint32_t ratio) {
    return ratio >= 1 && ratio <= rt::kQsaMaxRatio;
}

}  // namespace

const char* to_string(QsaCode code) {
    switch (code) {
        case QsaCode::Ok:
            return "OK";
        case QsaCode::InvalidArgument:
            return "INVALID_ARGUMENT";
        case QsaCode::RuntimeError:
            return "RUNTIME_ERROR";
    }
    return "UNKNOWN";
}

QsaStatus qsa_pool(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferId k_raw,
                   rt::BufferId pooled, std::uint32_t idx_dim, std::uint32_t n_kv,
                   std::uint32_t ratio, std::string_view task) {
    if (idx_dim == 0 || idx_dim > rt::kQsaMaxIdxDim) {
        return invalid("idx_dim", "qsa_pool: idx_dim must be in [1, 4096]", task);
    }
    if (!validRatio(ratio)) {
        return invalid("ratio", "qsa_pool: ratio must be in [1, 1024]", task);
    }
    if (n_kv == 0) {
        return invalid("n_kv", "qsa_pool: n_kv must be >= 1", task);
    }
    if (k_raw == pooled) {
        return invalid("k_raw", "qsa_pool: k_raw and pooled must be distinct buffers", task);
    }
    const rt::Status status =
        rt::qsa_pool(cache, queues, k_raw, pooled, idx_dim, n_kv, ratio, task);
    return fromRuntime(status, "k_raw", task);
}

QsaStatus qsa_score(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferId q,
                    rt::BufferId k_pooled, rt::BufferId score, std::uint32_t n_tokens,
                    std::uint32_t n_idx_h, std::uint32_t idx_dim, std::uint32_t n_blocks,
                    std::string_view task) {
    if (n_tokens == 0) {
        return invalid("n_tokens", "qsa_score: n_tokens must be >= 1", task);
    }
    if (n_idx_h == 0 || n_idx_h > rt::kQsaMaxHeads) {
        return invalid("n_idx_h", "qsa_score: n_idx_h must be in [1, 1024]", task);
    }
    if (idx_dim == 0 || idx_dim > rt::kQsaMaxIdxDim) {
        return invalid("idx_dim", "qsa_score: idx_dim must be in [1, 4096]", task);
    }
    if (n_blocks == 0) {
        return invalid("n_blocks", "qsa_score: n_blocks must be >= 1 (empty score set)", task);
    }
    if (q == k_pooled || q == score || k_pooled == score) {
        return invalid("q", "qsa_score: q, k_pooled and score must be distinct buffers", task);
    }
    const rt::Status status =
        rt::qsa_score(cache, queues, q, k_pooled, score, n_tokens, n_idx_h, idx_dim, n_blocks,
                      task);
    return fromRuntime(status, "q", task);
}

QsaStatus qsa_expand_scores(const float* block_scores, std::uint32_t n_blocks,
                            std::uint32_t n_kv, float* expanded, std::uint32_t ratio,
                            float tail_bias, std::string_view task) {
    if (block_scores == nullptr || expanded == nullptr) {
        return invalid("expanded", "qsa_expand_scores: pointers must not be null", task);
    }
    if (n_kv == 0) {
        return invalid("n_kv", "qsa_expand_scores: n_kv must be >= 1", task);
    }
    if (!validRatio(ratio)) {
        return invalid("ratio", "qsa_expand_scores: ratio must be in [1, 1024]", task);
    }
    const std::uint32_t full = n_kv / ratio;
    if (n_blocks != full) {
        return invalid("n_blocks", "qsa_expand_scores: n_blocks must equal n_kv / ratio (" +
                                       std::to_string(full) + ")",
                       task);
    }
    if (!std::isfinite(tail_bias)) {
        return invalid("tail_bias", "qsa_expand_scores: tail_bias must be finite", task);
    }
    for (std::uint32_t b = 0; b < n_blocks; ++b) {
        if (std::isnan(block_scores[b])) {
            return invalid("block_scores",
                           "qsa_expand_scores: NaN block score at index " + std::to_string(b),
                           task);
        }
    }
    const std::uint32_t full_cells = full * ratio;
    for (std::uint32_t c = 0; c < n_kv; ++c) {
        expanded[c] = c < full_cells ? block_scores[c / ratio] : tail_bias;
    }
    return QsaStatus{};
}

QsaStatus qsa_top_k(const float* scores, std::uint32_t n_kv, std::vector<std::uint32_t>& out,
                    std::uint32_t top_k, std::uint32_t ratio, std::string_view task) {
    if (scores == nullptr) {
        return invalid("scores", "qsa_top_k: scores must not be null", task);
    }
    if (n_kv == 0) {
        return invalid("scores", "qsa_top_k: scores must not be empty (n_kv == 0)", task);
    }
    if (top_k == 0) {
        return invalid("top_k", "qsa_top_k: top_k must be >= 1", task);
    }
    if (!validRatio(ratio)) {
        return invalid("ratio", "qsa_top_k: ratio must be in [1, 1024]", task);
    }
    for (std::uint32_t i = 0; i < n_kv; ++i) {
        if (std::isnan(scores[i])) {
            return invalid("scores", "qsa_top_k: NaN score at index " + std::to_string(i), task);
        }
    }
    std::vector<std::uint32_t> selected;
    const rt::Status status = rt::qsa_top_k_select(scores, n_kv, top_k, ratio, selected, task);
    if (status.code != rt::Status::Code::Ok) {
        return fromRuntime(status, "scores", task);
    }
    out = std::move(selected);
    return QsaStatus{};
}

QsaStatus qsa_select(const float* block_scores, std::uint32_t n_blocks, std::uint32_t n_kv,
                     std::vector<std::uint32_t>& out, std::uint32_t top_k,
                     std::uint32_t ratio, float tail_bias, std::string_view task) {
    // 展开缓冲上限 2^20 个 cell（主模型 max_ctx 4096 远低于它）：防调用方传天文
    // 数字把 host 内存打爆；超限显式拒绝，不静默截断。
    constexpr std::uint32_t kMaxSelectCells = 1u << 20;
    if (n_kv == 0 || n_kv > kMaxSelectCells) {
        return invalid("n_kv", "qsa_select: n_kv must be in [1, 1048576]", task);
    }
    if (!validRatio(ratio)) {
        return invalid("ratio", "qsa_select: ratio must be in [1, 1024]", task);
    }
    if (top_k == 0) {
        return invalid("top_k", "qsa_select: top_k must be >= 1", task);
    }
    if (block_scores == nullptr) {
        return invalid("block_scores", "qsa_select: block_scores must not be null", task);
    }
    const std::uint32_t full = n_kv / ratio;
    if (n_blocks != full) {
        return invalid("n_blocks", "qsa_select: n_blocks must equal n_kv / ratio (" +
                                       std::to_string(full) + ")",
                       task);
    }
    std::vector<float> expanded(n_kv);
    QsaStatus st = qsa_expand_scores(block_scores, n_blocks, n_kv, expanded.data(), ratio,
                                     tail_bias, task);
    if (!st.ok()) {
        return st;
    }
    return qsa_top_k(expanded.data(), n_kv, out, top_k, ratio, task);
}


// ---- G06：QSA 稀疏注意力（引擎侧校验 + 转调 rt::attention_qsa_*） ----

namespace {

// 分层校验（评审 N1）：本函数与 runtime/attention.cpp:qsaValidate 规则重复
// 是**信任边界**（engine 拦 stage="engine"、runtime 拦 stage="queue"，两处
// 匿名 namespace 互不可见），重复有意为之；后续收敛归 G09。
QsaStatus validateSparseGeom(const char* fn, std::uint32_t n_heads, std::uint32_t n_kv_heads,
                             std::uint32_t head_dim, std::uint32_t max_ctx,
                             std::uint32_t top_width, float scale, std::string_view task) {
    if (n_heads == 0) {
        return invalid("n_heads", std::string(fn) + ": n_heads must be >= 1", task);
    }
    if (n_heads > 1024) {
        return invalid("n_heads", std::string(fn) + ": n_heads must be <= 1024", task);
    }
    if (n_kv_heads == 0) {
        return invalid("n_kv_heads", std::string(fn) + ": n_kv_heads must be >= 1", task);
    }
    if (n_kv_heads > n_heads) {
        return invalid("n_kv_heads", std::string(fn) + ": n_kv_heads must be <= n_heads", task);
    }
    if ((n_heads % n_kv_heads) != 0u) {
        return invalid("n_kv_heads",
                       std::string(fn) + ": n_heads must be divisible by n_kv_heads", task);
    }
    if (head_dim == 0) {
        return invalid("head_dim", std::string(fn) + ": head_dim must be >= 1", task);
    }
    if (head_dim > 256) {
        return invalid("head_dim", std::string(fn) + ": head_dim must be <= 256", task);
    }
    if (max_ctx == 0) {
        return invalid("max_ctx", std::string(fn) + ": max_ctx must be >= 1", task);
    }
    if (max_ctx > (1u << 24)) {
        return invalid("max_ctx", std::string(fn) + ": max_ctx must be <= 2^24", task);
    }
    if (top_width == 0) {
        return invalid("top_width", std::string(fn) + ": top_width must be >= 1", task);
    }
    if (top_width > max_ctx) {
        return invalid("top_width", std::string(fn) + ": top_width must be <= max_ctx", task);
    }
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return invalid("kq_scale", std::string(fn) + ": kq_scale must be a finite positive number",
                       task);
    }
    return QsaStatus{};
}

bool distinctIds(const rt::BufferId* ids, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            if (ids[i] == ids[j]) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

QsaStatus qsa_sparse_attn(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferId q,
                          rt::BufferId k, rt::BufferId v, rt::BufferId kv_state,
                          rt::BufferId top_k, rt::BufferId out, std::uint32_t n_heads,
                          std::uint32_t n_kv_heads, std::uint32_t head_dim,
                          std::uint32_t max_ctx, std::uint32_t pos_start,
                          std::uint32_t seq_len, std::uint32_t top_width, float kq_scale,
                          std::string_view task) {
    const char* fn = "qsa_sparse_attn";
    QsaStatus st =
        validateSparseGeom(fn, n_heads, n_kv_heads, head_dim, max_ctx, top_width, kq_scale, task);
    if (!st.ok()) {
        return st;
    }
    if (seq_len == 0) {
        return invalid("seq_len", "qsa_sparse_attn: seq_len must be >= 1", task);
    }
    const std::uint64_t pos_end =
        static_cast<std::uint64_t>(pos_start) + static_cast<std::uint64_t>(seq_len);
    if (pos_end > static_cast<std::uint64_t>(max_ctx)) {
        return invalid("pos_start",
                       "qsa_sparse_attn: pos_start + seq_len must be <= max_ctx", task);
    }
    const rt::BufferId ids[6] = {q, k, v, kv_state, top_k, out};
    if (!distinctIds(ids, 6)) {
        return invalid("q", "qsa_sparse_attn: q, k, v, kv_state, top_k and out must be distinct",
                       task);
    }
    const rt::Status status = rt::attention_qsa_prefill(
        cache, queues, q, k, v, kv_state, top_k, out, n_heads, n_kv_heads, head_dim, max_ctx,
        pos_start, seq_len, top_width, kq_scale, task);
    return fromRuntime(status, "q", task);
}

QsaStatus qsa_sparse_attn_decode(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferId q,
                                 rt::BufferId kv_state, rt::BufferId top_k, rt::BufferId out,
                                 std::uint32_t n_heads, std::uint32_t n_kv_heads,
                                 std::uint32_t head_dim, std::uint32_t max_ctx,
                                 std::uint32_t pos, std::uint32_t top_width, float kq_scale,
                                 std::string_view task) {
    const char* fn = "qsa_sparse_attn_decode";
    QsaStatus st =
        validateSparseGeom(fn, n_heads, n_kv_heads, head_dim, max_ctx, top_width, kq_scale, task);
    if (!st.ok()) {
        return st;
    }
    if (pos >= max_ctx) {
        return invalid("pos", "qsa_sparse_attn_decode: pos must be < max_ctx", task);
    }
    const rt::BufferId ids[4] = {q, kv_state, top_k, out};
    if (!distinctIds(ids, 4)) {
        return invalid("q", "qsa_sparse_attn_decode: q, kv_state, top_k and out must be distinct",
                       task);
    }
    const rt::Status status = rt::attention_qsa_decode(
        cache, queues, q, kv_state, top_k, out, n_heads, n_kv_heads, head_dim, max_ctx, pos,
        top_width, kq_scale, task);
    return fromRuntime(status, "q", task);
}

}  // namespace engine
