// engine/qwen4exp_ple.cpp —— G02：PLE n-gram 哈希（CPU）+ 注入图（GPU）实现。
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.4 / §5.2 / §7.2 G02。
// 参照（冻结）：gguf/scalar/qwen4exp_ple.py。权威源码：qwen4exp.cpp:1066-1127 /
// 1206-1294（本机 llama.cpp 树，2026-12-23 复核）。
//
// 注入图只做组合：key/value 投影走 E06 gemm（gemm_apply 按 dtype 分派），三路
// 分组归一走 rt::grouped_rmsnorm，signed-sqrt 门走 rt::ple_gate，value 加权走
// rt::ple_gated，卷积与历史滚动走 rt::ple_conv / rt::ple_conv_history，
// 三路相加走 rt::ple_add3。公式不在本文件重写。
#include "qwen4exp_ple.hpp"
#include "profile.hpp"

#include "qwen4exp_kernels_hc.hpp"

#include <cstddef>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace engine {
namespace {

Qwen4expStatus okStatus(std::string_view task) {
    Qwen4expStatus st;
    st.task = std::string(task);
    return st;
}

Qwen4expStatus invalidArg(std::string object, std::string message, std::string_view task) {
    Qwen4expStatus st;
    st.code = Qwen4expCode::InvalidArgument;
    st.stage = "engine";
    st.object = std::move(object);
    st.message = std::move(message);
    st.task = std::string(task);
    return st;
}

Qwen4expStatus runtimeError(const rt::Status& rtStatus, std::string object,
                            std::string_view task) {
    Qwen4expStatus st;
    st.code = Qwen4expCode::RuntimeError;
    st.stage = "engine";
    st.object = std::move(object);
    st.message = "runtime: " + rtStatus.message;
    st.task = std::string(task);
    st.runtime = rtStatus;
    return st;
}

struct TempAlloc {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;

    ~TempAlloc() {
        if (pool != nullptr) {
            for (rt::BufferId id : ids) {
                if (id != 0) {
                    pool->release(id, "engine.qwen4exp.tmp");
                }
            }
        }
    }

    Qwen4expStatus allocFloats(std::uint64_t count, rt::BufferId* outId, const char* object,
                               std::string_view task) {
        if (count == 0) {
            return invalidArg(object, "内部缓冲元素数为 0", task);
        }
        rt::BufferDesc desc;
        desc.bytes = static_cast<rt::Bytes>(count) * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* pointer = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = pool->allocate(desc, id, pointer, outBytes, task);
        if (st.code != rt::Status::Code::Ok) {
            return runtimeError(st, object, task);
        }
        ids.push_back(id);
        *outId = id;
        return okStatus(task);
    }
};

bool finitePositive(float v) {
    return v > 0.0f && v <= 3.402823466e38f;
}

std::uint64_t mulU64(std::uint32_t a, std::uint32_t b) {
    return static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
}

}  // namespace

// ---------------------------------------------------------------------------
// CPU：ple_context / ple_hash_rows
// ---------------------------------------------------------------------------

Qwen4expStatus ple_context(std::int64_t token, const std::int64_t* prev_tokens,
                           std::size_t n_prev, std::uint32_t n_gram, std::int64_t eos,
                           std::int64_t* ctx_out, std::string_view task) {
    if (n_gram < kPleMinNgram || n_gram > kPleMaxNgram) {
        return invalidArg("n_gram", "n_gram 必须在 [2, 64]（PLE 窗口长度）", task);
    }
    if (ctx_out == nullptr) {
        return invalidArg("ctx_out", "ctx_out 为空指针", task);
    }
    if (n_prev > 0 && prev_tokens == nullptr) {
        return invalidArg("prev_tokens", "n_prev > 0 时 prev_tokens 不得为空指针", task);
    }
    ctx_out[0] = token;
    bool cut = false;
    for (std::uint32_t s = 1; s < n_gram; ++s) {
        bool missing = false;
        std::int64_t t = 0;
        if (!cut) {
            const std::size_t idx = static_cast<std::size_t>(s - 1);
            if (idx >= n_prev) {
                missing = true;
            } else {
                t = prev_tokens[idx];
                if (t < 0) {
                    missing = true;  // 负值 = 无 cell（get_prev_tokens 的 LLAMA_TOKEN_NULL）
                }
            }
        }
        if (cut || missing || t == eos) {
            cut = true;
            ctx_out[s] = eos;
        } else {
            ctx_out[s] = t;
        }
    }
    return okStatus(task);
}

PleHashConfig ple_main_model_hash_config() {
    PleHashConfig config;
    config.layer_multipliers.assign(std::begin(kQwen4PleLayerMultipliers),
                                    std::end(kQwen4PleLayerMultipliers));
    config.head_vocab_sizes.assign(std::begin(kQwen4PleHeadVocabSizes),
                                   std::end(kQwen4PleHeadVocabSizes));
    config.head_offsets.assign(std::begin(kQwen4PleHeadOffsets),
                               std::end(kQwen4PleHeadOffsets));
    config.n_gram = kQwen4PleNgramSize;
    config.heads_per_ngram = kQwen4PleHeadsPerNgram;
    return config;
}

Qwen4expStatus ple_hash_rows(const std::int64_t* ctx, const PleHashConfig& config,
                             std::int64_t* rows_out, std::string_view task) {
    if (ctx == nullptr) {
        return invalidArg("ctx", "ctx 为空指针", task);
    }
    if (rows_out == nullptr) {
        return invalidArg("rows_out", "rows_out 为空指针", task);
    }
    if (config.n_gram < kPleMinNgram || config.n_gram > kPleMaxNgram) {
        return invalidArg("n_gram", "n_gram 必须在 [2, 64]", task);
    }
    if (config.heads_per_ngram == 0 || config.heads_per_ngram > 4096) {
        return invalidArg("heads_per_ngram", "heads_per_ngram 必须在 [1, 4096]", task);
    }
    const std::uint64_t n_heads64 =
        static_cast<std::uint64_t>(config.n_gram - 1) * config.heads_per_ngram;
    if (n_heads64 > 65536) {
        return invalidArg("heads_per_ngram", "n_heads=(n_gram-1)*heads_per_ngram 过大", task);
    }
    const std::size_t n_heads = static_cast<std::size_t>(n_heads64);
    if (config.layer_multipliers.size() < config.n_gram) {
        return invalidArg("layer_multipliers", "layer_multipliers 长度 < n_gram", task);
    }
    if (config.head_vocab_sizes.size() != n_heads) {
        return invalidArg("head_vocab_sizes",
                          "head_vocab_sizes 长度必须等于 (n_gram-1)*heads_per_ngram", task);
    }
    if (config.head_offsets.size() != n_heads) {
        return invalidArg("head_offsets",
                          "head_offsets 长度必须等于 (n_gram-1)*heads_per_ngram", task);
    }
    for (std::size_t h = 0; h < n_heads; ++h) {
        if (config.head_vocab_sizes[h] == 0) {
            return invalidArg("head_vocab_sizes", "head_vocab_sizes 元素必须 > 0", task);
        }
    }
    const std::uint64_t* m = config.layer_multipliers.data();
    for (std::uint32_t n = 2; n <= config.n_gram; ++n) {
        std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * m[0];
        for (std::uint32_t j = 1; j < n; ++j) {
            mixed ^= static_cast<std::uint64_t>(ctx[j]) * m[j];
        }
        const std::uint32_t base = (n - 2) * config.heads_per_ngram;
        for (std::uint32_t g = 0; g < config.heads_per_ngram; ++g) {
            const std::uint32_t h = base + g;
            rows_out[h] = static_cast<std::int64_t>(mixed % config.head_vocab_sizes[h] +
                                                    config.head_offsets[h]);
        }
    }
    return okStatus(task);
}

// 查表行号越界守卫（G09 用；本卡在测试里用主模型表行数 160003584 验证）。
Qwen4expStatus ple_check_rows(const std::int64_t* rows, std::size_t n_rows,
                              std::uint64_t table_rows, std::string_view task) {
    if (rows == nullptr) {
        return invalidArg("rows", "rows 为空指针", task);
    }
    if (n_rows == 0) {
        return invalidArg("rows", "n_rows 必须 >= 1", task);
    }
    if (table_rows == 0) {
        return invalidArg("table_rows", "table_rows 必须 >= 1", task);
    }
    for (std::size_t i = 0; i < n_rows; ++i) {
        if (rows[i] < 0 || static_cast<std::uint64_t>(rows[i]) >= table_rows) {
            return invalidArg("rows", "PLE 行号越界：rows[" + std::to_string(i) + "]=" +
                                          std::to_string(rows[i]) + " 不在 [0, " +
                                          std::to_string(table_rows) + ") 内",
                              task);
        }
    }
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// GPU：ple_inject
// ---------------------------------------------------------------------------

Qwen4expStatus ple_inject(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                          const PleInjectParams& params, const PleInjectWeights& weights,
                          rt::BufferId hidden, rt::BufferId ple_emb, rt::BufferId conv_hist_in,
                          rt::BufferId conv_hist_out, rt::BufferId out_hidden,
                          const PleInjectTrace* trace, std::string_view task) {
    // ---- 几何校验 ----
    if (params.n_embd == 0 || params.n_embd > rt::kRmsnormLongMaxN) {
        return invalidArg("n_embd", "n_embd 必须在 [1, 8192]", task);
    }
    if (params.hc < 2) {
        return invalidArg("hc", "hc 必须 >= 2（源码 qwen4exp.cpp:49 要求 hc > 1）", task);
    }
    if (params.ple_dim == 0 || params.ple_dim > rt::kRmsnormLongMaxN) {
        return invalidArg("ple_dim", "ple_dim 必须在 [1, 8192]", task);
    }
    if (params.kernel_size == 0) {
        return invalidArg("kernel_size", "kernel_size 必须 >= 1", task);
    }
    if (params.dilation == 0) {
        return invalidArg("dilation", "dilation 必须 >= 1", task);
    }
    const std::uint64_t histLen64 =
        static_cast<std::uint64_t>(params.kernel_size - 1) * params.dilation;
    if (params.hist_len == 0 || histLen64 != params.hist_len) {
        return invalidArg("hist_len", "hist_len 必须等于 (kernel_size-1)*dilation", task);
    }
    if (params.tokens == 0) {
        return invalidArg("tokens", "tokens 必须 >= 1（空输入不接受）", task);
    }
    if (!finitePositive(params.eps)) {
        return invalidArg("eps", "eps 必须为有限正数", task);
    }
    const std::uint64_t hcDim64 = mulU64(params.hc, params.n_embd);
    if (hcDim64 > rt::kRmsnormLongMaxN) {
        return invalidArg("hc_dim", "hc*n_embd 超过 8192（gemm/rmsnorm_long 的 n 上限）", task);
    }
    if (mulU64(params.tokens, params.hc) > 0xFFFFFFFFull ||
        static_cast<std::uint64_t>(params.tokens) * hcDim64 > 0xFFFFFFFFull ||
        mulU64(params.tokens, params.ple_dim) > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens 使内部下标超出 uint32 范围", task);
    }
    const std::uint32_t hc_dim = static_cast<std::uint32_t>(hcDim64);
    const std::uint32_t ch = hc_dim;

    // ---- 缓冲配对与别名 ----
    if (hidden == 0) return invalidArg("hidden", "hidden 缓冲不能为 0", task);
    if (ple_emb == 0) return invalidArg("ple_emb", "ple_emb 缓冲不能为 0", task);
    if (conv_hist_in == 0) return invalidArg("conv_hist_in", "conv_hist_in 缓冲不能为 0", task);
    if (conv_hist_out == 0) return invalidArg("conv_hist_out", "conv_hist_out 缓冲不能为 0", task);
    if (out_hidden == 0) return invalidArg("out_hidden", "out_hidden 缓冲不能为 0", task);
    if (weights.key == 0) return invalidArg("weights.key", "ple_key 权重缓冲不能为 0", task);
    if (weights.value == 0) return invalidArg("weights.value", "ple_value 权重缓冲不能为 0", task);
    if (weights.norm_key == 0)
        return invalidArg("weights.norm_key", "ple_norm_key 权重缓冲不能为 0", task);
    if (weights.norm_query == 0)
        return invalidArg("weights.norm_query", "ple_norm_query 权重缓冲不能为 0", task);
    if (weights.norm_conv == 0)
        return invalidArg("weights.norm_conv", "ple_norm_conv 权重缓冲不能为 0", task);
    if (weights.conv1d == 0)
        return invalidArg("weights.conv1d", "ple_conv1d 权重缓冲不能为 0", task);

    std::vector<rt::BufferId> all;
    all.push_back(hidden);
    all.push_back(ple_emb);
    all.push_back(conv_hist_in);
    all.push_back(conv_hist_out);
    all.push_back(out_hidden);
    all.push_back(weights.key);
    all.push_back(weights.value);
    all.push_back(weights.norm_key);
    all.push_back(weights.norm_query);
    all.push_back(weights.norm_conv);
    all.push_back(weights.conv1d);
    if (trace != nullptr) {
        if (trace->key_norm != 0) all.push_back(trace->key_norm);
        if (trace->gate != 0) all.push_back(trace->gate);
        if (trace->gated != 0) all.push_back(trace->gated);
        if (trace->normalized != 0) all.push_back(trace->normalized);
        if (trace->conv_out != 0) all.push_back(trace->conv_out);
    }
    for (std::size_t i = 0; i < all.size(); ++i) {
        for (std::size_t j = i + 1; j < all.size(); ++j) {
            if (all[i] == all[j]) {
                return invalidArg("buffers",
                                  "PLE 注入的输入/输出/权重/中间出口缓冲必须两两不同", task);
            }
        }
    }

    // ---- 临时缓冲 ----
    TempAlloc temps;
    temps.pool = &pool;
    rt::BufferId key = 0;
    rt::BufferId value = 0;
    rt::BufferId queryNorm = 0;
    {
        Qwen4expStatus st = temps.allocFloats(mulU64(params.tokens, hc_dim), &key, "key", task);
        if (!st.ok()) return st;
    }
    {
        Qwen4expStatus st =
            temps.allocFloats(mulU64(params.tokens, params.n_embd), &value, "value", task);
        if (!st.ok()) return st;
    }
    {
        Qwen4expStatus st = temps.allocFloats(mulU64(params.tokens, hc_dim), &queryNorm,
                                              "query_norm", task);
        if (!st.ok()) return st;
    }
    rt::BufferId keyNorm = trace != nullptr ? trace->key_norm : 0;
    if (keyNorm == 0) {
        Qwen4expStatus st = temps.allocFloats(mulU64(params.tokens, hc_dim), &keyNorm, "key_norm",
                                              task);
        if (!st.ok()) return st;
    }
    rt::BufferId gate = trace != nullptr ? trace->gate : 0;
    if (gate == 0) {
        Qwen4expStatus st = temps.allocFloats(mulU64(params.tokens, params.hc), &gate, "gate",
                                              task);
        if (!st.ok()) return st;
    }
    rt::BufferId gated = trace != nullptr ? trace->gated : 0;
    if (gated == 0) {
        Qwen4expStatus st = temps.allocFloats(mulU64(params.tokens, hc_dim), &gated, "gated",
                                              task);
        if (!st.ok()) return st;
    }
    rt::BufferId normalized = trace != nullptr ? trace->normalized : 0;
    if (normalized == 0) {
        Qwen4expStatus st = temps.allocFloats(mulU64(params.tokens, hc_dim), &normalized,
                                              "normalized", task);
        if (!st.ok()) return st;
    }
    rt::BufferId convOut = trace != nullptr ? trace->conv_out : 0;
    if (convOut == 0) {
        Qwen4expStatus st = temps.allocFloats(mulU64(params.tokens, hc_dim), &convOut,
                                              "conv_out", task);
        if (!st.ok()) return st;
    }

    const std::uint32_t rows = params.tokens * params.hc;

    // ---- ① key = ple_key · ple_emb；value = ple_value · ple_emb（:1211-1212）----
    {
        RT_PROFILE_SCOPE("ple.inject.gemm_key");
        Qwen4expStatus st = gemm_apply(weights.key_dtype, cache, queues, weights.key, ple_emb, key,
                                       params.ple_dim, hc_dim, params.tokens, task);
        if (!st.ok()) return st;
    }
    {
        RT_PROFILE_SCOPE("ple.inject.gemm_value");
        Qwen4expStatus st = gemm_apply(weights.value_dtype, cache, queues, weights.value, ple_emb,
                                       value, params.ple_dim, params.n_embd, params.tokens, task);
        if (!st.ok()) return st;
    }
    // ---- ② grouped RMSNorm：key（norm_key）与 query=hidden（norm_query）（:1218-1223）----
    {
        RT_PROFILE_SCOPE("ple.inject.rmsnorm_key");
        const rt::Status st = rt::grouped_rmsnorm(cache, queues, key, keyNorm, weights.norm_key,
                                                  params.n_embd, params.hc, rows, params.eps, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, "grouped_rmsnorm", task);
    }
    {
        RT_PROFILE_SCOPE("ple.inject.rmsnorm_query");
        const rt::Status st = rt::grouped_rmsnorm(cache, queues, hidden, queryNorm,
                                                  weights.norm_query, params.n_embd, params.hc,
                                                  rows, params.eps, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, "grouped_rmsnorm", task);
    }
    // ---- ③ signed-sqrt 门（:1225-1233）----
    {
        RT_PROFILE_SCOPE("ple.inject.gate");
        const rt::Status st = rt::ple_gate(cache, queues, keyNorm, queryNorm, gate,
                                           params.n_embd, params.hc, params.tokens, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, "ple_gate", task);
    }
    // ---- ④ gated = value × gate（广播到流）（:1236-1241）----
    {
        RT_PROFILE_SCOPE("ple.inject.gated");
        const rt::Status st = rt::ple_gated(cache, queues, value, gate, gated, params.n_embd,
                                            params.hc, params.tokens, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, "ple_gated", task);
    }
    // ---- ⑤ 卷积归一：grouped RMSNorm(gated, norm_conv)（:1243-1248）----
    {
        RT_PROFILE_SCOPE("ple.inject.rmsnorm_conv");
        const rt::Status st = rt::grouped_rmsnorm(cache, queues, gated, normalized,
                                                  weights.norm_conv, params.n_embd, params.hc,
                                                  rows, params.eps, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, "grouped_rmsnorm", task);
    }
    // ---- ⑥ depthwise 因果膨胀卷积 + silu（:1250-1289）与历史滚动 ----
    {
        RT_PROFILE_SCOPE("ple.inject.conv");
        const rt::Status st = rt::ple_conv(cache, queues, normalized, conv_hist_in, weights.conv1d,
                                           convOut, ch, params.tokens, params.kernel_size,
                                           params.dilation, weights.conv_bf16, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, "ple_conv", task);
    }
    {
        RT_PROFILE_SCOPE("ple.inject.conv_history");
        const rt::Status st = rt::ple_conv_history(cache, queues, conv_hist_in, normalized,
                                                   conv_hist_out, ch, params.tokens,
                                                   params.hist_len, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, "ple_conv_history", task);
    }
    // ---- ⑦ 三路相加：out = hidden + (gated + conv_out)（:1294）----
    {
        RT_PROFILE_SCOPE("ple.inject.add3");
        const rt::Status st = rt::ple_add3(cache, queues, hidden, gated, convOut, out_hidden,
                                           params.tokens * hc_dim, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, "ple_add3", task);
    }
    return okStatus(task);
}

}  // namespace engine
