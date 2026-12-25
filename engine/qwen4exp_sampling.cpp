// engine/qwen4exp_sampling.cpp —— I06：采样策略与投机拒绝校正实现。
//
// 口径与写锁见 qwen4exp_sampling.hpp 文件头。本文件只用标准库 + G10/I01/I02 既有
// 原语（append / open / fork / release / verify_draft / commit 滚动重放），不改
// qwen4exp.cpp 主循环、不改 I02 贪心语义。
#include "qwen4exp_sampling.hpp"

#include "buffer.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace engine {
namespace {

double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

HybridStatus okStatus(std::string_view task) {
    HybridStatus st;
    st.task = std::string(task);
    return st;
}

HybridStatus invalidArg(const std::string& object, std::string message, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::InvalidArgument;
    st.stage = "engine";
    st.object = object;
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

HybridStatus runtimeError(const rt::Status& rs, const std::string& object, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::RuntimeError;
    st.stage = rs.stage.empty() ? "runtime" : rs.stage;
    st.object = object;
    st.task = std::string(task);
    st.message = rs.message;
    st.runtime = rs;
    return st;
}

// 临时缓冲租约（pool.allocate → 析构 release）。
struct BufLease {
    rt::BufferPool* pool = nullptr;
    rt::BufferId id = 0;
    void* ptr = nullptr;
    ~BufLease() { reset(); }
    BufLease() = default;
    BufLease(const BufLease&) = delete;
    BufLease& operator=(const BufLease&) = delete;
    void reset() {
        if (id != 0 && pool != nullptr) pool->release(id, "i06.sample");
        id = 0;
        ptr = nullptr;
    }
};

HybridStatus leaseBuffer(rt::BufferPool* pool, std::uint64_t bytes, const char* name,
                         std::string_view task, BufLease& out) {
    out.reset();
    out.pool = pool;
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    void* p = nullptr;
    const rt::Status rs = pool->allocate(desc, out.id, p, outBytes, task);
    if (rs.code != rt::Status::Code::Ok) {
        out.id = 0;
        return runtimeError(rs, name, task);
    }
    out.ptr = p;
    return okStatus(task);
}

// 概率向量合法性：长度 > 0、每项有限且非负、和 > eps。
bool probsValid(const std::vector<float>& probs, double* sumOut = nullptr) {
    if (probs.empty()) return false;
    double sum = 0.0;
    for (float v : probs) {
        if (!std::isfinite(v) || v < 0.0f) return false;
        sum += static_cast<double>(v);
    }
    if (!std::isfinite(sum) || !(sum > static_cast<double>(kQwen4expSamplingEps))) return false;
    if (sumOut != nullptr) *sumOut = sum;
    return true;
}

// 把 probs 按 sum 归一（float 结果再做一次 float 和归一，保证 float 和 ≈ 1）。
void normalizeProbs(std::vector<float>& probs, std::uint32_t vocab, double sum) {
    for (std::uint32_t i = 0; i < vocab; ++i) {
        probs[i] = static_cast<float>(static_cast<double>(probs[i]) / sum);
    }
    double s2 = 0.0;
    for (std::uint32_t i = 0; i < vocab; ++i) s2 += static_cast<double>(probs[i]);
    if (s2 > 0.0 && std::isfinite(s2)) {
        for (std::uint32_t i = 0; i < vocab; ++i) {
            probs[i] = static_cast<float>(static_cast<double>(probs[i]) / s2);
        }
    }
}

// 降序排列索引（值大在前；并列小索引在前）。
void sortDescIdx(const std::vector<float>& probs, std::uint32_t vocab, std::vector<std::uint32_t>& idx) {
    idx.resize(vocab);
    for (std::uint32_t i = 0; i < vocab; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (probs[a] != probs[b]) return probs[a] > probs[b];
        return a < b;
    });
}

// logits → softmax 概率（全有限才有效；max 平移防溢出；float 归一）。
bool softmaxRow(const float* logits, std::uint32_t vocab, std::vector<float>& probs) {
    if (vocab == 0 || logits == nullptr) return false;
    float maxV = -std::numeric_limits<float>::infinity();
    for (std::uint32_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) return false;
        if (logits[i] > maxV) maxV = logits[i];
    }
    if (!std::isfinite(maxV)) return false;
    probs.resize(vocab);
    double sum = 0.0;
    for (std::uint32_t i = 0; i < vocab; ++i) {
        const double e = std::exp(static_cast<double>(logits[i]) - static_cast<double>(maxV));
        probs[i] = static_cast<float>(e);
        sum += static_cast<double>(probs[i]);
    }
    if (!std::isfinite(sum) || !(sum > static_cast<double>(kQwen4expSamplingEps))) return false;
    normalizeProbs(probs, vocab, sum);
    return probsValid(probs);
}

}  // namespace

// ---------------------------------------------------------------------------
// 开关与随机源
// ---------------------------------------------------------------------------

bool qwen4exp_sampling_enabled() {
    const char* v = std::getenv("QWEN4EXP_SAMPLING");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

RandomSource::RandomSource(std::uint64_t seed) { reseed(seed); }

void RandomSource::reseed(std::uint64_t seed) {
    seed_ = seed;
    gen_.seed(seed);
    draws_ = 0;
}

double RandomSource::nextUniform() {
    // 取 64 位输出的高 53 位：值 ∈ [0, 1)，跨标准库逐位可复现。
    const std::uint64_t r = gen_();
    ++draws_;
    return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);  // 2^-53
}

// ---------------------------------------------------------------------------
// 温度 / top-k / top-p
// ---------------------------------------------------------------------------

TemperatureSampler::TemperatureSampler(float temperature) : temperature_(temperature) {}

bool TemperatureSampler::apply(const float* logits, std::uint32_t vocab,
                               std::vector<float>& scaled) const {
    if (logits == nullptr || vocab == 0) return false;
    if (!std::isfinite(temperature_) || !(temperature_ > 0.0f)) return false;
    scaled.resize(vocab);
    for (std::uint32_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) return false;
        const float v = logits[i] / temperature_;
        if (!std::isfinite(v)) return false;  // 温度过小/过大导致溢出 → 回退贪心
        scaled[i] = v;
    }
    return true;
}

TopKSampler::TopKSampler(std::uint32_t k) : k_(k) {}

bool TopKSampler::apply(std::vector<float>& probs, std::uint32_t vocab, bool* truncated) const {
    if (truncated != nullptr) *truncated = false;
    if (probs.size() != vocab || !probsValid(probs)) return false;
    if (k_ == 0 || k_ >= vocab) return true;  // 关闭 / 全保留
    std::vector<std::uint32_t> idx;
    sortDescIdx(probs, vocab, idx);
    for (std::uint32_t j = k_; j < vocab; ++j) probs[idx[j]] = 0.0f;
    double kept = 0.0;
    for (std::uint32_t j = 0; j < k_; ++j) kept += static_cast<double>(probs[idx[j]]);
    if (!std::isfinite(kept) || !(kept > static_cast<double>(kQwen4expSamplingEps))) return false;
    normalizeProbs(probs, vocab, kept);
    if (truncated != nullptr) *truncated = true;
    return probsValid(probs);
}

TopPSampler::TopPSampler(float p) : p_(p) {}

bool TopPSampler::apply(std::vector<float>& probs, std::uint32_t vocab, bool* truncated) const {
    if (truncated != nullptr) *truncated = false;
    if (probs.size() != vocab || !probsValid(probs)) return false;
    if (!std::isfinite(p_) || !(p_ > 0.0f) || p_ > 1.0f) return false;  // 配置非法 → 回退贪心
    if (p_ >= 1.0f) return true;                                        // 关闭
    std::vector<std::uint32_t> idx;
    sortDescIdx(probs, vocab, idx);
    double cum = 0.0;
    std::uint32_t keep = 0;
    for (std::uint32_t j = 0; j < vocab; ++j) {
        cum += static_cast<double>(probs[idx[j]]);
        ++keep;
        if (cum >= static_cast<double>(p_)) break;
    }
    if (keep == 0) return false;
    for (std::uint32_t j = keep; j < vocab; ++j) probs[idx[j]] = 0.0f;
    double kept = 0.0;
    for (std::uint32_t j = 0; j < keep; ++j) kept += static_cast<double>(probs[idx[j]]);
    if (!std::isfinite(kept) || !(kept > static_cast<double>(kQwen4expSamplingEps))) return false;
    normalizeProbs(probs, vocab, kept);
    if (truncated != nullptr) *truncated = (keep < vocab);
    return probsValid(probs);
}

// ---------------------------------------------------------------------------
// 投机拒绝校正
// ---------------------------------------------------------------------------

std::int32_t SpecRejectSampler::argmaxSanitized(const float* logits, std::uint32_t vocab) {
    if (logits == nullptr || vocab == 0) return 0;
    std::int32_t best = 0;
    float bestV = -std::numeric_limits<float>::infinity();
    for (std::uint32_t i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) continue;  // NaN 视为 -inf
        if (v > bestV) {
            bestV = v;
            best = static_cast<std::int32_t>(i);
        }
    }
    // 全 -inf / 全 NaN：best 保持 0（确定性兜底）。
    return best;
}

std::int32_t SpecRejectSampler::inverseCdf(const std::vector<float>& probs, double u) {
    if (probs.empty()) return 0;
    if (!(u >= 0.0)) u = 0.0;
    if (u >= 1.0) u = 1.0 - 1e-16;
    double cum = 0.0;
    std::int32_t lastPositive = -1;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        const float pv = probs[i];
        if (!(pv > 0.0f)) continue;  // 零概率位永不返回
        lastPositive = static_cast<std::int32_t>(i);
        cum += static_cast<double>(pv);
        if (u < cum) return static_cast<std::int32_t>(i);
    }
    return lastPositive >= 0 ? lastPositive : 0;  // 数值尾部兜底（u 极接近 1）
}

SpecRejectSampler::StepResult SpecRejectSampler::step(const std::vector<float>& p,
                                                      const std::vector<float>& q,
                                                      std::int32_t draft_token,
                                                      RandomSource& rng) const {
    StepResult r;
    const bool pOk = probsValid(p);
    const bool qOk = probsValid(q);
    if (!pOk || !qOk || p.size() != q.size() || draft_token < 0 ||
        draft_token >= static_cast<std::int32_t>(p.size())) {
        // p/q 非法（调用方违约）：回退贪心（不消费随机数）。
        r.fallback = true;
        r.token = argmaxSanitized(p.data(), static_cast<std::uint32_t>(p.size()));
        return r;
    }
    const std::size_t x = static_cast<std::size_t>(draft_token);
    const double px = static_cast<double>(p[x]);
    const double qx = static_cast<double>(q[x]);
    // 接受概率：q_d(x)==0（或 p_t(x)==0）→ 0 必拒（设计 §4.3 写死）。
    const double a = (qx > 0.0 && px > 0.0) ? std::min(1.0, px / qx) : 0.0;
    r.accept_prob = a;
    const double u1 = rng.nextUniform();
    if (u1 < a) {
        r.accepted = true;
        r.token = draft_token;
        return r;
    }
    // 拒绝位：从归一化 max(p_t − q_d, 0) 重采样。
    std::vector<float> resid(p.size());
    double mass = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double d = static_cast<double>(p[i]) - static_cast<double>(q[i]);
        const float rv = d > 0.0 ? static_cast<float>(d) : 0.0f;
        resid[i] = rv;
        mass += static_cast<double>(rv);
    }
    if (!std::isfinite(mass) || !(mass > static_cast<double>(kQwen4expSamplingEps))) {
        // 不足回普通采样：残差质量为 0 / 非有限 → 直接从 p_t 采样（不报错，记 fallback）。
        r.fallback = true;
        r.token = inverseCdf(p, rng.nextUniform());
        return r;
    }
    normalizeProbs(resid, static_cast<std::uint32_t>(resid.size()), mass);
    r.token = inverseCdf(resid, rng.nextUniform());
    return r;
}

SpecRejectSampler::StepResult SpecRejectSampler::coupledStep(const std::vector<float>& p,
                                                             std::int32_t draft_token,
                                                             RandomSource& rng) const {
    StepResult r;
    if (!probsValid(p) || draft_token < 0 ||
        draft_token >= static_cast<std::int32_t>(p.size())) {
        r.fallback = true;
        r.token = argmaxSanitized(p.data(), static_cast<std::uint32_t>(p.size()));
        r.accepted = (r.token == draft_token);
        return r;
    }
    const double px = static_cast<double>(p[static_cast<std::size_t>(draft_token)]);
    r.accept_prob = std::min(1.0, std::max(0.0, px));
    // q_d = δ_x：抽 1 个 u，y = inverseCdf(p_t, u)；y == x 即接受（概率 p_t(x)），
    // 否则 y 的分布 = 归一化 max(p_t − δ_x, 0)（= p_t 条件于 != x）。
    const double u = rng.nextUniform();
    r.token = inverseCdf(p, u);
    r.accepted = (r.token == draft_token);
    return r;
}

// ---------------------------------------------------------------------------
// SamplingPipeline
// ---------------------------------------------------------------------------

SamplingPipeline::SamplingPipeline(const SamplingConfig& config, std::uint64_t seed)
    : config_(config),
      temperature_(config.temperature),
      topK_(config.top_k),
      topP_(config.top_p),
      random_(seed),
      reject_() {}

bool SamplingPipeline::buildDistribution(const float* logits, std::uint32_t vocab,
                                         std::vector<float>& probs) {
    // 1) 温度（logits / T）；T<=0 / 非有限 → 回退贪心（T==0 即设计 §4.2 的温度 0 走 argmax）。
    if (!temperature_.apply(logits, vocab, scratch_)) return false;
    // 2) softmax 归一。
    if (!softmaxRow(scratch_.data(), vocab, probs)) return false;
    // 3) top-k（先截断重归一）。
    if (!topK_.apply(probs, vocab)) return false;
    // 4) top-p（在 top-k 之后截断重归一）。
    if (!topP_.apply(probs, vocab)) return false;
    return true;
}

bool SamplingPipeline::samplePlain(const float* logits, std::uint32_t vocab,
                                   std::int32_t& token) {
    std::vector<float> probs;
    if (!buildDistribution(logits, vocab, probs)) {
        ++fallbacks_;
        token = SpecRejectSampler::argmaxSanitized(logits, vocab);  // 回退贪心，不消费随机数
        return false;
    }
    token = SpecRejectSampler::inverseCdf(probs, random_.nextUniform());
    return true;
}

SpecRejectSampler::StepResult SamplingPipeline::coupledStep(const float* logits,
                                                            std::uint32_t vocab,
                                                            std::int32_t draft_token) {
    std::vector<float> probs;
    if (!buildDistribution(logits, vocab, probs)) {
        ++fallbacks_;
        SpecRejectSampler::StepResult r;
        r.fallback = true;
        r.token = SpecRejectSampler::argmaxSanitized(logits, vocab);  // 回退贪心，不消费随机数
        r.accepted = (r.token == draft_token);
        r.accept_prob = r.accepted ? 1.0 : 0.0;
        return r;
    }
    return reject_.coupledStep(probs, draft_token, random_);
}

// ---------------------------------------------------------------------------
// 普通采样（无投机）生成：G10 generate_qwen4exp 的采样版参照
// ---------------------------------------------------------------------------

HybridStatus generate_qwen4exp_sample(rt::PipelineCache& cache, rt::QueueSet& queues,
                                      rt::BufferPool& pool, const Qwen4expPlan& plan,
                                      const Qwen4expWeights& weights, Qwen4expSession& session,
                                      const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                                      std::int32_t eos_id, std::uint32_t max_tokens,
                                      const Qwen4expSamplingOptions& options,
                                      Qwen4expSpecResult& out,
                                      const std::function<bool()>& should_cancel,
                                      std::string_view task) {
    const double genT0 = nowSec();
    out = Qwen4expSpecResult{};
    out.spec_active = false;
    const Qwen4expHparams& hp = plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    if (prompt_ids == nullptr || prompt_tokens == 0) {
        return invalidArg("prompt", "prompt 不能为空", task);
    }
    if (session.position != 0) {
        return invalidArg("session", "generate 需要新会话（position==0）", task);
    }
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    out.prompt_tokens = prompt_tokens;
    out.prompt_ids.assign(prompt_ids, prompt_ids + prompt_tokens);

    SamplingPipeline pipe(options.sampling, options.seed);

    // prefill（G10 同款）：T=prompt_tokens 一次 append；logits 缓冲 [prompt_tokens, vocab]，
    // 单步追加复用首行（与 G10 generate 相同布局）。
    BufLease logitsBuf;
    HybridStatus st = leaseBuffer(
        &pool, static_cast<std::uint64_t>(vocab) * prompt_tokens * sizeof(float),
        "i06.sample_logits", task, logitsBuf);
    if (!st.ok()) return st;
    st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, prompt_ids,
                                 prompt_tokens, logitsBuf.id, task);
    if (!st.ok()) return st;
    std::vector<float> lastLogits(vocab);
    std::memcpy(lastLogits.data(),
                static_cast<const float*>(logitsBuf.ptr) +
                    static_cast<std::size_t>(prompt_tokens - 1) * vocab,
                static_cast<std::size_t>(vocab) * sizeof(float));

    std::uint32_t generated = 0;
    std::uint64_t steps = 0;
    std::string finishReason = "length";
    bool cancelled = false;
    while (generated < max_tokens) {
        if (should_cancel && should_cancel()) {
            cancelled = true;
            finishReason = "cancelled";
            break;
        }
        if (options.collect_step_logits) out.step_logits.push_back(lastLogits);
        std::int32_t tok = 0;
        (void)pipe.samplePlain(lastLogits.data(), vocab, tok);  // 退化 → 贪心 argmax
        ++steps;
        if (eos_id >= 0 && tok == eos_id) {
            finishReason = "eos";
            break;
        }
        out.tokens.push_back(tok);
        ++generated;
        if (generated >= max_tokens) {
            finishReason = "length";
            break;
        }
        st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, &tok, 1,
                                     logitsBuf.id, task);
        if (!st.ok()) return st;
        std::memcpy(lastLogits.data(), logitsBuf.ptr,
                    static_cast<std::size_t>(vocab) * sizeof(float));
    }
    out.finish_reason = finishReason;
    out.cancelled = cancelled;
    out.stats.rounds = steps;
    out.sampling_draws = pipe.random().draws();
    out.sampling_fallbacks = pipe.fallbacks();
    out.stats.generate_wall_sec = nowSec() - genT0;
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// 投机采样生成（generate_qwen4exp_spec 在 QWEN4EXP_SAMPLING=1 时委托）
// ---------------------------------------------------------------------------

HybridStatus generate_qwen4exp_spec_sampling(rt::PipelineCache& cache, rt::QueueSet& queues,
                                             rt::BufferPool& pool, const Qwen4expPlan& plan,
                                             const Qwen4expWeights& weights,
                                             Qwen4expSession& session,
                                             const std::int32_t* prompt_ids,
                                             std::uint32_t prompt_tokens, std::int32_t eos_id,
                                             std::uint32_t max_tokens, DraftSource* source,
                                             const Qwen4expSpecConfig& config,
                                             Qwen4expSpecResult& out,
                                             const std::function<bool()>& should_cancel,
                                             std::string_view task) {
    const double genT0 = nowSec();
    out = Qwen4expSpecResult{};
    const Qwen4expHparams& hp = plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    if (prompt_ids == nullptr || prompt_tokens == 0) {
        return invalidArg("prompt", "prompt 不能为空", task);
    }
    if (session.position != 0) {
        return invalidArg("session", "generate 需要新会话（position==0）", task);
    }
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    out.spec_active = true;
    out.prompt_tokens = prompt_tokens;
    out.prompt_ids.assign(prompt_ids, prompt_ids + prompt_tokens);

    const SamplingConfig samplingCfg =
        (config.sampling != nullptr) ? *config.sampling : SamplingConfig{};
    SamplingPipeline pipe(samplingCfg, config.sampling_seed);

    // prefill（G10/I02 同款）：T=prompt_tokens 一次 append，last_logits = 末行。
    BufLease prefill;
    HybridStatus st = leaseBuffer(&pool,
                                  static_cast<std::uint64_t>(prompt_tokens) * vocab * sizeof(float),
                                  "i06.prefill_logits", task, prefill);
    if (!st.ok()) return st;
    st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, prompt_ids,
                                 prompt_tokens, prefill.id, task);
    if (!st.ok()) return st;
    std::vector<float> lastLogits(vocab);
    std::memcpy(lastLogits.data(),
                static_cast<const float*>(prefill.ptr) +
                    static_cast<std::size_t>(prompt_tokens - 1) * vocab,
                static_cast<std::size_t>(vocab) * sizeof(float));
    prefill.reset();

    // 检查点会话（首次遇到非空草稿块时 open 并每轮 fork；全程空块时不分配）。
    Qwen4expSession checkpoint;
    struct CheckpointGuard {
        rt::BufferPool* pool;
        Qwen4expSession* s;
        ~CheckpointGuard() { release_qwen4exp_session(*pool, s); }
    } ckGuard{&pool, &checkpoint};

    BufLease rowOut;  // 纠正/bonus token 的 append 输出 [1, vocab]
    st = leaseBuffer(&pool, static_cast<std::uint64_t>(vocab) * sizeof(float), "i06.row_out", task,
                     rowOut);
    if (!st.ok()) return st;

    std::uint32_t cap = (config.max_block_cap == 0) ? kQwen4expSpecMaxBlock : config.max_block_cap;
    cap = std::min(cap, kQwen4expSpecMaxBlock);
    cap = std::min(cap, kQwen4expVerifyMaxBlock);

    // I07 接受路径开关（QWEN4EXP_ACCEPT_MODE；默认 replay = I06 现状零变化）。
    const Qwen4expAcceptMode acceptMode = qwen4exp_accept_mode_from_env();
    const bool truncMode = (acceptMode == Qwen4expAcceptMode::Truncate);
    std::uint32_t generated = 0;
    std::uint64_t roundCount = 0;
    std::string finishReason = "length";
    bool cancelled = false;
    while (generated < max_tokens) {
        if (should_cancel && should_cancel()) {
            cancelled = true;
            finishReason = "cancelled";
            break;
        }
        const std::uint32_t p = session.position;
        // 本轮请求块长（与 I02 贪心循环同口径）：min(config.block_len, cap, source->max_block(),
        // 剩余上下文, 剩余产出预算)。
        std::uint32_t kReq = (config.block_len == 0) ? 1u : config.block_len;
        if (source == nullptr || !source->available()) kReq = 0;
        if (source != nullptr && source->max_block() > 0) kReq = std::min(kReq, source->max_block());
        kReq = std::min(kReq, cap);
        if (session.max_ctx <= session.position) kReq = 0;
        else kReq = std::min(kReq, session.max_ctx - session.position);
        kReq = std::min(kReq, max_tokens - generated);

        DraftBlock draft;
        if (kReq >= 1) {
            const PromptState ps{session.tokens_seen, 0, session.position};
            draft = source->draft(ps, plan, task);
            ++out.stats.draft_calls;
        }
        if (draft.tokens.size() > kReq) {
            draft.tokens.resize(kReq);
            if (draft.confidence.size() > kReq) draft.confidence.resize(kReq);
            draft.block_len = kReq;
        }
        if (draft.tokens.empty()) ++out.stats.empty_blocks;
        out.stats.drafted_tokens += draft.tokens.size();

        // 空块不需要检查点副本；非空块先 fork 当前位置检查点。
        // I07 Truncate：不重放全层，不需要 checkpoint（省去每轮 fork 的全量状态拷贝）。
        if (!draft.tokens.empty() && !truncMode) {
            if (checkpoint.max_ctx == 0) {
                st = open_qwen4exp_session(pool, plan, session.max_ctx, checkpoint, task);
                if (!st.ok()) return st;
            }
            st = fork_qwen4exp_session(pool, plan, session, checkpoint, task);
            if (!st.ok()) return st;
        }
        VerifyOptions vo;
        vo.eos_id = eos_id;
        vo.emit_budget = (max_tokens - generated == 0) ? 1u : (max_tokens - generated);
        vo.collect_draft_logits =
            config.collect_draft_logits || (config.collect_step_logits && draft.tokens.size() > 1);
        vo.collect_bonus_logits = true;
        vo.pipeline = &pipe;
        vo.accept_mode = acceptMode;
        VerifyResult vr;
        const double vT0 = nowSec();
        st = verify_draft(cache, queues, pool, plan, weights, session, checkpoint, draft,
                          lastLogits.data(), vr, VerifyMode::Sampling, vo, task);
        const double vSec = nowSec() - vT0;
        if (!st.ok()) return st;
        out.stats.verify_ops += 1;
        out.stats.verify_wall_sec += vSec;
        out.stats.replay_steps += vr.replayed;
        out.stats.truncated_rounds += vr.truncated ? 1 : 0;
        out.stats.truncate_steps += vr.truncate_steps;
        out.stats.truncate_wall_sec += vr.truncate_wall_sec;
        ++roundCount;
        auto recordRound = [&](const Qwen4expSpecRound& r) {
            if (config.collect_rounds) out.rounds.push_back(r);
        };

        Qwen4expSpecRound rec;
        rec.draft_len = static_cast<std::uint32_t>(draft.tokens.size());
        rec.accepted = vr.accepted;
        rec.first_mismatch = vr.first_mismatch;
        rec.correction_token = vr.bonus_token;
        rec.correction_is_eos = vr.eos_at_bonus;
        rec.budget_stop = vr.budget_stop;
        rec.replayed = vr.replayed;
        rec.advanced = vr.advanced;
        rec.truncated = vr.truncated;
        rec.truncate_steps = vr.truncate_steps;
        rec.truncate_wall_sec = vr.truncate_wall_sec;
        rec.position_before = p;
        rec.position_after = session.position;
        rec.verify_wall_sec = vSec;

        const std::uint32_t s = vr.accepted;
        bool stopNow = false;
        // 产出 accepted 个已接受草稿 token（token 与预测它的 logits，口径同 I02）。
        for (std::uint32_t j = 0; j < s; ++j) {
            if (config.collect_step_logits) {
                if (j == 0) {
                    out.step_logits.push_back(lastLogits);
                } else {
                    out.step_logits.push_back(vr.draft_logits[j - 1]);
                }
            }
            out.tokens.push_back(j < vr.accepted_token.size() ? vr.accepted_token[j]
                                                              : draft.tokens[j]);
            ++rec.emitted;
            ++out.stats.accepted_tokens;
            ++generated;
            if (generated >= max_tokens) {
                finishReason = "length";
                stopNow = true;
                break;
            }
        }
        if (stopNow) {
            rec.position_after = session.position;
            recordRound(rec);
            break;
        }
        // 拒绝位重采样 / 全对 bonus：eos → 结束（不产出、不消费 eos）；否则产出。
        if (vr.eos_at_bonus) {
            // 照 G10/I02：step_logits 先记下预测 eos 的这一行，再停止。
            if (config.collect_step_logits) out.step_logits.push_back(vr.bonus_logits);
            finishReason = "eos";
            rec.position_after = session.position;
            recordRound(rec);
            break;
        }
        if (config.collect_step_logits) out.step_logits.push_back(vr.bonus_logits);
        out.tokens.push_back(vr.bonus_token);
        ++rec.emitted;
        ++out.stats.correction_tokens;
        if (s == draft.tokens.size()) ++out.stats.bonus_tokens;
        rec.correction_emitted = true;
        ++generated;
        if (generated >= max_tokens) {
            finishReason = "length";
            rec.position_after = session.position;
            recordRound(rec);
            break;
        }
        // 消费纠正/bonus token：T=1 append，拿位置 p+s+1 的 logits 作为下一轮 last_logits。
        const std::int32_t c = vr.bonus_token;
        st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, &c, 1, rowOut.id,
                                     task);
        if (!st.ok()) return st;
        std::memcpy(lastLogits.data(), rowOut.ptr,
                    static_cast<std::size_t>(vocab) * sizeof(float));
        rec.position_after = session.position;
        recordRound(rec);
    }
    out.finish_reason = finishReason;
    out.cancelled = cancelled;
    out.stats.rounds = roundCount;
    out.sampling_draws = pipe.random().draws();
    out.sampling_fallbacks = pipe.fallbacks();
    out.stats.generate_wall_sec = nowSec() - genT0;
    return okStatus(task);
}

}  // namespace engine
