// engine/qwen4exp_verify.cpp —— I02：因果块验证与首个不匹配纠正（贪心先行）实现。
//
// 设计口径见 qwen4exp_verify.hpp 头注释；状态推进只消费 I01/G10 既有原语：
//   branch_qwen4exp_session / accept_qwen4exp_session（I01 事务分支）与
//   fork_qwen4exp_session / commit_qwen4exp_session（G10 检查点 + 滚动重放），
//   不新增会话状态类型、不改 G 冻结层语义、不改 I01 事务实现。
#include "qwen4exp_verify.hpp"

#include "qwen4exp_sampling.hpp"

#include "buffer.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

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

HybridStatus capacity(const std::string& object, std::string message, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::CapacityExceeded;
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

std::int32_t argmaxRow(const float* row, std::uint32_t vocab) {
    std::int32_t best = 0;
    float bestV = row[0];
    for (std::uint32_t i = 1; i < vocab; ++i) {
        if (row[i] > bestV) {
            bestV = row[i];
            best = static_cast<std::int32_t>(i);
        }
    }
    return best;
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
        if (id != 0 && pool != nullptr) pool->release(id, "i02.verify");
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

// I-int 联调胶水：中间层导出主机缓冲（每层 [rows, n_embd] f32）+ concat 打包
// （concat 布局 [tokens, layers_n*n_embd]，层序 = export_layers）。
struct ExportHost {
    std::uint32_t layers_n = 0;
    std::uint32_t n_embd = 0;
    std::uint32_t rows = 0;
    std::vector<float> storage;
    std::vector<float*> ptrs;
    std::vector<std::uint32_t> layers;
    std::vector<float> concat;
    Qwen4expLayerExport spec;
    void setup(const std::vector<std::uint32_t>& ls, std::uint32_t nembd, std::uint32_t nrows) {
        layers = ls;
        layers_n = static_cast<std::uint32_t>(ls.size());
        n_embd = nembd;
        rows = nrows;
        storage.assign(static_cast<std::size_t>(layers_n) * rows * n_embd, 0.0f);
        ptrs.resize(layers_n);
        for (std::uint32_t i = 0; i < layers_n; ++i) {
            ptrs[i] = storage.data() + static_cast<std::size_t>(i) * rows * n_embd;
        }
        spec = Qwen4expLayerExport{};
        spec.layers = layers.data();
        spec.outs_host = ptrs.data();
        spec.count = layers_n;
    }
    const float* pack(std::uint32_t tokens) {
        concat.resize(static_cast<std::size_t>(tokens) * layers_n * n_embd);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            for (std::uint32_t l = 0; l < layers_n; ++l) {
                std::memcpy(concat.data() + (static_cast<std::size_t>(t) * layers_n + l) * n_embd,
                            ptrs[l] + static_cast<std::size_t>(t) * n_embd,
                            static_cast<std::size_t>(n_embd) * sizeof(float));
            }
        }
        return concat.data();
    }
};

std::int32_t wrongTokenOf(std::int32_t t, std::uint32_t vocab) {
    if (vocab <= 1) return t;
    const std::int64_t base = static_cast<std::int64_t>(vocab);
    std::int64_t w = (static_cast<std::int64_t>(t) + 1) % base;
    if (w < 0) w += base;
    if (w == static_cast<std::int64_t>(t)) w = (w + 1) % base;
    return static_cast<std::int32_t>(w);
}

// ---------------------------------------------------------------------------
// I06 采样验证（verify_draft 的 VerifyMode::Sampling 路径；口径见头注释与
// qwen4exp_sampling.hpp 文件头）。状态推进与贪心同口径：branch(All) → T=k 批量
// append → 逐位耦合拒绝校正 → accept(All) → commit 滚动重放到 p+accepted。
// ---------------------------------------------------------------------------

HybridStatus verifyDraftSampling(rt::PipelineCache& cache, rt::QueueSet& queues,
                                 rt::BufferPool& pool, const Qwen4expPlan& plan,
                                 const Qwen4expWeights& weights, Qwen4expSession& session,
                                 const Qwen4expSession& checkpoint, const DraftBlock& draft,
                                 const float* last_logits, VerifyResult& out,
                                 const VerifyOptions& options, std::string_view task) {
    const double t0 = nowSec();
    auto finish = [&]() { out.verify_wall_sec = nowSec() - t0; };
    out = VerifyResult{};
    out.mode = VerifyMode::Sampling;
    const Qwen4expHparams& hp = plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    if (options.pipeline == nullptr) {
        return invalidArg("pipeline", "采样模式需要 options.pipeline 非空", task);
    }
    SamplingPipeline& pipe = *options.pipeline;
    if (last_logits == nullptr) {
        return invalidArg("last_logits", "last_logits 不能为空", task);
    }
    if (vocab == 0) return invalidArg("plan", "plan.n_vocab 为 0", task);
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    if (session.txn.mask != 0) {
        return invalidArg("session", "会话有活动分支（先 accept/discard）", task);
    }
    if (session.tokens_seen.size() != session.position) {
        return invalidArg("session", "tokens_seen 与 position 不一致", task);
    }
    const std::uint32_t p = session.position;
    // 单步采样（空块 / 首位非法）：从 last_logits 的 p_t 采样 1 个 token（恰 1 个随机数；
    // 分布退化 → 贪心 argmax 且不消费随机数）。不改会话，等价 G10 单步的采样版。
    auto fillSingleStep = [&](const float* logits) {
        std::int32_t tok = 0;
        if (!pipe.samplePlain(logits, vocab, tok)) ++out.sampling_fallbacks;
        out.accepted = 0;
        out.first_mismatch = 0;
        out.accepted_token.clear();
        out.bonus_token = tok;
        if (options.collect_bonus_logits) out.bonus_logits.assign(logits, logits + vocab);
        out.eos_at_bonus = (options.eos_id >= 0 && tok == options.eos_id);
        out.budget_stop = false;
        out.committed = false;
        out.committed_position = p;
        out.replayed = 0;
        finish();
    };

    const std::size_t nRequested = draft.tokens.size();
    if (nRequested == 0) {
        out.draft_len = 0;
        fillSingleStep(last_logits);
        return okStatus(task);
    }
    if (nRequested > kQwen4expVerifyMaxBlock) {
        return invalidArg("draft", "草稿块长度 " + std::to_string(nRequested) + " 超过上限 " +
                                      std::to_string(kQwen4expVerifyMaxBlock),
                          task);
    }
    if (options.emit_budget == 0) {
        return invalidArg("emit_budget", "emit_budget 必须 >= 1", task);
    }
    if (static_cast<std::uint64_t>(p) + nRequested > session.max_ctx) {
        return capacity("position", "position + draft.tokens.size() 超过 max_ctx", task);
    }
    if (checkpoint.max_ctx != session.max_ctx || checkpoint.n_layer != session.n_layer ||
        checkpoint.position != p ||
        checkpoint.tokens_seen.size() != static_cast<std::size_t>(p)) {
        return invalidArg("checkpoint", "checkpoint 必须是 session 在当前位置的 fork", task);
    }
    if (checkpoint.txn.mask != 0) {
        return invalidArg("checkpoint", "检查点有活动分支（先 accept/discard）", task);
    }

    // 合法 token 前缀 k（与贪心同口径：越界 id 在首个越界位截断，视作该位不匹配）。
    std::size_t k = 0;
    while (k < nRequested) {
        const std::int64_t t = draft.tokens[k];
        if (t < 0 || t >= static_cast<std::int64_t>(vocab)) break;
        ++k;
    }
    out.draft_len = static_cast<std::uint32_t>(k);
    if (k == 0) {
        fillSingleStep(last_logits);
        return okStatus(task);
    }

    // 1) branch(All)：验证期间活动分支（fork/commit 被 I01 契约拒收）。
    HybridStatus st = branch_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
    if (!st.ok()) return st;

    // 2) 临时缓冲：验证批量 logits [k, vocab] + 位置 p+s 的精确 logits [1, vocab]。
    BufLease batch;
    BufLease next;
    st = leaseBuffer(&pool, static_cast<std::uint64_t>(k) * vocab * sizeof(float),
                     "i06.batch_logits", task, batch);
    if (!st.ok()) {
        (void)discard_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
        return st;
    }
    st = leaseBuffer(&pool, static_cast<std::uint64_t>(vocab) * sizeof(float), "i06.next_logits",
                     task, next);
    if (!st.ok()) {
        (void)discard_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
        return st;
    }

    // 3) 因果块一次批量前向：T=k append。
    st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, draft.tokens.data(),
                                 static_cast<std::uint32_t>(k), batch.id, task,
                                 options.batch_export != nullptr ? *options.batch_export
                                                                 : Qwen4expLayerExport{},
                                 options.nextn);
    if (!st.ok()) {
        (void)discard_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
        return st;
    }
    const float* rows = static_cast<const float*>(batch.ptr);

    // 4) 逐位耦合拒绝校正（q_d = δ_草稿 token）：抽 1 个 u → y = inverseCdf(p_t, u)；
    //    y == draft.tokens[i] → 接受；y != draft → 拒绝（bonus = y，重采样自
    //    max(p_t − q_d, 0) 归一 = p_t 条件于 != 草稿 token）；y == eos → 在该位停止。
    std::uint32_t s = 0;
    bool rejected = false;
    bool eosStop = false;
    std::int32_t sampledToken = 0;
    out.accepted_token.clear();
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(k); ++i) {
        const float* logits_i = (i == 0) ? last_logits : rows + (i - 1) * vocab;
        const SpecRejectSampler::StepResult d = pipe.coupledStep(logits_i, vocab, draft.tokens[i]);
        if (d.fallback) ++out.sampling_fallbacks;
        if (options.eos_id >= 0 && d.token == options.eos_id) {
            eosStop = true;
            sampledToken = d.token;
            break;
        }
        if (d.accepted) {
            out.accepted_token.push_back(d.token);
            ++s;
            continue;
        }
        sampledToken = d.token;
        rejected = true;
        break;
    }
    out.accepted = s;
    out.first_mismatch = s;

    // 5) 预算边界与 commit target 统一上界（与贪心同口径：target = p + min(advance, s,
    //    max_ctx-p)，天然 <= p+k）。全接受且 s >= emit_budget → budgetCase。
    const std::uint32_t ctxRemaining = session.max_ctx - p;
    const bool budgetCase = (!rejected && !eosStop && s >= options.emit_budget);
    std::uint32_t advance = budgetCase ? (options.emit_budget - 1) : s;
    advance = std::min(advance, std::min(s, ctxRemaining));
    out.budget_stop = budgetCase;

    if (options.collect_draft_logits) {
        out.draft_logits.resize(k);
        for (std::size_t i = 0; i < k; ++i) {
            out.draft_logits[i].assign(rows + i * vocab, rows + (i + 1) * vocab);
        }
    }

    // 6) accept(All)：收分支并保留推进后的状态。
    st = accept_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
    if (!st.ok()) return st;

    // 7) commit 滚动重放到 target = p+advance（重放末步写出位置 target 的精确 logits）。
    const std::uint32_t target = p + advance;
    std::uint32_t replayed = 0;
    st = commit_qwen4exp_session(cache, queues, pool, plan, weights, session, checkpoint, target,
                                 &replayed, advance > 0 ? next.id : 0, task, options.nextn);
    if (!st.ok()) return st;
    out.replayed = replayed;
    out.committed = true;
    out.committed_position = session.position;

    // 8) 拒绝位 / eos 位 / 全对 bonus：
    if (rejected || eosStop) {
        // bonus_token 已在位置 p+s 的验证行上采样（与精确 logits 逐位一致，I02 §5）；
        // bonus_logits 给位置 p+s 的精确 logits（s==0 取 last_logits，否则重放末步）。
        const float* exact = (s == 0) ? last_logits : static_cast<const float*>(next.ptr);
        out.bonus_token = sampledToken;
        if (options.collect_bonus_logits) out.bonus_logits.assign(exact, exact + vocab);
        out.eos_at_bonus = eosStop;
    } else if (!budgetCase) {
        // 全对：bonus 从位置 p+k 的精确 logits（commit 重放末步 next）采样（1 个 u）。
        const float* exact = static_cast<const float*>(next.ptr);
        std::int32_t y = 0;
        if (!pipe.samplePlain(exact, vocab, y)) ++out.sampling_fallbacks;
        out.bonus_token = y;
        if (options.collect_bonus_logits) out.bonus_logits.assign(exact, exact + vocab);
        out.eos_at_bonus = (options.eos_id >= 0 && y == options.eos_id);
    } else {
        // 预算边界：不采样 bonus、不消费随机数（保持与逐步采样随机序列对齐）。
        out.bonus_token = -1;
        out.eos_at_bonus = false;
    }
    finish();
    return okStatus(task);
}

}  // namespace

// ---------------------------------------------------------------------------
// ScriptedDraftSource
// ---------------------------------------------------------------------------

ScriptedDraftSource::ScriptedDraftSource(std::string name, std::vector<std::int32_t> chain,
                                         std::uint32_t block_len,
                                         std::vector<DraftInjection> schedule,
                                         std::uint32_t base_position)
    : name_(std::move(name)),
      chain_(std::move(chain)),
      block_len_(block_len),
      schedule_(std::move(schedule)),
      base_position_(base_position) {
    if (schedule_.empty()) schedule_.push_back(DraftInjection{});
}

DraftBlock ScriptedDraftSource::draft(const PromptState& st, const Qwen4expPlan& plan,
                                      std::string_view task) {
    (void)task;
    const std::uint64_t callIndex = calls_++;
    DraftInjection inj = schedule_[static_cast<std::size_t>(callIndex % schedule_.size())];
    if (inj.pattern == DraftInjection::Pattern::Empty) return DraftBlock{};  // 空块退回单步
    if (st.position < base_position_) return DraftBlock{};
    const std::size_t produced = static_cast<std::size_t>(st.position - base_position_);
    if (produced >= chain_.size()) return DraftBlock{};
    const auto& hp = plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    std::size_t k = std::min<std::size_t>(block_len_, chain_.size() - produced);
    if (k == 0) return DraftBlock{};

    // Partial：前 partial_m 位正确，第 partial_m 位起取错；若 k <= partial_m 则整块
    // 落在正确前缀内（等价全对，首不匹配 m=k）。
    const std::uint32_t partialM =
        (inj.pattern == DraftInjection::Pattern::Partial) ? inj.partial_m : 0u;

    DraftBlock block;
    block.tokens.resize(k);
    block.confidence.resize(k);
    for (std::size_t j = 0; j < k; ++j) {
        const std::int32_t truth = chain_[produced + j];
        bool correct = false;
        switch (inj.pattern) {
            case DraftInjection::Pattern::AllCorrect:
                correct = true;
                break;
            case DraftInjection::Pattern::Partial:
                correct = (j < partialM);
                break;
            case DraftInjection::Pattern::AllWrong:
            case DraftInjection::Pattern::Empty:
                correct = false;
                break;
        }
        const std::int32_t tok = correct ? truth : wrongTokenOf(truth, vocab);
        if (correct) {
            block.tokens[j] = tok;
        } else {
            // 真值越界（非法 id）时 wrongToken 退化为原值；测试链都取合法 id。
            block.tokens[j] = (truth >= 0 && truth < static_cast<std::int32_t>(vocab))
                                  ? tok
                                  : static_cast<std::int32_t>(vocab);  // 非法 id 也用于边界用例
        }
        block.confidence[j] = correct ? 1.0f : 0.5f;
    }
    block.source = name_;
    block.block_len = static_cast<std::uint32_t>(k);
    return block;
}

// ---------------------------------------------------------------------------
// verify_draft
// ---------------------------------------------------------------------------

// I02 原签名（Greedy 默认路径）：委托到带 mode 的实现，行为与 I02 逐位不变。
HybridStatus verify_draft(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                          const Qwen4expPlan& plan, const Qwen4expWeights& weights,
                          Qwen4expSession& session, const Qwen4expSession& checkpoint,
                          const DraftBlock& draft, const float* last_logits, VerifyResult& out,
                          const VerifyOptions& options, std::string_view task) {
    return verify_draft(cache, queues, pool, plan, weights, session, checkpoint, draft, last_logits,
                        out, VerifyMode::Greedy, options, task);
}

// I06：带 mode 的入口（Greedy 走 I02 原实现；Sampling 走 verifyDraftSampling）。
HybridStatus verify_draft(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                          const Qwen4expPlan& plan, const Qwen4expWeights& weights,
                          Qwen4expSession& session, const Qwen4expSession& checkpoint,
                          const DraftBlock& draft, const float* last_logits, VerifyResult& out,
                          VerifyMode mode, const VerifyOptions& options, std::string_view task) {
    if (mode == VerifyMode::Sampling) {
        return verifyDraftSampling(cache, queues, pool, plan, weights, session, checkpoint, draft,
                                   last_logits, out, options, task);
    }
    const double t0 = nowSec();
    out = VerifyResult{};
    auto finish = [&]() { out.verify_wall_sec = nowSec() - t0; };
    const Qwen4expHparams& hp = plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    if (last_logits == nullptr) {
        return invalidArg("last_logits", "last_logits 不能为空", task);
    }
    if (vocab == 0) return invalidArg("plan", "plan.n_vocab 为 0", task);
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    if (session.txn.mask != 0) {
        return invalidArg("session", "会话有活动分支（先 accept/discard）", task);
    }
    if (session.tokens_seen.size() != session.position) {
        return invalidArg("session", "tokens_seen 与 position 不一致", task);
    }
    const std::uint32_t p = session.position;
    auto fillSingleStep = [&](std::int32_t token) {
        out.accepted = 0;
        out.first_mismatch = 0;
        out.bonus_token = token;
        if (options.collect_bonus_logits) out.bonus_logits.assign(last_logits, last_logits + vocab);
        out.eos_at_bonus = (options.eos_id >= 0 && token == options.eos_id);
        out.budget_stop = false;
        out.committed = false;
        out.committed_position = p;
        out.replayed = 0;
        finish();
    };

    const std::size_t nRequested = draft.tokens.size();
    // 空草稿块：不改会话，等价单步（纠正 token = 位置 p 的主模型 argmax）。
    if (nRequested == 0) {
        out.draft_len = 0;
        fillSingleStep(argmaxRow(last_logits, vocab));
        return okStatus(task);
    }
    if (nRequested > kQwen4expVerifyMaxBlock) {
        return invalidArg("draft", "草稿块长度 " + std::to_string(nRequested) + " 超过上限 " +
                                      std::to_string(kQwen4expVerifyMaxBlock),
                          task);
    }
    if (options.emit_budget == 0) {
        return invalidArg("emit_budget", "emit_budget 必须 >= 1", task);
    }
    if (static_cast<std::uint64_t>(p) + nRequested > session.max_ctx) {
        return capacity("position", "position + draft.tokens.size() 超过 max_ctx", task);
    }
    if (checkpoint.max_ctx != session.max_ctx || checkpoint.n_layer != session.n_layer ||
        checkpoint.position != p ||
        checkpoint.tokens_seen.size() != static_cast<std::size_t>(p)) {
        return invalidArg("checkpoint", "checkpoint 必须是 session 在当前位置的 fork", task);
    }
    if (checkpoint.txn.mask != 0) {
        return invalidArg("checkpoint", "检查点有活动分支（先 accept/discard）", task);
    }

    // 合法 token 前缀 k：越界 id 无法送进嵌入表，遇到即停（该位置视作不匹配）。
    std::size_t k = 0;
    while (k < nRequested) {
        const std::int64_t t = draft.tokens[k];
        if (t < 0 || t >= static_cast<std::int64_t>(vocab)) break;
        ++k;
    }
    out.draft_len = static_cast<std::uint32_t>(k);
    if (k == 0) {
        // 首位非法 id：视作位置 0 不匹配；不 append、不改会话，纠正 token 取 last_logits。
        fillSingleStep(argmaxRow(last_logits, vocab));
        return okStatus(task);
    }

    // 1) branch(All)：验证期间活动分支（fork/commit 被 I01 契约拒收）。
    HybridStatus st = branch_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
    if (!st.ok()) return st;

    // 2) 临时缓冲：验证批量 logits [k, vocab] + 位置 p+s 的精确 logits [1, vocab]。
    BufLease batch;
    BufLease next;
    st = leaseBuffer(&pool, static_cast<std::uint64_t>(k) * vocab * sizeof(float),
                     "i02.batch_logits", task, batch);
    if (!st.ok()) {
        (void)discard_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
        return st;
    }
    st = leaseBuffer(&pool, static_cast<std::uint64_t>(vocab) * sizeof(float), "i02.next_logits",
                     task, next);
    if (!st.ok()) {
        (void)discard_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
        return st;
    }

    // 3) 因果块一次批量前向：T=k append。
    st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, draft.tokens.data(),
                                 static_cast<std::uint32_t>(k), batch.id, task,
                                 options.batch_export != nullptr ? *options.batch_export
                                                                 : Qwen4expLayerExport{},
                                 options.nextn);
    if (!st.ok()) {
        // 失败时尽力回到分支点（append 失败不推进 position；已写行的清理以 discard 为准）。
        (void)discard_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
        return st;
    }
    const float* rows = static_cast<const float*>(batch.ptr);
    auto targetAt = [&](std::uint32_t i) -> std::int32_t {
        // 位置 p+i 的主模型 argmax：i==0 取 last_logits；i>=1 取批量行 i-1。
        return (i == 0) ? argmaxRow(last_logits, vocab) : argmaxRow(rows + (i - 1) * vocab, vocab);
    };

    // 4) 逐位对拍：首个不匹配位置 m（全对 m=k；非法 id 截断时 m=k 视作该位不匹配）。
    std::uint32_t m = static_cast<std::uint32_t>(k);
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(k); ++i) {
        if (targetAt(i) != draft.tokens[i]) {
            m = i;
            break;
        }
    }
    out.first_mismatch = m;
    // eos 截断：位置 ≤m 上最先 argmax==eos 的位置（已匹配的草稿里出现 eos 也在那里停）。
    std::uint32_t s = m;
    if (options.eos_id >= 0) {
        for (std::uint32_t i = 0; i <= m; ++i) {
            if (targetAt(i) == options.eos_id) {
                s = i;
                break;
            }
        }
    }

    // 5) 预算边界：accepted 已能填满本轮 emit 预算 → 提交到 p+emit_budget-1（照 G10
    //    max_tokens 处「最后 emitted token 不消费」）。
    //    commit target 的统一上界（防御，同时受四个量约束）：
    //      target = p + advance ≤ p + s          （不越过已接受位置 p+s）
    //                            ≤ p + k          （不越过验证批量已推进到的 p+k）
    //                            ≤ max_ctx        （不越过上下文上限；ctxRemaining = max_ctx-p）
    //    对合法输入，预算边界必有 emit_budget ≤ s ≤ k ≤ max_ctx-p 且 emit_budget-1 < s ≤ k，
    //    故下面的 min 夹取不改变结果；它把「commit target 永不超过已确认位置与 max_ctx」
    //    的不变量写进代码，防止将来 emit_budget 来源变化（例如同时受 max_ctx 约束的新调用方）
    //    时越界。
    const std::uint32_t ctxRemaining = session.max_ctx - p;
    const bool budgetCase = (s >= options.emit_budget);
    std::uint32_t advance = budgetCase ? (options.emit_budget - 1) : s;
    advance = std::min(advance, std::min(s, ctxRemaining));
    out.accepted = s;
    out.budget_stop = budgetCase;

    if (options.collect_draft_logits) {
        out.draft_logits.resize(k);
        for (std::size_t i = 0; i < k; ++i) {
            out.draft_logits[i].assign(rows + i * vocab, rows + (i + 1) * vocab);
        }
    }

    // 6) accept(All)：收分支并保留推进后的状态（commit 要求无活动分支）。
    st = accept_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
    if (!st.ok()) return st;

    // 7) commit 滚动重放到 target = p+advance：恢复 checkpoint 后逐 token T=1 重放
    //    （一致部分接受；重放末步写出位置 target 的精确 logits 到 next）。
    const std::uint32_t target = p + advance;
    std::uint32_t replayed = 0;
    st = commit_qwen4exp_session(cache, queues, pool, plan, weights, session, checkpoint, target,
                                 &replayed, advance > 0 ? next.id : 0, task, options.nextn);
    if (!st.ok()) return st;
    out.replayed = replayed;
    out.committed = true;
    out.committed_position = session.position;

    // 8) 纠正 / bonus token = 位置 p+s 的精确 logits argmax（逐步 greedy 的下一步）：
    //    s==0 取 last_logits；s>0（非预算边界）取 commit 重放末步输出。
    if (!budgetCase) {
        const float* exact = (s == 0) ? last_logits : static_cast<const float*>(next.ptr);
        out.bonus_token = argmaxRow(exact, vocab);
        if (options.collect_bonus_logits) out.bonus_logits.assign(exact, exact + vocab);
    } else {
        // 预算边界：不再产出纠正 token，仅记录验证 logits 的 argmax 供观察。
        const float* src = (s == 0) ? last_logits : rows + (s - 1) * vocab;
        out.bonus_token = argmaxRow(src, vocab);
        if (options.collect_bonus_logits) out.bonus_logits.assign(src, src + vocab);
    }
    out.eos_at_bonus = (options.eos_id >= 0 && out.bonus_token == options.eos_id);
    finish();
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// generate_qwen4exp_spec
// ---------------------------------------------------------------------------

HybridStatus generate_qwen4exp_spec(rt::PipelineCache& cache, rt::QueueSet& queues,
                                    rt::BufferPool& pool, const Qwen4expPlan& plan,
                                    const Qwen4expWeights& weights, Qwen4expSession& session,
                                    const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                                    std::int32_t eos_id, std::uint32_t max_tokens,
                                    DraftSource* source, const Qwen4expSpecConfig& config,
                                    Qwen4expSpecResult& out,
                                    const std::function<bool()>& should_cancel,
                                    std::string_view task) {
    const double genT0 = nowSec();
    out = Qwen4expSpecResult{};

    // 开关默认关：不进入投机循环，直接走 G10 原路径（零变化；不碰草稿源）。
    if (!qwen4exp_spec_enabled()) {
        Qwen4expGenerateResult g;
        const HybridStatus st =
            generate_qwen4exp(cache, queues, pool, plan, weights, session, prompt_ids,
                              prompt_tokens, eos_id, max_tokens, config.collect_step_logits, g,
                              should_cancel, task);
        out.spec_active = false;
        out.prompt_tokens = g.prompt_tokens;
        out.prompt_ids = std::move(g.prompt_ids);
        out.tokens = std::move(g.tokens);
        out.finish_reason = std::move(g.finish_reason);
        out.cancelled = g.cancelled;
        if (config.collect_step_logits) out.step_logits = std::move(g.step_logits);
        out.stats.generate_wall_sec = nowSec() - genT0;
        return st;
    }

    // I06 采样分发（QWEN4EXP_SAMPLING=1 才走；默认 0 = 下面的 I02 贪心循环逐位不变）。
    if (qwen4exp_sampling_enabled()) {
        return generate_qwen4exp_spec_sampling(cache, queues, pool, plan, weights, session,
                                               prompt_ids, prompt_tokens, eos_id, max_tokens, source,
                                               config, out, should_cancel, task);
    }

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

    // I-int 联调胶水（可选；glue == nullptr 时以下全部不生效，与 I02 原循环逐位相同）。
    const Qwen4expSpecGlue* glue = config.glue;
    std::string glueErr;
    auto glueFail = [&](const char* what) {
        return invalidArg("glue", std::string(what) + " 失败: " + glueErr, task);
    };
    if (glue != nullptr && glue->attach_session != nullptr) {
        if (!glue->attach_session(glue->ctx, pool, session, &glueErr)) {
            return glueFail("attach_session(session)");
        }
    }
    const bool wantExport =
        (glue != nullptr && !glue->export_layers.empty() && glue->feed_features != nullptr);
    ExportHost prefillExport;
    Qwen4expLayerExport prefillSpec{};
    if (wantExport) {
        prefillExport.setup(glue->export_layers, static_cast<std::uint32_t>(hp.n_embd),
                            prompt_tokens);
        prefillSpec = prefillExport.spec;
    }

    // prefill（G10 同款）：T=prompt_tokens 一次 append，last_logits = 末行。
    BufLease prefill;
    HybridStatus st = leaseBuffer(&pool,
                                  static_cast<std::uint64_t>(prompt_tokens) * vocab * sizeof(float),
                                  "i02.prefill_logits", task, prefill);
    if (!st.ok()) return st;
    st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, prompt_ids,
                                 prompt_tokens, prefill.id, task, prefillSpec,
                                 glue != nullptr ? glue->hook : nullptr);
    if (!st.ok()) return st;
    if (wantExport) {
        const float* concat = prefillExport.pack(prompt_tokens);
        if (!glue->feed_features(glue->ctx, concat, prompt_tokens, 0, &glueErr)) {
            return glueFail("feed_features(prefill)");
        }
        prefillExport = ExportHost{};
    }
    std::vector<float> last_logits(vocab);
    std::memcpy(last_logits.data(),
                static_cast<const float*>(prefill.ptr) +
                    static_cast<std::size_t>(prompt_tokens - 1) * vocab,
                static_cast<std::size_t>(vocab) * sizeof(float));
    prefill.reset();

    // 检查点会话（与主会话同 plan/max_ctx；首次遇到非空草稿块时 open 并每轮 fork；
    // 全程退回单步时不分配检查点状态缓冲，内存与 G10 相同）。
    Qwen4expSession checkpoint;
    struct CheckpointGuard {
        rt::BufferPool* pool;
        Qwen4expSession* s;
        ~CheckpointGuard() { release_qwen4exp_session(*pool, s); }
    } ckGuard{&pool, &checkpoint};

    BufLease rowOut;  // 纠正 token 的 append 输出 [1, vocab]
    st = leaseBuffer(&pool, static_cast<std::uint64_t>(vocab) * sizeof(float), "i02.row_out", task,
                     rowOut);
    if (!st.ok()) return st;

    std::uint32_t cap = (config.max_block_cap == 0) ? kQwen4expSpecMaxBlock : config.max_block_cap;
    cap = std::min(cap, kQwen4expSpecMaxBlock);
    cap = std::min(cap, kQwen4expVerifyMaxBlock);
    ExportHost batchExport;  // 验证批量 append 的中间层导出缓冲（每层 [cap, n_embd]）
    if (wantExport) {
        batchExport.setup(glue->export_layers, static_cast<std::uint32_t>(hp.n_embd), cap);
    }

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
        // 本轮请求块长：min(config.block_len, cap, source->max_block(), 剩余上下文)。
        std::uint32_t kReq = (config.block_len == 0) ? 1u : config.block_len;
        if (source == nullptr || !source->available()) kReq = 0;
        if (source != nullptr && source->max_block() > 0) kReq = std::min(kReq, source->max_block());
        kReq = std::min(kReq, cap);
        if (session.max_ctx <= session.position) kReq = 0;
        else kReq = std::min(kReq, session.max_ctx - session.position);
        // 不验证本轮产出上限（max_tokens 剩余）之外的草稿位：超出部分不会被 emit。
        kReq = std::min(kReq, max_tokens - generated);

        DraftBlock draft;
        if (kReq >= 1) {
            if (glue != nullptr && glue->before_draft != nullptr) {
                if (!glue->before_draft(glue->ctx, session, last_logits.data(), vocab, &glueErr)) {
                    return glueFail("before_draft");
                }
            }
            const std::int32_t hiddenPtr = (glue != nullptr && glue->prompt_hidden_ptr != nullptr)
                                               ? glue->prompt_hidden_ptr(glue->ctx, session)
                                               : 0;
            const PromptState ps{session.tokens_seen, hiddenPtr, session.position};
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

        // 空块不需要 checkpoint 副本；非空块先 fork 当前位置检查点。
        if (!draft.tokens.empty()) {
            if (checkpoint.max_ctx == 0) {
                st = open_qwen4exp_session(pool, plan, session.max_ctx, checkpoint, task);
                if (!st.ok()) return st;
                if (glue != nullptr && glue->attach_session != nullptr) {
                    if (!glue->attach_session(glue->ctx, pool, checkpoint, &glueErr)) {
                        return glueFail("attach_session(checkpoint)");
                    }
                }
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
        vo.nextn = (glue != nullptr) ? glue->hook : nullptr;
        vo.batch_export = wantExport ? &batchExport.spec : nullptr;
        VerifyResult vr;
        const double vT0 = nowSec();
        st = verify_draft(cache, queues, pool, plan, weights, session, checkpoint, draft,
                          last_logits.data(), vr, vo, task);
        const double vSec = nowSec() - vT0;
        if (!st.ok()) return st;
        out.stats.verify_ops += 1;
        out.stats.verify_wall_sec += vSec;
        out.stats.replay_steps += vr.replayed;
        if (wantExport && vr.replayed > 0) {
            // 验证批量 append 导出的行 0..replayed-1 = 位置 p..p+replayed-1 的中间层特征。
            // 用 replayed（= commit 实际推进量 advance）而非 accepted：预算边界
            // （budget_stop）轮 accepted 可大于 advance（最后一个 emitted token 不消费），
            // 特征只喂到已提交的 position，保持 context_length == session.position。
            const float* concat = batchExport.pack(vr.replayed);
            if (!glue->feed_features(glue->ctx, concat, vr.replayed, p, &glueErr)) {
                return glueFail("feed_features(accepted)");
            }
        }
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
        rec.position_before = p;
        rec.position_after = session.position;
        rec.verify_wall_sec = vSec;

        const std::uint32_t s = vr.accepted;
        bool stopNow = false;
        // 产出 accepted 个草稿 token（逐个：token 与预测它的 logits）。
        for (std::uint32_t j = 0; j < s; ++j) {
            if (config.collect_step_logits) {
                if (j == 0) {
                    out.step_logits.push_back(last_logits);
                } else {
                    out.step_logits.push_back(vr.draft_logits[j - 1]);
                }
            }
            out.tokens.push_back(draft.tokens[j]);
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
        // 纠正 / bonus token：eos → 结束（不产出、不消费 eos）；否则产出。
        if (vr.eos_at_bonus) {
            // 照 G10：step_logits 先记下预测 eos 的这一行，再停止（eos 不产出、不消费）。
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
        // 消费纠正 token：T=1 append，拿位置 p+s+1 的 logits 作为下一轮 last_logits。
        const std::int32_t c = vr.bonus_token;
        ExportHost corrExport;
        Qwen4expLayerExport corrSpec{};
        if (wantExport) {
            corrExport.setup(glue->export_layers, static_cast<std::uint32_t>(hp.n_embd), 1);
            corrSpec = corrExport.spec;
        }
        st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, &c, 1, rowOut.id,
                                     task, corrSpec, glue != nullptr ? glue->hook : nullptr);
        if (!st.ok()) return st;
        if (wantExport) {
            // 纠正 token 在位置 p+s 的特征（上下文特征补到 p+s，与 position=p+s+1 对齐）。
            const float* concat = corrExport.pack(1);
            if (!glue->feed_features(glue->ctx, concat, 1, p + s, &glueErr)) {
                return glueFail("feed_features(correction)");
            }
        }
        std::memcpy(last_logits.data(), rowOut.ptr,
                    static_cast<std::size_t>(vocab) * sizeof(float));
        rec.position_after = session.position;
        recordRound(rec);
    }
    out.finish_reason = finishReason;
    out.cancelled = cancelled;
    out.stats.rounds = roundCount;
    out.stats.generate_wall_sec = nowSec() - genT0;
    return okStatus(task);
}

}  // namespace engine
