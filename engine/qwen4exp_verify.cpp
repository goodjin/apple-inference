// engine/qwen4exp_verify.cpp —— I02：因果块验证与首个不匹配纠正（贪心先行）实现。
//
// 设计口径见 qwen4exp_verify.hpp 头注释；状态推进只消费 I01/G10 既有原语：
//   branch_qwen4exp_session / accept_qwen4exp_session（I01 事务分支）与
//   fork_qwen4exp_session / commit_qwen4exp_session（G10 检查点 + 滚动重放），
//   不新增会话状态类型、不改 G 冻结层语义、不改 I01 事务实现。
#include "qwen4exp_verify.hpp"

#include "qwen4exp_sampling.hpp"
#include "qwen4exp_draft_mtp.hpp"  // I07：nextn 预测槽布局（MtpNextnPred，只读结构体，不调用 MTP 函数）
#include "qwen4exp_kernels_moe.hpp"  // I07：截断后回退 nextn pending_h（rt::moe_copy_bytes）

#include "buffer.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>

namespace engine {
namespace {

double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// K02 重叠实验开关（默认关 = 现行为零变化）：
//   QWEN4EXP_K02_OVERLAP：恰为 "1" 才开（其余/未设 = 关；还要求胶水带 spec_draft 回调）。
//   QWEN4EXP_K02_SPEC_S ：投机假设的接受位数 s_hat（0..6，默认 1；非法值按 1）。
bool k02OverlapEnvEnabled() {
    const char* v = std::getenv("QWEN4EXP_K02_OVERLAP");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

std::uint32_t k02SpecSFromEnv() {
    const char* v = std::getenv("QWEN4EXP_K02_SPEC_S");
    if (v == nullptr || v[0] == '\0') return 1u;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 0 || n > 6) return 1u;
    return static_cast<std::uint32_t>(n);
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
// I07 截断式接受：捕获缓冲租约 + nextn 回退辅助（只在 accept_mode == Truncate 用）
// ---------------------------------------------------------------------------
struct CaptureLease {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;
    ~CaptureLease() {
        if (pool != nullptr) {
            for (rt::BufferId id : ids) {
                if (id != 0) pool->release(id, "i07.capture");
            }
        }
    }
};

HybridStatus allocCaptureBuf(rt::BufferPool& pool, std::uint64_t bytes, const char* name,
                             std::string_view task, rt::BufferId* out) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    void* p = nullptr;
    rt::BufferId id = 0;
    const rt::Status rs = pool.allocate(desc, id, p, outBytes, task);
    if (rs.code != rt::Status::Code::Ok) return runtimeError(rs, name, task);
    *out = id;
    return okStatus(task);
}

// 按批大小 k 分配捕获缓冲（见 Qwen4expAcceptCapture）：
//   layerBufs[il]   ：非 ATTN 层 [k, hc_dim]（层输入）；
//   inactiveBufs    ：非 ATTN 层 [il*3+{0,1,2}] = 非活跃 state / conv / PLE 历史快照；
//   trunkBuf        ：[k, hc_dim]（trunk 末层输出）；
//   pendingBuf      ：[hc_dim]（批量前 nextn_pending_h 快照；有 nextn 时）。
HybridStatus prepareAcceptCapture(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                  const Qwen4expSession& session, std::uint32_t k,
                                  const Qwen4expNextnHook* nextn, CaptureLease& lease,
                                  std::vector<rt::BufferId>& layerBufs,
                                  std::vector<rt::BufferId>& pleInBufs,
                                  std::vector<rt::BufferId>& inactiveBufs,
                                  Qwen4expAcceptCapture& cap, std::string_view task) {
    const Qwen4expHparams& hp = plan.hparams();
    const int nl = plan.layer_count();
    const std::uint64_t rowBytes = static_cast<std::uint64_t>(hp.hc_dim) * sizeof(float);
    const std::uint64_t layerBytes = static_cast<std::uint64_t>(k) * rowBytes;
    const std::uint64_t ssmInBytes = static_cast<std::uint64_t>(k) * hp.n_embd * sizeof(float);
    layerBufs.assign(static_cast<std::size_t>(nl), 0);
    pleInBufs.assign(static_cast<std::size_t>(nl), 0);
    inactiveBufs.assign(static_cast<std::size_t>(nl) * 3, 0);
    const std::uint64_t stateBytes = static_cast<std::uint64_t>(hp.ssm_dt_rank) * hp.ssm_state *
                                     hp.ssm_state * sizeof(float);
    const std::uint64_t convBytes =
        static_cast<std::uint64_t>(hp.ssm_d_conv - 1) * hp.ssm_conv_dim * sizeof(float);
    const std::uint64_t pleBytes =
        static_cast<std::uint64_t>(hp.ple_conv_kernel > 0 ? hp.ple_conv_kernel - 1 : 0) *
        static_cast<std::uint64_t>(hp.ple_ngram_size > 0 ? hp.ple_ngram_size : 0) * hp.hc_dim *
        sizeof(float);
    lease.pool = &pool;
    for (int il = 0; il < nl; ++il) {
        const Qwen4expLayerKind kind = plan.layer_kind(il);
        if (kind == Qwen4expLayerKind::Attn) continue;
        rt::BufferId id = 0;
        HybridStatus st = allocCaptureBuf(pool, ssmInBytes, "i07.capture_ssm_in", task, &id);
        if (!st.ok()) return st;
        lease.ids.push_back(id);
        layerBufs[static_cast<std::size_t>(il)] = id;
        if (kind == Qwen4expLayerKind::Ple) {
            rt::BufferId pid = 0;
            st = allocCaptureBuf(pool, layerBytes, "i07.capture_ple_in", task, &pid);
            if (!st.ok()) return st;
            lease.ids.push_back(pid);
            pleInBufs[static_cast<std::size_t>(il)] = pid;
        }
        for (int which = 0; which < 3; ++which) {
            if (which == 2 && kind != Qwen4expLayerKind::Ple) continue;
            const std::uint64_t nb = (which == 0) ? stateBytes : (which == 1 ? convBytes : pleBytes);
            if (nb == 0) continue;
            rt::BufferId sid = 0;
            st = allocCaptureBuf(pool, nb, "i07.capture_inactive", task, &sid);
            if (!st.ok()) return st;
            lease.ids.push_back(sid);
            inactiveBufs[static_cast<std::size_t>(il) * 3 + static_cast<std::size_t>(which)] = sid;
        }
    }
    rt::BufferId trunk = 0;
    HybridStatus st = allocCaptureBuf(pool, layerBytes, "i07.capture_trunk", task, &trunk);
    if (!st.ok()) return st;
    lease.ids.push_back(trunk);
    rt::BufferId pend = 0;
    if (nextn != nullptr && session.nextn_pending_h != 0) {
        st = allocCaptureBuf(pool, rowBytes, "i07.capture_pending", task, &pend);
        if (!st.ok()) return st;
        lease.ids.push_back(pend);
    }
    cap.layer_bufs = layerBufs.data();
    cap.ple_in_bufs = pleInBufs.data();
    cap.trunk_buf = trunk;
    cap.nextn_pending_buf = pend;
    cap.inactive_bufs = inactiveBufs.data();
    cap.tokens = k;
    return okStatus(task);
}

// 清零 [posBegin, posEnd) 行（每 slice 连续 maxCtx 行 × sliceDim 个 float）。
void zeroFloatRows(void* base, std::uint32_t nSlices, std::uint32_t maxCtx, std::uint32_t sliceDim,
                   std::uint32_t posBegin, std::uint32_t posEnd) {
    if (base == nullptr || posEnd <= posBegin) return;
    const std::uint64_t rowBytes = static_cast<std::uint64_t>(sliceDim) * sizeof(float);
    const std::uint64_t bytes = static_cast<std::uint64_t>(posEnd - posBegin) * rowBytes;
    auto* p = static_cast<std::uint8_t*>(base);
    for (std::uint32_t sl = 0; sl < nSlices; ++sl) {
        const std::uint64_t off = (static_cast<std::uint64_t>(sl) * maxCtx + posBegin) * rowBytes;
        std::memset(p + off, 0, static_cast<std::size_t>(bytes));
    }
}

// 截断后回退 MTP nextn 状态（advance < k）：批量 nextn 已推进到 p+k，要回到 p+advance：
//   - pending_h = 批量前快照（advance==0）或 trunk_out[advance−1]（advance>0）；
//   - 预测槽 valid=0（位置 p+k ≠ p+advance；下一轮 draft 不会被调用在 p+advance 上——
//     纠正位 append 会带 hook 重算 pred 到 p+advance+1）；
//   - nextn KV/indexer 的 [p+advance, p+k) 行清零（不变式：位置 ≥ position 的行恒 0）。
HybridStatus rewindNextnAfterTruncate(rt::PipelineCache& cache, rt::QueueSet& queues,
                                      const Qwen4expPlan& plan, Qwen4expSession& session,
                                      std::uint32_t p, std::uint32_t advance, std::uint32_t k,
                                      const Qwen4expAcceptCapture& capture,
                                      const Qwen4expNextnHook* nextn, std::string_view task) {
    if (nextn == nullptr || advance >= k) return okStatus(task);
    const Qwen4expHparams& hp = plan.hparams();
    const std::uint64_t hcBytes = static_cast<std::uint64_t>(hp.hc_dim) * sizeof(float);
    if (session.nextn_pending_h != 0) {
        rt::BufferId src = 0;
        std::uint64_t srcOff = 0;
        if (advance > 0 && capture.trunk_buf != 0) {
            src = capture.trunk_buf;
            srcOff = static_cast<std::uint64_t>(advance - 1) * hcBytes;
        } else if (capture.nextn_pending_buf != 0) {
            src = capture.nextn_pending_buf;
        }
        if (src != 0) {
            const rt::Status cs = rt::moe_copy_bytes(cache, queues, src, session.nextn_pending_h,
                                                     srcOff, 0, hcBytes, "i07.nextn_pending");
            if (cs.code != rt::Status::Code::Ok) {
                return runtimeError(cs, "i07.nextn_pending", task);
            }
        }
    }
    if (session.nextn_pred_cpu != nullptr) {
        auto* pred = static_cast<MtpNextnPred*>(session.nextn_pred_cpu);
        pred->valid = 0;
    }
    const std::uint32_t target = p + advance;
    const std::uint32_t end = p + k;
    if (session.nextn_kv_cpu != nullptr) {
        zeroFloatRows(session.nextn_kv_cpu, static_cast<std::uint32_t>(2 * hp.n_head_kv),
                      session.max_ctx, static_cast<std::uint32_t>(hp.head_dim), target, end);
    }
    if (session.nextn_indexer_cpu != nullptr) {
        zeroFloatRows(session.nextn_indexer_cpu, 1, session.max_ctx,
                      static_cast<std::uint32_t>(hp.indexer_key_length), target, end);
    }
    return okStatus(task);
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
    const bool truncMode = (options.accept_mode == Qwen4expAcceptMode::Truncate);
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
    // I07 Truncate：不重放全层，不需要 checkpoint（可为空会话；不做 checkpoint 校验）。
    if (!truncMode) {
        if (checkpoint.max_ctx != session.max_ctx || checkpoint.n_layer != session.n_layer ||
            checkpoint.position != p ||
            checkpoint.tokens_seen.size() != static_cast<std::size_t>(p)) {
            return invalidArg("checkpoint", "checkpoint 必须是 session 在当前位置的 fork", task);
        }
        if (checkpoint.txn.mask != 0) {
            return invalidArg("checkpoint", "检查点有活动分支（先 accept/discard）", task);
        }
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

    // 2b) I07 截断式接受：捕获缓冲（Replay 模式不分配）。
    CaptureLease capLease;
    std::vector<rt::BufferId> capLayerBufs, capPleInBufs, capInactiveBufs;
    Qwen4expAcceptCapture capture{};
    if (truncMode) {
        st = prepareAcceptCapture(pool, plan, session, static_cast<std::uint32_t>(k), options.nextn,
                                  capLease, capLayerBufs, capPleInBufs, capInactiveBufs, capture,
                                  task);
        if (!st.ok()) {
            (void)discard_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
            return st;
        }
    }

    // 3) 因果块一次批量前向：T=k append。
    st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, draft.tokens.data(),
                                 static_cast<std::uint32_t>(k), batch.id, task,
                                 options.batch_export != nullptr ? *options.batch_export
                                                                 : Qwen4expLayerExport{},
                                 options.nextn, truncMode ? &capture : nullptr);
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

    // 6) 收分支 + 推进状态（I07：Truncate 不重放全层；Replay 同 I06 现状）。
    const std::uint32_t target = p + advance;
    if (truncMode) {
        // 总是走 truncate（全对时只修正 conv/PLE 历史 ping-pong 布局）。
        const double t0 = nowSec();
        st = truncate_qwen4exp_session(cache, queues, pool, plan, weights, session, target,
                                       capture, task);
        out.truncate_wall_sec = nowSec() - t0;
        if (!st.ok()) return st;
        out.truncated = (advance < k);
        out.truncate_steps = advance;
        out.advanced = advance;
        st = rewindNextnAfterTruncate(cache, queues, plan, session, p, advance,
                                      static_cast<std::uint32_t>(k), capture, options.nextn, task);
        if (!st.ok()) return st;
    } else {
        st = accept_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
        if (!st.ok()) return st;
        // 7) commit 滚动重放到 target = p+advance（重放末步写出位置 target 的精确 logits）。
        std::uint32_t replayed = 0;
        st = commit_qwen4exp_session(cache, queues, pool, plan, weights, session, checkpoint, target,
                                     &replayed, advance > 0 ? next.id : 0, task, options.nextn);
        if (!st.ok()) return st;
        out.replayed = replayed;
        out.advanced = replayed;
    }
    out.committed = true;
    out.committed_position = session.position;

    // 8) 拒绝位 / eos 位 / 全对 bonus：
    //    Truncate：精确 logits 取验证批量行（T=k 批量行与逐步 T=1 行逐位一致，I02 §5 已证）。
    auto exactLogitsAt = [&](std::uint32_t pos0) -> const float* {
        if (truncMode) {
            if (pos0 == 0) return last_logits;
            return rows + static_cast<std::size_t>(pos0 - 1) * vocab;
        }
        return (pos0 == 0) ? last_logits : static_cast<const float*>(next.ptr);
    };
    if (rejected || eosStop) {
        // bonus_token 已在位置 p+s 的验证行上采样（与精确 logits 逐位一致，I02 §5）；
        // bonus_logits 给位置 p+s 的精确 logits（s==0 取 last_logits，否则重放末步/批量行）。
        const float* exact = exactLogitsAt(s);
        out.bonus_token = sampledToken;
        if (options.collect_bonus_logits) out.bonus_logits.assign(exact, exact + vocab);
        out.eos_at_bonus = eosStop;
    } else if (!budgetCase) {
        // 全对：bonus 从位置 p+k 的精确 logits 采样（1 个 u）。
        const float* exact = exactLogitsAt(static_cast<std::uint32_t>(k));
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
    const bool truncMode = (options.accept_mode == Qwen4expAcceptMode::Truncate);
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
    // I07 Truncate：不重放全层，不需要 checkpoint（可为空会话；不做 checkpoint 校验）。
    if (!truncMode) {
        if (checkpoint.max_ctx != session.max_ctx || checkpoint.n_layer != session.n_layer ||
            checkpoint.position != p ||
            checkpoint.tokens_seen.size() != static_cast<std::size_t>(p)) {
            return invalidArg("checkpoint", "checkpoint 必须是 session 在当前位置的 fork", task);
        }
        if (checkpoint.txn.mask != 0) {
            return invalidArg("checkpoint", "检查点有活动分支（先 accept/discard）", task);
        }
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

    // 2b) I07 截断式接受：捕获缓冲（SSM/PLE 层输入 / trunk 输出 / nextn 快照 / 非活跃
    //     ping-pong 快照）。Replay 模式不分配（零变化）。
    CaptureLease capLease;
    std::vector<rt::BufferId> capLayerBufs, capPleInBufs, capInactiveBufs;
    Qwen4expAcceptCapture capture{};
    if (truncMode) {
        st = prepareAcceptCapture(pool, plan, session, static_cast<std::uint32_t>(k), options.nextn,
                                  capLease, capLayerBufs, capPleInBufs, capInactiveBufs, capture,
                                  task);
        if (!st.ok()) {
            (void)discard_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
            return st;
        }
    }

    // 3) 因果块一次批量前向：T=k append。
    st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, draft.tokens.data(),
                                 static_cast<std::uint32_t>(k), batch.id, task,
                                 options.batch_export != nullptr ? *options.batch_export
                                                                 : Qwen4expLayerExport{},
                                 options.nextn, truncMode ? &capture : nullptr);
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

    // 6) 收分支 + 推进状态。
    //    Replay  ：accept(All) → commit 滚动重放到 p+advance（重放 advance 步全层前向）。
    //    Truncate：advance < k → truncate（KV/indexer 清零 [p+advance, p+k) 行；SSM/conv/PLE
    //              状态恢复分支快照后只重放 advance 步的状态更新段）；advance == k（全对）→
    //              等价 accept(All)（状态已在 p+k）。checkpoint 不使用。
    const std::uint32_t target = p + advance;
    if (truncMode) {
        // 总是走 truncate：advance < k 时截断（清尾行 + 状态重放 advance 步）；advance == k
        // （全对）时只修正 conv/PLE 历史的 ping-pong 布局（SSM 递推/KV/indexer 已逐位一致）。
        const double t0 = nowSec();
        st = truncate_qwen4exp_session(cache, queues, pool, plan, weights, session, target,
                                       capture, task);
        out.truncate_wall_sec = nowSec() - t0;
        if (!st.ok()) return st;
        out.truncated = (advance < k);
        out.truncate_steps = advance;
        out.replayed = 0;
        out.advanced = advance;
        // MTP nextn 状态回退（advance < k 时批量 nextn 已推进到 p+k）。
        st = rewindNextnAfterTruncate(cache, queues, plan, session, p, advance,
                                      static_cast<std::uint32_t>(k), capture, options.nextn, task);
        if (!st.ok()) return st;
    } else {
        // 6) accept(All)：收分支并保留推进后的状态（commit 要求无活动分支）。
        st = accept_qwen4exp_session(pool, plan, session, kQwen4expStateAll, task);
        if (!st.ok()) return st;

        // 7) commit 滚动重放到 target = p+advance：恢复 checkpoint 后逐 token T=1 重放
        //    （一致部分接受；重放末步写出位置 target 的精确 logits 到 next）。
        std::uint32_t replayed = 0;
        st = commit_qwen4exp_session(cache, queues, pool, plan, weights, session, checkpoint, target,
                                     &replayed, advance > 0 ? next.id : 0, task, options.nextn);
        if (!st.ok()) return st;
        out.replayed = replayed;
        out.advanced = replayed;
    }
    out.committed = true;
    out.committed_position = session.position;

    // 8) 纠正 / bonus token = 位置 p+s 的精确 logits argmax（逐步 greedy 的下一步）：
    //    s==0 取 last_logits；s>0 非预算边界取 commit 重放末步输出（Replay）或验证批量行
    //    s−1（Truncate；T=k 批量行与逐步 T=1 行逐位一致，I02 §5 已证）。
    if (!budgetCase) {
        const float* exact = (s == 0) ? last_logits
                                      : (truncMode ? rows + static_cast<std::size_t>(s - 1) * vocab
                                                   : static_cast<const float*>(next.ptr));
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
    const double prefillT0 = nowSec();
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
    out.stats.prefill_wall_sec = nowSec() - prefillT0;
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

    // I07 接受路径开关（QWEN4EXP_ACCEPT_MODE；默认 replay = I02 现状零变化）。
    const Qwen4expAcceptMode acceptMode = qwen4exp_accept_mode_from_env();
    const bool truncMode = (acceptMode == Qwen4expAcceptMode::Truncate);
    // K02 重叠态（默认关）：胶水带 spec_draft + QWEN4EXP_K02_OVERLAP=1 才启用。
    const bool k02Active =
        (glue != nullptr && glue->spec_draft != nullptr) && k02OverlapEnvEnabled();
    const std::uint32_t k02SpecS = k02Active ? k02SpecSFromEnv() : 0u;
    // 上一次 verify 期间投机产出、且假设已成立的下一轮草稿（命中时本轮采用）。
    DraftBlock k02Pending;
    bool k02PendingValid = false;
    std::uint32_t k02PendingPos = 0;
    // 一轮的投机草稿任务（主线程起线程 → verify（GPU）并发 → join → 轮末判定）。
    struct K02SpecJob {
        bool started = false;
        std::uint32_t positionHat = 0;
        std::int32_t anchorHat = 0;
        double spawnStart = 0.0, spawnEnd = 0.0;
        double threadStart = 0.0, threadEnd = 0.0;
        double joinBegin = 0.0, joinEnd = 0.0;
        DraftBlock block;
        std::thread thread;
    };
    std::uint32_t generated = 0;
    std::uint64_t roundCount = 0;
    std::string finishReason = "length";
    bool cancelled = false;
    while (generated < max_tokens) {
        const double roundT0 = nowSec();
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
        double draftWall = 0.0;
        bool k02SpecUsed = false;
        if (kReq >= 1) {
            const double dT0 = nowSec();
            if (glue != nullptr && glue->before_draft != nullptr) {
                if (!glue->before_draft(glue->ctx, session, last_logits.data(), vocab, &glueErr)) {
                    return glueFail("before_draft");
                }
            }
            const std::int32_t hiddenPtr = (glue != nullptr && glue->prompt_hidden_ptr != nullptr)
                                               ? glue->prompt_hidden_ptr(glue->ctx, session)
                                               : 0;
            const PromptState ps{session.tokens_seen, hiddenPtr, session.position};
            if (k02Active && k02PendingValid && k02PendingPos == session.position) {
                // K02 命中采用：草稿已在上一轮 verify（GPU）期间由后台线程算好，本轮不付草稿
                // 墙钟、不调 source->draft()（不碰会话/事务状态）。
                draft = std::move(k02Pending);
                k02Pending = DraftBlock{};
                k02PendingValid = false;
                k02SpecUsed = true;
                ++out.stats.k02_used;
            } else {
                k02PendingValid = false;
                draft = source->draft(ps, plan, task);
                draftWall = nowSec() - dT0;
                ++out.stats.draft_calls;
            }
        }
        out.stats.draft_wall_sec += draftWall;
        if (draft.tokens.size() > kReq) {
            draft.tokens.resize(kReq);
            if (draft.confidence.size() > kReq) draft.confidence.resize(kReq);
            draft.block_len = kReq;
        }
        if (draft.tokens.empty()) ++out.stats.empty_blocks;
        out.stats.drafted_tokens += draft.tokens.size();

        // 空块不需要 checkpoint 副本；非空块先 fork 当前位置检查点。
        // I07 Truncate：不重放全层，不需要 checkpoint（省去每轮 fork 的全量状态拷贝）。
        if (!draft.tokens.empty() && !truncMode) {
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
        // K02 重叠态：verify（GPU）开始前起后台线程，按假设 H(s_hat) 产「下一轮」草稿——
        // 本轮 accept s_hat 位 → 下一轮位置 p_hat = p + s_hat + 1、anchor_hat =
        // draft.tokens[s_hat + 1]（草稿自己对位置 p_hat 的预测）。线程只读源上下文（不碰
        // 会话/验证窗口的事务状态）；主线程 verify 返回后立即 join（在 feed_features 写源
        // 上下文之前），轮末按实际 position/anchor 判定假设成立与否。
        K02SpecJob k02Job;
        if (k02Active && !draft.tokens.empty() &&
            draft.tokens.size() > static_cast<std::size_t>(k02SpecS + 1u)) {
            k02Job.positionHat = p + k02SpecS + 1u;
            k02Job.anchorHat = draft.tokens[k02SpecS + 1u];
            k02Job.spawnStart = nowSec();
            const Qwen4expSpecGlue* gcue = glue;
            k02Job.thread = std::thread([&k02Job, gcue]() {
                k02Job.threadStart = nowSec();
                DraftBlock b;
                const bool okSpec =
                    gcue->spec_draft(gcue->ctx, k02Job.positionHat, k02Job.anchorHat, &b);
                k02Job.block = (okSpec && !b.tokens.empty()) ? std::move(b) : DraftBlock{};
                k02Job.threadEnd = nowSec();
            });
            k02Job.spawnEnd = nowSec();
            k02Job.started = true;
        }
        VerifyOptions vo;
        vo.eos_id = eos_id;
        vo.emit_budget = (max_tokens - generated == 0) ? 1u : (max_tokens - generated);
        vo.collect_draft_logits =
            config.collect_draft_logits || (config.collect_step_logits && draft.tokens.size() > 1);
        vo.collect_bonus_logits = true;
        vo.nextn = (glue != nullptr) ? glue->hook : nullptr;
        vo.batch_export = wantExport ? &batchExport.spec : nullptr;
        vo.accept_mode = acceptMode;
        VerifyResult vr;
        const double vT0 = nowSec();
        st = verify_draft(cache, queues, pool, plan, weights, session, checkpoint, draft,
                          last_logits.data(), vr, vo, task);
        const double vEnd = nowSec();
        if (k02Job.started) {
            k02Job.joinBegin = nowSec();
            k02Job.thread.join();
            k02Job.joinEnd = nowSec();
        }
        const double vSec = vEnd - vT0;
        if (!st.ok()) return st;
        // K02：本轮投机 job 的计账公共部分；drop 用于「判定前生成就结束」的出口（预算/eos）。
        auto k02JoinBlock = [&]() -> double {
            return (k02Job.threadEnd > k02Job.joinBegin) ? (k02Job.threadEnd - k02Job.joinBegin)
                                                         : 0.0;
        };
        auto k02Drop = [&]() {
            if (!k02Job.started) return;
            const double threadWall = k02Job.threadEnd - k02Job.threadStart;
            out.stats.k02_jobs += 1;
            out.stats.k02_dropped += 1;
            out.stats.k02_spec_wall_sec += threadWall;
            out.stats.k02_join_wait_sec += k02JoinBlock();
            out.stats.k02_overlap_wall_sec +=
                std::min(threadWall, std::max(0.0, vEnd - k02Job.threadStart));
            out.stats.k02_spawn_wall_sec += (k02Job.spawnEnd - k02Job.spawnStart);
        };
        out.stats.verify_ops += 1;
        out.stats.verify_wall_sec += vSec;
        out.stats.replay_steps += vr.replayed;
        out.stats.truncated_rounds += vr.truncated ? 1 : 0;
        out.stats.truncate_steps += vr.truncate_steps;
        out.stats.truncate_wall_sec += vr.truncate_wall_sec;
        if (wantExport && vr.advanced > 0) {
            // 验证批量 append 导出的行 0..advanced-1 = 位置 p..p+advanced-1 的中间层特征。
            // 用 advanced（= 实际推进量：Replay == replayed、Truncate == advance）而非
            // accepted：预算边界（budget_stop）轮 accepted 可大于 advance（最后一个 emitted
            // token 不消费），特征只喂到已提交的 position，保持 context_length == position。
            const float* concat = batchExport.pack(vr.advanced);
            if (!glue->feed_features(glue->ctx, concat, vr.advanced, p, &glueErr)) {
                return glueFail("feed_features(accepted)");
            }
        }
        ++roundCount;
        double correctionWall = 0.0;
        auto recordRound = [&](Qwen4expSpecRound& r) {
            r.round_wall_sec = nowSec() - roundT0;
            if (config.collect_rounds) out.rounds.push_back(r);
            if (glue != nullptr && glue->on_round != nullptr) {
                const std::string srcName =
                    !draft.source.empty() ? draft.source
                                          : ((source != nullptr) ? source->name() : std::string());
                Qwen4expRoundObservation ob;
                ob.source = srcName.c_str();
                ob.draft_len = r.draft_len;
                ob.accepted = r.accepted;
                ob.emitted = r.emitted;
                ob.replayed = r.replayed;
                ob.advanced = r.advanced;
                ob.truncated = r.truncated;
                ob.draft_wall_sec = r.draft_wall_sec;
                ob.verify_wall_sec = r.verify_wall_sec;
                ob.round_wall_sec = r.round_wall_sec;
                ob.correction_wall_sec = correctionWall;
                glue->on_round(glue->ctx, ob);
            }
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
        rec.truncated = vr.truncated;
        rec.advanced = vr.advanced;
        rec.truncate_steps = vr.truncate_steps;
        rec.truncate_wall_sec = vr.truncate_wall_sec;
        rec.draft_wall_sec = draftWall;
        rec.k02_spec_used = k02SpecUsed;
        rec.k02_spec_started = k02Job.started;
        rec.k02_join_wait_sec = k02Job.started ? k02JoinBlock() : 0.0;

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
            k02Drop();
            rec.position_after = session.position;
            recordRound(rec);
            break;
        }
        // 纠正 / bonus token：eos → 结束（不产出、不消费 eos）；否则产出。
        if (vr.eos_at_bonus) {
            // 照 G10：step_logits 先记下预测 eos 的这一行，再停止（eos 不产出、不消费）。
            if (config.collect_step_logits) out.step_logits.push_back(vr.bonus_logits);
            finishReason = "eos";
            k02Drop();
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
            k02Drop();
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
        const double cT0 = nowSec();
        st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, &c, 1, rowOut.id,
                                     task, corrSpec, glue != nullptr ? glue->hook : nullptr);
        correctionWall = nowSec() - cT0;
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
        // K02：纠正 append 之后实际下一轮状态已定（session.position 与 last_logits）→ 判定
        // 本轮 verify 期间投机草稿的假设是否成立：成立 → 下一轮采用（命中）；否则作废并计入
        // 错误分支浪费。判定本身不改会话/草稿源状态。
        if (k02Job.started) {
            const double threadWall = k02Job.threadEnd - k02Job.threadStart;
            const std::int32_t actualAnchor = argmaxRow(last_logits.data(), vocab);
            const bool k02Hit = (!k02Job.block.tokens.empty()) && (vr.advanced == k02SpecS) &&
                                (session.position == k02Job.positionHat) &&
                                (actualAnchor == k02Job.anchorHat);
            out.stats.k02_jobs += 1;
            out.stats.k02_spec_wall_sec += threadWall;
            out.stats.k02_join_wait_sec += k02JoinBlock();
            out.stats.k02_overlap_wall_sec +=
                std::min(threadWall, std::max(0.0, vEnd - k02Job.threadStart));
            out.stats.k02_spawn_wall_sec += (k02Job.spawnEnd - k02Job.spawnStart);
            rec.k02_spec_hit = k02Hit;
            if ((vr.advanced == k02SpecS) && (session.position == k02Job.positionHat)) {
                out.stats.k02_pos_match += 1;
            }
            if (actualAnchor == k02Job.anchorHat) out.stats.k02_anchor_match += 1;
            if (k02Hit) {
                out.stats.k02_hits += 1;
                out.stats.k02_saved_wall_sec += (threadWall - k02JoinBlock());
                k02Pending = std::move(k02Job.block);
                k02PendingPos = k02Job.positionHat;
                k02PendingValid = true;
            } else {
                out.stats.k02_misses += 1;
                out.stats.k02_wasted_wall_sec += threadWall;
            }
        }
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
