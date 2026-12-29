// engine/qwen4exp_int.cpp —— I-int 驱动层实现：三源选源 + 胶水（attach/hook/导出/特征/anchor）。
// 口径见 qwen4exp_int.hpp 文件头；不改任何源的判定逻辑、不改验证器判定逻辑
// （胶水只经 Qwen4expSpecGlue / VerifyOptions 的可选字段传入，默认 nullptr = 零变化）。
#include "qwen4exp_int.hpp"
#include "qwen4exp_profile.hpp"

#include "qwen4exp_draft.hpp"
#include "qwen4exp_draft_dflash.hpp"
#include "qwen4exp_draft_lookup.hpp"
#include "qwen4exp_draft_mtp.hpp"

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <system_error>
#include <utility>
#include <vector>

namespace engine {
namespace {

std::string envStr(const char* name) {
    const char* v = std::getenv(name);
    return (v != nullptr) ? std::string(v) : std::string();
}

std::string homeDir() {
    const std::string h = envStr("HOME");
    return h.empty() ? std::string("/Users/good") : h;
}

// 胶水回调上下文（驱动栈上对象，生命周期覆盖 generate 调用）。
struct IntGlueCtx {
    MtpDraftSource* mtp = nullptr;
    DFlashDraftSource* dflash = nullptr;
    DFlashQwen4expTarget target{};
    Qwen4expNextnHook hook{};        // 传给 append/verify 的钩子（自适应模式下是 hookRunCb 包装）
    Qwen4expNextnHook realHook{};    // MTP 源自身的钩子（src.hook()）
    Qwen4expIntStats* stats = nullptr;
    AdaptiveDraftSource* adaptive = nullptr;  // I07 自适应模式：on_round → 选择器观测
};

void onRoundCb(void* ctx, const Qwen4expRoundObservation& obs) {
    auto* g = static_cast<IntGlueCtx*>(ctx);
    if (g->adaptive != nullptr) g->adaptive->onRound(obs);
}

// I07 自适应：胶水按「该源是否仍有可跑候选」门控——被停用/判 hopeless 的源不再付每步的
// 胶水成本（MTP nextn 内联 ≈0.1–0.15 s/步；DFlash 特征喂入 = 5 层 CPU 前向）。仍可跑的
// 源（探索期/active）照常跑。
bool adaptiveSourceEligible(IntGlueCtx* g, const char* source) {
    if (g == nullptr || g->adaptive == nullptr) return true;
    return g->adaptive->selector().sourceEligible(source);
}

bool hookRunCb(void* ctx, rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
               Qwen4expSession& session, rt::BufferId res_hc, const std::int32_t* token_ids,
               std::uint32_t tokens, std::uint32_t pos_start) {
    auto* g = static_cast<IntGlueCtx*>(ctx);
    if (g->realHook.run == nullptr) return false;
    if (!adaptiveSourceEligible(g, "mtp")) return true;  // MTP 已停用/判 hopeless：不跑 nextn
    return g->realHook.run(g->realHook.ctx, cache, queues, pool, session, res_hc, token_ids,
                           tokens, pos_start);
}

bool attachSessionCb(void* ctx, rt::BufferPool& pool, Qwen4expSession& session, std::string* err) {
    auto* g = static_cast<IntGlueCtx*>(ctx);
    if (g->mtp == nullptr) return true;
    return g->mtp->attach_session(pool, session, err);
}

std::int32_t promptHiddenPtrCb(void* ctx, const Qwen4expSession& session) {
    auto* g = static_cast<IntGlueCtx*>(ctx);
    if (g->mtp == nullptr) return 0;
    return MtpDraftSource::prediction_buffer(session);
}

bool feedFeaturesCb(void* ctx, const float* concat, std::uint32_t tokens, std::uint32_t pos_start,
                    std::string* err) {
    auto* g = static_cast<IntGlueCtx*>(ctx);
    if (g->dflash == nullptr) return true;
    if (!adaptiveSourceEligible(g, "dflash")) return true;  // DFlash 已停用：不喂特征（省 CPU 前向）
    if (!g->dflash->append_context_features(concat, tokens, pos_start, err)) return false;
    if (g->stats != nullptr) {
        g->stats->features_fed += tokens;
        g->stats->features_tokens += 1;
    }
    return true;
}

// K02 重叠实验：按假设的下一轮状态产草稿（只读回调；由 generate 循环的后台线程在 verify
// 期间调用——这里只转给 DFlashDraftSource::speculative_draft，不碰会话/事务/其他源状态）。
bool specDraftCb(void* ctx, std::uint32_t position_hat, std::int32_t anchor_hat,
                 DraftBlock* out) {
    auto* g = static_cast<IntGlueCtx*>(ctx);
    if (g == nullptr || g->dflash == nullptr || out == nullptr) return false;
    *out = g->dflash->speculative_draft(position_hat, anchor_hat, "k02.spec");
    return !out->tokens.empty();
}

bool beforeDraftCb(void* ctx, const Qwen4expSession& session, const float* last_logits,
                   std::uint32_t vocab, std::string* err) {
    (void)err;
    auto* g = static_cast<IntGlueCtx*>(ctx);
    if (g->dflash == nullptr) return true;
    if (!adaptiveSourceEligible(g, "dflash")) return true;
    if (last_logits == nullptr || vocab == 0) return false;
    std::uint32_t best = 0;
    float bestV = last_logits[0];
    for (std::uint32_t i = 1; i < vocab; ++i) {
        if (last_logits[i] > bestV) {
            bestV = last_logits[i];
            best = i;
        }
    }
    g->dflash->set_anchor_token(static_cast<std::int32_t>(best), session.position);
    return true;
}

}  // namespace

std::string qwen4exp_draft_source_from_env() {
    const std::string v = envStr("QWEN4EXP_DRAFT_SOURCE");
    if (v == "lookup" || v == "mtp" || v == "dflash") return v;
    return std::string();
}

HybridStatus generate_qwen4exp_spec_integrated(
    rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool, const Qwen4expPlan& plan,
    const Qwen4expWeights& weights, Qwen4expSession& session, const std::int32_t* prompt_ids,
    std::uint32_t prompt_tokens, std::int32_t eos_id, std::uint32_t max_tokens,
    const Qwen4expSpecConfig& config, const Qwen4expIntOptions& options, Qwen4expSpecResult& out,
    Qwen4expIntStats* stats, const std::function<bool()>& should_cancel, std::string_view task) {
    if (stats != nullptr) *stats = Qwen4expIntStats{};
    auto fail = [&](const std::string& object, const std::string& message) {
        HybridStatus st;
        st.code = HybridCode::InvalidArgument;
        st.stage = "engine";
        st.object = object;
        st.task = std::string(task);
        st.message = message;
        return st;
    };

    std::string sel = options.source;
    if (sel.empty()) sel = qwen4exp_draft_source_from_env();
    const bool adaptiveMode = options.adaptive || sel == "adaptive" || envStr("QWEN4EXP_ADAPTIVE") == "1";
    if (!adaptiveMode && !sel.empty() && sel != "lookup" && sel != "mtp" && sel != "dflash") {
        return fail("source", "未知草稿源 QWEN4EXP_DRAFT_SOURCE=\"" + sel +
                                  "\"（合法：lookup / mtp / dflash / adaptive）");
    }

    const Qwen4expHparams& hp = plan.hparams();
    const std::uint32_t nEmbd = static_cast<std::uint32_t>(hp.n_embd);
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);

    // SPEC 关态（默认）：不构造/不加载任何源（零加载开销、源零调用），直接委托
    // generate_qwen4exp_spec → G10 原路径。
    if (!qwen4exp_spec_enabled()) {
        if (stats != nullptr) stats->source = sel;
        Qwen4expSpecConfig cfg = config;
        cfg.glue = nullptr;
        return generate_qwen4exp_spec(cache, queues, pool, plan, weights, session, prompt_ids,
                                      prompt_tokens, eos_id, max_tokens, nullptr, cfg, out,
                                      should_cancel, task);
    }
    const std::int64_t qreq = rt::qprof::nextRequestId();
    const std::int64_t qArrival = rt::qprof::enabled() ? rt::qprof::nowNs() : 0;
    if (rt::qprof::enabled()) rt::qprof::noteRequestArrival(qreq, "generate_spec");
    auto qEnd = [&](const char* reason, std::uint64_t tokens) {
        if (!rt::qprof::enabled()) return;
        rt::qprof::noteRequestEnd(qreq, reason, tokens, rt::qprof::nowNs() - qArrival, 0, 0, 0);
    };

    if (adaptiveMode) {
        // ---- I07 自适应模式：全部可加载候选源 + 完整胶水 + AdaptiveDraftSource 包装 ----
        std::vector<std::unique_ptr<DraftSource>> ownedList;
        std::vector<AdaptiveDraftSource::Entry> entries;
        IntGlueCtx actx;
        actx.stats = stats;
        Qwen4expSpecGlue aglue;
        aglue.ctx = &actx;

        // lookup：纯 CPU、零权重；k=8 与 k=4 两个候选。
        {
            auto lk = std::make_unique<LookupDraftSource>(
                LookupDraftConfig{kLookupDraftMaxBlock, kLookupDraftDefaultNgram, false});
            if (lk->available()) {
                entries.push_back(AdaptiveDraftSource::Entry{"lookup", 8, lk.get()});
                entries.push_back(AdaptiveDraftSource::Entry{"lookup", 4, lk.get()});
                ownedList.push_back(std::move(lk));
            }
        }
        // mtp：侧车可加载才进候选（加载失败 = 不可用 → 不选它，不阻塞其他源）。
        {
            std::string sidecar = options.mtp_sidecar_path;
            if (sidecar.empty()) sidecar = envStr("QWEN4EXP_MTP_SIDECAR");
            if (sidecar.empty()) {
                std::string modelDir = options.mtp_model_dir;
                if (modelDir.empty()) modelDir = envStr("QWEN4EXP_MTP_MODEL_DIR");
                if (modelDir.empty()) modelDir = homeDir() + "/local-ai/models/qwen4-35b-a3b-gguf";
                sidecar = modelDir + "/mtp-Qwen4-35B-A3B-Q4_0.gguf";
            }
            std::error_code ec;
            if (std::filesystem::is_regular_file(sidecar, ec) && !ec) {
                auto ms = std::make_unique<MtpDraftSource>(
                    MtpDraftConfig{sidecar, kMtpMaxBlock, false});
                ms->bind_runtime(cache, queues, pool);
                std::string err;
                if (ms->load(&err) && ms->available()) {
                    entries.push_back(AdaptiveDraftSource::Entry{"mtp", 1, ms.get()});
                    actx.mtp = ms.get();
                    actx.realHook = ms->hook();
                    actx.hook.ctx = &actx;
                    actx.hook.run = &hookRunCb;
                    aglue.attach_session = &attachSessionCb;
                    aglue.hook = &actx.hook;
                    aglue.prompt_hidden_ptr = &promptHiddenPtrCb;
                    ownedList.push_back(std::move(ms));
                }
            }
        }
        // dflash：目录/权重可加载才进候选（k=8 = block_size）。
        {
            std::string dir = options.dflash_dir;
            if (dir.empty()) dir = envStr("QWEN4EXP_DFLASH_DIR");
            if (dir.empty()) dir = homeDir() + "/local-ai/models/qwen4-35b-a3b-dflash2";
            auto ds = std::make_unique<DFlashDraftSource>(DFlashDraftConfig{dir, 0, false});
            std::string err;
            bool ok = false;
            if (options.dflash_weights != nullptr) {
                ok = ds->attach_weights(options.dflash_weights->config, options.dflash_weights, &err);
            } else {
                std::error_code ec;
                if (std::filesystem::is_directory(dir, ec) && !ec) ok = ds->load(&err);
            }
            if (ok) {
                DFlashTargetHooks hooks;
                dflash_target_hooks_qwen4exp(weights, nEmbd, vocab, &actx.target, &hooks);
                ds->set_target_hooks(hooks);
                ds->clear_context();
                actx.dflash = ds.get();
                if (ds->available()) {
                    entries.push_back(AdaptiveDraftSource::Entry{"dflash", 8, ds.get()});
                    aglue.export_layers = ds->config().target_layer_ids;
                    aglue.feed_features = &feedFeaturesCb;
                    aglue.before_draft = &beforeDraftCb;
                    ownedList.push_back(std::move(ds));
                }
            }
        }
        if (entries.empty()) return fail("source", "自适应模式没有可用候选源");
        AdaptiveConfig acfg = options.adaptive_custom ? options.adaptive_cfg : AdaptiveConfig{};
        AdaptiveCostModel acost = options.adaptive_custom ? options.adaptive_cost : AdaptiveCostModel{};
        // 截断路径（QWEN4EXP_ACCEPT_MODE=truncate）时成本模型按截断算，否则按 replay。
        acfg.truncate = (qwen4exp_accept_mode_from_env() == Qwen4expAcceptMode::Truncate);
        // 乐观预筛（与选择器 choose() 内同一判据）：乐观速率（p=1）都不超过关闭基线 ×(1+margin)
        // 的源「永不选」→ 连胶水都不挂（MTP nextn hook / DFlash 特征导出+喂入）：省掉 prefill
        // 与每步的胶水成本（停用成本口径）。默认成本模型下 mtp@1 与 dflash@8 都不挂。
        const double offRate = 1.0 / acost.step_sec;
        auto optimisticViable = [&](const char* src, std::uint32_t kk) {
            return adaptive_predicted_rate(AdaptiveCandidate{src, kk}, 1.0, acfg, acost) >
                   offRate * (1.0 + acfg.switch_margin);
        };
        const bool mtpViable = actx.mtp != nullptr && optimisticViable("mtp", 1);
        const bool dflashViable = actx.dflash != nullptr && optimisticViable("dflash", 8);
        if (!mtpViable) {
            aglue.attach_session = nullptr;
            aglue.hook = nullptr;
            aglue.prompt_hidden_ptr = nullptr;
        }
        if (!dflashViable) {
            aglue.export_layers.clear();
            aglue.feed_features = nullptr;
            aglue.before_draft = nullptr;
        }
        AdaptiveDraftSource adaptiveSrc(entries, acfg, acost);
        actx.adaptive = &adaptiveSrc;
        aglue.on_round = &onRoundCb;
        if (stats != nullptr) {
            stats->source = "adaptive";
            stats->source_available = true;
            stats->glue_active = (aglue.attach_session != nullptr || aglue.hook != nullptr ||
                                  !aglue.export_layers.empty());
            stats->adaptive_active = true;
            stats->adaptive_candidates = static_cast<std::uint32_t>(entries.size());
        }
        Qwen4expSpecConfig ac = config;
        ac.block_len = 8;  // 候选最大块长；实际块长由 AdaptiveDraftSource 按选中的候选 k 裁剪
        ac.glue = &aglue;
        const HybridStatus ast = generate_qwen4exp_spec(cache, queues, pool, plan, weights, session,
                                                        prompt_ids, prompt_tokens, eos_id, max_tokens,
                                                        &adaptiveSrc, ac, out, should_cancel, task);
        if (stats != nullptr) {
            const AdaptiveSelector& s = adaptiveSrc.selector();
            std::uint64_t dis = 0;
            for (std::size_t i = 0; i < s.candidates().size(); ++i) {
                if (s.isDisabled(static_cast<int>(i))) ++dis;
            }
            stats->adaptive_disabled = dis;
            const int a = s.active();
            if (a >= 0) {
                stats->adaptive_active_source = s.candidates()[static_cast<std::size_t>(a)].source;
                stats->adaptive_active_k = s.candidates()[static_cast<std::size_t>(a)].k;
            }
            if (actx.mtp != nullptr) stats->nextn_fail_count = actx.mtp->nextn_fail_count();
        }
        return ast;
    }

    std::unique_ptr<DraftSource> owned;
    IntGlueCtx gctx;
    gctx.stats = stats;
    Qwen4expSpecGlue glue;
    glue.ctx = &gctx;

    if (sel == "lookup") {
        LookupDraftConfig lc;
        lc.require_env = options.require_env;
        owned = std::make_unique<LookupDraftSource>(lc);
    } else if (sel == "mtp") {
        std::string sidecar = options.mtp_sidecar_path;
        if (sidecar.empty()) sidecar = envStr("QWEN4EXP_MTP_SIDECAR");
        if (sidecar.empty()) {
            std::string modelDir = options.mtp_model_dir;
            if (modelDir.empty()) modelDir = envStr("QWEN4EXP_MTP_MODEL_DIR");
            if (modelDir.empty()) modelDir = homeDir() + "/local-ai/models/qwen4-35b-a3b-gguf";
            sidecar = modelDir + "/mtp-Qwen4-35B-A3B-Q4_0.gguf";
        }
        auto src = std::make_unique<MtpDraftSource>(
            MtpDraftConfig{sidecar, kMtpMaxBlock, options.require_env});
        src->bind_runtime(cache, queues, pool);
        std::string err;
        if (!src->load(&err)) {
            return fail("source", "MTP 侧车加载失败 (" + sidecar + "): " + err);
        }
        gctx.mtp = src.get();
        if (src->available()) {
            gctx.hook = src->hook();
            glue.attach_session = &attachSessionCb;
            glue.hook = &gctx.hook;
            glue.prompt_hidden_ptr = &promptHiddenPtrCb;
        }
        owned = std::move(src);
    } else if (sel == "dflash") {
        std::string dir = options.dflash_dir;
        if (dir.empty()) dir = envStr("QWEN4EXP_DFLASH_DIR");
        if (dir.empty()) dir = homeDir() + "/local-ai/models/qwen4-35b-a3b-dflash2";
        auto src = std::make_unique<DFlashDraftSource>(
            DFlashDraftConfig{dir, 0, options.require_env});
        std::string err;
        if (options.dflash_weights != nullptr) {
            if (!src->attach_weights(options.dflash_weights->config, options.dflash_weights,
                                     &err)) {
                return fail("source", "DFlash2 合成权重挂载失败: " + err);
            }
        } else if (!src->load(&err)) {
            return fail("source", "DFlash2 模型加载失败 (" + dir + "): " + err);
        }
        // 复用主模型 token_embd / output 头（weights.output_host 由 load_qwen4exp_weights 填）。
        DFlashTargetHooks hooks;
        dflash_target_hooks_qwen4exp(weights, nEmbd, vocab, &gctx.target, &hooks);
        src->set_target_hooks(hooks);
        src->clear_context();
        gctx.dflash = src.get();
        if (src->available()) {
            glue.export_layers = src->config().target_layer_ids;
            glue.feed_features = &feedFeaturesCb;
            glue.before_draft = &beforeDraftCb;
            glue.spec_draft = &specDraftCb;  // K02 重叠实验：仅 QWEN4EXP_K02_OVERLAP=1 时循环才用
        }
        owned = std::move(src);
    }

    const bool glueActive =
        (glue.attach_session != nullptr || glue.hook != nullptr || !glue.export_layers.empty());
    if (stats != nullptr) {
        stats->source = sel;
        stats->source_available = (owned != nullptr) && owned->available();
        stats->glue_active = glueActive;
    }

    Qwen4expSpecConfig cfg = config;
    cfg.glue = glueActive ? &glue : nullptr;
    const HybridStatus st = generate_qwen4exp_spec(cache, queues, pool, plan, weights, session,
                                                   prompt_ids, prompt_tokens, eos_id, max_tokens,
                                                   owned.get(), cfg, out, should_cancel, task);
    if (stats != nullptr && gctx.mtp != nullptr) {
        stats->nextn_fail_count = gctx.mtp->nextn_fail_count();
    }
    qEnd(st.ok() ? out.finish_reason.c_str() : "error", out.tokens.size());
    return st;
}

}  // namespace engine
