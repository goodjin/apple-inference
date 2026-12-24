// engine/qwen4exp_int.cpp —— I-int 驱动层实现：三源选源 + 胶水（attach/hook/导出/特征/anchor）。
// 口径见 qwen4exp_int.hpp 文件头；不改任何源的判定逻辑、不改验证器判定逻辑
// （胶水只经 Qwen4expSpecGlue / VerifyOptions 的可选字段传入，默认 nullptr = 零变化）。
#include "qwen4exp_int.hpp"

#include "qwen4exp_draft.hpp"
#include "qwen4exp_draft_dflash.hpp"
#include "qwen4exp_draft_lookup.hpp"
#include "qwen4exp_draft_mtp.hpp"

#include <cstdlib>
#include <memory>
#include <utility>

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
    Qwen4expNextnHook hook{};
    Qwen4expIntStats* stats = nullptr;
};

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
    if (!g->dflash->append_context_features(concat, tokens, pos_start, err)) return false;
    if (g->stats != nullptr) {
        g->stats->features_fed += tokens;
        g->stats->features_tokens += 1;
    }
    return true;
}

bool beforeDraftCb(void* ctx, const Qwen4expSession& session, const float* last_logits,
                   std::uint32_t vocab, std::string* err) {
    (void)err;
    auto* g = static_cast<IntGlueCtx*>(ctx);
    if (g->dflash == nullptr) return true;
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
    if (!sel.empty() && sel != "lookup" && sel != "mtp" && sel != "dflash") {
        return fail("source", "未知草稿源 QWEN4EXP_DRAFT_SOURCE=\"" + sel +
                                  "\"（合法：lookup / mtp / dflash）");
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
    return st;
}

}  // namespace engine
