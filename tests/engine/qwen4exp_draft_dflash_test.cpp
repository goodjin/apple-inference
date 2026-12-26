// tests/engine/qwen4exp_draft_dflash_test.cpp —— I05 DFlash2 自测（qwen4exp_draft_dflash_selftest）。
//
// 任务卡：docs/engine/tasks/I.md I05「单独接入 DFlash2 特征提取、块预测与验证」；
// 验收：按配置确认特征层、块大小和掩码；不混用 MTP 状态。设计：I-engine.md v2 §3.3。
//
// 覆盖：
//   A. 离线（合成小权重，无模型依赖、无 SKIP）：
//      - config 解析/校验（真 config 形状语义 + 负例拒收）；
//      - 特征投影 concat→fc→hidden_norm 与手算参照逐位（fc [2048,10240] 全尺寸随机）；
//      - 合成小模型（H=16、2 层、block=4、mask=30、selector top-3）完整前向：
//        hidden / tokens / confidence 对照独立 numpy 参考实现（ref_dflash.py）的 golden；
//      - mask_token 填充语义（embed hook 收到的 token 序列 = [anchor, mask×(block-1)]）；
//      - 尾部块长截断（max_block < block_size）与块长分布；
//      - 上下文特征分块追加与整块追加一致、不连续位置拒收；
//      - DraftSource 契约：空块退回、只读、确定性、拒收（开关/未加载/无 hooks/anchor/
//        位置错位/越界）、多态调用；
//      - 源码扫描：draft 路径无输出/日志/文件 API、无 MTP 标识符（不混 MTP 状态）。
//   B. 真模型（门控：主模型目录 / spec / dflash 模型目录缺失则 SKIP）：
//      - 真实 fc.weight 加载校验（形状 [2048,10240]、BF16、10240=5×2048、81 张量）；
//      - 目标层号 19/23/27/31/35 对应 spec 层型（本模型均为 ATTN 层）；
//      - 中间层导出：开/关导出 16 步 logits 逐位一致（零副作用）；导出五层 hidden
//        = 各目标层 attention 输入读（attn 侧 hc_mix，sglang qwen4_exp capture 口径），
//        与「手工 40 层 + 单独 attn 侧 hc_mix」逐位一致（层号正确）；
//      - "hello" 16 步：DFlash 源产候选的观测量（候选数/块长分布/与主模型贪心一致率）；
//      - 可选 dump（I05_DUMP_DIR）：step0 输入/hidden/lm_head logits 供 Python 参考对拍。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp_draft_dflash.hpp"
#include "qwen4exp_draft_lookup.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "qwen4exp.hpp"
#include "qwen4exp_hc.hpp"
#include "qwen4exp_plan.hpp"
#include "runtime.hpp"
#include "tokenizer.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_draft_dflash_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_draft_dflash_selftest] FAIL %s: %s\n", name.c_str(),
                    failure.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_draft_dflash_selftest] SKIP %s: %s\n", name.c_str(), why.c_str());
}

void info(const std::string& msg) {
    std::printf("[qwen4exp_draft_dflash_selftest] INFO %s\n", msg.c_str());
}

// ---------------------------------------------------------------------------
// 确定性伪随机（与 .runs/I05/ref_dflash.py 的 Lcg 逐位同源）
// ---------------------------------------------------------------------------
struct Lcg {
    std::uint64_t state;
    explicit Lcg(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return state;
    }
    float nextFloat(float lo, float hi) {
        const std::uint64_t r = next() >> 33;
        const double u = static_cast<double>(r) / 2147483648.0;
        return static_cast<float>(u * (static_cast<double>(hi) - static_cast<double>(lo)) +
                                  static_cast<double>(lo));
    }
    std::vector<float> fill(std::size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = nextFloat(lo, hi);
        return v;
    }
};

// 合成小模型配置（与 ref_dflash.py SYNTH 一致）。
engine::DFlashModelConfig synthConfig() {
    engine::DFlashModelConfig c;
    c.hidden_size = 16;
    c.vocab_size = 32;
    c.num_layers = 2;
    c.intermediate_size = 16;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 8;
    c.rms_norm_eps = 1e-6f;
    c.rope_theta = 10000.0f;
    c.sliding_window = 8;
    c.is_causal = true;
    c.block_size = 4;
    c.target_layer_ids = {1, 3};
    c.mask_token_id = 30;
    c.conv_kernel_size = 2;
    c.conv_group_size = 4;
    c.selector_rank = 4;
    c.selector_top_k = 3;
    c.output_multiplier = 1.0f;
    return c;
}

struct SynthTensorSpec {
    std::string name;
    std::vector<std::uint32_t> shape;
    float lo;
    float hi;
};

std::vector<SynthTensorSpec> synthSpecs(const engine::DFlashModelConfig& c) {
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t qdim = c.num_attention_heads * c.head_dim;
    const std::uint32_t kvdim = c.num_key_value_heads * c.head_dim;
    const std::uint32_t ng = H / c.conv_group_size;
    const std::uint32_t convRows = 2u * c.conv_kernel_size * ng;
    std::vector<SynthTensorSpec> s = {
        {"fc.weight", {H, static_cast<std::uint32_t>(c.target_layer_ids.size()) * H}, -0.05f,
         0.05f},
        {"hidden_norm.weight", {H}, 0.8f, 1.2f},
        {"norm.weight", {H}, 0.8f, 1.2f},
        {"candidate_selector.hidden_projection.weight", {c.selector_rank, H}, -0.1f, 0.1f},
        {"candidate_selector.predecessor_codebook", {c.vocab_size, c.selector_rank}, -0.1f, 0.1f},
        {"candidate_selector.successor_codebook", {c.vocab_size, c.selector_rank}, -0.1f, 0.1f},
    };
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        s.push_back({p + "input_layernorm.weight", {H}, 0.8f, 1.2f});
        s.push_back({p + "post_attention_layernorm.weight", {H}, 0.8f, 1.2f});
        s.push_back({p + "self_attn.q_proj.weight", {qdim, H}, -0.1f, 0.1f});
        s.push_back({p + "self_attn.k_proj.weight", {kvdim, H}, -0.1f, 0.1f});
        s.push_back({p + "self_attn.v_proj.weight", {kvdim, H}, -0.1f, 0.1f});
        s.push_back({p + "self_attn.o_proj.weight", {H, qdim}, -0.1f, 0.1f});
        s.push_back({p + "self_attn.q_norm.weight", {c.head_dim}, 0.8f, 1.2f});
        s.push_back({p + "self_attn.k_norm.weight", {c.head_dim}, 0.8f, 1.2f});
        s.push_back({p + "mlp.gate_proj.weight", {c.intermediate_size, H}, -0.1f, 0.1f});
        s.push_back({p + "mlp.up_proj.weight", {c.intermediate_size, H}, -0.1f, 0.1f});
        s.push_back({p + "mlp.down_proj.weight", {H, c.intermediate_size}, -0.1f, 0.1f});
        s.push_back({p + "attention_conv.base_kernel", {2, c.conv_kernel_size, H}, 0.8f, 1.2f});
        s.push_back({p + "attention_conv.kernel_projection.weight", {convRows, H}, -0.1f, 0.1f});
        s.push_back({p + "mlp_conv.base_kernel", {2, c.conv_kernel_size, H}, 0.8f, 1.2f});
        s.push_back({p + "mlp_conv.kernel_projection.weight", {convRows, H}, -0.1f, 0.1f});
    }
    return s;
}

constexpr std::uint64_t kSynthSeed = 0x123456789ABCDEF0ull;

struct SynthModel {
    engine::DFlashModelConfig cfg;
    engine::DFlashWeights weights;
    std::vector<std::vector<float>> storage;
    std::vector<float> embed;  // [V, H]
    std::vector<float> head;   // [V, H]
    std::vector<float> ctxFeats;  // [3, L*H]
};

void buildSynthModel(SynthModel* m) {
    m->cfg = synthConfig();
    Lcg rng(kSynthSeed);
    m->weights.config = m->cfg;
    m->weights.tensors.clear();
    m->weights.storage.clear();
    m->storage.clear();
    for (const auto& spec : synthSpecs(m->cfg)) {
        std::uint64_t n = 1;
        for (std::uint32_t d : spec.shape) n *= d;
        m->storage.push_back(rng.fill(static_cast<std::size_t>(n), spec.lo, spec.hi));
        engine::DFlashTensor t;
        t.name = spec.name;
        t.dtype = engine::DFlashDtype::F32;
        t.shape = spec.shape;
        t.data = reinterpret_cast<const std::uint8_t*>(m->storage.back().data());
        t.bytes = n * sizeof(float);
        m->weights.tensors.push_back(t);
    }
    m->embed = rng.fill(static_cast<std::size_t>(m->cfg.vocab_size) * m->cfg.hidden_size, -0.5f, 0.5f);
    m->head = rng.fill(static_cast<std::size_t>(m->cfg.vocab_size) * m->cfg.hidden_size, -0.2f, 0.2f);
    m->ctxFeats = rng.fill(3u * m->cfg.target_layer_ids.size() * m->cfg.hidden_size, -0.5f, 0.5f);
}

// 合成主模型钩子（记录 embed_row 被请求的 token 序列）。
struct SynthTarget {
    const SynthModel* model = nullptr;
    std::vector<std::int32_t> requested;
};

bool synthEmbedRow(void* ctx, std::int32_t tokenId, float* out) {
    auto* t = static_cast<SynthTarget*>(ctx);
    if (tokenId < 0 || static_cast<std::uint32_t>(tokenId) >= t->model->cfg.vocab_size) return false;
    t->requested.push_back(tokenId);
    const std::uint32_t H = t->model->cfg.hidden_size;
    std::memcpy(out, t->model->embed.data() + static_cast<std::size_t>(tokenId) * H,
                static_cast<std::size_t>(H) * sizeof(float));
    return true;
}

bool synthLmHead(void* ctx, const float* hidden, float* logits) {
    auto* t = static_cast<SynthTarget*>(ctx);
    const std::uint32_t H = t->model->cfg.hidden_size;
    const std::uint32_t V = t->model->cfg.vocab_size;
    for (std::uint32_t r = 0; r < V; ++r) {
        const float* row = t->model->head.data() + static_cast<std::size_t>(r) * H;
        float acc = 0.0f;
        for (std::uint32_t c = 0; c < H; ++c) acc += row[c] * hidden[c];
        logits[r] = acc;
    }
    return true;
}

engine::DFlashTargetHooks synthHooks(SynthTarget* target, const SynthModel& m) {
    target->model = &m;
    target->requested.clear();
    engine::DFlashTargetHooks h;
    h.ctx = target;
    h.embed_row = &synthEmbedRow;
    h.lm_head = &synthLmHead;
    return h;
}

bool sameBlock(const engine::DraftBlock& a, const engine::DraftBlock& b) {
    if (a.tokens != b.tokens || a.source != b.source || a.block_len != b.block_len) return false;
    if (a.confidence.size() != b.confidence.size()) return false;
    for (std::size_t i = 0; i < a.confidence.size(); ++i) {
        if (std::memcmp(&a.confidence[i], &b.confidence[i], sizeof(float)) != 0) return false;
    }
    return true;
}

bool isBitwiseEqual(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

std::string envOrDefault(const char* name, const std::string& def) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::string(v) : def;
}

// 测试用 DraftSource 空块判据：默认构造（tokens/confidence 空、source 空、block_len 0）。
bool isEmptyBlock(const engine::DraftBlock& b) {
    return b.tokens.empty() && b.confidence.empty() && b.source.empty() && b.block_len == 0;
}

// ===========================================================================
// A1. config 解析与拒收
// ===========================================================================

std::string synthConfigJson() {
    return R"({
  "hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 2, "intermediate_size": 16,
  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8, "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0, "sliding_window": 8, "is_causal": true, "block_size": 4,
  "has_embed_tokens": false, "layer_types": ["sliding_attention", "sliding_attention"],
  "dflash_config": {
    "block_size": 4, "target_layer_ids": [1, 3], "mask_token_id": 30, "attention_mode": "gqa",
    "conv_kernel_size": 2, "conv_group_size": 4, "selector_rank": 4, "selector_top_k": 3,
    "output_multiplier": 1.0, "final_logit_softcapping": null, "projector_type": null
  }
})";
}

void testConfigParse() {
    engine::DFlashModelConfig c;
    std::string err;
    const bool ok = engine::dflash_parse_config_json(synthConfigJson(), &c, &err);
    report("config_parse_synth",
           ok && c.hidden_size == 16 && c.vocab_size == 32 && c.num_layers == 2 &&
               c.block_size == 4 && c.target_layer_ids == std::vector<std::uint32_t>({1, 3}) &&
               c.mask_token_id == 30 && c.selector_top_k == 3 && c.selector_rank == 4 &&
               c.conv_kernel_size == 2 && c.conv_group_size == 4 && c.sliding_window == 8 &&
               c.rope_theta == 10000.0f && c.rms_norm_eps == 1e-6f && !c.has_embed_tokens &&
               !c.final_logit_softcapping_enabled,
           "解析失败或字段不符: " + err);

    auto reject = [&](const std::string& name, const std::string& from, const std::string& to) {
        std::string json = synthConfigJson();
        const std::size_t pos = json.find(from);
        if (pos == std::string::npos) {
            report("config_reject_" + name, false, "测试 JSON 未找到替换串: " + from);
            return;
        }
        json.replace(pos, from.size(), to);
        engine::DFlashModelConfig bad;
        std::string e;
        const bool parsed = engine::dflash_parse_config_json(json, &bad, &e);
        report("config_reject_" + name, !parsed && !e.empty(), "非法 config 未被拒收");
    };
    reject("block_size_mismatch", "\"is_causal\": true, \"block_size\": 4,",
           "\"is_causal\": true, \"block_size\": 8,");
    reject("mask_out_of_vocab", "\"mask_token_id\": 30", "\"mask_token_id\": 32");
    reject("target_layers_count", "\"target_layer_ids\": [1, 3]", "\"target_layer_ids\": [1]");
    reject("attention_mode", "\"attention_mode\": \"gqa\"", "\"attention_mode\": \"mla\"");
    reject("projector_type", "\"projector_type\": null", "\"projector_type\": \"mlp\"");
    reject("has_embed_tokens", "\"has_embed_tokens\": false", "\"has_embed_tokens\": true");
    reject("layer_type", "\"layer_types\": [\"sliding_attention\", \"sliding_attention\"]",
           "\"layer_types\": [\"full_attention\", \"sliding_attention\"]");
    reject("is_causal", "\"is_causal\": true", "\"is_causal\": false");
    reject("selector_top_k", "\"selector_top_k\": 3", "\"selector_top_k\": 0");
    reject("conv_group", "\"conv_group_size\": 4", "\"conv_group_size\": 3");
    {
        engine::DFlashModelConfig bad;
        std::string e;
        const bool parsed = engine::dflash_parse_config_json("{\"hidden_size\": 16}", &bad, &e);
        report("config_reject_missing_fields", !parsed && !e.empty(), "缺字段 config 未被拒收");
    }
    // 配置合法性与校验器一致
    std::string why;
    report("config_valid_synth", engine::dflash_model_config_valid(synthConfig(), &why),
           "合成配置不合法: " + why);
}

// ===========================================================================
// A2. 特征投影 concat→fc→hidden_norm 逐位（fc [2048,10240] 全尺寸随机）
// ===========================================================================

void testFcProjectionBitwise() {
    engine::DFlashModelConfig cfg;
    // 真模型维度（2048 / 5 层 → 10240），仅 fc 与 hidden_norm 两张张量。
    const std::uint32_t H = 2048;
    const std::uint32_t F = 10240;
    Lcg rng(0xC0FFEE123456789ull);
    std::vector<float> fc = rng.fill(static_cast<std::size_t>(H) * F, -0.05f, 0.05f);
    std::vector<float> hw = rng.fill(H, 0.8f, 1.2f);
    engine::DFlashTensor fcT;
    fcT.name = "fc.weight";
    fcT.dtype = engine::DFlashDtype::F32;
    fcT.shape = {H, F};
    fcT.data = reinterpret_cast<const std::uint8_t*>(fc.data());
    fcT.bytes = fc.size() * sizeof(float);
    engine::DFlashTensor hwT;
    hwT.name = "hidden_norm.weight";
    hwT.dtype = engine::DFlashDtype::F32;
    hwT.shape = {H};
    hwT.data = reinterpret_cast<const std::uint8_t*>(hw.data());
    hwT.bytes = hw.size() * sizeof(float);
    std::vector<float> x = rng.fill(F, -0.5f, 0.5f);
    std::vector<float> out(H);
    std::string err;
    const bool ok = engine::dflash_project_features(cfg, fcT, hwT, x.data(), 1, out.data(), &err);
    // 手算参照（独立循环、同序 F32 累加）：raw[r] = Σ_c fc[r,c]*x[c]；
    // out[r] = (raw[r] / sqrt(mean(raw²)+eps)) * hw[r]。
    std::vector<float> ref(H);
    std::vector<float> raw(H);
    for (std::uint32_t r = 0; r < H; ++r) {
        float acc = 0.0f;
        const float* row = fc.data() + static_cast<std::size_t>(r) * F;
        for (std::uint32_t c = 0; c < F; ++c) acc += row[c] * x[c];
        raw[r] = acc;
    }
    float ss = 0.0f;
    for (std::uint32_t r = 0; r < H; ++r) ss += raw[r] * raw[r];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg.rms_norm_eps);
    for (std::uint32_t r = 0; r < H; ++r) ref[r] = raw[r] * scale * hw[r];
    bool bitwise = ok && out.size() == ref.size() &&
                   std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) == 0;
    std::string why = err;
    if (ok && !bitwise) {
        double worst = 0.0;
        for (std::uint32_t r = 0; r < H; ++r) worst = std::max(worst, std::fabs((double)out[r] - ref[r]));
        why = "与手算参照不逐位，max_abs=" + std::to_string(worst);
    }
    report("fc_projection_bitwise_2048x10240", bitwise, why);

    // concat 顺序：只在第 k 段（层 target_layer_ids[k]）非零时，输出只依赖该段的
    // 2048 列（逐位对照独立参照）。
    bool orderOk = true;
    std::string orderWhy;
    for (std::uint32_t k = 0; k < 5 && orderOk; ++k) {
        std::vector<float> xk = rng.fill(H, -0.5f, 0.5f);
        std::vector<float> xs(F, 0.0f);
        std::copy(xk.begin(), xk.end(), xs.begin() + static_cast<std::ptrdiff_t>(k) * H);
        std::vector<float> outk(H);
        if (!engine::dflash_project_features(cfg, fcT, hwT, xs.data(), 1, outk.data(), &err)) {
            orderOk = false;
            orderWhy = err;
            break;
        }
        std::vector<float> refk(H);
        std::vector<float> rawk(H);
        for (std::uint32_t r = 0; r < H; ++r) {
            float acc = 0.0f;
            const float* row = fc.data() + static_cast<std::size_t>(r) * F + static_cast<std::size_t>(k) * H;
            for (std::uint32_t c = 0; c < H; ++c) acc += row[c] * xk[c];
            rawk[r] = acc;
        }
        float ssk = 0.0f;
        for (std::uint32_t r = 0; r < H; ++r) ssk += rawk[r] * rawk[r];
        const float sc = 1.0f / std::sqrt(ssk / static_cast<float>(H) + cfg.rms_norm_eps);
        for (std::uint32_t r = 0; r < H; ++r) refk[r] = rawk[r] * sc * hw[r];
        if (std::memcmp(outk.data(), refk.data(), H * sizeof(float)) != 0) {
            orderOk = false;
            orderWhy = "第 " + std::to_string(k) + " 段 concat 列不对";
        }
    }
    report("fc_concat_order_5x2048", orderOk, orderWhy);

    // T=3 批量逐位。
    std::vector<float> x3 = rng.fill(3u * F, -0.5f, 0.5f);
    std::vector<float> out3(3u * H);
    bool batchOk = engine::dflash_project_features(cfg, fcT, hwT, x3.data(), 3, out3.data(), &err);
    for (std::uint32_t t = 0; t < 3 && batchOk; ++t) {
        std::vector<float> single(H);
        if (!engine::dflash_project_features(cfg, fcT, hwT, x3.data() + static_cast<std::size_t>(t) * F,
                                             1, single.data(), &err)) {
            batchOk = false;
            break;
        }
        if (std::memcmp(single.data(), out3.data() + static_cast<std::size_t>(t) * H,
                        H * sizeof(float)) != 0) {
            batchOk = false;
        }
    }
    report("fc_projection_batch3_bitwise", batchOk, batchOk ? "" : "T=3 批量与单条不逐位");
}

// ===========================================================================
// A3. 合成小模型完整前向（golden 来自独立 numpy 参考 ref_dflash.py）
// ===========================================================================

void testSyntheticForwardGolden() {
    SynthModel m;
    buildSynthModel(&m);
    SynthTarget target;
    const engine::DFlashTargetHooks hooks = synthHooks(&target, m);

    engine::DFlashForward fwd;
    std::string err;
    if (!fwd.init(m.cfg, &m.weights, &err)) {
        report("synth_forward_golden", false, "init 失败: " + err);
        return;
    }
    if (!fwd.append_context(m.ctxFeats.data(), 3, 0, &err)) {
        report("synth_forward_golden", false, "append_context 失败: " + err);
        return;
    }
    std::vector<float> hidden;
    if (!fwd.forward_block(5, 3, hooks, &hidden, &err)) {
        report("synth_forward_golden", false, "forward_block 失败: " + err);
        return;
    }
    // golden（ref_dflash.py 输出；独立 numpy 参考实现）：
    //   ctx_hidden[0,:4] = [1.011688470840454, 0.6708771586418152, 0.3497315049171448,
    //                       0.39203599095344543]
    //   hidden[0,:4]     = [-1.8686643838882446, -0.6379282474517822, 1.5607675313949585,
    //                       1.1478428840637207]
    //   hidden[2,8:12]   = [0.7094188928604126, 1.7340601682662964, 1.0231318473815918,
    //                       1.0859047174453735]
    //   sum(|hidden|)    = 54.926334381103516
    //   tokens           = [5, 27, 16, 16]
    //   conf             = [1, 0.344196845, 0.360728066, 0.432844817]
    std::vector<float> ctxHidden(3u * m.cfg.hidden_size);
    bool projOk = fwd.project_features(m.ctxFeats.data(), 3, ctxHidden.data(), &err);
    double maxDiff = 0.0;
    auto diff = [&](double a, double b) { maxDiff = std::max(maxDiff, std::fabs(a - b)); };
    const double gCtx[4] = {1.011688470840454, 0.6708771586418152, 0.3497315049171448,
                            0.39203599095344543};
    const double gHid0[4] = {-1.8686643838882446, -0.6379282474517822, 1.5607675313949585,
                             1.1478428840637207};
    const double gHid2[4] = {0.7094188928604126, 1.7340601682662964, 1.0231318473815918,
                             1.0859047174453735};
    for (int i = 0; i < 4; ++i) {
        diff(ctxHidden[i], gCtx[i]);
        diff(hidden[i], gHid0[i]);
        diff(hidden[2 * 16 + 8 + i], gHid2[i]);
    }
    double sumAbs = 0.0;
    for (float v : hidden) sumAbs += std::fabs(static_cast<double>(v));
    diff(sumAbs, 54.926334381103516);
    const bool hiddenOk = projOk && maxDiff < 1e-3;
    report("synth_hidden_vs_numpy_ref", hiddenOk,
           "hidden 与独立 numpy 参考不符 max_abs=" + std::to_string(maxDiff));

    engine::DraftBlock blk;
    if (!fwd.predict_block(5, 3, hooks, &blk, &err)) {
        report("synth_tokens_vs_numpy_ref", false, "predict_block 失败: " + err);
        return;
    }
    const std::vector<std::int32_t> gTok = {5, 27, 16, 16};
    const double gConf[4] = {1.0, 0.344196845, 0.360728066, 0.432844817};
    bool tokOk = blk.tokens == gTok && blk.source == "dflash" && blk.block_len == 4 &&
                 blk.confidence.size() == 4;
    double confDiff = 0.0;
    if (tokOk) {
        for (int i = 0; i < 4; ++i) {
            confDiff = std::max(confDiff, std::fabs(blk.confidence[i] - gConf[i]));
        }
    }
    std::string tokWhy;
    if (!tokOk) {
        tokWhy = "tokens=[";
        for (std::size_t i = 0; i < blk.tokens.size(); ++i) {
            if (i) tokWhy += ",";
            tokWhy += std::to_string(blk.tokens[i]);
        }
        tokWhy += "] source=" + blk.source + " block_len=" + std::to_string(blk.block_len);
    } else if (confDiff > 1e-4) {
        tokOk = false;
        tokWhy = "confidence 与参考差 " + std::to_string(confDiff);
    }
    report("synth_tokens_vs_numpy_ref", tokOk, tokWhy);
    info("synth golden: hidden max_abs_diff=" + std::to_string(maxDiff) +
         " conf max_abs_diff=" + std::to_string(confDiff));

    // case2：上下文 2 个位置、anchor=7、position=2 → tokens [7,16,16,16]。
    engine::DFlashForward fwd2;
    if (!fwd2.init(m.cfg, &m.weights, &err) ||
        !fwd2.append_context(m.ctxFeats.data(), 2, 0, &err)) {
        report("synth_case2_vs_numpy_ref", false, "init/append 失败: " + err);
        return;
    }
    engine::DraftBlock b2;
    const bool p2 = fwd2.predict_block(7, 2, hooks, &b2, &err);
    const std::vector<std::int32_t> gTok2 = {7, 16, 16, 16};
    const double gConf2[4] = {1.0, 0.450040356, 0.487252367, 0.491811689};
    bool ok2 = p2 && b2.tokens == gTok2;
    if (ok2) {
        for (int i = 0; i < 4; ++i) {
            if (std::fabs(b2.confidence[i] - gConf2[i]) > 1e-4) ok2 = false;
        }
    }
    report("synth_case2_vs_numpy_ref", ok2, ok2 ? "" : "case2 tokens/conf 与参考不符");

    // 确定性：同输入两次 predict_block 逐位相同。
    engine::DraftBlock b1again;
    const bool p3 = fwd.predict_block(5, 3, hooks, &b1again, &err);
    report("synth_predict_deterministic", p3 && sameBlock(blk, b1again),
           "两次 predict_block 结果不同");
    report("synth_context_len_unchanged", fwd.context_length() == 3,
           "predict_block 改了上下文长度");
}

// ===========================================================================
// A4. mask_token 填充语义 / 尾部块长 / 上下文分块
// ===========================================================================

void testMaskAndTail() {
    SynthModel m;
    buildSynthModel(&m);
    SynthTarget target;
    engine::DFlashTargetHooks hooks = synthHooks(&target, m);
    engine::Qwen4expPlan plan;  // 合成测试不读 plan
    std::vector<std::int32_t> toks = {1, 2, 3};
    engine::PromptState st{toks, 0, 3};

    // mask 填充：embed_row 收到的 token 序列 = [anchor, mask × (block-1)]（config 驱动）。
    {
        engine::DFlashDraftSource src(engine::DFlashDraftConfig{std::string(), 0, false});
        std::string err;
        bool ok = src.attach_weights(m.cfg, &m.weights, &err);
        if (ok) {
            src.set_target_hooks(hooks);
            ok = src.append_context_features(m.ctxFeats.data(), 3, 0, &err);
        }
        if (!ok) {
            report("mask_fill_embed_sequence", false, "准备失败: " + err);
        } else {
            src.set_anchor_token(11, 3);
            target.requested.clear();
            engine::DraftBlock blk = src.draft(st, plan);
            const std::vector<std::int32_t> want = {11, 30, 30, 30};
            report("mask_fill_embed_sequence",
                   blk.block_len == 4 && blk.tokens.size() == 4 && blk.tokens[0] == 11 &&
                       target.requested == want,
                   "embed 序列不符（期望 [anchor, mask×3]）");
            // 换 mask_token_id（29）→ 请求序列随之变（掩码来自 config，不是写死常量）。
            engine::DFlashModelConfig c2 = m.cfg;
            c2.mask_token_id = 29;
            engine::DFlashDraftSource src2(engine::DFlashDraftConfig{std::string(), 0, false});
            std::string e2;
            bool ok2 = src2.attach_weights(c2, &m.weights, &e2);
            if (ok2) {
                src2.set_target_hooks(hooks);
                ok2 = src2.append_context_features(m.ctxFeats.data(), 3, 0, &e2);
            }
            if (!ok2) {
                report("mask_token_config_driven", false, "准备失败: " + e2);
            } else {
                src2.set_anchor_token(11, 3);
                target.requested.clear();
                engine::DraftBlock blk2 = src2.draft(st, plan);
                const std::vector<std::int32_t> want2 = {11, 29, 29, 29};
                report("mask_token_config_driven",
                       target.requested == want2 && blk2.block_len == 4,
                       "mask_token_id=29 未被用于填充");
                engine::DFlashForward f1, f2;
                std::string e3;
                bool diffOk = f1.init(m.cfg, &m.weights, &e3) && f2.init(c2, &m.weights, &e3);
                if (diffOk) diffOk = f1.append_context(m.ctxFeats.data(), 3, 0, &e3) &&
                                     f2.append_context(m.ctxFeats.data(), 3, 0, &e3);
                std::vector<float> h1, h2;
                if (diffOk) {
                    diffOk = f1.forward_block(11, 3, hooks, &h1, &e3) &&
                             f2.forward_block(11, 3, hooks, &h2, &e3);
                }
                report("mask_token_changes_block_hidden", diffOk && !isBitwiseEqual(h1, h2),
                       diffOk ? "换 mask token 后 hidden 完全相同（掩码未参与前向）" : e3);
            }
        }
    }

    // 尾部块长截断：max_block ∈ {1,2,3} < block_size=4 → 取完整块前缀；max_block>4 钳到 4。
    {
        engine::DFlashDraftSource full(engine::DFlashDraftConfig{std::string(), 0, false});
        std::string err;
        bool ok = full.attach_weights(m.cfg, &m.weights, &err);
        if (ok) {
            full.set_target_hooks(hooks);
            ok = full.append_context_features(m.ctxFeats.data(), 3, 0, &err);
        }
        if (!ok) {
            report("tail_block_len_truncation", false, "准备失败: " + err);
        } else {
            full.set_anchor_token(11, 3);
            engine::DraftBlock fb = full.draft(st, plan);
            bool tailOk = fb.block_len == 4 && fb.tokens.size() == 4;
            std::string why;
            for (std::uint32_t mb : {1u, 2u, 3u}) {
                engine::DFlashDraftSource s(engine::DFlashDraftConfig{std::string(), mb, false});
                std::string e;
                bool sok = s.attach_weights(m.cfg, &m.weights, &e);
                if (sok) {
                    s.set_target_hooks(hooks);
                    sok = s.append_context_features(m.ctxFeats.data(), 3, 0, &e);
                }
                if (!sok) {
                    tailOk = false;
                    why = "max_block=" + std::to_string(mb) + " 准备失败: " + e;
                    break;
                }
                s.set_anchor_token(11, 3);
                target.requested.clear();
                engine::DraftBlock b = s.draft(st, plan);
                // 尾块截断按所需位数前向/预测：输入块 [anchor, mask×(mb-1)]，不再算满再截；
                // mb==1 只保留 anchor（不跑前向 → embed 请求 0 次）。
                const std::size_t expectReq = (mb == 1) ? 0u : mb;
                const bool lenOk = b.block_len == mb && b.tokens.size() == mb &&
                                   b.source == "dflash" && b.confidence.size() == mb &&
                                   s.max_block() == mb && target.requested.size() == expectReq;
                bool prefixOk = lenOk;
                for (std::uint32_t j = 0; j < mb && prefixOk; ++j) {
                    prefixOk = b.tokens[j] == fb.tokens[j] &&
                               std::memcmp(&b.confidence[j], &fb.confidence[j], sizeof(float)) == 0;
                }
                if (!prefixOk) {
                    tailOk = false;
                    why = "max_block=" + std::to_string(mb) + " 非完整块前缀或输入块长度不对";
                    break;
                }
            }
            engine::DFlashDraftSource clamped(engine::DFlashDraftConfig{std::string(), 16, false});
            std::string e;
            bool cok = clamped.attach_weights(m.cfg, &m.weights, &e);
            if (cok) {
                clamped.set_target_hooks(hooks);
                cok = clamped.append_context_features(m.ctxFeats.data(), 3, 0, &e);
            }
            if (!cok) {
                tailOk = false;
                why = "钳位准备失败: " + e;
            } else {
                clamped.set_anchor_token(11, 3);
                engine::DraftBlock cb = clamped.draft(st, plan);
                if (clamped.max_block() != 4 || cb.block_len != 4) {
                    tailOk = false;
                    why = "max_block 未钳到 block_size";
                }
            }
            report("tail_block_len_truncation", tailOk, why);
        }
    }
}

void testContextChunking() {
    SynthModel m;
    buildSynthModel(&m);
    SynthTarget target;
    engine::DFlashTargetHooks hooks = synthHooks(&target, m);
    engine::Qwen4expPlan plan;
    std::vector<std::int32_t> toks = {1, 2, 3};
    engine::PromptState st{toks, 0, 3};
    engine::DFlashDraftSource whole(engine::DFlashDraftConfig{std::string(), 0, false});
    engine::DFlashDraftSource chunked(engine::DFlashDraftConfig{std::string(), 0, false});
    std::string err;
    bool ok = whole.attach_weights(m.cfg, &m.weights, &err) &&
              chunked.attach_weights(m.cfg, &m.weights, &err);
    if (ok) {
        whole.set_target_hooks(hooks);
        chunked.set_target_hooks(hooks);
        ok = whole.append_context_features(m.ctxFeats.data(), 3, 0, &err);
        // 分两块：[0,2) 然后 [2,3)（第二块特征从偏移 2*32 开始）
        ok = ok && chunked.append_context_features(m.ctxFeats.data(), 2, 0, &err) &&
             chunked.append_context_features(m.ctxFeats.data() + 2u * m.cfg.target_layer_ids.size() *
                                                                  m.cfg.hidden_size,
                                             1, 2, &err);
    }
    if (!ok) {
        report("context_chunking_equals_whole", false, "准备失败: " + err);
    } else {
        whole.set_anchor_token(11, 3);
        chunked.set_anchor_token(11, 3);
        engine::DraftBlock a = whole.draft(st, plan);
        engine::DraftBlock b = chunked.draft(st, plan);
        report("context_chunking_equals_whole",
               sameBlock(a, b) && !isEmptyBlock(a) && chunked.forward().context_length() == 3,
               "分块追加与整块追加结果不一致");
        // 不连续位置拒收（pos_start=4 但 ctx_len=3），且上下文长度不变。
        std::string e;
        const bool rejected = !chunked.append_context_features(m.ctxFeats.data(), 1, 4, &e) &&
                              !e.empty() && chunked.forward().context_length() == 3;
        report("context_noncontiguous_rejected", rejected, "不连续位置未被拒收");
        // clear 后可从头追加。
        chunked.clear_context();
        const bool cleared = chunked.forward().context_length() == 0 &&
                             isEmptyBlock(chunked.draft(st, plan)) &&
                             chunked.append_context_features(m.ctxFeats.data(), 3, 0, &e);
        chunked.set_anchor_token(11, 3);
        report("context_clear_restart", cleared && sameBlock(chunked.draft(st, plan), a),
               "clear 后重追加结果不一致");
    }
    // 未加载源 append 被拒
    engine::DFlashDraftSource unloaded(engine::DFlashDraftConfig{std::string(), 0, false});
    std::string e;
    report("context_append_unloaded_rejected",
           !unloaded.append_context_features(m.ctxFeats.data(), 3, 0, &e) && !e.empty(),
           "未加载源 append 未被拒收");
}

// ===========================================================================
// A5. DraftSource 契约：开关/空块退回/拒收/只读/确定性/多态
// ===========================================================================

void testDraftSourceContract() {
    static_assert(std::is_final_v<engine::DFlashDraftSource>, "DFlashDraftSource 应为 final");
    static_assert(std::has_virtual_destructor_v<engine::DraftSource>,
                  "DraftSource 应有虚析构");
    SynthModel m;
    buildSynthModel(&m);
    SynthTarget target;
    engine::DFlashTargetHooks hooks = synthHooks(&target, m);
    engine::Qwen4expPlan plan;
    std::vector<std::int32_t> toks = {1, 2, 3};
    engine::PromptState st{toks, 0, 3};

    bool hadEnv = false;
    std::string savedEnv;
    if (const char* v = std::getenv("QWEN4EXP_DRAFT_DFLASH")) {
        hadEnv = true;
        savedEnv = v;
    }
    auto setEnv = [](const char* val) {
        if (val == nullptr) {
            unsetenv("QWEN4EXP_DRAFT_DFLASH");
        } else {
            setenv("QWEN4EXP_DRAFT_DFLASH", val, 1);
        }
    };
    setEnv(nullptr);
    {
        engine::DFlashDraftSource src(engine::DFlashDraftConfig{std::string(), 0, true});
        std::string err;
        bool ok = src.attach_weights(m.cfg, &m.weights, &err);
        if (ok) {
            src.set_target_hooks(hooks);
            ok = src.append_context_features(m.ctxFeats.data(), 3, 0, &err);
        }
        src.set_anchor_token(11, 3);
        report("env_default_off",
               ok && !engine::dflash_draft_env_enabled() && !src.available() &&
                   isEmptyBlock(src.draft(st, plan)),
               "默认关态不空块/不可用");
        bool valuesOk = true;
        for (const char* bad : {"0", "true", "10", " 1", "1 ", "on", "", "01"}) {
            setEnv(bad);
            if (engine::dflash_draft_env_enabled() || src.available()) valuesOk = false;
        }
        setEnv("1");
        const bool onOk = engine::dflash_draft_env_enabled() && src.available();
        engine::DraftBlock onBlk = src.draft(st, plan);
        report("env_exactly_one",
               valuesOk && onOk && onBlk.block_len == 4 && onBlk.source == "dflash",
               "开关取值口径不符");
        setEnv("0");
        report("env_off_returns_empty", isEmptyBlock(src.draft(st, plan)), "关态未返回空块");
        setEnv("1");
    }
    {
        engine::DFlashDraftSource unloaded(engine::DFlashDraftConfig{std::string(), 0, false});
        report("unloaded_unavailable",
               !unloaded.available() && isEmptyBlock(unloaded.draft(st, plan)),
               "未加载源未退回空块");
        engine::DFlashDraftSource noHooks(engine::DFlashDraftConfig{std::string(), 0, false});
        std::string err;
        noHooks.attach_weights(m.cfg, &m.weights, &err);
        noHooks.append_context_features(m.ctxFeats.data(), 3, 0, &err);
        noHooks.set_anchor_token(11, 3);
        report("no_hooks_unavailable",
               !noHooks.available() && isEmptyBlock(noHooks.draft(st, plan)),
               "无 hooks 源未退回空块");
        engine::DFlashDraftSource badLoad(
            engine::DFlashDraftConfig{"/nonexistent-dflash-dir-i05", 0, false});
        std::string e2;
        const bool l = badLoad.load(&e2);
        report("load_missing_dir_rejected",
               !l && !e2.empty() && !badLoad.available() &&
                   isEmptyBlock(badLoad.draft(st, plan)),
               "缺失模型目录未拒收");
    }
    {
        engine::DFlashDraftSource src(engine::DFlashDraftConfig{std::string(), 0, false});
        std::string err;
        bool ok = src.attach_weights(m.cfg, &m.weights, &err);
        if (ok) {
            src.set_target_hooks(hooks);
            ok = src.append_context_features(m.ctxFeats.data(), 3, 0, &err);
        }
        if (!ok) {
            report("draft_reject_paths", false, "准备失败: " + err);
        } else {
            const bool r1 = isEmptyBlock(src.draft(st, plan));  // anchor 未设
            src.set_anchor_token(11, 2);
            const bool r2 = isEmptyBlock(src.draft(st, plan));  // anchor 位置错位
            src.set_anchor_token(11, 3);
            const bool r3 = !isEmptyBlock(src.draft(st, plan));  // 正常
            src.set_anchor_token(-1, 3);
            const bool r4 = isEmptyBlock(src.draft(st, plan));  // anchor 负
            src.set_anchor_token(32, 3);
            const bool r5 = isEmptyBlock(src.draft(st, plan));  // anchor 越界
            src.set_anchor_token(11, 3);
            engine::PromptState badPos{toks, 0, 2};
            const bool r6 = isEmptyBlock(src.draft(badPos, plan));  // position != size
            std::vector<std::int32_t> toks4 = {1, 2, 3, 4};
            engine::PromptState st4{toks4, 0, 4};
            src.set_anchor_token(11, 4);
            const bool r7 = isEmptyBlock(src.draft(st4, plan));  // ctx_len != position
            report("draft_reject_paths", r1 && r2 && r3 && r4 && r5 && r6 && r7,
                   "拒收路径未返回空块");

            std::vector<std::int32_t> before = toks;
            src.set_anchor_token(11, 3);
            engine::DraftBlock a = src.draft(st, plan);
            engine::DraftBlock b = src.draft(st, plan);
            report("draft_readonly_and_deterministic",
                   toks == before && sameBlock(a, b) && !isEmptyBlock(a) &&
                       src.forward().context_length() == 3 && target.requested.size() >= 8,
                   "只读/确定性不符");
            engine::DraftSource* base = &src;
            engine::DraftBlock poly = base->draft(st, plan);
            report("draft_polymorphic",
                   base->name() == "dflash" && base->max_block() == 4 && base->available() &&
                       sameBlock(poly, a),
                   "多态调用不符");
            // 两次 draft 之间 anchor 不变时，embed 请求序列也相同（无隐藏状态漂移）。
            report("draft_confidence_range",
                   a.confidence[0] == 1.0f && a.confidence[1] > 0.0f && a.confidence[1] <= 1.0f &&
                       a.confidence[2] > 0.0f && a.confidence[2] <= 1.0f &&
                       a.confidence[3] > 0.0f && a.confidence[3] <= 1.0f,
                   "confidence 不在 (0,1] 或 anchor 置信度 != 1");
        }
    }
    if (hadEnv) {
        setEnv(savedEnv.c_str());
    } else {
        setEnv(nullptr);
    }
}

// ===========================================================================
// A5b. 两源并存：lookup（I03）与 dflash（I05）各自独立、交错调用互不影响
//      （不混状态；两开关同开时两个源都可用，选源策略归 I07）
// ===========================================================================

void testCoexistWithLookup() {
    SynthModel m;
    buildSynthModel(&m);
    SynthTarget target;
    engine::DFlashTargetHooks hooks = synthHooks(&target, m);
    engine::Qwen4expPlan plan;

    bool hadL = false, hadD = false;
    std::string savedL, savedD;
    if (const char* v = std::getenv("QWEN4EXP_DRAFT_LOOKUP")) { hadL = true; savedL = v; }
    if (const char* v = std::getenv("QWEN4EXP_DRAFT_DFLASH")) { hadD = true; savedD = v; }
    setenv("QWEN4EXP_DRAFT_LOOKUP", "1", 1);
    setenv("QWEN4EXP_DRAFT_DFLASH", "1", 1);

    engine::LookupDraftSource lookup(engine::LookupDraftConfig{8, 4, true});
    engine::DFlashDraftSource dflash(engine::DFlashDraftConfig{std::string(), 0, true});
    std::string err;
    bool ok = dflash.attach_weights(m.cfg, &m.weights, &err);
    if (ok) {
        dflash.set_target_hooks(hooks);
        ok = dflash.append_context_features(m.ctxFeats.data(), 3, 0, &err);
    }
    if (!ok) {
        report("coexist_lookup_and_dflash", false, "准备失败: " + err);
    } else {
        std::vector<std::int32_t> hist = {1, 2, 3, 4, 1, 2, 3, 4};
        std::vector<std::int32_t> dtoks = {1, 2, 3};
        engine::PromptState stL{hist, 0, 8};
        engine::PromptState stD{dtoks, 0, 3};
        dflash.set_anchor_token(11, 3);
        // 两源同开：都可用，各自 name/source 独立。
        const bool bothAvailable = lookup.available() && dflash.available() &&
                                   lookup.name() == "lookup" && dflash.name() == "dflash";
        // solo 结果
        engine::DraftBlock l1 = lookup.draft(stL, plan);
        engine::DraftBlock d1 = dflash.draft(stD, plan);
        // 交错调用（lookup→dflash→lookup→dflash），结果逐位不变。
        engine::DraftBlock l2 = lookup.draft(stL, plan);
        engine::DraftBlock d2 = dflash.draft(stD, plan);
        const bool isolated = sameBlock(l1, l2) && sameBlock(d1, d2) &&
                              l1.source == "lookup" && d1.source == "dflash" &&
                              l1.block_len > 0 && d1.block_len == 4 &&
                              dflash.forward().context_length() == 3 && hist.size() == 8;
        report("coexist_lookup_and_dflash", bothAvailable && isolated,
               "两源并存时状态互相影响或可用性不符");
    }
    if (hadL) setenv("QWEN4EXP_DRAFT_LOOKUP", savedL.c_str(), 1);
    else unsetenv("QWEN4EXP_DRAFT_LOOKUP");
    if (hadD) setenv("QWEN4EXP_DRAFT_DFLASH", savedD.c_str(), 1);
    else unsetenv("QWEN4EXP_DRAFT_DFLASH");
}

// ===========================================================================
// A6. 源码扫描：draft 路径无输出/文件 API、无 MTP 标识符（不混 MTP 状态）
// ===========================================================================

void testSourceScan() {
    const std::string root = I05_REPO_ROOT;
    const std::vector<std::string> paths = {root + "/engine/qwen4exp_draft_dflash.hpp",
                                            root + "/engine/qwen4exp_draft_dflash.cpp"};
    const std::vector<std::string> badApis = {
        "printf", "fprintf", "snprintf", "std::cout", "std::cerr", "std::clog",
        "puts(",  "fputs",   "fwrite",   "fopen",     "ofstream",  "syslog",
        "perror", "std::print", "write("};
    bool ok = true;
    std::string why;
    bool sawDraft = false;
    bool sawMask = false;
    for (const auto& p : paths) {
        std::ifstream in(p, std::ios::binary);
        if (!in) {
            ok = false;
            why = "读不到 " + p;
            break;
        }
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string code;
        std::size_t i = 0;
        while (i < text.size()) {
            if (i + 1 < text.size() && text[i] == '/' && text[i + 1] == '/') {
                while (i < text.size() && text[i] != '\n') ++i;
                continue;
            }
            code += text[i++];
        }
        if (code.find("DFlashDraftSource::draft") != std::string::npos) sawDraft = true;
        if (code.find("mask_token_id") != std::string::npos) sawMask = true;
        for (const auto& api : badApis) {
            if (code.find(api) != std::string::npos) {
                ok = false;
                why = p + " 含输出/文件 API: " + api;
                break;
            }
        }
        std::string lower = code;
        for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (lower.find("mtp") != std::string::npos) {
            ok = false;
            why = p + " 出现 mtp 标识符（不混 MTP 状态）";
        }
    }
    report("source_scan_no_output_no_mtp", ok && sawDraft && sawMask,
           ok ? "非空洞检查失败（未找到 DFlashDraftSource::draft / mask_token_id）" : why);
}

// ===========================================================================
// B. 真模型（门控：模型目录 / spec / dflash 模型目录缺失则 SKIP）
// ===========================================================================

struct RealPaths {
    std::string modelDir;
    std::string specPath;
    std::string dflashDir;
};

RealPaths realPaths() {
    RealPaths p;
    p.modelDir = envOrDefault("I05_MODEL_DIR", I05_MODEL_DIR_DEFAULT);
    p.specPath =
        envOrDefault("I05_SPEC", std::string(I05_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json");
    p.dflashDir = envOrDefault("I05_DFLASH_DIR", I05_DFLASH_DIR_DEFAULT);
    return p;
}

bool realModelReady(const RealPaths& p, const std::string& testName) {
    std::error_code ec;
    if (!std::filesystem::is_directory(p.modelDir, ec) || ec) {
        skip(testName, "主模型目录不存在: " + p.modelDir);
        return false;
    }
    if (!std::filesystem::is_regular_file(p.specPath, ec) || ec) {
        skip(testName, "spec.json 不存在: " + p.specPath);
        return false;
    }
    if (!std::filesystem::is_directory(p.dflashDir, ec) || ec) {
        skip(testName, "DFlash 模型目录不存在: " + p.dflashDir);
        return false;
    }
    return true;
}

// 真模型配置 + 真实 fc.weight 加载校验（不需要 GPU 设备）。
void testRealConfigAndWeights() {
    const RealPaths paths = realPaths();
    if (!realModelReady(paths, "real_config_and_fc_weight")) return;

    engine::DFlashModelConfig cfg;
    std::string err;
    const bool cfgOk = engine::load_dflash_config(paths.dflashDir, &cfg, &err);
    const bool fieldsOk =
        cfgOk && cfg.hidden_size == 2048 && cfg.vocab_size == 248320 && cfg.num_layers == 5 &&
        cfg.intermediate_size == 6144 && cfg.num_attention_heads == 16 &&
        cfg.num_key_value_heads == 2 && cfg.head_dim == 128 && cfg.block_size == 8 &&
        cfg.target_layer_ids == std::vector<std::uint32_t>({19, 23, 27, 31, 35}) &&
        cfg.mask_token_id == 248077 && cfg.conv_kernel_size == 2 && cfg.conv_group_size == 16 &&
        cfg.selector_rank == 256 && cfg.selector_top_k == 16 && cfg.sliding_window == 2048 &&
        cfg.is_causal && !cfg.has_embed_tokens && !cfg.final_logit_softcapping_enabled &&
        cfg.output_multiplier == 1.0f && cfg.projector_type.empty();
    report("real_config_fields", fieldsOk,
           cfgOk ? "真 config 字段与预期不符" : ("config 加载失败: " + err));

    engine::DFlashWeights w;
    std::string werr;
    const bool loaded = engine::load_dflash_weights(paths.dflashDir, &w, &werr);
    const engine::DFlashTensor* fc = loaded ? w.find("fc.weight") : nullptr;
    const bool fcOk = fc != nullptr && fc->shape == std::vector<std::uint32_t>({2048, 10240}) &&
                      fc->dtype == engine::DFlashDtype::BF16 &&
                      fc->bytes == 2048ull * 10240ull * 2ull && fc->shape[1] == 5u * 2048u;
    report("real_fc_weight_shape_dtype", fcOk,
           loaded ? "fc.weight 形状/dtype/10240=5×2048 不符" : ("权重加载失败: " + werr));
    if (loaded) {
        info("real_dflash_weights: tensors=" + std::to_string(w.tensors.size()) +
             " storage_bytes=" + std::to_string(w.storage.size()) +
             " fc=[2048,10240] BF16 bytes=" + std::to_string(fc != nullptr ? fc->bytes : 0));
        // 真 fc.weight 上做一次特征投影（合成输入）：输出有限且非全零。
        std::vector<float> x(10240);
        Lcg rng(0x5EED5EEDull);
        for (int i = 0; i < 10240; ++i) x[static_cast<std::size_t>(i)] = rng.nextFloat(-0.5f, 0.5f);
        const engine::DFlashTensor* hn = w.find("hidden_norm.weight");
        std::vector<float> out(2048);
        std::string perr;
        const bool projOk = hn != nullptr &&
                            engine::dflash_project_features(cfg, *fc, *hn, x.data(), 1, out.data(),
                                                            &perr);
        bool finite = projOk;
        double sumAbs = 0.0;
        for (float v : out) {
            if (!std::isfinite(v)) finite = false;
            sumAbs += std::fabs(static_cast<double>(v));
        }
        report("real_fc_projection_finite", finite && sumAbs > 0.0,
               projOk ? "投影输出含非有限值或全零" : ("投影失败: " + perr));
    }
}

// 目标层号 19/23/27/31/35 对应的 spec 层型（本模型均为 ATTN 层，位于 SSM/ATTN 混合栈内）。
void testRealLayerKinds() {
    const RealPaths paths = realPaths();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(paths.specPath, ec) || ec) {
        skip("real_layer_kinds_target", "spec.json 不存在: " + paths.specPath);
        return;
    }
    engine::Qwen4expPlan plan;
    const engine::Qwen4expPlanStatus pst = engine::Qwen4expPlan::load(paths.specPath, plan);
    if (!pst.ok()) {
        report("real_layer_kinds_target", false, "spec 加载失败: " + pst.message);
        return;
    }
    const std::vector<std::uint32_t> targets = {19, 23, 27, 31, 35};
    bool ok = plan.layer_count() == 40;
    std::string kinds;
    for (std::uint32_t il : targets) {
        if (il >= static_cast<std::uint32_t>(plan.layer_count())) {
            ok = false;
            continue;
        }
        const engine::Qwen4expLayerKind k = plan.layer_kind(static_cast<int>(il));
        if (k != engine::Qwen4expLayerKind::Attn) ok = false;
        if (!kinds.empty()) kinds += ",";
        kinds += std::to_string(il) + ":" + engine::to_string(k);
    }
    report("real_layer_kinds_target", ok,
           "目标层号不是 40 层中的 ATTN 层或层数不符: " + kinds);
    if (ok) info("real_layer_kinds: " + kinds + "（full_attention_interval=4 → 3,7,...,39 为 ATTN）");
}

// ---------------------------------------------------------------------------
// 真模型：导出零副作用 + 导出层号正确 + "hello" 16 步 DFlash 观测量
// ---------------------------------------------------------------------------
struct Fx {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::PipelineCache cache{device};
    rt::QueueSet queues{device, pool};
};

bool allocBuf(rt::BufferPool& pool, std::uint64_t bytes, rt::BufferId& id, void*& ptr,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "i05.selftest");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
        return false;
    }
    return true;
}

std::int32_t argmaxRow(const float* row, std::size_t n) {
    std::int32_t best = 0;
    float bestV = row[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (row[i] > bestV) {
            bestV = row[i];
            best = static_cast<std::int32_t>(i);
        }
    }
    return best;
}

bool writeFloats(const std::string& path, const float* data, std::size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
    return static_cast<bool>(f);
}

double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void testRealModel() {
    const RealPaths paths = realPaths();
    if (!realModelReady(paths, "real_model_export_and_draft")) return;
    Fx fx;
    if (!fx.device.available()) {
        skip("real_model_export_and_draft", "设备不可用");
        return;
    }
    engine::Qwen4expPlan plan;
    const engine::Qwen4expPlanStatus pst = engine::Qwen4expPlan::load(paths.specPath, plan);
    if (!pst.ok()) {
        report("real_model_export_and_draft", false, "spec 加载失败: " + pst.message);
        return;
    }
    const auto& hp = plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);

    tok::Tokenizer tokenizer;
    std::string tokErr;
    bool tokLoaded = false;
    for (const auto& shard : hp.shards) {
        if (tok::Tokenizer::loadFromGguf(
                (std::filesystem::path(paths.modelDir) / shard.name).string(), tokenizer, &tokErr)) {
            tokLoaded = true;
            break;
        }
    }
    // 默认 "hello"（G00-tok → [14556]）；诊断可用 I05_PROMPT 换更长 prompt。
    const std::string promptText = envOrDefault("I05_PROMPT", "hello");
    std::vector<std::int32_t> promptIds;
    const bool encOk = tokLoaded && tokenizer.encode(promptText, promptIds, &tokErr) &&
                       !promptIds.empty();
    const bool helloOk = promptText != "hello" ||
                         (promptIds.size() == 1 && promptIds[0] == 14556);
    if (!encOk || !helloOk) {
        report("real_model_export_and_draft", false, "分词失败: " + tokErr);
        return;
    }
    const std::uint32_t promptLen = static_cast<std::uint32_t>(promptIds.size());
    const std::uint32_t kSteps = 16;

    engine::DFlashWeights dw;
    std::string err;
    if (!engine::load_dflash_weights(paths.dflashDir, &dw, &err)) {
        report("real_model_export_and_draft", false, "dflash 权重加载失败: " + err);
        return;
    }
    const engine::DFlashModelConfig& dcfg = dw.config;
    const std::vector<std::uint32_t>& targets = dcfg.target_layer_ids;
    const std::uint32_t nTargets = static_cast<std::uint32_t>(targets.size());
    const std::uint32_t dflashH = dcfg.hidden_size;
    if (nTargets != 5 || dflashH != static_cast<std::uint32_t>(hp.n_embd)) {
        report("real_model_export_and_draft", false, "DFlash 配置与主模型维度不符");
        return;
    }

    engine::Qwen4expWeights weights;
    engine::HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, paths.modelDir, weights);
    if (!st.ok()) {
        report("real_model_export_and_draft", false, "主模型权重加载失败: " + st.message);
        return;
    }
    auto cleanup = [&]() { engine::release_qwen4exp_weights(fx.pool, &weights); };

    // ---- A) 基线：导出关，G10 greedy 16 步（含每步 logits） ----
    engine::Qwen4expGenerateResult base;
    {
        engine::Qwen4expSession sBase;
        st = engine::open_qwen4exp_session(fx.pool, plan, 4096, sBase);
        if (!st.ok()) {
            report("real_model_export_and_draft", false, "会话创建失败: " + st.message);
            cleanup();
            return;
        }
        st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, plan, weights, sBase,
                                       promptIds.data(), promptLen, hp.eos_id, kSteps, true, base);
        engine::release_qwen4exp_session(fx.pool, &sBase);
        if (!st.ok() || base.tokens.size() != kSteps) {
            report("real_model_export_and_draft", false,
                   "基线 generate 失败: " + st.message + " tokens=" +
                       std::to_string(base.tokens.size()));
            cleanup();
            return;
        }
    }

    // ---- B) 导出开：逐步 16 步（同 greedy token）+ 五层 hidden 导出 ----
    engine::Qwen4expSession session;
    st = engine::open_qwen4exp_session(fx.pool, plan, 4096, session);
    if (!st.ok()) {
        report("real_model_export_and_draft", false, "会话创建失败: " + st.message);
        cleanup();
        return;
    }
    // 导出缓冲：调用方持有的主机数组（[tokens, n_embd] f32），每项一个。
    std::vector<std::vector<float>> exportHost(
        nTargets, std::vector<float>(static_cast<std::size_t>(promptLen) * dflashH, 0.0f));
    std::vector<float*> exportHostPtrs(nTargets, nullptr);
    for (std::uint32_t k = 0; k < nTargets; ++k) exportHostPtrs[k] = exportHost[k].data();
    rt::BufferId logitsBuf = 0;
    void* logitsPtr = nullptr;
    const bool allocOk = allocBuf(fx.pool, static_cast<std::uint64_t>(promptLen) * vocab * 4u,
                                  logitsBuf, logitsPtr, err);
    if (!allocOk) {
        report("real_model_export_and_draft", false, "logits 缓冲分配失败: " + err);
        engine::release_qwen4exp_session(fx.pool, &session);
        cleanup();
        return;
    }
    engine::Qwen4expLayerExport expSpec;
    expSpec.layers = targets.data();
    expSpec.outs_host = exportHostPtrs.data();
    expSpec.count = nTargets;

    // 导出参数拒收（outs_host 为空）——先于真跑验证入口校验。
    {
        engine::Qwen4expSession sBad;
        const engine::HybridStatus ost = engine::open_qwen4exp_session(fx.pool, plan, 64, sBad);
        engine::Qwen4expLayerExport bad;  // I-int：统一导出结构（outs_host/outs/raw_outs 三路）
        bad.layers = targets.data();
        bad.count = 1;
        rt::BufferId lb = 0;
        void* lp = nullptr;
        bool rejected = false;
        if (ost.ok() && allocBuf(fx.pool, static_cast<std::uint64_t>(promptLen) * vocab * 4u, lb,
                                 lp, err)) {
            const engine::HybridStatus bst = engine::append_qwen4exp_session(
                fx.cache, fx.queues, fx.pool, plan, weights, sBad, promptIds.data(), promptLen, lb,
                "i05.bad", bad);
            rejected = !bst.ok() && bst.code == engine::HybridCode::InvalidArgument;
        }
        if (ost.ok()) engine::release_qwen4exp_session(fx.pool, &sBad);
        report("real_export_spec_rejected", rejected, "非法导出参数未被拒收");
    }

    st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, session,
                                         promptIds.data(), promptLen, logitsBuf, "i05.real",
                                         expSpec);
    if (!st.ok()) {
        report("real_model_export_and_draft", false, "prompt append 失败: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &session);
        cleanup();
        return;
    }
    std::vector<std::vector<float>> promptExports(nTargets);
    std::vector<float> concat(static_cast<std::size_t>(promptLen) * nTargets * dflashH);
    for (std::uint32_t k = 0; k < nTargets; ++k) {
        promptExports[k] = exportHost[k];
        for (std::uint32_t t = 0; t < promptLen; ++t) {
            std::copy(promptExports[k].begin() + static_cast<std::ptrdiff_t>(t) * dflashH,
                      promptExports[k].begin() + static_cast<std::ptrdiff_t>(t + 1) * dflashH,
                      concat.begin() +
                          (static_cast<std::size_t>(t) * nTargets + k) * dflashH);
        }
    }

    // DFlash 草稿源
    engine::DFlashDraftSource src(engine::DFlashDraftConfig{paths.dflashDir, 0, false});
    if (!src.load(&err)) {
        report("real_model_export_and_draft", false, "DFlash 源加载失败: " + err);
        engine::release_qwen4exp_session(fx.pool, &session);
        cleanup();
        return;
    }
    engine::DFlashQwen4expTarget tctx;
    engine::DFlashTargetHooks hooks;
    engine::dflash_target_hooks_qwen4exp(weights, dflashH, static_cast<std::uint32_t>(vocab), &tctx,
                                         &hooks);
    src.set_target_hooks(hooks);
    if (!src.append_context_features(concat.data(), promptLen, 0, &err)) {
        report("real_model_export_and_draft", false, "prompt 特征追加失败: " + err);
        engine::release_qwen4exp_session(fx.pool, &session);
        cleanup();
        return;
    }

    struct StepObs {
        std::uint32_t blockLen = 0;
        std::vector<std::int32_t> tokens;
        std::vector<float> conf;
    };
    std::vector<std::int32_t> gen;
    gen.reserve(kSteps);
    std::vector<StepObs> obs;
    obs.reserve(kSteps);
    bool tokenMatch = true;
    bool logitsBitwise = true;
    double logitsMaxAbs = 0.0;
    double draftWallSec = 0.0;
    for (std::uint32_t i = 0; i < kSteps; ++i) {
        // prompt prefill 产 [promptLen, vocab]，取最后一行（预测位置 promptLen）；
        // 之后每步 T=1 append 覆盖第 0 行。
        const float* lg = (i == 0)
                              ? static_cast<const float*>(logitsPtr) +
                                    static_cast<std::size_t>(promptLen - 1) * vocab
                              : static_cast<const float*>(logitsPtr);
        const std::int32_t anchor = argmaxRow(lg, vocab);
        if (anchor != base.tokens[i]) tokenMatch = false;
        if (std::memcmp(lg, base.step_logits[i].data(), vocab * sizeof(float)) != 0) {
            logitsBitwise = false;
            for (std::size_t j = 0; j < vocab; ++j) {
                logitsMaxAbs =
                    std::max(logitsMaxAbs, std::fabs(static_cast<double>(lg[j]) -
                                                     static_cast<double>(base.step_logits[i][j])));
            }
        }
        gen.push_back(anchor);
        const std::uint32_t p = promptLen + i;
        std::vector<std::int32_t> seen(promptIds.begin(), promptIds.end());
        seen.insert(seen.end(), gen.begin(), gen.begin() + static_cast<std::ptrdiff_t>(i));
        src.set_anchor_token(anchor, p);
        engine::PromptState pst{seen, 0, p};
        const double t0 = nowSec();
        engine::DraftBlock blk = src.draft(pst, plan);
        draftWallSec += nowSec() - t0;
        StepObs o;
        o.blockLen = blk.block_len;
        o.tokens = blk.tokens;
        o.conf = blk.confidence;
        obs.push_back(std::move(o));
        if (i + 1 < kSteps) {
            const std::int32_t one = anchor;
            st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights,
                                                 session, &one, 1, logitsBuf, "i05.real", expSpec);
            if (!st.ok()) {
                report("real_model_export_and_draft", false,
                       "逐步 append 失败: " + st.message + " step=" + std::to_string(i));
                engine::release_qwen4exp_session(fx.pool, &session);
                cleanup();
                return;
            }
            std::vector<float> c2(static_cast<std::size_t>(nTargets) * dflashH);
            for (std::uint32_t k = 0; k < nTargets; ++k) {
                std::copy(exportHost[k].begin(), exportHost[k].begin() + dflashH,
                          c2.begin() + static_cast<std::ptrdiff_t>(k) * dflashH);
            }
            if (!src.append_context_features(c2.data(), 1, p, &err)) {
                report("real_model_export_and_draft", false, "特征追加失败: " + err);
                engine::release_qwen4exp_session(fx.pool, &session);
                cleanup();
                return;
            }
        }
    }
    engine::release_qwen4exp_session(fx.pool, &session);

    report("real_export_zero_side_effect", tokenMatch && logitsBitwise,
           "开/关导出 16 步 token 或 logits 不一致 max_abs=" + std::to_string(logitsMaxAbs));
    if (logitsBitwise) info("real_export: 开/关导出 16 步 logits 逐位相同（max_abs=0）");

    // ---- C) 导出层号/口径正确：手工 40 层，在目标层对「该层输入 streams」单独调该层
    //    attn 侧 hc_mix（层自身 hc_attn_* 权重，w_inject=0）→ 与导出逐位一致。
    //    （= sglang qwen4_exp 的 DFlash2 target capture 口径：layer i 的 attention 输入读）
    {
        engine::Qwen4expSession sC;
        st = engine::open_qwen4exp_session(fx.pool, plan, 4096, sC);
        bool okC = st.ok();
        std::string why = st.message;
        rt::BufferId resA = 0, resB = 0, mixed = 0;
        void* resAP = nullptr;
        void* resBP = nullptr;
        void* mixedP = nullptr;
        const std::uint64_t resBytes = static_cast<std::uint64_t>(promptLen) * hp.hc_dim * 4u;
        if (okC) okC = allocBuf(fx.pool, resBytes, resA, resAP, why);
        if (okC) okC = allocBuf(fx.pool, resBytes, resB, resBP, why);
        if (okC) {
            okC = allocBuf(fx.pool, static_cast<std::uint64_t>(promptLen) * dflashH * 4u, mixed,
                           mixedP, why);
        }
        if (okC) {
            std::vector<float> resHost(static_cast<std::size_t>(promptLen) * hp.hc_dim);
            st = engine::qwen4exp_embed_tokens(plan, weights, promptIds.data(), promptLen,
                                               resHost.data());
            okC = st.ok();
            if (!okC) why = st.message;
            if (okC) std::memcpy(resAP, resHost.data(), resHost.size() * sizeof(float));
        }
        std::vector<std::vector<float>> manualExports(nTargets);
        std::vector<std::vector<float>> allAttnMix(static_cast<std::size_t>(hp.block_count));
        // 诊断用（I05_DIAG_VARIANTS）：同一手工前向里顺带算出另外两种候选归约，
        // 供 step0 对照（不改产品口径）。
        std::vector<std::vector<float>> outMixTargets(nTargets);
        std::vector<std::vector<float>> meanOutTargets(nTargets);
        rt::BufferId a = resA, b = resB;
        void* aP = resAP;
        void* bP = resBP;
        for (int il = 0; il < hp.block_count && okC; ++il) {
            const engine::Qwen4expLayerWeights& lw = weights.layers[static_cast<std::size_t>(il)];
            engine::HcMixParams mp;
            mp.n_embd = static_cast<std::uint32_t>(hp.n_embd);
            mp.hc = static_cast<std::uint32_t>(hp.hc);
            mp.hc_lr = static_cast<std::uint32_t>(hp.hc_lr);
            mp.tokens = promptLen;
            mp.eps = static_cast<float>(hp.rms_eps);
            engine::HcMixWeights mw;
            mw.w_norm = lw.hc_attn_norm;
            mw.w_down = lw.hc_attn_down;
            mw.w_up = lw.hc_attn_up;
            mw.w_inject = 0;
            mw.down_dtype = lw.hc_attn_down_dtype;
            mw.up_dtype = lw.hc_attn_up_dtype;
            const engine::Qwen4expStatus hs = engine::hc_mix(fx.cache, fx.queues, fx.pool, mp, a,
                                                             mw, mixed, 0, nullptr, "i05.manual");
            if (!hs.ok()) {
                okC = false;
                why = "单独 attn 侧 hc_mix 失败: " + hs.message;
                break;
            }
            allAttnMix[static_cast<std::size_t>(il)].assign(
                static_cast<const float*>(mixedP),
                static_cast<const float*>(mixedP) + static_cast<std::size_t>(promptLen) * dflashH);
            for (std::uint32_t k = 0; k < nTargets; ++k) {
                if (targets[k] == static_cast<std::uint32_t>(il)) {
                    manualExports[k] = allAttnMix[static_cast<std::size_t>(il)];
                }
            }
            st = engine::run_qwen4exp_layer(fx.cache, fx.queues, fx.pool, plan, weights, il, sC, a,
                                            b, promptIds.data(), promptLen, 0, "i05.manual");
            if (!st.ok()) {
                okC = false;
                why = "手工层 " + std::to_string(il) + " 失败: " + st.message;
                break;
            }
            // 诊断：层输出 streams 的 (a) output hc_mix（旧口径）、(b) 4 流等权均值（strata 口径）。
            for (std::uint32_t k = 0; k < nTargets; ++k) {
                if (targets[k] != static_cast<std::uint32_t>(il)) continue;
                engine::HcMixParams omp;
                omp.n_embd = static_cast<std::uint32_t>(hp.n_embd);
                omp.hc = static_cast<std::uint32_t>(hp.hc);
                omp.hc_lr = static_cast<std::uint32_t>(hp.hc_lr);
                omp.tokens = promptLen;
                omp.eps = static_cast<float>(hp.rms_eps);
                engine::HcMixWeights omw;
                omw.w_norm = weights.output_hc_norm;
                omw.w_down = weights.output_hc_down;
                omw.w_up = weights.output_hc_up;
                omw.w_inject = 0;
                omw.down_dtype = weights.output_hc_down_dtype;
                omw.up_dtype = weights.output_hc_up_dtype;
                const engine::Qwen4expStatus ohs = engine::hc_mix(fx.cache, fx.queues, fx.pool, omp,
                                                                  b, omw, mixed, 0, nullptr,
                                                                  "i05.manual");
                if (!ohs.ok()) {
                    okC = false;
                    why = "诊断 output hc_mix 失败: " + ohs.message;
                    break;
                }
                outMixTargets[k].assign(static_cast<const float*>(mixedP),
                                        static_cast<const float*>(mixedP) +
                                            static_cast<std::size_t>(promptLen) * dflashH);
                meanOutTargets[k].assign(static_cast<std::size_t>(promptLen) * dflashH, 0.0f);
                const float* src = static_cast<const float*>(bP);
                const std::uint32_t hcN = static_cast<std::uint32_t>(hp.hc);
                for (std::uint32_t t = 0; t < promptLen; ++t) {
                    for (std::uint32_t e = 0; e < dflashH; ++e) {
                        float acc = 0.0f;
                        for (std::uint32_t c = 0; c < hcN; ++c) {
                            acc += src[(static_cast<std::size_t>(t) * hcN + c) * dflashH + e];
                        }
                        meanOutTargets[k][static_cast<std::size_t>(t) * dflashH + e] =
                            acc / static_cast<float>(hcN);
                    }
                }
            }
            if (!okC) break;
            std::swap(a, b);
            std::swap(aP, bP);
        }
        (void)aP;
        if (okC) {
            for (std::uint32_t k = 0; k < nTargets; ++k) {
                if (!isBitwiseEqual(manualExports[k], promptExports[k])) {
                    okC = false;
                    double maxd = 0.0;
                    std::size_t ndiff = 0;
                    for (std::size_t i = 0; i < manualExports[k].size(); ++i) {
                        if (std::memcmp(&manualExports[k][i], &promptExports[k][i], sizeof(float)) != 0) {
                            ++ndiff;
                            maxd = std::max(maxd, std::fabs(static_cast<double>(manualExports[k][i]) -
                                                            static_cast<double>(promptExports[k][i])));
                        }
                    }
                    std::string match;
                    for (int il = 0; il < hp.block_count; ++il) {
                        if (isBitwiseEqual(allAttnMix[static_cast<std::size_t>(il)], promptExports[k])) {
                            match += " il=" + std::to_string(il);
                        }
                    }
                    why = "层 " + std::to_string(targets[k]) + " 导出与单独 attn 侧 hc_mix 不逐位: ndiff=" +
                          std::to_string(ndiff) + "/" + std::to_string(manualExports[k].size()) +
                          " max_abs=" + std::to_string(maxd) + " 匹配层:" + match;
                    break;
                }
            }
        }
        report("real_export_matches_manual_attn_mix", okC, why);
        if (okC) {
            info("real_export: 五层 [19,23,27,31,35] 导出与手工 40 层 + 该层输入 streams 的 attn 侧 "
                 "hc_mix 逐位一致（sglang qwen4_exp capture 口径）");
        }
        engine::release_qwen4exp_session(fx.pool, &sC);

        // 可选诊断（I05_DIAG_VARIANTS）：同一 prompt、同一 anchor 下，三种 target hidden
        // 归约的 step0 预测与主模型 greedy 的逐位一致数（slot1..7）。
        if (okC && std::getenv("I05_DIAG_VARIANTS") != nullptr) {
            auto evalVariant = [&](const char* name,
                                   const std::vector<std::vector<float>>& perLayer) {
                std::vector<float> cf(static_cast<std::size_t>(promptLen) * nTargets * dflashH);
                for (std::uint32_t t = 0; t < promptLen; ++t) {
                    for (std::uint32_t k = 0; k < nTargets; ++k) {
                        std::copy(perLayer[k].begin() + static_cast<std::ptrdiff_t>(t) * dflashH,
                                  perLayer[k].begin() + static_cast<std::ptrdiff_t>(t + 1) * dflashH,
                                  cf.begin() + (static_cast<std::size_t>(t) * nTargets + k) * dflashH);
                    }
                }
                engine::DFlashDraftSource sv(engine::DFlashDraftConfig{paths.dflashDir, 0, false});
                std::string e;
                bool okv = sv.attach_weights(dcfg, &dw, &e);
                if (okv) {
                    sv.set_target_hooks(hooks);
                    okv = sv.append_context_features(cf.data(), promptLen, 0, &e);
                }
                std::int32_t matched = 0, known = 0;
                std::vector<std::int32_t> toks;
                if (okv) {
                    std::vector<std::int32_t> seen = promptIds;
                    sv.set_anchor_token(gen[0], promptLen);
                    engine::PromptState stv{seen, 0, promptLen};
                    engine::DraftBlock blk = sv.draft(stv, plan);
                    toks = blk.tokens;
                    for (std::size_t j = 1; j < blk.tokens.size() && j < kSteps; ++j) {
                        ++known;
                        if (blk.tokens[j] == gen[j]) ++matched;
                    }
                }
                std::string ts;
                for (std::int32_t t : toks) ts += " " + std::to_string(t);
                info(std::string("diag_variant ") + name + ": step0 matched=" +
                     std::to_string(matched) + "/" + std::to_string(known) + " tokens=" + ts);
            };
            evalVariant("attn_read(sglang)", manualExports);
            evalVariant("output_mix(old)", outMixTargets);
            evalVariant("mean_streams(strata)", meanOutTargets);
        }
    }

    // ---- D) 观测量：候选数 / 块长分布 / 与主模型贪心一致率 ----
    bool blocksOk = true;
    std::string blockWhy;
    std::uint64_t totalDraft = 0;
    std::uint64_t predicted = 0;
    std::uint64_t knownPred = 0;
    std::uint64_t matchedPred = 0;
    std::uint64_t knownAll = 0;
    std::uint64_t matchedAll = 0;
    std::uint64_t anchorMatch = 0;
    double prefixSum = 0.0;
    std::uint32_t minLen = 0xFFFFFFFFu;
    std::uint32_t maxLen = 0;
    // 逐位（slot 1..7）一致统计：known/matched。
    std::uint64_t slotKnown[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::uint64_t slotMatched[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (std::uint32_t i = 0; i < kSteps; ++i) {
        const StepObs& o = obs[i];
        const std::uint32_t p = promptLen + i;
        if (o.blockLen == 0 || o.blockLen != o.tokens.size() || o.conf.size() != o.blockLen) {
            blocksOk = false;
            blockWhy = "step " + std::to_string(i) + " 空块或结构不符";
            continue;
        }
        minLen = std::min(minLen, o.blockLen);
        maxLen = std::max(maxLen, o.blockLen);
        totalDraft += o.blockLen;
        if (o.tokens[0] != gen[i]) {
            blocksOk = false;
            blockWhy = "step " + std::to_string(i) + " tokens[0] != anchor";
        }
        if (o.conf[0] != 1.0f) {
            blocksOk = false;
            blockWhy = "step " + std::to_string(i) + " confidence[0] != 1";
        }
        std::uint32_t prefix = 0;
        bool prefixOpen = true;
        for (std::uint32_t j = 0; j < o.blockLen; ++j) {
            if (j >= 1) ++predicted;
            const std::uint32_t pos = p + j;
            if (pos >= promptLen + kSteps) continue;  // 超出 16 步基线：未知真值
            const std::int32_t gt = gen[pos - promptLen];
            ++knownAll;
            const bool eq = o.tokens[j] == gt;
            if (eq) ++matchedAll;
            if (j == 0) {
                if (eq) ++anchorMatch;
            } else {
                ++knownPred;
                if (eq) ++matchedPred;
                if (j < 8) {
                    ++slotKnown[j];
                    if (eq) ++slotMatched[j];
                }
            }
            if (prefixOpen) {
                if (eq) ++prefix;
                else prefixOpen = false;
            }
        }
        prefixSum += static_cast<double>(prefix);
    }
    report("real_dflash_blocks_structure", blocksOk && obs.size() == kSteps, blockWhy);
    char buf[512];
    const double agreePred = knownPred > 0 ? static_cast<double>(matchedPred) / knownPred : 0.0;
    const double agreeAll = knownAll > 0 ? static_cast<double>(matchedAll) / knownAll : 0.0;
    std::snprintf(buf, sizeof(buf),
                  "real_dflash: steps=%u nonempty=%zu block_len=[%u..%u] selector_top_k=%u "
                  "draft_tokens=%llu predicted=%llu anchor_match=%llu/%u "
                  "known_predicted=%llu matched_predicted=%llu agreement_predicted=%.4f "
                  "agreement_all=%.4f prefix_accept_mean=%.3f draft_wall_total=%.3fs "
                  "draft_wall_per_step=%.3fs",
                  kSteps, obs.size(), minLen, maxLen, dcfg.selector_top_k,
                  static_cast<unsigned long long>(totalDraft),
                  static_cast<unsigned long long>(predicted),
                  static_cast<unsigned long long>(anchorMatch), kSteps,
                  static_cast<unsigned long long>(knownPred),
                  static_cast<unsigned long long>(matchedPred), agreePred, agreeAll,
                  prefixSum / kSteps, draftWallSec, draftWallSec / kSteps);
    info(buf);
    {
        std::string g = "real_greedy_tokens:";
        for (std::int32_t t : gen) g += " " + std::to_string(t);
        info(g);
        std::string sl = "real_dflash_per_slot:";
        for (std::uint32_t j = 1; j < 8; ++j) {
            sl += " slot" + std::to_string(j) + "=" + std::to_string(slotMatched[j]) + "/" +
                  std::to_string(slotKnown[j]);
        }
        info(sl);
    }

    // ---- E) 可选 dump（step0，供 Python 参考对拍：I05_DUMP_DIR） ----
    const std::string dumpDir = envOrDefault("I05_DUMP_DIR", "");
    if (!dumpDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dumpDir, ec);
        engine::DFlashDraftSource s0(engine::DFlashDraftConfig{paths.dflashDir, 0, false});
        std::string e0;
        bool dok = s0.load(&e0);
        if (dok) {
            s0.set_target_hooks(hooks);
            dok = s0.append_context_features(concat.data(), promptLen, 0, &e0);
        }
        std::vector<float> embedRows(static_cast<std::size_t>(dcfg.block_size) * dflashH);
        std::vector<float> hidden(static_cast<std::size_t>(dcfg.block_size) * dflashH);
        std::vector<float> logitsAll(static_cast<std::size_t>(dcfg.block_size - 1) * vocab);
        engine::DraftBlock blk0;
        if (dok) {
            dok = hooks.embed_row(hooks.ctx, gen[0], embedRows.data());
            for (std::uint32_t t = 1; t < dcfg.block_size && dok; ++t) {
                dok = hooks.embed_row(hooks.ctx, static_cast<std::int32_t>(dcfg.mask_token_id),
                                      embedRows.data() + static_cast<std::size_t>(t) * dflashH);
            }
        }
        if (dok) dok = s0.forward().forward_block(gen[0], promptLen, hooks, &hidden, &e0);
        if (dok) {
            for (std::uint32_t e = 0; e < dcfg.block_size - 1 && dok; ++e) {
                dok = hooks.lm_head(hooks.ctx,
                                    hidden.data() + static_cast<std::size_t>(e + 1) * dflashH,
                                    logitsAll.data() + static_cast<std::size_t>(e) * vocab);
            }
        }
        if (dok) {
            std::vector<std::int32_t> seen = promptIds;
            s0.set_anchor_token(gen[0], promptLen);
            engine::PromptState st0{seen, 0, promptLen};
            blk0 = s0.draft(st0, plan);
            dok = blk0.block_len == dcfg.block_size;
        }
        if (dok) {
            const bool w1 = writeFloats(dumpDir + "/step0_concat.f32", concat.data(), concat.size());
            const bool w2 = writeFloats(dumpDir + "/step0_embed.f32", embedRows.data(), embedRows.size());
            const bool w3 = writeFloats(dumpDir + "/step0_hidden.f32", hidden.data(), hidden.size());
            const bool w4 = writeFloats(dumpDir + "/step0_logits.f32", logitsAll.data(), logitsAll.size());
            std::ofstream meta(dumpDir + "/step0_meta.json");
            if (meta) {
                meta << "{\n  \"anchor\": " << gen[0] << ",\n  \"position\": " << promptLen
                     << ",\n  \"prompt_len\": " << promptLen
                     << ",\n  \"block_size\": " << dcfg.block_size << ",\n  \"tokens\": [";
                for (std::size_t i = 0; i < blk0.tokens.size(); ++i) {
                    if (i) meta << ", ";
                    meta << blk0.tokens[i];
                }
                meta << "],\n  \"confidence\": [";
                meta.precision(9);
                for (std::size_t i = 0; i < blk0.confidence.size(); ++i) {
                    if (i) meta << ", ";
                    meta << blk0.confidence[i];
                }
                meta << "]\n}\n";
            }
            info(std::string("dump step0: ") + (w1 && w2 && w3 && w4 ? "ok" : "写入失败") + " -> " +
                 dumpDir);
        } else {
            info("dump step0 失败: " + e0);
        }
    }

    engine::release_qwen4exp_weights(fx.pool, &weights);
}


// ===========================================================================
// K02：speculative_draft（只读投机草稿 + 零占位上下文行）
// ===========================================================================
void testSpeculativeDraftPad() {
    SynthModel m;
    buildSynthModel(&m);
    SynthTarget target;
    engine::DFlashTargetHooks hooks = synthHooks(&target, m);
    engine::Qwen4expPlan plan;
    std::vector<std::int32_t> toks = {1, 2, 3};
    engine::PromptState st{toks, 0, 3};
    engine::DFlashDraftSource src(engine::DFlashDraftConfig{std::string(), 0, false});
    std::string err;
    bool ok = src.attach_weights(m.cfg, &m.weights, &err) &&
              src.append_context_features(m.ctxFeats.data(), 3, 0, &err);
    if (!ok) {
        report("speculative_equals_draft_at_ctx_len", false, "准备失败: " + err);
        return;
    }
    src.set_target_hooks(hooks);
    src.set_anchor_token(11, 3);
    const engine::DraftBlock base = src.draft(st, plan);
    // pad_rows == 0（position_hat == context_length）：与 draft() 逐位相同。
    const engine::DraftBlock same = src.speculative_draft(3, 11);
    report("speculative_equals_draft_at_ctx_len",
           !isEmptyBlock(base) && sameBlock(base, same) && src.forward().context_length() == 3,
           "speculative_draft(ctx_len) != draft()");
    // 零占位两行（position_hat = ctx_len + 2）：确定性、只读（上下文长度/锚点/draft() 不变）、
    // 首 token = 传入的 anchor_hat。
    const std::int32_t anchorHat = base.tokens.size() > 2 ? base.tokens[2] : 11;
    const engine::DraftBlock p1 = src.speculative_draft(5, anchorHat);
    const engine::DraftBlock p2 = src.speculative_draft(5, anchorHat);
    const engine::DraftBlock baseAgain = src.draft(st, plan);
    report("speculative_pad_readonly_deterministic",
           !isEmptyBlock(p1) && sameBlock(p1, p2) && sameBlock(base, baseAgain) &&
               p1.tokens[0] == anchorHat && src.forward().context_length() == 3,
           "pad 投机草稿不确定/改了源状态");
    // 拒收路径：position_hat < ctx_len、anchor 越界 → 空块。
    const bool rejectPos = isEmptyBlock(src.speculative_draft(2, 11));
    const bool rejectAnchor = isEmptyBlock(src.speculative_draft(5, -1)) &&
                              isEmptyBlock(src.speculative_draft(5, m.cfg.vocab_size + 1));
    report("speculative_reject_paths", rejectPos && rejectAnchor,
           "position 落后/anchor 越界未拒收");
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("[qwen4exp_draft_dflash_selftest] I05 DFlash2 feature/block-prediction selftest\n");
    testConfigParse();
    testFcProjectionBitwise();
    testSyntheticForwardGolden();
    testMaskAndTail();
    testContextChunking();
    testDraftSourceContract();
    testCoexistWithLookup();
    testSourceScan();
    testRealConfigAndWeights();
    testRealLayerKinds();
    testRealModel();
    testSpeculativeDraftPad();
    std::printf("[qwen4exp_draft_dflash_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
