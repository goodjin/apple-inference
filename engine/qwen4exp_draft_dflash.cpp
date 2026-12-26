// engine/qwen4exp_draft_dflash.cpp —— I05：DFlash2 特征提取、块预测与草稿源实现。
//
// 口径与算法说明见 qwen4exp_draft_dflash.hpp 文件头（模型实情对照 sglang
// DFlash2DraftModel / dflash_worker_v2）。本实现纯 CPU：不链 runtime/Metal、不写
// 输出/日志/文件，只用标准库与 compiler/json（读 config.json / safetensors 头）。
#include "qwen4exp_draft_dflash.hpp"

#include "json.hpp"
#include "qwen4exp.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <utility>

namespace engine {
namespace {

// ---------------------------------------------------------------------------
// 基础工具
// ---------------------------------------------------------------------------

float bf16ToF32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float fp16ToF32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) {
            std::uint32_t u = sign;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        }
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign != 0 ? -v : v;
    }
    std::uint32_t u = 0;
    if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float tensorAt(const DFlashTensor& t, std::uint64_t idx) {
    if (t.dtype == DFlashDtype::F32) {
        float v = 0.0f;
        std::memcpy(&v, t.data + idx * 4u, sizeof(v));
        return v;
    }
    std::uint16_t b = 0;
    std::memcpy(&b, t.data + idx * 2u, sizeof(b));
    return bf16ToF32(b);
}

// y[r] = Σ_c w[r, c] * x[c]（w 行主序 [rows, cols]；F32 累加，c 升序）。
void matvec(const DFlashTensor& w, std::uint32_t rows, std::uint32_t cols, const float* x,
            float* y) {
    if (w.dtype == DFlashDtype::F32) {
        const float* wp = reinterpret_cast<const float*>(w.data);
        for (std::uint32_t r = 0; r < rows; ++r) {
            const float* row = wp + static_cast<std::size_t>(r) * cols;
            float acc = 0.0f;
            for (std::uint32_t c = 0; c < cols; ++c) acc += row[c] * x[c];
            y[r] = acc;
        }
    } else {
        const std::uint16_t* wp = reinterpret_cast<const std::uint16_t*>(w.data);
        for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint16_t* row = wp + static_cast<std::size_t>(r) * cols;
            float acc = 0.0f;
            for (std::uint32_t c = 0; c < cols; ++c) acc += bf16ToF32(row[c]) * x[c];
            y[r] = acc;
        }
    }
}

// 批量：x [T, cols] → y [T, rows]。
void matmulRows(const DFlashTensor& w, std::uint32_t rows, std::uint32_t cols, const float* x,
                std::uint32_t T, float* y) {
    for (std::uint32_t t = 0; t < T; ++t) {
        matvec(w, rows, cols, x + static_cast<std::size_t>(t) * cols,
               y + static_cast<std::size_t>(t) * rows);
    }
}

// RMSNorm：out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]（F32 累加）。
void rmsnorm(const float* x, const float* w, std::uint32_t n, float eps, float* out) {
    float ss = 0.0f;
    for (std::uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (std::uint32_t i = 0; i < n; ++i) out[i] = x[i] * scale * w[i];
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

// NeoX 风格 rope（rope_is_neox_style=true）：每头旋转半维配对 (i, i+half)。
void ropeNeox(float* vec, std::uint32_t n_heads, std::uint32_t head_dim, std::uint32_t position,
              float theta) {
    const std::uint32_t half = head_dim / 2u;
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        float* v = vec + static_cast<std::size_t>(h) * head_dim;
        for (std::uint32_t i = 0; i < half; ++i) {
            const float inv =
                1.0f / std::pow(theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(position) * inv;
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            const float x0 = v[i];
            const float x1 = v[i + half];
            v[i] = x0 * c - x1 * s;
            v[i + half] = x1 * c + x0 * s;
        }
    }
}

// 分组动态深度卷积（sglang `dflash.py::_grouped_conv`）：输入 x [T, H]，proj 为
// kernel_projection 的输出 [T, 2, taps, num_groups]（每行 2*taps*num_groups 个值），
// base 为 [2, taps, H]（side=0 用于 prepare，side=1 用于 finish）。
//   out[t, g, j] = Σ_tap (base[side, tap, g*gs+j] + proj[t, side, tap, g]) *
//                  (t >= tap 且 (t % block_size) >= tap ? x[t-tap, g, j] : 0)
// 取位口径核对（I05 复核）：sglang `_grouped_conv` 是「零填充移位
// `F.pad(blocks[:-tap])` + `position = t % block_size >= tap` 掩码」；z-lab
// `model.py::_grouped_dynamic_convolve` 与 strata `dflash2_ref.py::conv` 是纯零填充
// 移位（不取模）。草稿前向恒为单块 T == block_size，此时 t % block_size == t，
// 两种写法逐位等价；本实现按 sglang 形式（T <= block_size 时等价于零填充移位）。
void groupedConv(const float* x, const float* proj, const DFlashTensor& base, std::uint32_t side,
                 std::uint32_t T, std::uint32_t H, std::uint32_t num_groups,
                 std::uint32_t group_size, std::uint32_t taps, std::uint32_t block_size,
                 float* out) {
    for (std::uint32_t t = 0; t < T; ++t) {
        const std::uint32_t pos = (block_size != 0 && (block_size & (block_size - 1u)) == 0u)
                                      ? (t & (block_size - 1u))
                                      : (block_size != 0 ? (t % block_size) : t);
        for (std::uint32_t g = 0; g < num_groups; ++g) {
            const std::size_t projRow =
                (static_cast<std::size_t>(t) * 2u + side) * taps * num_groups;
            for (std::uint32_t j = 0; j < group_size; ++j) {
                const std::uint32_t ch = g * group_size + j;
                float acc = 0.0f;
                for (std::uint32_t tap = 0; tap < taps; ++tap) {
                    if (pos < tap || t < tap) continue;
                    const float b = tensorAt(
                        base, (static_cast<std::uint64_t>(side) * taps + tap) * H + ch);
                    const float coeff = b + proj[projRow + static_cast<std::size_t>(tap) * num_groups + g];
                    acc += coeff * x[static_cast<std::size_t>(t - tap) * H + ch];
                }
                out[static_cast<std::size_t>(t) * H + ch] = acc;
            }
        }
    }
}

// 确定性 top-k：logit 降序，平局取较小 id。vals 为变换后的 unary logits。
void topK(const float* logits, std::uint32_t vocab, std::uint32_t k,
          std::vector<std::int32_t>* ids, std::vector<float>* vals) {
    std::vector<std::uint32_t> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0u);
    auto better = [&](std::uint32_t a, std::uint32_t b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    };
    const std::size_t kk = std::min<std::size_t>(k, vocab);
    std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kk), idx.end(), better);
    std::sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kk), better);
    ids->resize(kk);
    vals->resize(kk);
    for (std::size_t i = 0; i < kk; ++i) {
        (*ids)[i] = static_cast<std::int32_t>(idx[i]);
        (*vals)[i] = logits[idx[i]];
    }
}

bool fail(std::string* err, std::string msg) {
    if (err != nullptr) *err = std::move(msg);
    return false;
}

std::string shapeStr(const std::vector<std::uint32_t>& s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (i != 0) out += ",";
        out += std::to_string(s[i]);
    }
    out += "]";
    return out;
}

// ---------------------------------------------------------------------------
// config.json 解析（compiler/json）
// ---------------------------------------------------------------------------

bool readFileText(const std::string& path, std::string* out, std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(err, "无法打开文件: " + path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) return fail(err, "读取失败: " + path);
    *out = std::move(text);
    return true;
}

bool getU32(const compiler::json::Value& obj, const char* key, std::uint32_t* out,
            std::string* err) {
    const compiler::json::Value* v = obj.find(key);
    if (v == nullptr || !v->isNumber() || !v->isInteger || v->intValue < 0 ||
        v->intValue > 0xFFFFFFFFll) {
        return fail(err, std::string("config 字段缺失或非法: ") + key);
    }
    *out = static_cast<std::uint32_t>(v->intValue);
    return true;
}

bool getF32(const compiler::json::Value& obj, const char* key, float* out, std::string* err) {
    const compiler::json::Value* v = obj.find(key);
    if (v == nullptr || !v->isNumber()) {
        return fail(err, std::string("config 字段缺失或非法: ") + key);
    }
    *out = static_cast<float>(v->numberValue);
    return true;
}

bool getBool(const compiler::json::Value& obj, const char* key, bool* out, std::string* err) {
    const compiler::json::Value* v = obj.find(key);
    if (v == nullptr || !v->isBool()) {
        return fail(err, std::string("config 字段缺失或非法: ") + key);
    }
    *out = v->boolValue;
    return true;
}

// 数值区大小（元素数 × 类型字节数）。
std::uint64_t elemBytes(DFlashDtype dt) { return dt == DFlashDtype::F32 ? 4u : 2u; }

}  // namespace

// ---------------------------------------------------------------------------
// DFlashTensor / DFlashWeights 小工具
// ---------------------------------------------------------------------------

std::uint64_t DFlashTensor::elements() const {
    std::uint64_t n = 1;
    for (std::uint32_t d : shape) n *= d;
    return n;
}

const DFlashTensor* DFlashWeights::find(std::string_view name) const {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

void DFlashWeights::clear() {
    tensors.clear();
    storage.clear();
    storage.shrink_to_fit();
}

// ---------------------------------------------------------------------------
// 配置：校验 / 解析 / 加载
// ---------------------------------------------------------------------------

bool dflash_model_config_valid(const DFlashModelConfig& cfg, std::string* reason) {
    auto bad = [&](const std::string& msg) {
        if (reason != nullptr) *reason = msg;
        return false;
    };
    if (cfg.hidden_size == 0 || cfg.vocab_size == 0 || cfg.num_layers == 0 ||
        cfg.intermediate_size == 0) {
        return bad("hidden/vocab/layers/intermediate 必须 > 0");
    }
    if (cfg.num_attention_heads == 0 || cfg.num_key_value_heads == 0 || cfg.head_dim == 0) {
        return bad("attention 头数/head_dim 必须 > 0");
    }
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
        return bad("num_attention_heads 必须被 num_key_value_heads 整除");
    }
    if (cfg.num_attention_heads * cfg.head_dim != cfg.hidden_size) {
        return bad("num_attention_heads * head_dim 必须等于 hidden_size");
    }
    if (cfg.block_size < 2 || cfg.block_size > 64) return bad("block_size 必须在 [2, 64]");
    if (cfg.target_layer_ids.size() != cfg.num_layers) {
        return bad("target_layer_ids 数量必须等于 num_layers（每层一个特征层）");
    }
    for (std::uint32_t id : cfg.target_layer_ids) {
        if (id >= 1024) return bad("target_layer_ids 越界（>= 1024）");
    }
    if (cfg.mask_token_id >= cfg.vocab_size) return bad("mask_token_id 必须 < vocab_size");
    if (cfg.conv_kernel_size == 0 || cfg.conv_kernel_size > 8) {
        return bad("conv_kernel_size 必须在 [1, 8]");
    }
    if (cfg.conv_group_size == 0 || cfg.hidden_size % cfg.conv_group_size != 0) {
        return bad("conv_group_size 必须整除 hidden_size");
    }
    if (cfg.selector_rank == 0) return bad("selector_rank 必须 > 0");
    if (cfg.selector_top_k == 0 || cfg.selector_top_k > cfg.vocab_size) {
        return bad("selector_top_k 必须在 [1, vocab_size]");
    }
    if (!(cfg.rms_norm_eps > 0.0f)) return bad("rms_norm_eps 必须 > 0");
    if (!(cfg.rope_theta > 0.0f)) return bad("rope_theta 必须 > 0");
    if (cfg.sliding_window == 0 || cfg.sliding_window < cfg.block_size) {
        return bad("sliding_window 必须 >= block_size");
    }
    if (!cfg.is_causal) return bad("is_causal 必须为 true（块内因果）");
    if (!(cfg.output_multiplier > 0.0f) || !std::isfinite(cfg.output_multiplier)) {
        return bad("output_multiplier 必须为正有限值");
    }
    if (cfg.final_logit_softcapping_enabled &&
        !(cfg.final_logit_softcapping > 0.0f && std::isfinite(cfg.final_logit_softcapping))) {
        return bad("final_logit_softcapping 非法");
    }
    if (cfg.has_embed_tokens) {
        return bad("has_embed_tokens=true 不支持（DFlash2 复用主模型 embedding）");
    }
    if (!cfg.projector_type.empty()) {
        return bad("projector_type 必须为空/null（DFlash2 用 fc）");
    }
    if (reason != nullptr) reason->clear();
    return true;
}

bool dflash_parse_config_json(std::string_view text, DFlashModelConfig* out, std::string* err) {
    if (out == nullptr) return fail(err, "out 为空");
    compiler::json::Value root;
    const compiler::json::ParseStatus ps = compiler::json::parse(text, &root);
    if (!ps.ok || !root.isObject()) {
        return fail(err, "config.json 解析失败: " + ps.message);
    }
    DFlashModelConfig cfg;
    if (!getU32(root, "hidden_size", &cfg.hidden_size, err)) return false;
    if (!getU32(root, "vocab_size", &cfg.vocab_size, err)) return false;
    if (!getU32(root, "num_hidden_layers", &cfg.num_layers, err)) return false;
    if (!getU32(root, "intermediate_size", &cfg.intermediate_size, err)) return false;
    if (!getU32(root, "num_attention_heads", &cfg.num_attention_heads, err)) return false;
    if (!getU32(root, "num_key_value_heads", &cfg.num_key_value_heads, err)) return false;
    if (!getU32(root, "head_dim", &cfg.head_dim, err)) return false;
    if (!getF32(root, "rms_norm_eps", &cfg.rms_norm_eps, err)) return false;
    if (!getF32(root, "rope_theta", &cfg.rope_theta, err)) return false;
    if (!getU32(root, "sliding_window", &cfg.sliding_window, err)) return false;
    if (!getBool(root, "is_causal", &cfg.is_causal, err)) return false;
    if (!getU32(root, "block_size", &cfg.block_size, err)) return false;
    if (const compiler::json::Value* v = root.find("has_embed_tokens")) {
        if (!v->isBool()) return fail(err, "has_embed_tokens 必须为 bool");
        cfg.has_embed_tokens = v->boolValue;
    }
    if (const compiler::json::Value* v = root.find("layer_types")) {
        if (!v->isArray()) return fail(err, "layer_types 必须为数组");
        for (const auto& lt : v->arrayValue) {
            if (!lt.isString() || lt.stringValue != "sliding_attention") {
                return fail(err, "layer_types 只支持全 sliding_attention");
            }
        }
    }
    const compiler::json::Value* dc = root.find("dflash_config");
    if (dc == nullptr || !dc->isObject()) return fail(err, "缺 dflash_config 对象");
    {
        std::uint32_t bs = 0;
        if (!getU32(*dc, "block_size", &bs, err)) return false;
        if (bs != cfg.block_size) {
            return fail(err, "block_size 不一致：顶层 " + std::to_string(cfg.block_size) +
                                 " vs dflash_config " + std::to_string(bs));
        }
        const compiler::json::Value* tl = dc->find("target_layer_ids");
        if (tl == nullptr || !tl->isArray() || tl->arrayValue.empty()) {
            return fail(err, "缺 dflash_config.target_layer_ids");
        }
        cfg.target_layer_ids.clear();
        for (const auto& v : tl->arrayValue) {
            if (!v.isNumber() || !v.isInteger || v.intValue < 0 || v.intValue > 1023) {
                return fail(err, "target_layer_ids 元素非法");
            }
            cfg.target_layer_ids.push_back(static_cast<std::uint32_t>(v.intValue));
        }
        if (!getU32(*dc, "mask_token_id", &cfg.mask_token_id, err)) return false;
        if (!getU32(*dc, "conv_kernel_size", &cfg.conv_kernel_size, err)) return false;
        if (!getU32(*dc, "conv_group_size", &cfg.conv_group_size, err)) return false;
        if (!getU32(*dc, "selector_rank", &cfg.selector_rank, err)) return false;
        if (!getU32(*dc, "selector_top_k", &cfg.selector_top_k, err)) return false;
        if (!getF32(*dc, "output_multiplier", &cfg.output_multiplier, err)) return false;
        if (const compiler::json::Value* sc = dc->find("final_logit_softcapping")) {
            if (!sc->isNull()) {
                if (!sc->isNumber()) return fail(err, "final_logit_softcapping 必须为 null 或数");
                cfg.final_logit_softcapping_enabled = true;
                cfg.final_logit_softcapping = static_cast<float>(sc->numberValue);
            }
        }
        if (const compiler::json::Value* pt = dc->find("projector_type")) {
            if (!pt->isNull()) {
                if (!pt->isString() || !pt->stringValue.empty()) {
                    return fail(err, "projector_type 只支持 null（DFlash2 用 fc）");
                }
                cfg.projector_type = pt->stringValue;
            }
        }
        if (const compiler::json::Value* am = dc->find("attention_mode")) {
            if (!am->isString() || am->stringValue != "gqa") {
                return fail(err, "attention_mode 只支持 gqa");
            }
        }
    }
    std::string why;
    if (!dflash_model_config_valid(cfg, &why)) return fail(err, "config 校验失败: " + why);
    *out = std::move(cfg);
    if (err != nullptr) err->clear();
    return true;
}

bool load_dflash_config(const std::string& model_dir, DFlashModelConfig* out, std::string* err) {
    std::string text;
    if (!readFileText(model_dir + "/config.json", &text, err)) return false;
    return dflash_parse_config_json(text, out, err);
}

// ---------------------------------------------------------------------------
// safetensors 加载与权重校验
// ---------------------------------------------------------------------------

namespace {

bool expectTensor(const DFlashWeights& w, const std::string& name,
                  const std::vector<std::uint32_t>& shape, std::string* err) {
    const DFlashTensor* t = w.find(name);
    if (t == nullptr) return fail(err, "缺张量: " + name);
    if (t->dtype != DFlashDtype::F32 && t->dtype != DFlashDtype::BF16) {
        return fail(err, "张量类型不支持（只收 F32/BF16）: " + name);
    }
    if (t->shape != shape) {
        return fail(err, "张量形状不符: " + name + " 实为 " + shapeStr(t->shape) + "，期望 " +
                             shapeStr(shape));
    }
    if (t->bytes != t->elements() * elemBytes(t->dtype) || t->data == nullptr) {
        return fail(err, "张量数据区大小不符: " + name);
    }
    return true;
}

}  // namespace

namespace {

bool validateWeightsAgainst(const DFlashModelConfig& c, const DFlashWeights& w,
                            std::string* err) {
    std::string why;
    if (!dflash_model_config_valid(c, &why)) return fail(err, "配置非法: " + why);
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t qDim = c.num_attention_heads * c.head_dim;
    const std::uint32_t kvDim = c.num_key_value_heads * c.head_dim;
    const std::uint32_t inter = c.intermediate_size;
    const std::uint32_t numGroups = H / c.conv_group_size;
    const std::uint32_t convProjRows = 2u * c.conv_kernel_size * numGroups;
    const std::uint32_t featDim = static_cast<std::uint32_t>(c.target_layer_ids.size()) * H;
    if (!expectTensor(w, "fc.weight", {H, featDim}, err)) return false;
    if (!expectTensor(w, "hidden_norm.weight", {H}, err)) return false;
    if (!expectTensor(w, "norm.weight", {H}, err)) return false;
    if (!expectTensor(w, "candidate_selector.hidden_projection.weight", {c.selector_rank, H},
                      err)) {
        return false;
    }
    if (!expectTensor(w, "candidate_selector.predecessor_codebook", {c.vocab_size, c.selector_rank},
                      err)) {
        return false;
    }
    if (!expectTensor(w, "candidate_selector.successor_codebook", {c.vocab_size, c.selector_rank},
                      err)) {
        return false;
    }
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        if (!expectTensor(w, p + "input_layernorm.weight", {H}, err)) return false;
        if (!expectTensor(w, p + "post_attention_layernorm.weight", {H}, err)) return false;
        if (!expectTensor(w, p + "self_attn.q_proj.weight", {qDim, H}, err)) return false;
        if (!expectTensor(w, p + "self_attn.k_proj.weight", {kvDim, H}, err)) return false;
        if (!expectTensor(w, p + "self_attn.v_proj.weight", {kvDim, H}, err)) return false;
        if (!expectTensor(w, p + "self_attn.o_proj.weight", {H, qDim}, err)) return false;
        if (!expectTensor(w, p + "self_attn.q_norm.weight", {c.head_dim}, err)) return false;
        if (!expectTensor(w, p + "self_attn.k_norm.weight", {c.head_dim}, err)) return false;
        if (!expectTensor(w, p + "mlp.gate_proj.weight", {inter, H}, err)) return false;
        if (!expectTensor(w, p + "mlp.up_proj.weight", {inter, H}, err)) return false;
        if (!expectTensor(w, p + "mlp.down_proj.weight", {H, inter}, err)) return false;
        if (!expectTensor(w, p + "attention_conv.base_kernel", {2, c.conv_kernel_size, H}, err)) {
            return false;
        }
        if (!expectTensor(w, p + "attention_conv.kernel_projection.weight", {convProjRows, H},
                          err)) {
            return false;
        }
        if (!expectTensor(w, p + "mlp_conv.base_kernel", {2, c.conv_kernel_size, H}, err)) {
            return false;
        }
        if (!expectTensor(w, p + "mlp_conv.kernel_projection.weight", {convProjRows, H}, err)) {
            return false;
        }
    }
    if (err != nullptr) err->clear();
    return true;
}

}  // namespace

bool dflash_validate_weights(const DFlashWeights& w, std::string* err) {
    return validateWeightsAgainst(w.config, w, err);
}

bool load_dflash_weights(const std::string& model_dir, DFlashWeights* out, std::string* err) {
    if (out == nullptr) return fail(err, "out 为空");
    out->clear();
    DFlashModelConfig cfg;
    if (!load_dflash_config(model_dir, &cfg, err)) return false;

    const std::string path = model_dir + "/model.safetensors";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return fail(err, "无法打开: " + path);
    const std::streamoff fileSize = in.tellg();
    if (fileSize < 8) return fail(err, "safetensors 文件过短: " + path);
    in.seekg(0, std::ios::beg);
    std::uint8_t lenBytes[8] = {0};
    in.read(reinterpret_cast<char*>(lenBytes), 8);
    std::uint64_t headerLen = 0;
    for (int i = 7; i >= 0; --i) headerLen = (headerLen << 8) | lenBytes[i];
    if (headerLen == 0 || headerLen > 64ull * 1024ull * 1024ull ||
        static_cast<std::uint64_t>(fileSize) < 8ull + headerLen) {
        return fail(err, "safetensors 头长度非法: " + path);
    }
    std::string header(static_cast<std::size_t>(headerLen), '\0');
    in.read(header.data(), static_cast<std::streamsize>(headerLen));
    if (!in) return fail(err, "读取 safetensors 头失败: " + path);
    compiler::json::Value root;
    const compiler::json::ParseStatus ps = compiler::json::parse(header, &root);
    if (!ps.ok || !root.isObject()) {
        return fail(err, "safetensors 头 JSON 解析失败: " + ps.message);
    }
    const std::uint64_t dataBase = 8ull + headerLen;
    const std::uint64_t dataSize = static_cast<std::uint64_t>(fileSize) - dataBase;

    DFlashWeights w;
    w.config = cfg;
    w.storage.resize(static_cast<std::size_t>(dataSize));
    in.seekg(static_cast<std::streamoff>(dataBase), std::ios::beg);
    if (dataSize > 0) {
        in.read(reinterpret_cast<char*>(w.storage.data()), static_cast<std::streamsize>(dataSize));
        if (!in) return fail(err, "读取 safetensors 数据区失败: " + path);
    }
    for (const auto& kv : root.objectValue) {
        if (kv.first == "__metadata__") continue;
        const compiler::json::Value& v = kv.second;
        if (!v.isObject()) return fail(err, "safetensors 条目非法: " + kv.first);
        const compiler::json::Value* dt = v.find("dtype");
        const compiler::json::Value* shp = v.find("shape");
        const compiler::json::Value* off = v.find("data_offsets");
        if (dt == nullptr || !dt->isString() || shp == nullptr || !shp->isArray() || off == nullptr ||
            !off->isArray() || off->arrayValue.size() != 2) {
            return fail(err, "safetensors 条目字段缺失: " + kv.first);
        }
        DFlashTensor t;
        t.name = kv.first;
        if (dt->stringValue == "F32") {
            t.dtype = DFlashDtype::F32;
        } else if (dt->stringValue == "BF16") {
            t.dtype = DFlashDtype::BF16;
        } else {
            return fail(err, "safetensors dtype 不支持（只收 F32/BF16）: " + kv.first + " " +
                                 dt->stringValue);
        }
        for (const auto& d : shp->arrayValue) {
            if (!d.isNumber() || !d.isInteger || d.intValue < 0 || d.intValue > 0xFFFFFFFFll) {
                return fail(err, "safetensors shape 非法: " + kv.first);
            }
            t.shape.push_back(static_cast<std::uint32_t>(d.intValue));
        }
        const auto& o = off->arrayValue;
        if (!o[0].isNumber() || !o[1].isNumber() || !o[0].isInteger || !o[1].isInteger ||
            o[0].intValue < 0 || o[1].intValue < o[0].intValue ||
            static_cast<std::uint64_t>(o[1].intValue) > dataSize) {
            return fail(err, "safetensors data_offsets 非法: " + kv.first);
        }
        t.data = w.storage.data() + static_cast<std::size_t>(o[0].intValue);
        t.bytes = static_cast<std::uint64_t>(o[1].intValue - o[0].intValue);
        if (t.bytes != t.elements() * elemBytes(t.dtype)) {
            return fail(err, "safetensors 数据区大小与形状不符: " + kv.first);
        }
        w.tensors.push_back(std::move(t));
    }
    if (!dflash_validate_weights(w, err)) return false;
    *out = std::move(w);
    if (err != nullptr) err->clear();
    return true;
}

// ---------------------------------------------------------------------------
// 主模型复用钩子（token_embd / output 主机指针）
// ---------------------------------------------------------------------------

namespace {

bool qwen4expEmbedRow(void* ctx, std::int32_t tokenId, float* out) {
    auto* t = static_cast<DFlashQwen4expTarget*>(ctx);
    if (t == nullptr || t->weights == nullptr || out == nullptr) return false;
    const Qwen4expWeights& w = *t->weights;
    if (tokenId < 0 || static_cast<std::uint32_t>(tokenId) >= t->vocab) return false;
    if (w.token_embd_host == nullptr) return false;
    const std::uint8_t* rp =
        w.token_embd_host + static_cast<std::uint64_t>(tokenId) * w.token_embd_row_bytes;
    const std::uint32_t H = t->hidden;
    if (w.token_embd_dtype == WeightDtype::Q8_0) {
        const std::uint32_t blocks = H / 32u;
        for (std::uint32_t b = 0; b < blocks; ++b) {
            const std::uint8_t* p = rp + static_cast<std::size_t>(b) * 34u;
            const float d = fp16ToF32(static_cast<std::uint16_t>(p[0]) |
                                      (static_cast<std::uint16_t>(p[1]) << 8));
            const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + 2);
            for (std::uint32_t j = 0; j < 32u; ++j) {
                out[b * 32u + j] = static_cast<float>(q[j]) * d;
            }
        }
        return true;
    }
    if (w.token_embd_dtype == WeightDtype::F32) {
        std::memcpy(out, rp, static_cast<std::size_t>(H) * sizeof(float));
        return true;
    }
    return false;
}

bool qwen4expLmHead(void* ctx, const float* hidden, float* logits) {
    auto* t = static_cast<DFlashQwen4expTarget*>(ctx);
    if (t == nullptr || t->weights == nullptr || hidden == nullptr || logits == nullptr) {
        return false;
    }
    const Qwen4expWeights& w = *t->weights;
    if (w.output_host == nullptr) return false;
    const std::uint32_t H = t->hidden;
    const std::uint32_t V = t->vocab;
    if (w.output_dtype == WeightDtype::Q8_0) {
        const std::uint32_t blocks = H / 32u;
        for (std::uint32_t r = 0; r < V; ++r) {
            const std::uint8_t* rp =
                w.output_host + static_cast<std::uint64_t>(r) * w.output_row_bytes;
            float acc = 0.0f;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = rp + static_cast<std::size_t>(b) * 34u;
                const float d = fp16ToF32(static_cast<std::uint16_t>(p[0]) |
                                          (static_cast<std::uint16_t>(p[1]) << 8));
                const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + 2);
                const float* h = hidden + b * 32u;
                for (std::uint32_t j = 0; j < 32u; ++j) {
                    acc += (static_cast<float>(q[j]) * d) * h[j];
                }
            }
            logits[r] = acc;
        }
        return true;
    }
    if (w.output_dtype == WeightDtype::F32) {
        const float* wp = reinterpret_cast<const float*>(w.output_host);
        for (std::uint32_t r = 0; r < V; ++r) {
            const float* row = wp + static_cast<std::size_t>(r) * H;
            float acc = 0.0f;
            for (std::uint32_t c = 0; c < H; ++c) acc += row[c] * hidden[c];
            logits[r] = acc;
        }
        return true;
    }
    return false;
}

}  // namespace

void dflash_target_hooks_qwen4exp(const Qwen4expWeights& weights, std::uint32_t hidden,
                                  std::uint32_t vocab, DFlashQwen4expTarget* out_ctx,
                                  DFlashTargetHooks* out_hooks) {
    if (out_ctx != nullptr) {
        out_ctx->weights = &weights;
        out_ctx->hidden = hidden;
        out_ctx->vocab = vocab;
    }
    if (out_hooks != nullptr) {
        out_hooks->ctx = out_ctx;
        out_hooks->embed_row = &qwen4expEmbedRow;
        out_hooks->lm_head = &qwen4expLmHead;
    }
}

// ---------------------------------------------------------------------------
// 特征投影：concat → fc → hidden_norm
// ---------------------------------------------------------------------------

bool dflash_project_features(const DFlashModelConfig& cfg, const DFlashTensor& fc,
                             const DFlashTensor& hidden_norm, const float* concat_features,
                             std::uint32_t tokens, float* out_hidden, std::string* err) {
    if (concat_features == nullptr || out_hidden == nullptr) return fail(err, "输入/输出为空");
    if (tokens == 0) return fail(err, "tokens 必须 >= 1");
    const std::uint32_t H = cfg.hidden_size;
    const std::uint32_t featDim = static_cast<std::uint32_t>(cfg.target_layer_ids.size()) * H;
    if (fc.shape.size() != 2 || fc.shape[0] != H || fc.shape[1] != featDim) {
        return fail(err, "fc.weight 形状不符: 实为 " + shapeStr(fc.shape) + "，期望 " +
                             shapeStr({H, featDim}));
    }
    if (hidden_norm.shape.size() != 1 || hidden_norm.shape[0] != H) {
        return fail(err, "hidden_norm.weight 形状不符: 实为 " + shapeStr(hidden_norm.shape));
    }
    if (fc.dtype != DFlashDtype::F32 && fc.dtype != DFlashDtype::BF16) {
        return fail(err, "fc.weight 类型不支持");
    }
    if (hidden_norm.dtype != DFlashDtype::F32 && hidden_norm.dtype != DFlashDtype::BF16) {
        return fail(err, "hidden_norm.weight 类型不支持");
    }
    std::vector<float> w(H);
    for (std::uint32_t i = 0; i < H; ++i) w[i] = tensorAt(hidden_norm, i);
    std::vector<float> raw(H);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const float* x = concat_features + static_cast<std::size_t>(t) * featDim;
        matvec(fc, H, featDim, x, raw.data());
        rmsnorm(raw.data(), w.data(), H, cfg.rms_norm_eps,
                out_hidden + static_cast<std::size_t>(t) * H);
    }
    if (err != nullptr) err->clear();
    return true;
}

// ---------------------------------------------------------------------------
// DFlashForward
// ---------------------------------------------------------------------------

bool DFlashForward::init(const DFlashModelConfig& cfg, const DFlashWeights* w, std::string* err) {
    bound_ = false;
    if (w == nullptr) return fail(err, "权重为空");
    if (!validateWeightsAgainst(cfg, *w, err)) return false;
    cfg_ = cfg;
    w_ = w;
    fc_ = w->find("fc.weight");
    hidden_norm_ = w->find("hidden_norm.weight");
    norm_ = w->find("norm.weight");
    selector_hidden_projection_ = w->find("candidate_selector.hidden_projection.weight");
    selector_predecessor_ = w->find("candidate_selector.predecessor_codebook");
    selector_successor_ = w->find("candidate_selector.successor_codebook");
    layers_.clear();
    layers_.resize(cfg_.num_layers);
    for (std::uint32_t i = 0; i < cfg_.num_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        LayerTensors& L = layers_[i];
        L.input_layernorm = w->find(p + "input_layernorm.weight");
        L.post_attention_layernorm = w->find(p + "post_attention_layernorm.weight");
        L.q_proj = w->find(p + "self_attn.q_proj.weight");
        L.k_proj = w->find(p + "self_attn.k_proj.weight");
        L.v_proj = w->find(p + "self_attn.v_proj.weight");
        L.o_proj = w->find(p + "self_attn.o_proj.weight");
        L.q_norm = w->find(p + "self_attn.q_norm.weight");
        L.k_norm = w->find(p + "self_attn.k_norm.weight");
        L.gate_proj = w->find(p + "mlp.gate_proj.weight");
        L.up_proj = w->find(p + "mlp.up_proj.weight");
        L.down_proj = w->find(p + "mlp.down_proj.weight");
        L.attn_conv_base = w->find(p + "attention_conv.base_kernel");
        L.attn_conv_proj = w->find(p + "attention_conv.kernel_projection.weight");
        L.mlp_conv_base = w->find(p + "mlp_conv.base_kernel");
        L.mlp_conv_proj = w->find(p + "mlp_conv.kernel_projection.weight");
        if (L.input_layernorm == nullptr || L.post_attention_layernorm == nullptr ||
            L.q_proj == nullptr || L.k_proj == nullptr || L.v_proj == nullptr ||
            L.o_proj == nullptr || L.q_norm == nullptr || L.k_norm == nullptr ||
            L.gate_proj == nullptr || L.up_proj == nullptr || L.down_proj == nullptr ||
            L.attn_conv_base == nullptr || L.attn_conv_proj == nullptr ||
            L.mlp_conv_base == nullptr || L.mlp_conv_proj == nullptr) {
            return fail(err, "层权重张量缺失: layer " + std::to_string(i));
        }
    }
    ctx_k_.assign(cfg_.num_layers, {});
    ctx_v_.assign(cfg_.num_layers, {});
    ctx_len_ = 0;
    bound_ = true;
    if (err != nullptr) err->clear();
    return true;
}

bool DFlashForward::project_features(const float* concat_features, std::uint32_t tokens,
                                     float* out_hidden, std::string* err) const {
    if (!bound_) return fail(err, "DFlashForward 未 init");
    return dflash_project_features(cfg_, *fc_, *hidden_norm_, concat_features, tokens, out_hidden,
                                   err);
}

void DFlashForward::clear_context() {
    for (auto& v : ctx_k_) v.clear();
    for (auto& v : ctx_v_) v.clear();
    ctx_len_ = 0;
}

bool DFlashForward::append_context(const float* concat_features, std::uint32_t tokens,
                                   std::uint32_t pos_start, std::string* err) {
    if (!bound_) return fail(err, "DFlashForward 未 init");
    if (tokens == 0) return fail(err, "tokens 必须 >= 1");
    if (concat_features == nullptr) return fail(err, "concat_features 为空");
    if (pos_start != ctx_len_) {
        return fail(err, "上下文特征位置不连续：pos_start=" + std::to_string(pos_start) +
                             "，期望 " + std::to_string(ctx_len_));
    }
    const std::uint32_t H = cfg_.hidden_size;
    const std::uint32_t nkv = cfg_.num_key_value_heads;
    const std::uint32_t hd = cfg_.head_dim;
    const std::uint32_t kvDim = nkv * hd;
    std::vector<float> ctxHidden(static_cast<std::size_t>(tokens) * H);
    if (!project_features(concat_features, tokens, ctxHidden.data(), err)) return false;
    // 先在临时区算完所有层，成功后再一次性提交（失败不改变上下文状态）。
    std::vector<std::vector<float>> newK(cfg_.num_layers), newV(cfg_.num_layers);
    std::vector<float> kBuf(static_cast<std::size_t>(tokens) * kvDim);
    std::vector<float> vBuf(static_cast<std::size_t>(tokens) * kvDim);
    std::vector<float> normed(hd);
    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const LayerTensors& L = layers_[l];
        matmulRows(*L.k_proj, kvDim, H, ctxHidden.data(), tokens, kBuf.data());
        matmulRows(*L.v_proj, kvDim, H, ctxHidden.data(), tokens, vBuf.data());
        for (std::uint32_t t = 0; t < tokens; ++t) {
            const std::uint32_t pos = pos_start + t;
            float* k = kBuf.data() + static_cast<std::size_t>(t) * kvDim;
            for (std::uint32_t h = 0; h < nkv; ++h) {
                float* kh = k + static_cast<std::size_t>(h) * hd;
                for (std::uint32_t j = 0; j < hd; ++j) normed[j] = tensorAt(*L.k_norm, j);
                rmsnorm(kh, normed.data(), hd, cfg_.rms_norm_eps, kh);
            }
            ropeNeox(k, nkv, hd, pos, cfg_.rope_theta);
        }
        newK[l] = kBuf;
        newV[l] = vBuf;
    }
    const std::size_t oldLen = static_cast<std::size_t>(ctx_len_) * kvDim;
    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        ctx_k_[l].resize(oldLen + static_cast<std::size_t>(tokens) * kvDim);
        ctx_v_[l].resize(oldLen + static_cast<std::size_t>(tokens) * kvDim);
        std::copy(newK[l].begin(), newK[l].end(), ctx_k_[l].begin() + static_cast<std::ptrdiff_t>(oldLen));
        std::copy(newV[l].begin(), newV[l].end(), ctx_v_[l].begin() + static_cast<std::ptrdiff_t>(oldLen));
    }
    ctx_len_ += tokens;
    if (err != nullptr) err->clear();
    return true;
}

bool DFlashForward::forward_block(std::int32_t anchor_token, std::uint32_t position,
                                  const DFlashTargetHooks& hooks, std::vector<float>* out_hidden,
                                  std::string* err, std::uint32_t block_tokens,
                                  std::uint32_t pad_rows) const {
    if (!bound_) return fail(err, "DFlashForward 未 init");
    if (hooks.embed_row == nullptr) return fail(err, "hooks.embed_row 未设");
    if (out_hidden == nullptr) return fail(err, "out_hidden 为空");
    if (anchor_token < 0 || static_cast<std::uint32_t>(anchor_token) >= cfg_.vocab_size) {
        return fail(err, "anchor token 越界");
    }
    // K02：pad_rows 行未知上下文按零占位（要求 position == ctx_len_ + pad_rows）；
    // pad_rows == 0 时即既有检查 position == ctx_len_。
    if (ctx_len_ > 0xFFFFFFFFu - pad_rows || position != ctx_len_ + pad_rows) {
        return fail(err, "position(" + std::to_string(position) + ") != 上下文长度(" +
                             std::to_string(ctx_len_) + ") + pad_rows(" +
                             std::to_string(pad_rows) + ")");
    }
    const std::uint32_t T = block_tokens == 0 ? cfg_.block_size : block_tokens;
    if (T < 2 || T > cfg_.block_size) {
        return fail(err, "block_tokens 必须在 [2, block_size]");
    }
    const std::uint32_t H = cfg_.hidden_size;
    const std::uint32_t nh = cfg_.num_attention_heads;
    const std::uint32_t nkv = cfg_.num_key_value_heads;
    const std::uint32_t hd = cfg_.head_dim;
    const std::uint32_t qDim = nh * hd;
    const std::uint32_t kvDim = nkv * hd;
    const std::uint32_t inter = cfg_.intermediate_size;
    const std::uint32_t numGroups = H / cfg_.conv_group_size;
    const std::uint32_t gs = cfg_.conv_group_size;
    const std::uint32_t taps = cfg_.conv_kernel_size;
    const std::uint32_t convProjDim = 2u * taps * numGroups;
    const float eps = cfg_.rms_norm_eps;
    const std::uint32_t gqaGroup = nh / nkv;

    // 1) 输入块 embedding：[anchor, mask × (block_size-1)]（复用主模型 token_embd）。
    std::vector<float> x(static_cast<std::size_t>(T) * H);
    for (std::uint32_t t = 0; t < T; ++t) {
        const std::int32_t tok =
            (t == 0) ? anchor_token : static_cast<std::int32_t>(cfg_.mask_token_id);
        if (!hooks.embed_row(hooks.ctx, tok, x.data() + static_cast<std::size_t>(t) * H)) {
            return fail(err, "embed_row 失败: token=" + std::to_string(tok));
        }
    }
    std::vector<float> residual(static_cast<std::size_t>(T) * H, 0.0f);
    bool hasResidual = false;
    std::vector<float> h(static_cast<std::size_t>(T) * H);
    std::vector<float> normW(H);
    std::vector<float> proj(static_cast<std::size_t>(T) * convProjDim);
    std::vector<float> conv(static_cast<std::size_t>(T) * H);
    std::vector<float> q(static_cast<std::size_t>(T) * qDim);
    std::vector<float> k(static_cast<std::size_t>(T) * kvDim);
    std::vector<float> v(static_cast<std::size_t>(T) * kvDim);
    std::vector<float> qn(hd);
    std::vector<float> attnOut(static_cast<std::size_t>(T) * qDim);
    std::vector<float> ao(static_cast<std::size_t>(T) * H);
    std::vector<float> gate(static_cast<std::size_t>(T) * inter);
    std::vector<float> up(static_cast<std::size_t>(T) * inter);
    std::vector<float> act(static_cast<std::size_t>(T) * inter);
    std::vector<float> down(static_cast<std::size_t>(T) * H);

    for (std::uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const LayerTensors& L = layers_[l];
        // input_layernorm（Qwen3 风格 fused residual add + norm）
        for (std::uint32_t i = 0; i < H; ++i) normW[i] = tensorAt(*L.input_layernorm, i);
        if (!hasResidual) {
            residual = x;
            hasResidual = true;
            for (std::uint32_t t = 0; t < T; ++t) {
                rmsnorm(x.data() + static_cast<std::size_t>(t) * H, normW.data(), H, eps,
                        h.data() + static_cast<std::size_t>(t) * H);
            }
        } else {
            for (std::size_t i = 0; i < residual.size(); ++i) residual[i] += x[i];
            for (std::uint32_t t = 0; t < T; ++t) {
                rmsnorm(residual.data() + static_cast<std::size_t>(t) * H, normW.data(), H, eps,
                        h.data() + static_cast<std::size_t>(t) * H);
            }
        }

        // attention_conv.prepare：kernel_projection(h) → 分组卷积 side=0
        matmulRows(*L.attn_conv_proj, convProjDim, H, h.data(), T, proj.data());
        groupedConv(h.data(), proj.data(), *L.attn_conv_base, 0, T, H, numGroups, gs, taps,
                    cfg_.block_size, conv.data());

        // q/k/v 投影
        matmulRows(*L.q_proj, qDim, H, conv.data(), T, q.data());
        matmulRows(*L.k_proj, kvDim, H, conv.data(), T, k.data());
        matmulRows(*L.v_proj, kvDim, H, conv.data(), T, v.data());
        // q_norm / k_norm（per head RMSNorm）+ rope（位置 position + t）
        for (std::uint32_t i = 0; i < hd; ++i) normW[i] = tensorAt(*L.q_norm, i);
        for (std::uint32_t t = 0; t < T; ++t) {
            float* qt = q.data() + static_cast<std::size_t>(t) * qDim;
            for (std::uint32_t hh = 0; hh < nh; ++hh) {
                float* qh = qt + static_cast<std::size_t>(hh) * hd;
                rmsnorm(qh, normW.data(), hd, eps, qn.data());
                std::copy(qn.begin(), qn.end(), qh);
            }
            ropeNeox(qt, nh, hd, position + t, cfg_.rope_theta);
        }
        for (std::uint32_t i = 0; i < hd; ++i) normW[i] = tensorAt(*L.k_norm, i);
        for (std::uint32_t t = 0; t < T; ++t) {
            float* kt = k.data() + static_cast<std::size_t>(t) * kvDim;
            for (std::uint32_t hh = 0; hh < nkv; ++hh) {
                float* kh = kt + static_cast<std::size_t>(hh) * hd;
                rmsnorm(kh, normW.data(), hd, eps, qn.data());
                std::copy(qn.begin(), qn.end(), kh);
            }
            ropeNeox(kt, nkv, hd, position + t, cfg_.rope_theta);
        }

        // 注意力：keys = 上下文 KV（位置 0..ctx_len-1）+ 零占位行（位置 ctx_len..ctx_len+
        // pad_rows-1，K02）+ 块内 KV（位置 position..position+T-1）；因果（kpos <= qpos）∩
        // sliding window（qpos - kpos < sliding_window）。
        const std::uint32_t ctxLen = ctx_len_;
        const std::uint32_t kvLen = ctx_len_ + pad_rows;  // K02：含零占位行（pad_rows==0 时 == ctxLen）
        const std::vector<float>& ck = ctx_k_[l];
        const std::vector<float>& cv = ctx_v_[l];
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> scores;
        scores.reserve(static_cast<std::size_t>(kvLen) + T);
        for (std::uint32_t t = 0; t < T; ++t) {
            const std::uint32_t qpos = position + t;
            const std::uint32_t lo = (qpos + 1u > cfg_.sliding_window)
                                         ? (qpos + 1u - cfg_.sliding_window)
                                         : 0u;
            for (std::uint32_t hh = 0; hh < nh; ++hh) {
                const std::uint32_t kvh = hh / gqaGroup;
                const float* qv = q.data() + static_cast<std::size_t>(t) * qDim +
                                  static_cast<std::size_t>(hh) * hd;
                float* ov = attnOut.data() + static_cast<std::size_t>(t) * qDim +
                            static_cast<std::size_t>(hh) * hd;
                scores.clear();
                // 上下文 key：kpos ∈ [lo, kvLen)，恒 <= qpos（kvLen <= position <= qpos）；
                // kpos ∈ [ctxLen, kvLen) 是 K02 零占位行：key 为零 → dot 0 → score 0。
                for (std::uint32_t kp = lo; kp < kvLen; ++kp) {
                    if (kp >= ctxLen) {
                        scores.push_back(0.0f);
                        continue;
                    }
                    const float* kvp =
                        ck.data() + (static_cast<std::size_t>(kp) * nkv + kvh) * hd;
                    float dot = 0.0f;
                    for (std::uint32_t j = 0; j < hd; ++j) dot += qv[j] * kvp[j];
                    scores.push_back(dot * scale);
                }
                // 块内 key：bt ∈ [0, t]（因果）
                for (std::uint32_t bt = 0; bt <= t; ++bt) {
                    const float* kvp =
                        k.data() + (static_cast<std::size_t>(bt) * nkv + kvh) * hd;
                    float dot = 0.0f;
                    for (std::uint32_t j = 0; j < hd; ++j) dot += qv[j] * kvp[j];
                    scores.push_back(dot * scale);
                }
                // softmax（数值稳定）
                float mx = scores[0];
                for (float s : scores) mx = std::max(mx, s);
                float sum = 0.0f;
                for (float& s : scores) {
                    s = std::exp(s - mx);
                    sum += s;
                }
                for (std::uint32_t j = 0; j < hd; ++j) ov[j] = 0.0f;
                std::size_t si = 0;
                for (std::uint32_t kp = lo; kp < kvLen; ++kp, ++si) {
                    if (kp >= ctxLen) continue;  // K02 零占位行：value 为零，不累加（权重仍计入分母）
                    const float wgt = scores[si] / sum;
                    const float* vv =
                        cv.data() + (static_cast<std::size_t>(kp) * nkv + kvh) * hd;
                    for (std::uint32_t j = 0; j < hd; ++j) ov[j] += wgt * vv[j];
                }
                for (std::uint32_t bt = 0; bt <= t; ++bt, ++si) {
                    const float wgt = scores[si] / sum;
                    const float* vv =
                        v.data() + (static_cast<std::size_t>(bt) * nkv + kvh) * hd;
                    for (std::uint32_t j = 0; j < hd; ++j) ov[j] += wgt * vv[j];
                }
            }
        }
        // o_proj → attention_conv.finish（side=1）→ +residual → post_attention_layernorm
        matmulRows(*L.o_proj, H, qDim, attnOut.data(), T, ao.data());
        groupedConv(ao.data(), proj.data(), *L.attn_conv_base, 1, T, H, numGroups, gs, taps,
                    cfg_.block_size, conv.data());
        for (std::size_t i = 0; i < residual.size(); ++i) residual[i] += conv[i];
        for (std::uint32_t i = 0; i < H; ++i) normW[i] = tensorAt(*L.post_attention_layernorm, i);
        for (std::uint32_t t = 0; t < T; ++t) {
            rmsnorm(residual.data() + static_cast<std::size_t>(t) * H, normW.data(), H, eps,
                    h.data() + static_cast<std::size_t>(t) * H);
        }

        // mlp_conv.prepare → MLP（SwiGLU）→ mlp_conv.finish
        matmulRows(*L.mlp_conv_proj, convProjDim, H, h.data(), T, proj.data());
        groupedConv(h.data(), proj.data(), *L.mlp_conv_base, 0, T, H, numGroups, gs, taps,
                    cfg_.block_size, conv.data());
        matmulRows(*L.gate_proj, inter, H, conv.data(), T, gate.data());
        matmulRows(*L.up_proj, inter, H, conv.data(), T, up.data());
        for (std::size_t i = 0; i < act.size(); ++i) act[i] = silu(gate[i]) * up[i];
        matmulRows(*L.down_proj, H, inter, act.data(), T, down.data());
        groupedConv(down.data(), proj.data(), *L.mlp_conv_base, 1, T, H, numGroups, gs, taps,
                    cfg_.block_size, x.data());
    }

    // 最终 norm(hidden + residual)（layer 4 的 mlp 输出 + 残差）。
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += residual[i];
    for (std::uint32_t i = 0; i < H; ++i) normW[i] = tensorAt(*norm_, i);
    out_hidden->resize(static_cast<std::size_t>(T) * H);
    for (std::uint32_t t = 0; t < T; ++t) {
        rmsnorm(x.data() + static_cast<std::size_t>(t) * H, normW.data(), H, eps,
                out_hidden->data() + static_cast<std::size_t>(t) * H);
    }
    if (err != nullptr) err->clear();
    return true;
}

bool DFlashForward::predict_block(std::int32_t anchor_token, std::uint32_t position,
                                  const DFlashTargetHooks& hooks, DraftBlock* out,
                                  std::string* err, std::uint32_t max_block,
                                  std::uint32_t pad_rows) const {
    if (!bound_) return fail(err, "DFlashForward 未 init");
    if (out == nullptr) return fail(err, "out 为空");
    if (hooks.lm_head == nullptr) return fail(err, "hooks.lm_head 未设");
    const std::uint32_t limit =
        (max_block == 0) ? cfg_.block_size : std::min(max_block, cfg_.block_size);
    if (limit == 0) return fail(err, "max_block 必须 >= 1");
    if (anchor_token < 0 || static_cast<std::uint32_t>(anchor_token) >= cfg_.vocab_size) {
        return fail(err, "anchor token 越界");
    }
    // K02：pad_rows 行未知上下文零占位（要求 position == ctx_len_ + pad_rows；0 = 既有语义）。
    if (ctx_len_ > 0xFFFFFFFFu - pad_rows || position != ctx_len_ + pad_rows) {
        return fail(err, "position(" + std::to_string(position) + ") != 上下文长度(" +
                             std::to_string(ctx_len_) + ") + pad_rows(" +
                             std::to_string(pad_rows) + ")");
    }
    if (limit == 1) {  // 只保留 anchor（不跑前向）
        out->tokens.assign(1, anchor_token);
        out->confidence.assign(1, 1.0f);
        out->source = "dflash";
        out->block_len = 1;
        if (err != nullptr) err->clear();
        return true;
    }
    const std::uint32_t T = limit;
    std::vector<float> hidden;
    if (!forward_block(anchor_token, position, hooks, &hidden, err, T, pad_rows)) return false;
    const std::uint32_t H = cfg_.hidden_size;
    const std::uint32_t slots = T - 1u;
    const std::uint32_t K = cfg_.selector_top_k;
    const std::uint32_t R = cfg_.selector_rank;

    // 预测行 = 块输出 hidden 的行 1..block_size-1（行 0 是 anchor）。
    std::vector<float> logits(cfg_.vocab_size);
    std::vector<std::vector<std::int32_t>> cand(slots);
    std::vector<std::vector<float>> unary(slots);
    std::vector<float> hproj(static_cast<std::size_t>(slots) * R);
    for (std::uint32_t e = 0; e < slots; ++e) {
        const float* he = hidden.data() + static_cast<std::size_t>(e + 1) * H;
        if (!hooks.lm_head(hooks.ctx, he, logits.data())) {
            return fail(err, "lm_head 失败: slot=" + std::to_string(e));
        }
        // unary logits 变换：output_multiplier / final_logit_softcapping（config 驱动）。
        for (float& v : logits) {
            v = v * cfg_.output_multiplier;
            if (cfg_.final_logit_softcapping_enabled) {
                const float sc = cfg_.final_logit_softcapping;
                v = std::tanh(v / sc) * sc;
            }
        }
        topK(logits.data(), cfg_.vocab_size, K, &cand[e], &unary[e]);
        matvec(*selector_hidden_projection_, R, H, he, hproj.data() + static_cast<std::size_t>(e) * R);
    }

    // 格点打分 + 贪心走子路径（K=16 候选）：score[e, p, c] = unary[e, c] +
    //   Σ_r (predecessor[pred(e,p), r] * hproj[e, r]) * successor[cand(e,c), r]；
    // pred(e=0, p) = anchor；pred(e, p) = cand(e-1, p)。
    std::vector<std::uint32_t> path(slots, 0);
    std::vector<float> conf(slots, 0.0f);
    std::vector<float> aTerm(R);
    std::vector<float> scoreRow(K);
    for (std::uint32_t e = 0; e < slots; ++e) {
        const float* hp = hproj.data() + static_cast<std::size_t>(e) * R;
        // 先算每个候选 c 的 successor 行 B[cand]（缓存）。
        std::vector<float> succ(static_cast<std::size_t>(K) * R);
        for (std::uint32_t c = 0; c < K; ++c) {
            const std::uint64_t row = static_cast<std::uint64_t>(cand[e][c]);
            for (std::uint32_t r = 0; r < R; ++r) {
                succ[static_cast<std::size_t>(c) * R + r] =
                    tensorAt(*selector_successor_, row * R + r);
            }
        }
        // 选定前驱：e==0 用 anchor（p=0）；e>0 用上一 slot 已选中的 path[e-1]。
        const std::uint64_t predId =
            (e == 0) ? static_cast<std::uint64_t>(anchor_token)
                     : static_cast<std::uint64_t>(cand[e - 1][path[e - 1]]);
        for (std::uint32_t r = 0; r < R; ++r) {
            aTerm[r] = tensorAt(*selector_predecessor_, predId * R + r) * hp[r];
        }
        float best = -3.402823466e+38f;
        std::uint32_t bestC = 0;
        for (std::uint32_t c = 0; c < K; ++c) {
            float dot = 0.0f;
            const float* sc = succ.data() + static_cast<std::size_t>(c) * R;
            for (std::uint32_t r = 0; r < R; ++r) dot += aTerm[r] * sc[r];
            const float s = unary[e][c] + dot;
            scoreRow[c] = s;
            if (s > best) {
                best = s;
                bestC = c;
            }
        }
        path[e] = bestC;
        // 置信度：该位在选中行（K 候选）上的 softmax 概率（源私有，I06/I07 读）。
        float mx = scoreRow[0];
        for (std::uint32_t c = 1; c < K; ++c) mx = std::max(mx, scoreRow[c]);
        float sum = 0.0f;
        for (std::uint32_t c = 0; c < K; ++c) sum += std::exp(scoreRow[c] - mx);
        conf[e] = std::exp(scoreRow[bestC] - mx) / sum;
    }

    out->tokens.resize(T);
    out->confidence.resize(T);
    out->tokens[0] = anchor_token;
    out->confidence[0] = 1.0f;
    for (std::uint32_t e = 0; e < slots; ++e) {
        out->tokens[e + 1] = cand[e][path[e]];
        out->confidence[e + 1] = conf[e];
    }
    out->source = "dflash";
    out->block_len = T;
    if (err != nullptr) err->clear();
    return true;
}

// ---------------------------------------------------------------------------
// DFlashDraftSource
// ---------------------------------------------------------------------------

bool dflash_draft_env_enabled() {
    const char* v = std::getenv("QWEN4EXP_DRAFT_DFLASH");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

DFlashDraftSource::DFlashDraftSource(DFlashDraftConfig cfg) : cfg_(std::move(cfg)) {
    max_block_ = cfg_.max_block;
}

DFlashDraftSource::~DFlashDraftSource() = default;

bool DFlashDraftSource::load(std::string* err) {
    config_valid_ = false;
    weights_valid_ = false;
    owned_weights_.reset();
    auto w = std::make_unique<DFlashWeights>();
    if (!load_dflash_weights(cfg_.model_dir, w.get(), err)) return false;
    model_cfg_ = w->config;
    if (!fwd_.init(model_cfg_, w.get(), err)) return false;
    owned_weights_ = std::move(w);
    config_valid_ = true;
    weights_valid_ = true;
    max_block_ = (cfg_.max_block == 0) ? model_cfg_.block_size
                                       : std::min(cfg_.max_block, model_cfg_.block_size);
    if (max_block_ == 0) max_block_ = model_cfg_.block_size;
    if (err != nullptr) err->clear();
    return true;
}

bool DFlashDraftSource::attach_weights(const DFlashModelConfig& cfg, const DFlashWeights* w,
                                       std::string* err) {
    config_valid_ = false;
    weights_valid_ = false;
    owned_weights_.reset();
    std::string why;
    if (!dflash_model_config_valid(cfg, &why)) return fail(err, "配置非法: " + why);
    if (w == nullptr) return fail(err, "权重为空");
    if (!fwd_.init(cfg, w, err)) return false;
    model_cfg_ = cfg;
    config_valid_ = true;
    weights_valid_ = true;
    max_block_ = (cfg_.max_block == 0) ? model_cfg_.block_size
                                       : std::min(cfg_.max_block, model_cfg_.block_size);
    if (max_block_ == 0) max_block_ = model_cfg_.block_size;
    if (err != nullptr) err->clear();
    return true;
}

void DFlashDraftSource::set_target_hooks(const DFlashTargetHooks& hooks) {
    hooks_ = hooks;
    hooks_set_ = (hooks.embed_row != nullptr && hooks.lm_head != nullptr);
}

void DFlashDraftSource::set_anchor_token(std::int32_t token, std::uint32_t position) {
    anchor_token_ = token;
    anchor_position_ = position;
    anchor_set_ = true;
}

bool DFlashDraftSource::append_context_features(const float* concat_features, std::uint32_t tokens,
                                                std::uint32_t pos_start, std::string* err) {
    if (!config_valid_ || !weights_valid_) return fail(err, "DFlash 源未加载");
    return fwd_.append_context(concat_features, tokens, pos_start, err);
}

void DFlashDraftSource::clear_context() {
    fwd_.clear_context();
    anchor_set_ = false;
    anchor_token_ = 0;
    anchor_position_ = 0;
}

std::string DFlashDraftSource::name() const { return "dflash"; }

std::uint32_t DFlashDraftSource::max_block() const { return max_block_; }

bool DFlashDraftSource::available() const {
    if (!config_valid_ || !weights_valid_ || !hooks_set_) return false;
    if (cfg_.require_env && !dflash_draft_env_enabled()) return false;
    return true;
}

DraftBlock DFlashDraftSource::draft(const PromptState& st, const Qwen4expPlan& plan,
                                    std::string_view task) {
    (void)plan;
    (void)task;
    if (!available()) return DraftBlock{};
    if (st.position != st.tokens_seen.size()) return DraftBlock{};
    if (!anchor_set_ || anchor_position_ != st.position) return DraftBlock{};
    if (anchor_token_ < 0 || static_cast<std::uint32_t>(anchor_token_) >= model_cfg_.vocab_size) {
        return DraftBlock{};
    }
    if (fwd_.context_length() != st.position) return DraftBlock{};
    DraftBlock blk;
    std::string err;
    // 尾块截断（max_block < block_size）直接按所需位数前向/预测，不再算满再截前缀。
    if (!fwd_.predict_block(anchor_token_, st.position, hooks_, &blk, &err, max_block_)) {
        return DraftBlock{};
    }
    return blk;
}

// K02（重叠实验）：只读投机草稿——不读/不改 anchor_token_/anchor_position_，不改上下文；
// 可被后台线程并发调用（主线程此期间不写上下文：验证窗口内不调 append_context_features）。
DraftBlock DFlashDraftSource::speculative_draft(std::uint32_t position_hat,
                                                std::int32_t anchor_hat,
                                                std::string_view task) const {
    (void)task;
    if (!available()) return DraftBlock{};
    if (anchor_hat < 0 || static_cast<std::uint32_t>(anchor_hat) >= model_cfg_.vocab_size) {
        return DraftBlock{};
    }
    const std::uint32_t ctxLen = fwd_.context_length();
    if (position_hat < ctxLen) return DraftBlock{};
    DraftBlock blk;
    std::string err;
    // 缺的上下文行 [ctxLen, position_hat) 按零向量占位（pad_rows）；只读 const 路径。
    if (!fwd_.predict_block(anchor_hat, position_hat, hooks_, &blk, &err, max_block_,
                            position_hat - ctxLen)) {
        return DraftBlock{};
    }
    return blk;
}

}  // namespace engine
