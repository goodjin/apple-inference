// tests/engine/qwen4exp_adaptive_test.cpp —— I07 自测（qwen4exp_adaptive_selftest）。
//
// 覆盖（任务卡 docs/engine/tasks/I.md I07；设计稿 I-engine.md v3.1 §7）：
//   A. 截断式接受（QWEN4EXP_ACCEPT_MODE=truncate）正确性：
//      - synth_truncate_state_gate：合成栈 cfg3（SSM/PLE/ATTN）上 k=1/4/8 × 接受 m=0/1/2/3/k 四模式：
//        verify_draft(Truncate) 终态（全 clear_ranges 逐字节 + ping-pong cur + position +
//        tokens_seen）与「从 p 直接推进 m 步（T=1）」逐位一致；bonus_token == 逐步下一步、
//        bonus_logits 与逐步 logits 逐位一致；truncated/advanced/truncate_steps/replayed 字段；
//      - synth_truncate_generate_hard_gate：投机生成循环（混合全对/部分/全错/空块，k=1/4/8）
//        truncate 下 tokens + step_logits 逐位 == G10 greedy；rounds 不变量；
//      - synth_truncate_rope_cache：H03 rope cache 开启时截断后状态仍与直接推进逐位一致、
//        后续生成与 G10 一致（前缀块保留有效）；
//      - synth_truncate_switch：QWEN4EXP_ACCEPT_MODE 未设/replay/其他 → Replay（零变化）；
//        "truncate" → Truncate。
//   B. 自适应选择器（纯逻辑，合成观测序列）：
//      - adaptive_cost_model：成本模型 + 盈亏平衡接受率（截断 ≈0.6，replay 无解 = 1.0；dflash 4 s 草稿成本下必亏）；
//      - adaptive_high_low_high：接受率高→低→高：低命中停用（退避）→ 到期探测 → 恢复；
//      - adaptive_low_hit_hysteresis：低命中弱源（dflash 弱源 / lookup 弱源）不持续误选（退避期内不重选，
//        每周期最多探测 min_rounds 轮）；
//      - adaptive_switch_margin：切换迟滞（领先 <15% 不切；>15% 连续 2 次才切）；
//      - adaptive_off_when_replay_loses：replay 成本模型下即使高接受率也关闭（必亏 → 回单步）。
//   C. 真模型（模型/spec 缺失即 SKIP；长对拍）：
//      - real_truncate_state_gate：k=8 × m=0/1/3/8：截断终态与直接推进 m 步逐位一致 + bonus logits 逐位；
//      - real_truncate_mtp_state_gate：MTP 内联 nextn + 截断（m=0/2）：主状态 + nextn KV/indexer/pending_h
//        与直接推进逐位一致；
//      - real_truncate_generate_lookup：长 prompt lookup k=8 16 步 truncate：tokens 16/16 == G10 + 逐位 logits；
//      - real_truncate_generate_mtp：hello mtp k=1 16 步 truncate：tokens 16/16 == G10。
// 功能卡不做计时结论；耗时/RSS 仅观测量。退出码：0 全过、2 用法错误、4 有失败、5 无用例。
#include "qwen4exp.hpp"
#include "qwen4exp_adaptive.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_draft_lookup.hpp"
#include "qwen4exp_draft_mtp.hpp"
#include "qwen4exp_hc.hpp"
#include "qwen4exp_int.hpp"
#include "qwen4exp_plan.hpp"
#include "qwen4exp_verify.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "tokenizer.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using engine::Qwen4expLayerKind;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expSession;
using engine::Qwen4expTensor;
using engine::HybridStatus;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;
void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& detail = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_adaptive_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_adaptive_selftest] FAIL %s\n", name.c_str());
        if (!failure.empty()) std::printf("[qwen4exp_adaptive_selftest]   %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!detail.empty()) std::printf("[qwen4exp_adaptive_selftest]   %s: %s\n", name.c_str(), detail.c_str());
}
void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_adaptive_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

std::string envOrDefault(const char* name, const std::string& def) {
    if (const char* v = std::getenv(name)) {
        if (v[0] != '\0') return std::string(v);
    }
    return def;
}

// 环境变量守卫：构造时记录原值，析构恢复；set/unset 显式切态。
struct EnvVar {
    std::string name;
    bool had = false;
    std::string saved;
    explicit EnvVar(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            saved = v;
        }
    }
    ~EnvVar() {
        if (had) setenv(name.c_str(), saved.c_str(), 1);
        else unsetenv(name.c_str());
    }
    EnvVar(const EnvVar&) = delete;
    EnvVar& operator=(const EnvVar&) = delete;
    void set(const char* v) { setenv(name.c_str(), v, 1); }
    void unset() { unsetenv(name.c_str()); }
};

// 一次性清掉全部相关 env（作用域结束恢复）：每个子用例自己再显式 set。
struct SourceEnv {
    EnvVar spec{"QWEN4EXP_SPEC"};
    EnvVar sampling{"QWEN4EXP_SAMPLING"};
    EnvVar source{"QWEN4EXP_DRAFT_SOURCE"};
    EnvVar lookup{"QWEN4EXP_DRAFT_LOOKUP"};
    EnvVar mtp{"QWEN4EXP_DRAFT_MTP"};
    EnvVar dflash{"QWEN4EXP_DRAFT_DFLASH"};
    SourceEnv() {
        spec.unset();
        sampling.unset();
        source.unset();
        lookup.unset();
        mtp.unset();
        dflash.unset();
    }
};

[[maybe_unused]] std::int32_t argmaxVec(const float* row, std::size_t n) {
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

// ---------------------------------------------------------------------------
// 合成栈夹具（cfg3：SSM/PLE/ATTN 三层；来自 I02 测试，不改既有测试）
// ---------------------------------------------------------------------------

std::uint16_t f32ToF16(float f) {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
    const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127;
    const std::uint32_t mant = x & 0x7FFFFFu;
    if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (exp < -14) return sign;  // 次正规/下溢按 0（合成值不落此区间）
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint16_t>(exp + 15) << 10) |
                                      static_cast<std::uint16_t>(mant >> 13));
}

void putU16(std::uint8_t* dst, std::uint16_t v) {
    dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
    dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}

std::uint16_t bf16Of(float f) {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const std::uint32_t rounded = x + 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<std::uint16_t>(rounded >> 16);
}

// Q8_0 行编码：每 32 元素一块（d = max_abs/127 的 fp16 + 32×int8）。
std::vector<std::uint8_t> encodeQ8Matrix(const std::vector<float>& vals, std::uint32_t rows,
                                         std::uint32_t cols) {
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t stride = blocks * 34u;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(rows) * stride, 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = out.data() + static_cast<std::size_t>(r) * stride + b * 34u;
            float maxAbs = 0.0f;
            for (std::uint32_t j = 0; j < 32u && b * 32u + j < cols; ++j) {
                const float v = vals[static_cast<std::size_t>(r) * cols + b * 32u + j];
                maxAbs = std::max(maxAbs, std::fabs(v));
            }
            const float d = maxAbs > 0.0f ? maxAbs / 127.0f : 0.0f;
            putU16(blk, f32ToF16(d));
            for (std::uint32_t j = 0; j < 32u && b * 32u + j < cols; ++j) {
                const float v = vals[static_cast<std::size_t>(r) * cols + b * 32u + j];
                int q = d > 0.0f ? static_cast<int>(std::lround(v / d)) : 0;
                q = std::max(-127, std::min(127, q));
                blk[2u + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> encodeBF16Matrix(const std::vector<float>& vals) {
    std::vector<std::uint8_t> out(vals.size() * 2u, 0u);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        putU16(out.data() + i * 2u, bf16Of(vals[i]));
    }
    return out;
}

std::vector<std::uint8_t> encodeF32Matrix(const std::vector<float>& vals) {
    std::vector<std::uint8_t> out(vals.size() * 4u, 0u);
    std::memcpy(out.data(), vals.data(), vals.size() * 4u);
    return out;
}

constexpr float kIq4Lut[16] = {-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
                               1.0f,    13.0f,   25.0f,  38.0f,  53.0f,  69.0f,  89.0f,  113.0f};

// IQ4_NL 行编码（d = 1/64 的 fp16 精确值；值吸附到最近 LUT 档）。
std::vector<std::uint8_t> encodeIq4NlRows(const std::vector<float>& vals, std::uint32_t rows,
                                          std::uint32_t cols) {
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t stride = blocks * 18u;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(rows) * stride, 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = out.data() + static_cast<std::size_t>(r) * stride + b * 18u;
            putU16(blk, f32ToF16(1.0f / 64.0f));
            for (std::uint32_t j = 0; j < 16u; ++j) {
                for (int half = 0; half < 2; ++half) {
                    const std::uint32_t elem = b * 32u + half * 16u + j;
                    float v = elem < cols ? vals[static_cast<std::size_t>(r) * cols + elem] : 0.0f;
                    int best = 0;
                    float bestD = 1e30f;
                    for (int n = 0; n < 16; ++n) {
                        const float diff = std::fabs(v - kIq4Lut[n] / 64.0f);
                        if (diff < bestD) {
                            bestD = diff;
                            best = n;
                        }
                    }
                    if (half == 0) {
                        blk[2u + j] = static_cast<std::uint8_t>((blk[2u + j] & 0xF0u) | best);
                    } else {
                        blk[2u + j] = static_cast<std::uint8_t>((blk[2u + j] & 0x0Fu) |
                                                               (best << 4));
                    }
                }
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> encodeQ4K3D(std::uint32_t in_dim, std::uint32_t out_dim,
                                      std::uint32_t n_expert, int nameSeed) {
    const std::uint32_t stride = ((in_dim + 255u) / 256u) * 144u;
    const std::uint32_t blocks = (in_dim + 255u) / 256u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n_expert) * out_dim * stride, 0u);
    for (std::uint32_t e = 0; e < n_expert; ++e) {
        for (std::uint32_t r = 0; r < out_dim; ++r) {
            std::uint8_t* row = buf.data() + (static_cast<std::size_t>(e) * out_dim + r) * stride;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                std::uint8_t* blk = row + static_cast<std::size_t>(b) * 144u;
                putU16(blk, 0x3C00u);      // d = 1.0
                putU16(blk + 2, 0x0000u);  // dmin = 0
                for (std::uint32_t j = 0; j < 4u; ++j) {
                    blk[4u + j] = 1u;
                    blk[12u + j] = 1u;
                }
                for (std::uint32_t i = 0; i < 256u && b * 256u + i < in_dim; ++i) {
                    const std::uint32_t col = b * 256u + i;
                    const std::uint32_t q = static_cast<std::uint32_t>(
                        (e * 3u + r * 5u + col * 7u + static_cast<std::uint32_t>(nameSeed)) % 16u);
                    if (q == 0u) continue;
                    const std::uint32_t g = i / 64u;
                    const std::uint32_t k = i % 64u;
                    std::uint8_t& byte = blk[16u + g * 32u + (k % 32u)];
                    byte = static_cast<std::uint8_t>(byte | ((k < 32u) ? q : (q << 4)));
                }
            }
        }
    }
    return buf;
}

// ---------------------------------------------------------------------------
// 合成模型配置与 spec
// ---------------------------------------------------------------------------

struct SynthCfg {
    int block_count = 3;
    std::vector<int> recurrent;
    std::vector<int> ratios;
    std::vector<int> ple_layers = {1};
    int n_embd = 256;
    int n_head = 2;
    int n_head_kv = 1;
    int head_dim = 256;
    int value_length = 256;
    int hc = 2;
    int hc_lr = 32;
    int n_expert = 4;
    int n_expert_used = 2;
    int n_ff = 256;
    int n_ff_shexp = 256;
    int n_embd_per_layer = 32;
    int ssm_d_conv = 4;
    int ssm_state = 128;
    int ssm_dt_rank = 2;
    int ssm_group = 1;
    int ssm_inner = 256;
    int indexer_head_count = 2;
    int indexer_key_length = 64;
    int indexer_top_k = 4;
    int ple_ngram = 3;
    int ple_heads_per_ngram = 4;  // ple_heads = heads*(ngram-1) = 8；ple_dim = 8*32 = n_embd=256
    int ple_conv_kernel = 4;
    int ple_eos = 248044;
    int n_vocab = 64;
    int ple_rows = 128;
    int n_shards = 1;
};

SynthCfg cfg3() {
    SynthCfg c;
    c.block_count = 3;
    c.recurrent = {1, 1, 0};
    c.ratios = {0, 0, 4};
    c.ple_layers = {1};
    return c;
}


struct DtypeDef {
    const char* name;
    int type_id;
    std::uint64_t block_size;
    std::uint64_t type_size;
};

DtypeDef dtypeOfSuffix(const std::string& suffix) {
    if (suffix == "hc_attn_norm.weight" || suffix == "hc_ffn_norm.weight" ||
        suffix == "ffn_gate_inp.weight" || suffix == "ffn_gate_inp_shexp.weight" ||
        suffix == "ssm_conv1d.weight" || suffix == "ssm_dt.bias" || suffix == "ssm_a" ||
        suffix == "ssm_norm.weight" || suffix == "attn_q_norm.weight" ||
        suffix == "attn_k_norm.weight" || suffix == "indexer.q_norm.weight" ||
        suffix == "indexer.k_norm.weight" || suffix == "ple_norm_key.weight" ||
        suffix == "ple_norm_query.weight" || suffix == "ple_norm_conv.weight" ||
        suffix == "output_hc_norm.weight") {
        return {"F32", 0, 1, 4};
    }
    if (suffix == "hc_ffn_down_inject.weight" || suffix == "hc_ffn_up.weight" ||
        suffix == "ssm_beta_alpha.weight" || suffix == "indexer.q_proj.weight" ||
        suffix == "indexer.k_proj.weight" || suffix == "ple_conv1d.weight" ||
        suffix == "output_hc_down.weight" || suffix == "output_hc_up.weight") {
        return {"BF16", 30, 1, 2};
    }
    if (suffix == "ffn_gate_exps.weight" || suffix == "ffn_up_exps.weight" ||
        suffix == "ffn_down_exps.weight") {
        return {"Q4_K", 12, 256, 144};
    }
    if (suffix == "per_layer_token_embd.weight") {
        return {"IQ4_NL", 20, 32, 18};
    }
    return {"Q8_0", 8, 32, 34};
}

std::uint64_t nbytesOf(const std::vector<std::uint64_t>& dims, const DtypeDef& d) {
    unsigned __int128 n = 1;
    for (std::uint64_t v : dims) n *= static_cast<unsigned __int128>(v);
    unsigned __int128 blocks =
        (n + static_cast<unsigned __int128>(d.block_size) - 1) /
        static_cast<unsigned __int128>(d.block_size);
    return static_cast<std::uint64_t>(blocks * d.type_size);
}

std::string makeSynthSpec(const SynthCfg& c) {
    const auto u = [](int v) { return static_cast<std::uint64_t>(v); };
    const int hc_dim = c.hc * c.n_embd;
    const int hc_fused = c.hc_lr + c.hc;
    const int key_dim = c.ssm_state * c.ssm_group;
    const int value_dim = c.ssm_inner;
    const int conv_dim = 2 * key_dim + value_dim;
    const int qkv_gate = conv_dim + value_dim;
    struct T {
        std::string name;
        std::vector<std::uint64_t> dims;
        DtypeDef dt;
        std::uint64_t nbytes;
        int shard;
    };
    std::vector<T> ts;
    auto add = [&](const std::string& name, const std::vector<std::uint64_t>& dims,
                   const std::string& suffix) {
        DtypeDef dt = dtypeOfSuffix(suffix);
        ts.push_back({name, dims, dt, nbytesOf(dims, dt), 0});
    };
    add("token_embd.weight", {u(c.n_embd), u(c.n_vocab)}, "token_embd.weight");
    add("output.weight", {u(c.n_embd), u(c.n_vocab)}, "output.weight");
    add("output_hc_norm.weight", {u(hc_dim)}, "output_hc_norm.weight");
    add("output_hc_down.weight", {u(hc_dim), u(c.hc_lr)}, "output_hc_down.weight");
    add("output_hc_up.weight", {u(c.hc_lr), u(hc_dim)}, "output_hc_up.weight");
    add("per_layer_token_embd.weight", {u(c.n_embd_per_layer), u(c.ple_rows)},
        "per_layer_token_embd.weight");
    for (int il = 0; il < c.block_count; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool rec = c.recurrent[static_cast<std::size_t>(il)] != 0;
        const bool isPle =
            std::find(c.ple_layers.begin(), c.ple_layers.end(), il) != c.ple_layers.end();
        auto ad = [&](const char* suffix, const std::vector<std::uint64_t>& d) {
            add(p + suffix, d, suffix);
        };
        ad("hc_attn_norm.weight", {u(hc_dim)});
        ad("hc_attn_down_inject.weight", {u(hc_dim), u(hc_fused)});
        ad("hc_attn_up.weight", {u(c.hc_lr), u(hc_dim)});
        ad("hc_ffn_norm.weight", {u(hc_dim)});
        ad("hc_ffn_down_inject.weight", {u(hc_dim), u(hc_fused)});
        ad("hc_ffn_up.weight", {u(c.hc_lr), u(hc_dim)});
        ad("ffn_gate_inp.weight", {u(c.n_embd), u(c.n_expert)});
        ad("ffn_gate_inp_shexp.weight", {u(c.n_embd)});
        ad("ffn_gate_exps.weight", {u(c.n_embd), u(c.n_ff), u(c.n_expert)});
        ad("ffn_up_exps.weight", {u(c.n_embd), u(c.n_ff), u(c.n_expert)});
        ad("ffn_down_exps.weight", {u(c.n_ff), u(c.n_embd), u(c.n_expert)});
        ad("ffn_gate_shexp.weight", {u(c.n_embd), u(c.n_ff_shexp)});
        ad("ffn_up_shexp.weight", {u(c.n_embd), u(c.n_ff_shexp)});
        ad("ffn_down_shexp.weight", {u(c.n_ff_shexp), u(c.n_embd)});
        if (rec) {
            ad("attn_qkv_gate.weight", {u(c.n_embd), u(qkv_gate)});
            ad("ssm_conv1d.weight", {u(c.ssm_d_conv), u(conv_dim)});
            ad("ssm_dt.bias", {u(c.ssm_dt_rank)});
            ad("ssm_a", {u(c.ssm_dt_rank)});
            ad("ssm_beta_alpha.weight", {u(c.n_embd), u(2 * c.ssm_dt_rank)});
            ad("ssm_norm.weight", {u(c.ssm_state)});
            ad("ssm_out.weight", {u(value_dim), u(c.n_embd)});
            if (isPle) {
                ad("ple_key.weight", {u(c.n_embd), u(hc_dim)});
                ad("ple_value.weight", {u(c.n_embd), u(c.n_embd)});
                ad("ple_norm_key.weight", {u(hc_dim)});
                ad("ple_norm_query.weight", {u(hc_dim)});
                ad("ple_norm_conv.weight", {u(hc_dim)});
                ad("ple_conv1d.weight", {u(c.ple_conv_kernel), u(hc_dim)});
            }
        } else {
            ad("attn_q.weight", {u(c.n_embd), u(2 * c.n_head * c.head_dim)});
            ad("attn_k.weight", {u(c.n_embd), u(c.n_head_kv * c.head_dim)});
            ad("attn_v.weight", {u(c.n_embd), u(c.n_head_kv * c.value_length)});
            ad("attn_output.weight", {u(c.n_head * c.head_dim), u(c.n_embd)});
            ad("attn_q_norm.weight", {u(c.head_dim)});
            ad("attn_k_norm.weight", {u(c.head_dim)});
            ad("indexer.q_proj.weight", {u(c.n_embd), u(c.indexer_head_count * c.indexer_key_length)});
            ad("indexer.k_proj.weight", {u(c.n_embd), u(c.indexer_key_length)});
            ad("indexer.q_norm.weight", {u(c.indexer_key_length)});
            ad("indexer.k_norm.weight", {u(c.indexer_key_length)});
        }
    }
    std::sort(ts.begin(), ts.end(), [](const T& a, const T& b) { return a.name < b.name; });
    std::ostringstream o;
    o << "{\n  \"spec_version\": 1,\n  \"model_label\": \"synth-qwen4exp\",\n"
      << "  \"architecture\": \"qwen4exp\",\n"
      << "  \"shards\": [{\"name\": \"model-00001-of-00001.gguf\", \"bytes\": 1048576, "
         "\"sha256\": \"00\"}],\n"
      << "  \"tensor_count\": " << ts.size() << ",\n  \"tensors\": [\n";
    for (std::size_t i = 0; i < ts.size(); ++i) {
        const T& t = ts[i];
        o << "    {\"name\": \"" << t.name << "\", \"dims\": [";
        for (std::size_t d = 0; d < t.dims.size(); ++d) {
            if (d > 0) o << ", ";
            o << t.dims[d];
        }
        o << "], \"type\": \"" << t.dt.name << "\", \"type_id\": " << t.dt.type_id
          << ", \"offset\": " << (i * 4096) << ", \"nbytes\": " << t.nbytes
          << ", \"shard\": \"model-00001-of-00001.gguf\"}" << (i + 1 == ts.size() ? "\n" : ",\n");
    }
    o << "  ],\n  \"kv\": {\"block_count\": " << c.block_count
      << ", \"embedding_length\": " << c.n_embd << ", \"feed_forward_length\": null"
      << ", \"head_count\": " << c.n_head << ", \"head_count_kv\": " << c.n_head_kv
      << ", \"head_dim\": " << c.head_dim << ", \"value_length\": " << c.value_length
      << ", \"context_length\": 4096, \"rms_eps\": 9.999999974752427e-07"
      << ", \"rope_freq_base\": 10000000.0, \"rope_sections\": [11, 11, 10, 0]},\n"
      << "  \"tokenizer\": {\"eos_id\": 248046, \"add_bos\": false, \"add_eos\": false},\n"
      << "  \"qwen4exp\": {\n"
      << "    \"hyper_connection_count\": " << c.hc << ",\n"
      << "    \"hyper_connection_low_rank\": " << c.hc_lr << ",\n"
      << "    \"expert_count\": " << c.n_expert << ",\n"
      << "    \"expert_used_count\": " << c.n_expert_used << ",\n"
      << "    \"expert_feed_forward_length\": " << c.n_ff << ",\n"
      << "    \"expert_shared_feed_forward_length\": " << c.n_ff_shexp << ",\n"
      << "    \"embedding_length_per_layer_input\": " << c.n_embd_per_layer << ",\n"
      << "    \"full_attention_interval\": 4,\n"
      << "    \"ssm_conv_kernel\": " << c.ssm_d_conv << ",\n"
      << "    \"ssm_inner_size\": " << c.ssm_inner << ",\n"
      << "    \"ssm_state_size\": " << c.ssm_state << ",\n"
      << "    \"ssm_time_step_rank\": " << c.ssm_dt_rank << ",\n"
      << "    \"ssm_group_count\": " << c.ssm_group << ",\n"
      << "    \"indexer_head_count\": " << c.indexer_head_count << ",\n"
      << "    \"indexer_key_length\": " << c.indexer_key_length << ",\n"
      << "    \"indexer_top_k\": " << c.indexer_top_k << ",\n"
      << "    \"ple_ngram_size\": " << c.ple_ngram << ",\n"
      << "    \"ple_heads_per_ngram\": " << c.ple_heads_per_ngram << ",\n"
      << "    \"ple_conv_kernel\": " << c.ple_conv_kernel << ",\n"
      << "    \"ple_eos_token_id\": " << c.ple_eos << ",\n"
      << "    \"ple_image_token_id\": 248056,\n"
      << "    \"recurrent_layers\": [";
    for (std::size_t i = 0; i < c.recurrent.size(); ++i) {
        if (i > 0) o << ", ";
        o << (c.recurrent[i] ? "true" : "false");
    }
    o << "],\n    \"compress_ratios\": [";
    for (std::size_t i = 0; i < c.ratios.size(); ++i) {
        if (i > 0) o << ", ";
        o << c.ratios[i];
    }
    o << "],\n    \"ple_layers\": [";
    for (std::size_t i = 0; i < c.ple_layers.size(); ++i) {
        if (i > 0) o << ", ";
        o << c.ple_layers[i];
    }
    o << "],\n    \"ple_layer_multipliers\": [3, 5, 7],\n";
    const int n_heads = c.ple_heads_per_ngram * (c.ple_ngram - 1);
    o << "    \"ple_head_offsets\": [";
    for (int h = 0; h < n_heads; ++h) {
        if (h > 0) o << ", ";
        o << (h * 4);
    }
    o << "],\n    \"ple_head_vocab_sizes\": [";
    for (int h = 0; h < n_heads; ++h) {
        if (h > 0) o << ", ";
        o << 4;
    }
    o << "]\n  }\n}\n";
    return o.str();
}

// ---------------------------------------------------------------------------
// 测试夹具（Device / BufferPool / PipelineCache / QueueSet）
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
    const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "g09.selftest");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
        return false;
    }
    return true;
}

struct Buf {
    rt::BufferId id = 0;
    void* ptr = nullptr;
    std::uint64_t bytes = 0;
};

struct TBufs {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;
    bool keep = false;
    explicit TBufs(rt::BufferPool& p) : pool(&p) {}
    bool allocFloats(std::uint64_t n, Buf& out, std::string& err) {
        void* ptr = nullptr;
        if (!allocBuf(*pool, n * sizeof(float), out.id, ptr, err)) return false;
        out.ptr = ptr;
        out.bytes = n * sizeof(float);
        ids.push_back(out.id);
        return true;
    }
    bool allocBytes(std::uint64_t bytes, Buf& out, std::string& err) {
        void* ptr = nullptr;
        if (!allocBuf(*pool, bytes, out.id, ptr, err)) return false;
        out.ptr = ptr;
        out.bytes = bytes;
        ids.push_back(out.id);
        return true;
    }
    void releaseAll() {
        for (rt::BufferId id : ids) {
            if (id != 0) pool->release(id, "g09.selftest");
        }
        ids.clear();
    }
    ~TBufs() {
        if (!keep) releaseAll();
    }
};


// ---------------------------------------------------------------------------
// 合成权重构造（直接建 GPU 缓冲，不经 GGUF 加载器）
// ---------------------------------------------------------------------------

int nameSeed(const std::string& name) {
    int s = 0;
    for (char ch : name) s = (s * 31 + static_cast<unsigned char>(ch)) % 9973;
    return s;
}

float genValue(const std::string& name, std::uint64_t idx) {
    const int s = nameSeed(name);
    if (name.size() >= 5 && name.find("ssm_a") != std::string::npos &&
        name.find("ssm_norm") == std::string::npos) {
        return -0.5f - 0.1f * static_cast<float>(idx % 4u);
    }
    if (name.find("ssm_dt.bias") != std::string::npos) {
        return 0.05f * static_cast<float>(static_cast<int>(idx % 5u) - 2);
    }
    if (name.find("norm") != std::string::npos || name.find("ssm_a") != std::string::npos) {
        return 1.0f + 0.05f * static_cast<float>(static_cast<int>((idx * 7u + s) % 5u) - 2);
    }
    const std::uint64_t v = (idx * 37u + static_cast<std::uint64_t>(s) * 13u) % 13u;
    return (static_cast<float>(v) - 6.0f) * 0.02f;
}

std::vector<std::uint8_t> genTensorBytes(const Qwen4expTensor& t) {
    std::uint64_t numel = 1;
    for (std::uint64_t d : t.dims) numel *= d;
    const std::string& dt = t.dtype;
    if (dt == "Q4_K") {
        // [in, out, n_expert]
        return encodeQ4K3D(static_cast<std::uint32_t>(t.dims[0]),
                           static_cast<std::uint32_t>(t.dims[1]),
                           static_cast<std::uint32_t>(t.dims[2]), nameSeed(t.name));
    }
    if (dt == "IQ4_NL") {
        const std::uint32_t cols = static_cast<std::uint32_t>(t.dims[0]);
        const std::uint32_t rows = static_cast<std::uint32_t>(t.dims[1]);
        std::vector<float> vals(numel);
        for (std::uint64_t i = 0; i < numel; ++i) vals[i] = genValue(t.name, i);
        return encodeIq4NlRows(vals, rows, cols);
    }
    if (dt == "Q8_0") {
        const std::uint32_t cols = static_cast<std::uint32_t>(t.dims[0]);
        const std::uint32_t rows = static_cast<std::uint32_t>(numel / cols);
        std::vector<float> vals(numel);
        for (std::uint64_t i = 0; i < numel; ++i) vals[i] = genValue(t.name, i);
        return encodeQ8Matrix(vals, rows, cols);
    }
    std::vector<float> vals(numel);
    for (std::uint64_t i = 0; i < numel; ++i) vals[i] = genValue(t.name, i);
    if (dt == "BF16") return encodeBF16Matrix(vals);
    return encodeF32Matrix(vals);
}

bool buildSynthWeights(rt::BufferPool& pool, const Qwen4expPlan& plan, engine::Qwen4expWeights& w,
                       std::string& err) {
    const engine::Qwen4expHparams& hp = plan.hparams();
    w.layers.resize(static_cast<std::size_t>(hp.block_count));
    auto uploadTensor = [&](const Qwen4expTensor* t, rt::BufferId* out, void** ptrOut) -> bool {
        if (t == nullptr) {
            err = "缺张量（合成 plan）";
            return false;
        }
        const std::vector<std::uint8_t> bytes = genTensorBytes(*t);
        Buf b;
        rt::BufferId id = 0;
        void* p = nullptr;
        if (!allocBuf(pool, bytes.size(), id, p, err)) return false;
        std::memcpy(p, bytes.data(), bytes.size());
        (void)b;
        *out = id;
        if (ptrOut != nullptr) *ptrOut = p;
        return true;
    };
    auto mapDtype = [](const std::string& s, engine::WeightDtype* out) -> bool {
        if (s == "F32") *out = engine::WeightDtype::F32;
        else if (s == "BF16") *out = engine::WeightDtype::BF16;
        else if (s == "Q8_0") *out = engine::WeightDtype::Q8_0;
        else if (s == "Q4_K") *out = engine::WeightDtype::Q4_K;
        else if (s == "IQ4_NL") *out = engine::WeightDtype::IQ4_NL;
        else if (s == "Q4_1") *out = engine::WeightDtype::Q4_1;
        else return false;
        return true;
    };
    auto mapGdn = [](const std::string& s, engine::GdnWeightType* out) -> bool {
        if (s == "F32") *out = engine::GdnWeightType::F32;
        else if (s == "BF16") *out = engine::GdnWeightType::BF16;
        else if (s == "Q8_0") *out = engine::GdnWeightType::Q8_0;
        else return false;
        return true;
    };
    auto readHost = [&](const Qwen4expTensor* t, std::vector<float>* out) -> bool {
        const std::vector<std::uint8_t> bytes = genTensorBytes(*t);
        out->resize(bytes.size() / 4u);
        std::memcpy(out->data(), bytes.data(), out->size() * 4u);
        return true;
    };

    // 全局
    {
        const Qwen4expTensor* t = plan.find_global("token_embd.weight");
        void* ptr = nullptr;
        if (!uploadTensor(t, &w.token_embd, &ptr)) return false;
        w.token_embd_host = static_cast<const std::uint8_t*>(ptr);
        w.token_embd_dtype = engine::WeightDtype::Q8_0;
        w.token_embd_row_bytes = static_cast<std::uint32_t>(t->nbytes / hp.n_vocab);
    }
    {
        const Qwen4expTensor* ot = plan.find_global("output.weight");
        void* optr = nullptr;
        if (!uploadTensor(ot, &w.output, &optr)) return false;
        w.output_host = static_cast<const std::uint8_t*>(optr);  // I-int：DFlash lm_head 复用
        w.output_row_bytes = static_cast<std::uint32_t>(ot->nbytes / hp.n_vocab);
    }
    w.output_dtype = engine::WeightDtype::Q8_0;
    if (!uploadTensor(plan.find_global("output_hc_norm.weight"), &w.output_hc_norm, nullptr))
        return false;
    {
        const Qwen4expTensor* t = plan.find_global("output_hc_down.weight");
        if (!uploadTensor(t, &w.output_hc_down, nullptr)) return false;
        mapDtype(t->dtype, &w.output_hc_down_dtype);
        t = plan.find_global("output_hc_up.weight");
        if (!uploadTensor(t, &w.output_hc_up, nullptr)) return false;
        mapDtype(t->dtype, &w.output_hc_up_dtype);
    }
    {
        const Qwen4expTensor* t = plan.find_global("per_layer_token_embd.weight");
        const std::vector<std::uint8_t> bytes = genTensorBytes(*t);
        Buf b;
        rt::BufferId id = 0;
        void* p = nullptr;
        if (!allocBuf(pool, bytes.size(), id, p, err)) return false;
        std::memcpy(p, bytes.data(), bytes.size());
        (void)b;
        engine::ChunkedWeight::Chunk c;
        c.id = id;
        c.ptr = static_cast<const std::uint8_t*>(p);
        c.offset = 0;
        c.bytes = bytes.size();
        w.ple_table.chunks.push_back(c);
        w.ple_table.total_bytes = bytes.size();
        w.ple_table.chunk_cap = bytes.size();
        w.ple_table_dtype = engine::WeightDtype::IQ4_NL;
        w.ple_table_row_bytes = static_cast<std::uint32_t>(bytes.size() / t->dims[1]);
    }

    for (int il = 0; il < hp.block_count; ++il) {
        auto& lw = w.layers[static_cast<std::size_t>(il)];
        const auto& desc = plan.layer(il);
        const Qwen4expLayerKind kind = plan.layer_kind(il);
        auto up = [&](const char* slot, rt::BufferId* dst, void** ptr = nullptr) -> bool {
            return uploadTensor(desc.find(slot), dst, ptr);
        };
        auto upSplit = [&](const char* slot, engine::WeightDtype* dt, rt::BufferId* down,
                           rt::BufferId* inject) -> bool {
            const Qwen4expTensor* t = desc.find(slot);
            if (t == nullptr) {
                err = "缺 fused 张量";
                return false;
            }
            mapDtype(t->dtype, dt);
            const std::vector<std::uint8_t> bytes = genTensorBytes(*t);
            const std::uint64_t rows = static_cast<std::uint64_t>(hp.hc_lr) + hp.hc;
            const std::uint64_t rowBytes = bytes.size() / rows;
            auto put = [&](std::uint64_t off, std::uint64_t len, rt::BufferId* out) -> bool {
                void* p = nullptr;
                if (!allocBuf(pool, len, *out, p, err)) return false;
                std::memcpy(p, bytes.data() + off, len);
                return true;
            };
            if (!put(0, hp.hc_lr * rowBytes, down)) return false;
            if (!put(hp.hc_lr * rowBytes, hp.hc * rowBytes, inject)) return false;
            return true;
        };

        if (!up("hc_attn_norm", &lw.hc_attn_norm)) return false;
        if (!upSplit("hc_attn_down_inject", &lw.hc_attn_down_dtype, &lw.hc_attn_down,
                     &lw.hc_attn_inject))
            return false;
        lw.hc_attn_inject_dtype = lw.hc_attn_down_dtype;
        if (!up("hc_attn_up", &lw.hc_attn_up)) return false;
        mapDtype(desc.find("hc_attn_up")->dtype, &lw.hc_attn_up_dtype);
        if (!up("hc_ffn_norm", &lw.hc_ffn_norm)) return false;
        if (!upSplit("hc_ffn_down_inject", &lw.hc_ffn_down_dtype, &lw.hc_ffn_down,
                     &lw.hc_ffn_inject))
            return false;
        lw.hc_ffn_inject_dtype = lw.hc_ffn_down_dtype;
        if (!up("hc_ffn_up", &lw.hc_ffn_up)) return false;
        mapDtype(desc.find("hc_ffn_up")->dtype, &lw.hc_ffn_up_dtype);
        if (!up("ffn_gate_inp", &lw.ffn_gate_inp)) return false;
        if (!up("ffn_gate_inp_shexp", &lw.ffn_gate_inp_shexp)) return false;
        if (!up("ffn_gate_exps", &lw.ffn_gate_exps)) return false;
        if (!up("ffn_up_exps", &lw.ffn_up_exps)) return false;
        if (!up("ffn_down_exps", &lw.ffn_down_exps)) return false;
        if (!up("ffn_gate_shexp", &lw.ffn_gate_shexp)) return false;
        if (!up("ffn_up_shexp", &lw.ffn_up_shexp)) return false;
        if (!up("ffn_down_shexp", &lw.ffn_down_shexp)) return false;
        if (kind == Qwen4expLayerKind::Ssm || kind == Qwen4expLayerKind::Ple) {
            if (!up("attn_qkv_gate", &lw.attn_qkv_gate)) return false;
            mapGdn(desc.find("attn_qkv_gate")->dtype, &lw.qkv_dtype);
            if (!up("ssm_conv1d", &lw.ssm_conv1d)) return false;
            readHost(desc.find("ssm_dt_bias"), &lw.ssm_dt);
            readHost(desc.find("ssm_a"), &lw.ssm_a);
            if (!up("ssm_beta_alpha", &lw.ssm_beta_alpha)) return false;
            mapGdn(desc.find("ssm_beta_alpha")->dtype, &lw.beta_alpha_dtype);
            readHost(desc.find("ssm_norm"), &lw.ssm_norm_host);
            if (!up("ssm_out", &lw.ssm_out)) return false;
            mapDtype(desc.find("ssm_out")->dtype, &lw.ssm_out_dtype);
            if (kind == Qwen4expLayerKind::Ple) {
                if (!up("ple_key", &lw.ple_key)) return false;
                mapDtype(desc.find("ple_key")->dtype, &lw.ple_key_dtype);
                if (!up("ple_value", &lw.ple_value)) return false;
                mapDtype(desc.find("ple_value")->dtype, &lw.ple_value_dtype);
                if (!up("ple_norm_key", &lw.ple_norm_key)) return false;
                if (!up("ple_norm_query", &lw.ple_norm_query)) return false;
                if (!up("ple_norm_conv", &lw.ple_norm_conv)) return false;
                if (!up("ple_conv1d", &lw.ple_conv1d)) return false;
                lw.ple_conv_bf16 = desc.find("ple_conv1d")->dtype == "BF16";
            }
        } else {
            if (!up("attn_q", &lw.attn_q)) return false;
            mapDtype(desc.find("attn_q")->dtype, &lw.attn_q_dtype);
            if (!up("attn_k", &lw.attn_k)) return false;
            mapDtype(desc.find("attn_k")->dtype, &lw.attn_k_dtype);
            if (!up("attn_v", &lw.attn_v)) return false;
            mapDtype(desc.find("attn_v")->dtype, &lw.attn_v_dtype);
            if (!up("attn_output", &lw.attn_output)) return false;
            mapDtype(desc.find("attn_output")->dtype, &lw.attn_output_dtype);
            if (!up("attn_q_norm", &lw.attn_q_norm)) return false;
            if (!up("attn_k_norm", &lw.attn_k_norm)) return false;
            if (!up("indexer_q_proj", &lw.indexer_q_proj)) return false;
            mapDtype(desc.find("indexer_q_proj")->dtype, &lw.indexer_q_dtype);
            if (!up("indexer_k_proj", &lw.indexer_k_proj)) return false;
            mapDtype(desc.find("indexer_k_proj")->dtype, &lw.indexer_k_dtype);
            if (!up("indexer_q_norm", &lw.indexer_q_norm)) return false;
            if (!up("indexer_k_norm", &lw.indexer_k_norm)) return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// 合成栈夹具（cfg3：SSM/PLE/ATTN 三层）
// ---------------------------------------------------------------------------

struct Synth {
    SynthCfg cfg;
    Qwen4expPlan plan;
    engine::Qwen4expWeights weights;
    std::uint32_t max_ctx = 64;
};

bool setupSynth(Fx& fx, const SynthCfg& cfg, Synth& out, std::string& err) {
    out.cfg = cfg;
    const Qwen4expPlanStatus ps = Qwen4expPlan::parse(makeSynthSpec(cfg), out.plan);
    if (!ps.ok()) {
        err = "plan parse 失败 [" + std::string(engine::to_string(ps.code)) + "] " + ps.object +
              ": " + ps.message;
        return false;
    }
    if (!buildSynthWeights(fx.pool, out.plan, out.weights, err)) return false;
    return true;
}


// ---------------------------------------------------------------------------
// I07 测试辅助
// ---------------------------------------------------------------------------

bool stateBitEqual(const Qwen4expSession& a, const Qwen4expSession& b, const Qwen4expPlan& plan,
                   bool includeNextn, std::string& why) {
    if (a.position != b.position) {
        why = "position " + std::to_string(a.position) + " != " + std::to_string(b.position);
        return false;
    }
    if (a.tokens_seen != b.tokens_seen) {
        why = "tokens_seen 不一致";
        return false;
    }
    if (a.ssm_conv_cur != b.ssm_conv_cur || a.ssm_state_cur != b.ssm_state_cur ||
        a.ple_hist_cur != b.ple_hist_cur) {
        why = "ping-pong cur 不一致: conv(a=";
        for (auto v : a.ssm_conv_cur) why += std::to_string(int(v));
        why += " b=";
        for (auto v : b.ssm_conv_cur) why += std::to_string(int(v));
        why += ") state(a=";
        for (auto v : a.ssm_state_cur) why += std::to_string(int(v));
        why += " b=";
        for (auto v : b.ssm_state_cur) why += std::to_string(int(v));
        why += ") ple(a=";
        for (auto v : a.ple_hist_cur) why += std::to_string(int(v));
        why += " b=";
        for (auto v : b.ple_hist_cur) why += std::to_string(int(v));
        why += ")";
        return false;
    }
    if (a.clear_ranges.size() != b.clear_ranges.size()) {
        why = "clear_ranges 数量不同";
        return false;
    }
    // includeNextn 时尾随 4 项是 MTP attach 的 nextn 槽（kv/indexer/pending_h/pred）：逐层主
    // 状态只比前 size−4 项，nextn 的 kv/indexer/pending_h 在下面显式比；pred 槽在截断后
    // valid=0（位置 p+k ≠ p+m，下一轮由纠正位 append 的 hook 重算）——语义见 truncate 注释，
    // 单独在「+1 步」后用字段比较。
    const std::size_t nMain = includeNextn && a.clear_ranges.size() >= 4
                                  ? a.clear_ranges.size() - 4
                                  : a.clear_ranges.size();
    for (std::size_t i = 0; i < nMain; ++i) {
        if (a.clear_ranges[i].bytes != b.clear_ranges[i].bytes) {
            why = "clear_ranges[" + std::to_string(i) + "] 字节数不同";
            return false;
        }
        if (std::memcmp(a.clear_ranges[i].ptr, b.clear_ranges[i].ptr,
                        static_cast<std::size_t>(a.clear_ranges[i].bytes)) != 0) {
            const float* fa = static_cast<const float*>(a.clear_ranges[i].ptr);
            const float* fb = static_cast<const float*>(b.clear_ranges[i].ptr);
            std::size_t nf = static_cast<std::size_t>(a.clear_ranges[i].bytes) / sizeof(float);
            std::size_t firstDiff = 0, nDiff = 0;
            for (std::size_t j = 0; j < nf; ++j) {
                if (std::memcmp(&fa[j], &fb[j], sizeof(float)) != 0) {
                    if (nDiff == 0) firstDiff = j;
                    ++nDiff;
                }
            }
            why = "clear_ranges[" + std::to_string(i) + "](" + std::to_string(a.clear_ranges[i].bytes) + "B) 缓冲不逐位一致 first=" +
                  std::to_string(firstDiff) + " nDiff=" + std::to_string(nDiff) + "/" +
                  std::to_string(nf) + " a=" + std::to_string(fa[firstDiff]) +
                  " b=" + std::to_string(fb[firstDiff]);
            return false;
        }
    }
    if (includeNextn) {
        const auto& hp = plan.hparams();
        auto cmp = [&](void* pa, void* pb, std::uint64_t nb, const char* what) -> bool {
            if (pa == nullptr && pb == nullptr) return true;
            if (pa == nullptr || pb == nullptr) {
                why = std::string("nextn ") + what + " 指针一侧为空";
                return false;
            }
            if (std::memcmp(pa, pb, static_cast<std::size_t>(nb)) != 0) {
                why = std::string("nextn ") + what + " 不逐位一致";
                return false;
            }
            return true;
        };
        const std::uint64_t kvBytes = 2ull * static_cast<std::uint64_t>(hp.n_head_kv) * a.max_ctx *
                                      static_cast<std::uint64_t>(hp.head_dim) * sizeof(float);
        const std::uint64_t idxBytes =
            static_cast<std::uint64_t>(a.max_ctx) * static_cast<std::uint64_t>(hp.indexer_key_length) *
            sizeof(float);
        const std::uint64_t pendBytes = static_cast<std::uint64_t>(hp.hc_dim) * sizeof(float);
        if (!cmp(a.nextn_kv_cpu, b.nextn_kv_cpu, kvBytes, "kv")) return false;
        if (!cmp(a.nextn_indexer_cpu, b.nextn_indexer_cpu, idxBytes, "indexer")) return false;
        if (!cmp(a.nextn_pending_h_cpu, b.nextn_pending_h_cpu, pendBytes, "pending_h")) return false;
    }
    return true;
}

std::int32_t wrongTokenOf2(std::int32_t t, std::uint32_t vocab) {
    const std::int64_t base = static_cast<std::int64_t>(vocab);
    std::int64_t w = (static_cast<std::int64_t>(t) + 1) % base;
    if (w < 0) w += base;
    if (w == static_cast<std::int64_t>(t)) w = (w + 1) % base;
    return static_cast<std::int32_t>(w);
}

// prefill：open + 一次 T=prompt 的 append（带可选 nextn hook）；lastLogits = 末行。
bool prefillSession(Fx& fx, const Qwen4expPlan& plan, const engine::Qwen4expWeights& weights,
                    Qwen4expSession& s, std::uint32_t maxCtx,
                    const std::vector<std::int32_t>& prompt, std::vector<float>& lastLogits,
                    const engine::Qwen4expNextnHook* hook = nullptr) {
    HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, maxCtx, s);
    if (!st.ok()) return false;
    const std::uint32_t vocab = static_cast<std::uint32_t>(plan.hparams().n_vocab);
    rt::BufferId lid = 0;
    void* lp = nullptr;
    rt::Bytes ob = 0;
    rt::BufferDesc d;
    d.bytes = static_cast<std::uint64_t>(prompt.size()) * vocab * sizeof(float);
    d.access = rt::Access::ReadWrite;
    if (fx.pool.allocate(d, lid, lp, ob, "i07.test").code != rt::Status::Code::Ok) return false;
    st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, s,
                                         prompt.data(), static_cast<std::uint32_t>(prompt.size()),
                                         lid, "i07.test", engine::Qwen4expLayerExport{}, hook);
    if (!st.ok()) {
        fx.pool.release(lid, "i07.test");
        return false;
    }
    const float* row = static_cast<const float*>(lp) +
                       static_cast<std::size_t>(prompt.size() - 1) * vocab;
    lastLogits.assign(row, row + vocab);
    fx.pool.release(lid, "i07.test");
    return true;
}

// 直接推进 count 步（每步 T=1 append）；lastLogits = 最后一步 append 的输出（count==0 不动）。
bool advanceOneByOne(Fx& fx, const Qwen4expPlan& plan, const engine::Qwen4expWeights& weights,
                     Qwen4expSession& s, const std::vector<std::int32_t>& toks, std::uint32_t count,
                     std::vector<float>& lastLogits, const engine::Qwen4expNextnHook* hook = nullptr) {
    const std::uint32_t vocab = static_cast<std::uint32_t>(plan.hparams().n_vocab);
    rt::BufferId lid = 0;
    void* lp = nullptr;
    rt::Bytes ob = 0;
    rt::BufferDesc d;
    d.bytes = static_cast<std::uint64_t>(vocab) * sizeof(float);
    d.access = rt::Access::ReadWrite;
    if (fx.pool.allocate(d, lid, lp, ob, "i07.test").code != rt::Status::Code::Ok) return false;
    bool ok = true;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::int32_t t = toks[i];
        const HybridStatus st = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, plan, weights, s, &t, 1, lid, "i07.test",
            engine::Qwen4expLayerExport{}, hook);
        if (!st.ok()) {
            ok = false;
            break;
        }
        const float* row = static_cast<const float*>(lp);
        lastLogits.assign(row, row + vocab);
    }
    fx.pool.release(lid, "i07.test");
    return ok;
}

bool runG10(Fx& fx, const Qwen4expPlan& plan, const engine::Qwen4expWeights& weights,
            std::uint32_t maxCtx, const std::vector<std::int32_t>& prompt, std::uint32_t steps,
            std::int32_t eosId, std::vector<std::int32_t>& tokens,
            std::vector<std::vector<float>>& stepLogits, std::string& why) {
    Qwen4expSession s;
    HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, maxCtx, s);
    if (!st.ok()) {
        why = "open: " + st.message;
        return false;
    }
    engine::Qwen4expGenerateResult g;
    st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, plan, weights, s, prompt.data(),
                                   static_cast<std::uint32_t>(prompt.size()), eosId, steps, true, g);
    engine::release_qwen4exp_session(fx.pool, &s);
    if (!st.ok()) {
        why = "g10: " + st.message;
        return false;
    }
    tokens = g.tokens;
    stepLogits = g.step_logits;
    return true;
}

// a 的每一行与 b 的前 a.size() 行逐位一致（b 可更长：G10 参照链更长）。
bool logitsBitEqual2(const std::vector<std::vector<float>>& a,
                     const std::vector<std::vector<float>>& b) {
    if (a.size() > b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) return false;
        if (!a[i].empty() && std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0)
            return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// A1. synth_truncate_state_gate：截断终态 == 直接推进 m 步（逐位，含全缓冲/cur/position/tokens）
// ---------------------------------------------------------------------------

void testSynthTruncateStateGate() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_truncate_state_gate", "设备不可用");
        return;
    }
    Synth sy;
    std::string err;
    if (!setupSynth(fx, cfg3(), sy, err)) {
        report("synth_truncate_state_gate", false, "setupSynth: " + err);
        return;
    }
    const Qwen4expPlan& plan = sy.plan;
    const engine::Qwen4expWeights& weights = sy.weights;
    const std::uint32_t vocab = static_cast<std::uint32_t>(plan.hparams().n_vocab);
    const std::uint32_t maxCtx = 64;
    const std::vector<std::int32_t> prompt = {3, 17, 25, 41};
    std::vector<std::int32_t> chain;
    std::vector<std::vector<float>> chainLogits;
    std::string why0;
    if (!runG10(fx, plan, weights, maxCtx, prompt, 16, -1, chain, chainLogits, why0)) {
        report("synth_truncate_state_gate", false, "G10 参照失败: " + why0);
        return;
    }
    struct Case {
        std::uint32_t k;
        std::uint32_t m;
    };
    const Case cases[] = {{4, 4}, {4, 3}, {4, 2}, {4, 1}, {4, 0}, {1, 1}, {1, 0},
                          {8, 8}, {8, 5}, {8, 1}, {8, 0}};
    bool allOk = true;
    std::string fail, detail;
    for (const Case& c : cases) {
        const std::uint32_t k = c.k;
        const std::uint32_t m = c.m;
        Qwen4expSession S, ref, none;
        std::vector<float> lastLogits;
        if (!prefillSession(fx, plan, weights, S, maxCtx, prompt, lastLogits)) {
            allOk = false;
            fail += " prefill 失败;";
            break;
        }
        if (!engine::open_qwen4exp_session(fx.pool, plan, maxCtx, ref).ok() ||
            !engine::fork_qwen4exp_session(fx.pool, plan, S, ref).ok()) {
            allOk = false;
            fail += " fork 失败;";
            break;
        }
        std::vector<float> refLogits;
        if (!advanceOneByOne(fx, plan, weights, ref, chain, m, refLogits)) {
            allOk = false;
            fail += " ref 推进失败;";
            break;
        }
        engine::DraftBlock d;
        d.tokens.resize(k);
        for (std::uint32_t i = 0; i < k; ++i) {
            d.tokens[i] = (i < m) ? chain[i] : wrongTokenOf2(chain[i], vocab);
        }
        d.confidence.assign(k, 0.5f);
        d.source = "scripted";
        d.block_len = k;
        engine::VerifyOptions vo;
        vo.eos_id = -1;
        vo.emit_budget = 1000;
        vo.accept_mode = engine::Qwen4expAcceptMode::Truncate;
        vo.collect_bonus_logits = true;
        engine::VerifyResult vr;
        const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, plan, weights, S,
                                                     none, d, lastLogits.data(), vr,
                                                     engine::VerifyMode::Greedy, vo, "i07.test");
        const bool fieldsOk = st.ok() && vr.accepted == m && vr.first_mismatch == m &&
                              vr.truncated == (m < k) && vr.advanced == m && vr.replayed == 0 &&
                              vr.truncate_steps == m && vr.committed == true &&
                              vr.committed_position == prompt.size() + m &&
                              vr.bonus_token == chain[m];
        std::string sw;
        const bool stateOk = fieldsOk && stateBitEqual(S, ref, plan, false, sw);
        const std::vector<float>& expectLogits = (m == 0) ? lastLogits : refLogits;
        const bool logitsOk = vr.bonus_logits.size() == vocab &&
                              std::memcmp(vr.bonus_logits.data(), expectLogits.data(),
                                          vocab * sizeof(float)) == 0;
        const bool ok = fieldsOk && stateOk && logitsOk;
        if (!ok) {
            allOk = false;
            fail += " [k=" + std::to_string(k) + " m=" + std::to_string(m) + ": fields=" +
                    std::to_string(fieldsOk) + " state=" + std::to_string(stateOk) + "(" + sw +
                    ") logits=" + std::to_string(logitsOk) + " st=" + st.message + "]";
        }
        detail += "k" + std::to_string(k) + "/m" + std::to_string(m) +
                  (ok ? ":ok " : ":FAIL ");
        engine::release_qwen4exp_session(fx.pool, &S);
        engine::release_qwen4exp_session(fx.pool, &ref);
    }
    report("synth_truncate_state_gate", allOk, fail, detail);
}

// ---------------------------------------------------------------------------
// A1b. synth_truncate_failure_releases_snapshots：截断失败出口释放分支快照（池水位断言）
//   注入四类失败（m==0 缺 inactive 快照 / replay 缺层输入捕获 / target 越界 / inactive
//   槽为 0），每次失败后池 liveCount 必须回到「捕获缓冲 + 会话自身缓冲」基线（branch 的
//   ssm_snap/conv_snap 已释放、inFlight=0、txn 清零）；另给一条成功截断作正向对照。
// ---------------------------------------------------------------------------

void testSynthTruncateFailureReleasesSnapshots() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_truncate_failure_releases_snapshots", "设备不可用");
        return;
    }
    Synth sy;
    std::string err;
    if (!setupSynth(fx, cfg3(), sy, err)) {
        report("synth_truncate_failure_releases_snapshots", false, "setupSynth: " + err);
        return;
    }
    const Qwen4expPlan& plan = sy.plan;
    const engine::Qwen4expWeights& weights = sy.weights;
    const engine::Qwen4expHparams& hp = plan.hparams();
    const std::uint32_t maxCtx = 64;
    const std::vector<std::int32_t> prompt = {3, 17, 25, 41};
    const std::vector<std::int32_t> batch = {5, 9, 13, 21};
    const std::uint32_t k = static_cast<std::uint32_t>(batch.size());
    const int nl = plan.layer_count();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    const std::uint64_t ssmInBytes = static_cast<std::uint64_t>(k) * hp.n_embd * sizeof(float);
    const std::uint64_t layerBytes = static_cast<std::uint64_t>(k) * hp.hc_dim * sizeof(float);
    const std::uint64_t stateBytes =
        static_cast<std::uint64_t>(hp.ssm_dt_rank) * hp.ssm_state * hp.ssm_state * sizeof(float);
    const std::uint64_t convBytes =
        static_cast<std::uint64_t>(hp.ssm_d_conv - 1) * hp.ssm_conv_dim * sizeof(float);
    const std::uint64_t pleBytes =
        static_cast<std::uint64_t>(hp.ple_conv_kernel > 0 ? hp.ple_conv_kernel - 1 : 0) *
        static_cast<std::uint64_t>(hp.ple_ngram_size > 0 ? hp.ple_ngram_size : 0) * hp.hc_dim *
        sizeof(float);

    struct Case {
        const char* tag;
        std::uint32_t targetOff;  // target = p + targetOff
        bool withInactive;        // capture.inactive_bufs 是否给
        bool zeroInactive;        // inactive_bufs 句柄全 0（m==0 时缺快照）
        int dropLayerBuf;         // 该层 layer_bufs 置 0（replay 失败注入）
        bool expectOk;            // true = 正向对照（正常截断）
    };
    const Case cases[] = {
        {"m0_no_inactive", 0, false, false, -1, false},
        {"replay_missing_layer_capture", 2, true, false, 0, false},
        {"target_out_of_range", k + 3, true, false, -1, false},
        {"m0_zero_inactive", 0, true, true, -1, false},
        {"ok_truncate_m2", 2, true, false, -1, true},
    };
    bool allOk = true;
    std::string fail, detail;
    for (const Case& c : cases) {
        Qwen4expSession S;
        std::vector<float> lastLogits;
        if (!prefillSession(fx, plan, weights, S, maxCtx, prompt, lastLogits)) {
            allOk = false;
            fail += std::string(c.tag) + ": prefill 失败;";
            continue;
        }
        const std::uint32_t p = S.position;
        std::vector<rt::BufferId> layerBufs(static_cast<std::size_t>(nl), 0);
        std::vector<rt::BufferId> pleInBufs(static_cast<std::size_t>(nl), 0);
        std::vector<rt::BufferId> inactive(static_cast<std::size_t>(nl) * 3, 0);
        std::vector<rt::BufferId> owned;
        bool allocOk = true;
        for (int il = 0; il < nl && allocOk; ++il) {
            const Qwen4expLayerKind kind = plan.layer_kind(il);
            if (kind == Qwen4expLayerKind::Attn) continue;
            if (il != c.dropLayerBuf) {
                rt::BufferId id = 0;
                void* ptr = nullptr;
                if (!allocBuf(fx.pool, ssmInBytes, id, ptr, err)) {
                    allocOk = false;
                    break;
                }
                owned.push_back(id);
                layerBufs[static_cast<std::size_t>(il)] = id;
            }
            if (kind == Qwen4expLayerKind::Ple) {
                rt::BufferId id = 0;
                void* ptr = nullptr;
                if (!allocBuf(fx.pool, layerBytes, id, ptr, err)) {
                    allocOk = false;
                    break;
                }
                owned.push_back(id);
                pleInBufs[static_cast<std::size_t>(il)] = id;
            }
            if (c.withInactive && !c.zeroInactive) {
                for (int which = 0; which < 3 && allocOk; ++which) {
                    if (which == 2 && kind != Qwen4expLayerKind::Ple) continue;
                    const std::uint64_t nb =
                        which == 0 ? stateBytes : (which == 1 ? convBytes : pleBytes);
                    if (nb == 0) continue;
                    rt::BufferId id = 0;
                    void* ptr = nullptr;
                    if (!allocBuf(fx.pool, nb, id, ptr, err)) {
                        allocOk = false;
                        break;
                    }
                    owned.push_back(id);
                    inactive[static_cast<std::size_t>(il) * 3 + static_cast<std::size_t>(which)] = id;
                }
            }
        }
        rt::BufferId trunk = 0;
        void* tp = nullptr;
        if (allocOk && !allocBuf(fx.pool, layerBytes, trunk, tp, err)) allocOk = false;
        if (!allocOk) {
            allOk = false;
            fail += " [" + std::string(c.tag) + ": 捕获缓冲分配失败: " + err + "]";
            for (rt::BufferId id : owned) fx.pool.release(id, "i07.test");
            if (trunk != 0) fx.pool.release(trunk, "i07.test");
            engine::release_qwen4exp_session(fx.pool, &S);
            continue;
        }
        const std::uint64_t liveCapture = fx.pool.stats().liveCount;
        engine::Qwen4expAcceptCapture cap;
        cap.layer_bufs = layerBufs.data();
        cap.ple_in_bufs = pleInBufs.data();
        cap.trunk_buf = trunk;
        cap.nextn_pending_buf = 0;
        cap.inactive_bufs = c.withInactive ? inactive.data() : nullptr;
        cap.tokens = k;
        bool ok = true;
        std::string w;
        HybridStatus st =
            engine::branch_qwen4exp_session(fx.pool, plan, S, engine::kQwen4expStateAll, "i07.test");
        if (!st.ok()) {
            ok = false;
            w = "branch 失败: " + st.message;
        } else if (fx.pool.stats().liveCount != liveCapture + 2) {
            ok = false;
            w = "branch 后池 live 数 " + std::to_string(fx.pool.stats().liveCount) +
                " != 捕获后基线+2";
        }
        if (ok) {
            rt::BufferId lid = 0;
            void* lp = nullptr;
            rt::Bytes ob = 0;
            rt::BufferDesc d;
            d.bytes = static_cast<std::uint64_t>(k) * vocab * sizeof(float);
            d.access = rt::Access::ReadWrite;
            if (fx.pool.allocate(d, lid, lp, ob, "i07.test").code != rt::Status::Code::Ok) {
                ok = false;
                w = "批量 logits 缓冲分配失败";
            } else {
                st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, S,
                                                     batch.data(), k, lid, "i07.test",
                                                     engine::Qwen4expLayerExport{}, nullptr, &cap);
                fx.pool.release(lid, "i07.test");
                if (!st.ok()) {
                    ok = false;
                    w = "批量 append 失败: " + st.message;
                }
            }
        }
        if (ok) {
            const std::uint32_t target = p + c.targetOff;
            const HybridStatus ts = engine::truncate_qwen4exp_session(
                fx.cache, fx.queues, fx.pool, plan, weights, S, target, cap, "i07.test");
            if (c.expectOk != ts.ok()) {
                ok = false;
                w = std::string("truncate 期望 ") + (c.expectOk ? "成功" : "失败") + "，实际 " +
                    (ts.ok() ? "成功" : "失败(" + ts.message + ")");
            } else if (c.expectOk && S.position != target) {
                ok = false;
                w = "成功截断后 position != target";
            }
        }
        // 失败或成功之后：分支快照都必须已释放（池水位回到捕获后基线）。
        const rt::BufferStats after = fx.pool.stats();
        if (ok) {
            if (after.liveCount != liveCapture) {
                ok = false;
                w = "池 live 数 " + std::to_string(after.liveCount) + " != 捕获后基线 " +
                    std::to_string(liveCapture) + "（分支快照泄漏）";
            } else if (after.inFlightCount != 0) {
                ok = false;
                w = "池仍有在途块 inFlight=" + std::to_string(after.inFlightCount);
            } else if (S.txn.mask != 0 || S.txn.ssm_snap != 0 || S.txn.conv_snap != 0 ||
                       S.txn.ssm_snap_ptr != nullptr || S.txn.conv_snap_ptr != nullptr) {
                ok = false;
                w = "分支事务未清（mask/snap 句柄残留）";
            }
        }
        for (rt::BufferId id : owned) fx.pool.release(id, "i07.test");
        fx.pool.release(trunk, "i07.test");
        if (ok && fx.pool.stats().liveCount !=
                      liveCapture - static_cast<std::uint64_t>(owned.size() + 1)) {
            ok = false;
            w = "释放捕获缓冲后池 live 数异常";
        }
        engine::release_qwen4exp_session(fx.pool, &S);
        if (!ok) {
            allOk = false;
            fail += " [" + std::string(c.tag) + ": " + w + "]";
        }
        detail += std::string(c.tag) + (ok ? ":ok " : ":FAIL ");
    }
    report("synth_truncate_failure_releases_snapshots", allOk, fail, detail);
}

// ---------------------------------------------------------------------------
// A2. synth_truncate_generate_hard_gate：投机循环 truncate == G10（tokens + 逐位 logits）
// ---------------------------------------------------------------------------

void testSynthTruncateGenerateHardGate() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_truncate_generate_hard_gate", "设备不可用");
        return;
    }
    Synth sy;
    std::string err;
    if (!setupSynth(fx, cfg3(), sy, err)) {
        report("synth_truncate_generate_hard_gate", false, "setupSynth: " + err);
        return;
    }
    const Qwen4expPlan& plan = sy.plan;
    const engine::Qwen4expWeights& weights = sy.weights;
    const std::uint32_t maxCtx = 96;
    const std::vector<std::int32_t> prompt = {3, 17, 25, 41};
    const std::uint32_t steps = 32;
    std::vector<std::int32_t> chain;
    std::vector<std::vector<float>> chainLogits;
    std::string why;
    if (!runG10(fx, plan, weights, maxCtx, prompt, 64, -1, chain, chainLogits, why)) {
        report("synth_truncate_generate_hard_gate", false, "G10 参照失败: " + why);
        return;
    }
    EnvVar envSpec{"QWEN4EXP_SPEC"};
    EnvVar envMode{"QWEN4EXP_ACCEPT_MODE"};
    envSpec.set("1");
    bool allOk = true;
    std::string fail, detail;
    struct Cfg {
        std::uint32_t k;
        const char* mode;
    };
    const Cfg cfgs[] = {{4, "truncate"}, {8, "truncate"}, {1, "truncate"}, {4, "replay"}, {4, ""}};
    for (const Cfg& c : cfgs) {
        envMode.set(c.mode);
        // 调度：全对 / 部分 m=2 / 全错 / 部分 m=1 / 空块 循环（覆盖四模式 + 空块退回）。
        std::vector<engine::DraftInjection> sched;
        sched.push_back(engine::DraftInjection{engine::DraftInjection::Pattern::AllCorrect, 0});
        sched.push_back(engine::DraftInjection{engine::DraftInjection::Pattern::Partial, 2});
        sched.push_back(engine::DraftInjection{engine::DraftInjection::Pattern::AllWrong, 0});
        sched.push_back(engine::DraftInjection{engine::DraftInjection::Pattern::Partial, 1});
        sched.push_back(engine::DraftInjection{engine::DraftInjection::Pattern::Empty, 0});
        engine::ScriptedDraftSource src("scripted", chain, c.k, sched, prompt.size());
        Qwen4expSession s;
        if (!engine::open_qwen4exp_session(fx.pool, plan, maxCtx, s).ok()) {
            allOk = false;
            fail += " open 失败;";
            break;
        }
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = c.k;
        cfg.collect_step_logits = true;
        engine::Qwen4expSpecResult out;
        const HybridStatus st = engine::generate_qwen4exp_spec(
            fx.cache, fx.queues, fx.pool, plan, weights, s, prompt.data(),
            static_cast<std::uint32_t>(prompt.size()), -1, steps, &src, cfg, out);
        const std::uint32_t endPos = s.position;
        engine::release_qwen4exp_session(fx.pool, &s);
        const bool isTrunc = std::strcmp(c.mode, "truncate") == 0;
        bool tokOk = st.ok() && out.tokens.size() == steps;
        for (std::uint32_t i = 0; tokOk && i < steps; ++i) {
            if (out.tokens[i] != chain[i]) tokOk = false;
        }
        const bool lgOk = tokOk && logitsBitEqual2(out.step_logits, chainLogits);
        // 不变量：非末轮 position_after == position_before + accepted + (correction_emitted?1:0)；
        // 末轮 position_after == position_before + advanced。
        bool invOk = true;
        std::uint64_t advSum = 0;
        for (std::size_t i = 0; i < out.rounds.size(); ++i) {
            const auto& r = out.rounds[i];
            const bool last = (i + 1 == out.rounds.size());
            if (isTrunc) {
                advSum += r.advanced;
                if (r.replayed != 0) invOk = false;
                if (r.truncated != (r.advanced < r.draft_len)) invOk = false;
                if (r.truncate_steps != r.advanced) invOk = false;
            }
            if (last) {
                if (r.position_after != r.position_before + r.advanced) invOk = false;
            } else {
                if (r.position_after != r.position_before + r.accepted +
                                           (r.correction_emitted ? 1u : 0u)) invOk = false;
            }
        }
        bool statOk = true;
        if (isTrunc) {
            statOk = out.stats.truncate_steps == advSum && out.stats.replay_steps == 0 &&
                     out.stats.truncated_rounds > 0 &&
                     out.stats.truncate_steps + out.stats.empty_blocks * 0 > 0;
        } else {
            statOk = out.stats.truncate_steps == 0 && out.stats.truncated_rounds == 0;
        }
        const bool ok = tokOk && lgOk && invOk && statOk;
        if (!ok) {
            allOk = false;
            fail += " [k=" + std::to_string(c.k) + " mode=" + std::string(c.mode) + ": tok=" +
                    std::to_string(tokOk) + " logits=" + std::to_string(lgOk) + " inv=" +
                    std::to_string(invOk) + " stats=" + std::to_string(statOk) + " st=" + st.message + "]";
        }
        detail += "k" + std::to_string(c.k) + "/" + (c.mode[0] ? c.mode : "unset") +
                  "(rounds=" + std::to_string(out.stats.rounds) + ",trunc=" +
                  std::to_string(out.stats.truncated_rounds) + ",tsteps=" +
                  std::to_string(out.stats.truncate_steps) + ",replay=" +
                  std::to_string(out.stats.replay_steps) + ",endPos=" + std::to_string(endPos) + ") ";
    }
    report("synth_truncate_generate_hard_gate", allOk, fail, detail);
}

// ---------------------------------------------------------------------------
// A3. synth_truncate_rope_cache：H03 rope cache 开启时截断状态/后续生成仍逐位一致
// ---------------------------------------------------------------------------

void testSynthTruncateRopeCache() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_truncate_rope_cache", "设备不可用");
        return;
    }
    Synth sy;
    std::string err;
    if (!setupSynth(fx, cfg3(), sy, err)) {
        report("synth_truncate_rope_cache", false, "setupSynth: " + err);
        return;
    }
    const Qwen4expPlan& plan = sy.plan;
    const engine::Qwen4expWeights& weights = sy.weights;
    const std::uint32_t vocab = static_cast<std::uint32_t>(plan.hparams().n_vocab);
    const std::uint32_t maxCtx = 64;
    const std::vector<std::int32_t> prompt = {3, 17, 25, 41};
    // rope cache 开：H03 开关进程内缓存，先复位按 env 读取再置 1（结束时复位 -1）。
    engine::h03_set_switch(engine::H03Switch::RopeCache, -1);
    EnvVar envRope{"QWEN4EXP_H03_FUSE_ROPE_CACHE"};
    envRope.set("1");
    engine::h03_set_switch(engine::H03Switch::RopeCache, -1);
    std::vector<std::int32_t> chain;
    std::vector<std::vector<float>> chainLogits;
    std::string why0;
    if (!runG10(fx, plan, weights, maxCtx, prompt, 40, -1, chain, chainLogits, why0)) {
        report("synth_truncate_rope_cache", false, "G10 参照失败: " + why0);
        engine::h03_set_switch(engine::H03Switch::RopeCache, -1);
        return;
    }
    bool allOk = true;
    std::string fail, detail;
    const std::uint32_t ks[] = {4, 8};
    for (std::uint32_t k : ks) {
        for (std::uint32_t m : {2u, 0u, k}) {
            Qwen4expSession S, ref, none;
            std::vector<float> lastLogits;
            if (!prefillSession(fx, plan, weights, S, maxCtx, prompt, lastLogits)) {
                allOk = false;
                fail += " prefill;";
                break;
            }
            if (!engine::open_qwen4exp_session(fx.pool, plan, maxCtx, ref).ok() ||
                !engine::fork_qwen4exp_session(fx.pool, plan, S, ref).ok()) {
                allOk = false;
                fail += " fork;";
                break;
            }
            std::vector<float> refLogits;
            advanceOneByOne(fx, plan, weights, ref, chain, m, refLogits);
            engine::DraftBlock d;
            d.tokens.resize(k);
            for (std::uint32_t i = 0; i < k; ++i)
                d.tokens[i] = (i < m) ? chain[i] : wrongTokenOf2(chain[i], vocab);
            d.confidence.assign(k, 0.5f);
            d.source = "scripted";
            d.block_len = k;
            engine::VerifyOptions vo;
            vo.eos_id = -1;
            vo.emit_budget = 1000;
            vo.accept_mode = engine::Qwen4expAcceptMode::Truncate;
            engine::VerifyResult vr;
            const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, plan,
                                                         weights, S, none, d, lastLogits.data(),
                                                         vr, engine::VerifyMode::Greedy, vo,
                                                         "i07.test");
            std::string sw;
            bool stateOk = st.ok() && vr.accepted == m && stateBitEqual(S, ref, plan, false, sw);
            // 截断后继续推进 2 步（用同一续写 token），两边结果（token/logits/状态）逐位一致
            // （检验 rope cache 保留的 [0, target/ratio) 块仍有效）。
            if (stateOk) {
                std::vector<float> l1, l2;
                const std::vector<std::int32_t> nxt = {chain[m], chain[m + 1]};
                const bool a = advanceOneByOne(fx, plan, weights, S, nxt, 2, l1);
                const bool b = advanceOneByOne(fx, plan, weights, ref, nxt, 2, l2);
                stateOk = a && b && l1 == l2 && stateBitEqual(S, ref, plan, false, sw);
            }
            if (!stateOk) {
                allOk = false;
                fail += " [k=" + std::to_string(k) + " m=" + std::to_string(m) + " " + sw + " st=" +
                        st.message + "]";
            }
            detail += "k" + std::to_string(k) + "/m" + std::to_string(m) +
                      (stateOk ? ":ok " : ":FAIL ");
            engine::release_qwen4exp_session(fx.pool, &S);
            engine::release_qwen4exp_session(fx.pool, &ref);
        }
    }
    // rope cache 开 + 生成循环（truncate）与 G10 一致。
    {
        EnvVar envSpec{"QWEN4EXP_SPEC"};
        EnvVar envMode{"QWEN4EXP_ACCEPT_MODE"};
        envSpec.set("1");
        envMode.set("truncate");
        std::vector<engine::DraftInjection> sched;
        sched.push_back(engine::DraftInjection{engine::DraftInjection::Pattern::AllCorrect, 0});
        sched.push_back(engine::DraftInjection{engine::DraftInjection::Pattern::Partial, 2});
        sched.push_back(engine::DraftInjection{engine::DraftInjection::Pattern::AllWrong, 0});
        engine::ScriptedDraftSource src("scripted", chain, 4, sched, prompt.size());
        Qwen4expSession s;
        engine::open_qwen4exp_session(fx.pool, plan, maxCtx, s);
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = 4;
        cfg.collect_step_logits = true;
        engine::Qwen4expSpecResult out;
        const HybridStatus st = engine::generate_qwen4exp_spec(
            fx.cache, fx.queues, fx.pool, plan, weights, s, prompt.data(),
            static_cast<std::uint32_t>(prompt.size()), -1, 24, &src, cfg, out);
        engine::release_qwen4exp_session(fx.pool, &s);
        bool ok = st.ok() && out.tokens.size() == 24;
        for (std::uint32_t i = 0; ok && i < 24; ++i) {
            if (out.tokens[i] != chain[i]) ok = false;
        }
        ok = ok && logitsBitEqual2(out.step_logits, chainLogits);
        if (!ok) {
            allOk = false;
            fail += " [gen24 不一致 st=" + st.message + "]";
        }
        detail += "gen24=" + std::to_string(ok) + " ";
    }
    engine::h03_set_switch(engine::H03Switch::RopeCache, -1);
    report("synth_truncate_rope_cache", allOk, fail, detail);
}

// ---------------------------------------------------------------------------
// A4. synth_truncate_switch：QWEN4EXP_ACCEPT_MODE 解析
// ---------------------------------------------------------------------------

void testTruncateSwitch() {
    EnvVar envMode{"QWEN4EXP_ACCEPT_MODE"};
    envMode.unset();
    const bool d = engine::qwen4exp_accept_mode_from_env() == engine::Qwen4expAcceptMode::Replay;
    envMode.set("replay");
    const bool r = engine::qwen4exp_accept_mode_from_env() == engine::Qwen4expAcceptMode::Replay;
    envMode.set("truncate");
    const bool t = engine::qwen4exp_accept_mode_from_env() == engine::Qwen4expAcceptMode::Truncate;
    envMode.set("TRUNCATE");
    const bool u = engine::qwen4exp_accept_mode_from_env() == engine::Qwen4expAcceptMode::Replay;
    envMode.set("1");
    const bool o = engine::qwen4exp_accept_mode_from_env() == engine::Qwen4expAcceptMode::Replay;
    report("synth_truncate_switch", d && r && t && u && o,
           "unset=" + std::to_string(d) + " replay=" + std::to_string(r) +
               " truncate=" + std::to_string(t) + " TRUNCATE->replay=" + std::to_string(u) +
               " 1->replay=" + std::to_string(o),
           "QWEN4EXP_ACCEPT_MODE 只认恰好 \"truncate\"；默认/其他 = Replay");
}

// ---------------------------------------------------------------------------
// B. 自适应选择器（纯逻辑合成序列）
// ---------------------------------------------------------------------------

void testAdaptiveCostModel() {
    using engine::AdaptiveCandidate;
    engine::AdaptiveConfig cfgT;  // truncate=true
    engine::AdaptiveCostModel cost;
    const AdaptiveCandidate lk8{"lookup", 8};
    const AdaptiveCandidate lk4{"lookup", 4};
    const AdaptiveCandidate df8{"dflash", 8};
    const double beT = engine::adaptive_breakeven_accept(lk8, cfgT, cost);
    const double r71 = engine::adaptive_predicted_rate(lk8, 0.714, cfgT, cost);
    const double r85 = engine::adaptive_predicted_rate(lk8, 0.85, cfgT, cost);
    const double r25 = engine::adaptive_predicted_rate(lk8, 0.25, cfgT, cost);
    const double off = 1.0 / cost.step_sec;
    engine::AdaptiveConfig cfgR;
    cfgR.truncate = false;
    const double beR = engine::adaptive_breakeven_accept(lk8, cfgR, cost);
    const double r71r = engine::adaptive_predicted_rate(lk8, 0.714, cfgR, cost);
    const double dflashRate = engine::adaptive_predicted_rate(df8, 0.3, cfgT, cost);
    const double dflashOpt = engine::adaptive_predicted_rate(df8, 1.0, cfgT, cost);
    const double be4 = engine::adaptive_breakeven_accept(lk4, cfgT, cost);
    // 判据：截断 k8 盈亏平衡 p* ∈ (0.70, 0.85)；p=0.714（I-int 实测 lookup 长 prompt 接受率）
    // 在 H07-tuned 基线（step 0.34 s）下仍低于盈亏平衡 → 不净胜；p=0.85 以上才净胜；阈值
    // accept_threshold=0.78 ≥ p*（k4 0.73 / k8 0.77）；replay 无解（1.0）；dflash 连乐观速率
    // （p=1.0）都低于关闭基线 → 永不选。
    const bool ok = beT > 0.70 && beT < 0.85 && beT <= cfgT.accept_threshold && be4 <= cfgT.accept_threshold &&
                    r71 < off && r85 > off && r25 < off && beR >= 1.0 && r71r < off &&
                    dflashRate < off && dflashOpt < off;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "off=%.3f/s | truncate k8: breakeven p*=%.3f rate(0.714)=%.3f rate(0.85)=%.3f "
                  "rate(0.25)=%.3f | replay k8: breakeven=%.3f rate(0.714)=%.3f | truncate k4: p*=%.3f | "
                  "dflash p=0.3: %.3f/s p=1.0(乐观): %.3f/s | threshold=%.2f",
                  off, beT, r71, r85, r25, beR, r71r, be4, dflashRate, dflashOpt, cfgT.accept_threshold);
    report("adaptive_cost_model", ok, std::string("成本模型判据不满足: ") + buf, buf);
}

void testAdaptiveHighLowHigh() {
    using engine::AdaptiveCandidate;
    using engine::AdaptiveConfig;
    using engine::AdaptiveCostModel;
    using engine::AdaptiveObservation;
    AdaptiveConfig cfg;
    AdaptiveCostModel cost;
    engine::AdaptiveSelector sel({AdaptiveCandidate{"lookup", 8}}, cfg, cost);
    // 序列：高（0.875）→ 低（0.125）→ 高（0.875）。
    std::vector<int> chosen;
    std::vector<std::string> phase;
    for (int r = 0; r < 60; ++r) {
        const int c = sel.choose();
        chosen.push_back(c);
        const bool high = (r < 10) || (r >= 34);
        AdaptiveObservation obs;
        if (c >= 0) {
            obs.draft_len = 8;
            obs.accepted = high ? 7 : 1;
            obs.emitted = obs.accepted + 1;
            obs.round_sec = high ? 1.1 : 0.9;
        } else {
            obs.draft_len = 0;
            obs.accepted = 0;
            obs.emitted = 1;
            obs.round_sec = 0.46;
        }
        sel.observe(c, obs);
        phase.push_back(high ? "H" : "L");
    }
    // 期望：前 10 轮高 → 全程选 0；低命中开始后 ≤4 轮内停用（选 -1）；退避到期后（低命中仍持续时）
    // 探测失败再次停用；34 轮后回到高命中 → 恢复选 0。
    bool earlyOk = true;
    for (int r = 2; r < 10; ++r)
        if (chosen[r] != 0) earlyOk = false;
    int firstOff = -1;
    for (int r = 10; r < 34; ++r)
        if (chosen[r] == -1) {
            firstOff = r;
            break;
        }
    const bool disabledFast = firstOff >= 10 && firstOff <= 14;
    int offCount = 0, probeCount = 0;
    for (int r = 10; r < 34; ++r) {
        if (chosen[r] == -1) ++offCount;
        else ++probeCount;
    }
    // 低命中段（24 轮）：退避 8 + 16（探测失败翻倍）→ 探测轮数 = 2 + 2 = 4 轮，其余关闭。
    const bool backoffOk = offCount >= 16 && probeCount <= 8;
    int lastHighChosen = -1;
    for (int r = 40; r < 60; ++r)
        if (chosen[r] == 0) lastHighChosen = r;
    const bool recovered = lastHighChosen >= 40;
    // 恢复后保持选中（不来回抖）
    bool stable = true;
    for (int r = 44; r < 60; ++r)
        if (chosen[r] != 0) stable = false;
    const bool ok = earlyOk && disabledFast && backoffOk && recovered && stable;
    std::string seq;
    for (int r = 0; r < 60; ++r) seq += (chosen[r] == 0 ? "0" : "-");
    report("adaptive_high_low_high", ok,
           "early=" + std::to_string(earlyOk) + " firstOff=" + std::to_string(firstOff) +
               " offCount=" + std::to_string(offCount) + " probeCount=" + std::to_string(probeCount) +
               " recovered=" + std::to_string(recovered) + " stable=" + std::to_string(stable),
           "choices(60)=" + seq);
}

void testAdaptiveLowHitHysteresis() {
    using engine::AdaptiveCandidate;
    using engine::AdaptiveConfig;
    using engine::AdaptiveCostModel;
    using engine::AdaptiveObservation;
    AdaptiveConfig cfg;
    AdaptiveCostModel cost;
    // 候选：lookup@8（强，p=0.875）、dflash@8（弱，p=0.125 且草稿 4 s）、lookup@4（弱，p=0.125）。
    engine::AdaptiveSelector sel(
        {AdaptiveCandidate{"lookup", 8}, AdaptiveCandidate{"dflash", 8}, AdaptiveCandidate{"lookup", 4}},
        cfg, cost);
    std::vector<int> chosen;
    std::vector<int> runLen(3, 0), maxRun(3, 0), total(3, 0);
    int curRunCand = -1, curRun = 0;
    for (int r = 0; r < 80; ++r) {
        const int c = sel.choose();
        chosen.push_back(c);
        if (c >= 0) {
            ++total[static_cast<std::size_t>(c)];
            if (c == curRunCand) {
                ++curRun;
            } else {
                curRunCand = c;
                curRun = 1;
            }
            maxRun[static_cast<std::size_t>(c)] =
                std::max(maxRun[static_cast<std::size_t>(c)], curRun);
        } else {
            curRunCand = -1;
            curRun = 0;
        }
        AdaptiveObservation obs;
        if (c >= 0) {
            const bool good = (c == 0);
            obs.draft_len = 8;
            obs.accepted = good ? 7 : 1;
            obs.emitted = obs.accepted + 1;
            obs.round_sec = good ? 1.1 : (c == 1 ? 5.0 : 0.9);
        } else {
            obs.draft_len = 0;
            obs.emitted = 1;
            obs.round_sec = 0.46;
        }
        sel.observe(c, obs);
    }
    // 强源 lookup@8 在探索后成为 active；两个弱源每个退避周期最多被探测 min_rounds=2 轮（不持续误选）。
    const bool strongActive = maxRun[0] >= 30;
    const bool weak1Bounded = maxRun[1] <= 2;
    const bool weak2Bounded = maxRun[2] <= 2;
    const bool weak1Rare = total[1] <= 10;
    const bool weak2Rare = total[2] <= 10;
    const bool ok = strongActive && weak1Bounded && weak2Bounded && weak1Rare && weak2Rare;
    report("adaptive_low_hit_hysteresis", ok,
           "strongActive=" + std::to_string(strongActive) + " dflash maxRun=" +
               std::to_string(maxRun[1]) + " total=" + std::to_string(total[1]) +
               " lookup4 maxRun=" + std::to_string(maxRun[2]) + " total=" + std::to_string(total[2]) +
               " lookup8 maxRun=" + std::to_string(maxRun[0]) + " total=" + std::to_string(total[0]),
           "80 轮：dflash 选中 " + std::to_string(total[1]) + " 轮（最长连续 " +
               std::to_string(maxRun[1]) + "）；lookup@4 弱源 " + std::to_string(total[2]) +
               " 轮（最长连续 " + std::to_string(maxRun[2]) + "）；lookup@8 强源 " +
               std::to_string(total[0]) + " 轮");
}

void testAdaptiveSwitchMargin() {
    using engine::AdaptiveCandidate;
    using engine::AdaptiveConfig;
    using engine::AdaptiveCostModel;
    using engine::AdaptiveObservation;
    AdaptiveConfig cfg;
    AdaptiveCostModel cost;
    // 两个候选同为 lookup@8（成本相同），只靠接受率区分：p0=0.82, p1=0.85 → 预测速率比 ~1.09 < 1.15
    // → 迟滞：不切换。随后 p1=0.95 → 比 ~1.5 > 1.15 → 连续 switch_confirm=2 次评估后切换。
    engine::AdaptiveSelector sel({AdaptiveCandidate{"lookup", 8}, AdaptiveCandidate{"lookup", 8}}, cfg,
                                 cost);
    auto acc = [](int cand, double p) -> std::uint32_t {
        const int n = 8;
        std::uint32_t a = static_cast<std::uint32_t>(std::lround(p * n));
        (void)cand;
        return a;
    };
    double p1 = 0.85;
    std::vector<int> chosen;
    for (int r = 0; r < 40; ++r) {
        const int c = sel.choose();
        chosen.push_back(c);
        AdaptiveObservation obs;
        if (c >= 0) {
            obs.draft_len = 8;
            obs.accepted = (c == 0) ? acc(0, 0.82) : acc(1, p1);
            obs.emitted = obs.accepted + 1;
            obs.round_sec = 1.1;
        } else {
            obs.draft_len = 0;
            obs.emitted = 1;
            obs.round_sec = 0.46;
        }
        sel.observe(c, obs);
        if (r == 29) p1 = 0.95;  // 第 30 轮起候选 1 明显更好
    }
    // 探索 2 轮/候选 → 之后选 p 更高的候选 1（0.85 vs 0.82，但速率比 1.09 < 1.15 → 迟滞不切？
    // 探索结束时 active 是候选 1（最后探索的）→ 保持；为检验迟滞，构造：探索后 active=1（p1=0.85），
    // 候选 0 的速率（p=0.82）不领先 → 不切回；之后 p1=0.95 → 仍选 1。改测：把候选 0 视为当前 active。
    // 直接检查：第 10..29 轮（p1=0.85）active 稳定为同一候选，且不出现 0↔1 抖动；
    // 第 30 轮后若切换则切到速率更高者并保持。
    int switches = 0;
    for (int r = 1; r < 40; ++r)
        if (chosen[r] != chosen[r - 1]) ++switches;
    bool stable10to29 = true;
    for (int r = 10; r < 30; ++r)
        if (chosen[r] != chosen[10]) stable10to29 = false;
    // 迟滞（直接算速率比）：0.85 vs 0.82 → 不切换；0.95 vs 0.82 → 切换。
    const double r82 = engine::adaptive_predicted_rate(AdaptiveCandidate{"lookup", 8}, 0.82, cfg, cost);
    const double r85 = engine::adaptive_predicted_rate(AdaptiveCandidate{"lookup", 8}, 0.85, cfg, cost);
    const double r95 = engine::adaptive_predicted_rate(AdaptiveCandidate{"lookup", 8}, 0.95, cfg, cost);
    const bool marginOk = r85 < r82 * (1.0 + cfg.switch_margin) && r95 > r82 * (1.0 + cfg.switch_margin);
    // 第二段：active 是候选 0（p=0.82），候选 1 先 0.85（不切）后 0.95（连续 2 次领先 → 切）。
    engine::AdaptiveSelector sel2({AdaptiveCandidate{"lookup", 8}, AdaptiveCandidate{"lookup", 8}}, cfg,
                                  cost);
    std::vector<int> ch2;
    double p1b = 0.85;
    for (int r = 0; r < 60; ++r) {
        const int c = sel2.choose();
        ch2.push_back(c);
        AdaptiveObservation obs;
        if (c >= 0) {
            obs.draft_len = 8;
            obs.accepted = (c == 0) ? acc(0, 0.82) : acc(1, p1b);
            obs.emitted = obs.accepted + 1;
            obs.round_sec = 1.1;
        } else {
            obs.draft_len = 0;
            obs.emitted = 1;
            obs.round_sec = 0.46;
        }
        sel2.observe(c, obs);
        if (r == 34) p1b = 0.95;
    }
    // 在 p1b=0.95 段（第 35 轮起，先要喂 2 轮让窗口 p 变高，再连续 2 次评估领先）→ 60 轮内应切到 1。
    bool switchedTo1 = false;
    for (int r = 40; r < 60; ++r)
        if (ch2[r] == 1) switchedTo1 = true;
    bool stays1 = true;
    for (int r = 55; r < 60; ++r)
        if (ch2[r] != 1) stays1 = false;
    const bool ok = marginOk && stable10to29 && switchedTo1 && stays1;
    report("adaptive_switch_margin", ok,
           "marginOk=" + std::to_string(marginOk) + " stable=" + std::to_string(stable10to29) +
               " switches=" + std::to_string(switches) + " switchedTo1=" + std::to_string(switchedTo1) +
               " stays1=" + std::to_string(stays1),
           "rate(0.82)=" + std::to_string(r82) + " rate(0.85)=" + std::to_string(r85) +
               " rate(0.95)=" + std::to_string(r95) + " margin=1.15");
}

void testAdaptiveOffWhenReplayLoses() {
    using engine::AdaptiveCandidate;
    using engine::AdaptiveConfig;
    using engine::AdaptiveCostModel;
    using engine::AdaptiveObservation;
    AdaptiveConfig cfg;
    cfg.truncate = false;  // replay 成本模型：每接受位重放一次全层前向
    AdaptiveCostModel cost;
    engine::AdaptiveSelector sel({AdaptiveCandidate{"lookup", 8}}, cfg, cost);
    std::vector<int> chosen;
    for (int r = 0; r < 30; ++r) {
        const int c = sel.choose();
        chosen.push_back(c);
        AdaptiveObservation obs;
        if (c >= 0) {
            obs.draft_len = 8;
            obs.accepted = 7;  // p=0.875：高接受率
            obs.emitted = 8;
            obs.round_sec = 3.0;
        } else {
            obs.draft_len = 0;
            obs.emitted = 1;
            obs.round_sec = 0.46;
        }
        sel.observe(c, obs);
    }
    // 期望：探索 2 轮后预测速率（replay）低于关闭基线 → 连续 2 次评估后关闭；之后保持关闭
    // （每 recheck_rounds=4 轮只给 1 轮探测机会，探测仍低于基线就立刻再关）。
    int offCount = 0, onTail = 0;
    for (int c : chosen)
        if (c == -1) ++offCount;
    for (int r = 20; r < 30; ++r)
        if (chosen[r] >= 0) ++onTail;
    bool noLongOn = true;
    int run = 0;
    for (int r = 12; r < 30; ++r) {
        if (chosen[r] >= 0) {
            ++run;
            if (run > 1) noLongOn = false;
        } else {
            run = 0;
        }
    }
    const bool ok = offCount >= 15 && onTail <= 3 && noLongOn;
    std::string seqDbg;
    for (int c : chosen) seqDbg += (c >= 0 ? "0" : "-");
    report("adaptive_off_when_replay_loses", ok,
           "offCount=" + std::to_string(offCount) + " onTail=" + std::to_string(onTail) +
               " noLongOn=" + std::to_string(noLongOn),
           "replay 成本模型 + p=0.875：预测速率低于关闭基线 → 关闭（回单步）；周期探测每 4 轮至多 1 轮 | choices=" + seqDbg);
}

// ---------------------------------------------------------------------------
// C. 真模型（gated）
// ---------------------------------------------------------------------------

struct RealEnv {
    Fx fx;
    Qwen4expPlan plan;
    engine::Qwen4expWeights weights;
    std::string specPath;
    std::string modelDir;
    bool ok = false;
    std::string why;
    bool init() {
        specPath = envOrDefault("I07_SPEC", std::string(I07_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json");
        modelDir = envOrDefault("I07_MODEL_DIR", I07_MODEL_DIR_DEFAULT);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
            why = "spec 不存在: " + specPath;
            return false;
        }
        const Qwen4expPlanStatus ps = Qwen4expPlan::load(specPath, plan);
        if (!ps.ok()) {
            why = "spec 加载失败: " + ps.message;
            return false;
        }
        const HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, modelDir, weights);
        if (!st.ok()) {
            why = "主模型权重加载失败: " + st.message;
            return false;
        }
        ok = true;
        return true;
    }
    ~RealEnv() {
        if (ok) engine::release_qwen4exp_weights(fx.pool, &weights);
    }
};

// 真模型截断终态门：k=8 × m∈{0,1,3,8}，与「直接推进 m 步」逐位一致 + bonus logits 逐位。
void testRealTruncateStateGate(RealEnv& R) {
    const Qwen4expPlan& plan = R.plan;
    const engine::Qwen4expWeights& weights = R.weights;
    const std::uint32_t vocab = static_cast<std::uint32_t>(plan.hparams().n_vocab);
    const std::uint32_t maxCtx = 4096;
    const std::vector<std::int32_t> prompt = {14556};  // "hello"
    std::vector<std::int32_t> chain;
    std::vector<std::vector<float>> chainLogits;
    std::string why;
    if (!runG10(R.fx, plan, weights, maxCtx, prompt, 16, -1, chain, chainLogits, why)) {
        report("real_truncate_state_gate", false, "G10 参照失败: " + why);
        return;
    }
    bool allOk = true;
    std::string fail, detail;
    const std::uint32_t k = 8;
    for (std::uint32_t m : {0u, 1u, 3u, 8u}) {
        Qwen4expSession S, ref, none;
        std::vector<float> lastLogits;
        if (!prefillSession(R.fx, plan, weights, S, maxCtx, prompt, lastLogits)) {
            allOk = false;
            fail += " prefill;";
            break;
        }
        if (!engine::open_qwen4exp_session(R.fx.pool, plan, maxCtx, ref).ok() ||
            !engine::fork_qwen4exp_session(R.fx.pool, plan, S, ref).ok()) {
            allOk = false;
            fail += " fork;";
            break;
        }
        std::vector<float> refLogits;
        if (!advanceOneByOne(R.fx, plan, weights, ref, chain, m, refLogits)) {
            allOk = false;
            fail += " ref 推进;";
            break;
        }
        engine::DraftBlock d;
        d.tokens.resize(k);
        for (std::uint32_t i = 0; i < k; ++i)
            d.tokens[i] = (i < m) ? chain[i] : wrongTokenOf2(chain[i], vocab);
        d.confidence.assign(k, 0.5f);
        d.source = "scripted";
        d.block_len = k;
        engine::VerifyOptions vo;
        vo.eos_id = -1;
        vo.emit_budget = 1000;
        vo.accept_mode = engine::Qwen4expAcceptMode::Truncate;
        engine::VerifyResult vr;
        const HybridStatus st = engine::verify_draft(R.fx.cache, R.fx.queues, R.fx.pool, plan,
                                                     weights, S, none, d, lastLogits.data(), vr,
                                                     engine::VerifyMode::Greedy, vo, "i07.test");
        const bool fieldsOk = st.ok() && vr.accepted == m && vr.first_mismatch == m &&
                              vr.truncated == (m < k) && vr.advanced == m && vr.replayed == 0 &&
                              vr.bonus_token == chain[m] && vr.committed_position == prompt.size() + m;
        std::string sw;
        const bool stateOk = fieldsOk && stateBitEqual(S, ref, plan, false, sw);
        const std::vector<float>& expectLogits = (m == 0) ? lastLogits : refLogits;
        const bool logitsOk = vr.bonus_logits.size() == vocab &&
                              std::memcmp(vr.bonus_logits.data(), expectLogits.data(),
                                          vocab * sizeof(float)) == 0;
        const bool ok = fieldsOk && stateOk && logitsOk;
        if (!ok) {
            allOk = false;
            fail += " [m=" + std::to_string(m) + ": fields=" + std::to_string(fieldsOk) +
                    " state=" + std::to_string(stateOk) + "(" + sw + ") logits=" +
                    std::to_string(logitsOk) + " st=" + st.message + "]";
        }
        detail += "m" + std::to_string(m) + (ok ? ":ok " : ":FAIL ") + "trunc_wall=" +
                  std::to_string(vr.truncate_wall_sec) + "s ";
        engine::release_qwen4exp_session(R.fx.pool, &S);
        engine::release_qwen4exp_session(R.fx.pool, &ref);
    }
    report("real_truncate_state_gate", allOk, fail, detail);
}

// 真模型 MTP 内联 nextn + 截断：主状态 + nextn KV/indexer/pending_h 与直接推进逐位一致。
void testRealTruncateMtpStateGate(RealEnv& R) {
    const std::string sidecar =
        envOrDefault("I07_MTP_SIDECAR", R.modelDir + "/mtp-Qwen4-35B-A3B-Q4_0.gguf");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(sidecar, ec) || ec) {
        skip("real_truncate_mtp_state_gate", "侧车不存在: " + sidecar);
        return;
    }
    EnvVar envMtp{"QWEN4EXP_DRAFT_MTP"};
    envMtp.set("1");
    engine::MtpDraftSource src(engine::MtpDraftConfig{sidecar, engine::kMtpMaxBlock, false});
    src.bind_runtime(R.fx.cache, R.fx.queues, R.fx.pool);
    std::string err;
    if (!src.load(&err)) {
        skip("real_truncate_mtp_state_gate", "侧车加载失败: " + err);
        return;
    }
    const Qwen4expPlan& plan = R.plan;
    const engine::Qwen4expWeights& weights = R.weights;
    const std::uint32_t vocab = static_cast<std::uint32_t>(plan.hparams().n_vocab);
    const std::uint32_t maxCtx = 4096;
    const std::vector<std::int32_t> prompt = {14556};
    std::vector<std::int32_t> chain;
    std::vector<std::vector<float>> chainLogits;
    std::string why;
    if (!runG10(R.fx, plan, weights, maxCtx, prompt, 8, -1, chain, chainLogits, why)) {
        report("real_truncate_mtp_state_gate", false, "G10 参照失败: " + why);
        return;
    }
    const engine::Qwen4expNextnHook hook = src.hook();
    bool allOk = true;
    std::string fail, detail;
    const std::uint32_t k = 4;
    for (std::uint32_t m : {0u, 2u, 4u}) {
        Qwen4expSession S, ref, none;
        std::vector<float> lastLogits;
        if (!engine::open_qwen4exp_session(R.fx.pool, plan, maxCtx, S).ok() ||
            !src.attach_session(R.fx.pool, S, &err)) {
            allOk = false;
            fail += " open/attach S: " + err + ";";
            break;
        }
        {
            rt::BufferId lid = 0;
            void* lp = nullptr;
            rt::Bytes ob = 0;
            rt::BufferDesc d;
            d.bytes = static_cast<std::uint64_t>(vocab) * sizeof(float);
            d.access = rt::Access::ReadWrite;
            R.fx.pool.allocate(d, lid, lp, ob, "i07.test");
            const std::int32_t t = prompt[0];
            const HybridStatus st = engine::append_qwen4exp_session(
                R.fx.cache, R.fx.queues, R.fx.pool, plan, weights, S, &t, 1, lid, "i07.test",
                engine::Qwen4expLayerExport{}, &hook);
            if (!st.ok()) {
                allOk = false;
                fail += " prefill: " + st.message + ";";
                R.fx.pool.release(lid, "i07.test");
                break;
            }
            lastLogits.assign(static_cast<const float*>(lp), static_cast<const float*>(lp) + vocab);
            R.fx.pool.release(lid, "i07.test");
        }
        if (!engine::open_qwen4exp_session(R.fx.pool, plan, maxCtx, ref).ok() ||
            !src.attach_session(R.fx.pool, ref, &err) ||
            !engine::fork_qwen4exp_session(R.fx.pool, plan, S, ref).ok()) {
            allOk = false;
            fail += " fork ref;";
            break;
        }
        std::vector<float> refLogits;
        if (!advanceOneByOne(R.fx, plan, weights, ref, chain, m, refLogits, &hook)) {
            allOk = false;
            fail += " ref 推进;";
            break;
        }
        engine::DraftBlock d;
        d.tokens.resize(k);
        for (std::uint32_t i = 0; i < k; ++i)
            d.tokens[i] = (i < m) ? chain[i] : wrongTokenOf2(chain[i], vocab);
        d.confidence.assign(k, 0.5f);
        d.source = "scripted";
        d.block_len = k;
        engine::VerifyOptions vo;
        vo.eos_id = -1;
        vo.emit_budget = 1000;
        vo.accept_mode = engine::Qwen4expAcceptMode::Truncate;
        vo.nextn = &hook;
        engine::VerifyResult vr;
        const HybridStatus st = engine::verify_draft(R.fx.cache, R.fx.queues, R.fx.pool, plan,
                                                     weights, S, none, d, lastLogits.data(), vr,
                                                     engine::VerifyMode::Greedy, vo, "i07.test");
        std::string sw;
        const bool stateOk = st.ok() && vr.accepted == m && stateBitEqual(S, ref, plan, true, sw);
        // 截断后「纠正位 append 带 hook」→ nextn 预测槽应回到与直接推进 +1 步一致（pred.position
        // == p+m+1、token == argmax(下一位置)）。
        bool nextOk = stateOk;
        if (stateOk) {
            std::vector<float> a, b;
            const std::vector<std::int32_t> nxt = {chain[m]};
            const bool okA = advanceOneByOne(R.fx, plan, weights, S, nxt, 1, a, &hook);
            const bool okB = advanceOneByOne(R.fx, plan, weights, ref, nxt, 1, b, &hook);
            const auto* pa = static_cast<const engine::MtpNextnPred*>(S.nextn_pred_cpu);
            const auto* pb = static_cast<const engine::MtpNextnPred*>(ref.nextn_pred_cpu);
            nextOk = okA && okB && a == b && pa != nullptr && pb != nullptr &&
                     pa->position == pb->position && pa->token == pb->token &&
                     pa->valid == pb->valid && pa->confidence == pb->confidence &&
                     stateBitEqual(S, ref, plan, true, sw);
        }
        if (!nextOk) {
            allOk = false;
            fail += " [m=" + std::to_string(m) + " " + sw + " st=" + st.message + "]";
        }
        detail += "m" + std::to_string(m) + (nextOk ? ":ok " : ":FAIL ");
        engine::release_qwen4exp_session(R.fx.pool, &S);
        engine::release_qwen4exp_session(R.fx.pool, &ref);
    }
    report("real_truncate_mtp_state_gate", allOk, fail, detail);
}

// 真模型：lookup 长 prompt 16 步 truncate == G10（tokens + 逐位 logits）；接受率/观测量。
void testRealTruncateGenerateLookup(RealEnv& R) {
    const Qwen4expPlan& plan = R.plan;
    const engine::Qwen4expWeights& weights = R.weights;
    const std::uint32_t maxCtx = 4096;
    std::vector<std::int32_t> longPrompt;
    {
        const std::vector<std::int32_t> base = {11, 353, 599, 264, 3377, 440, 821, 220};
        for (int r = 0; r < 9; ++r) longPrompt.insert(longPrompt.end(), base.begin(), base.end());
    }
    std::vector<std::int32_t> chain;
    std::vector<std::vector<float>> chainLogits;
    std::string why;
    if (!runG10(R.fx, plan, weights, maxCtx, longPrompt, 16, -1, chain, chainLogits, why)) {
        report("real_truncate_generate_lookup", false, "G10 参照失败: " + why);
        return;
    }
    EnvVar envSpec{"QWEN4EXP_SPEC"};
    EnvVar envMode{"QWEN4EXP_ACCEPT_MODE"};
    EnvVar envSrc{"QWEN4EXP_DRAFT_SOURCE"};
    EnvVar envLk{"QWEN4EXP_DRAFT_LOOKUP"};
    envSpec.set("1");
    envMode.set("truncate");
    envSrc.set("lookup");
    envLk.set("1");
    engine::Qwen4expIntOptions opt;
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 8;
    cfg.collect_step_logits = true;
    engine::Qwen4expSpecResult spec;
    engine::Qwen4expIntStats stats;
    Qwen4expSession s;
    engine::open_qwen4exp_session(R.fx.pool, plan, maxCtx, s);
    const HybridStatus st = engine::generate_qwen4exp_spec_integrated(
        R.fx.cache, R.fx.queues, R.fx.pool, plan, weights, s, longPrompt.data(),
        static_cast<std::uint32_t>(longPrompt.size()), -1, 16, cfg, opt, spec, &stats);
    const std::uint32_t endPos = s.position;
    engine::release_qwen4exp_session(R.fx.pool, &s);
    bool tokOk = st.ok() && spec.tokens.size() == 16;
    for (std::uint32_t i = 0; tokOk && i < 16; ++i)
        if (spec.tokens[i] != chain[i]) tokOk = false;
    const bool lgOk = tokOk && logitsBitEqual2(spec.step_logits, chainLogits);
    const auto& q = spec.stats;
    const double accRate = q.drafted_tokens > 0
                               ? static_cast<double>(q.accepted_tokens) / q.drafted_tokens
                               : 0.0;
    const bool statsOk = q.replay_steps == 0 && q.truncate_steps > 0 &&
                         q.truncated_rounds > 0 && q.truncated_rounds <= q.rounds &&
                         q.truncate_steps <= q.accepted_tokens;
    const bool ok = tokOk && lgOk && statsOk;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "tokens=%zu/16 logits=%d rounds=%llu drafted=%llu accepted=%llu acc_rate=%.4f "
                  "truncated_rounds=%llu truncate_steps=%llu replay_steps=%llu endPos=%u "
                  "prefill=%.3fs draft=%.3fs verify=%.4fs truncate=%.4fs generate=%.3fs",
                  spec.tokens.size(), lgOk ? 1 : 0, static_cast<unsigned long long>(q.rounds),
                  static_cast<unsigned long long>(q.drafted_tokens),
                  static_cast<unsigned long long>(q.accepted_tokens), accRate,
                  static_cast<unsigned long long>(q.truncated_rounds),
                  static_cast<unsigned long long>(q.truncate_steps),
                  static_cast<unsigned long long>(q.replay_steps), endPos, q.prefill_wall_sec,
                  q.draft_wall_sec, q.verify_wall_sec, q.truncate_wall_sec, q.generate_wall_sec);
    report("real_truncate_generate_lookup", ok,
           "tok=" + std::to_string(tokOk) + " logits=" + std::to_string(lgOk) + " stats=" +
               std::to_string(statsOk) + " st=" + st.message,
           buf);
}

// 真模型：MTP k=1 16 步 truncate == G10。
void testRealTruncateGenerateMtp(RealEnv& R) {
    const std::string sidecar =
        envOrDefault("I07_MTP_SIDECAR", R.modelDir + "/mtp-Qwen4-35B-A3B-Q4_0.gguf");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(sidecar, ec) || ec) {
        skip("real_truncate_generate_mtp", "侧车不存在: " + sidecar);
        return;
    }
    const Qwen4expPlan& plan = R.plan;
    const engine::Qwen4expWeights& weights = R.weights;
    const std::uint32_t maxCtx = 4096;
    const std::vector<std::int32_t> prompt = {14556};
    std::vector<std::int32_t> chain;
    std::vector<std::vector<float>> chainLogits;
    std::string why;
    if (!runG10(R.fx, plan, weights, maxCtx, prompt, 16, -1, chain, chainLogits, why)) {
        report("real_truncate_generate_mtp", false, "G10 参照失败: " + why);
        return;
    }
    EnvVar envSpec{"QWEN4EXP_SPEC"};
    EnvVar envMode{"QWEN4EXP_ACCEPT_MODE"};
    EnvVar envSrc{"QWEN4EXP_DRAFT_SOURCE"};
    EnvVar envMtp{"QWEN4EXP_DRAFT_MTP"};
    envSpec.set("1");
    envMode.set("truncate");
    envSrc.set("mtp");
    envMtp.set("1");
    engine::Qwen4expIntOptions opt;
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 1;
    cfg.collect_step_logits = true;
    engine::Qwen4expSpecResult spec;
    engine::Qwen4expIntStats stats;
    Qwen4expSession s;
    engine::open_qwen4exp_session(R.fx.pool, plan, maxCtx, s);
    const HybridStatus st = engine::generate_qwen4exp_spec_integrated(
        R.fx.cache, R.fx.queues, R.fx.pool, plan, weights, s, prompt.data(),
        static_cast<std::uint32_t>(prompt.size()), -1, 16, cfg, opt, spec, &stats);
    const std::uint32_t endPos = s.position;
    engine::release_qwen4exp_session(R.fx.pool, &s);
    bool tokOk = st.ok() && spec.tokens.size() == 16;
    for (std::uint32_t i = 0; tokOk && i < 16; ++i)
        if (spec.tokens[i] != chain[i]) tokOk = false;
    const bool lgOk = tokOk && logitsBitEqual2(spec.step_logits, chainLogits);
    const auto& q = spec.stats;
    const bool statsOk = q.replay_steps == 0 && q.truncate_steps > 0 && stats.nextn_fail_count == 0;
    const bool ok = tokOk && lgOk && statsOk;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "tokens=%zu/16 logits=%d rounds=%llu drafted=%llu accepted=%llu empty=%llu "
                  "truncated_rounds=%llu truncate_steps=%llu replay_steps=%llu nextn_fail=%llu endPos=%u "
                  "prefill=%.3fs verify=%.4fs truncate=%.4fs generate=%.3fs",
                  spec.tokens.size(), lgOk ? 1 : 0, static_cast<unsigned long long>(q.rounds),
                  static_cast<unsigned long long>(q.drafted_tokens),
                  static_cast<unsigned long long>(q.accepted_tokens),
                  static_cast<unsigned long long>(q.empty_blocks),
                  static_cast<unsigned long long>(q.truncated_rounds),
                  static_cast<unsigned long long>(q.truncate_steps),
                  static_cast<unsigned long long>(q.replay_steps),
                  static_cast<unsigned long long>(stats.nextn_fail_count), endPos,
                  q.prefill_wall_sec, q.verify_wall_sec, q.truncate_wall_sec, q.generate_wall_sec);
    report("real_truncate_generate_mtp", ok,
           "tok=" + std::to_string(tokOk) + " logits=" + std::to_string(lgOk) + " stats=" +
               std::to_string(statsOk) + " st=" + st.message,
           buf);
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    if (argc > 1) mode = argv[1];
    if (mode != "all" && mode != "synth" && mode != "real" && mode != "logic") {
        std::fprintf(stderr, "usage: qwen4exp_adaptive_selftest [all|synth|logic|real]\n");
        return 2;
    }
    const bool doSynth = (mode == "all" || mode == "synth");
    const bool doLogic = (mode == "all" || mode == "logic");
    const bool doReal = (mode == "all" || mode == "real");
    if (doLogic) {
        testTruncateSwitch();
        testAdaptiveCostModel();
        testAdaptiveHighLowHigh();
        testAdaptiveLowHitHysteresis();
        testAdaptiveSwitchMargin();
        testAdaptiveOffWhenReplayLoses();
    }
    if (doSynth) {
        testSynthTruncateStateGate();
        testSynthTruncateFailureReleasesSnapshots();
        testSynthTruncateGenerateHardGate();
        testSynthTruncateRopeCache();
    }
    if (doReal) {
        RealEnv R;
        if (!R.fx.device.available()) {
            skip("real", "设备不可用");
        } else if (!R.init()) {
            skip("real", R.why);
        } else {
            testRealTruncateStateGate(R);
            testRealTruncateMtpStateGate(R);
            testRealTruncateGenerateLookup(R);
            testRealTruncateGenerateMtp(R);
        }
    }
    std::printf("[qwen4exp_adaptive_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
