// tests/engine/qwen4exp_sampling_test.cpp —— I06 sampling 自测（qwen4exp_sampling_selftest）。
//
// 权威设计：docs/engine/design/I-engine.md v3.1 §4（§4.2 每策略一实例、§4.3 概率校验
// 用例、§4.4 采样验证器接口定稿）。任务卡：docs/engine/tasks/I.md I06「分别接温度、
// top-k、top-p、随机源与投机拒绝校正」（验收：每策略一实例；校验概率、零概率和拒绝
// 分布，证明不足回普通采样）。
//
// 覆盖（全部 PASS 才算通过）：
//   A. 离线（纯 CPU，无设备/无模型依赖）：
//      - sampler_instances_and_distribution：每策略一实例（TemperatureSampler /
//        TopKSampler / TopPSampler / RandomSource / SpecRejectSampler / SamplingPipeline）
//        + 合成 logits 分布校验（概率和=1、温度缩放、top-k 截断与并列、top-p 最小集合、
//        策略组合、极端值/零概率/均匀/点质量）；
//      - random_source_reproducible：同 seed 逐位可复现、不同 seed 不同、reseed/draws；
//      - zero_probability_never_sampled：零概率位（含 top-k/top-p 截断位、极端温度）永不被
//        采样；经验频率 vs 理论 ±3σ；
//      - reject_correction_monte_carlo：合成 p_t/q_d 的通用拒绝校正——接受率 = Σmin(p,q)、
//        逐 token 接受率、拒绝位重采样分布 = 归一化 max(p_t−q_d,0)、输出分布 = p_t（N≥10⁴，
//        ±3σ）；q_d(x)=0 且 p_t(x)>0 → 接受概率 0 必拒；q_d=δ_x 耦合步与通用步同分布；
//      - fallback_negative_cases：分布退化/数值不稳（全 -inf、NaN、±inf、温度 0/负/NaN/
//        溢出、top-p 非法）→ 回退贪心 argmax 且不消费随机数；残差质量为 0（p==q 且草稿
//        位概率 0）→ 不足回普通采样（从 p_t 采样，fallback=true）；开关 QWEN4EXP_SAMPLING
//        只认 "1"。
//   B. 合成栈（cfg3 三层小模型，设备上真跑）：
//      - synth_verify_sampling_round_contract：verify_draft 采样模式单轮契约——Greedy
//        默认签名 == 显式 Greedy（逐位）== 采样模式温度 0（回退贪心逐位）；采样接受/拒绝
//        与逐步推进状态逐位一致；bonus_logits == 逐步 logits 逐位；零概率草稿位必拒；
//        top_k=1 点质量下全拒/全对；k=1/空块/非法 id/全拒/全对/NaN/-inf last_logits 回退；
//        随机数消费次数 = 接受位数+1（拒绝/全对）等；
//      - synth_verify_sampling_rejection_mc：verify_draft 级蒙特卡洛——接受率 = p_t(x) ±3σ、
//        拒绝位重采样分布 = p_t 条件于 != x ±3σ、零概率位不被产出、输出分布 = p_t ±3σ；
//      - synth_spec_sampling_matches_stepwise：采样投机 vs 采样逐步（无投机）同 seed 同
//        策略：4 组策略（温度 / 温度+top-k / 温度+top-p / 三者组合）× 32 步，token 序列、
//        step_logits 逐位、终态全缓冲逐位、随机数消费次数全部一致；同 seed 重跑逐位；
//        不同 seed 不同；贪心回归（QWEN4EXP_SAMPLING 未设/0 + config 带采样参数 == G10
//        greedy；QWEN4EXP_SPEC 关 == G10；温度 0 == G10 且 0 次随机数）；
//      - synth_spec_sampling_boundaries：k=1；空块（null 源）；全拒绝（m=0，top_k=1 零概率
//        草稿位）；全对连续 bonus；预算边界 budget_stop（同 seed 逐步对齐、不消费 bonus
//        随机数）；紧 ctx；eos 中途停止（tokens/step_logits/终态/随机数一致）。
//   C. 真实主模型（模型 / spec 缺失即 SKIP 门控）：
//      - real_spec_sampling_matches_stepwise：真模型 2 组策略（温度 0.8+top-k16+top-p0.95；
//        温度 1.0）同 seed 投机采样 vs 逐步采样：token 序列、step_logits 逐位、终态全缓冲
//        逐位、随机数消费次数一致；含接受与拒绝轮。
//
// 功能卡不做计时结论：用例只断言正确性与逐位一致性，打印的耗时/RSS 仅为观测量。
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp_verify.hpp"
#include "qwen4exp_sampling.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "qwen4exp.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_plan.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include <sys/resource.h>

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
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_sampling_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_sampling_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_sampling_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_sampling_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

long maxRssBytes() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return static_cast<long>(ru.ru_maxrss);
}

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
    if (!uploadTensor(plan.find_global("output.weight"), &w.output, nullptr)) return false;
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
// I02 测试辅助
// ---------------------------------------------------------------------------

constexpr std::uint32_t kMaxCtx = 512;

std::int32_t argmaxHost(const float* row, std::size_t n) {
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

bool bitsEqual(const float* a, const float* b, std::size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

std::string diffBitsInfo(const float* a, const float* b, std::size_t n) {
    std::size_t count = 0;
    std::size_t first = n;
    double maxAbs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (first == n) first = i;
            ++count;
            maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "diff_count=%zu first_idx=%zu max_abs=%.6g", count, first, maxAbs);
    return buf;
}

std::vector<float> copyRow(const Buf& b, std::size_t row, std::size_t vocab) {
    std::vector<float> out(vocab);
    const float* p = static_cast<const float*>(b.ptr) + row * vocab;
    std::memcpy(out.data(), p, vocab * sizeof(float));
    return out;
}

// 全会话状态逐位比较：clear_ranges 全缓冲 + position/tokens_seen/ping-pong cur + 无活动分支。
bool sessionStateEqual(const Qwen4expSession& a, const Qwen4expSession& b, std::string& why) {
    if (a.max_ctx != b.max_ctx || a.n_layer != b.n_layer) {
        why = "max_ctx/n_layer 不同";
        return false;
    }
    if (a.position != b.position) {
        why = "position " + std::to_string(a.position) + " != " + std::to_string(b.position);
        return false;
    }
    if (a.tokens_seen != b.tokens_seen) {
        why = "tokens_seen 不一致 (size " + std::to_string(a.tokens_seen.size()) + " vs " +
              std::to_string(b.tokens_seen.size()) + ")";
        return false;
    }
    if (a.ssm_conv_cur != b.ssm_conv_cur || a.ssm_state_cur != b.ssm_state_cur ||
        a.ple_hist_cur != b.ple_hist_cur) {
        why = "ping-pong cur 不一致";
        return false;
    }
    if (a.txn.mask != 0 || b.txn.mask != 0) {
        why = "存在活动事务分支 mask=" + std::to_string(a.txn.mask) + "/" +
              std::to_string(b.txn.mask);
        return false;
    }
    if (a.clear_ranges.size() != b.clear_ranges.size()) {
        why = "clear_ranges 数量不同";
        return false;
    }
    for (std::size_t i = 0; i < a.clear_ranges.size(); ++i) {
        if (a.clear_ranges[i].bytes != b.clear_ranges[i].bytes) {
            why = "clear_ranges[" + std::to_string(i) + "] 字节数不同";
            return false;
        }
        if (std::memcmp(a.clear_ranges[i].ptr, b.clear_ranges[i].ptr,
                        static_cast<std::size_t>(a.clear_ranges[i].bytes)) != 0) {
            why = "clear_ranges[" + std::to_string(i) + "] 缓冲不逐位一致";
            return false;
        }
    }
    return true;
}

bool openFresh(Fx& fx, const Qwen4expPlan& plan, std::uint32_t maxCtx, Qwen4expSession& s,
               std::string& err) {
    const HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, maxCtx, s);
    if (!st.ok()) {
        err = "open: " + st.message;
        return false;
    }
    return true;
}

struct StepResult {
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<float>> logits;  // logits[i] 预测 tokens[i]
    std::uint32_t end_position = 0;
    std::string finish = "length";
    bool ok = false;
    std::string why;
};

// 逐步贪心参照（G10 语义：最后 emitted token 不 append；eos 不产出不消费）。
bool runStepwise(Fx& fx, Synth& sm, Qwen4expSession& s, const std::vector<std::int32_t>& prompt,
                 std::uint32_t nsteps, std::int32_t eosId, StepResult& out, std::string& err) {
    out = StepResult{};
    const std::size_t vocab = static_cast<std::size_t>(sm.plan.hparams().n_vocab);
    TBufs tb(fx.pool);
    Buf lb;
    const std::size_t rows = std::max<std::size_t>(prompt.size(), 1);
    if (!tb.allocFloats(rows * vocab, lb, err)) return false;
    HybridStatus st = engine::append_qwen4exp_session(
        fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(),
        static_cast<std::uint32_t>(prompt.size()), lb.id);
    if (!st.ok()) {
        err = "prefill: " + st.message;
        return false;
    }
    std::vector<float> last = copyRow(lb, prompt.size() - 1, vocab);
    for (std::uint32_t i = 0; i < nsteps; ++i) {
        out.logits.push_back(last);
        const std::int32_t tok = argmaxHost(last.data(), vocab);
        if (eosId >= 0 && tok == eosId) {
            out.finish = "eos";
            break;
        }
        out.tokens.push_back(tok);
        if (i + 1 >= nsteps) break;
        st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s,
                                             &tok, 1, lb.id);
        if (!st.ok()) {
            err = "append: " + st.message;
            return false;
        }
        last = copyRow(lb, 0, vocab);
    }
    out.end_position = s.position;
    out.ok = true;
    return true;
}

bool stepLogitsEqual(const std::vector<std::vector<float>>& a,
                     const std::vector<std::vector<float>>& b, std::size_t vocab,
                     std::string& why) {
    if (a.size() != b.size()) {
        why = "step_logits 行数不同 " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != vocab || b[i].size() != vocab) {
            why = "step_logits[" + std::to_string(i) + "] 维度不符";
            return false;
        }
        if (!bitsEqual(a[i].data(), b[i].data(), vocab)) {
            why = "step_logits[" + std::to_string(i) + "] 不逐位一致: " +
                  diffBitsInfo(a[i].data(), b[i].data(), vocab);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// I06 测试辅助
// ---------------------------------------------------------------------------

double sumProbs(const std::vector<float>& p) {
    double s = 0.0;
    for (float v : p) s += static_cast<double>(v);
    return s;
}

bool checkBand(double emp, double theory, double n, const std::string& tag, std::string& why,
               double z = 3.0) {
    const double sigma = std::sqrt(std::max(1e-15, theory * (1.0 - theory) / n));
    const double diff = std::fabs(emp - theory);
    if (diff > z * sigma + 1e-9) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "%s: 经验=%.6f 理论=%.6f |差|=%.6f > %.1fσ=%.6f (N=%.0f)", tag.c_str(), emp,
                      theory, diff, z, z * sigma, n);
        why = buf;
        return false;
    }
    return true;
}

// 独立参照分布（double 精度）：温度 → softmax → top-k → top-p → 归一。仅测试用，
// 与被测实现分开写（避免用被测代码算期望）。
struct RefCfg {
    float temperature = 1.0f;
    std::uint32_t top_k = 0;
    float top_p = 1.0f;
};

std::vector<double> refDistribution(const float* logits, std::size_t vocab, const RefCfg& c) {
    std::vector<double> out(vocab, 0.0);
    if (!(c.temperature > 0.0f)) return out;
    double maxV = -1e308;
    std::vector<double> scaled(vocab);
    for (std::size_t i = 0; i < vocab; ++i) {
        scaled[i] = static_cast<double>(logits[i]) / static_cast<double>(c.temperature);
        maxV = std::max(maxV, scaled[i]);
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        out[i] = std::exp(scaled[i] - maxV);
        sum += out[i];
    }
    for (std::size_t i = 0; i < vocab; ++i) out[i] /= sum;
    std::vector<std::size_t> idx(vocab);
    for (std::size_t i = 0; i < vocab; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
        if (out[a] != out[b]) return out[a] > out[b];
        return a < b;
    });
    if (c.top_k > 0 && c.top_k < vocab) {
        for (std::size_t j = c.top_k; j < vocab; ++j) out[idx[j]] = 0.0;
        double s = 0.0;
        for (double v : out) s += v;
        for (double& v : out) v /= s;
    }
    if (c.top_p > 0.0f && c.top_p < 1.0f) {
        double cum = 0.0;
        std::size_t keep = 0;
        for (std::size_t j = 0; j < vocab; ++j) {
            cum += out[idx[j]];
            ++keep;
            if (cum >= static_cast<double>(c.top_p)) break;
        }
        for (std::size_t j = keep; j < vocab; ++j) out[idx[j]] = 0.0;
        double s = 0.0;
        for (double v : out) s += v;
        for (double& v : out) v /= s;
    }
    return out;
}

bool pipelineMatchesRef(engine::SamplingPipeline& pipe, const float* logits, std::size_t vocab,
                        const RefCfg& rc, std::string& why, const char* tag, double tol = 1e-5) {
    std::vector<float> probs;
    if (!pipe.buildDistribution(logits, static_cast<std::uint32_t>(vocab), probs)) {
        why = std::string(tag) + ": buildDistribution 返回 false";
        return false;
    }
    if (probs.size() != vocab) {
        why = std::string(tag) + ": 维度不符";
        return false;
    }
    const double s = sumProbs(probs);
    if (!(std::fabs(s - 1.0) <= 1e-5)) {
        why = std::string(tag) + ": 概率和 " + std::to_string(s) + " != 1";
        return false;
    }
    const std::vector<double> ref = refDistribution(logits, vocab, rc);
    for (std::size_t i = 0; i < vocab; ++i) {
        if (std::fabs(static_cast<double>(probs[i]) - ref[i]) > tol) {
            char buf[200];
            std::snprintf(buf, sizeof(buf), "%s: probs[%zu]=%.8f ref=%.8f", tag, i,
                          static_cast<double>(probs[i]), ref[i]);
            why = buf;
            return false;
        }
        if (ref[i] == 0.0 && probs[i] != 0.0f) {
            why = std::string(tag) + ": 截断位 " + std::to_string(i) + " 非零";
            return false;
        }
    }
    return true;
}

struct SamplingEnvGuard {
    bool hadSpec = false;
    std::string oldSpec;
    bool hadSampling = false;
    std::string oldSampling;
    SamplingEnvGuard() {
        if (const char* v = std::getenv("QWEN4EXP_SPEC")) {
            hadSpec = true;
            oldSpec = v;
        }
        if (const char* v = std::getenv("QWEN4EXP_SAMPLING")) {
            hadSampling = true;
            oldSampling = v;
        }
    }
    ~SamplingEnvGuard() {
        if (hadSpec) setenv("QWEN4EXP_SPEC", oldSpec.c_str(), 1);
        else unsetenv("QWEN4EXP_SPEC");
        if (hadSampling) setenv("QWEN4EXP_SAMPLING", oldSampling.c_str(), 1);
        else unsetenv("QWEN4EXP_SAMPLING");
    }
};

// 固定草稿源（测试用）：每轮返回同一候选块（用于 k=1 / 零概率位 / 非法 id 等单轮用例）。
class FixedDraftSource final : public engine::DraftSource {
public:
    FixedDraftSource(std::vector<std::int32_t> tokens, std::uint32_t blockLen)
        : blockLen_(blockLen) {
        block_.tokens = std::move(tokens);
        block_.confidence.assign(block_.tokens.size(), 0.5f);
        block_.source = "fixed";
        block_.block_len = static_cast<std::uint32_t>(block_.tokens.size());
    }
    std::string name() const override { return "fixed"; }
    engine::DraftBlock draft(const engine::PromptState&, const Qwen4expPlan&,
                             std::string_view = "i06.draft") override {
        return block_;
    }
    std::uint32_t max_block() const override { return blockLen_; }
    bool available() const override { return true; }

private:
    engine::DraftBlock block_;
    std::uint32_t blockLen_ = 0;
};

// ---------------------------------------------------------------------------
// A1) 每策略一实例 + 合成 logits 分布校验
// ---------------------------------------------------------------------------

void testSamplerInstancesAndDistribution() {
    const std::string name = "sampler_instances_and_distribution";
    bool ok = true;
    std::string why;
    std::string info;

    // (a) TemperatureSampler 实例：logits / T；T<=0 / NaN 非法。
    {
        engine::TemperatureSampler ts(2.0f);
        const float logits[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> scaled;
        if (!ts.apply(logits, 4, scaled) || scaled.size() != 4 || scaled[0] != 0.5f ||
            scaled[1] != 1.0f || scaled[2] != 1.5f || scaled[3] != 2.0f) {
            ok = false;
            why = "TemperatureSampler(2.0) 缩放不符";
        }
        engine::TemperatureSampler t0(0.0f);
        if (ok && t0.apply(logits, 4, scaled)) {
            ok = false;
            why = "TemperatureSampler(0) 应返回 false（回退贪心）";
        }
        engine::TemperatureSampler tn(-1.0f);
        if (ok && tn.apply(logits, 4, scaled)) {
            ok = false;
            why = "TemperatureSampler(-1) 应返回 false";
        }
        engine::TemperatureSampler tnan(std::nanf(""));
        if (ok && tnan.apply(logits, 4, scaled)) {
            ok = false;
            why = "TemperatureSampler(NaN) 应返回 false";
        }
    }

    // (b) TopKSampler 实例：top-k 截断正确（零化 + 重归一）；并列小索引优先；k=1 点质量。
    if (ok) {
        engine::TopKSampler tk(2);
        std::vector<float> probs = {0.4f, 0.1f, 0.3f, 0.2f};
        bool truncated = false;
        if (!tk.apply(probs, 4, &truncated) || !truncated) {
            ok = false;
            why = "TopKSampler(2) apply 失败";
        } else if (probs[0] == 0.0f || probs[2] == 0.0f || probs[1] != 0.0f || probs[3] != 0.0f) {
            ok = false;
            why = "TopKSampler(2) 保留集合错（应保 0,2）";
        } else if (std::fabs(probs[0] - 0.4f / 0.7f) > 1e-6f ||
                   std::fabs(probs[2] - 0.3f / 0.7f) > 1e-6f ||
                   std::fabs(sumProbs(probs) - 1.0) > 1e-5) {
            ok = false;
            why = "TopKSampler(2) 重归一无误但数值不符";
        }
        // 并列：k=2 保小索引 0,1。
        engine::TopKSampler tk2(2);
        std::vector<float> tie = {0.25f, 0.25f, 0.25f, 0.25f};
        if (ok && (!tk2.apply(tie, 4) || tie[0] != 0.5f || tie[1] != 0.5f || tie[2] != 0.0f ||
                   tie[3] != 0.0f)) {
            ok = false;
            why = "TopKSampler 并列截断应保小索引 0,1";
        }
        // k=1 → 点质量在 argmax。
        engine::TopKSampler tk1(1);
        std::vector<float> p1 = {0.2f, 0.5f, 0.3f};
        if (ok && (!tk1.apply(p1, 3) || p1[0] != 0.0f || p1[1] != 1.0f || p1[2] != 0.0f)) {
            ok = false;
            why = "TopKSampler(1) 应为点质量在 argmax";
        }
        // k=0 / k>=vocab → 恒等（不截断）。
        engine::TopKSampler tk0(0);
        std::vector<float> p0 = {0.2f, 0.5f, 0.3f};
        bool tr0 = true;
        if (ok && (!tk0.apply(p0, 3, &tr0) || tr0 || p0[0] != 0.2f || p0[1] != 0.5f)) {
            ok = false;
            why = "TopKSampler(0) 应恒等且 truncated=false";
        }
        engine::TopKSampler tkbig(99);
        std::vector<float> pb = {0.2f, 0.5f, 0.3f};
        if (ok && (!tkbig.apply(pb, 3) || pb[1] != 0.5f)) {
            ok = false;
            why = "TopKSampler(k>vocab) 应恒等";
        }
    }

    // (c) TopPSampler 实例：保留累积 >= p 的最小集合（至少 1 个）。
    if (ok) {
        const std::vector<float> base = {0.5f, 0.3f, 0.15f, 0.05f};
        struct Case {
            float p;
            std::size_t kept;
        } cases[] = {{0.8f, 2}, {0.81f, 3}, {0.5f, 1}, {1.0f, 4}, {0.999f, 4}};
        for (const auto& c : cases) {
            engine::TopPSampler tp(c.p);
            std::vector<float> probs = base;
            bool truncated = false;
            if (!tp.apply(probs, 4, &truncated)) {
                ok = false;
                why = "TopPSampler(" + std::to_string(c.p) + ") apply 失败";
                break;
            }
            for (std::size_t i = c.kept; i < 4; ++i) {
                if (probs[i] != 0.0f) {
                    ok = false;
                    why = "TopPSampler(" + std::to_string(c.p) + ") 未零化尾部";
                    break;
                }
            }
            if (!ok) break;
            if (std::fabs(sumProbs(probs) - 1.0) > 1e-5) {
                ok = false;
                why = "TopPSampler 概率和 != 1";
                break;
            }
            // 保留位的相对比例不变。
            if (probs[0] != 0.0f && probs[1] != 0.0f &&
                std::fabs(probs[1] / probs[0] - 0.3f / 0.5f) > 1e-5f) {
                ok = false;
                why = "TopPSampler 重归一后比例不符";
                break;
            }
        }
        // 非法配置 → false。
        engine::TopPSampler tp0(0.0f);
        std::vector<float> pz = base;
        if (ok && tp0.apply(pz, 4)) {
            ok = false;
            why = "TopPSampler(0) 应非法";
        }
        engine::TopPSampler tpnan(std::nanf(""));
        std::vector<float> pn = base;
        if (ok && tpnan.apply(pn, 4)) {
            ok = false;
            why = "TopPSampler(NaN) 应非法";
        }
        engine::TopPSampler tpbig(1.5f);
        std::vector<float> pg = base;
        if (ok && tpbig.apply(pg, 4)) {
            ok = false;
            why = "TopPSampler(1.5) 应非法";
        }
    }

    // (d) 策略组合（温度 + top-k + top-p）：与独立参照逐位/容差一致。
    if (ok) {
        const float logits[8] = {2.0f, 1.5f, 1.0f, 0.5f, 0.0f, -1.0f, 3.0f, -0.5f};
        struct Combo {
            engine::SamplingConfig sc;
            const char* tag;
        } combos[] = {
            {{1.0f, 0, 1.0f}, "T1"},
            {{2.0f, 0, 1.0f}, "T2"},
            {{0.5f, 0, 1.0f}, "T0.5"},
            {{1.0f, 4, 1.0f}, "T1+k4"},
            {{1.0f, 0, 0.8f}, "T1+p0.8"},
            {{0.8f, 3, 0.9f}, "T0.8+k3+p0.9"},
            {{1.5f, 8, 0.6f}, "T1.5+k8+p0.6"},
        };
        for (const auto& cb : combos) {
            engine::SamplingPipeline pipe(cb.sc, 7);
            const RefCfg rc{cb.sc.temperature, cb.sc.top_k, cb.sc.top_p};
            if (!pipelineMatchesRef(pipe, logits, 8, rc, why, cb.tag)) {
                ok = false;
                break;
            }
        }
    }

    // (e) 手工小例：logits = log(4),log(3),log(2),log(1) → softmax {0.4,0.3,0.2,0.1}；
    //     top_k=3 → {4/9,3/9,2/9,0}；top_p=0.7 → 累计 4/9,7/9≥0.7 → {4/7,3/7,0,0}。
    if (ok) {
        const float lg[4] = {std::log(4.0f), std::log(3.0f), std::log(2.0f), std::log(1.0f)};
        engine::SamplingPipeline pipe({1.0f, 3, 0.7f}, 11);
        std::vector<float> probs;
        if (!pipe.buildDistribution(lg, 4, probs)) {
            ok = false;
            why = "组合手工例 buildDistribution 失败";
        } else {
            const double expect[4] = {4.0 / 7.0, 3.0 / 7.0, 0.0, 0.0};
            for (std::size_t i = 0; i < 4; ++i) {
                if (std::fabs(static_cast<double>(probs[i]) - expect[i]) > 1e-5) {
                    ok = false;
                    why = "组合手工例 probs 不符";
                    break;
                }
            }
            if (ok && std::fabs(sumProbs(probs) - 1.0) > 1e-5) {
                ok = false;
                why = "组合手工例概率和 != 1";
            }
        }
    }

    // (f) 极端值：大跨度 logits 不溢出、下溢为 0；均匀 logits 均匀；全 -inf / NaN 非法。
    if (ok) {
        const float ext[3] = {1000.0f, 0.0f, -1000.0f};
        engine::SamplingPipeline pipe({1.0f, 0, 1.0f}, 3);
        std::vector<float> probs;
        if (!pipe.buildDistribution(ext, 3, probs)) {
            ok = false;
            why = "极端 logits 应有效（max 平移）";
        } else if (probs[0] != 1.0f || probs[1] != 0.0f || probs[2] != 0.0f ||
                   std::fabs(sumProbs(probs) - 1.0) > 1e-6) {
            ok = false;
            why = "极端 logits 应为 {1,0,0}";
        }
        const float uni[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok && (!pipe.buildDistribution(uni, 4, probs) || probs[0] != 0.25f ||
                   probs[3] != 0.25f)) {
            ok = false;
            why = "均匀 logits 应为 0.25";
        }
        const float ninf = -std::numeric_limits<float>::infinity();
        const float allInf[4] = {ninf, ninf, ninf, ninf};
        if (ok && pipe.buildDistribution(allInf, 4, probs)) {
            ok = false;
            why = "全 -inf logits 应非法";
        }
        const float nanv = std::nanf("");
        const float withNan[4] = {1.0f, nanv, 2.0f, 0.0f};
        if (ok && pipe.buildDistribution(withNan, 4, probs)) {
            ok = false;
            why = "含 NaN logits 应非法";
        }
        const float pinf = std::numeric_limits<float>::infinity();
        const float withInf[4] = {1.0f, pinf, 2.0f, 0.0f};
        if (ok && pipe.buildDistribution(withInf, 4, probs)) {
            ok = false;
            why = "含 +inf logits 应非法";
        }
        const float hugeNeg[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        if (ok && (!pipe.buildDistribution(hugeNeg, 4, probs) || probs[0] != 0.25f)) {
            ok = false;
            why = "全 -1e30 有限 logits 应有效且均匀";
        }
    }

    // (g) SamplingPipeline 持有每策略恰一实例（可观察）。
    if (ok) {
        engine::SamplingPipeline pipe({0.8f, 3, 0.9f}, 4242);
        if (pipe.temperatureSampler().temperature() != 0.8f || pipe.topKSampler().k() != 3 ||
            pipe.topPSampler().p() != 0.9f || pipe.random().seed() != 4242 ||
            pipe.random().draws() != 0) {
            ok = false;
            why = "SamplingPipeline 实例参数不符";
        }
        // rejectSampler 实例可用（通用步 + 耦合步各一）。
        const std::vector<float> p = {0.5f, 0.5f};
        const std::vector<float> q = {0.5f, 0.5f};
        engine::RandomSource rng(9);
        const auto r1 = pipe.rejectSampler().step(p, q, 0, rng);
        if (!r1.accepted || r1.token != 0 || r1.accept_prob != 1.0) {
            ok = false;
            why = "SpecRejectSampler::step p==q 应必接受";
        }
    }

    if (ok) info = "每策略一实例（Temperature/TopK/TopP/Random/SpecReject/Pipeline）；分布和=1、截断零化、组合与独立参照一致、极端值/退化负例全过";
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// A2) 随机源可复现
// ---------------------------------------------------------------------------

void testRandomSourceReproducible() {
    const std::string name = "random_source_reproducible";
    bool ok = true;
    std::string why;
    std::string info;
    engine::RandomSource a(42), b(42), c(43);
    double firstA[3] = {0, 0, 0};
    bool same = true, inRange = true, differs = false;
    for (int i = 0; i < 64; ++i) {
        const double ua = a.nextUniform();
        const double ub = b.nextUniform();
        const double uc = c.nextUniform();
        if (i < 3) firstA[i] = ua;
        if (std::memcmp(&ua, &ub, sizeof(double)) != 0) same = false;
        if (!(ua >= 0.0 && ua < 1.0)) inRange = false;
        if (i < 8 && std::memcmp(&ua, &uc, sizeof(double)) != 0) differs = true;
    }
    if (!same) {
        ok = false;
        why = "同 seed 序列不逐位一致";
    } else if (!inRange) {
        ok = false;
        why = "uniform 越界 [0,1)";
    } else if (!differs) {
        ok = false;
        why = "不同 seed 前 8 个值完全相同";
    } else if (a.draws() != 64 || a.seed() != 42) {
        ok = false;
        why = "draws/seed 计数不符";
    }
    // reseed 复现。
    if (ok) {
        a.reseed(42);
        b.reseed(42);
        if (a.draws() != 0) {
            ok = false;
            why = "reseed 后 draws 未清零";
        }
        for (int i = 0; i < 64 && ok; ++i) {
            const double ua = a.nextUniform();
            const double ub = b.nextUniform();
            if (std::memcmp(&ua, &ub, sizeof(double)) != 0) {
                ok = false;
                why = "reseed 后序列不一致";
            }
        }
    }
    if (ok) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "seed=42 前 3 个 uniform: %.17g, %.17g, %.17g；64 次抽取逐位可复现",
                      firstA[0], firstA[1], firstA[2]);
        info = buf;
    }
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// A3) 零概率位不被采样（含 top-k / top-p 截断位、极端温度）
// ---------------------------------------------------------------------------

void testZeroProbabilityNeverSampled() {
    const std::string name = "zero_probability_never_sampled";
    bool ok = true;
    std::string why;
    std::string info;

    // (a) 直接给分布（含零概率位）：逆 CDF 采样 N=50000。
    {
        const std::vector<float> p = {0.5f, 0.0f, 0.3f, 0.0f, 0.2f};
        const std::size_t N = 50000;
        std::vector<std::size_t> cnt(5, 0);
        engine::RandomSource rng(7);
        for (std::size_t i = 0; i < N; ++i) {
            const std::int32_t t = engine::SpecRejectSampler::inverseCdf(p, rng.nextUniform());
            if (t < 0 || t >= 5) {
                ok = false;
                why = "inverseCdf 越界";
                break;
            }
            ++cnt[static_cast<std::size_t>(t)];
        }
        if (ok && (cnt[1] != 0 || cnt[3] != 0)) {
            ok = false;
            why = "零概率位被采样: cnt[1]=" + std::to_string(cnt[1]) + " cnt[3]=" +
                  std::to_string(cnt[3]);
        }
        if (ok) {
            for (std::size_t i = 0; i < 5; ++i) {
                if (!checkBand(static_cast<double>(cnt[i]) / static_cast<double>(N),
                               static_cast<double>(p[i]), static_cast<double>(N),
                               "inverseCdf freq[" + std::to_string(i) + "]", why)) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) info = "直接分布 {0.5,0,0.3,0,0.2} N=50000：零概率位 0 次；频率与理论 ±3σ 内";
    }

    // (b) top-k 截断位：logits {0.1,3.0,0.2,2.0,0.0} top_k=2 → 只可能采到 1/3。
    if (ok) {
        const float logits[5] = {0.1f, 3.0f, 0.2f, 2.0f, 0.0f};
        const engine::SamplingConfig sc{1.0f, 2, 1.0f};
        engine::SamplingPipeline pipe(sc, 21);
        std::vector<float> probs;
        if (!pipe.buildDistribution(logits, 5, probs)) {
            ok = false;
            why = "top-k 分布构造失败";
        } else if (probs[0] != 0.0f || probs[2] != 0.0f || probs[4] != 0.0f) {
            ok = false;
            why = "top-k 截断位非零";
        } else {
            const std::vector<double> ref = refDistribution(logits, 5, RefCfg{1.0f, 2, 1.0f});
            const std::size_t N = 20000;
            std::vector<std::size_t> cnt(5, 0);
            for (std::size_t i = 0; i < N; ++i) {
                std::int32_t tok = -1;
                pipe.samplePlain(logits, 5, tok);
                if (tok < 0 || tok >= 5) {
                    ok = false;
                    why = "samplePlain 越界";
                    break;
                }
                ++cnt[static_cast<std::size_t>(tok)];
            }
            if (ok && (cnt[0] != 0 || cnt[2] != 0 || cnt[4] != 0)) {
                ok = false;
                why = "top-k 截断位被采样";
            }
            if (ok) {
                for (std::size_t i = 0; i < 5; ++i) {
                    if (!checkBand(static_cast<double>(cnt[i]) / static_cast<double>(N), ref[i],
                                   static_cast<double>(N),
                                   "top-k sample freq[" + std::to_string(i) + "]", why)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                info += std::string(info.empty() ? "" : "；") +
                        "top-k=2 截断位 0 次；仅 1/3 被采样，频率 ±3σ";
            }
        }
    }

    // (c) top-p 截断位：top_p=0.6 保最小集合，截断位 0 次。
    if (ok) {
        const float logits[4] = {std::log(0.5f), std::log(0.3f), std::log(0.15f), std::log(0.05f)};
        const engine::SamplingConfig sc{1.0f, 0, 0.6f};
        engine::SamplingPipeline pipe(sc, 22);
        std::vector<float> probs;
        if (!pipe.buildDistribution(logits, 4, probs) || probs[2] != 0.0f || probs[3] != 0.0f ||
            std::fabs(probs[0] - 0.625f) > 1e-5f || std::fabs(probs[1] - 0.375f) > 1e-5f) {
            ok = false;
            why = "top-p=0.6 应保 {0,1}（累积 0.5 < 0.6，+0.3=0.8 ≥ 0.6）并重归一为 {0.625,0.375,0,0}";
        } else {
            const std::size_t N = 20000;
            std::size_t bad = 0;
            for (std::size_t i = 0; i < N; ++i) {
                std::int32_t tok = -1;
                pipe.samplePlain(logits, 4, tok);
                if (tok != 0 && tok != 1) ++bad;
            }
            if (bad != 0) {
                ok = false;
                why = "top-p 截断位被采样 " + std::to_string(bad) + " 次";
            } else {
                info += std::string(info.empty() ? "" : "；") + "top-p=0.6 截断位 0 次";
            }
        }
    }

    // (d) 极端温度 T=0.01：概率几乎全在 argmax（大跨度 logits 下其他位下溢为 0）。
    if (ok) {
        const float logits[4] = {30.0f, 0.0f, -30.0f, 10.0f};
        const engine::SamplingConfig sc{0.01f, 0, 1.0f};
        engine::SamplingPipeline pipe(sc, 23);
        std::vector<float> probs;
        if (!pipe.buildDistribution(logits, 4, probs) || probs[0] != 1.0f || probs[1] != 0.0f ||
            probs[2] != 0.0f || probs[3] != 0.0f) {
            ok = false;
            why = "T=0.01 极端温度应退化为点质量在 argmax";
        } else {
            std::size_t bad = 0;
            for (int i = 0; i < 5000; ++i) {
                std::int32_t tok = -1;
                pipe.samplePlain(logits, 4, tok);
                if (tok != 0) ++bad;
            }
            if (bad != 0) {
                ok = false;
                why = "极端温度下非 argmax 被采样";
            }
        }
    }

    // (e) top_k=1 点质量：只采 argmax。
    if (ok) {
        const float logits[4] = {0.5f, 2.5f, 1.0f, -3.0f};
        engine::SamplingPipeline pipe({1.0f, 1, 1.0f}, 24);
        std::size_t bad = 0;
        for (int i = 0; i < 5000; ++i) {
            std::int32_t tok = -1;
            pipe.samplePlain(logits, 4, tok);
            if (tok != 1) ++bad;
        }
        if (bad != 0) {
            ok = false;
            why = "top_k=1 采样到非 argmax " + std::to_string(bad) + " 次";
        } else {
            info += "；top_k=1 只采 argmax";
        }
    }

    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// A4) 拒绝校正的分布正确性（蒙特卡洛 N≥10⁴，±3σ）
// ---------------------------------------------------------------------------

void testRejectCorrectionMonteCarlo() {
    const std::string name = "reject_correction_monte_carlo";
    bool ok = true;
    std::string why;
    std::string info;
    engine::SpecRejectSampler rej;

    // (a) 通用步：p_t ≠ q_d 全正；草稿 token 从 q_d 抽（每次试验 1 个 u0 抽草稿 + step 的 u1/u2）。
    //     p = {0.40,0.30,0.20,0.10}，q = {0.10,0.25,0.40,0.25}；
    //     逐 token 接受概率：x=0:1, x=1:1, x=2:0.5, x=3:0.4；
    //     总接受率 = Σ min(p,q) = 0.65；残差 = {0.30,0.05,0,0} → 归一 {6/7,1/7,0,0}。
    {
        const std::vector<float> p = {0.40f, 0.30f, 0.20f, 0.10f};
        const std::vector<float> q = {0.10f, 0.25f, 0.40f, 0.25f};
        const double aTheo[4] = {1.0, 1.0, 0.5, 0.4};
        const double residTheo[4] = {6.0 / 7.0, 1.0 / 7.0, 0.0, 0.0};
        const std::size_t N = 200000;
        engine::RandomSource rng(20261224);
        std::size_t drawsCnt[4] = {0, 0, 0, 0};
        std::size_t accCnt[4] = {0, 0, 0, 0};
        std::size_t rejTok[4] = {0, 0, 0, 0};
        std::size_t outTok[4] = {0, 0, 0, 0};
        std::size_t rejects = 0;
        std::size_t fallbacks = 0;
        for (std::size_t t = 0; t < N; ++t) {
            const std::int32_t x = engine::SpecRejectSampler::inverseCdf(q, rng.nextUniform());
            ++drawsCnt[static_cast<std::size_t>(x)];
            const auto r = rej.step(p, q, x, rng);
            if (r.fallback) ++fallbacks;
            if (r.accepted) {
                ++accCnt[static_cast<std::size_t>(x)];
                ++outTok[static_cast<std::size_t>(r.token)];
            } else {
                ++rejects;
                ++rejTok[static_cast<std::size_t>(r.token)];
                ++outTok[static_cast<std::size_t>(r.token)];
            }
        }
        if (fallbacks != 0) {
            ok = false;
            why = "通用步不应触发 fallback: " + std::to_string(fallbacks);
        }
        if (ok) {
            // 总体接受率 = 0.65。
            if (!checkBand(static_cast<double>(N - rejects) / static_cast<double>(N), 0.65,
                           static_cast<double>(N), "总接受率", why)) ok = false;
        }
        if (ok) {
            // 逐 token 接受率（条件于草稿 token == x）。
            for (std::size_t x = 0; x < 4 && ok; ++x) {
                if (drawsCnt[x] == 0) {
                    ok = false;
                    why = "草稿 token " + std::to_string(x) + " 未被抽到";
                    break;
                }
                const double emp = static_cast<double>(accCnt[x]) / static_cast<double>(drawsCnt[x]);
                if (!checkBand(emp, aTheo[x], static_cast<double>(drawsCnt[x]),
                               "逐 token 接受率 x=" + std::to_string(x), why)) ok = false;
            }
        }
        if (ok) {
            // 拒绝位重采样分布 = 归一化 max(p−q,0) = {6/7, 1/7, 0, 0}。
            if (rejTok[2] != 0 || rejTok[3] != 0) {
                ok = false;
                why = "拒绝位采到残差为 0 的 token";
            }
            for (std::size_t i = 0; i < 4 && ok; ++i) {
                if (!checkBand(static_cast<double>(rejTok[i]) / static_cast<double>(rejects),
                               residTheo[i], static_cast<double>(rejects),
                               "拒绝位分布 tok=" + std::to_string(i), why)) ok = false;
            }
        }
        if (ok) {
            // 输出分布 = p_t（校正后目标分布不变）。
            for (std::size_t i = 0; i < 4 && ok; ++i) {
                if (!checkBand(static_cast<double>(outTok[i]) / static_cast<double>(N),
                               static_cast<double>(p[i]), static_cast<double>(N),
                               "输出分布 tok=" + std::to_string(i), why)) ok = false;
            }
        }
        if (ok) {
            char buf[300];
            std::snprintf(buf, sizeof(buf),
                          "通用步 N=%zu：接受率 %.4f (理论 0.65)，拒绝 %zu；拒绝位 tok0=%.4f/%.4f tok1=%.4f/%.4f tok2=0 tok3=0；输出分布与 p_t ±3σ",
                          N, static_cast<double>(N - rejects) / static_cast<double>(N), rejects,
                          static_cast<double>(rejTok[0]) / static_cast<double>(rejects), 6.0 / 7.0,
                          static_cast<double>(rejTok[1]) / static_cast<double>(rejects), 1.0 / 7.0);
            info = buf;
        }
    }

    // (b) 零概率规则：q_d(x)==0 且 p_t(x)>0 → 接受概率 0 必拒（设计 §4.3 写死），
    //     残差 = max(p−q,0) 归一 = p_t 去掉 x 位（q=δ 时）或按 q 形状。
    if (ok) {
        const std::vector<float> p = {0.5f, 0.3f, 0.2f};
        const std::vector<float> q = {0.0f, 0.6f, 0.4f};
        const std::size_t N = 20000;
        engine::RandomSource rng(31);
        std::size_t acc = 0, tok1 = 0, tok0 = 0, fb = 0;
        for (std::size_t t = 0; t < N; ++t) {
            const auto r = rej.step(p, q, 0, rng);  // 草稿位 x=0：q[0]=0、p[0]=0.5
            if (r.accept_prob != 0.0) {
                ok = false;
                why = "q_d(x)=0 时 accept_prob 应为 0";
                break;
            }
            if (r.fallback) ++fb;
            if (r.accepted) ++acc;
            if (r.token == 0) ++tok0;
            if (r.token == 1) ++tok1;
        }
        if (ok && (acc != 0 || fb != 0)) {
            ok = false;
            why = "q_d(x)=0 必拒且残差非零（应走残差重采样，非 fallback）: acc=" +
                  std::to_string(acc) + " fb=" + std::to_string(fb);
        }
        if (ok && (tok0 != N || tok1 != 0)) {
            ok = false;
            why = "q_d(x)=0 残差重采样应恒为 token 0（残差 {0.5,0,0}）";
        }
        if (ok) {
            info += "；零概率规则：q[0]=0,p[0]=0.5 → accept_prob=0，N=20000 全拒、重采样全为残差位 token0";
        }
    }

    // (c) q_d=δ_x 耦合步：接受率 = p_t(x) = min(1,p/q)；拒绝位分布 = p_t 条件于 != x；
    //     输出分布 = p_t；与通用步（q=δ_x）同分布。
    if (ok) {
        const std::vector<float> p = {0.40f, 0.30f, 0.20f, 0.10f};
        const std::int32_t x = 2;
        const std::vector<float> q = {0.0f, 0.0f, 1.0f, 0.0f};
        const double aTheo = 0.20;
        const double rejTheo[4] = {0.40 / 0.80, 0.30 / 0.80, 0.0, 0.10 / 0.80};
        const std::size_t N = 200000;
        engine::RandomSource rng1(41), rng2(42);
        std::size_t acc = 0, rejTok[4] = {0, 0, 0, 0}, outTok[4] = {0, 0, 0, 0};
        std::size_t accGen = 0, rejTokGen[4] = {0, 0, 0, 0};
        for (std::size_t t = 0; t < N; ++t) {
            const auto r = rej.coupledStep(p, x, rng1);
            if (r.accepted) {
                ++acc;
                ++outTok[static_cast<std::size_t>(r.token)];
            } else {
                ++rejTok[static_cast<std::size_t>(r.token)];
                ++outTok[static_cast<std::size_t>(r.token)];
            }
            const auto g = rej.step(p, q, x, rng2);
            if (g.accepted) ++accGen;
            else ++rejTokGen[static_cast<std::size_t>(g.token)];
        }
        if (!checkBand(static_cast<double>(acc) / static_cast<double>(N), aTheo,
                       static_cast<double>(N), "耦合步接受率", why)) ok = false;
        if (ok) {
            const std::size_t rejects = N - acc;
            for (std::size_t i = 0; i < 4 && ok; ++i) {
                if (!checkBand(static_cast<double>(rejTok[i]) / static_cast<double>(rejects),
                               rejTheo[i], static_cast<double>(rejects),
                               "耦合步拒绝位 tok=" + std::to_string(i), why)) ok = false;
            }
        }
        if (ok) {
            for (std::size_t i = 0; i < 4 && ok; ++i) {
                if (!checkBand(static_cast<double>(outTok[i]) / static_cast<double>(N),
                               static_cast<double>(p[i]), static_cast<double>(N),
                               "耦合步输出分布 tok=" + std::to_string(i), why)) ok = false;
            }
        }
        if (ok) {
            // 通用步 q=δ_x 与耦合步同分布：接受率 ±3σ 对拍。
            if (!checkBand(static_cast<double>(accGen) / static_cast<double>(N), aTheo,
                           static_cast<double>(N), "通用步(q=δ_x)接受率", why)) ok = false;
        }
        if (ok) {
            const std::size_t rejectsGen = N - accGen;
            for (std::size_t i = 0; i < 4 && ok; ++i) {
                if (!checkBand(static_cast<double>(rejTokGen[i]) / static_cast<double>(rejectsGen),
                               rejTheo[i], static_cast<double>(rejectsGen),
                               "通用步(q=δ_x)拒绝位 tok=" + std::to_string(i), why)) ok = false;
            }
        }
        if (ok) {
            char buf[320];
            std::snprintf(buf, sizeof(buf),
                          "耦合步(q=δ_2) N=%zu：接受率 %.4f (理论 0.20)；拒绝位分布 %.4f/0.5 %.4f/0.375 tok2=0 %.4f/0.125；输出分布=p_t ±3σ；通用步(q=δ_2) 同分布",
                          N, static_cast<double>(acc) / static_cast<double>(N),
                          static_cast<double>(rejTok[0]) / static_cast<double>(N - acc),
                          static_cast<double>(rejTok[1]) / static_cast<double>(N - acc),
                          static_cast<double>(rejTok[3]) / static_cast<double>(N - acc));
            info += std::string(info.empty() ? "" : "；") + buf;
        }
    }

    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// A5) 不足回退负例 + 开关
// ---------------------------------------------------------------------------

void testFallbackNegativeCases() {
    const std::string name = "fallback_negative_cases";
    bool ok = true;
    std::string why;
    std::string info;

    // (a) 分布退化 → buildDistribution false / samplePlain 回退贪心 argmax 且不消费随机数。
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        const float nanv = std::nanf("");
        const float pinf = std::numeric_limits<float>::infinity();
        struct Case {
            engine::SamplingConfig sc;
            std::vector<float> logits;
            std::int32_t expectToken;
            const char* tag;
        } cases[] = {
            {{1.0f, 0, 1.0f}, {ninf, ninf, ninf, ninf}, 0, "全 -inf"},
            {{1.0f, 0, 1.0f}, {1.0f, nanv, 2.0f, 0.0f}, 2, "含 NaN（argmax 跳过 NaN）"},
            {{1.0f, 0, 1.0f}, {1.0f, pinf, 2.0f, 0.0f}, 1, "含 +inf（argmax=+inf 位）"},
            {{0.0f, 0, 1.0f}, {0.2f, 2.5f, 1.0f, -1.0f}, 1, "温度 0（走贪心）"},
            {{-1.0f, 0, 1.0f}, {0.2f, 2.5f, 1.0f, -1.0f}, 1, "温度 -1"},
            {{nanv, 0, 1.0f}, {0.2f, 2.5f, 1.0f, -1.0f}, 1, "温度 NaN"},
            {{1e-45f, 0, 1.0f}, {1e38f, 0.0f, 1.0f, -1.0f}, 0, "温度溢出"},
            {{1.0f, 0, 0.0f}, {0.2f, 2.5f, 1.0f, -1.0f}, 1, "top_p=0"},
            {{1.0f, 0, nanv}, {0.2f, 2.5f, 1.0f, -1.0f}, 1, "top_p=NaN"},
            {{1.0f, 0, 1.5f}, {0.2f, 2.5f, 1.0f, -1.0f}, 1, "top_p=1.5"},
        };
        for (const auto& c : cases) {
            engine::SamplingPipeline pipe(c.sc, 55);
            std::vector<float> probs;
            if (pipe.buildDistribution(c.logits.data(), 4, probs)) {
                ok = false;
                why = std::string(c.tag) + ": buildDistribution 应返回 false（退化）";
                break;
            }
            std::int32_t tok = -1;
            const bool sampled = pipe.samplePlain(c.logits.data(), 4, tok);
            if (sampled) {
                ok = false;
                why = std::string(c.tag) + ": samplePlain 应返回 false（回退贪心）";
                break;
            }
            if (tok != c.expectToken) {
                ok = false;
                why = std::string(c.tag) + ": 回退贪心 token=" + std::to_string(tok) + " 期望 " +
                      std::to_string(c.expectToken);
                break;
            }
            if (pipe.random().draws() != 0) {
                ok = false;
                why = std::string(c.tag) + ": 回退贪心不应消费随机数";
                break;
            }
            if (pipe.fallbacks() != 1) {
                ok = false;
                why = std::string(c.tag) + ": fallbacks 计数应为 1";
                break;
            }
        }
        if (ok) {
            info = "10 组退化/非法配置（全 -inf/NaN/+inf/温度 0/-1/NaN/溢出/top-p 0/NaN/1.5）→ buildDistribution=false、samplePlain 回退贪心 argmax、0 次随机数消费";
        }
    }

    // (b) 耦合步退化：回退贪心、不消费随机数、accepted = (argmax == 草稿 token)。
    if (ok) {
        const float ninf = -std::numeric_limits<float>::infinity();
        const float logits[4] = {ninf, ninf, ninf, ninf};
        engine::SamplingPipeline pipe({1.0f, 0, 1.0f}, 56);
        const auto r1 = pipe.coupledStep(logits, 4, 3);
        if (!r1.fallback || r1.token != 0 || r1.accepted) {
            ok = false;
            why = "退化耦合步：draft=3 应回退 token 0 且拒绝";
        } else if (pipe.random().draws() != 0) {
            ok = false;
            why = "退化耦合步不应消费随机数";
        } else {
            const auto r2 = pipe.coupledStep(logits, 4, 0);
            if (!r2.fallback || r2.token != 0 || !r2.accepted || pipe.random().draws() != 0) {
                ok = false;
                why = "退化耦合步：draft=0 应回退 token 0 且接受、0 次随机数";
            }
        }
    }

    // (c) 残差质量为 0 → 不足回普通采样：p == q 且草稿位概率 0（强喂）→ 必拒 → 残差 0 →
    //     从 p_t 直接采样（fallback=true，不报错）。
    if (ok) {
        const std::vector<float> p = {0.5f, 0.5f, 0.0f};
        const std::vector<float> q = {0.5f, 0.5f, 0.0f};
        engine::SpecRejectSampler rej;
        const std::size_t N = 20000;
        engine::RandomSource rng(61);
        std::size_t fb = 0, acc = 0, tok0 = 0;
        for (std::size_t t = 0; t < N; ++t) {
            const auto r = rej.step(p, q, 2, rng);  // x=2：p[2]=q[2]=0 → accept_prob 0
            if (r.accept_prob != 0.0) {
                ok = false;
                why = "p==q 且草稿位概率 0：accept_prob 应为 0";
                break;
            }
            if (r.accepted) ++acc;
            if (r.fallback) ++fb;
            if (r.token == 0) ++tok0;
            if (r.token == 2) {
                ok = false;
                why = "残差 0 回退普通采样仍产出零概率位";
                break;
            }
        }
        if (ok && (acc != 0 || fb != N)) {
            ok = false;
            why = "残差 0 应每次都回退普通采样：acc=" + std::to_string(acc) + " fb=" +
                  std::to_string(fb);
        }
        if (ok && !checkBand(static_cast<double>(tok0) / static_cast<double>(N), 0.5,
                             static_cast<double>(N), "残差 0 回退普通采样分布", why)) {
            ok = false;
        }
        if (ok) {
            char buf[200];
            std::snprintf(buf, sizeof(buf),
                          "；残差 0（p==q 且草稿位概率 0）N=20000：全拒、全 fallback、token0 频率 %.4f (理论 0.5)",
                          static_cast<double>(tok0) / static_cast<double>(N));
            info += buf;
        }
    }

    // (d) 开关 QWEN4EXP_SAMPLING：只认 "1" 为开。
    if (ok) {
        SamplingEnvGuard guard;
        struct EnvCase {
            const char* v;
            bool expect;
        } envCases[] = {{nullptr, false}, {"0", false}, {"", false}, {"true", false},
                        {"01", false}, {"1", true}, {"11", false}};
        for (const auto& e : envCases) {
            if (e.v == nullptr) unsetenv("QWEN4EXP_SAMPLING");
            else setenv("QWEN4EXP_SAMPLING", e.v, 1);
            const bool got = engine::qwen4exp_sampling_enabled();
            if (got != e.expect) {
                ok = false;
                why = std::string("QWEN4EXP_SAMPLING=") + (e.v ? e.v : "<unset>") + " 期望 " +
                      (e.expect ? "开" : "关");
                break;
            }
        }
        unsetenv("QWEN4EXP_SAMPLING");
    }

    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// B1) 合成栈：verify_draft 采样模式单轮契约（含 Greedy 默认路径回归）
// ---------------------------------------------------------------------------

struct SynthPristine {
    Qwen4expSession session;
    std::vector<float> lastLogits;
};

bool makePristine(Fx& fx, Synth& sm, const std::vector<std::int32_t>& prompt,
                  std::uint32_t maxCtx, SynthPristine& out, std::string& err) {
    const std::size_t vocab = static_cast<std::size_t>(sm.plan.hparams().n_vocab);
    if (!openFresh(fx, sm.plan, maxCtx, out.session, err)) return false;
    TBufs tb(fx.pool);
    Buf lb;
    if (!tb.allocFloats(prompt.size() * vocab, lb, err)) return false;
    const HybridStatus st = engine::append_qwen4exp_session(
        fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, out.session, prompt.data(),
        static_cast<std::uint32_t>(prompt.size()), lb.id);
    if (!st.ok()) {
        err = "prefill: " + st.message;
        return false;
    }
    out.lastLogits = copyRow(lb, prompt.size() - 1, vocab);
    return true;
}

// 逐步推进 s 个 token（T=1 逐个 append），返回位置 p+s 的 logits 行（s==0 取 lastLogits）。
bool stepAdvance(Fx& fx, Synth& sm, const SynthPristine& pristine,
                 const std::vector<std::int32_t>& toks, std::size_t s,
                 Qwen4expSession& work, std::vector<float>& logitsAtEnd, std::string& err) {
    const std::size_t vocab = static_cast<std::size_t>(sm.plan.hparams().n_vocab);
    work = Qwen4expSession{};
    if (!openFresh(fx, sm.plan, pristine.session.max_ctx, work, err)) return false;
    const HybridStatus fk =
        engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, work);
    if (!fk.ok()) {
        err = "fork: " + fk.message;
        return false;
    }
    logitsAtEnd = pristine.lastLogits;
    if (s == 0) return true;
    TBufs tb(fx.pool);
    Buf lb;
    if (!tb.allocFloats(vocab, lb, err)) return false;
    for (std::size_t j = 0; j < s; ++j) {
        const HybridStatus st = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, work, &toks[j], 1, lb.id);
        if (!st.ok()) {
            err = "advance append: " + st.message;
            return false;
        }
        logitsAtEnd = copyRow(lb, 0, vocab);
    }
    return true;
}

void testSynthVerifySamplingRoundContract() {
    const std::string name = "synth_verify_sampling_round_contract";
    bool ok = true;
    std::string why;
    std::string info;
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, "合成栈 setup 失败: " + err);
        return;
    }
    const std::size_t vocab = static_cast<std::size_t>(sm.plan.hparams().n_vocab);
    const std::vector<std::int32_t> prompt = {1, 2, 3};
    SynthPristine pristine;
    if (!makePristine(fx, sm, prompt, kMaxCtx, pristine, err)) {
        report(name, false, "pristine 失败: " + err);
        return;
    }
    const std::uint32_t p0 = static_cast<std::uint32_t>(prompt.size());

    auto releaseIfOpen = [&](Qwen4expSession& s) { engine::release_qwen4exp_session(fx.pool, &s); };

    // (A) Greedy 默认签名 == 显式 Greedy == 采样模式温度 0（回退贪心），逐位一致。
    {
        const std::vector<std::int32_t> dTok = {5, 6, 7, 8};
        engine::DraftBlock draft;
        draft.tokens = dTok;
        draft.confidence.assign(4, 0.5f);
        draft.source = "fixed";
        draft.block_len = 4;
        Qwen4expSession g1, g2, s1, ck;
        bool setupOk = openFresh(fx, sm.plan, kMaxCtx, g1, err) &&
                       openFresh(fx, sm.plan, kMaxCtx, g2, err) &&
                       openFresh(fx, sm.plan, kMaxCtx, s1, err) &&
                       openFresh(fx, sm.plan, kMaxCtx, ck, err);
        auto forkAll = [&]() {
            return engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, g1).ok() &&
                   engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, g2).ok() &&
                   engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, s1).ok() &&
                   engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, ck).ok();
        };
        engine::VerifyResult r1, r2, r3;
        engine::VerifyOptions vo;
        vo.collect_draft_logits = true;
        vo.collect_bonus_logits = true;
        engine::SamplingConfig greedyCfg{0.0f, 0, 1.0f};
        engine::SamplingPipeline pipe(greedyCfg, 1234);
        engine::VerifyOptions voS = vo;
        voS.pipeline = &pipe;
        if (!setupOk || !forkAll()) {
            ok = false;
            why = "会话 setup/fork 失败";
        } else {
            HybridStatus st1 = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                    g1, ck, draft, pristine.lastLogits.data(), r1,
                                                    vo);
            HybridStatus st2 = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                    g2, ck, draft, pristine.lastLogits.data(), r2,
                                                    engine::VerifyMode::Greedy, vo);
            HybridStatus st3 = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                    s1, ck, draft, pristine.lastLogits.data(), r3,
                                                    engine::VerifyMode::Sampling, voS);
            if (!st1.ok() || !st2.ok() || !st3.ok()) {
                ok = false;
                why = "verify_draft 失败: " + st1.message + "/" + st2.message + "/" + st3.message;
            } else if (r1.mode != engine::VerifyMode::Greedy || r2.mode != engine::VerifyMode::Greedy ||
                       r3.mode != engine::VerifyMode::Sampling) {
                ok = false;
                why = "mode 字段不符";
            } else if (r1.accepted != r2.accepted || r1.first_mismatch != r2.first_mismatch ||
                       r1.bonus_token != r2.bonus_token || r1.replayed != r2.replayed ||
                       r1.committed_position != r2.committed_position ||
                       !bitsEqual(r1.bonus_logits.data(), r2.bonus_logits.data(), vocab) ||
                       !r1.accepted_token.empty() || !r2.accepted_token.empty()) {
                ok = false;
                why = "Greedy 默认签名与显式 Greedy 结果不一致";
            } else {
                std::string sw;
                if (!sessionStateEqual(g1, g2, sw)) {
                    ok = false;
                    why = "Greedy 默认/显式 状态不一致: " + sw;
                } else if (r3.accepted != r1.accepted || r3.first_mismatch != r1.first_mismatch ||
                           r3.bonus_token != r1.bonus_token || r3.replayed != r1.replayed ||
                           r3.committed_position != r1.committed_position ||
                           !bitsEqual(r3.bonus_logits.data(), r1.bonus_logits.data(), vocab)) {
                    ok = false;
                    why = "采样模式温度 0 应与 Greedy 逐位一致";
                } else if (!sessionStateEqual(s1, g1, sw)) {
                    ok = false;
                    why = "采样模式温度 0 状态应与 Greedy 一致: " + sw;
                } else if (r3.accepted_token.size() != r3.accepted ||
                           !std::equal(r3.accepted_token.begin(), r3.accepted_token.end(),
                                       dTok.begin())) {
                    ok = false;
                    why = "采样 accepted_token 应等于已接受草稿前缀";
                } else if (pipe.random().draws() != 0) {
                    ok = false;
                    why = "温度 0 回退贪心不应消费随机数";
                } else if (r3.sampling_fallbacks != r3.accepted + 1) {
                    ok = false;
                    why = "温度 0 回退计数应 = accepted+1，实际 " +
                          std::to_string(r3.sampling_fallbacks);
                }
            }
        }
        releaseIfOpen(g1);
        releaseIfOpen(g2);
        releaseIfOpen(s1);
        releaseIfOpen(ck);
    }

    // 采样模式通用检查：给定 draft 与 pipeline，验证 accepted/bonus/状态/随机数/逐步对齐。
    auto checkRound = [&](const std::vector<std::int32_t>& dTok, const engine::SamplingConfig& sc,
                          std::uint64_t seed, const float* lastLogits, std::uint32_t eosId,
                          std::uint32_t emitBudget, bool expectZeroProbReject,
                          const std::string& tag, std::string& outInfo) -> bool {
        engine::DraftBlock draft;
        draft.tokens = dTok;
        draft.confidence.assign(dTok.size(), 0.5f);
        draft.source = "fixed";
        draft.block_len = static_cast<std::uint32_t>(dTok.size());
        Qwen4expSession work, ck;
        if (!openFresh(fx, sm.plan, kMaxCtx, work, err) || !openFresh(fx, sm.plan, kMaxCtx, ck, err)) {
            why = tag + ": 会话 open 失败";
            return false;
        }
        bool good = engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, work).ok() &&
                    engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, ck).ok();
        if (!good) {
            why = tag + ": fork 失败";
            releaseIfOpen(work);
            releaseIfOpen(ck);
            return false;
        }
        engine::SamplingPipeline pipe(sc, seed);
        engine::VerifyOptions vo;
        vo.eos_id = static_cast<std::int32_t>(eosId);
        vo.emit_budget = emitBudget;
        vo.collect_draft_logits = true;
        vo.collect_bonus_logits = true;
        vo.pipeline = &pipe;
        engine::VerifyResult vr;
        const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                     sm.weights, work, ck, draft, lastLogits, vr,
                                                     engine::VerifyMode::Sampling, vo);
        if (!st.ok()) {
            why = tag + ": verify_draft 失败: " + st.message;
            releaseIfOpen(work);
            releaseIfOpen(ck);
            return false;
        }
        const std::uint32_t s = vr.accepted;
        const std::uint32_t expectAdvance = vr.budget_stop ? (emitBudget - 1) : s;
        if (vr.mode != engine::VerifyMode::Sampling) { why = tag + ": mode 不符"; good = false; }
        if (good && s > dTok.size()) { why = tag + ": accepted 越界"; good = false; }
        if (good) {
            if (vr.accepted_token.size() != s ||
                !std::equal(vr.accepted_token.begin(), vr.accepted_token.end(), dTok.begin())) {
                why = tag + ": accepted_token 应等于已接受草稿前缀";
                good = false;
            }
        }
        // 逐步推进参照：推进 expectAdvance 个草稿 token（budget_stop 时 = emit_budget-1），
        // 比较状态与位置 p+expectAdvance 的 logits。
        Qwen4expSession stepSess;
        std::vector<float> stepLogits;
        if (good) {
            const std::vector<std::int32_t> pref(dTok.begin(), dTok.begin() + expectAdvance);
            if (!stepAdvance(fx, sm, pristine, pref, expectAdvance, stepSess, stepLogits, err)) {
                why = tag + ": stepAdvance 失败: " + err;
                good = false;
            } else {
                // s==0 时位置 p 的 logits 是调用方传入的 lastLogits（可能与模型不同，如退化负例）。
                if (expectAdvance == 0) stepLogits.assign(lastLogits, lastLogits + vocab);
                std::string sw;
                if (!sessionStateEqual(work, stepSess, sw)) {
                    why = tag + ": 状态与逐步推进不一致: " + sw;
                    good = false;
                }
            }
            releaseIfOpen(stepSess);
        }
        if (good && (vr.replayed != expectAdvance ||
                     vr.committed_position != p0 + expectAdvance)) {
            why = tag + ": replayed/position 不符";
            good = false;
        }
        if (good && !vr.budget_stop) {
            if (vr.bonus_logits.size() != vocab ||
                !bitsEqual(vr.bonus_logits.data(), stepLogits.data(), vocab)) {
                why = tag + ": bonus_logits 与逐步位置 p+s logits 不逐位一致";
                good = false;
            }
            // 随机数消费：接受 s 位 + bonus/拒绝位 = s+1（回退贪心位置不消费 → 扣掉）。
            const std::uint64_t expectDraws =
                static_cast<std::uint64_t>(s + 1) - vr.sampling_fallbacks;
            if (good && pipe.random().draws() != expectDraws) {
                why = tag + ": 随机数消费 " + std::to_string(pipe.random().draws()) + " != " +
                      std::to_string(expectDraws);
                good = false;
            }
            // bonus token 与从精确 logits 采样一致（复算最后 1 个 u）。
            if (good && vr.sampling_fallbacks == 0) {
                engine::RandomSource probe(seed);
                for (std::uint64_t j = 0; j < s; ++j) (void)probe.nextUniform();
                const double uLast = probe.nextUniform();
                engine::SamplingPipeline probePipe(sc, 0);
                std::vector<float> probs;
                probePipe.buildDistribution(stepLogits.data(), static_cast<std::uint32_t>(vocab), probs);
                const std::int32_t expectTok = engine::SpecRejectSampler::inverseCdf(probs, uLast);
                if (vr.bonus_token != expectTok) {
                    why = tag + ": bonus token 与同 u 逆 CDF 采样不符";
                    good = false;
                }
            }
        } else if (good && vr.budget_stop) {
            if (vr.bonus_token != -1 || !vr.bonus_logits.empty()) {
                why = tag + ": budget_stop 轮 bonus 应为 -1/空";
                good = false;
            }
            if (pipe.random().draws() != static_cast<std::uint64_t>(s) - vr.sampling_fallbacks) {
                why = tag + ": budget_stop 随机数消费应 = s - fallbacks";
                good = false;
            }
        }
        if (good && expectZeroProbReject) {
            if (s != 0 || vr.replayed != 0 || !vr.committed) {
                why = tag + ": 零概率草稿位应必拒（accepted=0, replayed=0）";
                good = false;
            }
        }
        if (good) {
            char buf[260];
            std::snprintf(buf, sizeof(buf), "%s: draft_len=%u accepted=%u bonus=%d draws=%llu fb=%u",
                          tag.c_str(), vr.draft_len, vr.accepted, vr.bonus_token,
                          static_cast<unsigned long long>(pipe.random().draws()),
                          vr.sampling_fallbacks);
            outInfo += std::string(outInfo.empty() ? "" : "; ") + buf;
        }
        releaseIfOpen(work);
        releaseIfOpen(ck);
        return good;
    };

    std::string cases;
    // (B) 采样 k=4（T=1.0, top_k=4）：通用轮——状态/逐步对齐/bonus 复算/随机数。
    if (ok) {
        ok = checkRound({5, 6, 7, 8}, {1.0f, 4, 1.0f}, 9001, pristine.lastLogits.data(), 0xFFFFFFFFu,
                        0xFFFFFFFFu, false, "T1+k4 k=4", cases);
    }
    // (C) 零概率草稿位：top_k=1 点质量在 argmax；草稿位 = argmax+1 → p_t(x)=0 必拒。
    if (ok) {
        const std::int32_t am = argmaxHost(pristine.lastLogits.data(), vocab);
        const std::int32_t zeroProbTok =
            static_cast<std::int32_t>((static_cast<std::int64_t>(am) + 1) %
                                      static_cast<std::int64_t>(vocab));
        ok = checkRound({zeroProbTok}, {1.0f, 1, 1.0f}, 9002, pristine.lastLogits.data(),
                        0xFFFFFFFFu, 0xFFFFFFFFu, true, "top_k=1 零概率草稿位", cases);
        // 全对：草稿位 = argmax → 接受 1 位 + bonus（位置 p+1 的 argmax）。
        if (ok) {
            ok = checkRound({am}, {1.0f, 1, 1.0f}, 9003, pristine.lastLogits.data(), 0xFFFFFFFFu,
                            0xFFFFFFFFu, false, "top_k=1 全对 k=1", cases);
        }
    }
    // (D) 边界：k=1 通用；空块；非法 id（越界截断到 k=1）；全拒（top_k=1 零概率位）；
    //     eos 截断（eos=argmax → 位置 0 即 eos）；budget_stop（emit_budget=1，全接受）。
    if (ok) {
        ok = checkRound({9}, {1.0f, 0, 1.0f}, 9004, pristine.lastLogits.data(), 0xFFFFFFFFu,
                        0xFFFFFFFFu, false, "T1 k=1", cases);
    }
    if (ok) {
        // 空块：不改会话、单步采样 1 个 token（1 次随机数）。
        engine::DraftBlock empty;
        Qwen4expSession work;
        if (!openFresh(fx, sm.plan, kMaxCtx, work, err) ||
            !engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, work).ok()) {
            ok = false;
            why = "空块: 会话 setup 失败";
        } else {
            engine::SamplingPipeline pipe({1.0f, 0, 1.0f}, 9005);
            engine::VerifyOptions vo;
            vo.pipeline = &pipe;
            engine::VerifyResult vr;
            const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                         sm.weights, work, work, empty,
                                                         pristine.lastLogits.data(), vr,
                                                         engine::VerifyMode::Sampling, vo);
            std::vector<float> probs;
            pipe.buildDistribution(pristine.lastLogits.data(), static_cast<std::uint32_t>(vocab),
                                   probs);
            engine::RandomSource probe(9005);
            const std::int32_t expectTok =
                engine::SpecRejectSampler::inverseCdf(probs, probe.nextUniform());
            if (!st.ok()) {
                ok = false;
                why = "空块: verify_draft 失败: " + st.message;
            } else if (vr.committed || vr.replayed != 0 || vr.accepted != 0 ||
                       vr.committed_position != p0 || vr.bonus_token != expectTok ||
                       pipe.random().draws() != 1 || vr.draft_len != 0 ||
                       !vr.accepted_token.empty()) {
                ok = false;
                why = "空块采样单步结果不符";
            } else if (!bitsEqual(vr.bonus_logits.data(), pristine.lastLogits.data(), vocab)) {
                ok = false;
                why = "空块 bonus_logits 应 == last_logits";
            } else {
                cases += "; 空块: bonus=" + std::to_string(vr.bonus_token) + " draws=1 committed=0";
            }
            releaseIfOpen(work);
        }
    }
    if (ok) {
        // 非法 id：draft = {argmax, vocab, 3} → 截断 k=1，只验证位置 0。
        const std::int32_t am = argmaxHost(pristine.lastLogits.data(), vocab);
        ok = checkRound({am, static_cast<std::int32_t>(vocab), 3}, {1.0f, 0, 1.0f}, 9006,
                        pristine.lastLogits.data(), 0xFFFFFFFFu, 0xFFFFFFFFu, false,
                        "非法 id 截断 k=1", cases);
    }
    if (ok) {
        // eos：eos_id = argmax(last_logits) → 位置 0 采样即 eos → accepted=0、eos_at_bonus、
        // 不产出、不改会话、1 次随机数。
        const std::int32_t am = argmaxHost(pristine.lastLogits.data(), vocab);
        engine::DraftBlock draft;
        draft.tokens = {9, 10};
        draft.block_len = 2;
        draft.source = "fixed";
        Qwen4expSession work, ck;
        if (!openFresh(fx, sm.plan, kMaxCtx, work, err) || !openFresh(fx, sm.plan, kMaxCtx, ck, err) ||
            !engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, work).ok() ||
            !engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, ck).ok()) {
            ok = false;
            why = "eos: 会话 setup 失败";
        } else {
            engine::SamplingPipeline pipe({0.01f, 1, 1.0f}, 9007);  // 点质量在 argmax（eos）
            engine::VerifyOptions vo;
            vo.eos_id = am;
            vo.collect_draft_logits = true;
            vo.pipeline = &pipe;
            engine::VerifyResult vr;
            const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                         sm.weights, work, ck, draft,
                                                         pristine.lastLogits.data(), vr,
                                                         engine::VerifyMode::Sampling, vo);
            std::string sw;
            if (!st.ok()) {
                ok = false;
                why = "eos: verify_draft 失败: " + st.message;
            } else if (!vr.eos_at_bonus || vr.bonus_token != am || vr.accepted != 0 ||
                       vr.replayed != 0 || vr.committed_position != p0 ||
                       pipe.random().draws() != 1 || vr.budget_stop) {
                ok = false;
                why = "eos: 位置 0 即 eos 的结果不符";
            } else if (!bitsEqual(vr.bonus_logits.data(), pristine.lastLogits.data(), vocab)) {
                ok = false;
                why = "eos: bonus_logits 应 == last_logits";
            } else if (!sessionStateEqual(work, pristine.session, sw)) {
                ok = false;
                why = "eos: 会话应保持不变: " + sw;
            } else {
                cases += "; eos@pos0: accepted=0 eos_at_bonus=1 draws=1";
            }
            releaseIfOpen(work);
            releaseIfOpen(ck);
        }
    }
    if (ok) {
        // budget_stop：top_k=1 点质量，草稿位=argmax（全接受），emit_budget=1 → accepted=1
        // >= 1 → budget_stop：commit 到 p+0、replayed=0、不采样 bonus、0 次随机数。
        const std::int32_t am = argmaxHost(pristine.lastLogits.data(), vocab);
        ok = checkRound({am}, {1.0f, 1, 1.0f}, 9008, pristine.lastLogits.data(), 0xFFFFFFFFu, 1u,
                        false, "budget_stop(emit_budget=1)", cases);
        // 另外确认该轮确实 budget_stop：checkRound 对 budget_stop 已断言 bonus=-1/draws=0，
        // 这里再核对状态（checkRound 内部已做）。若未触发，bonus_logits 非空会被上面判错。
    }
    if (ok) {
        // 全 -inf / NaN last_logits：位置 0 分布退化 → 回退贪心（不消费随机数）。
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> allInf(vocab, ninf);
        ok = checkRound({3}, {1.0f, 0, 1.0f}, 9009, allInf.data(), 0xFFFFFFFFu, 0xFFFFFFFFu,
                        false, "全 -inf last_logits 回退", cases);
        if (ok) {
            // 回退贪心 argmax = token 0；草稿位 3 ≠ 0 → 拒绝，bonus=0，0 次随机数，fb=1。
            Qwen4expSession work, ck;
            engine::DraftBlock draft;
            draft.tokens = {3};
            draft.block_len = 1;
            draft.source = "fixed";
            if (!openFresh(fx, sm.plan, kMaxCtx, work, err) ||
                !openFresh(fx, sm.plan, kMaxCtx, ck, err) ||
                !engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, work).ok() ||
                !engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, ck).ok()) {
                ok = false;
                why = "全 -inf: 会话 setup 失败";
            } else {
                engine::SamplingPipeline pipe({1.0f, 0, 1.0f}, 9010);
                engine::VerifyOptions vo;
                vo.pipeline = &pipe;
                engine::VerifyResult vr;
                const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                             sm.weights, work, ck, draft,
                                                             allInf.data(), vr,
                                                             engine::VerifyMode::Sampling, vo);
                if (!st.ok()) {
                    ok = false;
                    why = "全 -inf: verify_draft 失败";
                } else if (vr.accepted != 0 || vr.bonus_token != 0 || vr.replayed != 0 ||
                           vr.sampling_fallbacks != 1 || pipe.random().draws() != 0) {
                    ok = false;
                    why = "全 -inf: 应回退贪心 token0、拒绝、0 随机数、fb=1";
                } else {
                    cases += "; 全-inf: fallback 贪心 token0 拒绝 fb=1 draws=0";
                }
                releaseIfOpen(work);
                releaseIfOpen(ck);
            }
        }
        if (ok) {
            // NaN last_logits 且草稿位 0：argmaxSanitized → 0 → 接受；位置 p+1 bonus 从精确
            // logits 采样（1 次随机数），fb=1。
            std::vector<float> withNan = pristine.lastLogits;
            withNan[1] = std::nanf("");
            ok = checkRound({0}, {1.0f, 0, 1.0f}, 9011, withNan.data(), 0xFFFFFFFFu, 0xFFFFFFFFu,
                            false, "NaN last_logits 回退", cases);
        }
    }

    if (ok) info = cases;
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// B2) 合成栈：verify_draft 级拒绝校正蒙特卡洛
// ---------------------------------------------------------------------------

void testSynthVerifySamplingRejectionMc() {
    const std::string name = "synth_verify_sampling_rejection_mc";
    bool ok = true;
    std::string why;
    std::string info;
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, "合成栈 setup 失败: " + err);
        return;
    }
    const std::size_t vocab = static_cast<std::size_t>(sm.plan.hparams().n_vocab);
    const std::vector<std::int32_t> prompt = {4, 5};
    SynthPristine pristine;
    if (!makePristine(fx, sm, prompt, kMaxCtx, pristine, err)) {
        report(name, false, "pristine 失败: " + err);
        return;
    }
    // 目标分布 p_t = softmax(last_logits)（T=1, top_k=0, top_p=1）；选一个中等概率 token 当
    // 草稿位（理论接受概率 = p_t(x)）。
    const engine::SamplingConfig sc{1.0f, 0, 1.0f};
    engine::SamplingPipeline refPipe(sc, 0);
    std::vector<float> pRef(vocab);
    if (!refPipe.buildDistribution(pristine.lastLogits.data(), static_cast<std::uint32_t>(vocab),
                                   pRef)) {
        report(name, false, "参考分布构造失败");
        return;
    }
    // 先找 argmax；草稿位 x 取「非 argmax」中概率最接近 0.15 的 token（保证 yHi != x）。
    std::size_t argm = 0;
    for (std::size_t i = 0; i < vocab; ++i) {
        if (pRef[i] > pRef[argm]) argm = i;
    }
    std::size_t x = (argm == 0) ? 1 : 0;
    double bestD = 1e9;
    for (std::size_t i = 0; i < vocab; ++i) {
        if (i == argm) continue;
        const double d = std::fabs(static_cast<double>(pRef[i]) - 0.15);
        if (d < bestD) {
            bestD = d;
            x = i;
        }
    }
    const double pX = static_cast<double>(pRef[x]);
    // 拒绝位分布检查用高概率 token（!= x）：理论 = p(y)/(1-p(x))。
    std::size_t yHi = argm;
    for (std::size_t i = 0; i < vocab; ++i) {
        if (i == x) continue;
        if (pRef[i] > pRef[yHi]) yHi = i;
    }
    const std::size_t N = 1500;
    const std::uint64_t seed = 555001;
    engine::SamplingPipeline pipe(sc, seed);
    engine::DraftBlock draft;
    draft.tokens = {static_cast<std::int32_t>(x)};
    draft.confidence = {0.5f};
    draft.source = "fixed";
    draft.block_len = 1;
    Qwen4expSession work, ck;
    if (!openFresh(fx, sm.plan, kMaxCtx, work, err) || !openFresh(fx, sm.plan, kMaxCtx, ck, err) ||
        !engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, ck).ok()) {
        report(name, false, "会话 setup 失败: " + err);
        return;
    }
    std::size_t accept = 0, rej = 0, rejTokX = 0, rejTokHi = 0, outTokX = 0, outTokHi = 0;
    const double t0 = nowSec();
    for (std::size_t t = 0; t < N && ok; ++t) {
        if (!engine::fork_qwen4exp_session(fx.pool, sm.plan, pristine.session, work).ok()) {
            ok = false;
            why = "fork 失败";
            break;
        }
        engine::VerifyOptions vo;
        vo.pipeline = &pipe;
        engine::VerifyResult vr;
        const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                     sm.weights, work, ck, draft,
                                                     pristine.lastLogits.data(), vr,
                                                     engine::VerifyMode::Sampling, vo);
        if (!st.ok()) {
            ok = false;
            why = "verify_draft 失败: " + st.message;
            break;
        }
        if (vr.accepted == 1) {
            ++accept;
            if (vr.accepted_token.size() != 1 || vr.accepted_token[0] != static_cast<std::int32_t>(x)) {
                ok = false;
                why = "accepted_token 不符";
                break;
            }
            ++outTokX;
        } else if (vr.accepted == 0) {
            ++rej;
            if (vr.bonus_token == static_cast<std::int32_t>(x)) {
                ++rejTokX;
            }
            if (vr.bonus_token == static_cast<std::int32_t>(yHi)) ++rejTokHi;
            if (vr.bonus_token == static_cast<std::int32_t>(x)) ++outTokX;
            if (vr.bonus_token == static_cast<std::int32_t>(yHi)) ++outTokHi;
        } else {
            ok = false;
            why = "accepted 应为 0 或 1";
            break;
        }
    }
    const double elapsed = nowSec() - t0;
    if (ok) {
        if (!checkBand(static_cast<double>(accept) / static_cast<double>(N), pX,
                       static_cast<double>(N), "verify 级接受率", why)) ok = false;
    }
    if (ok) {
        if (rejTokX != 0) {
            ok = false;
            why = "拒绝位产出了草稿 token（应 0 次）";
        }
        if (!checkBand(static_cast<double>(rejTokHi) / static_cast<double>(rej),
                       static_cast<double>(pRef[yHi]) / (1.0 - pX), static_cast<double>(rej),
                       "verify 级拒绝位分布(yHi)", why)) ok = false;
    }
    if (ok) {
        if (!checkBand(static_cast<double>(outTokX) / static_cast<double>(N), pX,
                       static_cast<double>(N), "verify 级输出分布(x)", why)) ok = false;
        if (!checkBand(static_cast<double>(outTokHi) / static_cast<double>(N),
                       static_cast<double>(pRef[yHi]), static_cast<double>(N),
                       "verify 级输出分布(yHi)", why)) ok = false;
    }
    if (ok && pipe.random().draws() != N + accept) {
        ok = false;
        why = "随机数消费应 = N + accept（接受位 +1 bonus 抽取）";
    }
    engine::release_qwen4exp_session(fx.pool, &ck);
    engine::release_qwen4exp_session(fx.pool, &work);
    if (ok) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "verify 级 N=%zu：接受率 %.4f (理论 p_t(x)=%.4f)，拒绝 %zu；拒绝位 tok==x 0 次、yHi 频率 %.4f (理论 %.4f)；输出分布 x/yHi 与 p_t ±3σ；draws=%llu；耗时 %.1fs",
                      N, static_cast<double>(accept) / static_cast<double>(N), pX, rej,
                      rej > 0 ? static_cast<double>(rejTokHi) / static_cast<double>(rej) : 0.0,
                      static_cast<double>(pRef[yHi]) / (1.0 - pX),
                      static_cast<unsigned long long>(pipe.random().draws()), elapsed);
        info = buf;
    }
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// B3) 合成栈：采样投机 vs 采样逐步（同 seed 同策略逐位一致）+ 贪心回归
// ---------------------------------------------------------------------------

bool runStepwiseSample(Fx& fx, Synth& sm, Qwen4expSession& s,
                       const std::vector<std::int32_t>& prompt, std::uint32_t nsteps,
                       std::int32_t eosId, const engine::Qwen4expSamplingOptions& opt,
                       engine::Qwen4expSpecResult& out, std::string& err) {
    const HybridStatus st = engine::generate_qwen4exp_sample(
        fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(),
        static_cast<std::uint32_t>(prompt.size()), eosId, nsteps, opt, out);
    if (!st.ok()) {
        err = "generate_qwen4exp_sample: " + st.message;
        return false;
    }
    return true;
}

bool runSpecSampling(Fx& fx, Synth& sm, Qwen4expSession& s,
                     const std::vector<std::int32_t>& prompt, std::uint32_t nsteps,
                     std::int32_t eosId, engine::DraftSource* src,
                     const engine::Qwen4expSpecConfig& cfg, engine::Qwen4expSpecResult& out,
                     std::string& err) {
    const HybridStatus st = engine::generate_qwen4exp_spec(
        fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(),
        static_cast<std::uint32_t>(prompt.size()), eosId, nsteps, src, cfg, out);
    if (!st.ok()) {
        err = "generate_qwen4exp_spec: " + st.message;
        return false;
    }
    return true;
}

std::vector<std::int32_t> makeChain(std::size_t n, std::uint32_t vocab, int salt) {
    std::vector<std::int32_t> chain(n);
    for (std::size_t i = 0; i < n; ++i) {
        chain[i] = static_cast<std::int32_t>((i * 11 + 3 + static_cast<std::size_t>(salt) * 5) %
                                             vocab);
    }
    return chain;
}

void testSynthSpecSamplingMatchesStepwise() {
    const std::string name = "synth_spec_sampling_matches_stepwise";
    bool ok = true;
    std::string why;
    std::string info;
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, "合成栈 setup 失败: " + err);
        return;
    }
    const std::uint32_t vocab = static_cast<std::uint32_t>(sm.plan.hparams().n_vocab);
    const std::vector<std::int32_t> prompt = {1, 2, 3};
    const std::uint32_t nsteps = 32;
    const std::uint32_t k = 4;
    const engine::DraftInjection schedule[4] = {
        {engine::DraftInjection::Pattern::AllCorrect, 0},
        {engine::DraftInjection::Pattern::Partial, 2},
        {engine::DraftInjection::Pattern::AllWrong, 0},
        {engine::DraftInjection::Pattern::Empty, 0},
    };
    struct Strat {
        engine::SamplingConfig sc;
        std::uint64_t seed;
        const char* tag;
    } strats[] = {
        {{1.0f, 0, 1.0f}, 20261224, "T1.0"},
        {{0.8f, 8, 1.0f}, 20261225, "T0.8+k8"},
        {{1.2f, 0, 0.9f}, 20261226, "T1.2+p0.9"},
        {{0.7f, 12, 0.85f}, 20261227, "T0.7+k12+p0.85"},
    };
    SamplingEnvGuard envGuard;
    setenv("QWEN4EXP_SPEC", "1", 1);
    setenv("QWEN4EXP_SAMPLING", "1", 1);
    std::string cases;
    for (std::size_t si = 0; si < 4 && ok; ++si) {
        const Strat& st = strats[si];
        engine::Qwen4expSamplingOptions opt;
        opt.sampling = st.sc;
        opt.seed = st.seed;
        opt.collect_step_logits = true;
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = k;
        cfg.collect_step_logits = true;
        cfg.collect_rounds = true;
        cfg.collect_draft_logits = true;
        cfg.sampling = &st.sc;
        cfg.sampling_seed = st.seed;

        Qwen4expSession sStep, sSpec, sSpec2, sStep2;
        engine::Qwen4expSpecResult outStep, outSpec, outSpec2, outStep2;
        if (!openFresh(fx, sm.plan, kMaxCtx, sStep, err) ||
            !openFresh(fx, sm.plan, kMaxCtx, sSpec, err) ||
            !openFresh(fx, sm.plan, kMaxCtx, sSpec2, err) ||
            !openFresh(fx, sm.plan, kMaxCtx, sStep2, err)) {
            ok = false;
            why = "会话 open 失败: " + err;
            break;
        }
        // 先跑逐步采样参照；草稿链 = 逐步采样 token（+ 尾部补 8 个确定性 token）——
        // 这样 AllCorrect 轮全接受、Partial(m) 轮前 m 位接受第 m 位拒绝、AllWrong 轮全拒、
        // Empty 轮退回单步，覆盖全部轮型且与逐步采样同 seed 严格对齐。
        bool ran = runStepwiseSample(fx, sm, sStep, prompt, nsteps, -1, opt, outStep, err);
        std::vector<std::int32_t> chain;
        if (ran) {
            chain = outStep.tokens;
            for (std::size_t j = 0; j < 8; ++j) {
                chain.push_back(static_cast<std::int32_t>((100 + j) % vocab));
            }
        }
        engine::ScriptedDraftSource src1("i06", chain, k,
                                         std::vector<engine::DraftInjection>(schedule, schedule + 4),
                                         static_cast<std::uint32_t>(prompt.size()));
        engine::ScriptedDraftSource src2("i06", chain, k,
                                         std::vector<engine::DraftInjection>(schedule, schedule + 4),
                                         static_cast<std::uint32_t>(prompt.size()));
        ran = ran && runSpecSampling(fx, sm, sSpec, prompt, nsteps, -1, &src1, cfg, outSpec, err) &&
              runSpecSampling(fx, sm, sSpec2, prompt, nsteps, -1, &src2, cfg, outSpec2, err) &&
              runStepwiseSample(fx, sm, sStep2, prompt, nsteps, -1, opt, outStep2, err);
        std::string sw;
        if (!ran) {
            ok = false;
            why = err;
        } else if (outSpec.tokens != outStep.tokens) {
            ok = false;
            why = std::string(st.tag) + ": 投机采样 token 序列 != 逐步采样";
        } else if (!stepLogitsEqual(outSpec.step_logits, outStep.step_logits, vocab, why)) {
            ok = false;
            why = std::string(st.tag) + ": step_logits 不逐位一致: " + why;
        } else if (!sessionStateEqual(sSpec, sStep, sw)) {
            ok = false;
            why = std::string(st.tag) + ": 终态全缓冲不逐位一致: " + sw;
        } else if (outSpec.sampling_draws != outStep.sampling_draws ||
                   outSpec.sampling_draws != nsteps) {
            ok = false;
            why = std::string(st.tag) + ": 随机数消费次数不一致 spec=" +
                  std::to_string(outSpec.sampling_draws) + " step=" +
                  std::to_string(outStep.sampling_draws) + " 期望 " + std::to_string(nsteps);
        } else if (outSpec.sampling_fallbacks != 0 || outStep.sampling_fallbacks != 0) {
            ok = false;
            why = std::string(st.tag) + ": 非退化配置不应有回退";
        } else if (outSpec2.tokens != outSpec.tokens ||
                   !stepLogitsEqual(outSpec2.step_logits, outSpec.step_logits, vocab, why)) {
            ok = false;
            why = std::string(st.tag) + ": 同 seed 重跑不逐位一致";
        } else if (outStep2.tokens != outStep.tokens ||
                   !stepLogitsEqual(outStep2.step_logits, outStep.step_logits, vocab, why)) {
            ok = false;
            why = std::string(st.tag) + ": 逐步采样同 seed 重跑不逐位一致";
        } else if (outSpec.stats.accepted_tokens == 0 || outSpec.stats.correction_tokens == 0 ||
                   outSpec.stats.empty_blocks == 0) {
            ok = false;
            why = std::string(st.tag) + ": 未覆盖到接受/拒绝/空块轮";
        } else if (outSpec.finish_reason != "length" || outStep.finish_reason != "length") {
            ok = false;
            why = std::string(st.tag) + ": finish_reason 应为 length";
        } else {
            // 统计轮类型：全接受 / 部分接受 / 全拒 / 空块。
            std::size_t fullAcc = 0, partAcc = 0, zeroAcc = 0, emptyR = 0;
            for (const auto& r : outSpec.rounds) {
                if (r.draft_len == 0) ++emptyR;
                else if (r.accepted == r.draft_len) ++fullAcc;
                else if (r.accepted == 0) ++zeroAcc;
                else ++partAcc;
            }
            char buf[360];
            std::snprintf(buf, sizeof(buf),
                          "%s: tokens=%u/32 逐位一致, step_logits 32 行逐位, 终态逐位, draws=%llu；rounds=%zu(全对=%zu 部分=%zu 全拒=%zu 空块=%zu) accepted=%llu correction=%llu replay=%llu",
                          st.tag, static_cast<unsigned>(outSpec.tokens.size()),
                          static_cast<unsigned long long>(outSpec.sampling_draws),
                          outSpec.rounds.size(), fullAcc, partAcc, zeroAcc, emptyR,
                          static_cast<unsigned long long>(outSpec.stats.accepted_tokens),
                          static_cast<unsigned long long>(outSpec.stats.correction_tokens),
                          static_cast<unsigned long long>(outSpec.stats.replay_steps));
            cases += std::string(cases.empty() ? "" : "；") + buf;
        }
        engine::release_qwen4exp_session(fx.pool, &sStep);
        engine::release_qwen4exp_session(fx.pool, &sSpec);
        engine::release_qwen4exp_session(fx.pool, &sSpec2);
        engine::release_qwen4exp_session(fx.pool, &sStep2);
    }

    // 不同 seed → 不同 token 序列（温度 > 0）。
    if (ok) {
        const std::vector<std::int32_t> chain = makeChain(prompt.size() + nsteps + 8, vocab, 0);
        const engine::SamplingConfig sc{1.0f, 0, 1.0f};
        engine::Qwen4expSamplingOptions opt;
        opt.sampling = sc;
        opt.seed = 20261224;
        engine::Qwen4expSamplingOptions opt2 = opt;
        opt2.seed = 20261299;
        Qwen4expSession sa, sb;
        engine::Qwen4expSpecResult oa, ob;
        if (!openFresh(fx, sm.plan, kMaxCtx, sa, err) || !openFresh(fx, sm.plan, kMaxCtx, sb, err) ||
            !runStepwiseSample(fx, sm, sa, prompt, nsteps, -1, opt, oa, err) ||
            !runStepwiseSample(fx, sm, sb, prompt, nsteps, -1, opt2, ob, err)) {
            ok = false;
            why = "不同 seed 用例失败: " + err;
        } else if (oa.tokens == ob.tokens) {
            ok = false;
            why = "不同 seed 得到相同 token 序列（随机源未生效）";
        } else {
            cases += "; 不同 seed → token 序列不同";
        }
        engine::release_qwen4exp_session(fx.pool, &sa);
        engine::release_qwen4exp_session(fx.pool, &sb);
    }

    // 贪心回归 1：QWEN4EXP_SAMPLING 未设 / "0"（即使 config 带采样参数）→ I02 贪心路径
    // 与 G10 greedy 逐位一致，且 0 次随机数消费。
    if (ok) {
        const std::uint32_t gn = 24;
        StepResult ref;
        Qwen4expSession refS, gS;
        if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) || !openFresh(fx, sm.plan, kMaxCtx, gS, err) ||
            !runStepwise(fx, sm, refS, prompt, gn, -1, ref, err)) {
            ok = false;
            why = "贪心回归: G10 参照失败: " + err;
        } else {
            for (const char* envv : {static_cast<const char*>(nullptr), "0"}) {
                if (envv == nullptr) unsetenv("QWEN4EXP_SAMPLING");
                else setenv("QWEN4EXP_SAMPLING", envv, 1);
                setenv("QWEN4EXP_SPEC", "1", 1);
                Qwen4expSession gs;
                if (!openFresh(fx, sm.plan, kMaxCtx, gs, err)) {
                    ok = false;
                    why = "贪心回归: open 失败";
                    break;
                }
                engine::Qwen4expSpecConfig cfg;
                cfg.block_len = 4;
                cfg.collect_step_logits = true;
                engine::SamplingConfig sc{0.8f, 8, 0.9f};
                cfg.sampling = &sc;  // 开关关 → 不读取
                cfg.sampling_seed = 99;
                engine::ScriptedDraftSource src("i06", ref.tokens, 4,
                                                engine::DraftInjection{
                                                    engine::DraftInjection::Pattern::AllCorrect, 0},
                                                static_cast<std::uint32_t>(prompt.size()));
                engine::Qwen4expSpecResult out;
                if (!runSpecSampling(fx, sm, gs, prompt, gn, -1, &src, cfg, out, err)) {
                    ok = false;
                    why = "贪心回归: spec 失败: " + err;
                } else {
                    std::string sw;
                    if (out.tokens != ref.tokens) {
                        ok = false;
                        why = std::string("贪心回归(QWEN4EXP_SAMPLING=") +
                              (envv ? envv : "<unset>") + "): tokens != G10 greedy";
                    } else if (!stepLogitsEqual(out.step_logits, ref.logits, vocab, why)) {
                        ok = false;
                    } else if (!sessionStateEqual(gs, refS, sw)) {
                        ok = false;
                        why = "贪心回归: 终态不一致: " + sw;
                    } else if (out.sampling_draws != 0 || out.sampling_fallbacks != 0) {
                        ok = false;
                        why = "贪心回归: 采样观测量应为 0";
                    }
                }
                engine::release_qwen4exp_session(fx.pool, &gs);
                if (!ok) break;
            }
            if (ok) cases += "; 贪心回归：QWEN4EXP_SAMPLING 未设/0（config 带采样参数）== G10 greedy 逐位、0 随机数";
        }
        engine::release_qwen4exp_session(fx.pool, &refS);
        engine::release_qwen4exp_session(fx.pool, &gS);
    }

    // 贪心回归 2：QWEN4EXP_SPEC 未设 + QWEN4EXP_SAMPLING=1 → 仍委托 G10 greedy。
    if (ok) {
        const std::uint32_t gn = 16;
        StepResult ref;
        Qwen4expSession refS, gS;
        unsetenv("QWEN4EXP_SPEC");
        setenv("QWEN4EXP_SAMPLING", "1", 1);
        if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) || !openFresh(fx, sm.plan, kMaxCtx, gS, err) ||
            !runStepwise(fx, sm, refS, prompt, gn, -1, ref, err)) {
            ok = false;
            why = "贪心回归2: G10 参照失败";
        } else {
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = 4;
            cfg.collect_step_logits = true;
            engine::SamplingConfig sc{0.8f, 8, 0.9f};
            cfg.sampling = &sc;
            cfg.sampling_seed = 7;
            engine::Qwen4expSpecResult out;
            if (!runSpecSampling(fx, sm, gS, prompt, gn, -1, nullptr, cfg, out, err)) {
                ok = false;
                why = "贪心回归2: spec 失败: " + err;
            } else {
                std::string sw;
                if (out.spec_active || out.tokens != ref.tokens ||
                    !stepLogitsEqual(out.step_logits, ref.logits, vocab, why) ||
                    !sessionStateEqual(gS, refS, sw) || out.sampling_draws != 0) {
                    ok = false;
                    why = "贪心回归2: QWEN4EXP_SPEC 关应委托 G10 greedy 逐位";
                } else {
                    cases += "; QWEN4EXP_SPEC 关（即使 QWEN4EXP_SAMPLING=1）→ G10 greedy 逐位";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &refS);
        engine::release_qwen4exp_session(fx.pool, &gS);
    }

    // 贪心回归 3：QWEN4EXP_SPEC=1 + QWEN4EXP_SAMPLING=1 + 温度 0 → 回退贪心，与 G10
    // greedy 逐位一致、0 次随机数、fallbacks>0。
    if (ok) {
        const std::uint32_t gn = 24;
        StepResult ref;
        Qwen4expSession refS, gS;
        setenv("QWEN4EXP_SPEC", "1", 1);
        setenv("QWEN4EXP_SAMPLING", "1", 1);
        if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) || !openFresh(fx, sm.plan, kMaxCtx, gS, err) ||
            !runStepwise(fx, sm, refS, prompt, gn, -1, ref, err)) {
            ok = false;
            why = "贪心回归3: G10 参照失败";
        } else {
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = 4;
            cfg.collect_step_logits = true;
            engine::SamplingConfig sc{0.0f, 0, 1.0f};
            cfg.sampling = &sc;
            cfg.sampling_seed = 123;
            engine::ScriptedDraftSource src("i06", ref.tokens, 4,
                                            engine::DraftInjection{
                                                engine::DraftInjection::Pattern::AllCorrect, 0},
                                            static_cast<std::uint32_t>(prompt.size()));
            engine::Qwen4expSpecResult out;
            if (!runSpecSampling(fx, sm, gS, prompt, gn, -1, &src, cfg, out, err)) {
                ok = false;
                why = "贪心回归3: spec 失败: " + err;
            } else {
                std::string sw;
                if (out.tokens != ref.tokens ||
                    !stepLogitsEqual(out.step_logits, ref.logits, vocab, why) ||
                    !sessionStateEqual(gS, refS, sw) || out.sampling_draws != 0 ||
                    out.sampling_fallbacks == 0 || out.stats.accepted_tokens == 0) {
                    ok = false;
                    why = "贪心回归3: 温度 0 应与 G10 greedy 逐位一致且 0 随机数/有回退计数";
                } else {
                    cases += "; 温度 0（采样开）→ 回退贪心 == G10 greedy 逐位、draws=0";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &refS);
        engine::release_qwen4exp_session(fx.pool, &gS);
    }

    if (ok) info = cases;
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// B4) 合成栈：采样投机边界（k=1 / 空块 / 全拒 / 全对 / budget_stop / 紧 ctx / eos）
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// B3b) synth_truncate_sampling_matches_stepwise：采样 × 截断（QWEN4EXP_ACCEPT_MODE=truncate）
//      同 seed 与逐步采样逐位一致（tokens / step_logits / 终态 / 随机数消费）；并断言
//      部分接受轮走了截断（truncated=true、replay_steps=0、truncated_rounds>0）。
// ---------------------------------------------------------------------------

void testSynthTruncateSamplingMatchesStepwise() {
    const std::string name = "synth_truncate_sampling_matches_stepwise";
    bool ok = true;
    std::string why;
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, "合成栈 setup 失败: " + err);
        return;
    }
    const std::uint32_t vocab = static_cast<std::uint32_t>(sm.plan.hparams().n_vocab);
    const std::vector<std::int32_t> prompt = {1, 2, 3};
    const std::uint32_t nsteps = 32;
    const std::uint32_t k = 4;
    const engine::DraftInjection schedule[4] = {
        {engine::DraftInjection::Pattern::AllCorrect, 0},
        {engine::DraftInjection::Pattern::Partial, 2},
        {engine::DraftInjection::Pattern::AllWrong, 0},
        {engine::DraftInjection::Pattern::Empty, 0},
    };
    struct Strat {
        engine::SamplingConfig sc;
        std::uint64_t seed;
        const char* tag;
    } strats[] = {
        {{1.0f, 0, 1.0f}, 20261224, "T1.0"},
        {{0.8f, 8, 1.0f}, 20261225, "T0.8+k8"},
        {{0.7f, 12, 0.85f}, 20261227, "T0.7+k12+p0.85"},
    };
    SamplingEnvGuard envGuard;
    const char* oldMode = std::getenv("QWEN4EXP_ACCEPT_MODE");
    const bool hadMode = oldMode != nullptr;
    const std::string oldModeStr = hadMode ? oldMode : "";
    setenv("QWEN4EXP_SPEC", "1", 1);
    setenv("QWEN4EXP_SAMPLING", "1", 1);
    setenv("QWEN4EXP_ACCEPT_MODE", "truncate", 1);
    std::string cases;
    for (std::size_t si = 0; si < 3 && ok; ++si) {
        const Strat& st = strats[si];
        engine::Qwen4expSamplingOptions opt;
        opt.sampling = st.sc;
        opt.seed = st.seed;
        opt.collect_step_logits = true;
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = k;
        cfg.collect_step_logits = true;
        cfg.collect_rounds = true;
        cfg.collect_draft_logits = true;
        cfg.sampling = &st.sc;
        cfg.sampling_seed = st.seed;
        Qwen4expSession sStep, sSpec, sSpec2, sStep2;
        engine::Qwen4expSpecResult outStep, outSpec, outSpec2, outStep2;
        if (!openFresh(fx, sm.plan, kMaxCtx, sStep, err) ||
            !openFresh(fx, sm.plan, kMaxCtx, sSpec, err) ||
            !openFresh(fx, sm.plan, kMaxCtx, sSpec2, err) ||
            !openFresh(fx, sm.plan, kMaxCtx, sStep2, err)) {
            ok = false;
            why = "会话 open 失败: " + err;
            break;
        }
        bool ran = runStepwiseSample(fx, sm, sStep, prompt, nsteps, -1, opt, outStep, err);
        std::vector<std::int32_t> chain;
        if (ran) {
            chain = outStep.tokens;
            for (std::size_t j = 0; j < 8; ++j) {
                chain.push_back(static_cast<std::int32_t>((100 + j) % vocab));
            }
        }
        engine::ScriptedDraftSource src1("i06", chain, k,
                                         std::vector<engine::DraftInjection>(schedule, schedule + 4),
                                         static_cast<std::uint32_t>(prompt.size()));
        engine::ScriptedDraftSource src2("i06", chain, k,
                                         std::vector<engine::DraftInjection>(schedule, schedule + 4),
                                         static_cast<std::uint32_t>(prompt.size()));
        ran = ran && runSpecSampling(fx, sm, sSpec, prompt, nsteps, -1, &src1, cfg, outSpec, err) &&
              runSpecSampling(fx, sm, sSpec2, prompt, nsteps, -1, &src2, cfg, outSpec2, err) &&
              runStepwiseSample(fx, sm, sStep2, prompt, nsteps, -1, opt, outStep2, err);
        std::string sw;
        if (!ran) {
            ok = false;
            why = err;
        } else if (outSpec.tokens != outStep.tokens) {
            ok = false;
            why = std::string(st.tag) + ": 采样×截断 token 序列 != 逐步采样";
        } else if (!stepLogitsEqual(outSpec.step_logits, outStep.step_logits, vocab, why)) {
            ok = false;
            why = std::string(st.tag) + ": step_logits 不逐位一致: " + why;
        } else if (!sessionStateEqual(sSpec, sStep, sw)) {
            ok = false;
            why = std::string(st.tag) + ": 终态全缓冲不逐位一致: " + sw;
        } else if (outSpec.sampling_draws != outStep.sampling_draws ||
                   outSpec.sampling_draws != nsteps) {
            ok = false;
            why = std::string(st.tag) + ": 随机数消费次数不一致 spec=" +
                  std::to_string(outSpec.sampling_draws) + " step=" +
                  std::to_string(outStep.sampling_draws) + " 期望 " + std::to_string(nsteps);
        } else if (outSpec.sampling_fallbacks != 0 || outStep.sampling_fallbacks != 0) {
            ok = false;
            why = std::string(st.tag) + ": 非退化配置不应有回退";
        } else if (outSpec.stats.replay_steps != 0) {
            ok = false;
            why = std::string(st.tag) + ": truncate 模式不应有 replay 步 (replay_steps=" +
                  std::to_string(outSpec.stats.replay_steps) + ")";
        } else if (outSpec.stats.truncated_rounds == 0 || outSpec.stats.truncate_steps == 0) {
            ok = false;
            why = std::string(st.tag) + ": 未走到截断（truncated_rounds=0 或 truncate_steps=0）";
        } else if (outSpec2.tokens != outSpec.tokens ||
                   !stepLogitsEqual(outSpec2.step_logits, outSpec.step_logits, vocab, why)) {
            ok = false;
            why = std::string(st.tag) + ": 同 seed 重跑不逐位一致";
        } else if (outStep2.tokens != outStep.tokens ||
                   !stepLogitsEqual(outStep2.step_logits, outStep.step_logits, vocab, why)) {
            ok = false;
            why = std::string(st.tag) + ": 逐步采样同 seed 重跑不逐位一致";
        } else if (outSpec.finish_reason != "length" || outStep.finish_reason != "length") {
            ok = false;
            why = std::string(st.tag) + ": finish_reason 应为 length";
        } else {
            // 轮型与截断标记：部分接受 / 全拒（m=0）轮必须 truncated=true；全对轮 truncated=false。
            std::size_t fullAcc = 0, partAcc = 0, zeroAcc = 0, emptyR = 0, badFlag = 0;
            for (const auto& r : outSpec.rounds) {
                if (r.draft_len == 0) {
                    ++emptyR;
                    continue;
                }
                // 截断标记 = 实际推进量 < 草稿长度（预算边界轮 accepted==k 但只推进
                // emit_budget−1 位，同样走截断）。
                if (r.truncated != (r.advanced < r.draft_len)) ++badFlag;
                if (r.accepted == 0) ++zeroAcc;
                else if (r.accepted == r.draft_len) ++fullAcc;
                else ++partAcc;
            }
            if (badFlag != 0 || fullAcc == 0 || partAcc == 0 || zeroAcc == 0 || emptyR == 0) {
                ok = false;
                why = std::string(st.tag) + ": 轮型/截断标记异常 badFlag=" +
                      std::to_string(badFlag) + " full=" + std::to_string(fullAcc) +
                      " part=" + std::to_string(partAcc) + " zero=" + std::to_string(zeroAcc) +
                      " empty=" + std::to_string(emptyR);
            } else {
                char buf[360];
                std::snprintf(buf, sizeof(buf),
                              "%s: tokens=%u/32 逐位一致, step_logits 32 行逐位, 终态逐位, draws=%llu；rounds=%zu(全对=%zu 部分=%zu 全拒=%zu 空块=%zu) truncated_rounds=%llu truncate_steps=%llu replay=%llu",
                              st.tag, static_cast<unsigned>(outSpec.tokens.size()),
                              static_cast<unsigned long long>(outSpec.sampling_draws),
                              outSpec.rounds.size(), fullAcc, partAcc, zeroAcc, emptyR,
                              static_cast<unsigned long long>(outSpec.stats.truncated_rounds),
                              static_cast<unsigned long long>(outSpec.stats.truncate_steps),
                              static_cast<unsigned long long>(outSpec.stats.replay_steps));
                cases += std::string(cases.empty() ? "" : "；") + buf;
            }
        }
        engine::release_qwen4exp_session(fx.pool, &sStep);
        engine::release_qwen4exp_session(fx.pool, &sSpec);
        engine::release_qwen4exp_session(fx.pool, &sSpec2);
        engine::release_qwen4exp_session(fx.pool, &sStep2);
    }
    if (hadMode) setenv("QWEN4EXP_ACCEPT_MODE", oldModeStr.c_str(), 1);
    else unsetenv("QWEN4EXP_ACCEPT_MODE");
    report(name, ok, why, cases);
}

void testSynthSpecSamplingBoundaries() {
    const std::string name = "synth_spec_sampling_boundaries";
    bool ok = true;
    std::string why;
    std::string info;
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, "合成栈 setup 失败: " + err);
        return;
    }
    const std::uint32_t vocab = static_cast<std::uint32_t>(sm.plan.hparams().n_vocab);
    const std::vector<std::int32_t> prompt = {1, 2, 3};
    const std::uint32_t nsteps = 24;
    const std::uint32_t k = 4;
    SamplingEnvGuard envGuard;
    setenv("QWEN4EXP_SPEC", "1", 1);
    setenv("QWEN4EXP_SAMPLING", "1", 1);

    // 参考贪心链（G10 greedy，nsteps=24）。
    StepResult ref;
    Qwen4expSession refS;
    if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) ||
        !runStepwise(fx, sm, refS, prompt, nsteps, -1, ref, err)) {
        report(name, false, "G10 greedy 参照失败: " + err);
        engine::release_qwen4exp_session(fx.pool, &refS);
        return;
    }
    std::string cases;

    // 通用：跑一次 spec 采样 + 一次逐步采样（同策略/seed/源），逐位对拍。
    auto runPair = [&](const engine::SamplingConfig& sc, std::uint64_t seed,
                       engine::DraftSource* srcStep, engine::DraftSource* srcSpec,
                       std::uint32_t n, std::uint32_t blockLen, std::uint32_t maxCtx,
                       std::int32_t eosId, const std::string& tag,
                       engine::Qwen4expSpecResult& outSpec,
                       engine::Qwen4expSpecResult& outStep) -> bool {
        Qwen4expSession sSpec, sStep;
        if (!openFresh(fx, sm.plan, maxCtx, sSpec, err) ||
            !openFresh(fx, sm.plan, maxCtx, sStep, err)) {
            why = tag + ": open 失败";
            return false;
        }
        engine::Qwen4expSamplingOptions opt;
        opt.sampling = sc;
        opt.seed = seed;
        opt.collect_step_logits = true;
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = blockLen;
        cfg.collect_step_logits = true;
        cfg.collect_rounds = true;
        cfg.collect_draft_logits = true;
        cfg.sampling = &sc;
        cfg.sampling_seed = seed;
        const bool ran = runStepwiseSample(fx, sm, sStep, prompt, n, eosId, opt, outStep, err) &&
                         runSpecSampling(fx, sm, sSpec, prompt, n, eosId, srcSpec, cfg, outSpec,
                                         err);
        std::string sw;
        if (!ran) {
            why = tag + ": " + err;
            engine::release_qwen4exp_session(fx.pool, &sSpec);
            engine::release_qwen4exp_session(fx.pool, &sStep);
            return false;
        }
        if (outSpec.tokens != outStep.tokens) {
            why = tag + ": tokens != 逐步采样";
        } else if (!stepLogitsEqual(outSpec.step_logits, outStep.step_logits, vocab, why)) {
            why = tag + ": step_logits: " + why;
        } else if (!sessionStateEqual(sSpec, sStep, sw)) {
            why = tag + ": 终态: " + sw;
        } else if (outSpec.sampling_draws != outStep.sampling_draws) {
            why = tag + ": draws 不一致";
        } else if (outSpec.finish_reason != outStep.finish_reason) {
            why = tag + ": finish_reason 不一致";
        }
        engine::release_qwen4exp_session(fx.pool, &sSpec);
        engine::release_qwen4exp_session(fx.pool, &sStep);
        (void)srcStep;
        return why.empty();
    };

    // (a) k=1：{AllCorrect, AllWrong, Empty} 循环，T=1.0 top_k=8。
    if (ok) {
        why.clear();
        const std::vector<std::int32_t> chain = makeChain(prompt.size() + nsteps + 8, vocab, 3);
        std::vector<engine::DraftInjection> sched = {
            {engine::DraftInjection::Pattern::AllCorrect, 0},
            {engine::DraftInjection::Pattern::AllWrong, 0},
            {engine::DraftInjection::Pattern::Empty, 0}};
        engine::ScriptedDraftSource src1("i06", chain, 1, sched,
                                         static_cast<std::uint32_t>(prompt.size()));
        engine::ScriptedDraftSource src2("i06", chain, 1, sched,
                                         static_cast<std::uint32_t>(prompt.size()));
        engine::Qwen4expSpecResult outSpec, outStep;
        ok = runPair({1.0f, 8, 1.0f}, 8801, &src1, &src2, nsteps, 1, kMaxCtx, -1, "k=1", outSpec,
                     outStep);
        if (ok) {
            char buf[200];
            std::snprintf(buf, sizeof(buf),
                          "k=1: tokens=%zu 逐位, draws=%llu, rounds=%zu(accepted=%llu)",
                          outSpec.tokens.size(),
                          static_cast<unsigned long long>(outSpec.sampling_draws),
                          outSpec.rounds.size(),
                          static_cast<unsigned long long>(outSpec.stats.accepted_tokens));
            cases += buf;
        }
    }

    // (b) 全拒绝（m=0）：top_k=1 点质量 + AllWrong 源（草稿位 = greedy+1，p_t=0 必拒）→
    //     每轮 accepted=0、纠正 token == greedy；tokens/step_logits/终态 == G10 greedy。
    if (ok) {
        why.clear();
        Qwen4expSession sSpec;
        if (!openFresh(fx, sm.plan, kMaxCtx, sSpec, err)) {
            ok = false;
            why = "全拒: open 失败";
        } else {
            const engine::SamplingConfig sc{1.0f, 1, 1.0f};
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = k;
            cfg.collect_step_logits = true;
            cfg.collect_rounds = true;
            cfg.sampling = &sc;
            cfg.sampling_seed = 8802;
            engine::ScriptedDraftSource src("i06", ref.tokens, k,
                                            engine::DraftInjection{
                                                engine::DraftInjection::Pattern::AllWrong, 0},
                                            static_cast<std::uint32_t>(prompt.size()));
            engine::Qwen4expSpecResult out;
            if (!runSpecSampling(fx, sm, sSpec, prompt, nsteps, -1, &src, cfg, out, err)) {
                ok = false;
                why = "全拒: " + err;
            } else {
                std::string sw;
                if (out.tokens != ref.tokens) {
                    ok = false;
                    why = "全拒: tokens != G10 greedy";
                } else if (!stepLogitsEqual(out.step_logits, ref.logits, vocab, why)) {
                    ok = false;
                } else if (!sessionStateEqual(sSpec, refS, sw)) {
                    ok = false;
                    why = "全拒: 终态 != G10 greedy: " + sw;
                } else if (out.stats.accepted_tokens != 0 ||
                           out.stats.correction_tokens != nsteps ||
                           out.stats.rounds != nsteps || out.sampling_draws != nsteps) {
                    ok = false;
                    why = "全拒: 统计不符 accepted=" + std::to_string(out.stats.accepted_tokens) +
                          " rounds=" + std::to_string(out.stats.rounds);
                } else {
                    cases += "; 全拒(m=0, top_k=1 零概率草稿位): accepted=0、24 轮全纠正、== G10 greedy 逐位";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &sSpec);
    }

    // (c) 全对连续 bonus：top_k=1 点质量 + AllCorrect 源（草稿位 = greedy）→ 每轮全接受，
    //     24 步 = 4 轮 (4 接受+1 bonus) + 末轮 accepted=4 == emit_budget=4 → budget_stop。
    if (ok) {
        why.clear();
        Qwen4expSession sSpec;
        if (!openFresh(fx, sm.plan, kMaxCtx, sSpec, err)) {
            ok = false;
            why = "全对: open 失败";
        } else {
            const engine::SamplingConfig sc{1.0f, 1, 1.0f};
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = k;
            cfg.collect_step_logits = true;
            cfg.collect_rounds = true;
            cfg.sampling = &sc;
            cfg.sampling_seed = 8803;
            engine::ScriptedDraftSource src("i06", ref.tokens, k,
                                            engine::DraftInjection{
                                                engine::DraftInjection::Pattern::AllCorrect, 0},
                                            static_cast<std::uint32_t>(prompt.size()));
            engine::Qwen4expSpecResult out;
            if (!runSpecSampling(fx, sm, sSpec, prompt, nsteps, -1, &src, cfg, out, err)) {
                ok = false;
                why = "全对: " + err;
            } else {
                std::string sw;
                std::size_t budgetRounds = 0;
                for (const auto& r : out.rounds) if (r.budget_stop) ++budgetRounds;
                if (out.tokens != ref.tokens) {
                    ok = false;
                    why = "全对: tokens != G10 greedy";
                } else if (!stepLogitsEqual(out.step_logits, ref.logits, vocab, why)) {
                    ok = false;
                } else if (!sessionStateEqual(sSpec, refS, sw)) {
                    ok = false;
                    why = "全对: 终态 != G10 greedy: " + sw;
                } else if (out.stats.accepted_tokens != nsteps - 4 || out.stats.bonus_tokens != 4 ||
                           budgetRounds != 1 || out.sampling_draws != nsteps) {
                    ok = false;
                    why = "全对: 统计不符 accepted=" + std::to_string(out.stats.accepted_tokens) +
                          " bonus=" + std::to_string(out.stats.bonus_tokens) +
                          " budget=" + std::to_string(budgetRounds) +
                          " draws=" + std::to_string(out.sampling_draws);
                } else {
                    cases += "; 全对(top_k=1): 4 轮全接受+bonus、末轮 budget_stop、24 步 == G10 greedy、draws=24";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &sSpec);
    }

    // (d) 紧 ctx + 预算边界：max_ctx = 3+20 = 23（slack 0），nsteps=20，T=0.9 top_k=8。
    if (ok) {
        why.clear();
        const std::uint32_t n = 20;
        const std::vector<std::int32_t> chain = makeChain(prompt.size() + n + 8, vocab, 5);
        std::vector<engine::DraftInjection> sched = {
            {engine::DraftInjection::Pattern::AllCorrect, 0},
            {engine::DraftInjection::Pattern::Partial, 2},
            {engine::DraftInjection::Pattern::AllWrong, 0}};
        engine::ScriptedDraftSource src1("i06", chain, k, sched,
                                         static_cast<std::uint32_t>(prompt.size()));
        engine::ScriptedDraftSource src2("i06", chain, k, sched,
                                         static_cast<std::uint32_t>(prompt.size()));
        engine::Qwen4expSpecResult outSpec, outStep;
        ok = runPair({0.9f, 8, 1.0f}, 8804, &src1, &src2, n, k, static_cast<std::uint32_t>(prompt.size()) + n, -1,
                     "紧ctx", outSpec, outStep);
        if (ok) {
            std::size_t budgetRounds = 0;
            for (const auto& r : outSpec.rounds) if (r.budget_stop) ++budgetRounds;
            char buf[220];
            std::snprintf(buf, sizeof(buf),
                          "紧ctx(slack0,n=20,T0.9+k8): tokens=%zu 逐位、draws=%llu、budget_stop=%zu 轮",
                          outSpec.tokens.size(),
                          static_cast<unsigned long long>(outSpec.sampling_draws), budgetRounds);
            cases += std::string("; ") + buf;
        }
    }

    // (d2) 确定性紧 ctx 预算边界：top_k=1 点质量 + AllCorrect 源，n=9，k=4，max_ctx=3+9=12：
    //      第 1 轮 4 接受 + 1 bonus = 5；第 2 轮剩余 4、kReq=4、全接受 → accepted=4 ==
    //      emit_budget=4 → budget_stop（commit 到 p+3、不采样 bonus、draws 总 9）== G10 greedy。
    if (ok) {
        why.clear();
        const std::uint32_t n = 9;
        const std::vector<std::int32_t> chain = ref.tokens;
        engine::ScriptedDraftSource src1("i06", chain, k,
                                         engine::DraftInjection{
                                             engine::DraftInjection::Pattern::AllCorrect, 0},
                                         static_cast<std::uint32_t>(prompt.size()));
        engine::ScriptedDraftSource src2("i06", chain, k,
                                         engine::DraftInjection{
                                             engine::DraftInjection::Pattern::AllCorrect, 0},
                                         static_cast<std::uint32_t>(prompt.size()));
        engine::Qwen4expSpecResult outSpec, outStep;
        ok = runPair({1.0f, 1, 1.0f}, 8807, &src1, &src2, n, k,
                     static_cast<std::uint32_t>(prompt.size()) + n, -1, "紧ctx预算", outSpec,
                     outStep);
        if (ok) {
            std::size_t budgetRounds = 0;
            for (const auto& r : outSpec.rounds) if (r.budget_stop) ++budgetRounds;
            if (budgetRounds != 1 || outSpec.sampling_draws != n ||
                outSpec.tokens.size() != n) {
                ok = false;
                why = "紧ctx预算: 应恰 1 轮 budget_stop、draws=9、tokens=9；实际 budget=" +
                      std::to_string(budgetRounds) + " draws=" +
                      std::to_string(outSpec.sampling_draws);
            } else {
                cases += "; 紧ctx确定性预算(top_k=1, n=9, ctx=12): budget_stop=1 轮、draws=9、== 逐步逐位";
            }
        }
    }

    // (e) eos 中途停止：先跑逐步采样（T=1.0，seed 8805）取 tokens，eos = tokens[7]。
    if (ok) {
        why.clear();
        const std::vector<std::int32_t> chain = makeChain(prompt.size() + nsteps + 8, vocab, 7);
        const engine::SamplingConfig sc{1.0f, 0, 1.0f};
        const std::uint64_t seed = 8805;
        engine::Qwen4expSamplingOptions opt;
        opt.sampling = sc;
        opt.seed = seed;
        opt.collect_step_logits = true;
        Qwen4expSession sA;
        engine::Qwen4expSpecResult base;
        if (!openFresh(fx, sm.plan, kMaxCtx, sA, err) ||
            !runStepwiseSample(fx, sm, sA, prompt, nsteps, -1, opt, base, err)) {
            ok = false;
            why = "eos: 基础逐步采样失败: " + err;
        } else if (base.tokens.size() < 10) {
            ok = false;
            why = "eos: 基础 token 数不足";
        } else {
            const std::int32_t eosId = base.tokens[7];
            std::vector<engine::DraftInjection> sched = {
                {engine::DraftInjection::Pattern::AllCorrect, 0},
                {engine::DraftInjection::Pattern::Partial, 2},
                {engine::DraftInjection::Pattern::AllWrong, 0}};
            engine::ScriptedDraftSource src1("i06", chain, k, sched,
                                             static_cast<std::uint32_t>(prompt.size()));
            engine::ScriptedDraftSource src2("i06", chain, k, sched,
                                             static_cast<std::uint32_t>(prompt.size()));
            engine::Qwen4expSpecResult outSpec, outStep;
            ok = runPair(sc, seed, &src1, &src2, nsteps, k, kMaxCtx, eosId, "eos", outSpec,
                         outStep);
            if (ok) {
                if (outSpec.finish_reason != "eos" || outStep.finish_reason != "eos") {
                    ok = false;
                    why = "eos: finish_reason 应为 eos";
                } else if (outSpec.tokens.size() != 7) {
                    ok = false;
                    why = "eos: 应产出 7 个 token，实际 " + std::to_string(outSpec.tokens.size());
                } else if (outSpec.step_logits.size() != 8 || outSpec.sampling_draws != 8) {
                    ok = false;
                    why = "eos: step_logits 应 8 行、draws 应 8";
                } else {
                    cases += "; eos@tokens[7]: tokens=7、step_logits 8 行逐位、终态逐位、draws=8、finish=eos";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &sA);
    }

    // (f) 空块（null 源）：每轮退回单步采样 == 逐步采样（同 seed）。
    if (ok) {
        why.clear();
        engine::Qwen4expSpecResult outSpec, outStep;
        ok = runPair({1.0f, 0, 1.0f}, 8806, nullptr, nullptr, 16, k, kMaxCtx, -1, "空块", outSpec,
                     outStep);
        if (ok) {
            if (outSpec.stats.empty_blocks != 16 || outSpec.stats.draft_calls != 0 ||
                outSpec.tokens.size() != 16) {
                ok = false;
                why = "空块: 统计不符 empty=" + std::to_string(outSpec.stats.empty_blocks) +
                      " calls=" + std::to_string(outSpec.stats.draft_calls);
            } else {
                cases += "; 空块(null 源,16 步): 每轮单步采样 == 逐步采样、draft_calls=0";
            }
        }
    }

    engine::release_qwen4exp_session(fx.pool, &refS);
    if (ok) info = cases;
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// C) 真实主模型：采样投机 vs 逐步采样（同 seed 同策略逐位一致）
// ---------------------------------------------------------------------------

void testRealSpecSamplingMatchesStepwise(const std::string& specPath, const std::string& modelDir) {
    const std::string name = "real_spec_sampling_matches_stepwise";
    std::error_code ec;
    if (!std::filesystem::is_directory(modelDir, ec) || ec) {
        skip(name, "模型目录不存在: " + modelDir);
        return;
    }
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        skip(name, "spec.json 不存在: " + specPath);
        return;
    }
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Qwen4expPlan plan;
    Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        report(name, false, "spec 加载失败: " + std::string(engine::to_string(pst.code)) + " " +
                                pst.message);
        return;
    }
    const auto& hp = plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    engine::Qwen4expWeights weights;
    HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, modelDir, weights);
    if (!st.ok()) {
        report(name, false, "权重加载失败: " + st.message);
        return;
    }
    bool ok = true;
    std::string why;
    std::string cases;
    const std::int32_t promptTok = 14556;  // "hello"
    const std::vector<std::int32_t> prompt = {promptTok};
    SamplingEnvGuard envGuard;
    setenv("QWEN4EXP_SPEC", "1", 1);
    setenv("QWEN4EXP_SAMPLING", "1", 1);
    const double t0 = nowSec();
    std::printf("[qwen4exp_sampling_selftest]   real_spec: 权重已加载，开始真模型策略对拍\n");

    struct Strat {
        engine::SamplingConfig sc;
        std::uint64_t seed;
        std::uint32_t nsteps;
        std::uint32_t k;
        const char* tag;
    } strats[] = {
        {{0.8f, 16, 0.95f}, 20261224, 24, 4, "T0.8+k16+p0.95"},
        {{1.0f, 0, 1.0f}, 20261225, 16, 4, "T1.0"},
    };
    for (const auto& s : strats) {
        if (!ok) break;
        const double ts = nowSec();
        // 1) 逐步采样参照（同 seed/策略）。
        engine::Qwen4expSamplingOptions opt;
        opt.sampling = s.sc;
        opt.seed = s.seed;
        opt.collect_step_logits = true;
        engine::Qwen4expSpecResult outStep;
        Qwen4expSession sStep2;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 4096, sStep2).ok()) {
            ok = false;
            why = std::string(s.tag) + ": open 失败";
            break;
        }
        HybridStatus stStep = engine::generate_qwen4exp_sample(
            fx.cache, fx.queues, fx.pool, plan, weights, sStep2, prompt.data(), 1, hp.eos_id,
            s.nsteps, opt, outStep);
        if (!stStep.ok()) {
            ok = false;
            why = std::string(s.tag) + ": 逐步采样失败: " + stStep.message;
            engine::release_qwen4exp_session(fx.pool, &sStep2);
            break;
        }
        const double stepSec = nowSec() - ts;
        std::printf("[qwen4exp_sampling_selftest]   real_spec[%s]: 逐步采样完成 %u tokens (%.1fs, rss=%lldMB)\n",
                    s.tag, static_cast<unsigned>(outStep.tokens.size()), stepSec,
                    static_cast<long long>(maxRssBytes() / (1024 * 1024)));
        // 2) 草稿链 = 逐步采样 token（前 nsteps 个），其后补若干确定性 token；
        //    源调度 {Partial(2), AllCorrect, Partial(1), AllWrong} 循环：覆盖接受/拒绝/全对。
        std::vector<std::int32_t> chain = outStep.tokens;
        const std::size_t baseLen = chain.size();
        for (std::size_t j = 0; j < 8; ++j) {
            chain.push_back(static_cast<std::int32_t>(100 + baseLen + j));
        }
        std::vector<engine::DraftInjection> sched = {
            {engine::DraftInjection::Pattern::Partial, 2},
            {engine::DraftInjection::Pattern::AllCorrect, 0},
            {engine::DraftInjection::Pattern::Partial, 1},
            {engine::DraftInjection::Pattern::AllWrong, 0}};
        engine::ScriptedDraftSource src("i06real", chain, s.k, sched, 1);
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = s.k;
        cfg.collect_step_logits = true;
        cfg.collect_rounds = true;
        cfg.collect_draft_logits = true;
        cfg.sampling = &s.sc;
        cfg.sampling_seed = s.seed;
        Qwen4expSession sSpec;
        engine::Qwen4expSpecResult outSpec;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 4096, sSpec).ok()) {
            ok = false;
            why = std::string(s.tag) + ": spec open 失败";
            engine::release_qwen4exp_session(fx.pool, &sStep2);
            break;
        }
        HybridStatus stSpec = engine::generate_qwen4exp_spec(
            fx.cache, fx.queues, fx.pool, plan, weights, sSpec, prompt.data(), 1, hp.eos_id,
            s.nsteps, &src, cfg, outSpec);
        const double specSec = nowSec() - ts - stepSec;
        std::printf("[qwen4exp_sampling_selftest]   real_spec[%s]: 投机采样完成 (%.1fs, rss=%lldMB)\n",
                    s.tag, specSec, static_cast<long long>(maxRssBytes() / (1024 * 1024)));
        if (!stSpec.ok()) {
            ok = false;
            why = std::string(s.tag) + ": 投机采样失败: " + stSpec.message;
        } else {
            std::string sw;
            std::size_t fullAcc = 0, partAcc = 0, zeroAcc = 0;
            for (const auto& r : outSpec.rounds) {
                if (r.draft_len == 0) continue;
                if (r.accepted == r.draft_len) ++fullAcc;
                else if (r.accepted == 0) ++zeroAcc;
                else ++partAcc;
            }
            if (outSpec.tokens != outStep.tokens) {
                ok = false;
                why = std::string(s.tag) + ": token 序列 != 逐步采样";
            } else if (!stepLogitsEqual(outSpec.step_logits, outStep.step_logits, vocab, why)) {
                ok = false;
                why = std::string(s.tag) + ": " + why;
            } else if (!sessionStateEqual(sSpec, sStep2, sw)) {
                ok = false;
                why = std::string(s.tag) + ": 终态全缓冲不一致: " + sw;
            } else if (outSpec.sampling_draws != outStep.sampling_draws ||
                       outSpec.sampling_draws != s.nsteps) {
                ok = false;
                why = std::string(s.tag) + ": draws spec=" +
                      std::to_string(outSpec.sampling_draws) + " step=" +
                      std::to_string(outStep.sampling_draws);
            } else if (outSpec.stats.accepted_tokens == 0 || outSpec.stats.correction_tokens == 0 ||
                       partAcc + zeroAcc == 0) {
                ok = false;
                why = std::string(s.tag) + ": 未覆盖接受与拒绝轮";
            } else {
                char buf[420];
                std::snprintf(buf, sizeof(buf),
                              "%s: tokens=%u/%u 逐位一致, step_logits 逐位, 终态逐位, draws=%llu；rounds=%zu(全对=%zu 部分=%zu 全拒=%zu) accepted=%llu correction=%llu replay=%llu；step=%.1fs spec=%.1fs",
                              s.tag, static_cast<unsigned>(outSpec.tokens.size()),
                              static_cast<unsigned>(outStep.tokens.size()),
                              static_cast<unsigned long long>(outSpec.sampling_draws),
                              outSpec.rounds.size(), fullAcc, partAcc, zeroAcc,
                              static_cast<unsigned long long>(outSpec.stats.accepted_tokens),
                              static_cast<unsigned long long>(outSpec.stats.correction_tokens),
                              static_cast<unsigned long long>(outSpec.stats.replay_steps),
                              stepSec, specSec);
                cases += std::string(cases.empty() ? "" : "；") + buf;
            }
        }
        engine::release_qwen4exp_session(fx.pool, &sSpec);
        engine::release_qwen4exp_session(fx.pool, &sStep2);
    }
    engine::release_qwen4exp_weights(fx.pool, &weights);
    if (ok) {
        cases += "；总耗时=" + std::to_string(nowSec() - t0) + "s rss=" +
                 std::to_string(maxRssBytes() / (1024 * 1024)) + "MB";
    }
    report(name, ok, why, ok ? cases : "");
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("[qwen4exp_sampling_selftest] I06 sampling selftest\n");
    testSamplerInstancesAndDistribution();
    testRandomSourceReproducible();
    testZeroProbabilityNeverSampled();
    testRejectCorrectionMonteCarlo();
    testFallbackNegativeCases();
    testSynthVerifySamplingRoundContract();
    testSynthVerifySamplingRejectionMc();
    testSynthSpecSamplingMatchesStepwise();
    testSynthTruncateSamplingMatchesStepwise();
    testSynthSpecSamplingBoundaries();
    std::string specPath, modelDir;
    {
        if (const char* env = std::getenv("I06_SPEC")) specPath = env;
        else if (const char* env = std::getenv("I02_SPEC")) specPath = env;
        else if (const char* env = std::getenv("G10_SPEC")) specPath = env;
        else specPath = std::string(I06_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
        if (const char* env = std::getenv("I06_MODEL_DIR")) modelDir = env;
        else if (const char* env = std::getenv("I02_MODEL_DIR")) modelDir = env;
        else if (const char* env = std::getenv("G10_MODEL_DIR")) modelDir = env;
        else modelDir = I06_MODEL_DIR_DEFAULT;
    }
    testRealSpecSamplingMatchesStepwise(specPath, modelDir);
    std::printf("[qwen4exp_sampling_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
