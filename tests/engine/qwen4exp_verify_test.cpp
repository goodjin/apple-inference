// tests/engine/qwen4exp_verify_test.cpp —— I02 verifier 自测（qwen4exp_verify_selftest）。
//
// 权威设计：docs/engine/design/I-engine.md v1 §2.1（verify_draft 契约）、§2.3
// （失败与边界）、§2.4（commit 滚动重放推进）、§3.0（DraftSource 共享接口）、
// §5.1/§5.2（贪心硬门与 I02 行）。任务卡：docs/engine/tasks/I.md I02
// 「实现因果块验证与首个不匹配纠正，先做贪心」（验收：候选全错、部分正确、
// 全对与逐步生成相同）。
//
// 覆盖：
//   A. 离线/合成栈（cfg3 合成小模型：SSM/PLE/ATTN 三层，不依赖真模型权重）：
//      - scripted_source_contract：ScriptedDraftSource 四种注入模式/近尾截断/链用尽/
//        起始位置前/calls 计数（实现共享头 engine/qwen4exp_draft.hpp 的 DraftSource）；
//      - synth_three_modes_consistency：24 步 × 全错 m=0 / 部分 m=1,2,3 / 全对 m=k，
//        投机推进 == 逐步推进（token、step_logits 逐位、终态全缓冲逐位）+ 每轮
//        first_mismatch/accepted/replayed/纠正 token 观测量；
//      - synth_verify_round_contract：verify_draft 单轮（全对 m=4 / 部分 m=2 / 全错
//        m=0 的 bonus token 与 logits == 逐步下一步；非法 id 截断；空块）；拒收路径
//        （k>8、超 max_ctx、checkpoint 位置不符、活动分支）；
//      - synth_k_batch_vs_stepwise：k=2..8 的 T=k 批量 append vs k 次 T=1 append
//        （逐行 logits/argmax + 续 1 token + 全状态）；
//      - synth_hard_gate_128：合成栈 128 步硬门（全错/部分/全对/混合调度，token +
//        128 行 logits + 终态全缓冲逐位一致）；
//      - spec_switch_and_fallback：QWEN4EXP_SPEC 关态（unset/"0"）== G10 路径且草稿源
//        零调用；开态 null 源/空块每轮退回单步 == G10；全对/全错源 tokens+逐位 logits
//        == G10；eos 停止同口径；
//      - spec_boundary_k1_and_txn_timing：k=1 退化单步；验证窗口内 fork/commit 被拒
//        （I01 契约，先 accept/discard）；accept 后 fork/commit(p+2)；discard 后状态
//        == 分支点（全缓冲逐位）；
//      - synth_budget_max_ctx_boundary（找茬 B1/B2）：max_tokens 逼近 max_ctx（slack
//        0/1/2/3、k=2/4/8、预算边界 budget_stop、ctx 满空块单步、超容量拒收）投机 ==
//        G10 逐步（tokens + step_logits 逐位 + 终态全缓冲含 tokens_seen 末位）；
//      - synth_all_correct_bonus_chain（找茬 N4）：全对源连续 bonus 链独立长跑（40 步，
//        k=4；紧 ctx budget 变体；k=8 38 步）== G10/逐步；
//      - synth_eos_mid_draft_truncation（找茬 N3）：eos 出现在草稿匹配中途 → 中途截断
//        → 重放末步 argmax 仍为 eos → 二次停止，== G10。
//   B. 真实主模型（模型 / spec 缺失即 SKIP 门控）：
//      - real_k_batch_vs_stepwise：k=6/7/8（T=k 批量 vs k 次 T=1，argmax 硬门；
//        逐位/状态记观测量；k 上限降级条款依据之一）；
//      - real_all_correct_bonus_chain：真模型全对源连续 bonus 链独立长跑 38 步
//        （k=4，max_ctx=40 紧上下文：7 轮连续 bonus + 末轮 budget_stop）vs G10 直接 greedy；
//      - real_128_step_hard_gate：真模型 128 步硬门——确定性测试源（混合全对/部分/
//        全错注入）驱动的投机循环 vs G10 直接 greedy：token 序列 128/128 逐 id 一致、
//        step_logits 128 行逐位一致、终态全缓冲逐位一致，每轮纠正/bonus token == G10
//        下一步。
//
// 功能卡不做计时结论：用例只断言正确性与逐位一致性，打印的耗时/RSS 仅为观测量。
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp_verify.hpp"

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
        std::printf("[qwen4exp_verify_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_verify_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_verify_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_verify_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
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

void setSpecEnv(const char* value) {
    if (value == nullptr) {
        unsetenv("QWEN4EXP_SPEC");
    } else {
        setenv("QWEN4EXP_SPEC", value, 1);
    }
}

struct SpecEnvGuard {
    bool had = false;
    std::string old;
    SpecEnvGuard() {
        const char* v = std::getenv("QWEN4EXP_SPEC");
        if (v != nullptr) {
            had = true;
            old = v;
        }
    }
    ~SpecEnvGuard() {
        if (had) {
            setenv("QWEN4EXP_SPEC", old.c_str(), 1);
        } else {
            unsetenv("QWEN4EXP_SPEC");
        }
    }
};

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

// 语义状态比较（批量 append 口径）：KV/indexer 全缓冲逐位；SSM/conv/PLE 历史按各自
// cur 指针比较「活跃缓冲」逐位 + position/tokens_seen。注意：T=k 批量 append 的 conv/PLE
// 双缓冲 cur 只翻转一次（内核一次处理 T 个 token），k 次 T=1 翻转 k 次——两种表示同一
// 历史内容（验证器走 commit T=1 重放，故投机路径终态与逐步路径 cur 也一致）。
bool sessionStateEqualSemantic(const Qwen4expSession& a, const Qwen4expSession& b,
                               const Qwen4expPlan& plan, std::string& why) {
    if (a.position != b.position) {
        why = "position 不同";
        return false;
    }
    if (a.tokens_seen != b.tokens_seen) {
        why = "tokens_seen 不同";
        return false;
    }
    if (a.txn.mask != 0 || b.txn.mask != 0) {
        why = "存在活动事务分支";
        return false;
    }
    if (a.clear_ranges.size() != b.clear_ranges.size()) {
        why = "clear_ranges 数量不同";
        return false;
    }
    std::size_t r = 0;
    auto cmpFull = [&](const char* tag) -> bool {
        if (r >= a.clear_ranges.size()) {
            why = "布局短于 plan";
            return false;
        }
        const auto& ca = a.clear_ranges[r];
        const auto& cb = b.clear_ranges[r];
        ++r;
        if (ca.bytes != cb.bytes) {
            why = std::string(tag) + " 长度不同";
            return false;
        }
        if (std::memcmp(ca.ptr, cb.ptr, static_cast<std::size_t>(ca.bytes)) != 0) {
            why = std::string(tag) + " 全缓冲不逐位一致";
            return false;
        }
        return true;
    };
    auto cmpActive = [&](bool curA, bool curB, const char* tag) -> bool {
        if (r + 1 >= a.clear_ranges.size()) {
            why = "布局短于 plan";
            return false;
        }
        const auto& aA = a.clear_ranges[r];
        const auto& aB = a.clear_ranges[r + 1];
        const auto& bA = b.clear_ranges[r];
        const auto& bB = b.clear_ranges[r + 1];
        r += 2;
        const auto& actA = curA ? aB : aA;
        const auto& actB = curB ? bB : bA;
        if (actA.bytes != actB.bytes) {
            why = std::string(tag) + " 长度不同";
            return false;
        }
        if (std::memcmp(actA.ptr, actB.ptr, static_cast<std::size_t>(actA.bytes)) != 0) {
            why = std::string(tag) + " 活跃缓冲不逐位一致";
            return false;
        }
        return true;
    };
    for (int il = 0; il < plan.layer_count(); ++il) {
        const auto kind = plan.layer_kind(il);
        const std::size_t li = static_cast<std::size_t>(il);
        if (kind == engine::Qwen4expLayerKind::Attn) {
            if (!cmpFull("kv") || !cmpFull("indexer")) return false;
        } else {
            if (!cmpActive(a.ssm_conv_cur[li] != 0, b.ssm_conv_cur[li] != 0, "conv")) return false;
            if (!cmpActive(a.ssm_state_cur[li] != 0, b.ssm_state_cur[li] != 0, "ssm_state"))
                return false;
            if (kind == engine::Qwen4expLayerKind::Ple) {
                if (!cmpActive(a.ple_hist_cur[li] != 0, b.ple_hist_cur[li] != 0, "ple_hist"))
                    return false;
            }
        }
    }
    if (r != a.clear_ranges.size()) {
        why = "clear_ranges 尾部未消费";
        return false;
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

bool runSpec(Fx& fx, Synth& sm, Qwen4expSession& s, const std::vector<std::int32_t>& prompt,
             std::uint32_t nsteps, std::int32_t eosId, engine::DraftSource* src,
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

std::vector<std::int32_t> wrongOf(const std::vector<std::int32_t>& chain, std::size_t from,
                                  std::size_t count, std::uint32_t vocab) {
    std::vector<std::int32_t> out;
    for (std::size_t j = 0; j < count; ++j) {
        const std::int32_t t = chain[from + j];
        out.push_back(static_cast<std::int32_t>((static_cast<std::int64_t>(t) + 1) %
                                                static_cast<std::int64_t>(vocab)));
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1) ScriptedDraftSource 契约（离线，只需 spec，不需设备）
// ---------------------------------------------------------------------------

void testScriptedSourceContract() {
    const std::string name = "scripted_source_contract";
    SynthCfg c = cfg3();
    Qwen4expPlan plan;
    const Qwen4expPlanStatus ps = Qwen4expPlan::parse(makeSynthSpec(c), plan);
    if (!ps.ok()) {
        report(name, false, "plan parse 失败: " + ps.message);
        return;
    }
    const std::uint32_t vocab = static_cast<std::uint32_t>(plan.hparams().n_vocab);
    const std::vector<std::int32_t> chain = {5, 10, 15, 20, 25, 30, 35, 40};
    const std::vector<std::int32_t> seen(2, 1);  // base_position = 2
    auto makeState = [&](std::uint32_t pos) {
        // PromptState 持 const 引用；tokens_seen.size() 需 == pos。
        static std::vector<std::int32_t> ts;
        ts.assign(pos, 1);
        return engine::PromptState{ts, 0, pos};
    };

    engine::ScriptedDraftSource src(
        "scripted/test", chain, 3,
        std::vector<engine::DraftInjection>{
            {engine::DraftInjection::Pattern::AllCorrect, 0},
            {engine::DraftInjection::Pattern::Partial, 1},
            {engine::DraftInjection::Pattern::AllWrong, 0},
            {engine::DraftInjection::Pattern::Empty, 0}},
        2);
    bool ok = true;
    std::string why;
    if (src.name() != "scripted/test") { ok = false; why = "name"; }
    if (ok && src.max_block() != 3) { ok = false; why = "max_block"; }
    if (ok && !src.available()) { ok = false; why = "available 应 true"; }
    auto checkBlock = [&](const engine::PromptState& st, const std::vector<std::int32_t>& expect,
                          const std::string& tag) {
        const engine::DraftBlock b = src.draft(st, plan);
        if (!ok) return;
        if (b.tokens != expect) { ok = false; why = tag + ": tokens 不符"; return; }
        if (b.block_len != expect.size()) { ok = false; why = tag + ": block_len 不符"; return; }
        if (b.confidence.size() != expect.size()) { ok = false; why = tag + ": confidence 长度不符"; return; }
        if (!expect.empty() && b.source != "scripted/test") { ok = false; why = tag + ": source 不符"; return; }
        if (expect.empty() && (!b.source.empty() || b.block_len != 0)) { ok = false; why = tag + ": 空块应为空 source/block_len=0"; return; }
    };
    // call 0: AllCorrect @ pos2 → chain[0..2] = {5,10,15}
    checkBlock(makeState(2), {5, 10, 15}, "all_correct");
    // call 1: Partial(1) @ pos3 → 10 对，后两位错
    {
        const engine::DraftBlock b = src.draft(makeState(3), plan);
        if (ok && (b.tokens[0] != 10 || b.tokens[1] == 15 || b.tokens[2] == 20)) {
            ok = false;
            why = "partial(1): 第 1 位起应取错";
        }
        (void)b;
    }
    // call 2: AllWrong @ pos4 → 全部 != chain[4..6]
    {
        const engine::DraftBlock b = src.draft(makeState(4), plan);
        if (ok && (b.tokens[0] == 25 || b.tokens[1] == 30 || b.tokens[2] == 35)) {
            ok = false;
            why = "all_wrong: 不应等于真值";
        }
    }
    // call 3: Empty @ pos5 → 空块（source 空、block_len 0）
    checkBlock(makeState(5), {}, "empty");
    // call 4: 循环回 AllCorrect @ pos9 → 剩 1 位 → k=1
    checkBlock(makeState(9), {40}, "tail_k1");
    // call 5 (Partial(1)) @ pos10 → chain 用尽 → 空块
    checkBlock(makeState(10), {}, "chain_exhausted");
    // call 6 (AllWrong) @ pos1 < base → 空块
    checkBlock(makeState(1), {}, "before_base");
    if (ok && src.calls() != 7) {
        ok = false;
        why = "calls=" + std::to_string(src.calls()) + " 应为 7";
    }
    // wrong token 必在词表内且 != 真值（Partial @ pos2 重新建一个单模式源）
    engine::ScriptedDraftSource psrc(
        "scripted/partial", chain, 4,
        engine::DraftInjection{engine::DraftInjection::Pattern::Partial, 2}, 2);
    {
        const engine::DraftBlock b = psrc.draft(makeState(2), plan);
        if (ok && (b.tokens.size() != 4 || b.tokens[0] != 5 || b.tokens[1] != 10 ||
                   b.tokens[2] == 15 || b.tokens[3] == 20)) {
            ok = false;
            why = "partial(2) k=4: 前 2 位应正确、后 2 位应错";
        }
        for (std::int32_t t : b.tokens) {
            if (ok && (t < 0 || t >= static_cast<std::int32_t>(vocab))) {
                ok = false;
                why = "wrong token 越界";
            }
        }
    }
    report(name, ok, why, ok ? "4 种注入模式/近尾截断/链用尽/未到起始位置/calls 计数" : "");
}

// ---------------------------------------------------------------------------
// 2) 合成栈：三种注入模式（全错 m=0 / 部分 m∈1..k-1 / 全对 m=k）× 一致性
// ---------------------------------------------------------------------------

void testSynthThreeModes() {
    const std::string name = "synth_three_modes_consistency";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    sm.max_ctx = kMaxCtx;
    const auto& hp = sm.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosId = hp.eos_id;
    const std::vector<std::int32_t> prompt = {3, 17};
    constexpr std::uint32_t kN = 24;
    constexpr std::uint32_t k = 4;

    StepResult ref;
    Qwen4expSession refS;
    if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) ||
        !runStepwise(fx, sm, refS, prompt, kN, eosId, ref, err)) {
        report(name, false, err);
        return;
    }
    SpecEnvGuard envGuard;
    setSpecEnv("1");
    struct Mode {
        const char* label;
        engine::DraftInjection::Pattern pat;
        std::uint32_t m;
    };
    const Mode modes[] = {
        {"all_wrong_m0", engine::DraftInjection::Pattern::AllWrong, 0},
        {"partial_m1", engine::DraftInjection::Pattern::Partial, 1},
        {"partial_m2", engine::DraftInjection::Pattern::Partial, 2},
        {"partial_m3", engine::DraftInjection::Pattern::Partial, 3},
        {"all_correct_mk", engine::DraftInjection::Pattern::AllCorrect, k},
    };
    bool ok = true;
    std::string why;
    std::string info;
    for (const Mode& mode : modes) {
        Qwen4expSession s;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err)) {
            ok = false;
            why = err;
            break;
        }
        engine::ScriptedDraftSource src(
            std::string("scripted/") + mode.label, ref.tokens, k,
            engine::DraftInjection{mode.pat, mode.m}, static_cast<std::uint32_t>(prompt.size()));
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = k;
        cfg.collect_step_logits = true;
        cfg.collect_rounds = true;
        engine::Qwen4expSpecResult out;
        if (!runSpec(fx, sm, s, prompt, kN, eosId, &src, cfg, out, err)) {
            ok = false;
            why = std::string(mode.label) + ": " + err;
            engine::release_qwen4exp_session(fx.pool, &s);
            break;
        }
        std::uint32_t emittedSoFar = 0;
        if (!out.spec_active) { ok = false; why = std::string(mode.label) + ": spec_active 应 true"; }
        if (ok && out.tokens != ref.tokens) { ok = false; why = std::string(mode.label) + ": token 序列 != 逐步"; }
        if (ok) {
            std::string lw;
            if (!stepLogitsEqual(out.step_logits, ref.logits, vocab, lw)) {
                ok = false;
                why = std::string(mode.label) + ": " + lw;
            }
        }
        if (ok && out.finish_reason != "length") { ok = false; why = std::string(mode.label) + ": finish_reason"; }
        if (ok) {
            std::string sw;
            if (!sessionStateEqual(s, refS, sw)) {
                ok = false;
                why = std::string(mode.label) + ": 终态 != 逐步: " + sw;
            }
        }
        for (const auto& rec : out.rounds) {
            if (!ok) break;
            const std::uint32_t expectM =
                (mode.pat == engine::DraftInjection::Pattern::AllWrong)
                    ? 0u
                    : std::min(mode.m, rec.draft_len);
            if (rec.first_mismatch != expectM) {
                ok = false;
                why = std::string(mode.label) + ": round first_mismatch=" +
                      std::to_string(rec.first_mismatch) + " 期望 " + std::to_string(expectM) +
                      " (draft_len=" + std::to_string(rec.draft_len) + ")";
                break;
            }
            if (rec.accepted != rec.first_mismatch) {
                ok = false;
                why = std::string(mode.label) + ": accepted != first_mismatch";
                break;
            }
            if (rec.replayed != rec.accepted - (rec.budget_stop ? 1u : 0u)) {
                ok = false;
                why = std::string(mode.label) + ": replayed 不符（replayed=" +
                      std::to_string(rec.replayed) + " accepted=" + std::to_string(rec.accepted) +
                      " budget_stop=" + std::to_string(rec.budget_stop) + "）";
                break;
            }
            if (rec.position_before != prompt.size() + emittedSoFar) {
                ok = false;
                why = std::string(mode.label) + ": position_before 不符";
                break;
            }
            if (rec.emitted != rec.accepted + (rec.correction_emitted ? 1u : 0u)) {
                ok = false;
                why = std::string(mode.label) + ": emitted != accepted + correction";
                break;
            }
            if (rec.correction_emitted) {
                const std::uint32_t idx = emittedSoFar + rec.accepted;
                if (idx >= ref.tokens.size() || rec.correction_token != ref.tokens[idx]) {
                    ok = false;
                    why = std::string(mode.label) + ": 纠正/bonus token 不等于逐步下一步";
                    break;
                }
            }
            emittedSoFar += rec.emitted;
        }
        if (ok && emittedSoFar != kN) { ok = false; why = std::string(mode.label) + ": emitted 总数不符"; }
        if (ok && (out.stats.rounds != out.rounds.size() || out.stats.draft_calls != out.rounds.size() ||
                   out.stats.verify_ops != out.rounds.size() ||
                   out.stats.accepted_tokens + out.stats.correction_tokens != kN)) {
            ok = false;
            why = std::string(mode.label) + ": stats 不一致";
        }
        if (ok && mode.label == std::string("all_correct_mk")) {
            if (out.stats.bonus_tokens == 0 || out.stats.replay_steps == 0) {
                ok = false;
                why = "all_correct: bonus_tokens/replay_steps 应 > 0";
            }
        }
        if (ok) {
            info += std::string(info.empty() ? "" : "; ") + mode.label + ": rounds=" +
                    std::to_string(out.rounds.size()) + " accepted=" +
                    std::to_string(out.stats.accepted_tokens) +
                    " replay=" + std::to_string(out.stats.replay_steps) +
                    " verify=" + std::to_string(out.stats.verify_wall_sec) + "s";
        }
        engine::release_qwen4exp_session(fx.pool, &s);
        if (!ok) break;
    }
    if (ok) info += "；token 24/24 逐位一致 + step_logits 24 行逐位一致 + 终态全缓冲逐位一致";
    report(name, ok, why, ok ? info : "");
    engine::release_qwen4exp_session(fx.pool, &refS);
}

// ---------------------------------------------------------------------------
// 3) verify_draft 单轮契约（精确 logits / 首不匹配 / 纠正 token / 边界）
// ---------------------------------------------------------------------------

void testSynthRoundContract() {
    const std::string name = "synth_verify_round_contract";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    sm.max_ctx = kMaxCtx;
    const auto& hp = sm.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosId = hp.eos_id;
    const std::vector<std::int32_t> prompt = {3, 17};
    constexpr std::uint32_t kN = 8;

    StepResult ref;
    Qwen4expSession refS;
    if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) ||
        !runStepwise(fx, sm, refS, prompt, kN, eosId, ref, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;

    // 参考步进会话（给定 consumed 个 token 已消费后的终态：runStepwise N=consumed+1）。
    auto makeStepSession = [&](std::uint32_t consumed, Qwen4expSession& out,
                               std::string& e) -> bool {
        if (!openFresh(fx, sm.plan, kMaxCtx, out, e)) return false;
        StepResult r;
        return runStepwise(fx, sm, out, prompt, consumed + 1, eosId, r, e);
    };
    // 在位置 p=prompt.size() 预填好的会话 + last_logits。
    auto makePrefill = [&](Qwen4expSession& s, std::vector<float>& last, TBufs& tb, Buf& lb,
                           std::string& e) -> bool {
        if (!tb.allocFloats(static_cast<std::uint64_t>(prompt.size()) * vocab, lb, e)) return false;
        const HybridStatus st = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(),
            static_cast<std::uint32_t>(prompt.size()), lb.id);
        if (!st.ok()) {
            e = "prefill: " + st.message;
            return false;
        }
        last = copyRow(lb, prompt.size() - 1, vocab);
        return true;
    };

    // --- 全对 m=k=4：accepted=4, first_mismatch=4, bonus/纠正 = 逐步第 4 步 ---
    {
        Qwen4expSession s, cp, refStep;
        TBufs tb(fx.pool);
        Buf lb;
        std::vector<float> last;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) || !openFresh(fx, sm.plan, kMaxCtx, cp, err) ||
            !makePrefill(s, last, tb, lb, err) || !engine::fork_qwen4exp_session(fx.pool, sm.plan, s, cp).ok()) {
            ok = false;
            why = err.empty() ? "setup 失败" : err;
        } else {
            engine::DraftBlock draft;
            draft.tokens.assign(ref.tokens.begin(), ref.tokens.begin() + 4);
            draft.confidence.assign(4, 1.0f);
            draft.source = "test";
            draft.block_len = 4;
            engine::VerifyOptions vo;
            vo.eos_id = eosId;
            vo.collect_draft_logits = true;
            engine::VerifyResult vr;
            const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                         sm.weights, s, cp, draft, last.data(), vr, vo);
            if (!st.ok()) {
                ok = false;
                why = "verify_draft(all_correct): " + st.message;
            } else if (vr.accepted != 4 || vr.first_mismatch != 4 || vr.draft_len != 4 ||
                       vr.replayed != 4 || vr.committed_position != prompt.size() + 4 ||
                       s.position != prompt.size() + 4 || vr.budget_stop || !vr.committed || s.txn.mask != 0) {
                ok = false;
                why = "all_correct 字段不符: accepted=" + std::to_string(vr.accepted) + " m=" +
                      std::to_string(vr.first_mismatch) + " replayed=" + std::to_string(vr.replayed) +
                      " pos=" + std::to_string(vr.committed_position);
            } else if (vr.bonus_token != ref.tokens[4] ||
                       !bitsEqual(vr.bonus_logits.data(), ref.logits[4].data(), vocab)) {
                ok = false;
                why = "all_correct: 纠正/bonus token/logits != 逐步第 4 步";
            } else if (vr.draft_logits.size() != 4) {
                ok = false;
                why = "all_correct: draft_logits 行数不符";
            } else {
                for (std::size_t i = 0; i < 4 && ok; ++i) {
                    if (!bitsEqual(vr.draft_logits[i].data(), ref.logits[i + 1].data(), vocab)) {
                        ok = false;
                        why = "all_correct: draft_logits[" + std::to_string(i) +
                              "] != 逐步 step_logits[" + std::to_string(i + 1) + "]: " +
                              diffBitsInfo(vr.draft_logits[i].data(), ref.logits[i + 1].data(), vocab);
                    }
                }
            }
            if (ok) {
                if (!makeStepSession(4, refStep, err)) {
                    ok = false;
                    why = err;
                } else {
                    std::string sw;
                    if (!sessionStateEqual(s, refStep, sw)) {
                        ok = false;
                        why = "all_correct: 状态 != 逐步推进 4 步: " + sw;
                    }
                }
            }
            // verify 后无活动分支 → fork 可做；session 副本可继续
            if (ok) {
                Qwen4expSession dst;
                if (!openFresh(fx, sm.plan, kMaxCtx, dst, err)) {
                    ok = false;
                    why = err;
                } else if (!engine::fork_qwen4exp_session(fx.pool, sm.plan, s, dst).ok()) {
                    ok = false;
                    why = "verify 后 fork 应成功（无活动分支）";
                }
                engine::release_qwen4exp_session(fx.pool, &dst);
            }
        }
        engine::release_qwen4exp_session(fx.pool, &refStep);
        engine::release_qwen4exp_session(fx.pool, &cp);
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // --- 部分对 m=2：accepted=2, bonus/纠正 = 逐步第 2 步，状态 == 逐步 2 步 ---
    if (ok) {
        Qwen4expSession s, cp, refStep;
        TBufs tb(fx.pool);
        Buf lb;
        std::vector<float> last;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) || !openFresh(fx, sm.plan, kMaxCtx, cp, err) ||
            !makePrefill(s, last, tb, lb, err) ||
            !engine::fork_qwen4exp_session(fx.pool, sm.plan, s, cp).ok()) {
            ok = false;
            why = err.empty() ? "setup(partial) 失败" : err;
        } else {
            engine::DraftBlock draft;
            draft.tokens = {ref.tokens[0], ref.tokens[1],
                            static_cast<std::int32_t>((ref.tokens[2] + 1) % vocab),
                            static_cast<std::int32_t>((ref.tokens[3] + 1) % vocab)};
            draft.source = "test";
            draft.block_len = 4;
            engine::VerifyOptions vo;
            vo.eos_id = eosId;
            engine::VerifyResult vr;
            const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                         sm.weights, s, cp, draft, last.data(), vr, vo);
            if (!st.ok()) {
                ok = false;
                why = "verify_draft(partial m=2): " + st.message;
            } else if (vr.accepted != 2 || vr.first_mismatch != 2 || vr.replayed != 2 ||
                       vr.committed_position != prompt.size() + 2 || !vr.committed) {
                ok = false;
                why = "partial m=2 字段不符: accepted=" + std::to_string(vr.accepted) +
                      " m=" + std::to_string(vr.first_mismatch);
            } else if (vr.bonus_token != ref.tokens[2] ||
                       !bitsEqual(vr.bonus_logits.data(), ref.logits[2].data(), vocab)) {
                ok = false;
                why = "partial m=2: 纠正 token/logits != 逐步第 2 步（位置 m 的 argmax）";
            } else if (!makeStepSession(2, refStep, err)) {
                ok = false;
                why = err;
            } else {
                std::string sw;
                if (!sessionStateEqual(s, refStep, sw)) {
                    ok = false;
                    why = "partial m=2: 状态 != 逐步推进 2 步: " + sw;
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &refStep);
        engine::release_qwen4exp_session(fx.pool, &cp);
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // --- 全错 m=0：accepted=0, 纠正 = 逐步首 token，状态 == 原地（prefill 后） ---
    if (ok) {
        Qwen4expSession s, cp, refStep;
        TBufs tb(fx.pool);
        Buf lb;
        std::vector<float> last;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) || !openFresh(fx, sm.plan, kMaxCtx, cp, err) ||
            !makePrefill(s, last, tb, lb, err) ||
            !engine::fork_qwen4exp_session(fx.pool, sm.plan, s, cp).ok()) {
            ok = false;
            why = err.empty() ? "setup(all_wrong) 失败" : err;
        } else {
            engine::DraftBlock draft;
            draft.tokens = wrongOf(ref.tokens, 0, 4, static_cast<std::uint32_t>(vocab));
            draft.source = "test";
            draft.block_len = 4;
            engine::VerifyOptions vo;
            vo.eos_id = eosId;
            engine::VerifyResult vr;
            const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                         sm.weights, s, cp, draft, last.data(), vr, vo);
            if (!st.ok()) {
                ok = false;
                why = "verify_draft(all_wrong): " + st.message;
            } else if (vr.accepted != 0 || vr.first_mismatch != 0 || vr.replayed != 0 ||
                       vr.committed_position != prompt.size() || !vr.committed ||
                       s.position != prompt.size()) {
                ok = false;
                why = "all_wrong 字段不符: accepted=" + std::to_string(vr.accepted) +
                      " replayed=" + std::to_string(vr.replayed);
            } else if (vr.bonus_token != ref.tokens[0] ||
                       !bitsEqual(vr.bonus_logits.data(), ref.logits[0].data(), vocab)) {
                ok = false;
                why = "all_wrong: 纠正 token/logits != 逐步首 token";
            } else if (!makeStepSession(0, refStep, err)) {
                ok = false;
                why = err;
            } else {
                std::string sw;
                if (!sessionStateEqual(s, refStep, sw)) {
                    ok = false;
                    why = "all_wrong: 状态 != 原地: " + sw;
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &refStep);
        engine::release_qwen4exp_session(fx.pool, &cp);
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // --- 非法 id：第 1 位后非法 → k=1 有效，m=1；首位非法 → 单步回退 ---
    if (ok) {
        Qwen4expSession s, cp;
        TBufs tb(fx.pool);
        Buf lb;
        std::vector<float> last;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) || !openFresh(fx, sm.plan, kMaxCtx, cp, err) ||
            !makePrefill(s, last, tb, lb, err) ||
            !engine::fork_qwen4exp_session(fx.pool, sm.plan, s, cp).ok()) {
            ok = false;
            why = err.empty() ? "setup(invalid) 失败" : err;
        } else {
            engine::DraftBlock draft;
            draft.tokens = {ref.tokens[0], static_cast<std::int32_t>(vocab) + 5, ref.tokens[1],
                            ref.tokens[2]};
            draft.source = "test";
            draft.block_len = 4;
            engine::VerifyOptions vo;
            vo.eos_id = eosId;
            engine::VerifyResult vr;
            HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                   s, cp, draft, last.data(), vr, vo);
            if (!st.ok()) {
                ok = false;
                why = "verify_draft(invalid at 1): " + st.message;
            } else if (vr.draft_len != 1 || vr.accepted != 1 || vr.first_mismatch != 1 ||
                       vr.replayed != 1 || vr.committed_position != prompt.size() + 1 ||
                       vr.bonus_token != ref.tokens[1] ||
                       !bitsEqual(vr.bonus_logits.data(), ref.logits[1].data(), vocab)) {
                ok = false;
                why = "invalid-at-1: 字段/纠正 token 不符（draft_len=" + std::to_string(vr.draft_len) +
                      " accepted=" + std::to_string(vr.accepted) + "）";
            }
            if (ok) {
                // 首位非法：不 append、不改会话，单步回退
                engine::fork_qwen4exp_session(fx.pool, sm.plan, cp, s);  // 回到位置 p（同一 fork）
                draft.tokens = {static_cast<std::int32_t>(vocab) + 5, ref.tokens[0], ref.tokens[1],
                                ref.tokens[2]};
                engine::VerifyResult vr2;
                st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, cp,
                                          draft, last.data(), vr2, vo);
                if (!st.ok()) {
                    ok = false;
                    why = "verify_draft(invalid at 0): " + st.message;
                } else if (vr2.accepted != 0 || vr2.first_mismatch != 0 || vr2.committed ||
                           vr2.draft_len != 0 || s.position != prompt.size() ||
                           vr2.bonus_token != ref.tokens[0] ||
                           !bitsEqual(vr2.bonus_logits.data(), last.data(), vocab)) {
                    ok = false;
                    why = "invalid-at-0: 字段不符（accepted=" + std::to_string(vr2.accepted) +
                          " committed=" + std::to_string(vr2.committed) + "）";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &cp);
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // --- 空草稿块：不改会话（checkpoint 未 fork 也不要求）---
    if (ok) {
        Qwen4expSession s, cp;
        TBufs tb(fx.pool);
        Buf lb;
        std::vector<float> last;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) || !makePrefill(s, last, tb, lb, err)) {
            ok = false;
            why = err.empty() ? "setup(empty) 失败" : err;
        } else {
            engine::DraftBlock empty;
            engine::VerifyOptions vo;
            vo.eos_id = eosId;
            engine::VerifyResult vr;
            const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                         sm.weights, s, cp, empty, last.data(), vr, vo);
            if (!st.ok()) {
                ok = false;
                why = "verify_draft(empty): " + st.message;
            } else if (vr.accepted != 0 || vr.first_mismatch != 0 || vr.committed ||
                       vr.replayed != 0 || vr.committed_position != prompt.size() ||
                       s.position != prompt.size() || vr.bonus_token != ref.tokens[0] ||
                       !bitsEqual(vr.bonus_logits.data(), last.data(), vocab)) {
                ok = false;
                why = "empty: 应不改会话、bonus=argmax(last_logits)";
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // --- 拒收：k>8 / 超 max_ctx / checkpoint 位置不符 / 活动分支 ---
    if (ok) {
        Qwen4expSession s, cp;
        TBufs tb(fx.pool);
        Buf lb;
        std::vector<float> last;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) || !openFresh(fx, sm.plan, kMaxCtx, cp, err) ||
            !makePrefill(s, last, tb, lb, err)) {
            ok = false;
            why = err.empty() ? "setup(reject) 失败" : err;
        } else {
            engine::DraftBlock d;
            d.tokens.assign(9, 1);
            d.block_len = 9;
            engine::VerifyResult vr;
            HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                   s, cp, d, last.data(), vr);
            if (ok && st.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "k=9 应 InvalidArgument";
            }
            // checkpoint 未 fork（position=0 != p）→ 拒收
            d.tokens.assign(4, 1);
            d.block_len = 4;
            engine::fork_qwen4exp_session(fx.pool, sm.plan, s, cp);  // 现在 cp.position == p
            if (ok) {
                Qwen4expSession badCp;
                openFresh(fx, sm.plan, kMaxCtx, badCp, err);
                st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s,
                                          badCp, d, last.data(), vr);
                engine::release_qwen4exp_session(fx.pool, &badCp);
                if (st.code != engine::HybridCode::InvalidArgument) {
                    ok = false;
                    why = "checkpoint 位置不符应 InvalidArgument";
                }
            }
            // 会话有活动分支 → 拒收
            if (ok) {
                engine::branch_qwen4exp_session(fx.pool, sm.plan, s, engine::kQwen4expStateAll);
                st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, cp,
                                          d, last.data(), vr);
                engine::discard_qwen4exp_session(fx.pool, sm.plan, s, engine::kQwen4expStateAll);
                if (st.code != engine::HybridCode::InvalidArgument) {
                    ok = false;
                    why = "session 有活动分支应 InvalidArgument";
                }
            }
            // 检查点有活动分支 → 拒收
            if (ok) {
                engine::branch_qwen4exp_session(fx.pool, sm.plan, cp, engine::kQwen4expStateAll);
                st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, cp,
                                          d, last.data(), vr);
                engine::discard_qwen4exp_session(fx.pool, sm.plan, cp, engine::kQwen4expStateAll);
                if (st.code != engine::HybridCode::InvalidArgument) {
                    ok = false;
                    why = "checkpoint 有活动分支应 InvalidArgument";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &cp);
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // --- 超 max_ctx：CapacityExceeded ---
    if (ok) {
        Qwen4expSession s;
        TBufs tb(fx.pool);
        Buf lb;
        if (!openFresh(fx, sm.plan, 4, s, err) || !tb.allocFloats(2 * vocab, lb, err)) {
            ok = false;
            why = err.empty() ? "setup(max_ctx) 失败" : err;
        } else {
            const HybridStatus pst = engine::append_qwen4exp_session(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(), 2, lb.id);
            if (!pst.ok()) {
                ok = false;
                why = "prefill(max_ctx=4): " + pst.message;
            } else {
                std::vector<float> last = copyRow(lb, 1, vocab);
                engine::DraftBlock d;
                d.tokens = {1, 2, 3, 4};
                d.block_len = 4;
                engine::VerifyResult vr;
                const HybridStatus st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan,
                                                             sm.weights, s, s, d, last.data(), vr);
                if (st.code != engine::HybridCode::CapacityExceeded) {
                    ok = false;
                    why = "p+k 超 max_ctx 应 CapacityExceeded";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    if (ok) {
        info = "全对 m=4 / 部分 m=2 / 全错 m=0 / 非法 id / 空块 / 4 类拒收 全过（纠正 token 与逐位 logits "
               "== 逐步 greedy 下一步）";
    }
    report(name, ok, why, ok ? info : "");
    engine::release_qwen4exp_session(fx.pool, &refS);
}

// ---------------------------------------------------------------------------
// 4) 批量前向口径：T=k append vs k 次 T=1 append（k=2..8）
// ---------------------------------------------------------------------------

void testSynthBatchVsStepwiseK() {
    const std::string name = "synth_k_batch_vs_stepwise";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    sm.max_ctx = kMaxCtx;
    const std::size_t vocab = static_cast<std::size_t>(sm.plan.hparams().n_vocab);
    const std::vector<std::int32_t> toks = {1, 2, 3, 4, 5, 6, 7, 8};
    bool ok = true;
    std::string why;
    std::string info;
    for (std::uint32_t k = 2; k <= 8; ++k) {
        Qwen4expSession sa, sb;
        if (!openFresh(fx, sm.plan, kMaxCtx, sa, err) || !openFresh(fx, sm.plan, kMaxCtx, sb, err)) {
            ok = false;
            why = err;
            break;
        }
        TBufs tb(fx.pool);
        Buf la, lb;
        if (!tb.allocFloats(static_cast<std::uint64_t>(k) * vocab, la, err) ||
            !tb.allocFloats(vocab, lb, err)) {
            ok = false;
            why = err;
            break;
        }
        HybridStatus st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan,
                                                          sm.weights, sa, toks.data(), k, la.id);
        std::vector<std::vector<float>> rowsB;
        if (st.ok()) {
            for (std::uint32_t j = 0; j < k && st.ok(); ++j) {
                st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan,
                                                     sm.weights, sb, &toks[j], 1, lb.id);
                rowsB.push_back(copyRow(lb, 0, vocab));
            }
        }
        if (!st.ok()) {
            ok = false;
            why = "k=" + std::to_string(k) + " append: " + st.message;
            engine::release_qwen4exp_session(fx.pool, &sb);
            engine::release_qwen4exp_session(fx.pool, &sa);
            break;
        }
        std::size_t bitDiffs = 0;
        std::size_t argDiffs = 0;
        double maxAbs = 0.0;
        for (std::uint32_t j = 0; j < k; ++j) {
            const float* ra = static_cast<const float*>(la.ptr) + j * vocab;
            const std::vector<float>& rb = rowsB[j];
            if (argmaxHost(ra, vocab) != argmaxHost(rb.data(), vocab)) ++argDiffs;
            if (!bitsEqual(ra, rb.data(), vocab)) {
                ++bitDiffs;
                for (std::size_t i = 0; i < vocab; ++i) {
                    maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(ra[i]) -
                                                        static_cast<double>(rb[i])));
                }
            }
        }
        // 再续 1 token：比较末位 logits 与完整状态
        const std::int32_t extra = 9;
        std::vector<float> rowExtraA, rowExtraB;
        if (st.ok()) {
            st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                 sa, &extra, 1, la.id);
            if (st.ok()) rowExtraA = copyRow(la, 0, vocab);
        }
        if (st.ok()) {
            st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                 sb, &extra, 1, lb.id);
            if (st.ok()) rowExtraB = copyRow(lb, 0, vocab);
        }
        if (!st.ok()) {
            ok = false;
            why = "k=" + std::to_string(k) + " extra: " + st.message;
        } else {
            const bool extraArg = argmaxHost(rowExtraA.data(), vocab) == argmaxHost(rowExtraB.data(), vocab);
            const bool extraBits = bitsEqual(rowExtraA.data(), rowExtraB.data(), vocab);
            if (!extraArg) ++argDiffs;
            if (!extraBits) {
                ++bitDiffs;
                for (std::size_t i = 0; i < vocab; ++i) {
                    maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(rowExtraA[i]) -
                                                        static_cast<double>(rowExtraB[i])));
                }
            }
            std::string sw;
            const bool stateEq = sessionStateEqualSemantic(sa, sb, sm.plan, sw);
            if (argDiffs != 0) {
                ok = false;
                why = "k=" + std::to_string(k) + ": argmax 不一致 " + std::to_string(argDiffs) + " 处";
            } else if (!stateEq) {
                ok = false;
                why = "k=" + std::to_string(k) + ": 语义状态不一致: " + sw;
            }
            char buf[200];
            std::snprintf(buf, sizeof(buf),
                          "k=%u: bitwise_diffs=%zu(rows+extra) max_abs=%.3g argmax_diffs=%zu state_eq=%d",
                          k, bitDiffs, maxAbs, argDiffs, stateEq ? 1 : 0);
            info += std::string(info.empty() ? "" : "; ") + buf;
        }
        engine::release_qwen4exp_session(fx.pool, &sb);
        engine::release_qwen4exp_session(fx.pool, &sa);
        if (!ok) break;
    }
    if (ok) {
        info += "（判据：k=2..8 argmax 全一致；逐位与状态一致为强口径）";
    }
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// 5) 合成栈 128 步硬门（三模式 + 混合调度）
// ---------------------------------------------------------------------------

void testSynthHardGate128() {
    const std::string name = "synth_hard_gate_128";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    sm.max_ctx = kMaxCtx;
    const auto& hp = sm.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosId = hp.eos_id;
    const std::vector<std::int32_t> prompt = {3, 17};
    constexpr std::uint32_t kN = 128;
    constexpr std::uint32_t k = 4;

    StepResult ref;
    Qwen4expSession refS;
    if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) ||
        !runStepwise(fx, sm, refS, prompt, kN, eosId, ref, err)) {
        report(name, false, err);
        return;
    }
    SpecEnvGuard envGuard;
    setSpecEnv("1");
    using P = engine::DraftInjection::Pattern;
    struct Case {
        const char* label;
        std::vector<engine::DraftInjection> schedule;
    };
    const std::vector<Case> cases = {
        {"all_wrong", {{P::AllWrong, 0}}},
        {"partial_m2", {{P::Partial, 2}}},
        {"all_correct", {{P::AllCorrect, 0}}},
        {"mixed", {{P::AllCorrect, 0}, {P::Partial, 2}, {P::AllCorrect, 0}, {P::AllWrong, 0},
                   {P::Partial, 1}, {P::AllCorrect, 0}}},
    };
    bool ok = true;
    std::string why;
    std::string info;
    for (const Case& c : cases) {
        Qwen4expSession s;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err)) {
            ok = false;
            why = err;
            break;
        }
        const double t0 = nowSec();
        engine::ScriptedDraftSource src(std::string("scripted/") + c.label, ref.tokens, k,
                                        c.schedule, static_cast<std::uint32_t>(prompt.size()));
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = k;
        cfg.collect_step_logits = true;
        cfg.collect_rounds = true;
        engine::Qwen4expSpecResult out;
        if (!runSpec(fx, sm, s, prompt, kN, eosId, &src, cfg, out, err)) {
            ok = false;
            why = std::string(c.label) + ": " + err;
            engine::release_qwen4exp_session(fx.pool, &s);
            break;
        }
        std::uint32_t emittedSoFar = 0;
        std::size_t m0 = 0, mPartial = 0, mFull = 0;
        for (const auto& rec : out.rounds) {
            if (ok && (rec.accepted != rec.first_mismatch ||
                       rec.replayed != rec.accepted - (rec.budget_stop ? 1u : 0u) ||
                       rec.emitted != rec.accepted + (rec.correction_emitted ? 1u : 0u))) {
                ok = false;
                why = std::string(c.label) + ": round 字段自洽失败";
            }
            if (rec.first_mismatch == 0) ++m0;
            else if (rec.first_mismatch < rec.draft_len) ++mPartial;
            else ++mFull;
            if (rec.correction_emitted) {
                const std::uint32_t idx = emittedSoFar + rec.accepted;
                if (idx >= ref.tokens.size() || rec.correction_token != ref.tokens[idx]) {
                    ok = false;
                    why = std::string(c.label) + ": 纠正 token 不等于逐步下一步";
                }
            }
            emittedSoFar += rec.emitted;
        }
        if (ok && out.tokens != ref.tokens) {
            ok = false;
            why = std::string(c.label) + ": 128 步 token 序列 != 逐步";
        }
        if (ok) {
            std::string lw;
            if (!stepLogitsEqual(out.step_logits, ref.logits, vocab, lw)) {
                ok = false;
                why = std::string(c.label) + ": " + lw;
            }
        }
        if (ok) {
            std::string sw;
            if (!sessionStateEqual(s, refS, sw)) {
                ok = false;
                why = std::string(c.label) + ": 终态 != 逐步: " + sw;
            }
        }
        if (ok && std::string(c.label) == "mixed") {
            if (m0 == 0 || mPartial == 0 || mFull == 0) {
                ok = false;
                why = "mixed: 三种模式未全部出现 (m0=" + std::to_string(m0) + ", partial=" +
                      std::to_string(mPartial) + ", full=" + std::to_string(mFull) + ")";
            }
        }
        if (ok) {
            char buf[240];
            std::snprintf(buf, sizeof(buf),
                          "%s: rounds=%zu m0=%zu m_partial=%zu m_full=%zu replay=%llu wall=%.2fs",
                          c.label, out.rounds.size(), m0, mPartial, mFull,
                          static_cast<unsigned long long>(out.stats.replay_steps), nowSec() - t0);
            info += std::string(info.empty() ? "" : "; ") + buf;
        }
        engine::release_qwen4exp_session(fx.pool, &s);
        if (!ok) break;
    }
    if (ok) info += "；128 步 token + step_logits(128 行) + 终态全缓冲逐位一致";
    report(name, ok, why, ok ? info : "");
    engine::release_qwen4exp_session(fx.pool, &refS);
}

// ---------------------------------------------------------------------------
// 6) 开关 QWEN4EXP_SPEC：关态 == G10 零变化；开态空源/空块退回单步；eos 停止
// ---------------------------------------------------------------------------

void testSynthSwitchAndFallback() {
    const std::string name = "spec_switch_and_fallback";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    sm.max_ctx = kMaxCtx;
    const auto& hp = sm.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosId = hp.eos_id;
    const std::vector<std::int32_t> prompt = {3, 17};
    constexpr std::uint32_t kN = 16;
    constexpr std::uint32_t k = 4;

    // G10 直接 greedy 参照（collect_logits）。
    Qwen4expSession gS;
    engine::Qwen4expGenerateResult g;
    if (!openFresh(fx, sm.plan, kMaxCtx, gS, err)) {
        report(name, false, err);
        return;
    }
    HybridStatus st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                gS, prompt.data(), 2, eosId, kN, true, g);
    if (!st.ok()) {
        report(name, false, "G10 generate: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &gS);
        return;
    }
    // 参考链（G10 tokens）。
    const std::vector<std::int32_t>& chain = g.tokens;
    SpecEnvGuard envGuard;
    bool ok = true;
    std::string why;
    std::string info;
    auto compareG10 = [&](const engine::Qwen4expSpecResult& out, Qwen4expSession& s,
                          const std::string& tag) {
        if (ok && out.tokens != g.tokens) { ok = false; why = tag + ": tokens != G10"; }
        if (ok) {
            std::string lw;
            if (!stepLogitsEqual(out.step_logits, g.step_logits, vocab, lw)) {
                ok = false;
                why = tag + ": " + lw;
            }
        }
        if (ok && out.finish_reason != "length") { ok = false; why = tag + ": finish_reason"; }
        if (ok) {
            std::string sw;
            if (!sessionStateEqual(s, gS, sw)) { ok = false; why = tag + ": 终态 != G10: " + sw; }
        }
        if (ok && out.stats.verify_wall_sec < 0.0) { ok = false; why = tag + ": wall"; }
    };
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = k;
    cfg.collect_step_logits = true;

    // (a) 开关未设 / "0"：委托 G10，草稿源零调用。
    for (const char* envVal : {static_cast<const char*>(nullptr), "0"}) {
        setSpecEnv(envVal);
        Qwen4expSession s;
        engine::ScriptedDraftSource src("scripted/all_wrong", chain, k,
                                        engine::DraftInjection{engine::DraftInjection::Pattern::AllWrong, 0}, 2);
        engine::Qwen4expSpecResult out;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) ||
            !runSpec(fx, sm, s, prompt, kN, eosId, &src, cfg, out, err)) {
            ok = false;
            why = std::string("off(") + (envVal ? envVal : "unset") + "): " + err;
        } else {
            const std::string tag = std::string("off(") + (envVal ? envVal : "unset") + ")";
            if (out.spec_active) { ok = false; why = tag + ": spec_active 应 false"; }
            if (ok && (src.calls() != 0 || out.stats.rounds != 0 || out.stats.draft_calls != 0)) {
                ok = false;
                why = tag + ": 关态不应调用草稿源/进入投机循环";
            }
            compareG10(out, s, tag);
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // (b) 开关 "1" + 无源 / 空块源：每轮退回单步 == G10。
    setSpecEnv("1");
    if (ok) {
        Qwen4expSession s;
        engine::Qwen4expSpecResult out;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) ||
            !runSpec(fx, sm, s, prompt, kN, eosId, nullptr, cfg, out, err)) {
            ok = false;
            why = "on(null source): " + err;
        } else {
            if (!out.spec_active) { ok = false; why = "on(null): spec_active 应 true"; }
            if (ok && (out.stats.draft_calls != 0 || out.stats.rounds != kN ||
                       out.stats.empty_blocks != kN)) {
                ok = false;
                why = "on(null): 应每轮空块退回单步";
            }
            compareG10(out, s, "on(null_source)");
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    if (ok) {
        Qwen4expSession s;
        engine::ScriptedDraftSource src("scripted/empty", chain, k,
                                        engine::DraftInjection{engine::DraftInjection::Pattern::Empty, 0}, 2);
        engine::Qwen4expSpecResult out;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) ||
            !runSpec(fx, sm, s, prompt, kN, eosId, &src, cfg, out, err)) {
            ok = false;
            why = "on(empty source): " + err;
        } else {
            if (src.calls() != out.stats.rounds || out.stats.empty_blocks != out.stats.rounds) {
                ok = false;
                why = "on(empty): 每轮应调用源并收到空块";
            }
            compareG10(out, s, "on(empty_block)");
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // (c) 开关 "1" + 全对 / 全错源：tokens 与逐位 logits == G10。
    if (ok) {
        for (int allCorrect = 1; allCorrect >= 0; --allCorrect) {
            Qwen4expSession s;
            engine::ScriptedDraftSource src(
                allCorrect ? "scripted/all_correct" : "scripted/all_wrong", chain, k,
                engine::DraftInjection{allCorrect ? engine::DraftInjection::Pattern::AllCorrect
                                                  : engine::DraftInjection::Pattern::AllWrong,
                                       0},
                2);
            engine::Qwen4expSpecResult out;
            if (!openFresh(fx, sm.plan, kMaxCtx, s, err) ||
                !runSpec(fx, sm, s, prompt, kN, eosId, &src, cfg, out, err)) {
                ok = false;
                why = "on(spec source): " + err;
            } else {
                const std::string tag = allCorrect ? "on(all_correct)" : "on(all_wrong)";
                if (!out.spec_active || out.stats.rounds == 0 || out.stats.draft_calls != out.stats.rounds) {
                    ok = false;
                    why = tag + ": 应走投机循环并调用草稿源";
                }
                if (ok && allCorrect && out.stats.bonus_tokens == 0) {
                    ok = false;
                    why = tag + ": bonus_tokens 应 > 0";
                }
                if (ok && !allCorrect && out.stats.accepted_tokens != 0) {
                    ok = false;
                    why = tag + ": all_wrong 不应接受草稿 token";
                }
                compareG10(out, s, tag);
            }
            engine::release_qwen4exp_session(fx.pool, &s);
            if (!ok) break;
        }
    }
    // (d) eos 停止：eos_id = 第 6 个生成 token；G10 与投机（全对 k=4）都停在前面 5 个。
    if (ok) {
        const std::int32_t eos2 = chain[5];
        Qwen4expSession ge, gs;
        engine::Qwen4expGenerateResult g2;
        engine::Qwen4expSpecResult out;
        engine::ScriptedDraftSource src("scripted/all_correct", chain, k,
                                        engine::DraftInjection{engine::DraftInjection::Pattern::AllCorrect, 0}, 2);
        bool eok = openFresh(fx, sm.plan, kMaxCtx, gs, err) &&
                   openFresh(fx, sm.plan, kMaxCtx, ge, err);
        if (eok) {
            st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, gs,
                                           prompt.data(), 2, eos2, kN, true, g2);
            eok = st.ok();
            if (!eok) err = "G10 eos: " + st.message;
        }
        if (eok && !runSpec(fx, sm, ge, prompt, kN, eos2, &src, cfg, out, err)) eok = false;
        if (!eok) {
            ok = false;
            why = err;
        } else {
            if (g2.finish_reason != "eos" || g2.tokens.size() != 5) {
                ok = false;
                why = "G10 eos 参照异常";
            } else if (out.finish_reason != "eos" || out.tokens != g2.tokens) {
                ok = false;
                why = "eos: 投机 tokens/finish 与 G10 不符";
            } else {
                std::string lw;
                if (!stepLogitsEqual(out.step_logits, g2.step_logits, vocab, lw)) {
                    ok = false;
                    why = "eos: " + lw;
                } else {
                    std::string sw;
                    if (!sessionStateEqual(ge, gs, sw)) {
                        ok = false;
                        why = "eos: 终态 != G10: " + sw;
                    }
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &gs);
        engine::release_qwen4exp_session(fx.pool, &ge);
    }
    // (e) collect_rounds=false：out.rounds 为空但 stats 完整累计（tokens/logits/终态仍 == G10）。
    if (ok) {
        Qwen4expSession s;
        engine::ScriptedDraftSource src("scripted/all_correct", chain, k,
                                        engine::DraftInjection{engine::DraftInjection::Pattern::AllCorrect, 0}, 2);
        engine::Qwen4expSpecConfig cfg2 = cfg;
        cfg2.collect_rounds = false;
        engine::Qwen4expSpecResult out;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) ||
            !runSpec(fx, sm, s, prompt, kN, eosId, &src, cfg2, out, err)) {
            ok = false;
            why = "collect_rounds=false: " + err;
        } else {
            if (!out.rounds.empty() || out.stats.rounds == 0 ||
                out.stats.draft_calls != out.stats.rounds || out.stats.verify_ops != out.stats.rounds) {
                ok = false;
                why = "collect_rounds=false: out.rounds 应为空而 stats.rounds 仍累计";
            }
            compareG10(out, s, "collect_rounds(false)");
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    if (ok) {
        info = "关态(unset/0)==G10 tokens+逐位 logits+终态（源零调用）；开态 null源/空块逐轮退回单步==G10；"
               "全对/全错源 tokens+logits 逐位==G10；eos 停止同口径；collect_rounds=false 时 rounds 空而 stats 完整";
    }
    report(name, ok, why, ok ? info : "");
    engine::release_qwen4exp_session(fx.pool, &gS);
}

// ---------------------------------------------------------------------------
// 7) 边界：k=1 退化单步；验证窗口内 fork 被拒（I01 契约）；discard 回原点
// ---------------------------------------------------------------------------

void testSynthBoundaryAndTxnTiming() {
    const std::string name = "spec_boundary_k1_and_txn_timing";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    sm.max_ctx = kMaxCtx;
    const auto& hp = sm.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosId = hp.eos_id;
    const std::vector<std::int32_t> prompt = {3, 17};
    constexpr std::uint32_t kN = 8;
    StepResult ref;
    Qwen4expSession refS;
    if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) ||
        !runStepwise(fx, sm, refS, prompt, kN, eosId, ref, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    SpecEnvGuard envGuard;
    setSpecEnv("1");

    // --- k=1 退化单步（全对：每轮 accepted=1；全错：每轮 accepted=0 纠正==逐步下一步）---
    for (int allCorrect = 1; allCorrect >= 0; --allCorrect) {
        Qwen4expSession s;
        engine::ScriptedDraftSource src(
            allCorrect ? "scripted/k1_correct" : "scripted/k1_wrong", ref.tokens, 1,
            engine::DraftInjection{allCorrect ? engine::DraftInjection::Pattern::AllCorrect
                                              : engine::DraftInjection::Pattern::AllWrong,
                                   0},
            static_cast<std::uint32_t>(prompt.size()));
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = 1;
        cfg.collect_step_logits = true;
        engine::Qwen4expSpecResult out;
        if (!openFresh(fx, sm.plan, kMaxCtx, s, err) ||
            !runSpec(fx, sm, s, prompt, kN, eosId, &src, cfg, out, err)) {
            ok = false;
            why = "k=1: " + err;
        } else {
            const std::string tag = allCorrect ? "k=1 all_correct" : "k=1 all_wrong";
            if (out.tokens != ref.tokens) { ok = false; why = tag + ": tokens != 逐步"; }
            if (ok) {
                std::string lw;
                if (!stepLogitsEqual(out.step_logits, ref.logits, vocab, lw)) {
                    ok = false;
                    why = tag + ": " + lw;
                }
            }
            if (ok) {
                std::string sw;
                if (!sessionStateEqual(s, refS, sw)) { ok = false; why = tag + ": 终态 != 逐步: " + sw; }
            }
            for (const auto& rec : out.rounds) {
                if (!ok) break;
                if (allCorrect) {
                    if (rec.draft_len != 1 || rec.accepted != 1 || rec.first_mismatch != 1 ||
                        rec.replayed != 1 || !rec.correction_emitted) {
                        ok = false;
                        why = tag + ": 轮字段不符";
                    }
                } else if (rec.draft_len != 1 || rec.accepted != 0 || rec.first_mismatch != 0 ||
                           rec.replayed != 0 || !rec.correction_emitted) {
                    ok = false;
                    why = tag + ": 轮字段不符";
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
        if (!ok) break;
    }

    // --- 验证窗口时序（I01 契约）：branch 活动期间 fork/commit 被拒；accept/discard 后成功 ---
    if (ok) {
        Qwen4expSession s, cp, dst;
        TBufs tb(fx.pool);
        Buf lb;
        const bool opened = openFresh(fx, sm.plan, kMaxCtx, s, err) &&
                            openFresh(fx, sm.plan, kMaxCtx, cp, err) &&
                            openFresh(fx, sm.plan, kMaxCtx, dst, err) &&
                            tb.allocFloats(static_cast<std::uint64_t>(4) * vocab, lb, err);
        if (!opened) {
            ok = false;
            why = err;
        } else {
            HybridStatus st = engine::append_qwen4exp_session(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(), 2, lb.id);
            if (!st.ok()) { ok = false; why = "prefill: " + st.message; }
            const std::uint32_t p = s.position;
            if (ok) {
                st = engine::fork_qwen4exp_session(fx.pool, sm.plan, s, cp);
                if (!st.ok()) { ok = false; why = "fork cp: " + st.message; }
            }
            const std::int32_t draft[4] = {ref.tokens[0], ref.tokens[1], ref.tokens[2], ref.tokens[3]};
            if (ok) {
                st = engine::branch_qwen4exp_session(fx.pool, sm.plan, s, engine::kQwen4expStateAll);
                if (!st.ok()) { ok = false; why = "branch: " + st.message; }
            }
            if (ok) {
                // 验证窗口内（branch 活动）：fork / commit 均被拒
                st = engine::fork_qwen4exp_session(fx.pool, sm.plan, s, dst);
                if (st.code != engine::HybridCode::InvalidArgument) {
                    ok = false;
                    why = "branch 活动期间 fork 应被拒（I01 契约）";
                }
            }
            if (ok) {
                st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                     s, draft, 4, lb.id);
                if (!st.ok()) { ok = false; why = "append(branch 中): " + st.message; }
            }
            if (ok) {
                st = engine::fork_qwen4exp_session(fx.pool, sm.plan, s, dst);
                if (st.code != engine::HybridCode::InvalidArgument) {
                    ok = false;
                    why = "验证 append 后 branch 仍活动，fork 应被拒";
                }
            }
            if (ok) {
                st = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                     s, cp, p + 2);
                if (st.code != engine::HybridCode::InvalidArgument) {
                    ok = false;
                    why = "branch 活动期间 commit 应被拒";
                }
            }
            if (ok) {
                st = engine::accept_qwen4exp_session(fx.pool, sm.plan, s, engine::kQwen4expStateAll);
                if (!st.ok() || s.txn.mask != 0) { ok = false; why = "accept 失败"; }
            }
            if (ok) {
                st = engine::fork_qwen4exp_session(fx.pool, sm.plan, s, dst);
                if (!st.ok()) { ok = false; why = "accept 后 fork 应成功: " + st.message; }
            }
            if (ok) {
                // commit 滚动重放到 p+2（一致部分接受）→ 状态 == 逐步 2 步
                std::uint32_t replayed = 0;
                st = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                     s, cp, p + 2, &replayed);
                if (!st.ok() || replayed != 2 || s.position != p + 2) {
                    ok = false;
                    why = "commit 到 p+2 失败: " + st.message;
                }
            }
            // discard 路径：branch → append → discard == 分支点（与 checkpoint 全缓冲逐位一致）
            if (ok) {
                st = engine::fork_qwen4exp_session(fx.pool, sm.plan, cp, s);  // 回到 p
                if (!st.ok()) { ok = false; why = "fork 回 p: " + st.message; }
            }
            if (ok) {
                st = engine::branch_qwen4exp_session(fx.pool, sm.plan, s, engine::kQwen4expStateAll);
                if (!st.ok()) { ok = false; why = "branch2: " + st.message; }
            }
            if (ok) {
                st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                     s, draft, 4, lb.id);
                if (!st.ok()) { ok = false; why = "append2: " + st.message; }
            }
            if (ok) {
                st = engine::discard_qwen4exp_session(fx.pool, sm.plan, s, engine::kQwen4expStateAll);
                if (!st.ok() || s.txn.mask != 0) { ok = false; why = "discard 失败"; }
            }
            if (ok) {
                std::string sw;
                if (!sessionStateEqualSemantic(s, cp, sm.plan, sw)) {
                    ok = false;
                    why = "discard 后状态 != 分支点: " + sw;
                }
            }
            if (ok) {
                st = engine::fork_qwen4exp_session(fx.pool, sm.plan, s, dst);
                if (!st.ok()) { ok = false; why = "discard 后 fork 应成功: " + st.message; }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &dst);
        engine::release_qwen4exp_session(fx.pool, &cp);
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    if (ok) {
        info = "k=1 全对/全错 == 逐步；验证窗口 branch→fork/commit 拒收；accept 后 fork+commit(p+2) 成功；"
               "discard 后状态 == 分支点（全缓冲逐位）";
    }
    report(name, ok, why, ok ? info : "");
    engine::release_qwen4exp_session(fx.pool, &refS);
}

// ---------------------------------------------------------------------------
// 7c) budget 边界（max_tokens 逼近 max_ctx）：投机 == G10 逐步（tokens / step_logits /
//     终态全缓冲含 tokens_seen 末位）；覆盖 budget_stop、ctx 满空块单步、超容量拒收
// ---------------------------------------------------------------------------

void testSynthBudgetMaxCtxBoundary() {
    const std::string name = "synth_budget_max_ctx_boundary";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosId = hp.eos_id;
    const std::vector<std::int32_t> prompt = {3, 17};  // prompt 2 token
    SpecEnvGuard envGuard;
    setSpecEnv("1");
    using P = engine::DraftInjection::Pattern;
    struct Case {
        std::uint32_t maxCtx;
        std::uint32_t maxTokens;
        std::uint32_t k;
        std::vector<engine::DraftInjection> schedule;
        const char* label;
    };
    // prompt+maxTokens 与 maxCtx：slack 0/1/2/3；max_tokens 恰好等于容量上限（末轮 ctx
    // 满 → 空块单步）。k 覆盖 2/4/8。
    const std::vector<Case> cases = {
        {12, 10, 4, {{P::AllCorrect, 0}}, "ctx12_tok10_k4_ac"},
        {12, 10, 4, {{P::Partial, 2}}, "ctx12_tok10_k4_p2"},
        {12, 10, 4, {{P::AllWrong, 0}}, "ctx12_tok10_k4_aw"},
        {12, 10, 4, {{P::AllCorrect, 0}, {P::Partial, 2}, {P::AllWrong, 0}, {P::AllCorrect, 0}},
         "ctx12_tok10_k4_mix"},
        {12, 10, 8, {{P::AllCorrect, 0}}, "ctx12_tok10_k8_ac"},
        {12, 10, 2, {{P::Partial, 1}}, "ctx12_tok10_k2_p1"},
        {12, 9, 4, {{P::AllCorrect, 0}}, "ctx12_tok9_k4_ac"},
        {12, 8, 4, {{P::AllCorrect, 0}}, "ctx12_tok8_k4_ac"},
        {12, 8, 2, {{P::Partial, 1}}, "ctx12_tok8_k2_p1"},
        {13, 11, 4, {{P::AllCorrect, 0}}, "ctx13_tok11_k4_ac"},
        {16, 14, 4, {{P::AllCorrect, 0}}, "ctx16_tok14_k4_ac"},
        {16, 13, 4, {{P::Partial, 3}}, "ctx16_tok13_k4_p3"},
        {20, 18, 8, {{P::AllCorrect, 0}}, "ctx20_tok18_k8_ac"},
        {20, 18, 8, {{P::Partial, 2}, {P::AllCorrect, 0}}, "ctx20_tok18_k8_mix"},
        {12, 11, 4, {{P::AllCorrect, 0}}, "ctx12_tok11_k4_ac"},  // maxTokens=maxCtx-prompt+1
        {12, 11, 4, {{P::Partial, 2}}, "ctx12_tok11_k4_p2"},
    };
    bool ok = true;
    std::string why;
    std::string info;
    std::size_t totalBudgetRounds = 0;
    for (const Case& c : cases) {
        Qwen4expSession gS, sS;
        engine::Qwen4expGenerateResult g;
        if (!openFresh(fx, sm.plan, c.maxCtx, gS, err) ||
            !openFresh(fx, sm.plan, c.maxCtx, sS, err)) {
            ok = false;
            why = err;
            break;
        }
        HybridStatus st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan,
                                                    sm.weights, gS, prompt.data(), 2, eosId,
                                                    c.maxTokens, true, g);
        bool caseOk = true;
        std::string cw;
        engine::Qwen4expSpecResult out;
        std::size_t budgetRounds = 0;
        std::size_t emptyRounds = 0;
        if (!st.ok()) {
            caseOk = false;
            cw = "G10 generate: " + st.message;
        } else if (g.tokens.size() != c.maxTokens || g.finish_reason != "length") {
            caseOk = false;
            cw = "G10 参照异常: tokens=" + std::to_string(g.tokens.size());
        } else {
            engine::ScriptedDraftSource src(std::string("scripted/") + c.label, g.tokens, c.k,
                                            c.schedule, 2);
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = c.k;
            cfg.collect_step_logits = true;
            cfg.collect_rounds = true;
            const HybridStatus sst = engine::generate_qwen4exp_spec(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, sS, prompt.data(), 2, eosId,
                c.maxTokens, &src, cfg, out);
            if (!sst.ok()) {
                caseOk = false;
                cw = "spec: " + sst.message;
            } else if (out.tokens != g.tokens) {
                caseOk = false;
                cw = "tokens != G10（spec " + std::to_string(out.tokens.size()) + " vs G10 " +
                     std::to_string(g.tokens.size()) + "）";
            } else if (out.finish_reason != g.finish_reason) {
                caseOk = false;
                cw = "finish_reason";
            } else if (sS.position != gS.position) {
                caseOk = false;
                cw = "position " + std::to_string(sS.position) + " != G10 " +
                     std::to_string(gS.position);
            } else if (sS.tokens_seen != gS.tokens_seen) {
                caseOk = false;
                cw = "tokens_seen 不同（len " + std::to_string(sS.tokens_seen.size()) + " vs " +
                     std::to_string(gS.tokens_seen.size()) + "）";
            } else if (sS.tokens_seen.size() != sS.position ||
                       sS.tokens_seen.size() != prompt.size() + c.maxTokens - 1) {
                caseOk = false;
                cw = "tokens_seen 长度应 = prompt + max_tokens - 1（G10 末 token 不消费）";
            } else {
                std::string lw;
                if (!stepLogitsEqual(out.step_logits, g.step_logits, vocab, lw)) {
                    caseOk = false;
                    cw = lw;
                }
            }
            if (caseOk) {
                std::string sw;
                if (!sessionStateEqual(sS, gS, sw)) {
                    caseOk = false;
                    cw = "终态: " + sw;
                }
            }
            if (caseOk) {
                std::uint32_t emitted = 0;
                for (const auto& rec : out.rounds) {
                    if (rec.budget_stop) ++budgetRounds;
                    if (rec.draft_len == 0) ++emptyRounds;
                    if (rec.accepted != rec.first_mismatch ||
                        rec.replayed != rec.accepted - (rec.budget_stop ? 1u : 0u) ||
                        rec.emitted != rec.accepted + (rec.correction_emitted ? 1u : 0u) ||
                        rec.position_before != prompt.size() + emitted) {
                        caseOk = false;
                        cw = "round 字段自洽失败（accepted=" + std::to_string(rec.accepted) +
                             " budget=" + std::to_string(rec.budget_stop) +
                             " replayed=" + std::to_string(rec.replayed) + " emitted=" +
                             std::to_string(rec.emitted) + "）";
                        break;
                    }
                    if (rec.budget_stop) {
                        const std::uint32_t emittedAccepted =
                            rec.emitted - (rec.correction_emitted ? 1u : 0u);
                        if (emittedAccepted > rec.accepted) {
                            caseOk = false;
                            cw = "budget_stop emitted 超过 accepted";
                            break;
                        }
                    }
                    emitted += rec.emitted;
                }
                if (caseOk && (emitted != c.maxTokens ||
                               out.stats.accepted_tokens + out.stats.correction_tokens != c.maxTokens ||
                               out.stats.rounds != out.rounds.size())) {
                    caseOk = false;
                    cw = "emitted/stats 合计 != max_tokens";
                }
            }
        }
        totalBudgetRounds += budgetRounds;
        if (!caseOk) {
            ok = false;
            why = std::string(c.label) + ": " + cw;
        } else {
            info += std::string(info.empty() ? "" : "; ") + c.label + "(rounds=" +
                    std::to_string(out.rounds.size()) + ",budget=" + std::to_string(budgetRounds) +
                    ",empty=" + std::to_string(emptyRounds) + ",pos=" + std::to_string(sS.position) +
                    ")";
        }
        engine::release_qwen4exp_session(fx.pool, &sS);
        engine::release_qwen4exp_session(fx.pool, &gS);
        if (!ok) break;
    }
    // 超容量（max_tokens 需要消费超过 max_ctx）：G10 与投机同样 CapacityExceeded；
    // 失败前 emitted tokens、position、tokens_seen 前缀一致。
    if (ok) {
        const std::uint32_t maxCtx = 12, maxTokens = 13;
        Qwen4expSession gS, sS;
        engine::Qwen4expGenerateResult g;
        if (!openFresh(fx, sm.plan, maxCtx, gS, err) || !openFresh(fx, sm.plan, maxCtx, sS, err)) {
            ok = false;
            why = err;
        } else {
            HybridStatus st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan,
                                                        sm.weights, gS, prompt.data(), 2, eosId,
                                                        maxTokens, true, g);
            engine::ScriptedDraftSource src(
                "scripted/overflow", g.tokens, 4,
                engine::DraftInjection{engine::DraftInjection::Pattern::AllCorrect, 0}, 2);
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = 4;
            cfg.collect_step_logits = true;
            engine::Qwen4expSpecResult out;
            const HybridStatus sst = engine::generate_qwen4exp_spec(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, sS, prompt.data(), 2, eosId,
                maxTokens, &src, cfg, out);
            if (st.code != engine::HybridCode::CapacityExceeded ||
                sst.code != engine::HybridCode::CapacityExceeded) {
                ok = false;
                why = std::string("超容量应双方 CapacityExceeded（G10=") +
                      engine::to_string(st.code) + " spec=" + engine::to_string(sst.code) + "）";
            } else if (g.tokens != out.tokens) {
                ok = false;
                why = "超容量前 emitted tokens 不同（" + std::to_string(out.tokens.size()) + " vs " +
                      std::to_string(g.tokens.size()) + "）";
            } else if (gS.position != sS.position || gS.tokens_seen != sS.tokens_seen) {
                ok = false;
                why = "超容量后 position/tokens_seen 不同";
            } else {
                info += "; ctx12_tok13_overflow(CapacityExceeded 同点、tokens 前缀一致、pos=" +
                        std::to_string(sS.position) + ")";
            }
        }
        engine::release_qwen4exp_session(fx.pool, &sS);
        engine::release_qwen4exp_session(fx.pool, &gS);
    }
    if (ok) {
        info += "；全部 == G10（tokens + step_logits 逐位 + 终态全缓冲含 tokens_seen 逐位），"
                "budget_stop 轮合计=" + std::to_string(totalBudgetRounds);
    }
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// 7d) 全对模式连续 bonus 链独立长跑（找茬 N4；scripted 源全对 × 32+ 步）
// ---------------------------------------------------------------------------

void testSynthAllCorrectBonusChain() {
    const std::string name = "synth_all_correct_bonus_chain";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosId = hp.eos_id;
    const std::vector<std::int32_t> prompt = {3, 17};
    SpecEnvGuard envGuard;
    setSpecEnv("1");
    struct Case {
        std::uint32_t maxCtx;
        std::uint32_t steps;
        std::uint32_t k;
        const char* label;
    };
    // 40 步全对（k=4：8 轮连续 bonus）；紧 ctx（max_ctx=40, steps=38：末轮 budget_stop）；
    // k=8 38 步（末轮 budget_stop）。
    const std::vector<Case> cases = {
        {512, 40, 4, "all_correct_40_k4"},
        {42, 40, 4, "all_correct_40_k4_ctx42"},
        {40, 38, 4, "all_correct_38_k4_ctx40_budget"},
        {512, 38, 8, "all_correct_38_k8_budget"},
    };
    bool ok = true;
    std::string why;
    std::string info;
    for (const Case& c : cases) {
        Qwen4expSession gS, specS, refS;
        engine::Qwen4expGenerateResult g;
        StepResult ref;
        bool caseOk = openFresh(fx, sm.plan, c.maxCtx, gS, err) &&
                      openFresh(fx, sm.plan, c.maxCtx, specS, err) &&
                      openFresh(fx, sm.plan, c.maxCtx, refS, err);
        std::string cw;
        if (!caseOk) {
            cw = err.empty() ? "open 失败" : err;
        }
        if (caseOk) {
            HybridStatus st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan,
                                                        sm.weights, gS, prompt.data(), 2, eosId,
                                                        c.steps, true, g);
            if (!st.ok() || g.tokens.size() != c.steps) {
                caseOk = false;
                cw = "G10 参照失败: " + st.message;
            }
        }
        if (caseOk && !runStepwise(fx, sm, refS, prompt, c.steps, eosId, ref, err)) {
            caseOk = false;
            cw = err;
        }
        engine::Qwen4expSpecResult out;
        if (caseOk) {
            engine::ScriptedDraftSource src("scripted/all_correct", g.tokens, c.k,
                                            engine::DraftInjection{engine::DraftInjection::Pattern::AllCorrect, 0},
                                            2);
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = c.k;
            cfg.collect_step_logits = true;
            cfg.collect_rounds = true;
            const HybridStatus sst = engine::generate_qwen4exp_spec(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, specS, prompt.data(), 2, eosId,
                c.steps, &src, cfg, out);
            if (!sst.ok()) {
                caseOk = false;
                cw = "spec: " + sst.message;
            }
        }
        std::size_t bonusRounds = 0, budgetRounds = 0;
        if (caseOk) {
            if (out.tokens != g.tokens || out.tokens != ref.tokens) {
                caseOk = false;
                cw = "tokens != G10/逐步";
            } else if (out.finish_reason != "length") {
                caseOk = false;
                cw = "finish_reason";
            } else {
                std::string lw;
                if (!stepLogitsEqual(out.step_logits, g.step_logits, vocab, lw) ||
                    !stepLogitsEqual(out.step_logits, ref.logits, vocab, lw)) {
                    caseOk = false;
                    cw = lw;
                }
            }
            if (caseOk) {
                std::string sw;
                if (!sessionStateEqual(specS, gS, sw) || !sessionStateEqual(specS, refS, sw)) {
                    caseOk = false;
                    cw = "终态: " + sw;
                }
            }
            if (caseOk) {
                for (const auto& rec : out.rounds) {
                    if (rec.budget_stop) ++budgetRounds;
                    if (rec.accepted != rec.draft_len || rec.first_mismatch != rec.draft_len ||
                        rec.replayed != rec.accepted - (rec.budget_stop ? 1u : 0u)) {
                        caseOk = false;
                        cw = "全对轮应 accepted==first_mismatch==draft_len（round accepted=" +
                             std::to_string(rec.accepted) + " draft_len=" +
                             std::to_string(rec.draft_len) + "）";
                        break;
                    }
                    if (rec.correction_emitted) {
                        ++bonusRounds;
                        const std::uint32_t idx = rec.position_before - 2 + rec.accepted;
                        if (idx >= g.tokens.size() || rec.correction_token != g.tokens[idx]) {
                            caseOk = false;
                            cw = "bonus 链 token != G10 下一步";
                            break;
                        }
                    }
                }
                if (caseOk && out.rounds.size() < 5) {
                    caseOk = false;
                    cw = "轮数过少（bonus 链未形成）";
                }
                if (caseOk && out.stats.bonus_tokens != bonusRounds) {
                    caseOk = false;
                    cw = "stats.bonus_tokens != 实际 bonus 轮数";
                }
            }
        }
        if (!caseOk) {
            ok = false;
            why = std::string(c.label) + ": " + cw;
        } else {
            info += std::string(info.empty() ? "" : "; ") + c.label + "(rounds=" +
                    std::to_string(out.rounds.size()) + ",bonus=" + std::to_string(bonusRounds) +
                    ",budget=" + std::to_string(budgetRounds) + ",pos=" +
                    std::to_string(specS.position) + ")";
        }
        engine::release_qwen4exp_session(fx.pool, &refS);
        engine::release_qwen4exp_session(fx.pool, &specS);
        engine::release_qwen4exp_session(fx.pool, &gS);
        if (!ok) break;
    }
    if (ok) info += "；全对连续 bonus 链 tokens + step_logits 逐位 + 终态全缓冲逐位 == G10/逐步";
    report(name, ok, why, ok ? info : "");
}

// ---------------------------------------------------------------------------
// 7e) eos 复合路径（找茬 N3）：eos 出现在草稿匹配中途 → 中途截断 → 重放末步
//     argmax 恰为 eos → 二次停止（整体 == G10）
// ---------------------------------------------------------------------------

void testSynthEosMidDraft() {
    const std::string name = "synth_eos_mid_draft_truncation";
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    sm.max_ctx = kMaxCtx;
    const auto& hp = sm.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosNatural = hp.eos_id;
    const std::vector<std::int32_t> prompt = {3, 17};
    constexpr std::uint32_t kN = 8;
    constexpr std::uint32_t k = 4;
    StepResult ref;
    Qwen4expSession refS;
    if (!openFresh(fx, sm.plan, kMaxCtx, refS, err) ||
        !runStepwise(fx, sm, refS, prompt, kN, eosNatural, ref, err)) {
        report(name, false, err);
        return;
    }
    SpecEnvGuard envGuard;
    setSpecEnv("1");
    bool ok = true;
    std::string why;
    std::string info;
    // eos 取 ref.tokens[2]（第 3 个生成 token）：草稿 D[0..3] 全对，但位置 2 的 argmax 是 eos
    // → 中途截断 accepted=2（< first_mismatch=4）→ commit 重放 2 步 → 位置 p+2 精确 logits
    // 的 argmax 仍是同一个 eos → eos_at_bonus → 停（不产出、不消费 eos）。
    // 另测 eos=ref.tokens[0]：首位置即 eos（s=0，last_logits 的 argmax 恰为 eos）。
    // eos 位置取「该 token 首次出现的位置」（合成贪心链可能有重复 token，取首次出现处
    // 才是 G10 会停下的位置）：在 1..k-1 里选一个此前未出现的下标（草稿匹配中途）。
    std::vector<std::uint32_t> eosIdxs;
    for (std::uint32_t i = 1; i < k; ++i) {
        bool unique = true;
        for (std::uint32_t j = 0; j < i; ++j) {
            if (ref.tokens[j] == ref.tokens[i]) unique = false;
        }
        if (unique) {
            eosIdxs.push_back(i);
            break;
        }
    }
    eosIdxs.push_back(0);
    for (std::uint32_t eosIdx : eosIdxs) {
        const std::int32_t eosHere = ref.tokens[eosIdx];
        Qwen4expSession gS, sS;
        engine::Qwen4expGenerateResult g;
        bool caseOk = openFresh(fx, sm.plan, kMaxCtx, gS, err) &&
                      openFresh(fx, sm.plan, kMaxCtx, sS, err);
        std::string cw;
        if (!caseOk) cw = err;
        if (caseOk) {
            const HybridStatus st = engine::generate_qwen4exp(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, gS, prompt.data(), 2, eosHere,
                kN, true, g);
            if (!st.ok()) {
                caseOk = false;
                cw = "G10: " + st.message;
            }
        }
        engine::Qwen4expSpecResult out;
        if (caseOk) {
            engine::ScriptedDraftSource src(
                "scripted/eos_mid", ref.tokens, k,
                engine::DraftInjection{engine::DraftInjection::Pattern::AllCorrect, 0}, 2);
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = k;
            cfg.collect_step_logits = true;
            cfg.collect_rounds = true;
            const HybridStatus sst = engine::generate_qwen4exp_spec(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, sS, prompt.data(), 2, eosHere,
                kN, &src, cfg, out);
            if (!sst.ok()) {
                caseOk = false;
                cw = "spec: " + sst.message;
            }
        }
        if (caseOk) {
            if (g.finish_reason != "eos" || g.tokens.size() != eosIdx) {
                caseOk = false;
                cw = "G10 eos 参照异常";
            } else if (out.finish_reason != "eos" || out.tokens != g.tokens) {
                caseOk = false;
                cw = "eos: tokens/finish 与 G10 不符";
            } else {
                std::string lw;
                if (!stepLogitsEqual(out.step_logits, g.step_logits, vocab, lw)) {
                    caseOk = false;
                    cw = "eos: " + lw;
                }
            }
            if (caseOk) {
                std::string sw;
                if (!sessionStateEqual(sS, gS, sw)) {
                    caseOk = false;
                    cw = "eos: 终态 != G10: " + sw;
                }
            }
            if (caseOk) {
                if (out.rounds.size() != 1) {
                    caseOk = false;
                    cw = "应恰好 1 轮";
                } else {
                    const auto& rec = out.rounds[0];
                    if (rec.draft_len != k || rec.first_mismatch != k || rec.accepted != eosIdx ||
                        !rec.correction_is_eos || rec.correction_emitted ||
                        rec.correction_token != eosHere ||
                        rec.replayed != eosIdx || rec.emitted != eosIdx ||
                        rec.position_after != prompt.size() + eosIdx ||
                        sS.position != prompt.size() + eosIdx) {
                        caseOk = false;
                        cw = "eos 轮字段不符（accepted=" + std::to_string(rec.accepted) +
                             " m=" + std::to_string(rec.first_mismatch) + " replayed=" +
                             std::to_string(rec.replayed) + " isEos=" +
                             std::to_string(rec.correction_is_eos) + "）";
                    }
                }
            }
        }
        if (ok && !caseOk) {
            ok = false;
            why = "eos_idx=" + std::to_string(eosIdx) + ": " + cw;
        } else if (caseOk) {
            info += std::string(info.empty() ? "" : "; ") + "eos_idx=" + std::to_string(eosIdx) +
                    "(tokens=" + std::to_string(out.tokens.size()) + ", step_logits=" +
                    std::to_string(out.step_logits.size()) + ", accepted=" +
                    std::to_string(out.rounds[0].accepted) + ", replayed=" +
                    std::to_string(out.rounds[0].replayed) + ")";
        }
        engine::release_qwen4exp_session(fx.pool, &sS);
        engine::release_qwen4exp_session(fx.pool, &gS);
        if (!ok) break;
    }
    if (ok) info += "；草稿中途 eos 截断 → 重放末步 argmax 仍为 eos → 二次停止，== G10（token + 逐位 logits + 终态）";
    report(name, ok, why, ok ? info : "");
    engine::release_qwen4exp_session(fx.pool, &refS);
}

// ---------------------------------------------------------------------------
// 8) 真实主模型（门控：模型/spec 缺失即 SKIP）
// ---------------------------------------------------------------------------

void testReal(const std::string& specPath, const std::string& modelDir) {
    const char* names[3] = {"real_k_batch_vs_stepwise", "real_all_correct_bonus_chain",
                            "real_128_step_hard_gate"};
    auto skipAll = [&](const std::string& why) {
        for (const char* n : names) skip(n, why);
    };
    auto failAll = [&](const std::string& why) {
        for (const char* n : names) report(n, false, why);
    };
    std::error_code ec;
    if (!std::filesystem::is_directory(modelDir, ec) || ec) {
        skipAll("模型目录不存在: " + modelDir);
        return;
    }
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        skipAll("spec.json 不存在: " + specPath);
        return;
    }
    Fx fx;
    if (!fx.device.available()) {
        skipAll("设备不可用");
        return;
    }
    Qwen4expPlan plan;
    Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        failAll("spec 加载失败: " + std::string(engine::to_string(pst.code)) + " " + pst.message);
        return;
    }
    const auto& hp = plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::int32_t eosId = hp.eos_id;
    engine::Qwen4expWeights weights;
    HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, modelDir, weights);
    if (!st.ok()) {
        failAll("权重加载失败: " + st.message);
        return;
    }
    const double loadDone = nowSec();
    std::string err;

    // ---- 1) real_k_batch_vs_stepwise：k=6/7/8，T=k 批量 vs k 次 T=1（+续 1 token）----
    {
        const std::string name = "real_k_batch_vs_stepwise";
        const std::int32_t promptTok = 14556;  // "hello"
        const std::vector<std::int32_t> toks = {220, 11, 353, 599, 14556, 1814, 1204, 513};
        const std::int32_t extra = 488;
        bool ok = true;
        std::string why;
        std::string info;
        const double t0 = nowSec();
        for (std::uint32_t k : {6u, 7u, 8u}) {
            Qwen4expSession sa, sb;
            TBufs tb(fx.pool);
            Buf la, lb;
            const bool setup = engine::open_qwen4exp_session(fx.pool, plan, 4096, sa).ok() &&
                               engine::open_qwen4exp_session(fx.pool, plan, 4096, sb).ok() &&
                               tb.allocFloats(static_cast<std::uint64_t>(k) * vocab, la, err) &&
                               tb.allocFloats(vocab, lb, err);
            if (!setup) {
                ok = false;
                why = "k=" + std::to_string(k) + " setup 失败";
                engine::release_qwen4exp_session(fx.pool, &sb);
                engine::release_qwen4exp_session(fx.pool, &sa);
                break;
            }
            st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, sa,
                                                 &promptTok, 1, la.id);
            if (st.ok()) {
                st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, sb,
                                                     &promptTok, 1, lb.id);
            }
            std::vector<std::vector<float>> rowsB;
            if (st.ok()) {
                st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, sa,
                                                     toks.data(), k, la.id);
            }
            for (std::uint32_t j = 0; j < k && st.ok(); ++j) {
                st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, sb,
                                                     &toks[j], 1, lb.id);
                rowsB.push_back(copyRow(lb, 0, vocab));
            }
            if (!st.ok()) {
                ok = false;
                why = "k=" + std::to_string(k) + " append: " + st.message;
            } else {
                std::size_t bitDiffs = 0, argDiffs = 0;
                double maxAbs = 0.0;
                for (std::uint32_t j = 0; j < k; ++j) {
                    const float* ra = static_cast<const float*>(la.ptr) + j * vocab;
                    const std::vector<float>& rb = rowsB[j];
                    if (argmaxHost(ra, vocab) != argmaxHost(rb.data(), vocab)) ++argDiffs;
                    if (!bitsEqual(ra, rb.data(), vocab)) {
                        ++bitDiffs;
                        for (std::size_t i = 0; i < vocab; ++i) {
                            maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(ra[i]) -
                                                                static_cast<double>(rb[i])));
                        }
                    }
                }
                std::vector<float> rowExtraA, rowExtraB;
                st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, sa,
                                                     &extra, 1, la.id);
                if (st.ok()) rowExtraA = copyRow(la, 0, vocab);
                if (st.ok()) {
                    st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights,
                                                         sb, &extra, 1, lb.id);
                    if (st.ok()) rowExtraB = copyRow(lb, 0, vocab);
                }
                if (!st.ok()) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " extra: " + st.message;
                } else {
                    if (argmaxHost(rowExtraA.data(), vocab) != argmaxHost(rowExtraB.data(), vocab)) {
                        ++argDiffs;
                    }
                    if (!bitsEqual(rowExtraA.data(), rowExtraB.data(), vocab)) {
                        ++bitDiffs;
                        for (std::size_t i = 0; i < vocab; ++i) {
                            maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(rowExtraA[i]) -
                                                                static_cast<double>(rowExtraB[i])));
                        }
                    }
                    std::string sw;
                    const bool stateEq = sessionStateEqualSemantic(sa, sb, plan, sw);
                    if (argDiffs != 0) {
                        ok = false;
                        why = "k=" + std::to_string(k) + ": argmax 不一致 " +
                              std::to_string(argDiffs) + " 处";
                    } else if (bitDiffs == 0 && !stateEq) {
                        ok = false;
                        why = "k=" + std::to_string(k) + ": logits 逐位一致但状态不一致: " + sw;
                    }
                    char buf[220];
                    std::snprintf(buf, sizeof(buf),
                                  "k=%u bitwise_diffs=%zu max_abs=%.3g argmax_diffs=%zu state_eq=%d",
                                  k, bitDiffs, maxAbs, argDiffs, stateEq ? 1 : 0);
                    info += std::string(info.empty() ? "" : "; ") + buf;
                }
            }
            engine::release_qwen4exp_session(fx.pool, &sb);
            engine::release_qwen4exp_session(fx.pool, &sa);
            if (!ok) break;
        }
        if (ok) {
            info += "; 耗时=" + std::to_string(nowSec() - t0) + "s";
        }
        report(name, ok, why, ok ? info : "");
    }

    // ---- 1b) real_all_correct_bonus_chain：真模型全对源连续 bonus 链独立长跑
    //          （38 步 ≥32，k=4；max_ctx=40 紧上下文：7 轮连续 bonus + 末轮 budget_stop，
    //          覆盖「max_tokens 顶到某轮 accepted 恰好填满预算」的真模型联合边界）----
    {
        const std::string name = "real_all_correct_bonus_chain";
        const std::int32_t promptTok = 14556;  // "hello"
        constexpr std::uint32_t kN = 38;
        constexpr std::uint32_t k = 4;
        constexpr std::uint32_t kRealCtx = 40;  // prompt(1)+kN=39 ≤ 40（slack 1）
        const double t0 = nowSec();
        Qwen4expSession gS, sS;
        engine::Qwen4expGenerateResult g;
        bool ok = engine::open_qwen4exp_session(fx.pool, plan, kRealCtx, gS).ok() &&
                  engine::open_qwen4exp_session(fx.pool, plan, kRealCtx, sS).ok();
        std::string why;
        if (!ok) why = "open 会话失败";
        if (ok) {
            st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, plan, weights, gS,
                                           &promptTok, 1, eosId, kN, true, g);
            if (!st.ok()) {
                ok = false;
                why = "G10: " + st.message;
            } else if (g.tokens.size() != kN || g.finish_reason != "length") {
                ok = false;
                why = "G10 40 步参照异常";
            }
        }
        const double refSec = nowSec() - t0;
        std::string info;
        engine::Qwen4expSpecResult out;
        if (ok) {
            engine::ScriptedDraftSource src(
                "scripted/real40_all_correct", g.tokens, k,
                engine::DraftInjection{engine::DraftInjection::Pattern::AllCorrect, 0}, 1);
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = k;
            cfg.collect_step_logits = true;
            cfg.collect_rounds = true;
            SpecEnvGuard envGuard;
            setSpecEnv("1");
            const double ts0 = nowSec();
            st = engine::generate_qwen4exp_spec(fx.cache, fx.queues, fx.pool, plan, weights, sS,
                                                &promptTok, 1, eosId, kN, &src, cfg, out);
            const double specSec = nowSec() - ts0;
            if (!st.ok()) {
                ok = false;
                why = "spec: " + st.message;
            } else if (out.tokens != g.tokens || out.finish_reason != "length") {
                ok = false;
                why = "40 步 tokens != G10";
            }
            std::size_t bonusRounds = 0;
            if (ok) {
                std::string lw;
                if (!stepLogitsEqual(out.step_logits, g.step_logits, vocab, lw)) {
                    ok = false;
                    why = "40 步 " + lw;
                }
            }
            if (ok) {
                std::string sw;
                if (!sessionStateEqual(sS, gS, sw)) {
                    ok = false;
                    why = "终态 != G10: " + sw;
                }
            }
            if (ok) {
                for (const auto& rec : out.rounds) {
                    if (rec.accepted != rec.draft_len || rec.first_mismatch != rec.draft_len) {
                        ok = false;
                        why = "全对轮应 accepted==first_mismatch==draft_len（accepted=" +
                              std::to_string(rec.accepted) + " draft_len=" +
                              std::to_string(rec.draft_len) + "）";
                        break;
                    }
                    if (rec.correction_emitted) {
                        ++bonusRounds;
                        const std::uint32_t idx = rec.position_before - 1 + rec.accepted;
                        if (idx >= g.tokens.size() || rec.correction_token != g.tokens[idx]) {
                            ok = false;
                            why = "bonus 链 token != G10 下一步";
                            break;
                        }
                    }
                }
                if (ok && bonusRounds < 7) {
                    ok = false;
                    why = "bonus 轮数过少: " + std::to_string(bonusRounds);
                }
                if (ok && out.stats.bonus_tokens != bonusRounds) {
                    ok = false;
                    why = "stats.bonus_tokens 不符";
                }
            }
            if (ok && out.stats.bonus_tokens != bonusRounds) {
                ok = false;
                why = "stats.bonus_tokens 不符";
            }
            if (ok) {
                std::size_t budgetRounds = 0;
                for (const auto& rec : out.rounds) {
                    if (rec.budget_stop) ++budgetRounds;
                }
                if (budgetRounds == 0) {
                    ok = false;
                    why = "紧 ctx 末轮应触发 budget_stop";
                } else if (sS.position != 1 + kN - 1) {
                    ok = false;
                    why = "终态 position 应 = prompt+max_tokens-1（实际 " +
                          std::to_string(sS.position) + "）";
                } else {
                    char buf[360];
                    std::snprintf(buf, sizeof(buf),
                                  "tokens=38/38，step_logits=38 行逐位一致，终态全缓冲含 tokens_seen 逐位一致"
                                  "（position=%u）；rounds=%zu，bonus_rounds=%zu，budget_stop=%zu，"
                                  "replay_steps=%llu；G10_ref=%.1fs spec=%.1fs",
                                  sS.position, out.rounds.size(), bonusRounds, budgetRounds,
                                  static_cast<unsigned long long>(out.stats.replay_steps), refSec,
                                  specSec);
                    info = buf;
                }
            }
        }
        report(name, ok, why, ok ? info : "");
        engine::release_qwen4exp_session(fx.pool, &sS);
        engine::release_qwen4exp_session(fx.pool, &gS);
    }

    // ---- 2) real_128_step_hard_gate：投机循环（混合三模式）vs G10 直接 greedy 128 步 ----
    {
        const std::string name = "real_128_step_hard_gate";
        const std::int32_t promptTok = 14556;  // "hello"
        constexpr std::uint32_t kN = 128;
        constexpr std::uint32_t k = 4;
        const double t0 = nowSec();
        Qwen4expSession sRef, sSpec;
        bool ok = engine::open_qwen4exp_session(fx.pool, plan, 4096, sRef).ok() &&
                  engine::open_qwen4exp_session(fx.pool, plan, 4096, sSpec).ok();
        std::string why;
        if (!ok) why = "open 会话失败";
        engine::Qwen4expGenerateResult g;
        if (ok) {
            st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, plan, weights, sRef,
                                           &promptTok, 1, eosId, kN, true, g);
            if (!st.ok()) {
                ok = false;
                why = "G10 generate: " + st.message;
            } else if (g.tokens.size() != kN || g.finish_reason != "length") {
                ok = false;
                why = "G10 128 步参照异常: tokens=" + std::to_string(g.tokens.size()) + " finish=" +
                      g.finish_reason;
            }
        }
        const double refSec = nowSec() - t0;
        std::string info;
        if (ok) {
            using P = engine::DraftInjection::Pattern;
            const std::vector<engine::DraftInjection> schedule = {
                {P::AllCorrect, 0}, {P::AllCorrect, 0}, {P::Partial, 2}, {P::AllCorrect, 0},
                {P::AllWrong, 0},   {P::AllCorrect, 0}, {P::Partial, 1}, {P::AllCorrect, 0}};
            engine::ScriptedDraftSource src("scripted/real128", g.tokens, k, schedule, 1);
            engine::Qwen4expSpecConfig cfg;
            cfg.block_len = k;
            cfg.collect_step_logits = true;
            cfg.collect_rounds = true;
            SpecEnvGuard envGuard;
            setSpecEnv("1");
            engine::Qwen4expSpecResult out;
            const double ts0 = nowSec();
            st = engine::generate_qwen4exp_spec(fx.cache, fx.queues, fx.pool, plan, weights, sSpec,
                                                &promptTok, 1, eosId, kN, &src, cfg, out);
            const double specSec = nowSec() - ts0;
            if (!st.ok()) {
                ok = false;
                why = "spec generate: " + st.message;
            } else if (!out.spec_active || out.finish_reason != "length") {
                ok = false;
                why = "spec active/finish_reason 异常";
            } else if (out.tokens != g.tokens) {
                ok = false;
                std::size_t firstDiff = 0;
                for (; firstDiff < out.tokens.size() && firstDiff < g.tokens.size(); ++firstDiff) {
                    if (out.tokens[firstDiff] != g.tokens[firstDiff]) break;
                }
                why = "128 步 token 序列 != G10 greedy（首差 idx=" + std::to_string(firstDiff) +
                      " size=" + std::to_string(out.tokens.size()) + "）";
            }
            std::size_t m0Rounds = 0, partialRounds = 0, fullBonusRounds = 0;
            if (ok) {
                std::string lw;
                if (!stepLogitsEqual(out.step_logits, g.step_logits, vocab, lw)) {
                    ok = false;
                    why = "128 步 " + lw;
                }
            }
            if (ok) {
                std::string sw;
                if (!sessionStateEqual(sSpec, sRef, sw)) {
                    ok = false;
                    why = "128 步终态 != G10: " + sw;
                }
            }
            if (ok) {
                std::uint32_t emittedSoFar = 0;
                for (std::size_t r = 0; r < out.rounds.size() && ok; ++r) {
                    const auto& rec = out.rounds[r];
                    const engine::DraftInjection& inj = schedule[r % schedule.size()];
                    const std::uint32_t expectM =
                        (inj.pattern == P::AllWrong)
                            ? 0u
                            : std::min(inj.partial_m == 0 ? rec.draft_len : inj.partial_m,
                                       rec.draft_len);
                    if (rec.first_mismatch != expectM) {
                        ok = false;
                        why = "round " + std::to_string(r) + " first_mismatch=" +
                              std::to_string(rec.first_mismatch) + " 期望 " + std::to_string(expectM);
                        break;
                    }
                    if (rec.accepted != rec.first_mismatch ||
                        rec.replayed != rec.accepted - (rec.budget_stop ? 1u : 0u) ||
                        rec.emitted != rec.accepted + (rec.correction_emitted ? 1u : 0u)) {
                        ok = false;
                        why = "round " + std::to_string(r) + " 字段自洽失败";
                        break;
                    }
                    if (rec.correction_emitted) {
                        const std::uint32_t idx = emittedSoFar + rec.accepted;
                        if (idx >= g.tokens.size() || rec.correction_token != g.tokens[idx]) {
                            ok = false;
                            why = "round " + std::to_string(r) + " 纠正/bonus token != G10 下一步";
                            break;
                        }
                    }
                    if (rec.first_mismatch == 0) ++m0Rounds;
                    else if (rec.first_mismatch < rec.draft_len) ++partialRounds;
                    else if (rec.correction_emitted) ++fullBonusRounds;
                    emittedSoFar += rec.emitted;
                }
                if (ok && emittedSoFar != kN) {
                    ok = false;
                    why = "rounds emitted 合计 != 128";
                }
                if (ok && (m0Rounds == 0 || partialRounds == 0 || fullBonusRounds == 0)) {
                    ok = false;
                    why = "三模式未全部出现: m0=" + std::to_string(m0Rounds) + " partial=" +
                          std::to_string(partialRounds) + " full_bonus=" +
                          std::to_string(fullBonusRounds);
                }
            }
            if (ok) {
                char buf[420];
                std::snprintf(buf, sizeof(buf),
                              "tokens=128/128，step_logits=128 行逐位一致，终态全缓冲逐位一致；rounds=%zu "
                              "(all_wrong=%zu, partial=%zu, all_correct_bonus=%zu)；replay_steps=%llu；"
                              "G10_ref=%.1fs spec=%.1fs round_wall=%.1fs verify_wall=%.1fs rss=%lldMB",
                              out.rounds.size(), m0Rounds, partialRounds, fullBonusRounds,
                              static_cast<unsigned long long>(out.stats.replay_steps), refSec, specSec,
                              nowSec() - t0, out.stats.verify_wall_sec,
                              static_cast<long long>(maxRssBytes() / (1024 * 1024)));
                info = buf;
            }
        }
        report(name, ok, why, ok ? info : "");
        engine::release_qwen4exp_session(fx.pool, &sSpec);
        engine::release_qwen4exp_session(fx.pool, &sRef);
    }
    engine::release_qwen4exp_weights(fx.pool, &weights);
    (void)loadDone;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("[qwen4exp_verify_selftest] I02 verifier selftest\n");
    testScriptedSourceContract();
    testSynthThreeModes();
    testSynthRoundContract();
    testSynthBatchVsStepwiseK();
    testSynthHardGate128();
    testSynthSwitchAndFallback();
    testSynthBoundaryAndTxnTiming();
    testSynthBudgetMaxCtxBoundary();
    testSynthAllCorrectBonusChain();
    testSynthEosMidDraft();
    std::string specPath, modelDir;
    {
        if (const char* env = std::getenv("I02_SPEC")) specPath = env;
        else if (const char* env = std::getenv("G10_SPEC")) specPath = env;
        else if (const char* env = std::getenv("G09_SPEC")) specPath = env;
        else specPath = std::string(I02_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
        if (const char* env = std::getenv("I02_MODEL_DIR")) modelDir = env;
        else if (const char* env = std::getenv("G10_MODEL_DIR")) modelDir = env;
        else if (const char* env = std::getenv("G09_MODEL_DIR")) modelDir = env;
        else modelDir = I02_MODEL_DIR_DEFAULT;
    }
    testReal(specPath, modelDir);
    std::printf("[qwen4exp_verify_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
