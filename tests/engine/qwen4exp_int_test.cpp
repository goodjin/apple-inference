// tests/engine/qwen4exp_int_test.cpp —— I-int 集成自测（qwen4exp_int_selftest）。
//
// 覆盖（任务卡：六 I 分支集成 + 草稿源×验证器胶水 + 闭环对拍）：
//   A. 合成栈闭环（不依赖真模型，cfg3 三层小模型 SSM/PLE/ATTN）：
//      - synth_lookup_closed_loop：LookupDraftSource（含重复 4-gram 的 prompt）+ I02 验证器：
//        投机 token 序列/逐步 logits 逐位 == G10 greedy；有非空草稿、接受/命中观测量；
//      - synth_mtp_closed_loop：合成小侧车（与 cfg3 同几何）+ 内联 nextn 胶水（attach +
//        每次 append/commit 带 hook + 预测槽 BufferId）：== G10 greedy；空块 0、nextn 失败 0；
//      - synth_dflash_closed_loop：合成 DFlash2 权重（复用主模型 Q8_0 嵌入/输出头）+
//        层导出/特征喂入/anchor 胶水：== G10 greedy；空块 0、特征喂入 == 终态 position；
//      - synth_dflash_anchor_alignment：D[0] 语义（正确 anchor → accepted>=1）；
//        故意错位 anchor → first_mismatch==0、accepted==0、纠正 == 主模型 argmax；
//      - synth_switch_matrix：QWEN4EXP_SPEC=0/1 × 三源开关（各自 env 关/开 + 无源）：
//        关态 == G10 且源零调用；开态关源 == 单步回退（draft_calls==0）；开态开源 == 有草稿且
//        == G10；未知源名拒收；SPEC=0 不加载源。
//   B. 真模型（模型/spec 缺失即 SKIP；长对拍，02:00 后跑）：
//      - real_lookup_closed_loop：prompt "hello" 16 步 + 长 prompt（≥64 token 带重复片段）
//        16 步：投机 == G10 greedy 逐位；接受率/命中率观测量（给 I07）；
//      - real_mtp_closed_loop：prompt "hello" 16 步：== G10 greedy 逐位；接受率；
//      - real_mtp_n4_gate（I04 复审 N4 硬门）：同历史下「直接 append 带 hook」vs
//        「批量 append + commit 重放带 hook」：nextn pred 逐位一致 + nextn 槽（KV/indexer/
//        pending_h）逐字节一致 + 主状态一致；
//      - real_dflash_closed_loop：France prompt 16 步：== G10 greedy 逐位；每轮 accepted>=1
//        （anchor 口径核心断言）+ 错位 anchor 反例（first_mismatch==0）；接受率；
//      - real_multiround_roll：三源各一条 ≥4 轮连续轮转（lookup 历史滚动 / mtp pred 位置
//        推进 / dflash anchor+特征滚动），逐轮位置/特征/预测对齐。
// 功能卡不做计时结论；耗时/RSS 仅观测量。退出码：0 全过、2 用法错误、4 有失败、5 无用例。
#include "qwen4exp_int.hpp"

#include "qwen4exp.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_draft_dflash.hpp"
#include "qwen4exp_draft_lookup.hpp"
#include "qwen4exp_draft_mtp.hpp"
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
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_int_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_int_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_int_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_int_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

void info(const std::string& msg) {
    std::printf("[qwen4exp_int_selftest] INFO %s\n", msg.c_str());
}


std::string envOrDefault(const char* name, const std::string& def) {
    const char* v = std::getenv(name);
    if (v != nullptr && v[0] != '\0') return std::string(v);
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

std::int32_t argmaxVec(const float* row, std::size_t n) {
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
// MTP 合成小侧车夹具（与 cfg3 同几何；来自 I04 测试，符号加 Mtp 前缀）
// ---------------------------------------------------------------------------

struct MtpLcg {
    std::uint64_t state;
    explicit MtpLcg(std::uint64_t seed) : state(seed) {}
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
};

struct MtpSynthCfg {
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
    int idx_h = 2;
    int idx_dim = 64;
    int idx_topk = 4;
    int ratio = 4;
    int n_vocab = 64;
    int block_count = 2;  // 层 0 = recurrent（占位），层 1 = MTP ATTN
    int mtp_layer = 1;
    bool mtp_recurrent = false;  // 负例：把 MTP 层标成 recurrent
};

struct MtpTensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    int type_id;  // 0 F32, 2 Q4_0, 8 Q8_0, 30 BF16
};

struct MtpSynthWeights {
    MtpSynthCfg cfg;
    std::vector<MtpTensorSpec> specs;
    std::vector<std::vector<std::uint8_t>> blobs;
    // 参照用主机数组（F32 张量）
    std::vector<float> hnorm, enorm, hc_head_norm, hc_head_down, hc_head_up;
    std::vector<float> eh_proj, output, token_embd;
};

void mtpPutU32(std::vector<std::uint8_t>& o, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) o.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFF));
}
void mtpPutU64(std::vector<std::uint8_t>& o, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) o.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFF));
}
void mtpPutF32(std::vector<std::uint8_t>& o, float f) {
    std::uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    mtpPutU32(o, b);
}
void mtpPutStr(std::vector<std::uint8_t>& o, const std::string& s) {
    mtpPutU64(o, s.size());
    o.insert(o.end(), s.begin(), s.end());
}

std::vector<std::uint8_t> mtpGenTensor(const MtpTensorSpec& t, MtpLcg& rng, std::vector<float>* host) {
    std::uint64_t n = 1;
    for (std::uint64_t d : t.dims) n *= d;
    std::vector<std::uint8_t> out;
    if (t.type_id == 0) {
        out.resize(static_cast<std::size_t>(n * 4));
        host->resize(static_cast<std::size_t>(n));
        const bool is_norm = t.name.find("norm.weight") != std::string::npos;
        for (std::uint64_t i = 0; i < n; ++i) {
            const float v = is_norm ? (1.0f + rng.nextFloat(-0.05f, 0.05f))
                                    : rng.nextFloat(-0.15f, 0.15f);
            (*host)[static_cast<std::size_t>(i)] = v;
            std::memcpy(out.data() + i * 4, &v, 4);
        }
        return out;
    }
    if (t.type_id == 30) {
        out.resize(static_cast<std::size_t>(n * 2));
        for (std::uint64_t i = 0; i < n; ++i) {
            const float v = rng.nextFloat(-0.15f, 0.15f);
            std::uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            out[i * 2] = static_cast<std::uint8_t>((b >> 16) & 0xFF);
            out[i * 2 + 1] = static_cast<std::uint8_t>((b >> 24) & 0xFF);
        }
        return out;
    }
    if (t.type_id == 8) {
        const std::uint64_t nb = n / 32u;
        out.resize(static_cast<std::size_t>(nb * 34u));
        const std::uint16_t dbits = engine::mtp_f32_to_fp16(0.01f);
        for (std::uint64_t b = 0; b < nb; ++b) {
            std::uint8_t* p = out.data() + b * 34u;
            p[0] = static_cast<std::uint8_t>(dbits & 0xFF);
            p[1] = static_cast<std::uint8_t>(dbits >> 8);
            for (int j = 0; j < 32; ++j) {
                p[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    static_cast<int>(rng.next() % 33) - 16));
            }
        }
        return out;
    }
    if (t.type_id == 2) {
        const std::uint64_t nb = n / 32u;
        out.resize(static_cast<std::size_t>(nb * 18u));
        for (std::uint64_t b = 0; b < nb; ++b) {
            std::uint8_t* p = out.data() + b * 18u;
            const float d = rng.nextFloat(-0.05f, 0.05f);
            if (d == 0.0f) {
                p[0] = p[1] = 0;
            } else {
                const std::uint16_t dbits = engine::mtp_f32_to_fp16(d);
                p[0] = static_cast<std::uint8_t>(dbits & 0xFF);
                p[1] = static_cast<std::uint8_t>(dbits >> 8);
            }
            for (int j = 0; j < 16; ++j) p[2 + j] = static_cast<std::uint8_t>(rng.next() & 0xFF);
        }
        return out;
    }
    return out;
}

MtpSynthWeights mtpMakeSynthWeights(MtpSynthCfg c = MtpSynthCfg{}) {
    MtpSynthWeights w;
    w.cfg = c;
    const std::uint64_t ne = static_cast<std::uint64_t>(c.n_embd);
    const std::uint64_t hcDim = static_cast<std::uint64_t>(c.hc) * ne;
    const std::string p = "blk." + std::to_string(c.mtp_layer) + ".";
    auto add = [&](const std::string& name, std::vector<std::uint64_t> dims, int type_id) {
        w.specs.push_back({name, std::move(dims), type_id});
    };
    add("output.weight", {ne, static_cast<std::uint64_t>(c.n_vocab)}, 0);
    add("token_embd.weight", {ne, static_cast<std::uint64_t>(c.n_vocab)}, 0);
    add(p + "hc_attn_norm.weight", {hcDim}, 0);
    add(p + "hc_attn_down_inject.weight", {hcDim, static_cast<std::uint64_t>(c.hc_lr + c.hc)}, 8);
    add(p + "hc_attn_up.weight", {static_cast<std::uint64_t>(c.hc_lr), hcDim}, 8);
    add(p + "hc_ffn_norm.weight", {hcDim}, 0);
    add(p + "hc_ffn_down_inject.weight", {hcDim, static_cast<std::uint64_t>(c.hc_lr + c.hc)}, 2);
    add(p + "hc_ffn_up.weight", {static_cast<std::uint64_t>(c.hc_lr), hcDim}, 2);
    add(p + "ffn_gate_inp.weight", {ne, static_cast<std::uint64_t>(c.n_expert)}, 0);
    add(p + "ffn_gate_inp_shexp.weight", {ne}, 0);
    add(p + "ffn_gate_exps.weight",
        {ne, static_cast<std::uint64_t>(c.n_ff), static_cast<std::uint64_t>(c.n_expert)}, 2);
    add(p + "ffn_up_exps.weight",
        {ne, static_cast<std::uint64_t>(c.n_ff), static_cast<std::uint64_t>(c.n_expert)}, 2);
    add(p + "ffn_down_exps.weight",
        {static_cast<std::uint64_t>(c.n_ff), ne, static_cast<std::uint64_t>(c.n_expert)}, 2);
    add(p + "ffn_gate_shexp.weight", {ne, static_cast<std::uint64_t>(c.n_ff_shexp)}, 8);
    add(p + "ffn_up_shexp.weight", {ne, static_cast<std::uint64_t>(c.n_ff_shexp)}, 8);
    add(p + "ffn_down_shexp.weight", {static_cast<std::uint64_t>(c.n_ff_shexp), ne}, 8);
    add(p + "attn_q.weight", {ne, static_cast<std::uint64_t>(2 * c.n_head * c.head_dim)}, 8);
    add(p + "attn_k.weight", {ne, static_cast<std::uint64_t>(c.n_head_kv * c.head_dim)}, 8);
    add(p + "attn_v.weight", {ne, static_cast<std::uint64_t>(c.n_head_kv * c.value_length)}, 8);
    add(p + "attn_output.weight", {static_cast<std::uint64_t>(c.n_head * c.head_dim), ne}, 8);
    add(p + "attn_q_norm.weight", {static_cast<std::uint64_t>(c.head_dim)}, 0);
    add(p + "attn_k_norm.weight", {static_cast<std::uint64_t>(c.head_dim)}, 0);
    add(p + "indexer.q_proj.weight", {ne, static_cast<std::uint64_t>(c.idx_h * c.idx_dim)}, 30);
    add(p + "indexer.k_proj.weight", {ne, static_cast<std::uint64_t>(c.idx_dim)}, 30);
    add(p + "indexer.q_norm.weight", {static_cast<std::uint64_t>(c.idx_dim)}, 0);
    add(p + "indexer.k_norm.weight", {static_cast<std::uint64_t>(c.idx_dim)}, 0);
    add(p + "nextn.eh_proj.weight", {2 * ne, ne}, 0);
    add(p + "nextn.enorm.weight", {ne}, 0);
    add(p + "nextn.hnorm.weight", {hcDim}, 0);
    add(p + "nextn.hc_head_norm.weight", {hcDim}, 0);
    add(p + "nextn.hc_head_down.weight", {hcDim, static_cast<std::uint64_t>(c.hc_lr)}, 0);
    add(p + "nextn.hc_head_up.weight", {static_cast<std::uint64_t>(c.hc_lr), hcDim}, 0);
    MtpLcg rng(0x5eed1234ull);
    w.blobs.resize(w.specs.size());
    for (std::size_t i = 0; i < w.specs.size(); ++i) {
        std::vector<float> host;
        w.blobs[i] = mtpGenTensor(w.specs[i], rng, &host);
        const std::string& n = w.specs[i].name;
        if (n == p + "nextn.hnorm.weight") w.hnorm = host;
        if (n == p + "nextn.enorm.weight") w.enorm = host;
        if (n == p + "nextn.hc_head_norm.weight") w.hc_head_norm = host;
        if (n == p + "nextn.hc_head_down.weight") w.hc_head_down = host;
        if (n == p + "nextn.hc_head_up.weight") w.hc_head_up = host;
        if (n == p + "nextn.eh_proj.weight") w.eh_proj = host;
        if (n == "output.weight") w.output = host;
        if (n == "token_embd.weight") w.token_embd = host;
    }
    return w;
}

bool mtpWriteSynthSidecar(const std::string& path, const MtpSynthWeights& w, std::string* err) {
    const MtpSynthCfg& c = w.cfg;
    std::vector<std::uint8_t> o;
    o.insert(o.end(), {'G', 'G', 'U', 'F'});
    mtpPutU32(o, 3);
    mtpPutU64(o, w.specs.size());
    mtpPutU64(o, 27);
    auto kvStr = [&](const char* k, const std::string& v) {
        mtpPutStr(o, k);
        mtpPutU32(o, 8);
        mtpPutStr(o, v);
    };
    auto kvU32 = [&](const char* k, std::uint32_t v) {
        mtpPutStr(o, k);
        mtpPutU32(o, 4);
        mtpPutU32(o, v);
    };
    auto kvF32 = [&](const char* k, float v) {
        mtpPutStr(o, k);
        mtpPutU32(o, 6);
        mtpPutF32(o, v);
    };
    kvStr("general.architecture", "qwen4exp");
    kvU32("qwen4exp.block_count", static_cast<std::uint32_t>(c.block_count));
    kvU32("qwen4exp.nextn_predict_layers", 1);
    kvU32("qwen4exp.embedding_length", static_cast<std::uint32_t>(c.n_embd));
    kvU32("qwen4exp.attention.head_count", static_cast<std::uint32_t>(c.n_head));
    kvU32("qwen4exp.attention.head_count_kv", static_cast<std::uint32_t>(c.n_head_kv));
    kvU32("qwen4exp.attention.key_length", static_cast<std::uint32_t>(c.head_dim));
    kvU32("qwen4exp.attention.value_length", static_cast<std::uint32_t>(c.value_length));
    kvF32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    kvU32("qwen4exp.attention.indexer.head_count", static_cast<std::uint32_t>(c.idx_h));
    kvU32("qwen4exp.attention.indexer.key_length", static_cast<std::uint32_t>(c.idx_dim));
    kvU32("qwen4exp.attention.indexer.top_k", static_cast<std::uint32_t>(c.idx_topk));
    kvU32("qwen4exp.expert_count", static_cast<std::uint32_t>(c.n_expert));
    kvU32("qwen4exp.expert_used_count", static_cast<std::uint32_t>(c.n_expert_used));
    kvU32("qwen4exp.expert_feed_forward_length", static_cast<std::uint32_t>(c.n_ff));
    kvU32("qwen4exp.expert_shared_feed_forward_length", static_cast<std::uint32_t>(c.n_ff_shexp));
    kvU32("qwen4exp.hyper_connection.count", static_cast<std::uint32_t>(c.hc));
    kvU32("qwen4exp.hyper_connection.low_rank", static_cast<std::uint32_t>(c.hc_lr));
    kvF32("qwen4exp.rope.freq_base", 10000000.0f);
    kvU32("qwen4exp.ssm.conv_kernel", 4);
    kvU32("qwen4exp.ssm.inner_size", 16);
    kvU32("qwen4exp.ssm.state_size", 8);
    kvU32("qwen4exp.ssm.time_step_rank", 2);
    kvU32("qwen4exp.ssm.group_count", 1);
    mtpPutStr(o, "qwen4exp.attention.recurrent_layers");
    mtpPutU32(o, 9);
    mtpPutU32(o, 7);
    mtpPutU64(o, static_cast<std::uint64_t>(c.block_count));
    for (int i = 0; i < c.block_count; ++i) {
        const bool rec = (i == c.mtp_layer) ? c.mtp_recurrent : true;
        o.push_back(rec ? 1 : 0);
    }
    mtpPutStr(o, "qwen4exp.attention.compress_ratios");
    mtpPutU32(o, 9);
    mtpPutU32(o, 5);
    mtpPutU64(o, static_cast<std::uint64_t>(c.block_count));
    for (int i = 0; i < c.block_count; ++i) {
        const std::uint32_t v = (i == c.mtp_layer && !c.mtp_recurrent)
                                    ? static_cast<std::uint32_t>(c.ratio)
                                    : 0u;
        mtpPutU32(o, v);
    }
    mtpPutStr(o, "qwen4exp.rope.dimension_sections");
    mtpPutU32(o, 9);
    mtpPutU32(o, 5);
    mtpPutU64(o, 4);
    for (int v : {11, 11, 10, 0}) mtpPutU32(o, static_cast<std::uint32_t>(v));
    std::vector<std::size_t> order(w.specs.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return w.specs[a].name < w.specs[b].name; });
    std::vector<std::uint64_t> offsets(w.specs.size(), 0);
    std::uint64_t cur = 0;
    for (std::size_t idx : order) {
        cur = (cur + 31) / 32 * 32;
        offsets[idx] = cur;
        cur += w.blobs[idx].size();
    }
    for (std::size_t idx : order) {
        const MtpTensorSpec& t = w.specs[idx];
        mtpPutStr(o, t.name);
        mtpPutU32(o, static_cast<std::uint32_t>(t.dims.size()));
        for (std::uint64_t d : t.dims) mtpPutU64(o, d);
        mtpPutU32(o, static_cast<std::uint32_t>(t.type_id));
        mtpPutU64(o, offsets[idx]);
    }
    while (o.size() % 32 != 0) o.push_back(0);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(cur), 0);
    for (std::size_t idx = 0; idx < w.specs.size(); ++idx) {
        std::memcpy(data.data() + offsets[idx], w.blobs[idx].data(), w.blobs[idx].size());
    }
    o.insert(o.end(), data.begin(), data.end());
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "合成侧车写不开: " + path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(o.data()), static_cast<std::streamsize>(o.size()));
    return static_cast<bool>(f);
}

// ---------------------------------------------------------------------------
// 参照计算（手算）
// ---------------------------------------------------------------------------


struct MtpFx {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::PipelineCache cache{device};
    rt::QueueSet queues{device, pool};
};


// ---------------------------------------------------------------------------
// DFlash2 合成权重夹具（hidden=256/vocab=64，目标层 {0,2}；来自 I05 测试，符号加 Df 前缀）
// ---------------------------------------------------------------------------

struct DfLcg {
    std::uint64_t state;
    explicit DfLcg(std::uint64_t seed) : state(seed) {}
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


struct DfTensorSpec {
    std::string name;
    std::vector<std::uint32_t> shape;
    float lo;
    float hi;
};

std::vector<DfTensorSpec> dfSynthSpecs(const engine::DFlashModelConfig& c) {
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t qdim = c.num_attention_heads * c.head_dim;
    const std::uint32_t kvdim = c.num_key_value_heads * c.head_dim;
    const std::uint32_t ng = H / c.conv_group_size;
    const std::uint32_t convRows = 2u * c.conv_kernel_size * ng;
    std::vector<DfTensorSpec> s = {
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

constexpr std::uint64_t kDfSynthSeed = 0x123456789ABCDEF0ull;

engine::DFlashModelConfig dfSynthConfig();  // 定义在测试段（cfg3 几何：hidden=256/vocab=64）

struct DfSynthModel {
    engine::DFlashModelConfig cfg;
    engine::DFlashWeights weights;
    std::vector<std::vector<float>> storage;
    std::vector<float> embed;  // [V, H]
    std::vector<float> head;   // [V, H]
    std::vector<float> ctxFeats;  // [3, L*H]
};

void dfBuildSynthModel(DfSynthModel* m) {
    m->cfg = dfSynthConfig();
    DfLcg rng(kDfSynthSeed);
    m->weights.config = m->cfg;
    m->weights.tensors.clear();
    m->weights.storage.clear();
    m->storage.clear();
    for (const auto& spec : dfSynthSpecs(m->cfg)) {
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

struct GenOut {
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<float>> step_logits;
    std::string finish = "length";
    bool ok = false;
    std::string why;
};

bool runG10(Fx& fx, const Qwen4expPlan& plan, const engine::Qwen4expWeights& weights,
            std::uint32_t maxCtx, const std::vector<std::int32_t>& prompt, std::uint32_t steps,
            std::int32_t eosId, GenOut& out) {
    out = GenOut{};
    Qwen4expSession s;
    HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, maxCtx, s);
    if (!st.ok()) {
        out.why = "open: " + st.message;
        return false;
    }
    engine::Qwen4expGenerateResult g;
    st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, plan, weights, s, prompt.data(),
                                   static_cast<std::uint32_t>(prompt.size()), eosId, steps, true,
                                   g);
    engine::release_qwen4exp_session(fx.pool, &s);
    if (!st.ok()) {
        out.why = "g10: " + st.message;
        return false;
    }
    out.tokens = g.tokens;
    out.step_logits = g.step_logits;
    out.finish = g.finish_reason;
    out.ok = true;
    return true;
}

bool runInt(Fx& fx, const Qwen4expPlan& plan, const engine::Qwen4expWeights& weights,
            std::uint32_t maxCtx, const std::vector<std::int32_t>& prompt, std::uint32_t steps,
            std::int32_t eosId, const engine::Qwen4expIntOptions& opt,
            const engine::Qwen4expSpecConfig& cfg, GenOut& out,
            engine::Qwen4expSpecResult& spec, engine::Qwen4expIntStats& stats,
            std::uint32_t* endPos = nullptr) {
    out = GenOut{};
    spec = engine::Qwen4expSpecResult{};
    stats = engine::Qwen4expIntStats{};
    Qwen4expSession s;
    HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, maxCtx, s);
    if (!st.ok()) {
        out.why = "open: " + st.message;
        return false;
    }
    st = engine::generate_qwen4exp_spec_integrated(
        fx.cache, fx.queues, fx.pool, plan, weights, s, prompt.data(),
        static_cast<std::uint32_t>(prompt.size()), eosId, steps, cfg, opt, spec, &stats);
    if (endPos != nullptr) *endPos = s.position;
    engine::release_qwen4exp_session(fx.pool, &s);
    if (!st.ok()) {
        out.why = "int: " + st.message;
        return false;
    }
    out.tokens = spec.tokens;
    out.step_logits = spec.step_logits;
    out.finish = spec.finish_reason;
    out.ok = true;
    return true;
}

bool logitsBitEqual(const std::vector<std::vector<float>>& a,
                    const std::vector<std::vector<float>>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) return false;
        if (!a[i].empty() &&
            std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

std::string accLine(const char* tag, const engine::Qwen4expSpecStats& st) {
    const double rate =
        st.drafted_tokens ? static_cast<double>(st.accepted_tokens) /
                                static_cast<double>(st.drafted_tokens)
                          : 0.0;
    const std::uint64_t nonEmpty = st.draft_calls - st.empty_blocks;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "%s rounds=%llu draft_calls=%llu nonempty=%llu empty=%llu drafted=%llu "
                  "accepted=%llu correction=%llu bonus=%llu replay=%llu accept_rate=%.4f "
                  "verify_wall=%.2fs",
                  tag, static_cast<unsigned long long>(st.rounds),
                  static_cast<unsigned long long>(st.draft_calls),
                  static_cast<unsigned long long>(nonEmpty),
                  static_cast<unsigned long long>(st.empty_blocks),
                  static_cast<unsigned long long>(st.drafted_tokens),
                  static_cast<unsigned long long>(st.accepted_tokens),
                  static_cast<unsigned long long>(st.correction_tokens),
                  static_cast<unsigned long long>(st.bonus_tokens),
                  static_cast<unsigned long long>(st.replay_steps), rate, st.verify_wall_sec);
    return std::string(buf);
}

// 中间层导出主机缓冲（测试侧）：每层 [rows, n_embd] f32 + concat 打包。
struct TestExport {
    std::vector<std::uint32_t> layers;
    std::uint32_t n_embd = 0;
    std::uint32_t rows = 0;
    std::vector<float> storage;
    std::vector<float*> ptrs;
    std::vector<float> concat;
    engine::Qwen4expLayerExport spec;
    void setup(const std::vector<std::uint32_t>& ls, std::uint32_t nembd, std::uint32_t nrows) {
        layers = ls;
        n_embd = nembd;
        rows = nrows;
        storage.assign(static_cast<std::size_t>(layers.size()) * rows * n_embd, 0.0f);
        ptrs.resize(layers.size());
        for (std::size_t i = 0; i < layers.size(); ++i) {
            ptrs[i] = storage.data() + i * rows * n_embd;
        }
        spec = engine::Qwen4expLayerExport{};
        spec.layers = layers.data();
        spec.outs_host = ptrs.data();
        spec.count = static_cast<std::uint32_t>(layers.size());
    }
    const float* pack(std::uint32_t tokens) {
        const std::uint32_t L = static_cast<std::uint32_t>(layers.size());
        concat.resize(static_cast<std::size_t>(tokens) * L * n_embd);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            for (std::uint32_t l = 0; l < L; ++l) {
                std::memcpy(concat.data() + (static_cast<std::size_t>(t) * L + l) * n_embd,
                            ptrs[l] + static_cast<std::size_t>(t) * n_embd,
                            static_cast<std::size_t>(n_embd) * sizeof(float));
            }
        }
        return concat.data();
    }
};


// ===========================================================================
// A. 合成栈闭环（cfg3 三层小模型；不依赖真模型权重）
// ===========================================================================

// X + 填充 + X：尾部 4-gram X 在开头已出现 → lookup 必命中（候选 = 填充段起点后的 4 个 token）。
const std::vector<std::int32_t> kRepeatPrompt = {5, 9, 17, 3, 21, 22, 23, 24,
                                                 25, 26, 27, 28, 5, 9, 17, 3};

void testSynthLookupClosedLoop() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_lookup_closed_loop", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_lookup_closed_loop", false, err);
        return;
    }
    const std::uint32_t steps = 12;
    const std::uint32_t maxCtx = 512;
    GenOut gref;
    if (!runG10(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, gref)) {
        report("synth_lookup_closed_loop", false, "G10 参照失败: " + gref.why);
        return;
    }
    SourceEnv env;
    env.spec.set("1");
    env.source.set("lookup");
    env.lookup.set("1");
    engine::Qwen4expIntOptions opt;  // source 空 = 读 env QWEN4EXP_DRAFT_SOURCE
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 4;
    cfg.collect_step_logits = true;
    GenOut out;
    engine::Qwen4expSpecResult spec;
    engine::Qwen4expIntStats stats;
    std::uint32_t endPos = 0;
    if (!runInt(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, opt, cfg, out, spec,
                stats, &endPos)) {
        report("synth_lookup_closed_loop", false, "integrated 失败: " + out.why);
        return;
    }
    info(accLine("lookup-synth", spec.stats));
    const bool tokensOk = out.tokens == gref.tokens && out.tokens.size() == steps;
    const bool logitsOk = logitsBitEqual(out.step_logits, gref.step_logits);
    const bool activeOk = spec.spec_active && stats.source == "lookup" && stats.source_available &&
                          !stats.glue_active;
    const bool draftedOk = spec.stats.draft_calls > 0 && spec.stats.drafted_tokens > 0 &&
                           spec.stats.draft_calls > spec.stats.empty_blocks;
    report("synth_lookup_closed_loop", tokensOk && logitsOk && activeOk && draftedOk,
           "tokens=" + std::to_string(tokensOk) + " logits=" + std::to_string(logitsOk) +
               " active=" + std::to_string(activeOk) + " drafted=" + std::to_string(draftedOk),
           "tokens=" + std::to_string(out.tokens.size()) + " endPos=" + std::to_string(endPos));
}

void testSynthMtpClosedLoop() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_mtp_closed_loop", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_mtp_closed_loop", false, err);
        return;
    }
    const std::string dir = envOrDefault("IINT_TMP_DIR", "/tmp/qwen4exp_iint_selftest");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string sidecar = dir + "/synth-mtp.gguf";
    MtpSynthWeights sw = mtpMakeSynthWeights();
    if (!mtpWriteSynthSidecar(sidecar, sw, &err)) {
        report("synth_mtp_closed_loop", false, "写合成侧车失败: " + err);
        return;
    }
    const std::uint32_t steps = 12;
    const std::uint32_t maxCtx = 512;
    GenOut gref;
    if (!runG10(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, gref)) {
        report("synth_mtp_closed_loop", false, "G10 参照失败: " + gref.why);
        return;
    }
    SourceEnv env;
    env.spec.set("1");
    env.source.set("mtp");
    // QWEN4EXP_DRAFT_MTP 保持未设；require_env=false 显式开启源（生产口径由 env 开关控制）。
    engine::Qwen4expIntOptions opt;
    opt.source = "mtp";
    opt.require_env = false;
    opt.mtp_sidecar_path = sidecar;
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 4;
    cfg.collect_step_logits = true;
    GenOut out;
    engine::Qwen4expSpecResult spec;
    engine::Qwen4expIntStats stats;
    std::uint32_t endPos = 0;
    if (!runInt(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, opt, cfg, out, spec,
                stats, &endPos)) {
        report("synth_mtp_closed_loop", false, "integrated 失败: " + out.why);
        return;
    }
    info(accLine("mtp-synth", spec.stats));
    bool allLen1 = !spec.rounds.empty();
    for (const auto& r : spec.rounds) {
        if (r.draft_len != 1) allLen1 = false;
    }
    const bool tokensOk = out.tokens == gref.tokens && out.tokens.size() == steps;
    const bool logitsOk = logitsBitEqual(out.step_logits, gref.step_logits);
    const bool glueOk = spec.spec_active && stats.source == "mtp" && stats.source_available &&
                        stats.glue_active && stats.nextn_fail_count == 0;
    const bool draftOk = spec.stats.draft_calls > 0 && spec.stats.empty_blocks == 0 && allLen1;
    report("synth_mtp_closed_loop", tokensOk && logitsOk && glueOk && draftOk,
           "tokens=" + std::to_string(tokensOk) + " logits=" + std::to_string(logitsOk) +
               " glue=" + std::to_string(glueOk) + " draft=" + std::to_string(draftOk),
           "tokens=" + std::to_string(out.tokens.size()) + " endPos=" + std::to_string(endPos));
}

engine::DFlashModelConfig dfSynthConfig() {
    engine::DFlashModelConfig c;
    c.hidden_size = 256;
    c.vocab_size = 64;
    c.num_layers = 2;
    c.intermediate_size = 64;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 128;
    c.rms_norm_eps = 1e-6f;
    c.rope_theta = 10000.0f;
    c.sliding_window = 64;
    c.is_causal = true;
    c.block_size = 4;
    c.target_layer_ids = {0, 2};
    c.mask_token_id = 63;
    c.conv_kernel_size = 2;
    c.conv_group_size = 16;
    c.selector_rank = 8;
    c.selector_top_k = 4;
    c.output_multiplier = 1.0f;
    return c;
}

void testSynthDflashClosedLoop() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_dflash_closed_loop", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_dflash_closed_loop", false, err);
        return;
    }
    DfSynthModel dm;
    dfBuildSynthModel(&dm);
    {
        std::string why;
        if (!engine::dflash_model_config_valid(dm.cfg, &why)) {
            report("synth_dflash_closed_loop", false, "合成 DFlash 配置非法: " + why);
            return;
        }
        if (!engine::dflash_validate_weights(dm.weights, &why)) {
            report("synth_dflash_closed_loop", false, "合成 DFlash 权重非法: " + why);
            return;
        }
    }
    const std::uint32_t steps = 12;
    const std::uint32_t maxCtx = 512;
    GenOut gref;
    if (!runG10(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, gref)) {
        report("synth_dflash_closed_loop", false, "G10 参照失败: " + gref.why);
        return;
    }
    SourceEnv env;
    env.spec.set("1");
    env.source.set("dflash");
    engine::Qwen4expIntOptions opt;
    opt.source = "dflash";
    opt.require_env = false;
    opt.dflash_weights = &dm.weights;
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 4;
    cfg.collect_step_logits = true;
    GenOut out;
    engine::Qwen4expSpecResult spec;
    engine::Qwen4expIntStats stats;
    std::uint32_t endPos = 0;
    if (!runInt(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, opt, cfg, out, spec,
                stats, &endPos)) {
        report("synth_dflash_closed_loop", false, "integrated 失败: " + out.why);
        return;
    }
    info(accLine("dflash-synth", spec.stats));
    bool allAnchorOk = !spec.rounds.empty();
    for (const auto& r : spec.rounds) {
        if (r.draft_len < 1 || r.accepted < 1 || r.first_mismatch < 1) allAnchorOk = false;
    }
    const bool tokensOk = out.tokens == gref.tokens && out.tokens.size() == steps;
    const bool logitsOk = logitsBitEqual(out.step_logits, gref.step_logits);
    const bool glueOk = spec.spec_active && stats.source == "dflash" && stats.source_available &&
                        stats.glue_active && stats.features_tokens > 0 &&
                        stats.features_fed == endPos;
    const bool draftOk = spec.stats.draft_calls > 0 && spec.stats.drafted_tokens > 0 &&
                         spec.stats.empty_blocks == 0 && allAnchorOk;
    report("synth_dflash_closed_loop", tokensOk && logitsOk && glueOk && draftOk,
           "tokens=" + std::to_string(tokensOk) + " logits=" + std::to_string(logitsOk) +
               " glue=" + std::to_string(glueOk) + " draft=" + std::to_string(draftOk),
           "tokens=" + std::to_string(out.tokens.size()) + " endPos=" + std::to_string(endPos) +
               " features_fed=" + std::to_string(stats.features_fed));
}

// K02 重叠实验（开关默认关）：重叠态 vs 串行态 token 逐 id + step_logits 逐位一致；
// 计数账自洽（jobs = hits + misses + dropped；used <= hits；rounds = draft_calls + used）；
// s_hat=1 与 s_hat=2 都跑（s_hat=2 更易不命中 → 覆盖 miss → 下一轮串行重算的路径）。
void testSynthDflashK02Overlap() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_dflash_k02_overlap", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_dflash_k02_overlap", false, err);
        return;
    }
    DfSynthModel dm;
    dfBuildSynthModel(&dm);
    const std::uint32_t steps = 12;
    const std::uint32_t maxCtx = 512;
    GenOut gref;
    if (!runG10(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, gref)) {
        report("synth_dflash_k02_overlap", false, "G10 参照失败: " + gref.why);
        return;
    }
    SourceEnv env;
    env.spec.set("1");
    env.source.set("dflash");
    EnvVar envOverlap{"QWEN4EXP_K02_OVERLAP"};
    EnvVar envS{"QWEN4EXP_K02_SPEC_S"};
    envOverlap.unset();
    envS.unset();
    engine::Qwen4expIntOptions opt;
    opt.source = "dflash";
    opt.require_env = false;
    opt.dflash_weights = &dm.weights;
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 4;
    cfg.collect_step_logits = true;
    GenOut base;
    engine::Qwen4expSpecResult sb;
    engine::Qwen4expIntStats stb;
    if (!runInt(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, opt, cfg, base, sb, stb)) {
        report("synth_dflash_k02_overlap", false, "串行失败: " + base.why);
        return;
    }
    const bool offZero = sb.stats.k02_jobs == 0 && sb.stats.k02_hits == 0 &&
                         sb.stats.k02_misses == 0 && sb.stats.k02_used == 0 &&
                         sb.stats.k02_spec_wall_sec == 0.0 && sb.stats.k02_wasted_wall_sec == 0.0;
    report("synth_dflash_k02_overlap_off_zero", offZero, "重叠开关关时 k02 统计非零");
    envOverlap.set("1");
    bool allOk = true;
    std::string detail;
    for (const char* sVal : {"1", "2"}) {
        envS.set(sVal);
        GenOut ov;
        engine::Qwen4expSpecResult sv;
        engine::Qwen4expIntStats stv;
        if (!runInt(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, opt, cfg, ov, sv,
                    stv)) {
            report("synth_dflash_k02_overlap", false, std::string("s=") + sVal + " 重叠失败: " + ov.why);
            return;
        }
        const engine::Qwen4expSpecStats& q = sv.stats;
        const bool tokensEq = ov.tokens == base.tokens && ov.tokens == gref.tokens;
        const bool logitsEq = logitsBitEqual(ov.step_logits, base.step_logits);
        const bool acct = q.k02_jobs > 0 && q.k02_used <= q.k02_hits &&
                          q.k02_used <= q.k02_jobs &&
                          q.k02_hits + q.k02_misses + q.k02_dropped == q.k02_jobs &&
                          (q.k02_hits - q.k02_used) <= 1 && q.k02_spec_wall_sec > 0.0;
        const bool callsAcct = q.rounds == q.draft_calls + q.k02_used;
        allOk = allOk && tokensEq && logitsEq && acct && callsAcct;
        detail += std::string("s=") + sVal + "{rounds=" + std::to_string(q.rounds) +
                  ",jobs=" + std::to_string(q.k02_jobs) + ",hits=" + std::to_string(q.k02_hits) +
                  ",misses=" + std::to_string(q.k02_misses) +
                  ",used=" + std::to_string(q.k02_used) +
                  ",wasted=" + std::to_string(q.k02_wasted_wall_sec) + "} ";
    }
    report("synth_dflash_k02_overlap", allOk, allOk ? "" : detail, detail);
}


// ---------------------------------------------------------------------------
// K02 重叠实验：命中路径确定性用例（脚本草稿源 + 胶水 spec_draft 回调）
// ---------------------------------------------------------------------------
// 草稿块固定形状 [g(pos), 错, g(pos+2), 错]（g = 真值 greedy 链）：每轮首个不匹配在 1
// → advanced == 1；草稿 tokens[2] == 位置 pos+2 的真值 → 假设 H(s_hat=1) 的 anchor 恰好
// 对 → 每轮命中，下一轮用 verify 期间投机产出的块。验证重叠态 token / step_logits 与
// G10 逐位一致、used/hits/jobs/rounds 计数账自洽、s_hat=2（必不命中）走 miss→串行重算。
struct K02ScriptGlue {
    const std::vector<std::int32_t>* chain = nullptr;
    std::uint32_t base = 0;
    std::uint32_t vocab = 0;
    std::uint64_t specCalls = 0;
};

engine::DraftBlock k02ScriptBlock(std::uint32_t pos, std::int32_t anchor, const K02ScriptGlue& g) {
    engine::DraftBlock b;
    b.tokens = {anchor};
    for (std::uint32_t i = 1; i < 4; ++i) {
        const std::size_t idx = static_cast<std::size_t>(pos + i - g.base);
        std::int32_t c = (g.chain != nullptr && idx < g.chain->size()) ? (*g.chain)[idx] : 0;
        if (i == 1u || i == 3u) c = (c + 1) % static_cast<std::int32_t>(g.vocab);  // 故意错
        b.tokens.push_back(c);
    }
    b.confidence.assign(b.tokens.size(), 1.0f);
    b.source = "k02script";
    b.block_len = static_cast<std::uint32_t>(b.tokens.size());
    return b;
}

class K02ScriptSource final : public engine::DraftSource {
public:
    K02ScriptSource(const K02ScriptGlue& g) : g_(g) {}
    std::string name() const override { return "k02script"; }
    std::uint32_t max_block() const override { return 4; }
    bool available() const override { return true; }
    engine::DraftBlock draft(const engine::PromptState& st, const engine::Qwen4expPlan&,
                             std::string_view) override {
        ++draftCalls;
        const std::size_t idx = static_cast<std::size_t>(st.position - g_.base);
        const std::int32_t g0 =
            (g_.chain != nullptr && idx < g_.chain->size()) ? (*g_.chain)[idx] : 0;
        return k02ScriptBlock(st.position, g0, g_);
    }
    std::uint64_t draftCalls = 0;

private:
    const K02ScriptGlue& g_;
};

bool k02SpecCb(void* ctx, std::uint32_t position_hat, std::int32_t anchor_hat,
               engine::DraftBlock* out) {
    auto* g = static_cast<K02ScriptGlue*>(ctx);
    if (g == nullptr || out == nullptr) return false;
    ++g->specCalls;
    *out = k02ScriptBlock(position_hat, anchor_hat, *g);
    return true;
}

void testSynthK02OverlapHitPath() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_k02_overlap_hit_path", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_k02_overlap_hit_path", false, err);
        return;
    }
    const std::uint32_t steps = 16;
    const std::uint32_t maxCtx = 512;
    const std::uint32_t P = static_cast<std::uint32_t>(kRepeatPrompt.size());
    GenOut gref;
    if (!runG10(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, gref)) {
        report("synth_k02_overlap_hit_path", false, "G10 参照失败: " + gref.why);
        return;
    }
    SourceEnv env;
    env.spec.set("1");
    EnvVar envOverlap{"QWEN4EXP_K02_OVERLAP"};
    EnvVar envS{"QWEN4EXP_K02_SPEC_S"};
    envOverlap.unset();
    envS.unset();
    K02ScriptGlue g;
    g.chain = &gref.tokens;
    g.base = P;
    g.vocab = static_cast<std::uint32_t>(sm.plan.hparams().n_vocab);
    auto runOnce = [&](engine::Qwen4expSpecResult& spec, GenOut& out, K02ScriptSource& src,
                       K02ScriptGlue& gg) -> bool {
        Qwen4expSession s;
        HybridStatus st = engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, s);
        if (!st.ok()) {
            out.why = "open: " + st.message;
            return false;
        }
        engine::Qwen4expSpecConfig cfg;
        cfg.block_len = 4;
        cfg.collect_step_logits = true;
        engine::Qwen4expSpecGlue glue;
        glue.ctx = &gg;
        glue.spec_draft = &k02SpecCb;
        cfg.glue = &glue;
        spec = engine::Qwen4expSpecResult{};
        st = engine::generate_qwen4exp_spec(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s,
                                            kRepeatPrompt.data(), P, -1, steps, &src, cfg, spec);
        engine::release_qwen4exp_session(fx.pool, &s);
        if (!st.ok()) {
            out.why = "spec: " + st.message;
            return false;
        }
        out.tokens = spec.tokens;
        out.step_logits = spec.step_logits;
        out.ok = true;
        return true;
    };
    // 串行（重叠关）：对照。
    K02ScriptGlue gOff = g;
    K02ScriptSource srcOff(gOff);
    engine::Qwen4expSpecResult specOff;
    GenOut outOff;
    if (!runOnce(specOff, outOff, srcOff, gOff)) {
        report("synth_k02_overlap_hit_path", false, "串行失败: " + outOff.why);
        return;
    }
    const bool offOk = specOff.stats.k02_jobs == 0 && specOff.stats.k02_used == 0 &&
                       gOff.specCalls == 0 && outOff.tokens == gref.tokens &&
                       logitsBitEqual(outOff.step_logits, gref.step_logits);
    report("synth_k02_overlap_off_noop", offOk, "重叠关时统计/回调非零或 token 偏离 G10");
    // 重叠开：s_hat=1 → 每轮命中；s_hat=2 → 假设位置/advance 不成立 → 全部 miss。
    envOverlap.set("1");
    bool allOk = offOk;
    std::string detail;
    for (const char* sVal : {"1", "2"}) {
        envS.set(sVal);
        K02ScriptGlue gOn = g;
        K02ScriptSource srcOn(gOn);
        engine::Qwen4expSpecResult sp;
        GenOut out;
        if (!runOnce(sp, out, srcOn, gOn)) {
            report("synth_k02_overlap_hit_path", false, std::string("s=") + sVal + " 失败: " + out.why);
            return;
        }
        const engine::Qwen4expSpecStats& q = sp.stats;
        const bool tokensOk = out.tokens == gref.tokens;
        const bool logitsOk = logitsBitEqual(out.step_logits, gref.step_logits);
        const bool acct = q.k02_jobs > 0 && q.k02_used <= q.k02_hits &&
                          q.k02_hits + q.k02_misses + q.k02_dropped == q.k02_jobs &&
                          (q.k02_hits - q.k02_used) <= 1 &&
                          q.rounds == srcOn.draftCalls + q.k02_used &&
                          gOn.specCalls == q.k02_jobs;
        const bool expect = (std::strcmp(sVal, "1") == 0) ? (q.k02_hits > 0 && q.k02_used > 0 && q.k02_misses == 0)
                                                          : (q.k02_misses > 0 && q.k02_hits == 0 && q.k02_used == 0);
        allOk = allOk && tokensOk && logitsOk && acct && expect;
        detail += std::string("s=") + sVal + "{rounds=" + std::to_string(q.rounds) +
                  ",draft_calls=" + std::to_string(q.draft_calls) +
                  ",jobs=" + std::to_string(q.k02_jobs) + ",hits=" + std::to_string(q.k02_hits) +
                  ",misses=" + std::to_string(q.k02_misses) +
                  ",used=" + std::to_string(q.k02_used) +
                  ",dropped=" + std::to_string(q.k02_dropped) + "} ";
    }
    report("synth_k02_overlap_hit_path", allOk, allOk ? "" : detail, detail);
}


// I05 找茬 B1 处方：D[0] 语义（accepted>=1 核心断言）+ 故意错位 anchor → first_mismatch==0 反例。
void testSynthDflashAnchorAlignment() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_dflash_anchor_alignment", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_dflash_anchor_alignment", false, err);
        return;
    }
    DfSynthModel dm;
    dfBuildSynthModel(&dm);
    const std::uint32_t nE = static_cast<std::uint32_t>(sm.plan.hparams().n_embd);
    const std::uint32_t vocab = static_cast<std::uint32_t>(sm.plan.hparams().n_vocab);
    const std::uint32_t maxCtx = 256;
    const std::vector<std::int32_t> prompt = {5, 9, 17, 3, 11};
    const std::uint32_t P = static_cast<std::uint32_t>(prompt.size());
    const std::vector<std::uint32_t> layers = dm.cfg.target_layer_ids;

    bool okCorrect = false, okWrong = false;
    std::string detail;
    for (int variant = 0; variant < 2; ++variant) {
        engine::DFlashDraftSource src(engine::DFlashDraftConfig{std::string(), 0, false});
        engine::DFlashQwen4expTarget tgt;
        engine::DFlashTargetHooks hooks;
        engine::dflash_target_hooks_qwen4exp(sm.weights, nE, vocab, &tgt, &hooks);
        src.set_target_hooks(hooks);
        if (!src.attach_weights(dm.cfg, &dm.weights, &err)) {
            report("synth_dflash_anchor_alignment", false, "attach_weights: " + err);
            return;
        }
        Qwen4expSession s, ck;
        if (!engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, s).ok() ||
            !engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, ck).ok()) {
            report("synth_dflash_anchor_alignment", false, "open 失败");
            return;
        }
        TestExport ex;
        ex.setup(layers, nE, P);
        TBufs tb(fx.pool);
        Buf lb;
        if (!tb.allocFloats(static_cast<std::size_t>(P) * vocab, lb, err)) {
            report("synth_dflash_anchor_alignment", false, err);
            return;
        }
        HybridStatus st = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(), P, lb.id,
            "i-int.anchor", ex.spec);
        if (!st.ok()) {
            report("synth_dflash_anchor_alignment", false, "prefill: " + st.message);
            return;
        }
        const float* lastRow = static_cast<const float*>(lb.ptr) +
                               static_cast<std::size_t>(P - 1) * vocab;
        std::vector<float> lastLogits(lastRow, lastRow + vocab);
        if (!src.append_context_features(ex.pack(P), P, 0, &err)) {
            report("synth_dflash_anchor_alignment", false, "append_context_features: " + err);
            return;
        }
        const std::int32_t best = argmaxVec(lastLogits.data(), vocab);
        const std::int32_t anchor =
            (variant == 0) ? best : static_cast<std::int32_t>((best + 1) % vocab);
        src.set_anchor_token(anchor, P);
        const engine::DraftBlock d =
            src.draft(engine::PromptState{s.tokens_seen, 0, s.position}, sm.plan);
        if (d.tokens.empty() || d.tokens[0] != anchor) {
            report("synth_dflash_anchor_alignment", false, "draft 空块或 D[0]!=anchor");
            return;
        }
        st = engine::fork_qwen4exp_session(fx.pool, sm.plan, s, ck);
        if (!st.ok()) {
            report("synth_dflash_anchor_alignment", false, "fork: " + st.message);
            return;
        }
        engine::VerifyOptions vo;
        vo.eos_id = -1;
        vo.emit_budget = 16;
        engine::VerifyResult vr;
        st = engine::verify_draft(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, ck, d,
                                  lastLogits.data(), vr, vo);
        engine::release_qwen4exp_session(fx.pool, &s);
        engine::release_qwen4exp_session(fx.pool, &ck);
        if (!st.ok()) {
            report("synth_dflash_anchor_alignment", false, "verify: " + st.message);
            return;
        }
        if (variant == 0) {
            // 正确 anchor：D[0]==argmax → accepted>=1（核心断言）；bonus 是位置 p+m 的 argmax。
            okCorrect = (vr.accepted >= 1 && vr.first_mismatch >= 1 && d.tokens[0] == best);
            detail += "correct{accepted=" + std::to_string(vr.accepted) +
                      ",m=" + std::to_string(vr.first_mismatch) + "} ";
        } else {
            okWrong = (vr.first_mismatch == 0 && vr.accepted == 0 && vr.bonus_token == best &&
                       d.tokens[0] != best);
            detail += "wrong{accepted=" + std::to_string(vr.accepted) +
                      ",m=" + std::to_string(vr.first_mismatch) + "} ";
        }
    }
    report("synth_dflash_anchor_alignment", okCorrect && okWrong,
           "correct=" + std::to_string(okCorrect) + " wrong=" + std::to_string(okWrong), detail);
}

// I-fix：H03 rope cache × I01 事务语义（合成栈 cfg4：SSM/ATTN/PLE，ATTN 在中间层，ratio=4）。
// 口径写死：rope cache 是可按块重算的派生加速缓存，不参与逐状态 branch/accept/discard
// 快照——branch / accept / discard 后已缓存块数清零（作废），下一次 append 从块 0 重算
// （缓存不保证跨分支一致性，恢复后首趟重算）；输出与无分支路径逐位一致。
void testSynthRopeCacheTxnSemantics() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_rope_cache_txn", "设备不可用");
        return;
    }
    // cfg4：ATTN 在中间层（层 0 SSM、层 1 ATTN、层 2 PLE）——rope cache 的 clear_ranges
    // 登记若插在层间（旧实现），I01 固定布局逐层视图立即错位；尾随追加后才成立。
    SynthCfg cfg;
    cfg.block_count = 3;
    cfg.recurrent = {1, 0, 1};
    cfg.ratios = {0, 4, 0};
    cfg.ple_layers = {2};
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg, sm, err)) {
        report("synth_rope_cache_txn", false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    const std::uint32_t maxCtx = 512;
    const std::uint32_t N = 24;  // 6 个池化块（ratio=4）
    const std::uint32_t P = 9;   // 分支点（块 2 已缓存）
    const std::uint32_t K = 5;   // 分支内推进 5 步（块 3 已缓存）
    std::vector<std::int32_t> seq(N);
    for (std::uint32_t i = 0; i < N; ++i) {
        seq[i] = static_cast<std::int32_t>((i * 11u + 5u) % vocab);
    }
    int attnLayer = -1;
    for (int il = 0; il < sm.plan.layer_count(); ++il) {
        if (sm.plan.layer_kind(il) == Qwen4expLayerKind::Attn) attnLayer = il;
    }
    if (attnLayer != 1) {
        report("synth_rope_cache_txn", false, "合成配置 ATTN 层不在中间（il=" +
                                                 std::to_string(attnLayer) + "）");
        return;
    }
    const std::size_t ali = static_cast<std::size_t>(attnLayer);
    // RopeCache 开关：测试钩子直接置位（作用域结束复位 -1 = 重新读 env）。
    engine::h03_set_switch(engine::H03Switch::RopeCache, 1);
    struct Restore {
        ~Restore() { engine::h03_set_switch(engine::H03Switch::RopeCache, -1); }
    } restore;

    rt::BufferId lb = 0;
    void* lp = nullptr;
    if (!allocBuf(fx.pool, static_cast<std::uint64_t>(vocab) * sizeof(float), lb, lp, err)) {
        report("synth_rope_cache_txn", false, err);
        return;
    }
    // 单步 T=1 append 并取该步 logits 行。
    auto step = [&](Qwen4expSession& s, std::int32_t tok, std::vector<float>& row,
                    std::string& why) -> bool {
        const HybridStatus st = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, &tok, 1, lb, "ifix.rope");
        if (!st.ok()) {
            why = "append: " + st.message;
            return false;
        }
        const float* p = static_cast<const float*>(lp);
        row.assign(p, p + vocab);
        return true;
    };
    auto rowsBitEqual = [](const std::vector<float>& a, const std::vector<float>& b) -> bool {
        return a.size() == b.size() &&
               (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    };
    auto stateEqual = [&](const Qwen4expSession& a, const Qwen4expSession& b,
                          std::string& why) -> bool {
        if (a.position != b.position) { why = "position"; return false; }
        if (a.tokens_seen != b.tokens_seen) { why = "tokens_seen"; return false; }
        if (a.ssm_conv_cur != b.ssm_conv_cur || a.ssm_state_cur != b.ssm_state_cur ||
            a.ple_hist_cur != b.ple_hist_cur) { why = "ping-pong cur"; return false; }
        if (a.h03_pooled_rope_blocks != b.h03_pooled_rope_blocks) { why = "rope_blocks"; return false; }
        if (a.clear_ranges.size() != b.clear_ranges.size()) { why = "clear_ranges size"; return false; }
        for (std::size_t i = 0; i < a.clear_ranges.size(); ++i) {
            if (a.clear_ranges[i].bytes != b.clear_ranges[i].bytes) {
                why = "range bytes " + std::to_string(i);
                return false;
            }
            if (std::memcmp(a.clear_ranges[i].ptr, b.clear_ranges[i].ptr,
                            static_cast<std::size_t>(a.clear_ranges[i].bytes)) != 0) {
                why = "range content " + std::to_string(i);
                return false;
            }
        }
        return true;
    };

    std::string why;
    bool ok = true;
    // 参照：无分支，T=1 逐步 append N 步（rope cache 全程命中/增量重算）。
    Qwen4expSession ref;
    HybridStatus st = engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, ref, "ifix.rope");
    if (!st.ok()) {
        report("synth_rope_cache_txn", false, "open: " + st.message);
        return;
    }
    std::vector<std::vector<float>> refRows;
    for (std::uint32_t i = 0; i < N && ok; ++i) {
        std::vector<float> row;
        ok = step(ref, seq[i], row, why);
        if (ok) refRows.push_back(std::move(row));
    }
    if (ok && ref.h03_pooled_rope_blocks[ali] != N / 4) {
        ok = false;
        why = "参照缓存块数 " + std::to_string(ref.h03_pooled_rope_blocks[ali]) + " != " +
              std::to_string(N / 4);
    }

    // 情形 A：branch(All) → 推进 K 步 → discard(All) → 重放剩余 → 与参照逐位一致。
    Qwen4expSession sA;
    if (ok) {
        st = engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, sA, "ifix.rope");
        if (!st.ok()) { ok = false; why = "open A: " + st.message; }
    }
    for (std::uint32_t i = 0; i < P && ok; ++i) {
        std::vector<float> row;
        ok = step(sA, seq[i], row, why) && rowsBitEqual(row, refRows[i]);
        if (!ok && why.empty()) why = "A 前缀 logits 与参照不一致 i=" + std::to_string(i);
    }
    if (ok && sA.h03_pooled_rope_blocks[ali] != P / 4) {
        ok = false;
        why = "A 分支前缓存块数 " + std::to_string(sA.h03_pooled_rope_blocks[ali]);
    }
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, sm.plan, sA, engine::kQwen4expStateAll, "ifix.rope");
        if (!st.ok()) { ok = false; why = "A branch: " + st.message; }
    }
    if (ok && sA.h03_pooled_rope_blocks[ali] != 0) {
        ok = false;
        why = "A branch 后缓存未作废（不快照/不参与事务，应清零重算）";
    }
    for (std::uint32_t i = P; i < P + K && ok; ++i) {
        std::vector<float> row;
        ok = step(sA, seq[i], row, why) && rowsBitEqual(row, refRows[i]);
        if (!ok && why.empty()) why = "A 分支内 logits 与参照不一致 i=" + std::to_string(i);
    }
    if (ok && sA.h03_pooled_rope_blocks[ali] != (P + K) / 4) {
        ok = false;
        why = "A 分支内缓存块数 " + std::to_string(sA.h03_pooled_rope_blocks[ali]);
    }
    if (ok) {
        st = engine::discard_qwen4exp_session(fx.pool, sm.plan, sA, engine::kQwen4expStateAll, "ifix.rope");
        if (!st.ok()) { ok = false; why = "A discard: " + st.message; }
    }
    if (ok && sA.h03_pooled_rope_blocks[ali] != 0) {
        ok = false;
        why = "A discard 后缓存未作废（不快照：不恢复分支前的块数）";
    }
    for (std::uint32_t i = P; i < N && ok; ++i) {
        std::vector<float> row;
        ok = step(sA, seq[i], row, why) && rowsBitEqual(row, refRows[i]);
        if (!ok && why.empty()) why = "A 重放 logits 与参照不一致 i=" + std::to_string(i);
        if (ok && i == P && sA.h03_pooled_rope_blocks[ali] != (P + 1) / 4) {
            ok = false;
            why = "A 恢复后首趟未从块 0 重算（blocks=" +
                  std::to_string(sA.h03_pooled_rope_blocks[ali]) + "）";
        }
    }
    if (ok) {
        std::string sw;
        if (!stateEqual(sA, ref, sw)) { ok = false; why = "A 终态与参照不一致: " + sw; }
    }
    engine::release_qwen4exp_session(fx.pool, &sA);

    // 情形 B：branch(All) → 推进 K 步 → accept(All) → 续跑剩余 → 与参照逐位一致。
    Qwen4expSession sB;
    if (ok) {
        st = engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, sB, "ifix.rope");
        if (!st.ok()) { ok = false; why = "open B: " + st.message; }
    }
    for (std::uint32_t i = 0; i < P && ok; ++i) {
        std::vector<float> row;
        ok = step(sB, seq[i], row, why) && rowsBitEqual(row, refRows[i]);
        if (!ok && why.empty()) why = "B 前缀 logits 与参照不一致 i=" + std::to_string(i);
    }
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, sm.plan, sB, engine::kQwen4expStateAll, "ifix.rope");
        if (!st.ok()) { ok = false; why = "B branch: " + st.message; }
    }
    if (ok && sB.h03_pooled_rope_blocks[ali] != 0) {
        ok = false;
        why = "B branch 后缓存未作废";
    }
    for (std::uint32_t i = P; i < P + K && ok; ++i) {
        std::vector<float> row;
        ok = step(sB, seq[i], row, why) && rowsBitEqual(row, refRows[i]);
        if (!ok && why.empty()) why = "B 分支内 logits 与参照不一致 i=" + std::to_string(i);
    }
    if (ok) {
        st = engine::accept_qwen4exp_session(fx.pool, sm.plan, sB, engine::kQwen4expStateAll, "ifix.rope");
        if (!st.ok()) { ok = false; why = "B accept: " + st.message; }
    }
    if (ok && sB.h03_pooled_rope_blocks[ali] != 0) {
        ok = false;
        why = "B accept 后缓存未作废（accept 后下一 append 应重算）";
    }
    for (std::uint32_t i = P + K; i < N && ok; ++i) {
        std::vector<float> row;
        ok = step(sB, seq[i], row, why) && rowsBitEqual(row, refRows[i]);
        if (!ok && why.empty()) why = "B 续跑 logits 与参照不一致 i=" + std::to_string(i);
    }
    if (ok) {
        std::string sw;
        if (!stateEqual(sB, ref, sw)) { ok = false; why = "B 终态与参照不一致: " + sw; }
    }
    engine::release_qwen4exp_session(fx.pool, &sB);

    // 情形 C：fork（检查点恢复）不拷贝 rope cache → 子会话首趟从块 0 重算，输出逐位同参照。
    Qwen4expSession sC, ckC;
    if (ok) {
        st = engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, sC, "ifix.rope");
        if (!st.ok()) { ok = false; why = "open C: " + st.message; }
    }
    for (std::uint32_t i = 0; i < P && ok; ++i) {
        std::vector<float> row;
        ok = step(sC, seq[i], row, why) && rowsBitEqual(row, refRows[i]);
        if (!ok && why.empty()) why = "C 前缀 logits 与参照不一致 i=" + std::to_string(i);
    }
    if (ok) {
        st = engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, ckC, "ifix.rope");
        if (!st.ok()) { ok = false; why = "open ckC: " + st.message; }
    }
    if (ok) {
        st = engine::fork_qwen4exp_session(fx.pool, sm.plan, sC, ckC, "ifix.rope");
        if (!st.ok()) { ok = false; why = "C fork: " + st.message; }
    }
    if (ok && ckC.h03_pooled_rope_blocks[ali] != 0) {
        ok = false;
        why = "C fork 后子会话缓存未作废（不随 fork 拷贝，应清零重算）";
    }
    for (std::uint32_t i = P; i < N && ok; ++i) {
        std::vector<float> row;
        ok = step(ckC, seq[i], row, why) && rowsBitEqual(row, refRows[i]);
        if (!ok && why.empty()) why = "C fork 后 logits 与参照不一致 i=" + std::to_string(i);
        if (ok && i == P && ckC.h03_pooled_rope_blocks[ali] != (P + 1) / 4) {
            ok = false;
            why = "C fork 恢复后首趟未从块 0 重算（blocks=" +
                  std::to_string(ckC.h03_pooled_rope_blocks[ali]) + "）";
        }
    }
    if (ok) {
        std::string sw;
        if (!stateEqual(ckC, ref, sw)) { ok = false; why = "C 终态与参照不一致: " + sw; }
    }
    engine::release_qwen4exp_session(fx.pool, &sC);
    engine::release_qwen4exp_session(fx.pool, &ckC);
    engine::release_qwen4exp_session(fx.pool, &ref);
    fx.pool.release(lb, "ifix.rope");
    report("synth_rope_cache_txn", ok, why,
           "P=" + std::to_string(P) + " K=" + std::to_string(K) + " N=" + std::to_string(N) +
               " blocks: ref=" + std::to_string(N / 4) +
               "（branch/accept/discard/fork 后清零→首趟重算；logits 与终态全缓冲逐位同参照）");
}

void testSynthSwitchMatrix() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_switch_matrix", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_switch_matrix", false, err);
        return;
    }
    const std::uint32_t steps = 8;
    const std::uint32_t maxCtx = 512;
    GenOut gref;
    if (!runG10(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, gref)) {
        report("synth_switch_matrix", false, "G10 参照失败: " + gref.why);
        return;
    }
    const std::string dir = envOrDefault("IINT_TMP_DIR", "/tmp/qwen4exp_iint_selftest");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string sidecar = dir + "/synth-mtp.gguf";
    MtpSynthWeights sw = mtpMakeSynthWeights();
    if (!mtpWriteSynthSidecar(sidecar, sw, &err)) {
        report("synth_switch_matrix", false, "写合成侧车失败: " + err);
        return;
    }
    DfSynthModel dm;
    dfBuildSynthModel(&dm);

    SourceEnv env;
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 4;
    cfg.collect_step_logits = true;

    struct Case {
        const char* name;
        const char* spec;
        const char* source;
        const char* lookup;
        const char* mtp;
        const char* dflash;
        bool expectActive;        // spec_active
        bool expectDrafts;        // draft_calls > 0
        bool expectEmptyRounds;   // empty_blocks == rounds && draft_calls == 0
        bool expectGlue;          // glue_active
    };
    const Case cases[] = {
        {"spec0_lookup_on", "0", "lookup", "1", nullptr, nullptr, false, false, false, false},
        {"spec0_nosource", "0", nullptr, nullptr, nullptr, nullptr, false, false, false, false},
        {"spec1_lookup_off", "1", "lookup", nullptr, nullptr, nullptr, true, false, true, false},
        {"spec1_nosource", "1", nullptr, nullptr, nullptr, nullptr, true, false, true, false},
        {"spec1_lookup_on", "1", "lookup", "1", nullptr, nullptr, true, true, false, false},
        {"spec1_mtp_off", "1", "mtp", nullptr, nullptr, nullptr, true, false, true, false},
        {"spec1_mtp_on", "1", "mtp", nullptr, "1", nullptr, true, true, false, true},
        {"spec1_dflash_off", "1", "dflash", nullptr, nullptr, nullptr, true, false, true, false},
        {"spec1_dflash_on", "1", "dflash", nullptr, nullptr, "1", true, true, false, true},
    };
    bool allOk = true;
    std::string bad;
    for (const Case& c : cases) {
        env.spec.unset();
        env.source.unset();
        env.lookup.unset();
        env.mtp.unset();
        env.dflash.unset();
        if (c.spec != nullptr) env.spec.set(c.spec);
        if (c.source != nullptr) env.source.set(c.source);
        if (c.lookup != nullptr) env.lookup.set(c.lookup);
        if (c.mtp != nullptr) env.mtp.set(c.mtp);
        if (c.dflash != nullptr) env.dflash.set(c.dflash);
        engine::Qwen4expIntOptions opt;  // source 空 → 读 env
        opt.require_env = true;
        opt.mtp_sidecar_path = sidecar;
        opt.dflash_weights = &dm.weights;
        GenOut out;
        engine::Qwen4expSpecResult spec;
        engine::Qwen4expIntStats stats;
        if (!runInt(fx, sm.plan, sm.weights, maxCtx, kRepeatPrompt, steps, -1, opt, cfg, out, spec,
                    stats)) {
            allOk = false;
            bad += std::string(c.name) + ":run(" + out.why + ") ";
            continue;
        }
        const bool tokensOk = out.tokens == gref.tokens && logitsBitEqual(out.step_logits, gref.step_logits);
        const bool activeOk = (spec.spec_active == c.expectActive);
        const bool draftOk = c.expectDrafts
                                 ? (spec.stats.draft_calls > 0 && spec.stats.drafted_tokens > 0)
                                 : (spec.stats.draft_calls == 0);
        const bool emptyOk = !c.expectEmptyRounds ||
                             (spec.stats.empty_blocks == spec.stats.rounds &&
                              spec.stats.draft_calls == 0);
        const bool glueOk = (stats.glue_active == c.expectGlue);
        const bool caseOk = tokensOk && activeOk && draftOk && emptyOk && glueOk;
        if (!caseOk) {
            allOk = false;
            bad += std::string(c.name) + "{tok=" + std::to_string(tokensOk) +
                   ",act=" + std::to_string(activeOk) + ",draft=" + std::to_string(draftOk) +
                   ",empty=" + std::to_string(emptyOk) + ",glue=" + std::to_string(glueOk) + "} ";
        }
    }
    // 未知源名拒收
    {
        env.spec.set("1");
        env.source.unset();
        engine::Qwen4expIntOptions opt;
        opt.source = "bogus";
        Qwen4expSession s;
        engine::open_qwen4exp_session(fx.pool, sm.plan, maxCtx, s);
        engine::Qwen4expSpecResult spec;
        const HybridStatus st = engine::generate_qwen4exp_spec_integrated(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, kRepeatPrompt.data(),
            static_cast<std::uint32_t>(kRepeatPrompt.size()), -1, steps, cfg, opt, spec);
        engine::release_qwen4exp_session(fx.pool, &s);
        if (st.ok() || st.code != engine::HybridCode::InvalidArgument) {
            allOk = false;
            bad += "unknown_source_not_rejected ";
        }
    }
    report("synth_switch_matrix", allOk, bad, "cases=" + std::to_string(sizeof(cases) / sizeof(cases[0])) + " +unknown");
}


// ===========================================================================
// B. 真模型（模型/spec 缺失即 SKIP；长对拍）
// ===========================================================================

struct RealEnv {
    Fx fx;
    Qwen4expPlan plan;
    engine::Qwen4expWeights weights;
    std::string specPath;
    std::string modelDir;
    bool ok = false;
    std::string why;
    bool init() {
        specPath = envOrDefault("IINT_SPEC",
                                std::string(IINT_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json");
        modelDir = envOrDefault("IINT_MODEL_DIR", IINT_MODEL_DIR_DEFAULT);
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

// 多轮锚点滚动不变量（三源各一条 ≥4 轮）：逐轮位置推进、草稿/接受/纠正一致。
bool rollInvariants(const engine::Qwen4expSpecResult& spec, const std::string& kind,
                    std::string& why) {
    if (spec.rounds.size() < 4) {
        why = "rounds=" + std::to_string(spec.rounds.size()) + "<4";
        return false;
    }
    for (std::size_t i = 0; i < spec.rounds.size(); ++i) {
        const auto& r = spec.rounds[i];
        if (r.accepted > r.draft_len) {
            why = "round " + std::to_string(i) + " accepted>draft_len";
            return false;
        }
        if (r.replayed > r.accepted) {
            why = "round " + std::to_string(i) + " replayed>accepted";
            return false;
        }
        if (r.position_after < r.position_before) {
            why = "round " + std::to_string(i) + " position 回退";
            return false;
        }
        const bool last = (i + 1 == spec.rounds.size());
        if (!last) {
            const std::uint32_t expect =
                r.position_before + r.accepted + (r.correction_emitted ? 1u : 0u);
            if (r.position_after != expect) {
                why = "round " + std::to_string(i) + " position_after=" +
                      std::to_string(r.position_after) + " != " + std::to_string(expect);
                return false;
            }
        }
        if (kind == "mtp" && r.draft_len != 1) {
            why = "mtp round " + std::to_string(i) + " draft_len!=1";
            return false;
        }
        if (kind == "dflash" && (r.draft_len < 1 || r.accepted < 1 || r.first_mismatch < 1)) {
            why = "dflash round " + std::to_string(i) + " anchor 口径失败";
            return false;
        }
    }
    return true;
}

void testRealLookup(RealEnv& R) {
    const std::uint32_t steps = 16;
    const std::uint32_t maxCtx = 4096;
    SourceEnv env;
    env.spec.set("1");
    env.source.set("lookup");
    env.lookup.set("1");
    engine::Qwen4expIntOptions opt;  // env 驱动
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 4;
    cfg.collect_step_logits = true;

    struct PromptCase {
        const char* name;
        std::vector<std::int32_t> prompt;
        bool expectDrafts;
    };
    std::vector<std::int32_t> longPrompt;
    {
        const std::vector<std::int32_t> base = {11, 353, 599, 264, 3377, 440, 821, 220};
        for (int r = 0; r < 9; ++r) longPrompt.insert(longPrompt.end(), base.begin(), base.end());
    }
    const PromptCase cases[] = {
        {"real_lookup_hello16", {14556}, false},
        {"real_lookup_long16", longPrompt, true},
    };
    for (const PromptCase& c : cases) {
        GenOut gref, out;
        if (!runG10(R.fx, R.plan, R.weights, maxCtx, c.prompt, steps, -1, gref)) {
            report(c.name, false, "G10 参照失败: " + gref.why);
            continue;
        }
        engine::Qwen4expSpecResult spec;
        engine::Qwen4expIntStats stats;
        std::uint32_t endPos = 0;
        if (!runInt(R.fx, R.plan, R.weights, maxCtx, c.prompt, steps, -1, opt, cfg, out, spec,
                    stats, &endPos)) {
            report(c.name, false, "integrated 失败: " + out.why);
            continue;
        }
        info(accLine(c.name, spec.stats));
        const bool tokensOk = out.tokens == gref.tokens && out.tokens.size() == steps;
        const bool logitsOk = logitsBitEqual(out.step_logits, gref.step_logits);
        const bool activeOk = spec.spec_active && stats.source == "lookup" &&
                              stats.source_available && !stats.glue_active;
        const bool draftOk = c.expectDrafts
                                 ? (spec.stats.draft_calls > 0 && spec.stats.drafted_tokens > 0 &&
                                    spec.stats.draft_calls > spec.stats.empty_blocks)
                                 : true;
        std::string why;
        const bool rollOk = rollInvariants(spec, "lookup", why);
        report(c.name, tokensOk && logitsOk && activeOk && draftOk && rollOk,
               "tokens=" + std::to_string(tokensOk) + " logits=" + std::to_string(logitsOk) +
                   " active=" + std::to_string(activeOk) + " drafted=" + std::to_string(draftOk) +
                   " roll=" + std::to_string(rollOk) + " " + why,
               "tokens=" + std::to_string(out.tokens.size()) +
                   " prompt_tokens=" + std::to_string(c.prompt.size()) +
                   " rounds=" + std::to_string(spec.rounds.size()));
    }
}

void testRealMtp(RealEnv& R) {
    const std::string sidecar =
        envOrDefault("IINT_MTP_SIDECAR", R.modelDir + "/mtp-Qwen4-35B-A3B-Q4_0.gguf");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(sidecar, ec) || ec) {
        skip("real_mtp_hello16", "侧车不存在: " + sidecar);
        return;
    }
    const std::uint32_t steps = 16;
    const std::uint32_t maxCtx = 4096;
    const std::vector<std::int32_t> prompt = {14556};
    GenOut gref, out;
    if (!runG10(R.fx, R.plan, R.weights, maxCtx, prompt, steps, -1, gref)) {
        report("real_mtp_hello16", false, "G10 参照失败: " + gref.why);
        return;
    }
    SourceEnv env;
    env.spec.set("1");
    env.source.set("mtp");
    engine::Qwen4expIntOptions opt;
    opt.source = "mtp";
    opt.require_env = false;
    opt.mtp_sidecar_path = sidecar;
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 4;
    cfg.collect_step_logits = true;
    engine::Qwen4expSpecResult spec;
    engine::Qwen4expIntStats stats;
    std::uint32_t endPos = 0;
    if (!runInt(R.fx, R.plan, R.weights, maxCtx, prompt, steps, -1, opt, cfg, out, spec, stats,
                &endPos)) {
        report("real_mtp_hello16", false, "integrated 失败: " + out.why);
        return;
    }
    info(accLine("real_mtp_hello16", spec.stats));
    const bool tokensOk = out.tokens == gref.tokens && out.tokens.size() == steps;
    const bool logitsOk = logitsBitEqual(out.step_logits, gref.step_logits);
    const bool glueOk = spec.spec_active && stats.source == "mtp" && stats.source_available &&
                        stats.glue_active && stats.nextn_fail_count == 0;
    const bool draftOk = spec.stats.draft_calls > 0 && spec.stats.empty_blocks == 0;
    std::string why;
    const bool rollOk = rollInvariants(spec, "mtp", why);
    report("real_mtp_hello16", tokensOk && logitsOk && glueOk && draftOk && rollOk,
           "tokens=" + std::to_string(tokensOk) + " logits=" + std::to_string(logitsOk) +
               " glue=" + std::to_string(glueOk) + " draft=" + std::to_string(draftOk) +
               " roll=" + std::to_string(rollOk) + " " + why,
           "tokens=" + std::to_string(out.tokens.size()) +
               " rounds=" + std::to_string(spec.rounds.size()));
}

// I04 复审 N4 硬门：同历史下「直接 append 带 hook」vs「批量 append + commit 重放带 hook」
// 的 nextn pred 逐位一致（并核对 nextn 槽 KV/indexer/pending_h 逐字节一致）。
void testRealMtpN4Gate(RealEnv& R) {
    const std::string sidecar =
        envOrDefault("IINT_MTP_SIDECAR", R.modelDir + "/mtp-Qwen4-35B-A3B-Q4_0.gguf");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(sidecar, ec) || ec) {
        skip("real_mtp_n4_gate", "侧车不存在: " + sidecar);
        return;
    }
    engine::MtpDraftSource src(engine::MtpDraftConfig{sidecar, 1, false});
    src.bind_runtime(R.fx.cache, R.fx.queues, R.fx.pool);
    std::string err;
    if (!src.load(&err)) {
        report("real_mtp_n4_gate", false, "侧车加载失败: " + err);
        return;
    }
    const engine::Qwen4expNextnHook hook = src.hook();
    const auto& hp = R.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::uint32_t maxCtx = 4096;
    const std::vector<std::int32_t> prompt = {14556};
    const std::vector<std::int32_t> toks = {11, 353, 599, 264};  // k=4 候选；commit 重放到 3
    const std::uint32_t s = 3;

    rt::BufferId logitsBuf = 0;
    void* logitsP = nullptr;
    if (!allocBuf(R.fx.pool, 4ull * vocab * sizeof(float), logitsBuf, logitsP, err)) {
        report("real_mtp_n4_gate", false, err);
        return;
    }
    Qwen4expSession A, B, ck;
    if (!engine::open_qwen4exp_session(R.fx.pool, R.plan, maxCtx, A).ok() ||
        !engine::open_qwen4exp_session(R.fx.pool, R.plan, maxCtx, B).ok() ||
        !engine::open_qwen4exp_session(R.fx.pool, R.plan, maxCtx, ck).ok()) {
        report("real_mtp_n4_gate", false, "open 失败");
        return;
    }
    bool ok = src.attach_session(R.fx.pool, A, &err) && src.attach_session(R.fx.pool, B, &err) &&
              src.attach_session(R.fx.pool, ck, &err);
    std::string step = "attach";
    HybridStatus st;
    // A：直接 append 带 hook（prefill + s 步 T=1）
    if (ok) {
        step = "A.prefill";
        st = engine::append_qwen4exp_session(R.fx.cache, R.fx.queues, R.fx.pool, R.plan,
                                             R.weights, A, prompt.data(), 1, logitsBuf, "n4.a",
                                             engine::Qwen4expLayerExport{}, &hook);
        ok = st.ok();
    }
    for (std::uint32_t i = 0; ok && i < s; ++i) {
        step = "A.step" + std::to_string(i);
        st = engine::append_qwen4exp_session(R.fx.cache, R.fx.queues, R.fx.pool, R.plan, R.weights,
                                             A, &toks[i], 1, logitsBuf, "n4.a",
                                             engine::Qwen4expLayerExport{}, &hook);
        ok = st.ok();
    }
    // B：prefill → fork checkpoint → 批量 append k=4 带 hook → commit 重放到 p+s 带 hook
    if (ok) {
        step = "B.prefill";
        st = engine::append_qwen4exp_session(R.fx.cache, R.fx.queues, R.fx.pool, R.plan,
                                             R.weights, B, prompt.data(), 1, logitsBuf, "n4.b",
                                             engine::Qwen4expLayerExport{}, &hook);
        ok = st.ok();
    }
    if (ok) {
        step = "B.fork";
        st = engine::fork_qwen4exp_session(R.fx.pool, R.plan, B, ck);
        ok = st.ok();
    }
    if (ok) {
        step = "B.batch";
        st = engine::append_qwen4exp_session(R.fx.cache, R.fx.queues, R.fx.pool, R.plan,
                                             R.weights, B, toks.data(), 4, logitsBuf, "n4.b",
                                             engine::Qwen4expLayerExport{}, &hook);
        ok = st.ok();
    }
    std::uint32_t replayed = 0;
    if (ok) {
        step = "B.commit";
        st = engine::commit_qwen4exp_session(R.fx.cache, R.fx.queues, R.fx.pool, R.plan, R.weights,
                                             B, ck, 1 + s, &replayed, 0, "n4.b", &hook);
        ok = st.ok();
    }
    if (!ok) {
        report("real_mtp_n4_gate", false,
               "运行失败 @" + step + ": code=" + std::to_string(static_cast<int>(st.code)) +
                   " object=" + st.object + " msg=" + st.message + " err=" + err);
        engine::release_qwen4exp_session(R.fx.pool, &A);
        engine::release_qwen4exp_session(R.fx.pool, &B);
        engine::release_qwen4exp_session(R.fx.pool, &ck);
        return;
    }
    const bool posOk = A.position == 1 + s && B.position == 1 + s &&
                       A.tokens_seen == B.tokens_seen && replayed == s;
    const engine::MtpNextnPred pa = *static_cast<const engine::MtpNextnPred*>(A.nextn_pred_cpu);
    const engine::MtpNextnPred pb = *static_cast<const engine::MtpNextnPred*>(B.nextn_pred_cpu);
    const bool predOk = std::memcmp(&pa, &pb, sizeof(engine::MtpNextnPred)) == 0 &&
                        pa.valid == 1 && pa.position == 1 + s;
    const auto& si = src.sidecar();
    const std::uint64_t kvB = 2ull * static_cast<std::uint64_t>(si.n_head_kv) * maxCtx *
                              static_cast<std::uint64_t>(si.head_dim) * sizeof(float);
    const std::uint64_t idxB =
        static_cast<std::uint64_t>(maxCtx) * static_cast<std::uint64_t>(si.idx_dim) * sizeof(float);
    const std::uint64_t pendB =
        static_cast<std::uint64_t>(si.hc) * static_cast<std::uint64_t>(si.n_embd) * sizeof(float);
    const bool kvOk = A.nextn_kv_cpu != nullptr && B.nextn_kv_cpu != nullptr &&
                      std::memcmp(A.nextn_kv_cpu, B.nextn_kv_cpu, kvB) == 0;
    const bool idxOk = A.nextn_indexer_cpu != nullptr && B.nextn_indexer_cpu != nullptr &&
                       std::memcmp(A.nextn_indexer_cpu, B.nextn_indexer_cpu, idxB) == 0;
    const bool pendOk = A.nextn_pending_h_cpu != nullptr && B.nextn_pending_h_cpu != nullptr &&
                        std::memcmp(A.nextn_pending_h_cpu, B.nextn_pending_h_cpu, pendB) == 0;
    // draft 在两侧逐位一致
    const engine::DraftBlock da = src.draft(
        engine::PromptState{A.tokens_seen, engine::MtpDraftSource::prediction_buffer(A), A.position},
        R.plan);
    const engine::DraftBlock db = src.draft(
        engine::PromptState{B.tokens_seen, engine::MtpDraftSource::prediction_buffer(B), B.position},
        R.plan);
    const bool draftOk = da.tokens.size() == 1 && da.tokens == db.tokens &&
                         da.confidence == db.confidence;
    engine::release_qwen4exp_session(R.fx.pool, &A);
    engine::release_qwen4exp_session(R.fx.pool, &B);
    engine::release_qwen4exp_session(R.fx.pool, &ck);
    report("real_mtp_n4_gate", posOk && predOk && kvOk && idxOk && pendOk && draftOk,
           "pos=" + std::to_string(posOk) + " pred=" + std::to_string(predOk) +
               " kv=" + std::to_string(kvOk) + " idx=" + std::to_string(idxOk) +
               " pend=" + std::to_string(pendOk) + " draft=" + std::to_string(draftOk),
           "replayed=" + std::to_string(replayed) + " pred.pos=" + std::to_string(pa.position) +
               " pred.token=" + std::to_string(pa.token) + " draft.token=" +
               std::to_string(da.tokens.empty() ? -1 : da.tokens[0]));
}

void testRealDflash(RealEnv& R) {
    const std::string dflashDir = envOrDefault("IINT_DFLASH_DIR", IINT_DFLASH_DIR_DEFAULT);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dflashDir + "/config.json", ec) || ec) {
        skip("real_dflash_france16", "DFlash 模型目录不存在: " + dflashDir);
        return;
    }
    const auto& hp = R.plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    tok::Tokenizer tokenizer;
    std::string tokErr;
    bool tokLoaded = false;
    for (const auto& shard : hp.shards) {
        if (tok::Tokenizer::loadFromGguf(
                (std::filesystem::path(R.modelDir) / shard.name).string(), tokenizer, &tokErr)) {
            tokLoaded = true;
            break;
        }
    }
    std::vector<std::int32_t> prompt;
    const bool encOk = tokLoaded && tokenizer.encode("The capital of France is", prompt, &tokErr) &&
                       !prompt.empty();
    if (!encOk) {
        report("real_dflash_france16", false, "分词失败: " + tokErr);
        return;
    }
    const std::uint32_t steps = 16;
    const std::uint32_t maxCtx = 4096;
    GenOut gref, out;
    if (!runG10(R.fx, R.plan, R.weights, maxCtx, prompt, steps, -1, gref)) {
        report("real_dflash_france16", false, "G10 参照失败: " + gref.why);
        return;
    }
    SourceEnv env;
    env.spec.set("1");
    env.source.set("dflash");
    engine::Qwen4expIntOptions opt;
    opt.source = "dflash";
    opt.require_env = false;
    opt.dflash_dir = dflashDir;
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = 8;
    cfg.collect_step_logits = true;
    engine::Qwen4expSpecResult spec;
    engine::Qwen4expIntStats stats;
    std::uint32_t endPos = 0;
    if (!runInt(R.fx, R.plan, R.weights, maxCtx, prompt, steps, -1, opt, cfg, out, spec, stats,
                &endPos)) {
        report("real_dflash_france16", false, "integrated 失败: " + out.why);
        return;
    }
    info(accLine("real_dflash_france16", spec.stats));
    const bool tokensOk = out.tokens == gref.tokens && out.tokens.size() == steps;
    const bool logitsOk = logitsBitEqual(out.step_logits, gref.step_logits);
    const bool glueOk = spec.spec_active && stats.source == "dflash" &&
                        stats.source_available && stats.glue_active && stats.features_tokens > 0 &&
                        stats.features_fed == endPos;
    const bool draftOk = spec.stats.draft_calls > 0 && spec.stats.drafted_tokens > 0 &&
                         spec.stats.empty_blocks == 0;
    std::string why;
    const bool rollOk = rollInvariants(spec, "dflash", why);
    report("real_dflash_france16", tokensOk && logitsOk && glueOk && draftOk && rollOk,
           "tokens=" + std::to_string(tokensOk) + " logits=" + std::to_string(logitsOk) +
               " glue=" + std::to_string(glueOk) + " draft=" + std::to_string(draftOk) +
               " roll=" + std::to_string(rollOk) + " " + why,
           "prompt_tokens=" + std::to_string(prompt.size()) +
               " tokens=" + std::to_string(out.tokens.size()) +
               " rounds=" + std::to_string(spec.rounds.size()) +
               " features_fed=" + std::to_string(stats.features_fed) +
               " endPos=" + std::to_string(endPos));

    // 锚点口径（I05 找茬 B1）：正确 anchor → accepted>=1；故意错位 anchor → first_mismatch==0。
    engine::DFlashWeights dw;
    std::string err;
    if (!engine::load_dflash_weights(dflashDir, &dw, &err)) {
        report("real_dflash_anchor_alignment", false, "DFlash 权重加载失败: " + err);
        return;
    }
    const std::uint32_t P = static_cast<std::uint32_t>(prompt.size());
    const std::uint32_t nE = static_cast<std::uint32_t>(hp.n_embd);
    bool okCorrect = false, okWrong = false;
    std::string detail;
    for (int variant = 0; variant < 2; ++variant) {
        engine::DFlashDraftSource src(engine::DFlashDraftConfig{dflashDir, 0, false});
        engine::DFlashQwen4expTarget tgt;
        engine::DFlashTargetHooks hooks;
        engine::dflash_target_hooks_qwen4exp(R.weights, nE, vocab, &tgt, &hooks);
        src.set_target_hooks(hooks);
        if (!src.load(&err)) {
            report("real_dflash_anchor_alignment", false, "DFlash 加载失败: " + err);
            return;
        }
        Qwen4expSession s, ck;
        if (!engine::open_qwen4exp_session(R.fx.pool, R.plan, maxCtx, s).ok() ||
            !engine::open_qwen4exp_session(R.fx.pool, R.plan, maxCtx, ck).ok()) {
            report("real_dflash_anchor_alignment", false, "open 失败");
            return;
        }
        TestExport ex;
        ex.setup(dw.config.target_layer_ids, nE, P);
        TBufs tb(R.fx.pool);
        Buf lb;
        if (!tb.allocFloats(static_cast<std::size_t>(P) * vocab, lb, err)) {
            report("real_dflash_anchor_alignment", false, err);
            return;
        }
        HybridStatus st = engine::append_qwen4exp_session(
            R.fx.cache, R.fx.queues, R.fx.pool, R.plan, R.weights, s, prompt.data(), P, lb.id,
            "i-int.real.anchor", ex.spec);
        if (!st.ok()) {
            report("real_dflash_anchor_alignment", false, "prefill: " + st.message);
            return;
        }
        const float* lastRow = static_cast<const float*>(lb.ptr) +
                               static_cast<std::size_t>(P - 1) * vocab;
        std::vector<float> lastLogits(lastRow, lastRow + vocab);
        if (!src.append_context_features(ex.pack(P), P, 0, &err)) {
            report("real_dflash_anchor_alignment", false, "append_context_features: " + err);
            return;
        }
        const std::int32_t best = argmaxVec(lastLogits.data(), vocab);
        const std::int32_t anchor =
            (variant == 0) ? best : static_cast<std::int32_t>((best + 1) % vocab);
        src.set_anchor_token(anchor, P);
        const engine::DraftBlock d =
            src.draft(engine::PromptState{s.tokens_seen, 0, s.position}, R.plan);
        if (d.tokens.empty() || d.tokens[0] != anchor) {
            report("real_dflash_anchor_alignment", false, "draft 空块或 D[0]!=anchor");
            return;
        }
        st = engine::fork_qwen4exp_session(R.fx.pool, R.plan, s, ck);
        if (!st.ok()) {
            report("real_dflash_anchor_alignment", false, "fork: " + st.message);
            return;
        }
        engine::VerifyOptions vo;
        vo.eos_id = -1;
        vo.emit_budget = 16;
        engine::VerifyResult vr;
        st = engine::verify_draft(R.fx.cache, R.fx.queues, R.fx.pool, R.plan, R.weights, s, ck, d,
                                  lastLogits.data(), vr, vo);
        engine::release_qwen4exp_session(R.fx.pool, &s);
        engine::release_qwen4exp_session(R.fx.pool, &ck);
        if (!st.ok()) {
            report("real_dflash_anchor_alignment", false, "verify: " + st.message);
            return;
        }
        if (variant == 0) {
            // 正确 anchor：D[0]==argmax → accepted>=1（核心断言）；bonus 是位置 p+m 的 argmax。
            okCorrect = (vr.accepted >= 1 && vr.first_mismatch >= 1 && d.tokens[0] == best);
            detail += "correct{accepted=" + std::to_string(vr.accepted) +
                      ",m=" + std::to_string(vr.first_mismatch) + "} ";
        } else {
            okWrong = (vr.first_mismatch == 0 && vr.accepted == 0 && vr.bonus_token == best &&
                       d.tokens[0] != best);
            detail += "wrong{accepted=" + std::to_string(vr.accepted) +
                      ",m=" + std::to_string(vr.first_mismatch) + "} ";
        }
    }
    report("real_dflash_anchor_alignment", okCorrect && okWrong,
           "correct=" + std::to_string(okCorrect) + " wrong=" + std::to_string(okWrong), detail);
}


}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    if (argc > 1) mode = argv[1];
    if (mode != "all" && mode != "synth" && mode != "real" && mode != "n4") {
        std::fprintf(stderr, "usage: qwen4exp_int_selftest [all|synth|real|n4]\n");
        return 2;
    }
    const bool doSynth = (mode == "all" || mode == "synth");
    const bool doReal = (mode == "all" || mode == "real" || mode == "n4");
    if (doSynth) {
        testSynthLookupClosedLoop();
        testSynthMtpClosedLoop();
        testSynthDflashClosedLoop();
        testSynthDflashAnchorAlignment();
        testSynthDflashK02Overlap();
        testSynthK02OverlapHitPath();
        testSynthSwitchMatrix();
        testSynthRopeCacheTxnSemantics();
    }
    if (doReal) {
        RealEnv R;
        if (!R.fx.device.available()) {
            skip("real", "设备不可用");
        } else if (!R.init()) {
            skip("real", R.why);
        } else if (mode == "n4") {
            testRealMtpN4Gate(R);
        } else {
            testRealLookup(R);
            testRealMtp(R);
            testRealMtpN4Gate(R);
            testRealDflash(R);
        }
    }
    std::printf("[qwen4exp_int_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return 5;
    return g_failures == 0 ? 0 : 4;
}
