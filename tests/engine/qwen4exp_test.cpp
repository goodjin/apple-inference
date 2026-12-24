// tests/engine/qwen4exp_test.cpp —— G09.hybrid 自测（qwen4exp_selftest）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §1.3 / §2.1 / §2.2 / §2.4 / §3.2 /
// §3.3 / §4 / §5.1 / §5.2 / §7.2 G09 行 / §10.2-⑯ / §11。
//
// 覆盖：
//   A. 合成层序（离线，不依赖真模型）：
//      - 合成小模型（3 层：SSM / PLE / ATTN，n_embd=256、hc=2、hc_lr=32、
//        n_expert=4、n_used=2、n_head=2、n_kv_head=1、head_dim=256、
//        indexer 2 头×64 维、ratio=4）；
//      - 单个 SSM 层接线：engine::run_qwen4exp_layer 的输出与「按设计 §2.1 顺序
//        直接调模块函数」的参照逐元素比对（2 步，验证 state/conv 历史跨步传递）；
//      - 单个 PLE 层接线（位置 0 / 位置 1：验证 prev_tokens / tokens_seen 与
//        PLE 卷积历史跨步传递）；
//      - 单个 ATTN 层接线（5 步，pos 0..4：pos=4 时 n_kv=5 触发 QSA 整块池化
//        + 打分 + top_k + 稀疏注意力；对拍参照的 kv_state 与 indexer raw k）；
//      - 40 层合成栈 + 输出头：run_qwen4exp_stack / run_qwen4exp_final /
//        append_qwen4exp_session / generate_qwen4exp 与逐层参照一致；
//      - 输入嵌入行解码（Q8_0）与 hc 流广播；会话 clear 重放一致；
//      - 参数拒收（层号越界、tokens=0、超 max_ctx、缓冲别名）。
//   B. 真实主模型（门控：模型目录或 spec 或 oracle logits 缺失则 SKIP）：
//      - 分词 "hello" → [14556]（G00-tok）；
//      - 16 步 greedy 生成（≤16 步）：逐步 argmax 与 llama-debug
//        `--save-logits` 的 oracle 逐步一致；logits max_abs 记录并判定（档 F）；
//      - 打印设备 maxBufferLength（§10.2-⑯）。
//
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"

#include "attention.hpp"
#include "buffer.hpp"
#include "device.hpp"
#include "gemm.hpp"
#include "gemv.hpp"
#include "kernels.hpp"
#include "pipeline.hpp"
#include "q4_1_cpu.hpp"
#include "queue.hpp"
#include "qwen4exp_kernels_gdn.hpp"
#include "qwen4exp_kernels_hc.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "qwen4exp_kernels_qsa.hpp"
#include "runtime.hpp"
#include "test_support.hpp"
#include "tokenizer.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using engine::Qwen4expLayerKind;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expTensor;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

// ---------------------------------------------------------------------------
// 编码辅助（合成权重用；不调用被测代码）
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

SynthCfg cfg40() {
    SynthCfg c;
    c.block_count = 40;
    c.recurrent.assign(40, 1);
    c.ratios.assign(40, 0);
    for (int il = 3; il < 40; il += 4) {
        c.recurrent[static_cast<std::size_t>(il)] = 0;
        c.ratios[static_cast<std::size_t>(il)] = 4;
    }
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

bool uploadFloats(const Buf& b, const std::vector<float>& vals) {
    if (vals.size() * sizeof(float) > b.bytes) return false;
    if (!vals.empty()) std::memcpy(b.ptr, vals.data(), vals.size() * sizeof(float));
    return true;
}

std::vector<float> downloadFloats(const Buf& b, std::size_t n) {
    std::vector<float> out(n);
    if (n * sizeof(float) <= b.bytes) {
        std::memcpy(out.data(), b.ptr, n * sizeof(float));
    }
    return out;
}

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
                           rt::BufferId* inject, rt::BufferId* fused) -> bool {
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
            // H03 ①：额外上传整张融合张量（[hc_lr+hc, hc_dim] 行连续），供 FUSE_HC 对拍；
            // 关态不读它（off 路径仍用 down/inject 两块）。
            if (fused != nullptr) {
                void* p = nullptr;
                if (!allocBuf(pool, bytes.size(), *fused, p, err)) return false;
                std::memcpy(p, bytes.data(), bytes.size());
            }
            return true;
        };

        if (!up("hc_attn_norm", &lw.hc_attn_norm)) return false;
        if (!upSplit("hc_attn_down_inject", &lw.hc_attn_down_dtype, &lw.hc_attn_down,
                     &lw.hc_attn_inject, &lw.hc_attn_down_inject_fused))
            return false;
        lw.hc_attn_inject_dtype = lw.hc_attn_down_dtype;
        if (!up("hc_attn_up", &lw.hc_attn_up)) return false;
        mapDtype(desc.find("hc_attn_up")->dtype, &lw.hc_attn_up_dtype);
        if (!up("hc_ffn_norm", &lw.hc_ffn_norm)) return false;
        if (!upSplit("hc_ffn_down_inject", &lw.hc_ffn_down_dtype, &lw.hc_ffn_down,
                     &lw.hc_ffn_inject, &lw.hc_ffn_down_inject_fused))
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
// 参照实现（按设计 §2.1 顺序直接调模块函数；与 engine 实现独立编写，
// 用来验证 total 层的「接线正确」：输入/输出缓冲、布局、顺序、状态传递）。
// ---------------------------------------------------------------------------

struct RefModel {
    Fx* fx = nullptr;
    const Qwen4expPlan* plan = nullptr;
    const engine::Qwen4expWeights* w = nullptr;
    std::uint32_t max_ctx = 0;
    // 参照状态（每层）
    std::vector<Buf> ssmConv;   // [K-1, conv_dim]
    std::vector<Buf> ssmState;  // [n_vh, hd, hd]
    std::vector<Buf> pleHist;   // [hist_len, hc_dim]
    std::vector<Buf> kvState;   // [2, n_kv_head, max_ctx, head_dim]
    std::vector<std::vector<float>> idxCache;  // host raw k [max_ctx, idx_dim]
    std::vector<std::vector<std::int32_t>> tokensSeen;

    bool init(Fx& f, const Qwen4expPlan& p, const engine::Qwen4expWeights& weights,
              std::uint32_t maxCtx, std::string& err) {
        fx = &f;
        plan = &p;
        w = &weights;
        max_ctx = maxCtx;
        const auto& hp = p.hparams();
        const int g_emm = hp.n_embd;
        (void)g_emm;
        const std::size_t nl = static_cast<std::size_t>(hp.block_count);
        ssmConv.assign(nl, Buf{});
        ssmState.assign(nl, Buf{});
        pleHist.assign(nl, Buf{});
        kvState.assign(nl, Buf{});
        idxCache.assign(nl, {});
        tokensSeen.assign(nl, {});
        TBufs ts(f.pool);
        for (int il = 0; il < hp.block_count; ++il) {
            const auto k = p.layer_kind(il);
            const std::size_t li = static_cast<std::size_t>(il);
            if (k == Qwen4expLayerKind::Attn) {
                Buf b;
                if (!ts.allocFloats(static_cast<std::uint64_t>(2) * hp.n_head_kv * maxCtx *
                                        hp.head_dim,
                                    b, err))
                    return false;
                std::memset(b.ptr, 0, static_cast<std::size_t>(b.bytes));
                kvState[li] = b;
                idxCache[li].assign(static_cast<std::size_t>(maxCtx) * hp.indexer_key_length, 0.0f);
            } else {
                Buf cb, sb;
                if (!ts.allocFloats(static_cast<std::uint64_t>(hp.ssm_d_conv - 1) * hp.ssm_conv_dim,
                                    cb, err))
                    return false;
                std::memset(cb.ptr, 0, static_cast<std::size_t>(cb.bytes));
                ssmConv[li] = cb;
                if (!ts.allocFloats(static_cast<std::uint64_t>(hp.ssm_dt_rank) * hp.ssm_state *
                                        hp.ssm_state,
                                    sb, err))
                    return false;
                std::memset(sb.ptr, 0, static_cast<std::size_t>(sb.bytes));
                ssmState[li] = sb;
                if (k == Qwen4expLayerKind::Ple) {
                    Buf hb;
                    const std::uint64_t histLen =
                        static_cast<std::uint64_t>(hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
                    if (!ts.allocFloats(histLen * hp.hc_dim, hb, err)) return false;
                    std::memset(hb.ptr, 0, static_cast<std::size_t>(hb.bytes));
                    pleHist[li] = hb;
                }
            }
        }
        // 持久缓冲接管：ts 不释放，登记到 persistIds 由 release() 统一归还
        ts.keep = true;
        persistIds.clear();
        for (int il = 0; il < hp.block_count; ++il) {
            const std::size_t li = static_cast<std::size_t>(il);
            if (kvState[li].id != 0) persistIds.push_back(kvState[li].id);
            if (ssmConv[li].id != 0) persistIds.push_back(ssmConv[li].id);
            if (ssmState[li].id != 0) persistIds.push_back(ssmState[li].id);
            if (pleHist[li].id != 0) persistIds.push_back(pleHist[li].id);
        }
        return true;
    }

    std::vector<rt::BufferId> persistIds;

    void release() {
        for (rt::BufferId id : persistIds) {
            if (id != 0 && fx != nullptr) fx->pool.release(id, "g09.selftest");
        }
        persistIds.clear();
    }
};

// 参照 hc_mix / hc_combine / moe
bool refHcMix(Fx& fx, const engine::HcMixParams& mp, rt::BufferId x,
              const engine::HcMixWeights& mw, rt::BufferId mixed, rt::BufferId inject,
              std::string& err) {
    const engine::Qwen4expStatus st =
        engine::hc_mix(fx.cache, fx.queues, fx.pool, mp, x, mw, mixed, inject, nullptr,
                       "g09.ref");
    if (!st.ok()) {
        err = "ref hc_mix 失败: " + st.message;
        return false;
    }
    return true;
}

bool refHcCombine(Fx& fx, const engine::HcCombineParams& cp, rt::BufferId residual,
                  rt::BufferId blockOut, rt::BufferId inject, rt::BufferId cur,
                  std::string& err) {
    const engine::Qwen4expStatus st =
        engine::hc_combine(fx.cache, fx.queues, cp, residual, blockOut, inject, cur, "g09.ref");
    if (!st.ok()) {
        err = "ref hc_combine 失败: " + st.message;
        return false;
    }
    return true;
}

bool refGemm(Fx& fx, engine::WeightDtype dt, rt::BufferId w, rt::BufferId x, rt::BufferId y,
             std::uint32_t n, std::uint32_t rows, std::uint32_t tokens, std::string& err) {
    const engine::Qwen4expStatus st =
        engine::gemm_apply(dt, fx.cache, fx.queues, w, x, y, n, rows, tokens, "g09.ref");
    if (!st.ok()) {
        err = "ref gemm 失败: " + st.message;
        return false;
    }
    return true;
}

bool refFfn(Fx& fx, const engine::Qwen4expHparams& hp, const engine::Qwen4expLayerWeights& lw,
            rt::BufferId cur, rt::BufferId out, std::uint32_t tokens, std::string& err) {
    engine::MoeRouteResult route;
    engine::MoeStatus ms = engine::moe_route(
        fx.cache, fx.queues, fx.pool, cur, lw.ffn_gate_inp,
        static_cast<std::uint32_t>(hp.n_embd), tokens, route,
        static_cast<std::uint32_t>(hp.n_expert), static_cast<std::uint32_t>(hp.n_expert_used),
        "g09.ref");
    if (!ms.ok()) {
        err = "ref moe_route 失败: " + ms.message;
        return false;
    }
    ms = engine::moe_experts(
        fx.cache, fx.queues, fx.pool, cur, lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps,
        lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
        route.expert_ids.data(), route.weights.data(), out,
        static_cast<std::uint32_t>(hp.n_embd), static_cast<std::uint32_t>(hp.n_ff_exp), tokens,
        static_cast<std::uint32_t>(hp.n_expert), static_cast<std::uint32_t>(hp.n_expert_used),
        "g09.ref");
    if (!ms.ok()) {
        err = "ref moe_experts 失败: " + ms.message;
        return false;
    }
    return true;
}

// 参照：单层（返回输出 res_hc_out 所在 Buf 的内容由调用方给）
bool refLayer(Fx& fx, RefModel& rm, const engine::Qwen4expWeights& w, int il,
              const std::vector<float>& resIn, const std::int32_t* token_ids,
              std::uint32_t tokens, std::uint32_t posStart, std::vector<float>* resOut,
              std::string& err) {
    const Qwen4expPlan& plan = *rm.plan;
    const auto& hp = plan.hparams();
    const engine::Qwen4expLayerWeights& lw = w.layers[static_cast<std::size_t>(il)];
    const auto kind = plan.layer_kind(il);
    const std::size_t li = static_cast<std::size_t>(il);
    TBufs tb(fx.pool);

    Buf resBuf, hcInBuf, curBuf, injectAttnBuf, blockBuf, res2Buf, cur2Buf, injectFfnBuf, ffnBuf,
        outBuf;
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.hc_dim, resBuf, err)) return false;
    uploadFloats(resBuf, resIn);
    hcInBuf = resBuf;

    if (kind == Qwen4expLayerKind::Ple) {
        // PLE：哈希 + 查表 + ple_inject
        const std::uint32_t pleHeads =
            static_cast<std::uint32_t>(hp.ple_heads_per_ngram * (hp.ple_ngram_size - 1));
        const std::uint32_t pleDim = pleHeads * static_cast<std::uint32_t>(hp.n_embd_per_layer);
        engine::PleHashConfig cfg;
        cfg.layer_multipliers.assign(hp.ple_layer_multipliers.begin(),
                                     hp.ple_layer_multipliers.end());
        cfg.head_vocab_sizes.assign(hp.ple_head_vocab_sizes.begin(),
                                    hp.ple_head_vocab_sizes.end());
        cfg.head_offsets.assign(hp.ple_head_offsets.begin(), hp.ple_head_offsets.end());
        cfg.n_gram = static_cast<std::uint32_t>(hp.ple_ngram_size);
        cfg.heads_per_ngram = static_cast<std::uint32_t>(hp.ple_heads_per_ngram);
        std::vector<float> pleEmb(static_cast<std::size_t>(tokens) * pleDim, 0.0f);
        auto tokenAt = [&](std::uint32_t pos) -> std::int32_t {
            if (pos < posStart) return rm.tokensSeen[li][pos];
            return token_ids[pos - posStart];
        };
        std::vector<std::int64_t> ctx(static_cast<std::size_t>(hp.ple_ngram_size));
        std::vector<std::int64_t> rows(pleHeads);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            const std::uint32_t pos = posStart + t;
            std::vector<std::int64_t> prev;
            for (std::uint32_t k = 1; k <= static_cast<std::uint32_t>(hp.ple_ngram_size - 1) && k <= pos;
                 ++k) {
                prev.push_back(tokenAt(pos - k));
            }
            engine::Qwen4expStatus qs = engine::ple_context(
                token_ids[t], prev.empty() ? nullptr : prev.data(), prev.size(),
                static_cast<std::uint32_t>(hp.ple_ngram_size), hp.ple_eos_token_id, ctx.data(),
                "g09.ref");
            if (!qs.ok()) {
                err = "ref ple_context: " + qs.message;
                return false;
            }
            qs = engine::ple_hash_rows(ctx.data(), cfg, rows.data(), "g09.ref");
            if (!qs.ok()) {
                err = "ref ple_hash_rows: " + qs.message;
                return false;
            }
            for (int h = 0; h < static_cast<int>(pleHeads); ++h) {
                const std::uint64_t row = static_cast<std::uint64_t>(rows[static_cast<std::size_t>(h)]);
                const std::uint8_t* bytes = w.ple_table.at(
                    row * w.ple_table_row_bytes, w.ple_table_row_bytes);
                if (bytes == nullptr) {
                    err = "ref ple_table 越界";
                    return false;
                }
                std::vector<float> rowVals(static_cast<std::size_t>(hp.n_embd_per_layer));
                const std::uint32_t blocks =
                    static_cast<std::uint32_t>(hp.n_embd_per_layer) / 32u;
                for (std::uint32_t b = 0; b < blocks; ++b) {
                    const std::uint8_t* p = bytes + b * 18u;
                    const std::uint16_t bits = static_cast<std::uint16_t>(
                        p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
                    const float d = rt::q4_1_fp16_to_float(bits);
                    for (std::uint32_t j = 0; j < 16u; ++j) {
                        rowVals[b * 32u + j] = d * kIq4Lut[p[2u + j] & 0x0Fu];
                        rowVals[b * 32u + 16u + j] = d * kIq4Lut[p[2u + j] >> 4];
                    }
                }
                std::memcpy(&pleEmb[(static_cast<std::size_t>(t) * pleHeads + h) *
                                        hp.n_embd_per_layer],
                            rowVals.data(), static_cast<std::size_t>(hp.n_embd_per_layer) *
                                                sizeof(float));
            }
        }
        Buf embBuf, pleOut;
        if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * pleDim, embBuf, err)) return false;
        uploadFloats(embBuf, pleEmb);
        if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.hc_dim, pleOut, err))
            return false;
        engine::PleInjectParams pp;
        pp.n_embd = static_cast<std::uint32_t>(hp.n_embd);
        pp.hc = static_cast<std::uint32_t>(hp.hc);
        pp.ple_dim = pleDim;
        pp.kernel_size = static_cast<std::uint32_t>(hp.ple_conv_kernel);
        pp.dilation = static_cast<std::uint32_t>(hp.ple_ngram_size);
        pp.tokens = tokens;
        pp.hist_len =
            static_cast<std::uint32_t>((hp.ple_conv_kernel - 1) * hp.ple_ngram_size);
        pp.eps = static_cast<float>(hp.rms_eps);
        engine::PleInjectWeights pw;
        pw.key = lw.ple_key;
        pw.value = lw.ple_value;
        pw.norm_key = lw.ple_norm_key;
        pw.norm_query = lw.ple_norm_query;
        pw.norm_conv = lw.ple_norm_conv;
        pw.conv1d = lw.ple_conv1d;
        pw.key_dtype = lw.ple_key_dtype;
        pw.value_dtype = lw.ple_value_dtype;
        pw.conv_bf16 = lw.ple_conv_bf16;
        Buf newHist;
        if (!tb.allocFloats(static_cast<std::uint64_t>(pp.hist_len) * hp.hc_dim, newHist, err))
            return false;
        engine::Qwen4expStatus ps =
            engine::ple_inject(fx.cache, fx.queues, fx.pool, pp, pw, hcInBuf.id, embBuf.id,
                               rm.pleHist[li].id, newHist.id, pleOut.id, nullptr, "g09.ref");
        if (!ps.ok()) {
            err = "ref ple_inject: " + ps.message;
            return false;
        }
        std::memcpy(rm.pleHist[li].ptr, newHist.ptr,
                    static_cast<std::size_t>(rm.pleHist[li].bytes));
        hcInBuf = pleOut;
    }

    // 注意：这里为了简洁，参照用「每步新建历史缓冲 + swap」逻辑；上面的 ple 分支已处理。
    // attn 侧 HC mix
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.n_embd, curBuf, err)) return false;
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.hc, injectAttnBuf, err))
        return false;
    engine::HcMixParams mp;
    mp.n_embd = static_cast<std::uint32_t>(hp.n_embd);
    mp.hc = static_cast<std::uint32_t>(hp.hc);
    mp.hc_lr = static_cast<std::uint32_t>(hp.hc_lr);
    mp.tokens = tokens;
    mp.eps = static_cast<float>(hp.rms_eps);
    engine::HcMixWeights mwa;
    mwa.w_norm = lw.hc_attn_norm;
    mwa.w_down = lw.hc_attn_down;
    mwa.w_up = lw.hc_attn_up;
    mwa.w_inject = lw.hc_attn_inject;
    mwa.down_dtype = lw.hc_attn_down_dtype;
    mwa.up_dtype = lw.hc_attn_up_dtype;
    mwa.inject_dtype = lw.hc_attn_inject_dtype;
    if (!refHcMix(fx, mp, hcInBuf.id, mwa, curBuf.id, injectAttnBuf.id, err)) return false;

    // 层型子块
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.n_embd, blockBuf, err))
        return false;
    if (kind == Qwen4expLayerKind::Ssm || kind == Qwen4expLayerKind::Ple) {
        engine::GdnDims dims;
        dims.n_embd = static_cast<std::uint32_t>(hp.n_embd);
        dims.n_k_heads = static_cast<std::uint32_t>(hp.ssm_group);
        dims.n_v_heads = static_cast<std::uint32_t>(hp.ssm_dt_rank);
        dims.head_dim = static_cast<std::uint32_t>(hp.ssm_state);
        dims.tokens = tokens;
        engine::GdnInputProjectOutputs proj;
        engine::GdnStatus gs = engine::gdn_input_project(
            fx.cache, fx.queues, fx.pool, curBuf.id, lw.attn_qkv_gate, lw.qkv_dtype,
            lw.ssm_beta_alpha, lw.beta_alpha_dtype, lw.ssm_dt.data(), lw.ssm_a.data(), dims,
            proj, "g09.ref");
        if (!gs.ok()) {
            err = "ref gdn_input_project: " + gs.message;
            return false;
        }
        tb.ids.push_back(proj.qkv);
        tb.ids.push_back(proj.z);
        tb.ids.push_back(proj.beta);
        tb.ids.push_back(proj.gate);
        Buf convOut, newConv;
        if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.ssm_conv_dim, convOut, err))
            return false;
        if (!tb.allocFloats(static_cast<std::uint64_t>(hp.ssm_d_conv - 1) * hp.ssm_conv_dim,
                            newConv, err))
            return false;
        gs = engine::gdn_conv_step(fx.cache, fx.queues, proj.qkv, rm.ssmConv[li].id,
                                   lw.ssm_conv1d, convOut.id, newConv.id,
                                   static_cast<std::uint32_t>(hp.ssm_conv_dim),
                                   static_cast<std::uint32_t>(hp.ssm_d_conv), tokens, "g09.ref");
        if (!gs.ok()) {
            err = "ref gdn_conv_step: " + gs.message;
            return false;
        }
        std::memcpy(rm.ssmConv[li].ptr, newConv.ptr,
                    static_cast<std::size_t>(rm.ssmConv[li].bytes));

        const std::uint64_t vHd = static_cast<std::uint64_t>(hp.ssm_dt_rank) * hp.ssm_state;
        std::vector<float> qAll(static_cast<std::size_t>(tokens) * vHd);
        std::vector<float> kAll(qAll.size());
        std::vector<float> vAll(qAll.size());
        gs = engine::gdn_prepare_qkv(static_cast<const float*>(convOut.ptr), dims, hp.rms_eps,
                                     qAll.data(), kAll.data(), vAll.data(), "g09.ref");
        if (!gs.ok()) {
            err = "ref gdn_prepare_qkv: " + gs.message;
            return false;
        }
        // 递推（逐 token）；参照 state 缓冲用临时 new/swap
        Buf qb, kb, vb, gb, bb, ob, newState;
        if (!tb.allocFloats(vHd, qb, err) || !tb.allocFloats(vHd, kb, err) ||
            !tb.allocFloats(vHd, vb, err))
            return false;
        if (!tb.allocFloats(static_cast<std::uint64_t>(hp.ssm_dt_rank), gb, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(hp.ssm_dt_rank), bb, err) ||
            !tb.allocFloats(vHd, ob, err))
            return false;
        if (!tb.allocFloats(static_cast<std::uint64_t>(hp.ssm_dt_rank) * hp.ssm_state *
                                hp.ssm_state,
                            newState, err))
            return false;
        std::vector<float> outAll(static_cast<std::size_t>(tokens) * vHd);
        // 参照 state 当前 = rm.ssmState[li]；最后一步写回 newState 后回拷
        rt::BufferId stateCur = rm.ssmState[li].id;
        rt::BufferId stateNext = newState.id;
        for (std::uint32_t t = 0; t < tokens; ++t) {
            std::memcpy(qb.ptr, qAll.data() + static_cast<std::size_t>(t * vHd), vHd * 4);
            std::memcpy(kb.ptr, kAll.data() + static_cast<std::size_t>(t * vHd), vHd * 4);
            std::memcpy(vb.ptr, vAll.data() + static_cast<std::size_t>(t * vHd), vHd * 4);
            std::memcpy(gb.ptr, proj.gate_host + static_cast<std::size_t>(t) * hp.ssm_dt_rank,
                        static_cast<std::size_t>(hp.ssm_dt_rank) * 4);
            std::memcpy(bb.ptr, proj.beta_host + static_cast<std::size_t>(t) * hp.ssm_dt_rank,
                        static_cast<std::size_t>(hp.ssm_dt_rank) * 4);
            engine::GdnDims one = dims;
            one.tokens = 1;
            gs = engine::gdn_recurrent_step(fx.cache, fx.queues, qb.id, kb.id, vb.id, gb.id,
                                            bb.id, stateCur, ob.id, stateNext, one, "g09.ref");
            if (!gs.ok()) {
                err = "ref gdn_recurrent_step: " + gs.message;
                return false;
            }
            // 交换：若 stateCur 是 rm 的持久缓冲，下一步 stateNext 用它；把结果拷回
            if (t + 1 < tokens) {
                // 用持久缓冲与临时缓冲轮转：这里简单回拷到 rm.ssmState
                std::memcpy(rm.ssmState[li].ptr,
                            stateNext == newState.id ? newState.ptr : rm.ssmState[li].ptr,
                            static_cast<std::size_t>(rm.ssmState[li].bytes));
                // 再把 rm 状态拷进 stateNext 作为下一步的输入不可行（同缓冲）；
                // 统一：每步都从 rm.ssmState 读，结果写 newState 后回拷 rm。
            } else {
                std::memcpy(rm.ssmState[li].ptr, newState.ptr,
                            static_cast<std::size_t>(rm.ssmState[li].bytes));
            }
            std::memcpy(outAll.data() + static_cast<std::size_t>(t * vHd), ob.ptr,
                        static_cast<std::size_t>(vHd) * 4);
            stateCur = rm.ssmState[li].id;
            // 清理 newState 供下一步覆盖（内核会写满）
        }
        std::vector<float> normed(static_cast<std::size_t>(tokens) * vHd);
        gs = engine::gdn_norm_gated(outAll.data(), lw.ssm_norm_host.data(), proj.z_host, dims,
                                    hp.rms_eps, normed.data(), "g09.ref");
        if (!gs.ok()) {
            err = "ref gdn_norm_gated: " + gs.message;
            return false;
        }
        Buf normedBuf;
        if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * vHd, normedBuf, err))
            return false;
        uploadFloats(normedBuf, normed);
        if (!refGemm(fx, lw.ssm_out_dtype, lw.ssm_out, normedBuf.id, blockBuf.id,
                     static_cast<std::uint32_t>(vHd),
                     static_cast<std::uint32_t>(hp.n_embd), tokens, err))
            return false;
    } else {
        // ATTN 参照（T 逐 token）
        const std::uint32_t qRows = static_cast<std::uint32_t>(2 * hp.n_head * hp.head_dim);
        const std::uint32_t kRows = static_cast<std::uint32_t>(hp.n_head_kv * hp.head_dim);
        const std::uint32_t vRows =
            static_cast<std::uint32_t>(hp.n_head_kv * hp.value_length);
        const std::uint32_t idxQRows =
            static_cast<std::uint32_t>(hp.indexer_head_count * hp.indexer_key_length);
        Buf qgate, kraw, vraw, idxqraw, idxkraw;
        if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * qRows, qgate, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(tokens) * kRows, kraw, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(tokens) * vRows, vraw, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(tokens) * idxQRows, idxqraw, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.indexer_key_length, idxkraw,
                            err))
            return false;
        if (!refGemm(fx, lw.attn_q_dtype, lw.attn_q, curBuf.id, qgate.id,
                     static_cast<std::uint32_t>(hp.n_embd), qRows, tokens, err))
            return false;
        if (!refGemm(fx, lw.attn_k_dtype, lw.attn_k, curBuf.id, kraw.id,
                     static_cast<std::uint32_t>(hp.n_embd), kRows, tokens, err))
            return false;
        if (!refGemm(fx, lw.attn_v_dtype, lw.attn_v, curBuf.id, vraw.id,
                     static_cast<std::uint32_t>(hp.n_embd), vRows, tokens, err))
            return false;
        if (!refGemm(fx, lw.indexer_q_dtype, lw.indexer_q_proj, curBuf.id, idxqraw.id,
                     static_cast<std::uint32_t>(hp.n_embd), idxQRows, tokens, err))
            return false;
        if (!refGemm(fx, lw.indexer_k_dtype, lw.indexer_k_proj, curBuf.id, idxkraw.id,
                     static_cast<std::uint32_t>(hp.n_embd),
                     static_cast<std::uint32_t>(hp.indexer_key_length), tokens, err))
            return false;

        const std::uint64_t hdTot = static_cast<std::uint64_t>(hp.n_head) * hp.head_dim;
        std::vector<float> qH(static_cast<std::size_t>(tokens) * hdTot);
        std::vector<float> gateH(qH.size());
        const float* qg = static_cast<const float*>(qgate.ptr);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            for (int h = 0; h < hp.n_head; ++h) {
                std::memcpy(&qH[(static_cast<std::size_t>(t) * hp.n_head + h) * hp.head_dim],
                            qg + static_cast<std::size_t>(t) * qRows +
                                static_cast<std::size_t>(h) * 2 * hp.head_dim,
                            static_cast<std::size_t>(hp.head_dim) * 4);
                std::memcpy(&gateH[(static_cast<std::size_t>(t) * hp.n_head + h) * hp.head_dim],
                            qg + static_cast<std::size_t>(t) * qRows +
                                static_cast<std::size_t>(h) * 2 * hp.head_dim + hp.head_dim,
                            static_cast<std::size_t>(hp.head_dim) * 4);
            }
        }
        Buf qBuf, qNormed, kNormed, idxqNormed;
        if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hdTot, qBuf, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(tokens) * hdTot, qNormed, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(tokens) * kRows, kNormed, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(tokens) * idxQRows, idxqNormed, err))
            return false;
        uploadFloats(qBuf, qH);
        rt::Status rs = rt::grouped_rmsnorm(fx.cache, fx.queues, qBuf.id, qNormed.id,
                                            lw.attn_q_norm,
                                            static_cast<std::uint32_t>(hp.head_dim), 1,
                                            tokens * static_cast<std::uint32_t>(hp.n_head),
                                            static_cast<float>(hp.rms_eps), "g09.ref");
        if (rs.code != rt::Status::Code::Ok) {
            err = "ref q norm";
            return false;
        }
        rs = rt::grouped_rmsnorm(fx.cache, fx.queues, kraw.id, kNormed.id, lw.attn_k_norm,
                                 static_cast<std::uint32_t>(hp.head_dim), 1,
                                 tokens * static_cast<std::uint32_t>(hp.n_head_kv),
                                 static_cast<float>(hp.rms_eps), "g09.ref");
        if (rs.code != rt::Status::Code::Ok) {
            err = "ref k norm";
            return false;
        }
        rs = rt::grouped_rmsnorm(fx.cache, fx.queues, idxqraw.id, idxqNormed.id,
                                 lw.indexer_q_norm,
                                 static_cast<std::uint32_t>(hp.indexer_key_length), 1,
                                 tokens * static_cast<std::uint32_t>(hp.indexer_head_count),
                                 static_cast<float>(hp.rms_eps), "g09.ref");
        if (rs.code != rt::Status::Code::Ok) {
            err = "ref idx q norm";
            return false;
        }
        // rope（逐 token / 8 头分片）
        const std::uint32_t nDimsRot = 64;
        Buf ropeA, ropeB;
        std::uint32_t scratchFloats =
            std::max(static_cast<std::uint32_t>(hp.head_dim) * 8u,
                     static_cast<std::uint32_t>(hp.n_head_kv * hp.head_dim));
        scratchFloats = std::max(scratchFloats,
                                 static_cast<std::uint32_t>(hp.indexer_head_count *
                                                            hp.indexer_key_length));
        if (!tb.allocFloats(scratchFloats, ropeA, err) || !tb.allocFloats(scratchFloats, ropeB, err))
            return false;
        auto doRope = [&](const float* src, std::uint32_t nHeads, std::uint32_t hd,
                          std::uint32_t pos, float* dst) -> bool {
            std::memcpy(ropeA.ptr, src, static_cast<std::size_t>(nHeads) * hd * 4);
            rt::RopeParams p;
            p.n_heads = nHeads;
            p.head_dim = hd;
            p.n_dims_rot = nDimsRot;
            p.freq_base = hp.rope_freq_base;
            for (int i = 0; i < 4; ++i) {
                p.sections[static_cast<std::size_t>(i)] =
                    static_cast<std::uint32_t>(hp.rope_sections[static_cast<std::size_t>(i)]);
                p.pos[static_cast<std::size_t>(i)] = pos;
            }
            const rt::Status st = rt::rope(fx.cache, fx.queues, ropeA.id, ropeB.id, p, "g09.ref");
            if (st.code != rt::Status::Code::Ok) {
                err = "ref rope";
                return false;
            }
            std::memcpy(dst, ropeB.ptr, static_cast<std::size_t>(nHeads) * hd * 4);
            return true;
        };
        std::vector<float> qRope(qH.size());
        const float* qn = static_cast<const float*>(qNormed.ptr);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            for (int h0 = 0; h0 < hp.n_head; h0 += 8) {
                const int chunk = std::min(8, hp.n_head - h0);
                if (!doRope(qn + (static_cast<std::size_t>(t) * hp.n_head + h0) * hp.head_dim,
                            static_cast<std::uint32_t>(chunk),
                            static_cast<std::uint32_t>(hp.head_dim), posStart + t,
                            &qRope[(static_cast<std::size_t>(t) * hp.n_head + h0) *
                                   hp.head_dim]))
                    return false;
            }
        }
        std::vector<float> kRope(static_cast<std::size_t>(tokens) * kRows);
        const float* kn = static_cast<const float*>(kNormed.ptr);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            if (!doRope(kn + static_cast<std::size_t>(t) * kRows,
                        static_cast<std::uint32_t>(hp.n_head_kv),
                        static_cast<std::uint32_t>(hp.head_dim), posStart + t,
                        &kRope[static_cast<std::size_t>(t) * kRows]))
                return false;
        }
        std::vector<float> idxQRope(static_cast<std::size_t>(tokens) * idxQRows);
        const float* iqn = static_cast<const float*>(idxqNormed.ptr);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            if (!doRope(iqn + static_cast<std::size_t>(t) * idxQRows,
                        static_cast<std::uint32_t>(hp.indexer_head_count),
                        static_cast<std::uint32_t>(hp.indexer_key_length), posStart + t,
                        &idxQRope[static_cast<std::size_t>(t) * idxQRows]))
                return false;
        }
        // indexer raw k 写入参照 cache
        const float* ik = static_cast<const float*>(idxkraw.ptr);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            std::memcpy(&rm.idxCache[li][static_cast<std::size_t>(posStart + t) *
                                         hp.indexer_key_length],
                        ik + static_cast<std::size_t>(t) * hp.indexer_key_length,
                        static_cast<std::size_t>(hp.indexer_key_length) * 4);
        }
        // 逐 token attention
        std::vector<float> gated(static_cast<std::size_t>(tokens) * hdTot);
        Buf qTok, kTok, vTok, idxQTok;
        if (!tb.allocFloats(hdTot, qTok, err) || !tb.allocFloats(kRows, kTok, err) ||
            !tb.allocFloats(vRows, vTok, err) || !tb.allocFloats(idxQRows, idxQTok, err))
            return false;
        for (std::uint32_t t = 0; t < tokens; ++t) {
            const std::uint32_t pos = posStart + t;
            const std::uint32_t nKv = pos + 1;
            const int ratio = hp.compress_ratios[static_cast<std::size_t>(il)];
            const std::uint32_t nBlocks = nKv / static_cast<std::uint32_t>(ratio);
            std::memcpy(qTok.ptr, &qRope[static_cast<std::size_t>(t) * hdTot], hdTot * 4);
            std::memcpy(kTok.ptr, &kRope[static_cast<std::size_t>(t) * kRows], kRows * 4);
            std::memcpy(vTok.ptr,
                        static_cast<const float*>(vraw.ptr) + static_cast<std::size_t>(t) * vRows,
                        vRows * 4);
            std::memcpy(idxQTok.ptr, &idxQRope[static_cast<std::size_t>(t) * idxQRows],
                        idxQRows * 4);
            std::vector<float> blockScores(nBlocks, 0.0f);
            if (nBlocks > 0) {
                // 参照 cache 是 host f32；拷进 GPU 缓冲后跑 qsa_pool
                Buf kCacheGpu, pooled;
                if (!tb.allocFloats(static_cast<std::uint64_t>(nKv) * hp.indexer_key_length,
                                    kCacheGpu, err) ||
                    !tb.allocFloats(static_cast<std::uint64_t>(nBlocks) * hp.indexer_key_length,
                                    pooled, err))
                    return false;
                std::memcpy(kCacheGpu.ptr, rm.idxCache[li].data(),
                            static_cast<std::size_t>(nKv) * hp.indexer_key_length * 4);
                engine::QsaStatus qs = engine::qsa_pool(
                    fx.cache, fx.queues, kCacheGpu.id, pooled.id,
                    static_cast<std::uint32_t>(hp.indexer_key_length), nKv,
                    static_cast<std::uint32_t>(ratio), "g09.ref");
                if (!qs.ok()) {
                    err = "ref qsa_pool: " + qs.message;
                    return false;
                }
                Buf kpNorm, kpRope;
                if (!tb.allocFloats(static_cast<std::uint64_t>(nBlocks) * hp.indexer_key_length,
                                    kpNorm, err) ||
                    !tb.allocFloats(static_cast<std::uint64_t>(nBlocks) * hp.indexer_key_length,
                                    kpRope, err))
                    return false;
                rs = rt::grouped_rmsnorm(fx.cache, fx.queues, pooled.id, kpNorm.id,
                                         lw.indexer_k_norm,
                                         static_cast<std::uint32_t>(hp.indexer_key_length), 1,
                                         nBlocks, static_cast<float>(hp.rms_eps), "g09.ref");
                if (rs.code != rt::Status::Code::Ok) {
                    err = "ref idx k norm";
                    return false;
                }
                std::vector<float> kpRopeH(static_cast<std::size_t>(nBlocks) *
                                           hp.indexer_key_length);
                const float* kpn = static_cast<const float*>(kpNorm.ptr);
                for (std::uint32_t b = 0; b < nBlocks; ++b) {
                    if (!doRope(kpn + static_cast<std::size_t>(b) * hp.indexer_key_length, 1,
                                static_cast<std::uint32_t>(hp.indexer_key_length),
                                b * static_cast<std::uint32_t>(ratio),
                                &kpRopeH[static_cast<std::size_t>(b) * hp.indexer_key_length]))
                        return false;
                }
                uploadFloats(kpRope, kpRopeH);
                Buf scoreBuf;
                if (!tb.allocFloats(nBlocks, scoreBuf, err)) return false;
                qs = engine::qsa_score(fx.cache, fx.queues, idxQTok.id, kpRope.id, scoreBuf.id, 1,
                                       static_cast<std::uint32_t>(hp.indexer_head_count),
                                       static_cast<std::uint32_t>(hp.indexer_key_length), nBlocks,
                                       "g09.ref");
                if (!qs.ok()) {
                    err = "ref qsa_score: " + qs.message;
                    return false;
                }
                std::memcpy(blockScores.data(), scoreBuf.ptr, nBlocks * 4);
            }
            std::vector<std::uint32_t> selected;
            float dummy = 0.0f;
            engine::QsaStatus qs = engine::qsa_select(
                nBlocks > 0 ? blockScores.data() : &dummy, nBlocks, nKv, selected,
                static_cast<std::uint32_t>(hp.indexer_top_k), static_cast<std::uint32_t>(ratio),
                engine::kQsaTailBias, "g09.ref");
            if (!qs.ok()) {
                err = "ref qsa_select: " + qs.message;
                return false;
            }
            Buf topkBuf, attnOut;
            if (!tb.allocFloats(selected.size(), topkBuf, err) || !tb.allocFloats(hdTot, attnOut, err))
                return false;
            std::memcpy(topkBuf.ptr, selected.data(), selected.size() * 4);
            qs = engine::qsa_sparse_attn(
                fx.cache, fx.queues, qTok.id, kTok.id, vTok.id, rm.kvState[li].id, topkBuf.id,
                attnOut.id, static_cast<std::uint32_t>(hp.n_head),
                static_cast<std::uint32_t>(hp.n_head_kv),
                static_cast<std::uint32_t>(hp.head_dim), rm.max_ctx, pos, 1,
                static_cast<std::uint32_t>(selected.size()), engine::kQsaAttnScale, "g09.ref");
            if (!qs.ok()) {
                err = "ref qsa_sparse_attn: " + qs.message;
                return false;
            }
            const float* ao = static_cast<const float*>(attnOut.ptr);
            const float* gt = gateH.data() + static_cast<std::size_t>(t) * hdTot;
            float* dst = gated.data() + static_cast<std::size_t>(t) * hdTot;
            for (std::uint64_t i = 0; i < hdTot; ++i) {
                dst[i] = ao[i] * (1.0f / (1.0f + std::exp(-gt[i])));
            }
        }
        Buf attnGated;
        if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hdTot, attnGated, err))
            return false;
        uploadFloats(attnGated, gated);
        if (!refGemm(fx, lw.attn_output_dtype, lw.attn_output, attnGated.id, blockBuf.id,
                     static_cast<std::uint32_t>(hdTot),
                     static_cast<std::uint32_t>(hp.n_embd), tokens, err))
            return false;
    }

    // attn 侧 combine → res2
    engine::HcCombineParams cp;
    cp.n_embd = static_cast<std::uint32_t>(hp.n_embd);
    cp.hc = static_cast<std::uint32_t>(hp.hc);
    cp.tokens = tokens;
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.hc_dim, res2Buf, err))
        return false;
    if (!refHcCombine(fx, cp, hcInBuf.id, blockBuf.id, injectAttnBuf.id, res2Buf.id, err))
        return false;

    // ffn 侧 mix
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.n_embd, cur2Buf, err))
        return false;
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.hc, injectFfnBuf, err))
        return false;
    engine::HcMixWeights mwf;
    mwf.w_norm = lw.hc_ffn_norm;
    mwf.w_down = lw.hc_ffn_down;
    mwf.w_up = lw.hc_ffn_up;
    mwf.w_inject = lw.hc_ffn_inject;
    mwf.down_dtype = lw.hc_ffn_down_dtype;
    mwf.up_dtype = lw.hc_ffn_up_dtype;
    mwf.inject_dtype = lw.hc_ffn_inject_dtype;
    if (!refHcMix(fx, mp, res2Buf.id, mwf, cur2Buf.id, injectFfnBuf.id, err)) return false;

    // MoE
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.n_embd, ffnBuf, err))
        return false;
    if (!refFfn(fx, hp, lw, cur2Buf.id, ffnBuf.id, tokens, err)) return false;

    // ffn 侧 combine → out
    if (!tb.allocFloats(static_cast<std::uint64_t>(tokens) * hp.hc_dim, outBuf, err))
        return false;
    if (!refHcCombine(fx, cp, res2Buf.id, ffnBuf.id, injectFfnBuf.id, outBuf.id, err))
        return false;

    *resOut = downloadFloats(outBuf, static_cast<std::size_t>(tokens) * hp.hc_dim);
    return true;
}

// 比较两个 float 数组（max_abs；打印）
bool compareVec(const std::vector<float>& a, const std::vector<float>& b, double tol,
                std::string* why, double* outMaxAbs) {
    if (a.size() != b.size()) {
        *why = "长度不一致";
        return false;
    }
    double maxAbs = 0.0;
    std::size_t worst = 0;
    bool nan = false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i]) || std::isinf(a[i]) || std::isinf(b[i])) {
            nan = true;
            worst = i;
            break;
        }
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > maxAbs) {
            maxAbs = d;
            worst = i;
        }
    }
    if (outMaxAbs != nullptr) *outMaxAbs = maxAbs;
    if (nan) {
        *why = "含 NaN/Inf（下标 " + std::to_string(worst) + "）";
        return false;
    }
    if (maxAbs > tol) {
        *why = "max_abs=" + std::to_string(maxAbs) + " > " + std::to_string(tol) +
               "（最差下标 " + std::to_string(worst) + "）";
        return false;
    }
    return true;
}


// ===========================================================================
// 合成用例
// ===========================================================================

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

void testEmbedTokens() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_embed_tokens", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_embed_tokens", false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    std::vector<std::int32_t> ids = {3, 17, 63};
    std::vector<float> res(ids.size() * hp.hc_dim);
    engine::HybridStatus st = engine::qwen4exp_embed_tokens(sm.plan, sm.weights, ids.data(),
                                                            static_cast<std::uint32_t>(ids.size()),
                                                            res.data());
    bool ok = st.ok();
    std::string why;
    if (ok) {
        // 独立解码：直接读 token_embd 行（Q8_0）
        for (std::size_t t = 0; t < ids.size() && ok; ++t) {
            const std::uint8_t* row =
                sm.weights.token_embd_host +
                static_cast<std::uint64_t>(ids[t]) * sm.weights.token_embd_row_bytes;
            std::vector<float> dec(static_cast<std::size_t>(hp.n_embd));
            for (std::uint32_t b = 0; b < static_cast<std::uint32_t>(hp.n_embd) / 32u; ++b) {
                const std::uint8_t* p = row + b * 34u;
                const std::uint16_t bits =
                    static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
                const float d = rt::q4_1_fp16_to_float(bits);
                for (std::uint32_t j = 0; j < 32u; ++j) {
                    dec[b * 32u + j] =
                        static_cast<float>(static_cast<std::int8_t>(p[2u + j])) * d;
                }
            }
            for (int c = 0; c < hp.hc; ++c) {
                for (int e = 0; e < hp.n_embd; ++e) {
                    const float got = res[(t * hp.hc + c) * hp.n_embd + e];
                    if (got != dec[static_cast<std::size_t>(e)]) {
                        ok = false;
                        why = "元素不一致";
                        break;
                    }
                }
                if (!ok) break;
            }
        }
    } else {
        why = st.message;
    }
    // 越界 id 拒收
    if (ok) {
        std::int32_t bad = 999;
        float dummy[8];
        engine::HybridStatus s2 = engine::qwen4exp_embed_tokens(sm.plan, sm.weights, &bad, 1,
                                                               dummy);
        ok = s2.code == engine::HybridCode::InvalidArgument;
        if (!ok) why = "越界 id 未拒收";
    }
    report("synth_embed_tokens", ok, why, ok ? "3 tokens × 4 流逐位相等 + 越界拒收" : "");
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

void testLayerCase(const std::string& name, const SynthCfg& cfg, int il, std::uint32_t steps,
                   bool pleHistory) {
    Fx fx;
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg, sm, err)) {
        report(name, false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    if (static_cast<std::int32_t>(sm.weights.layers.size()) <= il) {
        report(name, false, "权重层数不足");
        engine::release_qwen4exp_weights(fx.pool, &sm.weights);
        return;
    }
    engine::Qwen4expSession session;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, session);
    bool ok = st.ok();
    std::string why;
    RefModel rm;
    if (ok && !rm.init(fx, sm.plan, sm.weights, sm.max_ctx, err)) {
        ok = false;
        why = err;
    }
    if (ok) {
        TBufs tb(fx.pool);
        Buf inBuf, outBuf;
        if (!tb.allocFloats(static_cast<std::uint64_t>(hp.hc_dim), inBuf, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(hp.hc_dim), outBuf, err)) {
            ok = false;
            why = err;
        }
        std::vector<std::int32_t> ids(1, 1);
        std::vector<float> resIn(static_cast<std::size_t>(hp.hc_dim));
        double worst = 0.0;
        if (ok) {
            for (std::uint32_t step = 0; step < steps; ++step) {
                const std::uint32_t pos = session.position;
                // 输入确定性（每步不同）
                for (std::size_t i = 0; i < resIn.size(); ++i) {
                    resIn[i] = std::sin(static_cast<float>(step * 1000 + i) * 0.013f) * 0.5f;
                }
                ids[0] = static_cast<std::int32_t>(1 + step);
                uploadFloats(inBuf, resIn);
                std::vector<std::int32_t> tokensSeenBefore = session.tokens_seen;
                st = engine::run_qwen4exp_layer(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                il, session, inBuf.id, outBuf.id, ids.data(), 1,
                                                pos);
                if (!st.ok()) {
                    ok = false;
                    why = "step " + std::to_string(step) + " layer 失败: " + st.message;
                    break;
                }
                const std::vector<float> got =
                    downloadFloats(outBuf, static_cast<std::size_t>(hp.hc_dim));
                // 参照：同步 tokensSeen
                if (pleHistory) {
                    rm.tokensSeen[static_cast<std::size_t>(il)] = tokensSeenBefore;
                }
                std::vector<float> ref;
                if (!refLayer(fx, rm, sm.weights, il, resIn, ids.data(), 1, pos, &ref, err)) {
                    ok = false;
                    why = "step " + std::to_string(step) + " ref 失败: " + err;
                    break;
                }
                double maxAbs = 0.0;
                if (!compareVec(got, ref, 2e-3, &why, &maxAbs)) {
                    ok = false;
                    why = "step " + std::to_string(step) + " 输出不一致: " + why;
                    break;
                }
                worst = std::max(worst, maxAbs);
                // 推进：输入换成本步输出（残差链）+ tokens_seen 追加
                session.tokens_seen.push_back(ids[0]);
                session.position = pos + 1;
                resIn = got;
            }
        }
        if (ok) {
            // 状态传递：参照与 engine 在第 2 步起依赖上一步状态；输出一致即覆盖。
            report(name, true, "",
                   "steps=" + std::to_string(steps) + " max_abs=" + std::to_string(worst) +
                       " (与按设计顺序直接调模块函数的参照比对)");
        } else {
            report(name, false, why);
        }
    } else {
        report(name, false, why.empty() ? st.message : why);
    }
    rm.release();
    engine::release_qwen4exp_session(fx.pool, &session);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

void testStackFinalAppend() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_stack40_final_append", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg40(), sm, err)) {
        report("synth_stack40_final_append", false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    engine::Qwen4expSession session;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, session);
    bool ok = st.ok();
    std::string why;
    double worst = 0.0;
    if (ok) {
        TBufs tb(fx.pool);
        const std::uint32_t T = 2;
        std::vector<std::int32_t> ids = {5, 9};
        Buf logits, logitsManual, resIn, resOut;
        const std::uint64_t resFloats = static_cast<std::uint64_t>(T) * hp.hc_dim;
        const std::uint64_t logitFloats = static_cast<std::uint64_t>(T) * hp.n_vocab;
        if (!tb.allocFloats(logitFloats, logits, err) ||
            !tb.allocFloats(logitFloats, logitsManual, err) ||
            !tb.allocFloats(resFloats, resIn, err) || !tb.allocFloats(resFloats, resOut, err)) {
            ok = false;
            why = err;
        }
        if (ok) {
            // embed → stack（40 层）→ final
            std::vector<float> resHost(static_cast<std::size_t>(resFloats));
            st = engine::qwen4exp_embed_tokens(sm.plan, sm.weights, ids.data(), T, resHost.data());
            if (!st.ok()) {
                ok = false;
                why = "embed: " + st.message;
            }
            uploadFloats(resIn, resHost);
            if (ok) {
                st = engine::run_qwen4exp_stack(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                session, resIn.id, resOut.id, ids.data(), T, 0);
                if (!st.ok()) {
                    ok = false;
                    why = "stack: " + st.message;
                }
            }
            if (ok) {
                st = engine::run_qwen4exp_final(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                resOut.id, logits.id, T);
                if (!st.ok()) {
                    ok = false;
                    why = "final: " + st.message;
                }
            }
            if (ok) {
                // 逐层手动调用（独立会话，不共享 stack 的 session 状态）：embed 上传后
                // 逐层 run_qwen4exp_layer → final，全量对照 stack+final 的 logits（修复
                // 评审报告非阻断④：原循环首迭代即 break，实际未执行对照）。
                engine::Qwen4expSession sMan;
                engine::HybridStatus stMan =
                    engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, sMan);
                if (!stMan.ok()) {
                    ok = false;
                    why = "open sMan: " + stMan.message;
                } else {
                    TBufs tbMan(fx.pool);
                    Buf inStep, outStep;
                    if (!tbMan.allocFloats(resFloats, inStep, err) ||
                        !tbMan.allocFloats(resFloats, outStep, err)) {
                        ok = false;
                        why = err;
                    } else {
                        uploadFloats(inStep, resHost);
                        for (int il = 0; ok && il < hp.block_count; ++il) {
                            stMan = engine::run_qwen4exp_layer(
                                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, il, sMan,
                                inStep.id, outStep.id, ids.data(), T, 0);
                            if (!stMan.ok()) {
                                ok = false;
                                why = "manual layer " + std::to_string(il) + ": " +
                                      stMan.message;
                                break;
                            }
                            std::swap(inStep, outStep);
                        }
                        if (ok) {
                            Buf lMan;
                            if (!tbMan.allocFloats(logitFloats, lMan, err)) {
                                ok = false;
                                why = err;
                            } else {
                                stMan = engine::run_qwen4exp_final(fx.cache, fx.queues, fx.pool,
                                                                   sm.plan, sm.weights, inStep.id,
                                                                   lMan.id, T);
                                if (!stMan.ok()) {
                                    ok = false;
                                    why = "manual final: " + stMan.message;
                                } else {
                                    const auto lg = downloadFloats(logits, logitFloats);
                                    const auto lm = downloadFloats(lMan, logitFloats);
                                    if (!compareVec(lg, lm, 1e-4, &why, &worst)) {
                                        ok = false;
                                        why = "逐层手动调用与 stack+final 不一致: " + why;
                                    }
                                }
                            }
                        }
                    }
                    engine::release_qwen4exp_session(fx.pool, &sMan);
                }
            }
            if (ok) {
                // append 路径（独立新会话）：embed → stack → final，与上面逐项相同
                engine::Qwen4expSession s2;
                engine::HybridStatus st2 =
                    engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, s2);
                if (!st2.ok()) {
                    ok = false;
                    why = "open s2: " + st2.message;
                } else {
                    Buf l2;
                    TBufs tb2(fx.pool);
                    if (!tb2.allocFloats(logitFloats, l2, err)) {
                        ok = false;
                        why = err;
                    } else {
                        st2 = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan,
                                                              sm.weights, s2, ids.data(), T,
                                                              l2.id);
                        if (!st2.ok()) {
                            ok = false;
                            why = "append: " + st2.message;
                        } else {
                            const auto lg = downloadFloats(logits, logitFloats);
                            const auto l2v = downloadFloats(l2, logitFloats);
                            if (!compareVec(lg, l2v, 1e-4, &why, &worst)) {
                                ok = false;
                                why = "append 与 stack+final 不一致: " + why;
                            }
                            if (ok && s2.position != T) {
                                ok = false;
                                why = "append 后 position != T";
                            }
                            if (ok && static_cast<std::uint32_t>(s2.tokens_seen.size()) != T) {
                                ok = false;
                                why = "append 后 tokens_seen 长度不对";
                            }
                        }
                    }
                    engine::release_qwen4exp_session(fx.pool, &s2);
                }
            }
            if (ok) {
                // 确定性：同一输入再跑（新会话）logits 逐位相同
                engine::Qwen4expSession s3;
                engine::HybridStatus st3 =
                    engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, s3);
                Buf l3;
                TBufs tb3(fx.pool);
                if (st3.ok() && tb3.allocFloats(logitFloats, l3, err)) {
                    st3 = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan,
                                                          sm.weights, s3, ids.data(), T, l3.id);
                    if (st3.ok()) {
                        const auto l1 = downloadFloats(logits, logitFloats);
                        const auto l3v = downloadFloats(l3, logitFloats);
                        double mx = 0.0;
                        if (!compareVec(l1, l3v, 0.0, &why, &mx)) {
                            ok = false;
                            why = "两次独立运行 logits 非逐位一致: " + why;
                        }
                    } else {
                        ok = false;
                        why = "s3 append: " + st3.message;
                    }
                } else if (!st3.ok()) {
                    ok = false;
                    why = st3.message;
                }
                engine::release_qwen4exp_session(fx.pool, &s3);
            }
            if (ok) {
                // clear 重放一致
                st = engine::clear_qwen4exp_session(fx.pool, session);
                if (st.ok()) {
                    st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan,
                                                         sm.weights, session, ids.data(), T,
                                                         logitsManual.id);
                }
                if (st.ok()) {
                    const auto l1 = downloadFloats(logits, logitFloats);
                    const auto l2 = downloadFloats(logitsManual, logitFloats);
                    double mx = 0.0;
                    if (!compareVec(l1, l2, 0.0, &why, &mx)) {
                        ok = false;
                        why = "clear 重放 logits 非逐位一致: " + why;
                    }
                } else {
                    ok = false;
                    why = "clear 重放: " + st.message;
                }
            }
        }
    }
    if (ok) {
        report("synth_stack40_final_append", true, "",
               "40 层（29 SSM + 1 PLE + 10 ATTN）+ final；append==stack+final、"
               "两次运行逐位一致、clear 重放一致");
    } else {
        report("synth_stack40_final_append", false, why);
    }
    engine::release_qwen4exp_session(fx.pool, &session);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

void testGenerateSynth() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_generate", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_generate", false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    engine::Qwen4expSession session;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, session);
    bool ok = st.ok();
    std::string why;
    engine::Qwen4expGenerateResult r;
    std::int32_t prompt[2] = {1, 2};
    std::uint32_t maxTokens = 5;
    if (ok) {
        st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, session,
                                       prompt, 2, 999999 /*eos 不触发*/, maxTokens, true, r);
        if (!st.ok()) {
            ok = false;
            why = "generate: " + st.message;
        }
    }
    if (ok) {
        ok = r.tokens.size() == maxTokens && r.finish_reason == "length" &&
             r.step_logits.size() == maxTokens && r.prompt_tokens == 2 && session.position == 2 + (maxTokens - 1);
        if (!ok) {
            why = "generate 结果形状不对（tokens=" + std::to_string(r.tokens.size()) +
                  " logits=" + std::to_string(r.step_logits.size()) + " reason=" + r.finish_reason +
                  " pos=" + std::to_string(session.position) + "）";
        }
    }
    if (ok) {
        // 每一步 argmax 与 step_logits 一致
        for (std::size_t k = 0; k < r.tokens.size() && ok; ++k) {
            const auto& lg = r.step_logits[k];
            if (lg.size() != static_cast<std::size_t>(hp.n_vocab)) {
                ok = false;
                why = "step_logits 维数不对";
                break;
            }
            std::int32_t best = 0;
            const int nVocab = static_cast<int>(hp.n_vocab);
            for (int i = 1; i < nVocab; ++i) {
                if (lg[static_cast<std::size_t>(i)] > lg[static_cast<std::size_t>(best)]) best = i;
            }
            if (best != r.tokens[k]) {
                ok = false;
                why = "step " + std::to_string(k) + " argmax 不一致";
            }
        }
    }
    if (ok) {
        // eos 停止：把 eos 设成第一步会生成的 token
        engine::Qwen4expSession s2;
        engine::HybridStatus st2 = engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, s2);
        engine::Qwen4expGenerateResult r2;
        if (st2.ok()) {
            st2 = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s2,
                                            prompt, 2, r.tokens.empty() ? 0 : r.tokens[0], 5, false, r2);
        }
        if (!st2.ok() || r2.finish_reason != "eos" || !r2.tokens.empty()) {
            ok = false;
            why = "eos 停止语义不对（reason=" + r2.finish_reason + "）";
        }
        engine::release_qwen4exp_session(fx.pool, &s2);
    }
    if (ok) {
        // 取消：第一步就取消
        engine::Qwen4expSession s3;
        engine::HybridStatus st3 = engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, s3);
        engine::Qwen4expGenerateResult r3;
        if (st3.ok()) {
            st3 = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s3,
                                            prompt, 2, 999999, 5, false, r3, []() { return true; });
        }
        if (!st3.ok() || r3.finish_reason != "cancelled" || !r3.cancelled) {
            ok = false;
            why = "取消语义不对";
        }
        engine::release_qwen4exp_session(fx.pool, &s3);
    }
    report("synth_generate", ok, why,
           ok ? "5 步 greedy（length/eos/cancel + step_logits 对齐）" : "");
    engine::release_qwen4exp_session(fx.pool, &session);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

void testRejectPaths() {
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_reject_paths", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("synth_reject_paths", false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    engine::Qwen4expSession session;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, sm.plan, 4, session);
    bool ok = st.ok();
    std::string why;
    if (ok) {
        TBufs tb(fx.pool);
        Buf a, b, logits;
        if (!tb.allocFloats(static_cast<std::uint64_t>(hp.hc_dim), a, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(hp.hc_dim), b, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(hp.n_vocab), logits, err)) {
            ok = false;
            why = err;
        }
        std::int32_t id = 1;
        if (ok) {
            // 层号越界
            engine::HybridStatus r = engine::run_qwen4exp_layer(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, 99, session, a.id, b.id, &id,
                1, 0);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "层号越界未拒收";
            }
        }
        if (ok) {
            engine::HybridStatus r = engine::run_qwen4exp_layer(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, 0, session, a.id, b.id, &id,
                0, 0);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "tokens=0 未拒收";
            }
        }
        if (ok) {
            engine::HybridStatus r = engine::run_qwen4exp_layer(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, 0, session, a.id, a.id, &id,
                1, 0);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "res_hc==res_hc_out 未拒收";
            }
        }
        if (ok) {
            // append 超过 max_ctx（session.max_ctx=4，prompt 5 个 token）
            std::vector<std::int32_t> ids5 = {1, 2, 3, 4, 5};
            engine::HybridStatus r = engine::append_qwen4exp_session(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, session, ids5.data(), 5,
                logits.id);
            if (r.code != engine::HybridCode::CapacityExceeded) {
                ok = false;
                why = "超 max_ctx 未拒收 (code=" + std::string(engine::to_string(r.code)) + ")";
            }
            if (session.position != 0) {
                ok = false;
                why = "拒收后 position 变了";
            }
        }
        if (ok) {
            engine::HybridStatus r = engine::run_qwen4exp_stack(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, session, a.id, a.id, &id, 1, 0);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "stack 别名缓冲未拒收";
            }
        }
        if (ok) {
            engine::HybridStatus r = engine::run_qwen4exp_final(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, a.id, 0, 1);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "final 零缓冲未拒收";
            }
        }
        if (ok) {
            engine::Qwen4expSession bad;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, sm.plan, 0, bad);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "max_ctx=0 未拒收";
            }
        }
    }
    report("synth_reject_paths", ok, why, ok ? "6 条参数拒收 + 拒绝后状态不变" : "");
    engine::release_qwen4exp_session(fx.pool, &session);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ===========================================================================
// 真实主模型（门控）
// ===========================================================================

std::vector<std::uint8_t> readFileBytes(const std::string& path, bool* ok) {
    std::ifstream in(path, std::ios::binary);
    *ok = false;
    if (!in) return {};
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size <= 0) return {};
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    in.read(reinterpret_cast<char*>(out.data()), size);
    if (!in) return {};
    *ok = true;
    return out;
}

void testRealModel() {
    std::string modelDir;
    if (const char* env = std::getenv("G09_MODEL_DIR")) {
        modelDir = env;
    } else {
        modelDir = G09_MODEL_DIR_DEFAULT;
    }
    std::string specPath;
    if (const char* env = std::getenv("G09_SPEC")) {
        specPath = env;
    } else {
        specPath = std::string(G09_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
    }
    std::string oracleDir;
    if (const char* env = std::getenv("G09_ORACLE_DIR")) {
        oracleDir = env;
    } else {
        oracleDir = std::string(G09_REPO_ROOT) + "/.runs/G09/oracle-steps";
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(modelDir, ec) || ec) {
        skip("real_16step_logits", "模型目录不存在: " + modelDir);
        return;
    }
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        skip("real_16step_logits", "spec.json 不存在: " + specPath);
        return;
    }
    if (!std::filesystem::is_directory(oracleDir, ec) || ec) {
        skip("real_16step_logits", "oracle logits 目录不存在: " + oracleDir);
        return;
    }

    Fx fx;
    if (!fx.device.available()) {
        skip("real_16step_logits", "设备不可用");
        return;
    }
    // 设备 maxBufferLength（§10.2-⑯）
    {
        const rt::Bytes limit = rt::test_support_access::deviceMaxBufferLength(fx.device);
        std::printf("[qwen4exp_selftest] INFO device maxBufferLength = %llu bytes (%.2f GB)\n",
                    static_cast<unsigned long long>(limit),
                    static_cast<double>(limit) / 1e9);
        report("real_max_buffer_length", limit > 0, "maxBufferLength=0（设备属性不可读）",
               "maxBufferLength=" + std::to_string(static_cast<unsigned long long>(limit)));
    }

    engine::Qwen4expPlan plan;
    engine::Qwen4expPlanStatus pst = engine::Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        report("real_16step_logits", false,
               "spec 加载失败: " + std::string(engine::to_string(pst.code)) + " " + pst.message);
        return;
    }
    const auto& hp = plan.hparams();

    // 分词 "hello" → 14556
    tok::Tokenizer tokenizer;
    std::string tokErr;
    bool tokLoaded = false;
    for (const auto& shard : hp.shards) {
        const std::string path = (std::filesystem::path(modelDir) / shard.name).string();
        if (tok::Tokenizer::loadFromGguf(path, tokenizer, &tokErr)) {
            tokLoaded = true;
            break;
        }
    }
    std::vector<std::int32_t> promptIds;
    bool tokOk = false;
    if (tokLoaded) {
        std::string encErr;
        tokOk = tokenizer.encode("hello", promptIds, &encErr) && promptIds.size() == 1 &&
                promptIds[0] == 14556;
        if (!tokOk) tokErr = "encode 结果不符";
    }
    report("real_tokenizer_hello", tokLoaded && tokOk,
           tokLoaded ? ("分词结果不符: " + tokErr) : ("tokenizer 加载失败: " + tokErr));

    engine::Qwen4expWeights weights;
    engine::HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, modelDir, weights);
    if (!st.ok()) {
        report("real_16step_logits", false, "权重加载失败: " + st.message);
        return;
    }
    engine::Qwen4expSession session;
    st = engine::open_qwen4exp_session(fx.pool, plan, 4096, session);
    if (!st.ok()) {
        report("real_16step_logits", false, "会话创建失败: " + st.message);
        engine::release_qwen4exp_weights(fx.pool, &weights);
        return;
    }

    const std::uint32_t kMaxSteps = 16;
    engine::Qwen4expGenerateResult r;
    st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, plan, weights, session,
                                   promptIds.data(), static_cast<std::uint32_t>(promptIds.size()),
                                   hp.eos_id, kMaxSteps, true, r);
    if (!st.ok()) {
        report("real_16step_logits", false, "generate 失败: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &session);
        engine::release_qwen4exp_weights(fx.pool, &weights);
        return;
    }

    // 与 llama-debug 逐步 oracle logits 对拍（step-00..；文件缺失的步跳过并记录）
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    // 档 F（设计 §3.2）：logits 1e-2 量级 + argmax 一致。oracle 为 Metal 后端
    // （KV f16 舍入）；llama-debug CPU 与 Metal 自差 0.022（G00-oracle-g4 §5）。
    // 本实现 f32 KV + f32 累加，实测 16 步 max_abs ≤ 8.7e-4（见 REPORT 数字表），
    // 阈值按设计档 F 取 1e-2，不为通过而放宽。
    constexpr double kLogitsMaxAbsTol = 1e-2;
    bool ok = true;
    std::string why;
    std::size_t compared = 0;
    double worstAbs = 0.0;
    std::string details;
    const std::size_t nSteps = r.step_logits.size();
    if (r.tokens.size() != kMaxSteps) {
        ok = false;
        why = "生成步数 " + std::to_string(r.tokens.size()) + " != 16";
    }
    for (std::size_t k = 0; k < nSteps && ok; ++k) {
        char name[64];
        std::snprintf(name, sizeof(name), "/step-%02zu.bin", k);
        const std::string path = oracleDir + name;
        if (!std::filesystem::is_regular_file(path, ec) || ec) {
            continue;
        }
        bool readOk = false;
        const std::vector<std::uint8_t> bytes = readFileBytes(path, &readOk);
        if (!readOk || bytes.size() != vocab * 4u) {
            ok = false;
            why = "oracle 文件格式不对: " + path;
            break;
        }
        const float* oracle = reinterpret_cast<const float*>(bytes.data());
        const std::vector<float>& mine = r.step_logits[k];
        if (mine.size() != vocab) {
            ok = false;
            why = "step_logits 维数不对";
            break;
        }
        // argmax（并列取最小 id）
        std::int32_t oBest = 0, mBest = 0;
        for (std::size_t i = 1; i < vocab; ++i) {
            if (oracle[i] > oracle[oBest]) oBest = static_cast<std::int32_t>(i);
            if (mine[i] > mine[mBest]) mBest = static_cast<std::int32_t>(i);
        }
        double maxAbs = 0.0;
        double worstValO = 0.0, worstValM = 0.0;
        std::size_t worstIdx = 0;
        for (std::size_t i = 0; i < vocab; ++i) {
            const double d = std::fabs(static_cast<double>(mine[i]) - static_cast<double>(oracle[i]));
            if (d > maxAbs) {
                maxAbs = d;
                worstIdx = i;
                worstValO = oracle[i];
                worstValM = mine[i];
            }
        }
        worstAbs = std::max(worstAbs, maxAbs);
        char line[256];
        std::snprintf(line, sizeof(line),
                      "step %02zu: argmax mine=%d oracle=%d%s max_abs=%.6g (worst id=%zu mine=%.4f "
                      "oracle=%.4f)\n",
                      k, mBest, oBest, (mBest == oBest ? "" : " MISMATCH"), maxAbs, worstIdx,
                      worstValM, worstValO);
        details += line;
        if (mBest != oBest) {
            ok = false;
            why = "step " + std::to_string(k) + " argmax 不一致（mine=" + std::to_string(mBest) +
                  " oracle=" + std::to_string(oBest) + "）";
            break;
        }
        if (k < r.tokens.size() && r.tokens[k] != oBest) {
            ok = false;
            why = "step " + std::to_string(k) + " 生成 token 与 oracle argmax 不一致";
            break;
        }
        if (maxAbs > kLogitsMaxAbsTol) {
            ok = false;
            why = "step " + std::to_string(k) + " logits max_abs=" + std::to_string(maxAbs) +
                  " 超过档 F 阈值 " + std::to_string(kLogitsMaxAbsTol) + "（worst id=" +
                  std::to_string(worstIdx) + "）";
            break;
        }
        ++compared;
    }
    if (ok && compared == 0) {
        ok = false;
        why = "oracle 目录没有 step-*.bin（无法对拍）";
    }
    std::printf("[qwen4exp_selftest] INFO per-step:\n%s", details.c_str());
    report("real_16step_logits", ok, why,
           ok ? ("compared=" + std::to_string(compared) + " steps, worst max_abs=" +
                 std::to_string(worstAbs) + " (tol " + std::to_string(kLogitsMaxAbsTol) + ")")
              : "");

    // ---- B1：多 token prompt 真模型对拍（G10 基线）----
    // llama-debug 只保存 prompt 末位 logits（忽略 -n）；oracle 文件即各 prompt 的
    // 末位 logits（multi-2.bin / multi-5.bin，日志 multi-{2,5}.log 的 Token ids
    // 给出期望 token 序列）。自研走 append(ids, T) 的批内路径，取位置 T-1 的
    // logits 与 oracle 末位 logits 比 argmax + max_abs。覆盖 PLE 多前驱、HC T>1、
    // QSA n_kv=T（5 token 触发整块池化）、GDN T>1 的批内路径。
    // G10 硬门（B3）：token 序列与 llama-debug 完全一致是硬断言（不做容差近似）；
    // 生成 token 序列与 oracle argmax 必须完全一致（上面 16 步对拍保持）。
    {
        struct MultiCase {
            const char* name;
            const char* prompt;
            const char* oracleFile;
            std::vector<std::int32_t> ids;
        };
        const std::vector<MultiCase> multiCases = {
            {"real_multitoken_2tok", "hello world", "/multi-2.bin", {14556, 1814}},
            {"real_multitoken_5tok", "hello world how are you", "/multi-5.bin",
             {14556, 1814, 1204, 513, 488}},
        };
        for (const MultiCase& mc : multiCases) {
            const std::string oraclePath = oracleDir + mc.oracleFile;
            if (!std::filesystem::is_regular_file(oraclePath, ec) || ec) {
                skip(mc.name, "oracle logits 文件不存在: " + oraclePath);
                continue;
            }
            bool mok = true;
            std::string mwhy;
            std::vector<std::int32_t> pids;
            if (!tokLoaded) {
                mok = false;
                mwhy = "tokenizer 未加载";
            } else {
                std::string eErr;
                if (!tokenizer.encode(mc.prompt, pids, &eErr)) {
                    mok = false;
                    mwhy = "encode 失败: " + eErr;
                } else if (pids != mc.ids) {
                    mok = false;
                    mwhy = "token 序列与 llama-debug 不一致（硬门）：mine";
                    for (const auto id : pids) mwhy += " " + std::to_string(id);
                    mwhy += "，oracle";
                    for (const auto id : mc.ids) mwhy += " " + std::to_string(id);
                }
            }
            bool readOk = false;
            std::vector<std::uint8_t> obytes;
            if (mok) {
                obytes = readFileBytes(oraclePath, &readOk);
                if (!readOk || obytes.size() != vocab * 4u) {
                    mok = false;
                    mwhy = "oracle 文件格式不对: " + oraclePath;
                }
            }
            const std::uint32_t T = static_cast<std::uint32_t>(mc.ids.size());
            engine::Qwen4expSession sM;
            TBufs tbM(fx.pool);
            Buf logitsM;
            if (mok) {
                engine::HybridStatus stM = engine::open_qwen4exp_session(fx.pool, plan, 4096, sM);
                if (!stM.ok()) {
                    mok = false;
                    mwhy = "open session: " + stM.message;
                } else {
                    std::string aerr;
                    if (!tbM.allocFloats(static_cast<std::uint64_t>(T) * vocab, logitsM, aerr)) {
                        mok = false;
                        mwhy = aerr;
                    } else {
                        stM = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan,
                                                              weights, sM, pids.data(), T,
                                                              logitsM.id);
                        if (!stM.ok()) {
                            mok = false;
                            mwhy = "append: " + stM.message;
                        }
                    }
                }
            }
            double maxAbs = 0.0;
            std::size_t worstIdx = 0;
            std::int32_t mBest = 0, oBest = 0;
            if (mok) {
                const auto all = downloadFloats(logitsM, static_cast<std::size_t>(T) * vocab);
                const float* mine = all.data() + static_cast<std::size_t>(T - 1) * vocab;
                const float* oracle = reinterpret_cast<const float*>(obytes.data());
                for (std::size_t i = 0; i < vocab; ++i) {
                    if (mine[i] > mine[mBest]) mBest = static_cast<std::int32_t>(i);
                    if (oracle[i] > oracle[oBest]) oBest = static_cast<std::int32_t>(i);
                    const double d =
                        std::fabs(static_cast<double>(mine[i]) - static_cast<double>(oracle[i]));
                    if (d > maxAbs) {
                        maxAbs = d;
                        worstIdx = i;
                    }
                }
                if (mBest != oBest) {
                    mok = false;
                    mwhy = "位置 " + std::to_string(T - 1) + " argmax 不一致（mine=" +
                           std::to_string(mBest) + " oracle=" + std::to_string(oBest) + "）";
                } else if (maxAbs > kLogitsMaxAbsTol) {
                    mok = false;
                    mwhy = "位置 " + std::to_string(T - 1) + " logits max_abs=" +
                           std::to_string(maxAbs) + " 超过档 F 阈值 " +
                           std::to_string(kLogitsMaxAbsTol) + "（worst id=" +
                           std::to_string(worstIdx) + "）";
                }
            }
            if (mok) {
                std::printf("[qwen4exp_selftest] INFO %s: T=%u token 序列一致；位置 %u "
                            "argmax=%d max_abs=%.6g (worst id=%zu, tol %.0e)\n",
                            mc.name, T, T - 1, mBest, maxAbs, worstIdx, kLogitsMaxAbsTol);
                report(mc.name, true, "",
                       "T=" + std::to_string(T) + " ids 一致 argmax=" + std::to_string(mBest) +
                           " max_abs=" + std::to_string(maxAbs));
            } else {
                report(mc.name, false, mwhy);
            }
            engine::release_qwen4exp_session(fx.pool, &sM);
        }
    }

    engine::release_qwen4exp_session(fx.pool, &session);
    engine::release_qwen4exp_weights(fx.pool, &weights);
}


// ===========================================================================
// H03 fusion 合成用例（不依赖 oracle；逐位对拍：开关关 = 原路径 vs 开 = 融合路径）
//   - FUSE_HC / FUSE_GATE / FUSE_RESNORM：T=1 append 16 步，逐步 logits 逐位相同；
//   - FUSE_ROPE_CACHE：同 16 步（覆盖 ratio=4 的 4 个池化块）+ 切块 append；
//     「位置漂移」硬门 = 缓存命中运行与每步全量重算运行逐位相同（on == off 每步）；
//   - FUSE_OUTARGMAX：generate（collect_logits=false）token 序列与基线一致
//     （prompt T=1 走融合、T=2 走 logits 预填 + 融合解码）。
// ===========================================================================
// H03 纵深对拍：xn 观察器（逐层记录 hc_mix 实际使用的 xn 与 hc_combine_norm 写出的 xn）。
struct H03XnCapture {
    struct Rec {
        int layer = 0;
        engine::H03ObsKind kind = engine::H03ObsKind::MixAttnXn;
        std::vector<float> data;
    };
    std::vector<Rec> recs;
};

void h03XnObserver(void* ctx, int layer, engine::H03ObsKind kind, const float* data,
                   std::uint32_t count) {
    H03XnCapture* cap = static_cast<H03XnCapture*>(ctx);
    H03XnCapture::Rec r;
    r.layer = layer;
    r.kind = kind;
    r.data.assign(data, data + count);
    cap->recs.push_back(std::move(r));
}

// H03 逐位用例的测试隔离（合并卡 merge-H-20261224d）：本函数里「候选开关开 vs 全关基线」
// 的逐位断言只应受候选开关本身影响。基线路径走 gemm_apply，其内核选择还受环境里的
// QWEN4EXP_H04_SIMDGROUP 影响（simdgroup 改累加序 → 不逐位），那是外部变量，不该进本用例。
// 比较期间把 QWEN4EXP_H04_SIMDGROUP 钉为 0，函数退出时恢复原值。
// 组合态（H03+H04 同开）的语义由 CLI 16 步 token 对拍与 H07 bisect 负责。
struct H03IsolateH04 {
    bool had = false;
    std::string old;
    H03IsolateH04() {
        if (const char* e = std::getenv("QWEN4EXP_H04_SIMDGROUP")) {
            had = true;
            old = e;
        }
        setenv("QWEN4EXP_H04_SIMDGROUP", "0", 1);
    }
    ~H03IsolateH04() {
        if (had) {
            setenv("QWEN4EXP_H04_SIMDGROUP", old.c_str(), 1);
        } else {
            unsetenv("QWEN4EXP_H04_SIMDGROUP");
        }
    }
};

void testH03Synth() {
    // 本用例验证 FUSE_GATE 等 H03 候选的孤立等价性，钉住其它 H 开关（见 H03IsolateH04 注释）。
    const H03IsolateH04 h04Isolation;
    (void)h04Isolation;
    Fx fx;
    if (!fx.device.available()) {
        skip("h03_synth", "设备不可用");
        return;
    }
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report("h03_synth", false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    const std::uint32_t N = 16;  // 位置 0..15：ATTN 层 n_kv=16 → 4 个池化块（ratio=4）
    std::vector<std::int32_t> seq(N);
    for (std::uint32_t i = 0; i < N; ++i) {
        seq[i] = static_cast<std::int32_t>((i * 7u + 3u) % vocab);
    }
    auto resetSwitches = []() {
        engine::h03_set_switch(engine::H03Switch::FuseHc, 0);
        engine::h03_set_switch(engine::H03Switch::FuseResnorm, 0);
        engine::h03_set_switch(engine::H03Switch::FuseGate, 0);
        engine::h03_set_switch(engine::H03Switch::RopeCache, 0);
        engine::h03_set_switch(engine::H03Switch::OutArgmax, 0);
    };
    auto restoreSwitches = []() {
        engine::h03_set_switch(engine::H03Switch::FuseHc, -1);
        engine::h03_set_switch(engine::H03Switch::FuseResnorm, -1);
        engine::h03_set_switch(engine::H03Switch::FuseGate, -1);
        engine::h03_set_switch(engine::H03Switch::RopeCache, -1);
        engine::h03_set_switch(engine::H03Switch::OutArgmax, -1);
    };
    auto runRows = [&](std::uint32_t chunk, std::vector<float>& outRows, std::string& why) -> bool {
        engine::Qwen4expSession s;
        engine::HybridStatus st =
            engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, s, "h03.test");
        if (!st.ok()) {
            why = "open: " + st.message;
            return false;
        }
        rt::BufferId lb = 0;
        void* lp = nullptr;
        if (!allocBuf(fx.pool, static_cast<std::uint64_t>(vocab) * chunk * sizeof(float), lb, lp,
                      why)) {
            engine::release_qwen4exp_session(fx.pool, &s);
            return false;
        }
        outRows.clear();
        bool ok = true;
        for (std::uint32_t off = 0; off < N && ok; off += chunk) {
            const std::uint32_t t = std::min(chunk, N - off);
            st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, sm.plan,
                                                 sm.weights, s, seq.data() + off, t, lb, "h03.test");
            if (!st.ok()) {
                why = "append: " + st.message;
                ok = false;
                break;
            }
            const float* p = static_cast<const float*>(lp);
            outRows.insert(outRows.end(), p, p + static_cast<std::size_t>(t) * vocab);
        }
        fx.pool.release(lb, "h03.test");
        engine::release_qwen4exp_session(fx.pool, &s);
        return ok;
    };
    auto rowsBitwiseEqual = [](const std::vector<float>& a, const std::vector<float>& b,
                               std::string& why) -> bool {
        if (a.size() != b.size()) {
            why = "行数不同 " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                why = "logits 不逐位相同 idx=" + std::to_string(i) + " got=" +
                      std::to_string(a[i]) + " want=" + std::to_string(b[i]);
                return false;
            }
        }
        return true;
    };

    resetSwitches();
    std::vector<float> baseRows;
    std::string why;
    bool ok = runRows(1, baseRows, why);
    std::vector<float> baseRowsChunk;
    if (ok) ok = runRows(4, baseRowsChunk, why);
    if (ok) ok = rowsBitwiseEqual(baseRowsChunk, baseRows, why);
    if (!ok) why = "baseline: " + why;

    struct Case {
        const char* name;
        engine::H03Switch sw;
        bool chunked;
    };
    const Case cases[] = {
        {"h03_synth_fuse_hc", engine::H03Switch::FuseHc, false},
        {"h03_synth_fuse_gate", engine::H03Switch::FuseGate, false},
        {"h03_synth_fuse_resnorm", engine::H03Switch::FuseResnorm, false},
        {"h03_synth_fuse_resnorm_chunked", engine::H03Switch::FuseResnorm, true},
        {"h03_synth_rope_cache", engine::H03Switch::RopeCache, false},
        {"h03_synth_rope_cache_chunked", engine::H03Switch::RopeCache, true},
    };
    for (const Case& c : cases) {
        resetSwitches();
        engine::h03_set_switch(c.sw, 1);
        std::vector<float> onRows;
        std::string cwhy;
        bool cok = runRows(c.chunked ? 4u : 1u, onRows, cwhy);
        if (cok) cok = rowsBitwiseEqual(onRows, baseRows, cwhy);
        const std::string info =
            cok ? (c.chunked ? "切块 append T=4：logits 与 baseline 逐位相同（位置漂移硬门）"
                             : "T=1 append 16 步：logits 与 baseline 逐位相同")
                : "";
        report(c.name, cok, cwhy, info);
        resetSwitches();
    }

    // ---- H03 ② 纵深：RESNORM 逐层 xn 中间量对拍（评审③-1）----
    //   关态：hc_mix 内部 grouped_rmsnorm 得到的 xn（= 逐层算的 prenorm 输入）；
    //   开态：hc_combine_norm 写出的 xn（CombineAttnXn / CombineFfnXn）+ hc_mix 实际消费的 xn
    //         （MixAttnXn / MixFfnXn）。断言（逐 step、逐层、逐元素逐位）：
    //     ① 开态 Mix xn == 关态 Mix xn（同层同侧）；
    //     ② 开态 CombineAttnXn(il) == 关态 MixFfnXn(il)（融合输出 == 逐层算的 ffn prenorm）；
    //     ③ 开态 CombineFfnXn(il) == 开态 MixAttnXn(il+1) == 关态 MixAttnXn(il+1)；
    //     ④ 开态 CombineAttnXn(il) == 开态 MixFfnXn(il)（融合输出 == 消费的 prenorm）。
    {
        auto filter = [](const H03XnCapture& cap, engine::H03ObsKind kind, int layer) {
            std::vector<const H03XnCapture::Rec*> out;
            for (const auto& r : cap.recs) {
                if (r.kind == kind && (layer < 0 || r.layer == layer)) out.push_back(&r);
            }
            return out;
        };
        auto bitwiseSame = [](const std::vector<float>& a, const std::vector<float>& b,
                              std::string* why) -> bool {
            if (a.size() != b.size()) {
                *why = "长度不同 " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
                return false;
            }
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                    *why = "idx=" + std::to_string(i) + " got=" + std::to_string(a[i]) +
                           " want=" + std::to_string(b[i]);
                    return false;
                }
            }
            return true;
        };
        std::string xwhy;
        bool xok = runRows(1, baseRows, xwhy);  // 关态基线（开关全 0）仍成立
        if (!xok) xwhy = "baseline: " + xwhy;
        H03XnCapture offCap;
        if (xok) {
            resetSwitches();
            engine::h03_set_observer(&h03XnObserver, &offCap);
            std::vector<float> rows;
            xok = runRows(1, rows, xwhy);
            engine::h03_set_observer(nullptr, nullptr);
            if (xok) xok = rowsBitwiseEqual(rows, baseRows, xwhy);
        }
        H03XnCapture onCap;
        if (xok) {
            resetSwitches();
            engine::h03_set_switch(engine::H03Switch::FuseResnorm, 1);
            engine::h03_set_observer(&h03XnObserver, &onCap);
            std::vector<float> rows;
            xok = runRows(1, rows, xwhy);
            engine::h03_set_observer(nullptr, nullptr);
            resetSwitches();
            if (xok) xok = rowsBitwiseEqual(rows, baseRows, xwhy);
        }
        std::size_t checked = 0;
        int combFfnCount = 0;
        if (xok) {
            const int layers = static_cast<int>(hp.block_count);
            for (int kind = 0; kind < 2; ++kind) {
                const engine::H03ObsKind k = kind == 0 ? engine::H03ObsKind::MixAttnXn
                                                       : engine::H03ObsKind::MixFfnXn;
                for (int il = 0; il < layers && xok; ++il) {
                    auto a = filter(offCap, k, il);
                    auto b = filter(onCap, k, il);
                    if (a.size() != b.size() || a.empty()) {
                        xok = false;
                        xwhy = "层 " + std::to_string(il) + " kind " + std::to_string(kind) +
                               " 记录数不同 off=" + std::to_string(a.size()) +
                               " on=" + std::to_string(b.size());
                        break;
                    }
                    if (a.size() != N) {
                        xok = false;
                        xwhy = "层 " + std::to_string(il) + " kind " + std::to_string(kind) +
                               " 每步记录数不符 n=" + std::to_string(a.size());
                        break;
                    }
                    for (std::size_t i = 0; i < a.size() && xok; ++i) {
                        xok = bitwiseSame(b[i]->data, a[i]->data, &xwhy);
                        if (!xok) xwhy = "Mix xn 开/关不同 layer=" + std::to_string(il) +
                                         " kind=" + std::to_string(kind) + " step=" +
                                         std::to_string(i) + ": " + xwhy;
                        ++checked;
                    }
                }
            }
        }
        if (xok) {
            const int layers = static_cast<int>(hp.block_count);
            for (int il = 0; il < layers && xok; ++il) {
                auto combAttn = filter(onCap, engine::H03ObsKind::CombineAttnXn, il);
                auto onFfn = filter(onCap, engine::H03ObsKind::MixFfnXn, il);
                auto offFfn = filter(offCap, engine::H03ObsKind::MixFfnXn, il);
                if (combAttn.size() != N || onFfn.size() != N || offFfn.size() != N) {
                    xok = false;
                    xwhy = "CombineAttnXn 记录数不符 layer=" + std::to_string(il);
                    break;
                }
                for (std::size_t i = 0; i < N && xok; ++i) {
                    xok = bitwiseSame(combAttn[i]->data, onFfn[i]->data, &xwhy);
                    if (!xok) xwhy = "CombineAttn != on MixFfn layer=" + std::to_string(il) +
                                     " step=" + std::to_string(i) + ": " + xwhy;
                    if (xok) xok = bitwiseSame(combAttn[i]->data, offFfn[i]->data, &xwhy);
                    if (!xok) xwhy = "CombineAttn != off MixFfn(逐层算的 prenorm) layer=" +
                                     std::to_string(il) + " step=" + std::to_string(i) + ": " +
                                     xwhy;
                    ++checked;
                }
            }
        }
        if (xok) {
            const int layers = static_cast<int>(hp.block_count);
            for (int il = 0; il + 1 < layers && xok; ++il) {
                auto combFfn = filter(onCap, engine::H03ObsKind::CombineFfnXn, il);
                // 跨层融合只在下一层不是 PLE 层时接线（PLE 层的 attn mix 输入是 pleOut）。
                const bool expectFused =
                    sm.plan.layer_kind(il + 1) != engine::Qwen4expLayerKind::Ple;
                if (!expectFused) {
                    if (!combFfn.empty()) {
                        xok = false;
                        xwhy = "下一层是 PLE 层却出现 CombineFfnXn layer=" + std::to_string(il);
                    }
                    continue;
                }
                auto onNextAttn = filter(onCap, engine::H03ObsKind::MixAttnXn, il + 1);
                auto offNextAttn = filter(offCap, engine::H03ObsKind::MixAttnXn, il + 1);
                if (combFfn.size() != N || onNextAttn.size() != N || offNextAttn.size() != N) {
                    xok = false;
                    xwhy = "CombineFfnXn / 下层 MixAttnXn 记录数不符 layer=" + std::to_string(il);
                    break;
                }
                for (std::size_t i = 0; i < N && xok; ++i) {
                    xok = bitwiseSame(combFfn[i]->data, onNextAttn[i]->data, &xwhy);
                    if (!xok) xwhy = "CombineFfn != 下层 on MixAttn layer=" + std::to_string(il) +
                                     " step=" + std::to_string(i) + ": " + xwhy;
                    if (xok) xok = bitwiseSame(combFfn[i]->data, offNextAttn[i]->data, &xwhy);
                    if (!xok) xwhy = "CombineFfn != 下层 off MixAttn(逐层算的 prenorm) layer=" +
                                     std::to_string(il) + " step=" + std::to_string(i) + ": " +
                                     xwhy;
                    ++checked;
                    ++combFfnCount;
                }
            }
        }
        const std::string xinfo =
            xok ? ("逐层 xn 逐位一致：checked=" + std::to_string(checked) +
                   " 次比较（CombineFfn 跨层 " + std::to_string(combFfnCount) +
                   " 步；off 记录 " + std::to_string(offCap.recs.size()) + " 条 / on " +
                   std::to_string(onCap.recs.size()) + " 条）")
                : "";
        report("h03_synth_resnorm_xn_layers", xok, xwhy, xinfo);
    }

    // ---- H03 ⑤：输出头 argmax 融合（generate，collect_logits=false）----
    {
        std::string gwhy;
        auto runGen = [&](const std::int32_t* prompt, std::uint32_t pt, bool collect,
                          bool useArgmax, std::vector<std::int32_t>& tokens,
                          std::vector<std::vector<float>>* logits) -> bool {
            resetSwitches();
            if (useArgmax) engine::h03_set_switch(engine::H03Switch::OutArgmax, 1);
            engine::Qwen4expSession s;
            engine::HybridStatus st =
                engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, s, "h03.test");
            if (!st.ok()) {
                gwhy = "open: " + st.message;
                return false;
            }
            engine::Qwen4expGenerateResult r;
            st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s,
                                           prompt, pt, 999999, 6, collect, r, {}, "h03.test");
            engine::release_qwen4exp_session(fx.pool, &s);
            resetSwitches();
            if (!st.ok()) {
                gwhy = "generate: " + st.message;
                return false;
            }
            tokens = r.tokens;
            if (logits != nullptr) *logits = r.step_logits;
            return true;
        };
        const std::int32_t p1[1] = {1};
        const std::int32_t p2[2] = {1, 2};
        std::vector<std::int32_t> tokBase1, tokBase2, tokBaseP2;
        std::vector<std::vector<float>> lg;
        bool gok = runGen(p1, 1, true, false, tokBase1, &lg);
        if (gok) gok = runGen(p2, 2, true, false, tokBase2, &lg);
        if (gok) gok = runGen(p2, 2, false, false, tokBaseP2, nullptr);
        if (gok && tokBase2 != tokBaseP2) {
            gok = false;
            gwhy = "collect_logits=true/false 基线 token 序列不一致（同 prompt T=2）";
        }
        std::vector<std::int32_t> tokOn1, tokOn2;
        if (gok) gok = runGen(p1, 1, false, true, tokOn1, nullptr);
        if (gok) gok = runGen(p2, 2, false, true, tokOn2, nullptr);
        if (gok && tokOn1 != tokBase1) {
            gok = false;
            gwhy = "T=1 prompt（预填融合）token 序列不一致";
        }
        if (gok && tokOn2 != tokBase2) {
            gok = false;
            gwhy = "T=2 prompt（解码融合）token 序列不一致";
        }
        report("h03_synth_outargmax", gok, gwhy,
               gok ? "prompt T=1/T=2：融合 argmax token 序列与 logits 基线逐 id 一致" : "");
    }
    restoreSwitches();
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("[qwen4exp_selftest] G09 hybrid assembly selftest\n");
    testEmbedTokens();
    testLayerCase("synth_ssm_layer_wiring", cfg3(), 0, 2, false);
    testLayerCase("synth_ple_layer_wiring", cfg3(), 1, 2, true);
    testLayerCase("synth_attn_layer_wiring", cfg3(), 2, 5, false);
    testStackFinalAppend();
    testGenerateSynth();
    testH03Synth();
    testRejectPaths();
    testRealModel();
    std::printf("[qwen4exp_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran, g_failures,
                g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
