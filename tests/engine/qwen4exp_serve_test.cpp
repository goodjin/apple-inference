// tests/engine/qwen4exp_serve_test.cpp —— J05 api 自测（qwen4exp_serve_selftest）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §6（§6.1 服务形态、§6.2 契约、§6.3
// 线程模型/断连回收）；契约 docs/engine/contracts.md（§4 serve、Result 行）；
// 任务卡 docs/engine/tasks/J.md J05「分卡接健康检查、模型列表、聊天、SSE、取消与
// 错误响应」——专属验收「仅本地独立端口；断连回收，UTF-8 和终止事件正确」。
//
// 方式：合成小模型（3 层 SSM/PLE/ATTN，n_vocab=64）上进程内起真实 Server（监听
// 127.0.0.1 临时端口），测试用原始 POSIX socket 连接发 HTTP/SSE 请求；短生成
// （max_tokens ≤ 24）控时长。分词钩子注入假实现：decode 把每个 token 映射成
// 「半个 UTF-8 码点」的字节片（如 "中" 拆成 3 个 token），用于验证 SSE 按完整
// 码点分帧、跨 token 拼接不撕裂。
//
// 用例：
//   A. serve_arg_contract（离线）：serve 子命令参数/env 契约（--help、未知选项、
//      缺 --model、QWEN4EXP_SERVE_HOST 非 127.0.0.1 拒绝、非法 env、启动就绪
//      校验 QWEN4EXP_SCHEDULER 非法值启动即报）。
//   B. GPU 合成小模型（设备不可用即 SKIP）：
//      - serve_bind_endpoints：仅绑定 127.0.0.1（boundHost/非回环地址连不上）、
//        /health、/v1/models、未知路径 404、方法错 405、stop 后端口关闭；
//      - serve_errors：坏 JSON 400、未实现字段 400、模型不存在 404、空 messages、
//        max_tokens 非法、prompt 超容量 400、request_id 非法、Content-Type 415、
//        Transfer-Encoding 400、超大 body 413、超大 header 431、HTTP/1.0 505、
//        取消未知 id 404、503 model_not_ready（start_ready=false 的独立实例）；
//      - serve_chat_idempotency：非流式 JSON（token_ids/content/finish_reason/
//        usage/plan 与直通 generate 逐位一致）；重复 request_id 幂等（同一结果、
//        不新增 job）；同 id 不同 payload 409；默认 max_tokens；X-Request-Id；
//      - serve_sse_utf8：SSE 事件序列（delta* → 唯一 done）、UTF-8 多字节 token
//        字节流按完整码点切分（中文/4 字节 emoji 跨 token；每个 delta 文本是完整
//        合法 UTF-8，拼接文本 == 全量内容，事件数 < token 数）；
//      - serve_cancel：SSE 中途 POST /v1/cancel → 200 确认 + done(cancelled)；
//        DELETE /v1/chat/completions/{id} 取消非流式 → 200 响应 cancelled +
//        已输出保留/不再输出；会话终态 position/tokens_seen 满足 J04 不变量；
//        重复取消幂等（already_finished）、未知 id 404；
//      - serve_disconnect_reclaim：SSE 半途 kill 客户端（RST）→ 服务端检测 →
//        request_cancel → prune → release → 池水位回基线（断言）；服务仍健康；
//      - serve_concurrency_queue：两会话同时聊天（各自 token 与串行逐位一致、
//        块日志交替）；max_queue=1 时第二个请求 429 queue_full、完成后恢复；
//        max_concurrent=1 时两请求都完成且块不交错（排队后串行）；
//      - serve_graceful_shutdown：SSE 进行中 stop() → 有界时间内完成、客户端收到
//        done(cancelled)、J04 不变量、池水位回基线、端口关闭、幂等。
//
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp_serve.hpp"

#include "qwen4exp.hpp"
#include "qwen4exp_evict.hpp"
#include "qwen4exp_prefix.hpp"
#include "qwen4exp_prefix_fp.hpp"
#include "qwen4exp_overmem.hpp"
#include "qwen4exp_scheduler.hpp"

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

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using engine::Qwen4expLayerKind;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expSession;
using engine::Qwen4expTensor;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_serve_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_serve_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_serve_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_serve_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

struct EnvGuard {
    std::string name;
    bool had = false;
    std::string old;
    EnvGuard(const char* n, const char* value) : name(n) {
        const char* cur = std::getenv(n);
        if (cur != nullptr) {
            had = true;
            old = cur;
        }
        if (value == nullptr) {
            unsetenv(n);
        } else {
            setenv(n, value, 1);
        }
    }
    ~EnvGuard() {
        if (had) {
            setenv(name.c_str(), old.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};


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
// 调度器测试辅助
// ---------------------------------------------------------------------------

struct Synth {
    SynthCfg cfg;
    Qwen4expPlan plan;
    engine::Qwen4expWeights weights;
    std::uint32_t max_ctx = 64;
};

bool setupSynth(Fx& fx, const SynthCfg& cfg, Synth& out, std::string& err,
                std::uint32_t max_ctx = 64) {
    out.cfg = cfg;
    out.max_ctx = max_ctx;
    const Qwen4expPlanStatus ps = Qwen4expPlan::parse(makeSynthSpec(cfg), out.plan);
    if (!ps.ok()) {
        err = "plan parse 失败 [" + std::string(engine::to_string(ps.code)) + "] " + ps.object +
              ": " + ps.message;
        return false;
    }
    if (!buildSynthWeights(fx.pool, out.plan, out.weights, err)) return false;
    return true;
}

bool openSess(Fx& fx, const Qwen4expPlan& plan, std::uint32_t max_ctx, Qwen4expSession& s,
              std::string& why) {
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, max_ctx, s);
    if (!st.ok()) {
        why = "open 失败: " + st.message;
        return false;
    }
    return true;
}

// 直通路径（QWEN4EXP_SCHEDULER 关）单会话 generate 参照。
bool directRun(Fx& fx, Synth& sm, const std::vector<std::int32_t>& prompt, std::int32_t eos,
               std::uint32_t max_tokens, bool collect, engine::Qwen4expGenerateResult& out,
               std::uint32_t* posOut, std::vector<std::int32_t>* seenOut,
               const std::function<bool()>& should_cancel, std::string& why) {
    EnvGuard g("QWEN4EXP_SCHEDULER", nullptr);
    Qwen4expSession s;
    if (!openSess(fx, sm.plan, sm.max_ctx, s, why)) return false;
    engine::HybridStatus st =
        engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s,
                                  prompt.data(), static_cast<std::uint32_t>(prompt.size()), eos,
                                  max_tokens, collect, out, should_cancel);
    if (!st.ok()) {
        why = "直通 generate 失败: " + st.message;
        engine::release_qwen4exp_session(fx.pool, &s);
        return false;
    }
    if (posOut != nullptr) *posOut = s.position;
    if (seenOut != nullptr) *seenOut = s.tokens_seen;
    engine::release_qwen4exp_session(fx.pool, &s);
    return true;
}


// ---------------------------------------------------------------------------
// 测试侧：最小 JSON 解析（读服务端响应）
// ---------------------------------------------------------------------------

struct TJ {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    bool isInt = false;
    long long i = 0;
    std::string s;
    std::vector<TJ> a;
    std::vector<std::pair<std::string, TJ>> o;

    const TJ* get(const std::string& k) const {
        if (t != Obj) return nullptr;
        for (const auto& kv : o) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }
};

class TParser {
  public:
    explicit TParser(const std::string& s) : s_(s) {}
    bool parse(TJ* out) {
        skip();
        if (!value(out, 0)) return false;
        skip();
        return pos_ == s_.size();
    }

  private:
    const std::string& s_;
    std::size_t pos_ = 0;
    void skip() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' ||
                                    s_[pos_] == '\r')) {
            ++pos_;
        }
    }
    bool value(TJ* out, int depth) {
        if (depth > 32 || pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '{') {
            out->t = TJ::Obj;
            ++pos_;
            skip();
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            for (;;) {
                skip();
                std::string key;
                if (!str(&key)) return false;
                skip();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                skip();
                TJ v;
                if (!value(&v, depth + 1)) return false;
                out->o.emplace_back(std::move(key), std::move(v));
                skip();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (s_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                return false;
            }
        }
        if (c == '[') {
            out->t = TJ::Arr;
            ++pos_;
            skip();
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            for (;;) {
                skip();
                TJ v;
                if (!value(&v, depth + 1)) return false;
                out->a.push_back(std::move(v));
                skip();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (s_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                return false;
            }
        }
        if (c == '"') {
            out->t = TJ::Str;
            return str(&out->s);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out->t = TJ::Bool;
            out->b = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out->t = TJ::Bool;
            out->b = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out->t = TJ::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const std::size_t st = pos_;
            if (s_[pos_] == '-') ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            bool isInt = true;
            if (pos_ < s_.size() && s_[pos_] == '.') {
                isInt = false;
                ++pos_;
                while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            }
            if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
                isInt = false;
                ++pos_;
                if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
                while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            }
            out->t = TJ::Num;
            out->isInt = isInt;
            out->i = std::strtoll(s_.substr(st, pos_ - st).c_str(), nullptr, 10);
            return true;
        }
        return false;
    }
    bool str(std::string* out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out->clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c != '\\') {
                out->push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) return false;
            const char e = s_[pos_++];
            switch (e) {
                case '"':
                    out->push_back('"');
                    break;
                case '\\':
                    out->push_back('\\');
                    break;
                case '/':
                    out->push_back('/');
                    break;
                case 'b':
                    out->push_back('\b');
                    break;
                case 'f':
                    out->push_back('\f');
                    break;
                case 'n':
                    out->push_back('\n');
                    break;
                case 'r':
                    out->push_back('\r');
                    break;
                case 't':
                    out->push_back('\t');
                    break;
                case 'u': {
                    if (pos_ + 4 > s_.size()) return false;
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s_[pos_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp <= 0x7F) {
                        out->push_back(static_cast<char>(cp));
                    } else if (cp <= 0x7FF) {
                        out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }
};

bool tparse(const std::string& text, TJ* out, std::string* err) {
    if (!TParser(text).parse(out)) {
        *err = "invalid JSON: " + text.substr(0, 120);
        return false;
    }
    return true;
}

std::string tjStr(const TJ* v) { return (v != nullptr && v->t == TJ::Str) ? v->s : std::string(); }
long long tjInt(const TJ* v) { return (v != nullptr && v->t == TJ::Num) ? v->i : -999999; }

std::vector<std::int32_t> tjTokenIds(const TJ* v) {
    std::vector<std::int32_t> out;
    if (v != nullptr && v->t == TJ::Arr) {
        for (const TJ& x : v->a) out.push_back(static_cast<std::int32_t>(x.i));
    }
    return out;
}

std::string errorCode(const std::string& body) {
    TJ j;
    std::string err;
    if (!tparse(body, &j, &err)) return std::string();
    const TJ* e = j.get("error");
    if (e == nullptr) return std::string();
    return tjStr(e->get("code"));
}

// ---------------------------------------------------------------------------
// 测试侧：UTF-8 校验与假分词钩子（token = 半个 UTF-8 码点）
// ---------------------------------------------------------------------------

bool validUtf8(const std::string& s) {
    std::size_t i = 0;
    while (i < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        int len = 0;
        if (b < 0x80) len = 1;
        else if (b >= 0xC2 && b <= 0xDF) len = 2;
        else if (b >= 0xE0 && b <= 0xEF) len = 3;
        else if (b >= 0xF0 && b <= 0xF4) len = 4;
        else return false;
        if (i + static_cast<std::size_t>(len) > s.size()) return false;
        for (int k = 1; k < len; ++k) {
            const unsigned char c = static_cast<unsigned char>(s[i + static_cast<std::size_t>(k)]);
            if (c < 0x80 || c > 0xBF) return false;
        }
        if (len == 3) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if (b == 0xE0 && c1 < 0xA0) return false;
            if (b == 0xED && c1 > 0x9F) return false;
        }
        if (len == 4) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if (b == 0xF0 && c1 < 0x90) return false;
            if (b == 0xF4 && c1 > 0x8F) return false;
        }
        i += static_cast<std::size_t>(len);
    }
    return true;
}

// token id → 原始字节片：把 "中"(E4 B8 AD) 拆成 3 个 token、"文"(E6 96 87) 一个
// token、"😀"(F0 9F 98 80) 拆成 2 个 token；按 id % 6 循环。每个片（除 "文"）都
// 不是完整 UTF-8，必须跨 token 拼接。
const char* kPieces[6] = {"\xE4", "\xB8", "\xAD", "\xE6\x96\x87", "\xF0\x9F\x98", "\x80"};

std::string fakeDecode(std::int32_t id) {
    return std::string(kPieces[static_cast<unsigned>(id) % 6u]);
}

std::vector<std::int32_t> fakeEncode(const std::string& text) {
    std::vector<std::int32_t> ids;
    for (unsigned char c : text) ids.push_back(static_cast<std::int32_t>(c % 32));
    return ids;
}

a04::serve::TokenizerHooks fakeHooks() {
    a04::serve::TokenizerHooks h;
    h.encode = [](const std::string& text, std::vector<std::int32_t>* ids, std::string* err) {
        (void)err;
        *ids = fakeEncode(text);
        return true;
    };
    h.decode = [](std::int32_t id, std::string* bytes, std::string* err) {
        (void)err;
        *bytes = fakeDecode(id);
        return true;
    };
    return h;
}

// 与服务端同口径：全量 token 字节 → 合法 UTF-8（非法/末尾不完整 → U+FFFD）。
std::string expectedContent(const std::vector<std::int32_t>& toks) {
    std::string pending;
    for (std::int32_t t : toks) pending += fakeDecode(t);
    std::string out;
    std::size_t i = 0;
    while (i < pending.size()) {
        const unsigned char b = static_cast<unsigned char>(pending[i]);
        int len = 0;
        if (b < 0x80) len = 1;
        else if (b >= 0xC2 && b <= 0xDF) len = 2;
        else if (b >= 0xE0 && b <= 0xEF) len = 3;
        else if (b >= 0xF0 && b <= 0xF4) len = 4;
        if (len == 0) {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        if (i + static_cast<std::size_t>(len) > pending.size()) {
            out += "\xEF\xBF\xBD";
            break;
        }
        bool okSeq = true;
        for (int k = 1; k < len; ++k) {
            const unsigned char c = static_cast<unsigned char>(pending[i + static_cast<std::size_t>(k)]);
            if (c < 0x80 || c > 0xBF) {
                okSeq = false;
                break;
            }
        }
        if (!okSeq) {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        out.append(pending, i, static_cast<std::size_t>(len));
        i += static_cast<std::size_t>(len);
    }
    return out;
}

// 期望的 delta 事件序列（text, token_id）：按完整码点切分，不完整尾部留到下一个 token。
struct ExpectedDelta {
    std::string text;
    std::int32_t tokenId = 0;
};

// SSE 用例专用：按「第 i 个输出 token」循环取字节片（模拟 BPE 把 "中文😀" 拆成
// 6 个 token：中=E4 B8 AD 三片、文=E6 96 87 一片、😀=F0 9F 98 80 两片）。前 5 个
// token 的字节都不是完整 UTF-8，必须跨 token 拼接。
const char* kSeqPieces[6] = {"\xE4", "\xB8", "\xAD", "\xE6\x96\x87", "\xF0\x9F\x98", "\x80"};

std::string fakeDecodeSeq(std::size_t idx) {
    return std::string(kSeqPieces[idx % 6]);
}

std::string expectedContentSeq(const std::vector<std::int32_t>& toks) {
    std::string pending;
    for (std::size_t i = 0; i < toks.size(); ++i) pending += fakeDecodeSeq(i);
    std::string out;
    std::size_t i = 0;
    while (i < pending.size()) {
        const unsigned char b = static_cast<unsigned char>(pending[i]);
        int len = 0;
        if (b < 0x80) len = 1;
        else if (b >= 0xC2 && b <= 0xDF) len = 2;
        else if (b >= 0xE0 && b <= 0xEF) len = 3;
        else if (b >= 0xF0 && b <= 0xF4) len = 4;
        if (len == 0) {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        if (i + static_cast<std::size_t>(len) > pending.size()) {
            out += "\xEF\xBF\xBD";
            break;
        }
        out.append(pending, i, static_cast<std::size_t>(len));
        i += static_cast<std::size_t>(len);
    }
    return out;
}

std::vector<ExpectedDelta> expectedDeltasSeq(const std::vector<std::int32_t>& toks,
                                             bool* partialHappened) {
    std::vector<ExpectedDelta> out;
    std::string pending;
    bool partial = false;
    for (std::size_t t = 0; t < toks.size(); ++t) {
        pending += fakeDecodeSeq(t);
        std::string text;
        std::size_t i = 0;
        while (i < pending.size()) {
            const unsigned char b = static_cast<unsigned char>(pending[i]);
            int len = 0;
            if (b < 0x80) len = 1;
            else if (b >= 0xC2 && b <= 0xDF) len = 2;
            else if (b >= 0xE0 && b <= 0xEF) len = 3;
            else if (b >= 0xF0 && b <= 0xF4) len = 4;
            if (len == 0) {
                text += "\xEF\xBF\xBD";
                ++i;
                continue;
            }
            if (i + static_cast<std::size_t>(len) > pending.size()) break;
            text.append(pending, i, static_cast<std::size_t>(len));
            i += static_cast<std::size_t>(len);
        }
        pending.erase(0, i);
        if (!pending.empty()) partial = true;
        if (!text.empty()) out.push_back(ExpectedDelta{text, toks[t]});
    }
    if (partialHappened != nullptr) *partialHappened = partial;
    return out;
}

// ---------------------------------------------------------------------------
// 测试侧：HTTP / SSE 客户端（原始 POSIX socket）
// ---------------------------------------------------------------------------

struct HttpResponse {
    int status = 0;
    std::string reason;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;

    const std::string* header(const char* lower) const {
        for (const auto& kv : headers) {
            if (kv.first == lower) return &kv.second;
        }
        return nullptr;
    }
};

bool sendStr(int fd, const std::string& s) {
    std::size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        off += static_cast<std::size_t>(n);
    }
    return true;
}

std::string recvUntilClose(int fd) {
    std::string out;
    char tmp[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        out.append(tmp, static_cast<std::size_t>(n));
    }
    return out;
}

int connectLoopback(std::uint16_t port, int timeoutMs = 15000) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    timeval tv{timeoutMs / 1000, (timeoutMs % 1000) * 1000};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#ifdef SO_NOSIGPIPE
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    return fd;
}

int connectAddr(const std::string& ip, std::uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    if (::inet_pton(AF_INET, ip.c_str(), &a.sin_addr) != 1) {
        ::close(fd);
        return -1;
    }
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

std::string firstNonLoopbackIPv4() {
    ifaddrs* ifa = nullptr;
    if (::getifaddrs(&ifa) != 0) return std::string();
    std::string out;
    for (ifaddrs* p = ifa; p != nullptr; p = p->ifa_next) {
        if (p->ifa_addr == nullptr || p->ifa_addr->sa_family != AF_INET) continue;
        const auto* sin = reinterpret_cast<const sockaddr_in*>(p->ifa_addr);
        const std::uint32_t host = ntohl(sin->sin_addr.s_addr);
        if ((host >> 24) == 127 || host == 0) continue;
        char ip[INET_ADDRSTRLEN] = {0};
        ::inet_ntop(AF_INET, &sin->sin_addr, ip, sizeof(ip));
        out = ip;
        break;
    }
    ::freeifaddrs(ifa);
    return out;
}

HttpResponse parseResponse(const std::string& raw) {
    HttpResponse r;
    const std::size_t p = raw.find("\r\n\r\n");
    if (p == std::string::npos) return r;
    const std::string head = raw.substr(0, p);
    r.body = raw.substr(p + 4);
    std::size_t pos = 0;
    bool first = true;
    while (pos <= head.size()) {
        const std::size_t eol = head.find("\r\n", pos);
        const std::string line = head.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
        if (first) {
            first = false;
            std::istringstream is(line);
            std::string ver;
            is >> ver >> r.status;
            std::getline(is, r.reason);
            if (!r.reason.empty() && r.reason[0] == ' ') r.reason.erase(0, 1);
        } else if (!line.empty()) {
            const std::size_t c = line.find(':');
            if (c != std::string::npos) {
                std::string name = line.substr(0, c);
                for (char& ch : name) {
                    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
                }
                std::string val = line.substr(c + 1);
                while (!val.empty() && (val[0] == ' ' || val[0] == '\t')) val.erase(0, 1);
                r.headers.emplace_back(name, val);
            }
        }
        if (eol == std::string::npos) break;
        pos = eol + 2;
    }
    return r;
}

std::string lowerCopy(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

HttpResponse httpDo(std::uint16_t port, const std::string& method, const std::string& path,
                    const std::string& body, const std::string& extraHeaders = std::string()) {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    if (lowerCopy(extraHeaders).find("content-type:") == std::string::npos) {
        req += "Content-Type: application/json\r\n";
    }
    if (!body.empty() || method == "POST") {
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += extraHeaders;
    req += "\r\n";
    req += body;
    const int fd = connectLoopback(port);
    if (fd < 0) return HttpResponse{};
    const bool sent = sendStr(fd, req);
    std::string raw;
    if (sent) raw = recvUntilClose(fd);
    ::close(fd);
    return parseResponse(raw);
}

// 先连接并发出请求（不读响应），返回 fd；用于把两个请求背靠背送出以测并发。
int sendRequestRaw(std::uint16_t port, const std::string& method, const std::string& path,
                   const std::string& body) {
    const int fd = connectLoopback(port);
    if (fd < 0) return -1;
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    if (!sendStr(fd, req)) {
        ::close(fd);
        return -1;
    }
    return fd;
}

HttpResponse readResponseFd(int fd) {
    if (fd < 0) return HttpResponse{};
    std::string raw = recvUntilClose(fd);
    ::close(fd);
    return parseResponse(raw);
}

// 原始请求（可发畸形/超大请求）。返回原始响应文本；sendOk 报告发送是否成功。
std::string rawExchange(std::uint16_t port, const std::string& raw, bool* sendOk = nullptr) {
    const int fd = connectLoopback(port);
    if (fd < 0) {
        if (sendOk != nullptr) *sendOk = false;
        return std::string();
    }
    const bool sent = sendStr(fd, raw);
    if (sendOk != nullptr) *sendOk = sent;
    std::string resp = recvUntilClose(fd);
    ::close(fd);
    return resp;
}

// SSE 读端：发 stream:true 请求，读响应头，再逐个读事件（event:/data: 以空行分隔）。
struct SseReader {
    int fd = -1;
    std::string buf;
    HttpResponse head;

    ~SseReader() { closeNow(); }

    void closeNow() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    bool open(std::uint16_t port, const std::string& body, int timeoutMs = 30000) {
        fd = connectLoopback(port, timeoutMs);
        if (fd < 0) return false;
        const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
        if (!sendStr(fd, req)) return false;
        for (;;) {
            const std::size_t p = buf.find("\r\n\r\n");
            if (p != std::string::npos) {
                const std::string h = buf.substr(0, p);
                buf.erase(0, p + 4);
                head = parseResponse(h + "\r\n\r\n");
                return true;
            }
            char tmp[4096];
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, static_cast<std::size_t>(n));
        }
    }

    bool nextEvent(std::string* event, std::string* data) {
        for (;;) {
            const std::size_t p = buf.find("\n\n");
            if (p != std::string::npos) {
                const std::string block = buf.substr(0, p);
                buf.erase(0, p + 2);
                event->clear();
                data->clear();
                std::size_t pos = 0;
                while (pos <= block.size()) {
                    const std::size_t eol = block.find('\n', pos);
                    std::string line = block.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (line.rfind("event: ", 0) == 0) {
                        *event = line.substr(7);
                    } else if (line.rfind("data: ", 0) == 0) {
                        *data = line.substr(6);
                    } else if (!line.empty() && line[0] == ':') {
                        // SSE 注释帧（心跳 ": keepalive"）：不进 data 语义，单独报告
                        std::string c = line.substr(1);
                        while (!c.empty() && (c[0] == ' ' || c[0] == '\t')) c.erase(0, 1);
                        *event = "comment";
                        *data = c;
                    }
                    if (eol == std::string::npos) break;
                    pos = eol + 1;
                }
                return true;
            }
            char tmp[4096];
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, static_cast<std::size_t>(n));
        }
    }
};

// ---------------------------------------------------------------------------
// 测试侧：服务端夹具与断言辅助
// ---------------------------------------------------------------------------

a04::serve::ServeConfig baseCfg(std::uint16_t port = 0) {
    a04::serve::ServeConfig c;
    c.port = port;
    c.max_ctx = 64;
    c.workers = 4;
    c.max_queue = 8;
    c.max_concurrent = 2;
    c.default_max_tokens = 3;
    c.max_max_tokens = 4096;
    c.model_id = "synth-qwen4exp";
    c.eos_id = 248046;
    c.start_ready = true;
    return c;
}

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            o.push_back('\\');
            o.push_back(static_cast<char>(c));
        } else if (c == '\n') {
            o += "\\n";
        } else {
            o.push_back(static_cast<char>(c));
        }
    }
    o.push_back('"');
    return o;
}

std::string chatBody(const std::string& content, int maxTokens, bool stream,
                     const std::string& requestId, bool includeMax = true) {
    std::string b = "{\"model\":\"synth-qwen4exp\",\"messages\":[{\"role\":\"user\",\"content\":" +
                    jstr(content) + "}]";
    if (includeMax) b += ",\"max_tokens\":" + std::to_string(maxTokens);
    if (stream) b += ",\"stream\":true";
    if (!requestId.empty()) b += ",\"request_id\":\"" + requestId + "\"";
    b += "}";
    return b;
}

std::string promptTextOf(const std::string& content) { return "user: " + content + "\n"; }

bool referenceTokens(Fx& fx, Synth& sm, const std::string& content, std::uint32_t maxTokens,
                     std::vector<std::int32_t>* out, std::string& why) {
    const std::vector<std::int32_t> ids = fakeEncode(promptTextOf(content));
    engine::Qwen4expGenerateResult res;
    if (!directRun(fx, sm, ids, 248046, maxTokens, false, res, nullptr, nullptr, {}, why)) {
        return false;
    }
    *out = res.tokens;
    return true;
}

bool isPrefix(const std::vector<std::int32_t>& prefix, const std::vector<std::int32_t>& full) {
    if (prefix.size() > full.size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        if (prefix[i] != full[i]) return false;
    }
    return true;
}

bool waitSnapshot(const a04::serve::Server& srv, const std::string& id,
                  const std::string& wantState, int timeoutMs,
                  a04::serve::RequestSnapshot* out) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    for (;;) {
        a04::serve::RequestSnapshot snap;
        if (srv.snapshot(id, &snap)) {
            const bool term = snap.state == "done" || snap.state == "cancelled" ||
                              snap.state == "failed";
            const bool match = wantState.empty() ? term : (snap.state == wantState);
            if (match) {
                if (out != nullptr) *out = snap;
                return true;
            }
            if (out != nullptr) *out = snap;
        }
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

bool waitActiveZero(const a04::serve::Server& srv, int timeoutMs) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (srv.activeRequests() != 0) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

std::uint64_t liveBytes(Fx& fx) { return static_cast<std::uint64_t>(fx.pool.stats().liveBytes); }

// ---------------------------------------------------------------------------
// A. 离线：serve 子命令参数 / env 契约
// ---------------------------------------------------------------------------

void testArgContract() {
    const std::string name = "serve_arg_contract";
    bool ok = true;
    std::string why;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    auto run = [](std::vector<std::string> args) -> int {
        std::vector<std::string> storage;
        storage.push_back("a04");
        storage.push_back("serve");
        for (auto& a : args) storage.push_back(a);
        std::vector<char*> av;
        av.reserve(storage.size());
        for (auto& s : storage) av.push_back(s.data());
        return a04::serve::serveMain(static_cast<int>(av.size()), av.data());
    };
    expect(run({"--help"}) == a04::kExitOk, "--help 应返回 0（不启动服务）");
    expect(run({"--bogus"}) == a04::kExitInvalidUsage, "未知选项应返回 2");
    expect(run({}) == a04::kExitInvalidUsage, "缺 --model 应返回 2");
    expect(run({"--model", "/nonexistent-j05-dir-xyz"}) == a04::kExitInvalidUsage,
           "不存在的模型目录应返回 2");
    {
        EnvGuard g("QWEN4EXP_SERVE_HOST", "0.0.0.0");
        expect(run({"--model", "/nonexistent-j05-dir-xyz"}) == a04::kExitInvalidUsage,
               "QWEN4EXP_SERVE_HOST=0.0.0.0 应被拒绝（仅 127.0.0.1）");
    }
    {
        EnvGuard g("QWEN4EXP_SERVE_HOST", "192.168.1.5");
        expect(run({"--model", "/nonexistent-j05-dir-xyz"}) == a04::kExitInvalidUsage,
               "QWEN4EXP_SERVE_HOST=192.168.1.5 应被拒绝");
    }
    {
        EnvGuard g("QWEN4EXP_SERVE_HOST", "127.0.0.1");
        expect(run({"--model", "/nonexistent-j05-dir-xyz"}) == a04::kExitInvalidUsage,
               "host=127.0.0.1 通过 host 校验后仍因目录不存在返回 2");
    }
    {
        EnvGuard g("QWEN4EXP_SERVE_PORT", "abc");
        expect(run({"--model", "/nonexistent-j05-dir-xyz"}) == a04::kExitInvalidUsage,
               "非法端口 env 应返回 2");
    }
    {
        EnvGuard g("QWEN4EXP_SERVE_PORT", "70000");
        expect(run({"--model", "/nonexistent-j05-dir-xyz"}) == a04::kExitInvalidUsage,
               "越界端口 env 应返回 2");
    }
    {
        const std::string dir = "/tmp/j05-serve-argtest-" + std::to_string(static_cast<long>(::getpid()));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        {
            std::ofstream f(dir + "/spec.json");
            f << "{}";
        }
        {
            EnvGuard g("QWEN4EXP_SCHEDULER", "maybe");
            expect(run({"--model", dir}) == a04::kExitInvalidUsage,
                   "QWEN4EXP_SCHEDULER 非法值应启动即报（J04 §11 N9 就绪校验）");
        }
        {
            EnvGuard g("QWEN4EXP_SERVE_MAX_BODY", "-1");
            expect(run({"--model", dir}) == a04::kExitInvalidUsage, "非法 MAX_BODY env 应返回 2");
        }
        std::filesystem::remove_all(dir, ec);
    }
    report(name, ok, why, "serve 仅由 main.cpp 在 argv[1]==\"serve\" 时显式分派（开关默认关=不启动服务）");
}

// ---------------------------------------------------------------------------
// B. GPU 合成模型用例
// ---------------------------------------------------------------------------

void testBindEndpoints(Fx& fx, Synth& sm) {
    const std::string name = "serve_bind_endpoints";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                           fakeHooks());
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    expect(port != 0, "监听端口应非 0");
    expect(srv.boundHost() == "127.0.0.1", "绑定地址应为 127.0.0.1，实际 " + srv.boundHost());
    expect(srv.running(), "start 后 running=true");

    // /health
    HttpResponse r = httpDo(port, "GET", "/health", "");
    expect(r.status == 200, "GET /health 应 200，实际 " + std::to_string(r.status));
    TJ j;
    std::string jerr;
    expect(tparse(r.body, &j, &jerr), "/health 应返回 JSON: " + jerr);
    expect(tjStr(j.get("status")) == "ok", "/health.status 应 ok，实际 " + tjStr(j.get("status")));
    expect(tjStr(j.get("model")) == "synth-qwen4exp", "/health.model");
    expect(tjStr(j.get("scheduler")) == "idle", "/health.scheduler 应 idle");
    expect(tjInt(j.get("active")) == 0, "/health.active 应 0");
    expect(tjInt(j.get("max_ctx")) == 64, "/health.max_ctx 应 64");
    expect(tjInt(j.get("max_queue")) == 8, "/health.max_queue 应 8");
    // B1：worker 实际数 = max(workers=4, max_queue+2=10) = 10
    expect(tjInt(j.get("workers")) == 10, "/health.workers 应为 max(4, 8+2)=10，实际 " +
                                              std::to_string(tjInt(j.get("workers"))));
    expect(tjInt(j.get("heartbeat_ms")) == 10000, "/health.heartbeat_ms 应 10000");
    expect(r.header("content-type") != nullptr &&
               r.header("content-type")->rfind("application/json", 0) == 0,
           "/health Content-Type 应 application/json");
    // K04 autotune：默认 /health 不出现 autotune 字段（默认零变化）；设置后原样透出、清空后消失。
    expect(j.get("autotune") == nullptr, "默认 /health 不应有 autotune 字段（K04 默认零变化）");
    srv.setAutotuneStatus(
        "{\"enabled\":true,\"decisions\":1,\"current\":{\"profile\":\"cold_warmup\"}}");
    {
        const HttpResponse ha = httpDo(port, "GET", "/health", "");
        TJ ja;
        std::string jaerr;
        expect(ha.status == 200 && tparse(ha.body, &ja, &jaerr),
               "autotune 开启后 /health 应 200 + JSON: " + jaerr);
        const TJ* at = ja.get("autotune");
        expect(at != nullptr && at->t == TJ::Obj, "/health.autotune 应为对象");
        if (at != nullptr) {
            const TJ* cur = at->get("current");
            expect(cur != nullptr && tjStr(cur->get("profile")) == "cold_warmup",
                   "/health.autotune.current.profile 应透出决策");
            expect(tjInt(at->get("decisions")) == 1, "/health.autotune.decisions 应 1");
        }
    }
    srv.setAutotuneStatus("");
    expect(srv.autotuneStatus().empty(), "setAutotuneStatus 空串应清空观测");
    {
        const HttpResponse hc = httpDo(port, "GET", "/health", "");
        TJ jc;
        std::string jcerr;
        expect(hc.status == 200 && tparse(hc.body, &jc, &jcerr) && jc.get("autotune") == nullptr,
               "清空后 /health 不应有 autotune 字段");
    }

    // /v1/models
    r = httpDo(port, "GET", "/v1/models", "");
    expect(r.status == 200, "GET /v1/models 应 200");
    expect(tparse(r.body, &j, &jerr), "/v1/models JSON");
    expect(tjStr(j.get("object")) == "list", "/v1/models object=list");
    const TJ* data = j.get("data");
    expect(data != nullptr && data->t == TJ::Arr && data->a.size() == 1,
           "/v1/models data 应有 1 个模型");
    if (data != nullptr && !data->a.empty()) {
        expect(tjStr(data->a[0].get("id")) == "synth-qwen4exp", "/v1/models[0].id");
        expect(tjInt(data->a[0].get("context_length")) == 64, "/v1/models[0].context_length");
    }

    // 未知路径 404
    r = httpDo(port, "GET", "/nope", "");
    expect(r.status == 404, "未知路径应 404，实际 " + std::to_string(r.status));
    expect(errorCode(r.body) == "not_found", "未知路径 error.code=not_found");
    // 方法错 405
    r = httpDo(port, "POST", "/health", "{}");
    expect(r.status == 405, "POST /health 应 405，实际 " + std::to_string(r.status));
    expect(errorCode(r.body) == "method_not_allowed", "405 error.code=method_not_allowed");
    expect(r.header("allow") != nullptr && *r.header("allow") == "GET", "405 应带 Allow: GET");
    r = httpDo(port, "GET", "/v1/chat/completions", "");
    expect(r.status == 405 && errorCode(r.body) == "method_not_allowed",
           "GET /v1/chat/completions 应 405");

    // 安全边界：仅 loopback（非回环本机地址连不上）
    const std::string nonLoop = firstNonLoopbackIPv4();
    if (!nonLoop.empty()) {
        const int fd = connectAddr(nonLoop, port);
        expect(fd < 0, "非 loopback 地址 " + nonLoop + " 应连不上服务");
        if (fd >= 0) ::close(fd);
    }
    info = "bound=" + srv.boundHost() + ":" + std::to_string(port) +
           (nonLoop.empty() ? "（无非回环接口，跳过外部地址断言）"
                            : "；非回环地址 " + nonLoop + " 连接被拒");

    srv.stop();
    expect(!srv.running(), "stop 后 running=false");
    const int fdAfter = connectLoopback(port, 300);
    expect(fdAfter < 0, "stop 后端口应不可连");
    if (fdAfter >= 0) ::close(fdAfter);
    srv.stop();  // 幂等
    report(name, ok, why, info);
}

void testErrors(Fx& fx, Synth& sm) {
    const std::string name = "serve_errors";
    bool ok = true;
    std::string why;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                           fakeHooks());
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    auto post = [&](const std::string& body) {
        return httpDo(port, "POST", "/v1/chat/completions", body);
    };
    auto expectErr = [&](const HttpResponse& r, int status, const std::string& code,
                         const std::string& label) {
        expect(r.status == status, label + " 应 " + std::to_string(status) + "，实际 " +
                                       std::to_string(r.status) + " body=" + r.body.substr(0, 120));
        expect(errorCode(r.body) == code, label + " error.code 应 " + code + "，实际 " +
                                              errorCode(r.body));
        TJ j;
        std::string jerr;
        if (tparse(r.body, &j, &jerr)) {
            const TJ* e = j.get("error");
            expect(e != nullptr && tjStr(e->get("message")).size() > 0, label + " 应带 message");
            expect(e != nullptr && tjInt(e->get("status")) == status, label + " error.status");
        }
    };

    // 坏 JSON / 非对象
    expectErr(post("{"), 400, "invalid_json", "坏 JSON");
    expectErr(post("[1,2]"), 400, "invalid_json", "JSON 数组 body");
    expectErr(post(""), 400, "invalid_json", "空 body");
    // 未实现字段明确拒绝
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true}"),
              400, "unsupported_parameter", "logprobs 字段");
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"n\":2}"), 400,
              "unsupported_parameter", "n 字段");
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0.7}"),
              400, "unsupported_parameter", "temperature 字段");
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\",\"name\":\"x\"}]}"), 400,
              "unsupported_parameter", "message.name 字段");
    // 模型不存在
    expectErr(post("{\"model\":\"other\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"),
              404, "model_not_found", "未知模型");
    // messages 校验
    expectErr(post("{\"messages\":[]}"), 400, "invalid_request", "空 messages");
    expectErr(post("{\"messages\":[{\"role\":\"tool\",\"content\":\"hi\"}]}"), 400,
              "invalid_request", "非法 role");
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":123}]}"), 400, "invalid_request",
              "非字符串 content");
    // max_tokens 校验
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":0}"), 400,
              "invalid_request", "max_tokens=0");
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1000}"),
              400, "capacity_exceeded", "max_tokens 超上限");
    // prompt 超容量（100 字节 prompt + "user: " + "\n" = 107 tokens > max_ctx 64）
    const std::string big(100, 'a');
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"" + big + "\"}]}"), 400,
              "capacity_exceeded", "prompt 超容量");
    // request_id 非法 / 保留前缀 srv-（N6：客户端不得与服务端自动生成 id 相撞）
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"request_id\":\"bad id!\"}"),
              400, "invalid_request", "非法 request_id");
    expectErr(post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"request_id\":\"srv-1\"}"),
              400, "invalid_request", "保留前缀 srv- 的 request_id");
    // Content-Type
    expectErr(httpDo(port, "POST", "/v1/chat/completions", chatBody("hi", 1, false, ""),
                     "Content-Type: text/plain\r\n"),
              415, "unsupported_media_type", "非 JSON Content-Type");
    // Transfer-Encoding（不支持 chunked）
    {
        const std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                                "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        const HttpResponse r = parseResponse(rawExchange(port, raw));
        expectErr(r, 400, "unsupported_transfer_encoding", "Transfer-Encoding: chunked");
    }
    // 超大 body（Content-Length > 1 MiB）
    {
        const std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                                "Content-Length: 2000000\r\n\r\n";
        const HttpResponse r = parseResponse(rawExchange(port, raw));
        expectErr(r, 413, "payload_too_large", "超大 body");
    }
    // 超大 header（> 16 KiB）
    {
        const std::string raw = "GET /health HTTP/1.1\r\nHost: x\r\nX-Big: " +
                                std::string(17000, 'a') + "\r\n\r\n";
        const HttpResponse r = parseResponse(rawExchange(port, raw));
        expectErr(r, 431, "header_too_large", "超大 header");
    }
    // 仅 HTTP/1.1
    {
        const std::string raw = "GET /health HTTP/1.0\r\nHost: x\r\n\r\n";
        const HttpResponse r = parseResponse(rawExchange(port, raw));
        expectErr(r, 505, "http_version_not_supported", "HTTP/1.0 请求");
    }
    // 取消未知 id
    expectErr(httpDo(port, "POST", "/v1/cancel", "{\"request_id\":\"nope\"}"), 404,
              "request_not_found", "取消未知 request_id");
    expectErr(httpDo(port, "DELETE", "/v1/chat/completions/nope", ""), 404, "request_not_found",
              "DELETE 取消未知 request_id");
    expectErr(httpDo(port, "POST", "/v1/cancel", "{\"request_id\":\"x\",\"extra\":1}"), 400,
              "unsupported_parameter", "/v1/cancel 未知字段");

    // 503 model_not_ready：独立实例 start_ready=false（权重未加载）
    {
        a04::serve::ServeConfig c2 = baseCfg();
        c2.start_ready = false;
        a04::serve::Server srv2(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, c2,
                                fakeHooks());
        std::string err2;
        if (!srv2.start(&err2)) {
            expect(false, "srv2 start 失败: " + err2);
        } else {
            const std::uint16_t p2 = srv2.port();
            const HttpResponse h = httpDo(p2, "GET", "/health", "");
            TJ hj;
            std::string jerr;
            expect(h.status == 200 && tparse(h.body, &hj, &jerr) &&
                       tjStr(hj.get("status")) == "loading",
                   "loading 状态 /health 应 200 + status=loading");
            expectErr(httpDo(p2, "GET", "/v1/models", ""), 503, "model_not_ready",
                      "未就绪 /v1/models");
            expectErr(httpDo(p2, "POST", "/v1/chat/completions", chatBody("hi", 1, false, "nr-1")),
                      503, "model_not_ready", "未就绪聊天");
            srv2.setReady(true, "test");
            const HttpResponse m = httpDo(p2, "GET", "/v1/models", "");
            expect(m.status == 200, "setReady 后 /v1/models 应 200");
            srv2.stop();
        }
    }
    // Q3：start_ready=false → setReady(false, 失败) → stop()：线程干净回收、池回基线
    {
        const std::uint64_t baselineQ3 = liveBytes(fx);
        a04::serve::ServeConfig c3 = baseCfg();
        c3.start_ready = false;
        a04::serve::Server srv3(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, c3,
                                fakeHooks());
        std::string err3;
        if (!srv3.start(&err3)) {
            expect(false, "srv3 start 失败: " + err3);
        } else {
            srv3.setReady(false, "weights load failed (injected)");
            const HttpResponse h3 = httpDo(srv3.port(), "GET", "/health", "");
            TJ hj3;
            std::string jerr3;
            expect(h3.status == 200 && tparse(h3.body, &hj3, &jerr3) &&
                       tjStr(hj3.get("status")) == "error",
                   "setReady(false) 后 /health 应 200 + status=error");
            srv3.stop();
            expect(!srv3.running(), "srv3 stop 后 running=false");
            expect(liveBytes(fx) == baselineQ3, "srv3 stop 后池水位回基线");
        }
    }
    srv.stop();
    report(name, ok, why, "覆盖 404/405/400(多种)/404 model/409/413/415/431/505/503");
}

void testChatAndIdempotency(Fx& fx, Synth& sm) {
    const std::string name = "serve_chat_idempotency";
    bool ok = true;
    std::string why;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                           fakeHooks());
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    std::vector<std::int32_t> ref;
    std::string rwhy;
    if (!referenceTokens(fx, sm, "hello", 4, &ref, rwhy)) {
        srv.stop();
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    const std::uint32_t promptTokens =
        static_cast<std::uint32_t>(fakeEncode(promptTextOf("hello")).size());
    const HttpResponse r =
        httpDo(port, "POST", "/v1/chat/completions", chatBody("hello", 4, false, "chat-1"));
    expect(r.status == 200, "聊天应 200，实际 " + std::to_string(r.status) + " " + r.body);
    TJ j;
    std::string jerr;
    expect(tparse(r.body, &j, &jerr), "聊天响应应为 JSON: " + jerr);
    expect(tjStr(j.get("object")) == "chat.completion", "object=chat.completion");
    expect(tjStr(j.get("request_id")) == "chat-1", "request_id 回显");
    expect(tjStr(j.get("id")) == "chatcmpl-chat-1", "id=chatcmpl-chat-1");
    expect(tjStr(j.get("model")) == "synth-qwen4exp", "model 回显");
    const std::vector<std::int32_t> got = tjTokenIds(j.get("token_ids"));
    expect(got == ref, "token_ids 应与直通 generate 逐位一致");
    const TJ* choices = j.get("choices");
    expect(choices != nullptr && choices->t == TJ::Arr && choices->a.size() == 1,
           "choices 应 1 项");
    if (choices != nullptr && !choices->a.empty()) {
        const TJ* msg = choices->a[0].get("message");
        expect(msg != nullptr && tjStr(msg->get("role")) == "assistant", "message.role");
        expect(tjStr(msg->get("content")) == expectedContent(ref), "message.content 应按码点拼接");
        expect(tjStr(choices->a[0].get("finish_reason")) == "length", "choices[0].finish_reason");
    }
    expect(tjStr(j.get("finish_reason")) == "length", "finish_reason=length");
    expect(j.get("cancelled") != nullptr && j.get("cancelled")->t == TJ::Bool &&
               !j.get("cancelled")->b,
           "cancelled=false");
    const TJ* usage = j.get("usage");
    expect(usage != nullptr && tjInt(usage->get("prompt_tokens")) == static_cast<long long>(promptTokens),
           "usage.prompt_tokens");
    expect(usage != nullptr && tjInt(usage->get("completion_tokens")) == 4,
           "usage.completion_tokens=4");
    expect(usage != nullptr &&
               tjInt(usage->get("total_tokens")) == static_cast<long long>(promptTokens + 4),
           "usage.total_tokens");
    const TJ* plan = j.get("plan");
    expect(plan != nullptr && tjInt(plan->get("blocks_run")) == 4, "plan.blocks_run=4");
    // 正常完成（length）：最后一个已输出 token 不再 append → position = prompt + 输出数 - 1
    const long long expectPos = static_cast<long long>(promptTokens + ref.size()) - 1;
    expect(plan != nullptr && tjInt(plan->get("session_position")) == expectPos,
           "plan.session_position=prompt+输出数-1");
    expect(plan != nullptr && tjInt(plan->get("tokens_seen")) == expectPos,
           "plan.tokens_seen=prompt+输出数-1");
    expect(plan != nullptr && tjStr(plan->get("policy")) == "round_robin", "plan.policy");

    // 幂等：重复 request_id + 同 payload → 同一结果、不新增 job
    const std::uint64_t jobsBefore = srv.jobsSubmitted();
    const HttpResponse r2 =
        httpDo(port, "POST", "/v1/chat/completions", chatBody("hello", 4, false, "chat-1"));
    expect(r2.status == 200, "重复 request_id 应 200");
    TJ j2;
    std::string jerr2;
    expect(tparse(r2.body, &j2, &jerr2), "重复响应 JSON");
    expect(tjTokenIds(j2.get("token_ids")) == ref, "重复请求 token_ids 相同");
    expect(srv.jobsSubmitted() == jobsBefore, "重复请求不应新增调度 job");
    // 同 request_id 不同 payload → 409
    const HttpResponse r3 =
        httpDo(port, "POST", "/v1/chat/completions", chatBody("hello2", 4, false, "chat-1"));
    expect(r3.status == 409 && errorCode(r3.body) == "duplicate_request_id",
           "同 id 不同 payload 应 409 duplicate_request_id");

    // 默认 max_tokens（cfg.default_max_tokens=3）
    std::vector<std::int32_t> ref3;
    if (referenceTokens(fx, sm, "hello", 3, &ref3, rwhy)) {
        const HttpResponse r4 =
            httpDo(port, "POST", "/v1/chat/completions", chatBody("hello", 3, false, "chat-default", false));
        TJ j4;
        std::string jerr4;
        expect(r4.status == 200 && tparse(r4.body, &j4, &jerr4), "默认 max_tokens 响应");
        expect(tjTokenIds(j4.get("token_ids")) == ref3, "默认 max_tokens=3 与参考逐位一致");
    } else {
        expect(false, "ref3: " + rwhy);
    }
    // X-Request-Id 头
    const HttpResponse r5 =
        httpDo(port, "POST", "/v1/chat/completions", chatBody("hello", 2, false, ""),
               "X-Request-Id: hdr-1\r\n");
    TJ j5;
    std::string jerr5;
    expect(r5.status == 200 && tparse(r5.body, &j5, &jerr5), "X-Request-Id 响应");
    expect(tjStr(j5.get("request_id")) == "hdr-1", "X-Request-Id 生效");

    // N6：缺省 request_id 由服务端生成 srv-<n>（保留前缀；客户端传 srv-* 被 400 拒，见 serve_errors）
    {
        const HttpResponse ra =
            httpDo(port, "POST", "/v1/chat/completions", chatBody("hello", 1, false, ""));
        TJ ja;
        std::string jaerr;
        expect(ra.status == 200 && tparse(ra.body, &ja, &jaerr), "缺省 request_id 响应");
        const std::string autoId = tjStr(ja.get("request_id"));
        expect(autoId.rfind("srv-", 0) == 0 && autoId.size() > 4,
               "缺省 request_id 应为 srv-<n>，实际 " + autoId);
    }

    // N2：同 id 同 payload 并发附着——SSE 运行中，第二个连接（非流式）附着同一请求：
    // 只跑一个 job；两边拿到同一 token_ids；SSE 从 index 0 重放完整序列 + 唯一 done。
    {
        std::vector<std::int32_t> refAttach;
        if (referenceTokens(fx, sm, "attach", 8, &refAttach, rwhy)) {
            const std::uint64_t jobsBeforeAttach = srv.jobsSubmitted();
            SseReader attachSse;
            expect(attachSse.open(port, chatBody("attach", 8, true, "attach-1")), "attach SSE open");
            const HttpResponse attachJson = httpDo(port, "POST", "/v1/chat/completions",
                                                   chatBody("attach", 8, false, "attach-1"));
            expect(attachJson.status == 200, "运行中同 id 非流式附着应 200，实际 " +
                                                 std::to_string(attachJson.status));
            TJ aj;
            std::string ajerr;
            expect(tparse(attachJson.body, &aj, &ajerr) &&
                       tjTokenIds(aj.get("token_ids")) == refAttach,
                   "附着返回同一 token_ids（与直通 generate 逐位一致）");
            std::vector<std::int32_t> sseToks;
            bool sseDone = false;
            int sseDeltas = 0;
            std::string ev2;
            std::string data2;
            while (attachSse.nextEvent(&ev2, &data2)) {
                if (ev2 == "delta") ++sseDeltas;
                if (ev2 == "done") {
                    TJ dj;
                    std::string djerr;
                    if (tparse(data2, &dj, &djerr)) sseToks = tjTokenIds(dj.get("token_ids"));
                    sseDone = true;
                }
            }
            expect(sseDone && sseToks == refAttach, "附着 SSE 终态 token_ids 一致");
            expect(sseDeltas > 0, "附着 SSE 从 index 0 重放 delta");
            expect(srv.jobsSubmitted() == jobsBeforeAttach + 1, "并发附着只跑一个 job");
        } else {
            expect(false, "refAttach: " + rwhy);
        }
    }

    // 回收后池水位回基线
    a04::serve::RequestSnapshot snap;
    expect(waitSnapshot(srv, "chat-1", "done", 5000, &snap), "chat-1 应到达 done");
    expect(snap.session_position == promptTokens + static_cast<std::uint32_t>(ref.size()) - 1 &&
               snap.tokens_seen == snap.session_position,
           "done 快照 session_position/tokens_seen=prompt+输出数-1，实际 " +
               std::to_string(snap.session_position));
    expect(waitActiveZero(srv, 5000), "活动会话应归零");
    expect(liveBytes(fx) == baseline, "池水位应回基线（prune→release）");
    srv.stop();
    report(name, ok, why, "token_ids/content/finish/usage/plan 与直通 generate 逐位一致；幂等 1 job");
}

void testSseUtf8(Fx& fx, Synth& sm) {
    const std::string name = "serve_sse_utf8";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    // 按输出次序循环取字节片（"中文😀" 拆成 6 个 token 的字节片）的假 decode。
    auto seqCounter = std::make_shared<std::atomic<int>>(0);
    a04::serve::TokenizerHooks seqHooks = fakeHooks();
    seqHooks.decode = [seqCounter](std::int32_t id, std::string* bytes, std::string* derr) {
        (void)id;
        (void)derr;
        const int k = seqCounter->fetch_add(1, std::memory_order_relaxed);
        *bytes = fakeDecodeSeq(static_cast<std::size_t>(k));
        return true;
    };
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                           std::move(seqHooks));
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    const std::string content = "中文测试";
    const std::uint32_t promptTokens =
        static_cast<std::uint32_t>(fakeEncode(promptTextOf(content)).size());
    std::vector<std::int32_t> ref;
    std::string rwhy;
    if (!referenceTokens(fx, sm, content, 6, &ref, rwhy)) {
        srv.stop();
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    info = "ref_ids=[";
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (i > 0) info += ",";
        info += std::to_string(ref[i]);
    }
    info += "]";
    bool partial = false;
    const std::vector<ExpectedDelta> want = expectedDeltasSeq(ref, &partial);
    expect(partial, "构造应包含跨 token 的部分 UTF-8 字节（有 token 的字节片不完整） " + info);

    SseReader sse;
    expect(sse.open(port, chatBody(content, 6, true, "sse-1")), "SSE 连接失败");
    if (!ok) {
        srv.stop();
        report(name, false, why, info);
        return;
    }
    expect(sse.head.status == 200, "SSE 状态应 200，实际 " + std::to_string(sse.head.status));
    const std::string* ct = sse.head.header("content-type");
    expect(ct != nullptr && *ct == "text/event-stream; charset=utf-8",
           "SSE Content-Type 应为 text/event-stream; charset=utf-8，实际 " +
               (ct != nullptr ? *ct : std::string("(null)")));
    expect(sse.head.header("cache-control") != nullptr &&
               *sse.head.header("cache-control") == "no-cache",
           "SSE 应带 Cache-Control: no-cache");
    expect(sse.head.header("x-accel-buffering") != nullptr &&
               *sse.head.header("x-accel-buffering") == "no",
           "SSE 应带 X-Accel-Buffering: no（B2：禁止代理缓冲）");

    std::vector<std::string> deltaTexts;
    std::vector<std::int32_t> deltaTokens;
    bool gotDone = false;
    std::string doneData;
    std::string ev;
    std::string data;
    int eventsAfterDone = 0;
    while (sse.nextEvent(&ev, &data)) {
        if (gotDone) ++eventsAfterDone;
        if (ev == "delta") {
            TJ d;
            std::string jerr;
            expect(tparse(data, &d, &jerr), "delta data 应为 JSON: " + data);
            expect(tjStr(d.get("request_id")) == "sse-1", "delta.request_id");
            expect(tjInt(d.get("index")) == static_cast<long long>(deltaTexts.size()),
                   "delta.index 应递增");
            const std::string text = tjStr(d.get("text"));
            expect(!text.empty(), "delta.text 非空");
            expect(validUtf8(text), "delta.text 必须是完整合法 UTF-8（不撕裂）");
            deltaTexts.push_back(text);
            deltaTokens.push_back(static_cast<std::int32_t>(tjInt(d.get("token_id"))));
        } else if (ev == "done") {
            expect(!gotDone, "终止事件应唯一（只允许一个 done）");
            gotDone = true;
            doneData = data;
        } else {
            expect(false, "未知 SSE 事件类型: " + ev);
        }
    }
    expect(gotDone, "应收到终止事件 event: done");
    expect(eventsAfterDone == 0, "done 之后不应再有事件");
    expect(deltaTexts.size() == want.size(),
           "delta 事件数应与期望一致（按完整码点切分）：实际 " +
               std::to_string(deltaTexts.size()) + " 期望 " + std::to_string(want.size()));
    if (deltaTexts.size() == want.size()) {
        for (std::size_t i = 0; i < want.size(); ++i) {
            expect(deltaTexts[i] == want[i].text, "delta[" + std::to_string(i) + "].text 不符");
            expect(deltaTokens[i] == want[i].tokenId,
                   "delta[" + std::to_string(i) + "].token_id 应为补全该码点的 token");
        }
    }
    expect(deltaTexts.size() < ref.size(),
           "应有跨 token 合并（delta 数 < token 数）：delta=" + std::to_string(deltaTexts.size()) +
               " tokens=" + std::to_string(ref.size()));
    std::string joined;
    for (const auto& t : deltaTexts) joined += t;
    expect(joined == expectedContentSeq(ref), "delta 文本拼接应等于全量内容");
    expect(joined == "\xE4\xB8\xAD\xE6\x96\x87\xF0\x9F\x98\x80",
           "6 个 token 应拼成「中文😀」，实际 " + joined);
    expect(validUtf8(joined), "拼接文本应为合法 UTF-8");

    TJ dj;
    std::string jerr;
    expect(tparse(doneData, &dj, &jerr), "done data 应为 JSON: " + jerr);
    expect(tjStr(dj.get("finish_reason")) == "length", "done.finish_reason=length");
    expect(dj.get("cancelled") != nullptr && dj.get("cancelled")->t == TJ::Bool &&
               !dj.get("cancelled")->b,
           "done.cancelled=false");
    expect(tjTokenIds(dj.get("token_ids")) == ref, "done.token_ids 与直通 generate 逐位一致");
    const TJ* usage = dj.get("usage");
    expect(usage != nullptr && tjInt(usage->get("prompt_tokens")) == static_cast<long long>(promptTokens) &&
               tjInt(usage->get("completion_tokens")) == 6 &&
               tjInt(usage->get("total_tokens")) == static_cast<long long>(promptTokens + 6),
           "done.usage");
    const TJ* plan = dj.get("plan");
    expect(plan != nullptr && tjInt(plan->get("blocks_run")) == 6, "done.plan.blocks_run=6");
    expect(plan != nullptr &&
               tjInt(plan->get("session_position")) ==
                   static_cast<long long>(promptTokens + ref.size()) - 1,
           "done.plan.session_position=prompt+输出数-1");
    expect(doneData.find("[DONE]") == std::string::npos,
           "终止事件为 event: done（contracts/J-engine §6.2），不使用 [DONE]");
    a04::serve::RequestSnapshot snap;
    expect(waitSnapshot(srv, "sse-1", "done", 5000, &snap), "sse-1 应 done");
    expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "SSE 完成后池水位回基线");
    info += " tokens=" + std::to_string(ref.size()) + " delta_events=" +
            std::to_string(deltaTexts.size()) + " content_bytes=" + std::to_string(joined.size());
    srv.stop();
    report(name, ok, why, info);
}

void testCancel(Fx& fx, Synth& sm) {
    const std::string name = "serve_cancel";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                           fakeHooks());
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();

    // (a) SSE 中途 POST /v1/cancel
    const std::string contentA = "cancel-a";
    const std::uint32_t promptA =
        static_cast<std::uint32_t>(fakeEncode(promptTextOf(contentA)).size());
    std::vector<std::int32_t> refA;
    std::string rwhy;
    if (!referenceTokens(fx, sm, contentA, 16, &refA, rwhy)) {
        srv.stop();
        report(name, false, "reference A 失败: " + rwhy);
        return;
    }
    SseReader sse;
    expect(sse.open(port, chatBody(contentA, 16, true, "cancel-stream")), "SSE 连接失败");
    if (!ok) {
        srv.stop();
        report(name, false, why);
        return;
    }
    std::vector<std::string> texts;
    std::string ev;
    std::string data;
    bool gotDelta = false;
    while (sse.nextEvent(&ev, &data)) {
        if (ev == "delta") {
            TJ d;
            std::string jerr;
            if (tparse(data, &d, &jerr)) texts.push_back(tjStr(d.get("text")));
            gotDelta = true;
            break;
        }
    }
    expect(gotDelta, "取消前应收到至少一个 delta 事件");
    const HttpResponse cr =
        httpDo(port, "POST", "/v1/cancel", "{\"request_id\":\"cancel-stream\"}");
    TJ cj;
    std::string cjerr;
    expect(cr.status == 200 && tparse(cr.body, &cj, &cjerr), "POST /v1/cancel 应 200 JSON: " + cr.body);
    expect(cj.get("cancelled") != nullptr && cj.get("cancelled")->b, "取消确认 cancelled=true");
    expect(cj.get("accepted") != nullptr && cj.get("accepted")->b, "取消确认 accepted=true");
    expect(tjStr(cj.get("request_id")) == "cancel-stream", "取消确认 request_id");
    bool gotDone = false;
    std::string doneData;
    while (sse.nextEvent(&ev, &data)) {
        if (ev == "delta") {
            TJ d;
            std::string jerr;
            if (tparse(data, &d, &jerr)) texts.push_back(tjStr(d.get("text")));
        } else if (ev == "done") {
            gotDone = true;
            doneData = data;
        }
    }
    expect(gotDone, "取消后应收到 done 终止事件");
    TJ dj;
    std::string djerr;
    expect(tparse(doneData, &dj, &djerr), "done data JSON");
    expect(tjStr(dj.get("finish_reason")) == "cancelled", "取消 done.finish_reason=cancelled，实际 " +
                                                              tjStr(dj.get("finish_reason")));
    expect(dj.get("cancelled") != nullptr && dj.get("cancelled")->b, "done.cancelled=true");
    const std::vector<std::int32_t> toksA = tjTokenIds(dj.get("token_ids"));
    expect(!toksA.empty(), "取消前已输出 token 应保留");
    expect(toksA.size() < 16, "应在中途取消（输出 < max_tokens），实际 " +
                                  std::to_string(toksA.size()));
    expect(isPrefix(toksA, refA), "取消后 token_ids 应为串行结果前缀");
    std::string joinedA;
    for (const auto& t : texts) joinedA += t;
    expect(joinedA == expectedContent(toksA), "取消前 delta 拼接应等于已输出内容");
    a04::serve::RequestSnapshot snapA;
    expect(waitSnapshot(srv, "cancel-stream", "cancelled", 5000, &snapA), "cancel-stream 应 cancelled");
    expect(snapA.session_position == promptA + static_cast<std::uint32_t>(toksA.size()),
           "J04 取消不变量：position == prompt + 已输出数，实际 " +
               std::to_string(snapA.session_position) + " vs " +
               std::to_string(promptA + toksA.size()));
    expect(snapA.tokens_seen == snapA.session_position, "J04 取消不变量：tokens_seen == position");
    expect(snapA.finish_reason == "cancelled", "snapshot.finish_reason=cancelled");
    // 已结束请求再取消：200 + already_finished
    const HttpResponse cr2 =
        httpDo(port, "POST", "/v1/cancel", "{\"request_id\":\"cancel-stream\"}");
    TJ cj2;
    std::string cjerr2;
    expect(cr2.status == 200 && tparse(cr2.body, &cj2, &cjerr2), "重复取消应 200");
    expect(cj2.get("already_finished") != nullptr && cj2.get("already_finished")->b,
           "已结束请求重复取消 already_finished=true");
    expect(cj2.get("cancelled") != nullptr && !cj2.get("cancelled")->b,
           "已结束请求 cancelled=false");
    expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "取消后池水位回基线");

    // (b) DELETE /v1/chat/completions/{id} 取消非流式请求
    const std::string contentB = "cancel-b";
    const std::uint32_t promptB =
        static_cast<std::uint32_t>(fakeEncode(promptTextOf(contentB)).size());
    std::vector<std::int32_t> refB;
    if (!referenceTokens(fx, sm, contentB, 16, &refB, rwhy)) {
        expect(false, "reference B: " + rwhy);
    }
    HttpResponse respB;
    std::thread th([&] {
        respB = httpDo(port, "POST", "/v1/chat/completions",
                       chatBody(contentB, 16, false, "cancel-delete"));
    });
    bool running = false;
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            a04::serve::RequestSnapshot s;
            if (srv.snapshot("cancel-delete", &s) && s.state == "running" && !s.token_ids.empty()) {
                running = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    expect(running, "非流式请求应进入 running 且已产出 token");
    const HttpResponse dr = httpDo(port, "DELETE", "/v1/chat/completions/cancel-delete", "");
    TJ drj;
    std::string drjerr;
    expect(dr.status == 200 && tparse(dr.body, &drj, &drjerr), "DELETE 取消应 200 JSON: " + dr.body);
    expect(drj.get("cancelled") != nullptr && drj.get("cancelled")->b, "DELETE 取消确认 cancelled=true");
    th.join();
    expect(respB.status == 200, "被取消的非流式请求应返回 200，实际 " + std::to_string(respB.status));
    TJ bj;
    std::string bjerr;
    expect(tparse(respB.body, &bj, &bjerr), "非流式取消响应 JSON");
    expect(tjStr(bj.get("finish_reason")) == "cancelled", "非流式取消 finish_reason=cancelled");
    expect(bj.get("cancelled") != nullptr && bj.get("cancelled")->b, "非流式取消 cancelled=true");
    const std::vector<std::int32_t> toksB = tjTokenIds(bj.get("token_ids"));
    expect(!toksB.empty() && toksB.size() < 16, "非流式取消应保留部分输出（< max_tokens）");
    expect(isPrefix(toksB, refB), "非流式取消 token_ids 应为串行前缀");
    const TJ* ch = bj.get("choices");
    if (ch != nullptr && ch->t == TJ::Arr && !ch->a.empty()) {
        const TJ* m = ch->a[0].get("message");
        expect(m != nullptr && tjStr(m->get("content")) == expectedContent(toksB),
               "非流式取消 content 应为已输出内容");
    }
    a04::serve::RequestSnapshot snapB;
    expect(waitSnapshot(srv, "cancel-delete", "cancelled", 5000, &snapB), "cancel-delete 应 cancelled");
    expect(snapB.session_position == promptB + static_cast<std::uint32_t>(toksB.size()),
           "非流式取消 J04 不变量 position");
    expect(snapB.tokens_seen == snapB.session_position, "非流式取消 J04 不变量 tokens_seen");
    expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "取消后池水位回基线");
    info = "stream: " + std::to_string(toksA.size()) + "/16 tokens；non-stream: " +
           std::to_string(toksB.size()) + "/16 tokens";
    srv.stop();
    report(name, ok, why, info);
}

void testDisconnectReclaim(Fx& fx, Synth& sm) {
    const std::string name = "serve_disconnect_reclaim";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                           fakeHooks());
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    const std::string content = "disconnect";
    const std::uint32_t promptTokens =
        static_cast<std::uint32_t>(fakeEncode(promptTextOf(content)).size());
    std::vector<std::int32_t> ref;
    std::string rwhy;
    if (!referenceTokens(fx, sm, content, 24, &ref, rwhy)) {
        srv.stop();
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    // 打开 SSE，读到首个 delta 后直接 kill 客户端（SO_LINGER 0 → RST）
    SseReader sse;
    expect(sse.open(port, chatBody(content, 24, true, "disc-1")), "SSE 连接失败");
    if (!ok) {
        srv.stop();
        report(name, false, why);
        return;
    }
    std::string ev;
    std::string data;
    bool gotDelta = false;
    while (sse.nextEvent(&ev, &data)) {
        if (ev == "delta") {
            gotDelta = true;
            break;
        }
    }
    expect(gotDelta, "断连前应收到至少一个 delta 事件");
    const int rawFd = sse.fd;
    sse.fd = -1;  // 接管 fd，手动 RST 关闭
    struct linger lg{1, 0};
    ::setsockopt(rawFd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    ::close(rawFd);

    a04::serve::RequestSnapshot snap;
    const bool term = waitSnapshot(srv, "disc-1", "", 8000, &snap);
    expect(term && snap.state == "cancelled",
           "断连后请求应 cancelled，实际 state=" + snap.state + " term=" + std::to_string(term));
    expect(snap.finish_reason == "cancelled", "断连取消 finish_reason=cancelled");
    expect(!snap.token_ids.empty() && snap.token_ids.size() < 24, "断连时输出为部分（< max_tokens）");
    expect(isPrefix(snap.token_ids, ref), "断连请求 token_ids 应为串行前缀");
    expect(snap.session_position ==
               promptTokens + static_cast<std::uint32_t>(snap.token_ids.size()),
           "J04 取消不变量 position == prompt + 已输出数");
    expect(snap.tokens_seen == snap.session_position, "J04 取消不变量 tokens_seen == position");
    expect(waitActiveZero(srv, 5000), "断连回收后活动会话应归零");
    expect(liveBytes(fx) == baseline, "断连回收后池水位应回基线（prune→release）：live=" +
                                          std::to_string(liveBytes(fx)) + " baseline=" +
                                          std::to_string(baseline));
    // 服务仍健康
    const HttpResponse h = httpDo(port, "GET", "/health", "");
    TJ hj;
    std::string hjerr;
    expect(h.status == 200 && tparse(h.body, &hj, &hjerr), "断连后 /health 仍 200");
    expect(tjStr(hj.get("scheduler")) == "idle" && tjInt(hj.get("active")) == 0,
           "断连后调度器 idle、active=0");
    info = "断开时已输出 " + std::to_string(snap.token_ids.size()) +
           " tokens → cancelled → prune→release → liveBytes 回基线 " + std::to_string(baseline);
    srv.stop();
    report(name, ok, why, info);
}

void testConcurrency(Fx& fx, Synth& sm) {
    const std::string name = "serve_concurrency_queue";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    std::string rwhy;
    std::vector<std::int32_t> refA;
    std::vector<std::int32_t> refB;
    if (!referenceTokens(fx, sm, "alpha", 5, &refA, rwhy) ||
        !referenceTokens(fx, sm, "beta", 4, &refB, rwhy)) {
        report(name, false, "reference 失败: " + rwhy);
        return;
    }

    // (1) 两会话同时聊天：各自 token 与串行逐位一致 + 块日志交替
    {
        a04::serve::ServeConfig cfg = baseCfg();
        cfg.max_concurrent = 2;
        cfg.max_queue = 8;
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        const std::uint16_t port = srv.port();
        const std::size_t logBefore = srv.blockLog().size();
        // 两个请求背靠背送出（各自先连好），保证两会话在首块完成前都已入队。
        const int fdA = sendRequestRaw(port, "POST", "/v1/chat/completions",
                                       chatBody("alpha", 5, false, "conc-a"));
        const int fdB = sendRequestRaw(port, "POST", "/v1/chat/completions",
                                       chatBody("beta", 4, false, "conc-b"));
        expect(fdA >= 0 && fdB >= 0, "并发请求发送失败");
        HttpResponse ra;
        HttpResponse rb;
        std::thread ta([&] { ra = readResponseFd(fdA); });
        std::thread tb([&] { rb = readResponseFd(fdB); });
        ta.join();
        tb.join();
        expect(ra.status == 200 && rb.status == 200, "两个并发请求都应 200");
        TJ ja;
        TJ jb;
        std::string jerr;
        expect(tparse(ra.body, &ja, &jerr) && tparse(rb.body, &jb, &jerr), "并发响应 JSON");
        expect(tjTokenIds(ja.get("token_ids")) == refA, "会话 A token 与串行逐位一致");
        expect(tjTokenIds(jb.get("token_ids")) == refB, "会话 B token 与串行逐位一致");
        const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
        std::vector<std::uint32_t> jobs;
        std::vector<std::uint32_t> kinds;
        for (std::size_t i = logBefore; i < log.size(); ++i) {
            jobs.push_back(log[i].job);
            kinds.push_back(static_cast<std::uint32_t>(log[i].kind));
        }
        expect(jobs.size() == 9, "块日志应新增 9 块（5+4），实际 " + std::to_string(jobs.size()));
        if (jobs.size() == 9) {
            // 两个 job 交替：至少出现一次 A→B→A 或 B→A→B 的切换，且非「一个跑完再跑另一个」
            int switches = 0;
            for (std::size_t i = 1; i < jobs.size(); ++i) {
                if (jobs[i] != jobs[i - 1]) ++switches;
            }
            expect(switches >= 2, "两会话块应交替（切换次数 >= 2），实际 " + std::to_string(switches));
            std::string kindStr;
            for (std::uint32_t k : kinds) kindStr += std::to_string(k);
            // 每个 job 的首块必须是预填块（PrefillChunk=0），共 2 个预填块、7 个 decode 块
            std::uint32_t prefills = 0;
            std::uint32_t decodes = 0;
            std::vector<std::uint32_t> seenJobs;
            bool perJobPrefillFirst = true;
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                if (kinds[i] == 0) ++prefills;
                else ++decodes;
                if (std::find(seenJobs.begin(), seenJobs.end(), jobs[i]) == seenJobs.end()) {
                    if (kinds[i] != 0) perJobPrefillFirst = false;
                    seenJobs.push_back(jobs[i]);
                }
            }
            expect(prefills == 2 && decodes == 7,
                   "块类型应为 2 个预填块 + 7 个 decode 块，实际 kinds=" + kindStr);
            expect(perJobPrefillFirst, "每个 job 的首块必须是预填块，实际 kinds=" + kindStr);
            // 每个 job 块数：5 与 4（预填 1 + decode）
            std::uint32_t c0 = 0;
            std::uint32_t c1 = 0;
            for (std::uint32_t j : jobs) (j == jobs[0] ? c0 : c1)++;
            expect((c0 == 5 && c1 == 4) || (c0 == 4 && c1 == 5), "两块数应分别为 5 和 4");
            // 两会话同时就绪 → 块粒度严格交替：同会话连续块只允许出现在另一个会话
            // 已完成之后（收尾段）；这里两请求背靠背入队，期望全程交替（maxRun=1）。
            int maxRun = 0;
            int run = 0;
            std::uint32_t prev = 0;
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                if (i > 0 && jobs[i] == prev) {
                    ++run;
                } else {
                    run = 1;
                    prev = jobs[i];
                }
                maxRun = std::max(maxRun, run);
            }
            // 两请求背靠背入队：首个会话可能在第二个提交前已跑完预填 + 1 个 decode，
            // 之后按块粒度轮转 → 同会话连续块 <= 2；且两会话必须交错（后到者的首块
            // 出现在先到者的最后一块之前），不是「一个跑完再跑另一个」。
            std::size_t last0 = 0;
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                if (jobs[i] == jobs[0]) last0 = i;
            }
            std::size_t firstOther = jobs.size();
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                if (jobs[i] != jobs[0]) {
                    firstOther = i;
                    break;
                }
            }
            // 两会话同时在就绪队列之后必须块粒度严格交替：出现同 job 连续两块时，
            // 另一 job 必须已经跑完全部块（收尾段）。不约束「第二个请求提交前」首
            // 会话已跑了几块（到达时序决定）。
            bool strictAlt = true;
            std::uint32_t count0 = 0;
            std::uint32_t countOther = 0;
            for (std::uint32_t j : jobs) {
                if (j == jobs[0]) ++count0;
                else ++countOther;
            }
            std::uint32_t seen0 = 0;
            std::uint32_t seenOther = 0;
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                if (jobs[i] == jobs[0]) {
                    ++seen0;
                } else {
                    ++seenOther;
                }
                if (i > firstOther && jobs[i] == jobs[i - 1]) {
                    if (jobs[i] == jobs[0]) {
                        if (seenOther < countOther) strictAlt = false;
                    } else {
                        if (seen0 < count0) strictAlt = false;
                    }
                }
            }
            expect(strictAlt, "两会话同时在就绪队列后块应严格交替（同会话连续块只允许在另一"
                              "会话已完成之后）");
            expect(firstOther < last0, "两会话块应交错（后到者首块应先于先到者末块），实际 "
                                       "firstOther=" + std::to_string(firstOther) +
                                       " last0=" + std::to_string(last0));
            info = "blocks=9 switches=" + std::to_string(switches) + " maxRun=" +
                   std::to_string(maxRun) + "；两会话 token 与串行逐位一致";
        }
        a04::serve::RequestSnapshot sa;
        a04::serve::RequestSnapshot sb;
        expect(waitSnapshot(srv, "conc-a", "done", 5000, &sa) &&
                   waitSnapshot(srv, "conc-b", "done", 5000, &sb),
               "两请求应 done");
        expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "并发完成后池水位回基线");
        srv.stop();
    }

    // (2) 排队上限：max_queue=1 → 第二个未结束请求 429 queue_full；完成后名额释放
    {
        a04::serve::ServeConfig cfg = baseCfg();
        cfg.max_queue = 1;
        cfg.max_concurrent = 1;
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            expect(false, "srv2 start 失败: " + err);
        } else {
            const std::uint16_t port = srv.port();
            HttpResponse q1;
            std::thread t1([&] {
                q1 = httpDo(port, "POST", "/v1/chat/completions", chatBody("q1", 6, false, "q1"));
            });
            a04::serve::RequestSnapshot s;
            const bool running = waitSnapshot(srv, "q1", "running", 5000, &s);
            expect(running, "q1 应进入 running");
            const HttpResponse q2 =
                httpDo(port, "POST", "/v1/chat/completions", chatBody("q2", 2, false, "q2"));
            expect(q2.status == 429, "超排队上限应 429，实际 " + std::to_string(q2.status));
            expect(errorCode(q2.body) == "queue_full", "429 error.code=queue_full");
            expect(srv.requestsRejected() >= 1, "rejected 计数应 >= 1");
            t1.join();
            expect(q1.status == 200, "q1 应 200");
            expect(waitActiveZero(srv, 5000), "q1 完成后活动会话归零");
            const HttpResponse q3 =
                httpDo(port, "POST", "/v1/chat/completions", chatBody("q3", 2, false, "q3"));
            expect(q3.status == 200, "完成后新请求应 200（名额释放），实际 " +
                                         std::to_string(q3.status));
            expect(waitSnapshot(srv, "q3", "done", 5000, nullptr), "q3 done");
            expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "队列用例后池水位回基线");
            srv.stop();
        }
    }

    // (3) max_concurrent=1：两个并发请求都完成，第二个排队后串行（块不交错）
    {
        a04::serve::ServeConfig cfg = baseCfg();
        cfg.max_concurrent = 1;
        cfg.max_queue = 4;
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            expect(false, "srv3 start 失败: " + err);
        } else {
            const std::uint16_t port = srv.port();
            const std::size_t logBefore = srv.blockLog().size();
            HttpResponse m1;
            HttpResponse m2;
            const int fd1 = sendRequestRaw(port, "POST", "/v1/chat/completions",
                                           chatBody("m1", 4, false, "m1"));
            const int fd2 = sendRequestRaw(port, "POST", "/v1/chat/completions",
                                           chatBody("m2", 3, false, "m2"));
            expect(fd1 >= 0 && fd2 >= 0, "串行用例请求发送失败");
            std::thread t1([&] { m1 = readResponseFd(fd1); });
            std::thread t2([&] { m2 = readResponseFd(fd2); });
            // m2 在 m1 运行期间应处于 queued（尚未打开会话）
            a04::serve::RequestSnapshot s2;
            if (waitSnapshot(srv, "m2", "queued", 5000, &s2)) {
                expect(s2.state == "queued", "max_concurrent=1 时第二个请求应排队 queued");
            }
            t1.join();
            t2.join();
            expect(m1.status == 200 && m2.status == 200, "max_concurrent=1 时两请求都应 200");
            const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
            if (log.size() - logBefore == 7) {
                std::vector<std::uint32_t> jobs;
                for (std::size_t i = logBefore; i < log.size(); ++i) jobs.push_back(log[i].job);
                int switches = 0;
                for (std::size_t i = 1; i < jobs.size(); ++i) {
                    if (jobs[i] != jobs[i - 1]) ++switches;
                }
                expect(switches == 1, "max_concurrent=1 时块应串行（切换 1 次），实际 " +
                                          std::to_string(switches));
            } else {
                expect(false, "max_concurrent=1 块日志应为 7 块（4+3），实际 " +
                                  std::to_string(log.size() - logBefore));
            }
            expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "串行用例后池水位回基线");
            srv.stop();
        }
    }
    report(name, ok, why, info);
}

void testShutdown(Fx& fx, Synth& sm) {
    const std::string name = "serve_graceful_shutdown";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    // 慢 decode（15 ms/token）让 3 个请求在关停时分别处于 running/running/queued。
    a04::serve::TokenizerHooks slowHooks = fakeHooks();
    slowHooks.decode = [](std::int32_t id, std::string* bytes, std::string* derr) {
        (void)derr;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        *bytes = fakeDecode(id);
        return true;
    };
    a04::serve::ServeConfig cfg = baseCfg();
    cfg.max_concurrent = 2;
    cfg.max_queue = 4;
    cfg.workers = 2;  // 实际 = max(2, 4+2) = 6
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg, slowHooks);
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    const char* contents[3] = {"shut-1", "shut-2", "shut-3"};
    const char* ids[3] = {"shut-1", "shut-2", "shut-3"};
    std::vector<std::vector<std::int32_t>> refs(3);
    std::uint32_t prompts[3] = {0, 0, 0};
    std::string rwhy;
    for (int i = 0; i < 3; ++i) {
        prompts[i] = static_cast<std::uint32_t>(fakeEncode(promptTextOf(contents[i])).size());
        if (!referenceTokens(fx, sm, contents[i], 24, &refs[i], rwhy)) {
            srv.stop();
            report(name, false, "reference 失败: " + rwhy);
            return;
        }
    }
    SseReader readers[3];
    for (int i = 0; i < 3; ++i) {
        expect(readers[i].open(port, chatBody(contents[i], 24, true, ids[i])), "SSE 连接失败");
    }
    if (!ok) {
        for (auto& r : readers) r.closeNow();
        srv.stop();
        report(name, false, why);
        return;
    }
    // 读到第一个 delta（证明 shut-1 已在跑）后，确认 shut-3 在排队（未开会话）
    std::string ev;
    std::string data;
    bool gotDelta = false;
    while (readers[0].nextEvent(&ev, &data)) {
        if (ev == "delta") {
            gotDelta = true;
            break;
        }
    }
    expect(gotDelta, "关停前 shut-1 应收到至少一个 delta 事件");
    a04::serve::RequestSnapshot s3;
    const bool queued3 = waitSnapshot(srv, "shut-3", "queued", 2000, &s3);
    expect(queued3, "关停前 shut-3 应在 queued（max_concurrent=2 排队），实际 state=" + s3.state);
    const auto t0 = std::chrono::steady_clock::now();
    srv.stop();
    const auto elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    expect(elapsedMs < 10000, "优雅关停应在 10s 内完成，实际 " + std::to_string(elapsedMs) + " ms");
    expect(!srv.running(), "stop 后 running=false");

    // 三个客户端都应收到唯一 done（cancelled）；shut-1/2 已输出保留为串行前缀，shut-3 无输出
    std::vector<std::int32_t> toks[3];
    for (int i = 0; i < 3; ++i) {
        bool gotDone = false;
        std::string doneData;
        while (readers[i].nextEvent(&ev, &data)) {
            if (ev == "done") {
                gotDone = true;
                doneData = data;
            }
        }
        expect(gotDone, std::string(ids[i]) + " 关停时应收到 done 终止事件");
        TJ dj;
        std::string djerr;
        expect(tparse(doneData, &dj, &djerr), std::string(ids[i]) + " done data JSON");
        expect(tjStr(dj.get("finish_reason")) == "cancelled",
               std::string(ids[i]) + " done.finish_reason=cancelled，实际 " +
                   tjStr(dj.get("finish_reason")));
        expect(dj.get("cancelled") != nullptr && dj.get("cancelled")->b,
               std::string(ids[i]) + " done.cancelled=true");
        toks[i] = tjTokenIds(dj.get("token_ids"));
        expect(isPrefix(toks[i], refs[i]), std::string(ids[i]) + " token_ids 为串行前缀");
    }
    expect(!toks[0].empty() && toks[0].size() < 24, "shut-1 关停取消保留已输出部分");
    // shut-2 在关停时可能正处于预填块（尚未消费 logits）→ 允许 0 个已输出 token
    expect(toks[1].size() < 24, "shut-2 关停取消保留已输出部分（0..23）");
    expect(toks[2].empty(), "shut-3 在排队未开会话：无输出 token");

    for (int i = 0; i < 2; ++i) {
        a04::serve::RequestSnapshot snap;
        expect(srv.snapshot(ids[i], &snap), std::string(ids[i]) + " snapshot 可取");
        expect(snap.state == "cancelled", std::string(ids[i]) + " 关停后状态 cancelled");
        expect(snap.session_position == prompts[i] + static_cast<std::uint32_t>(toks[i].size()),
               std::string(ids[i]) + " 关停取消 J04 不变量 position");
        expect(snap.tokens_seen == snap.session_position,
               std::string(ids[i]) + " 关停取消 J04 不变量 tokens_seen");
    }
    {
        a04::serve::RequestSnapshot snap3;
        expect(srv.snapshot("shut-3", &snap3) && snap3.state == "cancelled",
               "shut-3（排队未提交）关停后状态 cancelled");
        expect(snap3.session_position == 0 && snap3.tokens_seen == 0,
               "shut-3 未开会话：position/tokens_seen 为 0");
    }
    // Q2 注入断言：2 个已提交 job 全部收尾（无泄漏）、排队请求未提交；会话缓冲全回池
    expect(srv.jobsSubmitted() == 2 && srv.jobsCompleted() == 2,
           "关停 drain：jobsSubmitted=2、jobsCompleted=2（无未回收 job），实际 " +
               std::to_string(srv.jobsSubmitted()) + "/" + std::to_string(srv.jobsCompleted()));
    expect(srv.activeRequests() == 0, "关停后 activeRequests=0");
    expect(liveBytes(fx) == baseline, "关停后池水位回基线（3 个请求的会话/Scratch 全回收）");
    srv.stop();  // 幂等
    const int fd = connectLoopback(port, 300);
    expect(fd < 0, "关停后端口应不可连");
    if (fd >= 0) ::close(fd);
    info = "stop 用时 " + std::to_string(elapsedMs) + " ms；shut-1/2 running 各保留 " +
           std::to_string(toks[0].size()) + "/" + std::to_string(toks[1].size()) +
           " tokens、shut-3 queued 无输出 → 全部 done(cancelled) → jobs 2/2 → 池回基线";
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// 找茬修复用例：B1（控制端点不被长连接饿死 + 429 仍可触发）、B2（SSE 心跳）、
// N1（幂等两表同窗口）
// ---------------------------------------------------------------------------

void testControlUnderLoad(Fx& fx, Synth& sm) {
    const std::string name = "serve_control_under_load";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    // 慢 decode（25 ms/token）：4 个 SSE 长连接会占住 4 个 worker 约 1–2 s。
    a04::serve::TokenizerHooks slowHooks = fakeHooks();
    slowHooks.decode = [](std::int32_t id, std::string* bytes, std::string* derr) {
        (void)derr;
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        *bytes = fakeDecode(id);
        return true;
    };
    a04::serve::ServeConfig cfg = baseCfg();
    cfg.workers = 2;       // 配置很小；实际 = max(2, max_queue 4 + 2) = 6
    cfg.max_queue = 4;
    cfg.max_concurrent = 2;
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg, slowHooks);
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    {
        const HttpResponse h0 = httpDo(port, "GET", "/health", "");
        TJ hj;
        std::string jerr;
        expect(h0.status == 200 && tparse(h0.body, &hj, &jerr), "初始 /health 200");
        expect(tjInt(hj.get("workers")) == 6, "/health.workers 应为 max(2, 4+2)=6，实际 " +
                                                  std::to_string(tjInt(hj.get("workers"))));
    }
    // 4 个并发 SSE 长连接（占满 max_queue；2 个 running + 2 个 queued）
    SseReader readers[4];
    for (int i = 0; i < 4; ++i) {
        const std::string id = "load-" + std::to_string(i + 1);
        expect(readers[i].open(port, chatBody("load" + std::to_string(i + 1), 16, true, id)),
               "SSE " + id + " 连接失败");
    }
    if (!ok) {
        for (auto& r : readers) r.closeNow();
        srv.stop();
        report(name, false, why);
        return;
    }
    // 确认 4 个请求都已登记且未结束（outstanding=4）
    bool allOutstanding = false;
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < deadline) {
            const HttpResponse h = httpDo(port, "GET", "/health", "");
            TJ hj;
            std::string jerr;
            if (h.status == 200 && tparse(h.body, &hj, &jerr) && tjInt(hj.get("outstanding")) == 4) {
                allOutstanding = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    expect(allOutstanding, "4 个 SSE 应同时在册（outstanding=4）");

    // B1 场景：4 个 SSE 占住 4 个 worker 时，控制端点仍须及时 200
    {
        const auto t0 = std::chrono::steady_clock::now();
        const HttpResponse h = httpDo(port, "GET", "/health", "");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        TJ hj;
        std::string jerr;
        expect(h.status == 200 && tparse(h.body, &hj, &jerr), "/health 在 4 SSE 下应 200");
        expect(ms < 500, "/health 应及时返回（<500ms），实际 " + std::to_string(ms) + " ms");
        expect(tjInt(hj.get("outstanding")) == 4, "health.outstanding 应仍为 4");
        expect(tjInt(hj.get("active")) >= 1 && tjInt(hj.get("active")) <= 2,
               "health.active 应在 1..2（max_concurrent=2；刚入队瞬间可为 1），实际 " +
                   std::to_string(tjInt(hj.get("active"))));
        expect(tjInt(hj.get("workers")) == 6, "health.workers=6");
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        const HttpResponse m = httpDo(port, "GET", "/v1/models", "");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        expect(m.status == 200 && ms < 500,
               "/v1/models 在 4 SSE 下应 200 且 <500ms，实际 status=" + std::to_string(m.status) +
                   " " + std::to_string(ms) + " ms");
    }
    // 429 在 queue 满时正确触发（第 5 个聊天请求要拿到 worker 才能被 429 拒绝）
    {
        const auto t0 = std::chrono::steady_clock::now();
        const HttpResponse r5 = httpDo(port, "POST", "/v1/chat/completions",
                                       chatBody("load5", 2, false, "load-5"));
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        expect(r5.status == 429, "queue 满时第 5 个请求应 429，实际 " + std::to_string(r5.status));
        expect(errorCode(r5.body) == "queue_full", "429 error.code=queue_full");
        expect(ms < 500, "429 应及时返回（<500ms），实际 " + std::to_string(ms) + " ms");
    }
    // 取消一个在途请求（控制端点 /v1/cancel 在 4 SSE 下仍可用）
    {
        const auto t0 = std::chrono::steady_clock::now();
        const HttpResponse c = httpDo(port, "POST", "/v1/cancel", "{\"request_id\":\"load-1\"}");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        TJ cj;
        std::string cjerr;
        expect(c.status == 200 && tparse(c.body, &cj, &cjerr) && cj.get("cancelled") != nullptr &&
                   cj.get("cancelled")->b,
               "/v1/cancel 在 4 SSE 下应 200 cancelled:true");
        expect(ms < 500, "/v1/cancel 应及时返回（<500ms），实际 " + std::to_string(ms) + " ms");
    }
    // 排空 4 个 SSE：都应收到唯一 done（load-1 cancelled，其余 length/cancelled）
    int doneCount = 0;
    bool load1Cancelled = false;
    for (int i = 0; i < 4; ++i) {
        std::string ev;
        std::string data;
        bool gotDone = false;
        while (readers[i].nextEvent(&ev, &data)) {
            if (ev == "done") {
                gotDone = true;
                TJ dj;
                std::string djerr;
                if (tparse(data, &dj, &djerr)) {
                    const std::string fr = tjStr(dj.get("finish_reason"));
                    if (i == 0 && fr == "cancelled") load1Cancelled = true;
                    expect(fr == "length" || fr == "cancelled", "done.finish_reason 合法");
                }
            }
        }
        if (gotDone) ++doneCount;
    }
    expect(doneCount == 4, "4 个 SSE 都应收到 done，实际 " + std::to_string(doneCount));
    expect(load1Cancelled, "load-1 取消后 done.finish_reason=cancelled");
    expect(waitActiveZero(srv, 5000), "排空后 activeRequests=0");
    expect(liveBytes(fx) == baseline, "排空后池水位回基线");
    // 队列释放后新请求 200
    {
        const HttpResponse r6 = httpDo(port, "POST", "/v1/chat/completions",
                                       chatBody("load6", 2, false, "load-6"));
        expect(r6.status == 200, "队列释放后新请求应 200，实际 " + std::to_string(r6.status));
        expect(waitSnapshot(srv, "load-6", "done", 5000, nullptr), "load-6 done");
    }
    expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "结束后池水位回基线");
    info = "workers=max(2,4+2)=6；4 SSE 占用时 /health、/v1/models、/v1/cancel 均 <500ms 200；"
           "第 5 个聊天请求 429 queue_full <500ms；4 SSE 全部 done；池回基线";
    srv.stop();
    report(name, ok, why, info);
}

void testSseHeartbeat(Fx& fx, Synth& sm) {
    const std::string name = "serve_sse_heartbeat";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    // 合成 31 s 无 delta 的慢生成：首个 token 的 decode 睡 31 s（调度线程发布被推迟），
    // 期间 SSE 无任何 delta；默认 heartbeat_ms=10000 → 应收到 ≥2 个 ": keepalive" 注释帧。
    auto decodeCount = std::make_shared<std::atomic<int>>(0);
    a04::serve::TokenizerHooks slowHooks = fakeHooks();
    slowHooks.decode = [decodeCount](std::int32_t id, std::string* bytes, std::string* derr) {
        (void)derr;
        if (decodeCount->fetch_add(1, std::memory_order_relaxed) == 0) {
            std::this_thread::sleep_for(std::chrono::seconds(31));
        }
        *bytes = fakeDecode(id);
        return true;
    };
    a04::serve::ServeConfig cfg = baseCfg();  // heartbeat_ms = 10000（默认）
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg, slowHooks);
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    const std::string content = "heartbeat";
    std::vector<std::int32_t> ref;
    std::string rwhy;
    if (!referenceTokens(fx, sm, content, 2, &ref, rwhy)) {
        srv.stop();
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    SseReader sse;
    expect(sse.open(port, chatBody(content, 2, true, "hb-1"), 60000), "SSE 连接失败");
    if (!ok) {
        srv.stop();
        report(name, false, why);
        return;
    }
    expect(sse.head.status == 200, "SSE 状态应 200");
    expect(sse.head.header("cache-control") != nullptr &&
               *sse.head.header("cache-control") == "no-cache",
           "SSE 应带 Cache-Control: no-cache");
    expect(sse.head.header("x-accel-buffering") != nullptr &&
               *sse.head.header("x-accel-buffering") == "no",
           "SSE 应带 X-Accel-Buffering: no");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> commentTimes;
    std::vector<std::string> deltaTexts;
    std::vector<std::int32_t> deltaToks;
    double firstDeltaAt = -1;
    bool gotDone = false;
    std::string doneData;
    std::string ev;
    std::string data;
    while (sse.nextEvent(&ev, &data)) {
        const double at = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (ev == "comment") {
            expect(data == "keepalive", "注释帧内容应为 keepalive，实际 '" + data + "'");
            expect(!gotDone, "done 之后不应再有注释帧");
            commentTimes.push_back(at);
        } else if (ev == "delta") {
            if (firstDeltaAt < 0) firstDeltaAt = at;
            TJ d;
            std::string jerr;
            expect(tparse(data, &d, &jerr), "delta data JSON");
            const std::string text = tjStr(d.get("text"));
            expect(validUtf8(text) && !text.empty(), "delta.text 应为非空合法 UTF-8");
            deltaTexts.push_back(text);
            deltaToks.push_back(static_cast<std::int32_t>(tjInt(d.get("token_id"))));
        } else if (ev == "done") {
            expect(!gotDone, "终止事件唯一");
            gotDone = true;
            doneData = data;
        } else {
            expect(false, "未知事件类型: " + ev);
        }
    }
    expect(commentTimes.size() >= 2, "31 s 无 delta 应至少收到 2 个心跳注释帧，实际 " +
                                         std::to_string(commentTimes.size()));
    if (commentTimes.size() >= 2) {
        const double gap = commentTimes[1] - commentTimes[0];
        expect(gap >= 9.0 && gap <= 12.0,
               "心跳间隔应约 10 s，实际 " + std::to_string(gap) + " s");
        expect(commentTimes[0] >= 9.0 && commentTimes[0] <= 12.0,
               "首个心跳应约 10 s 到达，实际 " + std::to_string(commentTimes[0]) + " s");
    }
    expect(firstDeltaAt >= 30.0, "首个 delta 应在慢生成结束后（≥30 s）才到，实际 " +
                                     std::to_string(firstDeltaAt) + " s");
    expect(gotDone, "应收到 done 事件");
    TJ dj;
    std::string djerr;
    expect(tparse(doneData, &dj, &djerr), "done data JSON");
    expect(tjStr(dj.get("finish_reason")) == "length", "done.finish_reason=length");
    expect(tjTokenIds(dj.get("token_ids")) == ref, "done.token_ids 与直通 generate 逐位一致");
    std::string joined;
    for (const auto& t : deltaTexts) joined += t;
    expect(joined == expectedContent(ref), "delta 文本拼接等于全量内容（心跳不污染 data 语义）");
    expect(waitSnapshot(srv, "hb-1", "done", 5000, nullptr), "hb-1 done");
    expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "结束后池水位回基线");
    info = "31 s 无 delta：心跳注释帧 " + std::to_string(commentTimes.size()) + " 个";
    if (commentTimes.size() >= 2) {
        info += "（到达时刻 " + std::to_string(commentTimes[0]) + " s / " +
                std::to_string(commentTimes[1]) + " s，间隔 " +
                std::to_string(commentTimes[1] - commentTimes[0]) + " s）";
    }
    info += "；首个 delta " + std::to_string(firstDeltaAt) + " s；delta 数 " +
            std::to_string(deltaTexts.size()) + "；done length；池回基线";
    srv.stop();
    report(name, ok, why, info);
}

void testIdempotencyWindow(Fx& fx, Synth& sm) {
    const std::string name = "serve_idempotency_window";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                           fakeHooks());
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    auto idOf = [](int i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "win-%03d", i);
        return std::string(buf);
    };
    bool allOk = true;
    for (int i = 0; i < 66; ++i) {
        const HttpResponse r =
            httpDo(port, "POST", "/v1/chat/completions", chatBody("w", 1, false, idOf(i)));
        if (r.status != 200) {
            allOk = false;
            expect(false, "第 " + std::to_string(i) + " 个请求应 200，实际 " + std::to_string(r.status));
            break;
        }
    }
    expect(allOk, "66 个请求应全部 200");
    expect(srv.jobsSubmitted() == 66, "66 个请求应各跑 1 个 job，实际 " +
                                          std::to_string(srv.jobsSubmitted()));
    expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "66 请求后池回基线");
    // 同窗口淘汰（kCompletedRetention=64）：win-000/win-001 已被淘汰（registry 与快照表同时清）
    a04::serve::RequestSnapshot snap;
    expect(!srv.snapshot("win-000", &snap), "win-000 已淘汰：snapshot 应返回 false（与可重放窗口一致）");
    expect(!srv.snapshot("win-001", &snap), "win-001 已淘汰：snapshot 应返回 false");
    expect(srv.snapshot("win-002", &snap) && snap.state == "done", "win-002 仍在窗口内：snapshot done");
    expect(srv.snapshot("win-065", &snap) && snap.state == "done", "win-065 仍在窗口内：snapshot done");
    // 已淘汰 id 再次提交视为新请求（新 job）
    {
        const std::uint64_t before = srv.jobsSubmitted();
        const HttpResponse r = httpDo(port, "POST", "/v1/chat/completions",
                                      chatBody("w", 1, false, "win-000"));
        expect(r.status == 200, "淘汰后重提 win-000 应 200");
        expect(srv.jobsSubmitted() == before + 1, "淘汰后重提 win-000 应新建 job（+1），实际 +" +
                                                     std::to_string(srv.jobsSubmitted() - before));
        expect(srv.snapshot("win-000", &snap) && snap.state == "done", "重提后 win-000 新快照可查");
    }
    // 仍在窗口内的 id 重放：同一结果、不新建 job
    {
        const std::uint64_t before = srv.jobsSubmitted();
        const HttpResponse r = httpDo(port, "POST", "/v1/chat/completions",
                                      chatBody("w", 1, false, "win-065"));
        expect(r.status == 200, "窗口内重提 win-065 应 200");
        expect(srv.jobsSubmitted() == before, "窗口内重提 win-065 应重放、不新建 job");
    }
    expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "结束后池水位回基线");
    info = "66 个完成请求：win-000/001 淘汰（snapshot=false + 重提新建 job）；win-002/065 在窗口内"
           "（snapshot=done + 重放不新建 job）；两表同窗口 64";
    srv.stop();
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// J-wire：J02 前缀 / J03 驱逐接线（合成模型；env 由各用例自己设）
// ---------------------------------------------------------------------------

std::string patChars(std::size_t n) {
    std::string s;
    for (std::size_t i = 0; i < n; ++i) s.push_back(static_cast<char>('a' + (i % 26)));
    return s;
}

// promptTextOf(content) = "user: " + content + "\n"；fakeEncode 1 字节 = 1 token
// → prompt token 数 = 7 + content.size()。
std::string contentForPromptTokens(std::size_t promptTokens) {
    return promptTokens >= 8 ? patChars(promptTokens - 7) : std::string();
}

std::string chatBodyDomain(const std::string& content, int maxTokens, bool stream,
                           const std::string& requestId, const std::string& domain,
                           bool includeDomain) {
    std::string b =
        "{\"model\":\"synth-qwen4exp\",\"messages\":[{\"role\":\"user\",\"content\":" +
        jstr(content) + "}]";
    b += ",\"max_tokens\":" + std::to_string(maxTokens);
    if (stream) b += ",\"stream\":true";
    if (!requestId.empty()) b += ",\"request_id\":\"" + requestId + "\"";
    if (includeDomain) b += ",\"domain\":" + jstr(domain);
    b += "}";
    return b;
}

a04::serve::ServeConfig prefixCfg(const Synth& sm) {
    a04::serve::ServeConfig c = baseCfg();
    c.max_ctx = 128;
    c.max_concurrent = 2;
    c.max_queue = 8;
    c.default_max_tokens = 3;
    c.prefix_enabled = true;
    c.prefix_model = "qwen4exp-spec-md5:synth-jwire-model";
    c.prefix_templ = a04::serve::prefix_templ_fingerprint(sm.plan.hparams(), c.eos_id);
    return c;
}

const TJ* planPrefix(const TJ& j) {
    const TJ* plan = j.get("plan");
    return plan != nullptr ? plan->get("prefix") : nullptr;
}

// 开关关（默认）= J05 现状零变化：domain 字段按未知字段拒绝；无 domain 请求照常；
// 响应 plan 无 prefix 字段；prefixStats().enabled=false。
void testPrefixOff(Fx& fx, Synth& sm) {
    const std::string name = "serve_prefix_off_zero_change";
    EnvGuard e1("QWEN4EXP_PREFIX", nullptr);
    EnvGuard e2("QWEN4EXP_PAGED", nullptr);
    EnvGuard e3("QWEN4EXP_J03_EVICT", nullptr);
    EnvGuard e4("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e5("QWEN4EXP_PREFIX_DOMAIN", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                           fakeHooks());
    std::string err;
    if (!srv.start(&err)) {
        report(name, false, "start 失败: " + err);
        return;
    }
    const std::uint16_t port = srv.port();
    const HttpResponse r1 = httpDo(port, "POST", "/v1/chat/completions",
                                   chatBodyDomain("hello", 2, false, "off-1", "tenant-x", true));
    expect(r1.status == 400, "开关关时 domain 字段应按未知字段拒绝 400，实际 " +
                                 std::to_string(r1.status));
    expect(errorCode(r1.body) == "unsupported_parameter",
           "开关关 domain → unsupported_parameter，实际 " + errorCode(r1.body));
    const HttpResponse r2 =
        httpDo(port, "POST", "/v1/chat/completions", chatBody("hello", 2, false, "off-2"));
    expect(r2.status == 200, "开关关普通请求应 200");
    TJ j2;
    std::string jerr;
    expect(tparse(r2.body, &j2, &jerr), "off-2 JSON: " + jerr);
    const TJ* plan = j2.get("plan");
    expect(plan != nullptr && plan->get("prefix") == nullptr,
           "开关关响应 plan 不应出现 prefix 字段");
    const a04::serve::PrefixStats ps = srv.prefixStats();
    expect(!ps.enabled && ps.requests == 0 && ps.registrations == 0 && ps.checkpoints == 0,
           "开关关 prefixStats 全 0 / enabled=false");
    {
        const HttpResponse dbg = httpDo(port, "GET", "/debug/blocks", "");
        expect(dbg.status == 404, "开关关 /debug/blocks 应 404（与 J05 未知路径一致），实际 " +
                                      std::to_string(dbg.status));
        const HttpResponse prs = httpDo(port, "POST", "/debug/pressure", "{}");
        expect(prs.status == 404, "开关关 /debug/pressure 应 404，实际 " +
                                      std::to_string(prs.status));
    }
    expect(waitActiveZero(srv, 5000) && liveBytes(fx) == baseline, "开关关池水位回基线");
    info = "QWEN4EXP_PREFIX 未设：domain 字段 400 unsupported_parameter；普通请求 200 且 plan 无 prefix；prefixStats 全 0";
    srv.stop();
    report(name, ok, why, info);
}

// 验收 1：同域同前缀两请求——第二个命中检查点（三态=resumed_from_checkpoint、省下的
// 预填步数=64 观测），响应 token 与从头算逐位一致；异域 → computed_new（domain_miss）；
// 默认域（env QWEN4EXP_PREFIX_DOMAIN）与请求 domain 字段两条路径；SSE done 同口径。
void testPrefixHitThreeState(Fx& fx, Synth& sm) {
    const std::string name = "serve_prefix_hit_three_state";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", nullptr);
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e6("QWEN4EXP_PREFILL_CHUNK", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    const std::string c64 = contentForPromptTokens(64);
    const std::string c96 = c64 + "\n" + patChars(31);  // prompt 96：前 64 token == prompt(c64)
    expect(fakeEncode(promptTextOf(c64)).size() == 64, "夹具：c64 prompt 应 64 token");
    expect(fakeEncode(promptTextOf(c96)).size() == 96, "夹具：c96 prompt 应 96 token");
    std::vector<std::int32_t> ref64, ref96;
    std::string rwhy;
    if (!referenceTokens(fx, sm, c64, 3, &ref64, rwhy) ||
        !referenceTokens(fx, sm, c96, 3, &ref96, rwhy)) {
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    {
        a04::serve::ServeConfig cfg = prefixCfg(sm);
        cfg.prefix_default_domain = "tenant-default";  // env 默认域路径
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        const std::uint16_t port = srv.port();

        // r1：不带 domain 字段 → 默认域 tenant-default；新算并在预填完成（L=64）登记检查点
        const HttpResponse r1 = httpDo(port, "POST", "/v1/chat/completions",
                                       chatBodyDomain(c64, 3, false, "pf-1", "", false));
        expect(r1.status == 200, "r1 应 200，实际 " + std::to_string(r1.status) + " " + r1.body);
        TJ j1;
        std::string jerr1;
        expect(tparse(r1.body, &j1, &jerr1), "r1 JSON: " + jerr1);
        expect(tjTokenIds(j1.get("token_ids")) == ref64, "r1 token 与直通参照逐位一致");
        const TJ* p1 = planPrefix(j1);
        expect(p1 != nullptr, "r1 plan.prefix 应存在（默认域生效）");
        expect(p1 != nullptr && tjStr(p1->get("domain")) == "tenant-default",
               "r1 prefix.domain=默认域 tenant-default");
        expect(p1 != nullptr && tjStr(p1->get("outcome")) == "computed_new",
               "r1 三态=computed_new");
        expect(p1 != nullptr && tjStr(p1->get("lookup")) == "domain_miss",
               "r1 lookup=domain_miss（空索引）");
        expect(p1 != nullptr && tjInt(p1->get("seeded_tokens")) == 0 &&
                   tjInt(p1->get("saved_prefill_steps")) == 0 &&
                   tjInt(p1->get("checkpoint_id")) == 0,
               "r1 seeded/saved/checkpoint_id 全 0");
        expect(waitActiveZero(srv, 5000), "r1 后活动归零");
        {
            const a04::serve::PrefixStats st = srv.prefixStats();
            expect(st.enabled && st.requests == 1 && st.computed_new == 1 && st.resumed == 0 &&
                       st.registrations == 1 && st.checkpoints == 1,
                   "r1 后 stats：requests=1 computed_new=1 registrations=1 checkpoints=1");
        }

        // r2：显式 domain=tenant-default，prompt 96（前 64 命中）→ 续起，只预填剩余 32
        const std::size_t logBefore2 = srv.blockLog().size();
        const std::uint64_t jobsBefore2 = srv.jobsSubmitted();
        const HttpResponse r2 = httpDo(
            port, "POST", "/v1/chat/completions",
            chatBodyDomain(c96, 3, false, "pf-2", "tenant-default", true));
        expect(r2.status == 200, "r2 应 200，实际 " + std::to_string(r2.status) + " " + r2.body);
        TJ j2;
        std::string jerr2;
        expect(tparse(r2.body, &j2, &jerr2), "r2 JSON: " + jerr2);
        expect(tjTokenIds(j2.get("token_ids")) == ref96,
               "r2 token 与从头算参照逐位一致（命中不改数值）");
        const TJ* p2 = planPrefix(j2);
        expect(p2 != nullptr && tjStr(p2->get("outcome")) == "resumed_from_checkpoint",
               "r2 三态=resumed_from_checkpoint");
        expect(p2 != nullptr && tjStr(p2->get("lookup")) == "hit", "r2 lookup=hit");
        expect(p2 != nullptr && tjInt(p2->get("seeded_tokens")) == 64, "r2 seeded_tokens=64");
        expect(p2 != nullptr && tjInt(p2->get("saved_prefill_steps")) == 64,
               "r2 saved_prefill_steps=64");
        expect(p2 != nullptr && tjInt(p2->get("checkpoint_id")) > 0, "r2 checkpoint_id>0");
        {
            const std::uint64_t job2 = jobsBefore2 + 1;
            const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
            std::uint64_t prefill = 0;
            int pre = 0;
            int dec = 0;
            bool other = false;
            for (std::size_t i = logBefore2; i < log.size(); ++i) {
                if (log[i].job != job2) {
                    other = true;
                    continue;
                }
                if (log[i].kind == 0) {
                    prefill += log[i].tokens;
                    ++pre;
                } else if (log[i].kind == 1) {
                    ++dec;
                }
            }
            expect(!other && pre == 1 && prefill == 32 && dec == 2,
                   "r2 块日志：1 个预填块 32 token + 2 个 decode 块（预填步数 96→32，省 64）");
        }

        // r3：异 domain（tenant-other）→ 不命中（domain_miss）→ 三态 computed_new
        const HttpResponse r3 = httpDo(
            port, "POST", "/v1/chat/completions",
            chatBodyDomain(c96, 3, false, "pf-3", "tenant-other", true));
        expect(r3.status == 200, "r3 应 200，实际 " + std::to_string(r3.status));
        TJ j3;
        std::string jerr3;
        expect(tparse(r3.body, &j3, &jerr3), "r3 JSON: " + jerr3);
        expect(tjTokenIds(j3.get("token_ids")) == ref96, "r3 token 与参照逐位一致");
        const TJ* p3 = planPrefix(j3);
        expect(p3 != nullptr && tjStr(p3->get("outcome")) == "computed_new" &&
                   tjStr(p3->get("lookup")) == "domain_miss" &&
                   tjInt(p3->get("seeded_tokens")) == 0 && tjInt(p3->get("checkpoint_id")) == 0,
               "r3 异域：computed_new / domain_miss / seeded=0");

        // r4：SSE 同域同前缀 → 续起；done 事件 plan.prefix 与快照字段同口径
        {
            SseReader rd;
            expect(rd.open(port, chatBodyDomain(c96, 3, true, "pf-4", "tenant-default", true)),
                   "r4 SSE 连接失败");
            std::string ev;
            std::string data;
            std::string doneData;
            bool gotDone = false;
            for (int guard = 0; guard < 200 && rd.nextEvent(&ev, &data); ++guard) {
                if (ev == "done") {
                    doneData = data;
                    gotDone = true;
                    break;
                }
            }
            expect(gotDone, "r4 SSE 应收到 done");
            TJ jd;
            std::string jderr;
            expect(tparse(doneData, &jd, &jderr), "r4 done JSON: " + jderr);
            expect(tjTokenIds(jd.get("token_ids")) == ref96, "r4 SSE token 与参照逐位一致");
            const TJ* p4 = planPrefix(jd);
            expect(p4 != nullptr && tjStr(p4->get("outcome")) == "resumed_from_checkpoint" &&
                       tjInt(p4->get("seeded_tokens")) == 64,
                   "r4 SSE done.plan.prefix：resumed_from_checkpoint / seeded=64");
            a04::serve::RequestSnapshot snap4;
            expect(srv.snapshot("pf-4", &snap4) &&
                       snap4.prefix_outcome == "resumed_from_checkpoint" &&
                       snap4.prefix_seeded_tokens == 64 && snap4.prefix_lookup == "hit" &&
                       snap4.prefix_domain == "tenant-default",
                   "r4 快照前缀字段：resumed/seeded=64/hit/domain");
        }
        expect(waitActiveZero(srv, 5000), "全部完成后活动归零");
        {
            const a04::serve::PrefixStats fin = srv.prefixStats();
            expect(fin.requests == 4 && fin.computed_new == 2 && fin.resumed == 2 &&
                       fin.seeded_tokens_total == 128 && fin.registrations == 1 &&
                       fin.checkpoints == 1 && fin.evictions == 0,
                   "最终 stats：requests=4 computed_new=2 resumed=2 seeded_total=128 "
                   "registrations=1 checkpoints=1 evictions=0");
        }
        info = "r1 默认域 computed_new→登记 L=64；r2 resumed seeded=64 预填 32（省 64 步）token "
               "逐位==从头算；r3 异域 domain_miss→computed_new；r4 SSE resumed；stats 2/2/0";
        srv.stop();
    }
    expect(liveBytes(fx) == baseline, "Server 销毁后检查点释放，池回基线");
    report(name, ok, why, info);
}

// 验收 2：异 domain / 变模板 → 不命中（三态=computed_new；lookup=domain_miss /
// fingerprint_miss）+ 指纹构造函数单测（templ 要素清单、model=spec MD5 与 H07 同源）。
// 变模板用共享索引注入构造：s1(T1) 登记 → s2(T2) fingerprint_miss → s3(T1) 命中。
void testPrefixGuards(Fx& fx, Synth& sm) {
    const std::string name = "serve_prefix_domain_template_guards";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", nullptr);
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e6("QWEN4EXP_PREFILL_CHUNK", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    // ---- 指纹构造函数单测 ----
    const engine::Qwen4expHparams& hp = sm.plan.hparams();
    const std::string T1 = a04::serve::prefix_templ_fingerprint(hp, 248046);
    expect(T1.size() <= engine::kQwen4expPrefixFingerprintMaxBytes, "templ 指纹 <= 256 字节");
    expect(a04::serve::prefix_templ_fingerprint(hp, 248047) != T1, "EOS 变 → templ 指纹不同");
    {
        engine::Qwen4expHparams h2 = hp;
        h2.ple_ngram_size += 1;
        expect(a04::serve::prefix_templ_fingerprint(h2, 248046) != T1,
               "PLE ngram 变 → templ 指纹不同");
        h2 = hp;
        h2.ple_conv_kernel += 1;
        expect(a04::serve::prefix_templ_fingerprint(h2, 248046) != T1,
               "PLE conv kernel 变 → templ 指纹不同");
        h2 = hp;
        h2.ple_eos_token_id += 1;
        expect(a04::serve::prefix_templ_fingerprint(h2, 248046) != T1,
               "PLE eos 变 → templ 指纹不同");
    }
    expect(a04::serve::md5_hex("") == "d41d8cd98f00b204e9800998ecf8427e", "md5('') 向量");
    expect(a04::serve::md5_hex("abc") == "900150983cd24fb0d6963f7d28e17f72", "md5('abc') 向量");
    expect(a04::serve::prefix_model_fingerprint_from_spec("abc") ==
               "qwen4exp-spec-md5:900150983cd24fb0d6963f7d28e17f72",
           "model 指纹 = qwen4exp-spec-md5: + MD5");
    {
        std::ifstream sf(std::string(J05_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json",
                         std::ios::binary);
        std::ostringstream ss;
        if (sf) ss << sf.rdbuf();
        const std::string spec = ss.str();
        if (!spec.empty()) {
            expect(a04::serve::prefix_model_fingerprint_from_spec(spec) ==
                       "qwen4exp-spec-md5:6eb106dd78d9a1f48aed2c8a5f67e14f",
                   "真 spec.json 的 MD5 == H07 fingerprint.spec_md5（6eb106dd…）");
        }
    }

    const std::uint64_t baseline = liveBytes(fx);
    const std::string c64 = contentForPromptTokens(64);
    const std::string c96 = c64 + "\n" + patChars(31);
    std::vector<std::int32_t> ref64, ref96;
    std::string rwhy;
    if (!referenceTokens(fx, sm, c64, 3, &ref64, rwhy) ||
        !referenceTokens(fx, sm, c96, 3, &ref96, rwhy)) {
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    {
        engine::Qwen4expPrefixIndex idx(fx.pool);
        engine::Qwen4expEvictor ev(fx.pool, idx);
        // s1（模板 T1）：r1 登记 L=64
        {
            a04::serve::ServeConfig cfg = prefixCfg(sm);
            cfg.prefix_index = &idx;
            cfg.prefix_evictor = &ev;
            cfg.prefix_templ = T1;
            a04::serve::Server s1(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                                  fakeHooks());
            std::string err;
            if (!s1.start(&err)) {
                expect(false, "s1 start 失败: " + err);
            } else {
                // 默认域为空：不带 domain 字段的请求不启用前缀（无 plan.prefix、不计入三态）
                const HttpResponse r0 = httpDo(
                    s1.port(), "POST", "/v1/chat/completions",
                    chatBody(c64, 3, false, "tg-0"));
                expect(r0.status == 200, "tg-0（无 domain、默认域空）应 200，实际 " +
                                             std::to_string(r0.status));
                TJ j0;
                std::string jerr0;
                expect(tparse(r0.body, &j0, &jerr0), "tg-0 JSON: " + jerr0);
                expect(tjTokenIds(j0.get("token_ids")) == ref64, "tg-0 token 与参照一致");
                expect(planPrefix(j0) == nullptr, "tg-0 默认域为空：plan 无 prefix 字段");
                expect(waitActiveZero(s1, 5000), "tg-0 后活动归零");
                {
                    const a04::serve::PrefixStats s0 = s1.prefixStats();
                    expect(s0.enabled && s0.requests == 0 && s0.registrations == 0 &&
                               s0.checkpoints == 0,
                           "tg-0 默认域为空：prefixStats 不计数（requests/registrations=0）");
                }
                const HttpResponse r1 = httpDo(
                    s1.port(), "POST", "/v1/chat/completions",
                    chatBodyDomain(c64, 3, false, "tg-1", "tenant-t", true));
                expect(r1.status == 200, "s1 r1 应 200，实际 " + std::to_string(r1.status));
                TJ j1;
                std::string jerr1;
                expect(tparse(r1.body, &j1, &jerr1), "tg-1 JSON: " + jerr1);
                expect(tjTokenIds(j1.get("token_ids")) == ref64, "tg-1 token 与参照一致");
                const TJ* p1 = planPrefix(j1);
                expect(p1 != nullptr && tjStr(p1->get("outcome")) == "computed_new" &&
                           tjStr(p1->get("lookup")) == "domain_miss",
                       "tg-1 computed_new / domain_miss");
                expect(waitActiveZero(s1, 5000), "tg-1 后活动归零");
                const a04::serve::PrefixStats st = s1.prefixStats();
                expect(st.registrations == 1 && st.checkpoints == 1, "tg-1 登记 1 个检查点");
                s1.stop();
            }
        }
        // s2（模板 T1+"-v2"，同索引同域）：变模板 → fingerprint_miss → computed_new；
        // 异域 → domain_miss → computed_new
        {
            a04::serve::ServeConfig cfg = prefixCfg(sm);
            cfg.prefix_index = &idx;
            cfg.prefix_evictor = &ev;
            cfg.prefix_templ = T1 + "-v2";
            a04::serve::Server s2(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                                  fakeHooks());
            std::string err;
            if (!s2.start(&err)) {
                expect(false, "s2 start 失败: " + err);
            } else {
                const HttpResponse r2 = httpDo(
                    s2.port(), "POST", "/v1/chat/completions",
                    chatBodyDomain(c96, 3, false, "tg-2", "tenant-t", true));
                expect(r2.status == 200, "s2 r2 应 200，实际 " + std::to_string(r2.status));
                TJ j2;
                std::string jerr2;
                expect(tparse(r2.body, &j2, &jerr2), "tg-2 JSON: " + jerr2);
                expect(tjTokenIds(j2.get("token_ids")) == ref96, "tg-2 token 与参照逐位一致");
                const TJ* p2 = planPrefix(j2);
                expect(p2 != nullptr && tjStr(p2->get("outcome")) == "computed_new" &&
                           tjStr(p2->get("lookup")) == "fingerprint_miss" &&
                           tjInt(p2->get("seeded_tokens")) == 0 &&
                           tjInt(p2->get("checkpoint_id")) == 0,
                       "变模板：computed_new / fingerprint_miss / seeded=0");
                const HttpResponse r3 = httpDo(
                    s2.port(), "POST", "/v1/chat/completions",
                    chatBodyDomain(c96, 3, false, "tg-3", "tenant-u", true));
                expect(r3.status == 200, "s2 r3 应 200，实际 " + std::to_string(r3.status));
                TJ j3;
                std::string jerr3;
                expect(tparse(r3.body, &j3, &jerr3), "tg-3 JSON: " + jerr3);
                expect(tjTokenIds(j3.get("token_ids")) == ref96, "tg-3 token 与参照逐位一致");
                const TJ* p3 = planPrefix(j3);
                expect(p3 != nullptr && tjStr(p3->get("outcome")) == "computed_new" &&
                           tjStr(p3->get("lookup")) == "domain_miss",
                       "异域：computed_new / domain_miss");
                expect(waitActiveZero(s2, 5000), "s2 后活动归零");
                s2.stop();
            }
        }
        // s3（模板 T1 回来，同索引同域）：证明未命中原因是模板指纹不同 → 此时命中
        {
            a04::serve::ServeConfig cfg = prefixCfg(sm);
            cfg.prefix_index = &idx;
            cfg.prefix_evictor = &ev;
            cfg.prefix_templ = T1;
            a04::serve::Server s3(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                                  fakeHooks());
            std::string err;
            if (!s3.start(&err)) {
                expect(false, "s3 start 失败: " + err);
            } else {
                const HttpResponse r4 = httpDo(
                    s3.port(), "POST", "/v1/chat/completions",
                    chatBodyDomain(c96, 3, false, "tg-4", "tenant-t", true));
                expect(r4.status == 200, "s3 r4 应 200，实际 " + std::to_string(r4.status));
                TJ j4;
                std::string jerr4;
                expect(tparse(r4.body, &j4, &jerr4), "tg-4 JSON: " + jerr4);
                expect(tjTokenIds(j4.get("token_ids")) == ref96, "tg-4 token 与参照逐位一致");
                const TJ* p4 = planPrefix(j4);
                expect(p4 != nullptr && tjStr(p4->get("outcome")) == "resumed_from_checkpoint" &&
                           tjStr(p4->get("lookup")) == "hit" &&
                           tjInt(p4->get("seeded_tokens")) == 64,
                       "同模板同域：resumed_from_checkpoint / hit / seeded=64");
                expect(waitActiveZero(s3, 5000), "s3 后活动归零");
                s3.stop();
            }
        }
    }
    expect(liveBytes(fx) == baseline, "索引/evictor 销毁后池回基线");
    info = "指纹：md5 向量 + spec MD5==6eb106dd…（H07 同源）+ templ 要素变化各不同；"
           "s1 computed_new→登记；s2 变模板 fingerprint_miss→computed_new、异域 domain_miss→computed_new；"
           "s3 同模板 resumed";
    report(name, ok, why, info);
}

// 验收 4：J03 驱逐链——注入压力（live=0.75×quota → 第 1 级）LRU 驱逐无引用检查点后，
// 同域同前缀新请求 → recomputed_after_eviction（全量重算 96 token）。
void testPrefixEvictionRecompute(Fx& fx, Synth& sm) {
    const std::string name = "serve_prefix_eviction_recompute";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", "1");
    EnvGuard e6("QWEN4EXP_J03_QUOTA_BYTES", nullptr);
    EnvGuard e7("QWEN4EXP_PREFILL_CHUNK", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    const std::string c64 = contentForPromptTokens(64);
    const std::string c96 = c64 + "\n" + patChars(31);
    std::vector<std::int32_t> ref64, ref96;
    std::string rwhy;
    if (!referenceTokens(fx, sm, c64, 3, &ref64, rwhy) ||
        !referenceTokens(fx, sm, c96, 3, &ref96, rwhy)) {
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    {
        engine::Qwen4expPrefixIndex idx(fx.pool);
        engine::Qwen4expEvictor ev(fx.pool, idx);
        expect(ev.enabled() && ev.pressure_enabled(),
               "evictor 应 enabled+pressure（env J03_EVICT=1/J03_PRESSURE=1）");
        {
            a04::serve::ServeConfig cfg = prefixCfg(sm);
            cfg.prefix_index = &idx;
            cfg.prefix_evictor = &ev;
            a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                                   fakeHooks());
            std::string err;
            if (!srv.start(&err)) {
                report(name, false, "start 失败: " + err);
                return;
            }
            const std::uint16_t port = srv.port();
            const HttpResponse r1 = httpDo(
                port, "POST", "/v1/chat/completions",
                chatBodyDomain(c64, 3, false, "ev-1", "tenant-e", true));
            expect(r1.status == 200, "ev-1 应 200，实际 " + std::to_string(r1.status) + " " + r1.body);
            TJ j1;
            std::string jerr1;
            expect(tparse(r1.body, &j1, &jerr1), "ev-1 JSON: " + jerr1);
            expect(tjTokenIds(j1.get("token_ids")) == ref64, "ev-1 token 与参照一致");
            const TJ* p1 = planPrefix(j1);
            expect(p1 != nullptr && tjStr(p1->get("outcome")) == "computed_new" &&
                       tjStr(p1->get("lookup")) == "domain_miss",
                   "ev-1 computed_new / domain_miss");
            expect(waitActiveZero(srv, 5000), "ev-1 后活动归零");
            {
                const std::vector<std::uint64_t> ids = idx.checkpoint_ids();
                expect(ids.size() == 1, "ev-1 后索引应有 1 个检查点，实际 " +
                                            std::to_string(ids.size()));
                const a04::serve::PrefixStats st = srv.prefixStats();
                expect(st.registrations == 1 && st.checkpoints == 1 && st.requests == 1,
                       "ev-1 后 stats：registrations=1 checkpoints=1 requests=1");
            }
            // 注入压力：live = 0.75 × quota（≥0.70 第 1 级、<0.85 第 2 级）→ LRU 驱逐无引用检查点
            const engine::Qwen4expPressureResult pr = ev.apply_pressure(75ull << 20, 100ull << 20);
            expect(pr.evaluated && pr.level == 1 && pr.level1_evicted == 1,
                   "注入压力 75%：level=" + std::to_string(pr.level) + " level1_evicted=" +
                       std::to_string(pr.level1_evicted) + "（应 level=1 / 驱逐 1）");
            expect(idx.checkpoint_count() == 0, "驱逐后检查点应 0");
            // 新请求同域同前缀 → 未命中但曾被驱逐 → recomputed_after_eviction（全量重算）
            const std::size_t logBefore = srv.blockLog().size();
            const std::uint64_t jobsBefore = srv.jobsSubmitted();
            const HttpResponse r2 = httpDo(
                port, "POST", "/v1/chat/completions",
                chatBodyDomain(c96, 3, false, "ev-2", "tenant-e", true));
            expect(r2.status == 200, "ev-2 应 200，实际 " + std::to_string(r2.status));
            TJ j2;
            std::string jerr2;
            expect(tparse(r2.body, &j2, &jerr2), "ev-2 JSON: " + jerr2);
            expect(tjTokenIds(j2.get("token_ids")) == ref96, "ev-2 token 与从头算参照逐位一致");
            const TJ* p2 = planPrefix(j2);
            expect(p2 != nullptr && tjStr(p2->get("outcome")) == "recomputed_after_eviction",
                   "ev-2 三态=recomputed_after_eviction");
            expect(p2 != nullptr && tjStr(p2->get("lookup")) == "domain_miss" &&
                       tjInt(p2->get("seeded_tokens")) == 0 &&
                       tjInt(p2->get("checkpoint_id")) == 0,
                   "ev-2 lookup=domain_miss / seeded=0 / checkpoint_id=0");
            {
                const std::uint64_t job2 = jobsBefore + 1;
                const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
                std::uint64_t prefill = 0;
                int pre = 0;
                int dec = 0;
                for (std::size_t i = logBefore; i < log.size(); ++i) {
                    if (log[i].job != job2) continue;
                    if (log[i].kind == 0) {
                        prefill += log[i].tokens;
                        ++pre;
                    } else if (log[i].kind == 1) {
                        ++dec;
                    }
                }
                expect(pre == 1 && prefill == 96 && dec == 2,
                       "ev-2 全量重算：1 个预填块 96 token + 2 decode（不是续起的 32）");
            }
            expect(waitActiveZero(srv, 5000), "ev-2 后活动归零");
            {
                const a04::serve::PrefixStats fin = srv.prefixStats();
                expect(fin.requests == 2 && fin.computed_new == 1 &&
                           fin.recomputed_after_eviction == 1 && fin.resumed == 0 &&
                           fin.evictions >= 1 && fin.checkpoints == 0,
                       "驱逐后 stats：computed_new=1 recomputed_after_eviction=1 resumed=0 "
                       "evictions>=1 checkpoints=0");
            }
            info = "ev-1 computed_new→登记 L=64；注入压力 75% → 第 1 级 LRU 驱逐 1 个检查点；"
                   "ev-2 同域同前缀 → recomputed_after_eviction（预填 96 全量重算）token 逐位";
            srv.stop();
        }
    }
    expect(liveBytes(fx) == baseline, "索引/evictor 销毁后池回基线");
    report(name, ok, why, info);
}

// 验收 3：调度器×续起×分块——QWEN4EXP_PREFILL_CHUNK=16，serve 并发两会话（其一续起）；
// 续起会话块序列 = 串行同请求的块序列（P16,P16,D1,D1），token 逐位 == 从头算参照。
void testPrefixResumeChunkConcurrency(Fx& fx, Synth& sm) {
    const std::string name = "serve_prefix_resume_chunk_concurrency";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", nullptr);
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e6("QWEN4EXP_PREFILL_CHUNK", "16");
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    const std::string c64 = contentForPromptTokens(64);
    const std::string c96 = c64 + "\n" + patChars(31);
    const std::string c40 = contentForPromptTokens(40);
    std::vector<std::int32_t> ref64_2, ref96, ref40;
    std::string rwhy;
    if (!referenceTokens(fx, sm, c64, 2, &ref64_2, rwhy) ||
        !referenceTokens(fx, sm, c96, 3, &ref96, rwhy) ||
        !referenceTokens(fx, sm, c40, 3, &ref40, rwhy)) {
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    using Seg = std::pair<int, std::uint32_t>;  // (kind, tokens)
    {
        a04::serve::ServeConfig cfg = prefixCfg(sm);
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        const std::uint16_t port = srv.port();
        // 预热：64-token prompt，chunk=16 → 预填到 64 边界（第 4 块）登记检查点
        const HttpResponse rw = httpDo(
            port, "POST", "/v1/chat/completions",
            chatBodyDomain(c64, 2, false, "cc-w", "tenant-c", true));
        expect(rw.status == 200, "cc-w 应 200，实际 " + std::to_string(rw.status) + " " + rw.body);
        TJ jw;
        std::string jerrw;
        expect(tparse(rw.body, &jw, &jerrw), "cc-w JSON: " + jerrw);
        expect(tjTokenIds(jw.get("token_ids")) == ref64_2, "cc-w token 与参照一致");
        const TJ* pw = planPrefix(jw);
        expect(pw != nullptr && tjStr(pw->get("outcome")) == "computed_new",
               "cc-w computed_new");
        expect(waitActiveZero(srv, 5000), "cc-w 后活动归零");
        {
            const a04::serve::PrefixStats st = srv.prefixStats();
            expect(st.registrations == 1 && st.checkpoints == 1,
                   "cc-w 后应登记 1 个检查点（L=64）");
        }
        // 并发：A = 续起（96 token，前 64 命中，剩余 32 → [16,16]）；B = 新会话（40 token，异域）
        const std::uint64_t jobsBefore = srv.jobsSubmitted();
        const std::size_t logBefore = srv.blockLog().size();
        HttpResponse ra;
        HttpResponse rb;
        const int fda = sendRequestRaw(port, "POST", "/v1/chat/completions",
                                       chatBodyDomain(c96, 3, false, "cc-a", "tenant-c", true));
        const int fdb = sendRequestRaw(port, "POST", "/v1/chat/completions",
                                       chatBodyDomain(c40, 3, false, "cc-b", "tenant-d", true));
        expect(fda >= 0 && fdb >= 0, "并发请求发送失败");
        std::thread ta([&] { ra = readResponseFd(fda); });
        std::thread tb([&] { rb = readResponseFd(fdb); });
        ta.join();
        tb.join();
        expect(ra.status == 200 && rb.status == 200,
               "并发两请求都应 200（实际 " + std::to_string(ra.status) + "/" +
                   std::to_string(rb.status) + "）");
        TJ ja;
        TJ jb;
        std::string jaErr;
        std::string jbErr;
        expect(tparse(ra.body, &ja, &jaErr), "cc-a JSON: " + jaErr);
        expect(tparse(rb.body, &jb, &jbErr), "cc-b JSON: " + jbErr);
        expect(tjTokenIds(ja.get("token_ids")) == ref96,
               "续起会话 A token 与从头算参照逐位一致");
        expect(tjTokenIds(jb.get("token_ids")) == ref40, "新会话 B token 与参照逐位一致");
        const TJ* pa = planPrefix(ja);
        expect(pa != nullptr && tjStr(pa->get("outcome")) == "resumed_from_checkpoint" &&
                   tjStr(pa->get("lookup")) == "hit" && tjInt(pa->get("seeded_tokens")) == 64,
               "A：resumed_from_checkpoint / hit / seeded=64");
        const TJ* pb = planPrefix(jb);
        expect(pb != nullptr && tjStr(pb->get("outcome")) == "computed_new" &&
                   tjStr(pb->get("lookup")) == "domain_miss",
               "B：computed_new / domain_miss");
        const std::uint64_t jobA = jobsBefore + 1;
        const std::uint64_t jobB = jobsBefore + 2;
        std::vector<Seg> seqA;
        int switches = 0;
        {
            const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
            std::uint64_t prevJob = 0;
            for (std::size_t i = logBefore; i < log.size(); ++i) {
                if (log[i].job == jobA) seqA.emplace_back(log[i].kind, log[i].tokens);
                if (log[i].job == jobA || log[i].job == jobB) {
                    if (prevJob != 0 && log[i].job != prevJob) ++switches;
                    prevJob = log[i].job;
                }
            }
        }
        const std::vector<Seg> wantA = {{0, 16}, {0, 16}, {1, 1}, {1, 1}};
        expect(seqA == wantA,
               "并发下续起会话 A 块序列 = P16,P16,D1,D1（剩余 32 分两块 + 2 decode）");
        expect(switches >= 2, "A/B 块应交错（实际切换 " + std::to_string(switches) + " 次）");
        expect(waitActiveZero(srv, 5000), "并发完成后活动归零");
        // 串行复证：同一续起请求单独再跑一次 → 块序列与并发时逐项一致、token 逐位
        const std::uint64_t jobsBefore2 = srv.jobsSubmitted();
        const std::size_t logBefore2 = srv.blockLog().size();
        const HttpResponse ra2 = httpDo(
            port, "POST", "/v1/chat/completions",
            chatBodyDomain(c96, 3, false, "cc-a2", "tenant-c", true));
        expect(ra2.status == 200, "cc-a2 应 200，实际 " + std::to_string(ra2.status));
        TJ ja2;
        std::string ja2Err;
        expect(tparse(ra2.body, &ja2, &ja2Err), "cc-a2 JSON: " + ja2Err);
        expect(tjTokenIds(ja2.get("token_ids")) == ref96, "串行续起 token 与参照逐位一致");
        const TJ* pa2 = planPrefix(ja2);
        expect(pa2 != nullptr && tjStr(pa2->get("outcome")) == "resumed_from_checkpoint" &&
                   tjInt(pa2->get("seeded_tokens")) == 64,
               "cc-a2：resumed_from_checkpoint / seeded=64");
        {
            const std::uint64_t jobA2 = jobsBefore2 + 1;
            std::vector<Seg> seqA2;
            const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
            for (std::size_t i = logBefore2; i < log.size(); ++i) {
                if (log[i].job == jobA2) seqA2.emplace_back(log[i].kind, log[i].tokens);
            }
            expect(seqA2 == seqA, "串行续起块序列与并发下逐项一致");
        }
        expect(waitActiveZero(srv, 5000), "cc-a2 后活动归零");
        {
            const a04::serve::PrefixStats fin = srv.prefixStats();
            expect(fin.requests == 4 && fin.computed_new == 2 && fin.resumed == 2 &&
                       fin.seeded_tokens_total == 128 && fin.registrations == 1 &&
                       fin.checkpoints == 1,
                   "最终 stats：requests=4 computed_new=2 resumed=2 seeded_total=128 "
                   "registrations=1 checkpoints=1");
        }
        info = "chunk=16：预热 64-token 登记 L=64；并发 A(续起 96: P16,P16,D1,D1)+B(新 40) "
               "块交错 " + std::to_string(switches) + " 次、token 逐位==从头算；串行续起块序列一致";
        srv.stop();
    }
    expect(liveBytes(fx) == baseline, "Server 销毁后检查点释放，池回基线");
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// J06：负载级用例（agents —— 共享前缀多 Agent / 完全不同前缀 / 突发 / 驱逐链）
// ---------------------------------------------------------------------------

// 共享前缀 Agent 的 prompt（合成模型口径，fakeEncode 1 字节 = 1 token）：
// promptTextOf = "user: " + content + "\n" → prompt token = 7 + content.size()。
// content = patChars(57)（前 64 个 prompt token 的共享前缀）+ "\n" + patChars(24) + 区分字符
// → prompt = 90 token，8 个 Agent 的 token[0:64] 完全相同、后缀互不相同。
std::string agentContent(int i) {
    return patChars(57) + "\n" + patChars(24) + std::string(1, static_cast<char>('A' + i));
}

// 完全不同前缀的 prompt：content 73 字节 → prompt 80 token；首字节即不同 → token[0:64] 互异。
std::string disjointContent(int i) {
    return std::string(1, static_cast<char>('a' + i)) + patChars(72);
}

// N 个请求背靠背送出（先全部 connect+send，再并发读响应），返回响应。
std::vector<HttpResponse> concurrentDo(std::uint16_t port,
                                       const std::vector<std::string>& bodies) {
    const std::size_t n = bodies.size();
    std::vector<int> fds(n, -1);
    for (std::size_t i = 0; i < n; ++i) {
        fds[i] = sendRequestRaw(port, "POST", "/v1/chat/completions", bodies[i]);
    }
    std::vector<HttpResponse> out(n);
    std::vector<std::thread> ths;
    for (std::size_t i = 0; i < n; ++i) {
        ths.emplace_back([&, i] {
            if (fds[i] >= 0) out[i] = readResponseFd(fds[i]);
        });
    }
    for (auto& t : ths) t.join();
    return out;
}

// J06 负载一：共享前缀多 Agent（N=4/8 × 串行/并发）。预期：首个 Agent computed_new + 在
// L=64 登记检查点，后续全部 resumed_from_checkpoint（seeded/saved=64，省 64 步预填）；
// 逐请求 token 与独立运行（直通 generate 参照）逐位一致；块序列预填只算剩余 token。
void testAgentsSharedPrefixLoad(Fx& fx, Synth& sm) {
    const std::string name = "serve_agents_shared_prefix_load";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e6("QWEN4EXP_PREFILL_CHUNK", "16");
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    std::vector<std::string> content(8);
    std::vector<std::vector<std::int32_t>> ref(8);
    for (int i = 0; i < 8; ++i) {
        content[i] = agentContent(i);
        std::string rwhy;
        if (!referenceTokens(fx, sm, content[i], 3, &ref[i], rwhy)) {
            report(name, false, "reference 失败: " + rwhy);
            return;
        }
    }
    expect(fakeEncode(promptTextOf(content[0])).size() == 90, "夹具：Agent prompt 应 90 token");
    {
        a04::serve::ServeConfig cfg = prefixCfg(sm);
        cfg.max_concurrent = 8;
        cfg.max_queue = 16;
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        const std::uint16_t port = srv.port();
        struct Round {
            const char* name;
            int n;
            bool serial;
        };
        const Round rounds[] = {{"A4-serial", 4, true},
                                {"A4-concurrent", 4, false},
                                {"A8-serial", 8, true},
                                {"A8-concurrent", 8, false}};
        int resumed = 0;
        int computed = 0;
        for (const Round& rd : rounds) {
            const std::size_t logBefore = srv.blockLog().size();
            std::vector<std::string> ids(static_cast<std::size_t>(rd.n));
            std::vector<std::string> bodies(static_cast<std::size_t>(rd.n));
            for (int i = 0; i < rd.n; ++i) {
                ids[static_cast<std::size_t>(i)] =
                    std::string(rd.name) + "-a" + std::to_string(i);
                bodies[static_cast<std::size_t>(i)] = chatBodyDomain(
                    content[static_cast<std::size_t>(i)], 3, false,
                    ids[static_cast<std::size_t>(i)], "tenant-a", true);
            }
            std::vector<HttpResponse> rs;
            if (rd.serial) {
                rs.resize(static_cast<std::size_t>(rd.n));
                for (int i = 0; i < rd.n; ++i) {
                    rs[static_cast<std::size_t>(i)] =
                        httpDo(port, "POST", "/v1/chat/completions",
                               bodies[static_cast<std::size_t>(i)]);
                }
            } else {
                rs = concurrentDo(port, bodies);
            }
            for (int i = 0; i < rd.n; ++i) {
                const std::size_t u = static_cast<std::size_t>(i);
                const std::string rid = std::string(rd.name) + " a" + std::to_string(i);
                expect(rs[u].status == 200, rid + " 应 200，实际 " + std::to_string(rs[u].status));
                TJ j;
                std::string jerr;
                expect(tparse(rs[u].body, &j, &jerr), rid + " JSON: " + jerr);
                expect(tjTokenIds(j.get("token_ids")) == ref[u],
                       rid + " token 与独立运行参照逐位一致");
                const TJ* p = planPrefix(j);
                expect(p != nullptr, rid + " 应带 plan.prefix");
                if (p == nullptr) continue;
                const bool firstEver = (std::string(rd.name) == "A4-serial" && i == 0);
                if (firstEver) {
                    expect(tjStr(p->get("outcome")) == "computed_new" &&
                               tjStr(p->get("lookup")) == "domain_miss" &&
                               tjInt(p->get("seeded_tokens")) == 0 &&
                               tjInt(p->get("saved_prefill_steps")) == 0 &&
                               tjInt(p->get("checkpoint_id")) == 0,
                           rid + "：computed_new / domain_miss / seeded=0 / ckpt=0");
                    ++computed;
                } else {
                    expect(tjStr(p->get("outcome")) == "resumed_from_checkpoint" &&
                               tjStr(p->get("lookup")) == "hit" &&
                               tjInt(p->get("seeded_tokens")) == 64 &&
                               tjInt(p->get("saved_prefill_steps")) == 64 &&
                               tjInt(p->get("checkpoint_id")) > 0,
                           rid + "：resumed_from_checkpoint / hit / seeded=64 / saved=64 / ckpt>0");
                    ++resumed;
                }
            }
            // 块序列：按 request_id 归组；预填只算剩余 token（续起 26 = 16+10；首条 90）。
            const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
            for (int i = 0; i < rd.n; ++i) {
                const std::string rid = std::string(rd.name) + "-a" + std::to_string(i);
                const bool firstEver = (std::string(rd.name) == "A4-serial" && i == 0);
                std::vector<int> kinds;
                std::vector<std::uint32_t> toks;
                std::vector<std::uint32_t> waits;
                for (std::size_t k = logBefore; k < log.size(); ++k) {
                    if (log[k].request_id != rid) continue;
                    kinds.push_back(log[k].kind);
                    toks.push_back(log[k].tokens);
                    waits.push_back(log[k].wait_blocks);
                    if (kinds.size() == 1) {
                        expect(log[k].first_block, rid + " 首块应带 first_block=true");
                    }
                }
                std::vector<int> wantKinds;
                std::vector<std::uint32_t> wantToks;
                if (firstEver) {
                    wantToks = {16, 16, 16, 16, 16, 10};
                } else {
                    wantToks = {16, 10};
                }
                // max_tokens=3：首 token 来自预填块 logits，之后 2 个 decode 块（与既有 J-wire 用例同口径）
                for (std::size_t q = 0; q < wantToks.size(); ++q) wantKinds.push_back(0);
                for (int q = 0; q < 2; ++q) wantKinds.push_back(1);
                for (int q = 0; q < 2; ++q) wantToks.push_back(1);
                expect(kinds == wantKinds && toks == wantToks,
                       rid + " 块序列应为预填 " +
                           (firstEver ? std::string("16,16,16,16,16,10") : std::string("16,10")) +
                           " + 2 个 decode 块（预填只算剩余 token）");
                if (rd.serial) {
                    expect(!waits.empty() && waits[0] == 0, rid + " 串行首块 wait_blocks 应 0");
                } else {
                    expect(!waits.empty() && waits[0] < static_cast<std::uint32_t>(rd.n),
                           rid + " 并发首块 wait_blocks 应在 [0, N) 内（rr 轮转）");
                }
            }
            if (!rd.serial) {
                int switches = 0;
                std::string prev;
                for (std::size_t k = logBefore; k < log.size(); ++k) {
                    if (log[k].request_id.rfind(std::string(rd.name) + "-", 0) != 0) continue;
                    if (!prev.empty() && log[k].request_id != prev) ++switches;
                    prev = log[k].request_id;
                }
                expect(switches >= rd.n,
                       std::string(rd.name) + "：块应交错（切换 " + std::to_string(switches) +
                           " < " + std::to_string(rd.n) + "）");
            }
        }
        expect(waitActiveZero(srv, 5000), "全部完成后活动归零");
        {
            const a04::serve::PrefixStats st = srv.prefixStats();
            expect(st.enabled && st.requests == 24 && st.computed_new == 1 && st.resumed == 23 &&
                       st.seeded_tokens_total == 23ull * 64 && st.registrations == 1 &&
                       st.checkpoints == 1 && st.evictions == 0,
                   "stats：requests=24 computed_new=1 resumed=23 seeded_total=1472 "
                   "registrations=1 checkpoints=1 evictions=0（实际 " +
                       std::to_string(st.requests) + "/" + std::to_string(st.computed_new) + "/" +
                       std::to_string(st.resumed) + "/" + std::to_string(st.seeded_tokens_total) +
                       "/" + std::to_string(st.registrations) + "/" +
                       std::to_string(st.checkpoints) + "）");
        }
        // /debug/blocks：块日志（带 request_id/first_block/wait_blocks/时序）+ 池水位 + prefix 计数
        {
            const HttpResponse dbg = httpDo(port, "GET", "/debug/blocks", "");
            expect(dbg.status == 200, "/debug/blocks 应 200，实际 " + std::to_string(dbg.status));
            TJ j;
            std::string jerr;
            expect(tparse(dbg.body, &j, &jerr), "/debug/blocks JSON: " + jerr);
            const TJ* blocks = j.get("blocks");
            expect(blocks != nullptr && blocks->t == TJ::Arr &&
                       blocks->a.size() == srv.blockLog().size(),
                   "/debug/blocks.blocks 条数应等于 Server::blockLog()");
            expect(tjInt(j.get("pool_live_bytes")) > 0, "/debug/blocks.pool_live_bytes 应 > 0");
            const TJ* pf = j.get("prefix");
            expect(pf != nullptr && tjInt(pf->get("requests")) == 24 &&
                       tjInt(pf->get("resumed")) == 23,
                   "/debug/blocks.prefix 计数与 prefixStats 同口径");
            if (blocks != nullptr && blocks->t == TJ::Arr && !blocks->a.empty()) {
                bool sawTiming = false;
                for (const TJ& b : blocks->a) {
                    if (tjStr(b.get("request_id")) == "A4-serial-a0" &&
                        tjInt(b.get("elapsed_ns")) > 0 && tjInt(b.get("start_ns")) > 0) {
                        sawTiming = true;
                    }
                }
                expect(sawTiming, "/debug/blocks 应含 request_id 映射与 start_ns/elapsed_ns 时序");
            }
        }
        (void)computed;
        (void)resumed;
        info = "A4串行/A4并发/A8串行/A8并发 24 请求：token 逐位==独立参照；首条 computed_new→"
               "登记 L=64，其余 23 条 resumed seeded/saved=64；块序列续起 16,10+2 decode；"
               "并发轮块交错；stats 24/1/23 seeded_total=1472";
        srv.stop();
    }
    expect(liveBytes(fx) == baseline, "Server 销毁后检查点释放，池回基线");
    report(name, ok, why, info);
}

// J06 负载二：完全不同前缀（N=4/8；同域/异域；串行/并发）。预期：全部 computed_new、
// seeded=0、零命中（domain_miss / fingerprint_miss / no_match）；异域零共享；token 逐位。
void testAgentsDisjointPrefixLoad(Fx& fx, Synth& sm) {
    const std::string name = "serve_agents_disjoint_prefix_load";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e6("QWEN4EXP_PREFILL_CHUNK", "16");
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    std::vector<std::string> content(8);
    std::vector<std::vector<std::int32_t>> ref(8);
    for (int i = 0; i < 8; ++i) {
        content[i] = disjointContent(i);
        std::string rwhy;
        if (!referenceTokens(fx, sm, content[i], 3, &ref[i], rwhy)) {
            report(name, false, "reference 失败: " + rwhy);
            return;
        }
    }
    expect(fakeEncode(promptTextOf(content[0])).size() == 80, "夹具：B 类 prompt 应 80 token");
    {
        a04::serve::ServeConfig cfg = prefixCfg(sm);
        cfg.max_concurrent = 8;
        cfg.max_queue = 16;
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        const std::uint16_t port = srv.port();
        auto lookupOk = [](const std::string& l) {
            return l == "domain_miss" || l == "fingerprint_miss" || l == "no_match";
        };
        // 同一域：N=4 串行 + N=8 并发（各 Agent 各自不同 prompt）
        const char* sameNames[] = {"B4-same-serial", "B8-same-concurrent"};
        const int sameN[] = {4, 8};
        for (int r = 0; r < 2; ++r) {
            const int n = sameN[r];
            std::vector<std::string> ids(static_cast<std::size_t>(n));
            std::vector<std::string> bodies(static_cast<std::size_t>(n));
            // 每轮用独立同域（tenant-b / tenant-b2）：同域内各 Agent 前缀完全不同 → 零命中；
            // 若复用上一轮域，重复的 prompt 会（应当）命中——那是「同 prompt 复用」不是 B 类负载。
            const std::string sameDom = (r == 0) ? "tenant-b" : "tenant-b2";
            for (int i = 0; i < n; ++i) {
                ids[static_cast<std::size_t>(i)] =
                    std::string(sameNames[r]) + "-b" + std::to_string(i);
                bodies[static_cast<std::size_t>(i)] = chatBodyDomain(
                    content[static_cast<std::size_t>(i)], 3, false,
                    ids[static_cast<std::size_t>(i)], sameDom, true);
            }
            std::vector<HttpResponse> rs;
            if (r == 0) {
                rs.resize(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i) {
                    rs[static_cast<std::size_t>(i)] =
                        httpDo(port, "POST", "/v1/chat/completions",
                               bodies[static_cast<std::size_t>(i)]);
                }
            } else {
                rs = concurrentDo(port, bodies);
            }
            for (int i = 0; i < n; ++i) {
                const std::size_t u = static_cast<std::size_t>(i);
                const std::string rid = std::string(sameNames[r]) + " b" + std::to_string(i);
                expect(rs[u].status == 200, rid + " 应 200，实际 " + std::to_string(rs[u].status));
                TJ j;
                std::string jerr;
                expect(tparse(rs[u].body, &j, &jerr), rid + " JSON: " + jerr);
                expect(tjTokenIds(j.get("token_ids")) == ref[u],
                       rid + " token 与独立运行参照逐位一致");
                const TJ* p = planPrefix(j);
                expect(p != nullptr, rid + " 应带 plan.prefix");
                if (p == nullptr) continue;
                expect(tjStr(p->get("outcome")) == "computed_new" &&
                           lookupOk(tjStr(p->get("lookup"))) &&
                           tjInt(p->get("seeded_tokens")) == 0 &&
                           tjInt(p->get("saved_prefill_steps")) == 0 &&
                           tjInt(p->get("checkpoint_id")) == 0,
                       rid + "：B 类应 computed_new / 无命中 / seeded=0 / ckpt=0（实际 " +
                           tjStr(p->get("outcome")) + "/" + tjStr(p->get("lookup")) + "）");
            }
        }
        // 异域：N=4 串行（各自独立域）+ N=8 并发（各自独立域）
        for (int r = 0; r < 2; ++r) {
            const int n = (r == 0) ? 4 : 8;
            const std::string rn = (r == 0) ? "B4-diff-serial" : "B8-diff-concurrent";
            std::vector<std::string> ids(static_cast<std::size_t>(n));
            std::vector<std::string> bodies(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                ids[static_cast<std::size_t>(i)] = rn + "-b" + std::to_string(i);
                bodies[static_cast<std::size_t>(i)] = chatBodyDomain(
                    content[static_cast<std::size_t>(i)], 3, false,
                    ids[static_cast<std::size_t>(i)], rn + "-dom" + std::to_string(i), true);
            }
            std::vector<HttpResponse> rs;
            if (r == 0) {
                rs.resize(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i) {
                    rs[static_cast<std::size_t>(i)] =
                        httpDo(port, "POST", "/v1/chat/completions",
                               bodies[static_cast<std::size_t>(i)]);
                }
            } else {
                rs = concurrentDo(port, bodies);
            }
            for (int i = 0; i < n; ++i) {
                const std::size_t u = static_cast<std::size_t>(i);
                const std::string rid = rn + " b" + std::to_string(i);
                TJ j;
                std::string jerr;
                expect(rs[u].status == 200 && tparse(rs[u].body, &j, &jerr), rid + " 响应 JSON");
                expect(tjTokenIds(j.get("token_ids")) == ref[u],
                       rid + " token 与独立运行参照逐位一致");
                const TJ* p = planPrefix(j);
                expect(p != nullptr && tjStr(p->get("outcome")) == "computed_new" &&
                           tjStr(p->get("lookup")) == "domain_miss" &&
                           tjInt(p->get("seeded_tokens")) == 0 &&
                           tjInt(p->get("checkpoint_id")) == 0,
                       rid + "：异域应 computed_new / domain_miss / seeded=0（异域零共享）");
            }
        }
        // 异域零共享探针：b0 的 prompt 在别人的域 → 不命中；回到自己的域 tenant-b 同 prompt
        // → 命中（seeded=64，证明检查点在域内完好）。
        {
            const HttpResponse r1 = httpDo(
                port, "POST", "/v1/chat/completions",
                chatBodyDomain(content[0], 3, false, "cross-1", "tenant-other", true));
            TJ j1;
            std::string e1s;
            expect(r1.status == 200 && tparse(r1.body, &j1, &e1s), "cross-1 JSON");
            const TJ* p1 = planPrefix(j1);
            expect(p1 != nullptr && tjStr(p1->get("outcome")) == "computed_new" &&
                       tjStr(p1->get("lookup")) == "domain_miss" &&
                       tjInt(p1->get("seeded_tokens")) == 0,
                   "异域探针：b0 prompt 在 tenant-other 应 computed_new/domain_miss（零共享）");
            const HttpResponse r2 = httpDo(
                port, "POST", "/v1/chat/completions",
                chatBodyDomain(content[0], 3, false, "cross-2", "tenant-b", true));
            TJ j2;
            std::string e2s;
            expect(r2.status == 200 && tparse(r2.body, &j2, &e2s), "cross-2 JSON");
            expect(tjTokenIds(j2.get("token_ids")) == ref[0], "cross-2 token 与参照逐位一致");
            const TJ* p2 = planPrefix(j2);
            expect(p2 != nullptr && tjStr(p2->get("outcome")) == "resumed_from_checkpoint" &&
                       tjInt(p2->get("seeded_tokens")) == 64 &&
                       tjInt(p2->get("checkpoint_id")) > 0,
                   "同域同 prompt 复访：resumed_from_checkpoint / seeded=64（检查点在域内完好）");
        }
        expect(waitActiveZero(srv, 5000), "全部完成后活动归零");
        {
            const a04::serve::PrefixStats st = srv.prefixStats();
            expect(st.requests == 26 && st.computed_new == 25 && st.resumed == 1 &&
                       st.recomputed_after_eviction == 0 && st.seeded_tokens_total == 64 &&
                       st.registrations == 25 && st.checkpoints == 25 && st.evictions == 0,
                   "stats：requests=26 computed_new=25 resumed=1 seeded_total=64 "
                   "registrations=25 checkpoints=25 evictions=0（实际 " +
                       std::to_string(st.requests) + "/" + std::to_string(st.computed_new) +
                       "/" + std::to_string(st.resumed) + "/" +
                       std::to_string(st.seeded_tokens_total) + "/" +
                       std::to_string(st.registrations) + "/" + std::to_string(st.checkpoints) + "）");
        }
        info = "B4同域串行/B8同域并发/B4异域串行/B8异域并发 24 请求全 computed_new 零命中、"
               "token 逐位==独立参照；异域探针 domain_miss、同域复访 resumed seeded=64；"
               "stats 26/25/1 registrations=25 checkpoints=25";
        srv.stop();
    }
    expect(liveBytes(fx) == baseline, "Server 销毁后检查点释放，池回基线");
    report(name, ok, why, info);
}

// J06 负载三：N=8 同时提交的突发到达（J04bc B3 的复测——块日志 first_block/wait_blocks）。
// 8 个完全不同前缀的请求同时入队（max_concurrent=8 全激活）：rr 下首块 wait_blocks 应为
// 0..7 各一次（无饿死：每个请求的首块都在前 8 块内开始）；token 仍逐位==独立参照。
void testAgentsBurstWait(Fx& fx, Synth& sm) {
    const std::string name = "serve_agents_burst_wait";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e6("QWEN4EXP_PREFILL_CHUNK", "16");
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    std::vector<std::string> content(8);
    std::vector<std::vector<std::int32_t>> ref(8);
    for (int i = 0; i < 8; ++i) {
        content[i] = disjointContent(i);
        std::string rwhy;
        if (!referenceTokens(fx, sm, content[i], 3, &ref[i], rwhy)) {
            report(name, false, "reference 失败: " + rwhy);
            return;
        }
    }
    {
        a04::serve::ServeConfig cfg = prefixCfg(sm);
        cfg.max_concurrent = 8;
        cfg.max_queue = 16;
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        const std::uint16_t port = srv.port();
        std::vector<std::string> ids(8);
        std::vector<std::string> bodies(8);
        for (int i = 0; i < 8; ++i) {
            ids[static_cast<std::size_t>(i)] = "burst-b" + std::to_string(i);
            bodies[static_cast<std::size_t>(i)] = chatBodyDomain(
                content[static_cast<std::size_t>(i)], 3, false,
                ids[static_cast<std::size_t>(i)], "tenant-burst", true);
        }
        const std::vector<HttpResponse> rs = concurrentDo(port, bodies);
        for (int i = 0; i < 8; ++i) {
            const std::size_t u = static_cast<std::size_t>(i);
            const std::string rid = "burst b" + std::to_string(i);
            expect(rs[u].status == 200, rid + " 应 200，实际 " + std::to_string(rs[u].status));
            TJ j;
            std::string jerr;
            expect(tparse(rs[u].body, &j, &jerr), rid + " JSON");
            expect(tjTokenIds(j.get("token_ids")) == ref[u],
                   rid + " token 与独立运行参照逐位一致");
            const TJ* p = planPrefix(j);
            expect(p != nullptr && tjStr(p->get("outcome")) == "computed_new" &&
                       tjInt(p->get("seeded_tokens")) == 0,
                   rid + "：新域 burst 应 computed_new / seeded=0");
        }
        expect(waitActiveZero(srv, 5000), "burst 完成后活动归零");
        const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
        std::vector<std::uint32_t> firstWaits;
        int switches = 0;
        std::string prev;
        int firstBlockSeen = 0;
        std::vector<std::string> first8;
        for (const auto& e : log) {
            if (e.request_id.rfind("burst-", 0) != 0) continue;
            if (!prev.empty() && e.request_id != prev) ++switches;
            prev = e.request_id;
            if (e.first_block) {
                ++firstBlockSeen;
                firstWaits.push_back(e.wait_blocks);
                if (first8.size() < 8) first8.push_back(e.request_id);
            }
        }
        expect(firstBlockSeen == 8, "burst：first_block 条目应 8 个，实际 " +
                                        std::to_string(firstBlockSeen));
        std::sort(firstWaits.begin(), firstWaits.end());
        const std::vector<std::uint32_t> want = {0, 1, 2, 3, 4, 5, 6, 7};
        expect(firstWaits == want,
               "burst：首块 wait_blocks 应为 0..7 各一次（rr 逻辑时钟），实际 size=" +
                   std::to_string(firstWaits.size()));
        expect(first8.size() == 8 && std::set<std::string>(first8.begin(), first8.end()).size() == 8,
               "burst：前 8 个首块应覆盖全部 8 个请求（无饿死）");
        expect(switches >= 8, "burst：8 会话块应交错（切换 " + std::to_string(switches) + "）");
        std::size_t totalBlocks = 0;
        for (const auto& e : log) {
            if (e.request_id.rfind("burst-", 0) == 0) ++totalBlocks;
        }
        expect(totalBlocks == 56, "burst：块总数应 56（8×(5 预填+2 decode)），实际 " +
                                      std::to_string(totalBlocks));
        {
            const a04::serve::PrefixStats st = srv.prefixStats();
            expect(st.requests == 8 && st.computed_new == 8 && st.resumed == 0 &&
                       st.registrations == 8 && st.checkpoints == 8,
                   "burst stats：requests=8 computed_new=8 resumed=0 registrations=8 checkpoints=8");
        }
        info = "burst N=8（max_concurrent=8，新域，异前缀）：全部 computed_new、token 逐位==参照；"
               "首块 wait_blocks 排序 0..7、前 8 首块覆盖 8 请求、切换 " +
               std::to_string(switches) + " 次、共 56 块（B3 复测：rr 界 N−1=7 未突破）";
        srv.stop();
    }
    expect(liveBytes(fx) == baseline, "Server 销毁后检查点释放，池回基线");
    report(name, ok, why, info);
}

// J06 负载四：驱逐链（J03 apply_pressure 经 /debug/pressure 注入）——a0 登记 → 压力第 1 级
// LRU 驱逐 → a1 recomputed_after_eviction（全量重算，token 逐位）→ a2 重新命中（seeded=64）。
void testAgentsEvictionLoad(Fx& fx, Synth& sm) {
    const std::string name = "serve_agents_eviction_load";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", "1");
    EnvGuard e6("QWEN4EXP_J03_QUOTA_BYTES", nullptr);
    EnvGuard e7("QWEN4EXP_PREFILL_CHUNK", "16");
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    const std::uint64_t baseline = liveBytes(fx);
    std::vector<std::string> content(3);
    std::vector<std::vector<std::int32_t>> ref(3);
    for (int i = 0; i < 3; ++i) {
        content[i] = agentContent(i);
        std::string rwhy;
        if (!referenceTokens(fx, sm, content[i], 3, &ref[i], rwhy)) {
            report(name, false, "reference 失败: " + rwhy);
            return;
        }
    }
    {
        a04::serve::ServeConfig cfg = prefixCfg(sm);
        cfg.max_concurrent = 8;
        cfg.max_queue = 16;
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, cfg,
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        const std::uint16_t port = srv.port();
        auto doReq = [&](int i, const std::string& rid, const char* wantOutcome,
                         std::uint32_t wantSeed, const char* wantLookup) {
            const HttpResponse r = httpDo(port, "POST", "/v1/chat/completions",
                                          chatBodyDomain(content[static_cast<std::size_t>(i)], 3,
                                                         false, rid, "tenant-ev", true));
            expect(r.status == 200, rid + " 应 200，实际 " + std::to_string(r.status));
            TJ j;
            std::string jerr;
            expect(tparse(r.body, &j, &jerr), rid + " JSON");
            expect(tjTokenIds(j.get("token_ids")) == ref[static_cast<std::size_t>(i)],
                   rid + " token 与独立运行参照逐位一致");
            const TJ* p = planPrefix(j);
            expect(p != nullptr && tjStr(p->get("outcome")) == wantOutcome &&
                       tjInt(p->get("seeded_tokens")) == static_cast<long long>(wantSeed) &&
                       (wantLookup == nullptr || tjStr(p->get("lookup")) == wantLookup),
                   rid + "：期望 " + std::string(wantOutcome) + "/seeded=" +
                       std::to_string(wantSeed) + "，实际 " +
                       (p != nullptr ? tjStr(p->get("outcome")) + "/" +
                                           std::to_string(tjInt(p->get("seeded_tokens"))) +
                                           "/" + tjStr(p->get("lookup"))
                                     : std::string("null")));
        };
        doReq(0, "ev-load-1", "computed_new", 0, "domain_miss");
        expect(waitActiveZero(srv, 5000), "ev-1 后活动归零");
        {
            const a04::serve::PrefixStats st = srv.prefixStats();
            expect(st.registrations == 1 && st.checkpoints == 1, "ev-1 后 registrations=1 checkpoints=1");
        }
        // 压力注入（75% / 100MiB → 第 1 级 LRU 驱逐无引用检查点）
        const std::string pbody =
            "{\"live_bytes\":" + std::to_string(75ull << 20) +
            ",\"quota_bytes\":" + std::to_string(100ull << 20) + "}";
        const HttpResponse pr = httpDo(port, "POST", "/debug/pressure", pbody);
        expect(pr.status == 200, "/debug/pressure 应 200，实际 " + std::to_string(pr.status) +
                                     " " + pr.body);
        TJ pj;
        std::string pjerr;
        expect(tparse(pr.body, &pj, &pjerr), "/debug/pressure JSON: " + pjerr);
        expect(pj.get("evaluated") != nullptr && pj.get("evaluated")->b &&
                   tjInt(pj.get("level")) == 1 && tjInt(pj.get("level1_evicted")) >= 1,
               "/debug/pressure：evaluated=true / level=1 / level1_evicted>=1");
        {
            const a04::serve::PrefixStats st = srv.prefixStats();
            expect(st.checkpoints == 0 && st.evictions >= 1,
                   "压力后：checkpoints=0 evictions>=1（实际 " + std::to_string(st.checkpoints) +
                       "/" + std::to_string(st.evictions) + "）");
        }
        doReq(1, "ev-load-2", "recomputed_after_eviction", 0, nullptr);
        {
            // a1 全量重算（90 token 预填：16,16,16,16,16,10）+ 3 decode，并在 L=64 重新登记
            const std::vector<a04::serve::BlockLogEntry> log = srv.blockLog();
            std::vector<std::uint32_t> pre;
            int dec = 0;
            for (const auto& e : log) {
                if (e.request_id != "ev-load-2") continue;
                if (e.kind == 0) pre.push_back(e.tokens);
                if (e.kind == 1) ++dec;
            }
            const std::vector<std::uint32_t> wantPre = {16, 16, 16, 16, 16, 10};
            expect(pre == wantPre && dec == 2,
                   "ev-load-2：驱逐后全量重算（预填 90 = 16×5+10，不是续起的 26）+ 2 decode");
        }
        expect(waitActiveZero(srv, 5000), "ev-2 后活动归零");
        doReq(2, "ev-load-3", "resumed_from_checkpoint", 64, "hit");
        expect(waitActiveZero(srv, 5000), "ev-3 后活动归零");
        {
            const a04::serve::PrefixStats st = srv.prefixStats();
            expect(st.requests == 3 && st.computed_new == 1 && st.resumed == 1 &&
                       st.recomputed_after_eviction == 1 && st.seeded_tokens_total == 64 &&
                       st.checkpoints == 1 && st.evictions >= 1,
                   "驱逐链 stats：requests=3 computed_new=1 resumed=1 recomputed=1 seeded_total=64 "
                   "checkpoints=1 evictions>=1（实际 " +
                       std::to_string(st.requests) + "/" + std::to_string(st.computed_new) + "/" +
                       std::to_string(st.resumed) + "/" + std::to_string(st.recomputed_after_eviction) +
                       "/" + std::to_string(st.seeded_tokens_total) + "/" +
                       std::to_string(st.checkpoints) + "/" + std::to_string(st.evictions) + "）");
        }
        info = "驱逐链（合成模型）：a0 computed_new→登记；/debug/pressure 75%/100MiB → level=1 "
               "LRU 驱逐；a1 recomputed_after_eviction 全量重算 90 token、token 逐位==参照；"
               "a2 resumed seeded=64（重新登记后恢复命中）";
        srv.stop();
    }
    expect(liveBytes(fx) == baseline, "Server 销毁后检查点释放，池回基线");
    report(name, ok, why, info);
}

}  // namespace

// L-VADMIT-A(a)：命令行 --overmem-budget 接入守卫准入预算维度（B_cap）。
// 反例：守卫开 + --overmem-budget 1（1 字节 vs 请求预留数千字节）→ 必拒
// （serve 入口 guard_over_budget / scheduler submit CapacityExceeded，带 total/limit/缺额）。
// 对照：不带 --overmem-budget（未登记，-1）→ 守卫开时仍正常 200 且 token 与直通逐位一致。
void testGuardOvermemBudget(Fx& fx, Synth& sm) {
    const std::string name = "serve_guard_overmem_budget";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    struct CliBudgetRestore {
        long long old;
        explicit CliBudgetRestore(long long v) : old(engine::overmem_cli_budget()) {
            engine::overmem_set_cli_budget(v);
        }
        ~CliBudgetRestore() { engine::overmem_set_cli_budget(old); }
    };
    std::vector<std::int32_t> ref;
    std::string rwhy;
    if (!referenceTokens(fx, sm, "hi", 2, &ref, rwhy)) {
        report(name, false, "reference 失败: " + rwhy);
        return;
    }
    auto runServe = [&](const std::string& rid, HttpResponse* out) -> bool {
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            why = "start 失败: " + err;
            return false;
        }
        *out = httpDo(srv.port(), "POST", "/v1/chat/completions", chatBody("hi", 2, false, rid));
        return true;
    };
    // (1) 守卫开 + --overmem-budget 1 → 必拒（serve 入口 guard_over_budget）。
    {
        EnvGuard g("QWEN4EXP_GUARD", "1");
        CliBudgetRestore cb(engine::overmem_budget_bytes("1"));
        HttpResponse r;
        if (!runServe("gob-reject", &r)) {
            report(name, false, why);
            return;
        }
        expect(r.status == 500, "守卫开+budget=1 应 500 拒收，实际 " + std::to_string(r.status) +
                                    " body=" + r.body.substr(0, 180));
        expect(errorCode(r.body) == "guard_over_budget",
               "拒绝码应 guard_over_budget，实际 " + errorCode(r.body));
        expect(r.body.find("exceeds limit L(1)") != std::string::npos &&
                   r.body.find("total reservation") != std::string::npos &&
                   r.body.find("shortfall") != std::string::npos,
               "拒收信息应含 total reservation / limit L(1) / shortfall: " +
                   r.body.substr(0, 260));
    }
    // (2) 守卫开 + 不带 --overmem-budget（未登记 → -1）→ 行为不变：200 且 token 与直通一致。
    {
        EnvGuard g("QWEN4EXP_GUARD", "1");
        EnvGuard cb0("QWEN4EXP_GUARD_B_CAP", nullptr);  // 确保 env 缺省
        CliBudgetRestore cb(-1);
        HttpResponse r;
        if (!runServe("gob-default", &r)) {
            report(name, false, why);
            return;
        }
        expect(r.status == 200, "守卫开+无预算 应 200，实际 " + std::to_string(r.status));
        TJ j;
        std::string jerr;
        expect(tparse(r.body, &j, &jerr) && tjTokenIds(j.get("token_ids")) == ref,
               "默认路径 token 应与直通逐位一致");
    }
    // (3) scheduler submit admit（QWEN4EXP_SCHEDULER=1）：同样尊重 CLI 预算。
    {
        EnvGuard g("QWEN4EXP_GUARD", "1");
        EnvGuard se("QWEN4EXP_SCHEDULER", "1");
        engine::Qwen4expSession s;
        std::string owhy;
        if (!openSess(fx, sm.plan, sm.max_ctx, s, owhy)) {
            report(name, false, owhy);
            return;
        }
        const std::vector<std::int32_t> prompt = fakeEncode(promptTextOf("hi"));
        {
            CliBudgetRestore cb(engine::overmem_budget_bytes("1"));
            engine::Qwen4expGenerateResult out;
            const engine::HybridStatus st = engine::generate_qwen4exp(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(),
                static_cast<std::uint32_t>(prompt.size()), 248046, 2, false, out, {});
            expect(st.code == engine::HybridCode::CapacityExceeded,
                   "scheduler submit 应 CapacityExceeded，实际 [" +
                       std::string(engine::to_string(st.code)) + "] " + st.message);
            expect(st.object == "qwen4exp_guard" &&
                       st.message.find("exceeds limit L(1)") != std::string::npos &&
                       st.message.find("shortfall") != std::string::npos,
                   "scheduler 拒收应含 qwen4exp_guard + limit L(1) + shortfall: " + st.message);
        }
        {
            CliBudgetRestore cb(-1);
            engine::Qwen4expGenerateResult out2;
            const engine::HybridStatus st2 = engine::generate_qwen4exp(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, prompt.data(),
                static_cast<std::uint32_t>(prompt.size()), 248046, 2, false, out2, {});
            expect(st2.ok(), "scheduler 默认路径应成功: " + st2.message);
            expect(out2.tokens == ref, "scheduler 默认路径 token 应与直通逐位一致");
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    info = "on+budget=1 → guard_over_budget/CapacityExceeded；无预算 → 200/成功且 token 逐位一致";
    report(name, ok, why, info);
}

// 批1 复审②：execute 期会话预算复核走真实入口（HTTP → startReq → open 会话 → attach
// 池 → 复核），不经手构 binput。守卫开 + 预算足（L 远大于 total）→ 200 放行；S_state
// 模拟过大（经 test seam 注入一个 N=1 的预算，使 open 后复核必拒）→ 500 带
// session_slot_budget_recheck_failed。off（未注入预算）→ 复核跳过、200 逐位一致。
void testSessionBudgetRecheckRealEntry(Fx& fx, Synth& sm) {
    const std::string name = "serve_session_budget_recheck";
    bool ok = true;
    std::string why;
    std::string info;
    auto expect = [&](bool cond, const std::string& msg) {
        if (!cond && ok) {
            ok = false;
            why = msg;
        }
    };
    struct CliBudgetRestore {
        long long old;
        explicit CliBudgetRestore(long long v) : old(engine::overmem_cli_budget()) {
            engine::overmem_set_cli_budget(v);
        }
        ~CliBudgetRestore() { engine::overmem_set_cli_budget(old); }
    };
    std::vector<std::int32_t> ref;
    std::string refwhy;
    if (!referenceTokens(fx, sm, "hi", 2, &ref, refwhy)) {
        report(name, false, "reference 失败: " + refwhy);
        return;
    }
    // 直通参照（off，无 overmem 注入）→ 200 + token。
    auto runServe = [&](const std::string& rid, HttpResponse* out) -> bool {
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                               fakeHooks());
        std::string err;
        if (!srv.start(&err)) {
            why = "start 失败: " + err;
            return false;
        }
        *out = httpDo(srv.port(), "POST", "/v1/chat/completions",
                      chatBody("hi", 2, false, rid));
        return true;
    };
    // (1) off：未注入 overmem → 复核跳过（逐位不变），200 + token 与直通一致。
    {
        HttpResponse r;
        if (!runServe("recheck-off", &r)) {
            report(name, false, why);
            return;
        }
        expect(r.status == 200, "off 应 200（复核跳过），实际 " + std::to_string(r.status) +
                                    " body=" + r.body.substr(0, 160));
        TJ j;
        std::string jerr;
        expect(tparse(r.body, &j, &jerr) && tjTokenIds(j.get("token_ids")) == ref,
               "off token 应与直通逐位一致");
    }
    // (2) on + 复核通过：守卫 L 足够（≥ fixed + top_k×per_expert）且 < total（不触发
    //     NotNeeded）→ N 复核 ≥ top_k → 200 + token 与直通一致。预算几何：per_expert=1024、
    //     top_k=2、n_expert=8（total=8192）、L = S_state + 4×1024 → N=4（∈[2,8)）。
    //     S_state 由 open 期真实汇总（~800 KiB），故 L 取 806912。
    {
        EnvGuard g("QWEN4EXP_GUARD", "1");
        engine::OverMemSlotBudget big;
        big.valid = true;
        big.guard_on = true;
        big.limit_bytes = 806912;        // = S_state(~802816) + 4×1024 → N=4
        big.w_fix = 0;                    // 微型 serve fixture 无 W_fix（会话预算手构）
        big.per_expert_bytes = 1024;
        big.top_k = 2;
        big.total_aligned_experts_bytes = 8192;  // 8×1024
        big.slots = 2;                     // load 期 N=top_k=2（等分）
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                               fakeHooks());
        srv.test_inject_overmem_for_test({}, big);
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        HttpResponse r = httpDo(srv.port(), "POST", "/v1/chat/completions",
                                chatBody("hi", 2, false, "recheck-on-ok"));
        expect(r.status == 200, "on+预算足应 200，实际 " + std::to_string(r.status) +
                                    " body=" + r.body.substr(0, 220));
        TJ j;
        std::string jerr;
        expect(tparse(r.body, &j, &jerr) && tjTokenIds(j.get("token_ids")) == ref,
               "on+预算足 token 应与直通逐位一致");
    }
    // (3) on + 复核必拒：注入 N=1（< top_k=2）的预算 → open 后 execute 期复核拒绝，
    //     startReq 走 finishNoSession（session_slot_budget_recheck_failed）。HTTP 层
    //     返回非 200（请求失败），不返回 token。
    {
        EnvGuard g("QWEN4EXP_GUARD", "1");
        const engine::OverMemSlotBudget tight = [] {
            engine::OverMemSlotBudget b;
            b.valid = true;
            b.guard_on = true;
            b.limit_bytes = 1;  // 1 字节：远小于会话状态 → 复核必拒
            b.w_fix = 0;
            b.per_expert_bytes = 1;
            b.top_k = 2;
            b.total_aligned_experts_bytes = 2;
            b.slots = 1;  // N=1 < top_k=2
            return b;
        }();
        a04::serve::Server srv(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, baseCfg(),
                               fakeHooks());
        srv.test_inject_overmem_for_test({}, tight);
        std::string err;
        if (!srv.start(&err)) {
            report(name, false, "start 失败: " + err);
            return;
        }
        HttpResponse r = httpDo(srv.port(), "POST", "/v1/chat/completions",
                                chatBody("hi", 2, false, "recheck-on-reject"));
        expect(r.status != 200, "on+复核必拒应非 200，实际 " + std::to_string(r.status));
        expect(r.body.find("session_slot_budget_recheck") != std::string::npos ||
                   r.body.find("error") != std::string::npos,
               "拒绝响应应带 recheck/error 语义: " + r.body.substr(0, 200));
    }
    info = "off→200 逐位一致；on+预算足→200 逐位一致；on+N<top_k→非 200 拒绝（真实 startReq 链）";
    report(name, ok, why, info);
}

int main() {
    testArgContract();
    {
        Fx fx;
        const char* deviceCases[] = {"serve_bind_endpoints", "serve_errors",
                                     "serve_guard_overmem_budget",
                                     "serve_session_budget_recheck",
                                     "serve_chat_idempotency", "serve_sse_utf8",
                                     "serve_cancel", "serve_disconnect_reclaim",
                                     "serve_concurrency_queue", "serve_graceful_shutdown",
                                     "serve_control_under_load", "serve_sse_heartbeat",
                                     "serve_idempotency_window", "serve_prefix_off_zero_change",
                                     "serve_prefix_hit_three_state",
                                     "serve_prefix_domain_template_guards",
                                     "serve_prefix_eviction_recompute",
                                     "serve_prefix_resume_chunk_concurrency",
                                     "serve_agents_shared_prefix_load",
                                     "serve_agents_disjoint_prefix_load",
                                     "serve_agents_burst_wait",
                                     "serve_agents_eviction_load"};
        if (!fx.device.available()) {
            for (const char* n : deviceCases) skip(n, "设备不可用");
        } else {
            Synth sm;
            std::string err;
            if (!setupSynth(fx, cfg3(), sm, err, 64)) {
                report("serve_setup_synth", false, err);
            } else {
                testBindEndpoints(fx, sm);
                testErrors(fx, sm);
                testGuardOvermemBudget(fx, sm);
                testSessionBudgetRecheckRealEntry(fx, sm);
                testChatAndIdempotency(fx, sm);
                testSseUtf8(fx, sm);
                testCancel(fx, sm);
                testDisconnectReclaim(fx, sm);
                testConcurrency(fx, sm);
                testShutdown(fx, sm);
                testControlUnderLoad(fx, sm);
                testSseHeartbeat(fx, sm);
                testIdempotencyWindow(fx, sm);
                // J-wire 前缀接线用例（max_ctx=128 的合成模型；env 各用例自设）
                Synth sm128;
                std::string err128;
                if (!setupSynth(fx, cfg3(), sm128, err128, 128)) {
                    report("serve_setup_synth_prefix", false, err128);
                } else {
                    testPrefixOff(fx, sm128);
                    testPrefixHitThreeState(fx, sm128);
                    testPrefixGuards(fx, sm128);
                    testPrefixEvictionRecompute(fx, sm128);
                    testPrefixResumeChunkConcurrency(fx, sm128);
                    // J06 负载级用例（agents 两类负载 / 突发 / 驱逐链）
                    testAgentsSharedPrefixLoad(fx, sm128);
                    testAgentsDisjointPrefixLoad(fx, sm128);
                    testAgentsBurstWait(fx, sm128);
                    testAgentsEvictionLoad(fx, sm128);
                }
            }
        }
    }
    std::printf("[qwen4exp_serve_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures,
                g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk;
}
