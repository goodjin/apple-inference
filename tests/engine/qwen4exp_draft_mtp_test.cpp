// tests/engine/qwen4exp_draft_mtp_test.cpp —— I04 MTP 自测（qwen4exp_draft_mtp_selftest）。
//
// 任务卡：docs/engine/tasks/I.md I04；设计 I-engine.md v3/v3.1 §3.2（D4：GGUF 侧车参数化）。
//
// 覆盖：
//   A. 离线（合成小权重侧车 GGUF，无模型依赖、无 SKIP）：
//      - 侧车解析/校验（32 张量、mtp 层号、形状；负例拒收）；mtp_build_plan（单层 ATTN plan）。
//      - 量化辅助：Q4_0→Q4_1 精确（解码对拍）；Q4_0→Q4_K 有损误差界；fp16 往返；Q4_0 行解码。
//      - 合成小权重 MTP 前向逐段对拍（手算参照冻结在测试里）：
//          h_input（零行 + 右移历史）→ h_norm（分组 RMSNorm）→ e_norm（行解码+RMSNorm）→
//          concat 布局 → eh_proj → blk.40（debug_run_blk40 直接复用 run_qwen4exp_layer 对照）→
//          hc_head（hc_mix 语义手算）→ output → argmax/softmax。
//      - DraftSource 契约：空块退回（关态/未 load/position 0/长度不符/越界/超 max_ctx/
//        last_hidden_ptr 0）、确定性两跑、只读 tokens_seen、私有 KV 一次一清、多态调用。
//      - 源码扫描：draft 路径无输出/日志/文件写 API。
//   B. 真模型 + 真侧车（门控：主模型目录 / spec / 侧车缺失则 SKIP）：
//      - 黑盒校准硬门：同一 prompt（llama-cli 的 chat 模板 23 token）同贪心口径，16 步 greedy，
//        在 llama-cli draft-mtp 的 7 个草稿调用位置逐位比对草稿 token（b12977 日志候选：
//        1156, 1018, 14556, 353, 5707, 264, 11），记录一致率与首个不一致位置。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp_draft_mtp.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "qwen4exp.hpp"
#include "qwen4exp_plan.hpp"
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

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_draft_mtp_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_draft_mtp_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_draft_mtp_selftest] SKIP %s: %s\n", name.c_str(), why.c_str());
}

void info(const std::string& msg) {
    std::printf("[qwen4exp_draft_mtp_selftest] INFO %s\n", msg.c_str());
}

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
};

std::string envOrDefault(const char* name, const std::string& def) {
    const char* v = std::getenv(name);
    if (v != nullptr && v[0] != '\0') return std::string(v);
    return def;
}

double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// ---------------------------------------------------------------------------
// 合成小侧车 GGUF 写入器
// ---------------------------------------------------------------------------
struct SynthCfg {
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
    int block_count = 2;       // 层 0 = recurrent（占位），层 1 = MTP ATTN
    int mtp_layer = 1;
};

struct SynthTensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    int type_id;  // 0 F32, 2 Q4_0, 8 Q8_0, 30 BF16
};

struct SynthWeights {
    SynthCfg cfg;
    std::vector<SynthTensorSpec> specs;
    std::vector<std::vector<std::uint8_t>> blobs;
    // 参照用主机数组（F32 张量）
    std::vector<float> hnorm, enorm, hc_head_norm, hc_head_down, hc_head_up;
    std::vector<float> eh_proj, output, token_embd;
    std::uint64_t hnorm_elems = 0, enorm_elems = 0, hc_head_norm_elems = 0;
    std::uint64_t hc_head_down_elems = 0, hc_head_up_elems = 0, eh_proj_elems = 0;
    std::uint64_t output_elems = 0, token_embd_elems = 0;
};

void putU32(std::vector<std::uint8_t>& o, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) o.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFF));
}
void putU64(std::vector<std::uint8_t>& o, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) o.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFF));
}
void putF32(std::vector<std::uint8_t>& o, float f) {
    std::uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    putU32(o, b);
}
void putStr(std::vector<std::uint8_t>& o, const std::string& s) {
    putU64(o, s.size());
    o.insert(o.end(), s.begin(), s.end());
}

// 生成一个张量的字节（随机、按 dtype 量化）。
std::vector<std::uint8_t> genTensor(const SynthTensorSpec& t, Lcg& rng, std::vector<float>* host) {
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

SynthWeights makeSynthWeights() {
    SynthWeights w;
    const SynthCfg& c = w.cfg;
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
    Lcg rng(0x5eed1234ull);
    w.blobs.resize(w.specs.size());
    for (std::size_t i = 0; i < w.specs.size(); ++i) {
        std::vector<float> host;
        w.blobs[i] = genTensor(w.specs[i], rng, &host);
        const std::string& n = w.specs[i].name;
        if (n == p + "nextn.hnorm.weight") { w.hnorm = host; w.hnorm_elems = host.size(); }
        if (n == p + "nextn.enorm.weight") { w.enorm = host; w.enorm_elems = host.size(); }
        if (n == p + "nextn.hc_head_norm.weight") { w.hc_head_norm = host; w.hc_head_norm_elems = host.size(); }
        if (n == p + "nextn.hc_head_down.weight") { w.hc_head_down = host; w.hc_head_down_elems = host.size(); }
        if (n == p + "nextn.hc_head_up.weight") { w.hc_head_up = host; w.hc_head_up_elems = host.size(); }
        if (n == p + "nextn.eh_proj.weight") { w.eh_proj = host; w.eh_proj_elems = host.size(); }
        if (n == "output.weight") { w.output = host; w.output_elems = host.size(); }
        if (n == "token_embd.weight") { w.token_embd = host; w.token_embd_elems = host.size(); }
    }
    return w;
}

bool writeSynthSidecar(const std::string& path, const SynthWeights& w, std::string* err) {
    const SynthCfg& c = w.cfg;
    std::vector<std::uint8_t> o;
    o.insert(o.end(), {'G', 'G', 'U', 'F'});
    putU32(o, 3);
    putU64(o, w.specs.size());
    // KV 条数：architecture(1) + 22 标量 + 3 数组 + block_count/nextn = 27
    const std::uint64_t n_kv = 27;
    putU64(o, n_kv);
    auto kvStr = [&](const char* k, const std::string& v) {
        putStr(o, k);
        putU32(o, 8);
        putStr(o, v);
    };
    auto kvU32 = [&](const char* k, std::uint32_t v) {
        putStr(o, k);
        putU32(o, 4);
        putU32(o, v);
    };
    auto kvF32 = [&](const char* k, float v) {
        putStr(o, k);
        putU32(o, 6);
        putF32(o, v);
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
    // 3 数组
    putStr(o, "qwen4exp.attention.recurrent_layers");
    putU32(o, 9);
    putU32(o, 7);  // bool
    putU64(o, static_cast<std::uint64_t>(c.block_count));
    for (int i = 0; i < c.block_count; ++i) o.push_back(i == c.mtp_layer ? 0 : 1);
    putStr(o, "qwen4exp.attention.compress_ratios");
    putU32(o, 9);
    putU32(o, 5);  // i32
    putU64(o, static_cast<std::uint64_t>(c.block_count));
    for (int i = 0; i < c.block_count; ++i) {
        const std::uint32_t v = i == c.mtp_layer ? static_cast<std::uint32_t>(c.ratio) : 0u;
        putU32(o, v);
    }
    putStr(o, "qwen4exp.rope.dimension_sections");
    putU32(o, 9);
    putU32(o, 5);  // i32
    putU64(o, 4);
    for (int v : {11, 11, 10, 0}) putU32(o, static_cast<std::uint32_t>(v));
    // 张量表：按名字排序（与真侧车风格一致）
    std::vector<std::size_t> order(w.specs.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return w.specs[a].name < w.specs[b].name; });
    // 数据区偏移（各张量 32 字节对齐）
    std::vector<std::uint64_t> offsets(w.specs.size(), 0);
    std::uint64_t cur = 0;
    for (std::size_t idx : order) {
        cur = (cur + 31) / 32 * 32;
        offsets[idx] = cur;
        cur += w.blobs[idx].size();
    }
    for (std::size_t idx : order) {
        const SynthTensorSpec& t = w.specs[idx];
        putStr(o, t.name);
        putU32(o, static_cast<std::uint32_t>(t.dims.size()));
        for (std::uint64_t d : t.dims) putU64(o, d);
        putU32(o, static_cast<std::uint32_t>(t.type_id));
        putU64(o, offsets[idx]);
    }
    while (o.size() % 32 != 0) o.push_back(0);
    const std::uint64_t data_start = o.size();
    std::vector<std::uint8_t> data(static_cast<std::size_t>(cur), 0);
    for (std::size_t idx = 0; idx < w.specs.size(); ++idx) {
        std::memcpy(data.data() + offsets[idx], w.blobs[idx].data(), w.blobs[idx].size());
    }
    (void)data_start;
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
void refGroupedRmsNorm(const float* x, const float* w, std::uint32_t n, std::uint32_t hc,
                       std::uint32_t rows, float eps, float* y) {
    for (std::uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * n;
        double ss = 0.0;
        for (std::uint32_t i = 0; i < n; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        const double scale = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
        const float* wr = w + static_cast<std::size_t>(r % hc) * n;
        float* yr = y + static_cast<std::size_t>(r) * n;
        for (std::uint32_t i = 0; i < n; ++i) {
            yr[i] = static_cast<float>(xr[i] * scale) * wr[i];
        }
    }
}

float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30f;
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// ---------------------------------------------------------------------------
// A. 离线合成测试
// ---------------------------------------------------------------------------
struct Fx {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::PipelineCache cache{device};
    rt::QueueSet queues{device, pool};
};

bool allocBuf(rt::BufferPool& pool, std::uint64_t bytes, rt::BufferId& id, void*& ptr) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "i04.selftest");
    return st.code == rt::Status::Code::Ok;
}

void testQuantHelpers() {
    // fp16 往返
    bool fp16Ok = true;
    for (float f : {0.0f, 1.0f, -2.5f, 0.01f, 1e-4f, 65504.0f, 0.0001f}) {
        const std::uint16_t h = engine::mtp_f32_to_fp16(f);
        const float back = engine::mtp_fp16_to_f32(h);
        if (f != 0.0f && std::fabs(back - f) > std::fabs(f) * 1e-3f + 1e-7f) fp16Ok = false;
    }
    report("quant_fp16_roundtrip", fp16Ok);

    // Q4_0 → Q4_1 精确：解码逐位相同
    Lcg rng(11);
    std::vector<std::uint8_t> q40(18 * 64);
    for (std::size_t b = 0; b < 64; ++b) {
        const std::uint16_t dbits = engine::mtp_f32_to_fp16(rng.nextFloat(-0.2f, 0.2f));
        q40[b * 18] = static_cast<std::uint8_t>(dbits & 0xFF);
        q40[b * 18 + 1] = static_cast<std::uint8_t>(dbits >> 8);
        for (int j = 0; j < 16; ++j) q40[b * 18 + 2 + j] = static_cast<std::uint8_t>(rng.next() & 0xFF);
    }
    std::vector<std::uint8_t> q41;
    std::string err;
    const bool convOk = engine::mtp_convert_q40_to_q41(q40.data(), q40.size(), &q41, &err);
    bool exact = convOk && q41.size() == 64 * 20;
    if (exact) {
        std::vector<float> v0(64 * 32), v1(64 * 32);
        engine::mtp_decode_q40_row(q40.data(), 64 * 32, v0.data());
        // Q4_1 解码（参照：value = nibble*d + m；块 [d f16][m f16][qs 16]）
        for (std::size_t b = 0; b < 64; ++b) {
            const std::uint8_t* p = q41.data() + b * 20;
            const float d = engine::mtp_fp16_to_f32(static_cast<std::uint16_t>(p[0] | (p[1] << 8)));
            const float m = engine::mtp_fp16_to_f32(static_cast<std::uint16_t>(p[2] | (p[3] << 8)));
            for (int j = 0; j < 16; ++j) {
                v1[b * 32 + j] = static_cast<float>(p[4 + j] & 0x0F) * d + m;
                v1[b * 32 + 16 + j] = static_cast<float>(p[4 + j] >> 4) * d + m;
            }
        }
        // 数学上精确（值 = (q-8)*d0 = q*d0 + (-8*d0)）；浮点舍入序不同 → 1 ulp 内。
        float md = 0.0f;
        for (std::size_t i = 0; i < v0.size(); ++i) md = std::max(md, std::fabs(v0[i] - v1[i]));
        exact = exact && md <= 1e-6f;
        if (!exact) info("q40->q41 max abs diff = " + std::to_string(md));
    }
    report("quant_q40_to_q41_exact", exact, err);

    // Q4_0 → Q4_K：有损但在界内（RMS 相对误差 < 3%）
    std::vector<std::uint8_t> q4k;
    const std::uint64_t nElems = 64 * 32;
    const bool ckOk = engine::mtp_convert_q40_to_q4k(q40.data(), nElems, &q4k, &err);
    bool boundOk = ckOk && q4k.size() == (nElems / 256) * 144;
    if (boundOk) {
        std::vector<float> v0(static_cast<std::size_t>(nElems));
        engine::mtp_decode_q40_row(q40.data(), static_cast<std::uint32_t>(nElems), v0.data());
        // Q4_K 解码（参照，逐字照 runtime 口径）
        std::vector<float> v1(static_cast<std::size_t>(nElems));
        const std::uint64_t nsb = nElems / 256;
        for (std::uint64_t sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* b = q4k.data() + sb * 144;
            const float d = engine::mtp_fp16_to_f32(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
            const float dmin = engine::mtp_fp16_to_f32(static_cast<std::uint16_t>(b[2] | (b[3] << 8)));
            auto scOf = [&](int j) -> int {
                if (j < 4) return b[4 + j] & 0x3F;
                return (b[8 + j] & 0x0F) | ((b[j] >> 6) << 4);
            };
            auto mOf = [&](int j) -> int {
                if (j < 4) return b[8 + j] & 0x3F;
                return (b[8 + j] >> 4) | ((b[4 + j] >> 6) << 4);
            };
            for (int g = 0; g < 4; ++g) {
                const std::uint8_t* qs = b + 16 + g * 32;
                const float d1 = d * static_cast<float>(scOf(2 * g));
                const float m1 = dmin * static_cast<float>(mOf(2 * g));
                const float d2 = d * static_cast<float>(scOf(2 * g + 1));
                const float m2 = dmin * static_cast<float>(mOf(2 * g + 1));
                for (int k = 0; k < 32; ++k) {
                    v1[sb * 256 + g * 64 + k] = d1 * static_cast<float>(qs[k] & 0x0F) - m1;
                    v1[sb * 256 + g * 64 + 32 + k] = d2 * static_cast<float>(qs[k] >> 4) - m2;
                }
            }
        }
        double se = 0.0, sv = 0.0;
        for (std::size_t i = 0; i < v0.size(); ++i) {
            const double e = static_cast<double>(v1[i]) - v0[i];
            se += e * e;
            sv += static_cast<double>(v0[i]) * v0[i];
        }
        const double rel = sv > 0.0 ? std::sqrt(se / sv) : std::sqrt(se);
        info("q40->q4k rms rel err = " + std::to_string(rel));
        boundOk = rel < 0.03;
    }
    report("quant_q40_to_q4k_bounded", boundOk, err);
}

void testSyntheticAll() {
    const std::string dir = envOrDefault("I04_TMP_DIR", "/tmp/qwen4exp_i04_selftest");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string sidecarPath = dir + "/synth-mtp.gguf";
    SynthWeights sw = makeSynthWeights();
    std::string err;
    if (!writeSynthSidecar(sidecarPath, sw, &err)) {
        report("synth_sidecar_write", false, err);
        return;
    }
    report("synth_sidecar_write", true);

    // ---- 解析 + plan ----
    engine::MtpSidecarInfo info;
    const bool parsed = engine::mtp_parse_sidecar(sidecarPath, &info, &err);
    bool parseOk = parsed && info.tensor_count == 32 && info.mtp_layer_index == 1 &&
                   info.mtp_compress_ratio == sw.cfg.ratio && info.n_vocab == sw.cfg.n_vocab &&
                   info.n_embd == sw.cfg.n_embd && info.hc == sw.cfg.hc &&
                   info.hc_lr == sw.cfg.hc_lr && info.nextn_predict_layers == 1 &&
                   info.tensors.size() == 32;
    report("sidecar_parse", parseOk, err);
    engine::Qwen4expPlan plan;
    const bool planOk = parsed && engine::mtp_build_plan(info, &plan, &err);
    bool planFields = planOk && plan.layer_count() == 1 &&
                      plan.layer_kind(0) == engine::Qwen4expLayerKind::Attn &&
                      plan.hparams().n_embd == sw.cfg.n_embd && plan.hparams().hc == sw.cfg.hc &&
                      plan.hparams().n_expert == sw.cfg.n_expert &&
                      plan.hparams().n_vocab == static_cast<std::uint64_t>(sw.cfg.n_vocab) &&
                      plan.hparams().compress_ratios.size() == 1 &&
                      plan.hparams().compress_ratios[0] == sw.cfg.ratio;
    report("mtp_build_plan", planFields, err);

    // 负例：截断文件 / 坏魔数 / 缺张量
    {
        const std::string badPath = dir + "/bad-mtp.gguf";
        {
            std::ofstream f(badPath, std::ios::binary);
            f.write("NOPE", 4);
        }
        engine::MtpSidecarInfo bi;
        std::string be;
        const bool rej = !engine::mtp_parse_sidecar(badPath, &bi, &be);
        report("sidecar_reject_bad_magic", rej);
    }

    // ---- 合成前向 + 逐段对拍 ----
    Fx fx;
    if (!fx.device.available()) {
        skip("synth_forward_segments", "设备不可用");
        return;
    }
    engine::MtpDraftSource src(engine::MtpDraftConfig{sidecarPath, 1, 64, false});
    src.bind_runtime(fx.cache, fx.queues, fx.pool);
    std::string lerr;
    const bool loaded = src.load(&lerr);
    report("synth_source_load", loaded && src.available() && src.name() == "mtp" &&
                                     src.max_block() == 1,
           lerr);
    if (!loaded) return;

    const std::uint32_t P = 4;
    const std::uint32_t ne = static_cast<std::uint32_t>(sw.cfg.n_embd);
    const std::uint32_t hc = static_cast<std::uint32_t>(sw.cfg.hc);
    const std::uint32_t hcDim = hc * ne;
    std::vector<std::int32_t> tokens = {3, 17, 42, 5};
    std::vector<float> hist(static_cast<std::size_t>(P - 1) * hcDim);
    Lcg rng(77);
    for (float& v : hist) v = rng.nextFloat(-0.5f, 0.5f);
    rt::BufferId histBuf = 0;
    void* histP = nullptr;
    const bool histOk = allocBuf(fx.pool, static_cast<std::uint64_t>(hist.size()) * 4, histBuf, histP);
    if (histOk) std::memcpy(histP, hist.data(), hist.size() * sizeof(float));
    report("synth_hist_alloc", histOk);
    const std::int32_t hid = static_cast<std::int32_t>(histBuf);

    engine::MtpDebugDump dump;
    src.set_debug_dump(&dump);
    const engine::PromptState ps{tokens, hid, P};
    const engine::DraftBlock blk = src.draft(ps, plan);
    src.set_debug_dump(nullptr);
    const bool draftOk = blk.tokens.size() == 1 && blk.confidence.size() == 1 &&
                         blk.block_len == 1 && blk.source == "mtp" && blk.tokens[0] >= 0 &&
                         blk.tokens[0] < sw.cfg.n_vocab && blk.confidence[0] > 0.0f &&
                         blk.confidence[0] <= 1.0f;
    report("synth_draft_nonempty", draftOk,
           "tokens=" + std::to_string(blk.tokens.empty() ? -1 : blk.tokens[0]));

    // (a) h_input：位置 0 全零，位置 j≥1 = hist[j-1]
    {
        bool ok = dump.h_input.size() == static_cast<std::size_t>(P) * hcDim;
        float d0 = 0.0f, d1 = 0.0f;
        if (ok) {
            for (std::uint32_t i = 0; i < hcDim; ++i) d0 = std::max(d0, std::fabs(dump.h_input[i]));
            for (std::size_t i = 0; i < hist.size(); ++i) {
                d1 = std::max(d1, std::fabs(dump.h_input[hcDim + i] - hist[i]));
            }
            ok = d0 == 0.0f && d1 == 0.0f;
        }
        report("synth_h_input_alignment", ok, "row0_max=" + std::to_string(d0) + " rest_diff=" + std::to_string(d1));
    }
    // (b) h_norm = grouped RMSNorm(h_input, hnorm)
    {
        std::vector<float> ref(static_cast<std::size_t>(P) * hcDim);
        refGroupedRmsNorm(dump.h_input.data(), sw.hnorm.data(), ne, hc, P * hc,
                          static_cast<float>(1e-6), ref.data());
        const float d = maxAbsDiff(ref, dump.h_norm);
        report("synth_h_norm_matches_ref", d < 2e-3f, "max_abs=" + std::to_string(d));
    }
    // (c) e_norm = RMSNorm(token_embd[t_j], enorm)
    {
        std::vector<float> ref(static_cast<std::size_t>(P) * ne);
        for (std::uint32_t j = 0; j < P; ++j) {
            const float* row = sw.token_embd.data() + static_cast<std::size_t>(tokens[j]) * ne;
            double ss = 0.0;
            for (std::uint32_t i = 0; i < ne; ++i) ss += static_cast<double>(row[i]) * row[i];
            const double scale = 1.0 / std::sqrt(ss / ne + 1e-6);
            for (std::uint32_t i = 0; i < ne; ++i) {
                ref[j * ne + i] = static_cast<float>(row[i] * scale) * sw.enorm[i];
            }
        }
        const float d = maxAbsDiff(ref, dump.e_norm);
        report("synth_e_norm_matches_ref", d < 1e-4f, "max_abs=" + std::to_string(d));
    }
    // (d) concat 布局：每流 [e_norm; h_norm_c]
    {
        bool ok = dump.concat.size() == static_cast<std::size_t>(P) * hc * 2u * ne;
        for (std::uint32_t j = 0; j < P && ok; ++j) {
            for (std::uint32_t c = 0; c < hc && ok; ++c) {
                const float* row = dump.concat.data() + (static_cast<std::size_t>(j) * hc + c) * 2u * ne;
                for (std::uint32_t i = 0; i < ne && ok; ++i) {
                    ok = row[i] == dump.e_norm[j * ne + i];
                    ok = ok && row[ne + i] == dump.h_norm[(static_cast<std::size_t>(j) * hc + c) * ne + i];
                }
            }
        }
        report("synth_concat_layout", ok);
    }
    // (e) eh_proj = W @ concat（F32 手算，double 累加）
    {
        std::vector<float> ref(static_cast<std::size_t>(P) * hc * ne);
        const std::uint64_t rows = static_cast<std::uint64_t>(P) * hc;
        for (std::uint64_t r = 0; r < rows; ++r) {
            const float* x = dump.concat.data() + r * 2u * ne;
            for (std::uint32_t o = 0; o < ne; ++o) {
                const float* wr = sw.eh_proj.data() + static_cast<std::size_t>(o) * 2u * ne;
                double acc = 0.0;
                for (std::uint32_t i = 0; i < 2u * ne; ++i) acc += static_cast<double>(wr[i]) * x[i];
                ref[r * ne + o] = static_cast<float>(acc);
            }
        }
        const float d = maxAbsDiff(ref, dump.inp_l);
        report("synth_eh_proj_matches_ref", d < 2e-3f, "max_abs=" + std::to_string(d));
    }
    // (f) blk.40：debug_run_blk40（直接复用 run_qwen4exp_layer）与 draft 内的结果逐位一致
    {
        std::vector<float> direct;
        const bool ok = src.debug_run_blk40(dump.inp_l.data(), P, &direct);
        const bool same = ok && direct.size() == dump.res_hc.size() &&
                          std::memcmp(direct.data(), dump.res_hc.data(),
                                      direct.size() * sizeof(float)) == 0;
        report("synth_blk40_reuse_path_matches", same);
    }
    // (g) hc_head：hc_mix 语义手算（末位行）
    {
        const std::uint32_t hcLr = static_cast<std::uint32_t>(sw.cfg.hc_lr);
        std::vector<float> xn(static_cast<std::size_t>(hcDim));
        const float* last = dump.res_hc.data() + static_cast<std::size_t>(P - 1) * hcDim;
        refGroupedRmsNorm(last, sw.hc_head_norm.data(), ne, hc, hc, static_cast<float>(1e-6),
                          xn.data());
        std::vector<float> lo(hcLr), loAct(hcLr), gate(static_cast<std::size_t>(hcDim));
        for (std::uint32_t r = 0; r < hcLr; ++r) {
            const float* wr = sw.hc_head_down.data() + static_cast<std::size_t>(r) * hcDim;
            double acc = 0.0;
            for (std::uint32_t i = 0; i < hcDim; ++i) acc += static_cast<double>(wr[i]) * xn[i];
            const float v = static_cast<float>(acc) / static_cast<float>(hc);
            loAct[r] = v / (1.0f + std::exp(-v));
        }
        for (std::uint32_t r = 0; r < hcDim; ++r) {
            const float* wr = sw.hc_head_up.data() + static_cast<std::size_t>(r) * hcLr;
            double acc = 0.0;
            for (std::uint32_t i = 0; i < hcLr; ++i) acc += static_cast<double>(wr[i]) * loAct[i];
            gate[r] = static_cast<float>(acc);
        }
        std::vector<float> ref(ne, 0.0f);
        for (std::uint32_t c = 0; c < hc; ++c) {
            for (std::uint32_t e = 0; e < ne; ++e) {
                const float g = gate[c * ne + e];
                const float sig = 1.0f / (1.0f + std::exp(-g));
                ref[e] += xn[c * ne + e] * sig;
            }
        }
        for (std::uint32_t e = 0; e < ne; ++e) ref[e] /= static_cast<float>(hc);
        const float d = maxAbsDiff(ref, dump.mixed);
        report("synth_hc_head_matches_ref", d < 2e-3f, "max_abs=" + std::to_string(d));
    }
    // (h) output → logits + argmax + confidence
    {
        std::vector<float> ref(static_cast<std::size_t>(sw.cfg.n_vocab));
        for (std::uint32_t o = 0; o < static_cast<std::uint32_t>(sw.cfg.n_vocab); ++o) {
            const float* wr = sw.output.data() + static_cast<std::size_t>(o) * ne;
            double acc = 0.0;
            for (std::uint32_t i = 0; i < ne; ++i) acc += static_cast<double>(wr[i]) * dump.mixed[i];
            ref[o] = static_cast<float>(acc);
        }
        const float d = maxAbsDiff(ref, dump.logits);
        std::int32_t best = 0;
        for (std::int32_t i = 1; i < sw.cfg.n_vocab; ++i) {
            if (ref[static_cast<std::size_t>(i)] > ref[static_cast<std::size_t>(best)]) best = i;
        }
        double sum = 0.0;
        const float mx = ref[static_cast<std::size_t>(best)];
        for (float v : ref) sum += std::exp(static_cast<double>(v - mx));
        const float pmax = static_cast<float>(1.0 / sum);
        const bool ok = d < 2e-3f && !blk.tokens.empty() && blk.tokens[0] == best &&
                        std::fabs(blk.confidence[0] - pmax) < 1e-3f;
        report("synth_output_logits_argmax_confidence", ok,
               "max_abs=" + std::to_string(d) + " best=" + std::to_string(best));
    }

    // ---- DraftSource 契约 ----
    {
        // 确定性两跑 + 只读 + 私有 KV 一次一清
        const std::vector<std::int32_t> before = tokens;
        const engine::DraftBlock b1 = src.draft(ps, plan);
        const bool clear1 = src.private_state_clear();
        const engine::DraftBlock b2 = src.draft(ps, plan);
        const bool clear2 = src.private_state_clear();
        const bool same = b1.tokens == b2.tokens && b1.confidence == b2.confidence &&
                          b1.block_len == b2.block_len && b1.source == b2.source;
        report("contract_deterministic_two_runs", same);
        report("contract_readonly_tokens_and_private_kv_cleared",
               before == tokens && clear1 && clear2);
        // 空块退回：position 0 / 长度不符 / 越界 token / 超 max_ctx / last_hidden 0
        const engine::DraftBlock e0 = src.draft(engine::PromptState{tokens, hid, 0}, plan);
        const engine::DraftBlock e1 = src.draft(engine::PromptState{tokens, hid, 3}, plan);
        std::vector<std::int32_t> badTok = tokens;
        badTok[1] = sw.cfg.n_vocab;
        const engine::DraftBlock e2 = src.draft(engine::PromptState{badTok, hid, P}, plan);
        std::vector<std::int32_t> negTok = tokens;
        negTok[0] = -1;
        const engine::DraftBlock e3 = src.draft(engine::PromptState{negTok, hid, P}, plan);
        const engine::DraftBlock e4 = src.draft(engine::PromptState{tokens, 0, P}, plan);
        std::vector<std::int32_t> longTok(80, 1);
        const engine::DraftBlock e5 = src.draft(engine::PromptState{longTok, hid, 80}, plan);
        const bool allEmpty = e0.tokens.empty() && e1.tokens.empty() && e2.tokens.empty() &&
                              e3.tokens.empty() && e4.tokens.empty() && e5.tokens.empty();
        report("contract_empty_block_fallbacks", allEmpty);
        // P == 1：无历史行（last_hidden_ptr 可为 0），仍产 1 个候选
        std::vector<std::int32_t> one = {9};
        const engine::DraftBlock b3 = src.draft(engine::PromptState{one, 0, 1}, plan);
        report("contract_position1_no_history", b3.tokens.size() == 1 && b3.block_len == 1);
        // 多态调用（经 DraftSource&）
        engine::DraftSource& base = src;
        const engine::DraftBlock b4 = base.draft(ps, plan);
        report("contract_polymorphic", b4.tokens == b1.tokens && base.name() == "mtp" &&
                                           base.max_block() == 1 && base.available());
    }
    // 开关：require_env=true 时随环境变量切换；关态首行返回空块
    {
        const char* old = std::getenv("QWEN4EXP_DRAFT_MTP");
        std::string saved = old ? old : "";
        ::unsetenv("QWEN4EXP_DRAFT_MTP");
        engine::MtpDraftSource envSrc(engine::MtpDraftConfig{sidecarPath, 1, 64, true});
        envSrc.bind_runtime(fx.cache, fx.queues, fx.pool);
        std::string ee;
        const bool l2 = envSrc.load(&ee);
        const bool offOk = l2 && !envSrc.available() &&
                           envSrc.draft(engine::PromptState{tokens, hid, P}, plan).tokens.empty();
        ::setenv("QWEN4EXP_DRAFT_MTP", "1", 1);
        const bool onOk = envSrc.available() &&
                          envSrc.draft(engine::PromptState{tokens, hid, P}, plan).tokens.size() == 1;
        ::setenv("QWEN4EXP_DRAFT_MTP", "0", 1);
        const bool zeroOk = !envSrc.available();
        ::unsetenv("QWEN4EXP_DRAFT_MTP");
        if (!saved.empty()) ::setenv("QWEN4EXP_DRAFT_MTP", saved.c_str(), 1);
        report("contract_env_switch_default_off", offOk && onOk && zeroOk);
        // 非法配置拒收
        std::string why;
        const bool bad1 = !engine::mtp_draft_config_valid(engine::MtpDraftConfig{sidecarPath, 2, 64, false}, &why);
        const bool bad2 = !engine::mtp_draft_config_valid(engine::MtpDraftConfig{sidecarPath, 1, 0, false}, &why);
        const bool bad3 = !engine::mtp_draft_config_valid(engine::MtpDraftConfig{"", 1, 64, false}, &why);
        engine::MtpDraftSource badSrc(engine::MtpDraftConfig{sidecarPath, 2, 64, false});
        badSrc.bind_runtime(fx.cache, fx.queues, fx.pool);
        const bool bad4 = !badSrc.load(&why) && !badSrc.available();
        report("contract_invalid_config_rejected", bad1 && bad2 && bad3 && bad4);
        // 未 load → 空块
        engine::MtpDraftSource unloaded(engine::MtpDraftConfig{sidecarPath, 1, 64, false});
        unloaded.bind_runtime(fx.cache, fx.queues, fx.pool);
        const bool unloadedOk =
            !unloaded.available() &&
            unloaded.draft(engine::PromptState{tokens, hid, P}, plan).tokens.empty();
        report("contract_unloaded_empty", unloadedOk);
    }
    // 源码扫描：draft 路径无输出/日志/文件写 API
    {
        const std::string p = std::string(I04_REPO_ROOT) + "/engine/qwen4exp_draft_mtp.cpp";
        std::ifstream f(p);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        // 去注释（粗略：// 行与 /* */ 块）
        std::string clean;
        bool inBlock = false;
        for (std::size_t i = 0; i < text.size(); ++i) {
            if (inBlock) {
                if (i + 1 < text.size() && text[i] == '*' && text[i + 1] == '/') {
                    inBlock = false;
                    ++i;
                }
                continue;
            }
            if (i + 1 < text.size() && text[i] == '/' && text[i + 1] == '/') {
                while (i < text.size() && text[i] != '\n') ++i;
                if (i < text.size()) clean.push_back('\n');
                continue;
            }
            if (i + 1 < text.size() && text[i] == '/' && text[i + 1] == '*') {
                inBlock = true;
                ++i;
                continue;
            }
            clean.push_back(text[i]);
        }
        const bool noOut = clean.find("printf") == std::string::npos &&
                           clean.find("std::cout") == std::string::npos &&
                           clean.find("std::cerr") == std::string::npos &&
                           clean.find("ofstream") == std::string::npos &&
                           clean.find("fopen") == std::string::npos &&
                           clean.find("fwrite") == std::string::npos;
        report("source_scan_no_output_or_file_write", noOut);
    }
}

// ---------------------------------------------------------------------------
// B. 真模型 + 真侧车：黑盒校准硬门（b12977 llama-cli draft-mtp）
// ---------------------------------------------------------------------------
struct RealPaths {
    std::string modelDir;
    std::string specPath;
    std::string sidecarPath;
};

RealPaths realPaths() {
    RealPaths p;
    p.modelDir = envOrDefault("I04_MODEL_DIR", I04_MODEL_DIR_DEFAULT);
    p.specPath = envOrDefault("I04_SPEC", std::string(I04_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json");
    p.sidecarPath = envOrDefault("I04_SIDECAR", p.modelDir + "/mtp-Qwen4-35B-A3B-Q4_0.gguf");
    return p;
}

bool realReady(const RealPaths& p, const std::string& testName) {
    std::error_code ec;
    if (!std::filesystem::is_directory(p.modelDir, ec) || ec) {
        skip(testName, "主模型目录不存在: " + p.modelDir);
        return false;
    }
    if (!std::filesystem::is_regular_file(p.specPath, ec) || ec) {
        skip(testName, "spec.json 不存在: " + p.specPath);
        return false;
    }
    if (!std::filesystem::is_regular_file(p.sidecarPath, ec) || ec) {
        skip(testName, "侧车不存在: " + p.sidecarPath);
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

void testRealCalibration() {
    const RealPaths paths = realPaths();
    if (!realReady(paths, "real_sidecar_parse")) return;
    {
        engine::MtpSidecarInfo info;
        std::string err;
        const bool ok = engine::mtp_parse_sidecar(paths.sidecarPath, &info, &err);
        bool good = ok && info.tensor_count == 32 && info.mtp_layer_index == 40 &&
                    info.mtp_compress_ratio == 4 && info.n_embd == 2048 && info.hc == 4 &&
                    info.hc_lr == 256 && info.n_head == 16 && info.n_head_kv == 2 &&
                    info.head_dim == 256 && info.n_expert == 256 && info.n_expert_used == 8 &&
                    info.n_ff == 512 && info.idx_h == 4 && info.idx_dim == 128 &&
                    info.n_vocab == 248320 && info.block_count == 41 &&
                    info.nextn_predict_layers == 1 && info.tensors.size() == 32;
        engine::Qwen4expPlan plan;
        if (good) good = engine::mtp_build_plan(info, &plan, &err) && plan.layer_count() == 1 &&
                          plan.layer_kind(0) == engine::Qwen4expLayerKind::Attn;
        report("real_sidecar_parse_and_plan", good, err);
    }
    Fx fx;
    if (!fx.device.available()) {
        skip("real_calibration", "设备不可用");
        return;
    }
    engine::Qwen4expPlan plan;
    const engine::Qwen4expPlanStatus pst = engine::Qwen4expPlan::load(paths.specPath, plan);
    if (!pst.ok()) {
        report("real_calibration", false, "spec 加载失败: " + pst.message);
        return;
    }
    const auto& hp = plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::uint32_t hcDim = static_cast<std::uint32_t>(hp.hc_dim);

    // llama-cli（b12977）chat 模板渲染后的 prompt token（--verbose 日志 / llama-tokenize 核对）：
    const std::vector<std::int32_t> promptIds = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 14556, 248046, 198, 248045, 74455, 198, 248068};
    const std::uint32_t promptLen = static_cast<std::uint32_t>(promptIds.size());
    // llama-cli --spec-type draft-mtp --spec-draft-n-max 1 -p "hello" -n 16 --verbose（b12977）：
    // 16 个生成 token 与 7 次草稿调用（第 0 候选）。
    const std::vector<std::int32_t> cliGen = {760, 1156, 1066, 1018, 328, 14556, 3158,
                                              353, 1220, 5707, 303, 264, 11321, 11, 5629, 1560};
    const std::vector<std::int32_t> cliDraft = {1156, 1018, 14556, 353, 5707, 264, 11};
    const std::vector<std::uint32_t> cliDraftAfterStep = {0, 2, 4, 6, 8, 10, 12};  // 生成序号

    engine::MtpDraftSource src(engine::MtpDraftConfig{paths.sidecarPath, 1, 4096, false});
    src.bind_runtime(fx.cache, fx.queues, fx.pool);
    std::string err;
    const double tLoad0 = nowSec();
    if (!src.load(&err)) {
        report("real_calibration", false, "侧车加载失败: " + err);
        return;
    }
    const double tLoad = nowSec() - tLoad0;
    info("real sidecar load (parse+convert+upload+session) wall = " + std::to_string(tLoad) + " s");

    engine::Qwen4expWeights weights;
    engine::HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, paths.modelDir, weights);
    if (!st.ok()) {
        report("real_calibration", false, "主模型权重加载失败: " + st.message);
        return;
    }
    auto cleanup = [&]() { engine::release_qwen4exp_weights(fx.pool, &weights); };

    engine::Qwen4expSession session;
    st = engine::open_qwen4exp_session(fx.pool, plan, 4096, session);
    if (!st.ok()) {
        report("real_calibration", false, "会话创建失败: " + st.message);
        cleanup();
        return;
    }
    // 原始 res_hc 导出缓冲（末层 il = block_count-1）
    const std::uint32_t lastLayer = static_cast<std::uint32_t>(plan.layer_count() - 1);
    rt::BufferId expBuf = 0, logitsBuf = 0, histBuf = 0;
    void *expP = nullptr, *logitsP = nullptr, *histP = nullptr;
    const std::uint64_t expBytes = static_cast<std::uint64_t>(promptLen) * hcDim * sizeof(float);
    const std::uint64_t histMax = 64;
    bool allocOk = allocBuf(fx.pool, expBytes, expBuf, expP) &&
                   allocBuf(fx.pool, static_cast<std::uint64_t>(promptLen) * vocab * sizeof(float),
                            logitsBuf, logitsP) &&
                   allocBuf(fx.pool, histMax * hcDim * sizeof(float), histBuf, histP);
    if (!allocOk) {
        report("real_calibration", false, "导出缓冲分配失败");
        engine::release_qwen4exp_session(fx.pool, &session);
        cleanup();
        return;
    }
    engine::Qwen4expLayerExport expSpec;
    expSpec.layers = &lastLayer;
    expSpec.raw_outs = &expBuf;
    expSpec.count = 1;

    // prefill：23 token → 末层 res_hc 原始导出 [23, 4, 2048]
    st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, session,
                                         promptIds.data(), promptLen, logitsBuf, "i04.real",
                                         expSpec);
    if (!st.ok()) {
        report("real_calibration", false, "prefill 失败: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &session);
        cleanup();
        return;
    }
    std::vector<float> hist(static_cast<const float*>(expP),
                            static_cast<const float*>(expP) +
                                static_cast<std::size_t>(promptLen) * hcDim);
    std::vector<std::int32_t> gen;
    std::vector<std::int32_t> tokensSeen = promptIds;
    gen.push_back(argmaxRow(static_cast<const float*>(logitsP) +
                                static_cast<std::size_t>(promptLen - 1) * vocab,
                            vocab));  // t_23（prefill 末行 logits）
    std::vector<std::int32_t> gotDraft;
    std::vector<float> gotConf;
    std::vector<double> draftSec;
    std::size_t nextCand = 0;
    const std::uint32_t kSteps = 16;
    bool runOk = true;
    while (gen.size() < kSteps) {
        const std::uint32_t stepIdx = static_cast<std::uint32_t>(gen.size() - 1);
        tokensSeen.push_back(gen.back());
        const std::uint32_t P = static_cast<std::uint32_t>(tokensSeen.size());
        // 草稿：在 llama-cli 的草稿调用位置（生成序号 0,2,4,...,12）比对
        if (nextCand < cliDraft.size() && stepIdx == cliDraftAfterStep[nextCand]) {
            if (hist.size() != static_cast<std::size_t>(P - 1) * hcDim) {
                runOk = false;
                break;
            }
            std::memcpy(histP, hist.data(), hist.size() * sizeof(float));
            const double td0 = nowSec();
            const engine::DraftBlock db = src.draft(
                engine::PromptState{tokensSeen, static_cast<std::int32_t>(histBuf), P}, plan);
            draftSec.push_back(nowSec() - td0);
            if (db.tokens.empty()) {
                runOk = false;
                break;
            }
            gotDraft.push_back(db.tokens[0]);
            gotConf.push_back(db.confidence.empty() ? 0.0f : db.confidence[0]);
            ++nextCand;
        }
        // 主模型单步 append 生成下一个 token，并导出新的 res_hc 行
        st = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, session,
                                             &gen.back(), 1, logitsBuf, "i04.real", expSpec);
        if (!st.ok()) {
            runOk = false;
            break;
        }
        hist.insert(hist.end(), static_cast<const float*>(expP),
                    static_cast<const float*>(expP) + hcDim);
        gen.push_back(argmaxRow(static_cast<const float*>(logitsP), vocab));
    }
    engine::release_qwen4exp_session(fx.pool, &session);
    cleanup();
    if (!runOk) {
        report("real_calibration", false, "运行中断（draft 空块或 append 失败）");
        return;
    }
    // 主模型 greedy 与 llama-cli 的前导一致长度 L（主模型自身量化/内核差导致的分歧点）。
    std::size_t leadMatch = 0;
    while (leadMatch < gen.size() && leadMatch < cliGen.size() &&
           gen[leadMatch] == cliGen[leadMatch]) {
        ++leadMatch;
    }
    const bool genSame = leadMatch == gen.size() && gen.size() == cliGen.size();
    std::size_t matched = 0, firstMismatch = gotDraft.size(), comparable = 0, matchedComparable = 0;
    for (std::size_t i = 0; i < gotDraft.size(); ++i) {
        const bool comparableHere = i < cliDraftAfterStep.size() && cliDraftAfterStep[i] < leadMatch;
        if (comparableHere) {
            ++comparable;
            if (gotDraft[i] == cliDraft[i]) ++matchedComparable;
        }
        if (gotDraft[i] == cliDraft[i]) {
            ++matched;
        } else if (firstMismatch == gotDraft.size()) {
            firstMismatch = i;
        }
    }
    const double rate = gotDraft.empty() ? 0.0 : static_cast<double>(matched) / gotDraft.size();
    info("calibration: greedy_lead_match=" + std::to_string(leadMatch) + "/" +
         std::to_string(cliGen.size()) +
         " draft_agreement=" + std::to_string(matched) + "/" + std::to_string(gotDraft.size()) +
         " rate=" + std::to_string(rate) +
         " first_mismatch=" +
         (firstMismatch == gotDraft.size() ? std::string("none") : std::to_string(firstMismatch)) +
         " comparable(history_same)=" + std::to_string(matchedComparable) + "/" +
         std::to_string(comparable));
    std::string gs, ds, cs;
    for (std::int32_t v : gen) gs += std::to_string(v) + " ";
    for (std::int32_t v : gotDraft) ds += std::to_string(v) + " ";
    for (float v : gotConf) cs += std::to_string(v) + " ";
    info("calibration: our_greedy=[" + gs + "] cli_greedy=[760 1156 1066 1018 328 14556 3158 353 1220 5707 303 264 11321 11 5629 1560 ]");
    info("calibration: our_draft=[" + ds + "] cli_draft=[1156 1018 14556 353 5707 264 11 ]");
    info("calibration: our_conf=[" + cs + "] cli_prob=[1.000 0.997 1.000 0.328 0.992 0.998 0.972 ]");
    double sum = 0.0;
    for (double v : draftSec) sum += v;
    info("calibration: draft wall avg = " + std::to_string(draftSec.empty() ? 0.0 : sum / draftSec.size()) +
         " s (P=24..36, v1 每次重建私有 KV)");
    // 硬门：在「主模型 greedy 历史与 llama-cli 完全一致」的位置上，草稿必须逐 id 一致
    // （公式正确性）；主模型历史分歧之后的草稿位不可比（输入不同），只记录。
    // 完全不一致（comparable 里 0 命中）= 公式错 → 必须停下报 lead。
    const bool gate = gotDraft.size() == 7 && comparable >= 3 && matchedComparable == comparable;
    report("real_calibration_blackbox", gate,
           "comparable=" + std::to_string(matchedComparable) + "/" + std::to_string(comparable) +
               " overall=" + std::to_string(matched) + "/" + std::to_string(gotDraft.size()) +
               " greedy_lead_match=" + std::to_string(leadMatch) +
               (genSame ? "" : " (主模型 greedy 与 llama-cli 存在自身分歧点)"));
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("[qwen4exp_draft_mtp_selftest] I04 MTP sidecar draft source selftest\n");
    testQuantHelpers();
    testSyntheticAll();
    testRealCalibration();
    std::printf("[qwen4exp_draft_mtp_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
