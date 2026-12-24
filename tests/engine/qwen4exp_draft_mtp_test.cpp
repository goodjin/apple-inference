// tests/engine/qwen4exp_draft_mtp_test.cpp —— I04 MTP 自测（qwen4exp_draft_mtp_selftest）。
//
// 任务卡：docs/engine/tasks/I.md I04；设计 I-engine.md v3/v3.1 §3.2（D4：GGUF 侧车参数化）；
// 找茬后架构修订（.runs/reviews/I04-findings.md）：内联 nextn（trunk 前向里顺带跑 blk.40 +
// nextn 头，draft() 只读会话缓存的预测）。
//
// 覆盖：
//   A. 离线（合成小侧车 GGUF，无模型依赖、无 SKIP）：
//      - 侧车解析/校验（32 张量、mtp 层号、形状；负例：坏魔数/缺张量/形状错/多张量/
//        非 ATTN 层/层号错/文件不存在）；mtp_build_plan（单层 ATTN plan）。
//      - 量化辅助：Q4_0→Q4_1 精确；Q4_0→Q4_K 误差界；fp16 往返；Q4_0 行解码。
//      - 合成小权重内联 nextn 步逐段对拍（手算参照冻结在测试里）：
//          h_input（pending_h 右移）→ h_norm（分组 RMSNorm）→ e_norm → concat → eh_proj →
//          blk.40（debug_run_blk40 直接复用 run_qwen4exp_layer 对照）→ hc_head → output →
//          argmax/softmax → 会话预测槽 → draft() 读取。
//      - 连续多步位置推进（pos 0→2→3：pending_h 右移、pred.position 推进、旧位置 draft 空块）；
//        clear/fork 对 nextn 槽生效；几何错配拒收。
//      - DraftSource 契约：空块退回（关态/未 load/未 attach/position 0/长度不符/未注册
//        BufferId/预测无效/位置不符/越界 token）、确定性、只读、多态调用。
//      - 源码扫描：draft/nextn 路径无输出/日志/文件写 API。
//   B. 真模型 + 真侧车（门控：主模型目录 / spec / 侧车缺失则 SKIP）：
//      - 黑盒校准硬门（b12977 llama-cli draft-mtp）：短窗口 16 步（7 个草稿调用位）；
//        长窗口 P=64 / P=128（cli-long2 教师强制历史，草稿候选 264 / 1040）。
//      - 内联 nextn 不改主路径输出：128 步 greedy 有/无钩子逐位相同（logits memcmp）；
//        同时记录 nextn 内联开销与 draft() 读取成本（给 I07 的数）。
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
#include <memory>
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
    int block_count = 2;  // 层 0 = recurrent（占位），层 1 = MTP ATTN
    int mtp_layer = 1;
    bool mtp_recurrent = false;  // 负例：把 MTP 层标成 recurrent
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

SynthWeights makeSynthWeights(SynthCfg c = SynthCfg{}) {
    SynthWeights w;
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
    Lcg rng(0x5eed1234ull);
    w.blobs.resize(w.specs.size());
    for (std::size_t i = 0; i < w.specs.size(); ++i) {
        std::vector<float> host;
        w.blobs[i] = genTensor(w.specs[i], rng, &host);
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

bool writeSynthSidecar(const std::string& path, const SynthWeights& w, std::string* err) {
    const SynthCfg& c = w.cfg;
    std::vector<std::uint8_t> o;
    o.insert(o.end(), {'G', 'G', 'U', 'F'});
    putU32(o, 3);
    putU64(o, w.specs.size());
    putU64(o, 27);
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
    putStr(o, "qwen4exp.attention.recurrent_layers");
    putU32(o, 9);
    putU32(o, 7);
    putU64(o, static_cast<std::uint64_t>(c.block_count));
    for (int i = 0; i < c.block_count; ++i) {
        const bool rec = (i == c.mtp_layer) ? c.mtp_recurrent : true;
        o.push_back(rec ? 1 : 0);
    }
    putStr(o, "qwen4exp.attention.compress_ratios");
    putU32(o, 9);
    putU32(o, 5);
    putU64(o, static_cast<std::uint64_t>(c.block_count));
    for (int i = 0; i < c.block_count; ++i) {
        const std::uint32_t v = (i == c.mtp_layer && !c.mtp_recurrent)
                                    ? static_cast<std::uint32_t>(c.ratio)
                                    : 0u;
        putU32(o, v);
    }
    putStr(o, "qwen4exp.rope.dimension_sections");
    putU32(o, 9);
    putU32(o, 5);
    putU64(o, 4);
    for (int v : {11, 11, 10, 0}) putU32(o, static_cast<std::uint32_t>(v));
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
        const SynthTensorSpec& t = w.specs[idx];
        putStr(o, t.name);
        putU32(o, static_cast<std::uint32_t>(t.dims.size()));
        for (std::uint64_t d : t.dims) putU64(o, d);
        putU32(o, static_cast<std::uint32_t>(t.type_id));
        putU64(o, offsets[idx]);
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
void refGroupedRmsNorm(const float* x, const float* w, std::uint32_t n, std::uint32_t hc,
                       std::uint32_t rows, float eps, float* y) {
    for (std::uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * n;
        double ss = 0.0;
        for (std::uint32_t i = 0; i < n; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        const double scale = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
        const float* wr = w + static_cast<std::size_t>(r % hc) * n;
        float* yr = y + static_cast<std::size_t>(r) * n;
        for (std::uint32_t i = 0; i < n; ++i) yr[i] = static_cast<float>(xr[i] * scale) * wr[i];
    }
}

float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30f;
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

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

// ---------------------------------------------------------------------------
// A. 离线合成测试
// ---------------------------------------------------------------------------
void testQuantHelpers() {
    bool fp16Ok = true;
    for (float f : {0.0f, 1.0f, -2.5f, 0.01f, 1e-4f, 65504.0f, 0.0001f}) {
        const std::uint16_t h = engine::mtp_f32_to_fp16(f);
        const float back = engine::mtp_fp16_to_f32(h);
        if (f != 0.0f && std::fabs(back - f) > std::fabs(f) * 1e-3f + 1e-7f) fp16Ok = false;
    }
    report("quant_fp16_roundtrip", fp16Ok);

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
        for (std::size_t b = 0; b < 64; ++b) {
            const std::uint8_t* p = q41.data() + b * 20;
            const float d = engine::mtp_fp16_to_f32(static_cast<std::uint16_t>(p[0] | (p[1] << 8)));
            const float m = engine::mtp_fp16_to_f32(static_cast<std::uint16_t>(p[2] | (p[3] << 8)));
            for (int j = 0; j < 16; ++j) {
                v1[b * 32 + j] = static_cast<float>(p[4 + j] & 0x0F) * d + m;
                v1[b * 32 + 16 + j] = static_cast<float>(p[4 + j] >> 4) * d + m;
            }
        }
        float md = 0.0f;
        for (std::size_t i = 0; i < v0.size(); ++i) md = std::max(md, std::fabs(v0[i] - v1[i]));
        exact = exact && md <= 1e-6f;
    }
    report("quant_q40_to_q41_exact", exact, err);

    std::vector<std::uint8_t> q4k;
    const std::uint64_t nElems = 64 * 32;
    const bool ckOk = engine::mtp_convert_q40_to_q4k(q40.data(), nElems, &q4k, &err);
    bool boundOk = ckOk && q4k.size() == (nElems / 256) * 144;
    if (boundOk) {
        std::vector<float> v0(static_cast<std::size_t>(nElems));
        engine::mtp_decode_q40_row(q40.data(), static_cast<std::uint32_t>(nElems), v0.data());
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

// 合成侧车拒收负例（N6）
void testSidecarRejections(const std::string& dir) {
    std::string err;
    // 缺一张张量
    {
        SynthWeights w = makeSynthWeights();
        for (std::size_t i = 0; i < w.specs.size(); ++i) {
            if (w.specs[i].name == "blk.1.attn_k.weight") {
                w.specs.erase(w.specs.begin() + static_cast<std::ptrdiff_t>(i));
                w.blobs.erase(w.blobs.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
        const std::string p = dir + "/bad-missing.gguf";
        engine::MtpSidecarInfo info;
        const bool rej = writeSynthSidecar(p, w, &err) && !engine::mtp_parse_sidecar(p, &info, &err);
        report("sidecar_reject_missing_tensor", rej, err);
    }
    // 形状错
    {
        SynthWeights w = makeSynthWeights();
        for (auto& t : w.specs) {
            if (t.name == "blk.1.attn_k.weight") t.dims[1] = 128;
        }
        const std::string p = dir + "/bad-shape.gguf";
        engine::MtpSidecarInfo info;
        const bool rej = writeSynthSidecar(p, w, &err) && !engine::mtp_parse_sidecar(p, &info, &err);
        report("sidecar_reject_wrong_shape", rej, err);
    }
    // 多一张张量（张量数 != 32）
    {
        SynthWeights w = makeSynthWeights();
        w.specs.push_back({"blk.1.extra.weight", {256}, 0});
        w.blobs.push_back(std::vector<std::uint8_t>(256 * 4, 0));
        const std::string p = dir + "/bad-extra.gguf";
        engine::MtpSidecarInfo info;
        const bool rej = writeSynthSidecar(p, w, &err) && !engine::mtp_parse_sidecar(p, &info, &err);
        report("sidecar_reject_extra_tensor", rej, err);
    }
    // MTP 层不是 ATTN（recurrent=true）
    {
        SynthCfg c;
        c.mtp_recurrent = true;
        SynthWeights w = makeSynthWeights(c);
        const std::string p = dir + "/bad-recurrent.gguf";
        engine::MtpSidecarInfo info;
        const bool rej = writeSynthSidecar(p, w, &err) && !engine::mtp_parse_sidecar(p, &info, &err);
        report("sidecar_reject_non_attn_mtp_layer", rej, err);
    }
    // 层号 != block_count-1
    {
        SynthCfg c;
        c.mtp_layer = 0;
        c.block_count = 2;
        SynthWeights w = makeSynthWeights(c);
        const std::string p = dir + "/bad-layeridx.gguf";
        engine::MtpSidecarInfo info;
        const bool rej = writeSynthSidecar(p, w, &err) && !engine::mtp_parse_sidecar(p, &info, &err);
        report("sidecar_reject_wrong_layer_index", rej, err);
    }
    // 文件不存在
    {
        engine::MtpSidecarInfo info;
        const bool rej = !engine::mtp_parse_sidecar(dir + "/does-not-exist.gguf", &info, &err);
        report("sidecar_reject_missing_file", rej);
    }
}

void testSyntheticInline() {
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
    testSidecarRejections(dir);

    engine::MtpSidecarInfo info;
    const bool parsed = engine::mtp_parse_sidecar(sidecarPath, &info, &err);
    const bool parseOk = parsed && info.tensor_count == 32 && info.mtp_layer_index == 1 &&
                         info.mtp_compress_ratio == sw.cfg.ratio &&
                         info.n_vocab == sw.cfg.n_vocab && info.n_embd == sw.cfg.n_embd &&
                         info.hc == sw.cfg.hc && info.hc_lr == sw.cfg.hc_lr &&
                         info.nextn_predict_layers == 1 && info.tensors.size() == 32;
    report("sidecar_parse", parseOk, err);
    engine::Qwen4expPlan plan;
    const bool planOk = parsed && engine::mtp_build_plan(info, &plan, &err);
    const bool planFields = planOk && plan.layer_count() == 1 &&
                            plan.layer_kind(0) == engine::Qwen4expLayerKind::Attn &&
                            plan.hparams().n_embd == sw.cfg.n_embd &&
                            plan.hparams().hc == sw.cfg.hc &&
                            plan.hparams().n_expert == sw.cfg.n_expert &&
                            plan.hparams().n_vocab == static_cast<std::uint64_t>(sw.cfg.n_vocab);
    report("mtp_build_plan", planFields, err);
    {
        std::ofstream f(dir + "/bad-magic.gguf", std::ios::binary);
        f.write("NOPE", 4);
        engine::MtpSidecarInfo bi;
        std::string be;
        report("sidecar_reject_bad_magic", !engine::mtp_parse_sidecar(dir + "/bad-magic.gguf", &bi, &be));
    }

    Fx fx;
    if (!fx.device.available()) {
        skip("synth_inline_nextn", "设备不可用");
        return;
    }
    engine::MtpDraftSource src(engine::MtpDraftConfig{sidecarPath, 1, false});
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
    const std::vector<std::int32_t> tokens = {3, 17, 42, 5};
    // trunk 末层 res_hc [P, hc, n_embd]（合成输入）
    std::vector<float> res_hc(static_cast<std::size_t>(P) * hcDim);
    Lcg rng(77);
    for (float& v : res_hc) v = rng.nextFloat(-0.5f, 0.5f);
    rt::BufferId resBuf = 0;
    void* resP = nullptr;
    const bool resOk = allocBuf(fx.pool, static_cast<std::uint64_t>(res_hc.size()) * 4, resBuf, resP);
    if (resOk) std::memcpy(resP, res_hc.data(), res_hc.size() * sizeof(float));
    report("synth_res_alloc", resOk);

    engine::Qwen4expSession session;
    const bool openOk = engine::open_qwen4exp_session(fx.pool, plan, 64, session).ok();
    const bool attachOk = openOk && src.attach_session(fx.pool, session, &lerr);
    const bool zeroBefore = attachOk && src.nextn_state_zero(session);
    report("synth_session_attach", openOk && attachOk && zeroBefore &&
                                       engine::MtpDraftSource::prediction_buffer(session) != 0,
           lerr);
    if (!attachOk) return;
    const std::int32_t predId = engine::MtpDraftSource::prediction_buffer(session);

    // ---- 首次 nextn 步（pos_start=0, T=P）：等价于一次 prefill ----
    engine::MtpDebugDump dump;
    src.set_debug_dump(&dump);
    const bool ran = src.run_nextn(fx.cache, fx.queues, fx.pool, session, resBuf, tokens.data(), P, 0);
    src.set_debug_dump(nullptr);
    report("synth_nextn_run", ran && dump.pos_start == 0 && dump.tokens == P);
    if (!ran) return;
    // (a) h_input：位置 0 全零（pending_h 初值），位置 j≥1 = res_hc[j-1]
    {
        bool ok = dump.h_input.size() == static_cast<std::size_t>(P) * hcDim;
        float d0 = 0.0f, d1 = 0.0f;
        if (ok) {
            for (std::uint32_t i = 0; i < hcDim; ++i) d0 = std::max(d0, std::fabs(dump.h_input[i]));
            for (std::size_t i = 0; i < static_cast<std::size_t>(P - 1) * hcDim; ++i) {
                d1 = std::max(d1, std::fabs(dump.h_input[hcDim + i] - res_hc[i]));
            }
            ok = d0 == 0.0f && d1 == 0.0f;
        }
        report("synth_h_input_alignment", ok, "row0_max=" + std::to_string(d0) + " rest_diff=" + std::to_string(d1));
    }
    // (b) h_norm
    {
        std::vector<float> ref(static_cast<std::size_t>(P) * hcDim);
        refGroupedRmsNorm(dump.h_input.data(), sw.hnorm.data(), ne, hc, P * hc,
                          static_cast<float>(1e-6), ref.data());
        const float d = maxAbsDiff(ref, dump.h_norm);
        report("synth_h_norm_matches_ref", d < 2e-3f, "max_abs=" + std::to_string(d));
    }
    // (c) e_norm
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
    // (d) concat 布局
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
    // (e) eh_proj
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
    // (f) blk.40 复用路径对照
    {
        std::vector<float> direct;
        const bool ok = src.debug_run_blk40(dump.inp_l.data(), P, &direct);
        const bool same = ok && direct.size() == dump.res_hc.size() &&
                          std::memcmp(direct.data(), dump.res_hc.data(),
                                      direct.size() * sizeof(float)) == 0;
        report("synth_blk40_reuse_path_matches", same);
    }
    // (g) hc_head
    {
        const std::uint32_t hcLr = static_cast<std::uint32_t>(sw.cfg.hc_lr);
        std::vector<float> xn(static_cast<std::size_t>(hcDim));
        const float* last = dump.res_hc.data() + static_cast<std::size_t>(P - 1) * hcDim;
        refGroupedRmsNorm(last, sw.hc_head_norm.data(), ne, hc, hc, static_cast<float>(1e-6), xn.data());
        std::vector<float> loAct(hcLr), gate(static_cast<std::size_t>(hcDim));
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
                ref[e] += xn[c * ne + e] * (1.0f / (1.0f + std::exp(-g)));
            }
        }
        for (std::uint32_t e = 0; e < ne; ++e) ref[e] /= static_cast<float>(hc);
        const float d = maxAbsDiff(ref, dump.mixed);
        report("synth_hc_head_matches_ref", d < 2e-3f, "max_abs=" + std::to_string(d));
    }
    // (h) output → logits → 预测槽 → draft()
    std::int32_t expectBest = 0;
    float expectPmax = 0.0f;
    {
        std::vector<float> ref(static_cast<std::size_t>(sw.cfg.n_vocab));
        for (std::uint32_t o = 0; o < static_cast<std::uint32_t>(sw.cfg.n_vocab); ++o) {
            const float* wr = sw.output.data() + static_cast<std::size_t>(o) * ne;
            double acc = 0.0;
            for (std::uint32_t i = 0; i < ne; ++i) acc += static_cast<double>(wr[i]) * dump.mixed[i];
            ref[o] = static_cast<float>(acc);
        }
        const float d = maxAbsDiff(ref, dump.logits);
        expectBest = 0;
        for (std::int32_t i = 1; i < sw.cfg.n_vocab; ++i) {
            if (ref[static_cast<std::size_t>(i)] > ref[static_cast<std::size_t>(expectBest)]) expectBest = i;
        }
        double sum = 0.0;
        const float mx = ref[static_cast<std::size_t>(expectBest)];
        for (float v : ref) sum += std::exp(static_cast<double>(v - mx));
        expectPmax = static_cast<float>(1.0 / sum);
        const engine::PromptState ps{tokens, predId, P};
        const engine::DraftBlock blk = src.draft(ps, plan);
        const bool ok = d < 2e-3f && blk.tokens.size() == 1 && blk.block_len == 1 &&
                        blk.source == "mtp" && blk.tokens[0] == expectBest &&
                        blk.confidence.size() == 1 &&
                        std::fabs(blk.confidence[0] - expectPmax) < 1e-3f;
        report("synth_output_logits_argmax_confidence", ok,
               "max_abs=" + std::to_string(d) + " best=" + std::to_string(expectBest));
    }
    // ---- DraftSource 契约 ----
    {
        const engine::PromptState ps{tokens, predId, P};
        const engine::DraftBlock b1 = src.draft(ps, plan);
        const engine::DraftBlock b2 = src.draft(ps, plan);
        report("contract_deterministic_two_runs",
               b1.tokens == b2.tokens && b1.confidence == b2.confidence && b1.block_len == 1);
        // 空块退回
        const engine::DraftBlock e0 = src.draft(engine::PromptState{tokens, predId, 0}, plan);
        const engine::DraftBlock e1 = src.draft(engine::PromptState{tokens, predId, 3}, plan);
        std::vector<std::int32_t> longTok(6, 1);
        const engine::DraftBlock e2 = src.draft(engine::PromptState{longTok, predId, 6}, plan);
        const engine::DraftBlock e3 = src.draft(engine::PromptState{tokens, 0, P}, plan);
        const engine::DraftBlock e4 = src.draft(engine::PromptState{tokens, 123456, P}, plan);
        const bool allEmpty = e0.tokens.empty() && e1.tokens.empty() && e2.tokens.empty() &&
                              e3.tokens.empty() && e4.tokens.empty();
        report("contract_empty_block_fallbacks", allEmpty);
        // 几何错配：第二套不同 n_embd 的合成侧车 → plan2
        SynthCfg c2;
        c2.n_embd = 128;
        c2.n_ff = 128;
        c2.n_ff_shexp = 128;
        SynthWeights w2 = makeSynthWeights(c2);
        const std::string p2 = dir + "/synth-mtp-b.gguf";
        engine::MtpSidecarInfo info2;
        engine::Qwen4expPlan plan2;
        const bool b2ok = writeSynthSidecar(p2, w2, &err) &&
                          engine::mtp_parse_sidecar(p2, &info2, &err) &&
                          engine::mtp_build_plan(info2, &plan2, &err);
        const engine::DraftBlock e5 = b2ok ? src.draft(ps, plan2) : b1;
        report("contract_geometry_mismatch_rejected", b2ok && e5.tokens.empty(), err);
        // 多态
        engine::DraftSource& base = src;
        const engine::DraftBlock b4 = base.draft(ps, plan);
        report("contract_polymorphic", b4.tokens == b1.tokens && base.name() == "mtp" &&
                                           base.max_block() == 1 && base.available());
    }
    // ---- 连续多步位置推进 + pending_h 右移 ----
    {
        engine::Qwen4expSession s2;
        bool ok = engine::open_qwen4exp_session(fx.pool, plan, 64, s2).ok() &&
                  src.attach_session(fx.pool, s2, &err);
        const std::int32_t pid2 = engine::MtpDraftSource::prediction_buffer(s2);
        // 批 1：pos_start=0, T=2（tokens [5,9]），res_hc 用 res_hc 前 2 行
        std::vector<std::int32_t> t1 = {5, 9};
        ok = ok && src.run_nextn(fx.cache, fx.queues, fx.pool, s2, resBuf, t1.data(), 2, 0);
        const engine::DraftBlock d2 = ok ? src.draft(engine::PromptState{t1, pid2, 2}, plan)
                                         : engine::DraftBlock{};
        // 批 2：pos_start=2, T=1（token [11]），res_hc 行 2
        std::vector<std::int32_t> t2 = {5, 9, 11};
        engine::MtpDebugDump dmp2;
        src.set_debug_dump(&dmp2);
        // 单独一行 res_hc 缓冲（行 2）
        rt::BufferId rowBuf = 0;
        void* rowP = nullptr;
        bool rowOk = allocBuf(fx.pool, static_cast<std::uint64_t>(hcDim) * 4, rowBuf, rowP);
        if (rowOk) std::memcpy(rowP, res_hc.data() + 2 * hcDim, static_cast<std::size_t>(hcDim) * 4);
        ok = ok && rowOk && src.run_nextn(fx.cache, fx.queues, fx.pool, s2, rowBuf, &t2[2], 1, 2);
        src.set_debug_dump(nullptr);
        // 批 2 的 h_input 首行必须 = 批 1 的末位 res_hc（res_hc 行 1）→ pending_h 右移正确
        float pd = 1e30f;
        if (ok && dmp2.h_input.size() == hcDim) {
            pd = 0.0f;
            for (std::uint32_t i = 0; i < hcDim; ++i) {
                pd = std::max(pd, std::fabs(dmp2.h_input[i] - res_hc[hcDim + i]));
            }
        }
        const engine::DraftBlock d3 = ok ? src.draft(engine::PromptState{t2, pid2, 3}, plan)
                                         : engine::DraftBlock{};
        const engine::DraftBlock dOld = ok ? src.draft(engine::PromptState{t1, pid2, 2}, plan)
                                           : engine::DraftBlock{};
        const bool stepOk = ok && d2.tokens.size() == 1 && d3.tokens.size() == 1 &&
                            dOld.tokens.empty() && pd == 0.0f;
        report("inline_consecutive_steps_position_advance", stepOk, "pending_h_diff=" + std::to_string(pd));
    }
    // ---- clear / fork 对 nextn 槽生效 ----
    {
        engine::Qwen4expSession sA, sB;
        bool ok = engine::open_qwen4exp_session(fx.pool, plan, 64, sA).ok() &&
                  engine::open_qwen4exp_session(fx.pool, plan, 64, sB).ok() &&
                  src.attach_session(fx.pool, sA, &err) && src.attach_session(fx.pool, sB, &err);
        ok = ok && src.run_nextn(fx.cache, fx.queues, fx.pool, sA, resBuf, tokens.data(), P, 0);
        const std::int32_t pidA = engine::MtpDraftSource::prediction_buffer(sA);
        const std::int32_t pidB = engine::MtpDraftSource::prediction_buffer(sB);
        const engine::DraftBlock before = ok ? src.draft(engine::PromptState{tokens, pidA, P}, plan)
                                             : engine::DraftBlock{};
        const bool forkOk = ok && engine::fork_qwen4exp_session(fx.pool, plan, sA, sB).ok();
        const engine::DraftBlock afterFork =
            forkOk ? src.draft(engine::PromptState{tokens, pidB, P}, plan) : engine::DraftBlock{};
        const bool forkSame = forkOk && afterFork.tokens == before.tokens &&
                              afterFork.confidence == before.confidence;
        const bool cleared = engine::clear_qwen4exp_session(fx.pool, sA).ok();
        const bool zeroAfter = cleared && src.nextn_state_zero(sA);
        const engine::DraftBlock afterClear =
            cleared ? src.draft(engine::PromptState{tokens, pidA, P}, plan) : engine::DraftBlock{};
        const engine::DraftBlock bStill = forkOk ? src.draft(engine::PromptState{tokens, pidB, P}, plan)
                                                 : engine::DraftBlock{};
        report("inline_clear_and_fork_nextn_state",
               forkSame && zeroAfter && afterClear.tokens.empty() &&
                   bStill.tokens == before.tokens);
    }
    // ---- 开关：require_env=true 随环境切换；关态 draft 空块 + hook 不跑 nextn ----
    {
        const char* old = std::getenv("QWEN4EXP_DRAFT_MTP");
        std::string saved = old ? old : "";
        ::unsetenv("QWEN4EXP_DRAFT_MTP");
        engine::MtpDraftSource envSrc(engine::MtpDraftConfig{sidecarPath, 1, true});
        envSrc.bind_runtime(fx.cache, fx.queues, fx.pool);
        std::string ee;
        const bool l2 = envSrc.load(&ee);
        engine::Qwen4expSession sC;
        bool ok = l2 && engine::open_qwen4exp_session(fx.pool, plan, 64, sC).ok() &&
                  envSrc.attach_session(fx.pool, sC, &ee);
        const std::int32_t pidC = engine::MtpDraftSource::prediction_buffer(sC);
        const engine::Qwen4expNextnHook h = envSrc.hook();
        const bool offRun = ok && h.run(h.ctx, fx.cache, fx.queues, fx.pool, sC, resBuf,
                                        tokens.data(), P, 0);
        const bool offDraft = ok && !envSrc.available() &&
                              envSrc.draft(engine::PromptState{tokens, pidC, P}, plan).tokens.empty() &&
                              !offRun && envSrc.nextn_state_zero(sC);
        ::setenv("QWEN4EXP_DRAFT_MTP", "1", 1);
        const bool onRun = ok && h.run(h.ctx, fx.cache, fx.queues, fx.pool, sC, resBuf,
                                       tokens.data(), P, 0);
        const bool onDraft = ok && envSrc.available() &&
                             envSrc.draft(engine::PromptState{tokens, pidC, P}, plan).tokens.size() == 1;
        ::setenv("QWEN4EXP_DRAFT_MTP", "0", 1);
        const bool zeroOk = !envSrc.available();
        ::unsetenv("QWEN4EXP_DRAFT_MTP");
        if (!saved.empty()) ::setenv("QWEN4EXP_DRAFT_MTP", saved.c_str(), 1);
        report("contract_env_switch_default_off", ok && offDraft && onRun && onDraft && zeroOk);
        // 非法配置拒收 / 未 load 空块 / 未 attach 时 run_nextn 失败
        std::string why;
        const bool bad1 = !engine::mtp_draft_config_valid(engine::MtpDraftConfig{sidecarPath, 2, false}, &why);
        const bool bad2 = !engine::mtp_draft_config_valid(engine::MtpDraftConfig{"", 1, false}, &why);
        engine::MtpDraftSource badSrc(engine::MtpDraftConfig{sidecarPath, 2, false});
        badSrc.bind_runtime(fx.cache, fx.queues, fx.pool);
        const bool bad4 = !badSrc.load(&why) && !badSrc.available();
        engine::MtpDraftSource unloaded(engine::MtpDraftConfig{sidecarPath, 1, false});
        unloaded.bind_runtime(fx.cache, fx.queues, fx.pool);
        engine::Qwen4expSession sD;
        const bool dOk = engine::open_qwen4exp_session(fx.pool, plan, 64, sD).ok();
        const bool unloadedOk =
            !unloaded.available() &&
            unloaded.draft(engine::PromptState{tokens, predId, P}, plan).tokens.empty() &&
            !unloaded.attach_session(fx.pool, sD, &why) &&
            !unloaded.run_nextn(fx.cache, fx.queues, fx.pool, sD, resBuf, tokens.data(), P, 0);
        report("contract_invalid_config_and_unloaded", bad1 && bad2 && bad4 && dOk && unloadedOk);
        // 未 attach 的会话上 run_nextn 失败（预测槽不存在）
        engine::Qwen4expSession sE;
        const bool eOk = engine::open_qwen4exp_session(fx.pool, plan, 64, sE).ok();
        const bool noAttach = eOk && !src.run_nextn(fx.cache, fx.queues, fx.pool, sE, resBuf,
                                                    tokens.data(), P, 0);
        report("contract_run_without_attach_fails", noAttach);
    }
    // ---- 源码扫描 ----
    {
        const std::string p = std::string(I04_REPO_ROOT) + "/engine/qwen4exp_draft_mtp.cpp";
        std::ifstream f(p);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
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
// B. 真模型 + 真侧车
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

struct RealCtx {
    Fx fx;
    engine::Qwen4expPlan plan;
    engine::Qwen4expWeights weights;
    std::unique_ptr<engine::MtpDraftSource> src;
    bool ok = false;
    bool init(const RealPaths& paths);
    void close() { engine::release_qwen4exp_weights(fx.pool, &weights); }
};

bool RealCtx::init(const RealPaths& paths) {
    const engine::Qwen4expPlanStatus pst = engine::Qwen4expPlan::load(paths.specPath, plan);
    if (!pst.ok()) return false;
    engine::HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, paths.modelDir, weights);
    if (!st.ok()) return false;
    src.reset(new engine::MtpDraftSource(engine::MtpDraftConfig{paths.sidecarPath, 1, false}));
    src->bind_runtime(fx.cache, fx.queues, fx.pool);
    std::string err;
    if (!src->load(&err)) {
        info("sidecar load error: " + err);
        engine::release_qwen4exp_weights(fx.pool, &weights);
        return false;
    }
    ok = true;
    return true;
}

// llama-cli（b12977）chat 模板渲染后的 prompt token（--verbose 日志 / llama-tokenize 核对）。
const std::vector<std::int32_t> kPromptIds = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
    248045, 846, 198, 14556, 248046, 198, 248045, 74455, 198, 248068};
// llama-cli --spec-type draft-mtp --spec-draft-n-max 1 -p "hello" -n 16 --verbose（b12977）：
// 16 个生成 token 与 7 次草稿调用（第 0 候选）及其概率。
const std::vector<std::int32_t> kCliGen = {760, 1156, 1066, 1018, 328, 14556, 3158,
                                           353, 1220, 5707, 303, 264, 11321, 11, 5629, 1560};
const std::vector<std::int32_t> kCliDraft = {1156, 1018, 14556, 353, 5707, 264, 11};
const std::vector<std::uint32_t> kCliDraftAfterStep = {0, 2, 4, 6, 8, 10, 12};
const std::vector<float> kCliProb = {1.000f, 0.997f, 1.000f, 0.328f, 0.992f, 0.998f, 0.972f};
// llama-cli 长窗口（--ignore-eos -n 150，cli-long2.log）：教师强制历史的前 105 个生成 token
// 与两个参考点（pos_next=63 → P=64 候选 264；pos_next=127 → P=128 候选 1040）。
const std::vector<std::int32_t> kCliLongGen = {
    760, 1156, 1066, 1018, 328, 14556, 3158, 353, 1220, 5707, 303, 264, 11321, 11, 5629, 1560,
    321, 2915, 310, 1438, 13, 248069, 9419, 0, 2500, 628, 353, 1438, 488, 3242, 30, 271, 23922,
    488, 599, 264, 3296, 11, 1144, 1438, 440, 264, 3274, 11, 1318, 310, 83783, 2414, 11, 466,
    1066, 2579, 1040, 49251, 11, 353, 2688, 1532, 13, 3437, 579, 383, 678, 3838, 30, 271, 6391,
    8839, 25, 1368, 488, 2224, 11293, 411, 494, 264, 2397, 12, 21874, 2193, 11, 2579, 1845,
    310, 3165, 303, 678, 1765, 3992, 1892, 353, 3172, 35557, 5707, 303, 2993, 13, 4653, 271,
    9764, 728, 1366, 1092, 488, 4035};
const std::int32_t kCliLongDraft64 = 264;
const std::int32_t kCliLongDraft128 = 1040;

struct TimedHook {
    engine::MtpDraftSource* src = nullptr;
    double nextn_sec = 0.0;
};

bool timedHookRun(void* ctx, rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                  engine::Qwen4expSession& session, rt::BufferId res_hc,
                  const std::int32_t* token_ids, std::uint32_t tokens, std::uint32_t pos_start) {
    TimedHook* th = static_cast<TimedHook*>(ctx);
    const double t0 = nowSec();
    const bool r =
        th->src->run_nextn(cache, queues, pool, session, res_hc, token_ids, tokens, pos_start);
    th->nextn_sec += nowSec() - t0;
    return r;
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
    RealCtx ctx;
    if (!ctx.fx.device.available()) {
        skip("real_calibration", "设备不可用");
        return;
    }
    const double tLoad0 = nowSec();
    if (!ctx.init(paths)) {
        report("real_calibration", false, "主模型/侧车加载失败");
        return;
    }
    info("real load (main weights + sidecar convert/upload) wall = " +
         std::to_string(nowSec() - tLoad0) + " s");
    const auto& hp = ctx.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::uint32_t promptLen = static_cast<std::uint32_t>(kPromptIds.size());
    const engine::Qwen4expNextnHook hook = ctx.src->hook();
    std::string err;

    // ---- 短窗口黑盒校准：16 步 greedy（内联 nextn） ----
    {
        engine::Qwen4expSession session;
        engine::HybridStatus st = engine::open_qwen4exp_session(ctx.fx.pool, ctx.plan, 4096, session);
        rt::BufferId logitsBuf = 0;
        void* logitsP = nullptr;
        bool ok = st.ok() && ctx.src->attach_session(ctx.fx.pool, session, &err) &&
                  allocBuf(ctx.fx.pool, static_cast<std::uint64_t>(promptLen) * vocab * sizeof(float),
                           logitsBuf, logitsP);
        const std::int32_t predId = engine::MtpDraftSource::prediction_buffer(session);
        if (ok) {
            st = engine::append_qwen4exp_session(ctx.fx.cache, ctx.fx.queues, ctx.fx.pool,
                                                 ctx.plan, ctx.weights, session, kPromptIds.data(),
                                                 promptLen, logitsBuf, "i04.real",
                                                 engine::Qwen4expLayerExport{}, &hook);
            ok = st.ok();
        }
        std::vector<std::int32_t> gen;
        std::vector<std::int32_t> tokensSeen = kPromptIds;
        if (ok) {
            gen.push_back(argmaxRow(static_cast<const float*>(logitsP) +
                                        static_cast<std::size_t>(promptLen - 1) * vocab,
                                    vocab));
        }
        std::vector<std::int32_t> gotDraft;
        std::vector<float> gotConf;
        std::vector<double> draftSec;
        std::size_t nextCand = 0;
        const std::uint32_t kSteps = 16;
        while (ok && gen.size() < kSteps) {
            const std::uint32_t stepIdx = static_cast<std::uint32_t>(gen.size() - 1);
            tokensSeen.push_back(gen.back());
            const std::uint32_t P = static_cast<std::uint32_t>(tokensSeen.size());
            st = engine::append_qwen4exp_session(ctx.fx.cache, ctx.fx.queues, ctx.fx.pool,
                                                 ctx.plan, ctx.weights, session, &gen.back(), 1,
                                                 logitsBuf, "i04.real",
                                                 engine::Qwen4expLayerExport{}, &hook);
            if (!st.ok()) {
                ok = false;
                break;
            }
            if (nextCand < kCliDraft.size() && stepIdx == kCliDraftAfterStep[nextCand]) {
                const double td0 = nowSec();
                const engine::DraftBlock db = ctx.src->draft(
                    engine::PromptState{tokensSeen, predId, P}, ctx.plan);
                draftSec.push_back(nowSec() - td0);
                if (db.tokens.empty()) {
                    ok = false;
                    break;
                }
                gotDraft.push_back(db.tokens[0]);
                gotConf.push_back(db.confidence.empty() ? 0.0f : db.confidence[0]);
                ++nextCand;
            }
            gen.push_back(argmaxRow(static_cast<const float*>(logitsP), vocab));
        }
        engine::release_qwen4exp_session(ctx.fx.pool, &session);
        if (!ok) {
            report("real_calibration_blackbox", false, "运行中断（draft 空块或 append 失败）");
        } else {
            std::size_t leadMatch = 0;
            while (leadMatch < gen.size() && leadMatch < kCliGen.size() &&
                   gen[leadMatch] == kCliGen[leadMatch]) {
                ++leadMatch;
            }
            std::size_t matched = 0, firstMismatch = gotDraft.size(), comparable = 0,
                        matchedComparable = 0;
            for (std::size_t i = 0; i < gotDraft.size(); ++i) {
                const bool comp = i < kCliDraftAfterStep.size() &&
                                  kCliDraftAfterStep[i] < leadMatch;
                if (comp) {
                    ++comparable;
                    if (gotDraft[i] == kCliDraft[i]) ++matchedComparable;
                }
                if (gotDraft[i] == kCliDraft[i]) ++matched;
                else if (firstMismatch == gotDraft.size()) firstMismatch = i;
            }
            const double rate = gotDraft.empty() ? 0.0 : static_cast<double>(matched) / gotDraft.size();
            info("calibration(short): greedy_lead_match=" + std::to_string(leadMatch) + "/" +
                 std::to_string(kCliGen.size()) + " draft_agreement=" + std::to_string(matched) +
                 "/" + std::to_string(gotDraft.size()) + " rate=" + std::to_string(rate) +
                 " first_mismatch=" +
                 (firstMismatch == gotDraft.size() ? std::string("none") : std::to_string(firstMismatch)) +
                 " comparable(history_same)=" + std::to_string(matchedComparable) + "/" +
                 std::to_string(comparable));
            std::string gs, ds, cs;
            for (std::int32_t v : gen) gs += std::to_string(v) + " ";
            for (std::int32_t v : gotDraft) ds += std::to_string(v) + " ";
            for (float v : gotConf) cs += std::to_string(v) + " ";
            info("calibration(short): our_greedy=[" + gs + "]");
            info("calibration(short): our_draft=[" + ds + "] cli_draft=[1156 1018 14556 353 5707 264 11 ]");
            info("calibration(short): our_conf=[" + cs + "] cli_prob=[1.000 0.997 1.000 0.328 0.992 0.998 0.972 ]");
            double sum = 0.0;
            for (double v : draftSec) sum += v;
            info("calibration(short): draft() read wall avg = " +
                 std::to_string(draftSec.empty() ? 0.0 : sum / draftSec.size() * 1e6) + " us");
            const bool gate = gotDraft.size() == 7 && comparable >= 3 &&
                              matchedComparable == comparable;
            report("real_calibration_blackbox", gate,
                   "comparable=" + std::to_string(matchedComparable) + "/" +
                       std::to_string(comparable) + " overall=" + std::to_string(matched) + "/" +
                       std::to_string(gotDraft.size()));
        }
    }

    // ---- 长窗口：P=64 / P=128（cli-long2 教师强制历史） ----
    {
        const std::uint32_t targets[2] = {64, 128};
        const std::int32_t expect[2] = {kCliLongDraft64, kCliLongDraft128};
        bool okAll = true;
        std::string detail;
        engine::Qwen4expSession session;
        rt::BufferId logitsBuf = 0;
        void* logitsP = nullptr;
        bool ok = engine::open_qwen4exp_session(ctx.fx.pool, ctx.plan, 4096, session).ok() &&
                  ctx.src->attach_session(ctx.fx.pool, session, &err) &&
                  allocBuf(ctx.fx.pool, static_cast<std::uint64_t>(vocab) * sizeof(float),
                           logitsBuf, logitsP);
        const std::int32_t predId = engine::MtpDraftSource::prediction_buffer(session);
        if (ok) {
            engine::HybridStatus st = engine::append_qwen4exp_session(
                ctx.fx.cache, ctx.fx.queues, ctx.fx.pool, ctx.plan, ctx.weights, session,
                kPromptIds.data(), promptLen, logitsBuf, "i04.long",
                engine::Qwen4expLayerExport{}, &hook);
            ok = st.ok();
        }
        std::vector<std::int32_t> tokensSeen = kPromptIds;
        std::size_t fed = 0;  // 已追加的生成 token 数（t_{23+fed-1} 已消费）
        for (int k = 0; ok && k < 2; ++k) {
            const std::uint32_t P = targets[k];
            const std::size_t need = P - promptLen;  // 需追加的生成 token 数
            while (ok && fed < need) {
                const std::int32_t tok = kCliLongGen[fed];
                engine::HybridStatus st = engine::append_qwen4exp_session(
                    ctx.fx.cache, ctx.fx.queues, ctx.fx.pool, ctx.plan, ctx.weights, session,
                    &tok, 1, logitsBuf, "i04.long", engine::Qwen4expLayerExport{}, &hook);
                if (!st.ok()) {
                    ok = false;
                    break;
                }
                tokensSeen.push_back(tok);
                ++fed;
            }
            if (!ok) break;
            const engine::DraftBlock db =
                ctx.src->draft(engine::PromptState{tokensSeen, predId, P}, ctx.plan);
            const std::int32_t got = db.tokens.empty() ? -1 : db.tokens[0];
            detail += "P=" + std::to_string(P) + ":" + std::to_string(got) + "(expect " +
                      std::to_string(expect[k]) + ") ";
            if (got != expect[k]) okAll = false;
        }
        engine::release_qwen4exp_session(ctx.fx.pool, &session);
        info("calibration(long): " + detail);
        report("real_calibration_long_window", ok && okAll, detail);
    }

    // ---- 内联 nextn 不改主路径输出：128 步 greedy 有/无钩子逐位相同 + 成本观测量 ----
    {
        engine::Qwen4expSession sA, sB;
        rt::BufferId logitsA = 0, logitsB = 0;
        void *pA = nullptr, *pB = nullptr;
        std::string err2;
        bool ok = engine::open_qwen4exp_session(ctx.fx.pool, ctx.plan, 4096, sA).ok() &&
                  engine::open_qwen4exp_session(ctx.fx.pool, ctx.plan, 4096, sB).ok() &&
                  allocBuf(ctx.fx.pool, static_cast<std::uint64_t>(vocab) * sizeof(float), logitsA, pA) &&
                  allocBuf(ctx.fx.pool, static_cast<std::uint64_t>(vocab) * sizeof(float), logitsB, pB) &&
                  ctx.src->attach_session(ctx.fx.pool, sB, &err2);
        const std::int32_t predId = engine::MtpDraftSource::prediction_buffer(sB);
        // prefill（A 无钩子；B 带计时包装的钩子）
        TimedHook th;
        th.src = ctx.src.get();
        engine::Qwen4expNextnHook hookTimed;
        hookTimed.ctx = &th;
        hookTimed.run = &timedHookRun;
        rt::BufferId preLogitsA = 0;
        void* preA = nullptr;
        ok = ok && allocBuf(ctx.fx.pool, static_cast<std::uint64_t>(promptLen) * vocab * sizeof(float),
                            preLogitsA, preA);
        if (ok) {
            ok = engine::append_qwen4exp_session(ctx.fx.cache, ctx.fx.queues, ctx.fx.pool, ctx.plan,
                                                 ctx.weights, sA, kPromptIds.data(), promptLen,
                                                 preLogitsA, "i04.hg").ok();
        }
        if (ok) {
            // B 用同一 prefill 缓冲（prefill 后取末行 argmax；B 的 prefill 覆盖缓冲但数值应与 A 相同）
            ok = engine::append_qwen4exp_session(ctx.fx.cache, ctx.fx.queues, ctx.fx.pool, ctx.plan,
                                                 ctx.weights, sB, kPromptIds.data(), promptLen,
                                                 preLogitsA, "i04.hg", engine::Qwen4expLayerExport{},
                                                 &hookTimed).ok();
        }
        // 注：B 的 prefill 覆盖同一缓冲，无法逐位比较 prefill 行；改为比较 128 个单步 logits。
        std::int32_t tok = ok ? argmaxRow(static_cast<const float*>(preA) +
                                              static_cast<std::size_t>(promptLen - 1) * vocab,
                                          vocab)
                              : 0;
        std::vector<std::int32_t> tokensSeen = kPromptIds;
        std::size_t mismatched = 0;
        double tA = 0.0, tB = 0.0, tDraft = 0.0;
        std::size_t draftCalls = 0;
        const std::uint32_t kSteps = 128;
        for (std::uint32_t i = 0; ok && i < kSteps; ++i) {
            tokensSeen.push_back(tok);
            const double a0 = nowSec();
            engine::HybridStatus stA = engine::append_qwen4exp_session(
                ctx.fx.cache, ctx.fx.queues, ctx.fx.pool, ctx.plan, ctx.weights, sA, &tok, 1,
                logitsA, "i04.hg");
            tA += nowSec() - a0;
            const double b0 = nowSec();
            engine::HybridStatus stB = engine::append_qwen4exp_session(
                ctx.fx.cache, ctx.fx.queues, ctx.fx.pool, ctx.plan, ctx.weights, sB, &tok, 1,
                logitsB, "i04.hg", engine::Qwen4expLayerExport{}, &hookTimed);
            tB += nowSec() - b0;
            if (!stA.ok() || !stB.ok()) {
                ok = false;
                break;
            }
            if (std::memcmp(pA, pB, vocab * sizeof(float)) != 0) ++mismatched;
            if ((i + 1) % 32 == 0) {
                info("trunk_unchanged_128 progress: steps=" + std::to_string(i + 1) +
                     " tA=" + std::to_string(tA) + "s tB=" + std::to_string(tB) + "s");
            }
            const double d0 = nowSec();
            const engine::DraftBlock db = ctx.src->draft(
                engine::PromptState{tokensSeen, predId, static_cast<std::uint32_t>(tokensSeen.size())},
                ctx.plan);
            tDraft += nowSec() - d0;
            ++draftCalls;
            if (db.tokens.empty()) {
                ok = false;
                break;
            }
            tok = argmaxRow(static_cast<const float*>(pA), vocab);
        }
        engine::release_qwen4exp_session(ctx.fx.pool, &sA);
        engine::release_qwen4exp_session(ctx.fx.pool, &sB);
        if (ok) {
            info("trunk_unchanged_128: steps=" + std::to_string(kSteps) +
                 " logits_mismatch_steps=" + std::to_string(mismatched) +
                 " append_no_hook_avg_ms=" + std::to_string(tA / kSteps * 1e3) +
                 " append_with_nextn_avg_ms=" + std::to_string(tB / kSteps * 1e3) +
                 " nextn_inline_avg_ms=" + std::to_string(th.nextn_sec / kSteps * 1e3) +
                 " trunk_only_with_hook_avg_ms=" +
                 std::to_string((tB - th.nextn_sec) / kSteps * 1e3) +
                 " draft_read_avg_us=" +
                 std::to_string(draftCalls == 0 ? 0.0 : tDraft / draftCalls * 1e6));
        }
        report("real_inline_nextn_does_not_change_trunk_128", ok && mismatched == 0,
               "mismatch_steps=" + std::to_string(mismatched));
    }
    ctx.close();
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("[qwen4exp_draft_mtp_selftest] I04 MTP inline nextn draft source selftest\n");
    testQuantHelpers();
    testSyntheticInline();
    testRealCalibration();
    std::printf("[qwen4exp_draft_mtp_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
