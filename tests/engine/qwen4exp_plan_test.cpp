// tests/engine/qwen4exp_plan_test.cpp —— G01.layerplan 自测（qwen4exp_plan_selftest）。
//
// 权威设计：docs/engine/design/G-engine.md v2（md5 c5d7d6a621a4f073e13039af6f9575fa）
// §2（层语义表）、§7.2 G01 行、§9 验收映射「G01：逐层编号、形状、权重名与
// 语义表一致」；gaps.md §2.2 / semantics.md §1.4、§2。
//
// 覆盖（不依赖真模型的离线用例）：
//   - 层型表由 `qwen4exp` 段的 recurrent_layers / compress_ratios / ple_layers
//     数组驱动（小模型合成 spec：ATTN 在层 1、PLE 在层 2 —— 证明没写死 3,7 与 1）；
//   - 主模型形状的合成 spec（40 层，882 张量）：层型表 SSM 29 / PLE 1 / ATTN 10，
//     ATTN = 3,7,…,39、PLE = 1；每层张量数（共有 14、SSM 7、ATTN 10、PLE 额外 6）；
//     全局 6；关键 dims / dtype / offset 抽样与 §2 表一致（≥10 条）；
//   - 查询 API：按层号 / 按名字 / 按槽位 / 按类别；
//   - 负例：缺张量、改 dims、多余张量、缺全局、改 nbytes、层型数组长度错、
//     层型组合非法、PLE 层不是 recurrent、未知架构、坏 JSON、spec_version 错、
//     缺 qwen4exp 段 —— 都拒收且错误带层号 + 张量名。
//
// 真实主模型 spec（`gguf/spec_export.py` 对主模型导出，落在
// `<repo>/.runs/G01/qwen4-main.spec.json`；门控）：
//   - 默认：该文件存在就跑（ctest 环境即有此文件），不存在则 SKIP 一条并在
//     汇总里注明；`G01_SPEC=<路径>` 可换路径；`G01_RUN_REAL=1` 强制要求存在
//     （缺文件算 FAIL），`G01_RUN_REAL=0` 强制跳过。
//   - 跑时核对：882 张量、层型表、每层张量数、抽样 dims/dtype/offset/shard/nbytes
//     与真实导出逐项相等（数值见测试里注释：来自 2026-12-23 导出）。
#include "qwen4exp_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// 计算 spec.json 字节的 SHA-256（与 engine 的 sha256_hex 同口径），用于构造
// C2 要求的 model_fingerprint。用 CommonCrypto（engine 也用它）。
#include <CommonCrypto/CommonDigest.h>

namespace {

using engine::Qwen4expLayerKind;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanCode;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expTensor;
using engine::Qwen4expTensorCategory;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_plan_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_plan_selftest] FAIL %s: %s\n", name.c_str(),
                    failure.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_plan_selftest] SKIP %s: %s\n", name.c_str(),
                why.c_str());
}

std::string dims_str(const std::vector<std::uint64_t>& dims) {
    std::string s = "[";
    for (std::size_t k = 0; k < dims.size(); ++k) {
        if (k > 0) s += ",";
        s += std::to_string(dims[k]);
    }
    s += "]";
    return s;
}

std::string status_str(const Qwen4expPlanStatus& st) {
    return std::string(engine::to_string(st.code)) + " object=" + st.object +
           " msg=" + st.message;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

// ---------------------------------------------------------------------------
// 合成 spec 生成器（与 spec_export.py 的字段结构一致）
// ---------------------------------------------------------------------------

struct ModelCfg {
    int block_count = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int value_length = 0;
    int hc = 0;
    int hc_lr = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;
    int n_embd_per_layer = 0;
    int ssm_d_conv = 0;
    int ssm_state = 0;
    int ssm_dt_rank = 0;
    int ssm_group = 0;
    int ssm_inner = 0;
    int indexer_head_count = 0;
    int indexer_key_length = 0;
    int indexer_top_k = 0;
    int ple_ngram = 0;
    int ple_heads_per_ngram = 0;
    int ple_conv_kernel = 0;
    int ple_eos = 0;
    std::vector<int> recurrent;  // 0/1，长度 = block_count
    std::vector<int> ratios;     // 长度 = block_count
    std::vector<int> ple_layers;
    int n_vocab = 0;
    int ple_rows = 0;
    int n_shards = 2;
    long long shard_alignment = 32;  // 分片生效对齐（VC01 C3 alignment 上限测试用）
};

ModelCfg small_cfg() {
    ModelCfg c;
    c.block_count = 4;
    c.n_embd = 16;
    c.n_head = 4;
    c.n_head_kv = 2;
    c.head_dim = 8;
    c.value_length = 8;
    c.hc = 2;
    c.hc_lr = 4;
    c.n_expert = 8;
    c.n_expert_used = 2;
    c.n_ff_exp = 12;
    c.n_ff_shexp = 10;
    c.n_embd_per_layer = 6;
    c.ssm_d_conv = 4;
    c.ssm_state = 4;
    c.ssm_dt_rank = 2;
    c.ssm_group = 2;
    c.ssm_inner = 8;
    c.indexer_head_count = 2;
    c.indexer_key_length = 4;
    c.indexer_top_k = 8;
    c.ple_ngram = 3;
    c.ple_heads_per_ngram = 2;
    c.ple_conv_kernel = 3;
    c.ple_eos = 248044;
    c.recurrent = {1, 0, 1, 1};
    c.ratios = {0, 2, 0, 0};
    c.ple_layers = {2};
    c.n_vocab = 100;
    c.ple_rows = 1000;
    c.n_shards = 2;
    return c;
}

// 主模型实参（kv 与 qwen4exp 段取自 G-engine.md §1 实测节；2026-12-23）。
ModelCfg main_cfg() {
    ModelCfg c;
    c.block_count = 40;
    c.n_embd = 2048;
    c.n_head = 16;
    c.n_head_kv = 2;
    c.head_dim = 256;
    c.value_length = 256;
    c.hc = 4;
    c.hc_lr = 256;
    c.n_expert = 256;
    c.n_expert_used = 8;
    c.n_ff_exp = 512;
    c.n_ff_shexp = 512;
    c.n_embd_per_layer = 128;
    c.ssm_d_conv = 4;
    c.ssm_state = 128;
    c.ssm_dt_rank = 32;
    c.ssm_group = 16;
    c.ssm_inner = 4096;
    c.indexer_head_count = 4;
    c.indexer_key_length = 128;
    c.indexer_top_k = 2048;
    c.ple_ngram = 3;
    c.ple_heads_per_ngram = 8;
    c.ple_conv_kernel = 4;
    c.ple_eos = 248044;
    c.recurrent.assign(40, 1);
    c.ratios.assign(40, 0);
    for (int il = 3; il < 40; il += 4) {
        c.recurrent[static_cast<std::size_t>(il)] = 0;
        c.ratios[static_cast<std::size_t>(il)] = 4;
    }
    c.ple_layers = {1};
    c.n_vocab = 248320;
    c.ple_rows = 160003584;
    c.n_shards = 3;
    return c;
}

struct DtypeDef {
    const char* name;
    int type_id;
    std::uint64_t block_size;
    std::uint64_t type_size;
};

DtypeDef dtype_of_suffix(const std::string& suffix) {
    // 主模型 §2.2 表逐槽位 dtype。
    if (suffix == "hc_attn_norm.weight" || suffix == "hc_ffn_norm.weight" ||
        suffix == "ffn_gate_inp.weight" || suffix == "ffn_gate_inp_shexp.weight" ||
        suffix == "ssm_conv1d.weight" || suffix == "ssm_dt.bias" ||
        suffix == "ssm_a" || suffix == "ssm_norm.weight" ||
        suffix == "attn_q_norm.weight" || suffix == "attn_k_norm.weight" ||
        suffix == "indexer.q_norm.weight" || suffix == "indexer.k_norm.weight" ||
        suffix == "ple_norm_key.weight" || suffix == "ple_norm_query.weight" ||
        suffix == "ple_norm_conv.weight" || suffix == "output_hc_norm.weight") {
        return {"F32", 0, 1, 4};
    }
    if (suffix == "hc_ffn_down_inject.weight" || suffix == "hc_ffn_up.weight" ||
        suffix == "ssm_beta_alpha.weight" ||
        suffix == "indexer.q_proj.weight" ||
        suffix == "indexer.k_proj.weight" ||
        suffix == "ple_conv1d.weight" || suffix == "output_hc_down.weight" ||
        suffix == "output_hc_up.weight") {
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

std::uint64_t nbytes_of(const std::vector<std::uint64_t>& dims,
                        const DtypeDef& d) {
    unsigned __int128 n = 1;
    for (std::uint64_t v : dims) n *= static_cast<unsigned __int128>(v);
    unsigned __int128 blocks =
        (n + static_cast<unsigned __int128>(d.block_size) - 1) /
        static_cast<unsigned __int128>(d.block_size);
    return static_cast<std::uint64_t>(blocks * d.type_size);
}

struct SynthTensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    DtypeDef dtype;
    std::uint64_t offset = 0;
    std::uint64_t nbytes = 0;
    int shard = 0;
};

// 负例改动用：对合成 spec 做定点破坏。
struct Mutate {
    std::string drop_tensor;       // 省掉该张量
    std::string dims_tensor;       // 改该张量 dims
    std::vector<std::uint64_t> dims_override;
    std::string nbytes_tensor;     // 该张量 nbytes 加 1
    std::string extra_tensor;      // 追加张量（给全名；dims 给 [4]）
    std::string drop_global;       // 省掉全局张量
    int override_recurrent_len = -1;  // 改 recurrent_layers 长度（截断/追加）
    int override_ratio_layer = -1;    // 该层 compress_ratio 改成 3
    int override_recurrent_layer = -1;  // 该层 recurrent 翻转
    int override_ple_layer = -1;      // 该层加入 ple_layers
    bool flip_ple_recurrent = false;  // ple 层改成 recurrent=false
};

std::string make_spec(const ModelCfg& c, const Mutate& mut = Mutate{}) {
    const auto u = [](int v) { return static_cast<std::uint64_t>(v); };
    const int hc_dim = c.hc * c.n_embd;
    const int hc_fused = c.hc_lr + c.hc;
    const int key_dim = c.ssm_state * c.ssm_group;
    const int value_dim = c.ssm_inner;
    const int conv_dim = 2 * key_dim + value_dim;
    const int qkv_gate = conv_dim + value_dim;

    std::vector<int> recurrent = c.recurrent;
    std::vector<int> ratios = c.ratios;
    std::vector<int> ple_layers = c.ple_layers;
    if (mut.override_ratio_layer >= 0) {
        ratios[static_cast<std::size_t>(mut.override_ratio_layer)] = 3;
    }
    if (mut.override_recurrent_layer >= 0) {
        recurrent[static_cast<std::size_t>(mut.override_recurrent_layer)] ^= 1;
    }
    if (mut.override_ple_layer >= 0) {
        ple_layers.push_back(mut.override_ple_layer);
    }
    if (mut.flip_ple_recurrent && !ple_layers.empty()) {
        recurrent[static_cast<std::size_t>(ple_layers[0])] = 0;
    }

    std::vector<SynthTensor> tensors;
    auto add = [&](const std::string& name,
                   const std::vector<std::uint64_t>& dims,
                   const std::string& suffix) {
        SynthTensor t;
        t.name = name;
        t.dims = dims;
        t.dtype = dtype_of_suffix(suffix);
        tensors.push_back(std::move(t));
    };
    // 全局 6 张
    add("token_embd.weight", {u(c.n_embd), u(c.n_vocab)}, "token_embd.weight");
    add("output.weight", {u(c.n_embd), u(c.n_vocab)}, "output.weight");
    add("output_hc_norm.weight", {u(hc_dim)}, "output_hc_norm.weight");
    add("output_hc_down.weight", {u(hc_dim), u(c.hc_lr)},
        "output_hc_down.weight");
    add("output_hc_up.weight", {u(c.hc_lr), u(hc_dim)}, "output_hc_up.weight");
    add("per_layer_token_embd.weight",
        {u(c.n_embd_per_layer), u(c.ple_rows)}, "per_layer_token_embd.weight");
    // 逐层
    for (int il = 0; il < c.block_count; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool rec = recurrent[static_cast<std::size_t>(il)] != 0;
        const bool is_ple =
            std::find(ple_layers.begin(), ple_layers.end(), il) !=
            ple_layers.end();
        auto ad = [&](const char* suffix, const std::vector<std::uint64_t>& d) {
            add(p + suffix, d, suffix);
        };
        // 共有 14：HC 6 + MoE 8
        ad("hc_attn_norm.weight", {u(hc_dim)});
        ad("hc_attn_down_inject.weight", {u(hc_dim), u(hc_fused)});
        ad("hc_attn_up.weight", {u(c.hc_lr), u(hc_dim)});
        ad("hc_ffn_norm.weight", {u(hc_dim)});
        ad("hc_ffn_down_inject.weight", {u(hc_dim), u(hc_fused)});
        ad("hc_ffn_up.weight", {u(c.hc_lr), u(hc_dim)});
        ad("ffn_gate_inp.weight", {u(c.n_embd), u(c.n_expert)});
        ad("ffn_gate_inp_shexp.weight", {u(c.n_embd)});
        ad("ffn_gate_exps.weight",
           {u(c.n_embd), u(c.n_ff_exp), u(c.n_expert)});
        ad("ffn_up_exps.weight", {u(c.n_embd), u(c.n_ff_exp), u(c.n_expert)});
        ad("ffn_down_exps.weight",
           {u(c.n_ff_exp), u(c.n_embd), u(c.n_expert)});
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
            if (is_ple) {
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
            ad("indexer.q_proj.weight",
               {u(c.n_embd), u(c.indexer_head_count * c.indexer_key_length)});
            ad("indexer.k_proj.weight",
               {u(c.n_embd), u(c.indexer_key_length)});
            ad("indexer.q_norm.weight", {u(c.indexer_key_length)});
            ad("indexer.k_norm.weight", {u(c.indexer_key_length)});
        }
    }
    if (!mut.drop_tensor.empty() || !mut.drop_global.empty()) {
        std::vector<SynthTensor> keep;
        for (SynthTensor& t : tensors) {
            if (t.name == mut.drop_tensor || t.name == mut.drop_global) {
                continue;
            }
            keep.push_back(std::move(t));
        }
        tensors = std::move(keep);
    }
    if (!mut.extra_tensor.empty()) {
        SynthTensor t;
        t.name = mut.extra_tensor;
        t.dims = {4};
        t.dtype = dtype_of_suffix("extra");
        tensors.push_back(std::move(t));
    }
    for (SynthTensor& t : tensors) {
        if (t.name == mut.dims_tensor) t.dims = mut.dims_override;
    }
    std::sort(tensors.begin(), tensors.end(),
              [](const SynthTensor& a, const SynthTensor& b) {
                  return a.name < b.name;
              });
    for (std::size_t k = 0; k < tensors.size(); ++k) {
        SynthTensor& t = tensors[k];
        t.nbytes = nbytes_of(t.dims, t.dtype);
        if (t.name == mut.nbytes_tensor) t.nbytes += 1;
        t.offset = static_cast<std::uint64_t>(k) * 1024;
        t.shard = static_cast<int>(k) % c.n_shards;
    }

    std::ostringstream o;
    o << "{\n";
    o << "  \"spec_version\": 1,\n";
    o << "  \"model_label\": \"synthetic-qwen4exp\",\n";
    o << "  \"architecture\": \"qwen4exp\",\n";
    o << "  \"shards\": [";
    for (int s = 0; s < c.n_shards; ++s) {
        if (s > 0) o << ", ";
        // 分片头部事实（VC01 附注 C3 用）：header_end/alignment/data_base。
        // 与 build_valid_expert_index_body 生成的 expert_index.shards 完全一致。
        const long long he = 4096;
        const long long db = (he + c.shard_alignment - 1) / c.shard_alignment * c.shard_alignment;
        o << "{\"name\": \"model-0000" << (s + 1) << "-of-00000"
          << c.n_shards << ".gguf\", \"bytes\": " << (100000000 + s)
          << ", \"sha256\": \"00\", \"header_end\": " << he
          << ", \"alignment\": " << c.shard_alignment
          << ", \"data_base\": " << db << "}";
    }
    o << "],\n";
    o << "  \"tensor_count\": " << tensors.size() << ",\n";
    o << "  \"tensors\": [\n";
    for (std::size_t k = 0; k < tensors.size(); ++k) {
        const SynthTensor& t = tensors[k];
        o << "    {\"name\": \"" << t.name << "\", \"dims\": "
          << dims_str(t.dims) << ", \"type\": \"" << t.dtype.name
          << "\", \"type_id\": " << t.dtype.type_id
          << ", \"offset\": " << t.offset << ", \"nbytes\": " << t.nbytes
          << ", \"shard\": \"model-0000" << (t.shard + 1) << "-of-00000"
          << c.n_shards << ".gguf\"}";
        o << (k + 1 == tensors.size() ? "\n" : ",\n");
    }
    o << "  ],\n";
    o << "  \"kv\": {\"block_count\": " << c.block_count
      << ", \"embedding_length\": " << c.n_embd
      << ", \"feed_forward_length\": null"
      << ", \"head_count\": " << c.n_head
      << ", \"head_count_kv\": " << c.n_head_kv
      << ", \"head_dim\": " << c.head_dim
      << ", \"value_length\": " << c.value_length
      << ", \"context_length\": 1048576"
      << ", \"rms_eps\": 9.999999974752427e-07"
      << ", \"rope_freq_base\": 10000000.0"
      << ", \"rope_sections\": [11, 11, 10, 0]},\n";
    o << "  \"tokenizer\": {\"eos_id\": 248046, \"add_bos\": false, "
         "\"add_eos\": false},\n";
    o << "  \"qwen4exp\": {\n";
    o << "    \"hyper_connection_count\": " << c.hc << ",\n";
    o << "    \"hyper_connection_low_rank\": " << c.hc_lr << ",\n";
    o << "    \"expert_count\": " << c.n_expert << ",\n";
    o << "    \"expert_used_count\": " << c.n_expert_used << ",\n";
    o << "    \"expert_feed_forward_length\": " << c.n_ff_exp << ",\n";
    o << "    \"expert_shared_feed_forward_length\": " << c.n_ff_shexp
      << ",\n";
    o << "    \"embedding_length_per_layer_input\": " << c.n_embd_per_layer
      << ",\n";
    o << "    \"full_attention_interval\": 4,\n";
    o << "    \"ssm_conv_kernel\": " << c.ssm_d_conv << ",\n";
    o << "    \"ssm_inner_size\": " << c.ssm_inner << ",\n";
    o << "    \"ssm_state_size\": " << c.ssm_state << ",\n";
    o << "    \"ssm_time_step_rank\": " << c.ssm_dt_rank << ",\n";
    o << "    \"ssm_group_count\": " << c.ssm_group << ",\n";
    o << "    \"indexer_head_count\": " << c.indexer_head_count << ",\n";
    o << "    \"indexer_key_length\": " << c.indexer_key_length << ",\n";
    o << "    \"indexer_top_k\": " << c.indexer_top_k << ",\n";
    o << "    \"ple_ngram_size\": " << c.ple_ngram << ",\n";
    o << "    \"ple_heads_per_ngram\": " << c.ple_heads_per_ngram << ",\n";
    o << "    \"ple_conv_kernel\": " << c.ple_conv_kernel << ",\n";
    o << "    \"ple_eos_token_id\": " << c.ple_eos << ",\n";
    o << "    \"ple_image_token_id\": 248056,\n";
    if (mut.override_recurrent_len < 0) {
        o << "    \"recurrent_layers\": [";
        for (std::size_t k = 0; k < recurrent.size(); ++k) {
            if (k > 0) o << ", ";
            o << (recurrent[k] ? "true" : "false");
        }
        o << "],\n";
    } else {
        o << "    \"recurrent_layers\": [";
        for (int k = 0; k < mut.override_recurrent_len; ++k) {
            if (k > 0) o << ", ";
            o << "true";
        }
        o << "],\n";
    }
    o << "    \"compress_ratios\": [";
    for (std::size_t k = 0; k < ratios.size(); ++k) {
        if (k > 0) o << ", ";
        o << ratios[k];
    }
    o << "],\n";
    o << "    \"ple_layers\": [";
    for (std::size_t k = 0; k < ple_layers.size(); ++k) {
        if (k > 0) o << ", ";
        o << ple_layers[k];
    }
    o << "],\n";
    o << "    \"ple_layer_multipliers\": [23703573157769, 20109073645365, "
         "8052911324071],\n";
    o << "    \"ple_head_offsets\": [0, 10000019],\n";
    o << "    \"ple_head_vocab_sizes\": [10000019, 10000079]\n";
    o << "  }\n";
    o << "}\n";
    return o.str();
}

// 期望层型表（给定 recurrent/ratios/ple_layers 现算，与实现独立的参照）。
bool expect_kinds(const ModelCfg& c, std::vector<Qwen4expLayerKind>& out) {
    out.assign(static_cast<std::size_t>(c.block_count),
               Qwen4expLayerKind::Ssm);
    for (int il = 0; il < c.block_count; ++il) {
        const bool rec = c.recurrent[static_cast<std::size_t>(il)] != 0;
        const bool is_ple =
            std::find(c.ple_layers.begin(), c.ple_layers.end(), il) !=
            c.ple_layers.end();
        out[static_cast<std::size_t>(il)] =
            rec ? (is_ple ? Qwen4expLayerKind::Ple : Qwen4expLayerKind::Ssm)
                : Qwen4expLayerKind::Attn;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 合成 spec 的离线用例
// ---------------------------------------------------------------------------

void test_small_kind_table_and_counts() {
    const ModelCfg c = small_cfg();
    Qwen4expPlan plan;
    const Qwen4expPlanStatus st = Qwen4expPlan::parse(make_spec(c), plan);
    if (!st.ok()) {
        report("small_kind_table", false, status_str(st));
        return;
    }
    std::vector<Qwen4expLayerKind> want;
    expect_kinds(c, want);
    bool ok = plan.layer_count() == c.block_count;
    std::string why;
    for (int il = 0; il < c.block_count && ok; ++il) {
        if (plan.layer_kind(il) != want[static_cast<std::size_t>(il)]) {
            ok = false;
            why = "层 " + std::to_string(il) + " 层型 " +
                  engine::to_string(plan.layer_kind(il)) + " 期望 " +
                  engine::to_string(want[static_cast<std::size_t>(il)]);
        }
    }
    if (ok && plan.layer_kind(1) != Qwen4expLayerKind::Attn) {
        ok = false;
        why = "合成 cfg 里层 1 应为 ATTN（证明层型不是写死 3,7,…）";
    }
    if (ok && plan.layer_kind(2) != Qwen4expLayerKind::Ple) {
        ok = false;
        why = "合成 cfg 里层 2 应为 PLE（证明 PLE 层号不是写死 1）";
    }
    if (ok && (plan.count_kind(Qwen4expLayerKind::Ssm) != 2 ||
               plan.count_kind(Qwen4expLayerKind::Ple) != 1 ||
               plan.count_kind(Qwen4expLayerKind::Attn) != 1)) {
        ok = false;
        why = "层型计数不符：SSM " +
              std::to_string(plan.count_kind(Qwen4expLayerKind::Ssm)) +
              " PLE " +
              std::to_string(plan.count_kind(Qwen4expLayerKind::Ple)) +
              " ATTN " +
              std::to_string(plan.count_kind(Qwen4expLayerKind::Attn));
    }
    report("small_kind_table", ok, why);
    if (!ok) return;

    // 每层张量数：SSM 21（14+7）、ATTN 24（14+10）、PLE 27（14+7+6）；
    // 全局 6；总数 6+21+24+27+21 = 99。
    const std::size_t want_counts[4] = {21, 24, 27, 21};
    std::string why2;
    bool ok2 = plan.globals().size() == 6 && plan.tensor_count() == 99;
    for (int il = 0; il < 4 && ok2; ++il) {
        if (plan.layer(il).tensors.size() != want_counts[il]) {
            ok2 = false;
            why2 = "层 " + std::to_string(il) + " 张量数 " +
                   std::to_string(plan.layer(il).tensors.size()) + " 期望 " +
                   std::to_string(want_counts[il]);
        }
    }
    report("small_per_layer_counts", ok2, why2);
}

void test_small_dims_and_queries() {
    const ModelCfg c = small_cfg();
    Qwen4expPlan plan;
    const Qwen4expPlanStatus st = Qwen4expPlan::parse(make_spec(c), plan);
    if (!st.ok()) {
        report("small_dims", false, status_str(st));
        return;
    }
    struct Expect {
        int layer;
        const char* slot;
        std::vector<std::uint64_t> dims;
        Qwen4expTensorCategory cat;
    };
    // 小 cfg 派生：hc_dim=32、hc_fused=6、key_dim=8、value_dim=8、
    // conv_dim=24、qkv_gate=32；n_embd=16、n_head=4、head_dim=8。
    const Expect expects[] = {
        {0, "hc_attn_down_inject", {32, 6}, Qwen4expTensorCategory::Hc},
        {0, "hc_attn_up", {4, 32}, Qwen4expTensorCategory::Hc},
        {0, "attn_qkv_gate", {16, 32}, Qwen4expTensorCategory::Ssm},
        {0, "ssm_conv1d", {4, 24}, Qwen4expTensorCategory::Ssm},
        {0, "ssm_beta_alpha", {16, 4}, Qwen4expTensorCategory::Ssm},
        {0, "ssm_out", {8, 16}, Qwen4expTensorCategory::Ssm},
        {0, "ffn_gate_exps", {16, 12, 8}, Qwen4expTensorCategory::Moe},
        {0, "ffn_down_exps", {12, 16, 8}, Qwen4expTensorCategory::Moe},
        {1, "attn_q", {16, 64}, Qwen4expTensorCategory::Attn},
        {1, "attn_k", {16, 16}, Qwen4expTensorCategory::Attn},
        {1, "attn_v", {16, 16}, Qwen4expTensorCategory::Attn},
        {1, "attn_output", {32, 16}, Qwen4expTensorCategory::Attn},
        {1, "indexer_q_proj", {16, 8}, Qwen4expTensorCategory::Indexer},
        {1, "indexer_k_proj", {16, 4}, Qwen4expTensorCategory::Indexer},
        {1, "indexer_q_norm", {4}, Qwen4expTensorCategory::Indexer},
        {2, "ple_key", {16, 32}, Qwen4expTensorCategory::Ple},
        {2, "ple_conv1d", {3, 32}, Qwen4expTensorCategory::Ple},
        {2, "attn_qkv_gate", {16, 32}, Qwen4expTensorCategory::Ssm},
    };
    std::string why;
    bool ok = true;
    for (const Expect& e : expects) {
        const Qwen4expTensor* t = plan.find_slot(e.layer, e.slot);
        if (t == nullptr) {
            ok = false;
            why = "层 " + std::to_string(e.layer) + " 找不到槽位 " + e.slot;
            break;
        }
        if (t->dims != e.dims) {
            ok = false;
            why = std::string("槽位 ") + e.slot + " dims " + dims_str(t->dims) +
                  " 期望 " + dims_str(e.dims);
            break;
        }
        if (t->category != e.cat) {
            ok = false;
            why = std::string("槽位 ") + e.slot + " 类别 " +
                  engine::to_string(t->category) + " 不符";
            break;
        }
        if (t->name != "blk." + std::to_string(e.layer) + "." + e.slot) {
            // 槽位名与 GGUF 后缀不必同名，只要求全名以 blk.<层>. 开头。
            if (t->name.rfind("blk." + std::to_string(e.layer) + ".", 0) != 0) {
                ok = false;
                why = "张量名 " + t->name + " 层号前缀不符";
                break;
            }
        }
    }
    report("small_dims", ok, why);
    if (!ok) return;

    // 查询 API：按名字 / 按全局 / 按类别。
    bool ok2 = true;
    std::string why2;
    const Qwen4expTensor* tok = plan.find_global("token_embd.weight");
    if (tok == nullptr || tok->dims != std::vector<std::uint64_t>{16, 100}) {
        ok2 = false;
        why2 = "find_global(token_embd.weight) 不符";
    }
    if (ok2) {
        const Qwen4expTensor* by_name =
            plan.find_tensor("blk.1.indexer.k_proj.weight");
        if (by_name == nullptr || by_name->slot != "indexer_k_proj" ||
            by_name->dims != std::vector<std::uint64_t>{16, 4}) {
            ok2 = false;
            why2 = "find_tensor(blk.1.indexer.k_proj.weight) 不符";
        }
    }
    if (ok2) {
        if (plan.find_tensor("blk.99.attn_q.weight") != nullptr ||
            plan.find_slot(99, "attn_q") != nullptr ||
            plan.find_slot(0, "attn_q") != nullptr ||
            plan.find_global("blk.0.attn_q.weight") != nullptr) {
            ok2 = false;
            why2 = "越界/不存在的查询应返回 nullptr";
        }
    }
    if (ok2) {
        const auto hc = plan.tensors_by_category(Qwen4expTensorCategory::Hc);
        const auto moe = plan.tensors_by_category(Qwen4expTensorCategory::Moe);
        const auto ssm = plan.tensors_by_category(Qwen4expTensorCategory::Ssm);
        const auto attn = plan.tensors_by_category(Qwen4expTensorCategory::Attn);
        const auto idx =
            plan.tensors_by_category(Qwen4expTensorCategory::Indexer);
        const auto ple = plan.tensors_by_category(Qwen4expTensorCategory::Ple);
        const auto glb = plan.tensors_by_category(Qwen4expTensorCategory::Global);
        if (hc.size() != 4 * 6 || moe.size() != 4 * 8 || ssm.size() != 3 * 7 ||
            attn.size() != 1 * 6 || idx.size() != 1 * 4 || ple.size() != 6 ||
            glb.size() != 6) {
            ok2 = false;
            why2 = "按类别计数不符：hc=" + std::to_string(hc.size()) +
                   " moe=" + std::to_string(moe.size()) +
                   " ssm=" + std::to_string(ssm.size()) +
                   " attn=" + std::to_string(attn.size()) +
                   " idx=" + std::to_string(idx.size()) +
                   " ple=" + std::to_string(ple.size()) +
                   " glb=" + std::to_string(glb.size());
        }
    }
    if (ok2) {
        // offset/shard：合成生成器按排序后序号 k 给 offset=k*1024、shard=k%2。
        const Qwen4expTensor* t = plan.find_slot(0, "attn_qkv_gate");
        if (t == nullptr || (t->offset % 1024) != 0 ||
            t->shard_index >= 2 || t->type_id != 8 || t->dtype != "Q8_0" ||
            t->nbytes != nbytes_of(t->dims, DtypeDef{"Q8_0", 8, 32, 34})) {
            ok2 = false;
            why2 = "张量条目的 offset/shard/dtype/nbytes 字段不符";
        }
    }
    report("small_queries", ok2, why2);
}

void test_main_shaped_table() {
    const ModelCfg c = main_cfg();
    Qwen4expPlan plan;
    const Qwen4expPlanStatus st = Qwen4expPlan::parse(make_spec(c), plan);
    if (!st.ok()) {
        report("main_shaped_layer_table", false, status_str(st));
        return;
    }
    std::string why;
    bool ok = plan.layer_count() == 40;
    // 层型表：SSM 29 / PLE 1（层 1）/ ATTN 10（3,7,…,39）。
    const std::vector<int> want_attn = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    for (int il = 0; il < 40 && ok; ++il) {
        const bool is_attn =
            std::find(want_attn.begin(), want_attn.end(), il) != want_attn.end();
        const Qwen4expLayerKind want =
            is_attn ? Qwen4expLayerKind::Attn
                    : (il == 1 ? Qwen4expLayerKind::Ple
                               : Qwen4expLayerKind::Ssm);
        if (plan.layer_kind(il) != want) {
            ok = false;
            why = "层 " + std::to_string(il) + " 层型 " +
                  engine::to_string(plan.layer_kind(il)) + " 期望 " +
                  engine::to_string(want);
        }
    }
    if (ok && (plan.count_kind(Qwen4expLayerKind::Ssm) != 29 ||
               plan.count_kind(Qwen4expLayerKind::Ple) != 1 ||
               plan.count_kind(Qwen4expLayerKind::Attn) != 10)) {
        ok = false;
        why = "层型计数不是 29/1/10";
    }
    for (int il = 0; il < 40 && ok; ++il) {
        const std::size_t want =
            plan.layer_kind(il) == Qwen4expLayerKind::Attn
                ? 24
                : (plan.layer_kind(il) == Qwen4expLayerKind::Ple ? 27 : 21);
        if (plan.layer(il).tensors.size() != want) {
            ok = false;
            why = "层 " + std::to_string(il) + " 张量数 " +
                  std::to_string(plan.layer(il).tensors.size()) + " 期望 " +
                  std::to_string(want);
        }
    }
    if (ok && (plan.globals().size() != 6 ||
               plan.tensor_count() != 6 + 40 * 14 + 29 * 7 + 13 + 10 * 10 ||
               plan.tensor_count() != 882)) {
        ok = false;
        why = "全局/总张量数不符：globals=" +
              std::to_string(plan.globals().size()) + " total=" +
              std::to_string(plan.tensor_count());
    }
    // 每层槽位数拆开核：共有 14、SSM 7、ATTN 10、PLE 额外 6。
    if (ok) {
        int hc = 0, moe = 0, ssm = 0, attn = 0, idx = 0, ple = 0;
        for (const auto* t :
             plan.tensors_by_category(Qwen4expTensorCategory::Hc)) {
            (void)t;
            ++hc;
        }
        for (const auto* t :
             plan.tensors_by_category(Qwen4expTensorCategory::Moe)) {
            (void)t;
            ++moe;
        }
        for (const auto* t :
             plan.tensors_by_category(Qwen4expTensorCategory::Ssm)) {
            (void)t;
            ++ssm;
        }
        for (const auto* t :
             plan.tensors_by_category(Qwen4expTensorCategory::Attn)) {
            (void)t;
            ++attn;
        }
        for (const auto* t :
             plan.tensors_by_category(Qwen4expTensorCategory::Indexer)) {
            (void)t;
            ++idx;
        }
        for (const auto* t :
             plan.tensors_by_category(Qwen4expTensorCategory::Ple)) {
            (void)t;
            ++ple;
        }
        if (hc != 40 * 6 || moe != 40 * 8 || ssm != 30 * 7 || attn != 10 * 6 ||
            idx != 10 * 4 || ple != 6) {
            ok = false;
            why = "类别计数不符：hc=" + std::to_string(hc) +
                  " moe=" + std::to_string(moe) +
                  " ssm=" + std::to_string(ssm) +
                  " attn=" + std::to_string(attn) +
                  " idx=" + std::to_string(idx) +
                  " ple=" + std::to_string(ple);
        }
    }
    report("main_shaped_layer_table", ok, why);
}

void test_main_shaped_dims_dtypes_offsets() {
    const ModelCfg c = main_cfg();
    Qwen4expPlan plan;
    const Qwen4expPlanStatus st = Qwen4expPlan::parse(make_spec(c), plan);
    if (!st.ok()) {
        report("main_shaped_dims_dtypes", false, status_str(st));
        return;
    }
    struct Sample {
        const char* name;
        std::vector<std::uint64_t> dims;
        const char* dtype;
        int type_id;
    };
    // ≥10 条关键抽样（G-engine.md §2.2 表逐项对照）。
    const Sample samples[] = {
        {"blk.0.hc_attn_down_inject.weight", {8192, 260}, "Q8_0", 8},
        {"blk.0.hc_ffn_down_inject.weight", {8192, 260}, "BF16", 30},
        {"blk.0.hc_attn_up.weight", {256, 8192}, "Q8_0", 8},
        {"blk.0.attn_qkv_gate.weight", {2048, 12288}, "Q8_0", 8},
        {"blk.0.ssm_conv1d.weight", {4, 8192}, "F32", 0},
        {"blk.0.ssm_dt.bias", {32}, "F32", 0},
        {"blk.0.ssm_a", {32}, "F32", 0},
        {"blk.0.ssm_beta_alpha.weight", {2048, 64}, "BF16", 30},
        {"blk.0.ssm_norm.weight", {128}, "F32", 0},
        {"blk.0.ssm_out.weight", {4096, 2048}, "Q8_0", 8},
        {"blk.1.ple_key.weight", {2048, 8192}, "Q8_0", 8},
        {"blk.1.ple_value.weight", {2048, 2048}, "Q8_0", 8},
        {"blk.1.ple_norm_key.weight", {8192}, "F32", 0},
        {"blk.1.ple_conv1d.weight", {4, 8192}, "BF16", 30},
        {"blk.3.attn_q.weight", {2048, 8192}, "Q8_0", 8},
        {"blk.3.attn_k.weight", {2048, 512}, "Q8_0", 8},
        {"blk.3.attn_v.weight", {2048, 512}, "Q8_0", 8},
        {"blk.3.attn_output.weight", {4096, 2048}, "Q8_0", 8},
        {"blk.3.attn_q_norm.weight", {256}, "F32", 0},
        {"blk.3.indexer.q_proj.weight", {2048, 512}, "BF16", 30},
        {"blk.3.indexer.k_proj.weight", {2048, 128}, "BF16", 30},
        {"blk.3.indexer.q_norm.weight", {128}, "F32", 0},
        {"blk.0.ffn_gate_inp.weight", {2048, 256}, "F32", 0},
        {"blk.0.ffn_gate_inp_shexp.weight", {2048}, "F32", 0},
        {"blk.0.ffn_gate_exps.weight", {2048, 512, 256}, "Q4_K", 12},
        {"blk.0.ffn_down_exps.weight", {512, 2048, 256}, "Q4_K", 12},
        {"blk.0.ffn_gate_shexp.weight", {2048, 512}, "Q8_0", 8},
        {"blk.0.ffn_down_shexp.weight", {512, 2048}, "Q8_0", 8},
        {"token_embd.weight", {2048, 248320}, "Q8_0", 8},
        {"output.weight", {2048, 248320}, "Q8_0", 8},
        {"output_hc_norm.weight", {8192}, "F32", 0},
        {"output_hc_down.weight", {8192, 256}, "BF16", 30},
        {"output_hc_up.weight", {256, 8192}, "BF16", 30},
        {"per_layer_token_embd.weight", {128, 160003584}, "IQ4_NL", 20},
    };
    std::string why;
    bool ok = true;
    for (const Sample& s : samples) {
        const Qwen4expTensor* t = plan.find_tensor(s.name);
        if (t == nullptr) {
            ok = false;
            why = std::string("找不到张量 ") + s.name;
            break;
        }
        if (t->dims != s.dims) {
            ok = false;
            why = std::string(s.name) + " dims " + dims_str(t->dims) +
                  " 期望 " + dims_str(s.dims);
            break;
        }
        if (t->dtype != s.dtype || t->type_id != s.type_id) {
            ok = false;
            why = std::string(s.name) + " dtype " + t->dtype + "(id " +
                  std::to_string(t->type_id) + ") 期望 " + s.dtype + "(id " +
                  std::to_string(s.type_id) + ")";
            break;
        }
        // nbytes 是块口径的正值（逐条由 plan 加载校验兜底；这里确认非 0）。
        if (t->nbytes == 0) {
            ok = false;
            why = std::string(s.name) + " nbytes 为 0";
            break;
        }
    }
    report("main_shaped_dims_dtypes", ok, why);
    if (!ok) return;

    // offset：合成生成器按排序后序号 ×1024；核 3 条排序序号。
    bool ok2 = true;
    std::string why2;
    std::vector<std::string> names;
    for (const Qwen4expTensor& t : plan.globals()) names.push_back(t.name);
    for (const auto& ld : plan.layers()) {
        for (const Qwen4expTensor& t : ld.tensors) names.push_back(t.name);
    }
    std::sort(names.begin(), names.end());
    for (const char* n : {"blk.0.hc_attn_down_inject.weight", "output.weight",
                          "per_layer_token_embd.weight"}) {
        const Qwen4expTensor* t = plan.find_tensor(n);
        const std::size_t idx = static_cast<std::size_t>(
            std::lower_bound(names.begin(), names.end(), n) - names.begin());
        if (t == nullptr || t->offset != idx * 1024 ||
            t->shard_index != idx % 3) {
            ok2 = false;
            why2 = std::string(n) + " offset/shard_index 与生成器不一致";
            break;
        }
    }
    report("main_shaped_offsets_shards", ok2, why2);
}

void test_negatives() {
    auto expect_fail = [](const std::string& name, const ModelCfg& c,
                          const Mutate& mut, Qwen4expPlanCode want_code,
                          const std::string& want_layer,
                          const std::string& want_tensor) {
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st =
            Qwen4expPlan::parse(make_spec(c, mut), plan);
        bool ok = !st.ok() && st.code == want_code &&
                  (contains(st.object, want_tensor) ||
                   contains(st.message, want_tensor)) &&
                  (contains(st.object, want_layer) ||
                   contains(st.message, want_layer));
        report(name, ok,
               ok ? "" : "期望 " + std::string(engine::to_string(want_code)) +
                             "（层 " + want_layer + " / 张量 " + want_tensor +
                             "），实际 " + status_str(st));
    };

    // 缺层内张量：层 1（ATTN）的 attn_q → TENSOR_MISSING，带层号 + 张量名。
    {
        Mutate m;
        m.drop_tensor = "blk.1.attn_q.weight";
        expect_fail("neg_missing_layer_tensor", small_cfg(), m,
                    Qwen4expPlanCode::TensorMissing, "层 1",
                    "blk.1.attn_q.weight");
    }
    // 缺 SSM 层张量：层 2（PLE）的 ssm_out。
    {
        Mutate m;
        m.drop_tensor = "blk.2.ssm_out.weight";
        expect_fail("neg_missing_ple_layer_ssm_tensor", small_cfg(), m,
                    Qwen4expPlanCode::TensorMissing, "层 2",
                    "blk.2.ssm_out.weight");
    }
    // 缺 PLE 额外张量：层 2 的 ple_conv1d。
    {
        Mutate m;
        m.drop_tensor = "blk.2.ple_conv1d.weight";
        expect_fail("neg_missing_ple_extra_tensor", small_cfg(), m,
                    Qwen4expPlanCode::TensorMissing, "层 2",
                    "blk.2.ple_conv1d.weight");
    }
    // 缺全局张量：output.weight。
    {
        Mutate m;
        m.drop_global = "output.weight";
        expect_fail("neg_missing_global_tensor", small_cfg(), m,
                    Qwen4expPlanCode::TensorMissing, "", "output.weight");
    }
    // 改 dims：层 0 的 hc_attn_down_inject 改成 [32,5] → TENSOR_SHAPE。
    {
        Mutate m;
        m.dims_tensor = "blk.0.hc_attn_down_inject.weight";
        m.dims_override = {32, 5};
        expect_fail("neg_shape_hc_fused", small_cfg(), m,
                    Qwen4expPlanCode::TensorShape, "层 0",
                    "blk.0.hc_attn_down_inject.weight");
    }
    // 改 dims：层 1（ATTN）的 indexer.q_proj → TENSOR_SHAPE。
    {
        Mutate m;
        m.dims_tensor = "blk.1.indexer.q_proj.weight";
        m.dims_override = {16, 16};
        expect_fail("neg_shape_indexer", small_cfg(), m,
                    Qwen4expPlanCode::TensorShape, "层 1",
                    "blk.1.indexer.q_proj.weight");
    }
    // 改 dims：主模型形状的 attn_qkv_gate [2048,12288] → [2048,8192]。
    {
        Mutate m;
        m.dims_tensor = "blk.0.attn_qkv_gate.weight";
        m.dims_override = {2048, 8192};
        expect_fail("neg_shape_qkv_gate_main", main_cfg(), m,
                    Qwen4expPlanCode::TensorShape, "层 0",
                    "blk.0.attn_qkv_gate.weight");
    }
    // 多余层内张量：blk.1.bogus.weight → TENSOR_EXTRA，带层号 + 张量名。
    {
        Mutate m;
        m.extra_tensor = "blk.1.bogus.weight";
        expect_fail("neg_extra_layer_tensor", small_cfg(), m,
                    Qwen4expPlanCode::TensorExtra, "层 1",
                    "blk.1.bogus.weight");
    }
    // 多余全局张量 / 不合法层号（blk.4.* 在 4 层模型里越界）。
    {
        Mutate m;
        m.extra_tensor = "blk.4.attn_q.weight";
        expect_fail("neg_extra_layer_out_of_range", small_cfg(), m,
                    Qwen4expPlanCode::TensorExtra, "4", "blk.4.attn_q.weight");
    }
    // 改 nbytes：层 0 的 ssm_beta_alpha → TENSOR_BYTES。
    {
        Mutate m;
        m.nbytes_tensor = "blk.0.ssm_beta_alpha.weight";
        expect_fail("neg_nbytes_mismatch", small_cfg(), m,
                    Qwen4expPlanCode::TensorBytes, "层 0",
                    "blk.0.ssm_beta_alpha.weight");
    }
    // 层型数组长度与 block_count 不一致 → LAYER_CONFIG。
    {
        Mutate m;
        m.override_recurrent_len = 3;
        expect_fail("neg_recurrent_layers_length", small_cfg(), m,
                    Qwen4expPlanCode::LayerConfig, "", "recurrent_layers");
    }
    // 层型组合非法：层 0（SSM）的 compress_ratio 改成 3 → LAYER_CONFIG 带层号。
    {
        Mutate m;
        m.override_ratio_layer = 0;
        expect_fail("neg_recurrent_with_ratio", small_cfg(), m,
                    Qwen4expPlanCode::LayerConfig, "层 0", "blk.0");
    }
    // 层型组合非法：层 1 从 ATTN 翻成 recurrent（ratio 仍为 2）→ LAYER_CONFIG。
    {
        Mutate m;
        m.override_recurrent_layer = 1;
        expect_fail("neg_attn_layer_recurrent", small_cfg(), m,
                    Qwen4expPlanCode::LayerConfig, "层 1", "blk.1");
    }
    // PLE 层不是 recurrent → LAYER_CONFIG 带层号。
    {
        Mutate m;
        m.flip_ple_recurrent = true;
        expect_fail("neg_ple_layer_not_recurrent", small_cfg(), m,
                    Qwen4expPlanCode::LayerConfig, "层 2", "blk.2");
    }
    // PLE 层越界。
    {
        // ple_layers 含越界层号：直接改 JSON。
        std::string js = make_spec(small_cfg());
        const std::string from = "\"ple_layers\": [2]";
        const std::size_t pos = js.find(from);
        if (pos != std::string::npos) {
            js.replace(pos, from.size(), "\"ple_layers\": [99]");
        }
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::parse(js, plan);
        const bool ok = !st.ok() &&
                        st.code == Qwen4expPlanCode::LayerConfig &&
                        contains(st.message, "99");
        report("neg_ple_layer_out_of_range", ok,
               ok ? "" : status_str(st));
    }
    // 未知架构 → UNSUPPORTED_ARCHITECTURE。
    {
        std::string js = make_spec(small_cfg());
        const std::string from = "\"architecture\": \"qwen4exp\"";
        const std::size_t pos = js.find(from);
        js.replace(pos, from.size(), "\"architecture\": \"qwen3\"");
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::parse(js, plan);
        const bool ok =
            !st.ok() &&
            st.code == Qwen4expPlanCode::UnsupportedArchitecture;
        report("neg_wrong_architecture", ok, ok ? "" : status_str(st));
    }
    // spec_version != 1 → PARSE_ERROR。
    {
        std::string js = make_spec(small_cfg());
        const std::string from = "\"spec_version\": 1";
        const std::size_t pos = js.find(from);
        js.replace(pos, from.size(), "\"spec_version\": 2");
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::parse(js, plan);
        const bool ok = !st.ok() && st.code == Qwen4expPlanCode::ParseError &&
                        st.object == "spec_version";
        report("neg_spec_version", ok, ok ? "" : status_str(st));
    }
    // 坏 JSON → PARSE_ERROR。
    {
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st =
            Qwen4expPlan::parse("{\"spec_version\": 1, ", plan);
        const bool ok = !st.ok() && st.code == Qwen4expPlanCode::ParseError;
        report("neg_bad_json", ok, ok ? "" : status_str(st));
    }
    // 缺 qwen4exp 段（旧版导出的 spec）→ MISSING_FIELD。
    {
        std::string js = make_spec(small_cfg());
        const std::string marker = ",\n  \"qwen4exp\": {";
        const std::size_t pos = js.find(marker);
        if (pos != std::string::npos) {
            js = js.substr(0, pos) + "\n}\n";
        }
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::parse(js, plan);
        const bool ok = !st.ok() &&
                        st.code == Qwen4expPlanCode::MissingField &&
                        st.object == "qwen4exp";
        report("neg_missing_qwen4exp_section", ok, ok ? "" : status_str(st));
    }
    // 空文本 / 空路径参数。
    {
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::parse("", plan);
        const Qwen4expPlanStatus st2 = Qwen4expPlan::load("", plan);
        const bool ok = !st.ok() &&
                        st.code == Qwen4expPlanCode::InvalidArgument &&
                        !st2.ok() &&
                        st2.code == Qwen4expPlanCode::InvalidArgument;
        report("neg_empty_input", ok, ok ? "" : status_str(st) + " / " +
                                                status_str(st2));
    }
    // 读不存在的文件 → IO_ERROR。
    {
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::load(
            "/nonexistent-g01-spec/qwen4-main.spec.json", plan);
        const bool ok = !st.ok() && st.code == Qwen4expPlanCode::IoError;
        report("neg_missing_file", ok, ok ? "" : status_str(st));
    }
}

// ---------------------------------------------------------------------------
// 真实主模型 spec（门控）
// ---------------------------------------------------------------------------

#ifndef G01_DEFAULT_SPEC
#define G01_DEFAULT_SPEC ""
#endif

void test_real_spec() {
    const char* env_flag = std::getenv("G01_RUN_REAL");
    const char* env_path = std::getenv("G01_SPEC");
    const std::string path =
        (env_path != nullptr && env_path[0] != '\0') ? env_path
                                                     : G01_DEFAULT_SPEC;
    const bool forced_off = env_flag != nullptr && std::string(env_flag) == "0";
    const bool forced_on = env_flag != nullptr && std::string(env_flag) == "1";
    const bool exists = !path.empty() && std::filesystem::exists(path);
    if (forced_off || (!exists && !forced_on)) {
        skip("real_spec_main_model",
             "spec 文件不存在（" + path +
                 "）；导出命令：python -m gguf.spec_export "
                 "<主模型目录> --out .runs/G01/qwen4-main.spec.json；"
                 "或设 G01_RUN_REAL=1 强制要求");
        return;
    }
    Qwen4expPlan plan;
    const Qwen4expPlanStatus st = Qwen4expPlan::load(path, plan);
    if (!st.ok()) {
        report("real_spec_main_model", false, status_str(st));
        return;
    }
    std::string why;
    bool ok = true;
    if (plan.layer_count() != 40 || plan.tensor_count() != 882 ||
        plan.globals().size() != 6) {
        ok = false;
        why = "层数/张量总数不符：layers=" +
              std::to_string(plan.layer_count()) + " tensors=" +
              std::to_string(plan.tensor_count()) + " globals=" +
              std::to_string(plan.globals().size());
    }
    if (ok && (plan.count_kind(Qwen4expLayerKind::Ssm) != 29 ||
               plan.count_kind(Qwen4expLayerKind::Ple) != 1 ||
               plan.count_kind(Qwen4expLayerKind::Attn) != 10 ||
               plan.layer_kind(1) != Qwen4expLayerKind::Ple)) {
        ok = false;
        why = "层型表不是 29 SSM + 1 PLE(层1) + 10 ATTN";
    }
    const std::vector<int> want_attn = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    for (int il = 0; il < 40 && ok; ++il) {
        if (plan.layer_kind(il) == Qwen4expLayerKind::Attn &&
            std::find(want_attn.begin(), want_attn.end(), il) ==
                want_attn.end()) {
            ok = false;
            why = "ATTN 层列表不符：多出层 " + std::to_string(il);
        }
        const std::size_t want =
            plan.layer_kind(il) == Qwen4expLayerKind::Attn
                ? 24
                : (plan.layer_kind(il) == Qwen4expLayerKind::Ple ? 27 : 21);
        if (ok && plan.layer(il).tensors.size() != want) {
            ok = false;
            why = "层 " + std::to_string(il) + " 张量数 " +
                  std::to_string(plan.layer(il).tensors.size()) + " 期望 " +
                  std::to_string(want);
        }
    }
    // 真实导出抽样：dims / dtype / offset / shard（2026-12-23 导出实测值）。
    struct RealSample {
        const char* name;
        std::vector<std::uint64_t> dims;
        const char* dtype;
        std::uint64_t offset;
        std::uint32_t shard_index;
    };
    const RealSample samples[] = {
        {"blk.0.hc_attn_down_inject.weight", {8192, 260}, "Q8_0",
         3704573312ULL, 2},
        {"blk.0.hc_ffn_down_inject.weight", {8192, 260}, "BF16",
         3746814080ULL, 2},
        {"blk.0.attn_qkv_gate.weight", {2048, 12288}, "Q8_0",
         3709064832ULL, 2},
        {"blk.0.ssm_beta_alpha.weight", {2048, 64}, "BF16", 3027214336ULL, 2},
        {"blk.3.attn_q.weight", {2048, 8192}, "Q8_0", 3382809344ULL, 2},
        {"blk.3.indexer.q_proj.weight", {2048, 512}, "BF16", 3379073792ULL,
         2},
        {"blk.1.ple_key.weight", {2048, 8192}, "Q8_0", 3030835200ULL, 2},
        {"blk.39.ffn_down_exps.weight", {512, 2048, 256}, "Q4_K",
         1493147648ULL, 2},
        {"token_embd.weight", {2048, 248320}, "Q8_0", 2486870016ULL, 2},
        {"output.weight", {2048, 248320}, "Q8_0", 1946525696ULL, 2},
        {"output_hc_down.weight", {8192, 256}, "BF16", 3696184704ULL, 2},
        {"per_layer_token_embd.weight", {128, 160003584}, "IQ4_NL",
         302022656ULL, 1},
    };
    for (const RealSample& s : samples) {
        if (!ok) break;
        const Qwen4expTensor* t = plan.find_tensor(s.name);
        if (t == nullptr) {
            ok = false;
            why = std::string("真实 spec 找不到 ") + s.name;
            break;
        }
        if (t->dims != s.dims || t->dtype != s.dtype ||
            t->offset != s.offset || t->shard_index != s.shard_index) {
            ok = false;
            why = std::string(s.name) + " 抽样不符：dims=" +
                  dims_str(t->dims) + " dtype=" + t->dtype + " offset=" +
                  std::to_string(t->offset) + " shard_index=" +
                  std::to_string(t->shard_index);
        }
    }
    if (ok) {
        const Qwen4expTensor* nrm = plan.find_global("output_hc_norm.weight");
        if (nrm == nullptr || nrm->dims != std::vector<std::uint64_t>{8192}) {
            ok = false;
            why = "output_hc_norm.weight 应为折叠 1D [8192]";
        }
    }
    report("real_spec_main_model", ok, why);
    if (ok) {
        std::printf(
            "[qwen4exp_plan_selftest] real spec: layers=%d ssm=%d ple=%d "
            "attn=%d globals=%zu tensors=%zu kv.block_count=%d\n",
            plan.layer_count(),
            plan.count_kind(Qwen4expLayerKind::Ssm),
            plan.count_kind(Qwen4expLayerKind::Ple),
            plan.count_kind(Qwen4expLayerKind::Attn),
            plan.globals().size(), plan.tensor_count(),
            plan.hparams().block_count);
    }
}

// ---------------------------------------------------------------------------
// VC01：spec.expert_index 段 → Qwen4expExpertIndexAnnotation（附注，非权威）
// ---------------------------------------------------------------------------

// 在既有 make_spec 生成的合成 spec 文本里追加/替换 expert_index 段。
// expert_index 是 spec.json 的顶层可选键（与 qwen4exp/kv/shards 同级），
// 不是 qwen4exp 对象内部的字段。
std::string with_expert_index(const ModelCfg& c, const std::string& expert_index_json,
                              bool replace_existing) {
    std::string js = make_spec(c);
    const std::string existing = "  \"expert_index\": ";
    const std::size_t epos = js.find(existing);
    if (replace_existing && epos != std::string::npos) {
        // 找到该顶层值的结束位置（对象：匹配花括号；数组：匹配方括号）。
        std::size_t i = epos + existing.size();
        while (i < js.size() && (js[i] == ' ' || js[i] == '\t' || js[i] == '\n' ||
                                 js[i] == '\r'))
            ++i;
        if (i < js.size() && js[i] == '{') {
            int depth = 0;
            for (; i < js.size(); ++i) {
                if (js[i] == '{') ++depth;
                else if (js[i] == '}') {
                    --depth;
                    if (depth == 0) { ++i; break; }
                }
            }
            std::size_t j = i;
            while (j < js.size() && (js[j] == ' ' || js[j] == '\t' || js[j] == '\n' ||
                                     js[j] == '\r'))
                ++j;
            if (j < js.size() && js[j] == ',') i = j + 1;
            js.erase(epos, i - epos);
        }
    } else if (epos != std::string::npos) {
        // 非 replace 模式但已存在：先删掉再加（避免重复键）。
        std::size_t i = epos + existing.size();
        while (i < js.size() && (js[i] == ' ' || js[i] == '\t' || js[i] == '\n' ||
                                 js[i] == '\r'))
            ++i;
        if (i < js.size() && js[i] == '{') {
            int depth = 0;
            for (; i < js.size(); ++i) {
                if (js[i] == '{') ++depth;
                else if (js[i] == '}') {
                    --depth;
                    if (depth == 0) { ++i; break; }
                }
            }
            std::size_t j = i;
            while (j < js.size() && (js[j] == ' ' || js[j] == '\t' || js[j] == '\n' ||
                                     js[j] == '\r'))
                ++j;
            if (j < js.size() && js[j] == ',') i = j + 1;
            js.erase(epos, i - epos);
        }
    }
    // 插入点：在最终 "}" 之前（spec 对象的最后一个键后面加逗号）。
    const std::size_t close = js.rfind('}');
    if (close == std::string::npos) return js;
    // 找到 "}" 前的最后一个非空白字符，确认它前面有逗号或者我们加一个。
    std::size_t insert_at = close;
    // 往前找最后一个非空白字符
    std::size_t last_content = close;
    while (last_content > 0 && (js[last_content - 1] == ' ' || js[last_content - 1] == '\t' ||
                                js[last_content - 1] == '\n' || js[last_content - 1] == '\r'))
        --last_content;
    // 如果最后一个非空白字符不是 '}'（即 qwen4exp 对象的结束），那说明 spec
    // 对象的最后一个键是 qwen4exp，它后面应该有 '}' 和换行。
    // 实际上 make_spec 的最后是: ...  }\n}\n（qwen4exp 的 } 然后 spec 的 }）
    // 所以 close 指向 spec 的 }，last_content 指向 qwen4exp 的 }。
    // 我们在 close 前插入 ",\n" + expert_index_json。
    std::string insertion = ",\n" + expert_index_json;
    js.insert(insert_at, insertion);
    return js;
}

// SHA-256（小写 hex），与 engine 的 sha256_hex / compiler/fingerprint 同口径，
// 用于构造 C2 的 model_fingerprint。
std::string sha256_hex(const std::string& data) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest);
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(2 * CC_SHA256_DIGEST_LENGTH);
    for (unsigned char b : digest) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0x0F]);
    }
    return out;
}

// 计算几何辅助：Q4_K 行步长、段字节（与 engine 校验口径一致）。
long long ceil_div_ll(long long a, long long b) {
    return b > 0 ? (a + b - 1) / b : 0;
}
long long row_stride_q4k(long long n) { return ceil_div_ll(n, 256) * 144; }

// 生成一份「与 spec 完全一致」的合法 expert_index 段 JSON（不含末尾逗号），
// 通过 with_expert_index 追加到 make_spec 生成的 spec 上。段/shards/几何/
// 段行全部现算自 c，指纹 = SHA-256(spec 文本)。供 C1–C11 正例与各反例基线。
//
// 分片命名/大小与 make_spec 一致：model-0000<s+1>-of-00000<n>.gguf，
// bytes=100000+s。shards 元素含 header_end/alignment/data_base（C3 头部事实）。
// segments 按 C11 行序（layer↑→seg↑→expert↑）逐段现算：张量名、shard、
// offset、length、rows、n、row_stride、align_rem、checksum（占位 64 位 hex，
// 因 C12 读字节核校验不在本附注导入期做，只核格式）。
std::string build_valid_expert_index_body(const ModelCfg& c,
                                          const std::string& fingerprint) {
    const int n_shards = c.n_shards;
    const long long bc = c.block_count;
    const long long E = c.n_expert;
    const long long n_embd = c.n_embd;
    const long long n_ff = c.n_ff_exp;
    const long long row_count = bc * E * 3;
    const long long page_size = 256;
    // 段字节：gate/up = n_ff×row_stride(n_embd)；down = n_embd×row_stride(n_ff)。
    // 每段 length = rows×row_stride（rows=out_dim）。这里只算 length 供段界用。
    auto seg_len = [&](int seg) -> long long {
        long long in_dim = (seg != 2) ? n_embd : n_ff;
        long long out_dim = (seg != 2) ? n_ff : n_embd;
        return out_dim * row_stride_q4k(in_dim);
    };
    const long long len_gate = seg_len(0);
    const long long len_up = seg_len(1);
    const long long len_down = seg_len(2);
    // 路由段放置基准：选一个「远超所有 spec 张量」的绝对偏移，使段区间不与任何
    // 非路由张量区间重叠（跨张量重叠检查按名跳过路由张量，故只需避开非路由张量）。
    // make_spec 的张量 offset=k*1024（k 为排序后序号，共约百张量），非路由张量
    // 上界 < 200000；取 SEG_BASE=4_000_000 安全越过，bytes 同步放大到容纳段区。
    const long long SEG_BASE = 4'000'000;
    // spec.shards 一致（make_spec 固定 100000+s）。故改为：把每片的段都排在
    // [0, bytes) 内且互不重叠——用 (shard, seg, expert) 线性分配 offset。
    std::ostringstream o;
    o << "  \"expert_index\": {\n";
    o << "    \"expert_index_version\": 1,\n";
    o << "    \"layout\": \"gguf_shards_route_expert_last_v1\",\n";
    o << "    \"model_fingerprint\": \"" << fingerprint << "\",\n";
    o << "    \"checksum_algorithm\": \"sha256\",\n";
    // geometry：moe_layers==[0..bc-1]，row_count==bc×E×3。
    o << "    \"geometry\": {\"block_count\": " << bc << ", \"moe_layers\": [";
    for (long long l = 0; l < bc; ++l) { if (l) o << ", "; o << l; }
    o << "], \"n_expert\": " << E << ", \"n_expert_used\": " << c.n_expert_used
      << ", \"n_embd\": " << n_embd << ", \"n_ff_exp\": " << n_ff
      << ", \"row_count\": " << row_count << "},\n";
    o << "    \"page_size\": " << page_size << ",\n";
    // shards：name/bytes/sha256 + 头部事实 header_end/alignment/data_base。
    // name/sha256 必须与 make_spec 的 spec.shards 一致（C3 逐字比对）；
    // bytes 取足够大以容纳本片所有路由段（段区从 SEG_BASE 起，见下）。
    const long long align = c.shard_alignment;
    const long long header_end = 4096;  // < bytes，所有片统一
    const long long data_base = ceil_div_ll(header_end, align) * align;
    // 先现算每片段区（从 SEG_BASE 起按页紧密排布）以核 bytes 足够大。
    std::vector<long long> shard_seg_end(n_shards, SEG_BASE);
    for (long long idx = 0; idx < row_count; ++idx) {
        const long long si = idx % n_shards;
        const long long seg = (idx % (E * 3)) / E;
        const long long len = (seg == 2) ? len_down : (seg == 1 ? len_up : len_gate);
        long long off = shard_seg_end[static_cast<std::size_t>(si)];
        off = ceil_div_ll(off, page_size) * page_size;
        shard_seg_end[static_cast<std::size_t>(si)] = off + len;
    }
    // make_spec 的 bytes 必须 ≥ 本片段区终点；用固定大值（100000000）确保容纳，
    // 且 make_spec 与生成器用同一常量。
    const long long kShardBytes = 100000000;
    o << "    \"shards\": [";
    for (int s = 0; s < n_shards; ++s) {
        if (s) o << ", ";
        const long long bytes = kShardBytes + s;
        o << "{\"name\": \"model-0000" << (s + 1) << "-of-00000" << n_shards
          << ".gguf\", \"bytes\": " << bytes << ", \"sha256\": \"00\", "
          << "\"header_end\": " << header_end << ", \"alignment\": " << align
          << ", \"data_base\": " << data_base << "}";
    }
    o << "],\n";
    // segments：按行序 layer↑→seg↑→expert↑。offset 逐段在所属分片内从 SEG_BASE
    // 起按页紧密排布，保证同分片不重叠、offset+length ≤ bytes、align_rem 一致，
    // 且段区远超所有 spec 张量（跨张量重叠检查按名跳过路由张量）。
    o << "    \"segments\": [";
    bool first = true;
    std::vector<long long> cursor(n_shards, SEG_BASE);  // 每片段区当前终点
    for (long long idx = 0; idx < row_count; ++idx) {
        const long long per_layer = E * 3;
        const long long layer = idx / per_layer;
        const long long rem = idx % per_layer;
        const long long seg = rem / E;
        const long long expert = rem % E;
        const char* seg_name = (seg == 0) ? "gate" : (seg == 1) ? "up" : "down";
        const long long len = (seg == 2) ? len_down : (seg == 1 ? len_up : len_gate);
        const long long si = idx % n_shards;
        long long off = ceil_div_ll(cursor[static_cast<std::size_t>(si)], page_size) *
                        page_size;
        cursor[static_cast<std::size_t>(si)] = off + len;
        const long long in_dim = (seg != 2) ? n_embd : n_ff;
        const long long out_dim = (seg != 2) ? n_ff : n_embd;
        const long long rs = row_stride_q4k(in_dim);
        const long long align_rem = off % page_size;
        if (!first) o << ", ";
        first = false;
        o << "{\"layer\": " << layer << ", \"expert\": " << expert << ", \"seg\": "
          << seg << ", \"tensor\": \"blk." << layer << ".ffn_" << seg_name
          << "_exps.weight\", \"shard\": \"model-0000" << (si + 1) << "-of-00000"
          << n_shards << ".gguf\", \"shard_index\": " << si << ", \"offset\": " << off
          << ", \"length\": " << len << ", \"rows\": " << out_dim << ", \"n\": "
          << in_dim << ", \"row_stride\": " << rs << ", \"dtype\": \"Q4_K\", "
          << "\"type_id\": 12, \"align_rem\": " << align_rem << ", \"checksum\": \""
          << std::string(64, 'a') << "\"}";
    }
    o << "]\n";
    o << "  }\n";
    return o.str();
}

// 从 spec 文本剔除顶层 "expert_index" 键（与 engine 的 strip_expert_index_key
// 同口径），得到「独立 spec.json 正文」字节。
std::string strip_expert_index_key(const std::string& spec_text) {
    const std::string key = "\"expert_index\"";
    const std::size_t k = spec_text.find(key);
    if (k == std::string::npos) return spec_text;
    std::size_t i = k + key.size();
    auto skip_ws = [&]() {
        while (i < spec_text.size() &&
               (spec_text[i] == ' ' || spec_text[i] == '\t' ||
                spec_text[i] == '\n' || spec_text[i] == '\r' || spec_text[i] == ':'))
            ++i;
    };
    skip_ws();
    if (i >= spec_text.size()) return spec_text;
    const char open = spec_text[i];
    const char close = (open == '{') ? '}' : (open == '[') ? ']' : '\0';
    if (close == '\0') return spec_text;
    int depth = 0;
    std::size_t j = i;
    bool in_str = false, esc = false;
    for (; j < spec_text.size(); ++j) {
        char ch = spec_text[j];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') { in_str = true; continue; }
        if (ch == open) ++depth;
        else if (ch == close) {
            --depth;
            if (depth == 0) { ++j; break; }
        }
    }
    std::size_t end = j;
    std::size_t m = end;
    while (m < spec_text.size() &&
           (spec_text[m] == ' ' || spec_text[m] == '\t' ||
            spec_text[m] == '\n' || spec_text[m] == '\r'))
        ++m;
    if (m < spec_text.size() && spec_text[m] == ',') end = m + 1;
    return spec_text.substr(0, k) + spec_text.substr(end);
}

// C2 指纹口径：model_fingerprint = SHA-256(独立 spec.json 字节) —— 附表不属
// spec.json 正文。故指纹对「剔除 expert_index 键后的 spec 文本」计算（与 engine
// 的 strip+hash 同口径）。装配：先插占位段得最终 spec，strip 后取指纹，写回段内。
std::string make_spec_with_valid_expert_index(const ModelCfg& c) {
    std::string out = with_expert_index(
        c, build_valid_expert_index_body(c, std::string(64, '0')), false);
    const std::string fp = sha256_hex(strip_expert_index_key(out));
    const std::string real = build_valid_expert_index_body(c, fp);
    const std::string placeholder =
        build_valid_expert_index_body(c, std::string(64, '0'));
    const std::size_t pos = out.find(placeholder);
    if (pos != std::string::npos) out.replace(pos, placeholder.size(), real);
    return out;
}

// 反例用：把一段（可能被改坏的）expert_index 文本插进 spec，并把段内
// model_fingerprint 重算为 SHA-256(strip(最终 spec)) —— 使 C2 始终通过，让各反例
// 精确命中各自要验的校验码（不被 C2 抢先）。
std::string spec_with(const ModelCfg& c, std::string seg_body) {
    std::string out = with_expert_index(c, seg_body, false);
    const std::string fp = sha256_hex(strip_expert_index_key(out));
    const std::string key = "\"model_fingerprint\": \"";
    const std::size_t k = out.find(key);
    if (k != std::string::npos) {
        const std::size_t vstart = k + key.size();
        const std::size_t vend = out.find('"', vstart);
        if (vend != std::string::npos) {
            out.replace(vstart, vend - vstart, fp);
        }
    }
    return out;
}

void test_expert_index_annotation() {
    const ModelCfg c = small_cfg();

    // 基线：一份「与 spec 完全一致」的合法 expert_index 段（C1–C11 全过）。
    const std::string valid_seg = build_valid_expert_index_body(c, std::string(64, '0'));
    const std::string good_spec = make_spec_with_valid_expert_index(c);
    // 便捷：断言拒收且错误码匹配。各反例用自由函数 spec_with(c, bad) 装配
    // （重算指纹使 C2 通过，精确命中各自校验码）。
    auto reject = [&](const std::string& name, const std::string& spec,
                      Qwen4expPlanCode code) {
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::parse(spec, plan);
        const bool ok = !st.ok() && st.code == code;
        report(name, ok, ok ? "" : "应拒收且码=" + std::string(engine::to_string(code)) +
                                       "，实际 " + status_str(st));
    };

    // 1) 正例：合法 expert_index 段 → 附注回填，has_expert_index_annotation()==true。
    {
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::parse(good_spec, plan);
        bool ok = st.ok();
        std::string why = ok ? "" : status_str(st);
        if (ok && !plan.has_expert_index_annotation()) {
            ok = false;
            why = "合法 expert_index 段未被采集（has_expert_index_annotation==false）";
        }
        if (ok) {
            const auto& a = plan.expert_index_annotation();
            const long long row_count =
                static_cast<long long>(c.block_count) * c.n_expert * 3;
            if (a.expert_index_version != engine::K_EXPERT_INDEX_VERSION) {
                ok = false;
                why = "expert_index_version 回填不符";
            } else if (a.layout != "gguf_shards_route_expert_last_v1") {
                ok = false;
                why = "layout 回填不符：" + a.layout;
            } else if (a.checksum_algorithm != "sha256") {
                ok = false;
                why = "checksum_algorithm 回填不符";
            } else if (a.page_size != 256) {
                ok = false;
                why = "page_size 回填不符";
            } else if (a.shard_count != static_cast<std::size_t>(c.n_shards)) {
                ok = false;
                why = "shard_count 回填不符";
            } else if (a.segment_count != static_cast<std::size_t>(row_count)) {
                ok = false;
                why = "segment_count 回填不符";
            } else if (a.model_fingerprint !=
                       sha256_hex(strip_expert_index_key(good_spec))) {
                ok = false;
                why = "model_fingerprint 与 SHA-256(spec) 不符";
            }
        }
        report("expert_index_annotation_valid", ok, why);
    }

    // 2) 无该段 = 非错误回退（旧 spec 无此段照常加载，附注标记未采集）。
    {
        Qwen4expPlan plan;
        const Qwen4expPlanStatus st = Qwen4expPlan::parse(make_spec(c), plan);
        const bool ok = st.ok() && !plan.has_expert_index_annotation() &&
                        plan.expert_index_annotation().expert_index_version == 0;
        report("expert_index_absent_not_error", ok,
               ok ? "" : "缺 expert_index 段应视为非错误回退，实际 " + status_str(st));
    }

    // C1：未知版本（!= 1）→ EIA_UNKNOWN。
    {
        std::string bad = valid_seg;
        const std::string from = "\"expert_index_version\": 1";
        bad.replace(bad.find(from), from.size(), "\"expert_index_version\": 2");
        reject("eia_c1_unknown_version", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexUnknown);
    }

    // C1：未知 layout → EIA_UNKNOWN。
    {
        std::string bad = valid_seg;
        const std::string from = "\"layout\": \"gguf_shards_route_expert_last_v1\"";
        bad.replace(bad.find(from), from.size(),
                    "\"layout\": \"layer_expert_segment\"");
        reject("eia_c1_unknown_layout", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexUnknown);
    }

    // C1：未知 checksum_algorithm → EIA_UNKNOWN。
    {
        std::string bad = valid_seg;
        const std::string from = "\"checksum_algorithm\": \"sha256\"";
        bad.replace(bad.find(from), from.size(), "\"checksum_algorithm\": \"md5\"");
        reject("eia_c1_unknown_checksum_algo", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexUnknown);
    }

    // C1：含未定义顶层键 → EIA_UNKNOWN。
    {
        std::string bad = valid_seg;
        const std::string anchor = "\"segments\": [";
        bad.insert(bad.find(anchor), "\"bogus_key\": 1, ");
        reject("eia_c1_unknown_field", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexUnknown);
    }

    // C2：model_fingerprint 与 SHA-256(spec) 不符 → EIA_SPEC_MISMATCH。
    // 本条故意不重算指纹（用原始 with_expert_index），保留「错误指纹」。
    {
        std::string bad = valid_seg;
        const std::string from = "\"model_fingerprint\": \"" + std::string(64, '0');
        const std::size_t pos = bad.find(from);
        bad.replace(pos, from.size(), "\"model_fingerprint\": \"" + std::string(64, 'f'));
        reject("eia_c2_fingerprint_mismatch", with_expert_index(c, bad, false),
               Qwen4expPlanCode::ExpertIndexMismatch);
    }

    // C3：分片头部事实 data_base 重算不符 → EIA_SHARD_MISMATCH。
    {
        std::string bad = valid_seg;
        const std::string from = "\"header_end\": 4096, \"alignment\": 32, "
                                 "\"data_base\": 4096";
        bad.replace(bad.find(from), from.size(),
                    "\"header_end\": 4096, \"alignment\": 32, \"data_base\": 9999");
        reject("eia_c3_data_base_mismatch", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexShard);
    }

    // C3：分片 alignment > 2^20 → EIA_BAD_ALIGNMENT。alignment 取自「实测分片头」
    // （spec.shards.alignment），附表 shards 须与之相等；故用高对齐配置让实测值
    // 越界（附表同步生成高对齐，先过头部事实一致性，再由 >2^20 拒）。
    {
        ModelCfg hc = c;
        hc.shard_alignment = 2097152;  // 2^21
        const std::string seg =
            build_valid_expert_index_body(hc, std::string(64, '0'));
        reject("eia_c3_alignment_too_big",
               spec_with(hc, seg), Qwen4expPlanCode::ExpertIndexAlignment);
    }

    // C4：几何现算自 spec.kv/qwen4exp（非附表 geometry 字段）。几何各维为正整数
    // 由 read_kv/read_qwen4exp 的 read_positive_int 先行保证（非正即 MISSING_FIELD
    // 拒收），附表的 C4 几何校验是其防御性复核。故 C4 不另设反例（避免与 read_kv
    // 的 MISSING_FIELD 抢先），几何正向由正例 expert_index_annotation_valid 覆盖。

    // C8：n_embd > 2^20 → EIA_KERNEL_LIMIT。改 spec.kv.embedding_length 为 2^21。
    {
        ModelCfg gc = c;
        std::string spec = with_expert_index(
            c, build_valid_expert_index_body(gc, std::string(64, '0')), false);
        const std::string from = "\"embedding_length\": 16";
        const std::string to = "\"embedding_length\": 2097152";
        const std::size_t p = spec.find(from);
        if (p != std::string::npos) {
            spec.replace(p, from.size(), to);
            const std::string fp = sha256_hex(strip_expert_index_key(spec));
            const std::string key = "\"model_fingerprint\": \"";
            const std::size_t k = spec.find(key);
            spec.replace(k + key.size(), 64, fp);
        }
        reject("eia_c8_n_embd_over_limit", spec,
               Qwen4expPlanCode::ExpertIndexLimit);
    }

    // C4（附表 geometry 对象）：moe_layers != [0..bc-1]（改首元素 0→99 越界/不连续）
    //     → EIA_BAD_GEOMETRY。
    {
        std::string bad = valid_seg;
        const std::string from = "\"moe_layers\": [0,";
        bad.replace(bad.find(from), from.size(), "\"moe_layers\": [99,");
        reject("eia_c4_moe_layers_out_of_range", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexGeometry);
    }

    // C4：moe_layers 长度 != block_count（截断掉末元素）→ EIA_BAD_GEOMETRY。
    {
        std::string bad = valid_seg;
        // moe_layers 形如 [0, 1, 2, 3]（bc=4）；把 "3]" 改成 "2]"（长度变 3）。
        const std::string from = ", 3]";
        const std::size_t p = bad.find(from);
        if (p != std::string::npos) bad.replace(p, from.size(), "]");
        reject("eia_c4_moe_layers_length", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexGeometry);
    }

    // C4：row_count != moe_layers×n_expert×3（+1）→ EIA_BAD_GEOMETRY。
    {
        std::string bad = valid_seg;
        const std::string from = "\"row_count\": 96";
        bad.replace(bad.find(from), from.size(), "\"row_count\": 97");
        reject("eia_c4_row_count_mismatch", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexGeometry);
    }

    // C4：geometry 含未定义字段 → EIA_BAD_GEOMETRY。
    {
        std::string bad = valid_seg;
        const std::string anchor = "\"row_count\": 96}";
        bad.replace(bad.find(anchor), anchor.size(),
                    "\"row_count\": 96, \"bogus\": 1}");
        reject("eia_c4_geometry_unknown_field", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexGeometry);
    }

    // C7：段 row_stride 与 ceil(n/256)×144 不符（small_cfg n=16→144，改 145）
    //     → EIA_BAD_TYPE。
    {
        std::string bad = valid_seg;
        const std::string from = "\"row_stride\": 144";
        bad.replace(bad.find(from), from.size(), "\"row_stride\": 145");
        reject("eia_c7_row_stride_mismatch", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexChecksum);
    }

    // C7：段 length != rows×row_stride → EIA_BAD_TYPE。
    {
        std::string bad = valid_seg;
        const std::string from = "\"length\": 2304";
        bad.replace(bad.find(from), from.size(), "\"length\": 2305");
        reject("eia_c7_length_mismatch", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexChecksum);
    }

    // C6：段非 Q4_K（type_id 12→8）→ EIA_BAD_TENSOR。
    {
        std::string bad = valid_seg;
        const std::string from = "\"type_id\": 12";
        bad.replace(bad.find(from), from.size(), "\"type_id\": 8");
        reject("eia_c6_bad_tensor_type", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexTensor);
    }

    // C9：段界超分片大小（首段 offset 改到接近分片末尾）→ EIA_OUT_OF_RANGE。
    // 段区从 SEG_BASE 起，故把首段 offset 改成近末尾的大值。
    {
        std::string bad = valid_seg;
        const std::string key = "\"offset\": ";
        const std::size_t p = bad.find(key);
        if (p != std::string::npos) {
            const std::size_t vs = p + key.size();
            const std::size_t ve = bad.find(',', vs);
            bad.replace(vs, ve - vs, "99999999");
        }
        reject("eia_c9_segment_out_of_range", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexRange);
    }

    // C10：段间重叠（把同分片的次段 offset 改成与首段相同）→ EIA_OVERLAP。
    // 同分片段相隔 n_shards 个序号（idx % n_shards 相同）。把第 (n_shards+1)
    // 段的 offset 改成与第 1 段相同，且两段同分片、区间相交。
    {
        std::string bad = valid_seg;
        const std::string key = "\"offset\": ";
        auto nth_offset = [&](int n) -> std::pair<std::size_t, std::string> {
            std::size_t p = std::string::npos;
            for (int i = 0; i <= n; ++i) p = bad.find(key, p == std::string::npos ? 0 : p + 1);
            std::size_t vs = p + key.size();
            std::size_t ve = bad.find(',', vs);
            return {vs, bad.substr(vs, ve - vs)};
        };
        auto o0 = nth_offset(0);
        auto o1 = nth_offset(static_cast<int>(c.n_shards));
        if (o1.first != std::string::npos) {
            bad.replace(o1.first, o1.second.size(), o0.second);
        }
        reject("eia_c10_segment_overlap", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexOverlap);
    }

    // C11：段行序不符（交换头两段，各自内部自洽但顺序错乱 layer↑→seg↑→expert↑）
    //     → EIA_DUPLICATE_ROW。
    {
        std::string bad = valid_seg;
        const std::string anchor = "\"segments\": [";
        std::size_t s = bad.find(anchor) + anchor.size();
        // 定位第 1、2 个段对象 {...}。
        auto find_obj = [&](std::size_t from) -> std::pair<std::size_t, std::size_t> {
            std::size_t ob = bad.find('{', from);
            int d = 0;
            std::size_t i = ob;
            for (; i < bad.size(); ++i) {
                if (bad[i] == '{') ++d;
                else if (bad[i] == '}') { --d; if (d == 0) break; }
            }
            return {ob, i + 1};
        };
        auto o1 = find_obj(s);
        auto o2 = find_obj(o1.second);
        std::string seg1 = bad.substr(o1.first, o1.second - o1.first);
        std::string seg2 = bad.substr(o2.first, o2.second - o2.first);
        bad.replace(o1.first, o2.second - o1.first, seg2 + ", " + seg1);
        reject("eia_c11_row_order", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexRow);
    }

    // C11：段行数 != row_count（删一段）→ EIA_DUPLICATE_ROW。
    {
        std::string bad = valid_seg;
        const std::string anchor = "\"segments\": [";
        std::size_t close = bad.rfind(']');
        std::size_t obj_end = bad.rfind('}', close);
        std::size_t obj_start = bad.rfind('{', obj_end);
        std::size_t del_start = obj_start;
        if (obj_start >= 2 && bad.compare(obj_start - 2, 2, ", ") == 0) {
            del_start = obj_start - 2;
        }
        bad.erase(del_start, obj_end + 1 - del_start);
        reject("eia_c11_row_count_mismatch", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexRow);
    }

    // C11：checksum 非 64 位 hex → EIA_BAD_TYPE。
    {
        std::string bad = valid_seg;
        const std::string from = "\"checksum\": \"" + std::string(64, 'a');
        bad.replace(bad.find(from), from.size(), "\"checksum\": \"xyz");
        reject("eia_c11_bad_checksum_format", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexChecksum);
    }

    // C11：align_rem != offset % page_size（首段 align_rem 0→1）→ EIA_BAD_TYPE。
    {
        std::string bad = valid_seg;
        const std::string from = "\"align_rem\": 0";
        bad.replace(bad.find(from), from.size(), "\"align_rem\": 1");
        reject("eia_c11_align_rem_mismatch", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexChecksum);
    }

    // expert_index 不是对象（是数组）→ PARSE_ERROR。
    {
        reject("expert_index_not_object_rejected",
               with_expert_index(c, "  \"expert_index\": [],\n", false),
               Qwen4expPlanCode::ParseError);
    }

    // C3：shards 为空数组 → EIA_SHARD_MISMATCH。
    {
        std::string bad = valid_seg;
        const std::string from = "\"shards\": [{";
        const std::size_t pos = bad.find(from);
        std::size_t arr_end = bad.find(']', pos);
        bad.replace(pos, arr_end + 1 - pos, "\"shards\": []");
        reject("eia_c3_empty_shards", spec_with(c, bad),
               Qwen4expPlanCode::ExpertIndexShard);
    }
}

}  // namespace

int main() {
    test_small_kind_table_and_counts();
    test_small_dims_and_queries();
    test_main_shaped_table();
    test_main_shaped_dims_dtypes_offsets();
    test_negatives();
    test_real_spec();
    test_expert_index_annotation();

    std::printf(
        "[qwen4exp_plan_selftest] 总计：通过 %d / 失败 %d / 跳过 %d\n",
        g_ran - g_failures, g_failures, g_skipped);
    return g_failures == 0 ? 0 : 1;
}
