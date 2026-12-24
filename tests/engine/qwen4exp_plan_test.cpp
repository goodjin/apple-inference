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
#include <sstream>
#include <string>
#include <utility>
#include <vector>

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
        o << "{\"name\": \"model-0000" << (s + 1) << "-of-00000"
          << c.n_shards << ".gguf\", \"bytes\": " << (100000 + s)
          << ", \"sha256\": \"00\"}";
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

}  // namespace

int main() {
    test_small_kind_table_and_counts();
    test_small_dims_and_queries();
    test_main_shaped_table();
    test_main_shaped_dims_dtypes_offsets();
    test_negatives();
    test_real_spec();

    std::printf(
        "[qwen4exp_plan_selftest] 总计：通过 %d / 失败 %d / 跳过 %d\n",
        g_ran - g_failures, g_failures, g_skipped);
    return g_failures == 0 ? 0 : 1;
}
