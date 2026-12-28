// tests/compiler/f03_plan_test.cpp —— F03 Plan 与 compile 子命令自测
// （卡 F03.plan.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §1.3 / §4 / §11.1 / §13 / §16。
//
// 用例清单：
//   1. json_parser_roundtrip        JSON 解析/写出往返、转义、嵌套 >64 拒绝、畸形拒绝
//   2. header_layout                256 字节文件头逐字段核对（magic/version/header_len/
//                                   payload_sha256/plan_sha256/零填充）
//   3. roundtrip_and_self_consistency
//                                   序列化→反序列化：phase/eos/ops/buffers/kernels 逐项
//                                   一致；小模型 479 op、33 buffer（5 Scratch 槽 +
//                                   28 KV）、scratch_bytes=294912、state_bytes=1174405120
//   4. op_and_kernel_split          prefill 用 Gemm（197 个 gemm_q4_1）、decode 用
//                                   Gemv（197 个 gemv_q4_1）；EmbeddingLookup 走 CPU gather
//   5. key_changes                  phase / device_key / model_sha256 变 → 键变；同输入稳定；
//                                   非法 phase / 非 hex 模型指纹 → 空键
//   6. compile_idempotent_no_rewrite
//                                   同输入两次原子发布：第二次 wrote=false、文件不重写；
//                                   不同 model_sha256 → 键不同、文件不同
//   7. unknown_version              version=2 → PLAN_UNKNOWN_VERSION
//   8. bad_magic                    magic 篡改 / 空文件 → PLAN_BAD_MAGIC
//   9. payload_sha_tamper           payload 翻一字节 → PLAN_CORRUPTED
//  10. plan_sha_tamper              plan_sha256 字段翻一字节 → PLAN_CORRUPTED
//  11. model_sha_mismatch           期望模型指纹不匹配 → PLAN_MODEL_MISMATCH
//  12. half_write_truncated         截断的 .plan 文件加载失败（不误用）
//  13. temp_file_and_atomic_failure 遗留 .tmp.<pid> 被清理且不可加载；发布失败不留正式
//                                   半写文件；目标损坏时原子替换
//  14. compile_exit_codes           compile：缺 spec / 畸形 spec / 缺字段 → 2；
//                                   不存在模型 → 2；不支持架构 → 3；坏 GGUF → 3
//  15. compile_main_usage           compileMain 缺参数 / 未知选项 → 2
//  16. real_model_smoke（门控：F03_PLAN_RUN_REAL=1 + F03_PLAN_SPEC + F03_PLAN_MODEL）
//                                   真小模型 compile 两次：两份 Plan、摘要字段齐全、
//                                   op_count=479、buffer_count=33、第二次不重写
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "compile_cmd.hpp"
#include "fingerprint.hpp"
#include "ir.hpp"
#include "json.hpp"
#include "plan.hpp"
#include "planner.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "exit_codes.h"

namespace {

namespace fs = std::filesystem;

using compiler::ir::Ir;
using compiler::ir::OpKind;
using compiler::ir::Phase;
using compiler::ir::Shape;
using compiler::ir::Spec;
using compiler::plan::Code;
using compiler::plan::PlanDocument;
using compiler::plan::Status;

// 小模型实测超参（设计稿 §14 KV 实测值）。
constexpr int kLayers = 28;
constexpr int kN_embd = 896;
constexpr int kN_ff = 2560;
constexpr int kHeads = 14;
constexpr int kHeadsKv = 2;
constexpr int kHeadDim = 64;
constexpr int kContext = 40960;
constexpr int kN_vocab = 65536;
constexpr double kRmsEps = 9.999999974752427e-07;
constexpr double kRopeFreqBase = 1e6;
constexpr int kExpectedOps = kLayers * 17 + 3;  // 479
constexpr int kExpectedBuffers = 5 + kLayers;   // 5 Scratch 槽 + 28 KV = 33
constexpr int kExpectedGemm = kLayers * 7 + 1;  // 197
constexpr std::uint64_t kQwen3ScratchBytes = 294912;
constexpr std::uint64_t kQwen3StateBytes = 41943040ull * kLayers;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure) {
    ++g_ran;
    if (passed) {
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    std::fflush(stdout);
}

// 与小模型一致的 spec（§1.2 字段）。
Spec make_small_spec() {
    Spec spec;
    spec.spec_version = 1;
    spec.model_label = "MNN-Pocket-0.3B-Instruct-Q4_1";
    spec.architecture = "qwen3";
    spec.kv.block_count = kLayers;
    spec.kv.embedding_length = kN_embd;
    spec.kv.feed_forward_length = kN_ff;
    spec.kv.head_count = kHeads;
    spec.kv.head_count_kv = kHeadsKv;
    spec.kv.head_dim = kHeadDim;
    spec.kv.value_length = kHeadDim;
    spec.kv.context_length = kContext;
    spec.kv.rms_eps = kRmsEps;
    spec.kv.rope_freq_base = kRopeFreqBase;
    spec.kv.rope_sections.clear();
    spec.tokenizer.eos_id = 65512;
    spec.tokenizer.add_bos = false;
    spec.tokenizer.add_eos = false;

    auto add = [&spec](const std::string& name, Shape dims, const std::string& type) {
        compiler::ir::TensorSpec t;
        t.name = name;
        t.dims = std::move(dims);
        t.type = type;
        t.shard = "MNN-Pocket-0.3B-Instruct-Q4_1.gguf";
        spec.tensors.push_back(std::move(t));
    };
    add("token_embd.weight", Shape{kN_embd, kN_vocab}, "Q4_1");
    add("output_norm.weight", Shape{kN_embd}, "F32");
    for (int il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add(p + "attn_norm.weight", Shape{kN_embd}, "F32");
        add(p + "attn_q.weight", Shape{kN_embd, kHeads * kHeadDim}, "Q4_1");
        add(p + "attn_q_norm.weight", Shape{kHeadDim}, "F32");
        add(p + "attn_k.weight", Shape{kN_embd, kHeadsKv * kHeadDim}, "Q4_1");
        add(p + "attn_k_norm.weight", Shape{kHeadDim}, "F32");
        add(p + "attn_v.weight", Shape{kN_embd, kHeadsKv * kHeadDim}, "Q4_1");
        add(p + "attn_output.weight", Shape{kHeads * kHeadDim, kN_embd}, "Q4_1");
        add(p + "ffn_norm.weight", Shape{kN_embd}, "F32");
        add(p + "ffn_gate.weight", Shape{kN_embd, kN_ff}, "Q4_1");
        add(p + "ffn_up.weight", Shape{kN_embd, kN_ff}, "Q4_1");
        add(p + "ffn_down.weight", Shape{kN_ff, kN_embd}, "Q4_1");
    }
    spec.tensor_count = static_cast<int>(spec.tensors.size());
    compiler::ir::ShardSpec shard;
    shard.name = "MNN-Pocket-0.3B-Instruct-Q4_1.gguf";
    shard.bytes = 191896672;
    shard.sha256 = "a281c127e388b16537fd3f5d31ab32d3f87739e6dc514ac1093c80d9eac8d097";
    spec.shards.push_back(shard);
    return spec;
}

const std::string kModelShaA =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const std::string kModelShaB =
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

// 构建一份 phase 对应的 PlanDocument（小模型 28 层）。
bool build_doc(Phase phase, const std::string& model_sha, PlanDocument* doc, std::string* err) {
    const Spec spec = make_small_spec();
    Ir ir;
    const auto st = compiler::ir::build_ir(spec, phase, &ir);
    if (!st.ok()) {
        *err = std::string("build_ir 失败: ") + compiler::ir::to_string(st.code) + " " + st.message;
        return false;
    }
    compiler::planner::Plan layout;
    const auto ps = compiler::planner::plan(ir, &layout);
    if (!ps.ok()) {
        *err = std::string("planner 失败: ") + compiler::planner::to_string(ps.code) + " " +
               ps.message;
        return false;
    }
    *doc = compiler::plan::make_document(ir, layout, phase, model_sha, true, 65512);
    return true;
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_file(const fs::path& p, const std::string& data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

fs::path make_temp_dir() {
    const char* tmpdir = std::getenv("TMPDIR");
    fs::path base = (tmpdir != nullptr && *tmpdir != '\0') ? fs::path(tmpdir)
                                                           : fs::temp_directory_path();
    const fs::path dir = base / ("f03_plan_test_" + std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir;
}

void flip_byte(std::string* s, std::size_t offset) {
    (*s)[offset] = static_cast<char>(static_cast<unsigned char>((*s)[offset]) ^ 0x01);
}

std::string spec_to_json_text(const Spec& spec) {
    using compiler::json::Value;
    Value root = Value::object();
    root.set("spec_version", Value::integer(spec.spec_version));
    root.set("model_label", Value::string(spec.model_label));
    root.set("architecture", Value::string(spec.architecture));
    Value shards = Value::array();
    for (const auto& shard : spec.shards) {
        Value item = Value::object();
        item.set("name", Value::string(shard.name));
        item.set("bytes", Value::integer(static_cast<std::int64_t>(shard.bytes)));
        item.set("sha256", Value::string(shard.sha256));
        shards.push(std::move(item));
    }
    root.set("shards", std::move(shards));
    root.set("tensor_count", Value::integer(spec.tensor_count));
    Value tensors = Value::array();
    for (const auto& t : spec.tensors) {
        Value item = Value::object();
        item.set("name", Value::string(t.name));
        Value dims = Value::array();
        for (std::int64_t d : t.dims) dims.push(Value::integer(d));
        item.set("dims", std::move(dims));
        item.set("type", Value::string(t.type));
        std::uint32_t type_id = 0;
        compiler::fingerprint::ggml_type_id_from_name(t.type, &type_id);
        item.set("type_id", Value::integer(static_cast<std::int64_t>(type_id)));
        item.set("offset", Value::integer(static_cast<std::int64_t>(t.offset)));
        item.set("nbytes", Value::integer(static_cast<std::int64_t>(t.nbytes)));
        item.set("shard", Value::string(t.shard));
        tensors.push(std::move(item));
    }
    root.set("tensors", std::move(tensors));
    Value kv = Value::object();
    kv.set("block_count", Value::integer(spec.kv.block_count));
    kv.set("embedding_length", Value::integer(spec.kv.embedding_length));
    kv.set("feed_forward_length", Value::integer(spec.kv.feed_forward_length));
    kv.set("head_count", Value::integer(spec.kv.head_count));
    kv.set("head_count_kv", Value::integer(spec.kv.head_count_kv));
    kv.set("head_dim", Value::integer(spec.kv.head_dim));
    kv.set("value_length", Value::integer(spec.kv.value_length));
    kv.set("context_length", Value::integer(spec.kv.context_length));
    kv.set("rms_eps", Value::number(spec.kv.rms_eps));
    kv.set("rope_freq_base", Value::number(spec.kv.rope_freq_base));
    kv.set("rope_sections", Value::null());
    root.set("kv", std::move(kv));
    Value tokenizer = Value::object();
    tokenizer.set("eos_id", Value::integer(spec.tokenizer.eos_id));
    tokenizer.set("add_bos", Value::boolean(spec.tokenizer.add_bos));
    tokenizer.set("add_eos", Value::boolean(spec.tokenizer.add_eos));
    root.set("tokenizer", std::move(tokenizer));
    return compiler::json::serialize(root, true);
}

// 合成 GGUF v3 文件：无 KV（n_kv=0），目录与给定张量一致，文件补齐到 file_size。
struct SynTensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type_id = 0;
    std::uint64_t offset = 0;
};

void write_gguf(const fs::path& path, const std::vector<SynTensor>& tensors,
                std::uint64_t file_size) {
    std::string buf;
    auto u32 = [&buf](std::uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    };
    auto u64 = [&buf](std::uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    };
    auto str = [&buf, &u64](const std::string& s) {
        u64(s.size());
        buf.append(s);
    };
    buf.append("GGUF", 4);
    u32(3);
    u64(tensors.size());
    u64(0);  // n_kv
    for (const SynTensor& t : tensors) {
        str(t.name);
        u32(static_cast<std::uint32_t>(t.dims.size()));
        for (std::uint64_t d : t.dims) u64(d);
        u32(t.type_id);
        u64(t.offset);
    }
    write_file(path, buf);
    if (file_size > buf.size()) {
        std::error_code ec;
        fs::resize_file(path, file_size, ec);
    }
}

// 由 spec 生成匹配的合成 GGUF 文件与张量目录（offset/nbytes/shard/sha256 自洽）。
struct SynModel {
    Spec spec;
    std::vector<SynTensor> tensors;
    std::uint64_t file_size = 0;
};

SynModel make_syn_model(const fs::path& gguf_path) {
    SynModel m;
    m.spec = make_small_spec();
    std::uint64_t cursor = 0;
    for (auto& t : m.spec.tensors) {
        std::uint32_t type_id = 0;
        compiler::fingerprint::ggml_type_id_from_name(t.type, &type_id);
        std::vector<std::uint64_t> dims;
        for (std::int64_t d : t.dims) dims.push_back(static_cast<std::uint64_t>(d));
        std::uint64_t nbytes = 0;
        compiler::fingerprint::ggml_type_nbytes(dims, type_id, &nbytes);
        t.offset = cursor;
        t.nbytes = nbytes;
        t.shard = gguf_path.filename().string();
        SynTensor st;
        st.name = t.name;
        st.dims = dims;
        st.type_id = type_id;
        st.offset = cursor;
        m.tensors.push_back(std::move(st));
        cursor += nbytes;
        cursor = (cursor + 31) / 32 * 32;  // 32 字节对齐
    }
    m.file_size = cursor + 64;
    write_gguf(gguf_path, m.tensors, m.file_size);
    std::string sha;
    compiler::fingerprint::file_sha256(gguf_path.string(), &sha);
    compiler::ir::ShardSpec shard;
    shard.name = gguf_path.filename().string();
    shard.bytes = m.file_size;
    shard.sha256 = sha;
    m.spec.shards.clear();
    m.spec.shards.push_back(shard);
    return m;
}

// 重新签名（替换 payload 并重算 payload_sha256 / plan_sha256），供篡改测试用。
std::string resign(const std::string& bytes, const std::string& new_payload) {
    std::string out = bytes.substr(0, 256) + new_payload;
    const std::string psha = compiler::plan::sha256_hex(new_payload);
    std::memcpy(&out[16], psha.data(), 64);
    std::string zeroed = out.substr(0, 256);
    std::memset(&zeroed[144], 0, 64);
    const std::string lsha = compiler::plan::sha256_hex(zeroed + new_payload);
    std::memcpy(&out[144], lsha.data(), 64);
    return out;
}

compiler::json::Value* find_mut(compiler::json::Value* obj, const std::string& key) {
    for (auto& kv : obj->objectValue) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

std::uint64_t file_inode(const fs::path& p) {
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0) return 0;
    return static_cast<std::uint64_t>(st.st_ino);
}

bool no_plan_dir(const fs::path& plan_dir) {
    std::error_code ec;
    if (!fs::is_directory(plan_dir, ec)) return true;
    for (const auto& e : fs::directory_iterator(plan_dir)) {
        if (e.path().extension() == ".plan") return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 用例
// ---------------------------------------------------------------------------

void test_json_parser_roundtrip() {
    using compiler::json::Value;
    std::string failure;

    // 基本解析 + 往返。
    const std::string text =
        "{\"a\":1,\"b\":-2.5e-3,\"c\":\"x\\n\\u4e2d\\u6587\",\"d\":[true,false,null],"
        "\"e\":{\"k\":[1,2,3]}}";
    Value v;
    const auto st = compiler::json::parse(text, &v);
    if (!st.ok) {
        failure = "合法 JSON 解析失败: " + st.message;
    } else {
        const Value* a = v.find("a");
        const Value* c = v.find("c");
        const Value* e = v.find("e");
        if (a == nullptr || !a->isNumber() || !a->isInteger || a->intValue != 1) {
            failure = "字段 a 解析错误";
        } else if (c == nullptr || !c->isString() || c->stringValue != "x\n中文") {
            failure = "字符串转义解析错误";
        } else if (e == nullptr || e->find("k") == nullptr ||
                   e->find("k")->arrayValue.size() != 3) {
            failure = "嵌套结构解析错误";
        } else {
            const std::string out = compiler::json::serialize(v, true);
            Value v2;
            const auto st2 = compiler::json::parse(out, &v2);
            if (!st2.ok || compiler::json::serialize(v2, false) !=
                               compiler::json::serialize(v, false)) {
                failure = "序列化→解析往返不一致";
            }
        }
    }

    // 嵌套超过 64 拒绝。
    if (failure.empty()) {
        std::string deep;
        for (int i = 0; i < 65; ++i) deep.push_back('[');
        deep += "1";
        for (int i = 0; i < 65; ++i) deep.push_back(']');
        Value dv;
        const auto ds = compiler::json::parse(deep, &dv);
        if (ds.ok) failure = "嵌套 65 层应被拒绝";
    }
    // 畸形 JSON 拒绝。
    if (failure.empty()) {
        Value bad;
        if (compiler::json::parse("{\"a\":}", &bad).ok) failure = "畸形 JSON 应被拒绝";
    }
    if (failure.empty()) {
        Value bad;
        if (compiler::json::parse("{\"a\":1} trailing", &bad).ok) {
            failure = "尾随垃圾应被拒绝";
        }
    }
    report("json_parser_roundtrip", failure.empty(), failure);
}

void test_json_integer_boundaries() {
    using compiler::json::Value;
    std::string failure;
    auto parse_int = [](const std::string& text, Value* out) {
        return compiler::json::parse(text, out).ok;
    };
    Value v;
    if (!parse_int("{\"a\":9223372036854775807}", &v) || v.find("a") == nullptr ||
        v.find("a")->intValue != INT64_MAX) {
        failure = "INT64_MAX 应解析成功";
    }
    if (failure.empty()) {
        if (!parse_int("{\"a\":-9223372036854775808}", &v) || v.find("a") == nullptr ||
            v.find("a")->intValue != INT64_MIN) {
            failure = "INT64_MIN 应解析成功";
        }
    }
    if (failure.empty()) {
        // 超界整数 → 拒绝。
        if (parse_int("{\"a\":9223372036854775808}", &v)) failure = "INT64_MAX+1 应被拒绝";
    }
    if (failure.empty()) {
        if (parse_int("{\"a\":-9223372036854775809}", &v)) failure = "INT64_MIN-1 应被拒绝";
    }
    if (failure.empty()) {
        // -0 是合法 JSON 整数，值为 0。
        if (!parse_int("{\"a\":-0}", &v) || v.find("a") == nullptr ||
            !v.find("a")->isInteger || v.find("a")->intValue != 0) {
            failure = "-0 应解析为整数 0";
        }
    }
    if (failure.empty()) {
        // 1e999 溢出 → 拒绝；前导 '+' 非法 → 拒绝。
        if (parse_int("{\"a\":1e999}", &v)) failure = "1e999 应被拒绝";
    }
    if (failure.empty()) {
        if (parse_int("{\"a\":+1}", &v)) failure = "前导 '+' 应被拒绝";
    }
    report("json_integer_boundaries", failure.empty(), failure);
}

void test_header_layout() {
    PlanDocument doc;
    std::string err;
    std::string failure;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = std::string("serialize 失败: ") + compiler::plan::to_string(s.code) + " " +
                  s.message;
    } else {
        if (bytes.size() <= compiler::plan::kHeaderBytes) {
            failure = "序列化结果不足 256 字节";
        } else if (std::memcmp(bytes.data(), "APPLPLAN", 8) != 0) {
            failure = "magic 不是 APPLPLAN";
        } else {
            auto get_u32 = [&bytes](std::size_t off) {
                return static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[off])) |
                       (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[off + 1]))
                        << 8) |
                       (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[off + 2]))
                        << 16) |
                       (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[off + 3]))
                        << 24);
            };
            if (get_u32(8) != 1) failure = "version 字段应为 1";
            if (failure.empty() && get_u32(12) != 256) failure = "header_len 字段应为 256";
            const std::string payload = bytes.substr(256);
            const std::string payload_sha = bytes.substr(16, 64);
            if (failure.empty() && payload_sha != compiler::plan::sha256_hex(payload)) {
                failure = "payload_sha256 与 SHA-256(payload) 不一致";
            }
            if (failure.empty() && bytes.substr(80, 64) != kModelShaA) {
                failure = "model_sha256 字段与输入不一致";
            }
            if (failure.empty()) {
                std::string zeroed = bytes.substr(0, 256);
                std::memset(&zeroed[144], 0, 64);
                if (bytes.substr(144, 64) != compiler::plan::sha256_hex(zeroed + payload)) {
                    failure = "plan_sha256 与置零头+payload 的哈希不一致";
                }
            }
            if (failure.empty()) {
                for (std::size_t i = 208; i < 256; ++i) {
                    if (bytes[i] != '\0') {
                        failure = "文件头 [208..256) 应为全 0 填充";
                        break;
                    }
                }
            }
        }
    }
    report("header_layout", failure.empty(), failure);
}

void test_roundtrip_and_self_consistency() {
    std::string failure;
    for (int pass = 0; pass < 2 && failure.empty(); ++pass) {
        const Phase phase = pass == 0 ? Phase::Prefill : Phase::Decode;
        PlanDocument doc;
        std::string err;
        if (!build_doc(phase, kModelShaA, &doc, &err)) {
            failure = err;
            break;
        }
        if (static_cast<int>(doc.ops.size()) != kExpectedOps) {
            failure = "op 数应为 479，实为 " + std::to_string(doc.ops.size());
            break;
        }
        if (static_cast<int>(doc.buffers.size()) != kExpectedBuffers) {
            failure = "buffer 数应为 33，实为 " + std::to_string(doc.buffers.size());
            break;
        }
        if (doc.slotCount != 5 || doc.scratchBytes != kQwen3ScratchBytes ||
            doc.stateBytes != kQwen3StateBytes) {
            failure = "布局数字与 F02 不一致（slot_count/scratch_bytes/state_bytes）";
            break;
        }
        std::string bytes;
        const Status s = compiler::plan::serialize(doc, &bytes);
        if (!s.ok()) {
            failure = std::string("serialize 失败: ") + compiler::plan::to_string(s.code);
            break;
        }
        PlanDocument back;
        const Status d = compiler::plan::deserialize(bytes, &back, kModelShaA);
        if (!d.ok()) {
            failure = std::string("deserialize 失败: ") + compiler::plan::to_string(d.code) + " " +
                      d.message;
            break;
        }
        if (back.phase != doc.phase || back.modelSha256 != doc.modelSha256 ||
            back.modelLabel != doc.modelLabel || back.architecture != doc.architecture ||
            !back.hasEosId || back.eosId != 65512) {
            failure = "往返后顶层字段不一致";
            break;
        }
        if (back.alignment != doc.alignment || back.reuse != doc.reuse ||
            back.slotCount != doc.slotCount || back.scratchBytes != doc.scratchBytes ||
            back.stateBytes != doc.stateBytes) {
            failure = "往返后 layout 不一致";
            break;
        }
        if (back.ops.size() != doc.ops.size() || back.buffers.size() != doc.buffers.size() ||
            back.kernels.size() != doc.kernels.size()) {
            failure = "往返后表长度不一致";
            break;
        }
        for (std::size_t i = 0; i < doc.ops.size(); ++i) {
            const auto& a = doc.ops[i];
            const auto& b = back.ops[i];
            if (a.id != b.id || a.kind != b.kind || a.inputs.size() != b.inputs.size() ||
                a.outputs.size() != b.outputs.size() || a.states.size() != b.states.size() ||
                a.params.n_in != b.params.n_in || a.params.n_out != b.params.n_out ||
                a.params.eps != b.params.eps || a.params.scale != b.params.scale ||
                a.params.freq_base != b.params.freq_base ||
                a.params.weight_name != b.params.weight_name ||
                a.params.weight_type != b.params.weight_type ||
                a.params.chunk_size != b.params.chunk_size ||
                a.params.chunk_count != b.params.chunk_count ||
                a.params.per_head != b.params.per_head ||
                a.params.rope_sections != b.params.rope_sections ||
                a.params.phase != b.params.phase) {
                failure = "op 往返不一致: " + a.id;
                break;
            }
            for (std::size_t k = 0; k < a.outputs.size(); ++k) {
                if (a.outputs[k].name != b.outputs[k].name ||
                    a.outputs[k].buffer_slot != b.outputs[k].buffer_slot ||
                    a.outputs[k].shape != b.outputs[k].shape) {
                    failure = "op 输出引用往返不一致: " + a.id;
                    break;
                }
            }
            if (!failure.empty()) break;
        }
        if (failure.empty()) {
            // 字节确定性：同一 doc 两次序列化逐字节相同。
            std::string bytes2;
            compiler::plan::serialize(doc, &bytes2);
            if (bytes != bytes2) failure = "同一 doc 两次序列化字节不同";
        }
    }
    report("roundtrip_and_self_consistency", failure.empty(), failure);
}

void test_op_and_kernel_split() {
    std::string failure;
    for (int pass = 0; pass < 2 && failure.empty(); ++pass) {
        const Phase phase = pass == 0 ? Phase::Prefill : Phase::Decode;
        PlanDocument doc;
        std::string err;
        if (!build_doc(phase, kModelShaA, &doc, &err)) {
            failure = err;
            break;
        }
        int gemm = 0;
        int gemv = 0;
        for (const auto& op : doc.ops) {
            if (op.kind == OpKind::Gemm) ++gemm;
            if (op.kind == OpKind::Gemv) ++gemv;
        }
        if (phase == Phase::Prefill && (gemm != kExpectedGemm || gemv != 0)) {
            failure = "prefill 应为 197 Gemm / 0 Gemv，实为 " + std::to_string(gemm) + "/" +
                      std::to_string(gemv);
            break;
        }
        if (phase == Phase::Decode && (gemv != kExpectedGemm || gemm != 0)) {
            failure = "decode 应为 197 Gemv / 0 Gemm，实为 " + std::to_string(gemv) + "/" +
                      std::to_string(gemm);
            break;
        }
        const char* want_proj = phase == Phase::Prefill ? "gemm_q4_1" : "gemv_q4_1";
        int proj_kernels = 0;
        int embedding_kernels = 0;
        for (const auto& k : doc.kernels) {
            if (k.kernelName == want_proj) {
                ++proj_kernels;
                if (k.fallbacks.size() != 1 ||
                    k.fallbacks[0] != (phase == Phase::Prefill ? "gemm_f32" : "gemv_f32")) {
                    failure = "投影内核回退应为 gemm_f32/gemv_f32";
                    break;
                }
            } else if (k.kernelName == "cpu_embedding_gather") {
                ++embedding_kernels;
            }
        }
        if (failure.empty() && (proj_kernels != kExpectedGemm || embedding_kernels != 1)) {
            failure = "kernels 表应有 197 个投影内核 + 1 个 embedding gather，实为 " +
                      std::to_string(proj_kernels) + "+" + std::to_string(embedding_kernels);
        }
        // 每个 Scratch 输出引用的 buffer_slot 都在 [0, slot_count)，State 为 -1。
        if (failure.empty()) {
            bool state_ok = false;
            for (const auto& op : doc.ops) {
                for (const auto& ref : op.outputs) {
                    if (ref.role == compiler::ir::Role::Scratch &&
                        (ref.buffer_slot < 0 || ref.buffer_slot >= doc.slotCount)) {
                        failure = "Scratch 引用 buffer_slot 越界: " + ref.name;
                    }
                }
                for (const auto& ref : op.states) {
                    if (ref.name.rfind("kv.layer.", 0) == 0) {
                        state_ok = true;
                        if (ref.buffer_slot != -1) failure = "State 引用 buffer_slot 应为 -1";
                    }
                }
            }
            if (failure.empty() && !state_ok) failure = "未找到 kv.layer.* 状态引用";
        }
    }
    report("op_and_kernel_split", failure.empty(), failure);
}

void test_key_changes() {
    std::string failure;
    const std::string devA = "registryID=1;name=Apple M1;os=macOS 14;";
    const std::string devB = "registryID=2;name=Apple M1;os=macOS 14;";
    const std::string k_pre = compiler::plan::plan_key(kModelShaA, devA, "prefill");
    const std::string k_dec = compiler::plan::plan_key(kModelShaA, devA, "decode");
    const std::string k_dev = compiler::plan::plan_key(kModelShaA, devB, "prefill");
    const std::string k_mod = compiler::plan::plan_key(kModelShaB, devA, "prefill");
    const std::string k_pre2 = compiler::plan::plan_key(kModelShaA, devA, "prefill");
    if (k_pre.size() != 64) {
        failure = "plan_key 不是 64 位 hex";
    } else if (k_pre == k_dec) {
        failure = "phase 变化未改变 plan_key";
    } else if (k_pre == k_dev) {
        failure = "device_key 变化未改变 plan_key";
    } else if (k_pre == k_mod) {
        failure = "model_sha256 变化未改变 plan_key";
    } else if (k_pre != k_pre2) {
        failure = "同一输入两次 plan_key 不稳定";
    } else if (!compiler::plan::plan_key(kModelShaA, devA, "other").empty()) {
        failure = "非法 phase 应返回空键";
    } else if (!compiler::plan::plan_key("not-hex", devA, "prefill").empty()) {
        failure = "非法 model_sha256 应返回空键";
    } else {
        // 键拼接方式固定：SHA256(model||device||"q4_1"||phase||"[1,40960]")。
        const std::string expect =
            compiler::plan::sha256_hex(kModelShaA + devA + "q4_1" + "prefill" + "[1,40960]");
        if (k_pre != expect) failure = "plan_key 拼接方式与文档不一致";
    }
    report("key_changes", failure.empty(), failure);
}

void test_compile_idempotent_no_rewrite() {
    std::string failure;
    const fs::path dir = make_temp_dir() / "plans";
    fs::create_directories(dir);
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = std::string("serialize 失败: ") + compiler::plan::to_string(s.code);
    } else {
        const std::string key = compiler::plan::plan_key(kModelShaA, "dev", "prefill");
        const std::string name = key + ".plan";
        const auto p1 = compiler::plan::publish_atomic(dir.string(), name, bytes, kModelShaA);
        if (!p1.ok() || !p1.wrote) {
            failure = "首次发布应写入（wrote=true）";
        } else {
            const std::string first = read_file(p1.targetPath);
            const auto t1 = fs::last_write_time(p1.targetPath);
            const auto p2 = compiler::plan::publish_atomic(dir.string(), name, bytes, kModelShaA);
            if (!p2.ok() || p2.wrote) {
                failure = "第二次发布已存在且校验通过，应跳过（wrote=false）";
            } else if (read_file(p2.targetPath) != first || first != bytes) {
                failure = "发布后文件内容与序列化字节不一致";
            } else if (fs::last_write_time(p2.targetPath) != t1) {
                failure = "第二次发布不应重写文件（mtime 变了）";
            } else {
                // 不同 model_sha256 → 不同键、不同文件。
                const std::string key2 = compiler::plan::plan_key(kModelShaB, "dev", "prefill");
                if (key2 == key) failure = "不同模型指纹得到同一个键";
            }
        }
    }
    std::error_code ec;
    fs::remove_all(dir.parent_path(), ec);
    report("compile_idempotent_no_rewrite", failure.empty(), failure);
}

void test_unknown_version() {
    std::string failure;
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = "serialize 失败";
    } else {
        bytes[8] = 2;
        bytes[9] = 0;
        bytes[10] = 0;
        bytes[11] = 0;
        PlanDocument back;
        const Status d = compiler::plan::deserialize(bytes, &back);
        if (d.code != Code::UnknownVersion) {
            failure = std::string("期望 PLAN_UNKNOWN_VERSION，实为 ") +
                      compiler::plan::to_string(d.code);
        }
    }
    report("unknown_version", failure.empty(), failure);
}

void test_bad_magic() {
    std::string failure;
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = "serialize 失败";
    } else {
        std::string bad = bytes;
        bad[0] = 'X';
        PlanDocument back;
        if (compiler::plan::deserialize(bad, &back).code != Code::BadMagic) {
            failure = "magic 篡改应报 PLAN_BAD_MAGIC";
        } else if (compiler::plan::deserialize("", &back).code != Code::BadMagic) {
            failure = "空文件应报 PLAN_BAD_MAGIC";
        } else if (compiler::plan::deserialize("APPL", &back).code != Code::BadMagic) {
            failure = "过短文件应报 PLAN_BAD_MAGIC";
        }
    }
    report("bad_magic", failure.empty(), failure);
}

void test_payload_sha_tamper() {
    std::string failure;
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = "serialize 失败";
    } else {
        std::string bad = bytes;
        flip_byte(&bad, bad.size() - 5);
        PlanDocument back;
        const Status d = compiler::plan::deserialize(bad, &back);
        if (d.code != Code::Corrupted) {
            failure = std::string("期望 PLAN_CORRUPTED，实为 ") +
                      compiler::plan::to_string(d.code);
        }
    }
    report("payload_sha_tamper", failure.empty(), failure);
}

void test_plan_sha_tamper() {
    std::string failure;
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = "serialize 失败";
    } else {
        std::string bad = bytes;
        flip_byte(&bad, 144);  // plan_sha256 字段首字节
        PlanDocument back;
        const Status d = compiler::plan::deserialize(bad, &back);
        if (d.code != Code::Corrupted) {
            failure = std::string("期望 PLAN_CORRUPTED，实为 ") +
                      compiler::plan::to_string(d.code);
        }
    }
    report("plan_sha_tamper", failure.empty(), failure);
}

void test_model_sha_mismatch() {
    std::string failure;
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = "serialize 失败";
    } else {
        PlanDocument back;
        const Status d = compiler::plan::deserialize(bytes, &back, kModelShaB);
        if (d.code != Code::ModelMismatch) {
            failure = std::string("期望 PLAN_MODEL_MISMATCH，实为 ") +
                      compiler::plan::to_string(d.code);
        }
    }
    report("model_sha_mismatch", failure.empty(), failure);
}

void test_half_write_truncated() {
    std::string failure;
    const fs::path dir = make_temp_dir();
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = "serialize 失败";
    } else {
        PlanDocument back;
        // 100 字节：magic 完整但文件头被截断 → Corrupted。
        const std::string cut1 = bytes.substr(0, 100);
        const Status d1 = compiler::plan::deserialize(cut1, &back);
        if (d1.code != Code::Corrupted) {
            failure = std::string("截断到 100 字节应报 PLAN_CORRUPTED，实为 ") +
                      compiler::plan::to_string(d1.code);
        }
        // 文件头完整、payload 截断 → payload_sha256 不匹配 → Corrupted。
        if (failure.empty()) {
            const std::string cut2 = bytes.substr(0, bytes.size() - 16);
            const Status d2 = compiler::plan::deserialize(cut2, &back);
            if (d2.code != Code::Corrupted) {
                failure = std::string("payload 截断应报 PLAN_CORRUPTED，实为 ") +
                          compiler::plan::to_string(d2.code);
            }
        }
        // 落盘截断文件 → load_file 同样失败（不误用）。
        if (failure.empty()) {
            const fs::path p = dir / "truncated.plan";
            write_file(p, bytes.substr(0, bytes.size() / 2));
            const Status d3 = compiler::plan::load_file(p.string(), &back, kModelShaA);
            if (d3.code != Code::Corrupted) {
                failure = "截断的 .plan 文件应加载失败（PLAN_CORRUPTED）";
            }
        }
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    report("half_write_truncated", failure.empty(), failure);
}

void test_temp_file_and_atomic_failure() {
    std::string failure;
    const fs::path root = make_temp_dir();
    const fs::path dir = root / "plans";
    fs::create_directories(dir);
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = "serialize 失败";
    } else {
        // 遗留 .tmp.<pid> 不可加载；cleanup_stale_temps 只删本进程 pid 或超龄的
        // 其它进程 tmp（N-2）。
        const std::string self_pid = std::to_string(static_cast<long>(::getpid()));
        const fs::path tmp_own = dir / ("own.plan.tmp." + self_pid);
        const fs::path tmp_other_fresh = dir / "other.plan.tmp.99999";
        const fs::path tmp_other_old = dir / "old.plan.tmp.88888";
        write_file(tmp_own, bytes.substr(0, 64));
        write_file(tmp_other_fresh, bytes.substr(0, 64));
        write_file(tmp_other_old, bytes.substr(0, 64));
        fs::last_write_time(tmp_other_old,
                            fs::file_time_type::clock::now() - std::chrono::hours(2));
        PlanDocument back;
        if (compiler::plan::load_file(tmp_own.string(), &back).ok()) {
            failure = "遗留 .tmp 文件不应被当作合法 Plan 加载";
        }
        if (failure.empty()) {
            const std::size_t removed = compiler::plan::cleanup_stale_temps(dir.string());
            if (removed != 2 || fs::exists(tmp_own) || fs::exists(tmp_other_old)) {
                failure = "cleanup_stale_temps 应删除本进程与超龄 tmp（2 个）";
            } else if (!fs::exists(tmp_other_fresh)) {
                failure = "其它进程新写的 tmp 不应被 cleanup 误删";
            }
        }
        if (failure.empty()) {
            std::error_code rm_ec;
            fs::remove(tmp_other_fresh, rm_ec);
        }
        // 发布失败（目录不存在）→ IoError，且不留下正式文件。
        if (failure.empty()) {
            const fs::path missing = root / "no-such-dir";
            const auto r = compiler::plan::publish_atomic(missing.string(), "x.plan", bytes,
                                                          kModelShaA);
            if (r.ok() || r.code != Code::IoError) {
                failure = "目录不存在时发布应失败（PLAN_IO_ERROR）";
            } else if (fs::exists(missing / "x.plan") || fs::exists(missing)) {
                failure = "发布失败不应留下正式文件或目录";
            }
        }
        // 目标存在但损坏（半写）→ 原子替换为合法内容。
        if (failure.empty()) {
            const std::string key = compiler::plan::plan_key(kModelShaA, "dev", "prefill");
            const std::string name = key + ".plan";
            const fs::path target = dir / name;
            write_file(target, bytes.substr(0, bytes.size() / 3));
            if (compiler::plan::load_file(target.string(), &back).ok()) {
                failure = "半写目标文件不应校验通过";
            } else {
                const auto r = compiler::plan::publish_atomic(dir.string(), name, bytes,
                                                              kModelShaA);
                if (!r.ok() || !r.wrote) {
                    failure = "目标损坏时发布应替换写入（wrote=true）";
                } else if (!compiler::plan::load_file(target.string(), &back, kModelShaA).ok()) {
                    failure = "替换后目标文件应校验通过";
                } else if (read_file(target) != bytes) {
                    failure = "替换后文件内容应等于新字节";
                } else {
                    // 发布目录里不应残留 .tmp 文件。
                    for (const auto& e : fs::directory_iterator(dir)) {
                        if (e.path().filename().string().find(".plan.tmp.") != std::string::npos) {
                            failure = "发布后残留 .tmp 文件";
                            break;
                        }
                    }
                }
            }
        }
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    report("temp_file_and_atomic_failure", failure.empty(), failure);
}

void test_spec_gguf_consistency() {
    std::string failure;
    const fs::path root = make_temp_dir();
    const fs::path gguf = root / "model.gguf";
    const fs::path spec_path = root / "spec.json";
    const fs::path plan_dir = root / "plans";
    SynModel m = make_syn_model(gguf);
    write_file(spec_path, spec_to_json_text(m.spec));

    // 正例：合成模型一致 → 退出 0，产出两份 Plan。
    {
        const auto out = a04::compile::compile(spec_path.string(), gguf.string(),
                                               plan_dir.string());
        if (out.exitCode != 0) {
            failure = "一致的合成模型应 compile 成功，实为 " + std::to_string(out.exitCode) +
                      "（" + out.error + "）";
        } else if (out.summary.opCount != kExpectedOps ||
                   out.summary.bufferCount != kExpectedBuffers) {
            failure = "合成模型摘要计数不对";
        } else if (!fs::exists(out.summary.prefillPlan) ||
                   !fs::exists(out.summary.decodePlan)) {
            failure = "合成模型未产出两份 Plan";
        } else if (out.summary.mode != "full_memory") {
            // VC04：compile 摘要带 mode（默认 full_memory）。
            failure = "compile 摘要 mode 应为 full_memory，实为 " + out.summary.mode;
        }
    }

    // 负例 1：改 spec dims（blk.0.attn_q.weight [896,896] → [896,64]）→ 3，不出 Plan。
    if (failure.empty()) {
        const fs::path bad_dir = root / "plans-bad-dims";
        SynModel bad = m;
        for (auto& t : bad.spec.tensors) {
            if (t.name == "blk.0.attn_q.weight") t.dims = {kN_embd, 64};
        }
        const fs::path bad_spec = root / "bad-dims.json";
        write_file(bad_spec, spec_to_json_text(bad.spec));
        const auto out = a04::compile::compile(bad_spec.string(), gguf.string(),
                                               bad_dir.string());
        if (out.exitCode != a04::kExitRuntimeError) {
            failure = "改 spec dims 应退出 3，实为 " + std::to_string(out.exitCode) + "（" +
                      out.error + "）";
        } else if (!no_plan_dir(bad_dir)) {
            failure = "改 spec dims 失败后不应产出 Plan";
        }
    }

    // 负例 2：改 shard sha256 → 3（与文件实际 SHA-256 不一致）。
    if (failure.empty()) {
        const fs::path bad_dir = root / "plans-bad-sha";
        SynModel bad = m;
        bad.spec.shards[0].sha256.assign(64, 'b');
        const fs::path bad_spec = root / "bad-sha.json";
        write_file(bad_spec, spec_to_json_text(bad.spec));
        const auto out = a04::compile::compile(bad_spec.string(), gguf.string(),
                                               bad_dir.string());
        if (out.exitCode != a04::kExitRuntimeError) {
            failure = "改 shard sha256 应退出 3，实为 " + std::to_string(out.exitCode) + "（" +
                      out.error + "）";
        } else if (!no_plan_dir(bad_dir)) {
            failure = "改 shard sha256 失败后不应产出 Plan";
        }
    }

    // 负例 3：tensor_count 不符（GGUF 多一条张量，spec 不变）→ 3。
    if (failure.empty()) {
        const fs::path bad_dir = root / "plans-bad-count";
        const fs::path bad_gguf = root / "extra.gguf";
        std::vector<SynTensor> extra = m.tensors;
        SynTensor dummy;
        dummy.name = "extra.weight";
        dummy.dims = {4};
        dummy.type_id = 0;  // F32
        dummy.offset = 0;
        extra.push_back(dummy);
        write_gguf(bad_gguf, extra, m.file_size);
        // 让 spec 的 shard 名与坏 GGUF 对应，但 sha/size 与坏文件一致，专门触发计数不一致。
        SynModel bad = m;
        std::string sha;
        compiler::fingerprint::file_sha256(bad_gguf.string(), &sha);
        bad.spec.shards[0].name = bad_gguf.filename().string();
        bad.spec.shards[0].bytes = m.file_size;
        bad.spec.shards[0].sha256 = sha;
        for (auto& t : bad.spec.tensors) t.shard = bad_gguf.filename().string();
        const fs::path bad_spec = root / "bad-count.json";
        write_file(bad_spec, spec_to_json_text(bad.spec));
        const auto out = a04::compile::compile(bad_spec.string(), bad_gguf.string(),
                                               bad_dir.string());
        if (out.exitCode != a04::kExitRuntimeError) {
            failure = "tensor_count 不符应退出 3，实为 " + std::to_string(out.exitCode) +
                      "（" + out.error + "）";
        } else if (out.error.find("n_tensors") == std::string::npos) {
            failure = "tensor_count 不符的错误信息应点名 n_tensors: " + out.error;
        } else if (!no_plan_dir(bad_dir)) {
            failure = "tensor_count 不符失败后不应产出 Plan";
        }
    }

    // 负例 4：offset 越界（offset+nbytes > 文件大小）→ 3。
    if (failure.empty()) {
        const fs::path bad_dir = root / "plans-bad-offset";
        SynModel bad = make_syn_model(root / "bad-offset.gguf");
        // 把 token_embd.weight 的 offset 挪到文件末尾前 16 字节（dims/nbytes 不变）。
        const std::uint64_t bad_offset = bad.file_size - 16;
        for (auto& t : bad.spec.tensors) {
            if (t.name == "token_embd.weight") t.offset = bad_offset;
        }
        for (auto& t : bad.tensors) {
            if (t.name == "token_embd.weight") t.offset = bad_offset;
        }
        write_gguf(root / "bad-offset.gguf", bad.tensors, bad.file_size);
        std::string sha;
        compiler::fingerprint::file_sha256((root / "bad-offset.gguf").string(), &sha);
        bad.spec.shards[0].sha256 = sha;
        const fs::path bad_spec = root / "bad-offset.json";
        write_file(bad_spec, spec_to_json_text(bad.spec));
        const auto out = a04::compile::compile(bad_spec.string(),
                                               (root / "bad-offset.gguf").string(),
                                               bad_dir.string());
        if (out.exitCode != a04::kExitRuntimeError) {
            failure = "offset 越界应退出 3，实为 " + std::to_string(out.exitCode) + "（" +
                      out.error + "）";
        } else if (out.error.find("越过") == std::string::npos &&
                   out.error.find("offset") == std::string::npos) {
            failure = "offset 越界错误信息应点名 offset: " + out.error;
        } else if (!no_plan_dir(bad_dir)) {
            failure = "offset 越界失败后不应产出 Plan";
        }
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    report("spec_gguf_consistency", failure.empty(), failure);
}

void test_kv_in_fingerprint() {
    std::string failure;
    std::error_code ec;
    const fs::path root = make_temp_dir();
    const fs::path gguf = root / "kv.gguf";
    SynModel m = make_syn_model(gguf);
    compiler::fingerprint::GgufInfo info;
    const auto st = compiler::fingerprint::read_gguf_info(gguf.string(), &info);
    if (!st.ok()) {
        failure = "read_gguf_info 失败";
    } else {
        auto base = [&m]() {
            compiler::fingerprint::SpecFingerprint f;
            for (const auto& sh : m.spec.shards) {
                f.shards.push_back({sh.name, sh.bytes, sh.sha256});
            }
            f.architecture = m.spec.architecture;
            f.blockCount = m.spec.kv.block_count;
            f.embeddingLength = m.spec.kv.embedding_length;
            f.feedForwardLength = m.spec.kv.feed_forward_length;
            f.headCount = m.spec.kv.head_count;
            f.headCountKv = m.spec.kv.head_count_kv;
            f.headDim = m.spec.kv.head_dim;
            f.valueLength = m.spec.kv.value_length;
            f.contextLength = m.spec.kv.context_length;
            f.rmsEps = m.spec.kv.rms_eps;
            f.ropeFreqBase = m.spec.kv.rope_freq_base;
            f.ropeSections = m.spec.kv.rope_sections;
            f.hasEosId = true;
            f.eosId = 65512;
            return f;
        };
        std::string sha_base;
        if (!compiler::fingerprint::compute_model_sha256(info, base(), &sha_base).ok()) {
            failure = "compute_model_sha256 失败";
        } else {
            auto variant = base();
            variant.contextLength = 99999;
            std::string sha_ctx;
            compiler::fingerprint::compute_model_sha256(info, variant, &sha_ctx);
            if (sha_ctx == sha_base) failure = "改 context_length 未改变 model_sha256";
            if (failure.empty()) {
                variant = base();
                variant.rmsEps = 1e-5;
                std::string sha_eps;
                compiler::fingerprint::compute_model_sha256(info, variant, &sha_eps);
                if (sha_eps == sha_base) failure = "改 rms_eps 未改变 model_sha256";
            }
            if (failure.empty()) {
                variant = base();
                variant.eosId = 65513;
                std::string sha_eos;
                compiler::fingerprint::compute_model_sha256(info, variant, &sha_eos);
                if (sha_eos == sha_base) failure = "改 eos_id 未改变 model_sha256";
            }
            if (failure.empty()) {
                // 键随 model_sha256 变：KV 变 → model_sha256 变 → plan_key 变。
                const std::string dev = "dev";
                const std::string k1 = compiler::plan::plan_key(sha_base, dev, "prefill");
                const std::string k2 = compiler::plan::plan_key(sha_ctx, dev, "prefill");
                if (k1 == k2 || k1.empty() || k2.empty()) {
                    failure = "context_length 变化未改变 plan_key";
                }
            }
            if (failure.empty()) {
                std::string sha_same;
                compiler::fingerprint::compute_model_sha256(info, base(), &sha_same);
                if (sha_same != sha_base) failure = "同一输入两次 model_sha256 不稳定";
            }
        }
    }
    fs::remove_all(root, ec);
    report("kv_in_fingerprint", failure.empty(), failure);
}

void test_deserialize_semantic_checks() {
    std::string failure;
    PlanDocument doc;
    std::string err;
    std::string bytes;
    if (!build_doc(Phase::Prefill, kModelShaA, &doc, &err)) {
        failure = err;
    } else if (const Status s = compiler::plan::serialize(doc, &bytes); !s.ok()) {
        failure = "serialize 失败";
    } else {
        auto tamper = [&bytes](const std::function<void(compiler::json::Value*)>& fn,
                               const std::string& label) -> std::string {
            compiler::json::Value root;
            const auto ps = compiler::json::parse(std::string_view(bytes).substr(256), &root);
            if (!ps.ok) return "payload 解析失败";
            fn(&root);
            const std::string new_payload = compiler::json::serialize(root, true);
            const std::string bad = resign(bytes, new_payload);
            PlanDocument back;
            const Status d = compiler::plan::deserialize(bad, &back);
            if (d.code != Code::Corrupted) {
                return label + " 应报 PLAN_CORRUPTED，实为 " + compiler::plan::to_string(d.code);
            }
            return {};
        };
        auto first_op_of_kind = [](compiler::json::Value* root, const std::string& kind) {
            compiler::json::Value* ops = find_mut(root, "ops");
            if (ops == nullptr) return static_cast<compiler::json::Value*>(nullptr);
            for (auto& op : ops->arrayValue) {
                auto* k = find_mut(&op, "kind");
                if (k != nullptr && k->stringValue == kind) return &op;
            }
            return static_cast<compiler::json::Value*>(nullptr);
        };

        // 未篡改的 payload 应通过（resign 自身正确性）。
        {
            compiler::json::Value root;
            compiler::json::parse(std::string_view(bytes).substr(256), &root);
            const std::string ok_bytes = resign(bytes, compiler::json::serialize(root, true));
            PlanDocument back;
            if (!compiler::plan::deserialize(ok_bytes, &back, kModelShaA).ok()) {
                failure = "resign 后的合法 payload 应通过校验";
            }
        }
        // 未知 op kind。
        if (failure.empty()) {
            failure = tamper(
                [&](compiler::json::Value* root) {
                    auto* ops = find_mut(root, "ops");
                    find_mut(&ops->arrayValue[0], "kind")->stringValue = "Bogus";
                },
                "未知 op kind");
        }
        // 重复 op id。
        if (failure.empty()) {
            failure = tamper(
                [&](compiler::json::Value* root) {
                    auto* ops = find_mut(root, "ops");
                    find_mut(&ops->arrayValue[1], "id")->stringValue =
                        find_mut(&ops->arrayValue[0], "id")->stringValue;
                },
                "重复 op id");
        }
        // Gemm n_in=0。
        if (failure.empty()) {
            failure = tamper(
                [&](compiler::json::Value* root) {
                    auto* op = first_op_of_kind(root, "Gemm");
                    auto* params = find_mut(op, "params");
                    find_mut(params, "n_in")->intValue = 0;
                },
                "Gemm n_in=0");
        }
        // 未知 weight_type。
        if (failure.empty()) {
            failure = tamper(
                [&](compiler::json::Value* root) {
                    auto* op = first_op_of_kind(root, "Gemm");
                    auto* params = find_mut(op, "params");
                    find_mut(params, "weight_type")->stringValue = "ZZZ";
                },
                "未知 weight_type");
        }
        // 缺 Scratch member（members 并集少一个张量）。
        if (failure.empty()) {
            failure = tamper(
                [&](compiler::json::Value* root) {
                    auto* buffers = find_mut(root, "buffers");
                    for (auto& b : buffers->arrayValue) {
                        auto* role = find_mut(&b, "role");
                        if (role != nullptr && role->stringValue == "Scratch") {
                            auto* members = find_mut(&b, "members");
                            members->arrayValue.pop_back();
                            break;
                        }
                    }
                },
                "Scratch members 缺成员");
        }
        // eos_id 负值。
        if (failure.empty()) {
            failure = tamper(
                [&](compiler::json::Value* root) {
                    auto* tok = find_mut(root, "tokenizer");
                    auto* eos = find_mut(tok, "eos_id");
                    *eos = compiler::json::Value::integer(-1);
                },
                "eos_id 负值");
        }
        // slot_count 上界（N1）。
        if (failure.empty()) {
            failure = tamper(
                [&](compiler::json::Value* root) {
                    auto* layout = find_mut(root, "layout");
                    find_mut(layout, "slot_count")->intValue = 300000000;
                },
                "slot_count 超大");
        }
        // 负维度（N2）。
        if (failure.empty()) {
            failure = tamper(
                [&](compiler::json::Value* root) {
                    auto* ops = find_mut(root, "ops");
                    for (auto& op : ops->arrayValue) {
                        auto* outputs = find_mut(&op, "outputs");
                        if (outputs != nullptr && !outputs->arrayValue.empty()) {
                            auto* shape = find_mut(&outputs->arrayValue[0], "shape");
                            if (shape != nullptr && !shape->arrayValue.empty()) {
                                shape->arrayValue[0].intValue = -1;
                                return;
                            }
                        }
                    }
                },
                "负维度");
        }
    }
    report("deserialize_semantic_checks", failure.empty(), failure);
}

void test_compile_exit_codes() {
    std::string failure;
    const fs::path root = make_temp_dir();
    const Spec spec = make_small_spec();
    const std::string good_spec = spec_to_json_text(spec);
    const fs::path good_spec_path = root / "spec-good.json";
    write_file(good_spec_path, good_spec);
    const fs::path plan_dir = root / "plans";
    const fs::path model_missing = root / "missing.gguf";
    const fs::path model_dummy = root / "dummy.gguf";
    write_file(model_dummy, "dummy");
    const fs::path model_bad = root / "bad.gguf";
    write_file(model_bad, "not a gguf file");

    auto expect_code = [&failure](const char* label, const a04::compile::CompileOutcome& o,
                                  int want) {
        if (failure.empty() && o.exitCode != want) {
            failure = std::string(label) + " 退出码应为 " + std::to_string(want) + "，实为 " +
                      std::to_string(o.exitCode) + "（" + o.error + "）";
        }
    };

    // 1) spec 路径不存在 → 2。
    expect_code("spec 不存在",
                a04::compile::compile((root / "no-spec.json").string(), model_dummy.string(),
                                      plan_dir.string()),
                a04::kExitInvalidUsage);
    // 2) spec JSON 畸形 → 2。
    const fs::path bad_json = root / "bad.json";
    write_file(bad_json, "{not json");
    expect_code("spec JSON 畸形",
                a04::compile::compile(bad_json.string(), model_dummy.string(), plan_dir.string()),
                a04::kExitInvalidUsage);
    // 3) spec 缺字段（无 kv）→ 2。
    const fs::path missing_field = root / "missing-field.json";
    write_file(missing_field, "{\"spec_version\":1,\"model_label\":\"x\",\"architecture\":\"qwen3\"}");
    expect_code("spec 缺字段",
                a04::compile::compile(missing_field.string(), model_dummy.string(),
                                      plan_dir.string()),
                a04::kExitInvalidUsage);
    // 4) 模型路径不存在 → 2（§4.7 路径不存在 = 用法错误）。
    expect_code("模型不存在",
                a04::compile::compile(good_spec_path.string(), model_missing.string(),
                                      plan_dir.string()),
                a04::kExitInvalidUsage);
    // 5) 不支持架构（合法 JSON）→ 3（模型被拒）。
    Spec other = spec;
    other.architecture = "llama";
    other.tensors.clear();
    other.tensor_count = 0;
    other.shards.clear();
    const fs::path other_spec = root / "other-arch.json";
    write_file(other_spec, spec_to_json_text(other));
    expect_code("不支持架构",
                a04::compile::compile(other_spec.string(), model_dummy.string(),
                                      plan_dir.string()),
                a04::kExitRuntimeError);
    // 6) 模型不是合法 GGUF → 3（模型被拒）。
    expect_code("坏 GGUF",
                a04::compile::compile(good_spec_path.string(), model_bad.string(),
                                      plan_dir.string()),
                a04::kExitRuntimeError);
    // 7) eos_id 负值 → 3（N-6）。
    if (failure.empty()) {
        Spec neg = spec;
        neg.tokenizer.eos_id = -1;
        const fs::path neg_spec = root / "neg-eos.json";
        write_file(neg_spec, spec_to_json_text(neg));
        expect_code("eos_id 负值",
                    a04::compile::compile(neg_spec.string(), model_dummy.string(),
                                          plan_dir.string()),
                    a04::kExitRuntimeError);
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    report("compile_exit_codes", failure.empty(), failure);
}

void test_compile_main_usage() {
    std::string failure;
    const char* a1[] = {"a04", "compile"};
    if (a04::compile::compileMain(2, const_cast<char**>(a1)) != a04::kExitInvalidUsage) {
        failure = "缺参数应返回 2";
    }
    if (failure.empty()) {
        const char* a2[] = {"a04", "compile", "--bogus", "x"};
        if (a04::compile::compileMain(4, const_cast<char**>(a2)) != a04::kExitInvalidUsage) {
            failure = "未知选项应返回 2";
        }
    }
    if (failure.empty()) {
        const char* a3[] = {"a04", "compile", "--spec", "x"};
        if (a04::compile::compileMain(4, const_cast<char**>(a3)) != a04::kExitInvalidUsage) {
            failure = "缺必需选项应返回 2";
        }
    }
    if (failure.empty()) {
        const char* a4[] = {"a04", "compile", "--help"};
        if (a04::compile::compileMain(3, const_cast<char**>(a4)) != a04::kExitOk) {
            failure = "compile --help 应返回 0（N-9）";
        }
    }
    report("compile_main_usage", failure.empty(), failure);
}

// VC04：compile 入口超内存预检的独立拒绝测试（缺模式 / 未知来源），直测 compileMain。
// 用 /dev/null 作为 spec/model（预检在 compile() 之前完成，不会真读 spec）。
void test_compile_overmem_reject() {
    std::string failure;
    // 缺模式（只带预算）→ overmem_params_missing，退出 2。
    const char* a1[] = {"a04", "compile", "--spec", "/dev/null", "--model", "/dev/null",
                        "--plan-dir", "/tmp", "--overmem-budget", "1024"};
    if (a04::compile::compileMain(8, const_cast<char**>(a1)) != a04::kExitInvalidUsage) {
        failure = "compile 缺模式（只带预算）应返回 2";
    }
    // 未知来源（s3）→ explicit_source_kind_unknown，退出 2。
    if (failure.empty()) {
        const char* a2[] = {"a04", "compile", "--spec", "/dev/null", "--model", "/dev/null",
                            "--plan-dir", "/tmp", "--overmem-mode", "m", "--overmem-budget",
                            "1024", "--overmem-source", "s3"};
        if (a04::compile::compileMain(12, const_cast<char**>(a2)) != a04::kExitInvalidUsage) {
            failure = "compile 未知来源（s3）应返回 2";
        }
    }
    // pack 来源 → source_pack_refused，退出 2。
    if (failure.empty()) {
        const char* a3[] = {"a04", "compile", "--spec", "/dev/null", "--model", "/dev/null",
                            "--plan-dir", "/tmp", "--overmem-mode", "m", "--overmem-budget",
                            "1024", "--overmem-source", "pack"};
        if (a04::compile::compileMain(12, const_cast<char**>(a3)) != a04::kExitInvalidUsage) {
            failure = "compile pack 来源应返回 2";
        }
    }
    report("compile_overmem_reject", failure.empty(), failure);
}

void test_real_model_smoke() {
    const char* run = std::getenv("F03_PLAN_RUN_REAL");
    if (run == nullptr || std::string(run) != "1") {
        std::printf("SKIP real_model_smoke（F03_PLAN_RUN_REAL != 1）\n");
        return;
    }
    std::string failure;
    const char* spec_env = std::getenv("F03_PLAN_SPEC");
    const char* model_env = std::getenv("F03_PLAN_MODEL");
    if (spec_env == nullptr || model_env == nullptr) {
        failure = "F03_PLAN_SPEC / F03_PLAN_MODEL 未设置";
        report("real_model_smoke", false, failure);
        return;
    }
    const fs::path root = make_temp_dir();
    const fs::path plan_dir = root / "plans";
    const auto out1 = a04::compile::compile(spec_env, model_env, plan_dir.string());
    if (out1.exitCode != 0) {
        failure = "首次 compile 退出码 " + std::to_string(out1.exitCode) + ": " + out1.error;
    } else if (out1.summary.opCount != kExpectedOps ||
               out1.summary.bufferCount != kExpectedBuffers) {
        failure = "摘要 op_count/buffer_count 应为 479/33，实为 " +
                  std::to_string(out1.summary.opCount) + "/" +
                  std::to_string(out1.summary.bufferCount);
    } else if (out1.summary.planKeyPrefix.size() != 16) {
        failure = "plan_key_prefix 应为 16 个 hex 字符";
    } else if (out1.summary.summaryJson.find("\"ok\":true") == std::string::npos ||
               out1.summary.summaryJson.find("\"prefill_plan\"") == std::string::npos ||
               out1.summary.summaryJson.find("\"decode_plan\"") == std::string::npos ||
               out1.summary.summaryJson.find("\"op_count\":479") == std::string::npos ||
               out1.summary.summaryJson.find("\"buffer_count\":33") == std::string::npos) {
        failure = "stdout 摘要 JSON 缺字段: " + out1.summary.summaryJson;
    } else if (!fs::exists(out1.summary.prefillPlan) || !fs::exists(out1.summary.decodePlan) ||
               out1.summary.prefillPlan == out1.summary.decodePlan) {
        failure = "两份 Plan 路径应存在且不同";
    } else {
        PlanDocument pre;
        PlanDocument dec;
        const Status ps = compiler::plan::load_file(out1.summary.prefillPlan, &pre);
        const Status ds = compiler::plan::load_file(out1.summary.decodePlan, &dec);
        if (!ps.ok() || !ds.ok()) {
            failure = "Plan 加载失败: " + ps.message + " / " + ds.message;
        } else if (pre.phase != "prefill" || dec.phase != "decode") {
            failure = "两份 Plan 的 phase 不对";
        } else if (pre.slotCount != 5 || pre.scratchBytes != kQwen3ScratchBytes ||
                   pre.stateBytes != kQwen3StateBytes) {
            failure = "真模型布局与 F02 不一致（slot/bytes）";
        } else if (!pre.hasEosId || pre.eosId != 65512) {
            failure = "真模型 tokenizer.eos_id 应为 65512";
        } else {
            // 第二次 compile：文件不重写（inode/mtime/内容不变，摘要逐字节相同）。
            const std::string pre_bytes = read_file(out1.summary.prefillPlan);
            const std::string dec_bytes = read_file(out1.summary.decodePlan);
            const auto pre_time = fs::last_write_time(out1.summary.prefillPlan);
            const auto dec_time = fs::last_write_time(out1.summary.decodePlan);
            const std::uint64_t pre_inode = file_inode(out1.summary.prefillPlan);
            const std::uint64_t dec_inode = file_inode(out1.summary.decodePlan);
            const auto out2 = a04::compile::compile(spec_env, model_env, plan_dir.string());
            if (out2.exitCode != 0) {
                failure = "第二次 compile 退出码 " + std::to_string(out2.exitCode) + ": " +
                          out2.error;
            } else if (out2.summary.prefillPlan != out1.summary.prefillPlan ||
                       out2.summary.decodePlan != out1.summary.decodePlan) {
                failure = "同输入两次 compile 的 Plan 路径/键不稳定";
            } else if (out2.summary.summaryJson != out1.summary.summaryJson) {
                failure = "同输入两次 compile 的摘要 JSON 不逐字节相同";
            } else if (read_file(out2.summary.prefillPlan) != pre_bytes ||
                       read_file(out2.summary.decodePlan) != dec_bytes ||
                       fs::last_write_time(out2.summary.prefillPlan) != pre_time ||
                       fs::last_write_time(out2.summary.decodePlan) != dec_time ||
                       file_inode(out2.summary.prefillPlan) != pre_inode ||
                       file_inode(out2.summary.decodePlan) != dec_inode) {
                failure = "第二次 compile 不应重写已有 Plan 文件（inode/mtime/内容应不变）";
            } else {
                std::printf("real_model_smoke: prefill=%s\ndecode=%s\nsummary=%s\n",
                            out1.summary.prefillPlan.c_str(), out1.summary.decodePlan.c_str(),
                            out1.summary.summaryJson.c_str());
            }
        }
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    report("real_model_smoke", failure.empty(), failure);
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> cases = {
        {"json_parser_roundtrip", test_json_parser_roundtrip},
        {"json_integer_boundaries", test_json_integer_boundaries},
        {"header_layout", test_header_layout},
        {"roundtrip_and_self_consistency", test_roundtrip_and_self_consistency},
        {"op_and_kernel_split", test_op_and_kernel_split},
        {"key_changes", test_key_changes},
        {"compile_idempotent_no_rewrite", test_compile_idempotent_no_rewrite},
        {"unknown_version", test_unknown_version},
        {"bad_magic", test_bad_magic},
        {"payload_sha_tamper", test_payload_sha_tamper},
        {"plan_sha_tamper", test_plan_sha_tamper},
        {"model_sha_mismatch", test_model_sha_mismatch},
        {"half_write_truncated", test_half_write_truncated},
        {"temp_file_and_atomic_failure", test_temp_file_and_atomic_failure},
        {"spec_gguf_consistency", test_spec_gguf_consistency},
        {"kv_in_fingerprint", test_kv_in_fingerprint},
        {"deserialize_semantic_checks", test_deserialize_semantic_checks},
        {"compile_exit_codes", test_compile_exit_codes},
        {"compile_main_usage", test_compile_main_usage},
        {"compile_overmem_reject", test_compile_overmem_reject},
        {"real_model_smoke", test_real_model_smoke},
    };
    for (const auto& entry : cases) entry.second();

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
