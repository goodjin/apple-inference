// src/compile_cmd.cpp —— `a04 compile` 子命令实现（卡 F03.plan.01）。
#include "compile_cmd.hpp"

#include "device.hpp"
#include "exit_codes.h"
#include "fingerprint.hpp"
#include "ir.hpp"
#include "json.hpp"
#include "plan.hpp"
#include "planner.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace a04 {
namespace compile {

namespace {

namespace fs = std::filesystem;
using compiler::json::Value;

bool set_err(std::string* err, const std::string& msg) {
    if (err != nullptr && err->empty()) *err = msg;
    return false;
}

bool get_object(const Value& obj, const char* key, const Value** out, std::string* err) {
    const Value* v = obj.find(key);
    if (v == nullptr) return set_err(err, std::string("缺字段 ") + key);
    if (!v->isObject()) return set_err(err, std::string("字段 ") + key + " 应为 object");
    *out = v;
    return true;
}

bool get_array(const Value& obj, const char* key, const Value** out, std::string* err) {
    const Value* v = obj.find(key);
    if (v == nullptr) return set_err(err, std::string("缺字段 ") + key);
    if (!v->isArray()) return set_err(err, std::string("字段 ") + key + " 应为 array");
    *out = v;
    return true;
}

bool get_string(const Value& obj, const char* key, std::string* out, std::string* err) {
    const Value* v = obj.find(key);
    if (v == nullptr) return set_err(err, std::string("缺字段 ") + key);
    if (!v->isString()) return set_err(err, std::string("字段 ") + key + " 应为 string");
    *out = v->stringValue;
    return true;
}

bool get_int(const Value& obj, const char* key, std::int64_t* out, std::string* err) {
    const Value* v = obj.find(key);
    if (v == nullptr) return set_err(err, std::string("缺字段 ") + key);
    if (!v->isNumber() || !v->isInteger) {
        return set_err(err, std::string("字段 ") + key + " 应为整数");
    }
    *out = v->intValue;
    return true;
}

bool get_bool_optional(const Value& obj, const char* key, bool fallback, bool* out,
                       std::string* err) {
    const Value* v = obj.find(key);
    if (v == nullptr) {
        *out = fallback;
        return true;
    }
    if (!v->isBool()) return set_err(err, std::string("字段 ") + key + " 应为 bool");
    *out = v->boolValue;
    return true;
}

// 解析 spec.json（§1.2 冻结字段清单）→ compiler::ir::Spec。
// 结构性错误（缺字段/类型不对/JSON 不合法）返回 false → 退出码 2；
// 语义错误（eos_id 负值等）写 *semantic_err，由调用方按退出码 3 处理；
// 其余语义（架构不支持/kv 不自洽）留给 F01 build_ir 判 → 退出码 3。
// type_ids：与 spec.tensors 等长，spec 里带 type_id 时记其值，否则 -1（B-1）。
bool parse_spec(const Value& root, compiler::ir::Spec* spec,
                std::vector<std::int64_t>* type_ids, std::string* semantic_err,
                std::string* err) {
    if (!root.isObject()) return set_err(err, "spec.json 顶层应为 object");
    std::int64_t spec_version = 0;
    if (!get_int(root, "spec_version", &spec_version, err)) return false;
    spec->spec_version = static_cast<int>(spec_version);
    if (!get_string(root, "model_label", &spec->model_label, err)) return false;
    if (!get_string(root, "architecture", &spec->architecture, err)) return false;

    const Value* shards = nullptr;
    if (!get_array(root, "shards", &shards, err)) return false;
    for (std::size_t i = 0; i < shards->arrayValue.size(); ++i) {
        const Value& item = shards->arrayValue[i];
        if (!item.isObject()) return set_err(err, "shards 元素应为 object");
        compiler::ir::ShardSpec shard;
        if (!get_string(item, "name", &shard.name, err)) return false;
        std::int64_t bytes = 0;
        if (!get_int(item, "bytes", &bytes, err)) return false;
        if (bytes < 0) return set_err(err, "shards.bytes 不能为负");
        shard.bytes = static_cast<std::uint64_t>(bytes);
        if (!get_string(item, "sha256", &shard.sha256, err)) return false;
        spec->shards.push_back(std::move(shard));
    }

    const Value* tensors = nullptr;
    if (!get_array(root, "tensors", &tensors, err)) return false;
    std::int64_t tensor_count = 0;
    if (!get_int(root, "tensor_count", &tensor_count, err)) return false;
    if (tensor_count != static_cast<std::int64_t>(tensors->arrayValue.size())) {
        return set_err(err, "tensor_count 与 tensors 长度不一致");
    }
    spec->tensor_count = static_cast<int>(tensor_count);
    type_ids->clear();
    type_ids->reserve(tensors->arrayValue.size());
    for (const Value& item : tensors->arrayValue) {
        if (!item.isObject()) return set_err(err, "tensors 元素应为 object");
        compiler::ir::TensorSpec t;
        if (!get_string(item, "name", &t.name, err)) return false;
        const Value* dims = nullptr;
        if (!get_array(item, "dims", &dims, err)) return false;
        for (const Value& d : dims->arrayValue) {
            if (!d.isNumber() || !d.isInteger) {
                return set_err(err, "tensors.dims 元素应为整数");
            }
            t.dims.push_back(d.intValue);
        }
        if (!get_string(item, "type", &t.type, err)) return false;
        std::int64_t offset = 0;
        if (!get_int(item, "offset", &offset, err)) return false;
        if (offset < 0) return set_err(err, "tensors.offset 不能为负");
        t.offset = static_cast<std::uint64_t>(offset);
        const Value* nbytes = item.find("nbytes");
        if (nbytes != nullptr) {
            if (!nbytes->isNumber() || !nbytes->isInteger) {
                return set_err(err, "tensors.nbytes 应为整数");
            }
            if (nbytes->intValue < 0) return set_err(err, "tensors.nbytes 不能为负");
            t.nbytes = static_cast<std::uint64_t>(nbytes->intValue);
        }
        const Value* shard = item.find("shard");
        if (shard != nullptr) {
            if (!shard->isString()) return set_err(err, "tensors.shard 应为 string");
            t.shard = shard->stringValue;
        }
        std::int64_t type_id = -1;
        const Value* tid = item.find("type_id");
        if (tid != nullptr) {
            if (!tid->isNumber() || !tid->isInteger) {
                return set_err(err, "tensors.type_id 应为整数");
            }
            if (tid->intValue < 0 || tid->intValue > 30) {
                return set_err(err, "tensors.type_id 超出 GGML 类型范围 0..30");
            }
            type_id = tid->intValue;
        }
        type_ids->push_back(type_id);
        spec->tensors.push_back(std::move(t));
    }

    const Value* kv = nullptr;
    if (!get_object(root, "kv", &kv, err)) return false;
    auto kv_int = [&](const char* key, int* out) -> bool {
        const Value* v = kv->find(key);
        if (v == nullptr) return set_err(err, std::string("kv 缺字段 ") + key);
        if (v->isNull()) {
            *out = 0;  // 语义缺失（如 qwen4exp 的 feed_forward_length）留给 F01 拒收
            return true;
        }
        if (!v->isNumber() || !v->isInteger) {
            return set_err(err, std::string("kv.") + key + " 应为整数");
        }
        if (v->intValue < -2147483648LL || v->intValue > 2147483647LL) {
            return set_err(err, std::string("kv.") + key + " 越界");
        }
        *out = static_cast<int>(v->intValue);
        return true;
    };
    auto kv_double = [&](const char* key, double* out) -> bool {
        const Value* v = kv->find(key);
        if (v == nullptr) return set_err(err, std::string("kv 缺字段 ") + key);
        if (v->isNull()) {
            *out = 0.0;
            return true;
        }
        if (!v->isNumber()) return set_err(err, std::string("kv.") + key + " 应为 number");
        *out = v->isInteger ? static_cast<double>(v->intValue) : v->numberValue;
        return true;
    };
    if (!kv_int("block_count", &spec->kv.block_count)) return false;
    if (!kv_int("embedding_length", &spec->kv.embedding_length)) return false;
    if (!kv_int("feed_forward_length", &spec->kv.feed_forward_length)) return false;
    if (!kv_int("head_count", &spec->kv.head_count)) return false;
    if (!kv_int("head_count_kv", &spec->kv.head_count_kv)) return false;
    if (!kv_int("head_dim", &spec->kv.head_dim)) return false;
    if (!kv_int("value_length", &spec->kv.value_length)) return false;
    if (!kv_int("context_length", &spec->kv.context_length)) return false;
    if (!kv_double("rms_eps", &spec->kv.rms_eps)) return false;
    if (!kv_double("rope_freq_base", &spec->kv.rope_freq_base)) return false;
    {
        const Value* sections = kv->find("rope_sections");
        if (sections == nullptr) return set_err(err, "kv 缺字段 rope_sections");
        if (sections->isNull()) {
            spec->kv.rope_sections.clear();
        } else if (sections->isArray()) {
            for (const Value& s : sections->arrayValue) {
                if (!s.isNumber() || !s.isInteger) {
                    return set_err(err, "kv.rope_sections 元素应为整数");
                }
                spec->kv.rope_sections.push_back(static_cast<std::int32_t>(s.intValue));
            }
        } else {
            return set_err(err, "kv.rope_sections 应为 null 或整数数组");
        }
    }

    const Value* tokenizer = nullptr;
    if (!get_object(root, "tokenizer", &tokenizer, err)) return false;
    {
        const Value* eos = tokenizer->find("eos_id");
        if (eos == nullptr || eos->isNull()) {
            spec->tokenizer.eos_id = -1;
        } else if (eos->isNumber() && eos->isInteger) {
            if (eos->intValue < 0) {
                if (semantic_err != nullptr && semantic_err->empty()) {
                    *semantic_err = "tokenizer.eos_id 不能为负";
                }
                spec->tokenizer.eos_id = -1;
            } else if (eos->intValue > 2147483647LL) {
                return set_err(err, "tokenizer.eos_id 越界");
            } else {
                spec->tokenizer.eos_id = static_cast<int>(eos->intValue);
            }
        } else {
            return set_err(err, "tokenizer.eos_id 应为 null 或整数");
        }
        if (!get_bool_optional(*tokenizer, "add_bos", false, &spec->tokenizer.add_bos, err)) {
            return false;
        }
        if (!get_bool_optional(*tokenizer, "add_eos", false, &spec->tokenizer.add_eos, err)) {
            return false;
        }
    }
    return true;
}

CompileOutcome fail(int exit_code, std::string message) {
    CompileOutcome out;
    out.exitCode = exit_code;
    out.error = std::move(message);
    return out;
}

// ---------------------------------------------------------------------------
// B-1：spec.json 与 GGUF 文件的一致性校验
// ---------------------------------------------------------------------------
struct ValidateOutcome {
    int exitCode = 0;  // 0 通过；3 模型被拒；4 IO 失败
    std::string error;
};

ValidateOutcome validate_spec_vs_gguf(const compiler::ir::Spec& spec,
                                      const std::vector<std::int64_t>& type_ids,
                                      const compiler::fingerprint::GgufInfo& info,
                                      const std::string& modelPath) {
    namespace fp = compiler::fingerprint;
    auto reject = [](const std::string& msg) {
        ValidateOutcome o;
        o.exitCode = a04::kExitRuntimeError;
        o.error = msg;
        return o;
    };
    auto ioerr = [](const std::string& msg) {
        ValidateOutcome o;
        o.exitCode = a04::kExitTestFailure;
        o.error = msg;
        return o;
    };

    const fs::path model_path(modelPath);
    const std::string model_name = model_path.filename().string();
    fs::path model_dir = model_path.parent_path();
    if (model_dir.empty()) model_dir = fs::path(".");

    // 1) 分片：模型文件名必须在 shards 里；每个分片实际大小与 SHA-256 与 spec 一致。
    bool model_in_shards = false;
    std::unordered_map<std::string, std::uint64_t> shard_sizes;
    for (const compiler::ir::ShardSpec& shard : spec.shards) {
        if (shard.name == model_name) model_in_shards = true;
        const fs::path shard_path = model_dir / shard.name;
        std::error_code ec;
        if (!fs::is_regular_file(shard_path, ec) || ec) {
            return reject("spec.shards 中的分片文件不存在: " + shard.name);
        }
        const std::uint64_t actual_size = fs::file_size(shard_path, ec);
        if (ec) return ioerr("读取分片文件大小失败: " + shard.name);
        if (actual_size != shard.bytes) {
            return reject("分片 " + shard.name + " 大小与 spec.shards.bytes 不一致（spec " +
                          std::to_string(shard.bytes) + "，实际 " +
                          std::to_string(actual_size) + "）");
        }
        std::string actual_sha;
        const fp::Status fst = fp::file_sha256(shard_path.string(), &actual_sha);
        if (!fst.ok()) {
            return ioerr(std::string("计算分片 SHA-256 失败 [") + fp::to_string(fst.code) + "] " +
                         fst.object + ": " + fst.message);
        }
        if (actual_sha != shard.sha256) {
            return reject("分片 " + shard.name + " 的 SHA-256 与 spec.shards.sha256 不一致");
        }
        shard_sizes[shard.name] = actual_size;
    }
    if (!model_in_shards) {
        return reject("模型文件名 " + model_name + " 不在 spec.shards 中");
    }

    // 2) tensor_count 与 GGUF 头 n_tensors 一致。
    if (static_cast<std::uint64_t>(spec.tensors.size()) != info.nTensors) {
        return reject("spec tensors 条数 " + std::to_string(spec.tensors.size()) +
                      " 与 GGUF 头 n_tensors " + std::to_string(info.nTensors) + " 不一致");
    }
    std::unordered_map<std::string, const fp::TensorEntry*> dir;
    dir.reserve(info.tensors.size() * 2 + 1);
    for (const fp::TensorEntry& entry : info.tensors) {
        if (!dir.emplace(entry.name, &entry).second) {
            return reject("GGUF 张量目录有重复张量名: " + entry.name);
        }
    }
    if (dir.size() != info.nTensors) {
        return reject("GGUF 张量目录条数与 n_tensors 不一致");
    }

    // 3) 逐条 spec 张量与 GGUF 目录比对：名字/dims/type_id/offset/nbytes/越界。
    std::unordered_set<std::string> spec_names;
    spec_names.reserve(spec.tensors.size() * 2 + 1);
    for (std::size_t i = 0; i < spec.tensors.size(); ++i) {
        const compiler::ir::TensorSpec& t = spec.tensors[i];
        if (!spec_names.insert(t.name).second) {
            return reject("spec.tensors 有重复张量名: " + t.name);
        }
        const auto it = dir.find(t.name);
        if (it == dir.end()) return reject("spec 张量不在 GGUF 目录中: " + t.name);
        const fp::TensorEntry& g = *it->second;
        bool dims_ok = g.dims.size() == t.dims.size();
        if (dims_ok) {
            for (std::size_t k = 0; k < t.dims.size(); ++k) {
                if (t.dims[k] < 0 || static_cast<std::uint64_t>(t.dims[k]) != g.dims[k]) {
                    dims_ok = false;
                    break;
                }
            }
        }
        if (!dims_ok) return reject("张量 " + t.name + " 的 dims 与 GGUF 目录不一致");
        std::uint32_t type_id = 0;
        if (!fp::ggml_type_id_from_name(t.type, &type_id)) {
            return reject("张量 " + t.name + " 的 type 未知: " + t.type);
        }
        if (!fp::ggml_type_id_valid(g.typeId)) {
            return reject("GGUF 张量 " + t.name + " 的 type_id 非法: " +
                          std::to_string(g.typeId));
        }
        if (g.typeId != type_id) {
            return reject("张量 " + t.name + " 的 type_id 与 GGUF 目录不一致（spec type " +
                          t.type + " -> " + std::to_string(type_id) + "，GGUF " +
                          std::to_string(g.typeId) + "）");
        }
        if (i < type_ids.size() && type_ids[i] >= 0 &&
            static_cast<std::uint64_t>(type_ids[i]) != type_id) {
            return reject("张量 " + t.name + " 的 spec type_id 与 type 名字不一致");
        }
        std::uint64_t expected_nbytes = 0;
        if (!fp::ggml_type_nbytes(g.dims, type_id, &expected_nbytes)) {
            return reject("张量 " + t.name + " 的类型不支持字节数校验: " + t.type);
        }
        if (t.nbytes != expected_nbytes) {
            return reject("张量 " + t.name + " 的 nbytes 与 dims/type 不自洽（spec " +
                          std::to_string(t.nbytes) + "，应为 " +
                          std::to_string(expected_nbytes) + "）");
        }
        if (t.offset != g.offset) {
            return reject("张量 " + t.name + " 的 offset 与 GGUF 目录不一致");
        }
        if (t.shard.empty()) return reject("张量 " + t.name + " 缺 shard 归属");
        const auto sit = shard_sizes.find(t.shard);
        if (sit == shard_sizes.end()) {
            return reject("张量 " + t.name + " 的 shard 不在 spec.shards 中: " + t.shard);
        }
        if (t.offset > sit->second || t.nbytes > sit->second - t.offset) {
            return reject("张量 " + t.name + " 的 offset+nbytes 越过分片文件末尾");
        }
    }

    // 4) block_count 与层内张量名一致（qwen3 结构）。
    if (dir.find("token_embd.weight") == dir.end()) {
        return reject("GGUF 目录缺必需张量: token_embd.weight");
    }
    if (dir.find("output_norm.weight") == dir.end()) {
        return reject("GGUF 目录缺必需张量: output_norm.weight");
    }
    const char* layer_suffixes[] = {
        "attn_norm.weight", "attn_q.weight",  "attn_q_norm.weight", "attn_k.weight",
        "attn_k_norm.weight", "attn_v.weight", "attn_output.weight", "ffn_norm.weight",
        "ffn_gate.weight",   "ffn_up.weight", "ffn_down.weight",
    };
    const int layers = spec.kv.block_count;
    if (layers <= 0) return reject("spec.kv.block_count 必须 > 0");
    for (int il = 0; il < layers; ++il) {
        const std::string prefix = "blk." + std::to_string(il) + ".";
        for (const char* suffix : layer_suffixes) {
            if (dir.find(prefix + suffix) == dir.end()) {
                return reject("GGUF 目录缺第 " + std::to_string(il) + " 层张量: " + prefix +
                              suffix);
            }
        }
    }
    for (const fp::TensorEntry& entry : info.tensors) {
        if (entry.name.rfind("blk.", 0) != 0) continue;
        const std::size_t dot = entry.name.find('.', 4);
        if (dot == std::string::npos) continue;
        const std::string num = entry.name.substr(4, dot - 4);
        if (num.empty()) continue;
        bool digits = true;
        for (char c : num) {
            if (c < '0' || c > '9') {
                digits = false;
                break;
            }
        }
        if (!digits) continue;
        const long layer = std::strtol(num.c_str(), nullptr, 10);
        if (layer >= layers) {
            return reject("GGUF 目录含超出 block_count 的层张量: " + entry.name);
        }
    }
    return ValidateOutcome{};
}

// spec → 指纹输入（B-2：KV 段纳入 model_sha256）。
compiler::fingerprint::SpecFingerprint make_spec_fingerprint(const compiler::ir::Spec& spec) {
    compiler::fingerprint::SpecFingerprint f;
    for (const compiler::ir::ShardSpec& s : spec.shards) {
        compiler::fingerprint::ShardInfo info;
        info.name = s.name;
        info.bytes = s.bytes;
        info.sha256 = s.sha256;
        f.shards.push_back(std::move(info));
    }
    f.architecture = spec.architecture;
    f.blockCount = spec.kv.block_count;
    f.embeddingLength = spec.kv.embedding_length;
    f.feedForwardLength = spec.kv.feed_forward_length;
    f.headCount = spec.kv.head_count;
    f.headCountKv = spec.kv.head_count_kv;
    f.headDim = spec.kv.head_dim;
    f.valueLength = spec.kv.value_length;
    f.contextLength = spec.kv.context_length;
    f.rmsEps = spec.kv.rms_eps;
    f.ropeFreqBase = spec.kv.rope_freq_base;
    f.ropeSections = spec.kv.rope_sections;
    f.hasEosId = spec.tokenizer.eos_id >= 0;
    f.eosId = spec.tokenizer.eos_id;
    f.addBos = spec.tokenizer.add_bos;
    f.addEos = spec.tokenizer.add_eos;
    return f;
}

bool build_phase(const compiler::ir::Spec& spec, compiler::ir::Phase phase,
                 compiler::ir::Ir* ir, compiler::planner::Plan* layout, std::string* err) {
    const compiler::ir::Status st = compiler::ir::build_ir(spec, phase, ir);
    if (!st.ok()) {
        set_err(err, std::string("F01 构图失败 [") + compiler::ir::to_string(st.code) + "] " +
                         st.object + ": " + st.message);
        return false;
    }
    compiler::planner::Options options;
    options.reuse = true;
    options.alignment = compiler::planner::kDefaultAlignment;
    const compiler::planner::Status ps = compiler::planner::plan(*ir, layout, options);
    if (!ps.ok()) {
        set_err(err, std::string("F02 布局失败 [") + compiler::planner::to_string(ps.code) +
                         "] " + ps.object + ": " + ps.message);
        return false;
    }
    return true;
}

}  // namespace

CompileOutcome compile(const std::string& specPath, const std::string& modelPath,
                       const std::string& planDir) {
    std::error_code ec;

    // 1) spec.json：路径 / 读取 / 解析（用法错误 2；读错误 4）。
    if (!fs::is_regular_file(specPath, ec) || ec) {
        return fail(a04::kExitInvalidUsage, "spec 文件不存在: " + specPath);
    }
    std::string specText;
    {
        std::ifstream in(specPath, std::ios::binary);
        if (!in) return fail(a04::kExitInvalidUsage, "无法打开 spec 文件: " + specPath);
        specText.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (in.bad()) return fail(a04::kExitTestFailure, "读取 spec 文件失败: " + specPath);
    }
    Value root;
    const compiler::json::ParseStatus parsed = compiler::json::parse(specText, &root);
    if (!parsed.ok) {
        return fail(a04::kExitInvalidUsage,
                    "spec.json 解析失败: " + parsed.message + " @ " +
                        std::to_string(parsed.offset));
    }
    compiler::ir::Spec spec;
    std::vector<std::int64_t> type_ids;
    std::string semantic_err;
    std::string err;
    if (!parse_spec(root, &spec, &type_ids, &semantic_err, &err)) {
        return fail(a04::kExitInvalidUsage, "spec.json 字段错误: " + err);
    }
    if (!semantic_err.empty()) {
        return fail(a04::kExitRuntimeError, "spec.json 语义非法: " + semantic_err);
    }

    // 2) 模型路径必须存在（路径不存在 = 用法错误 2，§4.7）。
    if (!fs::is_regular_file(modelPath, ec) || ec) {
        return fail(a04::kExitInvalidUsage, "模型文件不存在: " + modelPath);
    }

    // 3) 读 GGUF 头 + 张量目录（不读张量数据字节），并做 spec ↔ GGUF 一致性
    //    校验（B-1）：不一致 → 3（模型被拒），不出 Plan。
    compiler::fingerprint::GgufInfo gguf;
    const compiler::fingerprint::Status gst =
        compiler::fingerprint::read_gguf_info(modelPath, &gguf);
    if (!gst.ok()) {
        const int code = gst.code == compiler::fingerprint::Code::BadGguf
                             ? a04::kExitRuntimeError
                             : a04::kExitTestFailure;
        return fail(code, std::string("读取 GGUF 目录失败 [") +
                              compiler::fingerprint::to_string(gst.code) + "] " + gst.object +
                              ": " + gst.message);
    }
    {
        const ValidateOutcome v = validate_spec_vs_gguf(spec, type_ids, gguf, modelPath);
        if (v.exitCode != 0) return fail(v.exitCode, "spec 与模型不一致: " + v.error);
    }

    // 4) 构图 + 布局（两份 phase）：不支持架构/缺张量/kv 非法 → 模型被拒 3。
    compiler::ir::Ir ir_prefill;
    compiler::ir::Ir ir_decode;
    compiler::planner::Plan layout_prefill;
    compiler::planner::Plan layout_decode;
    if (!build_phase(spec, compiler::ir::Phase::Prefill, &ir_prefill, &layout_prefill, &err)) {
        return fail(a04::kExitRuntimeError, err);
    }
    if (!build_phase(spec, compiler::ir::Phase::Decode, &ir_decode, &layout_decode, &err)) {
        return fail(a04::kExitRuntimeError, err);
    }

    // 5) device_key（compile 只需要 Device::deviceKey()；设备不可用 → 4）。
    rt::Device device;
    if (!device.available()) {
        return fail(a04::kExitTestFailure, "设备不可用: " + device.reason());
    }
    const std::string deviceKey = device.deviceKey();

    // 6) 模型指纹（B-2：spec shards + spec KV 段 + GGUF 头/目录；不读张量数据字节）。
    std::string modelSha;
    const compiler::fingerprint::Status fst =
        compiler::fingerprint::compute_model_sha256(gguf, make_spec_fingerprint(spec),
                                                    &modelSha);
    if (!fst.ok()) {
        return fail(a04::kExitRuntimeError, std::string("模型指纹失败 [") +
                                                compiler::fingerprint::to_string(fst.code) +
                                                "] " + fst.object + ": " + fst.message);
    }

    // 7) 计划目录：创建 + 清理遗留 .plan.tmp.<pid>。
    if (planDir.empty()) return fail(a04::kExitInvalidUsage, "--plan-dir 不能为空");
    fs::create_directories(fs::path(planDir), ec);
    if (ec || !fs::is_directory(fs::path(planDir), ec)) {
        return fail(a04::kExitTestFailure, "无法创建 plan 目录: " + planDir);
    }
    compiler::plan::cleanup_stale_temps(planDir);

    // 8) 两份 Plan：文档 → 序列化 → 键 → 原子发布。
    const bool hasEos = spec.tokenizer.eos_id >= 0;
    struct PhaseJob {
        compiler::ir::Phase phase;
        const compiler::ir::Ir* ir;
        const compiler::planner::Plan* layout;
        std::string planPath;
        std::string planKey;
        int opCount = 0;
        int bufferCount = 0;
    };
    PhaseJob jobs[2] = {
        {compiler::ir::Phase::Prefill, &ir_prefill, &layout_prefill, {}, {}, 0, 0},
        {compiler::ir::Phase::Decode, &ir_decode, &layout_decode, {}, {}, 0, 0},
    };
    for (PhaseJob& job : jobs) {
        const compiler::plan::PlanDocument doc = compiler::plan::make_document(
            *job.ir, *job.layout, job.phase, modelSha, hasEos, spec.tokenizer.eos_id);
        std::string bytes;
        const compiler::plan::Status sst = compiler::plan::serialize(doc, &bytes);
        if (!sst.ok()) {
            return fail(a04::kExitRuntimeError,
                        std::string("Plan 序列化失败 [") + compiler::plan::to_string(sst.code) +
                            "] " + sst.object + ": " + sst.message);
        }
        const std::string phaseName = compiler::ir::to_string(job.phase);
        job.planKey = compiler::plan::plan_key(modelSha, deviceKey, phaseName);
        if (job.planKey.empty()) {
            return fail(a04::kExitRuntimeError, "Plan 键计算失败（phase 或 model_sha256 非法）");
        }
        const std::string fileName = job.planKey + ".plan";
        const compiler::plan::PublishResult pub =
            compiler::plan::publish_atomic(planDir, fileName, bytes, modelSha);
        if (!pub.ok()) {
            return fail(a04::kExitTestFailure,
                        std::string("Plan 发布失败 [") + compiler::plan::to_string(pub.code) +
                            "] " + pub.targetPath + ": " + pub.message);
        }
        job.planPath = pub.targetPath;
        job.opCount = static_cast<int>(doc.ops.size());
        job.bufferCount = static_cast<int>(doc.buffers.size());
    }

    CompileOutcome out;
    out.exitCode = a04::kExitOk;
    out.summary.prefillPlan = jobs[0].planPath;
    out.summary.decodePlan = jobs[1].planPath;
    out.summary.planKeyPrefix = jobs[0].planKey.substr(0, 16);
    out.summary.opCount = jobs[0].opCount;
    out.summary.bufferCount = jobs[0].bufferCount;

    Value summary = Value::object();
    summary.set("ok", Value::boolean(true));
    summary.set("prefill_plan", Value::string(out.summary.prefillPlan));
    summary.set("decode_plan", Value::string(out.summary.decodePlan));
    summary.set("plan_key_prefix", Value::string(out.summary.planKeyPrefix));
    summary.set("op_count", Value::integer(out.summary.opCount));
    summary.set("buffer_count", Value::integer(out.summary.bufferCount));
    out.summary.summaryJson = compiler::json::serialize(summary, false);
    return out;
}

namespace {

void print_usage(const char* program) {
    std::fprintf(stderr,
                 "usage: %s compile --spec <spec.json> --model <model.gguf> --plan-dir <dir>\n",
                 program);
}

}  // namespace

int compileMain(int argc, char** argv) {
    std::string specPath;
    std::string modelPath;
    std::string planDir;
    bool haveSpec = false;
    bool haveModel = false;
    bool haveDir = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto take = [&](std::string* dst, bool* flag) -> bool {
            if (*flag) {
                std::fprintf(stderr, "a04 compile: 选项 %.*s 重复\n",
                             static_cast<int>(arg.size()), arg.data());
                return false;
            }
            if (i + 1 >= argc) {
                std::fprintf(stderr, "a04 compile: 选项 %.*s 缺参数\n",
                             static_cast<int>(arg.size()), arg.data());
                return false;
            }
            *dst = argv[++i];
            *flag = true;
            return true;
        };
        bool ok = false;
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return a04::kExitOk;
        } else if (arg == "--spec") {
            ok = take(&specPath, &haveSpec);
        } else if (arg == "--model") {
            ok = take(&modelPath, &haveModel);
        } else if (arg == "--plan-dir") {
            ok = take(&planDir, &haveDir);
        } else {
            std::fprintf(stderr, "a04 compile: 未知选项 '%.*s'\n",
                         static_cast<int>(arg.size()), arg.data());
            print_usage(argv[0]);
            return a04::kExitInvalidUsage;
        }
        if (!ok) {
            print_usage(argv[0]);
            return a04::kExitInvalidUsage;
        }
    }
    if (!haveSpec || !haveModel || !haveDir) {
        std::fprintf(stderr, "a04 compile: 缺少必需选项（--spec/--model/--plan-dir）\n");
        print_usage(argv[0]);
        return a04::kExitInvalidUsage;
    }
    const CompileOutcome out = compile(specPath, modelPath, planDir);
    if (out.exitCode != a04::kExitOk) {
        std::fprintf(stderr, "a04 compile: %s\n", out.error.c_str());
        return out.exitCode;
    }
    std::printf("%s\n", out.summary.summaryJson.c_str());
    return a04::kExitOk;
}

}  // namespace compile
}  // namespace a04
