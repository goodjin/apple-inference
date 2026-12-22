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
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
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
// 语义错误（架构不支持/kv 不自洽）留给 F01 build_ir 判 → 退出码 3。
bool parse_spec(const Value& root, compiler::ir::Spec* spec, std::string* err) {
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
            spec->tokenizer.eos_id = static_cast<int>(eos->intValue);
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
    std::string err;
    if (!parse_spec(root, &spec, &err)) {
        return fail(a04::kExitInvalidUsage, "spec.json 字段错误: " + err);
    }

    // 2) 模型路径必须存在（路径不存在 = 用法错误 2，§4.7）。
    if (!fs::is_regular_file(modelPath, ec) || ec) {
        return fail(a04::kExitInvalidUsage, "模型文件不存在: " + modelPath);
    }

    // 3) 构图 + 布局（两份 phase）：不支持架构/缺张量/kv 非法 → 模型被拒 3。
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

    // 4) device_key（compile 只需要 Device::deviceKey()；设备不可用 → 4）。
    rt::Device device;
    if (!device.available()) {
        return fail(a04::kExitTestFailure, "设备不可用: " + device.reason());
    }
    const std::string deviceKey = device.deviceKey();

    // 5) 模型指纹（读 GGUF 头 + 张量目录，不读张量字节）。
    std::vector<compiler::fingerprint::ShardInfo> shards;
    shards.reserve(spec.shards.size());
    for (const compiler::ir::ShardSpec& s : spec.shards) {
        compiler::fingerprint::ShardInfo info;
        info.name = s.name;
        info.bytes = s.bytes;
        info.sha256 = s.sha256;
        shards.push_back(std::move(info));
    }
    std::string modelSha;
    const compiler::fingerprint::Status fst =
        compiler::fingerprint::compute_model_sha256(modelPath, shards, &modelSha);
    if (!fst.ok()) {
        const int code = fst.code == compiler::fingerprint::Code::BadGguf
                             ? a04::kExitRuntimeError
                             : a04::kExitTestFailure;
        return fail(code, std::string("模型指纹失败 [") +
                              compiler::fingerprint::to_string(fst.code) + "] " + fst.object +
                              ": " + fst.message);
    }

    // 6) 计划目录：创建 + 清理遗留 .plan.tmp.<pid>。
    if (planDir.empty()) return fail(a04::kExitInvalidUsage, "--plan-dir 不能为空");
    fs::create_directories(fs::path(planDir), ec);
    if (ec || !fs::is_directory(fs::path(planDir), ec)) {
        return fail(a04::kExitTestFailure, "无法创建 plan 目录: " + planDir);
    }
    compiler::plan::cleanup_stale_temps(planDir);

    // 7) 两份 Plan：文档 → 序列化 → 键 → 原子发布。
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
        if (arg == "--spec") {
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
