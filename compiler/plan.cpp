// compiler/plan.cpp —— 版本化 Plan 的序列化 / 反序列化 / 校验 / 键 / 原子发布
// （卡 F03.plan.01）。格式与契约见 compiler/plan.hpp 文件头注释。
#include "plan.hpp"

#include "json.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace compiler {
namespace plan {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

std::string sha256_hex(const void* data, std::size_t size) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, static_cast<CC_LONG>(size), digest);
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(2 * CC_SHA256_DIGEST_LENGTH);
    for (unsigned char byte : digest) {
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0x0F]);
    }
    return out;
}

std::string sha256_hex(std::string_view data) {
    return sha256_hex(data.data(), data.size());
}

const char* to_string(Code code) {
    switch (code) {
        case Code::Ok: return "OK";
        case Code::BadMagic: return "PLAN_BAD_MAGIC";
        case Code::UnknownVersion: return "PLAN_UNKNOWN_VERSION";
        case Code::Corrupted: return "PLAN_CORRUPTED";
        case Code::ModelMismatch: return "PLAN_MODEL_MISMATCH";
        case Code::InvalidArgument: return "PLAN_INVALID_ARGUMENT";
        case Code::IoError: return "PLAN_IO_ERROR";
    }
    return "PLAN_UNKNOWN";
}

namespace {

Status make_status(Code code, std::string object, std::string message) {
    Status s;
    s.code = code;
    s.object = std::move(object);
    s.message = std::move(message);
    return s;
}

bool is_lower_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

void put_u32_le(char* dst, std::uint32_t v) {
    dst[0] = static_cast<char>(v & 0xFFu);
    dst[1] = static_cast<char>((v >> 8) & 0xFFu);
    dst[2] = static_cast<char>((v >> 16) & 0xFFu);
    dst[3] = static_cast<char>((v >> 24) & 0xFFu);
}

std::uint32_t get_u32_le(const char* src) {
    return static_cast<std::uint32_t>(static_cast<unsigned char>(src[0])) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(src[1])) << 8) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(src[2])) << 16) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(src[3])) << 24);
}

const char* dtype_to_string(ir::Dtype dtype) {
    switch (dtype) {
        case ir::Dtype::F32: return "F32";
        case ir::Dtype::F16: return "F16";
        case ir::Dtype::BF16: return "BF16";
        case ir::Dtype::Q4_1: return "Q4_1";
        case ir::Dtype::Q8_0: return "Q8_0";
        case ir::Dtype::IQ4_NL: return "IQ4_NL";
        case ir::Dtype::Q4_K: return "Q4_K";
        case ir::Dtype::I32: return "I32";
        case ir::Dtype::U8: return "U8";
        case ir::Dtype::Unknown: return "Unknown";
    }
    return "Unknown";
}

bool dtype_from_name(const std::string& name, ir::Dtype* out) {
    if (name == "Unknown") {
        *out = ir::Dtype::Unknown;
        return true;
    }
    const ir::Dtype d = ir::dtype_from_string(name);
    if (d == ir::Dtype::Unknown) return false;
    *out = d;
    return true;
}

const char* role_to_string(ir::Role role) {
    switch (role) {
        case ir::Role::Input: return "Input";
        case ir::Role::Output: return "Output";
        case ir::Role::State: return "State";
        case ir::Role::Scratch: return "Scratch";
    }
    return "Input";
}

bool role_from_name(const std::string& name, ir::Role* out) {
    if (name == "Input") { *out = ir::Role::Input; return true; }
    if (name == "Output") { *out = ir::Role::Output; return true; }
    if (name == "State") { *out = ir::Role::State; return true; }
    if (name == "Scratch") { *out = ir::Role::Scratch; return true; }
    return false;
}

bool opkind_from_name(const std::string& name, ir::OpKind* out) {
    static const ir::OpKind kAll[] = {
        ir::OpKind::EmbeddingLookup, ir::OpKind::RmsNorm, ir::OpKind::QkvProjection,
        ir::OpKind::Gemv, ir::OpKind::Gemm, ir::OpKind::RoPE,
        ir::OpKind::QkScaledDotProduct, ir::OpKind::Softmax, ir::OpKind::WeightedSum,
        ir::OpKind::Attention, ir::OpKind::Residual, ir::OpKind::SwiGLU,
        ir::OpKind::OutputHead,
    };
    for (ir::OpKind kind : kAll) {
        if (name == ir::to_string(kind)) {
            *out = kind;
            return true;
        }
    }
    return false;
}

bool phase_from_name(const std::string& name, ir::Phase* out) {
    if (name == "prefill") { *out = ir::Phase::Prefill; return true; }
    if (name == "decode") { *out = ir::Phase::Decode; return true; }
    return false;
}

// slot_count 上界（N1）：正常模型远小于此值，超过视为损坏 Plan。
constexpr std::uint64_t kMaxSlots = 1000000;

bool known_weight_type(const std::string& t) {
    return t == "F32" || t == "F16" || t == "BF16" || t == "Q4_1" || t == "Q8_0" ||
           t == "IQ4_NL" || t == "Q4_K";
}

// ops 的基本语义校验（找茬 N-4）：JSON 层只保证类型，这里兜底 Plan 绕过
// build_ir 直接加载时的明显不自洽。返回 false 时 *err 写原因。
bool validate_op_semantics(const ir::Op& op, std::string* err) {
    auto fail = [err](const std::string& msg) {
        if (err != nullptr) *err = msg;
        return false;
    };
    const ir::Params& p = op.params;
    switch (op.kind) {
        case ir::OpKind::EmbeddingLookup:
            if (p.n_in == 0) return fail("EmbeddingLookup 的 n_in 必须 > 0");
            if (p.weight_name.empty()) return fail("EmbeddingLookup 缺 weight_name");
            if (!known_weight_type(p.weight_type)) {
                return fail("EmbeddingLookup 的 weight_type 未知: " + p.weight_type);
            }
            if (op.outputs.size() != 1) return fail("EmbeddingLookup 必须 1 个输出");
            break;
        case ir::OpKind::RmsNorm:
            if (!(p.eps > 0.0f)) return fail("RmsNorm 的 eps 必须 > 0");
            if (p.weight_name.empty()) return fail("RmsNorm 缺 weight_name");
            if (!known_weight_type(p.weight_type)) {
                return fail("RmsNorm 的 weight_type 未知: " + p.weight_type);
            }
            if (op.inputs.size() < 2 || op.outputs.size() != 1) {
                return fail("RmsNorm 输入/输出数量非法");
            }
            if (p.per_head && (p.head_dim == 0 || p.n_heads == 0)) {
                return fail("RmsNorm per_head 缺 head_dim/n_heads");
            }
            break;
        case ir::OpKind::Gemm:
        case ir::OpKind::Gemv:
            if (p.n_in == 0 || p.n_out == 0) return fail("Gemm/Gemv 的 n_in/n_out 必须 > 0");
            if (p.weight_name.empty()) return fail("Gemm/Gemv 缺 weight_name");
            if (!known_weight_type(p.weight_type)) {
                return fail("Gemm/Gemv 的 weight_type 未知: " + p.weight_type);
            }
            if (op.inputs.size() < 2 || op.outputs.size() != 1) {
                return fail("Gemm/Gemv 输入/输出数量非法");
            }
            break;
        case ir::OpKind::RoPE:
            if (p.n_heads == 0 || p.head_dim == 0 || p.n_dims_rot == 0) {
                return fail("RoPE 缺 n_heads/head_dim/n_dims_rot");
            }
            if (!(p.freq_base > 0.0)) return fail("RoPE 的 freq_base 必须 > 0");
            if (!p.rope_sections.empty()) {
                std::int64_t rot = 0;
                for (std::int32_t s : p.rope_sections) {
                    if (s < 0) return fail("RoPE 的 rope_sections 含负值");
                    rot += 2 * static_cast<std::int64_t>(s);
                }
                if (rot != static_cast<std::int64_t>(p.n_dims_rot)) {
                    return fail("RoPE 的 rope_sections 与 n_dims_rot 不自洽");
                }
            } else if (p.n_dims_rot != p.head_dim) {
                return fail("RoPE 无 sections 时 n_dims_rot 应等于 head_dim");
            }
            if (op.inputs.size() != 1 || op.outputs.size() != 1) {
                return fail("RoPE 输入/输出数量非法");
            }
            break;
        case ir::OpKind::Attention:
            if (p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
                return fail("Attention 缺 n_heads/n_kv_heads/head_dim");
            }
            if (p.n_heads % p.n_kv_heads != 0) {
                return fail("Attention 的 n_heads 不能被 n_kv_heads 整除");
            }
            if (!(p.scale > 0.0f)) return fail("Attention 的 scale 必须 > 0");
            if (op.inputs.size() != 3 || op.outputs.size() != 1 || op.states.size() != 1) {
                return fail("Attention 输入/输出/状态数量非法");
            }
            break;
        case ir::OpKind::Residual:
            if (op.inputs.size() != 2 || op.outputs.size() != 1) {
                return fail("Residual 必须 2 入 1 出");
            }
            break;
        case ir::OpKind::SwiGLU:
            if (p.n_ff == 0 || p.chunk_size == 0 || p.chunk_count == 0) {
                return fail("SwiGLU 缺 n_ff/chunk_size/chunk_count");
            }
            if (p.chunk_count != (p.n_ff + p.chunk_size - 1) / p.chunk_size) {
                return fail("SwiGLU 的 chunk_count 与 n_ff/chunk_size 不自洽");
            }
            if (op.inputs.size() != 2 || op.outputs.size() != 1) {
                return fail("SwiGLU 必须 2 入 1 出");
            }
            break;
        case ir::OpKind::QkvProjection:
        case ir::OpKind::QkScaledDotProduct:
        case ir::OpKind::Softmax:
        case ir::OpKind::WeightedSum:
        case ir::OpKind::OutputHead:
            return fail(std::string("Plan 不应含 op kind ") + ir::to_string(op.kind));
    }
    return true;
}

std::string lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

// 内核选择（见 plan.hpp 文件头注释）。
bool select_kernel(const ir::Op& op, std::string* kernel, std::vector<std::string>* fallbacks) {
    fallbacks->clear();
    if (op.kind == ir::OpKind::EmbeddingLookup) {
        *kernel = "cpu_embedding_gather";
        return true;
    }
    if (op.kind != ir::OpKind::Gemm && op.kind != ir::OpKind::Gemv) return false;
    const bool is_gemm = op.kind == ir::OpKind::Gemm;
    const std::string& wt = op.params.weight_type;
    if (wt == "Q4_1") {
        *kernel = is_gemm ? "gemm_q4_1" : "gemv_q4_1";
        fallbacks->push_back(is_gemm ? "gemm_f32" : "gemv_f32");
    } else if (wt == "F32") {
        *kernel = is_gemm ? "gemm_f32" : "gemv_f32";
    } else {
        *kernel = std::string(is_gemm ? "gemm_" : "gemv_") + lower_ascii(wt);
    }
    return true;
}

// ---------------------------------------------------------------------------
// JSON 构建（序列化）
// ---------------------------------------------------------------------------

json::Value ref_to_json(const ir::TensorRef& ref) {
    json::Value obj = json::Value::object();
    obj.set("name", json::Value::string(ref.name));
    obj.set("role", json::Value::string(role_to_string(ref.role)));
    obj.set("dtype", json::Value::string(dtype_to_string(ref.dtype)));
    json::Value shape = json::Value::array();
    for (std::int64_t d : ref.shape) shape.push(json::Value::integer(d));
    obj.set("shape", std::move(shape));
    obj.set("buffer_slot", json::Value::integer(ref.buffer_slot));
    return obj;
}

json::Value params_to_json(const ir::Params& p) {
    json::Value obj = json::Value::object();
    obj.set("eps", json::Value::number(static_cast<double>(p.eps)));
    obj.set("scale", json::Value::number(static_cast<double>(p.scale)));
    obj.set("freq_base", json::Value::number(p.freq_base));
    obj.set("n_heads", json::Value::integer(static_cast<std::int64_t>(p.n_heads)));
    obj.set("n_kv_heads", json::Value::integer(static_cast<std::int64_t>(p.n_kv_heads)));
    obj.set("head_dim", json::Value::integer(static_cast<std::int64_t>(p.head_dim)));
    obj.set("n_dims_rot", json::Value::integer(static_cast<std::int64_t>(p.n_dims_rot)));
    obj.set("n_in", json::Value::integer(static_cast<std::int64_t>(p.n_in)));
    obj.set("n_out", json::Value::integer(static_cast<std::int64_t>(p.n_out)));
    obj.set("n_ff", json::Value::integer(static_cast<std::int64_t>(p.n_ff)));
    obj.set("chunk_size", json::Value::integer(static_cast<std::int64_t>(p.chunk_size)));
    obj.set("chunk_count", json::Value::integer(static_cast<std::int64_t>(p.chunk_count)));
    obj.set("per_head", json::Value::boolean(p.per_head));
    obj.set("weight_name", json::Value::string(p.weight_name));
    obj.set("weight_type", json::Value::string(p.weight_type));
    json::Value sections = json::Value::array();
    for (std::int32_t s : p.rope_sections) sections.push(json::Value::integer(s));
    obj.set("rope_sections", std::move(sections));
    obj.set("phase", json::Value::string(ir::to_string(p.phase)));
    return obj;
}

json::Value op_to_json(const ir::Op& op) {
    json::Value obj = json::Value::object();
    obj.set("id", json::Value::string(op.id));
    obj.set("kind", json::Value::string(ir::to_string(op.kind)));
    auto refs = [](const std::vector<ir::TensorRef>& list) {
        json::Value arr = json::Value::array();
        for (const ir::TensorRef& ref : list) arr.push(ref_to_json(ref));
        return arr;
    };
    obj.set("inputs", refs(op.inputs));
    obj.set("outputs", refs(op.outputs));
    obj.set("states", refs(op.states));
    obj.set("params", params_to_json(op.params));
    return obj;
}

// ---------------------------------------------------------------------------
// JSON 读取辅助（反序列化；任何缺失/类型错都记 Corrupted）
// ---------------------------------------------------------------------------

struct ReadCtx {
    std::string error;

    bool fail(const std::string& msg) {
        if (error.empty()) error = msg;
        return false;
    }
};

bool expect_object(const json::Value& v, const char* what, ReadCtx* ctx) {
    if (!v.isObject()) return ctx->fail(std::string(what) + " 应为 object");
    return true;
}

bool get_field(const json::Value& obj, const char* key, const json::Value** out, ReadCtx* ctx) {
    const json::Value* v = obj.find(key);
    if (v == nullptr) return ctx->fail(std::string("缺字段 ") + key);
    *out = v;
    return true;
}

bool read_string(const json::Value& obj, const char* key, std::string* out, ReadCtx* ctx) {
    const json::Value* v = nullptr;
    if (!get_field(obj, key, &v, ctx)) return false;
    if (!v->isString()) return ctx->fail(std::string("字段 ") + key + " 应为 string");
    *out = v->stringValue;
    return true;
}

bool read_int64(const json::Value& obj, const char* key, std::int64_t* out, ReadCtx* ctx) {
    const json::Value* v = nullptr;
    if (!get_field(obj, key, &v, ctx)) return false;
    if (!v->isNumber() || !v->isInteger) {
        return ctx->fail(std::string("字段 ") + key + " 应为整数");
    }
    *out = v->intValue;
    return true;
}

bool read_uint64(const json::Value& obj, const char* key, std::uint64_t* out, ReadCtx* ctx) {
    std::int64_t v = 0;
    if (!read_int64(obj, key, &v, ctx)) return false;
    if (v < 0) return ctx->fail(std::string("字段 ") + key + " 不能为负");
    *out = static_cast<std::uint64_t>(v);
    return true;
}

bool read_double(const json::Value& obj, const char* key, double* out, ReadCtx* ctx) {
    const json::Value* v = nullptr;
    if (!get_field(obj, key, &v, ctx)) return false;
    if (!v->isNumber()) return ctx->fail(std::string("字段 ") + key + " 应为 number");
    *out = v->isInteger ? static_cast<double>(v->intValue) : v->numberValue;
    return true;
}

bool read_bool(const json::Value& obj, const char* key, bool* out, ReadCtx* ctx) {
    const json::Value* v = nullptr;
    if (!get_field(obj, key, &v, ctx)) return false;
    if (!v->isBool()) return ctx->fail(std::string("字段 ") + key + " 应为 bool");
    *out = v->boolValue;
    return true;
}

bool read_shape(const json::Value& obj, const char* key, std::vector<std::int64_t>* out,
                ReadCtx* ctx) {
    const json::Value* v = nullptr;
    if (!get_field(obj, key, &v, ctx)) return false;
    if (!v->isArray()) return ctx->fail(std::string("字段 ") + key + " 应为 array");
    out->clear();
    for (const json::Value& e : v->arrayValue) {
        if (!e.isNumber() || !e.isInteger) {
            return ctx->fail(std::string("字段 ") + key + " 的元素应为整数");
        }
        if (e.intValue < 0) {
            return ctx->fail(std::string("字段 ") + key + " 的元素不能为负");
        }
        out->push_back(e.intValue);
    }
    return true;
}

bool read_ref(const json::Value& v, ir::TensorRef* out, ReadCtx* ctx) {
    if (!expect_object(v, "TensorRef", ctx)) return false;
    if (!read_string(v, "name", &out->name, ctx)) return false;
    if (out->name.empty()) return ctx->fail("TensorRef.name 不能为空");
    std::string role;
    if (!read_string(v, "role", &role, ctx)) return false;
    if (!role_from_name(role, &out->role)) return ctx->fail("TensorRef.role 非法: " + role);
    std::string dtype;
    if (!read_string(v, "dtype", &dtype, ctx)) return false;
    if (!dtype_from_name(dtype, &out->dtype)) return ctx->fail("TensorRef.dtype 非法: " + dtype);
    if (!read_shape(v, "shape", &out->shape, ctx)) return false;
    std::int64_t slot = 0;
    if (!read_int64(v, "buffer_slot", &slot, ctx)) return false;
    if (slot < -1 || slot > 0x7FFFFFFF) return ctx->fail("TensorRef.buffer_slot 越界");
    out->buffer_slot = static_cast<int>(slot);
    return true;
}

bool read_ref_array(const json::Value& obj, const char* key, std::vector<ir::TensorRef>* out,
                    ReadCtx* ctx) {
    const json::Value* v = nullptr;
    if (!get_field(obj, key, &v, ctx)) return false;
    if (!v->isArray()) return ctx->fail(std::string("字段 ") + key + " 应为 array");
    out->clear();
    for (const json::Value& e : v->arrayValue) {
        ir::TensorRef ref;
        if (!read_ref(e, &ref, ctx)) return false;
        out->push_back(std::move(ref));
    }
    return true;
}

bool read_params(const json::Value& v, ir::Params* out, ReadCtx* ctx) {
    if (!expect_object(v, "params", ctx)) return false;
    double eps = 0.0;
    double scale = 0.0;
    if (!read_double(v, "eps", &eps, ctx)) return false;
    if (!read_double(v, "scale", &scale, ctx)) return false;
    if (!read_double(v, "freq_base", &out->freq_base, ctx)) return false;
    out->eps = static_cast<float>(eps);
    out->scale = static_cast<float>(scale);
    struct U32Field {
        const char* key;
        std::uint32_t* dst;
    };
    const U32Field u32_fields[] = {
        {"n_heads", &out->n_heads},       {"n_kv_heads", &out->n_kv_heads},
        {"head_dim", &out->head_dim},     {"n_dims_rot", &out->n_dims_rot},
        {"n_in", &out->n_in},             {"n_out", &out->n_out},
        {"n_ff", &out->n_ff},             {"chunk_size", &out->chunk_size},
        {"chunk_count", &out->chunk_count},
    };
    for (const U32Field& f : u32_fields) {
        std::uint64_t value = 0;
        if (!read_uint64(v, f.key, &value, ctx)) return false;
        if (value > 0xFFFFFFFFull) return ctx->fail(std::string("字段 ") + f.key + " 越界");
        *f.dst = static_cast<std::uint32_t>(value);
    }
    if (!read_bool(v, "per_head", &out->per_head, ctx)) return false;
    if (!read_string(v, "weight_name", &out->weight_name, ctx)) return false;
    if (!read_string(v, "weight_type", &out->weight_type, ctx)) return false;
    std::vector<std::int64_t> sections;
    if (!read_shape(v, "rope_sections", &sections, ctx)) return false;
    out->rope_sections.clear();
    for (std::int64_t s : sections) {
        if (s < -2147483648LL || s > 2147483647LL) return ctx->fail("rope_sections 元素越界");
        out->rope_sections.push_back(static_cast<std::int32_t>(s));
    }
    std::string phase;
    if (!read_string(v, "phase", &phase, ctx)) return false;
    if (!phase_from_name(phase, &out->phase)) return ctx->fail("params.phase 非法: " + phase);
    return true;
}

bool read_op(const json::Value& v, ir::Op* out, ReadCtx* ctx) {
    if (!expect_object(v, "op", ctx)) return false;
    if (!read_string(v, "id", &out->id, ctx)) return false;
    if (out->id.empty()) return ctx->fail("op.id 不能为空");
    std::string kind;
    if (!read_string(v, "kind", &kind, ctx)) return false;
    if (!opkind_from_name(kind, &out->kind)) return ctx->fail("op.kind 非法: " + kind);
    if (!read_ref_array(v, "inputs", &out->inputs, ctx)) return false;
    if (!read_ref_array(v, "outputs", &out->outputs, ctx)) return false;
    if (!read_ref_array(v, "states", &out->states, ctx)) return false;
    const json::Value* params = nullptr;
    if (!get_field(v, "params", &params, ctx)) return false;
    if (!read_params(*params, &out->params, ctx)) return false;
    return true;
}

bool read_buffer(const json::Value& v, BufferEntry* out, ReadCtx* ctx) {
    if (!expect_object(v, "buffer", ctx)) return false;
    if (!read_string(v, "name", &out->name, ctx)) return false;
    if (out->name.empty()) return ctx->fail("buffer.name 不能为空");
    if (!read_string(v, "role", &out->role, ctx)) return false;
    if (out->role != "Scratch" && out->role != "State") {
        return ctx->fail("buffer.role 非法: " + out->role);
    }
    if (!read_string(v, "dtype", &out->dtype, ctx)) return false;
    ir::Dtype dtype;
    if (!dtype_from_name(out->dtype, &dtype)) return ctx->fail("buffer.dtype 非法: " + out->dtype);
    if (!read_shape(v, "shape", &out->shape, ctx)) return false;
    if (!read_uint64(v, "bytes", &out->bytes, ctx)) return false;
    if (!read_uint64(v, "slot_bytes", &out->slotBytes, ctx)) return false;
    if (!read_uint64(v, "offset", &out->offset, ctx)) return false;
    std::int64_t slot = 0;
    if (!read_int64(v, "slot", &slot, ctx)) return false;
    if (slot < -1 || slot > 0x7FFFFFFF) return ctx->fail("buffer.slot 越界");
    out->slot = static_cast<std::int32_t>(slot);
    if (!read_bool(v, "guard", &out->guard, ctx)) return false;
    const json::Value* members = nullptr;
    if (!get_field(v, "members", &members, ctx)) return false;
    if (!members->isArray()) return ctx->fail("buffer.members 应为 array");
    out->members.clear();
    for (const json::Value& m : members->arrayValue) {
        if (!m.isString()) return ctx->fail("buffer.members 元素应为 string");
        out->members.push_back(m.stringValue);
    }
    return true;
}

bool read_kernel(const json::Value& v, KernelEntry* out, ReadCtx* ctx) {
    if (!expect_object(v, "kernel", ctx)) return false;
    if (!read_string(v, "op_id", &out->opId, ctx)) return false;
    if (out->opId.empty()) return ctx->fail("kernel.op_id 不能为空");
    if (!read_string(v, "kernel_name", &out->kernelName, ctx)) return false;
    if (out->kernelName.empty()) return ctx->fail("kernel.kernel_name 不能为空");
    const json::Value* source = nullptr;
    if (!get_field(v, "source_hash", &source, ctx)) return false;
    if (source->isNull()) {
        out->sourceHash.clear();
    } else if (source->isString() && is_lower_hex64(source->stringValue)) {
        out->sourceHash = source->stringValue;
    } else {
        return ctx->fail("kernel.source_hash 应为 null 或 64 位小写 hex");
    }
    const json::Value* fallbacks = nullptr;
    if (!get_field(v, "fallbacks", &fallbacks, ctx)) return false;
    if (!fallbacks->isArray()) return ctx->fail("kernel.fallbacks 应为 array");
    out->fallbacks.clear();
    for (const json::Value& f : fallbacks->arrayValue) {
        if (!f.isString()) return ctx->fail("kernel.fallbacks 元素应为 string");
        out->fallbacks.push_back(f.stringValue);
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// make_document
// ---------------------------------------------------------------------------

PlanDocument make_document(const ir::Ir& ir, const planner::Plan& layout,
                           ir::Phase phase, const std::string& modelSha256,
                           bool hasEosId, std::int64_t eosId) {
    PlanDocument doc;
    doc.planVersion = kPlanVersion;
    doc.phase = ir::to_string(phase);
    doc.modelLabel = ir.model_label;
    doc.architecture = ir.architecture;
    doc.modelSha256 = modelSha256;
    doc.hasEosId = hasEosId;
    doc.eosId = hasEosId ? eosId : -1;
    doc.alignment = layout.alignment;
    doc.reuse = layout.reuse;
    doc.slotCount = static_cast<std::int32_t>(layout.slot_count);
    doc.scratchBytes = layout.scratch_bytes;
    doc.stateBytes = layout.state_bytes;

    std::unordered_map<std::string, int> scratch_slot;
    scratch_slot.reserve(layout.scratch.size() * 2 + 1);
    for (const planner::ScratchAlloc& a : layout.scratch) {
        scratch_slot[a.tensor] = a.slot;
    }

    doc.ops = ir.ops;
    for (ir::Op& op : doc.ops) {
        auto fill = [&scratch_slot](std::vector<ir::TensorRef>& refs) {
            for (ir::TensorRef& ref : refs) {
                const auto it = scratch_slot.find(ref.name);
                ref.buffer_slot = it == scratch_slot.end() ? -1 : it->second;
            }
        };
        fill(op.inputs);
        fill(op.outputs);
        fill(op.states);
    }

    // buffers：Scratch 槽位（按 index 升序）在前，State（KV）在后。
    doc.buffers.reserve(layout.slots.size() + layout.states.size());
    for (const planner::Slot& slot : layout.slots) {
        BufferEntry entry;
        entry.name = "scratch." + std::to_string(slot.index);
        entry.role = "Scratch";
        entry.dtype = "F32";
        entry.shape = {static_cast<std::int64_t>(slot.bytes / 4)};
        entry.bytes = slot.bytes;
        entry.slotBytes = slot.bytes;
        entry.offset = slot.offset;
        entry.slot = static_cast<std::int32_t>(slot.index);
        entry.guard = true;
        entry.members = slot.tensors;
        doc.buffers.push_back(std::move(entry));
    }
    for (const planner::StateAlloc& state : layout.states) {
        BufferEntry entry;
        entry.name = state.tensor;
        entry.role = "State";
        entry.dtype = dtype_to_string(state.dtype);
        entry.shape = state.shape;
        entry.bytes = state.bytes;
        entry.slotBytes = state.slot_bytes;
        entry.offset = state.offset;
        entry.slot = -1;
        entry.guard = false;
        doc.buffers.push_back(std::move(entry));
    }

    // kernels：每个用量化权重 / 投影的 op 一项（见 plan.hpp 注释）。
    for (const ir::Op& op : doc.ops) {
        KernelEntry entry;
        if (select_kernel(op, &entry.kernelName, &entry.fallbacks)) {
            entry.opId = op.id;
            entry.sourceHash.clear();
            doc.kernels.push_back(std::move(entry));
        }
    }
    return doc;
}

// ---------------------------------------------------------------------------
// serialize
// ---------------------------------------------------------------------------

Status serialize(const PlanDocument& doc, std::string* outBytes) {
    if (outBytes == nullptr) {
        return make_status(Code::InvalidArgument, "outBytes", "输出指针为空");
    }
    if (doc.planVersion != kPlanVersion) {
        return make_status(Code::InvalidArgument, "plan_version", "只支持 plan_version=1");
    }
    if (doc.phase != "prefill" && doc.phase != "decode") {
        return make_status(Code::InvalidArgument, "phase", "phase 必须是 prefill 或 decode");
    }
    if (!is_lower_hex64(doc.modelSha256)) {
        return make_status(Code::InvalidArgument, "model_sha256", "model_sha256 必须是 64 位小写 hex");
    }
    if (doc.alignment == 0) {
        return make_status(Code::InvalidArgument, "alignment", "alignment 必须非 0");
    }
    if (doc.ops.empty()) {
        return make_status(Code::InvalidArgument, "ops", "ops 不能为空");
    }
    if (doc.slotCount < 0) {
        return make_status(Code::InvalidArgument, "slot_count", "slot_count 不能为负");
    }
    if (doc.hasEosId && doc.eosId < 0) {
        return make_status(Code::InvalidArgument, "tokenizer.eos_id", "eos_id 不能为负");
    }

    json::Value root = json::Value::object();
    root.set("plan_version", json::Value::integer(doc.planVersion));
    root.set("phase", json::Value::string(doc.phase));
    root.set("model_label", json::Value::string(doc.modelLabel));
    root.set("architecture", json::Value::string(doc.architecture));
    root.set("model_sha256", json::Value::string(doc.modelSha256));

    json::Value tokenizer = json::Value::object();
    if (doc.hasEosId) {
        tokenizer.set("eos_id", json::Value::integer(doc.eosId));
    } else {
        tokenizer.set("eos_id", json::Value::null());
    }
    root.set("tokenizer", std::move(tokenizer));

    json::Value layout = json::Value::object();
    layout.set("alignment", json::Value::integer(static_cast<std::int64_t>(doc.alignment)));
    layout.set("reuse", json::Value::boolean(doc.reuse));
    layout.set("slot_count", json::Value::integer(doc.slotCount));
    layout.set("scratch_bytes", json::Value::integer(static_cast<std::int64_t>(doc.scratchBytes)));
    layout.set("state_bytes", json::Value::integer(static_cast<std::int64_t>(doc.stateBytes)));
    root.set("layout", std::move(layout));

    json::Value ops = json::Value::array();
    for (const ir::Op& op : doc.ops) ops.push(op_to_json(op));
    root.set("ops", std::move(ops));

    json::Value buffers = json::Value::array();
    for (const BufferEntry& b : doc.buffers) {
        json::Value obj = json::Value::object();
        obj.set("name", json::Value::string(b.name));
        obj.set("role", json::Value::string(b.role));
        obj.set("dtype", json::Value::string(b.dtype));
        json::Value shape = json::Value::array();
        for (std::int64_t d : b.shape) shape.push(json::Value::integer(d));
        obj.set("shape", std::move(shape));
        obj.set("bytes", json::Value::integer(static_cast<std::int64_t>(b.bytes)));
        obj.set("slot_bytes", json::Value::integer(static_cast<std::int64_t>(b.slotBytes)));
        obj.set("offset", json::Value::integer(static_cast<std::int64_t>(b.offset)));
        obj.set("slot", json::Value::integer(b.slot));
        obj.set("guard", json::Value::boolean(b.guard));
        json::Value members = json::Value::array();
        for (const std::string& m : b.members) members.push(json::Value::string(m));
        obj.set("members", std::move(members));
        buffers.push(std::move(obj));
    }
    root.set("buffers", std::move(buffers));

    json::Value kernels = json::Value::array();
    for (const KernelEntry& k : doc.kernels) {
        json::Value obj = json::Value::object();
        obj.set("op_id", json::Value::string(k.opId));
        obj.set("kernel_name", json::Value::string(k.kernelName));
        if (k.sourceHash.empty()) {
            obj.set("source_hash", json::Value::null());
        } else {
            obj.set("source_hash", json::Value::string(k.sourceHash));
        }
        json::Value fallbacks = json::Value::array();
        for (const std::string& f : k.fallbacks) fallbacks.push(json::Value::string(f));
        obj.set("fallbacks", std::move(fallbacks));
        kernels.push(std::move(obj));
    }
    root.set("kernels", std::move(kernels));

    const std::string payload = json::serialize(root, true);
    const std::string payload_sha = sha256_hex(payload);

    std::string header(kHeaderBytes, '\0');
    std::memcpy(&header[kOffMagic], kMagic, sizeof(kMagic));
    put_u32_le(&header[kOffVersion], kPlanVersion);
    put_u32_le(&header[kOffHeaderLen], kHeaderBytes);
    std::memcpy(&header[kOffPayloadSha], payload_sha.data(), 64);
    std::memcpy(&header[kOffModelSha], doc.modelSha256.data(), 64);
    // plan_sha256 字段此刻为全 0（[144..208)），作为哈希输入。
    const std::string plan_sha = sha256_hex(header + payload);
    std::memcpy(&header[kOffPlanSha], plan_sha.data(), 64);

    *outBytes = header + payload;
    return Status{};
}

// ---------------------------------------------------------------------------
// deserialize
// ---------------------------------------------------------------------------

Status deserialize(std::string_view bytes, PlanDocument* out,
                   const std::string& expectedModelSha256) {
    if (out == nullptr) {
        return make_status(Code::InvalidArgument, "out", "输出指针为空");
    }
    *out = PlanDocument{};

    // 1) magic
    if (bytes.size() < 8 || std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) != 0) {
        return make_status(Code::BadMagic, "magic", "Plan magic 不是 APPLPLAN");
    }
    // 2) version
    if (bytes.size() < kHeaderBytes) {
        return make_status(Code::Corrupted, "header", "Plan 文件头被截断（不足 256 字节）");
    }
    const std::uint32_t version = get_u32_le(bytes.data() + kOffVersion);
    if (version != kPlanVersion) {
        return make_status(Code::UnknownVersion, "version",
                           "未知的 Plan 版本 " + std::to_string(version));
    }
    const std::uint32_t header_len = get_u32_le(bytes.data() + kOffHeaderLen);
    if (header_len != kHeaderBytes) {
        return make_status(Code::Corrupted, "header_len",
                           "header_len 应为 256，实为 " + std::to_string(header_len));
    }

    const std::string payload_sha(bytes.data() + kOffPayloadSha, 64);
    const std::string model_sha(bytes.data() + kOffModelSha, 64);
    const std::string plan_sha(bytes.data() + kOffPlanSha, 64);
    if (!is_lower_hex64(payload_sha) || !is_lower_hex64(model_sha) || !is_lower_hex64(plan_sha)) {
        return make_status(Code::Corrupted, "header", "文件头 hex 字段不是 64 位小写 hex");
    }

    const std::string_view payload = bytes.substr(kHeaderBytes);

    // 3) payload_sha256
    if (sha256_hex(payload) != payload_sha) {
        return make_status(Code::Corrupted, "payload_sha256", "payload 的 SHA-256 不匹配");
    }
    // 4) plan_sha256：header 的 plan_sha256 字段置零后 || payload
    std::string header_zeroed(bytes.substr(0, kHeaderBytes));
    std::memset(&header_zeroed[kOffPlanSha], 0, 64);
    if (sha256_hex(header_zeroed + std::string(payload)) != plan_sha) {
        return make_status(Code::Corrupted, "plan_sha256", "整文件的 SHA-256 不匹配");
    }
    // 5) model_sha256（对期望值）
    if (!expectedModelSha256.empty() && model_sha != expectedModelSha256) {
        return make_status(Code::ModelMismatch, "model_sha256",
                           "Plan 的 model_sha256 与当前模型不匹配");
    }

    // JSON payload
    json::Value root;
    const json::ParseStatus parsed = json::parse(payload, &root);
    if (!parsed.ok) {
        return make_status(Code::Corrupted, "payload",
                           "payload JSON 解析失败: " + parsed.message);
    }
    ReadCtx ctx;
    auto corrupt = [&ctx](const std::string& fallback) {
        return make_status(Code::Corrupted, "payload", ctx.error.empty() ? fallback : ctx.error);
    };
    if (!expect_object(root, "payload", &ctx)) return corrupt("payload 应为 object");

    PlanDocument doc;
    std::int64_t plan_version = 0;
    if (!read_int64(root, "plan_version", &plan_version, &ctx)) return corrupt("");
    if (plan_version != kPlanVersion) {
        return make_status(Code::UnknownVersion, "plan_version",
                           "payload.plan_version 未知: " + std::to_string(plan_version));
    }
    if (!read_string(root, "phase", &doc.phase, &ctx)) return corrupt("");
    ir::Phase phase_enum;
    if (!phase_from_name(doc.phase, &phase_enum)) return corrupt("payload.phase 非法: " + doc.phase);
    if (!read_string(root, "model_label", &doc.modelLabel, &ctx)) return corrupt("");
    if (!read_string(root, "architecture", &doc.architecture, &ctx)) return corrupt("");
    if (!read_string(root, "model_sha256", &doc.modelSha256, &ctx)) return corrupt("");
    if (doc.modelSha256 != model_sha) {
        return corrupt("payload.model_sha256 与文件头不一致");
    }

    const json::Value* tokenizer = nullptr;
    if (!get_field(root, "tokenizer", &tokenizer, &ctx)) return corrupt("");
    if (!expect_object(*tokenizer, "tokenizer", &ctx)) return corrupt("");
    {
        const json::Value* eos = nullptr;
        if (!get_field(*tokenizer, "eos_id", &eos, &ctx)) return corrupt("");
        if (eos->isNull()) {
            doc.hasEosId = false;
            doc.eosId = -1;
        } else if (eos->isNumber() && eos->isInteger) {
            if (eos->intValue < 0) return corrupt("tokenizer.eos_id 不能为负");
            doc.hasEosId = true;
            doc.eosId = eos->intValue;
        } else {
            return corrupt("tokenizer.eos_id 应为 null 或整数");
        }
    }

    const json::Value* layout = nullptr;
    if (!get_field(root, "layout", &layout, &ctx)) return corrupt("");
    if (!expect_object(*layout, "layout", &ctx)) return corrupt("");
    {
        if (!read_uint64(*layout, "alignment", &doc.alignment, &ctx)) return corrupt("");
        if (!read_bool(*layout, "reuse", &doc.reuse, &ctx)) return corrupt("");
        std::uint64_t slot_count = 0;
        if (!read_uint64(*layout, "slot_count", &slot_count, &ctx)) return corrupt("");
        // N1：分配 slot_seen 前先做上界检查，防恶意/损坏 Plan 触发大分配。
        if (slot_count > kMaxSlots) return corrupt("layout.slot_count 超出上界");
        doc.slotCount = static_cast<std::int32_t>(slot_count);
        if (!read_uint64(*layout, "scratch_bytes", &doc.scratchBytes, &ctx)) return corrupt("");
        if (!read_uint64(*layout, "state_bytes", &doc.stateBytes, &ctx)) return corrupt("");
    }

    const json::Value* ops = nullptr;
    if (!get_field(root, "ops", &ops, &ctx)) return corrupt("");
    if (!ops->isArray()) return corrupt("ops 应为 array");
    if (ops->arrayValue.empty()) return corrupt("ops 不能为空");
    doc.ops.reserve(ops->arrayValue.size());
    for (const json::Value& v : ops->arrayValue) {
        ir::Op op;
        if (!read_op(v, &op, &ctx)) return corrupt("");
        doc.ops.push_back(std::move(op));
    }

    const json::Value* buffers = nullptr;
    if (!get_field(root, "buffers", &buffers, &ctx)) return corrupt("");
    if (!buffers->isArray()) return corrupt("buffers 应为 array");
    doc.buffers.reserve(buffers->arrayValue.size());
    for (const json::Value& v : buffers->arrayValue) {
        BufferEntry b;
        if (!read_buffer(v, &b, &ctx)) return corrupt("");
        doc.buffers.push_back(std::move(b));
    }

    const json::Value* kernels = nullptr;
    if (!get_field(root, "kernels", &kernels, &ctx)) return corrupt("");
    if (!kernels->isArray()) return corrupt("kernels 应为 array");
    doc.kernels.reserve(kernels->arrayValue.size());
    for (const json::Value& v : kernels->arrayValue) {
        KernelEntry k;
        if (!read_kernel(v, &k, &ctx)) return corrupt("");
        doc.kernels.push_back(std::move(k));
    }

    // ---- 独立自洽校验 ----
    if (doc.alignment == 0) return corrupt("layout.alignment 不能为 0");

    std::unordered_set<std::string> op_ids;
    op_ids.reserve(doc.ops.size() * 2 + 1);
    for (const ir::Op& op : doc.ops) {
        if (!op_ids.insert(op.id).second) return corrupt("op id 重复: " + op.id);
    }

    std::uint64_t scratch_sum = 0;
    std::uint64_t state_sum = 0;
    int scratch_count = 0;
    std::vector<bool> slot_seen(static_cast<std::size_t>(doc.slotCount), false);
    for (const BufferEntry& b : doc.buffers) {
        if (b.offset % doc.alignment != 0) {
            return corrupt("buffer " + b.name + " 的 offset 未按 alignment 对齐");
        }
        if (b.role == "Scratch") {
            ++scratch_count;
            if (b.slot < 0 || b.slot >= doc.slotCount) {
                return corrupt("Scratch buffer " + b.name + " 的 slot 越界");
            }
            if (slot_seen[static_cast<std::size_t>(b.slot)]) {
                return corrupt("Scratch slot 重复: " + b.name);
            }
            slot_seen[static_cast<std::size_t>(b.slot)] = true;
            scratch_sum += b.slotBytes;
        } else {
            if (b.slot != -1) return corrupt("State buffer " + b.name + " 的 slot 应为 -1");
            state_sum += b.slotBytes;
        }
    }
    if (scratch_count != doc.slotCount) {
        return corrupt("Scratch buffer 数与 layout.slot_count 不一致");
    }
    if (scratch_sum != doc.scratchBytes) {
        return corrupt("Scratch slot_bytes 之和与 layout.scratch_bytes 不一致");
    }
    if (state_sum != doc.stateBytes) {
        return corrupt("State slot_bytes 之和与 layout.state_bytes 不一致");
    }

    for (const ir::Op& op : doc.ops) {
        auto check_refs = [&](const std::vector<ir::TensorRef>& refs) -> bool {
            for (const ir::TensorRef& ref : refs) {
                if (ref.role == ir::Role::Scratch) {
                    if (ref.buffer_slot < 0 || ref.buffer_slot >= doc.slotCount) {
                        ctx.fail("op " + op.id + " 的 Scratch 张量 " + ref.name +
                                 " 的 buffer_slot 越界");
                        return false;
                    }
                } else if (ref.buffer_slot != -1) {
                    ctx.fail("op " + op.id + " 的非 Scratch 张量 " + ref.name +
                             " 的 buffer_slot 应为 -1");
                    return false;
                }
            }
            return true;
        };
        if (!check_refs(op.inputs) || !check_refs(op.outputs) || !check_refs(op.states)) {
            return corrupt("");
        }
    }

    for (const ir::Op& op : doc.ops) {
        std::string op_err;
        if (!validate_op_semantics(op, &op_err)) {
            return corrupt("op " + op.id + " 语义非法: " + op_err);
        }
    }

    // N-1：Scratch 槽 members 的并集必须恰好等于各 op 的 Scratch 输出张量集合。
    {
        std::unordered_set<std::string> scratch_outputs;
        for (const ir::Op& op : doc.ops) {
            for (const ir::TensorRef& ref : op.outputs) {
                if (ref.role == ir::Role::Scratch) scratch_outputs.insert(ref.name);
            }
        }
        std::unordered_set<std::string> seen_members;
        for (const BufferEntry& b : doc.buffers) {
            if (b.role != "Scratch") continue;
            if (b.members.empty()) return corrupt("Scratch buffer " + b.name + " 的 members 为空");
            for (const std::string& m : b.members) {
                if (scratch_outputs.count(m) == 0) {
                    return corrupt("Scratch buffer " + b.name + " 的成员不是 Scratch 输出: " + m);
                }
                if (!seen_members.insert(m).second) {
                    return corrupt("Scratch 张量在 members 中重复: " + m);
                }
            }
        }
        if (seen_members.size() != scratch_outputs.size()) {
            return corrupt("Scratch members 未覆盖全部 Scratch 输出张量");
        }
    }

    for (const KernelEntry& k : doc.kernels) {
        if (op_ids.count(k.opId) == 0) {
            return corrupt("kernel 引用了不存在的 op_id: " + k.opId);
        }
    }

    *out = std::move(doc);
    return Status{};
}

// ---------------------------------------------------------------------------
// load_file / plan_key / publish
// ---------------------------------------------------------------------------

Status load_file(const std::string& path, PlanDocument* out,
                 const std::string& expectedModelSha256) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return make_status(Code::IoError, path, "无法打开 Plan 文件: " + path);
    }
    const std::string bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    if (in.bad()) {
        return make_status(Code::IoError, path, "读取 Plan 文件失败: " + path);
    }
    Status s = deserialize(bytes, out, expectedModelSha256);
    if (!s.ok()) s.object = path + ":" + s.object;
    return s;
}

std::string plan_key(const std::string& modelSha256, const std::string& deviceKey,
                     const std::string& phase, const std::string& sizeBucket) {
    if (!is_lower_hex64(modelSha256)) return {};
    if (phase != "prefill" && phase != "decode") return {};
    const std::string input = modelSha256 + deviceKey + "q4_1" + phase + sizeBucket;
    return sha256_hex(input);
}

PublishResult publish_atomic(const std::string& dir, const std::string& fileName,
                             const std::string& bytes,
                             const std::string& expectedModelSha256) {
    PublishResult res;
    std::error_code ec;
    const fs::path dir_path(dir);
    const fs::path target = dir_path / fileName;
    res.targetPath = target.string();

    // 目标已存在且校验通过 → 跳过（先到先得）。
    if (fs::exists(target, ec) && !ec) {
        PlanDocument existing;
        if (load_file(res.targetPath, &existing, expectedModelSha256).ok()) {
            res.code = Code::Ok;
            res.wrote = false;
            return res;
        }
    }

    if (!fs::is_directory(dir_path, ec)) {
        res.code = Code::IoError;
        res.message = "Plan 目录不存在或不是目录: " + dir;
        return res;
    }

    const std::string tmp = res.targetPath + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        res.code = Code::IoError;
        res.message = "创建临时文件失败: " + std::string(std::strerror(errno));
        return res;
    }
    const char* cursor = bytes.data();
    std::size_t remaining = bytes.size();
    while (remaining > 0) {
        const ssize_t n = ::write(fd, cursor, remaining);
        if (n < 0) {
            if (errno == EINTR) continue;
            const std::string err = std::strerror(errno);
            ::close(fd);
            ::unlink(tmp.c_str());
            res.code = Code::IoError;
            res.message = "写临时文件失败: " + err;
            return res;
        }
        cursor += n;
        remaining -= static_cast<std::size_t>(n);
    }
    if (::fsync(fd) != 0) {
        const std::string err = std::strerror(errno);
        ::close(fd);
        ::unlink(tmp.c_str());
        res.code = Code::IoError;
        res.message = "fsync 临时文件失败: " + err;
        return res;
    }
    if (::close(fd) != 0) {
        const std::string err = std::strerror(errno);
        ::unlink(tmp.c_str());
        res.code = Code::IoError;
        res.message = "关闭临时文件失败: " + err;
        return res;
    }
    if (::rename(tmp.c_str(), res.targetPath.c_str()) != 0) {
        const std::string err = std::strerror(errno);
        ::unlink(tmp.c_str());
        // 竞态：目标可能已被另一进程发布且有效 → 先到先得成功返回。
        PlanDocument existing;
        if (load_file(res.targetPath, &existing, expectedModelSha256).ok()) {
            res.code = Code::Ok;
            res.wrote = false;
            return res;
        }
        res.code = Code::IoError;
        res.message = "rename 发布 Plan 失败: " + err;
        return res;
    }
    // N-3：rename 后 fsync 父目录，让目录项落盘（平台不支持目录 fsync 时忽略）。
    const int dir_fd = ::open(dir.c_str(), O_RDONLY);
    if (dir_fd >= 0) {
        (void)::fsync(dir_fd);
        ::close(dir_fd);
    }
    res.code = Code::Ok;
    res.wrote = true;
    return res;
}

std::size_t cleanup_stale_temps(const std::string& dir) {
    std::error_code ec;
    const fs::path dir_path(dir);
    if (!fs::is_directory(dir_path, ec)) return 0;

    const long self_pid = static_cast<long>(::getpid());
    const auto now = fs::file_time_type::clock::now();
    std::vector<fs::path> victims;
    fs::directory_iterator it(dir_path, ec);
    const fs::directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        const std::string marker = ".plan.tmp.";
        const std::size_t pos = name.rfind(marker);
        if (pos == std::string::npos) continue;
        const std::string suffix = name.substr(pos + marker.size());
        if (suffix.empty()) continue;
        bool digits = true;
        for (char c : suffix) {
            if (c < '0' || c > '9') {
                digits = false;
                break;
            }
        }
        if (!digits) continue;
        std::error_code file_ec;
        if (!it->is_regular_file(file_ec) || file_ec) continue;
        // N-2：其它进程的 tmp 只在超过年龄阈值时才删，避免误删并发写者的临时文件。
        long pid = -1;
        try {
            pid = std::stol(suffix);
        } catch (...) {
            pid = -1;
        }
        if (pid != self_pid) {
            std::error_code t_ec;
            const auto mtime = fs::last_write_time(it->path(), t_ec);
            if (t_ec) continue;
            const auto age =
                std::chrono::duration_cast<std::chrono::seconds>(now - mtime).count();
            if (age < kStaleTempAgeSeconds) continue;
        }
        victims.push_back(it->path());
    }
    std::size_t removed = 0;
    for (const fs::path& path : victims) {
        std::error_code rm_ec;
        if (fs::remove(path, rm_ec) && !rm_ec) ++removed;
    }
    return removed;
}

}  // namespace plan
}  // namespace compiler
