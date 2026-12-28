// engine/qwen4exp_plan.cpp —— G01.layerplan 实现（纯 C++20，只用标准库）。
//
// 设计依据：docs/engine/design/G-engine.md v2 §1.2 / §2 / §7.2 G01 行 / §10.1-⑩。
// 逐槽位张量表与 `gguf/spec.py` 的 qwen4exp 槽位表（_GLOBAL_TENSORS /
// _LAYER_SLOTS / _PLE_EXTRA / _MOE_SLOTS，D04 已对真模型跑通 882 张量）
// 一一对应；dims 全部由 kv + `qwen4exp` 段现算（不写死数字），期望值见
// G-engine.md §2 的语义表：
//   n_embd=2048、hc=4、hc_lr=256 → hc_dim=8192、hc_fused=260；
//   n_embd_q = 2×n_head×head_dim = 8192（wq 按头交错 [q|gate]）；
//   n_embd_k = n_head_kv×head_dim = 512；n_embd_v = n_head_kv×value_length = 512；
//   attn_out_dim = n_head×head_dim = 4096；
//   key_dim = ssm_state×ssm_group = 2048；value_dim = ssm_inner = 4096；
//   conv_dim = 2×key_dim + value_dim = 8192；qkv_gate = conv_dim + value_dim = 12288；
//   ssm_beta_alpha = [n_embd, 2×ssm_dt_rank] = [2048, 64]；
//   indexer q = [n_embd, idx_head×idx_key] = [2048, 512]、k = [2048, 128]。
// 依据出处：qwen4exp.cpp:207-260 / 224 / 229-238 / 241-246；spec.py 槽位表；
// G-engine.md §2.2 表（实测 882 张量）。
#include "qwen4exp_plan.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

#include <CommonCrypto/CommonDigest.h>

namespace engine {
namespace {

// ---------------------------------------------------------------------------
// 最小 JSON 读取（标准库，只覆盖 spec.json 用到的子集；严格拒收语法错误）
// ---------------------------------------------------------------------------

struct JsonValue {
    enum class Type : std::uint8_t { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    bool is_int = false;
    long long i = 0;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }

    const JsonValue* find(std::string_view key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : s_(text) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, 0, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "JSON 末尾有多余字符（偏移 " + std::to_string(pos_) + "）";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    std::size_t pos_ = 0;
    static constexpr int kMaxDepth = 64;

    void skip_ws() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "JSON 嵌套过深";
            return false;
        }
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "JSON 提前结束";
            return false;
        }
        char c = s_[pos_];
        if (c == '{') return parse_object(out, depth, err);
        if (c == '[') return parse_array(out, depth, err);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str, err);
        }
        if (c == 't') return parse_literal("true", err) ? (out.type = JsonValue::Type::Bool, out.b = true, true) : false;
        if (c == 'f') return parse_literal("false", err) ? (out.type = JsonValue::Type::Bool, out.b = false, true) : false;
        if (c == 'n') return parse_literal("null", err) ? (out.type = JsonValue::Type::Null, true) : false;
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
        err = std::string("JSON 非法字符 '") + c + "'（偏移 " + std::to_string(pos_) + "）";
        return false;
    }

    bool parse_literal(std::string_view lit, std::string& err) {
        if (s_.compare(pos_, lit.size(), lit) != 0) {
            err = "JSON 字面量非法（偏移 " + std::to_string(pos_) + "）";
            return false;
        }
        pos_ += lit.size();
        return true;
    }

    bool parse_object(JsonValue& out, int depth, std::string& err) {
        out.type = JsonValue::Type::Object;
        ++pos_;  // '{'
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') {
                err = "JSON 对象键必须是字符串（偏移 " + std::to_string(pos_) + "）";
                return false;
            }
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "JSON 对象缺 ':'（偏移 " + std::to_string(pos_) + "）";
                return false;
            }
            ++pos_;
            JsonValue value;
            if (!parse_value(value, depth + 1, err)) return false;
            out.obj.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "JSON 对象未闭合";
                return false;
            }
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            err = "JSON 对象分隔符非法（偏移 " + std::to_string(pos_) + "）";
            return false;
        }
    }

    bool parse_array(JsonValue& out, int depth, std::string& err) {
        out.type = JsonValue::Type::Array;
        ++pos_;  // '['
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonValue value;
            if (!parse_value(value, depth + 1, err)) return false;
            out.arr.push_back(std::move(value));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "JSON 数组未闭合";
                return false;
            }
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            err = "JSON 数组分隔符非法（偏移 " + std::to_string(pos_) + "）";
            return false;
        }
    }

    static void append_utf8(std::string& out, unsigned cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(unsigned& v, std::string& err) {
        if (pos_ + 4 > s_.size()) {
            err = "JSON \\u 转义不完整";
            return false;
        }
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s_[pos_ + static_cast<std::size_t>(k)];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<unsigned>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<unsigned>(c - 'A' + 10);
            } else {
                err = "JSON \\u 转义含非法十六进制字符";
                return false;
            }
        }
        pos_ += 4;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "JSON 字符串缺起始引号";
            return false;
        }
        ++pos_;
        while (true) {
            if (pos_ >= s_.size()) {
                err = "JSON 字符串未闭合";
                return false;
            }
            char c = s_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) {
                err = "JSON 字符串含未转义控制字符";
                return false;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) {
                err = "JSON 转义不完整";
                return false;
            }
            char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned cp = 0;
                    if (!parse_hex4(cp, err)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                            err = "JSON \\u 代理对不完整";
                            return false;
                        }
                        pos_ += 2;
                        unsigned lo = 0;
                        if (!parse_hex4(lo, err)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) {
                            err = "JSON \\u 低代理非法";
                            return false;
                        }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    err = std::string("JSON 非法转义 '\\") + e + "'";
                    return false;
            }
        }
    }

    bool parse_number(JsonValue& out, std::string& err) {
        std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        std::size_t digits_start = pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ == digits_start) {
            err = "JSON 数字非法（偏移 " + std::to_string(start) + "）";
            return false;
        }
        bool is_int = true;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_int = false;
            ++pos_;
            std::size_t frac_start = pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            if (pos_ == frac_start) {
                err = "JSON 数字小数部分非法（偏移 " + std::to_string(start) + "）";
                return false;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_int = false;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            std::size_t exp_start = pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            if (pos_ == exp_start) {
                err = "JSON 数字指数部分非法（偏移 " + std::to_string(start) + "）";
                return false;
            }
        }
        std::string tok = s_.substr(start, pos_ - start);
        out.type = JsonValue::Type::Number;
        if (is_int) {
            errno = 0;
            char* end = nullptr;
            long long v = std::strtoll(tok.c_str(), &end, 10);
            if (errno == 0 && end != nullptr && *end == '\0') {
                out.is_int = true;
                out.i = v;
                out.num = static_cast<double>(v);
                return true;
            }
        }
        errno = 0;
        char* end = nullptr;
        double d = std::strtod(tok.c_str(), &end);
        if (errno != 0 || end == nullptr || *end != '\0' || !std::isfinite(d)) {
            err = "JSON 数字超出范围（偏移 " + std::to_string(start) + "）";
            return false;
        }
        out.is_int = false;
        out.num = d;
        return true;
    }
};

// ---------------------------------------------------------------------------
// 状态/读取辅助
// ---------------------------------------------------------------------------

Qwen4expPlanStatus fail(Qwen4expPlanCode code, std::string object,
                        std::string message) {
    Qwen4expPlanStatus st;
    st.code = code;
    st.object = std::move(object);
    st.message = std::move(message);
    return st;
}

std::string dims_to_string(const std::vector<std::uint64_t>& dims) {
    std::string s = "[";
    for (std::size_t k = 0; k < dims.size(); ++k) {
        if (k > 0) s += ",";
        s += std::to_string(dims[k]);
    }
    s += "]";
    return s;
}

bool read_int(const JsonValue& obj, const char* key, int& out,
              Qwen4expPlanStatus* st, const std::string& field_prefix) {
    const JsonValue* v = obj.find(key);
    if (v == nullptr || v->is_null()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "必需字段 " + field_prefix + key + " 缺失或为 null");
        return false;
    }
    if (!v->is_number() || !v->is_int) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "字段 " + field_prefix + key + " 应为整数");
        return false;
    }
    if (v->i < std::numeric_limits<int>::min() ||
        v->i > std::numeric_limits<int>::max()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "字段 " + field_prefix + key + " 越界");
        return false;
    }
    out = static_cast<int>(v->i);
    return true;
}

bool read_positive_int(const JsonValue& obj, const char* key, int& out,
                       Qwen4expPlanStatus* st, const std::string& field_prefix) {
    if (!read_int(obj, key, out, st, field_prefix)) return false;
    if (out <= 0) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "字段 " + field_prefix + key + " 必须 > 0，实际 " +
                       std::to_string(out));
        return false;
    }
    return true;
}

bool read_double(const JsonValue& obj, const char* key, double& out,
                 Qwen4expPlanStatus* st, const std::string& field_prefix) {
    const JsonValue* v = obj.find(key);
    if (v == nullptr || v->is_null()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "必需字段 " + field_prefix + key + " 缺失或为 null");
        return false;
    }
    if (!v->is_number()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "字段 " + field_prefix + key + " 应为数值");
        return false;
    }
    double d = v->is_int ? static_cast<double>(v->i) : v->num;
    if (!std::isfinite(d) || d <= 0.0) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "字段 " + field_prefix + key + " 必须为正的有限数");
        return false;
    }
    out = d;
    return true;
}

bool read_int_array(const JsonValue& obj, const char* key,
                    std::vector<int>& out, Qwen4expPlanStatus* st,
                    const std::string& field_prefix) {
    const JsonValue* v = obj.find(key);
    if (v == nullptr || v->is_null()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "必需数组 " + field_prefix + key + " 缺失或为 null");
        return false;
    }
    if (!v->is_array()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "字段 " + field_prefix + key + " 应为整数数组");
        return false;
    }
    out.clear();
    for (const JsonValue& item : v->arr) {
        if (!item.is_number() || !item.is_int ||
            item.i < std::numeric_limits<int>::min() ||
            item.i > std::numeric_limits<int>::max()) {
            *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                       "数组 " + field_prefix + key + " 的元素应为 int 范围内的整数");
            return false;
        }
        out.push_back(static_cast<int>(item.i));
    }
    return true;
}

bool read_bool_array(const JsonValue& obj, const char* key,
                     std::vector<std::uint8_t>& out, Qwen4expPlanStatus* st,
                     const std::string& field_prefix) {
    const JsonValue* v = obj.find(key);
    if (v == nullptr || v->is_null()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "必需数组 " + field_prefix + key + " 缺失或为 null");
        return false;
    }
    if (!v->is_array()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "字段 " + field_prefix + key + " 应为布尔数组");
        return false;
    }
    out.clear();
    for (const JsonValue& item : v->arr) {
        if (!item.is_bool()) {
            *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                       "数组 " + field_prefix + key + " 的元素应为布尔值");
            return false;
        }
        out.push_back(item.b ? 1 : 0);
    }
    return true;
}

bool read_optional_long_array(const JsonValue& obj, const char* key,
                              std::vector<long long>& out,
                              Qwen4expPlanStatus* st,
                              const std::string& field_prefix) {
    const JsonValue* v = obj.find(key);
    out.clear();
    if (v == nullptr || v->is_null()) return true;
    if (!v->is_array()) {
        *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                   "字段 " + field_prefix + key + " 应为整数数组或 null");
        return false;
    }
    for (const JsonValue& item : v->arr) {
        if (!item.is_number() || !item.is_int) {
            *st = fail(Qwen4expPlanCode::MissingField, field_prefix + key,
                       "数组 " + field_prefix + key + " 的元素应为整数");
            return false;
        }
        out.push_back(item.i);
    }
    return true;
}

// ---------------------------------------------------------------------------
// 槽位表（与 gguf/spec.py 的 qwen4exp 槽位表一一对应；G-engine.md §2.2）
// ---------------------------------------------------------------------------

enum class SlotGroup : std::uint8_t { Common, Ssm, Attn, Ple, Global };

enum class DimPattern : std::uint8_t {
    HcDim,          // [hc_dim]                              HC/输出 gamma（折叠 1D）
    HcDimFused,     // [hc_dim, hc_fused]                    hc_*_down_inject
    HcLrHcDim,      // [hc_lr, hc_dim]                       hc_*_up / output_hc_up
    HcDimHcLr,      // [hc_dim, hc_lr]                       output_hc_down
    NembdNexp,      // [n_embd, n_expert]                    ffn_gate_inp
    Nembd,          // [n_embd]                              ffn_gate_inp_shexp
    NembdNffNexp,   // [n_embd, n_ff_exp, n_expert]          ffn_gate/up_exps
    NffNembdNexp,   // [n_ff_exp, n_embd, n_expert]          ffn_down_exps
    NembdNffShexp,  // [n_embd, n_ff_shexp]                  ffn_gate/up_shexp
    NffShexpNembd,  // [n_ff_shexp, n_embd]                  ffn_down_shexp
    QkvGate,        // [n_embd, ssm_qkv_gate_dim]            attn_qkv_gate
    Conv1d,         // [ssm_d_conv, ssm_conv_dim]            ssm_conv1d
    DtRank,         // [ssm_dt_rank]                         ssm_dt.bias / ssm_a
    BetaAlpha,      // [n_embd, 2×ssm_dt_rank]               ssm_beta_alpha
    SsmState,       // [ssm_state]                           ssm_norm
    SsmOut,         // [ssm_value_dim, n_embd]               ssm_out
    AttnQ,          // [n_embd, 2×n_head×head_dim]           attn_q（[q|gate] 交错）
    AttnK,          // [n_embd, n_head_kv×head_dim]          attn_k
    AttnV,          // [n_embd, n_head_kv×value_length]      attn_v
    AttnOut,        // [n_head×head_dim, n_embd]             attn_output
    HeadDim,        // [head_dim]                            attn_q/k_norm
    IdxQProj,       // [n_embd, idx_head×idx_key]            indexer.q_proj
    IdxKProj,       // [n_embd, idx_key]                     indexer.k_proj
    IdxDim,         // [idx_key]                             indexer.q/k_norm
    PleKey,         // [n_embd, hc_dim]                      ple_key
    NembdNembd,     // [n_embd, n_embd]                      ple_value
    PleConv,        // [ple_conv_kernel, hc_dim]             ple_conv1d
    TokenEmbd,      // [n_embd, n_vocab]                     token_embd/output
    PleTable,       // [n_embd_per_layer, ple_rows]          per_layer_token_embd
};

struct SlotDef {
    const char* slot;
    Qwen4expTensorCategory category;
    const char* suffix;   // 层内槽位：blk.{il}. 之后的后缀；全局槽位：全名
    SlotGroup group;
    DimPattern pattern;
};

// 每层共有 14 种（HC 6 + MoE 8）——40 层都有（qwen4exp.cpp:207-214, 251-260）。
constexpr SlotDef kCommonSlots[] = {
    {"hc_attn_norm", Qwen4expTensorCategory::Hc, "hc_attn_norm.weight",
     SlotGroup::Common, DimPattern::HcDim},
    {"hc_attn_down_inject", Qwen4expTensorCategory::Hc,
     "hc_attn_down_inject.weight", SlotGroup::Common, DimPattern::HcDimFused},
    {"hc_attn_up", Qwen4expTensorCategory::Hc, "hc_attn_up.weight",
     SlotGroup::Common, DimPattern::HcLrHcDim},
    {"hc_ffn_norm", Qwen4expTensorCategory::Hc, "hc_ffn_norm.weight",
     SlotGroup::Common, DimPattern::HcDim},
    {"hc_ffn_down_inject", Qwen4expTensorCategory::Hc,
     "hc_ffn_down_inject.weight", SlotGroup::Common, DimPattern::HcDimFused},
    {"hc_ffn_up", Qwen4expTensorCategory::Hc, "hc_ffn_up.weight",
     SlotGroup::Common, DimPattern::HcLrHcDim},
    {"ffn_gate_inp", Qwen4expTensorCategory::Moe, "ffn_gate_inp.weight",
     SlotGroup::Common, DimPattern::NembdNexp},
    {"ffn_gate_inp_shexp", Qwen4expTensorCategory::Moe,
     "ffn_gate_inp_shexp.weight", SlotGroup::Common, DimPattern::Nembd},
    {"ffn_gate_exps", Qwen4expTensorCategory::Moe, "ffn_gate_exps.weight",
     SlotGroup::Common, DimPattern::NembdNffNexp},
    {"ffn_up_exps", Qwen4expTensorCategory::Moe, "ffn_up_exps.weight",
     SlotGroup::Common, DimPattern::NembdNffNexp},
    {"ffn_down_exps", Qwen4expTensorCategory::Moe, "ffn_down_exps.weight",
     SlotGroup::Common, DimPattern::NffNembdNexp},
    {"ffn_gate_shexp", Qwen4expTensorCategory::Moe, "ffn_gate_shexp.weight",
     SlotGroup::Common, DimPattern::NembdNffShexp},
    {"ffn_up_shexp", Qwen4expTensorCategory::Moe, "ffn_up_shexp.weight",
     SlotGroup::Common, DimPattern::NembdNffShexp},
    {"ffn_down_shexp", Qwen4expTensorCategory::Moe, "ffn_down_shexp.weight",
     SlotGroup::Common, DimPattern::NffShexpNembd},
};

// SSM 层专属 7 种（qwen4exp.cpp:217, 232-238）。
constexpr SlotDef kSsmSlots[] = {
    {"attn_qkv_gate", Qwen4expTensorCategory::Ssm, "attn_qkv_gate.weight",
     SlotGroup::Ssm, DimPattern::QkvGate},
    {"ssm_conv1d", Qwen4expTensorCategory::Ssm, "ssm_conv1d.weight",
     SlotGroup::Ssm, DimPattern::Conv1d},
    {"ssm_dt_bias", Qwen4expTensorCategory::Ssm, "ssm_dt.bias",
     SlotGroup::Ssm, DimPattern::DtRank},
    {"ssm_a", Qwen4expTensorCategory::Ssm, "ssm_a", SlotGroup::Ssm,
     DimPattern::DtRank},
    {"ssm_beta_alpha", Qwen4expTensorCategory::Ssm, "ssm_beta_alpha.weight",
     SlotGroup::Ssm, DimPattern::BetaAlpha},
    {"ssm_norm", Qwen4expTensorCategory::Ssm, "ssm_norm.weight",
     SlotGroup::Ssm, DimPattern::SsmState},
    {"ssm_out", Qwen4expTensorCategory::Ssm, "ssm_out.weight", SlotGroup::Ssm,
     DimPattern::SsmOut},
};

// ATTN 层专属 10 种（qwen4exp.cpp:224-229）。
constexpr SlotDef kAttnSlots[] = {
    {"attn_q", Qwen4expTensorCategory::Attn, "attn_q.weight",
     SlotGroup::Attn, DimPattern::AttnQ},
    {"attn_k", Qwen4expTensorCategory::Attn, "attn_k.weight",
     SlotGroup::Attn, DimPattern::AttnK},
    {"attn_v", Qwen4expTensorCategory::Attn, "attn_v.weight",
     SlotGroup::Attn, DimPattern::AttnV},
    {"attn_output", Qwen4expTensorCategory::Attn, "attn_output.weight",
     SlotGroup::Attn, DimPattern::AttnOut},
    {"attn_q_norm", Qwen4expTensorCategory::Attn, "attn_q_norm.weight",
     SlotGroup::Attn, DimPattern::HeadDim},
    {"attn_k_norm", Qwen4expTensorCategory::Attn, "attn_k_norm.weight",
     SlotGroup::Attn, DimPattern::HeadDim},
    {"indexer_q_proj", Qwen4expTensorCategory::Indexer,
     "indexer.q_proj.weight", SlotGroup::Attn, DimPattern::IdxQProj},
    {"indexer_k_proj", Qwen4expTensorCategory::Indexer,
     "indexer.k_proj.weight", SlotGroup::Attn, DimPattern::IdxKProj},
    {"indexer_q_norm", Qwen4expTensorCategory::Indexer,
     "indexer.q_norm.weight", SlotGroup::Attn, DimPattern::IdxDim},
    {"indexer_k_norm", Qwen4expTensorCategory::Indexer,
     "indexer.k_norm.weight", SlotGroup::Attn, DimPattern::IdxDim},
};

// PLE 层额外 6 种（qwen4exp.cpp:241-246）。
constexpr SlotDef kPleSlots[] = {
    {"ple_key", Qwen4expTensorCategory::Ple, "ple_key.weight", SlotGroup::Ple,
     DimPattern::PleKey},
    {"ple_value", Qwen4expTensorCategory::Ple, "ple_value.weight",
     SlotGroup::Ple, DimPattern::NembdNembd},
    {"ple_norm_key", Qwen4expTensorCategory::Ple, "ple_norm_key.weight",
     SlotGroup::Ple, DimPattern::HcDim},
    {"ple_norm_query", Qwen4expTensorCategory::Ple, "ple_norm_query.weight",
     SlotGroup::Ple, DimPattern::HcDim},
    {"ple_norm_conv", Qwen4expTensorCategory::Ple, "ple_norm_conv.weight",
     SlotGroup::Ple, DimPattern::HcDim},
    {"ple_conv1d", Qwen4expTensorCategory::Ple, "ple_conv1d.weight",
     SlotGroup::Ple, DimPattern::PleConv},
};

// 全局 6 张（qwen4exp.cpp:158-163, 179；实测无 output_norm）。
constexpr SlotDef kGlobalSlots[] = {
    {"token_embd.weight", Qwen4expTensorCategory::Global, "token_embd.weight",
     SlotGroup::Global, DimPattern::TokenEmbd},
    {"output.weight", Qwen4expTensorCategory::Global, "output.weight",
     SlotGroup::Global, DimPattern::TokenEmbd},
    {"output_hc_norm.weight", Qwen4expTensorCategory::Global,
     "output_hc_norm.weight", SlotGroup::Global, DimPattern::HcDim},
    {"output_hc_down.weight", Qwen4expTensorCategory::Global,
     "output_hc_down.weight", SlotGroup::Global, DimPattern::HcDimHcLr},
    {"output_hc_up.weight", Qwen4expTensorCategory::Global,
     "output_hc_up.weight", SlotGroup::Global, DimPattern::HcLrHcDim},
    {"per_layer_token_embd.weight", Qwen4expTensorCategory::Global,
     "per_layer_token_embd.weight", SlotGroup::Global, DimPattern::PleTable},
};

std::vector<std::uint64_t> resolve_dims(DimPattern p,
                                        const Qwen4expHparams& hp) {
    const auto u = [](int v) { return static_cast<std::uint64_t>(v); };
    switch (p) {
        case DimPattern::HcDim:
            return {u(hp.hc_dim)};
        case DimPattern::HcDimFused:
            return {u(hp.hc_dim), u(hp.hc_fused)};
        case DimPattern::HcLrHcDim:
            return {u(hp.hc_lr), u(hp.hc_dim)};
        case DimPattern::HcDimHcLr:
            return {u(hp.hc_dim), u(hp.hc_lr)};
        case DimPattern::NembdNexp:
            return {u(hp.n_embd), u(hp.n_expert)};
        case DimPattern::Nembd:
            return {u(hp.n_embd)};
        case DimPattern::NembdNffNexp:
            return {u(hp.n_embd), u(hp.n_ff_exp), u(hp.n_expert)};
        case DimPattern::NffNembdNexp:
            return {u(hp.n_ff_exp), u(hp.n_embd), u(hp.n_expert)};
        case DimPattern::NembdNffShexp:
            return {u(hp.n_embd), u(hp.n_ff_shexp)};
        case DimPattern::NffShexpNembd:
            return {u(hp.n_ff_shexp), u(hp.n_embd)};
        case DimPattern::QkvGate:
            return {u(hp.n_embd), u(hp.ssm_qkv_gate_dim)};
        case DimPattern::Conv1d:
            return {u(hp.ssm_d_conv), u(hp.ssm_conv_dim)};
        case DimPattern::DtRank:
            return {u(hp.ssm_dt_rank)};
        case DimPattern::BetaAlpha:
            return {u(hp.n_embd), u(2 * hp.ssm_dt_rank)};
        case DimPattern::SsmState:
            return {u(hp.ssm_state)};
        case DimPattern::SsmOut:
            return {u(hp.ssm_value_dim), u(hp.n_embd)};
        case DimPattern::AttnQ:
            return {u(hp.n_embd), u(2 * hp.n_head * hp.head_dim)};
        case DimPattern::AttnK:
            return {u(hp.n_embd), u(hp.n_head_kv * hp.head_dim)};
        case DimPattern::AttnV:
            return {u(hp.n_embd), u(hp.n_head_kv * hp.value_length)};
        case DimPattern::AttnOut:
            return {u(hp.n_head * hp.head_dim), u(hp.n_embd)};
        case DimPattern::HeadDim:
            return {u(hp.head_dim)};
        case DimPattern::IdxQProj:
            return {u(hp.n_embd), u(hp.indexer_head_count * hp.indexer_key_length)};
        case DimPattern::IdxKProj:
            return {u(hp.n_embd), u(hp.indexer_key_length)};
        case DimPattern::IdxDim:
            return {u(hp.indexer_key_length)};
        case DimPattern::PleKey:
            return {u(hp.n_embd), u(hp.hc_dim)};
        case DimPattern::NembdNembd:
            return {u(hp.n_embd), u(hp.n_embd)};
        case DimPattern::PleConv:
            return {u(hp.ple_conv_kernel), u(hp.hc_dim)};
        case DimPattern::TokenEmbd:
            return {u(hp.n_embd), hp.n_vocab};
        case DimPattern::PleTable:
            return {u(hp.n_embd_per_layer), hp.ple_rows};
    }
    return {};
}

// GGML 块口径的字节数（与 gguf/spec.py:_BLOCK_TABLE 同一张表）。
// 返回 false 表示该 type_id 未登记（调用方跳过 nbytes 核对，只记录）。
bool ggml_nbytes(const std::vector<std::uint64_t>& dims, std::int32_t type_id,
                 std::uint64_t& out) {
    struct Block {
        std::int32_t type_id;
        std::uint64_t block_size;
        std::uint64_t type_size;
    };
    static constexpr Block kBlocks[] = {
        {0, 1, 4},     // F32
        {1, 1, 2},     // F16
        {2, 32, 18},   // Q4_0
        {3, 32, 20},   // Q4_1
        {6, 32, 22},   // Q5_0
        {7, 32, 24},   // Q5_1
        {8, 32, 34},   // Q8_0
        {10, 256, 84}, // Q2_K
        {11, 256, 110},// Q3_K
        {12, 256, 144},// Q4_K
        {13, 256, 176},// Q5_K
        {14, 256, 210},// Q6_K
        {20, 32, 18},  // IQ4_NL
        {23, 256, 136},// IQ4_XS
        {24, 1, 1},    // I8
        {25, 1, 2},    // I16
        {26, 1, 4},    // I32
        {27, 1, 8},    // I64
        {28, 1, 8},    // F64
        {30, 1, 2},    // BF16
    };
    const Block* hit = nullptr;
    for (const Block& b : kBlocks) {
        if (b.type_id == type_id) {
            hit = &b;
            break;
        }
    }
    if (hit == nullptr) return false;
    unsigned __int128 n = 1;
    for (std::uint64_t d : dims) n *= static_cast<unsigned __int128>(d);
    if (n == 0) {
        out = 0;
        return true;
    }
    unsigned __int128 blocks =
        (n + static_cast<unsigned __int128>(hit->block_size) - 1) /
        static_cast<unsigned __int128>(hit->block_size);
    unsigned __int128 bytes = blocks * hit->type_size;
    if (bytes > std::numeric_limits<std::uint64_t>::max()) return false;
    out = static_cast<std::uint64_t>(bytes);
    return true;
}

// 解析 "blk.<il>.<suffix>"；不是 blk 名返回 false。
bool split_blk_name(std::string_view name, int& il, std::string& suffix) {
    if (name.size() < 6 || name.substr(0, 4) != "blk.") return false;
    std::size_t pos = 4;
    int v = 0;
    bool any = false;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        if (v > 1000000) return false;
        v = v * 10 + (name[pos] - '0');
        ++pos;
        any = true;
    }
    if (!any || pos >= name.size() || name[pos] != '.') return false;
    il = v;
    suffix = std::string(name.substr(pos + 1));
    return true;
}

struct ExpectedSlot {
    SlotDef def;
    std::string full_name;
    std::vector<std::uint64_t> dims;
};

// SHA-256（十六进制，小写）——VC01 的 model_fingerprint 按 VB04.spec 契约 =
// SHA-256(spec.json 字节)，与 compiler/fingerprint.cpp 同一算法口径。
// C2 spec 绑定：附注 model_fingerprint 必须等于 SHA-256(spec 原始字节)。
std::string sha256_hex(const std::string& data) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest);
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(2 * CC_SHA256_DIGEST_LENGTH);
    for (unsigned char byte : digest) {
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0x0F]);
    }
    return out;
}

// 从 spec.json 文本中剔除顶层 "expert_index" 键，得到「独立 spec.json 正文」字节。
// 用于 C2：model_fingerprint = SHA-256(spec.json 字节)，附表不属 spec.json 正文
// （契约上附表另存一文件）。剔除失败（找不到键/括号不配平）时原样返回 spec_text。
std::string strip_expert_index_key(const std::string& spec_text) {
    const std::string key = "\"expert_index\"";
    const std::size_t k = spec_text.find(key);
    if (k == std::string::npos) return spec_text;
    // 找该键值的起始（跳过空白与冒号）。
    std::size_t i = k + key.size();
    auto skip_ws = [&]() {
        while (i < spec_text.size() &&
               (spec_text[i] == ' ' || spec_text[i] == '\t' ||
                spec_text[i] == '\n' || spec_text[i] == '\r' || spec_text[i] == ':'))
            ++i;
    };
    skip_ws();
    if (i >= spec_text.size()) return spec_text;
    // 定位值对象/数组的 [open, close)。
    char open = spec_text[i];
    char close = (open == '{') ? '}' : (open == '[') ? ']' : '\0';
    if (close == '\0') return spec_text;  // 标量值：不处理（expert_index 应为对象）
    int depth = 0;
    std::size_t j = i;
    bool in_str = false, esc = false;
    for (; j < spec_text.size(); ++j) {
        char c = spec_text[j];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == open) ++depth;
        else if (c == close) {
            --depth;
            if (depth == 0) { ++j; break; }
        }
    }
    // 剔除 [k, j)，并吸收紧随其后的一个逗号（若存在）。
    std::size_t end = j;
    std::size_t m = end;
    while (m < spec_text.size() &&
           (spec_text[m] == ' ' || spec_text[m] == '\t' ||
            spec_text[m] == '\n' || spec_text[m] == '\r'))
        ++m;
    if (m < spec_text.size() && spec_text[m] == ',') end = m + 1;
    std::string out = spec_text.substr(0, k) + spec_text.substr(end);
    return out;
}

// ---------------------------------------------------------------------------
// VC01：spec 的 expert_index 段 → Qwen4expExpertIndexAnnotation
//        （EIA v1 导入期校验 C1–C11，validator.py 对齐）
// ---------------------------------------------------------------------------
//
// 契约：VB04.spec（报告 0899f8fc 第五节）+ 已 ACCEPTED 的 Python 参考候选
// ws-va02/vc01（expert_index.py / validator.py，EIA v1）。段存在即按 §5
// C1–C11 逐项校验，任一不过确定性拒绝、不降级：
//   C1 版本与标签（expert_index_version==1、layout、checksum_algorithm）；
//   C2 spec 绑定（architecture/spec_version、model_fingerprint==SHA-256(spec 字节)）；
//   C3 分片（附表 shards 与 spec.shards 及实测分片头部事实一致、alignment 上限、
//       data_base 重算与范围）；
//   C4 几何（几何维值现算自 spec.kv/qwen4exp；另读附表 geometry 对象校验字段
//       闭集、moe_layers==[0..block_count-1]、row_count==moe_layers×n_expert×3）；
//   C8 静态上限（n_embd/n_ff_exp ≤ 2^20）；
//   C5/C6/C7/C9/C10/C11 行完整性（张量名/轴序/双等式/上限/段界/align_rem/
//       段间不重叠/跨张量不重叠/行唯一性与顺序）。
//
// 不在本附注导入期做（与 Python compile_recheck 口径一致）：
//   - C12 校验值（每段 SHA-256）：读分片字节，属运行时消费检查（§6.4）；本附注
//     只核 checksum 字段为 64 位小写 hex。
//   - C13 自检（序列化再解析往返）：C++ 暂无 serialize_appendix 等价物。
//
// 段缺失 → 视为「未采集附注」（非错误，旧 spec 无此段照常加载）；段存在但
// 任一校验不过 → 明确拒收（st 置为对应 EIA_* 码）。
//
// 入参：
//   root      —— spec.json 顶层对象（取 kv/qwen4exp 现算几何、spec.shards、
//                spec.tensors 做 C3/C5/C10 交叉核对）。
//   spec_text —— spec.json 原始字节（C2：model_fingerprint==SHA-256(spec_text)）。
//   shards    —— 已读入的分片（read_shards 结果，携带 header_end/alignment/
//                data_base 头部事实，C3 用）。
//   tensors   —— 已读入的 spec 张量表（C5 轴序 / C10 跨张量重叠用）。
// 返回 false 时 st 已置为对应错误；返回 true 且 out.expert_index_version 为
// K_EXPERT_INDEX_VERSION 表示附注采集并通过 C1–C11。
bool parse_expert_index_annotation(const JsonValue& root,
                                   const std::string& spec_text,
                                   const std::vector<Qwen4expShard>& shards,
                                   const std::vector<Qwen4expTensor>& tensors,
                                   Qwen4expExpertIndexAnnotation& out,
                                   Qwen4expPlanStatus& st) {
    const JsonValue* seg = root.find("expert_index");
    if (seg == nullptr) {
        // 段缺失：非错误，只是本次未采集附注（旧 spec 无此段）。
        return true;
    }
    const std::string where = "expert_index";
    if (!seg->is_object()) {
        st = fail(Qwen4expPlanCode::ParseError, where,
                  "字段 expert_index 应为对象");
        return false;
    }
    // 顶层字段闭集（validator.py _TOP_KEYS 8 键）。
    static const char* kTopKeys[] = {
        "expert_index_version", "layout", "model_fingerprint",
        "checksum_algorithm", "geometry", "page_size", "shards", "segments",
    };
    for (const auto& kv : seg->obj) {
        bool known = false;
        for (const char* k : kTopKeys) {
            if (kv.first == k) { known = true; break; }
        }
        if (!known) {
            st = fail(Qwen4expPlanCode::ExpertIndexUnknown, where,
                      "expert_index 含未知字段 " + kv.first);
            return false;
        }
    }

    // --- C1 版本与标签 ---
    const JsonValue* ver = seg->find("expert_index_version");
    if (ver == nullptr || !ver->is_number() || !ver->is_int ||
        ver->i != K_EXPERT_INDEX_VERSION) {
        st = fail(Qwen4expPlanCode::ExpertIndexUnknown, where,
                  "expert_index.expert_index_version 未知（必须为 1）");
        return false;
    }
    out.expert_index_version = static_cast<int>(ver->i);
    const JsonValue* layout = seg->find("layout");
    if (layout == nullptr || !layout->is_string() ||
        layout->str != "gguf_shards_route_expert_last_v1") {
        st = fail(Qwen4expPlanCode::ExpertIndexUnknown,
                  where + ".layout",
                  "expert_index.layout 未知（必须为 gguf_shards_route_expert_last_v1）");
        return false;
    }
    out.layout = layout->str;
    const JsonValue* calgo = seg->find("checksum_algorithm");
    if (calgo == nullptr || !calgo->is_string() || calgo->str != "sha256") {
        st = fail(Qwen4expPlanCode::ExpertIndexUnknown,
                  where + ".checksum_algorithm",
                  "expert_index.checksum_algorithm 未知（必须为 sha256）");
        return false;
    }
    out.checksum_algorithm = calgo->str;

    // --- C2 spec 绑定 ---
    const JsonValue* arch = root.find("architecture");
    const JsonValue* sver = root.find("spec_version");
    if (arch == nullptr || !arch->is_string() || arch->str != "qwen4exp" ||
        sver == nullptr || !sver->is_number() || !sver->is_int || sver->i != 1) {
        st = fail(Qwen4expPlanCode::ExpertIndexMismatch, where,
                  "spec.architecture/spec_version 不符（须 qwen4exp / 1）");
        return false;
    }
    const JsonValue* fp = seg->find("model_fingerprint");
    if (fp == nullptr || !fp->is_string()) {
        st = fail(Qwen4expPlanCode::ExpertIndexMismatch,
                  where + ".model_fingerprint",
                  "expert_index.model_fingerprint 缺失或不是字符串");
        return false;
    }
    // model_fingerprint = SHA-256(spec.json 字节)。契约上 spec.json 与专家索引
    // 附表是**两个文件**：附表（expert_index 段/文件）不属 spec.json 正文，故指纹
    // 对「去掉 expert_index 键后的 spec 文本」计算（与 Python 参考 spec_bytes 口径
    // 一致——附表另存，不内嵌进 spec.json 字节）。本附注采集把段内嵌进 spec 仅为
    // 一次性传参，哈希时须剔除该键，等价于对独立 spec.json 字节取指纹。
    out.model_fingerprint = sha256_hex(strip_expert_index_key(spec_text));
    if (fp->str != out.model_fingerprint) {
        st = fail(Qwen4expPlanCode::ExpertIndexMismatch,
                  where + ".model_fingerprint",
                  "model_fingerprint 与 SHA-256(spec.json) 不符");
        return false;
    }

    // --- C4 几何（维值现算自 spec.kv 与 spec.qwen4exp；附表 geometry 对象的
    //       moe_layers/row_count 在 C8 后单独校验；先于 C3 便于索引分片）---
    const JsonValue* kv = root.find("kv");
    const JsonValue* qwen = root.find("qwen4exp");
    if (kv == nullptr || !kv->is_object() || qwen == nullptr || !qwen->is_object()) {
        st = fail(Qwen4expPlanCode::ExpertIndexGeometry, where + ".geometry",
                  "spec.kv 或 spec.qwen4exp 缺失或不是对象（几何现算失败）");
        return false;
    }
    auto geom_int = [&](const JsonValue& obj, const char* key, long long& dst)
        -> bool {
        const JsonValue* v = obj.find(key);
        if (v == nullptr || !v->is_number() || !v->is_int) return false;
        dst = v->i;
        return true;
    };
    long long bc = 0, n_embd = 0, n_expert = 0, n_expert_used = 0, n_ff_exp = 0;
    if (!geom_int(*kv, "block_count", bc) || bc <= 0 ||
        !geom_int(*kv, "embedding_length", n_embd) || n_embd <= 0 ||
        !geom_int(*qwen, "expert_count", n_expert) || n_expert <= 0 ||
        !geom_int(*qwen, "expert_used_count", n_expert_used) ||
        n_expert_used <= 0 ||
        !geom_int(*qwen, "expert_feed_forward_length", n_ff_exp) ||
        n_ff_exp <= 0) {
        st = fail(Qwen4expPlanCode::ExpertIndexGeometry, where + ".geometry",
                  "几何字段缺失/非正整数（block_count/n_embd/n_expert/"
                  "n_expert_used/n_ff_exp）");
        return false;
    }
    // --- C8 静态上限（对几何）---
    constexpr long long kDimMax = 1LL << 20;  // 2^20
    if (n_embd > kDimMax || n_ff_exp > kDimMax) {
        st = fail(Qwen4expPlanCode::ExpertIndexLimit, where + ".geometry",
                  "n_embd/n_ff_exp 超静态上限（2^20）");
        return false;
    }

    // --- C4 附表 geometry 对象校验（validator.py:178-193）---
    // 几何维值现算自 spec.kv/qwen4exp（上面），另读附表 geometry 对象核 moe_layers
    // 与 row_count：moe_layers==[0..block_count-1]、row_count==moe_layers×n_expert×3。
    // 字段闭集（_GEOMETRY_KEYS 7 键）逐一核对，任一不过即拒（EIA_BAD_GEOMETRY）。
    {
        static const char* kGeomKeys[] = {
            "block_count", "moe_layers", "n_expert", "n_expert_used", "n_embd",
            "n_ff_exp", "row_count",
        };
        const JsonValue* geom = seg->find("geometry");
        if (geom == nullptr || !geom->is_object()) {
            st = fail(Qwen4expPlanCode::ExpertIndexGeometry,
                      where + ".geometry",
                      "expert_index.geometry 缺失或不是对象");
            return false;
        }
        for (const auto& kv2 : geom->obj) {
            bool known = false;
            for (const char* k : kGeomKeys) {
                if (kv2.first == k) { known = true; break; }
            }
            if (!known) {
                st = fail(Qwen4expPlanCode::ExpertIndexGeometry,
                          where + ".geometry",
                          "geometry 含未知字段 " + kv2.first);
                return false;
            }
        }
        // moe_layers == [0..bc-1]（连续、从 0 起、长度 bc）。
        const JsonValue* moe = geom->find("moe_layers");
        if (moe == nullptr || !moe->is_array() ||
            moe->arr.size() != static_cast<std::size_t>(bc)) {
            st = fail(Qwen4expPlanCode::ExpertIndexGeometry,
                      where + ".geometry.moe_layers",
                      "geometry.moe_layers 长度 != block_count");
            return false;
        }
        for (long long i = 0; i < bc; ++i) {
            const JsonValue& v = moe->arr[static_cast<std::size_t>(i)];
            if (!v.is_number() || !v.is_int || v.i != i) {
                st = fail(Qwen4expPlanCode::ExpertIndexGeometry,
                          where + ".geometry.moe_layers",
                          "geometry.moe_layers != [0..block_count-1]");
                return false;
            }
        }
        // row_count == moe_layers × n_expert × 3（== bc × n_expert × 3）。
        const JsonValue* rc = geom->find("row_count");
        const long long want_rc = bc * n_expert * 3;
        if (rc == nullptr || !rc->is_number() || !rc->is_int ||
            rc->i != want_rc) {
            st = fail(Qwen4expPlanCode::ExpertIndexGeometry,
                      where + ".geometry.row_count",
                      "geometry.row_count 与 moe_layers×n_expert×3 不符");
            return false;
        }
    }

    // --- C3 分片 ---
    const JsonValue* app_shards = seg->find("shards");
    if (app_shards == nullptr || !app_shards->is_array()) {
        st = fail(Qwen4expPlanCode::ExpertIndexShard, where + ".shards",
                  "expert_index.shards 缺失或不是数组");
        return false;
    }
    static const char* kShardKeys[] = {
        "name", "bytes", "sha256", "header_end", "alignment", "data_base",
    };
    auto shard_keys_ok = [&](const JsonValue& item, std::string& what) -> bool {
        if (!item.is_object()) {
            st = fail(Qwen4expPlanCode::ExpertIndexShard, what,
                      "shards 元素应为对象");
            return false;
        }
        for (const auto& kv2 : item.obj) {
            bool known = false;
            for (const char* k : kShardKeys) {
                if (kv2.first == k) { known = true; break; }
            }
            if (!known) {
                st = fail(Qwen4expPlanCode::ExpertIndexShard, what,
                          "shards 含未知字段 " + kv2.first);
                return false;
            }
        }
        return true;
    };
    if (app_shards->arr.size() != shards.size()) {
        st = fail(Qwen4expPlanCode::ExpertIndexShard, where + ".shards",
                  "shards 长度与分片数不一致");
        return false;
    }
    auto ceil_div = [](long long a, long long b) -> long long {
        // 向上取整除法（b>0），与 Python -(-a // b) 同义；C++ 向零截断，故用
        // (a + b - 1) / b 表达（a,b 均非负时等价）。
        return b > 0 ? (a + b - 1) / b : 0;
    };
    for (std::size_t i = 0; i < app_shards->arr.size(); ++i) {
        const JsonValue& item = app_shards->arr[i];
        std::string what = where + ".shards[" + std::to_string(i) + "]";
        if (!shard_keys_ok(item, what)) return false;
        const JsonValue* nm = item.find("name");
        const JsonValue* by = item.find("bytes");
        const JsonValue* sh = item.find("sha256");
        const Qwen4expShard& real = shards[i];
        if (nm == nullptr || !nm->is_string() || nm->str != real.name ||
            by == nullptr || !by->is_number() || !by->is_int ||
            by->i != static_cast<long long>(real.bytes) ||
            sh == nullptr || !sh->is_string() || sh->str != real.sha256) {
            st = fail(Qwen4expPlanCode::ExpertIndexShard, what,
                      "shards[" + std::to_string(i) + "] 与实测分片不符");
            return false;
        }
        // 头部事实（header_end/alignment/data_base）与分片表一致。
        const JsonValue* he = item.find("header_end");
        const JsonValue* al = item.find("alignment");
        const JsonValue* db = item.find("data_base");
        if (he == nullptr || !he->is_number() || !he->is_int ||
            he->i != static_cast<long long>(real.header_end) ||
            al == nullptr || !al->is_number() || !al->is_int ||
            al->i != static_cast<long long>(real.alignment) ||
            db == nullptr || !db->is_number() || !db->is_int ||
            db->i != static_cast<long long>(real.data_base)) {
            st = fail(Qwen4expPlanCode::ExpertIndexShard, what,
                      "shards[" + std::to_string(i) + "] 头部事实与分片表不符");
            return false;
        }
        if (real.alignment > kDimMax) {
            st = fail(Qwen4expPlanCode::ExpertIndexAlignment, what,
                      "shards[" + std::to_string(i) + "] alignment > 2^20");
            return false;
        }
        // data_base 重算核对：ceil(header_end/alignment)×alignment。
        long long want_db =
            ceil_div(static_cast<long long>(real.header_end),
                     static_cast<long long>(real.alignment)) *
            static_cast<long long>(real.alignment);
        if (want_db != static_cast<long long>(real.data_base)) {
            st = fail(Qwen4expPlanCode::ExpertIndexShard, what,
                      "shards[" + std::to_string(i) + "] data_base 重算不符");
            return false;
        }
        if (real.data_base > real.bytes) {
            st = fail(Qwen4expPlanCode::ExpertIndexRange, what,
                      "shards[" + std::to_string(i) + "] data_base 超文件大小");
            return false;
        }
    }
    out.shard_count = app_shards->arr.size();

    // --- C11 段数（row_count == block_count×n_expert×3）---
    const JsonValue* segments = seg->find("segments");
    if (segments == nullptr || !segments->is_array()) {
        st = fail(Qwen4expPlanCode::ExpertIndexRow, where + ".segments",
                  "expert_index.segments 缺失或不是数组");
        return false;
    }
    const long long row_count = bc * n_expert * 3;
    if (static_cast<long long>(segments->arr.size()) != row_count) {
        st = fail(Qwen4expPlanCode::ExpertIndexRow, where + ".segments",
                  "segments 行数 " + std::to_string(segments->arr.size()) +
                      " != row_count " + std::to_string(row_count));
        return false;
    }
    out.segment_count = segments->arr.size();

    // page_size（C11 align_rem 用）。
    const JsonValue* page = seg->find("page_size");
    if (page == nullptr || !page->is_number() || !page->is_int || page->i <= 0) {
        st = fail(Qwen4expPlanCode::ExpertIndexChecksum, where + ".page_size",
                  "expert_index.page_size 缺失或不是正整数");
        return false;
    }
    const long long page_size = page->i;
    out.page_size = static_cast<std::uint64_t>(page_size);

    // --- C5/C6/C7/C9/C10/C11 逐段 ---
    static const char* kSegNames[3] = {"gate", "up", "down"};
    static const char* kSegKeys[] = {
        "layer", "expert", "seg", "tensor", "shard", "shard_index", "offset",
        "length", "rows", "n", "row_stride", "dtype", "type_id", "align_rem",
        "checksum",
    };
    // 行序期望：layer↑ → seg↑ → expert↑。idx → (layer, expert, seg)。
    auto expected_key = [&](long long idx, long long& layer, long long& expert,
                            long long& sg) {
        const long long per_layer = n_expert * 3;
        layer = idx / per_layer;
        const long long rem = idx % per_layer;
        sg = rem / n_expert;
        expert = rem % n_expert;
    };
    // 段间区间（同分片）与路由张量名集合（跨张量重叠用）。
    std::vector<std::vector<std::pair<long long, long long>>> seg_intervals(
        shards.size());
    std::vector<std::vector<std::string>> route_names(shards.size());
    // shard 名 → 索引（跨张量重叠检查用）。
    auto shard_index_of = [&](const std::string& nm) -> long long {
        for (std::size_t k = 0; k < shards.size(); ++k) {
            if (shards[k].name == nm) return static_cast<long long>(k);
        }
        return -1;
    };
    auto ends_with = [](const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() &&
               s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    constexpr long long kNMax = 8192;
    constexpr long long kRowsMax = 1048576;
    constexpr long long kSegBytesMax = 1LL << 30;
    for (std::size_t i = 0; i < segments->arr.size(); ++i) {
        const JsonValue& row = segments->arr[i];
        std::string what = where + ".segments[" + std::to_string(i) + "]";
        if (!row.is_object()) {
            st = fail(Qwen4expPlanCode::ExpertIndexRow, what,
                      "segments 元素应为对象");
            return false;
        }
        for (const auto& kv2 : row.obj) {
            bool known = false;
            for (const char* k : kSegKeys) {
                if (kv2.first == k) { known = true; break; }
            }
            if (!known) {
                st = fail(Qwen4expPlanCode::ExpertIndexRow, what,
                          "segments 含未知字段 " + kv2.first);
                return false;
            }
        }
        auto r_int = [&](const char* key, long long& dst) -> bool {
            const JsonValue* v = row.find(key);
            if (v == nullptr || !v->is_number() || !v->is_int) return false;
            dst = v->i;
            return true;
        };
        long long layer = 0, expert = 0, sg = 0, offset = 0, length = 0,
                  rows = 0, n = 0, row_stride = 0, type_id = 0, align_rem = 0;
        if (!r_int("layer", layer) || layer < 0 || layer >= bc ||
            !r_int("expert", expert) || expert < 0 || expert >= n_expert ||
            !r_int("seg", sg) || sg < 0 || sg > 2) {
            st = fail(Qwen4expPlanCode::ExpertIndexTensor, what,
                      "segments[" + std::to_string(i) + "] layer/expert/seg 非法");
            return false;
        }
        const std::string seg_name = kSegNames[sg];
        const JsonValue* tn = row.find("tensor");
        const std::string want_tensor =
            "blk." + std::to_string(layer) + ".ffn_" + seg_name + "_exps.weight";
        if (tn == nullptr || !tn->is_string() || tn->str != want_tensor) {
            st = fail(Qwen4expPlanCode::ExpertIndexTensor, what,
                      "segments[" + std::to_string(i) + "].tensor=" +
                          (tn ? tn->str : std::string("<null>")) + " 应为 " +
                          want_tensor);
            return false;
        }
        const JsonValue* shn = row.find("shard");
        long long shard_index = 0;
        if (!r_int("shard_index", shard_index) || shard_index < 0 ||
            shard_index >= static_cast<long long>(shards.size())) {
            st = fail(Qwen4expPlanCode::ExpertIndexTensor, what,
                      "segments[" + std::to_string(i) + "].shard_index 越界");
            return false;
        }
        if (shn == nullptr || !shn->is_string() ||
            shn->str != shards[static_cast<std::size_t>(shard_index)].name) {
            st = fail(Qwen4expPlanCode::ExpertIndexTensor, what,
                      "segments[" + std::to_string(i) + "].shard 与 shard_index 不符");
            return false;
        }
        const JsonValue* dt = row.find("dtype");
        if (!r_int("type_id", type_id) || type_id != 12 ||
            dt == nullptr || !dt->is_string() || dt->str != "Q4_K") {
            st = fail(Qwen4expPlanCode::ExpertIndexTensor, what,
                      "segments[" + std::to_string(i) + "] 非 Q4_K");
            return false;
        }
        // C7 轴序 + 双等式。
        const long long in_dim = (seg_name != "down") ? n_embd : n_ff_exp;
        const long long out_dim = (seg_name != "down") ? n_ff_exp : n_embd;
        if (!r_int("n", n) || !r_int("rows", rows) || n != in_dim ||
            rows != out_dim) {
            st = fail(Qwen4expPlanCode::ExpertIndexTensor, what,
                      "segments[" + std::to_string(i) + "] rows/n 与几何期望不符");
            return false;
        }
        const long long want_stride = ceil_div(n, 256) * 144;
        if (!r_int("row_stride", row_stride) || row_stride != want_stride) {
            st = fail(Qwen4expPlanCode::ExpertIndexChecksum, what,
                      "segments[" + std::to_string(i) + "] row_stride 与 ceil(n/256)×144 不符");
            return false;
        }
        if (!r_int("length", length) || !r_int("offset", offset) ||
            length != rows * row_stride || length <= 0 || offset < 0) {
            st = fail(Qwen4expPlanCode::ExpertIndexChecksum, what,
                      "segments[" + std::to_string(i) + "] length != rows×row_stride 或非法");
            return false;
        }
        // C8 静态上限。
        if (n > kNMax || rows > kRowsMax || length > kSegBytesMax) {
            st = fail(Qwen4expPlanCode::ExpertIndexLimit, what,
                      "segments[" + std::to_string(i) + "] 超静态上限");
            return false;
        }
        // C9 段界。
        const Qwen4expShard& sh = shards[static_cast<std::size_t>(shard_index)];
        if (offset + length > static_cast<long long>(sh.bytes)) {
            st = fail(Qwen4expPlanCode::ExpertIndexRange, what,
                      "segments[" + std::to_string(i) + "] 段界超分片大小");
            return false;
        }
        // align_rem 信息性。
        if (!r_int("align_rem", align_rem) || align_rem != offset % page_size) {
            st = fail(Qwen4expPlanCode::ExpertIndexChecksum, what,
                      "segments[" + std::to_string(i) + "].align_rem != offset % page_size");
            return false;
        }
        // C12 校验值字段（只核格式；读字节在运行时做）。
        const JsonValue* cks = row.find("checksum");
        if (cks == nullptr || !cks->is_string() || cks->str.size() != 64) {
            st = fail(Qwen4expPlanCode::ExpertIndexChecksum, what,
                      "segments[" + std::to_string(i) + "].checksum 非 64 位 hex");
            return false;
        }
        // C11 行唯一性 + 顺序。
        long long el = 0, ee = 0, es = 0;
        expected_key(static_cast<long long>(i), el, ee, es);
        if (layer != el || expert != ee || sg != es) {
            st = fail(Qwen4expPlanCode::ExpertIndexRow, what,
                      "segments[" + std::to_string(i) + "] 行序与期望不符");
            return false;
        }
        // C10 段间不重叠（同分片）。
        seg_intervals[static_cast<std::size_t>(shard_index)].push_back(
            {offset, offset + length});
        route_names[static_cast<std::size_t>(shard_index)].push_back(want_tensor);
    }

    // C10 段间不重叠（按分片排序后相邻相交则拒）。
    for (std::size_t si = 0; si < shards.size(); ++si) {
        auto& iv = seg_intervals[si];
        std::sort(iv.begin(), iv.end());
        for (std::size_t k = 1; k < iv.size(); ++k) {
            if (iv[k].first < iv[k - 1].second) {
                st = fail(Qwen4expPlanCode::ExpertIndexOverlap,
                          where + ".segments",
                          "分片 " + std::to_string(si) + " 段区间重叠");
                return false;
            }
        }
    }

    // C10 跨张量不重叠：路由段区间 vs spec.tensors 中其它张量的区间。
    // 其它张量区间 = [data_base+offset, data_base+offset+nbytes)（按分片）。
    for (const Qwen4expTensor& t : tensors) {
        bool route = false;
        if (t.name.rfind("blk.", 0) == 0 &&
            (ends_with(t.name, "_gate_exps.weight") ||
             ends_with(t.name, "_up_exps.weight") ||
             ends_with(t.name, "_down_exps.weight"))) {
            route = true;
        }
        if (route) continue;
        long long si = shard_index_of(t.shard);
        if (si < 0) continue;
        long long os = static_cast<long long>(shards[static_cast<std::size_t>(si)].data_base) +
                       static_cast<long long>(t.offset);
        long long oe = os + static_cast<long long>(t.nbytes);
        for (const auto& iv : seg_intervals[static_cast<std::size_t>(si)]) {
            if (os < iv.second && iv.first < oe) {
                st = fail(Qwen4expPlanCode::ExpertIndexOverlap,
                          where + ".segments",
                          "分片 " + std::to_string(si) + " 段区间与其它张量重叠");
                return false;
            }
        }
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// 小 API
// ---------------------------------------------------------------------------

const char* to_string(Qwen4expPlanCode code) {
    switch (code) {
        case Qwen4expPlanCode::Ok: return "OK";
        case Qwen4expPlanCode::InvalidArgument: return "INVALID_ARGUMENT";
        case Qwen4expPlanCode::IoError: return "IO_ERROR";
        case Qwen4expPlanCode::ParseError: return "PARSE_ERROR";
        case Qwen4expPlanCode::MissingField: return "MISSING_FIELD";
        case Qwen4expPlanCode::UnsupportedArchitecture:
            return "UNSUPPORTED_ARCHITECTURE";
        case Qwen4expPlanCode::LayerConfig: return "LAYER_CONFIG";
        case Qwen4expPlanCode::TensorMissing: return "TENSOR_MISSING";
        case Qwen4expPlanCode::TensorExtra: return "TENSOR_EXTRA";
        case Qwen4expPlanCode::TensorShape: return "TENSOR_SHAPE";
        case Qwen4expPlanCode::TensorBytes: return "TENSOR_BYTES";
        case Qwen4expPlanCode::ExpertIndexMismatch: return "EIA_SPEC_MISMATCH";
        case Qwen4expPlanCode::ExpertIndexShard: return "EIA_SHARD_MISMATCH";
        case Qwen4expPlanCode::ExpertIndexAlignment: return "EIA_BAD_ALIGNMENT";
        case Qwen4expPlanCode::ExpertIndexGeometry: return "EIA_BAD_GEOMETRY";
        case Qwen4expPlanCode::ExpertIndexTensor: return "EIA_BAD_TENSOR";
        case Qwen4expPlanCode::ExpertIndexRange: return "EIA_OUT_OF_RANGE";
        case Qwen4expPlanCode::ExpertIndexOverlap: return "EIA_OVERLAP";
        case Qwen4expPlanCode::ExpertIndexRow: return "EIA_DUPLICATE_ROW";
        case Qwen4expPlanCode::ExpertIndexLimit: return "EIA_KERNEL_LIMIT";
        case Qwen4expPlanCode::ExpertIndexChecksum: return "EIA_BAD_TYPE";
        case Qwen4expPlanCode::ExpertIndexUnknown: return "EIA_UNKNOWN";
    }
    return "UNKNOWN";
}

const char* to_string(Qwen4expLayerKind kind) {
    switch (kind) {
        case Qwen4expLayerKind::Ssm: return "SSM";
        case Qwen4expLayerKind::Ple: return "PLE";
        case Qwen4expLayerKind::Attn: return "ATTN";
    }
    return "UNKNOWN";
}

const char* to_string(Qwen4expTensorCategory category) {
    switch (category) {
        case Qwen4expTensorCategory::Global: return "global";
        case Qwen4expTensorCategory::Hc: return "hc";
        case Qwen4expTensorCategory::Moe: return "moe";
        case Qwen4expTensorCategory::Ssm: return "ssm";
        case Qwen4expTensorCategory::Attn: return "attn";
        case Qwen4expTensorCategory::Indexer: return "indexer";
        case Qwen4expTensorCategory::Ple: return "ple";
    }
    return "unknown";
}

const Qwen4expTensor* Qwen4expLayerDesc::find(std::string_view slot) const {
    for (const Qwen4expTensor& t : tensors) {
        if (t.slot == slot) return &t;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

struct Qwen4expPlanBuilder {
    Qwen4expPlanStatus st;

    bool ok() const { return st.ok(); }
    bool set_fail(Qwen4expPlanCode code, std::string object,
                  std::string message) {
        st = fail(code, std::move(object), std::move(message));
        return false;
    }

    bool read_tensors(const JsonValue& root, std::vector<Qwen4expTensor>& out,
                      std::uint64_t& declared_count) {
        const JsonValue* arr = root.find("tensors");
        if (arr == nullptr || !arr->is_array()) {
            return set_fail(Qwen4expPlanCode::MissingField, "tensors",
                            "必需数组 tensors 缺失或不是数组");
        }
        const JsonValue* cnt = root.find("tensor_count");
        if (cnt == nullptr || !cnt->is_number() || !cnt->is_int ||
            cnt->i < 0) {
            return set_fail(Qwen4expPlanCode::ParseError, "tensor_count",
                            "字段 tensor_count 缺失或不是非负整数");
        }
        declared_count = static_cast<std::uint64_t>(cnt->i);
        if (declared_count != arr->arr.size()) {
            return set_fail(
                Qwen4expPlanCode::TensorExtra, "tensor_count",
                "tensor_count=" + std::to_string(declared_count) +
                    " 与 tensors 数组长度 " + std::to_string(arr->arr.size()) +
                    " 不一致");
        }
        out.reserve(arr->arr.size());
        for (const JsonValue& item : arr->arr) {
            if (!item.is_object()) {
                return set_fail(Qwen4expPlanCode::ParseError, "tensors",
                                "tensors 的元素应为对象");
            }
            Qwen4expTensor t;
            const JsonValue* name = item.find("name");
            if (name == nullptr || !name->is_string() || name->str.empty()) {
                return set_fail(Qwen4expPlanCode::ParseError, "tensors",
                                "tensors 条目缺字符串 name");
            }
            t.name = name->str;
            const JsonValue* dims = item.find("dims");
            if (dims == nullptr || !dims->is_array() || dims->arr.empty()) {
                return set_fail(Qwen4expPlanCode::ParseError, t.name,
                                "张量 " + t.name + " 的 dims 缺失或为空");
            }
            for (const JsonValue& d : dims->arr) {
                if (!d.is_number() || !d.is_int || d.i <= 0) {
                    return set_fail(Qwen4expPlanCode::ParseError, t.name,
                                    "张量 " + t.name + " 的 dims 元素应为正整数");
                }
                t.dims.push_back(static_cast<std::uint64_t>(d.i));
            }
            const JsonValue* type = item.find("type");
            if (type == nullptr || !type->is_string()) {
                return set_fail(Qwen4expPlanCode::ParseError, t.name,
                                "张量 " + t.name + " 的 type 缺失或不是字符串");
            }
            // type_id 上界 30：BF16=30 是当前 GGML 类型表的最大已知类型；
            // 主模型实际只用 12 种（F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/
            // Q4_K/Q5_K/Q6_K/IQ4_NL/BF16），全部 ≤30。未来 GGML 新增类型
            // （类型号 >30）时需同步更新此上界，否则合法 spec 会被误拒。
            const JsonValue* type_id = item.find("type_id");
            if (type_id == nullptr || !type_id->is_number() ||
                !type_id->is_int || type_id->i < 0 || type_id->i > 30) {
                return set_fail(Qwen4expPlanCode::ParseError, t.name,
                                "张量 " + t.name + " 的 type_id 缺失或越界");
            }
            t.dtype = type->str;
            t.type_id = static_cast<std::int32_t>(type_id->i);
            const JsonValue* offset = item.find("offset");
            if (offset == nullptr || !offset->is_number() || !offset->is_int ||
                offset->i < 0) {
                return set_fail(Qwen4expPlanCode::ParseError, t.name,
                                "张量 " + t.name + " 的 offset 缺失或为负");
            }
            t.offset = static_cast<std::uint64_t>(offset->i);
            const JsonValue* nbytes = item.find("nbytes");
            if (nbytes == nullptr || !nbytes->is_number() || !nbytes->is_int ||
                nbytes->i < 0) {
                return set_fail(Qwen4expPlanCode::ParseError, t.name,
                                "张量 " + t.name + " 的 nbytes 缺失或为负");
            }
            t.nbytes = static_cast<std::uint64_t>(nbytes->i);
            const JsonValue* shard = item.find("shard");
            if (shard == nullptr || !shard->is_string() ||
                shard->str.empty()) {
                return set_fail(Qwen4expPlanCode::ParseError, t.name,
                                "张量 " + t.name + " 的 shard 缺失或不是字符串");
            }
            t.shard = shard->str;
            out.push_back(std::move(t));
        }
        return true;
    }

    bool read_shards(const JsonValue& root, std::vector<Qwen4expShard>& out) {
        const JsonValue* arr = root.find("shards");
        if (arr == nullptr || !arr->is_array() || arr->arr.empty()) {
            return set_fail(Qwen4expPlanCode::ParseError, "shards",
                            "必需数组 shards 缺失或为空");
        }
        // 头部事实（header_end/alignment/data_base）只在有 expert_index 段时
        // 才做 C3 校验；本标志让无该段的旧 spec 走原路径、行为逐位不变。
        const bool need_header_facts = root.find("expert_index") != nullptr;
        for (const JsonValue& item : arr->arr) {
            if (!item.is_object()) {
                return set_fail(Qwen4expPlanCode::ParseError, "shards",
                                "shards 的元素应为对象");
            }
            Qwen4expShard s;
            const JsonValue* name = item.find("name");
            if (name == nullptr || !name->is_string() || name->str.empty()) {
                return set_fail(Qwen4expPlanCode::ParseError, "shards",
                                "shards 条目缺字符串 name");
            }
            s.name = name->str;
            const JsonValue* bytes = item.find("bytes");
            if (bytes != nullptr && bytes->is_number() && bytes->is_int &&
                bytes->i >= 0) {
                s.bytes = static_cast<std::uint64_t>(bytes->i);
            }
            const JsonValue* sha = item.find("sha256");
            if (sha != nullptr && sha->is_string()) s.sha256 = sha->str;
            // 头部事实（VC01 附注 C3 校验用）。仅在 spec 带 expert_index 段时
            // 才强制要求并给出确定值；无该段时给生效对齐默认 32、其余缺省 0，
            // 使旧 spec 的 read_shards 结果与改动前逐位一致。
            if (need_header_facts) {
                const JsonValue* he = item.find("header_end");
                if (he == nullptr || !he->is_number() || !he->is_int ||
                    he->i < 0) {
                    return set_fail(Qwen4expPlanCode::ExpertIndexShard,
                                    "shards[" + std::to_string(out.size()) +
                                        "].header_end",
                                    "分片头部事实 header_end 缺失或非负整数");
                }
                s.header_end = static_cast<std::uint64_t>(he->i);
                const JsonValue* al = item.find("alignment");
                if (al == nullptr || !al->is_number() || !al->is_int) {
                    return set_fail(Qwen4expPlanCode::ExpertIndexShard,
                                    "shards[" + std::to_string(out.size()) +
                                        "].alignment",
                                    "分片头部事实 alignment 缺失或不是整数");
                }
                if (al->i > 0) {
                    s.alignment = static_cast<std::uint64_t>(al->i);
                } else if (al->i == 0) {
                    s.alignment = 32;  // 生效值默认 32
                } else {
                    return set_fail(Qwen4expPlanCode::ExpertIndexAlignment,
                                    "shards[" + std::to_string(out.size()) +
                                        "].alignment",
                                    "分片 alignment 为负");
                }
                const JsonValue* db = item.find("data_base");
                if (db == nullptr || !db->is_number() || !db->is_int ||
                    db->i < 0) {
                    return set_fail(Qwen4expPlanCode::ExpertIndexShard,
                                    "shards[" + std::to_string(out.size()) +
                                        "].data_base",
                                    "分片头部事实 data_base 缺失或非负整数");
                }
                s.data_base = static_cast<std::uint64_t>(db->i);
            } else {
                s.alignment = 32;  // 旧 spec 无该键：生效对齐默认 32（不参与校验）
            }
            out.push_back(std::move(s));
        }
        return true;
    }

    bool read_kv(const JsonValue& root, Qwen4expHparams& hp) {
        const JsonValue* kv = root.find("kv");
        if (kv == nullptr || !kv->is_object()) {
            return set_fail(Qwen4expPlanCode::MissingField, "kv",
                            "必需对象 kv 缺失或不是对象");
        }
        if (!read_positive_int(*kv, "block_count", hp.block_count, &st, "kv.") ||
            !read_positive_int(*kv, "embedding_length", hp.n_embd, &st,
                               "kv.") ||
            !read_positive_int(*kv, "head_count", hp.n_head, &st, "kv.") ||
            !read_positive_int(*kv, "head_count_kv", hp.n_head_kv, &st, "kv.") ||
            !read_positive_int(*kv, "head_dim", hp.head_dim, &st, "kv.") ||
            !read_positive_int(*kv, "value_length", hp.value_length, &st,
                               "kv.") ||
            !read_positive_int(*kv, "context_length", hp.context_length, &st,
                               "kv.") ||
            !read_double(*kv, "rms_eps", hp.rms_eps, &st, "kv.") ||
            !read_double(*kv, "rope_freq_base", hp.rope_freq_base, &st, "kv.")) {
            return false;
        }
        const JsonValue* sec = kv->find("rope_sections");
        hp.rope_sections.clear();
        if (sec != nullptr && !sec->is_null()) {
            if (!sec->is_array()) {
                return set_fail(Qwen4expPlanCode::MissingField,
                                "kv.rope_sections",
                                "kv.rope_sections 应为 null 或整数数组");
            }
            for (const JsonValue& item : sec->arr) {
                if (!item.is_number() || !item.is_int) {
                    return set_fail(Qwen4expPlanCode::MissingField,
                                    "kv.rope_sections",
                                    "kv.rope_sections 元素应为整数");
                }
                hp.rope_sections.push_back(static_cast<int>(item.i));
            }
        }
        const JsonValue* tok = root.find("tokenizer");
        if (tok != nullptr && tok->is_object()) {
            const JsonValue* eos = tok->find("eos_id");
            if (eos != nullptr && eos->is_number() && eos->is_int &&
                eos->i >= 0 && eos->i <= std::numeric_limits<int>::max()) {
                hp.eos_id = static_cast<int>(eos->i);
            }
            const JsonValue* ab = tok->find("add_bos");
            if (ab != nullptr && ab->is_bool()) hp.add_bos = ab->b;
            const JsonValue* ae = tok->find("add_eos");
            if (ae != nullptr && ae->is_bool()) hp.add_eos = ae->b;
        }
        return true;
    }

    bool read_qwen4exp(const JsonValue& root, Qwen4expHparams& hp) {
        const JsonValue* q = root.find("qwen4exp");
        if (q == nullptr || !q->is_object()) {
            return set_fail(
                Qwen4expPlanCode::MissingField, "qwen4exp",
                "spec 缺 qwen4exp 段（由 gguf/spec_export.py 对 qwen4exp "
                "导出；旧版导出器不产该段）");
        }
        const std::string p = "qwen4exp.";
        if (!read_positive_int(*q, "hyper_connection_count", hp.hc, &st, p) ||
            !read_positive_int(*q, "hyper_connection_low_rank", hp.hc_lr, &st,
                               p) ||
            !read_positive_int(*q, "expert_count", hp.n_expert, &st, p) ||
            !read_positive_int(*q, "expert_used_count", hp.n_expert_used, &st,
                               p) ||
            !read_positive_int(*q, "expert_feed_forward_length", hp.n_ff_exp,
                               &st, p) ||
            !read_positive_int(*q, "expert_shared_feed_forward_length",
                               hp.n_ff_shexp, &st, p) ||
            !read_positive_int(*q, "embedding_length_per_layer_input",
                               hp.n_embd_per_layer, &st, p) ||
            !read_positive_int(*q, "ssm_conv_kernel", hp.ssm_d_conv, &st, p) ||
            !read_positive_int(*q, "ssm_inner_size", hp.ssm_inner, &st, p) ||
            !read_positive_int(*q, "ssm_state_size", hp.ssm_state, &st, p) ||
            !read_positive_int(*q, "ssm_time_step_rank", hp.ssm_dt_rank, &st,
                               p) ||
            !read_positive_int(*q, "ssm_group_count", hp.ssm_group, &st, p) ||
            !read_positive_int(*q, "indexer_head_count", hp.indexer_head_count,
                               &st, p) ||
            !read_positive_int(*q, "indexer_key_length", hp.indexer_key_length,
                               &st, p) ||
            !read_positive_int(*q, "indexer_top_k", hp.indexer_top_k, &st, p) ||
            !read_positive_int(*q, "ple_ngram_size", hp.ple_ngram_size, &st,
                               p) ||
            !read_positive_int(*q, "ple_heads_per_ngram",
                               hp.ple_heads_per_ngram, &st, p) ||
            !read_positive_int(*q, "ple_conv_kernel", hp.ple_conv_kernel, &st,
                               p) ||
            !read_positive_int(*q, "ple_eos_token_id", hp.ple_eos_token_id,
                               &st, p)) {
            return false;
        }
        if (!read_bool_array(*q, "recurrent_layers", hp.recurrent_layers, &st,
                             p) ||
            !read_int_array(*q, "compress_ratios", hp.compress_ratios, &st,
                            p) ||
            !read_int_array(*q, "ple_layers", hp.ple_layers, &st, p) ||
            !read_optional_long_array(*q, "ple_layer_multipliers",
                                      hp.ple_layer_multipliers, &st, p) ||
            !read_optional_long_array(*q, "ple_head_offsets",
                                      hp.ple_head_offsets, &st, p) ||
            !read_optional_long_array(*q, "ple_head_vocab_sizes",
                                      hp.ple_head_vocab_sizes, &st, p)) {
            return false;
        }
        return true;
    }

    bool derive_and_check(const Qwen4expHparams& hp,
                          const std::vector<std::uint8_t>& recurrent,
                          const std::vector<int>& ratios,
                          std::vector<Qwen4expLayerKind>& kinds) {
        const int n = hp.block_count;
        if (static_cast<int>(recurrent.size()) != n) {
            return set_fail(
                Qwen4expPlanCode::LayerConfig, "qwen4exp.recurrent_layers",
                "qwen4exp.recurrent_layers 长度 " +
                    std::to_string(recurrent.size()) +
                    " 与 kv.block_count " + std::to_string(n) + " 不一致");
        }
        if (static_cast<int>(ratios.size()) != n) {
            return set_fail(
                Qwen4expPlanCode::LayerConfig, "qwen4exp.compress_ratios",
                "qwen4exp.compress_ratios 长度 " +
                    std::to_string(ratios.size()) +
                    " 与 kv.block_count " + std::to_string(n) + " 不一致");
        }
        // ssm 维度自洽：inner_size = state_size × time_step_rank（4096=128×32）。
        if (hp.ssm_inner != hp.ssm_state * hp.ssm_dt_rank) {
            return set_fail(
                Qwen4expPlanCode::LayerConfig, "qwen4exp.ssm_inner_size",
                "ssm.inner_size=" + std::to_string(hp.ssm_inner) +
                    " 应等于 ssm.state_size×ssm.time_step_rank=" +
                    std::to_string(hp.ssm_state) + "×" +
                    std::to_string(hp.ssm_dt_rank) + "=" +
                    std::to_string(hp.ssm_state * hp.ssm_dt_rank));
        }
        std::vector<std::uint8_t> is_ple(static_cast<std::size_t>(n), 0);
        for (int il : hp.ple_layers) {
            if (il < 0 || il >= n) {
                return set_fail(
                    Qwen4expPlanCode::LayerConfig, "qwen4exp.ple_layers",
                    "ple_layers 含越界层号 " + std::to_string(il) +
                        "（block_count=" + std::to_string(n) + "）");
            }
            if (recurrent[static_cast<std::size_t>(il)] == 0) {
                return set_fail(
                    Qwen4expPlanCode::LayerConfig, "blk." + std::to_string(il),
                    "层 " + std::to_string(il) +
                        " 在 ple_layers 里但不是 recurrent 层");
            }
            if (is_ple[static_cast<std::size_t>(il)] != 0) {
                return set_fail(Qwen4expPlanCode::LayerConfig,
                                "qwen4exp.ple_layers",
                                "ple_layers 重复列出层 " + std::to_string(il));
            }
            is_ple[static_cast<std::size_t>(il)] = 1;
        }
        kinds.assign(static_cast<std::size_t>(n), Qwen4expLayerKind::Ssm);
        for (int il = 0; il < n; ++il) {
            const bool rec = recurrent[static_cast<std::size_t>(il)] != 0;
            const int ratio = ratios[static_cast<std::size_t>(il)];
            if (rec && ratio != 0) {
                return set_fail(
                    Qwen4expPlanCode::LayerConfig, "blk." + std::to_string(il),
                    "层 " + std::to_string(il) + " recurrent=true 但 compress_ratio=" +
                        std::to_string(ratio) + "（应为 0）");
            }
            if (!rec && ratio <= 0) {
                return set_fail(
                    Qwen4expPlanCode::LayerConfig, "blk." + std::to_string(il),
                    "层 " + std::to_string(il) +
                        " recurrent=false 但 compress_ratio=" +
                        std::to_string(ratio) + "（应 > 0）");
            }
            if (rec) {
                kinds[static_cast<std::size_t>(il)] =
                    is_ple[static_cast<std::size_t>(il)] != 0
                        ? Qwen4expLayerKind::Ple
                        : Qwen4expLayerKind::Ssm;
            } else {
                kinds[static_cast<std::size_t>(il)] = Qwen4expLayerKind::Attn;
            }
        }
        return true;
    }

    // 把一层的期望槽位表按次序拼出来（common 14 → kind 专属 → PLE 额外 6）。
    std::vector<ExpectedSlot> expected_slots_for(
        int il, Qwen4expLayerKind kind, const Qwen4expHparams& hp) const {
        std::vector<ExpectedSlot> out;
        auto add = [&](const SlotDef& def) {
            ExpectedSlot e;
            e.def = def;
            e.full_name = "blk." + std::to_string(il) + "." + def.suffix;
            e.dims = resolve_dims(def.pattern, hp);
            out.push_back(std::move(e));
        };
        for (const SlotDef& d : kCommonSlots) add(d);
        if (kind == Qwen4expLayerKind::Attn) {
            for (const SlotDef& d : kAttnSlots) add(d);
        } else {
            for (const SlotDef& d : kSsmSlots) add(d);
            if (kind == Qwen4expLayerKind::Ple) {
                for (const SlotDef& d : kPleSlots) add(d);
            }
        }
        return out;
    }

    bool build(const JsonValue& root, Qwen4expPlan& plan,
               const std::string& spec_text) {
        if (!root.is_object()) {
            return set_fail(Qwen4expPlanCode::ParseError, "spec",
                            "spec 根应为 JSON 对象");
        }
        Qwen4expHparams hp;
        // spec_version 固定 1（F 的 compiler/ir.cpp:635、engine/dense.cpp:1002
        // 都要求 1；qwen4exp 段是顶层可选扩展，不改既有字段语义）。
        const JsonValue* ver = root.find("spec_version");
        if (ver == nullptr || !ver->is_number() || !ver->is_int || ver->i != 1) {
            return set_fail(Qwen4expPlanCode::ParseError, "spec_version",
                            "spec_version 必须是 1");
        }
        hp.spec_version = 1;
        const JsonValue* arch = root.find("architecture");
        if (arch == nullptr || !arch->is_string() || arch->str.empty()) {
            return set_fail(Qwen4expPlanCode::MissingField, "architecture",
                            "字段 architecture 缺失或不是字符串");
        }
        hp.architecture = arch->str;
        if (hp.architecture != "qwen4exp") {
            return set_fail(Qwen4expPlanCode::UnsupportedArchitecture,
                            "architecture",
                            "只支持 qwen4exp 架构，实为 " + hp.architecture);
        }
        // VC01：expert_index 附注的 C1–C11 校验放在 shards/tensors 读入之后（C3
        // 交叉核对分片头部事实、C5/C10 交叉核对 spec 张量）。段缺失=非错误回退；
        // 段存在但任一校验不过=明确拒收。
        bool has_expert_index = root.find("expert_index") != nullptr;
        const JsonValue* label = root.find("model_label");
        if (label != nullptr && label->is_string()) hp.model_label = label->str;
        if (!read_shards(root, hp.shards)) return false;
        if (!read_kv(root, hp)) return false;
        if (!read_qwen4exp(root, hp)) return false;

        std::vector<Qwen4expLayerKind> kinds;
        if (!derive_and_check(hp, hp.recurrent_layers, hp.compress_ratios,
                              kinds)) {
            return false;
        }
        hp.hc_dim = hp.hc * hp.n_embd;
        hp.hc_fused = hp.hc_lr + hp.hc;
        hp.ssm_key_dim = hp.ssm_state * hp.ssm_group;
        hp.ssm_value_dim = hp.ssm_inner;
        hp.ssm_conv_dim = 2 * hp.ssm_key_dim + hp.ssm_value_dim;
        hp.ssm_qkv_gate_dim = hp.ssm_conv_dim + hp.ssm_value_dim;

        std::vector<Qwen4expTensor> tensors;
        std::uint64_t declared_count = 0;
        if (!read_tensors(root, tensors, declared_count)) return false;

        // 重名张量直接拒收。
        {
            std::vector<std::string> names;
            names.reserve(tensors.size());
            for (const Qwen4expTensor& t : tensors) names.push_back(t.name);
            std::sort(names.begin(), names.end());
            for (std::size_t k = 1; k < names.size(); ++k) {
                if (names[k] == names[k - 1]) {
                    return set_fail(Qwen4expPlanCode::TensorExtra, names[k],
                                    "张量 " + names[k] + " 在 spec 里出现多次");
                }
            }
        }

        // VC01：expert_index 附注 C1–C11（需 shards/tensors 已读入）。
        if (has_expert_index) {
            Qwen4expExpertIndexAnnotation annotation;
            if (!parse_expert_index_annotation(root, spec_text, hp.shards,
                                               tensors, annotation, st)) {
                return false;
            }
            plan.expert_index_annotation_ = annotation;
        }

        // 先定位 token_embd.weight / per_layer_token_embd.weight 以取出
        // n_vocab / ple_rows（kv 没有这两个字段）。
        const Qwen4expTensor* tok = nullptr;
        const Qwen4expTensor* ple_tab = nullptr;
        for (const Qwen4expTensor& t : tensors) {
            if (t.name == "token_embd.weight") tok = &t;
            if (t.name == "per_layer_token_embd.weight") ple_tab = &t;
        }
        if (tok == nullptr) {
            return set_fail(Qwen4expPlanCode::TensorMissing, "token_embd.weight",
                            "全局张量 token_embd.weight 缺失（n_vocab 由它的"
                            "第二维取出）");
        }
        if (tok->dims.size() != 2) {
            return set_fail(
                Qwen4expPlanCode::TensorShape, "token_embd.weight",
                "全局张量 token_embd.weight dims 不符：期望 [n_embd, n_vocab]，"
                "实际 " + dims_to_string(tok->dims));
        }
        hp.n_vocab = tok->dims[1];
        if (ple_tab != nullptr) {
            if (ple_tab->dims.size() != 2) {
                return set_fail(
                    Qwen4expPlanCode::TensorShape,
                    "per_layer_token_embd.weight",
                    "全局张量 per_layer_token_embd.weight dims 不符：期望 "
                    "[n_embd_per_layer, ple_rows]，实际 " +
                        dims_to_string(ple_tab->dims));
            }
            hp.ple_rows = ple_tab->dims[1];
        } else {
            return set_fail(Qwen4expPlanCode::TensorMissing,
                            "per_layer_token_embd.weight",
                            "全局张量 per_layer_token_embd.weight 缺失（PLE 表）");
        }

        // 分片名 → 索引。
        auto shard_index_of = [&](const std::string& shard,
                                  std::uint32_t& idx) -> bool {
            for (std::size_t k = 0; k < hp.shards.size(); ++k) {
                if (hp.shards[k].name == shard) {
                    idx = static_cast<std::uint32_t>(k);
                    return true;
                }
            }
            return false;
        };

        // 建期望槽位表（全局 + 每层）。
        std::vector<std::vector<ExpectedSlot>> layer_expected(
            static_cast<std::size_t>(hp.block_count));
        std::size_t expected_total = 0;
        for (int il = 0; il < hp.block_count; ++il) {
            layer_expected[static_cast<std::size_t>(il)] =
                expected_slots_for(il, kinds[static_cast<std::size_t>(il)], hp);
            expected_total +=
                layer_expected[static_cast<std::size_t>(il)].size();
        }
        expected_total += sizeof(kGlobalSlots) / sizeof(kGlobalSlots[0]);

        // 全局槽位期望。
        std::vector<ExpectedSlot> global_expected;
        for (const SlotDef& d : kGlobalSlots) {
            ExpectedSlot e;
            e.def = d;
            e.full_name = d.suffix;
            e.dims = resolve_dims(d.pattern, hp);
            global_expected.push_back(std::move(e));
        }

        // 槽位命中表：层槽位 → 找到的张量（nullptr = 尚未命中）。
        std::vector<std::vector<const Qwen4expTensor*>> found_layer(
            static_cast<std::size_t>(hp.block_count));
        for (int il = 0; il < hp.block_count; ++il) {
            found_layer[static_cast<std::size_t>(il)].assign(
                layer_expected[static_cast<std::size_t>(il)].size(), nullptr);
        }
        auto locate_global = [&](const std::string& name) -> long long {
            for (std::size_t k = 0; k < global_expected.size(); ++k) {
                if (global_expected[k].full_name == name) {
                    return static_cast<long long>(k);
                }
            }
            return -1;
        };
        auto locate_layer_slot = [&](int il, const std::string& suffix)
            -> long long {
            const auto& ex = layer_expected[static_cast<std::size_t>(il)];
            for (std::size_t k = 0; k < ex.size(); ++k) {
                if (suffix == ex[k].def.suffix) {
                    return static_cast<long long>(k);
                }
            }
            return -1;
        };

        // 逐张量归类：全局 → 全局槽位；blk.<il>.<suffix> → 层槽位；
        // 认不出的 → TensorExtra（带层号）。层槽位存到 found_layer，
        // 全局槽位存到 ordered_global，顺序由后面按期望表重建。
        std::vector<const Qwen4expTensor*> ordered_global(
            global_expected.size(), nullptr);
        for (const Qwen4expTensor& t : tensors) {
            int il = -1;
            std::string suffix;
            if (split_blk_name(t.name, il, suffix)) {
                if (il < 0 || il >= hp.block_count) {
                    return set_fail(Qwen4expPlanCode::TensorExtra, t.name,
                                    "张量 " + t.name + " 的层号 " +
                                        std::to_string(il) +
                                        " 越界（block_count=" +
                                        std::to_string(hp.block_count) + "）");
                }
                const long long k = locate_layer_slot(il, suffix);
                if (k < 0) {
                    return set_fail(
                        Qwen4expPlanCode::TensorExtra, t.name,
                        "层 " + std::to_string(il) + " 出现语义表之外的张量 " +
                            t.name);
                }
                auto& slot = found_layer[static_cast<std::size_t>(il)]
                                             [static_cast<std::size_t>(k)];
                if (slot != nullptr) {
                    return set_fail(
                        Qwen4expPlanCode::TensorExtra, t.name,
                        "层 " + std::to_string(il) + " 的槽位被重复使用：" +
                            t.name);
                }
                slot = &t;
                continue;
            }
            const long long g = locate_global(t.name);
            if (g < 0) {
                return set_fail(Qwen4expPlanCode::TensorExtra, t.name,
                                "全局张量 " + t.name + " 不在语义表里");
            }
            if (ordered_global[static_cast<std::size_t>(g)] != nullptr) {
                return set_fail(Qwen4expPlanCode::TensorExtra, t.name,
                                "全局槽位被重复使用：" + t.name);
            }
            ordered_global[static_cast<std::size_t>(g)] = &t;
        }

        // 分片存在性：全部张量都要对上一个分片。
        for (const Qwen4expTensor& t : tensors) {
            std::uint32_t idx = 0;
            if (!shard_index_of(t.shard, idx)) {
                return set_fail(
                    Qwen4expPlanCode::TensorBytes, t.name,
                    "张量 " + t.name + " 的分片 " + t.shard +
                        " 不在 spec.shards 列表");
            }
        }

        // 建 plan 的全局条目并按期望表校验 dims/nbytes/shard。
        std::vector<Qwen4expTensor> globals;
        globals.reserve(global_expected.size());
        for (std::size_t k = 0; k < global_expected.size(); ++k) {
            const ExpectedSlot& ex = global_expected[k];
            const Qwen4expTensor* t = ordered_global[k];
            if (t == nullptr) {
                return set_fail(
                    Qwen4expPlanCode::TensorMissing, ex.full_name,
                    "全局张量 " + ex.full_name + " 缺失（槽位 " +
                        ex.def.slot + "）");
            }
            if (t->dims != ex.dims) {
                return set_fail(
                    Qwen4expPlanCode::TensorShape, t->name,
                    "全局张量 " + t->name + " dims 不符：期望 " +
                        dims_to_string(ex.dims) + "，实际 " +
                        dims_to_string(t->dims));
            }
            std::uint64_t want = 0;
            if (ggml_nbytes(t->dims, t->type_id, want) && want != t->nbytes) {
                return set_fail(
                    Qwen4expPlanCode::TensorBytes, t->name,
                    "全局张量 " + t->name + " nbytes 不符：期望 " +
                        std::to_string(want) + "（dims " +
                        dims_to_string(t->dims) + " / type_id " +
                        std::to_string(t->type_id) + "），实际 " +
                        std::to_string(t->nbytes));
            }
            Qwen4expTensor out = *t;
            out.slot = ex.def.slot;
            out.category = ex.def.category;
            shard_index_of(out.shard, out.shard_index);
            globals.push_back(std::move(out));
        }

        // 每层：按期望表逐槽位找张量、校验，再按期望表次序列出。
        std::vector<Qwen4expLayerDesc> layers;
        layers.reserve(static_cast<std::size_t>(hp.block_count));
        for (int il = 0; il < hp.block_count; ++il) {
            Qwen4expLayerDesc ld;
            ld.index = il;
            ld.kind = kinds[static_cast<std::size_t>(il)];
            const auto& ex = layer_expected[static_cast<std::size_t>(il)];
            const auto& found =
                found_layer[static_cast<std::size_t>(il)];
            ld.tensors.reserve(ex.size());
            for (std::size_t k = 0; k < ex.size(); ++k) {
                const Qwen4expTensor* t = found[k];
                if (t == nullptr) {
                    return set_fail(
                        Qwen4expPlanCode::TensorMissing, ex[k].full_name,
                        "层 " + std::to_string(il) + " 缺少张量 " +
                            ex[k].full_name + "（槽位 " + ex[k].def.slot +
                            "，层型 " + to_string(ld.kind) + "）");
                }
                if (t->dims != ex[k].dims) {
                    return set_fail(
                        Qwen4expPlanCode::TensorShape, t->name,
                        "层 " + std::to_string(il) + " 张量 " + t->name +
                            " dims 不符：期望 " + dims_to_string(ex[k].dims) +
                            "，实际 " + dims_to_string(t->dims));
                }
                std::uint64_t want = 0;
                if (ggml_nbytes(t->dims, t->type_id, want) &&
                    want != t->nbytes) {
                    return set_fail(
                        Qwen4expPlanCode::TensorBytes, t->name,
                        "层 " + std::to_string(il) + " 张量 " + t->name +
                            " nbytes 不符：期望 " + std::to_string(want) +
                            "（dims " + dims_to_string(t->dims) +
                            " / type_id " + std::to_string(t->type_id) +
                            "），实际 " + std::to_string(t->nbytes));
                }
                Qwen4expTensor out = *t;
                out.slot = ex[k].def.slot;
                out.category = ex[k].def.category;
                shard_index_of(out.shard, out.shard_index);
                ld.tensors.push_back(std::move(out));
            }
            layers.push_back(std::move(ld));
        }

        // 总数核对：spec 张量数 == 期望总数（按 block_count + 层型现算）。
        if (tensors.size() != expected_total ||
            declared_count != expected_total) {
            return set_fail(
                Qwen4expPlanCode::TensorExtra, "tensor_count",
                "张量总数不符：spec 声明 " + std::to_string(declared_count) +
                    "、数组长度 " + std::to_string(tensors.size()) +
                    "，按 block_count=" + std::to_string(hp.block_count) +
                    " 与层型表期望 " + std::to_string(expected_total) +
                    "（全局 6 + 每层 14 共有 + SSM 7 / ATTN 10 + PLE 额外 6）");
        }

        // 写入 plan（只在全部通过后改）。
        plan.hp_ = std::move(hp);
        plan.globals_ = std::move(globals);
        plan.layers_ = std::move(layers);
        plan.tensor_count_ = declared_count;
        plan.flat_.clear();
        plan.flat_.reserve(plan.tensor_count_);
        for (const Qwen4expTensor& t : plan.globals_) {
            plan.flat_.push_back(Qwen4expPlan::FlatRef{&t});
        }
        for (const Qwen4expLayerDesc& ld : plan.layers_) {
            for (const Qwen4expTensor& t : ld.tensors) {
                plan.flat_.push_back(Qwen4expPlan::FlatRef{&t});
            }
        }
        plan.name_index_.clear();
        plan.name_index_.reserve(plan.flat_.size());
        for (std::size_t k = 0; k < plan.flat_.size(); ++k) {
            plan.name_index_.emplace_back(plan.flat_[k].tensor->name, k);
        }
        std::sort(plan.name_index_.begin(), plan.name_index_.end());
        return true;
    }
};

// ---------------------------------------------------------------------------
// Qwen4expPlan 公开入口
// ---------------------------------------------------------------------------

Qwen4expPlanStatus Qwen4expPlan::load(const std::string& spec_path,
                                      Qwen4expPlan& out) {
    if (spec_path.empty()) {
        return fail(Qwen4expPlanCode::InvalidArgument, "spec_path",
                    "spec_path 为空");
    }
    std::ifstream in(spec_path, std::ios::binary);
    if (!in) {
        return fail(Qwen4expPlanCode::IoError, spec_path,
                    "打开 spec.json 失败：" + spec_path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) {
        return fail(Qwen4expPlanCode::IoError, spec_path,
                    "读取 spec.json 失败：" + spec_path);
    }
    return parse(ss.str(), out);
}

Qwen4expPlanStatus Qwen4expPlan::parse(const std::string& json_text,
                                       Qwen4expPlan& out) {
    if (json_text.empty()) {
        return fail(Qwen4expPlanCode::InvalidArgument, "spec",
                    "spec JSON 文本为空");
    }
    JsonValue root;
    std::string err;
    JsonParser parser(json_text);
    if (!parser.parse(root, err)) {
        return fail(Qwen4expPlanCode::ParseError, "spec", err);
    }
    Qwen4expPlanBuilder builder;
    if (!builder.build(root, out, json_text)) return builder.st;
    return Qwen4expPlanStatus{};
}

const Qwen4expLayerDesc& Qwen4expPlan::layer(int il) const {
    if (il < 0 || il >= static_cast<int>(layers_.size())) {
        throw std::out_of_range("Qwen4expPlan::layer 层号越界: " +
                                std::to_string(il));
    }
    return layers_[static_cast<std::size_t>(il)];
}

Qwen4expLayerKind Qwen4expPlan::layer_kind(int il) const {
    return layer(il).kind;
}

int Qwen4expPlan::count_kind(Qwen4expLayerKind kind) const {
    int n = 0;
    for (const Qwen4expLayerDesc& ld : layers_) {
        if (ld.kind == kind) ++n;
    }
    return n;
}

const Qwen4expTensor* Qwen4expPlan::find_tensor(std::string_view name) const {
    auto it = std::lower_bound(
        name_index_.begin(), name_index_.end(), name,
        [](const std::pair<std::string, std::size_t>& kv,
           std::string_view key) { return std::string_view(kv.first) < key; });
    if (it == name_index_.end() || it->first != name) return nullptr;
    return flat_[it->second].tensor;
}

const Qwen4expTensor* Qwen4expPlan::find_slot(int il,
                                              std::string_view slot) const {
    if (il < 0 || il >= static_cast<int>(layers_.size())) return nullptr;
    return layers_[static_cast<std::size_t>(il)].find(slot);
}

const Qwen4expTensor* Qwen4expPlan::find_global(
    std::string_view name) const {
    for (const Qwen4expTensor& t : globals_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

std::vector<const Qwen4expTensor*> Qwen4expPlan::tensors_by_category(
    Qwen4expTensorCategory category) const {
    std::vector<const Qwen4expTensor*> out;
    if (category == Qwen4expTensorCategory::Global) {
        for (const Qwen4expTensor& t : globals_) out.push_back(&t);
        return out;
    }
    for (const Qwen4expLayerDesc& ld : layers_) {
        for (const Qwen4expTensor& t : ld.tensors) {
            if (t.category == category) out.push_back(&t);
        }
    }
    return out;
}

}  // namespace engine
