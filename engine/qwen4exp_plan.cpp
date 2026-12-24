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

    bool build(const JsonValue& root, Qwen4expPlan& plan) {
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
    if (!builder.build(root, out)) return builder.st;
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
