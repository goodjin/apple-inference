// engine/qwen4exp_autotune.cpp —— K04 autotune 实现（见头文件契约）。
//
// 纯标准库 + qwen4exp_tune（开关命名/组合类型/tuneFileMd5）；无 Metal / 无运行时依赖，
// 便于纯 CPU 自测（k04_autotune_selftest）。JSON 读写是自包含最小实现（照 H07 tune
// 的解析口径：严格拒收未知键/重复键/非法值）。
#include "qwen4exp_autotune.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

namespace engine {
namespace {

// ---------------------------------------------------------------------------
// 最小 JSON 读写（标准库；只覆盖场景表用到的子集，严格拒收语法错误）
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
        skipWs();
        if (!parseValue(out, 0, err)) return false;
        skipWs();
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

    void skipWs() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parseValue(JsonValue& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "JSON 嵌套过深";
            return false;
        }
        skipWs();
        if (pos_ >= s_.size()) {
            err = "JSON 提前结束";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') return parseObject(out, depth, err);
        if (c == '[') return parseArray(out, depth, err);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parseString(out.str, err);
        }
        if (c == 't') return literal("true", out, JsonValue::Type::Bool, true, err);
        if (c == 'f') return literal("false", out, JsonValue::Type::Bool, false, err);
        if (c == 'n') return literal("null", out, JsonValue::Type::Null, false, err);
        if (c == '-' || (c >= '0' && c <= '9')) return parseNumber(out, err);
        err = std::string("JSON 非法字符 '") + c + "'（偏移 " + std::to_string(pos_) + "）";
        return false;
    }

    bool literal(std::string_view lit, JsonValue& out, JsonValue::Type type, bool b,
                 std::string& err) {
        if (s_.compare(pos_, lit.size(), lit) != 0) {
            err = "JSON 非法字面量（偏移 " + std::to_string(pos_) + "）";
            return false;
        }
        pos_ += lit.size();
        out.type = type;
        out.b = b;
        return true;
    }

    bool parseObject(JsonValue& out, int depth, std::string& err) {
        out.type = JsonValue::Type::Object;
        ++pos_;  // '{'
        skipWs();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skipWs();
            if (pos_ >= s_.size() || s_[pos_] != '"') {
                err = "JSON 对象键应为字符串（偏移 " + std::to_string(pos_) + "）";
                return false;
            }
            std::string key;
            if (!parseString(key, err)) return false;
            for (const auto& kv : out.obj) {
                if (kv.first == key) {
                    err = "JSON 对象键重复: '" + key + "'";
                    return false;
                }
            }
            skipWs();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "JSON 对象缺少 ':'（偏移 " + std::to_string(pos_) + "）";
                return false;
            }
            ++pos_;
            JsonValue v;
            if (!parseValue(v, depth + 1, err)) return false;
            out.obj.emplace_back(std::move(key), std::move(v));
            skipWs();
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
            err = "JSON 对象缺少 ',' 或 '}'（偏移 " + std::to_string(pos_) + "）";
            return false;
        }
    }

    bool parseArray(JsonValue& out, int depth, std::string& err) {
        out.type = JsonValue::Type::Array;
        ++pos_;  // '['
        skipWs();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonValue v;
            if (!parseValue(v, depth + 1, err)) return false;
            out.arr.push_back(std::move(v));
            skipWs();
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
            err = "JSON 数组缺少 ',' 或 ']'（偏移 " + std::to_string(pos_) + "）";
            return false;
        }
    }

    static void appendUtf8(std::string& out, unsigned cp) {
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

    bool hex4(unsigned* out, std::string& err) {
        if (pos_ + 4 > s_.size()) {
            err = "JSON \\u 转义不完整";
            return false;
        }
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[pos_ + k];
            unsigned d = 0;
            if (c >= '0' && c <= '9') d = static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<unsigned>(c - 'A' + 10);
            else {
                err = "JSON \\u 转义含非法十六进制字符";
                return false;
            }
            v = (v << 4) | d;
        }
        pos_ += 4;
        *out = v;
        return true;
    }

    bool parseString(std::string& out, std::string& err) {
        out.clear();
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "JSON 字符串应以 '\"' 开头（偏移 " + std::to_string(pos_) + "）";
            return false;
        }
        ++pos_;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) {
                err = "JSON 字符串含未转义控制字符（偏移 " + std::to_string(pos_ - 1) + "）";
                return false;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) {
                err = "JSON 字符串转义不完整";
                return false;
            }
            const char e = s_[pos_++];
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
                    if (!hex4(&cp, err)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                            err = "JSON \\u 代理对不完整";
                            return false;
                        }
                        pos_ += 2;
                        unsigned lo = 0;
                        if (!hex4(&lo, err)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) {
                            err = "JSON \\u 低代理非法";
                            return false;
                        }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        err = "JSON \\u 孤立低代理";
                        return false;
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default:
                    err = std::string("JSON 非法转义 '\\") + e + "'";
                    return false;
            }
        }
        err = "JSON 字符串未闭合";
        return false;
    }

    bool parseNumber(JsonValue& out, std::string& err) {
        const std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            err = "JSON 数字非法（偏移 " + std::to_string(start) + "）";
            return false;
        }
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        bool isInt = true;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            isInt = false;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err = "JSON 数字小数点后缺数字（偏移 " + std::to_string(start) + "）";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            isInt = false;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err = "JSON 指数缺数字（偏移 " + std::to_string(start) + "）";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        const std::string text = s_.substr(start, pos_ - start);
        out.type = JsonValue::Type::Number;
        out.num = std::strtod(text.c_str(), nullptr);
        out.is_int = false;
        if (isInt) {
            errno = 0;
            char* end = nullptr;
            const long long v = std::strtoll(text.c_str(), &end, 10);
            if (errno == 0 && end != nullptr && *end == '\0') {
                out.i = v;
                out.is_int = true;
            }
        }
        return true;
    }
};

void jsonEscape(std::string& out, std::string_view s) {
    out.push_back('"');
    for (const unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

std::string jsonQuote(std::string_view s) {
    std::string out;
    jsonEscape(out, s);
    return out;
}

bool fail(std::string* error, const std::string& msg) {
    if (error != nullptr) *error = msg;
    return false;
}

bool parseIntField(const JsonValue& v, long long lo, long long hi, long long* out,
                   const std::string& what, std::string* error) {
    if (v.type != JsonValue::Type::Number || !v.is_int) {
        return fail(error, what + " 应为整数");
    }
    if (v.i < lo || v.i > hi) {
        return fail(error, what + " 超出范围 [" + std::to_string(lo) + ", " + std::to_string(hi) +
                               "]（实际 " + std::to_string(v.i) + "）");
    }
    *out = v.i;
    return true;
}

bool parseStringField(const JsonValue& v, std::string* out, const std::string& what,
                      std::string* error) {
    if (v.type != JsonValue::Type::String) return fail(error, what + " 应为字符串");
    *out = v.str;
    return true;
}

// 只允许 allowed 中列出的键；未知键 → 拒收（防拼写错误静默走默认值）。
bool checkKeys(const JsonValue& obj, std::initializer_list<const char*> allowed,
               const std::string& where, std::string* error) {
    for (const auto& kv : obj.obj) {
        bool ok = false;
        for (const char* a : allowed) {
            if (kv.first == a) {
                ok = true;
                break;
            }
        }
        if (!ok) return fail(error, where + " 含未知字段 '" + kv.first + "'");
    }
    return true;
}

std::string joinStrings(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i != 0) out += sep;
        out += v[i];
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// env 开关
// ---------------------------------------------------------------------------

bool autotuneEnvFlag(const char* name) {
    if (name == nullptr) return false;
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

bool forceBaselineFromEnv() { return autotuneEnvFlag(kAutotuneForceBaselineEnv); }

// ---------------------------------------------------------------------------
// 场景维度
// ---------------------------------------------------------------------------

const char* autotunePhaseName(AutotunePhase v) {
    return v == AutotunePhase::Cold ? "cold" : "warm";
}
const char* autotuneMemoryName(AutotuneMemory v) {
    return v == AutotuneMemory::Low ? "low" : "high";
}
const char* autotuneFingerprintName(AutotuneFpState v) {
    return v == AutotuneFpState::Match ? "match" : "mismatch";
}
const char* autotuneLoadName(AutotuneLoad v) { return v == AutotuneLoad::Low ? "low" : "high"; }

bool autotunePhaseFromName(std::string_view s, AutotunePhase* out) {
    if (s == "cold") {
        *out = AutotunePhase::Cold;
        return true;
    }
    if (s == "warm") {
        *out = AutotunePhase::Warm;
        return true;
    }
    return false;
}
bool autotuneMemoryFromName(std::string_view s, AutotuneMemory* out) {
    if (s == "low") {
        *out = AutotuneMemory::Low;
        return true;
    }
    if (s == "high") {
        *out = AutotuneMemory::High;
        return true;
    }
    return false;
}
bool autotuneFingerprintFromName(std::string_view s, AutotuneFpState* out) {
    if (s == "match") {
        *out = AutotuneFpState::Match;
        return true;
    }
    if (s == "mismatch") {
        *out = AutotuneFpState::Mismatch;
        return true;
    }
    return false;
}
bool autotuneLoadFromName(std::string_view s, AutotuneLoad* out) {
    if (s == "low") {
        *out = AutotuneLoad::Low;
        return true;
    }
    if (s == "high") {
        *out = AutotuneLoad::High;
        return true;
    }
    return false;
}

int AutotuneScenario::index() const {
    return static_cast<int>(phase) * 8 + static_cast<int>(memory) * 4 +
           static_cast<int>(fingerprint) * 2 + static_cast<int>(load);
}

std::string autotuneScenarioKey(const AutotuneScenario& s) {
    return std::string("phase=") + autotunePhaseName(s.phase) + ";mem=" +
           autotuneMemoryName(s.memory) + ";fp=" + autotuneFingerprintName(s.fingerprint) +
           ";load=" + autotuneLoadName(s.load);
}

bool autotuneScenarioFromKey(std::string_view key, AutotuneScenario* out) {
    // 规范写法只认一种：phase=<v>;mem=<v>;fp=<v>;load=<v>（顺序固定，值合法）。
    struct Part {
        std::string_view name;
        std::string_view value;
    };
    std::array<Part, 4> parts{};
    std::size_t start = 0;
    int n = 0;
    while (true) {
        const std::size_t pos = key.find(';', start);
        const std::string_view item =
            pos == std::string_view::npos ? key.substr(start) : key.substr(start, pos - start);
        if (n >= 4) return false;
        const std::size_t eq = item.find('=');
        if (eq == std::string_view::npos || eq == 0 || eq + 1 >= item.size()) return false;
        parts[static_cast<std::size_t>(n)] = Part{item.substr(0, eq), item.substr(eq + 1)};
        ++n;
        if (pos == std::string_view::npos) break;
        start = pos + 1;
    }
    if (n != 4) return false;
    if (parts[0].name != "phase" || parts[1].name != "mem" || parts[2].name != "fp" ||
        parts[3].name != "load") {
        return false;
    }
    AutotuneScenario s;
    if (!autotunePhaseFromName(parts[0].value, &s.phase)) return false;
    if (!autotuneMemoryFromName(parts[1].value, &s.memory)) return false;
    if (!autotuneFingerprintFromName(parts[2].value, &s.fingerprint)) return false;
    if (!autotuneLoadFromName(parts[3].value, &s.load)) return false;
    *out = s;
    return true;
}

AutotuneScenario autotuneScenarioAtIndex(int index) {
    AutotuneScenario s;
    if (index < 0 || index >= kAutotuneDimCount) return s;
    s.phase = (index & 8) != 0 ? AutotunePhase::Warm : AutotunePhase::Cold;
    s.memory = (index & 4) != 0 ? AutotuneMemory::High : AutotuneMemory::Low;
    s.fingerprint = (index & 2) != 0 ? AutotuneFpState::Mismatch : AutotuneFpState::Match;
    s.load = (index & 1) != 0 ? AutotuneLoad::High : AutotuneLoad::Low;
    return s;
}

// ---------------------------------------------------------------------------
// 检测器
// ---------------------------------------------------------------------------

AutotuneScenario detectAutotuneScenario(const AutotuneObservation& obs,
                                        const AutotuneThresholds& th) {
    AutotuneScenario s;
    s.phase = obs.first_request_completed ? AutotunePhase::Warm : AutotunePhase::Cold;
    bool highMem = false;
    if (obs.quota_bytes > 0) {
        const double ratio =
            static_cast<double>(obs.pool_live_bytes) / static_cast<double>(obs.quota_bytes);
        highMem = ratio >= th.pressure_high_ratio;
    }
    s.memory = highMem ? AutotuneMemory::High : AutotuneMemory::Low;
    s.fingerprint = obs.fingerprint_match ? AutotuneFpState::Match
                                          : AutotuneFpState::Mismatch;
    s.load = obs.load1 >= th.load_high ? AutotuneLoad::High : AutotuneLoad::Low;
    return s;
}

// ---------------------------------------------------------------------------
// 配置值 / 守卫
// ---------------------------------------------------------------------------

AutotuneConfig autotuneBaselineConfig() {
    AutotuneConfig c;
    c.has_combo = true;
    c.combo = tuneComboAllOff();
    c.has_min_tokens = true;
    c.min_tokens = 0;
    c.has_serve = true;
    c.max_concurrent = 2;
    c.max_queue = 8;
    c.has_j03 = true;
    c.j03_evict = false;
    c.j03_pressure = false;
    c.has_draft = true;
    c.draft_source = "off";
    return c;
}

bool autotuneDraftSourceValid(std::string_view s) {
    return s == "off" || s == "lookup" || s == "mtp" || s == "dflash" || s == "adaptive";
}

std::vector<AutotuneRepair> autotuneRepairConfig(AutotuneConfig* cfg) {
    std::vector<AutotuneRepair> repairs;
    if (cfg == nullptr) return repairs;
    const int h02 = static_cast<int>(TuneSwitch::H02Pack);
    const int h04 = static_cast<int>(TuneSwitch::H04Simdgroup);
    const int h05 = static_cast<int>(TuneSwitch::H05Batch);
    const int h06 = static_cast<int>(TuneSwitch::H06Group);
    // R1：H06 需要 H02 或 H05（runtime/h06_switch.hpp 卡层守卫）。
    if (cfg->combo[h06] != 0 && cfg->combo[h02] == 0 && cfg->combo[h05] == 0) {
        cfg->combo[h06] = 0;
        repairs.push_back(AutotuneRepair{
            "R1", "H06_GROUP=1 需要 H02_PACK=1 或 H05_BATCH=1（h06_switch.hpp 卡层守卫）→ H06_GROUP=0"});
    }
    // R2：H04+H05 且无 H06 = H07 禁用变慢组合（H04 分支先于 H05 合批，MoE 退回逐 slot）。
    if (cfg->combo[h04] != 0 && cfg->combo[h05] != 0 && cfg->combo[h06] == 0) {
        cfg->combo[h04] = 0;
        repairs.push_back(AutotuneRepair{
            "R2", "H04_SIMDGROUP=1 + H05_BATCH=1 且 H06_GROUP=0：H07 禁用变慢组合 → H04_SIMDGROUP=0"});
    }
    // R3：J03 压力降级以驱逐为前提（qwen4exp_evict.cpp pressure_on = evict_on && pressure）。
    if (cfg->j03_pressure && !cfg->j03_evict) {
        cfg->j03_pressure = false;
        repairs.push_back(AutotuneRepair{
            "R3", "J03_PRESSURE=1 需要 J03_EVICT=1（压力降级挂在驱逐器上）→ J03_PRESSURE=0"});
    }
    return repairs;
}

// ---------------------------------------------------------------------------
// 联合指纹
// ---------------------------------------------------------------------------

bool autotuneIsMd5Hex(std::string_view s) {
    if (s.size() != 32) return false;
    for (const char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

AutotuneFingerprintCheck autotuneCheckFingerprint(const AutotuneFingerprint& expected,
                                                  const AutotuneActualFingerprint& actual) {
    AutotuneFingerprintCheck c;
    auto check = [&c](const char* name, const std::string& exp, const std::string& act) {
        if (exp.empty() || act.empty() || exp != act) {
            c.match = false;
            c.mismatched.push_back(name);
        }
    };
    check("spec_md5", expected.specMd5, actual.specMd5);
    check("model", expected.model, actual.model);
    check("tune_table_md5", expected.tuneTableMd5, actual.tuneTableMd5);
    return c;
}

// ---------------------------------------------------------------------------
// 表解析 / 校验 / 序列化
// ---------------------------------------------------------------------------

namespace {

bool parseFingerprint(const JsonValue& v, AutotuneFingerprint* fp, std::string* error) {
    if (v.type != JsonValue::Type::Object) return fail(error, "fingerprint 应为对象");
    if (!checkKeys(v, {"spec_md5", "model", "tune_table_md5", "device", "built_from", "max_ctx"},
                    "fingerprint", error)) {
        return false;
    }
    const JsonValue* spec = v.find("spec_md5");
    const JsonValue* model = v.find("model");
    const JsonValue* tune = v.find("tune_table_md5");
    if (spec == nullptr || model == nullptr || tune == nullptr) {
        return fail(error, "fingerprint 必须含 spec_md5 / model / tune_table_md5 三项（联合指纹）");
    }
    if (!parseStringField(*spec, &fp->specMd5, "fingerprint.spec_md5", error)) return false;
    if (!parseStringField(*model, &fp->model, "fingerprint.model", error)) return false;
    if (!parseStringField(*tune, &fp->tuneTableMd5, "fingerprint.tune_table_md5", error)) {
        return false;
    }
    if (const JsonValue* x = v.find("device")) {
        if (!parseStringField(*x, &fp->device, "fingerprint.device", error)) return false;
    }
    if (const JsonValue* x = v.find("built_from")) {
        if (!parseStringField(*x, &fp->builtFrom, "fingerprint.built_from", error)) return false;
    }
    if (const JsonValue* x = v.find("max_ctx")) {
        if (!parseStringField(*x, &fp->maxCtx, "fingerprint.max_ctx", error)) return false;
    }
    if (!autotuneIsMd5Hex(fp->specMd5)) {
        return fail(error, "fingerprint.spec_md5 应为 32 位小写十六进制 MD5");
    }
    if (!autotuneIsMd5Hex(fp->tuneTableMd5)) {
        return fail(error, "fingerprint.tune_table_md5 应为 32 位小写十六进制 MD5");
    }
    if (fp->model.empty()) return fail(error, "fingerprint.model 不能为空");
    return true;
}

bool parseConfig(const JsonValue& entry, const std::string& where, AutotuneConfig* cfg,
                 std::string* error) {
    if (entry.type != JsonValue::Type::Object) return fail(error, where + " 应为对象");
    if (!checkKeys(entry, {"key", "profile", "reason", "combo", "min_tokens", "serve", "j03",
                           "draft_source"},
                   where, error)) {
        return false;
    }
    if (const JsonValue* cv = entry.find("combo")) {
        if (cv->type != JsonValue::Type::Object) return fail(error, where + ".combo 应为对象");
        cfg->has_combo = true;
        cfg->combo = tuneComboAllOff();
        for (const auto& kv : cv->obj) {
            TuneSwitch sw;
            if (!tuneSwitchFromName(kv.first, &sw)) {
                return fail(error, where + ".combo 含未知开关名 '" + kv.first + "'");
            }
            long long b = 0;
            if (!parseIntField(kv.second, 0, 1, &b, where + ".combo." + kv.first, error)) {
                return false;
            }
            cfg->combo[static_cast<int>(sw)] = static_cast<int>(b);
        }
    }
    if (const JsonValue* mv = entry.find("min_tokens")) {
        long long v = 0;
        if (!parseIntField(*mv, 0, 4096, &v, where + ".min_tokens", error)) return false;
        cfg->has_min_tokens = true;
        cfg->min_tokens = static_cast<std::uint32_t>(v);
    }
    if (const JsonValue* sv = entry.find("serve")) {
        if (sv->type != JsonValue::Type::Object) return fail(error, where + ".serve 应为对象");
        if (!checkKeys(*sv, {"max_concurrent", "max_queue"}, where + ".serve", error)) return false;
        const JsonValue* mc = sv->find("max_concurrent");
        const JsonValue* mq = sv->find("max_queue");
        if (mc == nullptr || mq == nullptr) {
            return fail(error, where + ".serve 需同时给 max_concurrent 与 max_queue");
        }
        long long a = 0, b = 0;
        if (!parseIntField(*mc, 1, 64, &a, where + ".serve.max_concurrent", error)) return false;
        if (!parseIntField(*mq, 1, 64, &b, where + ".serve.max_queue", error)) return false;
        if (a > b) {
            return fail(error, where + ".serve.max_concurrent 不能大于 max_queue（" +
                                   std::to_string(a) + " > " + std::to_string(b) + "）");
        }
        cfg->has_serve = true;
        cfg->max_concurrent = static_cast<std::uint32_t>(a);
        cfg->max_queue = static_cast<std::uint32_t>(b);
    }
    if (const JsonValue* jv = entry.find("j03")) {
        if (jv->type != JsonValue::Type::Object) return fail(error, where + ".j03 应为对象");
        if (!checkKeys(*jv, {"evict", "pressure"}, where + ".j03", error)) return false;
        const JsonValue* ev = jv->find("evict");
        const JsonValue* pr = jv->find("pressure");
        if (ev == nullptr || pr == nullptr) {
            return fail(error, where + ".j03 需同时给 evict 与 pressure");
        }
        long long a = 0, b = 0;
        if (!parseIntField(*ev, 0, 1, &a, where + ".j03.evict", error)) return false;
        if (!parseIntField(*pr, 0, 1, &b, where + ".j03.pressure", error)) return false;
        cfg->has_j03 = true;
        cfg->j03_evict = a != 0;
        cfg->j03_pressure = b != 0;
    }
    if (const JsonValue* dv = entry.find("draft_source")) {
        std::string s;
        if (!parseStringField(*dv, &s, where + ".draft_source", error)) return false;
        if (!autotuneDraftSourceValid(s)) {
            return fail(error, where + ".draft_source 非法值 '" + s +
                                   "'（合法：off|lookup|mtp|dflash|adaptive）");
        }
        cfg->has_draft = true;
        cfg->draft_source = s;
    }
    return true;
}

std::string comboToJson(const TuneCombo& combo) {
    std::string out = "{";
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        if (i != 0) out += ",";
        out += jsonQuote(tuneSwitchName(static_cast<TuneSwitch>(i)));
        out += ":";
        out += combo[i] != 0 ? "1" : "0";
    }
    out += "}";
    return out;
}

}  // namespace

bool parseAutotuneTable(const std::string& json, AutotuneTable& out, std::string* error) {
    JsonValue root;
    {
        std::string perr;
        JsonParser parser(json);
        if (!parser.parse(root, perr)) return fail(error, "场景表 JSON 解析失败: " + perr);
    }
    if (root.type != JsonValue::Type::Object) return fail(error, "场景表根应为 JSON 对象");
    if (!checkKeys(root, {"version", "model", "protocol", "tune_table", "fingerprint",
                          "thresholds", "scenarios"},
                   "场景表", error)) {
        return false;
    }
    AutotuneTable t;
    t.entries.fill(AutotuneEntry{});
    const JsonValue* vv = root.find("version");
    if (vv == nullptr) return fail(error, "场景表缺少 version");
    long long version = 0;
    if (!parseIntField(*vv, 1, 1, &version, "version", error)) {
        return fail(error, "version 只支持 1");
    }
    t.version = static_cast<int>(version);
    if (const JsonValue* v = root.find("model")) {
        if (!parseStringField(*v, &t.model, "model", error)) return false;
    }
    if (const JsonValue* v = root.find("protocol")) {
        if (!parseStringField(*v, &t.protocol, "protocol", error)) return false;
    }
    if (const JsonValue* v = root.find("tune_table")) {
        if (!parseStringField(*v, &t.tuneTable, "tune_table", error)) return false;
    }
    const JsonValue* fv = root.find("fingerprint");
    if (fv == nullptr) return fail(error, "场景表缺少 fingerprint（联合指纹必需）");
    if (!parseFingerprint(*fv, &t.fingerprint, error)) return false;

    if (const JsonValue* tv = root.find("thresholds")) {
        if (tv->type != JsonValue::Type::Object) return fail(error, "thresholds 应为对象");
        if (!checkKeys(*tv, {"pressure_high_ratio", "load_high"}, "thresholds", error)) {
            return false;
        }
        if (const JsonValue* x = tv->find("pressure_high_ratio")) {
            if (x->type != JsonValue::Type::Number || !std::isfinite(x->num) || !(x->num > 0.0) ||
                x->num > 1.0) {
                return fail(error, "thresholds.pressure_high_ratio 应在 (0, 1] 内");
            }
            t.thresholds.pressure_high_ratio = x->num;
        }
        if (const JsonValue* x = tv->find("load_high")) {
            if (x->type != JsonValue::Type::Number || !std::isfinite(x->num) || !(x->num > 0.0) ||
                x->num > 100000.0) {
                return fail(error, "thresholds.load_high 应在 (0, 100000] 内");
            }
            t.thresholds.load_high = x->num;
        }
    }

    const JsonValue* sv = root.find("scenarios");
    if (sv == nullptr || sv->type != JsonValue::Type::Array) {
        return fail(error, "场景表缺少 scenarios 数组");
    }
    std::array<bool, kAutotuneDimCount> seen{};
    seen.fill(false);
    for (std::size_t i = 0; i < sv->arr.size(); ++i) {
        const JsonValue& e = sv->arr[i];
        const std::string where = "scenarios[" + std::to_string(i) + "]";
        if (e.type != JsonValue::Type::Object) return fail(error, where + " 应为对象");
        const JsonValue* kv = e.find("key");
        if (kv == nullptr || kv->type != JsonValue::Type::String) {
            return fail(error, where + ".key 缺失或非字符串");
        }
        AutotuneScenario sc;
        if (!autotuneScenarioFromKey(kv->str, &sc)) {
            return fail(error, where + ".key 非法: '" + kv->str +
                                   "'（规范写法 phase=cold|warm;mem=low|high;fp=match|mismatch;load=low|high）");
        }
        const int idx = sc.index();
        if (seen[static_cast<std::size_t>(idx)]) {
            return fail(error, where + ".key 重复: '" + kv->str + "'");
        }
        seen[static_cast<std::size_t>(idx)] = true;
        AutotuneEntry en;
        en.scenario = sc;
        const JsonValue* pv = e.find("profile");
        if (pv == nullptr) return fail(error, where + " 缺少 profile");
        if (!parseStringField(*pv, &en.profile, where + ".profile", error)) return false;
        if (en.profile.empty()) return fail(error, where + ".profile 不能为空");
        const JsonValue* rv = e.find("reason");
        if (rv == nullptr) return fail(error, where + " 缺少 reason（决策依据必须写明）");
        if (!parseStringField(*rv, &en.reason, where + ".reason", error)) return false;
        if (en.reason.empty()) return fail(error, where + ".reason 不能为空");
        if (!parseConfig(e, where, &en.config, error)) return false;
        AutotuneConfig check = en.config;
        const std::vector<AutotuneRepair> repairs = autotuneRepairConfig(&check);
        if (!repairs.empty()) {
            return fail(error, where + "（" + kv->str + "）组合违反卡层守卫，表拒载: " +
                                   repairs.front().detail);
        }
        t.entries[static_cast<std::size_t>(idx)] = en;
    }
    std::vector<std::string> missing;
    for (int i = 0; i < kAutotuneDimCount; ++i) {
        if (!seen[static_cast<std::size_t>(i)]) {
            missing.push_back(autotuneScenarioKey(autotuneScenarioAtIndex(i)));
        }
    }
    if (!missing.empty()) {
        return fail(error, "场景表不完整：缺 " + std::to_string(missing.size()) +
                               " 个场景键（16 个必须齐全），如 " + missing.front());
    }
    out = t;
    return true;
}

bool loadAutotuneTable(const std::string& path, AutotuneTable& out, std::string* error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail(error, "无法打开场景表: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string perr;
    if (!parseAutotuneTable(ss.str(), out, &perr)) {
        return fail(error, "场景表 " + path + " 拒载: " + perr);
    }
    return true;
}

std::string autotuneTableToJson(const AutotuneTable& t) {
    std::string o;
    o += "{\n";
    o += "  \"version\": " + std::to_string(t.version) + ",\n";
    o += "  \"model\": " + jsonQuote(t.model) + ",\n";
    o += "  \"protocol\": " + jsonQuote(t.protocol) + ",\n";
    o += "  \"tune_table\": " + jsonQuote(t.tuneTable) + ",\n";
    o += "  \"fingerprint\": {\n";
    o += "    \"spec_md5\": " + jsonQuote(t.fingerprint.specMd5) + ",\n";
    o += "    \"model\": " + jsonQuote(t.fingerprint.model) + ",\n";
    o += "    \"tune_table_md5\": " + jsonQuote(t.fingerprint.tuneTableMd5) + ",\n";
    o += "    \"device\": " + jsonQuote(t.fingerprint.device) + ",\n";
    o += "    \"built_from\": " + jsonQuote(t.fingerprint.builtFrom) + ",\n";
    o += "    \"max_ctx\": " + jsonQuote(t.fingerprint.maxCtx) + "\n";
    o += "  },\n";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", t.thresholds.pressure_high_ratio);
    o += "  \"thresholds\": {\"pressure_high_ratio\": ";
    o += buf;
    std::snprintf(buf, sizeof(buf), "%.6g", t.thresholds.load_high);
    o += ", \"load_high\": ";
    o += buf;
    o += "},\n";
    o += "  \"scenarios\": [\n";
    for (int i = 0; i < kAutotuneDimCount; ++i) {
        const AutotuneEntry& e = t.entries[static_cast<std::size_t>(i)];
        o += "    {\n";
        o += "      \"key\": " + jsonQuote(autotuneScenarioKey(e.scenario)) + ",\n";
        o += "      \"profile\": " + jsonQuote(e.profile) + ",\n";
        if (e.config.has_combo) o += "      \"combo\": " + comboToJson(e.config.combo) + ",\n";
        if (e.config.has_min_tokens) {
            o += "      \"min_tokens\": " + std::to_string(e.config.min_tokens) + ",\n";
        }
        if (e.config.has_serve) {
            o += "      \"serve\": {\"max_concurrent\": " +
                 std::to_string(e.config.max_concurrent) + ", \"max_queue\": " +
                 std::to_string(e.config.max_queue) + "},\n";
        }
        if (e.config.has_j03) {
            o += "      \"j03\": {\"evict\": " + std::string(e.config.j03_evict ? "1" : "0") +
                 ", \"pressure\": " + std::string(e.config.j03_pressure ? "1" : "0") + "},\n";
        }
        if (e.config.has_draft) {
            o += "      \"draft_source\": " + jsonQuote(e.config.draft_source) + ",\n";
        }
        o += "      \"reason\": " + jsonQuote(e.reason) + "\n";
        o += i + 1 < kAutotuneDimCount ? "    },\n" : "    }\n";
    }
    o += "  ]\n";
    o += "}\n";
    return o;
}

bool saveAutotuneTable(const std::string& path, const AutotuneTable& table, std::string* error) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return fail(error, "无法写场景表: " + path);
    f << autotuneTableToJson(table);
    if (!f.good()) return fail(error, "写场景表失败: " + path);
    return true;
}

// ---------------------------------------------------------------------------
// 决策
// ---------------------------------------------------------------------------

const char* autotuneSourceName(AutotuneSource s) {
    switch (s) {
        case AutotuneSource::Explicit: return "explicit";
        case AutotuneSource::Table: return "table";
        case AutotuneSource::Default: return "default";
        case AutotuneSource::ForcedBaseline: return "forced-baseline";
        case AutotuneSource::Guard: return "guard";
        case AutotuneSource::ExplicitDerived: return "explicit-derived";
    }
    return "default";
}

const char* autotuneKnobEnv(int i) {
    static const char* const kStatic[] = {
        nullptr,  // 0..8 由 tuneSwitchEnv 给出（占位）
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        "QWEN4EXP_H06_MIN_TOKENS",
        "QWEN4EXP_SERVE_MAX_CONCURRENT",
        "QWEN4EXP_SERVE_MAX_QUEUE",
        "QWEN4EXP_J03_EVICT",
        "QWEN4EXP_J03_PRESSURE",
        "QWEN4EXP_SPEC",
        "QWEN4EXP_DRAFT_SOURCE",
        "QWEN4EXP_DRAFT_LOOKUP",
        "QWEN4EXP_DRAFT_MTP",
        "QWEN4EXP_DRAFT_DFLASH",
        "QWEN4EXP_ADAPTIVE",
    };
    if (i < 0 || i >= kAutotuneKnobCount) return "";
    if (i < kTuneSwitchCount) return tuneSwitchEnv(static_cast<TuneSwitch>(i));
    return kStatic[i];
}

std::string AutotuneDecision::valueOf(std::string_view env) const {
    for (const auto& k : knobs) {
        if (k.env == env) return k.value;
    }
    return std::string();
}
AutotuneSource AutotuneDecision::sourceOf(std::string_view env) const {
    for (const auto& k : knobs) {
        if (k.env == env) return k.source;
    }
    return AutotuneSource::Default;
}

namespace {

bool parseUintText(const std::string& s, unsigned long long lo, unsigned long long hi,
                   unsigned long long* out) {
    if (s.empty() || s.size() > 10) return false;
    unsigned long long v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + static_cast<unsigned long long>(c - '0');
        if (v > hi) return false;
    }
    if (v < lo) return false;
    *out = v;
    return true;
}

// 与下游开关读取口径一致：只认 "1"（h04/h05/h06/h02/h03/spec/adaptive/draft_* 同形）。
bool exactOne(const std::string& s) { return s == "1"; }
// 与 J03 envSwitch 口径一致：1/true/on → true；其余 false。
bool j03True(const std::string& s) { return s == "1" || s == "true" || s == "on"; }

}  // namespace

AutotuneDecision autotuneDecide(const AutotuneTable& table,
                                const AutotuneActualFingerprint& actual,
                                const AutotuneObservation& obs,
                                const std::map<std::string, std::string>& explicit_env,
                                bool force_baseline) {
    AutotuneDecision d;
    d.fingerprint = autotuneCheckFingerprint(table.fingerprint, actual);
    AutotuneObservation o = obs;
    o.fingerprint_match = d.fingerprint.match;
    d.scenario = detectAutotuneScenario(o, table.thresholds);
    d.scenario_key = autotuneScenarioKey(d.scenario);

    // 1) 基础来源：强制基线 / 指纹失配基线 / 场景表项。
    AutotuneConfig base;
    AutotuneSource base_source = AutotuneSource::Default;
    bool allow_explicit = true;
    if (force_baseline) {
        d.force_baseline = true;
        base = autotuneBaselineConfig();
        base_source = AutotuneSource::ForcedBaseline;
        allow_explicit = false;  // 绝对锚点：显式 env 也不能把优化重新打开
        d.profile = "forced_baseline";
        d.reason = "QWEN4EXP_FORCE_BASELINE=1 → 全部优化关闭（K06 fallback 锚点）";
    } else if (!d.fingerprint.match) {
        base = autotuneBaselineConfig();
        base_source = AutotuneSource::ForcedBaseline;
        d.profile = "baseline_fingerprint_mismatch";
        d.reason = "联合指纹失配（" + joinStrings(d.fingerprint.mismatched, ",") +
                   "）→ 强制基线（全部优化关闭）";
    } else {
        const AutotuneEntry& en = table.entries[static_cast<std::size_t>(d.scenario.index())];
        base = en.config;
        d.profile = en.profile;
        d.reason = en.reason;
    }

    // 2) 生效值 + 逐开关来源（未显式覆盖前的表/默认/强制基线来源）。
    std::array<std::string, kAutotuneKnobCount> val{};
    std::array<AutotuneSource, kAutotuneKnobCount> src{};
    auto fill_from_config = [&]() {
        const TuneCombo combo = base.has_combo ? base.combo : tuneComboAllOff();
        for (int i = 0; i < kTuneSwitchCount; ++i) {
            val[static_cast<std::size_t>(i)] = combo[i] != 0 ? "1" : "0";
            if (base_source == AutotuneSource::ForcedBaseline) {
                src[static_cast<std::size_t>(i)] = AutotuneSource::ForcedBaseline;
            } else {
                src[static_cast<std::size_t>(i)] =
                    base.has_combo ? AutotuneSource::Table : AutotuneSource::Default;
            }
        }
        auto src_for = [&](bool has_field) {
            return base_source == AutotuneSource::ForcedBaseline
                       ? AutotuneSource::ForcedBaseline
                       : (has_field ? AutotuneSource::Table : AutotuneSource::Default);
        };
        val[9] = std::to_string(base.has_min_tokens ? base.min_tokens : 8u);
        src[9] = src_for(base.has_min_tokens);
        val[10] = std::to_string(base.has_serve ? base.max_concurrent : 2u);
        src[10] = src_for(base.has_serve);
        val[11] = std::to_string(base.has_serve ? base.max_queue : 8u);
        src[11] = src_for(base.has_serve);
        val[12] = (base.has_j03 && base.j03_evict) ? "1" : "0";
        src[12] = src_for(base.has_j03);
        val[13] = (base.has_j03 && base.j03_pressure) ? "1" : "0";
        src[13] = src_for(base.has_j03);
        const std::string draft = base.has_draft ? base.draft_source : std::string("off");
        val[14] = draft == "off" ? "0" : "1";
        val[15] = draft;
        val[16] = draft == "lookup" ? "1" : "0";
        val[17] = draft == "mtp" ? "1" : "0";
        val[18] = draft == "dflash" ? "1" : "0";
        val[19] = draft == "adaptive" ? "1" : "0";
        for (int i = 14; i <= 19; ++i) src[static_cast<std::size_t>(i)] = src_for(base.has_draft);
    };
    fill_from_config();

    // 3) 逐开关合并显式 env（高于表/默认；强制基线下跳过）。非法显式值 = 未设（落回表值）。
    if (allow_explicit) {
        auto ex = [&](int i) -> const std::string* {
            const auto it = explicit_env.find(autotuneKnobEnv(i));
            return it == explicit_env.end() ? nullptr : &it->second;
        };
        for (int i = 0; i < kTuneSwitchCount; ++i) {
            if (const std::string* raw = ex(i)) {
                val[static_cast<std::size_t>(i)] = exactOne(*raw) ? "1" : "0";
                src[static_cast<std::size_t>(i)] = AutotuneSource::Explicit;
            }
        }
        if (const std::string* raw = ex(9)) {
            unsigned long long v = 0;
            if (parseUintText(*raw, 0, 4096, &v)) {
                val[9] = std::to_string(v);
                src[9] = AutotuneSource::Explicit;
            }
        }
        if (const std::string* raw = ex(10)) {
            unsigned long long v = 0;
            if (parseUintText(*raw, 1, 64, &v)) {
                val[10] = std::to_string(v);
                src[10] = AutotuneSource::Explicit;
            }
        }
        if (const std::string* raw = ex(11)) {
            unsigned long long v = 0;
            if (parseUintText(*raw, 1, 64, &v)) {
                val[11] = std::to_string(v);
                src[11] = AutotuneSource::Explicit;
            }
        }
        if (const std::string* raw = ex(12)) {
            val[12] = j03True(*raw) ? "1" : "0";
            src[12] = AutotuneSource::Explicit;
        }
        if (const std::string* raw = ex(13)) {
            val[13] = j03True(*raw) ? "1" : "0";
            src[13] = AutotuneSource::Explicit;
        }
        if (const std::string* raw = ex(14)) {
            val[14] = exactOne(*raw) ? "1" : "0";
            src[14] = AutotuneSource::Explicit;
        }
        if (const std::string* raw = ex(15)) {
            if (autotuneDraftSourceValid(*raw)) {
                val[15] = *raw;
                src[15] = AutotuneSource::Explicit;
            }
        }
        for (int i = 16; i <= 19; ++i) {
            if (const std::string* raw = ex(i)) {
                val[static_cast<std::size_t>(i)] = exactOne(*raw) ? "1" : "0";
                src[static_cast<std::size_t>(i)] = AutotuneSource::Explicit;
            }
        }
        // 显式 DRAFT_SOURCE 是复合设置：未被单独显式覆盖的派生开关（SPEC / DRAFT_LOOKUP /
        // DRAFT_MTP / DRAFT_DFLASH / ADAPTIVE）跟随显式草稿源（组内显式 DRAFT_SOURCE 优先）。
        if (const std::string* raw = ex(15); raw != nullptr && autotuneDraftSourceValid(*raw)) {
            const std::string& draft = *raw;
            auto set_derived = [&](int i, const char* v) {
                if (src[static_cast<std::size_t>(i)] != AutotuneSource::Explicit) {
                    val[static_cast<std::size_t>(i)] = v;
                    src[static_cast<std::size_t>(i)] = AutotuneSource::ExplicitDerived;
                }
            };
            set_derived(14, draft == "off" ? "0" : "1");
            set_derived(16, draft == "lookup" ? "1" : "0");
            set_derived(17, draft == "mtp" ? "1" : "0");
            set_derived(18, draft == "dflash" ? "1" : "0");
            set_derived(19, draft == "adaptive" ? "1" : "0");
        }
    }

    // 4) 守卫收敛（绝不输出不兼容组合）。
    d.config = base;
    d.config.has_combo = true;
    d.config.has_min_tokens = true;
    d.config.has_serve = true;
    d.config.has_j03 = true;
    d.config.has_draft = true;
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        d.config.combo[static_cast<std::size_t>(i)] = val[static_cast<std::size_t>(i)] == "1" ? 1 : 0;
    }
    d.config.min_tokens = static_cast<std::uint32_t>(std::strtoul(val[9].c_str(), nullptr, 10));
    d.config.max_concurrent = static_cast<std::uint32_t>(std::strtoul(val[10].c_str(), nullptr, 10));
    d.config.max_queue = static_cast<std::uint32_t>(std::strtoul(val[11].c_str(), nullptr, 10));
    d.config.j03_evict = val[12] == "1";
    d.config.j03_pressure = val[13] == "1";
    d.config.draft_source = val[15];
    TuneCombo before = d.config.combo;
    const bool pressure_before = d.config.j03_pressure;
    d.repairs = autotuneRepairConfig(&d.config);
    if (d.repairs.size() != 0) {
        for (int i = 0; i < kTuneSwitchCount; ++i) {
            if (d.config.combo[static_cast<std::size_t>(i)] != before[static_cast<std::size_t>(i)]) {
                val[static_cast<std::size_t>(i)] =
                    d.config.combo[static_cast<std::size_t>(i)] != 0 ? "1" : "0";
                src[static_cast<std::size_t>(i)] = AutotuneSource::Guard;
            }
        }
        if (d.config.j03_pressure != pressure_before) {
            val[13] = d.config.j03_pressure ? "1" : "0";
            src[13] = AutotuneSource::Guard;
        }
    }
    // 5) 组装 knob 表（固定 20 项，顺序 = autotuneKnobEnv）。
    d.knobs.clear();
    for (int i = 0; i < kAutotuneKnobCount; ++i) {
        AutotuneKnobValue k;
        k.env = autotuneKnobEnv(i);
        k.value = val[static_cast<std::size_t>(i)];
        k.source = src[static_cast<std::size_t>(i)];
        d.knobs.push_back(std::move(k));
    }
    return d;
}

bool autotuneApplyEnv(const AutotuneDecision& d, std::string* error) {
    for (const auto& k : d.knobs) {
        if (k.source == AutotuneSource::Explicit) continue;  // 显式 env 原样保留
        if (k.env.empty()) continue;
        if (setenv(k.env.c_str(), k.value.c_str(), 1) != 0) {
            return fail(error, "setenv " + k.env + " 失败: " + std::strerror(errno));
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// 可观测 JSON
// ---------------------------------------------------------------------------

std::string autotuneDecisionJson(const AutotuneDecision& d, std::uint64_t seq) {
    std::string o = "{";
    o += "\"seq\":" + std::to_string(seq);
    o += ",\"force_baseline\":" + std::string(d.force_baseline ? "true" : "false");
    o += ",\"scenario\":{\"key\":" + jsonQuote(d.scenario_key) +
         ",\"phase\":" + jsonQuote(autotunePhaseName(d.scenario.phase)) +
         ",\"memory\":" + jsonQuote(autotuneMemoryName(d.scenario.memory)) +
         ",\"fingerprint\":" + jsonQuote(autotuneFingerprintName(d.scenario.fingerprint)) +
         ",\"load\":" + jsonQuote(autotuneLoadName(d.scenario.load)) + "}";
    o += ",\"profile\":" + jsonQuote(d.profile);
    o += ",\"reason\":" + jsonQuote(d.reason);
    o += ",\"fingerprint\":{\"status\":";
    o += d.fingerprint.match ? "\"match\"" : "\"mismatch\"";
    o += ",\"mismatched\":[";
    for (std::size_t i = 0; i < d.fingerprint.mismatched.size(); ++i) {
        if (i != 0) o += ",";
        o += jsonQuote(d.fingerprint.mismatched[i]);
    }
    o += "]}";
    o += ",\"selected\":{\"combo\":" + jsonQuote(tuneComboName(d.config.combo)) +
         ",\"combo_all_off\":" + std::string(tuneComboIsAllOff(d.config.combo) ? "true" : "false") +
         ",\"combo_bits\":{";
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        if (i != 0) o += ",";
        o += jsonQuote(tuneSwitchName(static_cast<TuneSwitch>(i)));
        o += ":";
        o += d.config.combo[static_cast<std::size_t>(i)] != 0 ? "1" : "0";
    }
    o += "},\"min_tokens\":" + std::to_string(d.config.min_tokens);
    o += ",\"serve\":{\"max_concurrent\":" + std::to_string(d.config.max_concurrent) +
         ",\"max_queue\":" + std::to_string(d.config.max_queue) + "}";
    o += ",\"j03\":{\"evict\":" + std::string(d.config.j03_evict ? "true" : "false") +
         ",\"pressure\":" + std::string(d.config.j03_pressure ? "true" : "false") + "}";
    o += ",\"draft_source\":" + jsonQuote(d.config.draft_source);
    o += ",\"spec\":" + std::string(d.config.draft_source != "off" ? "true" : "false");
    o += ",\"adaptive\":" + std::string(d.config.draft_source == "adaptive" ? "true" : "false");
    o += "}";
    o += ",\"sources\":{";
    for (std::size_t i = 0; i < d.knobs.size(); ++i) {
        if (i != 0) o += ",";
        o += jsonQuote(d.knobs[i].env) + ":" + jsonQuote(autotuneSourceName(d.knobs[i].source));
    }
    o += "}";
    o += ",\"repairs\":[";
    for (std::size_t i = 0; i < d.repairs.size(); ++i) {
        if (i != 0) o += ",";
        o += "{\"rule\":" + jsonQuote(d.repairs[i].rule) + ",\"detail\":" + jsonQuote(d.repairs[i].detail) +
             "}";
    }
    o += "]}";
    return o;
}

std::string autotuneDecisionBriefJson(const AutotuneDecision& d, std::uint64_t seq) {
    std::string o = "{";
    o += "\"seq\":" + std::to_string(seq);
    o += ",\"scenario\":" + jsonQuote(d.scenario_key);
    o += ",\"profile\":" + jsonQuote(d.profile);
    o += ",\"combo\":" + jsonQuote(tuneComboName(d.config.combo));
    o += ",\"reason\":" + jsonQuote(d.reason);
    o += ",\"repairs\":" + std::to_string(d.repairs.size());
    o += "}";
    return o;
}

}  // namespace engine
