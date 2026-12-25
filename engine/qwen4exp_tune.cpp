// engine/qwen4exp_tune.cpp —— H07 tune：分尺寸候选表加载/保存、override、env 应用、
// 16 步 token 对拍与失配降级（见头文件契约）。
#include "qwen4exp_tune.hpp"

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
// 最小 JSON 读写（标准库；只覆盖候选表用到的子集，严格拒收语法错误）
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

bool parseIntField(const JsonValue& v, long long lo, long long hi, long long* out,
                   const std::string& what, std::string* error) {
    if (v.type != JsonValue::Type::Number || !v.is_int) {
        if (error != nullptr) *error = what + " 应为整数";
        return false;
    }
    if (v.i < lo || v.i > hi) {
        if (error != nullptr) *error = what + " 超出范围";
        return false;
    }
    *out = v.i;
    return true;
}

bool parseStringField(const JsonValue& v, std::string* out, const std::string& what,
                      std::string* error) {
    if (v.type != JsonValue::Type::String) {
        if (error != nullptr) *error = what + " 应为字符串";
        return false;
    }
    *out = v.str;
    return true;
}

// 开关名列表（"H05_BATCH,H06_GROUP"；空串 = 空列表）。名字非法 → false。
bool parseSwitchList(const std::string& text, TuneCombo* out, const char* envName,
                     std::string* error) {
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == ',')) ++i;
        if (i >= text.size()) break;
        std::size_t j = i;
        while (j < text.size() && text[j] != ',' && text[j] != ' ' && text[j] != '\t') ++j;
        const std::string name = text.substr(i, j - i);
        i = j;
        TuneSwitch sw;
        if (!tuneSwitchFromName(name, &sw)) {
            if (error != nullptr) {
                *error = std::string(envName) + " 含未知开关名 '" + name + "'（可用：" +
                         "H02_PACK,H03_FUSE_HC,H03_FUSE_GATE,H03_FUSE_RESNORM," +
                         "H03_FUSE_ROPE_CACHE,H03_FUSE_OUTARGMAX,H04_SIMDGROUP,H05_BATCH,H06_GROUP）";
            }
            return false;
        }
        (*out)[static_cast<int>(sw)] = 1;
    }
    return true;
}

// ---- MD5（RFC 1321；N8 指纹用，纯标准库）----
struct Md5Ctx {
    std::uint32_t a = 0x67452301u;
    std::uint32_t b = 0xefcdab89u;
    std::uint32_t c = 0x98badcfeu;
    std::uint32_t d = 0x10325476u;
    std::uint64_t len = 0;
    unsigned char buf[64] = {0};
    std::size_t buflen = 0;
};

std::uint32_t rotl32(std::uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }

void md5Block(Md5Ctx& ctx, const unsigned char* p) {
    static const std::uint32_t k[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au,
        0xa8304613u, 0xfd469501u, 0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
        0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u, 0xf61e2562u, 0xc040b340u,
        0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
        0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u,
        0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
        0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u, 0x289b7ec6u, 0xeaa127fau,
        0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
        0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u,
        0xffeff47du, 0x85845dd1u, 0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
        0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};
    static const int s[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
                              5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
                              4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                              6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
    std::uint32_t m[16];
    for (int i = 0; i < 16; ++i) {
        m[i] = static_cast<std::uint32_t>(p[i * 4]) |
               (static_cast<std::uint32_t>(p[i * 4 + 1]) << 8) |
               (static_cast<std::uint32_t>(p[i * 4 + 2]) << 16) |
               (static_cast<std::uint32_t>(p[i * 4 + 3]) << 24);
    }
    std::uint32_t A = ctx.a, B = ctx.b, C = ctx.c, D = ctx.d;
    for (int i = 0; i < 64; ++i) {
        std::uint32_t f = 0;
        int g = 0;
        if (i < 16) {
            f = (B & C) | (~B & D);
            g = i;
        } else if (i < 32) {
            f = (D & B) | (~D & C);
            g = (5 * i + 1) % 16;
        } else if (i < 48) {
            f = B ^ C ^ D;
            g = (3 * i + 5) % 16;
        } else {
            f = C ^ (B | ~D);
            g = (7 * i) % 16;
        }
        f = f + A + k[i] + m[g];
        A = D;
        D = C;
        C = B;
        B = B + rotl32(f, s[i]);
    }
    ctx.a += A;
    ctx.b += B;
    ctx.c += C;
    ctx.d += D;
}

void md5Update(Md5Ctx& ctx, const unsigned char* data, std::size_t n) {
    ctx.len += n;
    std::size_t i = 0;
    if (ctx.buflen > 0) {
        while (i < n && ctx.buflen < 64) ctx.buf[ctx.buflen++] = data[i++];
        if (ctx.buflen == 64) {
            md5Block(ctx, ctx.buf);
            ctx.buflen = 0;
        }
    }
    while (i + 64 <= n) {
        md5Block(ctx, data + i);
        i += 64;
    }
    while (i < n) ctx.buf[ctx.buflen++] = data[i++];
}

std::string md5Finish(Md5Ctx& ctx) {
    const std::uint64_t bits = ctx.len * 8;
    unsigned char pad[72];
    std::size_t padLen = 0;
    pad[padLen++] = 0x80;
    while ((ctx.len + padLen) % 64 != 56) pad[padLen++] = 0;
    for (int i = 0; i < 8; ++i) pad[padLen++] = static_cast<unsigned char>((bits >> (8 * i)) & 0xFF);
    md5Update(ctx, pad, padLen);
    static const char* hex = "0123456789abcdef";
    std::string out;
    const std::uint32_t words[4] = {ctx.a, ctx.b, ctx.c, ctx.d};
    for (std::uint32_t v : words) {
        for (int i = 0; i < 4; ++i) {
            const unsigned char byte = static_cast<unsigned char>((v >> (8 * i)) & 0xFF);
            out.push_back(hex[byte >> 4]);
            out.push_back(hex[byte & 0xF]);
        }
    }
    return out;
}

std::string toLowerAscii(std::string v) {
    for (char& c : v) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return v;
}

bool isHex32(const std::string& v) {
    if (v.size() != 32) return false;
    for (char c : v) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    return true;
}

}  // namespace

const char* tuneSwitchName(TuneSwitch sw) {
    switch (sw) {
        case TuneSwitch::H02Pack: return "H02_PACK";
        case TuneSwitch::H03FuseHc: return "H03_FUSE_HC";
        case TuneSwitch::H03FuseGate: return "H03_FUSE_GATE";
        case TuneSwitch::H03FuseResnorm: return "H03_FUSE_RESNORM";
        case TuneSwitch::H03FuseRopeCache: return "H03_FUSE_ROPE_CACHE";
        case TuneSwitch::H03FuseOutArgmax: return "H03_FUSE_OUTARGMAX";
        case TuneSwitch::H04Simdgroup: return "H04_SIMDGROUP";
        case TuneSwitch::H05Batch: return "H05_BATCH";
        case TuneSwitch::H06Group: return "H06_GROUP";
    }
    return "";
}

const char* tuneSwitchEnv(TuneSwitch sw) {
    switch (sw) {
        case TuneSwitch::H02Pack: return "QWEN4EXP_H02_PACK";
        case TuneSwitch::H03FuseHc: return "QWEN4EXP_H03_FUSE_HC";
        case TuneSwitch::H03FuseGate: return "QWEN4EXP_H03_FUSE_GATE";
        case TuneSwitch::H03FuseResnorm: return "QWEN4EXP_H03_FUSE_RESNORM";
        case TuneSwitch::H03FuseRopeCache: return "QWEN4EXP_H03_FUSE_ROPE_CACHE";
        case TuneSwitch::H03FuseOutArgmax: return "QWEN4EXP_H03_FUSE_OUTARGMAX";
        case TuneSwitch::H04Simdgroup: return "QWEN4EXP_H04_SIMDGROUP";
        case TuneSwitch::H05Batch: return "QWEN4EXP_H05_BATCH";
        case TuneSwitch::H06Group: return "QWEN4EXP_H06_GROUP";
    }
    return "";
}

bool tuneSwitchFromName(std::string_view name, TuneSwitch* out) {
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        const auto sw = static_cast<TuneSwitch>(i);
        if (name == tuneSwitchName(sw)) {
            if (out != nullptr) *out = sw;
            return true;
        }
    }
    return false;
}

const char* tuneSizeKey(TuneSize size) {
    switch (size) {
        case TuneSize::DecodeT1: return "decode_t1";
        case TuneSize::PrefillT5: return "prefill_t5";
        case TuneSize::PrefillT64: return "prefill_t64";
        case TuneSize::PrefillT256: return "prefill_t256";
    }
    return "";
}

bool tuneSizeFromKey(std::string_view key, TuneSize* out) {
    for (int i = 0; i < kTuneSizeCount; ++i) {
        const auto s = static_cast<TuneSize>(i);
        if (key == tuneSizeKey(s)) {
            if (out != nullptr) *out = s;
            return true;
        }
    }
    return false;
}

std::uint32_t tuneSizeTokens(TuneSize size) {
    switch (size) {
        case TuneSize::DecodeT1: return 1;
        case TuneSize::PrefillT5: return 5;
        case TuneSize::PrefillT64: return 64;
        case TuneSize::PrefillT256: return 256;
    }
    return 1;
}

TuneSize tuneSizeForTokens(std::uint32_t tokens) {
    if (tokens <= 1) return TuneSize::DecodeT1;
    for (int i = 0; i < kTuneSizeCount; ++i) {
        const auto s = static_cast<TuneSize>(i);
        if (tuneSizeTokens(s) == tokens) return s;
    }
    // 未标定尺寸：按 log2 距离取最近档（平手取小档）。
    const double lt = std::log2(static_cast<double>(tokens));
    TuneSize best = TuneSize::DecodeT1;
    double bestDist = 1e30;
    for (int i = 0; i < kTuneSizeCount; ++i) {
        const auto s = static_cast<TuneSize>(i);
        const double d = std::fabs(lt - std::log2(static_cast<double>(tuneSizeTokens(s))));
        if (d < bestDist - 1e-12) {
            bestDist = d;
            best = s;
        }
    }
    return best;
}

TuneCombo tuneComboAllOff() {
    TuneCombo c{};
    return c;
}

bool tuneComboIsAllOff(const TuneCombo& combo) {
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        if (combo[i] != 0) return false;
    }
    return true;
}

std::string tuneComboName(const TuneCombo& combo) {
    if (tuneComboIsAllOff(combo)) return "all-off";
    std::string out;
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        if (combo[i] != 0) {
            if (!out.empty()) out.push_back('+');
            out += tuneSwitchName(static_cast<TuneSwitch>(i));
        }
    }
    return out;
}

std::string tuneComboEnvString(const TuneCombo& combo) {
    std::string out;
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        if (i != 0) out.push_back(',');
        out += tuneSwitchName(static_cast<TuneSwitch>(i));
        out += combo[i] != 0 ? "=1" : "=0";
    }
    return out;
}

bool tuneFileMd5(const std::string& path, std::string* hexOut, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error != nullptr) *error = "文件打不开: " + path;
        return false;
    }
    Md5Ctx ctx;
    char buf[65536];
    while (in) {
        in.read(buf, sizeof(buf));
        const std::streamsize got = in.gcount();
        if (got > 0) md5Update(ctx, reinterpret_cast<const unsigned char*>(buf),
                               static_cast<std::size_t>(got));
    }
    if (in.bad()) {
        if (error != nullptr) *error = "文件读取失败: " + path;
        return false;
    }
    if (hexOut != nullptr) *hexOut = md5Finish(ctx);
    return true;
}

bool tuneFingerprintMatches(const TuneTable& table, const std::string& actualSpecMd5) {
    if (table.fingerprint.specMd5.empty()) return true;  // 表未记指纹 → 不校验
    return toLowerAscii(actualSpecMd5) == table.fingerprint.specMd5;
}

bool parseTuneTable(const std::string& json, TuneTable& out, std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error != nullptr) *error = msg;
        return false;
    };
    JsonValue root;
    {
        std::string perr;
        JsonParser parser(json);
        if (!parser.parse(root, perr)) return fail("候选表 JSON 解析失败: " + perr);
    }
    if (root.type != JsonValue::Type::Object) return fail("候选表根应为 JSON 对象");

    TuneTable t;
    {
        const JsonValue* v = root.find("version");
        if (v == nullptr) return fail("候选表缺少 version");
        long long ver = 0;
        if (!parseIntField(*v, 1, 1000, &ver, "version", error)) return false;
        if (ver != 1) return fail("候选表 version 只支持 1，实际 " + std::to_string(ver));
        t.version = static_cast<int>(ver);
    }
    if (const JsonValue* v = root.find("model")) {
        if (!parseStringField(*v, &t.model, "model", error)) return false;
    }
    if (const JsonValue* v = root.find("protocol")) {
        if (!parseStringField(*v, &t.protocol, "protocol", error)) return false;
    }
    if (const JsonValue* fv = root.find("fingerprint")) {
        if (fv->type != JsonValue::Type::Object) return fail("fingerprint 应为对象");
        auto str = [&](const char* key, std::string* dst) -> bool {
            const JsonValue* x = fv->find(key);
            if (x == nullptr) return true;
            if (x->type != JsonValue::Type::String) {
                return fail(std::string("fingerprint.") + key + " 应为字符串");
            }
            *dst = x->str;
            return true;
        };
        if (!str("spec_md5", &t.fingerprint.specMd5)) return false;
        if (!str("model", &t.fingerprint.model)) return false;
        if (!str("device", &t.fingerprint.device)) return false;
        if (!str("built_from", &t.fingerprint.builtFrom)) return false;
        if (!str("max_ctx", &t.fingerprint.maxCtx)) return false;
        if (!t.fingerprint.specMd5.empty()) {
            if (!isHex32(t.fingerprint.specMd5)) {
                return fail("fingerprint.spec_md5 应为 32 位十六进制（或空串=不校验）");
            }
            t.fingerprint.specMd5 = toLowerAscii(t.fingerprint.specMd5);
        }
    }
    {
        const JsonValue* sizes = root.find("sizes");
        if (sizes == nullptr || sizes->type != JsonValue::Type::Object) {
            return fail("候选表缺少 sizes 对象");
        }
        for (const auto& kv : sizes->obj) {
            TuneSize size;
            if (!tuneSizeFromKey(kv.first, &size)) {
                return fail("sizes 含未知档位键 '" + kv.first +
                            "'（可用：decode_t1,prefill_t5,prefill_t64,prefill_t256）");
            }
            const JsonValue& e = kv.second;
            if (e.type != JsonValue::Type::Object) {
                return fail("sizes." + kv.first + " 应为对象");
            }
            TuneEntry entry;
            entry.present = true;
            const std::string where = "sizes." + kv.first;
            {
                const JsonValue* tv = e.find("tokens");
                if (tv == nullptr) return fail(where + " 缺少 tokens");
                long long tokens = 0;
                if (!parseIntField(*tv, 1, 1000000, &tokens, where + ".tokens", error)) {
                    return false;
                }
                entry.tokens = static_cast<std::uint32_t>(tokens);
            }
            if (const JsonValue* lv = e.find("label")) {
                if (!parseStringField(*lv, &entry.label, where + ".label", error)) return false;
            }
            {
                const JsonValue* cv = e.find("combo");
                if (cv == nullptr || cv->type != JsonValue::Type::Object) {
                    return fail(where + " 缺少 combo 对象");
                }
                for (const auto& sw : cv->obj) {
                    TuneSwitch which;
                    if (!tuneSwitchFromName(sw.first, &which)) {
                        return fail(where + ".combo 含未知开关名 '" + sw.first + "'");
                    }
                    long long val = 0;
                    if (!parseIntField(sw.second, 0, 1, &val, where + ".combo." + sw.first,
                                       error)) {
                        return false;
                    }
                    entry.combo[static_cast<int>(which)] = static_cast<int>(val);
                }
            }
            if (const JsonValue* mv = e.find("min_tokens")) {
                long long mt = 0;
                if (!parseIntField(*mv, 0, 1000000, &mt, where + ".min_tokens", error)) {
                    return false;
                }
                entry.minTokens = static_cast<std::uint32_t>(mt);
            }
            if (const JsonValue* nv = e.find("note")) {
                if (!parseStringField(*nv, &entry.note, where + ".note", error)) return false;
            }
            t.entries[static_cast<int>(size)] = entry;
        }
    }
    if (const JsonValue* bv = root.find("banned")) {
        if (bv->type != JsonValue::Type::Array) return fail("banned 应为数组");
        for (std::size_t i = 0; i < bv->arr.size(); ++i) {
            const JsonValue& b = bv->arr[i];
            if (b.type != JsonValue::Type::Object) return fail("banned[" + std::to_string(i) + "] 应为对象");
            TuneBanned item;
            const JsonValue* nv = b.find("name");
            const JsonValue* rv = b.find("reason");
            if (nv == nullptr || rv == nullptr) {
                return fail("banned[" + std::to_string(i) + "] 需要 name 与 reason");
            }
            if (!parseStringField(*nv, &item.name, "banned.name", error)) return false;
            if (!parseStringField(*rv, &item.reason, "banned.reason", error)) return false;
            if (item.name.empty()) return fail("banned[" + std::to_string(i) + "].name 为空");
            t.banned.push_back(std::move(item));
        }
    }
    if (const JsonValue* hv = root.find("holdout")) {
        if (hv->type != JsonValue::Type::Object) return fail("holdout 应为对象");
        const JsonValue* pv = hv->find("prompts");
        if (pv == nullptr || pv->type != JsonValue::Type::Array) {
            return fail("holdout 缺少 prompts 数组");
        }
        for (std::size_t i = 0; i < pv->arr.size(); ++i) {
            const JsonValue& p = pv->arr[i];
            const std::string where = "holdout.prompts[" + std::to_string(i) + "]";
            if (p.type != JsonValue::Type::Object) return fail(where + " 应为对象");
            TuneHoldoutPrompt hp;
            const JsonValue* idv = p.find("id");
            const JsonValue* szv = p.find("size");
            const JsonValue* txv = p.find("text");
            if (idv == nullptr || szv == nullptr || txv == nullptr) {
                return fail(where + " 需要 id / size / text");
            }
            if (!parseStringField(*idv, &hp.id, where + ".id", error)) return false;
            std::string sk;
            if (!parseStringField(*szv, &sk, where + ".size", error)) return false;
            if (!tuneSizeFromKey(sk, &hp.size)) return fail(where + ".size 未知档位 '" + sk + "'");
            if (!parseStringField(*txv, &hp.text, where + ".text", error)) return false;
            if (const JsonValue* lv = p.find("lang")) {
                if (!parseStringField(*lv, &hp.lang, where + ".lang", error)) return false;
            }
            if (const JsonValue* dv = p.find("domain")) {
                if (!parseStringField(*dv, &hp.domain, where + ".domain", error)) return false;
            }
            if (const JsonValue* mv = p.find("max_tokens")) {
                long long mt = 0;
                if (!parseIntField(*mv, 1, 1000000, &mt, where + ".max_tokens", error)) return false;
                hp.maxTokens = static_cast<std::uint32_t>(mt);
            } else {
                hp.maxTokens = hp.size == TuneSize::DecodeT1 ? 128u : 1u;
            }
            t.holdout.push_back(std::move(hp));
        }
    }
    out = std::move(t);
    return true;
}

bool loadTuneTable(const std::string& path, TuneTable& out, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error != nullptr) *error = "候选表打不开: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) {
        if (error != nullptr) *error = "候选表读取失败: " + path;
        return false;
    }
    std::string err;
    if (!parseTuneTable(ss.str(), out, &err)) {
        if (error != nullptr) *error = path + ": " + err;
        return false;
    }
    return true;
}

std::string tuneTableToJson(const TuneTable& table) {
    std::string o;
    o += "{\n";
    o += "  \"version\": " + std::to_string(table.version) + ",\n";
    o += "  \"model\": ";
    jsonEscape(o, table.model);
    o += ",\n  \"protocol\": ";
    jsonEscape(o, table.protocol);
    o += ",\n  \"fingerprint\": {\"spec_md5\": ";
    jsonEscape(o, table.fingerprint.specMd5);
    o += ", \"model\": ";
    jsonEscape(o, table.fingerprint.model);
    o += ", \"device\": ";
    jsonEscape(o, table.fingerprint.device);
    o += ", \"built_from\": ";
    jsonEscape(o, table.fingerprint.builtFrom);
    o += ", \"max_ctx\": ";
    jsonEscape(o, table.fingerprint.maxCtx);
    o += "}";
    o += ",\n  \"sizes\": {\n";
    bool firstSize = true;
    for (int i = 0; i < kTuneSizeCount; ++i) {
        const TuneEntry& e = table.entries[i];
        if (!e.present) continue;
        if (!firstSize) o += ",\n";
        firstSize = false;
        o += "    ";
        jsonEscape(o, tuneSizeKey(static_cast<TuneSize>(i)));
        o += ": {\n";
        o += "      \"tokens\": " + std::to_string(e.tokens) + ",\n";
        o += "      \"label\": ";
        jsonEscape(o, e.label);
        o += ",\n      \"combo\": {";
        bool firstSw = true;
        for (int s = 0; s < kTuneSwitchCount; ++s) {
            if (e.combo[s] == 0) continue;
            if (!firstSw) o += ", ";
            firstSw = false;
            jsonEscape(o, tuneSwitchName(static_cast<TuneSwitch>(s)));
            o += ": 1";
        }
        o += "},\n";
        o += "      \"min_tokens\": " + std::to_string(e.minTokens) + ",\n";
        o += "      \"note\": ";
        jsonEscape(o, e.note);
        o += "\n    }";
    }
    o += "\n  },\n  \"banned\": [";
    for (std::size_t i = 0; i < table.banned.size(); ++i) {
        if (i != 0) o += ",";
        o += "\n    {\"name\": ";
        jsonEscape(o, table.banned[i].name);
        o += ", \"reason\": ";
        jsonEscape(o, table.banned[i].reason);
        o += "}";
    }
    o += table.banned.empty() ? "],\n" : "\n  ],\n";
    o += "  \"holdout\": {\n    \"prompts\": [";
    for (std::size_t i = 0; i < table.holdout.size(); ++i) {
        const TuneHoldoutPrompt& p = table.holdout[i];
        if (i != 0) o += ",";
        o += "\n      {\"id\": ";
        jsonEscape(o, p.id);
        o += ", \"size\": ";
        jsonEscape(o, tuneSizeKey(p.size));
        o += ", \"lang\": ";
        jsonEscape(o, p.lang);
        o += ", \"domain\": ";
        jsonEscape(o, p.domain);
        o += ", \"max_tokens\": " + std::to_string(p.maxTokens) + ", \"text\": ";
        jsonEscape(o, p.text);
        o += "}";
    }
    o += table.holdout.empty() ? "]\n  }\n}\n" : "\n    ]\n  }\n}\n";
    return o;
}

bool saveTuneTable(const std::string& path, const TuneTable& table, std::string* error) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (error != nullptr) *error = "候选表无法写入: " + path;
        return false;
    }
    const std::string json = tuneTableToJson(table);
    out.write(json.data(), static_cast<std::streamsize>(json.size()));
    out.flush();
    if (!out) {
        if (error != nullptr) *error = "候选表写入失败: " + path;
        return false;
    }
    return true;
}

bool parseTuneOverrideText(const std::string& off, const std::string& on,
                           const std::string& allOff, const std::string& sizeKey,
                           TuneOverride* out, std::string* error) {
    TuneOverride ov;
    if (!parseSwitchList(off, &ov.forceOff, "QWEN4EXP_TUNE_OFF", error)) return false;
    if (!parseSwitchList(on, &ov.forceOn, "QWEN4EXP_TUNE_ON", error)) return false;
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        if (ov.forceOff[i] != 0 && ov.forceOn[i] != 0) {
            if (error != nullptr) {
                *error = std::string("QWEN4EXP_TUNE_OFF 与 QWEN4EXP_TUNE_ON 同时指定了 ") +
                         tuneSwitchName(static_cast<TuneSwitch>(i));
            }
            return false;
        }
    }
    if (allOff == "1") {
        ov.allOff = true;
    } else if (!allOff.empty() && allOff != "0") {
        if (error != nullptr) *error = "QWEN4EXP_TUNE_ALL_OFF 只认 \"1\" 或 \"0\"/未设";
        return false;
    }
    if (!sizeKey.empty()) {
        if (!tuneSizeFromKey(sizeKey, &ov.size)) {
            if (error != nullptr) {
                *error = "QWEN4EXP_TUNE_SIZE 未知档位 '" + sizeKey +
                         "'（可用：decode_t1,prefill_t5,prefill_t64,prefill_t256）";
            }
            return false;
        }
        ov.hasSize = true;
    }
    if (out != nullptr) *out = ov;
    return true;
}

bool parseTuneOverrideEnv(TuneOverride* out, std::string* error) {
    auto get = [](const char* name) -> std::string {
        const char* v = std::getenv(name);
        return v != nullptr ? std::string(v) : std::string();
    };
    return parseTuneOverrideText(get("QWEN4EXP_TUNE_OFF"), get("QWEN4EXP_TUNE_ON"),
                                 get("QWEN4EXP_TUNE_ALL_OFF"), get("QWEN4EXP_TUNE_SIZE"),
                                 out, error);
}

TuneCombo tuneEffectiveCombo(const TuneEntry& entry, const TuneOverride& ov,
                             std::uint32_t* minTokens) {
    // K04 强制基线：QWEN4EXP_FORCE_BASELINE=1 → 组合全关、阈值 0（压过表项/override）。
    if (const char* fb = std::getenv("QWEN4EXP_FORCE_BASELINE");
        fb != nullptr && fb[0] == '1' && fb[1] == '\0') {
        if (minTokens != nullptr) *minTokens = 0;
        return tuneComboAllOff();
    }
    TuneCombo c = entry.combo;
    if (ov.allOff) c = tuneComboAllOff();
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        if (ov.forceOff[i] != 0) c[i] = 0;
    }
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        if (ov.forceOn[i] != 0) c[i] = 1;
    }
    if (minTokens != nullptr) *minTokens = entry.minTokens;
    return c;
}

void tuneApplyCombo(const TuneCombo& combo, std::uint32_t minTokens) {
    for (int i = 0; i < kTuneSwitchCount; ++i) {
        setenv(tuneSwitchEnv(static_cast<TuneSwitch>(i)), combo[i] != 0 ? "1" : "0", 1);
    }
    setenv("QWEN4EXP_H06_MIN_TOKENS", std::to_string(minTokens).c_str(), 1);
}

void tuneApplyAllOff() {
    tuneApplyCombo(tuneComboAllOff(), 0);
}

bool tuneCompareTokens(const std::vector<std::int32_t>& tuned,
                       const std::vector<std::int32_t>& baseline, std::size_t* compared,
                       std::int64_t* firstDiff) {
    const std::size_t maxLen = tuned.size() > baseline.size() ? tuned.size() : baseline.size();
    const std::size_t n = maxLen < kTuneCheckSteps ? maxLen : kTuneCheckSteps;
    if (compared != nullptr) *compared = n;
    if (firstDiff != nullptr) *firstDiff = -1;
    if (n == 0) return false;  // 两侧都空 → 失配（没有可对拍的步）
    for (std::size_t i = 0; i < n; ++i) {
        if (i >= tuned.size() || i >= baseline.size() || tuned[i] != baseline[i]) {
            if (firstDiff != nullptr) *firstDiff = static_cast<std::int64_t>(i);
            return false;
        }
    }
    return true;
}

TuneRunOutcome runTunedWithFallback(const std::function<bool(const TuneCombo& combo,
                                                             std::uint32_t minTokens,
                                                             std::vector<std::int32_t>* tokens,
                                                             std::string* error)>& runFn,
                                    const TuneCombo& combo, std::uint32_t minTokens,
                                    const std::vector<std::int32_t>& baselineRef, bool* ok,
                                    std::string* error) {
    TuneRunOutcome outcome;
    if (ok != nullptr) *ok = true;
    auto run = [&](const TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks) -> bool {
        tuneApplyCombo(c, mt);
        std::string rerr;
        if (!runFn(c, mt, toks, &rerr)) {
            if (ok != nullptr) *ok = false;
            if (error != nullptr) *error = rerr.empty() ? "生成失败" : rerr;
            return false;
        }
        return true;
    };
    auto describe = [](const std::vector<std::int32_t>& tuned,
                       const std::vector<std::int32_t>& base, std::size_t compared,
                       std::int64_t firstDiff) -> std::string {
        std::string s = "mismatch at step " + std::to_string(firstDiff) + " of " +
                        std::to_string(compared);
        if (firstDiff >= 0 && static_cast<std::size_t>(firstDiff) < tuned.size() &&
            static_cast<std::size_t>(firstDiff) < base.size()) {
            s += " (tuned=" + std::to_string(tuned[static_cast<std::size_t>(firstDiff)]) +
                 " baseline=" + std::to_string(base[static_cast<std::size_t>(firstDiff)]) + ")";
        } else {
            s += " (长度提前结束)";
        }
        return s;
    };

    // 组合本身全关：单跑一次 G10，无需对拍。
    if (tuneComboIsAllOff(combo)) {
        if (!run(combo, minTokens, &outcome.tokens)) return outcome;
        outcome.detail = "all-off";
        return outcome;
    }

    if (!baselineRef.empty()) {
        // 外部基线 ref：先跑组合 → 对拍；失配则写全关 env 重跑（G10）。
        std::vector<std::int32_t> tuned;
        if (!run(combo, minTokens, &tuned)) return outcome;
        const bool match =
            tuneCompareTokens(tuned, baselineRef, &outcome.compared, &outcome.firstDiff);
        if (match) {
            outcome.tokens = std::move(tuned);
            outcome.detail = "match";
            return outcome;
        }
        const std::string why = describe(tuned, baselineRef, outcome.compared, outcome.firstDiff);
        std::vector<std::int32_t> g10;
        if (!run(tuneComboAllOff(), 0, &g10)) return outcome;
        outcome.tokens = std::move(g10);
        outcome.fallback = true;
        outcome.detail = why + " → all-off (G10 rerun)";
        return outcome;
    }

    // 无外部 ref：先跑全关基线得 ref，再跑组合对拍；失配 → 采用已得的全关结果。
    std::vector<std::int32_t> base;
    if (!run(tuneComboAllOff(), 0, &base)) return outcome;
    std::vector<std::int32_t> tuned;
    if (!run(combo, minTokens, &tuned)) return outcome;
    const bool match = tuneCompareTokens(tuned, base, &outcome.compared, &outcome.firstDiff);
    if (match) {
        outcome.tokens = std::move(tuned);
        outcome.detail = "match (baseline run first)";
        return outcome;
    }
    const std::string why = describe(tuned, base, outcome.compared, outcome.firstDiff);
    outcome.tokens = std::move(base);
    outcome.fallback = true;
    outcome.fromBaselineRun = true;
    outcome.detail = why + " → all-off (baseline run result)";
    // 失配后进程 env 也切回全关（G10 路径），后续任何步骤都不再处于失配组合下。
    tuneApplyCombo(tuneComboAllOff(), 0);
    return outcome;
}

bool loadTuneRefTokens(const std::string& path, std::vector<std::int32_t>* out,
                       std::string* error) {
    std::ifstream in(path);
    if (!in) {
        if (error != nullptr) *error = "基线 ref 打不开: " + path;
        return false;
    }
    std::vector<std::int32_t> toks;
    std::string line;
    std::size_t lineNo = 0;
    while (std::getline(in, line)) {
        ++lineNo;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        std::size_t i = 0;
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (i >= line.size()) continue;
        const std::string trimmed = line.substr(i);
        if (trimmed[0] == '{') {
            // out.jsonl 行：{"step":k,"token":id}（usage 行忽略）
            const std::size_t tp = trimmed.find("\"token\"");
            if (tp == std::string::npos) {
                if (trimmed.find("\"usage\"") != std::string::npos) continue;
                if (error != nullptr) {
                    *error = "基线 ref 第 " + std::to_string(lineNo) + " 行缺 token 字段";
                }
                return false;
            }
            const std::size_t colon = trimmed.find(':', tp);
            if (colon == std::string::npos) {
                if (error != nullptr) *error = "基线 ref 第 " + std::to_string(lineNo) + " 行格式非法";
                return false;
            }
            char* end = nullptr;
            const long v = std::strtol(trimmed.c_str() + colon + 1, &end, 10);
            if (end == trimmed.c_str() + colon + 1 || v < 0) {
                if (error != nullptr) *error = "基线 ref 第 " + std::to_string(lineNo) + " 行 token 非法";
                return false;
            }
            toks.push_back(static_cast<std::int32_t>(v));
        } else {
            char* end = nullptr;
            const long v = std::strtol(trimmed.c_str(), &end, 10);
            if (end == trimmed.c_str() || *end != '\0' || v < 0) {
                if (error != nullptr) *error = "基线 ref 第 " + std::to_string(lineNo) + " 行非法";
                return false;
            }
            toks.push_back(static_cast<std::int32_t>(v));
        }
    }
    if (toks.empty()) {
        if (error != nullptr) *error = "基线 ref 为空: " + path;
        return false;
    }
    if (out != nullptr) *out = std::move(toks);
    return true;
}

}  // namespace engine
