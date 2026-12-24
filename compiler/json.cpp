// compiler/json.cpp —— 最小 JSON 解析器与写出器实现（卡 F03.plan.01）。
#include "json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace compiler {
namespace json {

Value Value::null() { return Value{}; }

Value Value::boolean(bool b) {
    Value v;
    v.type = Type::Bool;
    v.boolValue = b;
    return v;
}

Value Value::integer(std::int64_t i) {
    Value v;
    v.type = Type::Number;
    v.isInteger = true;
    v.intValue = i;
    v.numberValue = static_cast<double>(i);
    return v;
}

Value Value::number(double d) {
    Value v;
    v.type = Type::Number;
    v.isInteger = false;
    v.numberValue = d;
    return v;
}

Value Value::string(std::string s) {
    Value v;
    v.type = Type::String;
    v.stringValue = std::move(s);
    return v;
}

Value Value::array() {
    Value v;
    v.type = Type::Array;
    return v;
}

Value Value::object() {
    Value v;
    v.type = Type::Object;
    return v;
}

const Value* Value::find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& entry : objectValue) {
        if (entry.first == key) return &entry.second;
    }
    return nullptr;
}

void Value::set(std::string key, Value value) {
    if (type != Type::Object) {
        type = Type::Object;
        objectValue.clear();
    }
    objectValue.emplace_back(std::move(key), std::move(value));
}

void Value::push(Value value) {
    if (type != Type::Array) {
        type = Type::Array;
        arrayValue.clear();
    }
    arrayValue.push_back(std::move(value));
}

// ---------------------------------------------------------------------------
// 解析
// ---------------------------------------------------------------------------

namespace {

class Parser {
  public:
    Parser(std::string_view text, int maxDepth) : text_(text), maxDepth_(maxDepth) {}

    bool parseDocument(Value* out) {
        skipWhitespace();
        if (!parseValue(out, 0)) return false;
        skipWhitespace();
        if (pos_ != text_.size()) return fail("JSON 文档结尾有多余内容");
        return true;
    }

    const std::string& message() const { return message_; }
    std::size_t errorOffset() const { return errorOffset_; }

  private:
    bool fail(const std::string& msg) {
        if (message_.empty()) {
            message_ = msg;
            errorOffset_ = pos_;
        }
        return false;
    }

    void skipWhitespace() {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parseValue(Value* out, int depth) {
        skipWhitespace();
        if (pos_ >= text_.size()) return fail("JSON 意外结束");
        const char c = text_[pos_];
        switch (c) {
            case '{': return parseObject(out, depth);
            case '[': return parseArray(out, depth);
            case '"': {
                std::string s;
                if (!parseString(&s)) return false;
                *out = Value::string(std::move(s));
                return true;
            }
            case 't':
                if (!consumeLiteral("true")) return false;
                *out = Value::boolean(true);
                return true;
            case 'f':
                if (!consumeLiteral("false")) return false;
                *out = Value::boolean(false);
                return true;
            case 'n':
                if (!consumeLiteral("null")) return false;
                *out = Value::null();
                return true;
            default:
                if (c == '-' || (c >= '0' && c <= '9')) return parseNumber(out);
                return fail("JSON 值非法");
        }
    }

    bool consumeLiteral(const char* lit) {
        const std::size_t n = std::strlen(lit);
        if (text_.size() - pos_ < n || text_.compare(pos_, n, lit) != 0) {
            return fail(std::string("JSON 期望字面量 ") + lit);
        }
        pos_ += n;
        return true;
    }

    bool parseObject(Value* out, int depth) {
        if (depth + 1 > maxDepth_) return fail("JSON 嵌套超过深度上限 64");
        ++pos_;  // '{'
        Value obj = Value::object();
        skipWhitespace();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            *out = std::move(obj);
            return true;
        }
        while (true) {
            skipWhitespace();
            if (pos_ >= text_.size() || text_[pos_] != '"') {
                return fail("JSON object 键必须是字符串");
            }
            std::string key;
            if (!parseString(&key)) return false;
            skipWhitespace();
            if (pos_ >= text_.size() || text_[pos_] != ':') {
                return fail("JSON object 键后缺少 ':'");
            }
            ++pos_;
            Value val;
            if (!parseValue(&val, depth + 1)) return false;
            obj.objectValue.emplace_back(std::move(key), std::move(val));
            skipWhitespace();
            if (pos_ >= text_.size()) return fail("JSON object 未闭合");
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == '}') {
                ++pos_;
                *out = std::move(obj);
                return true;
            }
            return fail("JSON object 成员间缺少 ',' 或 '}'");
        }
    }

    bool parseArray(Value* out, int depth) {
        if (depth + 1 > maxDepth_) return fail("JSON 嵌套超过深度上限 64");
        ++pos_;  // '['
        Value arr = Value::array();
        skipWhitespace();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            *out = std::move(arr);
            return true;
        }
        while (true) {
            Value val;
            if (!parseValue(&val, depth + 1)) return false;
            arr.arrayValue.push_back(std::move(val));
            skipWhitespace();
            if (pos_ >= text_.size()) return fail("JSON array 未闭合");
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == ']') {
                ++pos_;
                *out = std::move(arr);
                return true;
            }
            return fail("JSON array 元素间缺少 ',' 或 ']'");
        }
    }

    static void appendUtf8(std::string* out, std::uint32_t cp) {
        if (cp <= 0x7F) {
            out->push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parseHex4(std::uint32_t* out) {
        if (text_.size() - pos_ < 4) return fail("JSON \\u 转义不完整");
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_ + static_cast<std::size_t>(i)];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                return fail("JSON \\u 转义含非法十六进制字符");
            }
        }
        pos_ += 4;
        *out = v;
        return true;
    }

    bool parseString(std::string* out) {
        ++pos_;  // '"'
        std::string s;
        while (true) {
            if (pos_ >= text_.size()) return fail("JSON 字符串未闭合");
            const unsigned char c = static_cast<unsigned char>(text_[pos_]);
            if (c == '"') {
                ++pos_;
                *out = std::move(s);
                return true;
            }
            if (c == '\\') {
                ++pos_;
                if (pos_ >= text_.size()) return fail("JSON 转义不完整");
                const char e = text_[pos_++];
                switch (e) {
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '/': s.push_back('/'); break;
                    case 'b': s.push_back('\b'); break;
                    case 'f': s.push_back('\f'); break;
                    case 'n': s.push_back('\n'); break;
                    case 'r': s.push_back('\r'); break;
                    case 't': s.push_back('\t'); break;
                    case 'u': {
                        std::uint32_t cp = 0;
                        if (!parseHex4(&cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            // 高代理项：必须紧跟 \uDC00-\uDFFF。
                            if (text_.size() - pos_ < 2 || text_[pos_] != '\\' ||
                                text_[pos_ + 1] != 'u') {
                                return fail("JSON 代理对不完整");
                            }
                            pos_ += 2;
                            std::uint32_t low = 0;
                            if (!parseHex4(&low)) return false;
                            if (low < 0xDC00 || low > 0xDFFF) return fail("JSON 低代理项非法");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            return fail("JSON 孤立低代理项");
                        }
                        appendUtf8(&s, cp);
                        break;
                    }
                    default: return fail("JSON 未知转义序列");
                }
                continue;
            }
            if (c < 0x20) return fail("JSON 字符串含未转义控制字符");
            s.push_back(static_cast<char>(c));
            ++pos_;
        }
    }

    bool parseNumber(Value* out) {
        const std::size_t start = pos_;
        bool isInteger = true;
        if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
        if (pos_ >= text_.size()) return fail("JSON 数字不完整");
        if (text_[pos_] == '0') {
            ++pos_;
        } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
        } else {
            return fail("JSON 数字非法");
        }
        if (pos_ < text_.size() && text_[pos_] == '.') {
            isInteger = false;
            ++pos_;
            if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
                return fail("JSON 数字小数点后缺数字");
            }
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            isInteger = false;
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
            if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
                return fail("JSON 数字指数缺数字");
            }
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
        }
        const std::string token(text_.substr(start, pos_ - start));
        if (isInteger) {
            std::int64_t v = 0;
            const char* begin = token.data();
            const char* end = token.data() + token.size();
            const auto res = std::from_chars(begin, end, v);
            if (res.ec != std::errc() || res.ptr != end) {
                return fail("JSON 整数超出 int64 范围");
            }
            *out = Value::integer(v);
            return true;
        }
        char* endPtr = nullptr;
        const double d = std::strtod(token.c_str(), &endPtr);
        if (endPtr == nullptr || *endPtr != '\0') return fail("JSON 浮点数非法");
        if (!std::isfinite(d)) return fail("JSON 浮点数溢出");
        *out = Value::number(d);
        return true;
    }

    std::string_view text_;
    std::size_t pos_ = 0;
    int maxDepth_ = 64;
    std::string message_;
    std::size_t errorOffset_ = 0;
};

}  // namespace

ParseStatus parse(std::string_view text, Value* out, int maxDepth) {
    ParseStatus status;
    if (out == nullptr) {
        status.ok = false;
        status.message = "输出指针为空";
        return status;
    }
    if (maxDepth <= 0) maxDepth = 64;
    Parser parser(text, maxDepth);
    if (!parser.parseDocument(out)) {
        status.ok = false;
        status.message = parser.message();
        status.offset = parser.errorOffset();
    }
    return status;
}

// ---------------------------------------------------------------------------
// 写出
// ---------------------------------------------------------------------------

namespace {

void appendEscaped(std::string* out, const std::string& s) {
    out->push_back('"');
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out->append("\\\""); break;
            case '\\': out->append("\\\\"); break;
            case '\b': out->append("\\b"); break;
            case '\f': out->append("\\f"); break;
            case '\n': out->append("\\n"); break;
            case '\r': out->append("\\r"); break;
            case '\t': out->append("\\t"); break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out->append(buf);
                } else {
                    out->push_back(ch);
                }
                break;
        }
    }
    out->push_back('"');
}

void appendNumber(std::string* out, const Value& v) {
    if (v.isInteger) {
        out->append(std::to_string(v.intValue));
        return;
    }
    if (!std::isfinite(v.numberValue)) {
        out->append("null");
        return;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v.numberValue);
    out->append(buf);
}

// 可内联判定：标量、纯标量数组、纯标量（或纯标量数组）字段的 object。
bool isInline(const Value& v) {
    switch (v.type) {
        case Value::Type::Null:
        case Value::Type::Bool:
        case Value::Type::Number:
        case Value::Type::String:
            return true;
        case Value::Type::Array:
            for (const Value& e : v.arrayValue) {
                if (e.type == Value::Type::Object || e.type == Value::Type::Array) return false;
            }
            return true;
        case Value::Type::Object:
            for (const auto& kv : v.objectValue) {
                if (!isInline(kv.second)) return false;
                if (kv.second.type == Value::Type::Object) return false;
            }
            return true;
    }
    return false;
}

void writeIndent(std::string* out, int level) {
    out->push_back('\n');
    out->append(static_cast<std::size_t>(level) * 2, ' ');
}

void writeValue(std::string* out, const Value& v, bool pretty, int level) {
    switch (v.type) {
        case Value::Type::Null:
            out->append("null");
            return;
        case Value::Type::Bool:
            out->append(v.boolValue ? "true" : "false");
            return;
        case Value::Type::Number:
            appendNumber(out, v);
            return;
        case Value::Type::String:
            appendEscaped(out, v.stringValue);
            return;
        case Value::Type::Array: {
            if (v.arrayValue.empty()) {
                out->append("[]");
                return;
            }
            if (!pretty || isInline(v)) {
                out->push_back('[');
                for (std::size_t i = 0; i < v.arrayValue.size(); ++i) {
                    if (i != 0) out->push_back(',');
                    writeValue(out, v.arrayValue[i], false, level);
                }
                out->push_back(']');
                return;
            }
            out->push_back('[');
            for (std::size_t i = 0; i < v.arrayValue.size(); ++i) {
                if (i != 0) out->push_back(',');
                writeIndent(out, level + 1);
                writeValue(out, v.arrayValue[i], true, level + 1);
            }
            writeIndent(out, level);
            out->push_back(']');
            return;
        }
        case Value::Type::Object: {
            if (v.objectValue.empty()) {
                out->append("{}");
                return;
            }
            if (!pretty || isInline(v)) {
                out->push_back('{');
                for (std::size_t i = 0; i < v.objectValue.size(); ++i) {
                    if (i != 0) out->push_back(',');
                    appendEscaped(out, v.objectValue[i].first);
                    out->push_back(':');
                    writeValue(out, v.objectValue[i].second, false, level);
                }
                out->push_back('}');
                return;
            }
            out->push_back('{');
            for (std::size_t i = 0; i < v.objectValue.size(); ++i) {
                if (i != 0) out->push_back(',');
                writeIndent(out, level + 1);
                appendEscaped(out, v.objectValue[i].first);
                out->append(": ");
                writeValue(out, v.objectValue[i].second, true, level + 1);
            }
            writeIndent(out, level);
            out->push_back('}');
            return;
        }
    }
}

}  // namespace

std::string serialize(const Value& value, bool pretty) {
    std::string out;
    writeValue(&out, value, pretty, 0);
    return out;
}

}  // namespace json
}  // namespace compiler
