// runtime/e05_test_support.hpp —— E05 gemv 自测专用（只给测试用的头）。
//
// 权威设计：docs/engine/design/E-gemv.md（v2.1）§7.2（加载/装填/比对骨架）、
// §7.3（期望文件格式：头字段 rows / weight_bytes / weight_bytes_read / x_nnz、
// input x 稀疏段、weights 十六进制字节段、expected 段）、§4.3（比对口径）。
//
// 职责（设计 §7.2，只有三条）：
//   1. loadExpectation：读期望文件（含输入与权重），C++ 侧不生成任何输入值；
//   2. copyInput / copyWeights：把文件里的值搬进缓冲（输入 double→float，
//      权重按字节 memcpy）；
//   3. compareBuffers：double 域逐元素比对。
//
// 约束：
//   - 本头不重算容差：atol / rtol 由生成脚本按设计 §4.2 算好写进文件，这里只读；
//   - 浮点 token 用 strtod 解析（十六进制浮点不依赖 locale）；
//   - 比对规则：两边都是 NaN 算相等、+0 / −0 不区分、Inf 不测（§4.3）；
//   - 头字段 weight_bytes_read / x_nnz 缺省 0；atol / rtol 缺省 0（逐位相等判定），
//     老文件缺字段照旧能读。
#ifndef RT_E05_TEST_SUPPORT_HPP
#define RT_E05_TEST_SUPPORT_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace e05test {

struct Expectation {
    std::string name;
    std::string kernel;
    std::uint32_t n = 0;
    std::uint32_t rows = 0;
    std::uint64_t weight_bytes = 0;       // weights 段的总字节数
    std::uint64_t weight_bytes_read = 0;  // 入口出参的期望值；缺省 0 = 按格式现算 rows·stride（见 gemvExpectedRead）
    std::uint32_t x_nnz = 0;              // > 0 时 input x 段是稀疏写法（K 行 index value）
    double atol = 0.0;
    double rtol = 0.0;
    std::vector<double> x;                // n 个（稀疏段补齐后的稠密形式）
    std::vector<unsigned char> weights;   // rows × stride 的连续字节流（小端原样）
    std::vector<double> expected;         // rows 个
};

// 权重段步长（字节，设计 §1.2 / §6.1）：F32 = n·4；BF16 = n·2；
// Q8_0 = ceil(n/32)·34；IQ4_NL = ceil(n/32)·18。未知 kernel 返回 0。
inline std::uint64_t gemvStrideBytes(const std::string& kernel, std::uint32_t n) {
    if (kernel == "gemv_f32") {
        return static_cast<std::uint64_t>(n) * 4u;
    }
    if (kernel == "gemv_bf16") {
        return static_cast<std::uint64_t>(n) * 2u;
    }
    if (kernel == "gemv_q8_0") {
        return ((static_cast<std::uint64_t>(n) + 31u) / 32u) * 34u;
    }
    if (kernel == "gemv_iq4_nl") {
        return ((static_cast<std::uint64_t>(n) + 31u) / 32u) * 18u;
    }
    // Q4_K：256 元素 / 144 字节块（.03；设计 §1.2 公式补全到 Q4_K）。
    if (kernel == "gemv_q4_k") {
        return ((static_cast<std::uint64_t>(n) + 255u) / 256u) * 144u;
    }
    return 0;
}

// weightBytesRead 的期望值（设计 §6.1）：期望文件头给了 weight_bytes_read 就用
// 文件值；没给就按格式现算 rows·stride —— 量化格式的 stride 是
// ceil(n/32)·块字节，不是 rows·n·元素大小。
inline std::uint64_t gemvExpectedRead(std::uint64_t readFromFile, const std::string& kernel,
                                      std::uint32_t n, std::uint32_t rows) {
    if (readFromFile != 0) {
        return readFromFile;
    }
    return gemvStrideBytes(kernel, n) * static_cast<std::uint64_t>(rows);
}

// 特判 nan / inf / +inf / -inf；其余用 strtod 全串消费。
inline double parseFloatToken(const std::string& token, const std::string& path,
                              int lineNumber, std::string& error) {
    if (token.empty()) {
        error = path + ":" + std::to_string(lineNumber) + ": empty float token";
        return 0.0;
    }
    if (token == "nan") {
        return std::nan("");
    }
    if (token == "inf" || token == "+inf") {
        return HUGE_VAL;
    }
    if (token == "-inf") {
        return -HUGE_VAL;
    }
    const char* begin = token.c_str();
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin || *end != '\0') {
        error = path + ":" + std::to_string(lineNumber) + ": bad float token '" + token + "'";
        return 0.0;
    }
    return value;
}

// 去空格 / 制表 / 回车（不动换行）。
inline std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string::npos) {
        return std::string();
    }
    const auto last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

// 解析无符号整数（10 进制，全串消费）。
inline bool parseUnsigned(const std::string& token, unsigned long long& out) {
    if (token.empty()) {
        return false;
    }
    const char* begin = token.c_str();
    char* end = nullptr;
    const unsigned long long value = std::strtoul(begin, &end, 10);
    if (end == begin || *end != '\0') {
        return false;
    }
    out = value;
    return true;
}

inline bool loadExpectation(const std::string& dir, const std::string& name,
                            Expectation& out, std::string& error) {
    const std::string path = dir + "/" + name + ".txt";
    std::ifstream stream(path);
    if (!stream) {
        error = "cannot open expectation file: " + path;
        return false;
    }
    out = Expectation{};
    out.name = name;

    enum class Section { None, Input, Weights, Expected };
    Section section = Section::None;

    std::string line;
    int lineNumber = 0;
    std::size_t inputCount = 0;   // 稀疏模式下是已见 (index, value) 行数
    bool sawWeightsSection = false;
    while (std::getline(stream, line)) {
        ++lineNumber;
        const std::string text = trim(line);
        if (text.empty()) {
            continue;
        }

        if (text == "expected") {
            section = Section::Expected;
            continue;
        }
        if (text == "weights") {
            section = Section::Weights;
            sawWeightsSection = true;
            continue;
        }
        if (text.rfind("input ", 0) == 0) {
            if (trim(text.substr(6)) != "x") {
                error = path + ":" + std::to_string(lineNumber) + ": unknown input section '" +
                        text.substr(6) + "' (only 'input x' is defined for gemv)";
                return false;
            }
            section = Section::Input;
            inputCount = 0;
            continue;
        }

        if (section == Section::None) {
            // 头字段：只认 key value（带空格）；其余带空格的行按数据行处理会报错。
            const auto space = text.find(' ');
            if (space == std::string::npos) {
                error = path + ":" + std::to_string(lineNumber) + ": data line before any section";
                return false;
            }
            const std::string key = trim(text.substr(0, space));
            const std::string value = trim(text.substr(space + 1));
            if (key == "kernel") {
                out.kernel = value;
            } else if (key == "n") {
                unsigned long long parsed = 0;
                if (!parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad n '" + value + "'";
                    return false;
                }
                out.n = static_cast<std::uint32_t>(parsed);
            } else if (key == "rows") {
                unsigned long long parsed = 0;
                if (!parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad rows '" + value + "'";
                    return false;
                }
                out.rows = static_cast<std::uint32_t>(parsed);
            } else if (key == "weight_bytes") {
                unsigned long long parsed = 0;
                if (!parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad weight_bytes '" + value + "'";
                    return false;
                }
                out.weight_bytes = parsed;
            } else if (key == "weight_bytes_read") {
                unsigned long long parsed = 0;
                if (!parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) +
                            ": bad weight_bytes_read '" + value + "'";
                    return false;
                }
                out.weight_bytes_read = parsed;
            } else if (key == "x_nnz") {
                unsigned long long parsed = 0;
                if (!parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad x_nnz '" + value + "'";
                    return false;
                }
                out.x_nnz = static_cast<std::uint32_t>(parsed);
            } else if (key == "atol") {
                out.atol = parseFloatToken(value, path, lineNumber, error);
                if (!error.empty()) {
                    return false;
                }
            } else if (key == "rtol") {
                out.rtol = parseFloatToken(value, path, lineNumber, error);
                if (!error.empty()) {
                    return false;
                }
            } else {
                error = path + ":" + std::to_string(lineNumber) + ": unknown header key '" + key + "'";
                return false;
            }
            continue;
        }

        if (section == Section::Input) {
            if (out.x_nnz > 0) {
                // 稀疏写法：x_nnz 行 "index value"，其余下标补 +0.0（§7.3）。
                const auto space = text.find(' ');
                if (space == std::string::npos) {
                    error = path + ":" + std::to_string(lineNumber) +
                            ": sparse x line must be 'index value'";
                    return false;
                }
                unsigned long long index = 0;
                if (!parseUnsigned(trim(text.substr(0, space)), index) || index >= out.n) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad sparse x index";
                    return false;
                }
                if (out.x.size() <= index) {
                    out.x.resize(out.n, 0.0);
                }
                if (out.x[index] != 0.0) {
                    error = path + ":" + std::to_string(lineNumber) + ": duplicate sparse x index";
                    return false;
                }
                out.x[index] = parseFloatToken(trim(text.substr(space + 1)), path, lineNumber, error);
                if (!error.empty()) {
                    return false;
                }
                ++inputCount;
            } else {
                out.x.push_back(parseFloatToken(text, path, lineNumber, error));
                if (!error.empty()) {
                    return false;
                }
            }
            continue;
        }

        if (section == Section::Weights) {
            // 十六进制字节（§7.3）：每行偶数个十六进制字符，逐对还原成字节。
            if (text.size() % 2 != 0) {
                error = path + ":" + std::to_string(lineNumber) + ": weights line has odd length";
                return false;
            }
            for (std::size_t i = 0; i < text.size(); i += 2) {
                const std::string byteText = text.substr(i, 2);
                char* end = nullptr;
                const unsigned long byte =
                    std::strtoul(byteText.c_str(), &end, 16);
                if (end != byteText.c_str() + 2) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad weights hex '" +
                            byteText + "'";
                    return false;
                }
                out.weights.push_back(static_cast<unsigned char>(byte));
            }
            continue;
        }

        // Section::Expected
        out.expected.push_back(parseFloatToken(text, path, lineNumber, error));
        if (!error.empty()) {
            return false;
        }
    }

    if (out.kernel.empty()) {
        error = path + ": missing kernel";
        return false;
    }
    if (out.n == 0 || out.rows == 0) {
        error = path + ": missing n or rows";
        return false;
    }
    if (out.x_nnz > 0) {
        if (out.x.empty()) {
            out.x.assign(out.n, 0.0);
        }
        if (out.x.size() != out.n) {
            error = path + ": sparse x did not cover n entries";
            return false;
        }
        if (inputCount != out.x_nnz) {
            error = path + ": sparse x line count " + std::to_string(inputCount) +
                    " != x_nnz " + std::to_string(out.x_nnz);
            return false;
        }
    } else if (out.x.size() != out.n) {
        error = path + ": input x has " + std::to_string(out.x.size()) +
                " entries, expected n = " + std::to_string(out.n);
        return false;
    }
    if (!sawWeightsSection) {
        error = path + ": missing weights section";
        return false;
    }
    if (out.weight_bytes == 0 || out.weights.size() != out.weight_bytes) {
        error = path + ": weights byte count " + std::to_string(out.weights.size()) +
                " != weight_bytes " + std::to_string(out.weight_bytes);
        return false;
    }
    if (out.expected.empty() || out.expected.size() != out.rows) {
        error = path + ": expected has " + std::to_string(out.expected.size()) +
                " entries, expected rows = " + std::to_string(out.rows);
        return false;
    }
    return true;
}

// 把 x 段的值搬进缓冲（double → float，与 E04 相同的收窄口径）。
inline void copyInput(void* destination, const std::vector<double>& values) {
    float* out = static_cast<float*>(destination);
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[i] = static_cast<float>(values[i]);
    }
}

// 权重字节按原样 memcpy（小端字节流，内核按格式自行解码）。
inline void copyWeights(void* destination, const std::vector<unsigned char>& weights) {
    if (!weights.empty()) {
        std::memcpy(destination, weights.data(), weights.size());
    }
}

// double 域逐元素比对（§4.3）：NaN==NaN 相等、±0 不区分、Inf 不测。
// 失败信息带下标与 actual / expected / diff / limit。
inline bool compareBuffers(const float* actual, const std::vector<double>& expected,
                           double atol, double rtol, std::string& error) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double want = expected[i];
        const double got = static_cast<double>(actual[i]);
        if (std::isnan(want) && std::isnan(got)) {
            continue;
        }
        if (std::isnan(want) || std::isnan(got)) {
            std::ostringstream text;
            text << "index " << i << ": actual=" << got << " expected=" << want
                 << " (single-sided NaN)";
            error = text.str();
            return false;
        }
        const double limit = atol + rtol * std::fabs(want);
        const double diff = std::fabs(got - want);
        if (!(diff <= limit)) {
            std::ostringstream text;
            text << "index " << i << ": actual=" << got << " expected=" << want
                 << " diff=" << diff << " limit=" << limit;
            error = text.str();
            return false;
        }
    }
    return true;
}

}  // namespace e05test

#endif  // RT_E05_TEST_SUPPORT_HPP
