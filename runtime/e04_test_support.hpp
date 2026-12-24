// runtime/e04_test_support.hpp —— E04 自测的共享骨架（只给测试用）。
//
// 权威设计：docs/engine/design/E-kernels.md（v3.4）§4.1 / §4.3 / §4.4（期望文件
// 格式、参照独立性、NaN 口径）、§7.2（测试骨架）。
//
// 本头只做三件事：
//   1) loadExpectation：读一个期望文件（头几行 key value，之后按段
//      `input <名字>` / `expected`，段内每行一个 float.hex()）。
//   2) copyInput：把期望文件里的输入段装进 float32 缓冲。
//   3) compareBuffers：逐元素比对（比较在 double 下做）。
//
// 约束：
//   - C++ 侧不生成输入、不重算参照、不重算容差：输入、期望、atol / rtol 全部
//     来自期望文件（生成脚本 tests/runtime/e04/gen_e04_expectations.py 独占）。
//   - 十六进制浮点用 strtod 解析（十六进制形式不依赖 locale 的小数点）。
//   - 比对规则（设计 §4.3）：两边都是 NaN 算相等；+0 / −0 不区分；Inf 不测。
//   - E04.01 的 20 个老期望文件没有 rope 的头字段；这里的新字段都有缺省值，
//     老文件照旧能读。
#ifndef RT_E04_TEST_SUPPORT_HPP
#define RT_E04_TEST_SUPPORT_HPP

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace e04test {

// 一个期望用例的全部内容。
struct Expectation {
    std::string name;
    std::string kernel;
    std::uint32_t n = 0;
    // rope 的头字段（设计 §4.4）：只有 rope 的期望文件有这些字段。
    std::uint32_t n_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t n_dims_rot = 0;
    double freq_base = 0.0;
    std::array<std::uint32_t, 4> sections{};
    std::array<std::uint32_t, 4> pos{};
    double eps = 0.0;
    double atol = 0.0;
    double rtol = 0.0;
    std::vector<std::string> input_names;   // 段名，如 "x" / "w"
    std::vector<std::vector<double>> inputs; // 与 input_names 同序
    std::vector<double> expected;           // 期望输出
};

// 解析一个浮点记号：十六进制浮点（Python 的 float.hex()）、nan、inf。
inline bool parseFloatToken(const std::string& token, double& out, std::string& error) {
    if (token.empty()) {
        error = "empty float token";
        return false;
    }
    if (token == "nan") {
        out = std::nan("");
        return true;
    }
    if (token == "inf" || token == "+inf") {
        out = HUGE_VAL;
        return true;
    }
    if (token == "-inf") {
        out = -HUGE_VAL;
        return true;
    }
    const char* begin = token.c_str();
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin || *end != '\0') {
        error = "cannot parse float token: " + token;
        return false;
    }
    out = value;
    return true;
}

inline std::string trim(const std::string& text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\r')) {
        ++begin;
    }
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r')) {
        --end;
    }
    return text.substr(begin, end - begin);
}

// 读一个期望文件。失败时 error 里给出可读原因。
inline bool loadExpectation(const std::string& dir, const std::string& name, Expectation& out,
                            std::string& error) {
    const std::string path = dir + "/" + name + ".txt";
    std::ifstream file(path);
    if (!file) {
        error = "cannot open expectation file: " + path;
        return false;
    }

    out = Expectation();
    out.name = name;

    enum class Section { None, Input, Expected };
    Section section = Section::None;
    std::string line;
    std::size_t lineNumber = 0;
    while (std::getline(file, line)) {
        ++lineNumber;
        const std::string text = trim(line);
        if (text.empty()) continue;

        if (text.rfind("input ", 0) == 0) {
            out.input_names.push_back(trim(text.substr(6)));
            out.inputs.emplace_back();
            section = Section::Input;
            continue;
        }
        if (text == "expected") {
            section = Section::Expected;
            continue;
        }

        // 头几行的 key value。
        const std::size_t space = text.find(' ');
        if (space != std::string::npos) {
            const std::string key = text.substr(0, space);
            const std::string value = trim(text.substr(space + 1));
            if (key == "name" && section == Section::None) {
                out.name = value;
                continue;
            }
            if (key == "kernel" && section == Section::None) {
                out.kernel = value;
                continue;
            }
            if (key == "n" && section == Section::None) {
                out.n = static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
                continue;
            }
            if ((key == "n_heads" || key == "head_dim" || key == "n_dims_rot") &&
                section == Section::None) {
                const std::uint32_t parsed =
                    static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
                if (key == "n_heads") {
                    out.n_heads = parsed;
                } else if (key == "head_dim") {
                    out.head_dim = parsed;
                } else {
                    out.n_dims_rot = parsed;
                }
                continue;
            }
            if ((key == "sections" || key == "pos") && section == Section::None) {
                std::array<std::uint32_t, 4> parsed{};
                const char* cursor = value.c_str();
                std::size_t count = 0;
                while (count < parsed.size()) {
                    char* end = nullptr;
                    const unsigned long item = std::strtoul(cursor, &end, 10);
                    if (end == cursor) {
                        error = path + ":" + std::to_string(lineNumber) + ": bad " + key + " list";
                        return false;
                    }
                    parsed[count++] = static_cast<std::uint32_t>(item);
                    cursor = end;
                    while (*cursor == ' ' || *cursor == '\t') ++cursor;
                }
                if (key == "sections") {
                    out.sections = parsed;
                } else {
                    out.pos = parsed;
                }
                continue;
            }
            if ((key == "eps" || key == "atol" || key == "rtol" || key == "freq_base") &&
                section == Section::None) {
                double parsed = 0.0;
                std::string reason;
                if (!parseFloatToken(value, parsed, reason)) {
                    error = path + ":" + std::to_string(lineNumber) + ": " + reason;
                    return false;
                }
                if (key == "eps") {
                    out.eps = parsed;
                } else if (key == "atol") {
                    out.atol = parsed;
                } else if (key == "rtol") {
                    out.rtol = parsed;
                } else {
                    out.freq_base = parsed;
                }
                continue;
            }
        }

        // 数据行。
        if (section == Section::None) {
            error = path + ":" + std::to_string(lineNumber) + ": data line before any section";
            return false;
        }
        double parsed = 0.0;
        std::string reason;
        if (!parseFloatToken(text, parsed, reason)) {
            error = path + ":" + std::to_string(lineNumber) + ": " + reason;
            return false;
        }
        if (section == Section::Input) {
            if (out.inputs.empty()) {
                error = path + ":" + std::to_string(lineNumber) + ": input data without a name";
                return false;
            }
            out.inputs.back().push_back(parsed);
        } else {
            out.expected.push_back(parsed);
        }
    }

    if (out.kernel.empty()) {
        error = path + ": missing kernel header";
        return false;
    }
    if (out.expected.empty()) {
        error = path + ": missing expected section";
        return false;
    }
    if (out.expected.size() != out.n) {
        error = path + ": expected section has " + std::to_string(out.expected.size()) +
                " values, n is " + std::to_string(out.n);
        return false;
    }
    for (std::size_t i = 0; i < out.inputs.size(); ++i) {
        if (out.inputs[i].size() != out.n) {
            error = path + ": input section '" + out.input_names[i] + "' has " +
                    std::to_string(out.inputs[i].size()) + " values, n is " + std::to_string(out.n);
            return false;
        }
    }
    return true;
}

// 把一段输入装进 float32 缓冲（期望文件里的值已是 float32 精确可表示的）。
inline void copyInput(void* destination, const std::vector<double>& values) {
    float* out = static_cast<float*>(destination);
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[i] = static_cast<float>(values[i]);
    }
}

// 逐元素比对：|double(actual) − expected| ≤ atol + rtol·|expected|。
// 两边都是 NaN 算相等；+0 / −0 不区分（公式本身把两者都判相等）。
inline bool compareBuffers(const float* actual, const std::vector<double>& expected, double atol,
                            double rtol, std::string& error) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double got = static_cast<double>(actual[i]);
        const double want = expected[i];
        if (std::isnan(got) && std::isnan(want)) continue;
        if (std::isnan(got) != std::isnan(want)) {
            error = "index " + std::to_string(i) + ": NaN mismatch (actual=" + std::to_string(got) +
                    ", expected=" + std::to_string(want) + ")";
            return false;
        }
        const double limit = atol + rtol * std::fabs(want);
        const double diff = std::fabs(got - want);
        if (!(diff <= limit)) {
            std::ostringstream message;
            message << "index " << i << ": actual=" << got << " expected=" << want
                    << " diff=" << diff << " limit=" << limit;
            error = message.str();
            return false;
        }
    }
    return true;
}

}  // namespace e04test

#endif  // RT_E04_TEST_SUPPORT_HPP
