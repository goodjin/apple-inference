// runtime/e06_test_support.hpp —— E06 gemm 自测专用（只给测试用的头）。
//
// 权威设计：docs/engine/design/E-gemm.md（v3.2）§7.1（公开接口签名、缓冲口径）、
// §7.2（用例表与缓冲口径）、§7.3（期望文件格式）、§4.3（比对口径）。
//
// 职责（四类操作，入参出参都以 E06Expectation 为中心）：
//   1. loadE06Expectation：读期望文件（头字段 + weights 段 + input x 段 +
//      expected 段），C++ 侧不生成任何输入值；
//   2. fillE06Buffers：按 E06Tail 口径分配 W / x / y 三个缓冲并装填
//      （x 的哨兵尾 = 1.0e18f，y 的哨兵尾 = 0x7F7FFFFF）；
//   3. compareE06Numeric / checkE06Sentinels：double 域逐元素比对 + 哨兵尾
//      逐字节未变断言；
//   4. runE06Cross：tokens=1 时 E06 与 E05 的逐位对照（设计 §4.5）。
//
// 约束：
//   - 本头不重算容差：atol / rtol 由生成脚本按设计 §4.3 算好写进文件，这里只读；
//   - 浮点 token 用 strtod 解析（十六进制浮点不依赖 locale）；
//   - 比对规则：两边都是 NaN 算相等、+0 / −0 不区分、Inf 不测（§4.3.1）；
//   - 公开签名（设计 §7.1）是冻结的：.02 / .03 只调用、不重定义。
//
// 偏离设计（一条，需主管知悉）：设计 §7.1 的 fillE06Buffers 只回三个 BufferId，
// 而自测还要断言哨兵尾（checkE06Sentinels 要主机指针），而 BufferPool 没有
// 「按 BufferId 查主机指针」的公开接口（runtime/buffer.hpp 只有 allocate 时
// 回指针）。因此本头给 fillE06Buffers 加了一个重载：多回 x / y 的主机指针。
// 冻结的八参数签名一字未改、仍可照旧调用。
#ifndef RT_E06_TEST_SUPPORT_HPP
#define RT_E06_TEST_SUPPORT_HPP

#include "buffer.hpp"
#include "device.hpp"
#include "gemm.hpp"
#include "gemv.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace e06test {

// 一个期望文件头 + 段（解析自设计 §7.3 的格式）。
struct E06Expectation {
    std::string kernel;                // gemm_q4_k / gemm_q8_0 / gemm_bf16 / gemm_iq4_nl / gemm_f32
    std::string mode;                  // "numeric" / "e05_cross"
    std::uint32_t n = 0;
    std::uint32_t rows = 0;
    std::uint32_t tokens = 0;
    double atol = 0.0;
    double rtol = 0.0;
    std::uint64_t weightBytes = 0;     // weights 段的总字节数（含毒字节）
    std::uint64_t weightBytesRead = 0; // 入口出参的期望值；0 = 按格式现算 rows·stride
    std::vector<std::uint8_t> weights; // weights 段原始字节（含毒）
    bool sparseX = false;              // true 当且仅当文件里有 x_nnz
    std::vector<std::uint64_t> xIndices;  // 稀疏下标 = 全缓冲线性下标 t·n + i
    std::vector<float> xValues;           // 与 xIndices 对应
    std::vector<float> xDense;            // sparseX == false 时用：tokens·n 个 float
    std::vector<float> expected;          // tokens·rows 个（仅 mode == "numeric"）
};

// 哨兵尾口径（设计 §7.1 / §7.2）：
//   Both  = x、y 都带 256 个哨兵尾（默认；族一 / 族二 A / 族 B / 族 C / 族 G / 族 H）
//   YOnly = 只 y 带（族 A′）
//   None  = 都恰为有效长度（族二 C、族 F）
enum class E06Tail { Both, YOnly, None };

// 哨兵尾的长度（设计 §7.2：末 256 个）。
inline constexpr std::size_t kE06SentinelFloats = 256;

// x 哨兵尾的填充值（设计 §7.2：1.0e18f）。
inline float e06XSentinel() { return 1.0e18f; }

// y 哨兵尾与 y 有效段的预填值（设计 §7.2：0x7F7FFFFF 的位模式 ≈ 3.4e38）。
inline float e06YSentinel() {
    const std::uint32_t bits = 0x7F7FFFFFu;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// 权重段步长（字节，设计 §1.2 / §6.1）：F32 = n·4；BF16 = n·2；
// Q8_0 = ceil(n/32)·34；IQ4_NL = ceil(n/32)·18；Q4_K = ceil(n/256)·144。
// 未知 kernel 返回 0。
inline std::uint64_t e06StrideBytes(const std::string& kernel, std::uint32_t n) {
    if (kernel == "gemm_f32") {
        return static_cast<std::uint64_t>(n) * 4u;
    }
    if (kernel == "gemm_bf16") {
        return static_cast<std::uint64_t>(n) * 2u;
    }
    if (kernel == "gemm_q8_0") {
        return ((static_cast<std::uint64_t>(n) + 31u) / 32u) * 34u;
    }
    if (kernel == "gemm_iq4_nl") {
        return ((static_cast<std::uint64_t>(n) + 31u) / 32u) * 18u;
    }
    if (kernel == "gemm_q4_k") {
        return ((static_cast<std::uint64_t>(n) + 255u) / 256u) * 144u;
    }
    return 0;
}

// weightBytesRead 的期望值（设计 §6.1）：期望文件头给了 weight_bytes_read 就用
// 文件值；没给就按格式现算 rows·stride（与 tokens 无关）。
inline std::uint64_t e06ExpectedRead(std::uint64_t readFromFile, const std::string& kernel,
                                     std::uint32_t n, std::uint32_t rows) {
    if (readFromFile != 0) {
        return readFromFile;
    }
    return e06StrideBytes(kernel, n) * static_cast<std::uint64_t>(rows);
}

// 特判 nan / inf / +inf / -inf；其余用 strtod 全串消费。
inline double parseFloatToken(const std::string& token, const std::string& path, int lineNumber,
                              std::string& error) {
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

// 五个 kernel 名（设计 §2.1）；格式错时报错。
inline bool knownKernel(const std::string& kernel) {
    return kernel == "gemm_f32" || kernel == "gemm_bf16" || kernel == "gemm_q8_0" ||
           kernel == "gemm_iq4_nl" || kernel == "gemm_q4_k";
}

// 读期望文件（设计 §7.3 的格式）。C++ 侧不生成任何输入值。
inline bool loadE06Expectation(const std::string& dir, const std::string& name, E06Expectation& out,
                               std::string& error) {
    const std::string path = dir + "/" + name + ".txt";
    std::ifstream stream(path);
    if (!stream) {
        error = "cannot open expectation file: " + path;
        return false;
    }
    out = E06Expectation{};

    enum class Section { None, Input, Weights, Expected };
    Section section = Section::None;

    bool sawKernel = false;
    bool sawMode = false;
    bool sawN = false;
    bool sawRows = false;
    bool sawTokens = false;
    bool sawWeightBytes = false;
    bool sawWeightBytesRead = false;
    bool sawXNnz = false;
    bool sawAtol = false;
    bool sawRtol = false;
    bool sawWeightsSection = false;
    bool sawInputSection = false;
    std::size_t inputCount = 0;   // 稀疏模式下是已见 (index, value) 行数
    std::uint64_t lastIndex = 0;  // 稀疏下标必须升序（重复即格式错）

    std::string line;
    int lineNumber = 0;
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
                        text.substr(6) + "' (only 'input x' is defined for gemm)";
                return false;
            }
            section = Section::Input;
            sawInputSection = true;
            inputCount = 0;
            continue;
        }

        if (section == Section::None) {
            // 头字段：只认 key value（带空格）。
            const auto space = text.find(' ');
            if (space == std::string::npos) {
                error = path + ":" + std::to_string(lineNumber) + ": data line before any section";
                return false;
            }
            const std::string key = trim(text.substr(0, space));
            const std::string value = trim(text.substr(space + 1));
            if (key == "kernel") {
                if (sawKernel) {
                    error = path + ":" + std::to_string(lineNumber) + ": duplicate header key 'kernel'";
                    return false;
                }
                sawKernel = true;
                out.kernel = value;
            } else if (key == "mode") {
                if (sawMode) {
                    error = path + ":" + std::to_string(lineNumber) + ": duplicate header key 'mode'";
                    return false;
                }
                sawMode = true;
                out.mode = value;
            } else if (key == "n") {
                unsigned long long parsed = 0;
                if (sawN || !parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad n '" + value + "'";
                    return false;
                }
                sawN = true;
                out.n = static_cast<std::uint32_t>(parsed);
            } else if (key == "rows") {
                unsigned long long parsed = 0;
                if (sawRows || !parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad rows '" + value + "'";
                    return false;
                }
                sawRows = true;
                out.rows = static_cast<std::uint32_t>(parsed);
            } else if (key == "tokens") {
                unsigned long long parsed = 0;
                if (sawTokens || !parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad tokens '" + value + "'";
                    return false;
                }
                sawTokens = true;
                out.tokens = static_cast<std::uint32_t>(parsed);
            } else if (key == "weight_bytes") {
                unsigned long long parsed = 0;
                if (sawWeightBytes || !parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad weight_bytes '" +
                            value + "'";
                    return false;
                }
                sawWeightBytes = true;
                out.weightBytes = parsed;
            } else if (key == "weight_bytes_read") {
                unsigned long long parsed = 0;
                if (sawWeightBytesRead || !parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) +
                            ": bad weight_bytes_read '" + value + "'";
                    return false;
                }
                sawWeightBytesRead = true;
                out.weightBytesRead = parsed;
            } else if (key == "x_nnz") {
                unsigned long long parsed = 0;
                if (sawXNnz || !parseUnsigned(value, parsed)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad x_nnz '" + value + "'";
                    return false;
                }
                sawXNnz = true;
                out.sparseX = true;
            } else if (key == "atol") {
                if (sawAtol) {
                    error = path + ":" + std::to_string(lineNumber) + ": duplicate header key 'atol'";
                    return false;
                }
                sawAtol = true;
                out.atol = parseFloatToken(value, path, lineNumber, error);
                if (!error.empty()) {
                    return false;
                }
            } else if (key == "rtol") {
                if (sawRtol) {
                    error = path + ":" + std::to_string(lineNumber) + ": duplicate header key 'rtol'";
                    return false;
                }
                sawRtol = true;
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
            if (out.sparseX) {
                // 稀疏写法：x_nnz 行 "index value"；index 是整个 x 缓冲的线性
                // 下标 t·n + i，范围 [0, tokens·n)，升序、不重复（设计 §7.3）。
                const auto space = text.find(' ');
                if (space == std::string::npos) {
                    error = path + ":" + std::to_string(lineNumber) +
                            ": sparse x line must be 'index value'";
                    return false;
                }
                unsigned long long index = 0;
                if (!parseUnsigned(trim(text.substr(0, space)), index)) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad sparse x index";
                    return false;
                }
                const std::uint64_t limit =
                    static_cast<std::uint64_t>(out.tokens) * static_cast<std::uint64_t>(out.n);
                if (index >= limit) {
                    error = path + ":" + std::to_string(lineNumber) + ": sparse x index " +
                            std::to_string(index) + " out of range [0, " + std::to_string(limit) +
                            ")";
                    return false;
                }
                if (inputCount > 0 && index <= lastIndex) {
                    error = path + ":" + std::to_string(lineNumber) +
                            ": sparse x index not strictly ascending";
                    return false;
                }
                lastIndex = index;
                out.xIndices.push_back(index);
                out.xValues.push_back(
                    static_cast<float>(parseFloatToken(trim(text.substr(space + 1)), path, lineNumber,
                                                        error)));
                if (!error.empty()) {
                    return false;
                }
                ++inputCount;
            } else {
                out.xDense.push_back(static_cast<float>(
                    parseFloatToken(text, path, lineNumber, error)));
                if (!error.empty()) {
                    return false;
                }
                ++inputCount;
            }
            continue;
        }

        if (section == Section::Weights) {
            // 十六进制字节（设计 §7.3）：每行偶数个十六进制字符，逐对还原成字节。
            if (text.size() % 2 != 0) {
                error = path + ":" + std::to_string(lineNumber) + ": weights line has odd length";
                return false;
            }
            for (std::size_t i = 0; i < text.size(); i += 2) {
                const std::string byteText = text.substr(i, 2);
                char* end = nullptr;
                const unsigned long byte = std::strtoul(byteText.c_str(), &end, 16);
                if (end != byteText.c_str() + 2) {
                    error = path + ":" + std::to_string(lineNumber) + ": bad weights hex '" +
                            byteText + "'";
                    return false;
                }
                out.weights.push_back(static_cast<std::uint8_t>(byte));
            }
            continue;
        }

        // Section::Expected
        out.expected.push_back(
            static_cast<float>(parseFloatToken(text, path, lineNumber, error)));
        if (!error.empty()) {
            return false;
        }
    }

    // ---- 头部一致性检查（设计 §7.3） ----
    if (!sawKernel || out.kernel.empty()) {
        error = path + ": missing kernel";
        return false;
    }
    if (!knownKernel(out.kernel)) {
        error = path + ": unknown kernel '" + out.kernel + "'";
        return false;
    }
    if (!sawMode) {
        error = path + ": missing mode";
        return false;
    }
    const bool numeric = (out.mode == "numeric");
    const bool cross = (out.mode == "e05_cross");
    if (!numeric && !cross) {
        error = path + ": bad mode '" + out.mode + "' (numeric / e05_cross)";
        return false;
    }
    if (!sawN || !sawRows || !sawTokens || out.n == 0 || out.rows == 0 || out.tokens == 0) {
        error = path + ": missing n / rows / tokens";
        return false;
    }
    if (numeric) {
        // numeric 的十项头：kernel、mode、n、rows、tokens、weight_bytes、
        // weight_bytes_read（可选）、x_nnz（仅稀疏）、atol、rtol。
        if (!sawWeightBytes) {
            error = path + ": missing weight_bytes";
            return false;
        }
        if (!sawAtol || !sawRtol) {
            error = path + ": missing atol / rtol";
            return false;
        }
    } else {
        // e05_cross 只有五项：kernel、mode、n、rows、tokens；其余 key 一律不得出现。
        if (sawWeightBytes || sawWeightBytesRead || sawXNnz || sawAtol || sawRtol) {
            error = path + ": e05_cross file must not carry weight_bytes / weight_bytes_read / "
                           "x_nnz / atol / rtol";
            return false;
        }
    }
    if (!sawWeightsSection) {
        error = path + ": missing weights section";
        return false;
    }
    if (!sawInputSection) {
        error = path + ": missing input x section";
        return false;
    }
    if (numeric) {
        if (out.weightBytes == 0 || out.weights.size() != out.weightBytes) {
            error = path + ": weights byte count " + std::to_string(out.weights.size()) +
                    " != weight_bytes " + std::to_string(out.weightBytes);
            return false;
        }
    } else if (out.weights.empty()) {
        error = path + ": empty weights section";
        return false;
    }
    const std::uint64_t xElements =
        static_cast<std::uint64_t>(out.tokens) * static_cast<std::uint64_t>(out.n);
    if (out.sparseX) {
        if (inputCount != out.xIndices.size()) {
            error = path + ": sparse x line count mismatch";
            return false;
        }
        if (out.xIndices.empty()) {
            error = path + ": sparse x has no entries";
            return false;
        }
    } else if (static_cast<std::uint64_t>(out.xDense.size()) != xElements) {
        error = path + ": input x has " + std::to_string(out.xDense.size()) +
                " entries, expected tokens·n = " + std::to_string(xElements);
        return false;
    }
    if (numeric) {
        const std::uint64_t yElements =
            static_cast<std::uint64_t>(out.tokens) * static_cast<std::uint64_t>(out.rows);
        if (static_cast<std::uint64_t>(out.expected.size()) != yElements) {
            error = path + ": expected has " + std::to_string(out.expected.size()) +
                    " entries, expected tokens·rows = " + std::to_string(yElements);
            return false;
        }
    } else if (!out.expected.empty()) {
        error = path + ": e05_cross file must not carry an expected section";
        return false;
    }
    return true;
}

// 分配一块字节缓冲（权重段）。
inline bool allocBytes(rt::BufferPool& pool, std::size_t byteCount, rt::BufferId& id, void*& cpu,
                       std::string& error) {
    rt::BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>(byteCount);
    desc.access = rt::Access::ReadWrite;
    void* pointer = nullptr;
    rt::Bytes bytes = 0;
    const rt::Status status = pool.allocate(desc, id, pointer, bytes, "e06.selftest");
    if (status.code != rt::Status::Code::Ok) {
        error = "allocate failed: code=" + std::to_string(static_cast<int>(status.code)) +
                " stage='" + status.stage + "'";
        return false;
    }
    cpu = pointer;
    return true;
}

// 分配一块 float 缓冲（x / y）。
inline bool allocFloats(rt::BufferPool& pool, std::size_t count, rt::BufferId& id, float*& cpu,
                        std::string& error) {
    void* pointer = nullptr;
    if (!allocBytes(pool, count * sizeof(float), id, pointer, error)) {
        return false;
    }
    cpu = static_cast<float*>(pointer);
    return true;
}

// 装填：分配 W / x / y 并填好（设计 §7.2 的缓冲口径）。
//   - W：文件里的 weights 段原样 memcpy（含族二 B 的毒字节）；
//   - x：有效段 = 文件里的 x（稠密或稀疏展开），哨兵尾（Both 时）填 1.0e18f；
//   - y：有效段与哨兵尾（None 时没有尾）都预填 0x7F7FFFFF。
inline bool fillE06BuffersImpl(rt::Device& device, rt::BufferPool& pool, const E06Expectation& e,
                               E06Tail tail, rt::BufferId& w, rt::BufferId& x, rt::BufferId& y,
                               std::string& error, float*& xHost, float*& yHost) {
    (void)device;
    w = 0;
    x = 0;
    y = 0;
    xHost = nullptr;
    yHost = nullptr;

    void* wCpu = nullptr;
    if (!allocBytes(pool, e.weights.size(), w, wCpu, error)) {
        return false;
    }
    if (!e.weights.empty()) {
        std::memcpy(wCpu, e.weights.data(), e.weights.size());
    }

    const std::size_t xElements =
        static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.n);
    const std::size_t xCount = xElements + (tail == E06Tail::Both ? kE06SentinelFloats : 0);
    if (!allocFloats(pool, xCount, x, xHost, error)) {
        pool.release(w, "e06.selftest");
        return false;
    }
    for (std::size_t i = 0; i < xElements; ++i) {
        xHost[i] = 0.0f;
    }
    if (e.sparseX) {
        for (std::size_t i = 0; i < e.xIndices.size(); ++i) {
            xHost[static_cast<std::size_t>(e.xIndices[i])] = e.xValues[i];
        }
    } else {
        for (std::size_t i = 0; i < e.xDense.size() && i < xElements; ++i) {
            xHost[i] = e.xDense[i];
        }
    }
    if (tail == E06Tail::Both) {
        for (std::size_t i = 0; i < kE06SentinelFloats; ++i) {
            xHost[xElements + i] = e06XSentinel();
        }
    }

    const std::size_t yElements =
        static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.rows);
    const std::size_t yCount = yElements + (tail == E06Tail::None ? 0 : kE06SentinelFloats);
    if (!allocFloats(pool, yCount, y, yHost, error)) {
        pool.release(x, "e06.selftest");
        pool.release(w, "e06.selftest");
        return false;
    }
    for (std::size_t i = 0; i < yCount; ++i) {
        yHost[i] = e06YSentinel();
    }
    return true;
}

// 冻结签名（设计 §7.1）：只回三个缓冲 id。
inline bool fillE06Buffers(rt::Device& device, rt::BufferPool& pool, const E06Expectation& e,
                           E06Tail tail, rt::BufferId& w, rt::BufferId& x, rt::BufferId& y,
                           std::string& error) {
    float* xHost = nullptr;
    float* yHost = nullptr;
    return fillE06BuffersImpl(device, pool, e, tail, w, x, y, error, xHost, yHost);
}

// 同上，额外回 x / y 的主机指针（自测要断言哨兵尾；BufferPool 无「按 id 查主机
// 指针」的公开接口，故加一个重载，冻结的八参数签名不变）。
inline bool fillE06Buffers(rt::Device& device, rt::BufferPool& pool, const E06Expectation& e,
                           E06Tail tail, rt::BufferId& w, rt::BufferId& x, rt::BufferId& y,
                           std::string& error, float*& xHost, float*& yHost) {
    return fillE06BuffersImpl(device, pool, e, tail, w, x, y, error, xHost, yHost);
}

// double 域逐元素比对（设计 §4.3）：NaN==NaN 相等、±0 不区分、Inf 不测。
// 判定：|double(actual) − expected| ≤ atol + rtol·|expected|。
inline bool compareE06Numeric(const float* y, std::size_t count, const E06Expectation& e,
                              std::string& failLine) {
    if (y == nullptr) {
        failLine = "null y buffer";
        return false;
    }
    if (e.expected.size() < count) {
        failLine = "expected has " + std::to_string(e.expected.size()) + " entries, need " +
                   std::to_string(count);
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const double want = static_cast<double>(e.expected[i]);
        const double got = static_cast<double>(y[i]);
        if (std::isnan(want) && std::isnan(got)) {
            continue;
        }
        if (std::isnan(want) || std::isnan(got)) {
            std::ostringstream text;
            text << "index " << i << ": actual=" << got << " expected=" << want
                 << " (single-sided NaN)";
            failLine = text.str();
            return false;
        }
        const double limit = e.atol + e.rtol * std::fabs(want);
        const double diff = std::fabs(got - want);
        if (!(diff <= limit)) {
            std::ostringstream text;
            text << "index " << i << ": actual=" << got << " expected=" << want << " diff=" << diff
                 << " limit=" << limit;
            failLine = text.str();
            return false;
        }
    }
    return true;
}

// 哨兵尾逐字节未变断言（设计 §7.2）：x 尾仍是 1.0e18f、y 尾仍是 0x7F7FFFFF。
inline bool checkE06Sentinels(const float* x, std::size_t xCount, const float* y, std::size_t yCount,
                              E06Tail tail, std::string& failLine) {
    if (tail == E06Tail::None) {
        return true;  // 恰好长度：没有哨兵尾可断言。
    }
    const float xs = e06XSentinel();
    const float ys = e06YSentinel();
    if (tail == E06Tail::Both) {
        if (x == nullptr || xCount < kE06SentinelFloats) {
            failLine = "x buffer too short for the sentinel tail";
            return false;
        }
        for (std::size_t i = 0; i < kE06SentinelFloats; ++i) {
            if (std::memcmp(&x[xCount - kE06SentinelFloats + i], &xs, sizeof(float)) != 0) {
                std::ostringstream text;
                text << "x sentinel tail changed at " << (xCount - kE06SentinelFloats + i);
                failLine = text.str();
                return false;
            }
        }
    }
    if (y == nullptr || yCount < kE06SentinelFloats) {
        failLine = "y buffer too short for the sentinel tail";
        return false;
    }
    for (std::size_t i = 0; i < kE06SentinelFloats; ++i) {
        if (std::memcmp(&y[yCount - kE06SentinelFloats + i], &ys, sizeof(float)) != 0) {
            std::ostringstream text;
            text << "y sentinel tail changed at " << (yCount - kE06SentinelFloats + i);
            failLine = text.str();
            return false;
        }
    }
    return true;
}

// 调 E06 的产品入口（按 kernel 名路由）。.02 / .03 在这里追加自己格式的分支。
inline rt::Status callGemm(const std::string& kernel, rt::PipelineCache& cache, rt::QueueSet& queues,
                           rt::BufferId w, rt::BufferId x, rt::BufferId y, std::uint32_t n,
                           std::uint32_t rows, std::uint32_t tokens, std::uint64_t* weightBytesRead,
                           std::string_view task) {
    if (kernel == "gemm_f32") {
        return rt::gemm_f32(cache, queues, w, x, y, n, rows, tokens, weightBytesRead, task);
    }
    if (kernel == "gemm_bf16") {
        return rt::gemm_bf16(cache, queues, w, x, y, n, rows, tokens, weightBytesRead, task);
    }
    if (kernel == "gemm_q8_0") {
        return rt::gemm_q8_0(cache, queues, w, x, y, n, rows, tokens, weightBytesRead, task);
    }
    if (kernel == "gemm_iq4_nl") {
        return rt::gemm_iq4_nl(cache, queues, w, x, y, n, rows, tokens, weightBytesRead, task);
    }
    if (kernel == "gemm_q4_k") {
        return rt::gemm_q4_k(cache, queues, w, x, y, n, rows, tokens, weightBytesRead, task);
    }
    rt::Status unknown;
    unknown.code = rt::Status::Code::InvalidArgument;
    unknown.stage = "queue";
    unknown.task = std::string(task);
    unknown.message = "kernel '" + kernel + "' is not implemented by this card";
    return unknown;
}

// 调 E05 的产品入口（族 F 的逐位对照用；E05 的文件一个字节都不改）。
inline rt::Status callGemv(const std::string& kernel, rt::PipelineCache& cache, rt::QueueSet& queues,
                           rt::BufferId w, rt::BufferId x, rt::BufferId y, std::uint32_t n,
                           std::uint32_t rows, std::uint64_t* weightBytesRead,
                           std::string_view task) {
    if (kernel == "gemm_f32") {
        return rt::gemv_f32(cache, queues, w, x, y, n, rows, weightBytesRead, task);
    }
    if (kernel == "gemm_bf16") {
        return rt::gemv_bf16(cache, queues, w, x, y, n, rows, weightBytesRead, task);
    }
    if (kernel == "gemm_q8_0") {
        return rt::gemv_q8_0(cache, queues, w, x, y, n, rows, weightBytesRead, task);
    }
    if (kernel == "gemm_iq4_nl") {
        return rt::gemv_iq4_nl(cache, queues, w, x, y, n, rows, weightBytesRead, task);
    }
    if (kernel == "gemm_q4_k") {
        return rt::gemv_q4_k(cache, queues, w, x, y, n, rows, weightBytesRead, task);
    }
    rt::Status unknown;
    unknown.code = rt::Status::Code::InvalidArgument;
    unknown.stage = "queue";
    unknown.task = std::string(task);
    unknown.message = "kernel '" + kernel + "' has no E05 counterpart on this card";
    return unknown;
}

// 族 F：tokens=1 时 E06 与 E05 的结果必须逐位相同（设计 §4.5）。
// 两侧缓冲都恰好长度（x 恰为 n 个 float、y 恰为 rows 个 float）。
inline bool runE06Cross(rt::Device& device, rt::BufferPool& pool, rt::QueueSet& queues,
                        rt::PipelineCache& cache, const E06Expectation& e, std::string& failLine) {
    // 设备由 pool 持有，本函数不直接用（签名是设计 §7.1 冻结的）。
    (void)device;
    if (e.tokens != 1) {
        failLine = "e05_cross case must have tokens = 1";
        return false;
    }
    rt::BufferId w = 0;
    rt::BufferId x = 0;
    rt::BufferId yGemm = 0;
    rt::BufferId yGemv = 0;
    void* wCpu = nullptr;
    float* xCpu = nullptr;
    float* yGemmCpu = nullptr;
    float* yGemvCpu = nullptr;
    const std::string task = "e06.cross";
    if (!allocBytes(pool, e.weights.size(), w, wCpu, failLine)) {
        return false;
    }
    if (!e.weights.empty()) {
        std::memcpy(wCpu, e.weights.data(), e.weights.size());
    }
    if (!allocFloats(pool, e.n, x, xCpu, failLine)) {
        pool.release(w, task);
        return false;
    }
    for (std::uint32_t i = 0; i < e.n; ++i) {
        xCpu[i] = 0.0f;
    }
    if (e.sparseX) {
        for (std::size_t i = 0; i < e.xIndices.size(); ++i) {
            xCpu[static_cast<std::size_t>(e.xIndices[i])] = e.xValues[i];
        }
    } else {
        for (std::uint32_t i = 0; i < e.n && i < e.xDense.size(); ++i) {
            xCpu[i] = e.xDense[i];
        }
    }
    if (!allocFloats(pool, e.rows, yGemm, yGemmCpu, failLine)) {
        pool.release(x, task);
        pool.release(w, task);
        return false;
    }
    if (!allocFloats(pool, e.rows, yGemv, yGemvCpu, failLine)) {
        pool.release(yGemm, task);
        pool.release(x, task);
        pool.release(w, task);
        return false;
    }

    const rt::Status gemmStatus = callGemm(e.kernel, cache, queues, w, x, yGemm, e.n, e.rows, 1,
                                            nullptr, task);
    if (gemmStatus.code != rt::Status::Code::Ok) {
        failLine = "gemm entry returned non-Ok: code=" +
                   std::to_string(static_cast<int>(gemmStatus.code)) + " stage='" +
                   gemmStatus.stage + "'";
        pool.release(yGemv, task);
        pool.release(yGemm, task);
        pool.release(x, task);
        pool.release(w, task);
        return false;
    }
    const rt::Status gemvStatus =
        callGemv(e.kernel, cache, queues, w, x, yGemv, e.n, e.rows, nullptr, task);
    if (gemvStatus.code != rt::Status::Code::Ok) {
        failLine = "gemv entry returned non-Ok: code=" +
                   std::to_string(static_cast<int>(gemvStatus.code)) + " stage='" +
                   gemvStatus.stage + "'";
        pool.release(yGemv, task);
        pool.release(yGemm, task);
        pool.release(x, task);
        pool.release(w, task);
        return false;
    }
    const std::size_t bytes = static_cast<std::size_t>(e.rows) * sizeof(float);
    bool same = std::memcmp(yGemmCpu, yGemvCpu, bytes) == 0;
    if (!same) {
        for (std::uint32_t r = 0; r < e.rows; ++r) {
            if (std::memcmp(&yGemmCpu[r], &yGemvCpu[r], sizeof(float)) != 0) {
                std::ostringstream text;
                text << "row " << r << ": gemm=0x" << std::hex
                     << *reinterpret_cast<const std::uint32_t*>(&yGemmCpu[r]) << " gemv=0x"
                     << *reinterpret_cast<const std::uint32_t*>(&yGemvCpu[r]);
                failLine = text.str();
                break;
            }
        }
        if (failLine.empty()) {
            failLine = "bitwise comparison failed";
        }
    }
    pool.release(yGemv, task);
    pool.release(yGemm, task);
    pool.release(x, task);
    pool.release(w, task);
    return same;
}

}  // namespace e06test

#endif  // RT_E06_TEST_SUPPORT_HPP
