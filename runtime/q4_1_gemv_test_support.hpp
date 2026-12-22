// runtime/q4_1_gemv_test_support.hpp —— F03-pre.Q4_1.gemv.01 自测专用头（只给测试用）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§5.1（Q4_1 内核决策与验收：
// 与 gemm_q4_1 T=1 逐位相同；对 Python 参照落在冻结容差内）、§11.1
// （F03-pre.Q4_1.gemv.01 行）。
//
// 本头只做三件事（与 tests/runtime/q4_1 的 gemm 自测同型）：
//   1. loadQ41GemvExpectation：读期望文件（元数据文本 + 权重 / x / 期望值
//      三个二进制文件）。C++ 侧不生成任何输入值、不重算参照与容差（容差由
//      生成脚本先分析后冻结，写进元数据文件）。
//   2. fillQ41GemvBuffers：按哨兵尾口径分配 W / x / y 三个缓冲并装填。
//   3. compareQ41GemvNumeric / checkQ41GemvSentinels：double 域逐元素比对 +
//      哨兵尾逐字节未变断言。
//
// 期望文件格式（本卡自定义）：每个用例四个文件——
//   <name>.txt    元数据（下面列出全部键；以 '#' 开头的行是注释，跳过）
//   <name>.w.bin  权重原始字节（Q4_1 行主序，rows·(n/32)·20 字节）
//   <name>.x.bin  输入 x（float32 little-endian，n 个）
//   <name>.y.bin  期望值（float64 little-endian，rows 个）
// 元数据文本的键：
//   kernel gemv_q4_1
//   mode numeric
//   n <元素数>             （32 的整数倍）
//   rows <行数>
//   weights_file <文件名>
//   weight_bytes <字节数>
//   x_file <文件名>
//   x_bytes <字节数>
//   y_file <文件名>
//   y_bytes <字节数>
//   atol <十六进制浮点>
//   rtol <十六进制浮点>
//
// 约束：NaN 两边都算相等、±0 不区分、Inf 不测（与 E06 §4.3.1 同口径）。
#ifndef RT_Q4_1_GEMV_TEST_SUPPORT_HPP
#define RT_Q4_1_GEMV_TEST_SUPPORT_HPP

// 产品头只留实际用到的两个（评审 N1：收窄 include 面）：
//   runtime.hpp  —— rt::BufferPool / BufferDesc / BufferId / Access / Bytes / Status
//                   （runtime.hpp 自身带出 device.hpp / buffer.hpp / submitter.hpp）
//   q4_1_cpu.hpp —— rt::q4_1_row_bytes（行步长校验）
#include "q4_1_cpu.hpp"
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

namespace q41gemvtest {

struct Q41GemvExpectation {
    std::uint32_t n = 0;
    std::uint32_t rows = 0;
    double atol = 0.0;
    double rtol = 0.0;
    std::string weightsFile;
    std::string xFile;
    std::string yFile;
    std::uint64_t weightBytes = 0;
    std::uint64_t xBytes = 0;
    std::uint64_t yBytes = 0;
    std::vector<std::uint8_t> weights;  // 权重原始字节
    std::vector<float> x;               // n 个
    std::vector<double> expected;       // rows 个
};

// 哨兵尾长度（与 E06 §7.2 / F03-pre.Q4_1.gemm.01 同口径：末 256 个 float）。
inline constexpr std::size_t kQ41GemvSentinelFloats = 256;

inline float q41GemvXSentinel() { return 1.0e18f; }

inline float q41GemvYSentinel() {
    const std::uint32_t bits = 0x7F7FFFFFu;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string::npos) {
        return std::string();
    }
    const auto last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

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

// 读一个二进制文件。
inline bool readBinaryFile(const std::string& path, std::vector<std::uint8_t>& out,
                           std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot open file: " + path;
        return false;
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    if (size < 0) {
        error = "cannot size file: " + path;
        return false;
    }
    out.resize(static_cast<std::size_t>(size));
    if (size > 0) {
        stream.read(reinterpret_cast<char*>(out.data()), size);
        if (static_cast<std::streamoff>(stream.gcount()) != size) {
            error = "short read on " + path;
            return false;
        }
    }
    return true;
}

// 读期望文件（元数据 + 三个二进制文件）。
inline bool loadQ41GemvExpectation(const std::string& dir, const std::string& name,
                                    Q41GemvExpectation& out, std::string& error) {
    const std::string path = dir + "/" + name + ".txt";
    std::ifstream stream(path);
    if (!stream) {
        error = "cannot open expectation file: " + path;
        return false;
    }
    out = Q41GemvExpectation{};

    bool sawMode = false;
    bool sawN = false;
    bool sawRows = false;
    bool sawWeightBytes = false;
    bool sawAtol = false;
    bool sawRtol = false;
    bool sawYFile = false;

    std::string line;
    int lineNumber = 0;
    while (std::getline(stream, line)) {
        ++lineNumber;
        const std::string text = trim(line);
        if (text.empty() || text[0] == '#') {
            continue;
        }
        const auto space = text.find(' ');
        if (space == std::string::npos) {
            error = path + ":" + std::to_string(lineNumber) + ": malformed metadata line";
            return false;
        }
        const std::string key = trim(text.substr(0, space));
        const std::string value = trim(text.substr(space + 1));
        unsigned long long parsed = 0;
        if (key == "kernel") {
            if (value != "gemv_q4_1") {
                error = path + ": unknown kernel '" + value + "'";
                return false;
            }
        } else if (key == "mode") {
            if (value != "numeric") {
                error = path + ": bad mode '" + value + "'";
                return false;
            }
            sawMode = true;
        } else if (key == "n") {
            if (sawN || !parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad n '" + value + "'";
                return false;
            }
            sawN = true;
            out.n = static_cast<std::uint32_t>(parsed);
        } else if (key == "rows") {
            if (sawRows || !parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad rows '" + value + "'";
                return false;
            }
            sawRows = true;
            out.rows = static_cast<std::uint32_t>(parsed);
        } else if (key == "weights_file") {
            out.weightsFile = value;
        } else if (key == "x_file") {
            out.xFile = value;
        } else if (key == "y_file") {
            out.yFile = value;
            sawYFile = true;
        } else if (key == "weight_bytes") {
            if (sawWeightBytes || !parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad weight_bytes '" + value +
                        "'";
                return false;
            }
            sawWeightBytes = true;
            out.weightBytes = parsed;
        } else if (key == "x_bytes") {
            if (!parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad x_bytes '" + value + "'";
                return false;
            }
            out.xBytes = parsed;
        } else if (key == "y_bytes") {
            if (!parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad y_bytes '" + value + "'";
                return false;
            }
            out.yBytes = parsed;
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
    }

    if (!sawMode) {
        error = path + ": missing mode";
        return false;
    }
    if (!sawN || out.n == 0 || out.n % 32u != 0u) {
        error = path + ": missing or non-multiple-of-32 n";
        return false;
    }
    if (!sawRows || out.rows == 0) {
        error = path + ": missing rows";
        return false;
    }
    if (!sawWeightBytes || out.weightBytes == 0) {
        error = path + ": missing weight_bytes";
        return false;
    }
    if (!sawAtol || !sawRtol) {
        error = path + ": missing atol / rtol";
        return false;
    }
    if (out.weightsFile.empty() || out.xFile.empty() || !sawYFile) {
        error = path + ": missing weights_file / x_file / y_file";
        return false;
    }

    // 权重二进制。
    if (!readBinaryFile(dir + "/" + out.weightsFile, out.weights, error)) {
        return false;
    }
    if (static_cast<std::uint64_t>(out.weights.size()) != out.weightBytes) {
        error = path + ": weights file size != weight_bytes";
        return false;
    }
    const std::uint64_t wantWeightBytes =
        rt::q4_1_row_bytes(out.n) * static_cast<std::uint64_t>(out.rows);
    if (out.weightBytes != wantWeightBytes) {
        error = path + ": weight_bytes " + std::to_string(out.weightBytes) +
                " != rows·stride " + std::to_string(wantWeightBytes);
        return false;
    }
    // 输入 x 二进制（float32 little-endian）。
    std::vector<std::uint8_t> xBytes;
    if (!readBinaryFile(dir + "/" + out.xFile, xBytes, error)) {
        return false;
    }
    if (out.xBytes != 0 && xBytes.size() != out.xBytes) {
        error = path + ": x file size != x_bytes";
        return false;
    }
    if (xBytes.size() % sizeof(float) != 0) {
        error = path + ": x file size is not a multiple of 4";
        return false;
    }
    out.x.resize(xBytes.size() / sizeof(float));
    if (!out.x.empty()) {
        std::memcpy(out.x.data(), xBytes.data(), xBytes.size());
    }
    if (static_cast<std::uint64_t>(out.x.size()) != out.n) {
        error = path + ": x has " + std::to_string(out.x.size()) + " entries, expected n = " +
                std::to_string(out.n);
        return false;
    }
    // 期望值二进制（float64 little-endian）。
    std::vector<std::uint8_t> yBytes;
    if (!readBinaryFile(dir + "/" + out.yFile, yBytes, error)) {
        return false;
    }
    if (out.yBytes != 0 && yBytes.size() != out.yBytes) {
        error = path + ": y file size != y_bytes";
        return false;
    }
    if (yBytes.size() % sizeof(double) != 0) {
        error = path + ": y file size is not a multiple of 8";
        return false;
    }
    out.expected.resize(yBytes.size() / sizeof(double));
    if (!out.expected.empty()) {
        std::memcpy(out.expected.data(), yBytes.data(), yBytes.size());
    }
    if (static_cast<std::uint64_t>(out.expected.size()) != out.rows) {
        error = path + ": expected has " + std::to_string(out.expected.size()) +
                " entries, expected rows = " + std::to_string(out.rows);
        return false;
    }
    return true;
}

// 分配一块字节缓冲。
inline bool allocBytes(rt::BufferPool& pool, std::size_t byteCount, rt::BufferId& id, void*& cpu,
                       std::string& error) {
    rt::BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>(byteCount);
    desc.access = rt::Access::ReadWrite;
    void* pointer = nullptr;
    rt::Bytes bytes = 0;
    const rt::Status status = pool.allocate(desc, id, pointer, bytes, "q4_1.gemv.selftest");
    if (status.code != rt::Status::Code::Ok) {
        error = "allocate failed: code=" + std::to_string(static_cast<int>(status.code)) +
                " stage='" + status.stage + "'";
        return false;
    }
    cpu = pointer;
    return true;
}

// 分配一块 float 缓冲。
inline bool allocFloats(rt::BufferPool& pool, std::size_t count, rt::BufferId& id, float*& cpu,
                        std::string& error) {
    void* pointer = nullptr;
    if (!allocBytes(pool, count * sizeof(float), id, pointer, error)) {
        return false;
    }
    cpu = static_cast<float*>(pointer);
    return true;
}

// 装填 W / x / y：W = 文件里的权重字节；x = 文件里的 x + 哨兵尾；
// y = 有效段与哨兵尾都预填 0x7F7FFFFF。
inline bool fillQ41GemvBuffers(rt::BufferPool& pool, const Q41GemvExpectation& e,
                                rt::BufferId& w, rt::BufferId& x, rt::BufferId& y,
                                std::string& error, float*& xHost, float*& yHost) {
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
    const std::size_t xCount = static_cast<std::size_t>(e.n) + kQ41GemvSentinelFloats;
    if (!allocFloats(pool, xCount, x, xHost, error)) {
        pool.release(w, "q4_1.gemv.selftest");
        return false;
    }
    for (std::size_t i = 0; i < e.n; ++i) {
        xHost[i] = e.x[i];
    }
    for (std::size_t i = 0; i < kQ41GemvSentinelFloats; ++i) {
        xHost[e.n + i] = q41GemvXSentinel();
    }
    const std::size_t yCount = static_cast<std::size_t>(e.rows) + kQ41GemvSentinelFloats;
    if (!allocFloats(pool, yCount, y, yHost, error)) {
        pool.release(x, "q4_1.gemv.selftest");
        pool.release(w, "q4_1.gemv.selftest");
        return false;
    }
    for (std::size_t i = 0; i < yCount; ++i) {
        yHost[i] = q41GemvYSentinel();
    }
    return true;
}

// double 域逐元素比对：|actual − expected| ≤ atol + rtol·|expected|。
inline bool compareQ41GemvNumeric(const float* values, std::size_t count,
                                   const Q41GemvExpectation& e, std::string& failLine) {
    if (values == nullptr) {
        failLine = "null buffer";
        return false;
    }
    if (e.expected.size() < count) {
        failLine = "expected has " + std::to_string(e.expected.size()) + " entries, need " +
                   std::to_string(count);
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const double want = e.expected[i];
        const double got = static_cast<double>(values[i]);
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

// 哨兵尾逐字节未变断言：x 尾仍是 1.0e18f、y 尾仍是 0x7F7FFFFF。
inline bool checkQ41GemvSentinels(const float* x, std::size_t xCount, const float* y,
                                   std::size_t yCount, std::string& failLine) {
    const float xs = q41GemvXSentinel();
    const float ys = q41GemvYSentinel();
    if (x == nullptr || xCount < kQ41GemvSentinelFloats) {
        failLine = "x buffer too short for the sentinel tail";
        return false;
    }
    for (std::size_t i = 0; i < kQ41GemvSentinelFloats; ++i) {
        if (std::memcmp(&x[xCount - kQ41GemvSentinelFloats + i], &xs, sizeof(float)) != 0) {
            std::ostringstream text;
            text << "x sentinel tail changed at " << (xCount - kQ41GemvSentinelFloats + i);
            failLine = text.str();
            return false;
        }
    }
    if (y == nullptr || yCount < kQ41GemvSentinelFloats) {
        failLine = "y buffer too short for the sentinel tail";
        return false;
    }
    for (std::size_t i = 0; i < kQ41GemvSentinelFloats; ++i) {
        if (std::memcmp(&y[yCount - kQ41GemvSentinelFloats + i], &ys, sizeof(float)) != 0) {
            std::ostringstream text;
            text << "y sentinel tail changed at " << (yCount - kQ41GemvSentinelFloats + i);
            failLine = text.str();
            return false;
        }
    }
    return true;
}

}  // namespace q41gemvtest

#endif  // RT_Q4_1_GEMV_TEST_SUPPORT_HPP
