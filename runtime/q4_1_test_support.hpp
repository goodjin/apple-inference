// runtime/q4_1_test_support.hpp —— F03-pre.Q4_1.gemm.01 自测专用头（只给测试用）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.1）§5.1（Q4_1 内核决策与验收
// 两句：Python 参照落在冻结容差内；与 gemv_q4_1 的 T=1 逐位相同由
// F03-pre.Q4_1.gemv.01 验收，本卡只保证 T=1 与 T>1 共用同一解码逻辑）、
// §1.4（CPU 解码辅助的落点与验收）。
//
// 本头提供四类操作：
//   1. loadQ41Expectation：读期望文件（元数据文本 + 权重 / x / 期望值三个
//      二进制文件）。C++ 侧不生成任何输入值、不重算参照与容差（容差由生成
//      脚本先分析后冻结，写进元数据文件）。
//   2. fillQ41Buffers：按哨兵尾口径分配 W / x / y 三个缓冲并装填。
//   3. compareQ41Numeric / checkQ41Sentinels：double 域逐元素比对 + 哨兵尾
//      逐字节未变断言。
//   4. runQ41DequantCheck：CPU 解码辅助（rt::q4_1_dequantize_row）与期望值
//      的逐值对照。
//
// 期望文件格式（本卡自定义）：每个用例三到四个文件——
//   <name>.txt    元数据（下面列出全部键）
//   <name>.w.bin  权重原始字节（Q4_1 行主序，rows·ceil(n/32)·20 字节）
//   <name>.x.bin  输入 x（float32 little-endian，tokens·n 个）
//   <name>.y.bin  期望值（float64 little-endian，numeric 是 tokens·rows 个，
//                  dequant 是 n 个）
// 元数据文本的键：
//   kernel gemm_q4_1
//   mode numeric | dequant
//   n <元素数>
//   rows <行数>            （dequant 模式不写）
//   tokens <位置数>        （dequant 模式不写）
//   weights_file <文件名>
//   weight_bytes <字节数>
//   x_file <文件名>        （numeric 模式）
//   x_bytes <字节数>       （numeric 模式）
//   y_file <文件名>
//   y_bytes <字节数>
//   weight_bytes_read <字节数>   （可选）
//   atol <十六进制浮点>
//   rtol <十六进制浮点>
//
// 约束：NaN 两边都算相等、±0 不区分、Inf 不测（与 E06 §4.3.1 同口径）。
#ifndef RT_Q4_1_TEST_SUPPORT_HPP
#define RT_Q4_1_TEST_SUPPORT_HPP

#include "buffer.hpp"
#include "device.hpp"
#include "gemm.hpp"
#include "pipeline.hpp"
#include "q4_1_cpu.hpp"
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

namespace q41test {

// 一个期望文件（解析自上面的格式）。
struct Q41Expectation {
    std::string mode;                   // "numeric" / "dequant"
    std::uint32_t n = 0;
    std::uint32_t rows = 0;
    std::uint32_t tokens = 0;
    double atol = 0.0;
    double rtol = 0.0;
    std::string weightsFile;            // 相对期望目录的权重文件名
    std::string xFile;                  // x 的二进制文件名
    std::string yFile;                  // 期望值的二进制文件名
    std::uint64_t weightBytes = 0;      // 权重文件字节数
    std::uint64_t xBytes = 0;           // x 文件字节数
    std::uint64_t yBytes = 0;           // y 文件字节数
    std::uint64_t weightBytesRead = 0;  // 文件里的参考读取量（仅供人读；本卡不对
                                        // 产品的 weightBytesRead 出参做恒等断言——
                                        // 它的期望值恒等于 rows·stride，见评审意见 1）
    std::vector<std::uint8_t> weights;  // 权重原始字节
    std::vector<float> x;               // tokens·n 个（numeric 模式）
    std::vector<double> expected;       // numeric：tokens·rows 个；dequant：n 个
};

// 哨兵尾长度（与 E06 §7.2 同口径：末 256 个 float）。
inline constexpr std::size_t kQ41SentinelFloats = 256;

inline float q41XSentinel() { return 1.0e18f; }

inline float q41YSentinel() {
    const std::uint32_t bits = 0x7F7FFFFFu;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// 行步长用产品函数 rt::q4_1_row_bytes（评审意见 2：测试头不另写一份同公式的
// 实现，避免两处公式漂移）。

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
inline bool loadQ41Expectation(const std::string& dir, const std::string& name, Q41Expectation& out,
                                std::string& error) {
    const std::string path = dir + "/" + name + ".txt";
    std::ifstream stream(path);
    if (!stream) {
        error = "cannot open expectation file: " + path;
        return false;
    }
    out = Q41Expectation{};

    bool sawMode = false;
    bool sawN = false;
    bool sawWeightBytes = false;
    bool sawAtol = false;
    bool sawRtol = false;
    bool sawYFile = false;

    std::string line;
    int lineNumber = 0;
    while (std::getline(stream, line)) {
        ++lineNumber;
        const std::string text = trim(line);
        if (text.empty()) {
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
            if (value != "gemm_q4_1") {
                error = path + ": unknown kernel '" + value + "'";
                return false;
            }
        } else if (key == "mode") {
            if (value != "numeric" && value != "dequant") {
                error = path + ": bad mode '" + value + "'";
                return false;
            }
            sawMode = true;
            out.mode = value;
        } else if (key == "n") {
            if (sawN || !parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad n '" + value + "'";
                return false;
            }
            sawN = true;
            out.n = static_cast<std::uint32_t>(parsed);
        } else if (key == "rows") {
            if (!parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad rows '" + value + "'";
                return false;
            }
            out.rows = static_cast<std::uint32_t>(parsed);
        } else if (key == "tokens") {
            if (!parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad tokens '" + value + "'";
                return false;
            }
            out.tokens = static_cast<std::uint32_t>(parsed);
        } else if (key == "weights_file") {
            out.weightsFile = value;
        } else if (key == "x_file") {
            out.xFile = value;
        } else if (key == "y_file") {
            out.yFile = value;
            sawYFile = true;
        } else if (key == "weight_bytes") {
            if (sawWeightBytes || !parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad weight_bytes '" + value + "'";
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
        } else if (key == "weight_bytes_read") {
            if (!parseUnsigned(value, parsed)) {
                error = path + ":" + std::to_string(lineNumber) + ": bad weight_bytes_read '" +
                        value + "'";
                return false;
            }
            out.weightBytesRead = parsed;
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
    if (!sawN || out.n == 0) {
        error = path + ": missing n";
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
    if (out.weightsFile.empty() || !sawYFile) {
        error = path + ": missing weights_file / y_file";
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
    // 输入 x 二进制（float32 little-endian）。
    if (out.mode == "numeric") {
        if (out.xFile.empty()) {
            error = path + ": numeric mode needs x_file";
            return false;
        }
        std::vector<std::uint8_t> xBytes;
        if (!readBinaryFile(dir + "/" + out.xFile, xBytes, error)) {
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
    }

    if (out.mode == "numeric") {
        if (out.rows == 0 || out.tokens == 0) {
            error = path + ": numeric mode needs rows and tokens";
            return false;
        }
        const std::uint64_t xElements =
            static_cast<std::uint64_t>(out.tokens) * static_cast<std::uint64_t>(out.n);
        if (static_cast<std::uint64_t>(out.x.size()) != xElements) {
            error = path + ": x has " + std::to_string(out.x.size()) +
                    " entries, expected tokens·n = " + std::to_string(xElements);
            return false;
        }
        const std::uint64_t yElements =
            static_cast<std::uint64_t>(out.tokens) * static_cast<std::uint64_t>(out.rows);
        if (static_cast<std::uint64_t>(out.expected.size()) != yElements) {
            error = path + ": expected has " + std::to_string(out.expected.size()) +
                    " entries, expected tokens·rows = " + std::to_string(yElements);
            return false;
        }
        const std::uint64_t wantWeightBytes =
            rt::q4_1_row_bytes(out.n) * static_cast<std::uint64_t>(out.rows);
        if (out.weightBytes != wantWeightBytes) {
            error = path + ": weight_bytes " + std::to_string(out.weightBytes) +
                    " != rows·stride " + std::to_string(wantWeightBytes);
            return false;
        }
    } else {
        if (static_cast<std::uint64_t>(out.expected.size()) != out.n) {
            error = path + ": dequant mode expects n expected values";
            return false;
        }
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
    const rt::Status status = pool.allocate(desc, id, pointer, bytes, "q4_1.selftest");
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
inline bool fillQ41Buffers(rt::BufferPool& pool, const Q41Expectation& e, rt::BufferId& w,
                            rt::BufferId& x, rt::BufferId& y, std::string& error, float*& xHost,
                            float*& yHost) {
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
    const std::size_t xCount = xElements + kQ41SentinelFloats;
    if (!allocFloats(pool, xCount, x, xHost, error)) {
        pool.release(w, "q4_1.selftest");
        return false;
    }
    for (std::size_t i = 0; i < xElements; ++i) {
        xHost[i] = (i < e.x.size()) ? e.x[i] : 0.0f;
    }
    for (std::size_t i = 0; i < kQ41SentinelFloats; ++i) {
        xHost[xElements + i] = q41XSentinel();
    }
    const std::size_t yElements =
        static_cast<std::size_t>(e.tokens) * static_cast<std::size_t>(e.rows);
    const std::size_t yCount = yElements + kQ41SentinelFloats;
    if (!allocFloats(pool, yCount, y, yHost, error)) {
        pool.release(x, "q4_1.selftest");
        pool.release(w, "q4_1.selftest");
        return false;
    }
    for (std::size_t i = 0; i < yCount; ++i) {
        yHost[i] = q41YSentinel();
    }
    return true;
}

// double 域逐元素比对：|actual − expected| ≤ atol + rtol·|expected|。
inline bool compareQ41Numeric(const float* values, std::size_t count, const Q41Expectation& e,
                              std::string& failLine) {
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
inline bool checkQ41Sentinels(const float* x, std::size_t xCount, const float* y, std::size_t yCount,
                              std::string& failLine) {
    const float xs = q41XSentinel();
    const float ys = q41YSentinel();
    if (x == nullptr || xCount < kQ41SentinelFloats) {
        failLine = "x buffer too short for the sentinel tail";
        return false;
    }
    for (std::size_t i = 0; i < kQ41SentinelFloats; ++i) {
        if (std::memcmp(&x[xCount - kQ41SentinelFloats + i], &xs, sizeof(float)) != 0) {
            std::ostringstream text;
            text << "x sentinel tail changed at " << (xCount - kQ41SentinelFloats + i);
            failLine = text.str();
            return false;
        }
    }
    if (y == nullptr || yCount < kQ41SentinelFloats) {
        failLine = "y buffer too short for the sentinel tail";
        return false;
    }
    for (std::size_t i = 0; i < kQ41SentinelFloats; ++i) {
        if (std::memcmp(&y[yCount - kQ41SentinelFloats + i], &ys, sizeof(float)) != 0) {
            std::ostringstream text;
            text << "y sentinel tail changed at " << (yCount - kQ41SentinelFloats + i);
            failLine = text.str();
            return false;
        }
    }
    return true;
}

// CPU 解码辅助与期望值逐值对照（dequant 模式用例）。
inline bool runQ41DequantCheck(const Q41Expectation& e, std::string& failLine) {
    std::vector<float> decoded(e.n, 0.0f);
    if (!rt::q4_1_dequantize_row(e.weights.data(), e.weights.size(), e.n, decoded.data())) {
        failLine = "q4_1_dequantize_row returned false";
        return false;
    }
    return compareQ41Numeric(decoded.data(), e.n, e, failLine);
}

}  // namespace q41test

#endif  // RT_Q4_1_TEST_SUPPORT_HPP
