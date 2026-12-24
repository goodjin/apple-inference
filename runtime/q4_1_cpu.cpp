// runtime/q4_1_cpu.cpp —— Q4_1 的 CPU 侧解码辅助（卡 F03-pre-Q4_1.gemm.01）。
//
// 纯 C++20，不含 ObjC 类型，不依赖 runtime / GPU：engine 侧将来做嵌入
// gather 时可以直接调用（设计 §1.4）。
#include "q4_1_cpu.hpp"

#include <cstring>

namespace rt {

std::uint64_t q4_1_row_bytes(std::uint32_t n) {
    const std::uint64_t blocks = (static_cast<std::uint64_t>(n) + kQ4_1BlockElems - 1u) /
                                 kQ4_1BlockElems;
    return blocks * kQ4_1BlockBytes;
}

float q4_1_fp16_to_float(std::uint16_t bits) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(bits) >> 15) & 1u;
    const std::uint32_t exponent = (static_cast<std::uint32_t>(bits) >> 10) & 0x1Fu;
    const std::uint32_t mantissa = static_cast<std::uint32_t>(bits) & 0x3FFu;
    std::uint32_t out = 0;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            out = sign << 31;  // ±0
        } else {
            // 次正规：值 = mantissa · 2^-24；规格化成 1.f · 2^(e-127)。
            std::uint32_t m = mantissa;
            int e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            out = (sign << 31) | (static_cast<std::uint32_t>(e + 127) << 23) |
                  ((m & 0x3FFu) << 13);
        }
    } else if (exponent == 0x1Fu) {
        out = (sign << 31) | (0xFFu << 23) | (mantissa << 13);  // Inf / NaN
    } else {
        out = (sign << 31) | ((exponent - 15u + 127u) << 23) | (mantissa << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &out, sizeof(value));
    return value;
}

bool q4_1_dequantize_row(const std::uint8_t* data, std::size_t bytes, std::uint32_t n, float* out) {
    if (n == 0) {
        return true;
    }
    if (data == nullptr || out == nullptr) {
        return false;
    }
    // Q4_1 的权威解码以 n % 32 == 0 为前提（ggml 的 assert）。非整块一律拒收，
    // 不猜、不做部分解码。
    if (n % kQ4_1BlockElems != 0u) {
        return false;
    }
    if (bytes < q4_1_row_bytes(n)) {
        return false;
    }
    const std::uint32_t blocks = n / kQ4_1BlockElems;
    for (std::uint32_t b = 0; b < blocks; ++b) {
        const std::uint8_t* block = data + static_cast<std::size_t>(b) * kQ4_1BlockBytes;
        const float d = q4_1_fp16_to_float(static_cast<std::uint16_t>(block[0] |
                                                                     (block[1] << 8)));
        const float m = q4_1_fp16_to_float(static_cast<std::uint16_t>(block[2] |
                                                                     (block[3] << 8)));
        float* dst = out + static_cast<std::size_t>(b) * kQ4_1BlockElems;
        for (std::uint32_t j = 0; j < 16u; ++j) {
            const std::uint8_t byte = block[4u + j];
            // 前 16 个元素 = 低 nibble；后 16 个 = 高 nibble（块内顺序与
            // gguf/types/q4_1.py 一致）。
            dst[j] = static_cast<float>(byte & 0x0Fu) * d + m;
            dst[16u + j] = static_cast<float>(byte >> 4) * d + m;
        }
    }
    return true;
}

}  // namespace rt
