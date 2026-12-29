// runtime/gemv.cpp —— E05 gemv 产品入口的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-gemv.md（v2.3）与 F-engine.md（v2.3）§5.1。
// 本文件实现 gemv_f32、gemv_bf16、gemv_q8_0、gemv_iq4_nl、gemv_q4_k 五个
// E05 入口，以及卡 F03-pre.Q4_1.gemv.01 追加的 gemv_q4_1。
//
// 入口内部顺序（设计 §6.1 / §6.4，固定）：提交前校验（设计 §5.2，全部
// InvalidArgument(stage=queue)）→ 赋 weightBytesRead（非空时；通过全部校验后、
// cache.get 之前）→ cache.get（源码在前）→ 栈上拼参数块 → 构造 args（顺序 =
// buffer 索引顺序）→ submit → wait → 收尾（Ok 或失败 → forget；Timeout →
// 不 forget）。每个返回路径补 task。
//
// 参数块（设计 §2.3）：8 字节 = n（uint32）+ rows（uint32）。全部用「字节数组 +
// memcpy」逐字段写入（不用 reinterpret_cast 严格别名）；MSL 侧按偏移逐字节读出。
// ConstBytes 不参与 §5.2 的别名比较（R7）。
//
// 调度几何（设计 §3）：每行一个线程，grid = {ceil(rows/256),1,1} × {256,1,1}；
// 行内 i 从 0 到 n−1 串行累加，不用线程组内存、无跨线程归约、无两遍。

#include "gemv.hpp"

#include "q4_1_msl.hpp"
#include "deferred_batch.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rt {

namespace {

// 范围上限（设计 §5.2）。
constexpr std::uint32_t kGemvMaxN = 8192;
constexpr std::uint32_t kGemvMaxRows = 1048576u;
constexpr std::uint64_t kGemvMaxWeightBytes = 1ull << 30;
// 每个线程组的线程数（设计 §3）。
constexpr std::uint32_t kGemvThreads = 256;
// 参数块字节数（设计 §2.3）。
constexpr std::size_t kGemvParamBytes = 8;

// ---- MSL 源码（运行时编译；E05 不用任何编译期宏，宏会进缓存键） ----

// F32 内核（设计 §2.1 / §6.3.1）：元素 i = 行内偏移 4·i 处的 float32，免解码。
constexpr const char* kGemvF32Msl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemv_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void gemv_f32(device const float* w [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     device const uchar* params [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    // 行内指针必须用 64 位乘法定位（row·n 可达 2^33）。
    device const float* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(n);
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        acc += wrow[i] * x[i];
    }
    y[row] = acc;
}
)METAL";

// BF16 内核（设计 §2.1 / §6.3.2）：元素 i = 行内偏移 2·i 处的 2 字节小端 uint16，
// 位模式左移 16 位塞进 float32 高位（转换精确，先转 float32 再算）。
constexpr const char* kGemvBf16Msl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemv_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void gemv_bf16(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    // 行内指针必须用 64 位乘法定位（row·n·2 可达 2^34）。
    device const uchar* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(n) * 2u;
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        const uint lo = uint(wrow[2u * i]);
        const uint hi = uint(wrow[2u * i + 1u]);
        const uint bits16 = lo | (hi << 8);
        acc += as_type<float>(bits16 << 16) * x[i];
    }
    y[row] = acc;
}
)METAL";

// fp16 → float32 的 MSL 辅助函数：Q8_0 与 IQ4_NL 内核共用同一份字节流（.02 评审
// 非阻断②：原来在两个内核源码串里各有一份拷贝，函数体逐字节相同、只有注释不同）。
// 这是 C++ 源码组织用的宏：展开成一段原始字符串字面量，与前后两段相邻字面量在
// 编译期拼接；Q8_0 / IQ4_NL 拼回的完整源码串与抽取前逐字节相同（一次性比对脚本
// 见 .runs/E05.03/fp16-dedup-check.py）。它不给 MSL 源码引入任何预处理定义——
// 设计 §6.1 要求 E05 不用编译期宏（宏会进缓存键）。
#define GEMV_MSL_F16_TO_F32 R"METAL(float gemv_f16_to_f32(uint bits) {
    const uint sign = (bits >> 15) & 1u;
    const uint exponent = (bits >> 10) & 0x1Fu;
    const uint mantissa = bits & 0x3FFu;
    uint out;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            out = sign << 31;  // ±0
        } else {
            // 次正规：值 = mantissa · 2^-24；规格化成 1.f · 2^(e-127)。
            uint m = mantissa;
            int e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            out = (sign << 31) | (uint(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exponent == 0x1Fu) {
        out = (sign << 31) | (0xFFu << 23) | (mantissa << 13);  // Inf / NaN
    } else {
        out = (sign << 31) | ((exponent - 15u + 127u) << 23) | (mantissa << 13);
    }
    return as_type<float>(out);
}
)METAL"

// Q8_0 内核（设计 §2.1 / §6.3.3）：块 34 字节 / 32 元素；d = 块内 [0:2] 的
// 小端 fp16（先转 float32），元素 j = 块内 [2+j] 的有符号 int8，值 = d·q。
constexpr const char* kGemvQ8_0Msl =
    R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemv_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确：
// 正规数直接搬指数与尾数；次正规数（指数全 0）按 mantissa·2^-24 规格化成
// 1.f·2^(e-127)；Inf / NaN 走 IEEE 保留编码。设计 §4.2 要求「先转 float32
// 再参与运算」且转换精确——这里不依赖硬件 half 运算对次正规的处理。
)METAL"
    GEMV_MSL_F16_TO_F32
    R"METAL(
kernel void gemv_q8_0(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    const uint blocks = (n + 31u) / 32u;
    const uint stride = blocks * 34u;
    // 行内指针必须用 64 位乘法定位（row·stride 可达 2^30）。
    device const uchar* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 34u;
        const float d = gemv_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
        const uint first = b * 32u;
        uint count = n - first;
        if (count > 32u) {
            count = 32u;
        }
        // 尾块里下标 ≥ n 的元素不读（设计 §1.4 / §6.3.3）。
        for (uint j = 0; j < count; ++j) {
            const uint raw = uint(block[2u + j]);
            const int q = int(raw & 0x7Fu) - int(raw & 0x80u);  // 有符号 int8
            acc += (d * float(q)) * x[first + j];
        }
    }
    y[row] = acc;
}
)METAL";

// IQ4_NL 内核（设计 §2.1 / §6.3.4）：块 18 字节 / 32 元素；d = 块内 [0:2] 的
// 小端 fp16（先转 float32）；块内 j < 16 取 qs[j] 的低 nibble、j ≥ 16 取
// qs[j−16] 的高 nibble；值 = d·LUT[nibble]，LUT 是 MSL 源码里的常量。
constexpr const char* kGemvIq4NlMsl =
    R"METAL(
#include <metal_stdlib>
using namespace metal;

// IQ4_NL 的 16 项非线性表（设计 §6.3.4；照 ggml-common.h 的 kvalues_iq4nl）。
// 源码常量，不进参数块。
constant int kGemvIq4NlLut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,   13,   25,   38,   53,   69,   89,   113};

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemv_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确
//（设计 §4.2：先转 float32 再参与运算，转换精确）。
)METAL"
    GEMV_MSL_F16_TO_F32
    R"METAL(
kernel void gemv_iq4_nl(device const uchar* w [[buffer(0)]],
                        device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        device const uchar* params [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    const uint blocks = (n + 31u) / 32u;
    const uint stride = blocks * 18u;
    // 行内指针必须用 64 位乘法定位（row·stride 可达 2^30）。
    device const uchar* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 18u;
        const float d = gemv_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
        const uint first = b * 32u;
        uint count = n - first;
        if (count > 32u) {
            count = 32u;
        }
        // 尾块里下标 ≥ n 的元素不读（设计 §1.4 / §6.3.4）。
        for (uint j = 0; j < count; ++j) {
            // j < 16 → qs[j] 低 nibble；j ≥ 16 → qs[j−16] 高 nibble（设计 §6.3.4）。
            const uint index = (j < 16u) ? j : (j - 16u);
            const uint byte = uint(block[2u + index]);
            const uint nibble = (j < 16u) ? (byte & 0xFu) : (byte >> 4);
            acc += (d * float(kGemvIq4NlLut[nibble])) * x[first + j];
        }
    }
    y[row] = acc;
}
)METAL";

// Q4_K 内核（设计 §2.1 / §6.3.5）：块 144 字节 / 256 元素；d = 块内 [0:2]、
// dmin = 块内 [2:4] 的小端 fp16（先转 float32）；块内 [4:16] 的 12 字节 scales
// 解包成 8 个 6 位刻度 sc[0..7] 与 8 个 6 位极小值 m[0..7]；4 个 64 元素大组，
// 组内前 32 个元素低 nibble（sc[2g]/m[2g]）、后 32 个高 nibble
//（sc[2g+1]/m[2g+1]）；值 = d·sc·q − dmin·m。
constexpr const char* kGemvQ4KMsl =
    R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemv_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确
//（设计 §4.2：先转 float32 再参与运算，转换精确）。
)METAL"
    GEMV_MSL_F16_TO_F32
    R"METAL(
// 6 位刻度 sc[j]（设计 §6.3.5，逐字照 gguf/types/q4_k.py 的 _unpack_scales，
// 与 ggml-quants.c 的 get_scale_min_k4 同形：j < 4 取 [4+j] 低 6 位，
// j ≥ 4 取 [8+j] 低 4 位拼 [j] 的高 2 位）。
uint gemv_q4k_scale(device const uchar* block, uint j) {
    if (j < 4u) {
        return uint(block[4u + j]) & 0x3Fu;
    }
    return (uint(block[8u + j]) & 0x0Fu) | ((uint(block[j]) >> 6) << 4);
}

// 6 位极小值 m[j]（同上：j < 4 取 [8+j] 低 6 位，j ≥ 4 取 [8+j] 高 4 位拼
// [4+j] 的高 2 位）。
uint gemv_q4k_min(device const uchar* block, uint j) {
    if (j < 4u) {
        return uint(block[8u + j]) & 0x3Fu;
    }
    return (uint(block[8u + j]) >> 4) | ((uint(block[4u + j]) >> 6) << 4);
}

kernel void gemv_q4_k(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    const uint blocks = (n + 255u) / 256u;
    const uint stride = blocks * 144u;
    // 行内指针必须用 64 位乘法定位（row·stride 可达 2^30）。
    device const uchar* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 144u;
        const float d = gemv_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
        const float dmin = gemv_f16_to_f32(uint(block[2]) | (uint(block[3]) << 8));
        const uint first = b * 256u;
        // 4 个 64 元素大组（设计 §6.3.5）：组 g 用块内 [16+g·32 : +32] 的 32
        // 字节，组内元素 k（0–63）→ 字节 16+g·32+(k mod 32)，k < 32 低 nibble
        // 用 sc[2g]/m[2g]、k ≥ 32 高 nibble 用 sc[2g+1]/m[2g+1]；值 =
        // d·sc·q − dmin·m。尾块里下标 ≥ n 的元素不读（设计 §1.4 / §6.3.5）。
        for (uint g = 0; g < 4u; ++g) {
            device const uchar* qs = block + 16u + g * 32u;
            const float d1 = d * float(gemv_q4k_scale(block, 2u * g));
            const float m1 = dmin * float(gemv_q4k_min(block, 2u * g));
            const float d2 = d * float(gemv_q4k_scale(block, 2u * g + 1u));
            const float m2 = dmin * float(gemv_q4k_min(block, 2u * g + 1u));
            for (uint k = 0; k < 32u; ++k) {
                const uint byte = uint(qs[k]);
                if (first + g * 64u + k < n) {
                    acc += (d1 * float(byte & 0xFu) - m1) * x[first + g * 64u + k];
                }
                if (first + g * 64u + 32u + k < n) {
                    acc += (d2 * float(byte >> 4) - m2) * x[first + g * 64u + 32u + k];
                }
            }
        }
    }
    y[row] = acc;
}
)METAL";

// H02 pack（纯追加）：gemv_q4_k_offset 内核。与 gemv_q4_k 逐运算相同（同一
// Q4_K 解码、同一行内累加顺序、同一调度几何），只在行指针定位上加参数块里的
// 64 位字节偏移 weightOffset。本源码串 = kGemvQ4KMsl + 本段（复用其
// gemv_load_u32 / gemv_f16_to_f32 / gemv_q4k_scale / gemv_q4k_min 与
// gemv_q4_k 内核；既有 kGemvQ4KMsl 一字未改，两者缓存键不同）。
// 参数块 16 字节：n(u32)@0 + rows(u32)@4 + weightOffset(u64)@8（小端）。
constexpr const char* kGemvQ4KOffsetExtraMsl = R"METAL(
ulong gemv_load_u64(device const uchar* p, uint offset) {
    ulong v = 0;
    for (uint i = 0; i < 8u; ++i) {
        v |= ulong(p[offset + i]) << (8u * i);
    }
    return v;
}

kernel void gemv_q4_k_offset(device const uchar* w [[buffer(0)]],
                             device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             device const uchar* params [[buffer(3)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const ulong weightOffset = gemv_load_u64(params, 8);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    const uint blocks = (n + 255u) / 256u;
    const uint stride = blocks * 144u;
    // 行内指针：基址 = w + weightOffset（64 位字节偏移），再按 64 位乘法定位行。
    device const uchar* wrow = w + static_cast<size_t>(weightOffset) +
                               static_cast<size_t>(row) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 144u;
        const float d = gemv_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
        const float dmin = gemv_f16_to_f32(uint(block[2]) | (uint(block[3]) << 8));
        const uint first = b * 256u;
        // 与 gemv_q4_k 逐语句相同的 4×64 元素大组解码与累加顺序。
        for (uint g = 0; g < 4u; ++g) {
            device const uchar* qs = block + 16u + g * 32u;
            const float d1 = d * float(gemv_q4k_scale(block, 2u * g));
            const float m1 = dmin * float(gemv_q4k_min(block, 2u * g));
            const float d2 = d * float(gemv_q4k_scale(block, 2u * g + 1u));
            const float m2 = dmin * float(gemv_q4k_min(block, 2u * g + 1u));
            for (uint k = 0; k < 32u; ++k) {
                const uint byte = uint(qs[k]);
                if (first + g * 64u + k < n) {
                    acc += (d1 * float(byte & 0xFu) - m1) * x[first + g * 64u + k];
                }
                if (first + g * 64u + 32u + k < n) {
                    acc += (d2 * float(byte >> 4) - m2) * x[first + g * 64u + 32u + k];
                }
            }
        }
    }
    y[row] = acc;
}
)METAL";

// Q4_1 内核（卡 F03-pre.Q4_1.gemv.01；设计 F-engine.md v2.3 §5.1 / §11.1）：
// 解码与累加直接拼接 runtime/q4_1_msl.hpp 的共享片段（与 gemm_q4_1 同一段
// MSL 代码：块 20 字节 / 32 元素、fp16 d/m、低 nibble 前 16 元素、高 nibble
// 后 16 元素、值 = nibble·d + m、按元素序累加），因此 T=1 时与 gemm_q4_1
// 的浮点运算序列逐字相同（验收：逐位相同）。
// 与 E05 五个内核的差别只有寻址：n 必是 32 的整数倍（入口提交前拒收非整块），
// blocks = n/32、stride = blocks·20，每行一个线程，行内按块调用共享片段。
constexpr const char* kGemvQ4_1Msl =
    R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemv_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}
)METAL"
    RT_MSL_Q4_1_ACCUMULATE
    R"METAL(
kernel void gemv_q4_1(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    // n 必是 32 的整数倍（入口在提交前拒收非整块），故块数就是 n/32。
    const uint blocks = n / 32u;
    const uint stride = blocks * 20u;
    // 行内指针必须用 64 位乘法定位（row·stride 可达 2^30）。
    device const uchar* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 20u;
        const uint first = b * 32u;
        acc = rt_q4_1_accumulate_block(block, x, first, acc);
    }
    y[row] = acc;
}
)METAL";

#undef RT_MSL_Q4_1_ACCUMULATE

// InvalidArgument(stage=queue) 的统一构造（照 E04 kernels.cpp:300–308）。
Status invalidArgument(std::string_view task, std::string message) {
    Status st;
    st.code = Status::Code::InvalidArgument;
    st.stage = "queue";
    st.task = std::string(task);
    st.object = 0;
    st.message = std::move(message);
    return st;
}

// BufferRef 实参描述符（照 E04 kernels.cpp:305–311 的 bufferArg 形状）。
KernelArgDesc bufferArg(BufferId id, Access access) {
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

// 调度几何（设计 §3）：每行一个线程，grid 向上取整到整组。
Dispatch gemvDispatch(std::uint32_t rows) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = (rows + kGemvThreads - 1) / kGemvThreads;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = kGemvThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

// 提交前校验（设计 §5.2；五个入口共用同一份，顺序固定）：
// n → rows → rows×stride（64 位算）→ 别名。全部 InvalidArgument(stage=queue)，
// 失败发生在 cache.get 之前（不碰 GPU，缓存计数与在途计数不变）。
// 通过时返回 Ok；失败时返回带参数名与实际值的 Status。
Status validateGemv(std::string_view task, std::uint32_t n, std::uint32_t rows,
                     std::uint64_t stride, BufferId w, BufferId x, BufferId y) {
    if (n == 0 || n > kGemvMaxN) {
        return invalidArgument(task, "n out of range: " + std::to_string(n));
    }
    if (rows == 0 || rows > kGemvMaxRows) {
        return invalidArgument(task, "rows out of range: " + std::to_string(rows));
    }
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * stride;
    if (total > kGemvMaxWeightBytes) {
        return invalidArgument(task, "weight buffer too large: " + std::to_string(total) + " bytes");
    }
    if (w == x) {
        return invalidArgument(task, "buffer alias: W == x");
    }
    if (w == y) {
        return invalidArgument(task, "buffer alias: W == y");
    }
    if (x == y) {
        return invalidArgument(task, "buffer alias: x == y");
    }
    return ok();
}

// 校验通过后的公共路径（设计 §6.1 / §6.4；照 E04 kernels.cpp:343–381 的
// submitAndWait 形状，等待常量换成 kGemvWaitTimeoutMs）：
//
//   - 赋 weightBytesRead（非空时；通过全部校验后、cache.get 之前）；
//   - cache.get（源码在前，CompileOptions{} 默认 → fastMath 恒 false）；
//   - 栈上拼 8 字节参数块（n、rows 各 4 字节小端）；ConstBytes 不参与别名
//     比较（R7）；参数块字节在 submit 的同步编码段里被拷走，submit 返回后即可丢；
//   - args 的顺序 = buffer 索引顺序：W（Read）、x（Read）、y（ReadWrite）、
//     参数块（ConstBytes，固定在最后）；
//   - submit → wait(kGemvWaitTimeoutMs) → 收尾：Ok 或失败（批次已结束）→
//     forget 清批次记录（forget 的返回值不影响入口返回）；Timeout → 不 forget，
//     批次仍在途，调用方不得 release 缓冲，可稍后自行 wait + forget。
Status gemvRun(PipelineCache& cache, QueueSet& queues, const char* kernelSource,
               const char* kernelName, BufferId w, BufferId x, BufferId y, std::uint32_t n,
               std::uint32_t rows, std::uint64_t weightBytes, std::uint64_t* weightBytesRead,
               std::string_view task) {
    if (weightBytesRead != nullptr) {
        *weightBytesRead = weightBytes;
    }
    Kernel kernel;
    Status st = cache.get(kernelSource, kernelName, CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(w, Access::Read));
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));
    unsigned char param[kGemvParamBytes];  // 栈上 8 字节（设计 §2.3 / §6.4）。
    const std::uint32_t paramN = n;
    const std::uint32_t paramRows = rows;
    std::memcpy(param, &paramN, sizeof(paramN));
    std::memcpy(param + 4, &paramRows, sizeof(paramRows));
    KernelArgDesc paramDesc;
    paramDesc.kind = KernelArgDesc::Kind::ConstBytes;
    paramDesc.buffer = 0;
    paramDesc.access = Access::Read;
    paramDesc.bytes = param;
    paramDesc.byteLen = static_cast<Bytes>(kGemvParamBytes);
    args.push_back(paramDesc);
    if (deferred::tryAppendCommand(kernel, args, gemvDispatch(rows))) {
        return ok();
    }
    BatchId batch = 0;
    st = queues.submit(1, args, kernel, gemvDispatch(rows), batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    BatchInfo info;
    st = queues.wait(batch, kGemvWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途：调用方不得 release 缓冲，可稍后自行 wait + forget。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

// H02 pack（纯追加）：gemv_q4_k_offset 的提交路径。与 gemvRun 同形（同一
// 校验后顺序：cache.get → 参数块 → args → submit → wait → 收尾），参数块
// 换成 16 字节：n(u32) + rows(u32) + weightOffset(u64)；既有 gemvRun 一行不动。
Status gemvRunOffset(PipelineCache& cache, QueueSet& queues, const char* kernelSource,
                     const char* kernelName, BufferId w, BufferId x, BufferId y,
                     std::uint32_t n, std::uint32_t rows, std::uint64_t weightOffset,
                     std::uint64_t weightBytes, std::uint64_t* weightBytesRead,
                     std::string_view task) {
    if (weightBytesRead != nullptr) {
        *weightBytesRead = weightBytes;
    }
    Kernel kernel;
    Status st = cache.get(kernelSource, kernelName, CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(w, Access::Read));
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));
    unsigned char param[16];
    const std::uint32_t paramN = n;
    const std::uint32_t paramRows = rows;
    std::memcpy(param, &paramN, sizeof(paramN));
    std::memcpy(param + 4, &paramRows, sizeof(paramRows));
    std::memcpy(param + 8, &weightOffset, sizeof(weightOffset));
    KernelArgDesc paramDesc;
    paramDesc.kind = KernelArgDesc::Kind::ConstBytes;
    paramDesc.buffer = 0;
    paramDesc.access = Access::Read;
    paramDesc.bytes = param;
    paramDesc.byteLen = static_cast<Bytes>(sizeof(param));
    args.push_back(paramDesc);
    if (deferred::tryAppendCommand(kernel, args, gemvDispatch(rows))) {
        return ok();
    }
    BatchId batch = 0;
    st = queues.submit(1, args, kernel, gemvDispatch(rows), batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    BatchInfo info;
    st = queues.wait(batch, kGemvWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途：调用方不得 release 缓冲，可稍后自行 wait + forget。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

// 量化格式的行步长（设计 §1.2）：stride = ceil(n / 块元素数) · 块字节数。
std::uint64_t gemvQuantStride(std::uint32_t n, std::uint64_t blockElems,
                              std::uint64_t blockBytes) {
    const std::uint64_t blocks =
        (static_cast<std::uint64_t>(n) + blockElems - 1u) / blockElems;
    return blocks * blockBytes;
}

}  // namespace

// F32 权重的 gemv（设计 §1.1 / §6.3.1 / §6.4）。
Status gemv_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                std::uint32_t n, std::uint32_t rows, std::uint64_t* weightBytesRead,
                std::string_view task) {
    const std::uint64_t stride = static_cast<std::uint64_t>(n) * 4u;
    const Status invalid = validateGemv(task, n, rows, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·n·4（设计 §6.1）。
    return gemvRun(cache, queues, kGemvF32Msl, "gemv_f32", w, x, y, n, rows,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// BF16 权重的 gemv（设计 §1.1 / §6.3.2 / §6.4）。
Status gemv_bf16(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint64_t* weightBytesRead,
                 std::string_view task) {
    const std::uint64_t stride = static_cast<std::uint64_t>(n) * 2u;
    const Status invalid = validateGemv(task, n, rows, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·n·2（设计 §6.1）。
    return gemvRun(cache, queues, kGemvBf16Msl, "gemv_bf16", w, x, y, n, rows,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// Q8_0 权重的 gemv（设计 §1.1 / §6.3.3 / §6.4）。
Status gemv_q8_0(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint64_t* weightBytesRead,
                 std::string_view task) {
    const std::uint64_t stride = gemvQuantStride(n, 32u, 34u);
    const Status invalid = validateGemv(task, n, rows, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·stride（设计 §6.1：量化格式 = rows·stride）。
    return gemvRun(cache, queues, kGemvQ8_0Msl, "gemv_q8_0", w, x, y, n, rows,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// IQ4_NL 权重的 gemv（设计 §1.1 / §6.3.4 / §6.4）。
Status gemv_iq4_nl(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                   std::uint32_t n, std::uint32_t rows, std::uint64_t* weightBytesRead,
                   std::string_view task) {
    const std::uint64_t stride = gemvQuantStride(n, 32u, 18u);
    const Status invalid = validateGemv(task, n, rows, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·stride（设计 §6.1：量化格式 = rows·stride）。
    return gemvRun(cache, queues, kGemvIq4NlMsl, "gemv_iq4_nl", w, x, y, n, rows,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// Q4_K 权重的 gemv（设计 §1.1 / §6.3.5 / §6.4）。
Status gemv_q4_k(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint64_t* weightBytesRead,
                 std::string_view task) {
    const std::uint64_t stride = gemvQuantStride(n, 256u, 144u);
    const Status invalid = validateGemv(task, n, rows, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·stride（设计 §6.1：量化格式 = rows·stride）。
    return gemvRun(cache, queues, kGemvQ4KMsl, "gemv_q4_k", w, x, y, n, rows,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// Q4_K 权重的带偏移 gemv（H02 pack，纯追加；设计 H-engine.md v2 §2① H02 行 /
// §6.1 写锁；既有 gemv_q4_k 一行不动）。校验顺序：validateGemv（同 gemv_q4_k）
// → weightOffset 块对齐（144 的倍数）→ weightOffset + rows·stride 不溢出；全部
// 在碰 GPU 之前。内核源码 = kGemvQ4KMsl + kGemvQ4KOffsetExtraMsl（同一解码与
// 累加序列，基址加 weightOffset）。
Status gemv_q4_k_offset(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                        BufferId y, std::uint32_t n, std::uint32_t rows,
                        std::uint64_t weightOffset, std::uint64_t* weightBytesRead,
                        std::string_view task) {
    const std::uint64_t stride = gemvQuantStride(n, 256u, 144u);
    const Status invalid = validateGemv(task, n, rows, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    if (weightOffset % 144u != 0u) {
        return invalidArgument(task, "weightOffset not aligned to 144-byte Q4_K block: " +
                                          std::to_string(weightOffset));
    }
    const std::uint64_t sliceBytes = static_cast<std::uint64_t>(rows) * stride;
    if (weightOffset > 0xFFFFFFFFFFFFFFFFull - sliceBytes) {
        return invalidArgument(task, "weightOffset + rows*stride overflows uint64");
    }
    static const std::string offsetSource =
        std::string(kGemvQ4KMsl) + kGemvQ4KOffsetExtraMsl;
    // weightBytesRead = rows·stride（切片内读的字节数，与 gemv_q4_k 同式）。
    return gemvRunOffset(cache, queues, offsetSource.c_str(), "gemv_q4_k_offset", w, x, y, n,
                         rows, weightOffset, sliceBytes, weightBytesRead, task);
}

// Q4_1 权重的 gemv（卡 F03-pre.Q4_1.gemv.01；设计 F-engine.md v2.3 §5.1 / §11.1）。
// 校验顺序：通用校验（validateGemv）→ Q4_1 的整块校验（n % 32 == 0）；两者都在
// 碰 GPU 之前，拒收路径不写 weightBytesRead。
Status gemv_q4_1(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint64_t* weightBytesRead,
                 std::string_view task) {
    // stride = ceil(n/32)·20（Q4_1 每块 32 元素 / 20 字节）；n 是 32 的倍数时
    // 即 (n/32)·20，与 rt::q4_1_row_bytes(n) 同式。
    const std::uint64_t stride = gemvQuantStride(n, 32u, 20u);
    const Status invalid = validateGemv(task, n, rows, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // Q4_1 的权威解码以整块为前提（n 是 32 的整数倍）；非整块拒收。
    if (n % 32u != 0u) {
        return invalidArgument(task, "n must be a multiple of 32 for Q4_1: " +
                                          std::to_string(n));
    }
    // weightBytesRead = rows·stride（与 gemm_q4_1 同式）。
    return gemvRun(cache, queues, kGemvQ4_1Msl, "gemv_q4_1", w, x, y, n, rows,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// H05 submit（E05 纯追加；既有 gemv_q4_k / gemv_q4_k_offset 一行不动）：不提交，
// 只把一次 gemv_q4_k_offset 的 kernel 句柄、实参描述、参数块字节与调度几何填进
// out，供 QueueSet::submitBatch 编进批量命令缓冲。校验与 gemv_q4_k_offset 完全
// 相同（validateGemv → weightOffset 144 块对齐 → offset + rows·stride 不溢出；
// 全部 InvalidArgument(stage=queue)，失败发生在 cache.get 之前，out 置空）。
// 内核源码串与缓存键与 gemv_q4_k_offset 相同（同一 kernel，PipelineCache 命中
// 同一个 pipeline）；args 顺序 = buffer 索引序：W(Read) / x(Read) / y(ReadWrite)
// / 16 字节参数块 ConstBytes（n@0 + rows@4 + weightOffset@8，小端，字节放进
// out.constBytes）。
Status gemv_q4_k_offset_command(PipelineCache& cache, BufferId w, BufferId x, BufferId y,
                                std::uint32_t n, std::uint32_t rows,
                                std::uint64_t weightOffset, BatchCommand& out,
                                std::string_view task) {
    out = BatchCommand{};
    const std::uint64_t stride = gemvQuantStride(n, 256u, 144u);
    const Status invalid = validateGemv(task, n, rows, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    if (weightOffset % 144u != 0u) {
        return invalidArgument(task, "weightOffset not aligned to 144-byte Q4_K block: " +
                                          std::to_string(weightOffset));
    }
    const std::uint64_t sliceBytes = static_cast<std::uint64_t>(rows) * stride;
    if (weightOffset > 0xFFFFFFFFFFFFFFFFull - sliceBytes) {
        return invalidArgument(task, "weightOffset + rows*stride overflows uint64");
    }
    static const std::string offsetSource =
        std::string(kGemvQ4KMsl) + kGemvQ4KOffsetExtraMsl;
    Kernel kernel;
    Status st = cache.get(offsetSource.c_str(), "gemv_q4_k_offset", CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    unsigned char param[16];
    const std::uint32_t paramN = n;
    const std::uint32_t paramRows = rows;
    std::memcpy(param, &paramN, sizeof(paramN));
    std::memcpy(param + 4, &paramRows, sizeof(paramRows));
    std::memcpy(param + 8, &weightOffset, sizeof(weightOffset));
    KernelArgDesc paramDesc;
    paramDesc.kind = KernelArgDesc::Kind::ConstBytes;
    paramDesc.buffer = 0;
    paramDesc.access = Access::Read;
    paramDesc.bytes = nullptr;  // 批量路径不读该指针：字节在 constBytes 里
    paramDesc.byteLen = static_cast<Bytes>(sizeof(param));
    out.kernel = std::move(kernel);
    out.args.push_back(bufferArg(w, Access::Read));
    out.args.push_back(bufferArg(x, Access::Read));
    out.args.push_back(bufferArg(y, Access::ReadWrite));
    out.args.push_back(paramDesc);
    out.constBytes.assign(param, param + sizeof(param));
    out.dispatch = gemvDispatch(rows);
    return ok();
}

}  // namespace rt
