// runtime/gemm.cpp —— E06 gemm 产品入口的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-gemm.md（v3.2）。本文件实现 gemm_f32 与
// gemm_bf16 两个入口（产品卡 .01 的范围），.02 追加 gemm_q8_0 与 gemm_iq4_nl
// 两个入口，.03（本卡）追加 gemm_q4_k（设计 §8.1）。
//
// 入口内部顺序（设计 §6.1 / §6.4，固定）：提交前校验（设计 §5.2，全部
// InvalidArgument(stage=queue)）→ 赋 weightBytesRead（非空时；通过全部校验后、
// cache.get 之前）→ cache.get（源码在前）→ 栈上拼参数块 → 构造 args（顺序 =
// buffer 索引顺序）→ submit → wait → 收尾（Ok 或失败 → forget；Timeout →
// 不 forget）。每个返回路径补 task。
//
// 参数块（设计 §2.3）：12 字节 = n（uint32）+ rows（uint32）+ tokens（uint32）。
// 全部用「字节数组 + memcpy」逐字段写入（不用 reinterpret_cast 严格别名）；
// MSL 侧按偏移逐字节读出。ConstBytes 不参与 §5.2 的别名比较（R7）。
//
// 调度几何（设计 §3.1）：每（行, 位置）一个线程，grid =
// {ceil(tokens·rows/256),1,1} × {256,1,1}；线程号 tid → t = tid / rows、
// r = tid % rows；t ≥ tokens 的线程直接返回。行内 i 从 0 到 n−1 串行累加，
// 不用线程组内存、无跨线程归约、无两遍。
//
// 与 E05 的差异只有寻址五处（设计 §4.5 不变式）：参数块多读 tokens（offset 8）；
// row = tid 换成 t = tid/rows 与 r = tid%rows；守卫换成 t >= tokens；x 下标换成
// x[t·n + i]；写回换成 y[t·rows + r]。T=1 时五处退化成 E05 的写法。

#include "gemm.hpp"

#include "q4_1_msl.hpp"
#include "deferred_batch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rt {

namespace {

// 范围上限（设计 §5.2）。
constexpr std::uint32_t kGemmMaxN = 8192;
constexpr std::uint32_t kGemmMaxRows = 1048576u;
constexpr std::uint32_t kGemmMaxTokens = 2097152u;
constexpr std::uint64_t kGemmMaxWeightBytes = 1ull << 30;
// 联合上限：tokens·n 与 tokens·rows 各自 ≤ 2^32−1（64 位算，防 32 位溢出）。
constexpr std::uint64_t kGemmMaxIndex = 0xFFFFFFFFull;
// 每个线程组的线程数（设计 §3.1）。
constexpr std::uint32_t kGemmThreads = 256;
// 参数块字节数（设计 §2.3）。
constexpr std::size_t kGemmParamBytes = 12;

// ---- MSL 源码（运行时编译；E06 不用任何编译期宏，宏会进缓存键） ----

// F32 内核（设计 §2.1 / §6.3.1）：元素 i = 行内偏移 4·i 处的 float32，免解码。
constexpr const char* kGemmF32Msl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32），offset 8 = tokens（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemm_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void gemm_f32(device const float* w [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     device const uchar* params [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    const uint n = gemm_load_u32(params, 0);
    const uint rows = gemm_load_u32(params, 4);
    const uint tokens = gemm_load_u32(params, 8);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    // 行内指针必须用 64 位乘法定位（r·n 可达 2^33）。
    device const float* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(n);
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        acc += wrow[i] * x[t * n + i];
    }
    y[t * rows + r] = acc;
}
)METAL";

// BF16 内核（设计 §2.1 / §6.3.2）：元素 i = 行内偏移 2·i 处的 2 字节小端 uint16，
// 位模式左移 16 位塞进 float32 高位（转换精确，先转 float32 再算）。
constexpr const char* kGemmBf16Msl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32），offset 8 = tokens（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemm_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void gemm_bf16(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemm_load_u32(params, 0);
    const uint rows = gemm_load_u32(params, 4);
    const uint tokens = gemm_load_u32(params, 8);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    // 行内指针必须用 64 位乘法定位（r·n·2 可达 2^34）。
    device const uchar* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(n) * 2u;
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        const uint lo = uint(wrow[2u * i]);
        const uint hi = uint(wrow[2u * i + 1u]);
        const uint bits16 = lo | (hi << 8);
        acc += as_type<float>(bits16 << 16) * x[t * n + i];
    }
    y[t * rows + r] = acc;
}
)METAL";

// fp16 → float32 的 MSL 辅助函数：Q8_0 与 IQ4_NL 内核共用同一份字节流。
//
// 设计 §9 的 Q5 定案：E06 不抽共用片段，自放一份 fp16 辅助（E05 的任何文件
// 一个字节都不改，R5）。这是 C++ 源码组织用的宏：展开成一段原始字符串字面量，
// 与前后两段相邻字面量在编译期拼接；Q8_0 / IQ4_NL 拼回的完整源码串各自自足
// （MSL 串之间不能共享代码段，设计 §6.2）。它不给 MSL 源码引入任何预处理
// 定义——设计 §2.3 要求 E06 不用编译期宏（宏会进缓存键）。
//
// 与 E05 的 GEMV_MSL_F16_TO_F32 的差别只有函数名（设计 §4.5 不变式 2 把它写作
// gemm_f16_to_f32）：函数体逐字节相同，名字不影响数值——族 F 的逐位对照就是
// 这个不变式的直接证据。
#define GEMM_MSL_F16_TO_F32 R"METAL(float gemm_f16_to_f32(uint bits) {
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
// 算术部分与 E05 的 gemv_q8_0 逐字相同，只有设计 §4.5 的寻址五处不同。
constexpr const char* kGemmQ8_0Msl =
    R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32），offset 8 = tokens（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemm_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确：
// 正规数直接搬指数与尾数；次正规数（指数全 0）按 mantissa·2^-24 规格化成
// 1.f·2^(e-127)；Inf / NaN 走 IEEE 保留编码。设计 §4.3 要求「先转 float32
// 再参与运算」且转换精确——这里不依赖硬件 half 运算对次正规的处理。
)METAL"
    GEMM_MSL_F16_TO_F32
    R"METAL(
kernel void gemm_q8_0(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemm_load_u32(params, 0);
    const uint rows = gemm_load_u32(params, 4);
    const uint tokens = gemm_load_u32(params, 8);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    const uint blocks = (n + 31u) / 32u;
    const uint stride = blocks * 34u;
    // 行内指针必须用 64 位乘法定位（r·stride 可达 2^30）。
    device const uchar* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 34u;
        const float d = gemm_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
        const uint first = b * 32u;
        uint count = n - first;
        if (count > 32u) {
            count = 32u;
        }
        // 尾块里下标 ≥ n 的元素不读（设计 §1.4 / §6.3.3）。
        for (uint j = 0; j < count; ++j) {
            const uint raw = uint(block[2u + j]);
            const int q = int(raw & 0x7Fu) - int(raw & 0x80u);  // 有符号 int8
            acc += (d * float(q)) * x[t * n + first + j];
        }
    }
    y[t * rows + r] = acc;
}
)METAL";

// IQ4_NL 内核（设计 §2.1 / §6.3.4）：块 18 字节 / 32 元素；d = 块内 [0:2] 的
// 小端 fp16（先转 float32）；块内 j < 16 取 qs[j] 的低 nibble、j ≥ 16 取
// qs[j−16] 的高 nibble；值 = d·LUT[nibble]，LUT 是 MSL 源码里的常量。
// 算术部分与 E05 的 gemv_iq4_nl 逐字相同，只有设计 §4.5 的寻址五处不同。
constexpr const char* kGemmIq4NlMsl =
    R"METAL(
#include <metal_stdlib>
using namespace metal;

// IQ4_NL 的 16 项非线性表（设计 §6.3.4；照 ggml-common.h 的 kvalues_iq4nl）。
// 源码常量，不进参数块。
constant int kGemmIq4NlLut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,   13,   25,   38,   53,   69,   89,   113};

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32），offset 8 = tokens（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemm_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确
//（设计 §4.3：先转 float32 再参与运算，转换精确）。
)METAL"
    GEMM_MSL_F16_TO_F32
    R"METAL(
kernel void gemm_iq4_nl(device const uchar* w [[buffer(0)]],
                        device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        device const uchar* params [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
    const uint n = gemm_load_u32(params, 0);
    const uint rows = gemm_load_u32(params, 4);
    const uint tokens = gemm_load_u32(params, 8);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    const uint blocks = (n + 31u) / 32u;
    const uint stride = blocks * 18u;
    // 行内指针必须用 64 位乘法定位（r·stride 可达 2^30）。
    device const uchar* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 18u;
        const float d = gemm_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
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
            acc += (d * float(kGemmIq4NlLut[nibble])) * x[t * n + first + j];
        }
    }
    y[t * rows + r] = acc;
}
)METAL";

// Q4_K 内核（设计 §2.1 / §6.3.5）：块 144 字节 / 256 元素；d = 块内 [0:2]、
// dmin = 块内 [2:4] 的小端 fp16（先转 float32）；块内 [4:16] 的 12 字节 scales
// 解包成 8 个 6 位刻度 sc[0..7] 与 8 个 6 位极小值 m[0..7]；4 个 64 元素大组，
// 组内前 32 个元素低 nibble（sc[2g]/m[2g]）、后 32 个高 nibble
//（sc[2g+1]/m[2g+1]）；值 = d·sc·q − dmin·m。
//
// 算术部分与 E05 的 gemv_q4_k 逐字相同，只有设计 §4.5 的寻址五处不同：参数块多读
// tokens（offset 8）、row = tid 换成 t = tid/rows 与 r = tid%rows、守卫换成
// t >= tokens、x 下标换成 x[t·n + …]、写回换成 y[t·rows + r]。两个 6 位解包辅助
// 沿用 E05 的原名（gemv_q4k_scale / gemv_q4k_min）：设计 §6.3.5 要求「逐字照 E05
// 的 MSL」，函数名不改才使「只有寻址五处不同」这句话成立；名字不影响数值。
constexpr const char* kGemmQ4KMsl =
    R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32），offset 8 = tokens（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemm_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确
//（设计 §4.3：先转 float32 再算，转换精确）。
)METAL"
    GEMM_MSL_F16_TO_F32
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

kernel void gemm_q4_k(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemm_load_u32(params, 0);
    const uint rows = gemm_load_u32(params, 4);
    const uint tokens = gemm_load_u32(params, 8);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    const uint blocks = (n + 255u) / 256u;
    const uint stride = blocks * 144u;
    // 行内指针必须用 64 位乘法定位（r·stride 可达 2^30）。
    device const uchar* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 144u;
        const float d = gemm_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
        const float dmin = gemm_f16_to_f32(uint(block[2]) | (uint(block[3]) << 8));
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
                    acc += (d1 * float(byte & 0xFu) - m1) * x[t * n + first + g * 64u + k];
                }
                if (first + g * 64u + 32u + k < n) {
                    acc += (d2 * float(byte >> 4) - m2) * x[t * n + first + g * 64u + 32u + k];
                }
            }
        }
    }
    y[t * rows + r] = acc;
}
)METAL";

// H06 grouped（纯追加）：gemm_q4_k_offset 内核。与 gemm_q4_k 逐运算相同（同一
// Q4_K 解码、同一行内累加顺序、同一调度几何），只在寻址上加三个偏移：权重
// 基址的 64 位字节偏移 weightOffset（专家切片），x / y 的 64 位元素偏移
// xOffset / yOffset（聚组时多组共享一块聚集缓冲）。本源码串 = kGemmQ4KMsl +
// 本段（复用其 gemm_load_u32 / gemm_f16_to_f32 / gemv_q4k_scale /
// gemv_q4k_min 与 gemm_q4_k 内核；既有 kGemmQ4KMsl 一字未改，两者缓存键不同）。
// 参数块 40 字节：n(u32)@0 + rows(u32)@4 + tokens(u32)@8 + 保留(u32)@12 +
// weightOffset(u64)@16 + xOffset(u64)@24 + yOffset(u64)@32（小端）。
constexpr const char* kGemmQ4KOffsetExtraMsl = R"METAL(
ulong gemm_load_u64(device const uchar* p, uint offset) {
    ulong v = 0;
    for (uint i = 0; i < 8u; ++i) {
        v |= ulong(p[offset + i]) << (8u * i);
    }
    return v;
}

kernel void gemm_q4_k_offset(device const uchar* w [[buffer(0)]],
                             device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             device const uchar* params [[buffer(3)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint n = gemm_load_u32(params, 0);
    const uint rows = gemm_load_u32(params, 4);
    const uint tokens = gemm_load_u32(params, 8);
    const ulong weightOffset = gemm_load_u64(params, 16);
    const ulong xOffset = gemm_load_u64(params, 24);
    const ulong yOffset = gemm_load_u64(params, 32);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    const uint blocks = (n + 255u) / 256u;
    const uint stride = blocks * 144u;
    // 行内指针：基址 = w + weightOffset（64 位字节偏移），再按 64 位乘法定位行。
    device const uchar* wrow = w + static_cast<size_t>(weightOffset) +
                               static_cast<size_t>(r) * static_cast<size_t>(stride);
    // 输入行基址 = x + xOffset（64 位元素偏移）+ t·n。
    device const float* xrow =
        x + static_cast<size_t>(xOffset) + static_cast<size_t>(t) * static_cast<size_t>(n);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 144u;
        const float d = gemm_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
        const float dmin = gemm_f16_to_f32(uint(block[2]) | (uint(block[3]) << 8));
        const uint first = b * 256u;
        // 与 gemm_q4_k 逐语句相同的 4×64 元素大组解码与累加顺序。
        for (uint g = 0; g < 4u; ++g) {
            device const uchar* qs = block + 16u + g * 32u;
            const float d1 = d * float(gemv_q4k_scale(block, 2u * g));
            const float m1 = dmin * float(gemv_q4k_min(block, 2u * g));
            const float d2 = d * float(gemv_q4k_scale(block, 2u * g + 1u));
            const float m2 = dmin * float(gemv_q4k_min(block, 2u * g + 1u));
            for (uint k = 0; k < 32u; ++k) {
                const uint byte = uint(qs[k]);
                if (first + g * 64u + k < n) {
                    acc += (d1 * float(byte & 0xFu) - m1) * xrow[first + g * 64u + k];
                }
                if (first + g * 64u + 32u + k < n) {
                    acc += (d2 * float(byte >> 4) - m2) * xrow[first + g * 64u + 32u + k];
                }
            }
        }
    }
    y[static_cast<size_t>(yOffset) + static_cast<size_t>(t) * static_cast<size_t>(rows) +
      static_cast<size_t>(r)] = acc;
}
)METAL";

// Q4_1 内核（卡 F03-pre-Q4_1.gemm.01；设计 F-engine.md v2.3 §5.1；解码片段与
// gemv_q4_1 共用 runtime/q4_1_msl.hpp）：
// 块 20 字节 / 32 元素；d = 块内 [0:2]、m = 块内 [2:4] 的小端 fp16（先转
// float32）；块内 [4:20] 是 16 字节 qs。块内元素 j：j < 16 取 qs[j] 的低
// nibble（值 = (qs[j]&0xF)·d + m），j ≥ 16 取 qs[j−16] 的高 nibble
// （值 = (qs[j−16]>>4)·d + m）——与 gguf/types/q4_1.py 的权威口径一致。
//
// 与 E06 的五个入口的差别只有寻址五处（与 E05/E06 的不变式同型）：参数块多读
// tokens（offset 8）、row = tid 换成 t = tid/rows 与 r = tid%rows、守卫换成
// t >= tokens、x 下标换成 x[t·n + …]、写回换成 y[t·rows + r]。
//
// 累加顺序：按元素序（块内 0..15 低 nibble、16..31 高 nibble），与 Python 参考
// （gguf.scalar.matmul 的 f64 顺序点积）的元素序一致；解码与累加在共享片段
// rt_q4_1_accumulate_block 里，gemv_q4_1 调同一段代码（F03-pre.Q4_1.gemv.01
// 验收：T=1 逐位相同）。
constexpr const char* kGemmQ4_1Msl =
    R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32），offset 8 = tokens（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemm_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}
)METAL"
    RT_MSL_Q4_1_ACCUMULATE
    R"METAL(
kernel void gemm_q4_1(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemm_load_u32(params, 0);
    const uint rows = gemm_load_u32(params, 4);
    const uint tokens = gemm_load_u32(params, 8);
    const uint t = tid / rows;
    const uint r = tid % rows;
    if (t >= tokens) {
        return;
    }
    // n 必是 32 的整数倍（入口在提交前拒收非整块），故块数就是 n/32。
    const uint blocks = n / 32u;
    const uint stride = blocks * 20u;
    // 行内指针必须用 64 位乘法定位（r·stride 可达 2^30）。
    device const uchar* wrow = w + static_cast<size_t>(r) * static_cast<size_t>(stride);
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* block = wrow + static_cast<size_t>(b) * 20u;
        const uint first = b * 32u;
        acc = rt_q4_1_accumulate_block(block, x, t * n + first, acc);
    }
    y[t * rows + r] = acc;
}
)METAL";

#undef RT_MSL_Q4_1_ACCUMULATE
#undef GEMM_MSL_F16_TO_F32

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

// 调度几何（设计 §3.1）：每（行, 位置）一个线程，grid 向上取整到整组。
// grid.x 用 64 位算（tokens·rows ≤ 2^32−1，故 groups ≤ 2^24，装得进 uint32）。
Dispatch gemmDispatch(std::uint32_t tokens, std::uint32_t rows) {
    const std::uint64_t total =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(rows);
    const std::uint64_t groups = (total + kGemmThreads - 1) / kGemmThreads;
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = static_cast<std::uint32_t>(groups);
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = kGemmThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

// 提交前校验（设计 §5.2；两个入口共用同一份，顺序固定）：
// n → rows → T → rows×stride（64 位算）→ T·n → T·rows → 别名。全部
// InvalidArgument(stage=queue)，失败发生在 cache.get 之前（不碰 GPU，缓存计数
// 与在途计数不变）。
// 通过时返回 Ok；失败时返回带参数名与实际值的 Status。
Status validateGemm(std::string_view task, std::uint32_t n, std::uint32_t rows,
                     std::uint32_t tokens, std::uint64_t stride, BufferId w, BufferId x,
                     BufferId y) {
    if (n == 0 || n > kGemmMaxN) {
        return invalidArgument(task, "n out of range: " + std::to_string(n));
    }
    if (rows == 0 || rows > kGemmMaxRows) {
        return invalidArgument(task, "rows out of range: " + std::to_string(rows));
    }
    if (tokens == 0 || tokens > kGemmMaxTokens) {
        return invalidArgument(task, "T out of range: " + std::to_string(tokens));
    }
    const std::uint64_t weightTotal = static_cast<std::uint64_t>(rows) * stride;
    if (weightTotal > kGemmMaxWeightBytes) {
        return invalidArgument(task,
                               "weight buffer too large: " + std::to_string(weightTotal) + " bytes");
    }
    // 联合上限（设计 §5.2）：消息里的字节数 = 元素数 × 4（float32 缓冲的实际
    // 字节数）；判定用的是元素数（tokens·n / tokens·rows ≤ 2^32−1）。
    const std::uint64_t xElements = static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(n);
    if (xElements > kGemmMaxIndex) {
        return invalidArgument(task, "x buffer too large: " + std::to_string(xElements * 4u) +
                                         " bytes");
    }
    const std::uint64_t yElements =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(rows);
    if (yElements > kGemmMaxIndex) {
        return invalidArgument(task, "y buffer too large: " + std::to_string(yElements * 4u) +
                                         " bytes");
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

// 校验通过后的公共路径（设计 §6.1 / §6.4；照 E05 gemvRun 的形状，等待常量换成
// kGemmWaitTimeoutMs、参数块换成 12 字节）：
//
//   - 赋 weightBytesRead（非空时；通过全部校验后、cache.get 之前）；
//   - cache.get（源码在前，CompileOptions{} 默认 → fastMath 恒 false）；
//   - 栈上拼 12 字节参数块（n、rows、tokens 各 4 字节小端）；ConstBytes 不参与
//     别名比较（R7）；参数块字节在 submit 的同步编码段里被拷走，submit 返回后即可丢；
//   - args 的顺序 = buffer 索引顺序：W（Read）、x（Read）、y（ReadWrite）、
//     参数块（ConstBytes，固定在最后）；
//   - submit → wait(kGemmWaitTimeoutMs) → 收尾：Ok 或失败（批次已结束）→
//     forget 清批次记录（forget 的返回值不影响入口返回）；Timeout → 不 forget，
//     批次仍在途，调用方不得 release 缓冲，可稍后自行 wait + forget。
Status gemmRun(PipelineCache& cache, QueueSet& queues, const char* kernelSource,
               const char* kernelName, BufferId w, BufferId x, BufferId y, std::uint32_t n,
               std::uint32_t rows, std::uint32_t tokens, std::uint64_t weightBytes,
               std::uint64_t* weightBytesRead, std::string_view task) {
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
    unsigned char param[kGemmParamBytes];  // 栈上 12 字节（设计 §2.3 / §6.4）。
    const std::uint32_t paramN = n;
    const std::uint32_t paramRows = rows;
    const std::uint32_t paramTokens = tokens;
    std::memcpy(param, &paramN, sizeof(paramN));
    std::memcpy(param + 4, &paramRows, sizeof(paramRows));
    std::memcpy(param + 8, &paramTokens, sizeof(paramTokens));
    KernelArgDesc paramDesc;
    paramDesc.kind = KernelArgDesc::Kind::ConstBytes;
    paramDesc.buffer = 0;
    paramDesc.access = Access::Read;
    paramDesc.bytes = param;
    paramDesc.byteLen = static_cast<Bytes>(kGemmParamBytes);
    args.push_back(paramDesc);
    if (deferred::tryAppendCommand(kernel, args,
                                   gemmDispatch(tokens, rows))) {
        return ok();
    }
    BatchId batch = 0;
    st = queues.submit(1, args, kernel, gemmDispatch(tokens, rows), batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    BatchInfo info;
    st = queues.wait(batch, kGemmWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途：调用方不得 release 缓冲，可稍后自行 wait + forget。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

// H06 grouped（B1）：Q4_K 偏移多位置 gemm 的公共校验与命令构造（不提交）。
// 单条命令网格上限：Apple GPU 每个 grid 维 ≤ 65535 线程组（H05 找茬 N5 同类；
// 在 gemm_q4_k_offset_command / submitBatchOnce 两处守卫）。gemm_q4_k_offset 的
// groupsPerGrid[0] = ceil(tokens·rows/256) → tokens·rows ≤ 65535·256 = 16,776,960；
// 超限时单条命令拒收，大形状用 gemm_q4_k_offset_commands 按 T 切块（每段一条
// 命令、同一批内串行；每行独立 → 逐位不变）。
constexpr std::uint32_t kMaxGroupsPerGridDim = 65535;
constexpr std::uint64_t kMaxThreadsPerQ4KOffsetCommand =
    static_cast<std::uint64_t>(kMaxGroupsPerGridDim) * kGemmThreads;  // 16,776,960

Status validateQ4KOffset(std::string_view task, std::uint32_t n, std::uint32_t rows,
                         std::uint32_t tokens, BufferId w, BufferId x, BufferId y,
                         std::uint64_t weightOffset, std::uint64_t xElemOffset,
                         std::uint64_t yElemOffset) {
    const std::uint64_t stride = ((static_cast<std::uint64_t>(n) + 255u) / 256u) * 144u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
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
    const std::uint64_t xElems = static_cast<std::uint64_t>(tokens) * n;
    if (xElemOffset > 0xFFFFFFFFFFFFFFFFull - xElems) {
        return invalidArgument(task, "xElemOffset + tokens*n overflows uint64");
    }
    const std::uint64_t yElems = static_cast<std::uint64_t>(tokens) * rows;
    if (yElemOffset > 0xFFFFFFFFFFFFFFFFull - yElems) {
        return invalidArgument(task, "yElemOffset + tokens*rows overflows uint64");
    }
    return ok();
}

void fillQ4KOffsetCommand(const Kernel& kernel, BufferId w, BufferId x, BufferId y,
                          std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                          std::uint64_t weightOffset, std::uint64_t xElemOffset,
                          std::uint64_t yElemOffset, BatchCommand& out) {
    out = BatchCommand{};
    unsigned char param[40];
    std::memcpy(param, &n, sizeof(n));
    std::memcpy(param + 4, &rows, sizeof(rows));
    std::memcpy(param + 8, &tokens, sizeof(tokens));
    const std::uint32_t reserved = 0;
    std::memcpy(param + 12, &reserved, sizeof(reserved));
    std::memcpy(param + 16, &weightOffset, sizeof(weightOffset));
    std::memcpy(param + 24, &xElemOffset, sizeof(xElemOffset));
    std::memcpy(param + 32, &yElemOffset, sizeof(yElemOffset));
    KernelArgDesc paramDesc;
    paramDesc.kind = KernelArgDesc::Kind::ConstBytes;
    paramDesc.buffer = 0;
    paramDesc.access = Access::Read;
    paramDesc.bytes = nullptr;  // 批量路径不读该指针：字节在 constBytes 里
    paramDesc.byteLen = static_cast<Bytes>(sizeof(param));
    out.kernel = kernel;
    out.args.push_back(bufferArg(w, Access::Read));
    out.args.push_back(bufferArg(x, Access::Read));
    out.args.push_back(bufferArg(y, Access::ReadWrite));
    out.args.push_back(paramDesc);
    out.constBytes.assign(param, param + sizeof(param));
    out.dispatch = gemmDispatch(tokens, rows);
}

}  // namespace

// F32 权重的 gemm（设计 §1.1 / §6.3.1 / §6.4）。
Status gemm_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                std::uint64_t* weightBytesRead, std::string_view task) {
    const std::uint64_t stride = static_cast<std::uint64_t>(n) * 4u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·n·4（设计 §6.1；与 tokens 无关）。
    return gemmRun(cache, queues, kGemmF32Msl, "gemm_f32", w, x, y, n, rows, tokens,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// BF16 权重的 gemm（设计 §1.1 / §6.3.2 / §6.4）。
Status gemm_bf16(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                 std::uint64_t* weightBytesRead, std::string_view task) {
    const std::uint64_t stride = static_cast<std::uint64_t>(n) * 2u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·n·2（设计 §6.1；与 tokens 无关）。
    return gemmRun(cache, queues, kGemmBf16Msl, "gemm_bf16", w, x, y, n, rows, tokens,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// Q8_0 权重的 gemm（设计 §1.1 / §6.3.3 / §6.4）。
Status gemm_q8_0(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                 std::uint64_t* weightBytesRead, std::string_view task) {
    // stride = ceil(n/32)·34（设计 §1.2）。
    const std::uint64_t stride = ((static_cast<std::uint64_t>(n) + 31u) / 32u) * 34u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·stride（设计 §6.1；与 tokens 无关）。
    return gemmRun(cache, queues, kGemmQ8_0Msl, "gemm_q8_0", w, x, y, n, rows, tokens,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// IQ4_NL 权重的 gemm（设计 §1.1 / §6.3.4 / §6.4）。
Status gemm_iq4_nl(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                   std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                   std::uint64_t* weightBytesRead, std::string_view task) {
    // stride = ceil(n/32)·18（设计 §1.2）。
    const std::uint64_t stride = ((static_cast<std::uint64_t>(n) + 31u) / 32u) * 18u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·stride（设计 §6.1；与 tokens 无关）。
    return gemmRun(cache, queues, kGemmIq4NlMsl, "gemm_iq4_nl", w, x, y, n, rows, tokens,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// Q4_K 权重的 gemm（设计 §1.1 / §6.3.5 / §6.4）。
Status gemm_q4_k(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                 std::uint64_t* weightBytesRead, std::string_view task) {
    // stride = ceil(n/256)·144（设计 §1.2）。
    const std::uint64_t stride = ((static_cast<std::uint64_t>(n) + 255u) / 256u) * 144u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // weightBytesRead = rows·stride（设计 §6.1；与 tokens 无关）。
    return gemmRun(cache, queues, kGemmQ4KMsl, "gemm_q4_k", w, x, y, n, rows, tokens,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// Q4_1 权重的 gemm（卡 F03-pre-Q4_1.gemm.01；设计 F-engine.md v2.1 §5.1）。
// 校验顺序：通用形状校验（validateGemm）→ Q4_1 的整块校验（n % 32 == 0）。
// 两者都在碰 GPU 之前，拒收路径不写 weightBytesRead。
Status gemm_q4_1(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                 std::uint64_t* weightBytesRead, std::string_view task) {
    // stride = ceil(n/32)·20（Q4_1 每块 32 元素 / 20 字节）。
    const std::uint64_t stride = ((static_cast<std::uint64_t>(n) + 31u) / 32u) * 20u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    // Q4_1 的权威解码以整块为前提（n 是 32 的整数倍）；非整块拒收。
    if (n % 32u != 0u) {
        return invalidArgument(task, "n must be a multiple of 32 for Q4_1: " +
                                          std::to_string(n));
    }
    // weightBytesRead = rows·stride（与 tokens 无关）。
    return gemmRun(cache, queues, kGemmQ4_1Msl, "gemm_q4_1", w, x, y, n, rows, tokens,
                   static_cast<std::uint64_t>(rows) * stride, weightBytesRead, task);
}

// H06 grouped（E06 纯追加）：Q4_K 多位置 gemm 偏移命令的构造（不提交）。
// 单条命令网格越界（tokens·rows > 65535·256）时拒收；大形状用 _commands 切块。
Status gemm_q4_k_offset_command(PipelineCache& cache, BufferId w, BufferId x, BufferId y,
                                std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                                std::uint64_t weightOffset, std::uint64_t xElemOffset,
                                std::uint64_t yElemOffset, BatchCommand& out,
                                std::string_view task) {
    out = BatchCommand{};
    const Status invalid = validateQ4KOffset(task, n, rows, tokens, w, x, y, weightOffset,
                                             xElemOffset, yElemOffset);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    if (static_cast<std::uint64_t>(tokens) * rows > kMaxThreadsPerQ4KOffsetCommand) {
        return invalidArgument(
            task, "tokens*rows exceeds single-command grid limit: ceil(tokens*rows/256) > 65535 (tokens=" +
                      std::to_string(tokens) + ", rows=" + std::to_string(rows) +
                      "); use gemm_q4_k_offset_commands");
    }
    static const std::string offsetSource =
        std::string(kGemmQ4KMsl) + kGemmQ4KOffsetExtraMsl;
    Kernel kernel;
    Status st = cache.get(offsetSource.c_str(), "gemm_q4_k_offset", CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    fillQ4KOffsetCommand(kernel, w, x, y, n, rows, tokens, weightOffset, xElemOffset, yElemOffset,
                         out);
    return ok();
}

// H06 grouped（B1 修复；E06 纯追加）：按 T 维切块的多位置 gemm 命令（追加到 out）。
Status gemm_q4_k_offset_commands(PipelineCache& cache, BufferId w, BufferId x, BufferId y,
                                 std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                                 std::uint64_t weightOffset, std::uint64_t xElemOffset,
                                 std::uint64_t yElemOffset, std::vector<BatchCommand>& out,
                                 std::string_view task) {
    const Status invalid = validateQ4KOffset(task, n, rows, tokens, w, x, y, weightOffset,
                                             xElemOffset, yElemOffset);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    static const std::string offsetSource =
        std::string(kGemmQ4KMsl) + kGemmQ4KOffsetExtraMsl;
    Kernel kernel;
    Status st = cache.get(offsetSource.c_str(), "gemm_q4_k_offset", CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    // rows ∈ [1, 1048576] → maxTokens ∈ [16, 16776960]；每段 tokens·rows ≤ 上限。
    const std::uint64_t maxTokens = kMaxThreadsPerQ4KOffsetCommand / rows;
    std::uint64_t done = 0;
    while (done < tokens) {
        const std::uint32_t seg = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(maxTokens, static_cast<std::uint64_t>(tokens) - done));
        BatchCommand cmd;
        fillQ4KOffsetCommand(kernel, w, x, y, n, rows, seg, weightOffset,
                             xElemOffset + done * n, yElemOffset + done * rows, cmd);
        out.push_back(std::move(cmd));
        done += seg;
    }
    return ok();
}

}  // namespace rt
