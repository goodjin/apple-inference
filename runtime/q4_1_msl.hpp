// runtime/q4_1_msl.hpp —— Q4_1 解码的 MSL 共享片段（gemm_q4_1 与 gemv_q4_1 共用）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§5.1（Q4_1 内核决策与验收：
// 与 gemm_q4_1 T=1 逐位相同）与 §11.1（F03-pre.Q4_1.gemv.01 行）。
//
// 为什么单独抽一个头：Q4_1 的解码口径（20 字节 / 32 元素块、fp16 d/m、低
// nibble 前 16 元素、高 nibble 后 16 元素、值 = nibble·d + m、按元素序累加）
// 已经在 CPU 解码辅助（runtime/q4_1_cpu.cpp）与 gemm_q4_1 各有一份。gemv_q4_1
// 若再内联一份就是第三份 MSL 拷贝，两处解码容易漂移；这里把「fp16 → f32」与
// 「一个块按元素序累加」抽成同一段 MSL 文本，gemm_q4_1 与 gemv_q4_1 的源码串
// 都拼接它。两边调用的累加顺序、块地址与 x 基址表达式逐字相同，因此 T=1 时
// 两条路径的浮点运算序列一致（逐位相同的依据）。
//
// 这是 C++ 源码组织用的宏（展开成原始字符串字面量，编译期与前后字面量拼接，
// 与 runtime/gemv.cpp 的 GEMV_MSL_F16_TO_F32、runtime/gemm.cpp 的
// GEMM_MSL_F16_TO_F32 同型）；它不给 MSL 源码引入任何预处理定义（设计 §6.1
// 要求内核不用编译期宏，宏会进缓存键）。
#ifndef RT_Q4_1_MSL_HPP
#define RT_Q4_1_MSL_HPP

// fp16（IEEE-754 binary16）位模式 → float32 + 一个 Q4_1 块按元素序累加。
// 用法：把 RT_MSL_Q4_1_ACCUMULATE 拼进内核源码串，内核里调用
//   acc = rt_q4_1_accumulate_block(block, x, base, acc);
// 其中 base 是该块第一个元素在 x 里的下标（gemm：t·n + first；gemv：first），
// 函数内部对 x[base + j] 与 x[base + 16 + j] 依次做 acc += value * x[...]。
#define RT_MSL_Q4_1_ACCUMULATE R"METAL(
// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确：
// 正规数直接搬指数与尾数；次正规数（指数全 0）按 mantissa·2^-24 规格化成
// 1.f·2^(e-127)；Inf / NaN 走 IEEE 保留编码（设计 §4.2：先转 float32 再参与
// 运算，转换精确——不依赖硬件 half 运算对次正规的处理）。
float rt_q4_1_f16_to_f32(uint bits) {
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

// 一个 Q4_1 块（20 字节 / 32 元素）：d = 块内 [0:2]、m = 块内 [2:4] 的小端
// fp16（先转 float32）；块内 [4:20] 是 16 字节 qs。块内前 16 个元素取 qs[j]
// 的低 nibble（值 = (qs[j]&0xF)·d + m），后 16 个元素取 qs[j] 的高 nibble
// （值 = (qs[j]>>4)·d + m）——与 gguf/types/q4_1.py 的权威口径一致。
// 按元素序（0..15 低、16..31 高）把本块的乘加累加进 acc 并返回。
float rt_q4_1_accumulate_block(device const uchar* block, device const float* x, uint base,
                               float acc) {
    const float d = rt_q4_1_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
    const float m = rt_q4_1_f16_to_f32(uint(block[2]) | (uint(block[3]) << 8));
    // 前 16 个元素 = 低 nibble（元素序在前）。
    for (uint j = 0; j < 16u; ++j) {
        const uint byte = uint(block[4u + j]);
        const float value = float(byte & 0xFu) * d + m;
        acc += value * x[base + j];
    }
    // 后 16 个元素 = 高 nibble。
    for (uint j = 0; j < 16u; ++j) {
        const uint byte = uint(block[4u + j]);
        const float value = float(byte >> 4) * d + m;
        acc += value * x[base + 16u + j];
    }
    return acc;
}
)METAL"

#endif  // RT_Q4_1_MSL_HPP
