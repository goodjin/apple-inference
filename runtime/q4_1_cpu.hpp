// runtime/q4_1_cpu.hpp —— Q4_1 的 CPU 侧解码辅助（卡 F03-pre.Q4_1.gemm.01）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.1）§1.4（EmbeddingLookup 落点：
// engine 侧从 Shared 缓冲 gather 行、权重解量化在 CPU 做，CPU 解码辅助由本卡
// 顺带交付）与 §5.1（Q4_1 内核缺口）。本卡只交付 gemm_q4_1 的 MSL 内核 +
// 这份 CPU 解码辅助，不碰 engine（engine 是 F04–F07 的事）。
//
// Q4_1 块布局（与 gguf/types/q4_1.py 逐字对应，权威源是 llama.cpp 的
// ggml-quants.c dequantize_row_q4_1）：每块 32 个元素、20 字节——
//   [0:2]  fp16（小端）标度 d；[2:4] fp16（小端）下限 m；[4:20] 16 字节 qs。
// 块内元素 j（0 ≤ j < 32）：
//   j < 16  → 值 = (qs[j] & 0xF)·d + m      （低 nibble = 前半）
//   j ≥ 16  → 值 = (qs[j−16] >> 4)·d + m     （高 nibble = 后半）
//
// 精度口径：fp16 → float32 的转换是精确的（位搬运）；值 = nibble·d + m 在
// float32 下算（两次舍入），与 Python 参考（f64 承载）最多差 1–2 个 float32
// ulp（相对 ~2.4e-7），由测试用冻结容差判定，不逐位比。
#ifndef RT_Q4_1_CPU_HPP
#define RT_Q4_1_CPU_HPP

#include <cstddef>
#include <cstdint>

namespace rt {

// Q4_1 的块几何（每块 32 元素 / 20 字节）。
inline constexpr std::uint32_t kQ4_1BlockElems = 32;
inline constexpr std::uint64_t kQ4_1BlockBytes = 20;

// 一行 n 个 Q4_1 元素占多少字节：ceil(n/32)·20。
std::uint64_t q4_1_row_bytes(std::uint32_t n);

// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确
// （正规数搬指数与尾数、次正规数规格化、Inf/NaN 走 IEEE 保留编码）。
// 与 gemm.cpp 里 MSL 侧的 gemm_f16_to_f32 同一个算法（E06 的先例）。
float q4_1_fp16_to_float(std::uint16_t bits);

// 解一行 Q4_1：data 指向该行的量化字节（行主序，各行紧挨），n 是元素个数
// （必须是 32 的整数倍；否则返回 false，不解任何元素），out 收 n 个 float32。
// data 至少要有 q4_1_row_bytes(n) 字节，不够则返回 false。
bool q4_1_dequantize_row(const std::uint8_t* data, std::size_t bytes, std::uint32_t n, float* out);

}  // namespace rt

#endif  // RT_Q4_1_CPU_HPP
