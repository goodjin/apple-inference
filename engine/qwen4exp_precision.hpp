// engine/qwen4exp_precision.hpp —— K03：分层精度 / KV 量化实验开关（默认全关 = main 零变化）。
//
// 卡：docs/engine/tasks/K.md K03（role=P 性能）「在授权范围内仅对副本试分层精度、KV 量化，
// 分别测质量；未批准降质则仅列实验，不修改默认路径」。本模块只给实验用开关与 f16 舍入
// 原语，不改任何默认路径：所有开关只认恰好字符串 "1"，未设 / "0" / 其他值一律关。
//
// 四个实验开关（互相独立，可单开也可并开；每个实验一次只改一个精度点）：
//   QWEN4EXP_K03_KV_F16=1   ATTN 层 KV 行按 f16 存储语义舍入（写后即舍入，后续读取看到
//                           float(half(x))；批内当前 token 仍读输入 f32 k/v，与现内核
//                           数据流一致）
//   QWEN4EXP_K03_IDX_F16=1  indexer raw k cache 按 f16 存储语义舍入（写入时舍入）
//   QWEN4EXP_K03_SSM_F16=1  SSM state 按 f16 存储语义舍入（每 token 递推写后舍入，下一步
//                           读到 float(half(state))）
//   QWEN4EXP_K03_HC_F16=1   HC 残差流（res_hc，4 流 × n_embd）按 f16 存储语义舍入（embed
//                           写出、attn 侧 combine、PLE 注入、ffn 侧 combine 后各舍入一次）
//
// 「按 f16 存储语义舍入」的数值口径：把 f32 状态缓冲里刚写出的值按 IEEE binary16
// round-to-nearest-even 舍入、再无损提升回 f32 写回原处。对同一 f32 算术内核而言，这与
// 「状态缓冲真存 f16、内核读取时提升为 f32」逐位等价（读放大/写缩小的数值侧口径），
// 但不改变缓冲的实际分配字节数（f16 真实存储与带宽收益需要改 MSL 内核——本卡不写新内核，
// 写死边界：内存账为落地字节账，性能只实测舍入模拟本身的开销）。NaN 规整为 quiet NaN，
// 溢出（|x| ≥ 65520）规整为 ±Inf，次正常按 2^-24 粒度最近偶数舍入。
//
// 只对非分页会话（默认路径）生效：open_qwen4exp_session 在 paged 会话 + 任一实验开关开时
// 以 InvalidArgument 拒收；实验测量走默认路径（投机 / nextn / 分页 / tune 全关）。
#ifndef ENGINE_QWEN4EXP_PRECISION_HPP
#define ENGINE_QWEN4EXP_PRECISION_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace engine {
namespace k03 {

inline bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

struct PrecisionSwitches {
    bool kv_f16 = false;   // QWEN4EXP_K03_KV_F16
    bool idx_f16 = false;  // QWEN4EXP_K03_IDX_F16
    bool ssm_f16 = false;  // QWEN4EXP_K03_SSM_F16
    bool hc_f16 = false;   // QWEN4EXP_K03_HC_F16

    bool any() const { return kv_f16 || idx_f16 || ssm_f16 || hc_f16; }
};

// 每次调用现读环境（与 H03/I07 的开关口径一致：进程启动前设定；测试可切换）。
inline PrecisionSwitches precision_switches() {
    PrecisionSwitches p;
    p.kv_f16 = env_on("QWEN4EXP_K03_KV_F16");
    p.idx_f16 = env_on("QWEN4EXP_K03_IDX_F16");
    p.ssm_f16 = env_on("QWEN4EXP_K03_SSM_F16");
    p.hc_f16 = env_on("QWEN4EXP_K03_HC_F16");
    return p;
}

// f32 位型 → 按 IEEE binary16（round-to-nearest-even）舍入后再提升回 f32 的位型。
inline std::uint32_t round_f16_bits(std::uint32_t u) {
    const std::uint32_t sign = u & 0x80000000u;
    const std::uint32_t abs = u & 0x7fffffffu;
    if (abs > 0x7f800000u) {  // NaN → quiet NaN（符号保留）
        return sign | 0x7fc00000u;
    }
    if (abs >= 0x38800000u) {  // |x| ≥ 2^-14：正常 / 溢出区
        // 丢掉低 13 位尾数：最近偶数舍入 = 加 0x0FFF + 保留位最低位，再截断
        std::uint32_t t = abs + 0x0fffu + ((abs >> 13) & 1u);
        if ((t & 0x7f800000u) >= 0x47800000u) return sign | 0x7f800000u;  // 溢出 → ±Inf
        return sign | (t & 0xffffe000u);
    }
    if (abs == 0) return sign;  // ±0
    // 次正常区（|x| < 2^-14）：f16 次正常粒度 = 2^-24。full 含隐含位，右移到 2^-24 单位。
    const std::uint32_t exp = abs >> 23;                      // < 113
    const std::uint32_t full = (abs & 0x7fffffu) | 0x800000u;  // 24 位有效数
    const std::uint32_t s = 126u - exp;                        // 右移位数（≥ 14）
    if (s >= 32u) return sign;  // 远小于半个 2^-24 单位 → 舍入到 ±0（移位量防 UB）
    std::uint32_t q = full >> s;
    const std::uint32_t rem = full & ((1u << s) - 1u);
    const std::uint32_t half = 1u << (s - 1u);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    // q ∈ [0, 1024]：值 = q × 2^-24（1024 × 2^-24 = 2^-14，精确）
    const float r = static_cast<float>(q) * 5.9604644775390625e-08f;
    std::uint32_t rb = 0;
    std::memcpy(&rb, &r, sizeof(rb));
    return sign | rb;
}

inline float round_f16(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const std::uint32_t r = round_f16_bits(u);
    float out = 0.0f;
    std::memcpy(&out, &r, sizeof(out));
    return out;
}

// 就地按 f16 存储语义舍入 n 个 f32（p == nullptr 或 n == 0 时 no-op）。
inline void round_f16_inplace(float* p, std::size_t n) {
    if (p == nullptr) return;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t u = 0;
        std::memcpy(&u, p + i, sizeof(u));
        const std::uint32_t r = round_f16_bits(u);
        std::memcpy(p + i, &r, sizeof(r));
    }
}

}  // namespace k03
}  // namespace engine

#endif  // ENGINE_QWEN4EXP_PRECISION_HPP
