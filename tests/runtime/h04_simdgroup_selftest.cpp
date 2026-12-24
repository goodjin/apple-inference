// tests/runtime/h04_simdgroup_selftest.cpp —— H04 tensor：Metal simdgroup 矩阵
// 原语内核自测（数值等价 + 边界 + 开关 + mul_mat_id 镜像）。
//
// 权威设计：docs/engine/design/H-engine.md v2 §3.1 对照协议、§2③ H04 行（「与既有
// gemv_q4_k/gemm 路径同输入逐位等价（档 B 口径）」）、§4.1 开关默认 0 = 现路径。
//
// 判据：
//   - 数值：与既有内核（rt::gemm_q4_k / gemv_q4_k / gemm_q8_0 / gemv_q8_0 /
//     mul_mat_id_q4_k）同输入对拍，容差 = 档 B（E06 §4.3：atol = 4u·(nnz+1)·S_A、
//     rtol = 2u、u = 2^-24；S_A 与 nnz 用 double 从「CPU 解码的 W + x」现算，
//     不调用被测内核）。simdgroup 8x8 片块 + 4 路 K 分片改变累加顺序，故
//     **不逐位**；逐位不一致计数如实打印（这是结论的一部分，不是失败）。另与
//     CPU float64 参照对拍（小形状）、并做每 (t) 的 argmax 对拍（必须同下标）。
//   - 边界：rows % 8 != 0（1/3/5/7/9/11/13/15/17/33）、cols（n）% 8 != 0 且
//     非 32/256 倍数（1/7/31/33/63/65/100/255/257）、tokens 边界（1/2/4/5/8/64）；
//     尾部越界行/列必须写也不越界、算也不受尾块垃圾字节影响。
//   - 真形状：Q4_K 专家切片 (n=2048, rows=512) 与 (n=512, rows=2048)，T=1（对标
//     gemv_q4_k）/ 2 / 4 / 8 / 5 / 64（对标 gemm_q4_k）；Q8_0 形状受限项
//     attn.out_proj (n=4096, rows=2048)、attn.proj.k (2048, 512)、
//     ple.inject.gemm_value (2048, 2048)、moe.shexp.down (512, 2048) 与
//     hc.mix.gemm_inject 形状 (8192, 4)。
//   - 非法参数：与既有入口同一组拒收（InvalidArgument、stage=queue、task 正确、
//     不碰 GPU：cache compile/hit 计数不变、拒收路径不写 weightBytesRead）。
//   - 确定性：同参数连跑两次逐位一致；weightBytesRead = rows·stride。
//   - 开关：h04SimdgroupEnabled 只认 "1"；engine::gemm_apply 在开关关时与
//     rt::gemm_q4_k / rt::gemm_q8_0 **逐位相同**（= G10 路径），开时切到
//     simdgroup 内核（与直接调用新入口逐位相同）。
//   - mul_mat_id 镜像：rt::mul_mat_id_q4_k_simdgroup 与 rt::mul_mat_id_q4_k
//     同输入按档 B 对拍（x_used=1 与 x_used=n_used；id 重复/乱序），slot 布局
//     按 argmax 对拍；ids 越界等拒收路径。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "gemm.hpp"
#include "gemm_q4_k_simdgroup.hpp"
#include "gemm_q8_0_simdgroup.hpp"
#include "gemv.hpp"
#include "h04_switch.hpp"
#include "mul_mat_id_q4_k_simdgroup.hpp"
#include "qwen4exp_hc.hpp"
#include "qwen4exp_kernels_moe.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::BufferId;
using rt::BufferPool;
using rt::Device;
using rt::Status;

constexpr const char* kTask = "h04.selftest";
constexpr double kU = 1.0 / 16777216.0;  // 2^-24（MSL 规范 Table 8.1）

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[h04_simdgroup_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[h04_simdgroup_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[h04_simdgroup_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

// 一个用例一份全新运行时（照 E06 自测的 Fixture）。
struct Fixture {
    Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue(kTask);
    }
};

std::string statusText(const Status& s) {
    return "code=" + std::to_string(static_cast<int>(s.code)) + " stage='" + s.stage +
           "' task='" + s.task + "' object=" + std::to_string(s.object) + " msg=" + s.message;
}

// 确定性 PRNG（xorshift64*），跨库稳定。
struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull) {}
    std::uint64_t next() {
        std::uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    std::uint32_t byte() { return static_cast<std::uint32_t>(next() >> 56); }
    // [-1, 1] 的 1/1000 网格 float（避免次正规与极端值；乘积不落次正规）。
    float coord() {
        return static_cast<float>(static_cast<int>(next() % 2001ull) - 1000) / 1000.0f;
    }
};

// fp16 位模式池：0 / 0.1 / 0.5 / 1.0 / -0.5 / 2^-10 / 2^-24（最小次正规）。
// 覆盖零、正规、负数与次正规标度（次正规走与既有内核同式的位运算转换）。
const std::uint16_t kF16Pool[7] = {0x0000, 0x2E66, 0x3800, 0x3C00, 0xB800, 0x1400, 0x0001};

struct Buf {
    BufferId id = 0;
    void* ptr = nullptr;
    rt::Bytes bytes = 0;
};

Buf allocBuf(Fixture& f, std::uint64_t bytes) {
    Buf b;
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const Status st = f.pool.allocate(desc, b.id, b.ptr, outBytes, kTask);
    if (st.code != rt::Status::Code::Ok) {
        std::fprintf(stderr, "allocate %llu bytes failed: %s\n",
                     static_cast<unsigned long long>(bytes), statusText(st).c_str());
        std::exit(4);
    }
    b.bytes = outBytes;
    return b;
}

void freeBuf(Fixture& f, Buf& b) {
    if (b.id != 0) {
        f.pool.release(b.id, kTask);
        b.id = 0;
        b.ptr = nullptr;
    }
}

std::uint64_t q4kStride(std::uint32_t n) {
    return static_cast<std::uint64_t>((n + 255u) / 256u) * 144u;
}
std::uint64_t q8kStride(std::uint32_t n) {
    return static_cast<std::uint64_t>((n + 31u) / 32u) * 34u;
}

// 构造 Q4_K 权重字节（每块：d/dmin 取 fp16 池、scales 12 随机字节、qs 128 随机）。
std::vector<unsigned char> makeQ4K(std::uint32_t n, std::uint32_t rows, std::uint64_t seed) {
    Rng rng(seed);
    const std::uint64_t stride = q4kStride(n);
    const std::uint32_t blocks = (n + 255u) / 256u;
    std::vector<unsigned char> out(static_cast<std::size_t>(rows) * stride);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            unsigned char* blk = out.data() + static_cast<std::size_t>(r) * stride + b * 144u;
            const std::uint16_t d = kF16Pool[rng.next() % 5u];     // 非次正规池（d/dmin）
            const std::uint16_t dmin = kF16Pool[rng.next() % 5u];
            blk[0] = static_cast<unsigned char>(d & 0xFFu);
            blk[1] = static_cast<unsigned char>(d >> 8);
            blk[2] = static_cast<unsigned char>(dmin & 0xFFu);
            blk[3] = static_cast<unsigned char>(dmin >> 8);
            for (int i = 4; i < 16; ++i) blk[i] = static_cast<unsigned char>(rng.byte());
            for (int i = 16; i < 144; ++i) blk[i] = static_cast<unsigned char>(rng.byte());
        }
    }
    return out;
}

// 构造 Q8_0 权重字节（每块：d 取 fp16 池、qs 32 随机有符号字节）。
std::vector<unsigned char> makeQ8_0(std::uint32_t n, std::uint32_t rows, std::uint64_t seed) {
    Rng rng(seed);
    const std::uint64_t stride = q8kStride(n);
    const std::uint32_t blocks = (n + 31u) / 32u;
    std::vector<unsigned char> out(static_cast<std::size_t>(rows) * stride);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            unsigned char* blk = out.data() + static_cast<std::size_t>(r) * stride + b * 34u;
            const std::uint16_t d = kF16Pool[rng.next() % 5u];
            blk[0] = static_cast<unsigned char>(d & 0xFFu);
            blk[1] = static_cast<unsigned char>(d >> 8);
            for (int i = 2; i < 34; ++i) blk[i] = static_cast<unsigned char>(rng.byte());
        }
    }
    return out;
}

std::vector<float> makeX(std::uint32_t n, std::uint32_t tokens, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<float> x(static_cast<std::size_t>(tokens) * n);
    for (auto& v : x) v = rng.coord();
    return x;
}

// fp16 位模式 → float（与 MSL 转换同式的纯位运算，只用于 CPU 参照与 S_A）。
float f16ToF32(std::uint16_t bits) {
    const std::uint32_t sign = (bits >> 15) & 1u;
    const std::uint32_t exponent = (bits >> 10) & 0x1Fu;
    const std::uint32_t mantissa = bits & 0x3FFu;
    std::uint32_t out = 0;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            out = sign << 31;
        } else {
            std::uint32_t m = mantissa;
            int e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            out = (sign << 31) | (static_cast<std::uint32_t>(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exponent == 0x1Fu) {
        out = (sign << 31) | (0xFFu << 23) | (mantissa << 13);
    } else {
        out = (sign << 31) | ((exponent - 15u + 127u) << 23) | (mantissa << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

std::uint32_t q4kScale(const unsigned char* block, std::uint32_t j) {
    if (j < 4u) return static_cast<std::uint32_t>(block[4u + j]) & 0x3Fu;
    return (static_cast<std::uint32_t>(block[8u + j]) & 0x0Fu) |
           ((static_cast<std::uint32_t>(block[j]) >> 6) << 4);
}
std::uint32_t q4kMin(const unsigned char* block, std::uint32_t j) {
    if (j < 4u) return static_cast<std::uint32_t>(block[8u + j]) & 0x3Fu;
    return (static_cast<std::uint32_t>(block[8u + j]) >> 4) |
           ((static_cast<std::uint32_t>(block[4u + j]) >> 6) << 4);
}

// CPU 参照：解码整张 Q4_K 权重到 f32 值 w 与绝对值项 a（A_{r,i} = |d·sc·q| + |dmin·m|），
// 元素序与既有内核逐项同式（d1 = d*sc；m1 = dmin*m；值 = d1*q - m1）。
// 下标 [r*n + i]；i ≥ n 的尾元素为 0。
struct CpuWeights {
    std::vector<float> w;
    std::vector<double> a;  // 每元素两项绝对值之和（double）
};

CpuWeights decodeQ4K(const std::vector<unsigned char>& bytes, std::uint32_t n,
                     std::uint32_t rows) {
    CpuWeights out;
    out.w.assign(static_cast<std::size_t>(rows) * n, 0.0f);
    out.a.assign(static_cast<std::size_t>(rows) * n, 0.0);
    const std::uint64_t stride = q4kStride(n);
    const std::uint32_t blocks = (n + 255u) / 256u;
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            const unsigned char* blk =
                bytes.data() + static_cast<std::size_t>(r) * stride + b * 144u;
            const float d = f16ToF32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
            const float dmin = f16ToF32(static_cast<std::uint16_t>(blk[2] | (blk[3] << 8)));
            for (std::uint32_t g = 0; g < 4u; ++g) {
                const unsigned char* qs = blk + 16u + g * 32u;
                const float d1 = d * static_cast<float>(q4kScale(blk, 2u * g));
                const float m1 = dmin * static_cast<float>(q4kMin(blk, 2u * g));
                const float d2 = d * static_cast<float>(q4kScale(blk, 2u * g + 1u));
                const float m2 = dmin * static_cast<float>(q4kMin(blk, 2u * g + 1u));
                for (std::uint32_t k = 0; k < 32u; ++k) {
                    const std::uint32_t byte = qs[k];
                    const std::uint32_t i0 = b * 256u + g * 64u + k;
                    const std::uint32_t i1 = b * 256u + g * 64u + 32u + k;
                    if (i0 < n) {
                        const std::uint32_t q = byte & 0xFu;
                        out.w[static_cast<std::size_t>(r) * n + i0] = d1 * float(q) - m1;
                        out.a[static_cast<std::size_t>(r) * n + i0] =
                            std::fabs(double(d1) * double(q)) + std::fabs(double(m1));
                    }
                    if (i1 < n) {
                        const std::uint32_t q = byte >> 4;
                        out.w[static_cast<std::size_t>(r) * n + i1] = d2 * float(q) - m2;
                        out.a[static_cast<std::size_t>(r) * n + i1] =
                            std::fabs(double(d2) * double(q)) + std::fabs(double(m2));
                    }
                }
            }
        }
    }
    return out;
}

CpuWeights decodeQ8_0(const std::vector<unsigned char>& bytes, std::uint32_t n,
                      std::uint32_t rows) {
    CpuWeights out;
    out.w.assign(static_cast<std::size_t>(rows) * n, 0.0f);
    out.a.assign(static_cast<std::size_t>(rows) * n, 0.0);
    const std::uint64_t stride = q8kStride(n);
    const std::uint32_t blocks = (n + 31u) / 32u;
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            const unsigned char* blk =
                bytes.data() + static_cast<std::size_t>(r) * stride + b * 34u;
            const float d = f16ToF32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
            for (std::uint32_t j = 0; j < 32u; ++j) {
                const std::uint32_t i = b * 32u + j;
                if (i >= n) break;
                const std::uint32_t raw = blk[2u + j];
                const int q = raw < 128u ? static_cast<int>(raw) : static_cast<int>(raw) - 256;
                const float v = d * float(q);
                out.w[static_cast<std::size_t>(r) * n + i] = v;
                out.a[static_cast<std::size_t>(r) * n + i] = std::fabs(double(v));
            }
        }
    }
    return out;
}

// 档 B 的 S_A 与 nnz：S_{t,r} = Σ_i |x_{t,i}|·A_{r,i}，S_A = max_{t,r} S_{t,r}，
// nnz = max_{t,r} #{i : x_{t,i} ≠ 0 且 W_{r,i} ≠ 0}（w == 0 的项不计）。
struct TierB {
    double sa = 0.0;
    std::uint64_t nnz = 0;
    double atol = 0.0;
    double rtol = 2.0 * kU;
};

TierB computeTierB(const CpuWeights& cw, const std::vector<float>& x, std::uint32_t n,
                   std::uint32_t rows, std::uint32_t tokens) {
    TierB tb;
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const float* xt = x.data() + static_cast<std::size_t>(t) * n;
        for (std::uint32_t r = 0; r < rows; ++r) {
            const float* wr = cw.w.data() + static_cast<std::size_t>(r) * n;
            const double* ar = cw.a.data() + static_cast<std::size_t>(r) * n;
            double s = 0.0;
            std::uint64_t cnt = 0;
            for (std::uint32_t i = 0; i < n; ++i) {
                const double ax = std::fabs(double(xt[i]));
                s += ax * ar[i];
                if (xt[i] != 0.0f && wr[i] != 0.0f) ++cnt;
            }
            if (s > tb.sa) tb.sa = s;
            if (cnt > tb.nnz) tb.nnz = cnt;
        }
    }
    tb.atol = 4.0 * kU * static_cast<double>(tb.nnz + 1) * tb.sa;
    return tb;
}

struct DiffStats {
    bool ok = true;
    std::size_t bitMismatch = 0;
    double maxAbs = 0.0;
    double maxRel = 0.0;
    bool argmaxOk = true;
    std::string failure;
    std::string info;
};

// 对拍 yNew vs yRef（T×rows）：档 B 容差 + argmax（每 t 行内最大值的下标必须一致）。
DiffStats compareTierB(const float* yNew, const float* yRef, std::uint32_t rows,
                       std::uint32_t tokens, const TierB& tb) {
    DiffStats d;
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const float* a = yNew + static_cast<std::size_t>(t) * rows;
        const float* b = yRef + static_cast<std::size_t>(t) * rows;
        std::uint32_t amA = 0, amB = 0;
        for (std::uint32_t r = 0; r < rows; ++r) {
            if (a[r] > a[amA]) amA = r;
            if (b[r] > b[amB]) amB = r;
            const double diff = std::fabs(double(a[r]) - double(b[r]));
            if (diff == 0.0) continue;
            if (std::memcmp(&a[r], &b[r], sizeof(float)) != 0) ++d.bitMismatch;
            const double rel = diff / std::max(std::fabs(double(b[r])), 1e-30);
            const double bound = tb.atol + tb.rtol * std::fabs(double(b[r]));
            if (diff > bound && d.ok) {
                d.ok = false;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "tol exceeded at t=%u r=%u: new=%.9g ref=%.9g diff=%.3g bound=%.3g",
                              t, r, double(a[r]), double(b[r]), diff, bound);
                d.failure = buf;
            }
            if (diff > d.maxAbs) d.maxAbs = diff;
            if (rel > d.maxRel) d.maxRel = rel;
        }
        if (amA != amB) {
            d.argmaxOk = false;
            if (d.ok) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "argmax differs at t=%u: new=%u (%.9g) ref=%u (%.9g)", t, amA,
                              double(a[amA]), amB, double(b[amB]));
                d.failure = buf;
                d.ok = false;
            }
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "max_abs=%.3g max_rel=%.3g atol=%.3g rtol=%.3g bits_diff=%zu/%zu argmax=%s",
                  d.maxAbs, d.maxRel, tb.atol, tb.rtol, d.bitMismatch,
                  static_cast<std::size_t>(rows) * tokens, d.argmaxOk ? "same" : "DIFF");
    d.info = buf;
    return d;
}

// 跑既有内核取参照（全零 + 哨兵初始化 y，确保内核写过每个位置）。
void fillY(Buf& y, float v) {
    auto* p = static_cast<float*>(y.ptr);
    const std::size_t count = static_cast<std::size_t>(y.bytes / sizeof(float));
    for (std::size_t i = 0; i < count; ++i) p[i] = v;
}

// ---- 一次 Q4_K 对拍（既有 gemm_q4_k + 可选 gemv_q4_k + 新内核）----
struct Q4KCase {
    bool ok = true;
    std::string failure;
    std::string info;
};

Q4KCase runQ4KCase(Fixture& f, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                   std::uint64_t seed, bool vsGemv, bool cpuRef) {
    Q4KCase res;
    const std::vector<unsigned char> wbytes = makeQ4K(n, rows, seed);
    const std::vector<float> xhost = makeX(n, tokens, seed + 7);
    Buf w = allocBuf(f, wbytes.size());
    std::memcpy(w.ptr, wbytes.data(), wbytes.size());
    Buf x = allocBuf(f, xhost.size() * sizeof(float));
    std::memcpy(x.ptr, xhost.data(), xhost.size() * sizeof(float));
    const std::size_t ycount = static_cast<std::size_t>(tokens) * rows;
    Buf yRef = allocBuf(f, ycount * sizeof(float));
    Buf yNew = allocBuf(f, ycount * sizeof(float));
    fillY(yRef, 12345.0f);
    fillY(yNew, -12345.0f);

    Status st = rt::gemm_q4_k(f.cache, f.queues, w.id, x.id, yRef.id, n, rows, tokens, nullptr,
                              kTask);
    if (st.code != Status::Code::Ok) {
        res.ok = false;
        res.failure = "gemm_q4_k failed: " + statusText(st);
    }
    std::uint64_t readBytes = 0;
    if (res.ok) {
        st = rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, yNew.id, n, rows, tokens,
                                     &readBytes, kTask);
        if (st.code != Status::Code::Ok) {
            res.ok = false;
            res.failure = "gemm_q4_k_simdgroup failed: " + statusText(st);
        }
    }
    const std::uint64_t wantRead = static_cast<std::uint64_t>(rows) * q4kStride(n);
    if (res.ok && readBytes != wantRead) {
        res.ok = false;
        res.failure = "weightBytesRead=" + std::to_string(readBytes) + " expected " +
                      std::to_string(wantRead);
    }
    TierB tb;
    if (res.ok) {
        const CpuWeights cw = decodeQ4K(wbytes, n, rows);
        tb = computeTierB(cw, xhost, n, rows, tokens);
        const float* a = static_cast<const float*>(yNew.ptr);
        const float* b = static_cast<const float*>(yRef.ptr);
        const DiffStats d = compareTierB(a, b, rows, tokens, tb);
        res.info = d.info;
        if (!d.ok) {
            res.ok = false;
            res.failure = d.failure;
        }
        if (res.ok && vsGemv && tokens == 1u) {
            // T=1 再对拍 gemv_q4_k（既有路径里 mul_mat_id 用的就是它）。
            Buf yGemv = allocBuf(f, ycount * sizeof(float));
            fillY(yGemv, 777.0f);
            const Status gs =
                rt::gemv_q4_k(f.cache, f.queues, w.id, x.id, yGemv.id, n, rows, nullptr, kTask);
            if (gs.code != Status::Code::Ok) {
                res.ok = false;
                res.failure = "gemv_q4_k failed: " + statusText(gs);
            } else {
                const float* g = static_cast<const float*>(yGemv.ptr);
                bool sameAsGemm = true;
                for (std::size_t i = 0; i < ycount; ++i) {
                    if (std::memcmp(&g[i], &b[i], sizeof(float)) != 0) sameAsGemm = false;
                }
                const DiffStats dg = compareTierB(a, g, rows, tokens, tb);
                res.info += std::string(", vs_gemv ") + dg.info +
                            (sameAsGemm ? " (gemm==gemv bitwise)" : " (gemm!=gemv)");
                if (!dg.ok) {
                    res.ok = false;
                    res.failure = dg.failure;
                }
            }
            freeBuf(f, yGemv);
        }
        if (res.ok && cpuRef) {
            // 与 CPU float64 参照对拍（独立参照，不调用被测内核）。
            bool ok = true;
            double maxAbs = 0.0;
            for (std::uint32_t t = 0; t < tokens && ok; ++t) {
                for (std::uint32_t r = 0; r < rows && ok; ++r) {
                    double ref = 0.0;
                    for (std::uint32_t i = 0; i < n; ++i) {
                        ref += double(cw.w[static_cast<std::size_t>(r) * n + i]) *
                               double(xhost[static_cast<std::size_t>(t) * n + i]);
                    }
                    const double val = double(a[static_cast<std::size_t>(t) * rows + r]);
                    const double diff = std::fabs(val - ref);
                    if (diff > maxAbs) maxAbs = diff;
                    const double bound = tb.atol + tb.rtol * std::fabs(ref);
                    if (diff > bound) {
                        ok = false;
                        res.failure = "cpu f64 ref exceeded at t=" + std::to_string(t) +
                                      " r=" + std::to_string(r);
                    }
                }
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), ", cpu_f64 max_abs=%.3g", maxAbs);
            res.info += buf;
            if (!ok) res.ok = false;
        }
    }
    // 确定性：同一新内核连跑第二次必须逐位一致。
    if (res.ok) {
        fillY(yNew, -9999.0f);
        const Status s2 = rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, yNew.id, n, rows,
                                                  tokens, nullptr, kTask);
        if (s2.code != Status::Code::Ok) {
            res.ok = false;
            res.failure = "second run failed: " + statusText(s2);
        } else {
            Buf yAgain = allocBuf(f, ycount * sizeof(float));
            fillY(yAgain, 4321.0f);
            rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, yAgain.id, n, rows, tokens,
                                    nullptr, kTask);
            if (std::memcmp(yNew.ptr, yAgain.ptr, ycount * sizeof(float)) != 0) {
                res.ok = false;
                res.failure = "two runs differ bitwise";
            }
            freeBuf(f, yAgain);
        }
    }
    if (f.pool.stats().inFlightCount != 0 && res.ok) {
        res.ok = false;
        res.failure = "pool in-flight count is not zero after completed batches";
    }
    freeBuf(f, yNew);
    freeBuf(f, yRef);
    freeBuf(f, x);
    freeBuf(f, w);
    return res;
}

// ---- 一次 Q8_0 对拍 ----
Q4KCase runQ8KCase(Fixture& f, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                   std::uint64_t seed, bool vsGemv, bool cpuRef) {
    Q4KCase res;
    const std::vector<unsigned char> wbytes = makeQ8_0(n, rows, seed);
    const std::vector<float> xhost = makeX(n, tokens, seed + 7);
    Buf w = allocBuf(f, wbytes.size());
    std::memcpy(w.ptr, wbytes.data(), wbytes.size());
    Buf x = allocBuf(f, xhost.size() * sizeof(float));
    std::memcpy(x.ptr, xhost.data(), xhost.size() * sizeof(float));
    const std::size_t ycount = static_cast<std::size_t>(tokens) * rows;
    Buf yRef = allocBuf(f, ycount * sizeof(float));
    Buf yNew = allocBuf(f, ycount * sizeof(float));
    fillY(yRef, 12345.0f);
    fillY(yNew, -12345.0f);

    Status st = rt::gemm_q8_0(f.cache, f.queues, w.id, x.id, yRef.id, n, rows, tokens, nullptr,
                              kTask);
    if (st.code != Status::Code::Ok) {
        res.ok = false;
        res.failure = "gemm_q8_0 failed: " + statusText(st);
    }
    std::uint64_t readBytes = 0;
    if (res.ok) {
        st = rt::gemm_q8_0_simdgroup(f.cache, f.queues, w.id, x.id, yNew.id, n, rows, tokens,
                                     &readBytes, kTask);
        if (st.code != Status::Code::Ok) {
            res.ok = false;
            res.failure = "gemm_q8_0_simdgroup failed: " + statusText(st);
        }
    }
    const std::uint64_t wantRead = static_cast<std::uint64_t>(rows) * q8kStride(n);
    if (res.ok && readBytes != wantRead) {
        res.ok = false;
        res.failure = "weightBytesRead=" + std::to_string(readBytes) + " expected " +
                      std::to_string(wantRead);
    }
    if (res.ok) {
        const CpuWeights cw = decodeQ8_0(wbytes, n, rows);
        const TierB tb = computeTierB(cw, xhost, n, rows, tokens);
        const float* a = static_cast<const float*>(yNew.ptr);
        const float* b = static_cast<const float*>(yRef.ptr);
        const DiffStats d = compareTierB(a, b, rows, tokens, tb);
        res.info = d.info;
        if (!d.ok) {
            res.ok = false;
            res.failure = d.failure;
        }
        if (res.ok && vsGemv && tokens == 1u) {
            Buf yGemv = allocBuf(f, ycount * sizeof(float));
            fillY(yGemv, 777.0f);
            const Status gs =
                rt::gemv_q8_0(f.cache, f.queues, w.id, x.id, yGemv.id, n, rows, nullptr, kTask);
            if (gs.code != Status::Code::Ok) {
                res.ok = false;
                res.failure = "gemv_q8_0 failed: " + statusText(gs);
            } else {
                const float* g = static_cast<const float*>(yGemv.ptr);
                const DiffStats dg = compareTierB(a, g, rows, tokens, tb);
                res.info += std::string(", vs_gemv ") + dg.info;
                if (!dg.ok) {
                    res.ok = false;
                    res.failure = dg.failure;
                }
            }
            freeBuf(f, yGemv);
        }
        if (res.ok && cpuRef) {
            bool ok = true;
            double maxAbs = 0.0;
            for (std::uint32_t t = 0; t < tokens && ok; ++t) {
                for (std::uint32_t r = 0; r < rows && ok; ++r) {
                    double ref = 0.0;
                    for (std::uint32_t i = 0; i < n; ++i) {
                        ref += double(cw.w[static_cast<std::size_t>(r) * n + i]) *
                               double(xhost[static_cast<std::size_t>(t) * n + i]);
                    }
                    const double val = double(a[static_cast<std::size_t>(t) * rows + r]);
                    const double diff = std::fabs(val - ref);
                    if (diff > maxAbs) maxAbs = diff;
                    if (diff > tb.atol + tb.rtol * std::fabs(ref)) {
                        ok = false;
                        res.failure = "cpu f64 ref exceeded at t=" + std::to_string(t) +
                                      " r=" + std::to_string(r);
                    }
                }
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), ", cpu_f64 max_abs=%.3g", maxAbs);
            res.info += buf;
            if (!ok) res.ok = false;
        }
    }
    if (f.pool.stats().inFlightCount != 0 && res.ok) {
        res.ok = false;
        res.failure = "pool in-flight count is not zero after completed batches";
    }
    freeBuf(f, yNew);
    freeBuf(f, yRef);
    freeBuf(f, x);
    freeBuf(f, w);
    return res;
}

std::string shapeTag(const char* fmt, std::uint32_t n, std::uint32_t rows,
                     std::uint32_t tokens) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s n=%u r=%u T=%u", fmt, n, rows, tokens);
    return buf;
}

// ---- 用例：Q4_K 残块边界（小形状，全部 CPU f64 对拍）----
void caseQ4KBoundaries() {
    struct S {
        std::uint32_t n, rows, tokens;
    };
    const S shapes[] = {
        {256, 1, 1},   {256, 3, 1},   {256, 7, 1},   {256, 8, 1},   {256, 9, 2},
        {256, 13, 5},  {1, 5, 1},     {7, 8, 2},     {31, 9, 4},    {33, 13, 8},
        {63, 8, 3},    {65, 17, 1},   {100, 15, 5},  {255, 16, 2},  {257, 11, 4},
    };
    bool ok = true;
    std::string fail;
    std::string info;
    for (std::size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]) && ok; ++i) {
        Fixture f;
        const Q4KCase c =
            runQ4KCase(f, shapes[i].n, shapes[i].rows, shapes[i].tokens, 1000 + i, true, true);
        if (!c.ok) {
            ok = false;
            fail = shapeTag("Q4_K", shapes[i].n, shapes[i].rows, shapes[i].tokens) + ": " +
                   c.failure;
        } else if (i == 0 || i == 4 || i == 10) {
            info += shapeTag("Q4_K", shapes[i].n, shapes[i].rows, shapes[i].tokens) + " [" +
                    c.info + "] ";
        }
    }
    report("q4k_boundaries (rows/cols/T%8!=0)", ok, fail, info);
}

// ---- 用例：Q4_K 真形状 T=1（对标 gemv_q4_k 与 gemm_q4_k）----
void caseQ4KT1() {
    struct S {
        std::uint32_t n, rows;
        const char* name;
    };
    const S shapes[] = {{2048, 512, "gate/up_exps slice"}, {512, 2048, "down_exps slice"}};
    bool ok = true;
    std::string fail;
    std::string info;
    for (std::size_t i = 0; i < 2 && ok; ++i) {
        Fixture f;
        const Q4KCase c = runQ4KCase(f, shapes[i].n, shapes[i].rows, 1, 2000 + i, true, true);
        if (!c.ok) {
            ok = false;
            fail = shapeTag(shapes[i].name, shapes[i].n, shapes[i].rows, 1) + ": " + c.failure;
        } else {
            info += shapeTag(shapes[i].name, shapes[i].n, shapes[i].rows, 1) + " [" + c.info +
                    "] ";
        }
    }
    report("q4k_t1_vs_gemv_gemm (0.59MB slices)", ok, fail, info);
}

// ---- 用例：Q4_K 小批量 T=2/4/8 ----
void caseQ4KSmallBatch() {
    struct S {
        std::uint32_t n, rows, tokens;
    };
    const S shapes[] = {{2048, 512, 2}, {2048, 512, 4}, {2048, 512, 8},
                        {512, 2048, 2}, {512, 2048, 4}, {512, 2048, 8}};
    bool ok = true;
    std::string fail;
    std::string info;
    for (std::size_t i = 0; i < 6 && ok; ++i) {
        Fixture f;
        const Q4KCase c =
            runQ4KCase(f, shapes[i].n, shapes[i].rows, shapes[i].tokens, 3000 + i, false, true);
        if (!c.ok) {
            ok = false;
            fail = shapeTag("Q4_K", shapes[i].n, shapes[i].rows, shapes[i].tokens) + ": " +
                   c.failure;
        } else {
            info += shapeTag("Q4_K", shapes[i].n, shapes[i].rows, shapes[i].tokens) + " [" +
                    c.info + "] ";
        }
    }
    report("q4k_small_batch_t2_t4_t8", ok, fail, info);
}

// ---- 用例：Q4_K 预填 T=5/64 ----
void caseQ4KPrefill() {
    struct S {
        std::uint32_t n, rows, tokens;
    };
    const S shapes[] = {{2048, 512, 5}, {2048, 512, 64}, {512, 2048, 5}, {512, 2048, 64}};
    bool ok = true;
    std::string fail;
    std::string info;
    for (std::size_t i = 0; i < 4 && ok; ++i) {
        Fixture f;
        // T=64 只对拍既有内核（CPU 参照留 T=5；S_A/nnz 仍按 CPU 解码现算）。
        const Q4KCase c =
            runQ4KCase(f, shapes[i].n, shapes[i].rows, shapes[i].tokens, 4000 + i, false,
                       shapes[i].tokens == 5);
        if (!c.ok) {
            ok = false;
            fail = shapeTag("Q4_K", shapes[i].n, shapes[i].rows, shapes[i].tokens) + ": " +
                   c.failure;
        } else {
            info += shapeTag("Q4_K", shapes[i].n, shapes[i].rows, shapes[i].tokens) + " [" +
                    c.info + "] ";
        }
    }
    report("q4k_prefill_t5_t64", ok, fail, info);
}

// ---- 用例：Q8_0 残块边界 ----
void caseQ8KBoundaries() {
    struct S {
        std::uint32_t n, rows, tokens;
    };
    const S shapes[] = {
        {33, 5, 1},   {100, 9, 4},  {256, 4, 1},  {32, 1, 2},   {1, 7, 8},
        {65, 13, 5},  {31, 8, 1},  {63, 11, 4},  {257, 8, 2},
    };
    bool ok = true;
    std::string fail;
    std::string info;
    for (std::size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]) && ok; ++i) {
        Fixture f;
        const Q4KCase c =
            runQ8KCase(f, shapes[i].n, shapes[i].rows, shapes[i].tokens, 5000 + i, true, true);
        if (!c.ok) {
            ok = false;
            fail = shapeTag("Q8_0", shapes[i].n, shapes[i].rows, shapes[i].tokens) + ": " +
                   c.failure;
        } else if (i == 0 || i == 2 || i == 4) {
            info += shapeTag("Q8_0", shapes[i].n, shapes[i].rows, shapes[i].tokens) + " [" +
                    c.info + "] ";
        }
    }
    report("q8k_boundaries (rows/cols/T%8!=0)", ok, fail, info);
}

// ---- 用例：Q8_0 形状受限项真形状 T=1 ----
void caseQ8KShapesT1() {
    struct S {
        std::uint32_t n, rows;
        const char* name;
    };
    const S shapes[] = {
        {4096, 2048, "attn.out_proj / ssm.out_proj"},
        {2048, 512, "attn.proj.k/v / moe.shexp.gate/up"},
        {2048, 2048, "ple.inject.gemm_value"},
        {512, 2048, "moe.shexp.down"},
        {8192, 4, "hc.mix.gemm_inject (rows=4)"},
    };
    bool ok = true;
    std::string fail;
    std::string info;
    for (std::size_t i = 0; i < 5 && ok; ++i) {
        Fixture f;
        const Q4KCase c = runQ8KCase(f, shapes[i].n, shapes[i].rows, 1, 6000 + i, true, true);
        if (!c.ok) {
            ok = false;
            fail = shapeTag(shapes[i].name, shapes[i].n, shapes[i].rows, 1) + ": " + c.failure;
        } else {
            info += shapeTag(shapes[i].name, shapes[i].n, shapes[i].rows, 1) + " [" + c.info +
                    "] ";
        }
    }
    report("q8k_shape_limited_t1", ok, fail, info);
}

// ---- 用例：Q8_0 多位置（T=2/4/8/64）----
void caseQ8KBatch() {
    struct S {
        std::uint32_t n, rows, tokens;
    };
    const S shapes[] = {{2048, 512, 2},  {2048, 512, 4},  {2048, 512, 8},
                        {4096, 2048, 8}, {2048, 2048, 64}, {512, 2048, 64}};
    bool ok = true;
    std::string fail;
    std::string info;
    for (std::size_t i = 0; i < 6 && ok; ++i) {
        Fixture f;
        const Q4KCase c =
            runQ8KCase(f, shapes[i].n, shapes[i].rows, shapes[i].tokens, 7000 + i, false,
                       shapes[i].tokens <= 8);
        if (!c.ok) {
            ok = false;
            fail = shapeTag("Q8_0", shapes[i].n, shapes[i].rows, shapes[i].tokens) + ": " +
                   c.failure;
        } else {
            info += shapeTag("Q8_0", shapes[i].n, shapes[i].rows, shapes[i].tokens) + " [" +
                    c.info + "] ";
        }
    }
    report("q8k_batch_t2_t4_t8_t64", ok, fail, info);
}

// ---- 用例：非法参数拒收（不碰 GPU）----
void caseInvalid() {
    Fixture f;
    Buf w = allocBuf(f, 256 * 128 * 144);  // rows=128 n=256
    Buf x = allocBuf(f, 64 * 4 * sizeof(float));
    Buf y = allocBuf(f, 64 * 128 * sizeof(float));
    std::memset(w.ptr, 0, static_cast<std::size_t>(w.bytes));
    std::memset(x.ptr, 0, static_cast<std::size_t>(x.bytes));
    const std::uint64_t c0 = f.cache.compileCount();
    const std::uint64_t h0 = f.cache.hitCount();
    bool ok = true;
    std::string fail;
    auto expectReject = [&](const char* what, const Status& st) {
        if (st.code != Status::Code::InvalidArgument || st.stage != "queue" ||
            st.task != std::string(kTask) || st.object != 0) {
            ok = false;
            fail = std::string(what) + ": " + statusText(st);
        }
    };
    std::uint64_t read = 0xDEADBEEFDEADBEEFull;
    expectReject("q4k n=0", rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, y.id, 0, 128,
                                                    1, &read, kTask));
    expectReject("q4k n>8192", rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, y.id, 8193,
                                                       128, 1, &read, kTask));
    expectReject("q4k rows=0", rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, y.id, 256, 0,
                                                       1, &read, kTask));
    expectReject("q4k rows>1048576",
                 rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, y.id, 256, 1048577u, 1,
                                         &read, kTask));
    expectReject("q4k T=0", rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, y.id, 256, 128,
                                                    0, &read, kTask));
    expectReject("q4k T>2097152",
                 rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, y.id, 256, 128,
                                         2097153u, &read, kTask));
    expectReject("q4k W==x", rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, w.id, y.id, 256,
                                                     128, 1, &read, kTask));
    expectReject("q4k W==y", rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, w.id, 256,
                                                     128, 1, &read, kTask));
    expectReject("q4k x==y", rt::gemm_q4_k_simdgroup(f.cache, f.queues, w.id, x.id, x.id, 256,
                                                     128, 1, &read, kTask));
    expectReject("q8_0 n=0", rt::gemm_q8_0_simdgroup(f.cache, f.queues, w.id, x.id, y.id, 0, 128,
                                                     1, &read, kTask));
    expectReject("q8_0 W==y", rt::gemm_q8_0_simdgroup(f.cache, f.queues, w.id, x.id, w.id, 256,
                                                      128, 1, &read, kTask));
    if (read != 0xDEADBEEFDEADBEEFull && ok) {
        ok = false;
        fail = "weightBytesRead written on rejected path";
    }
    if (ok && (f.cache.compileCount() != c0 || f.cache.hitCount() != h0)) {
        ok = false;
        fail = "rejected path touched the pipeline cache";
    }
    if (ok && f.pool.stats().inFlightCount != 0) {
        ok = false;
        fail = "rejected path left in-flight buffers";
    }
    // mul_mat_id 镜像的拒收路径。
    std::uint32_t idsBad[2] = {0, 5};
    Buf wm = allocBuf(f, 4 * 256 * 144);
    Buf xm = allocBuf(f, 2 * 256 * sizeof(float));
    Buf ym = allocBuf(f, 4 * 2 * sizeof(float));
    expectReject("mulmatid ids null",
                 rt::mul_mat_id_q4_k_simdgroup(f.cache, f.queues, f.pool, wm.id, xm.id, ym.id,
                                               nullptr, 256, 2, 4, 2, 1, 1u, kTask));
    expectReject("mulmatid id out of range",
                 rt::mul_mat_id_q4_k_simdgroup(f.cache, f.queues, f.pool, wm.id, xm.id, ym.id,
                                               idsBad, 256, 2, 4, 2, 1, 1u, kTask));
    expectReject("mulmatid x_used invalid",
                 rt::mul_mat_id_q4_k_simdgroup(f.cache, f.queues, f.pool, wm.id, xm.id, ym.id,
                                               idsBad, 256, 2, 4, 2, 1, 3u, kTask));
    freeBuf(f, ym);
    freeBuf(f, xm);
    freeBuf(f, wm);
    freeBuf(f, y);
    freeBuf(f, x);
    freeBuf(f, w);
    report("invalid_argument_rejected", ok, fail);
}

// ---- 用例：mul_mat_id 镜像对拍（Q4_K）----
void caseMulMatIdMirror() {
    bool ok = true;
    std::string fail;
    std::string info;
    for (int variant = 0; variant < 2 && ok; ++variant) {
        const std::uint32_t in_dim = 256;
        const std::uint32_t out_dim = variant == 0 ? 13 : 16;  // 边界 rows%8!=0 与 %8==0
        const std::uint32_t n_expert = 4;
        const std::uint32_t n_used = 3;
        const std::uint32_t n_tokens = 2;
        const std::uint32_t x_used = variant == 0 ? 1u : n_used;
        Fixture f;
        const std::vector<unsigned char> wbytes =
            makeQ4K(in_dim, out_dim * n_expert, 8000 + variant);
        const std::vector<float> xhost = makeX(in_dim, n_tokens * x_used, 8100 + variant);
        // ids：乱序 + 重复（同层专家可被多次选中）。
        const std::uint32_t ids[6] = {3, 0, 2, 0, 3, 1};
        Buf w = allocBuf(f, wbytes.size());
        std::memcpy(w.ptr, wbytes.data(), wbytes.size());
        Buf x = allocBuf(f, xhost.size() * sizeof(float));
        std::memcpy(x.ptr, xhost.data(), xhost.size() * sizeof(float));
        const std::size_t ycount = static_cast<std::size_t>(n_tokens) * n_used * out_dim;
        Buf yRef = allocBuf(f, ycount * sizeof(float));
        Buf yNew = allocBuf(f, ycount * sizeof(float));
        fillY(yRef, 12345.0f);
        fillY(yNew, -12345.0f);
        Status st = rt::mul_mat_id_q4_k(f.cache, f.queues, f.pool, w.id, x.id, yRef.id, ids,
                                        in_dim, out_dim, n_expert, n_used, n_tokens, x_used,
                                        kTask);
        if (st.code != Status::Code::Ok) {
            ok = false;
            fail = "existing mul_mat_id failed: " + statusText(st);
            break;
        }
        st = rt::mul_mat_id_q4_k_simdgroup(f.cache, f.queues, f.pool, w.id, x.id, yNew.id, ids,
                                           in_dim, out_dim, n_expert, n_used, n_tokens, x_used,
                                           kTask);
        if (st.code != Status::Code::Ok) {
            ok = false;
            fail = "simdgroup mul_mat_id failed: " + statusText(st);
            break;
        }
        // 参照按「每 (t, k) 槽位」的 tier B：用 CPU 解码整张 W 与对应 x 行现算 S_A。
        const CpuWeights cw = decodeQ4K(wbytes, in_dim, out_dim * n_expert);
        // 逐槽位比较：每槽位输出 out_dim 个值；用该槽位的 x 行与专家切片。
        bool slotOk = true;
        double maxAbs = 0.0;
        std::size_t bitMismatch = 0;
        for (std::uint32_t t = 0; t < n_tokens && slotOk; ++t) {
            for (std::uint32_t k = 0; k < n_used && slotOk; ++k) {
                const std::uint32_t id = ids[t * n_used + k];
                const std::uint32_t xr = t * x_used + (x_used == 1u ? 0u : k);
                // 该槽位的 S_A/nnz：只算该专家切片的行（out_dim 行 × in_dim 列）。
                TierB tb;
                for (std::uint32_t r = 0; r < out_dim; ++r) {
                    double s = 0.0;
                    std::uint64_t cnt = 0;
                    const std::size_t base = static_cast<std::size_t>(id) * out_dim + r;
                    for (std::uint32_t i = 0; i < in_dim; ++i) {
                        const double ax = std::fabs(double(xhost[static_cast<std::size_t>(xr) * in_dim + i]));
                        s += ax * cw.a[base * in_dim + i];
                        if (xhost[static_cast<std::size_t>(xr) * in_dim + i] != 0.0f &&
                            cw.w[base * in_dim + i] != 0.0f) {
                            ++cnt;
                        }
                    }
                    if (s > tb.sa) tb.sa = s;
                    if (cnt > tb.nnz) tb.nnz = cnt;
                }
                tb.atol = 4.0 * kU * static_cast<double>(tb.nnz + 1) * tb.sa;
                tb.rtol = 2.0 * kU;
                const float* aNew =
                    static_cast<const float*>(yNew.ptr) + (t * n_used + k) * out_dim;
                const float* aRef =
                    static_cast<const float*>(yRef.ptr) + (t * n_used + k) * out_dim;
                for (std::uint32_t r = 0; r < out_dim; ++r) {
                    const double diff = std::fabs(double(aNew[r]) - double(aRef[r]));
                    if (diff == 0.0) continue;
                    if (std::memcmp(&aNew[r], &aRef[r], sizeof(float)) != 0) ++bitMismatch;
                    if (diff > tb.atol + tb.rtol * std::fabs(double(aRef[r]))) {
                        slotOk = false;
                        char buf[256];
                        std::snprintf(buf, sizeof(buf),
                                      "slot(t=%u,k=%u) r=%u: new=%.9g ref=%.9g diff=%.3g "
                                      "bound=%.3g id_used=%u",
                                      t, k, r, double(aNew[r]), double(aRef[r]), diff,
                                      tb.atol + tb.rtol * std::fabs(double(aRef[r])), id);
                        fail = buf;
                        break;
                    }
                    if (diff > maxAbs) maxAbs = diff;
                }
                // argmax（槽位内）对拍。
                if (slotOk) {
                    std::uint32_t amNew = 0, amRef = 0;
                    for (std::uint32_t r = 0; r < out_dim; ++r) {
                        if (aNew[r] > aNew[amNew]) amNew = r;
                        if (aRef[r] > aRef[amRef]) amRef = r;
                    }
                    if (amNew != amRef) {
                        slotOk = false;
                        fail = "slot argmax differs";
                    }
                }
            }
        }
        if (!slotOk) ok = false;
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "variant x_used=%u out_dim=%u: max_abs=%.3g bits_diff=%zu/%zu",
                      x_used, out_dim, maxAbs, bitMismatch, ycount);
        info += buf;
        if (f.pool.stats().inFlightCount != 0 && ok) {
            ok = false;
            fail = "pool in-flight count not zero";
        }
        freeBuf(f, yNew);
        freeBuf(f, yRef);
        freeBuf(f, x);
        freeBuf(f, w);
    }
    report("mul_mat_id_simdgroup_mirror", ok, fail, info);
}

// ---- 用例：开关语义 + engine::gemm_apply 分派 ----
void caseSwitchDispatch() {
    bool ok = true;
    std::string fail;
    std::string info;
    // 1) env 解析：只认 "1"。
    unsetenv("QWEN4EXP_H04_SIMDGROUP");
    if (rt::h04SimdgroupEnabled()) {
        ok = false;
        fail = "unset env should be disabled";
    }
    setenv("QWEN4EXP_H04_SIMDGROUP", "0", 1);
    if (rt::h04SimdgroupEnabled() && ok) {
        ok = false;
        fail = "env=0 should be disabled";
    }
    setenv("QWEN4EXP_H04_SIMDGROUP", "11", 1);
    if (rt::h04SimdgroupEnabled() && ok) {
        ok = false;
        fail = "env=11 should be disabled";
    }
    setenv("QWEN4EXP_H04_SIMDGROUP", "1", 1);
    if (!rt::h04SimdgroupEnabled() && ok) {
        ok = false;
        fail = "env=1 should be enabled";
    }

    // 2) engine::gemm_apply：关 = 既有入口逐位；开 = 新入口逐位。
    const std::uint32_t n = 512;
    const std::uint32_t rows = 13;
    const std::uint32_t tokens = 2;
    {
        Fixture f;
        const std::vector<unsigned char> q4 = makeQ4K(n, rows, 9100);
        const std::vector<unsigned char> q8 = makeQ8_0(n, rows, 9200);
        const std::vector<float> xh = makeX(n, tokens, 9300);
        Buf w4 = allocBuf(f, q4.size());
        std::memcpy(w4.ptr, q4.data(), q4.size());
        Buf w8 = allocBuf(f, q8.size());
        std::memcpy(w8.ptr, q8.data(), q8.size());
        Buf xb = allocBuf(f, xh.size() * sizeof(float));
        std::memcpy(xb.ptr, xh.data(), xh.size() * sizeof(float));
        const std::size_t ycount = static_cast<std::size_t>(tokens) * rows;
        Buf yBase = allocBuf(f, ycount * sizeof(float));
        Buf yApply = allocBuf(f, ycount * sizeof(float));
        Buf ySimd = allocBuf(f, ycount * sizeof(float));

        // Q4_K：关
        unsetenv("QWEN4EXP_H04_SIMDGROUP");
        fillY(yBase, 111.0f);
        fillY(yApply, 222.0f);
        if (rt::gemm_q4_k(f.cache, f.queues, w4.id, xb.id, yBase.id, n, rows, tokens, nullptr,
                          kTask)
                .code != Status::Code::Ok) {
            ok = false;
            fail = "gemm_q4_k failed";
        }
        if (ok) {
            const engine::Qwen4expStatus es = engine::gemm_apply(
                engine::WeightDtype::Q4_K, f.cache, f.queues, w4.id, xb.id, yApply.id, n, rows,
                tokens, kTask);
            if (!es.ok()) {
                ok = false;
                fail = "gemm_apply(Q4_K, off) failed: " + es.message;
            } else if (std::memcmp(yBase.ptr, yApply.ptr, ycount * sizeof(float)) != 0) {
                ok = false;
                fail = "gemm_apply(Q4_K, off) differs bitwise from gemm_q4_k (switch off must "
                       "equal G10 path)";
            }
        }
        // Q4_K：开
        if (ok) {
            setenv("QWEN4EXP_H04_SIMDGROUP", "1", 1);
            fillY(yApply, 333.0f);
            fillY(ySimd, 444.0f);
            const engine::Qwen4expStatus es = engine::gemm_apply(
                engine::WeightDtype::Q4_K, f.cache, f.queues, w4.id, xb.id, yApply.id, n, rows,
                tokens, kTask);
            const Status ss = rt::gemm_q4_k_simdgroup(f.cache, f.queues, w4.id, xb.id, ySimd.id,
                                                      n, rows, tokens, nullptr, kTask);
            if (!es.ok() || ss.code != Status::Code::Ok) {
                ok = false;
                fail = "gemm_apply(Q4_K, on) or direct simdgroup call failed";
            } else if (std::memcmp(yApply.ptr, ySimd.ptr, ycount * sizeof(float)) != 0) {
                ok = false;
                fail = "gemm_apply(Q4_K, on) does not equal direct gemm_q4_k_simdgroup call";
            }
        }
        // Q8_0：关
        if (ok) {
            unsetenv("QWEN4EXP_H04_SIMDGROUP");
            fillY(yBase, 111.0f);
            fillY(yApply, 222.0f);
            if (rt::gemm_q8_0(f.cache, f.queues, w8.id, xb.id, yBase.id, n, rows, tokens, nullptr,
                              kTask)
                    .code != Status::Code::Ok) {
                ok = false;
                fail = "gemm_q8_0 failed";
            } else {
                const engine::Qwen4expStatus es = engine::gemm_apply(
                    engine::WeightDtype::Q8_0, f.cache, f.queues, w8.id, xb.id, yApply.id, n,
                    rows, tokens, kTask);
                if (!es.ok()) {
                    ok = false;
                    fail = "gemm_apply(Q8_0, off) failed: " + es.message;
                } else if (std::memcmp(yBase.ptr, yApply.ptr, ycount * sizeof(float)) != 0) {
                    ok = false;
                    fail = "gemm_apply(Q8_0, off) differs bitwise from gemm_q8_0";
                }
            }
        }
        if (ok) setenv("QWEN4EXP_H04_SIMDGROUP", "1", 1);
        freeBuf(f, ySimd);
        freeBuf(f, yApply);
        freeBuf(f, yBase);
        freeBuf(f, xb);
        freeBuf(f, w8);
        freeBuf(f, w4);
    }
    unsetenv("QWEN4EXP_H04_SIMDGROUP");
    info = "env off=existing entry bitwise; env on=simdgroup entry; env parse strict '1'";
    report("switch_dispatch_engine_gemm_apply", ok, fail, info);
}

}  // namespace

int main() {
    {
        rt::Device probe;
        std::printf("[h04_simdgroup_selftest] device=%s\n", probe.deviceName().c_str());
    }
    caseQ4KBoundaries();
    caseQ4KT1();
    caseQ4KSmallBatch();
    caseQ4KPrefill();
    caseQ8KBoundaries();
    caseQ8KShapesT1();
    caseQ8KBatch();
    caseInvalid();
    caseMulMatIdMirror();
    caseSwitchDispatch();
    std::printf("[h04_simdgroup_selftest] summary ran=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return 5;
    return g_failures == 0 ? 0 : 4;
}
