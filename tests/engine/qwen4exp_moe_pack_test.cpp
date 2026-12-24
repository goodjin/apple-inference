// tests/engine/qwen4exp_moe_pack_test.cpp —— H02 pack 自测（qwen4exp_moe_pack_selftest）。
//
// 卡：docs/engine/tasks/H.md H02；设计：docs/engine/design/H-engine.md v2
// §2① H02 行、§3.1 对照协议（256 专家偏移扫描、开关关=逐位同 G10、开关两态
// 对照）、§6.1 写锁（E05 纯追加 gemv_q4_k_offset，既有 gemv_q4_k 一行不动）。
//
// 用例（SKIP 不计入通过，逐条打印）：
//  1. gemv_offset_arguments        gemv_q4_k_offset 提交前拒收：n/rows 越界、别名、
//                                  weightOffset 非 144 块对齐、offset+slice 溢出
//                                  → InvalidArgument(stage=queue)，拒收不写
//                                  weightBytesRead；成功路径 weightBytesRead=rows·stride。
//  2. gemv_offset_decode_bitexact  任意 Q4_K 量化参数（d/dmin 有限 fp16、sc/m/qs
//                                  任意字节）：同一专家切片上 gemv_q4_k_offset 与
//                                  「拷切片 + gemv_q4_k」逐位相同；各专家输出互异。
//  3. gemv_offset_scan_256_experts **256 专家偏移扫描**（真维度 in=512 / out=2048，
//                                  sliceBytes = 2048×288 = 589824，整块 256 专家 =
//                                  150,994,944 字节）：id 0..255 逐个跑
//                                  gemv_q4_k_offset(id×589824)，输出与 CPU 逐专家
//                                  精确参考逐位一致（整数权重 + 整数 x → 无舍入）；
//                                  含边界 0/1/254/255；另在这四个边界 id 上与
//                                  「拷切片 + gemv_q4_k」逐位相同。
//  4. mul_mat_id_two_states_bitwise 合成 256 专家张量（in=512/out=8，slice=2304）：
//                                  ids 覆盖 0/1/254/255、重复 id、非排序；T=4、
//                                  n_used=8，x_used=1 与 x_used=n_used 两种；
//                                  QWEN4EXP_H02_PACK 未设 / =0 / =1 三态输出逐位相同，
//                                  且都等于 CPU 精确参考（开关关=G10 路径逐位）。
//  5. mul_mat_id_real_model_small  真模型小用例（G10 模型/spec 缺失即 SKIP）：
//                                  blk.0.ffn_gate_exps.weight 实权重上
//                                  gemv_q4_k_offset vs copy+gemv_q4_k 逐位相同（id
//                                  0/1/42/128/254/255）；mul_mat_id 两态逐位相同。
//
// 退出码（src/exit_codes.h，不改）：0=全过（可含 SKIP）、4=有失败、5=无用例运行。
#include "gemv.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "qwen4exp_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_moe_pack_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_moe_pack_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_moe_pack_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
    std::fflush(stdout);
}

std::uint32_t bitsOf(float v) {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

std::string hex32(std::uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return buf;
}

// 环境开关（测试内切两态）。
struct EnvGuard {
    bool had = false;
    std::string old;
    EnvGuard() {
        const char* v = std::getenv("QWEN4EXP_H02_PACK");
        if (v != nullptr) {
            had = true;
            old = v;
        }
    }
    ~EnvGuard() {
        if (had) {
            setenv("QWEN4EXP_H02_PACK", old.c_str(), 1);
        } else {
            unsetenv("QWEN4EXP_H02_PACK");
        }
    }
};

void setPack(const char* value) {
    if (value == nullptr) {
        unsetenv("QWEN4EXP_H02_PACK");
    } else {
        setenv("QWEN4EXP_H02_PACK", value, 1);
    }
}

// ---- GPU 夹具（照 tests/engine/qwen4exp_moe_test.cpp 的 GpuFixture）----
struct GpuFixture {
    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    GpuFixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue("h02.pack.selftest");
    }
};

bool allocRaw(rt::BufferPool& pool, rt::Bytes bytes, rt::BufferId& id, void*& host,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, host, outBytes, "h02.pack.selftest");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
        return false;
    }
    return true;
}

bool allocBytesCopy(rt::BufferPool& pool, const std::vector<std::uint8_t>& data, rt::BufferId& id,
                    void*& host, std::string& err) {
    if (!allocRaw(pool, static_cast<rt::Bytes>(data.size()), id, host, err)) return false;
    std::memcpy(host, data.data(), data.size());
    return true;
}

bool allocFloatsCopy(rt::BufferPool& pool, const std::vector<float>& data, rt::BufferId& id,
                     float*& host, std::string& err) {
    void* ptr = nullptr;
    if (!allocRaw(pool, static_cast<rt::Bytes>(data.size() * sizeof(float)), id, ptr, err)) {
        return false;
    }
    if (!data.empty()) std::memcpy(ptr, data.data(), data.size() * sizeof(float));
    host = static_cast<float*>(ptr);
    return true;
}

void releaseIds(rt::BufferPool& pool, std::initializer_list<rt::BufferId> ids) {
    for (rt::BufferId id : ids) {
        if (id != 0) pool.release(id, "h02.pack.selftest");
    }
}

// ---- Q4_K 权重构造 ----

std::uint32_t q4kRowStride(std::uint32_t inDim) { return ((inDim + 255u) / 256u) * 144u; }
std::uint32_t q4kSliceBytes(std::uint32_t inDim, std::uint32_t outDim) {
    return outDim * q4kRowStride(inDim);
}

// 精确整数权重 q(e, r, i) ∈ [0, 15]；块取 d=1.0（fp16 0x3C00）、dmin=0、
// sc[0..7]=1、m[0..7]=0 → 反量化值 = q（无舍入）。in_dim 必须是 256 的倍数。
inline std::uint32_t exactQ(std::uint32_t e, std::uint32_t r, std::uint32_t i) {
    return (e * 37u + r * 13u + i * 7u + ((r ^ e) % 5u)) & 15u;
}

std::vector<std::uint8_t> makeExact3D(std::uint32_t inDim, std::uint32_t outDim,
                                      std::uint32_t nExpert) {
    const std::uint32_t stride = q4kRowStride(inDim);
    const std::uint32_t blocks = (inDim + 255u) / 256u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(nExpert) * outDim * stride, 0u);
    for (std::uint32_t e = 0; e < nExpert; ++e) {
        for (std::uint32_t r = 0; r < outDim; ++r) {
            std::uint8_t* row = buf.data() + (static_cast<std::size_t>(e) * outDim + r) * stride;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                std::uint8_t* blk = row + static_cast<std::size_t>(b) * 144u;
                blk[0] = 0x00;
                blk[1] = 0x3C;  // d = 1.0
                blk[2] = 0x00;
                blk[3] = 0x00;  // dmin = 0
                for (std::uint32_t j = 0; j < 4u; ++j) {
                    blk[4u + j] = 1u;   // sc[0..3] = 1（且 m[4..7] 高位 0）
                    blk[12u + j] = 1u;  // sc[4..7] 低 4 位 = 1
                }
                for (std::uint32_t g = 0; g < 4u; ++g) {
                    for (std::uint32_t j = 0; j < 32u; ++j) {
                        const std::uint32_t i1 = b * 256u + g * 64u + j;
                        const std::uint32_t i2 = i1 + 32u;
                        blk[16u + g * 32u + j] = static_cast<std::uint8_t>(
                            exactQ(e, r, i1) | (exactQ(e, r, i2) << 4));
                    }
                }
            }
        }
    }
    return buf;
}

// 任意 Q4_K 量化参数（d/dmin 取有限 fp16、scales/min 与 qs 随机字节）。
std::uint32_t lcgNext(std::uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

std::vector<std::uint8_t> makeRandom3D(std::uint32_t inDim, std::uint32_t outDim,
                                       std::uint32_t nExpert, std::uint32_t seed) {
    static const std::uint16_t kFiniteF16[] = {0x0000, 0x3400, 0x3800, 0x3C00, 0x3E00, 0x4000,
                                               0x4200, 0xB400, 0xB800, 0xBC00};
    const std::uint32_t stride = q4kRowStride(inDim);
    const std::uint32_t blocks = (inDim + 255u) / 256u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(nExpert) * outDim * stride, 0u);
    std::uint32_t s = seed;
    const std::size_t nBlocks =
        static_cast<std::size_t>(nExpert) * outDim * blocks;
    for (std::size_t bi = 0; bi < nBlocks; ++bi) {
        std::uint8_t* blk = buf.data() + bi * 144u;
        const std::uint16_t d = kFiniteF16[lcgNext(s) % (sizeof(kFiniteF16) / sizeof(kFiniteF16[0]))];
        const std::uint16_t dmin =
            kFiniteF16[lcgNext(s) % (sizeof(kFiniteF16) / sizeof(kFiniteF16[0]))];
        blk[0] = static_cast<std::uint8_t>(d & 0xFFu);
        blk[1] = static_cast<std::uint8_t>(d >> 8);
        blk[2] = static_cast<std::uint8_t>(dmin & 0xFFu);
        blk[3] = static_cast<std::uint8_t>(dmin >> 8);
        for (std::uint32_t j = 4u; j < 144u; ++j) {
            blk[j] = static_cast<std::uint8_t>(lcgNext(s) >> 24);
        }
    }
    return buf;
}

// x 整数向量 ∈ [−3, 3]（与整数权重相乘和 ≤ 512×45 = 23040 < 2^24，f32 精确）。
std::vector<float> makeIntX(std::uint32_t rowIdx, std::uint32_t inDim) {
    std::vector<float> x(inDim);
    for (std::uint32_t i = 0; i < inDim; ++i) {
        x[i] = static_cast<float>(static_cast<int>((i * 29u + rowIdx * 23u + 11u) % 7u) - 3);
    }
    return x;
}

// 精确参考：Σ_i q(e, r, i)·x[i]（整数，f32 无舍入）。
float exactDot(std::uint32_t e, std::uint32_t r, std::uint32_t inDim, const float* x) {
    std::int64_t sum = 0;
    for (std::uint32_t i = 0; i < inDim; ++i) {
        sum += static_cast<std::int64_t>(exactQ(e, r, i)) * static_cast<std::int64_t>(x[i]);
    }
    return static_cast<float>(sum);
}

// ---- 用例 1：提交前拒收 ----
void test_gemv_offset_arguments() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    const std::uint32_t inDim = 256, rows = 2;
    std::vector<std::uint8_t> w(static_cast<std::size_t>(3u) * q4kSliceBytes(inDim, rows), 0u);
    std::vector<float> x = makeIntX(0, inDim);
    rt::BufferId wId = 0, xId = 0, yId = 0;
    void* hw = nullptr;
    float* hx = nullptr;
    void* hy = nullptr;
    if (!allocBytesCopy(fx.pool, w, wId, hw, why) ||
        !allocFloatsCopy(fx.pool, x, xId, hx, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(rows * sizeof(float)), yId, hy, why)) {
        releaseIds(fx.pool, {wId, xId, yId});
        report("gemv_offset_arguments", false, why);
        return;
    }
    struct BadCase {
        const char* name;
        std::uint32_t n;
        std::uint32_t r;
        std::uint64_t off;
        rt::BufferId w;
        rt::BufferId xb;
        rt::BufferId yb;
    };
    const std::uint64_t overflowOff = (0xFFFFFFFFFFFFFFFFull / 144ull) * 144ull;
    const BadCase cases[] = {
        {"n=0", 0, rows, 0, wId, xId, yId},
        {"n=8193", 8193, rows, 0, wId, xId, yId},
        {"rows=0", inDim, 0, 0, wId, xId, yId},
        {"rows=1048577", inDim, 1048577u, 0, wId, xId, yId},
        {"alias W==x", inDim, rows, 0, wId, xId, yId},
        {"alias W==y", inDim, rows, 0, wId, xId, yId},
        {"alias x==y", inDim, rows, 0, wId, xId, yId},
        {"offset not block aligned", inDim, rows, 100, wId, xId, yId},
        {"offset+slice overflow", inDim, rows, overflowOff, wId, xId, yId},
    };
    for (const BadCase& c : cases) {
        rt::BufferId bw = c.w, bx = c.xb, by = c.yb;
        if (std::string(c.name) == "alias W==x") bx = wId;
        if (std::string(c.name) == "alias W==y") by = wId;
        if (std::string(c.name) == "alias x==y") by = xId;
        std::uint64_t wbr = 0xDEADBEEFull;  // sentinel：拒收不得写
        const rt::Status st = rt::gemv_q4_k_offset(fx.cache, fx.queues, bw, bx, by, c.n, c.r, c.off,
                                                   &wbr, "h02.pack.selftest");
        if (st.code != rt::Status::Code::InvalidArgument || st.stage != "queue") {
            ok = false;
            why = std::string(c.name) + "：期望 InvalidArgument(stage=queue)，实际 code=" +
                  std::to_string(static_cast<int>(st.code)) + " stage=" + st.stage +
                  " msg=" + st.message;
            break;
        }
        if (wbr != 0xDEADBEEFull) {
            ok = false;
            why = std::string(c.name) + "：拒收路径写了 weightBytesRead";
            break;
        }
    }
    // 成功路径：offset = 2×sliceBytes；weightBytesRead = rows·stride。
    if (ok) {
        std::uint64_t wbr = 0;
        const std::uint64_t off = 2ull * q4kSliceBytes(inDim, rows);
        const rt::Status st = rt::gemv_q4_k_offset(fx.cache, fx.queues, wId, xId, yId, inDim, rows,
                                                   off, &wbr, "h02.pack.selftest");
        if (st.code != rt::Status::Code::Ok) {
            ok = false;
            why = "成功路径状态非 OK：" + st.message;
        } else if (wbr != static_cast<std::uint64_t>(rows) * q4kRowStride(inDim)) {
            ok = false;
            why = "weightBytesRead 不符：" + std::to_string(wbr);
        }
    }
    releaseIds(fx.pool, {wId, xId, yId});
    report("gemv_offset_arguments", ok, why);
}

// ---- 用例 2：任意量化参数下 offset 与 copy+gemv 逐位相同 ----
void test_gemv_offset_decode_bitexact() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    const std::uint32_t inDim = 512, outDim = 8, nExpert = 4;
    const std::uint32_t slice = q4kSliceBytes(inDim, outDim);  // 8×288 = 2304
    const std::vector<std::uint8_t> w = makeRandom3D(inDim, outDim, nExpert, 20261224u);
    std::vector<float> x(inDim);
    for (std::uint32_t i = 0; i < inDim; ++i) {
        x[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.125f;
    }
    rt::BufferId wId = 0, xId = 0, yAId = 0, yBId = 0;
    void* hw = nullptr;
    float* hx = nullptr;
    void* hyA = nullptr;
    void* hyB = nullptr;
    if (!allocBytesCopy(fx.pool, w, wId, hw, why) ||
        !allocFloatsCopy(fx.pool, x, xId, hx, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(outDim * sizeof(float)), yAId, hyA, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(outDim * sizeof(float)), yBId, hyB, why)) {
        releaseIds(fx.pool, {wId, xId, yAId, yBId});
        report("gemv_offset_decode_bitexact", false, why);
        return;
    }
    std::vector<std::vector<std::uint32_t>> outs(nExpert);
    for (std::uint32_t e = 0; e < nExpert && ok; ++e) {
        const std::uint64_t off = static_cast<std::uint64_t>(e) * slice;
        std::uint64_t wbr = 0;
        rt::Status st = rt::gemv_q4_k_offset(fx.cache, fx.queues, wId, xId, yAId, inDim, outDim, off,
                                             &wbr, "h02.pack.selftest");
        if (st.code != rt::Status::Code::Ok || wbr != slice) {
            ok = false;
            why = "偏移 gemv 失败/字节数不符（id=" + std::to_string(e) + "）：" + st.message;
            break;
        }
        // 参考：把该专家切片拷成单独缓冲，走既有 gemv_q4_k。
        void* hwSlice = nullptr;
        rt::BufferId wSliceId = 0;
        if (!allocRaw(fx.pool, static_cast<rt::Bytes>(slice), wSliceId, hwSlice, why)) {
            ok = false;
            break;
        }
        std::memcpy(hwSlice, w.data() + static_cast<std::size_t>(e) * slice, slice);
        st = rt::gemv_q4_k(fx.cache, fx.queues, wSliceId, xId, yBId, inDim, outDim, nullptr,
                           "h02.pack.selftest");
        if (st.code != rt::Status::Code::Ok) {
            ok = false;
            why = "参考 gemv_q4_k 失败：" + st.message;
            fx.pool.release(wSliceId, "h02.pack.selftest");
            break;
        }
        const float* a = static_cast<const float*>(hyA);
        const float* b = static_cast<const float*>(hyB);
        for (std::uint32_t r = 0; r < outDim; ++r) {
            if (bitsOf(a[r]) != bitsOf(b[r])) {
                ok = false;
                why = "id=" + std::to_string(e) + " row=" + std::to_string(r) +
                      " 不逐位相同：offset " + hex32(bitsOf(a[r])) + " vs copy+gemv " +
                      hex32(bitsOf(b[r]));
                break;
            }
        }
        outs[e].resize(outDim);
        for (std::uint32_t r = 0; r < outDim; ++r) {
            outs[e][r] = bitsOf(a[r]);
        }
        fx.pool.release(wSliceId, "h02.pack.selftest");
    }
    // 专家间输出互异（防止偏移算错读到同一片）。
    if (ok) {
        for (std::uint32_t e = 1; e < nExpert && ok; ++e) {
            if (outs[e] == outs[0]) {
                ok = false;
                why = "专家 0 与 " + std::to_string(e) + " 输出相同（偏移可能未生效）";
            }
        }
    }
    releaseIds(fx.pool, {wId, xId, yAId, yBId});
    report("gemv_offset_decode_bitexact", ok, why);
}

// ---- 用例 3：256 专家偏移扫描（真维度 sliceBytes = 589824）----
void test_gemv_offset_scan_256_experts() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    const std::uint32_t inDim = 512, outDim = 2048, nExpert = 256;
    const std::uint32_t slice = q4kSliceBytes(inDim, outDim);  // 2048×288 = 589824
    if (slice != 589824u) {
        report("gemv_offset_scan_256_experts", false,
               "sliceBytes 口径异常：" + std::to_string(slice));
        return;
    }
    const std::vector<float> x = makeIntX(0, inDim);
    const std::size_t totalBytes = static_cast<std::size_t>(nExpert) * slice;  // 150,994,944

    // ---- 阶段 A：整数精确权重 → 全 256 专家与 CPU 逐专家参考逐位比较 ----
    {
        const std::vector<std::uint8_t> w = makeExact3D(inDim, outDim, nExpert);
        rt::BufferId wId = 0, xId = 0, yId = 0;
        void* hw = nullptr;
        float* hx = nullptr;
        void* hy = nullptr;
        if (!allocBytesCopy(fx.pool, w, wId, hw, why) ||
            !allocFloatsCopy(fx.pool, x, xId, hx, why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(outDim * sizeof(float)), yId, hy, why)) {
            releaseIds(fx.pool, {wId, xId, yId});
            report("gemv_offset_scan_256_experts", false, why);
            return;
        }
        const float* y = static_cast<const float*>(hy);
        std::size_t checked = 0;
        for (std::uint32_t e = 0; e < nExpert && ok; ++e) {
            const std::uint64_t off = static_cast<std::uint64_t>(e) * slice;
            const rt::Status st = rt::gemv_q4_k_offset(fx.cache, fx.queues, wId, xId, yId, inDim,
                                                       outDim, off, nullptr, "h02.pack.selftest");
            if (st.code != rt::Status::Code::Ok) {
                ok = false;
                why = "id=" + std::to_string(e) + "：状态非 OK：" + st.message;
                break;
            }
            for (std::uint32_t r = 0; r < outDim; ++r) {
                const float expect = exactDot(e, r, inDim, x.data());
                if (bitsOf(y[r]) != bitsOf(expect)) {
                    ok = false;
                    why = "id=" + std::to_string(e) + " row=" + std::to_string(r) +
                          " 与 CPU 精确参考不符：got " + hex32(bitsOf(y[r])) + " expected " +
                          hex32(bitsOf(expect));
                    break;
                }
                ++checked;
            }
        }
        releaseIds(fx.pool, {wId, xId, yId});
        if (ok && checked != static_cast<std::size_t>(nExpert) * outDim) {
            ok = false;
            why = "检查行数不符：" + std::to_string(checked);
        }
    }

    // ---- 阶段 B：随机量化参数权重 → 边界 id 0/1/254/255 与 copy+gemv 逐位相同 ----
    if (ok) {
        const std::vector<std::uint8_t> w = makeRandom3D(inDim, outDim, nExpert, 424242u);
        rt::BufferId wId = 0, xId = 0, yAId = 0, yBId = 0;
        void* hw = nullptr;
        float* hx = nullptr;
        void* hyA = nullptr;
        void* hyB = nullptr;
        if (!allocBytesCopy(fx.pool, w, wId, hw, why) ||
            !allocFloatsCopy(fx.pool, x, xId, hx, why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(outDim * sizeof(float)), yAId, hyA, why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(outDim * sizeof(float)), yBId, hyB, why)) {
            releaseIds(fx.pool, {wId, xId, yAId, yBId});
            ok = false;
        } else {
            const std::uint32_t ids[4] = {0, 1, 254, 255};
            for (std::uint32_t idx = 0; idx < 4 && ok; ++idx) {
                const std::uint32_t e = ids[idx];
                const std::uint64_t off = static_cast<std::uint64_t>(e) * slice;
                rt::Status st = rt::gemv_q4_k_offset(fx.cache, fx.queues, wId, xId, yAId, inDim,
                                                     outDim, off, nullptr, "h02.pack.selftest");
                if (st.code != rt::Status::Code::Ok) {
                    ok = false;
                    why = "随机参数 id=" + std::to_string(e) + "：偏移 gemv 失败：" + st.message;
                    break;
                }
                void* hwSlice = nullptr;
                rt::BufferId wSliceId = 0;
                if (!allocRaw(fx.pool, static_cast<rt::Bytes>(slice), wSliceId, hwSlice, why)) {
                    ok = false;
                    break;
                }
                std::memcpy(hwSlice, w.data() + static_cast<std::size_t>(e) * slice, slice);
                st = rt::gemv_q4_k(fx.cache, fx.queues, wSliceId, xId, yBId, inDim, outDim,
                                   nullptr, "h02.pack.selftest");
                fx.pool.release(wSliceId, "h02.pack.selftest");
                if (st.code != rt::Status::Code::Ok) {
                    ok = false;
                    why = "随机参数 id=" + std::to_string(e) + "：参考 gemv 失败：" + st.message;
                    break;
                }
                const float* a = static_cast<const float*>(hyA);
                const float* b = static_cast<const float*>(hyB);
                for (std::uint32_t r = 0; r < outDim; ++r) {
                    if (bitsOf(a[r]) != bitsOf(b[r])) {
                        ok = false;
                        why = "随机参数 id=" + std::to_string(e) + " row=" + std::to_string(r) +
                              " 不逐位相同：" + hex32(bitsOf(a[r])) + " vs " + hex32(bitsOf(b[r]));
                        break;
                    }
                }
            }
            releaseIds(fx.pool, {wId, xId, yAId, yBId});
        }
    }
    report("gemv_offset_scan_256_experts", ok,
           ok ? ("256 专家 × " + std::to_string(outDim) + " 行 + 4 边界随机参数；slice=" +
                 std::to_string(slice) + " 总字节=" + std::to_string(totalBytes))
              : why);
}

// ---- 用例 4：mul_mat_id 两态逐位一致（合成 256 专家）----
void runMulMatIdState(GpuFixture& fx, rt::BufferId wId, rt::BufferId xId, rt::BufferId yId,
                      const std::vector<std::uint32_t>& ids, std::uint32_t inDim,
                      std::uint32_t outDim, std::uint32_t nExpert, std::uint32_t nUsed,
                      std::uint32_t tokens, std::uint32_t xUsed, rt::Status& stOut) {
    stOut = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId, ids.data(), inDim,
                                outDim, nExpert, nUsed, tokens, xUsed, "h02.pack.selftest");
}

void test_mul_mat_id_two_states_bitwise() {
    EnvGuard guard;
    GpuFixture fx;
    std::string why;
    bool ok = true;
    const std::uint32_t inDim = 512, outDim = 8, nExpert = 256, nUsed = 8, tokens = 4;
    const std::uint32_t slice = q4kSliceBytes(inDim, outDim);  // 8×288 = 2304
    const std::vector<std::uint8_t> w = makeExact3D(inDim, outDim, nExpert);
    // 两个子例：x_used=1（gate/up 风格：x [T, in]）与 x_used=n_used（down 风格：
    // x [T, n_used, in]）。ids 覆盖边界 0/1/254/255、重复与非排序。
    const std::vector<std::uint32_t> ids = {
        0, 1, 254, 255, 254, 0, 128, 7,      // t=0
        1, 255, 0, 100, 100, 254, 1, 200,    // t=1（含重复 100）
        255, 254, 1, 0, 42, 7, 128, 255,     // t=2（含重复 255）
        7, 0, 254, 1, 255, 128, 100, 42      // t=3
    };
    for (int xUsedIdx = 0; xUsedIdx < 2 && ok; ++xUsedIdx) {
        const std::uint32_t xUsed = xUsedIdx == 0 ? 1u : nUsed;
        const std::uint32_t xRows = tokens * xUsed;
        std::vector<float> x(static_cast<std::size_t>(xRows) * inDim);
        for (std::uint32_t tr = 0; tr < xRows; ++tr) {
            const std::vector<float> row = makeIntX(tr, inDim);
            std::memcpy(x.data() + static_cast<std::size_t>(tr) * inDim, row.data(),
                        inDim * sizeof(float));
        }
        const std::size_t yElems = static_cast<std::size_t>(tokens) * nUsed * outDim;
        const std::uint64_t liveBefore = fx.pool.stats().liveCount;
        rt::BufferId wId = 0, xId = 0, yOffId = 0, yOnId = 0, yUnsetId = 0;
        void* hw = nullptr;
        float* hx = nullptr;
        void* hyOff = nullptr;
        void* hyOn = nullptr;
        void* hyUnset = nullptr;
        if (!allocBytesCopy(fx.pool, w, wId, hw, why) ||
            !allocFloatsCopy(fx.pool, x, xId, hx, why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yOffId, hyOff,
                      why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yOnId, hyOn, why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yUnsetId, hyUnset,
                      why)) {
            releaseIds(fx.pool, {wId, xId, yOffId, yOnId, yUnsetId});
            ok = false;
            break;
        }
        rt::Status stOff, stOn, stUnset;
        setPack("0");
        runMulMatIdState(fx, wId, xId, yOffId, ids, inDim, outDim, nExpert, nUsed, tokens, xUsed,
                         stOff);
        setPack("1");
        runMulMatIdState(fx, wId, xId, yOnId, ids, inDim, outDim, nExpert, nUsed, tokens, xUsed,
                         stOn);
        setPack(nullptr);
        runMulMatIdState(fx, wId, xId, yUnsetId, ids, inDim, outDim, nExpert, nUsed, tokens, xUsed,
                         stUnset);
        if (stOff.code != rt::Status::Code::Ok || stOn.code != rt::Status::Code::Ok ||
            stUnset.code != rt::Status::Code::Ok) {
            ok = false;
            why = std::string("x_used=") + std::to_string(xUsed) + " 状态非 OK：off=" +
                  std::to_string(static_cast<int>(stOff.code)) + " on=" +
                  std::to_string(static_cast<int>(stOn.code)) + " unset=" +
                  std::to_string(static_cast<int>(stUnset.code)) + " " + stOn.message;
        }
        const float* yOff = static_cast<const float*>(hyOff);
        const float* yOn = static_cast<const float*>(hyOn);
        const float* yUnset = static_cast<const float*>(hyUnset);
        if (ok) {
            for (std::uint32_t t = 0; t < tokens && ok; ++t) {
                for (std::uint32_t k = 0; k < nUsed && ok; ++k) {
                    const std::uint32_t e = ids[static_cast<std::size_t>(t) * nUsed + k];
                    const std::uint32_t xRowIdx = t * xUsed + (xUsed == 1u ? 0u : k);
                    const float* xrow = x.data() + static_cast<std::size_t>(xRowIdx) * inDim;
                    for (std::uint32_t r = 0; r < outDim; ++r) {
                        const std::size_t idx = (static_cast<std::size_t>(t) * nUsed + k) * outDim + r;
                        const float expect = exactDot(e, r, inDim, xrow);
                        if (bitsOf(yOff[idx]) != bitsOf(expect) ||
                            bitsOf(yOn[idx]) != bitsOf(expect) ||
                            bitsOf(yUnset[idx]) != bitsOf(expect)) {
                            ok = false;
                            why = "x_used=" + std::to_string(xUsed) + " t=" + std::to_string(t) +
                                  " k=" + std::to_string(k) + " (id=" + std::to_string(e) +
                                  ") row=" + std::to_string(r) + " 参考不符：off=" +
                                  hex32(bitsOf(yOff[idx])) + " on=" + hex32(bitsOf(yOn[idx])) +
                                  " unset=" + hex32(bitsOf(yUnset[idx])) + " expect=" +
                                  hex32(bitsOf(expect));
                            break;
                        }
                    }
                }
            }
        }
        if (ok) {
            const std::vector<float> a(yOff, yOff + yElems);
            const std::vector<float> b(yOn, yOn + yElems);
            const std::vector<float> c(yUnset, yUnset + yElems);
            for (std::size_t i = 0; i < yElems; ++i) {
                if (bitsOf(a[i]) != bitsOf(b[i]) || bitsOf(a[i]) != bitsOf(c[i])) {
                    ok = false;
                    why = "x_used=" + std::to_string(xUsed) + " 元素 " + std::to_string(i) +
                          " 三态不逐位相同：off=" + hex32(bitsOf(a[i])) +
                          " on=" + hex32(bitsOf(b[i])) + " unset=" + hex32(bitsOf(c[i]));
                    break;
                }
            }
        }
        setPack(nullptr);
        releaseIds(fx.pool, {wId, xId, yOffId, yOnId, yUnsetId});
        if (ok && fx.pool.stats().liveCount != liveBefore) {
            ok = false;
            why = std::string("x_used=") + std::to_string(xUsed) + " 缓冲池泄漏：live " +
                  std::to_string(liveBefore) + " → " +
                  std::to_string(fx.pool.stats().liveCount);
        }
    }
    (void)slice;
    report("mul_mat_id_two_states_bitwise", ok, why);
}

// ---- 用例 5：真模型小用例（模型/spec 缺失即 SKIP）----
constexpr std::uint32_t kGgufMaxDims = 8;

struct HeaderReader {
    std::ifstream& in;
    std::uint64_t pos = 0;
    bool skip(std::uint64_t n) {
        in.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        if (!in) return false;
        pos += n;
        return true;
    }
    bool u32(std::uint32_t* out) {
        unsigned char b[4] = {0, 0, 0, 0};
        in.read(reinterpret_cast<char*>(b), 4);
        if (in.gcount() != 4) return false;
        pos += 4;
        *out = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8) |
               (static_cast<std::uint32_t>(b[2]) << 16) |
               (static_cast<std::uint32_t>(b[3]) << 24);
        return true;
    }
    bool u64(std::uint64_t* out) {
        std::uint32_t lo = 0, hi = 0;
        if (!u32(&lo) || !u32(&hi)) return false;
        *out = static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
        return true;
    }
    bool skipString() {
        std::uint64_t len = 0;
        if (!u64(&len) || len > (1ull << 20)) return false;
        return skip(len);
    }
};

bool skipGgufValue(HeaderReader& r, std::uint32_t vtype, std::uint64_t* alignment,
                   bool* sawAlignment) {
    const auto recordInt = [&](std::uint64_t v) {
        if (alignment != nullptr && sawAlignment != nullptr) {
            *alignment = v;
            *sawAlignment = true;
        }
    };
    switch (vtype) {
        case 0:
        case 1:
        case 7:
            return r.skip(1);
        case 2:
        case 3:
            return r.skip(2);
        case 4: {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return false;
            recordInt(v);
            return true;
        }
        case 5: {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return false;
            recordInt(v);
            return true;
        }
        case 6:
            return r.skip(4);
        case 8:
            return r.skipString();
        case 9: {
            std::uint32_t elemType = 0;
            std::uint64_t count = 0;
            if (!r.u32(&elemType) || !r.u64(&count)) return false;
            if (elemType == 8) {
                for (std::uint64_t i = 0; i < count; ++i) {
                    if (!r.skipString()) return false;
                }
                return true;
            }
            std::uint64_t elemSize = 0;
            switch (elemType) {
                case 0:
                case 1:
                case 7:
                    elemSize = 1;
                    break;
                case 2:
                case 3:
                    elemSize = 2;
                    break;
                case 4:
                case 5:
                case 6:
                    elemSize = 4;
                    break;
                case 10:
                case 11:
                case 12:
                    elemSize = 8;
                    break;
                default:
                    return false;
            }
            return r.skip(count * elemSize);
        }
        case 10: {
            std::uint64_t v = 0;
            if (!r.u64(&v)) return false;
            recordInt(v);
            return true;
        }
        case 11: {
            std::uint64_t v = 0;
            if (!r.u64(&v)) return false;
            return true;
        }
        case 12:
            return r.skip(8);
        default:
            return false;
    }
}

// 求 GGUF 分片数据区起点（同 engine/qwen4exp.cpp openShard 口径）。
bool ggufDataBase(const std::string& path, std::uint64_t* baseOut, std::string& why) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        why = "分片不可打开：" + path;
        return false;
    }
    HeaderReader r{in, 0};
    unsigned char magic[4] = {0, 0, 0, 0};
    in.read(reinterpret_cast<char*>(magic), 4);
    if (in.gcount() != 4 || magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' ||
        magic[3] != 'F') {
        why = "GGUF magic 不符：" + path;
        return false;
    }
    r.pos += 4;
    std::uint32_t version = 0;
    std::uint64_t nTensors = 0, nKv = 0;
    if (!r.u32(&version) || !r.u64(&nTensors) || !r.u64(&nKv) || version != 3) {
        why = "GGUF 头解析失败：" + path;
        return false;
    }
    std::uint64_t alignment = 0;
    bool sawAlignment = false;
    for (std::uint64_t i = 0; i < nKv; ++i) {
        std::uint64_t keyLen = 0;
        if (!r.u64(&keyLen) || keyLen > (1ull << 20)) {
            why = "GGUF KV 键截断";
            return false;
        }
        std::string key(static_cast<std::size_t>(keyLen), '\0');
        if (keyLen > 0) {
            in.read(key.data(), static_cast<std::streamsize>(keyLen));
            if (in.gcount() != static_cast<std::streamsize>(keyLen)) {
                why = "GGUF KV 键读取失败";
                return false;
            }
            r.pos += keyLen;
        }
        std::uint32_t vtype = 0;
        if (!r.u32(&vtype)) {
            why = "GGUF KV 类型截断";
            return false;
        }
        const bool isAlignment = key == "general.alignment";
        if (!skipGgufValue(r, vtype, isAlignment ? &alignment : nullptr,
                           isAlignment ? &sawAlignment : nullptr)) {
            why = "GGUF KV 值无法解析（key=" + key + "）";
            return false;
        }
    }
    for (std::uint64_t i = 0; i < nTensors; ++i) {
        if (!r.skipString()) {
            why = "GGUF 张量目录截断";
            return false;
        }
        std::uint32_t nDims = 0;
        if (!r.u32(&nDims) || nDims > kGgufMaxDims) {
            why = "GGUF 张量维度数非法";
            return false;
        }
        if (!r.skip(static_cast<std::uint64_t>(nDims) * 8ull)) {
            why = "GGUF 张量 dims 截断";
            return false;
        }
        std::uint32_t type = 0;
        std::uint64_t offset = 0;
        if (!r.u32(&type) || !r.u64(&offset)) {
            why = "GGUF 张量目录截断";
            return false;
        }
    }
    if (!sawAlignment || alignment == 0) alignment = 32;
    const std::uint64_t headerEnd = r.pos;
    *baseOut = ((headerEnd + alignment - 1) / alignment) * alignment;
    return true;
}

std::string envOr(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::string(v) : fallback;
}

// 读整个文件区间（按需 seek + read）。
bool readFileRange(const std::string& path, std::uint64_t offset, std::uint64_t len,
                   std::vector<std::uint8_t>& out, std::string& why) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        why = "文件不可打开：" + path;
        return false;
    }
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) {
        why = "seek 失败：" + path;
        return false;
    }
    out.resize(static_cast<std::size_t>(len));
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(len));
    if (in.gcount() != static_cast<std::streamsize>(len)) {
        why = "读取长度不足：" + path + " 期望 " + std::to_string(len);
        return false;
    }
    return true;
}

void test_mul_mat_id_real_model_small() {
    const char* kName = "mul_mat_id_real_model_small";
    EnvGuard guard;
    std::string specPath = envOr("G10_SPEC", envOr("G09_SPEC", ""));
    if (specPath.empty()) {
        specPath = std::string(H02_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
    }
    std::ifstream specCheck(specPath);
    if (!specCheck) {
        skip(kName, "spec 缺失：" + specPath + "（先复制 .runs/G01，或设 G10_SPEC）");
        return;
    }
    specCheck.close();
    std::string modelDir = envOr("G10_MODEL_DIR", envOr("G09_MODEL_DIR", H02_MODEL_DIR_DEFAULT));
    engine::Qwen4expPlan plan;
    const engine::Qwen4expPlanStatus pst = engine::Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        report(kName, false, "spec 加载失败：" + pst.message);
        return;
    }
    const engine::Qwen4expTensor* t = plan.find_tensor("blk.0.ffn_gate_exps.weight");
    std::string why;
    bool ok = true;
    if (t == nullptr) {
        ok = false;
        why = "spec 缺 blk.0.ffn_gate_exps.weight";
    } else if (t->dims.size() != 3 || t->dims[0] != 2048 || t->dims[1] != 512 ||
               t->dims[2] != 256 || t->nbytes != 256ull * 589824ull) {
        ok = false;
        why = "blk.0.ffn_gate_exps 维度/字节数不符（期望 [2048,512,256] Q4_K = 150994944 字节）";
    }
    const std::string shardPath = modelDir + "/" + (t != nullptr ? t->shard : std::string());
    if (ok) {
        std::ifstream shardCheck(shardPath, std::ios::binary);
        if (!shardCheck) {
            skip(kName, "模型分片缺失：" + shardPath + "（先准备模型，或设 G10_MODEL_DIR）");
            return;
        }
    }
    if (!ok) {
        report(kName, false, why);
        return;
    }
    std::uint64_t dataBase = 0;
    if (!ggufDataBase(shardPath, &dataBase, why)) {
        report(kName, false, "GGUF 头解析失败：" + why);
        return;
    }
    std::vector<std::uint8_t> w;
    if (!readFileRange(shardPath, dataBase + t->offset, t->nbytes, w, why)) {
        report(kName, false, why);
        return;
    }

    GpuFixture fx;
    const std::uint32_t inDim = 2048, outDim = 512, nExpert = 256, slice = 589824;
    const std::vector<float> x = makeIntX(3, inDim);
    rt::BufferId wId = 0, xId = 0, yAId = 0, yBId = 0;
    void* hw = nullptr;
    float* hx = nullptr;
    void* hyA = nullptr;
    void* hyB = nullptr;
    if (!allocBytesCopy(fx.pool, w, wId, hw, why) ||
        !allocFloatsCopy(fx.pool, x, xId, hx, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(outDim * sizeof(float)), yAId, hyA, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(outDim * sizeof(float)), yBId, hyB, why)) {
        releaseIds(fx.pool, {wId, xId, yAId, yBId});
        report(kName, false, why);
        return;
    }
    w.clear();
    w.shrink_to_fit();

    // (a) 实权重上：gemv_q4_k_offset vs 拷切片 + gemv_q4_k 逐位相同。
    const std::uint32_t ids[6] = {0, 1, 42, 128, 254, 255};
    for (std::uint32_t idx = 0; idx < 6 && ok; ++idx) {
        const std::uint32_t e = ids[idx];
        const std::uint64_t off = static_cast<std::uint64_t>(e) * slice;
        rt::Status st = rt::gemv_q4_k_offset(fx.cache, fx.queues, wId, xId, yAId, inDim, outDim,
                                             off, nullptr, "h02.pack.selftest");
        if (st.code != rt::Status::Code::Ok) {
            ok = false;
            why = "实权重 id=" + std::to_string(e) + "：偏移 gemv 失败：" + st.message;
            break;
        }
        // 从 GPU 缓冲读回切片（host 指针视图）拷到单独缓冲再走 gemv_q4_k。
        void* hwSlice = nullptr;
        rt::BufferId wSliceId = 0;
        if (!allocRaw(fx.pool, static_cast<rt::Bytes>(slice), wSliceId, hwSlice, why)) {
            ok = false;
            break;
        }
        std::memcpy(hwSlice, static_cast<const std::uint8_t*>(hw) +
                                 static_cast<std::size_t>(e) * slice,
                    slice);
        st = rt::gemv_q4_k(fx.cache, fx.queues, wSliceId, xId, yBId, inDim, outDim, nullptr,
                           "h02.pack.selftest");
        fx.pool.release(wSliceId, "h02.pack.selftest");
        if (st.code != rt::Status::Code::Ok) {
            ok = false;
            why = "实权重 id=" + std::to_string(e) + "：参考 gemv 失败：" + st.message;
            break;
        }
        const float* a = static_cast<const float*>(hyA);
        const float* b = static_cast<const float*>(hyB);
        for (std::uint32_t r = 0; r < outDim; ++r) {
            if (bitsOf(a[r]) != bitsOf(b[r])) {
                ok = false;
                why = "实权重 id=" + std::to_string(e) + " row=" + std::to_string(r) +
                      " 不逐位相同：" + hex32(bitsOf(a[r])) + " vs " + hex32(bitsOf(b[r]));
                break;
            }
        }
    }

    // (b) mul_mat_id 两态逐位相同（实权重，T=1、n_used=8、x_used=1）。
    if (ok) {
        const std::vector<std::uint32_t> mid = {0, 1, 254, 255, 42, 128, 7, 200};
        const std::size_t yElems = static_cast<std::size_t>(8) * outDim;
        rt::BufferId yOffId = 0, yOnId = 0;
        void* hyOff = nullptr;
        void* hyOn = nullptr;
        if (!allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yOffId, hyOff,
                      why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yOnId, hyOn, why)) {
            ok = false;
        } else {
            setPack("0");
            rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yOffId,
                                                mid.data(), inDim, outDim, nExpert, 8, 1u, 1u,
                                                "h02.pack.selftest");
            if (st.code == rt::Status::Code::Ok) {
                setPack("1");
                st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yOnId, mid.data(),
                                         inDim, outDim, nExpert, 8, 1u, 1u,
                                         "h02.pack.selftest");
            }
            setPack(nullptr);
            if (st.code != rt::Status::Code::Ok) {
                ok = false;
                why = "实权重 mul_mat_id 状态非 OK：" + st.message;
            } else {
                const float* a = static_cast<const float*>(hyOff);
                const float* b = static_cast<const float*>(hyOn);
                for (std::size_t i = 0; i < yElems; ++i) {
                    if (bitsOf(a[i]) != bitsOf(b[i])) {
                        ok = false;
                        why = "实权重 mul_mat_id 两态不逐位相同：元素 " + std::to_string(i) +
                              " off=" + hex32(bitsOf(a[i])) + " on=" + hex32(bitsOf(b[i]));
                        break;
                    }
                }
            }
            releaseIds(fx.pool, {yOffId, yOnId});
        }
    }
    releaseIds(fx.pool, {wId, xId, yAId, yBId});
    report(kName, ok, why);
}

}  // namespace

int main() {
    test_gemv_offset_arguments();
    test_gemv_offset_decode_bitexact();
    test_gemv_offset_scan_256_experts();
    test_mul_mat_id_two_states_bitwise();
    test_mul_mat_id_real_model_small();

    std::printf("[qwen4exp_moe_pack_selftest] 总计：通过 %d / 失败 %d / SKIP %d\n",
                g_ran - g_failures, g_failures, g_skipped);
    std::fflush(stdout);
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
