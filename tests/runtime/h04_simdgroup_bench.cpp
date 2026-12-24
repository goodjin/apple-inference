// tests/runtime/h04_simdgroup_bench.cpp —— H04 tensor：每形状 A/B 对照基准
// （不在 ctest 里；结果写进 .runs/H04/REPORT.md 的表）。
//
// 口径（照 docs/engine/design/H-engine.md v2 §3.2 与 H01 测量纪律）：
//   - 打开 QWEN4EXP_PROFILE=1（本程序的 profile 作用域与 H01 同一套实现），
//     每次调用包一个 section，给 wall / submit / wait / GPU 时间戳四量；
//   - 每形状 A/B 配对交替（AB/BA 交替），N 对 ≥5，报墙钟中位数（每次调用）
//     与 GPU 平均（每调用 = profile gpu_ms / calls）；GB/s = 权重字节 /
//     时间（既有内核字节 = rows·stride，与 weightBytesRead 同口径）；
//   - 既有内核：T=1 用 gemv_q4_k / gemv_q8_0（decode 里 mul_mat_id 与 shexp
//     走的就是 gemv）、也测 gemm_q4_k / gemm_q8_0（T=1 与 T>1 同一入口的
//     对照）；T>1 用 gemm_q4_k / gemm_q8_0；
//   - 新内核：gemm_q4_k_simdgroup / gemm_q8_0_simdgroup（含反量化到 f32、
//     写 threadgroup 暂存、simdgroup_load 的类型转换成本——整条槽内）。
//
// 用法：h04_simdgroup_bench [pairs]   （pairs 默认由 env H04_BENCH_PAIRS 或 11）
// 输出：stdout 每形状一行；profile JSON 由 AutoDump 写 QWEN4EXP_PROFILE_OUT。
#include "gemm.hpp"
#include "gemm_q4_k_simdgroup.hpp"
#include "gemm_q8_0_simdgroup.hpp"
#include "gemv.hpp"
#include "profile.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {

using rt::BufferId;
using rt::Status;

constexpr const char* kTask = "h04.bench";

std::int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::uint64_t q4kStride(std::uint32_t n) {
    return static_cast<std::uint64_t>((n + 255u) / 256u) * 144u;
}
std::uint64_t q8kStride(std::uint32_t n) {
    return static_cast<std::uint64_t>((n + 31u) / 32u) * 34u;
}

// 填 Q4_K 权重：每块 d=1.0(0x3C00)、dmin=0.0625(0x2C00)、scales/qs 伪随机字节。
void fillQ4K(unsigned char* p, std::uint64_t bytes) {
    std::uint64_t s = 0x123456789ABCDEFull;
    const std::uint32_t blocks = static_cast<std::uint32_t>(bytes / 144u);
    for (std::uint32_t b = 0; b < blocks; ++b) {
        unsigned char* blk = p + static_cast<std::size_t>(b) * 144u;
        blk[0] = 0x00;
        blk[1] = 0x3C;  // 1.0
        blk[2] = 0x00;
        blk[3] = 0x2C;  // 0.0625
        for (int i = 4; i < 144; ++i) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            blk[i] = static_cast<unsigned char>((s * 0x2545F4914F6CDD1Dull) >> 56);
        }
    }
}

void fillQ8_0(unsigned char* p, std::uint64_t bytes) {
    std::uint64_t s = 0x0FEDCBA987654321ull;
    const std::uint32_t blocks = static_cast<std::uint32_t>(bytes / 34u);
    for (std::uint32_t b = 0; b < blocks; ++b) {
        unsigned char* blk = p + static_cast<std::size_t>(b) * 34u;
        blk[0] = 0x00;
        blk[1] = 0x3C;  // 1.0
        for (int i = 2; i < 34; ++i) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            blk[i] = static_cast<unsigned char>((s * 0x2545F4914F6CDD1Dull) >> 56);
        }
    }
}

void fillX(float* p, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        p[i] = static_cast<float>(static_cast<int>((i * 37u) % 2001u) - 1000) / 1000.0f;
    }
}

struct Buf {
    BufferId id = 0;
    void* ptr = nullptr;
    rt::Bytes bytes = 0;
};

Buf allocBuf(rt::BufferPool& pool, std::uint64_t bytes) {
    Buf b;
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const Status st = pool.allocate(desc, b.id, b.ptr, outBytes, kTask);
    if (st.code != rt::Status::Code::Ok) {
        std::fprintf(stderr, "alloc %llu failed: %s\n", static_cast<unsigned long long>(bytes),
                     st.message.c_str());
        std::exit(3);
    }
    b.bytes = outBytes;
    return b;
}

struct Arm {
    std::string name;
    std::string profileName;
    std::vector<double> wallUs;
    double gpuUsMean = 0.0;
};

double profileGpuUsMean(const std::string& sectionName) {
    const auto& rs = rt::profile::detail::recs();
    for (const auto& r : rs) {
        if (r.name == sectionName && r.calls > 0) {
            return (r.gpu_ns / 1e3) / static_cast<double>(r.calls);
        }
    }
    return 0.0;
}

// 统一调用形状（gemv 与 gemm 参数个数不同，用 lambda 包一层；T 对 gemv 忽略）。
using CallFn = std::function<Status(rt::PipelineCache&, rt::QueueSet&, BufferId, BufferId,
                                    BufferId, std::uint32_t, std::uint32_t, std::uint32_t,
                                    std::string_view)>;

CallFn gemvQ4K() {
    return [](rt::PipelineCache& c, rt::QueueSet& q, BufferId w, BufferId x, BufferId y,
              std::uint32_t n, std::uint32_t rows, std::uint32_t, std::string_view t) {
        return rt::gemv_q4_k(c, q, w, x, y, n, rows, nullptr, t);
    };
}
CallFn gemmQ4K() {
    return [](rt::PipelineCache& c, rt::QueueSet& q, BufferId w, BufferId x, BufferId y,
              std::uint32_t n, std::uint32_t rows, std::uint32_t T, std::string_view t) {
        return rt::gemm_q4_k(c, q, w, x, y, n, rows, T, nullptr, t);
    };
}
CallFn simdQ4K() {
    return [](rt::PipelineCache& c, rt::QueueSet& q, BufferId w, BufferId x, BufferId y,
              std::uint32_t n, std::uint32_t rows, std::uint32_t T, std::string_view t) {
        return rt::gemm_q4_k_simdgroup(c, q, w, x, y, n, rows, T, nullptr, t);
    };
}
CallFn gemvQ8K() {
    return [](rt::PipelineCache& c, rt::QueueSet& q, BufferId w, BufferId x, BufferId y,
              std::uint32_t n, std::uint32_t rows, std::uint32_t, std::string_view t) {
        return rt::gemv_q8_0(c, q, w, x, y, n, rows, nullptr, t);
    };
}
CallFn gemmQ8K() {
    return [](rt::PipelineCache& c, rt::QueueSet& q, BufferId w, BufferId x, BufferId y,
              std::uint32_t n, std::uint32_t rows, std::uint32_t T, std::string_view t) {
        return rt::gemm_q8_0(c, q, w, x, y, n, rows, T, nullptr, t);
    };
}
CallFn simdQ8K() {
    return [](rt::PipelineCache& c, rt::QueueSet& q, BufferId w, BufferId x, BufferId y,
              std::uint32_t n, std::uint32_t rows, std::uint32_t T, std::string_view t) {
        return rt::gemm_q8_0_simdgroup(c, q, w, x, y, n, rows, T, nullptr, t);
    };
}

// 跑一个 shape：arms 里每个 arm 是一个入口；AB/BA 交替 pairs 对；先各 warmup 2 次。
void runShape(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
              const char* label, const char* fmt, std::uint32_t n, std::uint32_t rows,
              std::uint32_t tokens, std::uint64_t wbytes, bool q4k, int pairs,
              const std::vector<std::pair<std::string, CallFn>>& arms) {
    Buf w = allocBuf(pool, wbytes);
    if (q4k) {
        fillQ4K(static_cast<unsigned char*>(w.ptr), wbytes);
    } else {
        fillQ8_0(static_cast<unsigned char*>(w.ptr), wbytes);
    }
    const std::size_t xcount = static_cast<std::size_t>(tokens) * n;
    const std::size_t ycount = static_cast<std::size_t>(tokens) * rows;
    Buf x = allocBuf(pool, xcount * sizeof(float));
    fillX(static_cast<float*>(x.ptr), xcount);
    Buf y = allocBuf(pool, ycount * sizeof(float));
    std::memset(y.ptr, 0, ycount * sizeof(float));

    std::vector<Arm> state(arms.size());
    for (std::size_t a = 0; a < arms.size(); ++a) {
        state[a].name = arms[a].first;
        state[a].profileName = std::string("h04.bench.") + label + "." + arms[a].first +
                               ".n" + std::to_string(n) + ".r" + std::to_string(rows) + ".t" +
                               std::to_string(tokens);
    }
    // warmup（不计量；分离的 section 名）。每 arm 6 次：GPU 时钟/缓存/驱动
    // 冷启动在这几发里消化掉，不计入配对中位数。
    for (std::size_t a = 0; a < arms.size(); ++a) {
        const std::string wn = state[a].profileName + ".warm";
        const int wid = rt::profile::section_id(wn.c_str());
        for (int k = 0; k < 6; ++k) {
            rt::profile::Scope sc(wid);
            const Status st = arms[a].second(cache, queues, w.id, x.id, y.id, n, rows, tokens,
                                             kTask);
            if (st.code != rt::Status::Code::Ok) {
                std::fprintf(stderr, "warmup failed %s: %s\n", state[a].name.c_str(),
                             st.message.c_str());
                std::exit(3);
            }
        }
    }
    // 配对交替：第 k 对里偶数对 A→B、奇数对 B→A；每 arm 第 k 次调用与另一 arm 第 k 次
    // 调用的先后紧邻（AB/BA 交替）。
    const int na = static_cast<int>(arms.size());
    for (int k = 0; k < pairs; ++k) {
        for (int j = 0; j < na; ++j) {
            const int a = (k % 2 == 0) ? j : (na - 1 - j);
            const int id = rt::profile::section_id(state[a].profileName.c_str());
            const std::int64_t t0 = nowNs();
            rt::profile::Scope sc(id);
            const Status st = arms[a].second(cache, queues, w.id, x.id, y.id, n, rows, tokens,
                                             kTask);
            const std::int64_t t1 = nowNs();
            if (st.code != rt::Status::Code::Ok) {
                std::fprintf(stderr, "call failed %s: %s\n", state[a].name.c_str(),
                             st.message.c_str());
                std::exit(3);
            }
            state[a].wallUs.push_back(static_cast<double>(t1 - t0) / 1e3);
        }
    }
    for (auto& arm : state) arm.gpuUsMean = profileGpuUsMean(arm.profileName);

    std::printf("SHAPE %s fmt=%s n=%u rows=%u T=%u wbytes=%llu pairs=%d\n", label, fmt, n, rows,
                tokens, static_cast<unsigned long long>(wbytes), pairs);
    const double baseGpu = state.empty() ? 0.0 : state[0].gpuUsMean;
    for (auto& arm : state) {
        const double wallUs = median(arm.wallUs);
        const double gpuUs = arm.gpuUsMean;
        const double wallGbps = wallUs > 0.0 ? double(wbytes) / (wallUs * 1e3) : 0.0;
        const double gpuGbps = gpuUs > 0.0 ? double(wbytes) / (gpuUs * 1e3) : 0.0;
        std::printf(
            "  ARM %-22s wall_us=%.1f wall_GBps=%.1f gpu_us=%.1f gpu_GBps=%.1f "
            "gpu_speedup_vs_%s=%.2f\n",
            arm.name.c_str(), wallUs, wallGbps, gpuUs, gpuGbps,
            state.empty() ? "base" : state[0].name.c_str(),
            (gpuUs > 0.0 && baseGpu > 0.0) ? baseGpu / gpuUs : 0.0);
    }

    pool.release(y.id, kTask);
    pool.release(x.id, kTask);
    pool.release(w.id, kTask);
}

}  // namespace

int main(int argc, char** argv) {
    setenv("QWEN4EXP_PROFILE", "1", 1);  // 必须先于任何 profile 调用（enabled 首调缓存）
    int pairs = 11;
    if (const char* env = std::getenv("H04_BENCH_PAIRS")) pairs = std::atoi(env);
    if (argc > 1) pairs = std::atoi(argv[1]);
    if (pairs < 5) pairs = 5;
    rt::profile::AutoDump autoDump;

    rt::Device device;
    rt::BufferPool pool(device);
    rt::QueueSet queues(device, pool);
    rt::PipelineCache cache(device);
    queues.createQueue(kTask);
    std::printf("BENCH device=%s pairs=%d\n", device.deviceName().c_str(), pairs);

    // 全局预热：先跑 30 次小形状（64x256, T=8）的 simdgroup 内核 + 既有内核，
    // 把 GPU 从空闲档位拉起来；否则第一个 shape 的两臂都会被冷启动拉长
    // （配对中位数会被烫到，但不代表稳态）。
    {
        rt::BufferDesc wd;
        wd.bytes = 64ull * ((256ull + 255ull) / 256ull) * 144ull;
        wd.access = rt::Access::ReadWrite;
        BufferId wid = 0;
        void* wp = nullptr;
        rt::Bytes wb = 0;
        pool.allocate(wd, wid, wp, wb, kTask);
        fillQ4K(static_cast<unsigned char*>(wp), wb);
        rt::BufferDesc xd;
        xd.bytes = 8ull * 256ull * sizeof(float);
        xd.access = rt::Access::ReadWrite;
        BufferId xid = 0;
        void* xp = nullptr;
        rt::Bytes xb = 0;
        pool.allocate(xd, xid, xp, xb, kTask);
        fillX(static_cast<float*>(xp), 8ull * 256ull);
        rt::BufferDesc yd;
        yd.bytes = 8ull * 64ull * sizeof(float);
        yd.access = rt::Access::ReadWrite;
        BufferId yid = 0;
        void* yp = nullptr;
        rt::Bytes yb = 0;
        pool.allocate(yd, yid, yp, yb, kTask);
        std::memset(yp, 0, yb);
        for (int k = 0; k < 15; ++k) {
            rt::gemm_q4_k(cache, queues, wid, xid, yid, 256, 64, 8, nullptr, kTask);
            rt::gemm_q4_k_simdgroup(cache, queues, wid, xid, yid, 256, 64, 8, nullptr, kTask);
        }
        pool.release(yid, kTask);
        pool.release(xid, kTask);
        pool.release(wid, kTask);
    }

    // ---- Q4_K（MoE 专家切片；0.59 MB）----
    for (std::uint32_t rows : {512u, 2048u}) {
        const std::uint32_t n = rows == 512u ? 2048u : 512u;
        const std::uint64_t wb = static_cast<std::uint64_t>(rows) * q4kStride(n);
        for (std::uint32_t T : {1u, 2u, 5u, 8u, 64u}) {
            std::vector<std::pair<std::string, CallFn>> arms;
            if (T == 1u) {
                arms.push_back({"gemv_q4_k", gemvQ4K()});
                arms.push_back({"gemm_q4_k_t1", gemmQ4K()});
            } else {
                arms.push_back({"gemm_q4_k", gemmQ4K()});
            }
            arms.push_back({"simdgroup", simdQ4K()});
            const int p = (T == 1u) ? pairs : std::max(5, pairs / 2);
            runShape(cache, queues, pool, rows == 512u ? "q4k.gate_up.slice" : "q4k.down.slice",
                     "q4_k", n, rows, T, wb, true, p, arms);
        }
    }

    // ---- Q8_0（H01 形状受限项 + 共享专家 + 输出头）----
    struct Q8Shape {
        const char* label;
        std::uint32_t n, rows, tokens;
    };
    const Q8Shape q8shapes[] = {
        {"out_proj", 4096, 2048, 1},    {"out_proj", 4096, 2048, 8},
        {"out_proj", 4096, 2048, 64},   {"attn.k", 2048, 512, 1},
        {"attn.k", 2048, 512, 8},       {"attn.k", 2048, 512, 64},
        {"ple.value", 2048, 2048, 1},   {"ple.value", 2048, 2048, 64},
        {"shexp.down", 512, 2048, 1},   {"shexp.down", 512, 2048, 64},
        {"hc.inject", 8192, 4, 1},      {"hc.down", 8192, 256, 1},
        {"gdn.qkv", 2048, 12288, 1},    {"gdn.qkv", 2048, 12288, 64},
        {"output_head", 2048, 248320, 1},
    };
    for (const auto& s : q8shapes) {
        const std::uint64_t wb = static_cast<std::uint64_t>(s.rows) * q8kStride(s.n);
        std::vector<std::pair<std::string, CallFn>> arms;
        if (s.tokens == 1u) {
            arms.push_back({"gemv_q8_0", gemvQ8K()});
        }
        arms.push_back({"gemm_q8_0", gemmQ8K()});
        arms.push_back({"simdgroup", simdQ8K()});
        const int p = wb > (100ull << 20) ? 5 : (wb > (10ull << 20) ? std::max(5, pairs / 2) : pairs);
        runShape(cache, queues, pool, s.label, "q8_0", s.n, s.rows, s.tokens, wb, false, p, arms);
    }

    std::printf("BENCH done\n");
    return 0;
}
