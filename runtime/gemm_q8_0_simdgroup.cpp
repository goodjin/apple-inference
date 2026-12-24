// runtime/gemm_q8_0_simdgroup.cpp —— H04 tensor：Q8_0 矩阵乘的 Metal simdgroup
// 矩阵原语试验内核（E05 纯追加新文件；不改 runtime/gemm.cpp / gemv.cpp 任何既有行）。
//
// 设计稿：docs/engine/design/H-engine.md v2 §2③ H04 行、§6.1 写锁、§3.1 对照协议、
// §4.1 开关、§7① 待核实。
//
// 与 runtime/gemm_q4_k_simdgroup.cpp 同一套线程组布局（128 线程 = 4 simdgroup、
// 每线程组 8 行 × 8 位置、8x8 simdgroup_matrix 片块、4 路 K 分片 + threadgroup
// 固定顺序归约），区别只在片段长度与反量化：
//   - Q8_0 块 34 字节 / 32 元素；一个片段 = 一个块（32 元素）。
//   - 反量化：d = 块内 [0:2] 小端 fp16 → f32；qs = 块内 [2:34] 的 32 个有符号
//     int8；值 = d · q（与 E05/E06 Q8_0 内核逐项同式）。
//   - 尾块（n 不是 32 的倍数）：k ≥ n 的元素在 A/B 两侧都补零、不读 x 越界项。
#include "gemm_q8_0_simdgroup.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rt {

namespace {

constexpr std::uint32_t kMaxN = 8192;
constexpr std::uint32_t kMaxRows = 1048576u;
constexpr std::uint32_t kMaxTokens = 2097152u;
constexpr std::uint64_t kMaxWeightBytes = 1ull << 30;
constexpr std::uint64_t kMaxIndex = 0xFFFFFFFFull;
constexpr std::uint32_t kThreadsPerThreadgroup = 128;
constexpr std::size_t kParamBytes = 12;

constexpr const char* kGemmQ8_0SimdgroupMsl = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32），offset 8 = tokens（uint32）。
uint sg_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

// 小端 fp16 位模式 → float32（纯位运算，与既有内核逐字同式）。
float sg_f16_to_f32(uint bits) {
    const uint sign = (bits >> 15) & 1u;
    const uint exponent = (bits >> 10) & 0x1Fu;
    const uint mantissa = bits & 0x3FFu;
    uint out;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            out = sign << 31;
        } else {
            uint m = mantissa;
            int e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            out = (sign << 31) | (uint(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exponent == 0x1Fu) {
        out = (sign << 31) | (0xFFu << 23) | (mantissa << 13);
    } else {
        out = (sign << 31) | ((exponent - 15u + 127u) << 23) | (mantissa << 13);
    }
    return as_type<float>(out);
}

kernel void gemm_q8_0_simdgroup(device const uchar* w [[buffer(0)]],
                                device const float* x [[buffer(1)]],
                                device float* y [[buffer(2)]],
                                device const uchar* params [[buffer(3)]],
                                uint3 tpos [[thread_position_in_threadgroup]],
                                uint3 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float sA[4][8][32] __attribute__((aligned(16)));
    threadgroup float sB[4][32][8] __attribute__((aligned(16)));
    threadgroup float sRed[4][8][8] __attribute__((aligned(16)));

    const uint n = sg_load_u32(params, 0);
    const uint rows = sg_load_u32(params, 4);
    const uint tokens = sg_load_u32(params, 8);
    const uint row0 = tgid.x * 8u;
    const uint t0 = tgid.y * 8u;

    const uint blocks = (n + 31u) / 32u;
    const uint stride = blocks * 34u;
    const uint chunks = blocks;
    const uint iters = (chunks + 3u) / 4u;

    const uint tid = tpos.x;
    const uint sg = tid >> 5;  // 0..3：simdgroup 序号（K 分片号）
    const uint lane = tid & 31u;
    const uint lrow = lane >> 2;
    const uint lsub = lane & 3u;
    const uint grow = row0 + lrow;
    const bool rowValid = grow < rows;
    // 越界行不读权重（同 Q4_K 内核：A 片填 0、写回有守卫）。
    device const uchar* wrow =
        rowValid ? (w + static_cast<size_t>(grow) * static_cast<size_t>(stride)) : w;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint iter = 0; iter < iters; ++iter) {
        const uint h = sg + iter * 4u;
        const bool active = h < chunks;
        if (active) {
            const uint k0 = h * 32u;
            if (rowValid) {
                device const uchar* block = wrow + static_cast<size_t>(h) * 34u;
                const float d = sg_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
                const uint qoff = 2u + lsub * 8u;
                for (uint j = 0; j < 8u; ++j) {
                    const uint gk = k0 + lsub * 8u + j;
                    float v = 0.0f;
                    if (gk < n) {
                        const uint raw = uint(block[qoff + j]);
                        const int q = (raw < 128u) ? int(raw) : (int(raw) - 256);
                        v = d * float(q);
                    }
                    sA[sg][lrow][lsub * 8u + j] = v;
                }
            } else {
                for (uint j = 0; j < 8u; ++j) {
                    sA[sg][lrow][lsub * 8u + j] = 0.0f;
                }
            }
            for (uint t = 0; t < 8u; ++t) {
                const uint gt = t0 + t;
                float xv = 0.0f;
                if (gt < tokens && k0 + lane < n) {
                    xv = x[static_cast<size_t>(gt) * n + k0 + lane];
                }
                sB[sg][lane][t] = xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint kt = 0; kt < 4u; ++kt) {
                simdgroup_matrix<float, 8, 8> a;
                simdgroup_matrix<float, 8, 8> bmat;
                simdgroup_load(a, &sA[sg][0][kt * 8u], 32u);
                simdgroup_load(bmat, &sB[sg][kt * 8u][0], 8u);
                simdgroup_multiply_accumulate(acc, a, bmat, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sRed[sg][0][0], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3;
        const uint t = tid & 7u;
        const uint grow2 = row0 + r;
        const uint gt = t0 + t;
        if (grow2 < rows && gt < tokens) {
            float sum = 0.0f;
            sum += sRed[0][r][t];
            sum += sRed[1][r][t];
            sum += sRed[2][r][t];
            sum += sRed[3][r][t];
            y[static_cast<size_t>(gt) * rows + grow2] = sum;
        }
    }
}
)METAL";

Status invalidArgument(std::string_view task, std::string message) {
    Status st;
    st.code = Status::Code::InvalidArgument;
    st.stage = "queue";
    st.task = std::string(task);
    st.object = 0;
    st.message = std::move(message);
    return st;
}

KernelArgDesc bufferArg(BufferId id, Access access) {
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

Status validateGemm(std::string_view task, std::uint32_t n, std::uint32_t rows,
                    std::uint32_t tokens, std::uint64_t stride, BufferId w, BufferId x,
                    BufferId y) {
    if (n == 0 || n > kMaxN) {
        return invalidArgument(task, "n out of range: " + std::to_string(n));
    }
    if (rows == 0 || rows > kMaxRows) {
        return invalidArgument(task, "rows out of range: " + std::to_string(rows));
    }
    if (tokens == 0 || tokens > kMaxTokens) {
        return invalidArgument(task, "T out of range: " + std::to_string(tokens));
    }
    const std::uint64_t weightTotal = static_cast<std::uint64_t>(rows) * stride;
    if (weightTotal > kMaxWeightBytes) {
        return invalidArgument(task, "weight buffer too large: " + std::to_string(weightTotal) +
                                         " bytes");
    }
    const std::uint64_t xElements =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(n);
    if (xElements > kMaxIndex) {
        return invalidArgument(task,
                               "x buffer too large: " + std::to_string(xElements * 4u) + " bytes");
    }
    const std::uint64_t yElements =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(rows);
    if (yElements > kMaxIndex) {
        return invalidArgument(task,
                               "y buffer too large: " + std::to_string(yElements * 4u) + " bytes");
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

Dispatch simdgroupDispatch(std::uint32_t tokens, std::uint32_t rows) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = (rows + 7u) / 8u;
    dispatch.groupsPerGrid[1] = (tokens + 7u) / 8u;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = kThreadsPerThreadgroup;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

}  // namespace

Status gemm_q8_0_simdgroup(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                           BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                           std::uint64_t* weightBytesRead, std::string_view task) {
    // stride = ceil(n/32)·34（与 gemm_q8_0 同式）。
    const std::uint64_t stride = ((static_cast<std::uint64_t>(n) + 31u) / 32u) * 34u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    const std::uint64_t weightBytes = static_cast<std::uint64_t>(rows) * stride;
    if (weightBytesRead != nullptr) {
        *weightBytesRead = weightBytes;
    }
    Kernel kernel;
    Status st = cache.get(kGemmQ8_0SimdgroupMsl, "gemm_q8_0_simdgroup", CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(w, Access::Read));
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));
    unsigned char param[kParamBytes];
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
    paramDesc.byteLen = static_cast<Bytes>(kParamBytes);
    args.push_back(paramDesc);
    BatchId batch = 0;
    st = queues.submit(1, args, kernel, simdgroupDispatch(tokens, rows), batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    BatchInfo info;
    st = queues.wait(batch, kGemmQ8_0SimdgroupWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

}  // namespace rt
