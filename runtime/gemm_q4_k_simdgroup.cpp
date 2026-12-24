// runtime/gemm_q4_k_simdgroup.cpp —— H04 tensor：Q4_K 矩阵乘的 Metal simdgroup
// 矩阵原语试验内核（E05 纯追加新文件；不改 runtime/gemm.cpp / gemv.cpp 任何既有行）。
//
// 设计稿：docs/engine/design/H-engine.md v2 §2③ H04 行、§6.1 写锁、§3.1 对照协议、
// §4.1 开关、§7① 待核实。
//
// 内核形状（每线程组 128 线程 = 4 个 simdgroup）：
//   - 每个线程组算一个 8 行 × 8 位置 的输出片块；grid = {ceil(rows/8),
//     ceil(tokens/8), 1}。
//   - Q4_K 块 144 字节 / 256 元素；每块分 8 个 32 元素片段（4 组 × 低/高 nibble
//     两半，每半 32 元素、用同一对 sc/m）。片段 h = 0..blocks*8−1 分给 4 个
//     simdgroup（h = sg + iter*4，固定 strided）各自累加，末尾在 threadgroup
//     内存里按 sg 0..3 固定顺序求和（确定性，无原子）。
//   - 每个片段：32 个 lane 里每 4 个 lane 负责一行（lane l：行 r=l/4、字节段
//     sub=l%4），每 lane 解 8 个元素（共 8 行 × 32 元素）写进 threadgroup 的
//     A 片（[8][32] float，16 字节对齐）；同时把 x 的 32 元素 × 8 位置铺成 B 片
//     （[32][8] float，k 主序）；随后 4 次 simdgroup_load + multiply_accumulate
//     （每 k-tile 8 元素，8×8×8）。
//   - 残块：rows 不是 8 的倍数 → 越界行不读权重、不写 y；tokens 不是 8 的
//     倍数（含 T=1/2/4）→ B 片补零、越界列不写 y；cols（n）不是 32 的倍数
//     （乃至不是 256 的倍数）→ 片段内 k ≥ n 的元素与 B 片 k ≥ n 补零（不读
//     x 的越界元素，也不让尾块里 k ≥ n 的量化字节参与计算）。
//   - 类型转换成本：Q4_K → f32 在寄存器里解（不落全局内存），写 threadgroup
//     暂存后由 simdgroup_load 取进矩阵片；没有额外的全局内存中途缓冲。
//
// 数值口径：数学式与既有 gemm_q4_k / gemv_q4_k 逐项相同（d·sc·q − dmin·m 两步
// 乘法、f32 计算、先乘后加），但累加顺序由 8x8 片块 + 4 路 K 分片决定，与既有
// 「每线程一行、串行 i」不同 → **不逐位**，按设计 §3.1 档 B 容差对拍
// （atol = 4u·(nnz+1)·S_A，rtol = 2u，u = 2^-24），并做 argmax 对拍。
//
// 入口内部顺序照 E06 gemm.cpp（设计 §6.1 / §6.4）：
//   校验（全部 InvalidArgument(stage=queue)，不碰 GPU）→ 赋 weightBytesRead →
//   cache.get → 栈上拼 12 字节参数块 → args（W/x/y/参数块）→ submit → wait →
//   forget。缓冲区由调用方拥有（与既有入口同约定）。
#include "gemm_q4_k_simdgroup.hpp"


#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rt {

namespace {

// 范围上限（与 E06 gemm 的提交前校验同一组，见 runtime/gemm.hpp）。
constexpr std::uint32_t kMaxN = 8192;
constexpr std::uint32_t kMaxRows = 1048576u;
constexpr std::uint32_t kMaxTokens = 2097152u;
constexpr std::uint64_t kMaxWeightBytes = 1ull << 30;
constexpr std::uint64_t kMaxIndex = 0xFFFFFFFFull;
// 每个线程组的线程数 = 4 个 simdgroup。
constexpr std::uint32_t kThreadsPerThreadgroup = 128;
// 参数块字节数：n、rows、tokens 各 4 字节小端。
constexpr std::size_t kParamBytes = 12;

// ---- MSL 源码（运行时编译；不用任何编译期宏，宏会进缓存键） ----

// Q4_K 的 simdgroup 矩阵原语内核。片段反量化与既有 gemv_q4_k / gemm_q4_k 逐项
// 同式（sc/m 解包、组内低/高 nibble 顺序、值 = d1·q − m1 两步乘法）。
constexpr const char* kGemmQ4KSimdgroupMsl = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32），offset 8 = tokens（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint sg_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

// 小端 fp16（IEEE-754 binary16）位模式 → float32。纯位运算，转换精确
//（与 E05/E06 的 gemv_f16_to_f32 / gemm_f16_to_f32 逐字同式）。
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

// 6 位刻度 sc[j]（逐字照 E05 gemv_q4k_scale）。
uint sg_q4k_scale(device const uchar* block, uint j) {
    if (j < 4u) {
        return uint(block[4u + j]) & 0x3Fu;
    }
    return (uint(block[8u + j]) & 0x0Fu) | ((uint(block[j]) >> 6) << 4);
}

// 6 位极小值 m[j]（逐字照 E05 gemv_q4k_min）。
uint sg_q4k_min(device const uchar* block, uint j) {
    if (j < 4u) {
        return uint(block[8u + j]) & 0x3Fu;
    }
    return (uint(block[8u + j]) >> 4) | ((uint(block[4u + j]) >> 6) << 4);
}

kernel void gemm_q4_k_simdgroup(device const uchar* w [[buffer(0)]],
                                device const float* x [[buffer(1)]],
                                device float* y [[buffer(2)]],
                                device const uchar* params [[buffer(3)]],
                                uint3 tpos [[thread_position_in_threadgroup]],
                                uint3 tgid [[threadgroup_position_in_grid]]) {
    // threadgroup 暂存（每组 4 个 simdgroup 各一份，互不重叠；16 字节对齐，
    // simdgroup_load 要求）。总量 9 KiB（A 4 KiB + B 4 KiB + 归约 1 KiB）。
    threadgroup float sA[4][8][32] __attribute__((aligned(16)));
    threadgroup float sB[4][32][8] __attribute__((aligned(16)));
    threadgroup float sRed[4][8][8] __attribute__((aligned(16)));

    const uint n = sg_load_u32(params, 0);
    const uint rows = sg_load_u32(params, 4);
    const uint tokens = sg_load_u32(params, 8);
    const uint row0 = tgid.x * 8u;
    const uint t0 = tgid.y * 8u;

    const uint blocks = (n + 255u) / 256u;
    const uint stride = blocks * 144u;
    // 每块 8 个 32 元素片段（4 组 × 低/高 nibble 两半）；chunks 恒为 8 的倍数。
    const uint chunks = blocks * 8u;
    const uint iters = (chunks + 3u) / 4u;

    // 线程组 128 线程（4 个 simdgroup，线程号 /32 = simdgroup 序号）。
    const uint tid = tpos.x;
    const uint sg = tid >> 5;     // 0..3：本线程所在 simdgroup（= K 分片号）
    const uint lane = tid & 31u;
    const uint lrow = lane >> 2;  // 0..7：本 lane 负责的行（4 lane 一行）
    const uint lsub = lane & 3u;  // 0..3：本 lane 负责的 8 字节段
    const uint grow = row0 + lrow;
    const bool rowValid = grow < rows;
    // 越界行不读权重：指针只对有效行求值（越界行仍参与 simdgroup 片块运算，
    // 但 A 片填 0、写回有守卫）。
    device const uchar* wrow =
        rowValid ? (w + static_cast<size_t>(grow) * static_cast<size_t>(stride)) : w;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint iter = 0; iter < iters; ++iter) {
        const uint h = sg + iter * 4u;
        const bool active = h < chunks;
        if (active) {
            const uint b = h >> 3;
            const uint g = (h >> 1) & 3u;
            const uint nhalf = h & 1u;
            const uint jscale = 2u * g + nhalf;
            const uint k0 = b * 256u + g * 64u + nhalf * 32u;
            // 反量化 8 行 × 32 元素 → sA[sg][行][k 局部]。
            if (rowValid) {
                device const uchar* block = wrow + static_cast<size_t>(b) * 144u;
                const float d = sg_f16_to_f32(uint(block[0]) | (uint(block[1]) << 8));
                const float dmin = sg_f16_to_f32(uint(block[2]) | (uint(block[3]) << 8));
                const float d1 = d * float(sg_q4k_scale(block, jscale));
                const float m1 = dmin * float(sg_q4k_min(block, jscale));
                const uint qoff = 16u + g * 32u + lsub * 8u;
                for (uint j = 0; j < 8u; ++j) {
                    const uint gk = k0 + lsub * 8u + j;
                    float v = 0.0f;
                    if (gk < n) {
                        const uint byte = uint(block[qoff + j]);
                        const uint nib = (nhalf == 0u) ? (byte & 0xFu) : (byte >> 4);
                        v = d1 * float(nib) - m1;
                    }
                    sA[sg][lrow][lsub * 8u + j] = v;
                }
            } else {
                for (uint j = 0; j < 8u; ++j) {
                    sA[sg][lrow][lsub * 8u + j] = 0.0f;
                }
            }
            // x 铺成 B[k][t]（k 主序）：lane 号 = k 局部号（32 个 k 连续读）。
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

    // 4 个 simdgroup 的部分和写回 threadgroup，再按 sg 0..3 固定顺序求和。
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

// InvalidArgument(stage=queue) 的统一构造（照 runtime/gemm.cpp）。
Status invalidArgument(std::string_view task, std::string message) {
    Status st;
    st.code = Status::Code::InvalidArgument;
    st.stage = "queue";
    st.task = std::string(task);
    st.object = 0;
    st.message = std::move(message);
    return st;
}

// BufferRef 实参描述符（照 runtime/gemm.cpp）。
KernelArgDesc bufferArg(BufferId id, Access access) {
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

// 提交前校验（与 E06 gemm 同序同式：n → rows → T → rows×stride → T·n →
// T·rows → 别名；全部 InvalidArgument(stage=queue)，在 cache.get 之前）。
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

// 调度几何：grid = {ceil(rows/8), ceil(tokens/8), 1} × {128,1,1}。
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

Status gemm_q4_k_simdgroup(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x,
                           BufferId y, std::uint32_t n, std::uint32_t rows, std::uint32_t tokens,
                           std::uint64_t* weightBytesRead, std::string_view task) {
    // stride = ceil(n/256)·144（与 gemm_q4_k 同式）。
    const std::uint64_t stride = ((static_cast<std::uint64_t>(n) + 255u) / 256u) * 144u;
    const Status invalid = validateGemm(task, n, rows, tokens, stride, w, x, y);
    if (invalid.code != Status::Code::Ok) {
        return invalid;
    }
    const std::uint64_t weightBytes = static_cast<std::uint64_t>(rows) * stride;
    if (weightBytesRead != nullptr) {
        *weightBytesRead = weightBytes;
    }
    Kernel kernel;
    Status st = cache.get(kGemmQ4KSimdgroupMsl, "gemm_q4_k_simdgroup", CompileOptions{}, kernel);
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
    st = queues.wait(batch, kGemmQ4KSimdgroupWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途：不 forget（与既有入口同约定）。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

}  // namespace rt
