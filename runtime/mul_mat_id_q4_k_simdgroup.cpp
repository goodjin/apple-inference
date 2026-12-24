// runtime/mul_mat_id_q4_k_simdgroup.cpp —— H04 tensor：mul_mat_id_q4_k 的
// simdgroup 内核镜像（E05 纯追加新文件；不改 runtime/qwen4exp_kernels_moe.cpp）。
//
// 调度逐行照 runtime/qwen4exp_kernels_moe.cpp 的 mul_mat_id_q4_k：同样的校验、
// 同样的临时缓冲、同样的 blit 拷贝次序与 profile 作用域名；只把
// gemv_q4_k(wSlice, xRow, yRow, in_dim, out_dim) 换成
// gemm_q4_k_simdgroup(wSlice, xRow, yRow, in_dim, out_dim, 1)。
#include "mul_mat_id_q4_k_simdgroup.hpp"

#include "gemm_q4_k_simdgroup.hpp"
#include "profile.hpp"
#include "qwen4exp_kernels_moe.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

namespace {

constexpr std::uint64_t kMaxWeightBytes = 1ull << 30;
constexpr std::uint64_t kMaxIndex = 0xFFFFFFFFull;

Status invalidArgument(std::string_view task, std::string message) {
    Status st;
    st.code = Status::Code::InvalidArgument;
    st.stage = "queue";
    st.task = std::string(task);
    st.object = 0;
    st.message = std::move(message);
    return st;
}

}  // namespace

Status mul_mat_id_q4_k_simdgroup(PipelineCache& cache, QueueSet& queues, BufferPool& pool,
                                 BufferId w, BufferId x, BufferId y, const std::uint32_t* ids,
                                 std::uint32_t in_dim, std::uint32_t out_dim,
                                 std::uint32_t n_expert, std::uint32_t n_used,
                                 std::uint32_t n_tokens, std::uint32_t x_used,
                                 std::string_view task) {
    // ---- 校验与 mul_mat_id_q4_k 同序同式（见 runtime/qwen4exp_kernels_moe.cpp）----
    if (ids == nullptr) {
        return invalidArgument(task, "mul_mat_id: ids must not be null");
    }
    if (in_dim == 0 || in_dim > 8192) {
        return invalidArgument(task, "mul_mat_id: in_dim must be in [1, 8192]");
    }
    if (out_dim == 0 || out_dim > 1048576u) {
        return invalidArgument(task, "mul_mat_id: out_dim must be in [1, 1048576]");
    }
    if (n_expert == 0) {
        return invalidArgument(task, "mul_mat_id: n_expert must be >= 1");
    }
    if (n_used == 0) {
        return invalidArgument(task, "mul_mat_id: n_used must be >= 1");
    }
    if (n_tokens == 0 || n_tokens > 2097152u) {
        return invalidArgument(task, "mul_mat_id: n_tokens must be in [1, 2097152]");
    }
    if (x_used != 1u && x_used != n_used) {
        return invalidArgument(task, "mul_mat_id: x_used must be 1 or n_used");
    }
    if (w == 0 || x == 0 || y == 0) {
        return invalidArgument(task, "mul_mat_id: w/x/y buffer id must be non-zero");
    }
    if (w == x || w == y || x == y) {
        return invalidArgument(task, "mul_mat_id: w, x and y must be distinct buffers");
    }
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t id = ids[static_cast<std::size_t>(t) * n_used + k];
            if (id >= n_expert) {
                return invalidArgument(
                    task, "mul_mat_id: ids[" + std::to_string(t) + "][" + std::to_string(k) +
                              "] = " + std::to_string(id) + " 越界：专家号必须在 [0, " +
                              std::to_string(n_expert) + ") 内");
            }
        }
    }
    // 行步长 / 专家切片字节（Q4_K：块 144 字节 / 256 元素）。
    const std::uint64_t rowStride = static_cast<std::uint64_t>((in_dim + 255u) / 256u) * 144u;
    const std::uint64_t sliceBytes = static_cast<std::uint64_t>(out_dim) * rowStride;
    if (sliceBytes > kMaxWeightBytes) {
        return invalidArgument(task, "mul_mat_id: expert slice exceeds 2^30 bytes");
    }
    const std::uint64_t xRowBytes = static_cast<std::uint64_t>(in_dim) * sizeof(float);
    const std::uint64_t yRowBytes = static_cast<std::uint64_t>(out_dim) * sizeof(float);
    const std::uint64_t xRows = static_cast<std::uint64_t>(n_tokens) * x_used;
    const std::uint64_t ySlots = static_cast<std::uint64_t>(n_tokens) * n_used;
    if (xRows * in_dim > kMaxIndex || ySlots * out_dim > kMaxIndex) {
        return invalidArgument(task, "mul_mat_id: element count exceeds 2^32-1");
    }

    // 临时缓冲：一个专家切片 + 一行输入 + 一行输出（与 mul_mat_id_q4_k 同）。
    std::vector<BufferId> temps;
    auto allocTemp = [&](std::uint64_t bytes, std::string_view what, BufferId& outId) -> Status {
        BufferDesc desc;
        desc.bytes = bytes;
        desc.access = Access::ReadWrite;
        void* ptr = nullptr;
        Bytes outBytes = 0;
        Status st = pool.allocate(desc, outId, ptr, outBytes, task);
        if (st.code == Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            st.message = "mul_mat_id: 临时缓冲 " + std::string(what) + " 分配失败：" + st.message;
        }
        return st;
    };
    BufferId wSlice = 0, xRow = 0, yRow = 0;
    Status st = allocTemp(sliceBytes, "wSlice", wSlice);
    if (st.code == Status::Code::Ok) st = allocTemp(xRowBytes, "xRow", xRow);
    if (st.code == Status::Code::Ok) st = allocTemp(yRowBytes, "yRow", yRow);
    if (st.code != Status::Code::Ok) {
        for (auto it = temps.rbegin(); it != temps.rend(); ++it) {
            pool.release(*it, task);
        }
        st.task = std::string(task);
        return st;
    }

    // 按 id 循环：blit 切片 → simdgroup 内核（tokens=1）→ blit 写回 y[t][k]。
    for (std::uint32_t t = 0; t < n_tokens && st.code == Status::Code::Ok; ++t) {
        for (std::uint32_t k = 0; k < n_used && st.code == Status::Code::Ok; ++k) {
            const std::uint32_t id = ids[static_cast<std::size_t>(t) * n_used + k];
            const std::uint64_t wOff = static_cast<std::uint64_t>(id) * sliceBytes;
            {
                RT_PROFILE_SCOPE("mulmatid.copy_w");
                st = moe_copy_bytes(cache, queues, w, wSlice, wOff, 0, sliceBytes, task);
            }
            if (st.code != Status::Code::Ok) break;
            const std::uint32_t xRowIdx = t * x_used + (x_used == 1u ? 0u : k);
            const std::uint64_t xOff = static_cast<std::uint64_t>(xRowIdx) * xRowBytes;
            {
                RT_PROFILE_SCOPE("mulmatid.copy_x");
                st = moe_copy_bytes(cache, queues, x, xRow, xOff, 0, xRowBytes, task);
            }
            if (st.code != Status::Code::Ok) break;
            {
                RT_PROFILE_SCOPE("mulmatid.gemv");
                st = gemm_q4_k_simdgroup(cache, queues, wSlice, xRow, yRow, in_dim, out_dim, 1u,
                                         nullptr, task);
            }
            if (st.code != Status::Code::Ok) break;
            const std::uint64_t yOff = (static_cast<std::uint64_t>(t) * n_used + k) * yRowBytes;
            {
                RT_PROFILE_SCOPE("mulmatid.copy_y");
                st = moe_copy_bytes(cache, queues, yRow, y, 0, yOff, yRowBytes, task);
            }
        }
    }
    for (auto it = temps.rbegin(); it != temps.rend(); ++it) {
        pool.release(*it, task);
    }
    st.task = std::string(task);
    return st;
}

}  // namespace rt
