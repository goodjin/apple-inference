// runtime/gemv.cpp —— E05 gemv 产品入口的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/E-gemv.md（v2.1）。本文件实现 gemv_f32 与
// gemv_bf16 两个入口；Q8_0 / IQ4_NL / Q4_K 由后续实现卡追加。
//
// 入口内部顺序（设计 §6.1 / §6.4，固定）：提交前校验（设计 §5.2，全部
// InvalidArgument(stage=queue)）→ 赋 weightBytesRead（非空时；通过全部校验后、
// cache.get 之前）→ cache.get（源码在前）→ 栈上拼参数块 → 构造 args（顺序 =
// buffer 索引顺序）→ submit → wait → 收尾（Ok 或失败 → forget；Timeout →
// 不 forget）。每个返回路径补 task。
//
// 参数块（设计 §2.3）：8 字节 = n（uint32）+ rows（uint32）。全部用「字节数组 +
// memcpy」逐字段写入（不用 reinterpret_cast 严格别名）；MSL 侧按偏移逐字节读出。
// ConstBytes 不参与 §5.2 的别名比较（R7）。
//
// 调度几何（设计 §3）：每行一个线程，grid = {ceil(rows/256),1,1} × {256,1,1}；
// 行内 i 从 0 到 n−1 串行累加，不用线程组内存、无跨线程归约、无两遍。

#include "gemv.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rt {

namespace {

// 范围上限（设计 §5.2）。
constexpr std::uint32_t kGemvMaxN = 8192;
constexpr std::uint32_t kGemvMaxRows = 1048576u;
constexpr std::uint64_t kGemvMaxWeightBytes = 1ull << 30;
// 每个线程组的线程数（设计 §3）。
constexpr std::uint32_t kGemvThreads = 256;
// 参数块字节数（设计 §2.3）。
constexpr std::size_t kGemvParamBytes = 8;

// ---- MSL 源码（运行时编译；E05 不用任何编译期宏，宏会进缓存键） ----

// F32 内核（设计 §2.1 / §6.3.1）：元素 i = 行内偏移 4·i 处的 float32，免解码。
constexpr const char* kGemvF32Msl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemv_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void gemv_f32(device const float* w [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     device const uchar* params [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    // 行内指针必须用 64 位乘法定位（row·n 可达 2^33）。
    device const float* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(n);
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        acc += wrow[i] * x[i];
    }
    y[row] = acc;
}
)METAL";

// BF16 内核（设计 §2.1 / §6.3.2）：元素 i = 行内偏移 2·i 处的 2 字节小端 uint16，
// 位模式左移 16 位塞进 float32 高位（转换精确，先转 float32 再算）。
constexpr const char* kGemvBf16Msl = R"METAL(
#include <metal_stdlib>
using namespace metal;

// 参数块：offset 0 = n（uint32），offset 4 = rows（uint32）。
// 逐字节读出（小端），不做对齐或严格别名假设。
uint gemv_load_u32(device const uchar* p, uint offset) {
    return uint(p[offset]) | (uint(p[offset + 1]) << 8) | (uint(p[offset + 2]) << 16) |
           (uint(p[offset + 3]) << 24);
}

kernel void gemv_bf16(device const uchar* w [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      device const uchar* params [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint n = gemv_load_u32(params, 0);
    const uint rows = gemv_load_u32(params, 4);
    const uint row = tid;
    if (row >= rows) {
        return;
    }
    // 行内指针必须用 64 位乘法定位（row·n·2 可达 2^34）。
    device const uchar* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(n) * 2u;
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        const uint lo = uint(wrow[2u * i]);
        const uint hi = uint(wrow[2u * i + 1u]);
        const uint bits16 = lo | (hi << 8);
        acc += as_type<float>(bits16 << 16) * x[i];
    }
    y[row] = acc;
}
)METAL";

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

// 调度几何（设计 §3）：每行一个线程，grid 向上取整到整组。
Dispatch gemvDispatch(std::uint32_t rows) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = (rows + kGemvThreads - 1) / kGemvThreads;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = kGemvThreads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

// 提交 + 等真实完成 + 收尾（设计 §6.1；照 E04 kernels.cpp:343–381 的
// submitAndWait 形状，等待常量换成 kGemvWaitTimeoutMs）。
//
//   - args 的顺序 = buffer 索引顺序；参数块（ConstBytes）固定追加在最后。
//   - 参数块字节在 submit 的同步编码段里被拷走，submit 返回后即可丢。
//   - 调度几何由调用方给（gemvDispatch）。
//   - Ok 或失败（批次已结束）→ forget 清批次记录，forget 的返回值不影响入口返回。
//   - Timeout → 不 forget：批次仍在途，调用方不得 release 缓冲，可稍后自行
//     wait + forget。
Status gemvSubmitAndWait(PipelineCache& cache, QueueSet& queues, const char* kernelSource,
                         const char* kernelName, std::vector<KernelArgDesc> args,
                         const unsigned char* paramBytes, std::size_t paramLen,
                         const Dispatch& dispatch, std::string_view task) {
    Kernel kernel;
    Status st = cache.get(kernelSource, kernelName, CompileOptions{}, kernel);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    KernelArgDesc param;
    param.kind = KernelArgDesc::Kind::ConstBytes;
    param.buffer = 0;
    param.access = Access::Read;
    param.bytes = paramBytes;
    param.byteLen = static_cast<Bytes>(paramLen);
    args.push_back(param);
    BatchId batch = 0;
    st = queues.submit(1, args, kernel, dispatch, batch, task);
    if (st.code != Status::Code::Ok) {
        st.task = std::string(task);
        return st;
    }
    BatchInfo info;
    st = queues.wait(batch, kGemvWaitTimeoutMs, info);
    if (st.code == Status::Code::Timeout) {
        // 批次仍在途：调用方不得 release 缓冲，可稍后自行 wait + forget。
        st.task = std::string(task);
        return st;
    }
    queues.forget(batch, task);
    st.task = std::string(task);
    return st;
}

}  // namespace

// F32 权重的 gemv（设计 §1.1 / §6.3.1 / §6.4）。
Status gemv_f32(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                std::uint32_t n, std::uint32_t rows, std::uint64_t* weightBytesRead,
                std::string_view task) {
    if (n == 0 || n > kGemvMaxN) {
        return invalidArgument(task, "n out of range: " + std::to_string(n));
    }
    if (rows == 0 || rows > kGemvMaxRows) {
        return invalidArgument(task, "rows out of range: " + std::to_string(rows));
    }
    const std::uint64_t stride = static_cast<std::uint64_t>(n) * 4u;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * stride;
    if (total > kGemvMaxWeightBytes) {
        return invalidArgument(task, "weight buffer too large: " + std::to_string(total) + " bytes");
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
    if (weightBytesRead != nullptr) {
        *weightBytesRead = total;  // rows·n·4（设计 §6.1）。
    }
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(w, Access::Read));
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));
    unsigned char param[kGemvParamBytes];  // 栈上 8 字节（设计 §2.3 / §6.4）。
    const std::uint32_t paramN = n;
    const std::uint32_t paramRows = rows;
    std::memcpy(param, &paramN, sizeof(paramN));
    std::memcpy(param + 4, &paramRows, sizeof(paramRows));
    return gemvSubmitAndWait(cache, queues, kGemvF32Msl, "gemv_f32", std::move(args), param,
                             kGemvParamBytes, gemvDispatch(rows), task);
}

// BF16 权重的 gemv（设计 §1.1 / §6.3.2 / §6.4）。
Status gemv_bf16(PipelineCache& cache, QueueSet& queues, BufferId w, BufferId x, BufferId y,
                 std::uint32_t n, std::uint32_t rows, std::uint64_t* weightBytesRead,
                 std::string_view task) {
    if (n == 0 || n > kGemvMaxN) {
        return invalidArgument(task, "n out of range: " + std::to_string(n));
    }
    if (rows == 0 || rows > kGemvMaxRows) {
        return invalidArgument(task, "rows out of range: " + std::to_string(rows));
    }
    const std::uint64_t stride = static_cast<std::uint64_t>(n) * 2u;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * stride;
    if (total > kGemvMaxWeightBytes) {
        return invalidArgument(task, "weight buffer too large: " + std::to_string(total) + " bytes");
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
    if (weightBytesRead != nullptr) {
        *weightBytesRead = total;  // rows·n·2（设计 §6.1）。
    }
    std::vector<KernelArgDesc> args;
    args.push_back(bufferArg(w, Access::Read));
    args.push_back(bufferArg(x, Access::Read));
    args.push_back(bufferArg(y, Access::ReadWrite));
    unsigned char param[kGemvParamBytes];  // 栈上 8 字节（设计 §2.3 / §6.4）。
    const std::uint32_t paramN = n;
    const std::uint32_t paramRows = rows;
    std::memcpy(param, &paramN, sizeof(paramN));
    std::memcpy(param + 4, &paramRows, sizeof(paramRows));
    return gemvSubmitAndWait(cache, queues, kGemvBf16Msl, "gemv_bf16", std::move(args), param,
                             kGemvParamBytes, gemvDispatch(rows), task);
}

}  // namespace rt
