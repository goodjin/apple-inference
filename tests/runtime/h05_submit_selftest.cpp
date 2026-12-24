// tests/runtime/h05_submit_selftest.cpp —— H05 submit 自测（h05_submit_selftest）。
//
// 卡：docs/engine/tasks/H.md H05；设计：docs/engine/design/H-engine.md v2
// §2① H05 行 / §2④ pooled rope 合批 / §3.1 对照协议 / §4.1 开关
// QWEN4EXP_H05_BATCH（默认 0）/ §6.1 写锁 / §7②⑤⑥⑨ 待核实清单。
//
// 用例（逐条打印 PASS/FAIL；退出码 0=全过、4=有失败、5=无用例）：
//  1. submit_batch_validation      submitBatch 提交前拒收：空批、queue!=1、空 kernel、
//                                   dispatch 含 0、threadsPerGroup 超流水线上限、
//                                   ConstBytes > 4 KiB、constBytes 长度不符；失败
//                                   out==0、不绑块（池计数逐字段不变）；设备不可用
//                                   → DeviceLost（优先于其它校验）。
//  2. submit_batch_binding_reuse   **绑定复用关 vs 开**：同一缓冲被批内全部命令引用
//                                  （x==y 原地加，整批只绑一次、Access 取并），8 条
//                                  命令链式执行，输出与「逐条 submit+wait（每条各绑
//                                  一次）」逐位相同且等于 CPU 期望；wait/batchInfo/
//                                   forget 语义。
//  3. submit_batch_multibuffer    多缓冲 ping-pong 链（add/mul 两种内核混编、同一
//                                  缓冲一会儿是写一会儿是读）：批内 RAW/WAR 按命令
//                                  顺序串行，输出与逐条路径逐位相同、等于 CPU 期望。
//  4. submit_batch_cancel          cancel 在途批次 → wait 返回 Cancelled（或批次已
//                                  完成时 cancel 无操作、wait 为 Ok，二者按实际
//                                  返回一致判定）；已完成批 cancel 返回 Cancelled 码；
//                                  cancel 后 forget 等收尾一致。
//  4b. submit_batch_failed_completion  失败语义（找茬 N2）：完成事实变换钩子合成
//                                  GPU 失败（completed=false）→ wait 返回分档错误
//                                  （Internal / Timeout 可重试两种）、批次 state=Failed、
//                                  在途绑定全部释放、batchInfo/forget 一致；契约：
//                                  失败批的输出缓冲是未定义部分写，调用方不得消费。
//  5. mul_mat_id_h05_bitwise       **合批 vs 逐条**（MoE）：合成 256 专家 Q4_K 张量
//                                  （in=512/out=8，slice=2304；精确整数权重 + 随机
//                                  量化参数两类），T=1/4/17/65（T>8 长路径 + 跨
//                                  批上限 512 slot 的分块）、x_used=1 与 n_used；
//                                  环境五态（H05/H02 未设·0·1 组合）输出逐位相同，
//                                  精确权重子例还等于 CPU 精确参考；调用后池 live/
//                                  in-flight 回到基线；记录临时缓冲峰值（B2）。
//  6. mul_mat_id_h05_arguments     H05 开态提交前拒收（ids 空/越界、别名、维度
//                                  越界与关态同口径）→ InvalidArgument(stage=queue)。
//  6b. rope_batch_large_prefill   **大 prefill grid.y 边界（找茬 N5）**：totalHeads
//                                  > 65535 时按头切块（每块 ≤65535）多命令同一批：
//                                  q 形状 16 头/hd=256 × 4097 行（65552 头 = 65535+17）
//                                  与 8 头/hd=64 × 8192 行（65536 头 = 65535+1 边界）
//                                  均与逐 row rt::rope（≤8 头/片）逐位相同。
//  7. rope_batch_bitwise           **rope 合批 vs 逐块**：rope_batch 与逐 row
//                                  rt::rope 逐位相同（pooled 形状 n_heads=1/head_dim=128
//                                  /step=ratio，q/k/idxq 形状 n_heads=2/4/8、head_dim=256、
//                                  head_dim=64 残块；n_rows=1/5/17/31/33；pos0/pos_step
//                                  含 0 与 100）。
//  8. rope_batch_arguments         rope_batch 提交前拒收（n_rows/heads/head_dim/
//                                  n_dims_rot/sections/freq_base/pos 越界、x==y）。
#include "gemv.hpp"
#include "h05_switch.hpp"
#include "kernels.hpp"
#include "pipeline.hpp"
#include "qwen4exp_kernels_hc.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "exit_codes.h"

namespace {

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[h05_submit_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[h05_submit_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

std::string hex32(std::uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return buf;
}

std::uint32_t bitsOf(float v) {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// 环境开关守卫（测试内切两态；离开作用域恢复原值）。
struct EnvVarGuard {
    std::string name;
    bool had = false;
    std::string old;
    explicit EnvVarGuard(const char* n) : name(n) {
        const char* v = std::getenv(n);
        if (v != nullptr) {
            had = true;
            old = v;
        }
    }
    void set(const char* value) {
        if (value == nullptr) {
            unsetenv(name.c_str());
        } else {
            setenv(name.c_str(), value, 1);
        }
    }
    ~EnvVarGuard() {
        if (had) {
            setenv(name.c_str(), old.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

// ---- GPU 夹具（照 tests/engine/qwen4exp_moe_pack_test.cpp 的 GpuFixture）----
struct GpuFixture {
    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    GpuFixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue("h05.submit.selftest");
    }
};

bool allocRaw(rt::BufferPool& pool, rt::Bytes bytes, rt::BufferId& id, void*& host,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, host, outBytes, "h05.submit.selftest");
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
        if (id != 0) pool.release(id, "h05.submit.selftest");
    }
}

bool statsEqual(const rt::BufferStats& a, const rt::BufferStats& b) {
    return a.liveBytes == b.liveBytes && a.liveCount == b.liveCount &&
           a.idleBytes == b.idleBytes && a.idleCount == b.idleCount &&
           a.inFlightBytes == b.inFlightBytes && a.inFlightCount == b.inFlightCount &&
           a.allocCount == b.allocCount && a.freeCount == b.freeCount &&
           a.reuseHits == b.reuseHits && a.peakBytes == b.peakBytes;
}

bool sameFloatBits(const std::vector<float>& a, const std::vector<float>& b, std::string& diff,
                   const char* what) {
    if (a.size() != b.size()) {
        diff = std::string(what) + ": size " + std::to_string(a.size()) + " vs " +
               std::to_string(b.size());
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (bitsOf(a[i]) != bitsOf(b[i])) {
            diff = std::string(what) + ": 首个不同下标 " + std::to_string(i) + " 值 " +
                   std::to_string(a[i]) + "(" + hex32(bitsOf(a[i])) + ") vs " +
                   std::to_string(b[i]) + "(" + hex32(bitsOf(b[i])) + ")";
            return false;
        }
    }
    return true;
}

std::uint32_t lcgNext(std::uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// ---- 队列级测试内核（自编 MSL，经 PipelineCache::get 编译）----

constexpr const char* kH05TestMsl = R"METAL(
#include <metal_stdlib>
using namespace metal;

uint h05t_load_u32(device const uchar* p, uint off) {
    return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) |
           (uint(p[off + 3]) << 24);
}

kernel void h05_test_add(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         device const uchar* pbuf [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
    const uint n = h05t_load_u32(pbuf, 0);
    const float delta = as_type<float>(h05t_load_u32(pbuf, 4));
    if (tid >= n) return;
    y[tid] = x[tid] + delta;
}

kernel void h05_test_mul(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         device const uchar* pbuf [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
    const uint n = h05t_load_u32(pbuf, 0);
    const float scale = as_type<float>(h05t_load_u32(pbuf, 4));
    if (tid >= n) return;
    y[tid] = x[tid] * scale;
}

kernel void h05_test_spin(device const uchar* pbuf [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          uint tid [[thread_position_in_grid]]) {
    const uint iters = h05t_load_u32(pbuf, 0);
    float acc = 0.0f;
    for (uint i = 0; i < iters; ++i) {
        acc = acc + float(i & 7u);
    }
    if (tid == 0) out[0] = acc;
}
)METAL";

constexpr std::uint32_t kOpThreads = 64;

rt::KernelArgDesc bufArg(rt::BufferId id, rt::Access access) {
    rt::KernelArgDesc arg;
    arg.kind = rt::KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

// 一条 h05_test_add / h05_test_mul 批量命令：y[i] = op(x[i], val)（i < n）。
rt::BatchCommand makeOp(const rt::Kernel& kernel, rt::BufferId x, rt::BufferId y,
                        std::uint32_t n, float val) {
    rt::BatchCommand cmd;
    cmd.kernel = kernel;
    rt::KernelArgDesc param;
    param.kind = rt::KernelArgDesc::Kind::ConstBytes;
    param.buffer = 0;
    param.access = rt::Access::Read;
    param.bytes = nullptr;
    param.byteLen = 8;
    cmd.args.push_back(bufArg(x, rt::Access::Read));
    cmd.args.push_back(bufArg(y, rt::Access::ReadWrite));
    cmd.args.push_back(param);
    unsigned char bytes[8];
    std::memcpy(bytes, &n, sizeof(n));
    const std::uint32_t vbits = bitsOf(val);
    std::memcpy(bytes + 4, &vbits, sizeof(vbits));
    cmd.constBytes.assign(bytes, bytes + sizeof(bytes));
    cmd.dispatch.groupsPerGrid[0] = (n + kOpThreads - 1u) / kOpThreads;
    cmd.dispatch.groupsPerGrid[1] = 1;
    cmd.dispatch.groupsPerGrid[2] = 1;
    cmd.dispatch.threadsPerGroup[0] = kOpThreads;
    cmd.dispatch.threadsPerGroup[1] = 1;
    cmd.dispatch.threadsPerGroup[2] = 1;
    return cmd;
}

// 逐条路径（既有 submit）：ConstBytes 的 bytes 指针必须指向实际字节（既有
// submit 不读 constBytes，与 submitBatch 的批量编码口径不同）。
rt::Status submitSingle(GpuFixture& fx, rt::BatchCommand cmd, rt::BatchId& id) {
    for (rt::KernelArgDesc& arg : cmd.args) {
        if (arg.kind == rt::KernelArgDesc::Kind::ConstBytes) {
            arg.bytes = cmd.constBytes.data();  // 本测试每命令至多一个 ConstBytes
        }
    }
    return fx.queues.submit(1, cmd.args, cmd.kernel, cmd.dispatch, id, "h05.submit.selftest");
}

std::vector<float> readFloats(const float* p, std::size_t n) {
    return std::vector<float>(p, p + n);
}

// ---- 用例 1：submitBatch 提交前拒收 ----

void test_submit_batch_validation() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    rt::Kernel addKernel;
    rt::Status ks = fx.cache.get(kH05TestMsl, "h05_test_add", rt::CompileOptions{}, addKernel);
    if (ks.code != rt::Status::Code::Ok) {
        report("submit_batch_validation", false, "编译测试内核失败: " + ks.message);
        return;
    }
    const std::uint32_t n = 128;
    std::vector<float> init(n);
    for (std::uint32_t i = 0; i < n; ++i) init[i] = static_cast<float>(i);
    rt::BufferId a = 0;
    float* ap = nullptr;
    if (!allocFloatsCopy(fx.pool, init, a, ap, why)) {
        report("submit_batch_validation", false, why);
        return;
    }
    const rt::BufferStats before = fx.pool.stats();
    auto expectInvalid = [&](const char* name, rt::QueueId q,
                             const std::vector<rt::BatchCommand>& cmds) -> bool {
        rt::BatchId id = 0xDEADull;
        const rt::Status st = fx.queues.submitBatch(q, cmds, id, "h05.submit.selftest");
        if (st.code != rt::Status::Code::InvalidArgument || st.stage != "queue") {
            why = std::string(name) + ": 期望 InvalidArgument(stage=queue)，实际 code=" +
                  std::to_string(static_cast<int>(st.code)) + " stage=" + st.stage +
                  " msg=" + st.message;
            return false;
        }
        if (id != 0) {
            why = std::string(name) + ": 失败路径写出了批次号";
            return false;
        }
        return true;
    };

    const std::vector<rt::BatchCommand> good = {makeOp(addKernel, a, a, n, 1.0f)};
    ok = expectInvalid("empty commands", 1, {});
    if (ok) ok = expectInvalid("queue=2", 2, good);
    if (ok) ok = expectInvalid("queue=0", 0, good);
    if (ok) {
        std::vector<rt::BatchCommand> cmds = good;
        cmds[0].kernel = rt::Kernel{};
        ok = expectInvalid("empty kernel", 1, cmds);
    }
    if (ok) {
        std::vector<rt::BatchCommand> cmds = good;
        cmds[0].dispatch.groupsPerGrid[0] = 0;
        ok = expectInvalid("zero grid", 1, cmds);
    }
    if (ok) {
        std::vector<rt::BatchCommand> cmds = good;
        cmds[0].dispatch.threadsPerGroup[0] = 0;
        ok = expectInvalid("zero threads", 1, cmds);
    }
    if (ok) {
        std::vector<rt::BatchCommand> cmds = good;
        cmds.push_back(cmds[0]);
        cmds[1].dispatch.groupsPerGrid[0] = 1;
        cmds[1].dispatch.threadsPerGroup[0] = 4096;  // 远超流水线上限
        ok = expectInvalid("threadsPerGroup over pipeline limit", 1, cmds);
    }
    if (ok) {
        std::vector<rt::BatchCommand> cmds = good;
        cmds[0].args[2].byteLen = 4097;
        cmds[0].constBytes.assign(4097, 0);
        ok = expectInvalid("constBytes > 4 KiB", 1, cmds);
    }
    if (ok) {
        std::vector<rt::BatchCommand> cmds = good;
        cmds[0].constBytes.assign(4, 0);  // byteLen 8 != 4
        ok = expectInvalid("constBytes length mismatch", 1, cmds);
    }
    if (ok && !statsEqual(before, fx.pool.stats())) {
        ok = false;
        why = "被拒提交改动了缓冲池计数";
    }
    // 设备不可用：DeviceLost（优先于 queue / 空批等其它校验）。
    if (ok) {
        rt::Device badDevice(::sysconf_page_size, []() -> void* { return nullptr; });
        rt::BufferPool badPool(badDevice);
        rt::QueueSet badQueues(badDevice, badPool);
        rt::BatchId id = 0xDEADull;
        const rt::Status st1 = badQueues.submitBatch(2, {}, id, "h05.submit.selftest");
        if (st1.code != rt::Status::Code::DeviceLost || id != 0) {
            ok = false;
            why = "设备不可用未报 DeviceLost: code=" + std::to_string(static_cast<int>(st1.code));
        }
        rt::BatchId id2 = 0xDEADull;
        const rt::Status st2 = badQueues.submitBatch(1, good, id2, "h05.submit.selftest");
        if (ok && (st2.code != rt::Status::Code::DeviceLost || id2 != 0)) {
            ok = false;
            why = "设备不可用批提交未报 DeviceLost: code=" +
                  std::to_string(static_cast<int>(st2.code));
        }
    }
    // 成功提交后 wait/forget 语义基本闭合（这一条只证明 good 批本身能跑）。
    if (ok) {
        rt::BatchId id = 0;
        const rt::Status st = fx.queues.submitBatch(1, good, id, "h05.submit.selftest");
        if (st.code != rt::Status::Code::Ok || id == 0) {
            ok = false;
            why = "合法批提交失败: " + st.message;
        } else {
            rt::BatchInfo info;
            const rt::Status ws = fx.queues.wait(id, 60000, info);
            if (ws.code != rt::Status::Code::Ok || !info.finished ||
                info.state != rt::BatchState::Completed) {
                ok = false;
                why = "合法批 wait 失败或状态不对";
            }
            fx.queues.forget(id, "h05.submit.selftest");
        }
    }
    releaseIds(fx.pool, {a});
    report("submit_batch_validation", ok, why);
}

// ---- 用例 2：绑定复用关 vs 开（同一缓冲被批内全部命令引用）----

void test_submit_batch_binding_reuse() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    rt::Kernel addKernel;
    const rt::Status ks =
        fx.cache.get(kH05TestMsl, "h05_test_add", rt::CompileOptions{}, addKernel);
    if (ks.code != rt::Status::Code::Ok) {
        report("submit_batch_binding_reuse", false, "编译测试内核失败: " + ks.message);
        return;
    }
    const std::uint32_t n = 200;
    std::vector<float> init(n);
    for (std::uint32_t i = 0; i < n; ++i) init[i] = static_cast<float>(i) * 0.5f;
    rt::BufferId a = 0, b = 0;
    float *ap = nullptr, *bp = nullptr;
    if (!allocFloatsCopy(fx.pool, init, a, ap, why) ||
        !allocFloatsCopy(fx.pool, init, b, bp, why)) {
        releaseIds(fx.pool, {a, b});
        report("submit_batch_binding_reuse", false, why);
        return;
    }
    const int kCmds = 8;
    // 开态（绑定复用开）：一个 submitBatch，8 条在 A 上原地加 1（每条 x == y == a；
    // 整批 a 只向 BufferPool 绑一次，Access 取并成 ReadWrite），批内 RAW/WAR 按
    // 命令顺序串行。既有单条 submit 会以「同一提交内同块绑两次」拒收 x == y，
    // 绑定复用正是让这种原地链在一个批次里只占一条在途条目。
    std::vector<rt::BatchCommand> cmds;
    for (int i = 0; i < kCmds; ++i) cmds.push_back(makeOp(addKernel, a, a, n, 1.0f));
    const rt::BufferStats before = fx.pool.stats();
    rt::BatchId id = 0;
    rt::Status st = fx.queues.submitBatch(1, cmds, id, "h05.submit.selftest");
    if (st.code != rt::Status::Code::Ok) {
        ok = false;
        why = "submitBatch 失败: " + st.message;
    }
    rt::BatchInfo info;
    if (ok) {
        st = fx.queues.wait(id, 60000, info);
        if (st.code != rt::Status::Code::Ok) {
            ok = false;
            why = "wait 失败: " + st.message;
        }
    }
    if (ok) {
        if (!info.finished || info.state != rt::BatchState::Completed || info.id != id) {
            ok = false;
            why = "BatchInfo 字段不符（finished/state/id）";
        } else if (!(info.gpuStart > 0.0 && info.gpuEnd >= info.gpuStart)) {
            ok = false;
            why = "GPU 时间戳不合理";
        }
    }
    if (ok) {
        const rt::BufferStats mid = fx.pool.stats();
        if (mid.inFlightCount != 0 || mid.liveCount != before.liveCount ||
            mid.liveBytes != before.liveBytes) {
            ok = false;
            why = "批完成后池在途/live 未回到基线";
        }
        rt::BatchInfo again;
        if (ok && fx.queues.batchInfo(id, again).code != rt::Status::Code::Ok) {
            ok = false;
            why = "batchInfo 失败";
        }
        if (ok && fx.queues.forget(id, "h05.submit.selftest").code != rt::Status::Code::Ok) {
            ok = false;
            why = "forget 失败";
        }
        if (ok && fx.queues.batchInfo(id, again).code != rt::Status::Code::NotFound) {
            ok = false;
            why = "forget 后 batchInfo 未返回 NotFound";
        }
    }
    std::vector<float> batchOut;
    if (ok) batchOut = readFloats(ap, n);
    // 关态（绑定复用关 = 逐条 submit+wait，每条各自向池绑定 x/y、无共享绑定）：
    // 同一算术用 A/B ping-pong 表达（A→B、B→A 交替 8 次），末值落在 A。
    if (ok) {
        std::memcpy(ap, init.data(), init.size() * sizeof(float));
        std::memcpy(bp, init.data(), init.size() * sizeof(float));
        for (int i = 0; i < kCmds && ok; ++i) {
            const bool fromA = (i % 2) == 0;
            const rt::BatchCommand c = makeOp(addKernel, fromA ? a : b, fromA ? b : a, n, 1.0f);
            rt::BatchId bid = 0;
            rt::Status s = submitSingle(fx, c, bid);
            if (s.code == rt::Status::Code::Ok) s = fx.queues.wait(bid, 60000, info);
            if (s.code != rt::Status::Code::Ok) {
                ok = false;
                why = "逐条路径失败: " + s.message;
                break;
            }
            fx.queues.forget(bid, "h05.submit.selftest");
        }
    }
    std::vector<float> seqOut;
    if (ok) seqOut = readFloats(ap, n);
    if (ok) {
        std::vector<float> expect(n);
        for (std::uint32_t i = 0; i < n; ++i) expect[i] = init[i] + static_cast<float>(kCmds);
        if (!sameFloatBits(batchOut, seqOut, why, "合批(绑定复用开) vs 逐条(各自绑定)")) ok = false;
        if (ok && !sameFloatBits(batchOut, expect, why, "合批 vs CPU 期望")) ok = false;
    }
    releaseIds(fx.pool, {a, b});
    report("submit_batch_binding_reuse", ok, why);
}

// ---- 用例 3：多缓冲 ping-pong 链（add/mul 混编；RAW/WAR 跨命令）----

void test_submit_batch_multibuffer() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    rt::Kernel addKernel, mulKernel;
    rt::Status ks = fx.cache.get(kH05TestMsl, "h05_test_add", rt::CompileOptions{}, addKernel);
    if (ks.code == rt::Status::Code::Ok) {
        ks = fx.cache.get(kH05TestMsl, "h05_test_mul", rt::CompileOptions{}, mulKernel);
    }
    if (ks.code != rt::Status::Code::Ok) {
        report("submit_batch_multibuffer", false, "编译测试内核失败: " + ks.message);
        return;
    }
    const std::uint32_t n = 97;
    std::vector<float> initA(n), initB(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        initA[i] = static_cast<float>(i) * 0.25f - 3.0f;
        initB[i] = static_cast<float>(n - i) * 0.125f;
    }
    rt::BufferId a = 0, b = 0;
    float *ap = nullptr, *bp = nullptr;
    if (!allocFloatsCopy(fx.pool, initA, a, ap, why) ||
        !allocFloatsCopy(fx.pool, initB, b, bp, why)) {
        releaseIds(fx.pool, {a, b});
        report("submit_batch_multibuffer", false, why);
        return;
    }
    // 链：A→B add 1.5；B→A mul 2；A→B add 0.25；B→A mul 0.5；A→B add 2.0；
    //     B→A mul 2；A→B mul 1.5；B→A add 1.0（8 条，混合两种内核，A/B 反复换角色）。
    struct Step {
        int kind;  // 0 = add, 1 = mul
        bool fromA;
        float val;
    };
    const Step steps[8] = {
        {0, true, 1.5f}, {1, false, 2.0f}, {0, true, 0.25f}, {1, false, 0.5f},
        {0, true, 2.0f}, {1, false, 2.0f}, {1, true, 1.5f}, {0, false, 1.0f},
    };
    std::vector<rt::BatchCommand> cmds;
    for (const Step& s : steps) {
        const rt::Kernel& k = (s.kind == 0) ? addKernel : mulKernel;
        cmds.push_back(makeOp(k, s.fromA ? a : b, s.fromA ? b : a, n, s.val));
    }
    auto expectCpu = [&](std::vector<float>& outA, std::vector<float>& outB) {
        outA = initA;
        outB = initB;
        for (const Step& s : steps) {
            const std::vector<float>& src = s.fromA ? outA : outB;
            std::vector<float>& dst = s.fromA ? outB : outA;
            for (std::uint32_t i = 0; i < n; ++i) {
                dst[i] = (s.kind == 0) ? (src[i] + s.val) : (src[i] * s.val);
            }
        }
    };
    std::vector<float> cpuA, cpuB;
    expectCpu(cpuA, cpuB);

    rt::BatchId id = 0;
    rt::Status st = fx.queues.submitBatch(1, cmds, id, "h05.submit.selftest");
    rt::BatchInfo info;
    if (st.code == rt::Status::Code::Ok) st = fx.queues.wait(id, 60000, info);
    if (st.code != rt::Status::Code::Ok) {
        ok = false;
        why = "submitBatch/wait 失败: " + st.message;
    } else {
        fx.queues.forget(id, "h05.submit.selftest");
    }
    std::vector<float> batchA, batchB;
    if (ok) {
        batchA = readFloats(ap, n);
        batchB = readFloats(bp, n);
        if (!sameFloatBits(batchA, cpuA, why, "A 合批 vs CPU")) ok = false;
        if (ok && !sameFloatBits(batchB, cpuB, why, "B 合批 vs CPU")) ok = false;
    }
    // 同一链逐条 submit+wait 再跑一遍，逐位对拍。
    if (ok) {
        std::memcpy(ap, initA.data(), initA.size() * sizeof(float));
        std::memcpy(bp, initB.data(), initB.size() * sizeof(float));
        for (const Step& s : steps) {
            const rt::BatchCommand c =
                makeOp((s.kind == 0) ? addKernel : mulKernel, s.fromA ? a : b, s.fromA ? b : a, n,
                       s.val);
            rt::BatchId bid = 0;
            rt::Status ss = submitSingle(fx, c, bid);
            if (ss.code == rt::Status::Code::Ok) ss = fx.queues.wait(bid, 60000, info);
            if (ss.code != rt::Status::Code::Ok) {
                ok = false;
                why = "逐条路径失败: " + ss.message;
                break;
            }
            fx.queues.forget(bid, "h05.submit.selftest");
        }
        if (ok) {
            const std::vector<float> seqA = readFloats(ap, n);
            const std::vector<float> seqB = readFloats(bp, n);
            if (!sameFloatBits(batchA, seqA, why, "A 合批 vs 逐条")) ok = false;
            if (ok && !sameFloatBits(batchB, seqB, why, "B 合批 vs 逐条")) ok = false;
        }
    }
    releaseIds(fx.pool, {a, b});
    report("submit_batch_multibuffer", ok, why);
}

// ---- 用例 4：cancel 语义（批次记录状态机沿用 E02）----

void test_submit_batch_cancel() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    rt::Kernel spinKernel;
    rt::Status ks =
        fx.cache.get(kH05TestMsl, "h05_test_spin", rt::CompileOptions{}, spinKernel);
    if (ks.code != rt::Status::Code::Ok) {
        report("submit_batch_cancel", false, "编译测试内核失败: " + ks.message);
        return;
    }
    rt::BufferId out = 0;
    void* outp = nullptr;
    if (!allocRaw(fx.pool, 64, out, outp, why)) {
        report("submit_batch_cancel", false, why);
        return;
    }
    rt::BatchCommand spin;
    spin.kernel = spinKernel;
    spin.args.push_back(bufArg(out, rt::Access::ReadWrite));
    rt::KernelArgDesc bp;
    bp.kind = rt::KernelArgDesc::Kind::ConstBytes;
    bp.byteLen = 4;
    spin.args.push_back(bp);
    const std::uint32_t iters = 20000000u;  // 串行依赖循环（~几十 ms，制造在途窗口）
    unsigned char bytes[4];
    std::memcpy(bytes, &iters, sizeof(iters));
    spin.constBytes.assign(bytes, bytes + 4);
    spin.dispatch.groupsPerGrid[0] = 1;
    spin.dispatch.groupsPerGrid[1] = 1;
    spin.dispatch.groupsPerGrid[2] = 1;
    spin.dispatch.threadsPerGroup[0] = 1;
    spin.dispatch.threadsPerGroup[1] = 1;
    spin.dispatch.threadsPerGroup[2] = 1;

    const std::vector<rt::BatchCommand> cmds = {spin};
    rt::BatchId id = 0;
    rt::Status st = fx.queues.submitBatch(1, cmds, id, "h05.submit.selftest");
    if (st.code != rt::Status::Code::Ok) {
        ok = false;
        why = "submitBatch 失败: " + st.message;
    }
    rt::Status cs;
    if (ok) {
        cs = fx.queues.cancel(id, "h05.submit.selftest");
        if (cs.code != rt::Status::Code::Ok && cs.code != rt::Status::Code::Cancelled) {
            ok = false;
            why = "cancel 返回非预期 code=" + std::to_string(static_cast<int>(cs.code));
        }
    }
    rt::BatchInfo info;
    if (ok) {
        st = fx.queues.wait(id, 60000, info);
        if (cs.code == rt::Status::Code::Ok) {
            // 在途取消成功：真实完成后 wait 报 Cancelled，状态粘住 Cancelled。
            if (st.code != rt::Status::Code::Cancelled ||
                info.state != rt::BatchState::Cancelled || !info.finished) {
                ok = false;
                why = "在途取消后 wait 应为 Cancelled";
            }
        } else {
            // 取消时批次已完成：cancel 无操作（返 Cancelled 码），wait 为 Ok。
            if (st.code != rt::Status::Code::Ok ||
                info.state != rt::BatchState::Completed) {
                ok = false;
                why = "已完成批 cancel 无操作后 wait 应为 Ok";
            }
        }
    }
    if (ok && fx.queues.forget(id, "h05.submit.selftest").code != rt::Status::Code::Ok) {
        ok = false;
        why = "cancel 后 forget 失败";
    }
    releaseIds(fx.pool, {out});
    report("submit_batch_cancel", ok, why);
}

// ---- Q4_K 权重构造（照 tests/engine/qwen4exp_moe_pack_test.cpp）----

std::uint32_t q4kRowStride(std::uint32_t inDim) { return ((inDim + 255u) / 256u) * 144u; }
// 精确整数权重 q(e, r, i) ∈ [0, 15]；块 d=1.0（fp16 0x3C00）、dmin=0、sc=1、m=0
// → 反量化值 = q（无舍入）。in_dim 必须是 256 的倍数。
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
                    blk[4u + j] = 1u;
                    blk[12u + j] = 1u;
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

std::vector<std::uint8_t> makeRandom3D(std::uint32_t inDim, std::uint32_t outDim,
                                       std::uint32_t nExpert, std::uint32_t seed) {
    static const std::uint16_t kFiniteF16[] = {0x0000, 0x3400, 0x3800, 0x3C00, 0x3E00, 0x4000,
                                               0x4200, 0xB400, 0xB800, 0xBC00};
    const std::uint32_t stride = q4kRowStride(inDim);
    const std::uint32_t blocks = (inDim + 255u) / 256u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(nExpert) * outDim * stride, 0u);
    std::uint32_t s = seed;
    const std::size_t nBlocks = static_cast<std::size_t>(nExpert) * outDim * blocks;
    for (std::size_t bi = 0; bi < nBlocks; ++bi) {
        std::uint8_t* blk = buf.data() + bi * 144u;
        const std::uint16_t d =
            kFiniteF16[lcgNext(s) % (sizeof(kFiniteF16) / sizeof(kFiniteF16[0]))];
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

float exactDot(std::uint32_t e, std::uint32_t r, std::uint32_t inDim, const float* x) {
    std::int64_t sum = 0;
    for (std::uint32_t i = 0; i < inDim; ++i) {
        sum += static_cast<std::int64_t>(exactQ(e, r, i)) * static_cast<std::int64_t>(x[i]);
    }
    return static_cast<float>(sum);
}

std::vector<std::uint32_t> makeIds(std::uint32_t tokens, std::uint32_t nUsed,
                                   std::uint32_t nExpert, std::uint32_t seed) {
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(tokens) * nUsed);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = lcgNext(s) % nExpert;
    }
    if (ids.size() >= 8) {
        // 边界专家号 + 重复 id（同一专家切片被同一批内多个 slot 共享读取）。
        ids[0] = 255;
        ids[1] = 0;
        ids[2] = 1;
        ids[3] = 254;
        ids[4] = 255;
        ids[5] = 0;
    }
    return ids;
}

// 用例 5：合批 vs 逐条（MoE mul_mat_id，多 token × 多专家合成输入，逐位）。
void test_mul_mat_id_h05_bitwise() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    const std::uint32_t inDim = 512, outDim = 8, nExpert = 256;
    const std::vector<std::uint8_t> wExact = makeExact3D(inDim, outDim, nExpert);
    const std::vector<std::uint8_t> wRandom = makeRandom3D(inDim, outDim, nExpert, 0x1234u);
    std::vector<float> yHost;
    // 五态环境（H05/H02 组合）：0=未设 1="0" 2="1"。
    struct EnvState {
        const char* h05;
        const char* h02;
        const char* label;
    };
    const EnvState states[6] = {
        {nullptr, nullptr, "H05未设/H02未设（= 现 main 路径）"},
        {"0", "0", "H05=0/H02=0"},
        {nullptr, "1", "H05未设/H02=1"},
        {"1", nullptr, "H05=1/H02未设"},
        {"1", "0", "H05=1/H02=0"},
        {"1", "1", "H05=1/H02=1"},
    };
    struct SubCase {
        const char* name;
        bool exact;
        std::uint32_t tokens;
        std::uint32_t nUsed;
        std::uint32_t xUsed;
    };
    const SubCase cases[] = {
        {"exact T=1 n_used=8 x_used=1", true, 1, 8, 1},
        {"exact T=4 n_used=8 x_used=n_used", true, 4, 8, 8},
        {"exact T=17 n_used=8 x_used=1", true, 17, 8, 1},
        {"exact T=17 n_used=8 x_used=n_used", true, 17, 8, 8},
        {"exact T=65 n_used=8 x_used=1（520 slot 跨批上限分块）", true, 65, 8, 1},
        {"random T=17 n_used=8 x_used=1", false, 17, 8, 1},
        {"random T=17 n_used=8 x_used=n_used", false, 17, 8, 8},
    };
    EnvVarGuard g05("QWEN4EXP_H05_BATCH");
    EnvVarGuard g02("QWEN4EXP_H02_PACK");
    for (const SubCase& sc : cases) {
        if (!ok) break;
        const std::vector<std::uint8_t>& wData = sc.exact ? wExact : wRandom;
        const std::uint32_t xRows = sc.tokens * sc.xUsed;
        std::vector<float> xData(static_cast<std::size_t>(xRows) * inDim);
        for (std::uint32_t r = 0; r < xRows; ++r) {
            const std::vector<float> row = makeIntX(r, inDim);
            std::memcpy(xData.data() + static_cast<std::size_t>(r) * inDim, row.data(),
                        row.size() * sizeof(float));
        }
        const std::vector<std::uint32_t> ids = makeIds(sc.tokens, sc.nUsed, nExpert, 0xBEEFu);
        const std::size_t outFloats = static_cast<std::size_t>(sc.tokens) * sc.nUsed * outDim;
        rt::BufferId wId = 0, xId = 0, yId = 0;
        void* hw = nullptr;
        void* hyVoid = nullptr;
        float* hx = nullptr;
        if (!allocBytesCopy(fx.pool, wData, wId, hw, why) ||
            !allocFloatsCopy(fx.pool, xData, xId, hx, why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(outFloats * sizeof(float)), yId, hyVoid,
                      why)) {
            releaseIds(fx.pool, {wId, xId, yId});
            ok = false;
            break;
        }
        const float* hy = static_cast<const float*>(hyVoid);
        std::vector<std::vector<float>> results;
        for (const EnvState& es : states) {
            g05.set(es.h05);
            g02.set(es.h02);
            const rt::BufferStats before = fx.pool.stats();
            const rt::Status st = rt::mul_mat_id_q4_k(
                fx.cache, fx.queues, fx.pool, wId, xId, yId, ids.data(), inDim, outDim, nExpert,
                sc.nUsed, sc.tokens, sc.xUsed, "h05.submit.selftest");
            if (st.code != rt::Status::Code::Ok) {
                ok = false;
                why = std::string(sc.name) + " @ " + es.label + ": mul_mat_id 失败: " +
                      st.message;
                break;
            }
            const rt::BufferStats after = fx.pool.stats();
            if (after.inFlightCount != 0 || after.liveCount != before.liveCount ||
                after.liveBytes != before.liveBytes) {
                ok = false;
                why = std::string(sc.name) + " @ " + es.label + ": 调用后池 live/in-flight 未回基线";
                break;
            }
            // B2 峰值：H05 开时临时缓冲 = 2 × min(slots, 512) 块（页对齐）；记录不超界。
            if (es.h05 != nullptr && es.h05[0] == '1') {
                const rt::Bytes align = fx.pool.usableAlignment();
                const std::uint64_t slots = static_cast<std::uint64_t>(sc.tokens) * sc.nUsed;
                const std::uint64_t chunkSlots = std::min<std::uint64_t>(slots, 512);
                const rt::Bytes bound = before.liveBytes + 2 * chunkSlots * align;
                if (after.peakBytes > std::max(before.peakBytes, bound)) {
                    ok = false;
                    why = std::string(sc.name) + ": 临时缓冲峰值超上界";
                    break;
                }
                if (sc.tokens == 65 && std::string(es.label) == "H05=1/H02未设") {
                    // 峰值证据（B2）：临时缓冲 = 2 × min(slots, 512) 块，页对齐。
                    std::printf("[h05_submit_selftest] info T=65 slots=%llu peak_live_delta_bytes=%llu "
                                "(2*512*align=%llu)\n",
                                static_cast<unsigned long long>(slots),
                                static_cast<unsigned long long>(after.peakBytes - before.liveBytes),
                                static_cast<unsigned long long>(2 * chunkSlots * align));
                }
            }
            results.emplace_back(hy, hy + outFloats);
        }
        g05.set(nullptr);
        g02.set(nullptr);
        if (ok) {
            for (std::size_t si = 1; si < results.size(); ++si) {
                if (!sameFloatBits(results[0], results[si], why,
                                   (std::string(sc.name) + " 态0 vs " + states[si].label).c_str())) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok && sc.exact) {
            std::vector<float> ref(outFloats, 0.0f);
            for (std::uint32_t t = 0; t < sc.tokens; ++t) {
                for (std::uint32_t k = 0; k < sc.nUsed; ++k) {
                    const std::size_t slot = static_cast<std::size_t>(t) * sc.nUsed + k;
                    const std::uint32_t e = ids[slot];
                    const std::uint32_t rowIdx = t * sc.xUsed + (sc.xUsed == 1u ? 0u : k);
                    const float* xrow = xData.data() + static_cast<std::size_t>(rowIdx) * inDim;
                    for (std::uint32_t o = 0; o < outDim; ++o) {
                        ref[slot * outDim + o] = exactDot(e, o, inDim, xrow);
                    }
                }
            }
            if (!sameFloatBits(results[0], ref, why,
                               (std::string(sc.name) + " vs CPU 精确参考").c_str())) {
                ok = false;
            }
        }
        releaseIds(fx.pool, {wId, xId, yId});
    }
    report("mul_mat_id_h05_bitwise", ok, why);
}

// 用例 6：H05 开态提交前拒收与关态同口径。
void test_mul_mat_id_h05_arguments() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    const std::uint32_t inDim = 512, outDim = 8, nExpert = 16;
    const std::vector<std::uint8_t> wData = makeExact3D(inDim, outDim, nExpert);
    std::vector<float> xData = makeIntX(0, inDim);
    rt::BufferId wId = 0, xId = 0, yId = 0;
    void *hw = nullptr, *hy = nullptr;
    float* hx = nullptr;
    if (!allocBytesCopy(fx.pool, wData, wId, hw, why) ||
        !allocFloatsCopy(fx.pool, xData, xId, hx, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(outDim * sizeof(float)), yId, hy, why)) {
        releaseIds(fx.pool, {wId, xId, yId});
        report("mul_mat_id_h05_arguments", false, why);
        return;
    }
    EnvVarGuard g05("QWEN4EXP_H05_BATCH");
    g05.set("1");
    std::vector<std::uint32_t> idsGood(8, 3);
    std::vector<std::uint32_t> idsBad(8, 3);
    idsBad[5] = nExpert;  // 越界
    struct Bad {
        const char* name;
        const std::uint32_t* ids;
        rt::BufferId w;
        rt::BufferId x;
        rt::BufferId y;
        std::uint32_t nTokens;
        std::uint32_t xUsed;
    };
    const Bad bads[] = {
        {"ids null", nullptr, wId, xId, yId, 1, 1},
        {"id 越界", idsBad.data(), wId, xId, yId, 1, 1},
        {"n_tokens=0", idsGood.data(), wId, xId, yId, 0, 1},
        {"x_used 非法", idsGood.data(), wId, xId, yId, 1, 3},
        {"w==x", idsGood.data(), xId, xId, yId, 1, 1},
        {"x==y", idsGood.data(), wId, xId, xId, 1, 1},
    };
    for (const Bad& b : bads) {
        if (!ok) break;
        const rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, b.w, b.x, b.y,
                                                  b.ids, inDim, outDim, nExpert, 8, b.nTokens,
                                                  b.xUsed, "h05.submit.selftest");
        if (st.code != rt::Status::Code::InvalidArgument || st.stage != "queue") {
            ok = false;
            why = std::string(b.name) + ": 期望 InvalidArgument(stage=queue)，实际 code=" +
                  std::to_string(static_cast<int>(st.code)) + " msg=" + st.message;
        }
    }
    g05.set(nullptr);
    releaseIds(fx.pool, {wId, xId, yId});
    report("mul_mat_id_h05_arguments", ok, why);
}

// ---- 用例 7/8：rope_batch vs rt::rope 逐位；提交前拒收 ----

rt::RopeParams makeRopeParamsTest(std::uint32_t nHeads, std::uint32_t headDim,
                                  std::uint32_t nDimsRot, double freqBase,
                                  const std::array<std::uint32_t, 4>& sections,
                                  std::uint32_t pos) {
    rt::RopeParams p;
    p.n_heads = nHeads;
    p.head_dim = headDim;
    p.n_dims_rot = nDimsRot;
    p.freq_base = freqBase;
    p.sections = sections;
    p.pos = {pos, pos, pos, pos};
    return p;
}

std::vector<float> makeRopeInput(std::size_t floats, std::uint32_t seed) {
    std::vector<float> v(floats);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < floats; ++i) {
        const int r = static_cast<int>(lcgNext(s) % 4001u) - 2000;
        v[i] = static_cast<float>(r) / 1000.0f;
    }
    if (floats > 2) {
        v[0] = 0.0f;
        v[1] = -1.0f;
    }
    return v;
}

void test_rope_batch_bitwise() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    const double kFreqBase = 10000000.0;
    const std::array<std::uint32_t, 4> kSections = {11, 11, 10, 0};
    struct Cfg {
        const char* name;
        std::uint32_t headsPerRow;
        std::uint32_t headDim;
        std::uint32_t nDimsRot;
        double freqBase;
        std::array<std::uint32_t, 4> sections;
        std::uint32_t nRows;
        std::uint32_t pos0;
        std::uint32_t posStep;
        std::uint32_t seed;
    };
    const Cfg cfgs[] = {
        // pooled rope 形状：每块 1 个头，head_dim=128，位置 b·ratio。
        {"pooled n_rows=1 pos0=0 step=4", 1, 128, 64, kFreqBase, kSections, 1, 0, 4, 11},
        {"pooled n_rows=31 pos0=0 step=4", 1, 128, 64, kFreqBase, kSections, 31, 0, 4, 12},
        {"pooled n_rows=33 pos0=0 step=4", 1, 128, 64, kFreqBase, kSections, 33, 0, 4, 13},
        // q rope 形状：8 头/row、head_dim=256（rt::rope 上限 8×256=2048 ≤ 2049）。
        {"q n_rows=1 heads=8 pos0=100 step=1", 8, 256, 64, kFreqBase, kSections, 1, 100, 1, 21},
        {"q n_rows=5 heads=8 pos0=100 step=1", 8, 256, 64, kFreqBase, kSections, 5, 100, 1, 22},
        {"q n_rows=17 heads=8 pos0=100 step=1", 8, 256, 64, kFreqBase, kSections, 17, 100, 1,
         23},
        // k rope 形状：2 头/row。
        {"k n_rows=17 heads=2 pos0=3 step=1", 2, 256, 64, kFreqBase, kSections, 17, 3, 1, 31},
        // idxq rope 形状：4 头/row、head_dim=128。
        {"idxq n_rows=17 heads=4 hd=128 pos0=0 step=1", 4, 128, 64, kFreqBase, kSections, 17, 0,
         1, 41},
        // 小 head_dim（stride = head_dim < 256 分支）+ 小 n_dims_rot。
        {"small hd=64 ndr=32 heads=3 n_rows=9", 3, 64, 32, 500000.0, {6, 5, 5, 0}, 9, 7, 2, 51},
    };
    for (const Cfg& c : cfgs) {
        if (!ok) break;
        const std::size_t rowFloats =
            static_cast<std::size_t>(c.headsPerRow) * c.headDim;
        const std::size_t totalFloats = rowFloats * c.nRows;
        const std::vector<float> xData = makeRopeInput(totalFloats, c.seed);
        rt::BufferId xId = 0, yId = 0, rxId = 0, ryId = 0;
        float* hx = nullptr;
        void *hy = nullptr, *hrx = nullptr, *hry = nullptr;
        if (!allocFloatsCopy(fx.pool, xData, xId, hx, why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(totalFloats * sizeof(float)), yId, hy,
                      why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(rowFloats * sizeof(float)), rxId, hrx,
                      why) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(rowFloats * sizeof(float)), ryId, hry,
                      why)) {
            releaseIds(fx.pool, {xId, yId, rxId, ryId});
            ok = false;
            break;
        }
        // 合批：一次 dispatch 覆盖全部 row。
        rt::RopeBatchParams bp;
        bp.n_heads_per_row = c.headsPerRow;
        bp.head_dim = c.headDim;
        bp.n_dims_rot = c.nDimsRot;
        bp.freq_base = c.freqBase;
        bp.sections = c.sections;
        bp.pos0 = c.pos0;
        bp.pos_step = c.posStep;
        const rt::Status st =
            rt::rope_batch(fx.cache, fx.queues, xId, yId, bp, c.nRows, "h05.submit.selftest");
        if (st.code != rt::Status::Code::Ok) {
            ok = false;
            why = std::string(c.name) + ": rope_batch 失败: " + st.message;
            releaseIds(fx.pool, {xId, yId, rxId, ryId});
            break;
        }
        const std::vector<float> batchOut(static_cast<const float*>(hy),
                                          static_cast<const float*>(hy) + totalFloats);
        // 逐 row 参考：rt::rope（E04 既有内核）。
        std::vector<float> ref(totalFloats);
        for (std::uint32_t r = 0; r < c.nRows && ok; ++r) {
            std::memcpy(hrx,
                        xData.data() + static_cast<std::size_t>(r) * rowFloats,
                        rowFloats * sizeof(float));
            const rt::RopeParams rp = makeRopeParamsTest(c.headsPerRow, c.headDim, c.nDimsRot,
                                                         c.freqBase, c.sections,
                                                         c.pos0 + r * c.posStep);
            const rt::Status rs = rt::rope(fx.cache, fx.queues, rxId, ryId, rp,
                                           "h05.submit.selftest");
            if (rs.code != rt::Status::Code::Ok) {
                ok = false;
                why = std::string(c.name) + ": 参考 rt::rope 失败: " + rs.message;
                break;
            }
            std::memcpy(ref.data() + static_cast<std::size_t>(r) * rowFloats, hry,
                        rowFloats * sizeof(float));
        }
        if (ok && !sameFloatBits(batchOut, ref, why, c.name)) ok = false;
        releaseIds(fx.pool, {xId, yId, rxId, ryId});
    }
    report("rope_batch_bitwise", ok, why);
}

void test_rope_batch_arguments() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    rt::BufferId xId = 0, yId = 0;
    void *hx = nullptr, *hy = nullptr;
    if (!allocRaw(fx.pool, 4096, xId, hx, why) || !allocRaw(fx.pool, 4096, yId, hy, why)) {
        releaseIds(fx.pool, {xId, yId});
        report("rope_batch_arguments", false, why);
        return;
    }
    rt::RopeBatchParams good;
    good.n_heads_per_row = 2;
    good.head_dim = 128;
    good.n_dims_rot = 64;
    good.freq_base = 10000000.0;
    good.sections = {11, 11, 10, 0};
    good.pos0 = 0;
    good.pos_step = 1;
    struct Bad {
        const char* name;
        rt::RopeBatchParams p;
        std::uint32_t nRows;
        bool alias;
    };
    const Bad bads[] = {
        {"n_rows=0", good, 0, false},
        {"n_heads_per_row=0", [&] {
             rt::RopeBatchParams p = good;
             p.n_heads_per_row = 0;
             return p;
         }(), 2, false},
        {"head_dim=0", [&] {
             rt::RopeBatchParams p = good;
             p.head_dim = 0;
             return p;
         }(), 2, false},
        {"head_dim=257", [&] {
             rt::RopeBatchParams p = good;
             p.head_dim = 257;
             return p;
         }(), 2, false},
        {"n_dims_rot=1", [&] {
             rt::RopeBatchParams p = good;
             p.n_dims_rot = 1;
             return p;
         }(), 2, false},
        {"n_dims_rot odd", [&] {
             rt::RopeBatchParams p = good;
             p.n_dims_rot = 63;
             return p;
         }(), 2, false},
        {"n_dims_rot > head_dim", [&] {
             rt::RopeBatchParams p = good;
             p.head_dim = 32;
             p.n_dims_rot = 64;
             return p;
         }(), 2, false},
        {"sections sum mismatch", [&] {
             rt::RopeBatchParams p = good;
             p.sections = {11, 11, 9, 0};
             return p;
         }(), 2, false},
        {"freq_base=0", [&] {
             rt::RopeBatchParams p = good;
             p.freq_base = 0.0;
             return p;
         }(), 2, false},
        {"freq_base=-1", [&] {
             rt::RopeBatchParams p = good;
             p.freq_base = -1.0;
             return p;
         }(), 2, false},
        {"freq_base=inf", [&] {
             rt::RopeBatchParams p = good;
             p.freq_base = std::numeric_limits<double>::infinity();
             return p;
         }(), 2, false},
        {"pos0 > 2^24", [&] {
             rt::RopeBatchParams p = good;
             p.pos0 = (1u << 24) + 1u;
             return p;
         }(), 2, false},
        {"pos0+(n_rows-1)*step > 2^24", [&] {
             rt::RopeBatchParams p = good;
             p.pos0 = 1u << 24;
             p.pos_step = 1;
             return p;
         }(), 2, false},
        {"x == y", good, 2, true},
    };
    const rt::BufferStats before = fx.pool.stats();
    for (const Bad& b : bads) {
        if (!ok) break;
        const rt::Status st = rt::rope_batch(fx.cache, fx.queues, xId, b.alias ? xId : yId, b.p,
                                             b.nRows, "h05.submit.selftest");
        if (st.code != rt::Status::Code::InvalidArgument || st.stage != "queue") {
            ok = false;
            why = std::string(b.name) + ": 期望 InvalidArgument(stage=queue)，实际 code=" +
                  std::to_string(static_cast<int>(st.code)) + " msg=" + st.message;
        }
    }
    if (ok && !statsEqual(before, fx.pool.stats())) {
        ok = false;
        why = "被拒 rope_batch 改动了缓冲池计数";
    }
    releaseIds(fx.pool, {xId, yId});
    report("rope_batch_arguments", ok, why);
}

// ---- 用例 4b：失败语义（N2）——合成 GPU 失败下的批次状态与在途释放 ----

void test_submit_batch_failed_completion() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    rt::Kernel addKernel;
    const rt::Status ks =
        fx.cache.get(kH05TestMsl, "h05_test_add", rt::CompileOptions{}, addKernel);
    if (ks.code != rt::Status::Code::Ok) {
        report("submit_batch_failed_completion", false, "编译测试内核失败: " + ks.message);
        return;
    }
    const std::uint32_t n = 64;
    std::vector<float> init(n, 1.0f);
    rt::BufferId a = 0;
    float* ap = nullptr;
    if (!allocFloatsCopy(fx.pool, init, a, ap, why)) {
        report("submit_batch_failed_completion", false, why);
        return;
    }
    std::vector<rt::BatchCommand> cmds = {makeOp(addKernel, a, a, n, 1.0f)};
    struct TransformCleanup {
        rt::QueueSet& q;
        ~TransformCleanup() { rt::test_support_access::setQueueCompletionTransform(q, {}); }
    } cleanup{fx.queues};

    // 子例 1：合成「GPU 执行失败」——rawStatus=1（Error）、errorCode=0 → classify
    // 判 Internal（不可重试）。真实回调链（块回收 → onDone → 置态）照常执行，
    // 只是完成事实被钩子替换。
    struct Synth {
        std::uint64_t errorCode;
        rt::Status::Code expectCode;
        bool expectRetryable;
        const char* name;
    };
    const Synth synths[2] = {
        {0, rt::Status::Code::Internal, false, "synthetic Internal failure"},
        {2, rt::Status::Code::Timeout, true, "synthetic Timeout (retryable) failure"},
    };
    for (const Synth& sy : synths) {
        if (!ok) break;
        rt::test_support_access::setQueueCompletionTransform(
            fx.queues, [err = sy.errorCode](const rt::Completion&) {
                rt::Completion c;
                c.completed = false;
                c.rawStatus = 1;  // MTLCommandBufferStatusError
                c.errorCode = err;
                return c;
            });
        const rt::BufferStats before = fx.pool.stats();
        rt::BatchId id = 0;
        rt::Status st = fx.queues.submitBatch(1, cmds, id, "h05.submit.selftest");
        if (st.code != rt::Status::Code::Ok || id == 0) {
            ok = false;
            why = std::string(sy.name) + ": submitBatch 失败: " + st.message;
            break;
        }
        rt::BatchInfo info;
        st = fx.queues.wait(id, 60000, info);
        if (st.code != sy.expectCode || st.stage != "queue" || st.object != id ||
            st.retryable() != sy.expectRetryable) {
            ok = false;
            why = std::string(sy.name) + ": wait 错误不符 code=" +
                  std::to_string(static_cast<int>(st.code)) + " stage=" + st.stage +
                  " object=" + std::to_string(st.object) + " retryable=" +
                  (st.retryable() ? "true" : "false");
            break;
        }
        if (!info.finished || info.state != rt::BatchState::Failed ||
            info.error.code != sy.expectCode || info.error.object != id) {
            ok = false;
            why = std::string(sy.name) + ": BatchInfo 失败态字段不符";
            break;
        }
        const rt::BufferStats after = fx.pool.stats();
        if (after.inFlightCount != 0 || after.liveCount != before.liveCount ||
            after.liveBytes != before.liveBytes) {
            ok = false;
            why = std::string(sy.name) + ": 失败批完成后在途绑定未释放";
            break;
        }
        if (fx.queues.forget(id, "h05.submit.selftest").code != rt::Status::Code::Ok) {
            ok = false;
            why = std::string(sy.name) + ": 失败批 forget 失败";
            break;
        }
        rt::BatchInfo again;
        if (fx.queues.batchInfo(id, again).code != rt::Status::Code::NotFound) {
            ok = false;
            why = std::string(sy.name) + ": forget 后 batchInfo 未返回 NotFound";
            break;
        }
    }
    // 注：失败批的输出缓冲（此处 a）按契约处于未定义部分写，调用方不得消费——
    // 本用例不读 a 的值（真实 GPU 命令可能已执行写盘，只是完成事实被合成失败）。
    releaseIds(fx.pool, {a});
    report("submit_batch_failed_completion", ok, why);
}

// ---- 用例 6b：大 prefill 的 grid.y 边界（N5）----

// 一条大 token 数 rope_batch 用例：totalHeads = nRows × headsPerRow > 65535（grid.y
// 上限），rope_batch 内部按头切块（每块 ≤65535）多命令同一批；逐位对照逐 row
// rt::rope（参考按 refChunkHeads ≤8 头/片调用，n_heads*head_dim ≤ 2049）。
bool runRopeLargeCase(const char* name, std::uint32_t headsPerRow, std::uint32_t headDim,
                      std::uint32_t nDimsRot, double freqBase,
                      const std::array<std::uint32_t, 4>& sections, std::uint32_t nRows,
                      std::uint32_t pos0, std::uint32_t posStep, std::uint32_t refChunkHeads,
                      std::uint32_t seed, std::string& why) {
    GpuFixture fx;
    const std::uint64_t totalHeads = static_cast<std::uint64_t>(nRows) * headsPerRow;
    const std::size_t rowFloats = static_cast<std::size_t>(headsPerRow) * headDim;
    const std::size_t totalFloats = rowFloats * nRows;
    const std::vector<float> xData = makeRopeInput(totalFloats, seed);
    rt::BufferId xId = 0, yId = 0, rxId = 0, ryId = 0;
    float* hx = nullptr;
    void *hy = nullptr, *hrx = nullptr, *hry = nullptr;
    if (!allocFloatsCopy(fx.pool, xData, xId, hx, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(totalFloats * sizeof(float)), yId, hy, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(static_cast<std::size_t>(refChunkHeads) *
                                                  headDim * sizeof(float)),
                  rxId, hrx, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(static_cast<std::size_t>(refChunkHeads) *
                                                  headDim * sizeof(float)),
                  ryId, hry, why)) {
        releaseIds(fx.pool, {xId, yId, rxId, ryId});
        why = std::string(name) + ": 分配失败";
        return false;
    }
    rt::RopeBatchParams bp;
    bp.n_heads_per_row = headsPerRow;
    bp.head_dim = headDim;
    bp.n_dims_rot = nDimsRot;
    bp.freq_base = freqBase;
    bp.sections = sections;
    bp.pos0 = pos0;
    bp.pos_step = posStep;
    const rt::Status st =
        rt::rope_batch(fx.cache, fx.queues, xId, yId, bp, nRows, "h05.submit.selftest");
    if (st.code != rt::Status::Code::Ok) {
        why = std::string(name) + ": rope_batch 失败: " + st.message;
        releaseIds(fx.pool, {xId, yId, rxId, ryId});
        return false;
    }
    const std::vector<float> batchOut(static_cast<const float*>(hy),
                                      static_cast<const float*>(hy) + totalFloats);
    // 逐 row 逐片参考（每片 ≤ refChunkHeads 个头）。
    const std::size_t chunkFloats = static_cast<std::size_t>(refChunkHeads) * headDim;
    std::vector<float> ref(totalFloats);
    for (std::uint32_t r = 0; r < nRows; ++r) {
        const std::uint32_t pos = pos0 + r * posStep;
        for (std::uint32_t h0 = 0; h0 < headsPerRow; h0 += refChunkHeads) {
            std::memcpy(hrx, xData.data() + static_cast<std::size_t>(r) * rowFloats +
                                 static_cast<std::size_t>(h0) * headDim,
                        chunkFloats * sizeof(float));
            const rt::RopeParams rp =
                makeRopeParamsTest(refChunkHeads, headDim, nDimsRot, freqBase, sections, pos);
            const rt::Status rs =
                rt::rope(fx.cache, fx.queues, rxId, ryId, rp, "h05.submit.selftest");
            if (rs.code != rt::Status::Code::Ok) {
                why = std::string(name) + ": 参考 rt::rope 失败: " + rs.message;
                releaseIds(fx.pool, {xId, yId, rxId, ryId});
                return false;
            }
            std::memcpy(ref.data() + static_cast<std::size_t>(r) * rowFloats +
                            static_cast<std::size_t>(h0) * headDim,
                        hry, chunkFloats * sizeof(float));
        }
    }
    const bool same = sameFloatBits(batchOut, ref, why, name);
    if (same) {
        std::printf("[h05_submit_selftest] info %s: totalHeads=%llu chunks=%llu bitwise=identical\n",
                    name, static_cast<unsigned long long>(totalHeads),
                    static_cast<unsigned long long>((totalHeads + 65534u) / 65535u));
    }
    releaseIds(fx.pool, {xId, yId, rxId, ryId});
    return same;
}

void test_rope_batch_large_prefill() {
    std::string why;
    bool ok = true;
    const double kFreqBase = 10000000.0;
    const std::array<std::uint32_t, 4> kSections = {11, 11, 10, 0};
    // q 形状（16 头 × hd=256）× 4097 行：totalHeads = 65552 = 65535 + 17（跨 grid.y
    // 上限；关态每 token 按 ≤8 头分片因此不触发，开态独有失败面）。
    if (ok && !runRopeLargeCase("rope_large_q_16x256_rows4097", 16, 256, 64, kFreqBase,
                                kSections, 4097, 0, 1, 8, 61, why)) {
        ok = false;
    }
    // 恰好越界 1 个头的边界：8 头 × hd=64 × 8192 行：totalHeads = 65536 = 65535 + 1。
    if (ok && !runRopeLargeCase("rope_large_boundary_8x64_rows8192", 8, 64, 32, 500000.0,
                                {6, 5, 5, 0}, 8192, 0, 1, 8, 62, why)) {
        ok = false;
    }
    report("rope_batch_large_prefill", ok, why);
}

}  // namespace

int main() {
    const rt::Device probe;
    if (!probe.available()) {
        // GPU 用例须真实后端（照 E02 自测口径）：设备不可用显式失败，不做 CPU 回退。
        report("device_available", false, "设备不可用: " + probe.reason());
        std::printf("[h05_submit_selftest] ran=%d failures=%d\n", g_ran, g_failures);
        return a04::kExitTestFailure;
    }
    std::printf("[h05_submit_selftest] device=%s\n", probe.deviceName().c_str());
    test_submit_batch_validation();
    test_submit_batch_binding_reuse();
    test_submit_batch_multibuffer();
    test_submit_batch_cancel();
    test_submit_batch_failed_completion();
    test_mul_mat_id_h05_bitwise();
    test_mul_mat_id_h05_arguments();
    test_rope_batch_bitwise();
    test_rope_batch_large_prefill();
    test_rope_batch_arguments();
    std::printf("[h05_submit_selftest] ran=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
