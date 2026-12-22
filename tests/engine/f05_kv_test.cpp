// tests/engine/f05_kv_test.cpp —— F05.kv.01 的自测。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§6.3（KV 布局
// [2, n_kv_heads, max_ctx, head_dim] f32、位置上限、长度检查 CAPACITY_EXCEEDED
// 且旧状态不变、会话清空、取消语义）、§6.4（prefill / 单步 dispatch）、§9.1
// （分层判据：同 dispatch 逐位相同；跨 dispatch rtol ≤ 4u 且 argmax 不变；
// 因果性逐位严格）、§11.2 F05 行、§13 验收映射。
//
// 用例清单（共 12 条）：
//   1. real_shape_40mb          小模型配置 [2,2,40960,64] f32 分配 40 MB、全 0、
//                               close 后池 live 归 0
//   2. prefill_layout_write     prefill T=3：kv_state 按 [2,n_kv,max_ctx,hd] 布局
//                               逐位写入，未写区仍为 0；与直调 attention_prefill
//                               同 dispatch 输出逐位相同
//   3. prefill_vs_chunk         prefill T=8 一次 vs 4+4：kv_state 逐位相同；
//                               位置 0..3 输出逐位相同；位置 4..7 跨 dispatch
//                               rtol≤4u + argmax 不变
//   4. prefill_vs_stepwise      prefill T=8 一次 vs 逐步 decode 8 次：kv_state
//                               逐位相同；输出跨 dispatch rtol≤4u + argmax 不变
//   5. causality_future_change  改未来 token 4..7 的 k/v：位置 0..3 输出与
//                               kv_state 逐位不变（因果性逐位严格）
//   6. capacity_boundary_legal  max_ctx=8：prefill 8（恰好等于上限）合法，
//                               position=8；随后 decode/prefill 均 CAPACITY_EXCEEDED
//   7. capacity_reject_state    position+seq_len>max_ctx（超 1）拒绝：position 与
//                               kv_state 逐字节不变，缓存/在途计数不变；空会话
//                               prefill 9 拒绝且全 0 不变；补到 8 仍合法
//   8. clear_resets             clear 后 position=0、kv_state 全 0；重算与全新
//                               会话输出、kv_state 逐位一致
//   9. cancel_inflight          用 E02 cancel + 测试钩子构造在途取消：append 返回
//                               Cancelled、position 不前进；clear 后重算与新会话
//                               与干净会话逐位一致；无批次/在途残留
//  10. determinism             同输入重复跑：输出与 kv_state 逐位相同
//  11. illegal_arguments        未 open / 非法配置 / seq_len=0 / 缓冲别名 /
//                               重复 open / 配额 OutOfMemory
//  12. inflight_clear_rejected  在途（已 cancel、真实完成未回收）时 clear() 被拒、
//                               kv_state 未被 memset、position 不变；append 同拒；
//                               真实完成回收后 clear() 正常且重算与干净会话一致
//
// 判据：逐位断言用 memcmp；跨 dispatch 对照 rtol = 4u（u = 2^-24）、
// atol = f32_ceil(4u · Vmax) 且逐 (t, head) 行 argmax 不变（与 F04 同口径）。
// GPU 用例跑在真实 Metal 后端上（打印 deviceName 与 deviceKey），不做 CPU
// 回退。退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "kv.hpp"

#include "attention.hpp"
#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "exit_codes.h"

namespace {

using engine::KvCode;
using engine::KvConfig;
using engine::KvSession;
using engine::KvStatus;
using rt::Access;
using rt::BatchId;
using rt::BatchInfo;
using rt::BufferDesc;
using rt::BufferId;
using rt::BufferPool;
using rt::Device;
using rt::PipelineCache;
using rt::QueueSet;
using rt::Status;

constexpr const char* kTask = "f05.kv.selftest";
constexpr double kU = 1.0 / 16777216.0;  // 2^-24

// 小模型配置：14 Q / 2 KV、head_dim 64、max_ctx 40960、scale=0.125。
KvConfig realConfig() {
    KvConfig c;
    c.n_heads = 14;
    c.n_kv_heads = 2;
    c.head_dim = 64;
    c.max_ctx = 40960;
    c.scale = 0.125f;
    return c;
}

// 测试用小配置（快）：4 Q / 2 KV、head_dim 8、max_ctx 16、scale 0.25。
KvConfig smallConfig() {
    KvConfig c;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.head_dim = 8;
    c.max_ctx = 16;
    c.scale = 0.25f;
    return c;
}

KvConfig smallConfigMaxCtx(std::uint32_t maxCtx) {
    KvConfig c = smallConfig();
    c.max_ctx = maxCtx;
    return c;
}

float sentinelFloat() {
    const std::uint32_t bits = 0x7F7FFFFFu;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

bool sameBits(float a, float b) {
    std::uint32_t ab = 0;
    std::uint32_t bb = 0;
    std::memcpy(&ab, &a, sizeof(ab));
    std::memcpy(&bb, &b, sizeof(bb));
    return ab == bb;
}

double f32Ceil(double v) {
    if (v <= 0.0) {
        return 0.0;
    }
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        bits += 1u;
        std::memcpy(&f, &bits, sizeof(bits));
    }
    return static_cast<double>(f);
}

std::string kvText(const KvStatus& st) {
    return std::string("code=") + engine::to_string(st.code) + " object='" + st.object +
           "' runtime_code=" + std::to_string(static_cast<int>(st.runtime.code)) +
           " message='" + st.message + "'";
}

std::string rtText(const Status& st) {
    return "code=" + std::to_string(static_cast<int>(st.code)) + " stage='" + st.stage +
           "' object=" + std::to_string(st.object) + " message='" + st.message + "'";
}

// 一个用例一份全新运行时：Device / BufferPool / QueueSet / PipelineCache。
struct Fixture {
    Device device;
    BufferPool pool;
    QueueSet queues;
    PipelineCache cache;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue(kTask);
    }
};

bool allocFloats(BufferPool& pool, std::size_t count, BufferId& id, float*& cpu,
                 std::string& error) {
    BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>(count) * sizeof(float);
    desc.access = Access::ReadWrite;
    void* pointer = nullptr;
    rt::Bytes bytes = 0;
    const Status status = pool.allocate(desc, id, pointer, bytes, kTask);
    if (status.code != Status::Code::Ok) {
        error = "allocate failed: " + rtText(status);
        return false;
    }
    cpu = static_cast<float*>(pointer);
    return true;
}

// 确定性伪随机输入，落在 [-1, 1)。
void fillDeterministic(std::vector<float>& out, std::uint32_t seed) {
    std::uint32_t state = seed * 2654435761u + 1u;
    for (float& x : out) {
        state = state * 1664525u + 1013904223u;
        const float unit = static_cast<float>((state >> 8) & 0xFFFFu) / 65535.0f;
        x = unit * 2.0f - 1.0f;
    }
}

// 一条用例的输入：T 个位置的 q/k/v。
struct Inputs {
    std::uint32_t seq_len = 0;
    KvConfig config;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;

    std::size_t qRow() const {
        return static_cast<std::size_t>(config.n_heads) * config.head_dim;
    }
    std::size_t kvRow() const {
        return static_cast<std::size_t>(config.n_kv_heads) * config.head_dim;
    }
};

Inputs makeInputs(const KvConfig& config, std::uint32_t seq_len, std::uint32_t seed) {
    Inputs in;
    in.seq_len = seq_len;
    in.config = config;
    in.q.resize(static_cast<std::size_t>(seq_len) * config.n_heads * config.head_dim);
    in.k.resize(static_cast<std::size_t>(seq_len) * config.n_kv_heads * config.head_dim);
    in.v.resize(static_cast<std::size_t>(seq_len) * config.n_kv_heads * config.head_dim);
    fillDeterministic(in.q, seed * 3u + 1u);
    fillDeterministic(in.k, seed * 3u + 2u);
    fillDeterministic(in.v, seed * 3u + 3u);
    return in;
}

bool expectKvOk(const KvStatus& st, const char* what, std::string& failure) {
    if (!st.ok()) {
        failure = std::string(what) + ": expected OK, got " + kvText(st);
        return false;
    }
    return true;
}

bool expectKvCode(const KvStatus& st, KvCode code, const char* object, const char* what,
                  std::string& failure) {
    if (st.code != code) {
        failure = std::string(what) + ": expected " + engine::to_string(code) + ", got " +
                  kvText(st);
        return false;
    }
    if (st.object != object) {
        failure = std::string(what) + ": expected object='" + object + "', got '" + st.object +
                  "' (" + kvText(st) + ")";
        return false;
    }
    return true;
}

bool bitwiseEqual(const float* a, const float* b, std::size_t count) {
    return std::memcmp(a, b, count * sizeof(float)) == 0;
}

double maxAbsValue(const float* a, std::size_t count) {
    double best = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double v = std::fabs(static_cast<double>(a[i]));
        if (v > best) {
            best = v;
        }
    }
    return best;
}

std::size_t rowArgmax(const float* row, std::uint32_t head_dim) {
    std::size_t best = 0;
    for (std::uint32_t d = 1; d < head_dim; ++d) {
        if (row[d] > row[best]) {
            best = d;
        }
    }
    return best;
}

// 跨 dispatch 判据（§9.1）：rtol = 4u、atol = f32_ceil(4u·Vmax)，且逐 (t, head)
// 行 argmax 不变。a = 被测，b = 参照。
bool compareCross(const float* a, const float* b, std::size_t count, std::uint32_t head_dim,
                  std::string& failure, double& maxAbsOut, int& bitwiseRowsOut) {
    maxAbsOut = 0.0;
    bitwiseRowsOut = 0;
    double vmax = maxAbsValue(a, count);
    const double vb = maxAbsValue(b, count);
    if (vb > vmax) {
        vmax = vb;
    }
    const double rtol = 4.0 * kU;
    const double atol = f32Ceil(4.0 * kU * vmax);
    for (std::size_t i = 0; i < count; ++i) {
        const double da = static_cast<double>(a[i]);
        const double db = static_cast<double>(b[i]);
        if (std::isnan(da) || std::isnan(db)) {
            failure = "cross: nan at index " + std::to_string(i);
            return false;
        }
        const double diff = std::fabs(da - db);
        if (diff > maxAbsOut) {
            maxAbsOut = diff;
        }
        const double limit = atol + rtol * std::fabs(db);
        if (!(diff <= limit)) {
            failure = "cross index " + std::to_string(i) + ": a=" + std::to_string(da) +
                      " b=" + std::to_string(db) + " diff=" + std::to_string(diff) +
                      " limit=" + std::to_string(limit);
            return false;
        }
    }
    const std::size_t rows = count / head_dim;
    for (std::size_t row = 0; row < rows; ++row) {
        if (std::memcmp(a + row * head_dim, b + row * head_dim, head_dim * sizeof(float)) == 0) {
            ++bitwiseRowsOut;
        }
        const std::size_t argA = rowArgmax(a + row * head_dim, head_dim);
        const std::size_t argB = rowArgmax(b + row * head_dim, head_dim);
        if (argA != argB) {
            failure = "cross: argmax changed at row " + std::to_string(row) + " (" +
                      std::to_string(argA) + " vs " + std::to_string(argB) + ")";
            return false;
        }
    }
    return true;
}

std::size_t kvIndex(const KvConfig& c, std::uint32_t kind, std::uint32_t kvh,
                    std::uint32_t pos, std::uint32_t d) {
    return ((static_cast<std::size_t>(kind) * c.n_kv_heads + kvh) * c.max_ctx + pos) *
               c.head_dim +
           d;
}

// 把一次 prefill 的输入/输出按位置切片复制到单块缓冲。
struct SliceBuffers {
    BufferId q = 0;
    BufferId k = 0;
    BufferId v = 0;
    BufferId out = 0;
    float* qc = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    float* outc = nullptr;
};

bool allocSlice(Fixture& f, const KvConfig& config, std::uint32_t seq_len, SliceBuffers& s,
                std::string& error) {
    const std::size_t qCount = static_cast<std::size_t>(seq_len) * config.n_heads * config.head_dim;
    const std::size_t kvCount =
        static_cast<std::size_t>(seq_len) * config.n_kv_heads * config.head_dim;
    return allocFloats(f.pool, qCount, s.q, s.qc, error) &&
           allocFloats(f.pool, kvCount, s.k, s.kc, error) &&
           allocFloats(f.pool, kvCount, s.v, s.vc, error) &&
           allocFloats(f.pool, qCount, s.out, s.outc, error);
}

void releaseSlice(Fixture& f, SliceBuffers& s) {
    if (s.out != 0) f.pool.release(s.out, kTask);
    if (s.v != 0) f.pool.release(s.v, kTask);
    if (s.k != 0) f.pool.release(s.k, kTask);
    if (s.q != 0) f.pool.release(s.q, kTask);
}

// 把输入位置 [start, start+len) 复制进 slice 缓冲。
void loadSlice(const Inputs& in, std::uint32_t start, std::uint32_t len, SliceBuffers& s) {
    const std::size_t qRow = in.qRow();
    const std::size_t kvRow = in.kvRow();
    std::memcpy(s.qc, in.q.data() + static_cast<std::size_t>(start) * qRow,
                static_cast<std::size_t>(len) * qRow * sizeof(float));
    std::memcpy(s.kc, in.k.data() + static_cast<std::size_t>(start) * kvRow,
                static_cast<std::size_t>(len) * kvRow * sizeof(float));
    std::memcpy(s.vc, in.v.data() + static_cast<std::size_t>(start) * kvRow,
                static_cast<std::size_t>(len) * kvRow * sizeof(float));
}

// 整段 prefill 一个 Inputs（T 个位置一次），输出写进 out 向量（长度 T*qRow）。
bool runPrefillOnce(Fixture& f, KvSession& session, const Inputs& in, std::vector<float>& out,
                    std::string& failure) {
    SliceBuffers s;
    std::string error;
    if (!allocSlice(f, in.config, in.seq_len, s, error)) {
        failure = error;
        return false;
    }
    loadSlice(in, 0, in.seq_len, s);
    const KvStatus st = session.append_prefill(s.q, s.k, s.v, s.out, in.seq_len, kTask);
    if (!expectKvOk(st, "append_prefill", failure)) {
        releaseSlice(f, s);
        return false;
    }
    const std::size_t qCount = static_cast<std::size_t>(in.seq_len) * in.qRow();
    out.assign(s.outc, s.outc + qCount);
    releaseSlice(f, s);
    return true;
}

// 切块 prefill：按 chunk 长度依次 append_prefill，输出拼进 out。
bool runPrefillChunks(Fixture& f, KvSession& session, const Inputs& in,
                      const std::vector<std::uint32_t>& chunks, std::vector<float>& out,
                      std::string& failure) {
    const std::size_t qRow = in.qRow();
    out.assign(static_cast<std::size_t>(in.seq_len) * qRow, 0.0f);
    std::uint32_t start = 0;
    for (std::uint32_t len : chunks) {
        SliceBuffers s;
        std::string error;
        if (!allocSlice(f, in.config, len, s, error)) {
            failure = error;
            return false;
        }
        loadSlice(in, start, len, s);
        const KvStatus st = session.append_prefill(s.q, s.k, s.v, s.out, len, kTask);
        if (!expectKvOk(st, "append_prefill(chunk)", failure)) {
            releaseSlice(f, s);
            return false;
        }
        std::memcpy(out.data() + static_cast<std::size_t>(start) * qRow, s.outc,
                    static_cast<std::size_t>(len) * qRow * sizeof(float));
        releaseSlice(f, s);
        start += len;
    }
    return true;
}

// 逐步 decode：每个位置一次 append_decode，输出拼进 out。
bool runDecodeSteps(Fixture& f, KvSession& session, const Inputs& in, std::vector<float>& out,
                    std::string& failure) {
    const std::size_t qRow = in.qRow();
    const std::size_t kvRow = in.kvRow();
    out.assign(static_cast<std::size_t>(in.seq_len) * qRow, 0.0f);
    SliceBuffers s;
    std::string error;
    if (!allocSlice(f, in.config, 1, s, error)) {
        failure = error;
        return false;
    }
    for (std::uint32_t t = 0; t < in.seq_len; ++t) {
        std::memcpy(s.qc, in.q.data() + static_cast<std::size_t>(t) * qRow,
                    qRow * sizeof(float));
        std::memcpy(s.kc, in.k.data() + static_cast<std::size_t>(t) * kvRow,
                    kvRow * sizeof(float));
        std::memcpy(s.vc, in.v.data() + static_cast<std::size_t>(t) * kvRow,
                    kvRow * sizeof(float));
        const KvStatus st = session.append_decode(s.q, s.k, s.v, s.out, kTask);
        if (!expectKvOk(st, "append_decode", failure)) {
            releaseSlice(f, s);
            return false;
        }
        std::memcpy(out.data() + static_cast<std::size_t>(t) * qRow, s.outc,
                    qRow * sizeof(float));
    }
    releaseSlice(f, s);
    return true;
}

// ---- 用例 1：小模型 40 MB 形状分配与初始全 0 ----
bool caseRealShape(std::string& failure, std::string& detail) {
    Fixture f;
    KvSession session(f.pool, f.cache, f.queues);
    const KvConfig config = realConfig();
    if (!expectKvOk(session.open(config, kTask), "open(real)", failure)) {
        return false;
    }
    if (session.byte_count() != 41943040ull || session.element_count() != 10485760ull) {
        failure = "real kv_state size mismatch: elements=" + std::to_string(session.element_count()) +
                  " bytes=" + std::to_string(session.byte_count());
        return false;
    }
    if (session.position() != 0 || !session.opened()) {
        failure = "fresh session position/opened mismatch";
        return false;
    }
    const float* kv = session.cpu_view();
    if (kv == nullptr) {
        failure = "cpu_view is null";
        return false;
    }
    std::size_t nonZero = 0;
    for (std::uint64_t i = 0; i < session.element_count(); ++i) {
        if (!sameBits(kv[i], 0.0f)) {
            ++nonZero;
        }
    }
    if (nonZero != 0) {
        failure = "fresh kv_state has " + std::to_string(nonZero) + " non-zero elements";
        return false;
    }
    session.close();
    const rt::BufferStats stats = f.pool.stats();
    if (stats.liveCount != 0 || stats.inFlightCount != 0) {
        failure = "after close: live=" + std::to_string(stats.liveCount) +
                  " inFlight=" + std::to_string(stats.inFlightCount);
        return false;
    }
    detail = "bytes=41943040 elements=10485760 all_zero=1";
    return true;
}

// ---- 用例 2：prefill 写入布局 + 与直调 attention_prefill 同 dispatch 逐位 ----
bool casePrefillLayout(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfig();
    const Inputs in = makeInputs(config, 3, 11);
    KvSession session(f.pool, f.cache, f.queues);
    if (!expectKvOk(session.open(config, kTask), "open", failure)) {
        return false;
    }
    std::vector<float> out;
    if (!runPrefillOnce(f, session, in, out, failure)) {
        return false;
    }
    if (session.position() != 3) {
        failure = "position=" + std::to_string(session.position()) + " expected 3";
        return false;
    }
    const float* kv = session.cpu_view();
    for (std::uint32_t pos = 0; pos < config.max_ctx; ++pos) {
        for (std::uint32_t kvh = 0; kvh < config.n_kv_heads; ++kvh) {
            for (std::uint32_t d = 0; d < config.head_dim; ++d) {
                const float expectedK =
                    pos < in.seq_len
                        ? in.k[(static_cast<std::size_t>(pos) * config.n_kv_heads + kvh) *
                                   config.head_dim + d]
                        : 0.0f;
                const float expectedV =
                    pos < in.seq_len
                        ? in.v[(static_cast<std::size_t>(pos) * config.n_kv_heads + kvh) *
                                   config.head_dim + d]
                        : 0.0f;
                const float gotK = kv[kvIndex(config, 0, kvh, pos, d)];
                const float gotV = kv[kvIndex(config, 1, kvh, pos, d)];
                if (!sameBits(gotK, expectedK) || !sameBits(gotV, expectedV)) {
                    failure = "kv_state layout mismatch at pos=" + std::to_string(pos) +
                              " kvh=" + std::to_string(kvh) + " d=" + std::to_string(d);
                    return false;
                }
            }
        }
    }
    // 同 dispatch 逐位：对同一输入直调 rt::attention_prefill（独立 kv 缓冲）。
    const std::size_t qCount = in.seq_len * in.qRow();
    const std::size_t kvInCount = in.seq_len * in.kvRow();
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;
    SliceBuffers s;
    std::string error;
    if (!allocSlice(f, config, in.seq_len, s, error)) {
        failure = error;
        return false;
    }
    loadSlice(in, 0, in.seq_len, s);
    BufferId directKv = 0;
    float* directKvCpu = nullptr;
    if (!allocFloats(f.pool, kvStateCount, directKv, directKvCpu, error)) {
        failure = error;
        releaseSlice(f, s);
        return false;
    }
    for (std::size_t i = 0; i < kvStateCount; ++i) {
        directKvCpu[i] = sentinelFloat();
    }
    const Status rs = rt::attention_prefill(f.cache, f.queues, s.q, s.k, s.v, directKv, s.out,
                                            config.n_heads, config.n_kv_heads, config.head_dim,
                                            config.max_ctx, 0, in.seq_len, config.scale, kTask);
    if (rs.code != Status::Code::Ok) {
        failure = "direct attention_prefill failed: " + rtText(rs);
        f.pool.release(directKv, kTask);
        releaseSlice(f, s);
        return false;
    }
    if (!bitwiseEqual(s.outc, out.data(), qCount)) {
        failure = "session prefill output is not bitwise identical to direct attention_prefill";
        f.pool.release(directKv, kTask);
        releaseSlice(f, s);
        return false;
    }
    // 只比较已写区 [0, T)：direct 缓冲的未写尾保持哨兵，session 的未写尾是 0。
    for (std::uint32_t pos = 0; pos < in.seq_len; ++pos) {
        for (std::uint32_t kind = 0; kind < 2; ++kind) {
            for (std::uint32_t kvh = 0; kvh < config.n_kv_heads; ++kvh) {
                for (std::uint32_t d = 0; d < config.head_dim; ++d) {
                    const std::size_t idx = kvIndex(config, kind, kvh, pos, d);
                    if (!sameBits(directKvCpu[idx], kv[idx])) {
                        failure = "session kv_state differs from direct attention_prefill at "
                                  "pos=" + std::to_string(pos);
                        f.pool.release(directKv, kTask);
                        releaseSlice(f, s);
                        return false;
                    }
                }
            }
        }
    }
    (void)kvInCount;
    f.pool.release(directKv, kTask);
    releaseSlice(f, s);
    detail = "T=3 layout_ok=1 same_dispatch_bitwise=1";
    return true;
}

// ---- 用例 3：prefill 整段 vs 切块 4+4 ----
bool casePrefillVsChunk(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfig();
    const Inputs in = makeInputs(config, 8, 21);
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;
    const std::size_t qRow = in.qRow();

    KvSession whole(f.pool, f.cache, f.queues);
    if (!expectKvOk(whole.open(config, kTask), "open(whole)", failure)) {
        return false;
    }
    std::vector<float> outWhole;
    if (!runPrefillOnce(f, whole, in, outWhole, failure)) {
        return false;
    }
    std::vector<float> kvWhole(whole.cpu_view(), whole.cpu_view() + kvStateCount);

    KvSession chunked(f.pool, f.cache, f.queues);
    if (!expectKvOk(chunked.open(config, kTask), "open(chunked)", failure)) {
        return false;
    }
    std::vector<float> outChunked;
    if (!runPrefillChunks(f, chunked, in, {4, 4}, outChunked, failure)) {
        return false;
    }
    std::vector<float> kvChunked(chunked.cpu_view(), chunked.cpu_view() + kvStateCount);

    if (!bitwiseEqual(kvWhole.data(), kvChunked.data(), kvStateCount)) {
        failure = "kv_state differs between prefill T=8 and 4+4";
        return false;
    }
    // 位置 0..3：同 dispatch 路径逐位相同（同一内核、同一 pos_start=0、同数据）。
    if (!bitwiseEqual(outWhole.data(), outChunked.data(), 4 * qRow)) {
        failure = "outputs at positions 0..3 are not bitwise identical (whole vs 4+4)";
        return false;
    }
    // 位置 4..7：跨 dispatch → rtol≤4u + argmax 不变。
    double maxAbs = 0.0;
    int bitwiseRows = 0;
    std::string crossFailure;
    const std::size_t suffixCount = 4 * qRow;
    if (!compareCross(outChunked.data() + 4 * qRow, outWhole.data() + 4 * qRow, suffixCount,
                      config.head_dim, crossFailure, maxAbs, bitwiseRows)) {
        failure = "positions 4..7: " + crossFailure;
        return false;
    }
    detail = "kv_state_bitwise=1 prefix_bitwise=1 suffix_max_abs=" + std::to_string(maxAbs) +
             " suffix_bitwise_rows=" + std::to_string(bitwiseRows) + "/" +
             std::to_string(4 * config.n_heads);
    return true;
}

// ---- 用例 4：prefill 整段 vs 逐步 decode ----
bool casePrefillVsStepwise(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfig();
    const Inputs in = makeInputs(config, 8, 31);
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;

    KvSession whole(f.pool, f.cache, f.queues);
    if (!expectKvOk(whole.open(config, kTask), "open(whole)", failure)) {
        return false;
    }
    std::vector<float> outWhole;
    if (!runPrefillOnce(f, whole, in, outWhole, failure)) {
        return false;
    }
    std::vector<float> kvWhole(whole.cpu_view(), whole.cpu_view() + kvStateCount);

    KvSession stepped(f.pool, f.cache, f.queues);
    if (!expectKvOk(stepped.open(config, kTask), "open(stepped)", failure)) {
        return false;
    }
    std::vector<float> outStepped;
    if (!runDecodeSteps(f, stepped, in, outStepped, failure)) {
        return false;
    }
    if (stepped.position() != 8) {
        failure = "stepwise position=" + std::to_string(stepped.position()) + " expected 8";
        return false;
    }
    std::vector<float> kvStepped(stepped.cpu_view(), stepped.cpu_view() + kvStateCount);

    if (!bitwiseEqual(kvWhole.data(), kvStepped.data(), kvStateCount)) {
        failure = "kv_state differs between prefill T=8 and 8 decode steps";
        return false;
    }
    double maxAbs = 0.0;
    int bitwiseRows = 0;
    std::string crossFailure;
    if (!compareCross(outStepped.data(), outWhole.data(), outStepped.size(), config.head_dim,
                      crossFailure, maxAbs, bitwiseRows)) {
        failure = "stepwise vs prefill: " + crossFailure;
        return false;
    }
    detail = "kv_state_bitwise=1 max_abs=" + std::to_string(maxAbs) + " bitwise_rows=" +
             std::to_string(bitwiseRows) + "/" + std::to_string(8 * config.n_heads);
    return true;
}

// ---- 用例 5：因果性（改未来 token 4..7 的 k/v，位置 0..3 逐位不变） ----
bool caseCausality(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfig();
    const Inputs base = makeInputs(config, 8, 41);
    Inputs future = base;
    for (std::size_t i = 4 * base.kvRow(); i < future.k.size(); ++i) {
        future.k[i] = -future.k[i] + 0.125f;
        future.v[i] = future.v[i] * 0.5f - 0.25f;
    }
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;
    const std::size_t qRow = base.qRow();

    KvSession a(f.pool, f.cache, f.queues);
    if (!expectKvOk(a.open(config, kTask), "open(a)", failure)) {
        return false;
    }
    std::vector<float> outA;
    if (!runPrefillOnce(f, a, base, outA, failure)) {
        return false;
    }
    std::vector<float> kvA(a.cpu_view(), a.cpu_view() + kvStateCount);

    KvSession b(f.pool, f.cache, f.queues);
    if (!expectKvOk(b.open(config, kTask), "open(b)", failure)) {
        return false;
    }
    std::vector<float> outB;
    if (!runPrefillOnce(f, b, future, outB, failure)) {
        return false;
    }
    std::vector<float> kvB(b.cpu_view(), b.cpu_view() + kvStateCount);

    if (!bitwiseEqual(outA.data(), outB.data(), 4 * qRow)) {
        failure = "future k/v change altered outputs at positions 0..3 (causality broken)";
        return false;
    }
    for (std::uint32_t pos = 0; pos < 4; ++pos) {
        for (std::uint32_t kind = 0; kind < 2; ++kind) {
            for (std::uint32_t kvh = 0; kvh < config.n_kv_heads; ++kvh) {
                for (std::uint32_t d = 0; d < config.head_dim; ++d) {
                    const std::size_t idx = kvIndex(config, kind, kvh, pos, d);
                    if (!sameBits(kvA[idx], kvB[idx])) {
                        failure = "future k/v change altered kv_state at pos " +
                                  std::to_string(pos);
                        return false;
                    }
                }
            }
        }
    }
    // 扰动确实生效：位置 4..7 的 kv_state 应不同。
    bool suffixChanged = false;
    for (std::uint32_t pos = 4; pos < 8 && !suffixChanged; ++pos) {
        for (std::uint32_t kind = 0; kind < 2 && !suffixChanged; ++kind) {
            for (std::uint32_t kvh = 0; kvh < config.n_kv_heads && !suffixChanged; ++kvh) {
                for (std::uint32_t d = 0; d < config.head_dim; ++d) {
                    const std::size_t idx = kvIndex(config, kind, kvh, pos, d);
                    if (!sameBits(kvA[idx], kvB[idx])) {
                        suffixChanged = true;
                        break;
                    }
                }
            }
        }
    }
    if (!suffixChanged) {
        failure = "perturbation of future k/v did not change kv_state[4..7]";
        return false;
    }
    detail = "positions_0_3_bitwise_ok=1 suffix_changed=1";
    return true;
}

// ---- 用例 6：恰好等于上限合法，随后拒绝 ----
bool caseCapacityBoundary(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfigMaxCtx(8);
    const Inputs in = makeInputs(config, 8, 51);
    KvSession session(f.pool, f.cache, f.queues);
    if (!expectKvOk(session.open(config, kTask), "open", failure)) {
        return false;
    }
    std::vector<float> out;
    if (!runPrefillOnce(f, session, in, out, failure)) {
        return false;
    }
    if (session.position() != 8) {
        failure = "position=" + std::to_string(session.position()) + " expected 8 (exact cap)";
        return false;
    }
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;
    std::vector<float> snapshot(session.cpu_view(), session.cpu_view() + kvStateCount);

    // 已满：decode 拒绝，状态不变。
    SliceBuffers s;
    std::string error;
    if (!allocSlice(f, config, 1, s, error)) {
        failure = error;
        return false;
    }
    loadSlice(in, 7, 1, s);
    KvStatus st = session.append_decode(s.q, s.k, s.v, s.out, kTask);
    if (!expectKvCode(st, KvCode::CapacityExceeded, "position", "decode at max_ctx", failure)) {
        releaseSlice(f, s);
        return false;
    }
    // 已满：prefill 1 拒绝，状态不变。
    st = session.append_prefill(s.q, s.k, s.v, s.out, 1, kTask);
    if (!expectKvCode(st, KvCode::CapacityExceeded, "position", "prefill at max_ctx", failure)) {
        releaseSlice(f, s);
        return false;
    }
    if (session.position() != 8) {
        failure = "position changed after rejected calls: " + std::to_string(session.position());
        releaseSlice(f, s);
        return false;
    }
    if (!bitwiseEqual(snapshot.data(), session.cpu_view(), kvStateCount)) {
        failure = "kv_state changed after rejected calls at capacity";
        releaseSlice(f, s);
        return false;
    }
    releaseSlice(f, s);
    detail = "exact_cap_prefill8_ok=1 position=8 decode_rejected=1 prefill1_rejected=1";
    return true;
}

// ---- 用例 7：超 1 拒绝且旧状态逐字节不变 ----
bool caseCapacityReject(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfigMaxCtx(8);
    const Inputs in = makeInputs(config, 9, 61);
    KvSession session(f.pool, f.cache, f.queues);
    if (!expectKvOk(session.open(config, kTask), "open", failure)) {
        return false;
    }
    // 先写 5 个位置。
    std::vector<float> out;
    if (!runPrefillChunks(f, session, in, {5}, out, failure)) {
        return false;
    }
    if (session.position() != 5) {
        failure = "position=" + std::to_string(session.position()) + " expected 5";
        return false;
    }
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;
    std::vector<float> snapshot(session.cpu_view(), session.cpu_view() + kvStateCount);
    const std::uint64_t compiles = f.cache.compileCount();
    const std::uint64_t hits = f.cache.hitCount();

    // 5 + 4 = 9 > 8：拒绝。
    SliceBuffers s;
    std::string error;
    if (!allocSlice(f, config, 4, s, error)) {
        failure = error;
        return false;
    }
    loadSlice(in, 5, 4, s);
    const KvStatus rejected = session.append_prefill(s.q, s.k, s.v, s.out, 4, kTask);
    if (!expectKvCode(rejected, KvCode::CapacityExceeded, "position", "prefill 5+4>8", failure)) {
        releaseSlice(f, s);
        return false;
    }
    if (session.position() != 5) {
        failure = "position changed after capacity rejection: " +
                  std::to_string(session.position());
        releaseSlice(f, s);
        return false;
    }
    if (!bitwiseEqual(snapshot.data(), session.cpu_view(), kvStateCount)) {
        failure = "kv_state changed after capacity rejection";
        releaseSlice(f, s);
        return false;
    }
    if (f.cache.compileCount() != compiles || f.cache.hitCount() != hits) {
        failure = "capacity rejection touched the pipeline cache";
        releaseSlice(f, s);
        return false;
    }
    if (f.pool.stats().inFlightCount != 0) {
        failure = "capacity rejection left in-flight entries";
        releaseSlice(f, s);
        return false;
    }
    releaseSlice(f, s);

    // 5 + 3 = 8：合法（补到上限）。
    SliceBuffers s3;
    if (!allocSlice(f, config, 3, s3, error)) {
        failure = error;
        return false;
    }
    loadSlice(in, 5, 3, s3);
    const KvStatus accepted = session.append_prefill(s3.q, s3.k, s3.v, s3.out, 3, kTask);
    if (!expectKvOk(accepted, "prefill 5+3==8", failure)) {
        releaseSlice(f, s3);
        return false;
    }
    if (session.position() != 8) {
        failure = "position=" + std::to_string(session.position()) + " expected 8";
        releaseSlice(f, s3);
        return false;
    }
    releaseSlice(f, s3);

    // 空会话：prefill 9 > 8 拒绝，全 0 与 position 0 不变。
    KvSession fresh(f.pool, f.cache, f.queues);
    if (!expectKvOk(fresh.open(config, kTask), "open(fresh)", failure)) {
        return false;
    }
    std::vector<float> zeros(kvStateCount, 0.0f);
    SliceBuffers s9;
    if (!allocSlice(f, config, 9, s9, error)) {
        failure = error;
        return false;
    }
    loadSlice(in, 0, 9, s9);
    const KvStatus rejected0 = fresh.append_prefill(s9.q, s9.k, s9.v, s9.out, 9, kTask);
    if (!expectKvCode(rejected0, KvCode::CapacityExceeded, "position", "empty prefill 9>8",
                      failure)) {
        releaseSlice(f, s9);
        return false;
    }
    if (fresh.position() != 0 || !bitwiseEqual(zeros.data(), fresh.cpu_view(), kvStateCount)) {
        failure = "empty-session rejection changed state";
        releaseSlice(f, s9);
        return false;
    }
    releaseSlice(f, s9);
    detail = "reject_5+4=1 state_unchanged=1 boundary_5+3_ok=1 empty_reject=1";
    return true;
}

// ---- 用例 8：clear 清空后与全新会话一致 ----
bool caseClear(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfig();
    const Inputs in = makeInputs(config, 6, 71);
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;

    // 参照：全新会话 prefill 4 + decode 2。
    KvSession clean(f.pool, f.cache, f.queues);
    if (!expectKvOk(clean.open(config, kTask), "open(clean)", failure)) {
        return false;
    }
    std::vector<float> outClean;
    if (!runPrefillChunks(f, clean, in, {4}, outClean, failure)) {
        return false;
    }
    {
        SliceBuffers s;
        std::string error;
        if (!allocSlice(f, config, 1, s, error)) {
            failure = error;
            return false;
        }
        for (std::uint32_t t = 4; t < 6; ++t) {
            loadSlice(in, t, 1, s);
            const KvStatus st = clean.append_decode(s.q, s.k, s.v, s.out, kTask);
            if (!expectKvOk(st, "clean decode", failure)) {
                releaseSlice(f, s);
                return false;
            }
            std::memcpy(outClean.data() + static_cast<std::size_t>(t) * in.qRow(), s.outc,
                        in.qRow() * sizeof(float));
        }
        releaseSlice(f, s);
    }
    if (clean.position() != 6) {
        failure = "clean position=" + std::to_string(clean.position()) + " expected 6";
        return false;
    }
    std::vector<float> kvClean(clean.cpu_view(), clean.cpu_view() + kvStateCount);

    // 会话 A：先写 4 个位置，clear，再跑同一序列。
    KvSession a(f.pool, f.cache, f.queues);
    if (!expectKvOk(a.open(config, kTask), "open(a)", failure)) {
        return false;
    }
    std::vector<float> outDirty;
    if (!runPrefillChunks(f, a, in, {4}, outDirty, failure)) {
        return false;
    }
    if (!expectKvOk(a.clear(kTask), "clear", failure)) {
        return false;
    }
    if (a.position() != 0) {
        failure = "position after clear=" + std::to_string(a.position()) + " expected 0";
        return false;
    }
    const float* kvA = a.cpu_view();
    for (std::size_t i = 0; i < kvStateCount; ++i) {
        if (!sameBits(kvA[i], 0.0f)) {
            failure = "kv_state not all zero after clear at index " + std::to_string(i);
            return false;
        }
    }
    std::vector<float> outA;
    if (!runPrefillChunks(f, a, in, {4}, outA, failure)) {
        return false;
    }
    {
        SliceBuffers s;
        std::string error;
        if (!allocSlice(f, config, 1, s, error)) {
            failure = error;
            return false;
        }
        for (std::uint32_t t = 4; t < 6; ++t) {
            loadSlice(in, t, 1, s);
            const KvStatus st = a.append_decode(s.q, s.k, s.v, s.out, kTask);
            if (!expectKvOk(st, "a decode", failure)) {
                releaseSlice(f, s);
                return false;
            }
            std::memcpy(outA.data() + static_cast<std::size_t>(t) * in.qRow(), s.outc,
                        in.qRow() * sizeof(float));
        }
        releaseSlice(f, s);
    }
    if (!bitwiseEqual(outA.data(), outClean.data(), outClean.size())) {
        failure = "outputs after clear differ from fresh session";
        return false;
    }
    if (!bitwiseEqual(a.cpu_view(), kvClean.data(), kvStateCount)) {
        failure = "kv_state after clear differs from fresh session";
        return false;
    }
    detail = "cleared_position=0 all_zero=1 recompute_bitwise_ok=1";
    return true;
}

// ---- 用例 9：在途取消后新请求不受影响 ----
struct CancelHooks {
    std::mutex mutex;
    std::condition_variable cv;
    bool idReady = false;
    BatchId batchId = 0;
    std::atomic<bool> cancelDone{false};
};

bool caseCancelInflight(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfig();
    const Inputs in = makeInputs(config, 4, 81);
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;

    KvSession session(f.pool, f.cache, f.queues);
    if (!expectKvOk(session.open(config, kTask), "open", failure)) {
        return false;
    }
    std::vector<float> zeros(kvStateCount, 0.0f);

    // 先编译一次内核（用一次小 prefill？不行，会改状态）。内核在 append 里首次
    // 编译，取消用例的 worker 线程会等它编完；idReady 的等待给足 10 s。
    CancelHooks hooks;
    rt::test_support_access::setQueuePreRegistrationHook(
        f.queues, [&hooks](const QueueSet::PreRegistrationGate& gate) {
            std::lock_guard<std::mutex> lock(hooks.mutex);
            hooks.batchId = gate.id();
            hooks.idReady = true;
            hooks.cv.notify_all();
        });
    rt::test_support_access::setQueueCompletionTransform(
        f.queues, [&hooks](const rt::Completion& c) {
            for (int i = 0; i < 5000 && !hooks.cancelDone.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return c;
        });

    SliceBuffers s;
    std::string error;
    if (!allocSlice(f, config, 4, s, error)) {
        failure = error;
        rt::test_support_access::setQueuePreRegistrationHook(f.queues, {});
        rt::test_support_access::setQueueCompletionTransform(f.queues, {});
        return false;
    }
    loadSlice(in, 0, 4, s);

    KvStatus workerStatus;
    std::thread worker([&]() {
        workerStatus = session.append_prefill(s.q, s.k, s.v, s.out, 4, kTask);
    });

    BatchId id = 0;
    {
        std::unique_lock<std::mutex> lock(hooks.mutex);
        hooks.cv.wait_for(lock, std::chrono::seconds(10), [&hooks]() { return hooks.idReady; });
        id = hooks.batchId;
    }
    if (id == 0) {
        hooks.cancelDone.store(true);
        worker.join();
        failure = "preRegistration hook did not report a batch id";
        rt::test_support_access::setQueuePreRegistrationHook(f.queues, {});
        rt::test_support_access::setQueueCompletionTransform(f.queues, {});
        releaseSlice(f, s);
        return false;
    }
    // 等批次登记完成（batchInfo 可见）后在途取消。
    bool registered = false;
    for (int i = 0; i < 5000; ++i) {
        BatchInfo info;
        if (f.queues.batchInfo(id, info).code == Status::Code::Ok) {
            registered = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!registered) {
        hooks.cancelDone.store(true);
        worker.join();
        failure = "batch never became visible in batchInfo";
        rt::test_support_access::setQueuePreRegistrationHook(f.queues, {});
        rt::test_support_access::setQueueCompletionTransform(f.queues, {});
        releaseSlice(f, s);
        return false;
    }
    const Status cancelled = f.queues.cancel(id, kTask);
    hooks.cancelDone.store(true);
    if (cancelled.code != Status::Code::Ok) {
        worker.join();
        failure = "cancel(in-flight) failed: " + rtText(cancelled);
        rt::test_support_access::setQueuePreRegistrationHook(f.queues, {});
        rt::test_support_access::setQueueCompletionTransform(f.queues, {});
        releaseSlice(f, s);
        return false;
    }
    worker.join();
    releaseSlice(f, s);
    rt::test_support_access::setQueuePreRegistrationHook(f.queues, {});
    rt::test_support_access::setQueueCompletionTransform(f.queues, {});

    if (workerStatus.code != KvCode::RuntimeError ||
        workerStatus.runtime.code != Status::Code::Cancelled) {
        failure = "append after cancel: expected RUNTIME_ERROR/Cancelled, got " +
                  kvText(workerStatus);
        return false;
    }
    if (session.position() != 0) {
        failure = "position advanced after cancelled append: " +
                  std::to_string(session.position());
        return false;
    }
    if (f.pool.stats().inFlightCount != 0) {
        failure = "in-flight count not zero after cancelled append returned";
        return false;
    }
    if (rt::test_support_access::queueBatchCount(f.queues) != 0) {
        failure = "batch record not forgotten after cancelled append";
        return false;
    }

    // 取消后 clear()：position=0、kv_state 全 0。
    if (!expectKvOk(session.clear(kTask), "clear after cancel", failure)) {
        return false;
    }
    if (session.position() != 0 ||
        !bitwiseEqual(zeros.data(), session.cpu_view(), kvStateCount)) {
        failure = "clear after cancel did not reset position/kv_state";
        return false;
    }
    // 重跑同一输入，与干净会话（新 Session）逐位一致。
    KvSession clean(f.pool, f.cache, f.queues);
    if (!expectKvOk(clean.open(config, kTask), "open(clean)", failure)) {
        return false;
    }
    std::vector<float> outClean;
    if (!runPrefillOnce(f, clean, in, outClean, failure)) {
        return false;
    }
    std::vector<float> outRerun;
    if (!runPrefillOnce(f, session, in, outRerun, failure)) {
        return false;
    }
    if (!bitwiseEqual(outRerun.data(), outClean.data(), outClean.size())) {
        failure = "rerun after cancel+clear differs from clean session output";
        return false;
    }
    if (!bitwiseEqual(session.cpu_view(), clean.cpu_view(), kvStateCount)) {
        failure = "rerun after cancel+clear differs from clean session kv_state";
        return false;
    }
    // 新会话路径（不 clear 旧会话，另开一个）也一致。
    KvSession fresh(f.pool, f.cache, f.queues);
    if (!expectKvOk(fresh.open(config, kTask), "open(fresh)", failure)) {
        return false;
    }
    std::vector<float> outFresh;
    if (!runPrefillOnce(f, fresh, in, outFresh, failure)) {
        return false;
    }
    if (!bitwiseEqual(outFresh.data(), outClean.data(), outClean.size()) ||
        !bitwiseEqual(fresh.cpu_view(), clean.cpu_view(), kvStateCount)) {
        failure = "new session after cancel differs from clean session";
        return false;
    }
    detail = "cancel_status=Cancelled position_unchanged=1 clear_rerun_bitwise=1 new_session_bitwise=1";
    return true;
}

// ---- 用例 10：确定性 ----
bool caseDeterminism(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfig();
    const Inputs in = makeInputs(config, 6, 91);
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;

    auto run = [&](std::vector<float>& out, std::vector<float>& kv) -> bool {
        KvSession session(f.pool, f.cache, f.queues);
        if (!expectKvOk(session.open(config, kTask), "open", failure)) {
            return false;
        }
        if (!runPrefillChunks(f, session, in, {3}, out, failure)) {
            return false;
        }
        SliceBuffers s;
        std::string error;
        if (!allocSlice(f, config, 1, s, error)) {
            failure = error;
            return false;
        }
        for (std::uint32_t t = 3; t < 6; ++t) {
            loadSlice(in, t, 1, s);
            const KvStatus st = session.append_decode(s.q, s.k, s.v, s.out, kTask);
            if (!expectKvOk(st, "decode", failure)) {
                releaseSlice(f, s);
                return false;
            }
            std::memcpy(out.data() + static_cast<std::size_t>(t) * in.qRow(), s.outc,
                        in.qRow() * sizeof(float));
        }
        releaseSlice(f, s);
        kv.assign(session.cpu_view(), session.cpu_view() + kvStateCount);
        return true;
    };

    std::vector<float> out1;
    std::vector<float> out2;
    std::vector<float> kv1;
    std::vector<float> kv2;
    if (!run(out1, kv1) || !run(out2, kv2)) {
        return false;
    }
    if (!bitwiseEqual(out1.data(), out2.data(), out1.size())) {
        failure = "repeated runs produced different outputs";
        return false;
    }
    if (!bitwiseEqual(kv1.data(), kv2.data(), kvStateCount)) {
        failure = "repeated runs produced different kv_state";
        return false;
    }
    detail = "output_bitwise=1 kv_state_bitwise=1";
    return true;
}

// ---- 用例 11：非法参数与配额 ----
bool caseIllegal(std::string& failure, std::string& detail) {
    Fixture f;
    KvSession session(f.pool, f.cache, f.queues);
    const std::size_t live0 = f.pool.stats().liveCount;

    if (!expectKvCode(session.append_prefill(1, 2, 3, 4, 1, kTask), KvCode::InvalidArgument,
                      "session", "prefill before open", failure)) {
        return false;
    }
    if (!expectKvCode(session.clear(kTask), KvCode::InvalidArgument, "session",
                      "clear before open", failure)) {
        return false;
    }

    struct BadConfig {
        const char* field;
        KvConfig config;
    };
    KvConfig nanScale = smallConfig();
    const std::uint32_t nanBits = 0x7FC00000u;
    std::memcpy(&nanScale.scale, &nanBits, sizeof(nanScale.scale));
    KvConfig zeroScale = smallConfig();
    zeroScale.scale = 0.0f;
    KvConfig nkvZero = smallConfig();
    nkvZero.n_kv_heads = 0;
    KvConfig nkvNotDivisible = smallConfig();
    nkvNotDivisible.n_heads = 4;
    nkvNotDivisible.n_kv_heads = 3;
    KvConfig nkvGt = smallConfig();
    nkvGt.n_heads = 2;
    nkvGt.n_kv_heads = 4;
    KvConfig headsZero = smallConfig();
    headsZero.n_heads = 0;
    KvConfig headDimZero = smallConfig();
    headDimZero.head_dim = 0;
    KvConfig maxCtxZero = smallConfig();
    maxCtxZero.max_ctx = 0;
    const BadConfig badConfigs[] = {
        {"n_heads", headsZero},     {"n_kv_heads", nkvZero}, {"n_kv_heads", nkvNotDivisible},
        {"n_kv_heads", nkvGt},      {"head_dim", headDimZero}, {"max_ctx", maxCtxZero},
        {"scale", nanScale},        {"scale", zeroScale},
    };
    for (const BadConfig& bad : badConfigs) {
        const KvStatus st = session.open(bad.config, kTask);
        if (!expectKvCode(st, KvCode::InvalidArgument, bad.field, "open(bad config)", failure)) {
            return false;
        }
    }
    if (f.pool.stats().liveCount != live0) {
        failure = "rejected open allocated a buffer";
        return false;
    }

    if (!expectKvOk(session.open(smallConfig(), kTask), "open", failure)) {
        return false;
    }
    if (!expectKvCode(session.open(smallConfig(), kTask), KvCode::InvalidArgument, "session",
                      "open twice", failure)) {
        return false;
    }

    SliceBuffers s;
    std::string error;
    if (!allocSlice(f, smallConfig(), 1, s, error)) {
        failure = error;
        return false;
    }
    const Inputs in = makeInputs(smallConfig(), 1, 5);
    loadSlice(in, 0, 1, s);
    if (!expectKvCode(session.append_prefill(s.q, s.k, s.v, s.out, 0, kTask),
                      KvCode::InvalidArgument, "seq_len", "seq_len=0", failure)) {
        releaseSlice(f, s);
        return false;
    }
    if (!expectKvCode(session.append_prefill(s.q, s.k, s.v, s.q, 1, kTask),
                      KvCode::InvalidArgument, "buffers", "prefill alias out=q", failure)) {
        releaseSlice(f, s);
        return false;
    }
    if (!expectKvCode(session.append_decode(s.q, s.k, s.v, s.q, kTask), KvCode::InvalidArgument,
                      "buffers", "decode alias out=q", failure)) {
        releaseSlice(f, s);
        return false;
    }
    if (!expectKvCode(session.append_decode(s.q, s.k, s.v, session.kv_state(), kTask),
                      KvCode::InvalidArgument, "buffers", "decode alias out=kv_state", failure)) {
        releaseSlice(f, s);
        return false;
    }
    if (session.position() != 0) {
        failure = "rejected calls advanced position";
        releaseSlice(f, s);
        return false;
    }
    releaseSlice(f, s);

    // 配额 0 → OutOfMemory（runtime 字段原样保留）。
    Fixture g;
    if (g.pool.setQuotaBytes(0).code != Status::Code::Ok) {
        failure = "setQuotaBytes(0) failed";
        return false;
    }
    KvSession quota(g.pool, g.cache, g.queues);
    const KvStatus oom = quota.open(smallConfig(), kTask);
    if (oom.code != KvCode::RuntimeError || oom.runtime.code != Status::Code::OutOfMemory ||
        oom.object != "kv_state" || quota.opened()) {
        failure = "quota=0 open: expected RUNTIME_ERROR/OutOfMemory object=kv_state, got " +
                  kvText(oom);
        return false;
    }
    detail = "bad_configs=8 rejected_before_alloc=1 aliases=3 quota_oom=1";
    return true;
}

// ---- 用例 12：在途/取消未回收时 clear() 被拒且不 memset；回收后 clear 正常 ----
bool caseInflightClearRejected(std::string& failure, std::string& detail) {
    Fixture f;
    const KvConfig config = smallConfig();
    const Inputs in = makeInputs(config, 6, 101);
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * config.n_kv_heads * config.max_ctx * config.head_dim;

    KvSession session(f.pool, f.cache, f.queues);
    if (!expectKvOk(session.open(config, kTask), "open", failure)) {
        return false;
    }
    // 先写 2 个位置，让 kv_state 非零（clear 是否 memset 可观察）。
    std::vector<float> out;
    if (!runPrefillChunks(f, session, in, {2}, out, failure)) {
        return false;
    }
    if (session.position() != 2) {
        failure = "position=" + std::to_string(session.position()) + " expected 2";
        return false;
    }

    CancelHooks hooks;
    rt::test_support_access::setQueuePreRegistrationHook(
        f.queues, [&hooks](const QueueSet::PreRegistrationGate& gate) {
            std::lock_guard<std::mutex> lock(hooks.mutex);
            hooks.batchId = gate.id();
            hooks.idReady = true;
            hooks.cv.notify_all();
        });
    rt::test_support_access::setQueueCompletionTransform(
        f.queues, [&hooks](const rt::Completion& c) {
            for (int i = 0; i < 5000 && !hooks.cancelDone.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return c;
        });

    SliceBuffers s;
    std::string error;
    if (!allocSlice(f, config, 4, s, error)) {
        failure = error;
        rt::test_support_access::setQueuePreRegistrationHook(f.queues, {});
        rt::test_support_access::setQueueCompletionTransform(f.queues, {});
        return false;
    }
    loadSlice(in, 2, 4, s);

    KvStatus workerStatus;
    std::thread worker([&]() {
        workerStatus = session.append_prefill(s.q, s.k, s.v, s.out, 4, kTask);
    });

    BatchId id = 0;
    {
        std::unique_lock<std::mutex> lock(hooks.mutex);
        hooks.cv.wait_for(lock, std::chrono::seconds(10), [&hooks]() { return hooks.idReady; });
        id = hooks.batchId;
    }
    auto abortWorker = [&](std::string why) {
        hooks.cancelDone.store(true);
        if (worker.joinable()) {
            worker.join();
        }
        rt::test_support_access::setQueuePreRegistrationHook(f.queues, {});
        rt::test_support_access::setQueueCompletionTransform(f.queues, {});
        releaseSlice(f, s);
        failure = std::move(why);
        return false;
    };
    if (id == 0) {
        return abortWorker("preRegistration hook did not report a batch id");
    }
    bool registered = false;
    for (int i = 0; i < 5000; ++i) {
        BatchInfo info;
        if (f.queues.batchInfo(id, info).code == Status::Code::Ok) {
            registered = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!registered) {
        return abortWorker("batch never became visible in batchInfo");
    }
    const Status cancelled = f.queues.cancel(id, kTask);
    if (cancelled.code != Status::Code::Ok) {
        return abortWorker("cancel(in-flight) failed");
    }

    // 此刻 wait 尚未返回（completion transform 阻塞 finishBatch）：append 在途。
    // GPU 已完成（transform 在完成回调里），kv_state 稳定；取快照后 clear() 必须被拒。
    std::vector<float> during(session.cpu_view(), session.cpu_view() + kvStateCount);
    const KvStatus clearRejected = session.clear(kTask);
    if (!expectKvCode(clearRejected, KvCode::RuntimeError, "session", "clear while in flight",
                      failure)) {
        return abortWorker(failure);
    }
    if (session.position() != 2) {
        return abortWorker("rejected clear changed position");
    }
    if (!bitwiseEqual(during.data(), session.cpu_view(), kvStateCount)) {
        return abortWorker("rejected clear memset kv_state while a write was in flight");
    }
    // 在途时 append 也拒（与 clear 同码）。
    SliceBuffers s1;
    std::string error1;
    if (!allocSlice(f, config, 1, s1, error1)) {
        return abortWorker(error1);
    }
    loadSlice(in, 5, 1, s1);
    const KvStatus appendRejected = session.append_prefill(s1.q, s1.k, s1.v, s1.out, 1, kTask);
    releaseSlice(f, s1);
    if (!expectKvCode(appendRejected, KvCode::RuntimeError, "session",
                      "append while in flight", failure)) {
        return abortWorker(failure);
    }

    // 放行真实完成。
    hooks.cancelDone.store(true);
    worker.join();
    releaseSlice(f, s);
    rt::test_support_access::setQueuePreRegistrationHook(f.queues, {});
    rt::test_support_access::setQueueCompletionTransform(f.queues, {});

    if (workerStatus.code != KvCode::RuntimeError ||
        workerStatus.runtime.code != Status::Code::Cancelled) {
        failure = "append after cancel: expected RUNTIME_ERROR/Cancelled, got " +
                  kvText(workerStatus);
        return false;
    }
    if (session.position() != 2) {
        failure = "position changed after cancelled append: " + std::to_string(session.position());
        return false;
    }
    if (f.pool.stats().inFlightCount != 0) {
        failure = "in-flight count not zero after cancelled append returned";
        return false;
    }

    // 真实完成 / 回收后：clear() 正常，position=0、kv_state 全 0，重算与干净会话一致。
    if (!expectKvOk(session.clear(kTask), "clear after completion", failure)) {
        return false;
    }
    if (session.position() != 0) {
        failure = "position after clear=" + std::to_string(session.position()) + " expected 0";
        return false;
    }
    const float* kv = session.cpu_view();
    for (std::size_t i = 0; i < kvStateCount; ++i) {
        if (!sameBits(kv[i], 0.0f)) {
            failure = "kv_state not all zero after clear at index " + std::to_string(i);
            return false;
        }
    }
    KvSession clean(f.pool, f.cache, f.queues);
    if (!expectKvOk(clean.open(config, kTask), "open(clean)", failure)) {
        return false;
    }
    std::vector<float> outClean;
    if (!runPrefillChunks(f, clean, in, {2}, outClean, failure)) {
        return false;
    }
    std::vector<float> outRerun;
    if (!runPrefillChunks(f, session, in, {2}, outRerun, failure)) {
        return false;
    }
    if (!bitwiseEqual(outRerun.data(), outClean.data(), outClean.size()) ||
        !bitwiseEqual(session.cpu_view(), clean.cpu_view(), kvStateCount)) {
        failure = "rerun after completion+clear differs from clean session";
        return false;
    }
    detail = "in_flight_clear_rejected=1 kv_state_not_memset=1 append_rejected=1 "
             "after_completion_clear_ok=1";
    return true;
}

struct CaseEntry {
    const char* name;
    bool (*run)(std::string&, std::string&);
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s\n", argv[0]);
        return a04::kExitInvalidUsage;
    }
    {
        Fixture probe;
        if (probe.device.deviceName().empty() || probe.device.deviceKey().empty()) {
            std::fprintf(stderr, "FAIL: empty Metal device name/key\n");
            return a04::kExitTestFailure;
        }
        std::printf("device=%s\n", probe.device.deviceName().c_str());
        std::printf("deviceKey=%s\n", probe.device.deviceKey().c_str());
    }

    const CaseEntry cases[] = {
        {"real_shape_40mb", caseRealShape},
        {"prefill_layout_write", casePrefillLayout},
        {"prefill_vs_chunk", casePrefillVsChunk},
        {"prefill_vs_stepwise", casePrefillVsStepwise},
        {"causality_future_change", caseCausality},
        {"capacity_boundary_legal", caseCapacityBoundary},
        {"capacity_reject_state", caseCapacityReject},
        {"clear_resets", caseClear},
        {"cancel_inflight", caseCancelInflight},
        {"determinism", caseDeterminism},
        {"illegal_arguments", caseIllegal},
        {"inflight_clear_rejected", caseInflightClearRejected},
    };

    int ran = 0;
    int failures = 0;
    for (const CaseEntry& entry : cases) {
        std::string failure;
        std::string detail;
        ++ran;
        if (!entry.run(failure, detail)) {
            ++failures;
            std::fprintf(stderr, "FAIL %s: %s\n", entry.name, failure.c_str());
        } else {
            std::printf("PASS %s: %s\n", entry.name, detail.c_str());
        }
    }
    std::printf("cases=%d failures=%d\n", ran, failures);
    if (ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
