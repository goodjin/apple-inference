// runtime/runtime_f04_attention_selftest.cpp —— F04.attention.01 的自测。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§6.1（语义：GQA 14/2、
// head_dim=64、scale=1/sqrt(64)=0.125、MAX 归约 + exp/sum、因果掩码 j ≤ i）、
// §6.2（attention_prefill / attention_decode 两个 MSL 内核；kv_state 是
// Session 资源、由调用方传实参）、§6.3（KV 布局 [2, n_kv_heads, max_ctx,
// head_dim]）、§9.1（分层判据：同 dispatch 逐位相同；跨 dispatch rtol ≤ 4u
// 且 argmax 不变；因果性逐位严格）。
//
// 用例清单（共 45 条）：
//   - 15 条数值 prefill 用例（tests/runtime/f04_attention/expected/）：
//     prefill_t1 / t2 / t3 / t8 / t16 / t64（14 Q / 2 KV、head_dim=64、
//     scale=0.125；t64 的 pos_start+seq_len == max_ctx 覆盖尾边界）、
//     prefill_t128（T=128）、gqa_nh4_nkv2_t3（4 Q / 2 KV、scale=0.25，验证
//     GQA 映射与 scale 传参）、极端 logits 5 条（extreme_large / small /
//     mixed / uniform / single）、上界恰好合法 2 条（n_heads=1024+head_dim=1、
//     head_dim=256）。期望与容差由生成脚本先算后冻结；自测不生成输入、不重算
//     参照与容差（读 smax 键只用于日志）。
//   - 3 条 decode 用例：prefill_t1 的 pos=0、prefill_t8 的 pos=7、prefill_t64
//     的 pos=63（max_ctx 尾边界）。decode 只读 kv_state[0..pos]，自测核对
//     它不写 kv_state。
//   - 1 条 prefill vs 逐步 decode 一致性：对 prefill_t8 的每个位置 t 调
//     attention_decode(pos=t)，与 prefill 输出按跨 dispatch 容差（rtol=4u、
//     atol=f32_ceil(4u·Vmax)）且逐 (t, head) 行 argmax 不变。
//   - 1 条 KV 跨块：先写 [0,4) 再写 [4,8) 与一次写 [0,8) 对比——前 4 个位置
//     逐位相同（因果性），后 4 个位置跨 dispatch 容差 + argmax 不变，kv_state
//     整块逐位相同；第一块写完后 [4,8) 仍是哨兵（不越写）。
//   - 1 条 decode 与 prefill(seq_len=1) 交叉校验：同一位置两路径按跨 dispatch
//     判据（rtol=4u、atol=f32_ceil(4u·Vmax)、逐行 argmax 不变）一致；两条路径
//     是不同内核，逐位相同的行数只作诊断。
//   - 1 条 §14.2 实测：E04 rope_imrope 在 sections 退化 [32,0,0,0]、四轴同
//     位置（文本流广播口径）下与 Python NEOX（freq_base=1e6，p=0/1/7/100）
//     一致；sections=[11,11,10,0] 四轴同位置 p=7 也与 NEOX 一致。
//   - 2 条因果性（严格逐位）：
//     (a) 改未来 token 8..15 的 q/k/v，位置 0..7 输出逐位不变（且 8..15 确实变了）；
//     (b) 只跑前 8 个 token（未来不存在）与跑 16 个 token 的前 8 个输出逐位相同。
//   - 1 条确定性：prefill 与 decode 各连跑两次，第二次命中缓存且输出逐位相同。
//   - 21 条非法参数用例：形状/整除/上限/pos 越界/溢出/scale 非正或非有限/
//     缓冲别名；判定 InvalidArgument、stage=queue、object=0、task 正确、
//     缓存计数与在途计数不变（证明没碰 GPU）。
//
// 判据：数值对照 |double(actual) − expected| ≤ atol + rtol·|expected|；跨
// dispatch 对照 rtol=4u、atol=f32_ceil(4u·Vmax)；逐位断言用 memcmp。
// GPU 用例必须跑在真实 Metal 后端上（打印 deviceName 与缓存计数），不做 CPU
// 回退。退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "attention.hpp"

#include "buffer.hpp"
#include "kernels.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::Access;
using rt::BatchInfo;
using rt::BufferDesc;
using rt::BufferId;
using rt::BufferPool;
using rt::Device;
using rt::QueueSet;
using rt::PipelineCache;
using rt::Status;

constexpr const char* kTask = "f04.attention.selftest";
constexpr std::size_t kSentinelFloats = 256;
constexpr double kU = 1.0 / 16777216.0;  // 2^-24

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

std::string statusText(const Status& status) {
    return "code=" + std::to_string(static_cast<int>(status.code)) + " stage='" + status.stage +
           "' object=" + std::to_string(status.object) + " message='" + status.message + "'";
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
        error = "allocate failed: " + statusText(status);
        return false;
    }
    cpu = static_cast<float*>(pointer);
    return true;
}

// 分配 count + kSentinelFloats 个 float，并把整块填成哨兵。
bool allocSentinel(BufferPool& pool, std::size_t count, BufferId& id, float*& cpu,
                   std::string& error) {
    if (!allocFloats(pool, count + kSentinelFloats, id, cpu, error)) {
        return false;
    }
    for (std::size_t i = 0; i < count + kSentinelFloats; ++i) {
        cpu[i] = sentinelFloat();
    }
    return true;
}

bool checkSentinel(const float* cpu, std::size_t count, const char* what, std::string& failure) {
    for (std::size_t i = 0; i < kSentinelFloats; ++i) {
        if (!sameBits(cpu[count + i], sentinelFloat())) {
            failure = std::string(what) + ": sentinel tail modified at index " +
                      std::to_string(count + i);
            return false;
        }
    }
    return true;
}

// ---- 期望文件读取 ----

struct Case {
    std::string name;
    std::uint32_t n_heads = 0;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t max_ctx = 0;
    std::uint32_t pos_start = 0;
    std::uint32_t seq_len = 0;
    float scale = 0.0f;
    double atol = 0.0;
    double rtol = 0.0;
    double vmax = 0.0;
    double smax = 0.0;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> expected;
};

bool readBinaryFile(const std::string& path, std::vector<std::uint8_t>& out, std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot open file: " + path;
        return false;
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    if (size < 0) {
        error = "cannot size file: " + path;
        return false;
    }
    out.resize(static_cast<std::size_t>(size));
    if (size > 0) {
        stream.read(reinterpret_cast<char*>(out.data()), size);
        if (static_cast<std::streamoff>(stream.gcount()) != size) {
            error = "short read on " + path;
            return false;
        }
    }
    return true;
}

bool parseUnsigned(const std::string& token, std::uint64_t& out) {
    if (token.empty() || token[0] == '-') {
        return false;
    }
    char* end = nullptr;
    const unsigned long long value = std::strtoull(token.c_str(), &end, 10);
    if (end == token.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<std::uint64_t>(value);
    return true;
}

bool parseDouble(const std::string& token, double& out) {
    if (token.empty()) {
        return false;
    }
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0') {
        return false;
    }
    out = value;
    return true;
}

bool loadFloats(const std::string& path, std::size_t expectedCount, std::vector<float>& out,
                std::string& error) {
    std::vector<std::uint8_t> bytes;
    if (!readBinaryFile(path, bytes, error)) {
        return false;
    }
    if (bytes.size() != expectedCount * sizeof(float)) {
        error = path + ": size " + std::to_string(bytes.size()) + " != expected " +
                std::to_string(expectedCount * sizeof(float));
        return false;
    }
    out.resize(expectedCount);
    if (!out.empty()) {
        std::memcpy(out.data(), bytes.data(), bytes.size());
    }
    return true;
}

bool loadCase(const std::string& dir, const std::string& name, Case& out, std::string& error) {
    const std::string path = dir + "/" + name + ".txt";
    std::ifstream stream(path);
    if (!stream) {
        error = "cannot open meta file: " + path;
        return false;
    }
    std::map<std::string, std::string> meta;
    std::string line;
    while (std::getline(stream, line)) {
        if (line.empty()) {
            continue;
        }
        const std::size_t space = line.find(' ');
        if (space == std::string::npos) {
            error = path + ": malformed line '" + line + "'";
            return false;
        }
        meta[line.substr(0, space)] = line.substr(space + 1);
    }
    auto getU32 = [&](const char* key, std::uint32_t& value) -> bool {
        const auto it = meta.find(key);
        std::uint64_t parsed = 0;
        if (it == meta.end() || !parseUnsigned(it->second, parsed) || parsed > 0xFFFFFFFFull) {
            error = path + ": bad or missing key '" + key + "'";
            return false;
        }
        value = static_cast<std::uint32_t>(parsed);
        return true;
    };
    auto getDouble = [&](const char* key, double& value) -> bool {
        const auto it = meta.find(key);
        if (it == meta.end() || !parseDouble(it->second, value)) {
            error = path + ": bad or missing key '" + key + "'";
            return false;
        }
        return true;
    };
    out.name = name;
    double scale = 0.0;
    if (!getU32("n_heads", out.n_heads) || !getU32("n_kv_heads", out.n_kv_heads) ||
        !getU32("head_dim", out.head_dim) || !getU32("max_ctx", out.max_ctx) ||
        !getU32("pos_start", out.pos_start) || !getU32("seq_len", out.seq_len) ||
        !getDouble("scale", scale) || !getDouble("atol", out.atol) ||
        !getDouble("rtol", out.rtol) || !getDouble("vmax", out.vmax) ||
        !getDouble("smax", out.smax)) {
        return false;
    }
    out.scale = static_cast<float>(scale);
    const auto qIt = meta.find("q_file");
    const auto kIt = meta.find("k_file");
    const auto vIt = meta.find("v_file");
    const auto outIt = meta.find("out_file");
    if (qIt == meta.end() || kIt == meta.end() || vIt == meta.end() || outIt == meta.end()) {
        error = path + ": missing file keys";
        return false;
    }
    const std::size_t qCount = static_cast<std::size_t>(out.seq_len) * out.n_heads * out.head_dim;
    const std::size_t kvCount =
        static_cast<std::size_t>(out.seq_len) * out.n_kv_heads * out.head_dim;
    if (!loadFloats(dir + "/" + qIt->second, qCount, out.q, error) ||
        !loadFloats(dir + "/" + kIt->second, kvCount, out.k, error) ||
        !loadFloats(dir + "/" + vIt->second, kvCount, out.v, error) ||
        !loadFloats(dir + "/" + outIt->second, qCount, out.expected, error)) {
        return false;
    }
    return true;
}

// ---- 对照辅助 ----

bool compareExpected(const float* actual, const std::vector<float>& expected, double atol,
                     double rtol, std::string& failure, double& maxAbs) {
    maxAbs = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = static_cast<double>(expected[i]);
        if (std::isnan(a) && std::isnan(e)) {
            continue;
        }
        if (std::isnan(a) || std::isnan(e)) {
            failure = "index " + std::to_string(i) + ": nan mismatch (actual=" +
                      std::to_string(a) + " expected=" + std::to_string(e) + ")";
            return false;
        }
        const double diff = std::fabs(a - e);
        if (diff > maxAbs) {
            maxAbs = diff;
        }
        const double limit = atol + rtol * std::fabs(e);
        if (!(diff <= limit)) {
            std::ostringstream text;
            text << "index " << i << ": actual=" << a << " expected=" << e
                 << " diff=" << diff << " limit=" << limit;
            failure = text.str();
            return false;
        }
    }
    return true;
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

// 跨 dispatch 判据（§9.1）：rtol = 4u、atol = f32_ceil(4u·Vmax)，且逐行 argmax 不变。
bool compareCross(const float* a, const float* b, std::size_t count, std::uint32_t head_dim,
                  double vmax, std::string& failure, double& maxAbs) {
    maxAbs = 0.0;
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
        if (diff > maxAbs) {
            maxAbs = diff;
        }
        const double limit = atol + rtol * std::fabs(db);
        if (!(diff <= limit)) {
            std::ostringstream text;
            text << "cross index " << i << ": a=" << da << " b=" << db << " diff=" << diff
                 << " limit=" << limit;
            failure = text.str();
            return false;
        }
    }
    const std::size_t rows = count / head_dim;
    for (std::size_t row = 0; row < rows; ++row) {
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

// 读回 kv_state 中 (kind, kv_head, pos, d) 的期望值：K/V 来自输入 k/v。
std::size_t kvStateIndex(std::uint32_t n_kv_heads, std::uint32_t max_ctx,
                         std::uint32_t head_dim, std::uint32_t kind, std::uint32_t kvh,
                         std::uint32_t pos, std::uint32_t d) {
    return ((static_cast<std::size_t>(kind) * n_kv_heads + kvh) * max_ctx + pos) * head_dim + d;
}

// 数值 prefill 用例：输入来自期望文件，输出与参照对照 + kv_state 写入核对 + 哨兵。
bool runNumericCase(const std::string& dir, const std::string& name, std::string& failure,
                    double& maxAbsOut, double& smaxOut) {
    Case c;
    std::string error;
    if (!loadCase(dir, name, c, error)) {
        failure = error;
        return false;
    }
    smaxOut = c.smax;
    Fixture f;
    const std::size_t qCount = static_cast<std::size_t>(c.seq_len) * c.n_heads * c.head_dim;
    const std::size_t kvInCount =
        static_cast<std::size_t>(c.seq_len) * c.n_kv_heads * c.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * c.n_kv_heads * c.max_ctx * c.head_dim;
    BufferId qId = 0;
    BufferId kId = 0;
    BufferId vId = 0;
    BufferId kvId = 0;
    BufferId outId = 0;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kv = nullptr;
    float* out = nullptr;
    if (!allocSentinel(f.pool, qCount, qId, q, error) ||
        !allocSentinel(f.pool, kvInCount, kId, k, error) ||
        !allocSentinel(f.pool, kvInCount, vId, v, error) ||
        !allocSentinel(f.pool, kvStateCount, kvId, kv, error) ||
        !allocSentinel(f.pool, qCount, outId, out, error)) {
        failure = error;
        return false;
    }
    std::memcpy(q, c.q.data(), qCount * sizeof(float));
    std::memcpy(k, c.k.data(), kvInCount * sizeof(float));
    std::memcpy(v, c.v.data(), kvInCount * sizeof(float));

    const Status st = rt::attention_prefill(f.cache, f.queues, qId, kId, vId, kvId, outId,
                                            c.n_heads, c.n_kv_heads, c.head_dim, c.max_ctx,
                                            c.pos_start, c.seq_len, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "attention_prefill returned non-Ok: " + statusText(st);
        return false;
    }
    if (st.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + st.task;
        return false;
    }
    if (f.cache.compileCount() != 1 || f.cache.hitCount() != 0) {
        failure = "expected compileCount=1 hitCount=0 after first prefill, got compile=" +
                  std::to_string(f.cache.compileCount()) + " hit=" +
                  std::to_string(f.cache.hitCount());
        return false;
    }
    if (!compareExpected(out, c.expected, c.atol, c.rtol, failure, maxAbsOut)) {
        return false;
    }
    if (!checkSentinel(out, qCount, "out", failure) ||
        !checkSentinel(kv, kvStateCount, "kv_state", failure)) {
        return false;
    }
    // kv_state 核对：本块写入的 [pos_start, pos_start+seq_len) 逐位等于输入 k/v，
    // 其余位置保持哨兵。
    for (std::uint32_t kind = 0; kind < 2; ++kind) {
        for (std::uint32_t kvh = 0; kvh < c.n_kv_heads; ++kvh) {
            for (std::uint32_t p = 0; p < c.max_ctx; ++p) {
                for (std::uint32_t d = 0; d < c.head_dim; ++d) {
                    const std::size_t idx = kvStateIndex(c.n_kv_heads, c.max_ctx, c.head_dim,
                                                         kind, kvh, p, d);
                    if (p >= c.pos_start && p < c.pos_start + c.seq_len) {
                        const std::uint32_t t = p - c.pos_start;
                        const std::size_t src =
                            (static_cast<std::size_t>(t) * c.n_kv_heads + kvh) * c.head_dim + d;
                        const float want = (kind == 0) ? k[src] : v[src];
                        if (!sameBits(kv[idx], want)) {
                            failure = "kv_state mismatch at kind=" + std::to_string(kind) +
                                      " kvh=" + std::to_string(kvh) + " p=" + std::to_string(p) +
                                      " d=" + std::to_string(d);
                            return false;
                        }
                    } else if (!sameBits(kv[idx], sentinelFloat())) {
                        failure = "kv_state wrote outside [pos_start, pos_start+seq_len) at kind=" +
                                  std::to_string(kind) + " kvh=" + std::to_string(kvh) +
                                  " p=" + std::to_string(p);
                        return false;
                    }
                }
            }
        }
    }
    if (f.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a completed batch";
        return false;
    }
    f.pool.release(outId, kTask);
    f.pool.release(kvId, kTask);
    f.pool.release(vId, kTask);
    f.pool.release(kId, kTask);
    f.pool.release(qId, kTask);
    return true;
}

// decode 用例：先 prefill 写满 kv_state，再对位置 pos 调 attention_decode。
// 核对：与参照一致、与 prefill 输出跨 dispatch 一致（容差 + argmax）、
// decode 不写 kv_state（调用前后逐位相同）。
bool runDecodeCase(const std::string& dir, const std::string& prefillName, std::uint32_t pos,
                   std::string& failure, double& maxAbsOut) {
    Case c;
    std::string error;
    if (!loadCase(dir, prefillName, c, error)) {
        failure = error;
        return false;
    }
    Fixture f;
    const std::size_t qCount = static_cast<std::size_t>(c.seq_len) * c.n_heads * c.head_dim;
    const std::size_t kvInCount =
        static_cast<std::size_t>(c.seq_len) * c.n_kv_heads * c.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * c.n_kv_heads * c.max_ctx * c.head_dim;
    BufferId qId = 0;
    BufferId kId = 0;
    BufferId vId = 0;
    BufferId kvId = 0;
    BufferId outId = 0;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kv = nullptr;
    float* out = nullptr;
    if (!allocSentinel(f.pool, qCount, qId, q, error) ||
        !allocSentinel(f.pool, kvInCount, kId, k, error) ||
        !allocSentinel(f.pool, kvInCount, vId, v, error) ||
        !allocSentinel(f.pool, kvStateCount, kvId, kv, error) ||
        !allocSentinel(f.pool, qCount, outId, out, error)) {
        failure = error;
        return false;
    }
    std::memcpy(q, c.q.data(), qCount * sizeof(float));
    std::memcpy(k, c.k.data(), kvInCount * sizeof(float));
    std::memcpy(v, c.v.data(), kvInCount * sizeof(float));
    Status st = rt::attention_prefill(f.cache, f.queues, qId, kId, vId, kvId, outId, c.n_heads,
                                      c.n_kv_heads, c.head_dim, c.max_ctx, c.pos_start, c.seq_len,
                                      c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "prefill before decode failed: " + statusText(st);
        return false;
    }
    std::vector<float> kvSnapshot(kvStateCount);
    std::memcpy(kvSnapshot.data(), kv, kvStateCount * sizeof(float));

    const std::size_t rowCount = static_cast<std::size_t>(c.n_heads) * c.head_dim;
    BufferId qDecId = 0;
    BufferId outDecId = 0;
    float* qDec = nullptr;
    float* outDec = nullptr;
    if (!allocSentinel(f.pool, rowCount, qDecId, qDec, error) ||
        !allocSentinel(f.pool, rowCount, outDecId, outDec, error)) {
        failure = error;
        return false;
    }
    std::memcpy(qDec, q + static_cast<std::size_t>(pos) * rowCount, rowCount * sizeof(float));

    st = rt::attention_decode(f.cache, f.queues, qDecId, kvId, outDecId, c.n_heads, c.n_kv_heads,
                              c.head_dim, c.max_ctx, pos, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "attention_decode returned non-Ok: " + statusText(st);
        return false;
    }
    if (st.task != std::string(kTask)) {
        failure = "decode: expected task=" + std::string(kTask) + ", got " + st.task;
        return false;
    }
    if (f.cache.compileCount() != 2 || f.cache.hitCount() != 0) {
        failure = "expected compileCount=2 hitCount=0 after first decode, got compile=" +
                  std::to_string(f.cache.compileCount()) + " hit=" +
                  std::to_string(f.cache.hitCount());
        return false;
    }
    if (std::memcmp(kv, kvSnapshot.data(), kvStateCount * sizeof(float)) != 0) {
        failure = "attention_decode modified kv_state (must be read-only)";
        return false;
    }
    std::vector<float> expectedRow(c.expected.begin() + static_cast<std::size_t>(pos) * rowCount,
                                   c.expected.begin() +
                                       static_cast<std::size_t>(pos + 1) * rowCount);
    if (!compareExpected(outDec, expectedRow, c.atol, c.rtol, failure, maxAbsOut)) {
        return false;
    }
    double crossAbs = 0.0;
    if (!compareCross(outDec, out + static_cast<std::size_t>(pos) * rowCount, rowCount,
                      c.head_dim, c.vmax, failure, crossAbs)) {
        return false;
    }
    if (crossAbs > maxAbsOut) {
        maxAbsOut = crossAbs;
    }
    if (!checkSentinel(outDec, rowCount, "decode out", failure)) {
        return false;
    }
    f.pool.release(outDecId, kTask);
    f.pool.release(qDecId, kTask);
    f.pool.release(outId, kTask);
    f.pool.release(kvId, kTask);
    f.pool.release(vId, kTask);
    f.pool.release(kId, kTask);
    f.pool.release(qId, kTask);
    return true;
}

// prefill vs 逐步 decode：对 prefill_t8 的每个位置 t 调 decode(pos=t)，与
// prefill 输出跨 dispatch 对照（容差 ≤4u + argmax 不变）。
bool runPrefillVsDecode(const std::string& dir, const std::string& name, std::string& failure,
                        double& maxAbsOut) {
    Case c;
    std::string error;
    if (!loadCase(dir, name, c, error)) {
        failure = error;
        return false;
    }
    Fixture f;
    const std::size_t qCount = static_cast<std::size_t>(c.seq_len) * c.n_heads * c.head_dim;
    const std::size_t kvInCount =
        static_cast<std::size_t>(c.seq_len) * c.n_kv_heads * c.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * c.n_kv_heads * c.max_ctx * c.head_dim;
    const std::size_t rowCount = static_cast<std::size_t>(c.n_heads) * c.head_dim;
    BufferId qId = 0;
    BufferId kId = 0;
    BufferId vId = 0;
    BufferId kvId = 0;
    BufferId outId = 0;
    BufferId qDecId = 0;
    BufferId outDecId = 0;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kv = nullptr;
    float* out = nullptr;
    float* qDec = nullptr;
    float* outDec = nullptr;
    if (!allocSentinel(f.pool, qCount, qId, q, error) ||
        !allocSentinel(f.pool, kvInCount, kId, k, error) ||
        !allocSentinel(f.pool, kvInCount, vId, v, error) ||
        !allocSentinel(f.pool, kvStateCount, kvId, kv, error) ||
        !allocSentinel(f.pool, qCount, outId, out, error) ||
        !allocSentinel(f.pool, rowCount, qDecId, qDec, error) ||
        !allocSentinel(f.pool, rowCount, outDecId, outDec, error)) {
        failure = error;
        return false;
    }
    std::memcpy(q, c.q.data(), qCount * sizeof(float));
    std::memcpy(k, c.k.data(), kvInCount * sizeof(float));
    std::memcpy(v, c.v.data(), kvInCount * sizeof(float));
    Status st = rt::attention_prefill(f.cache, f.queues, qId, kId, vId, kvId, outId, c.n_heads,
                                      c.n_kv_heads, c.head_dim, c.max_ctx, c.pos_start, c.seq_len,
                                      c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "prefill failed: " + statusText(st);
        return false;
    }
    maxAbsOut = 0.0;
    for (std::uint32_t t = 0; t < c.seq_len; ++t) {
        std::memcpy(qDec, q + static_cast<std::size_t>(t) * rowCount, rowCount * sizeof(float));
        st = rt::attention_decode(f.cache, f.queues, qDecId, kvId, outDecId, c.n_heads,
                                  c.n_kv_heads, c.head_dim, c.max_ctx, t, c.scale, kTask);
        if (st.code != Status::Code::Ok) {
            failure = "decode at t=" + std::to_string(t) + " failed: " + statusText(st);
            return false;
        }
        double crossAbs = 0.0;
        if (!compareCross(outDec, out + static_cast<std::size_t>(t) * rowCount, rowCount,
                          c.head_dim, c.vmax, failure, crossAbs)) {
            failure = "t=" + std::to_string(t) + ": " + failure;
            return false;
        }
        if (crossAbs > maxAbsOut) {
            maxAbsOut = crossAbs;
        }
    }
    // prefill 编译 1 次；decode 首次编译 1 次、其余 7 次命中。
    if (f.cache.compileCount() != 2 || f.cache.hitCount() != c.seq_len - 1) {
        failure = "expected compileCount=2 hitCount=" + std::to_string(c.seq_len - 1) +
                  ", got compile=" + std::to_string(f.cache.compileCount()) + " hit=" +
                  std::to_string(f.cache.hitCount());
        return false;
    }
    f.pool.release(outDecId, kTask);
    f.pool.release(qDecId, kTask);
    f.pool.release(outId, kTask);
    f.pool.release(kvId, kTask);
    f.pool.release(vId, kTask);
    f.pool.release(kId, kTask);
    f.pool.release(qId, kTask);
    return true;
}

// KV 跨块：先写 [0,4) 再写 [4,8) 与一次写 [0,8) 对比。
bool runCrossChunk(const std::string& dir, const std::string& name, std::string& failure,
                   double& maxAbsOut) {
    Case c;
    std::string error;
    if (!loadCase(dir, name, c, error)) {
        failure = error;
        return false;
    }
    if (c.seq_len != 8 || c.pos_start != 0 || c.max_ctx != 8) {
        failure = "cross-chunk case must be seq_len=8 pos_start=0 max_ctx=8";
        return false;
    }
    const std::size_t qCount = static_cast<std::size_t>(c.seq_len) * c.n_heads * c.head_dim;
    const std::size_t kvInCount =
        static_cast<std::size_t>(c.seq_len) * c.n_kv_heads * c.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * c.n_kv_heads * c.max_ctx * c.head_dim;
    const std::size_t rowCount = static_cast<std::size_t>(c.n_heads) * c.head_dim;
    const std::size_t halfQ = 4 * rowCount;
    const std::size_t halfKv = 4 * static_cast<std::size_t>(c.n_kv_heads) * c.head_dim;

    // 一次写 [0,8)（基准 A）。
    Fixture fa;
    BufferId qA = 0;
    BufferId kA = 0;
    BufferId vA = 0;
    BufferId kvA = 0;
    BufferId outA = 0;
    float* qAp = nullptr;
    float* kAp = nullptr;
    float* vAp = nullptr;
    float* kvAp = nullptr;
    float* outAp = nullptr;
    if (!allocSentinel(fa.pool, qCount, qA, qAp, error) ||
        !allocSentinel(fa.pool, kvInCount, kA, kAp, error) ||
        !allocSentinel(fa.pool, kvInCount, vA, vAp, error) ||
        !allocSentinel(fa.pool, kvStateCount, kvA, kvAp, error) ||
        !allocSentinel(fa.pool, qCount, outA, outAp, error)) {
        failure = error;
        return false;
    }
    std::memcpy(qAp, c.q.data(), qCount * sizeof(float));
    std::memcpy(kAp, c.k.data(), kvInCount * sizeof(float));
    std::memcpy(vAp, c.v.data(), kvInCount * sizeof(float));
    Status st = rt::attention_prefill(fa.cache, fa.queues, qA, kA, vA, kvA, outA, c.n_heads,
                                      c.n_kv_heads, c.head_dim, c.max_ctx, 0, c.seq_len,
                                      c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "one-shot prefill failed: " + statusText(st);
        return false;
    }

    // 切块写：[0,4) 再 [4,8)（B）。
    Fixture fb;
    BufferId qB0 = 0;
    BufferId kB0 = 0;
    BufferId vB0 = 0;
    BufferId qB1 = 0;
    BufferId kB1 = 0;
    BufferId vB1 = 0;
    BufferId kvB = 0;
    BufferId outB0 = 0;
    BufferId outB1 = 0;
    float* qB0p = nullptr;
    float* kB0p = nullptr;
    float* vB0p = nullptr;
    float* qB1p = nullptr;
    float* kB1p = nullptr;
    float* vB1p = nullptr;
    float* kvBp = nullptr;
    float* outB0p = nullptr;
    float* outB1p = nullptr;
    if (!allocSentinel(fb.pool, halfQ, qB0, qB0p, error) ||
        !allocSentinel(fb.pool, halfKv, kB0, kB0p, error) ||
        !allocSentinel(fb.pool, halfKv, vB0, vB0p, error) ||
        !allocSentinel(fb.pool, halfQ, qB1, qB1p, error) ||
        !allocSentinel(fb.pool, halfKv, kB1, kB1p, error) ||
        !allocSentinel(fb.pool, halfKv, vB1, vB1p, error) ||
        !allocSentinel(fb.pool, kvStateCount, kvB, kvBp, error) ||
        !allocSentinel(fb.pool, halfQ, outB0, outB0p, error) ||
        !allocSentinel(fb.pool, halfQ, outB1, outB1p, error)) {
        failure = error;
        return false;
    }
    std::memcpy(qB0p, c.q.data(), halfQ * sizeof(float));
    std::memcpy(qB1p, c.q.data() + halfQ, halfQ * sizeof(float));
    std::memcpy(kB0p, c.k.data(), halfKv * sizeof(float));
    std::memcpy(kB1p, c.k.data() + halfKv, halfKv * sizeof(float));
    std::memcpy(vB0p, c.v.data(), halfKv * sizeof(float));
    std::memcpy(vB1p, c.v.data() + halfKv, halfKv * sizeof(float));
    st = rt::attention_prefill(fb.cache, fb.queues, qB0, kB0, vB0, kvB, outB0, c.n_heads,
                               c.n_kv_heads, c.head_dim, c.max_ctx, 0, 4, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "chunk [0,4) failed: " + statusText(st);
        return false;
    }
    // 第一块写完后：kv_state 的 [0,4) 是输入 K/V，[4,8) 仍是哨兵。
    for (std::uint32_t kind = 0; kind < 2; ++kind) {
        for (std::uint32_t kvh = 0; kvh < c.n_kv_heads; ++kvh) {
            for (std::uint32_t p = 0; p < c.max_ctx; ++p) {
                for (std::uint32_t d = 0; d < c.head_dim; ++d) {
                    const std::size_t idx =
                        kvStateIndex(c.n_kv_heads, c.max_ctx, c.head_dim, kind, kvh, p, d);
                    if (p < 4) {
                        const std::size_t src =
                            (static_cast<std::size_t>(p) * c.n_kv_heads + kvh) * c.head_dim + d;
                        const float want = (kind == 0) ? c.k[src] : c.v[src];
                        if (!sameBits(kvBp[idx], want)) {
                            failure = "chunk [0,4): kv_state mismatch";
                            return false;
                        }
                    } else if (!sameBits(kvBp[idx], sentinelFloat())) {
                        failure = "chunk [0,4): kv_state wrote beyond [0,4)";
                        return false;
                    }
                }
            }
        }
    }
    st = rt::attention_prefill(fb.cache, fb.queues, qB1, kB1, vB1, kvB, outB1, c.n_heads,
                               c.n_kv_heads, c.head_dim, c.max_ctx, 4, 4, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "chunk [4,8) failed: " + statusText(st);
        return false;
    }
    // 前 4 个位置：切块与一次写逐位相同（因果性：后一块不影响前一块）。
    if (std::memcmp(outB0p, outAp, halfQ * sizeof(float)) != 0) {
        failure = "chunked past positions 0..3 differ bitwise from one-shot";
        return false;
    }
    // 后 4 个位置：跨 dispatch 容差 + argmax 不变。
    maxAbsOut = 0.0;
    if (!compareCross(outB1p, outAp + halfQ, halfQ, c.head_dim, c.vmax, failure, maxAbsOut)) {
        return false;
    }
    // kv_state 整块逐位相同。
    if (std::memcmp(kvBp, kvAp, kvStateCount * sizeof(float)) != 0) {
        failure = "chunked kv_state differs bitwise from one-shot";
        return false;
    }
    if (!checkSentinel(outB1p, halfQ, "chunk out[4,8)", failure)) {
        return false;
    }
    return true;
}

// 因果性（严格逐位）：改未来 token 的 q/k/v 不影响过去；只跑前缀与跑全长
// 的前缀输出逐位相同。
bool runCausality(const std::string& dir, const std::string& name, std::string& failure) {
    Case c;
    std::string error;
    if (!loadCase(dir, name, c, error)) {
        failure = error;
        return false;
    }
    if (c.seq_len != 16 || c.pos_start != 0) {
        failure = "causality case must be prefill_t16";
        return false;
    }
    const std::size_t rowCount = static_cast<std::size_t>(c.n_heads) * c.head_dim;
    const std::size_t qCount = 16 * rowCount;
    const std::size_t kvInCount = 16 * static_cast<std::size_t>(c.n_kv_heads) * c.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * c.n_kv_heads * c.max_ctx * c.head_dim;
    const std::size_t halfQ = 8 * rowCount;
    const std::size_t halfKv = 8 * static_cast<std::size_t>(c.n_kv_heads) * c.head_dim;

    // A：原始 16 个 token。
    Fixture fa;
    BufferId qA = 0;
    BufferId kA = 0;
    BufferId vA = 0;
    BufferId kvA = 0;
    BufferId outA = 0;
    float* qAp = nullptr;
    float* kAp = nullptr;
    float* vAp = nullptr;
    float* kvAp = nullptr;
    float* outAp = nullptr;
    if (!allocSentinel(fa.pool, qCount, qA, qAp, error) ||
        !allocSentinel(fa.pool, kvInCount, kA, kAp, error) ||
        !allocSentinel(fa.pool, kvInCount, vA, vAp, error) ||
        !allocSentinel(fa.pool, kvStateCount, kvA, kvAp, error) ||
        !allocSentinel(fa.pool, qCount, outA, outAp, error)) {
        failure = error;
        return false;
    }
    std::memcpy(qAp, c.q.data(), qCount * sizeof(float));
    std::memcpy(kAp, c.k.data(), kvInCount * sizeof(float));
    std::memcpy(vAp, c.v.data(), kvInCount * sizeof(float));
    Status st = rt::attention_prefill(fa.cache, fa.queues, qA, kA, vA, kvA, outA, c.n_heads,
                                      c.n_kv_heads, c.head_dim, c.max_ctx, 0, 16, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "causality baseline prefill failed: " + statusText(st);
        return false;
    }

    // B：改未来 token 8..15 的 q/k/v（取反；确保确实变了）。
    std::vector<float> q2 = c.q;
    std::vector<float> k2 = c.k;
    std::vector<float> v2 = c.v;
    for (std::size_t i = halfQ; i < qCount; ++i) {
        q2[i] = -q2[i];
    }
    for (std::size_t i = halfKv; i < kvInCount; ++i) {
        k2[i] = -k2[i];
        v2[i] = -v2[i];
    }
    Fixture fb;
    BufferId qB = 0;
    BufferId kB = 0;
    BufferId vB = 0;
    BufferId kvB = 0;
    BufferId outB = 0;
    float* qBp = nullptr;
    float* kBp = nullptr;
    float* vBp = nullptr;
    float* kvBp = nullptr;
    float* outBp = nullptr;
    if (!allocSentinel(fb.pool, qCount, qB, qBp, error) ||
        !allocSentinel(fb.pool, kvInCount, kB, kBp, error) ||
        !allocSentinel(fb.pool, kvInCount, vB, vBp, error) ||
        !allocSentinel(fb.pool, kvStateCount, kvB, kvBp, error) ||
        !allocSentinel(fb.pool, qCount, outB, outBp, error)) {
        failure = error;
        return false;
    }
    std::memcpy(qBp, q2.data(), qCount * sizeof(float));
    std::memcpy(kBp, k2.data(), kvInCount * sizeof(float));
    std::memcpy(vBp, v2.data(), kvInCount * sizeof(float));
    st = rt::attention_prefill(fb.cache, fb.queues, qB, kB, vB, kvB, outB, c.n_heads, c.n_kv_heads,
                               c.head_dim, c.max_ctx, 0, 16, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "causality modified prefill failed: " + statusText(st);
        return false;
    }
    if (std::memcmp(outAp, outBp, halfQ * sizeof(float)) != 0) {
        failure = "causality violated: future q/k/v change altered past positions 0..7";
        return false;
    }
    if (std::memcmp(outAp + halfQ, outBp + halfQ, halfQ * sizeof(float)) == 0) {
        failure = "future change had no effect on positions 8..15 (test data ineffective)";
        return false;
    }

    // C：只跑前 8 个 token（未来不存在），输出与 A 的前 8 个位置逐位相同。
    Fixture fc;
    BufferId qC = 0;
    BufferId kC = 0;
    BufferId vC = 0;
    BufferId kvC = 0;
    BufferId outC = 0;
    float* qCp = nullptr;
    float* kCp = nullptr;
    float* vCp = nullptr;
    float* kvCp = nullptr;
    float* outCp = nullptr;
    if (!allocSentinel(fc.pool, halfQ, qC, qCp, error) ||
        !allocSentinel(fc.pool, halfKv, kC, kCp, error) ||
        !allocSentinel(fc.pool, halfKv, vC, vCp, error) ||
        !allocSentinel(fc.pool, kvStateCount, kvC, kvCp, error) ||
        !allocSentinel(fc.pool, halfQ, outC, outCp, error)) {
        failure = error;
        return false;
    }
    std::memcpy(qCp, c.q.data(), halfQ * sizeof(float));
    std::memcpy(kCp, c.k.data(), halfKv * sizeof(float));
    std::memcpy(vCp, c.v.data(), halfKv * sizeof(float));
    st = rt::attention_prefill(fc.cache, fc.queues, qC, kC, vC, kvC, outC, c.n_heads, c.n_kv_heads,
                               c.head_dim, c.max_ctx, 0, 8, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "prefix-only prefill failed: " + statusText(st);
        return false;
    }
    if (std::memcmp(outCp, outAp, halfQ * sizeof(float)) != 0) {
        failure = "causality violated: prefix-only output differs from full-run prefix";
        return false;
    }
    return true;
}

// 确定性：prefill 与 decode 各连跑两次，第二次命中缓存，输出逐位相同。
bool runDeterminism(const std::string& dir, const std::string& name, std::string& failure) {
    Case c;
    std::string error;
    if (!loadCase(dir, name, c, error)) {
        failure = error;
        return false;
    }
    Fixture f;
    const std::size_t qCount = static_cast<std::size_t>(c.seq_len) * c.n_heads * c.head_dim;
    const std::size_t kvInCount =
        static_cast<std::size_t>(c.seq_len) * c.n_kv_heads * c.head_dim;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * c.n_kv_heads * c.max_ctx * c.head_dim;
    const std::size_t rowCount = static_cast<std::size_t>(c.n_heads) * c.head_dim;
    BufferId qId = 0;
    BufferId kId = 0;
    BufferId vId = 0;
    BufferId kvId = 0;
    BufferId outId = 0;
    BufferId qDecId = 0;
    BufferId outDecId = 0;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kv = nullptr;
    float* out = nullptr;
    float* qDec = nullptr;
    float* outDec = nullptr;
    if (!allocSentinel(f.pool, qCount, qId, q, error) ||
        !allocSentinel(f.pool, kvInCount, kId, k, error) ||
        !allocSentinel(f.pool, kvInCount, vId, v, error) ||
        !allocSentinel(f.pool, kvStateCount, kvId, kv, error) ||
        !allocSentinel(f.pool, qCount, outId, out, error) ||
        !allocSentinel(f.pool, rowCount, qDecId, qDec, error) ||
        !allocSentinel(f.pool, rowCount, outDecId, outDec, error)) {
        failure = error;
        return false;
    }
    std::memcpy(q, c.q.data(), qCount * sizeof(float));
    std::memcpy(k, c.k.data(), kvInCount * sizeof(float));
    std::memcpy(v, c.v.data(), kvInCount * sizeof(float));
    Status st = rt::attention_prefill(f.cache, f.queues, qId, kId, vId, kvId, outId, c.n_heads,
                                      c.n_kv_heads, c.head_dim, c.max_ctx, c.pos_start, c.seq_len,
                                      c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "determinism first prefill failed: " + statusText(st);
        return false;
    }
    if (f.cache.compileCount() != 1 || f.cache.hitCount() != 0) {
        failure = "determinism: first prefill did not compile exactly once";
        return false;
    }
    std::vector<float> firstOut(out, out + qCount);
    std::vector<float> firstKv(kv, kv + kvStateCount);
    st = rt::attention_prefill(f.cache, f.queues, qId, kId, vId, kvId, outId, c.n_heads,
                               c.n_kv_heads, c.head_dim, c.max_ctx, c.pos_start, c.seq_len,
                               c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "determinism second prefill failed: " + statusText(st);
        return false;
    }
    if (f.cache.compileCount() != 1 || f.cache.hitCount() != 1) {
        failure = "determinism: second prefill did not hit the cache exactly once";
        return false;
    }
    if (std::memcmp(firstOut.data(), out, qCount * sizeof(float)) != 0 ||
        std::memcmp(firstKv.data(), kv, kvStateCount * sizeof(float)) != 0) {
        failure = "prefill repeated run differs bitwise";
        return false;
    }

    const std::uint32_t pos = c.seq_len - 1;
    std::memcpy(qDec, q + static_cast<std::size_t>(pos) * rowCount, rowCount * sizeof(float));
    st = rt::attention_decode(f.cache, f.queues, qDecId, kvId, outDecId, c.n_heads, c.n_kv_heads,
                              c.head_dim, c.max_ctx, pos, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "determinism first decode failed: " + statusText(st);
        return false;
    }
    if (f.cache.compileCount() != 2 || f.cache.hitCount() != 1) {
        failure = "determinism: first decode did not compile exactly once";
        return false;
    }
    std::vector<float> firstDec(outDec, outDec + rowCount);
    st = rt::attention_decode(f.cache, f.queues, qDecId, kvId, outDecId, c.n_heads, c.n_kv_heads,
                              c.head_dim, c.max_ctx, pos, c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "determinism second decode failed: " + statusText(st);
        return false;
    }
    if (f.cache.compileCount() != 2 || f.cache.hitCount() != 2) {
        failure = "determinism: second decode did not hit the cache exactly once";
        return false;
    }
    if (std::memcmp(firstDec.data(), outDec, rowCount * sizeof(float)) != 0) {
        failure = "decode repeated run differs bitwise";
        return false;
    }
    return true;
}

// decode 与 prefill(seq_len=1) 交叉校验：同一位置（prefill_t8 的 t=0..7），
// 两条路径输出按跨 dispatch 判据对照（rtol=4u、atol=f32_ceil(4u·Vmax)、逐行
// argmax 不变）；两条路径是不同内核（attention_prefill_main / decode_main），
// 不要求逐位相同，逐位相同的行数只作诊断打印。
bool runPrefill1VsDecode(const std::string& dir, const std::string& name, std::string& failure,
                         double& maxAbsOut, int& bitwiseRowsOut) {
    Case c;
    std::string error;
    if (!loadCase(dir, name, c, error)) {
        failure = error;
        return false;
    }
    if (c.seq_len != 8 || c.pos_start != 0) {
        failure = "prefill(1)-vs-decode case must use prefill_t8";
        return false;
    }
    Fixture f;
    const std::size_t rowCount = static_cast<std::size_t>(c.n_heads) * c.head_dim;
    const std::size_t kvRow = static_cast<std::size_t>(c.n_kv_heads) * c.head_dim;
    const std::size_t qCount = c.seq_len * rowCount;
    const std::size_t kvInCount = c.seq_len * kvRow;
    const std::size_t kvStateCount =
        static_cast<std::size_t>(2) * c.n_kv_heads * c.max_ctx * c.head_dim;
    BufferId qId = 0;
    BufferId kId = 0;
    BufferId vId = 0;
    BufferId kvId = 0;
    BufferId outId = 0;
    BufferId q1Id = 0;
    BufferId k1Id = 0;
    BufferId v1Id = 0;
    BufferId out1Id = 0;
    BufferId outDecId = 0;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kv = nullptr;
    float* out = nullptr;
    float* q1 = nullptr;
    float* k1 = nullptr;
    float* v1 = nullptr;
    float* out1 = nullptr;
    float* outDec = nullptr;
    if (!allocSentinel(f.pool, qCount, qId, q, error) ||
        !allocSentinel(f.pool, kvInCount, kId, k, error) ||
        !allocSentinel(f.pool, kvInCount, vId, v, error) ||
        !allocSentinel(f.pool, kvStateCount, kvId, kv, error) ||
        !allocSentinel(f.pool, qCount, outId, out, error) ||
        !allocSentinel(f.pool, rowCount, q1Id, q1, error) ||
        !allocSentinel(f.pool, kvRow, k1Id, k1, error) ||
        !allocSentinel(f.pool, kvRow, v1Id, v1, error) ||
        !allocSentinel(f.pool, rowCount, out1Id, out1, error) ||
        !allocSentinel(f.pool, rowCount, outDecId, outDec, error)) {
        failure = error;
        return false;
    }
    std::memcpy(q, c.q.data(), qCount * sizeof(float));
    std::memcpy(k, c.k.data(), kvInCount * sizeof(float));
    std::memcpy(v, c.v.data(), kvInCount * sizeof(float));
    Status st = rt::attention_prefill(f.cache, f.queues, qId, kId, vId, kvId, outId, c.n_heads,
                                      c.n_kv_heads, c.head_dim, c.max_ctx, 0, c.seq_len,
                                      c.scale, kTask);
    if (st.code != Status::Code::Ok) {
        failure = "baseline prefill failed: " + statusText(st);
        return false;
    }
    std::vector<float> kvSnapshot(kvStateCount);
    std::memcpy(kvSnapshot.data(), kv, kvStateCount * sizeof(float));
    maxAbsOut = 0.0;
    bitwiseRowsOut = 0;
    for (std::uint32_t t = 0; t < c.seq_len; ++t) {
        std::memcpy(q1, q + static_cast<std::size_t>(t) * rowCount, rowCount * sizeof(float));
        std::memcpy(k1, k + static_cast<std::size_t>(t) * kvRow, kvRow * sizeof(float));
        std::memcpy(v1, v + static_cast<std::size_t>(t) * kvRow, kvRow * sizeof(float));
        st = rt::attention_prefill(f.cache, f.queues, q1Id, k1Id, v1Id, kvId, out1Id, c.n_heads,
                                   c.n_kv_heads, c.head_dim, c.max_ctx, t, 1, c.scale, kTask);
        if (st.code != Status::Code::Ok) {
            failure = "prefill(seq_len=1) at t=" + std::to_string(t) + " failed: " +
                      statusText(st);
            return false;
        }
        st = rt::attention_decode(f.cache, f.queues, q1Id, kvId, outDecId, c.n_heads, c.n_kv_heads,
                                  c.head_dim, c.max_ctx, t, c.scale, kTask);
        if (st.code != Status::Code::Ok) {
            failure = "decode at t=" + std::to_string(t) + " failed: " + statusText(st);
            return false;
        }
        if (std::memcmp(out1, outDec, rowCount * sizeof(float)) == 0) {
            ++bitwiseRowsOut;
        }
        double crossAbs = 0.0;
        if (!compareCross(out1, outDec, rowCount, c.head_dim, c.vmax, failure, crossAbs)) {
            failure = "t=" + std::to_string(t) + ": " + failure;
            return false;
        }
        if (crossAbs > maxAbsOut) {
            maxAbsOut = crossAbs;
        }
        // 与完整 prefill 的输出也应一致（同一位置同一因果集合）。
        double fullAbs = 0.0;
        if (!compareCross(outDec, out + static_cast<std::size_t>(t) * rowCount, rowCount,
                          c.head_dim, c.vmax, failure, fullAbs)) {
            failure = "t=" + std::to_string(t) + " vs full prefill: " + failure;
            return false;
        }
        if (fullAbs > maxAbsOut) {
            maxAbsOut = fullAbs;
        }
    }
    if (std::memcmp(kv, kvSnapshot.data(), kvStateCount * sizeof(float)) != 0) {
        failure = "prefill(seq_len=1) rewrote kv_state with different values";
        return false;
    }
    return true;
}

// §14.2 实测：E04 rope_imrope 在 sections 退化 [32,0,0,0]、四轴同位置
// （pos = {p,p,p,p}，文本流广播口径）下对 qwen3 全 64 维 NEOX（freq_base=1e6）
// 的输出与 Python NEOX 参照一致；另核 sections=[11,11,10,0] 四轴同位置时也
// 与 NEOX 一致（广播位置下轴选择不影响每对的 theta）。
bool runRopeNeoxCase(const std::string& dir, std::string& failure, double& maxAbsOut) {
    const std::string metaPath = dir + "/rope_neox.txt";
    std::ifstream stream(metaPath);
    if (!stream) {
        failure = "cannot open " + metaPath;
        return false;
    }
    std::map<std::string, std::string> meta;
    std::string line;
    while (std::getline(stream, line)) {
        if (line.empty()) {
            continue;
        }
        const std::size_t space = line.find(' ');
        if (space == std::string::npos) {
            failure = metaPath + ": malformed line";
            return false;
        }
        meta[line.substr(0, space)] = line.substr(space + 1);
    }
    auto getDouble = [&](const char* key, double& value) -> bool {
        const auto it = meta.find(key);
        if (it == meta.end() || !parseDouble(it->second, value)) {
            failure = metaPath + ": bad or missing key '" + key + "'";
            return false;
        }
        return true;
    };
    double freqBase = 0.0;
    double atol = 0.0;
    double rtol = 0.0;
    std::uint32_t nDimsRot = 0;
    std::uint32_t headDim = 0;
    if (!getDouble("freq_base", freqBase) || !getDouble("atol", atol) ||
        !getDouble("rtol", rtol)) {
        return false;
    }
    {
        std::uint64_t parsed = 0;
        if (!parseUnsigned(meta["n_dims_rot"], parsed)) {
            failure = metaPath + ": bad n_dims_rot";
            return false;
        }
        nDimsRot = static_cast<std::uint32_t>(parsed);
        if (!parseUnsigned(meta["head_dim"], parsed)) {
            failure = metaPath + ": bad head_dim";
            return false;
        }
        headDim = static_cast<std::uint32_t>(parsed);
    }
    const auto xIt = meta.find("x_file");
    if (xIt == meta.end()) {
        failure = metaPath + ": missing x_file";
        return false;
    }
    const std::size_t n = headDim;
    std::vector<float> x;
    std::string error;
    if (!loadFloats(dir + "/" + xIt->second, n, x, error)) {
        failure = error;
        return false;
    }
    const std::uint32_t positions[] = {0, 1, 7, 100};
    Fixture f;
    BufferId xId = 0;
    BufferId yId = 0;
    float* xp = nullptr;
    float* yp = nullptr;
    if (!allocSentinel(f.pool, n, xId, xp, error) || !allocSentinel(f.pool, n, yId, yp, error)) {
        failure = error;
        return false;
    }
    maxAbsOut = 0.0;
    for (std::uint32_t pos : positions) {
        std::vector<float> expected;
        if (!loadFloats(dir + "/rope_neox_p" + std::to_string(pos) + ".bin", n, expected,
                        error)) {
            failure = error;
            return false;
        }
        std::memcpy(xp, x.data(), n * sizeof(float));
        rt::RopeParams p;
        p.n_heads = 1;
        p.head_dim = headDim;
        p.n_dims_rot = nDimsRot;
        p.freq_base = freqBase;
        p.sections = {nDimsRot / 2, 0, 0, 0};
        p.pos = {pos, pos, pos, pos};
        Status st = rt::rope(f.cache, f.queues, xId, yId, p, kTask);
        if (st.code != Status::Code::Ok) {
            failure = "rope_imrope (degenerate sections) failed: " + statusText(st);
            return false;
        }
        double maxAbs = 0.0;
        if (!compareExpected(yp, expected, atol, rtol, failure, maxAbs)) {
            failure = "rope neox pos=" + std::to_string(pos) + ": " + failure;
            return false;
        }
        if (maxAbs > maxAbsOut) {
            maxAbsOut = maxAbs;
        }
        if (!checkSentinel(yp, n, "rope out", failure)) {
            return false;
        }
    }
    // sections=[11,11,10,0]（qwen4exp 布局）在四轴同位置下也应与 NEOX 一致。
    {
        std::vector<float> expected;
        if (!loadFloats(dir + "/rope_neox_p7.bin", n, expected, error)) {
            failure = error;
            return false;
        }
        std::memcpy(xp, x.data(), n * sizeof(float));
        rt::RopeParams p;
        p.n_heads = 1;
        p.head_dim = headDim;
        p.n_dims_rot = nDimsRot;
        p.freq_base = freqBase;
        p.sections = {11, 11, 10, 0};
        p.pos = {7, 7, 7, 7};
        Status st = rt::rope(f.cache, f.queues, xId, yId, p, kTask);
        if (st.code != Status::Code::Ok) {
            failure = "rope_imrope (sections 11/11/10/0) failed: " + statusText(st);
            return false;
        }
        double maxAbs = 0.0;
        if (!compareExpected(yp, expected, atol, rtol, failure, maxAbs)) {
            failure = "rope neox sections=[11,11,10,0] pos=7: " + failure;
            return false;
        }
        if (maxAbs > maxAbsOut) {
            maxAbsOut = maxAbs;
        }
    }
    if (f.cache.compileCount() != 1) {
        failure = "expected rope kernel to compile once, got " +
                  std::to_string(f.cache.compileCount());
        return false;
    }
    f.pool.release(yId, kTask);
    f.pool.release(xId, kTask);
    return true;
}

// ---- 非法参数用例 ----

enum class IllegalKind {
    NHeads0,
    NHeadsTooBig,
    Nkv0,
    NkvGtNheads,
    NotDivisible,
    HeadDim0,
    HeadDimTooBig,
    MaxCtx0,
    SeqLen0,
    PosEndGtMaxCtx,
    PosEndOverflow,
    ScaleNan,
    ScaleZero,
    AliasQK,
    AliasKV,
    AliasQOut,
    AliasKvK,
    AliasKvOut,
    DecodePosAtMax,
    DecodeAliasQOut,
    DecodeAliasKvOut,
};

bool runIllegalCase(IllegalKind kind, std::string& failure) {
    Fixture f;
    BufferId ids[5] = {0, 0, 0, 0, 0};
    float* ptrs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    std::string error;
    for (int i = 0; i < 5; ++i) {
        if (!allocFloats(f.pool, 8, ids[i], ptrs[i], error)) {
            failure = error;
            return false;
        }
    }
    const std::uint64_t liveBefore = f.pool.stats().liveCount;
    const std::uint64_t compile0 = f.cache.compileCount();
    const std::uint64_t hit0 = f.cache.hitCount();

    std::uint32_t n_heads = 2;
    std::uint32_t n_kv_heads = 1;
    std::uint32_t head_dim = 64;
    std::uint32_t max_ctx = 8;
    std::uint32_t pos_start = 0;
    std::uint32_t seq_len = 2;
    float scale = 0.125f;
    BufferId q = ids[0];
    BufferId k = ids[1];
    BufferId v = ids[2];
    BufferId kv = ids[3];
    BufferId out = ids[4];
    bool decode = false;

    switch (kind) {
        case IllegalKind::NHeads0:
            n_heads = 0;
            break;
        case IllegalKind::NHeadsTooBig:
            n_heads = 1025;
            n_kv_heads = 1;
            break;
        case IllegalKind::Nkv0:
            n_kv_heads = 0;
            break;
        case IllegalKind::NkvGtNheads:
            n_heads = 2;
            n_kv_heads = 3;
            break;
        case IllegalKind::NotDivisible:
            n_heads = 14;
            n_kv_heads = 3;
            break;
        case IllegalKind::HeadDim0:
            head_dim = 0;
            break;
        case IllegalKind::HeadDimTooBig:
            head_dim = 257;
            break;
        case IllegalKind::MaxCtx0:
            max_ctx = 0;
            break;
        case IllegalKind::SeqLen0:
            seq_len = 0;
            break;
        case IllegalKind::PosEndGtMaxCtx:
            pos_start = 7;
            seq_len = 2;
            break;
        case IllegalKind::PosEndOverflow:
            pos_start = 0xFFFFFFFFu;
            seq_len = 2;
            break;
        case IllegalKind::ScaleNan: {
            const std::uint32_t bits = 0x7FC00000u;
            std::memcpy(&scale, &bits, sizeof(scale));
            break;
        }
        case IllegalKind::ScaleZero:
            scale = 0.0f;
            break;
        case IllegalKind::AliasQK:
            k = q;
            break;
        case IllegalKind::AliasKV:
            v = k;
            break;
        case IllegalKind::AliasQOut:
            out = q;
            break;
        case IllegalKind::AliasKvK:
            kv = k;
            break;
        case IllegalKind::AliasKvOut:
            kv = out;
            break;
        case IllegalKind::DecodePosAtMax:
            decode = true;
            max_ctx = 8;
            break;
        case IllegalKind::DecodeAliasQOut:
            decode = true;
            out = q;
            break;
        case IllegalKind::DecodeAliasKvOut:
            decode = true;
            kv = out;
            break;
    }
    const std::uint32_t decodePos = (kind == IllegalKind::DecodePosAtMax) ? max_ctx : 0;
    Status st;
    if (decode) {
        st = rt::attention_decode(f.cache, f.queues, q, kv, out, n_heads, n_kv_heads, head_dim,
                                  max_ctx, decodePos, scale, kTask);
    } else {
        st = rt::attention_prefill(f.cache, f.queues, q, k, v, kv, out, n_heads, n_kv_heads,
                                   head_dim, max_ctx, pos_start, seq_len, scale, kTask);
    }
    if (st.code != Status::Code::InvalidArgument) {
        failure = "expected InvalidArgument, got " + statusText(st);
        return false;
    }
    if (st.stage != "queue") {
        failure = "expected stage=queue, got '" + st.stage + "'";
        return false;
    }
    if (st.object != 0) {
        failure = "expected object=0, got " + std::to_string(st.object);
        return false;
    }
    if (st.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + st.task;
        return false;
    }
    if (st.message.empty()) {
        failure = "expected non-empty diagnostic message";
        return false;
    }
    if (f.cache.compileCount() != compile0 || f.cache.hitCount() != hit0) {
        failure = "rejected call touched the pipeline cache";
        return false;
    }
    if (f.pool.stats().inFlightCount != 0 || f.pool.stats().liveCount != liveBefore) {
        failure = "rejected call touched the buffer pool";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <expectation-dir>\n", argv[0]);
        return a04::kExitInvalidUsage;
    }
    const std::string directory = argv[1];
    int cases = 0;
    int failures = 0;

    {
        Fixture probe;
        if (probe.device.deviceName().empty()) {
            std::fprintf(stderr, "FAIL: empty Metal device name\n");
            return a04::kExitTestFailure;
        }
        std::printf("device=%s\n", probe.device.deviceName().c_str());
    }

    const char* numericCases[] = {"prefill_t1",   "prefill_t2",      "prefill_t3",
                                  "prefill_t8",   "prefill_t16",     "prefill_t64",
                                  "prefill_t128", "gqa_nh4_nkv2_t3", "extreme_large",
                                  "extreme_small", "extreme_mixed",  "extreme_uniform",
                                  "extreme_single", "bounds_nh1024_hd1_t1", "bounds_hd256_t1"};
    for (const char* name : numericCases) {
        std::string failure;
        double maxAbs = 0.0;
        double smax = 0.0;
        ++cases;
        if (!runNumericCase(directory, name, failure, maxAbs, smax)) {
            ++failures;
            std::fprintf(stderr, "FAIL numeric %s: %s\n", name, failure.c_str());
        } else {
            std::printf("numeric %s: max_abs=%g smax=%g\n", name, maxAbs, smax);
        }
    }

    struct DecodeSpec {
        const char* prefill;
        std::uint32_t pos;
    };
    const DecodeSpec decodeCases[] = {
        {"prefill_t1", 0},
        {"prefill_t8", 7},
        {"prefill_t64", 63},
    };
    for (const DecodeSpec& spec : decodeCases) {
        std::string failure;
        double maxAbs = 0.0;
        ++cases;
        const std::string label =
            std::string(spec.prefill) + "_pos" + std::to_string(spec.pos);
        if (!runDecodeCase(directory, spec.prefill, spec.pos, failure, maxAbs)) {
            ++failures;
            std::fprintf(stderr, "FAIL decode %s: %s\n", label.c_str(), failure.c_str());
        } else {
            std::printf("decode %s: max_abs=%g\n", label.c_str(), maxAbs);
        }
    }

    {
        std::string failure;
        double maxAbs = 0.0;
        ++cases;
        if (!runPrefillVsDecode(directory, "prefill_t8", failure, maxAbs)) {
            ++failures;
            std::fprintf(stderr, "FAIL prefill-vs-decode: %s\n", failure.c_str());
        } else {
            std::printf("prefill-vs-decode prefill_t8: max_abs=%g\n", maxAbs);
        }
    }

    {
        std::string failure;
        double maxAbs = 0.0;
        ++cases;
        if (!runCrossChunk(directory, "prefill_t8", failure, maxAbs)) {
            ++failures;
            std::fprintf(stderr, "FAIL kv-cross-chunk: %s\n", failure.c_str());
        } else {
            std::printf("kv-cross-chunk prefill_t8: max_abs=%g\n", maxAbs);
        }
    }

    {
        std::string failure;
        ++cases;
        if (!runCausality(directory, "prefill_t16", failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL causality: %s\n", failure.c_str());
        } else {
            std::printf("causality prefill_t16: bitwise strict ok\n");
        }
    }

    {
        std::string failure;
        ++cases;
        if (!runDeterminism(directory, "prefill_t16", failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL determinism: %s\n", failure.c_str());
        } else {
            std::printf("determinism prefill_t16: bitwise repeated ok\n");
        }
    }

    {
        std::string failure;
        double maxAbs = 0.0;
        int bitwiseRows = 0;
        ++cases;
        if (!runPrefill1VsDecode(directory, "prefill_t8", failure, maxAbs, bitwiseRows)) {
            ++failures;
            std::fprintf(stderr, "FAIL prefill1-vs-decode: %s\n", failure.c_str());
        } else {
            std::printf("prefill1-vs-decode prefill_t8: max_abs=%g bitwise_rows=%d/8\n", maxAbs,
                        bitwiseRows);
        }
    }

    {
        std::string failure;
        double maxAbs = 0.0;
        ++cases;
        if (!runRopeNeoxCase(directory, failure, maxAbs)) {
            ++failures;
            std::fprintf(stderr, "FAIL rope-neox-imrope: %s\n", failure.c_str());
        } else {
            std::printf("rope-neox-imrope: max_abs=%g (sections [32,0,0,0] pos 0/1/7/100 + "
                        "[11,11,10,0] pos 7, freq_base=1e6)\n",
                        maxAbs);
        }
    }

    const IllegalKind illegalKinds[] = {
        IllegalKind::NHeads0,        IllegalKind::NHeadsTooBig,  IllegalKind::Nkv0,
        IllegalKind::NkvGtNheads,    IllegalKind::NotDivisible,  IllegalKind::HeadDim0,
        IllegalKind::HeadDimTooBig,  IllegalKind::MaxCtx0,       IllegalKind::SeqLen0,
        IllegalKind::PosEndGtMaxCtx, IllegalKind::PosEndOverflow, IllegalKind::ScaleNan,
        IllegalKind::ScaleZero,      IllegalKind::AliasQK,       IllegalKind::AliasKV,
        IllegalKind::AliasQOut,      IllegalKind::AliasKvK,      IllegalKind::AliasKvOut,
        IllegalKind::DecodePosAtMax, IllegalKind::DecodeAliasQOut, IllegalKind::DecodeAliasKvOut,
    };
    for (IllegalKind kind : illegalKinds) {
        std::string failure;
        ++cases;
        if (!runIllegalCase(kind, failure)) {
            ++failures;
            std::fprintf(stderr, "FAIL illegal(%d): %s\n", static_cast<int>(kind),
                         failure.c_str());
        }
    }

    std::printf("cases=%d failures=%d\n", cases, failures);
    if (cases == 0) {
        return a04::kExitNoTestsRun;
    }
    return failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
