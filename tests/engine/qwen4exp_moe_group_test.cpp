// tests/engine/qwen4exp_moe_group_test.cpp —— H06 grouped 验收自测（h06_grouped_selftest）。
//
// 权威设计：docs/engine/design/H-engine.md v2 §2① H06 行 / B3 闭合契约 / §4.1 开关表 /
// §5.1 分尺寸决策表（N2）/ §6.1 写锁；任务卡 docs/engine/tasks/H.md H06 行。
//
// 验收硬门（B3）：
//   ① 「聚组后 down 布局 == 逐 slot 布局」精确比较（合成数据自洽、不依赖 oracle）；
//   ② 「聚组后逐 token 输出与未聚组逐位一致」（档 E：专家 ID / 权重 / 索引 / 输出全精确）；
//   ③ 完全重复组（所有位置选中同一专家）与完全分散组（每位置各选不同专家——聚组退化为
//      逐位置，收益趋零但正确性必须保持）均正确；
//   另：T>8 多位置 × 256 专家（完全重复 / 完全分散 / 混合三种分布，含 T=65 跨 512 slot
//   分批）逐位对照；开关关 = H05 路径零变化 + 卡层守卫（H02/H05 都关时 H06 无效）+
//   阈值默认（T<16 默认不开 H06，N2）；聚组计划拒收清单；缓冲池无泄漏。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "gemm.hpp"
#include "gemv.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "qwen4exp_moe.hpp"
#include "h06_switch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "exit_codes.h"

namespace {

using engine::MoeCode;
using engine::MoeStatus;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[h06_grouped_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[h06_grouped_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

// ---- env 保存/恢复（同一进程内切换两态对拍，用例结束必须还原）----

struct EnvGuard {
    std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved;
    EnvGuard() {
        for (const char* name : {"QWEN4EXP_H02_PACK", "QWEN4EXP_H05_BATCH", "QWEN4EXP_H06_GROUP",
                                 "QWEN4EXP_H06_MIN_TOKENS", "QWEN4EXP_H04_SIMDGROUP"}) {
            save(name);
        }
    }
    void save(const char* name) {
        const char* v = std::getenv(name);
        saved.push_back({name, {v != nullptr, v != nullptr ? std::string(v) : std::string()}});
    }
    void clear(const char* name) {
        save(name);
        unsetenv(name);
    }
    void set(const char* name, const char* value) {
        save(name);
        if (value == nullptr) {
            unsetenv(name);
        } else {
            setenv(name, value, 1);
        }
    }
    ~EnvGuard() {
        for (auto& e : saved) {
            if (e.second.first) {
                setenv(e.first.c_str(), e.second.second.c_str(), 1);
            } else {
                unsetenv(e.first.c_str());
            }
        }
    }
};

void clearAllSwitches() {
    unsetenv("QWEN4EXP_H02_PACK");
    unsetenv("QWEN4EXP_H05_BATCH");
    unsetenv("QWEN4EXP_H06_GROUP");
    unsetenv("QWEN4EXP_H06_MIN_TOKENS");
    unsetenv("QWEN4EXP_H04_SIMDGROUP");
}

// ---- 测试内独立构造 Q4_K / Q8_0 字节（不调用被测代码）----

std::uint32_t q4kRowStride(std::uint32_t in_dim) { return ((in_dim + 255u) / 256u) * 144u; }
std::uint32_t q8RowStride(std::uint32_t in_dim) { return ((in_dim + 31u) / 32u) * 34u; }

template <typename QFn>
std::vector<std::uint8_t> makeQ4K3D(std::uint32_t in_dim, std::uint32_t out_dim,
                                    std::uint32_t n_expert, QFn qv) {
    const std::uint32_t stride = q4kRowStride(in_dim);
    const std::uint32_t blocks = (in_dim + 255u) / 256u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n_expert) * out_dim * stride, 0u);
    for (std::uint32_t e = 0; e < n_expert; ++e) {
        for (std::uint32_t r = 0; r < out_dim; ++r) {
            std::uint8_t* row = buf.data() + (static_cast<std::size_t>(e) * out_dim + r) * stride;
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
                for (std::uint32_t i = 0; i < 256u; ++i) {
                    const std::uint32_t col = b * 256u + i;
                    if (col >= in_dim) break;
                    const std::uint32_t q = static_cast<std::uint32_t>(qv(e, r, col)) & 0xFu;
                    if (q == 0u) continue;
                    const std::uint32_t g = i / 64u;
                    const std::uint32_t k = i % 64u;
                    std::uint8_t& byte = blk[16u + g * 32u + (k % 32u)];
                    byte = static_cast<std::uint8_t>(byte | ((k < 32u) ? q : (q << 4)));
                }
            }
        }
    }
    return buf;
}

// 固定种子伪随机 Q4_K 权重（真实解码路径：d/dmin 取有限 fp16 值、scales/min 字节
// 与 qs 随机 → 覆盖 6 位 scale/min 解包、4×64 大组低/高 nibble 与尾块掩码）。
std::vector<std::uint8_t> makeQ4K3DRandom(std::uint32_t in_dim, std::uint32_t out_dim,
                                          std::uint32_t n_expert, std::uint64_t seed) {
    const std::uint32_t stride = q4kRowStride(in_dim);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n_expert) * out_dim * stride, 0u);
    std::uint64_t st = seed != 0 ? seed : 0x9E3779B97F4A7C15ull;
    auto next = [&st]() -> std::uint8_t {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<std::uint8_t>(st >> 56);
    };
    // 有限 fp16 小值表：0、0.0625、0.125、0.25、0.5、1.0（0x2C00..0x3C00，小端）。
    const std::uint8_t f16[6][2] = {{0x00, 0x00}, {0x00, 0x2C}, {0x00, 0x30},
                                    {0x00, 0x34}, {0x00, 0x38}, {0x00, 0x3C}};
    for (std::size_t b = 0; b < buf.size(); b += 144u) {
        const std::uint8_t* d = f16[next() % 6u];
        const std::uint8_t* dm = f16[next() % 6u];
        buf[b] = d[0];
        buf[b + 1] = d[1];
        buf[b + 2] = dm[0];
        buf[b + 3] = dm[1];
        for (std::size_t j = 4; j < 144u; ++j) buf[b + j] = next();
    }
    return buf;
}

template <typename QFn>
std::vector<std::uint8_t> makeQ8_0Matrix(std::uint32_t in_dim, std::uint32_t rows, QFn qv) {
    const std::uint32_t stride = q8RowStride(in_dim);
    const std::uint32_t blocks = (in_dim + 31u) / 32u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(rows) * stride, 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::uint8_t* row = buf.data() + static_cast<std::size_t>(r) * stride;
        for (std::uint32_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34u;
            blk[0] = 0x00;
            blk[1] = 0x3C;
            for (std::uint32_t j = 0; j < 32u; ++j) {
                const std::uint32_t col = b * 32u + j;
                if (col >= in_dim) break;
                const int q = static_cast<int>(qv(r, col));
                blk[2u + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }
    return buf;
}

struct GpuFixture {
    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    GpuFixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue("h06.grouped.selftest");
    }
};

bool allocRaw(rt::BufferPool& pool, rt::Bytes bytes, rt::BufferId& id, void*& host,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, host, outBytes, "h06.grouped.selftest");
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

// ---- 聚组计划（测试内独立实现，同 engine 的规则：组按 expert_id 升序、组内 slot 升序）----

rt::MoeGroupPlan makePlan(const std::vector<std::uint32_t>& ids, std::uint32_t tokens,
                          std::uint32_t n_used) {
    rt::MoeGroupPlan p;
    const std::size_t total = static_cast<std::size_t>(tokens) * n_used;
    p.slots.resize(total);
    for (std::size_t s = 0; s < total; ++s) p.slots[s] = static_cast<std::uint32_t>(s);
    std::stable_sort(p.slots.begin(), p.slots.end(),
                     [&ids](std::uint32_t a, std::uint32_t b) { return ids[a] < ids[b]; });
    std::size_t i = 0;
    while (i < total) {
        std::size_t j = i + 1;
        while (j < total && ids[p.slots[j]] == ids[p.slots[i]]) ++j;
        rt::MoeExpertGroup g;
        g.expert_id = ids[p.slots[i]];
        g.offset = static_cast<std::uint32_t>(i);
        g.count = static_cast<std::uint32_t>(j - i);
        p.groups.push_back(g);
        i = j;
    }
    return p;
}

// 三种分布（完全重复 / 完全分散 / 混合）。
std::vector<std::uint32_t> makeIds(const std::string& dist, std::uint32_t tokens,
                                   std::uint32_t n_used, std::uint32_t n_expert) {
    const std::size_t total = static_cast<std::size_t>(tokens) * n_used;
    std::vector<std::uint32_t> ids(total, 0);
    for (std::size_t s = 0; s < total; ++s) {
        const std::uint32_t t = static_cast<std::uint32_t>(s / n_used);
        const std::uint32_t k = static_cast<std::uint32_t>(s % n_used);
        if (dist == "dup_all") {
            ids[s] = 0;  // 所有位置选中同一专家（一个超大组）
        } else if (dist == "dup_same8") {
            ids[s] = k;  // 每个 token 选中同一组 8 个专家（8 个组各含 tokens 行）
        } else if (dist == "dispersed") {
            ids[s] = (static_cast<std::uint32_t>(s) * 37u + 5u) % n_expert;  // n_expert=256 时互不相同
        } else {  // mixed
            if ((t + k) % 3u == 0u) {
                ids[s] = (k * 2u + t % 4u) % 16u;
            } else {
                ids[s] = (t * 29u + k * 17u + 3u) % n_expert;
            }
        }
    }
    return ids;
}

bool bitwiseEqual(const std::vector<float>& a, const std::vector<float>& b, std::string& detail) {
    if (a.size() != b.size()) {
        detail = "长度不同 " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &a[i], sizeof(ba));
        std::memcpy(&bb, &b[i], sizeof(bb));
        if (ba != bb) {
            detail = "逐位不符 @ " + std::to_string(i) + "：" + std::to_string(a[i]) + " vs " +
                     std::to_string(b[i]);
            return false;
        }
    }
    return true;
}

// ===========================================================================
// 1. 开关矩阵（卡层守卫 + 默认阈值 N2）
// ===========================================================================
void test_h06_switch_matrix() {
    EnvGuard guard;
    clearAllSwitches();
    bool ok = true;
    std::string why;
    auto expect = [&](bool want, const std::string& what) {
        if (!want) {
            ok = false;
            why += what + "; ";
        }
    };
    expect(!rt::h06GroupActive(64), "全未设应关");
    setenv("QWEN4EXP_H06_GROUP", "1", 1);
    expect(!rt::h06GroupActive(64), "H06=1 但 H02/H05 都关 → 卡层守卫应无效");
    setenv("QWEN4EXP_H02_PACK", "1", 1);
    expect(rt::h06GroupActive(64), "H06=1+H02=1 → T=64 应开");
    expect(rt::h06GroupActive(8), "默认阈值 8：T=8 应开");
    expect(!rt::h06GroupActive(7), "默认阈值 8：T=7 应关");
    expect(!rt::h06GroupActive(5), "默认阈值 8：T=5 应关（N2）");
    expect(!rt::h06GroupActive(1), "默认阈值 8：T=1 应关");
    unsetenv("QWEN4EXP_H02_PACK");
    setenv("QWEN4EXP_H05_BATCH", "1", 1);
    expect(rt::h06GroupActive(64), "H06=1+H05=1（隐含 H02）→ T=64 应开");
    expect(!rt::h06GroupActive(5), "H06=1+H05=1：T=5 默认关");
    setenv("QWEN4EXP_H06_MIN_TOKENS", "5", 1);
    expect(rt::h06GroupActive(5), "MIN_TOKENS=5 → T=5 应开");
    expect(!rt::h06GroupActive(4), "MIN_TOKENS=5 → T=4 应关");
    setenv("QWEN4EXP_H06_MIN_TOKENS", "1", 1);
    expect(rt::h06GroupActive(1), "MIN_TOKENS=1 → T=1 应开");
    setenv("QWEN4EXP_H06_MIN_TOKENS", "0", 1);
    expect(rt::h06GroupActive(1), "MIN_TOKENS=0 → 任意 T 应开");
    setenv("QWEN4EXP_H06_MIN_TOKENS", "abc", 1);
    expect(rt::h06MinTokens() == rt::kH06DefaultMinTokens, "非法 MIN_TOKENS → 默认 8");
    setenv("QWEN4EXP_H06_MIN_TOKENS", "-3", 1);
    expect(rt::h06MinTokens() == rt::kH06DefaultMinTokens, "负 MIN_TOKENS → 默认 8");
    unsetenv("QWEN4EXP_H06_MIN_TOKENS");
    setenv("QWEN4EXP_H06_GROUP", "0", 1);
    expect(!rt::h06GroupActive(64), "H06=0 应关");
    setenv("QWEN4EXP_H06_GROUP", "true", 1);
    expect(!rt::h06GroupActive(64), "H06 只认 \"1\"");
    unsetenv("QWEN4EXP_H05_BATCH");
    expect(!rt::h06GroupActive(64), "H05 关且 H02 关 → 关");
    report("h06_switch_matrix", ok, why);
}

// ===========================================================================
// 2. B3 硬门①：聚组后 down 布局 == 逐 slot 布局（runtime 级逐位精确比较）
// ===========================================================================
void test_h06_grouped_layout_exact() {
    EnvGuard guard;
    clearAllSwitches();
    const std::uint32_t in_dim = 8, out_dim = 8, n_expert = 256, n_used = 8;
    const std::uint32_t tokens = 17;  // T>8，136 slot
    // 非整数输入（f32 有舍入）→ 逐位比较才有判别力。
    auto qv = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 3u + r * 5u + i * 7u) % 16u);
    };
    const std::vector<std::uint8_t> wBytes = makeQ4K3D(in_dim, out_dim, n_expert, qv);
    // x 行数按最大用例（T=256, x_used=n_used → 2048 行）一次性构造。
    const std::vector<float> xData = [&]() {
        std::vector<float> x(static_cast<std::size_t>(256u) * n_used * in_dim);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>(static_cast<int>((i * 13u) % 29u) - 14) * 0.0078125f +
                   static_cast<float>(i % 7u) * 0.001953125f;
        }
        return x;
    }();

    GpuFixture fx;
    std::vector<rt::BufferId> keep;
    std::string err;
    rt::BufferId wId = 0, xId = 0;
    void* host = nullptr;
    float* xHost = nullptr;
    bool ok = allocBytesCopy(fx.pool, wBytes, wId, host, err);
    if (ok) keep.push_back(wId);
    if (ok) {
        ok = allocFloatsCopy(fx.pool, xData, xId, xHost, err);
        if (ok) keep.push_back(xId);
    }
    const rt::BufferStats baseStats = fx.pool.stats();
    std::string why = err;

    const std::vector<std::pair<std::string, std::uint32_t>> cases = {
        {"dup_all", tokens}, {"dup_same8", tokens}, {"dispersed", tokens}, {"mixed", tokens},
        {"mixed", 65u},      {"dup_all", 65u},     {"dup_same8", 65u},
        {"dup_all", 256u}};  // 找茬 N5：单组 2048 行跨 4 批、每批切段
    for (const auto& c : cases) {
        const std::uint32_t T = c.second;
        const std::vector<std::uint32_t> ids = makeIds(c.first, T, n_used, n_expert);
        const rt::MoeGroupPlan plan = makePlan(ids, T, n_used);
        // 计划自检：组数 + 组内行数。
        std::uint64_t rowsInGroups = 0;
        for (const auto& g : plan.groups) rowsInGroups += g.count;
        if (rowsInGroups != static_cast<std::uint64_t>(T) * n_used) {
            ok = false;
            why = c.first + ": 计划行数不符";
            break;
        }
        for (std::uint32_t xUsed : {1u, n_used}) {
            const std::uint32_t xRows = (xUsed == 1u) ? T : T * n_used;
            const std::size_t yElems = static_cast<std::size_t>(T) * n_used * out_dim;
            // 基线：H02=1/H05=0 逐 slot 路径 + H05=1 合批路径（两者本就逐位相同）。
            setenv("QWEN4EXP_H02_PACK", "1", 1);
            unsetenv("QWEN4EXP_H05_BATCH");
            rt::BufferId yRef = 0, yRefH05 = 0, yGrp = 0;
            float *h1 = nullptr, *h2 = nullptr, *h3 = nullptr;
            if (!allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yRef,
                          reinterpret_cast<void*&>(h1), err) ||
                !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yRefH05,
                          reinterpret_cast<void*&>(h2), err) ||
                !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yGrp,
                          reinterpret_cast<void*&>(h3), err)) {
                ok = false;
                why = err;
                break;
            }
            keep.push_back(yRef);
            keep.push_back(yRefH05);
            keep.push_back(yGrp);
            const rt::BufferId xUse = xId;
            (void)xRows;
            rt::Status st1 = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xUse, yRef,
                                                 ids.data(), in_dim, out_dim, n_expert, n_used, T,
                                                 xUsed, "h06.grouped.selftest");
            setenv("QWEN4EXP_H05_BATCH", "1", 1);
            rt::Status st2 = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xUse, yRefH05,
                                                 ids.data(), in_dim, out_dim, n_expert, n_used, T,
                                                 xUsed, "h06.grouped.selftest");
            rt::Status st3 = rt::mul_mat_id_q4_k_grouped(fx.cache, fx.queues, fx.pool, wId, xUse,
                                                         yGrp, plan, in_dim, out_dim, n_expert,
                                                         n_used, T, xUsed, "h06.grouped.selftest");
            if (st1.code != rt::Status::Code::Ok || st2.code != rt::Status::Code::Ok ||
                st3.code != rt::Status::Code::Ok) {
                ok = false;
                why = c.first + " T=" + std::to_string(T) + " xUsed=" + std::to_string(xUsed) +
                      ": 调用失败 st1=" + std::to_string(static_cast<int>(st1.code)) +
                      " st2=" + std::to_string(static_cast<int>(st2.code)) +
                      " st3=" + std::to_string(static_cast<int>(st3.code)) + " " + st3.message;
                break;
            }
            std::vector<float> ref(h1, h1 + yElems), refH05(h2, h2 + yElems),
                grp(h3, h3 + yElems);
            std::string d;
            if (!bitwiseEqual(ref, grp, d)) {
                ok = false;
                why = c.first + " T=" + std::to_string(T) + " xUsed=" + std::to_string(xUsed) +
                      " 聚组 vs 逐 slot：" + d;
                break;
            }
            if (!bitwiseEqual(refH05, grp, d)) {
                ok = false;
                why = c.first + " T=" + std::to_string(T) + " xUsed=" + std::to_string(xUsed) +
                      " 聚组 vs H05 合批：" + d;
                break;
            }
            // 布局契约显式核对：yGrp[(t*n_used+k)*out_dim + j] 与逐 slot 同位置逐位相同
            // （上面的整缓冲比较已等价，这里再按 slot 索引点一次，防布局偏移类错误）。
            for (std::uint32_t s = 0; s < T * n_used && ok; ++s) {
                for (std::uint32_t j = 0; j < out_dim; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(s) * out_dim + j;
                    std::uint32_t a = 0, b = 0;
                    std::memcpy(&a, &ref[idx], sizeof(a));
                    std::memcpy(&b, &grp[idx], sizeof(b));
                    if (a != b) {
                        ok = false;
                        why = "slot 布局不符 slot=" + std::to_string(s) + " j=" + std::to_string(j);
                        break;
                    }
                }
            }
            if (!ok) break;
        }
        if (!ok) break;
    }
    (void)baseStats;
    for (rt::BufferId id : keep) fx.pool.release(id, "h06.grouped.selftest");
    const rt::BufferStats after = fx.pool.stats();
    if (ok && (after.liveCount != 0 || after.inFlightCount != 0)) {
        ok = false;
        why = "缓冲池泄漏 live=" + std::to_string(after.liveCount) +
              " inFlight=" + std::to_string(after.inFlightCount);
    }
    report("h06_grouped_layout_exact", ok, why);
}

// ===========================================================================
// 3. 聚组计划拒收（公开入口不信任输入）
// ===========================================================================
void test_h06_grouped_plan_invalid() {
    EnvGuard guard;
    clearAllSwitches();
    const std::uint32_t in_dim = 8, out_dim = 8, n_expert = 256, n_used = 8, T = 4;
    const std::vector<std::uint8_t> wBytes =
        makeQ4K3D(in_dim, out_dim, n_expert, [](std::uint32_t, std::uint32_t, std::uint32_t) {
            return 1;
        });
    GpuFixture fx;
    std::string err;
    void* host = nullptr;
    rt::BufferId wId = 0, xId = 0, yId = 0;
    std::vector<float> x(static_cast<std::size_t>(T) * in_dim, 1.0f);
    std::vector<float> y(static_cast<std::size_t>(T) * n_used * out_dim, 0.0f);
    bool ok = allocBytesCopy(fx.pool, wBytes, wId, host, err);
    float* hx = nullptr;
    float* hy = nullptr;
    if (ok) ok = allocFloatsCopy(fx.pool, x, xId, hx, err);
    if (ok) ok = allocFloatsCopy(fx.pool, y, yId, hy, err);
    const rt::BufferStats base = fx.pool.stats();
    const std::uint32_t live0 = base.liveCount;
    const std::uint64_t compile0 = fx.cache.compileCount();
    std::string why = err;

    const std::vector<std::uint32_t> ids = makeIds("mixed", T, n_used, n_expert);
    const rt::MoeGroupPlan good = makePlan(ids, T, n_used);
    auto expectInvalid = [&](const rt::MoeGroupPlan& p, const std::string& what) {
        if (!ok) return;
        rt::Status st = rt::mul_mat_id_q4_k_grouped(fx.cache, fx.queues, fx.pool, wId, xId, yId, p,
                                                    in_dim, out_dim, n_expert, n_used, T, 1u,
                                                    "h06.grouped.selftest");
        if (st.code != rt::Status::Code::InvalidArgument || st.stage != "queue") {
            ok = false;
            why = what + ": 期望 InvalidArgument(stage=queue)，实际 code=" +
                  std::to_string(static_cast<int>(st.code));
        }
    };
    {
        rt::MoeGroupPlan p = good;
        p.slots.pop_back();
        expectInvalid(p, "slots 长度不符");
    }
    {
        rt::MoeGroupPlan p = good;
        p.groups.clear();
        expectInvalid(p, "空 groups");
    }
    {
        rt::MoeGroupPlan p = good;
        p.groups[0].count = 0;
        expectInvalid(p, "count=0");
    }
    {
        rt::MoeGroupPlan p = good;
        p.groups[0].expert_id = n_expert;
        expectInvalid(p, "expert_id 越界");
    }
    {
        rt::MoeGroupPlan p = good;
        p.groups[0].offset = 1;
        expectInvalid(p, "offset 不连续");
    }
    {
        rt::MoeGroupPlan p = good;
        p.groups[0].count -= 1;
        expectInvalid(p, "counts 之和不足");
    }
    {
        rt::MoeGroupPlan p = good;
        p.slots[0] = p.slots[1];
        expectInvalid(p, "重复 slot");
    }
    {
        rt::MoeGroupPlan p = good;
        p.slots[0] = static_cast<std::uint32_t>(T * n_used);
        expectInvalid(p, "slot 越界");
    }
    const rt::BufferStats end = fx.pool.stats();
    if (ok && (end.liveCount != live0 || end.inFlightCount != 0 ||
               fx.cache.compileCount() != compile0)) {
        ok = false;
        why = "拒收路径动了 GPU/缓冲池/缓存";
    }
    fx.pool.release(wId, "h06.grouped.selftest");
    fx.pool.release(xId, "h06.grouped.selftest");
    fx.pool.release(yId, "h06.grouped.selftest");
    report("h06_grouped_plan_invalid", ok, why);
}

// ===========================================================================
// 4. B3 硬门②③：engine::moe_experts 聚组 vs 未聚组逐 token 输出逐位一致
//    （T>8 × 256 专家 × 完全重复 / 完全分散 / 混合；含 T=65 跨 512 slot 分批）
// ===========================================================================

struct G8Weights {
    std::uint32_t n_embd = 0, ff = 0, n_expert = 0;
    std::vector<std::uint8_t> gate, up, down;           // Q4_K 3D
    std::vector<std::uint8_t> sh_gate, sh_up, sh_down;  // Q8_0 2D
    std::vector<float> sh_gate_inp;                     // [n_embd] f32
};

bool buildG8Weights(std::uint32_t n_embd, std::uint32_t ff, std::uint32_t n_expert,
                    G8Weights& out) {
    auto gateQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 3u + r * 5u + i * 7u) % 4u);
    };
    auto upQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 5u + r * 3u + i * 11u + 1u) % 4u);
    };
    auto downQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 7u + r * 2u + i * 3u + 2u) % 4u);
    };
    out.n_embd = n_embd;
    out.ff = ff;
    out.n_expert = n_expert;
    out.gate = makeQ4K3D(n_embd, ff, n_expert, gateQ);
    out.up = makeQ4K3D(n_embd, ff, n_expert, upQ);
    out.down = makeQ4K3D(ff, n_embd, n_expert, downQ);
    out.sh_gate = makeQ8_0Matrix(n_embd, ff, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 3u + i * 5u + 1u) % 4u);
    });
    out.sh_up = makeQ8_0Matrix(n_embd, ff, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 2u + i * 7u + 2u) % 4u);
    });
    out.sh_down = makeQ8_0Matrix(ff, n_embd, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 5u + i * 3u + 1u) % 4u);
    });
    out.sh_gate_inp.assign(n_embd, 0.0f);
    for (std::uint32_t i = 0; i < n_embd; ++i) {
        out.sh_gate_inp[i] = static_cast<float>(static_cast<int>((i * 3u + 1u) % 3u) - 1);
    }
    return true;
}

struct G8RunResult {
    bool ok = false;
    std::string why;
    std::vector<float> out;
    rt::BufferStats stats{};
    std::uint32_t liveExpected = 0;
};

G8RunResult runG8(const G8Weights& w, const std::vector<float>& cur,
                  const std::vector<std::uint32_t>& ids, const std::vector<float>& weights,
                  std::uint32_t tokens, std::uint32_t n_used) {
    G8RunResult res;
    GpuFixture fx;
    std::vector<rt::BufferId> bufs;
    auto keep = [&](rt::BufferId id) { bufs.push_back(id); };
    rt::BufferId curId = 0, gId = 0, uId = 0, dId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0,
                outId = 0;
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    bool ok = allocFloatsCopy(fx.pool, cur, curId, curHost, res.why);
    if (ok) { keep(curId); ok = allocBytesCopy(fx.pool, w.gate, gId, host, res.why); if (ok) keep(gId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.up, uId, host, res.why); if (ok) keep(uId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.down, dId, host, res.why); if (ok) keep(dId); }
    if (ok) { ok = allocFloatsCopy(fx.pool, w.sh_gate_inp, giId, giHost, res.why); if (ok) keep(giId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_gate, sgId, host, res.why); if (ok) keep(sgId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_up, suId, host, res.why); if (ok) keep(suId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_down, sdId, host, res.why); if (ok) keep(sdId); }
    if (ok) {
        ok = allocRaw(fx.pool,
                      static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * w.n_embd *
                                             sizeof(float)),
                      outId, reinterpret_cast<void*&>(outHost), res.why);
        if (ok) keep(outId);
    }
    if (!ok) {
        for (rt::BufferId id : bufs) fx.pool.release(id, "h06.grouped.selftest");
        return res;
    }
    engine::MoeStatus st =
        engine::moe_experts(fx.cache, fx.queues, fx.pool, curId, gId, uId, dId, giId, sgId, suId,
                            sdId, ids.data(), weights.data(), outId, w.n_embd, w.ff, tokens,
                            w.n_expert, n_used, "h06.grouped.selftest");
    res.ok = st.ok();
    if (!res.ok) {
        res.why = std::string("moe_experts 失败：") + engine::to_string(st.code) + " object=" +
                  st.object + " " + st.message;
    } else {
        const std::size_t n = static_cast<std::size_t>(tokens) * w.n_embd;
        res.out.assign(outHost, outHost + n);
    }
    res.stats = fx.pool.stats();
    res.liveExpected = static_cast<std::uint32_t>(bufs.size());
    for (rt::BufferId id : bufs) fx.pool.release(id, "h06.grouped.selftest");
    return res;
}

void test_h06_grouped_experts_bitwise() {
    EnvGuard guard;
    clearAllSwitches();
    const std::uint32_t n_embd = 8, ff = 8, n_expert = 256, n_used = 8;
    G8Weights w;
    buildG8Weights(n_embd, ff, n_expert, w);
    bool ok = true;
    std::string why;
    const std::vector<std::pair<std::string, std::uint32_t>> cases = {
        {"dup_all", 17u}, {"dup_same8", 17u}, {"dispersed", 17u}, {"mixed", 17u},
        {"mixed", 65u},   {"dup_all", 65u},   {"dup_same8", 65u},
        {"dup_all", 256u}};  // 找茬 N5：单组 2048 行跨 4 批
    for (const auto& c : cases) {
        const std::uint32_t T = c.second;
        const std::vector<std::uint32_t> ids = makeIds(c.first, T, n_used, n_expert);
        std::vector<float> cur(static_cast<std::size_t>(T) * n_embd);
        for (std::size_t i = 0; i < cur.size(); ++i) {
            cur[i] = static_cast<float>(static_cast<int>((i * 7u) % 11u) - 5) * 0.25f;
        }
        std::vector<float> weights(static_cast<std::size_t>(T) * n_used);
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<float>((i % 5u) + 1u) * 0.03125f;
        }
        // A：H05=1/H06 未设（H05 合批路径；H02 隐含）
        clearAllSwitches();
        setenv("QWEN4EXP_H05_BATCH", "1", 1);
        const G8RunResult a = runG8(w, cur, ids, weights, T, n_used);
        if (!a.ok) {
            ok = false;
            why = c.first + " T=" + std::to_string(T) + " 基线失败：" + a.why;
            break;
        }
        if (a.stats.inFlightCount != 0 || a.stats.liveCount != a.liveExpected) {
            ok = false;
            why = c.first + " T=" + std::to_string(T) + " 基线缓冲池异常 live=" +
                  std::to_string(a.stats.liveCount) + " inFlight=" +
                  std::to_string(a.stats.inFlightCount);
            break;
        }
        // B：H05=1 + H06=1 + MIN_TOKENS=1（强制聚组，覆盖 T=17/65）
        setenv("QWEN4EXP_H06_GROUP", "1", 1);
        setenv("QWEN4EXP_H06_MIN_TOKENS", "1", 1);
        const G8RunResult b = runG8(w, cur, ids, weights, T, n_used);
        if (!b.ok) {
            ok = false;
            why = c.first + " T=" + std::to_string(T) + " 聚组失败：" + b.why;
            break;
        }
        std::string d;
        if (!bitwiseEqual(a.out, b.out, d)) {
            ok = false;
            why = c.first + " T=" + std::to_string(T) + " 聚组 vs 未聚组：" + d;
            break;
        }
        if (b.stats.inFlightCount != 0 || b.stats.liveCount != b.liveExpected) {
            ok = false;
            why = c.first + " T=" + std::to_string(T) + " 聚组缓冲池异常 live=" +
                  std::to_string(b.stats.liveCount) + " inFlight=" +
                  std::to_string(b.stats.inFlightCount);
            break;
        }
        // C：H02=1/H05=0 + H06=1（不依赖 H05 合批的聚组路径）→ 与 H02=1/H05=0 基线逐位。
        clearAllSwitches();
        setenv("QWEN4EXP_H02_PACK", "1", 1);
        const G8RunResult c0 = runG8(w, cur, ids, weights, T, n_used);
        setenv("QWEN4EXP_H06_GROUP", "1", 1);
        const G8RunResult c1 = runG8(w, cur, ids, weights, T, n_used);
        if (!c0.ok || !c1.ok) {
            ok = false;
            why = c.first + " T=" + std::to_string(T) + " H02-only 路径失败";
            break;
        }
        if (!bitwiseEqual(c0.out, c1.out, d) || !bitwiseEqual(a.out, c1.out, d)) {
            ok = false;
            why = c.first + " T=" + std::to_string(T) + " H02-only 聚组 vs 基线：" + d;
            break;
        }
    }
    report("h06_grouped_experts_bitwise", ok, why);
}

// ===========================================================================
// 5. 开关关 = H05 路径零变化 + 阈值默认（T=5 默认关，N2）+ 卡层守卫
// ===========================================================================
void test_h06_switch_off_equals_h05() {
    EnvGuard guard;
    clearAllSwitches();
    const std::uint32_t n_embd = 8, ff = 8, n_expert = 256, n_used = 8;
    G8Weights w;
    buildG8Weights(n_embd, ff, n_expert, w);
    bool ok = true;
    std::string why;
    for (std::uint32_t T : {5u, 17u}) {
        const std::vector<std::uint32_t> ids = makeIds("mixed", T, n_used, n_expert);
        std::vector<float> cur(static_cast<std::size_t>(T) * n_embd);
        for (std::size_t i = 0; i < cur.size(); ++i) {
            cur[i] = static_cast<float>(static_cast<int>((i * 3u) % 7u) - 3) * 0.25f;
        }
        std::vector<float> weights(static_cast<std::size_t>(T) * n_used);
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<float>((i % 3u) + 1u) * 0.0625f;
        }
        // 基线：H05=1，H06 未设。
        clearAllSwitches();
        setenv("QWEN4EXP_H05_BATCH", "1", 1);
        const G8RunResult base = runG8(w, cur, ids, weights, T, n_used);
        if (!base.ok) {
            ok = false;
            why = "T=" + std::to_string(T) + " 基线失败：" + base.why;
            break;
        }
        struct Variant {
            const char* label;
            const char* h06;
            const char* h02;
            const char* h05;
            const char* minTokens;
        };
        const std::vector<Variant> variants = {
            {"H06=0", "0", nullptr, "1", nullptr},
            {"H06=1 但 H02/H05 都关（守卫）", "1", nullptr, nullptr, nullptr},
            {"H06=1 H05=1 默认阈值", "1", nullptr, "1", nullptr},
            {"H06=1 H05=1 MIN_TOKENS=1", "1", nullptr, "1", "1"},
        };
        for (const Variant& v : variants) {
            clearAllSwitches();
            if (v.h05 != nullptr) setenv("QWEN4EXP_H05_BATCH", v.h05, 1);
            if (v.h02 != nullptr) setenv("QWEN4EXP_H02_PACK", v.h02, 1);
            setenv("QWEN4EXP_H06_GROUP", v.h06, 1);
            if (v.minTokens != nullptr) setenv("QWEN4EXP_H06_MIN_TOKENS", v.minTokens, 1);
            const bool expectGrouped = rt::h06GroupActive(T);
            const bool wantGrouped = (std::string(v.label) == "H06=1 H05=1 MIN_TOKENS=1") ||
                                     (std::string(v.label) == "H06=1 H05=1 默认阈值" && T >= 8u);
            if (expectGrouped != wantGrouped) {
                ok = false;
                why = "T=" + std::to_string(T) + " " + v.label + " 开关判定与预期不符";
                break;
            }
            const G8RunResult r = runG8(w, cur, ids, weights, T, n_used);
            if (!r.ok) {
                ok = false;
                why = "T=" + std::to_string(T) + " " + v.label + " 运行失败：" + r.why;
                break;
            }
            std::string d;
            if (!bitwiseEqual(base.out, r.out, d)) {
                ok = false;
                why = "T=" + std::to_string(T) + " " + v.label + " vs H05 基线：" + d;
                break;
            }
        }
        if (!ok) break;
    }
    report("h06_switch_off_equals_h05", ok, why);
}

// ===========================================================================
// 6. 找茬 B2：真实维度变体（in=2048/out=512 gate/up；in=512/out=2048 down；
//    256 专家；T=65/257；随机固定种子权重走完整 Q4_K 解码；另加尾块 nibble 路径
//    in=752/out=8）——H02 逐 slot / H05 合批 / 聚组 三路整缓冲逐位 + 按 slot 逐元素。
// ===========================================================================
void test_h06_grouped_layout_real_dims() {
    EnvGuard guard;
    clearAllSwitches();
    const std::uint32_t n_expert = 256, n_used = 8;
    bool ok = true;
    std::string why;
    GpuFixture fx;
    struct Shape {
        std::uint32_t in_dim, out_dim, x_used;
        std::vector<std::uint32_t> Ts;
    };
    const std::vector<Shape> shapes = {
        {2048, 512, 1, {65, 257}},        // gate/up 真实维度（每行 8 个 Q4_K 块）
        {512, 2048, n_used, {65, 257}},   // down 真实维度（每行 2 个 Q4_K 块）
        {752, 8, 1, {17}},                // 尾块 nibble：3 块，末块 240 元素（低/高 nibble 都带尾掩码）
    };
    for (const Shape& sh : shapes) {
        std::vector<std::uint8_t> wBytes = makeQ4K3DRandom(
            sh.in_dim, sh.out_dim, n_expert,
            0x9E3779B97F4A7C15ull ^ (static_cast<std::uint64_t>(sh.in_dim) * 131u +
                                     static_cast<std::uint64_t>(sh.out_dim)));
        rt::BufferId wId = 0;
        void* host = nullptr;
        std::string err;
        if (!allocBytesCopy(fx.pool, wBytes, wId, host, err)) {
            ok = false;
            why = "权重分配失败：" + err;
            break;
        }
        wBytes.clear();
        wBytes.shrink_to_fit();
        for (std::uint32_t T : sh.Ts) {
            const std::string tag = "in=" + std::to_string(sh.in_dim) + " out=" +
                                    std::to_string(sh.out_dim) + " T=" + std::to_string(T);
            const std::vector<std::uint32_t> ids = makeIds("mixed", T, n_used, n_expert);
            const rt::MoeGroupPlan plan = makePlan(ids, T, n_used);
            const std::uint32_t xRows = (sh.x_used == 1u) ? T : T * n_used;
            std::vector<float> xData(static_cast<std::size_t>(xRows) * sh.in_dim);
            std::uint64_t st = 0x123456789ABCDEFull + T * 17u + sh.in_dim;
            for (std::size_t i = 0; i < xData.size(); ++i) {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                xData[i] =
                    static_cast<float>(static_cast<int>((st >> 33) % 2001u) - 1000) / 1000.0f;
            }
            rt::BufferId xId = 0, yId = 0;
            float* xHost = nullptr;
            float* yHost = nullptr;
            const std::size_t yElems = static_cast<std::size_t>(T) * n_used * sh.out_dim;
            if (!allocFloatsCopy(fx.pool, xData, xId, xHost, err) ||
                !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yId,
                          reinterpret_cast<void*&>(yHost), err)) {
                ok = false;
                why = tag + " 缓冲分配失败：" + err;
                fx.pool.release(wId, "h06.grouped.selftest");
                break;
            }
            std::vector<float> ref;
            bool routeOk = true;
            auto run = [&](int mode) -> bool {
                rt::Status st2{};
                if (mode == 0) {
                    setenv("QWEN4EXP_H02_PACK", "1", 1);
                    unsetenv("QWEN4EXP_H05_BATCH");
                    st2 = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId,
                                              ids.data(), sh.in_dim, sh.out_dim, n_expert, n_used,
                                              T, sh.x_used, "h06.grouped.selftest");
                } else if (mode == 1) {
                    setenv("QWEN4EXP_H02_PACK", "1", 1);
                    setenv("QWEN4EXP_H05_BATCH", "1", 1);
                    st2 = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId,
                                              ids.data(), sh.in_dim, sh.out_dim, n_expert, n_used,
                                              T, sh.x_used, "h06.grouped.selftest");
                } else {
                    st2 = rt::mul_mat_id_q4_k_grouped(fx.cache, fx.queues, fx.pool, wId, xId, yId,
                                                      plan, sh.in_dim, sh.out_dim, n_expert,
                                                      n_used, T, sh.x_used, "h06.grouped.selftest");
                }
                if (st2.code != rt::Status::Code::Ok) {
                    why = tag + " 调用失败 mode=" + std::to_string(mode) + " code=" +
                          std::to_string(static_cast<int>(st2.code)) + " " + st2.message;
                    return false;
                }
                return true;
            };
            auto compareAndSlots = [&](const char* what) -> bool {
                std::string d;
                if (!bitwiseEqual(ref, std::vector<float>(yHost, yHost + yElems), d)) {
                    why = tag + " " + what + " vs H02 整缓冲：" + d;
                    return false;
                }
                for (std::uint32_t sl = 0; sl < T * n_used; ++sl) {
                    if (std::memcmp(ref.data() + static_cast<std::size_t>(sl) * sh.out_dim,
                                    yHost + static_cast<std::size_t>(sl) * sh.out_dim,
                                    static_cast<std::size_t>(sh.out_dim) * sizeof(float)) != 0) {
                        why = tag + " " + what + " vs H02 slot " + std::to_string(sl) + " 不符";
                        return false;
                    }
                }
                return true;
            };
            if (!run(0)) {
                routeOk = false;
            } else {
                ref.assign(yHost, yHost + yElems);
                routeOk = run(1) && compareAndSlots("H05 合批");
                if (routeOk) routeOk = run(2) && compareAndSlots("聚组");
            }
            fx.pool.release(xId, "h06.grouped.selftest");
            fx.pool.release(yId, "h06.grouped.selftest");
            if (!routeOk) {
                ok = false;
                break;
            }
        }
        fx.pool.release(wId, "h06.grouped.selftest");
        if (!ok) break;
    }
    const rt::BufferStats after = fx.pool.stats();
    if (ok && (after.liveCount != 0 || after.inFlightCount != 0)) {
        ok = false;
        why = "缓冲池泄漏 live=" + std::to_string(after.liveCount) +
              " inFlight=" + std::to_string(after.inFlightCount);
    }
    report("h06_grouped_layout_real_dims", ok, why);
}

// ===========================================================================
// 7. 找茬 B1：大形状网格切块 + submitBatchOnce grid 维守卫
//    (a) gemm_q4_k_offset_command 单条 tokens·rows > 16,776,960 拒收；
//        gemm_q4_k_offset_commands 按 T 切块（2 条命令同一批），输出与 CPU 精确
//        参考逐位、与边界行逐行 gemv_q4_k_offset 逐位；
//    (b) submitBatchOnce 对 groupsPerGrid[0/1/2] > 65535 拒收 InvalidArgument；
//    (c) 聚组路径本身触发切块：out_dim=65536、单组 256 行（256·65536=16,777,216 >
//        上限）→ grouped 成功且与 H02/H05 逐位（若不切块会被 submitBatchOnce 拒收）。
// ===========================================================================
void test_h06_gemm_grid_chunking() {
    EnvGuard guard;
    clearAllSwitches();
    bool ok = true;
    std::string why;
    GpuFixture fx;
    std::string err;

    // ---- (a) rows=512, n=8, tokens=33000 → 16,896,000 > 16,776,960（2 段：32767+233）
    {
        const std::uint32_t n = 8, rows = 512, tokens = 33000;
        auto qv = [](std::uint32_t, std::uint32_t r, std::uint32_t i) -> int {
            return static_cast<int>((r * 5u + i * 7u + 1u) % 16u);
        };
        const std::vector<std::uint8_t> wBytes = makeQ4K3D(n, rows, 1, qv);
        std::vector<float> xData(static_cast<std::size_t>(tokens) * n);
        for (std::size_t i = 0; i < xData.size(); ++i) {
            xData[i] = static_cast<float>(static_cast<int>((i * 7u + 3u) % 5u) - 2);
        }
        rt::BufferId wId = 0, xId = 0, yId = 0;
        void* host = nullptr;
        float* xHost = nullptr;
        float* yHost = nullptr;
        const std::size_t yElems = static_cast<std::size_t>(tokens) * rows;
        if (!allocBytesCopy(fx.pool, wBytes, wId, host, err) ||
            !allocFloatsCopy(fx.pool, xData, xId, xHost, err) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yId,
                      reinterpret_cast<void*&>(yHost), err)) {
            ok = false;
            why = "B1a 缓冲分配失败：" + err;
        }
        if (ok) {
            // 单条命令越界拒收
            rt::BatchCommand one;
            rt::Status st = rt::gemm_q4_k_offset_command(fx.cache, wId, xId, yId, n, rows, tokens,
                                                         0, 0, 0, one, "h06.grouped.selftest");
            if (st.code != rt::Status::Code::InvalidArgument || st.stage != "queue" ||
                one.kernel || !one.args.empty()) {
                ok = false;
                why = "单条命令 tokens·rows 越界未拒收 code=" +
                      std::to_string(static_cast<int>(st.code));
            }
        }
        if (ok) {
            std::vector<rt::BatchCommand> cmds;
            rt::Status st = rt::gemm_q4_k_offset_commands(fx.cache, wId, xId, yId, n, rows, tokens,
                                                          0, 0, 0, cmds, "h06.grouped.selftest");
            if (st.code != rt::Status::Code::Ok) {
                ok = false;
                why = "切块命令构造失败 code=" + std::to_string(static_cast<int>(st.code)) +
                      " " + st.message;
            } else if (cmds.size() != 2) {
                ok = false;
                why = "期望 2 段（32767+233），实际 " + std::to_string(cmds.size());
            } else {
                for (const auto& c : cmds) {
                    if (c.dispatch.groupsPerGrid[0] == 0 ||
                        c.dispatch.groupsPerGrid[0] > 65535u) {
                        ok = false;
                        why = "切块后 grid.x 越界：" +
                              std::to_string(c.dispatch.groupsPerGrid[0]);
                    }
                }
                if (ok && cmds[0].dispatch.groupsPerGrid[0] != 65534u) {
                    ok = false;
                    why = "首段 grid.x 期望 65534，实际 " +
                          std::to_string(cmds[0].dispatch.groupsPerGrid[0]);
                }
            }
            if (ok) {
                rt::BatchId batch = 0;
                st = fx.queues.submitBatch(1, cmds, batch, "h06.grouped.selftest");
                if (st.code == rt::Status::Code::Ok) {
                    rt::BatchInfo info;
                    st = fx.queues.wait(batch, rt::kMoeWaitTimeoutMs, info);
                    if (st.code != rt::Status::Code::Timeout) {
                        fx.queues.forget(batch, "h06.grouped.selftest");
                    }
                }
                if (st.code != rt::Status::Code::Ok) {
                    ok = false;
                    why = "切块批提交失败 code=" + std::to_string(static_cast<int>(st.code)) +
                          " " + st.message;
                }
            }
            if (ok) {
                // CPU 精确参考（d=1/sc=1/dmin=0/m=0 → 值 = q；x 为小整数 → f32 精确）
                for (std::uint32_t t = 0; t < tokens && ok; ++t) {
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        int acc = 0;
                        for (std::uint32_t i = 0; i < n; ++i) {
                            acc += qv(0, r, i) * static_cast<int>(xData[static_cast<std::size_t>(t) * n + i]);
                        }
                        const float want = static_cast<float>(acc);
                        std::uint32_t a = 0, b = 0;
                        std::memcpy(&a, &want, sizeof(a));
                        std::memcpy(&b, &yHost[static_cast<std::size_t>(t) * rows + r], sizeof(b));
                        if (a != b) {
                            ok = false;
                            why = "切块输出与 CPU 精确参考不符 t=" + std::to_string(t) +
                                  " r=" + std::to_string(r);
                            break;
                        }
                    }
                }
            }
            if (ok) {
                // 边界行与单行 gemv_q4_k_offset 逐位（块边界 32766/32767/32768 等）
                rt::BufferId xRowId = 0, yRowId = 0;
                float* xRowHost = nullptr;
                float* yRowHost = nullptr;
                if (!allocRaw(fx.pool, static_cast<rt::Bytes>(n * sizeof(float)), xRowId,
                              reinterpret_cast<void*&>(xRowHost), err) ||
                    !allocRaw(fx.pool, static_cast<rt::Bytes>(rows * sizeof(float)), yRowId,
                              reinterpret_cast<void*&>(yRowHost), err)) {
                    ok = false;
                    why = "边界行缓冲分配失败：" + err;
                } else {
                    const std::uint32_t boundary[] = {0u, 1u, 32766u, 32767u, 32768u, 32999u};
                    for (std::uint32_t t : boundary) {
                        if (!ok) break;
                        std::memcpy(xRowHost, xData.data() + static_cast<std::size_t>(t) * n,
                                    n * sizeof(float));
                        rt::Status st = rt::gemv_q4_k_offset(fx.cache, fx.queues, wId, xRowId,
                                                             yRowId, n, rows, 0, nullptr,
                                                             "h06.grouped.selftest");
                        if (st.code != rt::Status::Code::Ok) {
                            ok = false;
                            why = "边界行 gemv 失败 t=" + std::to_string(t);
                            break;
                        }
                        if (std::memcmp(yRowHost, yHost + static_cast<std::size_t>(t) * rows,
                                        static_cast<std::size_t>(rows) * sizeof(float)) != 0) {
                            ok = false;
                            why = "边界行与 gemv_q4_k_offset 逐位不符 t=" + std::to_string(t);
                        }
                    }
                    fx.pool.release(xRowId, "h06.grouped.selftest");
                    fx.pool.release(yRowId, "h06.grouped.selftest");
                }
            }
        }
        if (wId != 0) fx.pool.release(wId, "h06.grouped.selftest");
        if (xId != 0) fx.pool.release(xId, "h06.grouped.selftest");
        if (yId != 0) fx.pool.release(yId, "h06.grouped.selftest");
    }

    // ---- (b) submitBatchOnce grid 维守卫（防线前移）：groupsPerGrid[i] > 65535 拒收
    if (ok) {
        const std::uint32_t n = 8, rows = 8;
        const std::vector<std::uint8_t> wBytes =
            makeQ4K3D(n, rows, 1, [](std::uint32_t, std::uint32_t, std::uint32_t) { return 1; });
        std::vector<float> xData(static_cast<std::size_t>(n), 1.0f);
        rt::BufferId wId = 0, xId = 0, yId = 0;
        void* host = nullptr;
        float* xHost = nullptr;
        float* yHost = nullptr;
        if (!allocBytesCopy(fx.pool, wBytes, wId, host, err) ||
            !allocFloatsCopy(fx.pool, xData, xId, xHost, err) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(rows * sizeof(float)), yId,
                      reinterpret_cast<void*&>(yHost), err)) {
            ok = false;
            why = "B1b 缓冲分配失败：" + err;
        }
        if (ok) {
            rt::BatchCommand small;
            rt::Status st = rt::gemm_q4_k_offset_command(fx.cache, wId, xId, yId, n, rows, 1, 0, 0,
                                                         0, small, "h06.grouped.selftest");
            if (st.code != rt::Status::Code::Ok) {
                ok = false;
                why = "小命令构造失败";
            }
            const rt::BufferStats base = fx.pool.stats();
            const std::uint64_t compile0 = fx.cache.compileCount();
            for (int dim = 0; dim < 3 && ok; ++dim) {
                rt::BatchCommand bad = small;
                bad.dispatch.groupsPerGrid[dim] = 65536u;
                std::vector<rt::BatchCommand> one{bad};
                rt::BatchId batch = 123;
                st = fx.queues.submitBatch(1, one, batch, "h06.grouped.selftest");
                if (st.code != rt::Status::Code::InvalidArgument || st.stage != "queue" ||
                    batch != 0) {
                    ok = false;
                    why = "grid 维 " + std::to_string(dim) +
                          " > 65535 未拒收 code=" + std::to_string(static_cast<int>(st.code));
                }
                const rt::BufferStats s2 = fx.pool.stats();
                if (ok && (s2.liveCount != base.liveCount || s2.inFlightCount != 0 ||
                           fx.cache.compileCount() != compile0)) {
                    ok = false;
                    why = "grid 越界拒收路径动了池/缓存";
                }
            }
        }
        if (wId != 0) fx.pool.release(wId, "h06.grouped.selftest");
        if (xId != 0) fx.pool.release(xId, "h06.grouped.selftest");
        if (yId != 0) fx.pool.release(yId, "h06.grouped.selftest");
    }

    // ---- (c) 聚组路径触发切块：out_dim=65536、单组 256 行（256·65536 = 16,777,216 > 上限）
    if (ok) {
        const std::uint32_t in_dim = 8, out_dim = 65536, n_expert = 1, n_used = 8, T = 32;
        const std::vector<std::uint8_t> wBytes =
            makeQ4K3D(in_dim, out_dim, n_expert,
                      [](std::uint32_t, std::uint32_t r, std::uint32_t i) -> int {
                          return static_cast<int>((r * 3u + i * 5u + 1u) % 16u);
                      });
        std::vector<float> xData(static_cast<std::size_t>(T) * in_dim);
        for (std::size_t i = 0; i < xData.size(); ++i) {
            xData[i] = static_cast<float>(static_cast<int>((i * 11u + 5u) % 13u) - 6) * 0.125f;
        }
        rt::BufferId wId = 0, xId = 0, yId = 0;
        void* host = nullptr;
        float* xHost = nullptr;
        float* yHost = nullptr;
        const std::size_t yElems = static_cast<std::size_t>(T) * n_used * out_dim;
        if (!allocBytesCopy(fx.pool, wBytes, wId, host, err) ||
            !allocFloatsCopy(fx.pool, xData, xId, xHost, err) ||
            !allocRaw(fx.pool, static_cast<rt::Bytes>(yElems * sizeof(float)), yId,
                      reinterpret_cast<void*&>(yHost), err)) {
            ok = false;
            why = "B1c 缓冲分配失败：" + err;
        }
        if (ok) {
            const std::vector<std::uint32_t> ids(static_cast<std::size_t>(T) * n_used, 0u);
            const rt::MoeGroupPlan plan = makePlan(ids, T, n_used);
            // 单条命令对 256 行会越界 → 必须切块
            rt::BatchCommand one;
            rt::Status st = rt::gemm_q4_k_offset_command(fx.cache, wId, xId, yId, in_dim, out_dim,
                                                         256, 0, 0, 0, one, "h06.grouped.selftest");
            if (st.code != rt::Status::Code::InvalidArgument) {
                ok = false;
                why = "B1c 单条命令 256×65536 未拒收";
            }
            std::vector<float> ref;
            if (ok) {
                setenv("QWEN4EXP_H02_PACK", "1", 1);
                unsetenv("QWEN4EXP_H05_BATCH");
                st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId, ids.data(),
                                         in_dim, out_dim, n_expert, n_used, T, 1u,
                                         "h06.grouped.selftest");
                if (st.code != rt::Status::Code::Ok) {
                    ok = false;
                    why = "B1c H02 基线失败 code=" + std::to_string(static_cast<int>(st.code)) +
                          " " + st.message;
                } else {
                    ref.assign(yHost, yHost + yElems);
                }
            }
            std::string d;
            if (ok) {
                setenv("QWEN4EXP_H05_BATCH", "1", 1);
                st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId, ids.data(),
                                         in_dim, out_dim, n_expert, n_used, T, 1u,
                                         "h06.grouped.selftest");
                if (st.code != rt::Status::Code::Ok ||
                    !bitwiseEqual(ref, std::vector<float>(yHost, yHost + yElems), d)) {
                    ok = false;
                    why = "B1c H05 vs H02 不符：" + d;
                }
            }
            if (ok) {
                st = rt::mul_mat_id_q4_k_grouped(fx.cache, fx.queues, fx.pool, wId, xId, yId, plan,
                                                 in_dim, out_dim, n_expert, n_used, T, 1u,
                                                 "h06.grouped.selftest");
                if (st.code != rt::Status::Code::Ok) {
                    ok = false;
                    why = "B1c 聚组切块失败 code=" + std::to_string(static_cast<int>(st.code)) +
                          " " + st.message;
                } else if (!bitwiseEqual(ref, std::vector<float>(yHost, yHost + yElems), d)) {
                    ok = false;
                    why = "B1c 聚组切块 vs H02 不符：" + d;
                }
            }
        }
        if (wId != 0) fx.pool.release(wId, "h06.grouped.selftest");
        if (xId != 0) fx.pool.release(xId, "h06.grouped.selftest");
        if (yId != 0) fx.pool.release(yId, "h06.grouped.selftest");
    }

    const rt::BufferStats after = fx.pool.stats();
    if (ok && (after.liveCount != 0 || after.inFlightCount != 0)) {
        ok = false;
        why = "缓冲池泄漏 live=" + std::to_string(after.liveCount) +
              " inFlight=" + std::to_string(after.inFlightCount);
    }
    report("h06_gemm_grid_chunking", ok, why);
}

}  // namespace

int main() {
    test_h06_switch_matrix();
    test_h06_grouped_layout_exact();
    test_h06_grouped_layout_real_dims();
    test_h06_gemm_grid_chunking();
    test_h06_grouped_plan_invalid();
    test_h06_grouped_experts_bitwise();
    test_h06_switch_off_equals_h05();

    std::printf("[h06_grouped_selftest] 总计：通过 %d / 失败 %d\n", g_ran - g_failures, g_failures);
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
