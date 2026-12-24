// tests/engine/qwen4exp_txn_test.cpp —— I01 transaction 自测（qwen4exp_txn_selftest）。
//
// 任务卡 tasks/I.md I01：为 KV、递归（SSM state）、卷积（conv 历史）、压缩索引
// （indexer cache）、采样（采样/贪心状态）分别实现临时分支。验收：每种状态单卡；
// 接受 0 至全部、取消与重算状态一致。
//
// 覆盖：
//   A. 离线（仅需 spec，不需要权重；spec 缺失则 SKIP）——用测试侧 simulateAdvance
//      按引擎写状态的真实模式（KV/indexer 只写位置 [pos, pos+T) 的行；SSM
//      state/conv/PLE 历史双缓冲逐 token 翻转并整块重写；position/tokens_seen
//      追加）驱动事务原语：
//      - txn_offline_api_contract：默认 mask==0 no-op / 未知位拒收 / 未 open 拒收 /
//        重复 branch 拒收 / 未分支状态 accept/discard 拒收 / 活动分支时 fork 与
//        commit 拒收 / clear 与 release 清掉活动分支 / branch 零副作用；
//      - txn_offline_state_{kv,ssm,conv,indexer,sample}：五种状态各自单卡的
//        branch→推进→accept（==直接推进逐位）/ discard（==从未分支逐位）；
//      - txn_offline_mixed_32：接受 0 至全部（全部 32 种混合掩码，accept-then-
//        discard 与 discard-then-accept 两种调用序）；
//      - txn_offline_independent_branch_positions：各状态独立在不同位置分支、
//        混合接受/丢弃；
//      - txn_offline_memory_cost：max_ctx=4096 口径每状态分支内存代价（快照实测
//        字节与几何公式一致；KV/indexer/sample 增量 0）。
//   B. 真实主模型（模型 / spec 缺失即 SKIP 门控；小用例）：
//      - fork 后 branch、多 token 推进（greedy 链 3 步）、混合接受；
//      - real_txn_branch_accept_equals_direct：accept 后状态与「不分支直接推进」
//        逐位一致（全状态全缓冲 memcmp==0）+ 推进每步 logits 逐位一致；
//      - real_txn_discard_equals_origin：discard 后状态与「从未分支（停在原点）」
//        逐位一致（KV/indexer 全缓冲、SSM/conv/PLE 活跃缓冲+cur、position/
//        tokens_seen）；
//      - real_txn_mixed_accept_13：13 种混合掩码（逐状态混合接受，含每种单类型
//        discard 其余 accept 的 5 组）逐状态对参考一致；
//      - real_txn_consistent_partial_accept：一致部分接受 m=1,2（branch(All)→推进3→
//        accept(All)→commit 滚动重放到 m）后续生成与「直接推进 m 步再续生成」逐位一致；
//      - real_txn_continue_generate：accept / discard 后续贪心生成与无分支路径
//        token 序列与逐步 logits 逐位一致。
//
// 功能卡不做计时结论（机器上有 H 卡在测性能）：用例只断言正确性与逐位一致性，
// 打印的耗时/RSS 仅为观测量。
//
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <sys/resource.h>

namespace {

using engine::Qwen4expLayerKind;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expSession;
using engine::HybridStatus;

constexpr std::uint32_t kKv = engine::kQwen4expStateKv;
constexpr std::uint32_t kSsm = engine::kQwen4expStateSsm;
constexpr std::uint32_t kConv = engine::kQwen4expStateConv;
constexpr std::uint32_t kIdx = engine::kQwen4expStateIndexer;
constexpr std::uint32_t kSample = engine::kQwen4expStateSample;
constexpr std::uint32_t kAll = engine::kQwen4expStateAll;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_txn_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_txn_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_txn_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_txn_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

long maxRssBytes() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return static_cast<long>(ru.ru_maxrss);
}

struct Fx {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::PipelineCache cache{device};
    rt::QueueSet queues{device, pool};
};

std::string specPathDefault() {
    if (const char* env = std::getenv("I01_SPEC")) return env;
    if (const char* env = std::getenv("G10_SPEC")) return env;
    if (const char* env = std::getenv("G09_SPEC")) return env;
    return std::string(I01_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
}

std::string modelDirDefault() {
    if (const char* env = std::getenv("I01_MODEL_DIR")) return env;
    if (const char* env = std::getenv("G10_MODEL_DIR")) return env;
    if (const char* env = std::getenv("G09_MODEL_DIR")) return env;
    return I01_MODEL_DIR_DEFAULT;
}

// ---------------------------------------------------------------------------
// 会话状态缓冲的逐层 CPU 视图（按 open_qwen4exp_session 的分配顺序解析
// clear_ranges；测试侧独立实现，用于按状态类型比较/模拟写入）。
// ---------------------------------------------------------------------------

struct LayerView {
    void* kv = nullptr;
    std::uint64_t kvBytes = 0;
    void* idx = nullptr;
    std::uint64_t idxBytes = 0;
    void* convA = nullptr;
    void* convB = nullptr;
    std::uint64_t convBytes = 0;
    void* stateA = nullptr;
    void* stateB = nullptr;
    std::uint64_t stateBytes = 0;
    void* histA = nullptr;
    void* histB = nullptr;
    std::uint64_t histBytes = 0;
};

bool collectViews(const Qwen4expSession& s, const Qwen4expPlan& plan,
                  std::vector<LayerView>& out) {
    out.assign(static_cast<std::size_t>(plan.layer_count()), LayerView{});
    std::size_t r = 0;
    auto next = [&](void** p, std::uint64_t* b) -> bool {
        if (r >= s.clear_ranges.size() || s.clear_ranges[r].ptr == nullptr ||
            s.clear_ranges[r].bytes == 0) {
            return false;
        }
        *p = s.clear_ranges[r].ptr;
        *b = s.clear_ranges[r].bytes;
        ++r;
        return true;
    };
    for (int il = 0; il < plan.layer_count(); ++il) {
        LayerView& v = out[static_cast<std::size_t>(il)];
        std::uint64_t bytes = 0;
        if (plan.layer_kind(il) == Qwen4expLayerKind::Attn) {
            if (!next(&v.kv, &v.kvBytes)) return false;
            if (!next(&v.idx, &v.idxBytes)) return false;
        } else {
            if (!next(&v.convA, &v.convBytes)) return false;
            if (!next(&v.convB, &bytes)) return false;
            if (bytes != v.convBytes) return false;
            if (!next(&v.stateA, &v.stateBytes)) return false;
            if (!next(&v.stateB, &bytes)) return false;
            if (bytes != v.stateBytes) return false;
            if (plan.layer_kind(il) == Qwen4expLayerKind::Ple) {
                if (!next(&v.histA, &v.histBytes)) return false;
                if (!next(&v.histB, &bytes)) return false;
                if (bytes != v.histBytes) return false;
            }
        }
    }
    return r == s.clear_ranges.size();
}

// 确定性 bit 模式（只用于逐位比较，不参与浮点运算）。
std::uint32_t patBits(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return static_cast<std::uint32_t>((x ^ (x >> 31)) & 0xFFFFFFFFull);
}

float patFloat(std::uint64_t x) {
    const std::uint32_t b = patBits(x);
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// 状态比较（按状态类型）
//   Kv / Indexer ：全缓冲逐字节（测试不变式：位置 ≥ position 的行恒为 0，未分支
//                  建立；discard 清零后同样成立；accept 与 direct 同为零尾）。
//   Ssm / Conv   ：活跃缓冲（cur 指向）+ cur 标记逐字节（ping-pong 另一缓冲是旧值、
//                  引擎不读，不计入语义状态）。
//   Sample       ：position + tokens_seen。
// ---------------------------------------------------------------------------

std::string compareState(std::uint32_t bits, const Qwen4expSession& a,
                         const Qwen4expSession& b, const Qwen4expPlan& plan, bool* matched) {
    *matched = false;
    std::vector<LayerView> va, vb;
    if (!collectViews(a, plan, va) || !collectViews(b, plan, vb)) return "views 布局不符";
    auto cmpBytes = [](const void* pa, const void* pb, std::uint64_t bytes) -> bool {
        return std::memcmp(pa, pb, static_cast<std::size_t>(bytes)) == 0;
    };
    if (bits & kKv) {
        for (int il = 0; il < plan.layer_count(); ++il) {
            const LayerView& x = va[static_cast<std::size_t>(il)];
            const LayerView& y = vb[static_cast<std::size_t>(il)];
            if (x.kvBytes == 0) continue;
            if (!cmpBytes(x.kv, y.kv, x.kvBytes)) {
                return "KV 层 " + std::to_string(il) + " 全缓冲不逐位一致";
            }
        }
    }
    if (bits & kIdx) {
        for (int il = 0; il < plan.layer_count(); ++il) {
            const LayerView& x = va[static_cast<std::size_t>(il)];
            const LayerView& y = vb[static_cast<std::size_t>(il)];
            if (x.idxBytes == 0) continue;
            if (!cmpBytes(x.idx, y.idx, x.idxBytes)) {
                return "indexer 层 " + std::to_string(il) + " 全缓冲不逐位一致";
            }
        }
    }
    if (bits & kSsm) {
        if (a.ssm_state_cur != b.ssm_state_cur) return "ssm_state_cur 不一致";
        for (int il = 0; il < plan.layer_count(); ++il) {
            const LayerView& x = va[static_cast<std::size_t>(il)];
            const LayerView& y = vb[static_cast<std::size_t>(il)];
            if (x.stateBytes == 0) continue;
            const void* pa = a.ssm_state_cur[static_cast<std::size_t>(il)] ? x.stateB : x.stateA;
            const void* pb = b.ssm_state_cur[static_cast<std::size_t>(il)] ? y.stateB : y.stateA;
            if (!cmpBytes(pa, pb, x.stateBytes)) {
                return "SSM state 层 " + std::to_string(il) + " 活跃缓冲不逐位一致";
            }
        }
    }
    if (bits & kConv) {
        if (a.ssm_conv_cur != b.ssm_conv_cur) return "ssm_conv_cur 不一致";
        if (a.ple_hist_cur != b.ple_hist_cur) return "ple_hist_cur 不一致";
        for (int il = 0; il < plan.layer_count(); ++il) {
            const LayerView& x = va[static_cast<std::size_t>(il)];
            const LayerView& y = vb[static_cast<std::size_t>(il)];
            if (x.convBytes != 0) {
                const void* pa = a.ssm_conv_cur[static_cast<std::size_t>(il)] ? x.convB : x.convA;
                const void* pb = b.ssm_conv_cur[static_cast<std::size_t>(il)] ? y.convB : y.convA;
                if (!cmpBytes(pa, pb, x.convBytes)) {
                    return "SSM conv 历史层 " + std::to_string(il) + " 活跃缓冲不逐位一致";
                }
            }
            if (x.histBytes != 0) {
                const void* pa = a.ple_hist_cur[static_cast<std::size_t>(il)] ? x.histB : x.histA;
                const void* pb = b.ple_hist_cur[static_cast<std::size_t>(il)] ? y.histB : y.histA;
                if (!cmpBytes(pa, pb, x.histBytes)) {
                    return "PLE conv 历史层 " + std::to_string(il) + " 活跃缓冲不逐位一致";
                }
            }
        }
    }
    if (bits & kSample) {
        if (a.position != b.position) {
            return "position 不一致: " + std::to_string(a.position) + " vs " +
                   std::to_string(b.position);
        }
        if (a.tokens_seen != b.tokens_seen) return "tokens_seen 不一致";
    }
    *matched = true;
    return {};
}

bool allBuffersEqual(const Qwen4expSession& a, const Qwen4expSession& b, std::string* why) {
    if (a.clear_ranges.size() != b.clear_ranges.size()) {
        *why = "clear_ranges 数量不一致";
        return false;
    }
    for (std::size_t i = 0; i < a.clear_ranges.size(); ++i) {
        if (a.clear_ranges[i].bytes != b.clear_ranges[i].bytes) {
            *why = "clear_ranges 字节数不一致 idx=" + std::to_string(i);
            return false;
        }
        if (std::memcmp(a.clear_ranges[i].ptr, b.clear_ranges[i].ptr,
                        static_cast<std::size_t>(a.clear_ranges[i].bytes)) != 0) {
            *why = "clear_ranges 缓冲不逐字节一致 idx=" + std::to_string(i);
            return false;
        }
    }
    if (a.position != b.position || a.tokens_seen != b.tokens_seen) {
        *why = "position/tokens_seen 不一致";
        return false;
    }
    if (a.ssm_conv_cur != b.ssm_conv_cur || a.ssm_state_cur != b.ssm_state_cur ||
        a.ple_hist_cur != b.ple_hist_cur) {
        *why = "cur 指针向量不一致";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 离线：制造符合引擎写模式的初始状态 + 模拟推进（不带权重）
// ---------------------------------------------------------------------------

// 初始状态：位置 [0, pos0) 的 KV/indexer 行写 bit 模式，[pos0, max_ctx) 清零
// （引擎不变式：未写过的行恒为 0）；SSM state / conv / PLE 历史整块写 bit 模式；
// cur 指针按层交错（覆盖 cur=0/1 两种分支起点）；position=pos0、tokens_seen 填满。
void makeOriginState(Qwen4expSession& s, const Qwen4expPlan& plan, std::uint32_t pos0,
                     std::uint32_t seed) {
    const auto& hp = plan.hparams();
    const std::uint64_t nkv = static_cast<std::uint64_t>(2 * hp.n_head_kv);
    const std::uint64_t hd = static_cast<std::uint64_t>(hp.head_dim);
    const std::uint64_t idxDim = static_cast<std::uint64_t>(hp.indexer_head_count > 0
                                                                ? hp.indexer_key_length
                                                                : 0);
    std::vector<LayerView> views;
    if (!collectViews(s, plan, views)) return;
    for (int il = 0; il < plan.layer_count(); ++il) {
        const LayerView& v = views[static_cast<std::size_t>(il)];
        const std::uint64_t li = static_cast<std::uint64_t>(il);
        if (v.kvBytes != 0) {
            auto* kv = static_cast<float*>(v.kv);
            std::memset(kv, 0, static_cast<std::size_t>(v.kvBytes));
            for (std::uint64_t pos = 0; pos < pos0; ++pos) {
                for (std::uint64_t sl = 0; sl < nkv; ++sl) {
                    for (std::uint64_t d = 0; d < hd; ++d) {
                        const std::uint64_t o = ((sl * s.max_ctx + pos) * hd) + d;
                        kv[o] = patFloat(seed * 1000003ull + li * 100003ull + o);
                    }
                }
            }
            auto* idx = static_cast<float*>(v.idx);
            std::memset(idx, 0, static_cast<std::size_t>(v.idxBytes));
            for (std::uint64_t pos = 0; pos < pos0; ++pos) {
                for (std::uint64_t d = 0; d < idxDim; ++d) {
                    idx[pos * idxDim + d] =
                        patFloat(seed * 2000003ull + li * 200003ull + pos * 4096ull + d);
                }
            }
        }
        auto fill = [&](void* p, std::uint64_t bytes, std::uint64_t salt) {
            auto* f = static_cast<float*>(p);
            const std::uint64_t n = bytes / sizeof(float);
            for (std::uint64_t j = 0; j < n; ++j) f[j] = patFloat(seed * 3000017ull + salt + j);
        };
        if (v.stateBytes != 0) {
            fill(v.stateA, v.stateBytes, li * 400003ull + 1);
            fill(v.stateB, v.stateBytes, li * 400003ull + 2);
        }
        if (v.convBytes != 0) {
            fill(v.convA, v.convBytes, li * 500009ull + 1);
            fill(v.convB, v.convBytes, li * 500009ull + 2);
        }
        if (v.histBytes != 0) {
            fill(v.histA, v.histBytes, li * 600011ull + 1);
            fill(v.histB, v.histBytes, li * 600011ull + 2);
        }
    }
    for (std::size_t li = 0; li < s.ssm_state_cur.size(); ++li) {
        s.ssm_state_cur[li] = static_cast<std::uint8_t>(li % 2);
        s.ssm_conv_cur[li] = static_cast<std::uint8_t>((li + 1) % 2);
        s.ple_hist_cur[li] = static_cast<std::uint8_t>((li + 1) % 2);
    }
    s.position = pos0;
    s.tokens_seen.clear();
    for (std::uint32_t i = 0; i < pos0; ++i) s.tokens_seen.push_back(static_cast<std::int32_t>(500 + i));
}

// 模拟 append 推进 T 个 token（镜像引擎写模式 + append 的 high-water 记账）：
//   KV：每个 ATTN 层写位置 [pos, pos+T) 的行（2*n_kv_head 个 slice × head_dim）；
//   indexer：每个 ATTN 层写位置 [pos, pos+T) 的行（idx_dim）；
//   SSM state / conv / PLE 历史：逐 token ping-pong（写另一缓冲、翻转 cur）；
//   position += T、tokens_seen 追加；分支中的 KV/indexer 更新 high-water。
bool simulateAdvance(Qwen4expSession& s, const Qwen4expPlan& plan, const std::int32_t* ids,
                     std::uint32_t T) {
    const auto& hp = plan.hparams();
    const std::uint64_t nkv = static_cast<std::uint64_t>(2 * hp.n_head_kv);
    const std::uint64_t hd = static_cast<std::uint64_t>(hp.head_dim);
    const std::uint64_t idxDim =
        hp.indexer_head_count > 0 ? static_cast<std::uint64_t>(hp.indexer_key_length) : 0;
    if (static_cast<std::uint64_t>(s.position) + T > s.max_ctx) return false;
    std::vector<LayerView> views;
    if (!collectViews(s, plan, views)) return false;
    const std::uint32_t pos0 = s.position;
    for (std::uint32_t t = 0; t < T; ++t) {
        const std::uint64_t pos = pos0 + t;
        const std::uint64_t tok = static_cast<std::uint64_t>(ids[t]);
        for (int il = 0; il < plan.layer_count(); ++il) {
            const std::size_t li = static_cast<std::size_t>(il);
            const LayerView& v = views[li];
            const std::uint64_t ou = static_cast<std::uint64_t>(il);
            if (v.kvBytes != 0) {
                auto* kv = static_cast<float*>(v.kv);
                for (std::uint64_t sl = 0; sl < nkv; ++sl) {
                    for (std::uint64_t d = 0; d < hd; ++d) {
                        const std::uint64_t o = ((sl * s.max_ctx + pos) * hd) + d;
                        kv[o] = patFloat(77777ull + ou * 131ull + tok * 17ull + o);
                    }
                }
                auto* idx = static_cast<float*>(v.idx);
                for (std::uint64_t d = 0; d < idxDim; ++d) {
                    idx[pos * idxDim + d] =
                        patFloat(88888ull + ou * 137ull + tok * 19ull + pos * 4096ull + d);
                }
            }
            if (v.stateBytes != 0) {
                const bool cur = s.ssm_state_cur[li] != 0;
                void* next = cur ? v.stateA : v.stateB;
                auto* f = static_cast<float*>(next);
                const std::uint64_t n = v.stateBytes / sizeof(float);
                for (std::uint64_t j = 0; j < n; ++j) {
                    f[j] = patFloat(99991ull + ou * 101ull + tok * 23ull + pos * 8192ull + j);
                }
                s.ssm_state_cur[li] = cur ? 0 : 1;
            }
            if (v.convBytes != 0) {
                const bool cur = s.ssm_conv_cur[li] != 0;
                void* next = cur ? v.convA : v.convB;
                auto* f = static_cast<float*>(next);
                const std::uint64_t n = v.convBytes / sizeof(float);
                for (std::uint64_t j = 0; j < n; ++j) {
                    f[j] = patFloat(55501ull + ou * 103ull + tok * 29ull + pos * 4096ull + j);
                }
                s.ssm_conv_cur[li] = cur ? 0 : 1;
            }
            if (v.histBytes != 0) {
                const bool cur = s.ple_hist_cur[li] != 0;
                void* next = cur ? v.histA : v.histB;
                auto* f = static_cast<float*>(next);
                const std::uint64_t n = v.histBytes / sizeof(float);
                for (std::uint64_t j = 0; j < n; ++j) {
                    f[j] = patFloat(44401ull + ou * 107ull + tok * 31ull + pos * 4096ull + j);
                }
                s.ple_hist_cur[li] = cur ? 0 : 1;
            }
        }
        s.position = pos0 + t + 1;
        s.tokens_seen.push_back(ids[t]);
        if (s.txn.mask != 0) {
            if (s.txn.mask & kKv) s.txn.kv_high_water = std::max(s.txn.kv_high_water, s.position);
            if (s.txn.mask & kIdx) s.txn.idx_high_water = std::max(s.txn.idx_high_water, s.position);
        }
    }
    return true;
}

bool forkSession(Fx& fx, const Qwen4expPlan& plan, const Qwen4expSession& src,
                 Qwen4expSession& dst, std::string* why) {
    HybridStatus st = engine::fork_qwen4exp_session(fx.pool, plan, src, dst);
    if (!st.ok()) {
        *why = "fork: " + st.message;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// A1. 离线 API 契约与开关默认关
// ---------------------------------------------------------------------------

void testOfflineApiContract(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "txn_offline_api_contract";
    Qwen4expSession base, clone, other, pre;
    HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 32, base);
    if (!st.ok()) {
        report(name, false, "open base: " + st.message);
        return;
    }
    st = engine::open_qwen4exp_session(fx.pool, plan, 32, clone);
    if (!st.ok()) {
        report(name, false, "open clone: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &base);
        return;
    }
    st = engine::open_qwen4exp_session(fx.pool, plan, 32, other);
    if (!st.ok()) {
        report(name, false, "open other: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &base);
        engine::release_qwen4exp_session(fx.pool, &clone);
        return;
    }
    st = engine::open_qwen4exp_session(fx.pool, plan, 32, pre);
    if (!st.ok()) {
        report(name, false, "open pre: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &other);
        engine::release_qwen4exp_session(fx.pool, &clone);
        engine::release_qwen4exp_session(fx.pool, &base);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;

    // 1) 默认关：open 后 txn.mask==0；mask==0 的 branch/accept/discard 都是 no-op
    if (base.txn.mask != 0) {
        ok = false;
        why = "open 后 txn.mask 非 0";
    }
    if (ok) {
        makeOriginState(base, plan, 4, 1);
        Qwen4expSession ref;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 32, ref).ok()) {
            ok = false;
            why = "open ref 失败";
        } else {
            makeOriginState(ref, plan, 4, 1);
            st = engine::branch_qwen4exp_session(fx.pool, plan, base);
            if (!st.ok()) {
                ok = false;
                why = "branch(默认 0) 失败: " + st.message;
            }
            if (ok) {
                st = engine::accept_qwen4exp_session(fx.pool, plan, base);
                if (!st.ok()) {
                    ok = false;
                    why = "accept(默认 0) 失败: " + st.message;
                }
            }
            if (ok) {
                st = engine::discard_qwen4exp_session(fx.pool, plan, base);
                if (!st.ok()) {
                    ok = false;
                    why = "discard(默认 0) 失败: " + st.message;
                }
            }
            if (ok) {
                std::string bwhy;
                if (!allBuffersEqual(base, ref, &bwhy) || base.txn.mask != 0) {
                    ok = false;
                    why = "默认 mask==0 no-op 改变了状态: " + bwhy;
                }
            }
            engine::release_qwen4exp_session(fx.pool, &ref);
        }
    }
    // 2) 未知位 / 未 open 拒收
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, plan, base, 1u << 5);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "未知位 branch 未拒收";
        }
    }
    if (ok) {
        st = engine::accept_qwen4exp_session(fx.pool, plan, base, 1u << 7);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "未知位 accept 未拒收";
        }
    }
    if (ok) {
        Qwen4expSession unopened;
        st = engine::branch_qwen4exp_session(fx.pool, plan, unopened, kAll);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "未 open 会话 branch 未拒收";
        }
    }
    // 3) 未分支状态 accept/discard 拒收
    if (ok) {
        st = engine::accept_qwen4exp_session(fx.pool, plan, base, kKv);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "未分支状态 accept 未拒收";
        }
    }
    if (ok) {
        st = engine::discard_qwen4exp_session(fx.pool, plan, base, kSample);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "未分支状态 discard 未拒收";
        }
    }
    // 4) branch 零副作用（全部状态位：branch(All) 后状态/缓冲逐字节不变）
    if (ok) {
        std::string bwhy;
        if (!forkSession(fx, plan, base, pre, &why)) {
            ok = false;
        } else {
            st = engine::branch_qwen4exp_session(fx.pool, plan, base, kAll);
            if (!st.ok()) {
                ok = false;
                why = "branch(All) 失败: " + st.message;
            } else if (!allBuffersEqual(base, pre, &bwhy)) {
                ok = false;
                why = "branch(All) 有副作用: " + bwhy;
            }
        }
    }
    // 5) 重复 branch 同一状态位拒收
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, plan, base, kKv);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "重复 branch(Kv) 未拒收";
        }
    }
    // 6) 活动分支时 fork / commit 拒收
    if (ok) {
        st = engine::fork_qwen4exp_session(fx.pool, plan, base, clone);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "活动分支 fork 未拒收";
        }
    }
    if (ok) {
        // 反向：src 无活动分支、dst 有活动分支 → 也拒收
        Qwen4expSession idle;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 32, idle).ok()) {
            ok = false;
            why = "open idle 失败";
        } else {
            st = engine::fork_qwen4exp_session(fx.pool, plan, idle, base);
            if (st.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "目标有活动分支 fork 未拒收";
            }
            engine::release_qwen4exp_session(fx.pool, &idle);
        }
    }
    if (ok) {
        engine::Qwen4expWeights noWeights;
        std::uint32_t replayed = 9;
        st = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, noWeights, base,
                                            other, 0, &replayed, 0);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "活动分支 commit(session) 未拒收";
        }
    }
    if (ok) {
        engine::Qwen4expWeights noWeights;
        std::uint32_t replayed = 9;
        st = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, noWeights, pre,
                                            base, 4, &replayed, 0);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "活动分支 commit(checkpoint) 未拒收";
        }
    }
    // 7) 部分接受：接受 Kv 后其余仍在活动分支；再接受剩余位
    if (ok) {
        st = engine::accept_qwen4exp_session(fx.pool, plan, base, kKv);
        if (!st.ok() || base.txn.mask != (kAll & ~kKv)) {
            ok = false;
            why = "部分 accept 后活动位不符";
        }
    }
    // 8) clear 清掉活动分支并释放快照；之后 fork 可再次进行
    if (ok) {
        if (base.txn.ssm_snap == 0 || base.txn.conv_snap == 0) {
            ok = false;
            why = "branch(All) 未分配 SSM/conv 快照";
        }
    }
    if (ok) {
        st = engine::clear_qwen4exp_session(fx.pool, base);
        if (!st.ok() || base.txn.mask != 0 || base.txn.ssm_snap != 0 || base.txn.conv_snap != 0) {
            ok = false;
            why = "clear 未清掉活动分支/快照";
        }
    }
    if (ok) {
        st = engine::fork_qwen4exp_session(fx.pool, plan, base, clone);
        if (!st.ok()) {
            ok = false;
            why = "clear 后 fork 失败: " + st.message;
        }
    }
    // 9) release 带活动分支的会话（不崩溃、快照释放）
    if (ok) {
        Qwen4expSession tmp;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 32, tmp).ok()) {
            ok = false;
            why = "open tmp 失败";
        } else {
            makeOriginState(tmp, plan, 3, 2);
            st = engine::branch_qwen4exp_session(fx.pool, plan, tmp, kAll);
            if (!st.ok()) {
                ok = false;
                why = "tmp branch 失败: " + st.message;
            }
            engine::release_qwen4exp_session(fx.pool, &tmp);
            if (tmp.txn.mask != 0 || tmp.txn.ssm_snap != 0) {
                ok = false;
                why = "release 未清掉活动分支/快照";
            }
        }
    }
    info = ok ? "默认0=no-op 拒收=7(branch 未知位/未open/重复+accept未分支+discard未分支+fork双向+commit双向)"
                " clear/release 清分支 branch零副作用"
              : "";
    report(name, ok, why, info);
    engine::release_qwen4exp_session(fx.pool, &pre);
    engine::release_qwen4exp_session(fx.pool, &other);
    engine::release_qwen4exp_session(fx.pool, &clone);
    engine::release_qwen4exp_session(fx.pool, &base);
}

// ---------------------------------------------------------------------------
// A2. 五种状态各自单卡：branch → 模拟推进 k=3 → accept / discard
// ---------------------------------------------------------------------------

void testOfflineEachState(Fx& fx, const Qwen4expPlan& plan) {
    struct Card {
        const char* name;
        std::uint32_t bit;
    };
    const Card cards[5] = {
        {"txn_offline_state_kv", kKv},           {"txn_offline_state_ssm", kSsm},
        {"txn_offline_state_conv", kConv},       {"txn_offline_state_indexer", kIdx},
        {"txn_offline_state_sample", kSample},
    };
    const std::int32_t draft[3] = {201, 202, 203};
    for (const Card& card : cards) {
        bool ok = true;
        std::string why;
        std::string info;
        Qwen4expSession origin, direct, acceptS, discardS;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 32, origin).ok() ||
            !engine::open_qwen4exp_session(fx.pool, plan, 32, direct).ok() ||
            !engine::open_qwen4exp_session(fx.pool, plan, 32, acceptS).ok() ||
            !engine::open_qwen4exp_session(fx.pool, plan, 32, discardS).ok()) {
            report(card.name, false, "open 会话失败");
            continue;
        }
        makeOriginState(origin, plan, 4, 11);
        if (!forkSession(fx, plan, origin, direct, &why) ||
            !forkSession(fx, plan, origin, acceptS, &why) ||
            !forkSession(fx, plan, origin, discardS, &why)) {
            ok = false;
        }
        // 直接推进参考（不分支）
        if (ok && !simulateAdvance(direct, plan, draft, 3)) {
            ok = false;
            why = "simulateAdvance(direct) 失败";
        }
        // accept 路径：branch(单类型) → 推进 3 → accept
        if (ok) {
            HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, acceptS, card.bit);
            if (!st.ok()) {
                ok = false;
                why = "branch 失败: " + st.message;
            } else if (acceptS.txn.mask != card.bit) {
                ok = false;
                why = "branch 后活动位不符";
            }
        }
        if (ok) {
            std::string bwhy;
            if (!allBuffersEqual(acceptS, origin, &bwhy)) {
                ok = false;
                why = "branch 有副作用: " + bwhy;
            }
        }
        if (ok && !simulateAdvance(acceptS, plan, draft, 3)) {
            ok = false;
            why = "simulateAdvance(acceptS) 失败";
        }
        if (ok) {
            HybridStatus st = engine::accept_qwen4exp_session(fx.pool, plan, acceptS, card.bit);
            if (!st.ok()) {
                ok = false;
                why = "accept 失败: " + st.message;
            } else if (acceptS.txn.mask != 0) {
                ok = false;
                why = "accept 后活动位未清";
            }
        }
        bool matched = false;
        if (ok) {
            const std::string m = compareState(card.bit, acceptS, direct, plan, &matched);
            if (!matched) {
                ok = false;
                why = "accept 后状态与直接推进不逐位一致: " + m;
            }
        }
        // discard 路径：branch(单类型) → 推进 3 → discard
        if (ok) {
            HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, discardS, card.bit);
            if (!st.ok()) {
                ok = false;
                why = "branch(discard 路径) 失败: " + st.message;
            }
        }
        if (ok && !simulateAdvance(discardS, plan, draft, 3)) {
            ok = false;
            why = "simulateAdvance(discardS) 失败";
        }
        if (ok) {
            HybridStatus st = engine::discard_qwen4exp_session(fx.pool, plan, discardS, card.bit);
            if (!st.ok()) {
                ok = false;
                why = "discard 失败: " + st.message;
            } else if (discardS.txn.mask != 0) {
                ok = false;
                why = "discard 后活动位未清";
            }
        }
        if (ok) {
            matched = false;
            const std::string m = compareState(card.bit, discardS, origin, plan, &matched);
            if (!matched) {
                ok = false;
                why = "discard 后状态与从未分支不逐位一致: " + m;
            }
        }
        info = ok ? "branch 零副作用; accept==直接推进(逐位); discard==从未分支(逐位)" : "";
        report(card.name, ok, why, info);
        engine::release_qwen4exp_session(fx.pool, &discardS);
        engine::release_qwen4exp_session(fx.pool, &acceptS);
        engine::release_qwen4exp_session(fx.pool, &direct);
        engine::release_qwen4exp_session(fx.pool, &origin);
    }
}

// ---------------------------------------------------------------------------
// A3. 接受 0 至全部：全部 32 种混合掩码
// ---------------------------------------------------------------------------

void testOfflineMixed(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "txn_offline_mixed_32";
    const std::int32_t draft[3] = {301, 302, 303};
    Qwen4expSession origin, direct;
    bool ok = true;
    std::string why;
    if (!engine::open_qwen4exp_session(fx.pool, plan, 32, origin).ok() ||
        !engine::open_qwen4exp_session(fx.pool, plan, 32, direct).ok()) {
        report(name, false, "open 会话失败");
        return;
    }
    makeOriginState(origin, plan, 4, 21);
    if (!forkSession(fx, plan, origin, direct, &why) ||
        !simulateAdvance(direct, plan, draft, 3)) {
        ok = false;
    }
    int combos = 0;
    int orderReversed = 0;
    for (std::uint32_t mask = 0; mask <= kAll && ok; ++mask) {
        Qwen4expSession s;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 32, s).ok()) {
            ok = false;
            why = "open s 失败";
            break;
        }
        if (!forkSession(fx, plan, origin, s, &why)) {
            ok = false;
            engine::release_qwen4exp_session(fx.pool, &s);
            break;
        }
        HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, s, kAll);
        if (!st.ok() || s.txn.mask != kAll) {
            ok = false;
            why = "branch(All) 失败: " + st.message;
        }
        if (ok) {
            std::string bwhy;
            if (!allBuffersEqual(s, origin, &bwhy)) {
                ok = false;
                why = "branch(All) 有副作用: " + bwhy;
            }
        }
        if (ok && !simulateAdvance(s, plan, draft, 3)) {
            ok = false;
            why = "simulateAdvance 失败";
        }
        if (ok) {
            // 前 16 种掩码 accept→discard；后 16 种 discard→accept（两种调用序）
            const bool reverseOrder = mask >= 16;
            const std::uint32_t discardMask = kAll & ~mask;
            st = reverseOrder
                     ? engine::discard_qwen4exp_session(fx.pool, plan, s, discardMask)
                     : engine::accept_qwen4exp_session(fx.pool, plan, s, mask);
            if (!st.ok()) {
                ok = false;
                why = "第一阶段 accept/discard(mask=" + std::to_string(mask) + ") 失败: " +
                      st.message;
            } else {
                st = reverseOrder
                         ? engine::accept_qwen4exp_session(fx.pool, plan, s, mask)
                         : engine::discard_qwen4exp_session(fx.pool, plan, s, discardMask);
                if (!st.ok()) {
                    ok = false;
                    why = "第二阶段 accept/discard(mask=" + std::to_string(mask) +
                          ") 失败: " + st.message;
                } else {
                    if (reverseOrder) ++orderReversed;
                }
            }
        }
        if (ok) {
            if (s.txn.mask != 0) {
                ok = false;
                why = "混合 accept/discard 后活动位未清 mask=" + std::to_string(mask);
            }
            for (std::uint32_t bit = 1; bit <= kSample && ok; bit <<= 1) {
                const bool accepted = (mask & bit) != 0;
                const Qwen4expSession& ref = accepted ? direct : origin;
                bool matched = false;
                const std::string m = compareState(bit, s, ref, plan, &matched);
                if (!matched) {
                    ok = false;
                    why = "mask=" + std::to_string(mask) + " 状态位=" + std::to_string(bit) +
                          (accepted ? "（接受）" : "（丢弃）") + " 不一致: " + m;
                }
            }
        }
        ++combos;
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    report(name, ok, why,
           ok ? ("combos=" + std::to_string(combos) + " (0..31；accept→discard 16 + "
                 "discard→accept " + std::to_string(orderReversed) + "); "
                 "接受位==直接推进(逐位) 丢弃位==从未分支(逐位)") : "");
    engine::release_qwen4exp_session(fx.pool, &direct);
    engine::release_qwen4exp_session(fx.pool, &origin);
}

// ---------------------------------------------------------------------------
// A4. 各状态独立在不同位置分支 + 混合接受/丢弃
// ---------------------------------------------------------------------------

void testOfflineIndependentBranchPositions(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "txn_offline_independent_branch_positions";
    Qwen4expSession origin, ref5, ref6, ref7, s;
    bool ok = true;
    std::string why;
    if (!engine::open_qwen4exp_session(fx.pool, plan, 32, origin).ok() ||
        !engine::open_qwen4exp_session(fx.pool, plan, 32, ref5).ok() ||
        !engine::open_qwen4exp_session(fx.pool, plan, 32, ref6).ok() ||
        !engine::open_qwen4exp_session(fx.pool, plan, 32, ref7).ok() ||
        !engine::open_qwen4exp_session(fx.pool, plan, 32, s).ok()) {
        report(name, false, "open 会话失败");
        return;
    }
    makeOriginState(origin, plan, 4, 31);
    const std::int32_t t1[1] = {401};
    const std::int32_t t2[1] = {402};
    const std::int32_t t3[1] = {403};
    if (!forkSession(fx, plan, origin, ref5, &why) ||
        !forkSession(fx, plan, origin, ref6, &why) ||
        !forkSession(fx, plan, origin, ref7, &why) ||
        !forkSession(fx, plan, origin, s, &why)) {
        ok = false;
    }
    if (ok) {
        if (!simulateAdvance(ref5, plan, t1, 1) || !simulateAdvance(ref6, plan, t1, 1) ||
            !simulateAdvance(ref6, plan, t2, 1) || !simulateAdvance(ref7, plan, t1, 1) ||
            !simulateAdvance(ref7, plan, t2, 1) || !simulateAdvance(ref7, plan, t3, 1)) {
            ok = false;
            why = "reference 推进失败";
        }
    }
    // S：pos=4 branch Kv → 推进 t1（pos=5）→ branch Ssm（pos=5）→ 推进 t2（pos=6）
    //    → branch Indexer（pos=6）→ 推进 t3（pos=7）
    //    → accept Ssm / discard Kv / discard Indexer；Conv 与 Sample 未分支。
    if (ok) {
        HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, s, kKv);
        if (!st.ok() || !simulateAdvance(s, plan, t1, 1)) {
            ok = false;
            why = "branch(Kv@4)+推进失败: " + st.message;
        }
    }
    if (ok) {
        HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, s, kSsm);
        if (!st.ok() || !simulateAdvance(s, plan, t2, 1)) {
            ok = false;
            why = "branch(Ssm@5)+推进失败: " + st.message;
        }
    }
    if (ok) {
        HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, s, kIdx);
        if (!st.ok() || !simulateAdvance(s, plan, t3, 1)) {
            ok = false;
            why = "branch(Indexer@6)+推进失败: " + st.message;
        }
    }
    if (ok) {
        HybridStatus st = engine::accept_qwen4exp_session(fx.pool, plan, s, kSsm);
        if (!st.ok()) {
            ok = false;
            why = "accept(Ssm) 失败: " + st.message;
        } else {
            st = engine::discard_qwen4exp_session(fx.pool, plan, s, kKv | kIdx);
            if (!st.ok()) {
                ok = false;
                why = "discard(Kv|Indexer) 失败: " + st.message;
            } else if (s.txn.mask != 0) {
                ok = false;
                why = "收尾后活动位未清";
            }
        }
    }
    if (ok) {
        bool matched = false;
        // Kv 在 pos=4 分支、pos=7 丢弃 → 回到原点（行 [4,7) 清零）
        std::string m = compareState(kKv, s, origin, plan, &matched);
        if (!matched) {
            ok = false;
            why = "Kv(discard@4) 不一致: " + m;
        }
        // Indexer 在 pos=6 分支、pos=7 丢弃 → 等于 pos=6 参考（行 [6,7) 清零）
        if (ok) {
            m = compareState(kIdx, s, ref6, plan, &matched);
            if (!matched) {
                ok = false;
                why = "Indexer(discard@6) 不一致: " + m;
            }
        }
        // Ssm 在 pos=5 分支、pos=7 接受 → 等于 pos=7 参考
        if (ok) {
            m = compareState(kSsm, s, ref7, plan, &matched);
            if (!matched) {
                ok = false;
                why = "Ssm(accept@5) 不一致: " + m;
            }
        }
        // Conv 未分支 → 随推进到 pos=7（等于 ref7）
        if (ok) {
            m = compareState(kConv, s, ref7, plan, &matched);
            if (!matched) {
                ok = false;
                why = "Conv(未分支) 不一致: " + m;
            }
        }
        // Sample 未分支 → position=7、tokens_seen 到 7（等于 ref7）
        if (ok) {
            m = compareState(kSample, s, ref7, plan, &matched);
            if (!matched) {
                ok = false;
                why = "Sample(未分支) 不一致: " + m;
            }
        }
    }
    report(name, ok, why,
           ok ? "Kv branch@4 discard==origin; Indexer branch@6 discard==pos6; "
                "Ssm branch@5 accept==pos7; Conv/Sample 未分支==pos7"
              : "");
    engine::release_qwen4exp_session(fx.pool, &s);
    engine::release_qwen4exp_session(fx.pool, &ref7);
    engine::release_qwen4exp_session(fx.pool, &ref6);
    engine::release_qwen4exp_session(fx.pool, &ref5);
    engine::release_qwen4exp_session(fx.pool, &origin);
}

// ---------------------------------------------------------------------------
// A5. 内存代价（max_ctx=4096 口径）
// ---------------------------------------------------------------------------

void testOfflineMemoryCost(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "txn_offline_memory_cost";
    Qwen4expSession s;
    HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
    if (!st.ok()) {
        report(name, false, "open(max_ctx=4096): " + st.message);
        return;
    }
    makeOriginState(s, plan, 4, 41);
    bool ok = true;
    std::string why;
    std::vector<LayerView> views;
    if (!collectViews(s, plan, views)) {
        ok = false;
        why = "views 解析失败";
    }
    std::uint64_t kvTotal = 0, idxTotal = 0, stateTotal = 0, convTotal = 0, histTotal = 0;
    int nAttn = 0, nSsm = 0, nPle = 0;
    if (ok) {
        for (int il = 0; il < plan.layer_count(); ++il) {
            const LayerView& v = views[static_cast<std::size_t>(il)];
            kvTotal += v.kvBytes;
            idxTotal += v.idxBytes;
            stateTotal += v.stateBytes;
            convTotal += v.convBytes;
            histTotal += v.histBytes;
            if (v.kvBytes != 0) ++nAttn;
            if (v.convBytes != 0) ++nSsm;
            if (v.histBytes != 0) ++nPle;
        }
    }
    // 分支前快照为 0
    if (ok && (s.txn.ssm_snap_bytes != 0 || s.txn.conv_snap_bytes != 0 || s.txn.mask != 0)) {
        ok = false;
        why = "open 后不应有分支快照";
    }
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, plan, s, kAll);
        if (!st.ok()) {
            ok = false;
            why = "branch(All): " + st.message;
        }
    }
    if (ok) {
        if (s.txn.ssm_snap_bytes != stateTotal) {
            ok = false;
            why = "SSM 快照字节 " + std::to_string(s.txn.ssm_snap_bytes) + " != 状态总量 " +
                  std::to_string(stateTotal);
        }
        if (s.txn.conv_snap_bytes != convTotal + histTotal) {
            ok = false;
            why = "conv 快照字节 " + std::to_string(s.txn.conv_snap_bytes) + " != conv+hist 总量 " +
                  std::to_string(convTotal + histTotal);
        }
    }
    const std::uint64_t snapTotal = s.txn.ssm_snap_bytes + s.txn.conv_snap_bytes;
    char info[700];
    std::snprintf(info, sizeof(info),
                  "max_ctx=4096: layers=%d (ATTN=%d, SSM/PLE=%d, PLE=%d); "
                  "状态总量 KV=%llu B (%.1f MiB) indexer=%llu B (%.1f MiB) "
                  "SSM state=%llu B (%.1f MiB) conv+hist=%llu B (%.1f MiB); "
                  "分支快照增量 KV=0 indexer=0 sample=0 SSM=%llu B (%.1f MiB) "
                  "conv=%llu B (%.1f MiB) 合计=%llu B (%.1f MiB) "
                  "= 单次 branch(All) 峰值增量",
                  plan.layer_count(), nAttn, nSsm, nPle,
                  static_cast<unsigned long long>(kvTotal),
                  static_cast<double>(kvTotal) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(idxTotal),
                  static_cast<double>(idxTotal) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(stateTotal),
                  static_cast<double>(stateTotal) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(convTotal + histTotal),
                  static_cast<double>(convTotal + histTotal) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(s.txn.ssm_snap_bytes),
                  static_cast<double>(s.txn.ssm_snap_bytes) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(s.txn.conv_snap_bytes),
                  static_cast<double>(s.txn.conv_snap_bytes) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(snapTotal),
                  static_cast<double>(snapTotal) / (1024.0 * 1024.0));
    report(name, ok, why, ok ? info : "");
    engine::release_qwen4exp_session(fx.pool, &s);
}

// ---------------------------------------------------------------------------
// A6. 找茬 B1 对抗：discard 后再次 branch/推进（奇偶步）、discard→fork→推进
// ---------------------------------------------------------------------------
// 背景（找茬 I01-findings B1）：discard 只恢复活跃缓冲 + cur，非活跃 ping-pong
// 缓冲留着推进后的值。本用例用合法调用序（branch→推进 k1（奇/偶）→discard→
// 再 branch→推进→与「无第一次分支直接推进同样净步数」逐位比；以及 discard→
// fork→branch→推进）验证 cur 与缓冲是否脱钩。
void testOfflineRepushAfterDiscard(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "txn_offline_repush_after_discard";
    const std::uint32_t bits[2] = {kSsm, kConv};
    const char* bitNames[2] = {"Ssm", "Conv"};
    const std::int32_t adv1[1] = {501};
    const std::int32_t adv2[1] = {502};
    const std::int32_t fill[4] = {601, 602, 603, 604};
    Qwen4expSession origin, ref1, ref2;
    bool ok = true;
    std::string why;
    if (!engine::open_qwen4exp_session(fx.pool, plan, 32, origin).ok() ||
        !engine::open_qwen4exp_session(fx.pool, plan, 32, ref1).ok() ||
        !engine::open_qwen4exp_session(fx.pool, plan, 32, ref2).ok()) {
        report(name, false, "open 会话失败");
        return;
    }
    makeOriginState(origin, plan, 4, 51);
    if (!forkSession(fx, plan, origin, ref1, &why) ||
        !forkSession(fx, plan, origin, ref2, &why) ||
        !simulateAdvance(ref1, plan, adv1, 1) || !simulateAdvance(ref2, plan, adv1, 1) ||
        !simulateAdvance(ref2, plan, adv2, 1)) {
        ok = false;
        why = "reference 准备失败: " + why;
    }
    int cases = 0;
    for (int bi = 0; bi < 2 && ok; ++bi) {
        for (int k1 = 1; k1 <= 4 && ok; ++k1) {
            // 路径 A：branch → 推进 k1（1..4 覆盖奇偶）→ discard → 再 branch →
            // 推进 1（对拍直接推进 1）→ 再推进 1（对拍直接推进 2）
            Qwen4expSession s;
            if (!engine::open_qwen4exp_session(fx.pool, plan, 32, s).ok() ||
                !forkSession(fx, plan, origin, s, &why)) {
                ok = false;
                why = "open/fork s 失败: " + why;
                break;
            }
            const std::uint32_t bm = bits[bi] | kSample;  // 同时回退采样位置，保持「一致组合」
            HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, s, bm);
            if (ok && (!st.ok() || !simulateAdvance(s, plan, fill, static_cast<std::uint32_t>(k1)) ||
                       !(st = engine::discard_qwen4exp_session(fx.pool, plan, s, bm)).ok())) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " branch/推进/discard 失败: " + st.message;
                break;
            }
            bool matched = false;
            std::string m = compareState(bits[bi], s, origin, plan, &matched);
            if (!matched) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " discard 后活跃状态 != 原点: " + m;
                break;
            }
            st = engine::branch_qwen4exp_session(fx.pool, plan, s, bm);
            if (!st.ok() || !simulateAdvance(s, plan, adv1, 1)) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " 再 branch+推进失败: " + st.message;
                break;
            }
            matched = false;
            m = compareState(bits[bi], s, ref1, plan, &matched);
            if (!matched) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " 再 branch 后推进 1 步 != 无第一次分支直接推进 1 步: " + m;
                break;
            }
            if (!simulateAdvance(s, plan, adv2, 1)) {
                ok = false;
                why = "simulateAdvance(adv2) 失败";
                break;
            }
            matched = false;
            m = compareState(bits[bi], s, ref2, plan, &matched);
            if (!matched) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " 再 branch 后推进 2 步 != 无第一次分支直接推进 2 步: " + m;
                break;
            }
            engine::release_qwen4exp_session(fx.pool, &s);

            // 路径 B：branch → 推进 k1 → discard → fork（拷贝 cur 指向的缓冲）→
            // 再 branch → 推进 1（对拍直接推进 1）
            Qwen4expSession t, t2;
            if (!engine::open_qwen4exp_session(fx.pool, plan, 32, t).ok() ||
                !engine::open_qwen4exp_session(fx.pool, plan, 32, t2).ok() ||
                !forkSession(fx, plan, origin, t, &why)) {
                ok = false;
                why = "open/fork t 失败: " + why;
                engine::release_qwen4exp_session(fx.pool, &t2);
                engine::release_qwen4exp_session(fx.pool, &t);
                break;
            }
            const std::uint32_t bmT = bits[bi] | kSample;
            st = engine::branch_qwen4exp_session(fx.pool, plan, t, bmT);
            if (!st.ok() || !simulateAdvance(t, plan, fill, static_cast<std::uint32_t>(k1)) ||
                !(st = engine::discard_qwen4exp_session(fx.pool, plan, t, bmT)).ok()) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " 路径B branch/推进/discard 失败: " + st.message;
                engine::release_qwen4exp_session(fx.pool, &t2);
                engine::release_qwen4exp_session(fx.pool, &t);
                break;
            }
            if (!forkSession(fx, plan, t, t2, &why)) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " 路径B discard 后 fork 失败: " + why;
                engine::release_qwen4exp_session(fx.pool, &t2);
                engine::release_qwen4exp_session(fx.pool, &t);
                break;
            }
            st = engine::branch_qwen4exp_session(fx.pool, plan, t2, bmT);
            if (!st.ok() || !simulateAdvance(t2, plan, adv1, 1)) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " 路径B 再 branch+推进失败: " + st.message;
            } else {
                matched = false;
                m = compareState(bits[bi], t2, ref1, plan, &matched);
                if (!matched) {
                    ok = false;
                    why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                          " 路径B discard→fork→branch→推进 1 步 != 直接推进 1 步: " + m;
                }
            }
            engine::release_qwen4exp_session(fx.pool, &t2);
            engine::release_qwen4exp_session(fx.pool, &t);
            ++cases;
        }
    }
    report(name, ok, why,
           ok ? ("cases=" + std::to_string(cases) +
                 "（Ssm/Conv × k1=1..4 奇偶；路径A discard→再branch→推进1/2；"
                 "路径B discard→fork→branch→推进1）与无第一次分支直接推进逐位一致")
              : "");
    engine::release_qwen4exp_session(fx.pool, &ref2);
    engine::release_qwen4exp_session(fx.pool, &ref1);
    engine::release_qwen4exp_session(fx.pool, &origin);
}

// ---------------------------------------------------------------------------
// A7. 找茬 B1 不变量：discard 后两块 ping-pong 缓冲都等于分支时刻活跃缓冲
// ---------------------------------------------------------------------------
// 不变式（修复后）：discard 后两块 ping-pong 缓冲均等于分支时刻活跃缓冲；
// cur = 分支时刻活跃。修复前只恢复活跃缓冲（非活跃缓冲残留推进后的值）→ 本用例 RED。
void testOfflineDiscardRestoresBothBuffers(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "txn_offline_discard_both_pingpong_buffers";
    const std::uint32_t bits[3] = {kSsm, kConv, kAll};
    const char* bitNames[3] = {"Ssm", "Conv", "All"};
    const std::int32_t fill[4] = {801, 802, 803, 804};
    Qwen4expSession origin;
    bool ok = true;
    std::string why;
    if (!engine::open_qwen4exp_session(fx.pool, plan, 32, origin).ok()) {
        report(name, false, "open 会话失败");
        return;
    }
    makeOriginState(origin, plan, 4, 61);
    int cases = 0;
    for (int bi = 0; bi < 3 && ok; ++bi) {
        for (int k1 = 1; k1 <= 3 && ok; ++k1) {
            Qwen4expSession s;
            if (!engine::open_qwen4exp_session(fx.pool, plan, 32, s).ok() ||
                !forkSession(fx, plan, origin, s, &why)) {
                ok = false;
                why = "open/fork s 失败: " + why;
                break;
            }
            HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, s, bits[bi]);
            if (!st.ok() || !simulateAdvance(s, plan, fill, static_cast<std::uint32_t>(k1)) ||
                !(st = engine::discard_qwen4exp_session(fx.pool, plan, s, bits[bi])).ok()) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " branch/推进/discard 失败: " + st.message;
                engine::release_qwen4exp_session(fx.pool, &s);
                break;
            }
            if (s.txn.mask != 0) {
                ok = false;
                why = "discard 后活动位未清";
                engine::release_qwen4exp_session(fx.pool, &s);
                break;
            }
            std::vector<LayerView> vs, vo;
            if (!collectViews(s, plan, vs) || !collectViews(origin, plan, vo)) {
                ok = false;
                why = "views 解析失败";
            } else if ((bits[bi] & kSsm) && s.ssm_state_cur != origin.ssm_state_cur) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " discard 后 ssm_state_cur 未恢复";
            } else if ((bits[bi] & kConv) &&
                       (s.ssm_conv_cur != origin.ssm_conv_cur ||
                        s.ple_hist_cur != origin.ple_hist_cur)) {
                ok = false;
                why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                      " discard 后 conv/ple cur 未恢复";
            } else {
                for (int il = 0; il < plan.layer_count() && ok; ++il) {
                    const std::size_t li = static_cast<std::size_t>(il);
                    const LayerView& a = vs[li];
                    const LayerView& b = vo[li];
                    if ((bits[bi] & kSsm) && a.stateBytes != 0) {
                        // 分支时刻活跃缓冲 = origin 的 cur 指向缓冲；两块都应等于它
                        const void* live = origin.ssm_state_cur[li] ? b.stateB : b.stateA;
                        if (std::memcmp(a.stateA, live,
                                        static_cast<std::size_t>(a.stateBytes)) != 0 ||
                            std::memcmp(a.stateB, live,
                                        static_cast<std::size_t>(a.stateBytes)) != 0) {
                            ok = false;
                            why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                                  " 层 " + std::to_string(il) +
                                  " discard 后两块 ping-pong 状态缓冲未同时等于分支时刻活跃缓冲";
                        }
                    }
                    if (ok && (bits[bi] & kConv) && a.convBytes != 0) {
                        const void* live =
                            origin.ssm_conv_cur[li] ? b.convB : b.convA;
                        if (std::memcmp(a.convA, live,
                                        static_cast<std::size_t>(a.convBytes)) != 0 ||
                            std::memcmp(a.convB, live,
                                        static_cast<std::size_t>(a.convBytes)) != 0) {
                            ok = false;
                            why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                                  " 层 " + std::to_string(il) +
                                  " discard 后两块 conv ping-pong 缓冲未同时等于分支时刻活跃缓冲";
                        }
                    }
                    if (ok && (bits[bi] & kConv) && a.histBytes != 0) {
                        const void* live =
                            origin.ple_hist_cur[li] ? b.histB : b.histA;
                        if (std::memcmp(a.histA, live,
                                        static_cast<std::size_t>(a.histBytes)) != 0 ||
                            std::memcmp(a.histB, live,
                                        static_cast<std::size_t>(a.histBytes)) != 0) {
                            ok = false;
                            why = std::string(bitNames[bi]) + " k1=" + std::to_string(k1) +
                                  " 层 " + std::to_string(il) +
                                  " discard 后两块 PLE 历史 ping-pong 缓冲未同时等于分支时刻活跃缓冲";
                        }
                    }
                }
                if (ok && bits[bi] == kAll) {
                    bool matched = false;
                    const std::string m =
                        compareState(kKv | kIdx | kSample, s, origin, plan, &matched);
                    if (!matched) {
                        ok = false;
                        why = "All k1=" + std::to_string(k1) +
                              " discard 后 KV/indexer/sample 未逐位等于分支前: " + m;
                    }
                }
            }
            ++cases;
            engine::release_qwen4exp_session(fx.pool, &s);
        }
    }
    report(name, ok, why,
           ok ? ("cases=" + std::to_string(cases) +
                 "（Ssm/Conv/All × k1=1..3）discard 后两块 ping-pong 缓冲均等于分支时刻活跃缓冲、"
                 "cur=分支时刻活跃；All 同时 KV/indexer/sample 逐位 == 分支前")
              : "");
    engine::release_qwen4exp_session(fx.pool, &origin);
}

// ---------------------------------------------------------------------------
// A8. 找茬 N3：accept 后同类型再 branch 从新 position 起算
// ---------------------------------------------------------------------------

void testOfflineRebranchAfterAccept(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "txn_offline_rebranch_after_accept";
    const std::uint32_t bits[5] = {kKv, kSsm, kConv, kIdx, kSample};
    const char* bitNames[5] = {"Kv", "Ssm", "Conv", "Indexer", "Sample"};
    const std::int32_t a1[1] = {701};
    const std::int32_t a2[1] = {702};
    const std::int32_t a3[1] = {703};
    const std::int32_t a4[1] = {704};
    Qwen4expSession origin, ref6;
    bool ok = true;
    std::string why;
    if (!engine::open_qwen4exp_session(fx.pool, plan, 32, origin).ok() ||
        !engine::open_qwen4exp_session(fx.pool, plan, 32, ref6).ok()) {
        report(name, false, "open 会话失败");
        return;
    }
    makeOriginState(origin, plan, 4, 71);
    if (!forkSession(fx, plan, origin, ref6, &why) || !simulateAdvance(ref6, plan, a1, 1) ||
        !simulateAdvance(ref6, plan, a2, 1)) {
        ok = false;
        why = "ref6 准备失败: " + why;
    }
    for (int bi = 0; bi < 5 && ok; ++bi) {
        Qwen4expSession s;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 32, s).ok() ||
            !forkSession(fx, plan, origin, s, &why)) {
            ok = false;
            why = "open/fork s 失败: " + why;
            break;
        }
        HybridStatus st = engine::branch_qwen4exp_session(fx.pool, plan, s, bits[bi]);
        if (!st.ok() || !simulateAdvance(s, plan, a1, 1) || !simulateAdvance(s, plan, a2, 1) ||
            !(st = engine::accept_qwen4exp_session(fx.pool, plan, s, bits[bi])).ok()) {
            ok = false;
            why = std::string(bitNames[bi]) + " 第一轮 branch/推进/accept 失败: " + st.message;
            engine::release_qwen4exp_session(fx.pool, &s);
            break;
        }
        // accept 后同类型再 branch：应从新 position=6 起算
        st = engine::branch_qwen4exp_session(fx.pool, plan, s, bits[bi]);
        if (!st.ok()) {
            ok = false;
            why = std::string(bitNames[bi]) + " accept 后同类型再 branch 失败: " + st.message;
            engine::release_qwen4exp_session(fx.pool, &s);
            break;
        }
        if (!simulateAdvance(s, plan, a3, 1) || !simulateAdvance(s, plan, a4, 1) ||
            !(st = engine::discard_qwen4exp_session(fx.pool, plan, s, bits[bi])).ok()) {
            ok = false;
            why = std::string(bitNames[bi]) + " 第二轮推进/discard 失败: " + st.message;
            engine::release_qwen4exp_session(fx.pool, &s);
            break;
        }
        bool matched = false;
        const std::string m = compareState(bits[bi], s, ref6, plan, &matched);
        if (!matched) {
            ok = false;
            why = std::string(bitNames[bi]) + " accept→再branch→推进→discard != 新分支点(位置6): " + m;
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    report(name, ok, why,
           ok ? "五状态各自 branch@4→推进2→accept→再 branch@6→推进2→discard == 位置6 参考"
              : "");
    engine::release_qwen4exp_session(fx.pool, &ref6);
    engine::release_qwen4exp_session(fx.pool, &origin);
}

// ---------------------------------------------------------------------------
// 离线入口
// ---------------------------------------------------------------------------

void testOffline(const std::string& specPath) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        const char* names[] = {"txn_offline_api_contract", "txn_offline_state_kv",
                               "txn_offline_state_ssm",     "txn_offline_state_conv",
                               "txn_offline_state_indexer", "txn_offline_state_sample",
                               "txn_offline_mixed_32",      "txn_offline_independent_branch_positions",
                               "txn_offline_memory_cost",   "txn_offline_repush_after_discard",
                               "txn_offline_discard_both_pingpong_buffers",
                               "txn_offline_rebranch_after_accept"};
        for (const char* n : names) skip(n, "spec.json 不存在: " + specPath);
        return;
    }
    Fx fx;
    if (!fx.device.available()) {
        const char* names[] = {"txn_offline_api_contract", "txn_offline_state_kv",
                               "txn_offline_state_ssm",     "txn_offline_state_conv",
                               "txn_offline_state_indexer", "txn_offline_state_sample",
                               "txn_offline_mixed_32",      "txn_offline_independent_branch_positions",
                               "txn_offline_memory_cost",   "txn_offline_repush_after_discard",
                               "txn_offline_discard_both_pingpong_buffers",
                               "txn_offline_rebranch_after_accept"};
        for (const char* n : names) skip(n, "设备不可用");
        return;
    }
    Qwen4expPlan plan;
    Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        report("txn_offline_api_contract", false,
               "spec 加载失败: " + std::string(engine::to_string(pst.code)) + " " + pst.message);
        return;
    }
    testOfflineApiContract(fx, plan);
    testOfflineEachState(fx, plan);
    testOfflineMixed(fx, plan);
    testOfflineIndependentBranchPositions(fx, plan);
    testOfflineMemoryCost(fx, plan);
    testOfflineRepushAfterDiscard(fx, plan);
    testOfflineDiscardRestoresBothBuffers(fx, plan);
    testOfflineRebranchAfterAccept(fx, plan);
}

// ---------------------------------------------------------------------------
// B. 真实主模型小用例
// ---------------------------------------------------------------------------

struct Buf {
    rt::BufferId id = 0;
    void* ptr = nullptr;
    std::uint64_t bytes = 0;
};

struct TBufs {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;
    explicit TBufs(rt::BufferPool& p) : pool(&p) {}
    bool allocFloats(std::uint64_t n, Buf& out, std::string& err) {
        if (out.bytes >= n * sizeof(float)) return true;
        rt::BufferDesc desc;
        desc.bytes = n * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::Bytes outBytes = 0;
        void* ptr = nullptr;
        const rt::Status st = pool->allocate(desc, out.id, ptr, outBytes, "i01.selftest");
        if (st.code != rt::Status::Code::Ok) {
            err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
            return false;
        }
        out.ptr = ptr;
        out.bytes = n * sizeof(float);
        ids.push_back(out.id);
        return true;
    }
    ~TBufs() {
        for (rt::BufferId id : ids) {
            if (id != 0) pool->release(id, "i01.selftest");
        }
    }
};

std::int32_t argmaxRow(const float* row, std::size_t n) {
    std::int32_t best = 0;
    float bestV = row[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (row[i] > bestV) {
            bestV = row[i];
            best = static_cast<std::int32_t>(i);
        }
    }
    return best;
}

bool bitsEqual(const float* a, const float* b, std::size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

void testReal(const std::string& specPath, const std::string& modelDir) {
    const char* realNames[5] = {"real_txn_branch_accept_equals_direct",
                                "real_txn_discard_equals_origin", "real_txn_mixed_accept_13",
                                "real_txn_consistent_partial_accept",
                                "real_txn_continue_generate"};
    std::string why;
    std::error_code ec;
    if (!std::filesystem::is_directory(modelDir, ec) || ec) {
        for (const char* n : realNames) skip(n, "模型目录不存在: " + modelDir);
        return;
    }
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        for (const char* n : realNames) skip(n, "spec.json 不存在: " + specPath);
        return;
    }
    Fx fx;
    if (!fx.device.available()) {
        for (const char* n : realNames) skip(n, "设备不可用");
        return;
    }
    Qwen4expPlan plan;
    Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        for (const char* n : realNames)
            report(n, false, "spec 加载失败: " + std::string(engine::to_string(pst.code)) + " " +
                                 pst.message);
        return;
    }
    const std::size_t vocab = static_cast<std::size_t>(plan.hparams().n_vocab);
    engine::Qwen4expWeights weights;
    HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, modelDir, weights);
    if (!st.ok()) {
        for (const char* n : realNames) report(n, false, "权重加载失败: " + st.message);
        return;
    }

    auto openSession = [&](Qwen4expSession& s) -> bool {
        return engine::open_qwen4exp_session(fx.pool, plan, 4096, s).ok();
    };
    auto appendOne = [&](Qwen4expSession& s, std::int32_t tok, TBufs& tb, Buf& lb,
                         std::vector<float>& row, std::string& err) -> bool {
        if (!tb.allocFloats(vocab, lb, err)) return false;
        const HybridStatus r = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, plan, weights, s, &tok, 1, lb.id);
        if (!r.ok()) {
            err = "append(tok=" + std::to_string(tok) + "): " + r.message;
            return false;
        }
        row.assign(static_cast<const float*>(lb.ptr),
                   static_cast<const float*>(lb.ptr) + vocab);
        return true;
    };

    bool okAccept = true, okDiscard = true, okMixed = true, okContinue = true;
    std::string whyAccept, whyDiscard, whyMixed, whyContinue;
    std::uint64_t snapSsm = 0, snapConv = 0;
    std::string info;

    Qwen4expSession s0, direct, bAcc, rDis;
    const bool opened = openSession(s0) && openSession(direct) && openSession(bAcc) &&
                        openSession(rDis);
    if (!opened) {
        for (const char* n : realNames) report(n, false, "open 会话失败");
        engine::release_qwen4exp_weights(fx.pool, &weights);
        return;
    }
    const std::int32_t prompt = 14556;  // "hello"（G00-tok / G09 基线）
    TBufs tb(fx.pool);
    Buf lb;
    std::vector<float> L0, L1, L2, L3;
    std::string err;
    const double t0 = nowSec();
    // s0：prompt "hello" 推进 1 token；direct（不分支参考）：fork(s0) + 3 步
    // greedy 链推进（draft 即这 3 个 token）。
    bool setupOk = appendOne(s0, prompt, tb, lb, L0, err);
    if (setupOk) setupOk = forkSession(fx, plan, s0, direct, &err);
    std::int32_t draft[3] = {0, 0, 0};
    if (setupOk) {
        draft[0] = argmaxRow(L0.data(), vocab);
        setupOk = appendOne(direct, draft[0], tb, lb, L1, err);
    }
    if (setupOk) {
        draft[1] = argmaxRow(L1.data(), vocab);
        setupOk = appendOne(direct, draft[1], tb, lb, L2, err);
    }
    if (setupOk) {
        draft[2] = argmaxRow(L2.data(), vocab);
        setupOk = appendOne(direct, draft[2], tb, lb, L3, err);
    }
    if (!setupOk) {
        for (const char* n : realNames) report(n, false, "setup: " + err);
        engine::release_qwen4exp_session(fx.pool, &rDis);
        engine::release_qwen4exp_session(fx.pool, &bAcc);
        engine::release_qwen4exp_session(fx.pool, &direct);
        engine::release_qwen4exp_session(fx.pool, &s0);
        engine::release_qwen4exp_weights(fx.pool, &weights);
        return;
    }

    // ---- 1) accept 路径：fork 后 branch(All) → 推进 3 → accept ----
    if (!forkSession(fx, plan, s0, bAcc, &err)) {
        okAccept = false;
        whyAccept = err;
    } else if (!(st = engine::branch_qwen4exp_session(fx.pool, plan, bAcc, kAll)).ok()) {
        okAccept = false;
        whyAccept = "branch(All): " + st.message;
    } else {
        snapSsm = bAcc.txn.ssm_snap_bytes;
        snapConv = bAcc.txn.conv_snap_bytes;
        std::string bwhy;
        if (!allBuffersEqual(bAcc, s0, &bwhy)) {
            okAccept = false;
            whyAccept = "branch(All) 有副作用: " + bwhy;
        }
    }
    const std::vector<float>* refL[3] = {&L1, &L2, &L3};
    for (int k = 0; k < 3 && okAccept; ++k) {
        std::vector<float> row;
        if (!appendOne(bAcc, draft[k], tb, lb, row, err)) {
            okAccept = false;
            whyAccept = err;
        } else if (!bitsEqual(row.data(), refL[k]->data(), vocab)) {
            okAccept = false;
            whyAccept = "分支推进第 " + std::to_string(k) + " 步 logits 与直接推进不逐位一致";
        }
    }
    if (okAccept) {
        st = engine::accept_qwen4exp_session(fx.pool, plan, bAcc, kAll);
        if (!st.ok() || bAcc.txn.mask != 0) {
            okAccept = false;
            whyAccept = "accept(All): " + st.message;
        }
    }
    if (okAccept) {
        std::string bwhy;
        if (!allBuffersEqual(bAcc, direct, &bwhy)) {
            okAccept = false;
            whyAccept = "accept 后状态与直接推进不逐位一致: " + bwhy;
        }
    }

    // ---- 2) discard 路径：fork 后 branch(All) → 推进 3 → discard ----
    if (!forkSession(fx, plan, s0, rDis, &err)) {
        okDiscard = false;
        whyDiscard = err;
    } else if (!(st = engine::branch_qwen4exp_session(fx.pool, plan, rDis, kAll)).ok()) {
        okDiscard = false;
        whyDiscard = "branch(All): " + st.message;
    } else {
        for (int k = 0; k < 3 && okDiscard; ++k) {
            std::vector<float> row;
            if (!appendOne(rDis, draft[k], tb, lb, row, err)) {
                okDiscard = false;
                whyDiscard = err;
            }
        }
    }
    if (okDiscard) {
        st = engine::discard_qwen4exp_session(fx.pool, plan, rDis, kAll);
        if (!st.ok() || rDis.txn.mask != 0) {
            okDiscard = false;
            whyDiscard = "discard(All): " + st.message;
        }
    }
    if (okDiscard) {
        for (std::uint32_t bit = 1; bit <= kSample && okDiscard; bit <<= 1) {
            bool matched = false;
            const std::string m = compareState(bit, rDis, s0, plan, &matched);
            if (!matched) {
                okDiscard = false;
                whyDiscard = "discard 后状态与原点不逐位一致: " + m;
            }
        }
    }

    // ---- 3) 混合接受 13 组合（真实模型；在 direct 仍停在 pos=4 时比较）----
    // 现有 8 组 + 找茬 B2 补差集：每种单类型 discard、其余 accept 的 5 组
    // （All\Sample 与现有 Kv|Ssm|Conv|Idx 同，保留重复项以凑齐 5 组口径）。
    {
        const std::uint32_t masks[13] = {
            0,
            kAll,
            kKv | kIdx | kSample,
            kSsm | kConv,
            kSample,
            kKv | kSsm | kConv | kIdx,
            kKv | kConv | kSample,
            kSsm | kIdx | kSample,
            kAll & ~kKv,
            kAll & ~kSsm,
            kAll & ~kConv,
            kAll & ~kIdx,
            kAll & ~kSample,
        };
        for (int mi = 0; mi < 13 && okMixed; ++mi) {
            const std::uint32_t mask = masks[mi];
            Qwen4expSession s;
            if (!openSession(s)) {
                okMixed = false;
                whyMixed = "open s 失败";
                break;
            }
            if (!forkSession(fx, plan, s0, s, &err)) {
                okMixed = false;
                whyMixed = err;
                engine::release_qwen4exp_session(fx.pool, &s);
                break;
            }
            st = engine::branch_qwen4exp_session(fx.pool, plan, s, kAll);
            if (!st.ok()) {
                okMixed = false;
                whyMixed = "branch: " + st.message;
            }
            for (int k = 0; k < 3 && okMixed; ++k) {
                std::vector<float> row;
                if (!appendOne(s, draft[k], tb, lb, row, err)) {
                    okMixed = false;
                    whyMixed = err;
                } else if (!bitsEqual(row.data(), refL[k]->data(), vocab)) {
                    okMixed = false;
                    whyMixed = "混合组合 " + std::to_string(mi) + " 分支推进 logits 不逐位一致";
                }
            }
            if (okMixed) {
                st = engine::accept_qwen4exp_session(fx.pool, plan, s, mask);
                if (st.ok()) {
                    st = engine::discard_qwen4exp_session(fx.pool, plan, s, kAll & ~mask);
                }
                if (!st.ok() || s.txn.mask != 0) {
                    okMixed = false;
                    whyMixed = "混合组合 " + std::to_string(mi) + " accept/discard 失败: " +
                               st.message;
                }
            }
            if (okMixed) {
                for (std::uint32_t bit = 1; bit <= kSample && okMixed; bit <<= 1) {
                    const bool accepted = (mask & bit) != 0;
                    const Qwen4expSession& ref = accepted ? direct : s0;
                    bool matched = false;
                    const std::string m = compareState(bit, s, ref, plan, &matched);
                    if (!matched) {
                        okMixed = false;
                        whyMixed = "混合组合 " + std::to_string(mi) + " mask=" +
                                   std::to_string(mask) + " 状态位=" + std::to_string(bit) +
                                   (accepted ? "（接受）" : "（丢弃）") + " 不一致: " + m;
                    }
                }
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
    }

    // ---- 3b) 一致部分接受（找茬 B2）：branch(All)→推进 k=3→accept(All)→
    //          commit 滚动重放到 m（m=1,2）→续生成 4 步，与「直接推进 m 步再续生成」
    //          token 序列与逐步 logits 逐位一致（一致组合 = 所有状态类型停在
    //          同一推进量 m）。 ----
    bool okPartial = true;
    std::string whyPartial;
    std::string infoPartial;
    {
        for (int mi = 0; mi < 2 && okPartial; ++mi) {
            const std::uint32_t m = static_cast<std::uint32_t>(mi + 1);  // m=1,2
            const std::uint32_t target = 1 + m;                          // s0.position = 1
            Qwen4expSession ref, s;
            if (!openSession(ref) || !forkSession(fx, plan, s0, ref, &err)) {
                okPartial = false;
                whyPartial = "ref open/fork: " + err;
                break;
            }
            // 参考：fork(s0) 直接推进 m 步，再贪心续生成 4 步
            std::vector<float> last;
            bool refOk = true;
            for (std::uint32_t k = 0; k < m && refOk; ++k) {
                if (!appendOne(ref, draft[k], tb, lb, last, err)) {
                    refOk = false;
                    whyPartial = "ref append(m=" + std::to_string(m) + "): " + err;
                }
            }
            std::vector<std::int32_t> refToks;
            std::vector<std::vector<float>> refLogits;
            for (int k = 0; k < 4 && refOk; ++k) {
                refLogits.push_back(last);
                const std::int32_t tok = argmaxRow(last.data(), vocab);
                refToks.push_back(tok);
                if (k + 1 < 4 && !appendOne(ref, tok, tb, lb, last, err)) {
                    refOk = false;
                    whyPartial = "ref continue(m=" + std::to_string(m) + "): " + err;
                }
            }
            if (!refOk) {
                engine::release_qwen4exp_session(fx.pool, &ref);
                okPartial = false;
                break;
            }
            if (!openSession(s) || !forkSession(fx, plan, s0, s, &err)) {
                okPartial = false;
                whyPartial = "open/fork s: " + err;
                engine::release_qwen4exp_session(fx.pool, &ref);
                break;
            }
            st = engine::branch_qwen4exp_session(fx.pool, plan, s, kAll);
            if (!st.ok()) {
                okPartial = false;
                whyPartial = "branch(All): " + st.message;
            }
            for (int k = 0; k < 3 && okPartial; ++k) {
                std::vector<float> row;
                if (!appendOne(s, draft[k], tb, lb, row, err)) {
                    okPartial = false;
                    whyPartial = err;
                }
            }
            if (okPartial) {
                st = engine::accept_qwen4exp_session(fx.pool, plan, s, kAll);
                if (!st.ok() || s.txn.mask != 0) {
                    okPartial = false;
                    whyPartial = "accept(All): " + st.message;
                }
            }
            // commit 滚动重放到 target=1+m：重放 m 步，状态 == 直接推进 m 步
            std::uint32_t replayed = 99;
            Buf commitLogits;
            if (okPartial) {
                if (!tb.allocFloats(vocab, commitLogits, err)) {
                    okPartial = false;
                    whyPartial = err;
                } else {
                    st = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan,
                                                         weights, s, s0, target, &replayed,
                                                         commitLogits.id);
                    if (!st.ok() || replayed != m || s.position != target) {
                        okPartial = false;
                        whyPartial = "commit(target=" + std::to_string(target) +
                                     "): " + st.message + " replayed=" +
                                     std::to_string(replayed) + " pos=" +
                                     std::to_string(s.position);
                    }
                }
            }
            // 续生成 4 步：逐步 logits 与 token 序列对拍参考
            if (okPartial) {
                std::vector<float> row(static_cast<const float*>(commitLogits.ptr),
                                       static_cast<const float*>(commitLogits.ptr) + vocab);
                for (int k = 0; k < 4 && okPartial; ++k) {
                    if (!bitsEqual(row.data(), refLogits[static_cast<std::size_t>(k)].data(),
                                   vocab)) {
                        okPartial = false;
                        whyPartial = "m=" + std::to_string(m) + " 续生成第 " +
                                     std::to_string(k) + " 步 logits 与直接推进 m 步不逐位一致";
                        break;
                    }
                    const std::int32_t tok = argmaxRow(row.data(), vocab);
                    if (tok != refToks[static_cast<std::size_t>(k)]) {
                        okPartial = false;
                        whyPartial = "m=" + std::to_string(m) + " 续生成第 " +
                                     std::to_string(k) + " 步 token 不一致";
                        break;
                    }
                    if (k + 1 < 4) {
                        if (!appendOne(s, tok, tb, lb, row, err)) {
                            okPartial = false;
                            whyPartial = err;
                        }
                    }
                }
            }
            if (okPartial && s.position != ref.position) {
                okPartial = false;
                whyPartial = "m=" + std::to_string(m) + " 续生成后 position 不一致";
            }
            engine::release_qwen4exp_session(fx.pool, &s);
            engine::release_qwen4exp_session(fx.pool, &ref);
        }
        if (okPartial) {
            infoPartial = "consistent_partial m=1,2（branch(All)→推进3→accept(All)→commit 重放到 m→"
                          "续生成4步）：token 序列与逐步 logits 逐位 == 直接推进 m 步再续生成";
        }
    }

    // ---- 4) 续生成一致：direct 从 pos=4 续 4 步作为无分支参考 ----
    std::vector<std::int32_t> contDirect;
    std::vector<std::vector<float>> contDirectLogits;
    {
        std::vector<float> last = L3;
        for (int k = 0; k < 4; ++k) {
            contDirectLogits.push_back(last);
            const std::int32_t tok = argmaxRow(last.data(), vocab);
            contDirect.push_back(tok);
            if (k + 1 < 4) {
                if (!appendOne(direct, tok, tb, lb, last, err)) {
                    okContinue = false;
                    whyContinue = err;
                    break;
                }
            }
        }
    }
    if (okContinue && okAccept) {
        // accept 后从 pos=4 续生成 4 步，逐步 logits 与 direct 续生成逐位一致
        for (int k = 0; k < 4 && okContinue; ++k) {
            std::vector<float> row;
            if (k == 0) {
                row = L3;
            } else if (!appendOne(bAcc, contDirect[static_cast<std::size_t>(k - 1)], tb, lb, row,
                                  err)) {
                okContinue = false;
                whyContinue = err;
                break;
            }
            if (!bitsEqual(row.data(), contDirectLogits[static_cast<std::size_t>(k)].data(),
                           vocab)) {
                okContinue = false;
                whyContinue = "accept 续生成第 " + std::to_string(k) + " 步 logits 不逐位一致";
            }
        }
    }
    if (okContinue && okDiscard) {
        // discard 后从 pos=1 续生成 4 步：token 序列应为 draft[0..2]+contDirect[0]，
        // 逐步 logits 与无分支路径 L0..L3 逐位一致。
        std::vector<std::int32_t> got;
        std::vector<float> row = L0;
        for (int k = 0; k < 4 && okContinue; ++k) {
            if (k > 0) {
                if (!appendOne(rDis, got.back(), tb, lb, row, err)) {
                    okContinue = false;
                    whyContinue = err;
                    break;
                }
            }
            got.push_back(argmaxRow(row.data(), vocab));
            const std::vector<float>* refK[4] = {&L0, &L1, &L2, &L3};
            if (!bitsEqual(row.data(), refK[k]->data(), vocab)) {
                okContinue = false;
                whyContinue = "discard 续生成第 " + std::to_string(k) + " 步 logits 不逐位一致";
            }
        }
        const std::vector<std::int32_t> expect = {draft[0], draft[1], draft[2], contDirect[0]};
        if (okContinue && got != expect) {
            okContinue = false;
            whyContinue = "discard 续生成 token 序列与无分支路径不一致";
        }
    }

    const double sec = nowSec() - t0;
    char meta[400];
    std::snprintf(meta, sizeof(meta),
                  "prompt=hello draft=[%d,%d,%d] snapshot_ssm=%llu B snapshot_conv=%llu B "
                  "elapsed=%.1fs rss_max=%lld MB",
                  draft[0], draft[1], draft[2],
                  static_cast<unsigned long long>(snapSsm),
                  static_cast<unsigned long long>(snapConv), sec,
                  static_cast<long long>(maxRssBytes() / (1024 * 1024)));
    info = meta;
    report("real_txn_branch_accept_equals_direct", okAccept, whyAccept, okAccept ? info : "");
    report("real_txn_discard_equals_origin", okDiscard, whyDiscard, okDiscard ? info : "");
    report("real_txn_mixed_accept_13", okMixed, whyMixed, okMixed ? info : "");
    report("real_txn_consistent_partial_accept", okPartial, whyPartial,
           okPartial ? infoPartial : "");
    report("real_txn_continue_generate", okContinue, whyContinue, okContinue ? info : "");

    engine::release_qwen4exp_session(fx.pool, &rDis);
    engine::release_qwen4exp_session(fx.pool, &bAcc);
    engine::release_qwen4exp_session(fx.pool, &direct);
    engine::release_qwen4exp_session(fx.pool, &s0);
    engine::release_qwen4exp_weights(fx.pool, &weights);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("[qwen4exp_txn_selftest] I01 transaction selftest\n");
    const std::string specPath = specPathDefault();
    const std::string modelDir = modelDirDefault();
    testOffline(specPath);
    testReal(specPath, modelDir);
    std::printf("[qwen4exp_txn_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
