// tests/engine/qwen4exp_pages_test.cpp —— J01 pages 自测（qwen4exp_pages_selftest）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §2（页模型/跨距参数化/引用计数与尾页
// COW/不可分页红线/验收口径）。任务卡 tasks/J.md J01：按需分页、引用计数、尾页写时
// 复制；验收：跨页追加和并发释放，不改只读共享页。
//
// 覆盖：
//   A. 离线（仅需 spec，不需权重；spec 缺失即 SKIP）：
//      - pages_env_contract：开关/页大小 env 契约（默认关=现路径；非法 PAGE_TOKENS /
//        页数上限 / 非 4 倍数拒收；页大小与 QSA ratio 对齐）；
//      - pages_offline_cow_refcount：fork 共享页 refs+1、写共享页 COW、只读共享页逐
//        字节不变、引用归零归还（池 liveBytes 回到基线）；
//      - pages_offline_txn_clear：paged 会话的 branch/discard（KV/indexer 页化清零、
//        共享页先 COW）、SSM/conv 分支与页无关、clear 重建页表；
//      - pages_offline_memory_ledger：4096 ctx 开 vs 512 token 按需页的内存账本
//        （对照现全量 312 MiB）。
//   B. GPU 合成（设备可用即可，不需权重）：
//      - pages_kernel_bitwise：paged 内核 vs 既有内核逐位（decode 单页/跨页、prefill
//        seq_len=1、row_stride=max_ctx 对拍、qsa_pool_paged vs qsa_pool）；非法参数拒收。
//   C. 真实主模型（模型 / spec 缺失或 J01_SKIP_REAL=1 即 SKIP）：
//      - real_paged_equals_unpaged：T=100（跨 4 页）paged vs 非 paged logits 逐位；
//        页边界 32/32/36 切块追加 vs 整块 T=100 逐位；KV/indexer 页内容逐位一致；
//      - real_paged_fork_cow：A/B fork 共享页，A 写尾页（COW）后 B 的只读共享页逐
//        字节不变、B 续写 logits 与 A 逐位一致；A 释放后 B 仍可用。
//
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"

#include "attention.hpp"
#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "qwen4exp_kernels_qsa.hpp"
#include "runtime.hpp"
#include "test_support.hpp"
#include "tokenizer.hpp"

#include "exit_codes.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using engine::Qwen4expLayerKind;
using engine::Qwen4expPagePtr;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expSession;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_pages_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_pages_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_pages_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_pages_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

// env 切换（RAII：析构恢复原值）。
struct EnvGuard {
    std::string name;
    bool had = false;
    std::string old;
    EnvGuard(const char* n, const char* value) : name(n) {
        const char* cur = std::getenv(n);
        if (cur != nullptr) {
            had = true;
            old = cur;
        }
        if (value == nullptr) {
            unsetenv(n);
        } else {
            setenv(n, value, 1);
        }
    }
    ~EnvGuard() {
        if (had) {
            setenv(name.c_str(), old.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct Fx {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::PipelineCache cache{device};
    rt::QueueSet queues{device, pool};
};

bool allocBuf(rt::BufferPool& pool, std::uint64_t bytes, rt::BufferId& id, void*& ptr,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "j01.pages");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
        return false;
    }
    return true;
}

struct Buf {
    rt::BufferId id = 0;
    void* ptr = nullptr;
    std::uint64_t bytes = 0;
};

struct TBufs {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;
    explicit TBufs(rt::BufferPool& p) : pool(&p) {}
    bool allocBytes(std::uint64_t bytes, Buf& out, std::string& err) {
        out = Buf{};
        void* ptr = nullptr;
        if (!allocBuf(*pool, bytes, out.id, ptr, err)) return false;
        out.ptr = ptr;
        out.bytes = bytes;
        ids.push_back(out.id);
        return true;
    }
    bool allocFloats(std::uint64_t n, Buf& out, std::string& err) {
        return allocBytes(n * sizeof(float), out, err);
    }
    void releaseAll() {
        for (rt::BufferId id : ids) {
            if (id != 0) pool->release(id, "j01.pages");
        }
        ids.clear();
    }
    ~TBufs() { releaseAll(); }
};

std::string resolveSpecPath() {
    if (const char* env = std::getenv("J01_SPEC")) return env;
    if (const char* env = std::getenv("G09_SPEC")) return env;
    return std::string(J01_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
}

std::string resolveModelDir() {
    if (const char* env = std::getenv("J01_MODEL_DIR")) return env;
    return J01_MODEL_DIR_DEFAULT;
}

std::vector<int> attnLayers(const Qwen4expPlan& plan) {
    std::vector<int> out;
    for (int il = 0; il < plan.layer_count(); ++il) {
        if (plan.layer_kind(il) == Qwen4expLayerKind::Attn) out.push_back(il);
    }
    return out;
}

// 把会话的所有页内容快照（按 (kv/idx, layer, page) 顺序拷贝字节）。
struct PageSnap {
    bool indexer = false;
    int il = 0;
    std::uint32_t page = 0;
    std::vector<std::uint8_t> bytes;
};

void snapshotPages(const Qwen4expSession& s, std::vector<PageSnap>& out) {
    out.clear();
    auto scan = [&](const std::vector<std::vector<Qwen4expPagePtr>>& tables, bool indexer) {
        for (std::size_t li = 0; li < tables.size(); ++li) {
            for (std::size_t p = 0; p < tables[li].size(); ++p) {
                const Qwen4expPagePtr& pg = tables[li][p];
                if (!pg) continue;
                PageSnap ps;
                ps.indexer = indexer;
                ps.il = static_cast<int>(li);
                ps.page = static_cast<std::uint32_t>(p);
                ps.bytes.resize(static_cast<std::size_t>(pg->bytes));
                std::memcpy(ps.bytes.data(), pg->cpu, ps.bytes.size());
                out.push_back(std::move(ps));
            }
        }
    };
    scan(s.kv_pages, false);
    scan(s.idx_pages, true);
}

bool pagesEqualSnap(const Qwen4expSession& s, const std::vector<PageSnap>& snap,
                    std::string& why) {
    for (const PageSnap& ps : snap) {
        const auto& tables = ps.indexer ? s.idx_pages : s.kv_pages;
        const Qwen4expPagePtr& pg = tables[static_cast<std::size_t>(ps.il)][ps.page];
        if (!pg) {
            why = "页缺失 " + std::to_string(ps.il) + "/" + std::to_string(ps.page);
            return false;
        }
        if (pg->bytes != ps.bytes.size()) {
            why = "页字节数变化";
            return false;
        }
        if (std::memcmp(pg->cpu, ps.bytes.data(), ps.bytes.size()) != 0) {
            why = std::string(ps.indexer ? "idx" : "kv") + " 页被改写 il=" +
                  std::to_string(ps.il) + " page=" + std::to_string(ps.page);
            return false;
        }
    }
    return true;
}

double mib(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

// 页表配对不变式（B1）：每个 ATTN 层、每个页号上 KV 页与 indexer 页同生死——
// 要么都存在且共享状态一致（refs>1 与否相同），要么都未分配。
bool pagedPairingOk(const Qwen4expPlan& plan, const Qwen4expSession& s, std::string& why) {
    for (int il : attnLayers(plan)) {
        const std::size_t li = static_cast<std::size_t>(il);
        const auto& kv = s.kv_pages[li];
        const auto& ix = s.idx_pages[li];
        for (std::size_t p = 0; p < kv.size() && p < ix.size(); ++p) {
            const bool hk = kv[p] != nullptr;
            const bool hi = ix[p] != nullptr;
            if (hk != hi) {
                why = "页存在性不配对 layer=" + std::to_string(il) + " page=" + std::to_string(p) +
                      " kv=" + (hk ? "1" : "0") + " idx=" + (hi ? "1" : "0");
                return false;
            }
            if (hk && ((kv[p].use_count() > 1) != (ix[p].use_count() > 1))) {
                why = "页共享状态不配对 layer=" + std::to_string(il) + " page=" +
                      std::to_string(p) + " kv_refs=" + std::to_string(kv[p].use_count()) +
                      " idx_refs=" + std::to_string(ix[p].use_count());
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// A1. env 契约
// ---------------------------------------------------------------------------

void testEnvContract(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "pages_env_contract";
    bool ok = true;
    std::string why;
    std::string info;

    {
        // 默认（未设 env）：非分页，现路径零变化——clear_ranges 含 KV/indexer。
        EnvGuard g1("QWEN4EXP_PAGED", nullptr);
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        Qwen4expSession s;
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 1024, s);
        if (!st.ok()) {
            ok = false;
            why = "默认 open 失败: " + st.message;
        } else if (s.paged || s.page_tokens != 0) {
            ok = false;
            why = "默认会话不应为 paged";
        } else if (s.kv_state.size() != static_cast<std::size_t>(plan.layer_count()) ||
                   s.kv_state[attnLayers(plan)[0]] == 0) {
            ok = false;
            why = "默认会话 KV 应整块分配";
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    if (ok) {
        // 分页开启，默认页大小 32。
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        Qwen4expSession s;
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 1024, s);
        if (!st.ok()) {
            ok = false;
            why = "paged open 失败: " + st.message;
        } else {
            const std::vector<int> attns = attnLayers(plan);
            engine::Qwen4expPageStats ps;
            engine::HybridStatus sst = engine::qwen4exp_session_page_stats(s, &ps);
            if (!s.paged || s.page_tokens != 32) {
                ok = false;
                why = "page_tokens 默认应为 32";
            } else if (!sst.ok()) {
                ok = false;
                why = "page_stats 失败: " + sst.message;
            } else if (ps.kv_pages != attns.size() || ps.idx_pages != attns.size()) {
                ok = false;
                why = "open 应只分配每层页 0（kv/idx 各 " + std::to_string(attns.size()) + "）";
            } else if (ps.shared_pages != 0 ||
                       ps.refs_total != 2 * static_cast<std::uint64_t>(attns.size())) {
                ok = false;
                why = "新建 paged 会话页引用应为 1（无共享）";
            } else if (ps.kv_pages > 0 && !s.kv_state.empty() &&
                       s.kv_state[static_cast<std::size_t>(attns[0])] != 0) {
                ok = false;
                why = "paged 会话不应整块分配 KV";
            } else if (s.kv_pages[static_cast<std::size_t>(attns[0])].size() != 32) {
                ok = false;
                why = "1024/32=32 页表长度不符";
            } else {
                info = "paged open: kv_pages=" + std::to_string(ps.kv_pages) +
                       " idx_pages=" + std::to_string(ps.idx_pages) +
                       " page_bytes=" + std::to_string(ps.live_bytes);
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    if (ok) {
        // 页大小 64 可调。
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", "64");
        Qwen4expSession s;
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 1024, s);
        if (!st.ok() || !s.paged || s.page_tokens != 64) {
            ok = false;
            why = "PAGE_TOKENS=64 未生效: " + st.message;
        } else if (s.kv_pages[static_cast<std::size_t>(attnLayers(plan)[0])].size() != 16) {
            ok = false;
            why = "1024/64=16 页表长度不符";
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    if (ok) {
        // 非法值拒收。
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        struct Bad {
            const char* env;
            std::uint32_t maxCtx;
        };
        const Bad bads[] = {
            {"0", 1024},    {"3", 1024},    {"abc", 1024}, {"-4", 1024},
            {"1000", 256},  {"2048", 1024}, {"12x", 1024}, {"4", 262148},
        };
        for (const Bad& b : bads) {
            EnvGuard g2("QWEN4EXP_PAGE_TOKENS", b.env);
            Qwen4expSession s;
            engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, b.maxCtx, s);
            if (st.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = std::string("非法 PAGE_TOKENS=") + b.env + " 未拒收";
                engine::release_qwen4exp_session(fx.pool, &s);
                break;
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
    }
    if (ok) {
        EnvGuard g1("QWEN4EXP_PAGED", "maybe");
        Qwen4expSession s;
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 1024, s);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "非法 QWEN4EXP_PAGED 未拒收";
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    if (ok) {
        // PAGE_TOKENS=4（4 的倍数、与 QSA r=4 对齐）合法。
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", "4");
        Qwen4expSession s;
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 64, s);
        if (!st.ok() || s.page_tokens != 4 || s.kv_pages.size() == 0) {
            ok = false;
            why = "PAGE_TOKENS=4 应合法: " + st.message;
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A2. 离线 COW / 引用计数 / 并发释放
// ---------------------------------------------------------------------------

void testOfflineCowRefcount(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "pages_offline_cow_refcount";
    EnvGuard g1("QWEN4EXP_PAGED", "1");
    EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::vector<int> attns = attnLayers(plan);
    const int il = attns.empty() ? 0 : attns[0];
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;

    Qwen4expSession A, B, C, D;
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 256, A);
    if (!st.ok()) {
        report(name, false, "open A: " + st.message);
        return;
    }
    // 写 page0 一份数据（独占页，不 COW）。
    {
        Qwen4expPagePtr pg;
        st = engine::qwen4exp_paged_writable_page(fx.pool, plan, A, il, false, 0, &pg);
        if (!st.ok() || !pg) fail("writable page0 失败: " + st.message);
        if (ok) std::memset(pg->cpu, 0xAB, static_cast<std::size_t>(pg->bytes));
    }
    st = engine::open_qwen4exp_session(fx.pool, plan, 256, B);
    if (!st.ok()) fail("open B: " + st.message);
    if (ok) {
        st = engine::fork_qwen4exp_session(fx.pool, plan, A, B);
        if (!st.ok()) fail("fork A->B: " + st.message);
    }
    // fork 后：B 的 20 个页（10 层 × kv/idx 页 0）与 A 共享，refs=2。
    if (ok) {
        engine::Qwen4expPageStats pb;
        engine::qwen4exp_session_page_stats(B, &pb);
        if (pb.shared_pages != 2 * attns.size()) {
            fail("fork 后 B 共享页数应为 " + std::to_string(2 * attns.size()) + " 实为 " +
                 std::to_string(pb.shared_pages));
        }
        if (B.kv_pages[static_cast<std::size_t>(il)][0].get() !=
            A.kv_pages[static_cast<std::size_t>(il)][0].get()) {
            fail("fork 后页表未共享（应引用同一页）");
        }
    }
    // 记录 B 的全部页快照（只读方）。
    std::vector<PageSnap> snapB;
    if (ok) snapshotPages(B, snapB);
    // A 写共享页（layer il page 0）→ 触发 COW；B 的页不被修改。
    Qwen4expPagePtr aOld, aNew;
    if (ok) {
        aOld = A.kv_pages[static_cast<std::size_t>(il)][0];
        st = engine::qwen4exp_paged_writable_page(fx.pool, plan, A, il, false, 0, &aNew);
        if (!st.ok() || !aNew) fail("COW 写页失败: " + st.message);
    }
    if (ok) {
        if (aNew.get() == aOld.get()) {
            fail("共享页写入未触发写时复制");
        } else {
            std::memset(aNew->cpu, 0xCD, static_cast<std::size_t>(aNew->bytes));
            if (aOld.use_count() != 2) {  // B 的页表项 + 局部 aOld
                fail("COW 后旧页应只剩 B 的引用（局部 + B = 2），实为 " +
                     std::to_string(aOld.use_count()));
            }
            if (static_cast<const std::uint8_t*>(B.kv_pages[static_cast<std::size_t>(il)][0]->cpu)[0] !=
                0xAB) {
                fail("只读共享页被改写");
            }
            if (!pagesEqualSnap(B, snapB, why)) fail("COW 后 B 页内容变化: " + why);
        }
    }
    // A 再分配尾页 page 1（新页）并写数据；fork A->C 共享；A 再写 page1 → COW，C 不变。
    if (ok) {
        Qwen4expPagePtr pg;
        st = engine::qwen4exp_paged_writable_page(fx.pool, plan, A, il, true, 1, &pg);
        if (!st.ok() || !pg) fail("分配 idx 尾页失败: " + st.message);
        if (ok) std::memset(pg->cpu, 0x11, static_cast<std::size_t>(pg->bytes));
    }
    if (ok) {
        st = engine::open_qwen4exp_session(fx.pool, plan, 256, C);
        if (!st.ok()) fail("open C: " + st.message);
    }
    if (ok) {
        st = engine::fork_qwen4exp_session(fx.pool, plan, A, C);
        if (!st.ok()) fail("fork A->C: " + st.message);
    }
    std::vector<PageSnap> snapC;
    if (ok) {
        snapshotPages(C, snapC);
        const std::uint64_t liveBefore = fx.pool.stats().liveBytes;
        Qwen4expPagePtr pg;
        st = engine::qwen4exp_paged_writable_page(fx.pool, plan, A, il, true, 1, &pg);
        if (!st.ok()) fail("COW idx 尾页失败: " + st.message);
        if (ok) {
            if (pg.get() == C.idx_pages[static_cast<std::size_t>(il)][1].get()) {
                fail("idx 尾页共享写入未 COW");
            }
            std::memset(pg->cpu, 0x22, static_cast<std::size_t>(pg->bytes));
            if (!pagesEqualSnap(C, snapC, why)) fail("COW 后 C 页变化: " + why);
            if (fx.pool.stats().liveBytes != liveBefore + pg->bytes) {
                // COW 分配新页（旧页仍被 C 引用，不归还）→ live 增加一页字节。
                fail("COW 后池 live 增量应等于一页字节数");
            }
        }
    }
    // fork A->D 也共享 → 释放 A 后 C/D 仍可用且页内容不变。
    if (ok) {
        st = engine::open_qwen4exp_session(fx.pool, plan, 256, D);
        if (!st.ok()) fail("open D: " + st.message);
    }
    if (ok) {
        st = engine::fork_qwen4exp_session(fx.pool, plan, A, D);
        if (!st.ok()) fail("fork A->D: " + st.message);
    }
    std::vector<PageSnap> snapD;
    if (ok) {
        snapshotPages(D, snapD);
        engine::release_qwen4exp_session(fx.pool, &A);
        if (!pagesEqualSnap(C, snapC, why)) fail("释放 A 后 C 页变化: " + why);
        if (!pagesEqualSnap(D, snapD, why)) fail("释放 A 后 D 页变化: " + why);
        if (!pagesEqualSnap(B, snapB, why)) fail("释放 A 后 B 页变化: " + why);
    }
    // 逐个释放：每次只应回收该会话独占的状态与页；全部释放后 liveBytes 回到基线。
    engine::release_qwen4exp_session(fx.pool, &B);
    engine::release_qwen4exp_session(fx.pool, &C);
    engine::release_qwen4exp_session(fx.pool, &D);
    engine::release_qwen4exp_session(fx.pool, &A);
    aOld.reset();
    aNew.reset();
    if (ok) {
        const std::uint64_t endLive = fx.pool.stats().liveBytes;
        if (endLive != baseLive) {
            fail("全部释放后池 liveBytes 未回到基线（" + std::to_string(endLive) + " vs " +
                 std::to_string(baseLive) + "）");
        }
        engine::Qwen4expPageStats pa;
        if (engine::qwen4exp_session_page_stats(A, &pa).ok()) {
            fail("释放后的会话 page_stats 应拒收");
        }
    }
    // 释放前先拿到共享页引用计数观测量（用于 info）。
    if (ok) {
        info = "fork 共享 refs=2、共享页写 COW、只读页逐字节不变、释放归零回到基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A3. 离线 txn / clear（paged 会话 + SSM/conv 不受影响）
// ---------------------------------------------------------------------------

void testOfflineTxnClear(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "pages_offline_txn_clear";
    EnvGuard g1("QWEN4EXP_PAGED", "1");
    EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::vector<int> attns = attnLayers(plan);
    const int il = attns.empty() ? 0 : attns.front();
    const std::size_t li = static_cast<std::size_t>(il);
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;

    Qwen4expSession S;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 256, S);
    if (!st.ok()) {
        report(name, false, "open S: " + st.message);
        return;
    }
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    const auto& hp = plan.hparams();
    const std::uint32_t hd = static_cast<std::uint32_t>(hp.head_dim);
    const std::uint32_t nkv = static_cast<std::uint32_t>(hp.n_head_kv);
    const std::uint32_t idxDim = static_cast<std::uint32_t>(hp.indexer_key_length);

    // 写入位置 [0, 48) 的行（跨页 0/1）：KV 行 = 0x77（逐行填 float 0.5f），indexer 行 = 0x3C 字节。
    auto writeRows = [&](Qwen4expSession& s, std::uint32_t p0, std::uint32_t p1, int layer)
        -> bool {
            const std::uint32_t P = s.page_tokens;
            for (std::uint32_t pos = p0; pos < p1; ++pos) {
                const std::uint32_t pgIdx = pos / P;
                const std::uint32_t row = pos % P;
                Qwen4expPagePtr pg;
                engine::HybridStatus r = engine::qwen4exp_paged_writable_page(
                    fx.pool, plan, s, layer, false, pgIdx, &pg);
                if (!r.ok()) {
                    fail("kv page: " + r.message);
                    return false;
                }
                auto* kv = static_cast<float*>(pg->cpu);
                for (std::uint32_t h = 0; h < 2 * nkv; ++h) {
                    float* dst = kv + (static_cast<std::size_t>(h) * P + row) * hd;
                    for (std::uint32_t d = 0; d < hd; ++d) dst[d] = 0.5f;
                }
                r = engine::qwen4exp_paged_writable_page(fx.pool, plan, s, layer, true, pgIdx, &pg);
                if (!r.ok()) {
                    fail("idx page: " + r.message);
                    return false;
                }
                std::memset(static_cast<float*>(pg->cpu) + static_cast<std::size_t>(row) * idxDim,
                            0x3C, static_cast<std::size_t>(idxDim) * sizeof(float));
            }
            return true;
        };
    if (ok) writeRows(S, 0, 48, il);
    S.position = 48;
    S.tokens_seen.assign(48, 7);

    // 1) branch(Kv|Indexer|Sample) @48 → 写 [48,56) → discard 回 48：行 [48,56) 清零、[0,48) 保留。
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, plan, S,
                                             engine::kQwen4expStateKv |
                                                 engine::kQwen4expStateIndexer |
                                                 engine::kQwen4expStateSample);
        if (!st.ok()) fail("branch(Kv|Idx|Sample): " + st.message);
    }
    if (ok) {
        writeRows(S, 48, 56, il);
        S.position = 56;
        S.tokens_seen.resize(56, 9);
        S.txn.kv_high_water = 56;   // 离线模拟 append 的 high-water 记账
        S.txn.idx_high_water = 56;
        st = engine::discard_qwen4exp_session(fx.pool, plan, S,
                                              engine::kQwen4expStateKv |
                                                  engine::kQwen4expStateIndexer |
                                                  engine::kQwen4expStateSample);
        if (!st.ok()) fail("discard(Kv|Idx|Sample): " + st.message);
    }
    if (ok) {
        if (S.position != 48 || S.tokens_seen.size() != 48) fail("discard 后 Sample 未回到 48");
        const std::uint32_t P = S.page_tokens;
        for (std::uint32_t pos : {0u, 31u, 32u, 47u, 48u, 55u, 63u}) {
            const std::uint32_t pgIdx = pos / P;
            const std::uint32_t row = pos % P;
            const Qwen4expPagePtr& kv = S.kv_pages[li][pgIdx];
            const Qwen4expPagePtr& ix = S.idx_pages[li][pgIdx];
            const float k00 = static_cast<const float*>(kv->cpu)[
                (static_cast<std::size_t>(0) * P + row) * hd];
            const float v00 = static_cast<const float*>(kv->cpu)[
                (static_cast<std::size_t>(nkv) * P + row) * hd];
            const auto* ib = static_cast<const std::uint8_t*>(ix->cpu) +
                             static_cast<std::size_t>(row) * idxDim * sizeof(float);
            const bool expectKept = pos < 48;
            if (expectKept) {
                if (k00 != 0.5f || v00 != 0.5f || ib[0] != 0x3C) {
                    fail("discard 误清前缀行 pos=" + std::to_string(pos));
                    break;
                }
            } else {
                if (k00 != 0.0f || v00 != 0.0f || ib[0] != 0x00) {
                    fail("discard 未清零分支行 pos=" + std::to_string(pos));
                    break;
                }
            }
        }
    }
    // 2) SSM/conv 分支与页无关：branch(Ssm|Conv|Sample) → 不改状态 → discard 后
    //    clear_ranges（SSM/conv/PLE）逐字节不变、页内容逐字节不变、快照峰值 = 63.1 MiB 级。
    if (ok) {
        std::vector<std::uint8_t> beforeClear;
        // 给 SSM/conv 缓冲写点非零数据，验证 discard 真的恢复（分支时刻内容 = 0x5A）。
        for (auto& r : S.clear_ranges) std::memset(r.ptr, 0x5A, static_cast<std::size_t>(r.bytes));
        for (const auto& r : S.clear_ranges) {
            const auto* p = static_cast<const std::uint8_t*>(r.ptr);
            beforeClear.insert(beforeClear.end(), p, p + r.bytes);
        }
        std::vector<PageSnap> beforePages;
        snapshotPages(S, beforePages);
        st = engine::branch_qwen4exp_session(fx.pool, plan, S,
                                             engine::kQwen4expStateSsm |
                                                 engine::kQwen4expStateConv |
                                                 engine::kQwen4expStateSample);
        if (!st.ok()) fail("branch(Ssm|Conv|Sample): " + st.message);
        if (ok && S.txn.ssm_snap_bytes != 30ull * 2ull * 1024ull * 1024ull) {
            fail("paged 会话 SSM 快照字节数异常: " + std::to_string(S.txn.ssm_snap_bytes));
        }
        if (ok) {
            // 只破坏活跃缓冲（clear_ranges 全部写 0），discard 应把快照写回。
            for (auto& r : S.clear_ranges) std::memset(r.ptr, 0, static_cast<std::size_t>(r.bytes));
            st = engine::discard_qwen4exp_session(fx.pool, plan, S,
                                                  engine::kQwen4expStateSsm |
                                                      engine::kQwen4expStateConv |
                                                      engine::kQwen4expStateSample);
            if (!st.ok()) fail("discard(Ssm|Conv|Sample): " + st.message);
        }
        if (ok) {
            std::size_t off = 0;
            bool same = true;
            for (const auto& r : S.clear_ranges) {
                const auto* p = static_cast<const std::uint8_t*>(r.ptr);
                if (off + r.bytes > beforeClear.size() ||
                    std::memcmp(p, beforeClear.data() + off, static_cast<std::size_t>(r.bytes)) != 0) {
                    same = false;
                    break;
                }
                off += static_cast<std::size_t>(r.bytes);
            }
            if (!same) fail("discard(Ssm|Conv) 未把 SSM/conv 恢复到分支时刻（与页无关应恢复）");
            std::string w;
            if (!pagesEqualSnap(S, beforePages, w)) fail("branch/discard Ssm|Conv 改动了页: " + w);
        }
        // 还原 clear_ranges 为 0（后续 clear 检查用）。
        for (auto& r : S.clear_ranges) std::memset(r.ptr, 0, static_cast<std::size_t>(r.bytes));
    }
    // 3) clear：页全部重建（每层只剩 page0 清零），position/tokens_seen 归零，池回到基线+地板。
    if (ok) {
        st = engine::clear_qwen4exp_session(fx.pool, S);
        if (!st.ok()) fail("clear paged: " + st.message);
    }
    if (ok) {
        engine::Qwen4expPageStats ps;
        engine::qwen4exp_session_page_stats(S, &ps);
        if (S.position != 0 || !S.tokens_seen.empty()) fail("clear 后 position/tokens_seen 未归零");
        if (ps.kv_pages != attns.size() || ps.idx_pages != attns.size() ||
            ps.shared_pages != 0) {
            fail("clear 后页表应只剩每层页 0");
        }
        const auto* kv = static_cast<const std::uint8_t*>(S.kv_pages[li][0]->cpu);
        for (std::uint64_t i = 0; i < S.kv_pages[li][0]->bytes; ++i) {
            if (kv[i] != 0) {
                fail("clear 后页 0 未清零");
                break;
            }
        }
    }
    engine::release_qwen4exp_session(fx.pool, &S);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        fail("释放后池未回到基线");
    }
    if (ok) info = "paged discard 清零分支行/保留前缀；Ssm|Conv|Sample 分支恢复逐位一致；clear 重建页表";
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A4. 内存账本：4096 ctx 全量 vs paged 按需（512 token 用量）
// ---------------------------------------------------------------------------

void testMemoryLedger(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "pages_offline_memory_ledger";
    bool ok = true;
    std::string why;
    std::string info;
    const std::vector<int> attns = attnLayers(plan);
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;

    // 非分页 4096 ctx 全量（现状）。
    std::uint64_t fullBytes = 0;
    {
        EnvGuard g1("QWEN4EXP_PAGED", nullptr);
        Qwen4expSession U;
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 4096, U);
        if (!st.ok()) {
            report(name, false, "open 非分页 4096: " + st.message);
            return;
        }
        fullBytes = fx.pool.stats().liveBytes - baseLive;
        engine::release_qwen4exp_session(fx.pool, &U);
    }
    // paged 4096 ctx：open 后按需写到 512 token（16 页/层）。
    std::uint64_t openBytes = 0;
    std::uint64_t usedBytes = 0;
    std::uint64_t pageBytes = 0;
    {
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        Qwen4expSession P;
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 4096, P);
        if (!st.ok()) {
            report(name, false, "open paged 4096: " + st.message);
            return;
        }
        openBytes = fx.pool.stats().liveBytes - baseLive;
        // 模拟 512 token 用量：每层 16 页（page0 已分配；1..15 惰性分配）。
        const std::uint32_t needPages = 512 / P.page_tokens;
        for (int il : attns) {
            for (std::uint32_t pg = 0; pg < needPages; ++pg) {
                Qwen4expPagePtr a, b;
                st = engine::qwen4exp_paged_writable_page(fx.pool, plan, P, il, false, pg, &a);
                if (!st.ok()) {
                    ok = false;
                    why = "alloc kv page: " + st.message;
                    break;
                }
                st = engine::qwen4exp_paged_writable_page(fx.pool, plan, P, il, true, pg, &b);
                if (!st.ok()) {
                    ok = false;
                    why = "alloc idx page: " + st.message;
                    break;
                }
            }
            if (!ok) break;
        }
        if (ok) {
            usedBytes = fx.pool.stats().liveBytes - baseLive;
            engine::Qwen4expPageStats ps;
            engine::qwen4exp_session_page_stats(P, &ps);
            pageBytes = ps.live_bytes;
            const std::uint64_t expectPages =
                static_cast<std::uint64_t>(attns.size()) * needPages * 2;
            if (ps.kv_pages + ps.idx_pages != expectPages) {
                ok = false;
                why = "512 token 用量页数不符（应 " + std::to_string(expectPages) + "）";
            } else if (usedBytes >= fullBytes) {
                ok = false;
                why = "paged 按需用量应小于全量分配";
            } else if (usedBytes != openBytes + pageBytes) {
                // openBytes 已含页 0（pageBytes/needPages）；按需新增其余页后
                // usedBytes - openBytes 应等于 pageBytes - 页 0 字节。
                const std::uint64_t expectDelta = pageBytes - pageBytes / needPages;
                if (usedBytes - openBytes != expectDelta) {
                    ok = false;
                    why = "按需页增量与页字节账不符";
                }
            }
            info = "非分页 4096 全量=" + std::to_string(mib(fullBytes)) + " MiB; paged open(4096)=" +
                   std::to_string(mib(openBytes)) + " MiB; paged 用 512 token=" +
                   std::to_string(mib(usedBytes)) + " MiB（页 " + std::to_string(ps.kv_pages) +
                   " kv + " + std::to_string(ps.idx_pages) + " idx）";
        }
        engine::release_qwen4exp_session(fx.pool, &P);
    }
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "释放后池未回到基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A5. 离线：paged + fork 共享页 + branch/discard(Kv|Indexer|Sample)（评审 B1 处方）
// ---------------------------------------------------------------------------

void testOfflineTxnForkDiscard(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "pages_offline_txn_fork_discard";
    EnvGuard g1("QWEN4EXP_PAGED", "1");
    EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
    bool ok = true;
    bool acctOk = true;
    std::string acctWhy;
    std::string why;
    std::string info;
    const std::vector<int> attns = attnLayers(plan);
    const auto& hp = plan.hparams();
    const std::uint32_t hd = static_cast<std::uint32_t>(hp.head_dim);
    const std::uint32_t nkv = static_cast<std::uint32_t>(hp.n_head_kv);
    const std::uint32_t idxDim = static_cast<std::uint32_t>(hp.indexer_key_length);
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };

    Qwen4expSession A, B, C;
    // 写 [p0,p1) 的行（KV 每 slice 每行 = kvVal；indexer 行 = idxByte 字节）。
    auto writeRows = [&](Qwen4expSession& s, std::uint32_t p0, std::uint32_t p1, float kvVal,
                         std::uint8_t idxByte) -> bool {
        const std::uint32_t P = s.page_tokens;
        for (int il : attns) {
            for (std::uint32_t pos = p0; pos < p1; ++pos) {
                const std::uint32_t pgIdx = pos / P;
                const std::uint32_t row = pos % P;
                Qwen4expPagePtr pg;
                engine::HybridStatus r = engine::qwen4exp_paged_writable_page(
                    fx.pool, plan, s, il, false, pgIdx, &pg);
                if (!r.ok()) {
                    fail("kv page: " + r.message);
                    return false;
                }
                auto* kv = static_cast<float*>(pg->cpu);
                for (std::uint32_t sl = 0; sl < 2 * nkv; ++sl) {
                    float* dst = kv + (static_cast<std::size_t>(sl) * P + row) * hd;
                    for (std::uint32_t d = 0; d < hd; ++d) dst[d] = kvVal;
                }
                r = engine::qwen4exp_paged_writable_page(fx.pool, plan, s, il, true, pgIdx, &pg);
                if (!r.ok()) {
                    fail("idx page: " + r.message);
                    return false;
                }
                std::memset(static_cast<float*>(pg->cpu) + static_cast<std::size_t>(row) * idxDim,
                            idxByte, static_cast<std::size_t>(idxDim) * sizeof(float));
            }
        }
        return true;
    };
    auto kvRowValue = [&](const Qwen4expSession& s, int il, std::uint32_t pos,
                          std::uint32_t slice) -> float {
        const Qwen4expPagePtr& pg =
            s.kv_pages[static_cast<std::size_t>(il)][pos / s.page_tokens];
        if (!pg) return 0.0f;
        return static_cast<const float*>(pg->cpu)[
            (static_cast<std::size_t>(slice) * s.page_tokens + pos % s.page_tokens) * hd];
    };
    auto idxRowByte = [&](const Qwen4expSession& s, int il, std::uint32_t pos) -> std::uint8_t {
        const Qwen4expPagePtr& pg =
            s.idx_pages[static_cast<std::size_t>(il)][pos / s.page_tokens];
        if (!pg) return 0;
        return static_cast<const std::uint8_t*>(pg->cpu)[
            static_cast<std::size_t>(pos % s.page_tokens) * idxDim * sizeof(float)];
    };

    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 256, A);
    if (!st.ok()) {
        report(name, false, "open A: " + st.message);
        return;
    }
    if (ok) writeRows(A, 0, 40, 0.5f, 0x3C);
    A.position = 40;
    A.tokens_seen.assign(40, 3);
    std::vector<PageSnap> snapA0;
    if (ok) snapshotPages(A, snapA0);

    // fork A->B（共享页）；B branch(Kv|Indexer|Sample)@40 → 跨 2 页推进到 76 → discard。
    if (ok) {
        st = engine::open_qwen4exp_session(fx.pool, plan, 256, B);
        if (!st.ok()) fail("open B: " + st.message);
    }
    if (ok) {
        st = engine::fork_qwen4exp_session(fx.pool, plan, A, B);
        if (!st.ok()) fail("fork A->B: " + st.message);
    }
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, plan, B,
                                             engine::kQwen4expStateKv |
                                                 engine::kQwen4expStateIndexer |
                                                 engine::kQwen4expStateSample);
        if (!st.ok()) fail("branch B: " + st.message);
    }
    if (ok) {
        writeRows(B, 40, 76, 0.25f, 0x11);
        B.position = 76;
        B.tokens_seen.resize(76, 5);
        B.txn.kv_high_water = 76;
        B.txn.idx_high_water = 76;
    }
    // 推进后：A 的页未被改动；B 的页 1/2 上 KV 与 indexer 同私有。
    if (ok) {
        std::string w;
        if (!pagesEqualSnap(A, snapA0, w)) fail("B 推进后 A 页被改: " + w);
        if (!pagedPairingOk(plan, B, w)) fail("B 推进后配对破坏: " + w);
    }
    if (ok) {
        st = engine::discard_qwen4exp_session(fx.pool, plan, B,
                                              engine::kQwen4expStateKv |
                                                  engine::kQwen4expStateIndexer |
                                                  engine::kQwen4expStateSample);
        if (!st.ok()) fail("discard B: " + st.message);
    }
    // (a) fork 源 A 各页逐位不变；(c) 两表配对 + [40,76) 清零 + [0,40) 保留。
    if (ok) {
        std::string w;
        if (!pagesEqualSnap(A, snapA0, w)) fail("discard 后 fork 源 A 页变化: " + w);
        if (!pagedPairingOk(plan, B, w)) fail("discard 后配对破坏: " + w);
        if (B.position != 40 || B.tokens_seen.size() != 40) {
            fail("discard 后 Sample 未回到 40");
        }
        if (B.txn.kv_high_water != 40 || B.txn.idx_high_water != 40) {
            acctOk = false;
            acctWhy = "discard 后 txn 记账（high_water）未回到分支点: kv=" +
                      std::to_string(B.txn.kv_high_water) + " idx=" +
                      std::to_string(B.txn.idx_high_water);
        }
        for (int il : attns) {
            for (std::uint32_t pos : {0u, 31u, 32u, 39u, 40u, 47u, 63u, 64u, 75u, 76u}) {
                const bool kept = pos < 40;
                const bool inAdv = pos >= 40 && pos < 76;
                const float wantKv = kept ? 0.5f : 0.0f;
                const std::uint8_t wantIdx = kept ? 0x3C : 0x00;
                if (inAdv && (kvRowValue(B, il, pos, 0) != wantKv ||
                              kvRowValue(B, il, pos, nkv) != wantKv ||
                              idxRowByte(B, il, pos) != wantIdx)) {
                    fail("discard 后分支行未清零 il=" + std::to_string(il) +
                         " pos=" + std::to_string(pos));
                    break;
                }
                if (kept && (kvRowValue(B, il, pos, 0) != wantKv ||
                             kvRowValue(B, il, pos, nkv) != wantKv ||
                             idxRowByte(B, il, pos) != wantIdx)) {
                    fail("discard 误清前缀 il=" + std::to_string(il) +
                         " pos=" + std::to_string(pos));
                    break;
                }
                if (kvRowValue(B, il, pos, 0) != kvRowValue(A, il, pos, 0) ||
                    kvRowValue(B, il, pos, nkv) != kvRowValue(A, il, pos, nkv) ||
                    idxRowByte(B, il, pos) != idxRowByte(A, il, pos)) {
                    // A 在 [40,76) 无页（视为 0）；B 应已清零对齐。
                    fail("discard 后 B 行与 A 行不一致 il=" + std::to_string(il) +
                         " pos=" + std::to_string(pos));
                    break;
                }
            }
            if (!ok) break;
        }
    }
    // (b) 离线等价：同一时刻 A、B 从 pos=40 写同一批行（40..55），两表逐位一致。
    if (ok) {
        writeRows(A, 40, 56, 0.125f, 0x55);
        writeRows(B, 40, 56, 0.125f, 0x55);
        A.position = 56;
        B.position = 56;
        A.tokens_seen.resize(56, 8);
        B.tokens_seen.resize(56, 8);
        for (int il : attns) {
            for (std::uint32_t pos = 0; pos < 56; ++pos) {
                if (kvRowValue(A, il, pos, 0) != kvRowValue(B, il, pos, 0) ||
                    kvRowValue(A, il, pos, nkv) != kvRowValue(B, il, pos, nkv) ||
                    idxRowByte(A, il, pos) != idxRowByte(B, il, pos)) {
                    fail("discard 后续写 A/B 行不逐位一致 il=" + std::to_string(il) +
                         " pos=" + std::to_string(pos));
                    break;
                }
            }
            if (!ok) break;
        }
        if (ok) {
            std::string w;
            if (!pagedPairingOk(plan, A, w) || !pagedPairingOk(plan, B, w)) {
                fail("续写后配对破坏: " + w);
            }
        }
    }
    // (d) 直接命中 discard 的 COW 分支：B fork 出 C 共享页后，B 在共享页区间上
    //     discard → 共享页先 COW（KV 与 indexer 一起变私有），C 逐字节不变。
    if (ok) {
        st = engine::open_qwen4exp_session(fx.pool, plan, 256, C);
        if (!st.ok()) fail("open C: " + st.message);
    }
    if (ok) {
        st = engine::fork_qwen4exp_session(fx.pool, plan, B, C);
        if (!st.ok()) fail("fork B->C: " + st.message);
    }
    std::vector<PageSnap> snapC;
    if (ok) snapshotPages(C, snapC);
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, plan, B,
                                             engine::kQwen4expStateKv |
                                                 engine::kQwen4expStateIndexer |
                                                 engine::kQwen4expStateSample);
        if (!st.ok()) fail("branch B(2): " + st.message);
    }
    if (ok) {
        // 区间 [56,60) 落在与 C 共享的页 1 上（离线构造：分支点 56，直接写 high_water）。
        B.txn.kv_high_water = 60;
        B.txn.idx_high_water = 60;
        std::vector<Qwen4expPagePtr> kvBefore, ixBefore;
        for (int il : attns) {
            kvBefore.push_back(B.kv_pages[static_cast<std::size_t>(il)][1]);
            ixBefore.push_back(B.idx_pages[static_cast<std::size_t>(il)][1]);
        }
        st = engine::discard_qwen4exp_session(fx.pool, plan, B,
                                              engine::kQwen4expStateKv |
                                                  engine::kQwen4expStateIndexer |
                                                  engine::kQwen4expStateSample);
        if (!st.ok()) fail("discard B(2): " + st.message);
        if (ok) {
            std::string w;
            if (!pagesEqualSnap(C, snapC, w)) fail("discard COW 后 C 页被改: " + w);
            if (B.position != 56) fail("discard(2) 后 Sample 未回到分支点 56");
            if (B.txn.kv_high_water != 56 || B.txn.idx_high_water != 56) {
                acctOk = false;
                acctWhy = "discard(2) 后 txn 记账（high_water）未回到分支点 56: kv=" +
                          std::to_string(B.txn.kv_high_water) + " idx=" +
                          std::to_string(B.txn.idx_high_water);
            }
            for (std::size_t k = 0; k < attns.size(); ++k) {
                const std::size_t li = static_cast<std::size_t>(attns[k]);
                const Qwen4expPagePtr kvAfter = B.kv_pages[li][1];
                const Qwen4expPagePtr ixAfter = B.idx_pages[li][1];
                if (kvAfter.get() == kvBefore[k].get() || ixAfter.get() == ixBefore[k].get()) {
                    fail("discard 未对共享页做 COW（KV/indexer 应一起换新页）layer=" +
                         std::to_string(attns[k]));
                    break;
                }
                if (kvAfter.use_count() != 2 || ixAfter.use_count() != 2) {  // 页表项 + 局部变量
                    fail("discard COW 后页应为本会话私有（页表项 + 局部 = 2 refs，实为 kv=" +
                         std::to_string(kvAfter.use_count()) + " idx=" +
                         std::to_string(ixAfter.use_count()) + "）");
                    break;
                }
                // B 的新页与 C 的旧页内容逐位相同（区间行为零：共享页不变式）。
                if (std::memcmp(kvAfter->cpu, kvBefore[k]->cpu,
                                static_cast<std::size_t>(kvAfter->bytes)) != 0 ||
                    std::memcmp(ixAfter->cpu, ixBefore[k]->cpu,
                                static_cast<std::size_t>(ixAfter->bytes)) != 0) {
                    fail("discard COW 出的页与共享页内容不一致 layer=" + std::to_string(attns[k]));
                    break;
                }
            }
            if (ok && !pagedPairingOk(plan, B, w)) fail("discard COW 后配对破坏: " + w);
        }
    }
    engine::release_qwen4exp_session(fx.pool, &C);
    engine::release_qwen4exp_session(fx.pool, &B);
    engine::release_qwen4exp_session(fx.pool, &A);
    if (ok && fx.pool.stats().liveBytes != baseLive) fail("释放后池未回到基线");
    if (ok) info = "paged fork+共享页 branch(Kv|Indexer|Sample)→跨 2 页推进→discard：源页逐位不变、KV/indexer 页配对、[p,hw) 清零/前缀保留、续写 A/B 逐位一致；共享页 discard 走 COW 成对";
    report(name, ok && acctOk, ok ? acctWhy : why, info);
}

// ---------------------------------------------------------------------------
// A6. 离线：paged clear 事务化（评审 N1——分配失败注入：不留半清空态）
// ---------------------------------------------------------------------------

void testOfflineClearAtomic(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "pages_offline_clear_atomic";
    EnvGuard g1("QWEN4EXP_PAGED", "1");
    EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::vector<int> attns = attnLayers(plan);
    const auto& hp = plan.hparams();
    const std::uint32_t hd = static_cast<std::uint32_t>(hp.head_dim);
    const std::uint32_t nkv = static_cast<std::uint32_t>(hp.n_head_kv);
    const std::uint32_t idxDim = static_cast<std::uint32_t>(hp.indexer_key_length);
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    Qwen4expSession S;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 256, S);
    if (!st.ok()) {
        report(name, false, "open S: " + st.message);
        return;
    }
    // 写 [0,72)（页 0/1/2）并开一个活动分支（Kv|Indexer|Sample）：clear 失败时
    // 这些状态都必须原样保留。
    for (int il : attns) {
        for (std::uint32_t pos = 0; pos < 72 && ok; ++pos) {
            Qwen4expPagePtr pg;
            st = engine::qwen4exp_paged_writable_page(fx.pool, plan, S, il, false, pos / 32, &pg);
            if (!st.ok()) {
                fail("write kv: " + st.message);
                break;
            }
            auto* kv = static_cast<float*>(pg->cpu);
            for (std::uint32_t sl = 0; sl < 2 * nkv; ++sl) {
                kv[(static_cast<std::size_t>(sl) * 32 + pos % 32) * hd] = 0.75f;
            }
            st = engine::qwen4exp_paged_writable_page(fx.pool, plan, S, il, true, pos / 32, &pg);
            if (!st.ok()) {
                fail("write idx: " + st.message);
                break;
            }
            std::memset(static_cast<float*>(pg->cpu) +
                            static_cast<std::size_t>(pos % 32) * idxDim,
                        0x66, static_cast<std::size_t>(idxDim) * sizeof(float));
        }
        if (!ok) break;
    }
    S.position = 72;
    S.tokens_seen.assign(72, 4);
    if (ok) {
        st = engine::branch_qwen4exp_session(fx.pool, plan, S,
                                             engine::kQwen4expStateKv |
                                                 engine::kQwen4expStateIndexer |
                                                 engine::kQwen4expStateSample);
        if (!st.ok()) fail("branch: " + st.message);
    }
    std::vector<PageSnap> snapBefore;
    engine::Qwen4expPageStats statsBefore;
    if (ok) {
        snapshotPages(S, snapBefore);
        engine::qwen4exp_session_page_stats(S, &statsBefore);
        const std::uint64_t liveBefore = fx.pool.stats().liveBytes;
        const std::uint64_t align = fx.pool.usableAlignment();
        const std::uint64_t allow = (S.kv_page_bytes + align - 1) / align * align;
        // 配额只够再分配 1 个 KV 页：clear 预分配第 1 层 kv 成功、第 1 层 idx 失败。
        fx.pool.setQuotaBytes(liveBefore + allow);
        st = engine::clear_qwen4exp_session(fx.pool, S);
        fx.pool.setQuotaBytes(1ull << 60);  // 恢复近无限额
        if (st.ok()) {
            fail("配额不足时 clear 应失败（注入点未触发？）");
        } else {
            std::string w;
            engine::Qwen4expPageStats statsAfter;
            engine::qwen4exp_session_page_stats(S, &statsAfter);
            if (!pagesEqualSnap(S, snapBefore, w)) {
                fail("clear 失败后页内容/页表被改: " + w);
            } else if (statsAfter.kv_pages != statsBefore.kv_pages ||
                       statsAfter.idx_pages != statsBefore.idx_pages ||
                       statsAfter.shared_pages != statsBefore.shared_pages ||
                       statsAfter.live_bytes != statsBefore.live_bytes) {
                fail("clear 失败后 page_stats 变化");
            } else if (S.position != 72 || S.tokens_seen.size() != 72) {
                fail("clear 失败后 position/tokens_seen 未保持原值");
            } else if (S.txn.mask != (engine::kQwen4expStateKv | engine::kQwen4expStateIndexer |
                                      engine::kQwen4expStateSample)) {
                fail("clear 失败后活动分支 txn 被改");
            } else if (fx.pool.stats().liveBytes != liveBefore) {
                fail("clear 失败后池 liveBytes 未回到失败前（部分预分配页未归还）: " +
                     std::to_string(fx.pool.stats().liveBytes) + " vs " +
                     std::to_string(liveBefore));
            } else {
                // 重试 clear（额度恢复）应完整成功。
                st = engine::clear_qwen4exp_session(fx.pool, S);
                if (!st.ok()) {
                    fail("重试 clear 失败: " + st.message);
                } else {
                    engine::Qwen4expPageStats ps;
                    engine::qwen4exp_session_page_stats(S, &ps);
                    if (S.position != 0 || !S.tokens_seen.empty() || S.txn.mask != 0) {
                        fail("clear 成功后 position/tokens_seen/txn 未复位");
                    } else if (ps.kv_pages != attns.size() || ps.idx_pages != attns.size() ||
                               ps.shared_pages != 0) {
                        fail("clear 成功后页表应只剩每层页 0");
                    } else {
                        std::string w2;
                        std::vector<PageSnap> snapAfter;
                        snapshotPages(S, snapAfter);
                        if (snapAfter.size() != 2 * attns.size()) {
                            fail("clear 成功后应只有每层页 0（快照条数不符）");
                        } else {
                            for (const PageSnap& psn : snapAfter) {
                                for (std::uint8_t b : psn.bytes) {
                                    if (b != 0) {
                                        fail("clear 成功后页 0 未清零");
                                        break;
                                    }
                                }
                                if (!ok) break;
                            }
                        }
                        (void)w2;
                    }
                }
            }
        }
    }
    engine::release_qwen4exp_session(fx.pool, &S);
    if (ok && fx.pool.stats().liveBytes != baseLive) fail("释放后池未回到基线");
    if (ok) info = "配额注入使 clear 预分配第 1 层 idx 失败：返回错误且页/位置/txn/池 live 全保持；恢复额度后重试 clear 完整成功";
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// B. GPU 合成：paged 内核 vs 既有内核逐位
// ---------------------------------------------------------------------------

float detFloat(std::uint64_t i) {
    return static_cast<float>(std::sin(static_cast<double>(i) * 0.37) +
                              0.1 * std::cos(static_cast<double>(i) * 1.3));
}

void testKernelBitwise(Fx& fx) {
    const std::string name = "pages_kernel_bitwise";
    if (!fx.device.available()) {
        skip(name, "设备不可用");
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    TBufs tb(fx.pool);
    const std::uint32_t nh = 4, nkv = 2, hd = 8, maxCtx = 128, P = 32;
    const std::uint32_t pos = 70;
    const float scale = 1.0f / 16.0f;
    const std::vector<std::uint32_t> cells = {70, 3, 35, 12, 68, 0,  31, 32, 64, 1, 47, 33,
                                             63, 17, 50, 2,  30, 29, 6,  65, 66, 67, 69, 40};
    const std::uint32_t width = static_cast<std::uint32_t>(cells.size());

    Buf kvFull, q, kIn, vIn, topk, outRef, outP1, outP2, state, pooledOrig, pooledPaged,
        kRaw, kvFull2;
    const auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    bool allocOk = tb.allocFloats(2ull * nkv * maxCtx * hd, kvFull, why) &&
                   tb.allocFloats(1ull * nh * hd, q, why) &&
                   tb.allocFloats(1ull * nkv * hd, kIn, why) &&
                   tb.allocFloats(1ull * nkv * hd, vIn, why) &&
                   tb.allocBytes(width * sizeof(std::uint32_t), topk, why) &&
                   tb.allocFloats(static_cast<std::uint64_t>(nh) * hd, outRef, why) &&
                   tb.allocFloats(static_cast<std::uint64_t>(nh) * hd, outP1, why) &&
                   tb.allocFloats(static_cast<std::uint64_t>(nh) * hd, outP2, why) &&
                   tb.allocFloats(3ull * static_cast<std::uint64_t>(nh) * hd, state, why) &&
                   tb.allocFloats(17ull * 8, pooledOrig, why) &&
                   tb.allocFloats(17ull * 8, pooledPaged, why) &&
                   tb.allocFloats(70ull * 8, kRaw, why) &&
                   tb.allocFloats(2ull * nkv * maxCtx * hd, kvFull2, why);
    if (!allocOk) {
        report(name, false, "alloc: " + why);
        return;
    }
    // 填合成数据。
    {
        auto* kv = static_cast<float*>(kvFull.ptr);
        for (std::uint64_t i = 0; i < 2ull * nkv * maxCtx * hd; ++i) kv[i] = detFloat(i + 1);
        std::memcpy(kvFull2.ptr, kvFull.ptr, static_cast<std::size_t>(kvFull.bytes));
        auto* qp = static_cast<float*>(q.ptr);
        for (std::uint32_t i = 0; i < nh * hd; ++i) qp[i] = detFloat(100000 + i);
        auto* kp = static_cast<float*>(kIn.ptr);
        auto* vp = static_cast<float*>(vIn.ptr);
        for (std::uint32_t i = 0; i < nkv * hd; ++i) {
            kp[i] = detFloat(200000 + i);
            vp[i] = detFloat(300000 + i);
        }
        auto* tp = static_cast<std::uint32_t*>(topk.ptr);
        for (std::uint32_t i = 0; i < width; ++i) tp[i] = cells[i];
        for (std::uint64_t i = 0; i < 70ull * 8; ++i) static_cast<float*>(kRaw.ptr)[i] = detFloat(400000 + i);
    }

    // 1) decode：既有内核。
    rt::Status rs = rt::attention_qsa_decode(fx.cache, fx.queues, q.id, kvFull.id, topk.id,
                                             outRef.id, nh, nkv, hd, maxCtx, pos, width, scale,
                                             "j01.pages");
    if (rs.code != rt::Status::Code::Ok) fail("attention_qsa_decode: " + rs.message);

    // 2) paged decode 单段（row_stride=max_ctx、page_base=0）== 既有内核。
    if (ok) {
        rs = rt::attention_qsa_decode_paged(
            fx.cache, fx.queues, q.id, kvFull.id, topk.id, outP1.id, state.id, nh, nkv, hd, maxCtx,
            0, pos, 0, width, width, rt::kAttentionQsaPagedFirst | rt::kAttentionQsaPagedLast,
            scale, "j01.pages");
        if (rs.code != rt::Status::Code::Ok) {
            fail("attention_qsa_decode_paged(max_ctx): " + rs.message);
        } else if (std::memcmp(outRef.ptr, outP1.ptr, outRef.bytes) != 0) {
            fail("row_stride=max_ctx 的 paged 内核与既有 decode 不逐位一致");
        }
    }

    // 3) paged decode 跨页（P=32）：按 top_k 原始顺序把连续同页项切成段逐段累加。
    if (ok) {
        std::vector<Buf> pages(3);
        for (int pg = 0; pg < 3; ++pg) {
            if (!tb.allocFloats(2ull * nkv * P * hd, pages[static_cast<std::size_t>(pg)], why)) {
                fail("alloc kv page: " + why);
                break;
            }
            auto* dst = static_cast<float*>(pages[static_cast<std::size_t>(pg)].ptr);
            const auto* src = static_cast<const float*>(kvFull.ptr);
            for (std::uint32_t sl = 0; sl < 2 * nkv; ++sl) {
                for (std::uint32_t r = 0; r < P; ++r) {
                    std::memcpy(dst + (static_cast<std::size_t>(sl) * P + r) * hd,
                                src + (static_cast<std::size_t>(sl) * maxCtx + pg * P + r) * hd,
                                hd * sizeof(float));
                }
            }
        }
        if (ok) {
            // 重复 32 轮：段间状态经 state 缓冲转存不得有跨线程竞争（每轮逐位==outRef）。
            std::uint32_t runs = 0;
            for (int rep = 0; ok && rep < 32; ++rep) {
                std::memset(outP2.ptr, 0xA5, static_cast<std::size_t>(outP2.bytes));
                std::uint32_t i = 0;
                runs = 0;
                while (i < width) {
                    const std::uint32_t pg = cells[i] / P;
                    std::uint32_t j = i + 1;
                    while (j < width && cells[j] / P == pg) ++j;
                    std::uint32_t flags = 0;
                    if (i == 0) flags |= rt::kAttentionQsaPagedFirst;
                    if (j == width) flags |= rt::kAttentionQsaPagedLast;
                    rs = rt::attention_qsa_decode_paged(
                        fx.cache, fx.queues, q.id, pages[pg].id, topk.id, outP2.id, state.id, nh,
                        nkv, hd, P, pg * P, pos, i, j - i, width, flags, scale, "j01.pages");
                    if (rs.code != rt::Status::Code::Ok) {
                        fail("decode_paged 跨页段失败: " + rs.message);
                        break;
                    }
                    ++runs;
                    i = j;
                }
                if (ok && runs < 2) fail("跨页测试应切成多段（runs=" + std::to_string(runs) + "）");
                if (ok && std::memcmp(outRef.ptr, outP2.ptr, outRef.bytes) != 0) {
                    fail("跨页 paged decode 与既有 decode 不逐位一致（rep=" +
                         std::to_string(rep) + "）");
                }
            }
            if (ok) info = "decode 跨页 runs=" + std::to_string(runs) + " ×32 轮逐位一致";
        }
    }

    // 4) prefill（seq_len=1）：paged vs 既有 attention_qsa_prefill（写 KV 行 + 输出逐位）。
    if (ok) {
        // 重新装填 kvFull2（原值）与 seq_len=1 的 kvFull 一致用于原内核。
        Buf outRefPF, outPFPaged;
        if (!tb.allocFloats(static_cast<std::uint64_t>(nh) * hd, outRefPF, why) ||
            !tb.allocFloats(static_cast<std::uint64_t>(nh) * hd, outPFPaged, why)) {
            fail("alloc prefill out: " + why);
        }
        Buf kvOrig, kvPagedFull;
        if (ok && (!tb.allocFloats(2ull * nkv * maxCtx * hd, kvOrig, why) ||
                   !tb.allocFloats(2ull * nkv * maxCtx * hd, kvPagedFull, why))) {
            fail("alloc prefill kv: " + why);
        }
        std::vector<Buf> pages(3);
        for (int pg = 0; ok && pg < 3; ++pg) {
            if (!tb.allocFloats(2ull * nkv * P * hd, pages[static_cast<std::size_t>(pg)], why)) {
                fail("alloc prefill page: " + why);
            }
        }
        if (ok) {
            std::memcpy(kvOrig.ptr, kvFull.ptr, static_cast<std::size_t>(kvOrig.bytes));
            std::memcpy(kvPagedFull.ptr, kvFull.ptr, static_cast<std::size_t>(kvPagedFull.bytes));
            std::memset(outRefPF.ptr, 0, static_cast<std::size_t>(outRefPF.bytes));
            std::memset(outPFPaged.ptr, 0, static_cast<std::size_t>(outPFPaged.bytes));
            std::memset(state.ptr, 0, static_cast<std::size_t>(state.bytes));
            // 页内容 = 写 KV 行前的初值。
            for (int pg = 0; pg < 3; ++pg) {
                auto* dst = static_cast<float*>(pages[static_cast<std::size_t>(pg)].ptr);
                const auto* src = static_cast<const float*>(kvPagedFull.ptr);
                for (std::uint32_t sl = 0; sl < 2 * nkv; ++sl) {
                    for (std::uint32_t r = 0; r < P; ++r) {
                        std::memcpy(dst + (static_cast<std::size_t>(sl) * P + r) * hd,
                                    src + (static_cast<std::size_t>(sl) * maxCtx + pg * P + r) * hd,
                                    hd * sizeof(float));
                    }
                }
            }
            rs = rt::attention_qsa_prefill(fx.cache, fx.queues, q.id, kIn.id, vIn.id, kvOrig.id,
                                           topk.id, outRefPF.id, nh, nkv, hd, maxCtx, pos, 1,
                                           width, scale, "j01.pages");
            if (rs.code != rt::Status::Code::Ok) fail("attention_qsa_prefill: " + rs.message);
        }
        if (ok) {
            std::uint32_t i = 0;
            while (i < width) {
                const std::uint32_t pg = cells[i] / P;
                std::uint32_t j = i + 1;
                while (j < width && cells[j] / P == pg) ++j;
                std::uint32_t flags = 0;
                if (i == 0) flags |= rt::kAttentionQsaPagedFirst;
                if (j == width) flags |= rt::kAttentionQsaPagedLast;
                if (i == 0) {
                    rs = rt::attention_qsa_prefill_paged(
                        fx.cache, fx.queues, q.id, kIn.id, vIn.id, pages[pg].id, topk.id,
                        outPFPaged.id, state.id, nh, nkv, hd, P, pg * P, pos, i, j - i, width,
                        flags, scale, "j01.pages");
                } else {
                    rs = rt::attention_qsa_decode_paged(
                        fx.cache, fx.queues, q.id, pages[pg].id, topk.id, outPFPaged.id, state.id,
                        nh, nkv, hd, P, pg * P, pos, i, j - i, width, flags, scale, "j01.pages");
                }
                if (rs.code != rt::Status::Code::Ok) {
                    fail("prefill_paged 失败: " + rs.message);
                    break;
                }
                i = j;
            }
        }
        if (ok) {
            if (std::memcmp(outRefPF.ptr, outPFPaged.ptr, outRefPF.bytes) != 0) {
                fail("prefill_paged 输出与既有 prefill 不逐位一致");
            }
            // 写回 KV 行比较：kvOrig 的 (h, pos) 行 == 页 (pos%P) 行。
            const auto* origK = static_cast<const float*>(kvOrig.ptr);
            const auto* origV = static_cast<const float*>(kvOrig.ptr);
            const std::uint32_t pg = pos / P;
            const std::uint32_t row = pos % P;
            const auto* pgp = static_cast<const float*>(pages[pg].ptr);
            for (std::uint32_t h = 0; h < nkv; ++h) {
                if (std::memcmp(origK + (static_cast<std::size_t>(h) * maxCtx + pos) * hd,
                                pgp + (static_cast<std::size_t>(h) * P + row) * hd,
                                hd * sizeof(float)) != 0 ||
                    std::memcmp(origV + (static_cast<std::size_t>(nkv + h) * maxCtx + pos) * hd,
                                pgp + (static_cast<std::size_t>(nkv + h) * P + row) * hd,
                                hd * sizeof(float)) != 0) {
                    fail("prefill_paged 写回 KV 行与既有 prefill 不逐位一致");
                    break;
                }
            }
        }
    }

    // 5) qsa_pool_paged vs qsa_pool（70 行、ratio=4 → 17 块，跨 3 页）。
    if (ok) {
        rs = rt::qsa_pool(fx.cache, fx.queues, kRaw.id, pooledOrig.id, 8, 70, 4, "j01.pages");
        if (rs.code != rt::Status::Code::Ok) fail("qsa_pool: " + rs.message);
        std::uint64_t blocksPerPage = P / 4;
        for (std::uint32_t pg = 0; ok && pg < 3; ++pg) {
            const std::uint32_t rows = (pg == 2) ? (70 - 2 * P) : P;
            const std::uint32_t blocksHere = rows / 4;
            Buf page;
            if (!tb.allocFloats(static_cast<std::uint64_t>(P) * 8, page, why)) {
                fail("alloc pool page: " + why);
                break;
            }
            std::memcpy(page.ptr,
                        static_cast<const float*>(kRaw.ptr) + static_cast<std::size_t>(pg) * P * 8,
                        static_cast<std::size_t>(rows) * 8 * sizeof(float));
            rs = rt::qsa_pool_paged(fx.cache, fx.queues, page.id, pooledPaged.id, 8, 4, blocksHere,
                                    pg * static_cast<std::uint32_t>(blocksPerPage), "j01.pages");
            if (rs.code != rt::Status::Code::Ok) {
                fail("qsa_pool_paged: " + rs.message);
                break;
            }
        }
        if (ok && std::memcmp(pooledOrig.ptr, pooledPaged.ptr, pooledOrig.bytes) != 0) {
            fail("qsa_pool_paged 与 qsa_pool 不逐位一致");
        }
    }

    // 6) 非法参数拒收。
    if (ok) {
        // kv_write row >= row_stride。
        rs = rt::attention_qsa_kv_write_paged(fx.cache, fx.queues, kIn.id, vIn.id, kvFull.id,
                                              nkv, hd, P, P, "j01.pages");
        if (rs.code != rt::Status::Code::InvalidArgument) fail("kv_write row>=row_stride 未拒收");
        // prefill_paged：pos 不在写入页内（页内行越界）拒收；decode_paged page_base>pos 拒收。
        Buf page0;
        if (ok && tb.allocFloats(2ull * nkv * P * hd, page0, why)) {
            rs = rt::attention_qsa_prefill_paged(
                fx.cache, fx.queues, q.id, kIn.id, vIn.id, page0.id, topk.id, outP1.id, state.id,
                nh, nkv, hd, P, 0, 70, 0, 1, 1,
                rt::kAttentionQsaPagedFirst | rt::kAttentionQsaPagedLast, scale, "j01.pages");
            if (rs.code != rt::Status::Code::InvalidArgument) {
                fail("prefill_paged pos 超出页范围未拒收");
            }
            rs = rt::attention_qsa_decode_paged(
                fx.cache, fx.queues, q.id, page0.id, topk.id, outP1.id, state.id, nh, nkv, hd,
                P, 64, 10, 0, 1, 1, rt::kAttentionQsaPagedFirst | rt::kAttentionQsaPagedLast,
                scale, "j01.pages");
            if (rs.code != rt::Status::Code::InvalidArgument) {
                fail("decode_paged page_base>pos 未拒收");
            }
            // qsa_pool_paged n_blocks=0。
            rs = rt::qsa_pool_paged(fx.cache, fx.queues, page0.id, pooledPaged.id, 8, 4, 0, 0,
                                    "j01.pages");
            if (rs.code != rt::Status::Code::InvalidArgument) {
                fail("qsa_pool_paged n_blocks=0 未拒收");
            }
            // 缓冲不 distinct。
            rs = rt::attention_qsa_decode_paged(
                fx.cache, fx.queues, q.id, page0.id, topk.id, outP1.id, outP1.id, nh, nkv, hd,
                P, 0, 10, 0, 1, 1, rt::kAttentionQsaPagedFirst | rt::kAttentionQsaPagedLast,
                scale, "j01.pages");
            if (rs.code != rt::Status::Code::InvalidArgument) {
                fail("decode_paged state==out 未拒收");
            }
        }
    }
    tb.releaseAll();
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// C. 真实主模型：paged vs 非 paged 逐位 / 跨页 / 切块 / fork COW
// ---------------------------------------------------------------------------

struct RealCtx {
    Fx fx;
    Qwen4expPlan plan;
    engine::Qwen4expWeights weights;
    tok::Tokenizer tokenizer;
    bool tokOk = false;
};

bool loadReal(RealCtx& rc, std::string& why) {
    const std::string specPath = resolveSpecPath();
    const std::string modelDir = resolveModelDir();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        why = "spec.json 不存在: " + specPath;
        return false;
    }
    if (!std::filesystem::is_directory(modelDir, ec) || ec) {
        why = "模型目录不存在: " + modelDir;
        return false;
    }
    if (!rc.fx.device.available()) {
        why = "设备不可用";
        return false;
    }
    Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, rc.plan);
    if (!pst.ok()) {
        why = "spec 加载失败: " + pst.message;
        return false;
    }
    const auto& hp = rc.plan.hparams();
    std::string tokErr;
    for (const auto& shard : hp.shards) {
        const std::string path = (std::filesystem::path(modelDir) / shard.name).string();
        if (tok::Tokenizer::loadFromGguf(path, rc.tokenizer, &tokErr)) {
            rc.tokOk = true;
            break;
        }
    }
    if (!rc.tokOk) {
        why = "tokenizer 加载失败: " + tokErr;
        return false;
    }
    engine::HybridStatus st =
        engine::load_qwen4exp_weights(rc.fx.pool, rc.plan, modelDir, rc.weights);
    if (!st.ok()) {
        why = "权重加载失败: " + st.message;
        return false;
    }
    return true;
}

std::vector<std::int32_t> makePrompt(const tok::Tokenizer& tok, std::size_t n) {
    std::string text;
    while (text.size() < 4000) {
        text += "The quick brown fox jumps over the lazy dog. ";
    }
    std::vector<std::int32_t> ids;
    std::string err;
    if (!tok.encode(text, ids, &err)) return {};
    if (ids.size() < n) return {};
    ids.resize(n);
    return ids;
}

// 比较 paged 会话的 KV/indexer 页内容与非分页会话整块缓冲的行 [0, pos) 逐位一致。
bool comparePagedWithFull(const RealCtx& rc, const Qwen4expSession& paged,
                          const Qwen4expSession& full, std::string& why) {
    const auto& hp = rc.plan.hparams();
    const std::uint32_t hd = static_cast<std::uint32_t>(hp.head_dim);
    const std::uint32_t nkv = static_cast<std::uint32_t>(hp.n_head_kv);
    const std::uint32_t idxDim = static_cast<std::uint32_t>(hp.indexer_key_length);
    const std::uint32_t P = paged.page_tokens;
    const std::uint32_t posEnd = paged.position;
    int checkedLayers = 0;
    for (int il = 0; il < rc.plan.layer_count(); ++il) {
        if (rc.plan.layer_kind(il) != Qwen4expLayerKind::Attn) continue;
        const std::size_t li = static_cast<std::size_t>(il);
        const auto* fullKv = static_cast<const float*>(full.kv_state_cpu[li]);
        const auto* fullIdx = static_cast<const float*>(full.indexer_cache_cpu[li]);
        for (std::uint32_t pos = 0; pos < posEnd; ++pos) {
            const std::uint32_t pgIdx = pos / P;
            const std::uint32_t row = pos % P;
            const Qwen4expPagePtr& kv = paged.kv_pages[li][pgIdx];
            const Qwen4expPagePtr& ix = paged.idx_pages[li][pgIdx];
            if (!kv || !ix) {
                why = "页缺失 layer=" + std::to_string(il) + " page=" + std::to_string(pgIdx);
                return false;
            }
            const auto* kvp = static_cast<const float*>(kv->cpu);
            for (std::uint32_t sl = 0; sl < 2 * nkv; ++sl) {
                if (std::memcmp(kvp + (static_cast<std::size_t>(sl) * P + row) * hd,
                                fullKv + (static_cast<std::size_t>(sl) * full.max_ctx + pos) * hd,
                                hd * sizeof(float)) != 0) {
                    why = "KV 不一致 layer=" + std::to_string(il) + " pos=" + std::to_string(pos) +
                          " slice=" + std::to_string(sl);
                    return false;
                }
            }
            if (std::memcmp(static_cast<const float*>(ix->cpu) +
                                static_cast<std::size_t>(row) * idxDim,
                            fullIdx + static_cast<std::size_t>(pos) * idxDim,
                            static_cast<std::size_t>(idxDim) * sizeof(float)) != 0) {
                why = "indexer 不一致 layer=" + std::to_string(il) + " pos=" + std::to_string(pos);
                return false;
            }
        }
        // 尾页未写行必须为 0；超出 ceil(pos/P) 的页不应分配。
        const std::uint32_t usedPages = (posEnd + P - 1) / P;
        for (std::uint32_t pg = 0; pg < usedPages; ++pg) {
            if (paged.kv_pages[li][pg] && paged.idx_pages[li][pg]) continue;
            why = "已用页缺失 layer=" + std::to_string(il) + " page=" + std::to_string(pg);
            return false;
        }
        for (std::uint32_t pg = usedPages; pg < paged.kv_pages[li].size(); ++pg) {
            if (paged.kv_pages[li][pg] || paged.idx_pages[li][pg]) {
                why = "未用页不应分配 layer=" + std::to_string(il) + " page=" + std::to_string(pg);
                return false;
            }
        }
        if (posEnd % P != 0) {
            const std::uint32_t pg = posEnd / P;
            const Qwen4expPagePtr& kv = paged.kv_pages[li][pg];
            const auto* kvp = static_cast<const float*>(kv->cpu);
            for (std::uint32_t sl = 0; sl < 2 * nkv; ++sl) {
                for (std::uint32_t r = posEnd % P; r < P; ++r) {
                    const float* rowp = kvp + (static_cast<std::size_t>(sl) * P + r) * hd;
                    for (std::uint32_t d = 0; d < hd; ++d) {
                        if (rowp[d] != 0.0f) {
                            why = "尾页未写行非 0 layer=" + std::to_string(il);
                            return false;
                        }
                    }
                }
            }
        }
        ++checkedLayers;
    }
    return checkedLayers > 0;
}

void testRealPagedEqualsUnpaged(RealCtx& rc) {
    const std::string name = "real_paged_equals_unpaged";
    const std::string name2 = "real_paged_boundary_split";
    const std::string name3 = "real_paged_state_bitwise";
    const auto& hp = rc.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::vector<std::int32_t> ids = makePrompt(rc.tokenizer, 100);
    if (ids.size() != 100) {
        report(name, false, "tokenizer 产出不足 100 token");
        report(name2, false, "tokenizer 产出不足 100 token");
        report(name3, false, "tokenizer 产出不足 100 token");
        return;
    }
    const std::uint32_t maxCtx = 256;
    TBufs tb(rc.fx.pool);
    std::string why;
    Buf logitsFull, logitsPaged, logitsChunk;
    if (!tb.allocFloats(100ull * vocab, logitsFull, why) ||
        !tb.allocFloats(100ull * vocab, logitsPaged, why) ||
        !tb.allocFloats(64ull * vocab, logitsChunk, why)) {
        report(name, false, "alloc logits: " + why);
        report(name2, false, "alloc logits: " + why);
        report(name3, false, "alloc logits: " + why);
        return;
    }
    Qwen4expSession full, paged, split;
    bool ok = true;
    std::string msg;
    {
        EnvGuard g1("QWEN4EXP_PAGED", nullptr);
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, full);
        if (!st.ok()) {
            ok = false;
            msg = "open full: " + st.message;
        } else {
            st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                                 rc.weights, full, ids.data(), 100, logitsFull.id);
            if (!st.ok()) {
                ok = false;
                msg = "full append 100: " + st.message;
            }
        }
    }
    if (ok) {
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        engine::HybridStatus st =
            engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, paged);
        if (!st.ok()) {
            ok = false;
            msg = "open paged: " + st.message;
        } else {
            st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                                 rc.weights, paged, ids.data(), 100, logitsPaged.id);
            if (!st.ok()) {
                ok = false;
                msg = "paged append 100: " + st.message;
            }
        }
    }
    if (ok) {
        const std::size_t n = 100ull * vocab;
        const auto* a = static_cast<const float*>(logitsFull.ptr);
        const auto* b = static_cast<const float*>(logitsPaged.ptr);
        if (std::memcmp(a, b, n * sizeof(float)) != 0) {
            std::size_t first = 0;
            std::size_t diffCount = 0;
            double maxAbs = 0.0;
            for (; first < n; ++first) {
                if (std::memcmp(&a[first], &b[first], sizeof(float)) != 0) break;
            }
            for (std::size_t i = first; i < n; ++i) {
                if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                    ++diffCount;
                    maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(a[i]) -
                                                        static_cast<double>(b[i])));
                }
            }
            char buf[220];
            std::snprintf(buf, sizeof(buf),
                          "first_idx=%zu (row=%zu col=%zu) diff=%zu max_abs=%.6g full=%.6g paged=%.6g",
                          first, first / vocab, first % vocab, diffCount, maxAbs,
                          static_cast<double>(a[first]), static_cast<double>(b[first]));
            ok = false;
            msg = std::string("T=100（跨 4 页）paged 与非 paged logits 不逐位一致 ") + buf;
        }
    }
    report(name, ok, msg,
           ok ? "T=100 跨 4 页（页 32）：paged 与非 paged 100×vocab logits memcmp==0" : "");

    // 状态逐位：paged 页行 vs 非分页整块（KV/indexer）。
    if (ok) {
        std::string w;
        const bool same = comparePagedWithFull(rc, paged, full, w);
        std::string m2 = same ? "" : ("状态不逐位: " + w);
        report(name3, same, m2, same ? "KV/indexer 行 [0,100) 逐位一致；尾页未写行为 0；未用页未分配" : "");
    } else {
        skip(name3, "前置 real_paged_equals_unpaged 失败");
    }

    // 页边界切块 [32,32,36] vs 整块 [100] 逐位（同 paged 路径）。
    bool ok2 = ok;
    std::string msg2 = msg;
    if (ok2) {
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        engine::HybridStatus st =
            engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, split);
        if (!st.ok()) {
            ok2 = false;
            msg2 = "open split: " + st.message;
        }
    }
    if (ok2) {
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        const std::uint32_t lens[3] = {32, 32, 36};
        std::uint32_t off = 0;
        for (int k = 0; k < 3; ++k) {
            engine::HybridStatus st = engine::append_qwen4exp_session(
                rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, split, ids.data() + off,
                lens[k], logitsChunk.id);
            if (!st.ok()) {
                ok2 = false;
                msg2 = "split append k=" + std::to_string(k) + ": " + st.message;
                break;
            }
            const auto* got = static_cast<const float*>(logitsChunk.ptr);
            const auto* want = static_cast<const float*>(logitsPaged.ptr) +
                               static_cast<std::size_t>(off) * vocab;
            const std::size_t nElem = static_cast<std::size_t>(lens[k]) * vocab;
            if (std::memcmp(got, want, nElem * sizeof(float)) != 0) {
                std::size_t first = 0;
                for (; first < nElem; ++first) {
                    if (std::memcmp(&got[first], &want[first], sizeof(float)) != 0) break;
                }
                const std::size_t row = first / vocab;
                const std::size_t col = first % vocab;
                double maxAbs = 0.0;
                std::size_t diffCount = 0;
                for (std::size_t i = 0; i < nElem; ++i) {
                    if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
                        ++diffCount;
                        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(got[i]) -
                                                            static_cast<double>(want[i])));
                    }
                }
                char buf[200];
                std::snprintf(buf, sizeof(buf),
                              "diff=%zu first_row=%zu (pos=%u) col=%zu max_abs=%.6g got=%.6g want=%.6g",
                              diffCount, row, off + static_cast<std::uint32_t>(row), col, maxAbs,
                              static_cast<double>(got[first]), static_cast<double>(want[first]));
                ok2 = false;
                msg2 = "切块 [32,32,36] 第 " + std::to_string(k) + " 段与整块不逐位一致: " + buf;
                break;
            }
            off += lens[k];
        }
        if (ok2 && split.position != 100) {
            ok2 = false;
            msg2 = "split position 应为 100";
        }
    }
    report(name2, ok2, msg2,
           ok2 ? "恰在页边界 32/64 切开追加 [32,32,36] 与整块 [100] logits 逐位一致" : "");
    engine::release_qwen4exp_session(rc.fx.pool, &full);
    engine::release_qwen4exp_session(rc.fx.pool, &paged);
    engine::release_qwen4exp_session(rc.fx.pool, &split);
}

void testRealForkCow(RealCtx& rc) {
    const std::string name = "real_paged_fork_cow";
    const auto& hp = rc.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::vector<std::int32_t> ids = makePrompt(rc.tokenizer, 41);
    if (ids.size() != 41) {
        report(name, false, "tokenizer 产出不足 41 token");
        return;
    }
    const std::uint32_t maxCtx = 128;
    const std::uint64_t baseLive = rc.fx.pool.stats().liveBytes;
    TBufs tb(rc.fx.pool);
    std::string why;
    Buf logA, logB;
    if (!tb.allocFloats(vocab, logA, why) || !tb.allocFloats(vocab, logB, why)) {
        report(name, false, "alloc logits: " + why);
        return;
    }
    bool ok = true;
    std::string msg;
    std::string info;
    Qwen4expSession A, B;
    {
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, A);
        if (!st.ok()) {
            ok = false;
            msg = "open A: " + st.message;
        } else {
            st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, B);
            if (!st.ok()) {
                ok = false;
                msg = "open B: " + st.message;
            }
        }
        // A append 40 token（跨页：位置 0..39 → 页 0、1）。
        if (ok) {
            Buf logTmp;
            if (!tb.allocFloats(40ull * vocab, logTmp, why)) {
                ok = false;
                msg = "alloc tmp: " + why;
            } else {
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                                     rc.weights, A, ids.data(), 40, logTmp.id);
                if (!st.ok()) {
                    ok = false;
                    msg = "A append 40: " + st.message;
                }
            }
        }
        if (ok) {
            engine::Qwen4expPageStats pa;
            engine::qwen4exp_session_page_stats(A, &pa);
            const std::vector<int> attns = attnLayers(rc.plan);
            if (pa.shared_pages != 0 || pa.kv_pages + pa.idx_pages != 4 * attns.size()) {
                ok = false;
                msg = "A 40 token 后页数/共享数异常";
            }
        }
        if (ok) {
            st = engine::fork_qwen4exp_session(rc.fx.pool, rc.plan, A, B);
            if (!st.ok()) {
                ok = false;
                msg = "fork A->B: " + st.message;
            }
        }
    }
    std::vector<PageSnap> snapB;
    if (ok) {
        engine::Qwen4expPageStats pb;
        engine::qwen4exp_session_page_stats(B, &pb);
        const std::vector<int> attns = attnLayers(rc.plan);
        if (pb.shared_pages != 4 * attns.size()) {
            ok = false;
            msg = "fork 后 B 共享页数应为 " + std::to_string(4 * attns.size()) + " 实为 " +
                  std::to_string(pb.shared_pages);
        } else if (B.position != 40 || B.tokens_seen != A.tokens_seen) {
            ok = false;
            msg = "fork 后 position/tokens_seen 未同步";
        } else {
            snapshotPages(B, snapB);
        }
    }
    // A 追加 1 token：写尾页 → COW；B 的只读共享页逐字节不变。
    {
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        if (ok) {
            engine::HybridStatus st = engine::append_qwen4exp_session(
                rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, A, ids.data() + 40, 1,
                logA.id);
            if (!st.ok()) {
                ok = false;
                msg = "A append 1: " + st.message;
            }
        }
    }
    if (ok) {
        std::string w;
        if (!pagesEqualSnap(B, snapB, w)) {
            ok = false;
            msg = "A 写尾页（COW）后 B 的只读共享页被改: " + w;
        } else {
            engine::Qwen4expPageStats pb;
            engine::qwen4exp_session_page_stats(B, &pb);
            const std::vector<int> attns = attnLayers(rc.plan);
            // B 的 page0（kv+idx，每层 2 页）仍共享；page1 已由 A COW 拆成各自独占。
            if (pb.shared_pages != 2 * attns.size()) {
                ok = false;
                msg = "A COW 后 B 共享页数应只剩 page0（" + std::to_string(2 * attns.size()) +
                      "）实为 " + std::to_string(pb.shared_pages);
            }
        }
    }
    // B 追加同一 token：logits 与 A 逐位一致（B 的初始状态 == fork 时刻，A 的写未污染 B）。
    {
        EnvGuard g1("QWEN4EXP_PAGED", "1");
        EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
        if (ok) {
            engine::HybridStatus st = engine::append_qwen4exp_session(
                rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, B, ids.data() + 40, 1,
                logB.id);
            if (!st.ok()) {
                ok = false;
                msg = "B append 1: " + st.message;
            }
        }
    }
    if (ok) {
        if (std::memcmp(logA.ptr, logB.ptr, static_cast<std::size_t>(vocab) * sizeof(float)) != 0) {
            ok = false;
            msg = "A/B 从同一状态各追加同 token 后 logits 不逐位一致（B 的只读共享页被污染）";
        }
        // B 的 page0 内容仍与快照一致（只读共享页从未被写）。
        std::string w;
        // 快照含 page1（A 已 COW 私有）；B 自己 append 会 COW 自己的 page1，所以只比 page0。
        std::vector<PageSnap> snap0;
        for (const PageSnap& ps : snapB) {
            if (ps.page == 0) snap0.push_back(ps);
        }
        if (!pagesEqualSnap(B, snap0, w)) {
            ok = false;
            msg = "B 续写后 page0 共享页被改: " + w;
        }
    }
    // 释放 A 后 B 仍可用（页引用计数不减到 0）。
    if (ok) {
        Qwen4expPagePtr shared0 = B.kv_pages[static_cast<std::size_t>(attnLayers(rc.plan)[0])][0];
        engine::release_qwen4exp_session(rc.fx.pool, &A);
        if (!shared0 || shared0.use_count() != 2) {  // B + 局部 shared0
            ok = false;
            msg = "释放 A 后 B 的共享 page0 引用计数异常";
        }
        if (ok) {
            engine::Qwen4expPageStats pb;
            engine::HybridStatus st = engine::qwen4exp_session_page_stats(B, &pb);
            if (!st.ok() || pb.kv_pages == 0) {
                ok = false;
                msg = "释放 A 后 B 不可用";
            }
        }
        shared0.reset();
    }
    engine::release_qwen4exp_session(rc.fx.pool, &B);
    engine::release_qwen4exp_session(rc.fx.pool, &A);
    tb.releaseAll();  // 释放 logits 等测试缓冲后再核对池回到基线
    if (ok) {
        const std::uint64_t endLive = rc.fx.pool.stats().liveBytes;
        if (endLive != baseLive) {
            ok = false;
            msg = "全部释放后池 liveBytes 未回到基线（" + std::to_string(endLive) + " vs " +
                  std::to_string(baseLive) + "）";
        } else {
            info = "fork 共享页 refs=2；A 写尾页 COW 后 B 读页逐字节不变；A/B 同 token logits 逐位一致；A 释放后 B 可用；全释放归零";
        }
    }
    report(name, ok, msg, info);
}

// ---------------------------------------------------------------------------
// C2. 真模型：paged + fork 共享页 + branch/discard(Kv|Indexer|Sample)（B1 处方）
// ---------------------------------------------------------------------------

void testRealTxnDiscardCow(RealCtx& rc) {
    const std::string name = "real_paged_txn_discard_cow";
    const auto& hp = rc.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::vector<std::int32_t> all = makePrompt(rc.tokenizer, 128);
    if (all.size() != 128) {
        report(name, false, "tokenizer 产出不足 128 token");
        return;
    }
    const std::uint32_t maxCtx = 256;
    const std::uint64_t baseLive = rc.fx.pool.stats().liveBytes;
    TBufs tb(rc.fx.pool);
    std::string why;
    Buf logitsPrompt, logitsAdv, logitsA, logitsB;
    if (!tb.allocFloats(40ull * vocab, logitsPrompt, why) ||
        !tb.allocFloats(36ull * vocab, logitsAdv, why) ||
        !tb.allocFloats(32ull * vocab, logitsA, why) ||
        !tb.allocFloats(32ull * vocab, logitsB, why)) {
        report(name, false, "alloc logits: " + why);
        return;
    }
    bool ok = true;
    bool acctOk = true;
    std::string acctWhy;
    std::string msg;
    std::string info;
    Qwen4expSession A, B;
    EnvGuard g1("QWEN4EXP_PAGED", "1");
    EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
    engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, A);
    if (!st.ok()) {
        ok = false;
        msg = "open A: " + st.message;
    }
    if (ok) {
        st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, B);
        if (!st.ok()) {
            ok = false;
            msg = "open B: " + st.message;
        }
    }
    if (ok) {
        st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                             rc.weights, A, all.data(), 40, logitsPrompt.id);
        if (!st.ok()) {
            ok = false;
            msg = "A append 40: " + st.message;
        }
    }
    std::vector<PageSnap> snapA;
    if (ok) snapshotPages(A, snapA);
    if (ok) {
        st = engine::fork_qwen4exp_session(rc.fx.pool, rc.plan, A, B);
        if (!st.ok()) {
            ok = false;
            msg = "fork A->B: " + st.message;
        }
    }
    if (ok) {
        st = engine::branch_qwen4exp_session(rc.fx.pool, rc.plan, B,
                                             engine::kQwen4expStateAll);
        if (!st.ok()) {
            ok = false;
            msg = "branch B: " + st.message;
        }
    }
    // 跨 2 页推进：40 → 76（页 1 + 页 2）。
    if (ok) {
        st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                             rc.weights, B, all.data() + 40, 36, logitsAdv.id);
        if (!st.ok()) {
            ok = false;
            msg = "B append 36: " + st.message;
        }
    }
    if (ok) {
        std::string w;
        if (B.position != 76) {
            ok = false;
            msg = "B position 应为 76 实为 " + std::to_string(B.position);
        } else if (!pagesEqualSnap(A, snapA, w)) {
            ok = false;
            msg = "B 分支推进后 fork 源 A 页被改: " + w;
        } else if (!pagedPairingOk(rc.plan, B, w)) {
            ok = false;
            msg = "B 推进后 KV/indexer 页配对破坏: " + w;
        }
    }
    if (ok) {
        st = engine::discard_qwen4exp_session(rc.fx.pool, rc.plan, B,
                                              engine::kQwen4expStateAll);
        if (!st.ok()) {
            ok = false;
            msg = "discard B: " + st.message;
        }
    }
    if (ok) {
        std::string w;
        if (B.position != 40 || B.tokens_seen.size() != 40) {
            ok = false;
            msg = "discard 后 B Sample 未回到 40";
        } else if (!pagesEqualSnap(A, snapA, w)) {
            ok = false;
            msg = "discard 后 fork 源 A 页变化: " + w;
        } else if (!pagedPairingOk(rc.plan, B, w)) {
            ok = false;
            msg = "discard 后 KV/indexer 页配对破坏: " + w;
        } else {
            if (B.txn.kv_high_water != 40 || B.txn.idx_high_water != 40) {
                acctOk = false;
                acctWhy = "discard 后 txn 记账未回到分支点: kv=" +
                          std::to_string(B.txn.kv_high_water) + " idx=" +
                          std::to_string(B.txn.idx_high_water);
            }
            // B 的页 1 应逐字节等于 A 的页 1（行 <40 数据 + 行 ≥40 清零）；页 2 全 0。
            for (int il : attnLayers(rc.plan)) {
                const std::size_t li = static_cast<std::size_t>(il);
                const Qwen4expPagePtr& akv = A.kv_pages[li][1];
                const Qwen4expPagePtr& bkv = B.kv_pages[li][1];
                const Qwen4expPagePtr& aix = A.idx_pages[li][1];
                const Qwen4expPagePtr& bix = B.idx_pages[li][1];
                if (!akv || !bkv || !aix || !bix) {
                    ok = false;
                    msg = "discard 后页 1 缺失";
                    break;
                }
                if (std::memcmp(akv->cpu, bkv->cpu, static_cast<std::size_t>(akv->bytes)) != 0 ||
                    std::memcmp(aix->cpu, bix->cpu, static_cast<std::size_t>(aix->bytes)) != 0) {
                    ok = false;
                    msg = "discard 后 B 页 1 与 A 页 1 不逐位一致 layer=" + std::to_string(il);
                    break;
                }
                const Qwen4expPagePtr& b2kv = B.kv_pages[li][2];
                const Qwen4expPagePtr& b2ix = B.idx_pages[li][2];
                if (!b2kv || !b2ix) {
                    ok = false;
                    msg = "discard 后页 2 缺失（应保留已分配但清零）";
                    break;
                }
                const auto* p2 = static_cast<const std::uint8_t*>(b2kv->cpu);
                for (std::uint64_t i = 0; i < b2kv->bytes; ++i) {
                    if (p2[i] != 0) {
                        ok = false;
                        msg = "discard 后页 2 KV 未清零 layer=" + std::to_string(il);
                        break;
                    }
                }
                const auto* q2 = static_cast<const std::uint8_t*>(b2ix->cpu);
                for (std::uint64_t i = 0; ok && i < b2ix->bytes; ++i) {
                    if (q2[i] != 0) {
                        ok = false;
                        msg = "discard 后页 2 indexer 未清零 layer=" + std::to_string(il);
                        break;
                    }
                }
                if (!ok) break;
            }
        }
    }
    // (b) 两会话从同一位置 40 续写同样 32 token（跨页 1→页 2），logits 逐位一致。
    if (ok) {
        st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                             rc.weights, A, all.data() + 40, 32, logitsA.id);
        if (!st.ok()) {
            ok = false;
            msg = "A 续写 32: " + st.message;
        }
    }
    if (ok) {
        st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                             rc.weights, B, all.data() + 40, 32, logitsB.id);
        if (!st.ok()) {
            ok = false;
            msg = "B 续写 32: " + st.message;
        }
    }
    if (ok) {
        if (std::memcmp(logitsA.ptr, logitsB.ptr,
                        static_cast<std::size_t>(32) * vocab * sizeof(float)) != 0) {
            ok = false;
            msg = "discard 会话与 fork 源会话续写 32 token 的 logits 不逐位一致";
        }
        std::string w;
        if (ok && !pagedPairingOk(rc.plan, A, w)) {
            ok = false;
            msg = "续写后 A 配对破坏: " + w;
        }
        if (ok && !pagedPairingOk(rc.plan, B, w)) {
            ok = false;
            msg = "续写后 B 配对破坏: " + w;
        }
    }
    engine::release_qwen4exp_session(rc.fx.pool, &B);
    engine::release_qwen4exp_session(rc.fx.pool, &A);
    tb.releaseAll();
    if (ok && rc.fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        msg = "释放后池未回到基线";
    }
    if (ok) info = "fork 源页逐位不变；discard 后 B 页与 A 页逐位一致且 KV/indexer 同页配对；续写 32 token logits 逐位一致";
    report(name, ok && acctOk, ok ? acctWhy : msg, info);
}

// ---------------------------------------------------------------------------
// C3. 真模型：paged commit（非 discard 姊妹用例：checkpoint 共享页 + 滚动重放）
// ---------------------------------------------------------------------------

void testRealTxnCommitPaged(RealCtx& rc) {
    const std::string name = "real_paged_txn_commit";
    const auto& hp = rc.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::vector<std::int32_t> all = makePrompt(rc.tokenizer, 64);
    if (all.size() != 64) {
        report(name, false, "tokenizer 产出不足 64 token");
        return;
    }
    const std::uint32_t maxCtx = 256;
    const std::uint64_t baseLive = rc.fx.pool.stats().liveBytes;
    TBufs tb(rc.fx.pool);
    std::string why;
    Buf logitsPrompt, logits8, logits4;
    if (!tb.allocFloats(40ull * vocab, logitsPrompt, why) ||
        !tb.allocFloats(8ull * vocab, logits8, why) ||
        !tb.allocFloats(4ull * vocab, logits4, why)) {
        report(name, false, "alloc logits: " + why);
        return;
    }
    bool ok = true;
    std::string msg;
    std::string info;
    Qwen4expSession A, C;
    EnvGuard g1("QWEN4EXP_PAGED", "1");
    EnvGuard g2("QWEN4EXP_PAGE_TOKENS", nullptr);
    engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, A);
    if (!st.ok()) {
        ok = false;
        msg = "open A: " + st.message;
    }
    if (ok) {
        st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, C);
        if (!st.ok()) {
            ok = false;
            msg = "open C: " + st.message;
        }
    }
    if (ok) {
        st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                             rc.weights, A, all.data(), 40, logitsPrompt.id);
        if (!st.ok()) {
            ok = false;
            msg = "A append 40: " + st.message;
        }
    }
    std::vector<PageSnap> snapC;
    if (ok) {
        st = engine::fork_qwen4exp_session(rc.fx.pool, rc.plan, A, C);  // C = checkpoint@40（共享页）
        if (!st.ok()) {
            ok = false;
            msg = "fork A->C: " + st.message;
        } else {
            snapshotPages(C, snapC);
        }
    }
    // A 推进到 48（COW 尾页、写页 1 的 40..47 行），再 commit 回 target=44（重放 4 步）。
    if (ok) {
        st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                             rc.weights, A, all.data() + 40, 8, logits8.id);
        if (!st.ok()) {
            ok = false;
            msg = "A append 8: " + st.message;
        }
    }
    if (ok) {
        std::uint32_t replayed = 99;
        st = engine::commit_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                             rc.weights, A, C, 44, &replayed, 0);
        if (!st.ok()) {
            ok = false;
            msg = "commit 44: " + st.message;
        } else if (replayed != 4 || A.position != 44 || A.tokens_seen.size() != 44) {
            ok = false;
            msg = "commit 后 replayed=" + std::to_string(replayed) + " position=" +
                  std::to_string(A.position) + " tokens=" +
                  std::to_string(A.tokens_seen.size());
        } else if (A.tokens_seen != std::vector<std::int32_t>(all.begin(), all.begin() + 44)) {
            ok = false;
            msg = "commit 后 tokens_seen 前缀不符";
        }
    }
    if (ok) {
        std::string w;
        if (!pagesEqualSnap(C, snapC, w)) {
            ok = false;
            msg = "commit 后 checkpoint C 页被改: " + w;
        } else if (!pagedPairingOk(rc.plan, A, w)) {
            ok = false;
            msg = "commit 后 A 配对破坏: " + w;
        } else {
            for (int il : attnLayers(rc.plan)) {
                const std::size_t li = static_cast<std::size_t>(il);
                const Qwen4expPagePtr& ckv = C.kv_pages[li][1];
                const Qwen4expPagePtr& akv = A.kv_pages[li][1];
                const Qwen4expPagePtr& cix = C.idx_pages[li][1];
                const Qwen4expPagePtr& aix = A.idx_pages[li][1];
                if (!ckv || !akv || !cix || !aix) {
                    ok = false;
                    msg = "commit 后页 1 缺失";
                    break;
                }
                if (akv.get() == ckv.get() || aix.get() == cix.get()) {
                    ok = false;
                    msg = "commit 重放后 A 的页 1 未与 checkpoint 分离（应 COW 私有）";
                    break;
                }
                // A 页 1：行 [0,40) 与 C 相同；行 [40,44) 为重放后的值（应等于 C 的
                // 行 40..43？C 在 40 处，这些行为 0，而 A 写入了 40..43 → A 必须
                // 等于「A 首次推进 8 步时」的页内容；改为检查行 [44,48)=，即重放
                // 不覆盖 target 之后：A 端行 [44,48) 应为 0（从 checkpoint 清零复制）。
                const std::uint32_t P = A.page_tokens;
                const std::uint32_t hd = static_cast<std::uint32_t>(hp.head_dim);
                const std::uint32_t nkv = static_cast<std::uint32_t>(hp.n_head_kv);
                const std::uint32_t idxDim = static_cast<std::uint32_t>(hp.indexer_key_length);
                const auto* ab = static_cast<const std::uint8_t*>(akv->cpu);
                const auto* cb = static_cast<const std::uint8_t*>(ckv->cpu);
                const auto* aib = static_cast<const std::uint8_t*>(aix->cpu);
                const auto* cib = static_cast<const std::uint8_t*>(cix->cpu);
                bool bad = false;
                // 行 [44,48)（全局位置）在页内行 12..15：KV 与 indexer 都必须为 0。
                for (std::uint32_t row = 12; row < 16; ++row) {
                    for (std::uint32_t sl = 0; sl < 2 * nkv && !bad; ++sl) {
                        const std::size_t off =
                            (static_cast<std::size_t>(sl) * P + row) * hd * sizeof(float);
                        for (std::size_t b = 0; b < hd * sizeof(float); ++b) {
                            if (ab[off + b] != 0) {
                                bad = true;
                                break;
                            }
                        }
                    }
                    for (std::size_t b = 0; b < idxDim * sizeof(float); ++b) {
                        if (aib[static_cast<std::size_t>(row) * idxDim * sizeof(float) + b] != 0) {
                            bad = true;
                            break;
                        }
                    }
                    if (bad) break;
                }
                if (bad) {
                    ok = false;
                    msg = "commit 后 target 之后的行未清零 layer=" + std::to_string(il);
                    break;
                }
                // 行 [0,40) 中页 0 整页与 C 逐位一致（A 未改页 0，仍可能共享）。
                const Qwen4expPagePtr& a0 = A.kv_pages[li][0];
                const Qwen4expPagePtr& c0 = C.kv_pages[li][0];
                if (std::memcmp(a0->cpu, c0->cpu, static_cast<std::size_t>(a0->bytes)) != 0 ||
                    std::memcmp(A.idx_pages[li][0]->cpu, C.idx_pages[li][0]->cpu,
                                static_cast<std::size_t>(C.idx_pages[li][0]->bytes)) != 0) {
                    ok = false;
                    msg = "commit 后页 0 与 checkpoint 不一致 layer=" + std::to_string(il);
                    break;
                }
                (void)cb;
                (void)cib;
            }
        }
    }
    // 续写 [44,48)：logits 必须与 commit 前 A 首次推进 8 步的 row 4..7 逐位一致。
    if (ok) {
        st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                             rc.weights, A, all.data() + 44, 4, logits4.id);
        if (!st.ok()) {
            ok = false;
            msg = "A append 4: " + st.message;
        } else {
            const auto* got = static_cast<const float*>(logits4.ptr);
            const auto* want = static_cast<const float*>(logits8.ptr) +
                               static_cast<std::size_t>(4) * vocab;
            if (std::memcmp(got, want, static_cast<std::size_t>(4) * vocab * sizeof(float)) != 0) {
                ok = false;
                msg = "commit 到 44 后续写 4 token 的 logits 与首次推进 8 步的 row 4..7 不逐位一致";
            }
        }
    }
    engine::release_qwen4exp_session(rc.fx.pool, &C);
    engine::release_qwen4exp_session(rc.fx.pool, &A);
    tb.releaseAll();
    if (ok && rc.fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        msg = "释放后池未回到基线";
    }
    if (ok) info = "commit(target=44) 重放 4 步：checkpoint 页逐位不变、A 页 COW 私有且 KV/indexer 配对、续写 4 token logits 与首次推进 row4..7 逐位一致";
    report(name, ok, msg, info);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argv;
    if (argc > 1) {
        std::fprintf(stderr, "usage: qwen4exp_pages_selftest\n");
        return a04::kExitInvalidUsage;
    }
    const std::string specPath = resolveSpecPath();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        for (const char* n : {"pages_env_contract", "pages_offline_cow_refcount",
                              "pages_offline_txn_clear", "pages_offline_memory_ledger",
                              "pages_offline_txn_fork_discard", "pages_offline_clear_atomic",
                              "pages_kernel_bitwise",
                              "real_paged_equals_unpaged", "real_paged_state_bitwise",
                              "real_paged_boundary_split", "real_paged_fork_cow",
                              "real_paged_txn_discard_cow", "real_paged_txn_commit"}) {
            skip(n, "spec.json 不存在: " + specPath);
        }
        std::printf("[qwen4exp_pages_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures,
                    g_skipped);
        return g_ran == 0 ? a04::kExitNoTestsRun : (g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk);
    }
    Fx fx;
    if (!fx.device.available()) {
        for (const char* n : {"pages_env_contract", "pages_offline_cow_refcount",
                              "pages_offline_txn_clear", "pages_offline_memory_ledger",
                              "pages_offline_txn_fork_discard", "pages_offline_clear_atomic",
                              "pages_kernel_bitwise",
                              "real_paged_equals_unpaged", "real_paged_state_bitwise",
                              "real_paged_boundary_split", "real_paged_fork_cow",
                              "real_paged_txn_discard_cow", "real_paged_txn_commit"}) {
            skip(n, "设备不可用");
        }
        std::printf("[qwen4exp_pages_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures,
                    g_skipped);
        return g_ran == 0 ? a04::kExitNoTestsRun : (g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk);
    }
    Qwen4expPlan plan;
    Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        for (const char* n : {"pages_env_contract", "pages_offline_cow_refcount",
                              "pages_offline_txn_clear", "pages_offline_memory_ledger",
                              "pages_offline_txn_fork_discard", "pages_offline_clear_atomic"}) {
            report(n, false, "spec 加载失败: " + pst.message);
        }
    } else {
        testEnvContract(fx, plan);
        testOfflineCowRefcount(fx, plan);
        testOfflineTxnClear(fx, plan);
        testOfflineTxnForkDiscard(fx, plan);
        testOfflineClearAtomic(fx, plan);
        testMemoryLedger(fx, plan);
    }
    testKernelBitwise(fx);

    if (std::getenv("J01_SKIP_REAL") != nullptr) {
        skip("real_paged_equals_unpaged", "J01_SKIP_REAL 已设置");
        skip("real_paged_state_bitwise", "J01_SKIP_REAL 已设置");
        skip("real_paged_boundary_split", "J01_SKIP_REAL 已设置");
        skip("real_paged_fork_cow", "J01_SKIP_REAL 已设置");
        skip("real_paged_txn_discard_cow", "J01_SKIP_REAL 已设置");
        skip("real_paged_txn_commit", "J01_SKIP_REAL 已设置");
    } else {
        RealCtx rc;
        std::string why;
        if (!loadReal(rc, why)) {
            skip("real_paged_equals_unpaged", why);
            skip("real_paged_state_bitwise", why);
            skip("real_paged_boundary_split", why);
            skip("real_paged_fork_cow", why);
            skip("real_paged_txn_discard_cow", why);
            skip("real_paged_txn_commit", why);
        } else {
            testRealPagedEqualsUnpaged(rc);
            testRealForkCow(rc);
            testRealTxnDiscardCow(rc);
            testRealTxnCommitPaged(rc);
            engine::release_qwen4exp_weights(rc.fx.pool, &rc.weights);
        }
    }
    std::printf("[qwen4exp_pages_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures,
                g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk;
}
