// tests/engine/qwen4exp_prefix_test.cpp —— J02 prefix 自测（qwen4exp_prefix_selftest）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §3（§3.1 key 与守卫、§3.2 块 trie、
// §3.3 混合状态检查点 + B3 前置门、§3.4 异租户/变模板/哈希冲突、§3.5 验收口径）。
// 任务卡 tasks/J.md J02：实现同域最长精确前缀匹配及混合状态检查点；验收 = 相同
// 前缀少计算；异租户、变模板、哈希冲突均不复用。
//
// 覆盖：
//   A. 离线（仅需 spec，不需权重；spec 缺失即 SKIP）：
//      - prefix_env_contract：QWEN4EXP_PREFIX 默认关=现路径零变化（lookup Disabled、
//        prefix_open 等价普通 open、register 拒收）；env 取值/非法值；开+未登记；
//        命中但非分页会话拒收；非法登记参数拒收；
//      - prefix_offline_guards：同域最长精确前缀（64/128/超串/96/前缀不足/无检查点）；
//        异租户（domain_miss，跨域不可检索）、变模板/变模型（fingerprint_miss）、
//        哈希冲突（注入常量哈希：根级冲突不误命中；深层冲突回退到已精确匹配的 64
//        且不误用 128 检查点）——冲突时零共享页/零续起；
//      - prefix_offline_checkpoint_refcount：检查点页引用 +1、续起会话共享（refs 再
//        +1）、写共享页 COW 不改只读页、release 引用回落、remove/clear 归零归还
//        （池 liveBytes 回基线）；快照捕获/恢复逐字节（两块 ping-pong + cur）；
//        空页不建；登记上限（每域/全局）与替换；不存在的 id 幂等。
//      - prefix_offline_register_reject_no_orphans（B2）：上限拒收 3 类（同域新前缀/
//        新域/新指纹）+ 快照分配失败 → 索引结构零副作用（nodes/trees/domains/
//        checkpoints/liveBytes 全不变，被拒前缀 lookup 不出现块路径）；同节点替换
//        不增节点、配额满仍放行。
//      - prefix_offline_checkpoint_outlives_source（B1 离线合成）：A 登记 L=64（页
//        128，L 在共享页 0）→ A 推进 16 步（写共享页 COW 新页）→ clear→release
//        （源会话销毁）→ 检查点存活（page_refs=20、池精确 = 基线+快照+保留页）→
//        B 续起页/两块递归状态==登记时刻快照 → B 再推进后 C 续起仍==快照；另测
//        直接 release 链。
//   B. 真实主模型（模型 / spec 缺失或 J02_SKIP_REAL=1 即 SKIP）：
//      - real_prefix_b3_two_sessions_bitwise：**B3 前置验证门**——两独立 paged 会话
//        从零推进同前缀 L=64（默认页 32，跨 2 页/层），SSM state/SSM conv/PLE hist
//        两块 ping-pong 全缓冲 + cur + KV/indexer 全页逐位对拍 + logits 逐位；
//      - real_prefix_resume_l64 / real_prefix_resume_l256：命中续起（L=64 用页 128 让
//        续写落在共享尾页上以覆盖 COW；L=256 默认页 32 跨 8 页）——第二会话从检查点
//        续起，补后缀 + 贪心若干步，与从头算会话逐位一致（token 序列 + 每步 logits +
//        终态）；A 页与检查点内容不变；省下的步数 L 如实记录；真实权重下四类指纹
//        变体（异域/变模板/变模型/精度占位）+ 哈希冲突 lookup 与 prefix_open 都不复用
//        （position=0、零共享）；
//      - real_prefix_checkpoint_outlives_source（B1 真模型）：A 登记 L=64（页 128）→
//        A 推进 16 token（写共享页 0 COW）→ clear→release（源会话销毁）→ 检查点
//        存活（池精确 = 基线+快照+保留页）→ B 续起 L 点页/递归状态==登记时刻快照 →
//        suffix+gen 与从头算逐位一致；C 再续起仍==登记时刻快照。
//
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"
#include "qwen4exp_prefix.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"
#include "tokenizer.hpp"

#include "exit_codes.h"

#include <chrono>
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
        std::printf("[qwen4exp_prefix_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_prefix_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_prefix_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_prefix_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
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
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        rt::Bytes outBytes = 0;
        const rt::Status st = pool->allocate(desc, out.id, out.ptr, outBytes, "j02.prefix.test");
        if (st.code != rt::Status::Code::Ok) {
            err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
            return false;
        }
        out.bytes = outBytes;
        ids.push_back(out.id);
        return true;
    }
    bool allocFloats(std::uint64_t n, Buf& out, std::string& err) {
        return allocBytes(n * sizeof(float), out, err);
    }
    void releaseAll() {
        for (rt::BufferId id : ids) {
            if (id != 0) pool->release(id, "j02.prefix.test");
        }
        ids.clear();
    }
    ~TBufs() { releaseAll(); }
};

std::string resolveSpecPath() {
    if (const char* env = std::getenv("J02_SPEC")) return env;
    if (const char* env = std::getenv("G09_SPEC")) return env;
    return std::string(J02_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
}

std::string resolveModelDir() {
    if (const char* env = std::getenv("J02_MODEL_DIR")) return env;
    return J02_MODEL_DIR_DEFAULT;
}

std::vector<int> attnLayers(const Qwen4expPlan& plan) {
    std::vector<int> out;
    for (int il = 0; il < plan.layer_count(); ++il) {
        if (plan.layer_kind(il) == Qwen4expLayerKind::Attn) out.push_back(il);
    }
    return out;
}

engine::Qwen4expPrefixFingerprint makeFp(const std::string& domain, const std::string& model,
                                         const std::string& templ) {
    engine::Qwen4expPrefixFingerprint fp;
    fp.domain = domain;
    fp.model = model;
    fp.templ = templ;
    fp.precision = 0;
    return fp;
}

std::vector<std::int32_t> makeTokens(std::uint32_t n, std::int32_t seed) {
    std::vector<std::int32_t> out(static_cast<std::size_t>(n));
    for (std::uint32_t i = 0; i < n; ++i) {
        out[i] = seed + static_cast<std::int32_t>(i * 3);
    }
    return out;
}

// 注入的常量哈希（碰撞构造用例）：任意 (prev, tokens) 都返回同一个值 → 不同 token
// 序列的同一层块必然落在同一哈希桶里，逼出「逐 token 精确比对做最终裁决」路径。
std::uint64_t collideConstantHash(std::uint64_t prev, const std::int32_t* tokens,
                                  std::uint32_t count, void* ctx) {
    (void)prev;
    (void)tokens;
    (void)count;
    (void)ctx;
    return 0x5EEDC0DE5EEDC0DEull;
}

double mib(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

std::string ll(std::uint64_t v) { return std::to_string(static_cast<unsigned long long>(v)); }

// ---------------------------------------------------------------------------
// 离线辅助：页快照 / 状态种子 / 登记 / 检查点恢复核对
// ---------------------------------------------------------------------------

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

// 离线给分页会话种状态：
//   - 每 ATTN 层页 0..ceil(L/P)-1：KV/indexer 整页填可区分的字节图案；
//   - 每非 ATTN 层 SSM state / conv / PLE hist 两块 ping-pong 各填不同图案，cur 混合
//     取值（让「活跃态快照 + cur」与「两块写回」的恢复口径都被真实内容检验）；
//   - position = L、tokens_seen = tokens[0, L)。
bool seedOfflineSession(Fx& fx, const Qwen4expPlan& plan, Qwen4expSession& s,
                        const std::vector<std::int32_t>& tokens, std::uint32_t L,
                        std::uint8_t seedBase, std::string& err) {
    const std::uint32_t P = s.page_tokens;
    if (P == 0) {
        err = "非分页会话";
        return false;
    }
    if (L > tokens.size()) {
        err = "tokens 不足";
        return false;
    }
    const std::uint32_t pages = (L + P - 1) / P;
    for (int il = 0; il < plan.layer_count(); ++il) {
        if (plan.layer_kind(il) != Qwen4expLayerKind::Attn) continue;
        for (std::uint32_t pg = 0; pg < pages; ++pg) {
            Qwen4expPagePtr kp, ip;
            engine::HybridStatus st =
                engine::qwen4exp_paged_writable_page(fx.pool, plan, s, il, false, pg, &kp);
            if (!st.ok()) {
                err = "kv page: " + st.message;
                return false;
            }
            std::memset(kp->cpu,
                        static_cast<int>((seedBase + 17 + (il * 17 + pg * 5) % 180) & 0xFF),
                        static_cast<std::size_t>(kp->bytes));
            st = engine::qwen4exp_paged_writable_page(fx.pool, plan, s, il, true, pg, &ip);
            if (!st.ok()) {
                err = "idx page: " + st.message;
                return false;
            }
            std::memset(ip->cpu,
                        static_cast<int>((seedBase + 71 + (il * 13 + pg * 7) % 180) & 0xFF),
                        static_cast<std::size_t>(ip->bytes));
        }
    }
    std::vector<engine::Qwen4expStateLayerView> views;
    engine::HybridStatus vst = engine::qwen4exp_session_state_views(s, plan, &views);
    if (!vst.ok()) {
        err = "state_views: " + vst.message;
        return false;
    }
    for (std::size_t li = 0; li < views.size(); ++li) {
        const auto& v = views[li];
        auto fill = [&](void* p, std::uint64_t bytes, int salt) {
            if (p == nullptr || bytes == 0) return;
            std::memset(p, static_cast<int>((seedBase + salt + li * 7) & 0xFF),
                        static_cast<std::size_t>(bytes));
        };
        fill(v.ssm[0], v.ssm_bytes, 11);
        fill(v.ssm[1], v.ssm_bytes, 47);
        fill(v.conv[0], v.conv_bytes, 23);
        fill(v.conv[1], v.conv_bytes, 59);
        fill(v.ple_hist[0], v.ple_hist_bytes, 31);
        fill(v.ple_hist[1], v.ple_hist_bytes, 67);
        if (li < s.ssm_state_cur.size()) {
            s.ssm_state_cur[li] = static_cast<std::uint8_t>((li % 3 == 1) ? 1 : 0);
        }
        if (li < s.ssm_conv_cur.size()) {
            s.ssm_conv_cur[li] = static_cast<std::uint8_t>((li % 2 == 1) ? 1 : 0);
        }
        if (li < s.ple_hist_cur.size()) {
            s.ple_hist_cur[li] = static_cast<std::uint8_t>(((li / 2) % 2 == 1) ? 1 : 0);
        }
    }
    s.position = L;
    s.tokens_seen.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(L));
    return true;
}

// 离线：开一个分页会话（max_ctx=512）→ 种状态到 L → 登记检查点 → 释放会话。
bool registerOffline(Fx& fx, const Qwen4expPlan& plan, engine::Qwen4expPrefixIndex& idx,
                     const engine::Qwen4expPrefixFingerprint& fp,
                     const std::vector<std::int32_t>& tokens, std::uint32_t L,
                     std::uint64_t* outId, std::string& err, std::uint8_t seedBase = 0x40) {
    *outId = 0;
    Qwen4expSession s;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 512, s);
    if (!st.ok()) {
        err = "open: " + st.message;
        return false;
    }
    if (!seedOfflineSession(fx, plan, s, tokens, L, seedBase, err)) {
        engine::release_qwen4exp_session(fx.pool, &s);
        return false;
    }
    st = idx.register_checkpoint(plan, s, fp, outId);
    engine::release_qwen4exp_session(fx.pool, &s);
    if (!st.ok()) {
        err = "register: " + st.message;
        return false;
    }
    return true;
}

// 校验续起会话的递归状态与「源会话 L 点活跃态」逐字节一致：
//   两块 ping-pong 都等于源活跃缓冲（与 I01 discard 同不变式），cur 等于源 cur。
// 返回快照字节数（每层活跃态计一次）。
bool verifyResumedRecurrent(const Qwen4expPlan& plan, const Qwen4expSession& src,
                            const Qwen4expSession& restored, std::uint64_t* bytesOut,
                            std::string& err) {
    std::uint64_t bytes = 0;
    std::vector<engine::Qwen4expStateLayerView> a, b;
    if (!engine::qwen4exp_session_state_views(src, plan, &a).ok() ||
        !engine::qwen4exp_session_state_views(restored, plan, &b).ok()) {
        err = "state_views 失败";
        return false;
    }
    if (a.size() != b.size()) {
        err = "层数不同";
        return false;
    }
    if (src.ssm_state_cur != restored.ssm_state_cur) {
        err = "ssm_state_cur 未恢复";
        return false;
    }
    if (src.ssm_conv_cur != restored.ssm_conv_cur) {
        err = "ssm_conv_cur 未恢复";
        return false;
    }
    if (src.ple_hist_cur != restored.ple_hist_cur) {
        err = "ple_hist_cur 未恢复";
        return false;
    }
    for (std::size_t li = 0; li < a.size(); ++li) {
        const auto& x = a[li];
        const auto& y = b[li];
        auto check = [&](const void* active, void* dst0, void* dst1, std::uint64_t n,
                         const char* what) -> bool {
            if (n == 0) return true;
            if (active == nullptr || dst0 == nullptr || dst1 == nullptr) {
                err = std::string(what) + " 缓冲为空层=" + std::to_string(li);
                return false;
            }
            if (std::memcmp(dst0, active, static_cast<std::size_t>(n)) != 0 ||
                std::memcmp(dst1, active, static_cast<std::size_t>(n)) != 0) {
                err = std::string(what) + " 恢复后缓冲不等于快照层=" + std::to_string(li);
                return false;
            }
            return true;
        };
        if (x.ssm_bytes != y.ssm_bytes || x.conv_bytes != y.conv_bytes ||
            x.ple_hist_bytes != y.ple_hist_bytes) {
            err = "状态字节数不一致层=" + std::to_string(li);
            return false;
        }
        if (x.ssm_bytes > 0) {
            const int cs = src.ssm_state_cur[li] ? 1 : 0;
            if (!check(x.ssm[cs], y.ssm[0], y.ssm[1], x.ssm_bytes, "SSM state")) return false;
            bytes += x.ssm_bytes;
        }
        if (x.conv_bytes > 0) {
            const int cc = src.ssm_conv_cur[li] ? 1 : 0;
            if (!check(x.conv[cc], y.conv[0], y.conv[1], x.conv_bytes, "SSM conv")) return false;
            bytes += x.conv_bytes;
        }
        if (x.ple_hist_bytes > 0) {
            const int ch = src.ple_hist_cur[li] ? 1 : 0;
            if (!check(x.ple_hist[ch], y.ple_hist[0], y.ple_hist[1], x.ple_hist_bytes,
                       "PLE hist"))
                return false;
            bytes += x.ple_hist_bytes;
        }
    }
    *bytesOut = bytes;
    return true;
}

// 「登记时刻 L 点」快照（host 拷贝）：各层活跃态字节（ssm/conv/hist）+ cur 向量。
// 用于 B1「检查点比源会话活得久」链：源会话推进/清空/销毁后，续起会话的 L 点
// 两块 ping-pong 缓冲与 cur 必须仍逐字节等于登记时刻的活跃态。
struct ActiveStateCapture {
    std::vector<std::vector<std::uint8_t>> ssm;
    std::vector<std::vector<std::uint8_t>> conv;
    std::vector<std::vector<std::uint8_t>> hist;
    std::vector<std::uint8_t> ssm_state_cur;
    std::vector<std::uint8_t> ssm_conv_cur;
    std::vector<std::uint8_t> ple_hist_cur;
    std::uint64_t bytes = 0;  // 各层活跃态字节之和（每层每类计一次）
};

bool captureActiveState(const Qwen4expPlan& plan, const Qwen4expSession& s,
                        ActiveStateCapture* out, std::string& err) {
    *out = ActiveStateCapture{};
    std::vector<engine::Qwen4expStateLayerView> views;
    if (!engine::qwen4exp_session_state_views(s, plan, &views).ok()) {
        err = "state_views 失败";
        return false;
    }
    const std::size_t nl = views.size();
    out->ssm.resize(nl);
    out->conv.resize(nl);
    out->hist.resize(nl);
    for (std::size_t li = 0; li < nl; ++li) {
        const auto& v = views[li];
        auto grab = [&](const void* p, std::uint64_t n, std::vector<std::uint8_t>* dst,
                        const char* what) -> bool {
            if (n == 0) return true;
            if (p == nullptr) {
                err = std::string(what) + " 活跃缓冲为空层=" + std::to_string(li);
                return false;
            }
            dst->resize(static_cast<std::size_t>(n));
            std::memcpy(dst->data(), p, static_cast<std::size_t>(n));
            return true;
        };
        const bool curS = li < s.ssm_state_cur.size() && s.ssm_state_cur[li] != 0;
        const bool curC = li < s.ssm_conv_cur.size() && s.ssm_conv_cur[li] != 0;
        const bool curH = li < s.ple_hist_cur.size() && s.ple_hist_cur[li] != 0;
        if (v.ssm_bytes > 0) {
            if (!grab(v.ssm[curS ? 1 : 0], v.ssm_bytes, &out->ssm[li], "SSM state")) return false;
            out->bytes += v.ssm_bytes;
        }
        if (v.conv_bytes > 0) {
            if (!grab(v.conv[curC ? 1 : 0], v.conv_bytes, &out->conv[li], "SSM conv")) return false;
            out->bytes += v.conv_bytes;
        }
        if (v.ple_hist_bytes > 0) {
            if (!grab(v.ple_hist[curH ? 1 : 0], v.ple_hist_bytes, &out->hist[li], "PLE hist")) {
                return false;
            }
            out->bytes += v.ple_hist_bytes;
        }
    }
    out->ssm_state_cur = s.ssm_state_cur;
    out->ssm_conv_cur = s.ssm_conv_cur;
    out->ple_hist_cur = s.ple_hist_cur;
    return true;
}

// 校验会话的递归状态仍等于登记时刻快照：cur 向量逐项相同 + 两块 ping-pong 缓冲
// 都逐字节等于登记时刻的活跃态（续起恢复不变式：两块都=快照、cur=检查点 cur）。
bool verifyStateAgainstCapture(const Qwen4expPlan& plan, const Qwen4expSession& s,
                               const ActiveStateCapture& cap, std::string* err) {
    std::vector<engine::Qwen4expStateLayerView> views;
    if (!engine::qwen4exp_session_state_views(s, plan, &views).ok()) {
        *err = "state_views 失败";
        return false;
    }
    if (views.size() != cap.ssm.size() || s.ssm_state_cur != cap.ssm_state_cur ||
        s.ssm_conv_cur != cap.ssm_conv_cur || s.ple_hist_cur != cap.ple_hist_cur) {
        *err = "cur 向量未恢复到登记时刻";
        return false;
    }
    for (std::size_t li = 0; li < views.size(); ++li) {
        const auto& v = views[li];
        auto both = [&](const void* b0, const void* b1, const std::vector<std::uint8_t>& want,
                        std::uint64_t n, const char* what) -> bool {
            if (n == 0) return true;
            if (want.size() != static_cast<std::size_t>(n) || b0 == nullptr || b1 == nullptr) {
                *err = std::string(what) + " 字节数/缓冲不符层=" + std::to_string(li);
                return false;
            }
            if (std::memcmp(b0, want.data(), want.size()) != 0 ||
                std::memcmp(b1, want.data(), want.size()) != 0) {
                *err = std::string(what) + " 恢复后两块缓冲不等于登记时刻活跃态层=" +
                       std::to_string(li);
                return false;
            }
            return true;
        };
        if (!both(v.ssm[0], v.ssm[1], cap.ssm[li], v.ssm_bytes, "SSM state")) return false;
        if (!both(v.conv[0], v.conv[1], cap.conv[li], v.conv_bytes, "SSM conv")) return false;
        if (!both(v.ple_hist[0], v.ple_hist[1], cap.hist[li], v.ple_hist_bytes, "PLE hist")) {
            return false;
        }
    }
    return true;
}

// 离线模拟一次 append 对状态缓冲的改写：把会话所有递归状态缓冲填成 pattern，
// 并把 cur 全翻到另一块（让「源会话推进后状态已不同」可观察）。
void scribbleRecurrentState(const Qwen4expPlan& plan, Qwen4expSession& s, std::uint8_t pattern,
                            std::string& err) {
    std::vector<engine::Qwen4expStateLayerView> views;
    if (!engine::qwen4exp_session_state_views(s, plan, &views).ok()) {
        err = "state_views 失败";
        return;
    }
    for (std::size_t li = 0; li < views.size(); ++li) {
        const auto& v = views[li];
        for (int k = 0; k < 2; ++k) {
            auto fill = [&](void* p, std::uint64_t n) {
                if (p != nullptr && n > 0) std::memset(p, pattern, static_cast<std::size_t>(n));
            };
            fill(v.ssm[k], v.ssm_bytes);
            fill(v.conv[k], v.conv_bytes);
            fill(v.ple_hist[k], v.ple_hist_bytes);
        }
        if (li < s.ssm_state_cur.size()) s.ssm_state_cur[li] ^= 1u;
        if (li < s.ssm_conv_cur.size()) s.ssm_conv_cur[li] ^= 1u;
        if (li < s.ple_hist_cur.size()) s.ple_hist_cur[li] ^= 1u;
    }
}

// 离线模拟「会话越过 L 继续推进」：对每 ATTN 层把含 L 的页（position L 所在页）
// 经 qwen4exp_paged_writable_page 取可写页（共享页 → COW 新页私有），整页写 pattern；
// 期望旧页（检查点持有的那页）内容不变、本会话页表换到新页对象。
bool advanceOfflineAcrossL(Fx& fx, const Qwen4expPlan& plan, Qwen4expSession& s,
                           std::uint32_t L, std::uint32_t steps, std::uint8_t pattern,
                           const std::vector<std::int32_t>& newTokens, std::string& err) {
    const std::uint32_t P = s.page_tokens;
    if (P == 0) {
        err = "非分页会话";
        return false;
    }
    const std::uint32_t page = L / P;  // L 所在页（L < (page+1)*P 时覆盖共享尾页）
    for (int il = 0; il < plan.layer_count(); ++il) {
        if (plan.layer_kind(il) != Qwen4expLayerKind::Attn) continue;
        Qwen4expPagePtr kp, ip;
        engine::HybridStatus st =
            engine::qwen4exp_paged_writable_page(fx.pool, plan, s, il, false, page, &kp);
        if (!st.ok()) {
            err = "kv writable: " + st.message;
            return false;
        }
        std::memset(kp->cpu, pattern, static_cast<std::size_t>(kp->bytes));
        st = engine::qwen4exp_paged_writable_page(fx.pool, plan, s, il, true, page, &ip);
        if (!st.ok()) {
            err = "idx writable: " + st.message;
            return false;
        }
        std::memset(ip->cpu, pattern, static_cast<std::size_t>(ip->bytes));
    }
    scribbleRecurrentState(plan, s, pattern, err);
    const std::uint32_t newPos = L + steps;
    if (newPos > s.max_ctx) {
        err = "推进越过 max_ctx";
        return false;
    }
    s.tokens_seen.resize(L);
    for (std::uint32_t i = 0; i < steps; ++i) {
        s.tokens_seen.push_back(newTokens.empty() ? static_cast<std::int32_t>(9000 + i)
                                                  : newTokens[static_cast<std::size_t>(i)]);
    }
    s.position = newPos;
    return true;
}

// 全状态对拍结果（B3 前置门 / 续起终态）。
struct StateCompare {
    bool equal = true;
    std::string why;
    std::uint64_t ssm_bytes = 0;
    std::uint64_t conv_bytes = 0;
    std::uint64_t hist_bytes = 0;
    std::uint64_t page_bytes = 0;
    std::uint64_t page_count = 0;
};

// 两会话状态逐位对拍：position / tokens_seen / KV+indexer（分页按全页逐字节、
// 非分页按整块）/ SSM state / conv / PLE hist 的**活跃缓冲内容**（各自 cur 指向的
// 那一块）。
// compare_inactive=true（B3 用：两会话同调用序列、同滚动历史）：额外要求
//   (a) ssm_state_cur / ssm_conv_cur / ple_hist_cur 选择子逐项相同；
//   (b) 两块 ping-pong 缓冲都逐位相同（全缓冲对拍）。
// compare_inactive=false（续起 vs 从头算终态用）：
//   - 只比活跃缓冲内容（续起会话的另一块=快照副本，从头算会话的另一块是旧值）；
//   - 不要求 cur 选择子相同：读 runSsmBlock/runFfnBlock 源码可知，SSM state 的 cur
//     按 token 数奇偶翻转（T 奇翻、T 偶不变），而 **conv / PLE hist 的 cur 按 append
//     调用次数翻转一次**（`ssm_conv_cur[li] = convCur ? 0 : 1`，PLE 同理）——续起
//     路径（A 前缀 1 次 + B suffix 1 次 + G 次单步）与从头算路径（R 整段 1 次 + G 次
//     单步）调用次数奇偶不同，cur 指向的缓冲索引本就可不同；cur 是 ping-pong 缓冲
//     选择子，语义状态是该选择子指向的活跃缓冲内容（引擎每步只读活跃块、写另一块）。
bool compareStates(const Qwen4expPlan& plan, const Qwen4expSession& a, const Qwen4expSession& b,
                   bool compare_inactive, StateCompare* out) {
    StateCompare r;
    auto fail = [&](const std::string& m) {
        r.equal = false;
        r.why = m;
        *out = r;
        return false;
    };
    if (a.position != b.position) {
        return fail("position 不同: " + std::to_string(a.position) + " vs " +
                    std::to_string(b.position));
    }
    if (a.tokens_seen != b.tokens_seen) return fail("tokens_seen 不同");
    std::vector<engine::Qwen4expStateLayerView> va, vb;
    if (!engine::qwen4exp_session_state_views(a, plan, &va).ok() ||
        !engine::qwen4exp_session_state_views(b, plan, &vb).ok()) {
        return fail("state_views 失败");
    }
    if (va.size() != vb.size()) return fail("state_views 层数不同");
    if (compare_inactive) {
        if (a.ssm_state_cur != b.ssm_state_cur) return fail("ssm_state_cur 不同");
        if (a.ssm_conv_cur != b.ssm_conv_cur) return fail("ssm_conv_cur 不同");
        if (a.ple_hist_cur != b.ple_hist_cur) return fail("ple_hist_cur 不同");
    }

    auto cmpTables = [&](const std::vector<std::vector<Qwen4expPagePtr>>& ta,
                         const std::vector<std::vector<Qwen4expPagePtr>>& tb,
                         const char* what) -> bool {
        if (ta.size() != tb.size()) return fail(std::string(what) + " 页表层数不同");
        for (std::size_t l = 0; l < ta.size(); ++l) {
            if (ta[l].size() != tb[l].size()) {
                return fail(std::string(what) + " 页表长度不同层=" + std::to_string(l));
            }
            for (std::size_t p = 0; p < ta[l].size(); ++p) {
                const Qwen4expPagePtr& pa = ta[l][p];
                const Qwen4expPagePtr& pb = tb[l][p];
                if ((pa != nullptr) != (pb != nullptr)) {
                    return fail(std::string(what) + " 页存在性不同层=" + std::to_string(l) +
                                " 页=" + std::to_string(p));
                }
                if (!pa) continue;
                if (pa->bytes != pb->bytes) {
                    return fail(std::string(what) + " 页字节数不同层=" + std::to_string(l));
                }
                if (std::memcmp(pa->cpu, pb->cpu, static_cast<std::size_t>(pa->bytes)) != 0) {
                    return fail(std::string(what) + " 页内容不逐位一致层=" + std::to_string(l) +
                                " 页=" + std::to_string(p));
                }
                r.page_bytes += pa->bytes;
                ++r.page_count;
            }
        }
        return true;
    };
    if (!cmpTables(a.kv_pages, b.kv_pages, "KV")) return false;
    if (!cmpTables(a.idx_pages, b.idx_pages, "indexer")) return false;

    for (std::size_t li = 0; li < va.size(); ++li) {
        const auto& x = va[li];
        const auto& y = vb[li];
        if (x.kv_bytes != y.kv_bytes || x.idx_bytes != y.idx_bytes) return fail("整块尺寸不同");
        if (x.kv_bytes > 0) {
            if (std::memcmp(x.kv, y.kv, static_cast<std::size_t>(x.kv_bytes)) != 0) {
                return fail("KV 整块不逐位一致层=" + std::to_string(li));
            }
            r.page_bytes += x.kv_bytes;
        }
        if (x.idx_bytes > 0) {
            if (std::memcmp(x.idx, y.idx, static_cast<std::size_t>(x.idx_bytes)) != 0) {
                return fail("indexer 整块不逐位一致层=" + std::to_string(li));
            }
            r.page_bytes += x.idx_bytes;
        }
        if (x.ssm_bytes != y.ssm_bytes) return fail("ssm 字节数不同");
        if (x.ssm_bytes > 0) {
            const int ca = a.ssm_state_cur[li] ? 1 : 0;
            const int cb = b.ssm_state_cur[li] ? 1 : 0;
            if (std::memcmp(x.ssm[ca], y.ssm[cb], static_cast<std::size_t>(x.ssm_bytes)) != 0) {
                return fail("SSM state 活跃缓冲不逐位一致层=" + std::to_string(li));
            }
            r.ssm_bytes += x.ssm_bytes;
            if (compare_inactive) {
                const int oa = ca ? 0 : 1;
                const int ob = cb ? 0 : 1;
                if (std::memcmp(x.ssm[oa], y.ssm[ob], static_cast<std::size_t>(x.ssm_bytes)) !=
                    0) {
                    return fail("SSM state 非活跃缓冲不逐位一致层=" + std::to_string(li));
                }
                r.ssm_bytes += x.ssm_bytes;
            }
        }
        if (x.conv_bytes != y.conv_bytes) return fail("conv 字节数不同");
        if (x.conv_bytes > 0) {
            const int ca = a.ssm_conv_cur[li] ? 1 : 0;
            const int cb = b.ssm_conv_cur[li] ? 1 : 0;
            if (std::memcmp(x.conv[ca], y.conv[cb], static_cast<std::size_t>(x.conv_bytes)) != 0) {
                return fail("SSM conv 活跃缓冲不逐位一致层=" + std::to_string(li));
            }
            r.conv_bytes += x.conv_bytes;
            if (compare_inactive) {
                const int oa = ca ? 0 : 1;
                const int ob = cb ? 0 : 1;
                if (std::memcmp(x.conv[oa], y.conv[ob], static_cast<std::size_t>(x.conv_bytes)) !=
                    0) {
                    return fail("SSM conv 非活跃缓冲不逐位一致层=" + std::to_string(li));
                }
                r.conv_bytes += x.conv_bytes;
            }
        }
        if (x.ple_hist_bytes != y.ple_hist_bytes) return fail("ple_hist 字节数不同");
        if (x.ple_hist_bytes > 0) {
            const int ca = a.ple_hist_cur[li] ? 1 : 0;
            const int cb = b.ple_hist_cur[li] ? 1 : 0;
            if (std::memcmp(x.ple_hist[ca], y.ple_hist[cb],
                            static_cast<std::size_t>(x.ple_hist_bytes)) != 0) {
                return fail("PLE hist 活跃缓冲不逐位一致层=" + std::to_string(li));
            }
            r.hist_bytes += x.ple_hist_bytes;
            if (compare_inactive) {
                const int oa = ca ? 0 : 1;
                const int ob = cb ? 0 : 1;
                if (std::memcmp(x.ple_hist[oa], y.ple_hist[ob],
                                static_cast<std::size_t>(x.ple_hist_bytes)) != 0) {
                    return fail("PLE hist 非活跃缓冲不逐位一致层=" + std::to_string(li));
                }
                r.hist_bytes += x.ple_hist_bytes;
            }
        }
    }
    *out = r;
    return true;
}

// ---------------------------------------------------------------------------
// A1. env 契约（默认关 = 现路径零变化）
// ---------------------------------------------------------------------------

void testEnvContract(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "prefix_env_contract";
    bool ok = true;
    std::string why;
    std::string info;
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const engine::Qwen4expPrefixFingerprint fp = makeFp("tenant-A", "qwen4-main", "chatml-v1");
    const std::vector<std::int32_t> tokens = makeTokens(160, 100);
    const std::vector<int32_t> attns = attnLayers(plan);

    // 1) 默认（QWEN4EXP_PREFIX 未设）：lookup Disabled、register 拒收、
    //    prefix_open 等价普通 open（不查索引、不续起）。
    {
        EnvGuard p1("QWEN4EXP_PREFIX", nullptr);
        EnvGuard p2("QWEN4EXP_PAGED", "1");
        EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
        engine::Qwen4expPrefixIndex idx(fx.pool);
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, tokens.data(), 128);
        if (lk.outcome != engine::Qwen4expPrefixOutcome::Disabled || lk.hit ||
            lk.matched_tokens != 0) {
            fail("默认（未设 env）lookup 应 Disabled");
        }
        engine::Qwen4expPrefixStats stt;
        idx.stats(&stt);
        if (stt.lookups != 0 || stt.checkpoints != 0) fail("默认 lookup 不应计入统计");

        Qwen4expSession plain, pref;
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 512, plain);
        if (!st.ok()) fail("默认 open 失败: " + st.message);
        if (ok) {
            engine::Qwen4expPrefixOpenResult res;
            res.lookup.outcome = engine::Qwen4expPrefixOutcome::Hit;  // 脏置，验证被重置
            st = engine::qwen4exp_prefix_open_session(fx.pool, plan, idx, fp, tokens.data(), 128,
                                                      512, pref, &res);
            if (!st.ok()) {
                fail("默认 prefix_open 失败: " + st.message);
            } else {
                if (res.lookup.outcome != engine::Qwen4expPrefixOutcome::Disabled ||
                    res.lookup.hit || res.seeded_tokens != 0) {
                    fail("默认 prefix_open 结果应 Disabled/0");
                }
                if (pref.position != 0 || !pref.tokens_seen.empty() || !pref.paged ||
                    pref.page_tokens != 32) {
                    fail("默认 prefix_open 应等同普通 paged open");
                }
                engine::Qwen4expPageStats psPlain, psPref;
                if (engine::qwen4exp_session_page_stats(plain, &psPlain).ok() &&
                    engine::qwen4exp_session_page_stats(pref, &psPref).ok()) {
                    if (psPlain.kv_pages != psPref.kv_pages ||
                        psPlain.idx_pages != psPref.idx_pages ||
                        psPlain.shared_pages != 0 || psPref.shared_pages != 0 ||
                        psPlain.refs_total != psPref.refs_total) {
                        fail("默认 prefix_open 与普通 open 页布局不等价");
                    }
                } else {
                    fail("page_stats 失败");
                }
            }
        }
        if (ok) {
            std::uint64_t id = 777;
            st = idx.register_checkpoint(plan, plain, fp, &id);
            if (st.code != engine::HybridCode::InvalidArgument || id != 0) {
                fail("默认关 register 应 InvalidArgument 且 out_id=0");
            }
        }
        engine::release_qwen4exp_session(fx.pool, &plain);
        engine::release_qwen4exp_session(fx.pool, &pref);
    }

    // 2) env 取值契约：关值 → Disabled；开值 → 生效（无域 → DomainMiss）；非法值 → 拒收。
    if (ok) {
        const char* offs[] = {"0", "false", "off"};
        const char* ons[] = {"1", "true", "on"};
        for (const char* v : offs) {
            EnvGuard p1("QWEN4EXP_PREFIX", v);
            EnvGuard p2("QWEN4EXP_PAGED", "1");
            engine::Qwen4expPrefixIndex idx(fx.pool);
            const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, tokens.data(), 128);
            if (lk.outcome != engine::Qwen4expPrefixOutcome::Disabled) {
                fail(std::string("QWEN4EXP_PREFIX=") + v + " 应视为关");
                break;
            }
        }
        for (const char* v : ons) {
            if (!ok) break;
            EnvGuard p1("QWEN4EXP_PREFIX", v);
            EnvGuard p2("QWEN4EXP_PAGED", "1");
            engine::Qwen4expPrefixIndex idx(fx.pool);
            const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, tokens.data(), 128);
            if (lk.outcome != engine::Qwen4expPrefixOutcome::DomainMiss) {
                fail(std::string("QWEN4EXP_PREFIX=") + v + " 应启用（空索引 → domain_miss）");
                break;
            }
        }
        {
            EnvGuard p1("QWEN4EXP_PREFIX", "maybe");
            EnvGuard p2("QWEN4EXP_PAGED", "1");
            engine::Qwen4expPrefixIndex idx(fx.pool);
            Qwen4expSession s;
            engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                fx.pool, plan, idx, fp, tokens.data(), 128, 512, s, nullptr);
            if (st.code != engine::HybridCode::InvalidArgument) {
                fail("非法 QWEN4EXP_PREFIX=maybe 未被 prefix_open 拒收");
            }
            engine::release_qwen4exp_session(fx.pool, &s);
            Qwen4expSession s2;
            st = engine::open_qwen4exp_session(fx.pool, plan, 512, s2);
            if (st.ok()) {
                std::uint64_t id = 0;
                st = idx.register_checkpoint(plan, s2, fp, &id);
                if (st.code != engine::HybridCode::InvalidArgument || id != 0) {
                    fail("非法 QWEN4EXP_PREFIX=maybe 未被 register 拒收");
                }
            } else {
                fail("open 失败: " + st.message);
            }
            engine::release_qwen4exp_session(fx.pool, &s2);
            const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, tokens.data(), 128);
            if (lk.outcome != engine::Qwen4expPrefixOutcome::Disabled) {
                fail("非法 QWEN4EXP_PREFIX 下 lookup 应为 Disabled");
            }
        }
    }

    // 3) 开 + 未登记（空索引）：prefix_open 普通打开（position=0、零共享页、无续起），
    //    outcome = DomainMiss（该 domain 尚无索引分区）。
    if (ok) {
        EnvGuard p1("QWEN4EXP_PREFIX", "1");
        EnvGuard p2("QWEN4EXP_PAGED", "1");
        EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
        engine::Qwen4expPrefixIndex idx(fx.pool);
        Qwen4expSession s;
        engine::Qwen4expPrefixOpenResult res;
        engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
            fx.pool, plan, idx, fp, tokens.data(), 128, 512, s, &res);
        if (!st.ok()) {
            fail("开+未登记 prefix_open 失败: " + st.message);
        } else {
            if (res.lookup.outcome != engine::Qwen4expPrefixOutcome::DomainMiss ||
                res.lookup.hit || res.seeded_tokens != 0) {
                fail("空索引应 DomainMiss 且零续起");
            }
            if (s.position != 0 || !s.tokens_seen.empty()) fail("未登记应从头开始");
            engine::Qwen4expPageStats ps;
            if (!engine::qwen4exp_session_page_stats(s, &ps).ok() || ps.shared_pages != 0 ||
                ps.kv_pages != static_cast<std::uint64_t>(attns.size())) {
                fail("未登记不应共享页（仅每层页 0）");
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }

    // 4) 非法登记参数（paged + prefix 开）：空 domain / L=0 / L=32 / 活动分支 /
    //    out_id 空 / 非分页会话 → 各 InvalidArgument。
    if (ok) {
        EnvGuard p1("QWEN4EXP_PREFIX", "1");
        EnvGuard p2("QWEN4EXP_PAGED", "1");
        EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
        engine::Qwen4expPrefixIndex idx(fx.pool);
        std::uint64_t id = 0;
        Qwen4expSession s;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 512, s).ok()) {
            fail("open 失败");
        }
        if (ok) {
            std::string err;
            if (!seedOfflineSession(fx, plan, s, tokens, 64, 0x40, err)) fail("seed: " + err);
        }
        if (ok) {
            engine::HybridStatus st = idx.register_checkpoint(
                plan, s, makeFp("", "qwen4-main", "chatml-v1"), &id);
            if (st.code != engine::HybridCode::InvalidArgument || id != 0) fail("空 domain 未拒收");
            st = idx.register_checkpoint(plan, s, fp, nullptr);
            if (st.code != engine::HybridCode::InvalidArgument) fail("out_id 空未拒收");
            Qwen4expSession s32;
            if (engine::open_qwen4exp_session(fx.pool, plan, 512, s32).ok()) {
                s32.position = 32;
                s32.tokens_seen.assign(32, 1);
                st = idx.register_checkpoint(plan, s32, fp, &id);
                if (st.code != engine::HybridCode::InvalidArgument || id != 0) {
                    fail("L=32（非 64 倍数）未拒收");
                }
                s32.position = 0;
                s32.tokens_seen.clear();
                st = idx.register_checkpoint(plan, s32, fp, &id);
                if (st.code != engine::HybridCode::InvalidArgument || id != 0) {
                    fail("L=0 未拒收");
                }
            } else {
                fail("open s32 失败");
            }
            engine::release_qwen4exp_session(fx.pool, &s32);
            // 活动分支（Sample 分支离线可用）：先 branch 再登记 → 拒收。
            if (engine::branch_qwen4exp_session(fx.pool, plan, s, engine::kQwen4expStateSample)
                    .ok()) {
                st = idx.register_checkpoint(plan, s, fp, &id);
                if (st.code != engine::HybridCode::InvalidArgument || id != 0) {
                    fail("活动分支未拒收");
                }
                engine::accept_qwen4exp_session(fx.pool, plan, s, engine::kQwen4expStateSample);
            } else {
                fail("branch(Sample) 失败");
            }
            // 合法：返回 id>0。
            if (ok) {
                st = idx.register_checkpoint(plan, s, fp, &id);
                if (!st.ok() || id == 0) {
                    fail("合法登记失败: " + st.message);
                } else if (idx.checkpoint_count() != 1 ||
                           idx.checkpoint_count("tenant-A") != 1) {
                    fail("checkpoint_count 不符");
                }
            }
            // N1 指纹调用方契约的模块侧校验：domain/model/templ 非空、无 NUL、
            // 各 ≤ kQwen4expPrefixFingerprintMaxBytes；失败不建任何结构、不改计数。
            if (ok) {
                std::string longStr(engine::kQwen4expPrefixFingerprintMaxBytes + 1, 'x');
                std::string nulStr = "chatml-v1";
                nulStr.push_back('\0');
                nulStr += "x";
                struct BadFp {
                    engine::Qwen4expPrefixFingerprint fp;
                    const char* what;
                };
                const BadFp bads[] = {
                    {makeFp("tenant-A", "", "chatml-v1"), "空 model"},
                    {makeFp("tenant-A", "qwen4-main", ""), "空 templ"},
                    {makeFp(longStr, "qwen4-main", "chatml-v1"), "domain 257 字节"},
                    {makeFp("tenant-A", longStr, "chatml-v1"), "model 257 字节"},
                    {makeFp("tenant-A", "qwen4-main", longStr), "templ 257 字节"},
                    {makeFp("tenant-A", "qwen4-main", nulStr), "templ 含 NUL"},
                };
                for (const auto& b : bads) {
                    if (!ok) break;
                    std::uint64_t bid = 99;
                    const engine::HybridStatus bst = idx.register_checkpoint(plan, s, b.fp, &bid);
                    if (bst.code != engine::HybridCode::InvalidArgument || bid != 0) {
                        fail(std::string("指纹校验未拒收: ") + b.what);
                    }
                }
                engine::Qwen4expPrefixStats stt;
                idx.stats(&stt);
                if (ok && (stt.checkpoints != 1 || stt.nodes != 1 ||
                           stt.fingerprint_trees != 1 || stt.domains != 1 ||
                           idx.checkpoint_count("tenant-A") != 1)) {
                    fail("指纹非法登记不应建结构/改计数（nodes=1/trees=1/domains=1/checkpoints=1）");
                }
                // 边界：恰好 256 字节的 templ 合法 → 独立指纹树登记成功并可命中。
                if (ok) {
                    const std::string maxStr(engine::kQwen4expPrefixFingerprintMaxBytes, 'm');
                    const engine::Qwen4expPrefixFingerprint fpMax =
                        makeFp("tenant-A", "qwen4-main", maxStr);
                    std::uint64_t mid = 0;
                    const engine::HybridStatus mst = idx.register_checkpoint(plan, s, fpMax, &mid);
                    if (!mst.ok() || mid == 0) {
                        fail("256 字节 templ 合法登记应成功: " + mst.message);
                    } else {
                        engine::Qwen4expPrefixStats ast;
                        idx.stats(&ast);
                        if (ast.checkpoints != 2 || ast.fingerprint_trees != 2 || ast.nodes != 2) {
                            fail("256 字节指纹登记计数不符（checkpoints=2 trees=2 nodes=2）");
                        }
                        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpMax, tokens.data(), 64);
                        if (!lk.hit || lk.checkpoint_id != mid || lk.matched_tokens != 64) {
                            fail("256 字节 templ 指纹树应可命中 64");
                        }
                        // 与 tenant-A 原指纹树互不串：原 fp 查 64 仍命中原 id。
                        const engine::Qwen4expPrefixLookup lk0 = idx.lookup(fp, tokens.data(), 64);
                        if (!lk0.hit || lk0.checkpoint_id != id) {
                            fail("256 字节模板树不应污染原指纹树");
                        }
                    }
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);

        // 非分页会话登记 → InvalidArgument。
        if (ok) {
            EnvGuard p4("QWEN4EXP_PAGED", "0");
            Qwen4expSession np;
            engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 512, np);
            if (!st.ok()) {
                fail("非分页 open 失败: " + st.message);
            } else {
                np.position = 64;
                np.tokens_seen.assign(tokens.begin(), tokens.begin() + 64);
                std::uint64_t id2 = 0;
                st = idx.register_checkpoint(plan, np, fp, &id2);
                if (st.code != engine::HybridCode::InvalidArgument || id2 != 0) {
                    fail("非分页会话登记未拒收");
                }
            }
            engine::release_qwen4exp_session(fx.pool, &np);
        }
        idx.clear();
    }

    // 5) 命中但分页关闭 → prefix_open 拒收（不静默退化为全量算），out 已释放。
    if (ok) {
        EnvGuard p1("QWEN4EXP_PREFIX", "1");
        EnvGuard p2("QWEN4EXP_PAGED", "1");
        EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
        engine::Qwen4expPrefixIndex idx(fx.pool);
        std::uint64_t id = 0;
        std::string err;
        if (!registerOffline(fx, plan, idx, fp, tokens, 64, &id, err)) {
            fail("registerOffline: " + err);
        }
        if (ok) {
            EnvGuard p4("QWEN4EXP_PAGED", "0");
            Qwen4expSession s;
            engine::Qwen4expPrefixOpenResult res;
            engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                fx.pool, plan, idx, fp, tokens.data(), 128, 512, s, &res);
            if (st.code != engine::HybridCode::InvalidArgument) {
                fail("命中但非分页会话未被拒收");
            } else if (!s.kv_pages.empty() || !s.clear_ranges.empty() || s.paged) {
                fail("拒收后 out 未释放");
            } else if (!res.lookup.hit || res.seeded_tokens != 0) {
                fail("拒收时 result 应保留命中信息且 seeded=0");
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
        idx.clear();
    }

    if (ok && fx.pool.stats().liveBytes != baseLive) {
        fail("收尾池未回到基线: live=" + ll(fx.pool.stats().liveBytes) + " base=" + ll(baseLive));
    }
    if (ok) info = "默认关 Disabled/普通 open/登记拒收；env 取值与非法值；空索引 DomainMiss；非法登记参数 5 类拒收；命中+非分页拒收";
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A2. 守卫：同域最长精确前缀 + 异租户 / 变模板 / 哈希冲突均不复用
// ---------------------------------------------------------------------------

void testOfflineGuards(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "prefix_offline_guards";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<int> attns = attnLayers(plan);
    const std::uint64_t attnCount = static_cast<std::uint64_t>(attns.size());
    engine::Qwen4expPrefixIndex idx(fx.pool);

    const auto fpA = makeFp("tenant-A", "qwen4-main", "chatml-v1");
    const auto fpNoChk = makeFp("tenant-A", "qwen4-nochk", "chatml-v1");
    const std::vector<std::int32_t> P128 = makeTokens(128, 100);  // 块 B0=[0,64) B1=[64,128)
    const std::vector<std::int32_t> P64(P128.begin(), P128.begin() + 64);
    std::vector<std::int32_t> P160 = P128;
    {
        const std::vector<std::int32_t> suf = makeTokens(32, 900);
        P160.insert(P160.end(), suf.begin(), suf.end());
    }
    // 64 精确 + 64 不同（第二块哈希无候选）：最长命中 64，第二块被粗筛但无候选。
    std::vector<std::int32_t> P64plus64(P64);
    {
        const std::vector<std::int32_t> other = makeTokens(64, 600);
        P64plus64.insert(P64plus64.end(), other.begin(), other.end());
    }
    std::vector<std::int32_t> P64diff = P64;
    P64diff[10] += 1;  // block0 内一位不同

    std::string err;
    std::uint64_t id64 = 0, id128 = 0;
    if (ok && !registerOffline(fx, plan, idx, fpA, P128, 64, &id64, err, 0x40)) {
        fail("register 64: " + err);
    }
    if (ok && !registerOffline(fx, plan, idx, fpA, P128, 128, &id128, err, 0x50)) {
        fail("register 128: " + err);
    }
    if (ok && (id64 == 0 || id128 == 0 || id64 == id128)) fail("检查点 id 应非零且不同");
    // 同域不同模型指纹树：只登记 128（用来观察 NoCheckpoint 与深层冲突无回退）。
    std::uint64_t idNoChk = 0;
    if (ok && !registerOffline(fx, plan, idx, fpNoChk, P128, 128, &idNoChk, err, 0x60)) {
        fail("register no-chk: " + err);
    }
    if (ok && (idx.checkpoint_count() != 3 || idx.checkpoint_count("tenant-A") != 3)) {
        fail("tenant-A 应有 3 个检查点");
    }

    // ---- 同域最长精确前缀 ----
    if (ok) {
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P64.data(), 64);
        if (!lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::Hit ||
            lk.matched_tokens != 64 || lk.checkpoint_id != id64 || lk.blocks_matched != 1 ||
            lk.blocks_hashed != 1 || lk.hash_collisions != 0) {
            fail("64 前缀应命中 64（id64）");
        }
    }
    if (ok) {
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P128.data(), 128);
        if (!lk.hit || lk.matched_tokens != 128 || lk.checkpoint_id != id128 ||
            lk.blocks_matched != 2 || lk.blocks_hashed != 2) {
            fail("128 前缀应命中 128（id128，最长）");
        }
    }
    if (ok) {
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P160.data(), 160);
        if (!lk.hit || lk.matched_tokens != 128 || lk.checkpoint_id != id128 ||
            lk.blocks_hashed != 2) {
            fail("128 前缀 + 32 后缀应命中 128");
        }
    }
    if (ok) {
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P64plus64.data(), 128);
        if (!lk.hit || lk.matched_tokens != 64 || lk.checkpoint_id != id64 ||
            lk.blocks_matched != 1 || lk.blocks_hashed != 2 || lk.hash_collisions != 0) {
            fail("64 前缀 + 64 不同后缀应最长命中 64");
        }
    }
    if (ok) {
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P64diff.data(), 64);
        if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::NoMatch ||
            lk.matched_tokens != 0 || lk.blocks_hashed != 1 || lk.hash_collisions != 0) {
            fail("首块一位不同应 NoMatch（非冲突）");
        }
    }
    if (ok) {
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P64.data(), 63);
        if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::NoMatch || lk.blocks_hashed != 0) {
            fail("前缀不足 64 应 NoMatch 且不粗筛块");
        }
    }
    if (ok) {
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpNoChk, P64.data(), 64);
        if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::NoCheckpoint ||
            lk.blocks_matched != 1 || lk.checkpoint_id != 0) {
            fail("块匹配但未挂检查点应 NoCheckpoint");
        }
    }

    // ---- 异租户（domain 分区：跨域检索不可能） ----
    if (ok) {
        engine::Qwen4expPrefixStats before;
        idx.stats(&before);
        const auto fpB = makeFp("tenant-B", "qwen4-main", "chatml-v1");
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fpB, P128.data(), 128);
        if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::DomainMiss ||
            lk.matched_tokens != 0 || lk.checkpoint_id != 0 || lk.blocks_hashed != 0 ||
            lk.blocks_matched != 0) {
            fail("异租户应 DomainMiss（不粗筛任何块、零命中）");
        }
        engine::Qwen4expPrefixStats after;
        idx.stats(&after);
        if (after.domain_misses != before.domain_misses + 1 ||
            after.hits != before.hits) {
            fail("异租户未计入 domain_misses");
        }
        if (idx.checkpoint_count("tenant-B") != 0) fail("tenant-B 不应有检查点");
        Qwen4expSession s;
        engine::Qwen4expPrefixOpenResult res;
        engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
            fx.pool, plan, idx, fpB, P160.data(), 160, 512, s, &res);
        if (!st.ok()) {
            fail("异租户 prefix_open 应普通打开却失败: " + st.message);
        } else {
            if (res.lookup.outcome != engine::Qwen4expPrefixOutcome::DomainMiss ||
                res.seeded_tokens != 0 || s.position != 0 ||
                !s.tokens_seen.empty()) {
                fail("异租户 prefix_open 不应续起");
            }
            engine::Qwen4expPageStats ps;
            if (!engine::qwen4exp_session_page_stats(s, &ps).ok() ||
                ps.shared_pages != 0 || ps.kv_pages != attnCount || ps.refs_total != 2 * attnCount) {
                fail("异租户不应共享任何页");
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }

    // ---- N1 指纹契约：同 domain、同 token 序列，任一指紋维度变一位 → 不复用 ----
    // （templ/model/precision 三个维度各变一位 + templ 仅改版本后缀；契约要求 templ
    // 覆盖 prompt 模板 + tokenizer + BOS/EOS + PLE n-gram + KV dtype，见 hpp 头注）
    {
        struct FpVariant {
            engine::Qwen4expPrefixFingerprint fp;
            const char* what;
        };
        engine::Qwen4expPrefixFingerprint fpPrec = fpA;
        fpPrec.precision = 1;  // 精度指纹维度（当前常量占位，但参与 key：占位值不同也不复用）
        const FpVariant variants[] = {
            {makeFp("tenant-A", "qwen4-main", "chatml-v2"), "变模板（chatml-v2）"},
            {makeFp("tenant-A", "qwen4-main", "chatml-v1-extra"), "变模板（只多版本后缀）"},
            {makeFp("tenant-A", "qwen4-other", "chatml-v1"), "变模型（不同 model 指纹）"},
            {fpPrec, "变精度占位（precision=1）"},
        };
        engine::Qwen4expPrefixStats baseStats;
        idx.stats(&baseStats);
        for (const auto& v : variants) {
            if (!ok) break;
            engine::Qwen4expPrefixStats before;
            idx.stats(&before);
            const engine::Qwen4expPrefixLookup lk = idx.lookup(v.fp, P128.data(), 128);
            if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::FingerprintMiss ||
                lk.blocks_hashed != 0 || lk.blocks_matched != 0 || lk.matched_tokens != 0 ||
                lk.hash_collisions != 0 || lk.checkpoint_id != 0) {
                fail(std::string(v.what) + "应 FingerprintMiss（零粗筛、零命中）");
                break;
            }
            engine::Qwen4expPrefixStats after;
            idx.stats(&after);
            if (after.fingerprint_misses != before.fingerprint_misses + 1 ||
                after.hits != before.hits || after.lookups != before.lookups + 1) {
                fail(std::string(v.what) + "未计入 fingerprint_misses");
                break;
            }
            // 契约维度：同 domain 的其他指纹树不被污染（域内检查点数/树数/节点数不变）。
            if (after.fingerprint_trees != before.fingerprint_trees ||
                after.nodes != before.nodes || after.domains != before.domains ||
                idx.checkpoint_count("tenant-A") != 3) {
                fail(std::string(v.what) + " lookup 不应改索引结构");
                break;
            }
            Qwen4expSession s;
            engine::Qwen4expPrefixOpenResult res;
            engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                fx.pool, plan, idx, v.fp, P160.data(), 160, 512, s, &res);
            if (!st.ok()) {
                fail(std::string(v.what) + " prefix_open 失败: " + st.message);
            } else {
                if (res.lookup.outcome != engine::Qwen4expPrefixOutcome::FingerprintMiss ||
                    res.lookup.hit || res.seeded_tokens != 0 || s.position != 0 ||
                    !s.tokens_seen.empty()) {
                    fail(std::string(v.what) + "不应续起");
                }
                engine::Qwen4expPageStats ps;
                if (!engine::qwen4exp_session_page_stats(s, &ps).ok() ||
                    ps.shared_pages != 0 || ps.kv_pages != attnCount) {
                    fail(std::string(v.what) + "不应共享页（仅每层页 0）");
                }
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
        engine::Qwen4expPrefixStats endStats;
        idx.stats(&endStats);
        if (ok && (endStats.fingerprint_trees != baseStats.fingerprint_trees ||
                   endStats.nodes != baseStats.nodes || endStats.checkpoints != baseStats.checkpoints)) {
            fail("指纹契约用例后索引结构/检查点数被改");
        }
    }

    // ---- 哈希冲突（注入常量哈希：所有块哈希相同）----
    if (ok) {
        idx.set_hash_function(&collideConstantHash, nullptr);
        const auto fpC = makeFp("tenant-collide", "m-collide", "t-collide");
        std::uint64_t cid64 = 0, cid128 = 0;
        std::string cerr;
        if (!registerOffline(fx, plan, idx, fpC, P128, 64, &cid64, cerr, 0x70)) {
            fail("碰撞树 register 64: " + cerr);
        }
        if (ok && !registerOffline(fx, plan, idx, fpC, P128, 128, &cid128, cerr, 0x78)) {
            fail("碰撞树 register 128: " + cerr);
        }
        // 根级冲突：P2 首块与 P128 不同，但常量哈希相同 → 桶内逐 token 不符 → 不命中。
        const std::vector<std::int32_t> P2 = makeTokens(128, 555);
        if (ok) {
            engine::Qwen4expPrefixStats before;
            idx.stats(&before);
            const engine::Qwen4expPrefixLookup lk = idx.lookup(fpC, P2.data(), 128);
            if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::HashCollision ||
                lk.matched_tokens != 0 || lk.checkpoint_id != 0 || lk.blocks_matched != 0 ||
                lk.hash_collisions != 1 || lk.blocks_hashed != 1) {
                fail("根级哈希冲突应 HashCollision 且不命中");
            }
            engine::Qwen4expPrefixStats after;
            idx.stats(&after);
            if (after.hash_collision_misses != before.hash_collision_misses + 1 ||
                after.hits != before.hits) {
                fail("哈希冲突未计入 hash_collision_misses");
            }
        }
        // 深层冲突 + 精确回退：P2b = B0 + 不同 B1'（块 0 完全相同、块 1 冲突）。
        std::vector<std::int32_t> P2b = P64;
        {
            const std::vector<std::int32_t> otherB1 = makeTokens(64, 800);
            P2b.insert(P2b.end(), otherB1.begin(), otherB1.end());
        }
        if (ok) {
            const engine::Qwen4expPrefixLookup lk = idx.lookup(fpC, P2b.data(), 128);
            if (!lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::Hit ||
                lk.matched_tokens != 64 || lk.checkpoint_id != cid64 ||
                lk.blocks_matched != 1 || lk.blocks_hashed != 2 || lk.hash_collisions != 1) {
                fail("深层冲突应回退命中已精确匹配的 64（不误命中 128）");
            }
        }
        if (ok) {
            Qwen4expSession s;
            engine::Qwen4expPrefixOpenResult res;
            engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                fx.pool, plan, idx, fpC, P2b.data(), 128, 512, s, &res);
            if (!st.ok()) {
                fail("深层冲突 prefix_open 失败: " + st.message);
            } else {
                if (!res.lookup.hit || res.lookup.matched_tokens != 64 ||
                    res.seeded_tokens != 64 || s.position != 64 ||
                    s.tokens_seen != P64) {
                    fail("深层冲突续起应只复用精确的 64 前缀");
                }
                engine::Qwen4expPageStats ps;
                if (engine::qwen4exp_session_page_stats(s, &ps).ok() && ok) {
                    // 64 token @页 32 = 每层 2 页；只共享检查点 @64 的两页/层（不碰 128 的页）。
                    if (ps.kv_pages != 2 * attnCount || ps.idx_pages != 2 * attnCount) {
                        fail("续起会话页数应只有 64 段（每层 2 页 kv/idx）");
                    }
                    if (ok && ps.shared_pages != 4 * attnCount) {
                        fail("续起会话应只共享 64 段页（每层 2 页 kv+idx）");
                    }
                    const int il0 = attns.empty() ? 0 : attns.front();
                    const std::size_t li0 = static_cast<std::size_t>(il0);
                    if (ok && s.kv_pages[li0].size() > 2 && s.kv_pages[li0][2] != nullptr) {
                        fail("续起会话不应持有 128 段的第 3 页（未误用 128 检查点）");
                    }
                }
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
        if (ok) {
            Qwen4expSession s;
            engine::Qwen4expPrefixOpenResult res;
            engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                fx.pool, plan, idx, fpC, P2.data(), 128, 512, s, &res);
            if (!st.ok()) {
                fail("根级冲突 prefix_open 失败: " + st.message);
            } else {
                if (res.lookup.outcome != engine::Qwen4expPrefixOutcome::HashCollision ||
                    res.seeded_tokens != 0 || s.position != 0 || !s.tokens_seen.empty()) {
                    fail("根级冲突不应续起");
                }
                engine::Qwen4expPageStats ps;
                if (engine::qwen4exp_session_page_stats(s, &ps).ok() &&
                    (ps.shared_pages != 0 || ps.kv_pages != attnCount)) {
                    fail("根级冲突不应共享页");
                }
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
        // 独立树：只登记 128（无 64 检查点）——深层冲突无回退 → HashCollision 不命中。
        if (ok) {
            const auto fpC2 = makeFp("tenant-collide", "m-collide-2", "t-collide");
            std::uint64_t cidOnly128 = 0;
            if (!registerOffline(fx, plan, idx, fpC2, P128, 128, &cidOnly128, cerr, 0x80)) {
                fail("碰撞树2 register: " + cerr);
            }
            if (ok) {
                const engine::Qwen4expPrefixLookup lk = idx.lookup(fpC2, P2b.data(), 128);
                if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::HashCollision ||
                    lk.matched_tokens != 0 || lk.blocks_matched != 1 || lk.hash_collisions != 1 ||
                    lk.checkpoint_id != 0) {
                    fail("深层冲突无可用检查点应 HashCollision 不命中（不误用 128）");
                }
                Qwen4expSession s;
                engine::Qwen4expPrefixOpenResult res;
                engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                    fx.pool, plan, idx, fpC2, P2b.data(), 128, 512, s, &res);
                if (st.ok()) {
                    if (res.seeded_tokens != 0 || s.position != 0) fail("深层冲突无回退不应续起");
                    engine::Qwen4expPageStats ps;
                    if (engine::qwen4exp_session_page_stats(s, &ps).ok() && ps.shared_pages != 0) {
                        fail("深层冲突无回退不应共享页");
                    }
                } else {
                    fail("prefix_open 失败: " + st.message);
                }
                engine::release_qwen4exp_session(fx.pool, &s);
            }
        }
        idx.set_hash_function(nullptr, nullptr);
    }

    if (ok) {
        engine::Qwen4expPrefixStats stt;
        idx.stats(&stt);
        info = "最长精确前缀 64/128/160/96/一位不同/不足 64/无检查点；守卫：异租户 domain_miss、变模板/变模型 fingerprint_miss、哈希冲突根级不命中+深层回退 64 且不误用 128（三守卫零共享页、零续起）；lookups=" +
               ll(stt.lookups) + " hits=" + ll(stt.hits) +
               " domain_misses=" + ll(stt.domain_misses) +
               " fingerprint_misses=" + ll(stt.fingerprint_misses) +
               " hash_collision_misses=" + ll(stt.hash_collision_misses);
    }
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        fail("收尾池未回到基线");
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A3. 检查点页引用计数 / 快照恢复 / 上限 / 替换 / 移除（验收 4）
// ---------------------------------------------------------------------------

void testOfflineCheckpointRefcount(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "prefix_offline_checkpoint_refcount";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<int> attns = attnLayers(plan);
    const std::uint64_t attnCount = static_cast<std::uint64_t>(attns.size());
    const auto fp = makeFp("tenant-A", "qwen4-main", "chatml-v1");
    const std::vector<std::int32_t> P128 = makeTokens(128, 100);
    const std::vector<std::int32_t> P64(P128.begin(), P128.begin() + 64);
    std::vector<std::int32_t> P160 = P128;
    {
        const std::vector<std::int32_t> suf = makeTokens(32, 900);
        P160.insert(P160.end(), suf.begin(), suf.end());
    }
    engine::Qwen4expPrefixIndex idx(fx.pool);
    {
        engine::Qwen4expPrefixLimits lim = idx.limits();
        if (lim.max_checkpoints_total != 64 || lim.max_checkpoints_per_domain != 32) {
            fail("默认上限应为 64/32");
        }
    }
    const std::uint32_t P = 32;  // 默认页
    const std::uint32_t L = 128;
    const std::uint64_t pagesPerLayer = (L + P - 1) / P;  // 4

    // 1) 源会话 A：128 token（每层 4 页 KV+idx），种入可区分内容。
    Qwen4expSession A;
    {
        engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 512, A);
        if (!st.ok()) {
            report(name, false, "open A: " + st.message);
            return;
        }
        std::string err;
        if (!seedOfflineSession(fx, plan, A, P128, L, 0x40, err)) {
            report(name, false, "seed A: " + err);
            engine::release_qwen4exp_session(fx.pool, &A);
            return;
        }
    }
    const std::uint64_t liveA = fx.pool.stats().liveBytes;
    std::vector<PageSnap> snapA;
    snapshotPages(A, snapA);
    const std::uint64_t expectedPages = pagesPerLayer * attnCount;  // 每表（kv 或 idx）
    {
        engine::Qwen4expPageStats ps;
        if (!engine::qwen4exp_session_page_stats(A, &ps).ok()) fail("page_stats A 失败");
        if (ps.kv_pages != expectedPages || ps.idx_pages != expectedPages ||
            ps.shared_pages != 0 || ps.refs_total != 2 * expectedPages) {
            fail("A 初始页统计不符（应 4 页/层/表、无共享、refs=项数）");
        }
    }
    // 期望快照字节（= 各非 ATTN 层活跃态之和，按 I01 branch 口径）。
    std::uint64_t expectedSnap = 0;
    {
        std::vector<engine::Qwen4expStateLayerView> views;
        if (engine::qwen4exp_session_state_views(A, plan, &views).ok()) {
            for (const auto& v : views) {
                expectedSnap += v.ssm_bytes + v.conv_bytes + v.ple_hist_bytes;
            }
        }
    }

    // 2) 登记检查点：页引用 +1（每页 refs=2）、快照缓冲进池。
    std::uint64_t id1 = 0;
    engine::HybridStatus st = idx.register_checkpoint(plan, A, fp, &id1);
    if (!st.ok() || id1 == 0) fail("register id1 失败: " + st.message);
    const std::uint64_t liveAfterReg = fx.pool.stats().liveBytes;
    if (ok) {
        engine::Qwen4expPrefixStats stt;
        idx.stats(&stt);
        if (stt.checkpoints != 1 || stt.nodes != 2 || stt.registrations != 1) {
            fail("登记后 stats 不符（checkpoints=1 nodes=2）");
        }
        if (stt.checkpoint_page_refs != 2 * expectedPages) {
            fail("检查点页引用项数应 = 每层每页 kv+idx = " + ll(2 * expectedPages));
        }
        if (stt.checkpoint_snapshot_bytes < expectedSnap || expectedSnap == 0) {
            fail("检查点快照字节应 >= 活跃态之和");
        }
        if (liveAfterReg - liveA != stt.checkpoint_snapshot_bytes) {
            fail("池增量应恰为快照缓冲字节: delta=" + ll(liveAfterReg - liveA) +
                 " snap=" + ll(stt.checkpoint_snapshot_bytes));
        }
        engine::Qwen4expPageStats ps;
        if (engine::qwen4exp_session_page_stats(A, &ps).ok()) {
            if (ps.shared_pages != 2 * expectedPages ||
                ps.refs_total != 4 * expectedPages) {
                fail("登记后 A 页应全部共享 refs=2（shared=80 refs=160）");
            }
        }
        std::string pw;
        if (!pagesEqualSnap(A, snapA, pw)) fail("登记不应改动页内容: " + pw);
    }

    // 3) 查找命中 + prefix_open 续起 B：页引用再 +1；递归状态 = A 活跃态快照（两块 + cur）。
    if (ok) {
        const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, P160.data(), 160);
        if (!lk.hit || lk.matched_tokens != L || lk.checkpoint_id != id1 ||
            lk.blocks_matched != 2 || lk.blocks_hashed != 2) {
            fail("A 的 128 前缀应命中 id1");
        }
    }
    Qwen4expSession B;
    std::uint64_t snapObserved = 0;
    if (ok) {
        engine::Qwen4expPrefixOpenResult res;
        st = engine::qwen4exp_prefix_open_session(fx.pool, plan, idx, fp, P160.data(), 160, 512, B,
                                                  &res);
        if (!st.ok()) {
            fail("prefix_open B 失败: " + st.message);
        } else {
            if (!res.lookup.hit || res.lookup.checkpoint_id != id1 || res.seeded_tokens != L ||
                B.position != L || B.tokens_seen != P128) {
                fail("B 应从检查点续起 128（result/seeded/position/tokens_seen）");
            }
            engine::Qwen4expPageStats ps;
            if (!engine::qwen4exp_session_page_stats(B, &ps).ok()) {
                fail("page_stats B 失败");
            } else if (ps.kv_pages != expectedPages || ps.idx_pages != expectedPages ||
                       ps.shared_pages != 2 * expectedPages ||
                       ps.refs_total != 6 * expectedPages) {
                fail("B 应共享 L 段页（80 页、每页 refs=3：A+检查点+B）");
            }
            // 页指针同一性：B 与 A 的 L 段页是同一对象（共享，不拷贝）。
            for (int il : attns) {
                if (!ok) break;
                const std::size_t li = static_cast<std::size_t>(il);
                for (std::uint32_t pg = 0; pg < pagesPerLayer && ok; ++pg) {
                    if (B.kv_pages[li][pg].get() != A.kv_pages[li][pg].get() ||
                        B.idx_pages[li][pg].get() != A.idx_pages[li][pg].get()) {
                        fail("B 的页表项应与 A 同页对象（引用共享、零拷贝）");
                    }
                }
            }
            std::uint64_t snapBytes = 0;
            std::string err2;
            if (ok && !verifyResumedRecurrent(plan, A, B, &snapBytes, err2)) {
                fail("B 递归状态未逐字节等于检查点: " + err2);
            } else if (ok && snapBytes != expectedSnap) {
                fail("恢复校验字节数应 = 活跃态之和");
            }
            std::string pw;
            if (ok && !pagesEqualSnap(B, snapA, pw)) fail("B 的 L 段页内容应逐字节等于 A: " + pw);
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            if (ok && (stt.resumed_sessions != 1 || stt.saved_token_steps != L ||
                       stt.hits != 2)) {
                fail("续起计数不符（resumed=1 saved=128 hits=2）");
            }
            if (ok) snapObserved = snapBytes;
        }
    }

    // 4) 写 B 的共享页 → COW 只影响 B 私有页，A / 检查点页逐字节不变。
    if (ok) {
        const int il0 = attns.empty() ? 0 : attns.front();
        const std::size_t li0 = static_cast<std::size_t>(il0);
        Qwen4expPagePtr oldPage = B.kv_pages[li0][2];
        Qwen4expPagePtr newPage;
        st = engine::qwen4exp_paged_writable_page(fx.pool, plan, B, il0, false, 2, &newPage);
        if (!st.ok()) {
            fail("B writable_page 失败: " + st.message);
        } else if (newPage.get() == oldPage.get()) {
            fail("B 写共享页应触发 COW（新页对象）");
        } else {
            oldPage.reset();  // 释放局部旧页句柄（否则 A 页 use_count 临时 +1）
            // 新页 refs=1 在 B 页表里；newPage 局部句柄再持一份 → use_count=2。
            if (newPage.use_count() != 2) {
                fail("COW 后新页应独占（仅 B 页表 + 局部句柄）");
            } else {
                std::memset(newPage->cpu, 0xEE, static_cast<std::size_t>(newPage->bytes));
                std::string pw;
                if (!pagesEqualSnap(A, snapA, pw)) fail("B 写共享页后 A 页被改写: " + pw);
                engine::Qwen4expPageStats psA;
                // B 仍存活：其余 79 页 refs=3（A+检查点+B），被 COW 的那 1 页 refs=2
                // （A+检查点，B 已改持私有新页）→ shared 仍 80、refs_total = 3*80-1 = 239。
                const std::uint64_t allPages = 2 * expectedPages;
                if (engine::qwen4exp_session_page_stats(A, &psA).ok() &&
                    (psA.shared_pages != allPages ||
                     psA.refs_total != 3 * allPages - 1)) {
                    fail("COW 后 A 页引用应为 79 页 refs=3 + 1 页 refs=2: shared=" +
                         ll(psA.shared_pages) + " refs=" + ll(psA.refs_total));
                }
            }
        }
    }

    // 5) 释放 B：引用回落（A 页 refs=2、共享 80）；池回登记后水位。
    engine::release_qwen4exp_session(fx.pool, &B);
    if (ok) {
        engine::Qwen4expPageStats psA;
        if (engine::qwen4exp_session_page_stats(A, &psA).ok() &&
            (psA.shared_pages != 2 * expectedPages || psA.refs_total != 4 * expectedPages)) {
            fail("释放 B 后 A 页引用应回 refs=2");
        }
        if (fx.pool.stats().liveBytes != liveAfterReg) {
            fail("释放 B 后池 liveBytes 应回登记后水位");
        }
    }

    // 6) 再次续起 C（快照/页未损坏）：与 A 活跃态逐字节一致；释放后池回水位。
    if (ok) {
        Qwen4expSession C;
        engine::Qwen4expPrefixOpenResult res;
        st = engine::qwen4exp_prefix_open_session(fx.pool, plan, idx, fp, P160.data(), 160, 512, C,
                                                  &res);
        if (!st.ok()) {
            fail("prefix_open C 失败: " + st.message);
        } else {
            std::uint64_t snapBytes = 0;
            std::string err2;
            if (!verifyResumedRecurrent(plan, A, C, &snapBytes, err2)) {
                fail("C 递归状态与快照不一致: " + err2);
            }
            engine::Qwen4expPageStats psC;
            if (engine::qwen4exp_session_page_stats(C, &psC).ok() &&
                psC.shared_pages != 2 * expectedPages) {
                fail("C 应共享 80 页");
            }
        }
        engine::release_qwen4exp_session(fx.pool, &C);
        if (ok && fx.pool.stats().liveBytes != liveAfterReg) {
            fail("释放 C 后池应回登记后水位");
        }
    }

    // 7) remove_checkpoint：页引用回落（A refs=1、无共享）、快照归还、池回 liveA；
    //    lookup → NoCheckpoint；不存在的 id 幂等、id=0 拒收。
    if (ok) {
        bool removed = false;
        st = idx.remove_checkpoint(id1, &removed);
        if (!st.ok() || !removed) fail("remove_checkpoint 失败或未标记 removed");
        if (ok && idx.checkpoint_count() != 0) fail("移除后 checkpoint_count 应为 0");
        if (ok) {
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            if (stt.checkpoints != 0 || stt.checkpoint_snapshot_bytes != 0 ||
                stt.checkpoint_page_refs != 0 || stt.removed != 1) {
                fail("移除后 stats 应清空检查点计数");
            }
            if (fx.pool.stats().liveBytes != liveA) {
                fail("移除后池应回 liveA（快照+检查点页引用已归还）");
            }
            engine::Qwen4expPageStats psA;
            if (engine::qwen4exp_session_page_stats(A, &psA).ok() &&
                (psA.shared_pages != 0 || psA.refs_total != 2 * expectedPages)) {
                fail("移除后 A 页应回 refs=1、无共享");
            }
            const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, P160.data(), 160);
            if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::NoCheckpoint) {
                fail("移除后 lookup 应 NoCheckpoint（不误用）");
            }
            Qwen4expSession D;
            engine::Qwen4expPrefixOpenResult res;
            st = engine::qwen4exp_prefix_open_session(fx.pool, plan, idx, fp, P160.data(), 160,
                                                      512, D, &res);
            if (!st.ok() || res.seeded_tokens != 0 || D.position != 0) {
                fail("移除后 prefix_open 应退化为全量算");
            }
            engine::release_qwen4exp_session(fx.pool, &D);
            removed = true;
            st = idx.remove_checkpoint(id1, &removed);
            if (!st.ok() || removed) fail("重复移除应幂等（removed=false）");
            st = idx.remove_checkpoint(0, &removed);
            if (st.code != engine::HybridCode::InvalidArgument) fail("remove(0) 应拒收");
            if (ok && fx.pool.stats().liveBytes != liveA) fail("幂等移除后池应仍为 liveA");
        }
    }

    // 8) 上限（每域/全局）与替换；clear 归零归还。
    if (ok) {
        engine::Qwen4expPrefixLimits lim;
        lim.max_checkpoints_total = 2;
        lim.max_checkpoints_per_domain = 1;
        idx.set_limits(lim);
        std::string err;
        std::uint64_t id2 = 0;
        if (!registerOffline(fx, plan, idx, fp, P128, 64, &id2, err, 0x90)) {
            fail("上限用例 register 64: " + err);
        }
        // 同域第二个（不同前缀）：超每域上限。
        if (ok) {
            std::vector<std::int32_t> P64b = makeTokens(64, 2000);
            Qwen4expSession s;
            if (!engine::open_qwen4exp_session(fx.pool, plan, 512, s).ok()) {
                fail("open s 失败");
            } else {
                if (!seedOfflineSession(fx, plan, s, P64b, 64, 0x98, err)) {
                    fail("seed s: " + err);
                } else {
                    std::uint64_t idBad = 555;
                    st = idx.register_checkpoint(plan, s, fp, &idBad);
                    if (st.code != engine::HybridCode::CapacityExceeded || idBad != 0) {
                        fail("超每域上限应 CapacityExceeded 且 out_id=0");
                    }
                }
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
        // 同前缀同节点再登记 = 替换（计数不变、replaced+1、旧 id 不再有效）。
        if (ok) {
            Qwen4expSession s;
            if (!engine::open_qwen4exp_session(fx.pool, plan, 512, s).ok()) {
                fail("open s(replace) 失败");
            } else {
                if (!seedOfflineSession(fx, plan, s, P128, 64, 0xA8, err)) {
                    fail("seed replace: " + err);
                } else {
                    std::uint64_t id2b = 0;
                    st = idx.register_checkpoint(plan, s, fp, &id2b);
                    engine::release_qwen4exp_session(fx.pool, &s);
                    if (!st.ok() || id2b == 0 || id2b == id2) {
                        fail("同节点替换登记失败: " + st.message);
                    } else {
                        engine::Qwen4expPrefixStats stt;
                        idx.stats(&stt);
                        if (stt.checkpoints != 1 || stt.replaced != 1 ||
                            idx.checkpoint_count("tenant-A") != 1) {
                            fail("替换后计数应不变（checkpoints=1 replaced=1）");
                        }
                        const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, P64.data(), 64);
                        if (!lk.hit || lk.checkpoint_id != id2b) {
                            fail("替换后 lookup 应返回新检查点 id");
                        }
                        bool removed = true;
                        st = idx.remove_checkpoint(id2, &removed);
                        if (!st.ok() || removed) fail("被替换的旧检查点 id 应不存在");
                    }
                }
            }
        }
        // 另一域：全局上限 2 尚余 1 → 成功；该域第二个 → 超每域上限。
        if (ok) {
            const auto fpB = makeFp("tenant-B", "qwen4-main", "chatml-v1");
            std::uint64_t idB = 0;
            if (!registerOffline(fx, plan, idx, fpB, P128, 64, &idB, err, 0xB0)) {
                fail("tenant-B register: " + err);
            }
            if (ok) {
                idx.set_limits(engine::Qwen4expPrefixLimits{});
                engine::Qwen4expPrefixLimits lim2;
                lim2.max_checkpoints_total = 2;
                lim2.max_checkpoints_per_domain = 5;
                idx.set_limits(lim2);
                Qwen4expSession s;
                if (!engine::open_qwen4exp_session(fx.pool, plan, 512, s).ok()) {
                    fail("open sC 失败");
                } else {
                    if (!seedOfflineSession(fx, plan, s, makeTokens(64, 3000), 64, 0xB8, err)) {
                        fail("seed sC: " + err);
                    } else {
                        std::uint64_t idC = 7;
                        const auto fpC = makeFp("tenant-C", "qwen4-main", "chatml-v1");
                        st = idx.register_checkpoint(plan, s, fpC, &idC);
                        if (st.code != engine::HybridCode::CapacityExceeded || idC != 0) {
                            fail("超全局上限应 CapacityExceeded");
                        }
                    }
                }
                engine::release_qwen4exp_session(fx.pool, &s);
            }
        }
        // clear：全部检查点/域/树释放，池回 liveA（A 仍存活）。
        if (ok) {
            st = idx.clear();
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            if (!st.ok() || stt.checkpoints != 0 || stt.domains != 0 ||
                stt.fingerprint_trees != 0 || stt.nodes != 0 ||
                stt.checkpoint_snapshot_bytes != 0 || stt.checkpoint_page_refs != 0 ||
                idx.checkpoint_count() != 0) {
                fail("clear 后索引统计应归零");
            }
            if (ok && fx.pool.stats().liveBytes != liveA) {
                fail("clear 后池应回 liveA: live=" + ll(fx.pool.stats().liveBytes) +
                     " liveA=" + ll(liveA));
            }
        }
    }

    engine::release_qwen4exp_session(fx.pool, &A);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        fail("全释放后池未回基线: live=" + ll(fx.pool.stats().liveBytes) +
             " base=" + ll(baseLive));
    }
    if (ok) {
        char buf[600];
        std::snprintf(buf, sizeof(buf),
                      "页引用 +1（refs 2）/续起再 +1（refs 3、同页对象 80 页）/COW 隔离/release 回落/"
                      "remove 归零归还（池回基线）；快照恢复 %llu B（%.2f MiB，%llu B 为活跃态数学之和）"
                      "两块 ping-pong + cur；上限（每域 1/全局 2）拒收、同节点替换、clear 归零",
                      static_cast<unsigned long long>(snapObserved), mib(expectedSnap),
                      static_cast<unsigned long long>(expectedSnap));
        info = buf;
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A4. B2 回归：登记被上限拒收/快照分配失败时无孤儿节点（索引结构零副作用）
// ---------------------------------------------------------------------------

void testOfflineRejectNoOrphans(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "prefix_offline_register_reject_no_orphans";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expPrefixLimits lim;
    lim.max_checkpoints_total = 1;
    lim.max_checkpoints_per_domain = 1;
    idx.set_limits(lim);

    const auto fpA = makeFp("tenant-A", "qwen4-main", "chatml-v1");
    const std::vector<std::int32_t> P128 = makeTokens(128, 100);
    std::string err;
    std::uint64_t id1 = 0;
    if (!registerOffline(fx, plan, idx, fpA, P128, 128, &id1, err, 0x40)) {
        report(name, false, "register fpA: " + err);
        return;
    }
    engine::Qwen4expPrefixStats base;
    idx.stats(&base);
    const std::uint64_t liveBase = fx.pool.stats().liveBytes;
    if (base.nodes != 2 || base.fingerprint_trees != 1 || base.domains != 1 ||
        base.checkpoints != 1 || base.checkpoint_page_refs != 80) {
        fail("基线统计不符（nodes=2/trees=1/domains=1/checkpoints=1/page_refs=80）");
    }
    auto sameStructure = [&](const engine::Qwen4expPrefixStats& a,
                             const engine::Qwen4expPrefixStats& b) {
        return a.domains == b.domains && a.fingerprint_trees == b.fingerprint_trees &&
               a.nodes == b.nodes && a.checkpoints == b.checkpoints &&
               a.checkpoint_page_refs == b.checkpoint_page_refs &&
               a.checkpoint_snapshot_bytes == b.checkpoint_snapshot_bytes;
    };

    // 1) 同域不同前缀 @64：超每域上限被拒 —— 不建节点（lookup 应 NoMatch 而非
    //    NoCheckpoint：连块路径都不存在）。
    const std::vector<std::int32_t> P64b = makeTokens(64, 2000);
    if (ok) {
        Qwen4expSession s;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 512, s).ok()) {
            fail("open s1 失败");
        } else if (!seedOfflineSession(fx, plan, s, P64b, 64, 0x90, err)) {
            fail("seed s1: " + err);
        } else {
            const std::uint64_t liveS = fx.pool.stats().liveBytes;  // 含本次会话 s 的分配
            std::uint64_t idBad = 555;
            const engine::HybridStatus st = idx.register_checkpoint(plan, s, fpA, &idBad);
            engine::Qwen4expPrefixStats after;
            idx.stats(&after);
            if (st.code != engine::HybridCode::CapacityExceeded || idBad != 0) {
                fail("同域拒收应 CapacityExceeded 且 out_id=0");
            } else if (!sameStructure(after, base) || after.registrations != base.registrations) {
                fail("同域拒收后结构/计数被改（孤儿节点）: nodes=" + ll(after.nodes) +
                     " trees=" + ll(after.fingerprint_trees));
            } else if (fx.pool.stats().liveBytes != liveS) {
                fail("同域拒收后池 liveBytes 变化（登记不应分配快照/页）: live=" +
                     ll(fx.pool.stats().liveBytes) + " before=" + ll(liveS));
            } else {
                const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P64b.data(), 64);
                if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::NoMatch ||
                    lk.blocks_matched != 0) {
                    fail("同域拒收后不应留下块路径（lookup 应 NoMatch 而非 NoCheckpoint）");
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // 2) 新域 + 新指纹 + 新前缀 @64：超全局上限 —— 不建域/树/节点；lookup 应 DomainMiss。
    if (ok) {
        const auto fpX = makeFp("tenant-X", "m-x", "t-x");
        const std::vector<std::int32_t> P64c = makeTokens(64, 3000);
        Qwen4expSession s;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 512, s).ok()) {
            fail("open s2 失败");
        } else if (!seedOfflineSession(fx, plan, s, P64c, 64, 0x98, err)) {
            fail("seed s2: " + err);
        } else {
            const std::uint64_t liveS = fx.pool.stats().liveBytes;
            std::uint64_t idBad = 555;
            const engine::HybridStatus st = idx.register_checkpoint(plan, s, fpX, &idBad);
            engine::Qwen4expPrefixStats after;
            idx.stats(&after);
            if (st.code != engine::HybridCode::CapacityExceeded || idBad != 0) {
                fail("全局拒收应 CapacityExceeded 且 out_id=0");
            } else if (!sameStructure(after, base) || after.domains != 1) {
                fail("全局拒收后域/树/节点被建（孤儿）: domains=" + ll(after.domains) +
                     " trees=" + ll(after.fingerprint_trees) + " nodes=" + ll(after.nodes));
            } else if (fx.pool.stats().liveBytes != liveS) {
                fail("全局拒收后池 liveBytes 变化");
            } else {
                const engine::Qwen4expPrefixLookup lk = idx.lookup(fpX, P64c.data(), 64);
                if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::DomainMiss) {
                    fail("被拒的新域不应存在（lookup 应 DomainMiss 而非 fingerprint_miss）");
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // 3) 已存在域 + 新指纹（model 变）+ 新前缀：被拒 —— 不建空指纹树；lookup 应 FingerprintMiss。
    if (ok) {
        const auto fpNew = makeFp("tenant-A", "qwen4-main-new", "chatml-new");
        const std::vector<std::int32_t> P64d = makeTokens(64, 4000);
        Qwen4expSession s;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 512, s).ok()) {
            fail("open s3 失败");
        } else if (!seedOfflineSession(fx, plan, s, P64d, 64, 0xA0, err)) {
            fail("seed s3: " + err);
        } else {
            const std::uint64_t liveS = fx.pool.stats().liveBytes;
            std::uint64_t idBad = 555;
            const engine::HybridStatus st = idx.register_checkpoint(plan, s, fpNew, &idBad);
            engine::Qwen4expPrefixStats after;
            idx.stats(&after);
            if (st.code != engine::HybridCode::CapacityExceeded || idBad != 0) {
                fail("新指纹树拒收应 CapacityExceeded 且 out_id=0");
            } else if (!sameStructure(after, base) || after.fingerprint_trees != 1) {
                fail("新指纹树拒收后仍建了空树: trees=" + ll(after.fingerprint_trees) +
                     " nodes=" + ll(after.nodes));
            } else if (fx.pool.stats().liveBytes != liveS) {
                fail("新指纹树拒收后池 liveBytes 变化");
            } else {
                const engine::Qwen4expPrefixLookup lk = idx.lookup(fpNew, P64d.data(), 64);
                if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::FingerprintMiss) {
                    fail("被拒的新指纹不应建树（lookup 应 FingerprintMiss）");
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    // 4) 替换已有检查点不占新配额、不建新节点：配额满时仍成功，nodes 仍 2。
    if (ok) {
        std::uint64_t id2 = 0;
        if (!registerOffline(fx, plan, idx, fpA, P128, 128, &id2, err, 0x50)) {
            fail("替换登记失败（配额满时同节点替换应放行）: " + err);
        } else {
            engine::Qwen4expPrefixStats after;
            idx.stats(&after);
            if (id2 == 0 || id2 == id1) {
                fail("替换后应返回新 id");
            } else if (after.nodes != base.nodes || after.fingerprint_trees != base.fingerprint_trees ||
                       after.checkpoints != 1 || after.replaced != 1) {
                fail("替换不应新建节点（nodes 应仍 2、checkpoints=1、replaced=1）: nodes=" +
                     ll(after.nodes));
            } else if (fx.pool.stats().liveBytes != liveBase) {
                fail("替换后池水位应与基线相同（旧快照/页释放、同量新快照/页）");
            } else {
                const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P128.data(), 128);
                if (!lk.hit || lk.checkpoint_id != id2) fail("替换后 lookup 应返回新 id");
            }
        }
    }
    // 5) 快照分配失败（池配额）→ RuntimeError，且不建节点/树/域；池 liveBytes 不变。
    if (ok) {
        engine::Qwen4expPrefixLimits big;
        big.max_checkpoints_total = 64;
        big.max_checkpoints_per_domain = 32;
        idx.set_limits(big);
        engine::Qwen4expPrefixStats before;
        idx.stats(&before);
        const std::vector<std::int32_t> P64new = makeTokens(64, 4242);
        Qwen4expSession s;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 512, s).ok()) {
            fail("open s4 失败");
        } else if (!seedOfflineSession(fx, plan, s, P64new, 64, 0xB8, err)) {
            fail("seed s4: " + err);
        } else {
            const std::uint64_t liveBefore = fx.pool.stats().liveBytes;
            fx.pool.setQuotaBytes(liveBefore + 4096);  // 远小于 63 MiB 快照 → 分配必败
            std::uint64_t idBad = 555;
            const engine::HybridStatus st = idx.register_checkpoint(plan, s, fpA, &idBad);
            fx.pool.setQuotaBytes(1ull << 50);  // 恢复大配额（足够后续用例）
            engine::Qwen4expPrefixStats after;
            idx.stats(&after);
            if (st.code != engine::HybridCode::RuntimeError || idBad != 0) {
                fail("快照分配失败应 RuntimeError 且 out_id=0");
            } else if (!sameStructure(after, before)) {
                fail("快照分配失败后结构被改（孤儿节点）: nodes=" + ll(after.nodes) +
                     " trees=" + ll(after.fingerprint_trees) + " domains=" + ll(after.domains));
            } else if (fx.pool.stats().liveBytes != liveBefore) {
                fail("快照分配失败后池 liveBytes 变化");
            } else {
                const engine::Qwen4expPrefixLookup lk = idx.lookup(fpA, P64new.data(), 64);
                if (lk.hit || lk.outcome != engine::Qwen4expPrefixOutcome::NoMatch ||
                    lk.blocks_matched != 0) {
                    fail("快照分配失败后不应留下块路径（lookup 应 NoMatch）");
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &s);
    }
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        fail("收尾池未回基线");
    }
    if (ok) {
        char buf[420];
        std::snprintf(buf, sizeof(buf),
                      "上限拒收 3 类（同域新前缀/新域/新指纹）+ 快照分配失败：nodes 保持 %llu、trees 保持 %llu、"
                      "domains 保持 %llu、checkpoints 保持 1、池 liveBytes 不变；被拒前缀 lookup→no_match、"
                      "被拒新域→domain_miss、被拒新指纹→fingerprint_miss（零孤儿节点）；同节点替换放行且 nodes 不增",
                      static_cast<unsigned long long>(base.nodes),
                      static_cast<unsigned long long>(base.fingerprint_trees),
                      static_cast<unsigned long long>(base.domains));
        info = buf;
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A5. B1：检查点比源会话活得久（离线合成）——A 登记 → A 推进（COW 共享页）→
//     A clear/释放 → 检查点仍存活（refs/池记账）→ B 从它续起 == 登记时刻快照 →
//     B 继续推进后检查点仍不被污染。
// ---------------------------------------------------------------------------

void testOfflineCheckpointOutlivesSource(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "prefix_offline_checkpoint_outlives_source";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", "128");  // L=64 落在页 0 内：A 推进越过 L
                                                 // 写共享尾页 → COW 隔离
    bool ok = true;
    std::string why;
    std::string info;
    auto fail = [&](const std::string& m) {
        if (ok) {
            ok = false;
            why = m;
        }
    };
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<int> attns = attnLayers(plan);
    const std::uint64_t attnCount = static_cast<std::uint64_t>(attns.size());
    const auto fp = makeFp("tenant-A", "qwen4-main", "chatml-v1");
    const std::uint32_t L = 64;
    const std::uint32_t advanceSteps = 16;
    const std::vector<std::int32_t> P128 = makeTokens(128, 100);
    const std::vector<std::int32_t> P64(P128.begin(), P128.begin() + 64);
    const std::vector<std::int32_t> suffix16 = makeTokens(16, 700);
    std::vector<std::int32_t> P80 = P64;
    P80.insert(P80.end(), suffix16.begin(), suffix16.end());
    std::string err;

    engine::Qwen4expPrefixIndex idx(fx.pool);
    std::vector<PageSnap> snapAtReg;
    ActiveStateCapture capAtReg;
    std::uint64_t snapBytes = 0;
    std::uint64_t retainedPageBytes = 0;

    // ---- 链 1：A 登记 → A 推进（COW）→ A clear → A release ----
    {
        Qwen4expSession A;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 512, A).ok()) {
            report(name, false, "open A 失败");
            return;
        }
        if (!seedOfflineSession(fx, plan, A, P64, L, 0x40, err)) {
            report(name, false, "seed A: " + err);
            engine::release_qwen4exp_session(fx.pool, &A);
            return;
        }
        retainedPageBytes = attnCount * (A.kv_page_bytes + A.idx_page_bytes);
        snapshotPages(A, snapAtReg);
        if (!captureActiveState(plan, A, &capAtReg, err)) {
            report(name, false, "captureActiveState: " + err);
            engine::release_qwen4exp_session(fx.pool, &A);
            return;
        }
        std::uint64_t cid = 0;
        engine::HybridStatus st = idx.register_checkpoint(plan, A, fp, &cid);
        if (!st.ok() || cid == 0) {
            fail("A register: " + st.message);
        }
        if (ok) {
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            snapBytes = stt.checkpoint_snapshot_bytes;
            if (snapBytes == 0 || stt.checkpoint_page_refs != 2 * attnCount) {
                fail("登记后 checkpoint 引用/快照字节不符");
            }
            engine::Qwen4expPageStats ps;
            if (engine::qwen4exp_session_page_stats(A, &ps).ok() &&
                (ps.shared_pages != 2 * attnCount || ps.refs_total != 4 * attnCount)) {
                fail("登记后 A 页应全共享 refs=2");
            }
        }
        // A 推进越过 L：写共享页 0 → COW 新私有页；递归状态改写 + cur 翻转。
        const int il0 = attns.empty() ? 0 : attns.front();
        const std::size_t li0 = static_cast<std::size_t>(il0);
        const engine::Qwen4expPage* oldPage0 = A.kv_pages[li0][0].get();
        if (ok) {
            if (!advanceOfflineAcrossL(fx, plan, A, L, advanceSteps, 0xEE, suffix16, err)) {
                fail("advance A: " + err);
            } else {
                if (A.position != L + advanceSteps) fail("A 推进后 position 不符");
                if (A.kv_pages[li0][0].get() == oldPage0) fail("A 写共享页应触发 COW 新页");
                engine::Qwen4expPageStats ps;
                if (engine::qwen4exp_session_page_stats(A, &ps).ok() &&
                    (ps.shared_pages != 0 || ps.refs_total != 2 * attnCount)) {
                    fail("A 推进后页应全私有（shared=0 refs=1×20）");
                }
                engine::Qwen4expPrefixStats stt;
                idx.stats(&stt);
                if (stt.checkpoint_page_refs != 2 * attnCount ||
                    stt.checkpoint_snapshot_bytes != snapBytes) {
                    fail("A 推进不应改动检查点记账");
                }
            }
        }
        // A clear（清空：释放 A 的页含私有新页，重建清零页 0；状零化）→ release。
        if (ok) {
            st = engine::clear_qwen4exp_session(fx.pool, A);
            if (!st.ok()) {
                fail("clear A: " + st.message);
            } else {
                engine::Qwen4expPageStats ps;
                if (engine::qwen4exp_session_page_stats(A, &ps).ok() &&
                    (ps.kv_pages != attnCount || ps.idx_pages != attnCount ||
                     ps.shared_pages != 0 || ps.refs_total != 2 * attnCount)) {
                    fail("clear A 后应只剩每层页 0（refs=1、无共享）");
                }
                engine::Qwen4expPrefixStats stt;
                idx.stats(&stt);
                if (stt.checkpoints != 1 || stt.checkpoint_page_refs != 2 * attnCount ||
                    stt.checkpoint_snapshot_bytes != snapBytes) {
                    fail("A clear 后检查点应仍存活（checkpoints=1、page_refs=20、快照不变）");
                }
                const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, P80.data(), 80);
                if (!lk.hit || lk.matched_tokens != L || lk.checkpoint_id != cid) {
                    fail("A clear 后检查点应仍可命中");
                }
            }
        }
        // capture A's kv/idx page bytes for retained accounting before release: retainedPageBytes
        // 已按 attnCount*(kv_page_bytes+idx_page_bytes) 记录（每层 1 页 × 2 表 = 20 页）。
        engine::release_qwen4exp_session(fx.pool, &A);

        // A 已销毁：池中只剩检查点的快照 + L 段页（每层页 0 kv+idx）。
        if (ok) {
            const std::uint64_t liveNow = fx.pool.stats().liveBytes;
            const std::uint64_t wantLive = baseLive + snapBytes + retainedPageBytes;
            if (liveNow != wantLive) {
                fail("A 销毁后池 liveBytes 应 = 基线 + 快照 + 检查点持有的 L 段页: live=" +
                     ll(liveNow) + " want=" + ll(wantLive));
            }
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            if (stt.checkpoints != 1 || stt.checkpoint_page_refs != 2 * attnCount) {
                fail("A 销毁后检查点页引用应仍在（20 项）");
            }
        }

        // B 从检查点续起：页/递归状态 == 登记时刻快照；共享对象翻倍为 refs=2。
        Qwen4expSession B;
        std::uint64_t cidB = 0;
        if (ok) {
            engine::Qwen4expPrefixOpenResult res;
            st = engine::qwen4exp_prefix_open_session(fx.pool, plan, idx, fp, P80.data(), 80, 512,
                                                      B, &res);
            if (!st.ok()) {
                fail("B prefix_open: " + st.message);
            } else {
                cidB = res.lookup.checkpoint_id;
                if (!res.lookup.hit || res.lookup.matched_tokens != L || res.seeded_tokens != L ||
                    B.position != L || B.tokens_seen != P64) {
                    fail("B 应从检查点续起 64（hit/seeded/position/tokens_seen）");
                }
                engine::Qwen4expPageStats ps;
                if (engine::qwen4exp_session_page_stats(B, &ps).ok() &&
                    (ps.kv_pages != attnCount || ps.idx_pages != attnCount ||
                     ps.shared_pages != 2 * attnCount || ps.refs_total != 4 * attnCount)) {
                    fail("B 应共享 L 段页（shared=20 refs=40：检查点+B）");
                }
                std::string pw;
                if (!pagesEqualSnap(B, snapAtReg, pw)) {
                    fail("B 的 L 段页内容 != 登记时刻快照: " + pw);
                }
                std::string serr;
                if (!verifyStateAgainstCapture(plan, B, capAtReg, &serr)) {
                    fail("B 递归状态 != 登记时刻快照: " + serr);
                }
            }
        }
        // B 继续推进越过 L（模拟）：B 的共享页 COW 私有；检查点页/快照仍不变 → C 再续起验证。
        if (ok) {
            if (!advanceOfflineAcrossL(fx, plan, B, L, advanceSteps, 0x99, suffix16, err)) {
                fail("advance B: " + err);
            } else if (B.position != L + advanceSteps) {
                fail("B 推进后 position 不符");
            }
        }
        Qwen4expSession C;
        if (ok) {
            engine::Qwen4expPrefixOpenResult res;
            st = engine::qwen4exp_prefix_open_session(fx.pool, plan, idx, fp, P80.data(), 80, 512,
                                                      C, &res);
            if (!st.ok()) {
                fail("C prefix_open: " + st.message);
            } else {
                if (!res.lookup.hit || res.seeded_tokens != L || C.position != L ||
                    C.tokens_seen != P64) {
                    fail("C 应从检查点续起 64");
                }
                std::string pw;
                if (!pagesEqualSnap(C, snapAtReg, pw)) {
                    fail("B 推进后检查点页被污染: " + pw);
                }
                std::string serr;
                if (!verifyStateAgainstCapture(plan, C, capAtReg, &serr)) {
                    fail("B 推进后检查点快照被污染: " + serr);
                }
                const int il0 = attns.empty() ? 0 : attns.front();
                if (C.kv_pages[static_cast<std::size_t>(il0)][0].get() ==
                    B.kv_pages[static_cast<std::size_t>(il0)][0].get()) {
                    fail("B 推进后应持私有新页（不应仍与 C 同页对象）");
                }
            }
        }
        engine::release_qwen4exp_session(fx.pool, &C);
        engine::release_qwen4exp_session(fx.pool, &B);
        if (ok) {
            const std::uint64_t liveNow = fx.pool.stats().liveBytes;
            if (liveNow != baseLive + snapBytes + retainedPageBytes) {
                fail("B/C 释放后池应回「仅检查点」水位");
            }
            bool removed = false;
            const engine::HybridStatus rst = idx.remove_checkpoint(cid, &removed);
            if (!rst.ok() || !removed) fail("remove 检查点失败");
            if (ok && fx.pool.stats().liveBytes != baseLive) {
                fail("移除检查点后池应回基线（归零归还）");
            }
            if (ok && cidB != cid) fail("B 命中的检查点 id 不符");
        }
        idx.clear();
    }

    // ---- 链 2：A2 登记 → A2 推进 → 直接 release（不经 clear）→ D 续起 ----
    if (ok) {
        Qwen4expSession A2;
        if (!engine::open_qwen4exp_session(fx.pool, plan, 512, A2).ok()) {
            fail("open A2 失败");
        } else if (!seedOfflineSession(fx, plan, A2, P64, L, 0x40, err)) {
            fail("seed A2: " + err);
        } else {
            std::uint64_t cid2 = 0;
            engine::HybridStatus st = idx.register_checkpoint(plan, A2, fp, &cid2);
            if (!st.ok() || cid2 == 0) fail("A2 register: " + st.message);
            if (ok && !advanceOfflineAcrossL(fx, plan, A2, L, advanceSteps, 0xAA, suffix16, err)) {
                fail("advance A2: " + err);
            }
            engine::release_qwen4exp_session(fx.pool, &A2);  // 直接销毁（不经 clear）
            if (ok) {
                const std::uint64_t wantLive = baseLive + snapBytes + retainedPageBytes;
                if (fx.pool.stats().liveBytes != wantLive) {
                    fail("A2 直接 release 后池应 = 基线 + 快照 + 检查点页");
                }
            }
            Qwen4expSession D;
            if (ok) {
                engine::Qwen4expPrefixOpenResult res;
                st = engine::qwen4exp_prefix_open_session(fx.pool, plan, idx, fp, P80.data(), 80,
                                                          512, D, &res);
                if (!st.ok()) {
                    fail("D prefix_open: " + st.message);
                } else {
                    std::string pw;
                    if (!res.lookup.hit || res.seeded_tokens != L || D.position != L ||
                        !pagesEqualSnap(D, snapAtReg, pw)) {
                        fail("A2 销毁后 D 续起的页 != 登记时刻快照");
                    }
                    std::string serr;
                    if (!verifyStateAgainstCapture(plan, D, capAtReg, &serr)) {
                        fail("A2 销毁后 D 续起的递归状态 != 登记时刻快照: " + serr);
                    }
                }
            }
            engine::release_qwen4exp_session(fx.pool, &D);
            idx.clear();
            if (ok && fx.pool.stats().liveBytes != baseLive) {
                fail("链 2 收尾池未回基线");
            }
        }
    }
    if (ok) {
        char buf[460];
        std::snprintf(buf, sizeof(buf),
                      "A 登记 L=64（页 128，共享页 0）→ A 推进 16 步（COW 新私有页，shared 80→0）→ clear→release"
                      "（源会话销毁）→ 检查点存活：page_refs=%llu、快照 %llu B、池精确 = 基线 + 快照 + 保留页 %llu B"
                      "（%.2f MiB）→ B 续起页/两块递归状态==登记时刻快照；B 推进后 C 再续起仍==快照（无污染）；"
                      "直接 release 链同样通过",
                      static_cast<unsigned long long>(2 * attnCount),
                      static_cast<unsigned long long>(snapBytes),
                      static_cast<unsigned long long>(retainedPageBytes),
                      mib(snapBytes + retainedPageBytes));
        info = buf;
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// B. 真实主模型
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

std::int32_t argmaxRow(const float* row, std::size_t vocab) {
    std::int32_t best = 0;
    float bestV = row[0];
    for (std::size_t i = 1; i < vocab; ++i) {
        if (row[i] > bestV) {
            bestV = row[i];
            best = static_cast<std::int32_t>(i);
        }
    }
    return best;
}

std::string fmtTokSeq(const std::vector<std::int32_t>& toks) {
    std::string s = "[";
    for (std::size_t i = 0; i < toks.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(toks[i]);
    }
    s += "]";
    return s;
}

// B3 前置验证门：两独立 paged 会话从零推进同前缀 L=64（默认页 32，跨 2 页/层）→
// SSM state / SSM conv / PLE hist 两块 ping-pong 全缓冲 + cur + KV/indexer 全页 +
// logits 逐位对拍。任一位不一致 → 门失败（J02 复用合法性不成立，停卡报 lead）。
void testRealB3(RealCtx& rc) {
    const std::string name = "real_prefix_b3_two_sessions_bitwise";
    EnvGuard p1("QWEN4EXP_PREFIX", nullptr);
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    const auto& hp = rc.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::uint32_t L = 64;
    const std::vector<std::int32_t> ids = makePrompt(rc.tokenizer, 128);
    if (ids.size() < L) {
        report(name, false, "tokenizer 产出不足 64 token");
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    std::uint64_t baseLive = rc.fx.pool.stats().liveBytes;
    {
        TBufs tb(rc.fx.pool);
        std::string err;
        Buf log1, log2;
        if (!tb.allocFloats(static_cast<std::uint64_t>(L) * vocab, log1, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(L) * vocab, log2, err)) {
            report(name, false, "alloc logits: " + err);
            return;
        }
        Qwen4expSession S1, S2;
        auto openAppend = [&](Qwen4expSession& s, Buf& log) -> engine::HybridStatus {
            engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, 256, s);
            if (!st.ok()) return st;
            return engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                                   rc.weights, s, ids.data(), L, log.id);
        };
        engine::HybridStatus st = openAppend(S1, log1);
        if (!st.ok()) {
            ok = false;
            why = "S1 open/append: " + st.message;
        }
        if (ok) {
            st = openAppend(S2, log2);
            if (!st.ok()) {
                ok = false;
                why = "S2 open/append: " + st.message;
            }
        }
        if (ok) {
            if (!S1.paged || S1.page_tokens != 32 || S1.position != L || S2.position != L) {
                ok = false;
                why = "两会话应为 paged（页 32）且 position=64";
            }
        }
        // logits 逐位（附加证据）。
        if (ok) {
            const std::size_t n = static_cast<std::size_t>(L) * vocab;
            if (std::memcmp(log1.ptr, log2.ptr, n * sizeof(float)) != 0) {
                ok = false;
                why = "两会话 64 步 logits 不逐位一致";
            }
        }
        // 全状态逐位：page 全页、SSM/conv/PLE 两块 ping-pong + cur。
        if (ok) {
            StateCompare cmp;
            if (!compareStates(rc.plan, S1, S2, true, &cmp)) {
                ok = false;
                why = "B3 门未通过: " + cmp.why;
            } else {
                char buf[420];
                std::snprintf(buf, sizeof(buf),
                              "B3 前置门 L=64（默认页 32，跨 2 页/层）：SSM state %.2f MiB"
                              "（活跃+非活跃+cur） + SSM conv/PLE hist %.2f MiB（活跃+非活跃+cur）"
                              " + KV/indexer 全页 %.2f MiB（%llu 页）+ logits 64×vocab 逐位：mismatches=0",
                              mib(cmp.ssm_bytes), mib(cmp.conv_bytes + cmp.hist_bytes),
                              mib(cmp.page_bytes), static_cast<unsigned long long>(cmp.page_count));
                info = buf;
            }
        }
        // 附：页分配模式（每层已用页数 = 2：L/P）。
        if (ok) {
            const auto attns = attnLayers(rc.plan);
            for (int il : attns) {
                const std::size_t li = static_cast<std::size_t>(il);
                if (!S1.kv_pages[li][0] || !S1.kv_pages[li][1] || S1.kv_pages[li][2] ||
                    !S1.idx_pages[li][0] || !S1.idx_pages[li][1] || S1.idx_pages[li][2]) {
                    ok = false;
                    why = "B3 会话页分配应为每层 2 页（跨页）";
                    break;
                }
            }
        }
        engine::release_qwen4exp_session(rc.fx.pool, &S1);
        engine::release_qwen4exp_session(rc.fx.pool, &S2);
        tb.releaseAll();
        if (ok && rc.fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "释放后池未回基线";
        }
    }
    report(name, ok, why, info);
}

// 命中续起贯通用例（L=64 页 128 覆盖共享尾页 COW；L=256 默认页 32 跨 8 页）。
void testRealResume(RealCtx& rc, const char* name, std::uint32_t L, const char* pageTokensEnv,
                    std::uint32_t suffixLen, std::uint32_t genSteps) {
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", pageTokensEnv);
    const auto& hp = rc.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::uint32_t maxCtx = 512;
    bool ok = true;
    std::string why;
    std::string info;
    std::string timing;
    const std::uint32_t need = L + suffixLen + genSteps;
    const std::vector<std::int32_t> ids = makePrompt(rc.tokenizer, 512);
    if (ids.size() < need) {
        report(name, false, "tokenizer 产出不足 " + std::to_string(need) + " token");
        return;
    }
    const std::vector<std::int32_t> prefix(ids.begin(), ids.begin() + L);
    const std::uint64_t baseLive = rc.fx.pool.stats().liveBytes;
    auto nowMs = []() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    {
        TBufs tb(rc.fx.pool);
        std::string err;
        Buf logA, logR, logB, lb1, lr1;
        if (!tb.allocFloats(static_cast<std::uint64_t>(L) * vocab, logA, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(L + suffixLen) * vocab, logR, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(suffixLen) * vocab, logB, err) ||
            !tb.allocFloats(1ull * vocab, lb1, err) || !tb.allocFloats(1ull * vocab, lr1, err)) {
            report(name, false, "alloc logits: " + err);
            return;
        }
        const auto fp = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
        const auto fpDomainB = makeFp("tenant-B", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
        const auto fpTempl = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-other");
        const auto fpModel = makeFp("tenant-A", "qwen4-other", "chatml-default");
        const auto fpCollide = makeFp("tenant-collide", "qwen4-35b-a3b-Q4_K_M", "t-collide");
        engine::Qwen4expPrefixIndex idx(rc.fx.pool);
        Qwen4expSession A, B, R;
        std::uint64_t cid = 0;
        std::uint64_t collideCid = 0;
        std::vector<PageSnap> snapA;
        const std::uint64_t tA0 = static_cast<std::uint64_t>(nowMs());

        // 1) A：从零推进前缀 L（paged），登记检查点。
        if (ok) {
            engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, A);
            if (!st.ok()) {
                ok = false;
                why = "open A: " + st.message;
            } else {
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool,
                                                     rc.plan, rc.weights, A, ids.data(), L,
                                                     logA.id);
                if (!st.ok()) {
                    ok = false;
                    why = "A append prefix: " + st.message;
                }
            }
        }
        const std::uint64_t tA1 = static_cast<std::uint64_t>(nowMs());
        if (ok) {
            if (A.position != L || !A.paged || A.page_tokens != (pageTokensEnv ? 128u : 32u)) {
                ok = false;
                why = "A 状态不符（position/paged/page_tokens）";
            } else {
                engine::HybridStatus st = idx.register_checkpoint(rc.plan, A, fp, &cid);
                if (!st.ok() || cid == 0) {
                    ok = false;
                    why = "register_checkpoint: " + st.message;
                }
            }
        }
        if (ok) {
            snapshotPages(A, snapA);
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            if (stt.checkpoints != 1 || stt.checkpoint_snapshot_bytes == 0) {
                ok = false;
                why = "登记后索引统计不符";
            }
        }

        // 2) 查找：命中 L；异域/变模板/变模型/哈希冲突都不命中。
        if (ok) {
            const engine::Qwen4expPrefixLookup lk = idx.lookup(fp, ids.data(), L + suffixLen);
            if (!lk.hit || lk.matched_tokens != L || lk.checkpoint_id != cid) {
                ok = false;
                why = "同域同模板同前缀应命中 L";
            }
            if (ok) {
                const auto checkMiss = [&](const engine::Qwen4expPrefixFingerprint& fpx,
                                           engine::Qwen4expPrefixOutcome want, const char* what) {
                    const engine::Qwen4expPrefixLookup m = idx.lookup(fpx, ids.data(), L + suffixLen);
                    if (m.hit || m.outcome != want || m.matched_tokens != 0) {
                        ok = false;
                        why = std::string(what) + " 应不命中（只读守卫）";
                    }
                };
                checkMiss(fpDomainB, engine::Qwen4expPrefixOutcome::DomainMiss, "异租户");
                checkMiss(fpTempl, engine::Qwen4expPrefixOutcome::FingerprintMiss, "变模板");
                checkMiss(fpModel, engine::Qwen4expPrefixOutcome::FingerprintMiss, "变模型");
                // 哈希冲突：同一棵树的边键必须与查找用同一哈希函数。注入常量哈希，
                // 把 A 在另一个指纹（tenant-collide）下再登记一份检查点（边键=常量），
                // 再用「首 token 改一位」的碰撞序列查找：块哈希桶命中但逐 token 不符。
                std::vector<std::int32_t> cols = ids;
                cols[0] = cols[0] + 1;
                idx.set_hash_function(&collideConstantHash, nullptr);
                engine::HybridStatus cst =
                    idx.register_checkpoint(rc.plan, A, fpCollide, &collideCid);
                if (!cst.ok() || collideCid == 0) {
                    ok = false;
                    why = "碰撞树登记失败: " + cst.message;
                } else {
                    const engine::Qwen4expPrefixLookup m =
                        idx.lookup(fpCollide, cols.data(), L + suffixLen);
                    if (m.hit || m.outcome != engine::Qwen4expPrefixOutcome::HashCollision ||
                        m.hash_collisions == 0 || m.matched_tokens != 0) {
                        ok = false;
                        why = "哈希冲突应 HashCollision 且不命中";
                    }
                }
                idx.set_hash_function(nullptr, nullptr);
            }
        }

        // 3) prefix_open → B 从检查点续起（L），补后缀 + 贪心 G 步；守卫不命中 → 全量算。
        engine::Qwen4expPrefixOpenResult bres;
        if (ok) {
            engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                rc.fx.pool, rc.plan, idx, fp, ids.data(), L + suffixLen, maxCtx, B, &bres);
            if (!st.ok()) {
                ok = false;
                why = "prefix_open B: " + st.message;
            } else if (!bres.lookup.hit || bres.lookup.matched_tokens != L ||
                       bres.lookup.checkpoint_id != cid || bres.seeded_tokens != L ||
                       B.position != L || B.tokens_seen != prefix) {
                ok = false;
                why = "B 应从 L 续起（result/seeded/position/tokens_seen）";
            }
        }
        // 真实权重下守卫的 prefix_open 行为（不命中 → 普通 open、position=0、零共享页）。
        if (ok) {
            struct GuardCase {
                engine::Qwen4expPrefixFingerprint fp;
                engine::Qwen4expPrefixOutcome want;
                const char* what;
            };
            std::vector<int32_t> cols = ids;
            cols[0] = cols[0] + 1;
            const GuardCase cases[] = {
                {fpDomainB, engine::Qwen4expPrefixOutcome::DomainMiss, "异租户"},
                {fpTempl, engine::Qwen4expPrefixOutcome::FingerprintMiss, "变模板"},
            };
            for (const auto& gc : cases) {
                if (!ok) break;
                Qwen4expSession G;
                engine::Qwen4expPrefixOpenResult gr;
                engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                    rc.fx.pool, rc.plan, idx, gc.fp, ids.data(), L + suffixLen, maxCtx, G, &gr);
                if (!st.ok()) {
                    ok = false;
                    why = std::string(gc.what) + " prefix_open 失败: " + st.message;
                } else if (gr.lookup.outcome != gc.want || gr.seeded_tokens != 0 ||
                           G.position != 0 || !G.tokens_seen.empty()) {
                    ok = false;
                    why = std::string(gc.what) + " prefix_open 不应复用";
                } else {
                    engine::Qwen4expPageStats ps;
                    if (!engine::qwen4exp_session_page_stats(G, &ps).ok() || ps.shared_pages != 0) {
                        ok = false;
                        why = std::string(gc.what) + " prefix_open 不应共享页";
                    }
                }
                engine::release_qwen4exp_session(rc.fx.pool, &G);
            }
            if (ok && collideCid != 0) {
                Qwen4expSession G;
                engine::Qwen4expPrefixOpenResult gr;
                idx.set_hash_function(&collideConstantHash, nullptr);
                engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                    rc.fx.pool, rc.plan, idx, fpCollide, cols.data(), L + suffixLen, maxCtx, G,
                    &gr);
                idx.set_hash_function(nullptr, nullptr);
                if (!st.ok()) {
                    ok = false;
                    why = "哈希冲突 prefix_open 失败: " + st.message;
                } else if (gr.lookup.outcome != engine::Qwen4expPrefixOutcome::HashCollision ||
                           gr.seeded_tokens != 0 || G.position != 0) {
                    ok = false;
                    why = "哈希冲突 prefix_open 不应复用";
                } else {
                    engine::Qwen4expPageStats ps;
                    if (!engine::qwen4exp_session_page_stats(G, &ps).ok() || ps.shared_pages != 0) {
                        ok = false;
                        why = "哈希冲突 prefix_open 不应共享页";
                    }
                }
                engine::release_qwen4exp_session(rc.fx.pool, &G);
            }
        }

        // 4) 从头算参考会话 R：从零推进 prefix+suffix（一次 append L+S）。
        const std::uint64_t tR0 = static_cast<std::uint64_t>(nowMs());
        std::uint64_t tB0 = 0, tB1 = 0;
        if (ok) {
            engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, R);
            if (!st.ok()) {
                ok = false;
                why = "open R: " + st.message;
            } else {
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool,
                                                     rc.plan, rc.weights, R, ids.data(),
                                                     L + suffixLen, logR.id);
                if (!st.ok()) {
                    ok = false;
                    why = "R append full: " + st.message;
                }
            }
        }
        const std::uint64_t tR1 = static_cast<std::uint64_t>(nowMs());
        // 5) B 补后缀 S（T=S）；与 R 的 logits 行 [L, L+S) 逐位比。
        tB0 = static_cast<std::uint64_t>(nowMs());
        if (ok) {
            engine::HybridStatus st = engine::append_qwen4exp_session(
                rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, B,
                ids.data() + L, suffixLen, logB.id);
            if (!st.ok()) {
                ok = false;
                why = "B append suffix: " + st.message;
            } else if (B.position != L + suffixLen || R.position != L + suffixLen) {
                ok = false;
                why = "suffix 后 position 应 = L+S";
            } else {
                const std::size_t nElem = static_cast<std::size_t>(suffixLen) * vocab;
                const float* got = static_cast<const float*>(logB.ptr);
                const float* want =
                    static_cast<const float*>(logR.ptr) + static_cast<std::size_t>(L) * vocab;
                if (std::memcmp(got, want, nElem * sizeof(float)) != 0) {
                    std::size_t first = 0;
                    for (; first < nElem; ++first) {
                        if (std::memcmp(&got[first], &want[first], sizeof(float)) != 0) break;
                    }
                    ok = false;
                    why = "续起后 suffix logits 与从头算不逐位一致 first_idx=" +
                          std::to_string(first) + " (row=" + std::to_string(first / vocab) +
                          " col=" + std::to_string(first % vocab) + ")";
                }
            }
        }
        // 6) 贪心续生成 G 步：B 与 R 每步 logits 逐位、argmax 相同 → token 序列一致。
        std::vector<std::int32_t> genB, genR;
        if (ok) {
            const float* lastB =
                static_cast<const float*>(logB.ptr) + static_cast<std::size_t>(suffixLen - 1) * vocab;
            const float* lastR = static_cast<const float*>(logR.ptr) +
                                 static_cast<std::size_t>(L + suffixLen - 1) * vocab;
            for (std::uint32_t g = 0; g < genSteps && ok; ++g) {
                const float* rowB = (g == 0) ? lastB : static_cast<const float*>(lb1.ptr);
                const float* rowR = (g == 0) ? lastR : static_cast<const float*>(lr1.ptr);
                if (std::memcmp(rowB, rowR, vocab * sizeof(float)) != 0) {
                    ok = false;
                    why = "生成第 " + std::to_string(g) + " 步 logits 输入行不逐位一致";
                    break;
                }
                const std::int32_t tokB = argmaxRow(rowB, vocab);
                const std::int32_t tokR = argmaxRow(rowR, vocab);
                if (tokB != tokR) {
                    ok = false;
                    why = "生成第 " + std::to_string(g) + " 步 argmax 不同";
                    break;
                }
                genB.push_back(tokB);
                genR.push_back(tokR);
                const std::int32_t one = tokB;
                engine::HybridStatus st = engine::append_qwen4exp_session(
                    rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, B, &one, 1,
                    lb1.id);
                if (!st.ok()) {
                    ok = false;
                    why = "B gen append: " + st.message;
                    break;
                }
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool,
                                                     rc.plan, rc.weights, R, &one, 1, lr1.id);
                if (!st.ok()) {
                    ok = false;
                    why = "R gen append: " + st.message;
                    break;
                }
                if (std::memcmp(lb1.ptr, lr1.ptr, vocab * sizeof(float)) != 0) {
                    ok = false;
                    why = "生成第 " + std::to_string(g) + " 步 logits 不逐位一致";
                    break;
                }
            }
        }
        tB1 = static_cast<std::uint64_t>(nowMs());
        if (ok) {
            if (genB != genR) {
                ok = false;
                why = "生成 token 序列不同";
            } else if (B.position != need || R.position != need ||
                       B.tokens_seen != R.tokens_seen) {
                ok = false;
                why = "终态 position/tokens_seen 不一致";
            }
        }
        // 7) 终态逐位：活跃态 + cur + KV/indexer 全页（续起会话另一块=快照，不比非活跃）。
        StateCompare cmp;
        if (ok) {
            if (!compareStates(rc.plan, B, R, false, &cmp)) {
                ok = false;
                why = "续起终态与从头算终态不逐位一致: " + cmp.why;
            }
        }
        // 8) 源会话 A 的页与检查点内容不受 B/R 推进影响（B 写共享尾页已 COW）。
        if (ok) {
            std::string pw;
            if (!pagesEqualSnap(A, snapA, pw)) {
                ok = false;
                why = "续起/推进后源会话 A 页被改写: " + pw;
            }
            if (A.position != L) {
                ok = false;
                why = "源会话 A position 被改";
            }
        }
        if (ok) {
            // 再续起一次 C：检查点快照仍与 A 活跃态逐字节一致（未被后续流程污染）。
            Qwen4expSession C;
            engine::Qwen4expPrefixOpenResult cr;
            engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                rc.fx.pool, rc.plan, idx, fp, ids.data(), L + suffixLen, maxCtx, C, &cr);
            if (!st.ok()) {
                ok = false;
                why = "再次续起 C 失败: " + st.message;
            } else {
                std::uint64_t snapBytes = 0;
                std::string err3;
                if (!verifyResumedRecurrent(rc.plan, A, C, &snapBytes, err3)) {
                    ok = false;
                    why = "检查点快照内容被污染: " + err3;
                }
                engine::Qwen4expPageStats psC, psA;
                if (ok && engine::qwen4exp_session_page_stats(C, &psC).ok() &&
                    engine::qwen4exp_session_page_stats(A, &psA).ok()) {
                    const std::uint64_t perLayer = (L + (pageTokensEnv ? 128u : 32u) - 1) /
                                                   (pageTokensEnv ? 128u : 32u);
                    const std::uint64_t aCount = static_cast<std::uint64_t>(attnLayers(rc.plan).size());
                    if (psC.kv_pages != perLayer * aCount || psC.idx_pages != perLayer * aCount ||
                        psC.shared_pages != 2 * perLayer * aCount) {
                        ok = false;
                        why = "C 应只共享 L 段页（每层 ceil(L/P) 页 kv+idx）";
                    }
                    if (ok && psA.shared_pages != 2 * perLayer * aCount) {
                        ok = false;
                        why = "A 页应全部共享（A+检查点）";
                    }
                }
            }
            engine::release_qwen4exp_session(rc.fx.pool, &C);
        }
        engine::release_qwen4exp_session(rc.fx.pool, &B);
        engine::release_qwen4exp_session(rc.fx.pool, &R);
        engine::release_qwen4exp_session(rc.fx.pool, &A);
        tb.releaseAll();
        if (ok) {
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            if (stt.resumed_sessions != 2 || stt.saved_token_steps != 2ull * L) {
                ok = false;
                why = "续起统计不符（resumed=2 saved=2L）";
            }
        }
        idx.clear();
        if (ok && rc.fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "释放后池未回基线: live=" + ll(rc.fx.pool.stats().liveBytes) +
                  " base=" + ll(baseLive);
        }
        if (ok) {
            char tail[900];
            std::snprintf(tail, sizeof(tail),
                          "L=%u（page_tokens=%s，suffix=%u，gen=%u）：B 从检查点续起只算 %u 步（suffix %u + gen %u），"
                          "从头算 R 算 %u 步 → 省下 prefill %u 步；suffix+gen logits memcmp==0；生成序列一致 %s；"
                          "终态逐位一致（活跃态 SSM %.2f + conv/PLE %.2f MiB，KV/indexer 页 %.2f MiB / %llu 页）；"
                          "A 页与检查点快照不变；三守卫+哈希冲突均零复用",
                          L, pageTokensEnv ? pageTokensEnv : "32", suffixLen, genSteps,
                          suffixLen + genSteps, suffixLen, genSteps, L + suffixLen + genSteps, L,
                          fmtTokSeq(genB).c_str(),
                          mib(cmp.ssm_bytes), mib(cmp.conv_bytes + cmp.hist_bytes),
                          mib(cmp.page_bytes),
                          static_cast<unsigned long long>(cmp.page_count));
            info = tail;
            char tb2[260];
            std::snprintf(tb2, sizeof(tb2),
                          "观测耗时（仅记录、非计时结论）：A prefix %.1f s，R 从头算(L+S+gen) %.1f s，"
                          "B 续起(suffix+gen) %.1f s",
                          static_cast<double>(tA1 - tA0) / 1000.0,
                          static_cast<double>(tR1 - tR0) / 1000.0,
                          static_cast<double>(tB1 - tB0) / 1000.0);
            timing = tb2;
        }
    }
    report(name, ok, why, info);
    if (ok && !timing.empty()) {
        std::printf("[qwen4exp_prefix_selftest]   %s: %s\n", name, timing.c_str());
    }
}

// B1 真模型：检查点比源会话活得久——A 登记 L=64（页 128，L 在共享页 0 内）→
// A 继续推进 16 token（写共享页 0 → COW）→ A clear→release（源会话销毁）→
// 检查点仍存活（refs/池记账）→ B 从它续起：L 点页与递归状态逐字节==登记时刻快照，
// suffix+gen 与从头算逐位一致。
void testRealOutlivesSource(RealCtx& rc) {
    const std::string name = "real_prefix_checkpoint_outlives_source";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", "128");
    const auto& hp = rc.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::uint32_t L = 64;
    const std::uint32_t suffixLen = 8;
    const std::uint32_t genSteps = 4;
    const std::uint32_t advTokens = 16;
    const std::uint32_t maxCtx = 512;
    const std::uint64_t attnCount = static_cast<std::uint64_t>(attnLayers(rc.plan).size());
    const std::vector<std::int32_t> ids = makePrompt(rc.tokenizer, 512);
    if (ids.size() < L + advTokens || ids.size() < L + suffixLen + genSteps) {
        report(name, false, "tokenizer 产出不足 " + std::to_string(L + advTokens) + " token");
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::vector<std::int32_t> prefix(ids.begin(), ids.begin() + L);
    const std::uint64_t baseLive = rc.fx.pool.stats().liveBytes;
    {
        TBufs tb(rc.fx.pool);
        std::string err;
        Buf logA, logAdv, logR, logB, lb1, lr1;
        if (!tb.allocFloats(static_cast<std::uint64_t>(L) * vocab, logA, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(advTokens) * vocab, logAdv, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(L + suffixLen) * vocab, logR, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(suffixLen) * vocab, logB, err) ||
            !tb.allocFloats(1ull * vocab, lb1, err) || !tb.allocFloats(1ull * vocab, lr1, err)) {
            report(name, false, "alloc logits: " + err);
            return;
        }
        // 池基线（含本用例已分配的 logits 缓冲；末尾释放 tb 后再对 baseLive）。
        const std::uint64_t baseWithTb = rc.fx.pool.stats().liveBytes;
        const auto fp = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
        engine::Qwen4expPrefixIndex idx(rc.fx.pool);
        Qwen4expSession A, B, R, C;
        std::uint64_t cid = 0;
        std::uint64_t snapBytes = 0;
        std::uint64_t retainedPageBytes = 0;
        std::vector<PageSnap> snapAtReg;
        ActiveStateCapture capAtReg;
        const std::uint64_t tA0 = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());

        // 1) A：前缀 L（paged 页 128）→ 抓登记时刻快照 → 登记检查点。
        if (ok) {
            engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, A);
            if (!st.ok()) {
                ok = false;
                why = "open A: " + st.message;
            } else {
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool,
                                                     rc.plan, rc.weights, A, ids.data(), L,
                                                     logA.id);
                if (!st.ok()) {
                    ok = false;
                    why = "A append prefix: " + st.message;
                }
            }
        }
        if (ok) {
            if (A.position != L || !A.paged || A.page_tokens != 128) {
                ok = false;
                why = "A 状态不符（position=64/paged/page_tokens=128）";
            } else {
                retainedPageBytes = attnCount * (A.kv_page_bytes + A.idx_page_bytes);
                snapshotPages(A, snapAtReg);
                if (!captureActiveState(rc.plan, A, &capAtReg, err)) {
                    ok = false;
                    why = "captureActiveState: " + err;
                }
            }
        }
        if (ok) {
            const engine::HybridStatus st = idx.register_checkpoint(rc.plan, A, fp, &cid);
            if (!st.ok() || cid == 0) {
                ok = false;
                why = "A register: " + st.message;
            } else {
                engine::Qwen4expPrefixStats stt;
                idx.stats(&stt);
                snapBytes = stt.checkpoint_snapshot_bytes;
                if (stt.checkpoints != 1 || stt.checkpoint_page_refs != 2 * attnCount ||
                    snapBytes == 0) {
                    ok = false;
                    why = "登记后检查点统计不符";
                }
            }
        }
        // 2) A 继续推进 16 token（位置 64..79 在共享页 0 内 → 写时 COW 私有新页）。
        const int il0 = attnLayers(rc.plan).empty() ? 0 : attnLayers(rc.plan).front();
        const std::size_t li0 = static_cast<std::size_t>(il0);
        const engine::Qwen4expPage* page0Before = ok ? A.kv_pages[li0][0].get() : nullptr;
        if (ok) {
            const engine::HybridStatus st = engine::append_qwen4exp_session(
                rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, A,
                ids.data() + L, advTokens, logAdv.id);
            if (!st.ok()) {
                ok = false;
                why = "A append advance: " + st.message;
            } else if (A.position != L + advTokens) {
                ok = false;
                why = "A 推进后 position 不符";
            } else if (A.kv_pages[li0][0].get() == page0Before) {
                ok = false;
                why = "A 推进写共享页 0 应触发 COW（新页对象）";
            }
        }
        const std::uint64_t tA1 = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        // 3) A clear → release（源会话销毁）：检查点必须仍存活，池精确 = 基线 + 快照 + 保留页。
        if (ok) {
            engine::HybridStatus st = engine::clear_qwen4exp_session(rc.fx.pool, A);
            if (!st.ok()) {
                ok = false;
                why = "clear A: " + st.message;
            }
        }
        engine::release_qwen4exp_session(rc.fx.pool, &A);
        if (ok) {
            const std::uint64_t liveNow = rc.fx.pool.stats().liveBytes;
            const std::uint64_t want = baseWithTb + snapBytes + retainedPageBytes;
            if (liveNow != want) {
                ok = false;
                why = "源会话销毁后池应=基线(含logits)+快照+检查点保留的 L 段页: live=" +
                      ll(liveNow) + " want=" + ll(want);
            }
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            if (ok && (stt.checkpoints != 1 || stt.checkpoint_page_refs != 2 * attnCount ||
                       stt.checkpoint_snapshot_bytes != snapBytes)) {
                ok = false;
                why = "源会话销毁后检查点记账不符（应 checkpoints=1 page_refs=20 快照不变）";
            }
            const engine::Qwen4expPrefixLookup lk =
                idx.lookup(fp, ids.data(), L + suffixLen);
            if (ok && (!lk.hit || lk.matched_tokens != L || lk.checkpoint_id != cid)) {
                ok = false;
                why = "源会话销毁后检查点应仍可命中";
            }
        }
        // 4) B 以 prompt（前缀+后缀）从检查点续起：L 点页/状态 == 登记时刻快照。
        engine::Qwen4expPrefixOpenResult bres;
        if (ok) {
            const engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                rc.fx.pool, rc.plan, idx, fp, ids.data(), L + suffixLen, maxCtx, B, &bres);
            if (!st.ok()) {
                ok = false;
                why = "prefix_open B: " + st.message;
            } else if (!bres.lookup.hit || bres.lookup.matched_tokens != L ||
                       bres.lookup.checkpoint_id != cid || bres.seeded_tokens != L ||
                       B.position != L || B.tokens_seen != prefix) {
                ok = false;
                why = "B 应从检查点续起 L=64";
            } else {
                std::string pw;
                if (!pagesEqualSnap(B, snapAtReg, pw)) {
                    ok = false;
                    why = "B 的 L 段页 != 登记时刻快照: " + pw;
                }
                std::string serr;
                if (ok && !verifyStateAgainstCapture(rc.plan, B, capAtReg, &serr)) {
                    ok = false;
                    why = "B 的递归状态 != 登记时刻快照: " + serr;
                }
                engine::Qwen4expPageStats ps;
                if (ok && engine::qwen4exp_session_page_stats(B, &ps).ok() &&
                    (ps.kv_pages != attnCount || ps.idx_pages != attnCount ||
                     ps.shared_pages != 2 * attnCount || ps.refs_total != 4 * attnCount)) {
                    ok = false;
                    why = "B 应共享 L 段页（shared=20 refs=40：检查点+B）";
                }
            }
        }
        // 5) 从头算 R：从零推进 prefix+suffix（T=L+S）。
        if (ok) {
            engine::HybridStatus st =
                engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, R);
            if (!st.ok()) {
                ok = false;
                why = "open R: " + st.message;
            } else {
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool,
                                                     rc.plan, rc.weights, R, ids.data(),
                                                     L + suffixLen, logR.id);
                if (!st.ok()) {
                    ok = false;
                    why = "R append full: " + st.message;
                }
            }
        }
        // 6) B 补后缀 S → 与 R 行 [L, L+S) 逐位；再贪心 G 步逐位/argmax 一致。
        if (ok) {
            engine::HybridStatus st = engine::append_qwen4exp_session(
                rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, B,
                ids.data() + L, suffixLen, logB.id);
            if (!st.ok()) {
                ok = false;
                why = "B append suffix: " + st.message;
            } else if (B.position != L + suffixLen || R.position != L + suffixLen) {
                ok = false;
                why = "suffix 后 position 应 = L+S";
            } else {
                const std::size_t nElem = static_cast<std::size_t>(suffixLen) * vocab;
                const float* got = static_cast<const float*>(logB.ptr);
                const float* want =
                    static_cast<const float*>(logR.ptr) + static_cast<std::size_t>(L) * vocab;
                if (std::memcmp(got, want, nElem * sizeof(float)) != 0) {
                    std::size_t first = 0;
                    for (; first < nElem; ++first) {
                        if (std::memcmp(&got[first], &want[first], sizeof(float)) != 0) break;
                    }
                    ok = false;
                    why = "源会话销毁后续起的 suffix logits 与从头算不逐位一致 first_idx=" +
                          std::to_string(first);
                }
            }
        }
        std::vector<std::int32_t> genB, genR;
        if (ok) {
            const float* lastB =
                static_cast<const float*>(logB.ptr) + static_cast<std::size_t>(suffixLen - 1) * vocab;
            const float* lastR = static_cast<const float*>(logR.ptr) +
                                 static_cast<std::size_t>(L + suffixLen - 1) * vocab;
            for (std::uint32_t g = 0; g < genSteps && ok; ++g) {
                const float* rowB = (g == 0) ? lastB : static_cast<const float*>(lb1.ptr);
                const float* rowR = (g == 0) ? lastR : static_cast<const float*>(lr1.ptr);
                if (std::memcmp(rowB, rowR, vocab * sizeof(float)) != 0) {
                    ok = false;
                    why = "生成第 " + std::to_string(g) + " 步 logits 输入行不逐位一致";
                    break;
                }
                const std::int32_t tokB = argmaxRow(rowB, vocab);
                const std::int32_t tokR = argmaxRow(rowR, vocab);
                if (tokB != tokR) {
                    ok = false;
                    why = "生成第 " + std::to_string(g) + " 步 argmax 不同";
                    break;
                }
                genB.push_back(tokB);
                genR.push_back(tokR);
                const std::int32_t one = tokB;
                engine::HybridStatus st = engine::append_qwen4exp_session(
                    rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, B, &one, 1,
                    lb1.id);
                if (!st.ok()) {
                    ok = false;
                    why = "B gen append: " + st.message;
                    break;
                }
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool,
                                                     rc.plan, rc.weights, R, &one, 1, lr1.id);
                if (!st.ok()) {
                    ok = false;
                    why = "R gen append: " + st.message;
                    break;
                }
                if (std::memcmp(lb1.ptr, lr1.ptr, vocab * sizeof(float)) != 0) {
                    ok = false;
                    why = "生成第 " + std::to_string(g) + " 步 logits 不逐位一致";
                    break;
                }
            }
        }
        StateCompare cmp;
        if (ok) {
            if (genB != genR) {
                ok = false;
                why = "生成 token 序列不同";
            } else if (B.position != L + suffixLen + genSteps ||
                       R.position != L + suffixLen + genSteps ||
                       B.tokens_seen != R.tokens_seen) {
                ok = false;
                why = "终态 position/tokens_seen 不一致";
            } else if (!compareStates(rc.plan, B, R, false, &cmp)) {
                ok = false;
                why = "续起终态与从头算终态不逐位一致: " + cmp.why;
            }
        }
        // 7) 检查点仍未被 B 的 COW/推进污染：C 再续起 == 登记时刻快照。
        if (ok) {
            engine::Qwen4expPrefixOpenResult cres;
            const engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
                rc.fx.pool, rc.plan, idx, fp, ids.data(), L + suffixLen, maxCtx, C, &cres);
            if (!st.ok()) {
                ok = false;
                why = "C prefix_open: " + st.message;
            } else {
                std::string pw;
                if (!cres.lookup.hit || cres.seeded_tokens != L || C.position != L ||
                    !pagesEqualSnap(C, snapAtReg, pw)) {
                    ok = false;
                    why = "B 推进后检查点页被污染";
                }
                std::string serr;
                if (ok && !verifyStateAgainstCapture(rc.plan, C, capAtReg, &serr)) {
                    ok = false;
                    why = "B 推进后检查点快照被污染: " + serr;
                }
            }
        }
        const std::uint64_t tEnd = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        engine::release_qwen4exp_session(rc.fx.pool, &C);
        engine::release_qwen4exp_session(rc.fx.pool, &B);
        engine::release_qwen4exp_session(rc.fx.pool, &R);
        tb.releaseAll();
        if (ok) {
            engine::Qwen4expPrefixStats stt;
            idx.stats(&stt);
            if (stt.resumed_sessions != 2 || stt.saved_token_steps != 2ull * L) {
                ok = false;
                why = "续起统计不符（resumed=2 saved=2L）";
            }
        }
        idx.clear();
        if (ok && rc.fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "释放后池未回基线: live=" + ll(rc.fx.pool.stats().liveBytes) +
                  " base=" + ll(baseLive);
        }
        if (ok) {
            char buf[900];
            std::snprintf(buf, sizeof(buf),
                          "B1 真模型链：A 登记 L=64（页 128，L 在共享页 0）→ A 推进 %u token（写共享页 0 "
                          "COW 新页）→ clear→release（源会话销毁）→ 检查点存活：page_refs=%llu、快照 "
                          "%llu B（%.2f MiB）、保留 L 段页 %llu B（%.2f MiB），池精确 = 基线 + 快照 + 保留页；"
                          "→ B 续起 L 点页/两块递归状态逐字节==登记时刻快照（%s）→ B suffix+gen 12 步 vs "
                          "从头算 %u 步 logits/生成序列/终态逐位一致 %s；C 再续起仍==登记时刻快照（无污染）",
                          advTokens, static_cast<unsigned long long>(2 * attnCount),
                          static_cast<unsigned long long>(snapBytes), mib(snapBytes),
                          static_cast<unsigned long long>(retainedPageBytes),
                          mib(retainedPageBytes), fmtTokSeq(genB).c_str(),
                          L + suffixLen + genSteps, fmtTokSeq(genB).c_str());
            info = buf;
            char tb2[220];
            std::snprintf(tb2, sizeof(tb2),
                          "观测耗时（仅记录、非计时结论）：A 前缀+推进+销毁 %.1f s，B+R 对照 %.1f s",
                          static_cast<double>(tA1 - tA0) / 1000.0,
                          static_cast<double>(tEnd - tA1) / 1000.0);
            if (ok && !info.empty()) info += std::string("；") + tb2;
        }
    }
    report(name, ok, why, info);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argv;
    if (argc > 1) {
        std::fprintf(stderr, "usage: qwen4exp_prefix_selftest\n");
        return a04::kExitInvalidUsage;
    }
    const char* kOfflineNames[] = {"prefix_env_contract", "prefix_offline_guards",
                                   "prefix_offline_checkpoint_refcount",
                                   "prefix_offline_register_reject_no_orphans",
                                   "prefix_offline_checkpoint_outlives_source"};
    const char* kRealNames[] = {"real_prefix_b3_two_sessions_bitwise", "real_prefix_resume_l64",
                                "real_prefix_resume_l256",
                                "real_prefix_checkpoint_outlives_source"};
    const std::string specPath = resolveSpecPath();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        for (const char* n : kOfflineNames) skip(n, "spec.json 不存在: " + specPath);
        for (const char* n : kRealNames) skip(n, "spec.json 不存在: " + specPath);
        std::printf("[qwen4exp_prefix_selftest] ran=%d failures=%d skipped=%d\n", g_ran,
                    g_failures, g_skipped);
        return g_ran == 0 ? a04::kExitNoTestsRun
                          : (g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk);
    }
    Fx fx;
    if (!fx.device.available()) {
        for (const char* n : kOfflineNames) skip(n, "设备不可用");
        for (const char* n : kRealNames) skip(n, "设备不可用");
        std::printf("[qwen4exp_prefix_selftest] ran=%d failures=%d skipped=%d\n", g_ran,
                    g_failures, g_skipped);
        return g_ran == 0 ? a04::kExitNoTestsRun
                          : (g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk);
    }
    {
        Qwen4expPlan plan;
        Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, plan);
        if (!pst.ok()) {
            for (const char* n : kOfflineNames) report(n, false, "spec 加载失败: " + pst.message);
        } else {
            testEnvContract(fx, plan);
            testOfflineGuards(fx, plan);
            testOfflineCheckpointRefcount(fx, plan);
            testOfflineRejectNoOrphans(fx, plan);
            testOfflineCheckpointOutlivesSource(fx, plan);
        }
    }
    if (std::getenv("J02_SKIP_REAL") != nullptr) {
        for (const char* n : kRealNames) skip(n, "J02_SKIP_REAL 已设置");
    } else {
        RealCtx rc;
        std::string why;
        if (!loadReal(rc, why)) {
            for (const char* n : kRealNames) skip(n, why);
        } else {
            testRealB3(rc);
            testRealResume(rc, "real_prefix_resume_l64", 64, "128", 8, 4);
            testRealResume(rc, "real_prefix_resume_l256", 256, nullptr, 8, 4);
            testRealOutlivesSource(rc);
            engine::release_qwen4exp_weights(rc.fx.pool, &rc.weights);
        }
    }
    std::printf("[qwen4exp_prefix_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures,
                g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk;
}
