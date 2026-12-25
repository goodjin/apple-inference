// tests/engine/qwen4exp_evict_test.cpp —— J03 eviction 自测（qwen4exp_evict_selftest）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §4（§4.1 四级回收 + B4 节点驱逐、
// §4.2 损坏快照重算、§4.3 隐私红线、§4.4 与 J02 交接）；任务卡 tasks/J.md J03：
// 实现无引用回收、压力降级和可选本地快照；验收 = 损坏快照重算，活跃状态不可回收；
// 默认不持久化私有请求。
//
// 覆盖：
//   A. 离线（仅需 spec，不需权重；spec 缺失即 SKIP）：
//      - evict_env_contract：默认全关 = J02 路径零变化（不挂观察者、不驱逐、不收缩、
//        不落盘）；开 J03 后账本接管 / pin / 水位表入账（每检查点 63.09 MiB + 页引用）。
//      - evict_offline_unreferenced_reclaim（验收 1）：页归零归还 + 检查点 LRU 驱逐
//        （上限触发：超每域/超全局上限 → 最旧无引用被驱 → 引用一致性）；被引用检查点
//        不让位（全被引用 → CapacityExceeded）；显式 evict_unreferenced / evict_checkpoint。
//      - evict_offline_pressure_levels（验收 2）：水位注入下三级各有动作（L1 无引用驱逐、
//        L2 非当前活跃检查点驱逐、L3 拒收新 register + 暂停新快照）；活跃不可回收硬门：
//        引用中的检查点/页在降级后逐位不变（快照 blob、页内容、会话状态缓冲、cur）。
//      - evict_offline_pressure_overhead：检查点全局开销水位（4/8 个当量）触发 L1；
//        水位表 B4 入账（63.09 MiB/检查点 + 页引用字节/项数）。
//      - evict_offline_orphan_shrink（验收 5）：构造 trie → 删检查点 → 深层无检查点节点
//        由深到浅回收计数；仍有检查点的祖先保留；空树/空域移除；跨域互不影响。
//      - evict_offline_snapshot_privacy（验收 4）：默认关不建目录不写文件；开时域白名单
//        + 调用方显式公开声明 + 压力暂停三道闸门；文件 0600、目录 0700、退出清理。
//      - evict_offline_snapshot_roundtrip（验收 3 离线）：好快照加载 == 源 L 点状态逐位
//        （页、两块 ping-pong 缓冲、cur、position/tokens_seen）；损坏矩阵（payload 位翻转、
//        头部位翻转、魔数、截断、追加字节、哈希位翻转）→ 丢弃文件 + out 不泄漏 + 调用方
//        从零 open 重算。
//   B. 真实主模型（模型 / spec 缺失或 J03_SKIP_REAL=1 即 SKIP）：
//      - real_snapshot_resume_and_corrupt_recompute（验收 3 硬门）：A 算前缀 L=64 → 登记
//        检查点 → 落盘快照；好快照加载续起 B 补后缀 + 贪心 G 步与从头算 R 逐位一致
//        （logits / 生成 token / 终态）；写坏快照 → 加载失败丢弃 → 从零全量 prefill 重算
//        结果与 R 逐位一致。
//
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"
#include "qwen4exp_evict.hpp"
#include "qwen4exp_prefix.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"
#include "tokenizer.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <sys/stat.h>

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
        std::printf("[qwen4exp_evict_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_evict_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_evict_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_evict_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

// env 切换（RAII：析构恢复原值；value==nullptr 表示 unset）。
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
        const rt::Status st = pool->allocate(desc, out.id, out.ptr, outBytes, "j03.evict.test");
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
            if (id != 0) pool->release(id, "j03.evict.test");
        }
        ids.clear();
    }
    ~TBufs() { releaseAll(); }
};

std::string resolveSpecPath() {
    if (const char* env = std::getenv("J03_SPEC")) return env;
    if (const char* env = std::getenv("J02_SPEC")) return env;
    if (const char* env = std::getenv("G09_SPEC")) return env;
    return std::string(J03_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
}

std::string resolveModelDir() {
    if (const char* env = std::getenv("J03_MODEL_DIR")) return env;
    return J03_MODEL_DIR_DEFAULT;
}

std::string resolveRunDir() { return std::string(J03_REPO_ROOT) + "/.runs/J03"; }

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
    for (std::uint32_t i = 0; i < n; ++i) out[i] = seed + static_cast<std::int32_t>(i * 3);
    return out;
}

std::uint64_t fnv64(const void* data, std::size_t len, std::uint64_t h = 1469598103934665603ull) {
    const std::uint8_t* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

std::string ll(std::uint64_t v) { return std::to_string(static_cast<unsigned long long>(v)); }

double mib(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

// ---------------------------------------------------------------------------
// 离线辅助：页快照 / 状态种子 / 活跃态金标 / 检查点金标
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

bool pagesEqualSnap(const Qwen4expSession& s, const std::vector<PageSnap>& snap, std::string& why) {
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

// 活跃态金标：每层活跃缓冲（cur 指向的那一块）的字节 + cur 选择子。
struct ActiveCapture {
    std::vector<std::vector<std::uint8_t>> ssm, conv, hist;
    std::vector<std::uint8_t> ssm_cur, conv_cur, hist_cur;
};

bool captureActive(const Qwen4expPlan& plan, const Qwen4expSession& s, ActiveCapture& out,
                   std::string& err) {
    std::vector<engine::Qwen4expStateLayerView> v;
    if (!engine::qwen4exp_session_state_views(s, plan, &v).ok()) {
        err = "state_views 失败";
        return false;
    }
    out.ssm_cur = s.ssm_state_cur;
    out.conv_cur = s.ssm_conv_cur;
    out.hist_cur = s.ple_hist_cur;
    out.ssm.assign(v.size(), {});
    out.conv.assign(v.size(), {});
    out.hist.assign(v.size(), {});
    for (std::size_t li = 0; li < v.size(); ++li) {
        const auto& x = v[li];
        auto grab = [](void* p, std::uint64_t n, std::vector<std::uint8_t>& dst) {
            if (p == nullptr || n == 0) return;
            dst.assign(static_cast<std::uint8_t*>(p), static_cast<std::uint8_t*>(p) + n);
        };
        if (x.ssm_bytes > 0) {
            grab(x.ssm[s.ssm_state_cur[li] ? 1 : 0], x.ssm_bytes, out.ssm[li]);
        }
        if (x.conv_bytes > 0) {
            grab(x.conv[s.ssm_conv_cur[li] ? 1 : 0], x.conv_bytes, out.conv[li]);
        }
        if (x.ple_hist_bytes > 0) {
            grab(x.ple_hist[s.ple_hist_cur[li] ? 1 : 0], x.ple_hist_bytes, out.hist[li]);
        }
    }
    return true;
}

// 会话活跃态 vs 金标逐位。also_inactive=true 时要求两块 ping-pong 都等于金标活跃字节
// （快照加载不变式：两块都写回快照）；cur 选择子必须与金标一致。
bool activeEqualsCapture(const Qwen4expPlan& plan, const Qwen4expSession& s,
                         const ActiveCapture& cap, bool also_inactive, std::string& err) {
    if (s.ssm_state_cur != cap.ssm_cur || s.ssm_conv_cur != cap.conv_cur ||
        s.ple_hist_cur != cap.hist_cur) {
        err = "cur 选择子与金标不一致";
        return false;
    }
    std::vector<engine::Qwen4expStateLayerView> v;
    if (!engine::qwen4exp_session_state_views(s, plan, &v).ok()) {
        err = "state_views 失败";
        return false;
    }
    if (v.size() != cap.ssm.size()) {
        err = "层数不一致";
        return false;
    }
    for (std::size_t li = 0; li < v.size(); ++li) {
        const auto& x = v[li];
        auto cmp = [&](void* active, void* other, const std::vector<std::uint8_t>& gold,
                       const char* what) -> bool {
            if (gold.empty()) return true;
            if (active == nullptr || std::memcmp(active, gold.data(), gold.size()) != 0) {
                err = std::string(what) + " 活跃缓冲与金标不一致层=" + std::to_string(li);
                return false;
            }
            if (also_inactive) {
                if (other == nullptr || std::memcmp(other, gold.data(), gold.size()) != 0) {
                    err = std::string(what) + " 另一块缓冲与金标不一致层=" + std::to_string(li);
                    return false;
                }
            }
            return true;
        };
        if (x.ssm_bytes > 0) {
            const int c = s.ssm_state_cur[li] ? 1 : 0;
            if (!cmp(x.ssm[c], x.ssm[c ? 0 : 1], cap.ssm[li], "SSM state")) return false;
        }
        if (x.conv_bytes > 0) {
            const int c = s.ssm_conv_cur[li] ? 1 : 0;
            if (!cmp(x.conv[c], x.conv[c ? 0 : 1], cap.conv[li], "SSM conv")) return false;
        }
        if (x.ple_hist_bytes > 0) {
            const int c = s.ple_hist_cur[li] ? 1 : 0;
            if (!cmp(x.ple_hist[c], x.ple_hist[c ? 0 : 1], cap.hist[li], "PLE hist")) return false;
        }
    }
    return true;
}

// 检查点内容金标（快照 blob 哈希 + 页内容哈希 + 字节账）。
struct CheckpointGold {
    std::uint64_t blob_hash = 0;
    std::uint64_t page_hash = 0;
    std::uint64_t snap_bytes = 0;
    std::uint64_t blob_bytes = 0;
    std::uint64_t page_refs = 0;
    std::uint64_t page_bytes = 0;
    std::uint32_t position = 0;
};

bool captureCheckpoint(engine::Qwen4expPrefixIndex& idx, std::uint64_t id, CheckpointGold& g,
                       std::string& err) {
    engine::Qwen4expCheckpointView v;
    if (!idx.checkpoint_view(id, &v)) {
        err = "检查点不存在 id=" + ll(id);
        return false;
    }
    g = CheckpointGold{};
    g.position = v.position;
    g.snap_bytes = v.snap_bytes;
    g.blob_bytes = v.ssm_bytes + v.conv_bytes + v.hist_bytes;
    g.blob_hash = fnv64(v.snap_ptr, static_cast<std::size_t>(g.blob_bytes));
    g.page_refs = v.page_refs;
    g.page_bytes = v.page_bytes;
    std::uint64_t ph = 1469598103934665603ull;
    auto scan = [&](const std::vector<std::vector<Qwen4expPagePtr>>& tables) {
        for (const auto& tbl : tables) {
            for (const auto& pg : tbl) {
                if (pg) ph = fnv64(pg->cpu, static_cast<std::size_t>(pg->bytes), ph);
            }
        }
    };
    scan(*v.kv_pages);
    scan(*v.idx_pages);
    g.page_hash = ph;
    return true;
}

bool checkpointMatches(engine::Qwen4expPrefixIndex& idx, std::uint64_t id, const CheckpointGold& g,
                       std::string& why) {
    CheckpointGold now;
    if (!captureCheckpoint(idx, id, now, why)) return false;
    if (now.blob_hash != g.blob_hash || now.blob_bytes != g.blob_bytes) {
        why = "检查点快照 blob 不逐位一致 id=" + ll(id);
        return false;
    }
    if (now.page_hash != g.page_hash || now.page_refs != g.page_refs ||
        now.page_bytes != g.page_bytes) {
        why = "检查点页内容/页引用账不一致 id=" + ll(id);
        return false;
    }
    return true;
}

bool cpExists(engine::Qwen4expPrefixIndex& idx, std::uint64_t id) {
    engine::Qwen4expCheckpointView v;
    return idx.checkpoint_view(id, &v);
}

bool openAndSeed(Fx& fx, const Qwen4expPlan& plan, const std::vector<std::int32_t>& tokens,
                 std::uint32_t L, std::uint8_t seedBase, Qwen4expSession& s, std::string& err) {
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 512, s);
    if (!st.ok()) {
        err = "open: " + st.message;
        return false;
    }
    if (!seedOfflineSession(fx, plan, s, tokens, L, seedBase, err)) {
        engine::release_qwen4exp_session(fx.pool, &s);
        return false;
    }
    return true;
}

bool registerThroughEvictor(engine::Qwen4expEvictor& ev, Fx& fx, const Qwen4expPlan& plan,
                            const engine::Qwen4expPrefixFingerprint& fp,
                            const std::vector<std::int32_t>& tokens, std::uint32_t L,
                            std::uint8_t seedBase, std::uint64_t* outId, std::string& err) {
    *outId = 0;
    Qwen4expSession s;
    if (!openAndSeed(fx, plan, tokens, L, seedBase, s, err)) return false;
    const engine::HybridStatus st = ev.register_checkpoint(plan, s, fp, outId);
    engine::release_qwen4exp_session(fx.pool, &s);
    if (!st.ok()) {
        err = "register: " + st.message;
        return false;
    }
    return true;
}

bool isRegularFile(const std::string& path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec) && !ec;
}

bool pathExists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && !ec;
}

std::uint32_t fileMode(const std::string& path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return 0;
    return static_cast<std::uint32_t>(st.st_mode & 0777);
}

std::uint64_t dirFileCount(const std::string& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return 0;
    std::uint64_t n = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        (void)e;
        ++n;
    }
    return n;
}

bool readFileBytes(const std::string& path, std::vector<std::uint8_t>& out) {
    out.clear();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::uint8_t buf[65536];
    for (;;) {
        const std::size_t n = std::fread(buf, 1, sizeof(buf), f);
        if (n > 0) out.insert(out.end(), buf, buf + n);
        if (n < sizeof(buf)) break;
    }
    std::fclose(f);
    return true;
}

bool writeFileBytes(const std::string& path, const std::vector<std::uint8_t>& data) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const std::size_t n = data.empty() ? 0 : std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
    return n == data.size();
}

std::string cleanDir(const std::string& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    return dir;
}

constexpr std::uint64_t kMainSnapshotBytes = 66158592ull;  // 63.09 MiB（主模型每检查点快照）
constexpr std::uint64_t kL64PageBytes = 2949120ull;        // L=64 页 32：10 层 ×2 页 ×(128 KiB+16 KiB)
constexpr std::uint64_t kCpTotalBytes = kMainSnapshotBytes + kL64PageBytes;

// ---------------------------------------------------------------------------
// A1. env 契约：默认全关 = J02 路径零变化；开 J03 后账本/水位表
// ---------------------------------------------------------------------------

void testEnvContract(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_env_contract";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", nullptr);
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e3("QWEN4EXP_SNAPSHOT", nullptr);
    EnvGuard e4("QWEN4EXP_SNAPSHOT_DOMAINS", nullptr);
    EnvGuard e5("QWEN4EXP_SNAPSHOT_DIR", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::string snapDir = cleanDir(resolveRunDir() + "/tmp/env-contract-snap");
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const auto fpB = makeFp("tenant-B", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> T1 = makeTokens(64, 0x100);
    const std::vector<std::int32_t> T2 = makeTokens(64, 0x200);
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    {
        engine::Qwen4expPrefixIndex idx(fx.pool);
        engine::Qwen4expEvictor ev(fx.pool, idx);
        engine::Qwen4expEvictConfig cfg;
        cfg.snapshot_dir = snapDir;
        ev.set_config(cfg);
        // 默认全关
        if (ev.enabled() || ev.pressure_enabled() || ev.snapshot_enabled()) {
            ok = false;
            why = "默认应全关（J03_EVICT / J03_PRESSURE / SNAPSHOT 均未设）";
        }
        std::uint64_t id1 = 0;
        if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T1, 64, 0x10, &id1, why)) ok = false;
        if (ok && id1 == 0) {
            ok = false;
            why = "J03 关时 register 应直接转发 J02 成功";
        }
        if (ok) {
            // J03 关：不驱逐、不收缩、不落盘、不评估压力
            const auto s0 = ev.evict_unreferenced();
            if (s0.checkpoints_evicted != 0) {
                ok = false;
                why = "J03 关时 evict_unreferenced 应为空操作";
            }
            if (ev.evict_checkpoint(id1)) {
                ok = false;
                why = "J03 关时 evict_checkpoint 应返回 false";
            }
            ev.pin_checkpoint(id1);
            if (ev.pin_count(id1) != 0) {
                ok = false;
                why = "J03 关时 pin 账本不生效";
            }
            engine::Qwen4expSnapshotInfo si;
            const engine::HybridStatus sst = ev.save_snapshot(id1, true, &si);
            if (!sst.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::Disabled) {
                ok = false;
                why = "J03/快照关时 save_snapshot 应返回 Disabled（非错误）";
            }
            if (pathExists(snapDir) || dirFileCount(snapDir) != 0) {
                ok = false;
                why = "默认关不得创建快照目录或文件";
            }
            const auto pr = ev.apply_pressure(1000, 1000);
            if (pr.evaluated || pr.level != 0) {
                ok = false;
                why = "压力关时 apply_pressure 应 evaluated=false";
            }
            engine::Qwen4expPrefixStats ps;
            idx.stats(&ps);
            if (ps.checkpoints != 1 || ps.nodes != 1) {
                ok = false;
                why = "J02 索引统计不符（checkpoints/nodes）";
            }
            // J03 关：remove 后孤儿节点保留（J02 原语义零变化）
            bool removed = false;
            idx.remove_checkpoint(id1, &removed);
            idx.stats(&ps);
            if (!removed || ps.nodes != 1) {
                ok = false;
                why = "J03 关时 remove 应保持 J02 原语义（空节点保留）";
            }
            idx.clear();
            if (fx.pool.stats().liveBytes != baseLive) {
                ok = false;
                why = "J03 关清理后池未回基线";
            }
        }
    }
    {
        // J03 开：挂观察者 + 账本接管 + 水位表入账（每检查点 63.09 MiB + 页引用）
        EnvGuard on("QWEN4EXP_J03_EVICT", "1");
        engine::Qwen4expPrefixIndex idx(fx.pool);
        engine::Qwen4expEvictor ev(fx.pool, idx);
        engine::Qwen4expEvictConfig cfg;
        cfg.snapshot_dir = snapDir;
        ev.set_config(cfg);
        if (ok && (!ev.enabled() || ev.pressure_enabled() || ev.snapshot_enabled())) {
            ok = false;
            why = "J03_EVICT=1 时 enabled=true，pressure/snapshot 仍应默认关";
        }
        std::uint64_t id1 = 0;
        if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T1, 64, 0x10, &id1, why)) ok = false;
        if (ok) {
            engine::Qwen4expWatermarkEntry w;
            ev.watermark(&w);
            if (w.checkpoints != 1 || w.per_checkpoint_snapshot_bytes != kMainSnapshotBytes ||
                w.checkpoint_snapshot_bytes != kMainSnapshotBytes) {
                ok = false;
                why = "水位表：每检查点快照应为 66,158,592 B（63.09 MiB），实际 " +
                      ll(w.per_checkpoint_snapshot_bytes);
            }
            if (w.checkpoint_page_refs != 40 || w.per_checkpoint_page_refs != 40 ||
                w.checkpoint_page_bytes != kL64PageBytes) {
                ok = false;
                why = "水位表：L=64 页 32 检查点页引用应为 40 项 / " + ll(kL64PageBytes) + " B";
            }
            if (w.checkpoint_total_bytes != kCpTotalBytes || w.nodes != 1 || w.trees != 1 ||
                w.domains != 1) {
                ok = false;
                why = "水位表：检查点总开销/节点/树/域计数不符";
            }
            if (w.pinned_checkpoints != 0 || w.unreferenced_checkpoints != 1) {
                ok = false;
                why = "水位表：账本引用计数不符";
            }
            info = "checkpoint=" + ll(w.per_checkpoint_snapshot_bytes) + " B（" +
                   std::to_string(mib(w.per_checkpoint_snapshot_bytes)).substr(0, 5) +
                   " MiB）+ 页 " + ll(w.checkpoint_page_refs) + " 项/" +
                   ll(w.checkpoint_page_bytes) + " B；总开销 " + ll(w.checkpoint_total_bytes) + " B";
        }
        if (ok) {
            // pin/unpin 账本 + 续起包装自动 pin
            ev.pin_checkpoint(id1);
            if (ev.pin_count(id1) != 1) {
                ok = false;
                why = "pin 后引用计数应为 1";
            }
            Qwen4expSession B;
            engine::Qwen4expEvictor::OpenResult ores;
            engine::HybridStatus st =
                ev.open_session_with_prefix(fx.pool, plan, fpA, T1.data(), 64, 512, B, &ores);
            if (!st.ok() || !ores.prefix.lookup.hit || !ores.pinned ||
                ores.pinned_checkpoint_id != id1 || B.position != 64 ||
                B.tokens_seen != std::vector<std::int32_t>(T1.begin(), T1.begin() + 64)) {
                ok = false;
                why = "open_session_with_prefix 应命中并 pin 检查点";
            }
            if (ok && ev.pin_count(id1) != 2) {
                ok = false;
                why = "续起命中后 pin 计数应为 2（手工 pin + 续起 pin）";
            }
            engine::Qwen4expEvictStats es;
            ev.stats(&es);
            if (ok && (es.pinned_checkpoints != 1 || es.unreferenced_checkpoints != 0)) {
                ok = false;
                why = "stats：pinned/unreferenced 计数不符";
            }
            ev.unpin_checkpoint(id1);
            ev.unpin_checkpoint(id1);
            if (ok && ev.pin_count(id1) != 0) {
                ok = false;
                why = "unpin 两次后引用计数应回 0";
            }
            engine::release_qwen4exp_session(fx.pool, &B);
            // 未命中（异域）不 pin
            Qwen4expSession C;
            engine::Qwen4expEvictor::OpenResult oresC;
            st = ev.open_session_with_prefix(fx.pool, plan, fpB, T1.data(), 64, 512, C, &oresC);
            if (!st.ok() || oresC.prefix.lookup.hit || oresC.pinned || C.position != 0) {
                ok = false;
                why = "异域 open_session_with_prefix 应不命中且不 pin";
            }
            engine::release_qwen4exp_session(fx.pool, &C);
            // J03 开：显式驱逐后孤儿节点收缩、池归零
            const auto sum = ev.evict_unreferenced();
            engine::Qwen4expPrefixStats ps;
            idx.stats(&ps);
            if (sum.checkpoints_evicted != 1 || sum.nodes_removed != 1 || ps.nodes != 0 ||
                ps.checkpoints != 0 || fx.pool.stats().liveBytes != baseLive) {
                ok = false;
                why = "J03 开时显式驱逐应释放检查点+孤儿节点并使池回基线";
            }
        }
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A2. 无引用回收：页归零归还 + 检查点 LRU 驱逐（验收 1）
// ---------------------------------------------------------------------------

void testUnreferencedReclaim(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_unreferenced_reclaim";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e3("QWEN4EXP_SNAPSHOT", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expEvictor ev(fx.pool, idx);
    engine::Qwen4expPrefixLimits lim;
    lim.max_checkpoints_total = 3;
    lim.max_checkpoints_per_domain = 2;
    idx.set_limits(lim);
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const auto fpB = makeFp("tenant-B", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> T1 = makeTokens(64, 0x100);
    const std::vector<std::int32_t> T2 = makeTokens(64, 0x200);
    const std::vector<std::int32_t> T3 = makeTokens(64, 0x300);
    const std::vector<std::int32_t> T4 = makeTokens(64, 0x400);
    const std::vector<std::int32_t> T5 = makeTokens(64, 0x500);
    const std::vector<std::int32_t> T6 = makeTokens(64, 0x600);
    const std::vector<std::int32_t> T7 = makeTokens(64, 0x700);
    std::uint64_t c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
    auto hit = [&](const engine::Qwen4expPrefixFingerprint& fp, const std::vector<std::int32_t>& T) {
        return idx.lookup(fp, T.data(), 64);
    };
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T1, 64, 0x11, &c1, why)) ok = false;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T2, 64, 0x22, &c2, why)) ok = false;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpB, T3, 64, 0x33, &c3, why)) ok = false;
    CheckpointGold g2, g3;
    if (ok) {
        if (!captureCheckpoint(idx, c2, g2, why) || !captureCheckpoint(idx, c3, g3, why)) ok = false;
    }
    if (ok) {
        engine::Qwen4expPrefixStats ps;
        idx.stats(&ps);
        const std::uint64_t live = fx.pool.stats().liveBytes;
        if (ps.checkpoints != 3 || ps.nodes != 3 || ps.fingerprint_trees != 2 ||
            ps.domains != 2 || idx.checkpoint_count("tenant-A") != 2 ||
            idx.checkpoint_count("tenant-B") != 1) {
            ok = false;
            why = "初始登记统计不符";
        } else if (live != baseLive + 3 * kCpTotalBytes) {
            ok = false;
            why = "初始池账本不符: " + ll(live) + " vs " + ll(baseLive + 3 * kCpTotalBytes);
        }
    }
    // 超每域上限：domain A 第三个 → 驱逐域 A 最旧无引用 c1 → 重试成功
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T4, 64, 0x44, &c4, why)) ok = false;
    if (ok) {
        engine::Qwen4expPrefixStats ps;
        idx.stats(&ps);
        engine::Qwen4expCheckpointView v;
        if (idx.checkpoint_view(c1, &v)) {
            ok = false;
            why = "超每域上限应驱逐最旧无引用 c1";
        } else if (ps.checkpoints != 3 || idx.checkpoint_count("tenant-A") != 2 ||
                   idx.checkpoint_count("tenant-B") != 1) {
            ok = false;
            why = "每域上限让位后检查点分布不符";
        } else if (hit(fpA, T1).hit) {
            ok = false;
            why = "被驱 c1 的前缀不应再命中";
        } else if (!hit(fpA, T2).hit || hit(fpA, T2).checkpoint_id != c2 ||
                   !hit(fpB, T3).hit || !hit(fpA, T4).hit || hit(fpA, T4).checkpoint_id != c4) {
            ok = false;
            why = "让位后其余检查点应仍命中";
        } else if (!checkpointMatches(idx, c2, g2, why) || !checkpointMatches(idx, c3, g3, why)) {
            ok = false;
        } else if (fx.pool.stats().liveBytes != baseLive + 3 * kCpTotalBytes) {
            ok = false;
            why = "驱逐后池账本应精确 = 基线 + 3 检查点（c1 快照+页归零归还）";
        }
        engine::Qwen4expEvictStats es;
        ev.stats(&es);
        engine::Qwen4expPrefixStats ps2;
        idx.stats(&ps2);
        // 注：orphan_nodes_removed 含被拒登记留下的无检查点节点（J02 B2 回滚前）与
        // 被驱 c1 的节点；两种 J02 版本下都 ≥1，且最终节点数 = 3（c2/c3/c4）。
        if (ok && (es.evictions_on_limit != 1 || es.evicted_unreferenced != 1 ||
                   es.orphan_nodes_removed < 1 || ps2.nodes != 3)) {
            ok = false;
            why = "上限让位统计不符: on_limit=" + ll(es.evictions_on_limit) +
                  " evicted_unref=" + ll(es.evicted_unreferenced) +
                  " orphan_nodes=" + ll(es.orphan_nodes_removed) + " nodes=" + ll(ps2.nodes);
        }
    }
    // 超全局上限：domain B 第二个 → 全局 3 已满 → 驱逐全局最旧无引用 c2 → 重试成功
    if (ok && !registerThroughEvictor(ev, fx, plan, fpB, T5, 64, 0x55, &c5, why)) ok = false;
    if (ok) {
        engine::Qwen4expPrefixStats ps;
        idx.stats(&ps);
        if (cpExists(idx, c2) || ps.checkpoints != 3 ||
            idx.checkpoint_count("tenant-A") != 1 || idx.checkpoint_count("tenant-B") != 2) {
            ok = false;
            why = "超全局上限应驱逐全局最旧无引用 c2";
        } else if (hit(fpA, T2).hit || !hit(fpB, T3).hit || !hit(fpA, T4).hit ||
                   !hit(fpB, T5).hit) {
            ok = false;
            why = "全局让位后命中集合不符";
        } else if (!checkpointMatches(idx, c3, g3, why)) {
            ok = false;
        } else if (fx.pool.stats().liveBytes != baseLive + 3 * kCpTotalBytes) {
            ok = false;
            why = "全局让位后池账本不符";
        }
    }
    // 被引用检查点不让位：pin c3 → 注册 c6 时跳过 c3 驱逐 c4
    if (ok) {
        ev.pin_checkpoint(c3);
        if (!registerThroughEvictor(ev, fx, plan, fpA, T6, 64, 0x66, &c6, why)) ok = false;
        if (ok) {
            engine::Qwen4expCheckpointView v;
            if (idx.checkpoint_view(c4, &v)) {
                ok = false;
                why = "应驱逐次旧无引用 c4（跳过被引用 c3）";
            } else if (!idx.checkpoint_view(c3, &v) || ev.pin_count(c3) != 1) {
                ok = false;
                why = "被引用检查点 c3 不应被驱逐";
            } else if (!checkpointMatches(idx, c3, g3, why)) {
                ok = false;
            }
        }
    }
    // 全被引用：register 返回 CapacityExceeded（本次不登记、非错误），索引不变
    if (ok) {
        ev.pin_checkpoint(c5);
        ev.pin_checkpoint(c6);
        Qwen4expSession s;
        std::string err;
        if (!openAndSeed(fx, plan, T7, 64, 0x77, s, err)) {
            ok = false;
            why = err;
        } else {
            const std::uint64_t liveBefore = fx.pool.stats().liveBytes;
            std::uint64_t c7out = 123;
            const engine::HybridStatus st = ev.register_checkpoint(plan, s, fpA, &c7out);
            if (st.code != engine::HybridCode::CapacityExceeded || c7out != 0) {
                ok = false;
                why = "全被引用时 register 应 CapacityExceeded（out_id=0）";
            } else if (fx.pool.stats().liveBytes != liveBefore) {
                ok = false;
                why = "CapacityExceeded 时索引/池不应变化";
            } else {
                engine::Qwen4expPrefixStats ps;
                idx.stats(&ps);
                if (ps.checkpoints != 3 || !cpExists(idx, c3) ||
                    !cpExists(idx, c5) || !cpExists(idx, c6)) {
                    ok = false;
                    why = "CapacityExceeded 后检查点集合应不变";
                }
            }
            engine::release_qwen4exp_session(fx.pool, &s);
            (void)c7;
        }
    }
    // 显式驱逐：max_count=1 驱逐最旧无引用；pinned 保留
    if (ok) {
        ev.unpin_checkpoint(c5);
        ev.unpin_checkpoint(c6);
        ev.unpin_checkpoint(c3);
        // c3 仍 pinned？上面已 unpin → 现在全部无引用
        ev.pin_checkpoint(c5);
        const auto s1 = ev.evict_unreferenced(1);
        if (s1.checkpoints_evicted != 1 || s1.snapshot_bytes_freed != kMainSnapshotBytes ||
            s1.page_bytes_freed != kL64PageBytes || s1.nodes_removed < 1) {
            ok = false;
            why = "显式 evict_unreferenced(1) 汇总不符（应驱最旧无引用 c3 并归还页/快照）: evicted=" +
                  ll(s1.checkpoints_evicted) + " snap=" + ll(s1.snapshot_bytes_freed) + " page=" +
                  ll(s1.page_bytes_freed) + " nodes=" + ll(s1.nodes_removed);
        } else {
            engine::Qwen4expCheckpointView v;
            if (idx.checkpoint_view(c3, &v) || !idx.checkpoint_view(c5, &v) ||
                !idx.checkpoint_view(c6, &v)) {
                ok = false;
                why = "显式驱逐应驱 c3（最旧无引用）、保留 c5（pinned）/c6";
            } else if (fx.pool.stats().liveBytes != baseLive + 2 * kCpTotalBytes) {
                ok = false;
                why = "显式驱逐后池账本应 = 基线 + 2 检查点";
            }
        }
        if (ok) {
            const auto s2 = ev.evict_unreferenced();
            if (s2.checkpoints_evicted != 1 || !cpExists(idx, c5) || cpExists(idx, c6)) {
                ok = false;
                why = "无参 evict_unreferenced 应只驱无引用 c6、保留 pinned c5";
            }
        }
        if (ok) {
            ev.unpin_checkpoint(c5);
            const auto s3 = ev.evict_unreferenced();
            engine::Qwen4expPrefixStats ps;
            idx.stats(&ps);
            if (s3.checkpoints_evicted != 1 || ps.checkpoints != 0 || ps.nodes != 0 ||
                ps.fingerprint_trees != 0 || ps.domains != 0) {
                ok = false;
                why = "最终显式驱逐后索引应清空（含孤儿节点/空树/空域）";
            } else if (fx.pool.stats().liveBytes != baseLive) {
                ok = false;
                why = "最终驱逐后池应回基线（页归零归还）";
            }
        }
    }
    if (ok) {
        engine::Qwen4expEvictStats es;
        ev.stats(&es);
        info = "evicted_unreferenced=" + ll(es.evicted_unreferenced) +
               " evictions_on_limit=" + ll(es.evictions_on_limit) +
               " orphan_nodes_removed=" + ll(es.orphan_nodes_removed) +
               " 池回基线=" + ll(fx.pool.stats().liveBytes - baseLive) + " B";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A3. 压力降级三级（水位注入）+ 活跃状态不可回收硬门（验收 2）
// ---------------------------------------------------------------------------

void testPressureLevels(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_pressure_levels";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", "1");
    EnvGuard e3("QWEN4EXP_SNAPSHOT", "1");
    EnvGuard e4("QWEN4EXP_SNAPSHOT_DOMAINS", "tenant-A");
    EnvGuard e5("QWEN4EXP_SNAPSHOT_DIR", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::uint64_t quota = 1ull << 30;  // 1 GiB
    const std::string snapDir = cleanDir(resolveRunDir() + "/tmp/pressure-snap");
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expEvictor ev(fx.pool, idx);
    engine::Qwen4expEvictConfig cfg;
    cfg.snapshot_dir = snapDir;
    ev.set_config(cfg);
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const auto fpB = makeFp("tenant-B", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> T1 = makeTokens(64, 0x1100);
    const std::vector<std::int32_t> T2 = makeTokens(64, 0x1200);
    const std::vector<std::int32_t> T3 = makeTokens(64, 0x1300);
    const std::vector<std::int32_t> T4 = makeTokens(64, 0x1400);
    const std::vector<std::int32_t> T7 = makeTokens(64, 0x1700);
    std::uint64_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T1, 64, 0x11, &c1, why)) ok = false;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T2, 64, 0x22, &c2, why)) ok = false;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpB, T3, 64, 0x33, &c3, why)) ok = false;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T4, 64, 0x44, &c4, why)) ok = false;
    CheckpointGold g1, g2, g3, g4;
    if (ok) {
        if (!captureCheckpoint(idx, c1, g1, why) || !captureCheckpoint(idx, c2, g2, why) ||
            !captureCheckpoint(idx, c3, g3, why) || !captureCheckpoint(idx, c4, g4, why)) {
            ok = false;
        }
    }
    // 活跃会话 S1（当前会话，续起 C1）与 S2（续起 C2）
    Qwen4expSession S1, S2;
    if (ok) {
        engine::Qwen4expEvictor::OpenResult r1, r2;
        engine::HybridStatus st =
            ev.open_session_with_prefix(fx.pool, plan, fpA, T1.data(), 64, 512, S1, &r1);
        if (!st.ok() || !r1.pinned || r1.pinned_checkpoint_id != c1 || S1.position != 64) {
            ok = false;
            why = "S1 应从 C1 续起并被 pin";
        }
        if (ok) {
            st = ev.open_session_with_prefix(fx.pool, plan, fpA, T2.data(), 64, 512, S2, &r2);
            if (!st.ok() || !r2.pinned || r2.pinned_checkpoint_id != c2 || S2.position != 64) {
                ok = false;
                why = "S2 应从 C2 续起并被 pin";
            }
        }
        if (ok) {
            ev.set_current_checkpoint(c1);
            if (ev.current_checkpoint() != c1 || ev.pin_count(c1) != 1 || ev.pin_count(c2) != 1) {
                ok = false;
                why = "当前会话检查点/pin 账本不符";
            }
        }
    }
    // 活跃状态金标（页 + 活跃缓冲 + cur）
    std::vector<PageSnap> pagesS1, pagesS2;
    ActiveCapture capS1, capS2;
    if (ok) {
        snapshotPages(S1, pagesS1);
        snapshotPages(S2, pagesS2);
        if (!captureActive(plan, S1, capS1, why) || !captureActive(plan, S2, capS2, why)) ok = false;
    }
    auto activeIntact = [&](const char* phase) -> bool {
        std::string e;
        if (!pagesEqualSnap(S1, pagesS1, e)) {
            why = std::string(phase) + "：S1 页被改动：" + e;
            return false;
        }
        if (!pagesEqualSnap(S2, pagesS2, e)) {
            why = std::string(phase) + "：S2 页被改动：" + e;
            return false;
        }
        if (!activeEqualsCapture(plan, S1, capS1, false, e)) {
            why = std::string(phase) + "：S1 活跃状态被改动：" + e;
            return false;
        }
        if (!activeEqualsCapture(plan, S2, capS2, false, e)) {
            why = std::string(phase) + "：S2 活跃状态被改动：" + e;
            return false;
        }
        if (!checkpointMatches(idx, c1, g1, e)) {
            why = std::string(phase) + "：当前会话检查点 C1 被改动：" + e;
            return false;
        }
        return true;
    };

    // ---- 第 1 级：水位注入 0.72×quota → 驱逐无引用最旧（C3）；C1/C2/C4 与活跃状态不动 ----
    if (ok) {
        const engine::Qwen4expPressureResult pr = ev.apply_pressure(773094113ull, quota);
        if (!pr.evaluated || pr.level_before != 1 || pr.level != 1 || pr.level1_evicted != 1 ||
            pr.level2_evicted != 0 || pr.register_rejected || pr.snapshot_paused) {
            ok = false;
            why = "第 1 级结果不符（应 level=1、驱逐 1 个无引用、无 L2/L3）";
        } else if (cpExists(idx, c3) || !cpExists(idx, c4) || !cpExists(idx, c1) ||
                   !cpExists(idx, c2)) {
            ok = false;
            why = "第 1 级应驱逐最旧无引用 C3、保留 C1（当前）/C2（被引用）/C4；实际存在: c1=" +
                  std::to_string(cpExists(idx, c1)) + " c2=" + std::to_string(cpExists(idx, c2)) +
                  " c3=" + std::to_string(cpExists(idx, c3)) + " c4=" +
                  std::to_string(cpExists(idx, c4));
        } else if (!activeIntact("第 1 级后")) {
            ok = false;
        } else if (!checkpointMatches(idx, c2, g2, why) || !checkpointMatches(idx, c4, g4, why)) {
            ok = false;
        } else if (!idx.lookup(fpA, T1.data(), 64).hit || !idx.lookup(fpA, T2.data(), 64).hit ||
                   idx.lookup(fpB, T3.data(), 64).hit) {
            ok = false;
            why = "第 1 级后命中集合不符";
        }
    }
    // ---- 第 2 级：水位注入 0.92×quota → L1 驱 C4 仍不够 → L2 驱非当前活跃 C2；C1 保留 ----
    if (ok) {
        const engine::Qwen4expPressureResult pr = ev.apply_pressure(987842406ull, quota);
        if (!pr.evaluated || pr.level_before != 2 || pr.level != 2 || pr.level1_evicted != 1 ||
            pr.level2_evicted != 1 || pr.register_rejected || pr.snapshot_paused) {
            ok = false;
            why = "第 2 级结果不符（应 L1 驱 C4 + L2 驱 C2、无 L3）";
        } else if (cpExists(idx, c4) || cpExists(idx, c2) || !cpExists(idx, c1)) {
            ok = false;
            why = "第 2 级应驱 C4（无引用）与 C2（非当前活跃），保留当前会话的 C1";
        } else if (!activeIntact("第 2 级后")) {
            ok = false;
        } else {
            int il0 = -1;
            for (int il = 0; il < plan.layer_count(); ++il) {
                if (plan.layer_kind(il) == Qwen4expLayerKind::Attn) {
                    il0 = il;
                    break;
                }
            }
            if (il0 < 0 || S2.kv_pages.size() <= static_cast<std::size_t>(il0) ||
                S2.kv_pages[static_cast<std::size_t>(il0)].size() < 2 ||
                !S2.kv_pages[static_cast<std::size_t>(il0)][0] ||
                !S2.kv_pages[static_cast<std::size_t>(il0)][1]) {
                ok = false;
                why = "第 2 级后 S2 的共享页不应被归还（活跃引用保活）";
            } else if (!idx.lookup(fpA, T1.data(), 64).hit ||
                       idx.lookup(fpA, T2.data(), 64).hit ||
                       idx.lookup(fpA, T4.data(), 64).hit) {
                ok = false;
                why = "第 2 级后命中集合不符";
            } else {
                engine::Qwen4expWatermarkEntry w;
                ev.watermark(&w);
                if (w.checkpoints != 1 || w.checkpoint_snapshot_bytes != kMainSnapshotBytes ||
                    w.checkpoint_page_refs != 40) {
                    ok = false;
                    why = "第 2 级后水位表应只剩 C1（63.09 MiB + 40 页引用）";
                }
            }
        }
    }
    // ---- 第 3 级：水位注入 0.96×quota → 无可驱逐 → 拒收新 register + 暂停新快照 ----
    if (ok) {
        const engine::Qwen4expPressureResult pr = ev.apply_pressure(1030792151ull, quota);
        if (!pr.evaluated || pr.level_before != 3 || pr.level != 3 || pr.level1_evicted != 0 ||
            pr.level2_evicted != 0 || !pr.register_rejected || !pr.snapshot_paused ||
            !ev.pressure_degraded()) {
            ok = false;
            why = "第 3 级结果不符（应 level=3、拒收 register、暂停快照、degraded=true）";
        } else {
            Qwen4expSession s;
            std::string err;
            if (!openAndSeed(fx, plan, T7, 64, 0x77, s, err)) {
                ok = false;
                why = err;
            } else {
                std::uint64_t out = 99;
                const engine::HybridStatus st = ev.register_checkpoint(plan, s, fpA, &out);
                engine::Qwen4expPrefixStats ps;
                idx.stats(&ps);
                engine::Qwen4expEvictStats es;
                ev.stats(&es);
                if (st.code != engine::HybridCode::CapacityExceeded || out != 0 ||
                    ps.checkpoints != 1 || es.level3_register_rejects != 1) {
                    ok = false;
                    why = "第 3 级应拒收新 register（CapacityExceeded、out_id=0、索引不变）";
                }
                engine::release_qwen4exp_session(fx.pool, &s);
            }
            if (ok) {
                engine::Qwen4expSnapshotInfo si;
                const engine::HybridStatus sst = ev.save_snapshot(c1, true, &si);
                if (!sst.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::PressurePaused ||
                    pathExists(snapDir)) {
                    ok = false;
                    why = "第 3 级应暂停新本地快照（PressurePaused、不建目录不写文件）";
                }
            }
            if (ok && !activeIntact("第 3 级后")) ok = false;
        }
    }
    // ---- 回落：水位 0.50×quota → 解除降级，register 恢复 ----
    if (ok) {
        const engine::Qwen4expPressureResult pr = ev.apply_pressure(quota / 2, quota);
        if (!pr.evaluated || pr.level_before != 0 || pr.level != 0 || pr.register_rejected ||
            pr.snapshot_paused || ev.pressure_degraded()) {
            ok = false;
            why = "水位回落后应解除降级（level=0、degraded=false）";
        } else {
            std::uint64_t c7 = 0;
            if (!registerThroughEvictor(ev, fx, plan, fpA, T7, 64, 0x77, &c7, why)) {
                ok = false;
            } else if (c7 == 0 || !cpExists(idx, c7)) {
                ok = false;
                why = "降级解除后 register 应恢复成功";
            }
        }
    }
    if (ok) {
        engine::Qwen4expEvictStats es;
        ev.stats(&es);
        info = "L1 触发 " + ll(es.pressure_level1) + " 次、L2 " + ll(es.pressure_level2) + " 次、L3 " +
               ll(es.pressure_level3) + " 次；evicted_unreferenced=" +
               ll(es.evicted_unreferenced) + " evicted_active=" + ll(es.evicted_active) +
               "；活跃页/状态/当前检查点全程逐位不变";
    }
    ev.unpin_checkpoint(c1);
    ev.unpin_checkpoint(c2);
    ev.set_current_checkpoint(0);
    engine::release_qwen4exp_session(fx.pool, &S1);
    engine::release_qwen4exp_session(fx.pool, &S2);
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "清理后池未回基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A4. 检查点全局开销水位触发第 1 级 + 水位表 B4 入账
// ---------------------------------------------------------------------------

void testPressureOverhead(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_pressure_overhead";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e3("QWEN4EXP_SNAPSHOT", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    engine::Qwen4expPrefixIndex idx(fx.pool);
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    std::uint64_t ids[5] = {0, 0, 0, 0, 0};
    std::vector<std::vector<std::int32_t>> toks;
    // 先在压力关下登记 5 个无引用检查点（5×69,107,712 = 345,538,560 B ≥ 4 当量
    // 264,634,368 B）——避免登记时自动触发开销水位。
    {
        engine::Qwen4expEvictor ev0(fx.pool, idx);
        for (int i = 0; i < 5 && ok; ++i) {
            toks.push_back(makeTokens(64, 0x2000 + i * 0x100));
            if (!registerThroughEvictor(ev0, fx, plan, fpA, toks.back(), 64,
                                        static_cast<std::uint8_t>(0x50 + i), &ids[i], why)) {
                ok = false;
            }
        }
    }
    CheckpointGold g3, g4, g5;
    if (ok) {
        if (!captureCheckpoint(idx, ids[2], g3, why) || !captureCheckpoint(idx, ids[3], g4, why) ||
            !captureCheckpoint(idx, ids[4], g5, why)) {
            ok = false;
        }
    }
    {
        // 压力开：构造时接管 5 个已有检查点（LRU 次序 = id 升序）→ 检查点开销水位触发 L1
        EnvGuard on("QWEN4EXP_J03_PRESSURE", "1");
        engine::Qwen4expEvictor ev(fx.pool, idx);
        if (ok) {
            engine::Qwen4expWatermarkEntry w;
            ev.watermark(&w);
            if (w.checkpoints != 5 || w.checkpoint_snapshot_bytes != 5 * kMainSnapshotBytes ||
                w.checkpoint_page_refs != 200 || w.checkpoint_page_bytes != 5 * kL64PageBytes ||
                w.checkpoint_total_bytes != 5 * kCpTotalBytes ||
                w.per_checkpoint_snapshot_bytes != kMainSnapshotBytes ||
                w.per_checkpoint_page_refs != 40 || w.unreferenced_checkpoints != 5) {
                ok = false;
                why = "水位表 5 检查点入账不符: cps=" + ll(w.checkpoints) + " snap=" +
                      ll(w.checkpoint_snapshot_bytes) + " refs=" + ll(w.checkpoint_page_refs) +
                      " pbytes=" + ll(w.checkpoint_page_bytes) + " total=" +
                      ll(w.checkpoint_total_bytes) + " perSnap=" +
                      ll(w.per_checkpoint_snapshot_bytes) + " perRefs=" +
                      ll(w.per_checkpoint_page_refs) + " unref=" +
                      ll(w.unreferenced_checkpoints);
            } else if (w.checkpoint_total_bytes <
                       static_cast<std::uint64_t>(engine::kQwen4expPressureLevel1Checkpoints) *
                           engine::kQwen4expCheckpointUnitBytes) {
                ok = false;
                why = "5 检查点全局开销应达第 1 级检查点开销水位（4 当量）";
            }
        }
        if (ok) {
            const engine::Qwen4expPressureResult pr = ev.evaluate_pressure();
            // 4 当量 = 264,634,368：5 检查点 345,538,560 → 驱 C1 → 4 检查点 276,430,848 仍 ≥ →
            // 驱 C2 → 3 检查点 207,323,136 < 264,634,368 → 停。
            if (!pr.evaluated || pr.level_before != 1 || pr.level != 1 || pr.level1_evicted != 2 ||
                pr.level2_evicted != 0 || pr.register_rejected) {
                ok = false;
                why = "检查点开销水位应触发第 1 级并驱逐 2 个无引用检查点: before=" +
                      std::to_string(pr.level_before) + " level=" + std::to_string(pr.level) +
                      " l1=" + std::to_string(pr.level1_evicted) + " l2=" +
                      std::to_string(pr.level2_evicted);
            } else {
                engine::Qwen4expWatermarkEntry w;
                ev.watermark(&w);
                engine::Qwen4expPrefixStats ps;
                idx.stats(&ps);
                if (cpExists(idx, ids[0]) || cpExists(idx, ids[1]) || !cpExists(idx, ids[2]) ||
                    !cpExists(idx, ids[3]) || !cpExists(idx, ids[4])) {
                    ok = false;
                    why = "第 1 级应按 LRU 驱 C1、C2，保留 C3–C5";
                } else if (w.checkpoints != 3 || w.checkpoint_total_bytes != 3 * kCpTotalBytes ||
                           ps.nodes != 3) {
                    ok = false;
                    why = "驱逐后水位表/节点数不符（3 检查点、3 节点）";
                } else if (!checkpointMatches(idx, ids[2], g3, why) ||
                           !checkpointMatches(idx, ids[3], g4, why) ||
                           !checkpointMatches(idx, ids[4], g5, why)) {
                    ok = false;
                }
            }
            if (ok) {
                const engine::Qwen4expPressureResult pr2 = ev.evaluate_pressure();
                if (pr2.level_before != 0 || pr2.level != 0 || pr2.level1_evicted != 0) {
                    ok = false;
                    why = "开销回落后再次评估应为 0 级、无动作";
                }
            }
        }
        if (ok) {
            info = "每检查点快照 66,158,592 B（63.09 MiB）+ 页 40 项/2,949,120 B；5→3 检查点总开销 " +
                   ll(5 * kCpTotalBytes) + " → " + ll(3 * kCpTotalBytes) + " B";
        }
        ev.evict_unreferenced();
    }
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "清理后池未回基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A5. 孤儿节点收缩（验收 5）
// ---------------------------------------------------------------------------

void testOrphanShrink(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_orphan_shrink";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e3("QWEN4EXP_SNAPSHOT", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expEvictor ev(fx.pool, idx);
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const auto fpB = makeFp("tenant-B", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> P = makeTokens(192, 0x3100);
    std::uint64_t cp64 = 0, cp128 = 0, cp192 = 0;
    auto stats = [&]() {
        engine::Qwen4expPrefixStats ps;
        idx.stats(&ps);
        return ps;
    };
    // 同一前缀链 64 ⊂ 128 ⊂ 192：trie 3 个块节点
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, P, 64, 0x10, &cp64, why)) ok = false;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, P, 128, 0x20, &cp128, why)) ok = false;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, P, 192, 0x30, &cp192, why)) ok = false;
    if (ok) {
        const auto ps = stats();
        if (ps.nodes != 3 || ps.fingerprint_trees != 1 || ps.domains != 1 || ps.checkpoints != 3) {
            ok = false;
            why = "构造 trie 后应为 3 节点/1 树/1 域/3 检查点";
        }
    }
    // 删深层检查点 cp192 → 收缩回收最深节点 1 个；cp128 仍命中
    if (ok) {
        bool removed = false;
        idx.remove_checkpoint(cp192, &removed);
        if (!removed || stats().nodes != 3) {
            ok = false;
            why = "remove 本身不应自动收缩（J02 语义；收缩由 J03 触发）";
        } else {
            const engine::Qwen4expPrefixShrinkStats ss = ev.shrink_orphans();
            const auto ps = stats();
            if (ss.nodes_before != 3 || ss.nodes_after != 2 || ss.nodes_removed != 1 ||
                ss.trees_removed != 0 || ss.domains_removed != 0 || ps.nodes != 2) {
                ok = false;
                why = "删深层检查点后应回收 1 个无检查点节点（nodes 3→2）";
            } else {
                const auto lk = idx.lookup(fpA, P.data(), 192);
                if (!lk.hit || lk.matched_tokens != 128 || lk.checkpoint_id != cp128 ||
                    lk.blocks_matched != 2) {
                    ok = false;
                    why = "收缩后应命中 128（matched=128、blocks_matched=2）";
                }
            }
        }
    }
    // 重挂 192；删 64（祖先仍挂着 128/192）→ 不回收任何节点
    if (ok) {
        if (!registerThroughEvictor(ev, fx, plan, fpA, P, 192, 0x31, &cp192, why)) ok = false;
        if (ok && stats().nodes != 3) {
            ok = false;
            why = "重挂 192 后应回到 3 节点";
        }
        if (ok) {
            bool removed = false;
            idx.remove_checkpoint(cp64, &removed);
            const engine::Qwen4expPrefixShrinkStats ss = ev.shrink_orphans();
            if (!removed || ss.nodes_removed != 0 || stats().nodes != 3) {
                ok = false;
                why = "删 64 后节点 1 仍有检查点子树（128/192），不应回收任何节点";
            }
        }
    }
    // 显式驱逐 192 → 回收 1 节点；驱逐 128 → 回收剩余 2 节点 + 空树 + 空域
    if (ok) {
        engine::Qwen4expEvictSummary sum;
        if (!ev.evict_checkpoint(cp192, &sum) || sum.checkpoints_evicted != 1 ||
            sum.nodes_removed != 1 || sum.trees_removed != 0 || sum.domains_removed != 0 ||
            stats().nodes != 2) {
            ok = false;
            why = "驱逐 192 应回收 1 个深层节点（nodes 3→2）";
        }
    }
    if (ok) {
        engine::Qwen4expEvictSummary sum;
        if (!ev.evict_checkpoint(cp128, &sum) || sum.checkpoints_evicted != 1 ||
            sum.nodes_removed != 2 || sum.trees_removed != 1 || sum.domains_removed != 1) {
            ok = false;
            why = "驱逐 128 应回收剩余 2 节点 + 空树 + 空域";
        } else {
            const auto ps = stats();
            if (ps.nodes != 0 || ps.fingerprint_trees != 0 || ps.domains != 0 ||
                ps.checkpoints != 0) {
                ok = false;
                why = "全部回收后索引应清空";
            }
        }
    }
    // 跨域互不影响：domain A 链 128（2 节点） + domain B 64（1 节点）；删 A → 只回收 A
    if (ok) {
        const std::vector<std::int32_t> Q = makeTokens(128, 0x4100);
        std::uint64_t ca = 0, cb = 0;
        if (!registerThroughEvictor(ev, fx, plan, fpA, Q, 128, 0x40, &ca, why)) ok = false;
        if (ok && !registerThroughEvictor(ev, fx, plan, fpB, Q, 64, 0x50, &cb, why)) ok = false;
        if (ok) {
            auto ps = stats();
            if (ps.nodes != 3 || ps.fingerprint_trees != 2 || ps.domains != 2 ||
                ps.checkpoints != 2) {
                ok = false;
                why = "跨域构造后应为 3 节点/2 树/2 域/2 检查点";
            }
        }
        if (ok) {
            bool removed = false;
            idx.remove_checkpoint(ca, &removed);
            const engine::Qwen4expPrefixShrinkStats ss = ev.shrink_orphans();
            const auto ps = stats();
            if (!removed || ss.nodes_removed != 2 || ss.trees_removed != 1 ||
                ss.domains_removed != 1 || ps.nodes != 1 || ps.domains != 1 ||
                ps.checkpoints != 1) {
                ok = false;
                why = "删 A 域检查点应只回收 A 的 2 节点/树/域，B 域不受影响";
            } else {
                const auto lk = idx.lookup(fpB, Q.data(), 64);
                if (!lk.hit || lk.checkpoint_id != cb) {
                    ok = false;
                    why = "B 域检查点应仍命中";
                }
            }
        }
        if (ok) {
            ev.evict_checkpoint(cb);
            const auto ps = stats();
            if (ps.nodes != 0 || ps.domains != 0 || ps.fingerprint_trees != 0) {
                ok = false;
                why = "B 域驱逐后应全部清空";
            }
        }
    }
    if (ok) {
        engine::Qwen4expEvictStats es;
        ev.stats(&es);
        info = "孤儿节点累计回收 " + ll(es.orphan_nodes_removed) + "、空树 " +
               ll(es.orphan_trees_removed) + "、空域 " + ll(es.orphan_domains_removed) +
               "；池回基线=" + ll(fx.pool.stats().liveBytes - baseLive) + " B";
    }
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "清理后池未回基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A6. 快照隐私红线（验收 4）：默认不持久化；开时域白名单 + 公开声明 + 退出清理
// ---------------------------------------------------------------------------

void testSnapshotPrivacy(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_snapshot_privacy";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e3("QWEN4EXP_SNAPSHOT", nullptr);
    EnvGuard e4("QWEN4EXP_SNAPSHOT_DOMAINS", nullptr);
    EnvGuard e5("QWEN4EXP_SNAPSHOT_DIR", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::string snapDir = cleanDir(resolveRunDir() + "/tmp/privacy-snap");
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const auto fpB = makeFp("tenant-B", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> T1 = makeTokens(64, 0x5100);
    const std::vector<std::int32_t> T2 = makeTokens(64, 0x5200);
    engine::Qwen4expPrefixIndex idx(fx.pool);
    std::uint64_t c1 = 0, c2 = 0;
    // ---- 默认关：不建目录、不写文件（隐私红线）----
    {
        engine::Qwen4expEvictor ev(fx.pool, idx);
        engine::Qwen4expEvictConfig cfg;
        cfg.snapshot_dir = snapDir;
        ev.set_config(cfg);
        if (ev.snapshot_enabled()) {
            ok = false;
            why = "QWEN4EXP_SNAPSHOT 未设（默认 0）时 snapshot_enabled 应为 false";
        }
        if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T1, 64, 0x61, &c1, why)) ok = false;
        if (ok) {
            engine::Qwen4expSnapshotInfo si;
            const engine::HybridStatus st = ev.save_snapshot(c1, true, &si);
            if (!st.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::Disabled ||
                !si.path.empty()) {
                ok = false;
                why = "默认关 save_snapshot 应 Ok + Disabled（不写文件）";
            } else if (pathExists(snapDir) || dirFileCount(snapDir) != 0) {
                ok = false;
                why = "默认关不得创建快照目录或文件";
            } else {
                engine::Qwen4expEvictStats es;
                ev.stats(&es);
                if (es.snapshots_written != 0) {
                    ok = false;
                    why = "默认关 snapshots_written 应为 0";
                }
            }
        }
    }
    // ---- 显式开启：域白名单（env）+ 调用方公开声明 + 0600 + 退出清理 ----
    {
        EnvGuard on("QWEN4EXP_SNAPSHOT", "1");
        EnvGuard doms("QWEN4EXP_SNAPSHOT_DOMAINS", "tenant-A");
        engine::Qwen4expEvictor ev(fx.pool, idx);
        engine::Qwen4expEvictConfig cfg;
        cfg.snapshot_dir = snapDir;
        ev.set_config(cfg);
        if (ok && !ev.snapshot_enabled()) {
            ok = false;
            why = "QWEN4EXP_SNAPSHOT=1 时 snapshot_enabled 应为 true";
        }
        if (ok) {
            // 私有请求（未声明公开）：即使域在白名单也不落盘
            engine::Qwen4expSnapshotInfo si;
            const engine::HybridStatus st = ev.save_snapshot(c1, false, &si);
            engine::Qwen4expEvictStats es;
            ev.stats(&es);
            if (!st.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::NotDeclaredPublic ||
                es.snapshots_skipped_private != 1 || pathExists(snapDir)) {
                ok = false;
                why = "私有请求（未声明公开）不得落盘（NotDeclaredPublic、不建目录）";
            }
        }
        if (ok && !registerThroughEvictor(ev, fx, plan, fpB, T2, 64, 0x62, &c2, why)) ok = false;
        if (ok) {
            // 域不在白名单：即使声明公开也不落盘
            engine::Qwen4expSnapshotInfo si;
            const engine::HybridStatus st = ev.save_snapshot(c2, true, &si);
            engine::Qwen4expEvictStats es;
            ev.stats(&es);
            if (!st.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::NotWhitelisted ||
                es.snapshots_skipped_domain != 1 || pathExists(snapDir)) {
                ok = false;
                why = "域不在显式白名单不得落盘（NotWhitelisted、不建目录）";
            }
        }
        if (ok) {
            // 白名单域 + 显式公开声明 → 写盘（文件 0600、目录 0700）
            engine::Qwen4expSnapshotInfo si;
            const engine::HybridStatus st = ev.save_snapshot(c1, true, &si);
            if (!st.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::Written ||
                si.path.empty() || !isRegularFile(si.path) || si.file_bytes == 0 ||
                si.hash1 == 0 || si.hash2 == 0 || si.position != 64) {
                ok = false;
                why = "白名单域 + 公开声明应写盘（Written）";
            } else if (fileMode(si.path) != 0600) {
                ok = false;
                why = "快照文件权限应为 0600，实际 0" + std::to_string(fileMode(si.path));
            } else if (fileMode(snapDir) != 0700) {
                ok = false;
                why = "快照目录权限应为 0700，实际 0" + std::to_string(fileMode(snapDir));
            } else if (si.payload_bytes != 64 * 4 + 40 * 3 + kMainSnapshotBytes + kL64PageBytes) {
                ok = false;
                why = "快照 payload 字节应为 tokens+cur+blob+页 = 69,108,088，实际 " +
                      ll(si.payload_bytes);
            } else if (dirFileCount(snapDir) != 1) {
                ok = false;
                why = "快照目录应只有 1 个文件";
            }
            if (ok) {
                info = "payload=" + ll(si.payload_bytes) + " B file=" + ll(si.file_bytes) +
                       " B mode=0600 dir=0700";
            }
            // 配置白名单优先于 env：改成只允许 tenant-B → C1 不落盘、C2 落盘
            if (ok) {
                engine::Qwen4expEvictConfig cfg2 = cfg;
                cfg2.snapshot_domains = {"tenant-B"};
                ev.set_config(cfg2);
                engine::Qwen4expSnapshotInfo s1, s2;
                const engine::HybridStatus st1 = ev.save_snapshot(c1, true, &s1);
                const engine::HybridStatus st2 = ev.save_snapshot(c2, true, &s2);
                if (!st1.ok() || s1.outcome != engine::Qwen4expSnapshotOutcome::NotWhitelisted ||
                    !st2.ok() || s2.outcome != engine::Qwen4expSnapshotOutcome::Written ||
                    !isRegularFile(s2.path)) {
                    ok = false;
                    why = "config 域白名单应覆盖 env（tenant-B 放行、tenant-A 拒写）";
                }
            }
        }
    }
    // 退出清理：evictor 析构删除本进程写出的快照文件；目录空后一并移除
    if (ok && (pathExists(snapDir) || dirFileCount(snapDir) != 0)) {
        ok = false;
        why = "evictor 析构后应清理快照文件与空目录";
    }
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "清理后池未回基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A7. 快照往返 + 损坏矩阵（验收 3 离线）
// ---------------------------------------------------------------------------

void testSnapshotRoundtrip(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_snapshot_roundtrip";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e3("QWEN4EXP_SNAPSHOT", "1");
    EnvGuard e4("QWEN4EXP_SNAPSHOT_DOMAINS", "tenant-A");
    EnvGuard e5("QWEN4EXP_SNAPSHOT_DIR", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::string snapDir = cleanDir(resolveRunDir() + "/tmp/roundtrip-snap");
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> T = makeTokens(96, 0x6100);
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expEvictor ev(fx.pool, idx);
    engine::Qwen4expEvictConfig cfg;
    cfg.snapshot_dir = snapDir;
    ev.set_config(cfg);
    std::uint64_t cid = 0;
    // A：种状态到 L=64 → 金标（页/活跃态）→ 登记检查点 → 释放 A
    std::vector<PageSnap> goldPages;
    ActiveCapture goldActive;
    {
        Qwen4expSession A;
        std::string err;
        if (!openAndSeed(fx, plan, T, 64, 0x71, A, err)) {
            ok = false;
            why = err;
        } else {
            snapshotPages(A, goldPages);
            if (!captureActive(plan, A, goldActive, why)) ok = false;
            if (ok) {
                const engine::HybridStatus st = ev.register_checkpoint(plan, A, fpA, &cid);
                if (!st.ok() || cid == 0) {
                    ok = false;
                    why = "register: " + st.message;
                }
            }
            engine::release_qwen4exp_session(fx.pool, &A);
        }
    }
    engine::Qwen4expSnapshotInfo si;
    if (ok) {
        const engine::HybridStatus st = ev.save_snapshot(cid, true, &si);
        if (!st.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::Written ||
            !isRegularFile(si.path)) {
            ok = false;
            why = "save_snapshot 应 Written";
        }
    }
    // 好快照加载 == 源 L 点状态逐位
    if (ok) {
        Qwen4expSession B;
        engine::Qwen4expSnapshotLoadInfo li;
        const engine::HybridStatus st = ev.load_snapshot(plan, si.path, 512, B, &li);
        std::string err;
        if (!st.ok() || !li.loaded || li.corrupt || B.position != 64 ||
            B.tokens_seen != std::vector<std::int32_t>(T.begin(), T.begin() + 64)) {
            ok = false;
            why = "好快照加载失败或位置/tokens_seen 不符: " + li.reason;
        } else if (!pagesEqualSnap(B, goldPages, err)) {
            ok = false;
            why = "加载后页与源 L 点不一致：" + err;
        } else if (!activeEqualsCapture(plan, B, goldActive, true, err)) {
            ok = false;
            why = "加载后递归状态与源 L 点不一致：" + err;
        } else {
            // 页表：ATTN 层仅 0..1 页已分配（L=64/页 32），其余页未分配
            std::uint32_t extra = 0;
            for (int il = 0; il < plan.layer_count(); ++il) {
                if (plan.layer_kind(il) != Qwen4expLayerKind::Attn) continue;
                const auto& kvt = B.kv_pages[static_cast<std::size_t>(il)];
                for (std::size_t p = 2; p < kvt.size(); ++p) {
                    if (kvt[p]) ++extra;
                }
            }
            if (extra != 0) {
                ok = false;
                why = "加载后不应多分配页（仅 0..1）";
            }
        }
        engine::release_qwen4exp_session(fx.pool, &B);
    }
    // 损坏矩阵：6 种坏法 → 校验失败 → 丢弃文件 + out 不泄漏 + 调用方从零重算
    if (ok) {
        std::vector<std::uint8_t> good;
        if (!readFileBytes(si.path, good) || good.size() < 64) {
            ok = false;
            why = "读回好快照失败";
        } else {
            struct Variant {
                const char* name;
                std::vector<std::uint8_t> bytes;
            };
            std::vector<Variant> variants;
            {
                Variant v;
                v.name = "payload_bitflip";
                v.bytes = good;
                v.bytes[good.size() - 16 - 1000] ^= 0x5A;  // payload 内（blob/页区）位翻转
                variants.push_back(std::move(v));
            }
            {
                Variant v;
                v.name = "header_bitflip";
                v.bytes = good;
                v.bytes[24] ^= 0x01;  // body 头 position 字段位翻转（哈希覆盖）
                variants.push_back(std::move(v));
            }
            {
                Variant v;
                v.name = "bad_magic";
                v.bytes = good;
                v.bytes[0] ^= 0xFF;
                variants.push_back(std::move(v));
            }
            {
                Variant v;
                v.name = "truncated";
                v.bytes.assign(good.begin(), good.end() - 10);
                variants.push_back(std::move(v));
            }
            {
                Variant v;
                v.name = "trailing_byte";
                v.bytes = good;
                v.bytes.push_back(0x00);
                variants.push_back(std::move(v));
            }
            {
                Variant v;
                v.name = "hash_bitflip";
                v.bytes = good;
                v.bytes[good.size() - 1] ^= 0x80;
                variants.push_back(std::move(v));
            }
            std::uint64_t expectCorrupt = 0;
            for (const Variant& v : variants) {
                if (!ok) break;
                ++expectCorrupt;
                const std::string badPath = snapDir + "/bad_" + v.name + ".q4snap";
                if (!writeFileBytes(badPath, v.bytes)) {
                    ok = false;
                    why = std::string("写坏快照失败: ") + v.name;
                    break;
                }
                Qwen4expSession C;
                engine::Qwen4expSnapshotLoadInfo li;
                const engine::HybridStatus st = ev.load_snapshot(plan, badPath, 512, C, &li);
                engine::Qwen4expEvictStats es;
                ev.stats(&es);
                if (st.ok() || !li.corrupt || !li.discarded || li.loaded || li.reason.empty()) {
                    ok = false;
                    why = std::string("坏快照应校验失败并丢弃: ") + v.name + "（" + li.reason + "）";
                } else if (pathExists(badPath)) {
                    ok = false;
                    why = std::string("坏快照文件应被删除: ") + v.name;
                } else if (C.position != 0 || C.max_ctx != 0 || !C.kv_pages.empty() ||
                           !C.tokens_seen.empty()) {
                    ok = false;
                    why = std::string("坏快照加载失败后 out 应保持未打开: ") + v.name;
                } else if (es.snapshots_corrupt != expectCorrupt) {
                    ok = false;
                    why = std::string("snapshots_corrupt 计数不符: ") + v.name;
                } else {
                    // 调用方按未命中：从零 open 全量重算（位置 0、仅页 0、零共享）
                    engine::HybridStatus ost = engine::open_qwen4exp_session(fx.pool, plan, 512, C);
                    engine::Qwen4expPageStats pgs;
                    if (!ost.ok() || C.position != 0 || !C.tokens_seen.empty() ||
                        !engine::qwen4exp_session_page_stats(C, &pgs).ok() ||
                        pgs.shared_pages != 0 || pgs.kv_pages != 10 || pgs.idx_pages != 10) {
                        ok = false;
                        why = std::string("坏快照后从零重算会话状态不符: ") + v.name;
                    }
                    engine::release_qwen4exp_session(fx.pool, &C);
                }
            }
            if (ok) {
                // 缺失文件：IoError（非 corrupt、不崩溃）
                Qwen4expSession C;
                engine::Qwen4expSnapshotLoadInfo li;
                const engine::HybridStatus st =
                    ev.load_snapshot(plan, snapDir + "/no-such-file.q4snap", 512, C, &li);
                if (st.ok() || li.loaded || li.corrupt || li.discarded) {
                    ok = false;
                    why = "缺失快照文件应返回非 Ok 且非 corrupt";
                }
                // 好快照仍可加载（坏文件未影响原件）
                const engine::HybridStatus gst = ev.load_snapshot(plan, si.path, 512, C, &li);
                if (ok && (!gst.ok() || !li.loaded || C.position != 64)) {
                    ok = false;
                    why = "损坏变体处理后好快照应仍可加载";
                }
                engine::release_qwen4exp_session(fx.pool, &C);
            }
        }
    }
    if (ok) {
        engine::Qwen4expEvictStats es;
        ev.stats(&es);
        info = "好快照加载逐位一致；损坏变体 6 种均丢弃（snapshots_corrupt=" +
               ll(es.snapshots_corrupt) + "）；坏快照后从零 open 位置 0/仅页 0/零共享";
    }
    ev.evict_unreferenced();
    idx.clear();
    ev.cleanup_snapshots();
    if (ok && (pathExists(snapDir) || dirFileCount(snapDir) != 0)) {
        ok = false;
        why = "cleanup_snapshots 后应删除快照文件与空目录";
    }
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "清理后池未回基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A8. 快照身份绑定（找茬 B1）：正常身份匹配通过；同名覆盖 / 身份不符 → 按损坏丢弃重算
// ---------------------------------------------------------------------------

void writeU64le(std::vector<std::uint8_t>& v, std::size_t off, std::uint64_t val) {
    for (int i = 0; i < 8; ++i) v[off + i] = static_cast<std::uint8_t>((val >> (8 * i)) & 0xFFu);
}

std::uint64_t readU64le(const std::vector<std::uint8_t>& v, std::size_t off) {
    std::uint64_t r = 0;
    for (int i = 0; i < 8; ++i) r |= static_cast<std::uint64_t>(v[off + i]) << (8 * i);
    return r;
}

// 把文件 body 的 checkpoint_id 改成 newId 并重算双哈希（模拟「同名/碰撞覆盖」后文件自洽
// 但属于另一个检查点——双哈希全过，只有身份绑定能拦）。
std::vector<std::uint8_t> craftOtherIdSnapshot(const std::vector<std::uint8_t>& good,
                                               std::uint64_t oldId, std::uint64_t newId) {
    std::vector<std::uint8_t> v = good;
    const std::size_t bodyOff = 24;
    const std::size_t bodyLen = v.size() - 24 - 16;
    const std::size_t idOff = bodyOff + 72;  // body 头：checkpoint_id 在偏移 72
    if (readU64le(v, idOff) != oldId) return {};
    writeU64le(v, idOff, newId);
    const std::uint64_t h1 = engine::qwen4exp_snapshot_hash_xxh64(v.data() + bodyOff, bodyLen);
    const std::uint64_t h2 = engine::qwen4exp_snapshot_hash_fnv1a64(v.data() + bodyOff, bodyLen);
    writeU64le(v, bodyOff + bodyLen, h1);
    writeU64le(v, bodyOff + bodyLen + 8, h2);
    return v;
}

std::string hex16(std::uint64_t v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v));
    return std::string(b);
}

void testSnapshotIdentity(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_snapshot_identity";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e3("QWEN4EXP_SNAPSHOT", "1");
    EnvGuard e4("QWEN4EXP_SNAPSHOT_DOMAINS", "tenant-A");
    EnvGuard e5("QWEN4EXP_SNAPSHOT_DIR", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::string snapDir = cleanDir(resolveRunDir() + "/tmp/identity-snap");
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> T = makeTokens(96, 0x7100);
    const std::vector<std::int32_t> prefix(T.begin(), T.begin() + 64);
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expEvictor ev(fx.pool, idx);
    engine::Qwen4expEvictConfig cfg;
    cfg.snapshot_dir = snapDir;
    ev.set_config(cfg);
    std::uint64_t cid = 0;
    std::vector<PageSnap> goldPages;
    ActiveCapture goldActive;
    {
        Qwen4expSession A;
        std::string err;
        if (!openAndSeed(fx, plan, T, 64, 0x71, A, err)) {
            ok = false;
            why = err;
        } else {
            snapshotPages(A, goldPages);
            if (!captureActive(plan, A, goldActive, why)) ok = false;
            if (ok) {
                const engine::HybridStatus st = ev.register_checkpoint(plan, A, fpA, &cid);
                if (!st.ok() || cid == 0) {
                    ok = false;
                    why = "register: " + st.message;
                }
            }
            engine::release_qwen4exp_session(fx.pool, &A);
        }
    }
    engine::Qwen4expSnapshotInfo si;
    if (ok) {
        const engine::HybridStatus st = ev.save_snapshot(cid, true, &si);
        if (!st.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::Written ||
            !isRegularFile(si.path) || si.checkpoint_id != cid || si.domain != "tenant-A" ||
            si.tokens_digest == 0) {
            ok = false;
            why = "save_snapshot 应 Written 且 info 带身份字段（checkpoint_id/domain/tokens_digest）";
        } else {
            const std::string base = std::filesystem::path(si.path).filename().string();
            const std::string wantCp = "_cp" + ll(cid) + "_L64_";
            if (base.find("snap_") != 0 || base.find(wantCp) == std::string::npos) {
                ok = false;
                why = "快照文件名应含 domain 哈希 + checkpoint_id + position：" + base;
            } else {
                info = "文件名 " + base;
            }
        }
    }
    engine::Qwen4expSnapshotIdentity ident;
    if (ok) {
        if (!ev.snapshot_identity(cid, &ident) || ident.checkpoint_id != cid ||
            ident.domain != "tenant-A" || ident.model != fpA.model || ident.templ != fpA.templ ||
            ident.precision != fpA.precision || ident.position != 64 ||
            ident.tokens_digest != si.tokens_digest) {
            ok = false;
            why = "snapshot_identity 与落盘身份不符";
        }
    }
    // ② 正常身份匹配通过：expected（活检查点身份）+ 文件名身份 → 加载成功且状态逐位。
    if (ok) {
        engine::Qwen4expSnapshotLoadInfo pi;
        if (!ev.probe_snapshot(si.path, &ident, &pi) || !pi.loaded || pi.checkpoint_id != cid ||
            pi.tokens_digest != si.tokens_digest) {
            ok = false;
            why = "probe_snapshot 正常身份应通过";
        }
        Qwen4expSession B;
        engine::Qwen4expSnapshotLoadInfo li;
        const engine::HybridStatus st = ev.load_snapshot(plan, si.path, 512, B, &li, &ident);
        std::string err;
        if (!st.ok() || !li.loaded || li.corrupt || li.identity_mismatch ||
            li.checkpoint_id != cid || B.position != 64 || B.tokens_seen != prefix) {
            ok = false;
            why = "正常身份匹配应加载成功（loaded/position/tokens_seen/checkpoint_id）：" + li.reason;
        } else if (!pagesEqualSnap(B, goldPages, err)) {
            ok = false;
            why = "正常身份加载后页不一致：" + err;
        } else if (!activeEqualsCapture(plan, B, goldActive, true, err)) {
            ok = false;
            why = "正常身份加载后递归状态不一致：" + err;
        }
        engine::release_qwen4exp_session(fx.pool, &B);
    }
    // 读回好快照字节（后续构造同名覆盖 / 身份不符变体）。
    std::vector<std::uint8_t> good;
    if (ok && (!readFileBytes(si.path, good) || good.size() < 24 + 104 + 16)) {
        ok = false;
        why = "读回好快照失败或过短";
    }
    // ① 同名覆盖：文件自洽（双哈希/长度/布局全过）但属于另一个 checkpoint_id（cid+1）。
    if (ok) {
        const std::vector<std::uint8_t> crafted = craftOtherIdSnapshot(good, cid, cid + 1);
        if (crafted.empty()) {
            ok = false;
            why = "构造同名覆盖文件失败";
        } else {
            const std::uint64_t h1New = readU64le(crafted, crafted.size() - 16);
            const std::string domHex = hex16(fnv64("tenant-A", 8));
            // 变体 1：文件名声称 cp<cid>（与请求一致），body 是 cp<cid+1>（其余身份相同）。
            const std::string p1 =
                snapDir + "/snap_" + domHex + "_cp" + ll(cid) + "_L64_" + hex16(h1New) + ".q4snap";
            // 变体 2：同名覆盖原好快照路径（文件名内容哈希是旧的、body 是新的）。
            const std::string p2 = si.path;
            // 变体 3：任意文件名（文件名身份校验不适用），靠 expected 身份拦。
            const std::string p3 = snapDir + "/arbitrary_other_id.q4snap";
            struct Case {
                const std::string* path;
                const engine::Qwen4expSnapshotIdentity* expected;
                const char* what;
            };
            const Case cases[] = {{&p1, &ident, "文件名 cp<cid> vs body cp<cid+1>"},
                                  {&p2, &ident, "同名覆盖（原路径内容被替换）"},
                                  {&p3, &ident, "任意文件名 + expected checkpoint_id 不符"}};
            std::uint64_t expectRejected = 0;
            for (const Case& c : cases) {
                if (!ok) break;
                ++expectRejected;
                if (!writeFileBytes(*c.path, crafted)) {
                    ok = false;
                    why = std::string("写覆盖变体失败: ") + c.what;
                    break;
                }
                Qwen4expSession C;
                engine::Qwen4expSnapshotLoadInfo li;
                const engine::HybridStatus st =
                    ev.load_snapshot(plan, *c.path, 512, C, &li, c.expected);
                engine::Qwen4expEvictStats es;
                ev.stats(&es);
                if (st.ok() || !li.corrupt || !li.identity_mismatch || !li.discarded || li.loaded) {
                    ok = false;
                    why = std::string("身份不符应按损坏丢弃: ") + c.what + "（" + li.reason + "）";
                } else if (pathExists(*c.path)) {
                    ok = false;
                    why = std::string("身份不符文件应被删除: ") + c.what;
                } else if (C.position != 0 || C.max_ctx != 0 || !C.kv_pages.empty()) {
                    ok = false;
                    why = std::string("身份不符后 out 应保持未打开: ") + c.what;
                } else if (es.snapshots_identity_rejected != expectRejected) {
                    ok = false;
                    why = std::string("snapshots_identity_rejected 计数不符: ") + c.what;
                } else {
                    // 与 6 种损坏变体同一兜底：调用方从零 open 重算。
                    engine::HybridStatus ost = engine::open_qwen4exp_session(fx.pool, plan, 512, C);
                    engine::Qwen4expPageStats pgs;
                    if (!ost.ok() || C.position != 0 || !C.tokens_seen.empty() ||
                        !engine::qwen4exp_session_page_stats(C, &pgs).ok() ||
                        pgs.shared_pages != 0 || pgs.kv_pages != 10 || pgs.idx_pages != 10) {
                        ok = false;
                        why = std::string("身份不符后从零重算会话状态不符: ") + c.what;
                    }
                    engine::release_qwen4exp_session(fx.pool, &C);
                }
            }
        }
    }
    // expected 逐项不符（tokens_digest / domain / model / templ / precision / position / id）：
    // 真快照复制成任意文件名后，用错误 expected 加载 → 全部身份拒绝（不依赖文件名）。
    if (ok) {
        struct Mut {
            const char* what;
            void (*apply)(engine::Qwen4expSnapshotIdentity&);
        };
        const Mut muts[] = {
            {"tokens_digest", [](engine::Qwen4expSnapshotIdentity& x) { x.tokens_digest ^= 1ull; }},
            {"domain", [](engine::Qwen4expSnapshotIdentity& x) { x.domain = "tenant-B"; }},
            {"model", [](engine::Qwen4expSnapshotIdentity& x) { x.model = "other-model"; }},
            {"templ", [](engine::Qwen4expSnapshotIdentity& x) { x.templ = "other-templ"; }},
            {"precision", [](engine::Qwen4expSnapshotIdentity& x) { x.precision ^= 1ull; }},
            {"position", [](engine::Qwen4expSnapshotIdentity& x) { x.position = 128; }},
            {"checkpoint_id", [](engine::Qwen4expSnapshotIdentity& x) { x.checkpoint_id += 7; }},
        };
        std::uint64_t rejected = 0;
        for (const Mut& m : muts) {
            if (!ok) break;
            const std::string copy = snapDir + "/copy_" + m.what + ".q4snap";
            if (!writeFileBytes(copy, good)) {
                ok = false;
                why = std::string("写复制件失败: ") + m.what;
                break;
            }
            engine::Qwen4expSnapshotIdentity bad = ident;
            m.apply(bad);
            // 只读探针：身份不符 → false，但不删文件（prompt 反查枚举候选的安全前提）。
            engine::Qwen4expSnapshotLoadInfo pi;
            if (ev.probe_snapshot(copy, &bad, &pi) || !pi.identity_mismatch || !pathExists(copy)) {
                ok = false;
                why = std::string("probe 应以身份不符拒绝且不删文件: ") + m.what;
                break;
            }
            Qwen4expSession C;
            engine::Qwen4expSnapshotLoadInfo li;
            const engine::HybridStatus st = ev.load_snapshot(plan, copy, 512, C, &li, &bad);
            if (st.ok() || !li.corrupt || !li.identity_mismatch || !li.discarded ||
                pathExists(copy)) {
                ok = false;
                why = std::string("expected 身份不符应按损坏丢弃: ") + m.what + "（" + li.reason + "）";
            } else {
                ++rejected;
            }
            engine::release_qwen4exp_session(fx.pool, &C);
        }
        if (ok) {
            info += "；同名覆盖 3 变体 + expected 逐项不符 " + std::to_string(rejected) +
                    "/7 均身份拒绝（丢弃+从零重算）";
        }
    }
    // 好快照字节未受身份变体影响：恢复原文件后仍可按正常身份加载。
    // （变体 2 模拟「同名覆盖」把原路径内容替换掉并被拒绝删除；这里写回原字节验证
    //   正常身份路径仍可用，且不依赖任何变体残留。）
    if (ok) {
        if (!writeFileBytes(si.path, good)) {
            ok = false;
            why = "写回好快照失败";
        } else {
            Qwen4expSession B;
            engine::Qwen4expSnapshotLoadInfo li;
            const engine::HybridStatus st = ev.load_snapshot(plan, si.path, 512, B, &li, &ident);
            if (!st.ok() || !li.loaded || B.position != 64) {
                ok = false;
                why = "写回好快照后应仍可按正常身份加载";
            }
            engine::release_qwen4exp_session(fx.pool, &B);
        }
    }
    if (ok) {
        engine::Qwen4expEvictStats es;
        ev.stats(&es);
        info = "正常身份匹配通过（" + info + "）；snapshots_identity_rejected=" +
               ll(es.snapshots_identity_rejected);
    }
    ev.cleanup_snapshots();
    idx.clear();
    if (ok && (pathExists(snapDir) || fx.pool.stats().liveBytes != baseLive)) {
        ok = false;
        why = "清理后快照目录/池未回基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A9. refs=2 + L2 驱逐（找茬 N7）：共享检查点被两个会话引用 → L1 跳过；L2 驱非当前 →
//     页仍被两会话保活、逐位不变；pin/unpin 对已驱 id 安全 no-op。
// ---------------------------------------------------------------------------

void testRefs2L2(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_refs2_l2";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", "1");
    EnvGuard e3("QWEN4EXP_SNAPSHOT", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::uint64_t quota = 1ull << 30;
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expEvictor ev(fx.pool, idx);
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> T1 = makeTokens(64, 0x8100);
    const std::vector<std::int32_t> T2 = makeTokens(64, 0x8200);
    std::uint64_t c1 = 0, c2 = 0;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T1, 64, 0x11, &c1, why)) ok = false;
    if (ok && !registerThroughEvictor(ev, fx, plan, fpA, T2, 64, 0x22, &c2, why)) ok = false;
    CheckpointGold g1, g2;
    if (ok && (!captureCheckpoint(idx, c1, g1, why) || !captureCheckpoint(idx, c2, g2, why))) {
        ok = false;
    }
    // 两个会话从 C1 续起（C1 pins=2，页 refs=3：C1+S1a+S1b）；一个会话从 C2 续起（C2 pins=1）。
    Qwen4expSession S1a, S1b, S2;
    if (ok) {
        engine::Qwen4expEvictor::OpenResult r;
        engine::HybridStatus st =
            ev.open_session_with_prefix(fx.pool, plan, fpA, T1.data(), 64, 512, S1a, &r);
        if (!st.ok() || !r.pinned || r.pinned_checkpoint_id != c1 || S1a.position != 64) {
            ok = false;
            why = "S1a 应从 C1 续起并被 pin";
        }
        if (ok) {
            st = ev.open_session_with_prefix(fx.pool, plan, fpA, T1.data(), 64, 512, S1b, &r);
            if (!st.ok() || !r.pinned || r.pinned_checkpoint_id != c1 || S1b.position != 64) {
                ok = false;
                why = "S1b 应从 C1 续起并被 pin";
            }
        }
        if (ok) {
            st = ev.open_session_with_prefix(fx.pool, plan, fpA, T2.data(), 64, 512, S2, &r);
            if (!st.ok() || !r.pinned || r.pinned_checkpoint_id != c2 || S2.position != 64) {
                ok = false;
                why = "S2 应从 C2 续起并被 pin";
            }
        }
        if (ok) {
            ev.set_current_checkpoint(c2);
            if (ev.pin_count(c1) != 2 || ev.pin_count(c2) != 1) {
                ok = false;
                why = "pin 账本应 C1=2、C2=1";
            }
        }
    }
    std::vector<PageSnap> pages1a, pages1b, pages2;
    ActiveCapture cap1a, cap1b, cap2;
    int il0 = -1;
    for (int il = 0; il < plan.layer_count(); ++il) {
        if (plan.layer_kind(il) == Qwen4expLayerKind::Attn) {
            il0 = il;
            break;
        }
    }
    if (ok) {
        snapshotPages(S1a, pages1a);
        snapshotPages(S1b, pages1b);
        snapshotPages(S2, pages2);
        if (!captureActive(plan, S1a, cap1a, why) || !captureActive(plan, S1b, cap1b, why) ||
            !captureActive(plan, S2, cap2, why)) {
            ok = false;
        }
    }
    auto allIntact = [&](const char* phase) -> bool {
        std::string e;
        if (!pagesEqualSnap(S1a, pages1a, e) || !pagesEqualSnap(S1b, pages1b, e) ||
            !pagesEqualSnap(S2, pages2, e)) {
            why = std::string(phase) + "：活跃会话页被改动：" + e;
            return false;
        }
        if (!activeEqualsCapture(plan, S1a, cap1a, false, e) ||
            !activeEqualsCapture(plan, S1b, cap1b, false, e) ||
            !activeEqualsCapture(plan, S2, cap2, false, e)) {
            why = std::string(phase) + "：活跃会话状态被改动：" + e;
            return false;
        }
        if (!checkpointMatches(idx, c2, g2, e)) {
            why = std::string(phase) + "：当前会话检查点 C2 被改动：" + e;
            return false;
        }
        return true;
    };
    // 初始：C1 页 refs=3（C1 + S1a + S1b 共享同一页对象）。
    if (ok) {
        if (il0 < 0 || S1a.kv_pages[static_cast<std::size_t>(il0)].size() < 2) {
            ok = false;
            why = "S1a 页表异常";
        } else {
            const auto& pa = S1a.kv_pages[static_cast<std::size_t>(il0)][0];
            const auto& pb = S1b.kv_pages[static_cast<std::size_t>(il0)][0];
            if (pa.get() != pb.get() || pa.use_count() != 3) {
                ok = false;
                why = "初始 C1 页应被 C1+S1a+S1b 共享（refs=3，同一页对象）";
            }
        }
    }
    // L1（0.72×quota）：C1（pins=2）与 C2（pins=1，current）都是被引用 → 一个都不驱。
    if (ok) {
        const engine::Qwen4expPressureResult pr = ev.apply_pressure(773094113ull, quota);
        if (!pr.evaluated || pr.level_before != 1 || pr.level != 1 || pr.level1_evicted != 0 ||
            pr.level2_evicted != 0) {
            ok = false;
            why = "L1 应跳过被引用检查点（refs=2 的 C1 与 current C2）：level1_evicted 应为 0";
        } else if (!cpExists(idx, c1) || !cpExists(idx, c2) ||
                   !checkpointMatches(idx, c1, g1, why) || !checkpointMatches(idx, c2, g2, why) ||
                   !allIntact("L1 后")) {
            ok = false;
        } else if (ev.pin_count(c1) != 2 || ev.pin_count(c2) != 1) {
            ok = false;
            why = "L1 后 pin 账本应不变（C1=2、C2=1）";
        }
    }
    // L2（0.92×quota）：无引用可驱 → L2 驱非当前活跃 C1（pins=2）→ 页仍由 S1a/S1b 保活。
    if (ok) {
        const std::uint64_t liveBefore = fx.pool.stats().liveBytes;
        const engine::Qwen4expPressureResult pr = ev.apply_pressure(987842406ull, quota);
        const std::uint64_t liveAfter = fx.pool.stats().liveBytes;
        if (!pr.evaluated || pr.level_before != 2 || pr.level != 2 || pr.level1_evicted != 0 ||
            pr.level2_evicted != 1 || pr.register_rejected || pr.snapshot_paused) {
            ok = false;
            why = "L2 应驱逐非当前活跃 C1（level1=0、level2=1、无 L3）";
        } else if (cpExists(idx, c1) || !cpExists(idx, c2)) {
            ok = false;
            why = "L2 后应只剩当前会话的 C2";
        } else if (!allIntact("L2 后")) {
            ok = false;
        } else {
            const auto& pa = S1a.kv_pages[static_cast<std::size_t>(il0)][0];
            const auto& pb = S1b.kv_pages[static_cast<std::size_t>(il0)][0];
            if (!pa || !pb || pa.get() != pb.get() || pa.use_count() != 2) {
                ok = false;
                why = "C1 被 L2 驱逐后页应仍被 S1a/S1b 共享保活（同一页对象、refs=2，未归还池）";
            } else if (liveAfter != liveBefore - kMainSnapshotBytes) {
                ok = false;
                why = "L2 后池应只释放 C1 快照（页未归还）：" + ll(liveBefore) + " → " +
                      ll(liveAfter);
            } else if (idx.lookup(fpA, T1.data(), 64).hit || !idx.lookup(fpA, T2.data(), 64).hit) {
                ok = false;
                why = "L2 后 C1 前缀不应再命中、C2 应仍命中";
            } else if (ev.pin_count(c1) != 0) {
                ok = false;
                why = "C1 被驱后 pin 账本条目应删除（pin_count=0）";
            }
        }
    }
    // 被驱检查点：pin/unpin 均为安全 no-op；不变量保持。
    if (ok) {
        ev.unpin_checkpoint(c1);
        ev.pin_checkpoint(c1);
        std::string w;
        if (ev.pin_count(c1) != 0 || !ev.check_invariants(&w)) {
            ok = false;
            why = "已驱 C1 的 pin/unpin 应安全 no-op 且不变量保持：" + w;
        }
    }
    if (ok) {
        engine::Qwen4expEvictStats es;
        ev.stats(&es);
        info = "refs=2：L1 跳过（C1 pins=2 保留）、L2 驱非当前 C1（evicted_active=" +
               ll(es.evicted_active) + "）→ S1a/S1b 共享页 refs=2 保活、页/状态/当前 C2 逐位不变";
    }
    ev.unpin_checkpoint(c1);
    ev.unpin_checkpoint(c2);
    ev.set_current_checkpoint(0);
    engine::release_qwen4exp_session(fx.pool, &S1a);
    engine::release_qwen4exp_session(fx.pool, &S1b);
    engine::release_qwen4exp_session(fx.pool, &S2);
    ev.evict_unreferenced();
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "清理后池未回基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// A10. 单 evictor 运行期断言（N4）+ 逐请求三态观测（J06 接口）
// ---------------------------------------------------------------------------

void testInvariantsObservation(Fx& fx, const Qwen4expPlan& plan) {
    const std::string name = "evict_offline_invariants_observation";
    EnvGuard p1("QWEN4EXP_PREFIX", "1");
    EnvGuard p2("QWEN4EXP_PAGED", "1");
    EnvGuard p3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e1("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e2("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e3("QWEN4EXP_SNAPSHOT", nullptr);
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expEvictor ev1(fx.pool, idx);
    std::string w;
    if (!ev1.check_invariants(&w)) {
        ok = false;
        why = "新 evictor 不变量应成立：" + w;
    }
    const auto fpA = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const auto fpB = makeFp("tenant-B", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
    const std::vector<std::int32_t> T1 = makeTokens(64, 0x9100);
    const std::vector<std::int32_t> T2 = makeTokens(64, 0x9200);
    const std::vector<std::int32_t> T3 = makeTokens(64, 0x9300);
    const std::vector<std::int32_t> T4 = makeTokens(64, 0x9400);
    std::uint64_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    if (ok && !registerThroughEvictor(ev1, fx, plan, fpA, T1, 64, 0x11, &c1, why)) ok = false;
    if (ok && !registerThroughEvictor(ev1, fx, plan, fpB, T2, 64, 0x22, &c2, why)) ok = false;
    if (ok && !ev1.check_invariants(&w)) {
        ok = false;
        why = "登记后不变量应成立：" + w;
    }
    auto openOne = [&](const engine::Qwen4expPrefixFingerprint& fp,
                       const std::vector<std::int32_t>& T,
                       engine::Qwen4expEvictor::OpenResult& r) -> bool {
        Qwen4expSession s;
        const engine::HybridStatus st =
            ev1.open_session_with_prefix(fx.pool, plan, fp, T.data(), 64, 512, s, &r);
        if (st.ok()) {
            if (r.pinned) ev1.unpin_checkpoint(r.pinned_checkpoint_id);
            engine::release_qwen4exp_session(fx.pool, &s);
        }
        return st.ok();
    };
    engine::Qwen4expEvictor::OpenResult r1, r2, r3, r4;
    // 1) 命中检查点续起
    if (ok && (!openOne(fpA, T1, r1) ||
               r1.outcome != engine::Qwen4expRequestOutcome::ResumedFromCheckpoint || !r1.pinned ||
               r1.pinned_checkpoint_id != c1 || r1.prefix.seeded_tokens != 64)) {
        ok = false;
        why = "三态①：命中检查点应判 ResumedFromCheckpoint 并 pin";
    }
    // 驱逐 C1（仅 C1；C2 在 domain B）
    if (ok) {
        engine::Qwen4expEvictSummary sum;
        if (!ev1.evict_checkpoint(c1, &sum) || sum.checkpoints_evicted != 1) {
            ok = false;
            why = "驱逐 C1 失败";
        }
    }
    // 2) 被驱后重算：同域同前缀未命中但前缀曾被驱逐
    if (ok && (!openOne(fpA, T1, r2) ||
               r2.outcome != engine::Qwen4expRequestOutcome::RecomputedAfterEviction || r2.pinned ||
               r2.prefix.lookup.hit)) {
        ok = false;
        why = "三态②：被驱前缀未命中应判 RecomputedAfterEviction";
    }
    // 3) 新算：从未见过的前缀
    if (ok && (!openOne(fpA, T3, r3) ||
               r3.outcome != engine::Qwen4expRequestOutcome::ComputedNew || r3.pinned)) {
        ok = false;
        why = "三态③：新前缀应判 ComputedNew";
    }
    // 4) 异域同前缀：被驱摘要按域隔离 → 仍是新算
    if (ok && (!openOne(fpB, T1, r4) ||
               r4.outcome != engine::Qwen4expRequestOutcome::ComputedNew)) {
        ok = false;
        why = "被驱前缀摘要应按域隔离（tenant-B 同前缀仍判 ComputedNew）";
    }
    if (ok) {
        engine::Qwen4expEvictStats es;
        ev1.stats(&es);
        if (es.requests_total != 4 || es.requests_resumed_checkpoint != 1 ||
            es.requests_recomputed_after_eviction != 1 || es.requests_computed_new != 2 ||
            es.requests_seeded_tokens_total != 64 || es.evicted_prefix_digests_tracked != 1) {
            ok = false;
            why = "三态计数不符: total=" + ll(es.requests_total) + " hit=" +
                  ll(es.requests_resumed_checkpoint) + " evicted=" +
                  ll(es.requests_recomputed_after_eviction) + " new=" +
                  ll(es.requests_computed_new) + " seeded=" +
                  ll(es.requests_seeded_tokens_total) + " tracked=" +
                  ll(es.evicted_prefix_digests_tracked);
        } else {
            info = "三态：total=4 hit=1 evicted_miss=1 new=2 seeded=64（被驱摘要账本 1 条，按域隔离）";
        }
    }
    // ---- N4：单 evictor 契约运行期断言 ----
    if (ok) {
        {
            engine::Qwen4expEvictor ev2(fx.pool, idx);
            engine::Qwen4expEvictStats es2;
            ev2.stats(&es2);
            std::string w2;
            if (!ev2.enabled()) {
                ok = false;
                why = "第二 evictor 仍读到 J03_EVICT=1";
            } else if (es2.single_evictor_violations != 1) {
                ok = false;
                why = "同索引第二 evictor 应记 single_evictor_violations=1";
            } else if (ev2.check_invariants(&w2) || w2.find("单 evictor") == std::string::npos) {
                ok = false;
                why = "第二 evictor check_invariants 应失败并给出单 evictor 原因";
            } else {
                const auto s0 = ev2.evict_unreferenced();
                ev2.pin_checkpoint(c2);
                ev2.set_current_checkpoint(c2);
                ev2.unpin_checkpoint(c2);
                engine::Qwen4expEvictStats es2b;
                ev2.stats(&es2b);
                if (s0.checkpoints_evicted != 0 || es2b.invariant_violations < 4 ||
                    ev2.pin_count(c2) != 0 || ev1.current_checkpoint() != 0) {
                    ok = false;
                    why = "第二 evictor 的修改操作应被不变量守卫拒绝（不变量计数/无副作用）";
                }
            }
            // 先构造者（ev1）不受影响
            if (ok) {
                if (!ev1.check_invariants(&w) || !cpExists(idx, c2)) {
                    ok = false;
                    why = "第二 evictor 存在期间 ev1 不变量/状态应不受影响：" + w;
                } else if (!registerThroughEvictor(ev1, fx, plan, fpA, T3, 64, 0x33, &c3, why)) {
                    ok = false;
                }
            }
        }
        // 第二 evictor 析构后：ev1 仍持有所有权，可继续登记。
        if (ok) {
            if (!ev1.check_invariants(&w) ||
                !registerThroughEvictor(ev1, fx, plan, fpA, T4, 64, 0x44, &c4, why)) {
                ok = false;
                why = "第二 evictor 析构后 ev1 应仍正常（不变量/登记）：" + w;
            }
        }
        if (ok) {
            engine::Qwen4expEvictStats es;
            ev1.stats(&es);
            if (es.single_evictor_violations != 0 || es.invariant_violations != 0) {
                ok = false;
                why = "ev1 自身不应有违规计数";
            } else {
                info += "；单 evictor 断言：第二 evictor 违规计数=1、修改操作被拒、ev1 不受影响";
            }
        }
    }
    ev1.evict_unreferenced();
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "清理后池未回基线";
    }
    report(name, ok, why, info);
}

// ---------------------------------------------------------------------------
// B. 真实主模型：好快照加载续起 == 从头算逐位；损坏快照重算 == 从头算逐位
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
    while (text.size() < 4000) text += "The quick brown fox jumps over the lazy dog. ";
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

// 两会话终态逐位：position / tokens_seen / KV+indexer 全部已分配页 / 活跃递归状态
// （各自 cur 指向的缓冲）。不要求 cur 选择子相同（续起 vs 从头算调用次数奇偶不同，
// 同 J02 §6 口径：语义状态 = cur 指向的活跃缓冲内容）。
bool compareSessions(const Qwen4expPlan& plan, const Qwen4expSession& a, const Qwen4expSession& b,
                     std::uint64_t* pageBytesOut, std::string& why) {
    if (a.position != b.position) {
        why = "position 不同: " + std::to_string(a.position) + " vs " + std::to_string(b.position);
        return false;
    }
    if (a.tokens_seen != b.tokens_seen) {
        why = "tokens_seen 不同";
        return false;
    }
    std::uint64_t pbytes = 0;
    auto cmpTables = [&](const std::vector<std::vector<Qwen4expPagePtr>>& ta,
                         const std::vector<std::vector<Qwen4expPagePtr>>& tb,
                         const char* what) -> bool {
        if (ta.size() != tb.size()) {
            why = std::string(what) + " 页表层数不同";
            return false;
        }
        for (std::size_t l = 0; l < ta.size(); ++l) {
            if (ta[l].size() != tb[l].size()) {
                why = std::string(what) + " 页表长度不同层=" + std::to_string(l);
                return false;
            }
            for (std::size_t p = 0; p < ta[l].size(); ++p) {
                const Qwen4expPagePtr& pa = ta[l][p];
                const Qwen4expPagePtr& pb = tb[l][p];
                if ((pa != nullptr) != (pb != nullptr)) {
                    why = std::string(what) + " 页存在性不同层=" + std::to_string(l) +
                          " 页=" + std::to_string(p);
                    return false;
                }
                if (!pa) continue;
                if (pa->bytes != pb->bytes ||
                    std::memcmp(pa->cpu, pb->cpu, static_cast<std::size_t>(pa->bytes)) != 0) {
                    why = std::string(what) + " 页内容不逐位一致层=" + std::to_string(l) +
                          " 页=" + std::to_string(p);
                    return false;
                }
                pbytes += pa->bytes;
            }
        }
        return true;
    };
    if (!cmpTables(a.kv_pages, b.kv_pages, "KV")) return false;
    if (!cmpTables(a.idx_pages, b.idx_pages, "indexer")) return false;
    std::vector<engine::Qwen4expStateLayerView> va, vb;
    if (!engine::qwen4exp_session_state_views(a, plan, &va).ok() ||
        !engine::qwen4exp_session_state_views(b, plan, &vb).ok() || va.size() != vb.size()) {
        why = "state_views 失败";
        return false;
    }
    for (std::size_t li = 0; li < va.size(); ++li) {
        const auto& x = va[li];
        const auto& y = vb[li];
        if (x.ssm_bytes != y.ssm_bytes || x.conv_bytes != y.conv_bytes ||
            x.ple_hist_bytes != y.ple_hist_bytes) {
            why = "状态字节数不同层=" + std::to_string(li);
            return false;
        }
        auto cmpActive = [&](void* pa, void* pb, std::uint64_t n, const char* what) -> bool {
            if (n == 0) return true;
            if (std::memcmp(pa, pb, static_cast<std::size_t>(n)) != 0) {
                why = std::string(what) + " 活跃缓冲不逐位一致层=" + std::to_string(li);
                return false;
            }
            return true;
        };
        if (x.ssm_bytes > 0 &&
            !cmpActive(x.ssm[a.ssm_state_cur[li] ? 1 : 0], y.ssm[b.ssm_state_cur[li] ? 1 : 0],
                       x.ssm_bytes, "SSM state"))
            return false;
        if (x.conv_bytes > 0 &&
            !cmpActive(x.conv[a.ssm_conv_cur[li] ? 1 : 0], y.conv[b.ssm_conv_cur[li] ? 1 : 0],
                       x.conv_bytes, "SSM conv"))
            return false;
        if (x.ple_hist_bytes > 0 &&
            !cmpActive(x.ple_hist[a.ple_hist_cur[li] ? 1 : 0],
                       y.ple_hist[b.ple_hist_cur[li] ? 1 : 0], x.ple_hist_bytes, "PLE hist"))
            return false;
    }
    if (pageBytesOut != nullptr) *pageBytesOut = pbytes;
    return true;
}

void testRealSnapshot(RealCtx& rc) {
    const std::string name = "real_snapshot_resume_and_corrupt_recompute";
    EnvGuard e1("QWEN4EXP_PREFIX", "1");
    EnvGuard e2("QWEN4EXP_PAGED", "1");
    EnvGuard e3("QWEN4EXP_PAGE_TOKENS", nullptr);
    EnvGuard e4("QWEN4EXP_J03_EVICT", "1");
    EnvGuard e5("QWEN4EXP_J03_PRESSURE", nullptr);
    EnvGuard e6("QWEN4EXP_SNAPSHOT", "1");
    EnvGuard e7("QWEN4EXP_SNAPSHOT_DOMAINS", "tenant-A");
    EnvGuard e8("QWEN4EXP_SNAPSHOT_DIR", nullptr);
    const auto& hp = rc.plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);
    const std::uint32_t maxCtx = 512;
    const std::uint32_t L = 64;
    const std::uint32_t S = 8;
    const std::uint32_t G = 4;
    bool ok = true;
    std::string why;
    std::string info;
    std::string timing;
    const std::vector<std::int32_t> ids = makePrompt(rc.tokenizer, 512);
    if (ids.size() < L + S + G) {
        report(name, false, "tokenizer 产出不足");
        return;
    }
    const std::vector<std::int32_t> prefix(ids.begin(), ids.begin() + L);
    const std::string snapDir = cleanDir(resolveRunDir() + "/tmp/real-snap");
    const std::uint64_t baseLive = rc.fx.pool.stats().liveBytes;
    auto nowMs = []() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    {
        TBufs tb(rc.fx.pool);
        std::string err;
        Buf logA, logR, logB, logC, lb1, lr1;
        if (!tb.allocFloats(static_cast<std::uint64_t>(L) * vocab, logA, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(L + S) * vocab, logR, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(S) * vocab, logB, err) ||
            !tb.allocFloats(static_cast<std::uint64_t>(L + S) * vocab, logC, err) ||
            !tb.allocFloats(1ull * vocab, lb1, err) || !tb.allocFloats(1ull * vocab, lr1, err)) {
            report(name, false, "alloc logits: " + err);
            return;
        }
        const auto fp = makeFp("tenant-A", "qwen4-35b-a3b-Q4_K_M", "chatml-default");
        engine::Qwen4expPrefixIndex idx(rc.fx.pool);
        engine::Qwen4expEvictor ev(rc.fx.pool, idx);
        engine::Qwen4expEvictConfig cfg;
        cfg.snapshot_dir = snapDir;
        ev.set_config(cfg);
        Qwen4expSession A, R, B, C;
        std::uint64_t cid = 0;
        engine::Qwen4expSnapshotInfo si;
        std::vector<PageSnap> snapA;
        ActiveCapture capA;
        std::vector<std::int32_t> genB, genR;
        std::uint64_t statePageBytes = 0;
        const std::uint64_t t0 = static_cast<std::uint64_t>(nowMs());

        // 1) A：从零推进前缀 L → 登记检查点 → 落盘快照。
        if (ok) {
            engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, A);
            if (!st.ok()) {
                ok = false;
                why = "open A: " + st.message;
            } else {
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                                     rc.weights, A, ids.data(), L, logA.id);
                if (!st.ok()) {
                    ok = false;
                    why = "A append prefix: " + st.message;
                }
            }
        }
        if (ok) {
            if (A.position != L || !A.paged || A.page_tokens != 32) {
                ok = false;
                why = "A 状态不符（position/paged/page_tokens）";
            } else {
                const engine::HybridStatus st = ev.register_checkpoint(rc.plan, A, fp, &cid);
                if (!st.ok() || cid == 0) {
                    ok = false;
                    why = "register_checkpoint: " + st.message;
                }
            }
        }
        if (ok) {
            snapshotPages(A, snapA);
            if (!captureActive(rc.plan, A, capA, why)) ok = false;
            const engine::HybridStatus st = ev.save_snapshot(cid, true, &si);
            if (!ok) {
            } else if (!st.ok() || si.outcome != engine::Qwen4expSnapshotOutcome::Written ||
                       !isRegularFile(si.path)) {
                ok = false;
                why = "save_snapshot 应 Written";
            }
        }
        const std::uint64_t t1 = static_cast<std::uint64_t>(nowMs());

        // 2) 从头算参考 R：一次 append L+S。
        if (ok) {
            engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, R);
            if (!st.ok()) {
                ok = false;
                why = "open R: " + st.message;
            } else {
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                                     rc.weights, R, ids.data(), L + S, logR.id);
                if (!st.ok()) {
                    ok = false;
                    why = "R append full: " + st.message;
                }
            }
        }
        const std::uint64_t t2 = static_cast<std::uint64_t>(nowMs());

        // 3) 好快照加载 → B 续起：位置/tokens_seen/页/活跃态 == A 的 L 点金标。
        //    B1：带 expected 身份（活检查点 → snapshot_identity）加载；身份不符按损坏丢弃。
        engine::Qwen4expSnapshotLoadInfo li;
        engine::Qwen4expSnapshotIdentity ident;
        if (ok) {
            if (!ev.snapshot_identity(cid, &ident) || ident.checkpoint_id != cid ||
                ident.domain != fp.domain || ident.position != L ||
                ident.tokens_digest != si.tokens_digest) {
                ok = false;
                why = "snapshot_identity 与落盘信息不符";
            }
        }
        if (ok) {
            const engine::HybridStatus st =
                ev.load_snapshot(rc.plan, si.path, maxCtx, B, &li, &ident);
            if (!st.ok() || !li.loaded || li.corrupt || li.checkpoint_id != cid ||
                li.tokens_digest != si.tokens_digest) {
                ok = false;
                why = "好快照加载失败: " + li.reason;
            } else if (B.position != L || B.tokens_seen != prefix) {
                ok = false;
                why = "加载后位置/tokens_seen 不符";
            } else if (!pagesEqualSnap(B, snapA, why)) {
                ok = false;
            } else if (!activeEqualsCapture(rc.plan, B, capA, true, why)) {
                ok = false;
            }
        }
        // B 补后缀 S：与 R 的 logits 行 [L, L+S) 逐位比。
        if (ok) {
            engine::HybridStatus st = engine::append_qwen4exp_session(
                rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, B, ids.data() + L, S,
                logB.id);
            if (!st.ok()) {
                ok = false;
                why = "B append suffix: " + st.message;
            } else if (B.position != L + S || R.position != L + S) {
                ok = false;
                why = "suffix 后 position 应 = L+S";
            } else {
                const std::size_t nElem = static_cast<std::size_t>(S) * vocab;
                const float* got = static_cast<const float*>(logB.ptr);
                const float* want =
                    static_cast<const float*>(logR.ptr) + static_cast<std::size_t>(L) * vocab;
                if (std::memcmp(got, want, nElem * sizeof(float)) != 0) {
                    std::size_t first = 0;
                    for (; first < nElem; ++first) {
                        if (std::memcmp(&got[first], &want[first], sizeof(float)) != 0) break;
                    }
                    ok = false;
                    why = "快照续起后 suffix logits 与从头算不逐位一致 first_idx=" +
                          std::to_string(first);
                }
            }
        }
        // 贪心续生成 G 步：B 与 R 每步 logits 逐位、argmax 相同。
        if (ok) {
            const float* lastB = static_cast<const float*>(logB.ptr) +
                                 static_cast<std::size_t>(S - 1) * vocab;
            const float* lastR = static_cast<const float*>(logR.ptr) +
                                 static_cast<std::size_t>(L + S - 1) * vocab;
            for (std::uint32_t g = 0; g < G && ok; ++g) {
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
                    rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights, B, &one, 1, lb1.id);
                if (!st.ok()) {
                    ok = false;
                    why = "B gen append: " + st.message;
                    break;
                }
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                                     rc.weights, R, &one, 1, lr1.id);
                if (!st.ok()) {
                    ok = false;
                    why = "R gen append: " + st.message;
                    break;
                }
            }
        }
        const std::uint64_t t3 = static_cast<std::uint64_t>(nowMs());
        // 终态逐位（B vs R）。
        if (ok) {
            if (!compareSessions(rc.plan, B, R, &statePageBytes, why)) {
                ok = false;
                why = "快照续起终态与从头算不逐位一致：" + why;
            }
        }

        // 4) 损坏快照重算：把好快照复制一份并写坏 payload → 加载失败丢弃 → 从零全量重算 == R。
        if (ok) {
            std::vector<std::uint8_t> good;
            if (!readFileBytes(si.path, good) || good.size() < 64) {
                ok = false;
                why = "读回好快照失败";
            } else {
                std::vector<std::uint8_t> bad = good;
                bad[good.size() - 16 - 4096] ^= 0x5A;  // payload 位翻转（双哈希必失败）
                const std::string badPath = snapDir + "/corrupt_real.q4snap";
                if (!writeFileBytes(badPath, bad)) {
                    ok = false;
                    why = "写坏快照失败";
                } else {
                    engine::Qwen4expSnapshotLoadInfo cli;
                    const engine::HybridStatus st =
                        ev.load_snapshot(rc.plan, badPath, maxCtx, C, &cli, &ident);
                    if (st.ok() || !cli.corrupt || !cli.discarded || cli.loaded ||
                        pathExists(badPath) || C.position != 0 || C.max_ctx != 0) {
                        ok = false;
                        why = "坏快照应校验失败、丢弃文件且不泄漏会话（" + cli.reason + "）";
                    }
                }
            }
        }
        // 调用方按未命中从零全量 prefill 重算：C 从零 append L+S → logits 与 R 逐位。
        const std::uint64_t t4 = static_cast<std::uint64_t>(nowMs());
        if (ok) {
            engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, C);
            if (!st.ok()) {
                ok = false;
                why = "open C: " + st.message;
            } else {
                st = engine::append_qwen4exp_session(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                                     rc.weights, C, ids.data(), L + S, logC.id);
                if (!st.ok()) {
                    ok = false;
                    why = "C append full: " + st.message;
                } else if (C.position != L + S) {
                    ok = false;
                    why = "C position 应 = L+S";
                } else {
                    // C 从零重算 L+S 步的全部 logits 行与从头算 R 的 [0, L+S) 行逐位比
                    // （R 之后又贪心 G 步推进到 L+S+G，故终态不比；logits 全行逐位即
                    // 「损坏快照重算 == 从头算」的直接证据）。
                    const std::size_t nElem = static_cast<std::size_t>(L + S) * vocab;
                    if (std::memcmp(logC.ptr, logR.ptr, nElem * sizeof(float)) != 0) {
                        ok = false;
                        why = "坏快照后从零重算 logits 与从头算不逐位一致";
                    }
                }
            }
        }
        const std::uint64_t t5 = static_cast<std::uint64_t>(nowMs());

        if (ok) {
            engine::Qwen4expEvictStats es;
            ev.stats(&es);
            timing = "观测耗时（仅记录非结论）：A 前缀+快照 " + std::to_string(t1 - t0) +
                     " ms；R 从头算 " + std::to_string(t2 - t1) + " ms；B 续起+后缀+生成 " +
                     std::to_string(t3 - t2) + " ms；坏快照丢弃 " + std::to_string(t4 - t3) +
                     " ms；C 从零重算 " + std::to_string(t5 - t4) + " ms";
            info = "好快照续起 == 从头算逐位（suffix " + std::to_string(S) + " 行 logits + 贪心 " +
                   std::to_string(G) + " 步生成序列 " + fmtTokSeq(genB) + " + 终态页 " +
                   ll(statePageBytes) + " B 活跃态）；坏快照丢弃（snapshots_corrupt=" +
                   ll(es.snapshots_corrupt) + "）后从零重算 " + std::to_string(L + S) +
                   " 行 logits == 从头算逐位";
            std::printf("[qwen4exp_evict_selftest]   %s: %s\n", name.c_str(), timing.c_str());
        }
        engine::release_qwen4exp_session(rc.fx.pool, &A);
        engine::release_qwen4exp_session(rc.fx.pool, &R);
        engine::release_qwen4exp_session(rc.fx.pool, &B);
        engine::release_qwen4exp_session(rc.fx.pool, &C);
        ev.evict_unreferenced();
        idx.clear();
    }
    if (ok && (pathExists(snapDir) || rc.fx.pool.stats().liveBytes != baseLive)) {
        ok = false;
        why = "清理后快照目录/池未回基线";
    }
    report(name, ok, why, info);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argv;
    if (argc > 1) {
        std::fprintf(stderr, "usage: qwen4exp_evict_selftest\n");
        return a04::kExitInvalidUsage;
    }
    const char* kOfflineNames[] = {"evict_env_contract",
                                   "evict_offline_unreferenced_reclaim",
                                   "evict_offline_pressure_levels",
                                   "evict_offline_pressure_overhead",
                                   "evict_offline_orphan_shrink",
                                   "evict_offline_snapshot_privacy",
                                   "evict_offline_snapshot_roundtrip",
                                   "evict_offline_snapshot_identity",
                                   "evict_offline_refs2_l2",
                                   "evict_offline_invariants_observation"};
    const char* kRealNames[] = {"real_snapshot_resume_and_corrupt_recompute"};
    const std::string specPath = resolveSpecPath();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        for (const char* n : kOfflineNames) skip(n, "spec.json 不存在: " + specPath);
        for (const char* n : kRealNames) skip(n, "spec.json 不存在: " + specPath);
        std::printf("[qwen4exp_evict_selftest] ran=%d failures=%d skipped=%d\n", g_ran,
                    g_failures, g_skipped);
        return g_ran == 0 ? a04::kExitNoTestsRun
                          : (g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk);
    }
    Fx fx;
    if (!fx.device.available()) {
        for (const char* n : kOfflineNames) skip(n, "设备不可用");
        for (const char* n : kRealNames) skip(n, "设备不可用");
        std::printf("[qwen4exp_evict_selftest] ran=%d failures=%d skipped=%d\n", g_ran,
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
            testUnreferencedReclaim(fx, plan);
            testPressureLevels(fx, plan);
            testPressureOverhead(fx, plan);
            testOrphanShrink(fx, plan);
            testSnapshotPrivacy(fx, plan);
            testSnapshotRoundtrip(fx, plan);
            testSnapshotIdentity(fx, plan);
            testRefs2L2(fx, plan);
            testInvariantsObservation(fx, plan);
        }
    }
    if (std::getenv("J03_SKIP_REAL") != nullptr) {
        for (const char* n : kRealNames) skip(n, "J03_SKIP_REAL 已设置");
    } else {
        RealCtx rc;
        std::string why;
        if (!loadReal(rc, why)) {
            for (const char* n : kRealNames) skip(n, why);
        } else {
            testRealSnapshot(rc);
            engine::release_qwen4exp_weights(rc.fx.pool, &rc.weights);
        }
    }
    std::printf("[qwen4exp_evict_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures,
                g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk;
}
