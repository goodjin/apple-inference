// engine/qwen4exp_prefix.cpp —— J02 prefix 实现（前缀目录 + 混合状态检查点）。
//
// 设计依据：docs/engine/design/J-engine.md v2 §3（§3.1 key/守卫、§3.2 块 trie、
// §3.3 混合检查点、§3.4 异租户/变模板/哈希冲突、§3.5 验收口径）。
//
// 实现要点：
//   - 块 trie：节点 = 64 token 块原文 + children（map<块哈希链值, 冲突桶>），桶内是
//     兄弟节点列表（同哈希不同 token 原文时并存）；查找时桶内逐 token memcmp 精确
//     比对，找不到精确匹配 = 哈希冲突（不进入子树，不回退误命中）。
//   - 检查点页共享：检查点直接持有会话页表项 shared_ptr 拷贝（kv_pages / idx_pages），
//     refs+1、零拷贝；会话后续写入经 J01 writablePage COW，只读共享页不变。
//   - 检查点快照：一块 BufferPool 缓冲，布局 = [SSM state 各层活跃态（层序）]
//     [SSM conv 各层活跃态][PLE hist 各层活跃态]（与 I01 branch(Ssm+Conv) 同源同内容）。
//   - 续起：页表共享 + 快照写回会话两块 ping-pong 缓冲（不变式同 I01 discard：两块
//     都等于快照、cur=检查点 cur）+ position/tokens_seen 截断点。
#include "qwen4exp_prefix.hpp"
#include "force_baseline.hpp"

#include <cstdlib>
#include <functional>
#include <cstring>
#include <map>
#include <tuple>
#include <utility>

namespace engine {
namespace {

HybridStatus okStatus(std::string_view task) {
    HybridStatus s;
    s.code = HybridCode::Ok;
    s.task = std::string(task);
    return s;
}

HybridStatus invalidArg(const std::string& object, std::string message, std::string_view task) {
    HybridStatus s;
    s.code = HybridCode::InvalidArgument;
    s.stage = "prefix";
    s.object = object;
    s.task = std::string(task);
    s.message = std::move(message);
    return s;
}

HybridStatus capacity(const std::string& object, std::string message, std::string_view task) {
    HybridStatus s;
    s.code = HybridCode::CapacityExceeded;
    s.stage = "prefix";
    s.object = object;
    s.task = std::string(task);
    s.message = std::move(message);
    return s;
}

HybridStatus runtimeError(const rt::Status& rs, const std::string& object, std::string_view task,
                          const char* message) {
    HybridStatus s;
    s.code = HybridCode::RuntimeError;
    s.stage = "prefix";
    s.object = object;
    s.task = std::string(task);
    s.message = std::string(message) + "（runtime code=" +
                std::to_string(static_cast<int>(rs.code)) + "）";
    s.runtime = rs;
    return s;
}

// 解析开关 QWEN4EXP_PREFIX（默认 0=关；非法值 → InvalidArgument）。
HybridStatus parsePrefixEnv(bool* outEnabled, std::string_view task) {
    bool on = false;
    if (const char* env = rt::forceBaselineEnabled() ? nullptr : std::getenv("QWEN4EXP_PREFIX")) {
        if (env[0] == '\0' || std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
            std::strcmp(env, "off") == 0) {
            on = false;
        } else if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
                   std::strcmp(env, "on") == 0) {
            on = true;
        } else {
            return invalidArg("QWEN4EXP_PREFIX", "QWEN4EXP_PREFIX 非法值（应为 0 或 1）", task);
        }
    }
    *outEnabled = on;
    return okStatus(task);
}

// N1：指纹字段调用方契约的模块侧最小校验——domain/model/templ 非空、无 NUL、
// 各 ≤ kQwen4expPrefixFingerprintMaxBytes。lookup 不调用（不存在即 miss）。
HybridStatus validateFingerprint(const Qwen4expPrefixFingerprint& fp, std::string_view task) {
    auto check = [&](const std::string& v, const char* name) -> HybridStatus {
        if (v.empty()) return invalidArg(name, std::string(name) + " 不能为空", task);
        if (v.size() > kQwen4expPrefixFingerprintMaxBytes) {
            return invalidArg(name,
                              std::string(name) + " 超过长度上限 " +
                                  std::to_string(kQwen4expPrefixFingerprintMaxBytes) + " 字节",
                              task);
        }
        if (v.find('\0') != std::string::npos) {
            return invalidArg(name, std::string(name) + " 不能含 NUL 字节", task);
        }
        return okStatus(task);
    };
    HybridStatus st = check(fp.domain, "domain");
    if (!st.ok()) return st;
    st = check(fp.model, "model");
    if (!st.ok()) return st;
    return check(fp.templ, "templ");
}

}  // namespace

std::uint64_t qwen4exp_prefix_default_hash(std::uint64_t prev, const std::int32_t* tokens,
                                           std::uint32_t count, void* ctx) {
    (void)ctx;
    // FNV-1a 64（链入 prev 块哈希；token 按 4 字节小端逐字节混入）+ murmur3 fmix64 终结。
    std::uint64_t h = 1469598103934665603ull ^ prev;
    h ^= 0x9e3779b97f4a7c15ull;
    h *= 1099511628211ull;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t u = static_cast<std::uint32_t>(tokens[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<std::uint64_t>((u >> (8 * b)) & 0xFFu);
            h *= 1099511628211ull;
        }
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------

struct Qwen4expPrefixIndex::Impl {
    struct Node {
        std::uint64_t hash = 0;            // 从根到本块的块哈希链值（进入本节点的边键）
        std::vector<std::int32_t> tokens;  // 本块 64 token 原文（逐 token 精确比对用）
        // 子节点：块哈希 → 冲突桶（同哈希不同 token 原文的兄弟节点）。
        std::map<std::uint64_t, std::vector<std::unique_ptr<Node>>> children;
        std::uint64_t checkpoint_id = 0;   // 挂在本节点的检查点 id（0 = 无）
    };
    struct Root {
        Node root;
    };
    struct FingerprintKey {
        std::string model;
        std::string templ;
        std::uint64_t precision = 0;
        bool operator<(const FingerprintKey& o) const {
            return std::tie(model, templ, precision) < std::tie(o.model, o.templ, o.precision);
        }
    };
    struct Checkpoint {
        std::uint64_t id = 0;
        std::uint32_t position = 0;
        std::uint32_t max_ctx = 0;
        std::uint32_t page_tokens = 0;
        std::size_t n_layer = 0;
        std::string domain;
        // J03：快照序列化需要完整指纹（J02 只按域计数；model/templ/precision 纯追加存一份）。
        std::string model;
        std::string templ;
        std::uint64_t precision = 0;
        Node* node = nullptr;               // 挂载节点（存活期由域树保证）
        std::vector<std::int32_t> tokens;   // tokens_seen[0, position)
        // L 段页引用共享（只读；refs +1，不拷贝页内容）
        std::vector<std::vector<Qwen4expPagePtr>> kv_pages;
        std::vector<std::vector<Qwen4expPagePtr>> idx_pages;
        // SSM/conv/PLE 活跃态快照（一块缓冲）
        rt::BufferId snap_id = 0;
        void* snap_ptr = nullptr;
        std::uint64_t snap_bytes = 0;       // 池实际分配字节（对齐后）
        std::uint64_t ssm_bytes = 0;        // 快照布局分段字节：SSM state 各层
        std::uint64_t conv_bytes = 0;       // SSM conv 各层
        std::uint64_t hist_bytes = 0;       // PLE hist 各层
        std::vector<std::uint8_t> ssm_state_cur;
        std::vector<std::uint8_t> ssm_conv_cur;
        std::vector<std::uint8_t> ple_hist_cur;
    };
    struct Domain {
        std::map<FingerprintKey, std::unique_ptr<Root>> trees;
        std::uint32_t checkpoint_count = 0;
    };

    rt::BufferPool* pool = nullptr;
    Qwen4expPrefixLimits limits;
    Qwen4expPrefixHashFn hash_fn = &qwen4exp_prefix_default_hash;
    void* hash_ctx = nullptr;
    Qwen4expPrefixHooks hooks;   // J03 生命周期观察者（默认全 nullptr = 零变化）
    std::map<std::string, Domain> domains;
    std::map<std::uint64_t, std::unique_ptr<Checkpoint>> checkpoints;
    std::uint64_t next_id = 0;
    std::uint64_t nodes = 0;
    Qwen4expPrefixStats counters;

    void releaseCheckpoint(Checkpoint& cp) {
        // 先还页引用（shared_ptr 析构 → refs-1、归零由 ~Qwen4expPage 归还池），
        // 再释放快照缓冲。
        cp.kv_pages.clear();
        cp.idx_pages.clear();
        if (cp.snap_id != 0 && pool != nullptr) {
            pool->release(cp.snap_id, "j02.prefix");
        }
        cp.snap_id = 0;
        cp.snap_ptr = nullptr;
        cp.snap_bytes = 0;
    }

    void releaseAllCheckpoints() {
        for (auto& kv : checkpoints) {
            Checkpoint& cp = *kv.second;
            if (cp.node != nullptr) cp.node->checkpoint_id = 0;
            releaseCheckpoint(cp);
        }
        checkpoints.clear();
    }

    // 沿给定 token 序列 [0, len)（len 为 64 的倍数）找到/建立块路径，返回末端节点。
    Node* ensurePath(Root& root, const std::int32_t* tokens, std::uint32_t len) {
        Node* cur = &root.root;
        std::uint64_t prev = 0;
        for (std::uint32_t pos = 0; pos + kQwen4expPrefixBlockTokens <= len;
             pos += kQwen4expPrefixBlockTokens) {
            const std::uint64_t h =
                hash_fn(prev, tokens + pos, kQwen4expPrefixBlockTokens, hash_ctx);
            auto it = cur->children.find(h);
            Node* match = nullptr;
            if (it != cur->children.end()) {
                for (auto& up : it->second) {
                    if (up->tokens.size() == kQwen4expPrefixBlockTokens &&
                        std::memcmp(up->tokens.data(), tokens + pos,
                                    kQwen4expPrefixBlockTokens * sizeof(std::int32_t)) == 0) {
                        match = up.get();
                        break;
                    }
                }
            }
            if (match == nullptr) {
                auto node = std::make_unique<Node>();
                node->hash = h;
                node->tokens.assign(tokens + pos, tokens + pos + kQwen4expPrefixBlockTokens);
                match = node.get();
                cur->children[h].push_back(std::move(node));
                ++nodes;
            }
            cur = match;
            prev = h;
        }
        return cur;
    }

    // 非修改探测：沿 token 序列 [0, len) 走已存在的块路径（哈希 + 逐 token 精确比对），
    // 路径不存在返回 nullptr。供 register 在任何结构创建之前判定「替换 or 新建」与配额。
    const Node* findPath(const Root& root, const std::int32_t* tokens, std::uint32_t len) const {
        const Node* cur = &root.root;
        std::uint64_t prev = 0;
        for (std::uint32_t pos = 0; pos + kQwen4expPrefixBlockTokens <= len;
             pos += kQwen4expPrefixBlockTokens) {
            const std::uint64_t h =
                hash_fn(prev, tokens + pos, kQwen4expPrefixBlockTokens, hash_ctx);
            auto it = cur->children.find(h);
            if (it == cur->children.end()) return nullptr;
            const Node* match = nullptr;
            for (const auto& up : it->second) {
                if (up->tokens.size() == kQwen4expPrefixBlockTokens &&
                    std::memcmp(up->tokens.data(), tokens + pos,
                                kQwen4expPrefixBlockTokens * sizeof(std::int32_t)) == 0) {
                    match = up.get();
                    break;
                }
            }
            if (match == nullptr) return nullptr;
            cur = match;
            prev = h;
        }
        return cur;
    }

    void accumulateStats(Qwen4expPrefixStats* out) const {
        *out = counters;
        out->domains = static_cast<std::uint64_t>(domains.size());
        std::uint64_t trees = 0;
        for (const auto& d : domains) trees += static_cast<std::uint64_t>(d.second.trees.size());
        out->fingerprint_trees = trees;
        out->nodes = nodes;
        out->checkpoints = static_cast<std::uint64_t>(checkpoints.size());
        out->checkpoint_snapshot_bytes = 0;
        out->checkpoint_page_refs = 0;
        out->checkpoint_page_bytes = 0;
        for (const auto& kv : checkpoints) {
            const Checkpoint& cp = *kv.second;
            out->checkpoint_snapshot_bytes += cp.snap_bytes;
            for (const auto& tbl : cp.kv_pages) {
                for (const auto& pg : tbl) {
                    if (pg) {
                        ++out->checkpoint_page_refs;
                        out->checkpoint_page_bytes += pg->bytes;
                    }
                }
            }
            for (const auto& tbl : cp.idx_pages) {
                for (const auto& pg : tbl) {
                    if (pg) {
                        ++out->checkpoint_page_refs;
                        out->checkpoint_page_bytes += pg->bytes;
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Qwen4expPrefixIndex 公共接口
// ---------------------------------------------------------------------------

Qwen4expPrefixIndex::Qwen4expPrefixIndex(rt::BufferPool& pool)
    : impl_(std::make_unique<Impl>()) {
    impl_->pool = &pool;
}

Qwen4expPrefixIndex::~Qwen4expPrefixIndex() {
    if (impl_) impl_->releaseAllCheckpoints();
}

void Qwen4expPrefixIndex::set_limits(const Qwen4expPrefixLimits& limits) {
    impl_->limits = limits;
}

Qwen4expPrefixLimits Qwen4expPrefixIndex::limits() const { return impl_->limits; }

void Qwen4expPrefixIndex::set_hash_function(Qwen4expPrefixHashFn fn, void* ctx) {
    impl_->hash_fn = (fn != nullptr) ? fn : &qwen4exp_prefix_default_hash;
    impl_->hash_ctx = (fn != nullptr) ? ctx : nullptr;
}

HybridStatus Qwen4expPrefixIndex::register_checkpoint(const Qwen4expPlan& plan,
                                                      const Qwen4expSession& session,
                                                      const Qwen4expPrefixFingerprint& fp,
                                                      std::uint64_t* out_id,
                                                      std::string_view task) {
    if (out_id == nullptr) return invalidArg("out_id", "out_id 不能为空", task);
    *out_id = 0;
    bool enabled = false;
    {
        HybridStatus est = parsePrefixEnv(&enabled, task);
        if (!est.ok()) return est;
        if (!enabled) {
            return invalidArg("QWEN4EXP_PREFIX", "前缀功能未启用（QWEN4EXP_PREFIX=0）", task);
        }
    }
    {
        HybridStatus fst = validateFingerprint(fp, task);
        if (!fst.ok()) return fst;
    }
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    if (!session.paged) {
        return invalidArg("session", "前缀检查点要求分页会话（QWEN4EXP_PAGED=1）", task);
    }
    if (session.txn.mask != 0) {
        return invalidArg("txn", "会话有活动分支（先 accept/discard 再登记检查点）", task);
    }
    const std::uint32_t L = session.position;
    if (L == 0 || (L % kQwen4expPrefixBlockTokens) != 0 || L > session.max_ctx) {
        return invalidArg("position",
                          "检查点位置 L 必须是 64 的正整数倍且 ≤ max_ctx（当前 " +
                              std::to_string(L) + "）",
                          task);
    }
    if (session.tokens_seen.size() != L) {
        return invalidArg("session", "tokens_seen 与 position 不一致", task);
    }
    std::vector<Qwen4expStateLayerView> views;
    {
        HybridStatus vst = qwen4exp_session_state_views(session, plan, &views, task);
        if (!vst.ok()) return vst;
    }
    const std::size_t nl = views.size();
    if (session.paged && views.size() != static_cast<std::size_t>(plan.layer_count())) {
        return invalidArg("session", "状态视图层数与 plan 不匹配", task);
    }
    Impl& im = *impl_;
    const Impl::FingerprintKey key{fp.model, fp.templ, fp.precision};
    const std::int32_t* prefixTokens = session.tokens_seen.data();

    // B2：配额检查先于任何结构创建——先在**不改索引**的前提下探测目标节点是否已存在
    // （已存在且挂有检查点 = 替换，不占新配额），再检查全局/每域上限；超限直接
    // CapacityExceeded 返回，不建域、不建树、不建节点（无孤儿节点）。
    const Impl::Node* existing = nullptr;
    std::uint32_t domainCount = 0;
    {
        auto dit = im.domains.find(fp.domain);
        if (dit != im.domains.end()) {
            domainCount = dit->second.checkpoint_count;
            auto tit = dit->second.trees.find(key);
            if (tit != dit->second.trees.end()) {
                existing = im.findPath(*tit->second, prefixTokens, L);
            }
        }
    }
    const bool replacing = (existing != nullptr && existing->checkpoint_id != 0 &&
                            im.checkpoints.count(existing->checkpoint_id) != 0);
    if (!replacing) {
        if (im.checkpoints.size() >= im.limits.max_checkpoints_total) {
            return capacity("checkpoints",
                            "检查点总数已达上限 max_checkpoints_total=" +
                                std::to_string(im.limits.max_checkpoints_total) +
                                "（驱逐由 J03 接管；本次不登记、非错误）",
                            task);
        }
        if (domainCount >= im.limits.max_checkpoints_per_domain) {
            return capacity("checkpoints",
                            "域 " + fp.domain + " 检查点数已达上限 max_checkpoints_per_domain=" +
                                std::to_string(im.limits.max_checkpoints_per_domain) +
                                "（驱逐由 J03 接管；本次不登记、非错误）",
                            task);
        }
    }

    // 快照布局字节数：SSM state 各层 + SSM conv 各层 + PLE hist 各层。
    std::uint64_t ssmBytes = 0, convBytes = 0, histBytes = 0;
    for (const auto& v : views) ssmBytes += v.ssm_bytes;
    for (const auto& v : views) convBytes += v.conv_bytes;
    for (const auto& v : views) histBytes += v.ple_hist_bytes;
    const std::uint64_t totalBytes = ssmBytes + convBytes + histBytes;

    // 1) 先分配快照缓冲（失败不改索引/节点挂载）。
    rt::BufferId snapId = 0;
    void* snapPtr = nullptr;
    std::uint64_t snapBytes = 0;
    if (totalBytes > 0) {
        rt::BufferDesc desc;
        desc.bytes = totalBytes;
        desc.access = rt::Access::ReadWrite;
        rt::Bytes outBytes = 0;
        const rt::Status st = im.pool->allocate(desc, snapId, snapPtr, outBytes, task);
        if (st.code != rt::Status::Code::Ok) {
            return runtimeError(st, "prefix.snapshot", task, "检查点快照缓冲分配失败");
        }
        snapBytes = outBytes;
    }

    // 2) 拷贝活跃态快照（只读会话状态；布局与 I01 branch 同口径）。
    if (snapPtr != nullptr) {
        std::uint64_t off = 0;
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.ssm_bytes == 0) continue;
            const bool cur = li < session.ssm_state_cur.size() && session.ssm_state_cur[li] != 0;
            const void* src = v.ssm[cur ? 1 : 0];
            if (src != nullptr) {
                std::memcpy(static_cast<std::uint8_t*>(snapPtr) + off, src,
                            static_cast<std::size_t>(v.ssm_bytes));
            }
            off += v.ssm_bytes;
        }
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.conv_bytes == 0) continue;
            const bool cur = li < session.ssm_conv_cur.size() && session.ssm_conv_cur[li] != 0;
            const void* src = v.conv[cur ? 1 : 0];
            if (src != nullptr) {
                std::memcpy(static_cast<std::uint8_t*>(snapPtr) + off, src,
                            static_cast<std::size_t>(v.conv_bytes));
            }
            off += v.conv_bytes;
        }
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.ple_hist_bytes == 0) continue;
            const bool cur = li < session.ple_hist_cur.size() && session.ple_hist_cur[li] != 0;
            const void* src = v.ple_hist[cur ? 1 : 0];
            if (src != nullptr) {
                std::memcpy(static_cast<std::uint8_t*>(snapPtr) + off, src,
                            static_cast<std::size_t>(v.ple_hist_bytes));
            }
            off += v.ple_hist_bytes;
        }
    }

    // 3) 构造检查点对象（还差挂载节点指针；无失败点）。
    auto cp = std::make_unique<Impl::Checkpoint>();
    const std::uint64_t id = ++im.next_id;
    cp->id = id;
    cp->position = L;
    cp->max_ctx = session.max_ctx;
    cp->page_tokens = session.page_tokens;
    cp->n_layer = nl;
    cp->domain = fp.domain;
    cp->model = fp.model;
    cp->templ = fp.templ;
    cp->precision = fp.precision;
    cp->tokens = session.tokens_seen;
    cp->kv_pages = session.kv_pages;  // shared_ptr 拷贝：refs +1，不拷贝页内容
    cp->idx_pages = session.idx_pages;
    cp->snap_id = snapId;
    cp->snap_ptr = snapPtr;
    cp->snap_bytes = snapBytes;
    cp->ssm_bytes = ssmBytes;
    cp->conv_bytes = convBytes;
    cp->hist_bytes = histBytes;
    cp->ssm_state_cur = session.ssm_state_cur;
    cp->ssm_conv_cur = session.ssm_conv_cur;
    cp->ple_hist_cur = session.ple_hist_cur;

    // 4) 到这里已无拒收/分配失败点：才建立域/树/节点路径并挂接（替换或新增）。
    //    （若上面的配额或快照分配失败，均已提前返回——索引结构零变化。）
    Impl::Domain& dom = im.domains[fp.domain];
    auto& treePtr = dom.trees[key];
    if (!treePtr) treePtr = std::make_unique<Impl::Root>();
    Impl::Node* node = im.ensurePath(*treePtr, prefixTokens, L);
    cp->node = node;
    std::uint64_t replacedOldId = 0;
    if (replacing) {
        auto old = im.checkpoints.find(node->checkpoint_id);
        if (old != im.checkpoints.end()) {
            replacedOldId = old->first;
            node->checkpoint_id = 0;
            im.releaseCheckpoint(*old->second);
            im.checkpoints.erase(old);
            ++im.counters.replaced;
        }
    }
    if (!replacing) ++dom.checkpoint_count;
    node->checkpoint_id = id;
    im.checkpoints[id] = std::move(cp);
    ++im.counters.registrations;
    *out_id = id;
    // J03 生命周期观察者（挂接后才通知；替换场景先旧后新，期间不触发收缩）。
    if (replacedOldId != 0 && im.hooks.on_remove != nullptr) {
        im.hooks.on_remove(im.hooks.ctx, replacedOldId);
    }
    if (im.hooks.on_register != nullptr) {
        im.hooks.on_register(im.hooks.ctx, id, fp, L);
    }
    return okStatus(task);
}

Qwen4expPrefixLookup Qwen4expPrefixIndex::lookup(const Qwen4expPrefixFingerprint& fp,
                                                 const std::int32_t* prompt_ids,
                                                 std::uint32_t prompt_tokens) {
    Qwen4expPrefixLookup res;
    bool enabled = false;
    if (!parsePrefixEnv(&enabled, "j02.prefix").ok() || !enabled) {
        res.outcome = Qwen4expPrefixOutcome::Disabled;
        return res;
    }
    Impl& im = *impl_;
    ++im.counters.lookups;
    if (prompt_ids == nullptr || prompt_tokens == 0) {
        res.outcome = Qwen4expPrefixOutcome::NoMatch;
        return res;
    }
    auto dit = im.domains.find(fp.domain);
    if (dit == im.domains.end()) {
        res.outcome = Qwen4expPrefixOutcome::DomainMiss;
        ++im.counters.domain_misses;
        return res;
    }
    Impl::Domain& dom = dit->second;
    auto tit = dom.trees.find(Impl::FingerprintKey{fp.model, fp.templ, fp.precision});
    if (tit == dom.trees.end()) {
        res.outcome = Qwen4expPrefixOutcome::FingerprintMiss;
        ++im.counters.fingerprint_misses;
        return res;
    }
    Impl::Node* cur = &tit->second->root;
    std::uint64_t prev = 0;
    bool collision = false;
    for (std::uint32_t pos = 0; pos + kQwen4expPrefixBlockTokens <= prompt_tokens;
         pos += kQwen4expPrefixBlockTokens) {
        const std::uint64_t h =
            im.hash_fn(prev, prompt_ids + pos, kQwen4expPrefixBlockTokens, im.hash_ctx);
        ++res.blocks_hashed;
        auto it = cur->children.find(h);
        if (it == cur->children.end()) break;
        Impl::Node* match = nullptr;
        // 哈希只做粗筛：桶内逐 token 精确比对做最终裁决（防哈希冲突误命中）。
        for (auto& up : it->second) {
            if (up->tokens.size() == kQwen4expPrefixBlockTokens &&
                std::memcmp(up->tokens.data(), prompt_ids + pos,
                            kQwen4expPrefixBlockTokens * sizeof(std::int32_t)) == 0) {
                match = up.get();
                break;
            }
        }
        if (match == nullptr) {
            // 哈希命中但 token 不符 = 冲突：不进入该子树（不回退误用该桶里的任何节点）。
            collision = true;
            ++res.hash_collisions;
            ++im.counters.hash_collision_misses;
            break;
        }
        cur = match;
        prev = h;
        ++res.blocks_matched;
        if (cur->checkpoint_id != 0 && im.checkpoints.count(cur->checkpoint_id) != 0) {
            res.hit = true;
            res.outcome = Qwen4expPrefixOutcome::Hit;
            res.matched_tokens = pos + kQwen4expPrefixBlockTokens;
            res.checkpoint_id = cur->checkpoint_id;
        }
    }
    if (res.hit) {
        ++im.counters.hits;
    } else if (collision) {
        res.outcome = Qwen4expPrefixOutcome::HashCollision;
    } else if (res.blocks_matched > 0) {
        res.outcome = Qwen4expPrefixOutcome::NoCheckpoint;
    } else {
        res.outcome = Qwen4expPrefixOutcome::NoMatch;
    }
    return res;
}

HybridStatus Qwen4expPrefixIndex::remove_checkpoint(std::uint64_t checkpoint_id, bool* removed,
                                                    std::string_view task) {
    if (removed != nullptr) *removed = false;
    if (checkpoint_id == 0) return invalidArg("checkpoint_id", "checkpoint_id 不能为 0", task);
    Impl& im = *impl_;
    auto it = im.checkpoints.find(checkpoint_id);
    if (it == im.checkpoints.end()) return okStatus(task);
    Impl::Checkpoint& cp = *it->second;
    if (cp.node != nullptr && cp.node->checkpoint_id == checkpoint_id) cp.node->checkpoint_id = 0;
    auto dit = im.domains.find(cp.domain);
    if (dit != im.domains.end() && dit->second.checkpoint_count > 0) {
        --dit->second.checkpoint_count;
    }
    im.releaseCheckpoint(cp);
    im.checkpoints.erase(it);
    ++im.counters.removed;
    if (im.hooks.on_remove != nullptr) im.hooks.on_remove(im.hooks.ctx, checkpoint_id);
    if (removed != nullptr) *removed = true;
    return okStatus(task);
}

HybridStatus Qwen4expPrefixIndex::clear(std::string_view task) {
    Impl& im = *impl_;
    std::size_t n = im.checkpoints.size();
    im.releaseAllCheckpoints();
    im.domains.clear();
    im.nodes = 0;
    im.counters.removed += static_cast<std::uint64_t>(n);
    if (im.hooks.on_clear != nullptr) im.hooks.on_clear(im.hooks.ctx);
    return okStatus(task);
}

void Qwen4expPrefixIndex::stats(Qwen4expPrefixStats* out) const {
    if (out == nullptr) return;
    impl_->accumulateStats(out);
}

std::uint64_t Qwen4expPrefixIndex::checkpoint_count() const {
    return static_cast<std::uint64_t>(impl_->checkpoints.size());
}

std::uint64_t Qwen4expPrefixIndex::checkpoint_count(std::string_view domain) const {
    auto it = impl_->domains.find(std::string(domain));
    if (it == impl_->domains.end()) return 0;
    return it->second.checkpoint_count;
}

// ---------------------------------------------------------------------------
// J03 挂接点：生命周期观察者 / 孤儿节点收缩 / 检查点只读视图
// ---------------------------------------------------------------------------

void Qwen4expPrefixIndex::set_hooks(const Qwen4expPrefixHooks& hooks) {
    impl_->hooks = hooks;
}

HybridStatus Qwen4expPrefixIndex::shrink_orphans(Qwen4expPrefixShrinkStats* out,
                                                 std::string_view task) {
    Impl& im = *impl_;
    Qwen4expPrefixShrinkStats st;
    st.nodes_before = im.nodes;
    // 由深到浅：子树里没有任何检查点的块节点整棵回收；仍挂检查点的节点及其祖先保留。
    std::function<bool(Impl::Node*)> prune = [&](Impl::Node* n) -> bool {
        for (auto it = n->children.begin(); it != n->children.end();) {
            std::vector<std::unique_ptr<Impl::Node>>& bucket = it->second;
            for (auto bit = bucket.begin(); bit != bucket.end();) {
                if (prune(bit->get())) {
                    ++bit;
                } else {
                    bit = bucket.erase(bit);
                    if (im.nodes > 0) --im.nodes;
                    ++st.nodes_removed;
                }
            }
            if (bucket.empty()) {
                it = n->children.erase(it);
            } else {
                ++it;
            }
        }
        return n->checkpoint_id != 0 || !n->children.empty();
    };
    for (auto dit = im.domains.begin(); dit != im.domains.end();) {
        Impl::Domain& dom = dit->second;
        for (auto tit = dom.trees.begin(); tit != dom.trees.end();) {
            Impl::Root& root = *tit->second;
            prune(&root.root);
            if (root.root.children.empty()) {
                tit = dom.trees.erase(tit);
                ++st.trees_removed;
            } else {
                ++tit;
            }
        }
        if (dom.trees.empty() && dom.checkpoint_count == 0) {
            dit = im.domains.erase(dit);
            ++st.domains_removed;
        } else {
            ++dit;
        }
    }
    st.nodes_after = im.nodes;
    if (out != nullptr) *out = st;
    return okStatus(task);
}

bool Qwen4expPrefixIndex::checkpoint_view(std::uint64_t checkpoint_id,
                                          Qwen4expCheckpointView* out) const {
    if (out == nullptr) return false;
    const Impl& im = *impl_;
    auto it = im.checkpoints.find(checkpoint_id);
    if (it == im.checkpoints.end()) return false;
    const Impl::Checkpoint& cp = *it->second;
    Qwen4expCheckpointView v;
    v.id = cp.id;
    v.fp.domain = cp.domain;
    v.fp.model = cp.model;
    v.fp.templ = cp.templ;
    v.fp.precision = cp.precision;
    v.position = cp.position;
    v.max_ctx = cp.max_ctx;
    v.page_tokens = cp.page_tokens;
    v.n_layer = cp.n_layer;
    v.tokens = &cp.tokens;
    v.kv_pages = &cp.kv_pages;
    v.idx_pages = &cp.idx_pages;
    v.snap_ptr = cp.snap_ptr;
    v.snap_bytes = cp.snap_bytes;
    v.ssm_bytes = cp.ssm_bytes;
    v.conv_bytes = cp.conv_bytes;
    v.hist_bytes = cp.hist_bytes;
    v.ssm_state_cur = &cp.ssm_state_cur;
    v.ssm_conv_cur = &cp.ssm_conv_cur;
    v.ple_hist_cur = &cp.ple_hist_cur;
    v.page_refs = 0;
    v.page_bytes = 0;
    v.page_bytes_only_checkpoint = 0;
    auto scan = [&](const std::vector<std::vector<Qwen4expPagePtr>>& tables) {
        for (const auto& tbl : tables) {
            for (const auto& pg : tbl) {
                if (!pg) continue;
                ++v.page_refs;
                v.page_bytes += pg->bytes;
                // 仅本检查点持有（use_count==1）→ 驱逐即归零归还池。
                if (pg.use_count() == 1) v.page_bytes_only_checkpoint += pg->bytes;
            }
        }
    };
    scan(cp.kv_pages);
    scan(cp.idx_pages);
    *out = v;
    return true;
}

std::vector<std::uint64_t> Qwen4expPrefixIndex::checkpoint_ids() const {
    std::vector<std::uint64_t> ids;
    ids.reserve(impl_->checkpoints.size());
    for (const auto& kv : impl_->checkpoints) ids.push_back(kv.first);
    return ids;
}

// ---------------------------------------------------------------------------
// 续起：检查点 → 新会话
// ---------------------------------------------------------------------------

HybridStatus Qwen4expPrefixIndex::apply_checkpoint(const Qwen4expPlan& plan,
                                                   std::uint64_t checkpoint_id,
                                                   Qwen4expSession& session, std::string_view task) {
    Impl& im = *impl_;
    auto it = im.checkpoints.find(checkpoint_id);
    if (it == im.checkpoints.end()) {
        return invalidArg("checkpoint_id", "检查点不存在（可能已被移除）", task);
    }
    const Impl::Checkpoint& cp = *it->second;
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count() ||
        session.kv_pages.size() != cp.kv_pages.size() ||
        session.idx_pages.size() != cp.idx_pages.size()) {
        return invalidArg("session", "会话与检查点的 plan/层数不匹配", task);
    }
    if (!session.paged || session.page_tokens != cp.page_tokens || session.max_ctx != cp.max_ctx) {
        return invalidArg("session",
                          "会话与检查点的分页布局不一致（paged/page_tokens/max_ctx；"
                          "QWEN4EXP_PAGED / QWEN4EXP_PAGE_TOKENS 应在进程启动时设定）",
                          task);
    }
    if (session.position != 0 || !session.tokens_seen.empty() || session.txn.mask != 0) {
        return invalidArg("session", "续起要求新会话（position==0、tokens_seen 空、无活动分支）",
                          task);
    }
    std::vector<Qwen4expStateLayerView> views;
    {
        HybridStatus vst = qwen4exp_session_state_views(session, plan, &views, task);
        if (!vst.ok()) return vst;
    }
    if (views.size() != cp.n_layer) {
        return invalidArg("session", "会话状态视图层数与检查点不一致", task);
    }
    for (std::size_t li = 0; li < views.size(); ++li) {
        if (session.kv_pages[li].size() != cp.kv_pages[li].size() ||
            session.idx_pages[li].size() != cp.idx_pages[li].size()) {
            return invalidArg("session", "会话页表形状与检查点不一致", task);
        }
        // 层型一致：ATTN 层有 KV/indexer 页表，非 ATTN 层两张页表为空。
        const bool attn = plan.layer_kind(static_cast<int>(li)) == Qwen4expLayerKind::Attn;
        if (attn != !cp.kv_pages[li].empty() || attn != !cp.idx_pages[li].empty()) {
            return invalidArg("session", "plan 层型与检查点不一致", task);
        }
    }
    if (cp.tokens.size() != cp.position) {
        return invalidArg("checkpoint", "检查点 tokens 与 position 不一致（内部不变式）", task);
    }

    // ---- 提交阶段（无失败点）----
    // 1) KV/indexer 页：引用共享（refs +1；新会话 open 时分配的页 0 在此释放）。
    session.kv_pages = cp.kv_pages;
    session.idx_pages = cp.idx_pages;

    // 2) SSM/conv/PLE：快照写回两块 ping-pong 缓冲（不变式同 I01 discard：两块都等于
    //    快照，cur = 检查点 cur），再恢复 cur。
    if (cp.snap_ptr != nullptr) {
        std::uint64_t off = 0;
        for (std::size_t li = 0; li < views.size(); ++li) {
            const auto& v = views[li];
            if (v.ssm_bytes == 0) continue;
            const auto* src = static_cast<const std::uint8_t*>(cp.snap_ptr) + off;
            if (v.ssm[0] != nullptr) std::memcpy(v.ssm[0], src, static_cast<std::size_t>(v.ssm_bytes));
            if (v.ssm[1] != nullptr) std::memcpy(v.ssm[1], src, static_cast<std::size_t>(v.ssm_bytes));
            off += v.ssm_bytes;
        }
        for (std::size_t li = 0; li < views.size(); ++li) {
            const auto& v = views[li];
            if (v.conv_bytes == 0) continue;
            const auto* src = static_cast<const std::uint8_t*>(cp.snap_ptr) + off;
            if (v.conv[0] != nullptr) std::memcpy(v.conv[0], src, static_cast<std::size_t>(v.conv_bytes));
            if (v.conv[1] != nullptr) std::memcpy(v.conv[1], src, static_cast<std::size_t>(v.conv_bytes));
            off += v.conv_bytes;
        }
        for (std::size_t li = 0; li < views.size(); ++li) {
            const auto& v = views[li];
            if (v.ple_hist_bytes == 0) continue;
            const auto* src = static_cast<const std::uint8_t*>(cp.snap_ptr) + off;
            if (v.ple_hist[0] != nullptr) {
                std::memcpy(v.ple_hist[0], src, static_cast<std::size_t>(v.ple_hist_bytes));
            }
            if (v.ple_hist[1] != nullptr) {
                std::memcpy(v.ple_hist[1], src, static_cast<std::size_t>(v.ple_hist_bytes));
            }
            off += v.ple_hist_bytes;
        }
    }
    session.ssm_state_cur = cp.ssm_state_cur;
    session.ssm_conv_cur = cp.ssm_conv_cur;
    session.ple_hist_cur = cp.ple_hist_cur;

    // 3) position/tokens_seen 截断点 = L（检查点保存的前缀 token）。
    session.position = cp.position;
    session.tokens_seen = cp.tokens;
    if (im.hooks.on_resume != nullptr) im.hooks.on_resume(im.hooks.ctx, checkpoint_id);
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// 命中路径挂接：open + 检查点续起
// ---------------------------------------------------------------------------

HybridStatus qwen4exp_prefix_open_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                          Qwen4expPrefixIndex& index,
                                          const Qwen4expPrefixFingerprint& fp,
                                          const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                                          std::uint32_t max_ctx, Qwen4expSession& out,
                                          Qwen4expPrefixOpenResult* result,
                                          std::string_view task) {
    if (result != nullptr) *result = Qwen4expPrefixOpenResult{};
    bool enabled = false;
    {
        HybridStatus est = parsePrefixEnv(&enabled, task);
        if (!est.ok()) return est;
    }
    if (!enabled) {
        // 默认关：现路径零变化——等价于普通 open（不查索引、不续起）。
        return open_qwen4exp_session(pool, plan, max_ctx, out, task);
    }
    if (prompt_ids == nullptr || prompt_tokens == 0) {
        return invalidArg("prompt_ids", "prompt_ids 不能为空、prompt_tokens 必须 >= 1", task);
    }
    const Qwen4expPrefixLookup lk = index.lookup(fp, prompt_ids, prompt_tokens);
    if (result != nullptr) result->lookup = lk;
    if (!lk.hit) {
        // 守卫未命中（异域/变模板/哈希冲突/无检查点）：各自全量算（position=0）。
        return open_qwen4exp_session(pool, plan, max_ctx, out, task);
    }
    HybridStatus st = open_qwen4exp_session(pool, plan, max_ctx, out, task);
    if (!st.ok()) return st;
    if (!out.paged) {
        release_qwen4exp_session(pool, &out);
        return invalidArg("session", "前缀续起需要分页会话（设 QWEN4EXP_PAGED=1）", task);
    }
    st = index.apply_checkpoint(plan, lk.checkpoint_id, out, task);
    if (!st.ok()) {
        release_qwen4exp_session(pool, &out);
        return st;
    }
    ++index.impl_->counters.resumed_sessions;
    index.impl_->counters.saved_token_steps += lk.matched_tokens;
    if (result != nullptr) result->seeded_tokens = lk.matched_tokens;
    return okStatus(task);
}

}  // namespace engine
