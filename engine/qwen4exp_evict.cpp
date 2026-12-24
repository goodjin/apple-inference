// engine/qwen4exp_evict.cpp —— J03 eviction 实现（无引用回收 / 压力降级 / 可选本地快照）。
//
// 设计依据：docs/engine/design/J-engine.md v2 §4（§4.1 四级回收 + B4、§4.2 损坏快照
// 重算、§4.3 隐私红线、§4.4 与 J02 的交接）；任务卡 tasks/J.md J03。
//
// 实现要点：
//   - 账本：Qwen4expPrefixHooks 观察 register / remove / clear / resume，维护每个检查点
//     的 LRU 序号（seq，越大越新）、会话引用计数（pins）与域；构造时接管索引里已有
//     检查点。所有删除都经 index.remove_checkpoint（J02 负责释放快照缓冲 + 归还页引用）。
//   - 驱逐：无引用（pins==0 且非 current）按 seq 升序（最旧先）；每次驱逐后调
//     index.shrink_orphans() 收缩没有检查点挂靠的深层节点/空树/空域。
//   - 压力：阈值写死（ratio 0.70/0.85/0.95；检查点全局开销 4/8 个当量）。逐级升级：
//     L1 无引用驱逐 → L2 非当前活跃检查点驱逐（当前会话的保留）→ L3 拒收新 register
//     + 暂停新快照。active 会话页由 shared_ptr 引用计数保活，会话状态是私有拷贝——
//     任何级别都不改活跃会话的页内容/状态缓冲。
//   - 快照：文件 = magic + version + header_bytes + payload_len + body + hash1 + hash2；
//     body = 头字段 + 字符串（domain/model/templ）+ tokens + cur 向量 + 活跃态快照
//     blob + KV/indexer L 段页原始字节。双哈希（xxhash64 + FNV-1a 64）覆盖整个 body；
//     校验失败 → 删除文件 + 非 Ok（调用方从零重算）。默认关：不建目录、不写文件。
#include "qwen4exp_evict.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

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
    s.stage = "evict";
    s.object = object;
    s.task = std::string(task);
    s.message = std::move(message);
    return s;
}

HybridStatus capacity(const std::string& object, std::string message, std::string_view task) {
    HybridStatus s;
    s.code = HybridCode::CapacityExceeded;
    s.stage = "evict";
    s.object = object;
    s.task = std::string(task);
    s.message = std::move(message);
    return s;
}

HybridStatus ioError(const std::string& object, std::string message, std::string_view task) {
    HybridStatus s;
    s.code = HybridCode::IoError;
    s.stage = "evict";
    s.object = object;
    s.task = std::string(task);
    s.message = std::move(message);
    return s;
}

HybridStatus runtimeError(const rt::Status& rs, const std::string& object, std::string_view task,
                          const char* message) {
    HybridStatus s;
    s.code = HybridCode::RuntimeError;
    s.stage = "evict";
    s.object = object;
    s.task = std::string(task);
    s.message = std::string(message) + "（runtime code=" +
                std::to_string(static_cast<int>(rs.code)) + "）";
    s.runtime = rs;
    return s;
}

// 开关解析：1/true/on → true；其余（含未设/0/false/off/非法）→ false。
bool envSwitch(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0;
}

std::string trimCopy(const std::string& s) {
    std::size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}

std::vector<std::string> splitComma(const std::string& s) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= s.size()) {
        const std::size_t pos = s.find(',', start);
        const std::string item = trimCopy(s.substr(start, pos == std::string::npos ? std::string::npos : pos - start));
        if (!item.empty()) out.push_back(item);
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return out;
}

// ---- 双哈希（快照完整性）：xxhash64（XXH64，seed=0）+ FNV-1a 64 ----
std::uint64_t rotl64(std::uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

std::uint64_t xxhRound(std::uint64_t acc, std::uint64_t input) {
    const std::uint64_t p1 = 11400714785074694791ull;
    const std::uint64_t p2 = 14029467366897019727ull;
    acc += input * p2;
    acc = rotl64(acc, 31);
    acc *= p1;
    return acc;
}

std::uint64_t read64le(const std::uint8_t* p) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, 8);  // 小端主机（macOS arm64/x86_64）
    return v;
}

std::uint32_t read32le(const std::uint8_t* p) {
    std::uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

std::uint64_t xxhash64(const std::uint8_t* data, std::size_t len) {
    const std::uint64_t p1 = 11400714785074694791ull;
    const std::uint64_t p2 = 14029467366897019727ull;
    const std::uint64_t p3 = 1609587929392839161ull;
    const std::uint64_t p4 = 9650029242287828579ull;
    const std::uint64_t p5 = 2870177450012600261ull;
    const std::uint8_t* p = data;
    const std::uint8_t* const end = data + len;
    std::uint64_t h64;
    if (len >= 32) {
        const std::uint8_t* const limit = end - 32;
        std::uint64_t v1 = p1 + p2;
        std::uint64_t v2 = p2;
        std::uint64_t v3 = 0;
        std::uint64_t v4 = 0 - p1;
        do {
            v1 = xxhRound(v1, read64le(p));
            p += 8;
            v2 = xxhRound(v2, read64le(p));
            p += 8;
            v3 = xxhRound(v3, read64le(p));
            p += 8;
            v4 = xxhRound(v4, read64le(p));
            p += 8;
        } while (p <= limit);
        h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        auto mergeRound = [&](std::uint64_t val) {
            val = xxhRound(0, val);
            h64 ^= val;
            h64 = h64 * p1 + p4;
        };
        mergeRound(v1);
        mergeRound(v2);
        mergeRound(v3);
        mergeRound(v4);
    } else {
        h64 = p5;
    }
    h64 += static_cast<std::uint64_t>(len);
    while (p + 8 <= end) {
        const std::uint64_t k1 = xxhRound(0, read64le(p));
        h64 ^= k1;
        h64 = rotl64(h64, 27) * p1 + p4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= static_cast<std::uint64_t>(read32le(p)) * p1;
        h64 = rotl64(h64, 23) * p2 + p3;
        p += 4;
    }
    while (p < end) {
        h64 ^= static_cast<std::uint64_t>(*p) * p5;
        h64 = rotl64(h64, 11) * p1;
        ++p;
    }
    h64 ^= h64 >> 33;
    h64 *= p2;
    h64 ^= h64 >> 29;
    h64 *= p3;
    h64 ^= h64 >> 32;
    return h64;
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t len) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h;
}

// ---- 小端序列化辅助 ----
void putU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void putU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void putBytes(std::vector<std::uint8_t>& out, const void* p, std::size_t n) {
    if (n == 0) return;
    const std::uint8_t* b = static_cast<const std::uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}

void putString(std::vector<std::uint8_t>& out, const std::string& s) { putBytes(out, s.data(), s.size()); }

bool writeAllFd(int fd, const std::uint8_t* data, std::size_t len) {
    std::size_t off = 0;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n <= 0) return false;
        off += static_cast<std::size_t>(n);
    }
    return true;
}

bool readWholeFile(const std::string& path, std::vector<std::uint8_t>& out) {
    out.clear();
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    std::uint8_t buf[1 << 16];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        out.insert(out.end(), buf, buf + n);
    }
    ::close(fd);
    return true;
}

// 快照 body 头固定字节数：4×u32 + 7×u64 + 4×u32。
constexpr std::size_t kSnapshotBodyHeaderBytes = 16 + 56 + 16;
constexpr std::uint32_t kSnapshotVersion = 1;
const char kSnapshotMagic[8] = {'Q', '4', 'S', 'N', 'A', 'P', '0', '1'};

}  // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------

struct Qwen4expEvictor::Impl {
    struct Entry {
        std::uint64_t id = 0;
        std::uint64_t seq = 0;  // LRU 序号（越大越新）
        std::uint32_t pins = 0; // 活跃会话引用计数
        std::string domain;
        std::uint32_t position = 0;
        std::uint64_t snapshot_bytes = 0;
        std::uint64_t page_bytes = 0;
    };

    rt::BufferPool* pool = nullptr;
    Qwen4expPrefixIndex* index = nullptr;
    Qwen4expEvictConfig config;
    bool evict_on = false;
    bool pressure_on = false;
    bool snapshot_on = false;
    bool hooks_attached = false;
    bool degraded = false;
    std::uint64_t seq = 0;
    std::uint64_t current_checkpoint = 0;
    std::map<std::uint64_t, Entry> ledger;
    Qwen4expEvictStats counters;
    std::vector<std::string> written_files;
    std::string created_dir;

    // ---- hooks ----
    static void hookRegister(void* ctx, std::uint64_t id, const Qwen4expPrefixFingerprint& fp,
                             std::uint32_t position) {
        static_cast<Impl*>(ctx)->onRegister(id, fp, position);
    }
    static void hookRemove(void* ctx, std::uint64_t id) {
        static_cast<Impl*>(ctx)->onRemove(id);
    }
    static void hookClear(void* ctx) { static_cast<Impl*>(ctx)->onClear(); }
    static void hookResume(void* ctx, std::uint64_t id) {
        static_cast<Impl*>(ctx)->onResume(id);
    }

    void onRegister(std::uint64_t id, const Qwen4expPrefixFingerprint& fp, std::uint32_t position) {
        Entry e;
        e.id = id;
        e.seq = ++seq;
        e.domain = fp.domain;
        e.position = position;
        Qwen4expCheckpointView v;
        if (index->checkpoint_view(id, &v)) {
            e.snapshot_bytes = v.snap_bytes;
            e.page_bytes = v.page_bytes;
        }
        ledger[id] = std::move(e);
    }
    void onRemove(std::uint64_t id) {
        ledger.erase(id);
        if (current_checkpoint == id) current_checkpoint = 0;
    }
    void onClear() {
        ledger.clear();
        current_checkpoint = 0;
    }
    void onResume(std::uint64_t id) {
        auto it = ledger.find(id);
        if (it != ledger.end()) {
            it->second.seq = ++seq;
            return;
        }
        // 未在账本（理论上构造时已接管全部）→ 补记。
        Qwen4expCheckpointView v;
        if (index->checkpoint_view(id, &v)) onRegister(id, v.fp, v.position);
    }

    void adoptExisting() {
        for (std::uint64_t id : index->checkpoint_ids()) {
            Qwen4expCheckpointView v;
            if (index->checkpoint_view(id, &v)) {
                Entry e;
                e.id = id;
                e.seq = ++seq;
                e.domain = v.fp.domain;
                e.position = v.position;
                e.snapshot_bytes = v.snap_bytes;
                e.page_bytes = v.page_bytes;
                ledger[id] = std::move(e);
            }
        }
    }

    // ---- 水位/统计 ----
    std::uint64_t checkpointOverheadBytes() const {
        Qwen4expPrefixStats ps;
        index->stats(&ps);
        return ps.checkpoint_snapshot_bytes + ps.checkpoint_page_bytes;
    }

    std::uint64_t checkpointUnitBytes() const {
        Qwen4expPrefixStats ps;
        index->stats(&ps);
        if (ps.checkpoints > 0 && ps.checkpoint_snapshot_bytes > 0) {
            return ps.checkpoint_snapshot_bytes / ps.checkpoints;
        }
        return kQwen4expCheckpointUnitBytes;
    }

    Qwen4expPrefixShrinkStats shrinkOrphans() {
        Qwen4expPrefixShrinkStats ss;
        if (!evict_on) return ss;
        index->shrink_orphans(&ss);
        counters.orphan_nodes_removed += ss.nodes_removed;
        counters.orphan_trees_removed += ss.trees_removed;
        counters.orphan_domains_removed += ss.domains_removed;
        return ss;
    }

    // 驱逐一个检查点（调用前 ledger/索引里都存在）。active = 有会话引用的活跃检查点。
    bool evictOne(std::uint64_t id, bool active, Qwen4expEvictSummary& sum) {
        Qwen4expCheckpointView v;
        std::uint64_t snap = 0;
        std::uint64_t onlyPages = 0;
        if (index->checkpoint_view(id, &v)) {
            snap = v.snap_bytes;
            onlyPages = v.page_bytes_only_checkpoint;
        }
        bool removed = false;
        HybridStatus st = index->remove_checkpoint(id, &removed);
        if (!st.ok() || !removed) return false;
        sum.checkpoints_evicted += 1;
        sum.snapshot_bytes_freed += snap;
        sum.page_bytes_freed += onlyPages;
        if (active) {
            ++counters.evicted_active;
        } else {
            ++counters.evicted_unreferenced;
        }
        return true;
    }

    // 最旧的无引用检查点（pins==0 且非 current；domainFilter 非空时限定域）。
    std::uint64_t oldestUnreferenced(const std::string& domainFilter) const {
        std::uint64_t bestId = 0;
        std::uint64_t bestSeq = 0;
        for (const auto& kv : ledger) {
            const Entry& e = kv.second;
            if (e.pins != 0 || e.id == current_checkpoint) continue;
            if (!domainFilter.empty() && e.domain != domainFilter) continue;
            if (bestId == 0 || e.seq < bestSeq) {
                bestId = e.id;
                bestSeq = e.seq;
            }
        }
        return bestId;
    }

    // 最旧的活跃检查点（pins>0 且 id != current——第 2 级保留当前会话的）。
    std::uint64_t oldestPinnedNonCurrent() const {
        std::uint64_t bestId = 0;
        std::uint64_t bestSeq = 0;
        for (const auto& kv : ledger) {
            const Entry& e = kv.second;
            if (e.pins == 0 || e.id == current_checkpoint) continue;
            if (bestId == 0 || e.seq < bestSeq) {
                bestId = e.id;
                bestSeq = e.seq;
            }
        }
        return bestId;
    }

    bool evictOldestUnreferenced(const std::string& domainFilter, Qwen4expEvictSummary& sum) {
        const std::uint64_t id = oldestUnreferenced(domainFilter);
        if (id == 0) return false;
        Qwen4expEvictSummary one;
        if (!evictOne(id, false, one)) return false;
        const Qwen4expPrefixShrinkStats ss = shrinkOrphans();
        one.nodes_removed = ss.nodes_removed;
        one.trees_removed = ss.trees_removed;
        one.domains_removed = ss.domains_removed;
        sum.checkpoints_evicted += one.checkpoints_evicted;
        sum.snapshot_bytes_freed += one.snapshot_bytes_freed;
        sum.page_bytes_freed += one.page_bytes_freed;
        sum.nodes_removed += one.nodes_removed;
        sum.trees_removed += one.trees_removed;
        sum.domains_removed += one.domains_removed;
        return true;
    }

    bool evictOldestPinnedNonCurrent(Qwen4expEvictSummary& sum) {
        const std::uint64_t id = oldestPinnedNonCurrent();
        if (id == 0) return false;
        Qwen4expEvictSummary one;
        if (!evictOne(id, true, one)) return false;
        const Qwen4expPrefixShrinkStats ss = shrinkOrphans();
        one.nodes_removed = ss.nodes_removed;
        one.trees_removed = ss.trees_removed;
        one.domains_removed = ss.domains_removed;
        sum.checkpoints_evicted += one.checkpoints_evicted;
        sum.snapshot_bytes_freed += one.snapshot_bytes_freed;
        sum.page_bytes_freed += one.page_bytes_freed;
        sum.nodes_removed += one.nodes_removed;
        sum.trees_removed += one.trees_removed;
        sum.domains_removed += one.domains_removed;
        return true;
    }

    // ---- 压力降级（三级）----
    Qwen4expPressureResult applyPressure(std::uint64_t live, std::uint64_t quota, bool resample) {
        Qwen4expPressureResult res;
        if (!pressure_on) {
            res.evaluated = false;
            return res;
        }
        res.evaluated = true;
        res.live_bytes = live;
        res.quota_bytes = quota;
        auto ratioOf = [&](std::uint64_t l) -> double {
            return quota > 0 ? static_cast<double>(l) / static_cast<double>(quota) : 0.0;
        };
        const std::uint64_t unit = checkpointUnitBytes();
        const std::uint64_t l1Bytes =
            static_cast<std::uint64_t>(kQwen4expPressureLevel1Checkpoints) * unit;
        const std::uint64_t l2Bytes =
            static_cast<std::uint64_t>(kQwen4expPressureLevel2Checkpoints) * unit;
        std::uint64_t overhead = checkpointOverheadBytes();
        std::uint32_t level = 0;
        if (ratioOf(live) >= kQwen4expPressureLevel3Ratio) {
            level = 3;
        } else if (ratioOf(live) >= kQwen4expPressureLevel2Ratio || overhead >= l2Bytes) {
            level = 2;
        } else if (ratioOf(live) >= kQwen4expPressureLevel1Ratio || overhead >= l1Bytes) {
            level = 1;
        }
        res.level_before = level;
        std::uint64_t estLive = live;
        std::uint32_t reached = 0;

        // 第 1 级：驱逐目录节点（无引用检查点）+ 孤儿收缩，直到开销/水位回落到第 1 级阈值下。
        if (level >= 1) {
            reached = 1;
            ++counters.pressure_level1;
            for (;;) {
                overhead = checkpointOverheadBytes();
                const bool over = overhead >= l1Bytes ||
                                  (quota > 0 && ratioOf(estLive) >= kQwen4expPressureLevel1Ratio);
                if (!over) break;
                Qwen4expEvictSummary sum;
                if (!evictOldestUnreferenced(std::string(), sum)) break;
                res.level1_evicted += sum.checkpoints_evicted;
                res.nodes_removed += sum.nodes_removed;
                const std::uint64_t freed = sum.snapshot_bytes_freed + sum.page_bytes_freed;
                estLive = estLive > freed ? estLive - freed : 0;
                if (resample) estLive = pool->stats().liveBytes;
            }
        }

        // 第 2 级：第 1 级后仍超第 2 级阈值 → 驱逐活跃域 LRU 检查点（保留当前会话的）。
        if (reached >= 1) {
            overhead = checkpointOverheadBytes();
            if (overhead >= l2Bytes ||
                (quota > 0 && ratioOf(estLive) >= kQwen4expPressureLevel2Ratio)) {
                reached = 2;
                ++counters.pressure_level2;
                for (;;) {
                    overhead = checkpointOverheadBytes();
                    const bool over = overhead >= l2Bytes ||
                                      (quota > 0 && ratioOf(estLive) >= kQwen4expPressureLevel2Ratio);
                    if (!over) break;
                    Qwen4expEvictSummary sum;
                    if (!evictOldestPinnedNonCurrent(sum)) break;
                    res.level2_evicted += sum.checkpoints_evicted;
                    res.nodes_removed += sum.nodes_removed;
                    const std::uint64_t freed = sum.snapshot_bytes_freed + sum.page_bytes_freed;
                    estLive = estLive > freed ? estLive - freed : 0;
                    if (resample) estLive = pool->stats().liveBytes;
                }
            }
        }

        // 第 3 级：仍 ≥ 95% → 降级（拒收新 register + 暂停新快照）；回落则自动解除。
        overhead = checkpointOverheadBytes();
        if (ratioOf(estLive) >= kQwen4expPressureLevel3Ratio) {
            reached = 3;
            res.register_rejected = true;
            res.snapshot_paused = true;
            degraded = true;
            ++counters.pressure_level3;
        } else {
            degraded = false;
        }
        res.level = reached;
        res.live_bytes = estLive;
        res.checkpoint_overhead_bytes = overhead;
        return res;
    }

    // ---- 登记包装 ----
    HybridStatus registerWithEviction(const Qwen4expPlan& plan, const Qwen4expSession& session,
                                      const Qwen4expPrefixFingerprint& fp, std::uint64_t* out_id,
                                      std::string_view task) {
        if (!evict_on) return index->register_checkpoint(plan, session, fp, out_id, task);
        if (out_id == nullptr) return index->register_checkpoint(plan, session, fp, out_id, task);
        *out_id = 0;
        if (pressure_on) {
            // 配额已配：按真实池水位重新评估（回落即解除降级）；配额未配（注入水位模式）：
            // 沿用最近一次 apply_pressure/evaluate_pressure 留下的降级标记。
            bool rejected = degraded;
            if (config.quota_bytes > 0) {
                rejected = applyPressure(pool->stats().liveBytes, config.quota_bytes, true).register_rejected;
            }
            if (rejected) {
                ++counters.level3_register_rejects;
                return capacity("pressure",
                                "压力第 3 级：拒收新 register（本次不登记、非错误；调用方回退"
                                "无前缀模式全量算）",
                                task);
            }
        }
        HybridStatus st = index->register_checkpoint(plan, session, fp, out_id, task);
        if (st.code == HybridCode::CapacityExceeded) {
            // 上限触发：按 LRU 驱逐无引用检查点让位后重试（全被引用则不再让位）。
            for (int attempt = 0; attempt < 4096; ++attempt) {
                Qwen4expPrefixStats ps;
                index->stats(&ps);
                const Qwen4expPrefixLimits lim = index->limits();
                Qwen4expEvictSummary sum;
                bool any = false;
                if (ps.checkpoints >= lim.max_checkpoints_total) {
                    any = evictOldestUnreferenced(std::string(), sum);
                } else if (index->checkpoint_count(fp.domain) >= lim.max_checkpoints_per_domain) {
                    any = evictOldestUnreferenced(fp.domain, sum);
                } else {
                    break;
                }
                if (!any) break;
                counters.evictions_on_limit += sum.checkpoints_evicted;
                st = index->register_checkpoint(plan, session, fp, out_id, task);
                if (st.code != HybridCode::CapacityExceeded) break;
            }
        }
        if (st.ok() && pressure_on && config.quota_bytes > 0) {
            (void)applyPressure(pool->stats().liveBytes, config.quota_bytes, true);
        }
        return st;
    }

    // ---- 快照：路径/白名单 ----
    std::string snapshotDir() const {
        if (!config.snapshot_dir.empty()) return config.snapshot_dir;
        if (const char* env = std::getenv("QWEN4EXP_SNAPSHOT_DIR")) {
            if (env[0] != '\0') return std::string(env);
        }
        return "./.qwen4exp-snapshots";
    }

    std::vector<std::string> snapshotDomains() const {
        if (!config.snapshot_domains.empty()) return config.snapshot_domains;
        if (const char* env = std::getenv("QWEN4EXP_SNAPSHOT_DOMAINS")) {
            return splitComma(std::string(env));
        }
        return {};
    }

    bool domainWhitelisted(const std::string& domain) const {
        for (const std::string& d : snapshotDomains()) {
            if (d == domain) return true;
        }
        return false;
    }

    HybridStatus saveSnapshot(std::uint64_t checkpoint_id, bool publicDeclared,
                              Qwen4expSnapshotInfo* info, std::string_view task) {
        Qwen4expSnapshotInfo li;
        if (info != nullptr) *info = li;
        if (!snapshot_on) {
            li.outcome = Qwen4expSnapshotOutcome::Disabled;
            if (info != nullptr) *info = li;
            return okStatus(task);
        }
        if (checkpoint_id == 0) return invalidArg("checkpoint_id", "checkpoint_id 不能为 0", task);
        Qwen4expCheckpointView v;
        if (!index->checkpoint_view(checkpoint_id, &v)) {
            return invalidArg("checkpoint_id", "检查点不存在", task);
        }
        if (!domainWhitelisted(v.fp.domain)) {
            ++counters.snapshots_skipped_domain;
            li.outcome = Qwen4expSnapshotOutcome::NotWhitelisted;
            if (info != nullptr) *info = li;
            return okStatus(task);
        }
        if (!publicDeclared) {
            ++counters.snapshots_skipped_private;
            li.outcome = Qwen4expSnapshotOutcome::NotDeclaredPublic;
            if (info != nullptr) *info = li;
            return okStatus(task);
        }
        if (degraded) {
            ++counters.snapshots_skipped_pressure;
            li.outcome = Qwen4expSnapshotOutcome::PressurePaused;
            if (info != nullptr) *info = li;
            return okStatus(task);
        }
        const std::uint32_t P = v.page_tokens;
        if (P == 0 || v.position == 0 || (v.position % kQwen4expPrefixBlockTokens) != 0 ||
            v.tokens == nullptr || v.tokens->size() != v.position || v.kv_pages == nullptr ||
            v.idx_pages == nullptr || v.ssm_state_cur == nullptr || v.ssm_conv_cur == nullptr ||
            v.ple_hist_cur == nullptr || v.ssm_state_cur->size() != v.n_layer ||
            v.ssm_conv_cur->size() != v.n_layer || v.ple_hist_cur->size() != v.n_layer) {
            return invalidArg("checkpoint", "检查点内部布局非法，不能序列化", task);
        }
        const std::uint64_t blobBytes = v.ssm_bytes + v.conv_bytes + v.hist_bytes;
        if (blobBytes > v.snap_bytes || (blobBytes > 0 && v.snap_ptr == nullptr)) {
            return invalidArg("checkpoint", "检查点快照布局非法", task);
        }
        const std::uint32_t nPages = (v.position + P - 1) / P;
        std::vector<int> attn;
        for (std::size_t li2 = 0; li2 < v.kv_pages->size(); ++li2) {
            if (!(*v.kv_pages)[li2].empty() || !(*v.idx_pages)[li2].empty()) attn.push_back(static_cast<int>(li2));
        }
        if (attn.empty() || v.kv_pages->size() != v.n_layer || v.idx_pages->size() != v.n_layer) {
            return invalidArg("checkpoint", "检查点页表层数非法", task);
        }
        std::uint64_t kvPageBytes = 0;
        std::uint64_t idxPageBytes = 0;
        for (std::size_t ai = 0; ai < attn.size(); ++ai) {
            const int il = attn[ai];
            const auto& kvt = (*v.kv_pages)[static_cast<std::size_t>(il)];
            const auto& idxt = (*v.idx_pages)[static_cast<std::size_t>(il)];
            if (kvt.size() < nPages || idxt.size() < nPages) {
                return invalidArg("checkpoint", "检查点页表页数不足（L 段页缺失）", task);
            }
            for (std::uint32_t p = 0; p < nPages; ++p) {
                if (!kvt[p] || !idxt[p]) {
                    return invalidArg("checkpoint", "检查点 L 段页存在空页", task);
                }
                if (ai == 0 && p == 0) {
                    kvPageBytes = kvt[p]->bytes;
                    idxPageBytes = idxt[p]->bytes;
                } else if (kvt[p]->bytes != kvPageBytes || idxt[p]->bytes != idxPageBytes) {
                    return invalidArg("checkpoint", "检查点页字节数不一致", task);
                }
            }
        }

        // ---- 构造 body：头字段 + 字符串 + tokens + cur + blob + 页原始字节 ----
        std::vector<std::uint8_t> body;
        body.reserve(kSnapshotBodyHeaderBytes + v.fp.domain.size() + v.fp.model.size() +
                     v.fp.templ.size() + static_cast<std::size_t>(v.position) * 4 +
                     static_cast<std::size_t>(v.n_layer) * 3 + static_cast<std::size_t>(blobBytes) +
                     attn.size() * static_cast<std::size_t>(nPages) * (kvPageBytes + idxPageBytes));
        putU32(body, v.position);
        putU32(body, v.max_ctx);
        putU32(body, P);
        putU32(body, static_cast<std::uint32_t>(v.n_layer));
        putU64(body, kvPageBytes);
        putU64(body, idxPageBytes);
        putU64(body, blobBytes);
        putU64(body, v.ssm_bytes);
        putU64(body, v.conv_bytes);
        putU64(body, v.hist_bytes);
        putU64(body, v.fp.precision);
        putU32(body, static_cast<std::uint32_t>(v.fp.domain.size()));
        putU32(body, static_cast<std::uint32_t>(v.fp.model.size()));
        putU32(body, static_cast<std::uint32_t>(v.fp.templ.size()));
        putU32(body, static_cast<std::uint32_t>(attn.size()));
        // headerBytes = 头字段 + 字符串（payload 从 tokens 开始 = tokens + cur + blob + pages）。
        const std::size_t headerBytes =
            body.size() + v.fp.domain.size() + v.fp.model.size() + v.fp.templ.size();
        putString(body, v.fp.domain);
        putString(body, v.fp.model);
        putString(body, v.fp.templ);
        putBytes(body, v.tokens->data(), static_cast<std::size_t>(v.position) * sizeof(std::int32_t));
        putBytes(body, v.ssm_state_cur->data(), v.n_layer);
        putBytes(body, v.ssm_conv_cur->data(), v.n_layer);
        putBytes(body, v.ple_hist_cur->data(), v.n_layer);
        if (blobBytes > 0) putBytes(body, v.snap_ptr, static_cast<std::size_t>(blobBytes));
        for (std::size_t ai = 0; ai < attn.size(); ++ai) {
            const int il = attn[ai];
            const auto& kvt = (*v.kv_pages)[static_cast<std::size_t>(il)];
            const auto& idxt = (*v.idx_pages)[static_cast<std::size_t>(il)];
            for (std::uint32_t p = 0; p < nPages; ++p) {
                putBytes(body, kvt[p]->cpu, static_cast<std::size_t>(kvPageBytes));
                putBytes(body, idxt[p]->cpu, static_cast<std::size_t>(idxPageBytes));
            }
        }
        // payload = tokens + cur + blob + pages（headerBytes 已含 tokens+cur）。
        const std::uint64_t payloadLen =
            static_cast<std::uint64_t>(v.position) * 4 + static_cast<std::uint64_t>(v.n_layer) * 3 +
            blobBytes + attn.size() * static_cast<std::uint64_t>(nPages) * (kvPageBytes + idxPageBytes);

        std::vector<std::uint8_t> file;
        file.reserve(24 + body.size() + 16);
        putBytes(file, kSnapshotMagic, 8);
        putU32(file, kSnapshotVersion);
        putU32(file, static_cast<std::uint32_t>(headerBytes));
        putU64(file, payloadLen);
        putBytes(file, body.data(), body.size());
        const std::uint64_t h1 = xxhash64(body.data(), body.size());
        const std::uint64_t h2 = fnv1a64(body.data(), body.size());
        putU64(file, h1);
        putU64(file, h2);

        // ---- 写盘（目录 0700、文件 0600、临时文件 + rename 原子替换）----
        const std::string dir = snapshotDir();
        std::error_code ec;
        if (!std::filesystem::exists(dir, ec)) {
            std::filesystem::create_directories(dir, ec);
            if (ec) {
                li.outcome = Qwen4expSnapshotOutcome::IoError;
                if (info != nullptr) *info = li;
                return ioError("snapshot.dir", "快照目录创建失败: " + dir + " (" + ec.message() + ")", task);
            }
            if (created_dir.empty()) created_dir = dir;
        }
        ::chmod(dir.c_str(), 0700);
        char name[96];
        std::snprintf(name, sizeof(name), "snap_L%u_%016llx.q4snap", static_cast<unsigned>(v.position),
                      static_cast<unsigned long long>(h1));
        const std::string path = (std::filesystem::path(dir) / name).string();
        const std::string tmpPath = path + ".tmp";
        const int fd = ::open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        bool wrote = fd >= 0;
        if (wrote) {
            ::fchmod(fd, 0600);
            wrote = writeAllFd(fd, file.data(), file.size());
            if (::close(fd) != 0) wrote = false;
        }
        if (!wrote) {
            ::unlink(tmpPath.c_str());
            li.outcome = Qwen4expSnapshotOutcome::IoError;
            if (info != nullptr) *info = li;
            return ioError("snapshot.file", "快照文件写入失败: " + path, task);
        }
        if (::rename(tmpPath.c_str(), path.c_str()) != 0) {
            ::unlink(tmpPath.c_str());
            li.outcome = Qwen4expSnapshotOutcome::IoError;
            if (info != nullptr) *info = li;
            return ioError("snapshot.file", "快照文件重命名失败: " + path, task);
        }
        ::chmod(path.c_str(), 0600);
        if (std::find(written_files.begin(), written_files.end(), path) == written_files.end()) {
            written_files.push_back(path);
        }
        ++counters.snapshots_written;
        counters.snapshot_bytes_written += file.size();
        li.outcome = Qwen4expSnapshotOutcome::Written;
        li.path = path;
        li.file_bytes = file.size();
        li.payload_bytes = payloadLen;
        li.hash1 = h1;
        li.hash2 = h2;
        li.position = v.position;
        if (info != nullptr) *info = li;
        return okStatus(task);
    }

    HybridStatus loadSnapshot(const Qwen4expPlan& plan, const std::string& path,
                              std::uint32_t max_ctx, Qwen4expSession& out,
                              Qwen4expSnapshotLoadInfo* info, std::string_view task) {
        Qwen4expSnapshotLoadInfo li;
        if (info != nullptr) *info = li;
        auto finish = [&](HybridStatus st, const Qwen4expSnapshotLoadInfo& x) {
            if (info != nullptr) *info = x;
            return st;
        };
        std::vector<std::uint8_t> file;
        if (path.empty() || !readWholeFile(path, file)) {
            li.reason = "快照文件不存在或读失败";
            return finish(ioError("snapshot", "快照文件读取失败: " + path, task), li);
        }
        li.file_bytes = file.size();
        auto corrupt = [&](const std::string& why) -> HybridStatus {
            li.corrupt = true;
            li.reason = why;
            std::error_code ec;
            li.discarded = std::filesystem::remove(path, ec) && !ec;
            ++counters.snapshots_corrupt;
            return finish(ioError("snapshot", "快照损坏（" + why + "）：已丢弃，调用方从零重算", task), li);
        };
        if (file.size() < 24 + 16) return corrupt("文件过短");
        if (std::memcmp(file.data(), kSnapshotMagic, 8) != 0) return corrupt("魔数不符");
        const std::uint32_t version = read32le(file.data() + 8);
        if (version != kSnapshotVersion) return corrupt("版本不支持");
        const std::uint32_t headerBytes = read32le(file.data() + 12);
        const std::uint64_t payloadLenField = read64le(file.data() + 16);
        const std::size_t bodyOff = 24;
        const std::size_t bodyLen = file.size() - 24 - 16;
        if (static_cast<std::size_t>(headerBytes) > bodyLen) return corrupt("header_bytes 越界");
        if (bodyLen - headerBytes != payloadLenField) return corrupt("payload 长度不符");
        const std::uint64_t h1 = read64le(file.data() + 24 + bodyLen);
        const std::uint64_t h2 = read64le(file.data() + 24 + bodyLen + 8);
        li.hash1 = h1;
        li.hash2 = h2;
        li.payload_bytes = payloadLenField;
        const std::uint8_t* b = file.data() + bodyOff;
        if (xxhash64(b, bodyLen) != h1 || fnv1a64(b, bodyLen) != h2) return corrupt("双哈希校验失败");
        if (bodyLen < kSnapshotBodyHeaderBytes) return corrupt("body 过短");
        std::size_t off = 0;
        const std::uint32_t position = read32le(b + off); off += 4;
        const std::uint32_t storedMaxCtx = read32le(b + off); off += 4;
        const std::uint32_t pageTokens = read32le(b + off); off += 4;
        const std::uint32_t nLayer = read32le(b + off); off += 4;
        const std::uint64_t kvPageBytes = read64le(b + off); off += 8;
        const std::uint64_t idxPageBytes = read64le(b + off); off += 8;
        const std::uint64_t blobBytes = read64le(b + off); off += 8;
        const std::uint64_t ssmBytes = read64le(b + off); off += 8;
        const std::uint64_t convBytes = read64le(b + off); off += 8;
        const std::uint64_t histBytes = read64le(b + off); off += 8;
        const std::uint64_t precision = read64le(b + off); off += 8;
        (void)precision;
        const std::uint32_t domainLen = read32le(b + off); off += 4;
        const std::uint32_t modelLen = read32le(b + off); off += 4;
        const std::uint32_t templLen = read32le(b + off); off += 4;
        const std::uint32_t nAttn = read32le(b + off); off += 4;
        if (off != kSnapshotBodyHeaderBytes) return corrupt("头字段长度不符");
        if (position == 0 || (position % kQwen4expPrefixBlockTokens) != 0 || position > max_ctx) {
            return corrupt("position 非法");
        }
        if (storedMaxCtx != max_ctx) return corrupt("max_ctx 不匹配");
        if (pageTokens == 0 || blobBytes != ssmBytes + convBytes + histBytes) return corrupt("布局字段非法");
        const std::uint64_t strTotal = static_cast<std::uint64_t>(domainLen) + modelLen + templLen;
        if (strTotal > bodyLen || off + strTotal > bodyLen) return corrupt("字符串长度越界");
        const std::uint64_t expectHeader = kSnapshotBodyHeaderBytes + strTotal;
        if (expectHeader != headerBytes) return corrupt("header_bytes 与字段不一致");
        const std::uint32_t nPages = (position + pageTokens - 1) / pageTokens;
        const std::uint64_t expectPayload =
            static_cast<std::uint64_t>(position) * 4 + static_cast<std::uint64_t>(nLayer) * 3 +
            blobBytes + static_cast<std::uint64_t>(nAttn) * nPages * (kvPageBytes + idxPageBytes);
        if (expectPayload != payloadLenField) return corrupt("payload 长度与字段不一致");
        if (headerBytes + expectPayload != bodyLen) return corrupt("body 长度不符");
        if (nLayer == 0 || static_cast<int>(nLayer) != plan.layer_count() ||
            static_cast<int>(nAttn) != plan.count_kind(Qwen4expLayerKind::Attn)) {
            return corrupt("plan 层数/层型不匹配");
        }

        // ---- 打开新分页会话并核对布局 ----
        HybridStatus st = open_qwen4exp_session(*pool, plan, max_ctx, out, task);
        if (!st.ok()) return finish(st, li);
        if (!out.paged) {
            release_qwen4exp_session(*pool, &out);
            return finish(invalidArg("session", "快照加载需要分页会话（设 QWEN4EXP_PAGED=1）", task), li);
        }
        if (out.page_tokens != pageTokens || out.kv_page_bytes != kvPageBytes ||
            out.idx_page_bytes != idxPageBytes || out.n_layer != static_cast<int>(nLayer)) {
            release_qwen4exp_session(*pool, &out);
            return corrupt("快照布局与当前会话不匹配（page_tokens/页字节/层数）");
        }
        const std::uint8_t* payload = b + headerBytes;
        const std::uint8_t* tokensPtr = payload;
        const std::uint8_t* curPtr = tokensPtr + static_cast<std::size_t>(position) * 4;
        const std::uint8_t* blobPtr = curPtr + static_cast<std::size_t>(nLayer) * 3;
        const std::uint8_t* pagePtr = blobPtr + static_cast<std::size_t>(blobBytes);

        // 1) 页：逐 ATTN 层、逐页（与 save 顺序一致：kv 页后 idx 页）写回。
        for (int il = 0; il < plan.layer_count(); ++il) {
            if (plan.layer_kind(il) != Qwen4expLayerKind::Attn) continue;
            for (std::uint32_t p = 0; p < nPages; ++p) {
                Qwen4expPagePtr kp;
                st = qwen4exp_paged_writable_page(*pool, plan, out, il, false, p, &kp, task);
                if (!st.ok()) {
                    release_qwen4exp_session(*pool, &out);
                    return finish(runtimeError(st.runtime, "snapshot.pages", task, "快照加载分配 KV 页失败"), li);
                }
                std::memcpy(kp->cpu, pagePtr, static_cast<std::size_t>(kvPageBytes));
                pagePtr += kvPageBytes;
                Qwen4expPagePtr ip;
                st = qwen4exp_paged_writable_page(*pool, plan, out, il, true, p, &ip, task);
                if (!st.ok()) {
                    release_qwen4exp_session(*pool, &out);
                    return finish(runtimeError(st.runtime, "snapshot.pages", task, "快照加载分配 indexer 页失败"), li);
                }
                std::memcpy(ip->cpu, pagePtr, static_cast<std::size_t>(idxPageBytes));
                pagePtr += idxPageBytes;
            }
        }
        if (pagePtr != b + bodyLen) {
            release_qwen4exp_session(*pool, &out);
            return corrupt("页区长度与预期不符");
        }

        // 2) SSM/conv/PLE：快照写回两块 ping-pong 缓冲（不变式同 J02 续起/I01 discard）。
        std::vector<Qwen4expStateLayerView> views;
        st = qwen4exp_session_state_views(out, plan, &views, task);
        if (!st.ok() || views.size() != nLayer) {
            release_qwen4exp_session(*pool, &out);
            return finish(runtimeError(st.runtime, "snapshot.views", task, "快照加载状态视图失败"), li);
        }
        {
            std::uint64_t boff = 0;
            for (std::size_t li2 = 0; li2 < views.size(); ++li2) {
                const auto& v = views[li2];
                if (v.ssm_bytes == 0) continue;
                const std::uint8_t* src = blobPtr + boff;
                if (v.ssm[0] != nullptr) std::memcpy(v.ssm[0], src, static_cast<std::size_t>(v.ssm_bytes));
                if (v.ssm[1] != nullptr) std::memcpy(v.ssm[1], src, static_cast<std::size_t>(v.ssm_bytes));
                boff += v.ssm_bytes;
            }
            for (std::size_t li2 = 0; li2 < views.size(); ++li2) {
                const auto& v = views[li2];
                if (v.conv_bytes == 0) continue;
                const std::uint8_t* src = blobPtr + boff;
                if (v.conv[0] != nullptr) std::memcpy(v.conv[0], src, static_cast<std::size_t>(v.conv_bytes));
                if (v.conv[1] != nullptr) std::memcpy(v.conv[1], src, static_cast<std::size_t>(v.conv_bytes));
                boff += v.conv_bytes;
            }
            for (std::size_t li2 = 0; li2 < views.size(); ++li2) {
                const auto& v = views[li2];
                if (v.ple_hist_bytes == 0) continue;
                const std::uint8_t* src = blobPtr + boff;
                if (v.ple_hist[0] != nullptr) {
                    std::memcpy(v.ple_hist[0], src, static_cast<std::size_t>(v.ple_hist_bytes));
                }
                if (v.ple_hist[1] != nullptr) {
                    std::memcpy(v.ple_hist[1], src, static_cast<std::size_t>(v.ple_hist_bytes));
                }
                boff += v.ple_hist_bytes;
            }
            if (boff != blobBytes) {
                release_qwen4exp_session(*pool, &out);
                return corrupt("快照 blob 字节与布局不符");
            }
        }
        // 3) cur 向量 + position/tokens_seen。
        out.ssm_state_cur.assign(curPtr, curPtr + nLayer);
        out.ssm_conv_cur.assign(curPtr + nLayer, curPtr + 2 * nLayer);
        out.ple_hist_cur.assign(curPtr + 2 * nLayer, curPtr + 3 * nLayer);
        out.tokens_seen.resize(position);
        std::memcpy(out.tokens_seen.data(), tokensPtr, static_cast<std::size_t>(position) * sizeof(std::int32_t));
        out.position = position;

        ++counters.snapshots_loaded;
        counters.snapshot_bytes_loaded += file.size();
        li.loaded = true;
        li.position = position;
        return finish(okStatus(task), li);
    }
};

// ---------------------------------------------------------------------------
// Qwen4expEvictor 公共接口
// ---------------------------------------------------------------------------

Qwen4expEvictor::Qwen4expEvictor(rt::BufferPool& pool, Qwen4expPrefixIndex& index)
    : impl_(std::make_unique<Impl>()) {
    Impl& im = *impl_;
    im.pool = &pool;
    im.index = &index;
    im.evict_on = envSwitch("QWEN4EXP_J03_EVICT");
    im.pressure_on = im.evict_on && envSwitch("QWEN4EXP_J03_PRESSURE");
    im.snapshot_on = im.evict_on && envSwitch("QWEN4EXP_SNAPSHOT");
    if (const char* q = std::getenv("QWEN4EXP_J03_QUOTA_BYTES")) {
        if (q[0] != '\0') {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(q, &end, 10);
            if (end != q) im.config.quota_bytes = static_cast<std::uint64_t>(v);
        }
    }
    if (im.evict_on) {
        Qwen4expPrefixHooks h;
        h.ctx = &im;
        h.on_register = &Impl::hookRegister;
        h.on_remove = &Impl::hookRemove;
        h.on_clear = &Impl::hookClear;
        h.on_resume = &Impl::hookResume;
        index.set_hooks(h);
        im.hooks_attached = true;
        im.adoptExisting();
    }
}

Qwen4expEvictor::~Qwen4expEvictor() {
    if (!impl_) return;
    if (impl_->hooks_attached) {
        impl_->index->set_hooks(Qwen4expPrefixHooks{});
        impl_->hooks_attached = false;
    }
    cleanup_snapshots();
}

void Qwen4expEvictor::set_config(const Qwen4expEvictConfig& config) { impl_->config = config; }
Qwen4expEvictConfig Qwen4expEvictor::config() const { return impl_->config; }

bool Qwen4expEvictor::enabled() const { return impl_->evict_on; }
bool Qwen4expEvictor::pressure_enabled() const { return impl_->pressure_on; }
bool Qwen4expEvictor::snapshot_enabled() const { return impl_->snapshot_on; }

void Qwen4expEvictor::pin_checkpoint(std::uint64_t checkpoint_id) {
    Impl& im = *impl_;
    if (!im.evict_on || checkpoint_id == 0) return;
    auto it = im.ledger.find(checkpoint_id);
    if (it == im.ledger.end()) {
        Qwen4expCheckpointView v;
        if (!im.index->checkpoint_view(checkpoint_id, &v)) return;
        im.onRegister(checkpoint_id, v.fp, v.position);
        it = im.ledger.find(checkpoint_id);
        if (it == im.ledger.end()) return;
    }
    ++it->second.pins;
    it->second.seq = ++im.seq;
}

void Qwen4expEvictor::unpin_checkpoint(std::uint64_t checkpoint_id) {
    Impl& im = *impl_;
    auto it = im.ledger.find(checkpoint_id);
    if (it == im.ledger.end()) return;
    if (it->second.pins > 0) --it->second.pins;
    // 不刷新 LRU 使用时刻：LRU = 登记/续起/重新 pin 的时刻（解引用不代表被再次使用）。
}

void Qwen4expEvictor::set_current_checkpoint(std::uint64_t checkpoint_id) {
    impl_->current_checkpoint = checkpoint_id;
}

std::uint64_t Qwen4expEvictor::current_checkpoint() const { return impl_->current_checkpoint; }

std::uint64_t Qwen4expEvictor::pin_count(std::uint64_t checkpoint_id) const {
    auto it = impl_->ledger.find(checkpoint_id);
    if (it == impl_->ledger.end()) return 0;
    return it->second.pins;
}

Qwen4expEvictSummary Qwen4expEvictor::evict_unreferenced(std::uint32_t max_count) {
    Impl& im = *impl_;
    Qwen4expEvictSummary sum;
    if (!im.evict_on) return sum;
    // 候选快照（seq, id）升序；逐个驱逐（驱逐会经 hook 改账本，故每步重新校验存在性）。
    std::vector<std::pair<std::uint64_t, std::uint64_t>> cand;
    for (const auto& kv : im.ledger) {
        const Impl::Entry& e = kv.second;
        if (e.pins == 0 && e.id != im.current_checkpoint) cand.push_back({e.seq, e.id});
    }
    std::sort(cand.begin(), cand.end());
    for (const auto& c : cand) {
        if (sum.checkpoints_evicted >= max_count) break;
        if (im.ledger.find(c.second) == im.ledger.end()) continue;
        if (im.ledger[c.second].pins != 0 || c.second == im.current_checkpoint) continue;
        Qwen4expEvictSummary one;
        if (im.evictOne(c.second, false, one)) {
            sum.checkpoints_evicted += one.checkpoints_evicted;
            sum.snapshot_bytes_freed += one.snapshot_bytes_freed;
            sum.page_bytes_freed += one.page_bytes_freed;
        }
    }
    if (sum.checkpoints_evicted > 0) {
        const Qwen4expPrefixShrinkStats ss = im.shrinkOrphans();
        sum.nodes_removed += ss.nodes_removed;
        sum.trees_removed += ss.trees_removed;
        sum.domains_removed += ss.domains_removed;
    }
    return sum;
}

bool Qwen4expEvictor::evict_checkpoint(std::uint64_t checkpoint_id, Qwen4expEvictSummary* summary) {
    Impl& im = *impl_;
    if (!im.evict_on || checkpoint_id == 0) return false;
    auto it = im.ledger.find(checkpoint_id);
    const bool active = (it != im.ledger.end() && it->second.pins > 0);
    Qwen4expEvictSummary sum;
    if (!im.evictOne(checkpoint_id, active, sum)) return false;
    const Qwen4expPrefixShrinkStats ss = im.shrinkOrphans();
    sum.nodes_removed += ss.nodes_removed;
    sum.trees_removed += ss.trees_removed;
    sum.domains_removed += ss.domains_removed;
    if (summary != nullptr) *summary = sum;
    return true;
}

HybridStatus Qwen4expEvictor::register_checkpoint(const Qwen4expPlan& plan,
                                                  const Qwen4expSession& session,
                                                  const Qwen4expPrefixFingerprint& fp,
                                                  std::uint64_t* out_id, std::string_view task) {
    return impl_->registerWithEviction(plan, session, fp, out_id, task);
}

HybridStatus Qwen4expEvictor::open_session_with_prefix(
    rt::BufferPool& pool, const Qwen4expPlan& plan, const Qwen4expPrefixFingerprint& fp,
    const std::int32_t* prompt_ids, std::uint32_t prompt_tokens, std::uint32_t max_ctx,
    Qwen4expSession& out, OpenResult* result, std::string_view task) {
    Impl& im = *impl_;
    OpenResult local;
    if (result != nullptr) *result = local;
    Qwen4expPrefixOpenResult pr;
    HybridStatus st = qwen4exp_prefix_open_session(pool, plan, *im.index, fp, prompt_ids,
                                                   prompt_tokens, max_ctx, out, &pr, task);
    local.prefix = pr;
    if (st.ok() && im.evict_on && pr.lookup.hit && pr.lookup.checkpoint_id != 0) {
        pin_checkpoint(pr.lookup.checkpoint_id);
        local.pinned = true;
        local.pinned_checkpoint_id = pr.lookup.checkpoint_id;
    }
    if (result != nullptr) *result = local;
    return st;
}

Qwen4expPressureResult Qwen4expEvictor::evaluate_pressure() {
    Impl& im = *impl_;
    if (!im.pressure_on) {
        Qwen4expPressureResult r;
        r.evaluated = false;
        return r;
    }
    return im.applyPressure(im.pool->stats().liveBytes, im.config.quota_bytes, true);
}

Qwen4expPressureResult Qwen4expEvictor::apply_pressure(std::uint64_t live_bytes,
                                                       std::uint64_t quota_bytes) {
    return impl_->applyPressure(live_bytes, quota_bytes, false);
}

bool Qwen4expEvictor::pressure_degraded() const { return impl_->degraded; }

Qwen4expPrefixShrinkStats Qwen4expEvictor::shrink_orphans() { return impl_->shrinkOrphans(); }

HybridStatus Qwen4expEvictor::save_snapshot(std::uint64_t checkpoint_id, bool public_prefix_declared,
                                            Qwen4expSnapshotInfo* info, std::string_view task) {
    return impl_->saveSnapshot(checkpoint_id, public_prefix_declared, info, task);
}

HybridStatus Qwen4expEvictor::load_snapshot(const Qwen4expPlan& plan, const std::string& path,
                                            std::uint32_t max_ctx, Qwen4expSession& out,
                                            Qwen4expSnapshotLoadInfo* info, std::string_view task) {
    return impl_->loadSnapshot(plan, path, max_ctx, out, info, task);
}

void Qwen4expEvictor::cleanup_snapshots() {
    Impl& im = *impl_;
    for (const std::string& path : im.written_files) {
        std::error_code ec;
        if (std::filesystem::remove(path, ec) && !ec) ++im.counters.snapshot_files_cleaned;
    }
    im.written_files.clear();
    if (!im.created_dir.empty()) {
        std::error_code ec;
        std::filesystem::remove(im.created_dir, ec);  // 仅当目录为空时成功
        im.created_dir.clear();
    }
}

void Qwen4expEvictor::stats(Qwen4expEvictStats* out) const {
    if (out == nullptr) return;
    Impl& im = *impl_;
    Qwen4expEvictStats s = im.counters;
    s.pinned_checkpoints = 0;
    s.unreferenced_checkpoints = 0;
    for (const auto& kv : im.ledger) {
        if (kv.second.pins > 0) {
            ++s.pinned_checkpoints;
        } else {
            ++s.unreferenced_checkpoints;
        }
    }
    s.pressure_degraded = im.degraded;
    *out = s;
}

void Qwen4expEvictor::watermark(Qwen4expWatermarkEntry* out) const {
    if (out == nullptr) return;
    Impl& im = *impl_;
    Qwen4expWatermarkEntry w;
    Qwen4expPrefixStats ps;
    im.index->stats(&ps);
    const rt::BufferStats bs = im.pool->stats();
    w.checkpoints = ps.checkpoints;
    w.checkpoint_snapshot_bytes = ps.checkpoint_snapshot_bytes;
    w.checkpoint_page_refs = ps.checkpoint_page_refs;
    w.checkpoint_page_bytes = ps.checkpoint_page_bytes;
    w.checkpoint_total_bytes = ps.checkpoint_snapshot_bytes + ps.checkpoint_page_bytes;
    if (ps.checkpoints > 0) {
        w.per_checkpoint_snapshot_bytes = ps.checkpoint_snapshot_bytes / ps.checkpoints;
        w.per_checkpoint_page_refs = ps.checkpoint_page_refs / ps.checkpoints;
    }
    for (const auto& kv : im.ledger) {
        if (kv.second.pins > 0) {
            ++w.pinned_checkpoints;
        } else {
            ++w.unreferenced_checkpoints;
        }
    }
    w.nodes = ps.nodes;
    w.trees = ps.fingerprint_trees;
    w.domains = ps.domains;
    w.pool_live_bytes = bs.liveBytes;
    w.pool_peak_bytes = bs.peakBytes;
    w.pool_idle_bytes = bs.idleBytes;
    w.quota_bytes = im.config.quota_bytes;
    *out = w;
}

}  // namespace engine
