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
#include "force_baseline.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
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

// 快照 body 头固定字节数：4×u32 + 9×u64（含 checkpoint_id / tokens_digest）+ 4×u32。
constexpr std::size_t kSnapshotBodyHeaderBytes = 16 + 72 + 16;
constexpr std::uint32_t kSnapshotVersion = 2;
const char kSnapshotMagic[8] = {'Q', '4', 'S', 'N', 'A', 'P', '0', '1'};

// 被驱逐前缀摘要账本上限（J06 三态观测：有界，超出丢最旧）。
constexpr std::size_t kEvictedPrefixDigestCap = 4096;

// 快照文件名身份（B1）：snap_<domain_hash16>_cp<checkpoint_id>_L<position>_<xxh64>.q4snap。
struct SnapshotNameIdentity {
    bool parsed = false;
    std::uint64_t domain_hash = 0;
    std::uint64_t checkpoint_id = 0;
    std::uint32_t position = 0;
    std::uint64_t content_hash = 0;
};

int hexDigit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool parseHex16(const std::string& s, std::size_t off, std::uint64_t& out) {
    if (off + 16 > s.size()) return false;
    std::uint64_t r = 0;
    for (std::size_t i = 0; i < 16; ++i) {
        const int d = hexDigit(s[off + i]);
        if (d < 0) return false;
        r = (r << 4) | static_cast<std::uint64_t>(d);
    }
    out = r;
    return true;
}

bool parseDec(const std::string& s, std::size_t& off, std::uint64_t& out) {
    std::size_t digits = 0;
    std::uint64_t v = 0;
    while (off < s.size() && s[off] >= '0' && s[off] <= '9') {
        v = v * 10 + static_cast<std::uint64_t>(s[off] - '0');
        ++off;
        ++digits;
    }
    out = v;
    return digits > 0;
}

SnapshotNameIdentity parseSnapshotName(const std::string& path) {
    SnapshotNameIdentity out;
    const std::string base = std::filesystem::path(path).filename().string();
    const std::string suffix = ".q4snap";
    // 最小长度：snap_(5) + 16 + _cp(3) + 1 + _L(2) + 1 + _ + 16 + .q4snap(7)
    if (base.size() < 5 + 16 + 3 + 1 + 2 + 1 + 1 + 16 + suffix.size()) return out;
    if (base.compare(0, 5, "snap_") != 0) return out;
    if (base.compare(base.size() - suffix.size(), suffix.size(), suffix) != 0) return out;
    std::size_t off = 5;
    std::uint64_t dom = 0;
    if (!parseHex16(base, off, dom)) return out;
    off += 16;
    if (base.compare(off, 3, "_cp") != 0) return out;
    off += 3;
    std::uint64_t id = 0;
    if (!parseDec(base, off, id)) return out;
    if (off + 2 > base.size() || base[off] != '_' || base[off + 1] != 'L') return out;
    off += 2;
    std::uint64_t pos = 0;
    if (!parseDec(base, off, pos)) return out;
    if (off >= base.size() || base[off] != '_') return out;
    ++off;
    std::uint64_t h = 0;
    if (!parseHex16(base, off, h)) return out;
    if (off + 16 + suffix.size() != base.size()) return out;
    out.parsed = true;
    out.domain_hash = dom;
    out.checkpoint_id = id;
    out.position = static_cast<std::uint32_t>(pos);
    out.content_hash = h;
    return out;
}

std::uint64_t snapshotTokensDigest(const std::int32_t* tokens, std::uint32_t count) {
    if (tokens == nullptr || count == 0) return 0;
    return xxhash64(reinterpret_cast<const std::uint8_t*>(tokens),
                    static_cast<std::size_t>(count) * sizeof(std::int32_t));
}

// N4：单 evictor 所有者注册表（index → evictor）。函数局部静态避免初始化顺序问题；
// 单写者口径下无需锁。
std::map<const void*, const void*>& evictorOwnerRegistry() {
    static std::map<const void*, const void*> reg;
    return reg;
}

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
    // N4：单 evictor 契约 + 不变量自检。
    bool owner_ok = false;
    std::string last_violation;
    // J06 三态观测：被驱逐前缀摘要账本 (domain, xxhash64(tokens[0,L))) → L（有界）。
    std::map<std::pair<std::string, std::uint64_t>, std::uint32_t> evicted_prefixes;
    std::deque<std::pair<std::string, std::uint64_t>> evicted_order;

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

    // ---- N4：单 evictor / 单写者运行期自检 ----
    bool checkInvariants(std::string* why) const {
        auto fail = [&](const std::string& m) {
            if (why != nullptr) *why = m;
            return false;
        };
        if (!evict_on) return true;  // J03 关：不挂观察者、不记账，无可断言
        const auto& reg = evictorOwnerRegistry();
        auto oit = reg.find(index);
        if (!owner_ok || oit == reg.end() || oit->second != this) {
            return fail("单 evictor 契约被违反：索引所有者不是本对象（同一索引同时只应挂一个 evictor）");
        }
        if (ledger.size() != static_cast<std::size_t>(index->checkpoint_count())) {
            return fail("账本与索引检查点集合不一致（ledger=" + std::to_string(ledger.size()) +
                        " index=" + std::to_string(index->checkpoint_count()) + "）");
        }
        for (const auto& kv : ledger) {
            Qwen4expCheckpointView v;
            if (!index->checkpoint_view(kv.first, &v)) {
                return fail("账本条目在索引中不存在 id=" + std::to_string(kv.first));
            }
        }
        if (current_checkpoint != 0 && ledger.find(current_checkpoint) == ledger.end()) {
            return fail("current_checkpoint 不在账本内 id=" + std::to_string(current_checkpoint));
        }
        for (std::size_t i = 0; i < written_files.size(); ++i) {
            for (std::size_t j = i + 1; j < written_files.size(); ++j) {
                if (written_files[i] == written_files[j]) return fail("written_files 有重复路径");
            }
        }
        return true;
    }

    // 修改操作入口的统一守卫：不变量失败 → 计数 + 记原因 + debug 断言 + 拒绝本次操作。
    bool guardInvariants(const char* op) {
        std::string why;
        if (checkInvariants(&why)) return true;
        ++counters.invariant_violations;
        last_violation = std::string(op) + ": " + why;
#ifndef NDEBUG
        std::fprintf(stderr, "[qwen4exp_evict] invariant violation at %s: %s\n", op, why.c_str());
        assert(false && "J03 evictor invariant violated");
#else
        (void)op;
#endif
        return false;
    }

    // ---- J06 三态观测：被驱逐前缀摘要账本 ----
    void recordEvictedPrefix(const std::string& domain, std::uint64_t digest,
                             std::uint32_t position) {
        if (domain.empty() || digest == 0 || position == 0) return;
        const std::pair<std::string, std::uint64_t> key{domain, digest};
        if (evicted_prefixes.find(key) != evicted_prefixes.end()) return;
        evicted_prefixes[key] = position;
        evicted_order.push_back(key);
        while (evicted_prefixes.size() > kEvictedPrefixDigestCap && !evicted_order.empty()) {
            const auto oldest = evicted_order.front();
            evicted_order.pop_front();
            evicted_prefixes.erase(oldest);
        }
        counters.evicted_prefix_digests_tracked = evicted_prefixes.size();
    }

    // 该请求的前缀是否曾被 J03 驱逐（同域 + 同 tokens[0,L) 摘要；L ≤ prompt_tokens）。
    bool prefixWasEvicted(const std::string& domain, const std::int32_t* prompt,
                          std::uint32_t promptTokens) const {
        if (prompt == nullptr || promptTokens == 0) return false;
        for (const auto& kv : evicted_prefixes) {
            if (kv.first.first != domain) continue;
            const std::uint32_t L = kv.second;
            if (L == 0 || L > promptTokens) continue;
            if (snapshotTokensDigest(prompt, L) == kv.first.second) return true;
        }
        return false;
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
        std::uint64_t tokensDigest = 0;
        std::string domain;
        std::uint32_t evictedPosition = 0;
        if (index->checkpoint_view(id, &v)) {
            snap = v.snap_bytes;
            onlyPages = v.page_bytes_only_checkpoint;
            domain = v.fp.domain;
            evictedPosition = v.position;
            if (v.tokens != nullptr) tokensDigest = snapshotTokensDigest(v.tokens->data(), v.position);
        }
        bool removed = false;
        HybridStatus st = index->remove_checkpoint(id, &removed);
        if (!st.ok() || !removed) return false;
        // J06 观测：记住被驱逐前缀的摘要与位置（之后未命中同域同前缀 → 判「被驱后重算」）。
        recordEvictedPrefix(domain, tokensDigest, evictedPosition);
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
        if (!guardInvariants("register_checkpoint")) {
            return capacity("evictor",
                            "evictor 不变量被破坏（单写者/单 evictor 契约）：拒收本次 register"
                            "（本次不登记、非错误；调用方回退无前缀模式全量算）",
                            task);
        }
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
        const std::uint64_t tokensDigest = snapshotTokensDigest(v.tokens->data(), v.position);
        const std::uint64_t domainHash =
            fnv1a64(reinterpret_cast<const std::uint8_t*>(v.fp.domain.data()), v.fp.domain.size());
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
        putU64(body, v.id);            // B1 身份：checkpoint_id
        putU64(body, tokensDigest);    // B1 身份：tokens[0,L) 摘要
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
        // 文件名身份（B1）：domain 哈希 + checkpoint_id + position + 内容哈希。
        char name[128];
        std::snprintf(name, sizeof(name), "snap_%016llx_cp%llu_L%u_%016llx.q4snap",
                      static_cast<unsigned long long>(domainHash),
                      static_cast<unsigned long long>(v.id), static_cast<unsigned>(v.position),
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
        li.checkpoint_id = v.id;
        li.tokens_digest = tokensDigest;
        li.domain = v.fp.domain;
        if (info != nullptr) *info = li;
        return okStatus(task);
    }

    // 快照文件解析结果（parseSnapshot 输出；load / probe 共用）。
    struct SnapshotHeader {
        std::uint32_t headerBytes = 0;
        std::uint64_t payloadLen = 0;
        std::uint64_t h1 = 0;
        std::uint64_t h2 = 0;
        std::size_t bodyOff = 0;
        std::size_t bodyLen = 0;
        std::uint32_t position = 0;
        std::uint32_t maxCtx = 0;
        std::uint32_t pageTokens = 0;
        std::uint32_t nLayer = 0;
        std::uint64_t kvPageBytes = 0;
        std::uint64_t idxPageBytes = 0;
        std::uint64_t blobBytes = 0;
        std::uint64_t ssmBytes = 0;
        std::uint64_t convBytes = 0;
        std::uint64_t histBytes = 0;
        std::uint64_t precision = 0;
        std::uint64_t checkpointId = 0;
        std::uint64_t tokensDigest = 0;
        std::uint32_t domainLen = 0;
        std::uint32_t modelLen = 0;
        std::uint32_t templLen = 0;
        std::uint32_t nAttn = 0;
        std::string domain;
        std::string model;
        std::string templ;
    };

    // 只读解析 + 完整性校验 + 身份绑定（B1）。返回 false 时 why 说明原因；identityMismatch
    // 标出「文件自洽但身份不符」（与损坏同一兜底，但单独计数）。不删文件、不分配会话。
    bool parseSnapshot(const std::vector<std::uint8_t>& file, const std::string& path,
                       const Qwen4expSnapshotIdentity* expected, SnapshotHeader& h,
                       std::string& why, bool& identityMismatch) const {
        identityMismatch = false;
        auto fail = [&](const std::string& m) {
            why = m;
            return false;
        };
        auto failIdentity = [&](const std::string& m) {
            why = m;
            identityMismatch = true;
            return false;
        };
        if (file.size() < 24 + 16) return fail("文件过短");
        if (std::memcmp(file.data(), kSnapshotMagic, 8) != 0) return fail("魔数不符");
        const std::uint32_t version = read32le(file.data() + 8);
        if (version != kSnapshotVersion) return fail("版本不支持");
        h.headerBytes = read32le(file.data() + 12);
        h.payloadLen = read64le(file.data() + 16);
        h.bodyOff = 24;
        h.bodyLen = file.size() - 24 - 16;
        if (static_cast<std::size_t>(h.headerBytes) > h.bodyLen) return fail("header_bytes 越界");
        if (h.bodyLen - h.headerBytes != h.payloadLen) return fail("payload 长度不符");
        h.h1 = read64le(file.data() + 24 + h.bodyLen);
        h.h2 = read64le(file.data() + 24 + h.bodyLen + 8);
        const std::uint8_t* b = file.data() + h.bodyOff;
        if (xxhash64(b, h.bodyLen) != h.h1 || fnv1a64(b, h.bodyLen) != h.h2) {
            return fail("双哈希校验失败");
        }
        if (h.bodyLen < kSnapshotBodyHeaderBytes) return fail("body 过短");
        std::size_t off = 0;
        h.position = read32le(b + off); off += 4;
        h.maxCtx = read32le(b + off); off += 4;
        h.pageTokens = read32le(b + off); off += 4;
        h.nLayer = read32le(b + off); off += 4;
        h.kvPageBytes = read64le(b + off); off += 8;
        h.idxPageBytes = read64le(b + off); off += 8;
        h.blobBytes = read64le(b + off); off += 8;
        h.ssmBytes = read64le(b + off); off += 8;
        h.convBytes = read64le(b + off); off += 8;
        h.histBytes = read64le(b + off); off += 8;
        h.precision = read64le(b + off); off += 8;
        h.checkpointId = read64le(b + off); off += 8;
        h.tokensDigest = read64le(b + off); off += 8;
        h.domainLen = read32le(b + off); off += 4;
        h.modelLen = read32le(b + off); off += 4;
        h.templLen = read32le(b + off); off += 4;
        h.nAttn = read32le(b + off); off += 4;
        if (off != kSnapshotBodyHeaderBytes) return fail("头字段长度不符");
        if (h.position == 0 || (h.position % kQwen4expPrefixBlockTokens) != 0) {
            return fail("position 非法");
        }
        if (h.pageTokens == 0 || h.blobBytes != h.ssmBytes + h.convBytes + h.histBytes) {
            return fail("布局字段非法");
        }
        const std::uint64_t strTotal =
            static_cast<std::uint64_t>(h.domainLen) + h.modelLen + h.templLen;
        if (strTotal > h.bodyLen || off + strTotal > h.bodyLen) return fail("字符串长度越界");
        if (h.headerBytes != kSnapshotBodyHeaderBytes + strTotal) {
            return fail("header_bytes 与字段不一致");
        }
        const std::uint32_t nPages = (h.position + h.pageTokens - 1) / h.pageTokens;
        const std::uint64_t expectPayload =
            static_cast<std::uint64_t>(h.position) * 4 +
            static_cast<std::uint64_t>(h.nLayer) * 3 + h.blobBytes +
            static_cast<std::uint64_t>(h.nAttn) * nPages * (h.kvPageBytes + h.idxPageBytes);
        if (expectPayload != h.payloadLen) return fail("payload 长度与字段不一致");
        if (h.headerBytes + expectPayload != h.bodyLen) return fail("body 长度不符");
        h.domain.assign(reinterpret_cast<const char*>(b + off), h.domainLen);
        off += h.domainLen;
        h.model.assign(reinterpret_cast<const char*>(b + off), h.modelLen);
        off += h.modelLen;
        h.templ.assign(reinterpret_cast<const char*>(b + off), h.templLen);
        off += h.templLen;
        const std::uint8_t* tokensPtr = b + h.headerBytes;
        // tokens_digest 自洽：body 内 tokens[0,L) 的摘要必须等于头字段。
        if (snapshotTokensDigest(reinterpret_cast<const std::int32_t*>(tokensPtr), h.position) !=
            h.tokensDigest) {
            return fail("tokens_digest 与 tokens 不一致");
        }
        // ① 文件名身份（B1）：标准命名文件编码的 (domain 哈希 / checkpoint_id / position /
        //    内容哈希) 必须与 body 身份一致（防同名覆盖 / 碰撞覆盖后拿错检查点的快照）。
        const SnapshotNameIdentity nm = parseSnapshotName(path);
        if (nm.parsed) {
            const std::uint64_t domainHash = fnv1a64(
                reinterpret_cast<const std::uint8_t*>(h.domain.data()), h.domain.size());
            if (nm.domain_hash != domainHash || nm.checkpoint_id != h.checkpointId ||
                nm.position != h.position || nm.content_hash != h.h1) {
                return failIdentity("文件名身份与文件内容不符（domain_hash/cp/L/hash 不一致）");
            }
        }
        // ② expected 身份（B1）：逐项比对「文件 == 请求的检查点」。
        if (expected != nullptr) {
            if (expected->checkpoint_id != 0 && h.checkpointId != expected->checkpoint_id) {
                return failIdentity("checkpoint_id 不符");
            }
            if (h.domain != expected->domain) return failIdentity("domain 不符");
            if (h.model != expected->model) return failIdentity("model 不符");
            if (h.templ != expected->templ) return failIdentity("templ 不符");
            if (h.precision != expected->precision) return failIdentity("precision 不符");
            if (expected->position != 0 && h.position != expected->position) {
                return failIdentity("position 不符");
            }
            if (expected->tokens_digest != 0 && h.tokensDigest != expected->tokens_digest) {
                return failIdentity("tokens_digest 不符（前缀内容不同）");
            }
        }
        return true;
    }

    HybridStatus loadSnapshot(const Qwen4expPlan& plan, const std::string& path,
                              std::uint32_t max_ctx, Qwen4expSession& out,
                              Qwen4expSnapshotLoadInfo* info,
                              const Qwen4expSnapshotIdentity* expected, std::string_view task) {
        Qwen4expSnapshotLoadInfo li;
        if (info != nullptr) *info = li;
        auto finish = [&](HybridStatus st, const Qwen4expSnapshotLoadInfo& x) {
            if (info != nullptr) *info = x;
            return st;
        };
        if (expected != nullptr &&
            (expected->domain.empty() || expected->model.empty() || expected->templ.empty())) {
            return finish(invalidArg("expected", "expected 身份必须给 domain/model/templ", task), li);
        }
        std::vector<std::uint8_t> file;
        if (path.empty() || !readWholeFile(path, file)) {
            li.reason = "快照文件不存在或读失败";
            return finish(ioError("snapshot", "快照文件读取失败: " + path, task), li);
        }
        li.file_bytes = file.size();
        auto corrupt = [&](const std::string& why, bool identityMismatch) -> HybridStatus {
            li.corrupt = true;
            li.identity_mismatch = identityMismatch;
            li.reason = why;
            std::error_code ec;
            li.discarded = std::filesystem::remove(path, ec) && !ec;
            ++counters.snapshots_corrupt;
            if (identityMismatch) ++counters.snapshots_identity_rejected;
            return finish(ioError("snapshot",
                                  std::string(identityMismatch ? "快照身份不符（" : "快照损坏（") + why +
                                      "）：已丢弃，调用方从零重算",
                                  task),
                          li);
        };
        SnapshotHeader h;
        std::string why;
        bool identityMismatch = false;
        if (!parseSnapshot(file, path, expected, h, why, identityMismatch)) {
            return corrupt(why, identityMismatch);
        }
        li.hash1 = h.h1;
        li.hash2 = h.h2;
        li.payload_bytes = h.payloadLen;
        li.position = h.position;
        li.checkpoint_id = h.checkpointId;
        li.tokens_digest = h.tokensDigest;
        li.domain = h.domain;
        if (h.maxCtx != max_ctx) return corrupt("max_ctx 不匹配", false);
        if (h.position > max_ctx) return corrupt("position 非法", false);
        if (h.nLayer == 0 || static_cast<int>(h.nLayer) != plan.layer_count() ||
            static_cast<int>(h.nAttn) != plan.count_kind(Qwen4expLayerKind::Attn)) {
            return corrupt("plan 层数/层型不匹配", false);
        }
        const std::uint32_t position = h.position;
        const std::uint32_t pageTokens = h.pageTokens;
        const std::uint32_t nLayer = h.nLayer;
        const std::uint64_t kvPageBytes = h.kvPageBytes;
        const std::uint64_t idxPageBytes = h.idxPageBytes;
        const std::uint64_t blobBytes = h.blobBytes;
        const std::uint32_t nPages = (position + pageTokens - 1) / pageTokens;
        const std::uint8_t* b = file.data() + h.bodyOff;
        const std::size_t bodyLen = h.bodyLen;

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
            return corrupt("快照布局与当前会话不匹配（page_tokens/页字节/层数）", false);
        }
        const std::uint8_t* payload = b + h.headerBytes;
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
            return corrupt("页区长度与预期不符", false);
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
                return corrupt("快照 blob 字节与布局不符", false);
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

    // 只读探针（B1，prompt 反查接口预留）：完整性 + 文件名身份 + expected 身份；不删文件、
    // 不分配会话。返回 true 表示可安全交给 load_snapshot(expected)。
    bool probeSnapshot(const std::string& path, const Qwen4expSnapshotIdentity* expected,
                       Qwen4expSnapshotLoadInfo* info) const {
        Qwen4expSnapshotLoadInfo li;
        if (info != nullptr) *info = li;
        auto finish = [&](bool okv) {
            if (info != nullptr) *info = li;
            return okv;
        };
        if (expected != nullptr &&
            (expected->domain.empty() || expected->model.empty() || expected->templ.empty())) {
            li.reason = "expected 身份必须给 domain/model/templ";
            return finish(false);
        }
        std::vector<std::uint8_t> file;
        if (path.empty() || !readWholeFile(path, file)) {
            li.reason = "快照文件不存在或读失败";
            return finish(false);
        }
        li.file_bytes = file.size();
        SnapshotHeader h;
        std::string why;
        bool identityMismatch = false;
        if (!parseSnapshot(file, path, expected, h, why, identityMismatch)) {
            li.corrupt = true;
            li.identity_mismatch = identityMismatch;
            li.reason = why;
            return finish(false);
        }
        li.loaded = true;  // 语义：完整性与身份均通过（探针不加载会话）
        li.position = h.position;
        li.checkpoint_id = h.checkpointId;
        li.tokens_digest = h.tokensDigest;
        li.domain = h.domain;
        li.hash1 = h.h1;
        li.hash2 = h.h2;
        li.payload_bytes = h.payloadLen;
        return finish(true);
    }
};

// ---------------------------------------------------------------------------
// 快照哈希辅助（测试/诊断）
// ---------------------------------------------------------------------------

std::uint64_t qwen4exp_snapshot_hash_xxh64(const void* data, std::size_t len) {
    return xxhash64(static_cast<const std::uint8_t*>(data), len);
}

std::uint64_t qwen4exp_snapshot_hash_fnv1a64(const void* data, std::size_t len) {
    return fnv1a64(static_cast<const std::uint8_t*>(data), len);
}

// ---------------------------------------------------------------------------
// Qwen4expEvictor 公共接口
// ---------------------------------------------------------------------------

Qwen4expEvictor::Qwen4expEvictor(rt::BufferPool& pool, Qwen4expPrefixIndex& index)
    : impl_(std::make_unique<Impl>()) {
    Impl& im = *impl_;
    im.pool = &pool;
    im.index = &index;
    im.evict_on = !rt::forceBaselineEnabled() && envSwitch("QWEN4EXP_J03_EVICT");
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
        // N4：单 evictor 运行期断言——同一索引已有 evictor 所有者时，本对象保持惰性
        // （不挂观察者、不接管账本），记违规计数，修改操作被 guardInvariants 拒绝。
        auto& reg = evictorOwnerRegistry();
        auto oit = reg.find(&index);
        if (oit != reg.end() && oit->second != &im) {
            im.owner_ok = false;
            ++im.counters.single_evictor_violations;
            im.last_violation = "单 evictor 契约被违反：索引已有 evictor 所有者，本对象保持惰性";
        } else {
            reg[&index] = &im;
            im.owner_ok = true;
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
}

Qwen4expEvictor::~Qwen4expEvictor() {
    if (!impl_) return;
    if (impl_->hooks_attached) {
        impl_->index->set_hooks(Qwen4expPrefixHooks{});
        impl_->hooks_attached = false;
    }
    if (impl_->owner_ok) {
        auto& reg = evictorOwnerRegistry();
        auto it = reg.find(impl_->index);
        if (it != reg.end() && it->second == impl_.get()) reg.erase(it);
        impl_->owner_ok = false;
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
    if (!im.guardInvariants("pin_checkpoint")) return;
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
    if (im.evict_on && !im.guardInvariants("unpin_checkpoint")) return;
    auto it = im.ledger.find(checkpoint_id);
    if (it == im.ledger.end()) return;
    if (it->second.pins > 0) --it->second.pins;
    // 不刷新 LRU 使用时刻：LRU = 登记/续起/重新 pin 的时刻（解引用不代表被再次使用）。
}

void Qwen4expEvictor::set_current_checkpoint(std::uint64_t checkpoint_id) {
    Impl& im = *impl_;
    if (im.evict_on && !im.guardInvariants("set_current_checkpoint")) return;
    im.current_checkpoint = checkpoint_id;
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
    if (!im.guardInvariants("evict_unreferenced")) return sum;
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
    if (!im.guardInvariants("evict_checkpoint")) return false;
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
    if (st.ok()) {
        // J06 观测（逐请求三态）：命中检查点续起 / 被驱后重算 / 新算。
        ++im.counters.requests_total;
        if (pr.lookup.hit && pr.lookup.checkpoint_id != 0) {
            local.outcome = Qwen4expRequestOutcome::ResumedFromCheckpoint;
            ++im.counters.requests_resumed_checkpoint;
            im.counters.requests_seeded_tokens_total += pr.seeded_tokens;
            if (im.evict_on) {
                pin_checkpoint(pr.lookup.checkpoint_id);
                local.pinned = true;
                local.pinned_checkpoint_id = pr.lookup.checkpoint_id;
            }
        } else if (im.prefixWasEvicted(fp.domain, prompt_ids, prompt_tokens)) {
            local.outcome = Qwen4expRequestOutcome::RecomputedAfterEviction;
            ++im.counters.requests_recomputed_after_eviction;
        } else {
            local.outcome = Qwen4expRequestOutcome::ComputedNew;
            ++im.counters.requests_computed_new;
        }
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
    if (!im.guardInvariants("evaluate_pressure")) {
        Qwen4expPressureResult r;
        r.evaluated = false;
        return r;
    }
    return im.applyPressure(im.pool->stats().liveBytes, im.config.quota_bytes, true);
}

Qwen4expPressureResult Qwen4expEvictor::apply_pressure(std::uint64_t live_bytes,
                                                       std::uint64_t quota_bytes) {
    Impl& im = *impl_;
    if (im.pressure_on && !im.guardInvariants("apply_pressure")) {
        Qwen4expPressureResult r;
        r.evaluated = false;
        return r;
    }
    return im.applyPressure(live_bytes, quota_bytes, false);
}

bool Qwen4expEvictor::pressure_degraded() const { return impl_->degraded; }

Qwen4expPrefixShrinkStats Qwen4expEvictor::shrink_orphans() {
    Impl& im = *impl_;
    if (im.evict_on && !im.guardInvariants("shrink_orphans")) return Qwen4expPrefixShrinkStats{};
    return im.shrinkOrphans();
}

bool Qwen4expEvictor::check_invariants(std::string* why) const {
    std::string local;
    const bool okv = impl_->checkInvariants(&local);
    if (why != nullptr) *why = okv ? std::string() : local;
    return okv;
}

HybridStatus Qwen4expEvictor::save_snapshot(std::uint64_t checkpoint_id, bool public_prefix_declared,
                                            Qwen4expSnapshotInfo* info, std::string_view task) {
    Impl& im = *impl_;
    if (im.evict_on && !im.guardInvariants("save_snapshot")) {
        return invalidArg("evictor", "evictor 不变量被破坏（单写者/单 evictor 契约）：拒绝落盘", task);
    }
    return im.saveSnapshot(checkpoint_id, public_prefix_declared, info, task);
}

HybridStatus Qwen4expEvictor::load_snapshot(const Qwen4expPlan& plan, const std::string& path,
                                            std::uint32_t max_ctx, Qwen4expSession& out,
                                            Qwen4expSnapshotLoadInfo* info,
                                            const Qwen4expSnapshotIdentity* expected,
                                            std::string_view task) {
    return impl_->loadSnapshot(plan, path, max_ctx, out, info, expected, task);
}

Qwen4expSnapshotIdentity Qwen4expEvictor::make_snapshot_identity(
    const Qwen4expPrefixFingerprint& fp, std::uint32_t position, const std::int32_t* tokens,
    std::uint32_t tokens_count, std::uint64_t checkpoint_id) {
    Qwen4expSnapshotIdentity id;
    id.checkpoint_id = checkpoint_id;
    id.domain = fp.domain;
    id.model = fp.model;
    id.templ = fp.templ;
    id.precision = fp.precision;
    id.position = position;
    id.tokens_digest = snapshotTokensDigest(tokens, tokens_count);
    return id;
}

bool Qwen4expEvictor::snapshot_identity(std::uint64_t checkpoint_id,
                                        Qwen4expSnapshotIdentity* out) const {
    if (out == nullptr) return false;
    Qwen4expCheckpointView v;
    if (!impl_->index->checkpoint_view(checkpoint_id, &v)) return false;
    Qwen4expSnapshotIdentity id;
    id.checkpoint_id = v.id;
    id.domain = v.fp.domain;
    id.model = v.fp.model;
    id.templ = v.fp.templ;
    id.precision = v.fp.precision;
    id.position = v.position;
    if (v.tokens != nullptr) id.tokens_digest = snapshotTokensDigest(v.tokens->data(), v.position);
    *out = id;
    return true;
}

bool Qwen4expEvictor::probe_snapshot(const std::string& path,
                                     const Qwen4expSnapshotIdentity* expected,
                                     Qwen4expSnapshotLoadInfo* info) const {
    return impl_->probeSnapshot(path, expected, info);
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
