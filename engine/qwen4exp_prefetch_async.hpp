// engine/qwen4exp_prefetch_async.hpp —— 批5：VF02 异步预取/分波接真实执行路径。
//
// 权威：architecture.md §9.3（异步预取：本波计算时读下一波；预取不可用先封旧请求，
// 撤销未领取或等旧读真实返回，确认无旧写/无在途绑定才原槽同步补读）、§9.4（分波：
// 按位置顺序贪心切波、并集 ≤ C；双缓冲 C=⌊N/2⌋，本波用一半、下一波读进另一半）、
// §10（数值顺序不变：只改「什么时候读、每批带哪些位置」）、§11（故障回退）。
//
// 本头是 header-only 的引擎侧真实读取器（固定 1 个读线程 + 有界队列 + 每请求终态），
// 被 engine/qwen4exp_moe.cpp 的槽位分派路径直接使用（不新增链接单元，避免动 ~30 个
// 构建目标）。线程只做「取请求、读、校验、标记、通知」：不占用槽位、不改槽位表、
// 不碰 GPU（§7.5）；槽位表的改只由执行线程做（assign/release/setSlotLoad）。
//
// 默认关（QWEN4EXP_VF02_PREFETCH 未设 = 0）：调用方不进异步分支，走批4 同步槽位分派
// （逐位不变）。开启后：
//   - 读请求经有界队列交给固定读线程；队满/入队超时/读线程退出 → 该专家没有旧写，
//     执行线程原槽同步补读（safe reread，记原因/计数）；
//   - 等待就绪超时且请求已被领取（在途读未停）→ 无法确认旧写停止 → 隔离计费、零重写
//     （不原槽补读、不用其字节），等旧读真实返回后迟到写只回收一次，返回错误；
//   - 校验损坏不掩盖：不走预取回退、不重读，按存储失败返回。
#ifndef ENGINE_QWEN4EXP_PREFETCH_ASYNC_HPP
#define ENGINE_QWEN4EXP_PREFETCH_ASYNC_HPP

#include "qwen4exp_storage.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace engine {

// ---------------------------------------------------------------------------
// 分波（VF01/VF02 衔接；纯函数，确定性）
// ---------------------------------------------------------------------------
//
// 一波 = 连续的一段位置（token），其路由专家并集大小 ≤ capacity。同一份路由必得同一组
// 波（§9.4「同一份路由必得同一组波」）。波内 expert 按首次出现次序、route_slots 按
// 原序（与 moe_experts 的「按层内专家分组后按原序还原」一致，不引入排序）。
struct PrefetchWave {
    std::vector<std::uint32_t> experts;    // 本波专家（去重、首次出现次序）
    std::vector<std::size_t> route_slots;  // 本波包含的路由槽位下标（t*n_used+k，升序）
};

// capacity ≥ 1。若单个位置的唯一专家数已 > capacity（容量 < top-k），贪心无法成波 →
// 退化为「唯一专家按容量切块」（与批3 的「唯一专家 > 槽数分波」同形，仅改同时驻留
// 哪些专家），*used_fallback = true。
inline std::vector<PrefetchWave> planPrefetchWaves(const std::uint32_t* ids,
                                                   std::size_t tokens, std::size_t n_used,
                                                   std::uint32_t n_expert,
                                                   std::size_t capacity,
                                                   bool* used_fallback = nullptr) {
    if (used_fallback != nullptr) *used_fallback = false;
    std::vector<PrefetchWave> waves;
    if (ids == nullptr || tokens == 0 || n_used == 0 || capacity == 0) return waves;
    const std::size_t total = tokens * n_used;
    auto validId = [&](std::uint32_t e) { return e < n_expert; };

    // 先看单位置并集是否超过容量。
    bool singleTooBig = false;
    for (std::size_t t = 0; t < tokens && !singleTooBig; ++t) {
        std::vector<std::uint32_t> uniq;
        for (std::size_t k = 0; k < n_used; ++k) {
            const std::uint32_t e = ids[t * n_used + k];
            if (!validId(e)) continue;
            if (std::find(uniq.begin(), uniq.end(), e) == uniq.end()) uniq.push_back(e);
        }
        if (uniq.size() > capacity) singleTooBig = true;
    }

    if (!singleTooBig) {
        // 按位置顺序贪心切波：当前波并集 + 本位置并集 ≤ capacity 则并入，否则开新波。
        PrefetchWave cur;
        for (std::size_t t = 0; t < tokens; ++t) {
            std::vector<std::uint32_t> posUniq;
            for (std::size_t k = 0; k < n_used; ++k) {
                const std::uint32_t e = ids[t * n_used + k];
                if (!validId(e)) continue;
                if (std::find(posUniq.begin(), posUniq.end(), e) == posUniq.end())
                    posUniq.push_back(e);
            }
            bool fits = cur.experts.size() + posUniq.size() <= capacity;
            std::size_t newCount = 0;
            for (std::uint32_t e : posUniq) {
                if (std::find(cur.experts.begin(), cur.experts.end(), e) == cur.experts.end())
                    ++newCount;
            }
            fits = cur.experts.size() + newCount <= capacity;
            if (!fits && !cur.experts.empty()) {
                waves.push_back(cur);
                cur = PrefetchWave{};
            }
            for (std::size_t k = 0; k < n_used; ++k) {
                const std::uint32_t e = ids[t * n_used + k];
                if (!validId(e)) continue;
                if (std::find(cur.experts.begin(), cur.experts.end(), e) == cur.experts.end())
                    cur.experts.push_back(e);
                cur.route_slots.push_back(t * n_used + k);
            }
        }
        if (!cur.experts.empty()) waves.push_back(cur);
        return waves;
    }

    // 退化：唯一专家按容量切块（route_slots 按原序分配到其专家所在块）。
    if (used_fallback != nullptr) *used_fallback = true;
    std::vector<std::uint32_t> uniq;
    for (std::size_t s = 0; s < total; ++s) {
        const std::uint32_t e = ids[s];
        if (!validId(e)) continue;
        if (std::find(uniq.begin(), uniq.end(), e) == uniq.end()) uniq.push_back(e);
    }
    for (std::size_t w0 = 0; w0 < uniq.size(); w0 += capacity) {
        const std::size_t w1 = std::min(uniq.size(), w0 + capacity);
        PrefetchWave w;
        for (std::size_t i = w0; i < w1; ++i) w.experts.push_back(uniq[i]);
        for (std::size_t s = 0; s < total; ++s) {
            const std::uint32_t e = ids[s];
            if (std::find(w.experts.begin(), w.experts.end(), e) != w.experts.end())
                w.route_slots.push_back(s);
        }
        if (!w.experts.empty()) waves.push_back(std::move(w));
    }
    return waves;
}

// ---------------------------------------------------------------------------
// 配置（env）与测试注入钩子
// ---------------------------------------------------------------------------

struct PrefetchAsyncConfig {
    std::size_t queue_capacity = 0;       // QWEN4EXP_VF02_QUEUE_CAP；0 = 取波容量
    std::size_t wave_capacity = 0;        // QWEN4EXP_VF02_WAVE_CAP；0 = 自动（N/2 双缓冲或 N）
    std::uint64_t wait_timeout_ms = 60000;  // QWEN4EXP_VF02_WAIT_MS（等待就绪超时）
    std::uint64_t enqueue_timeout_ms = 0;   // QWEN4EXP_VF02_ENQ_MS（入队超时；0 = 队满即拒）
};

inline std::uint64_t prefetchAsyncEnvU64(const char* name, std::uint64_t def) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return def;
    return static_cast<std::uint64_t>(parsed);
}

inline PrefetchAsyncConfig prefetchAsyncConfigFromEnv() {
    PrefetchAsyncConfig c;
    c.queue_capacity = static_cast<std::size_t>(prefetchAsyncEnvU64("QWEN4EXP_VF02_QUEUE_CAP", 0));
    c.wave_capacity = static_cast<std::size_t>(prefetchAsyncEnvU64("QWEN4EXP_VF02_WAVE_CAP", 0));
    c.wait_timeout_ms = prefetchAsyncEnvU64("QWEN4EXP_VF02_WAIT_MS", 60000);
    c.enqueue_timeout_ms = prefetchAsyncEnvU64("QWEN4EXP_VF02_ENQ_MS", 0);
    return c;
}

// 测试注入（不设 = 生产行为；每次 dispatch 入口读一次快照）。
struct PrefetchTestHooks {
    std::uint32_t reader_exit_after_jobs = 0;  // >0：读线程领取满 N 个作业后退出（未领取的置孤儿）
    std::uint32_t slow_expert = 0xFFFFFFFFu;   // 匹配此专家号的作业读前延迟
    std::uint32_t slow_delay_ms = 0;
    std::uint32_t slow_skip_matches = 0;       // 跳过前 K 个匹配（只慢后面的）
};

inline std::mutex& prefetchHooksMutex() {
    static std::mutex m;
    return m;
}
inline PrefetchTestHooks& prefetchHooksStorage() {
    static PrefetchTestHooks h;
    return h;
}
inline void setPrefetchTestHooks(const PrefetchTestHooks& hooks) {
    std::lock_guard<std::mutex> lk(prefetchHooksMutex());
    prefetchHooksStorage() = hooks;
}
inline PrefetchTestHooks prefetchTestHooksSnapshot() {
    std::lock_guard<std::mutex> lk(prefetchHooksMutex());
    return prefetchHooksStorage();
}

// ---------------------------------------------------------------------------
// 异步读请求与终态
// ---------------------------------------------------------------------------

struct PrefetchJobSpec {
    int layer = 0;
    std::uint32_t expert = 0;
    int slot_index = 0;
    std::uint8_t* dst[3] = {nullptr, nullptr, nullptr};
    std::uint64_t cap[3] = {0, 0, 0};
};

struct PrefetchJobOutcome {
    bool ok = false;
    bool corrupt = false;
    StorageReadResult rr;
    int fail_seg = -1;
};

enum class PrefetchSubmitStatus : std::uint8_t { Accepted, QueueFull, Timeout, ReaderExited };
enum class PrefetchCancelStatus : std::uint8_t {
    Revoked,          // 未领取，已从队列撤销（无旧写）
    Orphaned,         // 读线程已退出、该请求永不执行（无旧写）
    AlreadyClaimed,   // 已被领取/在途（旧读未停，不可撤销）
    AlreadyDone,      // 已有终态结果（可直接取）
    NotFound,
};
enum class PrefetchJobState : std::uint8_t { Queued, Reading, Done, Cancelled, Orphaned, AbandonedDone };

inline const char* prefetchSubmitStatusName(PrefetchSubmitStatus s) {
    switch (s) {
        case PrefetchSubmitStatus::Accepted: return "accepted";
        case PrefetchSubmitStatus::QueueFull: return "prefetch_queue_full";
        case PrefetchSubmitStatus::Timeout: return "prefetch_enqueue_timeout";
        case PrefetchSubmitStatus::ReaderExited: return "prefetch_reader_exited";
    }
    return "prefetch_unknown";
}

// 读线程 + 有界队列 + 计数。每请求终态只写一次；迟到写（请求被隔离放弃后读才返回）
// 只计数并回收一次，不触发补读/重提。
class PrefetchReader {
  public:
    PrefetchReader(OverMemStorage* storage, std::size_t capacity)
        : storage_(storage), capacity_(capacity == 0 ? 1 : capacity),
          hooks_(prefetchTestHooksSnapshot()) {}
    ~PrefetchReader() { shutdown(); }
    PrefetchReader(const PrefetchReader&) = delete;
    PrefetchReader& operator=(const PrefetchReader&) = delete;

    void start() { thread_ = std::thread([this] { run(); }); }

    PrefetchSubmitStatus submit(const PrefetchJobSpec& spec, std::uint64_t* out_id,
                                std::uint64_t enqueue_timeout_ms = 0) {
        std::unique_lock<std::mutex> lk(mu_);
        if (reader_exited_ || stop_) return PrefetchSubmitStatus::ReaderExited;
        if (queue_.size() >= capacity_) {
            if (enqueue_timeout_ms == 0) {
                ++queue_full_;
                return PrefetchSubmitStatus::QueueFull;
            }
            const bool got = cv_.wait_for(lk, std::chrono::milliseconds(enqueue_timeout_ms),
                                          [&] {
                                              return queue_.size() < capacity_ ||
                                                     reader_exited_ || stop_;
                                          });
            if (reader_exited_ || stop_) return PrefetchSubmitStatus::ReaderExited;
            if (!got || queue_.size() >= capacity_) {
                ++queue_full_;
                ++enqueue_timeouts_;
                return PrefetchSubmitStatus::Timeout;
            }
        }
        const std::uint64_t id = next_id_++;
        JobRecord rec;
        rec.spec = spec;
        rec.state = PrefetchJobState::Queued;
        recs_[id] = rec;
        queue_.push_back(id);
        if (queue_.size() > queue_depth_max_) queue_depth_max_ = queue_.size();
        ++submitted_;
        if (out_id != nullptr) *out_id = id;
        cv_.notify_all();
        return PrefetchSubmitStatus::Accepted;
    }

    // 等某请求终态（Done/Cancelled/Orphaned/AbandonedDone）；超时返回 false。Done 时把
    // 结果写到 out（只消费一次；重复调用返回同一结果，不重复计数）。
    bool waitFor(std::uint64_t id, std::uint64_t timeout_ms, PrefetchJobOutcome* out) {
        std::unique_lock<std::mutex> lk(mu_);
        auto it = recs_.find(id);
        if (it == recs_.end()) return false;
        const bool reached = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
            const PrefetchJobState s = recs_[id].state;
            return s != PrefetchJobState::Queued && s != PrefetchJobState::Reading;
        });
        JobRecord& r = recs_[id];
        if (!reached) return false;
        if (r.state == PrefetchJobState::Done || r.state == PrefetchJobState::AbandonedDone) {
            if (out != nullptr) *out = r.outcome;
            r.consumed = true;
            return true;
        }
        return false;
    }

    PrefetchJobState jobState(std::uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = recs_.find(id);
        if (it == recs_.end()) return PrefetchJobState::Orphaned;
        return it->second.state;
    }

    // 撤销旧请求：未领取 → 从队列移除（Revoked）；读线程已退出留下的孤儿 → Orphaned
    // （永不执行，无旧写）；已领取（在途）→ AlreadyClaimed（等旧读真实返回）。
    PrefetchCancelStatus cancel(std::uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = recs_.find(id);
        if (it == recs_.end()) return PrefetchCancelStatus::NotFound;
        JobRecord& r = it->second;
        switch (r.state) {
            case PrefetchJobState::Queued: {
                auto pit = std::find(queue_.begin(), queue_.end(), id);
                if (pit != queue_.end()) queue_.erase(pit);
                r.state = PrefetchJobState::Cancelled;
                ++cancelled_;
                cv_.notify_all();
                return PrefetchCancelStatus::Revoked;
            }
            case PrefetchJobState::Orphaned:
                return PrefetchCancelStatus::Orphaned;
            case PrefetchJobState::Reading:
                return PrefetchCancelStatus::AlreadyClaimed;
            case PrefetchJobState::Done:
            case PrefetchJobState::AbandonedDone:
                return PrefetchCancelStatus::AlreadyDone;
            case PrefetchJobState::Cancelled:
                return PrefetchCancelStatus::Orphaned;
        }
        return PrefetchCancelStatus::NotFound;
    }

    // 隔离放弃：请求已被领取（在途）→ 标 abandoned（读回来后只计迟到写+回收一次，不再
    // 被消费/使用）；未领取 → 直接撤销（返回 Revoked，调用方转为安全同步补读）。
    PrefetchCancelStatus markAbandoned(std::uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = recs_.find(id);
        if (it == recs_.end()) return PrefetchCancelStatus::NotFound;
        JobRecord& r = it->second;
        switch (r.state) {
            case PrefetchJobState::Queued: {
                auto pit = std::find(queue_.begin(), queue_.end(), id);
                if (pit != queue_.end()) queue_.erase(pit);
                r.state = PrefetchJobState::Cancelled;
                ++cancelled_;
                cv_.notify_all();
                return PrefetchCancelStatus::Revoked;
            }
            case PrefetchJobState::Orphaned:
                return PrefetchCancelStatus::Orphaned;
            case PrefetchJobState::Reading:
                r.abandoned = true;
                return PrefetchCancelStatus::AlreadyClaimed;
            case PrefetchJobState::Done:
            case PrefetchJobState::AbandonedDone:
                return PrefetchCancelStatus::AlreadyDone;
            case PrefetchJobState::Cancelled:
                return PrefetchCancelStatus::Orphaned;
        }
        return PrefetchCancelStatus::NotFound;
    }

    // 关闭：拒绝新提交；锁内撤销未领取请求（计入 cancelled）；等在途读真实返回后再
    // join（§7.6：确认读线程退出再 join；正在执行的读仍持有目标，必须等其返回）。
    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (joined_) return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            for (const std::uint64_t id : queue_) {
                JobRecord& r = recs_[id];
                if (r.state == PrefetchJobState::Queued) {
                    r.state = PrefetchJobState::Cancelled;
                    ++cancelled_;
                }
            }
            queue_.clear();
            cv_.notify_all();
        }
        if (thread_.joinable()) thread_.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            joined_ = true;
        }
    }

    bool readerExited() {
        std::lock_guard<std::mutex> lk(mu_);
        return reader_exited_;
    }

    std::uint64_t submittedCount() { std::lock_guard<std::mutex> lk(mu_); return submitted_; }
    std::uint64_t claimedCount() { std::lock_guard<std::mutex> lk(mu_); return claimed_; }
    std::uint64_t completedOkCount() { std::lock_guard<std::mutex> lk(mu_); return completed_ok_; }
    std::uint64_t completedFailCount() { std::lock_guard<std::mutex> lk(mu_); return completed_fail_; }
    std::uint64_t cancelledCount() { std::lock_guard<std::mutex> lk(mu_); return cancelled_; }
    std::uint64_t orphanedCount() { std::lock_guard<std::mutex> lk(mu_); return orphaned_; }
    std::uint64_t lateWriteCount() { std::lock_guard<std::mutex> lk(mu_); return late_writes_; }
    std::uint64_t reclaimedCount() { std::lock_guard<std::mutex> lk(mu_); return reclaimed_; }
    std::uint64_t readerExitCount() { std::lock_guard<std::mutex> lk(mu_); return reader_exits_; }
    std::uint64_t queueFullCount() { std::lock_guard<std::mutex> lk(mu_); return queue_full_; }
    std::uint64_t enqueueTimeoutCount() { std::lock_guard<std::mutex> lk(mu_); return enqueue_timeouts_; }
    std::uint64_t queueDepthMax() { std::lock_guard<std::mutex> lk(mu_); return queue_depth_max_; }

  private:
    struct JobRecord {
        PrefetchJobSpec spec;
        PrefetchJobState state = PrefetchJobState::Queued;
        bool abandoned = false;
        bool consumed = false;
        bool reclaimed = false;
        PrefetchJobOutcome outcome;
    };

    void run() {
        for (;;) {
            JobRecord job;
            std::uint64_t id = 0;
            std::uint32_t delay_ms = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stop_) break;
                    continue;
                }
                if (hooks_.reader_exit_after_jobs > 0 &&
                    claimed_ >= hooks_.reader_exit_after_jobs) {
                    // 模拟读线程退出：未领取的请求置孤儿（隔离，不补读），读线程退出。
                    for (const std::uint64_t oid : queue_) {
                        JobRecord& r = recs_[oid];
                        if (r.state == PrefetchJobState::Queued) {
                            r.state = PrefetchJobState::Orphaned;
                            ++orphaned_;
                        }
                    }
                    queue_.clear();
                    reader_exited_ = true;
                    ++reader_exits_;
                    cv_.notify_all();
                    break;
                }
                id = queue_.front();
                queue_.pop_front();
                JobRecord& r = recs_[id];
                if (r.state != PrefetchJobState::Queued) continue;
                r.state = PrefetchJobState::Reading;
                ++claimed_;
                job = r;
                cv_.notify_all();  // 空位已释放：唤醒可能正在等入队空位的执行线程
                if (hooks_.slow_expert == job.spec.expert && hooks_.slow_delay_ms > 0) {
                    if (slow_matches_++ >= hooks_.slow_skip_matches) {
                        delay_ms = hooks_.slow_delay_ms;
                    }
                }
            }
            if (delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }
            PrefetchJobOutcome oc;
            oc.ok = storage_->readExpertSegments(job.spec.layer, job.spec.expert, job.spec.dst,
                                                 job.spec.cap, &oc.rr, &oc.fail_seg, nullptr,
                                                 /*count_inflight=*/true);
            oc.corrupt = !oc.ok && oc.rr.kind == StorageErrorKind::ChecksumMismatch;
            {
                std::lock_guard<std::mutex> lk(mu_);
                JobRecord& r = recs_[id];
                r.outcome = oc;
                if (r.abandoned) {
                    // 迟到写：旧读在隔离放弃后才返回。只回收一次，不再输出/重提。
                    ++late_writes_;
                    if (!r.reclaimed) {
                        r.reclaimed = true;
                        ++reclaimed_;
                    }
                    r.state = PrefetchJobState::AbandonedDone;
                } else {
                    r.state = PrefetchJobState::Done;
                    if (oc.ok) ++completed_ok_;
                    else ++completed_fail_;
                }
                cv_.notify_all();
            }
        }
    }

    OverMemStorage* storage_ = nullptr;
    std::size_t capacity_ = 1;
    PrefetchTestHooks hooks_;
    std::uint32_t slow_matches_ = 0;  // 仅读线程访问（在锁内自增）

    std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
    bool stop_ = false;
    bool joined_ = false;
    bool reader_exited_ = false;
    std::uint64_t next_id_ = 1;
    std::deque<std::uint64_t> queue_;
    std::map<std::uint64_t, JobRecord> recs_;

    // 计数（锁内更新）。
    std::uint64_t submitted_ = 0;
    std::uint64_t claimed_ = 0;
    std::uint64_t completed_ok_ = 0;
    std::uint64_t completed_fail_ = 0;
    std::uint64_t cancelled_ = 0;
    std::uint64_t orphaned_ = 0;
    std::uint64_t late_writes_ = 0;
    std::uint64_t reclaimed_ = 0;
    std::uint64_t reader_exits_ = 0;
    std::uint64_t queue_full_ = 0;
    std::uint64_t enqueue_timeouts_ = 0;
    std::uint64_t queue_depth_max_ = 0;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_PREFETCH_ASYNC_HPP
