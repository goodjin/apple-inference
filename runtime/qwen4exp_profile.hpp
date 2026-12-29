// runtime/qwen4exp_profile.hpp —— v2「显式超内存 MoE」埋点（counters / timeline）。
//
// 开关（env，进程内首次调用缓存一次；关时每个埋点只做一次布尔分支）：
//   QWEN4EXP_PROFILE 未设 / "" / "0" / "false" / "off" → 关（零开销、逐位不变）
//                    "1" / "counters"                  → 轻量档：只记计数（无事件）
//                    "timeline"                        → 详细档：计数 + 时间线事件
//   QWEN4EXP_PROFILE_CAP   事件环形缓冲容量（默认 65536；满了丢最旧并计 dropped）
//   QWEN4EXP_PROFILE_RATE  高频事件采样率 1/N（默认 1 = 全记；N=4 = 每 4 条记 1 条）
//   QWEN4EXP_PROFILE_OUT   输出文件（默认 ./qwen4exp-prof.jsonl）；JSON 行：
//                          {"t_ns":<相对单调时钟>,"t_us":<微秒>,"ev":"<类型>",...}
//                          末行 ev="counters" 为计数快照。
//   "1" 同时保留 H01 runtime/profile.hpp 的原有行为（两者读同一 env，互不影响）。
//
// 口径：
//   - 时间只用 std::chrono::steady_clock（单调），相对 origin_ns()；
//   - 读字节是「按段长累加的推算值」（估算，不是硬件计数器实测）；
//   - 事件环形缓冲有界（容量 cap），内存不随运行增长；
//   - 导出失败（路径不可写）只写 stderr，不崩溃、不改主路径返回值；
//   - 本文件不改变任何算子行为与数值：关闭时所有入口立即返回。
#ifndef RT_QWEN4EXP_PROFILE_HPP
#define RT_QWEN4EXP_PROFILE_HPP

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace rt {
namespace qprof {

enum class Mode : int { Off = 0, Counters = 1, Timeline = 2 };

struct Config {
    Mode mode = Mode::Off;
    std::size_t cap = 65536;
    std::uint32_t rate = 1;
};

struct Counters {
    std::uint64_t requests_total = 0;
    std::uint64_t requests_done = 0;
    std::uint64_t requests_cancelled = 0;
    std::uint64_t requests_error = 0;
    std::uint64_t finish_length = 0;
    std::uint64_t finish_eos = 0;
    std::uint64_t finish_cancelled = 0;
    std::uint64_t finish_guard_over_budget = 0;
    std::uint64_t finish_other = 0;
    std::uint64_t request_queue_wait_ns = 0;
    std::uint64_t prefill_count = 0;
    std::uint64_t prefill_tokens_total = 0;
    std::uint64_t prefill_ns_total = 0;
    std::uint64_t decode_steps_total = 0;
    std::uint64_t decode_ns_total = 0;
    std::uint64_t batch_max = 0;

    std::uint64_t layer_calls = 0;
    std::uint64_t layer_tokens_total = 0;
    std::uint64_t routed_experts_total = 0;
    std::uint64_t distinct_experts_total = 0;
    std::uint64_t content_hits = 0;
    std::uint64_t content_misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t waves_total = 0;
    std::uint64_t slot_n_max = 0;
    std::uint64_t slot_live_max = 0;
    std::uint64_t slot_peak_max = 0;
    std::uint64_t slot_pins_max = 0;
    std::uint64_t slot_inflight_max = 0;

    // 读取/带宽（bytes 为按段长累加的推算值）
    std::uint64_t read_calls = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t read_retries = 0;
    std::uint64_t read_failures = 0;
    std::uint64_t prefetch_submitted = 0;
    std::uint64_t prefetch_settled = 0;
    std::uint64_t prefetch_fallback_sync = 0;
    std::uint64_t prefetch_queue_full = 0;
    std::uint64_t prefetch_enqueue_timeouts = 0;
    std::uint64_t prefetch_cancelled = 0;  // 含 orphaned
    std::uint64_t prefetch_orphaned = 0;
    std::uint64_t prefetch_late_writes = 0;
    std::uint64_t prefetch_reclaimed = 0;
    std::uint64_t prefetch_isolated = 0;
    std::uint64_t prefetch_queue_depth_max = 0;

    // 守卫 / 同步回退
    std::uint64_t guard_admit_calls = 0;
    std::uint64_t guard_admit_rejected = 0;
    std::uint64_t guard_pressure_calls = 0;
    std::uint64_t guard_pressure_evict = 0;
    std::uint64_t guard_pressure_shrink = 0;
    std::uint64_t guard_pressure_pause = 0;
    std::uint64_t guard_pressure_terminate = 0;
    std::uint64_t sync_fallbacks = 0;
    std::uint64_t fallback_env_sync = 0;
    std::uint64_t fallback_no_slot_pool = 0;
    std::uint64_t fallback_slot_geom = 0;
    std::uint64_t fallback_storage_not_ready = 0;
    std::uint64_t fallback_other = 0;

    // 预算/内存（引擎自报；系统采样由外部采样器做，见 v2/profile-points.md）
    std::uint64_t budget_limit = 0;
    std::uint64_t budget_w_fix = 0;
    std::uint64_t budget_s_state = 0;
    std::uint64_t budget_t_peak = 0;
    std::uint64_t budget_r_inflight = 0;
    std::uint64_t budget_p_slot = 0;
    std::uint64_t budget_n = 0;
    std::uint64_t budget_per_expert = 0;
    std::uint64_t budget_total_aligned = 0;
    std::uint64_t budget_snapshots = 0;
    std::uint64_t engine_peak_bytes = 0;

    // 提交/等待（单调时钟）
    std::uint64_t submit_calls = 0;
    std::uint64_t submit_ns = 0;
    std::uint64_t wait_calls = 0;
    std::uint64_t wait_ns = 0;
    double gpu_ns = 0.0;

    std::uint64_t events_recorded = 0;
    std::uint64_t events_dropped = 0;
};

struct Event {
    std::int64_t t_ns = 0;
    std::string ev;
    std::string fields;  // 已拼好的 JSON 字段片段（以 ',' 开头或为空）
};

namespace detail {

inline Config readConfig() {
    Config c;
    const char* v = std::getenv("QWEN4EXP_PROFILE");
    if (v != nullptr) {
        if (std::strcmp(v, "timeline") == 0) {
            c.mode = Mode::Timeline;
        } else if (std::strcmp(v, "counters") == 0 || std::strcmp(v, "1") == 0) {
            c.mode = Mode::Counters;
        }
    }
    if (const char* cv = std::getenv("QWEN4EXP_PROFILE_CAP")) {
        char* end = nullptr;
        const unsigned long long n = std::strtoull(cv, &end, 10);
        if (end != cv && *end == '\0' && n > 0) c.cap = static_cast<std::size_t>(n);
    }
    if (const char* rv = std::getenv("QWEN4EXP_PROFILE_RATE")) {
        char* end = nullptr;
        const unsigned long long n = std::strtoull(rv, &end, 10);
        if (end != rv && *end == '\0' && n > 0) c.rate = static_cast<std::uint32_t>(n);
    }
    return c;
}

inline std::mutex& mtx() {
    static std::mutex m;
    return m;
}

inline Config& cfg() {
    static Config c = readConfig();
    return c;
}

inline std::int64_t nowNsRaw() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline std::int64_t& originRef() {
    static std::int64_t t = nowNsRaw();
    return t;
}

inline Counters& countersRef() {
    static Counters c;
    return c;
}

inline std::deque<Event>& eventsRef() {
    static std::deque<Event> e;
    return e;
}

inline std::uint64_t& seqRef() {
    static std::uint64_t s = 0;
    return s;
}

inline std::string jsonEscape(const char* s) {
    std::string o;
    if (s == nullptr) return o;
    for (const char* p = s; *p != '\0'; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        switch (ch) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (ch < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
                    o += buf;
                } else {
                    o.push_back(static_cast<char>(ch));
                }
        }
    }
    return o;
}

inline void pushEventLocked(const char* ev, const std::string& fields) {
    Config& c = cfg();
    if (c.mode != Mode::Timeline) return;
    Counters& ct = countersRef();
    const std::uint64_t seq = ++seqRef();
    if (c.rate > 1 && (seq % c.rate) != 0) return;
    std::deque<Event>& evs = eventsRef();
    Event e;
    e.t_ns = nowNsRaw() - originRef();
    e.ev = ev;
    e.fields = fields;
    if (evs.size() >= c.cap) {
        evs.pop_front();
        ++ct.events_dropped;
    }
    evs.push_back(std::move(e));
    ++ct.events_recorded;
}

}  // namespace detail

inline Mode mode() { return detail::cfg().mode; }
inline bool enabled() { return detail::cfg().mode != Mode::Off; }
inline bool timeline() { return detail::cfg().mode == Mode::Timeline; }
inline std::int64_t nowNs() { return detail::nowNsRaw() - detail::originRef(); }
inline Counters counters() {
    std::lock_guard<std::mutex> lk(detail::mtx());
    return detail::countersRef();
}

// 测试用：重新读 env 并清空状态（生产路径不在运行中切换模式）。
inline void reloadForTest() {
    std::lock_guard<std::mutex> lk(detail::mtx());
    detail::cfg() = detail::readConfig();
    detail::countersRef() = Counters{};
    detail::eventsRef().clear();
    detail::originRef() = detail::nowNsRaw();
    detail::seqRef() = 0;
}

inline std::string jfU(const char* k, std::uint64_t v) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), ",\"%s\":%llu", k, static_cast<unsigned long long>(v));
    return std::string(buf);
}
inline std::string jfI(const char* k, std::int64_t v) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), ",\"%s\":%lld", k, static_cast<long long>(v));
    return std::string(buf);
}
inline std::string jfB(const char* k, bool v) {
    return std::string(",\"") + k + "\":" + (v ? "true" : "false");
}
inline std::string jfS(const char* k, const char* v) {
    return std::string(",\"") + k + "\":\"" + detail::jsonEscape(v) + "\"";
}
inline std::string jfD(const char* k, double v) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), ",\"%s\":%.3f", k, v);
    return std::string(buf);
}

// 请求 id 分配（关时返回 0，不递增）。仅 enabled 时使用。
inline std::int64_t nextRequestId() {
    if (!enabled()) return 0;
    std::lock_guard<std::mutex> lk(detail::mtx());
    return static_cast<std::int64_t>(detail::countersRef().requests_total + 1);
}

// ---- 请求级 ----
inline void noteRequestArrival(std::int64_t req, const char* kind) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    ++detail::countersRef().requests_total;
    detail::pushEventLocked("request_arrival", jfI("req", req) + jfS("kind", kind));
}
inline void noteRequestQueued(std::int64_t req, std::int64_t wait_ns) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    if (wait_ns > 0) detail::countersRef().request_queue_wait_ns += static_cast<std::uint64_t>(wait_ns);
    detail::pushEventLocked("request_queued", jfI("req", req) + jfI("wait_ns", wait_ns));
}
inline void noteCacheState(std::int64_t req, const char* state, std::uint64_t seeded) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    detail::pushEventLocked("cache_state",
                            jfI("req", req) + jfS("state", state) + jfU("seeded", seeded));
}
inline void notePrefill(std::int64_t req, std::uint64_t tokens, std::int64_t ns,
                        std::uint32_t batch, const char* cache_state) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    ++c.prefill_count;
    c.prefill_tokens_total += tokens;
    if (ns > 0) c.prefill_ns_total += static_cast<std::uint64_t>(ns);
    if (batch > c.batch_max) c.batch_max = batch;
    detail::pushEventLocked("request_prefill",
                            jfI("req", req) + jfU("tokens", tokens) + jfI("ns", ns) +
                                jfU("batch", batch) + jfS("cache_state", cache_state));
}
inline void noteDecode(std::int64_t req, std::uint64_t idx, std::int64_t compute_ns,
                       std::int64_t interval_ns, std::uint32_t batch) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    ++c.decode_steps_total;
    if (compute_ns > 0) c.decode_ns_total += static_cast<std::uint64_t>(compute_ns);
    if (batch > c.batch_max) c.batch_max = batch;
    detail::pushEventLocked("request_decode",
                            jfI("req", req) + jfU("idx", idx) + jfI("compute_ns", compute_ns) +
                                jfI("interval_ns", interval_ns) + jfU("batch", batch));
}
inline void noteRequestEnd(std::int64_t req, const char* reason, std::uint64_t tokens,
                           std::int64_t wall_ns, std::int64_t prefill_ns, std::int64_t decode_ns,
                           std::int64_t queue_ns) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    const std::string r = reason != nullptr ? reason : "";
    if (r == "length") {
        ++c.finish_length;
        ++c.requests_done;
    } else if (r == "eos") {
        ++c.finish_eos;
        ++c.requests_done;
    } else if (r == "cancelled") {
        ++c.finish_cancelled;
        ++c.requests_cancelled;
    } else if (r.find("guard") != std::string::npos || r.find("over_budget") != std::string::npos ||
               r.find("overmem") != std::string::npos) {
        ++c.finish_guard_over_budget;
        ++c.requests_error;
    } else {
        ++c.finish_other;
        ++c.requests_error;
    }
    detail::pushEventLocked("request_end",
                            jfI("req", req) + jfS("reason", r.c_str()) +
                                jfU("tokens", tokens) + jfI("wall_ns", wall_ns) +
                                jfI("prefill_ns", prefill_ns) + jfI("decode_ns", decode_ns) +
                                jfI("queue_ns", queue_ns));
}

// ---- 逐层 / 逐波 ----
struct LayerNote {
    int layer = -1;
    const char* path = "FullMemory";
    std::uint64_t tokens = 0;
    std::uint64_t routed = 0;
    std::uint64_t distinct = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t reads = 0;
    std::uint64_t retries = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t waves = 0;
    std::uint64_t slot_n = 0;
    std::uint64_t wave_c = 0;
    bool prefetch_active = false;
    bool prefetch_double = false;
    std::uint64_t prefetch_submitted = 0;
    std::uint64_t prefetch_settled = 0;
    std::uint64_t prefetch_fallback_sync = 0;
    std::uint64_t prefetch_queue_full = 0;
    std::uint64_t prefetch_enq_timeouts = 0;
    std::uint64_t prefetch_cancelled = 0;
    std::uint64_t prefetch_orphaned = 0;
    std::uint64_t prefetch_late_writes = 0;
    std::uint64_t prefetch_reclaimed = 0;
    std::uint64_t prefetch_isolated = 0;
    std::uint64_t slot_live = 0;
    std::uint64_t slot_peak = 0;
    std::uint64_t slot_pins = 0;
    std::uint64_t slot_inflight = 0;
    const char* fallback_reason = "";
};

inline void noteLayer(const LayerNote& n) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    ++c.layer_calls;
    c.layer_tokens_total += n.tokens;
    c.routed_experts_total += n.routed;
    c.distinct_experts_total += n.distinct;
    c.content_hits += n.hits;
    c.content_misses += n.misses;
    c.evictions += n.evictions;
    c.waves_total += n.waves;
    if (n.slot_n > c.slot_n_max) c.slot_n_max = n.slot_n;
    if (n.slot_live > c.slot_live_max) c.slot_live_max = n.slot_live;
    if (n.slot_peak > c.slot_peak_max) c.slot_peak_max = n.slot_peak;
    if (n.slot_pins > c.slot_pins_max) c.slot_pins_max = n.slot_pins;
    if (n.slot_inflight > c.slot_inflight_max) c.slot_inflight_max = n.slot_inflight;
    // 读取计数（read_calls/read_bytes/read_retries/read_failures）由 noteRead 逐段记账，
    // 这里不重复累加（layer 的 reads/read_bytes 只进 layer 事件）。
    c.prefetch_submitted += n.prefetch_submitted;
    c.prefetch_settled += n.prefetch_settled;
    c.prefetch_fallback_sync += n.prefetch_fallback_sync;
    c.prefetch_queue_full += n.prefetch_queue_full;
    c.prefetch_enqueue_timeouts += n.prefetch_enq_timeouts;
    c.prefetch_cancelled += n.prefetch_cancelled;
    c.prefetch_orphaned += n.prefetch_orphaned;
    c.prefetch_late_writes += n.prefetch_late_writes;
    c.prefetch_reclaimed += n.prefetch_reclaimed;
    c.prefetch_isolated += n.prefetch_isolated;
    detail::pushEventLocked(
        "layer",
        jfI("layer", n.layer) + jfS("path", n.path) + jfU("tokens", n.tokens) +
            jfU("routed", n.routed) + jfU("distinct", n.distinct) + jfU("hits", n.hits) +
            jfU("misses", n.misses) + jfU("evictions", n.evictions) + jfU("reads", n.reads) +
            jfU("retries", n.retries) + jfU("read_bytes", n.read_bytes) +
            jfU("waves", n.waves) + jfU("N", n.slot_n) + jfU("C", n.wave_c) +
            jfB("prefetch", n.prefetch_active) + jfB("double_buffer", n.prefetch_double) +
            jfU("pf_submitted", n.prefetch_submitted) + jfU("pf_settled", n.prefetch_settled) +
            jfU("pf_fallback_sync", n.prefetch_fallback_sync) +
            jfU("pf_queue_full", n.prefetch_queue_full) +
            jfU("pf_enq_timeouts", n.prefetch_enq_timeouts) +
            jfU("pf_cancelled", n.prefetch_cancelled) +
            jfU("pf_orphaned", n.prefetch_orphaned) +
            jfU("pf_late_writes", n.prefetch_late_writes) +
            jfU("pf_reclaimed", n.prefetch_reclaimed) +
            jfU("pf_isolated", n.prefetch_isolated) + jfU("slot_live", n.slot_live) +
            jfU("slot_peak", n.slot_peak) + jfU("slot_pins", n.slot_pins) +
            jfU("slot_inflight", n.slot_inflight) +
            jfS("fallback_reason", n.fallback_reason));
}

inline void noteWave(int layer, std::uint64_t wave, std::uint64_t waves, std::uint64_t experts,
                     std::uint64_t slot_n, std::uint64_t wave_c, std::int64_t compute_ns,
                     std::int64_t read_ns, std::int64_t overlap_ns, const char* mode) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    detail::pushEventLocked("wave",
                            jfI("layer", layer) + jfU("wave", wave) + jfU("waves", waves) +
                                jfU("experts", experts) + jfU("N", slot_n) + jfU("C", wave_c) +
                                jfI("compute_ns", compute_ns) + jfI("read_ns", read_ns) +
                                jfI("overlap_ns", overlap_ns) + jfS("mode", mode));
}

// 单次读取记账（由 OverMemStorage::readExpertSegments 调用；bytes 为段长推算）。
inline void noteRead(std::uint64_t bytes, bool ok, bool retried) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    ++c.read_calls;
    c.read_bytes += bytes;
    if (retried) ++c.read_retries;
    if (!ok) ++c.read_failures;
}

inline void notePrefetchQueueDepth(std::uint64_t depth) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    if (depth > c.prefetch_queue_depth_max) c.prefetch_queue_depth_max = depth;
}

// ---- 预算/内存（引擎自报）----
inline void noteBudget(std::uint64_t limit, std::uint64_t w_fix, std::uint64_t s_state,
                       std::uint64_t t_peak, std::uint64_t r_inflight, std::uint64_t p_slot,
                       std::uint64_t n, std::uint64_t per_expert,
                       std::uint64_t total_aligned, const char* source) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    c.budget_limit = limit;
    c.budget_w_fix = w_fix;
    c.budget_s_state = s_state;
    c.budget_t_peak = t_peak;
    c.budget_r_inflight = r_inflight;
    c.budget_p_slot = p_slot;
    c.budget_n = n;
    c.budget_per_expert = per_expert;
    c.budget_total_aligned = total_aligned;
    ++c.budget_snapshots;
    const std::uint64_t total = w_fix + s_state + t_peak + r_inflight + p_slot;
    if (total > c.engine_peak_bytes) c.engine_peak_bytes = total;
    detail::pushEventLocked(
        "budget",
        jfU("L", limit) + jfU("W_fix", w_fix) + jfU("S_state", s_state) + jfU("T_peak", t_peak) +
            jfU("R_inflight", r_inflight) + jfU("P_slot", p_slot) + jfU("N", n) +
            jfU("per_expert", per_expert) + jfU("total_aligned", total_aligned) +
            jfS("source", source));
}

inline void noteEnginePeak(std::uint64_t bytes) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    if (bytes > c.engine_peak_bytes) c.engine_peak_bytes = bytes;
}

// ---- 提交 / 等待（单调时钟）----
inline void noteSubmit(std::int64_t ns) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    ++c.submit_calls;
    if (ns > 0) c.submit_ns += static_cast<std::uint64_t>(ns);
    detail::pushEventLocked("submit", jfI("ns", ns));
}
inline void noteWait(std::int64_t ns, double gpu_ns) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    ++c.wait_calls;
    if (ns > 0) c.wait_ns += static_cast<std::uint64_t>(ns);
    if (gpu_ns > 0.0) c.gpu_ns += gpu_ns;
    detail::pushEventLocked("wait", jfI("ns", ns) + jfD("gpu_ns", gpu_ns));
}

// ---- 守卫 / 同步回退 ----
inline void noteGuard(const char* kind, const char* code, std::uint64_t total,
                      std::uint64_t limit, bool ok) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    if (std::strcmp(kind, "admit") == 0) {
        ++c.guard_admit_calls;
        if (!ok) ++c.guard_admit_rejected;
    } else if (std::strcmp(kind, "pressure") == 0) {
        ++c.guard_pressure_calls;
        const char* cs = code != nullptr ? code : "";
        if (std::strstr(cs, "evicted") != nullptr) ++c.guard_pressure_evict;
        if (std::strstr(cs, "shrunk") != nullptr) ++c.guard_pressure_shrink;
        if (std::strstr(cs, "paused") != nullptr) ++c.guard_pressure_pause;
        if (std::strstr(cs, "terminated") != nullptr) ++c.guard_pressure_terminate;
    }
    detail::pushEventLocked("guard", jfS("kind", kind) + jfS("code", code) +
                                         jfU("total", total) + jfU("limit", limit) +
                                         jfB("ok", ok));
}

// 同步回退（overmem 开但未走槽位分派，或预取回退同步补读）。
inline void noteFallback(int layer, const char* what, const char* reason) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(detail::mtx());
    Counters& c = detail::countersRef();
    ++c.sync_fallbacks;
    if (std::strcmp(reason, "sync_env") == 0) ++c.fallback_env_sync;
    else if (std::strcmp(reason, "no_slot_pool") == 0) ++c.fallback_no_slot_pool;
    else if (std::strcmp(reason, "slot_geom_incomplete") == 0) ++c.fallback_slot_geom;
    else if (std::strcmp(reason, "storage_not_ready") == 0) ++c.fallback_storage_not_ready;
    else ++c.fallback_other;
    detail::pushEventLocked("fallback", jfI("layer", layer) + jfS("what", what) +
                                            jfS("reason", reason));
}

// ---- 导出 ----
inline bool dumpNow(const char* path_override = nullptr) {
    if (!enabled()) return false;
    const char* path = path_override;
    if (path == nullptr || path[0] == '\0') path = std::getenv("QWEN4EXP_PROFILE_OUT");
    if (path == nullptr || path[0] == '\0') path = "qwen4exp-prof.jsonl";
    std::FILE* f = std::fopen(path, "wb");
    if (f == nullptr) {
        std::fprintf(stderr, "qwen4exp profile: 无法写 %s\n", path);
        return false;
    }
    std::lock_guard<std::mutex> lk(detail::mtx());
    const std::int64_t t = detail::nowNsRaw() - detail::originRef();
    for (const Event& e : detail::eventsRef()) {
        std::fprintf(f, "{\"t_ns\":%lld,\"t_us\":%.3f,\"ev\":\"%s\"%s}\n",
                     static_cast<long long>(e.t_ns), static_cast<double>(e.t_ns) / 1000.0,
                     e.ev.c_str(), e.fields.c_str());
    }
    const Counters& c = detail::countersRef();
    std::fprintf(f,
                 "{\"t_ns\":%lld,\"t_us\":%.3f,\"ev\":\"counters\","
                 "\"requests_total\":%llu,\"requests_done\":%llu,\"requests_cancelled\":%llu,"
                 "\"requests_error\":%llu,\"finish_length\":%llu,\"finish_eos\":%llu,"
                 "\"finish_cancelled\":%llu,\"finish_guard_over_budget\":%llu,"
                 "\"finish_other\":%llu,\"request_queue_wait_ns\":%llu,"
                 "\"prefill_count\":%llu,\"prefill_tokens_total\":%llu,"
                 "\"prefill_ns_total\":%llu,\"decode_steps_total\":%llu,"
                 "\"decode_ns_total\":%llu,\"batch_max\":%llu,"
                 "\"layer_calls\":%llu,\"layer_tokens_total\":%llu,"
                 "\"routed_experts_total\":%llu,\"distinct_experts_total\":%llu,"
                 "\"content_hits\":%llu,\"content_misses\":%llu,\"evictions\":%llu,"
                 "\"waves_total\":%llu,\"slot_n_max\":%llu,\"slot_live_max\":%llu,"
                 "\"slot_peak_max\":%llu,\"slot_pins_max\":%llu,\"slot_inflight_max\":%llu,"
                 "\"read_calls\":%llu,\"read_bytes\":%llu,\"read_retries\":%llu,"
                 "\"read_failures\":%llu,\"prefetch_submitted\":%llu,"
                 "\"prefetch_settled\":%llu,\"prefetch_fallback_sync\":%llu,"
                 "\"prefetch_queue_full\":%llu,\"prefetch_enqueue_timeouts\":%llu,"
                 "\"prefetch_cancelled\":%llu,\"prefetch_orphaned\":%llu,"
                 "\"prefetch_late_writes\":%llu,\"prefetch_reclaimed\":%llu,"
                 "\"prefetch_isolated\":%llu,\"prefetch_queue_depth_max\":%llu,"
                 "\"guard_admit_calls\":%llu,\"guard_admit_rejected\":%llu,"
                 "\"guard_pressure_calls\":%llu,\"guard_pressure_evict\":%llu,"
                 "\"guard_pressure_shrink\":%llu,\"guard_pressure_pause\":%llu,"
                 "\"guard_pressure_terminate\":%llu,\"sync_fallbacks\":%llu,"
                 "\"fallback_env_sync\":%llu,\"fallback_no_slot_pool\":%llu,"
                 "\"fallback_slot_geom\":%llu,\"fallback_storage_not_ready\":%llu,"
                 "\"fallback_other\":%llu,\"budget_limit\":%llu,\"budget_w_fix\":%llu,"
                 "\"budget_s_state\":%llu,\"budget_t_peak\":%llu,"
                 "\"budget_r_inflight\":%llu,\"budget_p_slot\":%llu,\"budget_n\":%llu,"
                 "\"budget_per_expert\":%llu,\"budget_total_aligned\":%llu,"
                 "\"budget_snapshots\":%llu,\"engine_peak_bytes\":%llu,"
                 "\"submit_calls\":%llu,\"submit_ns\":%llu,\"wait_calls\":%llu,"
                 "\"wait_ns\":%llu,\"gpu_ns\":%.3f,\"events_recorded\":%llu,"
                 "\"events_dropped\":%llu}\n",
                 static_cast<long long>(t), static_cast<double>(t) / 1000.0,
                 static_cast<unsigned long long>(c.requests_total),
                 static_cast<unsigned long long>(c.requests_done),
                 static_cast<unsigned long long>(c.requests_cancelled),
                 static_cast<unsigned long long>(c.requests_error),
                 static_cast<unsigned long long>(c.finish_length),
                 static_cast<unsigned long long>(c.finish_eos),
                 static_cast<unsigned long long>(c.finish_cancelled),
                 static_cast<unsigned long long>(c.finish_guard_over_budget),
                 static_cast<unsigned long long>(c.finish_other),
                 static_cast<unsigned long long>(c.request_queue_wait_ns),
                 static_cast<unsigned long long>(c.prefill_count),
                 static_cast<unsigned long long>(c.prefill_tokens_total),
                 static_cast<unsigned long long>(c.prefill_ns_total),
                 static_cast<unsigned long long>(c.decode_steps_total),
                 static_cast<unsigned long long>(c.decode_ns_total),
                 static_cast<unsigned long long>(c.batch_max),
                 static_cast<unsigned long long>(c.layer_calls),
                 static_cast<unsigned long long>(c.layer_tokens_total),
                 static_cast<unsigned long long>(c.routed_experts_total),
                 static_cast<unsigned long long>(c.distinct_experts_total),
                 static_cast<unsigned long long>(c.content_hits),
                 static_cast<unsigned long long>(c.content_misses),
                 static_cast<unsigned long long>(c.evictions),
                 static_cast<unsigned long long>(c.waves_total),
                 static_cast<unsigned long long>(c.slot_n_max),
                 static_cast<unsigned long long>(c.slot_live_max),
                 static_cast<unsigned long long>(c.slot_peak_max),
                 static_cast<unsigned long long>(c.slot_pins_max),
                 static_cast<unsigned long long>(c.slot_inflight_max),
                 static_cast<unsigned long long>(c.read_calls),
                 static_cast<unsigned long long>(c.read_bytes),
                 static_cast<unsigned long long>(c.read_retries),
                 static_cast<unsigned long long>(c.read_failures),
                 static_cast<unsigned long long>(c.prefetch_submitted),
                 static_cast<unsigned long long>(c.prefetch_settled),
                 static_cast<unsigned long long>(c.prefetch_fallback_sync),
                 static_cast<unsigned long long>(c.prefetch_queue_full),
                 static_cast<unsigned long long>(c.prefetch_enqueue_timeouts),
                 static_cast<unsigned long long>(c.prefetch_cancelled),
                 static_cast<unsigned long long>(c.prefetch_orphaned),
                 static_cast<unsigned long long>(c.prefetch_late_writes),
                 static_cast<unsigned long long>(c.prefetch_reclaimed),
                 static_cast<unsigned long long>(c.prefetch_isolated),
                 static_cast<unsigned long long>(c.prefetch_queue_depth_max),
                 static_cast<unsigned long long>(c.guard_admit_calls),
                 static_cast<unsigned long long>(c.guard_admit_rejected),
                 static_cast<unsigned long long>(c.guard_pressure_calls),
                 static_cast<unsigned long long>(c.guard_pressure_evict),
                 static_cast<unsigned long long>(c.guard_pressure_shrink),
                 static_cast<unsigned long long>(c.guard_pressure_pause),
                 static_cast<unsigned long long>(c.guard_pressure_terminate),
                 static_cast<unsigned long long>(c.sync_fallbacks),
                 static_cast<unsigned long long>(c.fallback_env_sync),
                 static_cast<unsigned long long>(c.fallback_no_slot_pool),
                 static_cast<unsigned long long>(c.fallback_slot_geom),
                 static_cast<unsigned long long>(c.fallback_storage_not_ready),
                 static_cast<unsigned long long>(c.fallback_other),
                 static_cast<unsigned long long>(c.budget_limit),
                 static_cast<unsigned long long>(c.budget_w_fix),
                 static_cast<unsigned long long>(c.budget_s_state),
                 static_cast<unsigned long long>(c.budget_t_peak),
                 static_cast<unsigned long long>(c.budget_r_inflight),
                 static_cast<unsigned long long>(c.budget_p_slot),
                 static_cast<unsigned long long>(c.budget_n),
                 static_cast<unsigned long long>(c.budget_per_expert),
                 static_cast<unsigned long long>(c.budget_total_aligned),
                 static_cast<unsigned long long>(c.budget_snapshots),
                 static_cast<unsigned long long>(c.engine_peak_bytes),
                 static_cast<unsigned long long>(c.submit_calls),
                 static_cast<unsigned long long>(c.submit_ns),
                 static_cast<unsigned long long>(c.wait_calls),
                 static_cast<unsigned long long>(c.wait_ns), c.gpu_ns,
                 static_cast<unsigned long long>(c.events_recorded),
                 static_cast<unsigned long long>(c.events_dropped));
    std::fclose(f);
    return true;
}

struct AutoDump {
    AutoDump() {
        if (enabled()) (void)detail::originRef();
    }
    ~AutoDump() { (void)dumpNow(); }
    AutoDump(const AutoDump&) = delete;
    AutoDump& operator=(const AutoDump&) = delete;
};

}  // namespace qprof
}  // namespace rt

#endif  // RT_QWEN4EXP_PROFILE_HPP
