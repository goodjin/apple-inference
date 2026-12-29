// engine/qwen4exp_scheduler.cpp —— J04a/J04b/J04c：调度器实现（策略 + 同模型分批 +
// 预填分块 + 观测）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §5（并发模型/策略/公平性口径）。
// 块本身的执行在 engine/qwen4exp.cpp 的 qwen4exp_run_block（一次 append 调用，内部
// submitAndWait 同步）；数值语义与 generate_qwen4exp 直通路径逐位一致（同一 appendCore）。
//
// J04c 预填分块（env QWEN4EXP_PREFILL_CHUNK，默认 0 = 整段一块 = J04a 现状）：长 prompt
// 按块切分逐块 append，中间块跑完只推进 prompt_offset 并回就绪队列尾（块间可切换会话），
// 不消费 logits；末块末行 logits 预测第一个生成 token。块日志带 start_ns/elapsed_ns。
// J04bc 组合口径（分块 × 策略）：中间预填块回队走 J04b 的 pushReady——本块已按出队时
// wait_blocks 计入 pass 增量（pass 累计保留、不重置），回队把 ready_since 重置为当前
// 逻辑时钟（clock 已含本块）并重发入队序号；weighted/aging 按块粒度记账（不区分块大小）。
//
// J04b 策略（env QWEN4EXP_SCHED_POLICY = rr | weighted | aging，默认 rr = J04a 现状）：
//   - rr       ：就绪队列 FIFO（J04a 原样：pickNext = 队首出队）。
//   - weighted ：加权虚拟轮转（stride/pass 记账）。每个 job 有 pass（虚拟时间）；
//                pickNext 选 pass 最小者（pass 相同按入队序号 FIFO）；每跑一块
//                pass += kPassUnit / weight（整数除法，至少 1）。weight=2 vs 1 → 2:1。
//                新 job 的 pass 起点 = 当前虚拟时间（ready 非空取就绪队列最小 pass，
//                否则取上次调度 job 的 pass），迟到者不会因 pass=0 而独占。
//   - aging    ：加权 + 老化。有效权重 = weight × (1 + 就绪等待块数)，等待越久 pass 增长
//                越慢（越快被选中）；pass 相同先比等待块数（等得久的优先）再比入队序号。
//                长会话带权重时短会话等待有更紧的界（防饿死）。
// 同模型分批（三策略都生效）：pickNext 优先「当前模型」（上一块执行的模型）的就绪
// job；当前模型没有就绪 job 才切换模型（model_switches 计数）。单模型/默认 model=0
// 下与 J04a 完全同序。
// 观测：block_log 每条含 model / first_block / wait_blocks（首块 wait_blocks = 排队
// TTFT 的块数口径）；wait_blocks = 出队时逻辑时钟 − ready_since（逻辑时钟 = 已执行
// 块数，含失败块；执行中不计等待）。
//
// 每 job 的状态机（与 generate_qwen4exp 的直通循环逐点对应）：
//   1) 预填块：run_block(PrefillChunk, prompt_ids + prompt_offset, n)，其中
//      n = min(chunk_tokens, prompt_tokens - prompt_offset)（chunk_tokens==0 时
//      n = prompt_tokens - prompt_offset，即 J04a 整段一块）。每块跑完 prompt_offset
//      推进 n。J04c：中间预填块（prompt_offset < prompt_tokens）只推进 offset、回
//      就绪队列尾（块间可切换会话），不消费 logits；最后一块的末行 logits 预测位置
//      prompt_tokens 的 token。
//   2) 块后处理（每块跑完都做，顺序与直通循环的「循环顶」一致）：取消检查
//      （cancel_requested 或 should_cancel）→ 若取消：finish "cancelled"（本块
//      logits 不消费、不再输出；块内 append 已写入的状态不回退）；中间预填块 →
//      回队尾；若 tokens.size() >= max_tokens（max_tokens==0 的空循环口径）：
//      finish "length"；否则消费本块 logits 末行（行 n-1：预填块 = 本块最后一个
//      prompt token、decode 块 = 行 0）：collect_logits 时存 step_logits → argmax →
//      eos → finish "eos"；否则 push token → 达 max_tokens → finish "length"；
//      否则 pending_token = tok、回就绪队列尾（下一块为 decode 块）。
//   3) decode 块：run_block(DecodeStep, &pending_token, 1) → 同上块后处理。
//
// 取消口径（找茬 B1 修复后，与直通 generate 同序）：取消只在「块跑完、消费 logits
// 之前」查一次（= 直通循环顶 should_cancel 的检查点：上一块 append 之后、消费本步
// logits 之前）。**不做「出队后跑块前」的取消跳过**——那样会少 append 一个已输出
// token（position/tokens_seen 比直通少 1）。因此取消置位时若会话在就绪队列等待，
// 它的下一块照常执行（只把上一个已输出 token 追加进状态、不产出新输出），随后在
// 消费该块 logits 前停：可见输出不增，会话终态（position = prompt + 已输出数、
// tokens_seen = prompt + 已输出 token）与直通路径在同一检查点取消时逐位一致。
// chunk>0 时每个预填块完成后各检查一次：中间预填块后命中即停，终态推广为
// position = 已追加 prompt 前缀 + 已输出数、tokens_seen = prompt 前缀 + 已输出 token，
// 剩余 prompt 块不再追加（J04c 口径；J04bc 用例覆盖跨线程 request_cancel × 分块）。
#include "qwen4exp_scheduler.hpp"
#include "qwen4exp_profile.hpp"
#include "force_baseline.hpp"
#include "qwen4exp_guard.hpp"  // VG01 统一预算守卫（准入侧；env QWEN4EXP_GUARD 默认 0 = 关）
#include "qwen4exp_overmem.hpp"  // --overmem-budget → 守卫 B_cap 接缝（overmem_cli_budget）

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <utility>

namespace engine {
namespace {

HybridStatus okStatus(std::string_view task) {
    HybridStatus st;
    st.task = std::string(task);
    return st;
}

HybridStatus invalidArg(const std::string& object, std::string message, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::InvalidArgument;
    st.stage = "engine";
    st.object = object;
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

HybridStatus capacity(const std::string& object, std::string message, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::CapacityExceeded;
    st.stage = "engine";
    st.object = object;
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

// VG01 预算守卫入参（env QWEN4EXP_GUARD_M_AVAIL / _H / _B_CAP，十进制字节 int64）。
// 未设/空/解析失败 → 返回 def（守卫缺省保守默认）。仅用于开态守卫入参，off 路径不读。
long long guardEnvLL(const char* name, long long def) {
    if (const char* env = std::getenv(name)) {
        if (env[0] == '\0') return def;
        try {
            std::size_t idx = 0;
            long long v = std::stoll(env, &idx);
            if (idx == std::char_traits<char>::length(env)) return v;
        } catch (...) {
            return def;
        }
    }
    return def;
}

// 虚拟轮转的 pass 单位（weighted/aging）：pass += kPassUnit / 有效权重。
constexpr std::uint64_t kPassUnit = 1ull << 20;

// argmax：严格大于才替换 → 并列取最小 id（与 generate_qwen4exp 的 argmaxRow 逐字一致）。
std::int32_t argmaxRow(const float* row, std::uint32_t vocab) {
    std::int32_t best = 0;
    float bestV = row[0];
    for (std::uint32_t i = 1; i < vocab; ++i) {
        if (row[i] > bestV) {
            bestV = row[i];
            best = static_cast<std::int32_t>(i);
        }
    }
    return best;
}

}  // namespace

HybridStatus qwen4exp_scheduler_enabled(bool* out, std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    bool on = false;
    if (rt::forceBaselineEnabled()) {
        *out = false;  // K04 强制基线：调度器关闭
        return okStatus(task);
    }
    if (const char* env = std::getenv("QWEN4EXP_SCHEDULER")) {
        if (env[0] == '\0' || std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
            std::strcmp(env, "off") == 0) {
            on = false;
        } else if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
                   std::strcmp(env, "on") == 0) {
            on = true;
        } else {
            return invalidArg("QWEN4EXP_SCHEDULER", "QWEN4EXP_SCHEDULER 非法值（应为 0 或 1）",
                              task);
        }
    }
    *out = on;
    return okStatus(task);
}

const char* to_string(Qwen4expSchedPolicy policy) {
    switch (policy) {
        case Qwen4expSchedPolicy::RoundRobin:
            return "rr";
        case Qwen4expSchedPolicy::Weighted:
            return "weighted";
        case Qwen4expSchedPolicy::Aging:
            return "aging";
    }
    return "unknown";
}

HybridStatus qwen4exp_sched_policy_from_env(Qwen4expSchedPolicy* out, std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    Qwen4expSchedPolicy p = Qwen4expSchedPolicy::RoundRobin;
    if (const char* env = std::getenv("QWEN4EXP_SCHED_POLICY")) {
        if (env[0] == '\0' || std::strcmp(env, "rr") == 0) {
            p = Qwen4expSchedPolicy::RoundRobin;
        } else if (std::strcmp(env, "weighted") == 0) {
            p = Qwen4expSchedPolicy::Weighted;
        } else if (std::strcmp(env, "aging") == 0) {
            p = Qwen4expSchedPolicy::Aging;
        } else {
            return invalidArg("QWEN4EXP_SCHED_POLICY",
                              "QWEN4EXP_SCHED_POLICY 非法值（应为 rr/weighted/aging）", task);
        }
    }
    *out = p;
    return okStatus(task);
}

HybridStatus qwen4exp_prefill_chunk_size(std::uint32_t* out, std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    std::uint32_t chunk = 0;
    if (const char* env = rt::forceBaselineEnabled() ? nullptr : std::getenv("QWEN4EXP_PREFILL_CHUNK")) {
        if (env[0] != '\0') {
            std::uint64_t v = 0;
            for (const char* p = env; *p != '\0'; ++p) {
                if (*p < '0' || *p > '9') {
                    return invalidArg("QWEN4EXP_PREFILL_CHUNK",
                                      "QWEN4EXP_PREFILL_CHUNK 非法值（应为 0 或 4 的正整数倍）",
                                      task);
                }
                v = v * 10 + static_cast<std::uint64_t>(*p - '0');
                if (v > 0xFFFFFFFFull) {
                    return invalidArg("QWEN4EXP_PREFILL_CHUNK",
                                      "QWEN4EXP_PREFILL_CHUNK 超出 u32 范围", task);
                }
            }
            // 对齐口径写死：0 = 整段一块；>0 必须为 4 的倍数（QSA compress_ratio=4 /
            // 页对齐约束），1/3/5/6/... 等非 4 倍数一律拒收（不静默对齐）。
            if ((v % 4u) != 0u) {
                return invalidArg("QWEN4EXP_PREFILL_CHUNK",
                                  "QWEN4EXP_PREFILL_CHUNK 必须为 4 的倍数（QSA/页 4 行对齐）",
                                  task);
            }
            chunk = static_cast<std::uint32_t>(v);
        }
    }
    *out = chunk;
    return okStatus(task);
}

const char* to_string(Qwen4expSchedState state) {
    switch (state) {
        case Qwen4expSchedState::Queued:
            return "queued";
        case Qwen4expSchedState::Done:
            return "done";
        case Qwen4expSchedState::Cancelled:
            return "cancelled";
        case Qwen4expSchedState::Failed:
            return "failed";
    }
    return "unknown";
}

struct Qwen4expScheduler::Impl {
    rt::PipelineCache& cache;
    rt::QueueSet& queues;
    rt::BufferPool& pool;
    const Qwen4expPlan& plan;
    const Qwen4expWeights& weights;
    Qwen4expSchedPolicy policy = Qwen4expSchedPolicy::RoundRobin;
    HybridStatus policy_status;  // env 策略解析结果（显式策略构造恒 Ok）

    struct Job {
        Qwen4expSchedJobId id = 0;
        std::int64_t prof_req = 0;  // 埋点：请求 id（0 = 未关联；serve/generate 设置）
        Qwen4expSession* session = nullptr;
        Qwen4expBlockExecutor* exec = nullptr;  // 会话级 Scratch（调度器拥有）
        std::vector<std::int32_t> prompt_ids;
        std::int32_t eos_id = -1;
        std::uint32_t max_tokens = 0;
        bool collect_logits = false;
        std::uint32_t weight = 1;  // J04b：1..kQwen4expSchedMaxWeight（rr 只接受 1）
        std::uint32_t model = 0;   // J04b：模型句柄（同模型分批；默认 0 = 单模型）
        std::function<bool()> should_cancel;
        std::atomic<bool> cancel_requested{false};
        // state 可被 request_cancel（另一线程）读取 → 原子；其余字段由调度线程独占
        // （查询类接口在调度线程/run 返回后调用）。
        std::atomic<Qwen4expSchedState> state{Qwen4expSchedState::Queued};
        // J04c 预填分块：prompt_offset = 已追加的 prompt token 数；chunk_tokens =
        // 有效块大小（0 = 整段 prompt 一块，J04a 现状）。prompt_offset 达到
        // prompt_ids.size() 后后续块为 decode 块。
        std::uint32_t prompt_offset = 0;
        std::uint32_t chunk_tokens = 0;
        std::int32_t pending_token = 0;  // 待 decode 追加的 token
        std::uint64_t blocks_run = 0;
        std::uint64_t pass = 0;          // weighted/aging：虚拟轮转 pass
        std::uint64_t ready_since = 0;   // 入队/回队时的逻辑时钟（已执行块数）
        std::uint64_t enqueue_seq = 0;   // 入队序号（pass 相同的 FIFO 破平）
        bool first_block_pending = true; // 下一块是否该 job 的首块（TTFT 观测）
        Qwen4expGenerateResult result;
        HybridStatus status;
    };

    mutable std::mutex jobs_mutex;  // 保护 jobs（request_cancel 可能来自其他线程）
    std::vector<std::unique_ptr<Job>> jobs;  // jobs[id - 1]
    std::deque<Job*> ready;                  // 就绪队列（调度线程独占）
    std::vector<Qwen4expSchedBlockLog> block_log;
    std::uint64_t clock = 0;          // 逻辑时钟 = 已执行块数（含失败块）
    std::uint64_t virtual_time = 0;   // weighted/aging：虚拟时间（上次调度 job 的 pass）
    std::uint64_t next_enqueue_seq = 0;
    std::uint64_t model_switch_count = 0;
    bool has_current_model = false;
    std::uint32_t current_model = 0;

    Impl(rt::PipelineCache& c, rt::QueueSet& q, rt::BufferPool& p, const Qwen4expPlan& pl,
         const Qwen4expWeights& w)
        : cache(c), queues(q), pool(p), plan(pl), weights(w) {
        policy_status = okStatus("j04.scheduler");
    }

    ~Impl() {
        for (auto& jp : jobs) {
            if (jp && jp->exec != nullptr) {
                qwen4exp_block_executor_release(pool, &jp->exec);
            }
        }
    }

    // 调用方须持有 jobs_mutex。
    Job* findJobLocked(Qwen4expSchedJobId id) {
        if (id == 0 || id > jobs.size()) return nullptr;
        return jobs[id - 1].get();
    }
    const Job* findJobLocked(Qwen4expSchedJobId id) const {
        if (id == 0 || id > jobs.size()) return nullptr;
        return jobs[id - 1].get();
    }

    // 入队/回队：记 ready_since（逻辑时钟）与入队序号，追加到队尾。
    void pushReady(Job* job) {
        job->ready_since = clock;
        job->enqueue_seq = next_enqueue_seq++;
        ready.push_back(job);
    }

    // 新 job 的虚拟轮转 pass 起点 = 当前虚拟时间：ready 非空取就绪队列最小 pass，
    // 否则取上次调度 job 的 pass（迟到者不会因 pass=0 而独占）。
    std::uint64_t newJobPass() const {
        if (ready.empty()) return virtual_time;
        std::uint64_t m = ready.front()->pass;
        for (const Job* j : ready) m = std::min(m, j->pass);
        return m;
    }

    // 策略选择：先按同模型分批限定候选集（当前模型有就绪 job 则只在其中选；否则全部
    // 就绪 job，选中后切换当前模型并计数），再按策略选：
    //   rr       ：就绪队列 FIFO（= J04a 原样；有当前模型时取队列中最靠前的同模型 job）。
    //   weighted ：pass 最小者；pass 相同按入队序号 FIFO。
    //   aging    ：pass 最小者；pass 相同先比等待块数（等得久的优先），再比入队序号。
    Job* pickNext() {
        if (ready.empty()) return nullptr;
        bool restrictModel = false;
        if (has_current_model) {
            for (const Job* j : ready) {
                if (j->model == current_model) {
                    restrictModel = true;
                    break;
                }
            }
        }
        Job* chosen = nullptr;
        if (policy == Qwen4expSchedPolicy::RoundRobin) {
            if (restrictModel) {
                for (auto it = ready.begin(); it != ready.end(); ++it) {
                    if ((*it)->model == current_model) {
                        chosen = *it;
                        ready.erase(it);
                        break;
                    }
                }
            } else {
                chosen = ready.front();
                ready.pop_front();
            }
        } else {
            for (Job* j : ready) {
                if (restrictModel && j->model != current_model) continue;
                if (chosen == nullptr) {
                    chosen = j;
                    continue;
                }
                if (j->pass != chosen->pass) {
                    if (j->pass < chosen->pass) chosen = j;
                    continue;
                }
                if (policy == Qwen4expSchedPolicy::Aging) {
                    const std::uint64_t wj = clock - j->ready_since;
                    const std::uint64_t wc = clock - chosen->ready_since;
                    if (wj != wc) {
                        if (wj > wc) chosen = j;
                        continue;
                    }
                }
                if (j->enqueue_seq < chosen->enqueue_seq) chosen = j;
            }
            for (auto it = ready.begin(); it != ready.end(); ++it) {
                if (*it == chosen) {
                    ready.erase(it);
                    break;
                }
            }
        }
        // 同模型分批：首块定当前模型（不计切换）；跨模型才计一次切换。
        if (!has_current_model) {
            has_current_model = true;
            current_model = chosen->model;
        } else if (chosen->model != current_model) {
            current_model = chosen->model;
            ++model_switch_count;
        }
        return chosen;
    }

    void finishCancelled(Job* job) {
        job->state.store(Qwen4expSchedState::Cancelled, std::memory_order_release);
        job->result.cancelled = true;
        job->result.finish_reason = "cancelled";
    }

    // 跑一块 + 块后处理。返回是否执行了一步（队列空 → false）。
    // failed 非空时：若本步有 job 失败，写回该 job 的 status 并把 *failed 置 true。
    bool stepImpl(std::string_view task, bool* failed, HybridStatus* failStatus) {
        Job* job = pickNext();
        if (job == nullptr) return false;
        // 等待块数 = 出队时逻辑时钟 − 入队时刻（执行中不计等待；J-engine §5.3）。
        const std::uint64_t wait_blocks = clock - job->ready_since;
        ++clock;
        // 取消检查只在块后处理里做（与直通 generate 的循环顶同序）：出队后、跑块前
        // 不查取消标记——否则会少 append 一个已输出 token，与直通终态不一致（找茬 B1）。
        const std::uint32_t promptTotal = static_cast<std::uint32_t>(job->prompt_ids.size());
        const bool prefill = job->prompt_offset < promptTotal;
        Qwen4expBlockKind kind = Qwen4expBlockKind::DecodeStep;
        const std::int32_t* toks = &job->pending_token;
        std::uint32_t n = 1u;
        if (prefill) {
            kind = Qwen4expBlockKind::PrefillChunk;
            const std::uint32_t remaining = promptTotal - job->prompt_offset;
            n = (job->chunk_tokens != 0 && job->chunk_tokens < remaining) ? job->chunk_tokens
                                                                          : remaining;
            toks = job->prompt_ids.data() + job->prompt_offset;
        }
        const auto tStart = std::chrono::steady_clock::now();
        const std::uint64_t startNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(tStart.time_since_epoch())
                .count());
        HybridStatus st = qwen4exp_run_block(cache, queues, pool, plan, weights, *job->exec,
                                             *job->session, kind, toks, n, task);
        const std::uint64_t elapsedNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - tStart)
                .count());
        if (!st.ok()) {
            job->state.store(Qwen4expSchedState::Failed, std::memory_order_release);
            job->status = st;
            if (failed != nullptr) {
                *failed = true;
                if (failStatus != nullptr) *failStatus = st;
            }
            return true;
        }
        if (rt::qprof::enabled()) {
            if (prefill) {
                rt::qprof::notePrefill(job->prof_req, n, static_cast<std::int64_t>(elapsedNs), n,
                                       "scheduler");
            } else {
                rt::qprof::noteDecode(job->prof_req, job->result.tokens.size(),
                                      static_cast<std::int64_t>(elapsedNs), 0, 1);
            }
        }
        if (prefill) job->prompt_offset += n;
        ++job->blocks_run;
        block_log.push_back(Qwen4expSchedBlockLog{
            job->id, kind, n, job->model, job->first_block_pending,
            static_cast<std::uint32_t>(wait_blocks), startNs, elapsedNs});
        job->first_block_pending = false;
        // weighted/aging：虚拟轮转记账（pass += kPassUnit / 有效权重，至少 1）。
        // aging 的有效权重 = weight × (1 + 本次就绪等待块数)。
        // J04bc 组合口径：分块预填的中间块与 decode 块同样按本块记账（pass 累计保留，
        // 不因回队重置）；回队由 pushReady 重置等待计数（ready_since=clock）并重发
        // 入队序号，下一块出队时 wait_blocks 从 0 重新计。
        if (policy != Qwen4expSchedPolicy::RoundRobin) {
            if (job->pass > virtual_time) virtual_time = job->pass;
            const std::uint64_t age =
                policy == Qwen4expSchedPolicy::Aging ? (wait_blocks + 1) : 1;
            const std::uint64_t eff = static_cast<std::uint64_t>(job->weight) * age;
            const std::uint64_t inc = kPassUnit / eff;
            job->pass += inc > 0 ? inc : 1;
        }
        // 块跑完即停（取消检查点 = 直通 generate 循环顶）：在途块不中断（上面已同步
        // 跑完，块内 append 的状态不回退），本块 logits 不消费、不再产出 token。
        // chunk>0 时中间预填块后同样检查：取消在块边界生效，prompt 剩余块不再追加。
        if (job->cancel_requested.load(std::memory_order_acquire) ||
            (job->should_cancel && job->should_cancel())) {
            finishCancelled(job);
            return true;
        }
        // J04c 中间预填块：不消费 logits（预测位置仍在 prompt 末），回就绪队列尾让
        // 其他会话先跑一块（预填阶段也按块粒度交替）。
        if (prefill && job->prompt_offset < promptTotal) {
            // J04bc：中间预填块回队走 J04b 的 pushReady（记 ready_since/enqueue_seq）；
            // pass 已在上面按本块累计，不重置。
            pushReady(job);
            return true;
        }
        // 与 generate 同口径：max_tokens==0 时循环不进入 → 预填后直接 "length"（不消费 logits）。
        if (job->result.tokens.size() >= job->max_tokens) {
            job->state.store(Qwen4expSchedState::Done, std::memory_order_release);
            job->result.finish_reason = "length";
            return true;
        }
        // 消费本块 logits 的末行：预填块 = 行 n-1（预测位置 prompt_tokens）；
        // decode 块 = 行 0（预测下一位置）。执行器保证块 logits 至少 n 行。
        const std::uint32_t vocab = static_cast<std::uint32_t>(plan.hparams().n_vocab);
        const float* host = qwen4exp_block_executor_logits_host(*job->exec);
        const float* row = host + static_cast<std::size_t>(n - 1) * vocab;
        if (job->collect_logits) job->result.step_logits.emplace_back(row, row + vocab);
        const std::int32_t tok = argmaxRow(row, vocab);
        if (tok == job->eos_id) {
            job->state.store(Qwen4expSchedState::Done, std::memory_order_release);
            job->result.finish_reason = "eos";
            return true;
        }
        job->result.tokens.push_back(tok);
        if (job->result.tokens.size() >= job->max_tokens) {
            job->state.store(Qwen4expSchedState::Done, std::memory_order_release);
            job->result.finish_reason = "length";
            return true;
        }
        // 尚未结束：下一块是 decode（追加刚生成的 token）→ 回就绪队列尾。
        job->pending_token = tok;
        pushReady(job);
        return true;
    }
};

Qwen4expScheduler::Qwen4expScheduler(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights)
    : impl_(std::make_unique<Impl>(cache, queues, pool, plan, weights)) {
    // 策略从 env 读取（未设/空 = rr）。非法值：policy 保持 rr、policy_status 记错，
    // submit 以同一错误拒收（generate_qwen4exp 开关开态把非法策略值传回调用方）。
    Qwen4expSchedPolicy p = Qwen4expSchedPolicy::RoundRobin;
    HybridStatus st = qwen4exp_sched_policy_from_env(&p);
    if (st.ok()) impl_->policy = p;
    impl_->policy_status = st;
}

Qwen4expScheduler::Qwen4expScheduler(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights, Qwen4expSchedPolicy policy)
    : impl_(std::make_unique<Impl>(cache, queues, pool, plan, weights)) {
    impl_->policy = policy;
    impl_->policy_status = okStatus("j04.scheduler");
}

Qwen4expScheduler::~Qwen4expScheduler() = default;

HybridStatus Qwen4expScheduler::submit(Qwen4expSession& session, const std::int32_t* prompt_ids,
                                       std::uint32_t prompt_tokens, std::int32_t eos_id,
                                       std::uint32_t max_tokens, bool collect_logits,
                                       Qwen4expSchedJobId* out_id,
                                       const std::function<bool()>& should_cancel,
                                       std::uint32_t weight, std::string_view task,
                                       std::uint32_t model) {
    if (out_id != nullptr) *out_id = kQwen4expSchedInvalidJob;
    // 策略 env 非法 → 以同一错误拒收（不建 job、不入队）。
    if (!impl_->policy_status.ok()) return impl_->policy_status;
    if (prompt_ids == nullptr || prompt_tokens == 0) {
        return invalidArg("prompt", "prompt 不能为空", task);
    }
    if (session.max_ctx == 0) return invalidArg("session", "会话未 open", task);
    if (static_cast<std::uint64_t>(session.position) + prompt_tokens > session.max_ctx) {
        // 与 append_qwen4exp_session 同一错误（code/object/message 逐字一致）。
        return capacity("position", "position + tokens 超过 max_ctx", task);
    }
    if (weight == 0u || weight > kQwen4expSchedMaxWeight) {
        return invalidArg("weight",
                          "weight 须在 1.." + std::to_string(kQwen4expSchedMaxWeight) + " 之间",
                          task);
    }
    if (impl_->policy == Qwen4expSchedPolicy::RoundRobin && weight != 1u) {
        return invalidArg("weight", "rr 策略只支持权重 1（加权轮转用 weighted/aging 策略）",
                          task);
    }
    // J04c：预填分块大小（env QWEN4EXP_PREFILL_CHUNK，默认 0 = 整段一块）。
    // 非法值 → 拒收（不建 job、不分配执行器）。
    std::uint32_t chunk = 0;
    {
        HybridStatus cst = qwen4exp_prefill_chunk_size(&chunk, task);
        if (!cst.ok()) return cst;
    }
    // 有效块大小：chunk ≥ prompt_tokens（或 0）→ 整段一块（chunk_tokens=0）；
    // 否则按 chunk 切分。执行器容量 = 块上限（chunk 或 prompt_tokens）——分块后
    // logits 缓冲是 [chunk, vocab]，不是 [prompt_tokens, vocab]（J04a 找茬 N5）。
    const std::uint32_t effectiveChunk = (chunk > 0 && chunk < prompt_tokens) ? chunk : 0;
    const std::uint32_t execCapacity = effectiveChunk > 0 ? effectiveChunk : prompt_tokens;

    // VG01 统一预算守卫（准入侧；architecture.md §2.1/§11）。env QWEN4EXP_GUARD
    // 默认 0 = 关：本段不执行，submit 行为逐位不变（off 默认路径）。开态下：以本
    // job 的「并发总预留」保守上界（执行器 logits/result 缓冲 + 会话私有状态占比，
    // 只读引用 plan/会话字节口径，不另记一份账）作为准入快照，交守卫核「总预留 ≤
    // 限额 L」；超限即拒收（不建 job、不入队，不杀进程、不强收在途）。守卫是
    // 「编排 + 断言」层，压力动作次序/分项追踪/失效采样由 qwen4exp_guard.{hpp,cpp}
    // 提供，本处只接准入核一个真实调用点（全入口守卫的分发侧由 B2g 在 serve 入口补）。
    {
        bool guardOn = false;
        HybridStatus genv = guardEnabledFromEnv(&guardOn, task);
        if (!genv.ok()) return genv;  // QWEN4EXP_GUARD 非法值 → invalidArg 拒收（不静默）
        if (guardOn) {
            // 本 job 的私有预留上界（保守：把执行器最大工作集整笔计入）。
            //   t_peak：执行器块 logits 缓冲 = execCapacity × vocab × 4（read-only
            //           引用 qwen4exp_run_block 口径；此处保守用 execCapacity×vocab×4）。
            //   s_state：会话私有状态占比（position/max_ctx × plan 总权重字节）。
            const std::uint64_t vocab =
                static_cast<std::uint64_t>(impl_->plan.hparams().n_vocab);
            const std::uint64_t tPeak =
                static_cast<std::uint64_t>(execCapacity) * vocab * 4u;
            std::uint64_t sState = 0;
            if (session.max_ctx > 0) {
                const std::uint64_t weightBytes =
                    static_cast<std::uint64_t>(impl_->weights.total_weight_bytes);
                const std::uint64_t pos = static_cast<std::uint64_t>(session.position);
                const std::uint64_t maxCtx = static_cast<std::uint64_t>(session.max_ctx);
                sState = pos >= maxCtx ? weightBytes : (weightBytes * pos) / maxCtx;
            }
            GuardBreakdown bd{};
            bd.t_peak = tPeak;
            bd.s_state = sState;
            // 限额 L = min(M_avail − H, B_cap)（VB02 口径）。env QWEN4EXP_GUARD_
            // M_AVAIL / _H / _B_CAP 给；缺省用保守默认（不放大预留：M_avail/B_cap
            // 取大值使 L 由实际分项约束，H=0）。缺采样（M_avail<=0 经 env 显式给 0
            // 且 memory_available=false）由守卫 LIMIT_UNAVAILABLE 拒收。
            const long long mAvail = guardEnvLL("QWEN4EXP_GUARD_M_AVAIL", /*def=*/(1ll << 40));
            const long long hBytes = guardEnvLL("QWEN4EXP_GUARD_H", /*def=*/0);
            // 命令行 --overmem-budget 给出时作为预算上限参与 B_cap：与 env 上限取更严者
            // （两个上限都须满足）；未给（-1）→ 只用 env，行为与现状逐位一致。
            const long long envBCap = guardEnvLL("QWEN4EXP_GUARD_B_CAP", /*def=*/(1ll << 40));
            const long long cliBudget = overmem_cli_budget();
            const long long bCap =
                (cliBudget >= 0 && cliBudget < envBCap) ? cliBudget : envBCap;
            const bool memAvail = mAvail > 0;
            MemoryGuard guard(mAvail, hBytes, bCap, memAvail);
            GuardDecision d = guard.admit(bd);
            if (!d.ok()) {
                HybridStatus rej;
                rej.code = (d.code == GuardCode::LimitUnavailable)
                               ? HybridCode::SpecError
                               : HybridCode::CapacityExceeded;
                rej.stage = "engine";
                rej.object = "qwen4exp_guard";
                rej.task = std::string(task);
                rej.message = "VG01 预算守卫拒收（超支不继续）: " + d.detail;
                return rej;
            }
        }
    }

    Qwen4expBlockExecutor* exec = nullptr;
    HybridStatus st = qwen4exp_block_executor_create(impl_->pool, impl_->plan, execCapacity,
                                                     &exec, task);
    if (!st.ok()) return st;
    auto job = std::make_unique<Impl::Job>();
    job->session = &session;
    job->exec = exec;
    job->prompt_ids.assign(prompt_ids, prompt_ids + prompt_tokens);
    job->eos_id = eos_id;
    job->max_tokens = max_tokens;
    job->collect_logits = collect_logits;
    job->weight = weight;
    job->model = model;
    job->chunk_tokens = effectiveChunk;
    job->should_cancel = should_cancel;
    job->state.store(Qwen4expSchedState::Queued, std::memory_order_release);
    job->status = okStatus(task);
    job->result.prompt_tokens = prompt_tokens;
    job->result.prompt_ids.assign(prompt_ids, prompt_ids + prompt_tokens);
    job->result.finish_reason = "length";
    Impl::Job* raw = job.get();
    Qwen4expSchedJobId id = 0;
    {
        std::lock_guard<std::mutex> lock(impl_->jobs_mutex);
        impl_->jobs.push_back(std::move(job));
        id = static_cast<Qwen4expSchedJobId>(impl_->jobs.size());
    }
    raw->id = id;
    if (impl_->policy != Qwen4expSchedPolicy::RoundRobin) raw->pass = impl_->newJobPass();
    impl_->pushReady(raw);
    if (out_id != nullptr) *out_id = id;
    return okStatus(task);
}

bool Qwen4expScheduler::request_cancel(Qwen4expSchedJobId id) {
    std::lock_guard<std::mutex> lock(impl_->jobs_mutex);
    Impl::Job* job = impl_->findJobLocked(id);
    if (job == nullptr) return false;
    // 终态 job（Done/Cancelled/Failed）不可再取消 → false（契约：J05 不要用返回值
    // 判断「是否已取消」，终态后调用恒 false）。
    if (job->state.load(std::memory_order_acquire) != Qwen4expSchedState::Queued) return false;
    job->cancel_requested.store(true, std::memory_order_release);
    return true;
}

bool Qwen4expScheduler::cancel_requested(Qwen4expSchedJobId id) const {
    std::lock_guard<std::mutex> lock(impl_->jobs_mutex);
    const Impl::Job* job = impl_->findJobLocked(id);
    if (job == nullptr) return false;
    return job->cancel_requested.load(std::memory_order_acquire);
}

bool Qwen4expScheduler::step(std::string_view task) {
    return impl_->stepImpl(task, nullptr, nullptr);
}

HybridStatus Qwen4expScheduler::run(std::string_view task) {
    bool failed = false;
    HybridStatus failStatus = okStatus(task);
    while (impl_->stepImpl(task, &failed, &failStatus)) {
        if (failed) {
            // 继续把其余就绪会话跑完（失败不影响同批其他序列），最后返回本次 run 的
            // 第一个失败；drain 阶段后续失败只记在各自 job_status（run 不返回它们）。
            while (impl_->stepImpl(task, nullptr, nullptr)) {
            }
            return failStatus;
        }
    }
    return okStatus(task);
}

bool Qwen4expScheduler::job_state(Qwen4expSchedJobId id, Qwen4expSchedState* out) const {
    std::lock_guard<std::mutex> lock(impl_->jobs_mutex);
    const Impl::Job* job = impl_->findJobLocked(id);
    if (job == nullptr) return false;
    if (out != nullptr) *out = job->state.load(std::memory_order_acquire);
    return true;
}

const Qwen4expGenerateResult* Qwen4expScheduler::job_result(Qwen4expSchedJobId id) const {
    std::lock_guard<std::mutex> lock(impl_->jobs_mutex);
    const Impl::Job* job = impl_->findJobLocked(id);
    if (job == nullptr) return nullptr;
    return &job->result;
}

const HybridStatus* Qwen4expScheduler::job_status(Qwen4expSchedJobId id) const {
    std::lock_guard<std::mutex> lock(impl_->jobs_mutex);
    const Impl::Job* job = impl_->findJobLocked(id);
    if (job == nullptr) return nullptr;
    return &job->status;
}

bool Qwen4expScheduler::job_blocks_run(Qwen4expSchedJobId id, std::uint64_t* out) const {
    std::lock_guard<std::mutex> lock(impl_->jobs_mutex);
    const Impl::Job* job = impl_->findJobLocked(id);
    if (job == nullptr) return false;
    if (out != nullptr) *out = job->blocks_run;
    return true;
}

std::size_t Qwen4expScheduler::ready_count() const { return impl_->ready.size(); }

const std::vector<Qwen4expSchedBlockLog>& Qwen4expScheduler::block_log() const {
    return impl_->block_log;
}

void Qwen4expScheduler::setProfileReq(Qwen4expSchedJobId id, std::int64_t req) {
    if (!rt::qprof::enabled()) return;
    std::lock_guard<std::mutex> lk(impl_->jobs_mutex);
    Impl::Job* j = impl_->findJobLocked(id);
    if (j != nullptr) j->prof_req = req;
}

bool Qwen4expScheduler::prune(Qwen4expSchedJobId id) {
    std::lock_guard<std::mutex> lock(impl_->jobs_mutex);
    Impl::Job* job = impl_->findJobLocked(id);
    if (job == nullptr) return false;
    if (job->state.load(std::memory_order_acquire) == Qwen4expSchedState::Queued) return false;  // 活动 job 不清理
    if (job->exec != nullptr) qwen4exp_block_executor_release(impl_->pool, &job->exec);
    job->session = nullptr;
    impl_->jobs[id - 1].reset();
    return true;
}

Qwen4expSchedPolicy Qwen4expScheduler::policy() const { return impl_->policy; }

HybridStatus Qwen4expScheduler::policy_status() const { return impl_->policy_status; }

std::uint64_t Qwen4expScheduler::model_switches() const { return impl_->model_switch_count; }

}  // namespace engine
