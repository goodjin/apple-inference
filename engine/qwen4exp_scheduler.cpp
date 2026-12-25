// engine/qwen4exp_scheduler.cpp —— J04a：调度器骨架实现。
//
// 权威设计：docs/engine/design/J-engine.md v2 §5（并发模型/策略/公平性口径）。
// 本文件只做「队列 + 块粒度轮转 + 取消标记 + 块日志」的骨架；块本身的执行在
// engine/qwen4exp.cpp 的 qwen4exp_run_block（一次 append 调用，内部 submitAndWait
// 同步）；数值语义与 generate_qwen4exp 直通路径逐位一致（同一 appendCore）。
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
#include "qwen4exp_scheduler.hpp"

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

HybridStatus qwen4exp_prefill_chunk_size(std::uint32_t* out, std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    std::uint32_t chunk = 0;
    if (const char* env = std::getenv("QWEN4EXP_PREFILL_CHUNK")) {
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

    struct Job {
        Qwen4expSchedJobId id = 0;
        Qwen4expSession* session = nullptr;
        Qwen4expBlockExecutor* exec = nullptr;  // 会话级 Scratch（调度器拥有）
        std::vector<std::int32_t> prompt_ids;
        std::int32_t eos_id = -1;
        std::uint32_t max_tokens = 0;
        bool collect_logits = false;
        std::uint32_t weight = 1;  // J04a 只接受 1（J04b 加权轮转用）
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
        Qwen4expGenerateResult result;
        HybridStatus status;
    };

    mutable std::mutex jobs_mutex;  // 保护 jobs（request_cancel 可能来自其他线程）
    std::vector<std::unique_ptr<Job>> jobs;  // jobs[id - 1]
    std::deque<Job*> ready;                  // 就绪队列（调度线程独占）
    std::vector<Qwen4expSchedBlockLog> block_log;

    Impl(rt::PipelineCache& c, rt::QueueSet& q, rt::BufferPool& p, const Qwen4expPlan& pl,
         const Qwen4expWeights& w)
        : cache(c), queues(q), pool(p), plan(pl), weights(w) {}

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

    // 策略钩子（J04a：最简 round-robin = 就绪队列 FIFO；J04b 在此接入加权轮转/
    // 等待时长排序/模型分批）。
    Job* pickNext() {
        if (ready.empty()) return nullptr;
        Job* job = ready.front();
        ready.pop_front();
        return job;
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
        if (prefill) job->prompt_offset += n;
        ++job->blocks_run;
        block_log.push_back(Qwen4expSchedBlockLog{job->id, kind, n, startNs, elapsedNs});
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
            ready.push_back(job);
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
        ready.push_back(job);
        return true;
    }
};

Qwen4expScheduler::Qwen4expScheduler(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights)
    : impl_(std::make_unique<Impl>(cache, queues, pool, plan, weights)) {}

Qwen4expScheduler::~Qwen4expScheduler() = default;

HybridStatus Qwen4expScheduler::submit(Qwen4expSession& session, const std::int32_t* prompt_ids,
                                       std::uint32_t prompt_tokens, std::int32_t eos_id,
                                       std::uint32_t max_tokens, bool collect_logits,
                                       Qwen4expSchedJobId* out_id,
                                       const std::function<bool()>& should_cancel,
                                       std::uint32_t weight, std::string_view task) {
    if (out_id != nullptr) *out_id = kQwen4expSchedInvalidJob;
    if (prompt_ids == nullptr || prompt_tokens == 0) {
        return invalidArg("prompt", "prompt 不能为空", task);
    }
    if (session.max_ctx == 0) return invalidArg("session", "会话未 open", task);
    if (session.position != 0) {
        return invalidArg("session", "调度器 job 需要新会话（position==0）", task);
    }
    if (static_cast<std::uint64_t>(session.position) + prompt_tokens > session.max_ctx) {
        // 与 append_qwen4exp_session 同一错误（code/object/message 逐字一致）。
        return capacity("position", "position + tokens 超过 max_ctx", task);
    }
    if (weight != 1u) {
        return invalidArg("weight", "J04a 只支持权重 1（加权轮转留 J04b）", task);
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
    impl_->ready.push_back(raw);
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

}  // namespace engine
