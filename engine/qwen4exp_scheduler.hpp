// engine/qwen4exp_scheduler.hpp —— J04a：调度器骨架（单调度线程 + 就绪队列 + 块粒度轮转 + 取消标记）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §5.1（并发模型：单调度线程 + 单一
// QueueSet + 块粒度交替）、§5.2（策略）、§5.3（公平性口径）、§5.4（与 I02 的关系）。
// 任务卡：docs/engine/tasks/J.md J04「实现同模型分批、分块预填与轮转调度，分三卡」。
//
// 三卡切分（本任务书口径）：
//   - J04a（本卡）：可重入块步骤拆分（qwen4exp_run_block + 会话级 Scratch 跨块保持）
//     + 调度骨架（就绪队列、单线程调度循环、块粒度最简 round-robin、取消标记、
//     公平性/权重钩子）；开关 QWEN4EXP_SCHEDULER 默认 0 = 现单会话直通路径零变化。
//   - J04b（下一卡）：策略细化——加权轮转（weight 生效）、按已排队时长排序/防饿死
//     （§5.3 口径）、同模型分批（模型指纹队列，§5.2）。
//   - J04c（再下一卡）：预填分块——长 prompt 切 T=32/64 块逐块 append、块间插入
//     其他会话的块、TTFT 观测与块长调参。
//
// 并发模型（v2 定稿）：单调度线程串行驱动所有会话的块步骤（GPU 队列唯一串行点的
// 软件镜像）；一个「块」= 一次 append 调用（qwen4exp_run_block，内部照旧
// submitAndWait 同步）；块与块之间回到调度循环，就绪队列按轮转选下一个会话。
// 不是内核级并行——GPU 仍串行执行每会话的块。
//
// 取消：会话级取消标记（request_cancel 原子置位，线程安全）——在块边界生效，且
// 只在「块跑完、消费 logits 之前」查（与直通 generate 的循环顶同序：上一块 append
// 之后、消费本步 logits 之前）。正在执行的块跑完（不中断在途批次、不碰其他会话的
// 块）；若取消置位时会话在就绪队列等待，它的下一块照常执行（只把上一个已输出
// token 追加进状态、不产出新输出），随后在消费该块 logits 前停。可见输出不增；
// 会话终态 position = prompt + 已输出数、tokens_seen = prompt + 已输出 token，与
// 直通路径在同一检查点取消时逐位一致；已输出 token 保留、不再输出（contracts
// §Result「取消后不再输出」）。
//
// 开关 QWEN4EXP_SCHEDULER（默认 0）：
//   0/false/off/未设：generate_qwen4exp 走现单会话直通路径（零变化）；
//   1/true/on      ：generate_qwen4exp 提交一个 job 给本调度器并驱动到完成；
//   其他值         ：qwen4exp_scheduler_enabled / generate_qwen4exp 返回 InvalidArgument。
#ifndef ENGINE_QWEN4EXP_SCHEDULER_HPP
#define ENGINE_QWEN4EXP_SCHEDULER_HPP

#include "qwen4exp.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>
#include <vector>

namespace engine {

// 开关解析（env QWEN4EXP_SCHEDULER，默认 0）。非法值 → InvalidArgument
// （object="QWEN4EXP_SCHEDULER"）。
HybridStatus qwen4exp_scheduler_enabled(bool* out, std::string_view task = "j04.scheduler");

using Qwen4expSchedJobId = std::uint32_t;  // 0 = 无效
inline constexpr Qwen4expSchedJobId kQwen4expSchedInvalidJob = 0;

// job 状态：Queued = 尚未结束（就绪队列中等待下一块，或正被调度线程执行块）；
// Done = 正常结束（eos/length）；Cancelled = 取消（块边界停止）；Failed = 块执行出错。
enum class Qwen4expSchedState : std::uint8_t {
    Queued = 0,
    Done = 1,
    Cancelled = 2,
    Failed = 3,
};
const char* to_string(Qwen4expSchedState state);

// 调度策略钩子（J04a）：最简 round-robin——每会话每轮一块、就绪队列 FIFO 轮转。
// 加权轮转（job weight）/按已排队时长防饿死（§5.3）/同模型分批（§5.2）留 J04b：
// 本卡只接受 weight == 1（其他值 submit 拒收，不静默忽略）。
enum class Qwen4expSchedPolicy : std::uint8_t { RoundRobin = 0 };

// 块日志（观测：块次序/公平性断言用）：每次成功执行的块追加一条。
struct Qwen4expSchedBlockLog {
    Qwen4expSchedJobId job = 0;
    Qwen4expBlockKind kind = Qwen4expBlockKind::PrefillChunk;
    std::uint32_t tokens = 0;
};

// 调度器（单线程驱动；非线程安全，除 request_cancel / cancel_requested 外须在
// 调度线程调用——J05 的线程安全请求入口在其模块里加）。
// 不拥有会话、权重、plan、pool、queue：调用方保证它们的生命周期覆盖调度器。
class Qwen4expScheduler {
  public:
    Qwen4expScheduler(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      const Qwen4expPlan& plan, const Qwen4expWeights& weights);
    ~Qwen4expScheduler();
    Qwen4expScheduler(const Qwen4expScheduler&) = delete;
    Qwen4expScheduler& operator=(const Qwen4expScheduler&) = delete;

    // 提交一个会话请求（入就绪队列尾）。session 由调用方持有、须在 job 结束前存活
    // （调度器不拥有会话；prune 后仍需调用方 clear/release）；须已 open 且
    // position==0（与 generate_qwen4exp 同口径）。
    // 线程：submit 只允许在调度线程调用（ready 就绪队列无锁；J05 须知：HTTP 线程
    // 要入队需经 J05 自己的线程安全请求队列/加锁，或推动 J04 给调度器加锁）。
    // 预填块 = 整段 prompt（一次 append，T=prompt_tokens；分块留 J04c）。
    // 每个 job 由调度器创建一个块执行器（会话级 Scratch，容量 = prompt_tokens）。
    // should_cancel 可选（与 generate_qwen4exp 同口径：每块完成后、消费该块 logits
    // 之前检查）。weight 预留（J04a 仅接受 1，其他值 InvalidArgument）。out_id 可空。
    // 失败（参数非法/执行器分配失败）不建 job、不入队。
    HybridStatus submit(Qwen4expSession& session, const std::int32_t* prompt_ids,
                        std::uint32_t prompt_tokens, std::int32_t eos_id,
                        std::uint32_t max_tokens, bool collect_logits,
                        Qwen4expSchedJobId* out_id,
                        const std::function<bool()>& should_cancel = {},
                        std::uint32_t weight = 1, std::string_view task = "j04.scheduler");

    // 取消（线程安全，原子置位）：被取消会话当前块跑完即停——正在执行的块不中断
    // （照 submitAndWait 同步语义跑完，块内 append 已写入的状态不回退）；取消检查点
    // = 块后处理「消费 logits 之前」（与直通 generate 循环顶 should_cancel 同序）：
    // 取消置位时若 job 在就绪队列等待，其下一块出队后照常执行（只把上一个已输出
    // token 追加进状态、不产出新输出），随后停；本块 logits 不消费、不再输出；不碰
    // 其他会话的块与批次；已输出 token 保留。终态可见输出 + 会话终态与直通路径在
    // 同一检查点取消时逐位一致。job 不存在或已结束（Done/Cancelled/Failed）→ false
    // （终态后恒 false 是契约，不要用返回值判断「是否已取消」）；活动 job 上重复
    // 置位幂等（仍返回 true）。
    bool request_cancel(Qwen4expSchedJobId id);
    bool cancel_requested(Qwen4expSchedJobId id) const;

    // 单线程驱动：就绪队列非空 → 取队首会话跑一块（预填块或 decode 块）并做块后处理
    // （取消检查 → 消费 logits → argmax → 结束判定或回队尾）；返回是否执行了一步。
    // 队列空 → false。
    bool step(std::string_view task = "j04.scheduler");
    // 驱动到就绪队列空；返回本次 run 中第一个失败 job 的错误（无失败 → Ok）。
    // 失败后仍把其余就绪会话跑完（失败不影响同批）；drain 阶段的后续失败只记在各自
    // job_status（run 只返回第一个）。纯阻塞循环、无等待/唤醒原语（J05 须知，见报告）。
    HybridStatus run(std::string_view task = "j04.scheduler");

    // 观测/查询（job 不存在返回 false / nullptr）。非线程安全：须在调度线程/run 返回
    // 后调用（J05 须知：SSE 线程要读进度需由调度线程给快照或另加锁；block_log 的
    // vector 扩容期间并发读是 UB）。
    bool job_state(Qwen4expSchedJobId id, Qwen4expSchedState* out) const;
    const Qwen4expGenerateResult* job_result(Qwen4expSchedJobId id) const;
    const HybridStatus* job_status(Qwen4expSchedJobId id) const;
    bool job_blocks_run(Qwen4expSchedJobId id, std::uint64_t* out) const;
    std::size_t ready_count() const;
    const std::vector<Qwen4expSchedBlockLog>& block_log() const;

    // 清理已结束（Done/Cancelled/Failed）的 job：释放其块执行器（会话级 Scratch 归还池）
    // 并删除记录（id 失效、不可再查询/取消）。活动 job（Queued）→ false（不清理）；
    // 不存在 → false。
    // **prune 不回收会话**：会话状态缓冲（KV/SSM/conv/PLE 等）仍由调用方 clear/release
    // （J05 须知：请求结束 → prune(job) + 释放会话，否则会话状态不归还池）。
    bool prune(Qwen4expSchedJobId id);

    Qwen4expSchedPolicy policy() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_SCHEDULER_HPP
