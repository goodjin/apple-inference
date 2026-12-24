// engine/qwen4exp_scheduler.hpp —— J04a/J04b：调度器（单调度线程 + 就绪队列 + 块粒度
// 轮转 + 策略 rr/weighted/aging + 同模型分批 + 取消标记 + 块日志/TTFT 观测）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §5.1（并发模型：单调度线程 + 单一
// QueueSet + 块粒度交替）、§5.2（策略）、§5.3（公平性口径）、§5.4（与 I02 的关系）。
// 任务卡：docs/engine/tasks/J.md J04「实现同模型分批、分块预填与轮转调度，分三卡」。
//
// 三卡切分（本任务书口径）：
//   - J04a（已完成）：可重入块步骤拆分（qwen4exp_run_block + 会话级 Scratch 跨块保持）
//     + 调度骨架（就绪队列、单线程调度循环、块粒度最简 round-robin、取消标记、
//     公平性/权重钩子）；开关 QWEN4EXP_SCHEDULER 默认 0 = 现单会话直通路径零变化。
//   - J04b（本卡）：策略细化——加权轮转（weight 生效）、老化防饿死（§5.3 口径）、
//     同模型分批（模型句柄，§5.2）、TTFT 首块等待观测（进 block_log）；策略由
//     env QWEN4EXP_SCHED_POLICY = rr | weighted | aging 选择（默认 rr = J04a 现状）。
//   - J04c（下一卡）：预填分块——长 prompt 切 T=32/64 块逐块 append、块间插入
//     其他会话的块、块长调参。
//
// 策略（J04b；env QWEN4EXP_SCHED_POLICY，未设/空 = rr）：
//   - rr       ：最简 round-robin（就绪队列 FIFO，每会话每轮一块）——J04a 现状，默认零变化。
//   - weighted ：加权虚拟轮转（stride/pass 记账：每跑一块 pass += kPassUnit / weight，
//                选 pass 最小者；pass 相同按入队序号 FIFO）。weight>1 的会话获得更多块
//                配额（weight=2 vs weight=1 ≈ 2:1）；weight=1 时与 FIFO 轮转同序。
//   - aging    ：加权 + 老化防饿死——有效权重 = weight × (1 + 就绪等待块数)，等待越久
//                有效权重越大（pass 增长越慢、越快被选中）；pass 相同先比等待块数
//                （等得久的优先）再比入队序号。
// 同模型分批（三种策略都生效）：每个 job 带模型句柄（submit 的 model，默认 0 = 单模型）；
// pickNext 优先当前模型（上一块执行的模型）的就绪 job，当前模型无就绪才切换模型
// （model_switches() 计数；单模型/默认句柄下行为与 J04a 一致，切换恒 0）。
// 分批代价：其他模型的 job 要等当前模型就绪 job 跑完（跨模型等待上界 = 当前模型就绪
// job 的剩余块数）——J06 评估多模型场景时按此口径。
// weight=1 时 weighted 与 rr 同序（虚拟 pass 全等 → FIFO 破平）；aging 是加权与等待的
// 混合策略（有效权重随等待增长），权重全 1 时也会因等待差改变次序（防饿死口径）。
// 等待与逻辑时钟：逻辑时钟 = 已执行块数（含失败块）；job 每次入队/回队记 ready_since，
// 等待块数 = 出队时逻辑时钟 − ready_since（执行中不计等待，J-engine §5.3）。
// TTFT 观测：block_log 每条含 model / first_block / wait_blocks；first_block=true 的
// 条目的 wait_blocks 即该 job 的首块排队延迟（排队 TTFT，块数口径）。J05 的 /health 等
// 对外观测从 block_log 取；计时口径（毫秒）由 J05/J06 负责（本卡不做计时结论）。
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

// 调度策略（J04b）：rr（J04a 现状，默认）/ weighted（加权虚拟轮转）/ aging（加权+老化）。
// 策略由 env QWEN4EXP_SCHED_POLICY 选择，或构造时显式传入（不读 env）。
enum class Qwen4expSchedPolicy : std::uint8_t {
    RoundRobin = 0,
    Weighted = 1,
    Aging = 2,
};
const char* to_string(Qwen4expSchedPolicy policy);

// weight 合法范围：1..kQwen4expSchedMaxWeight（0 或超上限 → InvalidArgument）。
// rr 策略只接受 weight == 1（J04a 契约：加权轮转用 weighted/aging 策略）。
inline constexpr std::uint32_t kQwen4expSchedMaxWeight = 64;

// 策略选择（env QWEN4EXP_SCHED_POLICY = rr | weighted | aging；未设/空 = rr）。
// 非法值 → InvalidArgument（object="QWEN4EXP_SCHED_POLICY"）。
HybridStatus qwen4exp_sched_policy_from_env(Qwen4expSchedPolicy* out,
                                            std::string_view task = "j04.scheduler");

// 块日志（观测：块次序/公平性/同模型分批/TTFT 断言用）：每次成功执行的块追加一条。
struct Qwen4expSchedBlockLog {
    Qwen4expSchedJobId job = 0;
    Qwen4expBlockKind kind = Qwen4expBlockKind::PrefillChunk;
    std::uint32_t tokens = 0;
    std::uint32_t model = 0;        // 模型句柄（submit 的 model；默认 0）
    bool first_block = false;       // 该 job 的首块（TTFT 观测点）
    std::uint32_t wait_blocks = 0;  // 本块出队前就绪等待的块数（逻辑时钟差）
};

// 调度器（单线程驱动；非线程安全，除 request_cancel / cancel_requested 外须在
// 调度线程调用——J05 的线程安全请求入口在其模块里加）。
// 不拥有会话、权重、plan、pool、queue：调用方保证它们的生命周期覆盖调度器。
class Qwen4expScheduler {
  public:
    // 策略从 env QWEN4EXP_SCHED_POLICY 读取（未设/空 = rr）。非法值：policy() 返回
    // RoundRobin、policy_status() 返回该 InvalidArgument，submit 以同一错误拒收
    // （generate_qwen4exp 开关开态因此把非法策略值传回调用方）。
    Qwen4expScheduler(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      const Qwen4expPlan& plan, const Qwen4expWeights& weights);
    // 显式策略（不读 env；测试/内嵌调用用）。
    Qwen4expScheduler(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      const Qwen4expPlan& plan, const Qwen4expWeights& weights,
                      Qwen4expSchedPolicy policy);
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
    // 之前检查）。out_id 可空。
    // weight（J04b）：块配额权重，合法范围 1..kQwen4expSchedMaxWeight；rr 策略只接受 1
    // （其他值 InvalidArgument）；weighted/aging 下 weight>1 获得更多块配额（虚拟轮转）。
    // model（J04b）：模型句柄（默认 0 = 单模型）；同模型分批——pickNext 优先当前模型的
    // 就绪 job，跨模型才切换（合成句柄用于多模型用例；单模型下恒 0、行为不变）。
    // 失败（参数非法/策略 env 非法/执行器分配失败）不建 job、不入队。
    HybridStatus submit(Qwen4expSession& session, const std::int32_t* prompt_ids,
                        std::uint32_t prompt_tokens, std::int32_t eos_id,
                        std::uint32_t max_tokens, bool collect_logits,
                        Qwen4expSchedJobId* out_id,
                        const std::function<bool()>& should_cancel = {},
                        std::uint32_t weight = 1, std::string_view task = "j04.scheduler",
                        std::uint32_t model = 0);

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
    // 策略 env 解析结果（非法 QWEN4EXP_SCHED_POLICY 时为 InvalidArgument；显式策略构造恒 Ok）。
    HybridStatus policy_status() const;
    // 同模型分批的模型切换计数：已执行块序列里相邻两块模型句柄不同的次数（首块不计）。
    std::uint64_t model_switches() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_SCHEDULER_HPP
