// engine/qwen4exp_scheduler.hpp —— J04a/J04b/J04c：调度器（单调度线程 + 就绪队列 + 块粒度
// 轮转 + 策略 rr/weighted/aging + 同模型分批 + 预填分块 + 取消标记 + 块日志/TTFT 观测）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §5.1（并发模型：单调度线程 + 单一
// QueueSet + 块粒度交替）、§5.2（策略）、§5.3（公平性口径）、§5.4（与 I02 的关系）。
// 任务卡：docs/engine/tasks/J.md J04「实现同模型分批、分块预填与轮转调度，分三卡」。
//
// 三卡切分（本任务书口径）：
//   - J04a：可重入块步骤拆分（qwen4exp_run_block + 会话级 Scratch 跨块保持）
//     + 调度骨架（就绪队列、单线程调度循环、块粒度最简 round-robin、取消标记、
//     公平性/权重钩子）；开关 QWEN4EXP_SCHEDULER 默认 0 = 现单会话直通路径零变化。
//   - J04b：策略细化——加权轮转（weight 生效）、老化防饿死（§5.3 口径）、
//     同模型分批（模型句柄，§5.2）、TTFT 首块等待观测（进 block_log）；策略由
//     env QWEN4EXP_SCHED_POLICY = rr | weighted | aging 选择（默认 rr = J04a 现状）。
//   - J04c：预填分块——长 prompt 按 env QWEN4EXP_PREFILL_CHUNK 切块逐块 append
//     （默认 0 = 整段 prompt 一块 = J04a 现状）、块间可切换会话（短会话的
//     decode 块可插进长会话的预填块之间）、块日志带时序（start_ns/elapsed_ns 观测
//     「长请求不饿死短请求」在 prefill 阶段的兑现）。分块预填与整块逐位一致
//     （G10 real_chunk_prefill 已在 engine 层证明；调度器层分块+切换+Scratch 复用
//     的一致性由 J04c 用例验证）。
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
// 对外观测从 block_log 取；计时口径（毫秒）由 J05/J06 负责（J04b 不做计时结论）。
//
// 分块预填（J04c）× 策略（J04b）组合口径（J04bc 写死）：
//   - 中间预填块回队 = 一次普通回队：本块已按出队时的 wait_blocks 计入 pass 增量
//     （pass 累计保留、不重置）；随后 pushReady 把 ready_since 重置为当前逻辑时钟
//     （clock 已含本块）并重发入队序号，下一块出队时 wait_blocks 从 0 重新计。
//     aging 的有效权重 = weight × (1 + 本次就绪等待块数)。
//   - 分块不破坏 weighted 块配额：每个预填块与 decode 块一样按 weight 记一块（块粒度
//     配额，不区分块大小）；weight=2 vs 1 的块配额比在分块下仍 ≈2:1。
//   - 防饿死界（J04b 报告 §2：kBoundRr=1 / kBoundWeighted=4 / kBoundAging=2）的适用
//     模型：仅在「短会话轮流到达、同一时刻至多一个活跃短会话」的构造下写死（长会话
//     先到、短会话完成即提交下一个）。分块下同一构造的界由 J04bc 组合用例复测；
//     几十 Agent 同时到达 / 持续到达的突发模型不在该界的保证范围，留 J06 复测后再写死。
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
// 会话终态 position = 已追加 prompt token 数 + 已输出数、tokens_seen = prompt 前缀 +
// 已输出 token，与直通路径在同一检查点取消时逐位一致（chunk=0 时已追加 = 整段
// prompt，即 J04a 口径）；已输出 token 保留、不再输出（contracts §Result「取消后
// 不再输出」）。J04c 分块（chunk>0）时中间预填块后同样检查取消：取消在块边界生效，
// prompt 剩余块不再追加（终态 position = 已追加的 prompt 前缀长度，tokens 空）。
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

// J04c：预填分块大小解析（env QWEN4EXP_PREFILL_CHUNK，默认 0）。
//   未设 / 空 / "0"：0 = 整段 prompt 一个 PrefillChunk 块（J04a 现状，零变化）；
//   >0             ：按该 token 数切分预填块（每块 ≤ chunk，最后一块可为余数）；
//                    必须为 4 的正整数倍（QSA compress_ratio=4 / 页对齐约束），
//                    非 4 倍数（1/3/5/6/…）、非数字、负数、溢出 → InvalidArgument
//                    （object="QWEN4EXP_PREFILL_CHUNK"），submit 拒收且不建 job。
//   chunk ≥ prompt 长度 → 退整块（一次 PrefillChunk T=prompt_tokens）。
// 建议块 ≥ 8：H06 的聚组阈值按单次 moe_experts 调用的 tokens 计，块太小会削弱聚组。
// 只在 submit 读取（调度器路径）；QWEN4EXP_SCHEDULER 关时 generate 直通路径不读它。
HybridStatus qwen4exp_prefill_chunk_size(std::uint32_t* out,
                                         std::string_view task = "j04.scheduler");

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

// 块日志（观测：块次序/公平性/同模型分批/TTFT/时序断言用）：每次成功执行的块追加一条。
// J04c 起带时序（start_ns 为 steady_clock 纳秒时刻、elapsed_ns 为块耗时）：用于观测
// 长会话预填块之间插入短会话块（短请求在 prefill 阶段不被饿死）。分块预填时每个
// 预填块一条（kind=PrefillChunk、tokens=该块大小）。
struct Qwen4expSchedBlockLog {
    Qwen4expSchedJobId job = 0;
    Qwen4expBlockKind kind = Qwen4expBlockKind::PrefillChunk;
    std::uint32_t tokens = 0;
    std::uint32_t model = 0;        // 模型句柄（submit 的 model；默认 0）
    bool first_block = false;       // 该 job 的首块（TTFT 观测点）
    std::uint32_t wait_blocks = 0;  // 本块出队前就绪等待的块数（逻辑时钟差）
    std::uint64_t start_ns = 0;     // 块开始时刻（steady_clock 纳秒，J04c 观测）
    std::uint64_t elapsed_ns = 0;   // 块耗时（纳秒，J04c 观测）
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
    // （调度器不拥有会话；prune 后仍需调用方 clear/release）；须已 open。
    // position（J-int 联调修订）：0 = 新会话（与 generate_qwen4exp 同口径）；>0 只用于
    // J02 前缀检查点续起会话——prompt_ids/prompt_tokens 是从当前 position 起追加的
    // 「剩余 token」，容量检查 position + prompt_tokens ≤ max_ctx，终态 position =
    // 提交时 position + prompt_tokens + 已输出数（tokens_seen 同口径）；result 的
    // prompt_tokens/prompt_ids 只记本次提交追加的部分（不含续起前的 L 个 token）。
    // 线程：submit 只允许在调度线程调用（ready 就绪队列无锁；J05 须知：HTTP 线程
    // 要入队需经 J05 自己的线程安全请求队列/加锁，或推动 J04 给调度器加锁）。
    // 预填块：QWEN4EXP_PREFILL_CHUNK=0（默认）→ 整段 prompt 一块（一次 append，
    // T=prompt_tokens，J04a 现状）；>0 且 < prompt_tokens → 按该块大小切分（中间块
    // 跑完回就绪队列尾，块间可切换会话；最后一块的末行 logits 预测第一个生成 token）；
    // chunk ≥ prompt_tokens → 退整块。chunk 非法 → InvalidArgument（不建 job）。
    // 每个 job 由调度器创建一个块执行器（会话级 Scratch，容量 = 块上限：分块时为
    // chunk，否则 prompt_tokens）——logits 缓冲是 [块上限, vocab]（J04a 找茬 N5）。
    // should_cancel 可选（与 generate_qwen4exp 同口径：每块完成后、消费该块 logits
    // 之前检查；chunk>0 时每个预填块完成后各调用一次——中间预填块后命中即取消，剩余
    // prompt 块不再追加）。out_id 可空。
    // weight（J04b）：块配额权重，合法范围 1..kQwen4expSchedMaxWeight；rr 策略只接受 1
    // （其他值 InvalidArgument）；weighted/aging 下 weight>1 获得更多块配额（虚拟轮转；
    // 分块预填下按块计，中间预填块同样计入配额）。
    // model（J04b）：模型句柄（默认 0 = 单模型）；同模型分批——pickNext 优先当前模型的
    // 就绪 job，跨模型才切换（合成句柄用于多模型用例；单模型下恒 0、行为不变）。
    // 失败（参数非法/策略 env 非法/chunk env 非法/执行器分配失败）不建 job、不入队。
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
    // （取消检查 → [中间预填块：回队尾，不消费 logits] → 消费 logits → argmax →
    // 结束判定或回队尾）；返回是否执行了一步。队列空 → false。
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

    // 埋点（QWEN4EXP_PROFILE 开时有效）：把 job 关联到埋点请求 id（serve/generate 用）。
    void setProfileReq(Qwen4expSchedJobId id, std::int64_t req);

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
