// engine/qwen4exp_verify.hpp —— I02：因果块验证与首个不匹配纠正（贪心先行）。
//
// 权威设计：docs/engine/design/I-engine.md v1 §2.1（verify_draft 契约）、§2.2
// （confidence 透传）、§2.3（失败与边界）、§2.4（状态推进口径：commit 滚动重放
// 到 checkpoint+accepted）、§3.0（DraftSource / PromptState，共享头
// engine/qwen4exp_draft.hpp 为唯一结构定义）、§8-③（k>5 批量前向口径）。
// 任务卡：docs/engine/tasks/I.md I02「实现因果块验证与首个不匹配纠正，先做贪心」
// （验收：候选全错、部分正确、全对与逐步生成相同）。
//
// 语义总览（贪心 / argmax 对拍，无容差）：
//   会话在位置 p，last_logits 是「预测位置 p 的 logits」（prefill 末行或上一步
//   append 的输出，与 G10 greedy 在位置 p 使用的 row 逐位相同）。草稿块
//   D[0..k) 是草稿源对位置 p, p+1, …, p+k-1 的候选。
//   1) verify_draft 先 branch(All)（I01），对 D 做一次 T=k 的批量 append，拿到
//      [k, vocab] logits：行 i（0≤i<k）是「位置 p+i 之后」的输出，即预测位置
//      p+i+1 的 logits。
//   2) 逐位对拍：位置 p+0 用 last_logits 的 argmax 对 D[0]；位置 p+i（i≥1）用
//      批量行 i-1 的 argmax 对 D[i]。首个 argmax != D[i] 的位置即 m
//      （first_mismatch）；全对 m=k。若 eos_id>=0 且在 ≤m 的位置出现 argmax==eos，
//      在最先的 eos 位置截断。
//   3) 接受前 m 个（m∈[0,k]），第 m 位取主模型的 argmax 作为纠正 token
//      （m==k 时为 bonus token）。
//   4) 状态推进（一致部分接受，I01 B2 契约）：append 后 accept(All) 收分支，再
//      commit_qwen4exp_session(checkpoint → session, target = p+m)：从位置 p 的
//      checkpoint 逐 token 滚动重放 m 步，会话落在 p+m，状态与「不投机直接推进
//      m 步」逐位一致；重放末步输出（或 m==0 时的 last_logits）就是位置 p+m 的
//      精确 logits，其 argmax 即纠正/bonus token（== 逐步 greedy 的下一步）。
//   5) 调用方随后 append 纠正 token（T=1）得到位置 p+m+1 的 logits 继续下一轮；
//      全对时本轮产出 m+1 个已确认 token（m 个草稿 + bonus），全错时产出 1 个
//      （纠正 token == G10 的普通单步）。
//
// 写锁：本头 + qwen4exp_verify.cpp（新）；qwen4exp.hpp/cpp 只加 QWEN4EXP_SPEC 开关；
// 不碰 MoE/内核/布局（H 卡写锁）、不碰 I01 事务实现、不改共享头 qwen4exp_draft.hpp。
#ifndef ENGINE_QWEN4EXP_VERIFY_HPP
#define ENGINE_QWEN4EXP_VERIFY_HPP

#include "qwen4exp.hpp"
#include "qwen4exp_draft.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// I06 采样（纯追加）：verify_draft 的两种模式。
//   Greedy   ：I02 现验收的贪心契约（argmax 对拍；默认，行为与 I02 逐位不变）。
//   Sampling ：I06 采样验证——逐位按耦合拒绝校正接受/拒绝（q_d = δ_草稿 token，
//              口径见 qwen4exp_sampling.hpp 文件头 3)）；拒绝位从 max(p_t−q_d,0)
//              重采样（= p_t 条件于 != 草稿 token）；状态推进/commit 与贪心同口径。
// 设计：I-engine.md v3.1 §4.4。
enum class VerifyMode : std::uint8_t { Greedy = 0, Sampling = 1 };

// I06 采样参数/管线（定义在 qwen4exp_sampling.hpp；本头只前向声明，避免头循环）。
struct SamplingConfig;
class SamplingPipeline;

// 验证器单次接受的草稿块长度上限（设计 §2.1-5：k 建议 2–8；超出的草稿块拒收）。
inline constexpr std::uint32_t kQwen4expVerifyMaxBlock = 8;

// 投机生成的有效 k 上限默认值。降级条款（设计 §2.1-5）：若 k=6..8 的 T=k 批量前向
// 与逐 token 的 argmax 一致性用例不过，则改为 5。实测：合成栈 k=2..8 与真模型
// k=6/7/8 的 logits 均逐位一致、argmax 全一致（见 .runs/I02/REPORT.md），不降级，保持 8。
inline constexpr std::uint32_t kQwen4expSpecMaxBlock = 8;

// ---------------------------------------------------------------------------
// verify_draft：验证一个草稿块并把会话推进到「一致部分接受」边界 p + accepted
// ---------------------------------------------------------------------------

struct VerifyOptions {
    // eos_id >= 0：在最先出现 argmax==eos 的位置截断（不产出、不消费 eos）；
    // < 0：不做 eos 截断（只按 argmax 对拍）。
    std::int32_t eos_id = -1;
    // 本轮最多还能产出多少 token（generate 的 max_tokens - generated，>= 1；默认
    // 不限）。accepted >= emit_budget 时说明已接受草稿就能填满上限，commit 目标取
    // p + emit_budget - 1（照 G10 greedy 在 max_tokens 处不消费最后 emitted token）。
    // commit target 的统一上界：p + min(advance, accepted, emit_budget, max_ctx-p)，
    // 且 ≤ p+k（会话 append 后的 position）；预算边界在合法输入下必有
    // emit_budget ≤ accepted ≤ k ≤ max_ctx-p。
    std::uint32_t emit_budget = 0xFFFFFFFFu;
    // 拷贝验证批量 [k, vocab] logits 到 VerifyResult::draft_logits（逐位对拍用）。
    bool collect_draft_logits = false;
    // 拷贝纠正/bonus 位置的 logits（默认开：结果里始终给 bonus_logits）。
    bool collect_bonus_logits = true;
    // I06 采样模式（mode == VerifyMode::Sampling）必填：持有各策略实例与随机源的
    // 采样管线（verify_draft 用它构造 p_t 并消费随机数）。Greedy 模式不读。
    SamplingPipeline* pipeline = nullptr;
    // I-int 联调胶水（可选；默认 nullptr = 现行为零变化；验证判定逻辑不读它们）：
    const Qwen4expNextnHook* nextn = nullptr;           // 传给批量 append 与 commit 重放（I04 MTP）
    const Qwen4expLayerExport* batch_export = nullptr;  // 传给批量 append（I05 DFlash 特征导出）
    // I07 接受路径（QWEN4EXP_ACCEPT_MODE；默认 Replay = I02 现状零变化）：
    //   Replay  ：accept(All) → commit 滚动重放到 p+advance（重放 advance 步全层前向）。
    //   Truncate：不重放全层——批量 append 带 Qwen4expAcceptCapture 捕获 SSM/PLE 层输入，
    //             按首个不匹配截断（KV/indexer 清零尾部行 + 顺序状态重放 advance 步状态段）；
    //             checkpoint 不需要（可为空会话），correction/bonus logits 取批量行
    //             （与逐步行逐位一致，I02 §5 已证）。generate 循环按 env 设置本字段。
    Qwen4expAcceptMode accept_mode = Qwen4expAcceptMode::Replay;
};

struct VerifyResult {
    // ---- I06 采样纯追加字段（Greedy 模式保持默认值，I02 契约不变）----
    VerifyMode mode = VerifyMode::Greedy;      // 本次验证所用模式
    std::vector<std::int32_t> accepted_token;  // Sampling：实际接受的草稿 token（长度 == accepted，
                                               //   = draft.tokens[0..accepted)）；Greedy 留空
    std::uint32_t sampling_fallbacks = 0;      // Sampling：本次验证中回退贪心 argmax 的位置数
                                               //   （分布退化/数值不稳；观测量）
    // ---- I02 字段（语义按 mode 分述）----
    std::uint32_t draft_len = 0;       // 实际验证的草稿前缀长度 k（非法 id 截断后）
    std::uint32_t accepted = 0;        // 接受位数 s ∈ [0, k]（Greedy：argmax 相等位数；
                                       //   Sampling：概率接受位数 = 实际接受的草稿 token 数）
    std::uint32_t first_mismatch = 0;  // Greedy：首个 argmax != D[i] 的位置 m ∈ [0, k]；
                                       //   Sampling：首个拒绝/首个 eos 的位置（全接受 = k）
    std::int32_t bonus_token = 0;      // Greedy：位置 p+s 的主模型 argmax：s<k 纠正 token；
                                       //   s==k bonus。Sampling：位置 p+s 的采样 token
                                       //   （s<k 拒绝位从 p_t 条件于 != 草稿 token 重采样；
                                       //   s==k bonus 从 p_t 采样；eos 截断时 = eos）。
                                       //   Sampling 的 budget_stop 轮不采样 bonus：置 -1、
                                       //   bonus_logits 留空（不消费随机数，保持与逐步采样对齐）
    std::vector<float> bonus_logits;   // 位置 p+s 的精确 logits（collect_bonus_logits 时；
                                       //   budget_stop 时取验证批量行，仅作观测量、调用方不产出）
    bool eos_at_bonus = false;         // bonus_token == eos_id
    bool budget_stop = false;          // accepted >= emit_budget：提交到 p+emit_budget-1
                                       // （replayed = emit_budget-1；最后 emitted token 不消费）
    bool committed = false;            // 是否做了 branch→append→accept→commit（空块/非法首位=false）
    std::uint32_t committed_position = 0;  // 调用后 session.position
    std::uint32_t replayed = 0;        // commit 滚动重放步数（Replay 模式；Truncate 恒 0）
    // ---- I07 截断式接受（纯追加；Replay 模式保持默认值）----
    std::uint32_t advanced = 0;        // 本次实际推进的位置数 = committed_position − p
                                       //   （Replay == replayed；Truncate == advance）
    bool truncated = false;            // Truncate 且 advance < k（真的做了截断：清零尾行 +
                                       //   状态重放 advance 步）；全对（advance == k）为 false
    std::uint32_t truncate_steps = 0;  // Truncate：状态重放步数（== advance；0 = 未重放）
    double truncate_wall_sec = 0.0;    // Truncate：截断（清行 + 快照恢复 + 状态重放）墙钟
    double verify_wall_sec = 0.0;      // 验证耗时计数（观测量，不做计时结论）
    std::vector<std::vector<float>> draft_logits;  // collect_draft_logits 时：k 行
};

// 验证草稿块并推进会话。前置：
//   - session 已 open、无活动事务分支、tokens_seen.size()==position==p；
//   - checkpoint 已 open（同 plan/max_ctx），是 session 在位置 p 的 fork
//     （fork_qwen4exp_session(session → checkpoint)），无活动分支；
//     （空草稿块/首位非法时不使用 checkpoint，也不要求它已 fork。）
//   - last_logits 长度 vocab 的 f32：预测位置 p 的 logits。
// 行为（非空块）：branch(All) → append(D[0..k), T=k) → 对拍 → accept(All) →
//   commit(checkpoint → session, target = p+accepted [或 p+emit_budget-1])。
// 调用后：session.position == committed_position（正常 = p+accepted），状态与
//   「直接推进 accepted 步」逐位一致；无活动分支；checkpoint 不变。
// 空草稿块（tokens 空）：不改会话（committed=false），结果等价单步：
//   accepted=0, first_mismatch=0, bonus_token=argmax(last_logits)。
// 失败：commit 失败时 session 状态不保证（同 G10 commit 口径）；append 失败时尽力
//   discard(All) 恢复（KV/indexer 失败前已写入的行不在 high-water 内、可能残留，
//   调用方应放弃该会话或从 checkpoint 重来，与 G10 append 失败同口径）。
//   draft.tokens.size() > kQwen4expVerifyMaxBlock 或 p + size > max_ctx 时拒收
//   （InvalidArgument / CapacityExceeded）。
// 时序契约（找茬 N1，给 I03/I04/I05/I07 的直接调用方）：
//   - 草稿源 `DraftSource::draft(PromptState)` 只能在「上一轮已 commit 落定后的非分支期」
//     调用（即本函数返回之后、下一次 branch 之前）；本函数内部 branch 活动期间不得调
//     draft/把候选写进会话历史（I01 契约：活动分支期间 fork/commit 拒收；未验证候选
//     不得进入 tokens_seen/输出）。generate_qwen4exp_spec 的循环满足该时序。
//   - `PromptState.last_hidden_ptr` 当前恒传 0（I02 不导出末位 hidden；I04/I05 接入时
//     再补导出契约与形状）。
//   - `last_logits` 是调用方持有的宿主 f32 [vocab] 副本（预测位置 p），不依赖会话/池
//     缓冲；本函数不修改它，accept/discard/commit 也不会使其失效。
//   - 候选合法性（找茬 N6）：`draft.tokens` 可能含 eos 或越界 id（`<0` / `>=vocab`）：
//     越界 id 无法送进嵌入表 → 验证器在首个越界位截断合法前缀并视作该位不匹配；
//     非法 id 永不进入 `bonus_token`/输出。eos 由 `options.eos_id` 统一处理（见上）。
// I02 原签名（Greedy 默认路径，一字不改）：
HybridStatus verify_draft(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                          const Qwen4expPlan& plan, const Qwen4expWeights& weights,
                          Qwen4expSession& session, const Qwen4expSession& checkpoint,
                          const DraftBlock& draft, const float* last_logits, VerifyResult& out,
                          const VerifyOptions& options = {}, std::string_view task = "i02.verify");

// I06 采样扩展（纯追加重载，设计 §4.4「verify_draft 加 mode 参数（默认 Greedy）」）：
//   mode == Greedy  ：与上面的原签名逐位同一实现。
//   mode == Sampling：需要 options.pipeline 非空（采样管线持有各策略实例与随机源）。
//     - 逐位 i=0..k-1：p_t[i] = pipeline 从位置 p+i 的 logits（i==0 取 last_logits，
//       i>=1 取验证批量行 i-1）构造的分布（温度→top-k→top-p→softmax）；
//       耦合步：抽 1 个 u，y = inverseCdf(p_t[i], u)；y == draft.tokens[i] → 接受；
//       y != draft.tokens[i] → 拒绝（accepted = i，bonus_token = y）；
//       eos_id >= 0 且 y == eos_id → 在该位置停止（accepted = i，bonus_token = eos，
//       eos_at_bonus = true，不产出 eos）；分布退化 → 回退贪心 argmax（不消费随机数，
//       sampling_fallbacks++）。
//     - 全部 k 位接受且未到预算边界：bonus 从位置 p+k 的精确 logits（commit 重放末步）
//       采样（1 个 u）；budget_stop 轮不采样 bonus、不消费随机数（bonus_token = -1）。
//     - 拒绝/eos 位：bonus_logits = 位置 p+s 的精确 logits（s==0 取 last_logits，否则
//       commit 重放末步）；bonus_token 与批量行采样结果一致（T=k 批量行 == T=1 逐步行，
//       I02 §5 已证逐位一致）。
//     - accepted_token = 已接受草稿 token；状态推进（commit 滚动重放到 p+accepted，
//       budget_stop 时 p+emit_budget-1）与贪心同口径；空块/首位非法 → 单步采样
//       （bonus_token = 从 last_logits 采样的 token，committed=false）。
HybridStatus verify_draft(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                          const Qwen4expPlan& plan, const Qwen4expWeights& weights,
                          Qwen4expSession& session, const Qwen4expSession& checkpoint,
                          const DraftBlock& draft, const float* last_logits, VerifyResult& out,
                          VerifyMode mode, const VerifyOptions& options = {},
                          std::string_view task = "i02.verify");

// ---------------------------------------------------------------------------
// ScriptedDraftSource：确定性测试草稿源（实现共享头 DraftSource 接口）
// ---------------------------------------------------------------------------
// I02 先用「固定/随机测试源」验证接口；I03/I04/I05 实现真实源。本测试源持有一条
// 参考链 chain[0..N)（chain[i] = 从起始位置 base_position 起第 i 个生成 token 的
// 真值）与逐轮注入表 schedule（按 draft() 调用次数循环取用）：
//   AllCorrect：D[j] = chain[i+j]（全对）；
//   Partial(m)：前 m 位 = chain[i+j]，第 m 位起取错 token（wrong != chain）；
//   AllWrong  ：全部取错 token（首不匹配 m=0）；
//   Empty     ：返回空 DraftBlock（空块退回单步）。
// 草稿块长度取 min(block_len, chain 剩余)；chain 用尽或 position < base_position 时
// 返回空块。wrong token 取 (t+1)%n_vocab（保证 != t，且对 chain 真值必然不匹配）。
struct DraftInjection {
    enum class Pattern : std::uint8_t { AllCorrect = 0, Partial = 1, AllWrong = 2, Empty = 3 };
    Pattern pattern = Pattern::AllCorrect;
    std::uint32_t partial_m = 1;  // Partial：前 partial_m 位正确，第 partial_m 位起错
};

class ScriptedDraftSource final : public DraftSource {
public:
    ScriptedDraftSource(std::string name, std::vector<std::int32_t> chain, std::uint32_t block_len,
                        std::vector<DraftInjection> schedule, std::uint32_t base_position = 0);

    ScriptedDraftSource(std::string name, std::vector<std::int32_t> chain, std::uint32_t block_len,
                        DraftInjection injection, std::uint32_t base_position = 0)
        : ScriptedDraftSource(std::move(name), std::move(chain), block_len,
                              std::vector<DraftInjection>{injection}, base_position) {}

    std::string name() const override { return name_; }
    DraftBlock draft(const PromptState& st, const Qwen4expPlan& plan,
                     std::string_view task = "i02.draft") override;
    std::uint32_t max_block() const override { return block_len_; }
    bool available() const override { return true; }

    std::uint64_t calls() const { return calls_; }  // draft() 被调用次数（开关关态应保持 0）

private:
    std::string name_;
    std::vector<std::int32_t> chain_;
    std::uint32_t block_len_ = 0;
    std::vector<DraftInjection> schedule_;
    std::uint32_t base_position_ = 0;
    std::uint64_t calls_ = 0;
};

// ---------------------------------------------------------------------------
// I-int 联调胶水（可选；默认 nullptr = 现行为零变化）
// ---------------------------------------------------------------------------
// 草稿源与 generate 循环之间的接入点（三源：lookup 不需要胶水；MTP 内联 nextn 需要
// attach + 每次 append/commit 带钩子 + PromptState.last_hidden_ptr = 预测槽；DFlash 需要
// 中间层导出 + 上下文特征喂入 + 每轮 anchor）。驱动（engine/qwen4exp_int.cpp 的
// generate_qwen4exp_spec_integrated）构造并填充本结构，循环在固定位置回调；全部回调
// 为空 = 与 I02 原循环逐位相同（QWEN4EXP_SPEC 关态更不触碰）。
// I07 自适应：每轮结束后的观测（观测量；循环在 verify + 产出 + 纠正 append 之后回调）。
struct Qwen4expRoundObservation {
    const char* source = nullptr;   // 本轮草稿源名（DraftBlock.source；空块 = 源名或 ""）
    std::uint32_t draft_len = 0;
    std::uint32_t accepted = 0;
    std::uint32_t emitted = 0;      // 本轮 emitted 的已确认 token 数（含纠正/bonus）
    std::uint32_t replayed = 0;
    std::uint32_t advanced = 0;
    bool truncated = false;
    double draft_wall_sec = 0.0;    // source->draft() 墙钟
    double verify_wall_sec = 0.0;   // verify_draft 墙钟（含批量 append + commit/截断）
    double round_wall_sec = 0.0;    // 本轮总墙钟（draft + verify + 产出 + 纠正 append）
    double correction_wall_sec = 0.0;  // 纠正/bonus 单步 append 墙钟
};

struct Qwen4expSpecGlue {
    void* ctx = nullptr;
    // MTP：attach 会话（prefill 前对主会话、checkpoint open 后对 checkpoint；fork/commit
    // 要求两边 clear_ranges 布局一致）。nullptr = 不需要。
    bool (*attach_session)(void* ctx, rt::BufferPool& pool, Qwen4expSession& session,
                           std::string* err) = nullptr;
    // MTP：传给每次 append_qwen4exp_session / commit_qwen4exp_session 的 nextn 钩子。
    const Qwen4expNextnHook* hook = nullptr;
    // MTP：PromptState.last_hidden_ptr 取值（= MtpDraftSource::prediction_buffer(session)）。
    std::int32_t (*prompt_hidden_ptr)(void* ctx, const Qwen4expSession& session) = nullptr;
    // DFlash：要导出的中间层（空 = 不导出）。非空且 feed_features 非空时：prefill、
    // 验证批量 append、纠正单步 append 都带 Qwen4expLayerExport（outs_host 指向循环内
    // 分配的 [rows, n_embd] 主机数组），随后把 [tokens, layers*n_embd] 的 concat 特征
    // 回调 feed_features（层序 = export_layers）。
    std::vector<std::uint32_t> export_layers;
    bool (*feed_features)(void* ctx, const float* concat, std::uint32_t tokens,
                          std::uint32_t pos_start, std::string* err) = nullptr;
    // DFlash：每次 draft() 之前回调（设置 anchor = 主模型对当前位置的 argmax）。
    bool (*before_draft)(void* ctx, const Qwen4expSession& session, const float* last_logits,
                         std::uint32_t vocab, std::string* err) = nullptr;
    // I07 自适应：每轮结束后回调（可选；nullptr = 不观测）。只读观测，不改循环行为。
    void (*on_round)(void* ctx, const Qwen4expRoundObservation& obs) = nullptr;
    // K02 重叠实验（可选；nullptr = 不观测、不启用重叠）：按「假设的下一轮状态」产草稿的
    // 只读回调——由后台线程在 verify（GPU）期间调用，实现必须只读、不改源/会话状态
    // （见 DFlashDraftSource::speculative_draft）。仅当 QWEN4EXP_K02_OVERLAP=1 时循环才用。
    bool (*spec_draft)(void* ctx, std::uint32_t position_hat, std::int32_t anchor_hat,
                       DraftBlock* out) = nullptr;
};

// ---------------------------------------------------------------------------
// generate_qwen4exp_spec：投机贪心生成循环（开关 QWEN4EXP_SPEC）
// ---------------------------------------------------------------------------
// 开关（engine::qwen4exp_spec_enabled()，env QWEN4EXP_SPEC，默认 0）：
//   0 / 未设：不进入投机循环，直接委托 generate_qwen4exp（G10 原路径，零变化）；
//             source 不被调用（draft_calls 保持 0），out.spec_active=false。
//   1       ：prefill（G10 同款）→ 循环 { source.draft() → fork checkpoint →
//             verify_draft → 产出 accepted 草稿 + 纠正/bonus token → append 纠正
//             token 取下一步 logits }。草稿源为空/不可用/空块 → 该轮退回单步
//             （verify_draft 空块路径 == G10 单步，token 与 logits 逐位一致）。
//   取消（should_cancel）与 eos / max_tokens 停止条件与 G10 同口径。
//   I06：QWEN4EXP_SPEC=1 且 QWEN4EXP_SAMPLING=1 时委托 generate_qwen4exp_spec_sampling
//   （采样投机循环，见 qwen4exp_sampling.hpp）；QWEN4EXP_SAMPLING 未设/其他 → 本贪心
//   循环逐位不变（零变化）。QWEN4EXP_SPEC=0 → 仍直接委托 G10 greedy。
struct Qwen4expSpecConfig {
    std::uint32_t block_len = 4;                         // 请求草稿块长 k
    std::uint32_t max_block_cap = kQwen4expSpecMaxBlock; // 有效 k 上限
    bool collect_step_logits = false;  // 收集每个 emitted token 的预测 logits（逐位对拍用）
    // true：把每轮观测量写入 out.rounds（默认）；false：out.rounds 保持为空，但
    // out.stats 仍完整累计（rounds/verify_ops/replay_steps 等不受影响）。
    bool collect_rounds = true;
    bool collect_draft_logits = false; // 额外保留每轮验证批量 logits 行
    // I06 采样（纯追加；仅 QWEN4EXP_SPEC=1 且 QWEN4EXP_SAMPLING=1 时生效）：
    //   sampling == nullptr → 默认 SamplingConfig{}（温度 1.0，top-k/top-p 关）；
    //   sampling_seed → 随机源种子（同 seed 同策略逐位可复现）。
    // QWEN4EXP_SAMPLING 关（默认）时这两个字段不被读取，贪心路径零变化。
    const SamplingConfig* sampling = nullptr;
    std::uint64_t sampling_seed = 0;
    // I-int 联调胶水（可选；默认 nullptr = 现行为零变化；仅 SPEC 开且无采样时生效）。
    const Qwen4expSpecGlue* glue = nullptr;
};

struct Qwen4expSpecRound {
    std::uint32_t draft_len = 0;         // 本轮草稿块长度（source 给出，截断后）
    std::uint32_t accepted = 0;          // accepted（eos 截断后）
    std::uint32_t first_mismatch = 0;    // 首个不匹配位置 m
    std::int32_t correction_token = 0;   // 纠正/bonus token（== 逐步 greedy 的下一步）
    bool correction_emitted = false;     // 是否作为输出 emitted
    bool correction_is_eos = false;      // correction == eos_id
    bool budget_stop = false;            // 本轮 accepted >= max_tokens 剩余（预算边界）：
                                         //   commit 到 p+accepted-1，最后 emitted token 不消费
                                         //   （同 G10 max_tokens 口径），replayed=accepted-1
    std::uint32_t emitted = 0;           // 本轮 emitted token 数
    std::uint32_t replayed = 0;          // commit 重放步数（budget_stop 时 = accepted-1）
    std::uint32_t position_before = 0;
    std::uint32_t position_after = 0;
    double verify_wall_sec = 0.0;        // 本轮流验证墙钟（观测量）
    // ---- I07 纯追加 ----
    bool truncated = false;              // 本轮走了截断式接受（advance < draft_len）
    std::uint32_t advanced = 0;          // 本轮推进位置数（replay: == replayed；truncate: == advance）
    std::uint32_t truncate_steps = 0;    // 截断重放的状态步数（== advanced）
    double truncate_wall_sec = 0.0;      // 截断（清行 + 快照恢复 + 状态重放）墙钟
    double draft_wall_sec = 0.0;         // source->draft() 墙钟
    double round_wall_sec = 0.0;         // 本轮总墙钟（draft + verify + 产出 + 纠正 append）
    // ---- K02 重叠实验（纯追加；重叠关时恒 false/0）----
    bool k02_spec_used = false;          // 本轮草稿来自上一轮 verify 期间的投机（命中采用）
    bool k02_spec_started = false;       // 本轮 verify 期间发起了下一轮投机草稿线程
    bool k02_spec_hit = false;           // 本轮发起的投机假设成立（下一轮可用）
    double k02_join_wait_sec = 0.0;      // 本轮主线程 join 等投机线程的额外阻塞墙钟
};

struct Qwen4expSpecStats {
    std::uint64_t rounds = 0;
    std::uint64_t draft_calls = 0;       // source->draft() 调用次数
    std::uint64_t empty_blocks = 0;      // 空块轮数（退回单步）
    std::uint64_t drafted_tokens = 0;    // 各轮草稿块长度之和
    std::uint64_t accepted_tokens = 0;   // 实际 emitted 的草稿接受 token 数
    std::uint64_t correction_tokens = 0; // 实际 emitted 的纠正/bonus token 数
    std::uint64_t bonus_tokens = 0;      // accepted == draft_len 的轮数（bonus）
    std::uint64_t replay_steps = 0;      // commit 重放步数之和
    std::uint64_t verify_ops = 0;        // verify_draft 调用次数
    double verify_wall_sec = 0.0;        // 验证累计墙钟（观测量，不做计时结论）
    double generate_wall_sec = 0.0;      // 整次生成墙钟（观测量）
    // ---- I07 纯追加 ----
    std::uint64_t truncated_rounds = 0;  // 走截断式接受的轮数（advance < draft_len）
    std::uint64_t truncate_steps = 0;    // 截断状态重放步数之和（== 截断轮的 advanced 之和）
    double truncate_wall_sec = 0.0;      // 截断累计墙钟
    double draft_wall_sec = 0.0;         // source->draft() 累计墙钟
    double prefill_wall_sec = 0.0;       // prefill append 墙钟（decode 循环 = generate_wall_sec − 本项）
    // ---- K02 重叠实验（纯追加；重叠关时恒 0）----
    std::uint64_t k02_jobs = 0;          // 发起的投机草稿线程数（每次 verify 至多 1 个）
    std::uint64_t k02_hits = 0;          // 假设成立（下一轮位置+anchor 一致）的投机草稿数
    std::uint64_t k02_misses = 0;        // 假设不成立、作废的投机草稿数
    std::uint64_t k02_dropped = 0;       // 已发起但生成在判定前结束（预算/eos）的投机草稿数
    std::uint64_t k02_used = 0;          // 实际被下一轮采用的投机草稿数（≤ hits）
    std::uint64_t k02_pos_match = 0;     // 假设的位置成立（advanced == s_hat）的 job 数
    std::uint64_t k02_anchor_match = 0;  // 假设的 anchor 成立（下一轮 anchor == anchor_hat）的 job 数
    double k02_spec_wall_sec = 0.0;      // 投机草稿线程墙钟合计（全部 job）
    double k02_wasted_wall_sec = 0.0;    // 作废（miss）的投机草稿墙钟合计 = 错误分支浪费
    double k02_join_wait_sec = 0.0;      // 主线程 join 额外阻塞墙钟合计（> verify 窗口的部分）
    double k02_saved_wall_sec = 0.0;     // 命中时藏进 verify 窗口的墙钟合计（thread_wall − join_block）
    double k02_overlap_wall_sec = 0.0;   // 投机线程与 verify 实际并发重叠的墙钟合计
    double k02_spawn_wall_sec = 0.0;     // 起线程的调用开销合计（std::thread 构造）
};

struct Qwen4expSpecResult {
    std::uint32_t prompt_tokens = 0;
    std::vector<std::int32_t> tokens;      // 生成的 token（不含 prompt、不含 eos）
    std::vector<std::int32_t> prompt_ids;
    std::string finish_reason = "length";  // "eos" | "length" | "cancelled"
    std::vector<std::vector<float>> step_logits;  // collect_step_logits 时：每个 emitted token
    std::vector<Qwen4expSpecRound> rounds;
    Qwen4expSpecStats stats;
    bool cancelled = false;
    bool spec_active = false;              // false = 开关关，走 G10 路径
    // I06 采样观测量（纯追加；贪心路径恒为 0）：
    std::uint64_t sampling_draws = 0;      // 随机源累计抽取次数（每个产出/停止位置 1 次）
    std::uint64_t sampling_fallbacks = 0;  // 分布退化回退贪心 argmax 的位置数
};

HybridStatus generate_qwen4exp_spec(rt::PipelineCache& cache, rt::QueueSet& queues,
                                    rt::BufferPool& pool, const Qwen4expPlan& plan,
                                    const Qwen4expWeights& weights, Qwen4expSession& session,
                                    const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                                    std::int32_t eos_id, std::uint32_t max_tokens,
                                    DraftSource* source, const Qwen4expSpecConfig& config,
                                    Qwen4expSpecResult& out,
                                    const std::function<bool()>& should_cancel = {},
                                    std::string_view task = "i02.spec");

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_VERIFY_HPP
