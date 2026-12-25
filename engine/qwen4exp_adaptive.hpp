// engine/qwen4exp_adaptive.hpp —— I07 自适应选择器（按已确认 token/耗时切换/停用/恢复）。
//
// 任务卡：docs/engine/tasks/I.md I07「比较关闭、不同预测器和合法块长，按已确认 token/耗时
// 切换；验收：含失败重算和停用成本；低命中样例不持续误选」。设计稿 I-engine.md v3.1 §7
// （比较维度 / 切换决策口径 / 低命中防误选）。
//
// 两部分：
//   1) AdaptiveSelector（纯逻辑，无 runtime 依赖）：维护每个候选 (源, 块长 k) 的滚动窗口
//      （最近 N 轮的 drafted / accepted / emitted / round_sec），用成本模型把「接受率 +
//      每源成本」换算成「已确认 token/秒」，据此切换 / 停用（退避）/ 探测恢复；带迟滞
//      （切换需连续 switch_confirm 次领先 ≥ switch_margin）与停用退避（backoff_rounds 轮，
//      连续失败翻倍，封顶 max_backoff_rounds）。低命中样例（如 DFlash 弱源）在 min_rounds
//      轮内被停用，之后每个退避周期最多探测 min_rounds 轮，不会持续误选。
//   2) AdaptiveDraftSource（DraftSource 包装）：持有多个候选源，draft() 时问选择器「下一轮
//      选谁」（-1 = 关闭 → 返回空块 → 循环退回单步），把该源产出的草稿块裁到候选块长 k；
//      onRound() 接收每轮观测（glue.on_round 回调）喂回选择器。
//
// 成本模型（与 verify 的两条接受路径对应）：
//   一轮的已确认 token 数期望 E[1 + m]，m = 接受草稿位数，E[m] = Σ_{i=1..k} p^i（p = 窗口
//   接受率 = accepted / drafted；各位置独立同分布的近似，k 位全对概率 p^k）。
//   一轮成本：
//     draft 成本     c_draft[source]（lookup ≈0；mtp 内联 nextn 计入 verify；dflash CPU 前向）
//     verify 成本    c_verify(k) = verify_fixed + k·verify_per_token（T=k 批量 append 一次）
//     重算/截断成本  replay   ：E[m] · replay_step（每接受位重放一次 T=1 全层前向）
//                    truncate ：trunc_fixed + E[m] · trunc_per_token（只重放 SSM/PLE 状态段）
//     纠正位成本     c_correction（纠正/bonus token 的 T=1 append）
//   rate(candidate) = (1 + E[m]) / (draft + verify(k) + 重算成本 + correction)  [已确认 token/秒]
//   关闭基线 rate(off) = 1 / step_sec（每步 1 个已确认 token）。
// 依据（实测见 .worktrees/I07/.runs/I07/REPORT.md）：H07-tuned decode_t1 基线 454.5 ms/token
// （step_sec ≈ 0.455 s）；T=k 批量 verify 与截断/重放成本取 I07 对比矩阵的实测值。
#ifndef ENGINE_QWEN4EXP_ADAPTIVE_HPP
#define ENGINE_QWEN4EXP_ADAPTIVE_HPP

#include "qwen4exp_draft.hpp"
#include "qwen4exp_verify.hpp"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace engine {

// 候选 = (源名, 合法块长 k)。源名与 DraftSource::name() 一致："lookup"|"mtp"|"dflash"。
struct AdaptiveCandidate {
    std::string source;
    std::uint32_t k = 1;
};

// 成本模型（单位：秒；默认值 = H07-tuned decode_t1 基线量级 + I07 矩阵实测，见 REPORT §4）。
struct AdaptiveCostModel {
    // 数值取 I07 对比矩阵实测（H07-tuned decode_t1 组合、短上下文；见 REPORT §5.3）：
    //   step_sec   ：ho_dec_en 关闭格 15 步 4.79 s → 0.32 s/步（取 0.34 保守）
    //   verify(k)  ：T=k 批量 verify（含捕获）实测 T=3 ≈0.7 s、T=8 ≈1.0–1.2 s → 0.30 + 0.085·k
    //   trunc      ：截断状态段重放实测 9–60 ms → 0.010 + 0.006·E[m]
    //   dflash     ：I05 实测 CPU 前向 3.97–4.10 s/步
    double step_sec = 0.34;              // 关闭基线：一次 T=1 decode 前向（含 wait）
    double verify_fixed_sec = 0.30;      // T=k 批量验证 append 的固定开销
    double verify_per_token_sec = 0.085; // T=k 批量验证 append 的每 token 增量
    double draft_sec_lookup = 0.0005;    // lookup：纯 CPU n-gram（微秒级）
    double draft_sec_mtp = 0.0;          // mtp：内联 nextn 在 append 里跑（计入 verify）
    double draft_sec_dflash = 4.0;       // dflash：I05 实测 CPU 前向 3.97–4.10 s/步
    double trunc_fixed_sec = 0.010;      // 截断：快照恢复 + 清尾行 + 小缓冲固定开销
    double trunc_per_token_sec = 0.006;  // 截断：每个接受位重放 SSM/PLE 状态段
    double replay_step_sec = 0.34;       // replay：每个接受位重放一次 T=1 全层前向
    double correction_sec = 0.34;        // 纠正/bonus 位的 T=1 append
};

struct AdaptiveConfig {
    std::uint32_t window = 8;             // 滚动窗口 N 轮（每候选）
    std::uint32_t min_rounds = 2;         // 候选被评估/停用前的最小观测轮数
    std::uint32_t min_drafted = 4;        // 最小草稿 token 样本（防小样本）
    // 窗口接受率低于此 → 停用该候选 backoff_rounds 轮（退避）。
    // 依据：截断路径的盈亏平衡接受率 p* = 解 (1 + E[m](p)) / cost(p) = 1/step_sec；
    // 用实测成本常数（AdaptiveCostModel）得 k=4 p* ≈ 0.73、k=8 p* ≈ 0.77（REPORT §5.3），
    // 低于 p* 的候选在 H07-tuned 基线上不可能净胜 → 阈值取 0.78（= 最大的 p* 向上取整）。
    double accept_threshold = 0.78;
    std::uint32_t backoff_rounds = 8;     // 停用 N 轮后允许探测（连续失败翻倍）
    std::uint32_t max_backoff_rounds = 64;
    double switch_margin = 0.15;          // 迟滞：切换需预测速率超过当前 ≥15%
    std::uint32_t switch_confirm = 2;     // 迟滞：连续 switch_confirm 次评估领先才切
    std::uint32_t recheck_rounds = 4;     // 关闭态：每隔 N 轮重探一次最佳候选
    bool truncate = true;                 // 成本模型按截断路径（false = replay 重放路径）
};

// 一轮观测（由 AdaptiveDraftSource::onRound 喂入）。
struct AdaptiveObservation {
    std::uint32_t draft_len = 0;
    std::uint32_t accepted = 0;
    std::uint32_t emitted = 0;
    double round_sec = 0.0;
};

// 纯逻辑自适应选择器（确定性；同一观测序列 → 同一选择序列，可单测）。
class AdaptiveSelector {
public:
    AdaptiveSelector(std::vector<AdaptiveCandidate> cands, AdaptiveConfig cfg = {},
                     AdaptiveCostModel cost = {});

    // 每轮结束后喂观测：cand = 本轮实际跑的候选下标（-1 = 关闭/单步，仍推进轮计数，
    // 退避计时靠它到期）。
    void observe(int cand, const AdaptiveObservation& obs);

    // 下一轮选择：返回候选下标；-1 = 关闭（单步，不出草稿）。
    int choose();

    // ---- 诊断 / 测试 ----
    const std::vector<AdaptiveCandidate>& candidates() const { return cands_; }
    const AdaptiveConfig& config() const { return cfg_; }
    const AdaptiveCostModel& cost() const { return cost_; }
    std::uint32_t rounds() const { return round_; }
    int active() const { return active_; }
    // 源级查询（I07 自适应胶水用）：某源是否还有「可跑」的候选（不在退避/未判 hopeless）。
    // 自适应驱动层据此开关该源的胶水（MTP nextn hook / DFlash 特征喂入）——停用/永不选的
    // 源不付每步的胶水成本（停用成本口径：停用 = 不再花它的每步成本，只付一次性加载）。
    bool sourceEligible(const std::string& source) const;
    bool sourceActive(const std::string& source) const;
    std::uint32_t windowRounds(int cand) const;   // 窗口内观测轮数
    std::uint32_t windowDrafted(int cand) const;  // 窗口内草稿 token 数
    std::uint32_t windowAccepted(int cand) const; // 窗口内接受 token 数
    double windowAcceptRate(int cand) const;      // 窗口接受率（无样本 → 0）
    double expectedAccepted(int cand, double p) const;  // E[m] = Σ_{i=1..k} p^i
    double predictedTokensPerSec(int cand) const;       // 成本模型预测（无样本 → 0）
    double offTokensPerSec() const { return 1.0 / cost_.step_sec; }
    bool isDisabled(int cand) const;              // 当前在退避期内
    std::uint32_t backoffOf(int cand) const { return backoff_[cand]; }

private:
    struct Obs {
        std::uint32_t drafted = 0;
        std::uint32_t accepted = 0;
        std::uint32_t emitted = 0;
        double sec = 0.0;
    };
    bool hasEnoughSamples(int cand) const;
    void clearWindow(int cand);
    void disable(int cand);

    std::vector<AdaptiveCandidate> cands_;
    AdaptiveConfig cfg_;
    AdaptiveCostModel cost_;
    std::vector<std::deque<Obs>> win_;
    std::vector<std::uint32_t> disabled_until_;  // round_ 编号：< 它 = 退避中
    std::vector<std::uint32_t> backoff_;         // 当前退避长度（连续失败翻倍）
    std::vector<std::uint32_t> wins_;            // 连续领先次数（切换迟滞）
    std::vector<bool> explored_;                 // 是否已完成过一轮观测（含被停用）
    std::uint32_t offWins_ = 0;                  // 连续「低于关闭基线」次数
    std::uint32_t round_ = 0;
    int active_ = -1;
    bool probing_ = false;                       // active_ 是否为恢复探测轮
    bool started_ = false;
};

// ---------------------------------------------------------------------------
// AdaptiveDraftSource：多候选源的 DraftSource 包装（draft() 问选择器选谁）
// ---------------------------------------------------------------------------
class AdaptiveDraftSource final : public DraftSource {
public:
    struct Entry {
        std::string source;
        std::uint32_t k = 1;
        DraftSource* impl = nullptr;  // 不持有；生命周期由调用方保证
    };

    AdaptiveDraftSource(std::vector<Entry> entries, AdaptiveConfig cfg = {},
                        AdaptiveCostModel cost = {});

    std::string name() const override { return "adaptive"; }
    // 候选里最大的块长上界（循环据此算 kReq；实际块长由 draft() 按选择器选中的 k 裁剪）。
    std::uint32_t max_block() const override;
    bool available() const override { return !entries_.empty(); }
    DraftBlock draft(const PromptState& st, const Qwen4expPlan& plan,
                     std::string_view task = "i07.adaptive") override;

    // 每轮观测（glue.on_round → 本函数）：喂给选择器（cand = 本轮 draft() 时选中的下标）。
    void onRound(const Qwen4expRoundObservation& obs);
    const AdaptiveSelector& selector() const { return sel_; }
    int current() const { return current_; }

private:
    std::vector<Entry> entries_;
    AdaptiveSelector sel_;
    int current_ = -1;
};

// 成本模型：按接受率 p 与候选 (源, k) 算预测速率（暴露给测试/报告；与 Selector 同一实现）。
double adaptive_predicted_rate(const AdaptiveCandidate& cand, double accept_rate,
                               const AdaptiveConfig& cfg, const AdaptiveCostModel& cost);
// 盈亏平衡接受率：rate(p) == off 的最小 p（无解返回 1.0）。二分求解，供阈值依据。
double adaptive_breakeven_accept(const AdaptiveCandidate& cand, const AdaptiveConfig& cfg,
                                 const AdaptiveCostModel& cost);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_ADAPTIVE_HPP
