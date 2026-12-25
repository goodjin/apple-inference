// engine/qwen4exp_adaptive.cpp —— I07 自适应选择器 + AdaptiveDraftSource 实现。
// 口径与依据见 qwen4exp_adaptive.hpp 文件头；纯逻辑（无 runtime 调用），可在合成观测序列上单测。
#include "qwen4exp_adaptive.hpp"

#include <algorithm>
#include <cmath>

namespace engine {
namespace {

// disabled_until_ 的哨兵值：候选被乐观预筛判为「永不选」（不接受率多高都亏）。
constexpr std::uint32_t kHopeless = 0xFFFFFFFFu;

double draftCostOf(const std::string& source, const AdaptiveCostModel& cost) {
    if (source == "lookup") return cost.draft_sec_lookup;
    if (source == "mtp") return cost.draft_sec_mtp;
    if (source == "dflash") return cost.draft_sec_dflash;
    return 0.05;  // 未知源：保守按 50 ms 计
}

}  // namespace

double adaptive_predicted_rate(const AdaptiveCandidate& cand, double accept_rate,
                               const AdaptiveConfig& cfg, const AdaptiveCostModel& cost) {
    const double p = std::min(1.0, std::max(0.0, accept_rate));
    double em = 0.0;
    double pw = 1.0;
    for (std::uint32_t i = 0; i < cand.k; ++i) {
        pw *= p;
        em += pw;
    }
    const double draft = draftCostOf(cand.source, cost);
    const double verify = cost.verify_fixed_sec + static_cast<double>(cand.k) * cost.verify_per_token_sec;
    // 失败重算 / 截断成本：replay 每个接受位重放一次 T=1 全层前向；truncate 只重放
    // SSM/PLE 状态段（固定 + 每接受位）。期望接受位 E[m] 作为重放步数。
    const double recompute = cfg.truncate
                                 ? (cost.trunc_fixed_sec + em * cost.trunc_per_token_sec)
                                 : (em * cost.replay_step_sec);
    const double total = draft + verify + recompute + cost.correction_sec;
    if (total <= 0.0) return 0.0;
    return (1.0 + em) / total;
}

double adaptive_breakeven_accept(const AdaptiveCandidate& cand, const AdaptiveConfig& cfg,
                                 const AdaptiveCostModel& cost) {
    const double off = 1.0 / cost.step_sec;
    if (adaptive_predicted_rate(cand, 1.0, cfg, cost) <= off) return 1.0;
    double lo = 0.0;
    double hi = 1.0;
    for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (adaptive_predicted_rate(cand, mid, cfg, cost) >= off) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

AdaptiveSelector::AdaptiveSelector(std::vector<AdaptiveCandidate> cands, AdaptiveConfig cfg,
                                   AdaptiveCostModel cost)
    : cands_(std::move(cands)), cfg_(cfg), cost_(cost) {
    const std::size_t n = cands_.size();
    win_.resize(n);
    disabled_until_.assign(n, 0);
    backoff_.assign(n, cfg_.backoff_rounds);
    wins_.assign(n, 0);
    explored_.assign(n, false);
}

bool AdaptiveSelector::hasEnoughSamples(int cand) const {
    const std::size_t i = static_cast<std::size_t>(cand);
    return win_[i].size() >= cfg_.min_rounds && windowDrafted(cand) >= cfg_.min_drafted;
}

void AdaptiveSelector::clearWindow(int cand) {
    win_[static_cast<std::size_t>(cand)].clear();
}

std::uint32_t AdaptiveSelector::windowRounds(int cand) const {
    return static_cast<std::uint32_t>(win_[static_cast<std::size_t>(cand)].size());
}

std::uint32_t AdaptiveSelector::windowDrafted(int cand) const {
    std::uint32_t d = 0;
    for (const Obs& o : win_[static_cast<std::size_t>(cand)]) d += o.drafted;
    return d;
}

std::uint32_t AdaptiveSelector::windowAccepted(int cand) const {
    std::uint32_t a = 0;
    for (const Obs& o : win_[static_cast<std::size_t>(cand)]) a += o.accepted;
    return a;
}

double AdaptiveSelector::windowAcceptRate(int cand) const {
    const std::uint32_t d = windowDrafted(cand);
    if (d == 0) return 0.0;
    return static_cast<double>(windowAccepted(cand)) / static_cast<double>(d);
}

double AdaptiveSelector::expectedAccepted(int cand, double p) const {
    const std::uint32_t k = cands_[static_cast<std::size_t>(cand)].k;
    double em = 0.0;
    double pw = 1.0;
    for (std::uint32_t i = 0; i < k; ++i) {
        pw *= p;
        em += pw;
    }
    return em;
}

double AdaptiveSelector::predictedTokensPerSec(int cand) const {
    if (!hasEnoughSamples(cand)) return 0.0;
    return adaptive_predicted_rate(cands_[static_cast<std::size_t>(cand)], windowAcceptRate(cand),
                                   cfg_, cost_);
}

bool AdaptiveSelector::sourceEligible(const std::string& source) const {
    for (std::size_t i = 0; i < cands_.size(); ++i) {
        if (cands_[i].source == source && !isDisabled(static_cast<int>(i))) return true;
    }
    return false;
}

bool AdaptiveSelector::sourceActive(const std::string& source) const {
    return active_ >= 0 && cands_[static_cast<std::size_t>(active_)].source == source;
}

bool AdaptiveSelector::isDisabled(int cand) const {
    const std::uint32_t until = disabled_until_[static_cast<std::size_t>(cand)];
    return until == kHopeless || round_ < until;
}

void AdaptiveSelector::disable(int cand) {
    const std::size_t i = static_cast<std::size_t>(cand);
    disabled_until_[i] = round_ + backoff_[i];
    backoff_[i] = std::min(backoff_[i] * 2u, cfg_.max_backoff_rounds);
    clearWindow(cand);
    wins_[i] = 0;
    if (active_ == cand) {
        active_ = -1;
        probing_ = false;
    }
    offWins_ = 0;
}

void AdaptiveSelector::observe(int cand, const AdaptiveObservation& obs) {
    ++round_;
    if (cand < 0 || cand >= static_cast<int>(cands_.size())) return;  // 关闭轮：只推进轮计数
    const std::size_t i = static_cast<std::size_t>(cand);
    Obs o;
    o.drafted = obs.draft_len;
    o.accepted = std::min(obs.accepted, obs.draft_len);
    o.emitted = obs.emitted;
    o.sec = obs.round_sec;
    explored_[i] = true;
    win_[i].push_back(o);
    while (win_[i].size() > cfg_.window) win_[i].pop_front();
    if (win_[i].size() < cfg_.min_rounds) return;
    // 接受率：窗口 drafted==0（空块/未命中）视为 0 → 停用（不持续空转）。
    const double p = windowAcceptRate(cand);
    if (p < cfg_.accept_threshold) {
        disable(cand);
        return;
    }
    // 探测结果由 choose() 判定（probing_ 只在 choose() 里清除：接受率高但成本模型仍低于
    // 关闭基线时也要回关闭，不能只看接受率）。
}

int AdaptiveSelector::choose() {
    const std::size_t n = cands_.size();
    if (n == 0) return -1;
    started_ = true;
    // 1) active 被停用（observe 已清零）→ 保持 -1 进入重选。
    if (active_ >= 0 && isDisabled(active_)) {
        active_ = -1;
        probing_ = false;
        offWins_ = 0;
    }
    // 1b) 乐观预筛（低命中/必亏候选不探索）：候选在「接受率 100%」下的预测速率若都不超过
    //     关闭基线 ×(1+switch_margin)，则它无论多准都不值得跑 → 永久不选（不浪费探测轮）。
    //     典型：dflash 的 4 s CPU 草稿成本 → 乐观速率 < 关闭基线（REPORT §4）。
    const double offRate0 = offTokensPerSec();
    for (std::size_t i = 0; i < n; ++i) {
        if (disabled_until_[i] == kHopeless) continue;
        const double optimistic = adaptive_predicted_rate(cands_[i], 1.0, cfg_, cost_);
        if (optimistic <= offRate0 * (1.0 + cfg_.switch_margin)) {
            disabled_until_[i] = kHopeless;
            clearWindow(static_cast<int>(i));
            wins_[i] = 0;
            if (active_ == static_cast<int>(i)) {
                active_ = -1;
                probing_ = false;
            }
        }
    }
    // 2) 探索 / 探测：可用的、窗口不足 min_rounds 轮的候选优先补齐（轮转，每候选 min_rounds 轮）。
    for (std::size_t i = 0; i < n; ++i) {
        const int c = static_cast<int>(i);
        if (isDisabled(c)) continue;
        if (windowRounds(c) < cfg_.min_rounds) {
            if (active_ != c) {
                probing_ = (windowRounds(c) == 0 && explored_[i]);
                wins_[i] = 0;
            }
            active_ = c;
            return active_;
        }
    }
    // 3) 选择：预测速率最高的候选 vs 当前 active（迟滞）与关闭基线。
    const double offRate = offTokensPerSec();
    int best = -1;
    double bestRate = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const int c = static_cast<int>(i);
        if (isDisabled(c) || !hasEnoughSamples(c)) continue;
        const double r = predictedTokensPerSec(c);
        if (r > bestRate) {
            bestRate = r;
            best = c;
        }
    }
    if (active_ < 0) {
        if (best >= 0 && bestRate > offRate * (1.0 + cfg_.switch_margin)) {
            active_ = best;
            probing_ = false;
            wins_.assign(n, 0);
            offWins_ = 0;
            return active_;
        }
        // 没有候选明显胜过关闭：保持关闭；每 recheck_rounds 轮探测一次最佳候选刷新窗口。
        if (best >= 0 && (round_ % cfg_.recheck_rounds) == 0) {
            active_ = best;
            probing_ = true;
            return active_;
        }
        return -1;
    }
    const double activeRate = predictedTokensPerSec(active_);
    if (probing_) {
        // 探测（恢复探测 / 关闭态周期重探）：窗口已按 min_rounds 轮刷新后判定——预测速率
        // 仍低于关闭基线就立刻回关闭（不占 switch_confirm 的迟滞轮），避免周期探测把时间
        // 浪费在必亏组合上；达标则恢复为 active 并复位退避。
        probing_ = false;
        if (activeRate < offRate) {
            active_ = -1;
            offWins_ = 0;
            return -1;
        }
        backoff_[static_cast<std::size_t>(active_)] = cfg_.backoff_rounds;
        return active_;
    }
    // 3a) 关闭迟滞：连续 switch_confirm 次低于关闭基线 → 关闭（回到单步）。
    if (activeRate < offRate) {
        ++offWins_;
    } else {
        offWins_ = 0;
    }
    if (offWins_ >= cfg_.switch_confirm) {
        active_ = -1;
        probing_ = false;
        offWins_ = 0;
        wins_.assign(n, 0);
        return -1;
    }
    // 3b) 切换迟滞：其它候选的预测速率需连续 switch_confirm 次超过当前 ≥ switch_margin 才切。
    for (std::size_t i = 0; i < n; ++i) {
        const int c = static_cast<int>(i);
        if (c == active_ || isDisabled(c) || !hasEnoughSamples(c)) continue;
        if (predictedTokensPerSec(c) > activeRate * (1.0 + cfg_.switch_margin)) {
            ++wins_[i];
        } else {
            wins_[i] = 0;
        }
        if (wins_[i] >= cfg_.switch_confirm) {
            active_ = c;
            probing_ = false;
            wins_.assign(n, 0);
            offWins_ = 0;
            return active_;
        }
    }
    return active_;
}

// ---------------------------------------------------------------------------
// AdaptiveDraftSource
// ---------------------------------------------------------------------------

namespace {
std::vector<AdaptiveCandidate> candidatesOf(const std::vector<AdaptiveDraftSource::Entry>& entries) {
    std::vector<AdaptiveCandidate> out;
    out.reserve(entries.size());
    for (const auto& e : entries) out.push_back(AdaptiveCandidate{e.source, e.k});
    return out;
}
}  // namespace

AdaptiveDraftSource::AdaptiveDraftSource(std::vector<Entry> entries, AdaptiveConfig cfg,
                                         AdaptiveCostModel cost)
    : entries_(std::move(entries)), sel_(candidatesOf(entries_), cfg, cost) {}

std::uint32_t AdaptiveDraftSource::max_block() const {
    std::uint32_t m = 0;
    for (const Entry& e : entries_) {
        std::uint32_t b = e.k;
        if (e.impl != nullptr && e.impl->max_block() > 0) b = std::min(b, e.impl->max_block());
        m = std::max(m, b);
    }
    return m;
}

DraftBlock AdaptiveDraftSource::draft(const PromptState& st, const Qwen4expPlan& plan,
                                      std::string_view task) {
    current_ = sel_.choose();
    if (current_ < 0) return DraftBlock{};
    Entry& e = entries_[static_cast<std::size_t>(current_)];
    if (e.impl == nullptr || !e.impl->available()) return DraftBlock{};
    DraftBlock b = e.impl->draft(st, plan, task);
    if (b.tokens.size() > e.k) {
        b.tokens.resize(e.k);
        if (b.confidence.size() > e.k) b.confidence.resize(e.k);
        b.block_len = e.k;
    }
    return b;
}

void AdaptiveDraftSource::onRound(const Qwen4expRoundObservation& obs) {
    AdaptiveObservation o;
    o.draft_len = obs.draft_len;
    o.accepted = obs.accepted;
    o.emitted = obs.emitted;
    o.round_sec = obs.round_wall_sec;
    sel_.observe(current_, o);
    current_ = -1;
}

}  // namespace engine
