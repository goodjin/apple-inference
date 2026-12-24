// engine/qwen4exp_draft_lookup.cpp —— I03 lookupdraft 实现（纯 CPU、只用标准库）。
//
// 权威设计：docs/engine/design/I-engine.md v3 §3.0/§3.1；接口与算法口径见
// engine/qwen4exp_draft_lookup.hpp 文件头。无 rt 调用、无模型/权重依赖、无输出/日志。
// 候选是未验证的（可能含 eos/越界 id，lookup 不判）：验证器（I02）逐位判合法（v3 §3.0 ①）。
#include "qwen4exp_draft_lookup.hpp"

#include <cstddef>
#include <cstdlib>

namespace engine {

bool lookup_draft_env_enabled() {
    const char* v = std::getenv("QWEN4EXP_DRAFT_LOOKUP");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

bool lookup_draft_config_valid(const LookupDraftConfig& cfg, std::string* reason) {
    if (cfg.max_block < 1 || cfg.max_block > kLookupDraftMaxBlock) {
        if (reason != nullptr) {
            *reason = "max_block 越界（合法区间 [1, " + std::to_string(kLookupDraftMaxBlock) +
                      "]，实际 " + std::to_string(cfg.max_block) + "）";
        }
        return false;
    }
    if (cfg.ngram_min < 1 || cfg.ngram_min > kLookupDraftMaxBlock) {
        if (reason != nullptr) {
            *reason = "ngram_min 越界（合法区间 [1, " + std::to_string(kLookupDraftMaxBlock) +
                      "]，实际 " + std::to_string(cfg.ngram_min) + "）";
        }
        return false;
    }
    return true;
}

LookupDraftSource::LookupDraftSource(LookupDraftConfig cfg)
    : cfg_(cfg), config_valid_(lookup_draft_config_valid(cfg_, nullptr)) {}

std::string LookupDraftSource::name() const { return "lookup"; }

std::uint32_t LookupDraftSource::max_block() const { return cfg_.max_block; }

bool LookupDraftSource::available() const {
    return config_valid_ && (!cfg_.require_env || lookup_draft_env_enabled());
}

DraftBlock LookupDraftSource::draft(const PromptState& st, const Qwen4expPlan& plan,
                                    std::string_view task) {
    // plan 是 I04/I05 的输入（层数/hparams/导出层配置，v3 §3.0 ⑤ / I03 findings N6）；
    // lookup 纯 CPU n-gram 不读 plan；不报错（task 仅透传占位）。
    (void)plan;
    (void)task;
    // 关态/配置非法：首行返回空块，不扫描历史（零代码路径）。
    if (!available()) return DraftBlock{};

    const std::vector<std::int32_t>& h = st.tokens_seen;
    const std::size_t L = h.size();
    // 非法 PromptState 拒收：position 必须与 tokens_seen 长度一致（引擎不变式），
    // token id 不得为负（负值不是合法 token，整段历史拒收）。
    if (static_cast<std::size_t>(st.position) != L) return DraftBlock{};
    for (std::int32_t tok : h) {
        if (tok < 0) return DraftBlock{};
    }

    const std::size_t n = static_cast<std::size_t>(cfg_.ngram_min);
    if (L < n + 1) return DraftBlock{};  // 尾部不足 n-gram 最小长度（也没有更早位置）
    const std::size_t tailStart = L - n;  // 锚 = H[tailStart, L)

    std::size_t bestLen = 0;  // 最长后缀匹配长度 ℓ
    std::size_t bestQ = 0;    // 命中锚的起始位置（ℓ 相同取 q 最大 = 最近一次出现）
    std::uint32_t hits = 0;   // 锚 n-gram 带后续的出现次数（含选中那次）
    for (std::size_t q = 0; q + n < L; ++q) {  // q+n < L：更早出现且后面至少 1 个 token
        bool anchorMatch = true;
        for (std::size_t i = 0; i < n; ++i) {
            if (h[q + i] != h[tailStart + i]) {
                anchorMatch = false;
                break;
            }
        }
        if (!anchorMatch) continue;
        ++hits;
        // 向左延伸：H[q-t, q) == H[tailStart-t, tailStart)，t ≤ min(q, tailStart)。
        std::size_t t = 0;
        const std::size_t maxT = q < tailStart ? q : tailStart;
        while (t < maxT && h[q - 1 - t] == h[tailStart - 1 - t]) ++t;
        const std::size_t len = n + t;
        if (len > bestLen || (len == bestLen && q > bestQ)) {
            bestLen = len;
            bestQ = q;
        }
    }
    if (bestLen == 0) return DraftBlock{};  // 未命中 → 空块（调用方退回单步）

    // 候选 = 命中片段之后紧接的 token，截断到候选上限 max_block。
    const std::size_t contStart = bestQ + n;
    std::size_t k = L - contStart;  // ≥ 1（q+n < L）
    if (k > cfg_.max_block) k = cfg_.max_block;

    DraftBlock out;
    out.tokens.assign(h.begin() + static_cast<std::ptrdiff_t>(contStart),
                      h.begin() + static_cast<std::ptrdiff_t>(contStart + k));
    // confidence = 命中频次归一 hits/(hits+1) ∈ [0.5, 1)；块内各位同值。
    // 占位公式（v3 §3.0 ④ / I03 findings N2）：语义待 I06/I07 消费后定稿（I02 贪心不读）。
    const float conf = static_cast<float>(hits) / static_cast<float>(hits + 1u);
    out.confidence.assign(k, conf);
    out.source = name();
    out.block_len = static_cast<std::uint32_t>(k);
    return out;
}

}  // namespace engine
