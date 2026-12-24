// engine/qwen4exp_draft_lookup.hpp —— I03 lookupdraft：本会话 token 历史查重草稿源。
//
// 权威设计：docs/engine/design/I-engine.md v1 §3.1（lookupdraft：从已输入 token 查重复
// 片段，有限候选、未命中直接退回）；任务卡 docs/engine/tasks/I.md I03 行；验收：空、
// 重复、边界匹配均不外发未经确认内容。接口：engine/qwen4exp_draft.hpp（DraftSource）。
//
// 算法（最长后缀匹配，纯 CPU、只用标准库、无 rt 调用）：
//   设历史 H = st.tokens_seen（长度 L），最小匹配长度 n = ngram_min（默认 4），候选上限
//   k_max = max_block（默认 8）。取尾部 n 个 token 作锚（A = H[L-n, L)），在历史里找
//   A 的每个更早出现 q（q + n < L，即后面至少还有 1 个 token 可作候选）；对每个 q
//   向左延伸出与当前尾部相同的最长后缀长度 ℓ(q) = n + t（t ≤ min(q, L-n) 且
//   H[q-1-t..q) == H[L-n-t..L-n)）。取 ℓ 最大者；ℓ 相同取 q 最大者（最近一次出现）。
//   候选 = H[q+n, min(q+n+k_max, L))（命中片段之后紧接的 token），k = 候选长度 ∈ [1,k_max]。
//   未命中（L ≤ n、锚在更早位置没有带后续的出现）→ 默认构造的空 DraftBlock。
//   与穷举参考（枚举所有 (p,ℓ)）逐位一致，见 tests/engine/qwen4exp_draft_lookup_test.cpp。
//
// 置信度（设计 v1 §2.2：草稿源私有，验证器只透传）：每位 confidence = hits/(hits+1) ∈
// [0.5, 1)，hits = 锚 n-gram 在历史中「带后续」的出现次数（含本次选中的那次）；
// 块内各位同值。
//
// 隐私红线（I03 验收核心）：
//   - 只读 PromptState::tokens_seen（本会话已确认 token 的 const 引用）；PromptState 不含
//     任何会话句柄/其他会话引用（见 qwen4exp_draft.hpp），LookupDraftSource 自身无可变
//     状态（只有配置 + 一个校验结果），跨会话取数在接口上不可能；
//   - draft() 不写任何输出/日志/文件：候选在 I02 验证器确认前不外发（无 debug 日志代码）；
//   - 不改主会话：tokens_seen 为 const 引用，draft 内无任何写入。
//
// 开关：环境变量 QWEN4EXP_DRAFT_LOOKUP=1 开（默认关，取值口径照 QWEN4EXP_PROFILE：只认
// 恰好 "1"）。关态：available()==false，draft() 首行即返回空块（不扫描历史，零代码路径）。
// 测试/集成方可显式构造 LookupDraftConfig{max_block, ngram_min, require_env=false} 强制
// 开启而不依赖进程环境；生产路径保持 require_env=true 由 env 决定。
//
// 拒收（返回空块，不报错、不阻塞——调用方退回单步）：配置非法（max_block∉[1,8] 或
// ngram_min∉[1,8]）→ available()==false；PromptState 非法（position != tokens_seen.size()
// 或 tokens_seen 含负 token id）→ draft() 返回空块。
#ifndef ENGINE_QWEN4EXP_DRAFT_LOOKUP_HPP
#define ENGINE_QWEN4EXP_DRAFT_LOOKUP_HPP

#include "qwen4exp_draft.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace engine {

// 块长上限（设计 v1 §3.1 默认 8，与 I02 的 k 建议 2–8 衔接）与最小匹配长度（n=4 起）。
inline constexpr std::uint32_t kLookupDraftMaxBlock = 8;
inline constexpr std::uint32_t kLookupDraftDefaultNgram = 4;

struct LookupDraftConfig {
    std::uint32_t max_block = kLookupDraftMaxBlock;    // 候选块长上限 ∈ [1, 8]
    std::uint32_t ngram_min = kLookupDraftDefaultNgram;  // 最小匹配长度 ∈ [1, 8]
    bool require_env = true;  // true：仅 QWEN4EXP_DRAFT_LOOKUP=1 时可用；false：显式开启
};

// 开关：QWEN4EXP_DRAFT_LOOKUP 恰为 "1" → true（其余含未设置 → false）。每次现读环境
// （同 H02 口径），测试可在同进程内切换两态对拍。
bool lookup_draft_env_enabled();

// 配置合法性：max_block ∈ [1, kLookupDraftMaxBlock]、ngram_min ∈ [1, kLookupDraftMaxBlock]。
// 非法 → false，并在 reason（非空时）写原因。合法 → true。
bool lookup_draft_config_valid(const LookupDraftConfig& cfg, std::string* reason = nullptr);

class LookupDraftSource final : public DraftSource {
public:
    explicit LookupDraftSource(LookupDraftConfig cfg = LookupDraftConfig{});

    // "lookup"（DraftBlock::source 同值）。
    std::string name() const override;

    // 产候选块：只读 st.tokens_seen，不改主会话；未命中/关态/拒收 → 默认构造的空块。
    // 同输入两次调用逐位相同（无内部状态、无随机源）。plan 不读（lookup 纯 CPU）。
    DraftBlock draft(const PromptState& st, const Qwen4expPlan& plan,
                     std::string_view task = "i.draft") override;

    // 配置的候选块长上限（I07 用；配置非法时仍返回配置值，此时 available()==false）。
    std::uint32_t max_block() const override;

    // 配置合法 且（require_env==false 或 QWEN4EXP_DRAFT_LOOKUP=1）。
    bool available() const override;

    const LookupDraftConfig& config() const { return cfg_; }

private:
    LookupDraftConfig cfg_;
    bool config_valid_ = false;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_DRAFT_LOOKUP_HPP
