// engine/qwen4exp_int.hpp —— I-int：六 I 分支集成 + 草稿源×验证器胶水 + 闭环对拍（驱动层）。
//
// 作用：把三源（I03 lookup / I04 mtp / I05 dflash）接到 I02 验证器（+ I06 采样）的
// generate 循环上，并通过环境变量显式选源：
//
//   QWEN4EXP_SPEC=1                     投机循环总开关（I02；0/未设 = G10 原路径，零变化）
//   QWEN4EXP_DRAFT_SOURCE=lookup|mtp|dflash
//                                       选源（显式；未设/空/其他 = 无源 → 每轮空块退回单步，
//                                       与 G10 greedy 逐位相同）。三源各自的原开关仍生效：
//                                       QWEN4EXP_DRAFT_LOOKUP / QWEN4EXP_DRAFT_MTP /
//                                       QWEN4EXP_DRAFT_DFLASH（源 available() 判定；关态
//                                       不挂任何胶水、零额外开销）。
//   QWEN4EXP_MTP_SIDECAR                 MTP 侧车路径（默认 <model_dir>/mtp-Qwen4-35B-A3B-Q4_0.gguf）
//   QWEN4EXP_MTP_MODEL_DIR               主模型目录（默认 ~/local-ai/models/qwen4-35b-a3b-gguf）
//   QWEN4EXP_DFLASH_DIR                  DFlash2 模型目录（默认 ~/local-ai/models/qwen4-35b-a3b-dflash2）
//
// 三源接入清单（逐条落实在 generate_qwen4exp_spec 循环 + 本驱动）：
//   I03 lookup：PromptState{tokens_seen, 0, position} 直接可用（无 anchor/无状态）。
//   I04 mtp   ：① prefill 前 attach 主会话、checkpoint open 后 attach checkpoint；
//               ② 每次 append/commit（prefill、验证批量、commit 重放、纠正单步）传 hook；
//               ③ PromptState.last_hidden_ptr = MtpDraftSource::prediction_buffer(session)；
//               ④ 空块（pred.position != position）是常态信号 → 普通空块退回单步；
//               ⑤ 集成断言见 selftest（attach+prefill 后 draft 非空；拒绝一轮 commit 后
//                  pred.position == session.position）；⑥ nextn_fail_count 记入 stats。
//   已知限制（本卡范围）：胶水挂在 I02 贪心循环（QWEN4EXP_SAMPLING 未设/0）。若同时开
//   QWEN4EXP_SAMPLING=1（I06 采样循环），采样循环不读 glue：lookup 仍可用（无需胶水）；
//   mtp/dflash 因未 attach / 未导出特征而空块 → 退回单步采样（等价 G10 采样，无投机）。
//   采样 × 真实源的闭环归后续卡（I07）。
//   I05 dflash：① prefill / 验证批量 / 纠正单步 append 带层导出（target_layer_ids 五层，
//                attn 输入读）→ 把导出的特征按位置喂给 DFlashDraftSource（上下文 KV）；
//                ② 每次 draft() 前 set_anchor_token(argmax(last_logits), position)；
//                ③ 验证批量里被接受的 s 行 + 纠正 token 一行依次喂入（context_length 恒
//                == position）；④ 只读主会话、不混 MTP 状态。
#ifndef ENGINE_QWEN4EXP_INT_HPP
#define ENGINE_QWEN4EXP_INT_HPP

#include "qwen4exp.hpp"
#include "qwen4exp_adaptive.hpp"
#include "qwen4exp_verify.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

struct DFlashWeights;  // engine/qwen4exp_draft_dflash.hpp（测试/嵌入方注入合成权重用）

// 读 QWEN4EXP_DRAFT_SOURCE（只认恰好 "lookup"/"mtp"/"dflash"；其余 → 空串 = 无源）。
std::string qwen4exp_draft_source_from_env();

struct Qwen4expIntOptions {
    std::string source;            // 空 = 读 env QWEN4EXP_DRAFT_SOURCE；否则显式指定
    std::string mtp_sidecar_path;  // 空 = env QWEN4EXP_MTP_SIDECAR 或默认路径
    std::string mtp_model_dir;     // 空 = env QWEN4EXP_MTP_MODEL_DIR 或默认路径
    std::string dflash_dir;        // 空 = env QWEN4EXP_DFLASH_DIR 或默认路径
    bool require_env = true;       // true：源自身开关（QWEN4EXP_DRAFT_*）仍生效（生产口径）；
                                   // false：显式开启源（测试用，绕过源自身 env）
    // 测试/嵌入方注入（可选；仅 dflash）：非空时用 attach_weights 挂这份权重（不读目录）。
    const DFlashWeights* dflash_weights = nullptr;
    // I07 自适应模式：true = 构造全部可加载的候选源（lookup@8、lookup@4、mtp@1、dflash@8）
    // 并用 AdaptiveDraftSource 包装（选择器按滚动接受率 + 成本模型切换/停用/恢复）；
    // 默认 false = 读 env QWEN4EXP_ADAPTIVE=1（或 QWEN4EXP_DRAFT_SOURCE=adaptive）。
    bool adaptive = false;
    // 自适应选择器配置 / 成本模型（默认 = qwen4exp_adaptive.hpp 的默认值；测试可覆盖）。
    bool adaptive_custom = false;
    AdaptiveConfig adaptive_cfg{};
    AdaptiveCostModel adaptive_cost{};
};

struct Qwen4expIntStats {
    std::string source;              // 选用的源名（"" = 无源；自适应 = "adaptive"）
    bool source_available = false;   // 调用开始时源是否可用（关态/加载失败 false）
    bool glue_active = false;        // 胶水是否挂上（MTP attach+hook / DFlash 导出+特征+anchor）
    std::uint64_t nextn_fail_count = 0;  // MTP：内联 nextn 失败次数
    std::uint64_t features_fed = 0;      // DFlash：喂入的上下文特征 token 数
    std::uint64_t features_tokens = 0;   // DFlash：特征喂入调用次数
    // ---- I07 自适应（纯追加；非自适应模式保持默认值）----
    bool adaptive_active = false;
    std::uint32_t adaptive_candidates = 0;  // 候选数
    std::uint64_t adaptive_disabled = 0;    // 被停用（退避）的候选数（结束时）
    std::string adaptive_active_source;     // 结束时选择器选中的候选（"" = 关闭）
    std::uint32_t adaptive_active_k = 0;
};

// 集成入口：按 env/options 选源并构造胶水，调用 generate_qwen4exp_spec（QWEN4EXP_SPEC 关态
// 仍直接委托 G10 greedy，源零调用）。源加载失败（侧车/DFlash 目录）→ InvalidArgument
// （不静默退化）；源开关关 → 不挂胶水、空块退回单步。
HybridStatus generate_qwen4exp_spec_integrated(
    rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool, const Qwen4expPlan& plan,
    const Qwen4expWeights& weights, Qwen4expSession& session, const std::int32_t* prompt_ids,
    std::uint32_t prompt_tokens, std::int32_t eos_id, std::uint32_t max_tokens,
    const Qwen4expSpecConfig& config, const Qwen4expIntOptions& options, Qwen4expSpecResult& out,
    Qwen4expIntStats* stats = nullptr, const std::function<bool()>& should_cancel = {},
    std::string_view task = "i-int.spec");

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_INT_HPP
