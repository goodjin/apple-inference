// src/qwen4exp_mix_branch.hpp —— VC02（B2b）混合编译分支校验器的纯逻辑实现。
//
// 契约：VB04.plan（报告 e7bb7bc4 第五节）+ lead 09:46 O2 裁决 + 已 ACCEPTED 的
// Python 参考候选 ws-va02/vc02（compile_branch.py，逐位对照）。本文件只实现
// 「识别 + 校验 + 摘要」纯逻辑，**不产通用 Plan 文件**、不改 compiler/plan.* 或
// compiler/ir.*；通用 qwen3 compile 路径不经过本模块（见 compile_cmd.cpp 调用点）。
//
// 校验职责（与 compile_branch.py::validate_plan_annotation 一致）：只做
// plan_annotation **段存在性 / 字段闭集 / 类型 / annotation_version 取值**
// 校验；段内各键取值与 spec/分片/附表的跨对象一致性核对，按 VB04.spec/plan
// 契约由运行时消费检查（VC01.01 交付）负责，不在本模块。
//
// plan_id：复用 compiler/plan::plan_key（同一冻结公式，不另造一套）：
//   plan_key = SHA256(model_sha256 ‖ device_key ‖ "q4_1" ‖ phase ‖ "[1,40960]")
//   （compiler/plan.cpp:1059、plan.hpp:87）。
#ifndef A04_QWEN4EXP_MIX_BRANCH_HPP
#define A04_QWEN4EXP_MIX_BRANCH_HPP

#include <cstdint>
#include <string>

#include "json.hpp"  // compiler::json::Value（spec 根/段值类型；纯解析，见文件头）

namespace a04 {
namespace compile {

// 混合编译分支校验/摘要的失败码（确定性拒绝、不可重试），与
// ws-va02/vc02/compile_branch.py::CompileBranchCode 一一对应。
namespace mix_code {
inline constexpr const char* Ok = "ok";
inline constexpr const char* ModeNotQwen4exp = "mode_not_qwen4exp";
inline constexpr const char* SpecMissing = "spec_missing";
inline constexpr const char* AnnotationMissing = "annotation_missing";
inline constexpr const char* AnnotationUnknownField = "annotation_unknown_field";
inline constexpr const char* AnnotationBadType = "annotation_bad_type";
inline constexpr const char* AnnotationUnknownVersion = "annotation_unknown_version";
inline constexpr const char* AnnotationVersionMissing = "annotation_version_missing";
inline constexpr const char* BudgetPlanIncomplete = "budget_plan_incomplete";
}  // namespace mix_code

// 参与 N 反算的 Plan 分项字节（architecture.md §6.1 表；与
// ws-va02/vc03/tiers.py::PlanBytes 同口径）。全部必须是非负整数，缺项/非法
// 由校验走 BudgetPlanIncomplete 拒绝分支（可算则给 N 的前提）。
struct MixPlanBytes {
    std::int64_t w_fix = 0;
    std::int64_t s_state = 0;
    std::int64_t t_peak = 0;
    std::int64_t r_inflight = 0;
    std::int64_t per_expert_bytes = 0;               // Σ_l b_l（页对齐后，单专家）
    std::int64_t total_aligned_experts_bytes = 0;    // 全部对齐路由专家合计（判全常驻用）
    std::int64_t top_k = 0;                          // 来自真机 Plan，不是预设
};

// 一次混合编译分支校验的人可读摘要（成功时 ok=true；拒绝时给原因码）。
struct MixSummary {
    bool ok = false;
    const char* code = mix_code::Ok;
    std::string mode;               // 识别到的 architecture（识别到即回填）
    int annotation_version = 0;     // plan_annotation.annotation_version（成功时）
    std::string plan_id_prefix;     // plan_key 前 16 位 hex（可算则给；缺输入为空）
    long long n_solved = -1;        // 反算 N（可算则给；-1 = 未算）
};

// 校验 spec 的 plan_annotation 段：段缺失/不是对象/含未定义键/字段类型非法/
// annotation_version 缺失或未知（!= K_EXPERT_INDEX_VERSION）时 ok=false 并给出
// 对应原因码；通过时回填 annotation_version 与 plan_bytes（若 plan_bytes 段在
// 且七项齐全合法）。段内取值真伪与一致性核对不在本函数（见文件头契约）。
MixSummary mix_validate_plan_annotation(const compiler::json::Value& annotation);

// 对一份已解析的 spec 根对象跑混合编译分支：识别模式（只认 qwen4exp；异名拒
// 收，不猜、不兼容）→ 校验 plan_annotation 段 → 摘要。model_sha256/device_key/
// limit_bytes 任一缺失时不猜、不预填默认值：plan_id_prefix 留空、n_solved 留 -1。
// spec 不是对象时给 SpecMissing 拒绝。
MixSummary mix_compile_branch_summary(const compiler::json::Value& spec_root,
                                      const std::string& model_sha256,
                                      const std::string& device_key,
                                      long long limit_bytes, bool has_limit);

}  // namespace compile
}  // namespace a04

#endif  // A04_QWEN4EXP_MIX_BRANCH_HPP
