// src/qwen4exp_mix_branch.cpp —— VC02（B2b）混合编译分支校验器实现。
// 契约与口径见 qwen4exp_mix_branch.hpp 文件头；本模块逐位对照已 ACCEPTED 的
// Python 参考候选 ws-va02/vc02（compile_branch.py），只实现纯逻辑：
// 识别模式 → 校验 plan_annotation 段 → 摘要，不产通用 Plan 文件、不改
// compiler/ 通用路径。
#include "qwen4exp_mix_branch.hpp"

#include "plan.hpp"  // compiler::plan::plan_key（两侧同公式，只消费不改动）
// qwen4exp_plan.hpp：K_EXPERT_INDEX_VERSION（expert_index_version 冻结常量，
// VC01.01 已冻结=1，VB04.spec 0899f8fc）。annotation_version 与之同版本线。
#include "qwen4exp_plan.hpp"
namespace a04 {
namespace compile {
namespace {

// 混合编译分支唯一合法模式（architecture.md「混合架构」；spec_export.py 对
// qwen4exp 导出的 architecture 值）。通用 compile 的 qwen3 路径不经过本分支。
constexpr const char* kModeQwen4exp = "qwen4exp";

// expert_index_version 冻结常量（VC01.01 已冻结=1，VB04.spec 0899f8fc）；
// annotation_version 与之同版本线（VC02 只消费常量、不改其值）。
constexpr int kExpertIndexVersion = engine::K_EXPERT_INDEX_VERSION;

// 收为非负整数（0 合法）；浮点/字符串/布尔/None/负数 → false。
// 与 ws-va02/vc02/compile_branch.py::_require_nonneg_int 及 vc03.tiers
// 的 _finite_nonneg_int 同口径（字节可以是 0：同步基线 R_inflight 在槽位阶段
// 为 0，architecture.md:144；但 N 反算要求 per_expert_bytes > 0，见
// solve_n_mix）。
bool require_nonneg_int(const compiler::json::Value& v, long long* out) {
    if (v.isNull() || v.isBool() || !v.isNumber() || !v.isInteger) return false;
    if (v.intValue < 0) return false;
    *out = v.intValue;
    return true;
}

MixSummary fail(const char* code, const std::string& mode) {
    MixSummary s;
    s.ok = false;
    s.code = code;
    s.mode = mode;
    return s;
}

}  // namespace

MixSummary mix_validate_plan_annotation(const compiler::json::Value& annotation) {
    // 段缺失（JSON null）/不是对象 → ANNOTATION_MISSING。
    if (annotation.isNull()) return fail(mix_code::AnnotationMissing, {});
    if (!annotation.isObject()) return fail(mix_code::AnnotationBadType, {});
    // 字段闭集（与 compile_branch.py::_ANNOTATION_KEYS 一致；未知键 → 拒绝）。
    static const char* kKeys[] = {
        "annotation_version", "expert_index_version", "mode", "plan_bytes",
        "budget",
    };
    for (const auto& kv : annotation.objectValue) {
        bool known = false;
        for (const char* k : kKeys) {
            if (kv.first == k) {
                known = true;
                break;
            }
        }
        if (!known) return fail(mix_code::AnnotationUnknownField, {});
    }

    // annotation_version：缺失 → VERSION_MISSING；类型非法（bool/非整数）→ BAD_TYPE；
    // 值未知（!= K_EXPERT_INDEX_VERSION）→ UNKNOWN_VERSION（VC02「已知才放行」）。
    const compiler::json::Value* ver = annotation.find("annotation_version");
    if (ver == nullptr) return fail(mix_code::AnnotationVersionMissing, {});
    if (ver->isNull() || ver->isBool() || !ver->isNumber() || !ver->isInteger) {
        return fail(mix_code::AnnotationBadType, {});
    }
    if (ver->intValue != kExpertIndexVersion) {
        return fail(mix_code::AnnotationUnknownVersion, {});
    }

    MixSummary s;
    s.ok = true;
    s.code = mix_code::Ok;
    s.annotation_version = static_cast<int>(ver->intValue);
    return s;
}

MixSummary mix_compile_branch_summary(const compiler::json::Value& spec_root,
                                      const std::string& model_sha256,
                                      const std::string& device_key,
                                      long long limit_bytes, bool has_limit) {
    if (!spec_root.isObject()) return fail(mix_code::SpecMissing, {});

    // 1) 识别混合模型（只认 qwen4exp；异名拒绝，不猜、不兼容）。
    const compiler::json::Value* mode_v = spec_root.find("architecture");
    std::string mode = (mode_v != nullptr && mode_v->isString()) ? mode_v->stringValue
                                                                 : std::string();
    if (mode != kModeQwen4exp) {
        return fail(mix_code::ModeNotQwen4exp, mode);
    }

    // 2) plan_annotation 段校验（annotation_version 已知才放行）。
    const compiler::json::Value* ann = spec_root.find("plan_annotation");
    MixSummary s = mix_validate_plan_annotation(ann == nullptr ? compiler::json::Value()
                                                               : *ann);
    s.mode = mode;
    if (!s.ok) return s;

    // 3) plan_id_prefix：两侧同公式（复用 compiler::plan::plan_key；输入缺失
    //    或非法时 plan_key 返回空串，不猜、不预填）。
    if (!model_sha256.empty() && !device_key.empty()) {
        const std::string key = compiler::plan::plan_key(model_sha256, device_key,
                                                         "prefill", "[1,40960]");
        if (!key.empty()) s.plan_id_prefix = key.substr(0, 16);
    }

    // 4) N 反算（可算则给）：plan_bytes 段齐全（七项有限非负整数）且 per_expert
    //    > 0、limit_bytes 提供时才反算；缺任一条件即不产 N（不预填默认限额）。
    //    与 ws-va02/vc02/compile_branch.py + vc03.tiers.solve_n 逐位同口径：
    //    N = ⌊(L − (w_fix+s_state+t_peak+r_inflight)) / per_expert⌋；
    //    负剩余按 0 走（architecture.md:154）。
    if (ann != nullptr && ann->isObject()) {
        const compiler::json::Value* pb = ann->find("plan_bytes");
        if (pb != nullptr && pb->isObject()) {
            MixPlanBytes b;
            long long v = 0;
            bool complete = true;
            // 逐项检查：find 返回 nullptr 即视为缺项（不 deref）。
            auto require_field = [&](const char* key, long long* out) -> bool {
                const compiler::json::Value* fv = pb->find(key);
                if (fv == nullptr) return false;
                return require_nonneg_int(*fv, &v) ? (*out = v, true) : false;
            };
            complete = complete && require_field("w_fix", &b.w_fix);
            complete = complete && require_field("s_state", &b.s_state);
            complete = complete && require_field("t_peak", &b.t_peak);
            complete = complete && require_field("r_inflight", &b.r_inflight);
            complete = complete && require_field("per_expert_bytes",
                                                  &b.per_expert_bytes);
            complete = complete && require_field("total_aligned_experts_bytes",
                                                  &b.total_aligned_experts_bytes);
            complete = complete && require_field("top_k", &b.top_k);
            if (!complete) {
                return fail(mix_code::BudgetPlanIncomplete, mode);
            }
            if (b.per_expert_bytes <= 0) {
                return fail(mix_code::BudgetPlanIncomplete, mode);
            }
            if (has_limit) {
                const long long fixed =
                    b.w_fix + b.s_state + b.t_peak + b.r_inflight;
                const long long residual = limit_bytes - fixed;
                s.n_solved = residual < 0 ? 0 : residual / b.per_expert_bytes;
            }
        }
    }

    return s;
}

}  // namespace compile
}  // namespace a04
