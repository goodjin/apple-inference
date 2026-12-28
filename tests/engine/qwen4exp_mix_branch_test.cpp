// tests/engine/qwen4exp_mix_branch_test.cpp —— VC02（B2b）混合编译分支校验自测
// （qwen4exp_mix_branch_selftest）。
//
// 权威设计：VB04.plan（报告 e7bb7bc4 第五节）+ lead 09:46 O2 裁决 + 已 ACCEPTED 的
// Python 参考候选 ws-va02/vc02（compile_branch.py，逐位对照）。本文件只做纯逻辑
// 校验（微型合成 spec/plan_annotation 段，无模型、无联网、无性能计时）：
//   - 模式识别：只认 qwen4exp；qwen3 / 未知架构 / 非对象 spec 一律拒绝；
//   - plan_annotation 段校验：缺段 / 未知版本 / 缺版本 / 版本类型错 / 异键 / 非对象
//     段 —— 都拒绝给对应原因码；
//   - 摘要：可算则给 N 与预算分项（按 L 与 Plan 字节符号化反算，复用
//     compiler::plan::plan_key 同一冻结公式）；缺值（limit_bytes 缺失）走缺值分支，
//     不预填默认限额。
//   - plan_id 两侧同公式：SHA256(model_sha256 ‖ device_key ‖ "q4_1" ‖ phase ‖
//     "[1,40960]") 前 16 位 hex，与 compiler/plan.cpp:1059 口径逐位一致。
//
// 退出码（src/exit_codes.h，不改）：0=全过、4=有失败、5=无用例。
#include "qwen4exp_mix_branch.hpp"

#include "json.hpp"
#include "plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

using a04::compile::MixSummary;
using a04::compile::mix_compile_branch_summary;
using a04::compile::mix_validate_plan_annotation;
namespace mix_code = a04::compile::mix_code;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_mix_branch_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_mix_branch_selftest] FAIL %s: %s\n", name.c_str(),
                    detail.c_str());
    }
    std::fflush(stdout);
}

// 构造一个最小的 spec JSON（只保留本分支关心的 architecture / plan_annotation 两个
// 键；其余通用 compile 字段不在本模块职责内，见 qwen4exp_mix_branch.hpp 文件头）。
std::string make_spec_json(const std::string& architecture,
                           const compiler::json::Value* plan_annotation) {
    compiler::json::Value root = compiler::json::Value::object();
    root.set("architecture", compiler::json::Value::string(architecture));
    if (plan_annotation != nullptr) {
        root.set("plan_annotation", *plan_annotation);
    }
    std::string err;
    const std::string text = compiler::json::serialize(root, false);
    (void)err;
    return text;
}

compiler::json::Value make_annotation(long long version, bool include_version) {
    compiler::json::Value ann = compiler::json::Value::object();
    if (include_version) {
        ann.set("annotation_version", compiler::json::Value::integer(version));
    }
    ann.set("expert_index_version",
            compiler::json::Value::integer(1));
    ann.set("mode", compiler::json::Value::string("qwen4exp"));
    return ann;
}

compiler::json::Value make_plan_bytes() {
    compiler::json::Value pb = compiler::json::Value::object();
    pb.set("w_fix", compiler::json::Value::integer(1000));
    pb.set("s_state", compiler::json::Value::integer(200));
    pb.set("t_peak", compiler::json::Value::integer(300));
    pb.set("r_inflight", compiler::json::Value::integer(0));
    pb.set("per_expert_bytes", compiler::json::Value::integer(100));
    pb.set("total_aligned_experts_bytes",
           compiler::json::Value::integer(25600));
    pb.set("top_k", compiler::json::Value::integer(8));
    return pb;
}

compiler::json::Value make_annotation_with_plan_bytes() {
    compiler::json::Value ann = make_annotation(1, true);
    ann.set("plan_bytes", make_plan_bytes());
    return ann;
}

compiler::json::Value parse_json(const std::string& text) {
    compiler::json::Value root;
    const compiler::json::ParseStatus st = compiler::json::parse(text, &root);
    if (!st.ok) {
        std::printf("[qwen4exp_mix_branch_selftest] 内部错误：合成 JSON 解析失败: %s\n",
                    st.message.c_str());
        std::exit(4);
    }
    return root;
}

// ---------------------------------------------------------------------------
// 模式识别
// ---------------------------------------------------------------------------

void test_mode_recognition() {
    // 正例：识别 qwen4exp → ok=true。
    {
        const compiler::json::Value ann = make_annotation(1, true);
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("recognizes_qwen4exp", s.ok && s.mode == "qwen4exp",
               s.ok ? "" : std::string("期望 ok=true，实际 code=") + s.code);
    }
    // 反例：qwen3（通用 compile 路径不经过本分支）→ mode_not_qwen4exp，且 mode
    // 仍回填识别到的值（与 compile_branch.py 一致）。
    {
        const compiler::json::Value ann = make_annotation(1, true);
        const std::string text = make_spec_json("qwen3", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("rejects_qwen3", !s.ok && std::string(s.code) == mix_code::ModeNotQwen4exp &&
                                      s.mode == "qwen3",
               s.ok ? "qwen3 应被拒绝" : "");
    }
    // 反例：未知架构。
    {
        const std::string text = make_spec_json("llama", nullptr);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("rejects_unknown_architecture",
               !s.ok && std::string(s.code) == mix_code::ModeNotQwen4exp, "");
    }
    // 反例：spec 不是对象（传一个数组）→ spec_missing。
    {
        const compiler::json::Value arr = compiler::json::Value::array();
        const MixSummary s = mix_compile_branch_summary(arr, "", "", 0, false);
        report("rejects_non_dict_spec",
               !s.ok && std::string(s.code) == mix_code::SpecMissing, "");
    }
}

// ---------------------------------------------------------------------------
// plan_annotation 段校验（annotation_version 已知才放行）
// ---------------------------------------------------------------------------

void test_annotation_validation() {
    // 反例：缺 plan_annotation 段 → annotation_missing（模式仍回填）。
    {
        const std::string text = make_spec_json("qwen4exp", nullptr);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("missing_annotation_rejected",
               !s.ok && std::string(s.code) == mix_code::AnnotationMissing &&
                   s.mode == "qwen4exp",
               s.ok ? "缺段应拒绝" : "");
    }
    // 反例：未知版本 → annotation_unknown_version。
    {
        const compiler::json::Value ann = make_annotation(999, true);
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("unknown_version_rejected",
               !s.ok && std::string(s.code) == mix_code::AnnotationUnknownVersion, "");
    }
    // 反例：缺 annotation_version → annotation_version_missing。
    {
        const compiler::json::Value ann = make_annotation(0, false);
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("missing_version_rejected",
               !s.ok && std::string(s.code) == mix_code::AnnotationVersionMissing, "");
    }
    // 反例：annotation_version 类型非法（字符串）→ annotation_bad_type。
    {
        compiler::json::Value ann = make_annotation(0, true);
        // 覆盖成字符串：重新构造。
        ann = compiler::json::Value::object();
        ann.set("annotation_version", compiler::json::Value::string("1"));
        ann.set("expert_index_version", compiler::json::Value::integer(1));
        ann.set("mode", compiler::json::Value::string("qwen4exp"));
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("bad_type_version_rejected",
               !s.ok && std::string(s.code) == mix_code::AnnotationBadType, "");
    }
    // 反例：含未定义键 → annotation_unknown_field。
    {
        compiler::json::Value ann = make_annotation(1, true);
        ann.set("surprise", compiler::json::Value::integer(1));
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("unknown_field_rejected",
               !s.ok && std::string(s.code) == mix_code::AnnotationUnknownField, "");
    }
    // 反例：plan_annotation 不是对象（是数组）→ annotation_bad_type。
    {
        compiler::json::Value arr = compiler::json::Value::array();
        const std::string text = make_spec_json("qwen4exp", &arr);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("annotation_not_object_rejected",
               !s.ok && std::string(s.code) == mix_code::AnnotationBadType, "");
    }
    // 正例（直接调校验器）：合法段 → 无拒绝码。
    {
        const compiler::json::Value ann = make_annotation(1, true);
        const MixSummary s = mix_validate_plan_annotation(ann);
        report("validate_helper_ok", s.ok && s.code == mix_code::Ok, "");
    }
    // plan_bytes 缺项 → budget_plan_incomplete（走摘要入口验证；直接调校验器不
    // 覆盖 plan_bytes 语义，只覆盖段存在性/结构/类型）。
    {
        compiler::json::Value ann = make_annotation(1, true);
        compiler::json::Value pb = compiler::json::Value::object();
        pb.set("w_fix", compiler::json::Value::integer(1));  // 只给一项
        ann.set("plan_bytes", pb);
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 9900, true);
        report("plan_bytes_incomplete_rejected",
               !s.ok && std::string(s.code) == mix_code::BudgetPlanIncomplete, "");
    }
}

// ---------------------------------------------------------------------------
// 摘要：可算则给 N；缺值走缺值分支
// ---------------------------------------------------------------------------

void test_summary() {
    // 无 plan_bytes、无 limit → ok=true，n_solved=-1（未算，不是 0）。
    {
        const compiler::json::Value ann = make_annotation(1, true);
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("summary_ok_without_plan_bytes", s.ok && s.n_solved == -1, "");
    }
    // L=9900, fixed=1500, per_expert=100 → N=(9900-1500)/100=84。
    {
        const compiler::json::Value ann = make_annotation_with_plan_bytes();
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 9900, true);
        report("summary_n_solved_84", s.ok && s.n_solved == 84,
               s.ok ? "n_solved=" + std::to_string(s.n_solved) : std::string("code=") + s.code);
    }
    // L=2000 → N=(2000-1500)/100=5（低于 top_k=8，仍可算）。
    {
        const compiler::json::Value ann = make_annotation_with_plan_bytes();
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 2000, true);
        report("summary_n_solved_below_k", s.ok && s.n_solved == 5, "");
    }
    // 缺 L（has_limit=false）→ 不预填默认限额，不给 N。
    {
        const compiler::json::Value ann = make_annotation_with_plan_bytes();
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("summary_limit_none_no_n", s.ok && s.n_solved == -1, "");
    }
    // 负剩余（L < fixed）→ N=0（architecture.md:154：负剩余按 0 处理）。
    {
        const compiler::json::Value ann = make_annotation_with_plan_bytes();
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 1000, true);
        report("summary_negative_residual_zero", s.ok && s.n_solved == 0, "");
    }
}

// ---------------------------------------------------------------------------
// plan_id 两侧同公式（compiler/plan.cpp:1059 口径）
// ---------------------------------------------------------------------------

void test_plan_id() {
    // plan_key 要求 model_sha256 是 64 位小写 hex；用全 'a' 填充的合法值。
    const std::string model_sha(64, 'a');
    const std::string device_key = "devkey";
    const std::string expected =
        compiler::plan::plan_key(model_sha, device_key, "prefill", "[1,40960]");

    // 正例：本模块摘要给出的 plan_id_prefix 与 compiler::plan::plan_key 前 16 位一致。
    {
        const compiler::json::Value ann = make_annotation(1, true);
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, model_sha, device_key, 0, false);
        report("plan_id_matches_plan_key",
               s.ok && !expected.empty() && s.plan_id_prefix == expected.substr(0, 16),
               s.ok ? "plan_id_prefix=" + s.plan_id_prefix + " expected=" +
                          expected.substr(0, 16)
                      : std::string("code=") + s.code);
    }
    // 输入缺失（model_sha/device_key 为空）→ plan_id_prefix 留空（不猜、不预填）。
    {
        const compiler::json::Value ann = make_annotation(1, true);
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary s = mix_compile_branch_summary(root, "", "", 0, false);
        report("plan_id_empty_when_inputs_missing", s.ok && s.plan_id_prefix.empty(), "");
    }
    // model_sha 变化时 plan_id_prefix 应变化（与 plan_key 对 model_sha 的敏感性一致）。
    {
        const compiler::json::Value ann = make_annotation(1, true);
        const std::string text = make_spec_json("qwen4exp", &ann);
        const compiler::json::Value root = parse_json(text);
        const MixSummary a =
            mix_compile_branch_summary(root, std::string(64, 'a'), device_key, 0, false);
        const MixSummary b =
            mix_compile_branch_summary(root, std::string(64, 'b'), device_key, 0, false);
        report("plan_id_varies_with_model_sha",
               a.ok && b.ok && a.plan_id_prefix != b.plan_id_prefix, "");
    }
}

}  // namespace

int main() {
    test_mode_recognition();
    test_annotation_validation();
    test_summary();
    test_plan_id();

    std::printf(
        "[qwen4exp_mix_branch_selftest] 总计：通过 %d / 失败 %d\n",
        g_ran - g_failures, g_failures);
    return g_failures == 0 ? 0 : 4;
}
