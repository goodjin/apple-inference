// tests/engine/qwen4exp_vd02_test.cpp —— VD02 整组偏移 + 读错分类纯逻辑自测
// (qwen4exp_vd02_selftest)。
//
// 权威设计：architecture.md §9.1/§10/§11；VD02 云端卡（vd02/groupoffset.py +
// vd02/errpath.py 逐位对照）。
//
// 验收硬门（VD02 卡面）：
//   ① groupoffset 聚组偏移：聚组保持路由顺序不排序不去重原始 slot 序；组按
//     expert_id 升序、组内 slot 升序、offset 从 0 连续、count 之和 = total；
//     与 rt::MoeGroupPlan 逐项一致（不变量自检逐条对齐 kernels_moe.cpp:670-713）；
//   ② 切片位置：slice_bytes = out_dim × ceil(in_dim/256) × 144，源切片起点 =
//     expert_id × slice_bytes（对齐 kernels_moe.cpp:594 wOff = id × sliceBytes）；
//     组内偏移 = group_offset，rows = count，total_bytes = count × slice_bytes；
//   ③ 预算上限拒绝：总读超预算 → EIA_OUT_OF_RANGE；budget==0（无法判预算）→ 拒；
//   ④ errpath 七类注入（中断/短读/EOF/校验错/越界/异常对齐/截断）逐一分类；
//   ⑤ 可重试最多再试一次（MAX_RETRY=1），损坏不重试，不发布半结果；
//   ⑥ 发布前裁决：全干净 → PUBLISH_LAYER；越界/截断（BIND/TRANSFER FATAL）→
//     REJECT_SESSION；短读/校验错 → FAIL_LAYER；
//   ⑦ 等待上限常量 K_MOE_WAIT_TIMEOUT_MS == 60000（VB04.session）。
//
// 门控：QWEN4EXP_VD02_GROUPED（默认关）。本测直接驱动纯逻辑层（不经 moe_experts
// 的 GPU 路径）。聚组用 engine::buildMoeGroupPlan 产 rt::MoeGroupPlan（v1 既有
// 实现），切片字节/地址用独立内联 oracle 公式重算做逐位对照（不复用被测实现）。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "qwen4exp_moe.cpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

// 聚组计划类型在 rt 命名空间（v1 rt::MoeExpertGroup / rt::MoeGroupPlan）。VD02 纯逻辑层
// 的匿名命名空间类型随 #include "qwen4exp_moe.cpp" 进入本 TU，可用 engine:: 限定引用。
using rt::MoeExpertGroup;
using rt::MoeGroupPlan;
using engine::buildMoeGroupPlan;
using engine::vd02AssertGroupPlan;
using engine::vd02GroupSliceOffsets;
using engine::vd02PlanLayerGroupedRead;
using engine::Vd02Code;
using engine::Vd02ErrorTable;
using engine::Vd02ErrorEntry;
using engine::Vd02GroupSliceRef;
using engine::Vd02GroupedReadPlan;
using engine::Vd02InjectKind;
using engine::Vd02PreReleaseReport;
using engine::Vd02ReadAttempt;
using engine::Vd02ReadFault;
using engine::Vd02ReadPoint;
using engine::Vd02ReadOutcome;
using engine::Vd02ReadPhase;
using engine::vd02ClassifyReadPoint;
using engine::vd02ClassifyReads;
using engine::vd02PreReleaseCheck;
using engine::vd02RetryableCode;
using engine::vd02KWaitTimeoutMs;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_vd02_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_vd02_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

// ---- 合成小几何（与 vd02/tests/test_groupoffset.py 同形）----
constexpr std::uint32_t N_EMBD = 256;     // in_dim：= 1 个 Q4_K 块，row_stride=144
constexpr std::uint32_t N_FF_EXP = 512;   // out_dim
constexpr std::uint32_t N_EXPERT = 8;
constexpr std::uint32_t N_USED = 2;
constexpr std::uint32_t LAYER = 3;

// 独立重算 oracle：row_stride = ceil(in_dim/256) × 144（不复用被测实现）。
std::uint64_t oracleRowStride(std::uint32_t in_dim) {
    return ((static_cast<std::uint64_t>(in_dim) + 255u) / 256u) * 144u;
}
std::uint64_t oracleSliceBytes(std::uint32_t in_dim, std::uint32_t out_dim) {
    return static_cast<std::uint64_t>(out_dim) * oracleRowStride(in_dim);
}

// 把 [[t0专家...],[t1专家...],...] 压平成 slot = t*n_used + k 序（对齐 Python
// _expert_ids_for）。expert_ids 顺序 = 原始路由顺序（不排序不去重）。
std::vector<std::uint32_t> flattenRoutes(const std::vector<std::vector<std::uint32_t>>& routes) {
    std::vector<std::uint32_t> flat;
    for (const auto& row : routes) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

// ---------------------------------------------------------------------------
// ① groupoffset 聚组：与 rt::MoeGroupPlan 逐项一致 + 保持路由顺序
// ---------------------------------------------------------------------------
void test_intra_group_slot_ascending() {
    // 位置 0 选专家 2、5；位置 1 选专家 2、7；位置 2 选专家 2、1。
    const std::vector<std::uint32_t> ids = flattenRoutes({{2, 5}, {2, 7}, {2, 1}});
    MoeGroupPlan plan;
    buildMoeGroupPlan(ids.data(), /*tokens=*/3, N_USED, plan);
    // 组按 expert_id 升序：1, 2, 5, 7。
    bool ok = plan.groups.size() == 4 && plan.groups[0].expert_id == 1 &&
              plan.groups[1].expert_id == 2 && plan.groups[2].expert_id == 5 &&
              plan.groups[3].expert_id == 7;
    // 专家 2 组：count=3、组内 slot 升序、{0,2,4}。
    const MoeExpertGroup& g2 = plan.groups[1];
    if (ok) ok = g2.count == 3 && g2.offset == 1;
    if (ok) {
        std::vector<std::uint32_t> member;
        for (std::uint32_t j = 0; j < g2.count; ++j) member.push_back(plan.slots[g2.offset + j]);
        ok = member.size() == 3 && member[0] < member[1] && member[1] < member[2] &&
             member[0] == 0 && member[1] == 2 && member[2] == 4;
    }
    // 不变量自检通过（与 rt::MoeGroupPlan 逐项一致）。
    std::string invErr;
    if (ok) ok = vd02AssertGroupPlan(plan, N_USED, N_EXPERT, 3, invErr);
    report("intra_group_slot_ascending", ok, ok ? "" : "组序/组内 slot/不变量破坏");
}

void test_cross_expert_groups_no_bleed() {
    // routes=[[0,1],[2,3],[4,5]]：组按 expert_id 升序 0,1,2,3,4,5，各 count=1。
    const std::vector<std::uint32_t> ids = flattenRoutes({{0, 1}, {2, 3}, {4, 5}});
    MoeGroupPlan plan;
    buildMoeGroupPlan(ids.data(), 3, N_USED, plan);
    bool ok = plan.groups.size() == 6;
    const std::uint32_t expect[6] = {0, 1, 2, 3, 4, 5};
    for (std::uint32_t i = 0; ok && i < 6; ++i) ok = plan.groups[i].expert_id == expect[i];
    report("cross_expert_groups_no_bleed", ok, ok ? "" : "组序不符");
}

void test_routing_order_preserved_not_deduped() {
    // 聚组是置换，不增不减：每 slot 恰好一次，sorted(slots) == 0..total-1。
    const std::vector<std::uint32_t> ids = flattenRoutes({{3, 1}, {4, 1}, {0, 3}, {3, 3}});
    MoeGroupPlan plan;
    buildMoeGroupPlan(ids.data(), 4, N_USED, plan);
    std::vector<std::uint32_t> sorted = plan.slots;
    std::sort(sorted.begin(), sorted.end());
    bool ok = sorted.size() == ids.size();
    for (std::size_t i = 0; ok && i < sorted.size(); ++i) ok = sorted[i] == i;
    report("routing_order_preserved_not_deduped", ok, ok ? "" : "聚组非置换（增/删/重复 slot）");
}

void test_single_group_all_same_expert() {
    // 全选专家 3：单组，offset=0，count=4，slots=[0,1,2,3]。
    const std::vector<std::uint32_t> ids = flattenRoutes({{3, 3}, {3, 3}});
    MoeGroupPlan plan;
    buildMoeGroupPlan(ids.data(), 2, N_USED, plan);
    bool ok = plan.groups.size() == 1 && plan.groups[0].expert_id == 3 &&
              plan.groups[0].offset == 0 && plan.groups[0].count == 4 &&
              plan.slots.size() == 4 && plan.slots[0] == 0 && plan.slots[3] == 3;
    report("single_group_all_same_expert", ok, ok ? "" : "单组聚组不符");
}

// ---------------------------------------------------------------------------
// ② 切片位置：slice_bytes / 源切片起点 / 组内偏移（逐位对照 oracle）
// ---------------------------------------------------------------------------
void test_slice_bytes_formula_bitwise() {
    const std::vector<std::uint32_t> ids = flattenRoutes({{2, 5}, {2, 7}});
    MoeGroupPlan plan;
    buildMoeGroupPlan(ids.data(), 2, N_USED, plan);
    std::vector<Vd02GroupSliceRef> refs;
    std::string err;
    const bool ok = vd02GroupSliceOffsets(plan, N_EMBD, N_FF_EXP, N_EXPERT, refs, err) &&
                    !refs.empty() &&
                    refs[0].slice_bytes == oracleSliceBytes(N_EMBD, N_FF_EXP);
    report("slice_bytes_formula_bitwise", ok, ok ? "" : "slice_bytes 与 oracle 不符");
}

void test_source_slice_offset_per_expert() {
    // 源切片起点 = expert_id × slice_bytes；rows==count；group_offset==组 offset。
    const std::vector<std::uint32_t> ids = flattenRoutes({{1, 3}, {0, 3}});
    MoeGroupPlan plan;
    buildMoeGroupPlan(ids.data(), 2, N_USED, plan);
    std::vector<Vd02GroupSliceRef> refs;
    std::string err;
    const std::uint64_t sb = oracleSliceBytes(N_EMBD, N_FF_EXP);
    bool ok = vd02GroupSliceOffsets(plan, N_EMBD, N_FF_EXP, N_EXPERT, refs, err);
    for (std::size_t i = 0; ok && i < refs.size(); ++i) {
        ok = refs[i].slice_offset == static_cast<std::uint64_t>(refs[i].expert_id) * sb &&
             refs[i].rows == refs[i].count;
        // group_offset 与 plan 同专家组的 offset 对齐。
        for (const MoeExpertGroup& g : plan.groups) {
            if (g.expert_id == refs[i].expert_id) ok = ok && refs[i].group_offset == g.offset;
        }
    }
    report("source_slice_offset_per_expert", ok, ok ? "" : "slice_offset/rows/group_offset 不符");
}

void test_intra_group_jth_slot_reads_jth_row() {
    // 专家 2 被 3 个位置选中 ⇒ count=3，total_bytes=3×slice_bytes；组内 slot 升序。
    const std::vector<std::uint32_t> ids = flattenRoutes({{2, 5}, {2, 7}, {2, 1}});
    MoeGroupPlan plan;
    buildMoeGroupPlan(ids.data(), 3, N_USED, plan);
    std::vector<Vd02GroupSliceRef> refs;
    std::string err;
    const std::uint64_t sb = oracleSliceBytes(N_EMBD, N_FF_EXP);
    bool ok = vd02GroupSliceOffsets(plan, N_EMBD, N_FF_EXP, N_EXPERT, refs, err);
    const Vd02GroupSliceRef* g2 = nullptr;
    for (const Vd02GroupSliceRef& r : refs) {
        if (r.expert_id == 2) g2 = &r;
    }
    if (ok && g2 != nullptr) {
        ok = g2->count == 3 && g2->rows == 3 && g2->slice_bytes == sb &&
             g2->slice_bytes * g2->count == sb * 3u;
        std::vector<std::uint32_t> member;
        for (std::uint32_t j = 0; j < g2->count; ++j) member.push_back(plan.slots[g2->group_offset + j]);
        ok = ok && member.size() == 3 && member[0] < member[1] && member[1] < member[2];
    } else {
        ok = false;
    }
    report("intra_group_jth_slot_reads_jth_row", ok, ok ? "" : "组内第 j 行/总字节不符");
}

// ---------------------------------------------------------------------------
// ③ 一层聚组读取计划 + 预算上限拒绝（groupoffset.py plan_layer_grouped_read）
// ---------------------------------------------------------------------------
void test_basic_plan_total_bytes() {
    const std::vector<std::uint32_t> ids = flattenRoutes({{2, 5}, {2, 7}, {2, 1}});  // 6 slots
    const std::uint64_t sliceBytes = oracleSliceBytes(N_EMBD, N_FF_EXP);
    const std::uint64_t budget = 6u * sliceBytes;  // 刚好够
    MoeGroupPlan gp;
    buildMoeGroupPlan(ids.data(), 3, N_USED, gp);
    Vd02GroupedReadPlan plan;
    std::string err, code;
    const bool ok = vd02PlanLayerGroupedRead(gp, LAYER, N_EMBD, N_FF_EXP, N_EXPERT, N_USED, 3, budget,
                                            plan, err, code) &&
                    plan.total_read_bytes == 6u * sliceBytes && plan.within_budget &&
                    plan.plans.size() == 4;  // 4 个不同专家
    report("basic_plan_total_bytes", ok, ok ? "" : "总读字节/组数/预算不符 err=" + err);
}

void test_budget_cap_rejected() {
    const std::vector<std::uint32_t> ids = flattenRoutes({{2, 5}, {2, 7}, {2, 1}});  // 6 slots
    const std::uint64_t sliceBytes = oracleSliceBytes(N_EMBD, N_FF_EXP);
    const std::uint64_t budget = 6u * sliceBytes - 1u;  // 差 1 字节
    MoeGroupPlan gp;
    buildMoeGroupPlan(ids.data(), 3, N_USED, gp);
    Vd02GroupedReadPlan plan;
    std::string err, code;
    const bool rejected = !vd02PlanLayerGroupedRead(gp, LAYER, N_EMBD, N_FF_EXP, N_EXPERT, N_USED, 3,
                                                   budget, plan, err, code);
    const bool ok = rejected && code == "EIA_OUT_OF_RANGE";
    report("budget_cap_rejected", ok, ok ? "" : "预算超限未拒或 code=" + code);
}

void test_budget_zero_rejected() {
    // budget==0 → 无法判预算 → 拒（不静默通过）。
    const std::vector<std::uint32_t> ids = flattenRoutes({{2, 5}});
    MoeGroupPlan gp;
    buildMoeGroupPlan(ids.data(), 2, N_USED, gp);
    Vd02GroupedReadPlan plan;
    std::string err, code;
    const bool rejected = !vd02PlanLayerGroupedRead(gp, LAYER, N_EMBD, N_FF_EXP, N_EXPERT, N_USED, 2,
                                                   /*budget_bytes=*/0, plan, err, code);
    const bool ok = rejected && code == "EIA_OUT_OF_RANGE";
    report("budget_zero_rejected", ok, ok ? "" : "budget=0 未拒或 code=" + code);
}

void test_budget_generous_passes() {
    const std::vector<std::uint32_t> ids = flattenRoutes({{0, 1}, {2, 3}, {4, 5}});  // 6 slots
    MoeGroupPlan gp;
    buildMoeGroupPlan(ids.data(), 3, N_USED, gp);
    Vd02GroupedReadPlan plan;
    std::string err, code;
    const bool ok = vd02PlanLayerGroupedRead(gp, LAYER, N_EMBD, N_FF_EXP, N_EXPERT, N_USED, 3,
                                            1000000000000ull, plan, err, code) &&
                    plan.within_budget && plan.total_read_bytes == 6u * oracleSliceBytes(N_EMBD, N_FF_EXP);
    report("budget_generous_passes", ok, ok ? "" : "宽松预算未放行 err=" + err);
}

// ---------------------------------------------------------------------------
// ⑦ 等待上限常量
// ---------------------------------------------------------------------------
void test_wait_timeout_constant() {
    report("wait_timeout_constant", vd02KWaitTimeoutMs == 60000ull,
           vd02KWaitTimeoutMs == 60000ull ? "" : "K_MOE_WAIT_TIMEOUT_MS != 60000");
}

// ---------------------------------------------------------------------------
// ④⑤⑥ errpath：七类注入 + 重试 + 发布前裁决（对齐 errpath.py test_vd02_03）
// ---------------------------------------------------------------------------
constexpr std::uint64_t SLICE_BYTES = static_cast<std::uint64_t>(N_FF_EXP) *
                                     ((static_cast<std::uint64_t>(N_EMBD) + 255u) / 256u) * 144u;

// 造一个读点计划切片（expert_id，rows，offset）。
Vd02GroupSliceRef mkRef(std::uint32_t expert_id, std::uint32_t rows, std::uint32_t offset) {
    Vd02GroupSliceRef r;
    r.expert_id = expert_id;
    r.slice_offset = static_cast<std::uint64_t>(expert_id) * SLICE_BYTES;
    r.slice_bytes = SLICE_BYTES;
    r.rows = rows;
    r.group_offset = offset;
    r.count = rows;
    return r;
}

void test_max_retry_is_one() {
    // 重读上限 = 1：构造 attempts 前两项，retried 判定用序列长度间接验。
    // 用单读点两次尝试验 retried/retries_used/retries_remaining。
    std::vector<Vd02ReadAttempt> attempts;
    attempts.push_back(Vd02ReadAttempt{Vd02ReadOutcome::RetryableError, SLICE_BYTES * 2, 0, "retryable"});
    attempts.push_back(Vd02ReadAttempt{Vd02ReadOutcome::Success, SLICE_BYTES * 2, SLICE_BYTES * 2, "clean"});
    const Vd02ErrorEntry e = vd02ClassifyReadPoint(LAYER, 3, 0, Vd02ReadPhase::Await, attempts);
    const bool ok = e.retried && e.retries_used == 1 && e.retries_remaining == 0;
    report("max_retry_is_one", ok, ok ? "" : "重试计数不符");
}

void test_corrupt_with_two_attempts_does_not_reread() {
    // 损坏即便塞了 2 次尝试（第 2 次塞成「成功」），也不重读、终态仍损坏。
    std::vector<Vd02ReadAttempt> attempts;
    attempts.push_back(Vd02ReadAttempt{Vd02ReadOutcome::Fatal, SLICE_BYTES * 2, SLICE_BYTES * 2, "checksum"});
    attempts.push_back(Vd02ReadAttempt{Vd02ReadOutcome::Success, SLICE_BYTES * 2, SLICE_BYTES * 2, "clean"});
    const Vd02ErrorEntry e = vd02ClassifyReadPoint(LAYER, 3, 0, Vd02ReadPhase::Checksum, attempts);
    const bool ok = e.outcome == Vd02ReadOutcome::Fatal && !e.retried && !e.retryable &&
                    e.retries_used == 0 && e.code == Vd02Code::Internal;
    report("corrupt_with_two_attempts_does_not_reread", ok, ok ? "" : "损坏被误重读");
}

void test_no_attempts_is_terminal_failure() {
    const Vd02ErrorEntry e = vd02ClassifyReadPoint(LAYER, 3, 0, Vd02ReadPhase::Transfer, {});
    const bool ok = e.code != Vd02Code::Ok && e.outcome == Vd02ReadOutcome::Fatal;
    report("no_attempts_is_terminal_failure", ok, ok ? "" : "空尝试未保守判失败");
}

void test_clean_read_publishes_layer() {
    Vd02GroupSliceRef ref = mkRef(3, 2, 0);
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Transfer;
    rp.attempts.push_back(Vd02ReadAttempt{Vd02ReadOutcome::Success, SLICE_BYTES * 2, SLICE_BYTES * 2, "clean"});
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    const bool ok = rep.verdict == engine::Vd02Verdict::PublishLayer && rep.publishable() &&
                    table.entries.empty() && rep.message.find("clean") != std::string::npos;
    report("clean_read_publishes_layer", ok, ok ? "" : "干净读未放行");
}

void test_interrupt_retryable_classified() {
    Vd02GroupSliceRef ref = mkRef(3, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::Interrupt;
    f.retryable = true;
    f.requested_bytes = SLICE_BYTES * 2;
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Await;
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    const bool ok = !table.entries.empty() && table.entries[0].retryable &&
                    table.entries[0].phase == Vd02ReadPhase::Await &&
                    rep.verdict == engine::Vd02Verdict::FailLayer;
    report("interrupt_retryable_classified", ok, ok ? "" : "可重试中断分类错");
}

void test_interrupt_not_retryable_when_conservative() {
    Vd02GroupSliceRef ref = mkRef(3, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::Interrupt;
    f.retryable = false;
    f.requested_bytes = SLICE_BYTES * 2;
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Await;
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    const bool ok = !table.entries.empty() && !table.entries[0].retryable &&
                    table.entries[0].code == Vd02Code::Internal;
    report("interrupt_not_retryable_when_conservative", ok, ok ? "" : "保守中断误标可重试");
}

void test_short_read_not_retryable() {
    Vd02GroupSliceRef ref = mkRef(7, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::ShortRead;
    f.requested_bytes = SLICE_BYTES * 2;
    f.actual_bytes = 10;  // 实读 < 请求
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Transfer;
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    const bool ok = !table.entries.empty() && table.entries[0].code == Vd02Code::InvalidArgument &&
                    !table.entries[0].retryable &&
                    table.entries[0].outcome == Vd02ReadOutcome::Success &&
                    rep.verdict == engine::Vd02Verdict::FailLayer &&
                    !rep.short_read_points.empty();
    report("short_read_not_retryable", ok, ok ? "" : "短读分类/裁决错");
}

void test_eof_is_short_read_not_retryable() {
    Vd02GroupSliceRef ref = mkRef(3, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::Eof;
    f.requested_bytes = SLICE_BYTES * 2;
    f.actual_bytes = 0;  // 提前 EOF → 实读 0
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Transfer;
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    const bool ok = !table.entries.empty() && table.entries[0].code == Vd02Code::InvalidArgument &&
                    !table.entries[0].retryable &&
                    rep.verdict == engine::Vd02Verdict::FailLayer;
    report("eof_is_short_read_not_retryable", ok, ok ? "" : "EOF 分类/裁决错");
}

void test_checksum_mismatch_corrupt_no_retry() {
    Vd02GroupSliceRef ref = mkRef(3, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::ChecksumMismatch;
    f.requested_bytes = SLICE_BYTES * 2;
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Checksum;
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    const bool ok = !table.entries.empty() && table.entries[0].outcome == Vd02ReadOutcome::Fatal &&
                    !table.entries[0].retryable &&
                    rep.verdict == engine::Vd02Verdict::FailLayer && !rep.corrupt_points.empty();
    report("checksum_mismatch_corrupt_no_retry", ok, ok ? "" : "校验不符分类/裁决错");
}

void test_out_of_range_at_bind_rejects_session() {
    Vd02GroupSliceRef ref = mkRef(5, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::OutOfRange;
    f.requested_bytes = SLICE_BYTES * 2;
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Bind;
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    const bool ok = rep.verdict == engine::Vd02Verdict::RejectSession;
    report("out_of_range_at_bind_rejects_session", ok, ok ? "" : "越界未 REJECT_SESSION");
}

void test_misaligned_at_transfer_fails_layer() {
    // 异常对齐（exception_aligned=false）落短读档（SUCCESS 但实读不足）→ FAIL_LAYER（不发布
    // 半结果），不 REJECT。这是「异常对齐」注入，不是「截断（TRANSFER FATAL）」——后者由
    // test_truncated_at_transfer_rejects_session 真注入覆盖（名实相符）。
    Vd02GroupSliceRef ref = mkRef(5, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::Misaligned;  // 异常对齐落不齐；用 TRANSFER + 不齐
    f.requested_bytes = SLICE_BYTES * 2;
    f.actual_bytes = SLICE_BYTES * 2;
    f.exception_aligned = false;  // 强制不齐 → 落短读档（SUCCESS 但不足）
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Transfer;
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    // 异常对齐落短读档（SUCCESS 档）→ FAIL_LAYER（不发布半结果），不 REJECT。
    const bool ok = rep.verdict == engine::Vd02Verdict::FailLayer && !rep.publishable();
    report("misaligned_at_transfer_fails_layer", ok, ok ? "" : "异常对齐未 FAIL_LAYER");
}

// 真注入「截断」：TRANSFER 阶段 FATAL（ChecksumMismatch，读返回但核对不过）→ 断言
// REJECT_SESSION（vd02PreReleaseCheck 规则1：BIND/TRANSFER 阶段 FATAL→拒绝会话，§11 行3
// 「文件被改、截断、版本不符→拒绝开会话或本层失败」）。对齐 Python ref
// test_vd02_03.py test_truncation_at_transfer_rejects_session（CHECKSUM_MISMATCH@TRANSFER
// → REJECT_SESSION），补上截断→REJECT_SESSION 分支的回归保护。
void test_truncated_at_transfer_rejects_session() {
    Vd02GroupSliceRef ref = mkRef(5, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::ChecksumMismatch;  // 读返回但核对不过 → FATAL
    f.requested_bytes = SLICE_BYTES * 2;
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Transfer;  // 截断发生在搬运阶段
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    // TRANSFER FATAL → REJECT_SESSION（截断→拒绝会话，不发布半结果）。
    const bool ok = rep.verdict == engine::Vd02Verdict::RejectSession && !rep.publishable();
    report("truncated_at_transfer_rejects_session", ok, ok ? "" : "截断（TRANSFER FATAL）未 REJECT_SESSION");
}

void test_mixed_errors_priority_reject_over_short() {
    // 既有越界（BIND）又有短读：越界优先判 REJECT_SESSION。
    Vd02GroupSliceRef refOor = mkRef(5, 2, 0);
    Vd02ReadFault fOor;
    fOor.kind = Vd02InjectKind::OutOfRange;
    fOor.requested_bytes = SLICE_BYTES * 2;
    Vd02ReadPoint rpOor;
    rpOor.ref = &refOor;
    rpOor.phase = Vd02ReadPhase::Bind;
    rpOor.attempts.push_back(vd02AttemptFromFault(&refOor, &fOor, SLICE_BYTES * 2));

    Vd02GroupSliceRef refShort = mkRef(7, 2, 0);
    Vd02ReadFault fShort;
    fShort.kind = Vd02InjectKind::ShortRead;
    fShort.requested_bytes = SLICE_BYTES * 2;
    fShort.actual_bytes = 5;
    Vd02ReadPoint rpShort;
    rpShort.ref = &refShort;
    rpShort.phase = Vd02ReadPhase::Transfer;
    rpShort.attempts.push_back(vd02AttemptFromFault(&refShort, &fShort, SLICE_BYTES * 2));

    Vd02ErrorTable table = vd02ClassifyReads({rpOor, rpShort}, LAYER);
    Vd02PreReleaseReport rep = vd02PreReleaseCheck(table);
    const bool ok = rep.verdict == engine::Vd02Verdict::RejectSession;
    report("mixed_errors_priority_reject_over_short", ok, ok ? "" : "越界未优先 REJECT");
}

void test_retryable_code_table() {
    // v1 runtime.mm 码表：只有 OutOfMemory/Timeout 可重试，其余不可重试。
    const bool ok = vd02RetryableCode(Vd02Code::OutOfMemory) && vd02RetryableCode(Vd02Code::Timeout) &&
                    !vd02RetryableCode(Vd02Code::InvalidArgument) && !vd02RetryableCode(Vd02Code::Internal) &&
                    !vd02RetryableCode(Vd02Code::Ok);
    report("retryable_code_table", ok, ok ? "" : "可重试码表与 v1 不符");
}

void test_short_read_never_retries_even_with_two_attempts() {
    // 短读恒不可重试：即便调用方塞了 2 次尝试（都是短读），最终仍 InvalidArgument、不可重试。
    std::vector<Vd02ReadAttempt> attempts;
    attempts.push_back(Vd02ReadAttempt{Vd02ReadOutcome::Success, SLICE_BYTES * 2, 10, "short"});
    attempts.push_back(Vd02ReadAttempt{Vd02ReadOutcome::Success, SLICE_BYTES * 2, 10, "short"});
    const Vd02ErrorEntry e = vd02ClassifyReadPoint(LAYER, 3, 0, Vd02ReadPhase::Transfer, attempts);
    const bool ok = e.code == Vd02Code::InvalidArgument && !e.retryable;
    report("short_read_never_retries_even_with_two_attempts", ok, ok ? "" : "短读被误重试");
}

void test_table_entry_fields_present() {
    Vd02GroupSliceRef ref = mkRef(3, 2, 0);
    Vd02ReadFault f;
    f.kind = Vd02InjectKind::ChecksumMismatch;
    f.requested_bytes = SLICE_BYTES * 2;
    Vd02ReadPoint rp;
    rp.ref = &ref;
    rp.phase = Vd02ReadPhase::Checksum;
    rp.attempts.push_back(vd02AttemptFromFault(&ref, &f, SLICE_BYTES * 2));
    Vd02ErrorTable table = vd02ClassifyReads({rp}, LAYER);
    const bool ok = !table.entries.empty() && table.entries[0].layer == LAYER &&
                    table.entries[0].expert_id == 3 && table.entries[0].segment == 0 &&
                    table.entries[0].phase == Vd02ReadPhase::Checksum;
    report("table_entry_fields_present", ok, ok ? "" : "错误表字段缺失");
}

}  // namespace

int main() {
    // groupoffset
    test_intra_group_slot_ascending();
    test_cross_expert_groups_no_bleed();
    test_routing_order_preserved_not_deduped();
    test_single_group_all_same_expert();
    test_slice_bytes_formula_bitwise();
    test_source_slice_offset_per_expert();
    test_intra_group_jth_slot_reads_jth_row();
    test_basic_plan_total_bytes();
    test_budget_cap_rejected();
    test_budget_zero_rejected();
    test_budget_generous_passes();
    test_wait_timeout_constant();
    // errpath
    test_max_retry_is_one();
    test_corrupt_with_two_attempts_does_not_reread();
    test_no_attempts_is_terminal_failure();
    test_clean_read_publishes_layer();
    test_interrupt_retryable_classified();
    test_interrupt_not_retryable_when_conservative();
    test_short_read_not_retryable();
    test_eof_is_short_read_not_retryable();
    test_checksum_mismatch_corrupt_no_retry();
    test_out_of_range_at_bind_rejects_session();
    test_misaligned_at_transfer_fails_layer();
    test_truncated_at_transfer_rejects_session();
    test_mixed_errors_priority_reject_over_short();
    test_retryable_code_table();
    test_short_read_never_retries_even_with_two_attempts();
    test_table_entry_fields_present();

    std::printf("[qwen4exp_vd02_selftest] 总计：通过 %d / 失败 %d\n", g_ran - g_failures, g_failures);
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
