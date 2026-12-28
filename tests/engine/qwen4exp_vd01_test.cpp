// tests/engine/qwen4exp_vd01_test.cpp —— VD01 同步按需读纯逻辑自测
// (qwen4exp_vd01_selftest)。
//
// 权威设计：architecture.md §9.1「同步按需读（基线）」；VD01 云端卡
// （vd01/syncread.py + vd01/tests/test_syncread.py 逐位对照）。
//
// 验收硬门（VD01 卡面）：
//   ① 段地址逐位对照独立重算公式 offset = data_base + tensor_offset +
//      e × seg_bytes，seg_bytes = out_dim × ceil(in_dim/256) × 144（对齐
//      vc01.validator.compute_runtime_address 与 v1 mul_mat_id_q4_k 的
//      id×sliceBytes）；
//   ② 乱序返回 / 重复专家：原序去重（保留首次出现次序、不排序、重复只读一次）；
//   ③ 越界专家号 / 空 ids / 工作集超 top-k / 预算超限：确定性拒绝带 EIA 码；
//   ④ 只读执行：read_fn 只被调取字节、无写回；短读拒；三段齐备才发布；
//   ⑤ 校验后合并：verify 回调强制全覆盖（缺键/不符 → EIA_CHECKSUM_MISMATCH）；
//   ⑥ 首差定位：失败信息带 layer/专家号/段名。
//
// 门控：QWEN4EXP_VD01_SYNCREAD（默认关）。本测直接驱动纯逻辑层（不经 moe_experts
// 的 GPU 路径），段地址用独立内联公式重算做逐位对照（不依赖 vc01 物理库）。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "qwen4exp_moe.cpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using engine::MoeCode;
using engine::MoeStatus;
using engine::Vd01ReadFn;
using engine::Vd01SegKey;
using engine::Vd01SyncExpertPlan;
using engine::Vd01SyncReadPlan;
using engine::vd01PlanLayerSyncRead;
using engine::vd01ExecuteSyncRead;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_vd01_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_vd01_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

// ---- env 保存/恢复（本测不依赖 env，纯逻辑层直接调；保留占位对称）----

// ---- 合成小几何（与 vd01/tests/test_syncread.py 同形）----
constexpr std::uint32_t N_EMBD = 256;     // = 1 个 Q4_K 块，gate/up row_stride=144
constexpr std::uint32_t N_FF_EXP = 512;
constexpr std::uint32_t N_EXPERT = 8;
constexpr std::uint32_t TOP_K = 2;
constexpr std::uint64_t DATA_BASE = 4096;
constexpr std::uint64_t TENSOR_OFFSET_BY_SEG[3] = {0, 73728, 147456};
constexpr std::uint64_t DATA_BASE_BY_SEG[3] = {DATA_BASE, DATA_BASE, DATA_BASE};

// 段 seg 的 (in_dim, out_dim)。
void ioForSeg(std::uint32_t seg, std::uint32_t& in_dim, std::uint32_t& out_dim) {
    if (seg == 2u) {  // down
        in_dim = N_FF_EXP;
        out_dim = N_EMBD;
    } else {  // gate / up
        in_dim = N_EMBD;
        out_dim = N_FF_EXP;
    }
}

// 独立重算段长（oracle，不复用被测实现）：out_dim × ceil(in_dim/256) × 144。
std::uint64_t oracleSegBytes(std::uint32_t in_dim, std::uint32_t out_dim) {
    const std::uint64_t row_stride = ((static_cast<std::uint64_t>(in_dim) + 255u) / 256u) * 144u;
    return static_cast<std::uint64_t>(out_dim) * row_stride;
}

// 独立重算段地址（oracle，对齐 vc01.validator.compute_runtime_address）。
std::uint64_t oracleOffset(int layer, std::uint32_t seg, std::uint32_t global_expert,
                           std::uint64_t data_base, std::uint64_t tensor_offset) {
    (void)layer;  // 段地址与层号无关（层号仅进首差定位信息）。
    std::uint32_t in_dim = 0, out_dim = 0;
    ioForSeg(seg, in_dim, out_dim);
    const std::uint64_t seg_bytes = oracleSegBytes(in_dim, out_dim);
    return data_base + tensor_offset + static_cast<std::uint64_t>(global_expert) * seg_bytes;
}

constexpr std::uint64_t kBigLimit = ~static_cast<std::uint64_t>(0);  // 不拦本卡计划

// 段字节确定性派生（合成，不物化整片）：仅供 read_fn 返回长度正确的缓冲。
std::vector<std::uint8_t> segBytes(std::uint64_t offset, std::uint64_t length) {
    std::vector<std::uint8_t> v(static_cast<std::size_t>(length));
    for (std::uint64_t i = 0; i < length; ++i) {
        v[static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>(((offset + i) * 131 + 7) & 0xFFu);
    }
    return v;
}

// ---------------------------------------------------------------------------
// ① 段地址逐位对照独立重算公式
// ---------------------------------------------------------------------------
void test_segment_address_bitwise() {
    bool ok = true;
    std::string why;
    for (std::uint32_t e = 0; e < N_EXPERT && ok; ++e) {
        for (std::uint32_t seg = 0; seg < 3u && ok; ++seg) {
            std::uint32_t in_dim = 0, out_dim = 0;
            ioForSeg(seg, in_dim, out_dim);
            const std::uint64_t exp_off = oracleOffset(0, seg, e, DATA_BASE, TENSOR_OFFSET_BY_SEG[seg]);
            const std::uint64_t exp_len = oracleSegBytes(in_dim, out_dim);
            // 用单专家单层计划定位该段。
            const std::uint32_t ids[1] = {e};
            Vd01SyncReadPlan plan;
            std::string err, code;
            if (!vd01PlanLayerSyncRead(0, ids, 1, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD, N_FF_EXP,
                                       N_EXPERT, TOP_K, kBigLimit, plan, err, code)) {
                ok = false;
                why = "e=" + std::to_string(e) + " seg=" + std::to_string(seg) + " 计划拒绝 " + code +
                      " " + err;
                break;
            }
            const auto& s = plan.experts[0].segs[seg];
            if (s.offset != exp_off) {
                ok = false;
                why = "e=" + std::to_string(e) + " seg=" + std::to_string(seg) + " offset " +
                      std::to_string(s.offset) + " != 期望 " + std::to_string(exp_off);
            } else if (s.length != exp_len) {
                ok = false;
                why = "e=" + std::to_string(e) + " seg=" + std::to_string(seg) + " length " +
                      std::to_string(s.length) + " != 期望 " + std::to_string(exp_len);
            }
        }
    }
    report("segment_address_bitwise", ok, why);
}

void test_offset_formula_data_base_plus_e_times_seg_bytes() {
    // gate: in=256, out=512, seg_bytes=512×144=73728；layer=3, e=5。
    const std::uint64_t seg_bytes = oracleSegBytes(N_EMBD, N_FF_EXP);
    const std::uint32_t ids[1] = {5};
    Vd01SyncReadPlan plan;
    std::string err, code;
    const bool ok = vd01PlanLayerSyncRead(3, ids, 1, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD, N_FF_EXP,
                                          N_EXPERT, TOP_K, kBigLimit, plan, err, code) &&
                    plan.experts[0].segs[0].offset ==
                        DATA_BASE + TENSOR_OFFSET_BY_SEG[0] + 5ull * seg_bytes;
    report("offset_formula_data_base_plus_e_times_seg_bytes", ok,
           ok ? "" : "offset != data_base + tensor_offset + e×seg_bytes");
}

void test_last_segment_in_range() {
    const std::uint32_t ids[1] = {N_EXPERT - 1};
    Vd01SyncReadPlan plan;
    std::string err, code;
    bool ok = vd01PlanLayerSyncRead(0, ids, 1, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD, N_FF_EXP,
                                    N_EXPERT, TOP_K, kBigLimit, plan, err, code);
    if (ok) {
        for (std::uint32_t seg = 0; seg < 3u; ++seg) {
            if (plan.experts[0].segs[seg].global_expert != N_EXPERT - 1) ok = false;
        }
    }
    report("last_segment_in_range", ok, ok ? "" : "末专家号段定位异常");
}

// ---------------------------------------------------------------------------
// 拒绝：越界 / 空 / 工作集超 top-k / 预算超限
// ---------------------------------------------------------------------------
void test_expert_out_of_range_rejected() {
    const std::uint32_t ids[1] = {N_EXPERT};  // 越界
    Vd01SyncReadPlan plan;
    std::string err, code;
    const bool rejected = !vd01PlanLayerSyncRead(0, ids, 1, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD,
                                                 N_FF_EXP, N_EXPERT, TOP_K, kBigLimit, plan, err, code);
    const bool ok = rejected && code == "EIA_BAD_TENSOR";
    report("expert_out_of_range_rejected", ok,
           ok ? "" : "越界未拒或 code=" + code + " err=" + err);
}

// VC01 补充：坏专家索引「全拒」——除边界值 N_EXPERT 外，核三类极端坏索引：
//   ① 远超 n_expert（如 999999、0xFFFFFFFE）；
//   ② 「负值」以 uint32 回绕（0xFFFFFFFF = -1、0x80000000 = INT_MIN）——ids 是
//      uint32_t*，负号索引以巨大无符号值表达，仍 >= n_expert，须确定性拒绝；
//   ③ 混合列表中夹一个坏索引（首差定位须点到该专家号）。
// 全部应拒绝且 code == EIA_BAD_TENSOR（对齐 vd01LocateSegment 的 >= n_expert 检查）。
void test_bad_expert_indices_all_rejected() {
    struct BadCase {
        std::uint32_t id;
        const char* needle;
    };
    // 覆盖：远超上界、uint32 回绕的「负值」、边界上界。
    const BadCase cases[] = {
        {999999u, "999999"},                                  // 远超 n_expert
        {0xFFFFFFFEu, "4294967294"},                          // 远超
        {0xFFFFFFFFu, "4294967295"},                          // -1 回绕
        {0x80000000u, "2147483648"},                          // INT_MIN 回绕
        {static_cast<std::uint32_t>(-1), "4294967295"},       // 显式 -1
        {N_EXPERT, "8"},                                      // 边界上界（= n_expert）
    };
    bool ok = true;
    std::string why;
    for (const BadCase& c : cases) {
        const std::uint32_t ids[1] = {c.id};
        Vd01SyncReadPlan plan;
        std::string err, code;
        const bool rejected = !vd01PlanLayerSyncRead(0, ids, 1, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG,
                                                     N_EMBD, N_FF_EXP, N_EXPERT, TOP_K, kBigLimit, plan, err,
                                                     code);
        if (!rejected) {
            ok = false;
            why = "id=" + std::to_string(c.id) + " 未拒（应 EIA_BAD_TENSOR）";
            break;
        }
        if (code != "EIA_BAD_TENSOR") {
            ok = false;
            why = "id=" + std::to_string(c.id) + " code=" + code + "（应 EIA_BAD_TENSOR）";
            break;
        }
        // 首差定位信息应含该专家号。
        if (err.find(c.needle) == std::string::npos) {
            ok = false;
            why = "id=" + std::to_string(c.id) + " 首差信息未含专家号：" + err;
            break;
        }
    }
    // 混合列表：合法 0/1 与一个坏索引 999999 并存——去重保留坏索引，定位层逐段判拒。
    if (ok) {
        const std::uint32_t ids[4] = {0u, 1u, 999999u, 0u};
        Vd01SyncReadPlan plan;
        std::string err, code;
        const bool rejected = !vd01PlanLayerSyncRead(0, ids, 4, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD,
                                                     N_FF_EXP, N_EXPERT, TOP_K, kBigLimit, plan, err, code);
        if (!rejected || code != "EIA_BAD_TENSOR" || err.find("999999") == std::string::npos) {
            ok = false;
            why = "混合列表未拒或首差未点到 999999：code=" + code + " err=" + err;
        }
    }
    report("bad_expert_indices_all_rejected", ok, why);
}

void test_empty_ids_rejected() {
    Vd01SyncReadPlan plan;
    std::string err, code;
    const bool rejected = !vd01PlanLayerSyncRead(0, nullptr, 0, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG,
                                                 N_EMBD, N_FF_EXP, N_EXPERT, TOP_K, kBigLimit, plan, err,
                                                 code);
    const bool ok = rejected && code == "EIA_BAD_GEOMETRY";
    report("empty_ids_rejected", ok, ok ? "" : "空 ids 未拒或 code=" + code);
}

// lead 21:40 范围裁定：top-k 是每个位置（每个 token）选中专家的上限（§7.4），
// 不是一层并集的上限。层工作集 = 所有位置路由专家并集（最多 n_expert），可超
// top-k，是合法路由形态（§9.1 无「>top_k 拒绝」约定）。故 distinct > top_k
// 必须通过，不拒。反例改正例（原「应拒」改「必须通过」）。
void test_workset_may_exceed_top_k() {
    // distinct=4 > top_k=2（N_EXPERT=8 内）：合法，必须产计划、不拒。
    const std::uint32_t ids[4] = {0, 1, 2, 3};
    Vd01SyncReadPlan plan;
    std::string err, code;
    const bool ok = vd01PlanLayerSyncRead(0, ids, 4, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD,
                                         N_FF_EXP, N_EXPERT, TOP_K, kBigLimit, plan, err, code) &&
                    plan.experts.size() == 4 && plan.experts[0].global_expert == 0 &&
                    plan.experts[3].global_expert == 3;
    report("workset_may_exceed_top_k", ok,
           ok ? "" : "distinct>top_k 被误拒或计划不符 code=" + code + " err=" + err);
}

// 真实形态正例：n_expert=4/n_used=3/tokens=3/distinct=4（lead 21:40 退回的那条，
// 从「应拒」改「必须通过」）。模拟 moe_experts 扁平路由 ids（tokens×n_used）。
void test_real_form_distinct4_top_k3_must_pass() {
    const std::uint32_t n_expert = 4, n_used = 3, tokens = 3;
    // 跨 3 个位置各选 n_used=3 个专家，并集 distinct=4（合法路由形态）。
    const std::uint32_t ids[9] = {2, 2, 0, 1, 2, 2, 3, 0, 3};
    const std::size_t total = static_cast<std::size_t>(tokens) * n_used;
    Vd01SyncReadPlan plan;
    std::string err, code;
    const bool ok = vd01PlanLayerSyncRead(0, ids, total, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD,
                                         N_FF_EXP, n_expert, n_used, kBigLimit, plan, err, code) &&
                    plan.experts.size() == 4;
    report("real_form_distinct4_top_k3_must_pass", ok,
           ok ? "" : "合法工作集被误拒 code=" + code + " err=" + err);
}

void test_budget_cap_rejected() {
    const std::uint32_t ids[2] = {0, 1};
    Vd01SyncReadPlan plan;
    std::string err, code;
    // 极小上限（1 字节）→ 必超预算。
    const bool rejected = !vd01PlanLayerSyncRead(0, ids, 2, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD,
                                                 N_FF_EXP, N_EXPERT, TOP_K, /*limit_bytes=*/1, plan, err,
                                                 code);
    const bool ok = rejected && code == "EIA_OUT_OF_RANGE";
    report("budget_cap_rejected", ok, ok ? "" : "预算超限未拒或 code=" + code);
}

void test_budget_none_rejected() {
    const std::uint32_t ids[2] = {0, 1};
    Vd01SyncReadPlan plan;
    std::string err, code;
    // limit_bytes==0 → 无法判预算 → 拒（不静默通过）。
    const bool rejected = !vd01PlanLayerSyncRead(0, ids, 2, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD,
                                                 N_FF_EXP, N_EXPERT, TOP_K, /*limit_bytes=*/0, plan, err,
                                                 code);
    const bool ok = rejected && code == "EIA_OUT_OF_RANGE";
    report("budget_none_rejected", ok, ok ? "" : "limit=0 未拒或 code=" + code);
}

// ---------------------------------------------------------------------------
// ② 乱序返回 / 重复专家：原序去重
// ---------------------------------------------------------------------------
void test_reordered_experts_preserved() {
    // 乱序返回 [1,0]：去重后保留首次出现次序 [1,0]（不排序）。
    const std::uint32_t ids[2] = {1, 0};
    Vd01SyncReadPlan plan;
    std::string err, code;
    const bool ok = vd01PlanLayerSyncRead(0, ids, 2, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD, N_FF_EXP,
                                          N_EXPERT, TOP_K, kBigLimit, plan, err, code) &&
                    plan.experts.size() == 2 && plan.experts[0].global_expert == 1 &&
                    plan.experts[1].global_expert == 0;
    report("reordered_experts_preserved", ok, ok ? "" : "乱序未保留首次出现次序");
}

void test_duplicate_experts_read_once() {
    // 重复专家 [2,2,3]：去重后 [2,3]（只读一次）。
    const std::uint32_t ids[3] = {2, 2, 3};
    Vd01SyncReadPlan plan;
    std::string err, code;
    const bool ok = vd01PlanLayerSyncRead(0, ids, 3, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD, N_FF_EXP,
                                          N_EXPERT, TOP_K, kBigLimit, plan, err, code) &&
                    plan.experts.size() == 2 && plan.experts[0].global_expert == 2 &&
                    plan.experts[1].global_expert == 3;
    report("duplicate_experts_read_once", ok, ok ? "" : "重复未去重");
}

void test_three_segments_per_expert_and_bytes() {
    const std::uint32_t ids[2] = {0, 1};
    Vd01SyncReadPlan plan;
    std::string err, code;
    bool ok = vd01PlanLayerSyncRead(0, ids, 2, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD, N_FF_EXP,
                                    N_EXPERT, TOP_K, kBigLimit, plan, err, code);
    if (ok) {
        ok = plan.experts.size() == 2 && plan.experts[0].segs[0].seg == 0 &&
             plan.experts[0].segs[1].seg == 1 && plan.experts[0].segs[2].seg == 2;
        const std::uint64_t per_expert = oracleSegBytes(N_EMBD, N_FF_EXP)      // gate
                                         + oracleSegBytes(N_EMBD, N_FF_EXP)   // up
                                         + oracleSegBytes(N_FF_EXP, N_EMBD);  // down
        if (ok && plan.layer_read_bytes != 2 * per_expert) {
            ok = false;
        }
    }
    report("three_segments_per_expert_and_bytes", ok, ok ? "" : "三段结构或层读字节不符");
}

// ---------------------------------------------------------------------------
// ③④ 只读执行：无写回、短读拒、三段齐备才发布
// ---------------------------------------------------------------------------
Vd01SyncReadPlan makePlan(const std::uint32_t* ids, std::size_t n) {
    Vd01SyncReadPlan plan;
    std::string err, code;
    vd01PlanLayerSyncRead(0, ids, n, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD, N_FF_EXP, N_EXPERT, TOP_K,
                          kBigLimit, plan, err, code);
    return plan;
}

void test_read_only_no_write() {
    const std::uint32_t ids[2] = {0, 1};
    const Vd01SyncReadPlan plan = makePlan(ids, 2);
    int read_calls = 0;
    Vd01ReadFn io;
    io.read = [&](std::uint64_t, std::uint64_t length, std::vector<std::uint8_t>& out) -> std::size_t {
        ++read_calls;
        out = segBytes(0, length);
        return out.size();
    };
    std::vector<std::pair<Vd01SegKey, std::vector<std::uint8_t>>> result;
    std::string err, code;
    const bool ok = vd01ExecuteSyncRead(plan, io, /*verify=*/nullptr, result, err, code) &&
                    read_calls == 2 * 3 && result.size() == 2 * 3;
    report("read_only_no_write", ok, ok ? "" : "只读执行读次数或发布数不符 reads=" +
                                               std::to_string(read_calls));
}

void test_read_offsets_use_approved_addressing() {
    const std::uint32_t ids[2] = {0, 1};
    const Vd01SyncReadPlan plan = makePlan(ids, 2);
    std::vector<std::uint64_t> first_off(1, 0);
    std::vector<std::uint64_t> first_len(1, 0);
    Vd01ReadFn io;
    io.read = [&](std::uint64_t offset, std::uint64_t length, std::vector<std::uint8_t>& out) -> std::size_t {
        if (first_off[0] == 0 && first_len[0] == 0) {
            first_off[0] = offset;
            first_len[0] = length;
        }
        out = segBytes(offset, length);
        return out.size();
    };
    std::vector<std::pair<Vd01SegKey, std::vector<std::uint8_t>>> result;
    std::string err, code;
    const std::uint64_t exp_off = DATA_BASE + TENSOR_OFFSET_BY_SEG[0] + 0 * oracleSegBytes(N_EMBD, N_FF_EXP);
    const bool ok = vd01ExecuteSyncRead(plan, io, nullptr, result, err, code) && first_off[0] == exp_off &&
                    first_len[0] == oracleSegBytes(N_EMBD, N_FF_EXP);
    report("read_offsets_use_approved_addressing", ok,
           ok ? "" : "首读偏移/长度未用已审地址");
}

void test_short_read_rejected() {
    const std::uint32_t ids[2] = {0, 1};
    const Vd01SyncReadPlan plan = makePlan(ids, 2);
    Vd01ReadFn io;
    io.read = [](std::uint64_t, std::uint64_t length, std::vector<std::uint8_t>& out) -> std::size_t {
        out.assign(static_cast<std::size_t>(length) - 1, 0);  // 短读 1 字节
        return out.size();
    };
    std::vector<std::pair<Vd01SegKey, std::vector<std::uint8_t>>> result;
    std::string err, code;
    const bool rejected = !vd01ExecuteSyncRead(plan, io, nullptr, result, err, code);
    const bool ok = rejected && code == "EIA_OUT_OF_RANGE";
    report("short_read_rejected", ok, ok ? "" : "短读未拒或 code=" + code);
}

void test_three_segments_publish_only_when_complete() {
    const std::uint32_t ids[1] = {0};
    const Vd01SyncReadPlan plan = makePlan(ids, 1);
    Vd01ReadFn io;
    io.read = [](std::uint64_t offset, std::uint64_t length, std::vector<std::uint8_t>& out) -> std::size_t {
        out = segBytes(offset, length);
        return out.size();
    };
    std::vector<std::pair<Vd01SegKey, std::vector<std::uint8_t>>> result;
    std::string err, code;
    const bool ok = vd01ExecuteSyncRead(plan, io, nullptr, result, err, code) && result.size() == 3;
    report("three_segments_publish_only_when_complete", ok,
           ok ? "" : "单专家三段未齐发布 result.size=" + std::to_string(result.size()));
}

// ---------------------------------------------------------------------------
// ⑤ 校验后合并：verify 回调强制全覆盖
// ---------------------------------------------------------------------------
void test_verify_pass_publishes_all() {
    const std::uint32_t ids[2] = {0, 1};
    const Vd01SyncReadPlan plan = makePlan(ids, 2);
    Vd01ReadFn io;
    io.read = [](std::uint64_t offset, std::uint64_t length, std::vector<std::uint8_t>& out) -> std::size_t {
        out = segBytes(offset, length);
        return out.size();
    };
    // verify 恒真（模拟调用方 SHA-256 全覆盖通过）。
    std::function<bool(const Vd01SegKey&, const std::vector<std::uint8_t>&)> verify =
        [](const Vd01SegKey&, const std::vector<std::uint8_t>&) { return true; };
    std::vector<std::pair<Vd01SegKey, std::vector<std::uint8_t>>> result;
    std::string err, code;
    const bool ok = vd01ExecuteSyncRead(plan, io, verify, result, err, code) && result.size() == 2 * 3;
    report("verify_pass_publishes_all", ok, ok ? "" : "verify 通过未全发布 code=" + code);
}

void test_verify_fail_rejected() {
    const std::uint32_t ids[2] = {0, 1};
    const Vd01SyncReadPlan plan = makePlan(ids, 2);
    Vd01ReadFn io;
    io.read = [](std::uint64_t offset, std::uint64_t length, std::vector<std::uint8_t>& out) -> std::size_t {
        out = segBytes(offset, length);
        return out.size();
    };
    // verify 恒假（模拟 checksum 不符）。
    std::function<bool(const Vd01SegKey&, const std::vector<std::uint8_t>&)> verify =
        [](const Vd01SegKey&, const std::vector<std::uint8_t>&) { return false; };
    std::vector<std::pair<Vd01SegKey, std::vector<std::uint8_t>>> result;
    std::string err, code;
    const bool rejected = !vd01ExecuteSyncRead(plan, io, verify, result, err, code);
    const bool ok = rejected && code == "EIA_CHECKSUM_MISMATCH";
    report("verify_fail_rejected", ok, ok ? "" : "校验失败未拒或 code=" + code);
}

// ---------------------------------------------------------------------------
// ⑥ 首差定位：失败信息带 layer/专家号/段名
// ---------------------------------------------------------------------------
void test_first_diff_localization_in_message() {
    // 越界专家号 → 拒绝信息应含 layer、专家号、段名。
    const std::uint32_t ids[1] = {N_EXPERT};
    Vd01SyncReadPlan plan;
    std::string err, code;
    vd01PlanLayerSyncRead(7, ids, 1, DATA_BASE_BY_SEG, TENSOR_OFFSET_BY_SEG, N_EMBD, N_FF_EXP, N_EXPERT, TOP_K,
                          kBigLimit, plan, err, code);
    const bool ok = code == "EIA_BAD_TENSOR" && err.find("layer 7") != std::string::npos &&
                    err.find("seg gate") != std::string::npos &&
                    err.find(std::to_string(N_EXPERT)) != std::string::npos;
    report("first_diff_localization_in_message", ok, ok ? "" : "首差定位信息缺失 code=" + code + " err=" + err);
}

}  // namespace

int main() {
    test_segment_address_bitwise();
    test_offset_formula_data_base_plus_e_times_seg_bytes();
    test_last_segment_in_range();
    test_expert_out_of_range_rejected();
    test_bad_expert_indices_all_rejected();
    test_empty_ids_rejected();
    test_workset_may_exceed_top_k();
    test_real_form_distinct4_top_k3_must_pass();
    test_budget_cap_rejected();
    test_budget_none_rejected();
    test_reordered_experts_preserved();
    test_duplicate_experts_read_once();
    test_three_segments_per_expert_and_bytes();
    test_read_only_no_write();
    test_read_offsets_use_approved_addressing();
    test_short_read_rejected();
    test_three_segments_publish_only_when_complete();
    test_verify_pass_publishes_all();
    test_verify_fail_rejected();
    test_first_diff_localization_in_message();

    std::printf("[qwen4exp_vd01_selftest] 总计：通过 %d / 失败 %d\n", g_ran - g_failures, g_failures);
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
