// tests/compiler/f02_planner_test.cpp —— F02 Planner 自测（卡 F02.planner.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §3（Planner）/ §2（IR）/ §11.2。
//
// 用例清单：
//   1. qwen3_28l_liveness_and_slots   小模型 28 层图（479 op）的生存期与槽位统计：
//                                     与测试内独立参考（直接扫 op 求 writer/最后读者）
//                                     逐张量比对；抽样核对关键张量的 [birth,death]；
//                                     prefill 与 decode 两份图布局相同
//   2. alignment_boundaries           align_up 边界（0/1/4095/4096/4097 字节）与
//                                     4096 对齐偏移/槽位大小；自定义 alignment=64
//   3. reuse_smaller_than_no_reuse    复用版 vs 禁止复用版：槽位数与总字节显著更小
//   4. reuse_matches_no_reuse_numerics 小型解释执行（Residual a+b，按 Plan 的槽位
//                                     偏移读写）：复用版与禁止复用版每个张量逐位相同
//   5. overlapping_write_rejected     重叠写测试失败：两 op 写同一 Scratch 张量 →
//                                     OVERLAPPING_WRITE；生存期重叠的两写者被塞进
//                                     同一槽位 → validate_plan 报 OVERLAPPING_WRITE
//                                     （带张量名与 op 定位）
//   6. deterministic                  同一输入两次规划结果逐字段相同（复用/禁止复用）
//   7. empty_and_single_op            空图与单 op 图
//   8. interleaved_lifetimes          多 Scratch 生命周期交错：首次适配着色结果与
//                                     含端点不重叠规则（death == birth 不可共用）
//   9. slot_invariant_one_writer_per_position
//                                     不变量：同一槽位任意 op 位置最多一个 Writer
//  10. state_not_reused               KV State 不复用：28 份各自独立偏移，不计入 Scratch
//  11. invalid_inputs                 非法输入：空指针/非法对齐/无产出 Scratch/形状或
//                                     dtype 非法/State 双写/同 op 重复输出
//  12. multi_member_slot_reuse        同一槽位 4 个互不重叠成员共槽：复用版 vs
//                                     禁止复用版输出逐位相同、同槽同位置 ≤1 Writer
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "exit_codes.h"
#include "ir.hpp"

namespace {

using compiler::ir::Dtype;
using compiler::ir::Ir;
using compiler::ir::Op;
using compiler::ir::OpKind;
using compiler::ir::Phase;
using compiler::ir::Role;
using compiler::ir::Shape;
using compiler::ir::Spec;
using compiler::ir::TensorDecl;
using compiler::ir::TensorRef;
using compiler::planner::Code;
using compiler::planner::Options;
using compiler::planner::Plan;
using compiler::planner::ScratchAlloc;
using compiler::planner::Slot;
using compiler::planner::StateAlloc;
using PStatus = compiler::planner::Status;
using IrStatus = compiler::ir::Status;

// 小模型实测超参（设计稿 §14 的 KV 实测值）。
constexpr int kLayers = 28;
constexpr int kN_embd = 896;
constexpr int kN_ff = 2560;
constexpr int kHeads = 14;
constexpr int kHeadsKv = 2;
constexpr int kHeadDim = 64;
constexpr int kContext = 40960;
constexpr int kN_vocab = 65536;
constexpr double kRmsEps = 9.999999974752427e-07;
constexpr double kRopeFreqBase = 1e6;
constexpr int kExpectedOps = kLayers * 17 + 3;  // 479

// 28 层图槽位统计（首次适配区间图着色，实测冻结；见 §3.3）：
//   复用版：5 个槽位，总字节 294912（slot0 262144=global.logits/global.embed，
//           slot1/slot3 12288=gate/up 10240 对齐后，slot2/slot4 4096）
//   禁止复用版：479 个槽位，总字节 2908160（复用版约为其 10.1%）
constexpr int kQwen3SlotCount = 5;
constexpr std::uint64_t kQwen3ScratchBytes = 294912;
constexpr std::uint64_t kQwen3NoReuseBytes = 2908160;
// KV：每层 [2, 2, 40960, 64] F32 = 41943040 B，28 层各自独立不复用。
constexpr std::uint64_t kKvBytes = 41943040;
constexpr std::uint64_t kQwen3StateBytes = kKvBytes * kLayers;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure) {
    ++g_ran;
    if (passed) {
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// 造图工具
// ---------------------------------------------------------------------------

Spec make_small_spec() {
    Spec spec;
    spec.spec_version = 1;
    spec.model_label = "MNN-Pocket-0.3B-Instruct-Q4_1";
    spec.architecture = "qwen3";
    spec.kv.block_count = kLayers;
    spec.kv.embedding_length = kN_embd;
    spec.kv.feed_forward_length = kN_ff;
    spec.kv.head_count = kHeads;
    spec.kv.head_count_kv = kHeadsKv;
    spec.kv.head_dim = kHeadDim;
    spec.kv.value_length = kHeadDim;
    spec.kv.context_length = kContext;
    spec.kv.rms_eps = kRmsEps;
    spec.kv.rope_freq_base = kRopeFreqBase;
    spec.kv.rope_sections.clear();
    spec.tokenizer.eos_id = 65512;
    spec.tokenizer.add_bos = false;
    spec.tokenizer.add_eos = false;

    auto add = [&spec](const std::string& name, Shape dims, const std::string& type) {
        compiler::ir::TensorSpec t;
        t.name = name;
        t.dims = std::move(dims);
        t.type = type;
        t.shard = "model.gguf";
        spec.tensors.push_back(std::move(t));
    };
    add("token_embd.weight", Shape{kN_embd, kN_vocab}, "Q4_1");
    add("output_norm.weight", Shape{kN_embd}, "F32");
    for (int il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add(p + "attn_norm.weight", Shape{kN_embd}, "F32");
        add(p + "attn_q.weight", Shape{kN_embd, kHeads * kHeadDim}, "Q4_1");
        add(p + "attn_q_norm.weight", Shape{kHeadDim}, "F32");
        add(p + "attn_k.weight", Shape{kN_embd, kHeadsKv * kHeadDim}, "Q4_1");
        add(p + "attn_k_norm.weight", Shape{kHeadDim}, "F32");
        add(p + "attn_v.weight", Shape{kN_embd, kHeadsKv * kHeadDim}, "Q4_1");
        add(p + "attn_output.weight", Shape{kHeads * kHeadDim, kN_embd}, "Q4_1");
        add(p + "ffn_norm.weight", Shape{kN_embd}, "F32");
        add(p + "ffn_gate.weight", Shape{kN_embd, kN_ff}, "Q4_1");
        add(p + "ffn_up.weight", Shape{kN_embd, kN_ff}, "Q4_1");
        add(p + "ffn_down.weight", Shape{kN_ff, kN_embd}, "Q4_1");
    }
    spec.tensor_count = static_cast<int>(spec.tensors.size());
    return spec;
}

TensorRef make_ref(const std::string& name, Role role, Dtype dtype, std::int64_t width) {
    TensorRef r;
    r.name = name;
    r.role = role;
    r.dtype = dtype;
    r.shape = Shape{width};
    return r;
}

void declare_external(Ir* ir, const std::string& name, Dtype dtype, std::int64_t width) {
    TensorDecl d;
    d.name = name;
    d.role = Role::Input;
    d.dtype = dtype;
    d.shape = Shape{width};
    ir->tensors[name] = d;
}

// Residual op：两个输入相加 → 一个输出；输入/输出都用 Scratch 引用（外部输入
// 在全局张量表里以 Role=Input 声明）。
Op make_residual(const std::string& id, const std::string& a, const std::string& b,
                 const std::string& out, Dtype dtype, std::int64_t width,
                 Role role_a = Role::Scratch, Role role_b = Role::Scratch) {
    Op op;
    op.id = id;
    op.kind = OpKind::Residual;
    op.inputs = {make_ref(a, role_a, dtype, width), make_ref(b, role_b, dtype, width)};
    op.outputs = {make_ref(out, Role::Scratch, dtype, width)};
    return op;
}

bool plans_equal(const Plan& a, const Plan& b) {
    if (a.alignment != b.alignment || a.reuse != b.reuse || a.scratch_bytes != b.scratch_bytes ||
        a.state_bytes != b.state_bytes || a.slot_count != b.slot_count) {
        return false;
    }
    if (a.slots.size() != b.slots.size() || a.scratch.size() != b.scratch.size() ||
        a.states.size() != b.states.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.slots.size(); ++i) {
        if (a.slots[i].index != b.slots[i].index || a.slots[i].offset != b.slots[i].offset ||
            a.slots[i].bytes != b.slots[i].bytes || a.slots[i].tensors != b.slots[i].tensors) {
            return false;
        }
    }
    for (std::size_t i = 0; i < a.scratch.size(); ++i) {
        const ScratchAlloc& x = a.scratch[i];
        const ScratchAlloc& y = b.scratch[i];
        if (x.tensor != y.tensor || x.writer_op != y.writer_op ||
            x.writer_index != y.writer_index || x.birth_op != y.birth_op ||
            x.death_op != y.death_op || x.bytes != y.bytes || x.slot_bytes != y.slot_bytes ||
            x.offset != y.offset || x.slot != y.slot) {
            return false;
        }
    }
    for (std::size_t i = 0; i < a.states.size(); ++i) {
        const StateAlloc& x = a.states[i];
        const StateAlloc& y = b.states[i];
        if (x.tensor != y.tensor || x.writer_op != y.writer_op || x.dtype != y.dtype ||
            x.shape != y.shape || x.bytes != y.bytes || x.slot_bytes != y.slot_bytes ||
            x.offset != y.offset) {
            return false;
        }
    }
    return true;
}

// 比较两份 Plan 的布局字段（忽略 writer_op 字符串：prefill 与 decode 的投影
// op id 后缀分别是 .gemm / .gemv，布局应完全相同）。
bool layouts_equal(const Plan& a, const Plan& b) {
    if (a.alignment != b.alignment || a.reuse != b.reuse || a.scratch_bytes != b.scratch_bytes ||
        a.state_bytes != b.state_bytes || a.slot_count != b.slot_count) {
        return false;
    }
    if (a.slots.size() != b.slots.size() || a.scratch.size() != b.scratch.size() ||
        a.states.size() != b.states.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.slots.size(); ++i) {
        if (a.slots[i].index != b.slots[i].index || a.slots[i].offset != b.slots[i].offset ||
            a.slots[i].bytes != b.slots[i].bytes || a.slots[i].tensors != b.slots[i].tensors) {
            return false;
        }
    }
    for (std::size_t i = 0; i < a.scratch.size(); ++i) {
        const ScratchAlloc& x = a.scratch[i];
        const ScratchAlloc& y = b.scratch[i];
        if (x.tensor != y.tensor || x.writer_index != y.writer_index ||
            x.birth_op != y.birth_op || x.death_op != y.death_op || x.bytes != y.bytes ||
            x.slot_bytes != y.slot_bytes || x.offset != y.offset || x.slot != y.slot) {
            return false;
        }
    }
    for (std::size_t i = 0; i < a.states.size(); ++i) {
        const StateAlloc& x = a.states[i];
        const StateAlloc& y = b.states[i];
        if (x.tensor != y.tensor || x.writer_index != y.writer_index || x.dtype != y.dtype ||
            x.shape != y.shape || x.bytes != y.bytes || x.slot_bytes != y.slot_bytes ||
            x.offset != y.offset) {
            return false;
        }
    }
    return true;
}

const ScratchAlloc* find_alloc(const Plan& plan, const std::string& tensor) {
    for (const ScratchAlloc& a : plan.scratch) {
        if (a.tensor == tensor) return &a;
    }
    return nullptr;
}

int op_index(const Ir& ir, const std::string& id) {
    for (std::size_t i = 0; i < ir.ops.size(); ++i) {
        if (ir.ops[i].id == id) return static_cast<int>(i);
    }
    return -1;
}

// 测试内独立参考：直接扫 op 求每个 Scratch 张量的 writer 与最后读者。
struct RefLive {
    int birth = -1;
    int death = -1;
    std::string writer;
};

std::map<std::string, RefLive> reference_liveness(const Ir& ir) {
    std::map<std::string, RefLive> ref;
    for (std::size_t i = 0; i < ir.ops.size(); ++i) {
        for (const TensorRef& out : ir.ops[i].outputs) {
            if (out.role != Role::Scratch) continue;
            RefLive lv;
            lv.birth = static_cast<int>(i);
            lv.death = static_cast<int>(i);
            lv.writer = ir.ops[i].id;
            ref[out.name] = lv;
        }
    }
    for (std::size_t i = 0; i < ir.ops.size(); ++i) {
        for (const TensorRef& in : ir.ops[i].inputs) {
            auto it = ref.find(in.name);
            if (it == ref.end()) continue;
            it->second.death = std::max(it->second.death, static_cast<int>(i));
        }
    }
    return ref;
}

// ---------------------------------------------------------------------------
// 1. qwen3_28l_liveness_and_slots
// ---------------------------------------------------------------------------

void test_qwen3_28l_liveness_and_slots() {
    const Spec spec = make_small_spec();
    Ir prefill;
    IrStatus st = compiler::ir::build_ir(spec, Phase::Prefill, &prefill);
    if (!st.ok()) {
        report("qwen3_28l_liveness_and_slots", false, "build_ir(prefill) 失败：" + st.message);
        return;
    }
    Ir decode;
    st = compiler::ir::build_ir(spec, Phase::Decode, &decode);
    if (!st.ok()) {
        report("qwen3_28l_liveness_and_slots", false, "build_ir(decode) 失败：" + st.message);
        return;
    }

    Plan plan;
    PStatus ps = compiler::planner::plan(prefill, &plan);
    if (!ps.ok()) {
        report("qwen3_28l_liveness_and_slots", false,
               std::string("plan 失败：") + compiler::planner::to_string(ps.code) + " " +
                   ps.message);
        return;
    }

    std::string failure;
    const int n_ops = static_cast<int>(prefill.ops.size());
    if (n_ops != kExpectedOps) {
        failure = "op 数应为 479，实为 " + std::to_string(n_ops);
    } else if (plan.scratch.size() != static_cast<std::size_t>(kExpectedOps)) {
        failure = "每个 op 一个 Scratch 输出，应 479 条，实为 " +
                  std::to_string(plan.scratch.size());
    } else if (plan.slot_count != kQwen3SlotCount) {
        failure = "复用版槽位数应为 " + std::to_string(kQwen3SlotCount) + "，实为 " +
                  std::to_string(plan.slot_count);
    } else if (plan.scratch_bytes != kQwen3ScratchBytes) {
        failure = "复用版 Scratch 总字节应为 " + std::to_string(kQwen3ScratchBytes) + "，实为 " +
                  std::to_string(plan.scratch_bytes);
    } else if (plan.states.size() != static_cast<std::size_t>(kLayers)) {
        failure = "State 数应为 28，实为 " + std::to_string(plan.states.size());
    } else if (plan.state_bytes != kQwen3StateBytes) {
        failure = "State 总字节应为 " + std::to_string(kQwen3StateBytes) + "，实为 " +
                  std::to_string(plan.state_bytes);
    } else {
        // 与独立参考逐张量比对生存期。
        const std::map<std::string, RefLive> ref = reference_liveness(prefill);
        if (ref.size() != plan.scratch.size()) {
            failure = "参考的 Scratch 张量数与 Plan 不一致";
        }
        for (const ScratchAlloc& a : plan.scratch) {
            if (!failure.empty()) break;
            auto it = ref.find(a.tensor);
            if (it == ref.end()) {
                failure = "Plan 里的张量不在参考里：" + a.tensor;
            } else if (a.birth_op != it->second.birth || a.death_op != it->second.death ||
                       a.writer_op != it->second.writer || a.writer_index != it->second.birth) {
                failure = "张量 " + a.tensor + " 的生存期与独立参考不一致";
            }
        }
    }

    if (failure.empty()) {
        // 抽样核对关键张量的 [birth, death] 与字节数。
        const ScratchAlloc* embed = find_alloc(plan, "global.embed");
        const int attn_res = op_index(prefill, "op.0.residual.attn");
        const ScratchAlloc* logits = find_alloc(plan, "global.logits");
        const ScratchAlloc* norm = find_alloc(plan, "layer.0.norm");
        const ScratchAlloc* gate = find_alloc(plan, "layer.0.gate");
        const ScratchAlloc* final_norm = find_alloc(plan, "global.final_norm");
        if (embed == nullptr || logits == nullptr || norm == nullptr || gate == nullptr ||
            final_norm == nullptr) {
            failure = "缺少预期的 Scratch 张量";
        } else if (embed->birth_op != 0 || embed->death_op != attn_res) {
            failure = "global.embed 生存期应为 [0," + std::to_string(attn_res) + "]，实为 [" +
                      std::to_string(embed->birth_op) + "," + std::to_string(embed->death_op) +
                      "]";
        } else if (logits->birth_op != n_ops - 1 || logits->death_op != n_ops - 1) {
            failure = "global.logits 生存期应为 [478,478]";
        } else if (norm->bytes != 896u * 4u || norm->slot_bytes != 4096u) {
            failure = "layer.0.norm 应为 3584 B / 槽位 4096 B";
        } else if (gate->bytes != 2560u * 4u || gate->slot_bytes != 12288u) {
            failure = "layer.0.gate 应为 10240 B / 槽位 12288 B";
        } else if (logits->bytes != 65536u * 4u || logits->slot_bytes != 262144u) {
            failure = "global.logits 应为 262144 B";
        } else if (final_norm->birth_op != op_index(prefill, "op.global.final_norm") ||
                   final_norm->death_op != op_index(prefill, "op.global.output_head.gemm")) {
            failure = "global.final_norm 生存期应止于 op.global.output_head.gemm";
        }
    }

    if (failure.empty()) {
        // prefill 与 decode 的张量名/形状/生存期一致 → 布局完全相同。
        Plan decode_plan;
        ps = compiler::planner::plan(decode, &decode_plan);
        if (!ps.ok()) {
            failure = "decode plan 失败：" + ps.message;
        } else if (!layouts_equal(plan, decode_plan)) {
            failure = "prefill 与 decode 的布局不一致（两者张量名与形状相同）";
        }
    }
    report("qwen3_28l_liveness_and_slots", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 2. alignment_boundaries
// ---------------------------------------------------------------------------

void test_alignment_boundaries() {
    using compiler::planner::align_up;
    std::string failure;
    struct Case {
        std::uint64_t value;
        std::uint64_t alignment;
        std::uint64_t expect;
    };
    const Case cases[] = {
        {0, 4096, 0},     {1, 4096, 4096},    {4095, 4096, 4096}, {4096, 4096, 4096},
        {4097, 4096, 8192}, {1, 64, 64},      {64, 64, 64},       {65, 64, 128},
        {0, 64, 0},
    };
    for (const Case& c : cases) {
        const std::uint64_t got = align_up(c.value, c.alignment);
        if (got != c.expect) {
            failure = "align_up(" + std::to_string(c.value) + "," + std::to_string(c.alignment) +
                      ") 应为 " + std::to_string(c.expect) + "，实为 " + std::to_string(got);
            break;
        }
    }

    // 四个张量：1 B（U8）、4 B（F32）、4096 B（F32）、4097 B（U8）。
    Ir ir;
    declare_external(&ir, "x0", Dtype::U8, 1);
    declare_external(&ir, "y0", Dtype::U8, 1);
    declare_external(&ir, "x1", Dtype::F32, 1);
    declare_external(&ir, "y1", Dtype::F32, 1);
    declare_external(&ir, "x2", Dtype::F32, 1024);
    declare_external(&ir, "y2", Dtype::F32, 1024);
    declare_external(&ir, "x3", Dtype::U8, 4097);
    declare_external(&ir, "y3", Dtype::U8, 4097);
    ir.ops.push_back(make_residual("op.t0", "x0", "y0", "t0", Dtype::U8, 1, Role::Input, Role::Input));
    ir.ops.push_back(make_residual("op.t1", "x1", "y1", "t1", Dtype::F32, 1, Role::Input, Role::Input));
    ir.ops.push_back(make_residual("op.t2", "x2", "y2", "t2", Dtype::F32, 1024, Role::Input, Role::Input));
    ir.ops.push_back(make_residual("op.t3", "x3", "y3", "t3", Dtype::U8, 4097, Role::Input, Role::Input));

    if (failure.empty()) {
        // 禁止复用版：每个张量独立槽位，偏移按 4096 对齐累加。
        Plan no_reuse;
        const PStatus st = compiler::planner::plan(ir, &no_reuse, Options{false, 4096});
        if (!st.ok()) {
            failure = "plan(no_reuse) 失败：" + st.message;
        } else if (no_reuse.slot_count != 4) {
            failure = "禁止复用版槽位数应为 4，实为 " + std::to_string(no_reuse.slot_count);
        } else {
            const std::uint64_t expect_off[4] = {0, 4096, 8192, 12288};
            const std::uint64_t expect_slot[4] = {4096, 4096, 4096, 8192};
            const std::uint64_t expect_bytes[4] = {1, 4, 4096, 4097};
            for (int i = 0; i < 4 && failure.empty(); ++i) {
                const ScratchAlloc* a = find_alloc(no_reuse, "t" + std::to_string(i));
                if (a == nullptr) {
                    failure = "缺少 t" + std::to_string(i);
                } else if (a->bytes != expect_bytes[i] || a->slot_bytes != expect_slot[i] ||
                           a->offset != expect_off[i] || a->slot != i) {
                    failure = "t" + std::to_string(i) + " 的字节/槽位/偏移不符合 4096 对齐";
                }
            }
            if (failure.empty() && no_reuse.scratch_bytes != 20480) {
                failure = "禁止复用版总字节应为 20480，实为 " +
                          std::to_string(no_reuse.scratch_bytes);
            }
        }
    }

    if (failure.empty()) {
        // 复用版：四个张量生存期两两不重叠（各占一个 op），全部共用槽位 0，
        // 槽位容量 = max(4096, 4096, 4096, 8192) = 8192。
        Plan reuse;
        const PStatus st = compiler::planner::plan(ir, &reuse, Options{true, 4096});
        if (!st.ok()) {
            failure = "plan(reuse) 失败：" + st.message;
        } else if (reuse.slot_count != 1 || reuse.scratch_bytes != 8192) {
            failure = "复用版应为 1 个槽位 / 8192 B，实为 " +
                      std::to_string(reuse.slot_count) + " / " +
                      std::to_string(reuse.scratch_bytes);
        }
    }

    if (failure.empty()) {
        // 自定义对齐 64：禁止复用版偏移 0/64/128/4224，总 8384。
        Plan small_align;
        const PStatus st = compiler::planner::plan(ir, &small_align, Options{false, 64});
        if (!st.ok()) {
            failure = "plan(alignment=64) 失败：" + st.message;
        } else {
            const std::uint64_t expect_off[4] = {0, 64, 128, 4224};
            const std::uint64_t expect_slot[4] = {64, 64, 4096, 4160};
            for (int i = 0; i < 4 && failure.empty(); ++i) {
                const ScratchAlloc* a = find_alloc(small_align, "t" + std::to_string(i));
                if (a == nullptr || a->offset != expect_off[i] ||
                    a->slot_bytes != expect_slot[i]) {
                    failure = "alignment=64 时 t" + std::to_string(i) + " 的偏移/槽位大小不符";
                }
            }
            if (failure.empty() && small_align.scratch_bytes != 8384) {
                failure = "alignment=64 总字节应为 8384，实为 " +
                          std::to_string(small_align.scratch_bytes);
            }
        }
    }
    report("alignment_boundaries", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 3. reuse_smaller_than_no_reuse
// ---------------------------------------------------------------------------

void test_reuse_smaller_than_no_reuse() {
    const Spec spec = make_small_spec();
    Ir ir;
    IrStatus st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
    if (!st.ok()) {
        report("reuse_smaller_than_no_reuse", false, "build_ir 失败：" + st.message);
        return;
    }
    Plan reuse;
    PStatus ps = compiler::planner::plan(ir, &reuse, Options{true, 4096});
    if (!ps.ok()) {
        report("reuse_smaller_than_no_reuse", false, "plan(reuse) 失败：" + ps.message);
        return;
    }
    Plan no_reuse;
    ps = compiler::planner::plan(ir, &no_reuse, Options{false, 4096});
    if (!ps.ok()) {
        report("reuse_smaller_than_no_reuse", false, "plan(no_reuse) 失败：" + ps.message);
        return;
    }

    std::string failure;
    if (no_reuse.slot_count != kExpectedOps) {
        failure = "禁止复用版槽位数应等于 Scratch 数 479，实为 " +
                  std::to_string(no_reuse.slot_count);
    } else if (reuse.slot_count >= no_reuse.slot_count) {
        failure = "复用版槽位数应小于禁止复用版";
    } else if (no_reuse.scratch_bytes != kQwen3NoReuseBytes) {
        failure = "禁止复用版总字节应为 " + std::to_string(kQwen3NoReuseBytes) + "，实为 " +
                  std::to_string(no_reuse.scratch_bytes);
    } else if (reuse.scratch_bytes * 4 >= no_reuse.scratch_bytes) {
        failure = "复用版总字节应显著小于禁止复用版（至少 1/4）";
    }
    if (failure.empty()) {
        // 禁止复用版：每个槽位恰好一个成员，总字节 = 所有 slot_bytes 之和。
        std::uint64_t sum = 0;
        for (const ScratchAlloc& a : no_reuse.scratch) sum += a.slot_bytes;
        if (sum != no_reuse.scratch_bytes) {
            failure = "禁止复用版总字节应等于各张量对齐大小之和";
        }
        for (const Slot& s : no_reuse.slots) {
            if (s.tensors.size() != 1) {
                failure = "禁止复用版的槽位应只含一个张量";
                break;
            }
        }
    }
    report("reuse_smaller_than_no_reuse", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 4. reuse_matches_no_reuse_numerics
// ---------------------------------------------------------------------------

// 小型解释执行：只支持 Residual（out = a + b，F32），按 Plan 的槽位偏移读写
// Scratch 区（不按张量名直接取，所以槽位复用出错会读出被覆盖的值）。
std::map<std::string, std::vector<float>> run_residual_graph(
    const Ir& ir, const Plan& plan, const std::map<std::string, std::vector<float>>& inputs) {
    std::vector<std::uint8_t> arena(static_cast<std::size_t>(plan.scratch_bytes), 0);
    std::map<std::string, const ScratchAlloc*> alloc;
    for (const ScratchAlloc& a : plan.scratch) alloc[a.tensor] = &a;
    std::map<std::string, std::vector<float>> snapshot;

    auto read = [&](const TensorRef& ref) -> std::vector<float> {
        const std::size_t n = static_cast<std::size_t>(ref.shape[0]);
        std::vector<float> v(n, 0.0f);
        if (ref.role == Role::Input) {
            auto it = inputs.find(ref.name);
            if (it != inputs.end() && it->second.size() == n) return it->second;
            return v;
        }
        const ScratchAlloc* a = alloc.at(ref.name);
        std::memcpy(v.data(), arena.data() + a->offset, n * sizeof(float));
        return v;
    };
    auto write = [&](const TensorRef& ref, const std::vector<float>& v) {
        const ScratchAlloc* a = alloc.at(ref.name);
        std::memcpy(arena.data() + a->offset, v.data(), v.size() * sizeof(float));
    };

    for (const Op& op : ir.ops) {
        std::vector<float> a = read(op.inputs[0]);
        std::vector<float> b = read(op.inputs[1]);
        std::vector<float> out(a.size());
        for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
        write(op.outputs[0], out);
        snapshot[op.outputs[0].name] = out;
    }
    return snapshot;
}

bool snapshots_equal(const std::map<std::string, std::vector<float>>& a,
                     const std::map<std::string, std::vector<float>>& b) {
    if (a.size() != b.size()) return false;
    auto ia = a.begin();
    auto ib = b.begin();
    for (; ia != a.end(); ++ia, ++ib) {
        if (ia->first != ib->first) return false;
        if (ia->second.size() != ib->second.size()) return false;
        if (ia->second.empty()) continue;
        if (std::memcmp(ia->second.data(), ib->second.data(),
                        ia->second.size() * sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

void test_reuse_matches_no_reuse_numerics() {
    // 图（6 个 Residual op，生存期交错，既有可复用也有不可复用的对）：
    //   op.r0: x + y → t0   [0,5]
    //   op.r1: t0 + y → t1  [1,3]
    //   op.r2: t0 + t1 → t2 [2,4]
    //   op.r3: t1 + x → t3  [3,4]
    //   op.r4: t2 + t3 → t4 [4,5]
    //   op.r5: t0 + t4 → t5 [5,5]
    Ir ir;
    declare_external(&ir, "x", Dtype::F32, 4);
    declare_external(&ir, "y", Dtype::F32, 4);
    ir.ops.push_back(make_residual("op.r0", "x", "y", "t0", Dtype::F32, 4, Role::Input, Role::Input));
    ir.ops.push_back(make_residual("op.r1", "t0", "y", "t1", Dtype::F32, 4, Role::Scratch, Role::Input));
    ir.ops.push_back(make_residual("op.r2", "t0", "t1", "t2", Dtype::F32, 4));
    ir.ops.push_back(make_residual("op.r3", "t1", "x", "t3", Dtype::F32, 4, Role::Scratch, Role::Input));
    ir.ops.push_back(make_residual("op.r4", "t2", "t3", "t4", Dtype::F32, 4));
    ir.ops.push_back(make_residual("op.r5", "t0", "t4", "t5", Dtype::F32, 4));

    Plan reuse;
    PStatus st = compiler::planner::plan(ir, &reuse, Options{true, 4096});
    if (!st.ok()) {
        report("reuse_matches_no_reuse_numerics", false, "plan(reuse) 失败：" + st.message);
        return;
    }
    Plan no_reuse;
    st = compiler::planner::plan(ir, &no_reuse, Options{false, 4096});
    if (!st.ok()) {
        report("reuse_matches_no_reuse_numerics", false, "plan(no_reuse) 失败：" + st.message);
        return;
    }

    std::string failure;
    if (reuse.slot_count != 4 || no_reuse.slot_count != 6) {
        failure = "期望复用版 4 槽 / 禁止复用版 6 槽，实为 " + std::to_string(reuse.slot_count) +
                  " / " + std::to_string(no_reuse.slot_count);
    }
    // 至少一个槽位被两个张量共用（证明复用真的发生了）。
    bool shared = false;
    for (const Slot& s : reuse.slots) {
        if (s.tensors.size() >= 2) shared = true;
    }
    if (failure.empty() && !shared) failure = "复用版没有任何共享槽位";

    if (failure.empty()) {
        const std::map<std::string, std::vector<float>> inputs = {
            {"x", {1.0f, 2.0f, -3.0f, 0.5f}},
            {"y", {0.25f, -1.5f, 4.0f, 2.0f}},
        };
        const auto out_reuse = run_residual_graph(ir, reuse, inputs);
        const auto out_no_reuse = run_residual_graph(ir, no_reuse, inputs);
        if (!snapshots_equal(out_reuse, out_no_reuse)) {
            failure = "复用版与禁止复用版对同一输入的输出张量不逐位相同";
        }
    }
    report("reuse_matches_no_reuse_numerics", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 5. overlapping_write_rejected
// ---------------------------------------------------------------------------

void test_overlapping_write_rejected() {
    std::string failure;

    // (a) 两个 op 写同一个 Scratch 张量 → plan() 直接报 OVERLAPPING_WRITE，
    //     带张量名（object）与后一个写者（op_id）。
    {
        Ir ir;
        declare_external(&ir, "x", Dtype::F32, 4);
        declare_external(&ir, "y", Dtype::F32, 4);
        ir.ops.push_back(make_residual("op.dup.a", "x", "y", "t.dup", Dtype::F32, 4, Role::Input, Role::Input));
        ir.ops.push_back(make_residual("op.dup.b", "x", "y", "t.dup", Dtype::F32, 4, Role::Input, Role::Input));
        Plan plan;
        const PStatus st = compiler::planner::plan(ir, &plan);
        if (st.code != Code::OverlappingWrite) {
            failure = std::string("同张量双写应报 OVERLAPPING_WRITE，实为 ") +
                      compiler::planner::to_string(st.code);
        } else if (st.object != "t.dup" || st.op_id != "op.dup.b") {
            failure = "定位应为 object=t.dup / op_id=op.dup.b，实为 " + st.object + " / " +
                      st.op_id;
        }
    }

    // (b) 两个写者 X、Y 生存期重叠：planner 给它们分配不同槽位；把 Y 的槽位
    //     改到 X 的槽位后 validate_plan 必须报 OVERLAPPING_WRITE。
    if (failure.empty()) {
        Ir ir;
        declare_external(&ir, "x", Dtype::F32, 4);
        declare_external(&ir, "y", Dtype::F32, 4);
        declare_external(&ir, "z", Dtype::F32, 4);
        // op.w0: x+y → X [0,2]；op.w1: X+z → Y [1,3]；op.w2: X+z → W [2,2]；
        // op.w3: Y+W → Z [3,3]。X 与 Y 在 [1,2] 重叠。
        ir.ops.push_back(make_residual("op.w0", "x", "y", "t.x", Dtype::F32, 4, Role::Input, Role::Input));
        ir.ops.push_back(make_residual("op.w1", "t.x", "z", "t.y", Dtype::F32, 4, Role::Scratch, Role::Input));
        ir.ops.push_back(make_residual("op.w2", "t.x", "z", "t.w", Dtype::F32, 4, Role::Scratch, Role::Input));
        ir.ops.push_back(make_residual("op.w3", "t.y", "t.w", "t.z", Dtype::F32, 4));
        Plan plan;
        PStatus st = compiler::planner::plan(ir, &plan);
        if (!st.ok()) {
            failure = "合法图 plan 失败：" + st.message;
        } else {
            const ScratchAlloc* xa = find_alloc(plan, "t.x");
            const ScratchAlloc* ya = find_alloc(plan, "t.y");
            if (xa == nullptr || ya == nullptr) {
                failure = "缺少 t.x 或 t.y";
            } else if (xa->slot == ya->slot) {
                failure = "生存期重叠的 t.x 与 t.y 被分到同一槽位";
            } else {
                Plan tampered = plan;
                for (ScratchAlloc& a : tampered.scratch) {
                    if (a.tensor == "t.y") {
                        a.slot = xa->slot;
                        a.offset = xa->offset;
                    }
                }
                st = compiler::planner::validate_plan(ir, tampered);
                if (st.code != Code::OverlappingWrite) {
                    failure = std::string("重叠写校验应报 OVERLAPPING_WRITE，实为 ") +
                              compiler::planner::to_string(st.code);
                } else if (st.object != "t.y" || st.op_id != "op.w1") {
                    failure = "定位应为 object=t.y / op_id=op.w1，实为 " + st.object + " / " +
                              st.op_id;
                }
            }
        }
    }
    report("overlapping_write_rejected", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 6. deterministic
// ---------------------------------------------------------------------------

void test_deterministic() {
    const Spec spec = make_small_spec();
    Ir ir;
    IrStatus st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
    if (!st.ok()) {
        report("deterministic", false, "build_ir 失败：" + st.message);
        return;
    }
    std::string failure;
    for (int mode = 0; mode < 2 && failure.empty(); ++mode) {
        const Options opt{mode == 0, 4096};
        Plan a;
        Plan b;
        PStatus ps = compiler::planner::plan(ir, &a, opt);
        if (!ps.ok()) {
            failure = "第一次 plan 失败：" + ps.message;
            break;
        }
        ps = compiler::planner::plan(ir, &b, opt);
        if (!ps.ok()) {
            failure = "第二次 plan 失败：" + ps.message;
            break;
        }
        if (!plans_equal(a, b)) {
            failure = mode == 0 ? "复用版两次规划结果不一致" : "禁止复用版两次规划结果不一致";
        }
    }
    report("deterministic", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 7. empty_and_single_op
// ---------------------------------------------------------------------------

void test_empty_and_single_op() {
    std::string failure;
    {
        Ir ir;
        Plan plan;
        const PStatus st = compiler::planner::plan(ir, &plan);
        if (!st.ok()) {
            failure = "空图 plan 失败：" + st.message;
        } else if (plan.scratch_bytes != 0 || plan.state_bytes != 0 || plan.slot_count != 0 ||
                   !plan.scratch.empty() || !plan.slots.empty() || !plan.states.empty()) {
            failure = "空图应产出空布局";
        }
    }
    if (failure.empty()) {
        Ir ir;
        declare_external(&ir, "x", Dtype::F32, 3);
        declare_external(&ir, "y", Dtype::F32, 3);
        ir.ops.push_back(make_residual("op.only", "x", "y", "t.only", Dtype::F32, 3, Role::Input, Role::Input));
        Plan plan;
        const PStatus st = compiler::planner::plan(ir, &plan);
        const ScratchAlloc* a = find_alloc(plan, "t.only");
        if (!st.ok()) {
            failure = "单 op plan 失败：" + st.message;
        } else if (plan.scratch.size() != 1 || plan.slot_count != 1 || a == nullptr) {
            failure = "单 op 图应有 1 个 Scratch / 1 个槽位";
        } else if (a->birth_op != 0 || a->death_op != 0 || a->bytes != 12u ||
                   a->slot_bytes != 4096u || a->offset != 0 || plan.scratch_bytes != 4096u) {
            failure = "单 op 张量的生存期/字节/对齐不符（应 [0,0]、12 B、4096 B）";
        }
    }
    report("empty_and_single_op", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 8. interleaved_lifetimes
// ---------------------------------------------------------------------------

void test_interleaved_lifetimes() {
    // A[0,2] B[1,3] C[2,4] D[3,4] E[4,4]（全部 4×F32 = 16 B，槽位 4096 B）。
    // 首次适配：A→slot0；B→slot1；C→slot2（A 在 op2 仍存活，含端点不可共用）；
    //           D→slot0（A 的 death 2 < 3）；E→slot1（B 的 death 3 < 4）。
    Ir ir;
    declare_external(&ir, "x", Dtype::F32, 4);
    declare_external(&ir, "y", Dtype::F32, 4);
    declare_external(&ir, "z", Dtype::F32, 4);
    ir.ops.push_back(make_residual("op.a", "x", "y", "A", Dtype::F32, 4, Role::Input, Role::Input));
    ir.ops.push_back(make_residual("op.b", "x", "z", "B", Dtype::F32, 4, Role::Input, Role::Input));
    ir.ops.push_back(make_residual("op.c", "A", "y", "C", Dtype::F32, 4, Role::Scratch, Role::Input));
    ir.ops.push_back(make_residual("op.d", "B", "z", "D", Dtype::F32, 4, Role::Scratch, Role::Input));
    ir.ops.push_back(make_residual("op.e", "C", "D", "E", Dtype::F32, 4));

    Plan plan;
    const PStatus st = compiler::planner::plan(ir, &plan);
    std::string failure;
    if (!st.ok()) {
        failure = "plan 失败：" + st.message;
    } else if (plan.slot_count != 3) {
        failure = "槽位数应为 3，实为 " + std::to_string(plan.slot_count);
    } else if (plan.scratch_bytes != 12288) {
        failure = "总字节应为 12288，实为 " + std::to_string(plan.scratch_bytes);
    } else {
        struct Expect {
            const char* name;
            int birth;
            int death;
            int slot;
            std::uint64_t offset;
        };
        const Expect expects[] = {
            {"A", 0, 2, 0, 0},       {"B", 1, 3, 1, 4096},    {"C", 2, 4, 2, 8192},
            {"D", 3, 4, 0, 0},       {"E", 4, 4, 1, 4096},
        };
        for (const Expect& e : expects) {
            const ScratchAlloc* a = find_alloc(plan, e.name);
            if (a == nullptr) {
                failure = std::string("缺少张量 ") + e.name;
                break;
            }
            if (a->birth_op != e.birth || a->death_op != e.death || a->slot != e.slot ||
                a->offset != e.offset) {
                failure = std::string("张量 ") + e.name + " 的生存期/槽位/偏移不符预期";
                break;
            }
        }
        if (failure.empty()) {
            const std::vector<std::string> expect_slot0 = {"A", "D"};
            const std::vector<std::string> expect_slot1 = {"B", "E"};
            const std::vector<std::string> expect_slot2 = {"C"};
            if (plan.slots[0].tensors != expect_slot0 ||
                plan.slots[1].tensors != expect_slot1 ||
                plan.slots[2].tensors != expect_slot2) {
                failure = "槽位成员表不符预期（slot0={A,D}, slot1={B,E}, slot2={C}）";
            }
        }
    }
    report("interleaved_lifetimes", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 9. slot_invariant_one_writer_per_position
// ---------------------------------------------------------------------------

bool check_invariant(const Ir& ir, const Plan& plan, std::string* failure) {
    const int n = static_cast<int>(ir.ops.size());
    for (const Slot& s : plan.slots) {
        for (int pos = 0; pos < n; ++pos) {
            int writers = 0;
            std::string writer_name;
            for (const ScratchAlloc& a : plan.scratch) {
                if (a.slot != s.index) continue;
                if (a.birth_op <= pos && pos <= a.death_op) {
                    ++writers;
                    writer_name = a.tensor;
                }
            }
            if (writers > 1) {
                *failure = "槽位 " + std::to_string(s.index) + " 在 op " + std::to_string(pos) +
                           " 有 " + std::to_string(writers) + " 个 Writer（含 " + writer_name +
                           "）";
                return false;
            }
        }
    }
    // 每个槽位容量 >= 成员对齐大小；每个张量偏移对齐且在总字节内。
    for (const ScratchAlloc& a : plan.scratch) {
        if (a.slot < 0 || a.slot >= plan.slot_count) {
            *failure = "张量 " + a.tensor + " 槽位越界";
            return false;
        }
        const Slot& s = plan.slots[static_cast<std::size_t>(a.slot)];
        if (a.offset != s.offset || a.slot_bytes > s.bytes) {
            *failure = "张量 " + a.tensor + " 的偏移/槽位容量与槽位表不一致";
            return false;
        }
        if (a.offset % plan.alignment != 0 || a.slot_bytes % plan.alignment != 0) {
            *failure = "张量 " + a.tensor + " 的偏移或槽位大小未对齐";
            return false;
        }
        if (a.offset + a.slot_bytes > plan.scratch_bytes) {
            *failure = "张量 " + a.tensor + " 超出 Scratch 区总字节";
            return false;
        }
    }
    return true;
}

void test_slot_invariant_one_writer_per_position() {
    const Spec spec = make_small_spec();
    Ir ir;
    IrStatus st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
    if (!st.ok()) {
        report("slot_invariant_one_writer_per_position", false, "build_ir 失败：" + st.message);
        return;
    }
    std::string failure;
    for (int mode = 0; mode < 2 && failure.empty(); ++mode) {
        Plan plan;
        PStatus ps = compiler::planner::plan(ir, &plan, Options{mode == 0, 4096});
        if (!ps.ok()) {
            failure = "plan 失败：" + ps.message;
            break;
        }
        if (!check_invariant(ir, plan, &failure)) break;
    }
    if (failure.empty()) {
        // 交错图也检查一遍。
        Ir small;
        declare_external(&small, "x", Dtype::F32, 4);
        declare_external(&small, "y", Dtype::F32, 4);
        declare_external(&small, "z", Dtype::F32, 4);
        small.ops.push_back(make_residual("op.a", "x", "y", "A", Dtype::F32, 4, Role::Input, Role::Input));
        small.ops.push_back(make_residual("op.b", "x", "z", "B", Dtype::F32, 4, Role::Input, Role::Input));
        small.ops.push_back(make_residual("op.c", "A", "y", "C", Dtype::F32, 4, Role::Scratch, Role::Input));
        small.ops.push_back(make_residual("op.d", "B", "z", "D", Dtype::F32, 4, Role::Scratch, Role::Input));
        small.ops.push_back(make_residual("op.e", "C", "D", "E", Dtype::F32, 4));
        Plan plan;
        PStatus ps = compiler::planner::plan(small, &plan);
        if (!ps.ok()) {
            failure = "交错图 plan 失败：" + ps.message;
        } else {
            check_invariant(small, plan, &failure);
        }
    }
    report("slot_invariant_one_writer_per_position", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 10. state_not_reused
// ---------------------------------------------------------------------------

void test_state_not_reused() {
    const Spec spec = make_small_spec();
    Ir ir;
    IrStatus st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
    if (!st.ok()) {
        report("state_not_reused", false, "build_ir 失败：" + st.message);
        return;
    }
    Plan plan;
    const PStatus ps = compiler::planner::plan(ir, &plan);
    std::string failure;
    if (!ps.ok()) {
        failure = "plan 失败：" + ps.message;
    } else if (plan.states.size() != static_cast<std::size_t>(kLayers)) {
        failure = "State 数应为 28，实为 " + std::to_string(plan.states.size());
    } else if (plan.state_bytes != kQwen3StateBytes) {
        failure = "State 总字节应为 " + std::to_string(kQwen3StateBytes) + "，实为 " +
                  std::to_string(plan.state_bytes);
    } else {
        for (int il = 0; il < kLayers; ++il) {
            const std::string name = "kv.layer." + std::to_string(il);
            const StateAlloc* found = nullptr;
            for (const StateAlloc& s : plan.states) {
                if (s.tensor == name) found = &s;
            }
            if (found == nullptr) {
                failure = "缺少 State " + name;
                break;
            }
            const std::uint64_t expect_off = static_cast<std::uint64_t>(il) * kKvBytes;
            if (found->bytes != kKvBytes || found->slot_bytes != kKvBytes ||
                found->offset != expect_off) {
                failure = "State " + name + " 的字节/偏移不符（应各自独立、不复用）";
                break;
            }
            if (found->writer_op != "op." + std::to_string(il) + ".attention") {
                failure = "State " + name + " 的写者应为 op." + std::to_string(il) + ".attention";
                break;
            }
        }
    }
    report("state_not_reused", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 11. invalid_inputs
// ---------------------------------------------------------------------------

void test_invalid_inputs() {
    std::string failure;
    auto expect_code = [&failure](const char* what, const PStatus& st, Code code,
                                  const std::string& object) {
        if (!failure.empty()) return;
        if (st.code != code) {
            failure = std::string(what) + " 应报 " + compiler::planner::to_string(code) +
                      "，实为 " + compiler::planner::to_string(st.code);
        } else if (!object.empty() && st.object != object) {
            failure = std::string(what) + " 的 object 应为 " + object + "，实为 " + st.object;
        }
    };

    // 空输出指针。
    {
        Ir ir;
        const PStatus st = compiler::planner::plan(ir, nullptr);
        expect_code("空输出指针", st, Code::InvalidIr, "plan");
    }
    // 非法对齐：0 与 3（非 2 的幂）。
    if (failure.empty()) {
        Ir ir;
        Plan plan;
        expect_code("alignment=0", compiler::planner::plan(ir, &plan, Options{true, 0}),
                    Code::InvalidIr, "alignment");
        expect_code("alignment=3", compiler::planner::plan(ir, &plan, Options{true, 3}),
                    Code::InvalidIr, "alignment");
    }
    // Scratch 张量没有产出 op（输入里引用了一个没被任何 op 写出的 Scratch）。
    if (failure.empty()) {
        Ir ir;
        declare_external(&ir, "x", Dtype::F32, 4);
        ir.ops.push_back(make_residual("op.bad", "x", "ghost", "t.out", Dtype::F32, 4, Role::Input, Role::Scratch));
        Plan plan;
        expect_code("无产出 Scratch", compiler::planner::plan(ir, &plan),
                    Code::InvalidIr, "ghost");
    }
    // Scratch 形状非法（维度 0）与 dtype 非法（量化类型）。
    if (failure.empty()) {
        Ir ir;
        declare_external(&ir, "x", Dtype::F32, 4);
        declare_external(&ir, "y", Dtype::F32, 4);
        Op op = make_residual("op.badshape", "x", "y", "t.bad", Dtype::F32, 4, Role::Input, Role::Input);
        op.outputs[0].shape = Shape{0};
        ir.ops.push_back(op);
        Plan plan;
        expect_code("形状非法", compiler::planner::plan(ir, &plan), Code::InvalidIr, "t.bad");
    }
    if (failure.empty()) {
        Ir ir;
        declare_external(&ir, "x", Dtype::F32, 4);
        declare_external(&ir, "y", Dtype::F32, 4);
        Op op = make_residual("op.baddtype", "x", "y", "t.badq", Dtype::Q4_1, 4, Role::Input, Role::Input);
        ir.ops.push_back(op);
        Plan plan;
        expect_code("dtype 非法", compiler::planner::plan(ir, &plan), Code::InvalidIr, "t.badq");
    }
    // State 张量被两个 op 写。
    if (failure.empty()) {
        Ir ir;
        declare_external(&ir, "x", Dtype::F32, 4);
        declare_external(&ir, "y", Dtype::F32, 4);
        Op a = make_residual("op.sa", "x", "y", "t.a", Dtype::F32, 4, Role::Input, Role::Input);
        Op b = make_residual("op.sb", "x", "y", "t.b", Dtype::F32, 4, Role::Input, Role::Input);
        TensorRef st_ref = make_ref("kv.layer.0", Role::State, Dtype::F32, 4);
        a.states = {st_ref};
        b.states = {st_ref};
        ir.ops.push_back(a);
        ir.ops.push_back(b);
        Plan plan;
        expect_code("State 双写", compiler::planner::plan(ir, &plan), Code::InvalidIr,
                    "kv.layer.0");
    }
    // 同一个 op 重复输出同名 Scratch 张量。
    if (failure.empty()) {
        Ir ir;
        declare_external(&ir, "x", Dtype::F32, 4);
        declare_external(&ir, "y", Dtype::F32, 4);
        Op op = make_residual("op.dupo", "x", "y", "t.same", Dtype::F32, 4, Role::Input, Role::Input);
        op.outputs.push_back(make_ref("t.same", Role::Scratch, Dtype::F32, 4));
        ir.ops.push_back(op);
        Plan plan;
        expect_code("同 op 重复输出", compiler::planner::plan(ir, &plan), Code::InvalidIr,
                    "t.same");
    }
    report("invalid_inputs", failure.empty(), failure);
}

// ---------------------------------------------------------------------------
// 12. multi_member_slot_reuse
// ---------------------------------------------------------------------------

void test_multi_member_slot_reuse() {
    // 同一槽位 3 个以上互不重叠成员共槽：
    //   op.m0: x + y → t0 [0,0]
    //   op.m1: x + z → t1 [1,1]
    //   op.m2: y + z → t2 [2,2]
    //   op.m3: x + y → t3 [3,4]（被 op.m4 读）
    //   op.m4: t3 + z → t4 [4,4]（与 t3 在 op4 重叠 → 另起槽位）
    // 复用版：slot0 = {t0,t1,t2,t3}（4 个成员共槽），slot1 = {t4}；
    // 禁止复用版：5 个槽位。两版对同一输入逐位相同。
    Ir ir;
    declare_external(&ir, "x", Dtype::F32, 4);
    declare_external(&ir, "y", Dtype::F32, 4);
    declare_external(&ir, "z", Dtype::F32, 4);
    ir.ops.push_back(
        make_residual("op.m0", "x", "y", "t0", Dtype::F32, 4, Role::Input, Role::Input));
    ir.ops.push_back(
        make_residual("op.m1", "x", "z", "t1", Dtype::F32, 4, Role::Input, Role::Input));
    ir.ops.push_back(
        make_residual("op.m2", "y", "z", "t2", Dtype::F32, 4, Role::Input, Role::Input));
    ir.ops.push_back(
        make_residual("op.m3", "x", "y", "t3", Dtype::F32, 4, Role::Input, Role::Input));
    ir.ops.push_back(
        make_residual("op.m4", "t3", "z", "t4", Dtype::F32, 4, Role::Scratch, Role::Input));

    Plan reuse;
    PStatus st = compiler::planner::plan(ir, &reuse, Options{true, 4096});
    if (!st.ok()) {
        report("multi_member_slot_reuse", false, "plan(reuse) 失败：" + st.message);
        return;
    }
    Plan no_reuse;
    st = compiler::planner::plan(ir, &no_reuse, Options{false, 4096});
    if (!st.ok()) {
        report("multi_member_slot_reuse", false, "plan(no_reuse) 失败：" + st.message);
        return;
    }

    std::string failure;
    if (reuse.slot_count != 2 || no_reuse.slot_count != 5) {
        failure = "期望复用版 2 槽 / 禁止复用版 5 槽，实为 " + std::to_string(reuse.slot_count) +
                  " / " + std::to_string(no_reuse.slot_count);
    } else if (reuse.scratch_bytes != 8192 || no_reuse.scratch_bytes != 20480) {
        failure = "期望复用版 8192 B / 禁止复用版 20480 B，实为 " +
                  std::to_string(reuse.scratch_bytes) + " / " +
                  std::to_string(no_reuse.scratch_bytes);
    } else if (reuse.slots[0].tensors !=
               std::vector<std::string>({"t0", "t1", "t2", "t3"})) {
        failure = "slot0 应含 4 个互不重叠成员 {t0,t1,t2,t3}";
    } else if (reuse.slots[1].tensors != std::vector<std::string>({"t4"})) {
        failure = "slot1 应只含 t4";
    }

    if (failure.empty()) {
        const bool ok_reuse = check_invariant(ir, reuse, &failure);
        if (ok_reuse) check_invariant(ir, no_reuse, &failure);
    }

    if (failure.empty()) {
        const std::map<std::string, std::vector<float>> inputs = {
            {"x", {1.0f, 2.0f, -3.0f, 0.5f}},
            {"y", {0.25f, -1.5f, 4.0f, 2.0f}},
            {"z", {-0.5f, 0.75f, 1.25f, -2.0f}},
        };
        const auto out_reuse = run_residual_graph(ir, reuse, inputs);
        const auto out_no_reuse = run_residual_graph(ir, no_reuse, inputs);
        if (!snapshots_equal(out_reuse, out_no_reuse)) {
            failure = "4 成员共槽的复用版与禁止复用版对同一输入的输出不逐位相同";
        }
    }
    report("multi_member_slot_reuse", failure.empty(), failure);
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> cases = {
        {"qwen3_28l_liveness_and_slots", test_qwen3_28l_liveness_and_slots},
        {"alignment_boundaries", test_alignment_boundaries},
        {"reuse_smaller_than_no_reuse", test_reuse_smaller_than_no_reuse},
        {"reuse_matches_no_reuse_numerics", test_reuse_matches_no_reuse_numerics},
        {"overlapping_write_rejected", test_overlapping_write_rejected},
        {"deterministic", test_deterministic},
        {"empty_and_single_op", test_empty_and_single_op},
        {"interleaved_lifetimes", test_interleaved_lifetimes},
        {"slot_invariant_one_writer_per_position", test_slot_invariant_one_writer_per_position},
        {"state_not_reused", test_state_not_reused},
        {"invalid_inputs", test_invalid_inputs},
        {"multi_member_slot_reuse", test_multi_member_slot_reuse},
    };

    for (const auto& entry : cases) {
        entry.second();
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
