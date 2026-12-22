// tests/compiler/f01_ir_test.cpp —— F01 IR 图与校验器自测（卡 F01.ir.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §1.2 / §2 / §6.4 / §7.1.1。
//
// 用例清单：
//   1. legal_qwen3_graph          合法 qwen3 图（28 层）构建成功，op 总数与每类
//                                 op 数与设计一致（数字写在下方的 kExpected* 常量里）
//   2. deterministic_rebuild       同一 spec 两次构建，op 顺序与 ID 逐项相同
//   3. diamond_lexicographic       菱形依赖图：同入度时按 ID 字典序破平，顺序可复现
//   4. error_cycle_detected        环 → CYCLE_DETECTED，object = 环中最小 ID
//   5. error_undefined_input       未定义输入 → UNDEFINED_INPUT，object = 张量名
//   6. error_shape_mismatch        形状不匹配 → SHAPE_MISMATCH，object = op id
//   7. params_qk_norm_per_head     q/k norm 按头广播（权重 [64]，per_head=true）
//   8. params_rope_full_dims       rope n_dims_rot = 64（全维 NEOX），freq_base = 1e6
//   9. params_swiglu_n_ff          swiglu n_ff = 2560，按 2048 分 2 块
//  10. error_empty_spec            空 spec 拒收
//  11. error_malformed_spec        畸形 spec 拒收（架构 / kv 超参 / 缺张量）
//  12. decode_phase_gemv           decode 阶段投影用 Gemv（不是 Gemm）
//  13. state_write_order_preserved  状态写 op 的相对次序在拓扑排序里保留
//  14. error_cycle_multiple_pick_smallest
//                                 多环时报环内字典序最小 ID
//  15. error_gemv_weight_not_2d    Gemv 权重不是两维 → SHAPE_MISMATCH
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "ir.hpp"

#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "exit_codes.h"

namespace {

using compiler::ir::Code;
using compiler::ir::Dtype;
using compiler::ir::Ir;
using compiler::ir::Op;
using compiler::ir::OpKind;
using compiler::ir::Phase;
using compiler::ir::Role;
using compiler::ir::Shape;
using compiler::ir::Spec;
using compiler::ir::Status;
using compiler::ir::TensorDecl;
using compiler::ir::TensorRef;

// 小模型实测超参（设计稿首页的 KV 实测值）。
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

// 每层 17 个 op（见下方 kOpsPerLayer 注释），全局 3 个。
constexpr int kOpsPerLayer = 17;
constexpr int kGlobalOps = 3;
constexpr int kExpectedOps = kLayers * kOpsPerLayer + kGlobalOps;  // 479

// 每类 op 的期望个数（prefill）。
constexpr int kExpectedEmbeddingLookup = 1;
constexpr int kExpectedRmsNorm = kLayers * 4 + 1;  // attn_norm/q_norm/k_norm/ffn_norm + final_norm
constexpr int kExpectedGemm = kLayers * 7 + 1;      // q/k/v/attn_output/gate/up/down + output_head
constexpr int kExpectedRope = kLayers * 2;
constexpr int kExpectedAttention = kLayers;
constexpr int kExpectedResidual = kLayers * 2;
constexpr int kExpectedSwiGLU = kLayers;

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

// 造一份与小模型一致的 spec（§1.2 的字段）。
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
    spec.kv.rope_sections.clear();  // qwen3 无 sections 键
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

    // 全局：token_embd（tied，同时是输出头权重）与 output_norm。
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

std::map<OpKind, int> count_kinds(const Ir& ir) {
    std::map<OpKind, int> counts;
    for (const Op& op : ir.ops) ++counts[op.kind];
    return counts;
}

const Op* find_op(const Ir& ir, const std::string& id) {
    for (const Op& op : ir.ops) {
        if (op.id == id) return &op;
    }
    return nullptr;
}

// 造一个用于非法图测试的 Residual op（两个等宽输入 → 一个等宽输出）。
Op make_residual(const std::string& id, const std::string& in_a, const std::string& in_b,
                 const std::string& out, std::int64_t width) {
    Op op;
    op.id = id;
    op.kind = OpKind::Residual;
    TensorRef a;
    a.name = in_a;
    a.role = Role::Scratch;
    a.dtype = Dtype::F32;
    a.shape = Shape{width};
    TensorRef b = a;
    b.name = in_b;
    TensorRef o = a;
    o.name = out;
    op.inputs = {a, b};
    op.outputs = {o};
    return op;
}

void declare_external(Ir* ir, const std::string& name, std::int64_t width) {
    TensorDecl decl;
    decl.name = name;
    decl.role = Role::Input;
    decl.dtype = Dtype::F32;
    decl.shape = Shape{width};
    ir->tensors[name] = decl;
}

// ---------------------------------------------------------------------------

void test_legal_qwen3_graph() {
    const Spec spec = make_small_spec();
    Ir ir;
    const Status st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
    if (!st.ok()) {
        report("legal_qwen3_graph", false,
               std::string("构建失败：") + compiler::ir::to_string(st.code) + " " + st.message);
        return;
    }
    std::string failure;
    if (static_cast<int>(ir.ops.size()) != kExpectedOps) {
        failure = "op 总数应为 " + std::to_string(kExpectedOps) + "，实为 " +
                  std::to_string(ir.ops.size());
    } else if (ir.n_layers != kLayers) {
        failure = "n_layers 应为 28";
    } else {
        const std::map<OpKind, int> counts = count_kinds(ir);
        struct Expect {
            OpKind kind;
            int count;
        };
        const Expect expects[] = {
            {OpKind::EmbeddingLookup, kExpectedEmbeddingLookup},
            {OpKind::RmsNorm, kExpectedRmsNorm},
            {OpKind::Gemm, kExpectedGemm},
            {OpKind::RoPE, kExpectedRope},
            {OpKind::Attention, kExpectedAttention},
            {OpKind::Residual, kExpectedResidual},
            {OpKind::SwiGLU, kExpectedSwiGLU},
        };
        for (const Expect& e : expects) {
            auto it = counts.find(e.kind);
            const int got = it == counts.end() ? 0 : it->second;
            if (got != e.count) {
                failure = std::string(compiler::ir::to_string(e.kind)) + " 应为 " +
                          std::to_string(e.count) + " 个，实为 " + std::to_string(got);
                break;
            }
        }
    }
    report("legal_qwen3_graph", failure.empty(), failure);
}

void test_deterministic_rebuild() {
    const Spec spec = make_small_spec();
    Ir a;
    Ir b;
    const Status sa = compiler::ir::build_ir(spec, Phase::Prefill, &a);
    const Status sb = compiler::ir::build_ir(spec, Phase::Prefill, &b);
    std::string failure;
    if (!sa.ok() || !sb.ok()) {
        failure = "两次构建中至少一次失败";
    } else if (a.ops.size() != b.ops.size()) {
        failure = "两次构建 op 数不同";
    } else {
        for (std::size_t i = 0; i < a.ops.size(); ++i) {
            if (a.ops[i].id != b.ops[i].id) {
                failure = "第 " + std::to_string(i) + " 个 op 的 ID 不同：" + a.ops[i].id + " vs " +
                          b.ops[i].id;
                break;
            }
            if (a.ops[i].kind != b.ops[i].kind) {
                failure = "第 " + std::to_string(i) + " 个 op 的 kind 不同";
                break;
            }
        }
    }
    report("deterministic_rebuild", failure.empty(), failure);
}

void test_diamond_lexicographic() {
    // 菱形：A → {B, C} → D。B 与 C 同时就绪，拓扑序必须按 ID 字典序取 B 先出。
    Ir ir;
    declare_external(&ir, "x", 4);
    declare_external(&ir, "y", 4);
    declare_external(&ir, "z", 4);
    ir.ops.push_back(make_residual("op.a", "x", "y", "t.a", 4));
    ir.ops.push_back(make_residual("op.b", "t.a", "y", "t.b", 4));
    ir.ops.push_back(make_residual("op.c", "t.a", "z", "t.c", 4));
    ir.ops.push_back(make_residual("op.d", "t.b", "t.c", "t.d", 4));

    const Status st = compiler::ir::validate_ir(&ir);
    std::string failure;
    if (!st.ok()) {
        failure = "合法菱形被拒：" + std::string(compiler::ir::to_string(st.code)) + " " + st.message;
    } else {
        std::vector<std::string> ids;
        for (const Op& op : ir.ops) ids.push_back(op.id);
        const std::vector<std::string> want = {"op.a", "op.b", "op.c", "op.d"};
        if (ids != want) {
            failure = "拓扑序应为 op.a,op.b,op.c,op.d，实为";
            for (const std::string& id : ids) failure += " " + id;
        }
        // 再排一次，顺序必须完全一致。
        Ir again;
        again.ops = ir.ops;
        again.tensors = ir.tensors;
        const Status st2 = compiler::ir::validate_ir(&again);
        if (!st2.ok()) {
            failure = "第二次排序失败";
        } else {
            for (std::size_t i = 0; i < again.ops.size(); ++i) {
                if (again.ops[i].id != ir.ops[i].id) {
                    failure = "两次排序结果不同";
                    break;
                }
            }
        }
    }
    report("diamond_lexicographic", failure.empty(), failure);
}

void test_error_cycle_detected() {
    // A 读 B 的产出，B 读 A 的产出 → 环；环中最小 ID 应为 "op.cycle.a"。
    Ir ir;
    declare_external(&ir, "x", 4);
    declare_external(&ir, "y", 4);
    Op a = make_residual("op.cycle.a", "x", "y", "t.a", 4);
    Op b = make_residual("op.cycle.b", "t.a", "y", "t.b", 4);
    a.inputs[1].name = "t.b";  // a 也依赖 b → 成环
    ir.ops.push_back(a);
    ir.ops.push_back(b);

    const Status st = compiler::ir::validate_ir(&ir);
    std::string failure;
    if (st.code != Code::CycleDetected) {
        failure = std::string("期望 CYCLE_DETECTED，实为 ") + compiler::ir::to_string(st.code);
    } else if (st.object != "op.cycle.a") {
        failure = "object 应为环中最小 ID op.cycle.a，实为 " + st.object;
    }
    report("error_cycle_detected", failure.empty(), failure);
}

void test_error_undefined_input() {
    Ir ir;
    declare_external(&ir, "x", 4);
    ir.ops.push_back(make_residual("op.u", "x", "does.not.exist", "t.u", 4));
    const Status st = compiler::ir::validate_ir(&ir);
    std::string failure;
    if (st.code != Code::UndefinedInput) {
        failure = std::string("期望 UNDEFINED_INPUT，实为 ") + compiler::ir::to_string(st.code);
    } else if (st.object != "does.not.exist") {
        failure = "object 应为张量名 does.not.exist，实为 " + st.object;
    } else if (st.op_id != "op.u") {
        failure = "op_id 应为 op.u，实为 " + st.op_id;
    }
    report("error_undefined_input", failure.empty(), failure);
}

void test_error_shape_mismatch() {
    Ir ir;
    declare_external(&ir, "x", 4);
    declare_external(&ir, "y", 8);
    ir.ops.push_back(make_residual("op.s", "x", "y", "t.s", 4));
    const Status st = compiler::ir::validate_ir(&ir);
    std::string failure;
    if (st.code != Code::ShapeMismatch) {
        failure = std::string("期望 SHAPE_MISMATCH，实为 ") + compiler::ir::to_string(st.code);
    } else if (st.object != "op.s") {
        failure = "object 应为 op id op.s，实为 " + st.object;
    }
    report("error_shape_mismatch", failure.empty(), failure);
}

void test_params_qk_norm_per_head() {
    const Spec spec = make_small_spec();
    Ir ir;
    const Status st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
    std::string failure;
    if (!st.ok()) {
        failure = "构建失败";
    } else {
        const Op* qn = find_op(ir, "op.0.attn_q_norm");
        const Op* kn = find_op(ir, "op.0.attn_k_norm");
        if (qn == nullptr || kn == nullptr) {
            failure = "找不到 attn_q_norm / attn_k_norm";
        } else if (!qn->params.per_head || !kn->params.per_head) {
            failure = "q/k norm 应为按头归一化";
        } else if (qn->params.head_dim != kHeadDim || kn->params.head_dim != kHeadDim) {
            failure = "head_dim 应为 64";
        } else if (qn->params.n_heads != static_cast<std::uint32_t>(kHeads) ||
                   kn->params.n_heads != static_cast<std::uint32_t>(kHeadsKv)) {
            failure = "q norm 应按 14 头、k norm 应按 2 个 KV 头";
        } else if (qn->inputs[1].shape.size() != 1 || qn->inputs[1].shape[0] != kHeadDim) {
            failure = "q/k norm 权重应为 [64] 一维";
        } else if (qn->inputs[0].shape[0] != kHeads * kHeadDim ||
                   kn->inputs[0].shape[0] != kHeadsKv * kHeadDim) {
            failure = "q/k norm 输入宽应分别是 896 / 128";
        }
    }
    report("params_qk_norm_per_head", failure.empty(), failure);
}

void test_params_rope_full_dims() {
    const Spec spec = make_small_spec();
    Ir ir;
    const Status st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
    std::string failure;
    if (!st.ok()) {
        failure = "构建失败";
    } else {
        const Op* rq = find_op(ir, "op.0.rope.q");
        const Op* rk = find_op(ir, "op.0.rope.k");
        if (rq == nullptr || rk == nullptr) {
            failure = "找不到 rope.q / rope.k";
        } else if (rq->params.n_dims_rot != kHeadDim || rk->params.n_dims_rot != kHeadDim) {
            failure = "n_dims_rot 应为 64（全维 NEOX）";
        } else if (rq->params.freq_base != kRopeFreqBase || rk->params.freq_base != kRopeFreqBase) {
            failure = "freq_base 应为 1e6（不是 rope.py 默认的 1e7）";
        } else if (!rq->params.rope_sections.empty() || !rk->params.rope_sections.empty()) {
            failure = "qwen3 无 rope sections，应为空";
        } else if (rq->params.n_heads != static_cast<std::uint32_t>(kHeads) ||
                   rk->params.n_heads != static_cast<std::uint32_t>(kHeadsKv)) {
            failure = "rope 的头数应分别是 14 / 2";
        }
    }
    report("params_rope_full_dims", failure.empty(), failure);
}

void test_params_swiglu_n_ff() {
    const Spec spec = make_small_spec();
    Ir ir;
    const Status st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
    std::string failure;
    if (!st.ok()) {
        failure = "构建失败";
    } else {
        const Op* sw = find_op(ir, "op.0.swiglu");
        if (sw == nullptr) {
            failure = "找不到 swiglu";
        } else if (sw->params.n_ff != static_cast<std::uint32_t>(kN_ff)) {
            failure = "n_ff 应为 2560";
        } else if (sw->params.chunk_size != 2048) {
            failure = "chunk_size 应为 2048（E04 上限）";
        } else if (sw->params.chunk_count != 2) {
            failure = "2560 按 2048 分块应为 2 块";
        } else if (sw->outputs[0].shape[0] != kN_ff) {
            failure = "swiglu 输出宽应为 2560";
        }
    }
    report("params_swiglu_n_ff", failure.empty(), failure);
}

void test_error_empty_spec() {
    Ir ir;
    const Status st = compiler::ir::build_ir(Spec{}, Phase::Prefill, &ir);
    std::string failure;
    if (st.ok()) {
        failure = "空 spec 被接受";
    } else if (st.code != Code::InvalidSpec && st.code != Code::MissingTensor) {
        failure = std::string("期望 INVALID_SPEC / MISSING_TENSOR，实为 ") +
                  compiler::ir::to_string(st.code);
    }
    report("error_empty_spec", failure.empty(), failure);
}

void test_error_malformed_spec() {
    std::string failure;
    // 架构不对。
    {
        Spec spec = make_small_spec();
        spec.architecture = "llama";
        Ir ir;
        const Status st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
        if (st.ok() || st.code != Code::InvalidSpec) {
            failure = "非 qwen3 架构未被拒收";
        }
    }
    // kv 超参不自洽：head_count * head_dim != embedding_length。
    if (failure.empty()) {
        Spec spec = make_small_spec();
        spec.kv.embedding_length = 512;
        Ir ir;
        const Status st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
        if (st.ok() || st.code != Code::InvalidSpec) {
            failure = "kv 不自洽未被拒收";
        }
    }
    // 缺张量。
    if (failure.empty()) {
        Spec spec = make_small_spec();
        spec.tensors.erase(spec.tensors.begin() + 1);  // 去掉 output_norm.weight
        Ir ir;
        const Status st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
        if (st.ok() || st.code != Code::MissingTensor) {
            failure = std::string("缺张量未被拒收（实为 ") + compiler::ir::to_string(st.code) + "）";
        }
    }
    // spec_version 不对。
    if (failure.empty()) {
        Spec spec = make_small_spec();
        spec.spec_version = 2;
        Ir ir;
        const Status st = compiler::ir::build_ir(spec, Phase::Prefill, &ir);
        if (st.ok() || st.code != Code::InvalidSpec) {
            failure = "spec_version=2 未被拒收";
        }
    }
    report("error_malformed_spec", failure.empty(), failure);
}

void test_decode_phase_gemv() {
    const Spec spec = make_small_spec();
    Ir ir;
    const Status st = compiler::ir::build_ir(spec, Phase::Decode, &ir);
    std::string failure;
    if (!st.ok()) {
        failure = "decode 构建失败：" + st.message;
    } else {
        const std::map<OpKind, int> counts = count_kinds(ir);
        const int gemv = counts.count(OpKind::Gemv) == 0 ? 0 : counts.at(OpKind::Gemv);
        const int gemm = counts.count(OpKind::Gemm) == 0 ? 0 : counts.at(OpKind::Gemm);
        if (gemv != kExpectedGemm) {
            failure = "decode 的 Gemv 数应为 " + std::to_string(kExpectedGemm) + "，实为 " +
                      std::to_string(gemv);
        } else if (gemm != 0) {
            failure = "decode 不应有 Gemm，实为 " + std::to_string(gemm);
        } else if (static_cast<int>(ir.ops.size()) != kExpectedOps) {
            failure = "decode 的 op 总数应与 prefill 相同";
        } else {
            const Op* attn = find_op(ir, "op.0.attention");
            if (attn == nullptr || attn->params.phase != Phase::Decode) {
                failure = "attention 的 phase 应为 Decode";
            }
        }
    }
    report("decode_phase_gemv", failure.empty(), failure);
}


void test_state_write_order_preserved() {
    // 两个带 states 的 op（KV 写）之间的相对次序必须保留：拓扑排序不得把
    // 后写的状态 op 提到先写的状态 op 之前（设计 §2.2「有副作用操作不得跨序」）。
    Ir ir;
    declare_external(&ir, "x", 4);
    declare_external(&ir, "y", 4);
    Op a = make_residual("op.state.b", "x", "y", "t.b", 4);
    TensorRef state_b;
    state_b.name = "kv.state.b";
    state_b.role = Role::State;
    state_b.dtype = Dtype::F32;
    state_b.shape = Shape{4};
    a.states.push_back(state_b);
    Op b = make_residual("op.state.a", "x", "y", "t.a", 4);
    TensorRef state_a;
    state_a.name = "kv.state.a";
    state_a.role = Role::State;
    state_a.dtype = Dtype::F32;
    state_a.shape = Shape{4};
    b.states.push_back(state_a);
    ir.ops.push_back(a);
    ir.ops.push_back(b);

    const Status st = compiler::ir::validate_ir(&ir);
    std::string failure;
    if (!st.ok()) {
        failure = "合法的状态写图被拒：" + std::string(compiler::ir::to_string(st.code)) + " " +
                  st.message;
    } else {
        if (ir.ops.size() != 2 || ir.ops[0].id != "op.state.b" || ir.ops[1].id != "op.state.a") {
            failure = "状态写 op 的相对次序应保持给定次序（op.state.b 在前）";
        }
    }
    report("state_write_order_preserved", failure.empty(), failure);
}


void test_error_cycle_multiple_pick_smallest() {
    // 两个互不相连的环：报告的必须是「环内字典序最小 ID」，且在多个环之间取
    // 字典序最小的那一个环的最小 ID（本例应为 op.cyc.a.min）。
    Ir ir;
    declare_external(&ir, "x", 4);
    declare_external(&ir, "y", 4);
    // 环 1：op.cyc.b.min ↔ op.cyc.b.other
    Op b1 = make_residual("op.cyc.b.min", "x", "y", "t.b1", 4);
    Op b2 = make_residual("op.cyc.b.other", "t.b1", "y", "t.b2", 4);
    b1.inputs[1].name = "t.b2";
    // 环 2：op.cyc.a.min ↔ op.cyc.a.other
    Op a1 = make_residual("op.cyc.a.min", "x", "y", "t.a1", 4);
    Op a2 = make_residual("op.cyc.a.other", "t.a1", "y", "t.a2", 4);
    a1.inputs[1].name = "t.a2";
    ir.ops.push_back(b1);
    ir.ops.push_back(b2);
    ir.ops.push_back(a1);
    ir.ops.push_back(a2);

    const Status st = compiler::ir::validate_ir(&ir);
    std::string failure;
    if (st.code != Code::CycleDetected) {
        failure = std::string("期望 CYCLE_DETECTED，实为 ") + compiler::ir::to_string(st.code);
    } else if (st.object != "op.cyc.a.min") {
        failure = "object 应为多环中字典序最小的 ID op.cyc.a.min，实为 " + st.object;
    }
    report("error_cycle_multiple_pick_smallest", failure.empty(), failure);
}

void test_error_gemv_weight_not_2d() {
    // Gemv / Gemm 的权重必须是两维 [in, out]；一维权重拒收，报 SHAPE_MISMATCH。
    Ir ir;
    declare_external(&ir, "x", 4);
    TensorRef w;
    w.name = "w.bad";
    w.role = Role::Input;
    w.dtype = Dtype::F32;
    w.shape = Shape{4};  // 一维，非法
    TensorDecl decl;
    decl.name = w.name;
    decl.role = Role::Input;
    decl.dtype = w.dtype;
    decl.shape = w.shape;
    ir.tensors[w.name] = decl;

    Op op;
    op.id = "op.gemv.bad";
    op.kind = OpKind::Gemv;
    TensorRef in;
    in.name = "x";
    in.role = Role::Input;
    in.dtype = Dtype::F32;
    in.shape = Shape{4};
    TensorRef out = in;
    out.name = "t.bad";
    op.inputs = {in, w};
    op.outputs = {out};
    ir.ops.push_back(op);

    const Status st = compiler::ir::validate_ir(&ir);
    std::string failure;
    if (st.code != Code::ShapeMismatch) {
        failure = std::string("期望 SHAPE_MISMATCH，实为 ") + compiler::ir::to_string(st.code);
    } else if (st.object != "op.gemv.bad") {
        failure = "object 应为 op id op.gemv.bad，实为 " + st.object;
    }
    report("error_gemv_weight_not_2d", failure.empty(), failure);
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> cases = {
        {"legal_qwen3_graph", test_legal_qwen3_graph},
        {"deterministic_rebuild", test_deterministic_rebuild},
        {"diamond_lexicographic", test_diamond_lexicographic},
        {"error_cycle_detected", test_error_cycle_detected},
        {"error_undefined_input", test_error_undefined_input},
        {"error_shape_mismatch", test_error_shape_mismatch},
        {"params_qk_norm_per_head", test_params_qk_norm_per_head},
        {"params_rope_full_dims", test_params_rope_full_dims},
        {"params_swiglu_n_ff", test_params_swiglu_n_ff},
        {"error_empty_spec", test_error_empty_spec},
        {"error_malformed_spec", test_error_malformed_spec},
        {"decode_phase_gemv", test_decode_phase_gemv},
        {"state_write_order_preserved", test_state_write_order_preserved},
        {"error_cycle_multiple_pick_smallest", test_error_cycle_multiple_pick_smallest},
        {"error_gemv_weight_not_2d", test_error_gemv_weight_not_2d},
    };

    for (const auto& entry : cases) {
        entry.second();
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
