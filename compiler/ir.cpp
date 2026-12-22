// compiler/ir.cpp —— F01 IR 图构建与校验的实现（设计 F-engine.md v2.3 §2）。
//
// 本文件不依赖 runtime/，纯 C++20。构图只做「结构 + 形状」层面的一致性检查，
// 不做数值验证（数值对照在 F06 / F08）。
#include "ir.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <set>
#include <utility>

namespace compiler {
namespace ir {

namespace {

// E04 的元素数上限 2049（runtime/kernels.cpp 的 kNormMaxLen）。适用范围要说准：
//   - rmsnorm / silu / swiglu / residual：校验的是元素数 n ≤ kNormMaxLen
//     （runtime/kernels.cpp 的 401 / 462 / 487 / 514 行）。
//   - rope：校验的不是 n ≤ kNormMaxLen，而是 n_heads * head_dim ≤ 2049
//     （runtime/kernels.cpp 的 548 行），另加 head_dim ≤ 256、n_dims_rot ≤ head_dim。
// 小模型 rope 的 n_heads * head_dim = 14 * 64 = 896，不受此限。
// swiglu 的 n_ff=2560 超过 2049 的元素数上限，engine 层按设计 §7.1.1 分块，
// IR 只记录块大小（chunk_size = 2048 是分块宽度，与 2049 的元素数上限并存）。
constexpr std::uint32_t kSwigluChunkLimit = 2048;

Status ok_status() { return Status{}; }

Status make_error(Code code, std::string object, std::string op_id, std::string message) {
    Status s;
    s.code = code;
    s.object = std::move(object);
    s.op_id = std::move(op_id);
    s.message = std::move(message);
    return s;
}

// 取形状的最后一维（特征宽）。空形状返回 0。
std::int64_t last_dim(const Shape& shape) {
    return shape.empty() ? 0 : shape.back();
}

std::string shape_to_string(const Shape& shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) out += ",";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

// 造一个激活张量的引用。IR 里激活按「单 token 的特征宽」描述（批维不进 IR；
// Plan 的缓冲表同口径，见设计 §4.5 的 scratch.0 shape [896]）。
TensorRef activation(std::string name, Dtype dtype, std::int64_t width) {
    TensorRef ref;
    ref.name = std::move(name);
    ref.role = Role::Scratch;
    ref.dtype = dtype;
    ref.shape = Shape{width};
    return ref;
}

// ---------------------------------------------------------------------------
// 单个 op 的形状与参数一致性检查（设计 §2.3 的 SHAPE_MISMATCH）
// ---------------------------------------------------------------------------

Status check_op_shapes(const Op& op, const std::unordered_map<std::string, Shape>& lookup) {
    const std::string& id = op.id;
    auto shape_of = [&lookup](const TensorRef& ref) -> const Shape* {
        auto it = lookup.find(ref.name);
        return it == lookup.end() ? nullptr : &it->second;
    };

    switch (op.kind) {
        case OpKind::EmbeddingLookup: {
            if (op.inputs.size() < 2 || op.outputs.size() != 1) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "EmbeddingLookup 需要 (ids, weight) 两个输入与一个输出");
            }
            const Shape* w = shape_of(op.inputs[1]);
            if (w == nullptr) return ok_status();
            if (w->size() != 2) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "embedding 权重形状应为 [in, out]，实为 " + shape_to_string(*w));
            }
            if (op.params.n_in != 0 && static_cast<std::int64_t>(op.params.n_in) != (*w)[0]) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "embedding 权重输入宽与声明的 n_in 不一致");
            }
            const Shape* out = shape_of(op.outputs[0]);
            if (out != nullptr && last_dim(*out) != (*w)[0]) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "embedding 输出宽与权重输入宽不一致");
            }
            return ok_status();
        }
        case OpKind::RmsNorm: {
            if (op.inputs.size() < 2 || op.outputs.size() != 1) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "RmsNorm 需要 (x, weight) 两个输入与一个输出");
            }
            if (op.params.eps <= 0.0f) {
                return make_error(Code::ShapeMismatch, id, id, "RmsNorm 的 eps 必须是正数");
            }
            const Shape* x = shape_of(op.inputs[0]);
            const Shape* w = shape_of(op.inputs[1]);
            const Shape* y = shape_of(op.outputs[0]);
            if (x == nullptr || w == nullptr) return ok_status();
            if (w->size() != 1) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "归一化权重应为 1 维，实为 " + shape_to_string(*w));
            }
            if (op.params.per_head) {
                // q_norm / k_norm：权重按头广播（每头 head_dim 个共享权重）。
                if (op.params.head_dim == 0 || op.params.n_heads == 0) {
                    return make_error(Code::ShapeMismatch, id, id,
                                      "按头归一化必须给出 n_heads 与 head_dim");
                }
                if (last_dim(*w) != static_cast<std::int64_t>(op.params.head_dim)) {
                    return make_error(Code::ShapeMismatch, id, id,
                                      "按头归一化的权重宽应等于 head_dim");
                }
                const std::int64_t expect_in =
                    static_cast<std::int64_t>(op.params.n_heads) * op.params.head_dim;
                if (last_dim(*x) != expect_in) {
                    return make_error(Code::ShapeMismatch, id, id,
                                      "按头归一化的输入宽应等于 n_heads * head_dim");
                }
            } else if (last_dim(*w) != last_dim(*x)) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "归一化权重宽与输入宽不一致");
            }
            if (y != nullptr && last_dim(*y) != last_dim(*x)) {
                return make_error(Code::ShapeMismatch, id, id, "归一化输出宽与输入宽不一致");
            }
            return ok_status();
        }
        case OpKind::Gemv:
        case OpKind::Gemm: {
            if (op.inputs.size() < 2 || op.outputs.size() != 1) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "矩阵乘需要 (x, weight) 两个输入与一个输出");
            }
            const Shape* x = shape_of(op.inputs[0]);
            const Shape* w = shape_of(op.inputs[1]);
            const Shape* y = shape_of(op.outputs[0]);
            if (x == nullptr || w == nullptr) return ok_status();
            if (w->size() != 2) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "权重形状应为 [in, out]，实为 " + shape_to_string(*w));
            }
            if (op.params.n_in != 0 && (*w)[0] != static_cast<std::int64_t>(op.params.n_in)) {
                return make_error(Code::ShapeMismatch, id, id, "权重输入宽与 n_in 不一致");
            }
            if (op.params.n_out != 0 && (*w)[1] != static_cast<std::int64_t>(op.params.n_out)) {
                return make_error(Code::ShapeMismatch, id, id, "权重输出宽与 n_out 不一致");
            }
            if (last_dim(*x) != (*w)[0]) {
                return make_error(Code::ShapeMismatch, id, id, "输入宽与权重输入宽不一致");
            }
            if (y != nullptr && last_dim(*y) != (*w)[1]) {
                return make_error(Code::ShapeMismatch, id, id, "输出宽与权重输出宽不一致");
            }
            return ok_status();
        }
        case OpKind::RoPE: {
            if (op.inputs.size() != 1 || op.outputs.size() != 1) {
                return make_error(Code::ShapeMismatch, id, id, "RoPE 需要一个输入与一个输出");
            }
            if (op.params.head_dim == 0 || op.params.n_heads == 0) {
                return make_error(Code::ShapeMismatch, id, id, "RoPE 必须给出 n_heads 与 head_dim");
            }
            if (op.params.freq_base <= 0.0) {
                return make_error(Code::ShapeMismatch, id, id, "RoPE 的 freq_base 必须为正");
            }
            const std::int64_t expect =
                static_cast<std::int64_t>(op.params.n_heads) * op.params.head_dim;
            const Shape* x = shape_of(op.inputs[0]);
            const Shape* y = shape_of(op.outputs[0]);
            if (x != nullptr && last_dim(*x) != expect) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "RoPE 输入宽应等于 n_heads * head_dim");
            }
            if (y != nullptr && last_dim(*y) != expect) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "RoPE 输出宽应等于 n_heads * head_dim");
            }
            if (!op.params.rope_sections.empty()) {
                std::int64_t rot = 0;
                for (std::int32_t s : op.params.rope_sections) rot += 2 * s;
                if (rot != static_cast<std::int64_t>(op.params.n_dims_rot)) {
                    return make_error(Code::ShapeMismatch, id, id,
                                      "rope sections 之和与 n_dims_rot 不一致");
                }
            } else if (op.params.n_dims_rot != op.params.head_dim) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "无 rope sections 时应旋转全部 head_dim 维");
            }
            return ok_status();
        }
        case OpKind::Attention: {
            if (op.inputs.size() < 3 || op.outputs.size() != 1) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "Attention 需要 (q, k, v) 三个输入与一个输出");
            }
            if (op.params.head_dim == 0 || op.params.n_heads == 0 || op.params.n_kv_heads == 0) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "Attention 必须给出 n_heads / n_kv_heads / head_dim");
            }
            if (op.params.n_heads % op.params.n_kv_heads != 0) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "GQA 要求 n_heads 能被 n_kv_heads 整除");
            }
            const double expect_scale = 1.0 / std::sqrt(static_cast<double>(op.params.head_dim));
            if (std::fabs(static_cast<double>(op.params.scale) - expect_scale) > 1e-6) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "Attention 的 scale 应为 1/sqrt(head_dim)");
            }
            const Shape* q = shape_of(op.inputs[0]);
            const Shape* k = shape_of(op.inputs[1]);
            const Shape* v = shape_of(op.inputs[2]);
            const Shape* o = shape_of(op.outputs[0]);
            const std::int64_t q_width =
                static_cast<std::int64_t>(op.params.n_heads) * op.params.head_dim;
            const std::int64_t kv_width =
                static_cast<std::int64_t>(op.params.n_kv_heads) * op.params.head_dim;
            if (q != nullptr && last_dim(*q) != q_width) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "Attention 的 q 宽应等于 n_heads * head_dim");
            }
            if (k != nullptr && last_dim(*k) != kv_width) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "Attention 的 k 宽应等于 n_kv_heads * head_dim");
            }
            if (v != nullptr && last_dim(*v) != kv_width) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "Attention 的 v 宽应等于 n_kv_heads * head_dim");
            }
            if (o != nullptr && last_dim(*o) != q_width) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "Attention 输出宽应等于 n_heads * head_dim");
            }
            for (const TensorRef& st : op.states) {
                const Shape* s = shape_of(st);
                if (s == nullptr) continue;
                if (s->size() != 4 || (*s)[0] != 2 ||
                    (*s)[1] != static_cast<std::int64_t>(op.params.n_kv_heads) ||
                    (*s)[3] != static_cast<std::int64_t>(op.params.head_dim) || (*s)[2] <= 0) {
                    return make_error(Code::ShapeMismatch, id, id,
                                      "KV 状态形状应为 [2, n_kv_heads, max_ctx, head_dim]");
                }
            }
            return ok_status();
        }
        case OpKind::Residual: {
            if (op.inputs.size() < 2 || op.outputs.size() != 1) {
                return make_error(Code::ShapeMismatch, id, id, "Residual 需要两个输入与一个输出");
            }
            const Shape* a = shape_of(op.inputs[0]);
            const Shape* b = shape_of(op.inputs[1]);
            const Shape* o = shape_of(op.outputs[0]);
            if (a != nullptr && b != nullptr && *a != *b) {
                return make_error(Code::ShapeMismatch, id, id, "Residual 两个输入形状不一致");
            }
            if (a != nullptr && o != nullptr && *a != *o) {
                return make_error(Code::ShapeMismatch, id, id, "Residual 输出形状与输入不一致");
            }
            return ok_status();
        }
        case OpKind::SwiGLU: {
            if (op.inputs.size() < 2 || op.outputs.size() != 1) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "SwiGLU 需要 (gate, up) 两个输入与一个输出");
            }
            const Shape* g = shape_of(op.inputs[0]);
            const Shape* u = shape_of(op.inputs[1]);
            const Shape* o = shape_of(op.outputs[0]);
            if (g != nullptr && u != nullptr && *g != *u) {
                return make_error(Code::ShapeMismatch, id, id, "SwiGLU 的 gate 与 up 形状不一致");
            }
            if (g != nullptr && op.params.n_ff != 0 &&
                last_dim(*g) != static_cast<std::int64_t>(op.params.n_ff)) {
                return make_error(Code::ShapeMismatch, id, id, "SwiGLU 宽度与 n_ff 不一致");
            }
            if (o != nullptr && g != nullptr && *o != *g) {
                return make_error(Code::ShapeMismatch, id, id, "SwiGLU 输出形状与输入不一致");
            }
            if (op.params.chunk_size == 0) {
                return make_error(Code::ShapeMismatch, id, id, "SwiGLU 必须给出 chunk_size");
            }
            if (op.params.chunk_size > kSwigluChunkLimit) {
                return make_error(Code::ShapeMismatch, id, id,
                                  "SwiGLU 的 chunk_size 不得超过 E04 的 2049 上限");
            }
            if (op.params.n_ff != 0) {
                const std::uint32_t expect_chunks =
                    (op.params.n_ff + op.params.chunk_size - 1) / op.params.chunk_size;
                if (op.params.chunk_count != expect_chunks) {
                    return make_error(Code::ShapeMismatch, id, id,
                                      "SwiGLU 的 chunk_count 与 n_ff / chunk_size 不一致");
                }
            }
            return ok_status();
        }
        case OpKind::QkvProjection:
        case OpKind::OutputHead:
        case OpKind::QkScaledDotProduct:
        case OpKind::Softmax:
        case OpKind::WeightedSum:
            return make_error(Code::UnsupportedOpKind, id, id,
                              std::string("op kind ") + to_string(op.kind) +
                                  " 按设计 §2.1 不单独成 op");
    }
    return ok_status();
}

}  // namespace

Dtype dtype_from_string(const std::string& name) {
    if (name == "F32") return Dtype::F32;
    if (name == "F16") return Dtype::F16;
    if (name == "BF16") return Dtype::BF16;
    if (name == "Q4_1") return Dtype::Q4_1;
    if (name == "Q8_0") return Dtype::Q8_0;
    if (name == "IQ4_NL") return Dtype::IQ4_NL;
    if (name == "Q4_K") return Dtype::Q4_K;
    if (name == "I32") return Dtype::I32;
    if (name == "U8") return Dtype::U8;
    return Dtype::Unknown;
}

const char* to_string(OpKind kind) {
    switch (kind) {
        case OpKind::EmbeddingLookup: return "EmbeddingLookup";
        case OpKind::RmsNorm: return "RmsNorm";
        case OpKind::QkvProjection: return "QkvProjection";
        case OpKind::Gemv: return "Gemv";
        case OpKind::Gemm: return "Gemm";
        case OpKind::RoPE: return "RoPE";
        case OpKind::QkScaledDotProduct: return "QkScaledDotProduct";
        case OpKind::Softmax: return "Softmax";
        case OpKind::WeightedSum: return "WeightedSum";
        case OpKind::Attention: return "Attention";
        case OpKind::Residual: return "Residual";
        case OpKind::SwiGLU: return "SwiGLU";
        case OpKind::OutputHead: return "OutputHead";
    }
    return "Unknown";
}

const char* to_string(Phase phase) {
    return phase == Phase::Prefill ? "prefill" : "decode";
}

const char* to_string(Code code) {
    switch (code) {
        case Code::Ok: return "OK";
        case Code::InvalidSpec: return "INVALID_SPEC";
        case Code::MissingTensor: return "MISSING_TENSOR";
        case Code::DuplicateTensor: return "DUPLICATE_TENSOR";
        case Code::DuplicateOpId: return "DUPLICATE_OP_ID";
        case Code::DuplicateStateWrite: return "DUPLICATE_STATE_WRITE";
        case Code::UndefinedInput: return "UNDEFINED_INPUT";
        case Code::ShapeMismatch: return "SHAPE_MISMATCH";
        case Code::CycleDetected: return "CYCLE_DETECTED";
        case Code::UnsupportedOpKind: return "UNSUPPORTED_OP_KIND";
    }
    return "UNKNOWN";
}

// ---------------------------------------------------------------------------
// 校验
// ---------------------------------------------------------------------------

Status validate_ir(Ir* ir) {
    if (ir == nullptr) {
        return make_error(Code::InvalidSpec, "", "", "ir 指针为空");
    }

    // 1) op ID 唯一。
    std::unordered_map<std::string, std::size_t> op_by_id;
    for (std::size_t i = 0; i < ir->ops.size(); ++i) {
        if (!op_by_id.emplace(ir->ops[i].id, i).second) {
            return make_error(Code::DuplicateOpId, ir->ops[i].id, ir->ops[i].id,
                              "两个 op 使用了同一个 ID");
        }
    }

    // 2) 产出表：两个 op 产出同名张量即冲突。状态张量单独记（可与全局表共存：
    //    KV 是 Plan 声明的长生命周期缓冲，见设计 §6.3）。
    std::unordered_map<std::string, std::size_t> producer;
    std::unordered_map<std::string, std::size_t> state_writer;
    for (std::size_t i = 0; i < ir->ops.size(); ++i) {
        for (const TensorRef& out : ir->ops[i].outputs) {
            if (!producer.emplace(out.name, i).second) {
                return make_error(Code::DuplicateTensor, out.name, ir->ops[i].id,
                                  "两个 op 产出了同名张量");
            }
        }
        for (const TensorRef& st : ir->ops[i].states) {
            if (!state_writer.emplace(st.name, i).second) {
                return make_error(Code::DuplicateStateWrite, st.name, ir->ops[i].id,
                                  "两个 op 写了同一个状态张量");
            }
        }
    }

    // 3) op 产出的张量不能与全局张量表里的外部张量重名。
    for (const auto& entry : ir->tensors) {
        if (producer.count(entry.first) != 0) {
            return make_error(Code::DuplicateTensor, entry.first, "",
                              "张量表与 op 产出的张量重名");
        }
    }

    // 4) 未定义输入：读的张量既不在全局张量表、也没有 op 产出。
    for (const Op& op : ir->ops) {
        for (const TensorRef& in : op.inputs) {
            if (ir->tensors.count(in.name) != 0) continue;
            if (producer.count(in.name) == 0) {
                return make_error(Code::UndefinedInput, in.name, op.id,
                                  "读取了全局张量表里不存在的张量");
            }
        }
    }

    // 5) 形状一致性。
    std::unordered_map<std::string, Shape> lookup;
    for (const auto& entry : ir->tensors) lookup.emplace(entry.first, entry.second.shape);
    for (const Op& op : ir->ops) {
        for (const TensorRef& out : op.outputs) lookup[out.name] = out.shape;
        for (const TensorRef& st : op.states) lookup[st.name] = st.shape;
    }
    for (const Op& op : ir->ops) {
        Status s = check_op_shapes(op, lookup);
        if (!s.ok()) return s;
    }

    // 6) 依赖边：消费张量的 op 依赖产出该张量的 op。
    const std::size_t n = ir->ops.size();
    std::vector<std::vector<std::size_t>> adj(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (const TensorRef& in : ir->ops[i].inputs) {
            auto it = producer.find(in.name);
            if (it == producer.end()) continue;
            if (it->second == i) {
                return make_error(Code::CycleDetected, ir->ops[i].id, ir->ops[i].id,
                                  "op 的输入来自自身，构成自环");
            }
            adj[it->second].push_back(i);
        }
    }

    // 6b) 状态写 op 的顺序约束（设计 §2.2「有副作用操作不得被误删、跨序或重复
    //     执行」）：带 states 的 op 之间按给定次序串成链，重排时不会跨过彼此。
    {
        std::size_t prev = ir->ops.size();
        for (std::size_t i = 0; i < ir->ops.size(); ++i) {
            if (ir->ops[i].states.empty()) continue;
            if (prev != ir->ops.size()) adj[prev].push_back(i);
            prev = i;
        }
    }

    // 7) 环检测：Tarjan 求强连通分量，规模 > 1 的分量即为环；报告环中 ID 最小的 op。
    {
        std::vector<int> index(n, -1);
        std::vector<int> low(n, 0);
        std::vector<bool> on_stack(n, false);
        std::vector<std::size_t> stack;
        int counter = 0;
        std::vector<std::vector<std::size_t>> components;
        std::function<void(std::size_t)> strong = [&](std::size_t v) {
            index[v] = counter;
            low[v] = counter;
            ++counter;
            stack.push_back(v);
            on_stack[v] = true;
            for (std::size_t w : adj[v]) {
                if (index[w] == -1) {
                    strong(w);
                    low[v] = std::min(low[v], low[w]);
                } else if (on_stack[w]) {
                    low[v] = std::min(low[v], index[w]);
                }
            }
            if (low[v] == index[v]) {
                components.emplace_back();
                while (true) {
                    std::size_t w = stack.back();
                    stack.pop_back();
                    on_stack[w] = false;
                    components.back().push_back(w);
                    if (w == v) break;
                }
            }
        };
        for (std::size_t v = 0; v < n; ++v) {
            if (index[v] == -1) strong(v);
        }
        // 每个环取环内字典序最小的 ID；多个环之间再取字典序最小的一个环，
        // 报告它的最小 ID（设计 §2.3「object = 环中 ID 最小的节点」）。
        std::string best;
        for (const std::vector<std::size_t>& comp : components) {
            if (comp.size() < 2) continue;
            std::string smallest;
            for (std::size_t idx : comp) {
                const std::string& id = ir->ops[idx].id;
                if (smallest.empty() || id < smallest) smallest = id;
            }
            if (best.empty() || smallest < best) best = smallest;
        }
        if (!best.empty()) {
            return make_error(Code::CycleDetected, best, best, "依赖图存在环，环中最小 ID 如上");
        }
    }

    // 8) 拓扑排序（Kahn），同入度时按 op ID 字典序取最小 → 同一张图必得同一顺序。
    std::vector<std::size_t> indegree(n, 0);
    for (std::size_t v = 0; v < n; ++v) {
        for (std::size_t w : adj[v]) ++indegree[w];
    }
    std::set<std::pair<std::string, std::size_t>> ready;
    for (std::size_t v = 0; v < n; ++v) {
        if (indegree[v] == 0) ready.emplace(ir->ops[v].id, v);
    }
    std::vector<std::size_t> order;
    order.reserve(n);
    while (!ready.empty()) {
        std::size_t v = ready.begin()->second;
        ready.erase(ready.begin());
        order.push_back(v);
        for (std::size_t w : adj[v]) {
            if (--indegree[w] == 0) ready.emplace(ir->ops[w].id, w);
        }
    }
    if (order.size() != n) {
        std::string smallest;
        for (std::size_t v = 0; v < n; ++v) {
            if (std::find(order.begin(), order.end(), v) != order.end()) continue;
            const std::string& id = ir->ops[v].id;
            if (smallest.empty() || id < smallest) smallest = id;
        }
        return make_error(Code::CycleDetected, smallest, smallest, "依赖图无法排出拓扑序");
    }
    std::vector<Op> sorted;
    sorted.reserve(n);
    for (std::size_t v : order) sorted.push_back(ir->ops[v]);
    ir->ops = std::move(sorted);
    return ok_status();
}

// ---------------------------------------------------------------------------
// 构图
// ---------------------------------------------------------------------------

namespace {

// 构图器：持有 spec、phase 与全局张量表。
class Builder {
public:
    Builder(const Spec& spec, Phase phase, Ir* out) : spec_(spec), phase_(phase), ir_(out) {}

    Status run();

private:
    const Spec& spec_;
    Phase phase_;
    Ir* ir_;

    const TensorSpec* find_tensor(const std::string& name) const {
        for (const TensorSpec& t : spec_.tensors) {
            if (t.name == name) return &t;
        }
        return nullptr;
    }

    // 造一个权重引用（Role::Input）。
    Status weight_ref(const std::string& name, const std::string& op_id, TensorRef* out);

    // spec 里该权重张量的 GGUF 类型名（找不到返回空串）。
    std::string weight_type_of(const std::string& name) const {
        const TensorSpec* t = find_tensor(name);
        return t == nullptr ? std::string() : t->type;
    }

    // 登记一个外部张量（权重 / token id / KV 状态）到全局张量表。
    void declare_external(const TensorRef& ref);

    Status add_op(Op op);

    Status build_embedding();
    Status build_layer(int il);
    Status build_tail();

    const KvSpec& kv() const { return spec_.kv; }
    const char* proj_suffix() const {
        return phase_ == Phase::Prefill ? "gemm" : "gemv";
    }
    OpKind proj_kind() const { return phase_ == Phase::Prefill ? OpKind::Gemm : OpKind::Gemv; }
};

Status Builder::weight_ref(const std::string& name, const std::string& op_id, TensorRef* out) {
    const TensorSpec* t = find_tensor(name);
    if (t == nullptr) {
        return make_error(Code::MissingTensor, name, op_id, "spec 里缺少权重张量");
    }
    TensorRef ref;
    ref.name = name;
    ref.role = Role::Input;
    ref.dtype = dtype_from_string(t->type);
    ref.shape = t->dims;
    *out = ref;
    return ok_status();
}

void Builder::declare_external(const TensorRef& ref) {
    TensorDecl decl;
    decl.name = ref.name;
    decl.role = ref.role;
    decl.dtype = ref.dtype;
    decl.shape = ref.shape;
    ir_->tensors[ref.name] = decl;
}

Status Builder::add_op(Op op) {
    ir_->ops.push_back(std::move(op));
    return ok_status();
}

Status Builder::run() {
    // spec 层面的基本一致性。
    if (spec_.spec_version != 1) {
        return make_error(Code::InvalidSpec, "spec_version", "",
                          "spec_version 必须是 1，实为 " + std::to_string(spec_.spec_version));
    }
    if (spec_.architecture != "qwen3") {
        return make_error(Code::InvalidSpec, "architecture", "",
                          "F01 只支持 qwen3 架构，实为 " + spec_.architecture);
    }
    const KvSpec& k = spec_.kv;
    if (k.block_count <= 0 || k.embedding_length <= 0 || k.feed_forward_length <= 0 ||
        k.head_count <= 0 || k.head_count_kv <= 0 || k.head_dim <= 0 || k.value_length <= 0 ||
        k.context_length <= 0) {
        return make_error(Code::InvalidSpec, "kv", "", "kv 子表里有非正的超参");
    }
    if (k.head_count % k.head_count_kv != 0) {
        return make_error(Code::InvalidSpec, "head_count", "",
                          "GQA 要求 head_count 能被 head_count_kv 整除");
    }
    if (k.head_count * k.head_dim != k.embedding_length) {
        return make_error(Code::InvalidSpec, "embedding_length", "",
                          "head_count * head_dim 应等于 embedding_length");
    }
    if (k.value_length != k.head_dim) {
        return make_error(Code::InvalidSpec, "value_length", "", "value_length 应等于 head_dim");
    }
    if (k.rms_eps <= 0.0 || k.rope_freq_base <= 0.0) {
        return make_error(Code::InvalidSpec, "kv", "", "rms_eps 与 rope_freq_base 必须为正");
    }

    const TensorSpec* embd = find_tensor("token_embd.weight");
    if (embd == nullptr) {
        return make_error(Code::MissingTensor, "token_embd.weight", "", "spec 里缺少嵌入表");
    }
    if (embd->dims.size() != 2) {
        return make_error(Code::InvalidSpec, "token_embd.weight", "",
                          "嵌入表形状应为 [n_embd, n_vocab]");
    }
    if (embd->dims[0] != k.embedding_length) {
        return make_error(Code::InvalidSpec, "token_embd.weight", "",
                          "嵌入表输入宽与 embedding_length 不一致");
    }
    if (find_tensor("output_norm.weight") == nullptr) {
        return make_error(Code::MissingTensor, "output_norm.weight", "", "spec 里缺少输出归一化权重");
    }

    ir_->phase = phase_;
    ir_->n_layers = k.block_count;
    ir_->model_label = spec_.model_label;
    ir_->architecture = spec_.architecture;

    // 外部常量权重进全局张量表（激活张量不在表里——它们由 op 产出）。
    for (const TensorSpec& t : spec_.tensors) {
        TensorRef ref;
        ref.name = t.name;
        ref.role = Role::Input;
        ref.dtype = dtype_from_string(t.type);
        ref.shape = t.dims;
        declare_external(ref);
    }
    {
        TensorRef ids;
        ids.name = "token_ids";
        ids.role = Role::Input;
        ids.dtype = Dtype::I32;
        ids.shape = Shape{1};
        declare_external(ids);
    }

    Status s = build_embedding();
    if (!s.ok()) return s;
    for (int il = 0; il < k.block_count; ++il) {
        s = build_layer(il);
        if (!s.ok()) return s;
    }
    s = build_tail();
    if (!s.ok()) return s;
    return validate_ir(ir_);
}

Status Builder::build_embedding() {
    const KvSpec& k = kv();
    Op op;
    op.id = "op.global.embedding";
    op.kind = OpKind::EmbeddingLookup;
    TensorRef ids;
    ids.name = "token_ids";
    ids.role = Role::Input;
    ids.dtype = Dtype::I32;
    ids.shape = Shape{1};
    TensorRef w;
    Status s = weight_ref("token_embd.weight", op.id, &w);
    if (!s.ok()) return s;
    op.inputs.push_back(ids);
    op.inputs.push_back(w);
    TensorRef out = activation("global.embed", Dtype::F32, k.embedding_length);
    op.outputs.push_back(out);
    op.params.n_in = static_cast<std::uint32_t>(k.embedding_length);
    op.params.weight_name = w.name;
    op.params.weight_type = weight_type_of("token_embd.weight");
    return add_op(std::move(op));
}

Status Builder::build_tail() {
    const KvSpec& k = kv();
    const std::string last = "layer." + std::to_string(k.block_count - 1) + ".";

    // op.global.final_norm
    {
        Op op;
        op.id = "op.global.final_norm";
        op.kind = OpKind::RmsNorm;
        TensorRef x = activation(last + "hidden_out", Dtype::F32, k.embedding_length);
        TensorRef w;
        Status s = weight_ref("output_norm.weight", op.id, &w);
        if (!s.ok()) return s;
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out = activation("global.final_norm", Dtype::F32, k.embedding_length);
        op.outputs.push_back(out);
        op.params.eps = static_cast<float>(k.rms_eps);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(w.name);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    // op.global.output_head：tied embedding（无 output.weight，用 token_embd）。
    {
        Op op;
        op.id = "op.global.output_head." + std::string(proj_suffix());
        op.kind = proj_kind();
        TensorRef x = activation("global.final_norm", Dtype::F32, k.embedding_length);
        TensorRef w;
        Status s = weight_ref("token_embd.weight", op.id, &w);
        if (!s.ok()) return s;
        if (w.shape.size() != 2) {
            return make_error(Code::ShapeMismatch, op.id, op.id, "输出头权重应为 [in, out] 两维");
        }
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out = activation("global.logits", Dtype::F32, w.shape[1]);
        op.outputs.push_back(out);
        op.params.n_in = static_cast<std::uint32_t>(w.shape[0]);
        op.params.n_out = static_cast<std::uint32_t>(w.shape[1]);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(w.name);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }
    return ok_status();
}

Status Builder::build_layer(int il) {
    const KvSpec& k = kv();
    const std::int64_t n_embd = k.embedding_length;
    const std::int64_t n_ff = k.feed_forward_length;
    const std::int64_t q_width = static_cast<std::int64_t>(k.head_count) * k.head_dim;
    const std::int64_t kv_width = static_cast<std::int64_t>(k.head_count_kv) * k.head_dim;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::string t = "layer." + std::to_string(il) + ".";
    // 本层的输入隐藏态：第 0 层来自 embedding，其余来自上一层的残差输出。
    const std::string hidden_in =
        (il == 0) ? std::string("global.embed")
                  : ("layer." + std::to_string(il - 1) + ".hidden_out");

    auto weight = [&](const std::string& name, const std::string& op_id, TensorRef* out) -> Status {
        return weight_ref(p + name, op_id, out);
    };

    // op.{il}.attn_norm
    {
        Op op;
        op.id = "op." + std::to_string(il) + ".attn_norm";
        op.kind = OpKind::RmsNorm;
        TensorRef x = activation(hidden_in, Dtype::F32, n_embd);
        TensorRef w;
        Status s = weight("attn_norm.weight", op.id, &w);
        if (!s.ok()) return s;
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out = activation(t + "norm", Dtype::F32, n_embd);
        op.outputs.push_back(out);
        op.params.eps = static_cast<float>(k.rms_eps);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(w.name);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    // op.{il}.attn_{q,k,v}.{gemm|gemv}
    auto projection = [&](const char* suffix, const char* weight_name, std::int64_t n_out,
                          const std::string& out_name) -> Status {
        Op op;
        op.id = "op." + std::to_string(il) + "." + suffix + "." + proj_suffix();
        op.kind = proj_kind();
        TensorRef x = activation(t + "norm", Dtype::F32, n_embd);
        TensorRef w;
        Status s = weight(weight_name, op.id, &w);
        if (!s.ok()) return s;
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out = activation(out_name, Dtype::F32, n_out);
        op.outputs.push_back(out);
        op.params.n_in = static_cast<std::uint32_t>(n_embd);
        op.params.n_out = static_cast<std::uint32_t>(n_out);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(w.name);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
        return ok_status();
    };
    Status s = projection("attn_q", "attn_q.weight", q_width, t + "q");
    if (!s.ok()) return s;
    s = projection("attn_k", "attn_k.weight", kv_width, t + "k");
    if (!s.ok()) return s;
    s = projection("attn_v", "attn_v.weight", kv_width, t + "v");
    if (!s.ok()) return s;

    // op.{il}.attn_q_norm / attn_k_norm：按头 RMSNorm，权重 [head_dim] 按头广播。
    auto head_norm = [&](const char* suffix, const char* weight_name, std::uint32_t n_heads,
                         const std::string& in_name, const std::string& out_name) -> Status {
        Op op;
        op.id = "op." + std::to_string(il) + "." + suffix;
        op.kind = OpKind::RmsNorm;
        TensorRef x =
            activation(in_name, Dtype::F32, static_cast<std::int64_t>(n_heads) * k.head_dim);
        TensorRef w;
        Status st = weight(weight_name, op.id, &w);
        if (!st.ok()) return st;
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out =
            activation(out_name, Dtype::F32, static_cast<std::int64_t>(n_heads) * k.head_dim);
        op.outputs.push_back(out);
        op.params.eps = static_cast<float>(k.rms_eps);
        op.params.per_head = true;
        op.params.n_heads = n_heads;
        op.params.head_dim = static_cast<std::uint32_t>(k.head_dim);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(w.name);
        st = add_op(std::move(op));
        if (!st.ok()) return st;
        return ok_status();
    };
    s = head_norm("attn_q_norm", "attn_q_norm.weight",
                  static_cast<std::uint32_t>(k.head_count), t + "q", t + "q_norm");
    if (!s.ok()) return s;
    s = head_norm("attn_k_norm", "attn_k_norm.weight",
                  static_cast<std::uint32_t>(k.head_count_kv), t + "k", t + "k_norm");
    if (!s.ok()) return s;

    // op.{il}.rope.{q,k}：全 64 维 NEOX（qwen3 无 rope sections 键，设计 §14.2）。
    auto rope = [&](const char* suffix, std::uint32_t n_heads, const std::string& in_name,
                    const std::string& out_name) -> Status {
        Op op;
        op.id = "op." + std::to_string(il) + ".rope." + suffix;
        op.kind = OpKind::RoPE;
        TensorRef x =
            activation(in_name, Dtype::F32, static_cast<std::int64_t>(n_heads) * k.head_dim);
        TensorRef out =
            activation(out_name, Dtype::F32, static_cast<std::int64_t>(n_heads) * k.head_dim);
        op.inputs.push_back(x);
        op.outputs.push_back(out);
        op.params.n_heads = n_heads;
        op.params.head_dim = static_cast<std::uint32_t>(k.head_dim);
        op.params.n_dims_rot = static_cast<std::uint32_t>(k.head_dim);
        op.params.freq_base = k.rope_freq_base;
        op.params.rope_sections = k.rope_sections;
        Status st = add_op(std::move(op));
        if (!st.ok()) return st;
        return ok_status();
    };
    s = rope("q", static_cast<std::uint32_t>(k.head_count), t + "q_norm", t + "q_rope");
    if (!s.ok()) return s;
    s = rope("k", static_cast<std::uint32_t>(k.head_count_kv), t + "k_norm", t + "k_rope");
    if (!s.ok()) return s;

    // op.{il}.attention：融合因果注意力（prefill 整块 / decode 单步，设计 §6.2/§6.4）。
    {
        Op op;
        op.id = "op." + std::to_string(il) + ".attention";
        op.kind = OpKind::Attention;
        TensorRef q = activation(t + "q_rope", Dtype::F32, q_width);
        TensorRef kk = activation(t + "k_rope", Dtype::F32, kv_width);
        TensorRef v = activation(t + "v", Dtype::F32, kv_width);
        op.inputs.push_back(q);
        op.inputs.push_back(kk);
        op.inputs.push_back(v);
        TensorRef out = activation(t + "attn_out", Dtype::F32, q_width);
        op.outputs.push_back(out);
        TensorRef kv;
        kv.name = "kv.layer." + std::to_string(il);
        kv.role = Role::State;
        kv.dtype = Dtype::F32;
        kv.shape = Shape{2, k.head_count_kv, k.context_length, k.head_dim};
        op.states.push_back(kv);
        op.params.n_heads = static_cast<std::uint32_t>(k.head_count);
        op.params.n_kv_heads = static_cast<std::uint32_t>(k.head_count_kv);
        op.params.head_dim = static_cast<std::uint32_t>(k.head_dim);
        op.params.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(k.head_dim)));
        op.params.phase = phase_;
        declare_external(kv);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    // op.{il}.attn_output.{gemm|gemv}
    {
        Op op;
        op.id = "op." + std::to_string(il) + ".attn_output." + proj_suffix();
        op.kind = proj_kind();
        TensorRef x = activation(t + "attn_out", Dtype::F32, q_width);
        TensorRef w;
        s = weight("attn_output.weight", op.id, &w);
        if (!s.ok()) return s;
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out = activation(t + "attn_proj", Dtype::F32, n_embd);
        op.outputs.push_back(out);
        op.params.n_in = static_cast<std::uint32_t>(q_width);
        op.params.n_out = static_cast<std::uint32_t>(n_embd);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(w.name);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    // op.{il}.residual.attn
    {
        Op op;
        op.id = "op." + std::to_string(il) + ".residual.attn";
        op.kind = OpKind::Residual;
        TensorRef a = activation(hidden_in, Dtype::F32, n_embd);
        TensorRef b = activation(t + "attn_proj", Dtype::F32, n_embd);
        TensorRef out = activation(t + "hidden_attn", Dtype::F32, n_embd);
        op.inputs.push_back(a);
        op.inputs.push_back(b);
        op.outputs.push_back(out);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    // op.{il}.ffn_norm
    {
        Op op;
        op.id = "op." + std::to_string(il) + ".ffn_norm";
        op.kind = OpKind::RmsNorm;
        TensorRef x = activation(t + "hidden_attn", Dtype::F32, n_embd);
        TensorRef w;
        s = weight("ffn_norm.weight", op.id, &w);
        if (!s.ok()) return s;
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out = activation(t + "ffn_in", Dtype::F32, n_embd);
        op.outputs.push_back(out);
        op.params.eps = static_cast<float>(k.rms_eps);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(w.name);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    // op.{il}.ffn_{gate,up}.{gemm|gemv}
    auto ffn_proj = [&](const char* suffix, const char* weight_name,
                        const std::string& out_name) -> Status {
        Op op;
        op.id = "op." + std::to_string(il) + "." + suffix + "." + proj_suffix();
        op.kind = proj_kind();
        TensorRef x = activation(t + "ffn_in", Dtype::F32, n_embd);
        TensorRef w;
        Status st = weight(weight_name, op.id, &w);
        if (!st.ok()) return st;
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out = activation(out_name, Dtype::F32, n_ff);
        op.outputs.push_back(out);
        op.params.n_in = static_cast<std::uint32_t>(n_embd);
        op.params.n_out = static_cast<std::uint32_t>(n_ff);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(p + weight_name);
        st = add_op(std::move(op));
        if (!st.ok()) return st;
        return ok_status();
    };
    s = ffn_proj("ffn_gate", "ffn_gate.weight", t + "gate");
    if (!s.ok()) return s;
    s = ffn_proj("ffn_up", "ffn_up.weight", t + "up");
    if (!s.ok()) return s;

    // op.{il}.swiglu：n_ff=2560 超 E04 上限，engine 层按设计 §7.1.1 分两块。
    {
        Op op;
        op.id = "op." + std::to_string(il) + ".swiglu";
        op.kind = OpKind::SwiGLU;
        TensorRef g = activation(t + "gate", Dtype::F32, n_ff);
        TensorRef u = activation(t + "up", Dtype::F32, n_ff);
        TensorRef out = activation(t + "act", Dtype::F32, n_ff);
        op.inputs.push_back(g);
        op.inputs.push_back(u);
        op.outputs.push_back(out);
        op.params.n_ff = static_cast<std::uint32_t>(n_ff);
        op.params.chunk_size = kSwigluChunkLimit;
        op.params.chunk_count =
            static_cast<std::uint32_t>((n_ff + kSwigluChunkLimit - 1) / kSwigluChunkLimit);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    // op.{il}.ffn_down.{gemm|gemv}
    {
        Op op;
        op.id = "op." + std::to_string(il) + ".ffn_down." + proj_suffix();
        op.kind = proj_kind();
        TensorRef x = activation(t + "act", Dtype::F32, n_ff);
        TensorRef w;
        s = weight("ffn_down.weight", op.id, &w);
        if (!s.ok()) return s;
        op.inputs.push_back(x);
        op.inputs.push_back(w);
        TensorRef out = activation(t + "ffn_proj", Dtype::F32, n_embd);
        op.outputs.push_back(out);
        op.params.n_in = static_cast<std::uint32_t>(n_ff);
        op.params.n_out = static_cast<std::uint32_t>(n_embd);
        op.params.weight_name = w.name;
        op.params.weight_type = weight_type_of(w.name);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    // op.{il}.residual.ffn
    {
        Op op;
        op.id = "op." + std::to_string(il) + ".residual.ffn";
        op.kind = OpKind::Residual;
        TensorRef a = activation(t + "hidden_attn", Dtype::F32, n_embd);
        TensorRef b = activation(t + "ffn_proj", Dtype::F32, n_embd);
        TensorRef out = activation(t + "hidden_out", Dtype::F32, n_embd);
        op.inputs.push_back(a);
        op.inputs.push_back(b);
        op.outputs.push_back(out);
        s = add_op(std::move(op));
        if (!s.ok()) return s;
    }

    return ok_status();
}

}  // namespace

Status build_ir(const Spec& spec, Phase phase, Ir* out) {
    if (out == nullptr) {
        return make_error(Code::InvalidSpec, "", "", "ir 输出指针为空");
    }
    *out = Ir{};
    Builder builder(spec, phase, out);
    return builder.run();
}

}  // namespace ir
}  // namespace compiler
