// compiler/planner.cpp —— F 阶段编译层的临时区生存期与缓冲分配实现
// （卡 F02.planner.01，设计 F-engine.md v2.3 §3）。
//
// 纯 C++20，不依赖 runtime/ 与 Metal；只做编译期字节布局计算。
#include "planner.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace compiler {
namespace planner {

namespace {

Status make_error(Code code, std::string object, std::string op_id, std::string message) {
    Status s;
    s.code = code;
    s.object = std::move(object);
    s.op_id = std::move(op_id);
    s.message = std::move(message);
    return s;
}

bool is_power_of_two(std::uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }

// 对齐（带溢出检查）：value=0 得 0；alignment 必须是 2 的幂。
bool checked_align_up(std::uint64_t value, std::uint64_t alignment, std::uint64_t* out) {
    if (alignment == 0) return false;
    if (value == 0) {
        *out = 0;
        return true;
    }
    const std::uint64_t q = (value - 1) / alignment;
    if (q == std::numeric_limits<std::uint64_t>::max()) return false;
    const std::uint64_t n = q + 1;
    if (n > std::numeric_limits<std::uint64_t>::max() / alignment) return false;
    *out = n * alignment;
    return true;
}

// Scratch / State 张量允许的元素类型与字节数。量化类型不是激活张量，拒收。
std::uint64_t dtype_bytes(ir::Dtype dtype) {
    switch (dtype) {
        case ir::Dtype::F32:
        case ir::Dtype::I32:
            return 4;
        case ir::Dtype::F16:
        case ir::Dtype::BF16:
            return 2;
        case ir::Dtype::U8:
            return 1;
        default:
            return 0;
    }
}

// 张量字节数 = 元素数 × dtype 字节；形状为空、维度非正、类型不支持或溢出
// 都返回 false（调用方报 InvalidIr）。
bool tensor_bytes(const ir::Shape& shape, ir::Dtype dtype, std::uint64_t* out) {
    const std::uint64_t elem = dtype_bytes(dtype);
    if (elem == 0 || shape.empty()) return false;
    std::uint64_t count = 1;
    for (std::int64_t d : shape) {
        if (d <= 0) return false;
        const std::uint64_t ud = static_cast<std::uint64_t>(d);
        if (count > std::numeric_limits<std::uint64_t>::max() / ud) return false;
        count *= ud;
    }
    if (count > std::numeric_limits<std::uint64_t>::max() / elem) return false;
    *out = count * elem;
    return true;
}

// 一个 Scratch 张量的生存期原始数据（按张量名排序，确定性）。
struct Liveness {
    std::string tensor;
    std::string writer_op;
    int writer_index = -1;  // = birth_op
    int death_op = -1;
    ir::Dtype dtype = ir::Dtype::F32;
    ir::Shape shape;
    std::uint64_t bytes = 0;
};

// 收集 IR 里所有 Scratch 张量并算生存期（设计 §3.1）：
//   birth_op = 产出它的 op 下标；death_op = 最后一个读它的 op 下标（含），
//   没有消费者时 death_op = birth_op。
// 同一 Scratch 张量被两个 op 写 → OverlappingWrite（object=张量名，op_id=后一个写者）。
Status compute_liveness(const ir::Ir& ir, std::vector<Liveness>* out) {
    std::set<std::string> names;
    for (const ir::Op& op : ir.ops) {
        for (const ir::TensorRef& r : op.outputs) {
            if (r.role == ir::Role::Scratch) names.insert(r.name);
        }
        for (const ir::TensorRef& r : op.inputs) {
            if (r.role == ir::Role::Scratch) names.insert(r.name);
        }
        for (const ir::TensorRef& r : op.states) {
            if (r.role == ir::Role::Scratch) names.insert(r.name);
        }
    }
    for (const auto& entry : ir.tensors) {
        if (entry.second.role == ir::Role::Scratch) names.insert(entry.first);
    }

    std::map<std::string, Liveness> table;
    for (std::size_t i = 0; i < ir.ops.size(); ++i) {
        const ir::Op& op = ir.ops[i];
        for (const ir::TensorRef& ref : op.outputs) {
            if (names.count(ref.name) == 0) continue;
            auto it = table.find(ref.name);
            if (it != table.end()) {
                if (it->second.writer_index == static_cast<int>(i)) {
                    return make_error(Code::InvalidIr, ref.name, op.id,
                                      "同一个 op 重复输出同名 Scratch 张量");
                }
                return make_error(Code::OverlappingWrite, ref.name, op.id,
                                  "Scratch 张量被两个 op 写入（前一个写者 " + it->second.writer_op +
                                      "），构成重叠写");
            }
            Liveness lv;
            lv.tensor = ref.name;
            lv.writer_op = op.id;
            lv.writer_index = static_cast<int>(i);
            lv.death_op = static_cast<int>(i);
            lv.dtype = ref.dtype;
            lv.shape = ref.shape;
            table.emplace(ref.name, std::move(lv));
        }
    }

    // 消费者的最大下标（拓扑序里 op 只读在它之前产出的张量；这里按名字匹配）。
    for (std::size_t i = 0; i < ir.ops.size(); ++i) {
        const ir::Op& op = ir.ops[i];
        for (const ir::TensorRef& ref : op.inputs) {
            auto it = table.find(ref.name);
            if (it == table.end()) continue;
            it->second.death_op = std::max(it->second.death_op, static_cast<int>(i));
        }
    }

    for (const std::string& name : names) {
        if (table.count(name) == 0) {
            return make_error(Code::InvalidIr, name, "",
                              "Scratch 张量没有产出 op（无法确定生存期起点）");
        }
    }

    out->clear();
    out->reserve(table.size());
    for (auto& entry : table) {
        Liveness& lv = entry.second;
        if (!tensor_bytes(lv.shape, lv.dtype, &lv.bytes)) {
            return make_error(Code::InvalidIr, lv.tensor, lv.writer_op,
                              "Scratch 张量的形状或 dtype 非法（要求非空形状、正维度、"
                              "F32/F16/BF16/I32/U8）");
        }
        out->push_back(std::move(lv));
    }
    return Status{};
}

// 收集 State 张量（KV）：来自 op.states 与全局张量表里 Role=State 的条目；
// 每个 State 张量最多一个写者，不复用（设计 §3.3）。
Status collect_states(const ir::Ir& ir, std::vector<StateAlloc>* out) {
    std::map<std::string, StateAlloc> table;
    for (std::size_t i = 0; i < ir.ops.size(); ++i) {
        const ir::Op& op = ir.ops[i];
        for (const ir::TensorRef& st : op.states) {
            if (st.role != ir::Role::State) continue;
            auto it = table.find(st.name);
            if (it != table.end()) {
                return make_error(Code::InvalidIr, st.name, op.id,
                                  "State 张量被多个 op 写入（前一个写者 " + it->second.writer_op +
                                      "）");
            }
            StateAlloc a;
            a.tensor = st.name;
            a.writer_op = op.id;
            a.writer_index = static_cast<int>(i);
            a.dtype = st.dtype;
            a.shape = st.shape;
            table.emplace(st.name, std::move(a));
        }
    }
    for (const auto& entry : ir.tensors) {
        if (entry.second.role != ir::Role::State) continue;
        if (table.count(entry.first) != 0) continue;
        StateAlloc a;
        a.tensor = entry.first;
        a.dtype = entry.second.dtype;
        a.shape = entry.second.shape;
        table.emplace(entry.first, std::move(a));
    }

    out->clear();
    out->reserve(table.size());
    for (auto& entry : table) {
        StateAlloc& a = entry.second;
        if (!tensor_bytes(a.shape, a.dtype, &a.bytes)) {
            return make_error(Code::InvalidIr, a.tensor, a.writer_op,
                              "State 张量的形状或 dtype 非法");
        }
        out->push_back(std::move(a));
    }
    // 按 (writer_index, 张量名) 排序：KV 层按层序排（无写者的排最后）。
    std::sort(out->begin(), out->end(), [](const StateAlloc& a, const StateAlloc& b) {
        const int ai = a.writer_index < 0 ? std::numeric_limits<int>::max() : a.writer_index;
        const int bi = b.writer_index < 0 ? std::numeric_limits<int>::max() : b.writer_index;
        if (ai != bi) return ai < bi;
        return a.tensor < b.tensor;
    });
    return Status{};
}

}  // namespace

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    if (alignment == 0 || value == 0) return value;
    return ((value - 1) / alignment + 1) * alignment;
}

const char* to_string(Code code) {
    switch (code) {
        case Code::Ok: return "OK";
        case Code::InvalidIr: return "INVALID_IR";
        case Code::OverlappingWrite: return "OVERLAPPING_WRITE";
    }
    return "UNKNOWN";
}

Status plan(const ir::Ir& ir, Plan* out, const Options& options) {
    if (out == nullptr) {
        return make_error(Code::InvalidIr, "plan", "", "输出指针为空");
    }
    *out = Plan{};
    if (!is_power_of_two(options.alignment)) {
        return make_error(Code::InvalidIr, "alignment", "",
                          "对齐值必须是 2 的幂且非 0（默认 4096）");
    }

    std::vector<Liveness> live;
    Status s = compute_liveness(ir, &live);
    if (!s.ok()) return s;

    std::vector<StateAlloc> states;
    s = collect_states(ir, &states);
    if (!s.ok()) return s;

    Plan result;
    result.alignment = options.alignment;
    result.reuse = options.reuse;

    // 按 (birth_op, death_op, 张量名) 排序：同一输入必得同一分配顺序。
    std::sort(live.begin(), live.end(), [](const Liveness& a, const Liveness& b) {
        if (a.writer_index != b.writer_index) return a.writer_index < b.writer_index;
        if (a.death_op != b.death_op) return a.death_op < b.death_op;
        return a.tensor < b.tensor;
    });

    // 区间图着色（首次适配）：按 birth 升序遍历，找编号最小且已释放的槽位
    // （槽内最大 death < 本次 birth，闭区间不重叠才可共用）。reuse=false 时
    // 每个张量独占一个新槽位（禁止复用版本，设计 §3.4）。
    // 复杂度（N2）：选槽线性扫描已有槽位，单张量 O(S)、全图 O(n·S)，最坏
    // （禁止复用）O(n²)。当前规模 n=479、S=5，开销可忽略；这是刻意保留的
    // 简单实现，不是缺陷，本卡不做优先队列等优化。
    struct OpenSlot {
        int max_death = -1;
        std::uint64_t bytes = 0;  // 槽位容量 = max(成员 slot_bytes)
    };
    std::vector<OpenSlot> open;
    result.scratch.reserve(live.size());
    for (const Liveness& lv : live) {
        ScratchAlloc a;
        a.tensor = lv.tensor;
        a.writer_op = lv.writer_op;
        a.writer_index = lv.writer_index;
        a.birth_op = lv.writer_index;
        a.death_op = lv.death_op;
        a.bytes = lv.bytes;
        if (!checked_align_up(lv.bytes, options.alignment, &a.slot_bytes) ||
            a.slot_bytes == 0) {
            return make_error(Code::InvalidIr, lv.tensor, lv.writer_op,
                              "Scratch 张量对齐后大小溢出或为 0");
        }
        int chosen = -1;
        if (options.reuse) {
            for (std::size_t k = 0; k < open.size(); ++k) {
                if (open[k].max_death < a.birth_op) {
                    chosen = static_cast<int>(k);
                    break;
                }
            }
        }
        if (chosen < 0) {
            chosen = static_cast<int>(open.size());
            OpenSlot slot;
            slot.max_death = a.death_op;
            slot.bytes = a.slot_bytes;
            open.push_back(slot);
        } else {
            open[static_cast<std::size_t>(chosen)].max_death =
                std::max(open[static_cast<std::size_t>(chosen)].max_death, a.death_op);
            open[static_cast<std::size_t>(chosen)].bytes =
                std::max(open[static_cast<std::size_t>(chosen)].bytes, a.slot_bytes);
        }
        a.slot = chosen;
        result.scratch.push_back(std::move(a));
    }

    // 槽位偏移：offset = align_up(cursor, alignment)，槽位大小已对齐。
    result.slot_count = static_cast<int>(open.size());
    result.slots.reserve(open.size());
    std::uint64_t cursor = 0;
    for (std::size_t k = 0; k < open.size(); ++k) {
        Slot slot;
        slot.index = static_cast<int>(k);
        if (!checked_align_up(cursor, options.alignment, &slot.offset)) {
            return make_error(Code::InvalidIr, "scratch", "", "Scratch 区偏移溢出");
        }
        slot.bytes = open[k].bytes;
        if (slot.bytes > std::numeric_limits<std::uint64_t>::max() - slot.offset) {
            return make_error(Code::InvalidIr, "scratch", "", "Scratch 区总字节溢出");
        }
        cursor = slot.offset + slot.bytes;
        if (!checked_align_up(cursor, options.alignment, &cursor)) {
            return make_error(Code::InvalidIr, "scratch", "", "Scratch 区总字节溢出");
        }
        result.slots.push_back(std::move(slot));
    }
    result.scratch_bytes = cursor;
    for (ScratchAlloc& a : result.scratch) {
        result.slots[static_cast<std::size_t>(a.slot)].tensors.push_back(a.tensor);
        a.offset = result.slots[static_cast<std::size_t>(a.slot)].offset;
    }

    // State（KV）：不复用，各自独立对齐偏移（设计 §3.3）。
    std::uint64_t state_cursor = 0;
    for (StateAlloc& a : states) {
        if (!checked_align_up(a.bytes, options.alignment, &a.slot_bytes) ||
            a.slot_bytes == 0) {
            return make_error(Code::InvalidIr, a.tensor, a.writer_op,
                              "State 张量对齐后大小溢出或为 0");
        }
        if (!checked_align_up(state_cursor, options.alignment, &a.offset)) {
            return make_error(Code::InvalidIr, "state", "", "State 区偏移溢出");
        }
        if (a.slot_bytes > std::numeric_limits<std::uint64_t>::max() - a.offset) {
            return make_error(Code::InvalidIr, "state", "", "State 区总字节溢出");
        }
        state_cursor = a.offset + a.slot_bytes;
        if (!checked_align_up(state_cursor, options.alignment, &state_cursor)) {
            return make_error(Code::InvalidIr, "state", "", "State 区总字节溢出");
        }
    }
    result.state_bytes = state_cursor;
    result.states = std::move(states);

    // 自检：同一槽位任意 op 位置最多一个 Writer（设计 §3.3）。
    // N1：这里 validate_plan 会重新 compute_liveness，而非复用上面的 live 表。
    // 刻意如此：validate_plan 是公开的独立校验入口（也会被用来校验外部构造或
    // 被篡改的 Plan，必须从 IR 重算生存期作权威依据）；plan() 末尾调它等于用
    // 独立路径复核本次分配，479 op 的重复计算开销可忽略，不做快速路径。
    s = validate_plan(ir, result);
    if (!s.ok()) return s;

    *out = std::move(result);
    return Status{};
}

Status validate_plan(const ir::Ir& ir, const Plan& plan) {
    if (!is_power_of_two(plan.alignment)) {
        return make_error(Code::InvalidIr, "alignment", "",
                          "Plan 的对齐值必须是 2 的幂且非 0");
    }
    std::vector<Liveness> live;
    Status s = compute_liveness(ir, &live);
    if (!s.ok()) return s;

    std::map<std::string, const Liveness*> by_name;
    for (const Liveness& lv : live) by_name[lv.tensor] = &lv;

    std::set<std::string> seen;
    for (const ScratchAlloc& a : plan.scratch) {
        auto it = by_name.find(a.tensor);
        if (it == by_name.end()) {
            return make_error(Code::InvalidIr, a.tensor, a.writer_op,
                              "Plan 里的 Scratch 张量在 IR 中不存在");
        }
        if (!seen.insert(a.tensor).second) {
            return make_error(Code::InvalidIr, a.tensor, a.writer_op,
                              "Scratch 张量在 Plan 里出现了多次");
        }
        const Liveness& lv = *it->second;
        if (a.birth_op != lv.writer_index || a.death_op != lv.death_op ||
            a.writer_op != lv.writer_op) {
            return make_error(Code::InvalidIr, a.tensor, a.writer_op,
                              "Plan 里记录的生存期与 IR 不一致");
        }
        if (a.slot < 0 || a.slot >= plan.slot_count) {
            return make_error(Code::InvalidIr, a.tensor, a.writer_op, "槽位下标越界");
        }
        if (a.offset % plan.alignment != 0) {
            return make_error(Code::InvalidIr, a.tensor, a.writer_op,
                              "Scratch 偏移没有按对齐值对齐");
        }
        if (a.slot_bytes % plan.alignment != 0 || a.slot_bytes < a.bytes) {
            return make_error(Code::InvalidIr, a.tensor, a.writer_op,
                              "Scratch 槽位大小没有对齐或小于张量字节数");
        }
    }
    for (const Liveness& lv : live) {
        if (seen.count(lv.tensor) == 0) {
            return make_error(Code::InvalidIr, lv.tensor, lv.writer_op,
                              "Scratch 张量没有在 Plan 里分配槽位");
        }
    }

    // 每个槽位：按 birth 升序扫描，若某成员的 birth <= 之前成员的最大 death，
    // 则两个写者的生存期重叠（含端点）→ OVERLAPPING_WRITE。
    for (int slot = 0; slot < plan.slot_count; ++slot) {
        std::vector<const ScratchAlloc*> members;
        for (const ScratchAlloc& a : plan.scratch) {
            if (a.slot == slot) members.push_back(&a);
        }
        std::sort(members.begin(), members.end(),
                  [](const ScratchAlloc* x, const ScratchAlloc* y) {
                      if (x->birth_op != y->birth_op) return x->birth_op < y->birth_op;
                      if (x->death_op != y->death_op) return x->death_op < y->death_op;
                      return x->tensor < y->tensor;
                  });
        const ScratchAlloc* holder = nullptr;  // 此前成员里 death 最大者
        for (const ScratchAlloc* m : members) {
            if (holder != nullptr && m->birth_op <= holder->death_op) {
                return make_error(
                    Code::OverlappingWrite, m->tensor, m->writer_op,
                    "槽位 " + std::to_string(slot) + " 上写者重叠：op " +
                        std::to_string(m->birth_op) + " 写 " + m->tensor + " 时，" + holder->tensor +
                        "（写者 " + holder->writer_op + "，生存期 [" +
                        std::to_string(holder->birth_op) + "," +
                        std::to_string(holder->death_op) + "]）仍然存活");
            }
            if (holder == nullptr || m->death_op > holder->death_op) holder = m;
        }
    }
    return Status{};
}

}  // namespace planner
}  // namespace compiler
