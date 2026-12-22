// compiler/planner.hpp —— F 阶段编译层的临时区生存期与缓冲分配（卡 F02.planner.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3
//   §3.1 临时区生存期（liveness）：每个 Scratch 张量的 [birth_op, death_op]
//   §3.2 对齐：kDefaultAlignment = 4096；偏移 align_up(current, alignment)，
//        槽位大小 align_up(bytes, alignment)
//   §3.3 缓冲区：State 不复用；Scratch 区间图着色复用；同一槽位任意 op 位置
//        最多一个 Writer（违反返回 OVERLAPPING_WRITE）
//   §3.4 「禁止复用版本」与「复用版本」结果一致
//   §2    IR 结构（输入是 F01 校验通过的 Ir，op 已按拓扑序排列）
//
// 本模块是纯 C++20，不依赖 runtime/ 与 Metal：planner 只做编译期的字节布局
// 计算，不分配物理内存（物理分配在 Session 创建时由 rt::BufferPool 做，§3.3）。
// 保护区 sentinel 由 engine 层在 BufferPool 外分配（§3.3 N4），planner 只给出
// 槽位与偏移。
#ifndef COMPILER_PLANNER_HPP
#define COMPILER_PLANNER_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "ir.hpp"

namespace compiler {
namespace planner {

// 对齐值（设计 §3.2）：planner 不依赖 Device，用 Apple Silicon 页大小常量；
// Plan 里记录实际使用的对齐值。加载时若当前 Device 的 usableAlignment()
// 更大，按较大的重新对齐（Plan 里的对齐是最小要求）。
constexpr std::uint64_t kDefaultAlignment = 4096;

// 向上对齐：value 取到 alignment 的最小倍数（value=0 得 0）。alignment 必须是
// 2 的幂（否则 plan() 返回 InvalidIr）。溢出时返回 0 并由调用方按失败处理。
std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment);

// 错误码（设计 §3.3 点名的 OVERLAPPING_WRITE；其余是输入 IR 不自洽）。
enum class Code : std::uint8_t {
    Ok,
    InvalidIr,         // 输入 IR 不自洽：Scratch 无产出/形状非法/对齐值非法等
    OverlappingWrite,  // 同一槽位（或同一张量）出现重叠写：带张量名与 op 定位
};

const char* to_string(Code code);

// 错误：带对象定位（contracts.md §3「错误含对象定位」）。
struct Status {
    Code code = Code::Ok;
    std::string object;   // 出错对象：张量名（或 "alignment"）
    std::string op_id;    // 出错 op（可空）
    std::string message;  // 诊断文本

    bool ok() const { return code == Code::Ok; }
};

// 分配选项。
//   reuse=false 即设计 §3.4 的「禁止复用版本」：每个 Scratch 张量独立槽位；
//   reuse=true 为正式版本：生存期不重叠的 Scratch 共用槽位。
struct Options {
    bool reuse = true;
    std::uint64_t alignment = kDefaultAlignment;
};

// 一个 Scratch 张量的生存期与槽位分配（设计 §3.1/§3.2/§3.3）。
//   birth_op = 写它的 op 在拓扑序里的下标（写入时刻）
//   death_op = 最后一个读它的 op 下标（含端点）；没有消费者时 = birth_op
// 生存期区间是闭区间 [birth_op, death_op]：张量从被写出到最后一个读者读完
// 都必须有效。两个张量的区间只要有公共 op 下标就视为重叠（含端点），因此
// 「一个 op 读 X、写 Y」时 X 与 Y 不会共用槽位（不做 in-place 别名）。
struct ScratchAlloc {
    std::string tensor;       // 逻辑名（"layer.0.norm" / "global.embed"）
    std::string writer_op;    // 产出它的 op id
    int writer_index = -1;    // 产出它的 op 下标（= birth_op）
    int birth_op = -1;        // 写入 op 下标
    int death_op = -1;        // 最后一个读它的 op 下标（含）
    std::uint64_t bytes = 0;       // 张量原始字节数（元素数 × dtype 字节）
    std::uint64_t slot_bytes = 0;  // align_up(bytes, alignment)
    std::uint64_t offset = 0;      // 槽位起始偏移（对齐后，相对 Scratch 区起点）
    int slot = -1;                 // 槽位下标（>=0）
};

// 一个 Scratch 缓冲槽位（区间图着色的一种颜色）。生存期互不重叠的多个
// Scratch 张量共用一个槽位，槽位容量取成员 slot_bytes 的最大值。
struct Slot {
    int index = 0;
    std::uint64_t offset = 0;  // 槽位在 Scratch 区里的对齐偏移
    std::uint64_t bytes = 0;   // 槽位容量（对齐后）
    std::vector<std::string> tensors;  // 成员张量（按 birth_op 升序）
};

// State 张量（KV）：生命周期 = 整个 Session，不复用；各自独立对齐偏移。
struct StateAlloc {
    std::string tensor;      // "kv.layer.0"
    std::string writer_op;   // 写它的 op id（可空：无人写时为 ""）
    int writer_index = -1;   // 写它的 op 下标（拓扑序；无写者时 -1）
    ir::Dtype dtype = ir::Dtype::F32;
    ir::Shape shape;
    std::uint64_t bytes = 0;       // 原始字节数
    std::uint64_t slot_bytes = 0;  // align_up(bytes, alignment)
    std::uint64_t offset = 0;      // 在 State 区里的对齐偏移（不复用）
};

// Plan 骨架（F03 负责 JSON 序列化与缓存键；本卡只产出布局）。
struct Plan {
    std::uint64_t alignment = kDefaultAlignment;  // 实际使用的对齐值
    bool reuse = true;                            // true=复用版，false=禁止复用版
    std::uint64_t scratch_bytes = 0;  // 全部槽位对齐大小之和（Scratch 区总字节）
    std::uint64_t state_bytes = 0;    // 全部 State 张量对齐大小之和
    int slot_count = 0;               // 槽位个数
    std::vector<Slot> slots;          // 槽位表（按 index 升序）
    std::vector<ScratchAlloc> scratch;  // 按 (birth_op, death_op, tensor) 排序
    std::vector<StateAlloc> states;     // 按 (writer_index, 张量名) 排序
};

// 规划：输入 F01 产出的 Ir（op 必须是拓扑序），计算每个 Scratch 张量的生存期
// [birth_op, death_op]、对齐偏移与槽位（reuse=false 时每个 Scratch 独立槽位），
// 以及 State 张量（KV）的独立对齐偏移。
//
// 错误：
//   - 同一 Scratch 张量被两个 op 写（重叠写）→ OverlappingWrite，
//     object = 张量名，op_id = 后一个写者的 op id；
//   - Scratch 张量没有产出 op、形状/dtype 非法、对齐值非法、State 张量有多个
//     写者 → InvalidIr（带张量名/字段定位）；
//   - 分配完成后自检 validate_plan：任何槽位上两个写者的生存期重叠 →
//     OverlappingWrite（object = 后一个写者的张量名，op_id = 它的 op id）。
//
// 确定性：同一 Ir + 同一 Options 两次调用结果逐字段相同（槽位按 birth 顺序
// 首次适配着色，不依赖哈希表遍历顺序）。
//
// 复杂度（N2，只记录、不优化）：选槽是对已有槽位的线性扫描，单张量 O(S)、
// 全图 O(n·S)，S 为槽位数；最坏（完全不复用）O(n²)。当前规模 n=479（28 层
// 小模型）、S=5，实测规划耗时在毫秒级以下，这个线性扫描是刻意保留的简单实现，
// 不是缺陷；若未来模型/图规模大到 S 上千再考虑按 death 排序的优先队列。
Status plan(const ir::Ir& ir, Plan* out, const Options& options = Options{});

// 独立校验一份 Plan（设计 §3.3「同一槽位任意 op 位置最多一个 Writer」）：
//   - 每个 Scratch 张量在 plan.scratch 里恰好一条，槽位下标在 [0, slot_count)；
//   - 同一槽位里任意两个成员的生存期 [birth_op, death_op] 不相交（含端点），
//     违反返回 OverlappingWrite（object = 后一个写者的张量名，op_id = 它的 op id）；
//   - offset 与 slot_bytes 按 alignment 对齐。
// 该函数不修改 Plan；plan() 末尾会调用它做自检。
//
// N1：validate_plan 与 plan() 各自调用 compute_liveness（不共享内部表），这是
// 刻意保留的独立自检：validate_plan 是公开接口，可能被用来校验外部构造/篡改
// 的 Plan，此时必须从 IR 重算生存期作为权威依据，不能信 Plan 里记录的值；
// plan() 末尾调它相当于「用独立路径复核自己刚算出的分配」。重复计算在 479 op
// 规模下开销可忽略（微秒级），故不做缓存快速路径，校验能力不变。
Status validate_plan(const ir::Ir& ir, const Plan& plan);

}  // namespace planner
}  // namespace compiler

#endif  // COMPILER_PLANNER_HPP
