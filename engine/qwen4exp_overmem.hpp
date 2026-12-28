// engine/qwen4exp_overmem.hpp —— VC04：超内存（over-memory）启动预检与五入口参数面。
//
// 接入依据（v2/architecture.md §2.1 / §3 / §3.4、v2/tasks/VC.md VC04、join 计划
// B2a）：默认全内存路径不动；超内存只在请求显式带模式与预算时进入。本文件只做：
//   1. 五入口（generate-qwen4exp / serve；compile / inspect / bench 暂不接）统一
//      显式参数解析与拒绝码（architecture.md:51「显式非法一律拒绝、不回落默认来源」）；
//   2. 来源选择契约（唯一合法来源 = GGUF 源分片；pack 显式拒绝），对齐已 ACCEPTED
//      的 Python 参考 ws-va02/vc04/vc04_source_selection（逐位对照，不作运行时依赖）；
//   3. 加载前预检（模式/索引/专家数/来源），预检全过才允许加载；加载拆「预留→填充」
//      两步：预留段把加载资源先记账（B2d 之后建固定槽位池，此处只立可核对的登记
//      接缝），填充段照 v1 原路径逐位不变地分配并读取。
//
// 职责边界：本文件不提供预算公式 L 的反算（VC03）、不做缺额分项（VG01/VG03）、不做
// 多租户逐请求核模式（VG02）、不建槽位池（VE01）、不建读取器（VF02）。模式/预算/
// 来源参数面统一在解析层（本文件），execute 参数面统一在 execute 侧
// （generate_qwen4exp / serve 请求解析），拒绝码一致。
#ifndef ENGINE_QWEN4EXP_OVERMEM_HPP
#define ENGINE_QWEN4EXP_OVERMEM_HPP

#include "qwen4exp.hpp"

#include "buffer.hpp"  // rt::VEShardSource / rt::VESegmentAddress（段地址 trampoline）

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// ---------------------------------------------------------------------------
// 五入口统一参数面（VC04：cli 契约）
// ---------------------------------------------------------------------------

// 一次超内存请求的显式参数（解析层产出；architecture.md:51）。
// mode / budget 必填；source 可省略（仅当存在经审定来源时采用）。
struct OverMemRequest {
    std::string mode;        // 显式模式（非空）；空 = 未带模式 → 拒绝
    std::string budget;      // 预算（十进制字节字符串）；空 = 未带预算 → 拒绝
    std::string source;      // 存储来源 kind（可省略 = 走「省略位置」路径）
    bool has_source = false; // 是否显式给了来源（含空值）
    bool has_authorized = false;  // 来源授权接缝（has_valid_source；上游判定）
};

// 五入口统一解析：从「名字→原始值」映射解析出 OverMemRequest。
// 语义（对齐 vc04_source_selection.SourceRequest + architecture.md:51）：
//   - 完全没带超内存参数（mode 与 budget 都未给）→ 默认全内存请求
//     （is_overmem=false，success=true）；
//   - 只带其一 → 拒绝（超内存请求必填显式模式和预算）；
//   - mode/budget 非法（空 / 非十进制字节）→ 拒绝；
//   - source 显式给了：空值 → EXPLICIT_SOURCE_KIND_MISSING；非 "gguf_shard" →
//     PACK_SOURCE_REFUSED（"pack"）/ EXPLICIT_SOURCE_KIND_UNKNOWN（其它）；
//     "gguf_shard" 但无授权接缝 → SOURCE_NOT_AUTHORIZED；
//   - source 省略：无授权接缝 → NO_SOURCE；有 → 采用 GGUF 源分片。
// 拒绝时不回落默认来源（vc04 README「口径」）。
struct OverMemParseResult {
    bool is_overmem = false;  // false = 默认全内存请求（解析成功）
    bool success = false;     // 仅 is_overmem=true 时有意义
    OverMemRequest request;
    std::string code;         // 失败码（snake_case；成功时为空）
    std::string message;      // 人读原因（可入 stderr/事件）
};

OverMemParseResult overmem_parse_request(const std::vector<std::pair<std::string, std::string>>& kv);

// ---------------------------------------------------------------------------
// 命令行 --overmem-budget → 守卫准入 B_cap 的进程级接缝（L-VADMIT-A 子项 a）
// ---------------------------------------------------------------------------

// 预算字符串（解析层已校验为十进制字节）→ 数值；超过 LLONG_MAX 饱和到 LLONG_MAX
// （预算上限不被截断成更小值）。空串/非十进制返回 -1。
long long overmem_budget_bytes(const std::string& budget);

// 登记命令行 --overmem-budget 解析值（进程级；仅 execute 入口在 overmem 解析与
// 加载前预检通过后调用）。-1 = 未给（默认）→ 守卫 B_cap 仍只读 env，行为逐位不变。
// 守卫准入计算 B_cap 时取 min(env QWEN4EXP_GUARD_B_CAP, 该预算)：两个上限都须满足。
void overmem_set_cli_budget(long long bytes);
long long overmem_cli_budget();  // -1 = 未给

// ---------------------------------------------------------------------------
// 来源选择（对齐 ws-va02/vc04/vc04_source_selection/source.py，逐位对照）
// ---------------------------------------------------------------------------

// 与 source.py 一致：唯一合法来源 = GGUF 源分片；pack 在 v1 无产品（VA01.01/02
// 双源已核、VA03.01 0b83b3c2），显式拒绝；对齐默认 32、上限 1 MiB（engine
// qwen4exp.cpp openShard 口径）。
constexpr std::uint32_t kOverMemDefaultAlignment = 32;
constexpr std::uint64_t kOverMemMaxAlignment = 1ull << 20;  // 1 MiB

// 分片来源描述（对齐 GgufShardSource；字段来自已通过的 VC01 索引与 spec 校验）。
struct OverMemShardSource {
    int shard_id = 0;
    std::uint64_t header_end = 0;  // 头 + KV + 张量目录结束的绝对偏移
    std::uint64_t alignment = 0;   // general.alignment（0 = 未声明，取默认 32）
    std::uint64_t file_size = 0;
    std::string fingerprint;
};

// 段地址（左闭右开；对齐 SegmentAddress）。
struct OverMemSegmentAddress {
    int shard_id = 0;
    std::uint64_t data_base = 0;
    std::uint64_t offset = 0;
    std::uint64_t absolute_start = 0;
    std::uint64_t absolute_end = 0;
    std::uint64_t nbytes = 0;
};

// 段地址失败码（对齐 SourceSelectionCode 的对齐/地址部分）。
enum class OverMemAddrCode {
    HeaderEndNegative,       // header_end < 0（防御；本接口无符号，保留对齐）
    AlignmentNotPositive,    // alignment <= 0
    AlignmentTooLarge,       // alignment > 1 MiB
    DataBaseOverFileSize,    // base > file_size
    RelativeOffsetNegative,  // 相对偏移 < 0（防御；本接口无符号）
    AddressOverflow,         // data_base + offset 乘加溢出
    SegmentEndOverFileSize,  // 段尾越过分片文件末尾
};

const char* to_string(OverMemAddrCode code);

// 段地址换算（对齐 compute_data_base / segment_absolute_address）：
//   base = ceil(header_end / alignment) * alignment（alignment 为 0 时取默认 32，
//   与 C++ openShard「未声明或 0 → 32」一致；负值/非整数经拒绝码）；
//   段地址 = base + 相对偏移；段尾越界拒绝。溢出用 file_size 上界安全比较。
// 返回 false 时填 addr_code（结果不写 out）。
bool overmem_compute_segment_address(const OverMemShardSource& shard, std::uint64_t relative_offset,
                                     std::uint64_t nbytes, OverMemSegmentAddress* out,
                                     OverMemAddrCode* addr_code);

// rt::VESlotPool 段地址换算的注入签名（trampoline）：引擎侧把 overmem_compute_
// segment_address 适配成 rt::VESegmentAddressFn（runtime/buffer.hpp），注入固定槽
// 位池，使槽位池段地址换算**单一来源**在本函数（与 openShard 同口径），不另造地址
// 算法（数值正确性底线）。返回 false 时填 addr_code（与引擎 OverMemAddrCode 同值）。
// 硬前置②：overmem_compute_segment_address 经此 trampoline 注入 rt::VESlotPool，
// 由 load_qwen4exp_weights 的 overmem 路径（reserve!=nullptr）按层构造槽位池时消费
// ——生产侧真实消费（非仅测试）：池对每个专家 assign+bindSegment 时调本 trampoline
// 换算段地址。段地址换算单一来源仍在 overmem_compute_segment_address（与 openShard 同口径）。
bool overmem_segment_address_trampoline(const rt::VEShardSource& shard, std::uint64_t relative_offset,
                                        std::uint64_t nbytes, rt::VESegmentAddress* out,
                                        int* addr_code);

// ---------------------------------------------------------------------------
// 加载前预检（VC04：服务在 load_qwen4exp_weights 前完成模式准入）
// ---------------------------------------------------------------------------

// 预检输入：execute 侧已解析的 OverMemRequest（必 is_overmem=true 且 success=true，
// 否则调用方应先行拒绝）+ 计划路由几何（VC01 索引的接缝：本卡校验「有专家」，
// 索引构建与逐块核对由 VC01 卡负责）。
struct OverMemPrecheckInput {
    const OverMemRequest* request = nullptr;  // 非拥有；execute 侧参数面产出
    int moe_expert_count = 0;                 // 计划路由专家数（<= 0 → 拒绝）
    bool has_valid_source = true;             // 上游（索引+指纹）判定的来源接缝
};

// 预检结果（准入中枢对外只给通过/拒绝 + 原因码；缺额分项属 VG01/VG03）。
struct OverMemPrecheckResult {
    bool ok = false;
    std::string code;     // 拒绝码（对齐 VC04 码表；成功为空）
    std::string message;  // 人读原因（列缺项用）
};

// 加载前预检（§3.3 的子集，顺序照 §3.3）：
//   1. 有路由专家（索引已构建的接缝；「索引构建并逐块核对通过」由 VC01 落地，
//      本卡只校验计划确有路由专家，缺专家即拒）；
//   2. 模式非空（参数面已拒空模式，此处再核 execute 侧传入）；
//   3. 来源：省略位置仅当 has_valid_source 才采用；显式来源按 select_source 口径。
// 预检全部通过才允许加载；任一步不过即显式拒绝（architecture.md §3.3「任一步
// 不过：显式拒绝超内存启动」）。「预算路径容纳」与「缓冲全部分配成功」属 §3.3
// 第 2/4 步（VC03 预算 / 加载预留），本卡预检不含预算算术。
OverMemPrecheckResult overmem_precheck_load(const OverMemPrecheckInput& in);

// ---------------------------------------------------------------------------
// 加载预留（VC04：allocAndRead 拆「预检→预留→填充」的预留段）
// ---------------------------------------------------------------------------

// 预留记账：登记一项待填充的加载资源。B2d（VE01 固定槽位池）接入后，预留项将
// 改为槽位；本卡只立可核对的登记接缝（pending 计数 + 字节），不建池、不改
// BufferPool。ledger 仅由 load 路径使用（execute 参数面与预检只读 request）。
struct OverMemReservationLedger {
    std::vector<std::uint64_t> pending_bytes;  // 各项资源字节（按预留顺序）
    std::uint64_t committed = 0;               // 已转正式缓冲的字节
    std::uint64_t reserved = 0;                // = Σ pending_bytes（预留合计）

    std::size_t pending_count() const { return pending_bytes.size(); }
};

// 预留登记：把「本项资源字节」记入 pending（预检已过才允许调用；调用方保证顺序）。
void overmem_reserve_add(OverMemReservationLedger* ledger, std::uint64_t bytes);

// 预留提交：把前 count 项 pending 标记为正式（committed += Σ，从 pending 移除）。
// count 大于 pending 数 → 返回 false 且不改动（防止半提交）。
bool overmem_reserve_commit(OverMemReservationLedger* ledger, std::size_t count);

// 预留回滚：释放未提交的全部 pending（正式缓冲不动）。全有或全无语义的落地口：
// 填充阶段任一步失败 → 本函数清 pending、已分配的正式缓冲由调用方
// （release_qwen4exp_weights / 调用点）归还，失败加载次数为零。
void overmem_reserve_rollback(OverMemReservationLedger* ledger);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_OVERMEM_HPP
