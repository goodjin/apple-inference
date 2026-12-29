// E01：rt::BufferPool —— 共享设备上的缓冲池（设计 §2）。
//
// 存储模式只用 MTLResourceStorageModeShared（设计 §2.1）：CPU 直读
// MTLBuffer.contents，不引 Managed/Private/MTLHeap。
//
// 每块两个量：callerReleased（调用方是否已 release）与「在途条目表」
// （每条 = SubmissionId + Access）。状态由这两个量派生：
//   Idle      = 条目表空 且 callerReleased 且在桶里（可复用）
//   Allocated = 条目表空 且 !callerReleased（调用方持有）
//   InFlight  = 条目表非空（可带 released 标记）
//
// live 口径（G4）：live = 已借出块（调用方持有或在途）；桶里空闲块计入 idle。
#ifndef RT_BUFFER_HPP
#define RT_BUFFER_HPP

#include "runtime.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rt {

struct BufferStats {
    Bytes liveBytes = 0;         // 已借出块（调用方持有或在途）
    std::uint64_t liveCount = 0;
    Bytes idleBytes = 0;         // 桶里空闲块
    std::uint64_t idleCount = 0;
    Bytes inFlightBytes = 0;     // 条目表非空的块
    std::uint64_t inFlightCount = 0;
    std::uint64_t allocCount = 0;
    std::uint64_t freeCount = 0;
    std::uint64_t reuseHits = 0;
    Bytes peakBytes = 0;         // liveBytes 的历史最大值
};

struct BufferDesc {
    Bytes bytes = 0;
    Access access = Access::ReadWrite;
};

class BufferPool {
  public:
    explicit BufferPool(Device& device);
    ~BufferPool();

    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;

    // 配额：初始未设 = 不限；setQuotaBytes(0) = 零上限（任何非零分配
    // OutOfMemory）。超限返回 OutOfMemory(retryable=true)（设计 §2.4）。
    Status setQuotaBytes(Bytes quota);

    // 锁内取一致性快照。
    BufferStats stats() const;

    // 分配一块。outBytes 是对齐后的实际字节数；cpuPtr 是 CPU 可见指针
    // （Shared 存储的 contents）。
    Status allocate(const BufferDesc& desc, BufferId& out, void*& cpuPtr, Bytes& outBytes,
                    std::string_view task = {});

    // 调用方交还块。release 只置 callerReleased=true；块在途时保持 InFlight，
    // 完成事件到达后才入桶（设计 §2.4 不变式 2）。
    Status release(BufferId id, std::string_view task = {});

    // 纯转发 Device::usableAlignment()。
    Bytes usableAlignment() const;

    // 已分配块信息（只读快照）：对齐后的实际字节数 / CPU 可见指针；未知 id → 0 / nullptr。
    // 批4：mul_mat_id_q4_k_per_expert 的 w_offs+sliceBytes ≤ 缓冲字节 上界校验（按
    // allocate 返回的 outBytes 记账口径）与槽位重读/同步按需读的临时缓冲直写用。
    Bytes bufferBytes(BufferId id) const;
    void* bufferCpuPtr(BufferId id) const;

  private:
    friend class Submitter;
    friend struct test_support_access;

    // 一次提交要绑定的块（设计 §3.4 的提交期绑定表）。
    struct BindRequest {
        BufferId buffer = 0;
        Access access = Access::ReadWrite;
    };

    struct Impl;
    std::unique_ptr<Impl> impl_;
    Device& device_;

    // 提交期绑定（单块）：加一条 (submit, access) 在途条目。校验调用方仍持有
    // 该块、同一提交内不重复绑定、且不与别的在途写条目重叠（设计 §2.4 不变式
    // 3/6）。outNative（可空）回传该块的原生缓冲句柄。
    Status bindForSubmit(BufferId id, SubmissionId submit, Access access, std::string_view task,
                         const void** outNative);

    // 提交期绑定（整批）：一次持池锁逐块校验绑定；任一块失败就回滚本次已绑定
    // 的条目并返回失败。outNative 与 requests 同序。
    Status bindAllForSubmit(const std::vector<BindRequest>& requests, SubmissionId submit,
                            std::string_view task, std::vector<const void*>& outNative);

    // 回滚：删掉一条在途条目，不做「已释放 → 入桶」的转移。
    Status unbindForSubmit(BufferId id, SubmissionId submit, std::string_view task);

    // 完成事件：删掉 (id, submit) 条目；条目表随之清空时按设计 §2.4 转移状态
    // （调用方已 release 则入桶，否则回到 Allocated）。条目不存在（含重复
    // 调用）返回 NotFound，计数不变。
    Status onLastComplete(BufferId id, SubmissionId submit, std::string_view task);
};

// ---------------------------------------------------------------------------
// VE01：固定槽位池（v2/architecture.md §7「槽位」/§9.2「固定槽位」；join 计划
// VE01 / B2d）。会话开始按反算出的 N（每层槽位数）**一次性等分**建 n_layer×N 个
// 固定槽位，缓冲 ID 在会话内不变；按**全局专家号**选槽、每段整块绑定（KernelArgDesc
// 只有缓冲 ID 与读写模式、无段内偏移，每块长度由槽位表自记）。状态由四量派生：
// 内容（无 / (层,专家)）、载入（空 / 读取中 / 就绪 / 失败）、占用数 pin、在途批次
// 引用集；可驱逐 ⇔ 内容存在 ∧ 载入就绪 ∧ 占用数为 0 ∧ 在途批次为 0 ∧ 不在读取中。
//
// 纯内存记账：不分配真实 MTLBuffer、不读时钟、不联网、不跑推理；段地址换算复用
// 引擎已 ACCEPTED 的 overmem_compute_segment_address（engine/qwen4exp_overmem.hpp，
// 与 openShard 同口径），本模块不另造地址算法。VEBufferStats 与上方 BufferStats
// 同构（逐位可核）。参考候选：ws-va02/ve01/ve01_03_slotalloc + vd01_03_slotpool。
// ---------------------------------------------------------------------------

// VE 侧池统计快照：字段与上方 BufferStats 一一对应（liveBytes/liveCount/idleBytes/
// idleCount/inFlightBytes/inFlightCount/allocCount/freeCount/reuseHits/peakBytes）。
// live = 占用（pin>0）或在途（在途条目非空）的槽位；idle = 其余；peakBytes 单调不
// 减（照 BufferPool::stats 口径：每次取快照按 liveBytes 刷新峰值）。总量不增长——
// 槽位建后 slot_count 固定，统计只反映既有槽位，不新增缓冲。
struct VEBufferStats {
    Bytes liveBytes = 0;
    std::uint64_t liveCount = 0;
    Bytes idleBytes = 0;
    std::uint64_t idleCount = 0;
    Bytes inFlightBytes = 0;
    std::uint64_t inFlightCount = 0;
    std::uint64_t allocCount = 0;   // 累计取用次数（assign 命中）
    std::uint64_t freeCount = 0;    // 累计归还次数（release_occupancy 命中）
    std::uint64_t reuseHits = 0;    // 复用命中次数（同 (层,专家) 再取用）
    std::uint64_t evictCount = 0;   // 累计驱逐次数（无空槽时按策略选可驱逐槽位复用）
    Bytes peakBytes = 0;            // liveBytes 的历史最大值（单调不减）
    std::uint64_t pinsTotal = 0;    // 埋点（qwen4exp_profile）：当前全部槽位占用数之和
};

// 驱逐选择策略（VE02，architecture.md §7.2「层内 LRU」）。无空槽时从可驱逐槽位里按
// 策略挑受害者：先锁定工作集命中（reuse），再挑空槽，最后才驱逐。LRU 取最近最久未用
// （last_used 序号最小）者；LowSlotIndex 保留 VE01「slot_index 最小」朴素序（默认，
// 保 VE01 既有用例逐位不变）。策略可查（evictionPolicy()），不另造机制。
enum class EvictionPolicy { LowSlotIndex = 0, LRU = 1 };

// 固定槽位池操作结果（成功 code=Ok；失败给稳定码 + 诊断）。
struct VESlotResult {
    enum class Code {
        Ok = 0,
        InvalidArgument,        // 构造参数非法（非有限非负、n_layer/N/段数/段字节/专家数 <= 0）
        ExpertOutOfRange,       // 全局专家号 ≥ expert_count
        LayerOutOfRange,        // 层号 ≥ n_layer
        SlotNotFound,           // (layer, slot_index) 不存在
        NotFound,               // (layer, expert) 当前无槽位承载该内容
        NotEvictable,           // 无空槽且无可驱逐槽位（全部 pin/在途/读取中）
        ContentMismatch,        // 绑定/占用前断言内容 ≠ 目标专家
        OccupancyNotDrained,    // 排空断言失败（本层占用数 > 0 或仍有在途引用）
        DuplicatePin,           // 同一批次重复 pin 同一槽位（防双重计数）
    };
    Code code = Code::Ok;
    int layer = -1;             // 涉及层（成功时为目标槽层）
    int slot_index = -1;        // 涉及槽位序（成功时为目标槽）
    BufferId buffer_id = 0;     // 涉及缓冲 ID（成功时为目标槽）
    bool content_hit = false;   // 批4：assign 命中已有内容（reuse；不重读）
    bool evicted = false;       // 批4：assign 驱逐了旧内容（无空槽按策略复用受害者）
    std::string message;        // 诊断（自测不断言其文本）
};

// 一个固定槽位（= 某专家在某层的全部路由段；每段一块独立缓冲，整块绑定）。四量派生
// 状态，不单独存 state 字段：内容 content、载入 load、占用数 pins、在途批次引用集
// inflight。槽位身份 (layer, slot_index) 与 buffer_id 在会话内不变；bytes 等大
// （segment_count × per_segment_bytes）。
struct VESlot {
    int layer = 0;
    int slot_index = 0;
    BufferId buffer_id = 0;     // 会话内不变、互不重复（§7.1）
    int segment_count = 0;      // 每槽段数（gate/up/down = 3）
    Bytes per_segment_bytes = 0;// 每段字节（页对齐后等大，§6.1）
    std::optional<std::pair<int, int>> content;  // (layer, expert) 或 nullopt
    enum class Load { Empty, Reading, Ready, Failed } load = Load::Empty;
    std::uint64_t pins = 0;                       // 占用数（只由执行线程加/减）
    std::vector<std::uint64_t> pinners;           // 持有 pin 的批次（升序去重）
    std::vector<std::uint64_t> inflight;          // 在途批次引用集（升序去重）
    std::uint64_t last_used = 0;                  // LRU 用：最近取用序号（越大越新；0=从未用）

    Bytes bytes() const { return static_cast<Bytes>(segment_count) * per_segment_bytes; }
    bool hasContent() const { return content.has_value(); }
    // 可驱逐 ⇔ 内容存在 ∧ 载入就绪 ∧ 占用数为 0 ∧ 在途批次为 0（§7.2）。Load::Ready 已排除
    // Empty/Reading/Failed（Load 枚举互斥），无需再判 load != Load::Reading。
    bool evictable() const {
        return hasContent() && load == Load::Ready && pins == 0 && inflight.empty();
    }
    bool isLive() const { return pins > 0 || !inflight.empty(); }
};

// 段地址换算接口（引擎 overmem_compute_segment_address 的签名；解耦避免依赖
// engine 头）。VESlotPool::bindSegment 用它把槽位段换算成分片内段地址；engine 侧
// 传入以 engine::overmem_compute_segment_address 为签名的自由函数，单一来源在引擎。
struct VEShardSource {
    int shard_id = 0;
    std::uint64_t header_end = 0;
    std::uint64_t alignment = 0;
    std::uint64_t file_size = 0;
};

struct VESegmentAddress {
    int shard_id = 0;
    std::uint64_t data_base = 0;
    std::uint64_t offset = 0;
    std::uint64_t absolute_start = 0;
    std::uint64_t absolute_end = 0;
    std::uint64_t nbytes = 0;
};
using VESegmentAddressFn = bool (*)(const VEShardSource& shard,
                                    std::uint64_t relative_offset, std::uint64_t nbytes,
                                    VESegmentAddress* out, int* addr_code);

class VESlotPool {
  public:
    VESlotPool(const VESlotPool&) = delete;
    VESlotPool& operator=(const VESlotPool&) = delete;

    // 建池：n_layer 层 × slots_per_layer（= N）个固定槽位，一次性等分（§7.3「创建」）。
    // 每槽 segment_count 段、每段 per_segment_bytes 字节（等大）。参数非法 → 返回 false
    // 且不写 out_pool；成功返回 true 并把槽位就地填入 *out_pool（池禁拷贝/移动，必须
    // 出参）。segment_address_fn 可空（合成自测用）；生产经引擎 trampoline 注入（段
    // 地址单一来源在引擎），缺它 bindSegment 确定性拒绝（见 B2d(c) 接线注释）。
    static bool build(int n_layer, int slots_per_layer, int segment_count,
                      Bytes per_segment_bytes, int expert_count, VESlotPool* out_pool,
                      VESegmentAddressFn segment_address_fn = nullptr);

    // 槽位表（只读访问）。getSlot 越界返回 nullptr。
    std::size_t slotCount() const { return slots_.size(); }
    int layerCount() const { return n_layer_; }
    int slotsPerLayer() const { return slots_per_layer_; }
    const VESlot* getSlot(int layer, int slot_index) const;

    // 段地址换算函数注入器（建池时注入；engine 经 trampoline 注入）。空 = 未注入
    // （合成自测用）；生产路径（load 槽位填充激活）要求非空——缺它段地址不可换算，
    // 确定性拒绝。const 可读。
    VESegmentAddressFn segmentAddressFn() const { return segment_address_fn_; }

    // 选槽并占用（§7.4「占用」）。校验层/专家号（越界即确定性拒绝）；命中已有内容
    // （本次批次未 pin）→ reuse、不另开槽（共用一个槽位、只读一次，reuseHits+1）；
    // 未命中 → 空槽优先放入并占用；无空槽 → 按驱逐策略（evictionPolicy()，§7.2 层内
    // LRU，默认 LowSlotIndex）从可驱逐槽位选受害者复用，只改元数据（evictCount+1）；
    // 都无 → NotEvictable。成功时 result.slot 给出 (layer, slot_index, buffer_id)。
    struct AssignResult {
        VESlotResult result;
        const VESlot* slot = nullptr;
    };
    AssignResult assign(int layer, int expert, std::uint64_t batch_id);

    // 执行线程减一个占用 pin（§7.4）。只 pins-=1（不为负），不触发驱逐。batch_id
    // 给出时同步从该槽 pinners 移除（同批重复归还幂等 no-op，不重复减 pin）。
    VESlotResult releaseOccupancy(int layer, int slot_index, std::uint64_t batch_id);

    // 批5：载入态发布（异步预取用）——assign 把新放入的 (层,专家) 标成 Ready；异步读
    // 未完成前执行线程先置 Reading（不可驱逐、绑定断言拒绝），读返回后置 Ready（或失败
    // 时由调用方 invalidateContent 清内容）。只改 load；槽位不存在 → SlotNotFound。
    VESlotResult setSlotLoad(int layer, int slot_index, VESlot::Load load);

    // 批4：内容失效——assign 已把 (层,专家) 标成 Ready（纯元数据），若随后从存储重读/
    // 校验失败，调用方必须清掉该内容标记（content/load 复位、反查移除），否则下次
    // assign 同专家会误当命中跳过重读（读到旧缓冲字节）。不动 pins/pinners（调用方
    // 仍按对称还 pin）；不计驱逐次数。
    VESlotResult invalidateContent(int layer, int slot_index);

    // 提交前断言（§7.3「绑定」）：槽位存在、内容 == (layer, expert)、已就绪，否则
    // ContentMismatch / SlotNotFound 确定性拒绝（绝不提交不一致槽位）。
    VESlotResult assertReadyFor(int layer, int expert, int slot_index) const;

    // 整块段绑定：把槽位 segment_count 段按分片来源换算成段地址，写 out[0..n)。每段
    // 的「分片内相对偏移 / 字节数」由 seg_bytes 给出（批3 起 MoE 分派按 §5.1 真实
    // 三张量各自的专家段几何定位：gate/up/down 是三个独立张量，第 e 个专家段的相对
    // 偏移 = e ×（该张量 nbytes / n_expert），各张量偏移互不相同，故段 i 不再等于
    // i×per_segment_bytes）。为空时按旧口径（每段 per_segment_bytes、段 i 相对偏移
    // i×per_segment_bytes）换算——VE01/VE02/VE03 既有用例逐位不变。地址换算复用引擎
    // 段地址算法（单一来源）；换算任一段失败即整体拒绝（已写出的段不回滚，调用方据
    // false 丢弃）。段数与字节由槽位表自记（KernelArgDesc 无段内偏移）。
    struct SegmentBytes {
        std::uint64_t offset = 0;  // 段在分片数据区内的相对偏移
        std::uint64_t nbytes = 0;  // 段字节数（= 该张量 nbytes / n_expert）
    };
    VESlotResult bindSegment(int layer, int slot_index,
                             const std::vector<VEShardSource>& shards,
                             std::vector<VESegmentAddress>* out,
                             const std::vector<SegmentBytes>* seg_bytes = nullptr) const;

    // 排空断言（§7.4）：本层占用数为 0 且无在途引用，否则 OccupancyNotDrained。
    VESlotResult assertLayerDrained(int layer) const;

    // 池统计快照（VE 验收「池统计可核」，与 BufferStats 同构；peakBytes 单调不减）。
    // 注：peak 历史在池对象上累积，stats() 取快照后不刷新历史（读多次峰值稳定）；
    // 仅 assign 时按 liveBytes 增长刷新峰（见 assign）。pool 可 const（只读快照）。
    VEBufferStats stats() const;

    // 测试/引擎钩子：暴露默认构造（纯逻辑自测 + 引擎侧在禁拷贝池上就地建池时用，
    // 见 load_qwen4exp_weights 的 unique_ptr 出参）。生产建池一律经 build() 出参；
    // default 构造后必须紧跟 build() 才有槽位。
    struct test_access {
        static VESlotPool make() { return VESlotPool(); }
    };

    // VE02 驱逐选择策略：设默认 LowSlotIndex（保 VE01 既有用例逐位不变）；引擎/测试按
    // 架构 §7.2「层内 LRU」设 LRU。仅策略本身可换，选择判据（evictable）不变。
    void setEvictionPolicy(EvictionPolicy policy);
    EvictionPolicy evictionPolicy() const { return policy_; }

   private:
    VESlotPool() = default;

    int n_layer_ = 0;
    int slots_per_layer_ = 0;
    int segment_count_ = 0;
    Bytes per_segment_bytes_ = 0;
    int expert_count_ = 0;
    std::vector<VESlot> slots_;
    VESegmentAddressFn segment_address_fn_ = nullptr;
    // 内容 → 槽位 反查（同层同专家至多一个槽位）。
    std::vector<std::pair<int, int>> content_index_;  // 存 (layer, expert)，slot_index = layer*N+idx
    std::uint64_t alloc_count_ = 0;
    std::uint64_t free_count_ = 0;
    std::uint64_t reuse_hits_ = 0;
    std::uint64_t evict_count_ = 0;
    mutable Bytes peak_bytes_ = 0;  // 历史峰值（mutable：stats() 为 const 成员也刷新）
    EvictionPolicy policy_ = EvictionPolicy::LowSlotIndex;  // VE02 驱逐选择策略
    std::uint64_t clock_ = 0;       // 取用序号计数器（LRU 用；不读墙钟，逻辑自增，可复现）

    const VESlot* findByContent(int layer, int expert) const;
    void indexContent(const VESlot& s);
    void unindexContent(const VESlot& s);
    VESlot* pickEvictableByPolicy(int layer);  // VE02：按策略选可驱逐受害者
    void evictSlot(VESlot& victim);            // VE02：只清元数据的驱逐
};

}  // namespace rt

#endif  // RT_BUFFER_HPP
