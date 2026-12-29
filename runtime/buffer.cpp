// runtime/buffer.cpp —— VE01 固定槽位池实现（v2/architecture.md §7/§9.2；join 计划
// VE01 / B2d）。纯内存记账：不分配真实 MTLBuffer、不读时钟、不联网、不跑推理；段地
// 址换算复用引擎已 ACCEPTED 的 overmem_compute_segment_address（通过 VESegmentAddressFn
// 注入，单一来源在引擎）。参考候选：ws-va02/ve01/ve01_03_slotalloc + vd01_03_slotpool。
#include "buffer.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace rt {

// ---------------------------------------------------------------------------
// 工具
// ---------------------------------------------------------------------------

namespace {

// 非负整数判据（建池入参为 int，调用方已保证有限；此处只校验非负，对齐 VD01.03 口径）。
bool finiteNonNegInt(long long v) { return v >= 0; }

bool containsSorted(const std::vector<std::uint64_t>& v, std::uint64_t x) {
    return std::binary_search(v.begin(), v.end(), x);
}

// 升序去重插入（保持 pinners/inflight 有序，便于逐位核对与二分查找）。
void insertSortedUnique(std::vector<std::uint64_t>* v, std::uint64_t x) {
    auto it = std::lower_bound(v->begin(), v->end(), x);
    if (it == v->end() || *it != x) v->insert(it, x);
}

// 移除一个元素（存在才移除，返回是否移除）。
bool eraseOne(std::vector<std::uint64_t>* v, std::uint64_t x) {
    auto it = std::lower_bound(v->begin(), v->end(), x);
    if (it == v->end() || *it != x) return false;
    v->erase(it);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// 建池 / 访问
// ---------------------------------------------------------------------------

bool VESlotPool::build(int n_layer, int slots_per_layer, int segment_count,
                       Bytes per_segment_bytes, int expert_count, VESlotPool* out_pool,
                       VESegmentAddressFn segment_address_fn) {
    // 全部校验有限非负整数，且 n_layer/N/段数/专家数 >= 1、段字节 >= 1（对齐 VD01.03 口径）。
    if (!finiteNonNegInt(n_layer) || !finiteNonNegInt(slots_per_layer) ||
        !finiteNonNegInt(segment_count) || !finiteNonNegInt(expert_count)) {
        return false;
    }
    if (n_layer <= 0 || slots_per_layer <= 0 || segment_count <= 0 || expert_count <= 0 ||
        per_segment_bytes == 0) {
        return false;
    }
    // 每槽字节 = 段数 × 每段字节，不得溢出。
    if (per_segment_bytes > std::numeric_limits<Bytes>::max() /
                                 static_cast<Bytes>(segment_count)) {
        return false;
    }
    if (out_pool == nullptr) {
        return false;  // 调用方要池却未给出接收处：非法用法，拒绝。
    }
    // 就地填充（VESlotPool 禁拷贝/移动，必须出参，不能按值返回）。
    VESlotPool& pool = *out_pool;
    pool.n_layer_ = n_layer;
    pool.slots_per_layer_ = slots_per_layer;
    pool.segment_count_ = segment_count;
    pool.per_segment_bytes_ = per_segment_bytes;
    pool.expert_count_ = expert_count;
    pool.segment_address_fn_ = segment_address_fn;
    pool.slots_.reserve(static_cast<std::size_t>(n_layer) * slots_per_layer);
    // content_index_ 与 slots_ 同序，预填 (-1,-1) 空标记。
    pool.content_index_.assign(static_cast<std::size_t>(n_layer) * slots_per_layer,
                               std::make_pair(-1, -1));
    BufferId next_id = 1;  // 缓冲 ID 从 1 起（0 = 无效，照 rt::BufferId 口径）
    for (int layer = 0; layer < n_layer; ++layer) {
        for (int si = 0; si < slots_per_layer; ++si) {
            VESlot s;
            s.layer = layer;
            s.slot_index = si;
            s.buffer_id = next_id++;
            s.segment_count = segment_count;
            s.per_segment_bytes = per_segment_bytes;
            pool.slots_.push_back(std::move(s));
        }
    }
    return true;
}

const VESlot* VESlotPool::getSlot(int layer, int slot_index) const {
    if (layer < 0 || layer >= n_layer_ || slot_index < 0 || slot_index >= slots_per_layer_) {
        return nullptr;
    }
    return &slots_[static_cast<std::size_t>(layer) * slots_per_layer_ + slot_index];
}

const VESlot* VESlotPool::findByContent(int layer, int expert) const {
    for (std::size_t i = 0; i < content_index_.size(); ++i) {
        if (content_index_[i].first == layer && content_index_[i].second == expert) {
            return &slots_[i];  // content_index_ 与 slots_ 同序（slot_index = layer*N+idx）
        }
    }
    return nullptr;
}

void VESlotPool::indexContent(const VESlot& s) {
    // content_index_ 与 slots_ 同序：下标 = layer*N + slot_index 处存 (layer, expert)。
    const std::size_t idx = static_cast<std::size_t>(s.layer) * slots_per_layer_ + s.slot_index;
    if (idx < content_index_.size()) {
        content_index_[idx] = std::make_pair(s.layer, s.content ? s.content->second : -1);
    }
}

void VESlotPool::unindexContent(const VESlot& s) {
    const std::size_t idx = static_cast<std::size_t>(s.layer) * slots_per_layer_ + s.slot_index;
    if (idx < content_index_.size()) content_index_[idx] = std::make_pair(-1, -1);
}

void VESlotPool::setEvictionPolicy(EvictionPolicy policy) { policy_ = policy; }

// VE02：按策略从本层可驱逐槽位里选受害者（§7.2）。LRU 取最近最久未用（last_used 最小，
// 并列时 slot_index 小者优先，确定性）；LowSlotIndex 取 slot_index 最小。都无 → nullptr。
VESlot* VESlotPool::pickEvictableByPolicy(int layer) {
    VESlot* victim = nullptr;
    for (int si = 0; si < slots_per_layer_; ++si) {
        VESlot& s = slots_[static_cast<std::size_t>(layer) * slots_per_layer_ + si];
        if (!s.evictable()) continue;
        if (victim == nullptr) {
            victim = &s;
            continue;
        }
        if (policy_ == EvictionPolicy::LRU) {
            // 更久未用（last_used 更小）者优先；并列取 slot_index 小者。
            if (s.last_used < victim->last_used) victim = &s;
        } else {  // LowSlotIndex：slot_index 小者优先（构造即升序，首个命中即最小）。
            if (s.slot_index < victim->slot_index) victim = &s;
        }
    }
    return victim;
}

// VE02：驱逐一个槽位——只清元数据（content/load/pinners/inflight/pins 复位、content_index
// 更新），不真读不真写缓冲（被驱逐专家实际数据留在缓冲，下次 assign 同专家时经 bindSegment
// 从存储重读）。evict_count+1。调用方已确保该槽可驱逐。
void VESlotPool::evictSlot(VESlot& victim) {
    unindexContent(victim);
    victim.content.reset();
    victim.load = VESlot::Load::Empty;
    victim.pinners.clear();
    victim.inflight.clear();
    victim.pins = 0;
    evict_count_ += 1;
}

// ---------------------------------------------------------------------------
// 选槽 / 分配
// ---------------------------------------------------------------------------

VESlotPool::AssignResult VESlotPool::assign(int layer, int expert, std::uint64_t batch_id) {
    auto fail = [&](VESlotResult::Code c, const std::string& msg) {
        VESlotResult r;
        r.code = c;
        r.layer = layer;
        r.message = msg;
        return AssignResult{r, nullptr};
    };
    if (layer < 0 || layer >= n_layer_) return fail(VESlotResult::Code::LayerOutOfRange, "layer out of range");
    if (expert < 0 || expert >= expert_count_)
        return fail(VESlotResult::Code::ExpertOutOfRange, "expert out of range");

    const std::pair<int, int> key(layer, expert);
    const VESlot* existing = findByContent(layer, expert);

    // 去重：本批次已 pin 过该专家 → 幂等返回，不重复计数。
    if (existing != nullptr && containsSorted(existing->pinners, batch_id)) {
        VESlotResult r;
        r.code = VESlotResult::Code::Ok;
        r.layer = layer;
        r.slot_index = existing->slot_index;
        r.buffer_id = existing->buffer_id;
        r.content_hit = true;
        r.message = "idempotent: batch already pinned this expert";
        return AssignResult{r, existing};
    }

    VESlot* target = nullptr;
    bool content_hit = false;
    bool evicted = false;
    if (existing != nullptr) {
        // 命中已有内容（本批次未 pin）→ reuse，不另开槽（共用一个槽位、只读一次）。
        target = slots_.data() + (static_cast<std::size_t>(existing->layer) * slots_per_layer_ +
                                  existing->slot_index);
        reuse_hits_ += 1;
        content_hit = true;
    } else {
        // 空槽优先：本层第一个空槽放入新内容。
        for (int si = 0; si < slots_per_layer_; ++si) {
            VESlot& s = slots_[static_cast<std::size_t>(layer) * slots_per_layer_ + si];
            if (!s.hasContent() && s.load == VESlot::Load::Empty) {
                s.content = key;
                s.load = VESlot::Load::Ready;
                target = &s;
                break;
            }
        }
        if (target == nullptr) {
            // 无空槽：按驱逐策略从可驱逐槽位选受害者，只清元数据后复用（VE02 §7.2）。
            VESlot* victim = pickEvictableByPolicy(layer);
            if (victim == nullptr) {
                return fail(VESlotResult::Code::NotEvictable,
                            "layer has no empty and no evictable slot");
            }
            evictSlot(*victim);
            victim->content = key;
            victim->load = VESlot::Load::Ready;
            indexContent(*victim);
            target = victim;
            evicted = true;
        } else {
            indexContent(*target);
        }
    }
    // 占用：pin+1、记入本批次（防双重计数）。
    target->pins += 1;
    insertSortedUnique(&target->pinners, batch_id);
    target->last_used = ++clock_;  // LRU 记最近取用（越大越新）；逻辑自增，不读墙钟
    alloc_count_ += 1;

    // peakBytes 单调不减：按当前 liveBytes 刷新历史峰值（照 BufferPool::stats 口径）。
    Bytes live_now = 0;
    for (const VESlot& s : slots_) live_now += s.isLive() ? s.bytes() : Bytes{0};
    peak_bytes_ = std::max(peak_bytes_, live_now);

    VESlotResult r;
    r.code = VESlotResult::Code::Ok;
    r.layer = layer;
    r.slot_index = target->slot_index;
    r.buffer_id = target->buffer_id;
    r.content_hit = content_hit;
    r.evicted = evicted;
    r.message = (existing != nullptr) ? "reuse hit: content already present" : "placed into slot";
    return AssignResult{r, target};
}

VESlotResult VESlotPool::releaseOccupancy(int layer, int slot_index, std::uint64_t batch_id) {
    VESlot* s = const_cast<VESlot*>(getSlot(layer, slot_index));
    if (s == nullptr) {
        VESlotResult r;
        r.code = VESlotResult::Code::SlotNotFound;
        r.layer = layer;
        r.slot_index = slot_index;
        r.message = "slot not found";
        return r;
    }
    // batch_id 给出：该批次未持 pin → 幂等 no-op，不重复减 pin（先于 pins 守卫）。
    if (!containsSorted(s->pinners, batch_id)) {
        VESlotResult r;
        r.code = VESlotResult::Code::Ok;
        r.layer = layer;
        r.slot_index = slot_index;
        r.buffer_id = s->buffer_id;
        r.message = "batch not pinned (idempotent no-op)";
        return r;
    }
    eraseOne(&s->pinners, batch_id);
    if (s->pins == 0) {
        VESlotResult r;
        r.code = VESlotResult::Code::ContentMismatch;
        r.layer = layer;
        r.slot_index = slot_index;
        r.buffer_id = s->buffer_id;
        r.message = "release on unpinned slot";
        return r;
    }
    s->pins -= 1;
    free_count_ += 1;
    VESlotResult r;
    r.code = VESlotResult::Code::Ok;
    r.layer = layer;
    r.slot_index = slot_index;
    r.buffer_id = s->buffer_id;
    return r;
}

// ---------------------------------------------------------------------------
// 绑定断言 / 段绑定
// ---------------------------------------------------------------------------

VESlotResult VESlotPool::setSlotLoad(int layer, int slot_index, VESlot::Load load) {
    VESlot* s = const_cast<VESlot*>(getSlot(layer, slot_index));
    VESlotResult r;
    r.layer = layer;
    r.slot_index = slot_index;
    if (s == nullptr) {
        r.code = VESlotResult::Code::SlotNotFound;
        r.message = "slot not found";
        return r;
    }
    r.buffer_id = s->buffer_id;
    s->load = load;
    r.code = VESlotResult::Code::Ok;
    return r;
}

VESlotResult VESlotPool::invalidateContent(int layer, int slot_index) {
    VESlot* s = const_cast<VESlot*>(getSlot(layer, slot_index));
    VESlotResult r;
    r.layer = layer;
    r.slot_index = slot_index;
    if (s == nullptr) {
        r.code = VESlotResult::Code::SlotNotFound;
        r.message = "slot not found";
        return r;
    }
    r.buffer_id = s->buffer_id;
    unindexContent(*s);
    s->content.reset();
    s->load = VESlot::Load::Empty;
    r.code = VESlotResult::Code::Ok;
    return r;
}

VESlotResult VESlotPool::assertReadyFor(int layer, int expert, int slot_index) const {
    const VESlot* s = getSlot(layer, slot_index);
    VESlotResult r;
    r.layer = layer;
    r.slot_index = slot_index;
    if (s == nullptr) {
        r.code = VESlotResult::Code::SlotNotFound;
        r.message = "slot not found";
        return r;
    }
    r.buffer_id = s->buffer_id;
    if (!s->hasContent() || s->content->first != layer || s->content->second != expert) {
        r.code = VESlotResult::Code::ContentMismatch;
        r.message = "slot content != target expert";
        return r;
    }
    if (s->load != VESlot::Load::Ready) {
        r.code = VESlotResult::Code::ContentMismatch;
        r.message = "slot load not READY";
        return r;
    }
    r.code = VESlotResult::Code::Ok;
    return r;
}

VESlotResult VESlotPool::bindSegment(int layer, int slot_index,
                                     const std::vector<VEShardSource>& shards,
                                     std::vector<VESegmentAddress>* out,
                                     const std::vector<SegmentBytes>* seg_bytes) const {
    const VESlot* s = getSlot(layer, slot_index);
    VESlotResult r;
    r.layer = layer;
    r.slot_index = slot_index;
    if (s == nullptr) {
        r.code = VESlotResult::Code::SlotNotFound;
        r.message = "slot not found";
        return r;
    }
    if (static_cast<int>(shards.size()) != s->segment_count) {
        r.code = VESlotResult::Code::InvalidArgument;
        r.buffer_id = s->buffer_id;
        r.message = "shard count != segment count";
        return r;
    }
    // 逐段几何（§5.1 真实三张量）：seg_bytes 给出时每段用它自己的偏移/字节；缺省时回
    // 旧口径（每段 per_segment_bytes、段 i 相对偏移 i×per_segment_bytes），VE01/VE02/
    // VE03 既有用例逐位不变。批3 起 MoE 分派按它定位 gate/up/down 各自的第 e 个专家段。
    if (seg_bytes != nullptr && static_cast<int>(seg_bytes->size()) != s->segment_count) {
        r.code = VESlotResult::Code::InvalidArgument;
        r.buffer_id = s->buffer_id;
        r.message = "segment geometry count != segment count";
        return r;
    }
    if (out != nullptr) out->resize(static_cast<std::size_t>(s->segment_count));
    for (int seg = 0; seg < s->segment_count; ++seg) {
        // 段地址换算复用引擎段地址算法（单一来源，经 trampoline 注入，故
        // segment_address_fn_ 必非空；为空属接入方违约，确定性拒绝）。
        if (segment_address_fn_ == nullptr) {
            r.code = VESlotResult::Code::InvalidArgument;
            r.buffer_id = s->buffer_id;
            r.message = "segment address fn not injected";
            return r;
        }
        const std::uint64_t rel =
            (seg_bytes != nullptr) ? (*seg_bytes)[static_cast<std::size_t>(seg)].offset
                                   : static_cast<std::uint64_t>(seg) * s->per_segment_bytes;
        const std::uint64_t segLen =
            (seg_bytes != nullptr) ? (*seg_bytes)[static_cast<std::size_t>(seg)].nbytes
                                   : s->per_segment_bytes;
        VESegmentAddress addr;
        int addr_code = 0;
        if (!segment_address_fn_(shards[seg], rel, segLen, &addr, &addr_code)) {
            r.code = VESlotResult::Code::InvalidArgument;
            r.buffer_id = s->buffer_id;
            r.message = "segment address computation failed";
            return r;
        }
        if (out != nullptr) (*out)[seg] = addr;
    }
    r.code = VESlotResult::Code::Ok;
    r.buffer_id = s->buffer_id;
    return r;
}

// ---------------------------------------------------------------------------
// 排空断言 / 统计
// ---------------------------------------------------------------------------

VESlotResult VESlotPool::assertLayerDrained(int layer) const {
    VESlotResult r;
    r.layer = layer;
    if (layer < 0 || layer >= n_layer_) {
        r.code = VESlotResult::Code::LayerOutOfRange;
        r.message = "layer out of range";
        return r;
    }
    for (int si = 0; si < slots_per_layer_; ++si) {
        const VESlot& s = slots_[static_cast<std::size_t>(layer) * slots_per_layer_ + si];
        if (s.pins != 0 || !s.inflight.empty()) {
            r.code = VESlotResult::Code::OccupancyNotDrained;
            r.slot_index = si;
            r.buffer_id = s.buffer_id;
            r.message = "layer not drained (pins or inflight refs remain)";
            return r;
        }
    }
    r.code = VESlotResult::Code::Ok;
    return r;
}

VEBufferStats VESlotPool::stats() const {
    VEBufferStats st;
    const std::size_t n = slots_.size();
    for (std::size_t i = 0; i < n; ++i) {
        const VESlot& s = slots_[i];
        const Bytes b = s.bytes();
        if (s.isLive()) {
            st.liveCount += 1;
            st.liveBytes += b;
        } else {
            st.idleCount += 1;
            st.idleBytes += b;
        }
        if (!s.inflight.empty()) {
            st.inFlightCount += 1;
            st.inFlightBytes += b;
        }
        st.pinsTotal += s.pins;
    }
    st.allocCount = alloc_count_;
    st.freeCount = free_count_;
    st.reuseHits = reuse_hits_;
    st.evictCount = evict_count_;
    // peakBytes 单调不减（照 BufferPool::stats 口径）：峰值在 assign 时按 liveBytes
    // 刷新（见 assign），stats() 只读快照、不刷新历史——读多次峰值稳定。
    st.peakBytes = peak_bytes_;
    return st;
}

}  // namespace rt
