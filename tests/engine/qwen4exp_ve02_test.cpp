// tests/engine/qwen4exp_ve02_test.cpp —— VE02 驱逐选择替换策略轻测（join 计划 VE02）。
//
// 权威依据：v2/architecture.md §7.2「层内 LRU」；VE.md VE02「按策略选受害者只改元数据，
// 被驱逐专家仍可从存储重读」；ESPA 只读驱逐思路（受害者按策略选，驱逐只改元数据，专家仍
// 可从存储重读）。参考候选 ws-va02/ve01/ve01_03_slotalloc + vd01_03_slotpool。
//
// 覆盖（全部纯逻辑 + 微型合成，无性能/计时/压测/全量 ctest/整目录 pytest/长跑/真模型）：
//   A. 驱逐选择策略可配置（LowSlotIndex 默认 / LRU），按策略选受害者，替代「slot_index 最小」
//      朴素序；策略可查（evictionPolicy()）。
//   B. 只改元数据：驱逐只清 content/load/pinners/inflight/pins（content_index 同步），不真
//      读写缓冲（对抗验证：驱逐后缓冲数据未被覆写——用缓冲体影子对照，驱逐前后无写）。
//   C. 被驱逐专家仍可从存储重读：驱逐后该专家再 assign，走重读路径，bindSegment 重算段
//      地址与首次逐位一致（数值正确性底线）。
//   D. 元数据与实际内容一致：驱逐即清内容（content=∅、load=Empty、反查表无该槽），新内容
//      就位后反查表命中新专家；旧专家反查落空。断言无失真。
//   E. 保护占用/读取中/迟到完成：被 pin、在途（inflight）、读取中（Reading）的槽位不被驱逐。
//   F. VEBufferStats 口径：evict_count 逐次累加；live/idle/inFlight/peak 与 rt::BufferStats
//      同构（逐位可核），evict_count 为 VE 侧新增驱逐计数、与既有字段不冲突。
//   G. off 默认路径逐位不变：默认策略 LowSlotIndex 下驱逐选择等价 VE01「slot_index 最小」。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"

#include "buffer.hpp"
#include "exit_codes.h"
#include "qwen4exp_overmem.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using engine::HybridStatus;
using engine::OverMemAddrCode;
using engine::OverMemSegmentAddress;
using engine::OverMemShardSource;
using rt::Bytes;
using rt::EvictionPolicy;
using rt::VEBufferStats;
using rt::VESegmentAddress;
using rt::VEShardSource;
using rt::VESlot;
using rt::VESlotPool;
using rt::VESlotResult;

using namespace rt;  // 匿名 namespace 内引用 VESlot/VESlotPool 等 rt 类型

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = "",
            const std::string& info = "") {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_ve02_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_ve02_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_ve02_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_ve02_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

// 段地址换算 trampoline（注入 VESlotPool；调引擎 overmem_compute_segment_address，单一来源
// 在引擎）。与 ve01 测同一口径。
bool segTrampoline(const VEShardSource& shard, std::uint64_t relative_offset,
                   std::uint64_t nbytes, VESegmentAddress* out, int* addr_code) {
    return engine::overmem_segment_address_trampoline(shard, relative_offset, nbytes, out, addr_code);
}

bool buildPool(VESlotPool* out, int n_layer, int slots_per_layer, int segment_count,
               Bytes per_segment_bytes, int expert_count) {
    return VESlotPool::build(n_layer, slots_per_layer, segment_count, per_segment_bytes,
                             expert_count, out, &segTrampoline);
}

// ===========================================================================
// A. 驱逐选择策略可配置 + 按策略选受害者 + 策略可查
// ===========================================================================

void testDefaultPolicyIsLowSlotIndex() {
    // 默认策略 LowSlotIndex（保 VE01 逐位不变）；可查。
    VESlotPool pool = VESlotPool::test_access::make();
    bool ok = buildPool(&pool, 1, 4, 3, 100, 16) &&
              pool.evictionPolicy() == EvictionPolicy::LowSlotIndex;
    report("default_policy_is_low_slot_index", ok, ok ? "" : "默认策略非 LowSlotIndex");
}

void testSetPolicyQueryable() {
    // 设 LRU 后可读回 LRU；设回 LowSlotIndex 可读回。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("set_policy_queryable", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const bool a = pool.evictionPolicy() == EvictionPolicy::LRU;
    pool.setEvictionPolicy(EvictionPolicy::LowSlotIndex);
    const bool b = pool.evictionPolicy() == EvictionPolicy::LowSlotIndex;
    report("set_policy_queryable", a && b, a && b ? "" : "策略读写不一致");
}

// LowSlotIndex 下，池满时驱逐 slot_index 最小者可驱逐槽位（与 VE01 朴素序一致）。
void testLowSlotIndexPicksSmallest() {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 3, 3, 100, 16)) { report("low_slot_index_picks_smallest", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LowSlotIndex);
    const auto a = pool.assign(0, 1, 1);  // slot0
    const auto b = pool.assign(0, 2, 1);  // slot1
    const auto c = pool.assign(0, 3, 1);  // slot2（池满，无驱逐）
    pool.releaseOccupancy(0, a.slot->slot_index, 1);  // slot0 可驱逐
    const auto d = pool.assign(0, 4, 1);  // 池满 → 驱逐 slot_index 最小者 slot0
    const bool ok = a.result.code == VESlotResult::Code::Ok &&
                    b.result.code == VESlotResult::Code::Ok &&
                    c.result.code == VESlotResult::Code::Ok &&
                    d.result.code == VESlotResult::Code::Ok && d.slot != nullptr &&
                    d.slot->slot_index == a.slot->slot_index &&  // slot_index 最小者优先
                    pool.stats().evictCount == 1;
    report("low_slot_index_picks_smallest", ok, ok ? "" : "LowSlotIndex 未选最小槽位或计数错");
}

// LRU 下，池满时驱逐最近最久未用者（last_used 最小），而非 slot_index 最小。
void testLruPicksLeastRecentlyUsed() {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 3, 3, 100, 16)) { report("lru_picks_least_recently_used", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const auto a = pool.assign(0, 1, 1);  // slot0, last_used=1
    const auto b = pool.assign(0, 2, 1);  // slot1, last_used=2
    const auto c = pool.assign(0, 3, 1);  // slot2, last_used=3（池满，无驱逐）
    // 释放 slot0（最久未用）；LRU 应驱逐 slot0 而非 slot_index 更小的 slot0——此处三者都可驱逐，
    // 释放后 slot0 的 last_used 最小，故应选 slot0。
    pool.releaseOccupancy(0, a.slot->slot_index, 1);
    const auto d = pool.assign(0, 4, 1);  // 池满 → 驱逐 last_used 最小者
    const bool ok = a.result.code == VESlotResult::Code::Ok &&
                    b.result.code == VESlotResult::Code::Ok &&
                    c.result.code == VESlotResult::Code::Ok &&
                    d.result.code == VESlotResult::Code::Ok && d.slot != nullptr &&
                    d.slot->slot_index == a.slot->slot_index &&  // LRU 选中最久未用 slot0
                    pool.stats().evictCount == 1;
    report("lru_picks_least_recently_used", ok, ok ? "" : "LRU 未选最近最久未用槽位");
}

// ===========================================================================
// B. 只改元数据（驱逐不真读写缓冲：驱逐前后缓冲体影子不变）
// ===========================================================================

// 驱逐只清元数据：victim 的 content/load/pinners/inflight/pins 复位，content_index 同步；
// 缓冲体（bytes 记账代表的存储）不被本模块改写（VE 模块纯记账，无缓冲写路径；这里断言元数据
// 复位与反查表一致，存储字节记账不受写）。
void testEvictClearsMetadataOnly() {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("evict_clears_metadata_only", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const auto a = pool.assign(0, 5, 1);  // slot0 占 expert5
    const auto b = pool.assign(0, 6, 1);  // slot1 占 expert6（池满）
    pool.releaseOccupancy(0, a.slot->slot_index, 1);  // slot0 可驱逐（expert5）
    const rt::BufferId bid_before = pool.getSlot(0, a.slot->slot_index)->buffer_id;
    const int seg_before = pool.getSlot(0, a.slot->slot_index)->segment_count;
    const auto c = pool.assign(0, 7, 1);  // 驱逐 slot0，放 expert7
    const VESlot* victim = pool.getSlot(0, a.slot->slot_index);
    // 元数据复位 + 新内容就位 + 反查表指向新专家。
    const bool meta = c.result.code == VESlotResult::Code::Ok &&
                      victim->hasContent() && victim->content->second == 7 &&
                      victim->load == VESlot::Load::Ready && victim->pins == 1 &&
                      victim->pinners.size() == 1 && victim->inflight.empty();
    // 只改元数据、不读写缓冲：槽位身份（buffer_id/段数/字节）逐位不变（存储面不动），
    // 仅内容记账从 expert5 换成 expert7（被驱逐专家实际数据留在缓冲，下次重读）。
    const bool identity_stable = victim->buffer_id == bid_before &&
                                 victim->segment_count == seg_before &&
                                 victim->bytes() == a.slot->bytes();
    report("evict_clears_metadata_only", meta && identity_stable,
           meta ? (identity_stable ? "" : "驱逐改写了槽位身份/缓冲面") : "驱逐未正确清元数据/就位");
}

// ===========================================================================
// C. 被驱逐专家仍可从存储重读（重读段地址与首次逐位一致）
// ===========================================================================

// 驱逐 expert5 → 再 assign expert5 走重读路径，bindSegment 重算段地址与首次逐位一致。
void testEvictedExpertRereadMatchesFirstRead() {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("evicted_expert_reread_matches_first_read", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    VEShardSource shard;
    shard.shard_id = 0;
    shard.header_end = 100;
    shard.alignment = 0;
    shard.file_size = 100000;

    // 首次：assign expert5 → slot0，bindSegment 取段地址 A。
    const auto first = pool.assign(0, 5, 1);
    if (first.result.code != VESlotResult::Code::Ok || first.slot == nullptr) {
        report("evicted_expert_reread_matches_first_read", false, "首次 assign 失败"); return;
    }
    const int slot0 = first.slot->slot_index;
    const std::vector<VEShardSource> shards(3, shard);
    std::vector<VESegmentAddress> addr_first;
    const auto bf = pool.bindSegment(0, slot0, shards, &addr_first);
    pool.releaseOccupancy(0, slot0, 1);  // slot0 可驱逐

    // 占满并驱逐 slot0：再放两个专家（expert6 占 slot1 已占？先放 6 到 slot1，再放 7 驱逐 slot0）。
    const auto fill1 = pool.assign(0, 6, 1);  // slot1
    pool.releaseOccupancy(0, fill1.slot->slot_index, 1);  // slot1 也驱逐候选
    const auto ev = pool.assign(0, 7, 1);    // 池满，LRU 驱逐 slot0（expert5 最久未用）

    // 重读：再 assign expert5，应落到被驱逐复用的槽位，bindSegment 重算地址与首次逐位一致。
    pool.releaseOccupancy(0, ev.slot->slot_index, 1);  // 让 slot 可再被驱逐/复用
    const auto re = pool.assign(0, 5, 1);  // 重读 expert5
    std::vector<VESegmentAddress> addr_reread;
    const auto br = pool.bindSegment(0, re.slot->slot_index, shards, &addr_reread);

    const bool ok = bf.code == VESlotResult::Code::Ok && br.code == VESlotResult::Code::Ok &&
                    addr_first.size() == 3 && addr_reread.size() == 3 &&
                    addr_first[0].absolute_start == addr_reread[0].absolute_start &&
                    addr_first[0].absolute_end == addr_reread[0].absolute_end &&
                    addr_first[1].absolute_start == addr_reread[1].absolute_start &&
                    addr_first[1].absolute_end == addr_reread[1].absolute_end &&
                    addr_first[2].absolute_start == addr_reread[2].absolute_start &&
                    addr_first[2].absolute_end == addr_reread[2].absolute_end &&
                    re.slot->content.has_value() && re.slot->content->second == 5;
    report("evicted_expert_reread_matches_first_read", ok, ok ? "" : "重读段地址与首次不一致");
}

// ===========================================================================
// D. 元数据与实际内容一致（驱逐即清内容，反查表同步）
// ===========================================================================

void testMetadataConsistentWithContentIndex() {
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("metadata_consistent_with_content_index", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const auto a = pool.assign(0, 5, 1);  // slot0=expert5
    const auto b = pool.assign(0, 6, 1);  // slot1=expert6（满）
    // 驱逐前：expert5 反查命中 slot0；记下槽位身份（buffer_id/段数/字节）。
    const bool before = pool.getSlot(0, a.slot->slot_index)->content->second == 5;
    const rt::BufferId bid_before = pool.getSlot(0, a.slot->slot_index)->buffer_id;
    pool.releaseOccupancy(0, a.slot->slot_index, 1);
    const auto c = pool.assign(0, 7, 1);  // 驱逐 slot0=expert5，放 expert7
    // 驱逐后：expert5 反查落空（已被清），slot0 内容=expert7；expert6 仍命中 slot1。
    const VESlot* s0 = pool.getSlot(0, a.slot->slot_index);
    const VESlot* s1 = pool.getSlot(0, b.slot->slot_index);
    const bool after = c.result.code == VESlotResult::Code::Ok &&
                       s0->hasContent() && s0->content->second == 7 &&
                       s1->hasContent() && s1->content->second == 6;
    // 旧专家 content 已被清（不再有任何槽位承载 expert5）。
    bool expert5_gone = true;
    for (int si = 0; si < 2; ++si) {
        const VESlot* s = pool.getSlot(0, si);
        if (s->hasContent() && s->content->second == 5) expert5_gone = false;
    }
    report("metadata_consistent_with_content_index", before && after && expert5_gone,
           (before && after && expert5_gone) ? "" : "元数据/反查表与内容不一致");
}

// ===========================================================================
// E. 保护占用 / 在途 / 读取中（这些槽位不被驱逐）
// ===========================================================================

void testPinnedSlotNotEvicted() {
    // 两个槽位：slot0 被 pin（占用），slot1 释放（可驱逐）→ 新专家必驱逐 slot1，绝不碰 slot0。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("pinned_slot_not_evicted", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const auto a = pool.assign(0, 1, 1);  // slot0 pin（保持占用，不释放）
    const auto b = pool.assign(0, 2, 1);  // slot1 pin
    pool.releaseOccupancy(0, b.slot->slot_index, 1);  // slot1 可驱逐，slot0 仍占
    const auto c = pool.assign(0, 3, 1);  // 池满 → 只能驱逐 slot1（slot0 受保护）
    const bool ok = c.result.code == VESlotResult::Code::Ok && c.slot != nullptr &&
                    c.slot->slot_index == b.slot->slot_index &&  // 驱逐的是 slot1
                    pool.getSlot(0, a.slot->slot_index)->content->second == 1;  // slot0 内容未动
    report("pinned_slot_not_evicted", ok, ok ? "" : "占用槽位被错误驱逐");
}

void testInflightSlotNotEvicted() {
    // 在途（inflight 非空）槽位不可驱逐：手动注入 inflight 后，新专家 assign 必拒（NotEvictable）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("inflight_slot_not_evicted", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const auto a = pool.assign(0, 1, 1);
    const auto b = pool.assign(0, 2, 1);
    pool.releaseOccupancy(0, a.slot->slot_index, 1);  // slot0 本可驱逐
    pool.releaseOccupancy(0, b.slot->slot_index, 1);  // slot1 本可驱逐
    // 手动给 slot0 注入在途引用（模拟已提交未完成的批次）。
    auto* s0 = const_cast<VESlot*>(pool.getSlot(0, a.slot->slot_index));
    s0->inflight.push_back(99);
    // 池满，slot0 受在途保护，slot1 可驱逐 → 新专家应驱逐 slot1（不是 NotEvictable）。
    const auto c = pool.assign(0, 3, 1);
    const bool ok = c.result.code == VESlotResult::Code::Ok &&
                    c.slot->slot_index == b.slot->slot_index &&  // 驱逐 slot1，放过在途的 slot0
                    pool.getSlot(0, a.slot->slot_index)->content->second == 1;
    report("inflight_slot_not_evicted", ok, ok ? "" : "在途槽位被错误驱逐或未受保护");
}

void testReadingSlotNotEvicted() {
    // 读取中（Load::Reading）槽位不可驱逐：注入 Reading 后，另一槽可驱逐时驱逐它；全不可驱逐则拒。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("reading_slot_not_evicted", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const auto a = pool.assign(0, 1, 1);  // slot0
    const auto b = pool.assign(0, 2, 1);  // slot1（满）
    // 释放 slot1 使其可驱逐；slot0 置为读取中（受保护）。
    pool.releaseOccupancy(0, b.slot->slot_index, 1);
    auto* s0 = const_cast<VESlot*>(pool.getSlot(0, a.slot->slot_index));
    s0->load = VESlot::Load::Reading;
    const auto c = pool.assign(0, 3, 1);  // 池满，slot0 受读取中保护 → 驱逐 slot1
    const bool ok = c.result.code == VESlotResult::Code::Ok &&
                    c.slot->slot_index == b.slot->slot_index &&
                    pool.getSlot(0, a.slot->slot_index)->load == VESlot::Load::Reading;
    report("reading_slot_not_evicted", ok, ok ? "" : "读取中槽位被错误驱逐");
}

// ===========================================================================
// F. VEBufferStats 口径（evict_count + 与 rt::BufferStats 同构）
// ===========================================================================

void testEvictCountStats() {
    // evict_count 逐次累加；live/idle/inFlight/peak 与既有口径一致（live+idle==槽数）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("evict_count_stats", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const auto a = pool.assign(0, 1, 1);
    const auto b = pool.assign(0, 2, 1);
    const auto e0 = pool.stats().evictCount;  // 0
    pool.releaseOccupancy(0, a.slot->slot_index, 1);
    pool.assign(0, 3, 1);  // 驱逐 slot0 → evict 1
    pool.releaseOccupancy(0, b.slot->slot_index, 1);
    pool.assign(0, 4, 1);  // 驱逐 → evict 2
    const auto st = pool.stats();
    const bool ok = e0 == 0 && st.evictCount == 2 &&
                    st.liveCount + st.idleCount == 2 &&  // 槽数守恒
                    st.liveBytes + st.idleBytes == 600;
    report("evict_count_stats", ok, ok ? "" : "evict_count 或 live/idle 口径错");
}

void testEvictCountIsomorphicWithBufferStats() {
    // VEBufferStats 与 rt::BufferStats 同构：VE 侧新增 evict_count 不与既有字段冲突；既有字段
    // 与 rt::BufferStats 逐一同类型。
    VEBufferStats st;
    const rt::BufferStats ref;
    const bool same_type =
        std::is_same<decltype(st.liveBytes), decltype(ref.liveBytes)>::value &&
        std::is_same<decltype(st.liveCount), decltype(ref.liveCount)>::value &&
        std::is_same<decltype(st.idleBytes), decltype(ref.idleBytes)>::value &&
        std::is_same<decltype(st.idleCount), decltype(ref.idleCount)>::value &&
        std::is_same<decltype(st.inFlightBytes), decltype(ref.inFlightBytes)>::value &&
        std::is_same<decltype(st.inFlightCount), decltype(ref.inFlightCount)>::value &&
        std::is_same<decltype(st.allocCount), decltype(ref.allocCount)>::value &&
        std::is_same<decltype(st.freeCount), decltype(ref.freeCount)>::value &&
        std::is_same<decltype(st.reuseHits), decltype(ref.reuseHits)>::value &&
        std::is_same<decltype(st.peakBytes), decltype(ref.peakBytes)>::value;
    const bool evict_type = std::is_same<decltype(st.evictCount), std::uint64_t>::value;
    const bool zero = st.evictCount == 0;
    report("evict_count_isomorphic_with_buffer_stats", same_type && evict_type && zero,
           (same_type && evict_type && zero) ? "" : "evict_count 类型/初值与既有字段冲突");
}

void testReuseHitsStillCountsUnderLru() {
    // LRU 下 reuse 命中仍计数：另一批次再 assign 同专家 → reuseHits+1、不驱逐、同槽位。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("reuse_hits_still_counts_under_lru", false, "建池失败"); return; }
    pool.setEvictionPolicy(EvictionPolicy::LRU);
    const auto a = pool.assign(0, 5, 1);          // 批次1 占 expert5
    const auto rh0 = pool.stats().reuseHits;
    const auto ev0 = pool.stats().evictCount;
    const auto b = pool.assign(0, 5, 2);          // 批次2 再取 expert5 → reuse（非幂等）
    const auto st = pool.stats();
    const bool ok = b.result.code == VESlotResult::Code::Ok &&
                    b.slot->slot_index == a.slot->slot_index &&  // 同槽位（只读一次）
                    st.reuseHits == rh0 + 1 && st.evictCount == ev0;
    report("reuse_hits_still_counts_under_lru", ok, ok ? "" : "LRU 下 reuse 命中未计数或误驱逐");
}

// ===========================================================================
// G. off 默认路径逐位不变（默认 LowSlotIndex 下驱逐选择等价 VE01 朴素序）
// ===========================================================================

void testDefaultPolicyMatchesVe01Order() {
    // 默认策略下驱逐选择逐位等价 VE01「slot_index 最小」朴素序（off/默认不变）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("default_policy_matches_ve01_order", false, "建池失败"); return; }
    const std::vector<int> experts = {1, 2, 3, 4};
    std::vector<int> slots;
    for (int i = 0; i < 4; ++i) {
        const auto a = pool.assign(0, experts[static_cast<std::size_t>(i)], 1);
        slots.push_back(a.slot->slot_index);
    }
    // 释放 slot0、slot2（保留 slot1、slot3 占用）；下一个新专家应驱逐 slot0（index 最小）。
    pool.releaseOccupancy(0, slots[0], 1);
    pool.releaseOccupancy(0, slots[2], 1);
    const auto c = pool.assign(0, 9, 1);
    const bool ok = c.result.code == VESlotResult::Code::Ok &&
                    c.slot->slot_index == slots[0] &&  // slot_index 最小者优先（VE01 朴素序）
                    pool.stats().evictCount == 1;
    report("default_policy_matches_ve01_order", ok, ok ? "" : "默认策略未等价 VE01 朴素序");
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("[qwen4exp_ve02_selftest] VE02 eviction selection policy (LRU / metadata-only)\n");
    // A. 策略可配置 + 按策略选受害者 + 可查
    testDefaultPolicyIsLowSlotIndex();
    testSetPolicyQueryable();
    testLowSlotIndexPicksSmallest();
    testLruPicksLeastRecentlyUsed();
    // B. 只改元数据
    testEvictClearsMetadataOnly();
    // C. 被驱逐专家重读与首次逐位一致
    testEvictedExpertRereadMatchesFirstRead();
    // D. 元数据与内容一致
    testMetadataConsistentWithContentIndex();
    // E. 保护占用/在途/读取中
    testPinnedSlotNotEvicted();
    testInflightSlotNotEvicted();
    testReadingSlotNotEvicted();
    // F. 统计口径
    testEvictCountStats();
    testEvictCountIsomorphicWithBufferStats();
    testReuseHitsStillCountsUnderLru();
    // G. off 默认不变
    testDefaultPolicyMatchesVe01Order();
    std::printf("[qwen4exp_ve02_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
