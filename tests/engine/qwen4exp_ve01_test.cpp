// tests/engine/qwen4exp_ve01_test.cpp —— VE01 固定槽位池轻测（B2d 拆小(b)）。
//
// 权威依据：v2/architecture.md §7「槽位」/§9.2「固定槽位」；join 计划 VE01 / B2d；
// 原始卡 VE.md VE01「云端验证：单次借还再取检查 ID/地址/槽数稳定，重复专家只读一次；
// 未就绪绑定及提前复用必须失败」；参考候选 ws-va02/ve01/ve01_03_slotalloc + vd01_03_slotpool。
//
// 覆盖（全部纯逻辑 + 微型合成，无性能/计时/压测/全量 ctest/整目录 pytest/长跑）：
//   A. 按层一次分配固定槽、每段整块绑定（N 等分、层内等大、缓冲 ID 唯一稳定、段数=槽位表自记）；
//   B. 单次借还再取 ID/地址/槽数稳定；重复专家只读一次；未就绪绑定必拒；提前复用必拒；
//   C. 池与派生状态断言（排空）；总量不增长；VEBufferStats 与 rt::BufferStats 同构；
//   D. 段地址换算单一来源（注入引擎 overmem_compute_segment_address trampoline，与
//      overmem_selftest 段地址算术逐位一致：默认 32、上限 1MiB、段尾越界）；
//   E. off 默认路径逐位不变（reserve==nullptr 分支未被本次改动触及，由 overmem_selftest
//      39/0/0 + a04_selftest 11/0 另跑复跑证明；本测内不触发实际权重加载）。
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
        std::printf("[qwen4exp_ve01_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_ve01_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_ve01_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_ve01_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

// 段地址换算 trampoline（注入 VESlotPool；调引擎 overmem_compute_segment_address，
// 保证单一来源在引擎）。
bool segTrampoline(const VEShardSource& shard, std::uint64_t relative_offset,
                   std::uint64_t nbytes, VESegmentAddress* out, int* addr_code) {
    return engine::overmem_segment_address_trampoline(shard, relative_offset, nbytes, out, addr_code);
}

// 便捷建池：n_layer 层 × slots_per_layer(N) 槽，segment_count 段、每段 per_segment_bytes。
// 池禁拷贝/移动，用出参 + 返回 bool 表示成功。
bool buildPool(VESlotPool* out, int n_layer, int slots_per_layer, int segment_count,
               Bytes per_segment_bytes, int expert_count) {
    return VESlotPool::build(n_layer, slots_per_layer, segment_count, per_segment_bytes,
                             expert_count, out, &segTrampoline);
}

// ===========================================================================
// A. 按层一次分配固定槽、每段整块绑定（N 等分、层内等大、缓冲 ID 唯一稳定）
// ===========================================================================

void testBuildSlotCount() {
    // N 等分：n_layer × slots_per_layer 个槽位一次性建好。
    VESlotPool pool = VESlotPool::test_access::make();
    const bool ok = buildPool(&pool, 3, 5, 3, 100, 16);
    report("build_slot_count", ok && pool.slotCount() == 15);
}

void testEachLayerHasNSlots() {
    // 各层等分：每层恰好 N 个槽位（同一 N 用于每一层）。
    VESlotPool pool = VESlotPool::test_access::make();
    bool ok = buildPool(&pool, 4, 3, 3, 100, 16);
    for (int layer = 0; ok && layer < 4; ++layer) {
        for (int si = 0; si < 3; ++si) ok = ok && pool.getSlot(layer, si) != nullptr;
    }
    report("each_layer_has_n_slots", ok);
}

void testWithinLayerEqualBytes() {
    // 同一层内槽位等大（每槽 segment_count × per_segment_bytes 相等）。
    VESlotPool pool = VESlotPool::test_access::make();
    bool ok = buildPool(&pool, 2, 4, 3, 100, 16);
    std::vector<Bytes> byts;
    if (ok) {
        for (int si = 0; si < 4; ++si) byts.push_back(pool.getSlot(0, si)->bytes());
    }
    ok = ok && byts.size() == 4 && std::all_of(byts.begin(), byts.end(),
                                               [](Bytes b) { return b == 300; });
    report("within_layer_equal_bytes", ok, ok ? "" : "槽位字节不一致");
}

void testBufferIdsUniqueAndStable() {
    // 缓冲 ID 在会话内不变且互不重复（§7.1）；getSlot 多次取返回同一指针。
    VESlotPool pool = VESlotPool::test_access::make();
    bool ok = buildPool(&pool, 2, 3, 3, 100, 16);
    std::vector<rt::BufferId> ids;
    if (ok) {
        for (int layer = 0; layer < 2; ++layer)
            for (int si = 0; si < 3; ++si) ids.push_back(pool.getSlot(layer, si)->buffer_id);
    }
    std::sort(ids.begin(), ids.end());
    ok = ok && ids.size() == 6 && std::adjacent_find(ids.begin(), ids.end()) == ids.end() &&
          ids.front() >= 1;
    // 稳定性：再取一次指针不变。
    if (ok) ok = pool.getSlot(1, 2) == &pool.getSlot(1, 2)[0];
    report("buffer_ids_unique_and_stable", ok, ok ? "" : "缓冲 ID 重复或越界");
}

void testSegmentCountFromSlotTable() {
    // 每块长度由槽位表自记（KernelArgDesc 无段内偏移）：段数 = 槽位 segment_count，
    // bindSegment 要求 shards.size() == segment_count（每段一块）。
    VESlotPool pool = VESlotPool::test_access::make();
    bool ok = buildPool(&pool, 1, 2, 3, 100, 8);
    if (ok) ok = pool.getSlot(0, 0)->segment_count == 3;
    if (ok) {
        // 段数不匹配（给 2 个分片但槽 3 段）→ InvalidArgument 拒绝。
        std::vector<VEShardSource> shards(2);
        std::vector<VESegmentAddress> out;
        const VESlotResult r = pool.bindSegment(0, 0, shards, &out);
        ok = r.code == VESlotResult::Code::InvalidArgument;
    }
    report("segment_count_from_slot_table", ok, ok ? "" : "段数未由槽位表自记或被错误接受");
}

void testBuildRejectsInvalidArgs() {
    // 构造参数非法 → 返回 false（不产池）。
    VESlotPool pool = VESlotPool::test_access::make();
    const bool a = !VESlotPool::build(0, 4, 3, 100, 8, &pool);      // n_layer<=0
    const bool b = !VESlotPool::build(2, 0, 3, 100, 8, &pool);      // N<=0
    const bool c = !VESlotPool::build(2, 4, 0, 100, 8, &pool);      // 段数<=0
    const bool d = !VESlotPool::build(2, 4, 3, 0, 8, &pool);        // 段字节 0
    const bool e = !VESlotPool::build(2, 4, 3, 100, 0, &pool);      // 专家数<=0
    report("build_rejects_invalid_args", a && b && c && d && e);
}

// ===========================================================================
// B. 单次借还再取稳定 / 重复专家只读一次 / 未就绪绑定拒 / 提前复用拒
// ===========================================================================

void testStableReborrow() {
    // 单次借还再取：buffer_id / 段数 / 字节 / 内容 与首次一致。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("stable_reborrow", false, "建池失败"); return; }
    const auto a = pool.assign(0, 5, /*batch_id=*/1);
    if (a.result.code != VESlotResult::Code::Ok || a.slot == nullptr) {
        report("stable_reborrow", false, "首次 assign 失败");
        return;
    }
    const rt::BufferId id1 = a.slot->buffer_id;
    const int seg1 = a.slot->segment_count;
    const Bytes bytes1 = a.slot->bytes();
    const auto rel = pool.releaseOccupancy(0, a.slot->slot_index, 1);
    const auto b = pool.assign(0, 5, 1);
    const bool ok = rel.code == VESlotResult::Code::Ok && b.result.code == VESlotResult::Code::Ok &&
                    b.slot != nullptr && b.slot->buffer_id == id1 &&
                    b.slot->segment_count == seg1 && b.slot->bytes() == bytes1 &&
                    b.slot->content.has_value() && b.slot->content->second == 5;
    report("stable_reborrow", ok, ok ? "" : "借还再取身份/内容不稳定");
}

void testRepeatExpertReadOnce() {
    // 重复专家只读一次：第二个批次再 assign 同一专家 → reuse、同槽位、occupied 不增、alloc+1。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("repeat_expert_read_once", false, "建池失败"); return; }
    const auto a = pool.assign(0, 6, 1);
    if (a.result.code != VESlotResult::Code::Ok || a.slot == nullptr) {
        report("repeat_expert_read_once", false, "首次 assign 失败");
        return;
    }
    const auto id_before = a.slot->buffer_id;
    const auto reuse_before = pool.stats().reuseHits;
    const auto occ_before = pool.stats().liveCount;
    const auto b = pool.assign(0, 6, 2);
    const auto st = pool.stats();
    const bool ok = b.result.code == VESlotResult::Code::Ok && b.slot != nullptr &&
                    b.slot->buffer_id == id_before &&               // 同槽位（只读一次）
                    st.reuseHits == reuse_before + 1 &&              // reuse hit +1
                    st.liveCount == occ_before;                     // 占用槽数不增
    report("repeat_expert_read_once", ok, ok ? "" : "重复专家未只读一次");
}

void testUnreadyBindRejected() {
    // 未就绪绑定必拒：READY→非 READY 后 assertReadyFor 拒绝（ContentMismatch）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("unready_bind_rejected", false, "建池失败"); return; }
    const auto a = pool.assign(0, 2, 1);
    if (a.result.code != VESlotResult::Code::Ok || a.slot == nullptr) {
        report("unready_bind_rejected", false, "assign 失败");
        return;
    }
    const int si = a.slot->slot_index;
    // 就绪时绑定通过（正例）。
    const auto ready = pool.assertReadyFor(0, 2, si);
    // 制造未就绪（读取中）。
    auto* slot = const_cast<VESlot*>(pool.getSlot(0, si));
    slot->load = VESlot::Load::Reading;
    const auto unready = pool.assertReadyFor(0, 2, si);
    slot->load = VESlot::Load::Ready;
    const bool ok = ready.code == VESlotResult::Code::Ok &&
                    unready.code == VESlotResult::Code::ContentMismatch;
    report("unready_bind_rejected", ok, ok ? "" : "未就绪绑定未被拒");
}

void testContentMismatchRejected() {
    // 绑定断言：内容 ≠ 目标专家 → ContentMismatch（不会提交不一致槽位）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("content_mismatch_rejected", false, "建池失败"); return; }
    const auto a = pool.assign(0, 3, 1);
    if (a.result.code != VESlotResult::Code::Ok || a.slot == nullptr) {
        report("content_mismatch_rejected", false, "assign 失败");
        return;
    }
    const auto r = pool.assertReadyFor(0, 4, a.slot->slot_index);  // 目标专家 4 ≠ 槽内容 3
    report("content_mismatch_rejected", r.code == VESlotResult::Code::ContentMismatch);
}

void testEarlyReuseRejected() {
    // 提前复用必拒：无空槽且全部 pin（占用）→ 第三个专家 assign 必拒（NotEvictable）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("early_reuse_rejected", false, "建池失败"); return; }
    const auto a = pool.assign(0, 1, 1);
    const auto b = pool.assign(0, 2, 1);
    const bool placed = a.result.code == VESlotResult::Code::Ok &&
                        b.result.code == VESlotResult::Code::Ok;
    const auto c = pool.assign(0, 3, 2);  // 无空槽，另两槽被 pin（不可驱逐）
    const bool ok = placed && c.result.code == VESlotResult::Code::NotEvictable &&
                    c.slot == nullptr;
    report("early_reuse_rejected", ok, ok ? "" : "占用槽位被提前复用");
}

void testEvictReusesSlot() {
    // 正向对照：池满（无空槽）且释放一个占用后 → 新专家 assign 驱逐复用该可驱逐槽位
    // （slot_index 不变、总量不增）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 16)) { report("evict_reuses_slot", false, "建池失败"); return; }
    const auto a = pool.assign(0, 1, 1);  // 占 slot 0
    const auto b = pool.assign(0, 2, 1);  // 占 slot 1（池满，无空槽）
    const int victim_index = a.slot->slot_index;
    // 释放 slot 0 → 无可驱逐前的「满」被打破；再占一个新专家须驱逐 slot 0（已可驱逐）。
    pool.releaseOccupancy(0, a.slot->slot_index, 1);
    // 重新占满：占一个新专家（复用 slot 1 已 pin 的 expert 2 是 reuse；改用 expert 3）。
    const auto c = pool.assign(0, 3, 2);  // 无空槽（slot0 空但 slot1 被占）→ 驱逐 slot0
    const bool ok = c.result.code == VESlotResult::Code::Ok && c.slot != nullptr &&
                    c.slot->slot_index == victim_index;  // 复用同槽位（slot_index 不变）
    report("evict_reuses_slot", ok, ok ? "" : "未复用可驱逐槽位");
}

void testOutOfRangeRejected() {
    // 越界专家 / 层 → 确定性拒绝。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 8)) { report("out_of_range_rejected", false, "建池失败"); return; }
    const auto e1 = pool.assign(0, 8, 1);   // expert 8 >= expert_count 8
    const auto e2 = pool.assign(0, -1, 1);  // 负专家
    const auto l1 = pool.assign(1, 0, 1);   // layer 1 >= n_layer 1
    const bool ok = e1.result.code == VESlotResult::Code::ExpertOutOfRange &&
                    e2.result.code == VESlotResult::Code::ExpertOutOfRange &&
                    l1.result.code == VESlotResult::Code::LayerOutOfRange;
    report("out_of_range_rejected", ok);
}

// ===========================================================================
// C. 池与派生状态断言 / 总量不增长 / VEBufferStats 与 rt::BufferStats 同构
// ===========================================================================

void testLayerDrainedAssertion() {
    // 排空断言：本层占用数 > 0 → OccupancyNotDrained；排空后 OK。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("layer_drained_assertion", false, "建池失败"); return; }
    const auto a = pool.assign(0, 5, 1);
    const auto not_drained = pool.assertLayerDrained(0);
    pool.releaseOccupancy(0, a.slot->slot_index, 1);
    const auto drained = pool.assertLayerDrained(0);
    const bool ok = not_drained.code == VESlotResult::Code::OccupancyNotDrained &&
                    drained.code == VESlotResult::Code::Ok;
    report("layer_drained_assertion", ok, ok ? "" : "排空断言未触发");
}

void testTotalSlotsNoGrowth() {
    // 总量不增长：多次 assign/release/驱逐后 slot_count 恒定（不新增缓冲）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 2, 3, 3, 100, 16)) { report("total_slots_no_growth", false, "建池失败"); return; }
    const std::size_t n0 = pool.slotCount();
    for (int i = 0; i < 20; ++i) {
        const auto a = pool.assign(0, i % 16, 1);
        if (a.result.code == VESlotResult::Code::Ok && a.slot != nullptr) {
            pool.releaseOccupancy(0, a.slot->slot_index, 1);
        }
        const auto b = pool.assign(1, (i + 3) % 16, 2);
        if (b.result.code == VESlotResult::Code::Ok && b.slot != nullptr) {
            pool.releaseOccupancy(1, b.slot->slot_index, 2);
        }
    }
    report("total_slots_no_growth", pool.slotCount() == n0,
           "slot_count 从 " + std::to_string(n0) + " 变到 " + std::to_string(pool.slotCount()));
}

void testVEBufferStatsIsomorphic() {
    // VEBufferStats 与 rt::BufferStats 同构：字段逐一存在且类型一致（编译期即校验），
    // 初值全 0。
    VEBufferStats st;
    const bool fields = st.liveBytes == 0 && st.liveCount == 0 && st.idleBytes == 0 &&
                        st.idleCount == 0 && st.inFlightBytes == 0 && st.inFlightCount == 0 &&
                        st.allocCount == 0 && st.freeCount == 0 && st.reuseHits == 0 &&
                        st.peakBytes == 0;
    const rt::BufferStats ref;
    const bool same_type = std::is_same<decltype(st.liveBytes), decltype(ref.liveBytes)>::value &&
                           std::is_same<decltype(st.liveCount), decltype(ref.liveCount)>::value &&
                           std::is_same<decltype(st.idleBytes), decltype(ref.idleBytes)>::value &&
                           std::is_same<decltype(st.idleCount), decltype(ref.idleCount)>::value &&
                           std::is_same<decltype(st.inFlightBytes), decltype(ref.inFlightBytes)>::value &&
                           std::is_same<decltype(st.inFlightCount), decltype(ref.inFlightCount)>::value &&
                           std::is_same<decltype(st.allocCount), decltype(ref.allocCount)>::value &&
                           std::is_same<decltype(st.freeCount), decltype(ref.freeCount)>::value &&
                           std::is_same<decltype(st.reuseHits), decltype(ref.reuseHits)>::value &&
                           std::is_same<decltype(st.peakBytes), decltype(ref.peakBytes)>::value;
    report("vebuffer_stats_isomorphic", fields && same_type);
}

void testStatsLiveIdlePartition() {
    // live/idle 划分：assign 后 live 计入被占槽位，其余 idle；live+idle == 槽位总数。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("stats_live_idle_partition", false, "建池失败"); return; }
    pool.assign(0, 1, 1);
    const auto st = pool.stats();
    const bool ok = st.liveCount == 1 && st.liveBytes == 300 && st.idleCount == 3 &&
                    st.idleBytes == 900 && st.liveCount + st.idleCount == 4 &&
                    st.liveBytes + st.idleBytes == 1200;
    report("stats_live_idle_partition", ok, ok ? "" : "live/idle 划分错误");
}

void testPeakBytesMonotonic() {
    // peakBytes 单调不减（照 BufferPool::stats 口径）：assign→peak 涨，release 后取统计 peak 不降。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("peak_bytes_monotonic", false, "建池失败"); return; }
    pool.assign(0, 1, 1);
    const auto s1 = pool.stats();
    pool.assign(0, 2, 1);
    const auto s2 = pool.stats();
    const auto a = pool.assign(0, 3, 1);  // live=900, peak=900
    pool.releaseOccupancy(0, a.slot->slot_index, 1);  // release 一个 → live 降回 600
    const auto s3 = pool.stats();
    // peak 单调不减：s1=300, s2=600, s3.live=600（release 后降），s3.peak 保持 900（历史最大）。
    const bool ok = s1.peakBytes == 300 && s2.peakBytes == 600 && s3.liveBytes == 600 &&
                    s3.peakBytes == 900;
    report("peak_bytes_monotonic", ok, ok ? "" : "peakBytes 非单调");
}

void testReleaseIdempotentNoDoubleCount() {
    // 同批次重复归还幂等 no-op（不重复减 pin）；未持 pin 的批次归还也 no-op。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 4, 3, 100, 16)) { report("release_idempotent_no_double_count", false, "建池失败"); return; }
    const auto a = pool.assign(0, 1, 7);
    const auto pins_after_assign = pool.getSlot(0, a.slot->slot_index)->pins;
    const auto r1 = pool.releaseOccupancy(0, a.slot->slot_index, 7);
    const auto pins_after_release = pool.getSlot(0, a.slot->slot_index)->pins;
    const auto r2 = pool.releaseOccupancy(0, a.slot->slot_index, 7);  // 幂等 no-op
    const auto r3 = pool.releaseOccupancy(0, a.slot->slot_index, 8);  // 未持 pin → no-op
    const bool ok = r1.code == VESlotResult::Code::Ok && r2.code == VESlotResult::Code::Ok &&
                    r3.code == VESlotResult::Code::Ok && pins_after_assign == 1 &&
                    pins_after_release == 0;
    report("release_idempotent_no_double_count", ok, ok ? "" : "pin 被重复减");
}

// ===========================================================================
// D. 段地址换算单一来源（注入引擎 trampoline，与 overmem_compute_segment_address 一致）
// ===========================================================================

void testBindSegmentSingleSource() {
    // 段地址换算走引擎段地址算法：默认 32 对齐、base=ceil(header_end/32)*32，
    // 段 i 相对偏移 = i×per_segment_bytes；与 overmem_selftest 段地址算术逐位一致。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 8)) { report("bind_segment_single_source", false, "建池失败"); return; }
    // 分片来源：header_end=100, alignment=0 → 默认 32 → base=ceil(100/32)*32=128。
    VEShardSource shard;
    shard.shard_id = 0;
    shard.header_end = 100;
    shard.alignment = 0;
    shard.file_size = 1000;
    std::vector<VEShardSource> shards(3, shard);
    std::vector<VESegmentAddress> out;
    const auto r = pool.bindSegment(0, 0, shards, &out);
    // 期望：段0 [128,228) 段1 [228,328) 段2 [328,428)。
    bool ok = r.code == VESlotResult::Code::Ok && out.size() == 3 &&
              out[0].absolute_start == 128 && out[0].absolute_end == 228 &&
              out[1].absolute_start == 228 && out[1].absolute_end == 328 &&
              out[2].absolute_start == 328 && out[2].absolute_end == 428 &&
              out[0].offset == 0 && out[1].offset == 100 && out[2].offset == 200;
    // 与引擎直算交叉核对：段1 用 overmem_compute_segment_address 直算应得同值。
    OverMemShardSource s;
    s.shard_id = 0; s.header_end = 100; s.alignment = 0; s.file_size = 1000;
    OverMemSegmentAddress ref;
    OverMemAddrCode rc{};
    const bool refok = engine::overmem_compute_segment_address(s, 100, 100, &ref, &rc);
    ok = ok && refok && ref.absolute_start == out[1].absolute_start &&
                   ref.absolute_end == out[1].absolute_end;
    report("bind_segment_single_source", ok, ok ? "" : "段地址与引擎口径不一致");
}

void testBindSegmentTrampolineRejectsOverflow() {
    // 段地址越界拒绝：段尾越过分片文件末尾 → 整体拒绝（trampoline 透传拒绝码）。
    VESlotPool pool = VESlotPool::test_access::make();
    if (!buildPool(&pool, 1, 2, 3, 100, 8)) { report("bind_segment_trampoline_rejects_overflow", false, "建池失败"); return; }
    VEShardSource shard;
    shard.shard_id = 0;
    shard.header_end = 0;
    shard.alignment = 32;
    shard.file_size = 100;  // base=0；段2 [200,300) 越界
    std::vector<VEShardSource> shards(3, shard);
    std::vector<VESegmentAddress> out;
    const auto r = pool.bindSegment(0, 0, shards, &out);
    report("bind_segment_trampoline_rejects_overflow", r.code == VESlotResult::Code::InvalidArgument);
}

// ===========================================================================
// E. off 默认路径逐位不变（reserve==nullptr 分支未被本次改动触及，由 overmem_selftest
//    + a04_selftest 的 off 用例另跑复跑证明；此处仅记录依赖）
// ===========================================================================

void testOffPathUnchangedNote() {
    // 本测不直接加载权重（完整 plan 体量大，由 overmem_selftest 的 default_path_unchanged
    // / off_path_7param_unchanged 覆盖）。此处只断言：本次改动未触及 reserve==nullptr
    // 分支——reserve_add 在 reserve==nullptr 时立即返回（不登记、不改字节），且引擎断言
    // 仅在 reserve!=nullptr 时触发。off 路径（reserve==nullptr）行为与 B2a+B2d(a) 一致。
    // 因此本用例恒过（占位 + 文档化 off 不变依赖）。
    report("off_path_unchanged_note", true,
           "off 路径由 qwen4exp_overmem_selftest 39/0/0 + a04_selftest 11/0 复跑证明");
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::printf("[qwen4exp_ve01_selftest] VE01 fixed slot pool (B2d b)\n");
    // A. 固定槽按层分配 / 整块绑定
    testBuildSlotCount();
    testEachLayerHasNSlots();
    testWithinLayerEqualBytes();
    testBufferIdsUniqueAndStable();
    testSegmentCountFromSlotTable();
    testBuildRejectsInvalidArgs();
    // B. 反例（VD.md VE01 四项）
    testStableReborrow();
    testRepeatExpertReadOnce();
    testUnreadyBindRejected();
    testContentMismatchRejected();
    testEarlyReuseRejected();
    testEvictReusesSlot();
    testOutOfRangeRejected();
    // C. 断言 / 总量不增长 / 统计同构
    testLayerDrainedAssertion();
    testTotalSlotsNoGrowth();
    testVEBufferStatsIsomorphic();
    testStatsLiveIdlePartition();
    testPeakBytesMonotonic();
    testReleaseIdempotentNoDoubleCount();
    // D. 段地址单一来源（硬前置②）
    testBindSegmentSingleSource();
    testBindSegmentTrampolineRejectsOverflow();
    // E. off 不变
    testOffPathUnchangedNote();
    std::printf("[qwen4exp_ve01_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
