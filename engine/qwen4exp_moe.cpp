// engine/qwen4exp_moe.cpp —— G07：MoE 路由（gemm/gemv → CPU softmax/top-8/
// 重归一）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2、§5.3 G07、§7.2 G07、
// §10.1-⑦、§10.2-⑬、§10.2-⑳、§3.2 档 E。

#include "qwen4exp_moe.hpp"

#include "gemm.hpp"
#include "gemm_q4_k_simdgroup.hpp"
#include "gemm_q8_0_simdgroup.hpp"
#include "gemv.hpp"
#include "h04_switch.hpp"
#include "h06_switch.hpp"
#include "deferred_batch.hpp"
#include "mul_mat_id_q4_k_simdgroup.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "qwen4exp_profile.hpp"
#include "qwen4exp_prefetch_async.hpp"
#include "force_baseline.hpp"
#include "profile.hpp"
#include "vd01_switch.hpp"
#include "vd02_switch.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace engine {

namespace {

MoeStatus okStatus(std::string_view task) {
    MoeStatus st;
    st.task = std::string(task);
    return st;
}

MoeStatus invalidArg(std::string object, std::string message, std::string_view task) {
    MoeStatus st;
    st.code = MoeCode::InvalidArgument;
    st.stage = "engine";
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

MoeStatus runtimeError(const rt::Status& rs, std::string object, std::string_view task) {
    MoeStatus st;
    st.code = MoeCode::RuntimeError;
    st.stage = "gpu";
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = rs.message;
    st.runtime = rs;
    return st;
}

// 结果清空（失败路径不留半成品）。
void clearResult(MoeRouteResult& out) { out = MoeRouteResult{}; }

// H06 grouped：调用侧按 expert_id 聚合 ids（组按 expert_id 升序，组内 slot 升序，
// 每个 slot 恰好一次；slot = t*n_used + k）。稳定排序 O(S log S)，S = tokens*n_used。
// 纯 CPU，不碰 GPU；耗时由调用点记在 profile 的 moe.h06.group_plan。
void buildMoeGroupPlan(const std::uint32_t* ids, std::uint32_t tokens, std::uint32_t n_used,
                       rt::MoeGroupPlan& out) {
    const std::size_t total = static_cast<std::size_t>(tokens) * n_used;
    out.groups.clear();
    out.slots.resize(total);
    for (std::size_t s = 0; s < total; ++s) {
        out.slots[s] = static_cast<std::uint32_t>(s);
    }
    std::stable_sort(out.slots.begin(), out.slots.end(),
                     [ids](std::uint32_t a, std::uint32_t b) { return ids[a] < ids[b]; });
    std::size_t i = 0;
    while (i < total) {
        const std::uint32_t id = ids[out.slots[i]];
        std::size_t j = i + 1;
        while (j < total && ids[out.slots[j]] == id) {
            ++j;
        }
        rt::MoeExpertGroup g;
        g.expert_id = id;
        g.offset = static_cast<std::uint32_t>(i);
        g.count = static_cast<std::uint32_t>(j - i);
        out.groups.push_back(g);
        i = j;
    }
}

}  // namespace
// ---------------------------------------------------------------------------
// VD01 同步按需读纯逻辑层（architecture.md §9.1、VD01 云端卡）。
//
// 只做「读什么、读多少、放哪、校验值是什么、预算是否够」的可核计划；不接真实
// 加载运行、不跑服务、不碰真实权重、不提交 GPU、不等完成——真实读取执行由后续
// 接入卡消费。段地址算术与 v1 路径（runtime/qwen4exp_kernels_moe.cpp:532-534,
// :594 `wOff = id × sliceBytes`）**逐字一致**，不另造地址算法（数值正确性底线）。
// 门控：QWEN4EXP_VD01_SYNCREAD=1（默认关，rt::vd01SyncReadEnabled），关态
// moe_experts 读段逐句保持 v1 原样（零变化）。
// ---------------------------------------------------------------------------

namespace {

// 向上取除（与 runtime/qwen4exp_kernels_moe.cpp:262 ceilDiv 同式，独立重算保持
// 纯逻辑层自足；两式对相同 (in_dim,256) 必得同值，数值底线由测试逐位对照）。
constexpr std::uint64_t vd01CeilDiv(std::uint64_t a, std::uint64_t b) {
    return (a + b - 1u) / b;
}

// 段 seg 的 (in_dim, out_dim)（VA01.03 §5.2 / qwen4exp_kernels_moe.hpp:103-108）。
// gate/up: [n_embd, n_ff_exp]；down: [n_ff_exp, n_embd]。
constexpr void vd01SegIo(std::uint32_t seg, std::uint32_t n_embd, std::uint32_t n_ff_exp,
                         std::uint32_t& in_dim, std::uint32_t& out_dim) {
    if (seg == 2u) {  // down
        in_dim = n_ff_exp;
        out_dim = n_embd;
    } else {  // gate / up
        in_dim = n_embd;
        out_dim = n_ff_exp;
    }
}

// 段长（字节）= out_dim × ceil(in_dim/256) × 144（Q4_K 块 144 字节 / 256 元素）。
// 与 v1 mul_mat_id_q4_k 的 sliceBytes 逐字一致。
constexpr std::uint64_t vd01SegBytes(std::uint32_t in_dim, std::uint32_t out_dim) {
    return static_cast<std::uint64_t>(out_dim) * vd01CeilDiv(in_dim, 256u) * 144u;
}

// 段 seg 的已审段地址（对齐 vc01.validator.compute_runtime_address 逐字一致）：
//   row_stride = ceil(in_dim/256) × 144
//   seg_bytes  = out_dim × row_stride
//   offset     = data_base + tensor_offset + global_expert × seg_bytes
// 专家号越界（>= n_expert）→ 确定性拒绝（返回 false，由调用方转 EIA_BAD_TENSOR，
// 对齐 kernels_moe.cpp:523 越界检查）。
bool vd01LocateSegment(std::uint32_t seg, std::uint32_t global_expert,
                       std::uint64_t data_base, std::uint64_t tensor_offset,
                       std::uint32_t n_embd, std::uint32_t n_ff_exp, std::uint32_t n_expert,
                       std::uint64_t& offset, std::uint64_t& length) {
    if (global_expert >= n_expert) {
        return false;  // EIA_BAD_TENSOR（越界）。
    }
    std::uint32_t in_dim = 0, out_dim = 0;
    vd01SegIo(seg, n_embd, n_ff_exp, in_dim, out_dim);
    const std::uint64_t seg_bytes = vd01SegBytes(in_dim, out_dim);
    offset = data_base + tensor_offset + static_cast<std::uint64_t>(global_expert) * seg_bytes;
    length = seg_bytes;
    return true;
}

// 段号 → 段角色名（VA01.03 §5.2：0=gate, 1=up, 2=down），供首差定位信息用。
constexpr const char* vd01SegName(std::uint32_t seg) {
    return seg == 0u ? "gate" : (seg == 1u ? "up" : "down");
}

// 原序去重（§9.1「按原序合并」）：保留首次出现次序，不排序；重复只留首次。
// 越界专家号不在此处判（由定位层逐段判 EIA_BAD_TENSOR），但**不静默丢弃**——
// 越界原样保留在输出里，让定位层确定性拒绝。seen 表按 n_expert 大小。
std::vector<std::uint32_t> vd01DedupPreserveOrder(const std::uint32_t* ids, std::size_t total,
                                                  std::uint32_t n_expert) {
    std::vector<std::uint32_t> out;
    out.reserve(total);
    std::vector<bool> seen(static_cast<std::size_t>(n_expert), false);
    for (std::size_t i = 0; i < total; ++i) {
        const std::uint32_t e = ids[i];
        if (e < n_expert) {
            if (seen[e]) continue;  // 重复：跳过（同一专家本层只读一次）。
            seen[e] = true;
        }
        // 越界（e >= n_expert）不标 seen、原样保留 → 定位层判 EIA_BAD_TENSOR。
        out.push_back(e);
    }
    return out;
}

// VD01 同步按需读计划：一层全部去重专家 × 三段（gate/up/down）的已审段地址 +
// 层读字节合计 + 是否在预算内。纯数据，不碰 GPU。
struct Vd01SyncSegment {
    std::uint32_t layer = 0;
    std::uint32_t seg = 0;          // 0=gate, 1=up, 2=down
    std::uint32_t global_expert = 0;
    std::uint64_t offset = 0;       // 已审段地址（对齐 vc01.validator）
    std::uint64_t length = 0;       // = seg_bytes
};

struct Vd01SyncExpertPlan {
    std::uint32_t global_expert = 0;
    Vd01SyncSegment segs[3];
};

struct Vd01SyncReadPlan {
    std::uint32_t layer = 0;
    std::vector<Vd01SyncExpertPlan> experts;
    std::uint64_t layer_read_bytes = 0;
    bool within_budget = false;
};

// 一层同步读计划（只读定位 + 原序去重 + 预算上限判定）。确定性拒绝带 code：
//   - ids 为空 → EIA_BAD_GEOMETRY
//   - 专家号越界 → EIA_BAD_TENSOR
//   - 本层读超预算（limit_bytes==0 视为无法判预算）→ EIA_OUT_OF_RANGE
// **不**按「工作集 > top_k」拒绝（lead 21:40 范围裁定）：top-k 是**每个位置**
// （每个 token）选中专家的上限（architecture §7.4），不是一层并集的上限；一层内
// 多 token 路由并集可超 top-k（最多 n_expert），是合法路由形态（§9.1 无「>top_k
// 拒绝」约定）。层工作集 = 该层所有位置路由专家的并集，正常读出/校验/合并。
// top_k 形参保留（调用方传 n_used），但**不参与拒绝判定**（仅 (void)top_k 占位）。
// 返回 false = 拒绝（err_code 给出 EIA 码，err 给出首差定位分项）；返回 true =
// 计划已产（within_budget 表示预算是否在限内，调用方据语义决定是否强制）。
bool vd01PlanLayerSyncRead(int layer, const std::uint32_t* ids, std::size_t total,
                           const std::uint64_t* data_base_by_seg,
                           const std::uint64_t* tensor_offset_by_seg, std::uint32_t n_embd,
                           std::uint32_t n_ff_exp, std::uint32_t n_expert, std::uint32_t top_k,
                           std::uint64_t limit_bytes, Vd01SyncReadPlan& plan, std::string& err,
                           std::string& err_code) {
    (void)top_k;  // 每层工作集上限是 n_expert（并集），不是 top-k（§7.4）；不参与拒绝。
    plan = Vd01SyncReadPlan{};
    if (ids == nullptr || total == 0) {
        err = "layer " + std::to_string(layer) + " 无专家可读";
        err_code = "EIA_BAD_GEOMETRY";
        return false;
    }
    const std::vector<std::uint32_t> unique =
        vd01DedupPreserveOrder(ids, total, n_expert);
    if (unique.empty()) {
        // 全部越界（去重跳过越界后为空）：归 EIA_BAD_TENSOR（定位层会给更细信息，
        // 但去重已跳过越界，故这里按「无有效专家」归 EIA_BAD_TENSOR）。
        err = "layer " + std::to_string(layer) + " 无有效专家可读";
        err_code = "EIA_BAD_TENSOR";
        return false;
    }
    plan.layer = static_cast<std::uint32_t>(layer);
    plan.experts.reserve(unique.size());
    plan.layer_read_bytes = 0;
    for (std::uint32_t e : unique) {
        Vd01SyncExpertPlan ep;
        ep.global_expert = e;
        for (std::uint32_t seg = 0; seg < 3u; ++seg) {
            std::uint64_t off = 0, len = 0;
            if (!vd01LocateSegment(seg, e, data_base_by_seg[seg], tensor_offset_by_seg[seg],
                                   n_embd, n_ff_exp, n_expert, off, len)) {
                // 首差定位：layer / 专家号 / 段。
                err = "layer " + std::to_string(layer) + " seg " + vd01SegName(seg) +
                      " 全局专家号 " + std::to_string(e) + " 越界 [0," +
                      std::to_string(n_expert) + ")";
                err_code = "EIA_BAD_TENSOR";
                return false;
            }
            ep.segs[seg].layer = static_cast<std::uint32_t>(layer);
            ep.segs[seg].seg = seg;
            ep.segs[seg].global_expert = e;
            ep.segs[seg].offset = off;
            ep.segs[seg].length = len;
            plan.layer_read_bytes += len;
        }
        plan.experts.push_back(ep);
    }
    // 预算上限判定：limit_bytes==0 视为无法判预算（不静默通过）。
    plan.within_budget = limit_bytes != 0u && plan.layer_read_bytes <= limit_bytes;
    if (!plan.within_budget) {
        err = "layer " + std::to_string(layer) + " 同步读峰值 " +
              std::to_string(plan.layer_read_bytes) + " 字节超预算上限 " +
              std::to_string(limit_bytes);
        err_code = "EIA_OUT_OF_RANGE";
        return false;
    }
    return true;
}

// 段键：与 Python execute_sync_read 的 (layer, global_expert, seg) 同义。
struct Vd01SegKey {
    std::uint32_t layer;
    std::uint32_t global_expert;
    std::uint32_t seg;
    bool operator==(const Vd01SegKey& o) const {
        return layer == o.layer && global_expert == o.global_expert && seg == o.seg;
    }
};

// 同步读执行（纯逻辑：调用方注入 read_fn / verify_fn；本层只读不写）。返回
// {(layer,global_expert,seg) → bytes}（三段齐备才放进结果）。校验语义（不可放宽，
// VD01 验收「校验后合并」）：
//   - verify 为空（调用方明确不要校验）→ 不做 SHA-256，仅定位只读冒烟。
//   - verify 非空（哪怕只对部分段给回调）→ 强制全覆盖：每段都必须 verify 通过；
//     verify 返回 false → EIA_CHECKSUM_MISMATCH（含缺键/不符）。
//   - 短读（read_fn 返回长度 != length）→ EIA_OUT_OF_RANGE。
// SHA-256 由调用方（verify 回调，真实存储 CommonCrypto）持有；本层只做只读 +
// 强制全覆盖 + 首差定位，保持 SHA-agnostic（不引入 CommonCrypto 到本 .cpp）。
struct Vd01ReadFn {
    // 返回读取字节数（写入 out），0 表示失败/短读。只读：不得写回存储。
    std::function<std::size_t(std::uint64_t offset, std::uint64_t length,
                              std::vector<std::uint8_t>& out)>
        read;
};

// verify 回调：对单段字节核校验值。返回 true = 通过；false = 不符/缺校验值。
// 调用方在此内部用 CommonCrypto CC_SHA256 比对 expected_checksums（全覆盖语义
// 由本层强制：每段都调 verify，回调内部对缺键返回 false）。
[[maybe_unused]] std::function<bool(const Vd01SegKey& key, const std::vector<std::uint8_t>& data)> verify;

[[maybe_unused]] bool vd01ExecuteSyncRead(const Vd01SyncReadPlan& plan, const Vd01ReadFn& io,
                         const std::function<bool(const Vd01SegKey&,
                                                  const std::vector<std::uint8_t>&)>& verify,
                         std::vector<std::pair<Vd01SegKey, std::vector<std::uint8_t>>>& out,
                         std::string& err, std::string& err_code) {
    out.clear();
    for (const Vd01SyncExpertPlan& ep : plan.experts) {
        for (std::uint32_t seg = 0; seg < 3u; ++seg) {
            const Vd01SyncSegment& s = ep.segs[seg];
            const Vd01SegKey key{plan.layer, ep.global_expert, seg};
            std::vector<std::uint8_t> data;
            const std::size_t got = io.read(s.offset, s.length, data);
            if (got != static_cast<std::size_t>(s.length)) {
                err = "layer " + std::to_string(s.layer) + " expert " +
                      std::to_string(s.global_expert) + " seg " + vd01SegName(s.seg) + " 短读";
                err_code = "EIA_OUT_OF_RANGE";
                return false;
            }
            if (verify && !verify(key, data)) {
                err = "layer " + std::to_string(s.layer) + " expert " +
                      std::to_string(s.global_expert) + " seg " + vd01SegName(s.seg) +
                      " checksum 不符或缺校验值（强制全覆盖，本层失败不重试）";
                err_code = "EIA_CHECKSUM_MISMATCH";
                return false;
            }
            out.emplace_back(key, std::move(data));
        }
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// VD02 整组偏移 + 读错分类纯逻辑层（architecture.md §9.1/§10/§11，VD02 云端卡）。
//
// 两部分（vd02/groupoffset.py + vd02/errpath.py 逐位对照，均纯逻辑、只合成
// fixture、不接真实 GPU 运行、不跑服务、不碰真实权重、不提交批次、不等完成）：
//
//  1. groupoffset（聚组偏移）：对一次 moe_experts 调用（一个 prefill chunk / 一次
//     append）的路由专家号，校验聚组计划与 rt::MoeGroupPlan 逐项一致（buildMoeGroupPlan
//     已产该计划，本层只做不变量自检 + 切片定位 + 预算上限判定），算每组源切片读取
//     位置（组内偏移 / 跨组偏移）。**聚组不改算术**：切片字节复用 v1 口径
//     sliceBytes = out_dim × ceil(in_dim/256) × 144，第 e 专家源切片起点 = e×sliceBytes
//     （kernels_moe.cpp:594 wOff = id × sliceBytes），不另造地址算法（数值正确性底线）。
//  2. errpath（读错分类）：把一次聚组读取的「专家切片读」按 §11 逐类分类成可观察的
//     错误表 + 发布前裁决。七类注入（中断/短读/EOF/校验错/越界/异常对齐/截断）、可
//     重试最多一次、损坏不重试、不发布半结果。码表复用 vd01 的 classify 口径，不另造。
//
// 门控：QWEN4EXP_VD02_GROUPED=1（默认关，rt::vd02GroupedEnabled），关态 moe_experts
// 读段逐句保持 v1 原样（零变化）。VD01 同步按需读是另一互斥模式，二者不叠加。
// ---------------------------------------------------------------------------

namespace {

// 等待上限（VB04.session：kMoeWaitTimeoutMs=60000；kernels_moe.hpp:124 同值）。VD02
// 只把契约常量登记给后续接入卡（VD03 等待/取消）引用；本层不真的等待、不碰 GPU。
[[maybe_unused]] constexpr std::uint64_t vd02KWaitTimeoutMs = 60000ull;

// ---- groupoffset：聚组计划不变量自检（与 v1 kernels_moe.cpp:670-713 校验逐项对齐）----
// 校验 rt::MoeGroupPlan 满足 v1 聚组内核算术要求的全部形状。任一不变量被破坏即拒绝
// （EIA_BAD_TENSOR）——正常路径不触发；若触发说明聚组实现与 v1 不一致，数值正确性
// 底线要求停下而非放行。返回 false = 不变量破坏（err 给出破坏项），true = 通过。
bool vd02AssertGroupPlan(const rt::MoeGroupPlan& plan, std::uint32_t n_used,
                         std::uint32_t n_expert, std::uint32_t tokens, std::string& err) {
    const std::uint64_t total = static_cast<std::uint64_t>(tokens) * n_used;
    if (plan.groups.empty()) {
        err = "聚组计划无组（groups 为空）";
        return false;
    }
    std::uint64_t expectedOffset = 0;
    for (const rt::MoeExpertGroup& g : plan.groups) {
        if (g.count == 0) {
            err = "组 expert_id " + std::to_string(g.expert_id) + " count 0 < 1";
            return false;
        }
        if (g.expert_id >= n_expert) {
            err = "组 expert_id " + std::to_string(g.expert_id) + " 越界 [0," +
                  std::to_string(n_expert) + ")";
            return false;
        }
        if (static_cast<std::uint64_t>(g.offset) != expectedOffset) {
            err = "组 expert_id " + std::to_string(g.expert_id) + " offset " +
                  std::to_string(g.offset) + " != 期望 " + std::to_string(expectedOffset) +
                  "（offset 须从 0 连续）";
            return false;
        }
        expectedOffset += g.count;
        if (expectedOffset > total) {
            err = "组 count 之和超过 total_slots " + std::to_string(total);
            return false;
        }
    }
    if (expectedOffset != total) {
        err = "组 count 之和 " + std::to_string(expectedOffset) + " != total_slots " +
              std::to_string(total);
        return false;
    }
    // slots 每 slot 恰好出现一次，且都 < total。
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(total), 0);
    for (std::uint32_t slot : plan.slots) {
        if (static_cast<std::uint64_t>(slot) >= total) {
            err = "slot " + std::to_string(slot) + " 越界 [0," + std::to_string(total) + ")";
            return false;
        }
        if (seen[slot] != 0) {
            err = "重复 slot " + std::to_string(slot) + "（每 slot 须恰好一次）";
            return false;
        }
        seen[slot] = 1;
    }
    return true;
}

// 单专家切片字节（Q4_K：块 144 字节 / 256 元素）。与 v1 mul_mat_id_q4_k 的 sliceBytes
// 逐字一致（kernels_moe.cpp:710-712 rowStride×sliceBytes），不另造地址算法。
constexpr std::uint64_t vd02SliceBytes(std::uint32_t in_dim, std::uint32_t out_dim) {
    return static_cast<std::uint64_t>(out_dim) * vd01CeilDiv(in_dim, 256u) * 144u;
}

// 一个专家整组的源读取位置（对齐 vd02/groupoffset.py GroupSliceRef）。
struct Vd02GroupSliceRef {
    std::uint32_t expert_id = 0;     // 源专家切片的全局专家号
    std::uint64_t slice_offset = 0;  // 源切片起点（字节）= expert_id × slice_bytes
    std::uint64_t slice_bytes = 0;   // 单专家切片字节（out_dim × row_stride）
    std::uint32_t rows = 0;          // 该组读取的位置行数 = count
    std::uint32_t group_offset = 0;  // 该组在聚组 slots[] 里的起始下标（组内偏移基准）
    std::uint32_t count = 0;         // 该组 slot 数（= rows）
};

// 一层聚组读取的完整可核计划（只读定位 + 预算上限判定，不提交、不等 GPU）。
struct Vd02GroupedReadPlan {
    std::uint32_t layer = 0;
    std::vector<Vd02GroupSliceRef> plans;
    std::uint64_t total_read_bytes = 0;  // = total_slots × slice_bytes
    bool within_budget = false;
};

// 对聚组计划算每组源切片读取位置（组内偏移 + 跨组偏移，对齐 groupoffset.py
// group_slice_offsets）。聚组计划须已通过与 rt::MoeGroupPlan 一致的不变量自检。
// 返回 false = 计划形状非法（err 给出原因）；true = 已产 plans（slice_bytes 全等）。
bool vd02GroupSliceOffsets(const rt::MoeGroupPlan& plan, std::uint32_t in_dim,
                           std::uint32_t out_dim, std::uint32_t n_expert,
                           std::vector<Vd02GroupSliceRef>& out, std::string& err) {
    out.clear();
    if (in_dim == 0 || out_dim == 0) {
        err = "layer 切片几何非法（in_dim/out_dim 非正）";
        return false;
    }
    const std::uint64_t sliceBytes = vd02SliceBytes(in_dim, out_dim);
    if (sliceBytes == 0) {
        err = "layer 切片字节为 0（in_dim/out_dim 非法）";
        return false;
    }
    for (const rt::MoeExpertGroup& g : plan.groups) {
        if (g.expert_id >= n_expert) {
            err = "组 expert_id " + std::to_string(g.expert_id) + " 越界 [0," +
                  std::to_string(n_expert) + ")";
            return false;
        }
        Vd02GroupSliceRef ref;
        ref.expert_id = g.expert_id;
        ref.slice_offset = static_cast<std::uint64_t>(g.expert_id) * sliceBytes;  // wOff=id×sliceBytes
        ref.slice_bytes = sliceBytes;
        ref.rows = g.count;
        ref.group_offset = g.offset;
        ref.count = g.count;
        out.push_back(ref);
    }
    return true;
}

// 一层聚组读取计划：聚组 + 切片定位 + 预算上限拒绝（对齐 groupoffset.py
// plan_layer_grouped_read，VD02 验收「整组偏移保持路由顺序 + 预算上限拒绝」）。
//   - 先做聚组不变量自检（与 rt::MoeGroupPlan 逐项一致）。
//   - 再算每组源切片读取位置（复用 v1 切片字节口径）。
//   - 预算上限：total_read_bytes = total_slots × slice_bytes；budget_bytes==0 视为
//     无法判预算→拒（不静默读超预算）；total>budget→EIA_OUT_OF_RANGE。
// 返回 false = 拒绝（err_code 给 EIA 码，err 给首差/原因）；true = 计划已产。
bool vd02PlanLayerGroupedRead(const rt::MoeGroupPlan& plan, std::uint32_t layer,
                              std::uint32_t in_dim, std::uint32_t out_dim,
                              std::uint32_t n_expert, std::uint32_t n_used,
                              std::uint32_t tokens, std::uint64_t budget_bytes,
                              Vd02GroupedReadPlan& out, std::string& err,
                              std::string& err_code) {
    out = Vd02GroupedReadPlan{};
    std::string invariantsErr;
    if (!vd02AssertGroupPlan(plan, n_used, n_expert, tokens, invariantsErr)) {
        err = "layer " + std::to_string(layer) + " 聚组计划不变量破坏：" + invariantsErr;
        err_code = "EIA_BAD_TENSOR";
        return false;
    }
    std::vector<Vd02GroupSliceRef> refs;
    if (!vd02GroupSliceOffsets(plan, in_dim, out_dim, n_expert, refs, err)) {
        err = "layer " + std::to_string(layer) + " " + err;
        err_code = "EIA_BAD_TENSOR";
        return false;
    }
    const std::uint64_t sliceBytes = refs.empty() ? 0u : refs[0].slice_bytes;
    const std::uint64_t totalSlots = static_cast<std::uint64_t>(tokens) * n_used;
    const std::uint64_t totalReadBytes = totalSlots * sliceBytes;
    out.layer = layer;
    out.plans = std::move(refs);
    out.total_read_bytes = totalReadBytes;
    out.within_budget = budget_bytes != 0u && totalReadBytes <= budget_bytes;
    if (!out.within_budget) {
        err = "layer " + std::to_string(layer) + " 聚组读峰值 " +
              std::to_string(totalReadBytes) + " 字节超预算上限 " +
              std::to_string(budget_bytes) + "（预算上限拒绝，不静默读超预算）";
        err_code = "EIA_OUT_OF_RANGE";
        return false;
    }
    return true;
}

}  // namespace

// ---- errpath：§11 读错分类（v02/errpath.py 逐位对照，纯逻辑）----
namespace {

// 读阶段（中断发生在读的哪个子步骤；供错误表 phase 字段，对齐 errpath.py ReadPhase）。
enum class Vd02ReadPhase { Bind, Issue, Await, Transfer, Checksum };

inline const char* vd02PhaseName(Vd02ReadPhase p) {
    switch (p) {
        case Vd02ReadPhase::Bind: return "bind";
        case Vd02ReadPhase::Issue: return "issue";
        case Vd02ReadPhase::Await: return "await";
        case Vd02ReadPhase::Transfer: return "transfer";
        case Vd02ReadPhase::Checksum: return "checksum";
    }
    return "unknown";
}

// 读结果分档（对齐 errpath.py ReadOutcome / vd01_02_errcancel）。
enum class Vd02ReadOutcome { Success, RetryableError, Fatal };

// v1 runtime.mm 错误码（errpath.py Code 的子集，本层只读错三行用得到）。OK/可重试口径
// 对齐 v1 runtime.hpp Status::Code：只有 OutOfMemory/Timeout 可重试。
enum class Vd02Code { Ok = 0, InvalidArgument = 1, OutOfMemory = 3, Internal = 7, Timeout = 8 };

inline bool vd02RetryableCode(Vd02Code c) {
    // 对齐 v1 runtime.mm：只有 OutOfMemory / Timeout 可重试，未知保守不可重试。
    return c == Vd02Code::OutOfMemory || c == Vd02Code::Timeout;
}

// 七类注入（合成 fixture 显式传入；对齐 errpath.py InjectKind）。
enum class Vd02InjectKind {
    Interrupt,        // 读中断（底层读线程退出/I/O 中断）
    ShortRead,        // 短读（实读 < 请求字节）
    Eof,              // 提前 EOF（文件被截断到读不到请求长度）
    ChecksumMismatch, // 校验值不符
    OutOfRange,       // 运行期读越界（源切片越出文件）
    Misaligned,       // 异常对齐：读返回长度与请求不对齐
};

// 一次读故障注入（合成 fixture 显式构造，对齐 errpath.py ReadFault）。
struct Vd02ReadFault {
    Vd02InjectKind kind = Vd02InjectKind::Interrupt;
    std::uint64_t requested_bytes = 0;
    std::uint64_t actual_bytes = 0;
    bool retryable = false;            // 仅 Interrupt 生效
    bool exception_aligned = true;     // 仅 Misaligned 生效
};

// 一次读点的一次尝试结果（对齐 errpath.py ReadAttempt）。
struct Vd02ReadAttempt {
    Vd02ReadOutcome outcome = Vd02ReadOutcome::Success;
    std::uint64_t requested_bytes = 0;
    std::uint64_t actual_bytes = 0;
    std::string message;
};

// 读错误分类（对齐 errpath.py classify_read_result）：由 outcome + 请求/实读字节推码。
//   短读（actual < requested）→ InvalidArgument（不可重试）；FATAL → Internal（不可
//   重试）；RETRYABLE_ERROR → OutOfMemory（可重试）；SUCCESS 且字节足 → Ok。
Vd02Code vd02ClassifyReadResult(Vd02ReadOutcome outcome, std::uint64_t requested_bytes,
                                std::uint64_t actual_bytes) {
    if (outcome == Vd02ReadOutcome::RetryableError) return Vd02Code::OutOfMemory;
    if (outcome == Vd02ReadOutcome::Fatal) return Vd02Code::Internal;
    if (actual_bytes < requested_bytes) return Vd02Code::InvalidArgument;  // 短读
    return Vd02Code::Ok;
}

// 把一次故障注入折算成一次读尝试（对齐 errpath.py _attempt_from_fault）。
//   - 无故障 → SUCCESS 且字节足。
//   - Interrupt：retryable → RETRYABLE_ERROR；否则 FATAL。
//   - ChecksumMismatch / OutOfRange → FATAL。
//   - ShortRead / Eof → SUCCESS 但实读不足（上层判短读）。
//   - Misaligned：exception_aligned=false → 实读强制不齐（落短读档）。
[[maybe_unused]] Vd02ReadAttempt vd02AttemptFromFault(const Vd02GroupSliceRef* ref, const Vd02ReadFault* fault,
                                     std::uint64_t requested) {
    const std::uint64_t want = requested != 0u ? requested
                                              : (ref->slice_bytes != 0u ? ref->slice_bytes : 0u);
    Vd02ReadAttempt a;
    if (fault == nullptr) {
        a.outcome = Vd02ReadOutcome::Success;
        a.requested_bytes = want;
        a.actual_bytes = want;
        a.message = "clean read";
        return a;
    }
    switch (fault->kind) {
        case Vd02InjectKind::Interrupt: {
            const std::uint64_t actual =
                fault->actual_bytes != 0u ? fault->actual_bytes : 0u;
            if (fault->retryable) {
                a.outcome = Vd02ReadOutcome::RetryableError;
                a.requested_bytes = fault->requested_bytes != 0u ? fault->requested_bytes : want;
                a.actual_bytes = actual;
                a.message = "retryable read interrupt";
            } else {
                a.outcome = Vd02ReadOutcome::Fatal;
                a.requested_bytes = fault->requested_bytes != 0u ? fault->requested_bytes : want;
                a.actual_bytes = 0;
                a.message = "non-retryable read interrupt";
            }
            return a;
        }
        case Vd02InjectKind::ChecksumMismatch:
        case Vd02InjectKind::OutOfRange: {
            const std::uint64_t actual =
                fault->actual_bytes != 0u ? fault->actual_bytes : want;
            a.outcome = Vd02ReadOutcome::Fatal;
            a.requested_bytes = want;
            a.actual_bytes = actual;
            a.message = fault->kind == Vd02InjectKind::ChecksumMismatch ? "checksum" : "out_of_range";
            return a;
        }
        case Vd02InjectKind::ShortRead:
        case Vd02InjectKind::Eof: {
            const std::uint64_t actual =
                fault->actual_bytes != 0u ? fault->actual_bytes : 0u;
            a.outcome = Vd02ReadOutcome::Success;
            a.requested_bytes = fault->requested_bytes != 0u ? fault->requested_bytes : want;
            a.actual_bytes = actual;
            a.message = fault->kind == Vd02InjectKind::ShortRead ? "short_read" : "eof";
            return a;
        }
        case Vd02InjectKind::Misaligned: {
            std::uint64_t actual =
                fault->actual_bytes != 0u ? fault->actual_bytes : want;
            if (!fault->exception_aligned && actual == want) {
                actual = want > 0u ? want - 1u : 0u;  // 强制不齐
            }
            a.outcome = Vd02ReadOutcome::Success;
            a.requested_bytes = fault->requested_bytes != 0u ? fault->requested_bytes : want;
            a.actual_bytes = actual;
            a.message = "misaligned read";
            return a;
        }
    }
    a.outcome = Vd02ReadOutcome::Fatal;
    a.requested_bytes = want;
    a.actual_bytes = 0;
    a.message = "unknown inject";
    return a;
}

// 错误表一行（对齐 errpath.py ErrorTableEntry）。
struct Vd02ErrorEntry {
    std::uint32_t layer = 0;
    std::uint32_t expert_id = 0;
    std::uint32_t segment = 0;
    Vd02Code code = Vd02Code::Ok;
    bool retryable = false;
    Vd02ReadPhase phase = Vd02ReadPhase::Transfer;
    std::uint32_t retries_used = 0;
    std::uint32_t retries_remaining = 0;
    bool retried = false;
    Vd02ReadOutcome outcome = Vd02ReadOutcome::Success;
    std::string message;
};

// 错误表（只含读错读点，干净读点不列）。
struct Vd02ErrorTable {
    std::vector<Vd02ErrorEntry> entries;
    bool failed() const {
        for (const Vd02ErrorEntry& e : entries) {
            if (e.code != Vd02Code::Ok) return true;
        }
        return false;
    }
};

// 重读上限 = 1（可重试读最多再试一次，对齐 errpath.py MAX_RETRY）。
constexpr std::uint32_t kVd02MaxRetry = 1u;

// 对一个读点的多次尝试做 §11 分类（对齐 errpath.py classify_read_point）。返回错误表
// 一行。规则：①逐次尝试 classify 得码/可重试；②损坏不重试（一旦 FATAL，以该次为终态，
//   即便后续塞了「重读成功」也不认）；③可重试才重读一次（首次可重试码且重试未耗尽，
//   标 retried=True）；④最多再试一次（第 2 次仍失败判终态，不再第 3 次）；⑤全 OK 且
//   最后一次字节足 → code==Ok（干净读点）。
Vd02ErrorEntry vd02ClassifyReadPoint(std::uint32_t layer, std::uint32_t expert_id,
                                     std::uint32_t segment, Vd02ReadPhase phase,
                                     const std::vector<Vd02ReadAttempt>& attempts) {
    Vd02ErrorEntry entry;
    entry.layer = layer;
    entry.expert_id = expert_id;
    entry.segment = segment;
    entry.phase = phase;
    if (attempts.empty()) {
        // 无尝试记录：保守判失败（读点没成功过），不静默放行。
        entry.code = Vd02Code::Internal;
        entry.retryable = false;
        entry.retries_used = 0;
        entry.retries_remaining = kVd02MaxRetry;
        entry.retried = false;
        entry.outcome = Vd02ReadOutcome::Fatal;
        entry.message = "no attempt recorded";
        return entry;
    }
    // §11 上限纪律：可重试读最多再试一次（MAX_RETRY=1）。只认前 MAX_RETRY+1 次尝试。
    std::vector<Vd02ReadAttempt> seq(attempts.begin(),
                                     attempts.begin() + std::min<std::size_t>(attempts.size(), kVd02MaxRetry + 1u));
    const bool retried = seq.size() > 1u;
    const std::uint32_t retriesUsed = static_cast<std::uint32_t>(seq.size()) - 1u;
    entry.retried = retried;
    entry.retries_used = retriesUsed;
    entry.retries_remaining = (retriesUsed < kVd02MaxRetry) ? (kVd02MaxRetry - retriesUsed) : 0u;
    // 逐次尝试：损坏不重试——一旦 FATAL 即以该次为终态。
    for (const Vd02ReadAttempt& a : seq) {
        const Vd02Code c = vd02ClassifyReadResult(a.outcome, a.requested_bytes, a.actual_bytes);
        if (a.outcome == Vd02ReadOutcome::Fatal) {
            entry.code = c;
            entry.retryable = vd02RetryableCode(c);
            entry.outcome = Vd02ReadOutcome::Fatal;
            entry.retries_used = 0;       // 损坏不重试：根本没重读
            entry.retries_remaining = kVd02MaxRetry;
            entry.retried = false;
            entry.message = "corrupt read; no retry";
            return entry;
        }
        // 非 FATAL：暂存，最后一次为终态（短读 SUCCESS 档也在此判）。
        entry.code = c;
        entry.retryable = vd02RetryableCode(c);
        entry.outcome = a.outcome;
        entry.message = a.message;
    }
    return entry;
}

// 发布前检查结论（对齐 errpath.py PreReleaseVerdict）。
enum class Vd02Verdict { PublishLayer, FailLayer, RejectSession, DrainAndBill };

// 发布前检查报告（对齐 errpath.py PreReleaseReport）。
struct Vd02PreReleaseReport {
    Vd02Verdict verdict = Vd02Verdict::PublishLayer;
    std::vector<Vd02ErrorEntry> failed_points;
    std::vector<Vd02ErrorEntry> corrupt_points;
    std::vector<Vd02ErrorEntry> retryable_points;
    std::vector<Vd02ErrorEntry> short_read_points;
    std::string message;
    bool publishable() const { return verdict == Vd02Verdict::PublishLayer; }
};

// 对错误表做发布前检查（对齐 errpath.py pre_release_check §11 三行的「之后的状态」）。
//   1. 越界/截断/文件被改（BIND/TRANSFER 阶段 FATAL）→ REJECT_SESSION。
//   2. 短读/EOF/异常对齐（SUCCESS 档但字节不足）→ FAIL_LAYER。
//   3. 校验不符（CHECKSUM 阶段 FATAL）→ FAIL_LAYER（损坏不重试）。
//   4. 其它读错（含 I/O 中断重读后仍失败）→ FAIL_LAYER。
//   5. 表为空（全干净）→ PUBLISH_LAYER。
// 只裁决「要不要发布」，不写状态、不改错误表（§7.6 排空/隔离计费的接线属 VD03）。
[[maybe_unused]] Vd02PreReleaseReport vd02PreReleaseCheck(const Vd02ErrorTable& table) {
    Vd02PreReleaseReport rep;
    if (!table.failed()) {
        rep.verdict = Vd02Verdict::PublishLayer;
        rep.message = "all read points clean; layer publishable";
        return rep;
    }
    for (const Vd02ErrorEntry& e : table.entries) {
        if (e.code != Vd02Code::Ok) rep.failed_points.push_back(e);
        if (e.outcome == Vd02ReadOutcome::Fatal) rep.corrupt_points.push_back(e);
        if (e.retryable) rep.retryable_points.push_back(e);
        if (e.code == Vd02Code::InvalidArgument && e.outcome == Vd02ReadOutcome::Success)
            rep.short_read_points.push_back(e);
    }
    const std::vector<Vd02ErrorEntry>& failed = rep.failed_points;
    // 1. 越界/截断/文件被改（BIND/TRANSFER 阶段 FATAL）→ 拒绝会话。
    for (const Vd02ErrorEntry& e : failed) {
        if ((e.code == Vd02Code::InvalidArgument || e.code == Vd02Code::Internal) &&
            (e.phase == Vd02ReadPhase::Bind || e.phase == Vd02ReadPhase::Transfer) &&
            e.outcome == Vd02ReadOutcome::Fatal) {
            rep.verdict = Vd02Verdict::RejectSession;
            rep.message = "layer " + std::to_string(e.layer) + " expert " +
                          std::to_string(e.expert_id) + " out-of-range/truncated at " +
                          vd02PhaseName(e.phase) + "; reject session, no publish";
            return rep;
        }
    }
    // 2. 短读/EOF/异常对齐（SUCCESS 档但字节不足）→ 本层失败。
    if (!rep.short_read_points.empty()) {
        const Vd02ErrorEntry& e = rep.short_read_points.front();
        rep.verdict = Vd02Verdict::FailLayer;
        rep.message = "layer " + std::to_string(e.layer) + " expert " +
                      std::to_string(e.expert_id) + " short read at " +
                      vd02PhaseName(e.phase) + "; layer fails, no half result";
        return rep;
    }
    // 3. 校验不符（CHECKSUM 阶段 FATAL）→ 本层失败（损坏不重试）。
    for (const Vd02ErrorEntry& e : rep.corrupt_points) {
        if (e.phase == Vd02ReadPhase::Checksum) {
            rep.verdict = Vd02Verdict::FailLayer;
            rep.message = "layer " + std::to_string(e.layer) + " expert " +
                          std::to_string(e.expert_id) + " checksum mismatch (segment " +
                          std::to_string(e.segment) + "); layer fails, no retry";
            return rep;
        }
    }
    // 4. 其它读错（含 I/O 中断重读后仍失败）→ 本层失败。
    const Vd02ErrorEntry& e = failed.front();
    rep.verdict = Vd02Verdict::FailLayer;
    rep.message = "layer " + std::to_string(e.layer) + " expert " + std::to_string(e.expert_id) +
                  " read error code " + std::to_string(static_cast<std::uint32_t>(e.code)) +
                  " after " + std::to_string(e.retries_used) + " retry; layer fails";
    return rep;
}

// 一个读点的分类输入（计划切片 + 中断 phase + 尝试序列）。
struct Vd02ReadPoint {
    const Vd02GroupSliceRef* ref = nullptr;
    Vd02ReadPhase phase = Vd02ReadPhase::Transfer;
    std::vector<Vd02ReadAttempt> attempts;
};

// 对多个读点逐一分类，聚成错误表（对齐 errpath.py classify_reads）。只把读错读点
// （code != OK）收进错误表；干净读点不入表。layer 统一填各读点层号。
[[maybe_unused]] Vd02ErrorTable vd02ClassifyReads(const std::vector<Vd02ReadPoint>& reads, std::uint32_t layer) {
    Vd02ErrorTable table;
    for (const Vd02ReadPoint& rp : reads) {
        if (rp.ref == nullptr) continue;
        Vd02ErrorEntry entry = vd02ClassifyReadPoint(
            layer, rp.ref->expert_id, rp.ref->group_offset, rp.phase, rp.attempts);
        if (entry.code != Vd02Code::Ok) table.entries.push_back(entry);
    }
    return table;
}

}  // namespace


const char* to_string(MoeCode code) {
    switch (code) {
        case MoeCode::Ok:
            return "OK";
        case MoeCode::InvalidArgument:
            return "INVALID_ARGUMENT";
        case MoeCode::RuntimeError:
            return "RUNTIME_ERROR";
    }
    return "UNKNOWN";
}

MoeStatus moe_route_logits(const float* logits, std::uint32_t tokens, std::uint32_t n_expert,
                           std::uint32_t top_k, MoeRouteResult& out, std::string_view task) {
    clearResult(out);
    if (logits == nullptr) {
        return invalidArg("logits", "logits 指针为空", task);
    }
    if (tokens == 0) {
        return invalidArg("tokens", "tokens 必须 ≥ 1", task);
    }
    if (n_expert == 0) {
        return invalidArg("n_expert", "n_expert 必须 ≥ 1", task);
    }
    if (top_k == 0 || top_k > n_expert) {
        return invalidArg("top_k",
                          "top_k 必须在 1..n_expert 内（n_expert=" +
                              std::to_string(n_expert) + "，top_k=" +
                              std::to_string(top_k) + "）",
                          task);
    }
    const std::uint64_t totalIn =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(n_expert);
    const std::uint64_t totalOut =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(top_k);
    if (totalIn > std::numeric_limits<std::size_t>::max() ||
        totalOut > std::numeric_limits<std::size_t>::max()) {
        return invalidArg("tokens", "tokens·n_expert / tokens·top_k 超出 size_t", task);
    }
    out.tokens = tokens;
    out.n_expert = n_expert;
    out.top_k = top_k;
    out.expert_ids.resize(static_cast<std::size_t>(totalOut));
    out.weights.resize(static_cast<std::size_t>(totalOut));
    rt::moe_route_cpu(logits, tokens, n_expert, top_k, out.expert_ids.data(),
                      out.weights.data());
    return okStatus(task);
}

MoeStatus moe_route(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                    rt::BufferId cur, rt::BufferId ffn_gate_inp, std::uint32_t n_embd,
                    std::uint32_t tokens, MoeRouteResult& out, std::uint32_t n_expert,
                    std::uint32_t top_k, std::string_view task) {
    clearResult(out);
    // ---- 参数校验（不碰 GPU）----
    if (n_embd == 0 || n_embd > 8192) {
        return invalidArg("n_embd",
                          "n_embd 必须在 1..8192 内（实际 " + std::to_string(n_embd) + "）",
                          task);
    }
    if (tokens == 0 || tokens > 2097152u) {
        return invalidArg("tokens",
                          "tokens 必须在 1..2097152 内（实际 " + std::to_string(tokens) + "）",
                          task);
    }
    if (n_expert == 0 || n_expert > 1048576u) {
        return invalidArg("n_expert",
                          "n_expert 必须在 1..1048576 内（实际 " + std::to_string(n_expert) +
                              "）",
                          task);
    }
    if (top_k == 0 || top_k > n_expert) {
        return invalidArg("top_k",
                          "top_k 必须在 1..n_expert 内（n_expert=" +
                              std::to_string(n_expert) + "，top_k=" + std::to_string(top_k) +
                              "）",
                          task);
    }
    if (static_cast<std::uint64_t>(tokens) * n_embd > 0xFFFFFFFFull ||
        static_cast<std::uint64_t>(tokens) * n_expert > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens·n_embd 或 tokens·n_expert 超过 2^32−1", task);
    }
    if (cur == 0) {
        return invalidArg("cur", "cur 缓冲 id 为 0", task);
    }
    if (ffn_gate_inp == 0) {
        return invalidArg("ffn_gate_inp", "ffn_gate_inp 缓冲 id 为 0", task);
    }

    // ---- logits 临时缓冲 [tokens, n_expert] f32 ----
    const std::uint64_t logitsBytes =
        static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(n_expert) * sizeof(float);
    rt::BufferId logitsId = 0;
    void* logitsPtr = nullptr;
    rt::Bytes outBytes = 0;
    {
        rt::BufferDesc desc;
        desc.bytes = logitsBytes;
        desc.access = rt::Access::ReadWrite;
        const rt::Status alloc = pool.allocate(desc, logitsId, logitsPtr, outBytes, task);
        if (alloc.code != rt::Status::Code::Ok) {
            return runtimeError(alloc, "logits", task);
        }
    }

    // ---- 路由 logits：T=1 gemv_f32（E05），T>1 gemm_f32（E06）----
    rt::Status rs;
    {
        RT_PROFILE_SCOPE("moe.route.gemm");
        if (tokens == 1) {
            rs = rt::gemv_f32(cache, queues, ffn_gate_inp, cur, logitsId, n_embd, n_expert,
                              nullptr, task);
        } else {
            rs = rt::gemm_f32(cache, queues, ffn_gate_inp, cur, logitsId, n_embd, n_expert, tokens,
                              nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) {
        pool.release(logitsId, task);
        return runtimeError(rs, "logits", task);
    }

    // ---- CPU：softmax → top-8 → 重归一（共享存储，gemv/gemm 返回即完成）----
    {
        RT_PROFILE_SCOPE("moe.route.cpu_top8");
        out.tokens = tokens;
        out.n_expert = n_expert;
        out.top_k = top_k;
        const std::uint64_t totalOut =
            static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(top_k);
        out.expert_ids.resize(static_cast<std::size_t>(totalOut));
        out.weights.resize(static_cast<std::size_t>(totalOut));
        const float* logits = static_cast<const float*>(logitsPtr);
        rt::moe_route_cpu(logits, tokens, n_expert, top_k, out.expert_ids.data(),
                          out.weights.data());
    }

    pool.release(logitsId, task);
    return okStatus(task);
}

MoeStatus moe_experts(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      rt::BufferId cur, rt::BufferId ffn_gate_exps,
                      rt::BufferId ffn_up_exps, rt::BufferId ffn_down_exps,
                      rt::BufferId ffn_gate_inp_shexp, rt::BufferId ffn_gate_shexp,
                      rt::BufferId ffn_up_shexp, rt::BufferId ffn_down_shexp,
                      const std::uint32_t* expert_ids, const float* weights,
                      rt::BufferId ffn_out, std::uint32_t n_embd, std::uint32_t ff,
                      std::uint32_t tokens, std::uint32_t n_expert, std::uint32_t n_used,
                      std::string_view task) {
    // ---- 参数校验（不碰 GPU / 不借缓冲）----
    if (n_embd == 0 || n_embd > 8192) {
        return invalidArg("n_embd",
                          "n_embd 必须在 1..8192 内（实际 " + std::to_string(n_embd) + "）",
                          task);
    }
    if (ff == 0 || ff > 8192) {
        return invalidArg("ff", "ff 必须在 1..8192 内（实际 " + std::to_string(ff) + "）", task);
    }
    if (tokens == 0 || tokens > 2097152u) {
        return invalidArg("tokens",
                          "tokens 必须在 1..2097152 内（实际 " + std::to_string(tokens) + "）",
                          task);
    }
    if (n_expert == 0 || n_expert > 1048576u) {
        return invalidArg("n_expert",
                          "n_expert 必须在 1..1048576 内（实际 " + std::to_string(n_expert) +
                              "）",
                          task);
    }
    if (n_used == 0 || n_used > 1024u) {
        return invalidArg("n_used",
                          "n_used 必须在 1..1024 内（实际 " + std::to_string(n_used) + "）", task);
    }
    const std::uint64_t T = tokens;
    const std::uint64_t used = n_used;
    if (T * n_embd > 0xFFFFFFFFull || T * ff > 0xFFFFFFFFull ||
        T * used * ff > 0xFFFFFFFFull || T * used * n_embd > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens·n_embd / tokens·ff / tokens·n_used·out 超过 2^32−1",
                          task);
    }
    if (cur == 0) return invalidArg("cur", "cur 缓冲 id 为 0", task);
    if (ffn_gate_exps == 0) return invalidArg("ffn_gate_exps", "ffn_gate_exps 缓冲 id 为 0", task);
    if (ffn_up_exps == 0) return invalidArg("ffn_up_exps", "ffn_up_exps 缓冲 id 为 0", task);
    if (ffn_down_exps == 0) {
        return invalidArg("ffn_down_exps", "ffn_down_exps 缓冲 id 为 0", task);
    }
    if (ffn_gate_inp_shexp == 0) {
        return invalidArg("ffn_gate_inp_shexp", "ffn_gate_inp_shexp 缓冲 id 为 0", task);
    }
    if (ffn_gate_shexp == 0) {
        return invalidArg("ffn_gate_shexp", "ffn_gate_shexp 缓冲 id 为 0", task);
    }
    if (ffn_up_shexp == 0) return invalidArg("ffn_up_shexp", "ffn_up_shexp 缓冲 id 为 0", task);
    if (ffn_down_shexp == 0) {
        return invalidArg("ffn_down_shexp", "ffn_down_shexp 缓冲 id 为 0", task);
    }
    if (ffn_out == 0) return invalidArg("ffn_out", "ffn_out 缓冲 id 为 0", task);
    if (expert_ids == nullptr) return invalidArg("expert_ids", "expert_ids 指针为空", task);
    if (weights == nullptr) return invalidArg("weights", "weights 指针为空", task);
    // 专家 id 越界（逐个查，带 (t, k)）。
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t id = expert_ids[static_cast<std::size_t>(t) * n_used + k];
            if (id >= n_expert) {
                return invalidArg("expert_ids",
                                  "expert_ids[" + std::to_string(t) + "][" +
                                      std::to_string(k) + "] = " + std::to_string(id) +
                                      " 越界：专家号必须在 [0, " + std::to_string(n_expert) +
                                      ") 内",
                                  task);
            }
        }
    }

    // ---- H06 grouped：调用侧按 expert_id 聚合 ids（一次性，gate/up/down 共用）----
    // H06 生效且 tokens ≥ 阈值（设计 N2：T=5 默认关）才分组；关态/低 T 不建计划，
    // 下面 mulMatIdQ4K 仍走 H05/H04/G10 原路径（零变化）。
    // 阈值语义（找茬 N2）：这里的 tokens 是**单次 moe_experts 调用（一次 append /
    // 一个 prefill chunk）的 tokens**，不是会话绝对位置；J04 分块预填的块大小
    // 建议 ≥8（块 = append 调用）才能启用聚组，否则静默走 H05 路径。
    rt::MoeGroupPlan groupPlan;
    const bool grouped = rt::h06GroupActive(tokens);
    if (grouped) {
        RT_PROFILE_SCOPE("moe.h06.group_plan");
        buildMoeGroupPlan(expert_ids, tokens, n_used, groupPlan);
    }

    // ---- VD02 整组偏移（architecture.md §9.1/§10，QWEN4EXP_VD02_GROUPED=1 默认关）----
    // 纯逻辑、只读、不碰 GPU：对刚产的聚组计划做不变量自检（与 rt::MoeGroupPlan 逐项
    // 一致）、算每组源切片读取位置（组内偏移/跨组偏移，复用 v1 切片字节口径）、做预算
    // 上限判定。**聚组不改算术**：本块只校验 + 记录，绝不改 groupPlan 或数值路径——
    // 与 VD01 选项 2 同形（on 态不拦截 moe_experts 数值路径）。关态（默认）整块跳过，
    // v1 读段逐句保持原样（零变化）。真实读取执行/读错分类由后续接入卡（VD02.02/
    // VD02.03）消费本计划；本卡只产可核计划 + 预算上限判定 + 读错分类纯逻辑。
    if (grouped && rt::vd02GroupedEnabled()) {
        RT_PROFILE_SCOPE("moe.vd02.grouped_offset_check");
        std::string vd02Err, vd02ErrCode;
        Vd02GroupedReadPlan vd02Plan;
        // 预算上限占位为「足够大」：本卡无真实限额源（接入卡注入 vc03 反算值）。本卡
        // 只验「聚组计划不变量 + 切片定位」与「预算超限可拒」的纯逻辑；不静默读超预算
        // 的口径由 vd02PlanLayerGroupedRead 保证（budget_bytes==0 → 视为无法判预算→拒）。
        const std::uint64_t vd02Budget = ~static_cast<std::uint64_t>(0);
        const bool vd02Ok = vd02PlanLayerGroupedRead(
            groupPlan, 0, n_embd, ff, n_expert, n_used, tokens, vd02Budget, vd02Plan,
            vd02Err, vd02ErrCode);
        if (!vd02Ok) {
            // 聚组计划不变量破坏 = 数值正确性底线：停下、告警、不拦截（选项 2 口径），
            // 让数值路径照走并暴露首差，绝不静默放宽。
            std::fprintf(stderr,
                         "[vd02.grouped] 计划未产 [%s]：%s（on 态不拦截，数值路径照走）\n",
                         vd02ErrCode.c_str(), vd02Err.c_str());
        }
    }

    // ---- 临时缓冲（10 块；任一失败按已借列表逆序归还）----
    std::vector<rt::BufferId> temps;
    const std::string_view poolTask = task;
    auto allocTemp = [&](std::uint64_t bytes, const char* what, rt::BufferId& outId) -> rt::Status {
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        rt::Status st = pool.allocate(desc, outId, ptr, outBytes, poolTask);
        if (st.code == rt::Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            st.message = std::string("moe_experts: 临时缓冲 ") + what + " 分配失败：" + st.message;
        }
        return st;
    };
    auto releaseTemps = [&]() {
        for (auto it = temps.rbegin(); it != temps.rend(); ++it) {
            pool.release(*it, poolTask);
        }
        temps.clear();
    };

    const std::uint64_t ffnSlots = T * used * ff;    // gate/up/swiglu：每 (t,k) 行
    const std::uint64_t downSlots = T * used * n_embd;
    const std::uint64_t shexpSlots = T * ff;
    const std::uint64_t outElems = T * n_embd;
    rt::BufferId gateE = 0, upE = 0, hE = 0, downE = 0;
    rt::BufferId sGate = 0, sUp = 0, sH = 0, sVal = 0;
    rt::BufferId sigBuf = 0, wBuf = 0;
    rt::Status rs = allocTemp(ffnSlots * sizeof(float), "gateE", gateE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(ffnSlots * sizeof(float), "upE", upE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(ffnSlots * sizeof(float), "hE", hE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(downSlots * sizeof(float), "downE", downE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sGate", sGate);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sUp", sUp);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sH", sH);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(outElems * sizeof(float), "sVal", sVal);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(T * sizeof(float), "sig", sigBuf);
    void* wPtr = nullptr;
    if (rs.code == rt::Status::Code::Ok) {
        rt::BufferDesc desc;
        desc.bytes = T * used * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::Bytes outBytes = 0;
        rs = pool.allocate(desc, wBuf, wPtr, outBytes, poolTask);
        if (rs.code == rt::Status::Code::Ok) {
            temps.push_back(wBuf);
            std::memcpy(wPtr, weights, static_cast<std::size_t>(T * used) * sizeof(float));
        } else {
            rs.message = "moe_experts: 临时缓冲 wBuf 分配失败：" + rs.message;
        }
    }
    if (rs.code != rt::Status::Code::Ok) {
        releaseTemps();
        return runtimeError(rs, "temps", task);
    }

    auto fail = [&](const rt::Status& err, const char* object) -> MoeStatus {
        releaseTemps();
        return runtimeError(err, object, task);
    };

    // ---- VD01 同步按需读（architecture.md §9.1，QWEN4EXP_VD01_SYNCREAD=1 默认关）----
    // 纯逻辑、只读、不碰 GPU：按全局专家号选槽、以已审段地址单段局部寻址，对本层
    // 全部路由专家（gate/up/down 三段）算可核读计划 + 原序去重 + 预算上限判定。
    // 段地址算术与 v1 mul_mat_id_q4_k 逐字一致（id × sliceBytes），不另造算法。
    // 关态（默认）：整段跳过，v1 读段逐句保持原样（零变化）。真实读取执行由后续
    // 接入卡（VD01.02/VD01.03）消费本计划；本卡只产计划、不做 GPU 提交。
    if (rt::vd01SyncReadEnabled()) {
        RT_PROFILE_SCOPE("moe.vd01.sync_read_plan");
        // 本层路由专家扁平列表（tokens × n_used，顺序=累加顺序）。
        const std::size_t routeTotal = static_cast<std::size_t>(tokens) * n_used;
        std::vector<std::uint32_t> routeIds(routeTotal);
        for (std::size_t i = 0; i < routeTotal; ++i) {
            routeIds[i] = expert_ids[i];
        }
        // 已审段地址基址：合成分片 data_base 与各段 tensor_offset。真实接入卡由
        // vc01 附表/spec 张量表填入；本卡用占位 0（段内偏移 = id×sliceBytes 与 v1
        // 逐字一致，data_base/tensor_offset 为分片级常数，接入时注入）。
        const std::uint32_t vd01NExpert = n_expert;
        const std::uint64_t dataBaseBySeg[3] = {0, 0, 0};
        const std::uint64_t tensorOffsetBySeg[3] = {0, 0, 0};
        // 预算上限：本卡无真实限额源，占位为「足够大」（接入卡注入 vc03 反算值）。
        // limit_bytes==0 语义=无法判预算→拒；故占位取 UINT64_MAX 表示不拦本卡计划。
        const std::uint64_t vd01LimitBytes = ~static_cast<std::uint64_t>(0);
        Vd01SyncReadPlan vd01Plan;
        std::string vd01Err, vd01ErrCode;
        const bool vd01PlanOk = vd01PlanLayerSyncRead(
            0, routeIds.data(), routeTotal, dataBaseBySeg, tensorOffsetBySeg, n_embd, ff,
            vd01NExpert, n_used, vd01LimitBytes, vd01Plan, vd01Err, vd01ErrCode);
        // 选项 2（lead 21:40 范围裁定）：VD01 on 态**不拦截** moe_experts 数值路径。
        // 计划算完只校验 + 记 profile；计划拒绝（越界/预算真超限等）只告警记录，
        // 不返回错误、不改数值路径——数值路径与 off 态逐句一致。强制点留到
        // VD01.02/VD01.03 执行接线时再定。vd01Plan 生命周期到此为止。
        if (!vd01PlanOk) {
            RT_PROFILE_SCOPE("moe.vd01.sync_read_plan_rejected");
            // 仅记录（stderr 告警），不上抛、不改控制流。
            std::fprintf(stderr,
                         "[vd01.sync_read] 计划未产 [%s]：%s（on 态不拦截，数值路径照走）\n",
                         vd01ErrCode.c_str(), vd01Err.c_str());
        }
    }

    // H04 开关（默认 0）：开时 mul_mat_id 的内层 Q4_K 内核换成 simdgroup 矩阵原语
    // （同样的切片/拷贝调度，只换内核，见 runtime/gemm_q4_k_simdgroup.hpp）。
    auto mulMatIdQ4K = [&](rt::BufferId w, rt::BufferId xs, rt::BufferId ys, std::uint32_t inDim,
                           std::uint32_t outDim, std::uint32_t xUsed) {
        // H06 grouped 优先：聚组路径取代逐 (token×专家) 派发（与 H05 合批是两个
        // 互斥的 MoE 调度模式；H06 关时下面 H04 / H05 / G10 路径逐句不变）。
        if (grouped) {
            return rt::mul_mat_id_q4_k_grouped(cache, queues, pool, w, xs, ys, groupPlan, inDim,
                                               outDim, n_expert, n_used, tokens, xUsed, task);
        }
        if (rt::h04SimdgroupEnabled()) {
            return rt::mul_mat_id_q4_k_simdgroup(cache, queues, pool, w, xs, ys, expert_ids,
                                                 inDim, outDim, n_expert, n_used, tokens, xUsed,
                                                 task);
        }
        return rt::mul_mat_id_q4_k(cache, queues, pool, w, xs, ys, expert_ids, inDim, outDim,
                                   n_expert, n_used, tokens, xUsed, task);
    };

    // ---- 1. 被选专家 gate / up（Q4_K mul_mat_id，x_used=1：所有 slot 共用 cur 行）----
    {
        RT_PROFILE_SCOPE("moe.mulmatid.gate");
        rs = mulMatIdQ4K(ffn_gate_exps, cur, gateE, n_embd, ff, 1u);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_exps");
    {
        RT_PROFILE_SCOPE("moe.mulmatid.up");
        rs = mulMatIdQ4K(ffn_up_exps, cur, upE, n_embd, ff, 1u);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_up_exps");

    // ---- 2. swiglu（无 clamp）----
    {
        RT_PROFILE_SCOPE("moe.swiglu");
        rs = rt::moe_swiglu(cache, queues, gateE, upE, hE, static_cast<std::uint32_t>(ffnSlots),
                            task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "swiglu");

    // ---- 3. 被选专家 down（x_used=n_used：每 slot 一行 swiglu 输出）----
    {
        RT_PROFILE_SCOPE("moe.mulmatid.down");
        rs = mulMatIdQ4K(ffn_down_exps, hE, downE, ff, n_embd, n_used);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_down_exps");

    // ---- 4. 共享专家（Q8_0 二维权重；T=1 gemv / T>1 gemm，照 G07 分派）----
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_gate");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff, nullptr,
                               task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff, tokens,
                               nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_up");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, tokens, nullptr,
                               task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_up_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.swiglu");
        rs = rt::moe_swiglu(cache, queues, sGate, sUp, sH,
                            static_cast<std::uint32_t>(shexpSlots), task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "shexp_swiglu");
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_down");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd, tokens,
                               nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_down_shexp");

    // ---- 5. 共享门：sigmoid(ffn_gate_inp_shexp · cur)（无 clamp）----
    {
        RT_PROFILE_SCOPE("moe.shexp.sigmoid");
        rs = rt::moe_shexp_gate(cache, queues, cur, ffn_gate_inp_shexp, sigBuf, n_embd, tokens,
                                task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_inp_shexp");

    // ---- 6. 加权合并（slot 0→n_used−1，路由顺序）+ 共享项 ----
    {
        RT_PROFILE_SCOPE("moe.merge");
        rs = rt::moe_merge(cache, queues, downE, wBuf, sVal, sigBuf, ffn_out, n_embd, n_used,
                           tokens, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_out");

    releaseTemps();
    return okStatus(task);
}

// ---- 批3：VE01/VE02 槽位分派路径 ----
//
// moe_experts 的数值孪生：路由（moe_route）→ 被选专家 gate/up/down 三段按 (层,专家)
// 借还槽位（assign 命中/驱逐 → bindSegment 段地址 → 校验 → mul_mat_id_q4_k_per_expert
// 逐段 gemv → releaseOccupancy）→ swiglu → 共享专家（原整张量路径）→ 合并。与
// moe_experts 的差异只在「路由专家权重源」：整张量缓冲 → 槽位段缓冲（借还计数）。
// 共享专家/合并/swiglu/路由逐句同口径，故数值与 moe_experts 一致（测试逐位核对）。
//
// 借还/驱逐计数可核：assign 返回 slot_index，mul_mat_id_q4_k_per_expert 用
// slot_segments 的 (buffer_id, seg_offset) 定位段；releaseOccupancy 按 batch_id 还槽。
// 在途保护：VE02 evictable() 要求 pins==0 ∧ inflight 空 ∧ 不在读取中——本函数在
// mul_mat_id 前 assign（pin+1），mul_mat_id 完成后 release（pin-1），故在途槽不被覆盖。
namespace {

// 批4：槽位分派批次号（唯一；供 pinners/releaseOccupancy 记账；不参与任何算术）。
std::uint64_t nextSlotBatchId() {
    static std::atomic<std::uint64_t> counter{0x0B04'0000'0000'0000ull};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

// 路由专家去重（保留首次出现次序，不排序）——与 VD01 纯逻辑层同口径。
std::vector<std::uint32_t> dedupRouteExperts(const std::uint32_t* ids, std::size_t total,
                                             std::uint32_t n_expert) {
    std::vector<std::uint32_t> uniq;
    uniq.reserve(total);
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(n_expert), 0);
    for (std::size_t i = 0; i < total; ++i) {
        const std::uint32_t e = ids[i];
        if (e < n_expert && seen[e] == 0) {
            seen[e] = 1;
            uniq.push_back(e);
        }
    }
    return uniq;
}

// 批4：存储读失败 → MoeStatus（错误带对象定位；stage="storage"；message 已含
// layer/expert/seg/shard/offset/length/首差字节；底层错误码 Internal 不可重试）。
MoeStatus storageFailureStatus(const StorageReadResult& rr, std::string_view task) {
    rt::Status es;
    es.code = rt::Status::Code::Internal;
    es.stage = "storage";
    es.object = static_cast<std::uint64_t>(rr.layer) << 32 |
                static_cast<std::uint64_t>(rr.expert);
    es.message = rr.message;
    MoeStatus st;
    st.code = MoeCode::RuntimeError;
    st.stage = "storage";
    st.object = "overmem_sync_read";
    st.task = std::string(task);
    st.message = rr.message;
    st.runtime = es;
    return st;
}

}  // namespace

// ---- 批3/批4：VE01/VE02 槽位分派路径 ----
//
// moe_experts 的数值孪生：路由（moe_route）→ 被选专家 gate/up/down 三段按 (层,专家)
// 借还槽位 → swiglu → 共享专家（原整张量路径）→ 合并。与 moe_experts 的差异只在
// 「路由专家权重源」。批4 起：
//   - storage 非空（生产 overmem 路径）：按 slot_index 取槽段缓冲（geom.slot_*）；
//     assign 未命中（空槽新放 / 驱逐复用）从存储真实读入该槽三段并校验（不命中即
//     重读，命中不再读）；本层唯一路由专家 > 槽数时按槽数分波（每波 assign→（按需
//     重读）→逐波 gemv/swiglu→release），分波只改「同时驻留哪些」，不改任何算术。
//   - storage 为空（批3 既有用例 / 无存储重读语义）：geom 按专家号预填段缓冲。
// 逐位一致：同内核（mul_mat_id_q4_k_per_expert）、同参数、同路由顺序；分波把每波
// slot 行拷进/拷出不影响任何数值。
MoeStatus moe_experts_slot_dispatch(
    rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool, int layer,
    rt::VESlotPool& slot_pool, const MoeExpertSlotGeom& geom, rt::BufferId cur,
    rt::BufferId ffn_gate_inp_shexp, rt::BufferId ffn_gate_shexp, rt::BufferId ffn_up_shexp,
    rt::BufferId ffn_down_shexp, const std::uint32_t* expert_ids, const float* weights,
    rt::BufferId ffn_out, std::uint32_t n_embd, std::uint32_t ff, std::uint32_t tokens,
    std::uint32_t n_expert, std::uint32_t n_used, std::string_view task,
    OverMemStorage* storage, MoeExpertPathStats* stats) {
    if (stats != nullptr) *stats = MoeExpertPathStats{};
    // ---- 参数校验（与 moe_experts 同序同式；不碰 GPU / 不借缓冲）----
    if (n_embd == 0 || n_embd > 8192) {
        return invalidArg("n_embd", "n_embd 必须在 1..8192 内（实际 " +
                                       std::to_string(n_embd) + "）", task);
    }
    if (ff == 0 || ff > 8192) {
        return invalidArg("ff", "ff 必须在 1..8192 内（实际 " + std::to_string(ff) + "）", task);
    }
    if (tokens == 0 || tokens > 2097152u) {
        return invalidArg("tokens", "tokens 必须在 1..2097152 内（实际 " +
                                        std::to_string(tokens) + "）", task);
    }
    if (n_expert == 0 || n_expert > 1048576u) {
        return invalidArg("n_expert", "n_expert 必须在 1..1048576 内（实际 " +
                                          std::to_string(n_expert) + "）", task);
    }
    if (n_used == 0 || n_used > 1024u) {
        return invalidArg("n_used", "n_used 必须在 1..1024 内（实际 " + std::to_string(n_used) +
                                        "）", task);
    }
    if (cur == 0) return invalidArg("cur", "cur 缓冲 id 为 0", task);
    if (ffn_gate_inp_shexp == 0) {
        return invalidArg("ffn_gate_inp_shexp", "ffn_gate_inp_shexp 缓冲 id 为 0", task);
    }
    if (ffn_gate_shexp == 0) return invalidArg("ffn_gate_shexp", "ffn_gate_shexp 缓冲 id 为 0", task);
    if (ffn_up_shexp == 0) return invalidArg("ffn_up_shexp", "ffn_up_shexp 缓冲 id 为 0", task);
    if (ffn_down_shexp == 0) {
        return invalidArg("ffn_down_shexp", "ffn_down_shexp 缓冲 id 为 0", task);
    }
    if (ffn_out == 0) return invalidArg("ffn_out", "ffn_out 缓冲 id 为 0", task);
    if (expert_ids == nullptr) return invalidArg("expert_ids", "expert_ids 指针为空", task);
    if (weights == nullptr) return invalidArg("weights", "weights 指针为空", task);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t id = expert_ids[static_cast<std::size_t>(t) * n_used + k];
            if (id >= n_expert) {
                return invalidArg("expert_ids", "expert_ids[" + std::to_string(t) + "][" +
                                                  std::to_string(k) + "] = " + std::to_string(id) +
                                                  " 越界：专家号必须在 [0, " +
                                                  std::to_string(n_expert) + ") 内", task);
            }
        }
    }
    // 槽位池 / 段几何校验。
    if (layer < 0 || layer >= slot_pool.layerCount()) {
        return invalidArg("layer", "槽位池层号越界: " + std::to_string(layer), task);
    }
    if (slot_pool.slotCount() == 0 || slot_pool.slotsPerLayer() <= 0) {
        return invalidArg("slot_pool", "槽位池无槽位（未构造或空层）", task);
    }
    const int nSlots = slot_pool.slotsPerLayer();
    if (storage != nullptr) {
        if (!storage->hasLayerGeom(layer)) {
            return invalidArg("storage", "缺本层段几何（storage 槽位重读不可用）: layer " +
                                             std::to_string(layer), task);
        }
        if (!storage->checksumsReady()) {
            return invalidArg("storage", "槽位重读缺段校验表（读入后必核，导入期须建表）", task);
        }
        const std::size_t needSlots = static_cast<std::size_t>(nSlots);
        if (geom.slot_gate_bufs.size() != needSlots || geom.slot_up_bufs.size() != needSlots ||
            geom.slot_down_bufs.size() != needSlots) {
            return invalidArg("slot_geom", "槽位段缓冲序列大小 != slots_per_layer", task);
        }
        for (int si = 0; si < nSlots; ++si) {
            if (geom.slot_gate_bufs[static_cast<std::size_t>(si)] == 0 ||
                geom.slot_up_bufs[static_cast<std::size_t>(si)] == 0 ||
                geom.slot_down_bufs[static_cast<std::size_t>(si)] == 0) {
                return invalidArg("slot_geom", "槽位 " + std::to_string(si) + " 段缓冲 id 为 0",
                                  task);
            }
        }
    } else {
        const std::size_t need = static_cast<std::size_t>(n_expert);
        if (geom.gate_w_bufs.size() != need || geom.up_w_bufs.size() != need ||
            geom.down_w_bufs.size() != need) {
            return invalidArg("slot_geom", "段几何缓冲序列大小 != n_expert", task);
        }
        for (std::size_t e = 0; e < need; ++e) {
            if (geom.gate_w_bufs[e] == 0 || geom.up_w_bufs[e] == 0 || geom.down_w_bufs[e] == 0) {
                return invalidArg("slot_geom", "专家 " + std::to_string(e) + " 段缓冲 id 为 0",
                                  task);
            }
        }
    }

    // ---- 临时缓冲（与 moe_experts 同口径；波内缓冲按波借还）----
    std::vector<rt::BufferId> temps;
    const std::string_view poolTask = task;
    auto allocTemp = [&](std::uint64_t bytes, const char* what, rt::BufferId& outId) -> rt::Status {
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        rt::Status st = pool.allocate(desc, outId, ptr, outBytes, poolTask);
        if (st.code == rt::Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            st.message = std::string("moe_experts_slot_dispatch: 临时缓冲 ") + what +
                         " 分配失败：" + st.message;
        }
        return st;
    };
    auto releaseTemps = [&]() {
        for (auto it = temps.rbegin(); it != temps.rend(); ++it) pool.release(*it, poolTask);
        temps.clear();
    };
    auto releaseSince = [&](std::size_t mark) {
        for (std::size_t i = temps.size(); i > mark; --i) pool.release(temps[i - 1], poolTask);
        temps.resize(mark);
    };

    const std::uint64_t T = tokens;
    const std::uint64_t used = n_used;
    const std::size_t totalSlots = static_cast<std::size_t>(T * used);
    const std::uint64_t downSlots = T * used * n_embd;
    const std::uint64_t shexpSlots = T * ff;
    const std::uint64_t outElems = T * n_embd;
    rt::BufferId downE = 0;
    rt::BufferId sGate = 0, sUp = 0, sH = 0, sVal = 0;
    rt::BufferId sigBuf = 0, wBuf = 0;
    rt::Status rs = allocTemp(downSlots * sizeof(float), "downE", downE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sGate", sGate);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sUp", sUp);
    if (rs.code == rt::Status::Code::Ok) rs = allocTemp(shexpSlots * sizeof(float), "sH", sH);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(outElems * sizeof(float), "sVal", sVal);
    if (rs.code == rt::Status::Code::Ok) rs = allocTemp(T * sizeof(float), "sig", sigBuf);
    void* wPtr = nullptr;
    if (rs.code == rt::Status::Code::Ok) {
        rt::BufferDesc desc;
        desc.bytes = T * used * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::Bytes outBytes = 0;
        rs = pool.allocate(desc, wBuf, wPtr, outBytes, poolTask);
        if (rs.code == rt::Status::Code::Ok) {
            temps.push_back(wBuf);
            std::memcpy(wPtr, weights, static_cast<std::size_t>(T * used) * sizeof(float));
        } else {
            rs.message = "moe_experts_slot_dispatch: 临时缓冲 wBuf 分配失败：" + rs.message;
        }
    }
    if (rs.code != rt::Status::Code::Ok) {
        releaseTemps();
        return runtimeError(rs, "temps", task);
    }
    auto fail = [&](const rt::Status& err, const char* object) -> MoeStatus {
        releaseTemps();
        return runtimeError(err, object, task);
    };

    // ---- 路由专家原序去重 ----
    const std::vector<std::uint32_t> uniq = dedupRouteExperts(expert_ids, totalSlots, n_expert);
    const std::uint64_t readsBefore = storage ? storage->reader().totalReads() : 0;
    const std::uint64_t retriesBefore = storage ? storage->reader().totalRetries() : 0;
    const std::uint64_t bytesBefore = storage ? storage->reader().totalBytesRead() : 0;
    std::uint32_t waves = 0, evictions = 0, hits = 0, misses = 0;
    // 批5 异步分支计数（prefetchOn=false 时全部保持零值）。
    bool asyncActive = false, asyncDoubleBuf = false;
    std::uint32_t asyncWaveCap = 0;
    std::uint64_t asyncSubmitted = 0, asyncClaimed = 0, asyncSettled = 0, asyncCancelled = 0;
    std::uint64_t asyncFbSync = 0, asyncQueueFull = 0, asyncEnqTimeouts = 0;
    std::uint64_t asyncLateW = 0, asyncReclaimed = 0, asyncIsolates = 0, asyncReaderExits = 0;
    std::uint64_t asyncOrphaned = 0;
    std::string asyncReason;

    // 波内计算（给定路由槽位子集 + 专家→槽位映射）：与批3/批4 逐句同口径（同内核、
    // 同参数、同路由原序），只把「哪几个槽位同批算」参数化——逐槽位 gemv 相互独立，
    // 拆批不改任何数值（§10 同核同序）。errObj 非空 = 失败环节名；失败时调用方
    // releaseTemps 统一归还。
    auto computeSlots = [&](const std::vector<std::uint32_t>& slotIdx,
                            const std::vector<std::pair<std::uint32_t, int>>& assigned,
                            const char*& errObj) -> rt::Status {
        errObj = nullptr;
        const std::size_t M = slotIdx.size();
        rt::Status st;
        if (M == 0) return st;
        std::vector<rt::BufferId> wbG(M, 0), wbU(M, 0), wbD(M, 0);
        std::vector<std::uint64_t> woffsG(M, 0), woffsU(M, 0), woffsD(M, 0);
        std::vector<std::uint32_t> idsWave(M, 0);
        for (std::size_t j = 0; j < M; ++j) {
            const std::uint32_t e = expert_ids[slotIdx[j]];
            idsWave[j] = e;
            int slot = -1;
            for (const auto& pr : assigned) {
                if (pr.first == e) {
                    slot = pr.second;
                    break;
                }
            }
            if (slot < 0) {
                st.code = rt::Status::Code::Internal;
                st.stage = "engine";
                st.message = "moe_experts_slot_dispatch: 波内专家无槽位映射: " +
                             std::to_string(e);
                errObj = "wave_map";
                return st;
            }
            if (storage != nullptr) {
                wbG[j] = geom.slot_gate_bufs[static_cast<std::size_t>(slot)];
                wbU[j] = geom.slot_up_bufs[static_cast<std::size_t>(slot)];
                wbD[j] = geom.slot_down_bufs[static_cast<std::size_t>(slot)];
            } else {
                wbG[j] = geom.gate_w_bufs[e];
                wbU[j] = geom.up_w_bufs[e];
                wbD[j] = geom.down_w_bufs[e];
                woffsG[j] = geom.gate_w_offs[e];  // 批3：三段 w_offs 各自给
                woffsU[j] = geom.up_w_offs[e];
                woffsD[j] = geom.down_w_offs[e];
            }
        }
        const std::size_t mark = temps.size();
        rt::BufferId xW = 0, gW = 0, uW = 0, hW = 0, yW = 0;
        st = allocTemp(static_cast<std::uint64_t>(M) * n_embd * sizeof(float), "wave.x", xW);
        if (st.code == rt::Status::Code::Ok)
            st = allocTemp(static_cast<std::uint64_t>(M) * ff * sizeof(float), "wave.g", gW);
        if (st.code == rt::Status::Code::Ok)
            st = allocTemp(static_cast<std::uint64_t>(M) * ff * sizeof(float), "wave.u", uW);
        if (st.code == rt::Status::Code::Ok)
            st = allocTemp(static_cast<std::uint64_t>(M) * ff * sizeof(float), "wave.h", hW);
        if (st.code == rt::Status::Code::Ok)
            st = allocTemp(static_cast<std::uint64_t>(M) * n_embd * sizeof(float), "wave.y", yW);
        if (st.code != rt::Status::Code::Ok) {
            errObj = "wave_temps";
            return st;
        }
        // gate/up 输入行（x_used=1）：xW 第 j 行 = cur 第 (slot/n_used) 行。
        const float* curHost = static_cast<const float*>(pool.bufferCpuPtr(cur));
        float* xHost = static_cast<float*>(pool.bufferCpuPtr(xW));
        for (std::size_t j = 0; j < M; ++j) {
            const std::size_t t = static_cast<std::size_t>(slotIdx[j]) / n_used;
            std::memcpy(xHost + j * n_embd, curHost + t * n_embd,
                        static_cast<std::size_t>(n_embd) * sizeof(float));
        }
        // 延迟批次（仅超内存路径 allowed）：gate → up → swiglu → down 是同批内按序
        // 执行的 GPU 链、无 CPU 读，合并进一个 submitBatch，末尾一次 wait（同核同序）。
        rt::deferred::BatchScope slotBatch(cache, queues, pool, task);
        st = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, wbG, woffsG, idsWave.data(), xW,
                                            gW, n_embd, ff, n_expert, /*n_used=*/1u,
                                            static_cast<std::uint32_t>(M), /*x_used=*/1u, task);
        if (st.code != rt::Status::Code::Ok) {
            errObj = "ffn_gate_exps";
            return st;
        }
        st = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, wbU, woffsU, idsWave.data(), xW,
                                            uW, n_embd, ff, n_expert, /*n_used=*/1u,
                                            static_cast<std::uint32_t>(M), /*x_used=*/1u, task);
        if (st.code != rt::Status::Code::Ok) {
            errObj = "ffn_up_exps";
            return st;
        }
        st = rt::moe_swiglu(cache, queues, gW, uW, hW, static_cast<std::uint32_t>(M * ff), task);
        if (st.code != rt::Status::Code::Ok) {
            errObj = "swiglu";
            return st;
        }
        // down 输入行（x_used=1）：hW 第 j 行 = 该 slot 的 swiglu 输出。
        st = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, wbD, woffsD, idsWave.data(), hW,
                                            yW, ff, n_embd, n_expert, /*n_used=*/1u,
                                            static_cast<std::uint32_t>(M), /*x_used=*/1u, task);
        if (st.code != rt::Status::Code::Ok) {
            errObj = "ffn_down_exps";
            return st;
        }
        st = slotBatch.commit();
        if (st.code != rt::Status::Code::Ok) {
            errObj = "wave_batch_commit";
            return st;
        }
        // 散射本批 down 输出回全局逐 slot 布局（merge 按路由原序加权）。
        float* downHost = static_cast<float*>(pool.bufferCpuPtr(downE));
        const float* yHost = static_cast<const float*>(pool.bufferCpuPtr(yW));
        for (std::size_t j = 0; j < M; ++j) {
            std::memcpy(downHost + static_cast<std::size_t>(slotIdx[j]) * n_embd,
                        yHost + j * n_embd, static_cast<std::size_t>(n_embd) * sizeof(float));
        }
        releaseSince(mark);
        return st;
    };

    // 批5：异步预取开关（env QWEN4EXP_VF02_PREFETCH；默认关 → 批4 同步槽位分派逐位不变；
    // 存储未就绪不启用）。K04 强制基线由 vf02PrefetchEnabledFromEnv 内处理。
    // 与 engine/qwen4exp_prefetch.cpp 的 vf02PrefetchEnabledFromEnv 同口径（只认
    // 1/true/on；默认关；K04 强制基线关闭）；此处内联以免新增链接单元。
    bool prefetchOn = false;
    if (storage != nullptr && !rt::forceBaselineEnabled()) {
        if (const char* env = std::getenv("QWEN4EXP_VF02_PREFETCH")) {
            prefetchOn = std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
                         std::strcmp(env, "on") == 0;
        }
    }

    if (!prefetchOn) {
        // ---- 批4 同步槽位分派（逐位不变）：每波 assign（+未命中重读）→ 逐波 gemv/swiglu → release ----
        for (std::size_t w0 = 0; w0 < uniq.size(); w0 += static_cast<std::size_t>(nSlots)) {
            const std::size_t w1 =
                std::min(uniq.size(), w0 + static_cast<std::size_t>(nSlots));
            const std::size_t W = w1 - w0;
            const std::uint64_t batchId = nextSlotBatchId();
            ++waves;
            const bool qp = rt::qprof::enabled();
            const std::int64_t qT0 = qp ? rt::qprof::nowNs() : 0;
            std::int64_t qReadEnd = qT0;
            std::vector<std::pair<std::uint32_t, int>> assigned;  // (expert, slot_index)
            assigned.reserve(W);
            auto releaseAssigned = [&]() {
                for (auto& pr : assigned) slot_pool.releaseOccupancy(layer, pr.second, batchId);
                assigned.clear();
            };
            for (std::size_t i = w0; i < w1; ++i) {
                const std::uint32_t e = uniq[i];
                const auto ar = slot_pool.assign(layer, static_cast<int>(e), batchId);
                if (ar.result.code != rt::VESlotResult::Code::Ok || ar.slot == nullptr) {
                    releaseAssigned();
                    releaseTemps();
                    if (stats != nullptr) stats->ok = false;
                    rt::Status es;
                    es.code = rt::Status::Code::InvalidArgument;
                    es.stage = "queue";
                    es.message = "moe_experts_slot_dispatch: 专家 " + std::to_string(e) +
                                 " 槽位分配失败（" + std::string(ar.result.message) + "）";
                    return runtimeError(es, "slot_assign", task);
                }
                const int slot = ar.slot->slot_index;
                assigned.emplace_back(e, slot);
                if (ar.result.content_hit) {
                    ++hits;
                    continue;
                }
                ++misses;
                if (ar.result.evicted) ++evictions;
                if (storage != nullptr) {
                    // 未命中（空槽新放 / 驱逐复用）→ 从存储真实读入该槽三段并校验。
                    const rt::BufferId bid[3] = {
                        geom.slot_gate_bufs[static_cast<std::size_t>(slot)],
                        geom.slot_up_bufs[static_cast<std::size_t>(slot)],
                        geom.slot_down_bufs[static_cast<std::size_t>(slot)]};
                    std::uint8_t* dst[3] = {nullptr, nullptr, nullptr};
                    std::uint64_t cap[3] = {0, 0, 0};
                    for (int seg = 0; seg < 3; ++seg) {
                        dst[seg] = static_cast<std::uint8_t*>(pool.bufferCpuPtr(bid[seg]));
                        cap[seg] = pool.bufferBytes(bid[seg]);
                    }
                    StorageReadResult rr;
                    int failSeg = -1;
                    if (!storage->readExpertSegments(layer, e, dst, cap, &rr, &failSeg)) {
                        // 失败不进缓存：assign 刚放入的内容标记必须失效（否则下次同专家
                        // 误当命中跳过重读，读到未校验的旧字节）；再还 pin/临时缓冲。
                        slot_pool.invalidateContent(layer, slot);
                        releaseAssigned();
                        releaseTemps();
                        if (stats != nullptr) stats->ok = false;
                        return storageFailureStatus(rr, task);
                    }
                }
            }
            if (qp) qReadEnd = rt::qprof::nowNs();
            // 本波涉及的全局 slot 序（expert_ids 原序中的位置）。
            std::vector<std::uint32_t> waveSlots;
            waveSlots.reserve(totalSlots);
            for (std::size_t s = 0; s < totalSlots; ++s) {
                const std::uint32_t e = expert_ids[s];
                bool inWave = false;
                for (const auto& pr : assigned) {
                    if (pr.first == e) {
                        inWave = true;
                        break;
                    }
                }
                if (inWave) waveSlots.push_back(static_cast<std::uint32_t>(s));
            }
            if (waveSlots.empty()) {
                releaseAssigned();
                continue;
            }
            const char* errObj = nullptr;
            rs = computeSlots(waveSlots, assigned, errObj);
            if (rs.code != rt::Status::Code::Ok) {
                releaseAssigned();
                return fail(rs, errObj != nullptr ? errObj : "wave_compute");
            }
            if (qp) {
                const std::int64_t qEnd = rt::qprof::nowNs();
                const std::uint64_t totalWaves =
                    (uniq.size() + static_cast<std::size_t>(nSlots) - 1) /
                    static_cast<std::size_t>(nSlots);
                rt::qprof::noteWave(layer, waves, totalWaves, W,
                                    static_cast<std::uint64_t>(nSlots),
                                    static_cast<std::uint64_t>(nSlots), qEnd - qReadEnd,
                                    qReadEnd - qT0, 0, "sync_slot");
            }
            releaseAssigned();
        }
    } else {
        // ---- 批5：VF02 异步预取 + 分波接真实执行路径（§9.3/§9.4）----
        // 固定 1 个读线程 + 有界队列；波 k 计算时读波 k+1（双缓冲 C=⌊N/2⌋ 时波 k+1
        // 的槽位来自当前波未 pin 的另一半）；波内先算就绪（命中/同步回退）再等预取读
        // 完成的余下部分。预取不可用 → 撤销未领取/孤儿（无旧写）后原槽同步补读；旧读
        // 未停（已领取且等待超时）→ 隔离计费、零重写，等旧读真实返回后回收一次。
        const PrefetchAsyncConfig cfg = prefetchAsyncConfigFromEnv();
        std::size_t C = static_cast<std::size_t>(nSlots);
        bool doubleBuf = false;
        if (cfg.wave_capacity > 0) {
            C = std::min<std::size_t>(cfg.wave_capacity, static_cast<std::size_t>(nSlots));
        } else if (nSlots >= 2 * static_cast<int>(n_used)) {
            C = static_cast<std::size_t>(nSlots / 2);
            doubleBuf = true;
        }
        if (C == 0) C = 1;
        bool planFallback = false;
        const std::vector<PrefetchWave> wplan =
            planPrefetchWaves(expert_ids, T, used, n_expert, C, &planFallback);
        if (wplan.empty()) {
            releaseTemps();
            if (stats != nullptr) stats->ok = false;
            rt::Status es;
            es.code = rt::Status::Code::InvalidArgument;
            es.stage = "engine";
            es.message = "moe_experts_slot_dispatch: 异步分波计划为空";
            return runtimeError(es, "wave_plan", task);
        }
        // 默认队列容量 = 2×波容量：足够同时容纳本波与下一波的未命中请求（双缓冲预取
        // 不该因队列过小误报队满）；测试/Plan 可用 QWEN4EXP_VF02_QUEUE_CAP 显式限小。
        const std::size_t qcap = cfg.queue_capacity > 0 ? cfg.queue_capacity : 2 * C;
        PrefetchReader reader(storage, qcap);
        reader.start();

        std::string reason;
        auto noteReason = [&](const std::string& r) {
            if (reason.empty()) reason = r;
        };
        std::uint64_t settledLocal = 0, fbSync = 0, isolates = 0;
        std::uint64_t lateW = 0, reclaimed = 0;

        struct JobEntry {
            std::uint64_t id = 0;
            std::uint32_t expert = 0;
            int slot = -1;
            std::vector<std::uint32_t> routeSlots;
        };
        struct Prepared {
            std::uint64_t batchId = 0;
            std::vector<std::pair<std::uint32_t, int>> assigned;
            std::vector<std::uint32_t> readySlots;
            std::vector<JobEntry> jobs;
        };

        auto releasePrepared = [&](Prepared& p) {
            for (auto& pr : p.assigned) slot_pool.releaseOccupancy(layer, pr.second, p.batchId);
            p.assigned.clear();
        };
        // 清理：关闭读线程（撤销未领取；在途读等真实返回后 join）→ 未落地的槽内容
        // 失效（不留下「正在读/未校验」的内容标记）→ 还 pin → 还临时缓冲。
        auto cleanupAsync = [&](Prepared& cur, Prepared& nxt, bool releaseTempBufs) {
            reader.shutdown();
            for (Prepared* p : {&cur, &nxt}) {
                for (auto& je : p->jobs) {
                    const rt::VESlot* sl = slot_pool.getSlot(layer, je.slot);
                    if (sl != nullptr && sl->load != rt::VESlot::Load::Ready) {
                        slot_pool.invalidateContent(layer, je.slot);
                    }
                }
                releasePrepared(*p);
            }
            // 正常成功路径不能还临时缓冲（共享专家/合并还要用）；仅失败清理才全还。
            if (releaseTempBufs) releaseTemps();
        };
        // 同步补读一个已 assign、无旧写的槽（预取不可用回退路径）。
        auto syncFillSlot = [&](std::uint32_t e, int slot, StorageReadResult* outRr) -> bool {
            const rt::BufferId bid[3] = {
                geom.slot_gate_bufs[static_cast<std::size_t>(slot)],
                geom.slot_up_bufs[static_cast<std::size_t>(slot)],
                geom.slot_down_bufs[static_cast<std::size_t>(slot)]};
            std::uint8_t* dst[3] = {nullptr, nullptr, nullptr};
            std::uint64_t cap[3] = {0, 0, 0};
            for (int seg = 0; seg < 3; ++seg) {
                dst[seg] = static_cast<std::uint8_t*>(pool.bufferCpuPtr(bid[seg]));
                cap[seg] = pool.bufferBytes(bid[seg]);
            }
            StorageReadResult rr;
            int failSeg = -1;
            if (!storage->readExpertSegments(layer, e, dst, cap, &rr, &failSeg)) {
                slot_pool.invalidateContent(layer, slot);
                if (outRr != nullptr) *outRr = rr;
                return false;
            }
            slot_pool.setSlotLoad(layer, slot, rt::VESlot::Load::Ready);
            return true;
        };

        // 准备一波：assign 本波全部专家（pin）；命中→就绪；未命中→Reading + 入队预取，
        // 入队被拒（队满/入队超时/读线程退出）→ 无旧写 → 原槽同步补读（记原因/计数）。
        auto prepareWave = [&](const PrefetchWave& w, Prepared& out, MoeStatus* errOut) -> bool {
            out = Prepared{};
            out.batchId = nextSlotBatchId();
            for (const std::uint32_t e : w.experts) {
                const auto ar = slot_pool.assign(layer, static_cast<int>(e), out.batchId);
                if (ar.result.code != rt::VESlotResult::Code::Ok || ar.slot == nullptr) {
                    for (auto& je : out.jobs) (void)reader.cancel(je.id);
                    for (auto& je : out.jobs) {
                        const rt::VESlot* sl = slot_pool.getSlot(layer, je.slot);
                        if (sl != nullptr && sl->load != rt::VESlot::Load::Ready)
                            slot_pool.invalidateContent(layer, je.slot);
                    }
                    releasePrepared(out);
                    rt::Status es;
                    es.code = rt::Status::Code::InvalidArgument;
                    es.stage = "queue";
                    es.message = "moe_experts_slot_dispatch: 专家 " + std::to_string(e) +
                                 " 槽位分配失败（" + std::string(ar.result.message) + "）";
                    *errOut = runtimeError(es, "slot_assign", task);
                    return false;
                }
                const int slot = ar.slot->slot_index;
                out.assigned.emplace_back(e, slot);
                std::vector<std::uint32_t> rs;
                for (const std::size_t s : w.route_slots) {
                    if (expert_ids[s] == e) rs.push_back(static_cast<std::uint32_t>(s));
                }
                if (ar.result.content_hit) {
                    ++hits;
                    out.readySlots.insert(out.readySlots.end(), rs.begin(), rs.end());
                    continue;
                }
                ++misses;
                if (ar.result.evicted) ++evictions;
                slot_pool.setSlotLoad(layer, slot, rt::VESlot::Load::Reading);
                PrefetchJobSpec spec;
                spec.layer = layer;
                spec.expert = e;
                spec.slot_index = slot;
                const rt::BufferId bid[3] = {
                    geom.slot_gate_bufs[static_cast<std::size_t>(slot)],
                    geom.slot_up_bufs[static_cast<std::size_t>(slot)],
                    geom.slot_down_bufs[static_cast<std::size_t>(slot)]};
                for (int seg = 0; seg < 3; ++seg) {
                    spec.dst[seg] = static_cast<std::uint8_t*>(pool.bufferCpuPtr(bid[seg]));
                    spec.cap[seg] = pool.bufferBytes(bid[seg]);
                }
                std::uint64_t jid = 0;
                const PrefetchSubmitStatus ss =
                    reader.submit(spec, &jid, cfg.enqueue_timeout_ms);
                if (ss == PrefetchSubmitStatus::Accepted) {
                    JobEntry je;
                    je.id = jid;
                    je.expert = e;
                    je.slot = slot;
                    je.routeSlots = std::move(rs);
                    out.jobs.push_back(std::move(je));
                    continue;
                }
                // 预取不可用（无旧写）：原槽同步补读并记录原因。
                noteReason(prefetchSubmitStatusName(ss));
                StorageReadResult rr;
                if (!syncFillSlot(e, slot, &rr)) {
                    for (auto& je : out.jobs) (void)reader.cancel(je.id);
                    for (auto& je : out.jobs) {
                        const rt::VESlot* sl = slot_pool.getSlot(layer, je.slot);
                        if (sl != nullptr && sl->load != rt::VESlot::Load::Ready)
                            slot_pool.invalidateContent(layer, je.slot);
                    }
                    releasePrepared(out);
                    *errOut = storageFailureStatus(rr, task);
                    return false;
                }
                ++fbSync;
                out.readySlots.insert(out.readySlots.end(), rs.begin(), rs.end());
            }
            return true;
        };

        Prepared cur, nxt;
        MoeStatus perr;
        if (!prepareWave(wplan[0], cur, &perr)) {
            cleanupAsync(cur, nxt, true);
            if (stats != nullptr) stats->ok = false;
            return perr;
        }
        waves = static_cast<std::uint32_t>(wplan.size());
        bool asyncFailed = false;
        MoeStatus asyncErr;
        for (std::size_t wi = 0; wi < wplan.size() && !asyncFailed; ++wi) {
            const bool qp = rt::qprof::enabled();
            const std::int64_t qWaveStart = qp ? rt::qprof::nowNs() : 0;
            std::int64_t qComputeNs = 0, qWaitNs = 0, qPrepareEnd = qWaveStart;
            std::int64_t qLastComputeEnd = qWaveStart;
            // 1) 本波计算前先把下一波 assign+入队（本波计算时读下一波）。仅当两波 expert
            //    数之和 ≤ 槽数 N（双缓冲 C ≤ N/2 自动满足）才提前；否则等本波还 pin 后再准备。
            bool nextPrepared = false;
            if (wi + 1 < wplan.size()) {
                const std::size_t need = cur.assigned.size() + wplan[wi + 1].experts.size();
                if (need <= static_cast<std::size_t>(nSlots)) {
                    if (!prepareWave(wplan[wi + 1], nxt, &perr)) {
                        asyncErr = perr;
                        asyncFailed = true;
                        break;
                    }
                    nextPrepared = true;
                }
            }
            if (qp) qPrepareEnd = rt::qprof::nowNs();
            // 2) 先算本波已就绪部分（命中 + 同步回退补读）——与在途预取读重叠。
            std::sort(cur.readySlots.begin(), cur.readySlots.end());
            const char* errObj = nullptr;
            if (!cur.readySlots.empty()) {
                const std::int64_t qc0 = qp ? rt::qprof::nowNs() : 0;
                rs = computeSlots(cur.readySlots, cur.assigned, errObj);
                if (rs.code != rt::Status::Code::Ok) {
                    asyncErr = runtimeError(rs, errObj != nullptr ? errObj : "wave_compute", task);
                    asyncFailed = true;
                    break;
                }
                if (qp) {
                    qLastComputeEnd = rt::qprof::nowNs();
                    qComputeNs += qLastComputeEnd - qc0;
                }
            }
            // 3) 等本波预取读完成（带超时）。超时/预取不可用按 §9.3 判：
            //    未领取 → 撤销（无旧写）→ 原槽同步补读；旧读未停（已领取）→ 隔离计费、零重写。
            std::vector<std::uint32_t> afterWait;
            const std::int64_t qw0 = qp ? rt::qprof::nowNs() : 0;
            for (auto& je : cur.jobs) {
                PrefetchJobOutcome oc;
                bool got = reader.waitFor(je.id, cfg.wait_timeout_ms, &oc);
                if (!got) {
                    const PrefetchJobState js = reader.jobState(je.id);
                    if (js == PrefetchJobState::Done || js == PrefetchJobState::AbandonedDone) {
                        got = reader.waitFor(je.id, 0, &oc);
                    } else if (js == PrefetchJobState::Queued ||
                               js == PrefetchJobState::Orphaned ||
                               js == PrefetchJobState::Cancelled) {
                        // 封住旧请求：锁内撤销未领取（或孤儿/已撤）→ 无旧写 → 原槽同步补读。
                        const PrefetchCancelStatus cs = reader.cancel(je.id);
                        if (cs == PrefetchCancelStatus::Revoked ||
                            cs == PrefetchCancelStatus::Orphaned) {
                            noteReason(cs == PrefetchCancelStatus::Revoked
                                           ? "prefetch_cancel_unclaimed"
                                           : "prefetch_reader_exited");
                            StorageReadResult rr;
                            if (!syncFillSlot(je.expert, je.slot, &rr)) {
                                asyncErr = storageFailureStatus(rr, task);
                                asyncFailed = true;
                                break;
                            }
                            ++fbSync;
                            afterWait.insert(afterWait.end(), je.routeSlots.begin(),
                                             je.routeSlots.end());
                            continue;
                        }
                        // 状态在判定后变化（刚被领取）→ 落到隔离路径。
                    }
                    // 旧读未停（已领取/在途）：veAssessReread 复核 → 隔离计费、零重写。
                    const rt::VESlot* v = slot_pool.getSlot(layer, je.slot);
                    rt::RereadContext rctx;
                    rctx.slot = v;
                    rctx.in_flight_writer = &je.id;  // 非空 = 旧读未停（归属明确）
                    rctx.request_valid = true;
                    rctx.prefetch_unavailable = true;
                    const rt::RereadAssessment ra = rt::veAssessReread(rctx);
                    const bool isolate =
                        ra.verdict == rt::RereadVerdict::IsolateAndBill ||
                        ra.verdict == rt::RereadVerdict::CorruptNotReread ||
                        ra.verdict == rt::RereadVerdict::RequestInvalid;
                    if (isolate) ++isolates;
                    // 隔离是终止性裁决：回退原因记为隔离码（覆盖先前的非致命回退原因）。
                    reason = rt::prefetchCodeName(ra.verdict == rt::RereadVerdict::CorruptNotReread
                                                      ? rt::PrefetchCode::CorruptNotReread
                                                      : rt::PrefetchCode::IsolateAndBill);
                    // 在途读标 abandoned：读真实返回时只计迟到写 + 回收一次（不消费/不使用）。
                    (void)reader.markAbandoned(je.id);
                    // 先记录迟到写/回收（cleanupAsync 的 shutdown 会等旧读真实返回并 join）。
                    asyncErr = MoeStatus{};
                    rt::Status es;
                    es.code = rt::Status::Code::Internal;
                    es.stage = "prefetch";
                    es.message = "moe_experts_slot_dispatch: 预取不可用且旧读未停（隔离计费、零"
                                 "重写）layer=" + std::to_string(layer) + " expert=" +
                                 std::to_string(je.expert) + " slot=" + std::to_string(je.slot) +
                                 " verdict=" + rt::rereadVerdictName(ra.verdict);
                    asyncErr.code = MoeCode::RuntimeError;
                    asyncErr.stage = "prefetch";
                    asyncErr.object = "overmem_prefetch";
                    asyncErr.task = std::string(task);
                    asyncErr.message = es.message;
                    asyncErr.runtime = es;
                    asyncFailed = true;
                    break;
                }
                // got == true：读请求终态。
                if (oc.ok) {
                    slot_pool.setSlotLoad(layer, je.slot, rt::VESlot::Load::Ready);
                    ++settledLocal;
                    afterWait.insert(afterWait.end(), je.routeSlots.begin(),
                                     je.routeSlots.end());
                } else {
                    // 读失败/校验损坏：损坏不掩盖，不走预取回退、不重读；内容失效后返回。
                    slot_pool.invalidateContent(layer, je.slot);
                    if (oc.corrupt) noteReason("prefetch_corrupt_not_reread");
                    asyncErr = storageFailureStatus(oc.rr, task);
                    asyncFailed = true;
                    break;
                }
            }
            if (qp) qWaitNs += rt::qprof::nowNs() - qw0;
            if (asyncFailed) break;
            // 4) 计算本波余下（预取/同步补读完成）的槽位。
            std::sort(afterWait.begin(), afterWait.end());
            if (!afterWait.empty()) {
                errObj = nullptr;
                const std::int64_t qc0 = qp ? rt::qprof::nowNs() : 0;
                rs = computeSlots(afterWait, cur.assigned, errObj);
                if (rs.code != rt::Status::Code::Ok) {
                    asyncErr = runtimeError(rs, errObj != nullptr ? errObj : "wave_compute", task);
                    asyncFailed = true;
                    break;
                }
                if (qp) {
                    qLastComputeEnd = rt::qprof::nowNs();
                    qComputeNs += qLastComputeEnd - qc0;
                }
            }
            if (qp) {
                // 重叠口径（估算）：下一波预取已入队时，本波计算区间与「下一波读取在途
                // 窗口」的重叠 = 本波计算结束时刻 − 下一波入队完成时刻（夹到 [0, compute]）。
                std::int64_t overlap = 0;
                if (nextPrepared && qLastComputeEnd > qPrepareEnd) {
                    overlap = qLastComputeEnd - qPrepareEnd;
                    if (overlap > qComputeNs) overlap = qComputeNs;
                }
                rt::qprof::noteWave(layer, wi + 1, wplan.size(), cur.assigned.size(),
                                    static_cast<std::uint64_t>(nSlots), static_cast<std::uint64_t>(C),
                                    qComputeNs, qWaitNs, overlap,
                                    doubleBuf ? "async_double" : "async_single");
            }
            // 5) 还本波 pin；推进到下一波（已提前准备的直接切换，否则现在准备）。
            releasePrepared(cur);
            if (nextPrepared) {
                cur = std::move(nxt);
                nxt = Prepared{};
            } else if (wi + 1 < wplan.size()) {
                if (!prepareWave(wplan[wi + 1], cur, &perr)) {
                    asyncErr = perr;
                    asyncFailed = true;
                    break;
                }
            }
        }
        cleanupAsync(cur, nxt, asyncFailed);
        lateW = reader.lateWriteCount();
        reclaimed = reader.reclaimedCount();
        if (asyncFailed) {
            if (stats != nullptr) {
                stats->ok = false;
                stats->content_hits = hits;
                stats->content_misses = misses;
                stats->evictions = evictions;
                stats->waves = waves;
                stats->wave_capacity = static_cast<std::uint32_t>(C);
                stats->prefetch_active = true;
                stats->prefetch_double_buffer = doubleBuf;
                stats->prefetch_submitted = reader.submittedCount();
                stats->prefetch_claimed = reader.claimedCount();
                stats->prefetch_settled = settledLocal;
                stats->prefetch_cancelled = reader.cancelledCount() + reader.orphanedCount();
                stats->prefetch_fallback_sync = fbSync;
                stats->prefetch_queue_full = reader.queueFullCount();
                stats->prefetch_enqueue_timeouts = reader.enqueueTimeoutCount();
                stats->prefetch_late_writes = lateW;
                stats->prefetch_reclaimed = reclaimed;
                stats->prefetch_isolated = isolates;
                stats->prefetch_reader_exits = reader.readerExitCount();
                stats->fallback_reason = reason;
                stats->reads = storage->reader().totalReads() - readsBefore;
                stats->retries = storage->reader().totalRetries() - retriesBefore;
                stats->read_bytes = storage->reader().totalBytesRead() - bytesBefore;
            }
            return asyncErr;
        }
        // 异步分支统计在末尾统一填（与同步分支共用 stats 赋值处）；reader 计数在
        // cleanupAsync（shutdown/join）之后才完整。
        asyncActive = true;
        asyncDoubleBuf = doubleBuf;
        asyncWaveCap = static_cast<std::uint32_t>(C);
        asyncSubmitted = reader.submittedCount();
        asyncClaimed = reader.claimedCount();
        asyncSettled = settledLocal;
        asyncCancelled = reader.cancelledCount() + reader.orphanedCount();
        asyncOrphaned = reader.orphanedCount();
        rt::qprof::notePrefetchQueueDepth(reader.queueDepthMax());
        asyncFbSync = fbSync;
        asyncQueueFull = reader.queueFullCount();
        asyncEnqTimeouts = reader.enqueueTimeoutCount();
        asyncLateW = lateW;
        asyncReclaimed = reclaimed;
        asyncIsolates = isolates;
        asyncReaderExits = reader.readerExitCount();
        asyncReason = reason;
    }

    // 共享专家 + merge（仅超内存路径 allowed）：gate/up/swiglu/down/sigmoid 与 merge
    // 是同一批内按序执行的 GPU 链（merge 的 downE/wBuf 由 CPU 在作用域外写好），
    // 合并进一个 submitBatch，末尾一次 wait（同核同序，逐位一致）。
    rt::deferred::BatchScope shexpBatch(cache, queues, pool, task);
    // ---- 共享专家（原整张量路径，逐位同 moe_experts）----
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_gate");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff, tokens,
                               nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_up");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, tokens,
                                         nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, tokens, nullptr,
                               task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_up_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.swiglu");
        rs = rt::moe_swiglu(cache, queues, sGate, sUp, sH, static_cast<std::uint32_t>(shexpSlots),
                             task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "shexp_swiglu");
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_down");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd, tokens,
                               nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_down_shexp");

    // ---- 共享门：sigmoid(ffn_gate_inp_shexp · cur)（无 clamp）----
    {
        RT_PROFILE_SCOPE("moe.shexp.sigmoid");
        rs = rt::moe_shexp_gate(cache, queues, cur, ffn_gate_inp_shexp, sigBuf, n_embd, tokens,
                                task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_inp_shexp");

    // ---- 加权合并（与 moe_experts 同）----
    {
        RT_PROFILE_SCOPE("moe.merge");
        rs = rt::moe_merge(cache, queues, downE, wBuf, sVal, sigBuf, ffn_out, n_embd, n_used,
                           tokens, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_out");
    rs = shexpBatch.commit();
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "shexp_batch_commit");

    releaseTemps();
    if (stats != nullptr) {
        stats->ok = true;
        stats->unique_experts = static_cast<std::uint32_t>(uniq.size());
        stats->waves = waves;
        stats->evictions = evictions;
        stats->content_hits = hits;
        stats->read_bytes = storage ? storage->reader().totalBytesRead() - bytesBefore : 0;
        stats->inflight_bytes = storage ? storage->layerWorkingSetBytes(
                                              layer, static_cast<std::uint32_t>(uniq.size()))
                                        : 0;
        stats->reads = storage ? storage->reader().totalReads() - readsBefore : 0;
        stats->retries = storage ? storage->reader().totalRetries() - retriesBefore : 0;
        stats->content_misses = misses;
        stats->prefetch_active = asyncActive;
        stats->prefetch_double_buffer = asyncDoubleBuf;
        stats->wave_capacity = asyncActive ? asyncWaveCap : static_cast<std::uint32_t>(nSlots);
        stats->prefetch_submitted = asyncSubmitted;
        stats->prefetch_claimed = asyncClaimed;
        stats->prefetch_settled = asyncSettled;
        stats->prefetch_cancelled = asyncCancelled;
        stats->prefetch_fallback_sync = asyncFbSync;
        stats->prefetch_queue_full = asyncQueueFull;
        stats->prefetch_enqueue_timeouts = asyncEnqTimeouts;
        stats->prefetch_late_writes = asyncLateW;
        stats->prefetch_reclaimed = asyncReclaimed;
        stats->prefetch_isolated = asyncIsolates;
        stats->prefetch_reader_exits = asyncReaderExits;
        stats->fallback_reason = asyncReason;
    }
    if (rt::qprof::enabled()) {
        rt::qprof::LayerNote ln;
        ln.layer = layer;
        ln.path = "SlotDispatch";
        ln.tokens = tokens;
        ln.routed = totalSlots;
        ln.distinct = static_cast<std::uint64_t>(uniq.size());
        ln.hits = hits;
        ln.misses = misses;
        ln.evictions = evictions;
        ln.reads = storage ? storage->reader().totalReads() - readsBefore : 0;
        ln.retries = storage ? storage->reader().totalRetries() - retriesBefore : 0;
        ln.read_bytes = storage ? storage->reader().totalBytesRead() - bytesBefore : 0;
        ln.waves = waves;
        ln.slot_n = static_cast<std::uint64_t>(nSlots);
        ln.wave_c = asyncActive ? asyncWaveCap : static_cast<std::uint64_t>(nSlots);
        ln.prefetch_active = asyncActive;
        ln.prefetch_double = asyncDoubleBuf;
        ln.prefetch_submitted = asyncSubmitted;
        ln.prefetch_settled = asyncSettled;
        ln.prefetch_fallback_sync = asyncFbSync;
        ln.prefetch_queue_full = asyncQueueFull;
        ln.prefetch_enq_timeouts = asyncEnqTimeouts;
        ln.prefetch_cancelled = asyncCancelled;
        ln.prefetch_orphaned = asyncOrphaned;
        ln.prefetch_late_writes = asyncLateW;
        ln.prefetch_reclaimed = asyncReclaimed;
        ln.prefetch_isolated = asyncIsolates;
        ln.fallback_reason = asyncReason.c_str();
        const rt::VEBufferStats ps = slot_pool.stats();
        ln.slot_live = ps.liveCount;
        ln.slot_inflight = ps.inFlightCount;
        ln.slot_pins = ps.pinsTotal;
        if (ps.liveCount > 0 && ps.liveBytes > 0) {
            const std::uint64_t perSlot = ps.liveBytes / ps.liveCount;
            ln.slot_peak = perSlot > 0 ? ps.peakBytes / perSlot : 0;
        }
        rt::qprof::noteLayer(ln);
    }
    return okStatus(task);
}

// ---- 批4：VD01 同步按需读真执行（architecture.md §9.1）----
//
// 无槽位、无缓存：本层路由专家原序去重 → 逐专家逐段从分片文件真实读入临时缓冲并
// 校验（OverMemStorage：绕页缓存 + 边界检查 + SHA-256 + 读错七类 + 可重试一次 +
// R_inflight 记账）→ 提交本层专家批次（mul_mat_id_q4_k_per_expert：与 moe_experts /
// 槽位分派同一内核、同一参数、同一路由顺序）→ 等完成（内核命令提交即 wait）→
// 交还临时缓冲（releaseTemps）。合法工作集不设 ≤top-k 上限（层并集可到 n_expert）。
// 数值与全内存路径逐位一致（同内核、同参数、同序、只读专家字节）。
MoeStatus moe_experts_sync_read_dispatch(
    rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool, int layer,
    OverMemStorage& storage, rt::BufferId cur, rt::BufferId ffn_gate_inp_shexp,
    rt::BufferId ffn_gate_shexp, rt::BufferId ffn_up_shexp, rt::BufferId ffn_down_shexp,
    const std::uint32_t* expert_ids, const float* weights, rt::BufferId ffn_out,
    std::uint32_t n_embd, std::uint32_t ff, std::uint32_t tokens, std::uint32_t n_expert,
    std::uint32_t n_used, std::string_view task, MoeExpertPathStats* stats) {
    if (stats != nullptr) *stats = MoeExpertPathStats{};
    // ---- 参数校验（与 moe_experts 同序同式；不碰 GPU / 不借缓冲）----
    if (n_embd == 0 || n_embd > 8192) {
        return invalidArg("n_embd", "n_embd 必须在 1..8192 内（实际 " +
                                       std::to_string(n_embd) + "）", task);
    }
    if (ff == 0 || ff > 8192) {
        return invalidArg("ff", "ff 必须在 1..8192 内（实际 " + std::to_string(ff) + "）", task);
    }
    if (tokens == 0 || tokens > 2097152u) {
        return invalidArg("tokens", "tokens 必须在 1..2097152 内（实际 " +
                                        std::to_string(tokens) + "）", task);
    }
    if (n_expert == 0 || n_expert > 1048576u) {
        return invalidArg("n_expert", "n_expert 必须在 1..1048576 内（实际 " +
                                          std::to_string(n_expert) + "）", task);
    }
    if (n_used == 0 || n_used > 1024u) {
        return invalidArg("n_used", "n_used 必须在 1..1024 内（实际 " + std::to_string(n_used) +
                                        "）", task);
    }
    const std::uint64_t T = tokens;
    const std::uint64_t used = n_used;
    if (T * n_embd > 0xFFFFFFFFull || T * ff > 0xFFFFFFFFull ||
        T * used * ff > 0xFFFFFFFFull || T * used * n_embd > 0xFFFFFFFFull) {
        return invalidArg("tokens", "tokens·n_embd / tokens·ff / tokens·n_used·out 超过 2^32−1",
                          task);
    }
    if (cur == 0) return invalidArg("cur", "cur 缓冲 id 为 0", task);
    if (ffn_gate_inp_shexp == 0) {
        return invalidArg("ffn_gate_inp_shexp", "ffn_gate_inp_shexp 缓冲 id 为 0", task);
    }
    if (ffn_gate_shexp == 0) return invalidArg("ffn_gate_shexp", "ffn_gate_shexp 缓冲 id 为 0", task);
    if (ffn_up_shexp == 0) return invalidArg("ffn_up_shexp", "ffn_up_shexp 缓冲 id 为 0", task);
    if (ffn_down_shexp == 0) {
        return invalidArg("ffn_down_shexp", "ffn_down_shexp 缓冲 id 为 0", task);
    }
    if (ffn_out == 0) return invalidArg("ffn_out", "ffn_out 缓冲 id 为 0", task);
    if (expert_ids == nullptr) return invalidArg("expert_ids", "expert_ids 指针为空", task);
    if (weights == nullptr) return invalidArg("weights", "weights 指针为空", task);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t id = expert_ids[static_cast<std::size_t>(t) * n_used + k];
            if (id >= n_expert) {
                return invalidArg("expert_ids", "expert_ids[" + std::to_string(t) + "][" +
                                                  std::to_string(k) + "] = " + std::to_string(id) +
                                                  " 越界：专家号必须在 [0, " +
                                                  std::to_string(n_expert) + ") 内", task);
            }
        }
    }
    if (layer < 0 || !storage.hasLayerGeom(layer)) {
        return invalidArg("layer", "同步按需读缺本层段几何: layer " + std::to_string(layer), task);
    }
    if (!storage.checksumsReady()) {
        // §5.2：校验值读入后必核——无校验表不得放行只读专家（导入期未建表 = 拒绝）。
        return invalidArg("storage", "同步按需读缺段校验表（读入后必核，导入期须建表）", task);
    }

    // ---- 临时缓冲（10 块全局临时 + 每个唯一专家 3 段临时缓冲；失败逆序归还）----
    std::vector<rt::BufferId> temps;
    const std::string_view poolTask = task;
    auto allocTemp = [&](std::uint64_t bytes, const char* what, rt::BufferId& outId) -> rt::Status {
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        rt::Status st = pool.allocate(desc, outId, ptr, outBytes, poolTask);
        if (st.code == rt::Status::Code::Ok) {
            temps.push_back(outId);
        } else {
            st.message = std::string("moe_experts_sync_read_dispatch: 临时缓冲 ") + what +
                         " 分配失败：" + st.message;
        }
        return st;
    };
    std::uint64_t heldInflight = 0;  // R_inflight 预留（层工作集字节）
    auto releaseTemps = [&]() {
        if (heldInflight != 0) {
            storage.reader().releaseInflightBytes(heldInflight);
            heldInflight = 0;
        }
        for (auto it = temps.rbegin(); it != temps.rend(); ++it) pool.release(*it, poolTask);
        temps.clear();
    };

    const std::uint64_t ffnSlots = T * used * ff;
    const std::uint64_t downSlots = T * used * n_embd;
    const std::uint64_t shexpSlots = T * ff;
    const std::uint64_t outElems = T * n_embd;
    rt::BufferId gateE = 0, upE = 0, hE = 0, downE = 0;
    rt::BufferId sGate = 0, sUp = 0, sH = 0, sVal = 0;
    rt::BufferId sigBuf = 0, wBuf = 0;
    rt::Status rs = allocTemp(ffnSlots * sizeof(float), "gateE", gateE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(ffnSlots * sizeof(float), "upE", upE);
    if (rs.code == rt::Status::Code::Ok) rs = allocTemp(ffnSlots * sizeof(float), "hE", hE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(downSlots * sizeof(float), "downE", downE);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sGate", sGate);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sUp", sUp);
    if (rs.code == rt::Status::Code::Ok) rs = allocTemp(shexpSlots * sizeof(float), "sH", sH);
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(outElems * sizeof(float), "sVal", sVal);
    if (rs.code == rt::Status::Code::Ok) rs = allocTemp(T * sizeof(float), "sig", sigBuf);
    void* wPtr = nullptr;
    if (rs.code == rt::Status::Code::Ok) {
        rt::BufferDesc desc;
        desc.bytes = T * used * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::Bytes outBytes = 0;
        rs = pool.allocate(desc, wBuf, wPtr, outBytes, poolTask);
        if (rs.code == rt::Status::Code::Ok) {
            temps.push_back(wBuf);
            std::memcpy(wPtr, weights, static_cast<std::size_t>(T * used) * sizeof(float));
        } else {
            rs.message = "moe_experts_sync_read_dispatch: 临时缓冲 wBuf 分配失败：" + rs.message;
        }
    }
    if (rs.code != rt::Status::Code::Ok) {
        releaseTemps();
        return runtimeError(rs, "temps", task);
    }
    auto fail = [&](const rt::Status& err, const char* object) -> MoeStatus {
        releaseTemps();
        return runtimeError(err, object, task);
    };

    const std::size_t totalSlots = static_cast<std::size_t>(T * used);
    const std::vector<std::uint32_t> uniq =
        dedupRouteExperts(expert_ids, totalSlots, n_expert);
    const std::uint64_t readsBefore = storage.reader().totalReads();
    const std::uint64_t retriesBefore = storage.reader().totalRetries();
    const std::uint64_t bytesBefore = storage.reader().totalBytesRead();

    // ---- 1. 读出本层工作集：唯一专家 × 三段 → 临时缓冲 + 校验（缺的专家执行线程自己读）----
    // 先为整层工作集借齐临时段缓冲（对齐后字节 = b_l 口径）；R_inflight 预留整块
    // 工作集（unique × b_l，与批2 逐槽位预留同口径），读数写入各缓冲并逐段校验。
    std::vector<rt::BufferId> gateBufs(uniq.size(), 0), upBufs(uniq.size(), 0),
        downBufs(uniq.size(), 0);
    std::uint64_t tempBytes = 0;
    for (std::size_t i = 0; i < uniq.size(); ++i) {
        rt::BufferId ids[3] = {0, 0, 0};
        for (int seg = 0; seg < 3; ++seg) {
            const OverMemExpertGeom* g = storage.layerGeom(layer, seg);
            if (g == nullptr || g->seg_bytes == 0 || g->seg_alloc_bytes == 0) {
                releaseTemps();
                return invalidArg("storage", "段几何非法（seg_bytes/seg_alloc_bytes 为 0）", task);
            }
            const char* what = seg == 0 ? "expert.gate" : (seg == 1 ? "expert.up" : "expert.down");
            rs = allocTemp(g->seg_alloc_bytes, what, ids[seg]);
            if (rs.code != rt::Status::Code::Ok) return fail(rs, "expert_temps");
            tempBytes += g->seg_alloc_bytes;
        }
        gateBufs[i] = ids[0];
        upBufs[i] = ids[1];
        downBufs[i] = ids[2];
    }
    if (tempBytes != 0) {
        storage.reader().holdInflightBytes(tempBytes);  // R_inflight = 层工作集
        heldInflight = tempBytes;
    }
    for (std::size_t i = 0; i < uniq.size(); ++i) {
        const std::uint32_t e = uniq[i];
        const rt::BufferId ids[3] = {gateBufs[i], upBufs[i], downBufs[i]};
        std::uint8_t* dst[3] = {nullptr, nullptr, nullptr};
        std::uint64_t cap[3] = {0, 0, 0};
        for (int seg = 0; seg < 3; ++seg) {
            dst[seg] = static_cast<std::uint8_t*>(pool.bufferCpuPtr(ids[seg]));
            cap[seg] = pool.bufferBytes(ids[seg]);
        }
        StorageReadResult rr;
        int failSeg = -1;
        // 在途账已由 holdInflightBytes 预留整层工作集 → 逐段读不再重复计账。
        if (!storage.readExpertSegments(layer, e, dst, cap, &rr, &failSeg, nullptr,
                                        /*count_inflight=*/false)) {
            releaseTemps();
            if (stats != nullptr) stats->ok = false;
            return storageFailureStatus(rr, task);
        }
    }

    // w_bufs 按路由 slot 原序取对应专家的临时段缓冲（唯一表线性查；unique 小，
    // 不按 n_expert 分配 O(n_expert) 的映射表）。
    std::vector<rt::BufferId> wbGate(totalSlots, 0), wbUp(totalSlots, 0), wbDown(totalSlots, 0);
    std::vector<std::uint64_t> woffs(totalSlots, 0);
    for (std::size_t s = 0; s < totalSlots; ++s) {
        const std::uint32_t e = expert_ids[s];
        std::size_t idx = 0;
        while (idx < uniq.size() && uniq[idx] != e) ++idx;
        wbGate[s] = gateBufs[idx];
        wbUp[s] = upBufs[idx];
        wbDown[s] = downBufs[idx];
    }

    // ---- 2. 提交本层专家批次（同内核、同参数、同路由顺序）----
    // 延迟批次（仅超内存路径 allowed）：gate → up → swiglu → down → 共享专家 4 内核 →
    // sigmoid → merge 全程 GPU 链、批内按序执行且无 CPU 读，合并进一个 submitBatch，
    // 末尾一次 wait（同核同序，逐位一致）。
    rt::deferred::BatchScope syncBatch(cache, queues, pool, task);
    {
        RT_PROFILE_SCOPE("moe.sync.gate");
        rs = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, wbGate, woffs, expert_ids, cur,
                                             gateE, n_embd, ff, n_expert, n_used, tokens, 1u, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_exps");
    {
        RT_PROFILE_SCOPE("moe.sync.up");
        rs = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, wbUp, woffs, expert_ids, cur,
                                             upE, n_embd, ff, n_expert, n_used, tokens, 1u, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_up_exps");
    {
        RT_PROFILE_SCOPE("moe.swiglu");
        rs = rt::moe_swiglu(cache, queues, gateE, upE, hE, static_cast<std::uint32_t>(ffnSlots),
                             task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "swiglu");
    {
        RT_PROFILE_SCOPE("moe.sync.down");
        rs = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, wbDown, woffs, expert_ids, hE,
                                             downE, ff, n_embd, n_expert, n_used, tokens, n_used,
                                             task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_down_exps");

    // ---- 3. 共享专家（与 moe_experts 逐句同口径）----
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_gate");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_gate_shexp, cur, sGate, n_embd, ff, tokens,
                               nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_up");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, tokens,
                                         nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_up_shexp, cur, sUp, n_embd, ff, tokens, nullptr,
                               task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_up_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.swiglu");
        rs = rt::moe_swiglu(cache, queues, sGate, sUp, sH, static_cast<std::uint32_t>(shexpSlots),
                             task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "shexp_swiglu");
    {
        RT_PROFILE_SCOPE("moe.shexp.gemm_down");
        if (rt::h04SimdgroupEnabled()) {
            rs = rt::gemm_q8_0_simdgroup(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd,
                                         tokens, nullptr, task);
        } else if (tokens == 1u) {
            rs = rt::gemv_q8_0(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd, nullptr, task);
        } else {
            rs = rt::gemm_q8_0(cache, queues, ffn_down_shexp, sH, sVal, ff, n_embd, tokens,
                               nullptr, task);
        }
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_down_shexp");
    {
        RT_PROFILE_SCOPE("moe.shexp.sigmoid");
        rs = rt::moe_shexp_gate(cache, queues, cur, ffn_gate_inp_shexp, sigBuf, n_embd, tokens,
                                task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_inp_shexp");
    {
        RT_PROFILE_SCOPE("moe.merge");
        rs = rt::moe_merge(cache, queues, downE, wBuf, sVal, sigBuf, ffn_out, n_embd, n_used,
                           tokens, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_out");
    rs = syncBatch.commit();
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "sync_batch_commit");

    // ---- 4. 等完成（各内核 submit+wait 已返回）→ 交还临时缓冲 ----
    releaseTemps();
    if (stats != nullptr) {
        stats->ok = true;
        stats->unique_experts = static_cast<std::uint32_t>(uniq.size());
        stats->waves = 0;
        stats->evictions = 0;
        stats->content_hits = 0;
        stats->read_bytes = storage.reader().totalBytesRead() - bytesBefore;
        stats->inflight_bytes = storage.layerWorkingSetBytes(
            layer, static_cast<std::uint32_t>(uniq.size()));
        stats->temp_bytes = tempBytes;
        stats->reads = storage.reader().totalReads() - readsBefore;
        stats->retries = storage.reader().totalRetries() - retriesBefore;
    }
    if (rt::qprof::enabled()) {
        rt::qprof::LayerNote ln;
        ln.layer = layer;
        ln.path = "SyncRead";
        ln.tokens = tokens;
        ln.routed = totalSlots;
        ln.distinct = uniq.size();
        ln.reads = storage.reader().totalReads() - readsBefore;
        ln.retries = storage.reader().totalRetries() - retriesBefore;
        ln.read_bytes = storage.reader().totalBytesRead() - bytesBefore;
        ln.wave_c = 0;
        ln.slot_n = 0;
        rt::qprof::noteLayer(ln);
    }
    return okStatus(task);
}

}  // namespace engine
