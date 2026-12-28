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
#include "mul_mat_id_q4_k_simdgroup.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "profile.hpp"
#include "vd01_switch.hpp"
#include "vd02_switch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
MoeStatus moe_experts_slot_dispatch(
    rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool, int layer,
    rt::VESlotPool& slot_pool, const MoeExpertSlotGeom& geom, rt::BufferId cur,
    rt::BufferId ffn_gate_inp_shexp, rt::BufferId ffn_gate_shexp, rt::BufferId ffn_up_shexp,
    rt::BufferId ffn_down_shexp, const std::uint32_t* expert_ids, const float* weights,
    rt::BufferId ffn_out, std::uint32_t n_embd, std::uint32_t ff, std::uint32_t tokens,
    std::uint32_t n_expert, std::uint32_t n_used, std::string_view task) {
    (void)geom;  // 段几何由调用方（runFfnBlock）解析进 (w_bufs, w_offs)；本函数只用段缓冲 id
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
    // 槽位池 / 段几何：本层池必须存在且有槽位；段几何缓冲序列按专家号索引，大小须 =
    // n_expert（不全 = 接入方违约，确定性拒绝，不静默回退整张量路径）。
    if (layer < 0 || layer >= slot_pool.layerCount()) {
        return invalidArg("layer", "槽位池层号越界: " + std::to_string(layer), task);
    }
    if (slot_pool.slotCount() == 0) {
        return invalidArg("slot_pool", "槽位池无槽位（未构造或空层）", task);
    }
    const std::size_t need = static_cast<std::size_t>(n_expert);
    if (geom.gate_w_bufs.size() != need || geom.up_w_bufs.size() != need ||
        geom.down_w_bufs.size() != need) {
        return invalidArg("slot_geom", "段几何缓冲序列大小 != n_expert", task);
    }
    for (std::size_t e = 0; e < need; ++e) {
        if (geom.gate_w_bufs[e] == 0 || geom.up_w_bufs[e] == 0 || geom.down_w_bufs[e] == 0) {
            return invalidArg("slot_geom", "专家 " + std::to_string(e) + " 段缓冲 id 为 0", task);
        }
    }

    // ---- 路由（与 moe_experts 同入口；G09 已算好 expert_ids/weights 时本函数直接
    //      接收，不再路由——见下「已路由」分支：调用方传入的 expert_ids/weights 即
    //      moe_route 的输出，本函数不再重复路由）。本函数签名的 expert_ids/weights
    //      就是路由结果，故跳过 moe_route，直接进专家分派。----

    // ---- 临时缓冲（与 moe_experts 同 10 块 + wBuf；逐位同口径）----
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

    const std::uint64_t T = tokens;
    const std::uint64_t used = n_used;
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
    if (rs.code == rt::Status::Code::Ok)
        rs = allocTemp(shexpSlots * sizeof(float), "sH", sH);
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

    // ---- 借还计数（可核）：本批 batch_id，按 (层,专家) assign → pin；mul_mat_id 后
    //      release。命中复用 / 未命中驱逐的计数由池 stats 核（reuse_hits/evict_count）。----
    const std::uint64_t batch_id = 0xB01'0000ull + static_cast<std::uint64_t>(layer) * 0x100ull +
                                   static_cast<std::uint64_t>(tokens);
    // 逐专家借还：先对本层全部路由专家（去重）assign，再逐段 gemv，最后 release。去重
    // 避免同专家多次 pin（assign 幂等：同 batch 已 pin → 不重复计数，但 release 也只一次）。
    std::vector<std::uint32_t> uniq;
    {
        std::vector<std::uint32_t> seen(static_cast<std::size_t>(n_expert), 0);
        for (std::size_t i = 0; i < static_cast<std::size_t>(tokens) * n_used; ++i) {
            const std::uint32_t e = expert_ids[i];
            if (!seen[e]) { seen[e] = 1; uniq.push_back(e); }
        }
    }
    // assign 全部唯一专家（pin+1，记入 batch）。容量契约：路由专家的 gate/up 段须
    // 同时驻留（gate/up mul_mat 读全部专家切片），故槽数 < 唯一专家数时 assign 必
    // 返回 NotEvictable（在途保护：同批 pin 的槽不可驱逐）——确定性拒绝，不静默。
    std::vector<std::pair<std::uint32_t, int>> assigned;  // (expert, slot_index)
    for (const std::uint32_t e : uniq) {
        const auto ar = slot_pool.assign(layer, static_cast<int>(e), batch_id);
        if (ar.result.code != rt::VESlotResult::Code::Ok) {
            // 借不到槽位（在途保护：全部 pin/在途/读取中）→ 确定性拒绝，已借的还回。
            for (auto& pr : assigned)
                slot_pool.releaseOccupancy(layer, pr.second, batch_id);
            releaseTemps();
            rt::Status es;
            es.code = rt::Status::Code::InvalidArgument;
            es.stage = "queue";
            es.message = "moe_experts_slot_dispatch: 专家 " + std::to_string(e) +
                         " 槽位分配失败（" + std::string(ar.result.message) +
                         "；容量契约：槽数须 ≥ 本批唯一路由专家数）";
            return runtimeError(es, "slot_assign", task);
        }
        assigned.emplace_back(e, ar.slot->slot_index);
    }
    // 段缓冲由 geom 给出（load 期已 bindSegment + 校验，逐位一致），assign/release
    // 只在池上记账（借还计数可核）。
    (void)geom;

    // ---- 1. 被选专家 gate/up（按段 gemv：x_used=1）----
    // gate/up：in_dim=n_embd, out_dim=ff；段缓冲 = geom 给出（专家 e 的 gate/up 段）。
    {
        RT_PROFILE_SCOPE("moe.slot.gate");
        // 用 lambda 包一层以按段跑（in_dim=n_embd, out_dim=ff）。
        const std::size_t totalSlots = static_cast<std::size_t>(tokens) * n_used;
        std::vector<rt::BufferId> swb(totalSlots);
        std::vector<std::uint64_t> swo(totalSlots);
        for (std::size_t s = 0; s < totalSlots; ++s) {
            const std::uint32_t e = expert_ids[s];
            swb[s] = geom.gate_w_bufs[e];
            swo[s] = geom.gate_w_offs[e];
        }
        rs = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, swb, swo,
                                             const_cast<std::uint32_t*>(expert_ids), cur, gateE,
                                             n_embd, ff, n_expert, n_used, tokens, 1u, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_exps");
    {
        RT_PROFILE_SCOPE("moe.slot.up");
        const std::size_t totalSlots = static_cast<std::size_t>(tokens) * n_used;
        std::vector<rt::BufferId> swb(totalSlots);
        std::vector<std::uint64_t> swo(totalSlots);
        for (std::size_t s = 0; s < totalSlots; ++s) {
            const std::uint32_t e = expert_ids[s];
            swb[s] = geom.up_w_bufs[e];
            swo[s] = geom.up_w_offs[e];
        }
        rs = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, swb, swo,
                                             const_cast<std::uint32_t*>(expert_ids), cur, upE,
                                             n_embd, ff, n_expert, n_used, tokens, 1u, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_up_exps");

    // ---- 2. swiglu（无 clamp；与 moe_experts 同）----
    {
        RT_PROFILE_SCOPE("moe.swiglu");
        rs = rt::moe_swiglu(cache, queues, gateE, upE, hE, static_cast<std::uint32_t>(ffnSlots),
                             task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "swiglu");

    // ---- 3. 被选专家 down（x_used=n_used：每 slot 一行 swiglu 输出）----
    {
        RT_PROFILE_SCOPE("moe.slot.down");
        const std::size_t totalSlots = static_cast<std::size_t>(tokens) * n_used;
        std::vector<rt::BufferId> swb(totalSlots);
        std::vector<std::uint64_t> swo(totalSlots);
        for (std::size_t s = 0; s < totalSlots; ++s) {
            const std::uint32_t e = expert_ids[s];
            swb[s] = geom.down_w_bufs[e];
            swo[s] = geom.down_w_offs[e];
        }
        rs = rt::mul_mat_id_q4_k_per_expert(cache, queues, pool, swb, swo,
                                             const_cast<std::uint32_t*>(expert_ids), hE, downE,
                                             ff, n_embd, n_expert, n_used, tokens, n_used, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_down_exps");

    // ---- 4. 共享专家（原整张量路径，逐位同 moe_experts）----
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

    // ---- 5. 共享门：sigmoid(ffn_gate_inp_shexp · cur)（无 clamp）----
    {
        RT_PROFILE_SCOPE("moe.shexp.sigmoid");
        rs = rt::moe_shexp_gate(cache, queues, cur, ffn_gate_inp_shexp, sigBuf, n_embd, tokens,
                                task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_gate_inp_shexp");

    // ---- 6. 加权合并（与 moe_experts 同）----
    {
        RT_PROFILE_SCOPE("moe.merge");
        rs = rt::moe_merge(cache, queues, downE, wBuf, sVal, sigBuf, ffn_out, n_embd, n_used,
                           tokens, task);
    }
    if (rs.code != rt::Status::Code::Ok) return fail(rs, "ffn_out");

    // ---- 还槽（pin-1；与 assign 对称，幂等）----
    for (auto& pr : assigned) slot_pool.releaseOccupancy(layer, pr.second, batch_id);

    releaseTemps();
    return okStatus(task);
}

}  // namespace engine
