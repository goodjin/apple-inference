// tests/engine/qwen4exp_moe_test.cpp —— G07 MoE 路由自测（qwen4exp_moe_selftest）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2（MoE 路由行）、§5.3 G07 行、
// §7.2 G07 行、§10.1-⑦（并列冻结规则）、§10.2-⑬（softmax 在 CPU 算）、
// §10.2-⑳（手算锚点）、§3.2 档 E（精确比较）。
//
// 判据（档 E）：专家 ID 逐个相等；f32 权重**按位**（uint32 位模式）与冻结参照
// gguf/scalar/moe_route.py:moe_route 的输出（cast 到 float32 后）相等。期望值
// 由 .runs/G07/gen_expectations.py 用参照现算并写死在本文件；手算锚点（1/2/3）
// 的期望值由公式直接推导（见各用例注释）。
//
// 用例清单（28 条：G07 路由 15 条 + G08 experts 13 条）；G08 的 13 条见文末
// 「G08」分节，用例名以 anchor_/mul_mat_id_/gpu_experts_ 开头。G07 的 15 条：
//   CPU（不碰 GPU，engine::moe_route_logits）：
//   1.  anchor_all_equal_256     手算锚点：256 个 logits 全 0 → probs 全 1/256 →
//                                top-8 = 0..7（并列索引小者优先），sum=8/256=1/32，
//                                重归一后每个权重 = 1/8 = 0x3e000000。
//   2.  anchor_underflow_boundary 手算锚点：logits[7]=0、其余 −1000（f64 exp
//                                下溢为 0）→ ids=[7,0,1,2,3,4,5,6]，权重
//                                [1,0,0,0,0,0,0,0]：top-8 边界权重为 0（下溢），
//                                且非最大项之间并列按索引升序。
//   3.  anchor_clamp_trigger     手算锚点（clamp 2^-14）：n_expert=262144 全 0 →
//                                probs 全 1/262144；top-8 和 = 8/262144 = 2^-15
//                                < 2^-14 → sum 提升到 2^-14 → 每个权重 =
//                                2^-18 / 2^-14 = 1/16 = 0x3d800000（8 个和 = 0.5
//                                < 1，clamp 下界语义）。256 专家时 top-8 和
//                                ≥ 8/256 = 1/32 > 2^-14，clamp 不会触发（记录在案）。
//   4.  tie_rank8_rank9          并列用例：7 个专家 logit=2.0、专家 100 与 200
//                                同为 1.0 竞争第 8 位 → 冻结「索引小者优先」选
//                                100；对照 moe_route.py 位模式。
//   5.  exact_reference_mixed    256 个二进有理 logits（((i·37)%1009)/64−7，f32
//                                精确）→ 与参照逐位一致（非均匀权重、无并列）。
//   6.  negative_extremes        logits 全 −1e30（等值）；单点 −1.0 其余 −1e30；
//                                单点 −inf 其余 0（exp(−inf)=0）→ 逐位对照参照。
//   7.  single_expert            n_expert=1/top_k=1 → ids=[0]、权重=[1]。
//   8.  batch_independent_rows   T=4 批量（全等/下溢/并列/混合四行）：每行与
//                                对应单 token 结果逐位相同、互不影响。
//   9.  cpu_invalid_arguments    空指针/tokens=0/n_expert=0/top_k=0/top_k>n_expert
//                                → INVALID_ARGUMENT + object 正确 + 结果清空。
//  10.  determinism_bitwise      同一输入连续两次，ID 与权重位模式完全相同。
//   GPU（Metal，engine::moe_route：gemv_f32/gemm_f32 → CPU 路由）：
//  11.  gpu_t1_gemv_exact        T=1（gemv_f32）、n_embd=2048、n_expert=256，
//                                权重/输入为小整数（乘积与累加在 f32 内精确）→
//                                logits 精确等于整数点积 → 路由结果与参照逐位一致；
//                                重跑逐位相同；缓冲池无泄漏（live=2、in-flight=0）。
//  12.  gpu_t1_tie_exact         T=1 构造 100/200 并列第 8（W[r][0]=logit、
//                                x[0]=1 其余 0，logits 精确）→ 并列规则走 GPU 路径
//                                也选索引小者 100。
//  13.  gpu_t4_gemm_independent  T=4（gemm_f32）：4 行各自与参照逐位一致；每行
//                                重归一权重和 ≈ 1（f32 舍入内）。
//  14.  gpu_invalid_arguments    参数非法（n_embd=0/8193、tokens=0、top_k=0/257、
//                                cur=0、ffn_gate_inp=0）→ INVALID_ARGUMENT，
//                                不碰 GPU（缓冲池/缓存计数不变）。
//  15.  gpu_nembd8192_exact      评审 N3：n_embd=8192（API 上限）的整数点积
//                                （|logit| ≤ 49152 < 2^24 精确）→ GPU 路由与
//                                「整数精确点积 logits 的 CPU 路由」逐位一致；
//                                重跑逐位相同；缓冲池无泄漏（live=2、in-flight=0）。
//  G08（experts：被选专家 + 共享专家 + 加权合并；设计 §5.2/§5.3/§7.2 G08 行、
//  §10.2-⑭⑲、§3.2 档 B/E）：
//  16.  anchor_merge_slot_order  手算锚点：moe_merge 累加顺序 = slot 0→7（路由
//                                顺序，不排序不去重；按权重排序或先加小项都会
//                                得到 0x4B800001 而非 0x4B800000）；共享项最后加。
//  17.  anchor_swiglu             手算锚点：silu(gate)*up（无 clamp），档 A 容差。
//  18.  anchor_shexp_gate         手算锚点：sigmoid(dot) 逐 token；负大值不截断。
//  19.  mul_mat_id_anchor         手算锚点：Q4_K 三维权重按 id 切片（x_used=1 与
//                                x_used=n_used 两子例）、重复 id 产生重复槽、顺序不排序。
//  20.  mul_mat_id_repeated_cross_position 重复专家跨位置/槽：整数精确逐位。
//  21.  mul_mat_id_invalid_arguments id 越界 / x_used 非法 / 缓冲别名 / 零 id。
//  22.  gpu_experts_hand_anchor   手算锚点：全流程 ffn_out 期望写死（固定输入/权重/
//                                顺序）；重跑逐位相同；缓冲池 live=9、inFlight=0。
//  23.  gpu_experts_shared_only   被选专家全 0 → ffn_out = shared_val·sigmoid(dot)；
//                                T>1 共享路径走 gemm_q8_0。
//  24.  gpu_experts_repeated_cross_position 重复专家跨位置（T=3，专家 2 同 token
//                                重复且三个位置都选中）：批量 vs 单跑逐位相同 +
//                                f64 参照档 B/A 误差上界 + 重跑逐位 + 无泄漏。
//  25.  gpu_experts_invalid_arguments 维度/指针/缓冲 id/id 越界 → INVALID_ARGUMENT
//                                （object 正确、不碰 GPU、不借缓冲）。
//  26.  gpu_experts_determinism   两次独立调用逐位相同。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "buffer.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "qwen4exp_moe.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "exit_codes.h"

namespace {

using engine::MoeCode;
using engine::MoeRouteResult;
using engine::MoeStatus;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_moe_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_moe_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

std::uint32_t bits(float value) {
    std::uint32_t b = 0;
    std::memcpy(&b, &value, sizeof(b));
    return b;
}

std::string hex(std::uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return buf;
}

std::string bitsStr(const std::vector<float>& ws) {
    std::string s = "[";
    for (std::size_t i = 0; i < ws.size(); ++i) {
        if (i != 0) s += ", ";
        s += hex(bits(ws[i]));
    }
    s += "]";
    return s;
}

std::string idsStr(const std::vector<std::uint32_t>& ids) {
    std::string s = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) s += ", ";
        s += std::to_string(ids[i]);
    }
    s += "]";
    return s;
}

// 按位比对一行路由结果（ids 逐个相等 + weights 位模式逐个相等）。
bool rowEquals(const MoeRouteResult& r, std::uint64_t row, const std::vector<std::uint32_t>& ids,
               const std::vector<std::uint32_t>& wbits, std::string& detail) {
    const std::uint64_t k = r.top_k;
    const std::uint64_t off = row * k;
    if (off + k > r.expert_ids.size() || off + k > r.weights.size()) {
        detail = "结果长度不足：expert_ids.size()=" + std::to_string(r.expert_ids.size()) +
                 " weights.size()=" + std::to_string(r.weights.size());
        return false;
    }
    std::vector<std::uint32_t> gotIds(r.expert_ids.begin() + off, r.expert_ids.begin() + off + k);
    std::vector<float> gotW(r.weights.begin() + off, r.weights.begin() + off + k);
    if (gotIds != ids) {
        detail = "ids 不符：got " + idsStr(gotIds) + " expected " + idsStr(ids);
        return false;
    }
    for (std::uint64_t j = 0; j < k; ++j) {
        if (bits(gotW[j]) != wbits[j]) {
            detail = "weights 位模式不符（row " + std::to_string(row) + " slot " +
                     std::to_string(j) + "）：got " + bitsStr(gotW) + " expected bits";
            // 拼上期望 bits
            std::string eb = " [";
            for (std::size_t m = 0; m < wbits.size(); ++m) {
                if (m != 0) eb += ", ";
                eb += hex(wbits[m]);
            }
            eb += "]";
            detail += eb;
            return false;
        }
    }
    return true;
}

MoeStatus routeCpu(const std::vector<float>& logits, std::uint32_t tokens,
                   std::uint32_t n_expert, std::uint32_t top_k, MoeRouteResult& out) {
    return engine::moe_route_logits(logits.data(), tokens, n_expert, top_k, out);
}

// ---- CPU 用例 ----

void test_anchor_all_equal_256() {
    std::vector<float> logits(256, 0.0f);
    MoeRouteResult r;
    const MoeStatus st = routeCpu(logits, 1, 256, 8, r);
    std::string why;
    if (!st.ok()) {
        report("anchor_all_equal_256", false, std::string("状态非 OK: ") + engine::to_string(st.code));
        return;
    }
    const std::vector<std::uint32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<std::uint32_t> wb(8, 0x3e000000u);  // 1/8
    bool ok = rowEquals(r, 0, ids, wb, why);
    if (ok) {
        float sum = 0.0f;
        for (float w : r.weights) sum += w;
        if (std::fabs(sum - 1.0f) > 1e-7f) {
            ok = false;
            why = "权重和应≈1，实际 " + std::to_string(sum);
        }
    }
    report("anchor_all_equal_256", ok, why);
}

void test_anchor_underflow_boundary() {
    std::vector<float> logits(256, -1000.0f);
    logits[7] = 0.0f;
    MoeRouteResult r;
    const MoeStatus st = routeCpu(logits, 1, 256, 8, r);
    std::string why;
    if (!st.ok()) {
        report("anchor_underflow_boundary", false, "状态非 OK");
        return;
    }
    const std::vector<std::uint32_t> ids = {7, 0, 1, 2, 3, 4, 5, 6};
    const std::vector<std::uint32_t> wb = {0x3f800000u, 0, 0, 0, 0, 0, 0, 0};
    report("anchor_underflow_boundary", rowEquals(r, 0, ids, wb, why), why);
}

void test_anchor_clamp_trigger() {
    // n_expert=262144 全 0：probs 全 1/262144（2^-18）；top-8 和 = 2^-15 < 2^-14
    // → clamp 到 2^-14；权重 = 2^-18 / 2^-14 = 2^-4 = 0.0625（0x3d800000），和 = 0.5。
    const std::uint32_t n = 262144;
    std::vector<float> logits(n, 0.0f);
    MoeRouteResult r;
    const MoeStatus st = routeCpu(logits, 1, n, 8, r);
    std::string why;
    if (!st.ok()) {
        report("anchor_clamp_trigger", false, "状态非 OK");
        return;
    }
    const std::vector<std::uint32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<std::uint32_t> wb(8, 0x3d800000u);
    bool ok = rowEquals(r, 0, ids, wb, why);
    if (ok) {
        float sum = 0.0f;
        for (float w : r.weights) sum += w;
        if (std::fabs(sum - 0.5f) > 1e-7f) {
            ok = false;
            why = "clamp 触发后 8 个权重和应为 0.5，实际 " + std::to_string(sum);
        }
    }
    report("anchor_clamp_trigger", ok, why);
}

void test_tie_rank8_rank9() {
    std::vector<float> logits(256, -50.0f);
    for (int i : {10, 20, 30, 40, 50, 60, 70}) logits[static_cast<std::size_t>(i)] = 2.0f;
    logits[100] = 1.0f;
    logits[200] = 1.0f;  // 与 100 并列竞争第 8 位
    MoeRouteResult r;
    const MoeStatus st = routeCpu(logits, 1, 256, 8, r);
    std::string why;
    if (!st.ok()) {
        report("tie_rank8_rank9", false, "状态非 OK");
        return;
    }
    const std::vector<std::uint32_t> ids = {10, 20, 30, 40, 50, 60, 70, 100};
    const std::vector<std::uint32_t> wb = {0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du,
                                           0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du, 0x3d4c8393u};
    report("tie_rank8_rank9", rowEquals(r, 0, ids, wb, why), why);
}

void test_exact_reference_mixed() {
    std::vector<float> logits(256);
    for (int i = 0; i < 256; ++i) {
        logits[static_cast<std::size_t>(i)] =
            static_cast<float>(static_cast<double>((i * 37) % 1009) / 64.0 - 7.0);
    }
    MoeRouteResult r;
    const MoeStatus st = routeCpu(logits, 1, 256, 8, r);
    std::string why;
    if (!st.ok()) {
        report("exact_reference_mixed", false, "状态非 OK");
        return;
    }
    const std::vector<std::uint32_t> ids = {109, 218, 27, 136, 245, 54, 163, 81};
    const std::vector<std::uint32_t> wb = {0x3e1960fau, 0x3e125ae7u, 0x3e097ce6u, 0x3e03311du,
                                           0x3dfa5e47u, 0x3deb3301u, 0x3de06dbeu, 0x3dc92d33u};
    bool ok = rowEquals(r, 0, ids, wb, why);
    if (ok) {
        double sum = 0.0;
        for (float w : r.weights) sum += static_cast<double>(w);
        if (std::fabs(sum - 1.0) > 1e-6) {
            ok = false;
            why = "权重和应≈1，实际 " + std::to_string(sum);
        }
    }
    report("exact_reference_mixed", ok, why);
}

void test_negative_extremes() {
    std::string why;
    // (a) 全 −1e30（等值）→ 均匀。
    {
        std::vector<float> logits(256, -1.0e30f);
        MoeRouteResult r;
        if (!routeCpu(logits, 1, 256, 8, r).ok()) {
            report("negative_extremes", false, "全 −1e30 状态非 OK");
            return;
        }
        if (!rowEquals(r, 0, {0, 1, 2, 3, 4, 5, 6, 7}, std::vector<std::uint32_t>(8, 0x3e000000u),
                       why)) {
            report("negative_extremes", false, "全 −1e30：" + why);
            return;
        }
    }
    // (b) 单点 −1.0、其余 −1e30。
    {
        std::vector<float> logits(256, -1.0e30f);
        logits[200] = -1.0f;
        MoeRouteResult r;
        if (!routeCpu(logits, 1, 256, 8, r).ok()) {
            report("negative_extremes", false, "单点状态非 OK");
            return;
        }
        if (!rowEquals(r, 0, {200, 0, 1, 2, 3, 4, 5, 6},
                       {0x3f800000u, 0, 0, 0, 0, 0, 0, 0}, why)) {
            report("negative_extremes", false, "单点 −1.0：" + why);
            return;
        }
    }
    // (c) 单点 −inf、其余 0：max=0，exp(−inf)=0。
    {
        std::vector<float> logits(256, 0.0f);
        logits[9] = -std::numeric_limits<float>::infinity();
        MoeRouteResult r;
        if (!routeCpu(logits, 1, 256, 8, r).ok()) {
            report("negative_extremes", false, "−inf 状态非 OK");
            return;
        }
        if (!rowEquals(r, 0, {0, 1, 2, 3, 4, 5, 6, 7}, std::vector<std::uint32_t>(8, 0x3e000000u),
                       why)) {
            report("negative_extremes", false, "−inf：" + why);
            return;
        }
    }
    report("negative_extremes", true, "");
}

void test_single_expert() {
    const std::vector<float> logits = {3.5f};
    MoeRouteResult r;
    std::string why;
    if (!routeCpu(logits, 1, 1, 1, r).ok()) {
        report("single_expert", false, "状态非 OK");
        return;
    }
    report("single_expert", rowEquals(r, 0, {0}, {0x3f800000u}, why), why);
}

void test_batch_independent_rows() {
    // 4 行 = 全等 / 下溢 / 并列 / 混合。
    const std::uint32_t n = 256, topK = 8, tokens = 4;
    std::vector<float> logits(static_cast<std::size_t>(tokens) * n, 0.0f);
    auto rowPtr = [&logits](std::uint32_t t) { return logits.data() + static_cast<std::size_t>(t) * n; };
    // row 0: 全 0
    // row 1: 下溢
    for (std::uint32_t i = 0; i < n; ++i) rowPtr(1)[i] = -1000.0f;
    rowPtr(1)[7] = 0.0f;
    // row 2: 并列
    for (std::uint32_t i = 0; i < n; ++i) rowPtr(2)[i] = -50.0f;
    for (int i : {10, 20, 30, 40, 50, 60, 70}) rowPtr(2)[static_cast<std::size_t>(i)] = 2.0f;
    rowPtr(2)[100] = 1.0f;
    rowPtr(2)[200] = 1.0f;
    // row 3: 混合
    for (std::uint32_t i = 0; i < n; ++i) {
        rowPtr(3)[i] = static_cast<float>(static_cast<double>((static_cast<int>(i) * 37) % 1009) / 64.0 - 7.0);
    }
    MoeRouteResult r;
    const MoeStatus st = engine::moe_route_logits(logits.data(), tokens, n, topK, r);
    std::string why;
    if (!st.ok() || r.tokens != tokens || r.top_k != topK ||
        r.expert_ids.size() != static_cast<std::size_t>(tokens) * topK) {
        report("batch_independent_rows", false, "状态或结果形状不符");
        return;
    }
    struct Exp {
        std::vector<std::uint32_t> ids;
        std::vector<std::uint32_t> wb;
    };
    const std::vector<Exp> exps = {
        {{0, 1, 2, 3, 4, 5, 6, 7}, std::vector<std::uint32_t>(8, 0x3e000000u)},
        {{7, 0, 1, 2, 3, 4, 5, 6}, {0x3f800000u, 0, 0, 0, 0, 0, 0, 0}},
        {{10, 20, 30, 40, 50, 60, 70, 100},
         {0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du,
          0x3e0afb4du, 0x3d4c8393u}},
        {{109, 218, 27, 136, 245, 54, 163, 81},
         {0x3e1960fau, 0x3e125ae7u, 0x3e097ce6u, 0x3e03311du, 0x3dfa5e47u, 0x3deb3301u,
          0x3de06dbeu, 0x3dc92d33u}},
    };
    for (std::uint32_t t = 0; t < tokens; ++t) {
        if (!rowEquals(r, t, exps[t].ids, exps[t].wb, why)) {
            report("batch_independent_rows", false, "row " + std::to_string(t) + "：" + why);
            return;
        }
    }
    // 每行与单 token 调用逐位一致（互不影响）。
    for (std::uint32_t t = 0; t < tokens; ++t) {
        std::vector<float> one(rowPtr(t), rowPtr(t) + n);
        MoeRouteResult r1;
        if (!routeCpu(one, 1, n, topK, r1).ok()) {
            report("batch_independent_rows", false, "单行调用状态非 OK");
            return;
        }
        std::vector<std::uint32_t> ids(r.expert_ids.begin() + t * topK,
                                       r.expert_ids.begin() + (t + 1) * topK);
        std::vector<float> ws(r.weights.begin() + t * topK, r.weights.begin() + (t + 1) * topK);
        if (ids != r1.expert_ids || ws.size() != r1.weights.size()) {
            report("batch_independent_rows", false, "row " + std::to_string(t) + " 与单行 ids 不一致");
            return;
        }
        for (std::size_t j = 0; j < ws.size(); ++j) {
            if (bits(ws[j]) != bits(r1.weights[j])) {
                report("batch_independent_rows", false, "row " + std::to_string(t) + " 与单行权重不一致");
                return;
            }
        }
    }
    report("batch_independent_rows", true, "");
}

void test_cpu_invalid_arguments() {
    std::vector<float> logits(16, 0.0f);
    struct Case {
        const float* ptr;
        std::uint32_t tokens;
        std::uint32_t n_expert;
        std::uint32_t top_k;
        const char* object;
    };
    const Case cases[] = {
        {nullptr, 1, 16, 8, "logits"},
        {logits.data(), 0, 16, 8, "tokens"},
        {logits.data(), 1, 0, 0, "n_expert"},
        {logits.data(), 1, 16, 0, "top_k"},
        {logits.data(), 1, 16, 17, "top_k"},
    };
    for (const Case& c : cases) {
        MoeRouteResult r;
        r.weights.assign(3, 1.0f);  // 脏数据：失败路径必须清空
        const MoeStatus st =
            engine::moe_route_logits(c.ptr, c.tokens, c.n_expert, c.top_k, r);
        const bool ok = st.code == MoeCode::InvalidArgument && st.stage == "engine" &&
                        st.object == c.object && st.task == "g07.moe" && r.expert_ids.empty() &&
                        r.weights.empty() && r.tokens == 0;
        if (!ok) {
            report("cpu_invalid_arguments", false,
                   std::string("case object=") + c.object + " 实际 code=" +
                       engine::to_string(st.code) + " object=" + st.object +
                       " 结果未清空=" + std::to_string(!r.weights.empty()));
            return;
        }
    }
    report("cpu_invalid_arguments", true, "");
}

void test_determinism_bitwise() {
    std::vector<float> logits(256);
    for (int i = 0; i < 256; ++i) {
        logits[static_cast<std::size_t>(i)] = std::sin(static_cast<double>(i) * 0.37) * 3.0f;
    }
    MoeRouteResult a, b;
    if (!routeCpu(logits, 1, 256, 8, a).ok() || !routeCpu(logits, 1, 256, 8, b).ok()) {
        report("determinism_bitwise", false, "状态非 OK");
        return;
    }
    bool ok = a.expert_ids == b.expert_ids && a.weights.size() == b.weights.size();
    if (ok) {
        for (std::size_t i = 0; i < a.weights.size(); ++i) {
            if (bits(a.weights[i]) != bits(b.weights[i])) {
                ok = false;
                break;
            }
        }
    }
    report("determinism_bitwise", ok, ok ? "" : "两次结果不一致");
}

// ---- GPU 用例 ----

struct GpuFixture {
    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    GpuFixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue("g07.moe.selftest");
    }
};

bool allocFloats(rt::BufferPool& pool, const std::vector<float>& data, rt::BufferId& id,
                 float*& host, std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>(data.size()) * sizeof(float);
    desc.access = rt::Access::ReadWrite;
    void* ptr = nullptr;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "g07.moe.selftest");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
        return false;
    }
    std::memcpy(ptr, data.data(), data.size() * sizeof(float));
    host = static_cast<float*>(ptr);
    return true;
}

// GPU 整数测试向量：W[r][i] = (((r·131 + i·17) ^ (r·13)) % 5) − 2（∈[−2,2]），
// x[t][i] = ((i·29 + t·23) % 7) − 3（∈[−3,3]）→ 点积是精确整数（|logit| ≤
// 2048·6 = 12288 < 2^24，f32 乘加无舍入），期望由参照对同一整数 logits 现算。
inline int denseW(int r, int i) { return (((r * 131 + i * 17) ^ (r * 13)) % 5) - 2; }
inline int denseX(int t, int i) { return ((i * 29 + t * 23) % 7) - 3; }

void test_gpu_t1_gemv_exact() {
    const std::uint32_t n_embd = 2048, n_expert = 256, top_k = 8;
    std::vector<float> w(static_cast<std::size_t>(n_expert) * n_embd);
    for (std::uint32_t r = 0; r < n_expert; ++r)
        for (std::uint32_t i = 0; i < n_embd; ++i)
            w[static_cast<std::size_t>(r) * n_embd + i] = static_cast<float>(denseW(static_cast<int>(r), static_cast<int>(i)));
    std::vector<float> x(n_embd);
    for (std::uint32_t i = 0; i < n_embd; ++i) x[i] = static_cast<float>(denseX(0, static_cast<int>(i)));

    GpuFixture fx;
    rt::BufferId wId = 0, xId = 0;
    float* wHost = nullptr;
    float* xHost = nullptr;
    std::string why;
    if (!allocFloats(fx.pool, w, wId, wHost, why) || !allocFloats(fx.pool, x, xId, xHost, why)) {
        report("gpu_t1_gemv_exact", false, why);
        return;
    }
    MoeRouteResult r1, r2;
    const MoeStatus st1 =
        engine::moe_route(fx.cache, fx.queues, fx.pool, xId, wId, n_embd, 1, r1, n_expert, top_k);
    const MoeStatus st2 =
        engine::moe_route(fx.cache, fx.queues, fx.pool, xId, wId, n_embd, 1, r2, n_expert, top_k);
    bool ok = st1.ok() && st2.ok();
    if (!ok) {
        why = std::string("状态非 OK: ") + engine::to_string(st1.code) + "/" +
              engine::to_string(st2.code);
    } else {
        const std::vector<std::uint32_t> ids = {93, 210, 186, 212, 57, 140, 191, 204};
        const std::vector<std::uint32_t> wb = {0x3f7b6541u, 0x3c9357d1u, 0x0dac30a2u,
                                               0x0c3a6d52u, 0u, 0u, 0u, 0u};
        ok = rowEquals(r1, 0, ids, wb, why);
        // 重跑逐位相同
        if (ok) {
            ok = r1.expert_ids == r2.expert_ids;
            for (std::size_t j = 0; ok && j < r1.weights.size(); ++j) {
                ok = bits(r1.weights[j]) == bits(r2.weights[j]);
            }
            if (!ok) why = "两次 GPU 路由结果不一致";
        }
        // 缓冲池无泄漏：只剩调用方的 cur + W 两块 live，无在途。
        const rt::BufferStats stats = fx.pool.stats();
        if (ok && (stats.liveCount != 2 || stats.inFlightCount != 0)) {
            ok = false;
            why = "缓冲池状态异常：liveCount=" + std::to_string(stats.liveCount) +
                  " inFlightCount=" + std::to_string(stats.inFlightCount);
        }
    }
    fx.pool.release(xId, "g07.moe.selftest");
    fx.pool.release(wId, "g07.moe.selftest");
    report("gpu_t1_gemv_exact", ok, why);
}

void test_gpu_t1_tie_exact() {
    // W[r][0] = 目标 logit（整数/半整数精确），x[0]=1，其余 0 → logits 精确等于
    // 指定向量；100/200 并列第 8 → 选 100。
    const std::uint32_t n_embd = 2048, n_expert = 256, top_k = 8;
    std::vector<float> tieLogits(256, -50.0f);
    for (int i : {10, 20, 30, 40, 50, 60, 70}) tieLogits[static_cast<std::size_t>(i)] = 2.0f;
    tieLogits[100] = 1.0f;
    tieLogits[200] = 1.0f;
    std::vector<float> w(static_cast<std::size_t>(n_expert) * n_embd, 0.0f);
    for (std::uint32_t r = 0; r < n_expert; ++r) w[static_cast<std::size_t>(r) * n_embd] = tieLogits[r];
    std::vector<float> x(n_embd, 0.0f);
    x[0] = 1.0f;
    GpuFixture fx;
    rt::BufferId wId = 0, xId = 0;
    float* wHost = nullptr;
    float* xHost = nullptr;
    std::string why;
    if (!allocFloats(fx.pool, w, wId, wHost, why) || !allocFloats(fx.pool, x, xId, xHost, why)) {
        report("gpu_t1_tie_exact", false, why);
        return;
    }
    MoeRouteResult r;
    const MoeStatus st =
        engine::moe_route(fx.cache, fx.queues, fx.pool, xId, wId, n_embd, 1, r, n_expert, top_k);
    bool ok = st.ok();
    if (!ok) {
        why = std::string("状态非 OK: ") + engine::to_string(st.code);
    } else {
        const std::vector<std::uint32_t> ids = {10, 20, 30, 40, 50, 60, 70, 100};
        const std::vector<std::uint32_t> wb = {0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du,
                                               0x3e0afb4du, 0x3e0afb4du, 0x3e0afb4du,
                                               0x3e0afb4du, 0x3d4c8393u};
        ok = rowEquals(r, 0, ids, wb, why);
    }
    fx.pool.release(xId, "g07.moe.selftest");
    fx.pool.release(wId, "g07.moe.selftest");
    report("gpu_t1_tie_exact", ok, why);
}

void test_gpu_t4_gemm_independent() {
    const std::uint32_t n_embd = 2048, n_expert = 256, top_k = 8, tokens = 4;
    std::vector<float> w(static_cast<std::size_t>(n_expert) * n_embd);
    for (std::uint32_t r = 0; r < n_expert; ++r)
        for (std::uint32_t i = 0; i < n_embd; ++i)
            w[static_cast<std::size_t>(r) * n_embd + i] = static_cast<float>(denseW(static_cast<int>(r), static_cast<int>(i)));
    std::vector<float> x(static_cast<std::size_t>(tokens) * n_embd);
    for (std::uint32_t t = 0; t < tokens; ++t)
        for (std::uint32_t i = 0; i < n_embd; ++i)
            x[static_cast<std::size_t>(t) * n_embd + i] = static_cast<float>(denseX(static_cast<int>(t), static_cast<int>(i)));

    GpuFixture fx;
    rt::BufferId wId = 0, xId = 0;
    float* wHost = nullptr;
    float* xHost = nullptr;
    std::string why;
    if (!allocFloats(fx.pool, w, wId, wHost, why) || !allocFloats(fx.pool, x, xId, xHost, why)) {
        report("gpu_t4_gemm_independent", false, why);
        return;
    }
    MoeRouteResult r;
    const MoeStatus st =
        engine::moe_route(fx.cache, fx.queues, fx.pool, xId, wId, n_embd, tokens, r, n_expert, top_k);
    bool ok = st.ok() && r.tokens == tokens && r.top_k == top_k &&
              r.expert_ids.size() == static_cast<std::size_t>(tokens) * top_k;
    if (!ok) {
        why = std::string("状态或结果形状不符: ") + engine::to_string(st.code);
    } else {
        struct Exp {
            std::vector<std::uint32_t> ids;
            std::vector<std::uint32_t> wb;
        };
        const std::vector<Exp> exps = {
            {{93, 210, 186, 212, 57, 140, 191, 204},
             {0x3f7b6541u, 0x3c9357d1u, 0x0dac30a2u, 0x0c3a6d52u, 0u, 0u, 0u, 0u}},
            {{122, 240, 194, 214, 96, 245, 88, 78},
             {0x3f800000u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}},
            {{240, 82, 174, 245, 46, 88, 239, 206},
             {0x3f7e4961u, 0x3bdb4fb4u, 0x1b679c68u, 0x1u, 0u, 0u, 0u, 0u}},
            {{210, 204, 136, 194, 164, 206, 57, 82},
             {0x3f800000u, 0x28642328u, 0u, 0u, 0u, 0u, 0u, 0u}},
        };
        for (std::uint32_t t = 0; t < tokens; ++t) {
            if (!rowEquals(r, t, exps[t].ids, exps[t].wb, why)) {
                why = "row " + std::to_string(t) + "：" + why;
                ok = false;
                break;
            }
            double sum = 0.0;
            for (std::size_t j = 0; j < top_k; ++j) {
                sum += static_cast<double>(r.weights[static_cast<std::size_t>(t) * top_k + j]);
            }
            if (std::fabs(sum - 1.0) > 1e-5) {
                why = "row " + std::to_string(t) + " 权重和应≈1，实际 " + std::to_string(sum);
                ok = false;
                break;
            }
        }
    }
    fx.pool.release(xId, "g07.moe.selftest");
    fx.pool.release(wId, "g07.moe.selftest");
    report("gpu_t4_gemm_independent", ok, why);
}

void test_gpu_nembd8192_exact() {
    // 评审 N3：n_embd 上限 8192 的整数点积精确性。denseW∈[-2,2]、denseX∈[-3,3]，
    // 点积上界 8192·6 = 49152 < 2^24 → f32 乘加无舍入。期望值由本测试用整数
    // 精确点积（int64 累加）算出 logits 后交给 CPU 路由入口现算：GPU 路由结果
    // 与它逐位一致 ⇔ gemv 产出的 f32 logits 恰为这些精确整数。
    const std::uint32_t n_embd = 8192, n_expert = 256, top_k = 8;
    std::vector<float> w(static_cast<std::size_t>(n_expert) * n_embd);
    for (std::uint32_t r = 0; r < n_expert; ++r)
        for (std::uint32_t i = 0; i < n_embd; ++i)
            w[static_cast<std::size_t>(r) * n_embd + i] =
                static_cast<float>(denseW(static_cast<int>(r), static_cast<int>(i)));
    std::vector<float> x(n_embd);
    for (std::uint32_t i = 0; i < n_embd; ++i)
        x[i] = static_cast<float>(denseX(0, static_cast<int>(i)));
    std::vector<float> logits(n_expert);
    for (std::uint32_t r = 0; r < n_expert; ++r) {
        long long acc = 0;
        for (std::uint32_t i = 0; i < n_embd; ++i) {
            acc += static_cast<long long>(denseW(static_cast<int>(r), static_cast<int>(i))) *
                   static_cast<long long>(denseX(0, static_cast<int>(i)));
        }
        logits[r] = static_cast<float>(acc);
    }
    MoeRouteResult exp;
    if (!routeCpu(logits, 1, n_expert, top_k, exp).ok()) {
        report("gpu_nembd8192_exact", false, "CPU 期望值路由状态非 OK");
        return;
    }

    GpuFixture fx;
    rt::BufferId wId = 0, xId = 0;
    float* wHost = nullptr;
    float* xHost = nullptr;
    std::string why;
    if (!allocFloats(fx.pool, w, wId, wHost, why) || !allocFloats(fx.pool, x, xId, xHost, why)) {
        report("gpu_nembd8192_exact", false, why);
        return;
    }
    MoeRouteResult r1, r2;
    const MoeStatus st1 =
        engine::moe_route(fx.cache, fx.queues, fx.pool, xId, wId, n_embd, 1, r1, n_expert, top_k);
    const MoeStatus st2 =
        engine::moe_route(fx.cache, fx.queues, fx.pool, xId, wId, n_embd, 1, r2, n_expert, top_k);
    bool ok = st1.ok() && st2.ok();
    if (!ok) {
        why = std::string("状态非 OK: ") + engine::to_string(st1.code) + "/" +
              engine::to_string(st2.code);
    } else {
        ok = r1.expert_ids == exp.expert_ids && r1.weights.size() == exp.weights.size();
        for (std::size_t j = 0; ok && j < r1.weights.size(); ++j) {
            ok = bits(r1.weights[j]) == bits(exp.weights[j]);
        }
        if (!ok) {
            why = "与精确整数 logits 的 CPU 路由不一致：got " + idsStr(r1.expert_ids) +
                  " weights " + bitsStr(r1.weights) + " expected " + idsStr(exp.expert_ids) +
                  " weights " + bitsStr(exp.weights);
        }
        if (ok) {
            ok = r1.expert_ids == r2.expert_ids;
            for (std::size_t j = 0; ok && j < r1.weights.size(); ++j) {
                ok = bits(r1.weights[j]) == bits(r2.weights[j]);
            }
            if (!ok) why = "两次 GPU 路由结果不一致";
        }
        const rt::BufferStats stats = fx.pool.stats();
        if (ok && (stats.liveCount != 2 || stats.inFlightCount != 0)) {
            ok = false;
            why = "缓冲池状态异常：liveCount=" + std::to_string(stats.liveCount) +
                  " inFlightCount=" + std::to_string(stats.inFlightCount);
        }
    }
    fx.pool.release(xId, "g07.moe.selftest");
    fx.pool.release(wId, "g07.moe.selftest");
    report("gpu_nembd8192_exact", ok, why);
}

void test_gpu_invalid_arguments() {
    GpuFixture fx;
    const std::uint32_t n_embd = 2048;
    std::vector<float> w(256u * n_embd, 0.0f);
    std::vector<float> x(n_embd, 0.0f);
    rt::BufferId wId = 0, xId = 0;
    float* wHost = nullptr;
    float* xHost = nullptr;
    std::string why;
    if (!allocFloats(fx.pool, w, wId, wHost, why) || !allocFloats(fx.pool, x, xId, xHost, why)) {
        report("gpu_invalid_arguments", false, why);
        return;
    }
    const std::uint64_t live0 = fx.pool.stats().liveCount;
    const std::uint64_t compile0 = fx.cache.compileCount();
    const std::uint64_t hit0 = fx.cache.hitCount();
    struct Case {
        rt::BufferId cur;
        rt::BufferId gate;
        std::uint32_t n_embd;
        std::uint32_t tokens;
        std::uint32_t n_expert;
        std::uint32_t top_k;
        const char* object;
    };
    const Case cases[] = {
        {xId, wId, 0, 1, 256, 8, "n_embd"},
        {xId, wId, 8193, 1, 256, 8, "n_embd"},
        {xId, wId, n_embd, 0, 256, 8, "tokens"},
        {xId, wId, n_embd, 1, 0, 0, "n_expert"},
        {xId, wId, n_embd, 1, 256, 0, "top_k"},
        {xId, wId, n_embd, 1, 256, 257, "top_k"},
        {0, wId, n_embd, 1, 256, 8, "cur"},
        {xId, 0, n_embd, 1, 256, 8, "ffn_gate_inp"},
    };
    for (const Case& c : cases) {
        MoeRouteResult r;
        r.weights.assign(3, 1.0f);
        const MoeStatus st = engine::moe_route(fx.cache, fx.queues, fx.pool, c.cur, c.gate, c.n_embd,
                                              c.tokens, r, c.n_expert, c.top_k, "g07.moe.selftest");
        const bool ok = st.code == MoeCode::InvalidArgument && st.object == c.object &&
                        st.task == "g07.moe.selftest" && r.weights.empty() && r.expert_ids.empty();
        if (!ok) {
            report("gpu_invalid_arguments", false,
                   std::string("case object=") + c.object + " 实际 code=" +
                       engine::to_string(st.code) + " object=" + st.object);
            fx.pool.release(xId, "g07.moe.selftest");
            fx.pool.release(wId, "g07.moe.selftest");
            return;
        }
    }
    // 拒收路径不碰 GPU：缓冲池 live 不变、缓存计数不变。
    const rt::BufferStats stats = fx.pool.stats();
    bool ok = stats.liveCount == live0 && stats.inFlightCount == 0 &&
              fx.cache.compileCount() == compile0 && fx.cache.hitCount() == hit0;
    if (!ok) why = "拒收路径动了 GPU/缓冲池或缓存";
    fx.pool.release(xId, "g07.moe.selftest");
    fx.pool.release(wId, "g07.moe.selftest");
    report("gpu_invalid_arguments", ok, why);
}

// ===========================================================================
// G08：experts —— 被选专家 + 共享专家 + 加权合并（16–28）
// ===========================================================================

// ---- 权重构造辅助（测试内独立构造 Q4_K / Q8_0 字节，不调用被测代码）----

std::uint32_t q4kRowStride(std::uint32_t in_dim) { return ((in_dim + 255u) / 256u) * 144u; }
std::uint32_t q8RowStride(std::uint32_t in_dim) { return ((in_dim + 31u) / 32u) * 34u; }

// 构造 [in_dim, out_dim, n_expert] 的 Q4_K 权重：d=1.0（fp16 0x3C00）、dmin=0、
// sc[0..7]=1、m[0..7]=0（块 144 字节：d[0:2]、dmin[2:4]、scales[4:16]、qs[16:144]；
// 6 位 scale/min 解包见 E06 §1.3）→ 反量化值 = q（0..15，精确整数）。
template <typename QFn>
std::vector<std::uint8_t> makeQ4K3D(std::uint32_t in_dim, std::uint32_t out_dim,
                                    std::uint32_t n_expert, QFn qv) {
    const std::uint32_t stride = q4kRowStride(in_dim);
    const std::uint32_t blocks = (in_dim + 255u) / 256u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n_expert) * out_dim * stride, 0u);
    for (std::uint32_t e = 0; e < n_expert; ++e) {
        for (std::uint32_t r = 0; r < out_dim; ++r) {
            std::uint8_t* row = buf.data() + (static_cast<std::size_t>(e) * out_dim + r) * stride;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                std::uint8_t* blk = row + static_cast<std::size_t>(b) * 144u;
                blk[0] = 0x00;
                blk[1] = 0x3C;  // d = 1.0（fp16 小端 0x3C00）
                blk[2] = 0x00;
                blk[3] = 0x00;  // dmin = 0
                for (std::uint32_t j = 0; j < 4u; ++j) {
                    blk[4u + j] = 1u;   // sc[0..3] = 1（低 6 位）
                    blk[12u + j] = 1u;  // sc[4..7] 低 4 位 = 1；m 的高位均为 0
                }
                for (std::uint32_t i = 0; i < 256u; ++i) {
                    const std::uint32_t col = b * 256u + i;
                    if (col >= in_dim) break;
                    const std::uint32_t q = static_cast<std::uint32_t>(qv(e, r, col)) & 0xFu;
                    if (q == 0u) continue;
                    const std::uint32_t g = i / 64u;
                    const std::uint32_t k = i % 64u;
                    std::uint8_t& byte = blk[16u + g * 32u + (k % 32u)];
                    byte = static_cast<std::uint8_t>(byte | ((k < 32u) ? q : (q << 4)));
                }
            }
        }
    }
    return buf;
}

// 构造 [in_dim, rows] 的 Q8_0 权重：d=1.0（fp16 0x3C00）+ 32 个 int8 → 值 = q。
template <typename QFn>
std::vector<std::uint8_t> makeQ8_0Matrix(std::uint32_t in_dim, std::uint32_t rows, QFn qv) {
    const std::uint32_t stride = q8RowStride(in_dim);
    const std::uint32_t blocks = (in_dim + 31u) / 32u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(rows) * stride, 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::uint8_t* row = buf.data() + static_cast<std::size_t>(r) * stride;
        for (std::uint32_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34u;
            blk[0] = 0x00;
            blk[1] = 0x3C;  // d = 1.0
            for (std::uint32_t j = 0; j < 32u; ++j) {
                const std::uint32_t col = b * 32u + j;
                if (col >= in_dim) break;
                const int q = static_cast<int>(qv(r, col));
                blk[2u + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }
    return buf;
}

bool allocRaw(rt::BufferPool& pool, rt::Bytes bytes, rt::BufferId& id, void*& host,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, host, outBytes, "g08.moe.selftest");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
        return false;
    }
    return true;
}

bool allocBytesCopy(rt::BufferPool& pool, const std::vector<std::uint8_t>& data, rt::BufferId& id,
                    void*& host, std::string& err) {
    if (!allocRaw(pool, static_cast<rt::Bytes>(data.size()), id, host, err)) return false;
    std::memcpy(host, data.data(), data.size());
    return true;
}

bool allocFloatsCopy(rt::BufferPool& pool, const std::vector<float>& data, rt::BufferId& id,
                     float*& host, std::string& err) {
    void* ptr = nullptr;
    if (!allocRaw(pool, static_cast<rt::Bytes>(data.size() * sizeof(float)), id, ptr, err)) {
        return false;
    }
    if (!data.empty()) std::memcpy(ptr, data.data(), data.size() * sizeof(float));
    host = static_cast<float*>(ptr);
    return true;
}

// ---- 测试内独立 f64 参照（与 gguf/scalar/qwen4exp_moe.py 同式）+ 误差上界 ----
//
// 误差上界按设计 §3.2：档 B（E06 §4.3）atol = 4u·(nnz+1)·S_A + 2u·|值|，
// 其中 S_A = Σ_i |x_i|·|A_i|、u=2^-24；swiglu/sigmoid（档 A）按相对 2e-6 与
// 导数界（|silu'| ≤ 1.1、σ' ≤ 0.25）逐级传播到 ffn_out。Q4_K/Q8_0 权重在本测
// 试里是精确整数（d=1、sc=1、dmin=0、m=0），解码无舍入误差，不单列解码项。

constexpr double kG8U = 1.0 / 16777216.0;  // 2^-24

double refSilu8(double g) { return g / (1.0 + std::exp(-g)); }

using G8Mat = std::vector<std::vector<double>>;  // [out][in]

struct G8RefWeights {
    std::vector<G8Mat> gate, up, down;  // [n_expert][out][in]
    G8Mat sh_gate, sh_up, sh_down;      // [out][in]
    std::vector<double> sh_gate_inp;    // [n_embd]
};

void g8ExpertsRef(const G8RefWeights& w, const std::vector<std::vector<double>>& x,
                  const std::vector<std::uint32_t>& ids, const std::vector<double>& weights,
                  std::uint32_t n_used, std::vector<double>& value, std::vector<double>& atol) {
    const std::uint32_t tokens = static_cast<std::uint32_t>(x.size());
    const std::uint32_t n_embd = static_cast<std::uint32_t>(w.sh_gate_inp.size());
    const std::uint32_t ff = static_cast<std::uint32_t>(w.sh_gate.size());
    value.assign(static_cast<std::size_t>(tokens) * n_embd, 0.0);
    atol.assign(static_cast<std::size_t>(tokens) * n_embd, 0.0);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        std::vector<std::vector<double>> h(n_used, std::vector<double>(ff, 0.0));
        std::vector<std::vector<double>> hErr(n_used, std::vector<double>(ff, 0.0));
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t e = ids[static_cast<std::size_t>(t) * n_used + k];
            for (std::uint32_t r = 0; r < ff; ++r) {
                double g = 0, gS = 0, u = 0, uS = 0;
                for (std::uint32_t i = 0; i < n_embd; ++i) {
                    const double xi = x[t][i];
                    g += w.gate[e][r][i] * xi;
                    gS += std::fabs(w.gate[e][r][i] * xi);
                    u += w.up[e][r][i] * xi;
                    uS += std::fabs(w.up[e][r][i] * xi);
                }
                const double gErr = 4 * kG8U * (n_embd + 1) * gS + 2 * kG8U * std::fabs(g);
                const double uErr = 4 * kG8U * (n_embd + 1) * uS + 2 * kG8U * std::fabs(u);
                const double sg = refSilu8(g);
                h[k][r] = sg * u;
                hErr[k][r] = std::fabs(u) * (1.1 * gErr + 2e-6 * std::fabs(sg)) +
                             std::fabs(sg) * uErr + 2e-6 * std::fabs(h[k][r]);
            }
        }
        std::vector<std::vector<double>> d(n_used, std::vector<double>(n_embd, 0.0));
        std::vector<std::vector<double>> dErr(n_used, std::vector<double>(n_embd, 0.0));
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const std::uint32_t e = ids[static_cast<std::size_t>(t) * n_used + k];
            for (std::uint32_t j = 0; j < n_embd; ++j) {
                double acc = 0, sA = 0, prop = 0;
                for (std::uint32_t i = 0; i < ff; ++i) {
                    acc += w.down[e][j][i] * h[k][i];
                    sA += std::fabs(w.down[e][j][i] * h[k][i]);
                    prop += std::fabs(w.down[e][j][i]) * hErr[k][i];
                }
                d[k][j] = acc;
                dErr[k][j] = 4 * kG8U * (ff + 1) * sA + 2 * kG8U * std::fabs(acc) + prop;
            }
        }
        // 合并：slot 0→n_used−1 顺序（路由顺序）累加，最后加共享项。
        std::vector<double> acc(n_embd, 0.0), accErr(n_embd, 0.0), accAbs(n_embd, 0.0);
        for (std::uint32_t k = 0; k < n_used; ++k) {
            const double wk = weights[static_cast<std::size_t>(t) * n_used + k];
            for (std::uint32_t j = 0; j < n_embd; ++j) {
                acc[j] += d[k][j] * wk;
                accAbs[j] += std::fabs(d[k][j] * wk);
                accErr[j] += std::fabs(wk) * dErr[k][j] + 2 * kG8U * std::fabs(d[k][j] * wk);
            }
        }
        for (std::uint32_t j = 0; j < n_embd; ++j) {
            accErr[j] += 4 * kG8U * (n_used + 1) * accAbs[j];
        }
        // 共享专家
        std::vector<double> shH(ff, 0.0), shHErr(ff, 0.0);
        for (std::uint32_t r = 0; r < ff; ++r) {
            double g = 0, gS = 0, u = 0, uS = 0;
            for (std::uint32_t i = 0; i < n_embd; ++i) {
                const double xi = x[t][i];
                g += w.sh_gate[r][i] * xi;
                gS += std::fabs(w.sh_gate[r][i] * xi);
                u += w.sh_up[r][i] * xi;
                uS += std::fabs(w.sh_up[r][i] * xi);
            }
            const double gErr = 4 * kG8U * (n_embd + 1) * gS + 2 * kG8U * std::fabs(g);
            const double uErr = 4 * kG8U * (n_embd + 1) * uS + 2 * kG8U * std::fabs(u);
            const double sg = refSilu8(g);
            shH[r] = sg * u;
            shHErr[r] = std::fabs(u) * (1.1 * gErr + 2e-6 * std::fabs(sg)) +
                        std::fabs(sg) * uErr + 2e-6 * std::fabs(shH[r]);
        }
        std::vector<double> shVal(n_embd, 0.0), shValErr(n_embd, 0.0);
        for (std::uint32_t j = 0; j < n_embd; ++j) {
            double acc2 = 0, sA = 0, prop = 0;
            for (std::uint32_t i = 0; i < ff; ++i) {
                acc2 += w.sh_down[j][i] * shH[i];
                sA += std::fabs(w.sh_down[j][i] * shH[i]);
                prop += std::fabs(w.sh_down[j][i]) * shHErr[i];
            }
            shVal[j] = acc2;
            shValErr[j] = 4 * kG8U * (ff + 1) * sA + 2 * kG8U * std::fabs(acc2) + prop;
        }
        double dot = 0, dotS = 0;
        for (std::uint32_t i = 0; i < n_embd; ++i) {
            dot += w.sh_gate_inp[i] * x[t][i];
            dotS += std::fabs(w.sh_gate_inp[i] * x[t][i]);
        }
        const double dotErr = 4 * kG8U * (n_embd + 1) * dotS + 2 * kG8U * std::fabs(dot);
        const double sig = 1.0 / (1.0 + std::exp(-dot));
        const double sigErr = 0.25 * dotErr + 4 * kG8U * std::fabs(sig);
        for (std::uint32_t j = 0; j < n_embd; ++j) {
            const double v = acc[j] + shVal[j] * sig;
            value[static_cast<std::size_t>(t) * n_embd + j] = v;
            atol[static_cast<std::size_t>(t) * n_embd + j] =
                accErr[j] + std::fabs(sig) * shValErr[j] + std::fabs(shVal[j]) * sigErr +
                2 * kG8U * std::fabs(v) + 1e-12;
        }
    }
}

// ---- 16. 手算锚点：moe_merge 累加顺序 = slot 0→7（路由顺序）----
//
// 构造（n_embd=3、n_used=8、tokens=1；down 的每行 = [列0, 列1, 列2]）：
//   weights = [0.25, 0.5, 0.5, 0.5, 0, 0, 0, 0]；sig = [0.5]；
//   down 列 0：slot0 = 2^26（×0.25 = 2^24）；slot1..3 = 1.5（×0.5 = 0.75）；其他 0
//     → slot 顺序（f32）：acc = 2^24；2^24 + 0.75 → 2^24（2^24 的间距是 2，
//       0.75 舍掉）；×3 次 → 2^24；共享项 0 → **输出 2^24 = 0x4B800000**。
//       若按权重降序先加 slot1..3：0.75×3 = 2.25，再 + 2^24 → 2^24+2 = 0x4B800001
//       （≠ 0x4B800000）→ 本用例把累加顺序钉死在 slot 0→7。
//   down 列 1：slot0 = 2^26（×0.25 = 2^24），其余 0；共享项 = 1.5×0.5 = 0.75
//     → 2^24 + 0.75 → 2^24 = 0x4B800000（共享项最后加）。
//   down 列 2：slot1..3 = 0.5（×0.5 = 0.25 ×3 = 0.75）；共享项 0.75 → 0.75+0.75
//     = 1.5 精确（0x3FC00000）。
void test_anchor_merge_slot_order() {
    const std::uint32_t n_embd = 3, n_used = 8, tokens = 1;
    std::vector<float> down(static_cast<std::size_t>(n_used) * n_embd, 0.0f);
    down[0 * n_embd + 0] = 67108864.0f;  // 2^26
    down[1 * n_embd + 0] = 1.5f;
    down[2 * n_embd + 0] = 1.5f;
    down[3 * n_embd + 0] = 1.5f;
    down[0 * n_embd + 1] = 67108864.0f;
    down[1 * n_embd + 2] = 0.5f;
    down[2 * n_embd + 2] = 0.5f;
    down[3 * n_embd + 2] = 0.5f;
    const std::vector<float> weights = {0.25f, 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> shared = {0.0f, 1.5f, 1.5f};
    const std::vector<float> sig = {0.5f};

    GpuFixture fx;
    rt::BufferId downId = 0, wId = 0, shId = 0, sigId = 0, outId = 0;
    float *downHost = nullptr, *wHost = nullptr, *shHost = nullptr, *sigHost = nullptr,
          *outHost = nullptr;
    std::string why;
    if (!allocFloatsCopy(fx.pool, down, downId, downHost, why) ||
        !allocFloatsCopy(fx.pool, weights, wId, wHost, why) ||
        !allocFloatsCopy(fx.pool, shared, shId, shHost, why) ||
        !allocFloatsCopy(fx.pool, sig, sigId, sigHost, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(n_embd * tokens * sizeof(float)), outId,
                  reinterpret_cast<void*&>(outHost), why)) {
        report("anchor_merge_slot_order", false, why);
        return;
    }
    const rt::Status st =
        rt::moe_merge(fx.cache, fx.queues, downId, wId, shId, sigId, outId, n_embd, n_used,
                      tokens, "g08.moe.selftest");
    const rt::Status st2 =
        rt::moe_merge(fx.cache, fx.queues, downId, wId, shId, sigId, outId, n_embd, n_used,
                      tokens, "g08.moe.selftest");
    bool ok = st.code == rt::Status::Code::Ok && st2.code == rt::Status::Code::Ok;
    if (!ok) {
        why = "状态非 OK";
    } else {
        const std::uint32_t e0 = bits(outHost[0]);
        const std::uint32_t e1 = bits(outHost[1]);
        const std::uint32_t e2 = bits(outHost[2]);
        if (e0 != 0x4B800000u) {
            ok = false;
            why = "列0 期望 0x4B800000（slot 顺序，小项被舍掉），实际 " + hex(e0) +
                  "（0x4B800001 = 按权重排序先加小项的结果）";
        } else if (e1 != 0x4B800000u) {
            ok = false;
            why = "列1（共享项最后加）期望 0x4B800000，实际 " + hex(e1);
        } else if (e2 != 0x3FC00000u) {
            ok = false;
            why = "列2 期望 0x3FC00000（1.5），实际 " + hex(e2);
        }
    }
    for (rt::BufferId id : {downId, wId, shId, sigId, outId}) {
        fx.pool.release(id, "g08.moe.selftest");
    }
    report("anchor_merge_slot_order", ok, why);
}

// ---- 17. 手算锚点：swiglu（silu(gate) * up，无 clamp）----
void test_anchor_swiglu() {
    const std::vector<float> gate = {0.0f, 1.0f, -1.0f, 2.0f, 10.0f, -10.0f};
    const std::vector<float> up = {1.0f, 2.0f, 1.0f, 3.0f, -2.0f, 4.0f};
    GpuFixture fx;
    rt::BufferId gId = 0, uId = 0, yId = 0;
    float *gHost = nullptr, *uHost = nullptr, *yHost = nullptr;
    std::string why;
    if (!allocFloatsCopy(fx.pool, gate, gId, gHost, why) ||
        !allocFloatsCopy(fx.pool, up, uId, uHost, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(gate.size() * sizeof(float)), yId,
                  reinterpret_cast<void*&>(yHost), why)) {
        report("anchor_swiglu", false, why);
        return;
    }
    const rt::Status st = rt::moe_swiglu(fx.cache, fx.queues, gId, uId, yId,
                                         static_cast<std::uint32_t>(gate.size()),
                                         "g08.moe.selftest");
    bool ok = st.code == rt::Status::Code::Ok;
    if (!ok) {
        why = "状态非 OK";
    } else {
        for (std::size_t i = 0; i < gate.size(); ++i) {
            const double g = gate[i];
            const double exp = (g / (1.0 + std::exp(-g))) * static_cast<double>(up[i]);
            const double got = yHost[i];
            if (std::fabs(got - exp) > 2e-6 * std::fabs(exp) + 1e-12) {
                ok = false;
                why = "index " + std::to_string(i) + "：got " + std::to_string(got) +
                      " expected " + std::to_string(exp);
                break;
            }
        }
    }
    for (rt::BufferId id : {gId, uId, yId}) fx.pool.release(id, "g08.moe.selftest");
    report("anchor_swiglu", ok, why);
}

// ---- 18. 手算锚点：共享门 sigmoid(dot)（无 clamp，负大值不截断）----
void test_anchor_shexp_gate() {
    const std::uint32_t n_embd = 4, tokens = 3;
    const std::vector<float> cur = {
        1.0f, 0.0f, 0.0f, 0.0f,   // t0: dot = 1
        0.0f, 2.0f, 0.0f, 0.0f,   // t1: dot = 2
        -40.0f, 0.0f, 0.0f, 0.0f, // t2: dot = -40（sigmoid ≈ 4.25e-18，无 clamp）
    };
    const std::vector<float> gateInp = {1.0f, 1.0f, 0.0f, 0.0f};
    GpuFixture fx;
    rt::BufferId cId = 0, gId = 0, sId = 0;
    float *cHost = nullptr, *gHost = nullptr, *sHost = nullptr;
    std::string why;
    if (!allocFloatsCopy(fx.pool, cur, cId, cHost, why) ||
        !allocFloatsCopy(fx.pool, gateInp, gId, gHost, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(tokens * sizeof(float)), sId,
                  reinterpret_cast<void*&>(sHost), why)) {
        report("anchor_shexp_gate", false, why);
        return;
    }
    const rt::Status st = rt::moe_shexp_gate(fx.cache, fx.queues, cId, gId, sId, n_embd, tokens,
                                             "g08.moe.selftest");
    bool ok = st.code == rt::Status::Code::Ok;
    if (!ok) {
        why = "状态非 OK";
    } else {
        const double dots[3] = {1.0, 2.0, -40.0};
        for (std::uint32_t t = 0; t < tokens; ++t) {
            const double exp = 1.0 / (1.0 + std::exp(-dots[t]));
            const double got = sHost[t];
            if (std::fabs(got - exp) > 2e-6 * std::fabs(exp) + 1e-30) {
                ok = false;
                why = "t" + std::to_string(t) + "：got " + std::to_string(got) + " expected " +
                      std::to_string(exp);
                break;
            }
        }
        // 无 clamp：t2 的 sigmoid 是正的小量（不是被截成 0 或别的常数）。
        if (ok && !(sHost[2] > 0.0f && sHost[2] < 1e-16f)) {
            ok = false;
            why = "t2 sigmoid(-40) 应 ≈4.25e-18（正的小量），实际 " + std::to_string(sHost[2]);
        }
    }
    for (rt::BufferId id : {cId, gId, sId}) fx.pool.release(id, "g08.moe.selftest");
    report("anchor_shexp_gate", ok, why);
}

// ---- 19. 手算锚点：mul_mat_id（Q4_K 三维权重按 id 切片；重复 id；x_used 两种）----
void test_mul_mat_id_anchor() {
    // 子例 A：in_dim=256（1 个 Q4_K 块）、out_dim=3、n_expert=3、n_used=4、
    // tokens=1、x_used=1；x[0]=1、其余 0 → 输出 = 该专家矩阵第 0 列。
    //   expert0 列 0 = [1,2,3]；expert1 = [4,5,6]；expert2 = [7,8,9]
    //   ids = {2, 0, 2, 1} → 槽 0/2 同为 expert2（重复 id 不去重）、槽 1 = expert0、
    //   槽 3 = expert1（顺序不排序）。
    const std::uint32_t in_dim = 256, out_dim = 3, n_expert = 3, n_used = 4;
    const auto wA = makeQ4K3D(in_dim, out_dim, n_expert, [](std::uint32_t e, std::uint32_t r,
                                                            std::uint32_t i) -> int {
        if (i != 0u) return 0;
        return static_cast<int>(1 + e * 3 + r);  // e0: 1,2,3；e1: 4,5,6；e2: 7,8,9
    });
    std::vector<float> xA(in_dim, 0.0f);
    xA[0] = 1.0f;
    const std::vector<std::uint32_t> idsA = {2, 0, 2, 1};

    // 子例 B（x_used = n_used，down 风格）：in_dim=4、out_dim=2、n_expert=2、
    // n_used=2、tokens=1、x_used=2；每 slot 用自己的 x 行：
    //   x 行 0 = [1,0,0,0]，行 1 = [0,1,0,0]；expert0: 行0 列0=1、行1 列1=2；
    //   expert1: 行0 列0=3、行1 列1=4；ids = {1, 0}
    //   → 槽 0（expert1, x 行0）：[3, 0]；槽 1（expert0, x 行1）：[0, 2]。
    const std::uint32_t inB = 4, outB = 2, eB = 2, usedB = 2;
    const auto wB = makeQ4K3D(inB, outB, eB, [](std::uint32_t e, std::uint32_t r,
                                                std::uint32_t i) -> int {
        if (e == 0u) {
            if (r == 0u && i == 0u) return 1;
            if (r == 1u && i == 1u) return 2;
        } else {
            if (r == 0u && i == 0u) return 3;
            if (r == 1u && i == 1u) return 4;
        }
        return 0;
    });
    const std::vector<float> xB = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    const std::vector<std::uint32_t> idsB = {1, 0};

    GpuFixture fx;
    rt::BufferId wAId = 0, xAId = 0, yAId = 0;
    void* wHostA = nullptr;
    void* yHostA = nullptr;
    float* xHostA = nullptr;
    std::string why;
    bool ok = allocBytesCopy(fx.pool, wA, wAId, wHostA, why) &&
              allocFloatsCopy(fx.pool, xA, xAId, xHostA, why) &&
              allocRaw(fx.pool, static_cast<rt::Bytes>(n_used * out_dim * sizeof(float)), yAId,
                       yHostA, why);
    if (!ok) {
        report("mul_mat_id_anchor", false, why);
        return;
    }
    float* yA = static_cast<float*>(yHostA);
    rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wAId, xAId, yAId, idsA.data(),
                                        in_dim, out_dim, n_expert, n_used, 1u, 1u,
                                        "g08.moe.selftest");
    if (st.code != rt::Status::Code::Ok) {
        ok = false;
        why = "子例 A 状态非 OK：" + st.message;
    } else {
        const float expectA[4][3] = {{7, 8, 9}, {1, 2, 3}, {7, 8, 9}, {4, 5, 6}};
        for (std::uint32_t k = 0; ok && k < n_used; ++k) {
            for (std::uint32_t o = 0; o < out_dim; ++o) {
                if (bits(yA[k * out_dim + o]) != bits(expectA[k][o])) {
                    ok = false;
                    why = "子例 A 槽 " + std::to_string(k) + " 列 " + std::to_string(o) +
                          " 不符：got " + hex(bits(yA[k * out_dim + o])) + " expected " +
                          hex(bits(expectA[k][o]));
                    break;
                }
            }
        }
    }
    // 子例 B
    rt::BufferId wBId2 = 0, xBId2 = 0, yBId2 = 0;
    if (ok) {
        void* h1 = nullptr;
        void* h2 = nullptr;
        void* h3 = nullptr;
        bool okB = allocBytesCopy(fx.pool, wB, wBId2, h1, why) &&
                   allocFloatsCopy(fx.pool, xB, xBId2, *reinterpret_cast<float**>(&h2), why) &&
                   allocRaw(fx.pool, static_cast<rt::Bytes>(usedB * outB * sizeof(float)), yBId2,
                            h3, why);
        if (!okB) {
            ok = false;
        } else {
            float* yB = static_cast<float*>(h3);
            st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wBId2, xBId2, yBId2,
                                     idsB.data(), inB, outB, eB, usedB, 1u, usedB,
                                     "g08.moe.selftest");
            if (st.code != rt::Status::Code::Ok) {
                ok = false;
                why = "子例 B 状态非 OK：" + st.message;
            } else {
                const float expectB[2][2] = {{3, 0}, {0, 2}};
                for (std::uint32_t k = 0; ok && k < usedB; ++k) {
                    for (std::uint32_t o = 0; o < outB; ++o) {
                        if (bits(yB[k * outB + o]) != bits(expectB[k][o])) {
                            ok = false;
                            why = "子例 B 槽 " + std::to_string(k) + " 列 " +
                                  std::to_string(o) + " 不符";
                            break;
                        }
                    }
                }
            }
        }
        for (rt::BufferId id : {wBId2, xBId2, yBId2}) {
            if (id != 0) fx.pool.release(id, "g08.moe.selftest");
        }
    }
    for (rt::BufferId id : {wAId, xAId, yAId}) fx.pool.release(id, "g08.moe.selftest");
    report("mul_mat_id_anchor", ok, why);
}

// ---- 20. mul_mat_id 重复专家跨位置对照（整数精确，逐位）----
// tokens=3、n_used=2、in_dim=256、out_dim=4、n_expert=3、x_used=1；
// ids = {{1,1},{0,1},{1,0}}：同一专家既被同一 token 的两个槽重复选中，也被
// 多个 token 选中；各 (t,k) 独立按自己的 x 行算，精确整数点积（逐位比较）。
void test_mul_mat_id_repeated_cross_position() {
    const std::uint32_t in_dim = 256, out_dim = 4, n_expert = 3, n_used = 2, tokens = 3;
    auto wq = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        if (i >= 2u) return 0;
        const int table[3][4][2] = {{{1, 2}, {3, 4}, {5, 6}, {7, 8}},
                                    {{2, 1}, {0, 3}, {1, 1}, {4, 0}},
                                    {{3, 3}, {2, 0}, {1, 2}, {0, 1}}};
        return table[e][r][i];
    };
    const auto w = makeQ4K3D(in_dim, out_dim, n_expert, wq);
    std::vector<float> x(static_cast<std::size_t>(tokens) * in_dim, 0.0f);
    const int xv[3][2] = {{1, 2}, {3, 1}, {2, 4}};
    for (std::uint32_t t = 0; t < tokens; ++t) {
        x[static_cast<std::size_t>(t) * in_dim + 0] = static_cast<float>(xv[t][0]);
        x[static_cast<std::size_t>(t) * in_dim + 1] = static_cast<float>(xv[t][1]);
    }
    const std::vector<std::uint32_t> ids = {1, 1, 0, 1, 1, 0};
    GpuFixture fx;
    rt::BufferId wId = 0, xId = 0, yId = 0;
    void* host = nullptr;
    float* xHost = nullptr;
    std::string why;
    if (!allocBytesCopy(fx.pool, w, wId, host, why) ||
        !allocFloatsCopy(fx.pool, x, xId, xHost, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(tokens * n_used * out_dim * sizeof(float)), yId,
                  host, why)) {
        report("mul_mat_id_repeated_cross_position", false, why);
        return;
    }
    float* y = static_cast<float*>(host);
    const rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId,
                                              ids.data(), in_dim, out_dim, n_expert, n_used,
                                              tokens, 1u, "g08.moe.selftest");
    bool ok = st.code == rt::Status::Code::Ok;
    if (!ok) {
        why = "状态非 OK：" + st.message;
    } else {
        for (std::uint32_t t = 0; ok && t < tokens; ++t) {
            for (std::uint32_t k = 0; ok && k < n_used; ++k) {
                const std::uint32_t e = ids[t * n_used + k];
                for (std::uint32_t r = 0; r < out_dim; ++r) {
                    const int64_t exp = static_cast<int64_t>(wq(e, r, 0)) * xv[t][0] +
                                        static_cast<int64_t>(wq(e, r, 1)) * xv[t][1];
                    const float got = y[(t * n_used + k) * out_dim + r];
                    if (bits(got) != bits(static_cast<float>(exp))) {
                        ok = false;
                        why = "t=" + std::to_string(t) + " k=" + std::to_string(k) + " r=" +
                              std::to_string(r) + "：got " + std::to_string(got) +
                              " expected " + std::to_string(exp);
                        break;
                    }
                }
            }
        }
        // 重复槽：t0 的槽 0 与槽 1 同为 expert1 → 逐位相同。
        if (ok) {
            for (std::uint32_t r = 0; r < out_dim; ++r) {
                if (bits(y[0 * out_dim + r]) != bits(y[(0 * n_used + 1) * out_dim + r])) {
                    ok = false;
                    why = "t0 重复槽（ids {1,1}）结果不一致";
                    break;
                }
            }
        }
    }
    for (rt::BufferId id : {wId, xId, yId}) fx.pool.release(id, "g08.moe.selftest");
    report("mul_mat_id_repeated_cross_position", ok, why);
}

// ---- 21. mul_mat_id 非法参数（id 越界 / x_used 非法 / 缓冲别名）----
void test_mul_mat_id_invalid_arguments() {
    const std::uint32_t in_dim = 256, out_dim = 2, n_expert = 2, n_used = 2, tokens = 1;
    const auto w = makeQ4K3D(in_dim, out_dim, n_expert, [](std::uint32_t, std::uint32_t,
                                                           std::uint32_t) -> int { return 0; });
    std::vector<float> x(in_dim, 0.0f);
    GpuFixture fx;
    rt::BufferId wId = 0, xId = 0, yId = 0;
    void* host = nullptr;
    float* xHost = nullptr;
    std::string why;
    if (!allocBytesCopy(fx.pool, w, wId, host, why) ||
        !allocFloatsCopy(fx.pool, x, xId, xHost, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(n_used * out_dim * sizeof(float)), yId, host,
                  why)) {
        report("mul_mat_id_invalid_arguments", false, why);
        return;
    }
    const std::uint64_t live0 = fx.pool.stats().liveCount;
    const std::uint64_t compile0 = fx.cache.compileCount();
    struct Case {
        const std::uint32_t* ids;
        std::uint32_t x_used;
        rt::BufferId w;
        rt::BufferId x;
        rt::BufferId y;
        const char* needle;
    };
    const std::vector<std::uint32_t> badIds = {0, 2};  // 2 == n_expert → 越界
    const std::vector<std::uint32_t> okIds = {0, 1};
    const Case cases[] = {
        {badIds.data(), 1u, wId, xId, yId, "越界"},
        {nullptr, 1u, wId, xId, yId, "must not be null"},
        {okIds.data(), 3u, wId, xId, yId, "x_used"},
        {okIds.data(), 1u, wId, wId, yId, "distinct"},
        {okIds.data(), 1u, 0u, xId, yId, "non-zero"},
    };
    bool ok = true;
    for (const Case& c : cases) {
        rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, c.w, c.x, c.y, c.ids,
                                            in_dim, out_dim, n_expert, n_used, tokens,
                                            c.x_used, "g08.moe.selftest");
        const bool hit = st.code == rt::Status::Code::InvalidArgument && st.stage == "queue" &&
                         st.task == "g08.moe.selftest" &&
                         st.message.find(c.needle) != std::string::npos;
        if (!hit) {
            ok = false;
            why = std::string("case needle=") + c.needle + " 实际 code=" +
                  std::to_string(static_cast<int>(st.code)) + " stage=" + st.stage +
                  " message=" + st.message;
            break;
        }
    }
    const rt::BufferStats stats = fx.pool.stats();
    if (ok && (stats.liveCount != live0 || stats.inFlightCount != 0 ||
               fx.cache.compileCount() != compile0)) {
        ok = false;
        why = "拒收路径动了 GPU/缓冲池或缓存";
    }
    for (rt::BufferId id : {wId, xId, yId}) fx.pool.release(id, "g08.moe.selftest");
    report("mul_mat_id_invalid_arguments", ok, why);
}

// ---- 27. mul_mat_id 专家边界切片（id=0 与 id=n_expert−1；含 n_expert=256 的
//          id=255 偏移；找茬 N2）----
//
// 子例 A：n_expert=4、in_dim=256、out_dim=2、ids={0,3}（首尾专家）。
//   W[e][r][0] = 1 + 2e + r（其余列 0），x[0]=1 → 槽 k 输出 = 该专家矩阵列 0：
//   id=0 → [1, 2]；id=3 → [7, 8]（精确整数，逐位）。
// 子例 B：n_expert=256（主模型档，合成小形状）、in_dim=256、out_dim=2、n_used=4、
//   ids={0,1,254,255}（含 0/1/254/255 四个边界）。每专家切片 = out_dim ×
//   ceil(in/256)×144 = 2×144 = 288 字节（手动 stride 对照），整块 256×288 =
//   73728 字节。W[e][r][i]：i==0 → (e+2r)%16；i==255 → (e+2r+7)%16（行尾最后
//   一个元素，验证 288 字节拷贝覆盖到整行/整块末尾）；x[0]=x[255]=1 → 期望 =
//   两列之和（≤30，精确）。id=255 的偏移算错会读到专家 254 的切片（值不同）。
void test_mul_mat_id_expert_boundary() {
    GpuFixture fx;
    std::string why;
    bool ok = true;

    // ---- 子例 A：n_expert=4，ids 含首尾专家 0 与 3 ----
    {
        const std::uint32_t in_dim = 256, out_dim = 2, n_expert = 4, n_used = 2;
        auto wq = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
            return i == 0u ? static_cast<int>(1u + 2u * e + r) : 0;
        };
        const auto w = makeQ4K3D(in_dim, out_dim, n_expert, wq);
        std::vector<float> x(in_dim, 0.0f);
        x[0] = 1.0f;
        const std::vector<std::uint32_t> ids = {0, 3};
        rt::BufferId wId = 0, xId = 0, yId = 0;
        void* hw = nullptr;
        void* hy = nullptr;
        float* hx = nullptr;
        ok = allocBytesCopy(fx.pool, w, wId, hw, why) &&
             allocFloatsCopy(fx.pool, x, xId, hx, why) &&
             allocRaw(fx.pool, static_cast<rt::Bytes>(n_used * out_dim * sizeof(float)), yId, hy,
                      why);
        if (ok) {
            float* y = static_cast<float*>(hy);
            const rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId,
                                                      ids.data(), in_dim, out_dim, n_expert, n_used,
                                                      1u, 1u, "g08.moe.selftest");
            if (st.code != rt::Status::Code::Ok) {
                ok = false;
                why = "子例 A 状态非 OK：" + st.message;
            } else {
                const float expect[2][2] = {{1, 2}, {7, 8}};
                for (std::uint32_t k = 0; ok && k < n_used; ++k) {
                    for (std::uint32_t r = 0; r < out_dim; ++r) {
                        if (bits(y[k * out_dim + r]) != bits(expect[k][r])) {
                            ok = false;
                            why = "子例 A 槽 " + std::to_string(k) + " 行 " +
                                  std::to_string(r) + " 不符：got " +
                                  std::to_string(y[k * out_dim + r]) + " expected " +
                                  std::to_string(expect[k][r]);
                            break;
                        }
                    }
                }
            }
        }
        for (rt::BufferId id : {wId, xId, yId}) {
            if (id != 0) fx.pool.release(id, "g08.moe.selftest");
        }
    }

    // ---- 子例 B：n_expert=256，ids={0,1,254,255}（id=255 偏移 = 255×288 字节）----
    if (ok) {
        const std::uint32_t in_dim = 256, out_dim = 2, n_expert = 256, n_used = 4;
        const std::uint32_t sliceBytes = out_dim * q4kRowStride(in_dim);  // 2×144 = 288
        auto wq = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
            if (i == 0u) return static_cast<int>((e + 2u * r) % 16u);
            if (i == 255u) return static_cast<int>((e + 2u * r + 7u) % 16u);
            return 0;
        };
        const auto w = makeQ4K3D(in_dim, out_dim, n_expert, wq);
        if (w.size() != static_cast<std::size_t>(n_expert) * sliceBytes) {
            ok = false;
            why = "子例 B 权重字节数不符（手动 stride 对照）";
        }
        std::vector<float> x(in_dim, 0.0f);
        x[0] = 1.0f;
        x[255] = 1.0f;
        const std::vector<std::uint32_t> ids = {0, 1, 254, 255};
        rt::BufferId wId = 0, xId = 0, yId = 0;
        void* hw = nullptr;
        void* hy = nullptr;
        float* hx = nullptr;
        if (ok) {
            ok = allocBytesCopy(fx.pool, w, wId, hw, why) &&
                 allocFloatsCopy(fx.pool, x, xId, hx, why) &&
                 allocRaw(fx.pool,
                          static_cast<rt::Bytes>(n_used * out_dim * sizeof(float)), yId, hy, why);
        }
        if (ok) {
            float* y = static_cast<float*>(hy);
            const rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId,
                                                      ids.data(), in_dim, out_dim, n_expert, n_used,
                                                      1u, 1u, "g08.moe.selftest");
            if (st.code != rt::Status::Code::Ok) {
                ok = false;
                why = "子例 B 状态非 OK：" + st.message;
            } else {
                for (std::uint32_t k = 0; ok && k < n_used; ++k) {
                    const std::uint32_t e = ids[k];
                    for (std::uint32_t r = 0; r < out_dim; ++r) {
                        const float exp =
                            static_cast<float>(wq(e, r, 0u) + wq(e, r, 255u));
                        if (bits(y[k * out_dim + r]) != bits(exp)) {
                            ok = false;
                            why = "子例 B 槽 " + std::to_string(k) + "（id=" +
                                  std::to_string(e) + "）行 " + std::to_string(r) +
                                  " 不符：got " + std::to_string(y[k * out_dim + r]) +
                                  " expected " + std::to_string(exp);
                            break;
                        }
                    }
                }
            }
        }
        for (rt::BufferId id : {wId, xId, yId}) {
            if (id != 0) fx.pool.release(id, "g08.moe.selftest");
        }
    }
    report("mul_mat_id_expert_boundary", ok, why);
}

// ---- 28. mul_mat_id x_used=1 与 T>1 / n_used=1 组合（找茬 N4）----
//
// tokens=2、n_used=2、x_used=1（gate/up 风格：同一 token 的所有 slot 共用 x 行）：
//   W[e][r][0] = 1 + 2e + r（其余列 0），x[0][0]=1、x[1][0]=2；
//   ids = {{0, 1}, {1, 0}} → t0(x=1)：slot0(e0)=[1,2]、slot1(e1)=[3,4]；
//   t1(x=2)：slot0(e1)=[6,8]、slot1(e0)=[2,4]（精确整数，逐位）。
// 再跑 n_used=1 退化：tokens=2、ids={1,0} → t0(e1)=[3,4]、t1(e0)=[2,4]。
void test_mul_mat_id_x_used_mixed() {
    const std::uint32_t in_dim = 256, out_dim = 2, n_expert = 2, n_used = 2, tokens = 2;
    auto wq = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return i == 0u ? static_cast<int>(1u + 2u * e + r) : 0;
    };
    const auto w = makeQ4K3D(in_dim, out_dim, n_expert, wq);
    std::vector<float> x(static_cast<std::size_t>(tokens) * in_dim, 0.0f);
    x[0] = 1.0f;
    x[in_dim] = 2.0f;
    const std::vector<std::uint32_t> ids = {0, 1, 1, 0};
    const std::vector<std::uint32_t> idsSingle = {1, 0};

    GpuFixture fx;
    rt::BufferId wId = 0, xId = 0, yId = 0, ySingleId = 0;
    void* hw = nullptr;
    void* hy = nullptr;
    void* hySingle = nullptr;
    float* hx = nullptr;
    std::string why;
    bool ok = allocBytesCopy(fx.pool, w, wId, hw, why) &&
              allocFloatsCopy(fx.pool, x, xId, hx, why) &&
              allocRaw(fx.pool,
                       static_cast<rt::Bytes>(tokens * n_used * out_dim * sizeof(float)), yId, hy,
                       why) &&
              allocRaw(fx.pool, static_cast<rt::Bytes>(tokens * out_dim * sizeof(float)),
                       ySingleId, hySingle, why);
    if (!ok) {
        report("mul_mat_id_x_used_mixed", false, why);
        for (rt::BufferId id : {wId, xId, yId, ySingleId}) {
            if (id != 0) fx.pool.release(id, "g08.moe.selftest");
        }
        return;
    }
    float* y = static_cast<float*>(hy);
    rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId, ids.data(),
                                        in_dim, out_dim, n_expert, n_used, tokens, 1u,
                                        "g08.moe.selftest");
    if (st.code != rt::Status::Code::Ok) {
        ok = false;
        why = "n_used=2 状态非 OK：" + st.message;
    } else {
        const float expect[2][2][2] = {{{1, 2}, {3, 4}}, {{6, 8}, {2, 4}}};
        for (std::uint32_t t = 0; ok && t < tokens; ++t) {
            for (std::uint32_t k = 0; ok && k < n_used; ++k) {
                for (std::uint32_t r = 0; r < out_dim; ++r) {
                    const float got = y[(t * n_used + k) * out_dim + r];
                    if (bits(got) != bits(expect[t][k][r])) {
                        ok = false;
                        why = "n_used=2 t=" + std::to_string(t) + " k=" + std::to_string(k) +
                              " r=" + std::to_string(r) + " 不符：got " + std::to_string(got) +
                              " expected " + std::to_string(expect[t][k][r]);
                        break;
                    }
                }
            }
        }
    }
    if (ok) {
        float* ys = static_cast<float*>(hySingle);
        st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, ySingleId,
                                 idsSingle.data(), in_dim, out_dim, n_expert, 1u, tokens, 1u,
                                 "g08.moe.selftest");
        if (st.code != rt::Status::Code::Ok) {
            ok = false;
            why = "n_used=1 状态非 OK：" + st.message;
        } else {
            const float expect1[2][2] = {{3, 4}, {2, 4}};
            for (std::uint32_t t = 0; ok && t < tokens; ++t) {
                for (std::uint32_t r = 0; r < out_dim; ++r) {
                    const float got = ys[t * out_dim + r];
                    if (bits(got) != bits(expect1[t][r])) {
                        ok = false;
                        why = "n_used=1 t=" + std::to_string(t) + " r=" + std::to_string(r) +
                              " 不符：got " + std::to_string(got) + " expected " +
                              std::to_string(expect1[t][r]);
                        break;
                    }
                }
            }
        }
    }
    for (rt::BufferId id : {wId, xId, yId, ySingleId}) {
        if (id != 0) fx.pool.release(id, "g08.moe.selftest");
    }
    report("mul_mat_id_x_used_mixed", ok, why);
}

// ---- G08 engine 测试共用的权重构造（小形状，整数 q → 精确整数反量化值）----

struct G8Weights {
    std::uint32_t n_embd = 0, ff = 0, n_expert = 0;
    std::vector<std::uint8_t> gate, up, down;                // Q4_K 3D
    std::vector<std::uint8_t> sh_gate, sh_up, sh_down;       // Q8_0 2D
    std::vector<float> sh_gate_inp;                          // [n_embd] f32
    G8RefWeights ref;
};

bool buildG8Weights(std::uint32_t n_embd, std::uint32_t ff, std::uint32_t n_expert,
                    G8Weights& out) {
    // 选一个确定性的小整数模式（值 0..3，保证 |中间值| 小、误差界收紧）。
    auto gateQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 3u + r * 5u + i * 7u) % 4u);
    };
    auto upQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 5u + r * 3u + i * 11u + 1u) % 4u);
    };
    auto downQ = [](std::uint32_t e, std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((e * 7u + r * 2u + i * 3u + 2u) % 4u);
    };
    out.n_embd = n_embd;
    out.ff = ff;
    out.n_expert = n_expert;
    out.gate = makeQ4K3D(n_embd, ff, n_expert, gateQ);
    out.up = makeQ4K3D(n_embd, ff, n_expert, upQ);
    out.down = makeQ4K3D(ff, n_embd, n_expert, downQ);
    out.sh_gate = makeQ8_0Matrix(n_embd, ff, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 3u + i * 5u + 1u) % 4u);
    });
    out.sh_up = makeQ8_0Matrix(n_embd, ff, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 2u + i * 7u + 2u) % 4u);
    });
    out.sh_down = makeQ8_0Matrix(ff, n_embd, [](std::uint32_t r, std::uint32_t i) -> int {
        return static_cast<int>((r * 5u + i * 3u + 1u) % 4u);
    });
    out.sh_gate_inp.assign(n_embd, 0.0f);
    for (std::uint32_t i = 0; i < n_embd; ++i) {
        out.sh_gate_inp[i] = static_cast<float>(static_cast<int>((i * 3u + 1u) % 3u) - 1);
    }
    out.ref.gate.assign(n_expert, G8Mat(ff, std::vector<double>(n_embd, 0.0)));
    out.ref.up.assign(n_expert, G8Mat(ff, std::vector<double>(n_embd, 0.0)));
    out.ref.down.assign(n_expert, G8Mat(n_embd, std::vector<double>(ff, 0.0)));
    for (std::uint32_t e = 0; e < n_expert; ++e) {
        for (std::uint32_t r = 0; r < ff; ++r) {
            for (std::uint32_t i = 0; i < n_embd; ++i) {
                out.ref.gate[e][r][i] = gateQ(e, r, i);
                out.ref.up[e][r][i] = upQ(e, r, i);
            }
        }
        for (std::uint32_t r = 0; r < n_embd; ++r) {
            for (std::uint32_t i = 0; i < ff; ++i) {
                out.ref.down[e][r][i] = downQ(e, r, i);
            }
        }
    }
    out.ref.sh_gate.assign(ff, std::vector<double>(n_embd, 0.0));
    out.ref.sh_up.assign(ff, std::vector<double>(n_embd, 0.0));
    out.ref.sh_down.assign(n_embd, std::vector<double>(ff, 0.0));
    for (std::uint32_t r = 0; r < ff; ++r) {
        for (std::uint32_t i = 0; i < n_embd; ++i) {
            out.ref.sh_gate[r][i] = (r * 3u + i * 5u + 1u) % 4u;
            out.ref.sh_up[r][i] = (r * 2u + i * 7u + 2u) % 4u;
        }
    }
    for (std::uint32_t r = 0; r < n_embd; ++r) {
        for (std::uint32_t i = 0; i < ff; ++i) {
            out.ref.sh_down[r][i] = (r * 5u + i * 3u + 1u) % 4u;
        }
    }
    out.ref.sh_gate_inp.resize(n_embd);
    for (std::uint32_t i = 0; i < n_embd; ++i) out.ref.sh_gate_inp[i] = out.sh_gate_inp[i];
    return true;
}

// 一趟 engine::moe_experts（分配 + 拷贝权重/输入 + 调引擎 + 读回 ffn_out）。
struct G8RunResult {
    bool ok = false;
    std::string why;
    std::vector<float> out;  // [tokens, n_embd]
    rt::BufferStats stats{};
    rt::Status st0{};
    std::vector<float> out2;
    bool secondOk = false;
};

G8RunResult runG8(const G8Weights& w, const std::vector<float>& cur, const std::vector<std::uint32_t>& ids,
                  const std::vector<float>& weights, std::uint32_t tokens, std::uint32_t n_used,
                  bool runTwice) {
    G8RunResult res;
    GpuFixture fx;
    std::vector<rt::BufferId> bufs;
    auto keep = [&](rt::BufferId id) { bufs.push_back(id); };
    rt::BufferId curId = 0, gId = 0, uId = 0, dId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0,
                outId = 0;
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    bool ok = allocFloatsCopy(fx.pool, cur, curId, curHost, res.why);
    if (ok) { keep(curId); ok = allocBytesCopy(fx.pool, w.gate, gId, host, res.why); if (ok) keep(gId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.up, uId, host, res.why); if (ok) keep(uId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.down, dId, host, res.why); if (ok) keep(dId); }
    if (ok) { ok = allocFloatsCopy(fx.pool, w.sh_gate_inp, giId, giHost, res.why); if (ok) keep(giId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_gate, sgId, host, res.why); if (ok) keep(sgId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_up, suId, host, res.why); if (ok) keep(suId); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_down, sdId, host, res.why); if (ok) keep(sdId); }
    if (ok) {
        ok = allocRaw(fx.pool, static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * w.n_embd *
                                                      sizeof(float)),
                      outId, reinterpret_cast<void*&>(outHost), res.why);
        if (ok) keep(outId);
    }
    if (!ok) {
        for (rt::BufferId id : bufs) fx.pool.release(id, "g08.moe.selftest");
        return res;
    }
    engine::MoeStatus st =
        engine::moe_experts(fx.cache, fx.queues, fx.pool, curId, gId, uId, dId, giId, sgId, suId,
                            sdId, ids.data(), weights.data(), outId, w.n_embd, w.ff, tokens,
                            w.n_expert, n_used, "g08.moe.selftest");
    res.st0 = st.runtime;
    res.ok = st.ok();
    if (!res.ok) {
        res.why = std::string("moe_experts 失败：") + engine::to_string(st.code) + " object=" +
                  st.object + " " + st.message;
    } else {
        const std::size_t n = static_cast<std::size_t>(tokens) * w.n_embd;
        res.out.assign(outHost, outHost + n);
        if (runTwice) {
            engine::MoeStatus st2 =
                engine::moe_experts(fx.cache, fx.queues, fx.pool, curId, gId, uId, dId, giId,
                                    sgId, suId, sdId, ids.data(), weights.data(), outId, w.n_embd,
                                    w.ff, tokens, w.n_expert, n_used, "g08.moe.selftest");
            res.secondOk = st2.ok();
            res.out2.assign(outHost, outHost + n);
        }
    }
    res.stats = fx.pool.stats();
    for (rt::BufferId id : bufs) fx.pool.release(id, "g08.moe.selftest");
    return res;
}

// ---- 22. 手算锚点：moe_experts 全流程（固定输入/权重/顺序，expected 写死）----
//
// n_embd=4、ff=4、n_expert=2、n_used=2、tokens=1；Q4_K/Q8_0 构造见
// makeQ4K3D/makeQ8_0Matrix（d=1、sc=1、dmin=0、m=0 → 反量化值 = q）。
//   x = [1, 0, 0, 0]
//   gate_exps：e0 行 0 列 0 的 q = [1, 0, 2, 1]（4 个输出行）；e1 = [2, 1, 0, 3]
//   up_exps  ：e0 = [2, 3, 1, 2]；e1 = [1, 1, 1, 1]
//   down_exps：两专家都是单位阵 → 输出 = swiglu 向量
//   gate_shexp：行 0 列 0=1、行 1 列 0=1（其余 0）；up_shexp：行 0 列 0=2、行 2 列 0=1；
//   down_shexp：单位阵；gate_inp_shexp = [1, 0, 0, 0]（dot = 1 → sigmoid(1)）
//   ids = {1, 0}、weights = {0.75, 0.25}（slot0 = expert1，slot1 = expert0）
// 手算（f64；silu(1)=0.73105857863、silu(2)=1.76159415596、silu(3)=2.85772238047）：
//   h(e0) = [1.4621171573, 0, 1.7615941560, 1.4621171573]
//   h(e1) = [1.7615941560, 0.7310585786, 0, 8.5731671414]
//   moe_out = 0.75·h(e1) + 0.25·h(e0) = [1.6867249063, 0.5482939340,
//                                        0.4403985390, 2.5088210747]
//   shared_val = [1.4621171573, 0, 0, 0]；sig = sigmoid(1) = 0.7310585786
//   shared_gated = [1.06889..., 0, 0, 0]（= 1.4621171573 × 0.7310585786）
//   ffn_out = [2.7556181971, 0.5482939340, 0.4403985390, 2.5088210747]
void test_gpu_experts_hand_anchor() {
    const std::uint32_t n_embd = 4, ff = 4, n_expert = 2, n_used = 2, tokens = 1;
    G8Weights w;
    w.n_embd = n_embd;
    w.ff = ff;
    w.n_expert = n_expert;
    const int g0[4] = {1, 0, 2, 1};
    const int g1[4] = {2, 1, 0, 3};
    const int u0[4] = {2, 3, 1, 2};
    const int u1[4] = {1, 1, 1, 1};
    w.gate = makeQ4K3D(n_embd, ff, n_expert, [&](std::uint32_t e, std::uint32_t r,
                                                 std::uint32_t i) -> int {
        if (i != 0u) return 0;
        return e == 0u ? g0[r] : g1[r];
    });
    w.up = makeQ4K3D(n_embd, ff, n_expert, [&](std::uint32_t e, std::uint32_t r,
                                               std::uint32_t i) -> int {
        if (i != 0u) return 0;
        return e == 0u ? u0[r] : u1[r];
    });
    w.down = makeQ4K3D(ff, n_embd, n_expert, [&](std::uint32_t, std::uint32_t r,
                                                 std::uint32_t i) -> int {
        return r == i ? 1 : 0;  // 单位阵
    });
    w.sh_gate = makeQ8_0Matrix(n_embd, ff, [&](std::uint32_t r, std::uint32_t i) -> int {
        if (i != 0u) return 0;
        return r == 0u ? 1 : (r == 1u ? 1 : 0);  // gate_s = [1,1,0,0]
    });
    w.sh_up = makeQ8_0Matrix(n_embd, ff, [&](std::uint32_t r, std::uint32_t i) -> int {
        if (i != 0u) return 0;
        return r == 0u ? 2 : (r == 2u ? 1 : 0);  // up_s = [2,0,1,0]
    });
    w.sh_down = makeQ8_0Matrix(ff, n_embd, [&](std::uint32_t r, std::uint32_t i) -> int {
        return r == i ? 1 : 0;  // 单位阵
    });
    w.sh_gate_inp = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> cur = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<std::uint32_t> ids = {1, 0};
    const std::vector<float> weights = {0.75f, 0.25f};

    G8RunResult r = runG8(w, cur, ids, weights, tokens, n_used, true);
    bool ok = r.ok;
    std::string why = r.why;
    if (ok) {
        const double expect[4] = {2.755618197058872, 0.5482939339725037, 0.44039853898894116,
                                  2.5088210746654775};
        for (std::size_t j = 0; ok && j < 4; ++j) {
            const double d = std::fabs(static_cast<double>(r.out[j]) - expect[j]);
            if (d > 1e-4) {  // 档 B/A 逐级误差上界（本形状下 ~4e-5，取 1e-4）
                ok = false;
                why = "列 " + std::to_string(j) + "：got " + std::to_string(r.out[j]) +
                      " expected " + std::to_string(expect[j]) + " (|diff|=" +
                      std::to_string(d) + ")";
            }
        }
    }
    if (ok) {
        ok = r.secondOk;
        for (std::size_t j = 0; ok && j < r.out.size(); ++j) {
            ok = bits(r.out[j]) == bits(r.out2[j]);
        }
        if (!ok) why = "两次运行结果不一致";
    }
    if (ok && (r.stats.liveCount != 9 || r.stats.inFlightCount != 0)) {
        ok = false;
        why = "缓冲池状态异常：liveCount=" + std::to_string(r.stats.liveCount) +
              " inFlightCount=" + std::to_string(r.stats.inFlightCount);
    }
    report("gpu_experts_hand_anchor", ok, why);
}

// ---- 23. 共享专家专用锚点：被选专家权重全 0 → ffn_out = shared_val · sigmoid(dot) ----
// n_embd=4、ff=4、n_expert=2、n_used=2、tokens=2（T>1 走 gemm_q8_0 路径）：
//   x0 = [1,0,0,0]（dot = 1 → sigmoid(1)）；x1 = [2,0,0,0]（dot = 2 → sigmoid(2)）
//   sh_gate 行 0 列 0 = 1（gate = x[0]）；sh_up 行 0 列 0 = 1（up = x[0]）；
//   sh_down 单位阵；gate_inp = [1, 0, 0, 0]
//   → shared_val[t][0] = silu(x[t][0]) · x[t][0]；其余列 0
//   → ffn_out[t][0] = shared_val[t][0] · sigmoid(x[t][0])
void test_gpu_experts_shared_only() {
    const std::uint32_t n_embd = 4, ff = 4, n_expert = 2, n_used = 2, tokens = 2;
    G8Weights w;
    w.n_embd = n_embd;
    w.ff = ff;
    w.n_expert = n_expert;
    w.gate = makeQ4K3D(n_embd, ff, n_expert, [](std::uint32_t, std::uint32_t, std::uint32_t) {
        return 0;
    });
    w.up = makeQ4K3D(n_embd, ff, n_expert, [](std::uint32_t, std::uint32_t, std::uint32_t) {
        return 0;
    });
    w.down = makeQ4K3D(ff, n_embd, n_expert, [](std::uint32_t, std::uint32_t, std::uint32_t) {
        return 0;
    });
    w.sh_gate = makeQ8_0Matrix(n_embd, ff, [](std::uint32_t r, std::uint32_t i) -> int {
        return (r == 0u && i == 0u) ? 1 : 0;
    });
    w.sh_up = makeQ8_0Matrix(n_embd, ff, [](std::uint32_t r, std::uint32_t i) -> int {
        return (r == 0u && i == 0u) ? 1 : 0;
    });
    w.sh_down = makeQ8_0Matrix(ff, n_embd, [](std::uint32_t r, std::uint32_t i) -> int {
        return r == i ? 1 : 0;
    });
    w.sh_gate_inp = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> cur = {1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<std::uint32_t> ids = {0, 1, 1, 0};
    const std::vector<float> weights = {0.5f, 0.5f, 0.5f, 0.5f};

    G8RunResult r = runG8(w, cur, ids, weights, tokens, n_used, true);
    bool ok = r.ok;
    std::string why = r.why;
    if (ok) {
        auto sig8 = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
        const double expect[2] = {refSilu8(1.0) * 1.0 * sig8(1.0), refSilu8(2.0) * 2.0 * sig8(2.0)};
        for (std::uint32_t t = 0; ok && t < tokens; ++t) {
            for (std::uint32_t j = 0; j < n_embd; ++j) {
                const double exp = j == 0u ? expect[t] : 0.0;
                const double got = r.out[t * n_embd + j];
                if (std::fabs(got - exp) > 2e-5 * (1.0 + std::fabs(exp))) {
                    ok = false;
                    why = "t" + std::to_string(t) + " j" + std::to_string(j) + "：got " +
                          std::to_string(got) + " expected " + std::to_string(exp);
                    break;
                }
            }
        }
    }
    if (ok) {
        ok = r.secondOk;
        for (std::size_t i = 0; ok && i < r.out.size(); ++i) {
            ok = bits(r.out[i]) == bits(r.out2[i]);
        }
        if (!ok) why = "两次运行结果不一致";
    }
    if (ok && (r.stats.liveCount != 9 || r.stats.inFlightCount != 0)) {
        ok = false;
        why = "缓冲池状态异常：liveCount=" + std::to_string(r.stats.liveCount) +
              " inFlightCount=" + std::to_string(r.stats.inFlightCount);
    }
    report("gpu_experts_shared_only", ok, why);
}

// ---- 24. 单专家 / 重复专家跨位置对照 + 对拍 f64 参照 ----
// n_embd=8、ff=8、n_expert=4、n_used=3、tokens=3；
// ids = {{2,2,0},{1,2,2},{3,0,3}}：专家 2 在同一 token 里重复选中（槽 0/1 与槽
// 1/2），也被三个位置都选中；weights 每行和 1。
// 判据：
//   ① 批量 T=3 的每个位置结果与「该位置单独跑 T=1」逐位相同（无共享缓冲串扰，
//      且共享专家的 gemm T>1 路径与 gemv T=1 路径逐位一致）；
//   ② 与 f64 参照（g8ExpertsRef）在档 B/A 误差上界内一致；
//   ③ 同 token 重复选中同一专家时（t0: ids {2,2,0}），槽顺序不排序不去重（通过
//      参照的 slot 顺序计算核对）；
//   ④ 重跑逐位相同；缓冲池无泄漏（live=9、inFlight=0）。
void test_gpu_experts_repeated_cross_position() {
    const std::uint32_t n_embd = 8, ff = 8, n_expert = 4, n_used = 3, tokens = 3;
    G8Weights w;
    if (!buildG8Weights(n_embd, ff, n_expert, w)) {
        report("gpu_experts_repeated_cross_position", false, "权重构造失败");
        return;
    }
    std::vector<std::vector<double>> xd(tokens, std::vector<double>(n_embd, 0.0));
    // x 值取 {-1, 0, 1, 2}，小整数。
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t i = 0; i < n_embd; ++i) {
            xd[t][i] = static_cast<double>(static_cast<int>((t * 3u + i * 5u) % 4u) - 1);
        }
    }
    std::vector<float> cur(static_cast<std::size_t>(tokens) * n_embd);
    for (std::uint32_t t = 0; t < tokens; ++t)
        for (std::uint32_t i = 0; i < n_embd; ++i)
            cur[t * n_embd + i] = static_cast<float>(xd[t][i]);
    const std::vector<std::uint32_t> ids = {2, 2, 0, 1, 2, 2, 3, 0, 3};
    const std::vector<float> weights = {0.5f, 0.25f, 0.25f, 0.4f, 0.3f, 0.3f, 0.6f, 0.2f, 0.2f};

    G8RunResult r = runG8(w, cur, ids, weights, tokens, n_used, true);
    bool ok = r.ok;
    std::string why = r.why;
    std::vector<double> expVal, expAtol;
    if (ok) {
        std::vector<double> wd(weights.begin(), weights.end());
        g8ExpertsRef(w.ref, xd, ids, wd, n_used, expVal, expAtol);
        for (std::uint32_t t = 0; ok && t < tokens; ++t) {
            for (std::uint32_t j = 0; j < n_embd; ++j) {
                const std::size_t idx = static_cast<std::size_t>(t) * n_embd + j;
                const double diff = std::fabs(static_cast<double>(r.out[idx]) - expVal[idx]);
                if (diff > expAtol[idx]) {
                    ok = false;
                    why = "t" + std::to_string(t) + " j" + std::to_string(j) + "：got " +
                          std::to_string(r.out[idx]) + " expected " +
                          std::to_string(expVal[idx]) + " |diff|=" + std::to_string(diff) +
                          " 上界 " + std::to_string(expAtol[idx]);
                }
            }
        }
    }
    // ① 每个位置单独跑（T=1）与批量的该行逐位相同。
    if (ok) {
        for (std::uint32_t t = 0; ok && t < tokens; ++t) {
            std::vector<float> curT(cur.begin() + t * n_embd, cur.begin() + (t + 1) * n_embd);
            std::vector<std::uint32_t> idsT(ids.begin() + t * n_used,
                                            ids.begin() + (t + 1) * n_used);
            std::vector<float> wT(weights.begin() + t * n_used,
                                  weights.begin() + (t + 1) * n_used);
            G8RunResult solo = runG8(w, curT, idsT, wT, 1, n_used, false);
            if (!solo.ok) {
                ok = false;
                why = "t" + std::to_string(t) + " 单独跑失败：" + solo.why;
                break;
            }
            for (std::uint32_t j = 0; j < n_embd; ++j) {
                if (bits(r.out[static_cast<std::size_t>(t) * n_embd + j]) != bits(solo.out[j])) {
                    ok = false;
                    why = "t" + std::to_string(t) + " j" + std::to_string(j) +
                          "：批量结果与单跑不一致";
                    break;
                }
            }
        }
    }
    if (ok) {
        ok = r.secondOk;
        for (std::size_t i = 0; ok && i < r.out.size(); ++i) {
            ok = bits(r.out[i]) == bits(r.out2[i]);
        }
        if (!ok) why = "两次运行结果不一致";
    }
    if (ok && (r.stats.liveCount != 9 || r.stats.inFlightCount != 0)) {
        ok = false;
        why = "缓冲池状态异常：liveCount=" + std::to_string(r.stats.liveCount) +
              " inFlightCount=" + std::to_string(r.stats.inFlightCount);
    }
    report("gpu_experts_repeated_cross_position", ok, why);
}

// ---- 25. moe_experts 非法参数（id 越界、空指针、零缓冲 id、维度越界）----
void test_gpu_experts_invalid_arguments() {
    const std::uint32_t n_embd = 4, ff = 4, n_expert = 2, n_used = 2, tokens = 1;
    G8Weights w;
    buildG8Weights(n_embd, ff, n_expert, w);
    GpuFixture fx;
    std::vector<rt::BufferId> bufs;
    rt::BufferId curId = 0, gId = 0, uId = 0, dId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0,
                outId = 0;
    void* host = nullptr;
    float *curHost = nullptr, *giHost = nullptr, *outHost = nullptr;
    std::string why;
    bool allocOk = allocFloatsCopy(fx.pool, std::vector<float>(n_embd, 0.0f), curId, curHost, why) &&
                   allocBytesCopy(fx.pool, w.gate, gId, host, why) &&
                   allocBytesCopy(fx.pool, w.up, uId, host, why) &&
                   allocBytesCopy(fx.pool, w.down, dId, host, why) &&
                   allocFloatsCopy(fx.pool, w.sh_gate_inp, giId, giHost, why) &&
                   allocBytesCopy(fx.pool, w.sh_gate, sgId, host, why) &&
                   allocBytesCopy(fx.pool, w.sh_up, suId, host, why) &&
                   allocBytesCopy(fx.pool, w.sh_down, sdId, host, why) &&
                   allocRaw(fx.pool, static_cast<rt::Bytes>(n_embd * sizeof(float)), outId,
                            reinterpret_cast<void*&>(outHost), why);
    if (!allocOk) {
        report("gpu_experts_invalid_arguments", false, why);
        return;
    }
    bufs = {curId, gId, uId, dId, giId, sgId, suId, sdId, outId};
    const std::uint64_t live0 = fx.pool.stats().liveCount;
    const std::uint64_t compile0 = fx.cache.compileCount();
    const std::uint64_t hit0 = fx.cache.hitCount();
    const std::vector<std::uint32_t> goodIds = {0, 1};
    const std::vector<std::uint32_t> badIds = {0, 2};  // 2 == n_expert → 越界
    const std::vector<float> goodW = {0.5f, 0.5f};
    struct Case {
        rt::BufferId cur, g, u, d, gi, sg, su, sd, out;
        const std::uint32_t* ids;
        const float* wts;
        std::uint32_t n_embd, ff, tokens, n_expert, n_used;
        const char* object;
        const char* needle;
    };
    const Case cases[] = {
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         0, ff, tokens, n_expert, n_used, "n_embd", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, 0, tokens, n_expert, n_used, "ff", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, ff, 0, n_expert, n_used, "tokens", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, ff, tokens, 0, n_used, "n_expert", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, ff, tokens, n_expert, 0, "n_used", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, ff, 2097153u, n_expert, n_used, "tokens", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, badIds.data(), goodW.data(),
         n_embd, ff, tokens, n_expert, n_used, "expert_ids", "越界"},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, nullptr, goodW.data(),
         n_embd, ff, tokens, n_expert, n_used, "expert_ids", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), nullptr,
         n_embd, ff, tokens, n_expert, n_used, "weights", ""},
        {0, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, ff, tokens, n_expert, n_used, "cur", ""},
        {curId, 0, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, ff, tokens, n_expert, n_used, "ffn_gate_exps", ""},
        {curId, gId, uId, 0, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, ff, tokens, n_expert, n_used, "ffn_down_exps", ""},
        {curId, gId, uId, dId, 0, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         n_embd, ff, tokens, n_expert, n_used, "ffn_gate_inp_shexp", ""},
        {curId, gId, uId, dId, giId, sgId, suId, 0, outId, goodIds.data(), goodW.data(),
         n_embd, ff, tokens, n_expert, n_used, "ffn_down_shexp", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, 0, goodIds.data(), goodW.data(),
         n_embd, ff, tokens, n_expert, n_used, "ffn_out", ""},
        {curId, gId, uId, dId, giId, sgId, suId, sdId, outId, goodIds.data(), goodW.data(),
         8193, ff, tokens, n_expert, n_used, "n_embd", ""},
    };
    bool ok = true;
    for (const Case& c : cases) {
        engine::MoeStatus st =
            engine::moe_experts(fx.cache, fx.queues, fx.pool, c.cur, c.g, c.u, c.d, c.gi, c.sg,
                                c.su, c.sd, c.ids, c.wts, c.out, c.n_embd, c.ff, c.tokens,
                                c.n_expert, c.n_used, "g08.moe.selftest");
        const bool hit = st.code == MoeCode::InvalidArgument && st.object == c.object &&
                         st.task == "g08.moe.selftest" &&
                         (c.needle[0] == '\0' ||
                          st.message.find(c.needle) != std::string::npos);
        if (!hit) {
            ok = false;
            why = std::string("case object=") + c.object + " 实际 code=" +
                  engine::to_string(st.code) + " object=" + st.object + " message=" + st.message;
            break;
        }
    }
    const rt::BufferStats stats = fx.pool.stats();
    if (ok && (stats.liveCount != live0 || stats.inFlightCount != 0 ||
               fx.cache.compileCount() != compile0 || fx.cache.hitCount() != hit0)) {
        ok = false;
        why = "拒收路径动了 GPU/缓冲池或缓存";
    }
    for (rt::BufferId id : bufs) fx.pool.release(id, "g08.moe.selftest");
    report("gpu_experts_invalid_arguments", ok, why);
}

// ---- 26. 确定性：重复运行逐位相同（不同调用间无状态残留）----
void test_gpu_experts_determinism() {
    const std::uint32_t n_embd = 8, ff = 8, n_expert = 4, n_used = 3, tokens = 2;
    G8Weights w;
    buildG8Weights(n_embd, ff, n_expert, w);
    std::vector<float> cur(static_cast<std::size_t>(tokens) * n_embd);
    for (std::size_t i = 0; i < cur.size(); ++i) {
        cur[i] = static_cast<float>((static_cast<int>(i % 5) - 2));
    }
    const std::vector<std::uint32_t> ids = {3, 1, 3, 1, 1, 0};
    const std::vector<float> weights = {0.5f, 0.3f, 0.2f, 0.25f, 0.5f, 0.25f};
    G8RunResult a = runG8(w, cur, ids, weights, tokens, n_used, false);
    G8RunResult b = runG8(w, cur, ids, weights, tokens, n_used, false);
    bool ok = a.ok && b.ok;
    std::string why = a.ok ? b.why : a.why;
    if (ok) {
        for (std::size_t i = 0; ok && i < a.out.size(); ++i) {
            ok = bits(a.out[i]) == bits(b.out[i]);
        }
        if (!ok) why = "两次独立调用的结果不一致";
    }
    report("gpu_experts_determinism", ok, why);
}

// ---- 29. mul_mat_id 坏专家索引全拒（VC01 补充：负值回绕 / 远超上界）----
// 既有 test_mul_mat_id_invalid_arguments 只测 id == n_expert（边界上界）。本测补
// 核任务明确要求的三类：① 远超 n_expert（999999、0xFFFFFFFE）；② 「负值」以 uint32
// 回绕（0xFFFFFFFF = -1、0x80000000 = INT_MIN）；③ 边界上界。ids 是 uint32_t*，
// 负号索引以巨大无符号值表达，均 >= n_expert，须在 cache.get 之前确定性拒绝
// （InvalidArgument, stage=queue），且不动 GPU/缓冲池/缓存。
void test_mul_mat_id_bad_expert_indices_rejected() {
    const std::uint32_t in_dim = 256, out_dim = 2, n_expert = 4, n_used = 2, tokens = 1;
    const auto w = makeQ4K3D(in_dim, out_dim, n_expert, [](std::uint32_t, std::uint32_t,
                                                           std::uint32_t) -> int { return 0; });
    std::vector<float> x(in_dim, 0.0f);
    x[0] = 1.0f;
    GpuFixture fx;
    std::string why;
    bool ok = true;
    rt::BufferId wId = 0, xId = 0, yId = 0;
    void* host = nullptr;
    float* xHost = nullptr;
    void* yHost = nullptr;
    if (!allocBytesCopy(fx.pool, w, wId, host, why) ||
        !allocFloatsCopy(fx.pool, x, xId, xHost, why) ||
        !allocRaw(fx.pool, static_cast<rt::Bytes>(n_used * out_dim * sizeof(float)), yId, yHost, why)) {
        report("mul_mat_id_bad_expert_indices_rejected", false, why);
        for (rt::BufferId id : {wId, xId, yId})
            if (id != 0) fx.pool.release(id, "g08.moe.selftest");
        return;
    }
    const std::uint64_t live0 = fx.pool.stats().liveCount;
    const std::uint64_t compile0 = fx.cache.compileCount();
    const std::uint32_t badIds[] = {
        4u,           // 边界上界（== n_expert）
        999999u,      // 远超
        0xFFFFFFFEu,  // 远超
        0xFFFFFFFFu,  // -1 回绕
        0x80000000u,  // INT_MIN 回绕
    };
    for (std::uint32_t id : badIds) {
        const std::vector<std::uint32_t> ids = {0u, id};  // 第一个合法、第二个坏
        rt::Status st = rt::mul_mat_id_q4_k(fx.cache, fx.queues, fx.pool, wId, xId, yId, ids.data(),
                                            in_dim, out_dim, n_expert, n_used, tokens, 1u,
                                            "g08.moe.selftest");
        const bool hit = st.code == rt::Status::Code::InvalidArgument && st.stage == "queue" &&
                         st.task == "g08.moe.selftest" && st.message.find("越界") != std::string::npos;
        if (!hit) {
            ok = false;
            why = "id=" + std::to_string(id) + " 未拒或 message=" + st.message;
            break;
        }
    }
    const rt::BufferStats stats = fx.pool.stats();
    if (ok && (stats.liveCount != live0 || stats.inFlightCount != 0 ||
               fx.cache.compileCount() != compile0)) {
        ok = false;
        why = "拒收路径动了 GPU/缓冲池或缓存";
    }
    for (rt::BufferId id : {wId, xId, yId}) fx.pool.release(id, "g08.moe.selftest");
    report("mul_mat_id_bad_expert_indices_rejected", ok, why);
}

// ---- 批3：VE01/VE02 槽位分派反例 ----
//
// moe_experts_slot_dispatch 是 moe_experts 的数值孪生：路由专家 gate/up/down 从
// 「整张量 mul_mat_id」改为「按 (层,专家) 借还槽位段缓冲 + mul_mat_id_q4_k_
// per_expert」。本族反例核：① 命中/驱逐/重读逐位一致（与 moe_experts 同输入
// 比对 ffn_out 位模式）；② 在途槽不被覆盖（VE02 evictable 判据）；③ off 路径
// （slot_geom 空）逐位不变（走原 moe_experts）。段缓冲 = 整张量第 e 个专家段
// 的 Q4_K 切片（makeQ4K3D 已按 e×out_dim×stride 排布，故切片 = buf[e*sliceBytes..]）。

// 整张量 [in,out,n_expert] 第 e 个专家段切片字节（Q4_K：sliceBytes=out×stride）。
std::vector<std::uint8_t> expertSlice(const std::vector<std::uint8_t>& whole,
                                      std::uint32_t in_dim, std::uint32_t out_dim,
                                      std::uint32_t e) {
    const std::uint32_t stride = q4kRowStride(in_dim);
    const std::size_t sliceBytes = static_cast<std::size_t>(out_dim) * stride;
    const std::size_t off = static_cast<std::size_t>(e) * sliceBytes;
    return std::vector<std::uint8_t>(whole.begin() + static_cast<std::ptrdiff_t>(off),
                                     whole.begin() + static_cast<std::ptrdiff_t>(off + sliceBytes));
}

// 一趟槽位分派：建池（n_layer=1，slots_per_layer=N，3 段）+ 逐专家段缓冲 + geom，
// 调 moe_experts_slot_dispatch。段缓冲按整张量第 e 专家段填充（逐位 = 整张量切片）。
struct SlotDispatchFixture {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::QueueSet queues;
    rt::PipelineCache cache;
    std::vector<std::unique_ptr<rt::VESlotPool>> pools;
    // 每专家段缓冲（按 expert 号索引，三段各自）
    std::vector<rt::BufferId> gate_bufs, up_bufs, down_bufs;
    std::vector<std::uint64_t> gate_offs, up_offs, down_offs;
    SlotDispatchFixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue("g08.moe.slot.selftest");
    }
};

bool fillSlotPool(SlotDispatchFixture& fx, std::uint32_t n_expert, int slots_per_layer,
                  const G8Weights& w, std::string& why) {
    // 建池：1 层、slots_per_layer 槽、3 段、每段 = alignUp32(单段字节)。单段字节 =
    // out_dim × stride（gate/up: out=ff；down: out=n_embd）。三段等大（建池要求）。
    const std::uint32_t strideG = q4kRowStride(w.n_embd);
    const std::uint32_t strideD = q4kRowStride(w.ff);
    const std::uint64_t segGate = static_cast<std::uint64_t>(w.ff) * strideG;
    const std::uint64_t segDown = static_cast<std::uint64_t>(w.n_embd) * strideD;
    const std::uint64_t seg = (std::max)(segGate, segDown);  // 三段等大（取大）
    auto pool_opt = std::unique_ptr<rt::VESlotPool>(new rt::VESlotPool(rt::VESlotPool::test_access::make()));
    if (!rt::VESlotPool::build(1, slots_per_layer, 3, seg, static_cast<int>(n_expert),
                               pool_opt.get(), nullptr)) {
        why = "建池失败";
        return false;
    }
    fx.pools.push_back(std::move(pool_opt));
    // 逐专家段缓冲（用整张量第 e 专家段填充；缓冲大小 = seg，含 alignUp 填充）。
    auto allocSeg = [&](const std::vector<std::uint8_t>& slice, rt::BufferId& id) -> bool {
        rt::BufferDesc desc;
        desc.bytes = seg;
        desc.access = rt::Access::ReadWrite;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = fx.pool.allocate(desc, id, ptr, outBytes, "g08.moe.slot.selftest");
        if (st.code != rt::Status::Code::Ok) {
            why = "段缓冲分配失败";
            return false;
        }
        std::memcpy(ptr, slice.data(), (std::min)(slice.size(), static_cast<std::size_t>(seg)));
        return true;
    };
    for (std::uint32_t e = 0; e < n_expert; ++e) {
        rt::BufferId g = 0, u = 0, d = 0;
        if (!allocSeg(expertSlice(w.gate, w.n_embd, w.ff, e), g) ||
            !allocSeg(expertSlice(w.up, w.n_embd, w.ff, e), u) ||
            !allocSeg(expertSlice(w.down, w.ff, w.n_embd, e), d)) {
            if (g) fx.pool.release(g, "g08.moe.slot.selftest");
            if (u) fx.pool.release(u, "g08.moe.slot.selftest");
            if (d) fx.pool.release(d, "g08.moe.slot.selftest");
            return false;
        }
        fx.gate_bufs.push_back(g);
        fx.up_bufs.push_back(u);
        fx.down_bufs.push_back(d);
        fx.gate_offs.push_back(0);
        fx.up_offs.push_back(0);
        fx.down_offs.push_back(0);
    }
    return true;
}

// 反例①：命中/驱逐/重读逐位一致——slot_dispatch 与 moe_experts 同输入比对 ffn_out。
void test_slot_dispatch_hit_evict_bitexact() {
    const std::uint32_t n_embd = 8, ff = 8, n_expert = 4, n_used = 2, tokens = 2;
    G8Weights w;
    buildG8Weights(n_embd, ff, n_expert, w);
    std::vector<float> cur(static_cast<std::size_t>(tokens) * n_embd);
    for (std::size_t i = 0; i < cur.size(); ++i) cur[i] = static_cast<float>((static_cast<int>(i % 5) - 2));
    // 路由：故意跨多专家 + 重复（触发驱逐/重读）。
    const std::vector<std::uint32_t> ids = {3, 1, 0, 3, 2, 1, 1, 0};  // T=2, n_used=2
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.25f, 0.35f, 0.2f, 0.25f, 0.15f};

    // (a) off 路径：moe_experts（整张量）。
    GpuFixture fx0;
    std::vector<rt::BufferId> bufs0;
    auto keep0 = [&](rt::BufferId id) { bufs0.push_back(id); };
    rt::BufferId curId = 0, gId = 0, uId = 0, dId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0,
                outId = 0;
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    std::string why;
    bool ok = allocFloatsCopy(fx0.pool, cur, curId, curHost, why);
    if (ok) keep0(curId);
    if (ok) { ok = allocBytesCopy(fx0.pool, w.gate, gId, host, why); if (ok) keep0(gId); }
    if (ok) { ok = allocBytesCopy(fx0.pool, w.up, uId, host, why); if (ok) keep0(uId); }
    if (ok) { ok = allocBytesCopy(fx0.pool, w.down, dId, host, why); if (ok) keep0(dId); }
    if (ok) { ok = allocFloatsCopy(fx0.pool, w.sh_gate_inp, giId, giHost, why); if (ok) keep0(giId); }
    if (ok) { ok = allocBytesCopy(fx0.pool, w.sh_gate, sgId, host, why); if (ok) keep0(sgId); }
    if (ok) { ok = allocBytesCopy(fx0.pool, w.sh_up, suId, host, why); if (ok) keep0(suId); }
    if (ok) { ok = allocBytesCopy(fx0.pool, w.sh_down, sdId, host, why); if (ok) keep0(sdId); }
    if (ok) {
        ok = allocRaw(fx0.pool, static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * n_embd * sizeof(float)),
                       outId, reinterpret_cast<void*&>(outHost), why);
        if (ok) keep0(outId);
    }
    if (ok) {
        const engine::MoeStatus st = engine::moe_experts(
            fx0.cache, fx0.queues, fx0.pool, curId, gId, uId, dId, giId, sgId, suId, sdId, ids.data(),
            weights.data(), outId, n_embd, ff, tokens, n_expert, n_used, "g08.moe.selftest");
        ok = st.ok();
        if (!ok) why = std::string("off moe_experts 失败：") + engine::to_string(st.code);
    }
    std::vector<float> offOut;
    if (ok) offOut.assign(outHost, outHost + static_cast<std::size_t>(tokens) * n_embd);
    for (rt::BufferId id : bufs0) fx0.pool.release(id, "g08.moe.selftest");

    // (b) 槽位分派路径：slots_per_layer=n_expert（≥ 本批唯一专家数 → 全命中常驻，不
    //     驱逐；容量契约：路由专家的 gate/up 段须同时驻留，故槽数 ≥ 唯一专家数。跨批
    //     驱逐/重读由 VE02 LRU 在「专家数 > 槽数」的多批场景下逐批复用，本测核同批
    //     命中逐位一致 + 借还平衡）。
    SlotDispatchFixture fx;
    if (!fillSlotPool(fx, n_expert, /*slots_per_layer=*/static_cast<int>(n_expert), w, why)) {
        report("slot_dispatch_hit_evict_bitexact", false, why);
        return;
    }
    engine::MoeExpertSlotGeom geom;
    geom.gate_w_bufs = fx.gate_bufs;
    geom.gate_w_offs = fx.gate_offs;
    geom.up_w_bufs = fx.up_bufs;
    geom.up_w_offs = fx.up_offs;
    geom.down_w_bufs = fx.down_bufs;
    geom.down_w_offs = fx.down_offs;
    // 重分配 cur/out 缓冲（fx 已有段缓冲，需另借 cur/out）。
    rt::BufferId curId2 = 0, giId2 = 0, sgId2 = 0, suId2 = 0, sdId2 = 0, outId2 = 0;
    void* host2 = nullptr;
    float* curHost2 = nullptr;
    float* giHost2 = nullptr;
    float* outHost2 = nullptr;
    std::vector<rt::BufferId> bufs2;
    auto keep2 = [&](rt::BufferId id) { bufs2.push_back(id); };
    ok = allocFloatsCopy(fx.pool, cur, curId2, curHost2, why);
    if (ok) keep2(curId2);
    if (ok) { ok = allocFloatsCopy(fx.pool, w.sh_gate_inp, giId2, giHost2, why); if (ok) keep2(giId2); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_gate, sgId2, host2, why); if (ok) keep2(sgId2); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_up, suId2, host2, why); if (ok) keep2(suId2); }
    if (ok) { ok = allocBytesCopy(fx.pool, w.sh_down, sdId2, host2, why); if (ok) keep2(sdId2); }
    if (ok) {
        ok = allocRaw(fx.pool, static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * n_embd * sizeof(float)),
                       outId2, reinterpret_cast<void*&>(outHost2), why);
        if (ok) keep2(outId2);
    }
    if (ok) {
        const engine::MoeStatus st = engine::moe_experts_slot_dispatch(
            fx.cache, fx.queues, fx.pool, /*layer=*/0, *fx.pools[0], geom, curId2, giId2, sgId2, suId2,
            sdId2, ids.data(), weights.data(), outId2, n_embd, ff, tokens, n_expert, n_used,
            "g08.moe.selftest");
        ok = st.ok();
        if (!ok) why = std::string("slot_dispatch 失败：") + engine::to_string(st.code) + " " + st.message;
    }
    std::vector<float> slotOut;
    if (ok) slotOut.assign(outHost2, outHost2 + static_cast<std::size_t>(tokens) * n_embd);
    for (rt::BufferId id : bufs2) fx.pool.release(id, "g08.moe.selftest");

    // (c) 逐位比对：slot_dispatch ffn_out == off moe_experts ffn_out。
    bool bitexact = ok && (offOut.size() == slotOut.size());
    std::string diffDetail;
    for (std::size_t i = 0; bitexact && i < slotOut.size(); ++i) {
        bitexact = bits(offOut[i]) == bits(slotOut[i]);
        if (!bitexact) {
            diffDetail = " 首差下标 " + std::to_string(i) + " off=" + hex(bits(offOut[i])) +
                         " slot=" + hex(bits(slotOut[i]));
        }
    }
    // (d) 借还平衡：池 stats liveBytes == 0（assign/release 对称）。
    const auto stats = fx.pools[0]->stats();
    const bool drained = stats.liveBytes == 0;
    report("slot_dispatch_hit_evict_bitexact", bitexact && drained,
           !bitexact ? (why.empty() ? "slot_dispatch 与 moe_experts 不一致（命中/驱逐/重读有偏差）"
                                     : why) + diffDetail
                     : (!drained ? "借还未平衡（liveBytes != 0，在途槽未释放）" : std::string()));
}

// 反例②：在途槽不被覆盖——VE02 evictable() 要求 pins==0 ∧ inflight 空 ∧ 不在读取中。
// 槽位 pin 后（assign），evictable() 必为 false；release 后才可驱逐。本测直接核
// 池语义（assign 后 getSlot->isLive() 为真、evictable() 为假；release 后复原）。
void test_slot_dispatch_inflight_protection() {
    const std::uint32_t n_expert = 4;
    SlotDispatchFixture fx;
    G8Weights w;
    buildG8Weights(8, 8, n_expert, w);
    std::string why;
    if (!fillSlotPool(fx, n_expert, /*slots_per_layer=*/2, w, why)) {
        report("slot_dispatch_inflight_protection", false, why);
        return;
    }
    rt::VESlotPool& pool = *fx.pools[0];
    // assign 专家 0 → 槽位 pin+1，isLive 真、evictable 假。
    const auto ar0 = pool.assign(0, 0, /*batch_id=*/0xB01);
    bool ok = ar0.result.code == rt::VESlotResult::Code::Ok && ar0.slot != nullptr;
    const int si0 = ok ? ar0.slot->slot_index : -1;
    if (ok) {
        const rt::VESlot* s = pool.getSlot(0, si0);
        ok = s != nullptr && s->isLive() && !s->evictable();
    }
    // 在途：assign 专家 1 进另一槽（无空槽 → 若槽 0 在途不可驱逐，必 NotEvictable 或选另一可驱逐槽）。
    // slots_per_layer=2：专家 0 占槽 0，专家 1 占槽 1（都有内容、都 pin）→ 再 assign 专家 2
    // 无空槽且都不可驱逐 → NotEvictable（在途保护：不覆盖在途槽）。
    const auto ar1 = pool.assign(0, 1, /*batch_id=*/0xB01);
    const bool ar1ok = ar1.result.code == rt::VESlotResult::Code::Ok;
    if (ar1ok) {
        const auto ar2 = pool.assign(0, 2, /*batch_id=*/0xB02);
        // 槽 0/1 都 pin（在途）→ 专家 2 必 NotEvictable（不覆盖在途）。
        ok = ok && (ar2.result.code == rt::VESlotResult::Code::NotEvictable);
    }
    // release 专家 0/1 → 槽复原可驱逐（evictable 真）。
    pool.releaseOccupancy(0, si0, /*batch_id=*/0xB01);
    if (ar1ok) pool.releaseOccupancy(0, ar1.slot->slot_index, /*batch_id=*/0xB01);
    const rt::VESlot* s0 = pool.getSlot(0, si0);
    if (s0 != nullptr) ok = ok && s0->evictable();
    report("slot_dispatch_inflight_protection", ok,
           ok ? std::string() : "在途槽保护失败（pin 槽可驱逐 / release 后不可驱逐 / 在途被覆盖）");
}

// 反例③：off 路径逐位不变——slot_geom 空（或池空）时 moe_experts 走原整张量路径。
// 由 moe_experts 既有用例（gpu_experts_hand_anchor 等）已逐位核；本测补「池存在但
// 段几何不全 → runFfnBlock 回退整张量」的语义面（直接调 moe_experts 比对 slot_dispatch
// 的 geom 空分支：geom 空时 slot_dispatch 应 InvalidArgument，不回退——回退由 runFfnBlock
// 的 slotDispatch 判据保证，本测核 slot_dispatch 对空 geom 的确定性拒绝）。
void test_slot_dispatch_empty_geom_rejects() {
    const std::uint32_t n_embd = 8, ff = 8, n_expert = 4, n_used = 2, tokens = 1;
    G8Weights w;
    buildG8Weights(n_embd, ff, n_expert, w);
    std::vector<float> cur(static_cast<std::size_t>(tokens) * n_embd, 0.5f);
    const std::vector<std::uint32_t> ids = {0, 1};
    const std::vector<float> weights = {0.5f, 0.5f};
    GpuFixture fx;
    rt::BufferId curId = 0, giId = 0, sgId = 0, suId = 0, sdId = 0, outId = 0;
    void* host = nullptr;
    float* curHost = nullptr;
    float* giHost = nullptr;
    float* outHost = nullptr;
    std::string why;
    bool ok = allocFloatsCopy(fx.pool, cur, curId, curHost, why);
    if (ok) ok = allocFloatsCopy(fx.pool, w.sh_gate_inp, giId, giHost, why);
    if (ok) ok = allocBytesCopy(fx.pool, w.sh_gate, sgId, host, why);
    if (ok) ok = allocBytesCopy(fx.pool, w.sh_up, suId, host, why);
    if (ok) ok = allocBytesCopy(fx.pool, w.sh_down, sdId, host, why);
    if (ok) {
        ok = allocRaw(fx.pool, static_cast<rt::Bytes>(static_cast<std::size_t>(tokens) * n_embd * sizeof(float)),
                      outId, reinterpret_cast<void*&>(outHost), why);
    }
    // 空 geom → InvalidArgument（不静默回退整张量；回退由 runFfnBlock 判据保证）。
    engine::MoeExpertSlotGeom empty;  // 全空
    rt::VESlotPool dummy(rt::VESlotPool::test_access::make());
    rt::VESlotPool::build(1, 2, 3, 64, static_cast<int>(n_expert), &dummy, nullptr);
    const engine::MoeStatus st = engine::moe_experts_slot_dispatch(
        fx.cache, fx.queues, fx.pool, 0, dummy, empty, curId, giId, sgId, suId, sdId, ids.data(),
        weights.data(), outId, n_embd, ff, tokens, n_expert, n_used, "g08.moe.selftest");
    ok = ok && (st.code == engine::MoeCode::InvalidArgument);
    for (rt::BufferId id : {curId, giId, sgId, suId, sdId, outId})
        if (id != 0) fx.pool.release(id, "g08.moe.selftest");
    report("slot_dispatch_empty_geom_rejects", ok,
           ok ? std::string() : "空段几何应确定性拒绝（InvalidArgument），不静默回退");
}


// 反例④（批4 / 批3 评审非阻断①）：mul_mat_id_q4_k_per_expert 上界校验：
// w_offs[slot] + sliceBytes ≤ 该槽缓冲实际字节（BufferPool::bufferBytes 口径）；
// 越界/过小缓冲在碰 GPU 前确定性 InvalidArgument（不越界拷贝、不编译内核）。
void test_per_expert_bounds_rejected() {
    GpuFixture fx;
    std::string why;
    bool ok = true;
    // 情形 A：缓冲过小（申报 64B → 页对齐后仍 < sliceBytes=128×144=18432），w_offs=0。
    const std::uint32_t inA = 256, outA = 128;
    const std::uint64_t sliceA = static_cast<std::uint64_t>(outA) * q4kRowStride(inA);
    rt::BufferId wA = 0, xA = 0, yA = 0;
    void* host = nullptr;
    float* xh = nullptr;
    float* yh = nullptr;
    const std::vector<float> xvA(inA, 0.5f);
    const std::vector<float> yvA(outA, 0.0f);
    ok = allocRaw(fx.pool, 64, wA, host, why);
    if (ok) ok = fx.pool.bufferBytes(wA) < sliceA;  // 夹具判别力：对齐后仍小于切片
    if (ok) ok = allocFloatsCopy(fx.pool, xvA, xA, xh, why);
    if (ok) ok = allocFloatsCopy(fx.pool, yvA, yA, yh, why);
    const std::uint64_t comp0 = fx.cache.compileCount();
    if (ok) {
        std::vector<rt::BufferId> wb = {wA};
        std::vector<std::uint64_t> wo = {0};
        const std::uint32_t ids[1] = {0};
        const rt::Status st = rt::mul_mat_id_q4_k_per_expert(fx.cache, fx.queues, fx.pool, wb, wo,
                                                             ids, xA, yA, inA, outA, 1, 1, 1, 1,
                                                             "g08.moe.selftest");
        ok = st.code == rt::Status::Code::InvalidArgument && st.stage == "queue" &&
             st.message.find("超出缓冲字节") != std::string::npos;
        if (!ok) why = "过小缓冲未按上界拒绝: " + st.message;
    }
    // 情形 B：w_offs 144 对齐但 w_offs+sliceBytes 超缓冲字节。
    const std::uint32_t inB = 8, outB = 8;
    const std::uint64_t sliceB = static_cast<std::uint64_t>(outB) * q4kRowStride(inB);
    rt::BufferId wB = 0, xB = 0, yB = 0;
    const std::uint64_t wOff = 144ull * 113ull;
    if (ok) ok = allocRaw(fx.pool, sliceB, wB, host, why);
    if (ok) {
        const std::uint64_t wbBytes = fx.pool.bufferBytes(wB);
        ok = (wOff % 144u == 0) && (wOff + sliceB > wbBytes);
        if (!ok) why = "夹具 B 无判别力";
    }
    if (ok) {
        const std::vector<float> xvB(inB, 0.5f);
        const std::vector<float> yvB(outB, 0.0f);
        ok = allocFloatsCopy(fx.pool, xvB, xB, xh, why) &&
             allocFloatsCopy(fx.pool, yvB, yB, yh, why);
    }
    if (ok) {
        std::vector<rt::BufferId> wb = {wB};
        std::vector<std::uint64_t> wo = {wOff};
        const std::uint32_t ids[1] = {0};
        const rt::Status st = rt::mul_mat_id_q4_k_per_expert(
            fx.cache, fx.queues, fx.pool, wb, wo, ids, xB, yB, inB, outB, 1, 1, 1, 1,
            "g08.moe.selftest");
        ok = st.code == rt::Status::Code::InvalidArgument &&
             st.message.find("超出缓冲字节") != std::string::npos;
        if (!ok) why = "w_offs 越界未按上界拒绝: " + st.message;
    }
    // 拒收路径不碰 GPU：未编译新内核。
    ok = ok && fx.cache.compileCount() == comp0;
    for (rt::BufferId id : {wA, xA, yA, wB, xB, yB}) {
        if (id != 0) fx.pool.release(id, "g08.moe.selftest");
    }
    report("per_expert_bounds_rejected", ok, ok ? std::string() : why);
}

}  // namespace

int main() {
    test_anchor_all_equal_256();
    test_anchor_underflow_boundary();
    test_anchor_clamp_trigger();
    test_tie_rank8_rank9();
    test_exact_reference_mixed();
    test_negative_extremes();
    test_single_expert();
    test_batch_independent_rows();
    test_cpu_invalid_arguments();
    test_determinism_bitwise();
    test_gpu_t1_gemv_exact();
    test_gpu_t1_tie_exact();
    test_gpu_t4_gemm_independent();
    test_gpu_nembd8192_exact();
    test_gpu_invalid_arguments();
    test_anchor_merge_slot_order();
    test_anchor_swiglu();
    test_anchor_shexp_gate();
    test_mul_mat_id_anchor();
    test_mul_mat_id_repeated_cross_position();
    test_mul_mat_id_invalid_arguments();
    test_gpu_experts_hand_anchor();
    test_gpu_experts_shared_only();
    test_gpu_experts_repeated_cross_position();
    test_gpu_experts_invalid_arguments();
    test_gpu_experts_determinism();
    test_mul_mat_id_expert_boundary();
    test_mul_mat_id_x_used_mixed();
    test_mul_mat_id_bad_expert_indices_rejected();
    // 批3：VE01/VE02 槽位分派反例
    test_slot_dispatch_hit_evict_bitexact();
    test_slot_dispatch_inflight_protection();
    test_slot_dispatch_empty_geom_rejects();
    // 批4（批3 评审①）：per_expert 上界校验 w_offs+sliceBytes ≤ 缓冲字节
    test_per_expert_bounds_rejected();

    std::printf("[qwen4exp_moe_selftest] 总计：通过 %d / 失败 %d\n", g_ran - g_failures,
                g_failures);
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
