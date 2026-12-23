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
// 用例清单（15 条）：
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
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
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

    std::printf("[qwen4exp_moe_selftest] 总计：通过 %d / 失败 %d\n", g_ran - g_failures,
                g_failures);
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
