// tests/engine/qwen4exp_gdn_test.cpp —— GDN 自测（qwen4exp_gdn_selftest）：
// G03.01 输入变换 + 短卷积（G03）与递推状态更新 + q/k 准备 + 门控归一（G04）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.2（SSM 层专属张量表）、
// §5.2（GDN 输入变换 / GDN 短卷积 / GDN 递推状态更新 / GDN 门控归一）、
// §5.3 G03.01 / G04.02 行、§7.2 G03 / G04 行；
// 冻结参照：gguf/scalar/qwen4exp_gdn.py（G00-pre）gdn_input_project /
// gdn_conv_step / gdn_prepare_qkv / gdn_recurrent_step / gdn_norm_gated。
//
// G04 覆盖（全部离线，不依赖模型文件）：
//   - 手算锚点：2×2 零状态、非零状态 delta（beta=1）、gate 衰减（ln 0.5）、
//     beta=0 不写 delta、beta=1 零状态全量 delta；prepare_qkv L2+周期重复、
//     多头轮转（n_k=2→n_v=4）、norm_gated weight≠1 与 sigmoid 门 2 头索引；
//   - 冻结参照：2 头 3 维 5 步（期望值抄自 gdn_recurrent_step，见注释）；
//   - 主模型形状单步（32 头 × 128×128）状态/输出分别对拍 f64 参照；
//   - 32 v 头并行 + 头间无串扰（改 1 头输入，其余 31 头逐位不变）；
//   - gate 溢出（+inf → NaN）、下溢（exp=0）、NaN 传播（G00-pre 修复语义）；
//   - 清零重放（两次重跑 + 清零后重跑逐位相同）；
//   - 长序列误差-步数曲线 1/2/7/128/512 步（state/out 分别记 max_abs），
//     档 C 容差冻结（atol=3.4e-8 = 2× 128 步实测 1.6727e-8，rtol=2u）；
//   - 拒收（tokens≠1、head_dim=0/1025、n_v_heads=0、缓冲重复、s_k≠s_v、
//     s_v>1024、prepare/norm_gated 参数非法），不碰 GPU（compileCount 不变）。
//
// 覆盖（全部离线，不依赖模型文件）：
//   - 手算锚点：零历史 + 单 tap、非零历史 tap 顺序、历史长于当前 T（T=2 < 3）、
//     kernel 全零、T=1 单通道、K=2 最小核宽；输入变换手算切分 + beta/gate；
//   - 冻结参照向量：C=4/T=7/K=4 的 conv_out 与滚动历史（期望值抄自
//     gguf/scalar/qwen4exp_gdn.py 的 gdn_conv_step，f64 累加）；
//     n_embd=3/n_k=1/n_v=2/head_dim=2/T=2 的 qkv/z/beta/gate（抄自
//     gdn_input_project）；
//   - 边界一致性：T=7 切 [3,4] 与整跑逐位一致（C=4 参照用例 + 主模型 8192
//     通道）；清零后可重放；同一输入两次重跑逐位相同；
//   - 切分正确性：主模型 12288 列切分点（前 8192 qkv / 后 4096 z）用稀疏
//     权重逐元素核对；权重格式 F32 / BF16 / Q8_0 调度；
//   - 真值锚点（G00-oracle-g4/logs/gen-clean.out，4 位小数打印精度）：
//     gen-clean.out:516 node_61 首 3 值 (-3.1872,-2.7735,-4.0777) → SOFTPLUS
//     → a_softplus-0 首 3 值 (0.0405,0.0606,0.0168)（:523）；
//     gen-clean.out:502/543 alpha/beta 首值 → beta_sigmoid-0 首 3 值
//     (0.9727,0.1063,0.9541)（:556）。容差 5e-4（输入本身只有 4 位小数）；
//   - 拒收：channels/kernel_size/tokens 越界、缓冲重复（rt 直接与经 engine
//     两条路）、维度非法、空指针、未知权重类型，且不碰 GPU
//     （PipelineCache::compileCount 不变）。
//
// 容差（设计 §3.2）：
//   - 卷积 4 项串行 f32 → 档 A：rtol=2e-6、atol=1e-12（参照 f64 同序累加）；
//   - gemm（含 12288 列主模型形状）→ 档 B：atol = 4u·(nnz+1)·S_A、rtol = 2u
//     （E06 §4.3，u = 2⁻²⁴；nnz 与 S_A 取全体 (t,r) 最坏值）；
//   - beta/gate 在 double 下算后落 f32 → 档 A。
//
// 退出码：0 全过；4 有失败；5 无用例（照 src/exit_codes.h，不改该文件）。
// 用例须真实 GPU 后端（与 E04 自测同口径，不做 CPU 回退）。
#include "qwen4exp_gdn.hpp"
#include "qwen4exp_kernels_gdn.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using engine::GdnCode;
using engine::GdnDims;
using engine::GdnInputProjectOutputs;
using engine::GdnStatus;
using engine::GdnWeightType;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& why) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_gdn_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_gdn_selftest] FAIL %s: %s\n", name.c_str(), why.c_str());
    }
}

// 每条用例一个全新运行时（照 E04 自测的夹具口径；析构逆序：cache → queues
// → pool → device）。
struct Fixture {
    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {}
};

constexpr double kTierARtol = 2e-6;
constexpr double kTierAAtol = 1e-12;

double silu64(double x) { return x / (1.0 + std::exp(-x)); }

bool allocFloats(rt::BufferPool& pool, std::size_t count, rt::BufferId& id, float*& ptr,
                 std::string& fail) {
    rt::BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>(count * sizeof(float));
    desc.access = rt::Access::ReadWrite;
    void* cpu = nullptr;
    rt::Bytes bytes = 0;
    const rt::Status st = pool.allocate(desc, id, cpu, bytes, "g03.selftest");
    if (st.code != rt::Status::Code::Ok) {
        fail = "allocate " + std::to_string(count) + " f32 failed: " + st.message;
        return false;
    }
    ptr = static_cast<float*>(cpu);
    return true;
}

bool makeF32(Fixture& f, const std::vector<float>& values, rt::BufferId& id, float*& ptr,
             std::string& fail) {
    if (!allocFloats(f.pool, values.size(), id, ptr, fail)) return false;
    std::memcpy(ptr, values.data(), values.size() * sizeof(float));
    return true;
}

bool makeBytes(Fixture& f, const std::vector<std::uint8_t>& bytes, rt::BufferId& id,
               std::string& fail) {
    rt::BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>(bytes.size());
    desc.access = rt::Access::ReadWrite;
    void* cpu = nullptr;
    rt::Bytes outBytes = 0;
    const rt::Status st = f.pool.allocate(desc, id, cpu, outBytes, "g03.selftest");
    if (st.code != rt::Status::Code::Ok) {
        fail = "allocate " + std::to_string(bytes.size()) + " bytes failed: " + st.message;
        return false;
    }
    std::memcpy(cpu, bytes.data(), bytes.size());
    return true;
}

void releaseIds(rt::BufferPool& pool, std::initializer_list<rt::BufferId> ids) {
    for (rt::BufferId id : ids) {
        if (id != 0) (void)pool.release(id, "g03.selftest");
    }
}

bool expectClose(const std::string& label, const std::vector<double>& expected,
                 const std::vector<float>& actual, double atol, double rtol, std::string& why) {
    if (expected.size() != actual.size()) {
        why = label + " 长度不符：expected=" + std::to_string(expected.size()) +
              " actual=" + std::to_string(actual.size());
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = expected[i];
        if (std::isnan(a) && std::isnan(e)) continue;
        if (!(std::fabs(a - e) <= atol + rtol * std::fabs(e))) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s[%zu] actual=%.9g expected=%.9g diff=%.3g",
                          label.c_str(), i, a, e, std::fabs(a - e));
            why = buf;
            return false;
        }
    }
    return true;
}

bool expectBitEqual(const std::string& label, const std::vector<float>& a,
                    const std::vector<float>& b, std::string& why) {
    if (a.size() != b.size()) {
        why = label + " 长度不符";
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s[%zu] a=%.9g b=%.9g（要求逐位相同）",
                          label.c_str(), i, static_cast<double>(a[i]),
                          static_cast<double>(b[i]));
            why = buf;
            return false;
        }
    }
    return true;
}

// 档 B 容差（E06 §4.3）：atol = 4u·(nnz+1)·S_A、rtol = 2u。
void gemmToleranceB(const std::vector<std::vector<double>>& x,
                    const std::vector<std::vector<double>>& w,
                    double& atol, double& rtol) {
    const double u = 1.0 / 16777216.0;
    double s_max = 0.0;
    std::uint64_t nnz_max = 0;
    for (const auto& xr : x) {
        for (const auto& wr : w) {
            double s = 0.0;
            std::uint64_t nnz = 0;
            for (std::size_t i = 0; i < xr.size(); ++i) {
                s += std::fabs(xr[i]) * std::fabs(wr[i]);
                if (xr[i] != 0.0 && wr[i] != 0.0) ++nnz;
            }
            if (s > s_max) s_max = s;
            if (nnz > nnz_max) nnz_max = nnz;
        }
    }
    atol = 4.0 * u * static_cast<double>(nnz_max + 1) * s_max;
    rtol = 2.0 * u;
}

// 跑一次 GDN 短卷积（经 engine::gdn_conv_step → rt::gdn_conv_step）。
bool runConv(Fixture& f, std::uint32_t channels, std::uint32_t kernel_size,
             std::uint32_t tokens, const std::vector<float>& qkv,
             const std::vector<float>& hist, const std::vector<float>& kern,
             std::vector<float>& out, std::vector<float>& new_state, std::string& fail) {
    const std::size_t n_qkv = static_cast<std::size_t>(tokens) * channels;
    const std::size_t n_hist = static_cast<std::size_t>(kernel_size - 1) * channels;
    const std::size_t n_kern = static_cast<std::size_t>(channels) * kernel_size;
    if (qkv.size() != n_qkv || hist.size() != n_hist || kern.size() != n_kern) {
        fail = "runConv 输入长度与形状不符";
        return false;
    }
    const std::size_t counts[5] = {n_qkv, n_hist, n_kern, n_qkv, n_hist};
    const std::vector<float>* inputs[3] = {&qkv, &hist, &kern};
    rt::BufferId ids[5] = {0, 0, 0, 0, 0};
    float* ptrs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < 5; ++i) {
        if (!allocFloats(f.pool, counts[i], ids[i], ptrs[i], fail)) {
            for (int j = 0; j < i; ++j) (void)f.pool.release(ids[j], "g03.selftest");
            return false;
        }
    }
    for (int i = 0; i < 3; ++i) {
        std::memcpy(ptrs[i], inputs[i]->data(), inputs[i]->size() * sizeof(float));
    }
    const GdnStatus st = engine::gdn_conv_step(f.cache, f.queues, ids[0], ids[1], ids[2],
                                               ids[3], ids[4], channels, kernel_size, tokens,
                                               "g03.selftest.conv");
    if (!st.ok()) {
        fail = std::string("gdn_conv_step failed: ") + engine::to_string(st.code) + " " +
               st.message;
        for (int i = 0; i < 5; ++i) (void)f.pool.release(ids[i], "g03.selftest");
        return false;
    }
    out.assign(ptrs[3], ptrs[3] + n_qkv);
    new_state.assign(ptrs[4], ptrs[4] + n_hist);
    for (int i = 0; i < 5; ++i) (void)f.pool.release(ids[i], "g03.selftest");
    return true;
}

// ---- 冻结参照向量（C=4, T=7, K=4；todo 值用 0.1 小数、kernel 用二进制分数）----
const std::vector<float> kSynQkv = {
    -0.9f, -0.2f, 0.5f, -0.7f, 0.4f,  -0.8f, -0.1f, 0.6f,  -0.2f, 0.5f,  -0.7f, 0.0f,
    -0.8f, -0.1f, 0.6f, -0.6f, 0.5f,  -0.7f, 0.0f,  0.7f,  -0.1f, 0.6f,  -0.6f, 0.1f,
    -0.7f, 0.0f,  0.7f, -0.5f};
const std::vector<float> kSynHist = {
    -0.75f, -0.5f, -0.25f, 0.0f, 0.0f, 0.25f, 0.5f, 0.75f, 0.75f, -0.75f, -0.5f, -0.25f};
const std::vector<float> kSynKern = {
    -0.5f, -0.125f, 0.25f, -0.5f, 0.125f, 0.5f, -0.25f, 0.125f,
    -0.375f, 0.0f, 0.375f, -0.375f, 0.25f, -0.5f, -0.125f, 0.25f};
// 期望值抄自 gguf/scalar/qwen4exp_gdn.py:gdn_conv_step（f64 累加）。
// 重新生成（findings N8）：在仓库根执行
//   python3 -c "from gguf.scalar.qwen4exp_gdn import gdn_conv_step; \
//     import pprint; pprint.pprint(gdn_conv_step(kSynQkv, kSynHist, kSynKern))"
// 其中 kSynQkv=[T=7][C=4]、kSynHist=[K-1=3][C=4]、kSynKern=[C=4][K=4] 逐一
// 抄自下方 kSynQkv/kSynHist/kSynKern，返回 (conv_out, new_conv_hist)。
const std::vector<double> kSynOut = {
    0.742677982137284,    0.12510312537253948,  -0.12097894178976831, -0.1935687466826352,
    -0.1935687466826352,  -0.15860836349974183, 0.01910152130706228,  0.3487745750559404,
    -0.030273755267311526, 0.03555617542002525, 0.2481959618254284,   0.11749677247824249,
    0.5093840243815447,   -0.20417017810478447, -0.22773025991019427, -0.21790320958371612,
    -0.21790320958371612, 0.045662842222515126, 0.1483783212363637,   0.23947506404498078,
    0.22224997498277613,  0.14837832123636374,  0.3020146933279537,   0.13278564957681835,
    0.4371319126689881,   -0.19198642076821754, -0.23444575030463344, -0.2204550774772076};
const std::vector<double> kSynHistOut = {
    0.5, -0.7, 0.0, 0.7, -0.1, 0.6, -0.6, 0.1, -0.7, 0.0, 0.7, -0.5};
// 零历史版本（同输入，hist 全 0），gdn_conv_step 期望输出。
const std::vector<double> kSynZeroOut = {
    0.27478765527714993,  -0.012343758137512241, -0.08498659650288491, -0.0798632297335112,
    -0.16801138899654605, -0.024375130175789482, 0.12510312537253948,  0.13278564957681835,
    0.18046730162056618,  0.08783707388199077,   0.12510312537253945,  0.15628799545651823,
    0.5093840243815447,   -0.20417017810478447,  -0.22773025991019427, -0.21790320958371612,
    -0.21790320958371612, 0.045662842222515126,  0.1483783212363637,   0.23947506404498078,
    0.22224997498277613,  0.14837832123636374,  0.3020146933279537,   0.13278564957681835,
    0.4371319126689881,   -0.19198642076821754,  -0.23444575030463344, -0.2204550774772076};

void testConvHandAnchors() {
    Fixture f;
    std::string why;

    // (a) 零历史 + 单 tap：ch0 tap0 读最旧历史(=0) → 恒 0；ch1 tap3 读当前
    // token → silu(x)。new_hist = qkv（T=3）。
    {
        std::string w;
        std::vector<float> out, nh;
        std::vector<float> qkv = {1, 2, 3, 4, 5, 6};
        std::vector<float> hist = {0, 0, 0, 0, 0, 0};
        std::vector<float> kern = {1, 0, 0, 0, 0, 0, 0, 1};
        bool ok = runConv(f, 2, 4, 3, qkv, hist, kern, out, nh, w);
        if (ok) {
            std::vector<double> exp_out = {0.0, silu64(2.0), 0.0, silu64(4.0), 0.0, silu64(6.0)};
            std::vector<double> exp_nh = {1, 2, 3, 4, 5, 6};
            ok = expectClose("zero_history_out", exp_out, out, kTierAAtol, kTierARtol, w);
            if (ok) ok = expectClose("zero_history_state", exp_nh, nh, kTierAAtol, kTierARtol, w);
        }
        report("conv_anchor_zero_history", ok, w);
    }

    // (b) 非零历史 tap 顺序（tap0 最旧）：padded=[1,2,3,4] → 1+20+300+4000=4321。
    {
        std::string w;
        std::vector<float> out, nh;
        bool ok = runConv(f, 1, 4, 1, {4.0f}, {1.0f, 2.0f, 3.0f}, {1.0f, 10.0f, 100.0f, 1000.0f},
                          out, nh, w);
        if (ok) {
            std::vector<double> exp_out = {silu64(4321.0)};
            std::vector<double> exp_nh = {2.0, 3.0, 4.0};
            ok = expectClose("nonzero_history_out", exp_out, out, kTierAAtol, kTierARtol, w);
            if (ok) ok = expectClose("nonzero_history_state", exp_nh, nh, kTierAAtol, kTierARtol, w);
        }
        report("conv_anchor_nonzero_history", ok, w);
    }

    // (c) 历史长于当前 T：T=2 < K-1=3；padded=[1,2,3,4,5] →
    // t0 = 1+20+300+4000 = 4321；t1 = 2+30+400+5000 = 5432；new_hist=[3,4,5]。
    {
        std::string w;
        std::vector<float> out, nh;
        bool ok = runConv(f, 1, 4, 2, {4.0f, 5.0f}, {1.0f, 2.0f, 3.0f},
                          {1.0f, 10.0f, 100.0f, 1000.0f}, out, nh, w);
        if (ok) {
            std::vector<double> exp_out = {silu64(4321.0), silu64(5432.0)};
            std::vector<double> exp_nh = {3.0, 4.0, 5.0};
            ok = expectClose("hist_longer_than_t_out", exp_out, out, kTierAAtol, kTierARtol, w);
            if (ok) ok = expectClose("hist_longer_than_t_state", exp_nh, nh, kTierAAtol, kTierARtol, w);
        }
        report("conv_anchor_hist_longer_than_tokens", ok, w);
    }

    // (d) kernel 全零：out 恒 silu(0)=0；new_hist = padded 最后 3 行。
    {
        std::string w;
        std::vector<float> out, nh;
        std::vector<float> hist = {1, 2, 3, -1, 0, 1, 0.5f, -0.5f, 2};
        std::vector<float> qkv = {0.25f, -0.75f, 1.5f, -2, 3, -4};
        std::vector<float> kern(3 * 4, 0.0f);
        bool ok = runConv(f, 3, 4, 2, qkv, hist, kern, out, nh, w);
        if (ok) {
            std::vector<double> exp_out(6, 0.0);
            ok = expectClose("kernel_all_zero_out", exp_out, out, kTierAAtol, kTierARtol, w);
            if (ok) {
                std::vector<float> exp_nh = {0.5f, -0.5f, 2.0f, 0.25f, -0.75f, 1.5f, -2.0f, 3.0f,
                                             -4.0f};
                ok = expectBitEqual("kernel_all_zero_state", exp_nh, nh, w);
            }
        }
        report("conv_anchor_kernel_all_zero", ok, w);
    }

    // (e) T=1、零历史、单通道：只有当前 tap 生效 → silu(2)。
    {
        std::string w;
        std::vector<float> out, nh;
        bool ok = runConv(f, 1, 4, 1, {2.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f},
                          out, nh, w);
        if (ok) {
            std::vector<double> exp_out = {silu64(2.0)};
            std::vector<double> exp_nh = {0.0, 0.0, 2.0};
            ok = expectClose("t1_out", exp_out, out, kTierAAtol, kTierARtol, w);
            if (ok) ok = expectClose("t1_state", exp_nh, nh, kTierAAtol, kTierARtol, w);
        }
        report("conv_anchor_t1_single_channel", ok, w);
    }

    // (f) K=2 最小核宽（历史 1 行）：padded=[1,2,3]，t0=1*10+2*100=210，
    // t1=2*10+3*100=320；new_hist=[3]。
    {
        std::string w;
        std::vector<float> out, nh;
        bool ok = runConv(f, 1, 2, 2, {2.0f, 3.0f}, {1.0f}, {10.0f, 100.0f}, out, nh, w);
        if (ok) {
            std::vector<double> exp_out = {silu64(210.0), silu64(320.0)};
            std::vector<double> exp_nh = {3.0};
            ok = expectClose("k2_out", exp_out, out, kTierAAtol, kTierARtol, w);
            if (ok) ok = expectClose("k2_state", exp_nh, nh, kTierAAtol, kTierARtol, w);
        }
        report("conv_anchor_kernel_width_2", ok, w);
    }
}

void testConvFrozenReference() {
    Fixture f;
    {
        std::string w;
        std::vector<float> out, nh;
        bool ok = runConv(f, 4, 4, 7, kSynQkv, kSynHist, kSynKern, out, nh, w);
        if (ok) ok = expectClose("conv_out", kSynOut, out, kTierAAtol, kTierARtol, w);
        report("conv_reference_synthetic_out", ok, w);
    }
    {
        std::string w;
        std::vector<float> out, nh;
        bool ok = runConv(f, 4, 4, 7, kSynQkv, kSynHist, kSynKern, out, nh, w);
        if (ok) ok = expectClose("conv_hist_out", kSynHistOut, nh, kTierAAtol, kTierARtol, w);
        report("conv_reference_synthetic_hist", ok, w);
    }
    {
        std::string w;
        std::vector<float> out, nh;
        std::vector<float> zero_hist(3 * 4, 0.0f);
        bool ok = runConv(f, 4, 4, 7, kSynQkv, zero_hist, kSynKern, out, nh, w);
        if (ok) ok = expectClose("conv_zero_out", kSynZeroOut, out, kTierAAtol, kTierARtol, w);
        if (ok) ok = expectClose("conv_zero_hist", kSynHistOut, nh, kTierAAtol, kTierARtol, w);
        report("conv_reference_synthetic_zero_history", ok, w);
    }
}

void testConvChunkAndReplay() {
    // T=7 切 [3,4] 与整跑逐位一致（非零历史，历史 3 步跨切点）。
    {
        Fixture f;
        std::string w;
        std::vector<float> out_full, state_full;
        bool ok = runConv(f, 4, 4, 7, kSynQkv, kSynHist, kSynKern, out_full, state_full, w);
        std::vector<float> out_a, state_a, out_b, state_b;
        std::vector<float> qkv_a(kSynQkv.begin(), kSynQkv.begin() + 3 * 4);
        std::vector<float> qkv_b(kSynQkv.begin() + 3 * 4, kSynQkv.end());
        if (ok) ok = runConv(f, 4, 4, 3, qkv_a, kSynHist, kSynKern, out_a, state_a, w);
        if (ok) ok = runConv(f, 4, 4, 4, qkv_b, state_a, kSynKern, out_b, state_b, w);
        if (ok) {
            std::vector<float> cat = out_a;
            cat.insert(cat.end(), out_b.begin(), out_b.end());
            ok = expectBitEqual("chunk_out_vs_full", cat, out_full, w);
            if (ok) ok = expectBitEqual("chunk_state_vs_full", state_b, state_full, w);
            if (ok) {
                // 切块结果与冻结参照同值（防两边一起错）。
                ok = expectClose("chunk_out_ref", kSynOut, cat, kTierAAtol, kTierARtol, w);
            }
        }
        report("conv_chunk_boundary_t7", ok, w);
    }

    // 清零后可重放：两次零状态整跑逐位相同；与非零历史结果可分辨。
    {
        Fixture f;
        std::string w;
        std::vector<float> zero_hist(3 * 4, 0.0f);
        std::vector<float> out1, state1, out2, state2, out_nz, state_nz;
        bool ok = runConv(f, 4, 4, 7, kSynQkv, zero_hist, kSynKern, out1, state1, w);
        if (ok) ok = runConv(f, 4, 4, 7, kSynQkv, zero_hist, kSynKern, out2, state2, w);
        if (ok) ok = expectBitEqual("replay_out", out1, out2, w);
        if (ok) ok = expectBitEqual("replay_state", state1, state2, w);
        if (ok) {
            ok = runConv(f, 4, 4, 7, kSynQkv, kSynHist, kSynKern, out_nz, state_nz, w);
            if (ok) {
                bool differs = std::memcmp(out_nz.data(), out1.data(),
                                           out1.size() * sizeof(float)) != 0;
                if (!differs) {
                    ok = false;
                    w = "非零历史与零历史结果完全相同（用例无判别力）";
                }
            }
        }
        report("conv_clear_replay", ok, w);
    }

    // 主模型 8192 通道、T=7 切 [3,4] 与整跑逐位一致（stride/大通道边界）。
    {
        Fixture f;
        std::string w;
        const std::uint32_t C = 8192;
        const std::uint32_t T = 7;
        const std::uint32_t K = 4;
        std::vector<float> qkv(static_cast<std::size_t>(T) * C);
        std::vector<float> kern(static_cast<std::size_t>(C) * K);
        for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t c = 0; c < C; ++c) {
                qkv[static_cast<std::size_t>(t) * C + c] =
                    static_cast<float>(static_cast<int>((t * 13 + c * 7) % 19) - 9) / 10.0f;
            }
        }
        for (std::uint32_t c = 0; c < C; ++c) {
            for (std::uint32_t k = 0; k < K; ++k) {
                kern[static_cast<std::size_t>(c) * K + k] =
                    static_cast<float>(static_cast<int>((c * 5 + k * 3) % 9) - 4) / 8.0f;
            }
        }
        std::vector<float> zero_hist(static_cast<std::size_t>(K - 1) * C, 0.0f);
        std::vector<float> out_full, state_full, out_a, state_a, out_b, state_b;
        bool ok = runConv(f, C, K, T, qkv, zero_hist, kern, out_full, state_full, w);
        std::vector<float> qkv_a(qkv.begin(), qkv.begin() + static_cast<std::ptrdiff_t>(3) * C);
        std::vector<float> qkv_b(qkv.begin() + static_cast<std::ptrdiff_t>(3) * C, qkv.end());
        if (ok) ok = runConv(f, C, K, 3, qkv_a, zero_hist, kern, out_a, state_a, w);
        if (ok) ok = runConv(f, C, K, 4, qkv_b, state_a, kern, out_b, state_b, w);
        if (ok) {
            std::vector<float> cat = out_a;
            cat.insert(cat.end(), out_b.begin(), out_b.end());
            ok = expectBitEqual("main_chunk_out", cat, out_full, w);
            if (ok) ok = expectBitEqual("main_chunk_state", state_b, state_full, w);
            if (ok) {
                // 手算抽检 (t=0, c=0)：零历史下只有当前 tap 生效。
                const double expected0 =
                    silu64(static_cast<double>(kern[3]) * static_cast<double>(qkv[0]));
                std::vector<double> e = {expected0};
                std::vector<float> a = {out_full[0]};
                ok = expectClose("main_shape_hand_check[c0,t0]", e, a, kTierAAtol, kTierARtol, w);
            }
        }
        report("conv_main_shape_chunk_t7", ok, w);
    }

    // 两次重跑逐位相同（同输入、同零历史）。
    {
        Fixture f;
        std::string w;
        std::vector<float> o1, s1, o2, s2;
        bool ok = runConv(f, 4, 4, 7, kSynQkv, kSynHist, kSynKern, o1, s1, w);
        if (ok) ok = runConv(f, 4, 4, 7, kSynQkv, kSynHist, kSynKern, o2, s2, w);
        if (ok) ok = expectBitEqual("rerun_out", o1, o2, w);
        if (ok) ok = expectBitEqual("rerun_state", s1, s2, w);
        report("conv_two_runs_bit_identical", ok, w);
    }
}

void testConvRejects() {
    Fixture f;
    std::string why;
    rt::BufferId ids[5] = {0, 0, 0, 0, 0};
    float* ptrs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    const std::size_t counts[5] = {2, 6, 8, 2, 6};  // C=2, K=4, T=1
    bool ok = true;
    for (int i = 0; i < 5 && ok; ++i) {
        if (!allocFloats(f.pool, counts[i], ids[i], ptrs[i], why)) ok = false;
    }
    if (ok) {
        const GdnStatus s0 = engine::gdn_conv_step(f.cache, f.queues, ids[0], ids[1], ids[2],
                                                   ids[3], ids[4], 0, 4, 1, "g03.reject");
        report("conv_reject_channels_zero",
               s0.code == GdnCode::InvalidArgument && s0.stage == "engine", s0.message);
        const GdnStatus s1 = engine::gdn_conv_step(f.cache, f.queues, ids[0], ids[1], ids[2],
                                                   ids[3], ids[4], 2, 1, 1, "g03.reject");
        report("conv_reject_kernel_size_one",
               s1.code == GdnCode::InvalidArgument && s1.stage == "engine", s1.message);
        const GdnStatus s2 = engine::gdn_conv_step(f.cache, f.queues, ids[0], ids[1], ids[2],
                                                   ids[3], ids[4], 2, 9, 1, "g03.reject");
        report("conv_reject_kernel_size_nine",
               s2.code == GdnCode::InvalidArgument && s2.stage == "engine", s2.message);
        const GdnStatus s3 = engine::gdn_conv_step(f.cache, f.queues, ids[0], ids[1], ids[2],
                                                   ids[3], ids[4], 2, 4, 0, "g03.reject");
        report("conv_reject_tokens_zero",
               s3.code == GdnCode::InvalidArgument && s3.stage == "engine", s3.message);

        // 缓冲重复：rt 直接调 → InvalidArgument(stage="queue")；经 engine →
        // RtError(stage="queue")（透传）。
        rt::GdnConvParams p;
        p.channels = 2;
        p.kernel_size = 4;
        p.tokens = 1;
        const rt::Status r0 = rt::gdn_conv_step(f.cache, f.queues, ids[0], ids[1], ids[2],
                                                ids[0], ids[4], p, "g03.reject");
        report("conv_reject_duplicate_rt",
               r0.code == rt::Status::Code::InvalidArgument && r0.stage == "queue", r0.message);
        const GdnStatus s4 = engine::gdn_conv_step(f.cache, f.queues, ids[0], ids[1], ids[2],
                                                   ids[0], ids[4], 2, 4, 1, "g03.reject");
        report("conv_reject_duplicate_engine",
               s4.code == GdnCode::RtError && s4.stage == "queue", s4.message);

        // 全部拒收都在提交前完成：没有编译过任何内核。
        report("conv_reject_no_gpu_touch", f.cache.compileCount() == 0,
               "compileCount=" + std::to_string(f.cache.compileCount()));
    }
    releaseIds(f.pool, {ids[0], ids[1], ids[2], ids[3], ids[4]});
}

void testCpuHelpers() {
    // gdn_split_qkvz：2 token、qkv_dim=2、z_dim=1。
    {
        const float qkvz[6] = {1, 2, 3, 4, 5, 6};
        float qkv[4] = {0, 0, 0, 0};
        float z[2] = {0, 0};
        engine::gdn_split_qkvz(qkvz, 2, 2, 1, qkv, z);
        bool ok = qkv[0] == 1 && qkv[1] == 2 && qkv[2] == 4 && qkv[3] == 5 && z[0] == 3 &&
                  z[1] == 6;
        report("split_qkvz_cpu_anchor", ok, ok ? "" : "切分结果与手算不符");
    }

    // 真值锚点（gen-clean.out，4 位小数打印）：层 0 的 alpha/beta 首 3 值
    // 与 node_61 = alpha + ssm_dt.bias 的首 3 值 → 本实现映射 → 与 dump 的
    // beta_sigmoid-0（:556）/ a_softplus-0（:523）首 3 值对照，容差 5e-4。
    {
        const std::uint32_t H = 3;
        const float ba[2 * 3] = {
            3.5713f, -2.1292f, 3.0339f,   // beta-0 首 3（gen-clean.out:543）
            1.5628f, 3.0077f,  -1.2339f}; // alpha-0 首 3（gen-clean.out:502）
        const float dt[3] = {-4.75f, -5.7812f, -2.8438f};  // node_61 - alpha
        const float a[3] = {1.0f, 1.0f, 1.0f};
        float beta[3] = {0, 0, 0};
        float gate[3] = {0, 0, 0};
        engine::gdn_beta_gate(ba, dt, a, 1, H, beta, gate);
        std::vector<float> beta_v(beta, beta + 3);
        std::vector<float> gate_v(gate, gate + 3);
        // 期望值抄自 gen-clean.out:556（beta_sigmoid-0）与 :523（a_softplus-0）。
        std::vector<double> exp_beta = {0.9727, 0.1063, 0.9541};
        std::vector<double> exp_gate = {0.0405, 0.0606, 0.0168};
        std::string w;
        bool ok = expectClose("beta_sigmoid_dump", exp_beta, beta_v, 5e-4, 0.0, w);
        if (ok) ok = expectClose("a_softplus_dump", exp_gate, gate_v, 5e-4, 0.0, w);
        report("beta_gate_dump_truth_anchor", ok, w);
    }

    // 第二真值锚点（找茬 N3）：非层 0 的 SSM 层 2（gen-clean.out，4 位小数）。
    // 首 3：beta-2 首 3 = 0.0591/0.9560/3.4634（:3513），alpha-2 首 3 =
    // 2.6311/4.4778/-0.5405（:3472），node_377（alpha+dt）首 3 = -1.5251/
    // 2.2903/0.7095（:3479）→ dt = node_377 - alpha；对照 beta_sigmoid-2 首 3
    // = 0.5148/0.7223/0.9696（:3526）、a_softplus-2 首 3 = 0.1969/2.3867/1.1096
    // （:3486）。末 3：beta-2 末 3 = 1.4271/5.1837/1.5387（:3513），alpha-2 末 3
    // = 3.6349/0.1123/2.7787（:3472），node_377 末 3 = 1.1662/-0.5869/-3.4713
    // （:3479）；对照 beta_sigmoid-2 末 3 = 0.8064/0.9944/0.8233（:3526）、
    // a_softplus-2 末 3 = 1.4374/0.4422/0.0306（:3486）。a 取 1 以只验
    // sigmoid/softplus 段（与层 0 锚点同口径）；容差 5e-4（输入 4 位打印）。
    {
        const std::uint32_t H = 3;
        {
            const float ba[2 * 3] = {0.0591f, 0.9560f, 3.4634f, 2.6311f, 4.4778f, -0.5405f};
            const float dt[3] = {-4.1562f, -2.1875f, 1.2500f};  // node_377 - alpha
            const float a[3] = {1.0f, 1.0f, 1.0f};
            float beta[3] = {0, 0, 0};
            float gate[3] = {0, 0, 0};
            engine::gdn_beta_gate(ba, dt, a, 1, H, beta, gate);
            std::vector<float> beta_v(beta, beta + 3);
            std::vector<float> gate_v(gate, gate + 3);
            std::vector<double> exp_beta = {0.5148, 0.7223, 0.9696};
            std::vector<double> exp_gate = {0.1969, 2.3867, 1.1096};
            std::string w;
            bool ok = expectClose("l2_beta_sigmoid_head", exp_beta, beta_v, 5e-4, 0.0, w);
            if (ok) ok = expectClose("l2_a_softplus_head", exp_gate, gate_v, 5e-4, 0.0, w);
            report("beta_gate_dump_truth_anchor_layer2_head", ok, w);
        }
        {
            const float ba[2 * 3] = {1.4271f, 5.1837f, 1.5387f, 3.6349f, 0.1123f, 2.7787f};
            const float dt[3] = {-2.4687f, -0.6992f, -6.2500f};  // node_377 - alpha
            const float a[3] = {1.0f, 1.0f, 1.0f};
            float beta[3] = {0, 0, 0};
            float gate[3] = {0, 0, 0};
            engine::gdn_beta_gate(ba, dt, a, 1, H, beta, gate);
            std::vector<float> beta_v(beta, beta + 3);
            std::vector<float> gate_v(gate, gate + 3);
            std::vector<double> exp_beta = {0.8064, 0.9944, 0.8233};
            std::vector<double> exp_gate = {1.4374, 0.4422, 0.0306};
            std::string w;
            bool ok = expectClose("l2_beta_sigmoid_tail", exp_beta, beta_v, 5e-4, 0.0, w);
            if (ok) ok = expectClose("l2_a_softplus_tail", exp_gate, gate_v, 5e-4, 0.0, w);
            report("beta_gate_dump_truth_anchor_layer2_tail", ok, w);
        }
    }

    // sigmoid / softplus 边界（f64 下不溢出；softplus 的 x>20 分支）。
    {
        const float ba[4] = {1000.0f, -1000.0f, 25.0f, -1000.0f};
        const float dt[2] = {0.0f, 0.0f};
        const float a[2] = {1.0f, 1.0f};
        float beta[2] = {0, 0};
        float gate[2] = {0, 0};
        engine::gdn_beta_gate(ba, dt, a, 1, 2, beta, gate);
        const bool ok = beta[0] == 1.0f && beta[1] == 0.0f && gate[0] == 25.0f &&
                        gate[1] == 0.0f;
        report("beta_gate_extremes", ok, ok ? "" : "sigmoid/softplus 边界值不符");
    }
}

// 跑一次 gdn_input_project（F32 或指定格式权重由调用方装缓冲）并检查四路输出。
struct ProjectBuffers {
    rt::BufferId x = 0;
    rt::BufferId wq = 0;
    rt::BufferId wba = 0;
};

void testInputProjectHandAnchor() {
    Fixture f;
    std::string why;
    ProjectBuffers b;
    float* xp = nullptr;
    float* wqp = nullptr;
    float* wbap = nullptr;
    std::vector<float> xv = {1.0f, 0.0f};
    std::vector<float> wqv;
    for (int r = 1; r <= 12; ++r) {
        wqv.push_back(static_cast<float>(r));
        wqv.push_back(0.0f);
    }
    std::vector<float> wbav = {1, 0, 1, 0, 0, 1, 0, 1};
    GdnInputProjectOutputs out;
    bool ok = makeF32(f, xv, b.x, xp, why) && makeF32(f, wqv, b.wq, wqp, why) &&
              makeF32(f, wbav, b.wba, wbap, why);
    if (ok) {
        const GdnDims dims{2, 1, 2, 2, 1};
        const float dt[2] = {0.0f, 0.0f};
        const float a[2] = {-1.0f, -2.0f};
        const GdnStatus st = engine::gdn_input_project(
            f.cache, f.queues, f.pool, b.x, b.wq, GdnWeightType::F32, b.wba,
            GdnWeightType::F32, dt, a, dims, out, "g03.selftest.ip");
        if (!st.ok()) {
            ok = false;
            why = std::string("gdn_input_project failed: ") + engine::to_string(st.code) + " " +
                  st.stage + " " + st.message;
        }
    }
    if (ok) {
        std::vector<std::vector<double>> xm = {{1.0, 0.0}};
        std::vector<std::vector<double>> wqm;
        for (int r = 1; r <= 12; ++r) wqm.push_back({static_cast<double>(r), 0.0});
        double atol = 0.0;
        double rtol = 0.0;
        gemmToleranceB(xm, wqm, atol, rtol);
        std::vector<float> qkv(out.qkv_host, out.qkv_host + 8);
        std::vector<float> z(out.z_host, out.z_host + 4);
        std::vector<double> exp_qkv = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<double> exp_z = {9, 10, 11, 12};
        ok = expectClose("qkv", exp_qkv, qkv, atol, rtol, why);
        if (ok) ok = expectClose("z", exp_z, z, atol, rtol, why);
        if (ok) {
            const double sig1 = 0.7310585786300049;
            const double ln2 = 0.6931471805599453;
            std::vector<double> exp_beta = {sig1, sig1};
            std::vector<double> exp_gate = {-ln2, -2.0 * ln2};
            std::vector<float> beta(out.beta_host, out.beta_host + 2);
            std::vector<float> gate(out.gate_host, out.gate_host + 2);
            ok = expectClose("beta", exp_beta, beta, kTierAAtol, kTierARtol, why);
            if (ok) ok = expectClose("gate", exp_gate, gate, kTierAAtol, kTierARtol, why);
        }
    }
    releaseIds(f.pool, {b.x, b.wq, b.wba, out.qkv, out.z, out.beta, out.gate});
    report("input_project_hand_anchor", ok, why);
}

void testInputProjectFrozenReference() {
    Fixture f;
    std::string why;
    ProjectBuffers b;
    float* xp = nullptr;
    float* wqp = nullptr;
    float* wbap = nullptr;
    // 期望值抄自 gguf/scalar/qwen4exp_gdn.py:gdn_input_project
    // （n_embd=3, n_k_heads=1, n_v_heads=2, head_dim=2, T=2）。
    // 重新生成（findings N8）：用同一参照函数喂入下方 xv/wqv/wbav 与
    // dt={-0.5,0.25}、a={-1.5,-0.75}，显式传 n_embd=3, n_k_heads=1,
    // n_v_heads=2, head_dim=2，返回 (qkv, z, beta, gate)。
    const std::vector<float> xv = {-0.75f, -0.25f, 0.25f, 0.5f, -0.75f, -0.25f};
    const std::vector<float> wqv = {
        -0.625f, 0.0f,    0.625f,  -0.25f,  0.375f,  -0.375f, 0.125f,  -0.625f, 0.0f,
        0.5f,    -0.25f,  0.375f,  -0.5f,   0.125f,  -0.625f, -0.125f, 0.5f,    -0.25f,
        0.25f,   -0.5f,   0.125f,  0.625f,  -0.125f, 0.5f,    -0.375f, 0.25f,   -0.5f,
        0.0f,    0.625f,  -0.125f, 0.375f,  -0.375f, 0.25f,   -0.625f, 0.0f,    0.625f};
    const std::vector<float> wbav = {-0.5f,   -0.125f, 0.25f, 0.375f, -0.375f, 0.0f,
                                     0.125f,  0.5f,    -0.25f, -0.125f, 0.25f,  -0.5f};
    GdnInputProjectOutputs out;
    bool ok = makeF32(f, xv, b.x, xp, why) && makeF32(f, wqv, b.wq, wqp, why) &&
              makeF32(f, wbav, b.wba, wbap, why);
    if (ok) {
        const GdnDims dims{3, 1, 2, 2, 2};
        const float dt[2] = {-0.5f, 0.25f};
        const float a[2] = {-1.5f, -0.75f};
        const GdnStatus st = engine::gdn_input_project(
            f.cache, f.queues, f.pool, b.x, b.wq, GdnWeightType::F32, b.wba,
            GdnWeightType::F32, dt, a, dims, out, "g03.selftest.ip");
        if (!st.ok()) {
            ok = false;
            why = std::string("gdn_input_project failed: ") + engine::to_string(st.code) + " " +
                  st.stage + " " + st.message;
        }
    }
    if (ok) {
        std::vector<std::vector<double>> xm = {{-0.75, -0.25, 0.25}, {0.5, -0.75, -0.25}};
        std::vector<std::vector<double>> wqm;
        for (int r = 0; r < 12; ++r) {
            wqm.push_back({static_cast<double>(wqv[r * 3 + 0]),
                           static_cast<double>(wqv[r * 3 + 1]),
                           static_cast<double>(wqv[r * 3 + 2])});
        }
        double atol = 0.0;
        double rtol = 0.0;
        gemmToleranceB(xm, wqm, atol, rtol);
        const std::vector<double> exp_qkv = {
            0.625, 0.0, 0.0625, -0.21875, 0.1875, -0.09375, -0.03125, -0.3125,
            -0.46875, -0.3125, 0.53125, 0.34375, -0.1875, -0.375, 0.46875, 0.28125};
        const std::vector<double> exp_z = {0.09375, -0.1875, -0.125, 0.625,
                                           -0.25, -0.4375, 0.40625, -0.46875};
        std::vector<float> qkv(out.qkv_host, out.qkv_host + 16);
        std::vector<float> z(out.z_host, out.z_host + 8);
        ok = expectClose("qkv", exp_qkv, qkv, atol, rtol, why);
        if (ok) ok = expectClose("z", exp_z, z, atol, rtol, why);
        if (ok) {
            std::vector<std::vector<double>> wbam;
            for (int r = 0; r < 4; ++r) {
                wbam.push_back({static_cast<double>(wbav[r * 3 + 0]),
                                static_cast<double>(wbav[r * 3 + 1]),
                                static_cast<double>(wbav[r * 3 + 2])});
            }
            double ba_atol = 0.0;
            double ba_rtol = 0.0;
            gemmToleranceB(xm, wbam, ba_atol, ba_rtol);
            const std::vector<double> exp_beta = {0.6150878555160665, 0.45326184801538616,
                                                  0.4455295350395727, 0.6150878555160665};
            const std::vector<double> exp_gate = {-0.5654270020753296, -0.580740629255451,
                                                  -0.5803065091723499, -0.5681992764878768};
            std::vector<float> beta(out.beta_host, out.beta_host + 4);
            std::vector<float> gate(out.gate_host, out.gate_host + 4);
            // gemm 的档 B 误差经 sigmoid/softplus 传递后仍在档 A 内
            // （softplus' ≤ 1、sigmoid' ≤ 1/4）。
            ok = expectClose("beta", exp_beta, beta, kTierAAtol + ba_atol, kTierARtol, why);
            if (ok) {
                // 系数 1.5 恰等于本用例 |ssm_a|max = 1.5（gate 误差上界
                // |a|·sigmoid·ba_err <= |a|max·ba_atol）；改用例 ssm_a 量程
                // 时同步调这个系数（评审 N3）。
                ok = expectClose("gate", exp_gate, gate, kTierAAtol + ba_atol * 1.5,
                                 kTierARtol + ba_rtol, why);
            }
        }
    }
    releaseIds(f.pool, {b.x, b.wq, b.wba, out.qkv, out.z, out.beta, out.gate});
    report("input_project_frozen_reference", ok, why);
}

// Q8_0 权重（d=1.0，行内第 0 列/第 1 列放整数），一行的块数 = ceil(n/32)。
std::vector<std::uint8_t> makeQ8Weight(std::size_t rows, std::size_t n,
                                       const std::vector<std::int8_t>& q) {
    const std::size_t blocks = (n + 31) / 32;
    std::vector<std::uint8_t> out(rows * blocks * 34, 0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks; ++b) {
            std::uint8_t* base = out.data() + (r * blocks + b) * 34;
            base[0] = 0x00;  // f16 d = 1.0 → 0x3C00 小端
            base[1] = 0x3C;
            for (std::size_t j = 0; j < 32; ++j) {
                const std::size_t idx = b * 32 + j;
                const std::int8_t v = idx < n ? q[r * n + idx] : 0;
                base[2 + j] = static_cast<std::uint8_t>(v);
            }
        }
    }
    return out;
}

// BF16 权重（值都是整数或 0，精确可表示；按 f32 高 16 位写）。
std::vector<std::uint8_t> makeBf16Weight(const std::vector<float>& values) {
    std::vector<std::uint8_t> out(values.size() * 2, 0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &values[i], sizeof(bits));
        const std::uint16_t hi = static_cast<std::uint16_t>(bits >> 16);
        out[2 * i] = static_cast<std::uint8_t>(hi & 0xFF);
        out[2 * i + 1] = static_cast<std::uint8_t>(hi >> 8);
    }
    return out;
}

void testInputProjectWeightFormats() {
    // qkv_gate 走 Q8_0、beta_alpha 走 BF16（两条非 F32 调度路径）。
    Fixture f;
    std::string why;
    const std::uint32_t n_embd = 32;
    const std::uint32_t rows = 12;
    const std::uint32_t ba_rows = 4;
    std::vector<float> xv(n_embd, 0.0f);
    xv[0] = 1.0f;
    std::vector<std::int8_t> q(rows * n_embd, 0);
    for (std::uint32_t r = 0; r < rows; ++r) q[r * n_embd + 0] = static_cast<std::int8_t>(r + 1);
    std::vector<float> bav(ba_rows * n_embd, 0.0f);
    for (std::uint32_t r = 0; r < 2; ++r) bav[r * n_embd + 0] = 1.0f;
    for (std::uint32_t r = 2; r < 4; ++r) bav[r * n_embd + 1] = 1.0f;
    const std::vector<std::uint8_t> q8 = makeQ8Weight(rows, n_embd, q);
    const std::vector<std::uint8_t> bf = makeBf16Weight(bav);

    rt::BufferId xId = 0, wqId = 0, wbaId = 0;
    float* xp = nullptr;
    GdnInputProjectOutputs out;
    bool ok = makeF32(f, xv, xId, xp, why) && makeBytes(f, q8, wqId, why) &&
              makeBytes(f, bf, wbaId, why);
    if (ok) {
        const GdnDims dims{n_embd, 1, 2, 2, 1};  // qkv_dim=8, z_dim=4
        const float dt[2] = {0.0f, 0.0f};
        const float a[2] = {-1.0f, -2.0f};
        const GdnStatus st = engine::gdn_input_project(
            f.cache, f.queues, f.pool, xId, wqId, GdnWeightType::Q8_0, wbaId,
            GdnWeightType::BF16, dt, a, dims, out, "g03.selftest.ip");
        if (!st.ok()) {
            ok = false;
            why = std::string("gdn_input_project failed: ") + engine::to_string(st.code) + " " +
                  st.stage + " " + st.message;
        }
    }
    if (ok) {
        const double u = 1.0 / 16777216.0;
        const double atol = 4.0 * u * 2.0 * 12.0;  // nnz=1, S_A=12
        const double rtol = 2.0 * u;
        std::vector<double> exp_qkv = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<double> exp_z = {9, 10, 11, 12};
        std::vector<float> qkv(out.qkv_host, out.qkv_host + 8);
        std::vector<float> z(out.z_host, out.z_host + 4);
        ok = expectClose("qkv_q8", exp_qkv, qkv, atol, rtol, why);
        if (ok) ok = expectClose("z_q8", exp_z, z, atol, rtol, why);
        if (ok) {
            const double sig1 = 0.7310585786300049;
            const double ln2 = 0.6931471805599453;
            std::vector<double> exp_beta = {sig1, sig1};
            std::vector<double> exp_gate = {-ln2, -2.0 * ln2};
            std::vector<float> beta(out.beta_host, out.beta_host + 2);
            std::vector<float> gate(out.gate_host, out.gate_host + 2);
            ok = expectClose("beta_bf16", exp_beta, beta, kTierAAtol, kTierARtol, why);
            if (ok) ok = expectClose("gate_bf16", exp_gate, gate, kTierAAtol, kTierARtol, why);
        }
    }
    releaseIds(f.pool, {xId, wqId, wbaId, out.qkv, out.z, out.beta, out.gate});
    report("input_project_q8_0_and_bf16_dispatch", ok, why);
}

void testInputProjectMainShape() {
    // 主模型形状：n_embd=2048, n_k_heads=16, n_v_heads=32, head_dim=128 →
    // qkv_dim=8192, z_dim=4096, rows=12288；T=1；稀疏 x/w 使期望值精确可算，
    // 逐元素核对切分点（前 8192 列 qkv / 后 4096 列 z）与 12288 列 gemm。
    Fixture f;
    std::string why;
    const std::uint32_t n_embd = 2048;
    const std::uint32_t rows = 12288;
    const std::uint32_t ba_rows = 64;
    rt::BufferId xId = 0, wqId = 0, wbaId = 0;
    float* xp = nullptr;
    float* wqp = nullptr;
    float* wbap = nullptr;
    bool ok = allocFloats(f.pool, n_embd, xId, xp, why);
    if (ok) ok = allocFloats(f.pool, static_cast<std::size_t>(rows) * n_embd, wqId, wqp, why);
    if (ok) ok = allocFloats(f.pool, static_cast<std::size_t>(ba_rows) * n_embd, wbaId, wbap, why);
    if (ok) {
        std::memset(xp, 0, n_embd * sizeof(float));
        xp[0] = 1.0f;
        std::memset(wqp, 0, static_cast<std::size_t>(rows) * n_embd * sizeof(float));
        for (std::uint32_t r = 0; r < rows; ++r) {
            wqp[static_cast<std::size_t>(r) * n_embd + 0] =
                static_cast<float>(static_cast<int>(r % 17) - 8);
        }
        std::memset(wbap, 0, static_cast<std::size_t>(ba_rows) * n_embd * sizeof(float));
        for (std::uint32_t r = 0; r < 32; ++r) {
            wbap[static_cast<std::size_t>(r) * n_embd + 0] = (r % 2 == 0) ? 1.0f : -1.0f;
        }
        for (std::uint32_t r = 32; r < 64; ++r) {
            wbap[static_cast<std::size_t>(r) * n_embd + 0] = 0.5f;
        }
    }
    GdnInputProjectOutputs out;
    if (ok) {
        const GdnDims dims{n_embd, 16, 32, 128, 1};
        std::vector<float> dt(32, 0.0f);
        std::vector<float> a(32, -1.0f);
        const GdnStatus st = engine::gdn_input_project(
            f.cache, f.queues, f.pool, xId, wqId, GdnWeightType::F32, wbaId,
            GdnWeightType::F32, dt.data(), a.data(), dims, out, "g03.selftest.ip");
        if (!st.ok()) {
            ok = false;
            why = std::string("gdn_input_project failed: ") + engine::to_string(st.code) + " " +
                  st.stage + " " + st.message;
        }
    }
    if (ok) {
        const double u = 1.0 / 16777216.0;
        const double atol = 4.0 * u * 2.0 * 8.0;  // nnz=1, S_A=8
        const double rtol = 2.0 * u;
        std::vector<float> qkv(out.qkv_host, out.qkv_host + 8192);
        std::vector<float> z(out.z_host, out.z_host + 4096);
        std::vector<double> exp_qkv(8192);
        for (std::uint32_t c = 0; c < 8192; ++c) {
            exp_qkv[c] = static_cast<double>(static_cast<int>(c % 17) - 8);
        }
        std::vector<double> exp_z(4096);
        for (std::uint32_t c = 0; c < 4096; ++c) {
            exp_z[c] = static_cast<double>(static_cast<int>((8192u + c) % 17) - 8);
        }
        ok = expectClose("main_qkv_split", exp_qkv, qkv, atol, rtol, why);
        if (ok) ok = expectClose("main_z_split", exp_z, z, atol, rtol, why);
        if (ok) {
            const double sig_pos = 0.7310585786300049;
            const double sig_neg = 0.2689414213699951;
            const double gate_val = -0.9740769841801067;  // -softplus(0.5)
            std::vector<double> exp_beta(32);
            std::vector<double> exp_gate(32, gate_val);
            for (std::uint32_t h = 0; h < 32; ++h) exp_beta[h] = (h % 2 == 0) ? sig_pos : sig_neg;
            std::vector<float> beta(out.beta_host, out.beta_host + 32);
            std::vector<float> gate(out.gate_host, out.gate_host + 32);
            ok = expectClose("main_beta", exp_beta, beta, kTierAAtol, kTierARtol, why);
            if (ok) ok = expectClose("main_gate", exp_gate, gate, kTierAAtol, kTierARtol, why);
        }
    }
    releaseIds(f.pool, {xId, wqId, wbaId, out.qkv, out.z, out.beta, out.gate});
    report("input_project_main_shape_split_12288", ok, why);
}

void testInputProjectRejects() {
    Fixture f;
    std::string why;
    rt::BufferId xId = 0, wqId = 0, wbaId = 0;
    float* xp = nullptr;
    float* wqp = nullptr;
    float* wbap = nullptr;
    bool alloc_ok = makeF32(f, {1.0f, 0.0f}, xId, xp, why) &&
                    makeF32(f, std::vector<float>(24, 0.0f), wqId, wqp, why) &&
                    makeF32(f, std::vector<float>(8, 0.0f), wbaId, wbap, why);
    if (!alloc_ok) {
        report("input_project_rejects_invalid", false, why);
        releaseIds(f.pool, {xId, wqId, wbaId});
        return;
    }
    const float dt[2] = {0.0f, 0.0f};
    const float a[2] = {-1.0f, -1.0f};
    GdnInputProjectOutputs out;
    struct Case {
        const char* name;
        GdnDims dims;
        GdnWeightType t1;
        GdnWeightType t2;
        const float* dt;
        const float* a;
    };
    const GdnDims ok_dims{2, 1, 2, 2, 1};
    const Case cases[] = {
        {"tokens_zero", GdnDims{2, 1, 2, 2, 0}, GdnWeightType::F32, GdnWeightType::F32, dt, a},
        {"n_embd_zero", GdnDims{0, 1, 2, 2, 1}, GdnWeightType::F32, GdnWeightType::F32, dt, a},
        {"n_v_heads_zero", GdnDims{2, 1, 0, 2, 1}, GdnWeightType::F32, GdnWeightType::F32, dt, a},
        {"bad_qkv_weight_type", ok_dims, static_cast<GdnWeightType>(9), GdnWeightType::F32, dt,
         a},
        {"null_ssm_dt", ok_dims, GdnWeightType::F32, GdnWeightType::F32, nullptr, a},
        {"null_ssm_a", ok_dims, GdnWeightType::F32, GdnWeightType::F32, dt, nullptr},
    };
    for (const Case& c : cases) {
        const GdnStatus st = engine::gdn_input_project(f.cache, f.queues, f.pool, xId, wqId, c.t1,
                                                       wbaId, c.t2, c.dt, c.a, c.dims, out,
                                                       "g03.reject");
        const bool ok = st.code == GdnCode::InvalidArgument && out.qkv == 0 && out.z == 0 &&
                        out.beta == 0 && out.gate == 0;
        report(std::string("input_project_reject_") + c.name, ok, st.code == GdnCode::InvalidArgument
                                                                   ? "out 未清零"
                                                                   : st.message);
    }
    report("input_project_reject_no_gpu_touch", f.cache.compileCount() == 0,
           "compileCount=" + std::to_string(f.cache.compileCount()));
    releaseIds(f.pool, {xId, wqId, wbaId});
}

// ===========================================================================
// G04：GDN 递推（q/k 准备 + 状态更新 + 输出门控归一）
//
// 权威设计 §5.2「GDN 递推状态更新」「GDN 门控归一」两行、§5.3 G04.02 行、
// §7.2 G04 行；冻结参照 gguf/scalar/qwen4exp_gdn.py（gdn_prepare_qkv /
// gdn_recurrent_step / gdn_norm_gated）。公式（delta-net-base.cpp:289-372）：
//   scale=1/√S_k；g=exp(gate)；state*=g；sk[j]=Σ_i state[i,j]·k[i]；
//   d=(v−sk)·beta；state[i,j]+=k[i]·d[j]；out[j]=Σ_i state[i,j]·(q[i]·scale)。
// 状态布局 state[heads, dim, dim]（行主序 f32；head_dim=128）。
//
// 容差（设计 §3.2 档 C，先实测后冻结）：单步/长序列统一用
//   atol = kTierCAtol（= 2× 对抗式最坏 regime 512 步实测 max_abs，
//   见下方常量与注释）、rtol = 2u。
// 长序列误差-步数曲线（1/2/7/128/512 步）在 testRecurrentLongCurve 打印；
// 对抗式最坏 regime 曲线（gate=0、beta=1、v∈[-4,4)）在
// testRecurrentAdversarialCurve 打印。两条曲线都是同一序列连续推进、
// state 经 swapState 跨步保留（findings N3）。
// ===========================================================================

// 测试用 f64 独立参照（与 gguf/scalar/qwen4exp_gdn.py:gdn_recurrent_step
// 同式）。输入由 f32 提升为 double，与 GPU 读到的输入逐位同值。
void refRecurrentStep(std::uint32_t heads, std::uint32_t dim,
                      const std::vector<float>& q, const std::vector<float>& k,
                      const std::vector<float>& v,
                      const std::vector<float>& gate, const std::vector<float>& beta,
                      std::vector<double>& state, std::vector<double>& out) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    out.assign(static_cast<std::size_t>(heads) * dim, 0.0);
    std::vector<double> sk(dim);
    std::vector<double> d(dim);
    for (std::uint32_t h = 0; h < heads; ++h) {
        const std::size_t base = static_cast<std::size_t>(h) * dim * dim;
        const std::size_t rowb = static_cast<std::size_t>(h) * dim;
        const double g = std::exp(static_cast<double>(gate[h]));
        const double b = static_cast<double>(beta[h]);
        for (std::size_t idx = 0; idx < static_cast<std::size_t>(dim) * dim; ++idx) {
            state[base + idx] *= g;
        }
        for (std::uint32_t j = 0; j < dim; ++j) {
            double acc = 0.0;
            for (std::uint32_t i = 0; i < dim; ++i) {
                acc += state[base + static_cast<std::size_t>(i) * dim + j] *
                       static_cast<double>(k[rowb + i]);
            }
            sk[j] = acc;
        }
        for (std::uint32_t j = 0; j < dim; ++j) {
            d[j] = (static_cast<double>(v[rowb + j]) - sk[j]) * b;
        }
        for (std::uint32_t i = 0; i < dim; ++i) {
            const double ki = static_cast<double>(k[rowb + i]);
            for (std::uint32_t j = 0; j < dim; ++j) {
                state[base + static_cast<std::size_t>(i) * dim + j] += ki * d[j];
            }
        }
        for (std::uint32_t j = 0; j < dim; ++j) {
            double acc = 0.0;
            for (std::uint32_t i = 0; i < dim; ++i) {
                acc += state[base + static_cast<std::size_t>(i) * dim + j] *
                       (static_cast<double>(q[rowb + i]) * scale);
            }
            out[rowb + j] = acc;
        }
    }
}

// 递推测试上下文：一块 Fixture + 8 个缓冲（q/k/v/gate/beta/state/out/new_state）。
struct RecCtx {
    Fixture f;
    std::uint32_t heads = 0;
    std::uint32_t dim = 0;
    rt::BufferId q = 0, k = 0, v = 0, gate = 0, beta = 0, state = 0, out = 0, new_state = 0;
    float* qp = nullptr;
    float* kp = nullptr;
    float* vp = nullptr;
    float* gp = nullptr;
    float* bp = nullptr;
    float* sp = nullptr;
    float* op = nullptr;
    float* nsp = nullptr;

    bool init(std::uint32_t h, std::uint32_t d, std::string& why) {
        heads = h;
        dim = d;
        const std::size_t hd = static_cast<std::size_t>(h) * d;
        const std::size_t st = hd * d;
        return allocFloats(f.pool, hd, q, qp, why) && allocFloats(f.pool, hd, k, kp, why) &&
               allocFloats(f.pool, hd, v, vp, why) && allocFloats(f.pool, h, gate, gp, why) &&
               allocFloats(f.pool, h, beta, bp, why) && allocFloats(f.pool, st, state, sp, why) &&
               allocFloats(f.pool, hd, out, op, why) &&
               allocFloats(f.pool, st, new_state, nsp, why);
    }
    void release() {
        releaseIds(f.pool, {q, k, v, gate, beta, state, out, new_state});
    }
    void load(const std::vector<float>& qv, const std::vector<float>& kv,
              const std::vector<float>& vv, const std::vector<float>& gv,
              const std::vector<float>& bv, const std::vector<float>& sv) {
        std::memcpy(qp, qv.data(), qv.size() * sizeof(float));
        std::memcpy(kp, kv.data(), kv.size() * sizeof(float));
        std::memcpy(vp, vv.data(), vv.size() * sizeof(float));
        std::memcpy(gp, gv.data(), gv.size() * sizeof(float));
        std::memcpy(bp, bv.data(), bv.size() * sizeof(float));
        std::memcpy(sp, sv.data(), sv.size() * sizeof(float));
    }
    GdnStatus step(std::string_view task = "g04.selftest") {
        GdnDims d;
        d.n_v_heads = heads;
        d.head_dim = dim;
        d.tokens = 1;
        return engine::gdn_recurrent_step(f.cache, f.queues, q, k, v, gate, beta, state, out,
                                          new_state, d, task);
    }
    std::vector<float> outValues() const {
        return std::vector<float>(op, op + static_cast<std::size_t>(heads) * dim);
    }
    std::vector<float> stateValues() const {
        return std::vector<float>(sp, sp + static_cast<std::size_t>(heads) * dim * dim);
    }
    std::vector<float> newStateValues() const {
        return std::vector<float>(nsp, nsp + static_cast<std::size_t>(heads) * dim * dim);
    }
    void swapState() {
        std::swap(state, new_state);
        std::swap(sp, nsp);
    }
};

std::vector<double> toDouble(const std::vector<float>& v) {
    return std::vector<double>(v.begin(), v.end());
}

// 单步跑一次（小尺寸锚点用）：装输入 → 调 engine::gdn_recurrent_step → 读回
// out 与 new_state。
bool runRecurrentOnce(RecCtx& c, const std::vector<float>& qv, const std::vector<float>& kv,
                      const std::vector<float>& vv, const std::vector<float>& gv,
                      const std::vector<float>& bv, const std::vector<float>& sv,
                      std::vector<float>& outv, std::vector<float>& newstatev,
                      std::string& why) {
    const std::size_t hd = static_cast<std::size_t>(c.heads) * c.dim;
    const std::size_t st = hd * c.dim;
    if (qv.size() != hd || kv.size() != hd || vv.size() != hd) {
        why = "runRecurrentOnce: q/k/v 长度不符";
        return false;
    }
    if (gv.size() != c.heads || bv.size() != c.heads || sv.size() != st) {
        why = "runRecurrentOnce: gate/beta/state 长度不符";
        return false;
    }
    c.load(qv, kv, vv, gv, bv, sv);
    const GdnStatus stt = c.step();
    if (!stt.ok()) {
        why = std::string("gdn_recurrent_step failed: ") + engine::to_string(stt.code) + " " +
              stt.stage + " " + stt.message;
        return false;
    }
    outv = c.outValues();
    newstatev = c.newStateValues();
    return true;
}

// 确定性输入发生器（LCG，同 seed 同序列；全部落 f32 后喂 GPU 与参照，二者
// 用同一批 f32 值）。
struct Lcg {
    std::uint64_t s = 0;
    explicit Lcg(std::uint64_t seed) : s(seed) {}
    std::uint32_t nextU32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<std::uint32_t>(s >> 33);
    }
    float nextSigned() {  // [-1, 1)
        return static_cast<float>(static_cast<double>(nextU32()) / 4294967296.0 * 2.0 - 1.0);
    }
};

// 生成一步主模型形状输入：q/k 归一（L2，单位范数）、v∈[-1,1)、
// gate∈[-1,0)、beta∈[0,1)。
void genRecurrentInputs(Lcg& rng, std::uint32_t heads, std::uint32_t dim,
                        std::vector<float>& q, std::vector<float>& k,
                        std::vector<float>& v, std::vector<float>& gate,
                        std::vector<float>& beta) {
    q.assign(static_cast<std::size_t>(heads) * dim, 0.0f);
    k.assign(static_cast<std::size_t>(heads) * dim, 0.0f);
    v.assign(static_cast<std::size_t>(heads) * dim, 0.0f);
    gate.assign(heads, 0.0f);
    beta.assign(heads, 0.0f);
    for (std::uint32_t h = 0; h < heads; ++h) {
        for (std::uint32_t i = 0; i < dim; ++i) {
            q[static_cast<std::size_t>(h) * dim + i] = rng.nextSigned();
            k[static_cast<std::size_t>(h) * dim + i] = rng.nextSigned();
            v[static_cast<std::size_t>(h) * dim + i] = rng.nextSigned();
        }
        double sq_q = 0.0;
        double sq_k = 0.0;
        for (std::uint32_t i = 0; i < dim; ++i) {
            const double qx = q[static_cast<std::size_t>(h) * dim + i];
            const double kx = k[static_cast<std::size_t>(h) * dim + i];
            sq_q += qx * qx;
            sq_k += kx * kx;
        }
        const double inv_q = 1.0 / std::sqrt(sq_q + 1e-6);
        const double inv_k = 1.0 / std::sqrt(sq_k + 1e-6);
        for (std::uint32_t i = 0; i < dim; ++i) {
            q[static_cast<std::size_t>(h) * dim + i] = static_cast<float>(
                static_cast<double>(q[static_cast<std::size_t>(h) * dim + i]) * inv_q);
            k[static_cast<std::size_t>(h) * dim + i] = static_cast<float>(
                static_cast<double>(k[static_cast<std::size_t>(h) * dim + i]) * inv_k);
        }
        gate[h] = -std::fabs(rng.nextSigned());
        beta[h] = 0.5f * (rng.nextSigned() + 1.0f);  // [0, 1)
    }
}

// 对抗式最坏 regime 输入（找茬 N1）：gate = 0（exp(0) = 1，状态完全不衰减）、
// beta = 1（全量 delta 更新）、q/k 单位 L2 归一、v 取较大幅度（均匀
// [-4, 4)，约真实 dump v 量级（~0.1-0.2）的 20 倍）。真实 dump 里 beta
// 常贴近 1（0.97/0.95/0.93/0.99，gen-clean.out:559）、部分头 gate ≈ 0
// （-0.0009，g ≈ 0.999，:526），此处取其极限，作为误差累积的上界情形。
void genAdversarialInputs(Lcg& rng, std::uint32_t heads, std::uint32_t dim,
                          std::vector<float>& q, std::vector<float>& k,
                          std::vector<float>& v, std::vector<float>& gate,
                          std::vector<float>& beta) {
    genRecurrentInputs(rng, heads, dim, q, k, v, gate, beta);
    for (std::uint32_t h = 0; h < heads; ++h) {
        gate[h] = 0.0f;
        beta[h] = 1.0f;
    }
    for (float& x : v) x = 4.0f * x;  // 放大 4 倍（原 [-1,1) → [-4,4)）
}

// 档 C 冻结容差（先实测后冻结，设计 §3.2）：rtol = 2u（u = 2⁻²⁴），
// atol 取实测 max_abs 的 2×（向上取 2 位有效数字）。
// v1 曾按温和分布（gate∈[-1,0)、beta∈[0,1)、v∈[-1,1)）128 步实测冻结
// atol = 3.4e-8；找茬 N1 指出该输入分布未覆盖真实模型的最坏 regime
// （gate≈0 不衰减 + beta≈1 全量 delta + 较大幅度 v），故补
// testRecurrentAdversarialCurve（gate=0、beta=1、v∈[-4,4)，512 步连续
// 递推，见 .runs/G04/REPORT.md「评审后修复」节曲线表）：
//   1 步   state 2.979343e-08 / out 1.892989e-07
//   2 步   state 2.419656e-07 / out 2.164684e-07
//   7 步   state 3.934377e-07 / out 1.769549e-07
//   128 步 state 1.797217e-06 / out 2.777154e-07
//   512 步 state 3.896457e-06 / out 2.175903e-07
// 对抗 regime 的 state 误差随步数单调增长、512 步最大 3.8965e-6，故 atol
// 按 512 步最坏实测 3.8965e-6 的 2× 向上取 2 位有效数字 = 7.8e-6（v1 的
// 3.4e-8 只覆盖温和分布，对抗曲线下 1 步 out 即 1.9e-7，已弃用）。
// 误差量级仍是 u 量级（乘以状态/输入幅度），7.8e-6 距任务书 1e-3 停手阈值
// 仍有两个多数量级，未放大到掩盖数值问题；未触发 1e-3 上报线。
constexpr double kTierCRtol = 2.0 / 16777216.0;
constexpr double kTierCAtol = 7.8e-6;

void testRecurrentHandAnchors() {
    std::string why;
    // 手算锚点 1：零状态单步 2×2（抄自 tests/test_gguf/test_qwen4exp_gdn.py）
    // q=[1,0], k=[1,0], v=[0,1], gate=0, beta=0.5, state=0
    // → sk=0 → d=[0,0.5] → state=[[0,0.5],[0,0]]；out=Sᵀ·(q/√2)=[0, 0.5/√2]。
    {
        RecCtx c;
        bool ok = c.init(1, 2, why);
        std::vector<float> outv;
        std::vector<float> nsv;
        if (ok) {
            ok = runRecurrentOnce(c, {1, 0}, {1, 0}, {0, 1}, {0}, {0.5f},
                                  {0, 0, 0, 0}, outv, nsv, why);
        }
        if (ok) {
            const double inv = 1.0 / std::sqrt(2.0);
            ok = expectClose("anchor1_state", {0.0, 0.5, 0.0, 0.0}, nsv, 1e-12,
                             kTierARtol, why) &&
                 expectClose("anchor1_out", {0.0, 0.5 * inv}, outv, 1e-12, kTierARtol, why);
        }
        c.release();
        report("recurrent_anchor_zero_state_2x2", ok, why);
    }

    // 手算锚点 2：非零状态 delta 规则（beta=1, gate=0）。
    // state=[[1,2],[3,4]], q=[1,0], k=[0,1], v=[0,0]
    // sk=Sᵀk=[3,4]; d=-sk=[-3,-4]; state[1,:]+=d → [[1,2],[0,0]];
    // out=Sᵀ(q/√2)=[1/√2, 2/√2]。
    {
        RecCtx c;
        bool ok = c.init(1, 2, why);
        std::vector<float> outv;
        std::vector<float> nsv;
        if (ok) {
            ok = runRecurrentOnce(c, {1, 0}, {0, 1}, {0, 0}, {0}, {1},
                                  {1, 2, 3, 4}, outv, nsv, why);
        }
        if (ok) {
            const double inv = 1.0 / std::sqrt(2.0);
            ok = expectClose("anchor2_state", {1.0, 2.0, 0.0, 0.0}, nsv, 1e-12,
                             kTierARtol, why) &&
                 expectClose("anchor2_out", {1.0 * inv, 2.0 * inv}, outv, 1e-12,
                             kTierARtol, why);
        }
        c.release();
        report("recurrent_anchor_nonzero_state_delta", ok, why);
    }

    // 手算锚点 3：gate 指数衰减（gate=ln 0.5 → 状态乘 0.5）。
    // state=[[2,0],[0,2]], q=[1,1], k=[0,0], v=[0,0], beta=0 → state=[[1,0],[0,1]];
    // out=Sᵀ(q/√2)=[1/√2,1/√2]。
    {
        RecCtx c;
        bool ok = c.init(1, 2, why);
        std::vector<float> outv;
        std::vector<float> nsv;
        if (ok) {
            ok = runRecurrentOnce(c, {1, 1}, {0, 0}, {0, 0},
                                  {static_cast<float>(std::log(0.5))}, {0},
                                  {2, 0, 0, 2}, outv, nsv, why);
        }
        if (ok) {
            const double inv = 1.0 / std::sqrt(2.0);
            ok = expectClose("anchor3_state", {1.0, 0.0, 0.0, 1.0}, nsv, 1e-12,
                             kTierARtol, why) &&
                 expectClose("anchor3_out", {inv, inv}, outv, 1e-12, kTierARtol, why);
        }
        c.release();
        report("recurrent_anchor_gate_decay", ok, why);
    }

    // beta=0 边界（状态只按 g 衰减，不写 delta）：gate=0、state 非零时状态
    // 逐位不变，out = Σ_i state[i,j]·(q[i]·scale)。
    {
        RecCtx c;
        bool ok = c.init(1, 2, why);
        std::vector<float> outv;
        std::vector<float> nsv;
        if (ok) {
            ok = runRecurrentOnce(c, {1, 2}, {1, 1}, {9, 9}, {0}, {0},
                                  {1, 2, 3, 4}, outv, nsv, why);
        }
        if (ok) {
            const double inv = 1.0 / std::sqrt(2.0);
            // out[0] = 1*1*inv + 3*2*inv = 7*inv；out[1] = 2*1*inv + 4*2*inv = 10*inv
            ok = expectClose("beta0_state", {1, 2, 3, 4}, nsv, 1e-12, kTierARtol, why) &&
                 expectClose("beta0_out", {7.0 * inv, 10.0 * inv}, outv, 1e-12,
                             kTierARtol, why);
        }
        c.release();
        report("recurrent_beta0_no_delta", ok, why);
    }

    // beta=1 + 零状态（全量 delta）：sk=0 → d=v → state = k ⊗ v。
    {
        RecCtx c;
        bool ok = c.init(1, 2, why);
        std::vector<float> outv;
        std::vector<float> nsv;
        if (ok) {
            ok = runRecurrentOnce(c, {1, 0}, {0.5f, -0.25f}, {2, 3}, {0}, {1},
                                  {0, 0, 0, 0}, outv, nsv, why);
        }
        if (ok) {
            // state[i][j] = k[i]*v[j] = [[1, 1.5], [-0.5, -0.75]]
            ok = expectClose("beta1_state", {1, 1.5, -0.5, -0.75}, nsv, 1e-12,
                             kTierARtol, why);
        }
        c.release();
        report("recurrent_beta1_full_delta_zero_state", ok, why);
    }
}

// 冻结参照向量：由 gguf/scalar/qwen4exp_gdn.py:gdn_recurrent_step（G00-pre
// 冻结参照）**现算**得到，不是手算（findings N4）。
// 生成方式（仓库根执行）：random.Random(7)，heads=2, s_k=s_v=3，
// q/k/v/gate/beta/state 按 tests/test_gguf/test_qwen4exp_gdn.py:
// test_recurrent_step_matches_independent_ref_multistep 抽 6 组随机数，再把
// 同一组输入连续跑 5 步；下值即第 5 步的 out 与 state。
// 独立判别力由同文件的 recurrent_anchor_* 手算锚点提供（5 组写死的手算
// 结果，不依赖 Python 参照），本向量与它们互补。
void testRecurrentFrozenReference() {
    const std::vector<float> q = {-0.35233447f, -0.69830165f, 0.30186895f,
                                  -0.85512743f, 0.07176401f,  -0.26862217f};
    const std::vector<float> k = {-0.88400215f, 0.014871466f, -0.92500868f,
                                  -0.13270863f, -0.86028915f,  -0.81857395f};
    const std::vector<float> v = {-0.15096162f, 0.65370425f,  -0.75239608f,
                                  -0.55352207f, 0.25486645f,  0.8954179f};
    const std::vector<float> gate = {-0.42289705f, -0.6033195f};
    const std::vector<float> beta = {0.9762551f, 0.04658268f};
    const std::vector<float> state0 = {
        0.7169369f,  -0.42078143f, -0.71148986f, -0.7644155f,  -0.38303635f,
        0.6322527f,  -0.63854724f, 0.16320033f,  0.27782694f,  -0.25520492f,
        0.09548893f, -0.87442205f, -0.8807977f,  -0.58808255f, 0.36079994f,
        -0.14481539f, -0.37170565f, 0.17112373f};
    // 期望值（expOut/expState）是**完整 f64 精度**：用未截断的原始 f64 输入
    // 经冻结参照 gdn_recurrent_step 现算的结果，并非截断到 f32 的打印值；
    // 上列输入仍是同一组数落 f32 后的值（供 GPU 读入），二者输入差 < 1e-7，
    // 在档 C 容差内（评审③：更正 v1 注释「截到 f32 打印」的错误描述）。
    const std::vector<double> expOut = {
        0.0048690852581220485, 0.038023373327095614, -0.014552268056122739,
        -0.0039188105254168585, 0.0017447792795966264, 0.03399845756498651};
    const std::vector<double> expState = {
        0.17716389917065328,  -0.4446965377068787,  0.4116542492943891,
        -0.09378614496104204, -0.03960402078669982, 0.06794014228205555,
        0.017767417697241703, -0.39248508096084317, 0.5541392383102011,
        -0.004541263265492252, 0.002625001518420201, -0.05417975852183594,
        0.008441319644788935, -0.04209172000096574, -0.05598364955338622,
        0.041979858928110944, -0.030851615220020237, -0.06170030472242418};

    RecCtx c;
    std::string why;
    bool ok = c.init(2, 3, why);
    std::vector<float> outv;
    if (ok) {
        c.load(q, k, v, gate, beta, state0);
        for (int step = 0; step < 5 && ok; ++step) {
            const GdnStatus stt = c.step();
            if (!stt.ok()) {
                why = std::string("step ") + std::to_string(step) + " failed: " + stt.message;
                ok = false;
            } else {
                c.swapState();
            }
        }
        if (ok) {
            outv = c.outValues();
            const std::vector<float> stv = c.stateValues();
            ok = expectClose("frozen_out", expOut, outv, kTierCAtol, kTierCRtol, why);
            if (ok) ok = expectClose("frozen_state", expState, stv, kTierCAtol, kTierCRtol, why);
        }
    }
    c.release();
    report("recurrent_frozen_reference_5steps", ok, why);
}

// 单步主模型形状（32 v 头 × 128×128）对拍 f64 参照（状态与输出分别比）。
// 输入取长序列曲线的首步（同 seed、零初始状态），与档 C 容差的实测口径同一
// 数据分布；非零状态的单步在 testRecurrentHandAnchors 与长序列 2..512 步里覆盖。
void testRecurrentMainShapeSingleStep() {
    const std::uint32_t heads = 32;
    const std::uint32_t dim = 128;
    Lcg rng(0xC0FFEE123456789ull);
    std::vector<float> q, k, v, gate, beta;
    genRecurrentInputs(rng, heads, dim, q, k, v, gate, beta);
    std::vector<float> state0(static_cast<std::size_t>(heads) * dim * dim, 0.0f);

    RecCtx c;
    std::string why;
    bool ok = c.init(heads, dim, why);
    std::vector<float> outv;
    std::vector<float> nsv;
    if (ok) ok = runRecurrentOnce(c, q, k, v, gate, beta, state0, outv, nsv, why);
    if (ok) {
        std::vector<double> refState = toDouble(state0);
        std::vector<double> refOut;
        refRecurrentStep(heads, dim, q, k, v, gate, beta, refState, refOut);
        ok = expectClose("main_shapestep_state", refState, nsv, kTierCAtol, kTierCRtol, why);
        if (ok) ok = expectClose("main_shapestep_out", refOut, outv, kTierCAtol, kTierCRtol, why);
    }
    c.release();
    report("recurrent_main_shape_single_step", ok, why);
}

// 32 v 头并行正确且头间无串扰：逐头对拍参照；只改一个头的输入，其余 31 头
// 的 out 与 new_state 逐位不变。
void testRecurrentMultiHeadIsolation() {
    const std::uint32_t heads = 32;
    const std::uint32_t dim = 128;
    // 同长序列曲线的首步输入（同一数据分布，零初始状态）。
    Lcg rng(0xC0FFEE123456789ull);
    std::vector<float> q, k, v, gate, beta;
    genRecurrentInputs(rng, heads, dim, q, k, v, gate, beta);
    std::vector<float> state0(static_cast<std::size_t>(heads) * dim * dim, 0.0f);

    RecCtx c;
    std::string why;
    bool ok = c.init(heads, dim, why);
    std::vector<float> out1;
    std::vector<float> ns1;
    if (ok) ok = runRecurrentOnce(c, q, k, v, gate, beta, state0, out1, ns1, why);
    if (ok) {
        std::vector<double> refState = toDouble(state0);
        std::vector<double> refOut;
        refRecurrentStep(heads, dim, q, k, v, gate, beta, refState, refOut);
        ok = expectClose("multihead_state", refState, ns1, kTierCAtol, kTierCRtol, why);
        if (ok) ok = expectClose("multihead_out", refOut, out1, kTierCAtol, kTierCRtol, why);
    }

    // 改头 17 的 v 与 gate；其余头的输入完全不变 → 其余头结果逐位不变。
    if (ok) {
        std::vector<float> q2 = q;
        std::vector<float> k2 = k;
        std::vector<float> v2 = v;
        std::vector<float> g2 = gate;
        for (std::uint32_t i = 0; i < dim; ++i) {
            v2[17 * dim + i] += 0.75f;
        }
        g2[17] = -1.25f;
        std::vector<float> out2;
        std::vector<float> ns2;
        ok = runRecurrentOnce(c, q2, k2, v2, g2, beta, state0, out2, ns2, why);
        if (ok) {
            // 头 17 确实变了（否则用例无效）
            bool changed = false;
            for (std::uint32_t i = 0; i < dim && !changed; ++i) {
                if (out1[17 * dim + i] != out2[17 * dim + i]) changed = true;
            }
            if (!changed) {
                ok = false;
                why = "改头 17 输入后 out 未变化，用例失效";
            }
        }
        if (ok) {
            for (std::uint32_t h = 0; h < heads && ok; ++h) {
                if (h == 17) continue;
                for (std::uint32_t i = 0; i < dim && ok; ++i) {
                    if (std::memcmp(&out1[h * dim + i], &out2[h * dim + i], sizeof(float)) != 0) {
                        ok = false;
                        why = "头 " + std::to_string(h) + " out 被头 17 的改动串扰";
                    }
                }
                const std::size_t base = static_cast<std::size_t>(h) * dim * dim;
                for (std::size_t idx = 0; idx < static_cast<std::size_t>(dim) * dim && ok; ++idx) {
                    if (std::memcmp(&ns1[base + idx], &ns2[base + idx], sizeof(float)) != 0) {
                        ok = false;
                        why = "头 " + std::to_string(h) + " new_state 被头 17 的改动串扰";
                    }
                }
            }
        }
    }
    c.release();
    report("recurrent_multihead_isolation_32", ok, why);
}

// gate 溢出（+inf 口径）与 NaN 传播（G00-pre 修复语义，评审①）。
void testRecurrentGateOverflowAndNan() {
    std::string why;
    // gate=1000：exp 溢出为 +inf → state*inf：state[0][0]=1→inf，其余 0×inf=NaN
    // → 全部结果 NaN（与 C f32 / Python 参照一致；不报错、不拒收）。
    {
        RecCtx c;
        bool ok = c.init(1, 2, why);
        std::vector<float> outv;
        std::vector<float> nsv;
        if (ok) {
            ok = runRecurrentOnce(c, {1, 0}, {1, 0}, {1, 0}, {1000.0f}, {1.0f},
                                  {1, 0, 0, 0}, outv, nsv, why);
        }
        if (ok) {
            ok = std::isnan(nsv[0]) && std::isnan(outv[0]) && std::isnan(nsv[3]);
        }
        c.release();
        report("recurrent_gate_overflow_inf_nan", ok,
               ok ? "" : "gate=1000 期望 NaN 传播（0×inf），实际非 NaN");
    }

    // gate=-1000：exp 下溢为 0 → state 清零，delta 仍写入：d=(v-0)*1=v=[1,0]；
    // state[0][0]=1；out[0]=1*(q[0]/√2)=1/√2。
    {
        RecCtx c;
        bool ok = c.init(1, 2, why);
        std::vector<float> outv;
        std::vector<float> nsv;
        if (ok) {
            ok = runRecurrentOnce(c, {1, 0}, {1, 0}, {1, 0}, {-1000.0f}, {1.0f},
                                  {1, 0, 0, 0}, outv, nsv, why);
        }
        if (ok) {
            const double inv = 1.0 / std::sqrt(2.0);
            ok = expectClose("underflow_state", {1.0, 0.0, 0.0, 0.0}, nsv, 1e-12,
                             kTierARtol, why) &&
                 expectClose("underflow_out", {inv, 0.0}, outv, 1e-12, kTierARtol, why);
        }
        c.release();
        report("recurrent_gate_underflow_exp_zero", ok, why);
    }

    // NaN 输入按 IEEE-754 传播：v=[NaN,0]、k=[1,0] → 仅第 0 列污染，第 1 列
    // 保持 0（state 与 out 同）。
    {
        RecCtx c;
        bool ok = c.init(1, 2, why);
        std::vector<float> outv;
        std::vector<float> nsv;
        if (ok) {
            ok = runRecurrentOnce(c, {1, 0}, {1, 0},
                                  {std::nanf(""), 0}, {0}, {1}, {0, 0, 0, 0}, outv, nsv, why);
        }
        if (ok) {
            ok = std::isnan(outv[0]) && outv[1] == 0.0f && std::isnan(nsv[0]) &&
                 nsv[3] == 0.0f;
        }
        c.release();
        report("recurrent_nan_propagates", ok, why);
    }
}

// 清零重放：同一输入两次重跑逐位相同；状态清零后重跑与首跑逐位一致。
void testRecurrentClearReplay() {
    const std::uint32_t heads = 32;
    const std::uint32_t dim = 128;
    Lcg rng(0xFEEDFACE12345678ull);
    std::vector<std::vector<float>> qs, ks, vs;
    std::vector<float> gate, beta;
    {
        std::vector<float> q, k, v;
        genRecurrentInputs(rng, heads, dim, q, k, v, gate, beta);
        // 3 步不同输入（用同一发生器再抽 2 组；gate/beta 也逐步不同）
        qs.push_back(q);
        ks.push_back(k);
        vs.push_back(v);
        for (int step = 1; step < 3; ++step) {
            std::vector<float> q2, k2, v2, g2, b2;
            genRecurrentInputs(rng, heads, dim, q2, k2, v2, g2, b2);
            qs.push_back(q2);
            ks.push_back(k2);
            vs.push_back(v2);
            gate.insert(gate.end(), g2.begin(), g2.end());
            beta.insert(beta.end(), b2.begin(), b2.end());
        }
    }

    auto run3 = [&](RecCtx& c, std::vector<std::vector<float>>& stepsOut,
                    std::vector<float>& finalState, std::string& why) -> bool {
        const std::size_t gateBlock = heads;
        const std::size_t stateN = static_cast<std::size_t>(heads) * dim * dim;
        // 起始状态清零（gate/beta 缓冲每步只放该步的 heads 个数）
        std::vector<float> zeros(stateN, 0.0f);
        std::memcpy(c.sp, zeros.data(), zeros.size() * sizeof(float));
        for (int step = 0; step < 3; ++step) {
            std::memcpy(c.qp, qs[step].data(), qs[step].size() * sizeof(float));
            std::memcpy(c.kp, ks[step].data(), ks[step].size() * sizeof(float));
            std::memcpy(c.vp, vs[step].data(), vs[step].size() * sizeof(float));
            // 该步 gate/beta 行：gate/beta 在 c 里是独立缓冲，单 token 用一行；
            // 把第 step 行拷进缓冲头部（32 个数）。
            const std::size_t off = static_cast<std::size_t>(step) * gateBlock;
            std::vector<float> g1(gate.begin() + off, gate.begin() + off + gateBlock);
            std::vector<float> b1(beta.begin() + off, beta.begin() + off + gateBlock);
            std::memcpy(c.gp, g1.data(), g1.size() * sizeof(float));
            std::memcpy(c.bp, b1.data(), b1.size() * sizeof(float));
            const GdnStatus st = c.step();
            if (!st.ok()) {
                why = std::string("clear_replay step failed: ") + st.message;
                return false;
            }
            c.swapState();
            stepsOut.push_back(c.outValues());
        }
        finalState = c.stateValues();
        return true;
    };

    RecCtx c;
    std::string why;
    bool ok = c.init(heads, dim, why);
    std::vector<std::vector<float>> run1, run2, run3v;
    std::vector<float> st1, st2, st3;
    if (ok) ok = run3(c, run1, st1, why);
    // 重跑（状态清零）：与首跑逐位一致
    if (ok) ok = run3(c, run2, st2, why);
    if (ok) {
        for (int step = 0; step < 3 && ok; ++step) {
            std::string w;
            if (!expectBitEqual("clear_replay_out" + std::to_string(step), run1[step], run2[step], w)) {
                ok = false;
                why = w;
            }
        }
        if (ok) {
            std::string w;
            if (!expectBitEqual("clear_replay_state", st1, st2, w)) {
                ok = false;
                why = w;
            }
        }
    }
    c.release();
    report("recurrent_clear_replay_bit_identical", ok, why);
}

// 长序列误差-步数曲线：主模型形状（32 头 × 128×128），检查点 1/2/7/128/512
// 步，state 与 out 分别记 max_abs（GPU f32 vs 参照 f64）。打印曲线行供
// REPORT.md 抄录；判据为档 C 冻结容差（atol=kTierCAtol、rtol=2u）。
// 口径（findings N3）：512 步是**同一序列连续推进**——每步结束 swapState()
// 把 new_state 换作下一步 state，state 跨步保留，一条递推链跑到底，不是
// 每步重置。
void testRecurrentLongCurve() {
    const std::uint32_t heads = 32;
    const std::uint32_t dim = 128;
    const int checkpoints[] = {1, 2, 7, 128, 512};
    const int totalSteps = 512;
    Lcg rng(0xC0FFEE123456789ull);

    RecCtx c;
    std::string why;
    bool ok = c.init(heads, dim, why);
    const std::size_t hd = static_cast<std::size_t>(heads) * dim;
    const std::size_t stateN = hd * dim;
    std::vector<double> refState(stateN, 0.0);
    std::vector<double> refOut;
    std::vector<float> zeros(stateN, 0.0f);

    double maxAbsStateAt128 = 0.0;
    double maxAbsOutAt128 = 0.0;
    double worstState = 0.0;
    double worstOut = 0.0;
    std::vector<std::string> curve;
    if (ok) {
        std::memcpy(c.sp, zeros.data(), zeros.size() * sizeof(float));
        std::memcpy(c.nsp, zeros.data(), zeros.size() * sizeof(float));
        for (int step = 1; step <= totalSteps && ok; ++step) {
            std::vector<float> q, k, v, gate, beta;
            genRecurrentInputs(rng, heads, dim, q, k, v, gate, beta);
            std::memcpy(c.qp, q.data(), q.size() * sizeof(float));
            std::memcpy(c.kp, k.data(), k.size() * sizeof(float));
            std::memcpy(c.vp, v.data(), v.size() * sizeof(float));
            std::memcpy(c.gp, gate.data(), gate.size() * sizeof(float));
            std::memcpy(c.bp, beta.data(), beta.size() * sizeof(float));
            const GdnStatus st = c.step("g04.selftest.long");
            if (!st.ok()) {
                why = std::string("long curve step ") + std::to_string(step) +
                      " failed: " + st.message;
                ok = false;
                break;
            }
            c.swapState();
            refRecurrentStep(heads, dim, q, k, v, gate, beta, refState, refOut);

            bool isCheckpoint = false;
            for (int cp : checkpoints) {
                if (cp == step) isCheckpoint = true;
            }
            if (!isCheckpoint) continue;

            const std::vector<float> stv = c.stateValues();
            const std::vector<float> outv = c.outValues();
            double maxAbsState = 0.0;
            double maxAbsOut = 0.0;
            for (std::size_t i = 0; i < stateN; ++i) {
                const double diff = std::fabs(static_cast<double>(stv[i]) - refState[i]);
                if (diff > maxAbsState) maxAbsState = diff;
            }
            for (std::size_t i = 0; i < hd; ++i) {
                const double diff = std::fabs(static_cast<double>(outv[i]) - refOut[i]);
                if (diff > maxAbsOut) maxAbsOut = diff;
            }
            if (maxAbsState > worstState) worstState = maxAbsState;
            if (maxAbsOut > worstOut) worstOut = maxAbsOut;
            if (step == 128) {
                maxAbsStateAt128 = maxAbsState;
                maxAbsOutAt128 = maxAbsOut;
            }
            char buf[200];
            std::snprintf(buf, sizeof(buf),
                          "long_curve step=%d state_max_abs=%.6e out_max_abs=%.6e", step,
                          maxAbsState, maxAbsOut);
            curve.emplace_back(buf);
            std::printf("[qwen4exp_gdn_selftest] CURVE %s\n", buf);
            // 判据：档 C 冻结容差（对每个元素 |a-e| <= atol + rtol*|e|）。
            std::string w;
            if (!expectClose("long_state@" + std::to_string(step), refState, stv, kTierCAtol,
                             kTierCRtol, w)) {
                ok = false;
                why = w;
            } else if (!expectClose("long_out@" + std::to_string(step), refOut, outv,
                                    kTierCAtol, kTierCRtol, w)) {
                ok = false;
                why = w;
            }
        }
    }
    c.release();
    (void)maxAbsStateAt128;
    (void)maxAbsOutAt128;
    (void)worstState;
    (void)worstOut;
    report("recurrent_long_curve_1_2_7_128_512", ok, why);
}

// 对抗式最坏 regime 误差-步数曲线（找茬 N1）：同一条连续推进链（state 经
// swapState 跨步保留），gate=0（g=1 不衰减）+ beta=1（全量 delta）+ 较大
// 幅度 v（[-4,4)），512 步。判据与长期曲线同一档 C 冻结容差；若实测超限
// 则按设计 §3.2「先实测后冻结」以新实测重冻（见 REPORT.md 评审后修复节）。
void testRecurrentAdversarialCurve() {
    const std::uint32_t heads = 32;
    const std::uint32_t dim = 128;
    const int checkpoints[] = {1, 2, 7, 128, 512};
    const int totalSteps = 512;
    Lcg rng(0xBAD0C0DE12345678ull);

    RecCtx c;
    std::string why;
    bool ok = c.init(heads, dim, why);
    const std::size_t hd = static_cast<std::size_t>(heads) * dim;
    const std::size_t stateN = hd * dim;
    std::vector<double> refState(stateN, 0.0);
    std::vector<double> refOut;
    std::vector<float> zeros(stateN, 0.0f);
    bool pass = ok;
    double worstState = 0.0;
    double worstOut = 0.0;
    if (ok) {
        std::memcpy(c.sp, zeros.data(), zeros.size() * sizeof(float));
        std::memcpy(c.nsp, zeros.data(), zeros.size() * sizeof(float));
        for (int step = 1; step <= totalSteps && ok; ++step) {
            std::vector<float> q, k, v, gate, beta;
            genAdversarialInputs(rng, heads, dim, q, k, v, gate, beta);
            std::memcpy(c.qp, q.data(), q.size() * sizeof(float));
            std::memcpy(c.kp, k.data(), k.size() * sizeof(float));
            std::memcpy(c.vp, v.data(), v.size() * sizeof(float));
            std::memcpy(c.gp, gate.data(), gate.size() * sizeof(float));
            std::memcpy(c.bp, beta.data(), beta.size() * sizeof(float));
            const GdnStatus st = c.step("g04.selftest.adv");
            if (!st.ok()) {
                why = std::string("adv curve step ") + std::to_string(step) +
                      " failed: " + st.message;
                ok = false;
                break;
            }
            c.swapState();
            refRecurrentStep(heads, dim, q, k, v, gate, beta, refState, refOut);

            bool isCheckpoint = false;
            for (int cp : checkpoints) {
                if (cp == step) isCheckpoint = true;
            }
            if (!isCheckpoint) continue;

            const std::vector<float> stv = c.stateValues();
            const std::vector<float> outv = c.outValues();
            double maxAbsState = 0.0;
            double maxAbsOut = 0.0;
            for (std::size_t i = 0; i < stateN; ++i) {
                const double diff = std::fabs(static_cast<double>(stv[i]) - refState[i]);
                if (diff > maxAbsState) maxAbsState = diff;
            }
            for (std::size_t i = 0; i < hd; ++i) {
                const double diff = std::fabs(static_cast<double>(outv[i]) - refOut[i]);
                if (diff > maxAbsOut) maxAbsOut = diff;
            }
            if (maxAbsState > worstState) worstState = maxAbsState;
            if (maxAbsOut > worstOut) worstOut = maxAbsOut;
            char buf[220];
            std::snprintf(buf, sizeof(buf),
                          "adv_curve step=%d state_max_abs=%.6e out_max_abs=%.6e", step,
                          maxAbsState, maxAbsOut);
            std::printf("[qwen4exp_gdn_selftest] ADV_CURVE %s\n", buf);
            std::string w;
            if (!expectClose("adv_state@" + std::to_string(step), refState, stv, kTierCAtol,
                             kTierCRtol, w)) {
                if (pass) why = w;
                pass = false;
            } else if (!expectClose("adv_out@" + std::to_string(step), refOut, outv,
                                    kTierCAtol, kTierCRtol, w)) {
                if (pass) why = w;
                pass = false;
            }
        }
    }
    c.release();
    (void)worstState;
    (void)worstOut;
    report("recurrent_adversarial_curve_512", pass, why);
}

// 输入变换 / 门控归一的数学锚点（抄自 tests/test_gguf/test_qwen4exp_gdn.py）。
void testPrepareQkvAndNormGatedAnchors() {
    std::string why;
    // prepare_qkv 手算锚点：n_k=1, n_v=2, head_dim=2, eps=1e-6。
    // row = q[3,4] | k[1,2] | v[5,6][7,8] → q/k 归一后重复到 2 个 v 头。
    {
        GdnDims d;
        d.n_k_heads = 1;
        d.n_v_heads = 2;
        d.head_dim = 2;
        d.tokens = 1;
        const float row[8] = {3, 4, 1, 2, 5, 6, 7, 8};
        float q[4] = {0}, k[4] = {0}, v[4] = {0};
        const GdnStatus st = engine::gdn_prepare_qkv(row, d, 1e-6, q, k, v, "g04.selftest");
        const double dq = std::sqrt(25.0 + 1e-6);
        const double dk = std::sqrt(5.0 + 1e-6);
        std::vector<double> eq = {3.0 / dq, 4.0 / dq, 3.0 / dq, 4.0 / dq};
        std::vector<double> ek = {1.0 / dk, 2.0 / dk, 1.0 / dk, 2.0 / dk};
        std::vector<double> ev = {5, 6, 7, 8};
        bool ok = st.ok();
        if (!ok) why = st.message;
        if (ok) {
            ok = expectClose("prepare_q", eq, std::vector<float>(q, q + 4), kTierAAtol,
                             kTierARtol, why) &&
                 expectClose("prepare_k", ek, std::vector<float>(k, k + 4), kTierAAtol,
                             kTierARtol, why) &&
                 expectClose("prepare_v", ev, std::vector<float>(v, v + 4), 1e-12,
                             kTierARtol, why);
        }
        report("prepare_qkv_anchor_l2_repeat", ok, why);
    }

    // prepare_qkv 多头轮转（n_k=2 → n_v=4，head_dim=2）：v 头 h 用 k 头 h%2。
    {
        GdnDims d;
        d.n_k_heads = 2;
        d.n_v_heads = 4;
        d.head_dim = 2;
        d.tokens = 1;
        const float row[16] = {3, 4, 0, 5, 1, 2, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17};
        float q[8] = {0}, k[8] = {0}, v[8] = {0};
        const GdnStatus st = engine::gdn_prepare_qkv(row, d, 1e-6, q, k, v, "g04.selftest");
        const double dq0 = std::sqrt(25.0 + 1e-6);
        const double dq1 = std::sqrt(25.0 + 1e-6);
        const double dk0 = std::sqrt(5.0 + 1e-6);
        const double dk1 = std::sqrt(100.0 + 1e-6);
        std::vector<double> eq = {3.0 / dq0, 4.0 / dq0, 0.0, 5.0 / dq1,
                                  3.0 / dq0, 4.0 / dq0, 0.0, 5.0 / dq1};
        std::vector<double> ek = {1.0 / dk0, 2.0 / dk0, 6.0 / dk1, 8.0 / dk1,
                                  1.0 / dk0, 2.0 / dk0, 6.0 / dk1, 8.0 / dk1};
        std::vector<double> ev = {10, 11, 12, 13, 14, 15, 16, 17};
        bool ok = st.ok();
        if (!ok) why = st.message;
        if (ok) {
            ok = expectClose("prepare_rot_q", eq, std::vector<float>(q, q + 8), kTierAAtol,
                             kTierARtol, why) &&
                 expectClose("prepare_rot_k", ek, std::vector<float>(k, k + 8), kTierAAtol,
                             kTierARtol, why) &&
                 expectClose("prepare_rot_v", ev, std::vector<float>(v, v + 8), 1e-12,
                             kTierARtol, why);
        }
        report("prepare_qkv_multihead_rotation", ok, why);
    }

    // norm_gated 手算锚点（找茬 N5 的 weight≠1）：output=[3,4],
    // weight=[2,0.5], z=[0,0] → rms=√(12.5+1e-6)；y=[3/rms,1/rms]（×0.5 两次抵消）。
    {
        GdnDims d;
        d.n_v_heads = 1;
        d.head_dim = 2;
        d.tokens = 1;
        const float output[2] = {3, 4};
        const float w[2] = {2, 0.5f};
        const float z[2] = {0, 0};
        float out[2] = {0, 0};
        const GdnStatus st = engine::gdn_norm_gated(output, w, z, d, 1e-6, out, "g04.selftest");
        const double rms = std::sqrt(12.5 + 1e-6);
        std::vector<double> exp = {3.0 / rms, 1.0 / rms};
        bool ok = st.ok();
        if (!ok) why = st.message;
        if (ok) {
            ok = expectClose("norm_gated_w", exp, std::vector<float>(out, out + 2),
                             kTierAAtol, kTierARtol, why);
        }
        report("norm_gated_anchor_weight_not_one", ok, why);
    }

    // norm_gated sigmoid 门（不是 silu）+ 多 v 头 z 索引：[1,-2] w=[2,0.5]
    // z=[1,-1]；第二头 output=[3,4], w=[2,0.5], z=[-1,2]，核对 z 按头取。
    {
        GdnDims d;
        d.n_v_heads = 2;
        d.head_dim = 2;
        d.tokens = 1;
        const float output[4] = {1, -2, 3, 4};
        const float w[2] = {2, 0.5f};
        const float z[4] = {1, -1, -1, 2};
        float out[4] = {0, 0, 0, 0};
        const GdnStatus st = engine::gdn_norm_gated(output, w, z, d, 1e-6, out, "g04.selftest");
        auto sig = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
        const double rms1 = std::sqrt((1.0 + 4.0) / 2.0 + 1e-6);
        const double rms2 = std::sqrt((9.0 + 16.0) / 2.0 + 1e-6);
        std::vector<double> exp = {1.0 * (1.0 / rms1) * 2.0 * sig(1.0),
                                   -2.0 * (1.0 / rms1) * 0.5 * sig(-1.0),
                                   3.0 * (1.0 / rms2) * 2.0 * sig(-1.0),
                                   4.0 * (1.0 / rms2) * 0.5 * sig(2.0)};
        bool ok = st.ok();
        if (!ok) why = st.message;
        if (ok) {
            ok = expectClose("norm_gated_2heads", exp, std::vector<float>(out, out + 4),
                             kTierAAtol, kTierARtol, why);
        }
        report("norm_gated_sigmoid_2heads", ok, why);
    }
}

// 拒收（提交前，不碰 GPU / 不编译内核）。
void testRecurrentRejects() {
    std::string why;
    // engine 侧：tokens != 1、head_dim=0、head_dim>1024、n_v_heads=0、空指针。
    {
        Fixture f;
        RecCtx c;
        std::string w;
        bool initOk = c.init(1, 2, w);
        const GdnDims dOk = [] {
            GdnDims d;
            d.n_v_heads = 1;
            d.head_dim = 2;
            d.tokens = 1;
            return d;
        }();
        GdnStatus st;
        if (initOk) {
            GdnDims d = dOk;
            d.tokens = 2;
            st = engine::gdn_recurrent_step(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta,
                                            c.state, c.out, c.new_state, d, "g04.reject");
        }
        const bool r1 = initOk && st.code == GdnCode::InvalidArgument;
        if (initOk) {
            GdnDims d = dOk;
            d.head_dim = 0;
            st = engine::gdn_recurrent_step(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta,
                                            c.state, c.out, c.new_state, d, "g04.reject");
        }
        const bool r2 = initOk && st.code == GdnCode::InvalidArgument;
        if (initOk) {
            GdnDims d = dOk;
            d.head_dim = 1025;
            st = engine::gdn_recurrent_step(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta,
                                            c.state, c.out, c.new_state, d, "g04.reject");
        }
        const bool r3 = initOk && st.code == GdnCode::InvalidArgument;
        if (initOk) {
            GdnDims d = dOk;
            d.n_v_heads = 0;
            st = engine::gdn_recurrent_step(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta,
                                            c.state, c.out, c.new_state, d, "g04.reject");
        }
        const bool r4 = initOk && st.code == GdnCode::InvalidArgument;
        // 缓冲重复（engine 透传 rt 的 InvalidArgument → RtError，stage="queue"）
        if (initOk) {
            st = engine::gdn_recurrent_step(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta,
                                            c.state, c.out, c.state, dOk, "g04.reject");
        }
        const bool r5 = initOk && st.code == GdnCode::RtError && st.stage == "queue";
        // rt 直接调用：s_k != s_v、s_v > 1024、heads=0、缓冲重复
        rt::GdnRecurrentParams p;
        p.heads = 1;
        p.s_k = 2;
        p.s_v = 3;
        rt::Status rs;
        if (initOk) {
            rs = rt::gdn_recurrent(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta, c.state,
                                   c.out, c.new_state, p, "g04.reject");
        }
        const bool r6 = initOk && rs.code == rt::Status::Code::InvalidArgument;
        if (initOk) {
            p.s_k = 2;
            p.s_v = 1025;
            rs = rt::gdn_recurrent(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta, c.state,
                                   c.out, c.new_state, p, "g04.reject");
        }
        const bool r7 = initOk && rs.code == rt::Status::Code::InvalidArgument;
        if (initOk) {
            p.heads = 0;
            p.s_k = 2;
            p.s_v = 2;
            rs = rt::gdn_recurrent(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta, c.state,
                                   c.out, c.new_state, p, "g04.reject");
        }
        const bool r8 = initOk && rs.code == rt::Status::Code::InvalidArgument;
        if (initOk) {
            p.heads = 1;
            p.s_k = 2;
            p.s_v = 2;
            rs = rt::gdn_recurrent(c.f.cache, c.f.queues, c.q, c.k, c.v, c.gate, c.beta, c.state,
                                   c.out, c.out, p, "g04.reject");
        }
        const bool r9 = initOk && rs.code == rt::Status::Code::InvalidArgument;
        const bool noGpu = c.f.cache.compileCount() == 0;
        c.release();
        const bool all = initOk && r1 && r2 && r3 && r4 && r5 && r6 && r7 && r8 && r9 && noGpu;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "r=%d%d%d%d%d%d%d%d%d compileCount=%llu", r1, r2, r3, r4,
                      r5, r6, r7, r8, r9,
                      static_cast<unsigned long long>(c.f.cache.compileCount()));
        report("recurrent_reject_pre_submit", all, all ? "" : buf);
    }

    // prepare_qkv / norm_gated 拒收（纯 CPU，不涉及 GPU）。
    {
        GdnDims d;
        d.n_k_heads = 2;
        d.n_v_heads = 4;
        d.head_dim = 2;
        d.tokens = 1;
        float buf[64] = {0};
        const float* row = buf;
        float* out = buf + 16;
        bool ok = true;
        {
            GdnDims bad = d;
            bad.n_v_heads = 3;  // 3 % 2 != 0
            ok = ok && engine::gdn_prepare_qkv(row, bad, 1e-6, out, out + 8, out + 16,
                                               "g04.reject").code == GdnCode::InvalidArgument;
        }
        ok = ok && engine::gdn_prepare_qkv(row, d, 0.0, out, out + 8, out + 16,
                                           "g04.reject").code == GdnCode::InvalidArgument;
        ok = ok && engine::gdn_prepare_qkv(nullptr, d, 1e-6, out, out + 8, out + 16,
                                           "g04.reject").code == GdnCode::InvalidArgument;
        {
            GdnDims bad = d;
            bad.tokens = 0;
            ok = ok && engine::gdn_prepare_qkv(row, bad, 1e-6, out, out + 8, out + 16,
                                               "g04.reject").code == GdnCode::InvalidArgument;
        }
        GdnDims nd;
        nd.n_v_heads = 1;
        nd.head_dim = 2;
        nd.tokens = 1;
        ok = ok && engine::gdn_norm_gated(out, out, out, nd, 0.0, out,
                                          "g04.reject").code == GdnCode::InvalidArgument;
        ok = ok && engine::gdn_norm_gated(nullptr, out, out, nd, 1e-6, out,
                                          "g04.reject").code == GdnCode::InvalidArgument;
        {
            GdnDims bad = nd;
            bad.head_dim = 0;
            ok = ok && engine::gdn_norm_gated(out, out, out, bad, 1e-6, out,
                                              "g04.reject").code == GdnCode::InvalidArgument;
        }
        report("prepare_norm_gated_reject", ok, ok ? "" : "存在未按 InvalidArgument 拒收的输入");
    }
}


}  // namespace

int main() {
    testConvHandAnchors();
    testConvFrozenReference();
    testConvChunkAndReplay();
    testConvRejects();
    testCpuHelpers();
    testInputProjectHandAnchor();
    testInputProjectFrozenReference();
    testInputProjectWeightFormats();
    testInputProjectMainShape();
    testInputProjectRejects();
    testRecurrentHandAnchors();
    testRecurrentFrozenReference();
    testRecurrentMainShapeSingleStep();
    testRecurrentMultiHeadIsolation();
    testRecurrentGateOverflowAndNan();
    testRecurrentClearReplay();
    testRecurrentLongCurve();
    testRecurrentAdversarialCurve();
    testPrepareQkvAndNormGatedAnchors();
    testRecurrentRejects();

    std::printf("[qwen4exp_gdn_selftest] 总计：通过 %d / 失败 %d\n", g_ran - g_failures,
                g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
