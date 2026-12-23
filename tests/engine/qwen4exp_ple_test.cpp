// tests/engine/qwen4exp_ple_test.cpp —— G02 的 PLE 自测（qwen4exp_ple_selftest）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.1/§2.4（PLE 只在层 1、attn 前
// 注入，8 步）、§5.2（PLE n-gram 哈希 + PLE 注入）、§7.2 G02 行、§9 G02 验收、
// §10.1-⑥（卷积 dilation/历史）、§10.2-⑰（位置 0 前导 token 口径）、§3.2
// 容差档 A/B/E。
// 参照（冻结）：gguf/scalar/qwen4exp_ple.py（G00-pre；位置 0/1 真值已钉死）。
//
// 期望值模式：写死锚点/期望值（由 .runs/G02/gen_g02_expectations.py 用冻结
// 参照现算后内嵌；哈希锚点与真实 KV 行号由 Python 参照直接算出）。输入是
// float32 精确十六进制浮点，期望是 f64 参照值。
//
// 覆盖：
//   - CPU：ple_context 手算锚点（位置 0 = [token, 248044, 248044]、位置 1、
//     EOS 截断/缺失/248046 普通 token/当前 token 是 EOS 不截断/n_gram=4 多前驱）；
//     ple_hash_rows 手算锚点（[2,109,202,311]）、真实 KV 16 行号（整数精确，档 E）、
//     uint64 回绕、确定性、非法配置拒收；
//   - GPU 手算锚点（§10.2-⑳）：n_embd=2, hc=2, ple_dim=2 的完整注入图闭式值，
//     gate / gated / normalized / conv_out / 最终 out / 新历史逐项对拍；
//   - GPU 合成用例（PleA：T=3, hc=4, n_embd=4, ple_dim=4, 非零历史 9 步）：
//     key_norm / gate / gated / normalized / conv_out / out / hist_out 分别对拍
//     （复合档按生成脚本算的档 A/B 最坏传播界；纯输出的档 A 边界另见 hc 测试）；
//   - 卷积切块 prefill（§10.1-⑥）：T=3 单块 vs 1+2 / 2+1 分块（conv 历史 9 步
//     跨块滚动）逐位一致；清零历史重放两次逐位一致；
//   - 卷积内核手算锚点（含非零历史参与某 tap、BF16 核权重路径、silu）与
//     ple_gate 的 s=0 锚点（gate=0.5）；
//   - 边界/非法：空输入（tokens=0）、非法几何、hist_len 不符、缓冲别名/缺失、
//     重复运行逐位一致。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "qwen4exp_ple.hpp"
#include "qwen4exp_kernels_hc.hpp"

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

using engine::PleHashConfig;
using engine::PleInjectParams;
using engine::PleInjectTrace;
using engine::PleInjectWeights;
using engine::Qwen4expCode;
using engine::Qwen4expStatus;

constexpr const char* kTask = "g02.ple.selftest";
constexpr double kRtolA = 2e-6;
constexpr double kAtolA = 1e-12;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure,
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_ple_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_ple_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_ple_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

// ------------- 内嵌期望值（由 .runs/G02/gen_g02_expectations.py 生成） -------------
static const float kPleA_hidden[] = {
    -0x1.4461420000000p-1f, -0x1.62c52e0000000p-1f, -0x1.75b3500000000p-1f, -0x1.7c57d00000000p-1f, -0x1.76a5e40000000p-1f, -0x1.6556800000000p-1f,
    -0x1.49d5f60000000p-1f, -0x1.26222c0000000p-1f, -0x1.f939780000000p-2f, -0x1.9faa8a0000000p-2f, -0x1.44a1de0000000p-2f, -0x1.d951ec0000000p-3f,
    -0x1.36d7560000000p-3f, -0x1.4dcbde0000000p-4f, -0x1.5fd9760000000p-6f, 0x1.d061560000000p-6f, 0x1.1b7b040000000p-4f, 0x1.a73a100000000p-4f,
    0x1.1181880000000p-3f, 0x1.4dcfe20000000p-3f, 0x1.8ea9e80000000p-3f, 0x1.d925540000000p-3f, 0x1.184f880000000p-2f, 0x1.4b1df60000000p-2f,
    0x1.8451d60000000p-2f, 0x1.c1fef00000000p-2f, 0x1.008c500000000p-1f, 0x1.1ed7fc0000000p-1f, 0x1.39a56c0000000p-1f, 0x1.4ea5ba0000000p-1f,
    0x1.5baf800000000p-1f, 0x1.5ef43c0000000p-1f, 0x1.572edc0000000p-1f, 0x1.43c6e40000000p-1f, 0x1.24e4b40000000p-1f, 0x1.f6ea0c0000000p-2f,
    0x1.9236280000000p-2f, 0x1.20253c0000000p-2f, 0x1.4c11f40000000p-3f, 0x1.4d1c040000000p-5f, -0x1.3d2f3a0000000p-4f, -0x1.7ef44a0000000p-3f,
    -0x1.2277800000000p-2f, -0x1.74fff20000000p-2f, -0x1.b5309e0000000p-2f, -0x1.e29bf60000000p-2f, -0x1.fe3b8a0000000p-2f, -0x1.0520ac0000000p-1f,
};
static const float kPleA_ple_emb[] = {
    -0x1.b488be0000000p-1f, -0x1.ae07960000000p-1f, -0x1.993ddc0000000p-1f, -0x1.76c9c60000000p-1f, -0x1.4829860000000p-1f, -0x1.0f9e9c0000000p-1f,
    -0x1.a0007e0000000p-2f, -0x1.1902060000000p-2f, -0x1.21b4fc0000000p-3f, -0x1.ba050e0000000p-7f, 0x1.aa95260000000p-4f, 0x1.a887980000000p-3f,
};
static const float kPleA_key[] = {
    -0x1.c2fd820000000p-2f, -0x1.846a940000000p-2f, -0x1.35eb360000000p-2f, -0x1.b4be940000000p-3f, -0x1.d677980000000p-4f, -0x1.8597020000000p-7f,
    0x1.74618e0000000p-4f, 0x1.82bf0c0000000p-3f, 0x1.1c3fd60000000p-2f, 0x1.6a0eea0000000p-2f, 0x1.a824a00000000p-2f, 0x1.d507660000000p-2f,
    0x1.f07d080000000p-2f, 0x1.fb7eb80000000p-2f, 0x1.f811ca0000000p-2f, 0x1.e9091e0000000p-2f, 0x1.d1b56c0000000p-2f, 0x1.b58c3a0000000p-2f,
    0x1.97ce1c0000000p-2f, 0x1.7b34e00000000p-2f, 0x1.61b17e0000000p-2f, 0x1.4c40200000000p-2f, 0x1.3ad6540000000p-2f, 0x1.2c6d140000000p-2f,
    0x1.1f25700000000p-2f, 0x1.10843a0000000p-2f, 0x1.fb7d920000000p-3f, 0x1.c8225a0000000p-3f, 0x1.822ab80000000p-3f, 0x1.2625520000000p-3f,
    0x1.64f6960000000p-4f, 0x1.3e1e040000000p-6f, -0x1.dc75ea0000000p-5f, -0x1.2511c40000000p-3f, -0x1.db20660000000p-3f, -0x1.48779a0000000p-2f,
    -0x1.9eb3ba0000000p-2f, -0x1.ebb8140000000p-2f, -0x1.15ab0c0000000p-1f, -0x1.2d0ad60000000p-1f, -0x1.3abf3e0000000p-1f, -0x1.3e25e60000000p-1f,
    -0x1.3742c40000000p-1f, -0x1.26be500000000p-1f, -0x1.0dd5720000000p-1f, -0x1.dc797a0000000p-2f, -0x1.93f36e0000000p-2f, -0x1.466b980000000p-2f,
    -0x1.f03c800000000p-3f, -0x1.59aed00000000p-3f, -0x1.9e97e20000000p-4f, -0x1.55174c0000000p-5f, 0x1.25cffc0000000p-7f, 0x1.9f25420000000p-5f,
    0x1.5a5f0a0000000p-4f, 0x1.ccc31c0000000p-4f, 0x1.1848980000000p-3f, 0x1.48406c0000000p-3f, 0x1.7b68f40000000p-3f, 0x1.b5ff400000000p-3f,
    0x1.faceba0000000p-3f, 0x1.25645c0000000p-2f, 0x1.52668c0000000p-2f, 0x1.82d4cc0000000p-2f,
};
static const float kPleA_value[] = {
    -0x1.a8b4980000000p-4f, -0x1.1228ea0000000p-6f, 0x1.3daa420000000p-4f, 0x1.66bfd40000000p-3f, 0x1.16209c0000000p-2f, 0x1.72e8880000000p-2f,
    0x1.c52c8a0000000p-2f, 0x1.047b660000000p-1f, 0x1.1d9b4e0000000p-1f, 0x1.2cfe520000000p-1f, 0x1.324ed60000000p-1f, 0x1.2ddca20000000p-1f,
    0x1.2091b00000000p-1f, 0x1.0bd9ce0000000p-1f, 0x1.e2fe680000000p-2f, 0x1.a6ff640000000p-2f,
};
static const float kPleA_norm_key[] = {
    0x1.b65ac80000000p-1f, 0x1.bd42b00000000p-1f, 0x1.c7ae700000000p-1f, 0x1.d511840000000p-1f, 0x1.e4b76e0000000p-1f, 0x1.f5cd340000000p-1f,
    0x1.03b63e0000000p+0f, 0x1.0c53d60000000p+0f, 0x1.144b380000000p+0f, 0x1.1b30fc0000000p+0f, 0x1.20a8220000000p+0f, 0x1.2466fa0000000p+0f,
    0x1.263b040000000p+0f, 0x1.260b9a0000000p+0f, 0x1.23db3c0000000p+0f, 0x1.1fc76a0000000p+0f,
};
static const float kPleA_norm_query[] = {
    0x1.c9d0840000000p-1f, 0x1.d7a6360000000p-1f, 0x1.e79bf40000000p-1f, 0x1.f8da8e0000000p-1f, 0x1.053cc00000000p+0f, 0x1.0dc59c0000000p+0f,
    0x1.1594ca0000000p+0f, 0x1.1c40fe0000000p+0f, 0x1.2170400000000p+0f, 0x1.24dcaa0000000p+0f, 0x1.2658140000000p+0f, 0x1.25ce820000000p+0f,
    0x1.2347320000000p+0f, 0x1.1ee43c0000000p+0f, 0x1.18e0c40000000p+0f, 0x1.118de00000000p+0f,
};
static const float kPleA_norm_conv[] = {
    0x1.ea8a780000000p-1f, 0x1.fbead40000000p-1f, 0x1.06c11e0000000p+0f, 0x1.0f31c00000000p+0f, 0x1.16d5860000000p+0f, 0x1.1d456e0000000p+0f,
    0x1.222aae0000000p+0f, 0x1.2543420000000p+0f, 0x1.2665700000000p+0f, 0x1.2581ee0000000p+0f, 0x1.22a4b60000000p+0f, 0x1.1df4660000000p+0f,
    0x1.17b0380000000p+0f, 0x1.102ca80000000p+0f, 0x1.07cf020000000p+0f, 0x1.fe102a0000000p-1f,
};
static const float kPleA_conv1d[] = {
    0x1.beb26e0000000p-3f, 0x1.7d69100000000p-3f, 0x1.2750000000000p-3f, 0x1.7486420000000p-4f, 0x1.b1c02a0000000p-6f, -0x1.8a4fe80000000p-5f,
    -0x1.0ba5b00000000p-3f, -0x1.be85e80000000p-3f, -0x1.399ac00000000p-2f, -0x1.9064b40000000p-2f, -0x1.df103a0000000p-2f, -0x1.10a8840000000p-1f,
    -0x1.29bd1c0000000p-1f, -0x1.3966420000000p-1f, -0x1.3ed84c0000000p-1f, -0x1.39ebec0000000p-1f, -0x1.2b20560000000p-1f, -0x1.138f0e0000000p-1f,
    -0x1.e9a4b80000000p-2f, -0x1.a1c1fc0000000p-2f, -0x1.53c4ce0000000p-2f, -0x1.03ff540000000p-2f, -0x1.6cd5f20000000p-3f, -0x1.b95c6e0000000p-4f,
    -0x1.714f5a0000000p-5f, 0x1.18d9e20000000p-7f, 0x1.b20cfa0000000p-5f, 0x1.6c64da0000000p-4f, 0x1.e4082c0000000p-4f, 0x1.24a4680000000p-3f,
    0x1.5363f40000000p-3f, 0x1.838a260000000p-3f, 0x1.b9aa680000000p-3f, 0x1.f90cd20000000p-3f, 0x1.219cd20000000p-2f, 0x1.4bd9900000000p-2f,
    0x1.79f28e0000000p-2f, 0x1.a9a6280000000p-2f, 0x1.d7e8f80000000p-2f, 0x1.0094d60000000p-1f, 0x1.10d23c0000000p-1f, 0x1.1adf160000000p-1f,
    0x1.1d2f420000000p-1f, 0x1.16a0560000000p-1f, 0x1.06994e0000000p-1f, 0x1.da3cca0000000p-2f, 0x1.95ae660000000p-2f, 0x1.420cca0000000p-2f,
    0x1.c5ce820000000p-3f, 0x1.f24cde0000000p-4f, 0x1.3d6f560000000p-6f, -0x1.49d5a40000000p-4f, -0x1.638fe80000000p-3f, -0x1.063d2a0000000p-2f,
    -0x1.4ce0640000000p-2f, -0x1.83ddfc0000000p-2f, -0x1.aa9aa80000000p-2f, -0x1.c1ae420000000p-2f, -0x1.cac2ca0000000p-2f, -0x1.c85b1c0000000p-2f,
    -0x1.bd87060000000p-2f, -0x1.ad8c5e0000000p-2f, -0x1.9b8d6c0000000p-2f, -0x1.8a357c0000000p-2f,
};
static const float kPleA_hist_in[] = {
    -0x1.c9cb5a0000000p-5f, 0x1.5f6c660000000p-8f, 0x1.0ebb320000000p-4f, 0x1.edb05a0000000p-4f, 0x1.4eca780000000p-3f, 0x1.86d21e0000000p-3f,
    0x1.9997b40000000p-3f, 0x1.8551180000000p-3f, 0x1.4bed200000000p-3f, 0x1.e5c8da0000000p-4f, 0x1.0567c60000000p-4f, 0x1.83619c0000000p-9f,
    -0x1.dcb23c0000000p-5f, -0x1.d2145a0000000p-4f, -0x1.44b0680000000p-3f, -0x1.8162880000000p-3f, 0x1.9049bc0000000p-5f, 0x1.b0ef480000000p-4f,
    0x1.3839ea0000000p-3f, 0x1.7a383e0000000p-3f, 0x1.98280a0000000p-3f, 0x1.8f2eb20000000p-3f, 0x1.6027360000000p-3f, 0x1.0f8d5c0000000p-3f,
    0x1.4a20720000000p-4f, 0x1.56b5640000000p-6f, -0x1.4de16e0000000p-5f, -0x1.93a4920000000p-4f, -0x1.2ceeb60000000p-3f, -0x1.735ad20000000p-3f,
    -0x1.965ff00000000p-3f, -0x1.92a7660000000p-3f, 0x1.1f225e0000000p-3f, 0x1.6a8ea00000000p-3f, 0x1.936a9a0000000p-3f, 0x1.95d11c0000000p-3f,
    0x1.7187920000000p-3f, 0x1.2a03960000000p-3f, 0x1.8c2d040000000p-4f, 0x1.3d1c360000000p-5f, -0x1.78b9860000000p-6f, -0x1.51f05c0000000p-4f,
    -0x1.12bd6e0000000p-3f, -0x1.6251980000000p-3f, -0x1.901e8a0000000p-3f, -0x1.97c67c0000000p-3f, -0x1.788e960000000p-3f, -0x1.3570bc0000000p-3f,
    0x1.8b69320000000p-3f, 0x1.992a980000000p-3f, 0x1.7fea320000000p-3f, 0x1.4210460000000p-3f, 0x1.cb04a40000000p-4f, 0x1.cc4c9c0000000p-5f,
    -0x1.4a8e260000000p-8f, -0x1.0d7fde0000000p-4f, -0x1.eca5a80000000p-4f, -0x1.4e6a260000000p-3f, -0x1.86a0000000000p-3f, -0x1.9998920000000p-3f,
    -0x1.8584de0000000p-3f, -0x1.4c4ede0000000p-3f, -0x1.e6d5a20000000p-4f, -0x1.06a43c0000000p-4f, 0x1.8b31440000000p-3f, 0x1.5781920000000p-3f,
    0x1.03128a0000000p-3f, 0x1.2be1960000000p-4f, 0x1.a83b640000000p-7f, -0x1.8dc1d80000000p-5f, -0x1.afd3980000000p-4f, -0x1.37cdba0000000p-3f,
    -0x1.79f8040000000p-3f, -0x1.9819e60000000p-3f, -0x1.8f53fe0000000p-3f, -0x1.607c640000000p-3f, -0x1.100a4c0000000p-3f, -0x1.4b52040000000p-4f,
    -0x1.5be5f80000000p-6f, 0x1.4b53560000000p-5f, 0x1.1e89ea0000000p-3f, 0x1.6f2f740000000p-4f, 0x1.f927620000000p-6f, -0x1.fa97700000000p-6f,
    -0x1.6f82b20000000p-4f, -0x1.1eab2e0000000p-3f, -0x1.6a40ce0000000p-3f, -0x1.934d900000000p-3f, -0x1.95e7a00000000p-3f, -0x1.71cf7e0000000p-3f,
    -0x1.2a76100000000p-3f, -0x1.8d513c0000000p-4f, -0x1.3fab7c0000000p-5f, 0x1.738a400000000p-6f, 0x1.50bffc0000000p-4f, 0x1.12417a0000000p-3f,
    0x1.8d0d260000000p-5f, -0x1.ab22dc0000000p-7f, -0x1.2c383e0000000p-4f, -0x1.03369a0000000p-3f, -0x1.579aee0000000p-3f, -0x1.8b3d7e0000000p-3f,
    -0x1.9932240000000p-3f, -0x1.8024460000000p-3f, -0x1.42775a0000000p-3f, -0x1.cc19240000000p-4f, -0x1.cecd900000000p-5f, 0x1.35afae0000000p-8f,
    0x1.0c445e0000000p-4f, 0x1.eb9aa40000000p-4f, 0x1.4e099c0000000p-3f, 0x1.866da20000000p-3f, -0x1.ccff5a0000000p-5f, -0x1.cb51c40000000p-4f,
    -0x1.422d080000000p-3f, -0x1.7ffa6a0000000p-3f, -0x1.992cba0000000p-3f, -0x1.8b5d0a0000000p-3f, -0x1.57dc6c0000000p-3f, -0x1.0393d00000000p-3f,
    -0x1.2d184e0000000p-4f, -0x1.b2a5ae0000000p-7f, 0x1.8b39b00000000p-5f, 0x1.aeb7a00000000p-4f, 0x1.3761540000000p-3f, 0x1.79b78a0000000p-3f,
    0x1.980b7e0000000p-3f, 0x1.8f79060000000p-3f, -0x1.2a23860000000p-3f, -0x1.719ba60000000p-3f, -0x1.95d76a0000000p-3f, -0x1.9362880000000p-3f,
    -0x1.6a78f40000000p-3f, -0x1.1f01280000000p-3f, -0x1.7059e80000000p-4f, -0x1.fe4f440000000p-6f, 0x1.f56f520000000p-6f, 0x1.6e58120000000p-4f,
    0x1.1e33ce0000000p-3f, 0x1.69f2be0000000p-3f, 0x1.9330420000000p-3f, 0x1.95fde00000000p-3f, 0x1.72172c0000000p-3f, 0x1.2ae8560000000p-3f,
};
static const double kPleA_expected_key_norm[] = {
    0.8267181040952508, -0.0791863551145691, -0.9442963389488755, -1.2739329936505008, -1.3236064765767939, -1.0538408961627321,
    -0.8744723740976299, -0.4006446910487304, 0.43196901661206877, 1.2100167804126059, 1.4940906303426815, 1.0760628287168075,
    0.8501655896452267, -0.3698802833489631, -1.0197544757200145, -1.79476969632877, 0.8744327185357235, -0.01179368490496452,
    -0.9014342603852441, -1.2730240661063656, -1.3188300863621572, -1.0462374214021442, -0.872816473632944, -0.44421796773071026,
    0.3773456438677346, 1.1728413449800419, 1.50585404809175, 1.1250099632320587, 0.9736394015189469, -0.3201683029545461,
    -0.9960001550335984, -1.7564614843590254, -0.1038372958526064, 0.8254792674735381, 1.2219206328800496, 1.0029532399170713,
    1.294923908580097, 1.1027078942741562, 0.827785907736779, -0.4618857786536796, -1.03966113924936, -1.5170376418630698,
    -1.1780242574893742, -0.3599477724057418, 0.4347792348565027, 0.7543318136798953, 1.044781034336525, 1.8069865357541506,
};
static const double kPleA_expected_gate[] = {
    0.7138475151851141, 0.8032021991193307, 0.1860659774484884, 0.2884822820681856, 0.26054381139807176, 0.207402784334454,
    0.8278545026342372, 0.25029710070448324, 0.7592053463032788, 0.7986505757801177, 0.7978576323854799, 0.18159996295556685,
};
static const double kPleA_expected_gated[] = {
    -0.0626449046621804, -0.9008361380576886, -1.3414088034750256, -1.1416698918373276, -0.07048637715750271, -1.0135968140849652,
    -1.5093174353766219, -1.284576535304289, -0.016328536795583465, -0.23480498703586516, -0.34964125372330307, -0.29757885238717446,
    -0.025316254063311158, -0.3640487069692784, -0.5420943052697751, -0.46137519394511556, -0.001105332650532048, -0.17864033201890686,
    -0.27988715853359275, -0.24588880843829233, -0.0008798868340260468, -0.14220449933675455, -0.2228008244288526, -0.19573684453731166,
    -0.003512094978350977, -0.5676135710933322, -0.889316246577531, -0.7812895501939151, -0.001061861942748186, -0.17161473509306915,
    -0.26887970944103873, -0.23621845215794726, 0.045006743389800485, 0.08217812051113382, 0.07415894120731342, 0.03641642176920408,
    0.04734511117087602, 0.08644776223233701, 0.07801193890803475, 0.03830847129230871, 0.0472981043892999, 0.08636193222842524,
    0.07793448444479896, 0.03827043657450958, 0.01076549707155714, 0.019656794717326082, 0.01773862768702425, 0.008710714270470881,
};
static const double kPleA_expected_normalized[] = {
    -0.06064241581761784, -0.9029305073137096, -1.3910944222040527, -1.2219872707238737, -0.06894093443486103, -1.0142600264842785,
    -1.5362231834739566, -1.321426404938553, -0.07278811790755502, -1.0435362434802076, -1.5387359437513755, -1.2884875804419003,
    -0.06915196413657496, -0.9676928210010076, -1.3966723158396162, -1.1491557029400623, -0.0051261522093697855, -0.8578192762109266,
    -1.3905486485195928, -1.2608767991592826, -0.005827592573409127, -0.9635800418954225, -1.5356099061461588, -1.3634711857953352,
    -0.006152946211476396, -0.9914176284892909, -1.5381592515477738, -1.3295168124835175, -0.005845480740778556, -0.9193475098863509,
    -1.3961266380542312, -1.1857293196830843, 0.6902898624026326, 1.3050522380790142, 1.2184904855022416, 0.6175705377229519,
    0.7847611259862899, 1.4659804992666978, 1.3456284561988667, 0.6678334723618987, 0.8285596765867189, 1.5083058266183653,
    1.3478387381640524, 0.6511910550484177, 0.7854989813656745, 1.3957164366552637, 1.2208046162160846, 0.5795419378277941,
};
static const double kPleA_expected_conv_out[] = {
    0.012780033465431441, 0.1034594833787412, 0.45261293604734343, 0.43648979007390587, -0.02317096920437971, 0.03413391905358236,
    -0.07206067825198942, -0.11617738380183233, -0.03042791730601271, -0.21234985971952097, -0.2640651187369834, -0.18732490443677927,
    -0.014384375129641518, 0.2317448613571411, 0.4412703510327521, 0.2925349619799278, 0.01936823165940489, 0.1078178966642283,
    0.4825827743453589, 0.4989887879097527, -0.012582859623587224, 0.04477985682963348, -0.07115236250617171, -0.12236520486160316,
    -0.024809746523026192, -0.20774212428983244, -0.2640121118211569, -0.19050983050152773, -0.022138472352548916, 0.19893737916654822,
    0.4070381667411555, 0.27238712571232454, 0.051632917514274596, -0.11341060385370466, -0.21863712107929398, -0.14543638422967683,
    -0.12506616598152998, -0.06757071489697779, 0.05750628249591281, 0.05120525567010234, 0.12408491321201259, 0.4608070970894128,
    0.4345667604599433, 0.07555364602337529, -0.05085360989181247, -0.20459940006091984, -0.20919729095401868, -0.11769042364247144,
};
static const double kPleA_expected_out[] = {
    -0.6834193894195578, -1.4902872663084334, -1.618679538234567, -1.448037557970697, -0.825391741389043, -1.677388462658336,
    -2.225588631035075, -1.975233379822369, -0.54013974248508, -0.8530788391507872, -0.9307300967778371, -0.7160170416502325,
    -0.19147853739893872, -0.21379709663781402, -0.12229914080850185, -0.1404967127692735, 0.08747201272595201, 0.03250442173531777,
    0.33624345831436014, 0.41609414071966744, 0.18119726149603055, 0.13360358649106313, -0.020212299293117575, 0.005254430007441996,
    0.35089658782563393, -0.33590662349900935, -0.652257858978522, -0.4115578006859824, 0.589389859453177, 0.6809307874030994,
    0.8172317910403512, 0.7216257839593456, 0.7669190445634378, 0.601144306704121, 0.4275791864991742, 0.38210723051361783,
    0.31506365988813756, 0.300269085203859, 0.29766183927237105, 0.13017649991592134, 0.0939454007166041, 0.36017964740846764,
    0.22884226358150006, -0.25043352128585844, -0.46703138517247395, -0.6562406741054193, -0.689732661765911, -0.6189946009964513,
};
static const double kPleA_expected_hist_out[] = {
    0.19307173788547516, 0.19978827238082886, 0.18745841085910797, 0.15725760161876678, 0.11206497251987457, 0.05618887394666672,
    -0.005043873097747564, -0.06579577177762985, -0.12027516961097717, -0.1632883995771408, -0.19073486328125, -0.19999803602695465,
    -0.19019483029842377, -0.1622598022222519, -0.11885607987642288, -0.06412146985530853, 0.1929650604724884, 0.16772760450839996,
    0.126500204205513, 0.07321318238973618, 0.012946533039212227, -0.04855434596538544, -0.10542640089988708, -0.1522478610277176,
    -0.1845550835132599, -0.1992681473493576, -0.19498442113399506, -0.17211225628852844, -0.1328321397304535, -0.0808887630701065,
    -0.021234028041362762, 0.04044501110911369, 0.139911487698555, 0.08964486420154572, 0.030832143500447273, -0.030919894576072693,
    -0.08972425013780594, -0.1399749368429184, -0.17688141763210297, -0.19692528247833252, -0.1981956958770752, -0.1805715411901474,
    -0.14573299884796143, -0.09700129926204681, -0.03902219980955124, 0.02267700433731079, 0.0822143405675888, 0.13391394913196564,
    0.04846818372607231, -0.013035161420702934, -0.07329582422971725, -0.1265689879655838, -0.1677759736776352, -0.19298838078975677,
    -0.19980266690254211, -0.18756918609142303, -0.1574542075395584, -0.1123286634683609, -0.05649450421333313, 0.004725437145680189,
    0.06549488753080368, 0.12002052366733551, 0.16310426592826843, 0.19063879549503326, -0.05627410486340523, -0.1121385246515274,
    -0.15731245279312134, -0.1874893456697464, -0.19979234039783478, -0.19304855167865753, -0.16790089011192322, -0.1267467737197876,
    -0.07350950688123703, -0.01326437946408987, 0.04824528098106384, 0.1051555871963501, 0.15204110741615295, 0.18443210422992706,
    0.19924066960811615, 0.1950550526380539, -0.14557556807994843, -0.18047265708446503, -0.19816477596759796, -0.1969652771949768,
    -0.17698851227760315, -0.1401389241218567, -0.0899294912815094, -0.031146828085184097, 0.030605154111981392, 0.08943945914506912,
    0.1397472470998764, 0.17673252522945404, 0.1968693882226944, 0.19823813438415527, 0.18070825934410095, 0.14595095813274384,
    -0.06064241581761784, -0.9029305073137096, -1.3910944222040527, -1.2219872707238737, -0.06894093443486103, -1.0142600264842785,
    -1.5362231834739566, -1.321426404938553, -0.07278811790755502, -1.0435362434802076, -1.5387359437513755, -1.2884875804419003,
    -0.06915196413657496, -0.9676928210010076, -1.3966723158396162, -1.1491557029400623, -0.0051261522093697855, -0.8578192762109266,
    -1.3905486485195928, -1.2608767991592826, -0.005827592573409127, -0.9635800418954225, -1.5356099061461588, -1.3634711857953352,
    -0.006152946211476396, -0.9914176284892909, -1.5381592515477738, -1.3295168124835175, -0.005845480740778556, -0.9193475098863509,
    -1.3961266380542312, -1.1857293196830843, 0.6902898624026326, 1.3050522380790142, 1.2184904855022416, 0.6175705377229519,
    0.7847611259862899, 1.4659804992666978, 1.3456284561988667, 0.6678334723618987, 0.8285596765867189, 1.5083058266183653,
    1.3478387381640524, 0.6511910550484177, 0.7854989813656745, 1.3957164366552637, 1.2208046162160846, 0.5795419378277941,
};
static const double kPleA_atol_key_norm = 0.00014584288394930162;
static const double kPleA_atol_gate = 2.446384909223997e-05;
static const double kPleA_atol_gated = 1.185043159801559e-05;
static const double kPleA_atol_normalized = 0.0003909484013311847;
static const double kPleA_atol_conv_out = 0.0001701061722372234;
static const double kPleA_atol_out = 0.0001739512842020417;

// ------------- GPU 夹具与比对 -------------

struct Fixture {
    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    rt::QueueId queue = 0;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queue = queues.createQueue(kTask);
    }

    rt::BufferId alloc(std::size_t count, float** outPtr = nullptr) {
        rt::BufferDesc desc;
        desc.bytes = static_cast<rt::Bytes>(count) * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* ptr = nullptr;
        rt::Bytes bytes = 0;
        const rt::Status st = pool.allocate(desc, id, ptr, bytes, kTask);
        if (st.code != rt::Status::Code::Ok) {
            return 0;
        }
        if (outPtr != nullptr) {
            *outPtr = static_cast<float*>(ptr);
        }
        return id;
    }

    rt::BufferId upload(const float* src, std::size_t count, float** outPtr = nullptr) {
        float* ptr = nullptr;
        const rt::BufferId id = alloc(count, &ptr);
        if (id == 0) {
            return 0;
        }
        std::memcpy(ptr, src, count * sizeof(float));
        if (outPtr != nullptr) {
            *outPtr = ptr;
        }
        return id;
    }

    rt::BufferId uploadBytes(const void* src, std::size_t bytes, float** outPtr = nullptr) {
        rt::BufferDesc desc;
        desc.bytes = static_cast<rt::Bytes>(bytes);
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = pool.allocate(desc, id, ptr, outBytes, kTask);
        if (st.code != rt::Status::Code::Ok) {
            return 0;
        }
        std::memcpy(ptr, src, bytes);
        if (outPtr != nullptr) {
            *outPtr = static_cast<float*>(ptr);
        }
        return id;
    }
};

struct CompareStats {
    double maxAbs = 0.0;
    double maxRel = 0.0;
    std::size_t bad = 0;
    std::size_t badIdx = 0;
    double badActual = 0.0;
    double badExpected = 0.0;
    double badLimit = 0.0;
};

CompareStats compareArrays(const float* actual, const double* expected, std::size_t n,
                           double atol, double rtol) {
    CompareStats stats;
    for (std::size_t i = 0; i < n; ++i) {
        const double got = static_cast<double>(actual[i]);
        const double want = expected[i];
        if (std::isnan(got) && std::isnan(want)) {
            continue;
        }
        const double diff = std::fabs(got - want);
        const double limit = atol + rtol * std::fabs(want);
        const double rel = (std::fabs(want) > 0.0) ? diff / std::fabs(want) : diff;
        if (diff > stats.maxAbs) stats.maxAbs = diff;
        if (rel > stats.maxRel) stats.maxRel = rel;
        const bool ok = (std::isnan(got) == std::isnan(want)) && diff <= limit;
        if (!ok) {
            if (stats.bad == 0) {
                stats.badIdx = i;
                stats.badActual = got;
                stats.badExpected = want;
                stats.badLimit = limit;
            }
            ++stats.bad;
        }
    }
    return stats;
}

std::string compareLine(const char* label, const CompareStats& s, std::size_t n, double atol,
                        double rtol) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%s max_abs=%.3e max_rel=%.3e (n=%zu atol=%.3e rtol=%.3e)", label, s.maxAbs,
                  s.maxRel, n, atol, rtol);
    std::string line(buf);
    if (s.bad > 0) {
        char badBuf[256];
        std::snprintf(badBuf, sizeof(badBuf),
                      " | %zu/%zu over tolerance; first idx=%zu actual=%.9g expected=%.9g limit=%.3e",
                      s.bad, n, s.badIdx, s.badActual, s.badExpected, s.badLimit);
        line += badBuf;
    }
    return line;
}

bool expectArray(const char* label, const float* actual, const double* expected, std::size_t n,
                 double atol, double rtol, std::string& failure, std::string* info = nullptr) {
    const CompareStats s = compareArrays(actual, expected, n, atol, rtol);
    const std::string line = compareLine(label, s, n, atol, rtol);
    if (info != nullptr) {
        if (!info->empty()) *info += "; ";
        *info += line;
    }
    if (s.bad != 0) {
        failure = line;
        return false;
    }
    return true;
}

std::string statusLine(const Qwen4expStatus& st) {
    return std::string("code=") + engine::to_string(st.code) + " stage=" + st.stage +
           " object=" + st.object + " msg=" + st.message;
}

bool expectInvalid(const Qwen4expStatus& st, const char* object, std::string& failure) {
    if (st.code == Qwen4expCode::InvalidArgument && st.object == object) {
        return true;
    }
    failure = std::string("期望 InvalidArgument(object=") + object + ")，实际 " + statusLine(st);
    return false;
}

bool expectOk(const Qwen4expStatus& st, std::string& failure) {
    if (st.ok()) {
        return true;
    }
    failure = "期望 OK，实际 " + statusLine(st);
    return false;
}

// ===========================================================================
// CPU：ple_context / ple_hash_rows
// ===========================================================================

bool testContextAnchors(std::string& failure) {
    bool ok = true;
    const auto check = [&](const char* label, std::int64_t token, const std::int64_t* prev,
                           std::size_t n_prev, std::uint32_t n_gram,
                           const std::vector<std::int64_t>& want) {
        std::vector<std::int64_t> got(n_gram, -999);
        std::string f2;
        const Qwen4expStatus st = engine::ple_context(token, prev, n_prev, n_gram,
                                                       static_cast<std::int64_t>(engine::kQwen4PleEosTokenId),
                                                       got.data(), kTask);
        if (!expectOk(st, f2)) {
            if (ok) failure = std::string(label) + ": " + f2;
            ok = false;
            return;
        }
        if (got != want) {
            if (ok) {
                failure = std::string(label) + ": got [";
                for (std::size_t i = 0; i < got.size(); ++i) {
                    if (i > 0) failure += ",";
                    failure += std::to_string(got[i]);
                }
                failure += "]";
            }
            ok = false;
        }
    };
    const std::int64_t eos = 248044;
    (void)eos;
    // 位置 0（"hello" = 14556）：[14556, 248044, 248044]
    check("pos0_hello", 14556, nullptr, 0, 3, {14556, 248044, 248044});
    // 位置 1（"hello world" 的 world=1814，前驱 [14556]）
    {
        const std::int64_t prev[1] = {14556};
        check("pos1_world", 1814, prev, 1, 3, {1814, 14556, 248044});
    }
    {
        const std::int64_t prev[2] = {5, 7};
        check("prev_5_7", 100, prev, 2, 3, {100, 5, 7});
    }
    {
        const std::int64_t prev[1] = {248044};
        check("eos_cut", 100, prev, 1, 3, {100, 248044, 248044});
    }
    {
        const std::int64_t prev[2] = {5, 248044};
        check("eos_cut_far", 100, prev, 2, 3, {100, 5, 248044});
    }
    {
        const std::int64_t prev[2] = {5, -1};
        check("missing_negative", 100, prev, 2, 3, {100, 5, 248044});
    }
    {
        const std::int64_t prev[2] = {-1, 7};
        check("missing_nearest", 100, prev, 2, 3, {100, 248044, 248044});
    }
    {
        // 248046 是 tokenizer eos，不是 PLE EOS → 当普通 token
        const std::int64_t prev[2] = {5, 248046};
        check("tokenizer_eos_ordinary", 100, prev, 2, 3, {100, 5, 248046});
    }
    {
        // 当前 token 自身是 PLE EOS 不截断自己的上下文
        const std::int64_t prev[2] = {5, 7};
        check("current_is_eos", 248044, prev, 2, 3, {248044, 5, 7});
    }
    {
        const std::int64_t prev[3] = {5, 7, 9};
        check("n_gram4_pos3", 100, prev, 3, 4, {100, 5, 7, 9});
    }
    {
        const std::int64_t prev[2] = {5, 7};
        check("n_gram4_missing_third", 100, prev, 2, 4, {100, 5, 7, 248044});
    }
    {
        const std::int64_t prev[3] = {7, 248044, 9};
        check("n_gram4_eos_mid", 100, prev, 3, 4, {100, 7, 248044, 248044});
    }
    {
        const std::int64_t prev[3] = {248044, 7, 9};
        check("n_gram4_eos_nearest", 100, prev, 3, 4, {100, 248044, 248044, 248044});
    }
    // 非法：n_gram=1、ctx_out=null、n_prev>0 且 prev=null
    if (ok) {
        std::int64_t out[4] = {0};
        std::string f2;
        const Qwen4expStatus st = engine::ple_context(1, nullptr, 0, 1, 248044, out, kTask);
        if (!expectInvalid(st, "n_gram", f2)) {
            failure = f2;
            ok = false;
        }
    }
    if (ok) {
        std::string f2;
        const Qwen4expStatus st = engine::ple_context(1, nullptr, 0, 3, 248044, nullptr, kTask);
        if (!expectInvalid(st, "ctx_out", f2)) {
            failure = f2;
            ok = false;
        }
    }
    if (ok) {
        std::int64_t out[4] = {0};
        std::string f2;
        const Qwen4expStatus st = engine::ple_context(1, nullptr, 2, 3, 248044, out, kTask);
        if (!expectInvalid(st, "prev_tokens", f2)) {
            failure = f2;
            ok = false;
        }
    }
    return ok;
}

bool testHashRowsAnchors(std::string& failure) {
    bool ok = true;
    std::string info;
    // 手算锚点（冻结参照 test_hash_rows_small_table_anchor）
    {
        PleHashConfig cfg;
        cfg.layer_multipliers = {3, 5, 7};
        cfg.head_vocab_sizes = {7, 11, 13, 17};
        cfg.head_offsets = {0, 100, 200, 300};
        cfg.n_gram = 3;
        cfg.heads_per_ngram = 2;
        const std::int64_t ctx[3] = {1, 2, 3};
        std::int64_t rows[4] = {0};
        std::string f2;
        const Qwen4expStatus st = engine::ple_hash_rows(ctx, cfg, rows, kTask);
        if (!expectOk(st, f2)) {
            failure = "small_anchor: " + f2;
            ok = false;
        } else {
            const std::int64_t want[4] = {2, 109, 202, 311};
            for (int i = 0; i < 4; ++i) {
                if (rows[i] != want[i]) {
                    failure = "small_anchor idx " + std::to_string(i) + " got " +
                              std::to_string(rows[i]) + " want " + std::to_string(want[i]);
                    ok = false;
                    break;
                }
            }
        }
    }
    // uint64 回绕锚点（冻结参照 test_hash_rows_real_kv_ranges_and_wraparound）
    if (ok) {
        PleHashConfig cfg;
        cfg.layer_multipliers = {1ull << 30, 1ull << 30, 1ull};
        cfg.head_vocab_sizes = {7, 11, 13, 17};
        cfg.head_offsets = {0, 100, 200, 300};
        cfg.n_gram = 3;
        cfg.heads_per_ngram = 2;
        const std::int64_t ctx[3] = {static_cast<std::int64_t>(1ll << 40),
                                     static_cast<std::int64_t>(1ll << 40), 1};
        std::int64_t rows[4] = {0};
        std::string f2;
        const Qwen4expStatus st = engine::ple_hash_rows(ctx, cfg, rows, kTask);
        if (!expectOk(st, f2)) {
            failure = "wrap_anchor: " + f2;
            ok = false;
        } else {
            const std::int64_t want[4] = {0, 100, 201, 301};
            for (int i = 0; i < 4; ++i) {
                if (rows[i] != want[i]) {
                    failure = "wrap_anchor idx " + std::to_string(i) + " got " +
                              std::to_string(rows[i]) + " want " + std::to_string(want[i]);
                    ok = false;
                    break;
                }
            }
        }
    }
    // 真实 KV：位置 0 hello（ctx=[14556,248044,248044]）的 16 个行号（档 E 精确）。
    if (ok) {
        const PleHashConfig cfg = engine::ple_main_model_hash_config();
        std::int64_t ctx[3] = {0};
        std::string f2;
        if (!expectOk(engine::ple_context(14556, nullptr, 0, engine::kQwen4PleNgramSize,
                                          static_cast<std::int64_t>(engine::kQwen4PleEosTokenId),
                                          ctx, kTask),
                      f2)) {
            failure = f2;
            ok = false;
        } else {
            std::int64_t rows[16] = {0};
            if (!expectOk(engine::ple_hash_rows(ctx, cfg, rows, kTask), f2)) {
                failure = f2;
                ok = false;
            } else {
                const std::int64_t want[16] = {
                    9934704,  18703480, 22003712, 30400853, 49588174,  52509612,
                    63321973, 76659432, 89334565, 91404076, 105715641, 116520571,
                    121546120, 137037721, 142039523, 159412941};
                for (int h = 0; h < 16; ++h) {
                    if (rows[h] != want[h]) {
                        failure = "real_kv hello idx " + std::to_string(h) + " got " +
                                  std::to_string(rows[h]);
                        ok = false;
                        break;
                    }
                    if (rows[h] < static_cast<std::int64_t>(engine::kQwen4PleHeadOffsets[h]) ||
                        rows[h] >= static_cast<std::int64_t>(engine::kQwen4PleHeadOffsets[h] +
                                                             engine::kQwen4PleHeadVocabSizes[h])) {
                        failure = "real_kv hello 行号越界 h=" + std::to_string(h);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }
    // 位置 1 world：ctx=[1814,14556,248044] 的 16 个行号。
    if (ok) {
        const PleHashConfig cfg = engine::ple_main_model_hash_config();
        const std::int64_t prev[1] = {14556};
        std::int64_t ctx[3] = {0};
        std::string f2;
        if (!expectOk(engine::ple_context(1814, prev, 1, engine::kQwen4PleNgramSize,
                                          static_cast<std::int64_t>(engine::kQwen4PleEosTokenId),
                                          ctx, kTask),
                      f2)) {
            failure = f2;
            ok = false;
        } else {
            std::int64_t rows[16] = {0};
            if (!expectOk(engine::ple_hash_rows(ctx, cfg, rows, kTask), f2)) {
                failure = f2;
                ok = false;
            } else {
                const std::int64_t want[16] = {
                    8885111,  18522924, 21046434, 30439768, 41976524,  57835343,
                    62634203, 76380338, 81135926, 92199006, 105094671, 112628924,
                    121857825, 134938496, 144994547, 155061992};
                for (int h = 0; h < 16; ++h) {
                    if (rows[h] != want[h]) {
                        failure = "real_kv world idx " + std::to_string(h) + " got " +
                                  std::to_string(rows[h]);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }
    // 查行越界守卫（主模型表行数 160003584，与 gguf/scalar/qwen4exp_ple.py 的
    // 常量一致）：真实行号全部合法；构造 row=table_rows / -1 必须拒收。
    if (ok) {
        const PleHashConfig cfg = engine::ple_main_model_hash_config();
        std::int64_t ctx[3] = {0};
        std::int64_t rows[16] = {0};
        std::string f2;
        const std::uint64_t tableRows = 160003584ull;
        if (!expectOk(engine::ple_context(14556, nullptr, 0, engine::kQwen4PleNgramSize,
                                          static_cast<std::int64_t>(engine::kQwen4PleEosTokenId),
                                          ctx, kTask),
                      f2) ||
            !expectOk(engine::ple_hash_rows(ctx, cfg, rows, kTask), f2)) {
            failure = f2;
            ok = false;
        } else if (!expectOk(engine::ple_check_rows(rows, 16, tableRows, kTask), f2)) {
            failure = "check_rows(valid): " + f2;
            ok = false;
        } else {
            const std::int64_t over[2] = {static_cast<std::int64_t>(tableRows), 5};
            const std::int64_t neg[2] = {-1, 5};
            if (!expectInvalid(engine::ple_check_rows(over, 2, tableRows, kTask), "rows", f2) ||
                !expectInvalid(engine::ple_check_rows(neg, 2, tableRows, kTask), "rows", f2) ||
                !expectInvalid(engine::ple_check_rows(rows, 16, 0, kTask), "table_rows", f2) ||
                !expectInvalid(engine::ple_check_rows(nullptr, 16, tableRows, kTask), "rows", f2)) {
                failure = "check_rows(out-of-range): " + f2;
                ok = false;
            }
        }
    }
    // 非法配置：vocab=0、长度不符、n_gram=1、null。
    if (ok) {
        PleHashConfig cfg;
        cfg.layer_multipliers = {1, 2, 3};
        cfg.head_vocab_sizes = {0, 11, 13, 17};
        cfg.head_offsets = {0, 100, 200, 300};
        cfg.n_gram = 3;
        cfg.heads_per_ngram = 2;
        const std::int64_t ctx[3] = {1, 2, 3};
        std::int64_t rows[4] = {0};
        std::string f2;
        const Qwen4expStatus st = engine::ple_hash_rows(ctx, cfg, rows, kTask);
        if (!expectInvalid(st, "head_vocab_sizes", f2)) {
            failure = "vocab0: " + f2;
            ok = false;
        }
    }
    if (ok) {
        PleHashConfig cfg = engine::ple_main_model_hash_config();
        cfg.head_vocab_sizes.resize(8);
        std::int64_t ctx[3] = {1, 2, 3};
        std::int64_t rows[16] = {0};
        std::string f2;
        const Qwen4expStatus st = engine::ple_hash_rows(ctx, cfg, rows, kTask);
        if (!expectInvalid(st, "head_vocab_sizes", f2)) {
            failure = "short_vocab: " + f2;
            ok = false;
        }
    }
    if (ok) {
        PleHashConfig cfg = engine::ple_main_model_hash_config();
        cfg.n_gram = 1;
        std::int64_t ctx[3] = {1, 2, 3};
        std::int64_t rows[16] = {0};
        std::string f2;
        const Qwen4expStatus st = engine::ple_hash_rows(ctx, cfg, rows, kTask);
        if (!expectInvalid(st, "n_gram", f2)) {
            failure = "n_gram=1: " + f2;
            ok = false;
        }
    }
    if (ok) {
        PleHashConfig cfg = engine::ple_main_model_hash_config();
        std::int64_t rows[16] = {0};
        std::string f2;
        const Qwen4expStatus st = engine::ple_hash_rows(nullptr, cfg, rows, kTask);
        if (!expectInvalid(st, "ctx", f2)) {
            failure = "ctx null: " + f2;
            ok = false;
        }
    }
    (void)info;
    return ok;
}

// ===========================================================================
// GPU：PLE 注入
// ===========================================================================

// 手算锚点（与冻结参照 test_inject_anchor_hand_computed 同输入同公式）：
// n_embd=2, hc=2, ple_dim=2, T=1；hidden=[[1,0],[0,1]]、ple_emb=[1,2]、
// ple_key 4×2 行 [1,0],[0,1],[1,0],[0,1]（→ [1,2,1,2]）、ple_value=单位阵、
// 三路 norm 全 1、conv 仅 ch0 tap3=1、历史 9×4 全零、eps=1e-6。
void testInjectAnchor(std::string& info) {
    const double eps = 1e-6;
    const float epsF = 1e-6f;
    const std::uint32_t T = 1, hc = 2, n_embd = 2, ple_dim = 2;
    const float hidden[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    const float emb[2] = {1.0f, 2.0f};
    const float key[4 * 2] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    const float value[2 * 2] = {1.0f, 0.0f, 0.0f, 1.0f};
    const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float convW[4 * 4] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> hist(9 * 4, 0.0f);

    Fixture fx;
    float* outP = nullptr;
    float* histOutP = nullptr;
    float* keyNormP = nullptr;
    float* gateP = nullptr;
    float* gatedP = nullptr;
    float* normP = nullptr;
    float* convP = nullptr;
    const rt::BufferId hiddenB = fx.upload(hidden, 4);
    const rt::BufferId embB = fx.upload(emb, 2);
    const rt::BufferId keyB = fx.upload(key, 8);
    const rt::BufferId valueB = fx.upload(value, 4);
    const rt::BufferId nkB = fx.upload(ones, 4);
    const rt::BufferId nqB = fx.upload(ones, 4);
    const rt::BufferId ncB = fx.upload(ones, 4);
    const rt::BufferId convB = fx.upload(convW, 16);
    const rt::BufferId histInB = fx.upload(hist.data(), hist.size());
    const rt::BufferId histOutB = fx.alloc(hist.size(), &histOutP);
    const rt::BufferId outB = fx.alloc(4, &outP);
    const rt::BufferId keyNormB = fx.alloc(4, &keyNormP);
    const rt::BufferId gateB = fx.alloc(2, &gateP);
    const rt::BufferId gatedB = fx.alloc(4, &gatedP);
    const rt::BufferId normB = fx.alloc(4, &normP);
    const rt::BufferId convOutB = fx.alloc(4, &convP);

    PleInjectParams p;
    p.n_embd = n_embd;
    p.hc = hc;
    p.ple_dim = ple_dim;
    p.kernel_size = 4;
    p.dilation = 3;
    p.tokens = T;
    p.hist_len = 9;
    p.eps = epsF;
    PleInjectWeights w;
    w.key = keyB;
    w.value = valueB;
    w.norm_key = nkB;
    w.norm_query = nqB;
    w.norm_conv = ncB;
    w.conv1d = convB;
    w.key_dtype = engine::WeightDtype::F32;
    w.value_dtype = engine::WeightDtype::F32;
    w.conv_bf16 = false;
    PleInjectTrace trace;
    trace.key_norm = keyNormB;
    trace.gate = gateB;
    trace.gated = gatedB;
    trace.normalized = normB;
    trace.conv_out = convOutB;
    std::string failure;
    std::string r;
    bool ok = expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, p, w, hiddenB, embB,
                                          histInB, histOutB, outB, &trace, kTask),
                       failure);
    // 闭式期望（与冻结参照同式，f64 在测试内算）
    const double rmsK = std::sqrt(2.5 + eps);
    const double rmsQ = std::sqrt(0.5 + eps);
    const double a = rmsK * rmsQ * std::sqrt(2.0);
    const double s0 = 1.0 / a;
    const double s1 = 2.0 / a;
    const double g0 = 1.0 / (1.0 + std::exp(-std::sqrt(s0)));
    const double g1 = 1.0 / (1.0 + std::exp(-std::sqrt(s1)));
    const double rms0 = std::sqrt(2.5 * g0 * g0 + eps);
    const double rms1 = std::sqrt(2.5 * g1 * g1 + eps);
    const double norm0[2] = {g0 / rms0, 2.0 * g0 / rms0};
    const double norm1[2] = {g1 / rms1, 2.0 * g1 / rms1};
    const double c0 = norm0[0] / (1.0 + std::exp(-norm0[0]));
    const double expKeyNorm[4] = {1.0 / rmsK, 2.0 / rmsK, 1.0 / rmsK, 2.0 / rmsK};
    const double expGate[2] = {g0, g1};
    const double expGated[4] = {g0, 2.0 * g0, g1, 2.0 * g1};
    const double expNorm[4] = {norm0[0], norm0[1], norm1[0], norm1[1]};
    const double expConv[4] = {c0, 0.0, 0.0, 0.0};
    const double expOut[4] = {1.0 + g0 + c0, 0.0 + 2.0 * g0, 0.0 + g1, 1.0 + 2.0 * g1};
    std::vector<double> expHist(9 * 4, 0.0);
    expHist[8 * 4 + 0] = norm0[0];
    expHist[8 * 4 + 1] = norm0[1];
    expHist[8 * 4 + 2] = norm1[0];
    expHist[8 * 4 + 3] = norm1[1];
    if (ok) {
        ok = expectArray("anchor_key_norm", keyNormP, expKeyNorm, 4, 1e-6, 0.0, failure, &r);
    }
    if (ok) ok = expectArray("anchor_gate", gateP, expGate, 2, 1e-6, 0.0, failure, &r);
    if (ok) ok = expectArray("anchor_gated", gatedP, expGated, 4, 1e-6, 0.0, failure, &r);
    if (ok) ok = expectArray("anchor_normalized", normP, expNorm, 4, 1e-6, 0.0, failure, &r);
    if (ok) ok = expectArray("anchor_conv_out", convP, expConv, 4, 1e-6, 0.0, failure, &r);
    if (ok) ok = expectArray("anchor_out", outP, expOut, 4, 1e-6, 0.0, failure, &r);
    if (ok) {
        ok = expectArray("anchor_hist_out", histOutP, expHist.data(), expHist.size(), 1e-6, 0.0,
                         failure, &r);
    }
    info = r;
    report("ple_inject_hand_anchor", ok, failure, r);
}

// 合成用例 PleA（含非零历史）：所有中间量与最终输出分别对拍。
void testInjectSynthetic(std::string& info) {
    const std::uint32_t T = 3, hc = 4, n_embd = 4, ple_dim = 4;
    const std::uint32_t hc_dim = hc * n_embd;  // 16
    const std::uint32_t hist_len = 9;
    Fixture fx;
    float* keyNormP = nullptr;
    float* gateP = nullptr;
    float* gatedP = nullptr;
    float* normP = nullptr;
    float* convP = nullptr;
    float* outP = nullptr;
    float* histOutP = nullptr;
    const rt::BufferId hiddenB = fx.upload(kPleA_hidden, T * hc * n_embd);
    const rt::BufferId embB = fx.upload(kPleA_ple_emb, T * ple_dim);
    const rt::BufferId keyB = fx.upload(kPleA_key, hc_dim * ple_dim);
    const rt::BufferId valueB = fx.upload(kPleA_value, n_embd * ple_dim);
    const rt::BufferId nkB = fx.upload(kPleA_norm_key, hc_dim);
    const rt::BufferId nqB = fx.upload(kPleA_norm_query, hc_dim);
    const rt::BufferId ncB = fx.upload(kPleA_norm_conv, hc_dim);
    const rt::BufferId convB = fx.upload(kPleA_conv1d, hc_dim * 4);
    const rt::BufferId histInB = fx.upload(kPleA_hist_in, hist_len * hc_dim);
    const rt::BufferId histOutB = fx.alloc(hist_len * hc_dim, &histOutP);
    const rt::BufferId outB = fx.alloc(T * hc * n_embd, &outP);
    const rt::BufferId keyNormB = fx.alloc(T * hc_dim, &keyNormP);
    const rt::BufferId gateB = fx.alloc(T * hc, &gateP);
    const rt::BufferId gatedB = fx.alloc(T * hc_dim, &gatedP);
    const rt::BufferId normB = fx.alloc(T * hc_dim, &normP);
    const rt::BufferId convOutB = fx.alloc(T * hc_dim, &convP);
    PleInjectParams p;
    p.n_embd = n_embd;
    p.hc = hc;
    p.ple_dim = ple_dim;
    p.kernel_size = 4;
    p.dilation = 3;
    p.tokens = T;
    p.hist_len = hist_len;
    p.eps = 1e-6f;
    PleInjectWeights w;
    w.key = keyB;
    w.value = valueB;
    w.norm_key = nkB;
    w.norm_query = nqB;
    w.norm_conv = ncB;
    w.conv1d = convB;
    w.key_dtype = engine::WeightDtype::F32;
    w.value_dtype = engine::WeightDtype::F32;
    w.conv_bf16 = false;
    PleInjectTrace trace;
    trace.key_norm = keyNormB;
    trace.gate = gateB;
    trace.gated = gatedB;
    trace.normalized = normB;
    trace.conv_out = convOutB;
    std::string failure;
    std::string r;
    bool ok = expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, p, w, hiddenB, embB,
                                          histInB, histOutB, outB, &trace, kTask),
                       failure);
    if (ok) {
        ok = expectArray("key_norm", keyNormP, kPleA_expected_key_norm, T * hc_dim,
                         kPleA_atol_key_norm, 0.0, failure, &r);
    }
    if (ok) ok = expectArray("gate", gateP, kPleA_expected_gate, T * hc, kPleA_atol_gate, 0.0,
                             failure, &r);
    if (ok) {
        ok = expectArray("gated", gatedP, kPleA_expected_gated, T * hc_dim, kPleA_atol_gated, 0.0,
                         failure, &r);
    }
    if (ok) {
        ok = expectArray("normalized", normP, kPleA_expected_normalized, T * hc_dim,
                         kPleA_atol_normalized, 0.0, failure, &r);
    }
    if (ok) {
        ok = expectArray("conv_out", convP, kPleA_expected_conv_out, T * hc_dim,
                         kPleA_atol_conv_out, 0.0, failure, &r);
    }
    if (ok) {
        ok = expectArray("out", outP, kPleA_expected_out, T * hc * n_embd, kPleA_atol_out, 0.0,
                         failure, &r);
    }
    if (ok) {
        ok = expectArray("hist_out", histOutP, kPleA_expected_hist_out, hist_len * hc_dim, 2e-5,
                         0.0, failure, &r);
    }
    info = r;
    report("ple_inject_synthetic_nonzero_hist", ok, failure, r);
}

// 切块 prefill：T=3 单块 vs 1+2 / 2+1 分块逐位一致（conv 历史跨块滚动）；
// 清零历史重放两次逐位一致。
void testInjectChunkedBitwise(std::string& info) {
    const std::uint32_t T = 3, hc = 4, n_embd = 4, ple_dim = 4;
    const std::uint32_t hc_dim = hc * n_embd;
    const std::uint32_t hist_len = 9;
    Fixture fx;
    const rt::BufferId keyB = fx.upload(kPleA_key, hc_dim * ple_dim);
    const rt::BufferId valueB = fx.upload(kPleA_value, n_embd * ple_dim);
    const rt::BufferId nkB = fx.upload(kPleA_norm_key, hc_dim);
    const rt::BufferId nqB = fx.upload(kPleA_norm_query, hc_dim);
    const rt::BufferId ncB = fx.upload(kPleA_norm_conv, hc_dim);
    const rt::BufferId convB = fx.upload(kPleA_conv1d, hc_dim * 4);
    const rt::BufferId hiddenFullB = fx.upload(kPleA_hidden, T * hc * n_embd);
    const rt::BufferId embFullB = fx.upload(kPleA_ple_emb, T * ple_dim);
    std::vector<float> zeroHist(hist_len * hc_dim, 0.0f);
    std::vector<float> hcA(hist_len * hc_dim, 0.0f);
    const rt::BufferId zeroHistA = fx.upload(zeroHist.data(), zeroHist.size());
    const rt::BufferId zeroHistB = fx.upload(zeroHist.data(), zeroHist.size());
    PleInjectParams p;
    p.n_embd = n_embd;
    p.hc = hc;
    p.ple_dim = ple_dim;
    p.kernel_size = 4;
    p.dilation = 3;
    p.tokens = T;
    p.hist_len = hist_len;
    p.eps = 1e-6f;
    PleInjectWeights w;
    w.key = keyB;
    w.value = valueB;
    w.norm_key = nkB;
    w.norm_query = nqB;
    w.norm_conv = ncB;
    w.conv1d = convB;
    w.key_dtype = engine::WeightDtype::F32;
    w.value_dtype = engine::WeightDtype::F32;
    w.conv_bf16 = false;
    float* fullP = nullptr;
    float* fullHistP = nullptr;
    const rt::BufferId fullOut = fx.alloc(T * hc * n_embd, &fullP);
    const rt::BufferId fullHist = fx.alloc(hist_len * hc_dim, &fullHistP);
    std::string failure;
    bool ok = expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, p, w, hiddenFullB,
                                          embFullB, zeroHistA, fullHist, fullOut, nullptr, kTask),
                       failure);
    // 重放（清零历史，第二次）：逐位相同
    float* replayP = nullptr;
    float* replayHistP = nullptr;
    const rt::BufferId replayOut = fx.alloc(T * hc * n_embd, &replayP);
    const rt::BufferId replayHist = fx.alloc(hist_len * hc_dim, &replayHistP);
    if (ok) {
        ok = expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, p, w, hiddenFullB,
                                         embFullB, zeroHistB, replayHist, replayOut, nullptr,
                                         kTask),
                      failure);
    }
    if (ok) {
        if (std::memcmp(fullP, replayP, T * hc * n_embd * sizeof(float)) != 0 ||
            std::memcmp(fullHistP, replayHistP, hist_len * hc_dim * sizeof(float)) != 0) {
            ok = false;
            failure = "清零历史重放两次不逐位相同";
        }
    }
    // 分块 1+2 与 2+1：每块重算缓冲（chunk 输入是各自切片），历史跨块传递。
    const auto runChunked = [&](const std::vector<std::uint32_t>& cuts, const char* label) {
        if (!ok) return;
        rt::BufferId histIn = zeroHistB;
        std::vector<float> collected;
        std::size_t offset = 0;
        for (std::size_t ci = 0; ci < cuts.size(); ++ci) {
            const std::uint32_t tt = cuts[ci];
            std::vector<float> hidChunk(kPleA_hidden + offset * hc * n_embd,
                                        kPleA_hidden + (offset + tt) * hc * n_embd);
            std::vector<float> embChunk(kPleA_ple_emb + offset * ple_dim,
                                        kPleA_ple_emb + (offset + tt) * ple_dim);
            const rt::BufferId hidB = fx.upload(hidChunk.data(), hidChunk.size());
            const rt::BufferId embB = fx.upload(embChunk.data(), embChunk.size());
            float* chunkOutP = nullptr;
            float* nextHistP = nullptr;
            const rt::BufferId chunkOut = fx.alloc(tt * hc * n_embd, &chunkOutP);
            const rt::BufferId nextHist = fx.alloc(hist_len * hc_dim, &nextHistP);
            PleInjectParams pc = p;
            pc.tokens = tt;
            std::string f2;
            if (!expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, pc, w, hidB, embB,
                                             histIn, nextHist, chunkOut, nullptr, kTask),
                          f2)) {
                failure = std::string(label) + ": " + f2;
                ok = false;
                return;
            }
            collected.insert(collected.end(), chunkOutP, chunkOutP + tt * hc * n_embd);
            for (std::uint32_t i = 0; i < hist_len * hc_dim; ++i) {
                hcA[i] = nextHistP[i];
            }
            histIn = nextHist;
            offset += tt;
        }
        if (ok) {
            if (collected.size() != T * hc * n_embd ||
                std::memcmp(collected.data(), fullP, T * hc * n_embd * sizeof(float)) != 0) {
                ok = false;
                failure = std::string(label) + ": 分块输出与单块不逐位相同";
                return;
            }
            if (std::memcmp(hcA.data(), fullHistP, hist_len * hc_dim * sizeof(float)) != 0) {
                ok = false;
                failure = std::string(label) + ": 分块最终历史与单块不逐位相同";
            }
        }
    };
    runChunked({1, 2}, "chunk_1+2");
    runChunked({2, 1}, "chunk_2+1");
    info = "single-vs-chunked bitwise + zero-hist replay";
    report("ple_inject_chunked_bitwise", ok, failure, info);
}

// 卷积内核手算锚点（含非零历史参与行 8、BF16 核权重路径）与 ple_gate s=0。
void testKernelAnchors(std::string& info) {
    const std::uint32_t channels = 2, T = 3, K = 4, dil = 3;
    const std::uint32_t hist_len = (K - 1) * dil;
    const float x[3 * 2] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<float> hist(hist_len * channels, 0.0f);
    hist[8 * channels + 0] = 0.3f;   // 只给行 8 一个非零（t=2 的 tap0 会读到）
    hist[8 * channels + 1] = -0.7f;
    const float kern[2 * 4] = {1.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f};
    std::vector<double> padded;
    for (std::uint32_t r = 0; r < hist_len; ++r) {
        for (std::uint32_t c = 0; c < channels; ++c) padded.push_back(hist[r * channels + c]);
    }
    for (std::uint32_t t = 0; t < T; ++t) {
        for (std::uint32_t c = 0; c < channels; ++c) padded.push_back(x[t * channels + c]);
    }
    std::vector<double> ref(T * channels);
    for (std::uint32_t t = 0; t < T; ++t) {
        for (std::uint32_t c = 0; c < channels; ++c) {
            double acc = 0.0;
            for (std::uint32_t k = 0; k < K; ++k) {
                acc += padded[(t + k * dil) * channels + c] * kern[c * K + k];
            }
            ref[t * channels + c] = acc / (1.0 + std::exp(-acc));
        }
    }
    // BF16 核权重：数值都精确可表示（1.0/0.5/0.3? 0.3 不行；改用 bf16 精确值 0.25）
    std::vector<std::uint16_t> kernBf16(2 * 4, 0);
    const float kernB[2 * 4] = {1.0f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 1.0f};
    for (std::size_t i = 0; i < 8; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &kernB[i], sizeof(bits));
        kernBf16[i] = static_cast<std::uint16_t>(bits >> 16);
    }
    std::vector<double> refB(T * channels);
    for (std::uint32_t t = 0; t < T; ++t) {
        for (std::uint32_t c = 0; c < channels; ++c) {
            double acc = 0.0;
            for (std::uint32_t k = 0; k < K; ++k) {
                acc += padded[(t + k * dil) * channels + c] * kernB[c * K + k];
            }
            refB[t * channels + c] = acc / (1.0 + std::exp(-acc));
        }
    }
    Fixture fx;
    float* outP = nullptr;
    float* outBP = nullptr;
    const rt::BufferId xB = fx.upload(x, T * channels);
    const rt::BufferId histB = fx.upload(hist.data(), hist.size());
    const rt::BufferId kernF32B = fx.upload(kern, 8);
    const rt::BufferId outB = fx.alloc(T * channels, &outP);
    std::string failure;
    std::string r;
    bool ok = true;
    const rt::Status s1 =
        rt::ple_conv(fx.cache, fx.queues, xB, histB, kernF32B, outB, channels, T, K, dil, false,
                     kTask);
    if (s1.code != rt::Status::Code::Ok) {
        ok = false;
        failure = "ple_conv(f32) 失败: " + s1.message;
    }
    if (ok) {
        ok = expectArray("conv_f32", outP, ref.data(), T * channels, kAtolA, kRtolA, failure, &r);
    }
    if (ok) {
        const rt::BufferId kernBB = fx.uploadBytes(kernBf16.data(), 8 * sizeof(std::uint16_t));
        const rt::BufferId outBB = fx.alloc(T * channels, &outBP);
        const rt::Status s2 = rt::ple_conv(fx.cache, fx.queues, xB, histB, kernBB, outBB, channels,
                                           T, K, dil, true, kTask);
        if (s2.code != rt::Status::Code::Ok) {
            ok = false;
            failure = "ple_conv(bf16) 失败: " + s2.message;
        } else {
            ok = expectArray("conv_bf16", outBP, refB.data(), T * channels, kAtolA, kRtolA, failure,
                             &r);
        }
    }
    // ple_gate s=0 锚点：key/query 全零 → s=0 → sgn=0 → gate=sigmoid(0)=0.5。
    if (ok) {
        const std::uint32_t n_embd = 4, hc = 2, tokens = 2;
        std::vector<float> zeros(tokens * hc * n_embd, 0.0f);
        float* gateP = nullptr;
        const rt::BufferId zb1 = fx.upload(zeros.data(), zeros.size());
        const rt::BufferId zb2 = fx.upload(zeros.data(), zeros.size());
        const rt::BufferId gateB = fx.alloc(tokens * hc, &gateP);
        const rt::Status sg =
            rt::ple_gate(fx.cache, fx.queues, zb1, zb2, gateB, n_embd, hc, tokens, kTask);
        if (sg.code != rt::Status::Code::Ok) {
            ok = false;
            failure = "ple_gate 失败: " + sg.message;
        } else {
            for (std::uint32_t i = 0; i < tokens * hc; ++i) {
                if (gateP[i] != 0.5f) {
                    ok = false;
                    failure = "ple_gate s=0 应为 0.5，got " + std::to_string(gateP[i]);
                    break;
                }
            }
            if (ok && !r.empty()) r += "; ";
            if (ok) r += "gate_s0=0.5";
        }
    }
    info = r;
    report("kernel_hand_anchors", ok, failure, r);
}

// 找茬 N5：ple_gate 膝点（s≈0 → gate≈0.5，|s| 被 clamp 到 1e-6）。
// n_embd=4 → inv_sqrt=0.5；key=[1,0,0,0]、query=[q,0,0,0]（两流同值）→ s=q/2。
// q=±2e-7/±2e-6 → |s|=1e-7/1e-6（clamp 幅度 1e-3）；q=±2e-5 → |s|=1e-5（幅度 √1e-5）。
// 期望 gate = sigmoid(sgn(s)·√max(|s|,1e-6))（与 qwen4exp_kernels_hc.cpp:200-204 同式）。
void testPleGateKnee(std::string& info) {
    const std::uint32_t n_embd = 4, hc = 2, tokens = 1;
    const float qs[5] = {2e-7f, -2e-7f, 2e-6f, 2e-5f, -2e-5f};
    Fixture fx;
    std::string failure;
    bool ok = true;
    std::string r;
    for (const float q : qs) {
        std::vector<float> key(tokens * hc * n_embd, 0.0f);
        std::vector<float> query(tokens * hc * n_embd, 0.0f);
        for (std::uint32_t c = 0; c < hc; ++c) {
            key[c * n_embd + 0] = 1.0f;
            query[c * n_embd + 0] = q;
        }
        float* gateP = nullptr;
        const rt::BufferId kB = fx.upload(key.data(), key.size());
        const rt::BufferId qB = fx.upload(query.data(), query.size());
        const rt::BufferId gB = fx.alloc(tokens * hc, &gateP);
        const rt::Status st = rt::ple_gate(fx.cache, fx.queues, kB, qB, gB, n_embd, hc, tokens, kTask);
        if (st.code != rt::Status::Code::Ok) {
            ok = false;
            failure = "ple_gate 失败: " + st.message;
            break;
        }
        const double s = static_cast<double>(q) * 0.5;  // q/2（f32，q*0.5 精确）
        const double a = s < 0.0 ? -s : s;
        const double mag = std::sqrt(a < 1e-6 ? 1e-6 : a);
        const double sgn = s > 0.0 ? 1.0 : (s < 0.0 ? -1.0 : 0.0);
        const double expGate = 1.0 / (1.0 + std::exp(-sgn * mag));
        const double expected[2] = {expGate, expGate};
        std::string f2;
        if (!expectArray("ple_gate_knee", gateP, expected, 2, 1e-6, 0.0, f2, &r)) {
            ok = false;
            failure = "q=" + std::to_string(q) + " " + f2;
            break;
        }
    }
    info = r;
    report("ple_gate_knee_boundary", ok, failure, r);
}

// 找茬 Q2（内核级）：T=12 > hist_len=9，覆盖历史耗尽后 tap 读 x 的多步续接
// （t=9 的窗口 = x[0],x[3],x[6],x[9]）。单块对 double 参照（档 A）+ 5+7 切块
// （ple_conv + ple_conv_history）与单块逐位一致 + 新历史 = x 尾 9 行（逐位）。
void testConvLongHistory(std::string& info) {
    const std::uint32_t channels = 2, T = 12, K = 4, dil = 3;
    const std::uint32_t hist_len = (K - 1) * dil;  // 9
    std::vector<float> x(T * channels), hist(hist_len * channels), kern(channels * K);
    for (std::uint32_t t = 0; t < T; ++t) {
        for (std::uint32_t c = 0; c < channels; ++c) {
            x[t * channels + c] = 0.125f * static_cast<float>((t + 1) * (c + 1));
        }
    }
    for (std::uint32_t row = 0; row < hist_len; ++row) {
        for (std::uint32_t c = 0; c < channels; ++c) {
            hist[row * channels + c] = 0.0625f * static_cast<float>(row + 1 + 10 * c);
        }
    }
    kern[0] = 1.0f;
    kern[1] = 10.0f;
    kern[2] = 100.0f;
    kern[3] = 1000.0f;
    kern[4] = -1.0f;
    kern[5] = 0.5f;
    kern[6] = -0.25f;
    kern[7] = 0.125f;
    std::vector<double> padded((hist_len + T) * channels);
    for (std::uint32_t row = 0; row < hist_len; ++row) {
        for (std::uint32_t c = 0; c < channels; ++c) {
            padded[row * channels + c] = hist[row * channels + c];
        }
    }
    for (std::uint32_t t = 0; t < T; ++t) {
        for (std::uint32_t c = 0; c < channels; ++c) {
            padded[(hist_len + t) * channels + c] = x[t * channels + c];
        }
    }
    std::vector<double> ref(T * channels);
    for (std::uint32_t t = 0; t < T; ++t) {
        for (std::uint32_t c = 0; c < channels; ++c) {
            double acc = 0.0;
            for (std::uint32_t k = 0; k < K; ++k) {
                acc += padded[(t + k * dil) * channels + c] * kern[c * K + k];
            }
            ref[t * channels + c] = acc / (1.0 + std::exp(-acc));
        }
    }
    Fixture fx;
    float* outP = nullptr;
    float* out2P = nullptr;
    float* out3P = nullptr;
    float* hist2P = nullptr;
    float* histFinalP = nullptr;
    std::vector<float> xFirst(x.begin(), x.begin() + 5 * channels);
    std::vector<float> xRest(x.begin() + 5 * channels, x.end());
    const rt::BufferId xB = fx.upload(x.data(), x.size());
    const rt::BufferId x1B = fx.upload(xFirst.data(), xFirst.size());
    const rt::BufferId x2B = fx.upload(xRest.data(), xRest.size());
    const rt::BufferId histB = fx.upload(hist.data(), hist.size());
    const rt::BufferId kernB = fx.upload(kern.data(), kern.size());
    const rt::BufferId outB = fx.alloc(T * channels, &outP);
    const rt::BufferId out2B = fx.alloc(5 * channels, &out2P);
    const rt::BufferId out3B = fx.alloc(7 * channels, &out3P);
    const rt::BufferId hist2B = fx.alloc(hist_len * channels, &hist2P);
    const rt::BufferId histFinalB = fx.alloc(hist_len * channels, &histFinalP);
    std::string failure;
    std::string r;
    bool ok = true;
    const rt::Status s1 = rt::ple_conv(fx.cache, fx.queues, xB, histB, kernB, outB, channels, T, K,
                                       dil, false, kTask);
    if (s1.code != rt::Status::Code::Ok) {
        ok = false;
        failure = "ple_conv(T=12) 失败: " + s1.message;
    }
    if (ok) {
        ok = expectArray("conv_T12_hist9", outP, ref.data(), T * channels, kAtolA, kRtolA, failure,
                         &r);
    }
    if (ok) {
        const rt::Status s2 =
            rt::ple_conv(fx.cache, fx.queues, x1B, histB, kernB, out2B, channels, 5, K, dil, false,
                         kTask);
        if (s2.code != rt::Status::Code::Ok) {
            ok = false;
            failure = "ple_conv(chunk1) 失败: " + s2.message;
        }
    }
    if (ok) {
        const rt::Status s3 = rt::ple_conv_history(fx.cache, fx.queues, histB, x1B, hist2B,
                                                   channels, 5, hist_len, kTask);
        if (s3.code != rt::Status::Code::Ok) {
            ok = false;
            failure = "ple_conv_history 失败: " + s3.message;
        }
    }
    if (ok) {
        const rt::Status s4 = rt::ple_conv(fx.cache, fx.queues, x2B, hist2B, kernB, out3B, channels,
                                           7, K, dil, false, kTask);
        if (s4.code != rt::Status::Code::Ok) {
            ok = false;
            failure = "ple_conv(chunk2) 失败: " + s4.message;
        }
    }
    if (ok) {
        if (std::memcmp(out2P, outP, 5 * channels * sizeof(float)) != 0 ||
            std::memcmp(out3P, outP + 5 * channels, 7 * channels * sizeof(float)) != 0) {
            ok = false;
            failure = "T=12 的 5+7 切块输出与单块不逐位相同";
        }
    }
    if (ok) {
        // 第二块后再滚一次 → 最终历史 = padded[T .. T+hist_len-1] = x 尾 9 行
        // （x[3..11]，纯拷贝，逐位）；第一块后的中间历史 = [hist5..hist8, x0..x4]。
        const rt::Status s5 = rt::ple_conv_history(fx.cache, fx.queues, hist2B, x2B, histFinalB,
                                                   channels, 7, hist_len, kTask);
        if (s5.code != rt::Status::Code::Ok) {
            ok = false;
            failure = "ple_conv_history(chunk2) 失败: " + s5.message;
        } else if (std::memcmp(histFinalP, x.data() + (T - hist_len) * channels,
                               hist_len * channels * sizeof(float)) != 0) {
            ok = false;
            failure = "5+7 切块的最终滚动历史与 x 尾 9 行不逐位相同";
        }
    }
    if (ok) {
        std::vector<float> expectMid(x.begin(), x.begin() + 5 * channels);
        std::vector<float> gotMid(hist2P, hist2P + hist_len * channels);
        std::vector<float> expectMid2(hist.begin() + 5 * channels, hist.end());
        expectMid2.insert(expectMid2.end(), expectMid.begin(), expectMid.end());
        if (std::memcmp(gotMid.data(), expectMid2.data(), hist_len * channels * sizeof(float)) != 0) {
            ok = false;
            failure = "第一块后的中间历史 != [hist5..hist8, x0..x4]";
        }
    }
    info = r;
    report("conv_T_gt_hist_len", ok, failure, r);
}

// 找茬 Q2（引擎级）：T=12 > hist_len=9 的 ple_inject 切块链对拍（长生成路径）。
// 单块 T=12 vs 切块 {3,4,5} / {1,11} / {9,3}：out 与最终历史逐位一致。
void testInjectLongTChunked(std::string& info) {
    const std::uint32_t T = 12, hc = 4, n_embd = 4, ple_dim = 4, hc_dim = 16, hist_len = 9;
    auto val = [](std::size_t i) {
        return (static_cast<float>((i * 37) % 101) - 50.0f) / 50.0f;
    };
    std::vector<float> hidden(T * hc * n_embd), emb(T * ple_dim);
    std::vector<float> histIn(hist_len * hc_dim);
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = val(i + 1);
    for (std::size_t i = 0; i < emb.size(); ++i) emb[i] = val(i + 1000);
    for (std::size_t i = 0; i < histIn.size(); ++i) histIn[i] = val(i + 2000);
    Fixture fx;
    const rt::BufferId keyB = fx.upload(kPleA_key, hc_dim * ple_dim);
    const rt::BufferId valueB = fx.upload(kPleA_value, n_embd * ple_dim);
    const rt::BufferId nkB = fx.upload(kPleA_norm_key, hc_dim);
    const rt::BufferId nqB = fx.upload(kPleA_norm_query, hc_dim);
    const rt::BufferId ncB = fx.upload(kPleA_norm_conv, hc_dim);
    const rt::BufferId convB = fx.upload(kPleA_conv1d, hc_dim * 4);
    const rt::BufferId hidFullB = fx.upload(hidden.data(), hidden.size());
    const rt::BufferId embFullB = fx.upload(emb.data(), emb.size());
    const rt::BufferId histInB = fx.upload(histIn.data(), histIn.size());
    PleInjectParams p;
    p.n_embd = n_embd;
    p.hc = hc;
    p.ple_dim = ple_dim;
    p.kernel_size = 4;
    p.dilation = 3;
    p.tokens = T;
    p.hist_len = hist_len;
    p.eps = 1e-6f;
    PleInjectWeights w;
    w.key = keyB;
    w.value = valueB;
    w.norm_key = nkB;
    w.norm_query = nqB;
    w.norm_conv = ncB;
    w.conv1d = convB;
    w.key_dtype = engine::WeightDtype::F32;
    w.value_dtype = engine::WeightDtype::F32;
    w.conv_bf16 = false;
    float* fullP = nullptr;
    float* fullHistP = nullptr;
    const rt::BufferId fullOut = fx.alloc(T * hc * n_embd, &fullP);
    const rt::BufferId fullHist = fx.alloc(hist_len * hc_dim, &fullHistP);
    std::string failure;
    bool ok = expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, p, w, hidFullB, embFullB,
                                          histInB, fullHist, fullOut, nullptr, kTask),
                       failure);
    const auto runChunked = [&](const std::vector<std::uint32_t>& cuts, const char* label) {
        if (!ok) return;
        rt::BufferId histPrev = histInB;
        std::vector<float> collected;
        std::vector<float> lastHist(hist_len * hc_dim, 0.0f);
        std::size_t offset = 0;
        for (std::size_t ci = 0; ci < cuts.size(); ++ci) {
            const std::uint32_t tt = cuts[ci];
            std::vector<float> hidChunk(hidden.begin() + offset * hc * n_embd,
                                        hidden.begin() + (offset + tt) * hc * n_embd);
            std::vector<float> embChunk(emb.begin() + offset * ple_dim,
                                        emb.begin() + (offset + tt) * ple_dim);
            const rt::BufferId hidB = fx.upload(hidChunk.data(), hidChunk.size());
            const rt::BufferId embB = fx.upload(embChunk.data(), embChunk.size());
            float* chunkOutP = nullptr;
            float* nextHistP = nullptr;
            const rt::BufferId chunkOut = fx.alloc(tt * hc * n_embd, &chunkOutP);
            const rt::BufferId nextHist = fx.alloc(hist_len * hc_dim, &nextHistP);
            PleInjectParams pc = p;
            pc.tokens = tt;
            std::string f2;
            if (!expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, pc, w, hidB, embB,
                                             histPrev, nextHist, chunkOut, nullptr, kTask),
                          f2)) {
                failure = std::string(label) + ": " + f2;
                ok = false;
                return;
            }
            collected.insert(collected.end(), chunkOutP, chunkOutP + tt * hc * n_embd);
            for (std::uint32_t i = 0; i < hist_len * hc_dim; ++i) lastHist[i] = nextHistP[i];
            histPrev = nextHist;
            offset += tt;
        }
        if (ok) {
            if (collected.size() != hidden.size() ||
                std::memcmp(collected.data(), fullP, hidden.size() * sizeof(float)) != 0) {
                ok = false;
                failure = std::string(label) + ": 分块输出与单块不逐位相同";
                return;
            }
            if (std::memcmp(lastHist.data(), fullHistP, hist_len * hc_dim * sizeof(float)) != 0) {
                ok = false;
                failure = std::string(label) + ": 分块最终历史与单块不逐位相同";
            }
        }
    };
    runChunked({3, 4, 5}, "long_chunk_3+4+5");
    runChunked({1, 11}, "long_chunk_1+11");
    runChunked({9, 3}, "long_chunk_9+3");
    info = "T=12 (> hist_len=9) single-vs-chunked bitwise + nonzero hist in";
    report("ple_inject_t_gt_hist_chunked", ok, failure, info);
}

// 非法参数：空输入、非法几何、hist_len 不符、缓冲缺失/别名。
void testIllegalArguments(std::string& info) {
    (void)info;
    const std::uint32_t T = 1, hc = 2, n_embd = 2, ple_dim = 2, hist_len = 9;
    Fixture fx;
    const float ones[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<float> zeros(9 * 4, 0.0f);
    const rt::BufferId a = fx.upload(ones, 4);
    const rt::BufferId b = fx.upload(ones, 4);
    const rt::BufferId c = fx.upload(ones, 4);
    const rt::BufferId keyB = fx.upload(ones, 16);
    const rt::BufferId valueB = fx.upload(ones, 4);
    const rt::BufferId nkB = fx.upload(ones, 4);
    const rt::BufferId nqB = fx.upload(ones, 4);
    const rt::BufferId ncB = fx.upload(ones, 4);
    const rt::BufferId convB = fx.upload(ones, 16);
    const rt::BufferId histA = fx.upload(zeros.data(), zeros.size());
    const rt::BufferId histB = fx.upload(zeros.data(), zeros.size());
    PleInjectParams p;
    p.n_embd = n_embd;
    p.hc = hc;
    p.ple_dim = ple_dim;
    p.kernel_size = 4;
    p.dilation = 3;
    p.tokens = T;
    p.hist_len = hist_len;
    p.eps = 1e-6f;
    PleInjectWeights w;
    w.key = keyB;
    w.value = valueB;
    w.norm_key = nkB;
    w.norm_query = nqB;
    w.norm_conv = ncB;
    w.conv1d = convB;
    w.key_dtype = engine::WeightDtype::F32;
    w.value_dtype = engine::WeightDtype::F32;
    std::string failure;
    bool ok = true;
    const auto check = [&](const char* label, const PleInjectParams& pp, const PleInjectWeights& ww,
                           rt::BufferId hidden, rt::BufferId emb, rt::BufferId hin,
                           rt::BufferId hout, rt::BufferId out, const char* object) {
        std::string f2;
        const Qwen4expStatus st = engine::ple_inject(fx.cache, fx.queues, fx.pool, pp, ww, hidden,
                                                     emb, hin, hout, out, nullptr, kTask);
        if (!expectInvalid(st, object, f2)) {
            if (ok) {
                failure = std::string(label) + ": " + f2;
                ok = false;
            }
        }
    };
    PleInjectParams q = p;
    q.tokens = 0;
    check("tokens=0", q, w, a, b, histA, histB, c, "tokens");
    q = p;
    q.hc = 1;
    check("hc=1", q, w, a, b, histA, histB, c, "hc");
    q = p;
    q.n_embd = 0;
    check("n_embd=0", q, w, a, b, histA, histB, c, "n_embd");
    q = p;
    q.ple_dim = 0;
    check("ple_dim=0", q, w, a, b, histA, histB, c, "ple_dim");
    q = p;
    q.kernel_size = 0;
    check("kernel_size=0", q, w, a, b, histA, histB, c, "kernel_size");
    q = p;
    q.dilation = 0;
    check("dilation=0", q, w, a, b, histA, histB, c, "dilation");
    q = p;
    q.hist_len = 8;  // != (4-1)*3
    check("hist_len mismatch", q, w, a, b, histA, histB, c, "hist_len");
    q = p;
    q.eps = 0.0f;
    check("eps=0", q, w, a, b, histA, histB, c, "eps");
    q = p;
    q.hc = 4;
    q.n_embd = 3000;  // hc*n_embd = 12000 > 8192
    check("hc_dim>8192", q, w, a, b, histA, histB, c, "hc_dim");
    PleInjectWeights w2 = w;
    w2.key = 0;
    check("missing key", p, w2, a, b, histA, histB, c, "weights.key");
    w2 = w;
    w2.conv1d = 0;
    check("missing conv1d", p, w2, a, b, histA, histB, c, "weights.conv1d");
    check("hidden=0", p, w, 0, b, histA, histB, c, "hidden");
    check("ple_emb=0", p, w, a, 0, histA, histB, c, "ple_emb");
    check("hist same", p, w, a, b, histA, histA, c, "buffers");
    check("out==hidden", p, w, a, b, histA, histB, a, "buffers");
    report("illegal_arguments", ok, failure);
}

void testDeterminism(std::string& info) {
    (void)info;
    const std::uint32_t T = 3, hc = 4, n_embd = 4, ple_dim = 4, hc_dim = 16, hist_len = 9;
    Fixture fx;
    const rt::BufferId keyB = fx.upload(kPleA_key, hc_dim * ple_dim);
    const rt::BufferId valueB = fx.upload(kPleA_value, n_embd * ple_dim);
    const rt::BufferId nkB = fx.upload(kPleA_norm_key, hc_dim);
    const rt::BufferId nqB = fx.upload(kPleA_norm_query, hc_dim);
    const rt::BufferId ncB = fx.upload(kPleA_norm_conv, hc_dim);
    const rt::BufferId convB = fx.upload(kPleA_conv1d, hc_dim * 4);
    const rt::BufferId hiddenB = fx.upload(kPleA_hidden, T * hc * n_embd);
    const rt::BufferId embB = fx.upload(kPleA_ple_emb, T * ple_dim);
    const rt::BufferId histInB = fx.upload(kPleA_hist_in, hist_len * hc_dim);
    float* o1 = nullptr;
    float* o2 = nullptr;
    float* h1 = nullptr;
    float* h2 = nullptr;
    const rt::BufferId out1 = fx.alloc(T * hc * n_embd, &o1);
    const rt::BufferId out2 = fx.alloc(T * hc * n_embd, &o2);
    const rt::BufferId ho1 = fx.alloc(hist_len * hc_dim, &h1);
    const rt::BufferId ho2 = fx.alloc(hist_len * hc_dim, &h2);
    PleInjectParams p;
    p.n_embd = n_embd;
    p.hc = hc;
    p.ple_dim = ple_dim;
    p.kernel_size = 4;
    p.dilation = 3;
    p.tokens = T;
    p.hist_len = hist_len;
    p.eps = 1e-6f;
    PleInjectWeights w;
    w.key = keyB;
    w.value = valueB;
    w.norm_key = nkB;
    w.norm_query = nqB;
    w.norm_conv = ncB;
    w.conv1d = convB;
    w.key_dtype = engine::WeightDtype::F32;
    w.value_dtype = engine::WeightDtype::F32;
    std::string failure;
    bool ok = expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, p, w, hiddenB, embB,
                                          histInB, ho1, out1, nullptr, kTask),
                       failure);
    if (ok) {
        ok = expectOk(engine::ple_inject(fx.cache, fx.queues, fx.pool, p, w, hiddenB, embB,
                                         histInB, ho2, out2, nullptr, kTask),
                      failure);
    }
    if (ok) {
        if (std::memcmp(o1, o2, T * hc * n_embd * sizeof(float)) != 0 ||
            std::memcmp(h1, h2, hist_len * hc_dim * sizeof(float)) != 0) {
            ok = false;
            failure = "两次运行不逐位相同";
        }
    }
    report("determinism_bitwise", ok, failure);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    {
        std::string failure;
        const bool ok = testContextAnchors(failure);
        report("ple_context_anchors", ok, failure);
    }
    {
        std::string failure;
        const bool ok = testHashRowsAnchors(failure);
        report("ple_hash_rows_anchors", ok, failure);
    }
    std::string info;
    testInjectAnchor(info);
    info.clear();
    testInjectSynthetic(info);
    info.clear();
    testInjectChunkedBitwise(info);
    info.clear();
    testKernelAnchors(info);
    info.clear();
    testPleGateKnee(info);
    info.clear();
    testConvLongHistory(info);
    info.clear();
    testInjectLongTChunked(info);
    info.clear();
    testIllegalArguments(info);
    testDeterminism(info);

    if (g_ran == 0) {
        std::printf("[qwen4exp_ple_selftest] no tests ran\n");
        return a04::kExitNoTestsRun;
    }
    std::printf("[qwen4exp_ple_selftest] ran=%d failures=%d\n", g_ran, g_failures);
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
