// tests/engine/qwen4exp_scheduler_test.cpp —— J04a scheduler 自测（qwen4exp_scheduler_selftest）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §5（并发模型：单调度线程 + 单一
// QueueSet + 块粒度交替；§5.2 策略；§5.3 公平性口径；§5.4 与 I02 关系）。
// 任务卡：docs/engine/tasks/J.md J04「实现同模型分批、分块预填与轮转调度，分三卡」。
// 本卡 J04a：可重入块步骤拆分 + 调度骨架（策略细化 J04b、预填分块 J04c 留后两卡）。
//
// 覆盖：
//   A. 离线（不需权重/设备）：
//      - sched_env_contract：开关 QWEN4EXP_SCHEDULER 默认 0；1/true/on 开；非法值拒收；
//   B. GPU 合成小模型（3 层 SSM/PLE/ATTN；不依赖真模型）：
//      - sched_block_step_api：块执行器契约（create/stats/自动扩容/release）、
//        会话级 Scratch 跨块保持（块间 pool liveBytes 不变、pool_allocs 不增）、
//        PrefillChunk / DecodeStep / SpecVerify 三种块走同一 append 路径且 logits 与
//        append_qwen4exp_session 逐位一致（SpecVerify = I02 接口预留：T=k append 当一块）；
//        非法参数拒收且会话状态不变；
//      - sched_synth_two_sessions_alternating：两会话交替块执行——各自 token 序列 +
//        step_logits 与「独占串行跑（直通 generate）」逐位一致；块次序严格交替
//        A P / B P / A D / B D / ...；会话终态 position/tokens_seen 一致；
//      - sched_synth_cancel_isolation：取消 A 时同批 B 的块序列与结果不受扰动（B 与
//        串行逐位一致、块序列与无取消对照一致）；A 的块在取消后不再产出 token；A 的
//        job 记录可清理（prune 归还 Scratch、id 失效）、会话状态一致且可 clear 重用；
//        should_cancel 路径 = 块跑完即停（位置已推进、本块 logits 不消费）；
//        request_cancel 的终态与「直通 generate 在同一检查点取消」逐位一致（B1）；
//      - sched_synth_cancel_two_state_parity：取消两态一致性——同一请求、同一取消
//        时点（should_cancel 第 N 次调用命中，N=1..5），SCHEDULER=0 与 =1 的可见输出
//        （tokens/step_logits/finish/cancelled）+ 会话终态（position/tokens_seen）
//        逐位一致；
//      - sched_synth_three_session_fairness：三会话 FIFO 轮转骨架快照断言（A/B/C
//        长/中/短混合 16 块：相邻两块之间至多 N-1 个其他会话块、活跃期无同会话连续
//        块、短请求先完成）；**只是 J04a 骨架的快照断言，不是 §5.3 的排队时长排序
//        与 TTFT 硬指标（留 J04b/J04c）**；各自结果与串行逐位一致；weight != 1 拒收；
//      - sched_synth_env_switch：QWEN4EXP_SCHEDULER=1 时 generate_qwen4exp 走调度器
//        （单 job）与 =0 直通路径逐位一致（length / eos / cancel / collect_logits=false /
//        max_tokens=0）；非法 env 值拒收；
//      - sched_synth_threaded_cancel：另一线程在块执行中置取消（原子标记）——在途块
//        跑完即停、A 输出为串行结果的前缀且会话终态满足 position == prompt + 已输出数、
//        tokens_seen == prompt + 已输出 token，B 不受扰；
//      - sched_synth_failure_isolation：A 的块失败（超 max_ctx）→ job Failed + run 传播
//        CapacityExceeded；B 照常完成且与串行逐位一致；
//      - sched_synth_multi_failure_drain：两个 job 失败 + 一个成功——run 返回首个失败、
//        其余照常跑完（drain），两个失败 job 各自 status 保留 CapacityExceeded。
//   C. 真实主模型（模型 / spec 缺失或 J04_SKIP_REAL=1 即 SKIP）：
//      - real_two_sessions_alternating：真模型两会话交替块执行 vs 各自串行逐位
//        （token 序列 + step_logits memcmp==0）；
//      - real_cancel_in_flight：真模型上另一线程在 decode 块执行中取消 A——块跑完
//        （position 推进）后停止、B 与串行逐位一致。
//   D. J04c 预填分块（env QWEN4EXP_PREFILL_CHUNK）：
//      - sched_prefill_chunk_env（离线）：env 契约——未设/空/0 = 整段一块（J04a 现状）；
//        4 的倍数（4/8/16/32/64/128/12/0008）合法；1/3/5/6/7/10、负数、+号、空白、
//        非数字、小数、溢出 → InvalidArgument；
//      - sched_prefill_chunk_numeric：T=64 切 8/16/32/64 块 + T=40 切 16（[16,16,8]，
//        块边界在页边界 32）/24（[24,16]）+ chunk>prompt 退整块 + chunk=0/未设（J04a
//        现状）+ paged 会话（页 32）chunk=16 跨页边界：tokens + step_logits + 终态
//        position/tokens_seen 与整块逐位一致；SCHEDULER=1+PREFILL_CHUNK=16 端到端逐位；
//      - sched_prefill_chunk_boundaries：chunk=4/8/12/16/24/32/64/128/0/未设 的块序列
//        与逐位；chunk>prompt 长度退整块；chunk==prompt 一块；非法 chunk（1/2/3/5/6/7/
//        10/-4/+8/" 8"/"8 "/abc/4.0/4294967296）submit 拒收（InvalidArgument，object=
//        QWEN4EXP_PREFILL_CHUNK）且不建 job/不入队/不分配执行器/会话不动；
//      - sched_prefill_chunk_interleave：A 预填 4 块之间插入 B 的预填 + decode 块——
//        块序严格 A P16 / B P3 / A P16 / B D / A P16 / B D / A P16 / B D / A D×3；
//        A 终态与无插值（整块串行）逐位一致、B 正常完成且与串行逐位一致；块日志
//        start_ns/elapsed_ns 单调不重叠（时序观测：B 首 token 在 A 第 1 块后产出、
//        B 的首个 decode 块插在 A 第 2/4 块之后）；
//      - sched_prefill_chunk_scratch：池水位——chunk=16 时执行器容量 = 16（logits
//        [16,64]，不是 [64,64]）；6 块执行期间每步池 liveBytes 不变（0 分配/0 释放）；
//        prune 归还回会话基线；chunk=0 容量 = prompt_tokens（J04a 不变）；
//      - sched_prefill_chunk_cancel：分块预填中途取消（should_cancel 第 1/2 次命中）——
//        取消在块边界生效：position = 已追加 prompt 前缀长度（16/32）、tokens_seen =
//        prompt 前缀、tokens 空、剩余块不追加；同批 B 不受扰且与串行逐位一致；
//        chunk=0 时第 1 次命中 = 整段预填后停（position=prompt，J04a 口径）。
//
//   D. J04b 策略（B10）：
//      - sched_policy_env_contract（离线）：QWEN4EXP_SCHED_POLICY = rr/weighted/aging 契约；
//      - sched_policy_env_select：5 参构造读 env、非法 env 拒收、显式策略构造忽略 env；
//      - sched_policy_weighted_ratio：weight=2 vs 1 的 60 块配额比 ≈2:1（A=40/B=20），
//        weight=0 / 65 拒收；
//      - sched_policy_bitwise_parity：rr/weighted/aging 三策略下两会话 tokens+step_logits
//        与独占串行逐位一致；
//      - sched_policy_anti_starvation：长 100 块 + 短会话轮流（各 3 块，末位 1 块）200 块，
//        短会话最大连续等待 ≤ 写死界（rr 1 / weighted 4 / aging 2，aging 收紧）；
//      - sched_policy_batch_and_ttft：同模型 3 会话一批 + 两个合成模型句柄的批次形态与
//        切换计数 + block_log 的 first_block/wait_blocks（首块排队延迟 = 排队 TTFT）。
//
//   E. J04bc 组合用例（J04b 策略 × J04c 分块；找茬 J04bc B1/B2 补测）：
//      - sched_policy_chunk_matrix：rr/weighted/aging × chunk 0/16 六格（A prompt64 切块
//        + B prompt3 decode 插入）：A/B tokens + step_logits + 终态 position/tokens_seen
//        与独占串行（chunk=0 直通 / chunk=16 单会话同 chunk）逐位一致；块序列 +
//        wait_blocks + first_block 与合并口径模拟逐块一致；
//      - sched_policy_chunk_weighted_quota：weighted × chunk=16，A(weight=2, 4 预填块) /
//        B(weight=1) 60 块窗口 A=40 / B=20（2.000:1）；中间预填块按普通块计入 pass
//        （累计保留、不重置；回队 ready_since=clock 重计等待）——逐块比对口径模拟；
//      - sched_policy_chunk_aging_wait：aging × chunk=16，60 块窗口 A=35 / B=25；每条
//        wait_blocks == 该会话上一块之后到本块之前的其他会话块数（A 的中间预填块各只让
//        B 等待 +1、不重复计；A 自己的块不计入自身等待）——独立不变量 + 口径模拟；
//      - sched_chunk_cancel_request_between：跨线程 request_cancel × 分块——B 在 A 的
//        中间预填块之间被取消（k=1..4）：B 的 tokens/step_logits/终态 position/tokens_seen
//        与直通 should_cancel 第 k 次命中逐位一致；A 与独占串行逐位一致、不受扰；
//      - sched_chunk_cancel_request_prefix：SSE 断连语义——跨线程 request_cancel 落在 A
//        第 k 块（k<=3 为中间预填块）之后：A 已追加前缀语义 position=k×16、tokens_seen=
//        prompt 前缀、tokens/step_logits 空、剩余块不追加，与 should_cancel 第 k 次命中
//        （J04c 口径）逐位一致；B 与直通逐位一致。
//
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"
#include "qwen4exp_prefix.hpp"
#include "qwen4exp_scheduler.hpp"

#include "attention.hpp"
#include "buffer.hpp"
#include "device.hpp"
#include "gemm.hpp"
#include "gemv.hpp"
#include "kernels.hpp"
#include "pipeline.hpp"
#include "q4_1_cpu.hpp"
#include "queue.hpp"
#include "qwen4exp_kernels_gdn.hpp"
#include "qwen4exp_kernels_hc.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "qwen4exp_kernels_qsa.hpp"
#include "runtime.hpp"
#include "test_support.hpp"
#include "tokenizer.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using engine::Qwen4expLayerKind;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expSession;
using engine::Qwen4expTensor;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_scheduler_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_scheduler_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_scheduler_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_scheduler_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

// env 切换（RAII：析构恢复原值）。
struct EnvGuard {
    std::string name;
    bool had = false;
    std::string old;
    EnvGuard(const char* n, const char* value) : name(n) {
        const char* cur = std::getenv(n);
        if (cur != nullptr) {
            had = true;
            old = cur;
        }
        if (value == nullptr) {
            unsetenv(n);
        } else {
            setenv(n, value, 1);
        }
    }
    ~EnvGuard() {
        if (had) {
            setenv(name.c_str(), old.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};


// ---------------------------------------------------------------------------
// 编码辅助（合成权重用；不调用被测代码）
// ---------------------------------------------------------------------------

std::uint16_t f32ToF16(float f) {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
    const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127;
    const std::uint32_t mant = x & 0x7FFFFFu;
    if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (exp < -14) return sign;  // 次正规/下溢按 0（合成值不落此区间）
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint16_t>(exp + 15) << 10) |
                                      static_cast<std::uint16_t>(mant >> 13));
}

void putU16(std::uint8_t* dst, std::uint16_t v) {
    dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
    dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}

std::uint16_t bf16Of(float f) {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const std::uint32_t rounded = x + 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<std::uint16_t>(rounded >> 16);
}

// Q8_0 行编码：每 32 元素一块（d = max_abs/127 的 fp16 + 32×int8）。
std::vector<std::uint8_t> encodeQ8Matrix(const std::vector<float>& vals, std::uint32_t rows,
                                         std::uint32_t cols) {
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t stride = blocks * 34u;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(rows) * stride, 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = out.data() + static_cast<std::size_t>(r) * stride + b * 34u;
            float maxAbs = 0.0f;
            for (std::uint32_t j = 0; j < 32u && b * 32u + j < cols; ++j) {
                const float v = vals[static_cast<std::size_t>(r) * cols + b * 32u + j];
                maxAbs = std::max(maxAbs, std::fabs(v));
            }
            const float d = maxAbs > 0.0f ? maxAbs / 127.0f : 0.0f;
            putU16(blk, f32ToF16(d));
            for (std::uint32_t j = 0; j < 32u && b * 32u + j < cols; ++j) {
                const float v = vals[static_cast<std::size_t>(r) * cols + b * 32u + j];
                int q = d > 0.0f ? static_cast<int>(std::lround(v / d)) : 0;
                q = std::max(-127, std::min(127, q));
                blk[2u + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> encodeBF16Matrix(const std::vector<float>& vals) {
    std::vector<std::uint8_t> out(vals.size() * 2u, 0u);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        putU16(out.data() + i * 2u, bf16Of(vals[i]));
    }
    return out;
}

std::vector<std::uint8_t> encodeF32Matrix(const std::vector<float>& vals) {
    std::vector<std::uint8_t> out(vals.size() * 4u, 0u);
    std::memcpy(out.data(), vals.data(), vals.size() * 4u);
    return out;
}

constexpr float kIq4Lut[16] = {-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
                               1.0f,    13.0f,   25.0f,  38.0f,  53.0f,  69.0f,  89.0f,  113.0f};

// IQ4_NL 行编码（d = 1/64 的 fp16 精确值；值吸附到最近 LUT 档）。
std::vector<std::uint8_t> encodeIq4NlRows(const std::vector<float>& vals, std::uint32_t rows,
                                          std::uint32_t cols) {
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t stride = blocks * 18u;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(rows) * stride, 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = out.data() + static_cast<std::size_t>(r) * stride + b * 18u;
            putU16(blk, f32ToF16(1.0f / 64.0f));
            for (std::uint32_t j = 0; j < 16u; ++j) {
                for (int half = 0; half < 2; ++half) {
                    const std::uint32_t elem = b * 32u + half * 16u + j;
                    float v = elem < cols ? vals[static_cast<std::size_t>(r) * cols + elem] : 0.0f;
                    int best = 0;
                    float bestD = 1e30f;
                    for (int n = 0; n < 16; ++n) {
                        const float diff = std::fabs(v - kIq4Lut[n] / 64.0f);
                        if (diff < bestD) {
                            bestD = diff;
                            best = n;
                        }
                    }
                    if (half == 0) {
                        blk[2u + j] = static_cast<std::uint8_t>((blk[2u + j] & 0xF0u) | best);
                    } else {
                        blk[2u + j] = static_cast<std::uint8_t>((blk[2u + j] & 0x0Fu) |
                                                               (best << 4));
                    }
                }
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> encodeQ4K3D(std::uint32_t in_dim, std::uint32_t out_dim,
                                      std::uint32_t n_expert, int nameSeed) {
    const std::uint32_t stride = ((in_dim + 255u) / 256u) * 144u;
    const std::uint32_t blocks = (in_dim + 255u) / 256u;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n_expert) * out_dim * stride, 0u);
    for (std::uint32_t e = 0; e < n_expert; ++e) {
        for (std::uint32_t r = 0; r < out_dim; ++r) {
            std::uint8_t* row = buf.data() + (static_cast<std::size_t>(e) * out_dim + r) * stride;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                std::uint8_t* blk = row + static_cast<std::size_t>(b) * 144u;
                putU16(blk, 0x3C00u);      // d = 1.0
                putU16(blk + 2, 0x0000u);  // dmin = 0
                for (std::uint32_t j = 0; j < 4u; ++j) {
                    blk[4u + j] = 1u;
                    blk[12u + j] = 1u;
                }
                for (std::uint32_t i = 0; i < 256u && b * 256u + i < in_dim; ++i) {
                    const std::uint32_t col = b * 256u + i;
                    const std::uint32_t q = static_cast<std::uint32_t>(
                        (e * 3u + r * 5u + col * 7u + static_cast<std::uint32_t>(nameSeed)) % 16u);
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

// ---------------------------------------------------------------------------
// 合成模型配置与 spec
// ---------------------------------------------------------------------------

struct SynthCfg {
    int block_count = 3;
    std::vector<int> recurrent;
    std::vector<int> ratios;
    std::vector<int> ple_layers = {1};
    int n_embd = 256;
    int n_head = 2;
    int n_head_kv = 1;
    int head_dim = 256;
    int value_length = 256;
    int hc = 2;
    int hc_lr = 32;
    int n_expert = 4;
    int n_expert_used = 2;
    int n_ff = 256;
    int n_ff_shexp = 256;
    int n_embd_per_layer = 32;
    int ssm_d_conv = 4;
    int ssm_state = 128;
    int ssm_dt_rank = 2;
    int ssm_group = 1;
    int ssm_inner = 256;
    int indexer_head_count = 2;
    int indexer_key_length = 64;
    int indexer_top_k = 4;
    int ple_ngram = 3;
    int ple_heads_per_ngram = 4;  // ple_heads = heads*(ngram-1) = 8；ple_dim = 8*32 = n_embd=256
    int ple_conv_kernel = 4;
    int ple_eos = 248044;
    int n_vocab = 64;
    int ple_rows = 128;
    int n_shards = 1;
};

SynthCfg cfg3() {
    SynthCfg c;
    c.block_count = 3;
    c.recurrent = {1, 1, 0};
    c.ratios = {0, 0, 4};
    c.ple_layers = {1};
    return c;
}


struct DtypeDef {
    const char* name;
    int type_id;
    std::uint64_t block_size;
    std::uint64_t type_size;
};

DtypeDef dtypeOfSuffix(const std::string& suffix) {
    if (suffix == "hc_attn_norm.weight" || suffix == "hc_ffn_norm.weight" ||
        suffix == "ffn_gate_inp.weight" || suffix == "ffn_gate_inp_shexp.weight" ||
        suffix == "ssm_conv1d.weight" || suffix == "ssm_dt.bias" || suffix == "ssm_a" ||
        suffix == "ssm_norm.weight" || suffix == "attn_q_norm.weight" ||
        suffix == "attn_k_norm.weight" || suffix == "indexer.q_norm.weight" ||
        suffix == "indexer.k_norm.weight" || suffix == "ple_norm_key.weight" ||
        suffix == "ple_norm_query.weight" || suffix == "ple_norm_conv.weight" ||
        suffix == "output_hc_norm.weight") {
        return {"F32", 0, 1, 4};
    }
    if (suffix == "hc_ffn_down_inject.weight" || suffix == "hc_ffn_up.weight" ||
        suffix == "ssm_beta_alpha.weight" || suffix == "indexer.q_proj.weight" ||
        suffix == "indexer.k_proj.weight" || suffix == "ple_conv1d.weight" ||
        suffix == "output_hc_down.weight" || suffix == "output_hc_up.weight") {
        return {"BF16", 30, 1, 2};
    }
    if (suffix == "ffn_gate_exps.weight" || suffix == "ffn_up_exps.weight" ||
        suffix == "ffn_down_exps.weight") {
        return {"Q4_K", 12, 256, 144};
    }
    if (suffix == "per_layer_token_embd.weight") {
        return {"IQ4_NL", 20, 32, 18};
    }
    return {"Q8_0", 8, 32, 34};
}

std::uint64_t nbytesOf(const std::vector<std::uint64_t>& dims, const DtypeDef& d) {
    unsigned __int128 n = 1;
    for (std::uint64_t v : dims) n *= static_cast<unsigned __int128>(v);
    unsigned __int128 blocks =
        (n + static_cast<unsigned __int128>(d.block_size) - 1) /
        static_cast<unsigned __int128>(d.block_size);
    return static_cast<std::uint64_t>(blocks * d.type_size);
}

std::string makeSynthSpec(const SynthCfg& c) {
    const auto u = [](int v) { return static_cast<std::uint64_t>(v); };
    const int hc_dim = c.hc * c.n_embd;
    const int hc_fused = c.hc_lr + c.hc;
    const int key_dim = c.ssm_state * c.ssm_group;
    const int value_dim = c.ssm_inner;
    const int conv_dim = 2 * key_dim + value_dim;
    const int qkv_gate = conv_dim + value_dim;
    struct T {
        std::string name;
        std::vector<std::uint64_t> dims;
        DtypeDef dt;
        std::uint64_t nbytes;
        int shard;
    };
    std::vector<T> ts;
    auto add = [&](const std::string& name, const std::vector<std::uint64_t>& dims,
                   const std::string& suffix) {
        DtypeDef dt = dtypeOfSuffix(suffix);
        ts.push_back({name, dims, dt, nbytesOf(dims, dt), 0});
    };
    add("token_embd.weight", {u(c.n_embd), u(c.n_vocab)}, "token_embd.weight");
    add("output.weight", {u(c.n_embd), u(c.n_vocab)}, "output.weight");
    add("output_hc_norm.weight", {u(hc_dim)}, "output_hc_norm.weight");
    add("output_hc_down.weight", {u(hc_dim), u(c.hc_lr)}, "output_hc_down.weight");
    add("output_hc_up.weight", {u(c.hc_lr), u(hc_dim)}, "output_hc_up.weight");
    add("per_layer_token_embd.weight", {u(c.n_embd_per_layer), u(c.ple_rows)},
        "per_layer_token_embd.weight");
    for (int il = 0; il < c.block_count; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool rec = c.recurrent[static_cast<std::size_t>(il)] != 0;
        const bool isPle =
            std::find(c.ple_layers.begin(), c.ple_layers.end(), il) != c.ple_layers.end();
        auto ad = [&](const char* suffix, const std::vector<std::uint64_t>& d) {
            add(p + suffix, d, suffix);
        };
        ad("hc_attn_norm.weight", {u(hc_dim)});
        ad("hc_attn_down_inject.weight", {u(hc_dim), u(hc_fused)});
        ad("hc_attn_up.weight", {u(c.hc_lr), u(hc_dim)});
        ad("hc_ffn_norm.weight", {u(hc_dim)});
        ad("hc_ffn_down_inject.weight", {u(hc_dim), u(hc_fused)});
        ad("hc_ffn_up.weight", {u(c.hc_lr), u(hc_dim)});
        ad("ffn_gate_inp.weight", {u(c.n_embd), u(c.n_expert)});
        ad("ffn_gate_inp_shexp.weight", {u(c.n_embd)});
        ad("ffn_gate_exps.weight", {u(c.n_embd), u(c.n_ff), u(c.n_expert)});
        ad("ffn_up_exps.weight", {u(c.n_embd), u(c.n_ff), u(c.n_expert)});
        ad("ffn_down_exps.weight", {u(c.n_ff), u(c.n_embd), u(c.n_expert)});
        ad("ffn_gate_shexp.weight", {u(c.n_embd), u(c.n_ff_shexp)});
        ad("ffn_up_shexp.weight", {u(c.n_embd), u(c.n_ff_shexp)});
        ad("ffn_down_shexp.weight", {u(c.n_ff_shexp), u(c.n_embd)});
        if (rec) {
            ad("attn_qkv_gate.weight", {u(c.n_embd), u(qkv_gate)});
            ad("ssm_conv1d.weight", {u(c.ssm_d_conv), u(conv_dim)});
            ad("ssm_dt.bias", {u(c.ssm_dt_rank)});
            ad("ssm_a", {u(c.ssm_dt_rank)});
            ad("ssm_beta_alpha.weight", {u(c.n_embd), u(2 * c.ssm_dt_rank)});
            ad("ssm_norm.weight", {u(c.ssm_state)});
            ad("ssm_out.weight", {u(value_dim), u(c.n_embd)});
            if (isPle) {
                ad("ple_key.weight", {u(c.n_embd), u(hc_dim)});
                ad("ple_value.weight", {u(c.n_embd), u(c.n_embd)});
                ad("ple_norm_key.weight", {u(hc_dim)});
                ad("ple_norm_query.weight", {u(hc_dim)});
                ad("ple_norm_conv.weight", {u(hc_dim)});
                ad("ple_conv1d.weight", {u(c.ple_conv_kernel), u(hc_dim)});
            }
        } else {
            ad("attn_q.weight", {u(c.n_embd), u(2 * c.n_head * c.head_dim)});
            ad("attn_k.weight", {u(c.n_embd), u(c.n_head_kv * c.head_dim)});
            ad("attn_v.weight", {u(c.n_embd), u(c.n_head_kv * c.value_length)});
            ad("attn_output.weight", {u(c.n_head * c.head_dim), u(c.n_embd)});
            ad("attn_q_norm.weight", {u(c.head_dim)});
            ad("attn_k_norm.weight", {u(c.head_dim)});
            ad("indexer.q_proj.weight", {u(c.n_embd), u(c.indexer_head_count * c.indexer_key_length)});
            ad("indexer.k_proj.weight", {u(c.n_embd), u(c.indexer_key_length)});
            ad("indexer.q_norm.weight", {u(c.indexer_key_length)});
            ad("indexer.k_norm.weight", {u(c.indexer_key_length)});
        }
    }
    std::sort(ts.begin(), ts.end(), [](const T& a, const T& b) { return a.name < b.name; });
    std::ostringstream o;
    o << "{\n  \"spec_version\": 1,\n  \"model_label\": \"synth-qwen4exp\",\n"
      << "  \"architecture\": \"qwen4exp\",\n"
      << "  \"shards\": [{\"name\": \"model-00001-of-00001.gguf\", \"bytes\": 1048576, "
         "\"sha256\": \"00\"}],\n"
      << "  \"tensor_count\": " << ts.size() << ",\n  \"tensors\": [\n";
    for (std::size_t i = 0; i < ts.size(); ++i) {
        const T& t = ts[i];
        o << "    {\"name\": \"" << t.name << "\", \"dims\": [";
        for (std::size_t d = 0; d < t.dims.size(); ++d) {
            if (d > 0) o << ", ";
            o << t.dims[d];
        }
        o << "], \"type\": \"" << t.dt.name << "\", \"type_id\": " << t.dt.type_id
          << ", \"offset\": " << (i * 4096) << ", \"nbytes\": " << t.nbytes
          << ", \"shard\": \"model-00001-of-00001.gguf\"}" << (i + 1 == ts.size() ? "\n" : ",\n");
    }
    o << "  ],\n  \"kv\": {\"block_count\": " << c.block_count
      << ", \"embedding_length\": " << c.n_embd << ", \"feed_forward_length\": null"
      << ", \"head_count\": " << c.n_head << ", \"head_count_kv\": " << c.n_head_kv
      << ", \"head_dim\": " << c.head_dim << ", \"value_length\": " << c.value_length
      << ", \"context_length\": 4096, \"rms_eps\": 9.999999974752427e-07"
      << ", \"rope_freq_base\": 10000000.0, \"rope_sections\": [11, 11, 10, 0]},\n"
      << "  \"tokenizer\": {\"eos_id\": 248046, \"add_bos\": false, \"add_eos\": false},\n"
      << "  \"qwen4exp\": {\n"
      << "    \"hyper_connection_count\": " << c.hc << ",\n"
      << "    \"hyper_connection_low_rank\": " << c.hc_lr << ",\n"
      << "    \"expert_count\": " << c.n_expert << ",\n"
      << "    \"expert_used_count\": " << c.n_expert_used << ",\n"
      << "    \"expert_feed_forward_length\": " << c.n_ff << ",\n"
      << "    \"expert_shared_feed_forward_length\": " << c.n_ff_shexp << ",\n"
      << "    \"embedding_length_per_layer_input\": " << c.n_embd_per_layer << ",\n"
      << "    \"full_attention_interval\": 4,\n"
      << "    \"ssm_conv_kernel\": " << c.ssm_d_conv << ",\n"
      << "    \"ssm_inner_size\": " << c.ssm_inner << ",\n"
      << "    \"ssm_state_size\": " << c.ssm_state << ",\n"
      << "    \"ssm_time_step_rank\": " << c.ssm_dt_rank << ",\n"
      << "    \"ssm_group_count\": " << c.ssm_group << ",\n"
      << "    \"indexer_head_count\": " << c.indexer_head_count << ",\n"
      << "    \"indexer_key_length\": " << c.indexer_key_length << ",\n"
      << "    \"indexer_top_k\": " << c.indexer_top_k << ",\n"
      << "    \"ple_ngram_size\": " << c.ple_ngram << ",\n"
      << "    \"ple_heads_per_ngram\": " << c.ple_heads_per_ngram << ",\n"
      << "    \"ple_conv_kernel\": " << c.ple_conv_kernel << ",\n"
      << "    \"ple_eos_token_id\": " << c.ple_eos << ",\n"
      << "    \"ple_image_token_id\": 248056,\n"
      << "    \"recurrent_layers\": [";
    for (std::size_t i = 0; i < c.recurrent.size(); ++i) {
        if (i > 0) o << ", ";
        o << (c.recurrent[i] ? "true" : "false");
    }
    o << "],\n    \"compress_ratios\": [";
    for (std::size_t i = 0; i < c.ratios.size(); ++i) {
        if (i > 0) o << ", ";
        o << c.ratios[i];
    }
    o << "],\n    \"ple_layers\": [";
    for (std::size_t i = 0; i < c.ple_layers.size(); ++i) {
        if (i > 0) o << ", ";
        o << c.ple_layers[i];
    }
    o << "],\n    \"ple_layer_multipliers\": [3, 5, 7],\n";
    const int n_heads = c.ple_heads_per_ngram * (c.ple_ngram - 1);
    o << "    \"ple_head_offsets\": [";
    for (int h = 0; h < n_heads; ++h) {
        if (h > 0) o << ", ";
        o << (h * 4);
    }
    o << "],\n    \"ple_head_vocab_sizes\": [";
    for (int h = 0; h < n_heads; ++h) {
        if (h > 0) o << ", ";
        o << 4;
    }
    o << "]\n  }\n}\n";
    return o.str();
}

// ---------------------------------------------------------------------------
// 测试夹具（Device / BufferPool / PipelineCache / QueueSet）
// ---------------------------------------------------------------------------

struct Fx {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::PipelineCache cache{device};
    rt::QueueSet queues{device, pool};
};

bool allocBuf(rt::BufferPool& pool, std::uint64_t bytes, rt::BufferId& id, void*& ptr,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "g09.selftest");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
        return false;
    }
    return true;
}

struct Buf {
    rt::BufferId id = 0;
    void* ptr = nullptr;
    std::uint64_t bytes = 0;
};

struct TBufs {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;
    bool keep = false;
    explicit TBufs(rt::BufferPool& p) : pool(&p) {}
    bool allocFloats(std::uint64_t n, Buf& out, std::string& err) {
        void* ptr = nullptr;
        if (!allocBuf(*pool, n * sizeof(float), out.id, ptr, err)) return false;
        out.ptr = ptr;
        out.bytes = n * sizeof(float);
        ids.push_back(out.id);
        return true;
    }
    bool allocBytes(std::uint64_t bytes, Buf& out, std::string& err) {
        void* ptr = nullptr;
        if (!allocBuf(*pool, bytes, out.id, ptr, err)) return false;
        out.ptr = ptr;
        out.bytes = bytes;
        ids.push_back(out.id);
        return true;
    }
    void releaseAll() {
        for (rt::BufferId id : ids) {
            if (id != 0) pool->release(id, "g09.selftest");
        }
        ids.clear();
    }
    ~TBufs() {
        if (!keep) releaseAll();
    }
};



// ---------------------------------------------------------------------------
// 合成权重构造（直接建 GPU 缓冲，不经 GGUF 加载器）
// ---------------------------------------------------------------------------

int nameSeed(const std::string& name) {
    int s = 0;
    for (char ch : name) s = (s * 31 + static_cast<unsigned char>(ch)) % 9973;
    return s;
}

float genValue(const std::string& name, std::uint64_t idx) {
    const int s = nameSeed(name);
    if (name.size() >= 5 && name.find("ssm_a") != std::string::npos &&
        name.find("ssm_norm") == std::string::npos) {
        return -0.5f - 0.1f * static_cast<float>(idx % 4u);
    }
    if (name.find("ssm_dt.bias") != std::string::npos) {
        return 0.05f * static_cast<float>(static_cast<int>(idx % 5u) - 2);
    }
    if (name.find("norm") != std::string::npos || name.find("ssm_a") != std::string::npos) {
        return 1.0f + 0.05f * static_cast<float>(static_cast<int>((idx * 7u + s) % 5u) - 2);
    }
    const std::uint64_t v = (idx * 37u + static_cast<std::uint64_t>(s) * 13u) % 13u;
    return (static_cast<float>(v) - 6.0f) * 0.02f;
}

std::vector<std::uint8_t> genTensorBytes(const Qwen4expTensor& t) {
    std::uint64_t numel = 1;
    for (std::uint64_t d : t.dims) numel *= d;
    const std::string& dt = t.dtype;
    if (dt == "Q4_K") {
        // [in, out, n_expert]
        return encodeQ4K3D(static_cast<std::uint32_t>(t.dims[0]),
                           static_cast<std::uint32_t>(t.dims[1]),
                           static_cast<std::uint32_t>(t.dims[2]), nameSeed(t.name));
    }
    if (dt == "IQ4_NL") {
        const std::uint32_t cols = static_cast<std::uint32_t>(t.dims[0]);
        const std::uint32_t rows = static_cast<std::uint32_t>(t.dims[1]);
        std::vector<float> vals(numel);
        for (std::uint64_t i = 0; i < numel; ++i) vals[i] = genValue(t.name, i);
        return encodeIq4NlRows(vals, rows, cols);
    }
    if (dt == "Q8_0") {
        const std::uint32_t cols = static_cast<std::uint32_t>(t.dims[0]);
        const std::uint32_t rows = static_cast<std::uint32_t>(numel / cols);
        std::vector<float> vals(numel);
        for (std::uint64_t i = 0; i < numel; ++i) vals[i] = genValue(t.name, i);
        return encodeQ8Matrix(vals, rows, cols);
    }
    std::vector<float> vals(numel);
    for (std::uint64_t i = 0; i < numel; ++i) vals[i] = genValue(t.name, i);
    if (dt == "BF16") return encodeBF16Matrix(vals);
    return encodeF32Matrix(vals);
}

bool buildSynthWeights(rt::BufferPool& pool, const Qwen4expPlan& plan, engine::Qwen4expWeights& w,
                       std::string& err) {
    const engine::Qwen4expHparams& hp = plan.hparams();
    w.layers.resize(static_cast<std::size_t>(hp.block_count));
    auto uploadTensor = [&](const Qwen4expTensor* t, rt::BufferId* out, void** ptrOut) -> bool {
        if (t == nullptr) {
            err = "缺张量（合成 plan）";
            return false;
        }
        const std::vector<std::uint8_t> bytes = genTensorBytes(*t);
        Buf b;
        rt::BufferId id = 0;
        void* p = nullptr;
        if (!allocBuf(pool, bytes.size(), id, p, err)) return false;
        std::memcpy(p, bytes.data(), bytes.size());
        (void)b;
        *out = id;
        if (ptrOut != nullptr) *ptrOut = p;
        return true;
    };
    auto mapDtype = [](const std::string& s, engine::WeightDtype* out) -> bool {
        if (s == "F32") *out = engine::WeightDtype::F32;
        else if (s == "BF16") *out = engine::WeightDtype::BF16;
        else if (s == "Q8_0") *out = engine::WeightDtype::Q8_0;
        else if (s == "Q4_K") *out = engine::WeightDtype::Q4_K;
        else if (s == "IQ4_NL") *out = engine::WeightDtype::IQ4_NL;
        else if (s == "Q4_1") *out = engine::WeightDtype::Q4_1;
        else return false;
        return true;
    };
    auto mapGdn = [](const std::string& s, engine::GdnWeightType* out) -> bool {
        if (s == "F32") *out = engine::GdnWeightType::F32;
        else if (s == "BF16") *out = engine::GdnWeightType::BF16;
        else if (s == "Q8_0") *out = engine::GdnWeightType::Q8_0;
        else return false;
        return true;
    };
    auto readHost = [&](const Qwen4expTensor* t, std::vector<float>* out) -> bool {
        const std::vector<std::uint8_t> bytes = genTensorBytes(*t);
        out->resize(bytes.size() / 4u);
        std::memcpy(out->data(), bytes.data(), out->size() * 4u);
        return true;
    };

    // 全局
    {
        const Qwen4expTensor* t = plan.find_global("token_embd.weight");
        void* ptr = nullptr;
        if (!uploadTensor(t, &w.token_embd, &ptr)) return false;
        w.token_embd_host = static_cast<const std::uint8_t*>(ptr);
        w.token_embd_dtype = engine::WeightDtype::Q8_0;
        w.token_embd_row_bytes = static_cast<std::uint32_t>(t->nbytes / hp.n_vocab);
    }
    if (!uploadTensor(plan.find_global("output.weight"), &w.output, nullptr)) return false;
    w.output_dtype = engine::WeightDtype::Q8_0;
    if (!uploadTensor(plan.find_global("output_hc_norm.weight"), &w.output_hc_norm, nullptr))
        return false;
    {
        const Qwen4expTensor* t = plan.find_global("output_hc_down.weight");
        if (!uploadTensor(t, &w.output_hc_down, nullptr)) return false;
        mapDtype(t->dtype, &w.output_hc_down_dtype);
        t = plan.find_global("output_hc_up.weight");
        if (!uploadTensor(t, &w.output_hc_up, nullptr)) return false;
        mapDtype(t->dtype, &w.output_hc_up_dtype);
    }
    {
        const Qwen4expTensor* t = plan.find_global("per_layer_token_embd.weight");
        const std::vector<std::uint8_t> bytes = genTensorBytes(*t);
        Buf b;
        rt::BufferId id = 0;
        void* p = nullptr;
        if (!allocBuf(pool, bytes.size(), id, p, err)) return false;
        std::memcpy(p, bytes.data(), bytes.size());
        (void)b;
        engine::ChunkedWeight::Chunk c;
        c.id = id;
        c.ptr = static_cast<const std::uint8_t*>(p);
        c.offset = 0;
        c.bytes = bytes.size();
        w.ple_table.chunks.push_back(c);
        w.ple_table.total_bytes = bytes.size();
        w.ple_table.chunk_cap = bytes.size();
        w.ple_table_dtype = engine::WeightDtype::IQ4_NL;
        w.ple_table_row_bytes = static_cast<std::uint32_t>(bytes.size() / t->dims[1]);
    }

    for (int il = 0; il < hp.block_count; ++il) {
        auto& lw = w.layers[static_cast<std::size_t>(il)];
        const auto& desc = plan.layer(il);
        const Qwen4expLayerKind kind = plan.layer_kind(il);
        auto up = [&](const char* slot, rt::BufferId* dst, void** ptr = nullptr) -> bool {
            return uploadTensor(desc.find(slot), dst, ptr);
        };
        auto upSplit = [&](const char* slot, engine::WeightDtype* dt, rt::BufferId* down,
                           rt::BufferId* inject) -> bool {
            const Qwen4expTensor* t = desc.find(slot);
            if (t == nullptr) {
                err = "缺 fused 张量";
                return false;
            }
            mapDtype(t->dtype, dt);
            const std::vector<std::uint8_t> bytes = genTensorBytes(*t);
            const std::uint64_t rows = static_cast<std::uint64_t>(hp.hc_lr) + hp.hc;
            const std::uint64_t rowBytes = bytes.size() / rows;
            auto put = [&](std::uint64_t off, std::uint64_t len, rt::BufferId* out) -> bool {
                void* p = nullptr;
                if (!allocBuf(pool, len, *out, p, err)) return false;
                std::memcpy(p, bytes.data() + off, len);
                return true;
            };
            if (!put(0, hp.hc_lr * rowBytes, down)) return false;
            if (!put(hp.hc_lr * rowBytes, hp.hc * rowBytes, inject)) return false;
            return true;
        };

        if (!up("hc_attn_norm", &lw.hc_attn_norm)) return false;
        if (!upSplit("hc_attn_down_inject", &lw.hc_attn_down_dtype, &lw.hc_attn_down,
                     &lw.hc_attn_inject))
            return false;
        lw.hc_attn_inject_dtype = lw.hc_attn_down_dtype;
        if (!up("hc_attn_up", &lw.hc_attn_up)) return false;
        mapDtype(desc.find("hc_attn_up")->dtype, &lw.hc_attn_up_dtype);
        if (!up("hc_ffn_norm", &lw.hc_ffn_norm)) return false;
        if (!upSplit("hc_ffn_down_inject", &lw.hc_ffn_down_dtype, &lw.hc_ffn_down,
                     &lw.hc_ffn_inject))
            return false;
        lw.hc_ffn_inject_dtype = lw.hc_ffn_down_dtype;
        if (!up("hc_ffn_up", &lw.hc_ffn_up)) return false;
        mapDtype(desc.find("hc_ffn_up")->dtype, &lw.hc_ffn_up_dtype);
        if (!up("ffn_gate_inp", &lw.ffn_gate_inp)) return false;
        if (!up("ffn_gate_inp_shexp", &lw.ffn_gate_inp_shexp)) return false;
        if (!up("ffn_gate_exps", &lw.ffn_gate_exps)) return false;
        if (!up("ffn_up_exps", &lw.ffn_up_exps)) return false;
        if (!up("ffn_down_exps", &lw.ffn_down_exps)) return false;
        if (!up("ffn_gate_shexp", &lw.ffn_gate_shexp)) return false;
        if (!up("ffn_up_shexp", &lw.ffn_up_shexp)) return false;
        if (!up("ffn_down_shexp", &lw.ffn_down_shexp)) return false;
        if (kind == Qwen4expLayerKind::Ssm || kind == Qwen4expLayerKind::Ple) {
            if (!up("attn_qkv_gate", &lw.attn_qkv_gate)) return false;
            mapGdn(desc.find("attn_qkv_gate")->dtype, &lw.qkv_dtype);
            if (!up("ssm_conv1d", &lw.ssm_conv1d)) return false;
            readHost(desc.find("ssm_dt_bias"), &lw.ssm_dt);
            readHost(desc.find("ssm_a"), &lw.ssm_a);
            if (!up("ssm_beta_alpha", &lw.ssm_beta_alpha)) return false;
            mapGdn(desc.find("ssm_beta_alpha")->dtype, &lw.beta_alpha_dtype);
            readHost(desc.find("ssm_norm"), &lw.ssm_norm_host);
            if (!up("ssm_out", &lw.ssm_out)) return false;
            mapDtype(desc.find("ssm_out")->dtype, &lw.ssm_out_dtype);
            if (kind == Qwen4expLayerKind::Ple) {
                if (!up("ple_key", &lw.ple_key)) return false;
                mapDtype(desc.find("ple_key")->dtype, &lw.ple_key_dtype);
                if (!up("ple_value", &lw.ple_value)) return false;
                mapDtype(desc.find("ple_value")->dtype, &lw.ple_value_dtype);
                if (!up("ple_norm_key", &lw.ple_norm_key)) return false;
                if (!up("ple_norm_query", &lw.ple_norm_query)) return false;
                if (!up("ple_norm_conv", &lw.ple_norm_conv)) return false;
                if (!up("ple_conv1d", &lw.ple_conv1d)) return false;
                lw.ple_conv_bf16 = desc.find("ple_conv1d")->dtype == "BF16";
            }
        } else {
            if (!up("attn_q", &lw.attn_q)) return false;
            mapDtype(desc.find("attn_q")->dtype, &lw.attn_q_dtype);
            if (!up("attn_k", &lw.attn_k)) return false;
            mapDtype(desc.find("attn_k")->dtype, &lw.attn_k_dtype);
            if (!up("attn_v", &lw.attn_v)) return false;
            mapDtype(desc.find("attn_v")->dtype, &lw.attn_v_dtype);
            if (!up("attn_output", &lw.attn_output)) return false;
            mapDtype(desc.find("attn_output")->dtype, &lw.attn_output_dtype);
            if (!up("attn_q_norm", &lw.attn_q_norm)) return false;
            if (!up("attn_k_norm", &lw.attn_k_norm)) return false;
            if (!up("indexer_q_proj", &lw.indexer_q_proj)) return false;
            mapDtype(desc.find("indexer_q_proj")->dtype, &lw.indexer_q_dtype);
            if (!up("indexer_k_proj", &lw.indexer_k_proj)) return false;
            mapDtype(desc.find("indexer_k_proj")->dtype, &lw.indexer_k_dtype);
            if (!up("indexer_q_norm", &lw.indexer_q_norm)) return false;
            if (!up("indexer_k_norm", &lw.indexer_k_norm)) return false;
        }
    }
    return true;
}


// ---------------------------------------------------------------------------
// 调度器测试辅助
// ---------------------------------------------------------------------------

std::string resolveSpecPath() {
    if (const char* env = std::getenv("J04_SPEC")) return env;
    if (const char* env = std::getenv("G09_SPEC")) return env;
    return std::string(J04_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
}

std::string resolveModelDir() {
    if (const char* env = std::getenv("J04_MODEL_DIR")) return env;
    return J04_MODEL_DIR_DEFAULT;
}

struct Synth {
    SynthCfg cfg;
    Qwen4expPlan plan;
    engine::Qwen4expWeights weights;
    std::uint32_t max_ctx = 64;
};

bool setupSynth(Fx& fx, const SynthCfg& cfg, Synth& out, std::string& err,
                std::uint32_t max_ctx = 64) {
    out.cfg = cfg;
    out.max_ctx = max_ctx;
    const Qwen4expPlanStatus ps = Qwen4expPlan::parse(makeSynthSpec(cfg), out.plan);
    if (!ps.ok()) {
        err = "plan parse 失败 [" + std::string(engine::to_string(ps.code)) + "] " + ps.object +
              ": " + ps.message;
        return false;
    }
    if (!buildSynthWeights(fx.pool, out.plan, out.weights, err)) return false;
    return true;
}

bool openSess(Fx& fx, const Qwen4expPlan& plan, std::uint32_t max_ctx, Qwen4expSession& s,
              std::string& why) {
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, max_ctx, s);
    if (!st.ok()) {
        why = "open 失败: " + st.message;
        return false;
    }
    return true;
}

// 生成结果逐位比较（tokens + step_logits memcmp + 结束原因 + prompt 字段）。
bool resultsEqual(const engine::Qwen4expGenerateResult& a,
                  const engine::Qwen4expGenerateResult& b, std::string& why) {
    if (a.prompt_tokens != b.prompt_tokens) {
        why = "prompt_tokens 不同";
        return false;
    }
    if (a.prompt_ids != b.prompt_ids) {
        why = "prompt_ids 不同";
        return false;
    }
    if (a.finish_reason != b.finish_reason) {
        why = "finish_reason 不同: " + a.finish_reason + " vs " + b.finish_reason;
        return false;
    }
    if (a.cancelled != b.cancelled) {
        why = "cancelled 标志不同";
        return false;
    }
    if (a.tokens != b.tokens) {
        why = "token 序列不同";
        return false;
    }
    if (a.step_logits.size() != b.step_logits.size()) {
        why = "step_logits 行数不同";
        return false;
    }
    for (std::size_t k = 0; k < a.step_logits.size(); ++k) {
        const auto& ra = a.step_logits[k];
        const auto& rb = b.step_logits[k];
        if (ra.size() != rb.size()) {
            why = "step_logits 维数不同";
            return false;
        }
        if (!ra.empty() && std::memcmp(ra.data(), rb.data(), ra.size() * sizeof(float)) != 0) {
            why = "step_logits 第 " + std::to_string(k) + " 行不逐位";
            return false;
        }
    }
    return true;
}

// 取消后的会话终态一致性（与直通 generate 的取消口径同序，找茬 B1 修复后）：
// 取消只在「块跑完、消费 logits 之前」生效，块内 append 的已输出 token 保留、
// 不回退；因此任何取消落点都满足：
//   position == prompt + 已输出数；tokens_seen == prompt + 已输出 token 序列。
// （直通路径同一检查点取消：position = prompt + 已输出数、tokens_seen = prompt + 已输出。）
bool cancelStateConsistent(const Qwen4expSession& s, std::uint32_t promptTokens,
                           const std::vector<std::int32_t>& emitted, std::string& why) {
    const std::uint32_t k = static_cast<std::uint32_t>(emitted.size());
    if (s.position != promptTokens + k) {
        why = "position=" + std::to_string(s.position) + " 应 = prompt(" +
              std::to_string(promptTokens) + ") + 已输出(" + std::to_string(k) + ")";
        return false;
    }
    if (s.tokens_seen.size() != s.position) {
        why = "tokens_seen 大小与 position 不对齐";
        return false;
    }
    for (std::uint32_t i = 0; i < k; ++i) {
        if (s.tokens_seen[promptTokens + i] != emitted[i]) {
            why = "tokens_seen 里追加的已输出 token 与结果不符（下标 " + std::to_string(i) + "）";
            return false;
        }
    }
    return true;
}

// 直通路径（QWEN4EXP_SCHEDULER 关）单会话 generate 参照。
bool directRun(Fx& fx, Synth& sm, const std::vector<std::int32_t>& prompt, std::int32_t eos,
               std::uint32_t max_tokens, bool collect, engine::Qwen4expGenerateResult& out,
               std::uint32_t* posOut, std::vector<std::int32_t>* seenOut,
               const std::function<bool()>& should_cancel, std::string& why) {
    EnvGuard g("QWEN4EXP_SCHEDULER", nullptr);
    Qwen4expSession s;
    if (!openSess(fx, sm.plan, sm.max_ctx, s, why)) return false;
    engine::HybridStatus st =
        engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s,
                                  prompt.data(), static_cast<std::uint32_t>(prompt.size()), eos,
                                  max_tokens, collect, out, should_cancel);
    if (!st.ok()) {
        why = "直通 generate 失败: " + st.message;
        engine::release_qwen4exp_session(fx.pool, &s);
        return false;
    }
    if (posOut != nullptr) *posOut = s.position;
    if (seenOut != nullptr) *seenOut = s.tokens_seen;
    engine::release_qwen4exp_session(fx.pool, &s);
    return true;
}

// ---------------------------------------------------------------------------
// A. env 契约（离线）
// ---------------------------------------------------------------------------

void testEnvContract() {
    const std::string name = "sched_env_contract";
    bool ok = true;
    std::string why;
    struct Case {
        const char* value;
        bool valid;
        bool expect;
    };
    const Case cases[] = {
        {nullptr, true, false}, {"", true, false},    {"0", true, false},
        {"false", true, false}, {"off", true, false}, {"1", true, true},
        {"true", true, true},   {"on", true, true},   {"2", false, false},
        {"yes", false, false},  {"TRUE", false, false}, {" 1", false, false},
    };
    for (const Case& c : cases) {
        EnvGuard g("QWEN4EXP_SCHEDULER", c.value);
        bool on = !c.expect;  // 反向初始化，确认被写
        engine::HybridStatus st = engine::qwen4exp_scheduler_enabled(&on);
        const std::string label = std::string("env=") + (c.value != nullptr ? c.value : "<unset>");
        if (c.valid) {
            if (!st.ok() || on != c.expect) {
                ok = false;
                why = label + " 解析不符（st=" + std::string(engine::to_string(st.code)) +
                      " on=" + (on ? "1" : "0") + "）";
                break;
            }
        } else if (st.ok() || st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = label + " 应 InvalidArgument";
            break;
        }
    }
    engine::HybridStatus stNull = engine::qwen4exp_scheduler_enabled(nullptr);
    if (ok && (stNull.ok() || stNull.code != engine::HybridCode::InvalidArgument)) {
        ok = false;
        why = "out==nullptr 应 InvalidArgument";
    }
    report(name, ok, why,
           ok ? "未设/空/0/false/off = 关；1/true/on = 开；其他值 InvalidArgument；默认关"
              : "");
}

// ---------------------------------------------------------------------------
// A2. J04c 预填分块 env 契约（离线）
// ---------------------------------------------------------------------------

void testPrefillChunkEnv() {
    const std::string name = "sched_prefill_chunk_env";
    bool ok = true;
    std::string why;
    struct Case {
        const char* value;
        bool valid;
        std::uint32_t expect;
    };
    const Case cases[] = {
        {nullptr, true, 0},    {"", true, 0},        {"0", true, 0},        {"4", true, 4},
        {"8", true, 8},        {"16", true, 16},     {"32", true, 32},      {"64", true, 64},
        {"128", true, 128},    {"12", true, 12},     {"0008", true, 8},     {"1", false, 0},
        {"3", false, 0},       {"5", false, 0},      {"6", false, 0},       {"7", false, 0},
        {"10", false, 0},      {"-4", false, 0},     {"+4", false, 0},      {" 8", false, 0},
        {"8 ", false, 0},      {"abc", false, 0},    {"8x", false, 0},      {"4.0", false, 0},
        {"4294967296", false, 0}, {"99999999999999999999", false, 0},
    };
    for (const Case& c : cases) {
        EnvGuard g("QWEN4EXP_PREFILL_CHUNK", c.value);
        std::uint32_t chunk = 999;
        engine::HybridStatus st = engine::qwen4exp_prefill_chunk_size(&chunk);
        const std::string label =
            std::string("env=") + (c.value != nullptr ? c.value : "<unset>");
        if (c.valid) {
            if (!st.ok() || chunk != c.expect) {
                ok = false;
                why = label + " 解析不符（st=" + std::string(engine::to_string(st.code)) +
                      " chunk=" + std::to_string(chunk) + " 应 " + std::to_string(c.expect) + "）";
                break;
            }
        } else if (st.ok() || st.code != engine::HybridCode::InvalidArgument ||
                   st.object != "QWEN4EXP_PREFILL_CHUNK") {
            ok = false;
            why = label + " 应 InvalidArgument（object=QWEN4EXP_PREFILL_CHUNK）";
            break;
        }
    }
    engine::HybridStatus stNull = engine::qwen4exp_prefill_chunk_size(nullptr);
    if (ok && (stNull.ok() || stNull.code != engine::HybridCode::InvalidArgument)) {
        ok = false;
        why = "out==nullptr 应 InvalidArgument";
    }
    report(name, ok, why,
           ok ? "未设/空/0 = 0（整段一块，J04a 现状）；4 的倍数（4/8/12/16/32/64/128）合法；"
                "1/3/5/6/7/10/负数/+号/空白/非数字/小数/溢出 → InvalidArgument"
              : "");
}

// ---------------------------------------------------------------------------
// B1. 块步骤 API（合成小模型）：执行器契约 / 会话级 Scratch / 三种块逐位
// ---------------------------------------------------------------------------

void testBlockStepApi(Fx& fx) {
    const std::string name = "sched_block_step_api";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    const auto& hp = sm.plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    const std::uint64_t hc_dim = static_cast<std::uint64_t>(hp.hc) * hp.n_embd;
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    // 池按设备页对齐计 liveBytes（usableAlignment）：缓冲实际占用 = 向上对齐后的字节数。
    const std::uint64_t align =
        fx.device.usableAlignment() > 0 ? fx.device.usableAlignment() : 1;
    auto aligned = [align](std::uint64_t bytes) { return ((bytes + align - 1) / align) * align; };

    engine::Qwen4expBlockExecutor* ex = nullptr;
    engine::HybridStatus st = engine::qwen4exp_block_executor_create(fx.pool, sm.plan, 0, &ex);
    if (ok && (st.ok() || ex != nullptr)) {
        ok = false;
        why = "block_tokens=0 应拒收";
    }
    if (ok) {
        st = engine::qwen4exp_block_executor_create(fx.pool, sm.plan, 4, &ex);
        if (!st.ok() || ex == nullptr) {
            ok = false;
            why = "create(4) 失败: " + st.message;
        }
    }
    engine::Qwen4expBlockExecutorStats es;
    if (ok) {
        st = engine::qwen4exp_block_executor_stats(*ex, &es);
        if (!st.ok()) {
            ok = false;
            why = "stats 失败: " + st.message;
        } else if (es.block_tokens != 4 || es.pool_allocs != 3 || es.blocks_run != 0 ||
                   es.last_tokens != 0) {
            ok = false;
            why = "create 后 stats 不符（block_tokens/pool_allocs/blocks_run/last_tokens）";
        } else if (es.res_bytes != 4ull * hc_dim * sizeof(float) ||
                   es.logits_bytes != 4ull * vocab * sizeof(float)) {
            ok = false;
            why = "缓冲字节数不符（res=" + std::to_string(es.res_bytes) +
                  " logits=" + std::to_string(es.logits_bytes) + "）";
        } else if (fx.pool.stats().liveBytes !=
                   baseLive + 2 * aligned(es.res_bytes) + aligned(es.logits_bytes)) {
            ok = false;
            why = "create 后池 liveBytes 应只多 resA+resB+logits（对齐后）";
        }
    }

    Qwen4expSession ref, got;
    TBufs tb(fx.pool);
    Buf refLogits;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, ref, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, got, why)) ok = false;
    if (ok && !tb.allocFloats(static_cast<std::uint64_t>(vocab) * 8, refLogits, err)) {
        ok = false;
        why = "ref logits 分配失败: " + err;
    }

    auto checkLogits = [&](std::uint32_t n, const char* tag) -> bool {
        const float* host = engine::qwen4exp_block_executor_logits_host(*ex);
        if (host == nullptr) {
            why = std::string(tag) + ": 执行器 logits 主机指针为空";
            return false;
        }
        if (std::memcmp(host, refLogits.ptr,
                        static_cast<std::size_t>(n) * vocab * sizeof(float)) != 0) {
            why = std::string(tag) + ": 块 logits 与 append_qwen4exp_session 不逐位";
            return false;
        }
        return true;
    };
    auto checkSession = [&](const char* tag) -> bool {
        if (got.position != ref.position) {
            why = std::string(tag) + ": position 不同（got=" + std::to_string(got.position) +
                  " ref=" + std::to_string(ref.position) + "）";
            return false;
        }
        if (got.tokens_seen != ref.tokens_seen) {
            why = std::string(tag) + ": tokens_seen 不同";
            return false;
        }
        return true;
    };
    auto runPair = [&](engine::Qwen4expBlockKind kind, const std::int32_t* toks, std::uint32_t n,
                       const char* tag) -> bool {
        const std::uint64_t liveBefore = fx.pool.stats().liveBytes;
        engine::HybridStatus a = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, ref, toks, n, refLogits.id);
        if (!a.ok()) {
            why = std::string(tag) + ": append 参照失败: " + a.message;
            return false;
        }
        engine::HybridStatus b = engine::qwen4exp_run_block(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, *ex, got, kind, toks, n);
        if (!b.ok()) {
            why = std::string(tag) + ": run_block 失败: " + b.message;
            return false;
        }
        if (fx.pool.stats().liveBytes != liveBefore) {
            why = std::string(tag) +
                  ": 块执行前后池 liveBytes 变化（会话级 Scratch 应跨块保持、块间不释放）";
            return false;
        }
        if (!checkLogits(n, tag)) return false;
        if (!checkSession(tag)) return false;
        return true;
    };

    const std::int32_t p1[3] = {1, 2, 3};
    const std::int32_t d1 = 5;
    const std::int32_t s3[3] = {7, 8, 9};
    if (ok) ok = runPair(engine::Qwen4expBlockKind::PrefillChunk, p1, 3, "prefill_chunk(T=3)");
    if (ok) {
        st = engine::qwen4exp_block_executor_stats(*ex, &es);
        if (!st.ok() || es.blocks_run != 1 || es.last_tokens != 3 || es.pool_allocs != 3) {
            ok = false;
            why = "prefill 后 stats 不符（blocks_run=1/last_tokens=3/pool_allocs=3）";
        }
    }
    if (ok) ok = runPair(engine::Qwen4expBlockKind::DecodeStep, &d1, 1, "decode_step(T=1)");
    if (ok) ok = runPair(engine::Qwen4expBlockKind::SpecVerify, s3, 3, "spec_verify(T=3)");
    if (ok) {
        // 非法块参数：拒收且会话状态/块计数不变。
        const std::uint32_t posBefore = got.position;
        const std::size_t seenBefore = got.tokens_seen.size();
        const std::int32_t two[2] = {1, 2};
        engine::HybridStatus e1 = engine::qwen4exp_run_block(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, *ex, got,
            engine::Qwen4expBlockKind::DecodeStep, two, 2);
        engine::HybridStatus e2 = engine::qwen4exp_run_block(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, *ex, got,
            engine::Qwen4expBlockKind::PrefillChunk, two, 0);
        engine::HybridStatus e3 = engine::qwen4exp_run_block(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, *ex, got,
            static_cast<engine::Qwen4expBlockKind>(7), two, 2);
        engine::HybridStatus e4 = engine::qwen4exp_run_block(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, *ex, got,
            engine::Qwen4expBlockKind::PrefillChunk, nullptr, 1);
        engine::Qwen4expBlockExecutorStats es2;
        engine::qwen4exp_block_executor_stats(*ex, &es2);
        if (e1.code != engine::HybridCode::InvalidArgument ||
            e2.code != engine::HybridCode::InvalidArgument ||
            e3.code != engine::HybridCode::InvalidArgument ||
            e4.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "非法块参数应 InvalidArgument（DecodeStep T!=1 / tokens=0 / kind 非法 / token_ids 空）";
        } else if (got.position != posBefore || got.tokens_seen.size() != seenBefore) {
            ok = false;
            why = "拒收后会话状态不应变化";
        } else if (es2.blocks_run != 3) {
            ok = false;
            why = "拒收的块不应计入 blocks_run";
        }
    }
    if (ok) {
        // 自动扩容：T=6 > 容量 4 → 归还旧缓冲、按 6 重新分配；数值仍与 append 逐位。
        const std::int32_t grow[6] = {2, 4, 6, 8, 10, 12};
        const std::uint64_t liveBefore = fx.pool.stats().liveBytes;
        engine::HybridStatus a = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, ref, grow, 6, refLogits.id);
        engine::HybridStatus b = engine::qwen4exp_run_block(
            fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, *ex, got,
            engine::Qwen4expBlockKind::PrefillChunk, grow, 6);
        engine::Qwen4expBlockExecutorStats es3;
        engine::qwen4exp_block_executor_stats(*ex, &es3);
        if (!a.ok() || !b.ok()) {
            ok = false;
            why = "扩容块失败: " + (a.ok() ? b.message : a.message);
        } else if (es3.block_tokens != 6 || es3.pool_allocs != 6 || es3.blocks_run != 4 ||
                   es3.last_tokens != 6) {
            ok = false;
            why = "扩容后 stats 不符（block_tokens=6/pool_allocs=6/blocks_run=4/last_tokens=6）";
        } else if (fx.pool.stats().liveBytes !=
                   liveBefore - (2 * aligned(es.res_bytes) + aligned(es.logits_bytes)) +
                       (2 * aligned(es3.res_bytes) + aligned(es3.logits_bytes))) {
            ok = false;
            why = "扩容后池 liveBytes 不符（旧缓冲应归还）";
        } else if (!checkLogits(6, "grow(T=6)") || !checkSession("grow(T=6)")) {
            ok = false;
        } else {
            info = "create(4): 3 allocs / " + std::to_string(es.res_bytes) + "+" +
                   std::to_string(es.logits_bytes) + " B；块执行 0 分配（liveBytes 前后相等）；" +
                   "扩容到 6: pool_allocs=6；三种块 logits 与 append 逐位一致";
        }
    }
    if (ex != nullptr) engine::qwen4exp_block_executor_release(fx.pool, &ex);
    if (ok && ex != nullptr) {
        ok = false;
        why = "release 后句柄应置空";
    }
    engine::qwen4exp_block_executor_release(fx.pool, nullptr);  // no-op
    engine::release_qwen4exp_session(fx.pool, &ref);
    engine::release_qwen4exp_session(fx.pool, &got);
    tb.releaseAll();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B2. 两会话交替块执行：与独占串行跑逐位一致（并发不改数值）
// ---------------------------------------------------------------------------

void testTwoSessionsAlternating(Fx& fx) {
    const std::string name = "sched_synth_two_sessions_alternating";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> pA = {1, 2, 3};
    const std::vector<std::int32_t> pB = {5, 6};
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 4;

    // 串行参照：各自独占跑（直通 generate，开关关）。
    engine::Qwen4expGenerateResult refA, refB;
    std::uint32_t posRefA = 0, posRefB = 0;
    std::vector<std::int32_t> seenRefA, seenRefB;
    if (ok && !directRun(fx, sm, pA, eos, maxTok, true, refA, &posRefA, &seenRefA, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pB, eos, maxTok, true, refB, &posRefB, &seenRefB, {}, why)) ok = false;
    if (ok && (refA.tokens.size() != maxTok || refB.tokens.size() != maxTok)) {
        ok = false;
        why = "串行参照 token 数不符";
    }

    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    Qwen4expSession sA, sB;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
    engine::Qwen4expSchedJobId idA = 0, idB = 0;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), static_cast<std::uint32_t>(pA.size()),
                                               eos, maxTok, true, &idA);
        if (!st.ok()) {
            ok = false;
            why = "submit A 失败: " + st.message;
        }
    }
    if (ok) {
        engine::HybridStatus st = sched.submit(sB, pB.data(), static_cast<std::uint32_t>(pB.size()),
                                               eos, maxTok, true, &idB);
        if (!st.ok()) {
            ok = false;
            why = "submit B 失败: " + st.message;
        }
    }
    if (ok) {
        int steps = 0;
        while (sched.step()) ++steps;
        if (steps != 8) {
            ok = false;
            why = "step 次数应为 8（每会话 1 预填 + 3 decode），实际 " + std::to_string(steps);
        }
    }
    if (ok) {
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        if (rA == nullptr || rB == nullptr || !sched.job_state(idA, &stA) ||
            !sched.job_state(idB, &stB)) {
            ok = false;
            why = "job 查询失败";
        } else if (stA != engine::Qwen4expSchedState::Done || stB != engine::Qwen4expSchedState::Done) {
            ok = false;
            why = "两会话应 Done";
        } else if (!resultsEqual(*rA, refA, why)) {
            ok = false;
            why = "会话 A 与独占串行不逐位: " + why;
        } else if (!resultsEqual(*rB, refB, why)) {
            ok = false;
            why = "会话 B 与独占串行不逐位: " + why;
        } else if (sA.position != posRefA || sA.tokens_seen != seenRefA) {
            ok = false;
            why = "会话 A 终态 position/tokens_seen 与串行不同";
        } else if (sB.position != posRefB || sB.tokens_seen != seenRefB) {
            ok = false;
            why = "会话 B 终态 position/tokens_seen 与串行不同";
        } else {
            // 块次序严格交替：A P(3) / B P(2) / A D / B D / ...（每会话 4 块）。
            const auto& log = sched.block_log();
            struct Want {
                engine::Qwen4expSchedJobId job;
                engine::Qwen4expBlockKind kind;
                std::uint32_t tokens;
            };
            const Want want[8] = {
                {idA, engine::Qwen4expBlockKind::PrefillChunk, 3},
                {idB, engine::Qwen4expBlockKind::PrefillChunk, 2},
                {idA, engine::Qwen4expBlockKind::DecodeStep, 1},
                {idB, engine::Qwen4expBlockKind::DecodeStep, 1},
                {idA, engine::Qwen4expBlockKind::DecodeStep, 1},
                {idB, engine::Qwen4expBlockKind::DecodeStep, 1},
                {idA, engine::Qwen4expBlockKind::DecodeStep, 1},
                {idB, engine::Qwen4expBlockKind::DecodeStep, 1},
            };
            if (log.size() != 8) {
                ok = false;
                why = "块日志条数应为 8，实际 " + std::to_string(log.size());
            } else {
                for (int i = 0; i < 8 && ok; ++i) {
                    if (log[static_cast<std::size_t>(i)].job != want[i].job ||
                        log[static_cast<std::size_t>(i)].kind != want[i].kind ||
                        log[static_cast<std::size_t>(i)].tokens != want[i].tokens) {
                        ok = false;
                        why = "块次序第 " + std::to_string(i) + " 条不符（应严格交替 A/B）";
                    }
                }
            }
        }
    }
    if (ok) {
        std::uint64_t bA = 0, bB = 0;
        sched.job_blocks_run(idA, &bA);
        sched.job_blocks_run(idB, &bB);
        if (bA != 4 || bB != 4 || sched.ready_count() != 0) {
            ok = false;
            why = "blocks_run/ready_count 不符";
        } else {
            info = "A/B 各 4 块严格交替（P(3)/P(2)/D×6）；tokens + step_logits(" +
                   std::to_string(maxTok) + "×" + std::to_string(sm.plan.hparams().n_vocab) +
                   ") 与串行逐位 memcmp==0；终态 position/tokens_seen 一致";
        }
    }
    sched.prune(idA);
    sched.prune(idB);
    engine::release_qwen4exp_session(fx.pool, &sA);
    engine::release_qwen4exp_session(fx.pool, &sB);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B3. 取消语义：取消 A 后 B 不受扰；A 状态标记失效/可清理；块跑完即停
// ---------------------------------------------------------------------------

void testCancelIsolation(Fx& fx) {
    const std::string name = "sched_synth_cancel_isolation";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> pA = {1, 2};
    const std::vector<std::int32_t> pB = {7, 8, 9};
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 5;

    // 串行参照（各自独占）。
    engine::Qwen4expGenerateResult refA, refB;
    std::uint32_t posRefA = 0, posRefB = 0;
    std::vector<std::int32_t> seenRefA, seenRefB;
    if (ok && !directRun(fx, sm, pA, eos, maxTok, true, refA, &posRefA, &seenRefA, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pB, eos, maxTok, true, refB, &posRefB, &seenRefB, {}, why)) ok = false;

    // 直通取消参照（找茬 B1 口径）：同一请求，should_cancel 在第 3 次调用命中
    // （= 调度器 A 在第 2 块后置取消、第 3 块跑完后停所对应的同一检查点）。
    engine::Qwen4expGenerateResult refAcancel;
    std::uint32_t posRefAcancel = 0;
    std::vector<std::int32_t> seenRefAcancel;
    if (ok) {
        int calls = 0;
        if (!directRun(fx, sm, pA, eos, maxTok, true, refAcancel, &posRefAcancel,
                       &seenRefAcancel, [&calls]() { return ++calls >= 3; }, why)) {
            ok = false;
        } else if (!refAcancel.cancelled || refAcancel.tokens.size() != 2) {
            ok = false;
            why = "直通取消参照应 cancelled 且已输出 2 token";
        }
    }

    // 对照：A/B 都不取消时 B 的块序列（用于「取消 A 不扰动 B 的块序列」比较）。
    std::vector<std::pair<int, std::uint32_t>> bSeqControl;
    if (ok) {
        Qwen4expSession cA, cB;
        if (openSess(fx, sm.plan, sm.max_ctx, cA, why) &&
            openSess(fx, sm.plan, sm.max_ctx, cB, why)) {
            engine::Qwen4expScheduler ctrl(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
            engine::Qwen4expSchedJobId cidA = 0, cidB = 0;
            engine::HybridStatus s1 = ctrl.submit(cA, pA.data(), static_cast<std::uint32_t>(pA.size()),
                                                  eos, maxTok, true, &cidA);
            engine::HybridStatus s2 = ctrl.submit(cB, pB.data(), static_cast<std::uint32_t>(pB.size()),
                                                  eos, maxTok, true, &cidB);
            if (!s1.ok() || !s2.ok()) {
                ok = false;
                why = "对照 submit 失败";
            } else {
                ctrl.run();
                for (const auto& e : ctrl.block_log()) {
                    if (e.job == cidB) {
                        bSeqControl.emplace_back(static_cast<int>(e.kind), e.tokens);
                    }
                }
                ctrl.prune(cidA);
                ctrl.prune(cidB);
            }
        } else {
            ok = false;
        }
        engine::release_qwen4exp_session(fx.pool, &cA);
        engine::release_qwen4exp_session(fx.pool, &cB);
    }
    if (ok && bSeqControl.size() != 5) {
        ok = false;
        why = "对照 B 块数应为 5（1 预填 + 4 decode）";
    }

    // (a) 取消在队列等待时置位：A 跑完 2 块（预填 + 1 decode）后 request_cancel。
    //     B1 修复后口径：取消只在「块跑完、消费 logits 之前」查（与直通循环顶同序），
    //     A 的下一块（decode：把已输出 token 追加进状态）照常跑完，随后在消费该块
    //     logits 前停 → 可见输出不增（仍 2 token），终态与直通在同一检查点取消一致。
    Qwen4expSession sA, sB;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    engine::Qwen4expSchedJobId idA = 0, idB = 0;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), static_cast<std::uint32_t>(pA.size()),
                                               eos, maxTok, true, &idA);
        if (!st.ok()) { ok = false; why = "submit A 失败: " + st.message; }
    }
    if (ok) {
        engine::HybridStatus st = sched.submit(sB, pB.data(), static_cast<std::uint32_t>(pB.size()),
                                               eos, maxTok, true, &idB);
        if (!st.ok()) { ok = false; why = "submit B 失败: " + st.message; }
    }
    if (ok && sched.prune(idA)) {
        ok = false;
        why = "活动 job 不应被 prune";
    }
    if (ok) {
        // step1 = A 预填、step2 = B 预填、step3 = A decode（A 出队 2 次后回队尾）。
        for (int i = 0; i < 3; ++i) {
            if (!sched.step()) {
                ok = false;
                why = "前 3 步不应为空（第 " + std::to_string(i) + " 步）";
                break;
            }
        }
    }
    if (ok) {
        const bool c1 = sched.request_cancel(idA);
        const bool c2 = sched.request_cancel(idA);  // 幂等
        const bool flag = sched.cancel_requested(idA);
        const bool otherFlag = sched.cancel_requested(idB);
        if (!c1 || !c2 || !flag || otherFlag) {
            ok = false;
            why = "request_cancel 置位/幂等/隔离不符";
        }
    }
    engine::HybridStatus runSt;
    if (ok) runSt = sched.run();
    if (ok && !runSt.ok()) {
        ok = false;
        why = "run 返回错误: " + runSt.message;
    }
    if (ok) {
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        std::uint64_t bA = 0, bB = 0;
        if (rA == nullptr || rB == nullptr || !sched.job_state(idA, &stA) ||
            !sched.job_state(idB, &stB) || !sched.job_blocks_run(idA, &bA) ||
            !sched.job_blocks_run(idB, &bB)) {
            ok = false;
            why = "job 查询失败";
        } else if (stA != engine::Qwen4expSchedState::Cancelled ||
                   stB != engine::Qwen4expSchedState::Done) {
            ok = false;
            why = "状态应为 A=Cancelled、B=Done";
        } else if (bA != 3 || bB != 5) {
            ok = false;
            why = "块数应为 A=3（预填 + 2 decode；第 3 块跑完后在消费 logits 前停）、B=5（实际 A=" +
                  std::to_string(bA) + " B=" + std::to_string(bB) + "）";
        } else if (!rA->cancelled || rA->finish_reason != "cancelled") {
            ok = false;
            why = "A 结果应标记 cancelled/finish_reason=cancelled";
        } else if (rA->tokens.size() != 2) {
            ok = false;
            why = "A 已输出 token 应保留 2 个（实际 " + std::to_string(rA->tokens.size()) + "）";
        } else if (rA->tokens[0] != refA.tokens[0] || rA->tokens[1] != refA.tokens[1]) {
            ok = false;
            why = "A 已输出 token 应为串行结果前缀";
        } else if (rA->step_logits.size() != 2 ||
                   std::memcmp(rA->step_logits[0].data(), refA.step_logits[0].data(),
                               refA.step_logits[0].size() * sizeof(float)) != 0 ||
                   std::memcmp(rA->step_logits[1].data(), refA.step_logits[1].data(),
                               refA.step_logits[1].size() * sizeof(float)) != 0) {
            ok = false;
            why = "A 已输出 step_logits 应为串行结果前缀且逐位一致";
        } else if (!cancelStateConsistent(sA, static_cast<std::uint32_t>(pA.size()), rA->tokens,
                                          why)) {
            ok = false;
            why = "A 会话状态不一致: " + why;
        } else if (!resultsEqual(*rA, refAcancel, why)) {
            ok = false;
            why = "request_cancel 的 A 结果与直通同一检查点取消不一致: " + why;
        } else if (sA.position != posRefAcancel || sA.tokens_seen != seenRefAcancel) {
            ok = false;
            why = "request_cancel 的 A 终态与直通同一检查点取消不一致（position=" +
                  std::to_string(sA.position) + "/" + std::to_string(posRefAcancel) +
                  " tokens_seen=" + std::to_string(sA.tokens_seen.size()) + "/" +
                  std::to_string(seenRefAcancel.size()) + "）";
        } else if (!resultsEqual(*rB, refB, why)) {
            ok = false;
            why = "取消 A 后 B 与独占串行不逐位: " + why;
        } else if (sB.position != posRefB || sB.tokens_seen != seenRefB) {
            ok = false;
            why = "取消 A 后 B 终态 position/tokens_seen 与串行不同";
        } else {
            // 块日志：A 3 条（预填、decode、取消后收尾的 decode：第 3 条之后停、不再有
            // 新块）；B 5 条；B 的块序列与无取消对照完全一致。
            const auto& log = sched.block_log();
            int nA = 0;
            std::vector<std::pair<int, std::uint32_t>> bSeq;
            std::size_t lastA = 0;
            for (std::size_t i = 0; i < log.size(); ++i) {
                if (log[i].job == idA) {
                    ++nA;
                    lastA = i;
                } else if (log[i].job == idB) {
                    bSeq.emplace_back(static_cast<int>(log[i].kind), log[i].tokens);
                }
            }
            if (log.size() != 8 || nA != 3 || lastA != 4) {
                ok = false;
                why = "块日志应为 8 条、A 3 条且第 3 条（收尾 decode）在取消置位后（实际 " +
                      std::to_string(log.size()) + " 条 / A " + std::to_string(nA) + " 条 / lastA=" +
                      std::to_string(lastA) + "）";
            } else if (bSeq != bSeqControl) {
                ok = false;
                why = "取消 A 扰动了 B 的块序列（与无取消对照不同）";
            }
        }
    }
    if (ok) {
        // A 的 job 记录可清理：prune 归还会话级 Scratch（池 liveBytes 下降）、id 失效。
        const std::uint64_t liveBefore = fx.pool.stats().liveBytes;
        const bool pruned = sched.prune(idA);
        const std::uint64_t liveAfter = fx.pool.stats().liveBytes;
        engine::Qwen4expSchedState dummy = engine::Qwen4expSchedState::Done;
        if (!pruned) {
            ok = false;
            why = "prune(A) 应成功";
        } else if (liveAfter >= liveBefore) {
            ok = false;
            why = "prune(A) 应归还 A 的会话级 Scratch（liveBytes 未下降）";
        } else if (sched.job_state(idA, &dummy) || sched.job_result(idA) != nullptr ||
                   sched.job_status(idA) != nullptr || sched.request_cancel(idA) ||
                   sched.cancel_requested(idA) || sched.prune(idA)) {
            ok = false;
            why = "prune 后 A 的 job 记录应失效（查询 false/nullptr、取消/再 prune false）";
        } else if (sched.request_cancel(idB)) {
            ok = false;
            why = "已结束的 B 不应接受取消";
        }
    }
    if (ok) {
        // A 的会话可清理/重用：clear 后重新提交同一会话 → 与串行参照逐位一致。
        engine::HybridStatus cst = engine::clear_qwen4exp_session(fx.pool, sA);
        engine::Qwen4expSchedJobId idA2 = 0;
        engine::HybridStatus sst;
        if (!cst.ok() || sA.position != 0) {
            ok = false;
            why = "取消后 clear(A) 失败或 position 未归零";
        } else {
            sst = sched.submit(sA, pA.data(), static_cast<std::uint32_t>(pA.size()), eos, maxTok,
                               true, &idA2);
        }
        if (ok && !sst.ok()) {
            ok = false;
            why = "clear 后重新 submit A 失败: " + sst.message;
        }
        if (ok) {
            engine::HybridStatus rs = sched.run();
            const auto* rA2 = sched.job_result(idA2);
            if (!rs.ok() || rA2 == nullptr) {
                ok = false;
                why = "clear 后重跑失败";
            } else if (!resultsEqual(*rA2, refA, why)) {
                ok = false;
                why = "clear 后重跑 A 与串行不逐位: " + why;
            } else if (sA.position != posRefA || sA.tokens_seen != seenRefA) {
                ok = false;
                why = "clear 后重跑 A 终态与串行不同";
            }
        }
        sched.prune(idA2);
    }
    if (ok) {
        // (b) should_cancel 路径（块跑完即停）：第 2 次调用返回 true。
        Qwen4expSession s;
        int calls = 0;
        if (!openSess(fx, sm.plan, sm.max_ctx, s, why)) {
            ok = false;
        } else {
            engine::Qwen4expScheduler sched2(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
            engine::Qwen4expSchedJobId id = 0;
            engine::HybridStatus st = sched2.submit(
                s, pA.data(), static_cast<std::uint32_t>(pA.size()), eos, maxTok, true, &id,
                [&calls]() { return ++calls >= 2; });
            if (!st.ok()) {
                ok = false;
                why = "should_cancel submit 失败: " + st.message;
            } else {
                sched2.run();
                const auto* r = sched2.job_result(id);
                engine::Qwen4expSchedState stt = engine::Qwen4expSchedState::Queued;
                sched2.job_state(id, &stt);
                std::uint64_t blk = 0;
                sched2.job_blocks_run(id, &blk);
                if (r == nullptr || stt != engine::Qwen4expSchedState::Cancelled ||
                    !r->cancelled || r->finish_reason != "cancelled") {
                    ok = false;
                    why = "should_cancel 应使 job Cancelled";
                } else if (blk != 2 || sched2.block_log().size() != 2) {
                    ok = false;
                    why = "should_cancel 应跑完 2 块（预填 + 1 decode）后停";
                } else if (r->tokens.size() != 1 || r->tokens[0] != refA.tokens[0] ||
                           r->step_logits.size() != 1 ||
                           std::memcmp(r->step_logits[0].data(), refA.step_logits[0].data(),
                                       refA.step_logits[0].size() * sizeof(float)) != 0) {
                    ok = false;
                    why = "块跑完即停：本块 logits 不应消费（tokens 仅 [tok0]）";
                } else if (s.position != static_cast<std::uint32_t>(pA.size()) + 1 ||
                           s.tokens_seen.size() != s.position) {
                    ok = false;
                    why = "块跑完即停：在途块应跑完（position 已推进 1），会话状态一致";
                } else if (calls != 2) {
                    ok = false;
                    why = "should_cancel 调用次数应为 2（每块后一次）";
                } else {
                    info = "取消 A（第 2 块后置位）→ 第 3 块跑完（append 已输出 token）后在消费 "
                           "logits 前停：tokens=串行前缀 2 个、position=" +
                           std::to_string(pA.size() + 2) + "（= prompt 2 + 已输出 2）、tokens_seen "
                           "对齐；与直通 should_cancel 第 3 次命中逐位一致（结果+终态）；job 可 "
                           "prune（Scratch 归还）/clear 重用后跑满（position=" +
                           std::to_string(sA.position) + "）；B 5 块结果与串行逐位一致、块序列与"
                           "无取消对照相同；should_cancel 第 2 块后停";
                }
                sched2.prune(id);
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
    }
    if (ok) {
        sched.prune(idB);
        engine::release_qwen4exp_session(fx.pool, &sA);
        engine::release_qwen4exp_session(fx.pool, &sB);
        if (fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "全部释放后池 liveBytes 未回基线";
        }
    } else {
        // 失败路径也清理，避免影响后续用例的池基线。
        sched.prune(idA);
        sched.prune(idB);
        engine::release_qwen4exp_session(fx.pool, &sA);
        engine::release_qwen4exp_session(fx.pool, &sB);
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B4. 三会话压力（合成小模型）：块次序公平（无饿死）
// ---------------------------------------------------------------------------

void testThreeSessionFairness(Fx& fx) {
    const std::string name = "sched_synth_three_session_fairness";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    // 长/中/短混合：A 长（8 token）、B 短（3 token）、C 中（5 token）。
    const std::vector<std::int32_t> pA = {1, 2};
    const std::vector<std::int32_t> pB = {3};
    const std::vector<std::int32_t> pC = {4, 5, 6};
    const std::int32_t eos = 999999;
    const std::uint32_t maxA = 8, maxB = 3, maxC = 5;

    engine::Qwen4expGenerateResult refA, refB, refC;
    std::uint32_t posA = 0, posB = 0, posC = 0;
    std::vector<std::int32_t> seenA, seenB, seenC;
    if (ok && !directRun(fx, sm, pA, eos, maxA, true, refA, &posA, &seenA, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pB, eos, maxB, true, refB, &posB, &seenB, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pC, eos, maxC, true, refC, &posC, &seenC, {}, why)) ok = false;

    Qwen4expSession sA, sB, sC;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sC, why)) ok = false;
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    engine::Qwen4expSchedJobId idA = 0, idB = 0, idC = 0;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), static_cast<std::uint32_t>(pA.size()),
                                               eos, maxA, true, &idA);
        if (!st.ok()) { ok = false; why = "submit A: " + st.message; }
    }
    if (ok) {
        engine::HybridStatus st = sched.submit(sB, pB.data(), static_cast<std::uint32_t>(pB.size()),
                                               eos, maxB, true, &idB);
        if (!st.ok()) { ok = false; why = "submit B: " + st.message; }
    }
    if (ok) {
        engine::HybridStatus st = sched.submit(sC, pC.data(), static_cast<std::uint32_t>(pC.size()),
                                               eos, maxC, true, &idC);
        if (!st.ok()) { ok = false; why = "submit C: " + st.message; }
    }
    // weight != 1：J04a 钩子只接受 1（加权轮转留 J04b）→ 拒收且不入队。
    if (ok) {
        Qwen4expSession sTmp;
        if (!openSess(fx, sm.plan, sm.max_ctx, sTmp, why)) {
            ok = false;
        } else {
            const std::size_t before = sched.ready_count();
            engine::Qwen4expSchedJobId tmpId = 0;
            engine::HybridStatus wst = sched.submit(
                sTmp, pB.data(), static_cast<std::uint32_t>(pB.size()), eos, maxB, true, &tmpId,
                {}, 2);
            if (wst.code != engine::HybridCode::InvalidArgument || tmpId != 0 ||
                sched.ready_count() != before) {
                ok = false;
                why = "weight=2 应 InvalidArgument 且不建 job/不入队";
            }
            engine::release_qwen4exp_session(fx.pool, &sTmp);
        }
    }
    if (ok) {
        while (sched.step()) {
        }
    }
    if (ok) {
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        const auto* rC = sched.job_result(idC);
        if (rA == nullptr || rB == nullptr || rC == nullptr) {
            ok = false;
            why = "job 查询失败";
        } else if (!resultsEqual(*rA, refA, why)) {
            ok = false;
            why = "会话 A 与串行不逐位: " + why;
        } else if (!resultsEqual(*rB, refB, why)) {
            ok = false;
            why = "会话 B 与串行不逐位: " + why;
        } else if (!resultsEqual(*rC, refC, why)) {
            ok = false;
            why = "会话 C 与串行不逐位: " + why;
        } else if (sA.position != posA || sA.tokens_seen != seenA || sB.position != posB ||
                   sB.tokens_seen != seenB || sC.position != posC || sC.tokens_seen != seenC) {
            ok = false;
            why = "终态 position/tokens_seen 与串行不同";
        }
    }
    if (ok) {
        const auto& log = sched.block_log();
        // 每会话块数 = 1 预填 + (max_tokens - 1) decode。
        const std::size_t expectA = maxA, expectB = maxB, expectC = maxC;
        if (log.size() != expectA + expectB + expectC) {
            ok = false;
            why = "块日志条数应为 " + std::to_string(expectA + expectB + expectC) + "，实际 " +
                  std::to_string(log.size());
        } else {
            // 首块顺序 = 提交顺序（FIFO）；每会话相邻两块之间至多 N-1=2 个其他会话块
            // （连续等待块数有界）；任一时刻没有会话连续霸占（连续同会话块数 == 1）。
            const engine::Qwen4expSchedJobId ids[3] = {idA, idB, idC};
            if (log[0].job != idA || log[1].job != idB || log[2].job != idC) {
                ok = false;
                why = "首块次序应为提交顺序 A/B/C";
            }
            int maxWait = 0;  // 相邻两块之间其他会话块数（= 间隔 - 1）
            // 霸占检查：同会话连续两块只允许发生在「其他会话都已无块可跑」的收尾段
            // （若 i 之后还有其他会话的块，则 log[i].job 必须与上一块不同）。
            std::size_t last[3] = {0, 0, 0};
            for (std::size_t i = 0; i < log.size(); ++i) {
                for (int s = 0; s < 3; ++s) {
                    if (log[i].job == ids[s]) last[s] = i;
                }
            }
            int maxRun = 1;
            int run = 1;
            for (std::size_t i = 1; i < log.size() && ok; ++i) {
                if (log[i].job == log[i - 1].job) {
                    ++run;
                    if (run > maxRun) maxRun = run;
                    bool otherPending = false;
                    for (int s = 0; s < 3; ++s) {
                        if (log[i].job != ids[s] && last[s] > i) otherPending = true;
                    }
                    if (otherPending) {
                        ok = false;
                        why = "块 " + std::to_string(i) + " 与上一块同会话，且其他会话仍有块未跑（霸占）";
                    }
                } else {
                    run = 1;
                }
            }
            for (int s = 0; s < 3 && ok; ++s) {
                std::size_t prev = 0;
                bool have = false;
                for (std::size_t i = 0; i < log.size(); ++i) {
                    if (log[i].job != ids[s]) continue;
                    if (have) {
                        const int gap = static_cast<int>(i - prev - 1);
                        if (gap > maxWait) maxWait = gap;
                        if (gap > 2) {
                            ok = false;
                            why = "会话 " + std::to_string(s) + " 相邻两块间等待 " +
                                  std::to_string(gap) + " 块 > N-1=2（饿死风险）";
                        }
                    }
                    prev = i;
                    have = true;
                }
            }
            // 短请求 B（3 块）在长请求 A（8 块）之前完成：B 的最后一块下标 ≤ 3*3-1。
            if (ok) {
                std::size_t lastB = 0, lastA = 0;
                for (std::size_t i = 0; i < log.size(); ++i) {
                    if (log[i].job == idB) lastB = i;
                    if (log[i].job == idA) lastA = i;
                }
                if (!(lastB < lastA) || lastB > 8) {
                    ok = false;
                    why = "短请求 B 未先于长请求 A 完成（lastB=" + std::to_string(lastB) +
                          " lastA=" + std::to_string(lastA) + "）";
                } else {
                    info = "J04a 骨架快照（3 会话 FIFO 轮转，非 §5.3 排队时长排序/TTFT "
                           "硬指标，留 J04b/J04c）：A(8 块)/B(3 块)/C(5 块) 共 16 块；相邻两块"
                           "之间至多 N-1=2 个其他会话块（实测 " + std::to_string(maxWait) +
                           "）；活跃期无同会话连续块（收尾段 maxRun=" + std::to_string(maxRun) +
                           "）；B 在块 " + std::to_string(lastB) + " 完成、A 在块 " +
                           std::to_string(lastA) + "；三方结果与串行逐位一致";
                }
            }
        }
    }
    sched.prune(idA);
    sched.prune(idB);
    sched.prune(idC);
    engine::release_qwen4exp_session(fx.pool, &sA);
    engine::release_qwen4exp_session(fx.pool, &sB);
    engine::release_qwen4exp_session(fx.pool, &sC);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B5. 开关两态：QWEN4EXP_SCHEDULER=1（调度器单 job）与 =0（直通）逐位一致
// ---------------------------------------------------------------------------

bool generateOnce(Fx& fx, Synth& sm, const char* envValue, const std::vector<std::int32_t>& prompt,
                  std::int32_t eos, std::uint32_t max_tokens, bool collect,
                  const std::function<bool()>& should_cancel,
                  engine::Qwen4expGenerateResult& out, std::uint32_t* posOut,
                  std::vector<std::int32_t>* seenOut, engine::HybridStatus* stOut) {
    EnvGuard g("QWEN4EXP_SCHEDULER", envValue);
    Qwen4expSession s;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, sm.plan, sm.max_ctx, s);
    if (st.ok()) {
        st = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s,
                                       prompt.data(), static_cast<std::uint32_t>(prompt.size()),
                                       eos, max_tokens, collect, out, should_cancel);
    }
    if (posOut != nullptr) *posOut = s.position;
    if (seenOut != nullptr) *seenOut = s.tokens_seen;
    engine::release_qwen4exp_session(fx.pool, &s);
    if (stOut != nullptr) *stOut = st;
    return st.ok();
}

void testEnvSwitchGenerate(Fx& fx) {
    const std::string name = "sched_synth_env_switch";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> prompt = {1, 2, 3};
    const std::int32_t eosNever = 999999;

    // 1) length（collect_logits=true）：=0 vs =1 逐位一致（tokens + step_logits + 终态）。
    engine::Qwen4expGenerateResult offLen, onLen;
    std::uint32_t posOff = 0, posOn = 0;
    std::vector<std::int32_t> seenOff, seenOn;
    if (ok && !generateOnce(fx, sm, "0", prompt, eosNever, 4, true, {}, offLen, &posOff, &seenOff, nullptr))
        ok = false;
    if (ok && !generateOnce(fx, sm, "1", prompt, eosNever, 4, true, {}, onLen, &posOn, &seenOn, nullptr))
        ok = false;
    if (ok && (!resultsEqual(offLen, onLen, why) || posOff != posOn || seenOff != seenOn)) {
        ok = false;
        why = "开关 0/1 的 length 结果不一致: " + why;
    }
    if (ok && (offLen.tokens.size() != 4 || offLen.finish_reason != "length")) {
        ok = false;
        why = "length 参照结果形状不符";
    }

    // 2) eos：把第 idx 个生成 token（首个与 tokens[0] 不同的位置）当 eos →
    //    输出 idx 个 token、step_logits 含 eos 那一步（idx+1 行）、finish=eos。
    if (ok) {
        std::size_t idx = 0;
        for (std::size_t i = 1; i < offLen.tokens.size(); ++i) {
            if (offLen.tokens[i] != offLen.tokens[0]) {
                idx = i;
                break;
            }
        }
        if (idx == 0) {
            // 合成模型的贪心序列前 4 个 token 全相同：取一个不在序列里的 id 当 eos 不会触发，
            // 改用「不在 tokens 里的 id」测 eos 不触发（finish=length）。
            engine::Qwen4expGenerateResult offE, onE;
            const std::int32_t eos = 999999;
            if (!generateOnce(fx, sm, "0", prompt, eos, 4, true, {}, offE, nullptr, nullptr, nullptr) ||
                !generateOnce(fx, sm, "1", prompt, eos, 4, true, {}, onE, nullptr, nullptr, nullptr)) {
                ok = false;
                why = "eos 两态 generate 失败";
            } else if (!resultsEqual(offE, onE, why) || offE.finish_reason != "length") {
                ok = false;
                why = "eos 不触发两态不一致: " + why;
            }
        } else {
            engine::Qwen4expGenerateResult offE, onE;
            const std::int32_t eos = offLen.tokens[idx];
            if (!generateOnce(fx, sm, "0", prompt, eos, 4, true, {}, offE, nullptr, nullptr, nullptr) ||
                !generateOnce(fx, sm, "1", prompt, eos, 4, true, {}, onE, nullptr, nullptr, nullptr)) {
                ok = false;
                why = "eos 两态 generate 失败";
            } else if (!resultsEqual(offE, onE, why)) {
                ok = false;
                why = "开关 0/1 的 eos 结果不一致: " + why;
            } else if (offE.finish_reason != "eos" || offE.tokens.size() != idx ||
                       offE.step_logits.size() != idx + 1) {
                ok = false;
                why = "eos 语义不符（tokens=" + std::to_string(offE.tokens.size()) +
                      " step_logits=" + std::to_string(offE.step_logits.size()) +
                      " finish=" + offE.finish_reason + "，期望 idx=" + std::to_string(idx) + "）";
            }
        }
    }

    // 3) should_cancel：第 2 次调用返回 true（预填后 1 步输出，decode 块前停）。
    if (ok) {
        engine::Qwen4expGenerateResult offC, onC;
        int cOff = 0, cOn = 0;
        const bool okOff = generateOnce(fx, sm, "0", prompt, eosNever, 4, true,
                                        [&cOff]() { return ++cOff >= 2; }, offC, nullptr, nullptr, nullptr);
        const bool okOn = generateOnce(fx, sm, "1", prompt, eosNever, 4, true,
                                       [&cOn]() { return ++cOn >= 2; }, onC, nullptr, nullptr, nullptr);
        if (!okOff || !okOn) {
            ok = false;
            why = "cancel 两态 generate 失败";
        } else if (!resultsEqual(offC, onC, why) || cOff != cOn) {
            ok = false;
            why = "开关 0/1 的 cancel 结果不一致: " + why;
        } else if (!offC.cancelled || offC.finish_reason != "cancelled" || offC.tokens.size() != 1) {
            ok = false;
            why = "cancel 语义不符";
        }
    }

    // 4) collect_logits=false：step_logits 为空；tokens 与 1) 相同。
    if (ok) {
        engine::Qwen4expGenerateResult offN, onN;
        if (!generateOnce(fx, sm, "0", prompt, eosNever, 4, false, {}, offN, nullptr, nullptr, nullptr) ||
            !generateOnce(fx, sm, "1", prompt, eosNever, 4, false, {}, onN, nullptr, nullptr, nullptr)) {
            ok = false;
            why = "collect=false 两态 generate 失败";
        } else if (!resultsEqual(offN, onN, why) || !offN.step_logits.empty() ||
                   offN.tokens != offLen.tokens) {
            ok = false;
            why = "collect=false 结果不符: " + why;
        }
    }

    // 5) max_tokens=0：循环不进入 → tokens 空、finish=length、位置只推进预填。
    if (ok) {
        engine::Qwen4expGenerateResult offZ, onZ;
        std::uint32_t pz0 = 0, pz1 = 0;
        if (!generateOnce(fx, sm, "0", prompt, eosNever, 0, true, {}, offZ, &pz0, nullptr, nullptr) ||
            !generateOnce(fx, sm, "1", prompt, eosNever, 0, true, {}, onZ, &pz1, nullptr, nullptr)) {
            ok = false;
            why = "max_tokens=0 两态 generate 失败";
        } else if (!resultsEqual(offZ, onZ, why) || !offZ.tokens.empty() ||
                   !offZ.step_logits.empty() || offZ.finish_reason != "length" ||
                   pz0 != static_cast<std::uint32_t>(prompt.size()) || pz1 != pz0) {
            ok = false;
            why = "max_tokens=0 语义不符: " + why;
        }
    }

    // 6) 非法 env 值：generate 返回 InvalidArgument（开关解析在 generate 入口）。
    if (ok) {
        engine::Qwen4expGenerateResult bad;
        engine::HybridStatus st;
        generateOnce(fx, sm, "maybe", prompt, eosNever, 4, true, {}, bad, nullptr, nullptr, &st);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "非法 env 值应 InvalidArgument";
        }
    }
    if (ok) {
        info = "QWEN4EXP_SCHEDULER=1（调度器单 job）与 =0（直通）逐位一致：length(4 token)/"
               "eos/cancel/collect=false/max_tokens=0；非法值 InvalidArgument";
    }
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B6. 跨线程取消（原子标记）：块执行中置位 → 在途块跑完即停；B 不受扰
// ---------------------------------------------------------------------------

void testThreadedCancel(Fx& fx) {
    const std::string name = "sched_synth_threaded_cancel";
    Synth sm;
    std::string err;
    // 512 ctx：A/B 各最多 200 token（< 512）。
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> pA = {1};
    const std::vector<std::int32_t> pB = {2};
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 120;

    engine::Qwen4expGenerateResult refA, refB;
    std::uint32_t posRefB = 0;
    std::vector<std::int32_t> seenRefB;
    if (ok && !directRun(fx, sm, pA, eos, maxTok, false, refA, nullptr, nullptr, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pB, eos, maxTok, false, refB, &posRefB, &seenRefB, {}, why)) ok = false;

    Qwen4expSession sA, sB;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    engine::Qwen4expSchedJobId idA = 0, idB = 0;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), 1, eos, maxTok, false, &idA);
        if (!st.ok()) { ok = false; why = "submit A: " + st.message; }
    }
    if (ok) {
        engine::HybridStatus st = sched.submit(sB, pB.data(), 1, eos, maxTok, false, &idB);
        if (!st.ok()) { ok = false; why = "submit B: " + st.message; }
    }
    if (ok) {
        std::atomic<bool> fired{false};
        const auto t0 = std::chrono::steady_clock::now();
        std::thread th([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            sched.request_cancel(idA);
            fired.store(true);
        });
        engine::HybridStatus rs = sched.run();
        th.join();
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        sched.job_state(idA, &stA);
        sched.job_state(idB, &stB);
        if (!rs.ok()) {
            ok = false;
            why = "run 返回错误: " + rs.message;
        } else if (rA == nullptr || rB == nullptr) {
            ok = false;
            why = "job 查询失败";
        } else if (stA != engine::Qwen4expSchedState::Cancelled ||
                   stB != engine::Qwen4expSchedState::Done) {
            ok = false;
            why = "状态应为 A=Cancelled、B=Done（取消未在 run 内到达？总耗时 " +
                  std::to_string(ms) + " ms）";
        } else if (rA->tokens.size() >= maxTok) {
            ok = false;
            why = "A 未被取消（跑满了 max_tokens）";
        } else if (rA->tokens.size() > refA.tokens.size() ||
                   !std::equal(rA->tokens.begin(), rA->tokens.end(), refA.tokens.begin())) {
            ok = false;
            why = "A 已输出 token 应为串行结果前缀";
        } else if (!cancelStateConsistent(sA, 1u, rA->tokens, why)) {
            ok = false;
            why = "A 会话状态不一致: " + why;
        } else if (rB->tokens != refB.tokens || rB->finish_reason != refB.finish_reason ||
                   sB.position != posRefB || sB.tokens_seen != seenRefB) {
            ok = false;
            why = "取消 A 后 B 与独占串行不一致";
        } else {
            std::uint64_t blkA = 0, blkB = 0;
            sched.job_blocks_run(idA, &blkA);
            sched.job_blocks_run(idB, &blkB);
            info = "A 在 " + std::to_string(ms) + " ms 的 run 内被取消：输出 " +
                   std::to_string(rA->tokens.size()) + " token（串行前缀）、" +
                   std::to_string(blkA) + " 块、position=" + std::to_string(sA.position) +
                   "；B 跑满 " + std::to_string(blkB) + " 块与串行逐位一致";
        }
    }
    sched.prune(idA);
    sched.prune(idB);
    engine::release_qwen4exp_session(fx.pool, &sA);
    engine::release_qwen4exp_session(fx.pool, &sB);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B7. 失败隔离：A 的块失败（超 max_ctx）→ job Failed + 错误传播；B 照常完成
// ---------------------------------------------------------------------------

void testFailureIsolation(Fx& fx) {
    const std::string name = "sched_synth_failure_isolation";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> pA = {1, 2};
    const std::vector<std::int32_t> pB = {5, 6};
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 5;

    // 参照：B 独占串行；A 直通 generate 在 max_ctx=4 下同样应 CapacityExceeded。
    engine::Qwen4expGenerateResult refB;
    std::uint32_t posRefB = 0;
    std::vector<std::int32_t> seenRefB;
    if (ok && !directRun(fx, sm, pB, eos, maxTok, true, refB, &posRefB, &seenRefB, {}, why)) ok = false;
    if (ok) {
        EnvGuard g("QWEN4EXP_SCHEDULER", nullptr);
        Qwen4expSession s;
        if (!openSess(fx, sm.plan, 4, s, why)) {
            ok = false;
        } else {
            engine::Qwen4expGenerateResult r;
            engine::HybridStatus st = engine::generate_qwen4exp(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, s, pA.data(),
                static_cast<std::uint32_t>(pA.size()), eos, maxTok, true, r);
            if (st.code != engine::HybridCode::CapacityExceeded) {
                ok = false;
                why = "直通参照应 CapacityExceeded（实际 " + std::string(engine::to_string(st.code)) + "）";
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }
    }

    Qwen4expSession sA, sB;
    if (ok && !openSess(fx, sm.plan, 4, sA, why)) ok = false;   // A：ctx 4，装不下 5 个 token
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    engine::Qwen4expSchedJobId idA = 0, idB = 0;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), static_cast<std::uint32_t>(pA.size()),
                                               eos, maxTok, true, &idA);
        if (st.ok())
            st = sched.submit(sB, pB.data(), static_cast<std::uint32_t>(pB.size()), eos, maxTok,
                              true, &idB);
        if (!st.ok()) { ok = false; why = "submit: " + st.message; }
    }
    if (ok) {
        engine::HybridStatus rs = sched.run();
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        const auto* jsA = sched.job_status(idA);
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        sched.job_state(idA, &stA);
        sched.job_state(idB, &stB);
        std::uint64_t blkA = 0, blkB = 0;
        sched.job_blocks_run(idA, &blkA);
        sched.job_blocks_run(idB, &blkB);
        if (rs.code != engine::HybridCode::CapacityExceeded) {
            ok = false;
            why = "run 应返回 A 的 CapacityExceeded（实际 " + std::string(engine::to_string(rs.code)) + "）";
        } else if (rA == nullptr || rB == nullptr || jsA == nullptr) {
            ok = false;
            why = "job 查询失败";
        } else if (stA != engine::Qwen4expSchedState::Failed || stB != engine::Qwen4expSchedState::Done) {
            ok = false;
            why = "状态应为 A=Failed、B=Done";
        } else if (jsA->code != engine::HybridCode::CapacityExceeded) {
            ok = false;
            why = "A 的 job status 应保留 CapacityExceeded";
        } else if (blkA != 3 || blkB != 5) {
            ok = false;
            why = "块数应为 A=3（预填 + 2 decode 后第 3 个 decode 失败）、B=5；实际 A=" +
                  std::to_string(blkA) + " B=" + std::to_string(blkB);
        } else if (rA->tokens.size() != 3 || sA.position != 4 ||
                   sA.tokens_seen.size() != sA.position) {
            ok = false;
            why = "A 失败前已输出 3 token、position=4（失败块不推进 position/tokens_seen；实际 tokens=" +
                  std::to_string(rA->tokens.size()) + " pos=" + std::to_string(sA.position) + "）";
        } else if (!resultsEqual(*rB, refB, why) || sB.position != posRefB ||
                   sB.tokens_seen != seenRefB) {
            ok = false;
            why = "A 失败扰动了 B: " + why;
        } else if (!sched.prune(idA)) {
            ok = false;
            why = "Failed 的 job 应可 prune";
        } else {
            info = "A（max_ctx=4）第 4 个块（decode，pos 4+1>4）CapacityExceeded → job Failed、"
                   "run 返回该错误、已输出 3 token 保留、position 停在 4（失败块不推进）；"
                   "B 照常 5 块与串行逐位一致";
        }
    }
    sched.prune(idA);
    sched.prune(idB);
    engine::release_qwen4exp_session(fx.pool, &sA);
    engine::release_qwen4exp_session(fx.pool, &sB);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B8. 取消两态一致性（找茬 B1 修复验收）：同一请求、同一取消时点，
//     QWEN4EXP_SCHEDULER=0（直通）与 =1（调度器单 job）的可见输出 + 会话终态逐位一致
// ---------------------------------------------------------------------------

void testCancelTwoStateParity(Fx& fx) {
    const std::string name = "sched_synth_cancel_two_state_parity";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> prompt = {1, 2, 3};
    const std::int32_t eosNever = 999999;
    const std::uint32_t maxTok = 4;
    int cases = 0;
    // 取消时点 = should_cancel 第 N 次调用命中（N=1..5；N=5 时 max_tokens=4 下不会被
    // 调用到 → 不取消，跑满 length）。
    for (int n = 1; n <= 5 && ok; ++n) {
        engine::Qwen4expGenerateResult r0, r1;
        std::uint32_t pos0 = 0, pos1 = 0;
        std::vector<std::int32_t> seen0, seen1;
        int c0 = 0, c1 = 0;
        const bool ok0 = generateOnce(fx, sm, "0", prompt, eosNever, maxTok, true,
                                      [&c0, n]() { return ++c0 >= n; }, r0, &pos0, &seen0, nullptr);
        const bool ok1 = generateOnce(fx, sm, "1", prompt, eosNever, maxTok, true,
                                      [&c1, n]() { return ++c1 >= n; }, r1, &pos1, &seen1, nullptr);
        if (!ok0 || !ok1) {
            ok = false;
            why = "N=" + std::to_string(n) + " 两态 generate 失败";
            break;
        }
        if (!resultsEqual(r0, r1, why)) {
            ok = false;
            why = "N=" + std::to_string(n) + " 可见输出两态不一致: " + why;
            break;
        }
        if (pos0 != pos1 || seen0 != seen1) {
            ok = false;
            why = "N=" + std::to_string(n) + " 会话终态两态不一致（position " +
                  std::to_string(pos0) + "/" + std::to_string(pos1) + "；tokens_seen " +
                  std::to_string(seen0.size()) + "/" + std::to_string(seen1.size()) + "）";
            break;
        }
        if (c0 != c1) {
            ok = false;
            why = "N=" + std::to_string(n) + " should_cancel 调用次数两态不同（" +
                  std::to_string(c0) + "/" + std::to_string(c1) + "）";
            break;
        }
        // 期望形状：N<=4 → cancelled、输出 N-1 个 token、position = prompt + (N-1)
        // （本块 append 之后才到检查点）；N=5 → 未取消、跑满 max_tokens=4 → length、
        // position = prompt + 3（最后一个 emitted token 不追加，与直通同口径）。
        const std::size_t wantTokens =
            (n <= 4) ? static_cast<std::size_t>(n - 1) : static_cast<std::size_t>(maxTok);
        const std::uint32_t wantPos =
            static_cast<std::uint32_t>(prompt.size()) +
            ((n <= 4) ? static_cast<std::uint32_t>(wantTokens)
                      : static_cast<std::uint32_t>(wantTokens - 1));
        const char* wantFinish = (n <= 4) ? "cancelled" : "length";
        if (r0.tokens.size() != wantTokens || r0.finish_reason != wantFinish ||
            r0.cancelled != (n <= 4) || pos0 != wantPos) {
            ok = false;
            why = "N=" + std::to_string(n) + " 取消形状不符（tokens=" +
                  std::to_string(r0.tokens.size()) + " finish=" + r0.finish_reason +
                  " pos=" + std::to_string(pos0) + " 期望 tokens=" + std::to_string(wantTokens) +
                  " pos=" + std::to_string(wantPos) + "）";
            break;
        }
        ++cases;
    }
    if (ok) {
        info = "should_cancel 第 N 次命中（N=1..5）" + std::to_string(cases) +
               " 组：SCHEDULER=0 与 =1 的 tokens/step_logits/finish/cancelled + 终态 "
               "position/tokens_seen 逐位一致、should_cancel 调用次数相同（N=1..4 输出 "
               "N-1 token + cancelled；N=5 跑满 length 4 token）";
    }
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B9. 多失败 drain（评审 N1）：两个 job 失败 + 一个成功——run 返回首个失败，
//     其余照常跑完，两个失败 job 各自保留自己的 status
// ---------------------------------------------------------------------------

void testMultiFailureDrain(Fx& fx) {
    const std::string name = "sched_synth_multi_failure_drain";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> pA = {1, 2};  // ctx 4 → 第 4 块失败（pos 4+1>4）
    const std::vector<std::int32_t> pB = {5, 6};  // ctx 64 → 跑满 5 token
    const std::vector<std::int32_t> pC = {7, 8};  // ctx 3 → 第 3 块失败（pos 3+1>3）
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 5;

    engine::Qwen4expGenerateResult refB;
    std::uint32_t posRefB = 0;
    std::vector<std::int32_t> seenRefB;
    if (ok && !directRun(fx, sm, pB, eos, maxTok, true, refB, &posRefB, &seenRefB, {}, why)) ok = false;

    Qwen4expSession sA, sB, sC;
    if (ok && !openSess(fx, sm.plan, 4, sA, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, 3, sC, why)) ok = false;
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    engine::Qwen4expSchedJobId idA = 0, idB = 0, idC = 0;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), static_cast<std::uint32_t>(pA.size()),
                                               eos, maxTok, true, &idA);
        if (st.ok())
            st = sched.submit(sB, pB.data(), static_cast<std::uint32_t>(pB.size()), eos, maxTok,
                              true, &idB);
        if (st.ok())
            st = sched.submit(sC, pC.data(), static_cast<std::uint32_t>(pC.size()), eos, maxTok,
                              true, &idC);
        if (!st.ok()) { ok = false; why = "submit: " + st.message; }
    }
    if (ok) {
        engine::HybridStatus rs = sched.run();
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        const auto* rC = sched.job_result(idC);
        const auto* jsA = sched.job_status(idA);
        const auto* jsC = sched.job_status(idC);
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stC = engine::Qwen4expSchedState::Queued;
        sched.job_state(idA, &stA);
        sched.job_state(idB, &stB);
        sched.job_state(idC, &stC);
        std::uint64_t blkA = 0, blkB = 0, blkC = 0;
        sched.job_blocks_run(idA, &blkA);
        sched.job_blocks_run(idB, &blkB);
        sched.job_blocks_run(idC, &blkC);
        if (rs.code != engine::HybridCode::CapacityExceeded) {
            ok = false;
            why = "run 应返回首个失败 A 的 CapacityExceeded（实际 " +
                  std::string(engine::to_string(rs.code)) + "）";
        } else if (rA == nullptr || rB == nullptr || rC == nullptr || jsA == nullptr ||
                   jsC == nullptr) {
            ok = false;
            why = "job 查询失败";
        } else if (stA != engine::Qwen4expSchedState::Failed || stB != engine::Qwen4expSchedState::Done ||
                   stC != engine::Qwen4expSchedState::Failed) {
            ok = false;
            why = "状态应为 A=Failed、B=Done、C=Failed";
        } else if (jsA->code != engine::HybridCode::CapacityExceeded ||
                   jsC->code != engine::HybridCode::CapacityExceeded) {
            ok = false;
            why = "A/C 的 job_status 应各自保留 CapacityExceeded";
        } else if (blkA != 3 || blkB != 5 || blkC != 2) {
            ok = false;
            why = "块数应为 A=3、B=5、C=2（实际 " + std::to_string(blkA) + "/" +
                  std::to_string(blkB) + "/" + std::to_string(blkC) + "）";
        } else if (rA->tokens.size() != 3 || sA.position != 4 || sA.tokens_seen.size() != 4 ||
                   rC->tokens.size() != 2 || sC.position != 3 || sC.tokens_seen.size() != 3) {
            ok = false;
            why = "失败 job 的已输出 token / position / tokens_seen 不符（A tokens=" +
                  std::to_string(rA->tokens.size()) + " pos=" + std::to_string(sA.position) +
                  "；C tokens=" + std::to_string(rC->tokens.size()) + " pos=" +
                  std::to_string(sC.position) + "）";
        } else if (!resultsEqual(*rB, refB, why) || sB.position != posRefB ||
                   sB.tokens_seen != seenRefB) {
            ok = false;
            why = "多失败 drain 扰动了成功的 B: " + why;
        } else if (!sched.prune(idA) || !sched.prune(idB) || !sched.prune(idC)) {
            ok = false;
            why = "Failed/Done 的 job 都应可 prune";
        } else {
            info = "A(ctx4)/C(ctx3) 两个 job 先后 CapacityExceeded → 各自 Failed + job_status 保留；"
                   "run 返回首个失败（A 的 CapacityExceeded）；drain 中 B 照常跑满 5 块与串行"
                   "逐位一致（C 在 drain 中的失败只记在 C 的 job_status）";
        }
    }
    sched.prune(idA);
    sched.prune(idB);
    sched.prune(idC);
    engine::release_qwen4exp_session(fx.pool, &sA);
    engine::release_qwen4exp_session(fx.pool, &sB);
    engine::release_qwen4exp_session(fx.pool, &sC);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}


// ---------------------------------------------------------------------------
// B10. J04b 策略：加权轮转 / 老化防饿死 / 同模型分批 / TTFT 观测
// ---------------------------------------------------------------------------

std::size_t blocksOf(const std::vector<engine::Qwen4expSchedBlockLog>& log,
                     engine::Qwen4expSchedJobId id) {
    std::size_t n = 0;
    for (const auto& e : log) {
        if (e.job == id) ++n;
    }
    return n;
}

// 会话的最大连续等待块数 = max(首块 wait_blocks, 相邻两块之间的其他会话块数)。
// 没有块记录 → false；否则 *out = 最大值。
bool maxConsecutiveWait(const std::vector<engine::Qwen4expSchedBlockLog>& log,
                        engine::Qwen4expSchedJobId id, std::uint32_t* out) {
    bool have = false;
    std::size_t prev = 0;
    std::uint32_t mx = 0;
    for (std::size_t i = 0; i < log.size(); ++i) {
        if (log[i].job != id) continue;
        if (!have) {
            mx = std::max(mx, log[i].wait_blocks);
            have = true;
        } else {
            mx = std::max<std::uint32_t>(mx, static_cast<std::uint32_t>(i - prev - 1));
        }
        prev = i;
    }
    if (!have) return false;
    *out = mx;
    return true;
}

// 离线：env QWEN4EXP_SCHED_POLICY 契约（rr/weighted/aging；未设/空 = rr；非法值拒收）。
void testPolicyEnvContract() {
    const std::string name = "sched_policy_env_contract";
    bool ok = true;
    std::string why;
    struct Case {
        const char* value;
        bool valid;
        engine::Qwen4expSchedPolicy expect;
    };
    const Case cases[] = {
        {nullptr, true, engine::Qwen4expSchedPolicy::RoundRobin},
        {"", true, engine::Qwen4expSchedPolicy::RoundRobin},
        {"rr", true, engine::Qwen4expSchedPolicy::RoundRobin},
        {"weighted", true, engine::Qwen4expSchedPolicy::Weighted},
        {"aging", true, engine::Qwen4expSchedPolicy::Aging},
        {"RR", false, engine::Qwen4expSchedPolicy::RoundRobin},
        {"Weighted", false, engine::Qwen4expSchedPolicy::RoundRobin},
        {"weight", false, engine::Qwen4expSchedPolicy::RoundRobin},
        {" weighted", false, engine::Qwen4expSchedPolicy::RoundRobin},
        {"2", false, engine::Qwen4expSchedPolicy::RoundRobin},
    };
    for (const Case& c : cases) {
        EnvGuard g("QWEN4EXP_SCHED_POLICY", c.value);
        engine::Qwen4expSchedPolicy p = c.expect == engine::Qwen4expSchedPolicy::RoundRobin
                                            ? engine::Qwen4expSchedPolicy::Aging
                                            : engine::Qwen4expSchedPolicy::RoundRobin;
        engine::HybridStatus st = engine::qwen4exp_sched_policy_from_env(&p);
        const std::string label =
            std::string("env=") + (c.value != nullptr ? c.value : "<unset>");
        if (c.valid) {
            if (!st.ok() || p != c.expect) {
                ok = false;
                why = label + " 解析不符（st=" + std::string(engine::to_string(st.code)) +
                      " policy=" + engine::to_string(p) + "）";
                break;
            }
        } else if (st.code != engine::HybridCode::InvalidArgument ||
                   st.object != "QWEN4EXP_SCHED_POLICY") {
            ok = false;
            why = label + " 应 InvalidArgument(object=QWEN4EXP_SCHED_POLICY)，实际 code=" +
                  std::string(engine::to_string(st.code)) + " object=" + st.object;
            break;
        }
    }
    if (ok) {
        engine::HybridStatus st = engine::qwen4exp_sched_policy_from_env(nullptr);
        if (st.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "out=nullptr 应 InvalidArgument";
        }
    }
    if (ok) {
        if (std::string(engine::to_string(engine::Qwen4expSchedPolicy::RoundRobin)) != "rr" ||
            std::string(engine::to_string(engine::Qwen4expSchedPolicy::Weighted)) != "weighted" ||
            std::string(engine::to_string(engine::Qwen4expSchedPolicy::Aging)) != "aging") {
            ok = false;
            why = "to_string(Qwen4expSchedPolicy) 不符";
        }
    }
    report(name, ok, why,
           ok ? "QWEN4EXP_SCHED_POLICY：未设/空/rr→rr；weighted→Weighted；aging→Aging；"
                "大小写/前后空格/未知值→InvalidArgument(object=QWEN4EXP_SCHED_POLICY)"
              : std::string());
}

// 策略选择（synth）：5 参构造读 env；非法 env → submit 以同一错误拒收；显式策略构造不受 env 影响。
void testPolicyEnvSelect(Fx& fx) {
    const std::string name = "sched_policy_env_select";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> p = {1, 2};
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 2;  // 2 块

    // (a) env=weighted → 5 参构造生效；weight=2 接受；两个 job 跑完。
    if (ok) {
        EnvGuard g("QWEN4EXP_SCHED_POLICY", "weighted");
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
        if (sched.policy() != engine::Qwen4expSchedPolicy::Weighted ||
            !sched.policy_status().ok()) {
            ok = false;
            why = "env=weighted 未生效（policy=" + std::string(engine::to_string(sched.policy())) +
                  "）";
        }
        Qwen4expSession sA, sB;
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
        engine::Qwen4expSchedJobId idA = 0, idB = 0;
        if (ok) {
            engine::HybridStatus st =
                sched.submit(sA, p.data(), 2, eos, maxTok, false, &idA, {}, 2);
            if (!st.ok() || idA == 0) {
                ok = false;
                why = "weighted 下 weight=2 应接受，实际: " + st.message;
            }
        }
        if (ok) {
            engine::HybridStatus st =
                sched.submit(sB, p.data(), 2, eos, maxTok, false, &idB, {}, 1);
            if (!st.ok()) {
                ok = false;
                why = "weighted 下 weight=1 submit 失败: " + st.message;
            }
        }
        if (ok) {
            while (sched.step()) {
            }
            engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
            engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
            std::uint64_t bA = 0, bB = 0;
            sched.job_state(idA, &stA);
            sched.job_state(idB, &stB);
            sched.job_blocks_run(idA, &bA);
            sched.job_blocks_run(idB, &bB);
            if (stA != engine::Qwen4expSchedState::Done ||
                stB != engine::Qwen4expSchedState::Done || bA != 2 || bB != 2 ||
                sched.ready_count() != 0) {
                ok = false;
                why = "env=weighted 跑完态不符";
            }
        }
        sched.prune(idA);
        sched.prune(idB);
        if (idA != 0) engine::release_qwen4exp_session(fx.pool, &sA);
        if (idB != 0) engine::release_qwen4exp_session(fx.pool, &sB);
    }
    // (b) env 未设 → 5 参构造 = rr（J04a 默认）；weight=2 仍拒收。
    if (ok) {
        EnvGuard g("QWEN4EXP_SCHED_POLICY", nullptr);
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
        if (sched.policy() != engine::Qwen4expSchedPolicy::RoundRobin ||
            !sched.policy_status().ok()) {
            ok = false;
            why = "env 未设应默认 rr";
        }
        Qwen4expSession sTmp;
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, sTmp, why)) ok = false;
        if (ok) {
            engine::Qwen4expSchedJobId tmpId = 0;
            engine::HybridStatus wst = sched.submit(sTmp, p.data(), 2, eos, maxTok, false, &tmpId,
                                                    {}, 2);
            if (wst.code != engine::HybridCode::InvalidArgument || wst.object != "weight" ||
                tmpId != 0 || sched.ready_count() != 0) {
                ok = false;
                why = "rr 下 weight=2 应 InvalidArgument(object=weight) 且不建 job/不入队";
            }
            engine::release_qwen4exp_session(fx.pool, &sTmp);
        }
    }
    // (c) env 非法 → policy()==rr、policy_status()==InvalidArgument；submit 以同一错误拒收。
    if (ok) {
        EnvGuard g("QWEN4EXP_SCHED_POLICY", "bogus");
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
        if (sched.policy() != engine::Qwen4expSchedPolicy::RoundRobin ||
            sched.policy_status().code != engine::HybridCode::InvalidArgument ||
            sched.policy_status().object != "QWEN4EXP_SCHED_POLICY") {
            ok = false;
            why = "env=bogus 应 policy()=rr、policy_status()=InvalidArgument";
        }
        Qwen4expSession sTmp;
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, sTmp, why)) ok = false;
        if (ok) {
            engine::Qwen4expSchedJobId tmpId = 0;
            engine::HybridStatus st = sched.submit(sTmp, p.data(), 2, eos, maxTok, false, &tmpId);
            if (st.code != engine::HybridCode::InvalidArgument ||
                st.object != "QWEN4EXP_SCHED_POLICY" || tmpId != 0 ||
                sched.ready_count() != 0) {
                ok = false;
                why = "env=bogus 时 submit 应拒收 InvalidArgument(object=QWEN4EXP_SCHED_POLICY)"
                      "且不建 job/不入队";
            }
            engine::release_qwen4exp_session(fx.pool, &sTmp);
        }
    }
    // (d) 显式策略构造不读 env（env=bogus 下显式 Weighted 可提交 weight=2 并跑完）。
    if (ok) {
        EnvGuard g("QWEN4EXP_SCHED_POLICY", "bogus");
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                        engine::Qwen4expSchedPolicy::Weighted);
        if (sched.policy() != engine::Qwen4expSchedPolicy::Weighted ||
            !sched.policy_status().ok()) {
            ok = false;
            why = "显式策略构造应忽略 env";
        }
        Qwen4expSession sTmp;
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, sTmp, why)) ok = false;
        engine::Qwen4expSchedJobId id = 0;
        if (ok) {
            engine::HybridStatus st = sched.submit(sTmp, p.data(), 2, eos, maxTok, false, &id, {},
                                                   2);
            if (!st.ok() || id == 0) {
                ok = false;
                why = "显式 Weighted 构造下 weight=2 应接受: " + st.message;
            }
        }
        if (ok) {
            while (sched.step()) {
            }
            engine::Qwen4expSchedState stt = engine::Qwen4expSchedState::Queued;
            sched.job_state(id, &stt);
            if (stt != engine::Qwen4expSchedState::Done) {
                ok = false;
                why = "显式 Weighted 构造下 job 未 Done";
            }
        }
        sched.prune(id);
        engine::release_qwen4exp_session(fx.pool, &sTmp);
    }
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    if (ok) {
        info = "5 参构造读 QWEN4EXP_SCHED_POLICY：weighted→Weighted（weight=2 接受并跑完）；"
               "未设→rr（weight=2 拒收）；bogus→policy()=rr、policy_status()=InvalidArgument、"
               "submit 以 object=QWEN4EXP_SCHED_POLICY 拒收且不入队；显式策略构造忽略 env";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// 验收 1：weighted —— weight=2 vs weight=1 块配额比 ≈2:1（60 块：A=40 / B=20）；非法 weight 拒收。
void testWeightedRatio(Fx& fx) {
    const std::string name = "sched_policy_weighted_ratio";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 60;  // 每会话 60 块（预填 + 59 decode）→ 足够跑过 60 块窗口
    const std::vector<std::int32_t> pA = {1, 2, 3};
    const std::vector<std::int32_t> pB = {5, 6};
    Qwen4expSession sA, sB, sTmp;
    bool tmpOpen = false, aOpen = false, bOpen = false;
    engine::Qwen4expSchedJobId idA = 0, idB = 0;
    std::size_t nA = 0, nB = 0;
    {
        EnvGuard g("QWEN4EXP_SCHED_POLICY", "weighted");
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
        if (sched.policy() != engine::Qwen4expSchedPolicy::Weighted) {
            ok = false;
            why = "env=weighted 未生效";
        }
        // weight 非法值拒收：0、kMaxWeight+1 → InvalidArgument(object=weight)，不建 job/不入队。
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, sTmp, why)) ok = false;
        tmpOpen = ok;
        if (ok) {
            const std::uint32_t badWeights[2] = {0u, engine::kQwen4expSchedMaxWeight + 1u};
            for (std::uint32_t bw : badWeights) {
                const std::size_t before = sched.ready_count();
                engine::Qwen4expSchedJobId tmpId = 0;
                engine::HybridStatus st =
                    sched.submit(sTmp, pA.data(), 3, eos, 2, false, &tmpId, {}, bw);
                if (st.code != engine::HybridCode::InvalidArgument || st.object != "weight" ||
                    tmpId != 0 || sched.ready_count() != before) {
                    ok = false;
                    why = "weight=" + std::to_string(bw) +
                          " 应 InvalidArgument(object=weight) 且不建 job/不入队";
                    break;
                }
            }
            engine::release_qwen4exp_session(fx.pool, &sTmp);
            tmpOpen = false;
        }
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
        aOpen = ok;
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
        bOpen = ok;
        if (ok) {
            engine::HybridStatus st =
                sched.submit(sA, pA.data(), 3, eos, maxTok, false, &idA, {}, 2);
            if (!st.ok()) {
                ok = false;
                why = "submit A(weight=2): " + st.message;
            }
        }
        if (ok) {
            engine::HybridStatus st =
                sched.submit(sB, pB.data(), 2, eos, maxTok, false, &idB, {}, 1);
            if (!st.ok()) {
                ok = false;
                why = "submit B(weight=1): " + st.message;
            }
        }
        if (ok) {
            for (int i = 0; i < 60 && ok; ++i) {
                if (!sched.step()) {
                    ok = false;
                    why = "第 " + std::to_string(i) + " 步队列空";
                }
            }
        }
        if (ok) {
            const auto& log = sched.block_log();
            if (log.size() != 60) {
                ok = false;
                why = "60 步后块日志应为 60 条，实际 " + std::to_string(log.size());
            } else {
                nA = blocksOf(log, idA);
                nB = blocksOf(log, idB);
                if (nA + nB != 60 || nA < 38 || nA > 42 || nB < 18 || nB > 22) {
                    ok = false;
                    why = "60 块配额应 ≈2:1（A∈[38,42]、B∈[18,22]），实际 A=" +
                          std::to_string(nA) + " B=" + std::to_string(nB);
                } else {
                    const double ratio = static_cast<double>(nA) / static_cast<double>(nB);
                    if (ratio < 1.8 || ratio > 2.2) {
                        ok = false;
                        why = "配额比超出 [1.8, 2.2]: " + std::to_string(ratio);
                    }
                }
            }
        }
        if (ok) {
            // 前 6 块形态（虚拟轮转：A B A B A A）。
            const auto& log = sched.block_log();
            const engine::Qwen4expSchedJobId want[6] = {idA, idB, idA, idB, idA, idA};
            for (int i = 0; i < 6 && ok; ++i) {
                if (log[static_cast<std::size_t>(i)].job != want[i]) {
                    ok = false;
                    why = "前 6 块形态应为 A B A B A A（第 " + std::to_string(i) + " 块不符）";
                }
            }
        }
        if (ok) {
            info = "60 块窗口：A(weight=2)=" + std::to_string(nA) + " 块 / B(weight=1)=" +
                   std::to_string(nB) + " 块（比 " +
                   std::to_string(static_cast<double>(nA) / static_cast<double>(nB)) +
                   ":1；断言 A∈[38,42]、B∈[18,22]）；前 6 块 A B A B A A；"
                   "weight=0 与 weight=65 拒收";
        }
        // 未跑完的 job 留在调度器里：先析构调度器（释放执行器）再释放会话。
    }
    if (tmpOpen) engine::release_qwen4exp_session(fx.pool, &sTmp);
    if (aOpen) engine::release_qwen4exp_session(fx.pool, &sA);
    if (bOpen) engine::release_qwen4exp_session(fx.pool, &sB);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// 验收 3：逐位不变性 —— 三种策略下两会话（A 权重 1/2/2、B 权重 1）的 tokens + step_logits
// 与「独占串行（直通 generate）」逐位一致（J04a 口径）。
void testPolicyBitwiseParity(Fx& fx) {
    const std::string name = "sched_policy_bitwise_parity";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::vector<std::int32_t> pA = {1, 2, 3};
    const std::vector<std::int32_t> pB = {5, 6};
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 6;  // 每会话 6 块

    engine::Qwen4expGenerateResult refA, refB;
    std::uint32_t posA = 0, posB = 0;
    std::vector<std::int32_t> seenA, seenB;
    if (!directRun(fx, sm, pA, eos, maxTok, true, refA, &posA, &seenA, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pB, eos, maxTok, true, refB, &posB, &seenB, {}, why)) ok = false;
    if (ok && (refA.tokens.size() != maxTok || refB.tokens.size() != maxTok)) {
        ok = false;
        why = "串行参照 token 数不符";
    }

    struct PolCase {
        engine::Qwen4expSchedPolicy policy;
        const char* label;
        std::uint32_t wA;
    };
    const PolCase cases[3] = {
        {engine::Qwen4expSchedPolicy::RoundRobin, "rr", 1},
        {engine::Qwen4expSchedPolicy::Weighted, "weighted", 2},
        {engine::Qwen4expSchedPolicy::Aging, "aging", 2},
    };
    std::string detail;
    for (const PolCase& c : cases) {
        if (!ok) break;
        Qwen4expSession sA, sB;
        if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) {
            ok = false;
            break;
        }
        if (!openSess(fx, sm.plan, sm.max_ctx, sB, why)) {
            engine::release_qwen4exp_session(fx.pool, &sA);
            ok = false;
            break;
        }
        engine::Qwen4expSchedJobId idA = 0, idB = 0;
        std::string polWhy;
        {
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                            c.policy);
            if (sched.policy() != c.policy) {
                ok = false;
                why = std::string(c.label) + " 显式策略未生效";
            }
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sA, pA.data(), 3, eos, maxTok, true, &idA, {}, c.wA);
                if (!st.ok()) {
                    ok = false;
                    why = std::string(c.label) + " submit A: " + st.message;
                }
            }
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sB, pB.data(), 2, eos, maxTok, true, &idB, {}, 1);
                if (!st.ok()) {
                    ok = false;
                    why = std::string(c.label) + " submit B: " + st.message;
                }
            }
            if (ok) {
                while (sched.step()) {
                }
                engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
                engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
                const auto* rA = sched.job_result(idA);
                const auto* rB = sched.job_result(idB);
                std::uint64_t bA = 0, bB = 0;
                sched.job_blocks_run(idA, &bA);
                sched.job_blocks_run(idB, &bB);
                if (rA == nullptr || rB == nullptr || !sched.job_state(idA, &stA) ||
                    !sched.job_state(idB, &stB)) {
                    ok = false;
                    why = std::string(c.label) + " job 查询失败";
                } else if (stA != engine::Qwen4expSchedState::Done ||
                           stB != engine::Qwen4expSchedState::Done) {
                    ok = false;
                    why = std::string(c.label) + " 两会话应 Done";
                } else if (bA != maxTok || bB != maxTok || sched.ready_count() != 0) {
                    ok = false;
                    why = std::string(c.label) + " 块数/就绪数不符";
                } else if (!resultsEqual(*rA, refA, polWhy)) {
                    ok = false;
                    why = std::string(c.label) + " A 与串行不逐位: " + polWhy;
                } else if (!resultsEqual(*rB, refB, polWhy)) {
                    ok = false;
                    why = std::string(c.label) + " B 与串行不逐位: " + polWhy;
                } else if (sA.position != posA || sA.tokens_seen != seenA ||
                           sB.position != posB || sB.tokens_seen != seenB) {
                    ok = false;
                    why = std::string(c.label) + " 终态 position/tokens_seen 与串行不同";
                } else {
                    detail += std::string(c.label) + "(" + std::to_string(bA) + "+" +
                              std::to_string(bB) + " 块) ";
                }
            }
            sched.prune(idA);
            sched.prune(idB);
        }
        engine::release_qwen4exp_session(fx.pool, &sA);
        engine::release_qwen4exp_session(fx.pool, &sB);
    }
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    if (ok) {
        info = "rr(A w1)/weighted(A w2)/aging(A w2) 各 12 块：" + detail +
               "；两会话 tokens + step_logits(6×64) 与独占串行逐位 memcmp==0，"
               "终态 position/tokens_seen 一致";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// 验收 2：防饿死 —— 长会话（100 块）+ 短会话轮流（各 3 块，末位 1 块）混合 200 块：
// 短会话最大连续等待 ≤ 写死的界；aging 模式下界收紧（< weighted 的界）。
// 到达模型：长会话先到；短会话轮流（同一时刻只活跃一个短会话，完成即提交下一个）。
void testPolicyAntiStarvation(Fx& fx) {
    const std::string name = "sched_policy_anti_starvation";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 128)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::vector<std::int32_t> pL = {1, 2};
    const std::vector<std::int32_t> pS = {7};
    const std::uint32_t longBlocks = 100;  // 长会话：预填 + 99 decode = 100 块
    const int nShort3 = 33;                // 33 个 3 块短会话 = 99 块
    const std::uint32_t lastShortBlocks = 1;  // 1 个 1 块短会话 = 1 块
    const std::size_t totalBlocks = 200;   // 100 + 99 + 1
    // 写死的界（块；aging 收紧：kBoundAging < kBoundWeighted）。
    const std::uint32_t kBoundRr = 1;
    const std::uint32_t kBoundWeighted = 4;
    const std::uint32_t kBoundAging = 2;
    static_assert(kBoundAging < kBoundWeighted, "aging 界须严格小于 weighted 界");

    // 串行参照（短会话同 prompt 同参数 → 一个 3 块参照复用；1 块短会话一个参照）。
    engine::Qwen4expGenerateResult refL, refS3, refS1;
    std::uint32_t posL = 0, posS3 = 0, posS1 = 0;
    std::vector<std::int32_t> seenL, seenS3, seenS1;
    if (!directRun(fx, sm, pL, eos, longBlocks, true, refL, &posL, &seenL, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pS, eos, 3, true, refS3, &posS3, &seenS3, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pS, eos, 1, true, refS1, &posS1, &seenS1, {}, why)) ok = false;
    if (ok && (refL.tokens.size() != longBlocks || refS3.tokens.size() != 3 ||
               refS1.tokens.size() != 1)) {
        ok = false;
        why = "串行参照 token 数不符";
    }

    struct PolCase {
        engine::Qwen4expSchedPolicy policy;
        const char* label;
        std::uint32_t wL;
        std::uint32_t bound;
    };
    const PolCase cases[3] = {
        {engine::Qwen4expSchedPolicy::RoundRobin, "rr", 1, kBoundRr},
        {engine::Qwen4expSchedPolicy::Weighted, "weighted", 4, kBoundWeighted},
        {engine::Qwen4expSchedPolicy::Aging, "aging", 4, kBoundAging},
    };
    std::string detail;
    for (const PolCase& c : cases) {
        if (!ok) break;
        Qwen4expSession sL;
        if (!openSess(fx, sm.plan, sm.max_ctx, sL, why)) {
            ok = false;
            break;
        }
        Qwen4expSession sS;
        bool sSOpen = false;
        engine::Qwen4expSchedJobId idL = 0, idS = 0;
        std::vector<engine::Qwen4expSchedJobId> shortIds;
        std::uint32_t maxShortWait = 0;
        std::uint32_t maxLongWait = 0;
        std::string polWhy;
        {
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                            c.policy);
            engine::HybridStatus st = sched.submit(sL, pL.data(), 2, eos, longBlocks, true, &idL,
                                                   {}, c.wL);
            if (!st.ok()) {
                ok = false;
                why = std::string(c.label) + " submit L: " + st.message;
            }
            if (ok) {
                if (!openSess(fx, sm.plan, sm.max_ctx, sS, why)) {
                    ok = false;
                } else {
                    sSOpen = true;
                }
            }
            if (ok) {
                st = sched.submit(sS, pS.data(), 1, eos, 3, true, &idS, {}, 1);
                if (!st.ok()) {
                    ok = false;
                    why = std::string(c.label) + " submit S0: " + st.message;
                } else {
                    shortIds.push_back(idS);
                }
            }
            int nextShort = 1;  // 已提交 1 个（S0）；下一个下标 1..nShort3（nShort3 为 1 块尾项）
            int steps = 0;
            while (ok && steps < 1000) {
                if (!sched.step()) break;
                ++steps;
                if (idS == 0) continue;
                engine::Qwen4expSchedState stS = engine::Qwen4expSchedState::Queued;
                if (!sched.job_state(idS, &stS)) continue;
                if (stS == engine::Qwen4expSchedState::Queued) continue;
                // 短会话完成：核对结果与串行逐位一致 → prune + 释放 → 提交下一个。
                const bool isTail = (nextShort - 1) == nShort3;
                const auto* r = sched.job_result(idS);
                if (stS != engine::Qwen4expSchedState::Done || r == nullptr ||
                    !resultsEqual(*r, isTail ? refS1 : refS3, polWhy)) {
                    ok = false;
                    why = std::string(c.label) + " 短会话结果与串行不逐位/未 Done: " + polWhy;
                    break;
                }
                sched.prune(idS);
                engine::release_qwen4exp_session(fx.pool, &sS);
                sSOpen = false;
                idS = 0;
                if (nextShort < nShort3 + 1) {
                    if (!openSess(fx, sm.plan, sm.max_ctx, sS, why)) {
                        ok = false;
                        break;
                    }
                    sSOpen = true;
                    const std::uint32_t blocks =
                        nextShort < nShort3 ? 3u : lastShortBlocks;
                    st = sched.submit(sS, pS.data(), 1, eos, blocks, true, &idS, {}, 1);
                    if (!st.ok()) {
                        ok = false;
                        why = std::string(c.label) + " submit S" + std::to_string(nextShort) +
                              ": " + st.message;
                        break;
                    }
                    shortIds.push_back(idS);
                    ++nextShort;
                }
            }
            if (ok) {
                engine::Qwen4expSchedState stL = engine::Qwen4expSchedState::Queued;
                sched.job_state(idL, &stL);
                const auto* rL = sched.job_result(idL);
                const auto& log = sched.block_log();
                if (log.size() != totalBlocks) {
                    ok = false;
                    why = std::string(c.label) + " 块日志应为 " + std::to_string(totalBlocks) +
                          " 条，实际 " + std::to_string(log.size());
                } else if (stL != engine::Qwen4expSchedState::Done || rL == nullptr) {
                    ok = false;
                    why = std::string(c.label) + " 长会话未 Done";
                } else if (!resultsEqual(*rL, refL, polWhy) || sL.position != posL ||
                           sL.tokens_seen != seenL) {
                    ok = false;
                    why = std::string(c.label) + " 长会话与串行不逐位: " + polWhy;
                } else if (blocksOf(log, idL) != longBlocks) {
                    ok = false;
                    why = std::string(c.label) + " 长会话块数不符";
                } else if (static_cast<int>(shortIds.size()) != nShort3 + 1) {
                    ok = false;
                    why = std::string(c.label) + " 短会话数不符";
                } else {
                    std::size_t shortBlocksTotal = 0;
                    for (std::size_t k = 0; k < shortIds.size() && ok; ++k) {
                        const std::uint32_t expectBlocks =
                            static_cast<int>(k) < nShort3 ? 3u : lastShortBlocks;
                        if (blocksOf(log, shortIds[k]) != expectBlocks) {
                            ok = false;
                            why = std::string(c.label) + " 短会话 " + std::to_string(k) +
                                  " 块数不符";
                            break;
                        }
                        shortBlocksTotal += expectBlocks;
                        std::uint32_t mw = 0;
                        if (!maxConsecutiveWait(log, shortIds[k], &mw)) {
                            ok = false;
                            why = std::string(c.label) + " 短会话无块记录";
                            break;
                        }
                        if (mw > maxShortWait) maxShortWait = mw;
                    }
                    if (ok) {
                        if (shortBlocksTotal + longBlocks != totalBlocks) {
                            ok = false;
                            why = std::string(c.label) + " 块数合计不符";
                        } else if (!maxConsecutiveWait(log, idL, &maxLongWait)) {
                            ok = false;
                            why = std::string(c.label) + " 长会话无块记录";
                        } else if (maxShortWait > c.bound) {
                            ok = false;
                            why = std::string(c.label) + " 短会话最大连续等待 " +
                                  std::to_string(maxShortWait) + " 块 > 界 " +
                                  std::to_string(c.bound);
                        } else if (maxLongWait > c.bound) {
                            ok = false;
                            why = std::string(c.label) + " 长会话最大连续等待 " +
                                  std::to_string(maxLongWait) + " 块 > 界 " +
                                  std::to_string(c.bound);
                        } else {
                            detail += std::string(c.label) + "(wL=" + std::to_string(c.wL) +
                                      "): 短≤" + std::to_string(maxShortWait) + "/界" +
                                      std::to_string(c.bound) + "、长≤" +
                                      std::to_string(maxLongWait) + "；";
                        }
                    }
                }
            }
            sched.prune(idL);
            if (idS != 0) sched.prune(idS);
        }
        if (sSOpen) engine::release_qwen4exp_session(fx.pool, &sS);
        engine::release_qwen4exp_session(fx.pool, &sL);
    }
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    if (ok) {
        info = "200 块（长 100 + 33 短×3 + 1 短×1，短会话轮流到达）：" + detail +
               "aging 界 " + std::to_string(kBoundAging) + " < weighted 界 " +
               std::to_string(kBoundWeighted) + "（收紧）；各会话结果与独占串行逐位一致";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// 验收 4 + TTFT 观测：同模型分批（同模型 3 会话一批；两个合成模型句柄的批次形态与
// 切换计数）+ block_log 的 first_block/wait_blocks（首块排队延迟 = 排队 TTFT 块数口径）。
void testBatchAndTtft(Fx& fx) {
    const std::string name = "sched_policy_batch_and_ttft";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;

    // A. 同模型 3 会话（默认模型句柄 0），rr，各 4 块：A B C A B C A B C A B C 一批。
    if (ok) {
        Qwen4expSession sA, sB, sC;
        bool a = false, b = false, cc = false;
        std::string sub;
        {
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                            engine::Qwen4expSchedPolicy::RoundRobin);
            engine::Qwen4expSchedJobId idA = 0, idB = 0, idC = 0;
            if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
            a = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
            b = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sC, why)) ok = false;
            cc = ok;
            const std::vector<std::int32_t> pA = {1}, pB = {2}, pC = {3};
            if (ok) {
                engine::HybridStatus st = sched.submit(sA, pA.data(), 1, eos, 4, false, &idA);
                if (!st.ok()) { ok = false; why = "A submit: " + st.message; }
            }
            if (ok) {
                engine::HybridStatus st = sched.submit(sB, pB.data(), 1, eos, 4, false, &idB);
                if (!st.ok()) { ok = false; why = "B submit: " + st.message; }
            }
            if (ok) {
                engine::HybridStatus st = sched.submit(sC, pC.data(), 1, eos, 4, false, &idC);
                if (!st.ok()) { ok = false; why = "C submit: " + st.message; }
            }
            if (ok) {
                while (sched.step()) {
                }
                const auto& log = sched.block_log();
                const engine::Qwen4expSchedJobId ids[3] = {idA, idB, idC};
                if (log.size() != 12) {
                    ok = false;
                    why = "A 组块日志应为 12 条，实际 " + std::to_string(log.size());
                } else if (sched.model_switches() != 0) {
                    ok = false;
                    why = "同模型 3 会话 model_switches 应为 0";
                } else {
                    for (std::size_t i = 0; i < log.size() && ok; ++i) {
                        const auto& e = log[i];
                        const bool expectFirst = i < 3;
                        const std::uint32_t expectWait =
                            i == 0 ? 0u : (i == 1 ? 1u : 2u);
                        if (e.job != ids[i % 3] || e.model != 0 ||
                            e.kind != (expectFirst ? engine::Qwen4expBlockKind::PrefillChunk
                                                   : engine::Qwen4expBlockKind::DecodeStep) ||
                            e.first_block != expectFirst || e.wait_blocks != expectWait) {
                            ok = false;
                            why = "A 组块 " + std::to_string(i) + " 形态不符（应 " +
                                  "A B C 轮转、model=0、首块 0/1/2 等待、其后等待 2）";
                        }
                    }
                }
            }
            sched.prune(idA);
            sched.prune(idB);
            sched.prune(idC);
            sub = "A 组：同模型 3 会话 12 块一批（A B C ×4，model 全 0，model_switches=0，"
                  "首块 wait_blocks=0/1/2、其后 2）；";
        }
        if (a) engine::release_qwen4exp_session(fx.pool, &sA);
        if (b) engine::release_qwen4exp_session(fx.pool, &sB);
        if (cc) engine::release_qwen4exp_session(fx.pool, &sC);
        if (ok) info += sub;
    }

    // B. 两个合成模型句柄：A(m0,3) B(m0,2) C(m1,3) D(m1,2)，提交次序 A,C,B,D：
    //    同模型分批 → A B A B A | C D C D C；模型序列 0×5 1×5；model_switches=1。
    if (ok) {
        Qwen4expSession sA, sB, sC, sD;
        bool a = false, b = false, cc = false, d = false;
        {
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                            engine::Qwen4expSchedPolicy::RoundRobin);
            engine::Qwen4expSchedJobId idA = 0, idB = 0, idC = 0, idD = 0;
            if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
            a = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
            b = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sC, why)) ok = false;
            cc = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sD, why)) ok = false;
            d = ok;
            const std::vector<std::int32_t> pA = {1}, pB = {2}, pC = {3}, pD = {4};
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sA, pA.data(), 1, eos, 3, false, &idA, {}, 1, "j04.scheduler", 0);
                if (!st.ok()) { ok = false; why = "A submit: " + st.message; }
            }
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sC, pC.data(), 1, eos, 3, false, &idC, {}, 1, "j04.scheduler", 1);
                if (!st.ok()) { ok = false; why = "C submit: " + st.message; }
            }
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sB, pB.data(), 1, eos, 2, false, &idB, {}, 1, "j04.scheduler", 0);
                if (!st.ok()) { ok = false; why = "B submit: " + st.message; }
            }
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sD, pD.data(), 1, eos, 2, false, &idD, {}, 1, "j04.scheduler", 1);
                if (!st.ok()) { ok = false; why = "D submit: " + st.message; }
            }
            if (ok) {
                while (sched.step()) {
                }
                const auto& log = sched.block_log();
                const engine::Qwen4expSchedJobId wantJob[10] = {idA, idB, idA, idB, idA,
                                                                idC, idD, idC, idD, idC};
                const std::uint32_t wantModel[10] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
                const std::uint32_t wantFirstWait[10] = {0, 1, 1, 1, 1, 5, 6, 1, 1, 1};
                if (log.size() != 10) {
                    ok = false;
                    why = "B 组块日志应为 10 条，实际 " + std::to_string(log.size());
                } else if (sched.model_switches() != 1) {
                    ok = false;
                    why = "B 组 model_switches 应为 1，实际 " +
                          std::to_string(sched.model_switches());
                } else {
                    for (std::size_t i = 0; i < log.size() && ok; ++i) {
                        if (log[i].job != wantJob[i] || log[i].model != wantModel[i] ||
                            log[i].wait_blocks != wantFirstWait[i]) {
                            ok = false;
                            why = "B 组块 " + std::to_string(i) +
                                  " 不符（应 A B A B A | C D C D C；模型 0×5 1×5；"
                                  "wait 0,1,1,1,1,5,6,1,1,1）";
                        }
                    }
                }
                // 批次形态：同模型连续段 = [0×5][1×5]（1 次切换）。
                if (ok) {
                    std::size_t batches = 1;
                    for (std::size_t i = 1; i < log.size(); ++i) {
                        if (log[i].model != log[i - 1].model) ++batches;
                    }
                    if (batches != 2) {
                        ok = false;
                        why = "B 组应 2 个同模型批次（[m0×5][m1×5]），实际 " +
                              std::to_string(batches);
                    }
                }
            }
            sched.prune(idA);
            sched.prune(idB);
            sched.prune(idC);
            sched.prune(idD);
        }
        if (a) engine::release_qwen4exp_session(fx.pool, &sA);
        if (b) engine::release_qwen4exp_session(fx.pool, &sB);
        if (cc) engine::release_qwen4exp_session(fx.pool, &sC);
        if (d) engine::release_qwen4exp_session(fx.pool, &sD);
        if (ok) {
            info += "B 组：m0 会话 A/B 连续 5 块后切 m1 的 C/D 连续 5 块（批次 2、切换 1；"
                    "C/D 首块 wait 5/6）；";
        }
    }

    // B2. 同模型分批 × weighted：A(m0,w2,2 块) C(m1,w1,2 块) B(m0,w1,2 块)：
    //     权重只在同模型批内生效（A B A B），m0 批跑完才切 m1 的 C C（切换 1）。
    if (ok) {
        Qwen4expSession sA, sB, sC;
        bool a = false, b = false, cc = false;
        {
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                            engine::Qwen4expSchedPolicy::Weighted);
            engine::Qwen4expSchedJobId idA = 0, idB = 0, idC = 0;
            if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
            a = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
            b = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sC, why)) ok = false;
            cc = ok;
            const std::vector<std::int32_t> pA = {1}, pB = {2}, pC = {3};
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sA, pA.data(), 1, eos, 2, false, &idA, {}, 2, "j04.scheduler", 0);
                if (st.ok()) {
                    st = sched.submit(sC, pC.data(), 1, eos, 2, false, &idC, {}, 1,
                                      "j04.scheduler", 1);
                }
                if (st.ok()) {
                    st = sched.submit(sB, pB.data(), 1, eos, 2, false, &idB, {}, 1,
                                      "j04.scheduler", 0);
                }
                if (!st.ok()) { ok = false; why = "B2 组 submit: " + st.message; }
            }
            if (ok) {
                while (sched.step()) {
                }
                const auto& log = sched.block_log();
                const engine::Qwen4expSchedJobId wantJob[6] = {idA, idB, idA, idB, idC, idC};
                const std::uint32_t wantModel[6] = {0, 0, 0, 0, 1, 1};
                if (log.size() != 6 || sched.model_switches() != 1) {
                    ok = false;
                    why = "B2 组应 6 块、model_switches=1，实际 " +
                          std::to_string(log.size()) + "/" +
                          std::to_string(sched.model_switches());
                } else {
                    for (std::size_t i = 0; i < log.size() && ok; ++i) {
                        if (log[i].job != wantJob[i] || log[i].model != wantModel[i]) {
                            ok = false;
                            why = "B2 组块 " + std::to_string(i) +
                                  " 不符（weighted+分批应 A B A B | C C，模型 0×4 1×2）";
                        }
                    }
                }
            }
            sched.prune(idA);
            sched.prune(idB);
            sched.prune(idC);
        }
        if (a) engine::release_qwen4exp_session(fx.pool, &sA);
        if (b) engine::release_qwen4exp_session(fx.pool, &sB);
        if (cc) engine::release_qwen4exp_session(fx.pool, &sC);
        if (ok) info += "B2 组：weighted × 分批 → A B A B | C C（切换 1）；";
    }

    // C. 跨模型切回：A(m0,2) C(m1,2) → A A | C C（切换 1）；再提交 B(m0,1) → 切回 m0（切换 2）。
    if (ok) {
        Qwen4expSession sA, sB, sC;
        bool a = false, b = false, cc = false;
        {
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                            engine::Qwen4expSchedPolicy::RoundRobin);
            engine::Qwen4expSchedJobId idA = 0, idB = 0, idC = 0;
            if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
            a = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sC, why)) ok = false;
            cc = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
            b = ok;
            const std::vector<std::int32_t> pA = {1}, pB = {2}, pC = {3};
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sA, pA.data(), 1, eos, 2, false, &idA, {}, 1, "j04.scheduler", 0);
                if (!st.ok()) { ok = false; why = "C 组 A submit: " + st.message; }
            }
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sC, pC.data(), 1, eos, 2, false, &idC, {}, 1, "j04.scheduler", 1);
                if (!st.ok()) { ok = false; why = "C 组 C submit: " + st.message; }
            }
            if (ok) {
                for (int i = 0; i < 4 && ok; ++i) {
                    if (!sched.step()) {
                        ok = false;
                        why = "C 组前 4 步队列提前空";
                    }
                }
                const auto& log = sched.block_log();
                if (ok && (log.size() != 4 || sched.model_switches() != 1 ||
                           log[0].model != 0 || log[1].model != 0 || log[2].model != 1 ||
                           log[3].model != 1)) {
                    ok = false;
                    why = "C 组前 4 块应为 m0 m0 m1 m1、切换 1";
                }
            }
            if (ok) {
                engine::HybridStatus st =
                    sched.submit(sB, pB.data(), 1, eos, 1, false, &idB, {}, 1, "j04.scheduler", 0);
                if (!st.ok()) {
                    ok = false;
                    why = "C 组 B submit: " + st.message;
                } else if (!sched.step()) {
                    ok = false;
                    why = "C 组 B 未执行";
                } else {
                    const auto& log = sched.block_log();
                    if (log.size() != 5 || log[4].job != idB || log[4].model != 0 ||
                        sched.model_switches() != 2) {
                        ok = false;
                        why = "C 组提交 m0 的 B 后应切回 m0（model_switches=2）";
                    }
                }
            }
            sched.prune(idA);
            sched.prune(idB);
            sched.prune(idC);
        }
        if (a) engine::release_qwen4exp_session(fx.pool, &sA);
        if (b) engine::release_qwen4exp_session(fx.pool, &sB);
        if (cc) engine::release_qwen4exp_session(fx.pool, &sC);
        if (ok) info += "C 组：m0 m0 | m1 m1 → 提交 m0 新会话切回（model_switches=2）；";
    }

    // D. 迟到请求的 TTFT 观测：A/B/C（m0，各 4 块）先跑 3 步，再提交 D（m0，1 块）：
    //    D 首块 wait_blocks == 3（排在 3 个就绪会话之后）。
    if (ok) {
        Qwen4expSession sA, sB, sC, sD;
        bool a = false, b = false, cc = false, d = false;
        {
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                            engine::Qwen4expSchedPolicy::RoundRobin);
            engine::Qwen4expSchedJobId idA = 0, idB = 0, idC = 0, idD = 0;
            if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
            a = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
            b = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sC, why)) ok = false;
            cc = ok;
            if (ok && !openSess(fx, sm.plan, sm.max_ctx, sD, why)) ok = false;
            d = ok;
            const std::vector<std::int32_t> pA = {1}, pB = {2}, pC = {3}, pD = {4};
            if (ok) {
                engine::HybridStatus st = sched.submit(sA, pA.data(), 1, eos, 4, false, &idA);
                if (st.ok()) st = sched.submit(sB, pB.data(), 1, eos, 4, false, &idB);
                if (st.ok()) st = sched.submit(sC, pC.data(), 1, eos, 4, false, &idC);
                if (!st.ok()) { ok = false; why = "D 组 submit A/B/C: " + st.message; }
            }
            if (ok) {
                for (int i = 0; i < 3 && ok; ++i) {
                    if (!sched.step()) {
                        ok = false;
                        why = "D 组前 3 步队列提前空";
                    }
                }
            }
            if (ok) {
                engine::HybridStatus st = sched.submit(sD, pD.data(), 1, eos, 1, false, &idD);
                if (!st.ok()) { ok = false; why = "D 组 submit D: " + st.message; }
            }
            if (ok) {
                while (sched.step()) {
                }
                const auto& log = sched.block_log();
                std::uint32_t dFirstWait = 0;
                int dFirstCount = 0;
                std::size_t dBlocks = 0;
                for (const auto& e : log) {
                    if (e.job != idD) continue;
                    ++dBlocks;
                    if (e.first_block) {
                        ++dFirstCount;
                        dFirstWait = e.wait_blocks;
                    }
                }
                if (log.size() != 13) {
                    ok = false;
                    why = "D 组块日志应为 13 条（4+4+4+1），实际 " + std::to_string(log.size());
                } else if (dBlocks != 1 || dFirstCount != 1 || dFirstWait != 3) {
                    ok = false;
                    why = "D 组迟到请求首块 wait_blocks 应为 3（first_block 恰好 1 条），实际 " +
                          std::to_string(dFirstWait);
                }
            }
            sched.prune(idA);
            sched.prune(idB);
            sched.prune(idC);
            sched.prune(idD);
        }
        if (a) engine::release_qwen4exp_session(fx.pool, &sA);
        if (b) engine::release_qwen4exp_session(fx.pool, &sB);
        if (cc) engine::release_qwen4exp_session(fx.pool, &sC);
        if (d) engine::release_qwen4exp_session(fx.pool, &sD);
        if (ok) info += "D 组：迟到提交 D 首块 wait_blocks=3（TTFT 排队块数口径，first_block 标记 1 条）";
    }

    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B10. J04c 预填分块（env QWEN4EXP_PREFILL_CHUNK）：数值不变性 / 块大小边界 /
//      块间切换 / Scratch 池水位 / 取消边界
// ---------------------------------------------------------------------------

// 期望的预填块切分（chunk=0 或 chunk ≥ prompt → 整段一块）。
std::vector<std::uint32_t> expectedChunkSizes(std::uint32_t promptTokens, std::uint32_t chunk) {
    std::vector<std::uint32_t> out;
    if (chunk == 0 || chunk >= promptTokens) {
        out.push_back(promptTokens);
        return out;
    }
    for (std::uint32_t off = 0; off < promptTokens; off += chunk) {
        out.push_back(std::min(chunk, promptTokens - off));
    }
    return out;
}

// 合成 token id 序列（id ∈ [0, 64)，满足合成模型 n_vocab=64）。
std::vector<std::int32_t> makePrompt(std::uint32_t n, int seed) {
    std::vector<std::int32_t> p(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        p[i] = (static_cast<int>(i) * 7 + seed) % 64;
    }
    return p;
}

struct ChunkRun {
    engine::Qwen4expGenerateResult result;
    std::uint32_t position = 0;
    std::vector<std::int32_t> tokens_seen;
    std::vector<engine::Qwen4expSchedBlockLog> log;
    std::uint64_t blocks_run = 0;
    engine::Qwen4expSchedState state = engine::Qwen4expSchedState::Queued;
};

// 单会话调度器运行（chunkEnv = QWEN4EXP_PREFILL_CHUNK 的值，nullptr = 不设；
// paged = QWEN4EXP_PAGED=1）。返回 false 表示 submit/run 失败（why 写原因）。
bool runSchedChunk(Fx& fx, Synth& sm, const std::vector<std::int32_t>& prompt,
                   const char* chunkEnv, bool paged, std::int32_t eos, std::uint32_t max_tokens,
                   bool collect, ChunkRun& out, std::string& why) {
    EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", chunkEnv);
    EnvGuard gp("QWEN4EXP_PAGED", paged ? "1" : nullptr);
    Qwen4expSession s;
    if (!openSess(fx, sm.plan, sm.max_ctx, s, why)) return false;
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    engine::Qwen4expSchedJobId id = 0;
    engine::HybridStatus st = sched.submit(
        s, prompt.data(), static_cast<std::uint32_t>(prompt.size()), eos, max_tokens, collect, &id);
    if (!st.ok()) {
        why = "submit 失败: " + st.message;
        engine::release_qwen4exp_session(fx.pool, &s);
        return false;
    }
    st = sched.run();
    const auto* r = sched.job_result(id);
    if (r == nullptr) {
        why = "job_result 为空";
        engine::release_qwen4exp_session(fx.pool, &s);
        return false;
    }
    out.result = *r;
    out.position = s.position;
    out.tokens_seen = s.tokens_seen;
    out.log = sched.block_log();
    sched.job_blocks_run(id, &out.blocks_run);
    sched.job_state(id, &out.state);
    if (!st.ok()) why = "run 失败: " + st.message;
    sched.prune(id);
    engine::release_qwen4exp_session(fx.pool, &s);
    return st.ok();
}

// 单会话块日志：前 wantChunks.size() 条为期望的预填块序列（kind=PrefillChunk、
// tokens=该块大小），之后全是 DecodeStep(T=1)。
bool checkPrefillChunkLog(const std::vector<engine::Qwen4expSchedBlockLog>& log,
                          const std::vector<std::uint32_t>& wantChunks, std::string& why) {
    if (log.size() < wantChunks.size()) {
        why = "块日志条数 " + std::to_string(log.size()) + " 少于期望预填块数 " +
              std::to_string(wantChunks.size());
        return false;
    }
    for (std::size_t i = 0; i < wantChunks.size(); ++i) {
        if (log[i].kind != engine::Qwen4expBlockKind::PrefillChunk ||
            log[i].tokens != wantChunks[i]) {
            why = "预填块日志第 " + std::to_string(i) + " 条不符（期望 PrefillChunk tokens=" +
                  std::to_string(wantChunks[i]) + "，实际 kind=" + engine::to_string(log[i].kind) +
                  " tokens=" + std::to_string(log[i].tokens) + "）";
            return false;
        }
    }
    for (std::size_t i = wantChunks.size(); i < log.size(); ++i) {
        if (log[i].kind != engine::Qwen4expBlockKind::DecodeStep || log[i].tokens != 1u) {
            why = "预填块之后的块日志第 " + std::to_string(i) + " 条应为 DecodeStep tokens=1";
            return false;
        }
    }
    return true;
}

void testPrefillChunkNumeric(Fx& fx) {
    const std::string name = "sched_prefill_chunk_numeric";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 4;
    const std::vector<std::int32_t> p64 = makePrompt(64, 3);
    const std::vector<std::int32_t> p40 = makePrompt(40, 5);

    // 整块参照（直通 generate，开关关）：T=64 与 T=40。
    engine::Qwen4expGenerateResult ref64, ref40;
    std::uint32_t posRef64 = 0, posRef40 = 0;
    std::vector<std::int32_t> seenRef64, seenRef40;
    if (ok && !directRun(fx, sm, p64, eos, maxTok, true, ref64, &posRef64, &seenRef64, {}, why)) {
        ok = false;
    }
    if (ok && !directRun(fx, sm, p40, eos, maxTok, true, ref40, &posRef40, &seenRef40, {}, why)) {
        ok = false;
    }
    if (ok && (ref64.tokens.size() != maxTok || ref40.tokens.size() != maxTok)) {
        ok = false;
        why = "整块参照 token 数不符";
    }

    struct Case {
        const char* tag;
        const std::vector<std::int32_t>* prompt;
        const engine::Qwen4expGenerateResult* ref;
        std::uint32_t refPos;
        const std::vector<std::int32_t>* refSeen;
        const char* chunkEnv;
        std::uint32_t chunkNum;
    };
    const Case cases[] = {
        {"T=64 chunk=8", &p64, &ref64, posRef64, &seenRef64, "8", 8},
        {"T=64 chunk=16（边界含 32 页边界）", &p64, &ref64, posRef64, &seenRef64, "16", 16},
        {"T=64 chunk=32（边界=32 页边界）", &p64, &ref64, posRef64, &seenRef64, "32", 32},
        {"T=64 chunk=64（整块）", &p64, &ref64, posRef64, &seenRef64, "64", 64},
        {"T=64 chunk=0（J04a 现状）", &p64, &ref64, posRef64, &seenRef64, "0", 0},
        {"T=64 chunk 未设（J04a 现状）", &p64, &ref64, posRef64, &seenRef64, nullptr, 0},
        {"T=40 chunk=16（[16,16,8] 边界含 32）", &p40, &ref40, posRef40, &seenRef40, "16", 16},
        {"T=40 chunk=24（[24,16]）", &p40, &ref40, posRef40, &seenRef40, "24", 24},
        {"T=40 chunk=128（>prompt 退整块）", &p40, &ref40, posRef40, &seenRef40, "128", 128},
        {"T=40 chunk=40（==prompt 一块）", &p40, &ref40, posRef40, &seenRef40, "40", 40},
    };
    for (const Case& c : cases) {
        if (!ok) break;
        ChunkRun got;
        std::string cwhy;
        if (!runSchedChunk(fx, sm, *c.prompt, c.chunkEnv, false, eos, maxTok, true, got, cwhy)) {
            ok = false;
            why = std::string(c.tag) + ": " + cwhy;
            break;
        }
        const std::vector<std::uint32_t> wantChunks =
            expectedChunkSizes(static_cast<std::uint32_t>(c.prompt->size()), c.chunkNum);
        if (got.state != engine::Qwen4expSchedState::Done) {
            ok = false;
            why = std::string(c.tag) + ": 应 Done";
            break;
        }
        if (!resultsEqual(got.result, *c.ref, cwhy)) {
            ok = false;
            why = std::string(c.tag) + ": 与整块不逐位: " + cwhy;
            break;
        }
        if (got.position != c.refPos || got.tokens_seen != *c.refSeen) {
            ok = false;
            why = std::string(c.tag) + ": 终态 position/tokens_seen 与整块不同";
            break;
        }
        if (!checkPrefillChunkLog(got.log, wantChunks, cwhy)) {
            ok = false;
            why = std::string(c.tag) + ": " + cwhy;
            break;
        }
        if (got.blocks_run != wantChunks.size() + (maxTok - 1)) {
            ok = false;
            why = std::string(c.tag) + ": blocks_run=" + std::to_string(got.blocks_run) +
                  " 应 = " + std::to_string(wantChunks.size() + (maxTok - 1));
            break;
        }
    }

    // paged 会话（页 32）× chunk=16：块边界 16/32/48/64 跨页边界 32；与 paged 整块逐位，
    // 也与非 paged 整块逐位（J01：paged == 非 paged）。
    if (ok) {
        engine::Qwen4expGenerateResult refPaged;
        std::uint32_t posRefPaged = 0;
        std::vector<std::int32_t> seenRefPaged;
        std::string cwhy;
        {
            EnvGuard gp("QWEN4EXP_PAGED", "1");
            if (!directRun(fx, sm, p64, eos, maxTok, true, refPaged, &posRefPaged, &seenRefPaged,
                           {}, cwhy)) {
                ok = false;
                why = "paged 整块参照: " + cwhy;
            }
        }
        if (ok && !resultsEqual(refPaged, ref64, cwhy)) {
            ok = false;
            why = "paged 整块与非 paged 整块不逐位: " + cwhy;
        }
        if (ok) {
            ChunkRun got;
            if (!runSchedChunk(fx, sm, p64, "16", true, eos, maxTok, true, got, cwhy)) {
                ok = false;
                why = "paged chunk=16: " + cwhy;
            } else if (!resultsEqual(got.result, refPaged, cwhy) ||
                       got.position != posRefPaged || got.tokens_seen != seenRefPaged) {
                ok = false;
                why = "paged chunk=16 与 paged 整块不逐位: " + cwhy;
            } else {
                const std::vector<std::uint32_t> wantChunks = expectedChunkSizes(64, 16);
                if (!checkPrefillChunkLog(got.log, wantChunks, cwhy)) {
                    ok = false;
                    why = "paged chunk=16: " + cwhy;
                }
            }
        }
    }

    // 端到端开关：QWEN4EXP_SCHEDULER=1 + QWEN4EXP_PREFILL_CHUNK=16 走 generate_qwen4exp
    // → 与 SCHEDULER=0 直通整块逐位。
    if (ok) {
        engine::Qwen4expGenerateResult gen;
        std::uint32_t genPos = 0;
        std::vector<std::int32_t> genSeen;
        engine::HybridStatus genSt;
        std::string cwhy;
        {
            EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
            if (!generateOnce(fx, sm, "1", p64, eos, maxTok, true, {}, gen, &genPos, &genSeen,
                              &genSt)) {
                ok = false;
                why = "SCHEDULER=1+PREFILL_CHUNK=16 generate 失败: " + genSt.message;
            }
        }
        if (ok && (!resultsEqual(gen, ref64, cwhy) || genPos != posRef64 ||
                   genSeen != seenRef64)) {
            ok = false;
            why = "SCHEDULER=1+PREFILL_CHUNK=16 与直通不逐位: " + cwhy;
        }
    }

    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    if (ok) {
        info = "T=64 切 8(×8)/16(×4)/32(×2)/64(×1) 块 + T=40 切 16([16,16,8] 边界 32)/24([24,16]) "
               "+ chunk>prompt 退整块 + chunk=0/未设（J04a）+ paged(页 32)×chunk16 跨页边界："
               "tokens + step_logits(4×64) + 终态 position/tokens_seen 与整块逐位 memcmp==0；"
               "SCHEDULER=1+PREFILL_CHUNK=16 端到端逐位一致";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

void testPrefillChunkBoundaries(Fx& fx) {
    const std::string name = "sched_prefill_chunk_boundaries";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 128)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 3;
    const std::vector<std::int32_t> p16 = makePrompt(16, 9);

    engine::Qwen4expGenerateResult ref16;
    std::uint32_t posRef16 = 0;
    std::vector<std::int32_t> seenRef16;
    if (!directRun(fx, sm, p16, eos, maxTok, true, ref16, &posRef16, &seenRef16, {}, why)) {
        report(name, false, "整块参照: " + why);
        engine::release_qwen4exp_weights(fx.pool, &sm.weights);
        return;
    }

    struct Case {
        const char* chunkEnv;
        std::uint32_t chunkNum;
    };
    const Case cases[] = {{"4", 4},     {"8", 8},    {"12", 12},   {"16", 16},
                          {"24", 24},   {"32", 32},  {"64", 64},   {"128", 128},
                          {"0", 0},     {nullptr, 0}};
    for (const Case& c : cases) {
        if (!ok) break;
        ChunkRun got;
        std::string cwhy;
        if (!runSchedChunk(fx, sm, p16, c.chunkEnv, false, eos, maxTok, true, got, cwhy)) {
            ok = false;
            why = std::string("chunk=") + (c.chunkEnv != nullptr ? c.chunkEnv : "<unset>") + ": " +
                  cwhy;
            break;
        }
        const std::vector<std::uint32_t> wantChunks = expectedChunkSizes(16, c.chunkNum);
        if (!resultsEqual(got.result, ref16, cwhy) || got.position != posRef16 ||
            got.tokens_seen != seenRef16) {
            ok = false;
            why = std::string("chunk=") + (c.chunkEnv != nullptr ? c.chunkEnv : "<unset>") +
                  ": 与整块不逐位: " + cwhy;
            break;
        }
        if (!checkPrefillChunkLog(got.log, wantChunks, cwhy)) {
            ok = false;
            why = std::string("chunk=") + (c.chunkEnv != nullptr ? c.chunkEnv : "<unset>") +
                  ": " + cwhy;
            break;
        }
        if (got.blocks_run != wantChunks.size() + (maxTok - 1)) {
            ok = false;
            why = std::string("chunk=") + (c.chunkEnv != nullptr ? c.chunkEnv : "<unset>") +
                  ": blocks_run 不符";
            break;
        }
    }

    // 非法 chunk：submit 拒收（InvalidArgument，object=QWEN4EXP_PREFILL_CHUNK），
    // 不建 job、不入队、不分配执行器（池水位不变）、会话不动。
    Qwen4expSession sErr;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sErr, why)) ok = false;
    const std::uint64_t liveWithSess = fx.pool.stats().liveBytes;
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    const char* badValues[] = {"1", "2", "3", "5", "6", "7", "10", "-4",
                               "+8", " 8", "8 ", "abc", "4.0", "4294967296"};
    for (const char* bad : badValues) {
        if (!ok) break;
        EnvGuard g("QWEN4EXP_PREFILL_CHUNK", bad);
        engine::Qwen4expSchedJobId id = 12345;
        engine::HybridStatus st = sched.submit(sErr, p16.data(), 16u, eos, maxTok, true, &id);
        if (st.code != engine::HybridCode::InvalidArgument ||
            st.object != "QWEN4EXP_PREFILL_CHUNK") {
            ok = false;
            why = std::string("非法 chunk=\"") + bad + "\" 应 InvalidArgument（object="
                  "QWEN4EXP_PREFILL_CHUNK），实际 code=" +
                  std::string(engine::to_string(st.code)) + " object=" + st.object;
            break;
        }
        if (id != 0 || sched.ready_count() != 0) {
            ok = false;
            why = std::string("非法 chunk=\"") + bad + "\" 不应建 job/入队";
            break;
        }
        if (fx.pool.stats().liveBytes != liveWithSess) {
            ok = false;
            why = std::string("非法 chunk=\"") + bad + "\" 不应分配执行器（池水位变了）";
            break;
        }
        if (sErr.position != 0 || !sErr.tokens_seen.empty()) {
            ok = false;
            why = std::string("非法 chunk=\"") + bad + "\" 不应改动会话";
            break;
        }
    }
    engine::release_qwen4exp_session(fx.pool, &sErr);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    if (ok) {
        info = "T=16：chunk=4→[4×4]、8→[8,8]、12→[12,4]、16→[16]、24/32/64/128→[16]（>prompt "
               "退整块）、0/未设→[16]；全部与整块逐位一致；非法 1/2/3/5/6/7/10/-4/+8/\" 8\"/"
               "\"8 \"/abc/4.0/4294967296 → InvalidArgument 且不建 job、不入队、不分配执行器"
               "（池水位不变）、会话不动";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

void testPrefillChunkInterleave(Fx& fx) {
    const std::string name = "sched_prefill_chunk_interleave";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 4;
    const std::vector<std::int32_t> pA = makePrompt(64, 11);
    const std::vector<std::int32_t> pB = {5, 6, 7};

    // 参照：各自独占整块串行（直通 generate，chunk 未设）。
    engine::Qwen4expGenerateResult refA, refB;
    std::uint32_t posRefA = 0, posRefB = 0;
    std::vector<std::int32_t> seenRefA, seenRefB;
    if (ok && !directRun(fx, sm, pA, eos, maxTok, true, refA, &posRefA, &seenRefA, {}, why)) {
        ok = false;
    }
    if (ok && !directRun(fx, sm, pB, eos, maxTok, true, refB, &posRefB, &seenRefB, {}, why)) {
        ok = false;
    }

    EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    Qwen4expSession sA, sB;
    engine::Qwen4expSchedJobId idA = 0, idB = 0;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sA, why)) ok = false;
    if (ok && !openSess(fx, sm.plan, sm.max_ctx, sB, why)) ok = false;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), 64u, eos, maxTok, true, &idA);
        if (!st.ok()) {
            ok = false;
            why = "submit A 失败: " + st.message;
        }
    }
    if (ok) {
        engine::HybridStatus st = sched.submit(sB, pB.data(), 3u, eos, maxTok, true, &idB);
        if (!st.ok()) {
            ok = false;
            why = "submit B 失败: " + st.message;
        }
    }
    int steps = 0;
    if (ok) {
        while (sched.step()) ++steps;
    }

    struct Want {
        bool isA;
        engine::Qwen4expBlockKind kind;
        std::uint32_t tokens;
    };
    const Want want[11] = {
        {true, engine::Qwen4expBlockKind::PrefillChunk, 16},
        {false, engine::Qwen4expBlockKind::PrefillChunk, 3},
        {true, engine::Qwen4expBlockKind::PrefillChunk, 16},
        {false, engine::Qwen4expBlockKind::DecodeStep, 1},
        {true, engine::Qwen4expBlockKind::PrefillChunk, 16},
        {false, engine::Qwen4expBlockKind::DecodeStep, 1},
        {true, engine::Qwen4expBlockKind::PrefillChunk, 16},
        {false, engine::Qwen4expBlockKind::DecodeStep, 1},
        {true, engine::Qwen4expBlockKind::DecodeStep, 1},
        {true, engine::Qwen4expBlockKind::DecodeStep, 1},
        {true, engine::Qwen4expBlockKind::DecodeStep, 1},
    };
    if (ok) {
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        if (rA == nullptr || rB == nullptr || !sched.job_state(idA, &stA) ||
            !sched.job_state(idB, &stB)) {
            ok = false;
            why = "job 查询失败";
        } else if (steps != 11) {
            ok = false;
            why = "step 次数应为 11（A 4 预填 + 3 decode，B 1 预填 + 3 decode），实际 " +
                  std::to_string(steps);
        } else if (stA != engine::Qwen4expSchedState::Done || stB != engine::Qwen4expSchedState::Done) {
            ok = false;
            why = "A/B 应 Done";
        } else if (!resultsEqual(*rA, refA, why)) {
            ok = false;
            why = "A 与无插值整块串行不逐位: " + why;
        } else if (!resultsEqual(*rB, refB, why)) {
            ok = false;
            why = "B 与串行不逐位: " + why;
        } else if (sA.position != posRefA || sA.tokens_seen != seenRefA ||
                   sB.position != posRefB || sB.tokens_seen != seenRefB) {
            ok = false;
            why = "A/B 终态 position/tokens_seen 与串行不同";
        } else {
            const auto& log = sched.block_log();
            if (log.size() != 11) {
                ok = false;
                why = "块日志条数应为 11，实际 " + std::to_string(log.size());
            } else {
                for (int i = 0; i < 11 && ok; ++i) {
                    const engine::Qwen4expSchedJobId wantJob = want[i].isA ? idA : idB;
                    if (log[static_cast<std::size_t>(i)].job != wantJob ||
                        log[static_cast<std::size_t>(i)].kind != want[i].kind ||
                        log[static_cast<std::size_t>(i)].tokens != want[i].tokens) {
                        ok = false;
                        why = "块序第 " + std::to_string(i) + " 条不符（应 A P16/B P3 交替插入 B 的 "
                              "decode 块）";
                    }
                }
                // 时序：单线程顺序执行 → 相邻块不重叠（start 单调、start[i]+elapsed[i] ≤
                // start[i+1]）、每块耗时 > 0。
                for (int i = 0; i < 11 && ok; ++i) {
                    if (log[static_cast<std::size_t>(i)].elapsed_ns == 0) {
                        ok = false;
                        why = "块 " + std::to_string(i) + " elapsed_ns 应为正（时序记录）";
                    }
                }
                for (int i = 1; i < 11 && ok; ++i) {
                    const auto& prev = log[static_cast<std::size_t>(i - 1)];
                    const auto& cur = log[static_cast<std::size_t>(i)];
                    if (cur.start_ns < prev.start_ns + prev.elapsed_ns) {
                        ok = false;
                        why = "块时序不单调（第 " + std::to_string(i) + " 块 start 早于上一块结束）";
                    }
                }
                // 观测：B 的预填块在 A 第 1 块之后、A 第 2 块之前完成（B 首 token 不必等
                // A 整段 4 块预填）；B 的首个 decode 块插在 A 第 2 块之后、第 3 块之前。
                if (ok) {
                    int bPrefillDoneBeforeAChunk2 = 0;
                    int aPrefillBeforeFirstBDecode = 0;
                    int firstBDecodeIdx = -1;
                    for (int i = 0; i < 11; ++i) {
                        const auto& e = log[static_cast<std::size_t>(i)];
                        if (e.job == idB && e.kind == engine::Qwen4expBlockKind::PrefillChunk &&
                            i < 2) {
                            ++bPrefillDoneBeforeAChunk2;
                        }
                        if (e.job == idB && e.kind == engine::Qwen4expBlockKind::DecodeStep &&
                            firstBDecodeIdx < 0) {
                            firstBDecodeIdx = i;
                        }
                        if (e.job == idA && e.kind == engine::Qwen4expBlockKind::PrefillChunk &&
                            firstBDecodeIdx < 0) {
                            ++aPrefillBeforeFirstBDecode;
                        }
                    }
                    if (bPrefillDoneBeforeAChunk2 != 1) {
                        ok = false;
                        why = "B 预填块应在 A 第 1 块之后、A 第 2 块之前完成";
                    } else if (firstBDecodeIdx != 3 || aPrefillBeforeFirstBDecode != 2) {
                        ok = false;
                        why = "B 首个 decode 块应插在 A 第 2/4 预填块之后（实际 idx=" +
                              std::to_string(firstBDecodeIdx) + " A 预填块数=" +
                              std::to_string(aPrefillBeforeFirstBDecode) + "）";
                    } else {
                        char buf[512];
                        auto ms = [](std::uint64_t ns) { return static_cast<double>(ns) / 1e6; };
                        const auto& a1 = log[0];
                        const auto& bP = log[1];
                        const auto& bD = log[3];
                        double aPrefillMs = 0.0;
                        for (int i = 0; i < 11; ++i) {
                            const auto& e = log[static_cast<std::size_t>(i)];
                            if (e.job == idA && e.kind == engine::Qwen4expBlockKind::PrefillChunk) {
                                aPrefillMs += ms(e.elapsed_ns);
                            }
                        }
                        std::snprintf(buf, sizeof(buf),
                                      "A 4×P16 与 B P3/D×3 交替：块序 A P16,B P3,A P16,B D,A P16,"
                                      "B D,A P16,B D,A D×3（11 块）；时序观测：A 预填总耗时 %.3f ms"
                                      "（首块 %.3f ms），B 预填块 %.3f ms 在 A 第 1 块后完成（B 首 "
                                      "token 不等 A 整段预填）；B 首个 decode 块 %.3f ms 插在 A 第 "
                                      "2/4 预填块之后（B 4 token 完成时 A 尚有 2 个预填块未跑）；"
                                      "A 终态与无插值整块逐位一致、B 与串行逐位一致",
                                      aPrefillMs, ms(a1.elapsed_ns), ms(bP.elapsed_ns),
                                      ms(bD.elapsed_ns));
                        info = buf;
                    }
                }
            }
        }
    }
    sched.prune(idA);
    sched.prune(idB);
    engine::release_qwen4exp_session(fx.pool, &sA);
    engine::release_qwen4exp_session(fx.pool, &sB);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

void testPrefillChunkScratchPool(Fx& fx) {
    const std::string name = "sched_prefill_chunk_scratch";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 256)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const auto& hp = sm.plan.hparams();
    const std::uint32_t vocab = static_cast<std::uint32_t>(hp.n_vocab);
    const std::uint64_t hcDim = static_cast<std::uint64_t>(hp.hc) * hp.n_embd;
    const std::uint64_t align =
        fx.device.usableAlignment() > 0 ? fx.device.usableAlignment() : 1;
    auto aligned = [align](std::uint64_t b) { return ((b + align - 1) / align) * align; };
    auto footprint = [&](std::uint32_t cap) {
        return 2 * aligned(static_cast<std::uint64_t>(cap) * hcDim * sizeof(float)) +
               aligned(static_cast<std::uint64_t>(cap) * vocab * sizeof(float));
    };
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 3;
    const std::vector<std::int32_t> p64 = makePrompt(64, 13);

    // 1) 分块 chunk=16：执行器容量 = 16（logits [16,64]），不是 prompt_tokens=64。
    {
        EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
        Qwen4expSession s;
        if (!openSess(fx, sm.plan, sm.max_ctx, s, why)) {
            report(name, false, why);
            engine::release_qwen4exp_weights(fx.pool, &sm.weights);
            return;
        }
        const std::uint64_t liveSess = fx.pool.stats().liveBytes;
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
        engine::Qwen4expSchedJobId id = 0;
        engine::HybridStatus st = sched.submit(s, p64.data(), 64u, eos, maxTok, true, &id);
        const std::uint64_t liveSubmit = fx.pool.stats().liveBytes;
        if (!st.ok()) {
            ok = false;
            why = "submit(chunk=16) 失败: " + st.message;
        } else if (liveSubmit != liveSess + footprint(16)) {
            ok = false;
            why = "chunk=16 提交后池水位应只多 2×res(16×hc)+logits(16×vocab)（容量=块大小 16，"
                  "不是 prompt_tokens=64）；实际多 " +
                  std::to_string(liveSubmit - liveSess) + "，期望 " + std::to_string(footprint(16));
        }
        int nsteps = 0;
        while (ok) {
            const std::uint64_t before = fx.pool.stats().liveBytes;
            if (!sched.step()) break;
            ++nsteps;
            const std::uint64_t after = fx.pool.stats().liveBytes;
            if (after != before || after != liveSubmit) {
                ok = false;
                why = "分块预填第 " + std::to_string(nsteps) +
                      " 块执行前后池水位变化（执行器 Scratch 应跨块保持、块间不分配不释放）";
            }
        }
        if (ok && nsteps != 4 + (maxTok - 1)) {
            ok = false;
            why = "块数应为 4 预填 + 2 decode = 6，实际 " + std::to_string(nsteps);
        }
        if (ok && fx.pool.stats().liveBytes != liveSubmit) {
            ok = false;
            why = "全部块跑完后池水位应仍等于提交后水位（无泄漏）";
        }
        if (ok && !sched.prune(id)) {
            ok = false;
            why = "Done 的 job 应可 prune";
        }
        if (ok && fx.pool.stats().liveBytes != liveSess) {
            ok = false;
            why = "prune 后执行器 Scratch 应归还池（回会话基线）";
        }
        engine::release_qwen4exp_session(fx.pool, &s);
        if (ok && fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "释放会话后池 liveBytes 未回基线";
        }
    }

    // 2) chunk=0（J04a 现状）：执行器容量 = prompt_tokens = 64。
    if (ok) {
        EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", nullptr);
        Qwen4expSession s;
        if (!openSess(fx, sm.plan, sm.max_ctx, s, why)) {
            ok = false;
        } else {
            const std::uint64_t liveSess = fx.pool.stats().liveBytes;
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
            engine::Qwen4expSchedJobId id = 0;
            engine::HybridStatus st = sched.submit(s, p64.data(), 64u, eos, maxTok, true, &id);
            const std::uint64_t liveSubmit = fx.pool.stats().liveBytes;
            if (!st.ok()) {
                ok = false;
                why = "submit(chunk=0) 失败: " + st.message;
            } else if (liveSubmit != liveSess + footprint(64)) {
                ok = false;
                why = "chunk=0 提交后池水位应 = 会话 + 2×res(64×hc)+logits(64×vocab)（J04a 不变）";
            }
            int nsteps = 0;
            while (ok) {
                if (!sched.step()) break;
                ++nsteps;
                if (fx.pool.stats().liveBytes != liveSubmit) {
                    ok = false;
                    why = "chunk=0 块执行前后池水位变化";
                }
            }
            if (ok && nsteps != 1 + (maxTok - 1)) {
                ok = false;
                why = "chunk=0 块数应为 1 预填 + 2 decode = 3，实际 " + std::to_string(nsteps);
            }
            if (ok && !sched.prune(id)) {
                ok = false;
                why = "chunk=0 Done job 应可 prune";
            }
            if (ok && fx.pool.stats().liveBytes != liveSess) {
                ok = false;
                why = "chunk=0 prune 后池水位应回会话基线";
            }
            engine::release_qwen4exp_session(fx.pool, &s);
            if (ok && fx.pool.stats().liveBytes != baseLive) {
                ok = false;
                why = "chunk=0 释放会话后池 liveBytes 未回基线";
            }
        }
    }
    if (ok) {
        info = "chunk=16：提交后池水位 = 会话 + 2×res(16×hc=" + std::to_string(hcDim) +
               ")+logits(16×" + std::to_string(vocab) + ") = " + std::to_string(footprint(16)) +
               " B（容量=块大小，不是 prompt_tokens）；6 块执行期间每步水位不变（0 分配/0 释放）；"
               "prune 归还回会话基线；chunk=0 容量=prompt_tokens=64（" + std::to_string(footprint(64)) +
               " B，J04a 不变）；释放会话后回基线";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

void testPrefillChunkCancel(Fx& fx) {
    const std::string name = "sched_prefill_chunk_cancel";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 256)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 4;
    const std::vector<std::int32_t> pA = makePrompt(64, 17);
    const std::vector<std::int32_t> pB = {9, 10, 11};

    engine::Qwen4expGenerateResult refB;
    std::uint32_t posRefB = 0;
    std::vector<std::int32_t> seenRefB;
    if (!directRun(fx, sm, pB, eos, maxTok, true, refB, &posRefB, &seenRefB, {}, why)) {
        report(name, false, "B 参照: " + why);
        engine::release_qwen4exp_weights(fx.pool, &sm.weights);
        return;
    }

    // chunk=16，A 的 should_cancel 第 N 次命中（N=1/2）：取消在块边界生效——
    // position = N×16（已追加 prompt 前缀）、tokens_seen = prompt 前缀、tokens 空；
    // 同批 B 不受扰且与串行逐位一致。
    for (int cancelAt = 1; cancelAt <= 2 && ok; ++cancelAt) {
        EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
        Qwen4expSession sA, sB;
        if (!openSess(fx, sm.plan, sm.max_ctx, sA, why) ||
            !openSess(fx, sm.plan, sm.max_ctx, sB, why)) {
            ok = false;
            break;
        }
        int calls = 0;
        auto shouldCancel = [&calls, cancelAt]() {
            ++calls;
            return calls >= cancelAt;
        };
        engine::Qwen4expSchedJobId idA = 0, idB = 0;
        engine::HybridStatus st = sched.submit(sA, pA.data(), 64u, eos, maxTok, true, &idA,
                                               shouldCancel);
        if (!st.ok()) {
            ok = false;
            why = "submit A: " + st.message;
        }
        if (ok) {
            st = sched.submit(sB, pB.data(), 3u, eos, maxTok, true, &idB);
            if (!st.ok()) {
                ok = false;
                why = "submit B: " + st.message;
            }
        }
        if (ok) {
            while (sched.step()) {
            }
        }
        if (ok) {
            const auto* rA = sched.job_result(idA);
            const auto* rB = sched.job_result(idB);
            engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
            engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
            sched.job_state(idA, &stA);
            sched.job_state(idB, &stB);
            std::uint64_t bA = 0;
            sched.job_blocks_run(idA, &bA);
            const std::uint32_t appended = static_cast<std::uint32_t>(16 * cancelAt);
            std::vector<std::int32_t> wantSeen(pA.begin(), pA.begin() + appended);
            std::string cwhy;
            if (rA == nullptr || rB == nullptr) {
                ok = false;
                why = "job 查询失败";
            } else if (stA != engine::Qwen4expSchedState::Cancelled || !rA->cancelled ||
                       rA->finish_reason != "cancelled") {
                ok = false;
                why = "A 应 Cancelled/finish=cancelled（第 " + std::to_string(cancelAt) + " 次命中）";
            } else if (!rA->tokens.empty() || !rA->step_logits.empty()) {
                ok = false;
                why = "A 取消后不应产出 token/step_logits";
            } else if (bA != static_cast<std::uint64_t>(cancelAt)) {
                ok = false;
                why = "A blocks_run 应 = " + std::to_string(cancelAt) + "，实际 " +
                      std::to_string(bA);
            } else if (sA.position != appended || sA.tokens_seen != wantSeen) {
                ok = false;
                why = "A 终态应 position=" + std::to_string(appended) +
                      "、tokens_seen=prompt 前缀 " + std::to_string(appended) +
                      "（取消在块边界生效、剩余 prompt 块不追加）；实际 position=" +
                      std::to_string(sA.position);
            } else if (stB != engine::Qwen4expSchedState::Done ||
                       !resultsEqual(*rB, refB, cwhy) || sB.position != posRefB ||
                       sB.tokens_seen != seenRefB) {
                ok = false;
                why = "A 预填中途取消后 B 应与串行逐位一致且 Done: " + cwhy;
            } else if (calls != cancelAt) {
                ok = false;
                why = "A 的 should_cancel 调用次数应 = " + std::to_string(cancelAt) + "（取消后不再"
                      "调块），实际 " + std::to_string(calls);
            }
        }
        sched.prune(idA);
        sched.prune(idB);
        engine::release_qwen4exp_session(fx.pool, &sA);
        engine::release_qwen4exp_session(fx.pool, &sB);
        if (ok && fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "释放后池 liveBytes 未回基线";
        }
    }

    // chunk=0（J04a 口径）：第 1 次命中 = 整段预填跑完后停（position=prompt=64）。
    if (ok) {
        EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", nullptr);
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
        Qwen4expSession sA;
        if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) {
            ok = false;
        } else {
            int calls = 0;
            auto shouldCancel = [&calls]() {
                ++calls;
                return calls >= 1;
            };
            engine::Qwen4expSchedJobId idA = 0;
            engine::HybridStatus st = sched.submit(sA, pA.data(), 64u, eos, maxTok, true, &idA,
                                                   shouldCancel);
            if (!st.ok()) {
                ok = false;
                why = "chunk=0 submit A: " + st.message;
            } else {
                while (sched.step()) {
                }
                const auto* rA = sched.job_result(idA);
                std::uint64_t bA = 0;
                sched.job_blocks_run(idA, &bA);
                if (rA == nullptr || !rA->cancelled || rA->finish_reason != "cancelled" ||
                    !rA->tokens.empty()) {
                    ok = false;
                    why = "chunk=0 第 1 次命中应整段预填后取消";
                } else if (sA.position != 64 || sA.tokens_seen != pA || bA != 1) {
                    ok = false;
                    why = "chunk=0 取消终态应 position=prompt=64、tokens_seen=整段 prompt、1 块";
                }
            }
            sched.prune(idA);
            engine::release_qwen4exp_session(fx.pool, &sA);
        }
        if (ok && fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "chunk=0 释放后池 liveBytes 未回基线";
        }
    }
    if (ok) {
        info = "chunk=16：should_cancel 第 1/2 次命中 → A Cancelled、tokens/step_logits 空、"
               "position=16/32、tokens_seen=prompt 前缀、blocks_run=1/2（剩余 prompt 块不追加）；"
               "同批 B 与串行逐位一致且 Done；chunk=0 第 1 次命中 → position=prompt=64（J04a 口径）";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// E. J04bc 组合用例：J04b 策略 × J04c 分块预填（找茬 J04bc B1/B2 补测）
// ---------------------------------------------------------------------------

struct SimBlock {
    char job = 0;  // 'A' / 'B'
    engine::Qwen4expBlockKind kind = engine::Qwen4expBlockKind::PrefillChunk;
    std::uint32_t tokens = 0;
    std::uint32_t wait = 0;
    bool first = false;
};

// 合并后口径的独立模拟（不是被测代码）：把「策略 × 分块」的选块、pass 记账与等待
// 计数写死进断言。口径（与 qwen4exp_scheduler.hpp 的「组合口径」一致）：
//   - 选块：rr = 就绪队列 FIFO；weighted = pass 最小者（相同按入队序号）；
//     aging = pass 最小者（相同先比等待块数大者，再比入队序号）。
//   - wait_blocks = 出队时逻辑时钟（已执行块数）− 入队时刻；首块 = 入队后到出队前的块数。
//   - 记账（每块成功后）：weighted/aging 的 pass += (1<<20) / (weight × (aging ? 1+wait : 1))，
//     整数除法至少 1；中间预填块同样记账（pass 累计保留、不重置）。
//   - 回队：ready_since = 当前逻辑时钟（已含本块）、入队序号自增；下一块 wait 从 0 重新计。
//   - 块生成：预填块 n = min(chunk, 剩余 prompt)（chunk=0 → 整段）；末块产出 1 token；
//     decode 块每块产出 1 token；tokens 达到 max_tokens 即结束。
std::vector<SimBlock> simulatePolicyChunk(engine::Qwen4expSchedPolicy policy, std::uint32_t wA,
                                          std::uint32_t wB, std::uint32_t promptA,
                                          std::uint32_t promptB, std::uint32_t chunk,
                                          std::uint32_t maxA, std::uint32_t maxB,
                                          std::size_t maxSteps) {
    struct J {
        std::uint32_t weight = 1;
        std::uint32_t prompt = 0;
        std::uint32_t max = 0;
        std::uint64_t pass = 0;
        std::uint64_t ready_since = 0;
        std::uint64_t seq = 0;
        std::uint32_t off = 0;
        std::uint32_t tokens = 0;
        bool first = true;
    };
    J a;
    a.weight = wA;
    a.prompt = promptA;
    a.max = maxA;
    J b;
    b.weight = wB;
    b.prompt = promptB;
    b.max = maxB;
    b.seq = 1;
    std::vector<J*> ready = {&a, &b};
    std::uint64_t clock = 0;
    std::uint64_t nextSeq = 2;
    constexpr std::uint64_t kUnit = 1ull << 20;
    std::vector<SimBlock> out;
    while (!ready.empty() && out.size() < maxSteps) {
        J* chosen = nullptr;
        if (policy == engine::Qwen4expSchedPolicy::RoundRobin) {
            chosen = ready.front();
        } else {
            for (J* j : ready) {
                if (chosen == nullptr) {
                    chosen = j;
                    continue;
                }
                if (j->pass != chosen->pass) {
                    if (j->pass < chosen->pass) chosen = j;
                    continue;
                }
                if (policy == engine::Qwen4expSchedPolicy::Aging) {
                    const std::uint64_t wj = clock - j->ready_since;
                    const std::uint64_t wc = clock - chosen->ready_since;
                    if (wj != wc) {
                        if (wj > wc) chosen = j;
                        continue;
                    }
                }
                if (j->seq < chosen->seq) chosen = j;
            }
        }
        ready.erase(std::find(ready.begin(), ready.end(), chosen));
        J& j = *chosen;
        SimBlock blk;
        blk.job = (&j == &a) ? 'A' : 'B';
        blk.wait = static_cast<std::uint32_t>(clock - j.ready_since);
        blk.first = j.first;
        j.first = false;
        ++clock;
        const bool prefill = j.off < j.prompt;
        if (prefill) {
            blk.kind = engine::Qwen4expBlockKind::PrefillChunk;
            const std::uint32_t rem = j.prompt - j.off;
            blk.tokens = (chunk != 0 && chunk < rem) ? chunk : rem;
            j.off += blk.tokens;
        } else {
            blk.kind = engine::Qwen4expBlockKind::DecodeStep;
            blk.tokens = 1;
        }
        if (policy != engine::Qwen4expSchedPolicy::RoundRobin) {
            const std::uint64_t age =
                policy == engine::Qwen4expSchedPolicy::Aging ? (blk.wait + 1) : 1;
            const std::uint64_t eff = static_cast<std::uint64_t>(j.weight) * age;
            const std::uint64_t inc = kUnit / eff;
            j.pass += inc > 0 ? inc : 1;
        }
        out.push_back(blk);
        if (!(prefill && j.off < j.prompt)) {
            ++j.tokens;
            if (j.tokens >= j.max) continue;
        }
        j.ready_since = clock;
        j.seq = nextSeq++;
        ready.push_back(&j);
    }
    return out;
}

bool logMatchesSim(const std::vector<engine::Qwen4expSchedBlockLog>& log,
                   const std::vector<SimBlock>& sim, engine::Qwen4expSchedJobId idA,
                   engine::Qwen4expSchedJobId idB, std::string& why) {
    if (log.size() != sim.size()) {
        why = "块日志 " + std::to_string(log.size()) + " 条 ≠ 口径模拟 " +
              std::to_string(sim.size()) + " 条";
        return false;
    }
    for (std::size_t i = 0; i < log.size(); ++i) {
        const auto& e = log[i];
        const auto& s = sim[i];
        const auto wantJob = s.job == 'A' ? idA : idB;
        if (e.job != wantJob || e.kind != s.kind || e.tokens != s.tokens ||
            e.wait_blocks != s.wait || e.first_block != s.first || e.model != 0) {
            std::ostringstream os;
            os << "块 " << i << " 与口径模拟不符（实际 job=" << e.job << " "
               << engine::to_string(e.kind) << " tokens=" << e.tokens
               << " wait=" << e.wait_blocks << " first=" << e.first_block
               << "；期望 job=" << wantJob << " " << engine::to_string(s.kind)
               << " tokens=" << s.tokens << " wait=" << s.wait << " first=" << s.first << "）";
            why = os.str();
            return false;
        }
    }
    return true;
}

// B1 ①：策略 × 分块 6 格矩阵（rr/weighted/aging × chunk 0/16）。每格：
// A 长 prompt 64（chunk=16 → 4 预填块）+ B 短会话 prompt 3（decode 插在 A 的预填块之间）；
// 断言 A/B 的 tokens + step_logits + 终态 position/tokens_seen 与「独占串行（同 chunk
// 设置、无调度切换）」逐位一致，块序列 + wait_blocks + first_block 与合并口径模拟逐块一致。
void testPolicyChunkMatrix(Fx& fx) {
    const std::string name = "sched_policy_chunk_matrix";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 4;
    const std::vector<std::int32_t> pA = makePrompt(64, 23);
    const std::vector<std::int32_t> pB = {5, 6, 7};

    // 独占串行参照（同 chunk 设置、无调度切换）：
    //   chunk=0：直通 generate（J04a 基线）；chunk=16：单会话调度器（同 chunk=16）。
    engine::Qwen4expGenerateResult refA0, refB0;
    std::uint32_t posA0 = 0, posB0 = 0;
    std::vector<std::int32_t> seenA0, seenB0;
    if (ok && !directRun(fx, sm, pA, eos, maxTok, true, refA0, &posA0, &seenA0, {}, why)) ok = false;
    if (ok && !directRun(fx, sm, pB, eos, maxTok, true, refB0, &posB0, &seenB0, {}, why)) ok = false;
    ChunkRun refA16, refB16;
    {
        EnvGuard gp("QWEN4EXP_SCHED_POLICY", nullptr);
        if (ok && !runSchedChunk(fx, sm, pA, "16", false, eos, maxTok, true, refA16, why)) ok = false;
        if (ok && !runSchedChunk(fx, sm, pB, "16", false, eos, maxTok, true, refB16, why)) ok = false;
    }
    if (ok && (refA0.tokens.size() != maxTok || refB0.tokens.size() != maxTok ||
               refA16.result.tokens.size() != maxTok || refB16.result.tokens.size() != maxTok ||
               refA16.blocks_run != 7 || refB16.blocks_run != 4)) {
        ok = false;
        why = "独占串行参照形状不符（chunk=16 应为 A 7 块 / B 4 块）";
    }

    struct Cell {
        engine::Qwen4expSchedPolicy policy;
        const char* label;
        std::uint32_t wA;
    };
    const Cell cells[3] = {
        {engine::Qwen4expSchedPolicy::RoundRobin, "rr", 1},
        {engine::Qwen4expSchedPolicy::Weighted, "weighted", 2},
        {engine::Qwen4expSchedPolicy::Aging, "aging", 2},
    };
    std::string detail;
    for (const Cell& c : cells) {
        for (int ci = 0; ci < 2 && ok; ++ci) {
            const std::uint32_t chunk = ci == 0 ? 0u : 16u;
            EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", ci == 0 ? nullptr : "16");
            Qwen4expSession sA, sB;
            bool aOpen = false, bOpen = false;
            std::string cellWhy;
            {
                engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                c.policy);
                engine::Qwen4expSchedJobId idA = 0, idB = 0;
                if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) {
                    ok = false;
                } else {
                    aOpen = true;
                    if (!openSess(fx, sm.plan, sm.max_ctx, sB, why)) {
                        ok = false;
                    } else {
                        bOpen = true;
                    }
                }
                if (ok) {
                    engine::HybridStatus st =
                        sched.submit(sA, pA.data(), 64u, eos, maxTok, true, &idA, {}, c.wA);
                    if (!st.ok()) {
                        ok = false;
                        why = std::string(c.label) + " submit A: " + st.message;
                    }
                }
                if (ok) {
                    engine::HybridStatus st =
                        sched.submit(sB, pB.data(), 3u, eos, maxTok, true, &idB, {}, 1);
                    if (!st.ok()) {
                        ok = false;
                        why = std::string(c.label) + " submit B: " + st.message;
                    }
                }
                if (ok) {
                    while (sched.step()) {
                    }
                    const auto* rA = sched.job_result(idA);
                    const auto* rB = sched.job_result(idB);
                    engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
                    engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
                    sched.job_state(idA, &stA);
                    sched.job_state(idB, &stB);
                    std::uint64_t bA = 0, bB = 0;
                    sched.job_blocks_run(idA, &bA);
                    sched.job_blocks_run(idB, &bB);
                    const std::uint64_t wantBA = chunk == 0 ? 4u : 7u;
                    const auto sim = simulatePolicyChunk(c.policy, c.wA, 1, 64, 3, chunk, maxTok,
                                                         maxTok, 100);
                    if (rA == nullptr || rB == nullptr) {
                        ok = false;
                        why = std::string(c.label) + " job 查询失败";
                    } else if (stA != engine::Qwen4expSchedState::Done ||
                               stB != engine::Qwen4expSchedState::Done ||
                               sched.ready_count() != 0) {
                        ok = false;
                        why = std::string(c.label) + "×" + std::to_string(chunk) +
                              " 两会话应 Done 且就绪队列空";
                    } else if (bA != wantBA || bB != 4) {
                        ok = false;
                        why = std::string(c.label) + "×" + std::to_string(chunk) +
                              " 块数应为 A=" + std::to_string(wantBA) + " B=4，实际 A=" +
                              std::to_string(bA) + " B=" + std::to_string(bB);
                    } else if (chunk == 0) {
                        if (!resultsEqual(*rA, refA0, cellWhy) || sA.position != posA0 ||
                            sA.tokens_seen != seenA0) {
                            ok = false;
                            why = std::string(c.label) + "×0 A 与直通串行不逐位: " + cellWhy;
                        } else if (!resultsEqual(*rB, refB0, cellWhy) || sB.position != posB0 ||
                                   sB.tokens_seen != seenB0) {
                            ok = false;
                            why = std::string(c.label) + "×0 B 与直通串行不逐位: " + cellWhy;
                        }
                    } else {
                        if (!resultsEqual(*rA, refA16.result, cellWhy) ||
                            sA.position != refA16.position ||
                            sA.tokens_seen != refA16.tokens_seen) {
                            ok = false;
                            why = std::string(c.label) +
                                  "×16 A 与独占串行(chunk=16)不逐位: " + cellWhy;
                        } else if (!resultsEqual(*rB, refB16.result, cellWhy) ||
                                   sB.position != refB16.position ||
                                   sB.tokens_seen != refB16.tokens_seen) {
                            ok = false;
                            why = std::string(c.label) +
                                  "×16 B 与独占串行(chunk=16)不逐位: " + cellWhy;
                        }
                    }
                    if (ok && !logMatchesSim(sched.block_log(), sim, idA, idB, cellWhy)) {
                        ok = false;
                        why = std::string(c.label) + "×" + std::to_string(chunk) + " " + cellWhy;
                    }
                    if (ok) {
                        detail += std::string(c.label) + "×" + std::to_string(chunk) + "(A " +
                                  std::to_string(bA) + " 块/B " + std::to_string(bB) + " 块) ";
                    }
                    sched.prune(idA);
                    sched.prune(idB);
                }
            }
            if (aOpen) engine::release_qwen4exp_session(fx.pool, &sA);
            if (bOpen) engine::release_qwen4exp_session(fx.pool, &sB);
        }
    }
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    if (ok) {
        info = "6 格（rr/weighted/aging × chunk 0/16，A prompt64 + B prompt3，max_tokens=4）：" +
               detail +
               "；每格 A/B 的 tokens + step_logits + 终态 position/tokens_seen 与独占串行"
               "（chunk=0 直通 / chunk=16 单会话同 chunk）逐位一致；块序列 + wait_blocks + "
               "first_block 与合并口径模拟逐块一致";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// B1 ②：weighted × chunk=16 的块配额 —— A(weight=2, prompt 64 → 4 预填块 + decode) 与
// B(weight=1, prompt 3) 各 max_tokens=60，跑 60 块窗口：A=40 / B=20（2.000:1，与 J04b
// 不分块的 40/20 相同）。中间预填块按普通块计入 pass（累计保留、不重置），回队由
// pushReady 重置等待计数（ready_since=clock）并重发入队序号 —— 逐块比对口径模拟。
void testPolicyChunkWeightedQuota(Fx& fx) {
    const std::string name = "sched_policy_chunk_weighted_quota";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 60;
    const std::vector<std::int32_t> pA = makePrompt(64, 31);
    const std::vector<std::int32_t> pB = {5, 6, 7};
    std::size_t nA = 0, nB = 0;
    double ratio = 0.0;
    EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
    Qwen4expSession sA, sB;
    bool aOpen = false, bOpen = false;
    {
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                        engine::Qwen4expSchedPolicy::Weighted);
        engine::Qwen4expSchedJobId idA = 0, idB = 0;
        if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) {
            ok = false;
        } else {
            aOpen = true;
            if (!openSess(fx, sm.plan, sm.max_ctx, sB, why)) {
                ok = false;
            } else {
                bOpen = true;
            }
        }
        if (ok) {
            engine::HybridStatus st =
                sched.submit(sA, pA.data(), 64u, eos, maxTok, true, &idA, {}, 2);
            if (!st.ok()) {
                ok = false;
                why = "weighted×16 submit A(weight=2): " + st.message;
            }
        }
        if (ok) {
            engine::HybridStatus st =
                sched.submit(sB, pB.data(), 3u, eos, maxTok, true, &idB, {}, 1);
            if (!st.ok()) {
                ok = false;
                why = "weighted×16 submit B(weight=1): " + st.message;
            }
        }
        if (ok) {
            for (int i = 0; i < 60 && ok; ++i) {
                if (!sched.step()) {
                    ok = false;
                    why = "weighted×16 第 " + std::to_string(i) + " 步队列空";
                }
            }
        }
        if (ok) {
            const auto& log = sched.block_log();
            if (log.size() != 60) {
                ok = false;
                why = "weighted×16 60 步后块日志应为 60 条，实际 " + std::to_string(log.size());
            } else {
                nA = blocksOf(log, idA);
                nB = blocksOf(log, idB);
                std::uint32_t aChunkBlocks = 0, bChunkBlocks = 0;
                for (const auto& e : log) {
                    if (e.job == idA && e.kind == engine::Qwen4expBlockKind::PrefillChunk) {
                        ++aChunkBlocks;
                    }
                    if (e.job == idB && e.kind == engine::Qwen4expBlockKind::PrefillChunk) {
                        ++bChunkBlocks;
                    }
                }
                ratio = nB > 0 ? static_cast<double>(nA) / static_cast<double>(nB) : 0.0;
                if (nA + nB != 60 || nA < 38 || nA > 42 || nB < 18 || nB > 22 || ratio < 1.8 ||
                    ratio > 2.2) {
                    ok = false;
                    why = "weighted×16 60 块窗口应 ≈2:1（A∈[38,42]、B∈[18,22]），实际 A=" +
                          std::to_string(nA) + " B=" + std::to_string(nB);
                } else if (aChunkBlocks != 4 || bChunkBlocks != 1) {
                    ok = false;
                    why = "weighted×16 预填块数应 A=4（64 切 16）/ B=1（整块 3），实际 A=" +
                          std::to_string(aChunkBlocks) + " B=" + std::to_string(bChunkBlocks);
                } else {
                    const auto sim = simulatePolicyChunk(engine::Qwen4expSchedPolicy::Weighted, 2,
                                                         1, 64, 3, 16, maxTok, maxTok, 60);
                    std::string sw;
                    if (!logMatchesSim(log, sim, idA, idB, sw)) {
                        ok = false;
                        why = "weighted×16 口径（块序列/pass 记账）: " + sw;
                    }
                }
            }
        }
        // 60 步时两会话仍活跃（Queued）：不 prune，先析构调度器（释放执行器）再释放会话。
    }
    if (aOpen) engine::release_qwen4exp_session(fx.pool, &sA);
    if (bOpen) engine::release_qwen4exp_session(fx.pool, &sB);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    if (ok) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%.3f", ratio);
        info = "weighted × chunk=16（A weight=2 prompt64→4 预填块；B weight=1 prompt3）：60 块窗口 "
               "A=" + std::to_string(nA) + " / B=" + std::to_string(nB) + "（" + std::string(buf) +
               ":1，与 J04b 不分块的 40/20 相同）；中间预填块与 decode 块同按 weight=2 计入配额"
               "（pass 累计保留、不重置；回队 ready_since=clock 重计等待）；块序列 + wait_blocks "
               "与合并口径模拟逐块一致";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// B1 ③：aging × chunk=16 的等待计数 —— A 的中间预填块回队时：A 的 ready_since 重置
// （自己的块不计入自身等待），B 的等待每块只 +1（A 的中间块不重复计）；每条
// wait_blocks 独立断言 == 该会话上一块之后到本块之前的其他会话块数（首块 = 在它之前
// 执行的块数）。块序列（A=35 / B=25）与口径模拟逐块一致。
void testPolicyChunkAgingWait(Fx& fx) {
    const std::string name = "sched_policy_chunk_aging_wait";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 60;
    const std::vector<std::int32_t> pA = makePrompt(64, 43);
    const std::vector<std::int32_t> pB = {5, 6, 7};
    std::size_t nA = 0, nB = 0;
    std::uint32_t bWaitMax = 0, aWaitMax = 0;
    EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
    Qwen4expSession sA, sB;
    bool aOpen = false, bOpen = false;
    {
        engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                        engine::Qwen4expSchedPolicy::Aging);
        engine::Qwen4expSchedJobId idA = 0, idB = 0;
        if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) {
            ok = false;
        } else {
            aOpen = true;
            if (!openSess(fx, sm.plan, sm.max_ctx, sB, why)) {
                ok = false;
            } else {
                bOpen = true;
            }
        }
        if (ok) {
            engine::HybridStatus st =
                sched.submit(sA, pA.data(), 64u, eos, maxTok, true, &idA, {}, 2);
            if (!st.ok()) {
                ok = false;
                why = "aging×16 submit A(weight=2): " + st.message;
            }
        }
        if (ok) {
            engine::HybridStatus st =
                sched.submit(sB, pB.data(), 3u, eos, maxTok, true, &idB, {}, 1);
            if (!st.ok()) {
                ok = false;
                why = "aging×16 submit B(weight=1): " + st.message;
            }
        }
        if (ok) {
            for (int i = 0; i < 60 && ok; ++i) {
                if (!sched.step()) {
                    ok = false;
                    why = "aging×16 第 " + std::to_string(i) + " 步队列空";
                }
            }
        }
        if (ok) {
            const auto& log = sched.block_log();
            if (log.size() != 60) {
                ok = false;
                why = "aging×16 60 步后块日志应为 60 条，实际 " + std::to_string(log.size());
            } else {
                nA = blocksOf(log, idA);
                nB = blocksOf(log, idB);
                const auto sim = simulatePolicyChunk(engine::Qwen4expSchedPolicy::Aging, 2, 1, 64,
                                                     3, 16, maxTok, maxTok, 60);
                std::string sw;
                if (!logMatchesSim(log, sim, idA, idB, sw)) {
                    ok = false;
                    why = "aging×16 口径（块序列/pass 记账/wait_blocks）: " + sw;
                }
                // 独立不变量（不依赖模拟）：每条 wait_blocks == 该会话上一块之后到本块之前
                // 的其他会话块数（首块 = 在它之前执行的块数）。A 的中间预填块各只让 B 的
                // 等待 +1；A 自己的块不计入自身等待。
                long lastA = -1, lastB = -1;
                for (std::size_t i = 0; i < log.size() && ok; ++i) {
                    const auto& e = log[i];
                    if (e.job == idA) {
                        const std::uint32_t expect =
                            lastA < 0 ? static_cast<std::uint32_t>(i)
                                      : static_cast<std::uint32_t>(i - lastA - 1);
                        if (e.wait_blocks != expect) {
                            ok = false;
                            why = "aging×16 块 " + std::to_string(i) + "（A）wait_blocks=" +
                                  std::to_string(e.wait_blocks) + " 应为 " +
                                  std::to_string(expect) + "（上一块之后的其他会话块数）";
                        }
                        aWaitMax = std::max(aWaitMax, e.wait_blocks);
                        lastA = static_cast<long>(i);
                    } else if (e.job == idB) {
                        const std::uint32_t expect =
                            lastB < 0 ? static_cast<std::uint32_t>(i)
                                      : static_cast<std::uint32_t>(i - lastB - 1);
                        if (e.wait_blocks != expect) {
                            ok = false;
                            why = "aging×16 块 " + std::to_string(i) + "（B）wait_blocks=" +
                                  std::to_string(e.wait_blocks) + " 应为 " +
                                  std::to_string(expect) + "（上一块之后的其他会话块数）";
                        }
                        bWaitMax = std::max(bWaitMax, e.wait_blocks);
                        lastB = static_cast<long>(i);
                    }
                }
            }
        }
        // 60 步时两会话仍活跃（Queued）：先析构调度器再释放会话。
    }
    if (aOpen) engine::release_qwen4exp_session(fx.pool, &sA);
    if (bOpen) engine::release_qwen4exp_session(fx.pool, &sB);
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "全部释放后池 liveBytes 未回基线";
    }
    if (ok) {
        info = "aging × chunk=16（A weight=2 prompt64→4 预填块；B weight=1 prompt3）：60 块窗口 A=" +
               std::to_string(nA) + " / B=" + std::to_string(nB) + "（A 等待≤" +
               std::to_string(aWaitMax) + "、B 等待≤" + std::to_string(bWaitMax) +
               "）；每条 wait_blocks == 上一块之后的其他会话块数（A 的中间预填块各只让 B 等待 +1、"
               "不重复计；A 自己的块不计入自身等待）；块序列与口径模拟逐块一致";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// B2 ①：跨线程 request_cancel × 分块 —— 短会话 B 在长会话 A 的中间预填块之间被取消。
// chunk=16、rr：A(prompt64→4 预填块)+B(prompt3)；A 的 should_cancel 第 k 次调用（A 第 k
// 块之后）由另一线程 request_cancel(idB) 并 join（确定性落在 A 第 k 块与 B 第 k 块之间）。
// 断言：B 的 tokens/step_logits/finish/cancelled + 终态 position/tokens_seen 与「直通
// generate 的 should_cancel 第 k 次命中」逐位一致（J04a 两态口径在分块下成立）；
// A 4 预填 + 3 decode 与独占串行(chunk=16)逐位一致、不受扰。
void testChunkCancelRequestBetween(Fx& fx) {
    const std::string name = "sched_chunk_cancel_request_between";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 4;
    const std::vector<std::int32_t> pA = makePrompt(64, 37);
    const std::vector<std::int32_t> pB = {9, 10, 11};
    ChunkRun refA16;
    {
        EnvGuard gp("QWEN4EXP_SCHED_POLICY", nullptr);
        if (!runSchedChunk(fx, sm, pA, "16", false, eos, maxTok, true, refA16, why)) ok = false;
    }
    std::string detail;
    for (int k = 1; k <= 4 && ok; ++k) {
        // 直通同口径参照：should_cancel 第 k 次调用命中（J04a 两态口径）。
        engine::Qwen4expGenerateResult refBk;
        std::uint32_t posBk = 0;
        std::vector<std::int32_t> seenBk;
        int directCalls = 0;
        if (!directRun(fx, sm, pB, eos, maxTok, true, refBk, &posBk, &seenBk,
                       [&directCalls, k]() { return ++directCalls >= k; }, why)) {
            ok = false;
            break;
        }
        EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
        Qwen4expSession sA, sB;
        bool aOpen = false, bOpen = false;
        std::string kw;
        {
            engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                            engine::Qwen4expSchedPolicy::RoundRobin);
            engine::Qwen4expSchedJobId idA = 0, idB = 0;
            if (!openSess(fx, sm.plan, sm.max_ctx, sA, why)) {
                ok = false;
            } else {
                aOpen = true;
                if (!openSess(fx, sm.plan, sm.max_ctx, sB, why)) {
                    ok = false;
                } else {
                    bOpen = true;
                }
            }
            bool cancelIssued = false;
            int aCalls = 0;
            if (ok) {
                auto onA = [&]() -> bool {
                    if (++aCalls == k) {
                        // 跨线程 request_cancel(idB)：独立线程置位并 join —— 标志在 A 本块
                        // 检查之后、B 下一块（第 k 块）之前生效。
                        std::thread t([&]() { sched.request_cancel(idB); });
                        t.join();
                        cancelIssued = true;
                    }
                    return false;
                };
                engine::HybridStatus st =
                    sched.submit(sA, pA.data(), 64u, eos, maxTok, true, &idA, onA, 1);
                if (!st.ok()) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " submit A: " + st.message;
                }
                if (ok) {
                    st = sched.submit(sB, pB.data(), 3u, eos, maxTok, true, &idB);
                    if (!st.ok()) {
                        ok = false;
                        why = "k=" + std::to_string(k) + " submit B: " + st.message;
                    }
                }
            }
            if (ok) {
                while (sched.step()) {
                }
                const auto* rA = sched.job_result(idA);
                const auto* rB = sched.job_result(idB);
                engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
                engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
                sched.job_state(idA, &stA);
                sched.job_state(idB, &stB);
                std::uint64_t bA = 0, bB = 0;
                sched.job_blocks_run(idA, &bA);
                sched.job_blocks_run(idB, &bB);
                const auto& log = sched.block_log();
                std::size_t aKIdx = log.size();
                int aSeen = 0;
                std::size_t bLastIdx = log.size();
                for (std::size_t i = 0; i < log.size(); ++i) {
                    if (log[i].job == idA) {
                        ++aSeen;
                        if (aSeen == k) aKIdx = i;
                    }
                    if (log[i].job == idB) bLastIdx = i;
                }
                if (!cancelIssued) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " request_cancel(idB) 未发出";
                } else if (rA == nullptr || rB == nullptr) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " job 查询失败";
                } else if (stB != engine::Qwen4expSchedState::Cancelled || !rB->cancelled ||
                           rB->finish_reason != "cancelled") {
                    ok = false;
                    why = "k=" + std::to_string(k) + " B 应 Cancelled/finish=cancelled";
                } else if (!resultsEqual(*rB, refBk, kw)) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " B 与直通同检查点取消不逐位: " + kw;
                } else if (sB.position != posBk || sB.tokens_seen != seenBk) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " B 终态 position/tokens_seen 与直通不一致（" +
                          std::to_string(sB.position) + "/" + std::to_string(posBk) + "）";
                } else if (bB != static_cast<std::uint64_t>(k) ||
                           rB->tokens.size() != static_cast<std::size_t>(k - 1)) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " B 块数/token 数不符（blocks=" +
                          std::to_string(bB) + " tokens=" + std::to_string(rB->tokens.size()) + "）";
                } else if (stA != engine::Qwen4expSchedState::Done ||
                           !resultsEqual(*rA, refA16.result, kw) ||
                           sA.position != refA16.position ||
                           sA.tokens_seen != refA16.tokens_seen) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " A 不受扰逐位不一致: " + kw;
                } else if (bA != 7) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " A 块数应为 7（4 预填 + 3 decode），实际 " +
                          std::to_string(bA);
                } else if (aKIdx == log.size() || bLastIdx == log.size() || bLastIdx <= aKIdx) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " 取消落点应在 A 第 k 块之后（B 最后块在 A 第 k 块之前）";
                } else if (k <= 3 && (log[aKIdx].kind != engine::Qwen4expBlockKind::PrefillChunk ||
                                      log[aKIdx].tokens != 16)) {
                    ok = false;
                    why = "k=" + std::to_string(k) + " A 第 k 块应为中间预填块 PrefillChunk(16)";
                } else {
                    detail += "k=" + std::to_string(k) + "(B tokens=" +
                              std::to_string(rB->tokens.size()) + ", pos=" +
                              std::to_string(sB.position) + ") ";
                }
            }
            sched.prune(idA);
            sched.prune(idB);
        }
        if (aOpen) engine::release_qwen4exp_session(fx.pool, &sA);
        if (bOpen) engine::release_qwen4exp_session(fx.pool, &sB);
        if (ok && fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "k=" + std::to_string(k) + " 释放后池 liveBytes 未回基线";
        }
    }
    if (ok) {
        info = "chunk=16、rr：A(prompt64→4 预填块)+B(prompt3)；A 的 should_cancel 第 k 次调用时另一线程 "
               "request_cancel(B)，k=1..4：" + detail +
               "；B 下一块跑完后在块边界取消，B 的 tokens/step_logits/终态 position/tokens_seen 与直通 "
               "should_cancel 第 k 次命中逐位一致；A 4 预填 + 3 decode 与独占串行逐位一致、不受扰";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// B2 ②（SSE 语义）：模拟 J05 断连（request_cancel 跨线程）落在 A 的中间预填块之后。
// chunk=16、rr：A(prompt64→4 预填块)+B(prompt3)。路径 1：A 的 should_cancel 第 (k-1) 次
// 调用时另一线程 request_cancel(idA)（k=1 在 run 前置位）→ 标志在 A 第 k 块跑完后生效；
// 路径 2：A 的 should_cancel 第 k 次调用直接命中（J04c 口径）。断言两条路径 A 的结果与
// 终态逐位一致：已追加前缀语义 position = k×16、tokens_seen = prompt 前缀、tokens/
// step_logits 空、blocks_run = k、剩余 prompt 块不追加；B 与直通逐位一致。
void testChunkCancelRequestPrefix(Fx& fx) {
    const std::string name = "sched_chunk_cancel_request_prefix";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 4;
    const std::vector<std::int32_t> pA = makePrompt(64, 41);
    const std::vector<std::int32_t> pB = {9, 10, 11};
    engine::Qwen4expGenerateResult refB;
    std::uint32_t posRefB = 0;
    std::vector<std::int32_t> seenRefB;
    if (!directRun(fx, sm, pB, eos, maxTok, true, refB, &posRefB, &seenRefB, {}, why)) {
        report(name, false, "B 参照: " + why);
        engine::release_qwen4exp_weights(fx.pool, &sm.weights);
        return;
    }
    struct CaseOut {
        engine::Qwen4expGenerateResult rA, rB;
        std::uint32_t posA = 0, posB = 0;
        std::vector<std::int32_t> seenA, seenB;
        std::uint64_t bA = 0, bB = 0;
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        std::vector<engine::Qwen4expSchedBlockLog> log;
        engine::Qwen4expSchedJobId idA = 0, idB = 0;
        bool ok = false;
        std::string why;
    };
    std::string detail;
    for (int k = 1; k <= 4 && ok; ++k) {
        auto runCase = [&](bool viaRequest, CaseOut& out) {
            EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
            Qwen4expSession sA, sB;
            bool aOpen = false, bOpen = false;
            std::string lw;
            {
                engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights,
                                                engine::Qwen4expSchedPolicy::RoundRobin);
                engine::Qwen4expSchedJobId idA = 0, idB = 0;
                if (!openSess(fx, sm.plan, sm.max_ctx, sA, lw)) {
                    out.why = lw;
                } else {
                    aOpen = true;
                    if (!openSess(fx, sm.plan, sm.max_ctx, sB, lw)) {
                        out.why = lw;
                    } else {
                        bOpen = true;
                    }
                }
                bool issued = false;
                int aCalls = 0;
                if (out.why.empty()) {
                    auto onA = [&]() -> bool {
                        ++aCalls;
                        if (viaRequest) {
                            if (aCalls == k - 1) {
                                // 跨线程 request_cancel(idA)：k=1 时在 run 前置位；k>=2 时在
                                // A 第 (k-1) 块之后置位，A 第 k 块跑完后生效。
                                std::thread t([&]() { sched.request_cancel(idA); });
                                t.join();
                                issued = true;
                            }
                            return false;
                        }
                        return aCalls >= k;
                    };
                    engine::HybridStatus st =
                        sched.submit(sA, pA.data(), 64u, eos, maxTok, true, &idA, onA, 1);
                    if (!st.ok()) {
                        out.why = "submit A: " + st.message;
                    } else {
                        st = sched.submit(sB, pB.data(), 3u, eos, maxTok, true, &idB);
                        if (!st.ok()) out.why = "submit B: " + st.message;
                    }
                    if (out.why.empty()) {
                        if (viaRequest && k == 1) {
                            std::thread t([&]() { sched.request_cancel(idA); });
                            t.join();
                            issued = true;
                        }
                        while (sched.step()) {
                        }
                        const auto* rA = sched.job_result(idA);
                        const auto* rB = sched.job_result(idB);
                        if (rA == nullptr || rB == nullptr) {
                            out.why = "job 查询失败";
                        } else {
                            out.rA = *rA;
                            out.rB = *rB;
                            out.idA = idA;
                            out.idB = idB;
                            sched.job_state(idA, &out.stA);
                            sched.job_state(idB, &out.stB);
                            sched.job_blocks_run(idA, &out.bA);
                            sched.job_blocks_run(idB, &out.bB);
                            out.posA = sA.position;
                            out.seenA = sA.tokens_seen;
                            out.posB = sB.position;
                            out.seenB = sB.tokens_seen;
                            out.log = sched.block_log();
                            out.ok = viaRequest ? issued : true;
                            if (viaRequest && !issued) out.why = "request_cancel(idA) 未发出";
                        }
                        sched.prune(idA);
                        sched.prune(idB);
                    }
                }
            }
            if (aOpen) engine::release_qwen4exp_session(fx.pool, &sA);
            if (bOpen) engine::release_qwen4exp_session(fx.pool, &sB);
        };
        CaseOut req, sc;
        runCase(true, req);
        runCase(false, sc);
        std::string kw;
        const std::uint32_t prefix = static_cast<std::uint32_t>(k * 16);
        std::vector<std::int32_t> wantSeen(pA.begin(), pA.begin() + prefix);
        if (!req.ok || !sc.ok) {
            ok = false;
            why = "k=" + std::to_string(k) + " 运行失败: req=" + req.why + " sc=" + sc.why;
            break;
        } else if (req.stA != engine::Qwen4expSchedState::Cancelled || !req.rA.cancelled ||
                   req.rA.finish_reason != "cancelled") {
            ok = false;
            why = "k=" + std::to_string(k) + " request_cancel 路径 A 应 Cancelled";
        } else if (!req.rA.tokens.empty() || !req.rA.step_logits.empty()) {
            ok = false;
            why = "k=" + std::to_string(k) + " A 取消后不应产出 token/step_logits";
        } else if (req.bA != static_cast<std::uint64_t>(k) || req.posA != prefix ||
                   req.seenA != wantSeen) {
            ok = false;
            why = "k=" + std::to_string(k) + " A 已追加前缀语义应为 position=" +
                  std::to_string(prefix) + "、tokens_seen=prompt 前缀、blocks_run=" +
                  std::to_string(k) + "（实际 position=" + std::to_string(req.posA) +
                  " blocks=" + std::to_string(req.bA) + "）";
        } else if (!resultsEqual(req.rA, sc.rA, kw)) {
            ok = false;
            why = "k=" + std::to_string(k) + " request_cancel 与 should_cancel 两态不一致: " + kw;
        } else if (req.posA != sc.posA || req.seenA != sc.seenA || req.bA != sc.bA) {
            ok = false;
            why = "k=" + std::to_string(k) + " request_cancel 与 should_cancel 终态不一致";
        } else if (req.stB != engine::Qwen4expSchedState::Done ||
                   !resultsEqual(req.rB, refB, kw) || req.posB != posRefB ||
                   req.seenB != seenRefB) {
            ok = false;
            why = "k=" + std::to_string(k) + " B 不受扰逐位不一致: " + kw;
        } else if (req.log.size() != static_cast<std::size_t>(k + 4) ||
                   sc.log.size() != static_cast<std::size_t>(k + 4)) {
            ok = false;
            why = "k=" + std::to_string(k) + " 块日志应为 k+4=" + std::to_string(k + 4) +
                  " 条，实际 req=" + std::to_string(req.log.size()) + " sc=" +
                  std::to_string(sc.log.size());
        } else {
            // A 的 k 个块应全部是 PrefillChunk(16)（取消在块边界、剩余 prompt 块不追加）。
            int aBlocks = 0;
            for (const auto& e : req.log) {
                if (e.job == req.idA) {
                    if (e.kind != engine::Qwen4expBlockKind::PrefillChunk || e.tokens != 16) {
                        ok = false;
                        why = "k=" + std::to_string(k) + " A 的块应全为 PrefillChunk(16)";
                    }
                    ++aBlocks;
                }
            }
            if (ok && aBlocks != k) {
                ok = false;
                why = "k=" + std::to_string(k) + " 预填块数应为 " + std::to_string(k) +
                      "（剩余 prompt 块不追加），实际 " + std::to_string(aBlocks);
            }
            if (ok) {
                detail += "k=" + std::to_string(k) + "(pos=" + std::to_string(req.posA) +
                          ", B pos=" + std::to_string(req.posB) + ") ";
            }
        }
        if (ok && fx.pool.stats().liveBytes != baseLive) {
            ok = false;
            why = "k=" + std::to_string(k) + " 释放后池 liveBytes 未回基线";
        }
    }
    if (ok) {
        info = "chunk=16、rr：A(prompt64→4 预填块)+B(prompt3)；跨线程 request_cancel(idA) 落在 A 第 k 块后"
               "（k=1..4，k<=3 为中间预填块）：" + detail +
               "；A 已追加前缀语义 position=k×16、tokens_seen=prompt 前缀、tokens/step_logits 空、"
               "剩余 prompt 块不追加，与 should_cancel 第 k 次命中（J04c 口径）逐位一致；B 与直通逐位一致";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// B11. J-int 联调：J02 前缀检查点续起会话 × J04 调度器（分页 × 前缀 × 调度 × 分块）
// ---------------------------------------------------------------------------
// 续起会话 position=L>0 可提交调度器：prompt_ids 是从 L 起追加的「剩余 token」，
// chunk=16 分块预填；tokens / step_logits / 终态 position+tokens_seen / 块日志与
// 「新会话整段 prompt 同 chunk」逐位一致（J-int 集成修复的回归用例）。
void testResumedSessionScheduling(Fx& fx) {
    const std::string name = "sched_resumed_session_prefix";
    Synth sm;
    std::string err;
    if (!setupSynth(fx, cfg3(), sm, err, 512)) {
        report(name, false, err);
        return;
    }
    bool ok = true;
    std::string why;
    std::string info;
    const std::uint64_t baseLive = fx.pool.stats().liveBytes;
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 4;
    const std::uint32_t L = 64;
    const std::vector<std::int32_t> full = makePrompt(96, 21);
    const std::uint32_t remaining = static_cast<std::uint32_t>(full.size()) - L;
    const std::uint32_t vocab = static_cast<std::uint32_t>(sm.plan.hparams().n_vocab);

    // 参照：新会话整段 96 token，paged + chunk=16（6 个预填块）。
    ChunkRun ref;
    if (!runSchedChunk(fx, sm, full, "16", true, eos, maxTok, true, ref, why)) {
        report(name, false, "参照: " + why);
        engine::release_qwen4exp_weights(fx.pool, &sm.weights);
        return;
    }
    EnvGuard gp("QWEN4EXP_PAGED", "1");
    EnvGuard gx("QWEN4EXP_PREFIX", "1");
    EnvGuard gc("QWEN4EXP_PREFILL_CHUNK", "16");
    engine::Qwen4expPrefixIndex idx(fx.pool);
    engine::Qwen4expPrefixFingerprint fp;
    fp.domain = "sched-synth";
    fp.model = "synth";
    fp.templ = "t";
    std::uint64_t cid = 0;
    {
        Qwen4expSession A;
        if (ok && !openSess(fx, sm.plan, sm.max_ctx, A, why)) ok = false;
        TBufs tb(fx.pool);
        Buf logA;
        if (ok && !tb.allocFloats(static_cast<std::uint64_t>(L) * vocab, logA, err)) {
            ok = false;
            why = err;
        }
        if (ok) {
            engine::HybridStatus st = engine::append_qwen4exp_session(
                fx.cache, fx.queues, fx.pool, sm.plan, sm.weights, A, full.data(), L, logA.id);
            if (!st.ok()) {
                ok = false;
                why = "A append: " + st.message;
            }
        }
        if (ok && (A.position != L || !A.paged)) {
            ok = false;
            why = "A 应 paged 且 position=64";
        }
        if (ok) {
            engine::HybridStatus st = idx.register_checkpoint(sm.plan, A, fp, &cid);
            if (!st.ok() || cid == 0) {
                ok = false;
                why = "register_checkpoint: " + st.message;
            }
        }
        engine::release_qwen4exp_session(fx.pool, &A);
    }
    Qwen4expSession B;
    std::uint32_t seeded = 0;
    if (ok) {
        engine::Qwen4expPrefixOpenResult ores;
        engine::HybridStatus st = engine::qwen4exp_prefix_open_session(
            fx.pool, sm.plan, idx, fp, full.data(), static_cast<std::uint32_t>(full.size()),
            sm.max_ctx, B, &ores);
        if (!st.ok()) {
            ok = false;
            why = "prefix_open: " + st.message;
        } else {
            seeded = ores.seeded_tokens;
            if (ores.lookup.outcome != engine::Qwen4expPrefixOutcome::Hit || !ores.lookup.hit ||
                seeded != L || ores.lookup.matched_tokens != L || B.position != L) {
                ok = false;
                why = "prefix_open 未命中 L=64（seeded=" + std::to_string(seeded) +
                      " pos=" + std::to_string(B.position) + "）";
            }
        }
    }
    engine::Qwen4expScheduler sched(fx.cache, fx.queues, fx.pool, sm.plan, sm.weights);
    engine::Qwen4expSchedJobId id = 0;
    engine::Qwen4expGenerateResult got;
    std::vector<engine::Qwen4expSchedBlockLog> log;
    std::uint64_t blocks = 0;
    engine::Qwen4expSchedState stt = engine::Qwen4expSchedState::Queued;
    if (ok) {
        engine::HybridStatus st = sched.submit(B, full.data() + L, remaining, eos, maxTok, true,
                                               &id);
        if (!st.ok()) {
            ok = false;
            why = "submit(续起会话 position>0): " + st.message;
        } else {
            st = sched.run();
            const engine::Qwen4expGenerateResult* r = sched.job_result(id);
            if (r == nullptr) {
                ok = false;
                why = "job_result 为空";
            } else {
                got = *r;
            }
            sched.job_blocks_run(id, &blocks);
            sched.job_state(id, &stt);
            log = sched.block_log();
            sched.prune(id);
            if (!st.ok()) {
                ok = false;
                why = "run: " + st.message;
            }
        }
    }
    if (ok) {
        std::string cwhy;
        if (got.tokens != ref.result.tokens) {
            ok = false;
            why = "tokens 与整段参照不同";
        } else if (got.step_logits.size() != ref.result.step_logits.size()) {
            ok = false;
            why = "step_logits 行数不同";
        } else {
            for (std::size_t k = 0; k < got.step_logits.size(); ++k) {
                const auto& a = got.step_logits[k];
                const auto& b = ref.result.step_logits[k];
                if (a.size() != b.size() ||
                    (!a.empty() &&
                     std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0)) {
                    ok = false;
                    why = "step_logits 第 " + std::to_string(k) + " 行不逐位";
                    break;
                }
            }
        }
        if (ok && (stt != engine::Qwen4expSchedState::Done)) {
            ok = false;
            why = "job 非 Done";
        }
        if (ok && (B.position != ref.position || B.tokens_seen != ref.tokens_seen)) {
            ok = false;
            why = "终态 position/tokens_seen 与整段参照不同（pos=" + std::to_string(B.position) +
                  " vs " + std::to_string(ref.position) + "）";
        }
        if (ok && !checkPrefillChunkLog(log, expectedChunkSizes(remaining, 16), cwhy)) {
            ok = false;
            why = "续起会话块日志: " + cwhy;
        }
        if (ok && blocks != 2u + (maxTok - 1u)) {
            ok = false;
            why = "blocks_run=" + std::to_string(blocks) + " 应 = 2 预填块 + " +
                  std::to_string(maxTok - 1u) + " decode 块";
        }
        if (ok) {
            info = "L=64 续起（seeded=" + std::to_string(seeded) + "）+ 剩余 " +
                   std::to_string(remaining) + " token 按 chunk=16 分块（P16,P16）+ " +
                   std::to_string(maxTok - 1u) + " decode 块；tokens/step_logits/终态与"
                   "新会话整段 96 token（6 预填块）逐位一致";
        }
    }
    engine::release_qwen4exp_session(fx.pool, &B);
    idx.clear();
    if (ok && fx.pool.stats().liveBytes != baseLive) {
        ok = false;
        why = "池 liveBytes 未回基线（live=" + std::to_string(fx.pool.stats().liveBytes) +
              " base=" + std::to_string(baseLive) + "）";
    }
    report(name, ok, why, info);
    engine::release_qwen4exp_weights(fx.pool, &sm.weights);
}

// ---------------------------------------------------------------------------
// C. 真实主模型（门控）
// ---------------------------------------------------------------------------

struct RealCtx {
    Fx fx;
    Qwen4expPlan plan;
    engine::Qwen4expWeights weights;
    tok::Tokenizer tokenizer;
    bool tokOk = false;
};

bool loadReal(RealCtx& rc, std::string& why) {
    const std::string specPath = resolveSpecPath();
    const std::string modelDir = resolveModelDir();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        why = "spec.json 不存在: " + specPath;
        return false;
    }
    if (!std::filesystem::is_directory(modelDir, ec) || ec) {
        why = "模型目录不存在: " + modelDir;
        return false;
    }
    if (!rc.fx.device.available()) {
        why = "设备不可用";
        return false;
    }
    Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, rc.plan);
    if (!pst.ok()) {
        why = "spec 加载失败: " + pst.message;
        return false;
    }
    const auto& hp = rc.plan.hparams();
    std::string tokErr;
    for (const auto& shard : hp.shards) {
        const std::string path = (std::filesystem::path(modelDir) / shard.name).string();
        if (tok::Tokenizer::loadFromGguf(path, rc.tokenizer, &tokErr)) {
            rc.tokOk = true;
            break;
        }
    }
    if (!rc.tokOk) {
        why = "tokenizer 加载失败: " + tokErr;
        return false;
    }
    engine::HybridStatus st =
        engine::load_qwen4exp_weights(rc.fx.pool, rc.plan, modelDir, rc.weights);
    if (!st.ok()) {
        why = "权重加载失败: " + st.message;
        return false;
    }
    return true;
}

void testRealTwoSessionsAlternating(RealCtx& rc) {
    const std::string name = "real_two_sessions_alternating";
    bool ok = true;
    std::string why;
    std::string info;
    std::vector<std::int32_t> pA, pB;
    std::string terr;
    if (!rc.tokenizer.encode("hello", pA, &terr) || !rc.tokenizer.encode("world", pB, &terr) ||
        pA.empty() || pB.empty()) {
        report(name, false, "tokenize 失败: " + terr);
        return;
    }
    const std::int32_t eos = 999999;
    const std::uint32_t maxTok = 3;
    const std::uint32_t maxCtx = 128;

    EnvGuard g("QWEN4EXP_SCHEDULER", nullptr);
    engine::Qwen4expGenerateResult refA, refB;
    std::uint32_t posA = 0, posB = 0;
    std::vector<std::int32_t> seenA, seenB;
    for (int pass = 0; pass < 2 && ok; ++pass) {
        Qwen4expSession s;
        engine::HybridStatus st =
            engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, s);
        if (!st.ok()) {
            ok = false;
            why = "open: " + st.message;
            break;
        }
        engine::Qwen4expGenerateResult r;
        const auto& p = pass == 0 ? pA : pB;
        st = engine::generate_qwen4exp(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights,
                                       s, p.data(), static_cast<std::uint32_t>(p.size()), eos,
                                       maxTok, true, r);
        if (!st.ok()) {
            ok = false;
            why = "串行 generate 失败: " + st.message;
        } else if (pass == 0) {
            refA = r;
            posA = s.position;
            seenA = s.tokens_seen;
        } else {
            refB = r;
            posB = s.position;
            seenB = s.tokens_seen;
        }
        engine::release_qwen4exp_session(rc.fx.pool, &s);
    }
    if (ok && (refA.tokens.size() != maxTok || refB.tokens.size() != maxTok)) {
        ok = false;
        why = "串行参照 token 数不符";
    }
    Qwen4expSession sA, sB;
    if (ok) {
        engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, sA);
        if (st.ok()) st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, sB);
        if (!st.ok()) { ok = false; why = "open: " + st.message; }
    }
    engine::Qwen4expScheduler sched(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights);
    engine::Qwen4expSchedJobId idA = 0, idB = 0;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), static_cast<std::uint32_t>(pA.size()),
                                               eos, maxTok, true, &idA);
        if (st.ok())
            st = sched.submit(sB, pB.data(), static_cast<std::uint32_t>(pB.size()), eos, maxTok,
                              true, &idB);
        if (!st.ok()) { ok = false; why = "submit: " + st.message; }
    }
    if (ok) {
        while (sched.step()) {
        }
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        sched.job_state(idA, &stA);
        sched.job_state(idB, &stB);
        if (rA == nullptr || rB == nullptr || stA != engine::Qwen4expSchedState::Done ||
            stB != engine::Qwen4expSchedState::Done) {
            ok = false;
            why = "job 未正常完成";
        } else if (!resultsEqual(*rA, refA, why)) {
            ok = false;
            why = "真模型会话 A 与串行不逐位: " + why;
        } else if (!resultsEqual(*rB, refB, why)) {
            ok = false;
            why = "真模型会话 B 与串行不逐位: " + why;
        } else if (sA.position != posA || sA.tokens_seen != seenA || sB.position != posB ||
                   sB.tokens_seen != seenB) {
            ok = false;
            why = "真模型终态 position/tokens_seen 与串行不同";
        } else {
            const auto& log = sched.block_log();
            // 交替：A P / B P / A D / B D / A D / B D。
            const engine::Qwen4expSchedJobId want[6] = {idA, idB, idA, idB, idA, idB};
            bool alt = log.size() == 6;
            for (std::size_t i = 0; i < log.size() && alt; ++i) {
                if (log[i].job != want[i]) alt = false;
            }
            if (!alt) {
                ok = false;
                why = "真模型块次序应严格交替（6 块）";
            } else {
                info = "真模型 A(\"hello\", " + std::to_string(pA.size()) + " tok)/B(\"world\", " +
                       std::to_string(pB.size()) + " tok) 各 " + std::to_string(maxTok) +
                       " 步交替块执行：tokens + step_logits 与各自串行逐位 memcmp==0；块次序交替";
            }
        }
    }
    sched.prune(idA);
    sched.prune(idB);
    engine::release_qwen4exp_session(rc.fx.pool, &sA);
    engine::release_qwen4exp_session(rc.fx.pool, &sB);
    report(name, ok, why, info);
}

void testRealCancelInFlight(RealCtx& rc) {
    const std::string name = "real_cancel_in_flight";
    bool ok = true;
    std::string why;
    std::string info;
    std::vector<std::int32_t> pA, pB;
    std::string terr;
    if (!rc.tokenizer.encode("hello", pA, &terr) || !rc.tokenizer.encode("world", pB, &terr) ||
        pA.empty() || pB.empty()) {
        report(name, false, "tokenize 失败: " + terr);
        return;
    }
    const std::int32_t eos = 999999;
    const std::uint32_t maxCtx = 128;

    // 串行参照 B（2 token）。
    engine::Qwen4expGenerateResult refB;
    std::uint32_t posRefB = 0;
    std::vector<std::int32_t> seenRefB;
    {
        EnvGuard g("QWEN4EXP_SCHEDULER", nullptr);
        Qwen4expSession s;
        engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, s);
        if (!st.ok()) {
            ok = false;
            why = "open: " + st.message;
        } else {
            st = engine::generate_qwen4exp(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan,
                                           rc.weights, s, pB.data(),
                                           static_cast<std::uint32_t>(pB.size()), eos, 2, true,
                                           refB);
            if (!st.ok()) {
                ok = false;
                why = "串行 B 失败: " + st.message;
            }
            posRefB = s.position;
            seenRefB = s.tokens_seen;
        }
        engine::release_qwen4exp_session(rc.fx.pool, &s);
    }
    Qwen4expSession sA, sB;
    if (ok) {
        engine::HybridStatus st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, sA);
        if (st.ok()) st = engine::open_qwen4exp_session(rc.fx.pool, rc.plan, maxCtx, sB);
        if (!st.ok()) { ok = false; why = "open: " + st.message; }
    }
    engine::Qwen4expScheduler sched(rc.fx.cache, rc.fx.queues, rc.fx.pool, rc.plan, rc.weights);
    engine::Qwen4expSchedJobId idA = 0, idB = 0;
    if (ok) {
        engine::HybridStatus st = sched.submit(sA, pA.data(), static_cast<std::uint32_t>(pA.size()),
                                               eos, 3, true, &idA);
        if (st.ok())
            st = sched.submit(sB, pB.data(), static_cast<std::uint32_t>(pB.size()), eos, 2, true,
                              &idB);
        if (!st.ok()) { ok = false; why = "submit: " + st.message; }
    }
    double stepMs = 0.0;
    if (ok) {
        // step1 = A 预填、step2 = B 预填；随后 A 的 decode 块在途时由后台线程置取消。
        if (!sched.step() || !sched.step()) {
            ok = false;
            why = "前两步（A/B 预填）不应为空";
        } else {
            std::thread th([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                sched.request_cancel(idA);
            });
            const auto t0 = std::chrono::steady_clock::now();
            const bool stepped = sched.step();  // A decode 块（同步跑完）
            stepMs = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
            th.join();
            if (!stepped) {
                ok = false;
                why = "A decode 块 step 不应为空";
            } else if (stepMs < 200.0) {
                ok = false;
                why = "decode 块耗时 " + std::to_string(stepMs) +
                      " ms < 200 ms：无法确认取消是在块执行期间置位";
            }
        }
    }
    if (ok) {
        engine::HybridStatus rs = sched.run();  // 跑完 B
        const auto* rA = sched.job_result(idA);
        const auto* rB = sched.job_result(idB);
        engine::Qwen4expSchedState stA = engine::Qwen4expSchedState::Queued;
        engine::Qwen4expSchedState stB = engine::Qwen4expSchedState::Queued;
        sched.job_state(idA, &stA);
        sched.job_state(idB, &stB);
        std::uint64_t blkA = 0, blkB = 0;
        sched.job_blocks_run(idA, &blkA);
        sched.job_blocks_run(idB, &blkB);
        if (!rs.ok()) {
            ok = false;
            why = "run 返回错误: " + rs.message;
        } else if (rA == nullptr || rB == nullptr) {
            ok = false;
            why = "job 查询失败";
        } else if (stA != engine::Qwen4expSchedState::Cancelled ||
                   stB != engine::Qwen4expSchedState::Done) {
            ok = false;
            why = "状态应为 A=Cancelled、B=Done";
        } else if (blkA != 2 || blkB != 2) {
            ok = false;
            why = "块数应为 A=2（预填 + 在途 decode）、B=2（预填 + decode）；实际 A=" +
                  std::to_string(blkA) + " B=" + std::to_string(blkB);
        } else if (!rA->cancelled || rA->finish_reason != "cancelled" ||
                   rA->tokens.size() != 1) {
            ok = false;
            why = "A 应只保留预填产出的 1 个 token（在途 decode 块 logits 不消费）";
        } else if (sA.position != static_cast<std::uint32_t>(pA.size()) + 1 ||
                   sA.tokens_seen.size() != sA.position) {
            ok = false;
            why = "A 在途 decode 块应跑完（position = prompt + 1），实际 " +
                  std::to_string(sA.position);
        } else if (!resultsEqual(*rB, refB, why) || sB.position != posRefB ||
                   sB.tokens_seen != seenRefB) {
            ok = false;
            why = "取消 A 后真模型 B 与串行不一致: " + why;
        } else {
            info = "真模型 decode 块在途 " + std::to_string(stepMs) +
                   " ms 内被另一线程置取消：块跑完（A position 推进 1）后停、只保留预填 token；"
                   "B 2 步与串行逐位一致";
        }
    }
    sched.prune(idA);
    sched.prune(idB);
    engine::release_qwen4exp_session(rc.fx.pool, &sA);
    engine::release_qwen4exp_session(rc.fx.pool, &sB);
    report(name, ok, why, info);
}

}  // namespace

int main() {
    testEnvContract();
    testPolicyEnvContract();
    testPrefillChunkEnv();
    {
        Fx fx;
        if (!fx.device.available()) {
            for (const char* n :
                 {"sched_block_step_api", "sched_synth_two_sessions_alternating",
                  "sched_synth_cancel_isolation", "sched_synth_cancel_two_state_parity",
                  "sched_synth_three_session_fairness", "sched_synth_env_switch",
                  "sched_synth_threaded_cancel", "sched_synth_failure_isolation",
                  "sched_synth_multi_failure_drain", "sched_policy_env_select",
                  "sched_policy_weighted_ratio", "sched_policy_bitwise_parity",
                  "sched_policy_anti_starvation", "sched_policy_batch_and_ttft",
                  "sched_prefill_chunk_numeric",
                  "sched_prefill_chunk_boundaries", "sched_prefill_chunk_interleave",
                  "sched_prefill_chunk_scratch", "sched_prefill_chunk_cancel",
                  "sched_policy_chunk_matrix", "sched_policy_chunk_weighted_quota",
                  "sched_policy_chunk_aging_wait", "sched_chunk_cancel_request_between",
                  "sched_chunk_cancel_request_prefix", "sched_resumed_session_prefix"}) {
                skip(n, "设备不可用");
            }
        } else {
            testBlockStepApi(fx);
            testTwoSessionsAlternating(fx);
            testCancelIsolation(fx);
            testCancelTwoStateParity(fx);
            testThreeSessionFairness(fx);
            testEnvSwitchGenerate(fx);
            testThreadedCancel(fx);
            testFailureIsolation(fx);
            testMultiFailureDrain(fx);
            testPolicyEnvSelect(fx);
            testWeightedRatio(fx);
            testPolicyBitwiseParity(fx);
            testPolicyAntiStarvation(fx);
            testBatchAndTtft(fx);
            testPrefillChunkNumeric(fx);
            testPrefillChunkBoundaries(fx);
            testPrefillChunkInterleave(fx);
            testPrefillChunkScratchPool(fx);
            testPrefillChunkCancel(fx);
            testPolicyChunkMatrix(fx);
            testPolicyChunkWeightedQuota(fx);
            testPolicyChunkAgingWait(fx);
            testChunkCancelRequestBetween(fx);
            testChunkCancelRequestPrefix(fx);
            testResumedSessionScheduling(fx);
        }
    }
    if (std::getenv("J04_SKIP_REAL") != nullptr) {
        skip("real_two_sessions_alternating", "J04_SKIP_REAL 已设置");
        skip("real_cancel_in_flight", "J04_SKIP_REAL 已设置");
    } else {
        RealCtx rc;
        std::string why;
        if (!loadReal(rc, why)) {
            skip("real_two_sessions_alternating", why);
            skip("real_cancel_in_flight", why);
        } else {
            testRealTwoSessionsAlternating(rc);
            testRealCancelInFlight(rc);
            engine::release_qwen4exp_weights(rc.fx.pool, &rc.weights);
        }
    }
    std::printf("[qwen4exp_scheduler_selftest] ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures > 0 ? a04::kExitTestFailure : a04::kExitOk;
}
