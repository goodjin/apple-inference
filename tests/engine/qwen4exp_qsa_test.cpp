// tests/engine/qwen4exp_qsa_test.cpp —— G05.index（QSA 池化 + 索引打分 + top_k
// 选择）自测（qwen4exp_qsa_selftest）。
//
// 权威设计：docs/engine/design/G-engine.md v2（md5 c5d7d6a621a4f073e13039af6f9575fa）
// §2.1（ATTN 层内部 1)–4) 步）、§2.2（indexer 权重）、§5.2（qsa_pool /
// qsa_score / qsa_top_k 三行）、§7.2 G05 行、§9 验收映射「G05：覆盖未满块、
// 满块、并列、候选少于预算」、§10.1-③⑧、§10.2-⑱⑳、§3.2（容差档 D + 整数精确）。
// 数值参照（G00-pre 冻结）：gguf/scalar/qwen4exp_qsa.py。
//
// 覆盖（17 条合成用例 + 1 条真值锚点 dump_truth_anchor_l3_pool；dump 缺失时该
// 用例打印 SKIP、不计入 cases。GPU 用例在真实 Metal 后端跑，不做 CPU 回退）：
//   - 手算锚点（§10.2-⑳）：
//     * hand_anchor_pool_score_topk：1 整块 + 1 尾 cell，r=4、idx_dim=1、2 头
//       （q=[[1],[-1]]）；pooled=(2+4+6+8)/4=5；head0 dot=5、head1 dot=-5 →
//       relu 后 5+0=5；展开 [5,5,5,5,1e9]；top_k 全体入选 → [4,0,1,2,3]。
//       （若 relu 错放在头求和后，score=relu(5-5)=0，立刻失败。）
//     * hand_anchor_relu_before_head_sum：4 头 q=[1,-1,0.5,-0.25]、k_pooled=1 →
//       score = relu(1)+relu(-1)+relu(0.5)+relu(-0.25) = 1.5（不是 relu(0.25)）。
//   - 参照对拍（期望值由 gguf/scalar/qwen4exp_qsa.py 生成后写死，来源注在用例里）：
//     * reference_full_blocks：n_kv=10（2 整块 + 2 尾 cell）、r=4、idx_dim=3、
//       4 头、2 token；pooled/score 逐位精确（值都是二进制分数），展开与
//       top_k（top_k=2 → width=min(10,5)=5）期望 [8,9,0,1,2]。
//     * tolerance_reference_f64：idx_dim=8、n_kv=11（2 整块 + 3 尾）、r=4、
//       4 头、2 token；pooled/score 按档 D 判定（E06 档 B 公式 + 池化舍入项），
//       top_k（top_k=4 → width=min(11,7)=7）期望 [8,9,10,0,1,2,3] /
//       [8,9,10,4,5,6,7]（来自参照 qsa_top_k）。
//     * main_dim_128_tolerance：主模型形状 idx_dim=128、4 头与单头各一条，
//       输入固定公式生成，参照在测试内以 f64 重算；按 E06 档 B（nnz=128）
//       公式 + 池化舍入项判定（打分档 D）。
//   - 覆盖项：
//     * unfull_tail_not_pooled：n_kv%r≠0，尾块不写 pooled（越界哨兵检查）、
//       改尾 cell 的 k_raw 不改变 pooled（尾块不参与池化）、尾 cell 展开为
//       +1e9 且 top_k 排最前；
//     * no_full_block_n_kv_lt_r：n_kv=3 < r=4 → 无整块，qsa_pool 不提交 GPU
//       （compileCount/hitCount 不变）、pooled 保持哨兵；展开全 1e9；
//       top_k（候选少于预算）width=3 → [0,1,2]；
//     * tie_equal_blocks：两块同分（score 都是 3）→ 同分取低 index，
//       top_k=4、width=min(9,7)=7 → [8,0,1,2,3,4,5]（块 0 的 cell 先于块 1）；
//     * tie_higher_block：块 1 分高（6 > 3）→ [8,4,5,6,7,0,1]；
//     * tie_negative_inf：遮罩 -inf 同分排在最后、同分取低 index；
//     * candidates_less_than_budget：n_kv=5、top_k=4、r=4 → width=min(5,7)=5；
//     * n_kv_equals_width：n_kv=7、top_k=4、r=4 → width=min(7,7)=7；
//     * width_budget_2051：n_kv=2052、top_k=2048、r=4 → width=2051；同分取低
//       index 选 0..2050，严格升分选 2051..1（整数精确）；
//     * top_k_zero / empty_scores / 非法几何 / 缓冲别名 / NaN 分数 / 非有限
//       tail_bias 全部拒收（InvalidArgument，不碰 GPU：compileCount 不变）；
//     * determinism_repeat：pool/score 连跑两次逐位相同（同内核同输入）。
//   - 真实 dump 扫描（.worktrees/integration/.runs/G00-oracle-g4/logs/gen-clean.out）：
//     10 个 ATTN 层的 indexer_score-N 首/末 3 值与 sum **全是 -inf**（掩码空块），
//     indexer_top_k-N 的 64 个值 sum=2016（=Σ0..63，全选）、前三个 39/47/23 不是
//     低 index 序——这是 -inf 同分下 ggml_top_k partial_sort 的任意顺序；宽预算下
//     全员入选，成员集合不受并列影响。**真实 dump 里没有同分落在选择边界上的
//     样本**（无法检测有限分的全部 64 个值），冻结规则「同分取低 index」无实证
//     反例，端到端 logits 精对（G09）兜底（见 REPORT「真实 dump 扫描」）。
//   - 真值锚点（llama-debug 1.1.1 dump，.runs/G05/qsa-multitok.out；可用环境变量
//     G05_QSA_DUMP 覆盖路径；dump 不存在则 SKIP）：
//     dump_truth_anchor_l3_pool：层 3（首个 ATTN 层）indexer_k_raw-3 {128,5} 的
//     首/末 3 列 → 跑 qsa_pool（整块 0 = token 0..3 均值），逐元素对 dump 的
//     pooled（norm 之前，node_485=SCALE）块 0，容差 2e-3（f16 cache 舍入 + 4 位
//     小数打印）；并断言 1.1.1 ceil 尾块池化值 == token 0 raw k（被 +1e9 遮掉）。
//
// 判据：手算/参照精确用例逐位相等（f32 值都是二进制分数，运算精确）；
// 容差用例 |actual − ref| ≤ atol + rtol·|ref|，其中
//   u = 2^−24；
//   池化：atol = (ratio+1)·u·Σ_i |k_raw[cell_i,d]|（r 项相加 ≤(r−1)uS，
//         乘 1/r ≤ uS/r；取 (r+1)uS 保守），rtol = 2u；
//   打分档 D（E06 档 B 公式，nnz = idx_dim）：每个输出元素
//         atol = Σ_h [ 4u·(idx_dim+1)·Σ_d |q[h,d]|·|k_pooled_ref[b,d]|
//                      + Σ_d |q[h,d]|·(ratio+1)·u·Σ_i |k_raw[b·r+i,d]| ]
//         rtol = 2u（第二项是池化合入 f32 后传播到点积的误差；4u·(nnz+1)·S_A
//         是 E06 §4.3 的主项，relu 为 1-Lipschitz，按头求和逐头累加界）。
//   top_k 选择：整数精确（逐元素 ==）。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "qwen4exp_qsa.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using engine::QsaCode;
using engine::QsaStatus;
using rt::Access;
using rt::BufferDesc;
using rt::BufferId;
using rt::BufferPool;
using rt::Device;
using rt::PipelineCache;
using rt::QueueSet;
using rt::Status;

constexpr const char* kTask = "g05.index.selftest";
// 与测试同口径的任务名（验证 task 透传到 rt 错误与 QsaStatus）。
constexpr const char* kCustomTask = "g05.index.custom-task";
constexpr std::size_t kSentinelFloats = 64;
constexpr double kU = 1.0 / 16777216.0;  // 2^-24

float sentinelFloat() {
    const std::uint32_t bits = 0x7F7FFFFFu;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

bool sameBits(float a, float b) {
    std::uint32_t ab = 0;
    std::uint32_t bb = 0;
    std::memcpy(&ab, &a, sizeof(ab));
    std::memcpy(&bb, &b, sizeof(bb));
    return ab == bb;
}

std::string statusText(const Status& status) {
    return "code=" + std::to_string(static_cast<int>(status.code)) + " stage='" + status.stage +
           "' object=" + std::to_string(status.object) + " message='" + status.message + "'";
}

std::string qsaText(const QsaStatus& status) {
    return std::string(engine::to_string(status.code)) + " stage='" + status.stage + "' object='" +
           status.object + "' task='" + status.task + "' message='" + status.message + "'";
}

// 一个用例一份全新运行时：Device / BufferPool / QueueSet / PipelineCache。
struct Fixture {
    Device device;
    BufferPool pool;
    QueueSet queues;
    PipelineCache cache;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue(kTask);
    }
};

int g_cases = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure) {
    ++g_cases;
    if (passed) {
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
}

// ---- 缓冲辅助 ----

bool allocSentinel(BufferPool& pool, std::size_t count, BufferId& id, float*& cpu,
                   std::string& error) {
    BufferDesc desc;
    desc.bytes = static_cast<rt::Bytes>(count + kSentinelFloats) * sizeof(float);
    desc.access = Access::ReadWrite;
    void* pointer = nullptr;
    rt::Bytes bytes = 0;
    const Status status = pool.allocate(desc, id, pointer, bytes, kTask);
    if (status.code != Status::Code::Ok) {
        error = "allocate failed: " + statusText(status);
        return false;
    }
    cpu = static_cast<float*>(pointer);
    for (std::size_t i = 0; i < count + kSentinelFloats; ++i) {
        cpu[i] = sentinelFloat();
    }
    return true;
}

bool checkSentinel(const float* cpu, std::size_t count, const char* what, std::string& failure) {
    for (std::size_t i = 0; i < kSentinelFloats; ++i) {
        if (!sameBits(cpu[count + i], sentinelFloat())) {
            failure = std::string(what) + ": sentinel tail modified at index " +
                      std::to_string(count + i);
            return false;
        }
    }
    return true;
}

// GPU 一次池化 + 打分：入参 k_raw [n_kv, idx_dim]、q [n_tokens, n_idx_h, idx_dim]；
// 输出 pooled [n_blocks, idx_dim]、score [n_tokens, n_blocks]。同时检查越界哨兵、
// 在途计数归零。
bool runPoolScore(Fixture& f, const std::vector<float>& kRaw, std::uint32_t idx_dim,
                  std::uint32_t n_kv, std::uint32_t ratio, const std::vector<float>& q,
                  std::uint32_t n_tokens, std::uint32_t n_idx_h, std::vector<float>& pooledOut,
                  std::vector<float>& scoreOut, std::string& error) {
    const std::uint32_t n_blocks = n_kv / ratio;
    const std::size_t kCount = static_cast<std::size_t>(n_kv) * idx_dim;
    const std::size_t pCount = static_cast<std::size_t>(n_blocks) * idx_dim;
    const std::size_t qCount = static_cast<std::size_t>(n_tokens) * n_idx_h * idx_dim;
    const std::size_t sCount = static_cast<std::size_t>(n_tokens) * n_blocks;
    if (kRaw.size() != kCount || q.size() != qCount) {
        error = "test input size mismatch";
        return false;
    }
    BufferId kId = 0;
    BufferId pId = 0;
    BufferId qId = 0;
    BufferId sId = 0;
    float* k = nullptr;
    float* p = nullptr;
    float* qm = nullptr;
    float* s = nullptr;
    if (!allocSentinel(f.pool, kCount, kId, k, error) ||
        !allocSentinel(f.pool, pCount, pId, p, error) ||
        !allocSentinel(f.pool, qCount, qId, qm, error) ||
        !allocSentinel(f.pool, sCount, sId, s, error)) {
        return false;
    }
    if (!kRaw.empty()) std::memcpy(k, kRaw.data(), kCount * sizeof(float));
    if (!q.empty()) std::memcpy(qm, q.data(), qCount * sizeof(float));

    const QsaStatus poolSt =
        engine::qsa_pool(f.cache, f.queues, kId, pId, idx_dim, n_kv, ratio, kCustomTask);
    if (!poolSt.ok()) {
        error = "qsa_pool failed: " + qsaText(poolSt);
        return false;
    }
    if (n_blocks > 0) {
        const QsaStatus scoreSt = engine::qsa_score(f.cache, f.queues, qId, pId, sId, n_tokens,
                                                    n_idx_h, idx_dim, n_blocks, kCustomTask);
        if (!scoreSt.ok()) {
            error = "qsa_score failed: " + qsaText(scoreSt);
            return false;
        }
    }
    if (!checkSentinel(p, pCount, "pooled", error) || !checkSentinel(s, sCount, "score", error)) {
        return false;
    }
    pooledOut.assign(p, p + pCount);
    scoreOut.assign(s, s + sCount);
    if (f.pool.stats().inFlightCount != 0) {
        error = "pool in-flight count is not zero after completed batches";
        return false;
    }
    f.pool.release(kId, kTask);
    f.pool.release(pId, kTask);
    f.pool.release(sId, kTask);
    f.pool.release(qId, kTask);
    return true;
}

// 与参照 qsa_pool 等价的 f64 重算（测试内参照，用于容差用例）。
std::vector<double> refPool(const std::vector<float>& kRaw, std::uint32_t idx_dim,
                            std::uint32_t n_kv, std::uint32_t ratio) {
    const std::uint32_t n_blocks = n_kv / ratio;
    std::vector<double> out(static_cast<std::size_t>(n_blocks) * idx_dim, 0.0);
    for (std::uint32_t b = 0; b < n_blocks; ++b) {
        for (std::uint32_t d = 0; d < idx_dim; ++d) {
            double acc = 0.0;
            for (std::uint32_t i = 0; i < ratio; ++i) {
                acc += static_cast<double>(kRaw[(static_cast<std::size_t>(b) * ratio + i) * idx_dim + d]);
            }
            out[static_cast<std::size_t>(b) * idx_dim + d] = acc / static_cast<double>(ratio);
        }
    }
    return out;
}

// 与参照 qsa_score 等价的 f64 重算（输入为 f64 池化参考值）。
std::vector<double> refScore(const std::vector<float>& q, const std::vector<double>& pooled,
                             std::uint32_t idx_dim, std::uint32_t n_idx_h,
                             std::uint32_t n_tokens, std::uint32_t n_blocks) {
    std::vector<double> out(static_cast<std::size_t>(n_tokens) * n_blocks, 0.0);
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        for (std::uint32_t b = 0; b < n_blocks; ++b) {
            double total = 0.0;
            for (std::uint32_t h = 0; h < n_idx_h; ++h) {
                double dot = 0.0;
                for (std::uint32_t d = 0; d < idx_dim; ++d) {
                    const double qv =
                        static_cast<double>(q[(static_cast<std::size_t>(t) * n_idx_h + h) * idx_dim + d]);
                    dot += qv * pooled[static_cast<std::size_t>(b) * idx_dim + d];
                }
                if (dot > 0.0) total += dot;
            }
            out[static_cast<std::size_t>(t) * n_blocks + b] = total;
        }
    }
    return out;
}

// 池化元素容差界：(ratio+1)·u·Σ_i |k_raw[cell_i,d]|。
double poolAbsBound(const std::vector<float>& kRaw, std::uint32_t idx_dim, std::uint32_t cell,
                    std::uint32_t ratio, std::uint32_t d) {
    double s = 0.0;
    for (std::uint32_t i = 0; i < ratio; ++i) {
        s += std::fabs(static_cast<double>(kRaw[(static_cast<std::size_t>(cell) + i) * idx_dim + d]));
    }
    return (static_cast<double>(ratio) + 1.0) * kU * s;
}

// 打分元素容差界（档 D；E06 档 B 主项 + 池化舍入项逐头累加）。
double scoreAbsBound(const std::vector<float>& q, const std::vector<float>& kRaw,
                     const std::vector<double>& pooledRef, std::uint32_t idx_dim,
                     std::uint32_t n_idx_h, std::uint32_t ratio, std::uint32_t t,
                     std::uint32_t b) {
    double bound = 0.0;
    for (std::uint32_t h = 0; h < n_idx_h; ++h) {
        const double mainFactor = 4.0 * kU * (static_cast<double>(idx_dim) + 1.0);
        for (std::uint32_t d = 0; d < idx_dim; ++d) {
            const double qabs = std::fabs(
                static_cast<double>(q[(static_cast<std::size_t>(t) * n_idx_h + h) * idx_dim + d]));
            bound += mainFactor * qabs * std::fabs(pooledRef[static_cast<std::size_t>(b) * idx_dim + d]);
            bound += qabs * poolAbsBound(kRaw, idx_dim, b * ratio, ratio, d);
        }
    }
    return bound;
}

bool comparePool(const std::vector<float>& actual, const std::vector<double>& ref,
                 const std::vector<float>& kRaw, std::uint32_t idx_dim, std::uint32_t n_kv,
                 std::uint32_t ratio, bool exact, std::string& failure, double& maxAbs) {
    const std::uint32_t n_blocks = n_kv / ratio;
    if (actual.size() != ref.size()) {
        failure = "pooled size mismatch";
        return false;
    }
    maxAbs = 0.0;
    for (std::uint32_t b = 0; b < n_blocks; ++b) {
        for (std::uint32_t d = 0; d < idx_dim; ++d) {
            const std::size_t idx = static_cast<std::size_t>(b) * idx_dim + d;
            const double diff = std::fabs(static_cast<double>(actual[idx]) - ref[idx]);
            maxAbs = std::max(maxAbs, diff);
            if (exact) {
                if (!sameBits(actual[idx], static_cast<float>(ref[idx]))) {
                    failure = "pooled exact mismatch at b=" + std::to_string(b) +
                              " d=" + std::to_string(d);
                    return false;
                }
            } else {
                const double bound = poolAbsBound(kRaw, idx_dim, b * ratio, ratio, d) +
                                     2.0 * kU * std::fabs(ref[idx]);
                if (diff > bound) {
                    failure = "pooled outside tolerance at b=" + std::to_string(b) +
                              " d=" + std::to_string(d) + " diff=" + std::to_string(diff) +
                              " bound=" + std::to_string(bound);
                    return false;
                }
            }
        }
    }
    return true;
}

bool compareScore(const std::vector<float>& actual, const std::vector<double>& ref,
                  const std::vector<float>& q, const std::vector<float>& kRaw,
                  const std::vector<double>& pooledRef, std::uint32_t idx_dim,
                  std::uint32_t n_idx_h, std::uint32_t ratio, std::uint32_t n_tokens,
                  std::uint32_t n_blocks, bool exact, std::string& failure, double& maxAbs) {
    if (actual.size() != ref.size()) {
        failure = "score size mismatch";
        return false;
    }
    maxAbs = 0.0;
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        for (std::uint32_t b = 0; b < n_blocks; ++b) {
            const std::size_t idx = static_cast<std::size_t>(t) * n_blocks + b;
            const double diff = std::fabs(static_cast<double>(actual[idx]) - ref[idx]);
            maxAbs = std::max(maxAbs, diff);
            if (exact) {
                if (!sameBits(actual[idx], static_cast<float>(ref[idx]))) {
                    failure = "score exact mismatch at t=" + std::to_string(t) +
                              " b=" + std::to_string(b);
                    return false;
                }
            } else {
                const double bound =
                    scoreAbsBound(q, kRaw, pooledRef, idx_dim, n_idx_h, ratio, t, b) +
                    2.0 * kU * std::fabs(ref[idx]);
                if (diff > bound) {
                    failure = "score outside tolerance at t=" + std::to_string(t) +
                              " b=" + std::to_string(b) + " diff=" + std::to_string(diff) +
                              " bound=" + std::to_string(bound);
                    return false;
                }
            }
        }
    }
    return true;
}

bool checkSelect(const std::vector<float>& blockScores, std::uint32_t n_kv, std::uint32_t top_k,
                 std::uint32_t ratio, float tailBias, const std::vector<std::uint32_t>& expected,
                 std::string& failure) {
    const std::uint32_t n_blocks = n_kv / ratio;
    // n_blocks == 0（无整块）时 blockScores 为空：接口仍要求非空指针（防误用），
    // 传一个哑元（n_blocks=0 时它不会被读）。
    const float dummy = 0.0f;
    const float* scoresPtr = blockScores.empty() ? &dummy : blockScores.data();
    std::vector<std::uint32_t> out;
    const QsaStatus st = engine::qsa_select(scoresPtr, n_blocks, n_kv, out, top_k,
                                            ratio, tailBias, kCustomTask);
    if (!st.ok()) {
        failure = "qsa_select failed: " + qsaText(st);
        return false;
    }
    if (out != expected) {
        std::string got;
        for (std::size_t i = 0; i < out.size() && i < 16; ++i) {
            if (i > 0) got += ",";
            got += std::to_string(out[i]);
        }
        std::string want;
        for (std::size_t i = 0; i < expected.size() && i < 16; ++i) {
            if (i > 0) want += ",";
            want += std::to_string(expected[i]);
        }
        failure = "top_k mismatch: got [" + got + "] want [" + want + "] (size " +
                  std::to_string(out.size()) + " vs " + std::to_string(expected.size()) + ")";
        return false;
    }
    return true;
}

void checkRejected(const std::string& name, const QsaStatus& st, std::string& failure) {
    if (st.code != QsaCode::InvalidArgument) {
        failure = name + ": expected InvalidArgument, got " + qsaText(st);
        return;
    }
    if (st.task != kCustomTask) {
        failure = name + ": task not propagated: " + st.task;
        return;
    }
    if (st.stage != "engine") {
        failure = name + ": expected engine-stage validation, got stage '" + st.stage + "'";
        return;
    }
    failure.clear();
}

// ---- 用例 ----

// 手算锚点 1：1 整块 + 1 尾 cell；pool / score / expand / top_k 全链。
void caseHandAnchor() {
    std::string failure;
    Fixture f;
    const std::vector<float> kRaw = {2.0f, 4.0f, 6.0f, 8.0f, 999.0f};
    const std::vector<float> q = {1.0f, -1.0f};
    std::vector<float> pooled;
    std::vector<float> score;
    if (!runPoolScore(f, kRaw, 1, 5, 4, q, 1, 2, pooled, score, failure)) {
        report("hand_anchor_pool_score_topk", false, failure);
        return;
    }
    if (pooled.size() != 1 || !sameBits(pooled[0], 5.0f)) {
        report("hand_anchor_pool_score_topk", false, "pooled[0] != 5.0");
        return;
    }
    if (score.size() != 1 || !sameBits(score[0], 5.0f)) {
        report("hand_anchor_pool_score_topk", false,
               "score[0] != 5.0 (relu before head sum expected 5+0)");
        return;
    }
    std::vector<float> expanded(5, 0.0f);
    const QsaStatus ex = engine::qsa_expand_scores(score.data(), 1, 5, expanded.data(), 4,
                                                   engine::kQsaTailBias, kCustomTask);
    if (!ex.ok()) {
        report("hand_anchor_pool_score_topk", false, "expand failed: " + qsaText(ex));
        return;
    }
    const std::vector<float> wantExpanded = {5.0f, 5.0f, 5.0f, 5.0f, 1.0e9f};
    for (std::size_t i = 0; i < wantExpanded.size(); ++i) {
        if (!sameBits(expanded[i], wantExpanded[i])) {
            report("hand_anchor_pool_score_topk", false,
                   "expanded mismatch at " + std::to_string(i));
            return;
        }
    }
    const std::vector<std::uint32_t> wantTop = {4, 0, 1, 2, 3};
    if (!checkSelect(score, 5, engine::kQsaTopK, 4, engine::kQsaTailBias, wantTop, failure)) {
        report("hand_anchor_pool_score_topk", false, failure);
        return;
    }
    report("hand_anchor_pool_score_topk", true, "");
}

// 手算锚点 2：relu 在头求和之前（4 头）。
void caseHandAnchorRelu() {
    std::string failure;
    Fixture f;
    const std::vector<float> kRaw = {1.0f, 1.0f, 1.0f, 1.0f};  // 1 整块，pooled=[1]
    const std::vector<float> q = {1.0f, -1.0f, 0.5f, -0.25f};   // 4 头 × 1 维
    std::vector<float> pooled;
    std::vector<float> score;
    if (!runPoolScore(f, kRaw, 1, 4, 4, q, 1, 4, pooled, score, failure)) {
        report("hand_anchor_relu_before_head_sum", false, failure);
        return;
    }
    if (pooled.size() != 1 || !sameBits(pooled[0], 1.0f) || score.size() != 1 ||
        !sameBits(score[0], 1.5f)) {
        report("hand_anchor_relu_before_head_sum", false,
               "expected pooled=1, score=1.5 (relu per head then sum)");
        return;
    }
    report("hand_anchor_relu_before_head_sum", true, "");
}

// 参照对拍 1（精确）：期望值由 gguf/scalar/qwen4exp_qsa.py 生成（2026-12-23）。
void caseReferenceFullBlocks() {
    std::string failure;
    Fixture f;
    // k_raw [10,3]、r=4 → pooled [2,3]；q [2,4,3]；score [2,2]（参照生成的 10 个 cell）。
    const std::vector<std::vector<float>> kCells = {
        {-1.0f, 0.75f, 0.25f},  {0.25f, -0.25f, -0.75f}, {-0.75f, 1.0f, 0.5f},
        {0.5f, 0.0f, -0.5f},    {-0.5f, -1.0f, 0.75f},   {0.75f, 0.25f, -0.25f},
        {-0.25f, -0.75f, 1.0f}, {1.0f, 0.5f, 0.0f},      {0.0f, -0.5f, -1.0f},
        {-1.0f, 0.75f, 0.25f}};
    std::vector<float> kFlat;
    for (const auto& cell : kCells) kFlat.insert(kFlat.end(), cell.begin(), cell.end());
    const std::vector<std::vector<std::vector<float>>> qT = {
        {{-1.5f, -0.5f, 0.5f}, {1.0f, -1.5f, -0.5f}, {0.0f, 1.0f, -1.5f}, {-1.0f, 0.0f, 1.0f}},
        {{0.0f, 1.0f, -1.5f}, {-1.0f, 0.0f, 1.0f}, {1.5f, -1.0f, 0.0f}, {0.5f, 1.5f, -1.0f}}};
    std::vector<float> qFlat;
    for (const auto& t : qT)
        for (const auto& h : t) qFlat.insert(qFlat.end(), h.begin(), h.end());

    std::vector<float> pooled;
    std::vector<float> score;
    if (!runPoolScore(f, kFlat, 3, 10, 4, qFlat, 2, 4, pooled, score, failure)) {
        report("reference_full_blocks", false, failure);
        return;
    }
    const std::vector<double> wantPooled = {-0.25, 0.375, -0.125, 0.25, -0.25, 0.375};
    const std::vector<double> wantScore = {0.8125, 0.5625, 1.25, 0.75};
    const std::vector<double> pooledRef = refPool(kFlat, 3, 10, 4);
    double maxAbs = 0.0;
    if (!comparePool(pooled, pooledRef, kFlat, 3, 10, 4, true, failure, maxAbs) ||
        !comparePool(pooled, wantPooled, kFlat, 3, 10, 4, true, failure, maxAbs) ||
        !compareScore(score, refScore(qFlat, pooledRef, 3, 4, 2, 2), qFlat, kFlat, pooledRef, 3,
                      4, 4, 2, 2, true, failure, maxAbs) ||
        !compareScore(score, wantScore, qFlat, kFlat, pooledRef, 3, 4, 4, 2, 2, true, failure,
                      maxAbs)) {
        report("reference_full_blocks", false, failure);
        return;
    }
    // 展开 + top_k：top_k=2,r=4 → width=min(10,5)=5；两 token 均 [8,9,0,1,2]。
    for (std::uint32_t t = 0; t < 2; ++t) {
        std::vector<float> blockScores = {score[t * 2], score[t * 2 + 1]};
        if (!checkSelect(blockScores, 10, 2, 4, engine::kQsaTailBias, {8, 9, 0, 1, 2},
                         failure)) {
            report("reference_full_blocks", false, failure);
            return;
        }
    }
    report("reference_full_blocks", true, "");
}

// 参照对拍 2（容差档 D）：期望 pooled/score 写死自参照；top_k 期望来自参照。
void caseToleranceReference() {
    std::string failure;
    Fixture f;
    const std::uint32_t idx_dim = 8;
    const std::uint32_t n_kv = 11;
    const std::uint32_t r = 4;
    const std::uint32_t nh = 4;
    const std::uint32_t nt = 2;
    std::vector<float> kFlat;
    for (std::uint32_t c = 0; c < n_kv; ++c) {
        for (std::uint32_t d = 0; d < idx_dim; ++d) {
            const int v = static_cast<int>((c * 7 + d * 3) % 13) - 6;
            kFlat.push_back(static_cast<float>(static_cast<double>(v) / 7.0));
        }
    }
    std::vector<float> qFlat;
    for (std::uint32_t t = 0; t < nt; ++t) {
        for (std::uint32_t h = 0; h < nh; ++h) {
            for (std::uint32_t d = 0; d < idx_dim; ++d) {
                const int v = static_cast<int>((t * 5 + h * 3 + d * 11) % 17) - 8;
                qFlat.push_back(static_cast<float>(static_cast<double>(v) / 9.0));
            }
        }
    }
    std::vector<float> pooled;
    std::vector<float> score;
    if (!runPoolScore(f, kFlat, idx_dim, n_kv, r, qFlat, nt, nh, pooled, score, failure)) {
        report("tolerance_reference_f64", false, failure);
        return;
    }
    const std::vector<double> pooledRef = refPool(kFlat, idx_dim, n_kv, r);
    const std::vector<double> scoreRef = refScore(qFlat, pooledRef, idx_dim, nh, nt, 2);
    // 参照写死值（gguf/scalar/qwen4exp_qsa.py 生成）：pooled 2×8、score 2×2。
    const std::vector<double> wantPooled = {
        -0.2857142857142857, 0.14285714285714285, -0.3571428571428571, 0.07142857142857142,
        0.03571428571428571, 0.0, -0.035714285714285726, -0.07142857142857142,
        0.0, -0.035714285714285726, -0.07142857142857142, 0.3571428571428571,
        -0.14285714285714285, 0.2857142857142857, -0.21428571428571427, 0.2142857142857143};
    const std::vector<double> wantScore = {0.6785714285714285, 0.1984126984126984,
                                           0.19444444444444442, 0.21031746031746026};
    double maxAbsPool = 0.0;
    double maxAbsScore = 0.0;
    if (!comparePool(pooled, pooledRef, kFlat, idx_dim, n_kv, r, false, failure, maxAbsPool) ||
        !comparePool(pooled, wantPooled, kFlat, idx_dim, n_kv, r, false, failure, maxAbsPool) ||
        !compareScore(score, scoreRef, qFlat, kFlat, pooledRef, idx_dim, nh, r, nt, 2, false,
                      failure, maxAbsScore) ||
        !compareScore(score, wantScore, qFlat, kFlat, pooledRef, idx_dim, nh, r, nt, 2, false,
                      failure, maxAbsScore)) {
        report("tolerance_reference_f64", false, failure);
        return;
    }
    // top_k 期望（top_k=4, r=4 → width=min(11,7)=7）：t0 [8,9,10,0,1,2,3]；
    // t1 [8,9,10,4,5,6,7]（参照 qsa_top_k 对 reference score 的输出）。
    if (!checkSelect({score[0], score[1]}, n_kv, 4, r, engine::kQsaTailBias,
                     {8, 9, 10, 0, 1, 2, 3}, failure) ||
        !checkSelect({score[2], score[3]}, n_kv, 4, r, engine::kQsaTailBias,
                     {8, 9, 10, 4, 5, 6, 7}, failure)) {
        report("tolerance_reference_f64", false, failure);
        return;
    }
    std::printf("tolerance_reference_f64: max_abs_pool=%g max_abs_score=%g\n", maxAbsPool,
                maxAbsScore);
    report("tolerance_reference_f64", true, "");
}

// 主模型维度（idx_dim=128）容差：4 头与单头各一条。
void caseMainDim128(bool fourHeads) {
    const std::string name = fourHeads ? "main_dim_128_4_heads" : "main_dim_128_1_head";
    std::string failure;
    Fixture f;
    const std::uint32_t idx_dim = 128;
    const std::uint32_t n_kv = 17;  // 4 整块 + 1 尾 cell
    const std::uint32_t r = 4;
    const std::uint32_t nh = fourHeads ? 4u : 1u;
    const std::uint32_t nt = 1;
    const std::uint32_t n_blocks = n_kv / r;
    std::vector<float> kFlat(static_cast<std::size_t>(n_kv) * idx_dim);
    for (std::uint32_t c = 0; c < n_kv; ++c) {
        for (std::uint32_t d = 0; d < idx_dim; ++d) {
            const int v = static_cast<int>((c * 37 + d * 11) % 23) - 11;
            kFlat[static_cast<std::size_t>(c) * idx_dim + d] =
                static_cast<float>(static_cast<double>(v) / 7.0);
        }
    }
    std::vector<float> qFlat(static_cast<std::size_t>(nt) * nh * idx_dim);
    for (std::uint32_t h = 0; h < nh; ++h) {
        for (std::uint32_t d = 0; d < idx_dim; ++d) {
            const int v = static_cast<int>((h * 5 + d * 13) % 19) - 9;
            qFlat[static_cast<std::size_t>(h) * idx_dim + d] =
                static_cast<float>(static_cast<double>(v) / 9.0);
        }
    }
    std::vector<float> pooled;
    std::vector<float> score;
    if (!runPoolScore(f, kFlat, idx_dim, n_kv, r, qFlat, nt, nh, pooled, score, failure)) {
        report(name, false, failure);
        return;
    }
    const std::vector<double> pooledRef = refPool(kFlat, idx_dim, n_kv, r);
    const std::vector<double> scoreRef = refScore(qFlat, pooledRef, idx_dim, nh, nt, n_blocks);
    double maxAbsPool = 0.0;
    double maxAbsScore = 0.0;
    if (!comparePool(pooled, pooledRef, kFlat, idx_dim, n_kv, r, false, failure, maxAbsPool) ||
        !compareScore(score, scoreRef, qFlat, kFlat, pooledRef, idx_dim, nh, r, nt, n_blocks,
                      false, failure, maxAbsScore)) {
        report(name, false, failure);
        return;
    }
    std::printf("%s: max_abs_pool=%g max_abs_score=%g\n", name.c_str(), maxAbsPool,
                maxAbsScore);
    report(name, true, "");
}

// 未满尾块不池化：改尾 cell 不改变 pooled；pooled 不越界写。
void caseUnfullTailNotPooled() {
    std::string failure;
    const std::uint32_t idx_dim = 2;
    const std::uint32_t n_kv = 10;
    const std::uint32_t r = 4;
    std::vector<float> kA(static_cast<std::size_t>(n_kv) * idx_dim);
    std::vector<float> kB = kA;
    for (std::size_t i = 0; i < kA.size(); ++i) {
        kA[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
        kB[i] = kA[i];
    }
    // 只改尾块（cell 8、9）的值。
    for (std::uint32_t c = 8; c < 10; ++c) {
        for (std::uint32_t d = 0; d < idx_dim; ++d) {
            kB[c * idx_dim + d] = 100.0f + static_cast<float>(d);
        }
    }
    const std::vector<float> q = {1.0f, 0.5f};
    std::vector<float> pA;
    std::vector<float> sA;
    std::vector<float> pB;
    std::vector<float> sB;
    {
        Fixture f;
        if (!runPoolScore(f, kA, idx_dim, n_kv, r, q, 1, 1, pA, sA, failure)) {
            report("unfull_tail_not_pooled", false, failure);
            return;
        }
    }
    {
        Fixture f;
        if (!runPoolScore(f, kB, idx_dim, n_kv, r, q, 1, 1, pB, sB, failure)) {
            report("unfull_tail_not_pooled", false, failure);
            return;
        }
    }
    if (pA != pB) {
        report("unfull_tail_not_pooled", false, "tail cells changed pooled output");
        return;
    }
    if (pA.size() != 2 * idx_dim) {
        report("unfull_tail_not_pooled", false, "pooled row count != n_blocks");
        return;
    }
    // 尾 cell 展开为 +1e9，top_k 排最前（top_k=2048 → width=min(10,2051)=10）。
    const std::vector<float> blockScores = {sA[0], sA[1]};
    std::vector<float> expanded(n_kv);
    const QsaStatus ex = engine::qsa_expand_scores(blockScores.data(), 2, n_kv, expanded.data(),
                                                   r, engine::kQsaTailBias, kCustomTask);
    if (!ex.ok() || expanded[8] != 1.0e9f || expanded[9] != 1.0e9f) {
        report("unfull_tail_not_pooled", false, "tail cells not expanded to +1e9");
        return;
    }
    std::vector<std::uint32_t> out;
    const QsaStatus tk = engine::qsa_top_k(expanded.data(), n_kv, out, engine::kQsaTopK, r,
                                           kCustomTask);
    if (!tk.ok() || out.size() != 10 || out[0] != 8 || out[1] != 9) {
        report("unfull_tail_not_pooled", false, "tail cells not first in top_k");
        return;
    }
    report("unfull_tail_not_pooled", true, "");
}

// n_kv < r：无整块（不池化、不提交 GPU；展开全 +1e9；候选少于预算）。
void caseNoFullBlock() {
    std::string failure;
    Fixture f;
    const std::uint32_t idx_dim = 2;
    const std::uint32_t n_kv = 3;
    const std::uint32_t r = 4;
    const std::size_t kCount = static_cast<std::size_t>(n_kv) * idx_dim;
    BufferId kId = 0;
    BufferId pId = 0;
    BufferId qId = 0;
    BufferId sId = 0;
    float* k = nullptr;
    float* p = nullptr;
    float* q = nullptr;
    float* s = nullptr;
    if (!allocSentinel(f.pool, kCount, kId, k, failure) ||
        !allocSentinel(f.pool, kCount, pId, p, failure) ||
        !allocSentinel(f.pool, 2, qId, q, failure) ||
        !allocSentinel(f.pool, 2, sId, s, failure)) {
        report("no_full_block_n_kv_lt_r", false, failure);
        return;
    }
    for (std::size_t i = 0; i < kCount; ++i) k[i] = 1.0f;
    q[0] = 1.0f;
    q[1] = 1.0f;
    const std::uint64_t compileBefore = f.cache.compileCount();
    const QsaStatus poolSt = engine::qsa_pool(f.cache, f.queues, kId, pId, idx_dim, n_kv, r,
                                              kCustomTask);
    if (!poolSt.ok()) {
        report("no_full_block_n_kv_lt_r", false, "qsa_pool failed: " + qsaText(poolSt));
        return;
    }
    if (f.cache.compileCount() != compileBefore || f.cache.hitCount() != 0) {
        report("no_full_block_n_kv_lt_r", false,
               "qsa_pool touched the GPU/cache despite n_kv < ratio");
        return;
    }
    if (!checkSentinel(p, kCount, "pooled", failure)) {
        report("no_full_block_n_kv_lt_r", false, failure);
        return;
    }
    // 空 score 集（n_blocks=0）报错。
    const QsaStatus scoreSt = engine::qsa_score(f.cache, f.queues, qId, pId, sId, 1, 1,
                                                idx_dim, 0, kCustomTask);
    checkRejected("no_full_block_n_kv_lt_r", scoreSt, failure);
    if (!failure.empty()) {
        report("no_full_block_n_kv_lt_r", false, "qsa_score(n_blocks=0): " + failure);
        return;
    }
    // 展开（n_blocks=0）全 +1e9；top_k width=min(3, 2051)=3 → [0,1,2]。
    std::vector<float> expanded(n_kv, 0.0f);
    const QsaStatus ex = engine::qsa_expand_scores(nullptr, 0, n_kv, expanded.data(), r,
                                                   engine::kQsaTailBias, kCustomTask);
    // nullptr + n_blocks=0：qsa_expand_scores 对空 block_scores 是否允许？参照语义
    // 只需要 n_blocks 个值（0 个），但接口要求指针非空（防误用）；这里改用非空哨兵指针。
    if (ex.code != QsaCode::InvalidArgument) {
        report("no_full_block_n_kv_lt_r", false, "expected null-pointer rejection");
        return;
    }
    float dummy = 0.0f;
    const QsaStatus ex2 = engine::qsa_expand_scores(&dummy, 0, n_kv, expanded.data(), r,
                                                    engine::kQsaTailBias, kCustomTask);
    if (!ex2.ok()) {
        report("no_full_block_n_kv_lt_r", false, "expand(n_blocks=0) failed: " + qsaText(ex2));
        return;
    }
    for (std::uint32_t c = 0; c < n_kv; ++c) {
        if (!sameBits(expanded[c], engine::kQsaTailBias)) {
            report("no_full_block_n_kv_lt_r", false, "expanded cell != tail bias");
            return;
        }
    }
    if (!checkSelect({}, n_kv, engine::kQsaTopK, r, engine::kQsaTailBias, {0, 1, 2}, failure)) {
        report("no_full_block_n_kv_lt_r", false, failure);
        return;
    }
    if (f.pool.stats().inFlightCount != 0) {
        report("no_full_block_n_kv_lt_r", false, "in-flight count not zero");
        return;
    }
    f.pool.release(kId, kTask);
    f.pool.release(pId, kTask);
    f.pool.release(sId, kTask);
    f.pool.release(qId, kTask);
    report("no_full_block_n_kv_lt_r", true, "");
}

// 并列：两块同分 → 同分取低 index。
void caseTieEqualBlocks() {
    std::string failure;
    Fixture f;
    // n_kv=9：块 0 = cells 0-3、块 1 = cells 4-7、尾 cell 8；两块 k 相同 → score 都是 3。
    std::vector<float> kFlat;
    for (int i = 0; i < 8; ++i) {
        kFlat.push_back(1.0f);
        kFlat.push_back(2.0f);
    }
    kFlat.push_back(1.0f);
    kFlat.push_back(2.0f);
    const std::vector<float> q = {1.0f, 1.0f};
    std::vector<float> pooled;
    std::vector<float> score;
    if (!runPoolScore(f, kFlat, 2, 9, 4, q, 1, 1, pooled, score, failure)) {
        report("tie_equal_blocks", false, failure);
        return;
    }
    if (score.size() != 2 || !sameBits(score[0], 3.0f) || !sameBits(score[1], 3.0f)) {
        report("tie_equal_blocks", false, "expected two equal block scores 3.0");
        return;
    }
    // top_k=4, r=4 → width=min(9,7)=7 → 尾 cell 8 先，然后同分按低 index：0..5。
    if (!checkSelect(score, 9, 4, 4, engine::kQsaTailBias, {8, 0, 1, 2, 3, 4, 5}, failure)) {
        report("tie_equal_blocks", false, failure);
        return;
    }
    report("tie_equal_blocks", true, "");
}

// 并列（更高块在前）：块 1 分高，预算只够块 1 全块 + 块 0 低 index。
void caseTieHigherBlock() {
    std::string failure;
    Fixture f;
    std::vector<float> kFlat;
    for (int i = 0; i < 4; ++i) {
        kFlat.push_back(1.0f);
        kFlat.push_back(2.0f);
    }
    for (int i = 0; i < 4; ++i) {
        kFlat.push_back(2.0f);
        kFlat.push_back(4.0f);
    }
    kFlat.push_back(1.0f);
    kFlat.push_back(2.0f);
    const std::vector<float> q = {1.0f, 1.0f};
    std::vector<float> pooled;
    std::vector<float> score;
    if (!runPoolScore(f, kFlat, 2, 9, 4, q, 1, 1, pooled, score, failure)) {
        report("tie_higher_block", false, failure);
        return;
    }
    if (score.size() != 2 || !sameBits(score[0], 3.0f) || !sameBits(score[1], 6.0f)) {
        report("tie_higher_block", false, "expected block scores 3.0 and 6.0");
        return;
    }
    // width=7：尾 8 → 块 1 的 4..7 → 块 0 低 index 0,1。
    if (!checkSelect(score, 9, 4, 4, engine::kQsaTailBias, {8, 4, 5, 6, 7, 0, 1}, failure)) {
        report("tie_higher_block", false, failure);
        return;
    }
    report("tie_higher_block", true, "");
}

// -inf 同分（遮罩）：排最后、同分取低 index。
void caseTieNegativeInf() {
    std::string failure;
    const std::vector<float> scores = {1.0f, -INFINITY, 2.0f, -INFINITY, 3.0f, -INFINITY};
    std::vector<std::uint32_t> out;
    const QsaStatus st = engine::qsa_top_k(scores.data(), 6, out, 2, 4, kCustomTask);
    if (!st.ok()) {
        report("tie_negative_inf", false, qsaText(st));
        return;
    }
    // top_k=2, r=4 → width=min(6,5)=5：3@4、2@2、1@0，然后 -inf 同分取低 index 1,3。
    const std::vector<std::uint32_t> want = {4, 2, 0, 1, 3};
    if (out != want) {
        report("tie_negative_inf", false, "expected [4,2,0,1,3]");
        return;
    }
    // 真实 dump 场景类比：64 个分数全是 -inf（掩码空块）、宽预算（width = min(64,
    // 2051) = 64）→ 全员入选，成员集合不受并列影响（我们的冻结规则给出 0..63；
    // llama.cpp partial_sort 顺序任意，gen-clean.out:4958 为 39,47,23...，但也是
    // 0..63 的一个排列，sum=2016）。
    std::vector<float> allInf(64, -INFINITY);
    std::vector<std::uint32_t> outAll;
    const QsaStatus stAll = engine::qsa_top_k(allInf.data(), 64, outAll, engine::kQsaTopK, 4,
                                             kCustomTask);
    if (!stAll.ok() || outAll.size() != 64) {
        report("tie_negative_inf", false, "all -inf width=64 size mismatch");
        return;
    }
    for (std::uint32_t i = 0; i < 64; ++i) {
        if (outAll[i] != i) {
            report("tie_negative_inf", false, "all -inf tie should pick low index 0..63");
            return;
        }
    }
    report("tie_negative_inf", true, "");
}

// 候选少于预算；n_kv=width；width 预算 2051（整数精确）。
void caseWidthBoundaries() {
    std::string failure;
    // 候选少于预算：n_kv=5、top_k=4、r=4 → width=min(5,7)=5（全入选）。
    if (!checkSelect({2.0f}, 5, 4, 4, engine::kQsaTailBias, {4, 0, 1, 2, 3}, failure)) {
        report("candidates_less_than_budget", false, failure);
        return;
    }
    report("candidates_less_than_budget", true, "");

    // n_kv == width 边界：n_kv=7、top_k=4、r=4 → width=min(7,7)=7（全入选）。
    if (!checkSelect({1.0f, 3.0f}, 7, 4, 4, engine::kQsaTailBias, {4, 5, 6, 0, 1, 2, 3},
                     failure)) {
        report("n_kv_equals_width", false, failure);
        return;
    }
    report("n_kv_equals_width", true, "");

    // width 预算 2051：n_kv=2052、top_k=2048、r=4 → width=2051。
    const std::uint32_t n_kv = 2052;
    std::vector<float> blockScores(n_kv / 4);
    for (std::uint32_t b = 0; b < blockScores.size(); ++b) blockScores[b] = 1.0f;  // 全同分
    std::vector<std::uint32_t> out;
    QsaStatus st = engine::qsa_select(blockScores.data(), n_kv / 4, n_kv, out, engine::kQsaTopK,
                                      4, engine::kQsaTailBias, kCustomTask);
    if (!st.ok() || out.size() != 2051) {
        report("width_budget_2051", false, "expected 2051 selections, got " +
                                               std::to_string(out.size()));
        return;
    }
    for (std::uint32_t i = 0; i < 2051; ++i) {
        if (out[i] != i) {
            report("width_budget_2051", false,
                   "tie-low-index expected out[i]==i at i=" + std::to_string(i));
            return;
        }
    }
    // 严格升分（block score = b）：最高分块 512 的 4 个 cell（块内同分取低 index →
    // 2048,2049,2050,2051）先，然后块 511（2044..2047）…… 最低分块 0 的 cell 0..2
    // 入选、index 3 被挤掉（同分取低 index 的边界）→ front=2048、back=2。
    for (std::uint32_t b = 0; b < blockScores.size(); ++b) {
        blockScores[b] = static_cast<float>(b);
    }
    st = engine::qsa_select(blockScores.data(), n_kv / 4, n_kv, out, engine::kQsaTopK, 4,
                            engine::kQsaTailBias, kCustomTask);
    if (!st.ok() || out.size() != 2051) {
        report("width_budget_2051", false, "expected 2051 selections (distinct)");
        return;
    }
    if (out.front() != 2048 || out[3] != 2051 || out.back() != 2) {
        report("width_budget_2051", false,
               "expected order 2048..2051 first and last=2, got front=" +
                   std::to_string(out.front()) + " out[3]=" + std::to_string(out[3]) +
                   " back=" + std::to_string(out.back()));
        return;
    }
    // 被挤掉的是最低分块 0 的最高 index（3）：3 不出现在输出里。
    if (std::find(out.begin(), out.end(), 3u) != out.end()) {
        report("width_budget_2051", false, "index 3 should be the one dropped (tie low index)");
        return;
    }
    report("width_budget_2051", true, "");
}

// 确定性：pool/score 连跑两次逐位相同。
void caseDeterminism() {
    std::string failure;
    const std::uint32_t idx_dim = 8;
    const std::uint32_t n_kv = 13;
    const std::uint32_t r = 4;
    std::vector<float> kFlat(static_cast<std::size_t>(n_kv) * idx_dim);
    for (std::size_t i = 0; i < kFlat.size(); ++i) {
        kFlat[i] = static_cast<float>((static_cast<int>(i % 17) - 8) * 0.125);
    }
    std::vector<float> qFlat(static_cast<std::size_t>(4) * idx_dim);
    for (std::size_t i = 0; i < qFlat.size(); ++i) {
        qFlat[i] = static_cast<float>((static_cast<int>(i % 11) - 5) * 0.25);
    }
    std::vector<float> p1;
    std::vector<float> s1;
    std::vector<float> p2;
    std::vector<float> s2;
    {
        Fixture f;
        if (!runPoolScore(f, kFlat, idx_dim, n_kv, r, qFlat, 1, 4, p1, s1, failure)) {
            report("determinism_repeat", false, failure);
            return;
        }
    }
    {
        Fixture f;
        if (!runPoolScore(f, kFlat, idx_dim, n_kv, r, qFlat, 1, 4, p2, s2, failure)) {
            report("determinism_repeat", false, failure);
            return;
        }
    }
    if (p1.size() != p2.size() || s1.size() != s2.size()) {
        report("determinism_repeat", false, "size mismatch between repeats");
        return;
    }
    for (std::size_t i = 0; i < p1.size(); ++i) {
        if (!sameBits(p1[i], p2[i])) {
            report("determinism_repeat", false, "pooled differs at " + std::to_string(i));
            return;
        }
    }
    for (std::size_t i = 0; i < s1.size(); ++i) {
        if (!sameBits(s1[i], s2[i])) {
            report("determinism_repeat", false, "score differs at " + std::to_string(i));
            return;
        }
    }
    report("determinism_repeat", true, "");
}

// 非法参数/边界报错（全部 InvalidArgument，不碰 GPU）。
void caseIllegal() {
    std::string failure;
    Fixture f;
    // 分配几块缓冲供别名测试。
    BufferId aId = 0;
    BufferId bId = 0;
    BufferId cId = 0;
    BufferId dId = 0;
    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;
    float* d = nullptr;
    if (!allocSentinel(f.pool, 64, aId, a, failure) || !allocSentinel(f.pool, 64, bId, b, failure) ||
        !allocSentinel(f.pool, 64, cId, c, failure) || !allocSentinel(f.pool, 64, dId, d, failure)) {
        report("illegal_geometry_and_buffers", false, failure);
        return;
    }
    const std::uint64_t compileBefore = f.cache.compileCount();
    const std::uint64_t hitBefore = f.cache.hitCount();

    struct PoolBad {
        const char* label;
        BufferId k_raw;
        BufferId pooled;
        std::uint32_t idx_dim;
        std::uint32_t n_kv;
        std::uint32_t ratio;
    };
    const PoolBad poolBad[] = {
        {"idx_dim=0", aId, bId, 0, 8, 4},
        {"idx_dim>4096", aId, bId, 4097, 8, 4},
        {"ratio=0", aId, bId, 4, 8, 0},
        {"ratio>1024", aId, bId, 4, 8, 1025},
        {"n_kv=0", aId, bId, 4, 0, 4},
        {"alias k_raw==pooled", aId, aId, 4, 8, 4},
    };
    for (const PoolBad& bad : poolBad) {
        const QsaStatus st = engine::qsa_pool(f.cache, f.queues, bad.k_raw, bad.pooled,
                                              bad.idx_dim, bad.n_kv, bad.ratio, kCustomTask);
        checkRejected(std::string("pool ") + bad.label, st, failure);
        if (!failure.empty()) {
            report("illegal_geometry_and_buffers", false, failure);
            f.pool.release(aId, kTask);
            f.pool.release(bId, kTask);
            f.pool.release(cId, kTask);
            f.pool.release(dId, kTask);
            return;
        }
    }

    struct ScoreBad {
        const char* label;
        BufferId q;
        BufferId k;
        BufferId s;
        std::uint32_t n_tokens;
        std::uint32_t n_idx_h;
        std::uint32_t idx_dim;
        std::uint32_t n_blocks;
    };
    const ScoreBad scoreBad[] = {
        {"n_tokens=0", aId, bId, cId, 0, 4, 8, 2},
        {"n_idx_h=0", aId, bId, cId, 1, 0, 8, 2},
        {"n_idx_h>1024", aId, bId, cId, 1, 1025, 8, 2},
        {"idx_dim=0", aId, bId, cId, 1, 4, 0, 2},
        {"n_blocks=0 (empty score)", aId, bId, cId, 1, 4, 8, 0},
        {"alias q==k", aId, aId, cId, 1, 4, 8, 2},
        {"alias q==score", aId, bId, aId, 1, 4, 8, 2},
        {"alias k==score", aId, bId, bId, 1, 4, 8, 2},
    };
    for (const ScoreBad& bad : scoreBad) {
        const QsaStatus st = engine::qsa_score(f.cache, f.queues, bad.q, bad.k, bad.s,
                                               bad.n_tokens, bad.n_idx_h, bad.idx_dim,
                                               bad.n_blocks, kCustomTask);
        checkRejected(std::string("score ") + bad.label, st, failure);
        if (!failure.empty()) {
            report("illegal_geometry_and_buffers", false, failure);
            f.pool.release(aId, kTask);
            f.pool.release(bId, kTask);
            f.pool.release(cId, kTask);
            f.pool.release(dId, kTask);
            return;
        }
    }

    // CPU 侧：空 score、top_k=0、ratio 非法、NaN、null、expand 长度/非有限 bias。
    std::vector<std::uint32_t> out;
    const std::vector<float> good = {1.0f, 2.0f, 3.0f, 4.0f};
    const float nan = std::nanf("");
    const float inf = INFINITY;
    struct CpuBad {
        const char* label;
        QsaStatus st;
    };
    std::vector<CpuBad> cpuBad;
    cpuBad.push_back({"top_k n_kv=0", engine::qsa_top_k(good.data(), 0, out, 2, 4, kCustomTask)});
    cpuBad.push_back({"top_k top_k=0", engine::qsa_top_k(good.data(), 4, out, 0, 4, kCustomTask)});
    cpuBad.push_back({"top_k ratio=0", engine::qsa_top_k(good.data(), 4, out, 2, 0, kCustomTask)});
    cpuBad.push_back({"top_k null", engine::qsa_top_k(nullptr, 4, out, 2, 4, kCustomTask)});
    const std::vector<float> withNan = {1.0f, nan};
    cpuBad.push_back({"top_k NaN", engine::qsa_top_k(withNan.data(), 2, out, 1, 4, kCustomTask)});
    float expBuf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float bs[2] = {1.0f, 2.0f};
    cpuBad.push_back(
        {"expand n_kv=0", engine::qsa_expand_scores(bs, 0, 0, expBuf, 4, 1.0e9f, kCustomTask)});
    cpuBad.push_back(
        {"expand n_blocks mismatch (2 vs 7/4=1)",
         engine::qsa_expand_scores(bs, 2, 7, expBuf, 4, 1.0e9f, kCustomTask)});
    cpuBad.push_back(
        {"expand inf tail_bias", engine::qsa_expand_scores(bs, 2, 8, expBuf, 4, inf, kCustomTask)});
    const float bsNan[2] = {nan, 1.0f};
    cpuBad.push_back({"expand NaN block",
                      engine::qsa_expand_scores(bsNan, 2, 8, expBuf, 4, 1.0e9f, kCustomTask)});
    cpuBad.push_back({"select n_kv=0", engine::qsa_select(bs, 0, 0, out, 2, 4, 1.0e9f,
                                                          kCustomTask)});
    cpuBad.push_back({"select n_kv>2^20", engine::qsa_select(bs, 0, (1u << 20) + 1, out, 2, 4,
                                                            1.0e9f, kCustomTask)});
    for (const CpuBad& bad : cpuBad) {
        checkRejected(bad.label, bad.st, failure);
        if (!failure.empty()) {
            report("illegal_geometry_and_buffers", false, failure);
            f.pool.release(aId, kTask);
            f.pool.release(bId, kTask);
            f.pool.release(cId, kTask);
            f.pool.release(dId, kTask);
            return;
        }
    }
    if (f.cache.compileCount() != compileBefore || f.cache.hitCount() != hitBefore) {
        report("illegal_geometry_and_buffers", false,
               "illegal calls touched the GPU pipeline cache");
        f.pool.release(aId, kTask);
        f.pool.release(bId, kTask);
        f.pool.release(cId, kTask);
        f.pool.release(dId, kTask);
        return;
    }
    if (f.pool.stats().inFlightCount != 0) {
        report("illegal_geometry_and_buffers", false, "in-flight count not zero");
        f.pool.release(aId, kTask);
        f.pool.release(bId, kTask);
        f.pool.release(cId, kTask);
        f.pool.release(dId, kTask);
        return;
    }
    f.pool.release(aId, kTask);
    f.pool.release(bId, kTask);
    f.pool.release(cId, kTask);
    f.pool.release(dId, kTask);
    report("illegal_geometry_and_buffers", true, "");
}

// 展开：自定义 tail_bias；满块无尾；块内 cell 同分。
void caseExpandDetails() {
    std::string failure;
    const float bs[2] = {1.5f, -2.0f};
    std::vector<float> expanded(9, 0.0f);
    QsaStatus st = engine::qsa_expand_scores(bs, 2, 9, expanded.data(), 4, 7.0f, kCustomTask);
    if (!st.ok()) {
        report("expand_details", false, qsaText(st));
        return;
    }
    const std::vector<float> want = {1.5f, 1.5f, 1.5f, 1.5f, -2.0f, -2.0f, -2.0f, -2.0f, 7.0f};
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (!sameBits(expanded[i], want[i])) {
            report("expand_details", false, "mismatch at " + std::to_string(i));
            return;
        }
    }
    std::vector<float> expanded8(8, 0.0f);
    st = engine::qsa_expand_scores(bs, 2, 8, expanded8.data(), 4, 7.0f, kCustomTask);
    if (!st.ok()) {
        report("expand_details", false, qsaText(st));
        return;
    }
    for (std::uint32_t c = 0; c < 8; ++c) {
        const float wantV = c < 4 ? 1.5f : -2.0f;
        if (!sameBits(expanded8[c], wantV)) {
            report("expand_details", false, "full-block expand mismatch at " + std::to_string(c));
            return;
        }
    }
    report("expand_details", true, "");
}

// ---- 真值锚点（llama-debug 1.1.1 多层 dump；dump 不存在则 SKIP） ----
//
// 来源：.worktrees/G05/.runs/G05/qsa-multitok.out（Metal -ngl 99，prompt
// "hello world how are you"（5 token）、-n 1；命令与 REPORT 一致）。首个 ATTN 层
// 是层 3：
//   indexer_k_raw-3 = MUL_MAT(...) = {128, 5, 1, 1}（raw k，f32，未归一未旋转）
//   node_485 = SCALE(成员相加…) = {128, 2, 1, 1}（= 源码 :621 pooled，norm 之前；
//   节点号取 norm-3=RMS_NORM(node_485) 的输入名，实际名以 dump 为准）
//   pooled 的块 0 = 前 4 个 token 的 raw k（f16 cache 舍入后）按成员升序均值 ×1/4。
//   注：1.1.1 用 n_blocks=ceil(n_kv/r)=2 把尾块也池化，尾块成员全是 cell 0
//   （blk_cells=[0,1,2,3,0,0,0,0]，dump `RESHAPE(leaf_97{4,2})` sum=6）且被
//   +1e9 bias 遮掉；我方只池化整块（n_blocks=n_kv/r=1），尾块由 +1e9 展开等价处理。
// 判定：用 dump 打印的 raw k（首/末 3 列，共 6 维）构造输入跑 qsa_pool，块 0 的
// 池化结果与 dump 的 pooled 块 0 逐元素比，容差 2e-3（dump 的 pooled 是 f16 cache
// 舍入后的均值：f16 相对半 ulp 2^-11 × |k|≤3.4 ≈ 1.7e-3，加 4 位小数打印 ±5e-5）；
// 同时断言 dump 的尾块池化值 == token 0 的 raw k（±2e-3），把 1.1.1 的 ceil 尾块
// 结构钉进证据（我方不产生该块，等价性见上）。
constexpr double kDumpTol = 2.0e-3;

bool dumpRowLike(const std::string& line) {
    const std::size_t b = line.find_first_not_of(" \t");
    if (b == std::string::npos || line[b] != '[') {
        return false;
    }
    return line.find_first_of("0123456789") != std::string::npos;
}

std::vector<float> dumpRowFloats(const std::string& line) {
    std::vector<float> out;
    std::string token;
    auto flush = [&]() {
        const std::size_t b = token.find_first_not_of(" \t");
        if (b != std::string::npos) {
            const std::size_t e = token.find_last_not_of(" \t");
            const std::string t = token.substr(b, e - b + 1);
            if (t.find_first_of("0123456789") != std::string::npos) {
                char* end = nullptr;
                const float v = std::strtof(t.c_str(), &end);
                if (end != t.c_str()) {
                    out.push_back(v);
                }
            }
        }
        token.clear();
    };
    for (const char ch : line) {
        if (ch == ',' || ch == '[' || ch == ']') {
            flush();
        } else {
            token.push_back(ch);
        }
    }
    flush();
    return out;
}

bool dumpParseNode(const std::vector<std::string>& lines, std::size_t at,
                   std::vector<std::vector<float>>& rows) {
    for (std::size_t i = at + 1; i < lines.size(); ++i) {
        if (lines[i].find("sum =") != std::string::npos) {
            break;
        }
        if (dumpRowLike(lines[i])) {
            rows.push_back(dumpRowFloats(lines[i]));
        }
    }
    return !rows.empty();
}

void caseDumpTruthAnchor() {
    const char* env = std::getenv("G05_QSA_DUMP");
#ifdef G05_REPO_ROOT
    const std::string defaultPath = std::string(G05_REPO_ROOT) + "/.runs/G05/qsa-multitok.out";
#else
    const std::string defaultPath = ".runs/G05/qsa-multitok.out";
#endif
    const std::string path = (env != nullptr && env[0] != '\0') ? env : defaultPath;
    std::ifstream in(path);
    if (!in) {
        std::printf("SKIP dump_truth_anchor_l3_pool（dump 不存在: %s）\n", path.c_str());
        return;
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        lines.push_back(line);
    }
    std::size_t rawAt = lines.size();
    std::size_t norm3At = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].find("indexer_k_raw-3 = (f32)") != std::string::npos) {
            rawAt = i;
        }
        if (lines[i].find("norm-3 = (f32)") != std::string::npos &&
            lines[i].find("RMS_NORM(node_") != std::string::npos) {
            norm3At = i;
        }
    }
    if (rawAt == lines.size() || norm3At == lines.size()) {
        std::printf("SKIP dump_truth_anchor_l3_pool（dump 缺层 3 节点: %s）\n", path.c_str());
        return;
    }
    std::vector<std::vector<float>> rawRows;
    if (!dumpParseNode(lines, rawAt, rawRows) || rawRows.size() != 5) {
        report("dump_truth_anchor_l3_pool", false, "indexer_k_raw-3 解析失败（期望 5 行）");
        return;
    }
    const std::size_t nmStart = lines[norm3At].find("RMS_NORM(node_");
    const std::string nodeName =
        lines[norm3At].substr(nmStart + 9, lines[norm3At].find('{', nmStart) - (nmStart + 9));
    std::size_t scaleAt = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].find(" " + nodeName + " = (f32)") != std::string::npos &&
            lines[i].find("SCALE(") != std::string::npos) {
            scaleAt = i;
        }
    }
    std::vector<std::vector<float>> pooledRows;
    if (scaleAt == lines.size() || !dumpParseNode(lines, scaleAt, pooledRows) ||
        pooledRows.size() != 2) {
        report("dump_truth_anchor_l3_pool", false,
               "pooled 节点（" + nodeName + "）解析失败（期望 2 行）");
        return;
    }
    for (const auto& r : rawRows) {
        if (r.size() != 6) {
            report("dump_truth_anchor_l3_pool", false, "indexer_k_raw-3 行宽不是 6");
            return;
        }
    }
    for (const auto& r : pooledRows) {
        if (r.size() != 6) {
            report("dump_truth_anchor_l3_pool", false, "pooled 行宽不是 6");
            return;
        }
    }

    // 6 维 = dump 打印的首 3 列（d=0..2）与末 3 列（d=125..127），按顺序拼接。
    constexpr std::uint32_t kDim = 6;
    constexpr std::uint32_t kNkv = 5;
    constexpr std::uint32_t kRatio = 4;
    std::vector<float> kRaw(static_cast<std::size_t>(kNkv) * kDim);
    for (std::uint32_t t = 0; t < kNkv; ++t) {
        for (std::uint32_t d = 0; d < kDim; ++d) {
            kRaw[t * kDim + d] = rawRows[t][d];
        }
    }
    Fixture f;
    BufferId kId = 0;
    BufferId pId = 0;
    float* k = nullptr;
    float* p = nullptr;
    std::string failure;
    if (!allocSentinel(f.pool, kRaw.size(), kId, k, failure) ||
        !allocSentinel(f.pool, kDim, pId, p, failure)) {
        report("dump_truth_anchor_l3_pool", false, failure);
        return;
    }
    std::memcpy(k, kRaw.data(), kRaw.size() * sizeof(float));
    const QsaStatus st =
        engine::qsa_pool(f.cache, f.queues, kId, pId, kDim, kNkv, kRatio, kCustomTask);
    if (!st.ok()) {
        report("dump_truth_anchor_l3_pool", false, "qsa_pool failed: " + qsaText(st));
        f.pool.release(kId, kTask);
        f.pool.release(pId, kTask);
        return;
    }
    if (!checkSentinel(p, kDim, "pooled", failure)) {
        report("dump_truth_anchor_l3_pool", false, failure);
        return;
    }
    // 1) 块 0（整块，token 0..3 均值）逐元素对 dump pooled 块 0。
    for (std::uint32_t d = 0; d < kDim; ++d) {
        const float dumpV = pooledRows[0][d];
        const double diff = std::fabs(static_cast<double>(p[d]) - static_cast<double>(dumpV));
        if (diff > kDumpTol) {
            report("dump_truth_anchor_l3_pool", false,
                   "block0 d=" + std::to_string(d) + " ours=" + std::to_string(p[d]) +
                       " dump=" + std::to_string(dumpV) + " diff=" + std::to_string(diff));
            return;
        }
    }
    // 2) 1.1.1 尾块池化值 == token 0 的 raw k（f16 舍入；尾块被 +1e9 遮掉）。
    for (std::uint32_t d = 0; d < kDim; ++d) {
        const double diff = std::fabs(static_cast<double>(pooledRows[1][d]) -
                                      static_cast<double>(rawRows[0][d]));
        if (diff > kDumpTol) {
            report("dump_truth_anchor_l3_pool", false,
                   "tail block d=" + std::to_string(d) + " pooled=" +
                       std::to_string(pooledRows[1][d]) + " raw0=" +
                       std::to_string(rawRows[0][d]));
            return;
        }
    }
    f.pool.release(kId, kTask);
    f.pool.release(pId, kTask);
    report("dump_truth_anchor_l3_pool", true, "");
}

}  // namespace

int main() {
    {
        Fixture probe;
        if (probe.device.deviceName().empty() || !probe.device.available()) {
            std::fprintf(stderr, "FAIL: Metal device unavailable: %s\n",
                         probe.device.reason().c_str());
            return a04::kExitTestFailure;
        }
        std::printf("device=%s\n", probe.device.deviceName().c_str());
    }

    caseHandAnchor();
    caseHandAnchorRelu();
    caseReferenceFullBlocks();
    caseToleranceReference();
    caseMainDim128(true);
    caseMainDim128(false);
    caseUnfullTailNotPooled();
    caseNoFullBlock();
    caseTieEqualBlocks();
    caseTieHigherBlock();
    caseTieNegativeInf();
    caseWidthBoundaries();
    caseDeterminism();
    caseIllegal();
    caseExpandDetails();
    caseDumpTruthAnchor();

    std::printf("cases=%d failures=%d\n", g_cases, g_failures);
    if (g_cases == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
