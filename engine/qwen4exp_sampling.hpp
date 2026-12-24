// engine/qwen4exp_sampling.hpp —— I06：采样策略（温度 / top-k / top-p / 随机源）与
// 投机拒绝校正。
//
// 权威设计：docs/engine/design/I-engine.md v3.1 §4（§4.1 现状与缺口、§4.2 每策略一实例、
// §4.3 概率校验用例、§4.4 采样验证器接口定稿）。任务卡：docs/engine/tasks/I.md I06
// 「分别接温度、top-k、top-p、随机源与投机拒绝校正」（验收：每策略一实例；校验概率、
// 零概率和拒绝分布，证明不足回普通采样）。
//
// 口径（定稿，写死）：
//   1) 策略组合顺序：温度（logits/T）→ softmax → top-k（保留最大 k 个，并列小索引优先，
//      其余置 0，重归一）→ top-p（按概率降序保留累积 >= p 的最小集合，至少 1 个，其余
//      置 0，重归一）。top_k==0 / top_p>=1 表示该策略关闭。temperature==0 按设计 §4.2
//      走贪心（每个位置回退贪心 argmax，不消费随机数）。
//   2) 随机源：RandomSource（std::mt19937_64 + 手动 53 位 uniform，种子注入）——
//      同 seed 同策略逐位可复现（A/B 与重跑的前提）。
//   3) 投机拒绝校正（设计 §4.4）：草稿源只给单一候选 token（DraftBlock.tokens）与
//      源私有 confidence，无法构成 vocab 上的完整 q_d；**集成路径的草稿分布口径 =
//      点质量 q_d = δ_{D[i]}**（confidence 不参与拒绝校正，语义留给 I07 自适应）。
//      点质量下标准拒绝校正（接受概率 min(1, p_t(x)/q_d(x)) = p_t(x)；拒绝位从
//      归一化 max(p_t − q_d, 0) = p_t 条件于 != x 重采样）与「耦合步」等价：
//      抽 1 个 u，y = inverseCdf(p_t, u)，accepted = (y == D[i])，token = y。
//      —— 接受概率 = p_t(D[i])；拒绝时 y 的分布 = 归一化 max(p_t − δ_D[i], 0)；
//      —— 同 seed 下「投机采样」与「逐步采样」在每个产出位置恰好各抽 1 个 u，消费次序
//         严格一致 → token 序列逐位相同（I06 验收 3）。
//   4) 通用 SpecRejectSampler::step(p_t, q_d, x, rng) 支持任意 q_d（合成分布校验用）：
//      接受概率 = q_d(x) > 0 ? min(1, p_t(x)/q_d(x)) : 0（**q_d(x)==0 且 p_t(x)>0 时
//      接受概率按 0 写死：必拒**，设计 §4.3；从 max(p_t − q_d, 0) 归一重采样，此时
//      残差 = p_t 去掉 x 位）；q_d = δ_x 时与 coupledStep 同分布。
//   5) 不足回普通采样 / 回退（写死并有负例）：
//      - 目标分布退化（logits 含 NaN/±inf、全 -inf、softmax 和 <= eps、温度非法/溢出、
//        top-p 配置非法）→ buildDistribution 返回 false → **回退贪心 argmax**
//        （argmaxSanitized：NaN 视为 -inf，并列小索引优先，全无效取 token 0；不消费
//        随机数；投机与逐步同规则 → 仍逐位对齐）。
//      - 拒绝残差质量 <= kQwen4expSamplingEps 或非有限（数值不足）→ **回退普通采样**
//        （从 p_t 直接 inverseCdf 采样，fallback=true，不报错）。
//   6) 开关 QWEN4EXP_SAMPLING（默认 0）：只有 "1" 为开。开态下
//      generate_qwen4exp_spec（且 QWEN4EXP_SPEC=1）委托 generate_qwen4exp_spec_sampling；
//      关态（未设/其他）generate_qwen4exp_spec 行为与 I02 贪心逐位不变。
//      QWEN4EXP_SPEC=0 时仍委托 G10 greedy（零变化），与 QWEN4EXP_SAMPLING 无关。
//
// 写锁：本头 + qwen4exp_sampling.cpp（新）；qwen4exp_verify.{hpp,cpp}（mode 纯追加）；
// tests/engine/qwen4exp_sampling_test.cpp（新）；CMakeLists.txt 末尾追加。不改
// qwen4exp.cpp 主循环、不改 I01/I02 贪心语义、不改共享头 qwen4exp_draft.hpp。
#ifndef ENGINE_QWEN4EXP_SAMPLING_HPP
#define ENGINE_QWEN4EXP_SAMPLING_HPP

#include "qwen4exp.hpp"
#include "qwen4exp_verify.hpp"

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// 概率和 / 残差质量的下限（低于它视为数值不足）。
inline constexpr float kQwen4expSamplingEps = 1e-12f;

// 开关 QWEN4EXP_SAMPLING：只认 "1" 为开；未设/空/其他为关（每次现读 env）。
bool qwen4exp_sampling_enabled();

// ---------------------------------------------------------------------------
// 配置与随机源
// ---------------------------------------------------------------------------

struct SamplingConfig {
    float temperature = 1.0f;  // >0 为温度采样；==0 走贪心（回退 argmax）；<0/NaN 视为非法
    std::uint32_t top_k = 0;   // 0 = 关闭；1 = 点质量在 argmax；>vocab 等价于 vocab
    float top_p = 1.0f;        // (0,1] 有效；>=1 = 关闭；(0,1) 截断；<=0/>1/NaN 非法
};

// 种子可复现的随机源：std::mt19937_64 + 手动 53 位 uniform（不依赖实现定义的
// uniform_real_distribution）。nextUniform() ∈ [0,1)；draws() 记累计抽取次数。
class RandomSource {
public:
    explicit RandomSource(std::uint64_t seed = 0);
    void reseed(std::uint64_t seed);
    double nextUniform();
    std::uint64_t seed() const { return seed_; }
    std::uint64_t draws() const { return draws_; }

private:
    std::mt19937_64 gen_;
    std::uint64_t seed_ = 0;
    std::uint64_t draws_ = 0;
};

// ---------------------------------------------------------------------------
// 每策略一实例（I.md 要求）
// ---------------------------------------------------------------------------

// 温度策略：scaled[i] = logits[i] / T。T<=0 / 非有限 / logits 含非有限 / 结果溢出 → false
// （调用方回退贪心；temperature==0 即设计 §4.2 的「温度 0 → argmax」）。
class TemperatureSampler {
public:
    explicit TemperatureSampler(float temperature = 1.0f);
    float temperature() const { return temperature_; }
    bool apply(const float* logits, std::uint32_t vocab, std::vector<float>& scaled) const;

private:
    float temperature_;
};

// top-k 策略：保留概率最大的 k 个（并列时小索引优先），其余置 0，重归一。
// k==0 或 k>=vocab → 不截断（恒等）；k==1 → 点质量在 argmax。
class TopKSampler {
public:
    explicit TopKSampler(std::uint32_t k = 0);
    std::uint32_t k() const { return k_; }
    bool apply(std::vector<float>& probs, std::uint32_t vocab, bool* truncated = nullptr) const;

private:
    std::uint32_t k_;
};

// top-p（nucleus）策略：按概率降序累加，保留累积 >= p 的最小集合（至少 1 个），其余
// 置 0，重归一。p >= 1 → 不截断；p <= 0 / p > 1 / NaN → false（回退贪心）。
class TopPSampler {
public:
    explicit TopPSampler(float p = 1.0f);
    float p() const { return p_; }
    bool apply(std::vector<float>& probs, std::uint32_t vocab, bool* truncated = nullptr) const;

private:
    float p_;
};

// 投机拒绝校正实例（设计 §4.3/§4.4；口径见文件头 3)、4)、5)）。
class SpecRejectSampler {
public:
    struct StepResult {
        bool accepted = false;     // 草稿 token 是否被接受
        std::int32_t token = 0;    // 实际产出 token：接受时 = 草稿 token；拒绝时 = 重采样 token
        bool fallback = false;     // true = 不足回普通采样（残差质量 <= eps / 非有限 / p 非法）
        double accept_prob = 0.0;  // 理论接受概率（观测量）
    };

    // 通用拒绝校正（q_d 任意分布；draft_token 已从 q_d 抽出）：
    //   accept_prob = q[x] > 0 && p[x] > 0 ? min(1, p[x]/q[x]) : 0（q[x]==0 → 必拒）
    //   u1 < accept_prob → 接受 x；否则从归一化 max(p − q, 0) 重采样（u2）。
    //   残差质量 <= eps / 非有限 → 回退普通采样：从 p 采样（u2），fallback=true。
    //   前置：p、q 长度相同、非负、和 ≈ 1（非法 → fallback，token = 贪心 argmax）。
    StepResult step(const std::vector<float>& p, const std::vector<float>& q,
                    std::int32_t draft_token, RandomSource& rng) const;

    // 耦合步（q_d = δ_x 点质量）：抽 1 个 u；y = inverseCdf(p, u)；accepted = (y == x)；
    // token = y；accept_prob = p[x]。与普通采样（同 u）逐位同 token。
    StepResult coupledStep(const std::vector<float>& p, std::int32_t draft_token,
                           RandomSource& rng) const;

    // 逆 CDF 采样：u ∈ [0,1)；返回首个使累计概率 > u 的索引（零概率位永不返回；
    // 数值尾部兜底取最后一个正概率位）。probs 须已归一。
    static std::int32_t inverseCdf(const std::vector<float>& probs, double u);

    // 贪心 argmax（回退用）：NaN 视为 -inf；并列小索引优先；全无效取 token 0。
    static std::int32_t argmaxSanitized(const float* logits, std::uint32_t vocab);
};

// ---------------------------------------------------------------------------
// 采样管线：持有各策略实例（每策略恰一实例）+ 随机源
// ---------------------------------------------------------------------------
class SamplingPipeline {
public:
    explicit SamplingPipeline(const SamplingConfig& config = SamplingConfig{},
                              std::uint64_t seed = 0);

    const SamplingConfig& config() const { return config_; }
    const TemperatureSampler& temperatureSampler() const { return temperature_; }
    const TopKSampler& topKSampler() const { return topK_; }
    const TopPSampler& topPSampler() const { return topP_; }
    const SpecRejectSampler& rejectSampler() const { return reject_; }
    RandomSource& random() { return random_; }
    const RandomSource& random() const { return random_; }
    std::uint64_t fallbacks() const { return fallbacks_; }

    // logits → p_t：温度 → softmax → top-k → top-p（截断后重归一）。
    // 返回 false = 分布退化 / 数值不稳 / 配置非法（NaN、±inf、全 -inf、和 <= eps、
    // 温度 <=0 或溢出、top-p 非法）→ 调用方回退贪心。
    bool buildDistribution(const float* logits, std::uint32_t vocab, std::vector<float>& probs);

    // 普通采样：抽 1 个 u → inverseCdf(p_t, u)。分布退化 → 回退贪心 argmax（不消费
    // 随机数），返回 false（token 仍有效）。
    bool samplePlain(const float* logits, std::uint32_t vocab, std::int32_t& token);

    // 投机耦合步（q_d = δ_draft）：buildDistribution → SpecRejectSampler::coupledStep。
    // 分布退化 → token = 贪心 argmax、accepted = (token == draft_token)、不消费随机数，
    // fallback=true。
    SpecRejectSampler::StepResult coupledStep(const float* logits, std::uint32_t vocab,
                                              std::int32_t draft_token);

private:
    SamplingConfig config_;
    TemperatureSampler temperature_;
    TopKSampler topK_;
    TopPSampler topP_;
    RandomSource random_;
    SpecRejectSampler reject_;
    std::vector<float> scratch_;
    std::uint64_t fallbacks_ = 0;
};

// ---------------------------------------------------------------------------
// 生成入口
// ---------------------------------------------------------------------------

struct Qwen4expSamplingOptions {
    SamplingConfig sampling;
    std::uint64_t seed = 0;            // 随机源种子
    bool collect_step_logits = false;  // 收集每个 emitted token 的预测 logits（逐位对拍）
};

// 普通采样（无投机）生成：G10 generate_qwen4exp 的采样版参照（逐步 T=1 append，每个
// 产出位置抽 1 个随机数；eos 不产出不消费、max_tokens 处最后 emitted token 不 append、
// 取消语义与 G10 一致）。out 复用 Qwen4expSpecResult（tokens/step_logits/finish_reason/
// stats/sampling_draws/sampling_fallbacks）；out.spec_active=false。
HybridStatus generate_qwen4exp_sample(rt::PipelineCache& cache, rt::QueueSet& queues,
                                      rt::BufferPool& pool, const Qwen4expPlan& plan,
                                      const Qwen4expWeights& weights, Qwen4expSession& session,
                                      const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                                      std::int32_t eos_id, std::uint32_t max_tokens,
                                      const Qwen4expSamplingOptions& options,
                                      Qwen4expSpecResult& out,
                                      const std::function<bool()>& should_cancel = {},
                                      std::string_view task = "i06.sample");

// 投机采样生成：generate_qwen4exp_spec 在 QWEN4EXP_SPEC=1 且 QWEN4EXP_SAMPLING=1 时
// 委托到这里（开关 QWEN4EXP_SPEC 仍由 generate_qwen4exp_spec 判）。循环/产出语义与 I02
// 贪心循环同构；区别只在 verify_draft 走 VerifyMode::Sampling、bonus/拒绝位从精确
// logits（commit 重放末步 / last_logits）采样。config.sampling 为 nullptr 时用默认
// SamplingConfig{}（温度 1.0，top-k/top-p 关）；seed = config.sampling_seed。
HybridStatus generate_qwen4exp_spec_sampling(rt::PipelineCache& cache, rt::QueueSet& queues,
                                             rt::BufferPool& pool, const Qwen4expPlan& plan,
                                             const Qwen4expWeights& weights,
                                             Qwen4expSession& session,
                                             const std::int32_t* prompt_ids,
                                             std::uint32_t prompt_tokens, std::int32_t eos_id,
                                             std::uint32_t max_tokens, DraftSource* source,
                                             const Qwen4expSpecConfig& config,
                                             Qwen4expSpecResult& out,
                                             const std::function<bool()>& should_cancel = {},
                                             std::string_view task = "i06.spec");

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_SAMPLING_HPP
