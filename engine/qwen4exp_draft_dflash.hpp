// engine/qwen4exp_draft_dflash.hpp —— I05：DFlash2 特征提取、块预测与草稿源（dflash）。
//
// 权威设计：docs/engine/design/I-engine.md v2 §3.3（I05 DFlash2：特征层
// target_layer_ids=[19,23,27,31,35]、block_size=8、mask_token_id=248077、独立权重
// 与独立 KV、不混 MTP 状态）；任务卡 docs/engine/tasks/I.md I05 行；验收：按配置
// 确认特征层、块大小和掩码；不混用 MTP 状态。接口：engine/qwen4exp_draft.hpp
// （DraftSource / PromptState / DraftBlock）。
//
// 模型实情（对照 sglang `srt/models/dflash.py` 的 DFlash2DraftModel 与
// `srt/speculative/dflash_worker_v2.py`；本仓模型 config.json + model.safetensors）：
//   - 草稿模型是独立的小模型：5 层 GQA（16 q 头 / 2 kv 头 / head_dim=128、sliding
//     window=2048、每层 attention_conv + mlp_conv 分组动态深度卷积、SwiGLU MLP），
//     没有自己的 embedding / lm_head（复用主模型的 token_embd 与 output）。
//   - 特征提取：主模型 target_layer_ids 五层的 hidden（各 [T, 2048]）按层号顺序
//     concat 成 [T, 10240] → fc.weight [2048, 10240] → hidden_norm（RMSNorm）→
//     上下文特征 [T, 2048]。这五层 hidden 作为「上下文 KV」：每层用 k_proj/v_proj
//     投影（k 过 k_norm + rope）写进草稿模型自己的 KV（不写主模型 KV、不读 MTP）。
//   - 块预测（一次前向、非自回归）：输入块长度 block_size=8，行 0 = anchor（主模型
//     对位置 p 的贪心 token，位置 p），行 1..7 = mask_token_id（248077，位置
//     p+1..p+7）；因果 sliding 注意力看「上下文 KV（位置 0..p-1）+ 块内 KV」；
//     输出 hidden 行 1..7 → 主模型 lm_head top-16 候选（unary logits）→
//     candidate_selector（hidden_projection 256 + predecessor/successor codebook
//     [248320,256]，K=16 格点按贪心走一条路径）→ 7 个预测 token。
//   - DraftBlock 口径（与 I02 verifier 的 D[0]=位置 p 对齐）：tokens =
//     [anchor, d1..d7]，block_len = block_size（含 anchor）；「预测」的新位是后
//     block_len-1 位。confidence[0] = 1.0（anchor 是主模型自己的 argmax），
//     confidence[i] = 该位在 selector 行（K=16 候选）上的 softmax 概率（源私有）。
//
// 前向实现：纯 CPU（标准库 + 复用 compiler/json 读 config/safetensors），不链
// runtime/Metal、不碰 runtime/*（任务写锁）；权重 BF16/F32 主机直读、F32 累加。
// 性能不在本卡验收（I07 调）；5 层 sliding 注意力按通用实现支持任意 head_dim。
//
// 不混 MTP 状态（I.md 要求）：本模块不读 MTP 侧车任何张量、不引用 MTP 类型/开关/
// 缓冲；上下文 KV 与 anchor 只属于本 DFlashDraftSource 实例，clear_context() 即清空。
//
// 开关：环境变量 QWEN4EXP_DRAFT_DFLASH=1 开（默认关，只认恰好 "1"，口径照
// QWEN4EXP_DRAFT_LOOKUP）。关态 available()==false、draft() 首行返回空块。
// 测试/集成方可 DFlashDraftConfig{require_env=false} 显式开启。
//
// 隐私红线：上下文特征只来自本会话主模型前向的中间层（append_context_features 由
// 调用方喂本会话导出的 hidden），不跨会话；draft() 不写任何输出/日志/文件，候选在
// I02 验证器确认前不外发。
//
// 拒收（draft() 返回空块，不报错、不阻塞）：开关关 / 未加载 / hooks 未设 / 配置非法；
// position != tokens_seen.size()；anchor 未设或 anchor 位置 != position；anchor token
// 越界；上下文特征长度 != position（缺特征或特征错位）；权重/配置校验失败。
#ifndef ENGINE_QWEN4EXP_DRAFT_DFLASH_HPP
#define ENGINE_QWEN4EXP_DRAFT_DFLASH_HPP

#include "qwen4exp_draft.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

class Qwen4expPlan;
struct Qwen4expWeights;

// 模型默认常量（真模型 qwen4-35b-a3b-dflash2/config.json；合成测试可改字段）。
inline constexpr std::uint32_t kDflashBlockSize = 8;
inline constexpr std::uint32_t kDflashHidden = 2048;
inline constexpr std::uint32_t kDflashVocab = 248320;
inline constexpr std::uint32_t kDflashMaskTokenId = 248077;
inline constexpr std::uint32_t kDflashNumLayers = 5;
inline constexpr std::uint32_t kDflashNumHeads = 16;
inline constexpr std::uint32_t kDflashNumKvHeads = 2;
inline constexpr std::uint32_t kDflashHeadDim = 128;
inline constexpr std::uint32_t kDflashIntermediate = 6144;
inline constexpr std::uint32_t kDflashSelectorRank = 256;
inline constexpr std::uint32_t kDflashSelectorTopK = 16;
inline constexpr std::uint32_t kDflashConvKernelSize = 2;
inline constexpr std::uint32_t kDflashConvGroupSize = 16;
inline constexpr std::uint32_t kDflashSlidingWindow = 2048;
inline constexpr float kDflashRmsNormEps = 1e-6f;
inline constexpr float kDflashRopeTheta = 10000000.0f;

// 草稿模型配置（从 config.json 解析；字段含义见文件头）。
struct DFlashModelConfig {
    std::uint32_t hidden_size = kDflashHidden;
    std::uint32_t vocab_size = kDflashVocab;
    std::uint32_t num_layers = kDflashNumLayers;
    std::uint32_t intermediate_size = kDflashIntermediate;
    std::uint32_t num_attention_heads = kDflashNumHeads;
    std::uint32_t num_key_value_heads = kDflashNumKvHeads;
    std::uint32_t head_dim = kDflashHeadDim;
    float rms_norm_eps = kDflashRmsNormEps;
    float rope_theta = kDflashRopeTheta;
    std::uint32_t sliding_window = kDflashSlidingWindow;
    bool is_causal = true;
    std::uint32_t block_size = kDflashBlockSize;
    std::vector<std::uint32_t> target_layer_ids = {19, 23, 27, 31, 35};
    std::uint32_t mask_token_id = kDflashMaskTokenId;
    std::uint32_t conv_kernel_size = kDflashConvKernelSize;
    std::uint32_t conv_group_size = kDflashConvGroupSize;
    std::uint32_t selector_rank = kDflashSelectorRank;
    std::uint32_t selector_top_k = kDflashSelectorTopK;
    float output_multiplier = 1.0f;
    bool final_logit_softcapping_enabled = false;
    float final_logit_softcapping = 0.0f;
    bool has_embed_tokens = false;
    std::string projector_type;  // 必须为空（projector_type:null → 用 fc）
};

// 配置合法性（形状/范围自洽；reason 非空时写原因）。合法 → true。
bool dflash_model_config_valid(const DFlashModelConfig& cfg, std::string* reason = nullptr);

// 解析 config.json 文本（compiler/json）。失败返回 false 并写 err。
bool dflash_parse_config_json(std::string_view text, DFlashModelConfig* out,
                              std::string* err = nullptr);

// 读 model_dir/config.json 并解析。
bool load_dflash_config(const std::string& model_dir, DFlashModelConfig* out,
                        std::string* err = nullptr);

// ---------------------------------------------------------------------------
// 权重：safetensors 只读加载 + 校验
// ---------------------------------------------------------------------------

enum class DFlashDtype : std::uint8_t { F32 = 0, BF16 = 1 };

// 一个张量的视图（data 指向 DFlashWeights::storage 或合成测试自己持有的内存）。
struct DFlashTensor {
    std::string name;
    DFlashDtype dtype = DFlashDtype::F32;
    std::vector<std::uint32_t> shape;
    const std::uint8_t* data = nullptr;
    std::uint64_t bytes = 0;

    std::uint64_t elements() const;
};

struct DFlashWeights {
    DFlashModelConfig config;
    std::vector<DFlashTensor> tensors;
    std::vector<std::uint8_t> storage;  // load_dflash_weights 拥有的数据区（BF16 原始字节）

    const DFlashTensor* find(std::string_view name) const;
    void clear();
};

// 形状/类型/必需张量校验：fc.weight [hidden, num_layers*hidden]（10240 = 5×2048）、
// hidden_norm/norm [hidden]、candidate_selector.*、5 层全部权重（q/k/v/o、q_norm/
// k_norm、gate/up/down、attention_conv/mlp_conv 的 base_kernel 与 kernel_projection）。
// 任何缺失/形状不符/类型不支持（只收 F32/BF16）→ false + err。
bool dflash_validate_weights(const DFlashWeights& w, std::string* err = nullptr);

// 读 model_dir/config.json + model_dir/model.safetensors（safetensors：8 字节小端
// 头长 + JSON 头 + 数据区；只支持 F32/BF16）。成功时 out 被填满（先清空）；失败
// out 清空并写 err。不联网、不写文件。
bool load_dflash_weights(const std::string& model_dir, DFlashWeights* out,
                         std::string* err = nullptr);

// ---------------------------------------------------------------------------
// 主模型复用钩子（DFlash 无自己的 embedding / lm_head）
// ---------------------------------------------------------------------------

// embed_row(ctx, token_id, out[hidden])：取主模型 token_embd 的行。
// lm_head(ctx, hidden[hidden], logits[vocab])：主模型 output 头的 logits。
struct DFlashTargetHooks {
    void* ctx = nullptr;
    bool (*embed_row)(void* ctx, std::int32_t token_id, float* out) = nullptr;
    bool (*lm_head)(void* ctx, const float* hidden, float* logits) = nullptr;
};

// 用主模型 Qwen4expWeights 的 token_embd_host / output_host 构造 hooks（Q8_0 或 F32
// 行；CPU 解码）。out_ctx 由调用方持有，生命周期须覆盖 hooks 的使用期。
struct DFlashQwen4expTarget {
    const Qwen4expWeights* weights = nullptr;
    std::uint32_t hidden = 0;
    std::uint32_t vocab = 0;
};
void dflash_target_hooks_qwen4exp(const Qwen4expWeights& weights, std::uint32_t hidden,
                                  std::uint32_t vocab, DFlashQwen4expTarget* out_ctx,
                                  DFlashTargetHooks* out_hooks);

// ---------------------------------------------------------------------------
// 前向：特征投影 + 上下文 KV + 块预测（纯 CPU）
// ---------------------------------------------------------------------------

// fc 投影 + hidden_norm：[tokens, num_target_layers*hidden] → [tokens, hidden]。
// concat 顺序 = cfg.target_layer_ids 顺序（第 k 段占列 [k*hidden, (k+1)*hidden)）。
// 手算参照（逐位）：out[t,r] = hidden_norm_w[r] * (raw / rms(raw))，
//   raw = Σ_c fc[r,c] * x[t,c]（c 升序、F32 累加）。
bool dflash_project_features(const DFlashModelConfig& cfg, const DFlashTensor& fc,
                             const DFlashTensor& hidden_norm, const float* concat_features,
                             std::uint32_t tokens, float* out_hidden, std::string* err = nullptr);

// 前向引擎（持每层上下文 KV，随 append_context 增长；只属于一个会话）。
class DFlashForward {
public:
    DFlashForward() = default;

    // 绑定配置与权重（解析全部必需张量指针）。w 须比 *this 活得久。
    bool init(const DFlashModelConfig& cfg, const DFlashWeights* w, std::string* err = nullptr);

    const DFlashModelConfig& config() const { return cfg_; }

    // 特征投影（见 dflash_project_features）。
    bool project_features(const float* concat_features, std::uint32_t tokens, float* out_hidden,
                          std::string* err = nullptr) const;

    // 追加上下文特征：位置必须是连续的 [pos_start, pos_start+tokens)，pos_start 必须
    // == context_length()（不允许跳位/覆盖）。成功后才更新 context_length。
    bool append_context(const float* concat_features, std::uint32_t tokens, std::uint32_t pos_start,
                        std::string* err = nullptr);

    // 清空上下文 KV（新会话/换会话）。
    void clear_context();

    std::uint32_t context_length() const { return ctx_len_; }

    // 块前向：输入 [anchor, mask×(block_tokens-1)]，位置 position..position+block_tokens-1；
    // 要求 position == context_length()；block_tokens==0 → block_size，否则 ∈ [2, block_size]
    // （块内因果 + 2-tap 零填充移位卷积 → 前 block_tokens 行的输出与整块前向的对应行
    //  逐位相同，尾块截断只算需要的行）。输出 out_hidden [block_tokens, hidden]。
    // K02（重叠实验，纯追加）：pad_rows > 0 表示位置 [ctx_len_, ctx_len_+pad_rows) 的上下文
    // KV 尚未知，按零向量占位（score 0、value 0）；此时要求 position == ctx_len_ + pad_rows。
    // pad_rows == 0 时与既有语义逐位相同（要求 position == context_length()）。
    bool forward_block(std::int32_t anchor_token, std::uint32_t position,
                       const DFlashTargetHooks& hooks, std::vector<float>* out_hidden,
                       std::string* err = nullptr, std::uint32_t block_tokens = 0,
                       std::uint32_t pad_rows = 0) const;

    // 块预测 → DraftBlock（source="dflash"）：tokens[0]=anchor，tokens[1..] = selector
    // 贪心路径；max_block==0 → block_size，否则 min(max_block, block_size)（≤ block_size）。
    // block_len = 实际预测位数（含 anchor）；只对需要的 slot 跑 lm_head top-k 与
    // selector（max_block < block_size 时少算尾 slot，不浪费）。要求同 forward_block。
    // pad_rows：K02 重叠实验的零占位上下文行数（要求 position == ctx_len_ + pad_rows；
    // 0 = 既有语义）。
    bool predict_block(std::int32_t anchor_token, std::uint32_t position,
                       const DFlashTargetHooks& hooks, DraftBlock* out,
                       std::string* err = nullptr, std::uint32_t max_block = 0,
                       std::uint32_t pad_rows = 0) const;

private:
    struct LayerTensors {
        const DFlashTensor* input_layernorm = nullptr;
        const DFlashTensor* post_attention_layernorm = nullptr;
        const DFlashTensor* q_proj = nullptr;
        const DFlashTensor* k_proj = nullptr;
        const DFlashTensor* v_proj = nullptr;
        const DFlashTensor* o_proj = nullptr;
        const DFlashTensor* q_norm = nullptr;
        const DFlashTensor* k_norm = nullptr;
        const DFlashTensor* gate_proj = nullptr;
        const DFlashTensor* up_proj = nullptr;
        const DFlashTensor* down_proj = nullptr;
        const DFlashTensor* attn_conv_base = nullptr;
        const DFlashTensor* attn_conv_proj = nullptr;
        const DFlashTensor* mlp_conv_base = nullptr;
        const DFlashTensor* mlp_conv_proj = nullptr;
    };

    bool bound_ = false;
    DFlashModelConfig cfg_;
    const DFlashWeights* w_ = nullptr;
    const DFlashTensor* fc_ = nullptr;
    const DFlashTensor* hidden_norm_ = nullptr;
    const DFlashTensor* norm_ = nullptr;
    const DFlashTensor* selector_hidden_projection_ = nullptr;
    const DFlashTensor* selector_predecessor_ = nullptr;
    const DFlashTensor* selector_successor_ = nullptr;
    std::vector<LayerTensors> layers_;
    // 每层上下文 KV：布局 [ctx_pos][kv_head][head_dim]（f32）。
    std::vector<std::vector<float>> ctx_k_;
    std::vector<std::vector<float>> ctx_v_;
    std::uint32_t ctx_len_ = 0;
};

// ---------------------------------------------------------------------------
// DFlashDraftSource：DraftSource 实现（开关 QWEN4EXP_DRAFT_DFLASH，默认关）
// ---------------------------------------------------------------------------

struct DFlashDraftConfig {
    std::string model_dir;      // config.json + model.safetensors 所在目录
    std::uint32_t max_block = 0;  // 0 = 用 config.block_size；否则 min(max_block, block_size)
    bool require_env = true;    // true：仅 QWEN4EXP_DRAFT_DFLASH=1 时可用；false：显式开启
};

// 开关：QWEN4EXP_DRAFT_DFLASH 恰为 "1" → true（其余含未设置 → false）。每次现读环境。
bool dflash_draft_env_enabled();

class DFlashDraftSource final : public DraftSource {
public:
    explicit DFlashDraftSource(DFlashDraftConfig cfg = {});
    ~DFlashDraftSource() override;

    DFlashDraftSource(const DFlashDraftSource&) = delete;
    DFlashDraftSource& operator=(const DFlashDraftSource&) = delete;

    // 读 cfg.model_dir 的 config.json + model.safetensors 并校验。失败保持不可用。
    bool load(std::string* err = nullptr);

    // 挂外部权重（合成测试/调用方已加载；w 须比 source 活得久）并校验。
    bool attach_weights(const DFlashModelConfig& cfg, const DFlashWeights* w,
                        std::string* err = nullptr);

    // 主模型复用钩子（embedding / lm_head）；未设则不可用、draft 返回空块。
    void set_target_hooks(const DFlashTargetHooks& hooks);

    // 主模型对位置 position 的贪心 token（anchor）：draft() 只在 st.position ==
    // position 时用它；不匹配/未设 → 空块（防状态错位/混用）。
    void set_anchor_token(std::int32_t token, std::uint32_t position);

    // 追加本会话主模型导出的五层特征：concat_features [tokens, num_target_layers*
    // hidden]（层序 = cfg.target_layer_ids），对应位置 pos_start..pos_start+tokens-1。
    bool append_context_features(const float* concat_features, std::uint32_t tokens,
                                 std::uint32_t pos_start, std::string* err = nullptr);

    void clear_context();

    // DraftSource：name()=="dflash"；draft 只读 PromptState、不改主会话/上下文；
    // 同输入两次调用逐位相同；未命中/不可用/拒收 → 默认构造空块。
    std::string name() const override;
    DraftBlock draft(const PromptState& st, const Qwen4expPlan& plan,
                     std::string_view task = "i.draft") override;
    std::uint32_t max_block() const override;
    bool available() const override;

    // K02（重叠实验，纯追加）：按「假设的下一轮状态」产草稿——只读、不改本对象任何状态
    // （可在后台线程与主线程的 verify（GPU）并发调用；调用方保证期间没有 append_context
    // 在写上下文）。position_hat >= context_length()；缺的上下文行（
    // [context_length(), position_hat)）按零向量占位（score 0 / value 0，见 forward_block
    // 的 pad_rows）。anchor_hat = 假设的主模型下一轮 anchor。不可用/越界/position_hat 落后
    // 于上下文 → 返回空块。结果确定性（同输入两次逐位相同）。
    DraftBlock speculative_draft(std::uint32_t position_hat, std::int32_t anchor_hat,
                                 std::string_view task = "k02.spec") const;

    const DFlashModelConfig& config() const { return model_cfg_; }
    const DFlashForward& forward() const { return fwd_; }

private:
    DFlashDraftConfig cfg_;
    DFlashModelConfig model_cfg_;
    bool config_valid_ = false;
    bool weights_valid_ = false;
    bool hooks_set_ = false;
    std::unique_ptr<DFlashWeights> owned_weights_;
    DFlashForward fwd_;
    DFlashTargetHooks hooks_;
    bool anchor_set_ = false;
    std::int32_t anchor_token_ = 0;
    std::uint32_t anchor_position_ = 0;
    std::uint32_t max_block_ = 0;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_DRAFT_DFLASH_HPP
