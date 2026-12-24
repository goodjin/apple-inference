// engine/qwen4exp_draft_mtp.hpp —— I04：MTP（nextn）侧车草稿源（v1 单位置，GGUF 侧车参数化）。
//
// 权威设计：docs/engine/design/I-engine.md v3/v3.1 §3.2（D4 定案：GGUF 侧车 32 张量参数化
// 为准：eh_proj 吃 concat、enorm/hnorm/hc_head_* + blk.40 的 24 张；MLX 侧车 76 张量的
// fc_hidden/fc_embedding 512 结构不实现）；公式来源：.runs/I-mtp-graph/report.md §2.1
// （deepseek4::graph_mtp 结构模板）；任务卡 docs/engine/tasks/I.md I04。
// 接口：engine/qwen4exp_draft.hpp（DraftSource / PromptState / DraftBlock）。
//
// 公式（逐段，T 个位置一次前向；与 b12977 的 common/speculative.cpp draft-mtp 对齐）：
//   输入 token 序列 t_0..t_{P-1}（= PromptState.tokens_seen，P = position）与
//   trunk 末位 hc 流历史 h_0..h_{P-2}（= last_hidden_ptr，[P-1, hc, n_embd] f32）。
//   MTP 在位置 j 的输入 = (hidden h_{j-1}, token t_j)，j = 0..P-1，其中位置 0 的
//   hidden 是**全零行**（llama.cpp draft-mtp 的 pending_h 初值 0.0f；位置 0 的 KV 由
//   (0, t_0) 算出，后续位置会 attend 它），j ≥ 1 用 h_{j-1}（截断右移一位）。
//   1) h_norm  = grouped RMSNorm（每流 2048 独立归一 + 每流 gamma hnorm[8192]）[P, hc, 2048]
//   2) e_norm  = RMSNorm(tok_embd[t_j], enorm[2048]) → repeat 到 hc 条流 [P, hc, 2048]
//      （tok_embd 取侧车自带的 token_embd.weight，与 b12977 的 draft 模型一致）
//   3) concat  = 每流 [e_norm(2048) ; h_norm 流 c(2048)] → [P, hc, 4096]
//   4) inpL    = eh_proj(concat)（[4096, 2048]）→ [P, hc, 2048]（blk.40 的残差流输入）
//   5) res_hc' = blk.40 一层：复用 run_qwen4exp_layer 的 ATTN 路径（QSA indexer + HC
//      mix/combine + MoE；侧车 blk.40 24 张量 → 单层 Qwen4expPlan + Qwen4expWeights）
//   6) mixed   = hc_head（hc_head_norm [8192] + hc_head_down [8192,256] + hc_head_up
//      [256,8192]，与主模型 output_hc_* 同款 hc_mix，w_inject=0）→ 末位 [2048]
//   7) logits  = output(侧车 output.weight) @ mixed → [248320]
//   8) DraftBlock{tokens=[argmax], confidence=[softmax p_max], source="mtp", block_len=1}
//
// 位置对齐（验收「隐藏层与位置对齐」）：draft() 在 st.position = P 时产位置 P 的候选
//   （D[0]，与 I02 验证器 D[0]=位置 p 约定一致）：它对应 llama.cpp draft-mtp 在
//   「刚采样出 t_{P-1}、pos0 = P-1」时的草稿调用（id_last = t_{P-1}，pending_h = h_{P-2}）。
//   所以 last_hidden_ptr 指向的是**已确认 token 除最后一个之外**的 trunk res_hc 行
//   h_0..h_{P-2}（T = P-1 行，形状 [P-1, hc, n_embd] f32，由 raw 导出钩子
//   Qwen4expLayerExport::raw_outs 从 trunk 末层取出并累计）；P == 1 时无历史行
//   （last_hidden_ptr 可为 0）。
//
// 私有 KV / 生命周期（验收「私钥 KV 缓冲的生命周期（draft 一次一清）」）：blk.40 的
//   QSA KV + indexer cache 用本源自己的 Qwen4expSession（max_ctx = cfg.max_ctx），
//   **不碰主会话**（PromptState 只有只读 tokens_seen + BufferId + position）。每次
//   draft() 开始先 clear（全零）、结束时再 clear：draft 之间零残留、KV 不随草稿轮增长
//   （v1 单位置：一次 draft 只前向一次，按历史位置 0..P-1 填私有 KV）。
//
// 侧车权重（32 张量，GGUF）：运行时无 Q4_0 内核（写锁不碰 runtime/*），加载时在 CPU 做
//   无损/有损转换后上传（dtype 见 §实现）：
//     - Q4_0 → Q4_1：value = d0*(q-8) = q*d0 + (-8*d0)，块布局同 nibble 序 → **精确**
//       （m = -8*d0 需 fp16 精确表示；不满足拒收）。用于 hc_ffn_down_inject / hc_ffn_up /
//       eh_proj / hc_head_down / hc_head_up / output。
//     - Q4_0 → Q4_K（仅 ffn_{gate,up,down}_exps：moe_experts 硬口径 Q4_K）：每个 256 元素
//       超块取 D = fp16(max_j |d0_j| / 63)，逐 32 子块 sc_j = round(|d0_j|/D)（1..63）、
//       m_j = sc_j（d0_j>0）或 round(7*sc_j/8)（d0_j<0，负标度等价于 (15-q0) 与 7a 偏移），
//       逐元素 q = round((v + dmin*m_j)/(D*sc_j)) 夹到 [0,15]。**有损**（权重 RMS 相对误差
//       ~1%，量化差导致的草稿差异在报告里记一致率）。
//     - token_embd.weight（Q4_0）：保留原始字节在主机内存，按行 CPU 解码（Q4_0 行解码）。
//     - Q8_0 / BF16 / F32：原样上传。
//
// 开关：QWEN4EXP_DRAFT_MTP=1 开（默认关，只认恰好 "1"，口径照 QWEN4EXP_DRAFT_LOOKUP）。
//   关态 available()==false、draft() 首行返回空块（零代码路径）。
//
// 拒收（draft() 返回默认构造空块，不报错、不阻塞）：开关关 / 未 load / 未绑定运行时 /
//   配置非法（max_block != 1、max_ctx == 0）；position == 0；tokens_seen.size() != position；
//   token 越界（<0 或 ≥ vocab）；position > max_ctx；P ≥ 2 时 last_hidden_ptr == 0；
//   主模型 plan 几何与侧车不符。
//
// 隐私红线：draft() 不写任何输出/日志/文件（源码无 printf/cout/fopen/ofstream 等）；
//   候选在验证器确认前不外发；只读 PromptState（tokens_seen 是 const 引用）。
#ifndef ENGINE_QWEN4EXP_DRAFT_MTP_HPP
#define ENGINE_QWEN4EXP_DRAFT_MTP_HPP

#include "qwen4exp.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_plan.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// v1 单位置：块长恒 1（不增长 draft KV，不做递推）。
inline constexpr std::uint32_t kMtpMaxBlock = 1;
// 私有 KV 容量默认值（历史位置上限：position ≤ max_ctx）。
inline constexpr std::uint32_t kMtpMaxCtxDefault = 4096;

struct MtpDraftConfig {
    std::string sidecar_path;  // mtp-*.gguf 路径
    std::uint32_t max_block = kMtpMaxBlock;      // 只支持 1（其它值 → 配置非法、不可用）
    std::uint32_t max_ctx = kMtpMaxCtxDefault;   // 私有 KV 容量（≥1）
    bool require_env = true;  // true：仅 QWEN4EXP_DRAFT_MTP=1 时可用；false：显式开启
};

// 开关：QWEN4EXP_DRAFT_MTP 恰为 "1" → true（其余含未设置 → false）。每次现读环境。
bool mtp_draft_env_enabled();

// 配置合法性（max_block == 1、max_ctx ≥ 1、sidecar_path 非空）。非法 → false + reason。
bool mtp_draft_config_valid(const MtpDraftConfig& cfg, std::string* reason = nullptr);

// ---------------------------------------------------------------------------
// 侧车 GGUF 元数据（解析结果，不读权重数据；测试可直接用）
// ---------------------------------------------------------------------------
struct MtpSidecarInfo {
    std::string file_name;   // 侧车文件名（plan 的 shard 名）
    std::uint64_t file_bytes = 0;
    std::uint64_t data_start = 0;  // 权重数据区在文件里的起点
    std::uint32_t tensor_count = 0;
    // qwen4exp 元数据（侧车 kv）
    std::string architecture;
    int block_count = 0;
    int nextn_predict_layers = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int value_length = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff = 0;
    int n_ff_shexp = 0;
    int hc = 0;
    int hc_lr = 0;
    int idx_h = 0;
    int idx_dim = 0;
    int idx_topk = 0;
    int ssm_d_conv = 0;
    int ssm_inner = 0;
    int ssm_state = 0;
    int ssm_dt_rank = 0;
    int ssm_group = 0;
    int n_vocab = 0;  // 由 token_embd.weight 第二维
    double rms_eps = 0.0;
    double rope_freq_base = 0.0;
    std::vector<int> rope_sections;
    std::vector<int> compress_ratios;
    std::vector<std::uint8_t> recurrent_layers;
    int mtp_layer_index = -1;  // blk.<N> 层号（真侧车 = 40）
    int mtp_compress_ratio = 0;
    // 32 张量（name → dims/type/type_id/offset/nbytes）
    struct Tensor {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::string dtype;
        int type_id = -1;
        std::uint64_t offset = 0;   // 相对 data_start
        std::uint64_t nbytes = 0;
    };
    std::vector<Tensor> tensors;
};

// 解析侧车 GGUF 头（元数据 + 32 张量表；校验 architecture/nextn_predict_layers/张量齐全/
// 形状/字节数）。纯 CPU、只读文件头；失败返回 false 并写 err。
bool mtp_parse_sidecar(const std::string& path, MtpSidecarInfo* out, std::string* err = nullptr);

// 由侧车元数据构造单层 ATTN 的 Qwen4expPlan（block_count=1、blk.0.* = 侧车 blk.<N>.*；
// 4 个未用全局张量用占位条目满足 plan 校验，加载器不读它们）。失败返回 false + err。
bool mtp_build_plan(const MtpSidecarInfo& info, Qwen4expPlan* out, std::string* err = nullptr);

// 测试可见的量化辅助（与加载器内部实现同一份代码）：
//   fp16 编解码；Q4_0 行解码（行内 18 字节块）；Q4_0→Q4_1（精确，dst 为 20 字节块）；
//   Q4_0→Q4_K（有损，dst 为 144 字节超块；n_elems 必须是 256 的倍数）。
float mtp_fp16_to_f32(std::uint16_t bits);
std::uint16_t mtp_f32_to_fp16(float f);
void mtp_decode_q40_row(const std::uint8_t* row, std::uint32_t n, float* out);
bool mtp_convert_q40_to_q41(const std::uint8_t* src, std::uint64_t nbytes,
                            std::vector<std::uint8_t>* dst, std::string* err = nullptr);
bool mtp_convert_q40_to_q4k(const std::uint8_t* src, std::uint64_t n_elems,
                            std::vector<std::uint8_t>* dst, std::string* err = nullptr);

// 调试 dump（测试用；生产为 nullptr，零开销）：draft() 时把各段中间结果拷到主机。
struct MtpDebugDump {
    std::uint32_t position = 0;
    std::vector<float> h_input;   // [P, hc, n_embd]
    std::vector<float> h_norm;    // [P, hc, n_embd]
    std::vector<float> e_norm;    // [P, n_embd]
    std::vector<float> concat;    // [P, hc, 2*n_embd]
    std::vector<float> inp_l;     // [P, hc, n_embd]
    std::vector<float> res_hc;    // [P, hc, n_embd]
    std::vector<float> mixed;     // [n_embd]
    std::vector<float> logits;    // [n_vocab]
};

// ---------------------------------------------------------------------------
// MtpDraftSource：DraftSource 实现（开关 QWEN4EXP_DRAFT_MTP，默认关）
// ---------------------------------------------------------------------------
class MtpDraftSource final : public DraftSource {
public:
    explicit MtpDraftSource(MtpDraftConfig cfg = {});
    ~MtpDraftSource() override;

    MtpDraftSource(const MtpDraftSource&) = delete;
    MtpDraftSource& operator=(const MtpDraftSource&) = delete;

    // 绑定运行时（生命周期由调用方保证，须覆盖本 source 的使用期）。
    void bind_runtime(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool);

    // 解析侧车 + 转换上传权重 + 构造单层 plan + 开私有 session。失败保持不可用并写 err。
    // 重复调用先释放旧资源。
    bool load(std::string* err = nullptr);

    // 释放全部缓冲与会话（析构自动调用）。
    void release();

    // 调试 dump（nullptr = 关）。
    void set_debug_dump(MtpDebugDump* dump) { debug_ = dump; }

    // DraftSource：name()=="mtp"；max_block()==1；available()==配置合法 && 已 load &&
    // （require_env==false 或 QWEN4EXP_DRAFT_MTP=1）。
    std::string name() const override;
    DraftBlock draft(const PromptState& st, const Qwen4expPlan& plan,
                     std::string_view task = "i.draft") override;
    std::uint32_t max_block() const override;
    bool available() const override;

    const MtpDraftConfig& config() const { return cfg_; }
    const MtpSidecarInfo& sidecar() const { return info_; }
    const Qwen4expPlan& mtp_plan() const { return plan_; }
    // 私有 KV/indexer 是否全零（draft 返回后应为 true：一次一清）。
    bool private_state_clear() const;

    // 测试钩子：用本源已加载的 mtp plan/weights/私有 session 直接跑一次 blk.40
    // （run_qwen4exp_layer ATTN 路径），输入 inp_l [P, hc, n_embd] 主机数组，输出
    // res_hc [P, hc, n_embd] 主机数组。用于「blk.40 复用路径的合成对照」。
    bool debug_run_blk40(const float* inp_l_host, std::uint32_t P,
                         std::vector<float>* res_hc_host);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    MtpDraftConfig cfg_;
    bool config_valid_ = false;
    MtpSidecarInfo info_;
    Qwen4expPlan plan_;
    MtpDebugDump* debug_ = nullptr;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_DRAFT_MTP_HPP
