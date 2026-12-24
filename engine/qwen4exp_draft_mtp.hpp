// engine/qwen4exp_draft_mtp.hpp —— I04：MTP（nextn）侧车草稿源（v1 单位置，内联架构）。
//
// 权威设计：docs/engine/design/I-engine.md v3/v3.1 §3.2（D4 定案：GGUF 侧车 32 张量参数化：
// eh_proj 吃 concat、enorm/hnorm/hc_head_* + blk.40 的 24 张；MLX 侧车 76 张量的
// fc_hidden/fc_embedding 512 结构不实现）；公式来源：.runs/I-mtp-graph/report.md §2.1
// （deepseek4::graph_mtp 结构模板）；找茬后架构修订（.runs/reviews/I04-findings.md B1/N1/N2）：
// 对齐 b12977 的**内联**范式——nextn 层在 trunk 前向里顺带跑（每位置 ≈ 1/40 层 + 头），
// draft() 只读会话里缓存的预测（微秒级），不再独立重算私有 KV。
//
// 公式（与 b12977 common/speculative.cpp draft-mtp 同构；逐位置 j）：
//   位置 j 的输入 = (hidden h_{j-1}, token t_j)：
//     - j = 0 或每个 append 批的首位置：h 取会话 nextn_pending_h（= 上一次前向末位 trunk
//       res_hc；序列开头全零，对应 llama.cpp 的 pending_h 初值 0.0f）；
//     - 批内后续位置：h = 同批前一位置的 trunk res_hc（右移一位）。
//   1) h_norm  = grouped RMSNorm（每流 2048 独立 + 每流 gamma hnorm[8192]）[T, hc, 2048]
//   2) e_norm  = RMSNorm(tok_embd[t_j], enorm[2048]) → repeat 到 hc 条流 [T, hc, 2048]
//      （tok_embd 取侧车自带的 token_embd.weight，与 b12977 的 draft 模型一致）
//   3) concat  = 每流 [e_norm(2048) ; h_norm 流 c(2048)] → [T, hc, 4096]
//   4) inpL    = eh_proj(concat)（[4096, 2048]）→ [T, hc, 2048]
//   5) res_hc' = blk.40 一层：复用 run_qwen4exp_layer 的 ATTN 路径（QSA indexer + HC
//      mix/combine + MoE；侧车 blk.40 24 张量 → 单层 Qwen4expPlan + Qwen4expWeights），
//      KV/indexer 写进**主会话的 nextn_* 槽**（第 11 个 ATTN 层槽，随会话 clear/fork/commit）
//   6) mixed   = hc_head（hc_head_norm [8192] + hc_head_down [8192,256] + hc_head_up
//      [256,8192]，与主模型 output_hc_* 同款 hc_mix，w_inject=0）→ 末位 [2048]
//   7) logits  = output(侧车 output.weight) @ mixed → [248320]
//   8) 缓存预测：pred.position = pos_start + T（= 本批 append 之后的 session.position），
//      pred.token = argmax，pred.confidence = softmax p_max。
//
// 位置语义（N1 定案，内联架构下自然钉死）：nextn 在位置 j 预测 j+1。一次 append 处理
//   [pos_start, pos_start+T) 后，末位 j = pos_start+T-1 的预测是位置 pos_start+T 的候选，
//   即「下一次 append 之前的 session.position」。与 I02 的 D[0] = 位置 p（p = session.position）
//   口径**直接对齐**：PromptState.position = P 时 draft() 返回的 D[0] 就是位置 P 的候选
//   （由上一次 append 的末位 nextn 算出，含 anchor t_{P-1} 自己的 hidden 右移语义与
//   llama.cpp 一致——不需要单独的 anchor 参数，也不需要累计历史 res_hc 行）。
//
// 会话状态与生命周期（attach_session）：
//   - 调用方 open_qwen4exp_session 之后调用 MtpDraftSource::attach_session(pool, session)
//     （session 与 checkpoint 都要；fork/commit 按 clear_ranges 逐字节拷贝自动带上）：
//     在会话里分配 nextn_kv [2,n_kv_head,max_ctx,head_dim] f32、nextn_indexer
//     [max_ctx,idx_dim] f32、nextn_pending_h [hc,n_embd] f32、nextn_pred（16 字节，
//     MtpNextnPred）并挂进 session.clear_ranges（clear 全零、fork/commit 拷贝、release 归还）。
//   - append_qwen4exp_session 的可选尾参 `const Qwen4expNextnHook* nextn`：传
//     `src.hook()` 后，trunk 40 层 + final 跑完即跑本模块的 nextn 步（失败被忽略、预测槽
//     置无效 → draft 返回空块；不改变主路径 logits/状态）。不传 = 不跑 nextn（零变化）。
//   - commit_qwen4exp_session 的滚动重放同样接受 nextn 钩子（重放时同步推进 nextn KV）。
//
// DraftSource 契约（PromptState 机制；不改共享头 qwen4exp_draft.hpp）：
//   - `PromptState.last_hidden_ptr` 的语义 = **会话内 nextn 预测缓冲的 BufferId**
//     （= `session.nextn_pred`，由 `src.prediction_buffer(session)` 取）。draft() 只读该槽
//     （微秒级，不重算任何前向）；该 BufferId 必须是本 source 通过 attach_session 注册过的
//     会话预测槽，否则返回空块。
//   - 空块退回（不报错、不阻塞）：开关关 / 未 load / 未 attach / position==0 /
//     tokens_seen.size()!=position / last_hidden_ptr 未注册 / 预测无效（valid==0，如刚
//     clear 或 nextn 未跑/失败）/ 预测位置 != position / token 越界 / 主模型 plan 几何与
//     侧车不符。
//   - 只读主会话（tokens_seen 为 const 引用；draft 不写任何缓冲）；确定性（同一预测槽 →
//     逐位相同的 DraftBlock）；不写任何输出/日志/文件。
//
// 开关：QWEN4EXP_DRAFT_MTP=1 开（默认关，只认恰好 "1"，口径照 QWEN4EXP_DRAFT_LOOKUP）。
//   关态 available()==false、draft() 首行返回空块；hook().run 在关态直接返回 false
//   （不跑 nextn，主路径零变化）。
//
// 侧车权重（32 张量，GGUF）：运行时无 Q4_0 内核（写锁不碰 runtime/*），加载时 CPU 转换：
//   - Q4_0 → Q4_1：value = d0*(q-8) = q*d0 + (-8*d0)，块布局同 nibble 序 → **精确**
//     （m = -8*d0 需 fp16 精确表示；不满足拒收）。用于 hc_ffn_down_inject / hc_ffn_up /
//     eh_proj / hc_head_down / hc_head_up / output。
//   - Q4_0 → Q4_K（仅 ffn_{gate,up,down}_exps：moe_experts 硬口径 Q4_K）：每 256 元素超块
//     D = fp16(max_j |d0_j|/63)，sc_j = round(|d0_j|/D)∈[1,63]，dmin = 8D；
//     d0_j>0 → m_j = sc_j，d0_j<0 → m_j = round(7*sc_j/8)；逐元素
//     q = round((v + dmin*m_j)/(D*sc_j)) ∈ [0,15]。**有损**（权重 RMS 相对误差 ~1%）。
//   - token_embd.weight（Q4_0）：保留原始字节在主机内存，按行 CPU 解码（Q4_0 行解码）。
//   - Q8_0 / BF16 / F32：原样上传。
//
// 隐私红线：draft()/nextn 步不写任何输出/日志/文件（源码无 printf/cout/fopen/ofstream 等）；
//   候选在验证器确认前不外发；只读 PromptState。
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

// v1 单位置：块长恒 1（nextn 每次预测下一位置 1 个 token）。
inline constexpr std::uint32_t kMtpMaxBlock = 1;

struct MtpDraftConfig {
    std::string sidecar_path;  // mtp-*.gguf 路径
    std::uint32_t max_block = kMtpMaxBlock;  // 只支持 1（其它值 → 配置非法、不可用）
    bool require_env = true;  // true：仅 QWEN4EXP_DRAFT_MTP=1 时可用；false：显式开启
};

// 开关：QWEN4EXP_DRAFT_MTP 恰为 "1" → true（其余含未设置 → false）。每次现读环境。
bool mtp_draft_env_enabled();

// 配置合法性（max_block == 1、sidecar_path 非空）。非法 → false + reason。
bool mtp_draft_config_valid(const MtpDraftConfig& cfg, std::string* reason = nullptr);

// 会话 nextn_pred 槽的布局（16 字节，f32×4；Shared 存储，CPU 直写）。
struct MtpNextnPred {
    std::uint32_t position = 0;  // 预测的目标位置（= 产出该预测的 append 之后的 session.position）
    std::int32_t token = 0;      // argmax
    float confidence = 0.0f;     // softmax p_max
    std::uint32_t valid = 0;     // 1 = 有效；0 = 无效（未跑/失败/被 clear）
};
static_assert(sizeof(MtpNextnPred) == 16, "MtpNextnPred 布局须为 16 字节");

// ---------------------------------------------------------------------------
// 侧车 GGUF 元数据（解析结果，不读权重数据；测试可直接用）
// ---------------------------------------------------------------------------
struct MtpSidecarInfo {
    std::string file_name;   // 侧车文件名（plan 的 shard 名）
    std::uint64_t file_bytes = 0;
    std::uint64_t data_start = 0;  // 权重数据区在文件里的起点
    std::uint32_t tensor_count = 0;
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
    int n_vocab = 0;
    double rms_eps = 0.0;
    double rope_freq_base = 0.0;
    std::vector<int> rope_sections;
    std::vector<int> compress_ratios;
    std::vector<std::uint8_t> recurrent_layers;
    int mtp_layer_index = -1;
    int mtp_compress_ratio = 0;
    struct Tensor {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::string dtype;
        int type_id = -1;
        std::uint64_t offset = 0;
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

// 测试可见的量化辅助（与加载器内部实现同一份代码）。
float mtp_fp16_to_f32(std::uint16_t bits);
std::uint16_t mtp_f32_to_fp16(float f);
void mtp_decode_q40_row(const std::uint8_t* row, std::uint32_t n, float* out);
bool mtp_convert_q40_to_q41(const std::uint8_t* src, std::uint64_t nbytes,
                            std::vector<std::uint8_t>* dst, std::string* err = nullptr);
bool mtp_convert_q40_to_q4k(const std::uint8_t* src, std::uint64_t n_elems,
                            std::vector<std::uint8_t>* dst, std::string* err = nullptr);

// 调试 dump（测试用；生产为 nullptr，零开销）：nextn 步把最近一批各段中间结果拷到主机。
struct MtpDebugDump {
    std::uint32_t pos_start = 0;
    std::uint32_t tokens = 0;
    std::vector<float> h_input;   // [T, hc, n_embd]
    std::vector<float> h_norm;    // [T, hc, n_embd]
    std::vector<float> e_norm;    // [T, n_embd]
    std::vector<float> concat;    // [T, hc, 2*n_embd]
    std::vector<float> inp_l;     // [T, hc, n_embd]
    std::vector<float> res_hc;    // [T, hc, n_embd]
    std::vector<float> mixed;     // [n_embd]（末位）
    std::vector<float> logits;    // [n_vocab]（末位）
};

// ---------------------------------------------------------------------------
// MtpDraftSource：内联 nextn + DraftSource（开关 QWEN4EXP_DRAFT_MTP，默认关）
// ---------------------------------------------------------------------------
class MtpDraftSource final : public DraftSource {
public:
    explicit MtpDraftSource(MtpDraftConfig cfg = {});
    ~MtpDraftSource() override;

    MtpDraftSource(const MtpDraftSource&) = delete;
    MtpDraftSource& operator=(const MtpDraftSource&) = delete;

    // 绑定运行时（生命周期由调用方保证，须覆盖本 source 的使用期）。
    void bind_runtime(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool);

    // 解析侧车 + 转换上传权重 + 构造单层 plan。失败保持不可用并写 err。重复调用先释放旧资源。
    bool load(std::string* err = nullptr);

    // 释放全部权重缓冲（析构自动调用；不改已 attach 的会话槽，槽由会话自己 release）。
    void release();

    // 在会话里分配 nextn_* 槽（blk.40 KV/indexer/pending_h/pred）并挂进 clear_ranges；
    // 幂等（已分配则只登记 pred 缓冲映射）。session 与 checkpoint 都要 attach（fork/commit
    // 要求两边 clear_ranges 布局一致）。失败返回 false + err。
    bool attach_session(rt::BufferPool& pool, Qwen4expSession& session, std::string* err = nullptr);

    // 传给 append_qwen4exp_session / commit_qwen4exp_session 的钩子（ctx = this）。
    Qwen4expNextnHook hook();

    // 会话的 nextn 预测缓冲 BufferId（= session.nextn_pred）；调用方把它作为
    // PromptState.last_hidden_ptr 传给 draft()。
    static std::int32_t prediction_buffer(const Qwen4expSession& session);

    // 会话 nextn_* 槽是否全零（clear 之后应为 true；测试用）。
    bool nextn_state_zero(const Qwen4expSession& session) const;

    // 调试 dump（nullptr = 关）。
    void set_debug_dump(MtpDebugDump* dump) { debug_ = dump; }

    // 内联 nextn 步（hook().run 的实现；也可由测试直接调用）。参数同 Qwen4expNextnHook::run。
    bool run_nextn(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                   Qwen4expSession& session, rt::BufferId res_hc, const std::int32_t* token_ids,
                   std::uint32_t tokens, std::uint32_t pos_start);

    // 内联 nextn 失败次数（append 忽略失败；供集成/诊断观测）。
    std::uint64_t nextn_fail_count() const;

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

    // 测试钩子：用本源已加载的 mtp plan/weights 在一个临时新会话上直接跑一次 blk.40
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
