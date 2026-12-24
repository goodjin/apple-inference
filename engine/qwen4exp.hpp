// engine/qwen4exp.hpp —— G09：Qwen4 混合架构总装（C++20，纯头 + 一个实现单元）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §1.3（不改 IR/Plan，spec 驱动）、
// §2.1（总体流程伪码）、§2.2/§2.4（每层算子与张量）、§3.2（oracle 三层与容差
// 档 F）、§3.3（首偏差报告格式）、§4（状态与内存：max_ctx=4096、KV 20KB/token
// 设计口径 / 本实现 f32 168MB、SSM state、权重驻留分块）、§5.1/§5.2（复用内核
// 清单）、§7.2 G09 行、§10.2-⑯（maxBufferLength）、§11（完整调用链）。
//
// 本模块把已合入的 G00-tok / G01 / G02 / G03 / G04 / G05 / G06 / G07 / G08 接成
// 「文本 → token ids → 40 层 → logits → greedy 生成」的完整链路：
//   - 权重加载：load_qwen4exp_weights（按 plan 的 882 条目从三分片读取并上传到
//     BufferPool；PLE 表 11.52 GB 分块上传，每块 ≤ min(maxBufferLength, 2GB)，
//     其余张量每张一块 ≤ 540 MB；融合张量 hc_*_down_inject 按输出行切成
//     down [hc_lr, hc_dim] 与 inject [hc, hc_dim] 两块；ssm_dt / ssm_a / ssm_norm
//     保留主机副本供 GDN CPU 路径使用）。
//   - 会话状态（不进 KvSession 的 qwen3 语义）：Qwen4expSession 持有
//       ATTN KV（10 层 × [2, n_kv_head=2, max_ctx, head_dim=256] f32）、
//       IndexerCache（10 层 × [max_ctx, idx_dim=128] f32 raw k）、
//       SSM conv 历史（各 SSM 层 [K-1=3, conv_dim=8192] f32）、SSM state
//         （各 SSM 层 [n_v_heads=32, 128, 128] f32，双缓冲交换）、
//       PLE conv 历史（[9, hc_dim=8192] f32，双缓冲交换）、
//       已消费 token 历史（PLE n-gram 前驱窗口）。全部放 BufferPool。
//   - 逐层：run_qwen4exp_layer（按层型分派 SSM/PLE/ATTN 三条子路径 + 两侧 HC
//     mix/combine + MoE）；run_qwen4exp_stack 循环 40 层；run_qwen4exp_final
//     最终 HC mix（w_inject=nullptr）+ output gemv。
//   - 会话：open_qwen4exp_session / clear_qwen4exp_session /
//     append_qwen4exp_session（prefill T 个 token → logits [T, vocab]）/
//     generate_qwen4exp（greedy 连续生成）/ release_qwen4exp_*。
//
// 数据布局（逐字段与各模块头一致，G09 只负责「接线」不重算公式）：
//   res_hc / cur_hc   : [T, hc, n_embd] f32（元素 (t,c,e) → (t*hc+c)*n_embd+e）
//   cur / mixed       : [T, n_embd] f32
//   inject            : [T, hc] f32
//   SSM：qkvz → gdn_input_project 的 qkv [T, conv_dim]、z [T, value_dim]、
//        beta/gate [T, n_v_heads]；conv_out [T, conv_dim]；q/k/v [n_v_heads,
//        head_dim]（逐 token AR）；state [n_v_heads, head_dim, head_dim]；
//        norm_gated 输出 [T, n_v_heads*head_dim] → ssm_out gemm → [T, n_embd]。
//   PLE：ple_emb [T, ple_dim]（16 头 × head_dim，按行查 IQ4_NL 表）→
//        ple_inject → out_hidden [T, hc, n_embd]。
//   ATTN：Qcur_full [T, n_head*head_dim*2] 按 head 交错 [q(256)|gate(256)] →
//         q [T, n_head, head_dim] / gate [T, n_head, head_dim]；
//         k/v [T, n_kv_head, head_dim]；indexer q [T, n_idx_h, idx_dim]；
//         indexer raw k 写 IndexerCache（行 = token 位置）；对每个查询 token：
//         池化 → pooled k norm+rope（位置 block*ratio）→ score → qsa_select →
//         qsa_sparse_attn（因果 ∩ 选中；kq_scale 恒 1/16）→ ×sigmoid(gate) →
//         attn_output gemm → [T, n_embd]。
//   MoE：moe_route（cur [T, n_embd] → expert_ids/weights [T, 8]）→
//        moe_experts → ffn_out [T, n_embd]。
//   输出头：final hc_mix（w_inject=0）→ mixed [T, n_embd] → output gemm
//        （Q8_0 [rows=n_vocab, n=n_embd]）→ logits [T, n_vocab] f32。
//
// 错误返回（contracts「错误带对象定位」）：HybridStatus{code, stage, object,
// task="g09.hybrid", message, runtime}；来自底层模块/rt 的错误原样保留。
#ifndef ENGINE_QWEN4EXP_HPP
#define ENGINE_QWEN4EXP_HPP

#include "qwen4exp_gdn.hpp"
#include "qwen4exp_hc.hpp"
#include "qwen4exp_moe.hpp"
#include "qwen4exp_plan.hpp"
#include "qwen4exp_ple.hpp"
#include "qwen4exp_qsa.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

enum class HybridCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    CapacityExceeded,
    IoError,
    SpecError,
    RuntimeError,
};

// "OK" / "INVALID_ARGUMENT" / "CAPACITY_EXCEEDED" / "IO_ERROR" / "SPEC_ERROR" /
// "RUNTIME_ERROR"。
const char* to_string(HybridCode code);

struct HybridStatus {
    HybridCode code = HybridCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task = "g09.hybrid";
    std::string message;
    rt::Status runtime;  // 来自 rt 的错误原样保留（否则为默认 Ok）

    bool ok() const { return code == HybridCode::Ok; }
};

// ---------------------------------------------------------------------------
// 权重容器
// ---------------------------------------------------------------------------

// 分块权重（PLE 表 11.52 GB > 2GB 块上限）：chunks 连续覆盖 [0, total_bytes)。
struct ChunkedWeight {
    struct Chunk {
        rt::BufferId id = 0;
        const std::uint8_t* ptr = nullptr;  // cpuPtr（Shared 存储）
        std::uint64_t offset = 0;           // 本块在整张权重里的字节偏移
        std::uint64_t bytes = 0;
    };
    std::vector<Chunk> chunks;
    std::uint64_t total_bytes = 0;
    std::uint64_t chunk_cap = 0;  // 实际使用的每块上限（min(maxBufferLength, 2GB)）

    // 取 [off, off+len) 的指针（跨块或越界返回 nullptr）。
    const std::uint8_t* at(std::uint64_t off, std::uint64_t len) const;
};

// 单层权重（SSM 层 / PLE 层 / ATTN 层的并集与共有部分；未用到的字段为 0）。
struct Qwen4expLayerWeights {
    // ---- 共有：HC（attn 侧 + ffn 侧各自独立；down_inject 已在加载时按 H1 切分）----
    rt::BufferId hc_attn_norm = 0;    // F32 [hc_dim]
    rt::BufferId hc_attn_down = 0;    // [hc_lr, hc_dim]
    rt::BufferId hc_attn_inject = 0;  // [hc, hc_dim]
    rt::BufferId hc_attn_up = 0;      // [hc_dim, hc_lr]
    WeightDtype hc_attn_down_dtype = WeightDtype::F32;
    WeightDtype hc_attn_inject_dtype = WeightDtype::F32;
    WeightDtype hc_attn_up_dtype = WeightDtype::F32;
    rt::BufferId hc_ffn_norm = 0;
    rt::BufferId hc_ffn_down = 0;
    rt::BufferId hc_ffn_inject = 0;
    rt::BufferId hc_ffn_up = 0;
    WeightDtype hc_ffn_down_dtype = WeightDtype::F32;
    WeightDtype hc_ffn_inject_dtype = WeightDtype::F32;
    WeightDtype hc_ffn_up_dtype = WeightDtype::F32;
    // ---- 共有：MoE ----
    rt::BufferId ffn_gate_inp = 0;         // F32 [n_expert, n_embd]
    rt::BufferId ffn_gate_inp_shexp = 0;   // F32 [n_embd]
    rt::BufferId ffn_gate_exps = 0;        // Q4_K [n_embd, ff, n_expert]
    rt::BufferId ffn_up_exps = 0;          // Q4_K [n_embd, ff, n_expert]
    rt::BufferId ffn_down_exps = 0;        // Q4_K [ff, n_embd, n_expert]
    rt::BufferId ffn_gate_shexp = 0;       // Q8_0 [n_embd, ff]
    rt::BufferId ffn_up_shexp = 0;         // Q8_0 [n_embd, ff]
    rt::BufferId ffn_down_shexp = 0;       // Q8_0 [ff, n_embd]
    // ---- SSM 层专属 ----
    rt::BufferId attn_qkv_gate = 0;    // [qkv_gate rows, n_embd]
    rt::BufferId ssm_conv1d = 0;       // F32 [conv_dim, kernel]
    rt::BufferId ssm_beta_alpha = 0;   // [2*n_v_heads, n_embd]
    rt::BufferId ssm_norm = 0;         // F32 [head_dim]（GPU 副本；CPU 用 ssm_norm_host）
    rt::BufferId ssm_out = 0;          // [n_embd, value_dim]
    GdnWeightType qkv_dtype = GdnWeightType::F32;
    GdnWeightType beta_alpha_dtype = GdnWeightType::F32;
    WeightDtype ssm_out_dtype = WeightDtype::F32;
    std::vector<float> ssm_dt;         // host [n_v_heads]
    std::vector<float> ssm_a;          // host [n_v_heads]
    std::vector<float> ssm_norm_host;  // host [head_dim]
    // ---- PLE 层额外 ----
    rt::BufferId ple_key = 0;          // [hc_dim rows, ple_dim]
    rt::BufferId ple_value = 0;        // [n_embd rows, ple_dim]
    rt::BufferId ple_norm_key = 0;     // F32 [hc_dim]
    rt::BufferId ple_norm_query = 0;   // F32 [hc_dim]
    rt::BufferId ple_norm_conv = 0;    // F32 [hc_dim]
    rt::BufferId ple_conv1d = 0;       // F32/BF16 [hc_dim, kernel]
    WeightDtype ple_key_dtype = WeightDtype::F32;
    WeightDtype ple_value_dtype = WeightDtype::F32;
    bool ple_conv_bf16 = false;
    // ---- ATTN 层专属 ----
    rt::BufferId attn_q = 0;           // [2*n_head*head_dim rows, n_embd]
    rt::BufferId attn_k = 0;           // [n_kv_head*head_dim rows, n_embd]
    rt::BufferId attn_v = 0;           // [n_kv_head*value_length rows, n_embd]
    rt::BufferId attn_output = 0;      // [n_embd rows, n_head*head_dim]
    rt::BufferId attn_q_norm = 0;      // F32 [head_dim]
    rt::BufferId attn_k_norm = 0;      // F32 [head_dim]
    WeightDtype attn_q_dtype = WeightDtype::F32;
    WeightDtype attn_k_dtype = WeightDtype::F32;
    WeightDtype attn_v_dtype = WeightDtype::F32;
    WeightDtype attn_output_dtype = WeightDtype::F32;
    rt::BufferId indexer_q_proj = 0;   // [n_idx_h*idx_dim rows, n_embd]
    rt::BufferId indexer_k_proj = 0;   // [idx_dim rows, n_embd]
    rt::BufferId indexer_q_norm = 0;   // F32 [idx_dim]
    rt::BufferId indexer_k_norm = 0;   // F32 [idx_dim]
    WeightDtype indexer_q_dtype = WeightDtype::F32;
    WeightDtype indexer_k_dtype = WeightDtype::F32;
};

struct Qwen4expWeights {
    // 加载参数（打印证据用）
    std::uint64_t max_buffer_length = 0;  // 实测 Device::maxBufferLength（探针）
    std::uint64_t chunk_cap = 0;          // 每块上限 = min(maxBufferLength, 2GB)
    std::uint64_t total_weight_bytes = 0;

    // 全局张量
    rt::BufferId token_embd = 0;          // Q8_0/F32 [n_vocab rows, n_embd]
    const std::uint8_t* token_embd_host = nullptr;
    std::uint32_t token_embd_row_bytes = 0;
    WeightDtype token_embd_dtype = WeightDtype::Q8_0;
    rt::BufferId output = 0;              // Q8_0/F32 [n_vocab rows, n_embd]
    WeightDtype output_dtype = WeightDtype::Q8_0;
    rt::BufferId output_hc_norm = 0;      // F32 [hc_dim]
    rt::BufferId output_hc_down = 0;      // [hc_lr, hc_dim]
    rt::BufferId output_hc_up = 0;        // [hc_dim, hc_lr]
    WeightDtype output_hc_down_dtype = WeightDtype::F32;
    WeightDtype output_hc_up_dtype = WeightDtype::F32;
    ChunkedWeight ple_table;              // IQ4_NL/F32 [ple_rows, n_embd_per_layer]
    WeightDtype ple_table_dtype = WeightDtype::IQ4_NL;
    std::uint32_t ple_table_row_bytes = 0;

    std::vector<Qwen4expLayerWeights> layers;
};

// 权重加载：读 spec 指定的三分片（model_dir/<shard.name>），全部张量上传到
// pool。maxBufferLength 取设备实测（探针），每块 ≤ min(maxBufferLength, 2GB)。
// 失败时释放已分配缓冲、out 不变。
HybridStatus load_qwen4exp_weights(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const std::string& model_dir, Qwen4expWeights& out,
                                   std::string_view task = "g09.hybrid");

// 释放全部权重缓冲。
void release_qwen4exp_weights(rt::BufferPool& pool, Qwen4expWeights* weights);

// ---------------------------------------------------------------------------
// 会话状态容器（全部放 BufferPool）
// ---------------------------------------------------------------------------

struct Qwen4expSession {
    std::uint32_t max_ctx = 0;
    std::uint32_t position = 0;  // 已消费 token 数（= 下个 token 的位置）
    int n_layer = 0;

    // ATTN 层（非 ATTN 层为 0）：kv_state [2, n_kv_heads, max_ctx, head_dim] f32
    std::vector<rt::BufferId> kv_state;
    // indexer_cache：f32，写 GPU 算出的 raw k（llama.cpp 的 cache 是 f16）。已知基线差：
    // n_kv > 2051 触发 top_k 淘汰后，f32/f16 舍入差可能使选中集合翻牌（G10 长生成对拍：
    // 128 步硬门 = 生成 token 序列逐 id 一致 + 步点 argmax 一致；n_kv>2051 用例硬门 =
    // argmax 一致、max_abs 记观测量，见 .runs/G10/REPORT.md §3.3/§3.5/§4）。
    std::vector<rt::BufferId> indexer_cache;          // [max_ctx, idx_dim] f32
    std::vector<void*> indexer_cache_cpu;             // CPU 直写 raw k 用
    // SSM 层（非 SSM 层为 0）：conv 历史 [K-1, conv_dim]、state [n_vh, hd, hd]
    std::vector<rt::BufferId> ssm_conv_a;
    std::vector<rt::BufferId> ssm_conv_b;
    std::vector<rt::BufferId> ssm_state_a;
    std::vector<rt::BufferId> ssm_state_b;
    std::vector<std::uint8_t> ssm_conv_cur;   // 0=a 1=b（当前历史在哪个缓冲）
    std::vector<std::uint8_t> ssm_state_cur;
    // PLE 层：conv 历史 [hist_len, hc_dim]
    std::vector<rt::BufferId> ple_hist_a;
    std::vector<rt::BufferId> ple_hist_b;
    std::vector<std::uint8_t> ple_hist_cur;
    // 已消费 token 历史（PLE n-gram 前驱窗口，位置 0..position-1）
    std::vector<std::int32_t> tokens_seen;

    // ---- I04 内联 nextn（MTP blk.40）状态槽（可选；未 attach 时全 0，不参与主路径数值）----
    // 由 MtpDraftSource::attach_session 分配并挂进 clear_ranges（clear/fork/commit 全量
    // 字节拷贝自动覆盖），release_qwen4exp_session 归还。
    rt::BufferId nextn_kv = 0;            // [2, n_kv_head, max_ctx, head_dim] f32（blk.40 的 KV 槽）
    void* nextn_kv_cpu = nullptr;
    rt::BufferId nextn_indexer = 0;       // [max_ctx, idx_dim] f32（blk.40 的 indexer cache 槽）
    void* nextn_indexer_cpu = nullptr;
    rt::BufferId nextn_pending_h = 0;     // [hc, n_embd] f32：上次前向末位 trunk res_hc（右移一位的 pending h）
    void* nextn_pending_h_cpu = nullptr;
    rt::BufferId nextn_pred = 0;          // 预测缓存（布局见 qwen4exp_draft_mtp.hpp）
    void* nextn_pred_cpu = nullptr;

    // 清空用：全部状态缓冲的 (cpuPtr, bytes)（Shared 存储，CPU 直写 0）。
    struct ClearRange {
        void* ptr = nullptr;
        std::uint64_t bytes = 0;
    };
    std::vector<ClearRange> clear_ranges;
};

// I04 内联 nextn 钩子（可选；默认 nullptr = 不跑 nextn，主路径零变化）：
//   append_qwen4exp_session 在 trunk 40 层与 run_qwen4exp_final 跑完后，把本批末层输出
//   res_hc [T, hc, n_embd] 与本批 token/pos_start 交给 run()：钩子负责跑 blk.40
//   （复用 run_qwen4exp_layer ATTN 路径，用会话的 nextn_* 槽）与 nextn 头，把「下一位置」
//   的预测写进会话的 nextn_pred 槽。run() 的返回值被忽略（nextn 失败不影响主路径数值与
//   成功性；预测槽保持无效 → 草稿源返回空块）。钩子不修改 res_hc/主会话主路径状态。
struct Qwen4expNextnHook {
    void* ctx = nullptr;
    bool (*run)(void* ctx, rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                Qwen4expSession& session, rt::BufferId res_hc, const std::int32_t* token_ids,
                std::uint32_t tokens, std::uint32_t pos_start) = nullptr;
};

// 会话初始化：分配 KV/indexer/SSM/PLE 状态缓冲并清零。max_ctx ∈ [1, 2^24]。
HybridStatus open_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   std::uint32_t max_ctx, Qwen4expSession& out,
                                   std::string_view task = "g09.hybrid");

// 释放全部状态缓冲。
void release_qwen4exp_session(rt::BufferPool& pool, Qwen4expSession* session);

// 清空：状态全填 0、position 归 0、tokens_seen 清空（新会话语义）。
HybridStatus clear_qwen4exp_session(rt::BufferPool& pool, Qwen4expSession& session,
                                    std::string_view task = "g09.hybrid");

// ---------------------------------------------------------------------------
// G10 replay 辅助：会话 fork / 检查点 / 提交回滚（设计 §4.3、§10.2-⑫）
// ---------------------------------------------------------------------------

// 会话深拷贝（fork）：把 src 的完整状态复制进 dst（dst 须已 open 且与 src
// 同 plan/max_ctx，缓冲布局一致）。复制 KV/indexer cache/SSM conv 与 state
// （含双缓冲当前指针）/PLE 历史/position/tokens_seen；权重不随会话复制（多会话
// 共享同一 Qwen4expWeights，G10 新会话并发验收）。src 不被修改。
HybridStatus fork_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const Qwen4expSession& src, Qwen4expSession& dst,
                                   std::string_view task = "g10.replay");

// commit / 回滚到 target（§4.3 commit + §10.2-⑫ v1 决策：滚动重算，不存每步快照）：
// 把 session 回滚到「恰好消费了 target 个 token」的状态。要求
// checkpoint.position <= target <= session.position。做法：先按 checkpoint 恢复
// 全量状态，再把 tokens_seen[checkpoint.position, target) 逐 token 重放（T=1
// append 重建 KV/indexer/SSM state/conv/PLE 历史），丢弃 target 之后的 token，
// tokens_seen 截断到 target、position = target。重放步数写 out_replayed_steps
// （供 G10 实测重算耗时）。next_logits 非 0 时（须为 [1, n_vocab] f32）接收最后一次
// 重放 append 产出的 logits（即预测 T[target]，供无缝续生成）；target 等于
// checkpoint.position（重放 0 步）时不写 next_logits。失败时 session 状态不保证
// （调用方需从 checkpoint 重来）。
HybridStatus commit_qwen4exp_session(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights, Qwen4expSession& session,
                                     const Qwen4expSession& checkpoint, std::uint32_t target,
                                     std::uint32_t* out_replayed_steps = nullptr,
                                     rt::BufferId next_logits = 0,
                                     std::string_view task = "g10.replay",
                                     const Qwen4expNextnHook* nextn = nullptr);

// ---------------------------------------------------------------------------
// 逐层 / 逐栈 / 输出头
// ---------------------------------------------------------------------------

// 中间层导出（旁路读取，零副作用；I05 §3.3 与 I04 §3.2 共用同一机制）：
//   layers[i] 为要导出的层号（< plan.layer_count()）；count==0（默认）即空导出：
//   现路径零变化、不做任何额外工作。
//   outs[i]（可空）：调用方持有的 [tokens, n_embd] f32 缓冲。命中 layers[i]==il 时，
//     在 run_qwen4exp_layer 末尾把该层输出 res_hc_out 用「与 run_qwen4exp_final 同款
//     output hc_mix（w_inject=0，weights.output_hc_*）」归约为 mixed hidden 写进 outs[i]。
//   raw_outs[i]（可空，I04 追加）：调用方持有的 [tokens, hc, n_embd] f32 缓冲。命中时
//     把本层 res_hc_out **原样**拷进 raw_outs[i]（不归约、不读 output_hc_*；供 MTP
//     nextn 头的 8192 宽 hidden 路使用）。
//   outs 与 raw_outs 至少一个非空；同时给出时两者都写。outs[i]/raw_outs[i] 不得为 0，
//   不得与 res_hc / res_hc_out 别名；写 outs 时要求 output_hc_* 已加载。
struct Qwen4expLayerExport {
    const std::uint32_t* layers = nullptr;
    rt::BufferId* outs = nullptr;
    rt::BufferId* raw_outs = nullptr;
    std::uint32_t count = 0;
};

// 单层前向（按层型分派 SSM/PLE/ATTN；内部完成两侧 HC mix/combine + MoE）：
//   res_hc      [T, hc, n_embd] f32，输入残差流（层输入）
//   res_hc_out  [T, hc, n_embd] f32，层输出（必须与 res_hc 不同缓冲）
//   token_ids   [T] 当前 batch 的 token id（PLE 哈希窗口用；可为 nullptr 当
//               层型非 PLE；是 PLE 层且 T>=1 时必填）
//   tokens / pos_start：T >= 1、pos_start + tokens <= max_ctx
//   成功后 session.position 不变（由 append 统一推进），tokens_seen 由 append 更新。
HybridStatus run_qwen4exp_layer(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, int il,
                                Qwen4expSession& session, rt::BufferId res_hc,
                                rt::BufferId res_hc_out, const std::int32_t* token_ids,
                                std::uint32_t tokens, std::uint32_t pos_start,
                                std::string_view task = "g09.hybrid",
                                const Qwen4expLayerExport& export_spec = {});

// 完整层栈：res_hc_in [T, hc, n_embd] → res_hc_out [T, hc, n_embd]（40 层）。
// res_hc_out 可与 res_hc_in 不同；内部 ping-pong 不覆盖输入（层输出缓冲由
// 调用方持有或内部借还，见实现）。
HybridStatus run_qwen4exp_stack(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, Qwen4expSession& session,
                                rt::BufferId res_hc_in, rt::BufferId res_hc_out,
                                const std::int32_t* token_ids, std::uint32_t tokens,
                                std::uint32_t pos_start, std::string_view task = "g09.hybrid",
                                const Qwen4expLayerExport& export_spec = {});

// 输出头：最终 HC mix（w_inject=nullptr，只产 mixed）+ output gemv。
//   res_hc  [T, hc, n_embd] f32
//   logits  [T, n_vocab] f32（调用方持有）
HybridStatus run_qwen4exp_final(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, rt::BufferId res_hc,
                                rt::BufferId logits, std::uint32_t tokens,
                                std::string_view task = "g09.hybrid");

// 输入嵌入：token_ids[T] → res_hc_host [T, hc, n_embd] 主机数组（token_embd 按行
// 解码后广播到 hc 条流，等价 ggml_repeat_4d）。token_embd 为 Q8_0（真模型）或
// F32。纯 CPU（结果由调用方上传到缓冲）。
HybridStatus qwen4exp_embed_tokens(const Qwen4expPlan& plan, const Qwen4expWeights& weights,
                                   const std::int32_t* token_ids, std::uint32_t tokens,
                                   float* res_hc_host, std::string_view task = "g09.hybrid");

// ---------------------------------------------------------------------------
// 追加与会话级生成
// ---------------------------------------------------------------------------

// 追加 T 个 token（prefill/单步统一入口）：
//   token_ids [T]；logits_out 为调用方持有的 [T, n_vocab] f32 缓冲（可空：
//   只推进状态不算 logits 时传 0；G09 generate 总是要）。
//   逐层写 KV/indexer/SSM state/conv 历史；成功时 position += T、tokens_seen 追加。
//   失败：position 与 tokens_seen 不变（状态可能已部分写入——与 G10 回滚口径，
//   G09 只保证不推进 position 与不静默成功）。
HybridStatus append_qwen4exp_session(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights,
                                     Qwen4expSession& session, const std::int32_t* token_ids,
                                     std::uint32_t tokens, rt::BufferId logits_out,
                                     std::string_view task = "g09.hybrid",
                                     const Qwen4expLayerExport& export_spec = {},
                                     const Qwen4expNextnHook* nextn = nullptr);

// greedy 生成结果（jsonl 输出所需的每步信息）。
struct Qwen4expGenerateResult {
    std::uint32_t prompt_tokens = 0;
    std::vector<std::int32_t> tokens;           // 生成的 token id（不含 prompt）
    std::vector<std::int32_t> prompt_ids;       // prompt 的 token id
    std::string finish_reason = "length";       // "eos" | "length" | "cancelled"
    // 每步 argmax 的 logits（生成 tokens 时的 top 值；可选导出给对拍/JSONL）
    std::vector<std::vector<float>> step_logits;  // 每步 248320 维（可选，consume 后释放）
    bool cancelled = false;
};

// 贪心生成：由 prompt_ids 起步（调用方先 open session），逐 token argmax，
// 遇 eos_id 停止；max_tokens 上限；collect_logits=true 时保留每步 logits
// （用于 16 步 logits 对拍）。返回生成结果。should_cancel 可为空。
HybridStatus generate_qwen4exp(rt::PipelineCache& cache, rt::QueueSet& queues,
                               rt::BufferPool& pool, const Qwen4expPlan& plan,
                               const Qwen4expWeights& weights, Qwen4expSession& session,
                               const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                               std::int32_t eos_id, std::uint32_t max_tokens,
                               bool collect_logits, Qwen4expGenerateResult& out,
                               const std::function<bool()>& should_cancel = {},
                               std::string_view task = "g09.hybrid");

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_HPP
