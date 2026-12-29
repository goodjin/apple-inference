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
#include "qwen4exp_storage.hpp"  // 批4：真实存储读取器 / 同步按需读段几何与校验表
#include "qwen4exp_ple.hpp"
#include "qwen4exp_qsa.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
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
    // H03 ①（QWEN4EXP_H03_FUSE_HC）：未拆分的融合张量 [hc_lr+hc, hc_dim]；
    // 开关开时加载器只分配这一块（hc_attn_down/inject 为 0），关时为 0。
    rt::BufferId hc_attn_down_inject_fused = 0;
    rt::BufferId hc_attn_up = 0;      // [hc_dim, hc_lr]
    WeightDtype hc_attn_down_dtype = WeightDtype::F32;
    WeightDtype hc_attn_inject_dtype = WeightDtype::F32;
    WeightDtype hc_attn_up_dtype = WeightDtype::F32;
    rt::BufferId hc_ffn_norm = 0;
    rt::BufferId hc_ffn_down = 0;
    rt::BufferId hc_ffn_inject = 0;
    rt::BufferId hc_ffn_down_inject_fused = 0;  // H03 ①：同 attn 侧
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
    const std::uint8_t* output_host = nullptr;  // I05：output 的主机指针（Shared 存储，DFlash 复用主模型 lm_head）
    std::uint32_t output_row_bytes = 0;         // 每行字节数（Q8_0: n_embd/32*34；F32: n_embd*4）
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

    // ---- 批2 槽位分段记账（overmem 激活时非空；off 为空 = 逐位不变）----
    // overmem 开启且调用方给出 slot_pools_out 时，专家张量缓冲由 allocAndRead 整张量
    // 全量分配改为「按层×槽位分配 N 份/层真实缓冲、逐槽位填充、不整组常驻」（每槽 3
    // 段：gate/up/down）。本向量 (layer×N + slot_index)×3+segment 记每段缓冲 id、CPU
    // 指针与该段字节；段地址经池注入 trampoline 换算。批3 起 MoE 分派经此向量取段
    // 缓冲（moe_experts 本体不改）。
    //
    // 段几何按 §5.1 真实三张量：gate/up/down 是三个独立张量，各含 n_expert 个专家段，
    // 单专家单段字节 = 该张量 nbytes / n_expert（示例每张量 144 B、n_expert=4 → 每段
    // 36 B，不是 144/3=48 B）；第 e 个专家段在整张量内的偏移 = e × 每段字节。三张量的
    // offset 各不相同（在分片数据区各占一段），故三段的相对偏移与读入量分别由 seg_offset
    // / bytes 给出，不能用一个 perSegRaw 套三段。段缓冲按 alignUp32（槽位缓冲页对齐，
    // 与 runtime/buffer.hpp「每段字节（页对齐后等大）」同口径）分配。
    struct OverMemSlotSegment {
        int layer = -1;
        int slot_index = -1;
        int segment = -1;  // 0=gate 1=up 2=down
        rt::BufferId buffer_id = 0;
        const std::uint8_t* host = nullptr;
        std::uint64_t bytes = 0;         // 槽位段缓冲字节 = alignUp32(seg_raw)
        std::uint64_t read_bytes = 0;    // 逐段读入量 = 该张量 nbytes / n_expert
        std::uint64_t seg_offset = 0;    // 该专家段在整专家张量内的偏移
    };
    std::vector<OverMemSlotSegment> slot_segments;

    // ---- 批4：真实存储读取器上下文（overmem 开时由 load 构建；off 为空 = 逐位不变）----
    // 分片只读 fd（F_NOCACHE）+ 三层张量各自 shard/offset 的段几何（§5.1，与批2 同几何）+
    // 导入期段校验表（SHA-256）。VD01 同步按需读（无槽位/无缓存）与批3 槽位驱逐重读共用；
    // 模型级共享给各会话（runFfnBlock 经 const weights 读）。
    std::shared_ptr<OverMemStorage> overmem_storage;
};

// 权重加载：读 spec 指定的三分片（model_dir/<shard.name>），全部张量上传到
// pool。maxBufferLength 取设备实测（探针），每块 ≤ min(maxBufferLength, 2GB)。
// 失败时释放已分配缓冲、out 不变。
// VC04：overmem 非空（execute 侧已通过加载前预检）时按「预留→填充」两步走
// （allocAndRead 拆分）；为空 = 默认全内存路径，逐位不变。
HybridStatus load_qwen4exp_weights(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const std::string& model_dir, Qwen4expWeights& out,
                                   std::string_view task = "g09.hybrid");

// VC04 显式接口：execute 侧已解析的超内存请求 + 预留记账（B2d 之后改槽位）。
// 语义与上面的默认入口 + 两个尾参 overload 一一对应。
struct OverMemRequest;
struct OverMemReservationLedger;

// ---------------------------------------------------------------------------
// 批1 接入面骨架：超内存槽位预算（load 期反算 → 会话持有 → execute 期复核）
// ---------------------------------------------------------------------------
//
// 口径见 v2/architecture.md §6.1：N = ⌊(L − W_fix − S_state − T_peak − R_inflight) / Σ_l b_l⌋。
//   b_l  = 第 l 层「一个专家」各段字节和（页对齐后）= layerAll_l / n_expert；
//   Σ_l b_l = 跨层一个专家的总字节（喂纯函数 per_expert_bytes）；
//   total_aligned_experts_bytes = Σ_l layerAll_l（= per_expert × n_expert）。
//
// load 期（准入）：B2 修复后按会话配置（max_ctx）保守估算 S_state/R_inflight 纳入反算
// N = ⌊(L − W_fix − S_state_est − T_peak_est − R_inflight_est) / Σ_l b_l⌋（估算取不到 →
// 确定性拒绝，不置 0 放行）。execute 期（会话）：用真实 W_fix/S_state/T_peak/R_inflight
// 复核 N（真实 ≤ 保守估算 → 自然通过）；不满足 → 准入拒绝（口径与守卫一致：同一个纯函数
// guardSolveSlotBudget + 同一组稳定码）。session_max_ctx=0 的旧调用方仍按四分项置 0 上界。
struct OverMemSlotBudget {
    bool valid = false;               // load 期反算得出（守卫开且结果 Ok）
    bool guard_on = false;             // 守卫开（反算生效）；关 = 回落 top_k 等分
    std::int64_t limit_bytes = 0;      // L（守卫口径 min(M_avail−H, B_cap)）
    std::int64_t w_fix = 0;           // 常驻不可换出（除路由专家外的权重 + 固定开销）
    std::int64_t s_state = 0;         // load 期保守估算 S_state_est（按 max_ctx 配置的上界）
    std::int64_t t_peak = 0;          // 临时区峰值（准入期保守 = 0）
    std::int64_t r_inflight = 0;      // load 期保守估算 R_inflight_est（同步路径上界，同 rInflightWorstCaseBytes）
    std::int64_t per_expert_bytes = 0;      // Σ_l b_l
    std::int64_t top_k = 0;                 // top-k
    std::int64_t total_aligned_experts_bytes = 0;  // Σ_l layerAll_l
    std::uint64_t slots = 0;           // N（load 期反算值 = 每层槽位数）
};

// 守卫口径的限额 L（与 guardComputeLimit 同公式：L = min(M_avail − H, B_cap)）。
// guard_on = 守卫开关是否开；limit_valid = L 是否取得（守卫关或 env 非法 → false）。
struct OverMemBudgetLimit {
    bool guard_on = false;
    bool limit_valid = false;
    std::int64_t limit_bytes = 0;
};
OverMemBudgetLimit qwen4exp_overmem_budget_limit();

HybridStatus load_qwen4exp_weights(::rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const std::string& model_dir, Qwen4expWeights& out,
                                   std::string_view task, const OverMemRequest* overmem,
                                   OverMemReservationLedger* reserve,
                                   std::vector<std::unique_ptr<::rt::VESlotPool>>* slot_pools_out = nullptr,
                                   OverMemSlotBudget* budget_out = nullptr,
                                   std::uint32_t session_max_ctx = 0);
// session_max_ctx（B2 修复）：会话态配置（max_ctx）。非 0 且 overmem 开时，load 期按该
// 配置保守估算 S_state（qwen4exp_estimate_session_state，与 open 期同口径）并把
// R_inflight 保守上界（n_expert × max_l b_l，同 rInflightWorstCaseBytes）纳入
// guardSolveSlotBudget 反算 N；budget_out 写出保守的 s_state/r_inflight。估算取不到 →
// 确定性拒绝（不置 0 放行）。0 = 旧行为（S_state/R_inflight 置 0 上界；测试/未接线调用方）。

// B2 修复：load 期会话态保守估算（返回 s_state / t_peak / r_inflight）。
// s_state = 按 max_ctx 配置的会话态上界（与 open_qwen4exp_session 同几何口径，逐缓冲按
// align 向上取整 → 真实 state_bytes ≤ 估算）；t_peak/r_inflight 在准入期由调用方另计
// （r_inflight 取同步按需读路径上界，见 load_qwen4exp_weights）。ok=false = 估算取不到
// （max_ctx 非法 / paged env 非法 / 与 K03 或页对齐冲突 / align 未知）。
struct Qwen4expSessionStateEstimate {
    std::int64_t s_state = 0;
    std::int64_t t_peak = 0;
    std::int64_t r_inflight = 0;
};
Qwen4expSessionStateEstimate qwen4exp_estimate_session_state(
    const Qwen4expPlan& plan, std::uint32_t max_ctx, bool* ok,
    std::uint64_t align = 0, std::string_view task = "g09.hybrid");

// 释放全部权重缓冲。
void release_qwen4exp_weights(rt::BufferPool& pool, Qwen4expWeights* weights);

// ---------------------------------------------------------------------------
// 会话状态容器（全部放 BufferPool）
// ---------------------------------------------------------------------------

// ---- J01：分页 KV/indexer 页（只页 KV+indexer；SSM/conv/PLE 定长不动） ----
//
// 一页 = BufferPool 里一块对齐缓冲（Shared 存储，CPU 可见）。页由 shared_ptr 的
// 引用计数共享：fork 把页表项 shared_ptr 复制一份（refs +1，不拷贝内容）；写
// 共享页前先写时复制（引擎内部保证，见 qwen4exp_paged_writable_page）；引用计数
// 归零时 ~Qwen4expPage 把 BufferId 归还给 pool。页内布局：
//   KV 页      [2, n_kv_heads, page_tokens, head_dim] f32（行跨距 = page_tokens）
//   indexer 页 [page_tokens, idx_dim] f32（行跨距 = idx_dim）
//
// 生命周期契约（N4）：`pool` 是非拥有指针；**BufferPool 必须比所有 Qwen4expPagePtr
// （含 fork 共享出去的页引用）活得久**——最后一个 shared_ptr 析构时调用
// pool->release(id)。与现有会话同约定：必须先 release 全部会话（清空其页表/共享
// 引用）再销毁 BufferPool；若把会话（或其副本）带出 pool 作用域而不释放，析构会
// 访问已销毁的 pool。J02/J03 消费共享页/回收节点时同样遵守此顺序。
//
// COW 成本口径（N3）：写共享页触发 COW 时是**整页拷贝**（KV 页 128 KiB/层 +
// indexer 页 16 KiB/层 @默认页 32 = 144 KiB/层/页），不是只拷被写的 k 行；新页
// refs=1 后同页后续写不再拷贝，但下一次从共享态写起（重新 fork/前缀共享）仍付
// 整页拷贝——投机验证每轮写 k<32 行、若落在共享页上仍付 144 KiB/层。接受理由：
// 页粒度 32 对齐 QSA r=4 与检查点粒度、单页拷贝 ~144 KiB/层 ≪ 单 token 前向开销
// （H01 实测 ~0.8 s/token 量级），且不做行级页内碎片记账；若 J07 实测显示小写
// 高频场景该成本显著，返回设计评估行级 COW / 页内 COW 位图。
struct Qwen4expPage {
    rt::BufferId id = 0;
    void* cpu = nullptr;
    std::uint64_t bytes = 0;
    rt::BufferPool* pool = nullptr;  // 非拥有；析构时归还页
    ~Qwen4expPage();
};
using Qwen4expPagePtr = std::shared_ptr<Qwen4expPage>;

// J01 默认页大小（token 数）与每层页数上限。env：
//   QWEN4EXP_PAGED=1 开启分页（默认 0 = 现路径零变化；非法值 open 拒收）
//   QWEN4EXP_PAGE_TOKENS=<n> 页大小（默认 32；必须为正整数且为 4 的倍数——
//     QSA r=4 的块对齐要求；非法值 open 拒收）
// 页数上限 kQwen4expMaxPagesPerLayer：paged 会话 max_ctx ≤ page_tokens × 上限。
inline constexpr std::uint32_t kQwen4expDefaultPageTokens = 32;
inline constexpr std::uint32_t kQwen4expMaxPagesPerLayer = 65536;

struct Qwen4expSession {
    std::uint32_t max_ctx = 0;
    std::uint32_t position = 0;  // 已消费 token 数（= 下个 token 的位置）
    int n_layer = 0;

    // J01 页模式（paged==true 时 kv_state/indexer_cache 恒为 0，clear_ranges 不含
    // KV/indexer；页表按页号稀疏存放，缺页惰性分配、页 0 在 open 时分配）。
    //
    // 并发口径（N5）：paged 会话与既有会话一样**单写者**——页表 shared_ptr、COW
    // 替换页表项（writablePage）、clear/release 均无线程安全保证；同一会话不得被
    // 多线程并发 append/clear/discard/fork。多会话并行由各自独立会话对象承载（页表
    // 不互写，只共享只读页）。QWEN4EXP_PAGED / QWEN4EXP_PAGE_TOKENS 在每次 open
    // 读取：应于进程启动（首次 open 前）设定；运行中切换只影响之后 open 的会话，
    // paged 与非 paged 会话之间 fork/commit 会被拒收（InvalidArgument，分页布局不一致）。
    bool paged = false;
    std::uint32_t page_tokens = 0;
    std::uint64_t kv_page_bytes = 0;   // 每页 KV 缓冲字节数
    std::uint64_t idx_page_bytes = 0;  // 每页 indexer 缓冲字节数
    std::vector<std::vector<Qwen4expPagePtr>> kv_pages;   // [n_layer][page]
    std::vector<std::vector<Qwen4expPagePtr>> idx_pages;  // [n_layer][page]

    // ATTN 层（非 ATTN 层为 0）：kv_state [2, n_kv_heads, max_ctx, head_dim] f32
    // （非分页模式；paged 模式下为 0，见 kv_pages）
    std::vector<rt::BufferId> kv_state;
    std::vector<void*> kv_state_cpu;  // I01 transaction：KV CPU 指针（discard 清行用）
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
    // K03：SSM state 双缓冲的 CPU 视图（allocZero 返回的 Shared 指针；f16 舍入用）。
    std::vector<void*> ssm_state_cpu_a;
    std::vector<void*> ssm_state_cpu_b;
    std::vector<std::uint8_t> ssm_conv_cur;   // 0=a 1=b（当前历史在哪个缓冲）
    std::vector<std::uint8_t> ssm_state_cur;
    // PLE 层：conv 历史 [hist_len, hc_dim]
    std::vector<rt::BufferId> ple_hist_a;
    std::vector<rt::BufferId> ple_hist_b;
    std::vector<std::uint8_t> ple_hist_cur;
    // H03 ④（QWEN4EXP_H03_FUSE_ROPE_CACHE）：ATTN 层 qsa pooled rope 的按块位置缓存
    //（每层 [cap, idx_dim] f32；仅开关开时分配，关时全 0 且不占内存）。
    std::vector<rt::BufferId> h03_pooled_rope;
    std::vector<void*> h03_pooled_rope_cpu;
    std::vector<std::uint32_t> h03_pooled_rope_blocks;  // 已缓存块数（<= cap）
    std::vector<std::uint32_t> h03_pooled_rope_cap;     // 该层最大块数 = max_ctx / ratio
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

    // I01 transaction：逐状态类型临时分支记录（mask==0 默认无分支 = G10 现行为）。
    struct Txn {
        std::uint32_t mask = 0;                    // 活动分支位（每个状态类型一位）
        std::uint32_t branch_pos[5] = {0, 0, 0, 0, 0};  // 各类型分支时的 position
        std::uint32_t kv_high_water = 0;           // 分支期间 KV 写到的最高位置
        std::uint32_t idx_high_water = 0;          // 分支期间 indexer 写到的最高位置
        // SSM state 快照：每个 SSM/PLE 层一份活跃状态缓冲（连续存于一块缓冲）
        rt::BufferId ssm_snap = 0;
        void* ssm_snap_ptr = nullptr;
        std::uint64_t ssm_snap_bytes = 0;
        std::vector<std::uint8_t> ssm_snap_cur;    // 快照时逐层 ssm_state_cur
        // conv 历史快照：SSM conv 历史 + PLE conv 历史（各层活跃缓冲）
        rt::BufferId conv_snap = 0;
        void* conv_snap_ptr = nullptr;
        std::uint64_t conv_snap_bytes = 0;
        std::vector<std::uint8_t> conv_snap_ssm_cur;  // 快照时逐层 ssm_conv_cur
        std::vector<std::uint8_t> conv_snap_ple_cur;  // 快照时逐层 ple_hist_cur
    } txn;

    // ---- 批1 接入面骨架（显式超内存 MoE）----
    // 槽位池（按层，load 期构造 → 会话持有）：供后续 MoE 分派按 (层,专家)→槽位取段地址。
    // 本批只传到会话持有（moe_experts 本体在批3 改）；overmem 关时为空 = 逐位不变。
    // 共享所有权：serve 每请求一个会话，池是模型级共享资源（不随会话复制）。
    std::vector<std::shared_ptr<::rt::VESlotPool>> slot_pools;
    // 槽位预算（load 期反算结果；execute 期复核用）。
    OverMemSlotBudget slot_budget;
    // 会话状态字节（open 期实际分配合计；execute 期 S_state 口径）。
    std::uint64_t state_bytes = 0;
    // 存储句柄占位（批4 用）：本批只占位，不消费。
    std::vector<void*> overmem_storage_handles;
};

// I04 内联 nextn 钩子（可选；默认 nullptr = 不跑 nextn，主路径零变化）：
//   append_qwen4exp_session 在 trunk 40 层与输出头跑完后，把本批末层输出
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

// 批1 接线：load 期构造的槽位池（unique_ptr 拥有）转共享并挂进会话（会话侧消费面）。
// 共享所有权：serve 每请求一个会话，池是模型级共享资源（不随会话复制/释放）；cmd
// 单会话单进程，生命周期同进程。会话未构造池（off / 守卫关回落路径除外）时本函数不改
// 会话（逐位不变）。池构造本身在 load 期，本函数只接线，不新建池。
void qwen4exp_session_attach_slot_pools(
    Qwen4expSession& session,
    std::vector<std::unique_ptr<::rt::VESlotPool>>&& pools);

// 多请求共享版（serve）：池以 shared_ptr 向量常驻模型级资源，每会话 attach 时复制
// shared_ptr 引用（不独占、不移动）——首会话结束不析构池，后续会话仍可用。空向量
// = 不改会话（逐位不变）。
void qwen4exp_session_attach_slot_pools_shared(
    Qwen4expSession& session,
    const std::vector<std::shared_ptr<::rt::VESlotPool>>& pools);

// 会话初始化：分配 KV/indexer/SSM/PLE 状态缓冲并清零。max_ctx ∈ [1, 2^24]。
// J01：env QWEN4EXP_PAGED=1 时分页模式——SSM/conv/PLE 照旧全量分配；KV/indexer
// 只分配页 0（每 ATTN 层一页 KV + 一页 indexer，清零），其余页在写入位置时惰性
// 分配。paged 模式 max_ctx ≤ page_tokens × kQwen4expMaxPagesPerLayer；env 非法/
// 超出页数上限/页大小不与 QSA ratio 对齐 → InvalidArgument。
HybridStatus open_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   std::uint32_t max_ctx, Qwen4expSession& out,
                                   std::string_view task = "g09.hybrid");

// ---- 批1：execute 期会话预算复核（未知①）----
//
// load 期反算 N 时四分项全置 0（W_fix/S_state/T_peak/R_inflight 未知）→ 那是**上界**。
// execute 期用真实四分项复核 N：口径与守卫一致（同一纯函数 guardSolveSlotBudget），
// 不满足 → 准入拒绝（CapacityExceeded，带 B_min / 缺额分项），不放行。
// 会话未带预算（overmem 关，或守卫关回落 top_k 等分）→ 直接通过（逐位不变）。
struct Qwen4expSessionBudgetInput {
    std::int64_t limit_bytes = -1;  // L（<0 = 取不到 → 拒绝，不放行）
    std::int64_t w_fix = 0;         // 常驻不可换出（除路由专家外的权重 + 固定开销）
    std::int64_t s_state = 0;       // 会话状态（open 期实际分配）
    std::int64_t t_peak = 0;        // 临时区峰值
    std::int64_t r_inflight = 0;    // 在途读取（槽位阶段 = 0）
};
HybridStatus qwen4exp_session_slot_budget_recheck(const Qwen4expSession& session,
                                                  const Qwen4expSessionBudgetInput& in,
                                                  std::string_view task = "g09.hybrid");

// ---- 批4：execute 期 R_inflight 口径（会话预算复核用）----
// overmem 关 → 0（逐位不变）；槽位分派路径 → 0（§6.1「槽位阶段此项为 0」）；
// 同步按需读路径（显式 QWEN4EXP_VD01_SYNCREAD=1 或槽位不可用=回退终点）→ 上界
// max_l(n_expert × b_l)（b_l 与批1 准入/批2 逐槽位预留同口径，见 OverMemStorage）。
std::int64_t qwen4exp_overmem_r_inflight(const Qwen4expWeights& weights,
                                         bool slot_pools_available);

// ---- 批1：H06 grouped 与超内存槽位路径互斥（未知④）----
//
// 超内存开（槽位分派路径）时若与 H06 grouped 同开 = 不支持的组合：显式拒绝（不静默
// 二选一）。返回 true = 冲突；code/message 给出稳定错误码（overmem_h06_grouped_conflict）。
bool qwen4exp_overmem_h06_conflict(bool overmem_on, std::string* code_out,
                                   std::string* message_out);

// J01：取 paged 会话某层某页的可写页（供引擎写路径与页测试使用）：
//   - 缺页 → 分配一块清零新页（refs=1）；
//   - 页被共享（refs>1）→ 写时复制：分配新页、整页拷贝旧内容、替换页表项
//     （旧页 refs 减 1，不被修改）；
//   - 独占页 → 原样返回。
// il ∈ [0, layer_count)，且必须是 ATTN 层；非 paged 会话 / 非 ATTN 层 /
// page_index ≥ 页数上限 → InvalidArgument。额度不足按 OutOfMemory 传播。
HybridStatus qwen4exp_paged_writable_page(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                          Qwen4expSession& session, int il, bool indexer,
                                          std::uint32_t page_index, Qwen4expPagePtr* out,
                                          std::string_view task = "j01.pages");

// J01：页表观测量（paged 会话的已分配页数 / 共享页数 / 字节数 / 引用总数）。
struct Qwen4expPageStats {
    std::uint64_t kv_pages = 0;   // 已分配 KV 页数
    std::uint64_t idx_pages = 0;  // 已分配 indexer 页数
    std::uint64_t shared_pages = 0;  // refs>1 的页数（KV+indexer）
    std::uint64_t refs_total = 0;    // 全部已分配页的引用计数之和
    std::uint64_t live_bytes = 0;    // 已分配页的缓冲字节数（对齐后）
};
HybridStatus qwen4exp_session_page_stats(const Qwen4expSession& session,
                                         Qwen4expPageStats* out,
                                         std::string_view task = "j01.pages");

// J02 prefix 挂接：会话逐层状态缓冲的 CPU 视图（供 engine/qwen4exp_prefix.* 捕获/
// 恢复混合状态检查点的 SSM/conv/PLE 快照与全状态对拍；既有路径不调用、零变化）。
// 按 open_qwen4exp_session 的分配顺序解析；布局与 plan 不符 → InvalidArgument。
//   - ATTN 层：非分页时 kv/idx 给出整块视图；分页时为 nullptr（KV/indexer 走页表
//     共享，见 session.kv_pages/idx_pages）。
//   - SSM 层：conv[0/1] = ssm_conv_a/b，ssm[0/1] = ssm_state_a/b（active = cur 指向
//     的那块，见 session.ssm_conv_cur / ssm_state_cur）。
//   - PLE 层：ple_hist[0/1] = ple_hist_a/b（active 见 session.ple_hist_cur）。
// 单写者口径同会话：视图指针在会话状态被改写前有效。
struct Qwen4expStateLayerView {
    bool attn = false;
    bool ple = false;
    void* kv = nullptr;              // 非分页 ATTN 整块 KV（paged 为 nullptr）
    std::uint64_t kv_bytes = 0;
    void* idx = nullptr;             // 非分页 ATTN 整块 indexer（paged 为 nullptr）
    std::uint64_t idx_bytes = 0;
    void* conv[2] = {nullptr, nullptr};      // SSM conv 历史 a/b
    std::uint64_t conv_bytes = 0;
    void* ssm[2] = {nullptr, nullptr};       // SSM state a/b
    std::uint64_t ssm_bytes = 0;
    void* ple_hist[2] = {nullptr, nullptr};  // PLE conv 历史 a/b
    std::uint64_t ple_hist_bytes = 0;
};
HybridStatus qwen4exp_session_state_views(const Qwen4expSession& session, const Qwen4expPlan& plan,
                                          std::vector<Qwen4expStateLayerView>* out,
                                          std::string_view task = "j02.prefix");

// 释放全部状态缓冲。
void release_qwen4exp_session(rt::BufferPool& pool, Qwen4expSession* session);

// 清空：状态全填 0、position 归 0、tokens_seen 清空（新会话语义）。
// J01 paged：KV/indexer 页全部释放（共享页只减引用，留给其他引用方），并为每个
// ATTN 层重建清零的页 0；clear_ranges（SSM/conv/PLE）照旧清零。
// N1（评审后）：paged clear 事务化——先为全部 ATTN 层分配好新页 0，任一分配失败
// 则释放已分配的新页并原样返回（页表/clear_ranges/position/txn 都不动，不留
// 半清空态）；全部成功后一次性提交（释放旧页、装新页、清零并复位）。
HybridStatus clear_qwen4exp_session(rt::BufferPool& pool, Qwen4expSession& session,
                                    std::string_view task = "g09.hybrid");

// ---------------------------------------------------------------------------
// G10 replay 辅助：会话 fork / 检查点 / 提交回滚（设计 §4.3、§10.2-⑫）
// ---------------------------------------------------------------------------

// 会话深拷贝（fork）：把 src 的完整状态复制进 dst（dst 须已 open 且与 src
// 同 plan/max_ctx，缓冲布局一致）。复制 KV/indexer cache/SSM conv 与 state
// （含双缓冲当前指针）/PLE 历史/position/tokens_seen；权重不随会话复制（多会话
// 共享同一 Qwen4expWeights，G10 新会话并发验收）。src 不被修改。
// J01 paged：KV/indexer 页改为共享页引用（页表项 refs+1、不拷贝页内容；写方在
// 写入共享页前 COW，只读方页内容不变）——fork 成本随实际分配页数走，不再深拷
// 180 MiB（4096 ctx）；SSM/conv/PLE 与 position/tokens_seen 仍深拷贝。paged 与
// 非 paged 会话之间、或 page_tokens 不同 → InvalidArgument。
// I01：src 或 dst 有活动事务分支（txn.mask != 0）→ InvalidArgument（先
// accept/discard）；无活动分支时行为与 G10 完全一致。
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
// （调用方需从 checkpoint 重来）。I01：session 或 checkpoint 有活动事务分支 →
// InvalidArgument（先 accept/discard）。
HybridStatus commit_qwen4exp_session(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights, Qwen4expSession& session,
                                     const Qwen4expSession& checkpoint, std::uint32_t target,
                                     std::uint32_t* out_replayed_steps = nullptr,
                                     rt::BufferId next_logits = 0,
                                     std::string_view task = "g10.replay",
                                     const Qwen4expNextnHook* nextn = nullptr);

// ---------------------------------------------------------------------------
// I01 transaction：逐状态类型临时分支（branch / accept / discard）
// ---------------------------------------------------------------------------
// 五种状态类型各自独立分支（位掩码可任意组合；"接受 0 至全部"= 逐状态混合接受）：
//   kKv      (1<<0): ATTN 层 KV cache（kv_state）
//   kSsm     (1<<1): 递归状态（SSM 层 ssm_state 双缓冲，含 PLE 层的 SSM 槽位）
//   kConv    (1<<2): 卷积历史（SSM conv 历史 + PLE conv 历史）
//   kIndexer (1<<3): 压缩索引缓存（indexer_cache）
//   kSample  (1<<4): 采样/贪心状态（position + tokens_seen）
// 每状态策略（详见 .runs/I01/REPORT.md §1）：
//   Kv / Indexer：按位置 COW —— 分支不拷贝；引擎只写位置 [pos, pos+T) 的行，
//     弃分支时把分支期间写过的行清零（回到从未分支的零尾不变式），零快照内存。
//   Ssm：分支时把每层活跃状态缓冲逐层快照一份（快照内存 = n_ssm层 × 2 MiB，
//     max_ctx 无关）；discard 时把该快照同时写回两块 ping-pong 缓冲并恢复 cur
//     指针。不变式：discard 后两块 ping-pong 缓冲均等于分支时刻活跃缓冲；
//     cur = 分支时刻活跃（找茬 B1 修复：非活跃缓冲不再残留推进后的值）。
//   Conv：同 Ssm——快照每层活跃 conv 历史（SSM conv + PLE conv 历史，≈3.1 MiB）；
//     discard 把快照同时写回两块 ping-pong 缓冲并恢复 ssm_conv_cur / ple_hist_cur。
//   Sample：不存快照，记分支点 position，弃分支时 O(1) 截断 tokens_seen/position。
// 语义红线：discard 后状态与从未分支逐位一致；accept 后与不分支直接推进逐位一致；
// branch 本身不改任何状态缓冲（只读状态 + 分配快照缓冲）。
// 默认 mask==0 为 no-op；session.txn.mask 默认 0 时 append/fork/commit 走 G10 原路径。
//
// 一致性契约（找茬 B2）：
//   - 「一致组合」= 所有状态类型接受/丢弃到同一推进量（I02 验证器的用法：接受 m 个
//     token 时各类型一起停在同一 position；可用 commit 滚动重放到 m 做到）。一致组合
//     的会话继续 append/生成与「不分支直接推进到同一 position」逐位一致。
//   - 「不一致组合」= 部分类型接受、部分丢弃（逐状态混合接受，如接受 Sample 丢弃
//     Kv：position 前进而 KV 恢复到分支点；或接受 Kv 丢弃 Sample：position 回退而
//     KV 保留已接受行）。这类会话各状态的有效长度/有效尾按各类型的 accept/discard
//     规则独立就位（引擎只保证状态缓冲本身按规则就位），其继续使用的语义由调用方
//     负责——引擎不维护跨状态的「有效长度相等」不变量（混合接受后「位置 ≥ position
//     的行恒为 0」不再成立，下一次 append 从当前 position 覆盖写入）。
//   - 同步前提（找茬 N2）：discard 对 KV 行清零、对 SSM/conv 写回是 CPU 直写
//     Shared 缓冲；调用前须确保该会话无在途 GPU 工作（当前 append 同步 submit+wait，
//     紧跟 append 调用天然满足；接入异步路径需先 drain）。
//   - 活动分支期间 fork/commit 一律拒收（先 accept/discard；I02 验证中途需 fork
//     检查点时先收分支）。
inline constexpr std::uint32_t kQwen4expStateKv = 1u << 0;
inline constexpr std::uint32_t kQwen4expStateSsm = 1u << 1;
inline constexpr std::uint32_t kQwen4expStateConv = 1u << 2;
inline constexpr std::uint32_t kQwen4expStateIndexer = 1u << 3;
inline constexpr std::uint32_t kQwen4expStateSample = 1u << 4;
inline constexpr std::uint32_t kQwen4expStateAll =
    kQwen4expStateKv | kQwen4expStateSsm | kQwen4expStateConv | kQwen4expStateIndexer |
    kQwen4expStateSample;

// 开始临时分支：对 branch_mask 选中的状态类型记录分支点/快照。mask==0 → no-op。
// 已在该状态类型的活动分支中再次 branch、或未知位 → InvalidArgument。
// 只要求 session 已 open 且与 plan 匹配；不要求权重（快照只读状态缓冲）。
HybridStatus branch_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     Qwen4expSession& session, std::uint32_t branch_mask = 0,
                                     std::string_view task = "i01.txn");

// 接受分支：mask 选中的状态类型保持分支期间推进后的结果（与不分支直接推进逐位
// 一致），丢弃其分支快照/分支点。mask 必须是当前活动分支位的子集；mask==0 no-op。
HybridStatus accept_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     Qwen4expSession& session, std::uint32_t mask = 0,
                                     std::string_view task = "i01.txn");

// 取消分支：mask 选中的状态类型恢复到分支点（与从未分支逐位一致），丢弃分支
// 记录。mask 必须是当前活动分支位的子集；mask==0 no-op。
// Ssm/Conv：两块 ping-pong 缓冲均写回分支时刻活跃缓冲，cur=分支时刻活跃；
// Kv/Indexer：分支期间写过的行清零；Sample：position/tokens_seen 回分支点。
// J01（paged 会话）：
//   - discard(Kv|Indexer) 同时给出时，区间涉及的页号先做联合 COW：同一页号的 KV 页
//     与 indexer 页同生死——任一侧被共享（refs>1）则两表同页号一起换新页（私有），
//     任一侧缺页则另一侧也补清零页；只读共享方（fork 源）页逐位不变；清零只写本
//     会话私有页。不变式：discard 后区间 [branch_pos, high_water) 的每一行，两表
//     都在本会话私有页上（或都回分支前值/零），KV 与 indexer 的页表项页号一一配对。
//     单类型 mask（只 Kv 或只 Indexer）不做配对（保持 I01 独立状态类型契约）。
//   - discard / accept 清位后 high_water 回到各自 branch_pos（非活动状态不残留跨
//     分支区间记账）。
HybridStatus discard_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                      Qwen4expSession& session, std::uint32_t mask = 0,
                                      std::string_view task = "i01.txn");

// ---------------------------------------------------------------------------
// I07 截断式接受（QWEN4EXP_ACCEPT_MODE={replay,truncate}，默认 replay = 现状零变化）
// ---------------------------------------------------------------------------
// replay  ：I02 现状——branch(All) → T=k 批量 append → accept(All) → commit 滚动重放到
//           p+accepted（重放 accepted 步 T=1 全层前向；接受率低时比逐步解码还慢）。
// truncate：不重放全层。批量 append 之后：
//   1) KV / indexer：COW 部分丢弃——清零 [p+m, p+k) 行，保留已接受的 [p, p+m) 行
//      （zeroPositionRows 同款行语义）；
//   2) SSM state / conv 历史 / PLE 历史：顺序状态无法原地回退——先用 I01 分支快照恢复
//      到 p，再用批量 append 期间捕获的「SSM/PLE 层输入」把前 m 个 token 的**状态更新段**
//      重放一遍（只更新状态：gdn_input_project → conv → 递推；不跑 ATTN / MoE / 输出头，
//      不写 KV/indexer，不算 logits）→ 状态与「直接推进 m 步」逐位一致（含 ping-pong
//      双缓冲与 cur 指针）；
//   3) position = p+m、tokens_seen 截断到 p+m；分支清除（等价 accept(All)）。
// 目标：接受 m 个 token 的总前向成本 < m × decode 步（批量 T=k 一次 + 纠正位一次 T=1，
// 无 m 次全层重放）。
enum class Qwen4expAcceptMode : std::uint8_t { Replay = 0, Truncate = 1 };

// 开关 QWEN4EXP_ACCEPT_MODE：只认恰好 "truncate" 为 Truncate；未设/"replay"/其他 → Replay
// （默认 replay = 现状零变化）。每次现读 env（测试可切换）。
Qwen4expAcceptMode qwen4exp_accept_mode_from_env();

// 截断式接受的「批量 append 期间捕获」（全部是 BufferPool 缓冲，GPU 拷贝，无主机往返）。
// 由调用方（verify_draft）按批大小 k 分配并在批量 append 后交给 truncate_qwen4exp_session：
//   layer_bufs[il]（非 0）：第 il 层（仅 SSM/PLE 层）的输入 res_hc [k, hc_dim] f32；
//   trunk_buf（非 0）：本批 trunk 末层输出 res_hc [k, hc_dim] f32（MTP nextn 的 pending_h
//                      回退到 p+m−1 用）；
//   nextn_pending_buf（非 0）：批量前 nextn_pending_h 的快照 [hc_dim] f32（m=0 时回退用）。
struct Qwen4expAcceptCapture {
    // layer_bufs[il]（SSM/PLE 层）：该层 SSM 子块的输入——attn 侧 HC mix 产出的单流
    //   cur [k, n_embd] f32（= runSsmBlock 的 cur；PLE 层在 PLE 注入之后）；
    rt::BufferId* layer_bufs = nullptr;  // [layer_count]；ATTN 层槽位为 0（不捕获）
    // ple_in_bufs[il]（仅 PLE 层）：该层输入 res_hc [k, hc_dim] f32（ple_inject 的 hidden）。
    rt::BufferId* ple_in_bufs = nullptr;
    rt::BufferId trunk_buf = 0;
    rt::BufferId nextn_pending_buf = 0;
    // [layer_count * 3]（可空）：批量前各 SSM/PLE 层的**非活跃** ping-pong 缓冲快照
    // （[il*3+0]=SSM state、[il*3+1]=SSM conv 历史、[il*3+2]=PLE 历史；无该状态/ATTN 层为 0）。
    // 仅 m==0（全错，截断到分支点）时用于把非活跃缓冲也恢复成「直接推进 0 步」的样子。
    rt::BufferId* inactive_bufs = nullptr;
    std::uint32_t tokens = 0;            // 批大小 k（须 == 批量 append 的 tokens）
};

// 截断会话到 target（p ≤ target ≤ p+k），前置：
//   - session 有活动分支 branch(All)（分支点 p = tx.branch_pos[0]==[3]==[4]）；
//   - 分支之后做过一次 T=k 的批量 append（session.position == p+k），capture 为该次
//     append 的捕获（capture.tokens == k）；
//   - target == p+k（全对，无需截断）时只做 accept(All)（不重放）。
// 调用后：session.position == target；tokens_seen 截断到 target；无活动分支；
//   主状态（KV/indexer 行、SSM state/conv 历史/PLE 历史含双缓冲与 cur、position、
//   tokens_seen）与「从 p 直接推进 m=target−p 步」逐位一致；H03 rope 缓存保留
//   [0, target/ratio) 已缓存块（行未变，仍有效），其余作废待重算。
// 失败时 session 状态不保证（同 commit 口径）：**所有失败出口都释放分支快照**
//   （ssm_snap / conv_snap，照 accept(All) 的释放口径）并清除 kQwen4expStateAll 位——
//   失败后分支作废、不泄漏快照；调用方须 discard / 重开 / 重新 branch 后再用。
HybridStatus truncate_qwen4exp_session(rt::PipelineCache& cache, rt::QueueSet& queues,
                                       rt::BufferPool& pool, const Qwen4expPlan& plan,
                                       const Qwen4expWeights& weights, Qwen4expSession& session,
                                       std::uint32_t target, const Qwen4expAcceptCapture& capture,
                                       std::string_view task = "i07.truncate");

// ---------------------------------------------------------------------------
// 逐层 / 逐栈 / 输出头
// ---------------------------------------------------------------------------

// 中间层导出（旁路读取，零副作用；I04 §3.2 与 I05 §3.3 共用同一机制，三路目标可单用可并用）：
//   layers[i] 为要导出的层号（< plan.layer_count()）；count==0（默认）即空导出：
//   现路径零变化、不做任何额外工作。命中 layers[i]==il 时：
//   outs_host[i]（可空，I05 DFlash2）：调用方持有的 [tokens, n_embd] f32 主机数组，写该层
//     attention 的输入读（attn 侧 HC mix 产出的单流 mixed，sglang qwen4_exp DFLASH aux
//     capture 口径）；不是层输出、不是 output hc_mix、不是 4 流等权均值。
//   outs[i]（可空，I04 口径保留）：rt::BufferId，调用方持有的 [tokens, n_embd] f32 缓冲，
//     写该层输出 res_hc_out 经 output hc_mix（w_inject=0，weights.output_hc_*）归约的 mixed。
//   raw_outs[i]（可空，I04）：rt::BufferId，调用方持有的 [tokens, hc, n_embd] f32 缓冲，
//     写本层 res_hc_out 原样（不归约、不读 output_hc_*；MTP nextn 头的 8192 宽 hidden 路）。
//   校验：count>0 时 layers 非空且三路目标至少一路非空；层号越界、主机数组为空、缓冲为 0
//   或与 res_hc/res_hc_out 别名 → InvalidArgument；写 outs 时要求 output_hc_* 已加载。
struct Qwen4expLayerExport {
    const std::uint32_t* layers = nullptr;
    float** outs_host = nullptr;   // I05：每项 [tokens, n_embd] f32 主机数组（attn 输入读）
    rt::BufferId* outs = nullptr;  // I04：每项 [tokens, n_embd] f32 缓冲（层输出 output hc_mix）
    rt::BufferId* raw_outs = nullptr;  // I04：每项 [tokens, hc, n_embd] f32 缓冲（层输出原样）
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
// I07：尾参 capture 非空时（截断式接受）顺带捕获 SSM/PLE 层输入 / trunk 末层输出 /
// nextn pending_h 快照（见 Qwen4expAcceptCapture）；默认 nullptr = 零变化。
HybridStatus append_qwen4exp_session(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights,
                                     Qwen4expSession& session, const std::int32_t* token_ids,
                                     std::uint32_t tokens, rt::BufferId logits_out,
                                     std::string_view task = "g09.hybrid",
                                     const Qwen4expLayerExport& export_spec = {},
                                     const Qwen4expNextnHook* nextn = nullptr,
                                     const Qwen4expAcceptCapture* capture = nullptr);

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

// I02 投机开关（环境变量 QWEN4EXP_SPEC；默认 0 = 关，零行为变化）。
// 取值 "1" 为开，未设/"0"/其他为关；每次调用现读环境（测试可切换）。
// 开态由 engine/qwen4exp_verify.cpp 的 generate_qwen4exp_spec 消费；关态该入口
// 直接委托下面的 generate_qwen4exp，本文件原路径（G10/I01）零变化。
bool qwen4exp_spec_enabled();

// 贪心生成：由 prompt_ids 起步（调用方先 open session），逐 token argmax，
// 遇 eos_id 停止；max_tokens 上限；collect_logits=true 时保留每步 logits
// （用于 16 步 logits 对拍）。返回生成结果。should_cancel 可为空。
// 开关 QWEN4EXP_SCHEDULER（默认 0，J04a）：0=现单会话直通路径（本函数上面的循环，
// 一行未变）；1=提交一个 job 给 engine/qwen4exp_scheduler 的调度器并驱动到完成
// （块步骤走 qwen4exp_run_block；结果与直通路径逐位一致）。非法 env 值 →
// InvalidArgument。
HybridStatus generate_qwen4exp(rt::PipelineCache& cache, rt::QueueSet& queues,
                               rt::BufferPool& pool, const Qwen4expPlan& plan,
                               const Qwen4expWeights& weights, Qwen4expSession& session,
                               const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                               std::int32_t eos_id, std::uint32_t max_tokens,
                               bool collect_logits, Qwen4expGenerateResult& out,
                               const std::function<bool()>& should_cancel = {},
                               std::string_view task = "g09.hybrid");

// ---------------------------------------------------------------------------
// J04a：可重入块步骤（块 = 一次 append 调用；调度器的块执行入口）
// ---------------------------------------------------------------------------
// 设计 J-engine v2 §5.1-3/4：一个「块」= 一次 append 调用——预填块、decode 步或
// 投机验证块。块步骤内部照旧 submitAndWait 同步；块之间返回调度循环（可切换
// 会话）。数值语义与 append_qwen4exp_session 逐位一致（同一 appendCore 核心）：
// 只改调用粒度（从「一口气跑完」到「逐块跑、块间可切换会话」），不改数值语义。
//
// 会话级 Scratch（跨块保持、块间不释放）：Qwen4expBlockExecutor 持有一组从 pool
// 借出的块级临时缓冲（resA/resB [block_tokens, hc_dim] f32 + logits
// [block_tokens, vocab] f32），块步骤复用、不逐块借还，直到 executor_release 才
// 归还池。层内临时缓冲（run_qwen4exp_layer 的 Scratch）仍按层借还——其生命周期在
// 单层调用内、不跨块（临时缓冲生命周期审计见 J04a 报告）。
//
// 开关 QWEN4EXP_SCHEDULER（默认 0=现单会话直通路径零变化）：
//   0/false/off/未设：generate_qwen4exp 走原循环，append 走原局部 Scratch；
//   1/true/on      ：generate_qwen4exp 走 qwen4exp_scheduler 的调度器（单 job）；
//   其他值         ：generate_qwen4exp / qwen4exp_scheduler_enabled 返回 InvalidArgument。
// 本头只读 env（qwen4exp_scheduler_enabled），运行中切换只影响之后的调用。
enum class Qwen4expBlockKind : std::uint8_t {
    PrefillChunk = 0,  // 预填块：一次 append T 个 token（J04a 调度器把整段 prompt
                       // 作为一个预填块，T=prompt_tokens；T=32/64 分块留 J04c）
    DecodeStep = 1,    // decode 步：一次 append 1 个 token（T 必须 == 1）
    SpecVerify = 2,    // 投机验证块：一次 append k 个草稿 token（T=k；I02 verify_draft
                       // 的批量前向当一个块。本卡只预留块类型与同一 append 路径，
                       // 与 I02 ScriptedDraftSource 的联调留 I02 合入后的卡）
};
const char* to_string(Qwen4expBlockKind kind);

// 会话级块执行器（不透明句柄；定义在 qwen4exp.cpp）。
struct Qwen4expBlockExecutor;

struct Qwen4expBlockExecutorStats {
    std::uint32_t block_tokens = 0;  // 当前容量（token 数；≥1）
    std::uint64_t res_bytes = 0;     // resA（= resB）缓冲字节数 = block_tokens×hc_dim×4
    std::uint64_t logits_bytes = 0;  // 块 logits 缓冲字节数 = block_tokens×vocab×4
    std::uint64_t pool_allocs = 0;   // 从池实际分配次数（create/扩容；块执行期间不分配）
    std::uint64_t blocks_run = 0;    // 已执行块数
    std::uint32_t last_tokens = 0;   // 最近一块的 token 数（= 该块 logits 行数）
};

// 创建/释放块执行器：create 按 block_tokens 一次性从 pool 借 resA/resB/logits；
// release 归还全部缓冲并置空句柄（*exec 可为 nullptr，no-op）。block_tokens==0 /
// out==nullptr → InvalidArgument；分配失败 → RuntimeError（池错误原样保留）。
HybridStatus qwen4exp_block_executor_create(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                            std::uint32_t block_tokens,
                                            Qwen4expBlockExecutor** out,
                                            std::string_view task = "j04.scheduler");
void qwen4exp_block_executor_release(rt::BufferPool& pool, Qwen4expBlockExecutor** exec);
HybridStatus qwen4exp_block_executor_stats(const Qwen4expBlockExecutor& exec,
                                           Qwen4expBlockExecutorStats* out,
                                           std::string_view task = "j04.scheduler");
rt::BufferId qwen4exp_block_executor_logits_id(const Qwen4expBlockExecutor& exec);
// 执行器块 logits 缓冲的 CPU 指针：[block_tokens, vocab] f32；最近一块的有效行是
// 前 last_tokens 行（行 last_tokens-1 = 预测下一位置的 logits）。
const float* qwen4exp_block_executor_logits_host(const Qwen4expBlockExecutor& exec);

// 执行一个块：一次 append（T=tokens 个 token）→ logits 写进执行器的块 logits 缓冲
// （[tokens, vocab]，行 tokens-1 = 预测下一位置的 logits）。
//   - tokens ∈ [1, max_ctx]；DecodeStep 必须 tokens == 1；kind 非法 → InvalidArgument。
//   - tokens > 执行器容量 → 自动扩容（归还旧缓冲、按 tokens 重新分配；池分配失败则
//     保留旧缓冲并返回错误）。
//   - 会话状态 / position / tokens_seen / txn 高水位记账与 append_qwen4exp_session
//     完全一致（同一 appendCore）；失败语义同 append（position 与 tokens_seen 不推进）。
//   - kind 记入执行器 stats 与调度器块日志；三种块走同一 append 路径（数值逐位一致）。
HybridStatus qwen4exp_run_block(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, Qwen4expBlockExecutor& exec,
                                Qwen4expSession& session, Qwen4expBlockKind kind,
                                const std::int32_t* token_ids, std::uint32_t tokens,
                                std::string_view task = "j04.scheduler");

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_HPP
