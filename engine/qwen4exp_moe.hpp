// engine/qwen4exp_moe.hpp —— G07：MoE 路由（分数 + 选取 + 权重归一）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.2（ffn_gate_inp [2048,256]
// F32）、§5.2 MoE 路由行、§5.3 G07 行、§7.2 G07 行、§10.1-⑦（并列冻结规则）、
// §10.2-⑬（softmax 在 CPU 算）、§10.2-⑳（手算锚点）、§3.2 档 E（精确比较）。
//
// 范围：路由分数（gemm/gemv 2048→256）+ softmax（256 路）+ top-8 选取 +
// 重归一（权重和 clamp 2^-14）。**不做**专家前向/合 并（G08）、不做共享专家
// （G08）、不读 GGUF（权重缓冲由调用方持有，G09 传入）。
//
// 流程（moe_route）：
//   1. 路由 logits：T=1 走 E05 rt::gemv_f32，T>1 走 E06 rt::gemm_f32
//      （ffn_gate_inp [n_expert, n_embd] F32 权重 × cur [T, n_embd] → logits
//      [T, n_expert]，缓冲池临时缓冲，Shared 存储，gemm/gemv 返回即完成）；
//   2. softmax + top-8 + 重归一在 CPU（v1 决策，见 runtime/qwen4exp_kernels_moe
//      .hpp），按冻结参照 gguf/scalar/moe_route.py 的 f64 运算顺序复刻，输出
//      float32 权重（= float32(参照) 逐位一致）与整数专家 ID。
//
// 并列规则（§10.1-⑦）：按 (-prob, index) 排序 —— 权重降序、并列索引小者
// 优先（冻结，与 moe_route.py 一致）。llama.cpp ggml_argsort_top_k 用
// std::sort(DESC)，对并列元素的相对顺序未定义（实测选索引大者），与冻结规则
// 「索引小者优先」不一致；G07/G08 不走 llama.cpp 式 argsort（本实现用显式
// (-prob, index) comparator + partial_sort，参照用 key=(-prob, index)），若将来
// 改走 llama.cpp 式 argsort 需先钉死并列口径。
//
// 档 E「逐位相等」的前提声明（评审 N1 / 找茬观察1）：
//   - 逐位相等只承诺「给定 logits 之后的路由数学段」（softmax / top-8 / 重归一），
//     且成立前提是输入 logits 为精确值——本卡测试用整数权重与输入把点积钉成
//     精确整数（|logit| ≤ 2048·6 = 12288 < 2^24，f32 乘加无舍入），GPU gemv/gemm
//     算出的 f32 logits 与参照对同一组 f32 logits 现算的 logits 逐位相同；
//   - 真实推理路径（G09 传入真实量化权重）上 logits 由 GPU 按量化权重做 f32 分块
//     累加得到，与参照 f32 顺序累加舍入路径不同 → logits 不会逐位相等，那条路径
//     按档 A（rtol/atol）比对，属 G09 端到端对拍，不在本卡承诺内；
//   - 等价性论证依赖 softmax 概率全正且同量级。参照 weights_sum 用 Python 内置
//     sum（CPython 3.12+ 对浮点做 Neumaier 补偿求和），本实现按选中顺序累加；
//     两者在本卡覆盖的测试向量上一致（测试逐位验证），一般输入下末位可能不同，
//     届时按档 A。若将来 MoE 权重分布出现负概率或异量级，等价性论证需重做。
//
// 错误返回（contracts.md「错误带对象定位」）：MoeStatus{code, stage, object,
// task="g07.moe", message, runtime}；来自底层 rt 的错误原样保留在 runtime。
#ifndef ENGINE_QWEN4EXP_MOE_HPP
#define ENGINE_QWEN4EXP_MOE_HPP

#include "buffer.hpp"
#include "pipeline.hpp"
#include "qwen4exp_storage.hpp"  // 批4：真实存储读取器 / OverMemStorage
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {
// 主模型常量（模型 KV：expert_count=256、expert_used_count=8）。
inline constexpr std::uint32_t kQwen4NExpert = 256;
inline constexpr std::uint32_t kQwen4NExpertUsed = 8;

enum class MoeCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    RuntimeError,
};

// "OK" / "INVALID_ARGUMENT" / "RUNTIME_ERROR"。
const char* to_string(MoeCode code);

struct MoeStatus {
    MoeCode code = MoeCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task = "g07.moe";
    std::string message;
    rt::Status runtime;  // 来自 rt 的错误原样保留（否则为默认 Ok）

    bool ok() const { return code == MoeCode::Ok; }
};

// 路由输出：[tokens, top_k] 行主序。expert_ids 为 uint32（0..n_expert-1），
// weights 为 f32（已重归一并 clamp）；每行按权重降序、并列索引升序。
struct MoeRouteResult {
    std::uint32_t tokens = 0;
    std::uint32_t n_expert = 0;
    std::uint32_t top_k = 0;
    std::vector<std::uint32_t> expert_ids;  // [tokens * top_k]
    std::vector<float> weights;             // [tokens * top_k]
};

// 纯 CPU 入口（host logits 指针，不碰 GPU）：对每个 token 做 softmax →
// top-k（并列索引小者优先）→ 重归一（权重和 clamp 2^-14）。logits 为
// [tokens, n_expert] 行主序 float32。失败（空指针/维度非法/溢出）返回
// InvalidArgument（stage="engine"，object 指出参数名），out 清空。
MoeStatus moe_route_logits(const float* logits, std::uint32_t tokens, std::uint32_t n_expert,
                           std::uint32_t top_k, MoeRouteResult& out,
                           std::string_view task = "g07.moe");

// GPU 调度入口：cur [tokens, n_embd] f32（路由输入，G09 传 ffn 侧 hc_mixed）、
// ffn_gate_inp [n_expert, n_embd] f32；输出 out（见上）。内部向 pool 借一块
// [tokens, n_expert] f32 的 logits 缓冲，返回前归还。
// 参数约束：1 ≤ n_embd ≤ 8192、1 ≤ tokens ≤ 2097152、1 ≤ n_expert ≤ 1048576、
// 1 ≤ top_k ≤ n_expert、tokens·n_embd / tokens·n_expert ≤ 2^32−1；
// 违反返回 InvalidArgument，不碰 GPU。底层 gemv/gemm 失败返回 RuntimeError
// （runtime 字段保留原错误）。
MoeStatus moe_route(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                    rt::BufferId cur, rt::BufferId ffn_gate_inp,
                    std::uint32_t n_embd, std::uint32_t tokens, MoeRouteResult& out,
                    std::uint32_t n_expert = kQwen4NExpert,
                    std::uint32_t top_k = kQwen4NExpertUsed,
                    std::string_view task = "g07.moe");

// ===========================================================================
// G08：MoE 专家合并（被选专家 SwiGLU + 共享专家 SwiGLU/门 + 加权合并）
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.2（ffn_gate_exps/ffn_up_exps
// [n_embd, ff, n_expert] Q4_K、ffn_down_exps [ff, n_embd, n_expert] Q4_K、
// ffn_gate_inp_shexp [n_embd] F32、ffn_{gate,up,down}_shexp Q8_0）、§5.2
// 「MoE 专家合并」行、§5.3/§7.2 G08 行、§10.2-⑭（mul_mat_id 按 id 循环调
// E05 gemv_q4_k）、§10.2-⑲（加权顺序 = 路由顺序）、§3.2 档 B/E。
//
// 计算（逐 token；全部 f32 行主序，布局与 dump 张量形状一致）：
//   1. 被选专家 gate/up：mul_mat_id（Q4_K 三维权重按 expert_ids 切片）→
//      gate[T, n_used, ff]、up[T, n_used, ff]；
//   2. swiglu：h = silu(gate) * up（**无 swiglu_clamp**：llama-graph.cpp:2225
//      -2229 的 limit 分支（白名单在 :2228：MAPLE/DEEPSEEK4/DFLASH/HY_V4 不含
//      qwen4exp）；找茬 N6；行号经本机 llama.cpp 源码快照核对）；
//   3. 被选专家 down：mul_mat_id（输入按 slot：x 为 [T, n_used, ff]）→
//      down[T, n_used, n_embd]（MUL_MAT_ID 的 slot 顺序 = expert_ids 顺序）；
//   4. 共享专家：gate_shexp/up_shexp 用 E06 gemm_q8_0（T>1）或 E05 gemv_q8_0
//      （T=1）→ swiglu → down_shexp → shared_val[T, n_embd]（qwen4exp.cpp:1009
//      -1017 build_ffn(SILU, PAR)）；
//   5. 共享门：sig[t] = sigmoid(ffn_gate_inp_shexp · cur[t])（逐 token 标量，
//      **无 clamp**；qwen4exp.cpp:1020-1024 build_lora_mm + ggml_sigmoid）；
//   6. 合并：ffn_out[t] = Σ_{k=0}^{n_used−1} down[t,k] · weights[t,k] +
//      shared_val[t] · sig[t]——前一项先按 **slot 0→n_used−1 顺序**（= 路由
//     顺序，不排序不去重）加权求和，最后加共享项（llama-graph.cpp:2331-2345
//     的 cur_experts[i] 视图（:2333）与 moe_out = cur_experts[0]（:2339）、
//     moe_out = ADD(moe_out, cur_experts[i])（:2342），以及 qwen4exp.cpp:
//     1029-1030 的 ffn_out = ADD(moe_out, ffn_shexp_gated)；行号经本机
//     llama.cpp 源码快照核对）。
//
// 专家顺序与权重（§10.2-⑲；G07 的 moe_route 输出已按此序）：expert_ids[t][k]
// 与 weights[t][k] 的 k = slot；**moe_experts 不读 ffn_gate_inp、不做路由**，
// 调用方把 moe_route 的 expert_ids/weights（host 侧 [tokens*n_used] 行主序）
// 原样传入；本函数不排序、不去重、不重归一权重。
//
// 参数：
//   cur              [tokens, n_embd] f32（ffn 侧 hc_mixed，G09 传）
//   ffn_gate_exps    [n_embd, ff, n_expert] Q4_K（in=n_embd, out=ff）
//   ffn_up_exps      [n_embd, ff, n_expert] Q4_K
//   ffn_down_exps    [ff, n_embd, n_expert] Q4_K（in=ff, out=n_embd）
//   ffn_gate_inp_shexp [n_embd] f32（共享门）
//   ffn_gate_shexp   [n_embd, ff] Q8_0（in=n_embd, out=ff）
//   ffn_up_shexp     [n_embd, ff] Q8_0
//   ffn_down_shexp   [ff, n_embd] Q8_0（in=ff, out=n_embd）
//   expert_ids       host [tokens*n_used] u32，0 基、顺序=权重顺序=累加顺序
//   weights          host [tokens*n_used] f32（moe_route 的重归一权重）
//                    **数值契约（找茬 N6）**：weights 语义 = G07 `moe_route` 的
//                    输出（softmax 重归一后恒正）。本函数只查 nullptr，**不校验
//                    数值**——NaN/Inf/负值会原样参与加权累加并静默扩散到
//                    ffn_out；调用方不得把未经 G07 路由校验的权重传进来。
//   ffn_out          [tokens, n_embd] f32（本函数写）
//
// 约束：1 ≤ n_embd ≤ 8192、1 ≤ ff ≤ 8192、1 ≤ tokens ≤ 2097152、
// 1 ≤ n_expert ≤ 1048576、1 ≤ n_used ≤ 1024（允许重复 id，不要求 n_used ≤ n_expert）、
// 各缓冲元素数 ≤ 2^32−1；
// **expert_ids 全部在 [0, n_expert) 内（越界 → InvalidArgument，object=
// "expert_ids"，报错带 (t, k) 与实际 id）**。参数非法在碰 GPU 之前拒绝。
// 临时缓冲（10 块，随 tokens 缩放）由本函数向 pool 借并在返回前归还；任何
// 失败路径（含底层 rt 错误）都先归还临时缓冲再返回。底层 rt 错误包装为
// MoeCode::RuntimeError（runtime 字段保留原错误，object 指出环节）。
//
// 档 B（矩阵乘，E06 §4.3：atol = 4u·(nnz+1)·S_A、rtol = 2u）与档 A（swiglu/
// sigmoid 逐点：rtol=2e-6、atol=1e-12）的逐元素判定见 G08 测试；加权顺序与
// 重复专家用精确整数用例（档 E，逐位）。性能不在 G 阶段（按 id 循环调 gemv，
// 每 (t, k) 三次字节拷贝 + 一次 gemv）。
MoeStatus moe_experts(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      rt::BufferId cur, rt::BufferId ffn_gate_exps,
                      rt::BufferId ffn_up_exps, rt::BufferId ffn_down_exps,
                      rt::BufferId ffn_gate_inp_shexp, rt::BufferId ffn_gate_shexp,
                      rt::BufferId ffn_up_shexp, rt::BufferId ffn_down_shexp,
                      const std::uint32_t* expert_ids, const float* weights,
                      rt::BufferId ffn_out, std::uint32_t n_embd, std::uint32_t ff,
                      std::uint32_t tokens, std::uint32_t n_expert = kQwen4NExpert,
                      std::uint32_t n_used = kQwen4NExpertUsed,
                      std::string_view task = "g08.moe");

// ---- 批3：VE01/VE02 槽位分派几何（overmem 开时 moe_experts 的真执行路径）----
//
// 超内存开启时，路由专家的 gate/up/down 三段不整组常驻，而是按 (层,专家) 从槽位池
// 借还：每层一个 VESlotPool（load 期构造、会话持有）；本层段几何给出三个专家张量
// 各自的 (切片缓冲, 段内偏移) 序列，按全局专家号索引。moe_experts_slot_dispatch 对
// 本层路由专家逐个 assign 槽位（命中复用 / 未命中按 VE02 LRU 驱逐）→ 用槽位段缓冲
// 调 mul_mat_id_q4_k_per_expert（按段 gemv）→ releaseOccupancy 还槽。
//
// 段几何：gate/up/down 是三个独立张量，各含 n_expert 个专家段；第 e 个专家段在整
// 张量内偏移 = e × (tensor.nbytes / n_expert)。槽位缓冲是「段缓冲」（大小 = alignUp
// 段字节），整段 Q4_K 行主序；段内偏移通常为 0（槽位段缓冲只装一段）。复用整张量
// 缓冲（未走槽位的层）时 w_buf = 整张量缓冲、w_offs = e×sliceBytes。
struct MoeExpertSlotGeom {
    // 三个专家张量（gate/up/down）各自：w_bufs[e] = 承载第 e 个专家段的缓冲 id，
    // w_offs[e] = 该段在 w_bufs[e] 内的字节偏移（144 块对齐）。大小 = n_expert。
    // 批3 口径：geom 按专家号索引（每专家预填好的段缓冲，无存储重读；storage==nullptr
    // 时用这一组字段，保 VE02/既有用例逐位不变）。
    std::vector<rt::BufferId> gate_w_bufs;
    std::vector<std::uint64_t> gate_w_offs;
    std::vector<rt::BufferId> up_w_bufs;
    std::vector<std::uint64_t> up_w_offs;
    std::vector<rt::BufferId> down_w_bufs;
    std::vector<std::uint64_t> down_w_offs;
    // 批4：槽位段缓冲（按 slot_index 索引；大小 = slots_per_layer）。storage 非空时
    // 用这一组：assign 命中/驱逐后，未命中槽从存储真实重读到 slot_*_bufs[slot] 对应
    // 段缓冲（内容随槽位复用而变化，故不能按专家号索引）。空 = storage 模式缺几何，
    // 确定性拒绝（InvalidArgument，不静默回退）。
    std::vector<rt::BufferId> slot_gate_bufs;
    std::vector<rt::BufferId> slot_up_bufs;
    std::vector<rt::BufferId> slot_down_bufs;
};

// 批4：专家路径统计（同步按需读 / 槽位分派共用；测试与证据用）。
struct MoeExpertPathStats {
    bool ok = false;
    std::uint32_t unique_experts = 0;  // 本层路由专家去重数（原序去重）
    std::uint32_t waves = 0;           // 分波数（槽位路径：0 = 未用槽位）
    std::uint32_t evictions = 0;       // 槽位路径：驱逐次数（assign evicted）
    std::uint32_t content_hits = 0;    // 槽位路径：命中已有内容次数
    std::uint64_t read_bytes = 0;      // 实际从存储读入的原始字节
    std::uint64_t inflight_bytes = 0;  // R_inflight / 层工作集字节（= unique × b_l）
    std::uint64_t temp_bytes = 0;      // 本层临时段缓冲分配字节（对齐后）
    std::uint64_t reads = 0;           // 存储 readSegment 次数
    std::uint64_t retries = 0;         // 存储重读次数
    // ---- 批5：异步预取/分波计数（VF02；槽位路径）----
    std::uint32_t content_misses = 0;        // assign 未命中（需重读）
    std::uint32_t wave_capacity = 0;         // 实际波容量 C（≤ 槽数 N）
    bool prefetch_active = false;            // 本次是否走异步预取（env 开 + 存储就绪）
    bool prefetch_double_buffer = false;     // 是否双缓冲（C = N/2，本波计算时读下一波）
    std::uint64_t prefetch_submitted = 0;    // 成功入队（读线程将领取）
    std::uint64_t prefetch_claimed = 0;      // 读线程已领取
    std::uint64_t prefetch_settled = 0;      // 读完成且校验通过、被执行线程消费
    std::uint64_t prefetch_cancelled = 0;    // 撤销未领取的旧请求（含孤儿）
    std::uint64_t prefetch_fallback_sync = 0;  // 预取不可用后的原槽同步补读（安全）
    std::uint64_t prefetch_queue_full = 0;   // 队满拒绝次数
    std::uint64_t prefetch_enqueue_timeouts = 0;  // 入队超时次数
    std::uint64_t prefetch_late_writes = 0;  // 迟到写（隔离放弃后旧读才返回；只回收一次）
    std::uint64_t prefetch_reclaimed = 0;    // 真实排空后回收（只做一次）
    std::uint64_t prefetch_isolated = 0;     // 隔离计费次数（旧读未停/零重写）
    std::uint64_t prefetch_reader_exits = 0; // 读线程退出次数
    std::string fallback_reason;             // 首个回退原因（稳定码；空 = 无回退）
};

// 批3 VE01/VE02 槽位分派的 moe_experts（overmem 开时的真执行路径）：与 moe_experts
// 数值契约相同（同一路由、同一 swiglu/共享专家/合并），只把路由专家的 gate/up/down
// 三段从「整张量缓冲」改为「按 (层,专家) 借还的槽位段缓冲」——逐专家 assign/bind
// 段地址/校验/逐段 gemv/release。H06 grouped 与此路径互斥（批1 已定：overmem 开 +
// h06GroupEnabled 显式拒），故本路径不走 grouped。段几何/槽位池由调用方（runFfnBlock）
// 给出；slot_pools[layer] 为空或段几何不全 → 确定性拒绝（不静默回退整张量路径）。
//
// 参数语义与 moe_experts 一致（cur/ffn_*_shexp/expert_ids/weights/ffn_out/…），
// 另加 layer（槽位池层号）、slot_pool（本层池）、geom（本层段几何）。共享专家仍走
// 原整张量缓冲（ffn_*_shexp 不变）。
// 批4 升级（槽位路径真驱逐/重读）：storage 非空时按槽位号取槽段缓冲（geom.slot_*），
// 每次 assign 未命中（空槽新放/驱逐复用）从存储真实读入该槽三段并校验；本层唯一路由
// 专家数 > 槽数时按槽数分波（每波 assign→（按需重读）→逐波 gemv/swiglu→release），
// 逐位与 moe_experts 相同（同内核、同参数、同路由顺序；分波只改「同时驻留哪些」）。
// storage 为空 = 批3 行为（geom 按专家号预填段缓冲、无重读；既有用例逐位不变）。
// 批5（VF02）：storage 非空且 QWEN4EXP_VF02_PREFETCH 开（默认关）时，槽位分派走异步
// 预取 + 分波（engine/qwen4exp_prefetch_async.hpp）：固定 1 读线程 + 有界队列，波 k
// 计算时读波 k+1（N ≥ 2·top-k 时双缓冲 C=⌊N/2⌋）；预取不可用（队满/入队超时/读线程
// 退出）撤销未领取后原槽同步补读，旧读未停（等待超时且已领取）隔离计费零重写；计数
// 落在 MoeExpertPathStats。开关关 → 批4 同步槽位分派逐位不变。
MoeStatus moe_experts_slot_dispatch(
    rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool, int layer,
    rt::VESlotPool& slot_pool, const MoeExpertSlotGeom& geom, rt::BufferId cur,
    rt::BufferId ffn_gate_inp_shexp, rt::BufferId ffn_gate_shexp, rt::BufferId ffn_up_shexp,
    rt::BufferId ffn_down_shexp, const std::uint32_t* expert_ids, const float* weights,
    rt::BufferId ffn_out, std::uint32_t n_embd, std::uint32_t ff, std::uint32_t tokens,
    std::uint32_t n_expert, std::uint32_t n_used, std::string_view task = "g08.moe",
    OverMemStorage* storage = nullptr, MoeExpertPathStats* stats = nullptr);

// 批4：VD01 同步按需读真执行（architecture.md §9.1）——无槽位、无缓存。
// 每层：路由专家原序去重 → 逐专家逐段从分片文件真实读入临时缓冲并校验（OverMemStorage：
// 绕页缓存 + 边界检查 + SHA-256 校验 + 读错分类/重试 + R_inflight 记账）→ 提交本层专家
// 批次（与 moe_experts / 槽位分派同一 mul_mat_id_q4_k_per_expert 内核、同一路由顺序）→
// 等完成 → 交还临时缓冲。合法工作集不设 ≤top-k 上限（层并集可到 n_expert）。
// 数值与全内存 moe_experts 路径逐位一致（同内核、同参数、同序、只读专家字节）。
MoeStatus moe_experts_sync_read_dispatch(
    rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool, int layer,
    OverMemStorage& storage, rt::BufferId cur, rt::BufferId ffn_gate_inp_shexp,
    rt::BufferId ffn_gate_shexp, rt::BufferId ffn_up_shexp, rt::BufferId ffn_down_shexp,
    const std::uint32_t* expert_ids, const float* weights, rt::BufferId ffn_out,
    std::uint32_t n_embd, std::uint32_t ff, std::uint32_t tokens, std::uint32_t n_expert,
    std::uint32_t n_used, std::string_view task = "g08.moe",
    MoeExpertPathStats* stats = nullptr);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_MOE_HPP
