// runtime/qwen4exp_kernels_moe.hpp —— G07 MoE 路由的 CPU 数值辅助（纯 C++20）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §5.2（MoE 路由行）、§5.3 G07 行、
// §10.2-⑬（v1 决策：256 路 softmax 在 CPU 算，不写 GPU softmax 内核）。
//
// 决策（G07 报告「softmax 位置」）：本卡**不新增 GPU 内核**。
//   - 路由 logits 的矩阵乘复用 E05 gemv_f32（T=1）/ E06 gemm_f32（T>1）；
//   - softmax（256 路）+ top-8 选取 + 重归一全部在 CPU 完成（256 路小，
//     CPU 微秒级，GPU dispatch 开销更大；§10.2-⑬ v1 决策）。
// 因此本文件只放 CPU 辅助函数（无 MSL / Metal 依赖）；G08 的 mul_mat_id
// GPU 内核在后续卡追加到本文件。
//
// 数值口径（与冻结参照 gguf/scalar/moe_route.py 逐位一致，档 E 精确比较）：
// 内部用 double（f64）复刻 Python float 运算顺序，输出权重转 float32：
//   1. max = 首个元素起顺序取最大（与 Python max 一致）；
//   2. e[i] = exp(logits[i] - max)（f64）；sum_exp = 顺序 Σ e[i]；
//      inv = 1.0 / sum_exp；probs[i] = e[i] * inv（**乘逆和**，与参照一致）；
//   3. 选取：按 (-prob, index) 升序 —— 权重降序、并列索引小者优先（冻结规则
//      §10.1-⑦），取前 top_k 个；输出顺序 = 该排序顺序；
//   4. 重归一：weights_sum = 顺序 Σ 选中 prob；clamp 到 ≥ 2^-14
//      （6.103515625e-5 = F16 最小正规数，moe_route.py:67-69）；inv = 1.0 /
//      weights_sum；weights[i] = prob * inv（乘逆和）；转 float32 存储。
//
// 档 E「逐位相等」的前提声明（评审 N1 / 找茬观察1）：
//   - 逐位相等只承诺「给定 logits 之后的路由数学段」，前提是输入 logits 为精确值
//     （测试用整数权重/输入使点积为精确整数）。真实量化权重路径上 logits 由 GPU
//     f32 分块累加得到，与参照 f32 顺序累加舍入不同 → 不逐位，按档 A（rtol/atol）
//     比对，属 G09 端到端对拍。
//   - 本文件 weights_sum 按选中顺序累加；参照 moe_route.py 用 Python 内置 sum
//     （CPython 3.12+ 对浮点做 Neumaier 补偿求和）。本卡测试向量（等值/下溢/
//     并列/二进有理混合）上两者逐位一致（测试验证），一般输入下末位可能不同。
//   - 上述等价性论证依赖 softmax 概率全正且同量级；若权重分布出现负概率或
//     异量级，等价性论证需重做。
//
// 并列口径：llama.cpp ggml_argsort_top_k 用 std::sort(DESC)，对并列顺序未定义
// （实测选索引大者），与冻结规则「索引小者优先」（§10.1-⑦）不一致；本实现不走
// 该路径（显式 (-prob, index) comparator + partial_sort），若未来改走 llama.cpp
// 式 argsort，需先钉死并列口径。
#ifndef RT_QWEN4EXP_KERNELS_MOE_HPP
#define RT_QWEN4EXP_KERNELS_MOE_HPP

#include "buffer.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace rt {

// 重归一权重和的下界（= 2^-14，F16 min normal；llama.cpp ggml_clamp
// (weights_sum, 6.103515625e-5, INFINITY)，与 moe_route.py:_CLAMP_MIN 一致）。
inline constexpr double kMoeWeightSumClampMin = 6.103515625e-05;

// 单 token 路由（host 指针）。logits 长度 n_expert（float32，与 gemm/gemv
// 输出同口径）；n_expert ≥ 1，1 ≤ top_k ≤ n_expert。输出写
// expert_ids[top_k]（权重降序、并列索引升序）与 weights[top_k]（已重归一）。
void moe_route_cpu_row(const float* logits, std::uint32_t n_expert, std::uint32_t top_k,
                       std::uint32_t* expert_ids, float* weights);

// 批量路由：tokens 行各自独立，行主序输入 logits[t*n_expert + e]，输出
// expert_ids[t*top_k + j]、weights[t*top_k + j]。tokens ≥ 1。
void moe_route_cpu(const float* logits, std::uint32_t tokens, std::uint32_t n_expert,
                   std::uint32_t top_k, std::uint32_t* expert_ids, float* weights);

// ===========================================================================
// G08：MoE 专家前向的 GPU 内核与调度（mul_mat_id / swiglu / 共享门 / 合并）
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.2（ffn_{gate,up,down}_exps
// [n_embd, ff, n_expert] Q4_K、shared 专家 Q8_0）、§5.2「MoE 专家合并」行、
// §5.3/§7.2 G08 行、§10.2-⑭（mul_mat_id 调度）、§10.2-⑲（加权顺序 = 路由
// 顺序 slot 0→n_used−1，不排序不去重）。
//
// mul_mat_id 的调度（§10.2-⑭）：按 id 循环调 E05 gemv_q4_k（三维权重
// [in, out, n_expert] 按 id 切片；**不另写 Q4_K 解码**，解码与累加完全复用
// E05 的 gemv_q4_k，因此每个 (token, slot) 的结果与对切片单跑 gemv_q4_k 逐位
// 相同）。E05/E06 的入口只接受从缓冲起点开始的二维权重、没有字节偏移参数，
// 所以「按 id 切片」用内存拷贝完成：每 (t, k) 用 blit 把 w 的该专家切片拷进
// 临时缓冲 → gemv_q4_k → blit 结果回 y 的 (t, k) 槽。T=1 与 T>1 都走同一
// 路径（每 (t, k) 一次 gemv；**不用 gemm**：不同 token 选中的专家 id 不同，
// gemm 要求 T 个位置共用同一份 W，无法跨 token 合并；性能不在 G 阶段验收）。
//
// 数值口径：
//   - mul_mat_id：完全复用 E05 gemv_q4_k（Q4_K 解码 + f32 顺序累加），容差
//     档 B（E06 §4.3）；
//   - swiglu：silu(gate) * up，silu(x) = x/(1+exp(-x))（f32，f64 参照
//     gguf/scalar/activation.py:swiglu，档 A）；
//   - shexp_gate：dot = Σ_i gate_inp[i] * cur[t*n_embd + i]（f32 顺序累加，
//     档 B，nnz=n_embd）→ sigmoid(dot) = 1/(1+exp(-dot))（**无 clamp**）；
//   - merge：out[t][j] = Σ_{k=0}^{n_used−1} down[t,k,j] * weights[t,k]
//     + shared_val[t,j] * sig[t]：先按 slot 0→n_used−1 顺序累加（路由顺序，
//     **不排序、不去重**，§10.2-⑲），最后加共享专家项（对应 llama-graph.cpp
//     2331-2345 的 cur_experts[i] 视图（i=0..n_expert_used−1）与 :2339/2342 的
//     moe_out = cur_experts[0]; moe_out = ADD(moe_out, cur_experts[i])，以及
//     qwen4exp.cpp:1029-1030 的 ffn_out = ADD(moe_out, ffn_shexp_gated)；
//     行号经本机 llama.cpp 源码快照核对）。
//
// 缓冲布局（全部 f32 行主序，调用方借还；mul_mat_id 自己借还临时缓冲）：
//   cur       [tokens, n_embd]
//   exps 权重 **维度口径（G09 加载前必读，评审 N1）**：真 GGUF ffn_{gate,up}_exps
//             的 ne = [in_dim, out_dim, n_expert]（**ne0 = in_dim 最快**；
//             gate/up 为 [2048, 512, 256]、down 为 [512, 2048, 256]），专家维
//             在最外层；每个专家的切片是一张 [out_dim, in_dim] 行主序矩阵
//             （out=行、in=列），位于缓冲的 [id × sliceBytes, (id+1) × sliceBytes)
//             连续块，sliceBytes = out_dim × ceil(in_dim/256) × 144。
//             gate/up: 512×1152 = 589824；down: 2048×288 = 589824。
//             **实测 nb = [144, 1152, 589824]**（gate/up；nb[2] 即专家切片
//             字节数，与 out_dim×rowStride 一致；down 的 nb[2] 同为 589824）。
//             该内存布局与 E05 gemv_q4_k / E06 gemm_q4_k 的 [rows=out_dim,
//             cols=in_dim] 行主序矩阵**逐字节同构**（in 都是最快维，行步长
//             = ceil(in/256)×144），**无需转置、无需重排**：G09 加载后直接把整块
//             ffn_*_exps 传入，本内核按 id×sliceBytes 取切片即可。**不要**把 ne
//             顺序再调换、按 k 头交错切分，或把 [in, out] 当作 [out, in] 转置
//             （那会静默算错）。
//   y         [tokens, n_used, out_dim]
//   gate/up   [total] → swiglu 输出 [total]
//   sig       [tokens]（shexp_gate 输出）
//   down      [tokens, n_used, n_embd]、weights [tokens, n_used]、
//   shared_val [tokens, n_embd] → ffn_out [tokens, n_embd]
// ===========================================================================

inline constexpr std::uint64_t kMoeWaitTimeoutMs = 60000;

// 通用字节拷贝：dst[dstOffset + i] = src[srcOffset + i]（0 ≤ i < nbytes）。
// 偏移是 64 位字节偏移（不要求对齐：逐字节拷贝，MSL 侧按 uchar 读）。
// 校验：src == dst 或缓冲 id 为 0 → InvalidArgument；srcOffset / dstOffset /
// nbytes 相加溢出 uint64 → InvalidArgument；nbytes == 0 → Ok（不提交）。
Status moe_copy_bytes(PipelineCache& cache, QueueSet& queues, BufferId src, BufferId dst,
                      std::uint64_t srcOffset, std::uint64_t dstOffset, std::uint64_t nbytes,
                      std::string_view task = "g08.moe");

// MUL_MAT_ID（Q4_K 三维专家权重，按 id 循环调 E05 gemv_q4_k）：
//   y[t][k][o] = Σ_i W[ids[t*n_used + k]][o][i] · x_row[(t, k)][i]
// ids 按给定顺序使用（不排序、不去重；重复 id 产生重复输出槽）。
//
// H02 pack 开关（env `QWEN4EXP_H02_PACK`，默认关 = G10 路径零变化）：
//   - 0（关）：每 (t, k) 用 moe_copy_bytes 把专家切片拷进临时 wSlice 再走
//              gemv_q4_k（G10 原路径：copy_w → copy_x → gemv → copy_y）。
//   - 1（开）：不借 wSlice、不拷切片，直接调 E05 纯追加的
//              gemv_q4_k_offset(w, xRow, yRow, in_dim, out_dim, id×sliceBytes)
//              从专家缓冲的 id×sliceBytes 处读（copy_x / copy_y 保留：gemv
//              入口没有 x/y 字节偏移参数，x/y 行仍经临时缓冲搬运）。
//
// H05 submit 开关（env `QWEN4EXP_H05_BATCH`，默认关 = 现路径零变化）：
//   - 0（关）：上面两条路径逐句不变。
//   - 1（开）：每 (t, k) slot 用独立临时缓冲（xRow_s / yRow_s，B2），该 slot 的
//              copy_x → gemv_q4_k_offset（**统一走 H02 偏移直取切片布局**，
//              QWEN4EXP_H02_PACK 在 H05 开时不再改变行为）→ copy_y 编进同一个
//              命令缓冲，整批一次 QueueSet::submitBatch、一次 wait（每批最多
//              kMaxBatchSlots=512 个 slot；T=64 一个批次、T=256 四个批次）。
//              输出与关态逐位相同（同内核/同参数/同调度，批内按同一顺序串行）。
// **切片布局契约（H02 定，H06 依赖，勿改）**：w 缓冲按 GGUF 原样上传、不重排，
//   每专家切片 = [out_dim, in_dim] 行主序 Q4_K 矩阵（in 最快维，行步长
//   ceil(in_dim/256)×144），专家 id 的切片位于 [id×sliceBytes, (id+1)×sliceBytes)，
//   sliceBytes = out_dim×ceil(in_dim/256)×144（主模型 gate/up = 512×1152 = 589824，
//   down = 2048×288 = 589824）。开态结果与关态（copy_w+gemv_q4_k）逐位相同
//   ——同一 Q4_K 解码与累加顺序（乘加序不变，仅权重基址加偏移）。
// x_used == 1：x 是 [tokens, in_dim]，同一 token 的所有 slot 共用该行
//   （gate/up 投影）；x_used == n_used：x 是 [tokens, n_used, in_dim]，每 slot
//   一行（down 投影，输入是 swiglu 输出）。
// 失败：ids 为空 / 含 ≥ n_expert 的 id / 参数越界 / 缓冲 id 为 0 或别名 →
// InvalidArgument（stage="queue"）；临时缓冲分配或 GPU 失败 → 原样返回底层
// Status；失败时临时缓冲已归还。
Status mul_mat_id_q4_k(PipelineCache& cache, QueueSet& queues, BufferPool& pool, BufferId w,
                       BufferId x, BufferId y, const std::uint32_t* ids, std::uint32_t in_dim,
                       std::uint32_t out_dim, std::uint32_t n_expert, std::uint32_t n_used,
                       std::uint32_t n_tokens, std::uint32_t x_used,
                       std::string_view task = "g08.moe");

// SwiGLU 逐元素（无 clamp）：y[i] = silu(gate[i]) * up[i]，i ∈ [0, total)。
// 三个缓冲两两不同。total ∈ [1, 2^32−1]。
Status moe_swiglu(PipelineCache& cache, QueueSet& queues, BufferId gate, BufferId up,
                  BufferId y, std::uint32_t total, std::string_view task = "g08.moe");

// 共享专家门（逐 token 一个标量，无 clamp）：
//   sig[t] = sigmoid(Σ_i gate_inp[i] * cur[t*n_embd + i])，sigmoid = 1/(1+exp(-x))。
// 数值前提（找茬 N5）：内核是 f32 顺序累加；llama.cpp 的 MUL_MAT
// (ffn_gate_inp_shexp, hc_mixed) 在 GPU 上的归约顺序未必逐位相同 → 真实 f32
// 权重路径只承诺档 B 容差（atol = 4u·(n_embd+1)·Σ|a_i·x_i| + 2u·|dot|），
// 不承诺逐位相等（G07 头文件有同样口径的前提声明）。本卡测试用整数权重时
// dot 精确，不体现该差异；真实模型属 G09 端到端对拍。
// 三个缓冲两两不同。
Status moe_shexp_gate(PipelineCache& cache, QueueSet& queues, BufferId cur, BufferId gate_inp,
                      BufferId sig, std::uint32_t n_embd, std::uint32_t tokens,
                      std::string_view task = "g08.moe");

// 加权合并 + 共享合并（slot 顺序 = 路由顺序，不排序不去重）：
//   out[t][j] = ((Σ_{k=0}^{n_used−1} down[t,k,j] · weights[t,k])
//                + shared_val[t,j] · sig[t])
// 累加按 k 升序（f32 顺序累加，固定顺序）；最后一项 = 源码 ffn_out =
// moe_out + ffn_shexp_gated。五个缓冲两两不同。
Status moe_merge(PipelineCache& cache, QueueSet& queues, BufferId down, BufferId weights,
                 BufferId shared_val, BufferId sig, BufferId out, std::uint32_t n_embd,
                 std::uint32_t n_used, std::uint32_t tokens,
                 std::string_view task = "g08.moe");

// ===========================================================================
// H06 grouped：跨位置聚合同层专家（QWEN4EXP_H06_GROUP=1；默认关 = H05/G10 路径零变化）
//
// 权威设计：docs/engine/design/H-engine.md v2 §2① H06 行 / B3 闭合契约 / §4.1 开关
// 表 / §5.1 分尺寸决策表（N2）/ §6.1 写锁。
//
// 聚组计划（由 engine 调用侧按 expert_id 聚合 ids 得到，见 engine/qwen4exp_moe.cpp）：
//   groups  按 expert_id 升序（每组：expert_id、在 slots 中的起始偏移 offset、数量 count）
//   slots   平铺 slot 索引 = t*n_used + k；组内按 slot 升序；每个 slot 恰好出现一次
// **次序语义（找茬 N4）**：聚集第 j 行与散射写回 plan.slots[segBegin+j] 按同一 index
// 配对，散射正确性**不依赖**组内 slot 的数值次序；升序只为确定性/可复现。任意合法
// 排列（每个 slot 恰好一次）都正确（h06_grouped_plan_invalid 验证重复 slot 拒收）。
//
// mul_mat_id_q4_k_grouped：按计划逐专家执行一次多位置 Q4_K gemm（T 维 = 该组
// 位置数），再**散射回原逐 token 布局**（B3 散射契约，红线）：
//   1. 聚集：对组内每个 slot s = t*n_used + k，把 x 的第 xRowIdx = t*x_used +
//      (x_used == 1 ? 0 : k) 行拷进本批聚集缓冲的第 rowBase+j 行；
//   2. 每专家一次多位置 gemm：gemm_q4_k_offset_command（权重偏移
//      expert_id×sliceBytes，x/y 元素偏移 rowBase×in_dim / rowBase×out_dim，
//      tokens = 本批该组的行数）；内核算术与 gemv_q4_k_offset / gemm_q4_k 逐语句
//      相同 → 每个位置的结果与逐 slot gemv 逐位相同；
//   3. 散射：把该组第 j 行的输出拷回 y[(t*n_used + k)*out_dim + j]，即原逐 slot
//      布局（与 moe_merge 读取的 idx=(t*n_used+slot)*n_embd+j 一致）。**不在聚组
//      布局上做 merge**；moe_merge 一行不动，slot 0→n_used−1 的累加顺序不变
//      （G-engine §10.2-⑲ 冻结口径）。
//   聚集拷贝 + gemm + 散射拷贝全部编进同一个 QueueSet::submitBatch 批次（相邻命令
//   间 buffer 屏障，批内顺序串行），一次 submit + 一次 wait；每批最多
//   kMaxGroupSlots=512 个 slot（与 H05 的 kMaxBatchSlots 同值）；单个大组跨批时
//   按行切段（每段独立 gemm，逐位不受影响）。临时缓冲：每批 2 块（聚集 x 缓冲
//   chunkSlots×in_dim×4 字节 + 输出 y 缓冲 chunkSlots×out_dim×4 字节），批结束
//   统一归还。
// 校验：与 mul_mat_id_q4_k 同款维度/别名检查；另查 plan 形状（groups 非空、offset
//   连续且从 0 开始、count ≥ 1、expert_id < n_expert、slots.size() == n_tokens*n_used、
//   每个 slot < n_tokens*n_used 且恰好出现一次）；全部 InvalidArgument(stage="queue")。
// 输出布局与逐 slot 路径逐位相同（B3 硬门①「聚组后 down 布局 == 逐 slot 布局」）。
struct MoeExpertGroup {
    std::uint32_t expert_id = 0;
    std::uint32_t offset = 0;
    std::uint32_t count = 0;
};

struct MoeGroupPlan {
    std::vector<MoeExpertGroup> groups;
    std::vector<std::uint32_t> slots;
};

Status mul_mat_id_q4_k_grouped(PipelineCache& cache, QueueSet& queues, BufferPool& pool,
                               BufferId w, BufferId x, BufferId y, const MoeGroupPlan& plan,
                               std::uint32_t in_dim, std::uint32_t out_dim,
                               std::uint32_t n_expert, std::uint32_t n_used,
                               std::uint32_t n_tokens, std::uint32_t x_used,
                               std::string_view task = "g08.moe");

// 批3 VE01/VE02：按专家分派的 mul_mat_id（VE 槽位路径）。w_bufs[slot] 是第 slot 个
// 被选专家的权重切片缓冲（整段 Q4_K，已在槽位段内），w_offs[slot] 是该切片在
// w_bufs[slot] 内的字节偏移（通常 0；复用整张量缓冲时 = expert×sliceBytes）。
// x/y/ids/in_dim/out_dim/n_expert/n_used/n_tokens/x_used 与 mul_mat_id_q4_k 同口径；
// 每 slot 的权重切片拷进临时缓冲后走 gemv_q4_k_offset（偏移 0），输出写 y 的
// slot×yRowBytes。结果与「逐 slot 拷 w→wSlice + gemv_q4_k」逐位相同（同一内核、同一
// 参数、同一调度）。校验同 mul_mat_id_q4_k（in/out/ids/x_used 范围 + x/y 互异），另
// 要求 w_bufs/w_offs 大小 == n_tokens*n_used、w_bufs[slot] 非零、w_offs[slot] % 144
// == 0、**w_offs[slot]+sliceBytes ≤ 缓冲字节**（批4，BufferPool::bufferBytes 口径）；
// 全部 InvalidArgument(stage=queue)，失败在碰 GPU 之前。
Status mul_mat_id_q4_k_per_expert(PipelineCache& cache, QueueSet& queues, BufferPool& pool,
                                  const std::vector<BufferId>& w_bufs,
                                  const std::vector<std::uint64_t>& w_offs,
                                  const std::uint32_t* ids, BufferId x, BufferId y,
                                  std::uint32_t in_dim, std::uint32_t out_dim,
                                  std::uint32_t n_expert, std::uint32_t n_used,
                                  std::uint32_t n_tokens, std::uint32_t x_used,
                                  std::string_view task = "g08.moe");

}  // namespace rt

#endif  // RT_QWEN4EXP_KERNELS_MOE_HPP
