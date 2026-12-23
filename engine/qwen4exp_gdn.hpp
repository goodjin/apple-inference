// engine/qwen4exp_gdn.hpp —— GDN 编排（qwen4exp）：G03.01 输入变换 + 短卷积，
// G04 递推（q/k 准备 + 状态更新 + 输出门控归一）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.2（SSM 层专属张量表）、
// §5.2「GDN 输入变换」「GDN 短卷积」「GDN 递推状态更新」「GDN 门控归一」
// 四行、§5.3 G03.01 / G04.02 行、§7.2 G03 / G04 行、§10.1-①②；冻结参照
// gguf/scalar/qwen4exp_gdn.py（G00-pre，只读）：gdn_input_project /
// gdn_conv_step / gdn_prepare_qkv / gdn_recurrent_step / gdn_norm_gated。
//
// 本卡（G03.01）做三件事：
//   1) gdn_input_project：x[T, n_embd] 过 attn_qkv_gate 权重 [n_embd, 12288]
//      做 gemm 得 qkvz[T, 12288]，按列切分：前 8192 列 = qkv、后 4096 列 = z
//      （切分点由 G00-pre dump 核对：linear_attn_qkv_mixed-0={8192}、
//      z-0={4096}，见 gguf/scalar/qwen4exp_gdn.py 模块 docstring）；同时
//      x @ ssm_beta_alpha^T → ba[T, 64]，前 32 列 = beta logits、
//      后 32 列 = alpha logits（两者各是一个连续 VIEW，G00-pre 30 层 dump
//      钉死），beta = sigmoid(beta logits)、
//      gate = softplus(alpha logits + ssm_dt.bias) * ssm_a。
//      **gate 符号约定（findings N1，G04 消费方必读）**：主模型
//      blk.N.ssm_a 存的是 -A_log.exp()（恒负；dump 实测 blk.0.ssm_a 首值
//      -58.119、gate-0 首值 -2.3514，gen-clean.out:523），故 gate 恒负 ⇒
//      exp(gate) < 1 是衰减因子，不是正门控。G04 递推里 exp(gate) 乘状态
//      （口径同 gguf/scalar/qwen4exp_gdn.py:382 的 docstring「gate 是
//      exp(gate) 乘状态」），不要按「正门控量」理解或取反。
//   2) gdn_conv_step：depthwise 因果短卷积（核宽 K，主模型 4；通道 8192；
//      历史 K-1=3 步）+ 历史滚动，转调 rt::gdn_conv_step
//      （runtime/qwen4exp_kernels_gdn.{hpp,cpp}，MSL 内核）。**无 dilation**
//      （dilation=1，逐行滑窗；qwen4exp.cpp:232 的 ssm_conv1d 无膨胀）。
//      同模型 PLE conv 是核 4、膨胀 3、历史 9 步（qwen4exp.cpp:1259-1267），
//      两者是两个不同的卷积，勿混（findings N2）。
//   3) 两个纯 CPU 小函数 gdn_split_qkvz / gdn_beta_gate 暴露为可单测的实现
//      细节：gemm 返回后（Shared 缓冲 CPU 可见、gemm 已 wait 真实完成）由
//      gdn_input_project 在主机侧执行。qkvz 切分是整行拷贝；beta/gate 只有
//      n_v_heads=32 × T 个数，按设计 §5.1 / §10.2-⑬ 对 256 路小算子的同一口径，
//      不新开内核（不写进 runtime 写锁）。
//
// G04 在本文件追加（G03 遗留清单里的三项，写锁同属本文件）：
//   4) gdn_prepare_qkv：q/k L2 归一 + 周期重复到 v 头（h % n_k_heads）+
//      v 切头（纯 CPU，double 算后落 f32，与参照同式；见其注释）。
//   5) gdn_recurrent_step：单 token 递推状态更新（转调 rt::gdn_recurrent
//      MSL 内核，公式照 §5.2 内联的 delta-net-base.cpp:289-372 AR 路径）。
//   6) gdn_norm_gated：rms_norm(output, ssm_norm) × sigmoid(z)（纯 CPU，
//      per v 头 n=head_dim=128；sigmoid 门，不是 silu，见 §5.2）。
//
// 不做（留给别的卡）：层内编排（G09）、prefill T>1 的 chunk 并行 fused
// 路径（§5.2 末列：G 阶段参照与实现统一按 AR 逐步，chunk 以后另说）。
//
// 数据布局（与 gguf/scalar/qwen4exp_gdn.py 一致，行主序 f32）：
//   x            [T, n_embd]
//   w_qkv_gate   [qkv_dim + z_dim, n_embd] 权重（F32 / BF16 / Q8_0，ggml 行序）
//   w_beta_alpha [2*n_v_heads, n_embd] 权重（F32 / BF16 / Q8_0）
//   qkv_dim = 2*n_k_heads*head_dim + n_v_heads*head_dim（主模型 8192）
//   z_dim   = n_v_heads*head_dim（主模型 4096）
//   ssm_dt / ssm_a 是主机侧 const float*（各 n_v_heads 个；权重加载后保留的
//                  CPU 可见指针——BufferPool 没有按 BufferId 取主机指针的接口）
//   输出（由本函数从 pool 分配，调用方负责 release）：
//     qkv [T, qkv_dim]、z [T, z_dim]、beta [T, n_v_heads]、gate [T, n_v_heads]
//
// 容差：gemm 走档 B（E06 §4.3：atol = 4u·(nnz+1)·S_A、rtol = 2u）；
// beta/gate 是 f64 算完落 f32，走档 A（rtol = 2e-6、atol = 1e-12）。
// 测试里 gate 的传递容差取 1.5 × ba_atol：1.5 恰为该用例 |ssm_a|max 的上界
// （|a|·sigmoid·ba_err ≤ |a|max·ba_atol），改用例的 ssm_a 量程时同步调系数
// （评审 N3）。
#ifndef ENGINE_QWEN4EXP_GDN_HPP
#define ENGINE_QWEN4EXP_GDN_HPP

#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace engine {

// 权重格式（与 E05/E06 的 gemm 入口一一对应；本卡只用到 F32 / BF16 / Q8_0）。
enum class GdnWeightType : std::uint8_t { F32 = 0, BF16 = 1, Q8_0 = 2 };
const char* to_string(GdnWeightType type);

enum class GdnCode : std::uint8_t { Ok = 0, InvalidArgument = 1, RtError = 2 };
const char* to_string(GdnCode code);

// 错误带对象定位（contracts.md）：stage 沿用底层分档（"engine" / "queue" /
// "buffer"）；RtError 时 object 是底层 Status.object 的十进制串。
struct GdnStatus {
    GdnCode code = GdnCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task = "g03.conv";
    std::string message;

    bool ok() const { return code == GdnCode::Ok; }
};

// GDN 维度（默认主模型值：n_embd 2048、k 头 16、v 头 32、head_dim 128、
// tokens 1；conv_kernel 只在 gdn_conv_step 里用作默认提示）。
struct GdnDims {
    std::uint32_t n_embd = 2048;
    std::uint32_t n_k_heads = 16;
    std::uint32_t n_v_heads = 32;
    std::uint32_t head_dim = 128;
    std::uint32_t tokens = 1;

    std::uint64_t qkv_dim() const;  // 2*n_k_heads*head_dim + n_v_heads*head_dim
    std::uint64_t z_dim() const;    // n_v_heads*head_dim
};

// gdn_input_project 的输出（BufferId + 主机侧指针；主机指针在调用方 release
// 之前一直有效）。
struct GdnInputProjectOutputs {
    rt::BufferId qkv = 0;
    float* qkv_host = nullptr;
    rt::BufferId z = 0;
    float* z_host = nullptr;
    rt::BufferId beta = 0;
    float* beta_host = nullptr;
    rt::BufferId gate = 0;
    float* gate_host = nullptr;
};

// GDN 输入变换 + beta/alpha/gate 生成（§5.2「GDN 输入变换」）。
//   - 输入：x、w_qkv_gate、w_beta_alpha 是调用方持有的 BufferId；ssm_dt /
//     ssm_a 是主机指针（各 n_v_heads 个）；
//   - 校验（InvalidArgument，不分配、不碰 GPU）：dims 各分量 >= 1、
//     n_embd <= 8192（gemm 上限）、rows <= 1048576、tokens <= 2097152、
//     ssm_dt/ssm_a 非空、权重格式合法；
//   - 顺序：gemm(attn_qkv_gate, rows=12288) → gemm(ssm_beta_alpha, rows=64)
//     → 主机侧切分 qkv/z + 生成 beta/gate → 释放两个临时缓冲；
//   - 依赖（findings N5，运行期无法校验）：rt::gemm_* 同步返回（内部 wait
//     真实完成）且输出缓冲是 Shared、主机指针可直读；若底层 gemm 改成异步
//     返回或缓冲非 Shared，主机侧切分与 beta/gate 会读到未写完的数据且不
//     报错，二者任一变化必须重审本路径；
//   - 失败：释放本次已分配的全部缓冲，out 清零，返回 RtError（透传底层
//     stage / object）。
//   - 副作用：out 的四个 BufferId 由本函数分配（调用方 release）。
GdnStatus gdn_input_project(rt::PipelineCache& cache, rt::QueueSet& queues,
                            rt::BufferPool& pool,
                            rt::BufferId x,
                            rt::BufferId w_qkv_gate, GdnWeightType qkv_weight_type,
                            rt::BufferId w_beta_alpha, GdnWeightType beta_alpha_weight_type,
                            const float* ssm_dt, const float* ssm_a,
                            const GdnDims& dims, GdnInputProjectOutputs& out,
                            std::string_view task = {});

// GDN 短卷积 + 历史滚动调度（转调 rt::gdn_conv_step；写锁分层见文件头）。
//   - 校验（InvalidArgument，不碰 GPU）：channels >= 1、2 <= kernel_size <= 8、
//     tokens >= 1；
//   - 缓冲语义与布局见 runtime/qwen4exp_kernels_gdn.hpp（conv_state 输入
//     [K-1, channels]，new_conv_state 输出滚动后的历史 [K-1, channels]；
//     调用方换用两块缓冲即完成状态滚动）。
//   - 前置契约（评审 N1）：调用方/G09 按 channels × kernel_size 个 f32
//     （字节数 == channels*kernel_size*4）分配 kernel 缓冲，本入口不校验其
//     实际大小（不足时 MSL 越界读）；其余四个缓冲大小同 hpp 布局。
//   - tokens 上界（评审 N2）：Metal grid y = tokens + kernel_size - 1 <= 65535
//     ⇒ 主模型 K=4 时 tokens <= 65532；当前 max_ctx=4096 不触发，G09 若放宽
//     max_ctx 需按 <=4096/块 分块 prefill。
//   - 历史滚动由调用方换用两块缓冲完成（findings N6）；G09 落 SsmState 时把
//     交换封装进结构体或加断言，防止漏换用造成静默偏移。
//   - 底层拒收（如缓冲重复）映射为 RtError，stage/object 透传。
GdnStatus gdn_conv_step(rt::PipelineCache& cache, rt::QueueSet& queues,
                        rt::BufferId qkv, rt::BufferId conv_state,
                        rt::BufferId kernel, rt::BufferId conv_out,
                        rt::BufferId new_conv_state,
                        std::uint32_t channels, std::uint32_t kernel_size,
                        std::uint32_t tokens, std::string_view task = {});

// 纯 CPU 小函数（gdn_input_project 的实现细节，也是公开可单测的入口）：
//   gdn_split_qkvz：qkvz[t] 的前 qkv_dim 个拷给 qkv[t]、后 z_dim 个拷给 z[t]。
//   gdn_beta_gate：ba[t] 前 n_v_heads 个 → beta=sigmoid；后 n_v_heads 个 + dt
//     → softplus → × ssm_a → gate（ssm_a 存负值 ⇒ gate 恒负，见文件头
//     「gate 符号约定」）。全部在 double 下算、结果落 float（与
//     gguf/scalar/qwen4exp_gdn.py 同式；softplus 按源码 x > 20 ? x : log1p(exp(x))）。
void gdn_split_qkvz(const float* qkvz, std::uint32_t tokens, std::uint32_t qkv_dim,
                    std::uint32_t z_dim, float* qkv, float* z);

void gdn_beta_gate(const float* ba, const float* ssm_dt, const float* ssm_a,
                   std::uint32_t tokens, std::uint32_t n_v_heads,
                   float* beta, float* gate);

// ===========================================================================
// G04：GDN 递推
//
// 冻结公式（§5.2「GDN 递推状态更新」内联，delta-net-base.cpp:289-372 单 token
// AR 路径；v1 的 chunk 近似公式作废）与 gguf/scalar/qwen4exp_gdn.py:
// gdn_recurrent_step 逐符号一致：
//
//   scale = 1/√S_k（S_k = head_dim = 128）          # :319
//   q ← q × scale                                    # :321
//   g = exp(gate)                                   # :339
//   state ← state × g                               # :340
//   sk[j] = Σ_i state[i][j]·k[i]                     # :343-344
//   d[j] = (v[j] − sk[j]) × beta                     # :347-348
//   state[i][j] += k[i]·d[j]                         # :351-355
//   out[j] = Σ_i state[i][j]·(q[i]·scale)            # :358-359
//
// 状态布局 state[n_v_heads, S_k, S_v]（每 v 头一份 S_k×S_v 矩阵，行主序
// f32；对应设计 §4.1 SSM state 30 层 × 32 v 头 × 128×128 f32 = 62.9 MB /
// 序列，1 份槽位口径见 §4.1/§4.3）。头间无共享数据（无串扰）。
// 多 token AR（findings N9）：G04 只实现单 token 入口；T>1 由 G09 逐 token
// 循环，每步把 new_state 换作下一步 state，缓冲交换由 G09 编排并断言。
// 误差曲线口径（findings N3）：测试里的 512 步曲线都是同一序列连续推进
// （state 经 swapState 跨步保留），不是每步重置。
// ===========================================================================

// GDN 递推准备：单 token 内把卷积输出切 q/k/v、q/k 做 L2 归一并按周期重复到
// v 头（§5.2「GDN 输入变换」之后、递推之前；qkv 顺序 q|k|v）。
//   - conv_out  [tokens, conv_dim] f32，conv_dim = 2*n_k_heads*head_dim +
//               n_v_heads*head_dim（= dims.qkv_dim()，主模型 8192）；
//   - q, k, v   输出：各 [tokens, n_v_heads, head_dim] f32；
//               q/k 的第 h 个 v 头取第 h % n_k_heads 个 k 头（ggml_repeat_4d
//               周期重复，qwen4exp.cpp:960-968）；v 不归一、不重复；
//   - 归一：x / sqrt(Σx² + eps)（build_gdn_l2_norm，eps = 1e-6 默认，取模型
//     层 RMS eps）；q 的 1/√S_k 缩放**不在此处**，在递推内核内做；
//     该闭式与源码两步式 scale(rms_norm(x, eps/n), 1/√n)（models.h:14-19）
//     数学恒等且更稳（findings N8）：源码两步式里 eps/n = 1e-6/128 ≈ 7.8e-9
//     加到 mean≈1.0 上会被 f32 舍入吃掉（ops.cpp:3963-3964），闭式把 eps
//     加在 sum≈128 上，阈值不同但路径不触发 eps（q/k 恒 L2 归一）；
//   - 校验（InvalidArgument，不碰 GPU）：dims 各分量 >= 1、n_v_heads %
//     n_k_heads == 0、eps > 0 且有限、指针非空；
//   - 计算口径：sum(Σx²) 与除法均在 double 下按公式顺序算，结果落 float
//     （与冻结参照 f64 同式）；纯 CPU、无副作用（不改入参）。
GdnStatus gdn_prepare_qkv(const float* conv_out, const GdnDims& dims, double eps,
                          float* q, float* k, float* v,
                          std::string_view task = {});

// GDN 单 token 递推状态更新（§5.2「GDN 递推状态更新」，转调
// rt::gdn_recurrent MSL 内核）。调用方持有全部 9 个缓冲（BufferPool）：
//   q, k     [n_v_heads, head_dim]      f32（L2 归一 + 已周期重复到 v 头）
//   v        [n_v_heads, head_dim]      f32
//   gate     [n_v_heads]                f32（递推衰减对数率；主模型恒负）
//   beta     [n_v_heads]                f32（已 sigmoid 的 delta 门）
//   state    [n_v_heads, head_dim, head_dim]      f32（输入，不改）
//   out      [n_v_heads, head_dim]      f32
//   new_state[n_v_heads, head_dim, head_dim]      f32（与 state 分开）
//   - dims：用 n_v_heads / head_dim（= S_k = S_v，源码 GGML_ASSERT(S_k ==
//     S_v)）；**dims.tokens 必须为 1**（AR 逐 token；T>1 由调用方逐步循环，
//     每步把 new_state 换作下一步的 state）；n_k_heads 不使用；
//   - 校验（InvalidArgument，不碰 GPU）：n_v_heads >= 1、1 <= head_dim <=
//     1024（s_v 线程组上限）、tokens == 1；底层再校验缓冲两两不同（RtError
//     透传 stage/object）；
//   - 缓冲字节契约：调用方按上面形状分配；本入口不校验实际大小（不足会
//     越界读写），**字节数契约由 G09 集成断言**（评审④）；
//   - gate 溢出语义：gate 过大时 exp 溢出为 +inf（不报错，随后 0×inf=NaN，
//     与源码 f32 一致）；NaN 输入按 IEEE-754 传播，不拒绝。主模型 gate
//     恒负不触发（见文件头「gate 符号约定」）。
GdnStatus gdn_recurrent_step(rt::PipelineCache& cache, rt::QueueSet& queues,
                             rt::BufferId q, rt::BufferId k, rt::BufferId v,
                             rt::BufferId gate, rt::BufferId beta,
                             rt::BufferId state, rt::BufferId out,
                             rt::BufferId new_state,
                             const GdnDims& dims, std::string_view task = {});

// GDN 输出门控归一（§5.2「GDN 门控归一」；build_norm_gated，
// qwen4exp.cpp:476-486）：y = rms_norm(output, eps, weight=ssm_norm) ×
// sigmoid(z)，逐 v 头（每头 n = head_dim = 128）。sigmoid 门，**不是 silu**
// （与 Qwen3.5 GDN 的唯一数值差异）。
//   - output [tokens, n_v_heads, head_dim] f32（gdn_recurrent_step 的 out，
//     多 token 时按 token 顺序排；单 token 时即 [n_v_heads, head_dim]）；
//   - ssm_norm [head_dim] f32（已折叠 1+w 的 gamma，GGUF ssm_norm.weight）；
//   - z [tokens, n_v_heads*head_dim] f32（gdn_input_project 的 z 输出，
//     行 t 内按 h*head_dim+d 排）；
//   - out [tokens, n_v_heads, head_dim] f32（可与 output 不同缓冲；若同缓冲
//     则原地覆盖，每个元素先读后写，安全）；
//   - 校验（InvalidArgument）：dims 各分量 >= 1、eps > 0 且有限、指针非空；
//   - 计算口径：sum/mean/scale/乘权重/乘 sigmoid 均在 double 下按
//     rmsnorm.rms_norm + gdn_norm_gated 的公式顺序算，结果落 float；
//     纯 CPU、无副作用（读 output/ssm_norm/z，写 out）。
GdnStatus gdn_norm_gated(const float* output, const float* ssm_norm, const float* z,
                         const GdnDims& dims, double eps, float* out,
                         std::string_view task = {});

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_GDN_HPP
