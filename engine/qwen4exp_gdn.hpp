// engine/qwen4exp_gdn.hpp —— G03.01：GDN 输入变换 + 短卷积历史（qwen4exp）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §2.2（SSM 层专属张量表）、
// §5.2「GDN 输入变换」与「GDN 短卷积」两行、§5.3 G03.01 行、§7.2 G03 行、
// §10.1-①②；冻结参照 gguf/scalar/qwen4exp_gdn.py（G00-pre）：
// gdn_input_project / gdn_conv_step。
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
//   2) gdn_conv_step：depthwise 因果短卷积（核宽 K，主模型 4；通道 8192；
//      历史 K-1=3 步）+ 历史滚动，转调 rt::gdn_conv_step
//      （runtime/qwen4exp_kernels_gdn.{hpp,cpp}，MSL 内核）。
//   3) 两个纯 CPU 小函数 gdn_split_qkvz / gdn_beta_gate 暴露为可单测的实现
//      细节：gemm 返回后（Shared 缓冲 CPU 可见、gemm 已 wait 真实完成）由
//      gdn_input_project 在主机侧执行。qkvz 切分是整行拷贝；beta/gate 只有
//      n_v_heads=32 × T 个数，按设计 §5.1 / §10.2-⑬ 对 256 路小算子的同一口径，
//      不新开内核（不写进 runtime 写锁）。
//
// 不做（留给别的卡）：递推状态更新（G04.02）、gdn_prepare_qkv（L2 归一 +
// 周期重复到 v 头，G04 段）、gdn_norm_gated（G04）、层内编排（G09）。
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
//     → softplus → × ssm_a → gate。全部在 double 下算、结果落 float（与
//     gguf/scalar/qwen4exp_gdn.py 同式；softplus 按源码 x > 20 ? x : log1p(exp(x))）。
void gdn_split_qkvz(const float* qkvz, std::uint32_t tokens, std::uint32_t qkv_dim,
                    std::uint32_t z_dim, float* qkv, float* z);

void gdn_beta_gate(const float* ba, const float* ssm_dt, const float* ssm_a,
                   std::uint32_t tokens, std::uint32_t n_v_heads,
                   float* beta, float* gate);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_GDN_HPP
