// engine/qwen4exp_hc.hpp —— G02：HC（hyper-connection）mix / combine 的 engine 层
// （纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/G-engine.md v2
//   §2.1（每层 attn 侧与 ffn 侧各一次 HC mix + combine；输出头最终 HC mix 无 inject）、
//   §2.2（HC 权重：hc_*_norm [8192]、hc_*_down_inject [8192,260]、hc_*_up [256,8192]）、
//   §2.3（融合张量切法与 1/hc 缩放）、§5.2（HC mix / HC combine 新算子与签名草
//   案）、§7.2 G02 行、§10.1-⑤⑥、§10.2-⑪。
// 参照（已冻结）：gguf/scalar/hc.py:hc_mix / hc_combine（D06 合入，llama-debug
//   逐值核对过；2026-12-18 对拍记录与 H1 列序定案见其 docstring）。
//
// 数据布局（与 ggml 的 [n_embd, hc, T] 一致，按行主序摊平）：
//   x / residual / cur : [T, hc, n_embd]  → 元素 (e,c,t) 下标 = (t*hc + c)*n_embd + e
//   mixed              : [T, n_embd]      → mixed[t*n_embd + e]
//   inject             : [T, hc]          → inject[t*hc + c]
//   block_out          : [T, n_embd]      → block_out[t*n_embd + e]
//   xn / gate（trace） : [T, hc*n_embd]   → 行 = t*hc + c，行内 n_embd（= [T, hc, n_embd] 摊平）
//
// 权重（ggml 行主序 = [输出行, 收缩维]，与 E05/E06 的 W 同口径）：
//   w_norm   : F32 [hc*n_embd]（已折叠 1+w 的 gamma；流 c 占 [c*n_embd, (c+1)*n_embd)）
//   w_down   : [hc_lr 行, hc*n_embd 列]，dtype ∈ WeightDtype（主模型 Q8_0/BF16）
//   w_up     : [hc*n_embd 行, hc_lr 列]，dtype ∈ WeightDtype
//   w_inject : 可选（0 = 不产 inject，输出头最终 mix 用）；[hc 行, hc*n_embd 列]
//   H1 定案：真模型的 hc_*_down_inject 融合张量 [hc_dim, hc_lr+hc]（ggml ne0=hc_dim,
//   ne1=hc_lr+hc）按**输出行**切：行 [0, hc_lr) = down，行 [hc_lr, hc_lr+hc) = inject。
//   调用方加载时切成两个缓冲（或按行偏移各上传一份），本模块只收两个独立缓冲。
//
// 计算顺序（qwen4exp.cpp:267-351 非融合路径，逐操作对应）：
//   xn    = grouped_rmsnorm(x, w_norm, n=n_embd, hc)              # :281-283
//   lo    = gemm(w_down, xn)                                      # :285
//   lo    = silu(lo * (1/hc))                                     # :286
//   gate  = gemm(w_up, lo)                                        # :287
//   mixed = (1/hc) * Σ_c xn[c] * sigmoid(gate[c])                 # :298-311
//   inject= gemm(w_inject, xn)   （仅 w_inject != 0）             # :315-318
//   w     = 2 * sigmoid(inject * (1/hc))                          # :332-333
//   cur   = residual + block_out * w                              # :338-341
//
// gemm 收缩维/行数上限（找茬 N2，已核对 E06）：gemm_apply 走 rt::gemm_*，
//   runtime/gemm.hpp:29-31（gemm.cpp:42 kGemmMaxN=8192）限定
//   1 <= n <= 8192、1 <= rows <= 1048576、1 <= tokens <= 2097152。
//   主模型 hc_dim = hc*n_embd = 8192 正好顶格、合法：w_down 走 n=8192/rows=256，
//   w_up 走 n=256/rows=8192，都在界内；本模块只额外校验 hc*n_embd <= 8192。
// 真实权重路径的容差（找茬 Q1）：真模型 w_down/w_up 是 Q8_0/BF16，ggml mul_mat
//   会先把 f32 激活量化为 Q8_0（vec_dot_type），与冻结参照的纯 f32 输入有量化
//   分量——G09 真模型对拍须用档 Q（实测见 tests/test_gguf/test_qwen4exp_real_dump.py：
//   mixed 元素 0.0130 / sum 0.892），不能把本卡 f32 对拍的档 A 直接套到真权重路径。
// trace 出口（找茬 N4）：只给 norm(xn)/gate；inject 是终值 gemm 输出，无中间量
//   出口——需要定位 inject 偏差（w_inject 权重 vs xn 输入）时，复用 trace.norm
//   作 xn 代理（inject = w_inject · xn）。
//
// 错误返回（Qwen4expStatus，contracts「错误带对象定位」）：
//   code = OK / INVALID_ARGUMENT / RUNTIME_ERROR；stage ∈ engine|spec|io|gpu；
//   object 指出错对象（字段名 / "weights" / "trace" / 缓冲名）；来自底层 rt 的
//   错误原样保留在 runtime 字段。
#ifndef ENGINE_QWEN4EXP_HC_HPP
#define ENGINE_QWEN4EXP_HC_HPP

#include "buffer.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace engine {

enum class Qwen4expCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    RuntimeError,
};

// "OK" / "INVALID_ARGUMENT" / "RUNTIME_ERROR"。
const char* to_string(Qwen4expCode code);

struct Qwen4expStatus {
    Qwen4expCode code = Qwen4expCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task;
    std::string message;
    rt::Status runtime;  // 来自 rt 的错误原样保留（否则为默认 Ok）

    bool ok() const { return code == Qwen4expCode::Ok; }
};

// 权重 dtype（与 E05/E06 的六入口一一对应）。
enum class WeightDtype : std::uint8_t {
    F32 = 0,
    BF16 = 1,
    Q8_0 = 2,
    IQ4_NL = 3,
    Q4_K = 4,
    Q4_1 = 5,
};

// 走 E06 的 gemm 入口：y[t*(rows)+r] = Σ_i W[r][i]·x[t*n+i]，W 按 dtype 解码。
// n = 收缩维、rows = 输出行数、tokens = 位置数；W/x/y 三个缓冲由调用方持有。
// 校验（n/rows/tokens 的范围与缓冲互异）由底层 rt::gemm_* 落（InvalidArgument,
// stage="queue"，映射为 Qwen4expCode::InvalidArgument，object="gemm"）。
Qwen4expStatus gemm_apply(WeightDtype dtype, rt::PipelineCache& cache, rt::QueueSet& queues,
                          rt::BufferId w, rt::BufferId x, rt::BufferId y, std::uint32_t n,
                          std::uint32_t rows, std::uint32_t tokens, std::string_view task = {});

// ---------------------------------------------------------------------------
// H03（fusion）开关：每候选一个 env 开关，默认关（= G10 路径，零行为变化）。
//   QWEN4EXP_H03_FUSE_HC        hc down+inject 单 gemm（rows=hc_lr+hc）+ 分段拆分 silu
//   QWEN4EXP_H03_FUSE_RESNORM   hc_combine + 下一趟 grouped_rmsnorm 合并成一个 kernel
//   QWEN4EXP_H03_FUSE_GATE      down 投影 + silu 合并成一个 kernel（F32/Q8_0）
//   QWEN4EXP_H03_FUSE_ROPE_CACHE  attn qsa pooled rope 按块位置缓存（会话内）
//   QWEN4EXP_H03_FUSE_OUTARGMAX 输出头 output gemv + argmax 融合（F32/Q8_0）
// 开关值 "1" 开、其它/未设关；进程内首次读取后缓存。h03_set_switch 是测试钩子：
// -1 恢复按 env 读取（下一次 h03_enabled 重新解析），0/1 直接覆盖。
// ---------------------------------------------------------------------------
enum class H03Switch : int {
    FuseHc = 0,
    FuseResnorm = 1,
    FuseGate = 2,
    RopeCache = 3,
    OutArgmax = 4,
};

bool h03_enabled(H03Switch sw);
void h03_set_switch(H03Switch sw, int value);

// H03 测试观察钩子（纵深对拍用；默认空、零开销）：
//   MixAttnXn / MixFfnXn  — hc_mix 实际使用的 xn（[T, hc*n_embd] f32；未融合时是
//                           rmsnorm 输出，融合时是上游 hc_combine_norm 写出的 prenorm）；
//   CombineAttnXn / CombineFfnXn — hc_combine_norm 写出的 xn。
// 合成栈用例逐层对拍「融合的 combine_norm 输出 == 逐层算的 prenorm 输入」。
// h03_observer_arm 给下一次 hc_mix 的 xn 报告设 (layer, kind)；hc_mix 的 prenorm
// 路径（或层侧显式报告点）由调用方用 h03_observer_report 报告。
enum class H03ObsKind : int {
    MixAttnXn = 0,
    MixFfnXn = 1,
    CombineAttnXn = 2,
    CombineFfnXn = 3,
};
using H03Observer = void (*)(void* ctx, int layer, H03ObsKind kind, const float* data,
                             std::uint32_t count);
void h03_set_observer(H03Observer observer, void* ctx);
void h03_observer_arm(int layer, H03ObsKind kind);
void h03_observer_report(int layer, H03ObsKind kind, const float* data, std::uint32_t count);

// HC mix 参数（§5.2 签名草案的几何部分）。
struct HcMixParams {
    std::uint32_t n_embd = 0;  // 嵌入维（主模型 2048）
    std::uint32_t hc = 0;      // 流数（主模型 4；源码要求 > 1）
    std::uint32_t hc_lr = 0;   // 低秩维（主模型 256）
    std::uint32_t tokens = 0;  // T >= 1
    float eps = 0.0f;          // RMSNorm eps（有限正数）
    // H03 ②：调用方已算好的 grouped RMSNorm 输出 xn [T, hc*n_embd]（非 0 时跳过
    // 本函数内的 rmsnorm，直接用于 down/inject/gate_mean）。H03 FUSE_RESNORM 用。
    rt::BufferId prenorm_xn = 0;
};

// HC mix 权重（缓冲由调用方持有；dtype 缺省 F32 便于小尺寸对拍）。
struct HcMixWeights {
    rt::BufferId w_norm = 0;    // F32 [hc*n_embd]
    rt::BufferId w_down = 0;    // [hc_lr 行, hc*n_embd 列]
    rt::BufferId w_up = 0;      // [hc*n_embd 行, hc_lr 列]
    rt::BufferId w_inject = 0;  // 可选：0 = 不产 inject（输出头最终 mix）
    WeightDtype down_dtype = WeightDtype::F32;
    WeightDtype up_dtype = WeightDtype::F32;
    WeightDtype inject_dtype = WeightDtype::F32;
    // H03 ①：加载时未拆分的融合张量 [hc_lr+hc 行, hc*n_embd 列]（0 = 未提供）。
    // 开关开且非 0 时走「单 gemm rows=hc_lr+hc + split_silu」路径（w_down/w_inject 忽略）；
    // 关时走原两 gemm 路径（w_down + w_inject）。
    rt::BufferId w_down_inject = 0;
    WeightDtype down_inject_dtype = WeightDtype::F32;
};

// 可选中间结果出口（每处单独比中间结果，§9 G02 验收）：缓冲非 0 即写出。
//   norm — grouped RMSNorm 输出 xn [T, hc*n_embd]（流优先摊平）
//   gate — up 投影 gate [T, hc*n_embd]
struct HcMixTrace {
    rt::BufferId norm = 0;
    rt::BufferId gate = 0;
};

// HC mix（qwen4exp.cpp:267-321）：
//   x        — [T, hc, n_embd] f32
//   mixed    — [T, n_embd] f32（必填）
//   inject   — [T, hc] f32（w_inject != 0 时必填；w_inject == 0 时必须为 0）
//   trace    — 可空；非空时按上表写出 norm / gate
// hc_mix 内部向 pool 借临时缓冲（xn/lo/lo_act/gate），返回前释放；trace 指定的
// 缓冲由调用方持有，不释放。
//
// 失败（InvalidArgument，object 为字段名或缓冲名；stage="engine"）：
//   n_embd == 0 / hc < 2 / hc_lr == 0 / tokens == 0 / eps 非有限或 <= 0 /
//   hc*n_embd > 8192（rmsnorm_long 与 gemm 的 n 上限）/
//   tokens * max(hc_lr, hc) 等几何超出 uint32 下标 /
//   必需权重为 0 / 缓冲别名（x,mixed,inject,trace 任意两个相同或等于权重）/
//   w_inject 与 inject 的配对不符。
// 底层 rt 错误 → RuntimeError（object 为内核名或 "gemm"，runtime 原样保留）。
Qwen4expStatus hc_mix(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      const HcMixParams& params, rt::BufferId x, const HcMixWeights& weights,
                      rt::BufferId mixed, rt::BufferId inject,
                      const HcMixTrace* trace = nullptr, std::string_view task = {});

// HC combine 参数。
struct HcCombineParams {
    std::uint32_t n_embd = 0;
    std::uint32_t hc = 0;
    std::uint32_t tokens = 0;
};

// HC combine（qwen4exp.cpp:323-351）：
//   residual  — [T, hc, n_embd] f32
//   block_out — [T, n_embd] f32
//   inject    — [T, hc] f32（hc_mix 的输出；attn 侧与 ffn 侧各自不同）
//   cur       — [T, hc, n_embd] f32
// 失败：n_embd == 0 / hc < 2 / tokens == 0 / 缓冲两两不同 / 下标超 uint32。
Qwen4expStatus hc_combine(rt::PipelineCache& cache, rt::QueueSet& queues,
                          const HcCombineParams& params, rt::BufferId residual,
                          rt::BufferId block_out, rt::BufferId inject, rt::BufferId cur,
                          std::string_view task = {});

// HC combine + 下一趟 grouped RMSNorm 合批（H03 ②，FUSE_RESNORM）：
//   residual [T,hc,n_embd]、block_out [T,n_embd]、inject [T,hc]、gamma [hc*n_embd]
//   → cur [T,hc,n_embd]（同 hc_combine）+ xn [T,hc*n_embd]（同 grouped_rmsnorm(cur,
//     gamma, n_embd, hc, rows=T*hc)）。数值与两步分开逐位相同。
// 失败：几何非法 / 缓冲别名（六个缓冲两两不同）/ 下标超 uint32 → InvalidArgument。
Qwen4expStatus hc_combine_norm(rt::PipelineCache& cache, rt::QueueSet& queues,
                               const HcCombineParams& params, float eps, rt::BufferId residual,
                               rt::BufferId block_out, rt::BufferId inject, rt::BufferId gamma,
                               rt::BufferId cur, rt::BufferId xn, std::string_view task = {});

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_HC_HPP
