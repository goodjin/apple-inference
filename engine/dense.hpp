// engine/dense.hpp —— qwen3 小模型逐层接通：
//   F06.dense.single.01（单层 layer 0，run_layer0）、
//   F06.dense.stack.01（堆叠 28 层，run_layers + 每层一个 KvSession）与
//   F06.dense.final.01（最终 RMSNorm + tied-embedding 输出头，run_final）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§7.1（F06.01 范围与顺序、
// F06.02 run_layers 堆叠 28 层、F06.03 run_final = final RMSNorm + output
// gemv/gemm）、§7.1.1（swiglu 分块 2048/512，逐位等价）、
// §7.2/§7.3（参照来源与首偏差报告格式）、§6.1（qwen3 注意力语义：GQA 14/2、
// head_dim 64、scale=0.125、q/k norm 在 rope 前、全 64 维 NEOX freq_base=1e6）、
// §6.3（KV 布局 [2, n_kv_heads, max_ctx, head_dim] f32，每层 40MB）、§14.7
// 第 7 条（归一化权重直接乘存储值，不折叠 1+delta）、§4.7（退出码）。
//
// 本模块是纯 C++20（不含 Objective-C 类型），只通过 rt:: 公开接口驱动 GPU。
// 单层（F06.01）：**不依赖 F05 KvSession**（§7.1 N6）——单层数值前向用自建
// 临时 KV 缓冲（[2, n_kv_heads, seq_len, head_dim] f32，位置从 0 开始），
// 只适合一次性单层对照，不是会话资源。
// 堆叠（F06.02）：每层一个 F05 KvSession（28 个 × 40MB = 1.12GB；配置
// n_heads=14、n_kv_heads=2、head_dim=64、max_ctx=40960、scale=0.125），
// prefill 由该层 KvSession::append_prefill 写 kv_state[pos_start..pos_start+T)
// 并算注意力；每层独立 position。run_layers 顺序循环调用与 run_layer0 相同的
// 算子链（q/k/v 投影、q/k norm、rope、attention、attn_output、residual、
// ffn_norm、gate/up、swiglu 分块、down、residual），并在每层结束时把该层
// 中间张量（LayerOutputs）经回调交给调用方（逐层对照与 §7.3 首偏差报告）。
//
// 权重加载（load_layer0_weights）：
//   - 按 spec.json 的 tensors 表（offset/nbytes/type_id/dims）从 GGUF 文件读
//     layer 0 的 11 个张量到 GPU 缓冲（Shared 存储）；不写通用 GGUF 解析器。
//     spec.json 的 `offset` 与 gguf/view.py 的 TensorEntry.offset 同口径——
//     相对张量数据区的偏移，所以 load_dense_model 只读一遍 GGUF 头/KV/目录
//     （跳过 KV 值）求出数据区起点 data_base = align_up(header_end,
//     general.alignment)（缺省 32），绝对偏移 = data_base + offset。
//   - Q4_1 权重上传原始字节；F32 归一化权重原样上传（**直接乘存储值，不折叠
//     1+delta**，§14.7 第 7 条）。
//   - 张量类型/形状/字节数必须与 spec.json 的 kv 几何一致，否则拒收（带对象）。
//
// 单层执行顺序（§7.1，与 F06-pre 参照 gen_f06_expectations.py 逐算子对齐）：
//   attn_norm = rmsnorm(h, eps) * w_attn_norm
//   q/k/v     = W_{q,k,v} · attn_norm        （T=1 gemv_q4_1；T>1 gemm_q4_1）
//   q/k       = per-head rmsnorm（head_dim=64，权重 [64] 按头广播；rope 之前）
//   q/k       = RoPE（全 64 维 NEOX，freq_base 读 spec.json；sections 退化
//               [head_dim/2,0,0,0]、四轴同位置 pos={p,p,p,p}，§14.2 已实测
//               与普通 NEOX 等价）
//   ctx       = attention_prefill（GQA 14/2、scale=1/sqrt(head_dim)=0.125、
//               因果；临时 kv_state）
//   attn_out  = W_o · ctx；h1 = h + attn_out（residual）
//   ffn_norm  = rmsnorm(h1, eps) * w_ffn_norm
//   gate/up   = W_{gate,up} · ffn_norm
//   act       = swiglu(gate, up)（分块 ≤2048 元素，§7.1.1）
//   ffn_out   = W_down · act；out = h1 + ffn_out（residual）
//
// E04 逐点内核（rmsnorm/silu/swiglu/residual/rope）按 BufferId 操作、没有偏移
// 参数，且 n ≤ 2049：多 token（T>1）或逐头/逐位置/分块时，本模块用三块 Shared
// 暂存缓冲做切片拷贝（CPU memcpy，只搬运位，不改元素运算顺序）：rmsnorm 按
// token（n=n_embd）或按头（n=head_dim）、rope 按 token、residual 按 token、
// swiglu 按 token 分块 [0,2048)+[2048,2560)（§7.1.1）。
//
// 错误返回（DenseStatus，contracts.md「错误带对象定位」）：
//   code = OK / INVALID_ARGUMENT / IO_ERROR / RUNTIME_ERROR；stage ∈
//   engine|spec|io|gpu；object 指出错对象（字段名 / 张量名 / 路径 /
//   "buffers" / "geometry"）；来自底层 rt 的错误原样保留在 runtime 字段。
#ifndef ENGINE_DENSE_HPP
#define ENGINE_DENSE_HPP

#include "attention.hpp"
#include "buffer.hpp"
#include "gemm.hpp"
#include "gemv.hpp"
#include "kernels.hpp"
#include "kv.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

enum class DenseCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    IoError,
    RuntimeError,
};

// "OK" / "INVALID_ARGUMENT" / "IO_ERROR" / "RUNTIME_ERROR"。
const char* to_string(DenseCode code);

struct DenseStatus {
    DenseCode code = DenseCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task;
    std::string message;
    rt::Status runtime;  // 来自 rt 的错误原样保留（否则为默认 Ok）

    bool ok() const { return code == DenseCode::Ok; }
};

// spec.json tensors 表的一项（§1.2）：offset/nbytes/type_id/dims 来自导出器，
// 本模块只按表读 GGUF，不解析 GGUF 头。
struct DenseTensor {
    std::string name;
    std::string type;            // "F32" / "Q4_1"
    std::int32_t type_id = -1;   // GGML 枚举整数 id（F32=0、Q4_1=3）
    std::uint64_t offset = 0;
    std::uint64_t nbytes = 0;
    std::vector<std::uint64_t> dims;
};

// 小模型 qwen3 几何（来自 spec.json 的 kv 段）。
struct Layer0Geometry {
    std::uint32_t n_embd = 0;            // embedding_length（896）
    std::uint32_t n_ff = 0;              // feed_forward_length（2560）
    std::uint32_t n_heads = 0;           // head_count（14）
    std::uint32_t n_kv_heads = 0;        // head_count_kv（2）
    std::uint32_t head_dim = 0;          // head_dim == value_length（64）
    std::uint32_t context_length = 0;    // 40960（seq_len 上限）
    std::uint32_t vocab_size = 0;        // token_embd dims[1]（65536）
    float rms_eps = 0.0f;                // ≈1e-6（spec 的 double 值转 float）
    double rope_freq_base = 0.0;         // 1e6（不得用 gguf/scalar/rope.py 的 1e7）
    float attention_scale = 0.0f;        // 1/sqrt(head_dim) = 0.125
};

// 一层的 11 个张量描述（spec.json tensors 表，按 blk.{l}.* 命名）。
struct DenseLayer {
    DenseTensor attn_norm;
    DenseTensor attn_q;
    DenseTensor attn_k;
    DenseTensor attn_v;
    DenseTensor attn_q_norm;
    DenseTensor attn_k_norm;
    DenseTensor attn_output;
    DenseTensor ffn_norm;
    DenseTensor ffn_gate;
    DenseTensor ffn_up;
    DenseTensor ffn_down;
};

// 解析并校验后的模型描述（layer 0 的 11 个张量 + token_embd；F06.02 起另含
// 全部 block_count 层的张量表 layers，layer0_* 与 layers[0] 相同，保留给
// F06.01 既有调用方；F06.03 起另含全局 output_norm.weight（F32 [n_embd]））。
// token_embd 既是嵌入表（gather_embedding）也是 tied 输出头权重（run_final；
// 无 output.weight）：spec dims [n_embd, vocab_size] = rows=vocab_size 行 ×
// n=n_embd 列，行主序（GGUF ne0=n_embd、ne1=vocab_size）。
struct DenseModel {
    std::string gguf_path;
    std::string spec_path;
    std::string model_label;
    std::uint64_t data_base = 0;  // GGUF 张量数据区绝对起点（spec 的 offset 相对它）
    Layer0Geometry geometry;
    DenseTensor layer0_attn_norm;
    DenseTensor layer0_attn_q;
    DenseTensor layer0_attn_k;
    DenseTensor layer0_attn_v;
    DenseTensor layer0_attn_q_norm;
    DenseTensor layer0_attn_k_norm;
    DenseTensor layer0_attn_output;
    DenseTensor layer0_ffn_norm;
    DenseTensor layer0_ffn_gate;
    DenseTensor layer0_ffn_up;
    DenseTensor layer0_ffn_down;
    DenseTensor token_embd;
    DenseTensor output_norm;         // F06.03：final RMSNorm 权重（F32 [n_embd]）
    std::vector<DenseLayer> layers;  // 长度 = block_count（小模型 28）
};

// layer 0 权重在 GPU 缓冲里的句柄（load_layer0_weights 填，release 释放）。
struct Layer0Weights {
    rt::BufferId attn_norm = 0;
    rt::BufferId attn_q = 0;
    rt::BufferId attn_k = 0;
    rt::BufferId attn_v = 0;
    rt::BufferId attn_q_norm = 0;
    rt::BufferId attn_k_norm = 0;
    rt::BufferId attn_output = 0;
    rt::BufferId ffn_norm = 0;
    rt::BufferId ffn_gate = 0;
    rt::BufferId ffn_up = 0;
    rt::BufferId ffn_down = 0;
};

// 一层权重的 GPU 缓冲句柄（F06.02 全部 28 层用同一布局）。
struct LayerWeights {
    rt::BufferId attn_norm = 0;
    rt::BufferId attn_q = 0;
    rt::BufferId attn_k = 0;
    rt::BufferId attn_v = 0;
    rt::BufferId attn_q_norm = 0;
    rt::BufferId attn_k_norm = 0;
    rt::BufferId attn_output = 0;
    rt::BufferId ffn_norm = 0;
    rt::BufferId ffn_gate = 0;
    rt::BufferId ffn_up = 0;
    rt::BufferId ffn_down = 0;
};

// 全部层的权重句柄 + 全局张量（load_dense_weights 填，release_dense_weights 释放）。
// F06.03 起 output_norm（F32 896）与 token_embd（Q4_1 tied 输出头，65536 行 ×
// 896 列）也由 load_dense_weights 上传到 GPU 缓冲（run_final 用）；0 表示未加载。
struct DenseWeights {
    std::vector<LayerWeights> layers;  // 长度 = model.layers.size()
    rt::BufferId output_norm = 0;      // F06.03：output_norm.weight（F32 [n_embd]）
    rt::BufferId token_embd = 0;       // F06.03：token_embd.weight（Q4_1，tied 输出头）
};

// 每层一个 KvSession（§6.3；小模型 28 × 40MB = 1.12GB；每层独立 position）。
// 打开：open_layer_sessions（配置来自 geometry）；清空：clear_layer_sessions
// （F05 契约：无在途写入才可 clear）；释放：close_layer_sessions（析构同样释放）。
struct LayerSessions {
    std::vector<std::unique_ptr<KvSession>> layers;  // 长度 = block_count
};

// run_layer0 的可选中间张量输出（全部为 f32 行主序、按 [T, dim] 摊平）。
// 命名与 F06-pre 参照的层内张量一一对应：
//   attn_norm / attn_q / attn_k / attn_v（q/k/v 是 norm 与 rope **之前**的投影）
//   attn_ctx（注意力输出，attn_output 投影之前）/ attn_out（attn_output 投影后）
//   ffn_gate / ffn_up / ffn_act（swiglu 分块输入/输出，§7.1.1 验收用）
//   ffn_out（ffn_down 投影后）/ hidden（最终层输出 = h + attn_out + ffn_out）
struct Layer0Outputs {
    std::vector<float> attn_norm;
    std::vector<float> attn_q;
    std::vector<float> attn_k;
    std::vector<float> attn_v;
    std::vector<float> attn_ctx;
    std::vector<float> attn_out;
    std::vector<float> ffn_gate;
    std::vector<float> ffn_up;
    std::vector<float> ffn_act;
    std::vector<float> ffn_out;
    std::vector<float> hidden;
};

// 解析 spec.json 并校验：架构 qwen3、spec_version=1、单分片、必需 kv 字段、
// layer 0 的 11 个张量 + token_embd.weight（[n_embd, vocab_size] Q4_1）+
// output_norm.weight（[n_embd] F32，F06.03）的类型/形状/字节数（对照 kv 几何）
// 与 offset+nbytes 落在分片内；GGUF 文件必须存在且大小等于 spec 的 shard bytes。
// 失败：spec 不可读 → IoError(object=spec_path)；spec/张量不一致 →
// InvalidArgument(stage="spec", object=字段名或张量名)；GGUF 缺失/大小不符 →
// IoError(object=gguf_path) / InvalidArgument(object="gguf_path")。
DenseStatus load_dense_model(const std::string& spec_path, const std::string& gguf_path,
                             DenseModel* out, std::string_view task = {});

// 按 model 的张量表把 layer 0 的 11 个张量读进 GPU 缓冲（Shared 存储）。
// 失败时释放本次已分配的全部缓冲并返回错误（object=张量名或 gguf_path）。
DenseStatus load_layer0_weights(rt::BufferPool& pool, const DenseModel& model,
                                Layer0Weights* out, std::string_view task = {});

// 释放 load_layer0_weights 分配的缓冲（幂等；之后 weights 全置 0）。
void release_layer0_weights(rt::BufferPool& pool, Layer0Weights* weights);

// 单层前向（qwen3 layer 0）：
//   input  [seq_len, n_embd] f32 主机内存（已做 embedding gather）；
//   output [seq_len, n_embd] f32 主机内存（= h1 + ffn_out）；
//   outputs 非空时填充全部中间张量（§7.1 对照用）。
// 临时缓冲（三块暂存 + 层内张量 + 临时 kv_state）由本函数向 pool 借、返回前
// 释放；输入/输出与权重缓冲由调用方持有。seq_len 取 1..context_length；
// 逐头 norm / rope / residual / swiglu 分块按 §7.1.1 在 engine 层切片调用 E04。
//
// 位置口径（找茬 N6）：只支持从位置 0 开始的一次性前向——attention_prefill
// 的 pos_start 恒 0、临时 kv_state 写 [0, T)、RoPE 位置为 0..T-1；**不支持
// pos_start≠0 的局部段**（子段 / 会话由 F06.02 堆叠 + F05 KvSession 承接）。
//
// outputs 契约（找茬 N9）：outputs 仅在返回 OK 时有效；中途失败时已填部分
// 可能残留（内容未定义），调用方不得读。
//
// 容量校验（找茬 N1 / 评审 N2）：推荐用下面的「带容量」重载，inputFloats /
// outputFloats 是调用方缓冲的元素个数（f32）；不足 seq_len·n_embd →
// INVALID_ARGUMENT（object="input"/"output"），不读写任何元素。按 T 计算的
// 内部缓冲元素数也在 64 位下检查不溢出 uint32 下标（超限 → object="seq_len"）。
DenseStatus run_layer0(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                       const DenseModel& model, const Layer0Weights& weights,
                       const float* input, std::size_t inputFloats, std::uint32_t seq_len,
                       float* output, std::size_t outputFloats,
                       Layer0Outputs* outputs = nullptr, std::string_view task = {});

// 兼容旧签名（无容量信息，等价于容量无限、不做容量校验；新代码用上面的
// 带容量重载）。保留它是为了让基于 3db770c 堆叠的分支（F06.02/03/F07）在
// 合并前不改调用点即可编译；合并时建议统一改用带容量重载。
DenseStatus run_layer0(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                       const DenseModel& model, const Layer0Weights& weights,
                       const float* input, std::uint32_t seq_len, float* output,
                       Layer0Outputs* outputs = nullptr, std::string_view task = {});

// ---- F06.dense.stack.01：堆叠 28 层（run_layers） ----

// 每层中间张量（与 Layer0Outputs 同布局：f32 行主序 [T, dim] 摊平）。
using LayerOutputs = Layer0Outputs;

// 单层注意力的 prefill 抽象：q/k/v/out 为 [T, ...] f32 BufferId，seq_len=T；
// 返回该步错误。F06.01 的 run_layer0 传入「临时 KV 缓冲 + rt::attention_prefill」，
// F06.02 的 run_layers 传入「该层 KvSession::append_prefill」。
using AttentionPrefillFn = std::function<DenseStatus(rt::BufferId q, rt::BufferId k,
                                                     rt::BufferId v, rt::BufferId out,
                                                     std::uint32_t seq_len)>;

// 单层前向核心（F06.01 与 F06.02 共用同一条算子链）：attn_norm → q/k/v 投影 →
// q/k per-head norm → rope → 注意力（由 attentionPrefill 实现）→ attn_output +
// residual → ffn_norm → gate/up → 分块 swiglu → down + residual；outputs 非空时
// 填全部中间张量。校验与错误码同 run_layer0（object 带 "layer.<l>." 前缀的
// 错误由 run_layers 加）。
DenseStatus run_layer_core(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                           const DenseModel& model, const LayerWeights& weights,
                           std::uint32_t layerIndex, const float* input, std::uint32_t seq_len,
                           float* output, LayerOutputs* outputs,
                           const AttentionPrefillFn& attentionPrefill,
                           std::string_view task = {});

// 按 model.layers 把全部 28 层（每层 11 个张量）读进 GPU 缓冲（Shared 存储），
// 并上传 F06.03 的全局张量：output_norm.weight（F32 [n_embd]）与
// token_embd.weight（Q4_1 tied 输出头，[n_embd, vocab_size] 行主序）；
// Q4_1 原始字节上传、F32 norm 权重原样（不折叠 1+delta）。失败时释放本次
// 已分配的全部缓冲并返回错误（object=张量名或 gguf_path）。
DenseStatus load_dense_weights(rt::BufferPool& pool, const DenseModel& model,
                               DenseWeights* out, std::string_view task = {});

// 释放 load_dense_weights 分配的缓冲（幂等；之后 weights.layers 清空，
// output_norm / token_embd 置 0）。
void release_dense_weights(rt::BufferPool& pool, DenseWeights* weights);

// KvStatus → DenseStatus（F06.02：KvSession 路径的错误转换）。
//   Ok → Ok；InvalidArgument → InvalidArgument；RuntimeError → RuntimeError
//   （runtime 原样保留）；CapacityExceeded → InvalidArgument（消息带
//   CAPACITY_EXCEEDED 前缀，object 原样保留，如 "position"）。
inline DenseStatus dense_from_kv(const KvStatus& ks, std::string_view task) {
    DenseStatus st;
    st.task = std::string(task);
    st.stage = ks.stage;
    st.object = ks.object;
    st.message = ks.message;
    st.runtime = ks.runtime;
    switch (ks.code) {
        case KvCode::Ok:
            st.code = DenseCode::Ok;
            break;
        case KvCode::InvalidArgument:
            st.code = DenseCode::InvalidArgument;
            break;
        case KvCode::CapacityExceeded:
            st.code = DenseCode::InvalidArgument;
            st.message = "CAPACITY_EXCEEDED: " + ks.message;
            break;
        case KvCode::RuntimeError:
            st.code = DenseCode::RuntimeError;
            break;
    }
    return st;
}

// 为每一层打开一个 F05 KvSession（配置来自 geometry：n_heads、n_kv_heads、
// head_dim、max_ctx=context_length、scale=attention_scale；小模型 28 × 40MB =
// 1.12GB）。out 必须为空（已有会话 → InvalidArgument(object="sessions")）；
// 任一层 open 失败时释放已开的会话并返回错误（object 来自 KvStatus）。
//
// 实现说明：这些直接操作 KvSession 的堆叠辅助函数写成 dense.hpp 的 inline，
// 只有链接 engine_kv 的目标（f06_dense_stack_selftest）才实例化它们；F06.01
// 的 f06_dense_single_selftest 目标（已合入的 CMake 块）只链接 engine_dense，
// 不依赖 F05，故 engine/dense.cpp 本体不引用任何 KvSession 符号。
inline DenseStatus open_layer_sessions(rt::BufferPool& pool, rt::PipelineCache& cache,
                                       rt::QueueSet& queues, const DenseModel& model,
                                       LayerSessions* out, std::string_view task = {}) {
    if (out == nullptr) {
        DenseStatus st;
        st.code = DenseCode::InvalidArgument;
        st.task = std::string(task);
        st.object = "out";
        st.message = "out 为空指针";
        return st;
    }
    if (!out->layers.empty()) {
        DenseStatus st;
        st.code = DenseCode::InvalidArgument;
        st.task = std::string(task);
        st.object = "sessions";
        st.message = "LayerSessions 已有会话（先 close_layer_sessions）";
        return st;
    }
    const Layer0Geometry& g = model.geometry;
    if (model.layers.empty() || g.n_heads == 0 || g.n_kv_heads == 0 || g.head_dim == 0 ||
        g.context_length == 0 || g.attention_scale <= 0.0f) {
        DenseStatus st;
        st.code = DenseCode::InvalidArgument;
        st.task = std::string(task);
        st.object = "model";
        st.message = "模型几何无效（未 load_dense_model）";
        return st;
    }
    KvConfig cfg;
    cfg.n_heads = g.n_heads;
    cfg.n_kv_heads = g.n_kv_heads;
    cfg.head_dim = g.head_dim;
    cfg.max_ctx = g.context_length;
    cfg.scale = g.attention_scale;
    LayerSessions s;
    s.layers.reserve(model.layers.size());
    for (std::size_t l = 0; l < model.layers.size(); ++l) {
        auto session = std::make_unique<KvSession>(pool, cache, queues);
        const KvStatus ks = session->open(cfg, task);
        if (!ks.ok()) {
            DenseStatus st = dense_from_kv(ks, task);
            if (st.object.empty()) {
                st.object = "sessions";
            }
            st.message = "layer " + std::to_string(l) + " open 失败：" + st.message;
            return st;
        }
        s.layers.push_back(std::move(session));
    }
    *out = std::move(s);
    return DenseStatus{};
}

// 清空全部层的 KvSession（F05 契约：无在途写入才可 clear；任一层拒绝即返回
// 该错误，object 带 "layer.<l>." 前缀）。
inline DenseStatus clear_layer_sessions(LayerSessions& sessions, std::string_view task = {}) {
    for (std::size_t l = 0; l < sessions.layers.size(); ++l) {
        if (!sessions.layers[l] || !sessions.layers[l]->opened()) {
            DenseStatus st;
            st.code = DenseCode::InvalidArgument;
            st.task = std::string(task);
            st.object = "sessions";
            st.message = "layer " + std::to_string(l) + " 会话未打开";
            return st;
        }
        const KvStatus ks = sessions.layers[l]->clear(task);
        if (!ks.ok()) {
            DenseStatus st = dense_from_kv(ks, task);
            st.object = "layer." + std::to_string(l) + "." + st.object;
            return st;
        }
    }
    return DenseStatus{};
}

// 关闭并释放全部层的 KvSession（幂等；之后 sessions.layers 清空）。
inline void close_layer_sessions(LayerSessions* sessions) {
    if (sessions == nullptr) {
        return;
    }
    for (auto& session : sessions->layers) {
        if (session) {
            session->close();
        }
    }
    sessions->layers.clear();
}

// 每层结束时的回调：layer ∈ [0, n_layers)，outputs 为该层的中间张量
// （attn_norm/attn_q/attn_k/attn_v/attn_ctx/attn_out/ffn_out/hidden 等，
// 与 F06-pre 参照逐项对应；用于逐层对照与 §7.3 首偏差报告）。
using LayerOutputCallback = std::function<void(std::uint32_t layer, const LayerOutputs&)>;

// 堆叠前 n_layers 层（§7.1 F06.02）：input [seq_len, n_embd] f32 主机内存
// （已做 embedding gather），output [seq_len, n_embd] f32（最后一层的 hidden）；
// 逐层顺序与 run_layer0 完全相同，区别只在注意力用该层 KvSession
// （session->append_prefill 写 kv_state[pos_start..pos_start+seq_len) 并算注意力，
// 每层独立 position；本卡只支持从 position=0 的 prefill 路径）。
// 校验：input/output 非空、seq_len ∈ [1, context_length]、n_layers ∈
// [1, model.layers.size()]、weights.layers 与 sessions.layers 至少 n_layers 个、
// 每个 session 已打开且配置与 geometry 一致；失败分别以 InvalidArgument
// （object = input/output/seq_len/n_layers/weights/sessions）拒收。
// 回调非空时每层调用一次 on_layer(layer, outputs)；回调返回后继续下一层。
// 失败时返回该层错误（object 带 "layer.<l>." 前缀以便定位）。
//
// 容量校验（合并 F06.01 评审 N1 到 28 层入口）：推荐用下面的「带容量」重载，
// inputFloats / outputFloats 是调用方缓冲的元素个数（f32）；不足
// seq_len·n_embd → InvalidArgument（object="input"/"output"），在构造任何
// 拷贝/读写元素之前拒收（不越界）。按 T 计算的元素数也在 64 位下检查不溢出
// uint32 下标（超限 → object="seq_len"）。旧签名（无容量信息）保留为兼容
// 包装，等价于容量无限，新代码一律用带容量重载。
inline DenseStatus run_layers(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                              const DenseModel& model, const DenseWeights& weights,
                              LayerSessions& sessions, const float* input, std::size_t inputFloats,
                              std::uint32_t seq_len, std::uint32_t n_layers, float* output,
                              std::size_t outputFloats, const LayerOutputCallback& on_layer = {},
                              std::string_view task = {}) {
    const auto invalid = [&](std::string object, std::string message) {
        DenseStatus st;
        st.code = DenseCode::InvalidArgument;
        st.stage = "engine";
        st.task = std::string(task);
        st.object = std::move(object);
        st.message = std::move(message);
        return st;
    };
    const Layer0Geometry& g = model.geometry;
    if (input == nullptr || output == nullptr) {
        return invalid(input == nullptr ? "input" : "output", "输入/输出指针为空");
    }
    if (seq_len == 0) {
        return invalid("seq_len", "seq_len 必须 >= 1");
    }
    if (seq_len > g.context_length) {
        return invalid("seq_len", "seq_len " + std::to_string(seq_len) + " 超过 context_length " +
                                      std::to_string(g.context_length));
    }
    if (g.n_embd == 0 || g.n_ff == 0 || g.head_dim == 0) {
        return invalid("geometry", "模型几何无效（未 load_dense_model）");
    }
    // 容量校验（合并 F06.01 评审 N1）：在 vector 拷贝与任何读写之前拒收。
    const std::uint64_t requiredEmb =
        static_cast<std::uint64_t>(seq_len) * static_cast<std::uint64_t>(g.n_embd);
    if (static_cast<std::uint64_t>(inputFloats) < requiredEmb) {
        return invalid("input", "input 缓冲容量不足：需要 " + std::to_string(requiredEmb) +
                                    " 个 f32（seq_len=" + std::to_string(seq_len) + " × n_embd=" +
                                    std::to_string(g.n_embd) + "），实为 " +
                                    std::to_string(inputFloats));
    }
    if (static_cast<std::uint64_t>(outputFloats) < requiredEmb) {
        return invalid("output", "output 缓冲容量不足：需要 " + std::to_string(requiredEmb) +
                                     " 个 f32（seq_len=" + std::to_string(seq_len) +
                                     " × n_embd=" + std::to_string(g.n_embd) + "），实为 " +
                                     std::to_string(outputFloats));
    }
    {
        const std::uint64_t maxElems = 0xFFFFFFFFull;
        const std::uint64_t qWidth = static_cast<std::uint64_t>(g.n_heads) * g.head_dim;
        const std::uint64_t kvWidth = static_cast<std::uint64_t>(g.n_kv_heads) * g.head_dim;
        const std::uint64_t perQ = static_cast<std::uint64_t>(seq_len) * qWidth;
        const std::uint64_t perKV = static_cast<std::uint64_t>(seq_len) * kvWidth;
        const std::uint64_t perFF = static_cast<std::uint64_t>(seq_len) * g.n_ff;
        if (requiredEmb > maxElems || perQ > maxElems || perKV > maxElems || perFF > maxElems) {
            return invalid("seq_len",
                           "seq_len 使按 T 计算的内部缓冲元素数超过 uint32 下标上限");
        }
    }
    if (model.layers.empty()) {
        return invalid("model", "model.layers 为空（未 load_dense_model）");
    }
    if (n_layers == 0 || n_layers > model.layers.size()) {
        return invalid("n_layers", "n_layers 必须在 1.." + std::to_string(model.layers.size()) +
                                       "（实为 " + std::to_string(n_layers) + "）");
    }
    if (weights.layers.size() < n_layers) {
        return invalid("weights", "weights.layers 只有 " + std::to_string(weights.layers.size()) +
                                      " 层（需要 " + std::to_string(n_layers) + " 层）");
    }
    if (sessions.layers.size() < n_layers) {
        return invalid("sessions", "sessions.layers 只有 " +
                                       std::to_string(sessions.layers.size()) + " 个（需要 " +
                                       std::to_string(n_layers) + " 个）");
    }
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        const KvSession* session = sessions.layers[l].get();
        if (session == nullptr || !session->opened()) {
            return invalid("sessions", "layer " + std::to_string(l) + " 会话未打开");
        }
        const KvConfig& c = session->config();
        if (c.n_heads != g.n_heads || c.n_kv_heads != g.n_kv_heads || c.head_dim != g.head_dim ||
            c.max_ctx != g.context_length || c.scale != g.attention_scale) {
            return invalid("sessions", "layer " + std::to_string(l) +
                                           " 会话配置与模型几何不一致（n_heads/n_kv_heads/"
                                           "head_dim/max_ctx/scale）");
        }
    }

    const std::size_t embCount = static_cast<std::size_t>(seq_len) * g.n_embd;
    std::vector<float> cur(input, input + embCount);
    std::vector<float> next(embCount, 0.0f);
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        LayerOutputs lo;
        const bool capture = static_cast<bool>(on_layer);
        KvSession* session = sessions.layers[l].get();
        const AttentionPrefillFn prefill =
            [session, task](rt::BufferId q, rt::BufferId k, rt::BufferId v, rt::BufferId out,
                            std::uint32_t seqLen) -> DenseStatus {
            const KvStatus ks = session->append_prefill(q, k, v, out, seqLen, task);
            if (!ks.ok()) {
                return dense_from_kv(ks, task);
            }
            return DenseStatus{};
        };
        DenseStatus st = run_layer_core(cache, queues, pool, model, weights.layers[l], l,
                                        cur.data(), seq_len, next.data(),
                                        capture ? &lo : nullptr, prefill, task);
        if (!st.ok()) {
            st.object = "layer." + std::to_string(l) + "." + st.object;
            return st;
        }
        if (capture) {
            on_layer(l, lo);
        }
        cur.swap(next);
    }
    std::memcpy(output, cur.data(), embCount * sizeof(float));
    return DenseStatus{};
}

// 兼容旧签名（无容量信息，等价于容量无限、不做容量校验；新代码用上面的
// 带容量重载）。保留它是为了让基于 3db770c 堆叠的分支（F06.03/F07/F08）
// 在合并前不改调用点即可编译；合并后调用点统一改用带容量重载。
inline DenseStatus run_layers(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                              const DenseModel& model, const DenseWeights& weights,
                              LayerSessions& sessions, const float* input, std::uint32_t seq_len,
                              std::uint32_t n_layers, float* output,
                              const LayerOutputCallback& on_layer = {},
                              std::string_view task = {}) {
    constexpr std::size_t kUnbounded = (std::numeric_limits<std::size_t>::max)();
    return run_layers(cache, queues, pool, model, weights, sessions, input, kUnbounded, seq_len,
                      n_layers, output, kUnbounded, on_layer, task);
}

// CPU 侧 token embedding gather（N2 落点：engine 侧从 GGUF 按 spec 表读
// token_embd 的 Q4_1 行，用 rt::q4_1_dequantize_row 解码成 f32 [count, n_embd]）。
// 与 F06-pre 参照的 GET_ROWS(token_embd.weight, ids) 同口径（f32 算术，与参照
// 的 f64 值最多差 1 ulp）。token id 越界 → InvalidArgument(object="token_ids")。
DenseStatus gather_embedding(const DenseModel& model, const std::uint32_t* token_ids,
                             std::uint32_t count, float* out, std::string_view task = {});

// ---- F06.dense.final.01：最终 RMSNorm + 输出头（run_final） ----
//
// 设计 §7.1 F06.03：engine::run_final(pipeline_cache, queues, session, hidden)
// -> logits。本实现的 session 参数取 rt::BufferPool& pool（临时缓冲的来源）——
// **run_final 不依赖任何 KvSession、不读写 KV 状态**（KV 无关）：输入是已跑完
// 全部 28 层后的 hidden，而不是 session。
//   hidden [T, n_embd] f32 主机内存（= run_layers 的 output；调用方负责先跑完
//     28 层；本函数不跑层、不校验 hidden 是否真的来自 run_layers）；
//   logits [T, vocab_size] f32 主机内存（行主序 [T, 65536]，完整维度）；
//   finalNormOut 非空时写入 final_norm [T, n_embd] f32（供对照 F06-pre 的
//     final_norm 张量）。
// 计算顺序（与 F06-pre 参照 gen_f06_expectations.py 一致）：
//   final_norm[t] = rmsnorm(hidden[t], eps=rms_eps) * output_norm.weight
//     （逐 token，n=n_embd=896；权重**直接乘存储值，不折叠 1+delta**，§14.7
//     第 7 条）；
//   logits[t] = token_embd · final_norm[t]（tied 输出头，无 output.weight；
//     W=token_embd，rows=vocab_size=65536、n=n_embd=896，行主序 [rows, n]；
//     与 F06.01/02 的 project 同一口径：y[t][r] = Σ_i W[r][i]·x[t][i]，不转置）；
//     T=1 走 rt::gemv_q4_1，T>1 走 rt::gemm_q4_1。
// 校验：hidden/logits 非空（object=hidden/logits）；seq_len ∈ [1, context_length]
//   （object=seq_len）；geometry 有效（object=geometry）；weights.output_norm 与
//   weights.token_embd 非 0（object=weights，未 load_dense_weights 或只加载了
//   层权重）。全部 InvalidArgument(stage="engine")；底层 rt 错误 → RuntimeError
//   （object="rmsnorm" 或 "output_head"，runtime 原样保留）。
// 临时缓冲（三块暂存 + final_norm 输入/输出头结果）由本函数向 pool 借、返回前
// 释放；hidden/logits/finalNormOut 与权重缓冲由调用方持有。
DenseStatus run_final(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      const DenseModel& model, const DenseWeights& weights, const float* hidden,
                      std::uint32_t seq_len, float* logits, float* finalNormOut = nullptr,
                      std::string_view task = {});

}  // namespace engine

#endif  // ENGINE_DENSE_HPP
