// engine/dense.hpp —— F06.dense.single.01：qwen3 小模型单层（layer 0）接通。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§7.1（F06.01 范围与顺序）、
// §7.1.1（swiglu 分块 2048/512，逐位等价）、§7.2/§7.3（参照来源与首偏差报告
// 格式）、§6.1（qwen3 注意力语义：GQA 14/2、head_dim 64、scale=0.125、q/k
// norm 在 rope 前、全 64 维 NEOX freq_base=1e6）、§14.7 第 7 条（归一化权重
// 直接乘存储值，不折叠 1+delta）、§4.7（退出码）。
//
// 本模块是纯 C++20（不含 Objective-C 类型），只通过 rt:: 公开接口驱动 GPU。
// 只做单层（layer 0）：**不依赖 F05 KvSession**（§7.1 N6）——单层数值前向
// 用自建临时 KV 缓冲（[2, n_kv_heads, seq_len, head_dim] f32，位置从 0 开始），
// 只适合一次性单层对照，不是会话资源。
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
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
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

// 解析并校验后的模型描述（layer 0 的 11 个张量 + token_embd）。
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
// 12 个张量的类型/形状/字节数（对照 kv 几何）与 offset+nbytes 落在分片内；
// GGUF 文件必须存在且大小等于 spec 的 shard bytes。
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

// CPU 侧 token embedding gather（N2 落点：engine 侧从 GGUF 按 spec 表读
// token_embd 的 Q4_1 行，用 rt::q4_1_dequantize_row 解码成 f32 [count, n_embd]）。
// 与 F06-pre 参照的 GET_ROWS(token_embd.weight, ids) 同口径（f32 算术，与参照
// 的 f64 值最多差 1 ulp）。token id 越界 → InvalidArgument(object="token_ids")。
DenseStatus gather_embedding(const DenseModel& model, const std::uint32_t* token_ids,
                             std::uint32_t count, float* out, std::string_view task = {});

}  // namespace engine

#endif  // ENGINE_DENSE_HPP
