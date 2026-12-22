// compiler/ir.hpp —— F 阶段编译层的 IR 图与校验器（卡 F01.ir.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3
//   §1.2  spec.json 字段清单（Spec 结构按此定义，JSON 解析属 F03，本卡不写）
//   §2.1  操作集合（OpKind）
//   §2.2  状态读写依赖（TensorRef / Op 的 inputs/outputs/states）
//   §2.3  稳定 ID 与顺序确定性（Kahn + ID 字典序破平）
//   §2.4  内存表示（std::vector<Op> + 全局张量表）
//   §6.4  prefill 与单步 dispatch（phase 决定 Gemm/Gemv 与注意力形态）
//   §7.1.1 swiglu 分块（n_ff=2560 超 E04 上限，engine 层分块，IR 只记录块大小）
//
// 本模块是纯 C++20，不依赖 runtime/：IR 只是编译期的图描述，不做数值执行。
// 错误返回类型带 code / object / op_id（contracts.md §3「错误含对象定位」）。
#ifndef COMPILER_IR_HPP
#define COMPILER_IR_HPP

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace compiler {
namespace ir {

// ---------------------------------------------------------------------------
// 基本枚举
// ---------------------------------------------------------------------------

// 张量元素类型。权重张量保留 GGUF 的量化类型（compile 阶段要据此选内核），
// 激活张量一律 F32，token id 是 I32。
enum class Dtype : std::uint8_t {
    F32,
    F16,
    BF16,
    Q4_1,
    Q8_0,
    IQ4_NL,
    Q4_K,
    I32,
    U8,
    Unknown,
};

// 解析 GGUF 的类型名（"F32" / "Q4_1" / ...）。未识别返回 Unknown。
Dtype dtype_from_string(const std::string& name);

// 张量角色（设计 §2.2）：
//   Input  外部输入（token id）与常量权重
//   Output 激活中间量（本 op 产出、被下游消费）
//   State  会话级可变状态（KV 缓存）
//   Scratch 临时量（生存期由 planner 计算，F02）
enum class Role : std::uint8_t {
    Input,
    Output,
    State,
    Scratch,
};

// 操作种类（设计 §2.1）。
//   EmbeddingLookup  无 GPU 内核：open 时 engine 侧 CPU gather（设计 §1.4）
//   RmsNorm          归一化（attn_norm / ffn_norm / output_norm / q_norm / k_norm）
//   Gemv / Gemm      权重矩阵乘；decode 用 Gemv、prefill 用 Gemm（设计 §4.3）
//   RoPE             旋转位置编码（NEOX 配对；小模型走全 64 维）
//   Attention        融合因果注意力内核（设计 §6.2；prefill/decode 两形态）
//   Residual         残差加法
//   SwiGLU           silu(gate) * up（n_ff=2560，engine 层按 §7.1.1 分块）
//   QkvProjection    设计 §2.1 列出但明确「不单独成 Op」，拆成 3 个 Gemm/Gemv
//   OutputHead       设计 §2.1 列出但明确是 Gemm 特化（tied embedding）
//   QkScaledDotProduct / Softmax / WeightedSum
//                    设计 §2.1 列出的逐点组合，被 §6.2 的融合 attention 内核取代，
//                    保留枚举值以便版本兼容，本卡不产出这三种 op
enum class OpKind : std::uint8_t {
    EmbeddingLookup,
    RmsNorm,
    QkvProjection,
    Gemv,
    Gemm,
    RoPE,
    QkScaledDotProduct,
    Softmax,
    WeightedSum,
    Attention,
    Residual,
    SwiGLU,
    OutputHead,
};

// op kind 的稳定字符串名（写进 Plan 时用；不改则向后兼容）。
const char* to_string(OpKind kind);

// 执行阶段（设计 §4.3：phase 是缓存键成分）。
enum class Phase : std::uint8_t {
    Prefill,
    Decode,
};

const char* to_string(Phase phase);

// ---------------------------------------------------------------------------
// 形状与张量引用
// ---------------------------------------------------------------------------

// 静态形状。IR 里激活张量按「单 token 的特征维」描述（Plan 的缓冲表也是这个
// 口径，见设计 §4.5 的 scratch.0 shape [896]）；权重张量按 GGUF 存储顺序
// （in, out）记录，与 gguf/spec.py 的 qwen3 槽位表一致。
using Shape = std::vector<std::int64_t>;

// 张量引用（设计 §2.2）。
struct TensorRef {
    std::string name;   // 逻辑名："layer.0.attn_norm" / "kv.layer.0" / "blk.0.attn_q.weight"
    Role role = Role::Input;
    Dtype dtype = Dtype::F32;
    Shape shape;
    int buffer_slot = -1;  // Plan 里的缓冲槽位；planner（F02）填，-1 = 未分配。
                          // 设计 §2.2 用独立的 BufferRef 表达缓冲归属，这里以整数槽位
                          // 占位（合理替代）：-1 表示「尚未分配」，planner 填入非负槽位。
};

// 全局张量表条目（设计 §2.4 的 TensorDecl）。
struct TensorDecl {
    std::string name;
    Role role = Role::Input;
    Dtype dtype = Dtype::F32;
    Shape shape;
};

// ---------------------------------------------------------------------------
// op 参数
// ---------------------------------------------------------------------------

// op 专属参数。按 kind 取用其中一部分，其余保持默认值。
struct Params {
    float eps = 0.0f;          // RmsNorm
    float scale = 0.0f;        // Attention：1/sqrt(head_dim)
    double freq_base = 0.0;    // RoPE：小模型 1e6（不是 rope.py 的默认 1e7）
    std::uint32_t n_heads = 0;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t n_dims_rot = 0;   // RoPE 旋转维数（小模型 = head_dim = 64）
    std::uint32_t n_in = 0;         // Gemv/Gemm：输入宽度
    std::uint32_t n_out = 0;        // Gemv/Gemm：输出宽度
    std::uint32_t n_ff = 0;         // SwiGLU：前馈宽度（小模型 2560）
    std::uint32_t chunk_size = 0;   // SwiGLU 分块宽度（小模型 2048：E04 的 2049 是元素数
                                    // 上限，n_ff=2560 超限，故 engine 层分块；F03/F06 按
                                    // chunk_size / chunk_count 把分块落进 Plan）
    std::uint32_t chunk_count = 0;  // SwiGLU 分块数（2560 / 2048 = 2）
    bool per_head = false;          // RmsNorm：按头广播（q_norm / k_norm）
    std::string weight_name;        // 权重张量名
    std::string weight_type;        // 权重 GGUF 类型名（"Q4_1" / "F32" ...）
    std::vector<std::int32_t> rope_sections;  // 空 = 无 sections（全维 NEOX）
    Phase phase = Phase::Prefill;   // Attention 的两种形态
};

// ---------------------------------------------------------------------------
// op 与图
// ---------------------------------------------------------------------------

// 一个操作（设计 §2.2）。inputs 是消费，outputs 是产出，states 是可变状态
// （KV 写）。有副作用的 op 由 states 标注（设计 §2.2）。
struct Op {
    std::string id;  // 稳定 ID（设计 §2.3）
    OpKind kind = OpKind::RmsNorm;
    std::vector<TensorRef> inputs;
    std::vector<TensorRef> outputs;
    std::vector<TensorRef> states;
    Params params;
};

// IR 图（设计 §2.4）。
struct Ir {
    std::vector<Op> ops;  // 校验通过后是拓扑序（Kahn + ID 字典序）
    std::unordered_map<std::string, TensorDecl> tensors;  // 全局张量表
    Phase phase = Phase::Prefill;
    int n_layers = 0;
    std::string model_label;
    std::string architecture;
};

// ---------------------------------------------------------------------------
// Spec（设计 §1.2 的 spec.json 字段；本卡不解析 JSON，由调用方填）
// ---------------------------------------------------------------------------

struct TensorSpec {
    std::string name;
    Shape dims;             // GGUF 存储顺序（in, out）
    std::string type;        // GGUF 类型名
    std::uint64_t offset = 0;
    std::uint64_t nbytes = 0;
    std::string shard;
};

struct ShardSpec {
    std::string name;
    std::uint64_t bytes = 0;
    std::string sha256;
};

struct KvSpec {
    int block_count = 0;
    int embedding_length = 0;
    int feed_forward_length = 0;
    int head_count = 0;
    int head_count_kv = 0;
    int head_dim = 0;
    int value_length = 0;
    int context_length = 0;
    double rms_eps = 0.0;
    double rope_freq_base = 0.0;
    std::vector<std::int32_t> rope_sections;  // 空 = 无 sections 键（全维 NEOX）
};

struct TokenizerSpec {
    int eos_id = -1;
    bool add_bos = false;
    bool add_eos = false;
};

struct Spec {
    int spec_version = 0;
    std::string model_label;
    std::string architecture;
    std::vector<ShardSpec> shards;
    int tensor_count = 0;
    std::vector<TensorSpec> tensors;
    KvSpec kv;
    TokenizerSpec tokenizer;
};

// ---------------------------------------------------------------------------
// 错误
// ---------------------------------------------------------------------------

// 错误码。设计 §2.3 点名的三条：CYCLE_DETECTED / UNDEFINED_INPUT /
// SHAPE_MISMATCH；其余是构图期的一致性错误。
enum class Code : std::uint8_t {
    Ok,
    InvalidSpec,         // spec 本身不合法（版本、架构、张量维度不自洽）
    MissingTensor,       // spec 里缺必需张量
    DuplicateTensor,     // 同名张量被两个 op 产出，或与外部声明冲突
    DuplicateOpId,       // 两个 op 用了同一个 ID
    DuplicateStateWrite, // 两个 op 写同一个状态张量
    UndefinedInput,      // 读了全局张量表里不存在的张量
    ShapeMismatch,       // op 的输入/输出/权重形状不自洽
    CycleDetected,       // 依赖图有环
    UnsupportedOpKind,   // 用了设计 §2.1 里「不单独成 op」的 op kind
};

const char* to_string(Code code);

// 错误：带对象定位（contracts.md §3）。
struct Status {
    Code code = Code::Ok;
    std::string object;  // 出错对象：张量名或 op id
    std::string op_id;   // 出错 op（可空）
    std::string message;  // 诊断文本

    bool ok() const { return code == Code::Ok; }
};

// ---------------------------------------------------------------------------
// 构图与校验
// ---------------------------------------------------------------------------

// 按 spec 构建小模型（qwen3）的 IR 图。构建完成后立即校验；校验不过返回错误，
// ir 不保证有效。
//   phase=Prefill：投影用 Gemm，注意力是整块形态
//   phase=Decode ：投影用 Gemv，注意力是单步形态
Status build_ir(const Spec& spec, Phase phase, Ir* out);

// 校验一张图并把它排成拓扑序（设计 §2.3）。
//   - 环：CYCLE_DETECTED，object = 环中最小 ID
//   - 未定义输入：UNDEFINED_INPUT，object = 张量名
//   - 形状不匹配：SHAPE_MISMATCH，object = op id
// 顺序：Kahn 算法，同入度时按 op ID 字典序取最小，保证同一张图两次校验结果一致。
// 通过后 ir.ops 被改写为拓扑序（同一图必得同一顺序）。
Status validate_ir(Ir* ir);

}  // namespace ir
}  // namespace compiler

#endif  // COMPILER_IR_HPP
