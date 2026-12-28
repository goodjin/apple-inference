// engine/qwen4exp_plan.hpp —— G01.layerplan：Qwen4 主模型层描述表（spec.json 驱动）。
//
// 权威设计：docs/engine/design/G-engine.md（v2，md5 c5d7d6a621a4f073e13039af6f9575fa）
// §1.2（spec 驱动、不扩 IR/Plan）、§2（层语义表）、§7.2 G01 行、§10.1-⑩；
// G00 调研 `.worktrees/integration/.runs/G00-survey/semantics.md`（层型表、张量分组）。
//
// 本模块是纯 C++20、只用标准库（自带最小 JSON 读取，不依赖 runtime/ 或
// compiler/ 的任何模块）：读 `gguf/spec_export.py` 导出的 spec.json
// （main 模型：三片、882 张量、architecture=qwen4exp），构造 40 层层描述表：
//   - 层型由 `qwen4exp` 段的 `recurrent_layers` 与 `compress_ratios` 数组驱动
//     （不写死 3,7,… / 1）：
//       recurrent=true  且 compress_ratio==0     → SSM（张量 = 共有 14 + SSM 7）
//       recurrent=true  且 层号在 `ple_layers`    → PLE（SSM 槽位 + PLE 额外 6）
//       recurrent=false 且 compress_ratio>0      → ATTN（共有 14 + ATTN 10）
//     其余组合（recurrent=true 且 ratio>0、recurrent=false 且 ratio==0、
//     ple 层不是 recurrent）一律拒收（带层号）。
//   - 每层张量条目：名字、槽位名、类别、dims、dtype、type_id、offset、
//     nbytes（按 GGML 块口径从 dims+type_id 重算并与 spec 的 nbytes 核对）、
//     shard 索引与分片文件名。
//   - 全局张量 6 张：token_embd.weight / output.weight / output_hc_norm.weight /
//     output_hc_down.weight / output_hc_up.weight / per_layer_token_embd.weight。
//   - 每层 14 共有（HC 6 + MoE 8）+ SSM 7 / ATTN 10 专属；PLE 层（层 1）再 +6。
//     主模型总数 = 6 + 40×14 + 29×7 + 1×(7+6) + 10×10 = 882。
//
// 加载期校验（缺失/多余/形状不符/字节数不符 → 明确错误，带层号 + 张量名，
// 不静默）：
//   - spec_version==1、architecture=="qwen4exp"、`qwen4exp` 段必需字段齐全；
//   - recurrent_layers / compress_ratios 长度 == block_count；层型组合合法；
//   - 每层所需槽位齐全（按层型）、层内/全局无多余张量、总张量数 == spec 的
//     tensor_count == 期望总数（按 block_count + 层型现算，不写死 882）；
//   - dims 与语义表一致（dims 全部由 kv + `qwen4exp` 段现算，不写死 2048 等）；
//   - nbytes 与 GGML 块口径重算值一致（未知类型跳过该条检查，仍记录）；
//   - tensor 的 shard 文件名必须在 spec.shards 里。
//
// dtype 不在加载期拒收（量化变体允许不同），但按槽位记录在条目里供调用方
// 与测试核对（§2 表的主模型 dtype 由 G01 测试逐条断言）。
//
// 查询 API：按层号（layer / layer_kind / find_slot）、按名字（find_tensor /
// find_global）、按类别（tensors_by_category）、层型表（layer_kind / count_kind）。
//
// 错误返回（contracts.md「错误带对象定位」）：Qwen4expPlanStatus{code, stage,
// object, task="g01.layerplan", message}；缺张量/多余/形状/字节数错误的
// message 里带层号与张量全名（object = 张量全名；层号也在 message 里）。
#ifndef ENGINE_QWEN4EXP_PLAN_HPP
#define ENGINE_QWEN4EXP_PLAN_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

enum class Qwen4expPlanCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,       // 参数非法（空路径 / 空 JSON）
    IoError,               // spec.json 读失败
    ParseError,            // JSON 语法/结构非法（含 spec_version != 1）
    MissingField,          // kv 或 qwen4exp 段必需字段缺失/非法
    UnsupportedArchitecture,  // architecture != "qwen4exp"
    LayerConfig,           // 层型数组非法（长度/组合）
    TensorMissing,         // 缺必需张量（message 带层号 + 张量名）
    TensorExtra,           // 层内或全局多余/未知张量（message 带层号 + 张量名）
    TensorShape,           // dims 与语义表不符（message 带层号 + 张量名 + 期望/实际）
    TensorBytes,           // nbytes 与 GGML 块口径不符 / shard 不在分片表
    // ---- VC01 专家索引附注（EIA v1）导入期校验码（validator.py 的 EIA_*）----
    ExpertIndexMismatch,   // EIA_SPEC_MISMATCH：model_fingerprint 与 spec 不符
    ExpertIndexShard,      // EIA_SHARD_MISMATCH：附表 shards/头部事实与 spec 不符
    ExpertIndexAlignment,  // EIA_BAD_ALIGNMENT：分片 alignment > 2^20
    ExpertIndexGeometry,   // EIA_BAD_GEOMETRY：几何非法（moe_layers/row_count 等）
    ExpertIndexTensor,     // EIA_BAD_TENSOR：段张量/轴序/界 非法
    ExpertIndexRange,      // EIA_OUT_OF_RANGE：段界/张量界超分片大小
    ExpertIndexOverlap,    // EIA_OVERLAP：段间/跨张量区间重叠
    ExpertIndexRow,        // EIA_DUPLICATE_ROW：行数/行序/重复行不符
    ExpertIndexLimit,      // EIA_KERNEL_LIMIT：n/rows/length/n_embd/n_ff_exp 超上限
    ExpertIndexChecksum,   // EIA_BAD_TYPE：checksum 非 64 位小写 hex / align_rem 不符
    ExpertIndexUnknown,    // EIA_UNKNOWN_VERSION/LAYOUT/CHECKSUM_ALGO/FIELD：标签/字段未知
};

// 专家索引导出表（Expert Index Appendix，EIA v1）附注在 spec 上的标注。
// VC01（VB04.spec 契约）：导入期从 spec 的 ``expert_index`` 段读出并校验
// （版本必须 == K_EXPERT_INDEX_VERSION、字段闭集合法），随层描述表一并挂在
// Qwen4expPlan 上，供下游（VC02 compile 混合编译分支等）消费。
// 运行时地址权威仍是 spec 张量表的 offset/nbytes 与本表自算的段长/地址，本表
// 只作附注（不替代任何既有字段的读取与校验）。
struct Qwen4expExpertIndexAnnotation {
    int expert_index_version = 0;  // == K_EXPERT_INDEX_VERSION（当前 1）
    std::string model_fingerprint;  // SHA-256(spec.json 字节) 的十六进制串
    std::string layout;             // 分片轴序（"gguf_shards_route_expert_last_v1"）
    std::string checksum_algorithm; // 段校验值算法（"sha256"）
    std::uint64_t page_size = 0;    // 页对齐（导入主机页大小）
    std::size_t shard_count = 0;    // 分片数（== hp.shards.size()）
    std::size_t segment_count = 0;  // 段总数（== row_count）
};

// 专家索引附表的版本常量（VC01.01 已冻结 expert_index_version=1，
// VB04.spec 报告 0899f8fc）。与 VC02 compile 混合编译分支的
// annotation_version 同版本线。
constexpr int K_EXPERT_INDEX_VERSION = 1;

// "OK" / "INVALID_ARGUMENT" / ...（稳定大写码名）。
const char* to_string(Qwen4expPlanCode code);

struct Qwen4expPlanStatus {
    Qwen4expPlanCode code = Qwen4expPlanCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task = "g01.layerplan";
    std::string message;

    bool ok() const { return code == Qwen4expPlanCode::Ok; }
};

enum class Qwen4expLayerKind : std::uint8_t {
    Ssm = 0,
    Ple = 1,
    Attn = 2,
};

// "SSM" / "PLE" / "ATTN"。
const char* to_string(Qwen4expLayerKind kind);

enum class Qwen4expTensorCategory : std::uint8_t {
    Global = 0,
    Hc = 1,
    Moe = 2,
    Ssm = 3,
    Attn = 4,
    Indexer = 5,
    Ple = 6,
};

// "global" / "hc" / "moe" / "ssm" / "attn" / "indexer" / "ple"。
const char* to_string(Qwen4expTensorCategory category);

// 一个张量条目（spec 一条 + 槽位/类别 + 归一到分片的索引）。
struct Qwen4expTensor {
    std::string name;       // GGUF 张量全名（如 blk.0.attn_qkv_gate.weight）
    std::string slot;       // 槽位键（如 "attn_qkv_gate"；全局张量 = 全名）
    Qwen4expTensorCategory category = Qwen4expTensorCategory::Global;
    std::vector<std::uint64_t> dims;  // ne[0..n-1]（GGUF 顺序）
    std::string dtype;      // GGML 类型名（如 "Q8_0"）
    std::int32_t type_id = -1;
    std::uint64_t offset = 0;   // 在分片文件内的字节偏移
    std::uint64_t nbytes = 0;   // 张量数据字节数（GGML 块口径）
    std::string shard;          // 分片文件名
    std::uint32_t shard_index = 0;  // 在 spec.shards 里的下标
};

struct Qwen4expShard {
    std::string name;
    std::uint64_t bytes = 0;
    std::string sha256;
    // 分片头部事实（VC01 附注 C3 校验用；spec.shards 元素的可选键）。
    std::uint64_t header_end = 0;
    std::uint64_t alignment = 0;  // 生效值（缺失/0/非整数 → 32，见 Python effective_alignment）
    std::uint64_t data_base = 0;  // = ceil(header_end/alignment)×alignment
};

struct Qwen4expLayerDesc {
    int index = 0;
    Qwen4expLayerKind kind = Qwen4expLayerKind::Ssm;
    // 张量次序：共有（HC 6 → MoE 8）→ 层型专属（SSM 7 / ATTN 10）→ PLE 额外 6。
    std::vector<Qwen4expTensor> tensors;

    // 按槽位键取（找不到返回 nullptr）。
    const Qwen4expTensor* find(std::string_view slot) const;
};

// 模型超参（全部来自 spec.json 的 kv + qwen4exp 段；持有派生维）。
struct Qwen4expHparams {
    std::string model_label;
    std::string architecture;
    int spec_version = 0;
    std::vector<Qwen4expShard> shards;

    // kv 子表
    int block_count = 0;
    int n_embd = 0;
    int context_length = 0;
    double rms_eps = 0.0;
    double rope_freq_base = 0.0;
    std::vector<int> rope_sections;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int value_length = 0;
    int eos_id = -1;
    bool add_bos = false;
    bool add_eos = false;

    // qwen4exp 段
    int hc = 0;                 // hyper_connection.count
    int hc_lr = 0;              // hyper_connection.low_rank
    int hc_dim = 0;             // hc × n_embd（派生）
    int hc_fused = 0;           // hc_lr + hc（派生）
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;
    int n_embd_per_layer = 0;   // embedding_length_per_layer_input（PLE head_dim）
    int ssm_d_conv = 0;
    int ssm_inner = 0;          // ssm.inner_size（value_dim）
    int ssm_state = 0;          // ssm.state_size（head_k_dim = head_v_dim）
    int ssm_dt_rank = 0;        // ssm.time_step_rank（num_v_heads）
    int ssm_group = 0;          // ssm.group_count（num_k_heads）
    int ssm_key_dim = 0;        // ssm_state × ssm_group（派生）
    int ssm_value_dim = 0;      // ssm_inner（派生）
    int ssm_conv_dim = 0;       // 2×key_dim + value_dim（派生）
    int ssm_qkv_gate_dim = 0;   // conv_dim + value_dim（派生）
    int indexer_head_count = 0;
    int indexer_key_length = 0;
    int indexer_top_k = 0;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_conv_kernel = 0;
    int ple_eos_token_id = 0;
    std::vector<int> ple_layers;
    std::vector<std::uint8_t> recurrent_layers;  // 0/1，长度 = block_count
    std::vector<int> compress_ratios;            // 长度 = block_count
    std::vector<long long> ple_layer_multipliers;
    std::vector<long long> ple_head_offsets;
    std::vector<long long> ple_head_vocab_sizes;
    std::uint64_t n_vocab = 0;   // 从 token_embd.weight 第二维取出（kv 无此键）
    std::uint64_t ple_rows = 0;  // 从 per_layer_token_embd.weight 第二维取出
};

class Qwen4expPlan {
public:
    // 读 spec.json 文件并校验；失败时 out 不被修改。
    static Qwen4expPlanStatus load(const std::string& spec_path,
                                   Qwen4expPlan& out);
    // 从 JSON 文本构造（测试/调用方内存里已有 spec 时用）；失败时 out 不变。
    static Qwen4expPlanStatus parse(const std::string& json_text,
                                    Qwen4expPlan& out);

    const Qwen4expHparams& hparams() const { return hp_; }
    int layer_count() const { return static_cast<int>(layers_.size()); }
    // 越界抛 std::out_of_range（调用方保证 0 <= il < layer_count()）。
    const Qwen4expLayerDesc& layer(int il) const;
    Qwen4expLayerKind layer_kind(int il) const;
    int count_kind(Qwen4expLayerKind kind) const;

    // 按名字取任意张量（全局或层内）；找不到返回 nullptr。
    const Qwen4expTensor* find_tensor(std::string_view name) const;
    // 按层号 + 槽位键取；层号越界返回 nullptr。
    const Qwen4expTensor* find_slot(int il, std::string_view slot) const;
    // 按名字取全局张量（非全局名返回 nullptr）。
    const Qwen4expTensor* find_global(std::string_view name) const;
    // 按类别取全部张量（次序：全局按槽位表；层内按层号 → 层内张量次序）。
    std::vector<const Qwen4expTensor*> tensors_by_category(
        Qwen4expTensorCategory category) const;

    const std::vector<Qwen4expLayerDesc>& layers() const { return layers_; }
    const std::vector<Qwen4expTensor>& globals() const { return globals_; }
    std::size_t tensor_count() const { return tensor_count_; }

    // expert_index 附注（VC01）：spec 带 expert_index 段且校验通过时非空，
    // 否则（无该段 / 版本未知 / 字段非法）为默认值（expert_index_version==0），
    // 表示本次加载未采集到附注——不视为错误（旧 spec 无此段照常加载）。
    bool has_expert_index_annotation() const {
        return expert_index_annotation_.expert_index_version == K_EXPERT_INDEX_VERSION;
    }
    const Qwen4expExpertIndexAnnotation& expert_index_annotation() const {
        return expert_index_annotation_;
    }

private:
    Qwen4expHparams hp_;
    std::vector<Qwen4expTensor> globals_;
    std::vector<Qwen4expLayerDesc> layers_;
    // 名字 → 指向 globals_ 或 layers_[i].tensors[j] 的条目。
    struct FlatRef {
        const Qwen4expTensor* tensor = nullptr;
    };
    std::vector<FlatRef> flat_;  // 与 name_index_ 平行；下标稳定（构造后不再改）
    std::size_t tensor_count_ = 0;
    std::vector<std::pair<std::string, std::size_t>> name_index_;  // 排序过，名 → flat_ 下标
    Qwen4expExpertIndexAnnotation expert_index_annotation_;

    friend struct Qwen4expPlanBuilder;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_PLAN_HPP
