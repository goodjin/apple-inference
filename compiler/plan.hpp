// compiler/plan.hpp —— F 阶段版本化 Plan 的序列化 / 反序列化 / 校验 / 键 /
// 原子发布（卡 F03.plan.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §4（Plan：§4.2 文件头、§4.3
// 键组成、§4.4 原子发布、§4.5 内容、§4.6 独立校验、§4.7 退出码）、§1.3
// （compile 命令）、§11.1 F03 行、§16 代表性路径。
//
// 本模块纯 C++20，不依赖 runtime/（device_key 由调用方传入；SHA-256 用系统
// CommonCrypto 的 CC_SHA256，全卡同一份实现）。
//
// ---------------------------------------------------------------------------
// 文件格式（主管裁定，v1）：固定 256 字节二进制文件头 + JSON payload 文本
// ---------------------------------------------------------------------------
// 文件 = header[256] || payload（UTF-8 JSON 文本）。头字节布局（小端）：
//   [0..8)    ASCII "APPLPLAN"
//   [8..12)   u32 version      = 1
//   [12..16)  u32 header_len   = 256
//   [16..80)  64 字节 ASCII 小写 hex：payload_sha256 = SHA-256(payload 字节)
//   [80..144) 64 字节 ASCII 小写 hex：model_sha256（模型指纹；口径见 §4.3 与
//             下方「模型指纹」说明——本卡按找茬 B-2 纳入 spec KV 段，按偏离②
//             说明与 §4.3 文字的差异）
//   [144..208)64 字节 ASCII 小写 hex：plan_sha256
//   [208..256)全 0 填充
// plan_sha256 = SHA-256(header 中 plan_sha256 字段置零后的 256 字节 || payload)。
//
// 加载校验顺序（§4.2）：
//   magic → version → payload_sha256 → plan_sha256 → model_sha256（对期望值）
// 错误码：PLAN_BAD_MAGIC / PLAN_UNKNOWN_VERSION / PLAN_CORRUPTED /
// PLAN_MODEL_MISMATCH，均映射进程退出码 3（§4.7「模型被拒」）。
//
// payload JSON（字段顺序固定，写出确定性）：
//   {
//     "plan_version": 1,
//     "phase": "prefill" | "decode",
//     "model_label": "...",
//     "architecture": "qwen3",
//     "model_sha256": "<64 hex>",
//     "tokenizer": {"eos_id": <int> | null},
//     "layout": {"alignment": 4096, "reuse": true, "slot_count": 5,
//                "scratch_bytes": ..., "state_bytes": ...},
//     "ops": [ {"id","kind","inputs":[ref...],"outputs":[ref...],
//               "states":[ref...],"params":{...}} ],
//     "buffers": [ {"name","role","dtype","shape","bytes","slot_bytes",
//                   "offset","slot","guard","members"} ],
//     "kernels": [ {"op_id","kernel_name","source_hash","fallbacks"} ]
//   }
// - ops：F01 IR 的拓扑序展开；每个 TensorRef 序列化为
//   {"name","role","dtype","shape","buffer_slot"}。Scratch 张量的 buffer_slot
//   由 F02 planner 的槽位分配填入（>=0）；State（KV）与 Input 保持 -1
//   （kv_state 是 Session 资源，不是 Plan 缓冲槽，见设计 §6.2 N7）。
// - buffers：Plan 的全部缓冲分配。Scratch 槽位每条一项（name="scratch.<i>"，
//   role="Scratch"，guard=true，members=该槽成员张量名）；State（KV）每个
//   张量一项（role="State"，guard=false，slot=-1）。buffer_count = 表长
//   （小模型 = 5 个 Scratch 槽 + 28 个 KV 状态 = 33）。
// - kernels：每个用量化权重的 Op 一项。weight_type="Q4_1" 的 Gemm/Gemv 分别
//   选 gemm_q4_1 / gemv_q4_1（回退 gemm_f32 / gemv_f32）；EmbeddingLookup 是
//   CPU gather（kernel_name="cpu_embedding_gather"，无 GPU 内核，设计 §1.4
//   N2）；F32 权重选 gemm_f32 / gemv_f32。source_hash 在 F03 编译层记 null：
//   compiler 不依赖 runtime、拿不到 MSL 源码，由 F06 在 open 时按
//   rt::PipelineCache 的实际源码哈希解析（§4.5 的 source_hash 语义在
//   open 阶段补齐，不改变本字段的 schema）。
//
// ---------------------------------------------------------------------------
// 模型指纹 model_sha256（§4.3；找茬 B-1/B-2 与主管裁定 偏离②）
// ---------------------------------------------------------------------------
// 由 compiler/fingerprint.cpp 计算（见 fingerprint.hpp 文件头注释）：
//   SHA-256("APPLMODEL2" || spec shards(name,bytes,sha256) ||
//           spec KV 段（architecture、block_count、embedding_length、
//           feed_forward_length、head_count、head_count_kv、head_dim、
//           value_length、context_length、rms_eps、rope_freq_base、
//           rope_sections、eos_id/add_bos/add_eos）||
//           GGUF 头(version,n_tensors,n_kv) || 张量目录(name,dims,type_id,offset))
// 与设计 §4.3 文字（「分片文件名 + 字节数 + 张量目录条目序列」）的差异与理由：
//   1. 不哈希张量数据字节（避免 191MB 全读）；分片完整性由 compile 对分片文件
//      实际算 SHA-256 并与 spec.shards[].sha256 比对保证（B-1），指纹里的分片
//      sha256 因此可信；
//   2. 额外纳入 spec KV 段（B-2）：KV 影响构图/执行（context_length、rms_eps、
//      rope_freq_base、eos_id 等），KV 变则 model_sha256 变 → plan_key 变，
//      不会复用旧 Plan；
//   3. 目录来自 GGUF 文件本身（不是 spec 文本）；compile 另做 spec↔GGUF 一致性
//      校验（B-1：tensor_count/名字/dims/type_id/offset/nbytes/层张量名），
//      不一致退出 3、不出 Plan。
//
// ---------------------------------------------------------------------------
// 键（§4.3）
// ---------------------------------------------------------------------------
// plan_key = SHA256(model_sha256 || device_key || "q4_1" || phase || "[1,40960]")
// 字符串直接拼接（无分隔符、无长度前缀，顺序与内容逐字固定）：
//   model_sha256 = 64 位小写 hex；device_key 来自 rt::Device::deviceKey()
//   （测试可注入假值）；"q4_1" = 当前唯一支持的权重精度；phase ∈
//   {"prefill","decode"}；"[1,40960]" = 输入长度区间（F 阶段唯一一档）。
// 有界性（评审 N4）：当前各成分有界——model_sha256 固定 64 hex、precision 固定
// "q4_1"、phase 是等长且互不为子串的两个定长串（"prefill"/"decode"）、bucket
// 固定 "[1,40960]"，故无分隔符拼接在现配置下不可构造碰撞；**未来若新增/变长
// 任一成分（如 phase 增多、precision 变长、bucket 按 T 分档），必须改为长度
// 前缀或不可出现在成分里的分隔符**。
//
// ---------------------------------------------------------------------------
// 原子发布（§4.4）
// ---------------------------------------------------------------------------
//   目标已存在且校验通过 → 跳过（「先到先得」，不重写）；校验失败才重写。
//   写 <target>.tmp.<pid> → fsync → rename 到目标；任何一步失败删临时文件，
//   不留下半写正式文件。启动时由 cleanup_stale_temps() 清理遗留
//   *.plan.tmp.<digits> 文件。
#ifndef COMPILER_PLAN_HPP
#define COMPILER_PLAN_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "ir.hpp"
#include "planner.hpp"

namespace compiler {
namespace plan {

// ---------------------------------------------------------------------------
// SHA-256（全卡唯一实现：系统 CommonCrypto CC_SHA256 → 64 位小写 hex）
// ---------------------------------------------------------------------------
std::string sha256_hex(const void* data, std::size_t size);
std::string sha256_hex(std::string_view data);

// ---------------------------------------------------------------------------
// 文件头常量与结构
// ---------------------------------------------------------------------------
constexpr std::uint32_t kPlanVersion = 1;
constexpr std::uint32_t kHeaderBytes = 256;
// ASCII "APPLPLAN"（8 字节）。
inline constexpr char kMagic[8] = {'A', 'P', 'P', 'L', 'P', 'L', 'A', 'N'};
// 文件头里各字段的字节区间（[begin, end)）。
constexpr std::size_t kOffMagic = 0;
constexpr std::size_t kOffVersion = 8;
constexpr std::size_t kOffHeaderLen = 12;
constexpr std::size_t kOffPayloadSha = 16;
constexpr std::size_t kOffModelSha = 80;
constexpr std::size_t kOffPlanSha = 144;
constexpr std::size_t kOffPadding = 208;

struct Header {
    std::uint32_t version = kPlanVersion;
    std::uint32_t headerLen = kHeaderBytes;
    std::string payloadSha256;  // 64 位小写 hex
    std::string modelSha256;    // 64 位小写 hex
    std::string planSha256;     // 64 位小写 hex
};

// ---------------------------------------------------------------------------
// 错误
// ---------------------------------------------------------------------------
enum class Code : std::uint8_t {
    Ok,
    BadMagic,         // PLAN_BAD_MAGIC
    UnknownVersion,   // PLAN_UNKNOWN_VERSION
    Corrupted,        // PLAN_CORRUPTED
    ModelMismatch,    // PLAN_MODEL_MISMATCH
    InvalidArgument,  // 调用方误用（空指针 / 非法输入字段）
    IoError,          // 文件读/写/fsync/rename 失败
};

const char* to_string(Code code);

struct Status {
    Code code = Code::Ok;
    std::string object;   // 出错对象（路径或字段名）
    std::string message;  // 诊断文本
    bool ok() const { return code == Code::Ok; }
};

// ---------------------------------------------------------------------------
// Plan 文档（内存表示）
// ---------------------------------------------------------------------------

// buffers 表的一项（见文件头注释）。
struct BufferEntry {
    std::string name;                 // "scratch.0" / "kv.layer.0"
    std::string role;                 // "Scratch" / "State"
    std::string dtype;                // "F32"
    std::vector<std::int64_t> shape;  // Scratch 槽 = [bytes/4]；State = KV 形状
    std::uint64_t bytes = 0;          // 原始字节数（State）或槽位容量（Scratch）
    std::uint64_t slotBytes = 0;      // 对齐后大小
    std::uint64_t offset = 0;         // 在所属区（Scratch 区 / State 区）的偏移
    std::int32_t slot = -1;           // Scratch 槽下标；State = -1
    bool guard = false;               // Scratch 槽在 debug build 加 sentinel
    std::vector<std::string> members; // Scratch 槽的成员张量名
};

// kernels 表的一项（见文件头注释）。
struct KernelEntry {
    std::string opId;
    std::string kernelName;
    std::string sourceHash;  // F03 记空串 → payload 写 null
    std::vector<std::string> fallbacks;
};

struct PlanDocument {
    std::uint32_t planVersion = kPlanVersion;
    std::string phase;  // "prefill" / "decode"
    std::string modelLabel;
    std::string architecture;
    std::string modelSha256;
    bool hasEosId = false;
    std::int64_t eosId = -1;
    std::uint64_t alignment = 0;
    bool reuse = true;
    std::int32_t slotCount = 0;
    std::uint64_t scratchBytes = 0;
    std::uint64_t stateBytes = 0;
    std::vector<ir::Op> ops;
    std::vector<BufferEntry> buffers;
    std::vector<KernelEntry> kernels;
};

// 从 F01 的 IR（拓扑序）+ F02 的布局构建 Plan 文档：
//   - 用布局的 scratch 分配给每个 Scratch TensorRef 填 buffer_slot；
//   - buffers = Scratch 槽位（guard=true）+ State（KV）条目；
//   - kernels = 每个用量化权重 / 投影的 Op 一项（见文件头注释）；
//   - tokenizer.eos_id 由调用方从 spec.json 传入（hasEosId=false → null）。
PlanDocument make_document(const ir::Ir& ir, const planner::Plan& layout,
                           ir::Phase phase, const std::string& modelSha256,
                           bool hasEosId, std::int64_t eosId);

// 序列化为文件字节（header + payload）。doc 字段非法（phase 非 prefill/decode、
// model_sha256 不是 64 位 hex 等）返回 InvalidArgument。
Status serialize(const PlanDocument& doc, std::string* outBytes);

// 反序列化并独立校验（文件头 → JSON → 字段/布局/op 语义自洽）。
//   - 文件头校验顺序按 §4.2：magic → version → payload_sha256 → plan_sha256
//     → model_sha256（expectedModelSha256 非空时比对）；
//   - payload 校验：plan_version=1、phase 合法、payload.model_sha256 与头一致、
//     eos_id 为 null 或非负整数、shape/rope_sections 无负值；
//   - ops 语义校验（找茬 N-4）：必填字段与类型、kind 在已知枚举内、id 唯一、
//     inputs/outputs/states 引用的 Scratch buffer_slot 存在且非 Scratch 为 -1、
//     按 kind 的基本参数合法性（Gemm/Gemv n_in/n_out>0 与已知 weight_type；
//     RmsNorm eps>0；RoPE freq_base>0 与 rope_sections 自洽；Attention
//     n_heads/n_kv_heads/head_dim/scale 合法；SwiGLU n_ff/chunk 自洽；
//     Residual 2 入 1 出；EmbeddingLookup n_in>0）；
//   - buffers 与 layout 数字一致（Scratch 槽数/字节和、State 字节和、偏移
//     对齐、slot_count 先做上界检查再分配）；Scratch 槽 members 的并集必须
//     恰好等于各 op 的 Scratch 输出张量名集合（无重复/遗漏，找茬 N-1）；
//   - kernels 的 op_id 都在 ops 里；任一不自洽 → Corrupted。
Status deserialize(std::string_view bytes, PlanDocument* out,
                   const std::string& expectedModelSha256 = {});

// 读文件并反序列化（读失败 → IoError）。
Status load_file(const std::string& path, PlanDocument* out,
                 const std::string& expectedModelSha256 = {});

// 缓存键（§4.3，拼接方式见文件头注释）。phase 必须是 "prefill" 或 "decode"，
// modelSha256 必须 64 位 hex；不合法返回空串。
std::string plan_key(const std::string& modelSha256, const std::string& deviceKey,
                     const std::string& phase,
                     const std::string& sizeBucket = "[1,40960]");

// 原子发布的结果。
struct PublishResult {
    Code code = Code::Ok;
    bool wrote = false;  // true = 写入或替换了目标；false = 已存在且校验通过（跳过）
    std::string targetPath;
    std::string message;
    bool ok() const { return code == Code::Ok; }
};

// 原子发布（§4.4）：
//   1. 目标已存在且 load_file 校验通过（且 model_sha256 匹配）→ 删临时/不写，
//      返回 wrote=false（先到先得）；
//   2. 否则写 <target>.tmp.<pid> → fsync → rename 到目标 → fsync 父目录
//      （N-3：让 rename 的目录项落盘；平台不支持目录 fsync 时忽略该步）；
//      失败删临时文件。目标存在但校验失败（半写/被篡改）→ 原子替换为新内容。
PublishResult publish_atomic(const std::string& dir, const std::string& fileName,
                             const std::string& bytes,
                             const std::string& expectedModelSha256);

// 清理 dir 下遗留的 "*.plan.tmp.<pid>" 文件（名字含 ".plan.tmp." 且最后一段
// 全为数字）。防误删（找茬 N-2）：只删①本进程 pid 的 tmp，或②mtime 早于
// 1 小时（年龄阈值 kStaleTempAgeSeconds）的其它 pid tmp；其它进程新写的
// tmp 保留。返回删除的个数；目录不存在或不可读返回 0。
constexpr std::int64_t kStaleTempAgeSeconds = 3600;
std::size_t cleanup_stale_temps(const std::string& dir);

}  // namespace plan
}  // namespace compiler

#endif  // COMPILER_PLAN_HPP
