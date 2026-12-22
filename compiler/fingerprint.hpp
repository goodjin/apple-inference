// compiler/fingerprint.hpp —— 模型指纹 model_sha256 与 GGUF 目录读取（卡 F03.plan.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §4.3（键组成）与 §1.3（compile
// 输入）；本卡按找茬 B-1/B-2 与主管裁定扩展（与 §4.3 文字的差异见下）。
//
// 职责：
//   1. read_gguf_info：只读 GGUF 文件头 + KV（跳过）+ 张量目录（name/dims/
//      type_id/offset），不读张量数据字节；供 compile 做 spec ↔ GGUF 一致性
//      校验（B-1）。
//   2. compute_model_sha256：模型指纹 = SHA-256(固定序列化)。与设计 §4.3
//      文字（「分片文件名 + 字节数 + 张量目录条目的 (name, dims, type_id,
//      offset) 序列」）的差异与理由（主管裁定 偏离② + B-2）：
//        - 指纹不含张量数据字节（避免 191MB 全读；分片完整性改由 compile
//          对分片文件实际算 SHA-256 并与 spec.shards[].sha256 比对来保证，
//          见 B-1）；
//        - 分片条目用 spec 的 (name, bytes, sha256)——sha256 已被 B-1 校验
//          与文件内容一致；
//        - 张量目录来自 GGUF 文件本身（name/dims/type_id/offset）；
//        - 额外纳入 spec KV 段（B-2：architecture、block_count、
//          embedding_length、feed_forward_length、head_count、head_count_kv、
//          head_dim、value_length、context_length、rms_eps、rope_freq_base、
//          rope_sections、tokenizer eos_id/add_bos/add_eos）——这些字段影响
//          构图/执行，KV 变则 model_sha256 变 → plan_key 变，缓存不误用。
//      序列化格式固定（domain tag "APPLMODEL2"，整数小端，double 按 IEEE-754
//      位模式写 u64，字符串 = u64 长度 + 字节）：
//        "APPLMODEL2"
//        for each shard: u64 len(name) name  u64 bytes  u64 len(sha256) sha256
//        u64 len(architecture) architecture
//        i64 block_count, embedding_length, feed_forward_length, head_count,
//            head_count_kv, head_dim, value_length, context_length
//        u64 rms_eps_bits, u64 rope_freq_base_bits
//        u32 rope_sections_count, i32 each
//        u8 has_eos_id, i64 eos_id, u8 add_bos, u8 add_eos
//        "GGUF"  u32 version  u64 n_tensors  u64 n_kv
//        for each tensor: u64 len(name) name  u32 n_dims  u64 dims[n_dims]
//                         u32 type_id  u64 offset
//   3. file_sha256：整文件流式 SHA-256（分片内容校验，B-1）。
//   4. GGML 类型表：名字 ↔ type_id、按 dims/type_id 算 nbytes（与
//      gguf/spec.py 的 GGML_TYPES / _BLOCK_TABLE 同口径，B-1 校验用）。
//
// 本模块纯 C++20，不依赖 runtime/。只支持单文件 GGUF（F 阶段小模型单文件）。
#ifndef COMPILER_FINGERPRINT_HPP
#define COMPILER_FINGERPRINT_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace compiler {
namespace fingerprint {

struct ShardInfo {
    std::string name;
    std::uint64_t bytes = 0;
    std::string sha256;
};

// spec.json 中影响构图/执行的字段（B-2 纳入指纹）。
struct SpecFingerprint {
    std::vector<ShardInfo> shards;
    std::string architecture;
    std::int64_t blockCount = 0;
    std::int64_t embeddingLength = 0;
    std::int64_t feedForwardLength = 0;
    std::int64_t headCount = 0;
    std::int64_t headCountKv = 0;
    std::int64_t headDim = 0;
    std::int64_t valueLength = 0;
    std::int64_t contextLength = 0;
    double rmsEps = 0.0;
    double ropeFreqBase = 0.0;
    std::vector<std::int32_t> ropeSections;
    bool hasEosId = false;
    std::int64_t eosId = -1;
    bool addBos = false;
    bool addEos = false;
};

// GGUF 张量目录条目（只读元数据）。
struct TensorEntry {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t typeId = 0;
    std::uint64_t offset = 0;
};

// GGUF 文件头 + 张量目录（不含 KV 值与张量数据）。
struct GgufInfo {
    std::uint32_t version = 0;
    std::uint64_t nTensors = 0;
    std::uint64_t nKv = 0;
    std::uint64_t fileSize = 0;
    std::vector<TensorEntry> tensors;
};

enum class Code : std::uint8_t {
    Ok,
    IoError,   // 文件打不开 / 读失败
    BadGguf,   // 不是合法 GGUF v3 头/目录（magic/版本/截断/字段越界）
};

const char* to_string(Code code);

struct Status {
    Code code = Code::Ok;
    std::string object;   // 出错对象（路径 / 字段名）
    std::string message;  // 诊断文本
    bool ok() const { return code == Code::Ok; }
};

// 读 GGUF 头 + 跳过 KV + 读张量目录。成功时 out 被填充。
Status read_gguf_info(const std::string& ggufPath, GgufInfo* out);

// 模型指纹（见文件头注释）。成功时 *outSha256 = 64 位小写 hex。
Status compute_model_sha256(const GgufInfo& info, const SpecFingerprint& spec,
                            std::string* outSha256);

// 整文件流式 SHA-256（1 MiB 块），输出 64 位小写 hex。
Status file_sha256(const std::string& path, std::string* outHex);

// GGML 类型名 → 枚举整数 id（F32=0、Q4_1=3、Q8_0=8、Q4_K=12、IQ4_NL=20、
// BF16=30 …，与 gguf/spec.py GGML_TYPES 同表）。未识别返回 false。
bool ggml_type_id_from_name(const std::string& name, std::uint32_t* outId);

// GGML type_id 是否在已知表内（0..30，与 GGML_TYPES 同表）。
bool ggml_type_id_valid(std::uint32_t typeId);

// 按 dims 与 type_id 算张量字节数（块大小/块字节数表与 gguf/spec.py
// _BLOCK_TABLE 同口径：Q4_1 = 32 元素/20 字节 = 0.625 B/元素；向上取整）。
// 类型不在字节数表内或乘积溢出返回 false。
bool ggml_type_nbytes(const std::vector<std::uint64_t>& dims, std::uint32_t typeId,
                      std::uint64_t* outNbytes);

}  // namespace fingerprint
}  // namespace compiler

#endif  // COMPILER_FINGERPRINT_HPP
