// compiler/fingerprint.hpp —— 模型指纹 model_sha256（卡 F03.plan.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §4.3（键组成：model_sha256
// = SHA-256(分片文件名 + 字节数 + 张量目录条目的 (name, dims, type_id, offset)
// 序列)，不哈希张量字节，避免 191MB 全读）、§1.3（compile 输入）。
//
// 计算范围：
//   1. spec.json 的 shards（顺序即 spec 顺序）：name、bytes、sha256（分片文件
//      整体 SHA-256，由 spec 导出器算好，compile 不重读分片内容）；
//   2. 模型 GGUF 文件头与张量目录（C++ 用 std::ifstream 顺序读）：
//      magic("GGUF")、version、n_tensors、n_kv，以及每条张量目录项的
//      name、dims、type_id、offset。
// 序列化格式固定（domain tag "APPLMODEL1"，整数小端，字符串 = u64 长度 + 字节）：
//   "APPLMODEL1"
//   for each shard:  u64 len(name) name  u64 bytes  u64 len(sha256) sha256
//   "GGUF"  u32 version  u64 n_tensors  u64 n_kv
//   for each tensor: u64 len(name) name  u32 n_dims  u64 dims[n_dims]
//                    u32 type_id  u64 offset
// 结果 = SHA-256(上述字节) 的 64 位小写 hex（SHA-256 实现复用 plan::sha256_hex，
// 全卡同一份 CommonCrypto 实现）。
//
// 本模块纯 C++20，不依赖 runtime/。只支持单文件 GGUF（F 阶段小模型是单文件；
// 分片模型的多文件目录读取留待后续，遇到非普通文件路径返回 BadGguf/IoError）。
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

// 计算 model_sha256（见文件头注释）。成功时 *outSha256 = 64 位小写 hex。
Status compute_model_sha256(const std::string& ggufPath,
                            const std::vector<ShardInfo>& shards,
                            std::string* outSha256);

}  // namespace fingerprint
}  // namespace compiler

#endif  // COMPILER_FINGERPRINT_HPP
