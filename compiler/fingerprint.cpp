// compiler/fingerprint.cpp —— 模型指纹与 GGUF 目录读取实现（卡 F03.plan.01）。
#include "fingerprint.hpp"

#include "plan.hpp"  // sha256_hex（全卡唯一 SHA-256 实现）

#include <CommonCrypto/CommonDigest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace compiler {
namespace fingerprint {

namespace {

constexpr std::uint64_t kMaxStringBytes = 4ull * 1024 * 1024;     // 4 MiB
constexpr std::uint64_t kMaxArrayElements = 50000000ull;          // 5000 万元素
constexpr std::uint64_t kMaxArrayBytes = 512ull * 1024 * 1024;    // 512 MiB
constexpr std::uint32_t kMaxNDims = 8;
constexpr std::uint64_t kMaxCount = 1000000;  // n_tensors / n_kv 合理上限
constexpr std::uint32_t kGgufVersion = 3;
constexpr std::uint64_t kHashChunk = 1ull << 20;  // 1 MiB

Status make_status(Code code, std::string object, std::string message) {
    Status s;
    s.code = code;
    s.object = std::move(object);
    s.message = std::move(message);
    return s;
}

// 顺序只读游标：所有读取都检查文件剩余字节，不越过文件末尾。
class Reader {
  public:
    explicit Reader(const std::string& path) : in_(path, std::ios::binary) {
        std::error_code ec;
        size_ = std::filesystem::file_size(path, ec);
        ok_ = static_cast<bool>(in_) && !ec;
    }

    bool ok() const { return ok_; }
    std::uint64_t size() const { return size_; }

    bool read_bytes(void* dst, std::uint64_t n) {
        if (!ok_ || n > size_ - pos_) return false;
        if (n > 0) {
            in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
            if (!in_ || static_cast<std::uint64_t>(in_.gcount()) != n) return false;
        }
        pos_ += n;
        return true;
    }

    bool skip(std::uint64_t n) {
        if (!ok_ || n > size_ - pos_) return false;
        in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        if (!in_) return false;
        pos_ += n;
        return true;
    }

    bool u32(std::uint32_t* out) {
        unsigned char b[4];
        if (!read_bytes(b, 4)) return false;
        *out = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8) |
               (static_cast<std::uint32_t>(b[2]) << 16) | (static_cast<std::uint32_t>(b[3]) << 24);
        return true;
    }

    bool u64(std::uint64_t* out) {
        unsigned char b[8];
        if (!read_bytes(b, 8)) return false;
        std::uint64_t v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | b[i];
        *out = v;
        return true;
    }

    bool read_string(std::string* out) {
        std::uint64_t n = 0;
        if (!u64(&n)) return false;
        if (n > kMaxStringBytes) return false;
        out->assign(static_cast<std::size_t>(n), '\0');
        return read_bytes(out->data(), n);
    }

  private:
    std::ifstream in_;
    std::uint64_t size_ = 0;
    std::uint64_t pos_ = 0;
    bool ok_ = false;
};

// 跳过一条 KV 值（vtype 见 GGUF：0..12）。
bool skip_value(Reader* r, std::uint32_t vtype, int depth) {
    if (depth > 4) return false;
    switch (vtype) {
        case 0: case 1: case 7: return r->skip(1);
        case 2: case 3: return r->skip(2);
        case 4: case 5: case 6: return r->skip(4);
        case 10: case 11: case 12: return r->skip(8);
        case 8: {
            std::string tmp;
            return r->read_string(&tmp);
        }
        case 9: {
            std::uint32_t et = 0;
            std::uint64_t count = 0;
            if (!r->u32(&et)) return false;
            if (!r->u64(&count)) return false;
            if (et > 12 || count > kMaxArrayElements) return false;
            if (et == 8) {
                std::uint64_t budget = 0;
                for (std::uint64_t i = 0; i < count; ++i) {
                    std::uint64_t n = 0;
                    if (!r->u64(&n)) return false;
                    if (n > kMaxStringBytes) return false;
                    budget += 8 + n;
                    if (budget > kMaxArrayBytes) return false;
                    if (!r->skip(n)) return false;
                }
                return true;
            }
            if (et == 9) {
                for (std::uint64_t i = 0; i < count; ++i) {
                    if (!skip_value(r, 9, depth + 1)) return false;
                }
                return true;
            }
            std::uint64_t elem_size = 0;
            switch (et) {
                case 0: case 1: case 7: elem_size = 1; break;
                case 2: case 3: elem_size = 2; break;
                case 4: case 5: case 6: elem_size = 4; break;
                case 10: case 11: case 12: elem_size = 8; break;
                default: return false;
            }
            if (count > kMaxArrayBytes / elem_size) return false;
            return r->skip(count * elem_size);
        }
        default: return false;
    }
}

void append_u32(std::string* buf, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) buf->push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}

void append_u64(std::string* buf, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) buf->push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}

void append_i64(std::string* buf, std::int64_t v) {
    append_u64(buf, static_cast<std::uint64_t>(v));
}

void append_double(std::string* buf, double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(buf, bits);
}

void append_string(std::string* buf, const std::string& s) {
    append_u64(buf, static_cast<std::uint64_t>(s.size()));
    buf->append(s);
}

}  // namespace

const char* to_string(Code code) {
    switch (code) {
        case Code::Ok: return "OK";
        case Code::IoError: return "FINGERPRINT_IO_ERROR";
        case Code::BadGguf: return "FINGERPRINT_BAD_GGUF";
    }
    return "FINGERPRINT_UNKNOWN";
}

Status read_gguf_info(const std::string& ggufPath, GgufInfo* out) {
    if (out == nullptr) return make_status(Code::IoError, "out", "输出指针为空");
    *out = GgufInfo{};
    std::error_code ec;
    if (!std::filesystem::is_regular_file(ggufPath, ec) || ec) {
        return make_status(Code::IoError, ggufPath, "模型路径不是可读的普通文件");
    }
    Reader r(ggufPath);
    if (!r.ok()) return make_status(Code::IoError, ggufPath, "无法打开模型文件");
    out->fileSize = r.size();

    char magic[4] = {0, 0, 0, 0};
    if (!r.read_bytes(magic, 4) || magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' ||
        magic[3] != 'F') {
        return make_status(Code::BadGguf, ggufPath, "模型文件 magic 不是 GGUF");
    }
    if (!r.u32(&out->version)) {
        return make_status(Code::BadGguf, ggufPath, "模型文件头被截断（version）");
    }
    if (out->version != kGgufVersion) {
        return make_status(Code::BadGguf, ggufPath,
                           "不支持的 GGUF 版本 " + std::to_string(out->version));
    }
    if (!r.u64(&out->nTensors) || !r.u64(&out->nKv)) {
        return make_status(Code::BadGguf, ggufPath, "模型文件头被截断（计数）");
    }
    if (out->nTensors > kMaxCount || out->nKv > kMaxCount) {
        return make_status(Code::BadGguf, ggufPath, "张量数或 KV 数超过上限");
    }

    for (std::uint64_t i = 0; i < out->nKv; ++i) {
        std::string key;
        if (!r.read_string(&key)) {
            return make_status(Code::BadGguf, ggufPath,
                               "KV 键读取失败（第 " + std::to_string(i) + " 条）");
        }
        std::uint32_t vtype = 0;
        if (!r.u32(&vtype) || vtype > 12) {
            return make_status(Code::BadGguf, ggufPath, "KV 类型码非法（键 " + key + "）");
        }
        if (!skip_value(&r, vtype, 0)) {
            return make_status(Code::BadGguf, ggufPath, "KV 值读取失败（键 " + key + "）");
        }
    }

    out->tensors.reserve(static_cast<std::size_t>(out->nTensors));
    for (std::uint64_t i = 0; i < out->nTensors; ++i) {
        TensorEntry entry;
        if (!r.read_string(&entry.name)) {
            return make_status(Code::BadGguf, ggufPath,
                               "张量目录读取失败（第 " + std::to_string(i) + " 条 name）");
        }
        if (entry.name.empty()) {
            return make_status(Code::BadGguf, ggufPath, "张量目录含空名字");
        }
        std::uint32_t n_dims = 0;
        if (!r.u32(&n_dims)) {
            return make_status(Code::BadGguf, ggufPath, "张量 " + entry.name + " 缺 n_dims");
        }
        if (n_dims > kMaxNDims) {
            return make_status(Code::BadGguf, ggufPath,
                               "张量 " + entry.name + " 的维度数超过 8");
        }
        entry.dims.reserve(n_dims);
        for (std::uint32_t d = 0; d < n_dims; ++d) {
            std::uint64_t dim = 0;
            if (!r.u64(&dim)) {
                return make_status(Code::BadGguf, ggufPath,
                                   "张量 " + entry.name + " 的 dims 被截断");
            }
            entry.dims.push_back(dim);
        }
        if (!r.u32(&entry.typeId) || !r.u64(&entry.offset)) {
            return make_status(Code::BadGguf, ggufPath,
                               "张量 " + entry.name + " 的 type/offset 被截断");
        }
        out->tensors.push_back(std::move(entry));
    }
    return Status{};
}

Status compute_model_sha256(const GgufInfo& info, const SpecFingerprint& spec,
                            std::string* outSha256) {
    if (outSha256 == nullptr) return make_status(Code::IoError, "out", "输出指针为空");
    std::string buf;
    buf.append("APPLMODEL2", 10);
    for (const ShardInfo& shard : spec.shards) {
        append_string(&buf, shard.name);
        append_u64(&buf, shard.bytes);
        append_string(&buf, shard.sha256);
    }
    append_string(&buf, spec.architecture);
    append_i64(&buf, spec.blockCount);
    append_i64(&buf, spec.embeddingLength);
    append_i64(&buf, spec.feedForwardLength);
    append_i64(&buf, spec.headCount);
    append_i64(&buf, spec.headCountKv);
    append_i64(&buf, spec.headDim);
    append_i64(&buf, spec.valueLength);
    append_i64(&buf, spec.contextLength);
    append_double(&buf, spec.rmsEps);
    append_double(&buf, spec.ropeFreqBase);
    append_u32(&buf, static_cast<std::uint32_t>(spec.ropeSections.size()));
    for (std::int32_t s : spec.ropeSections) {
        append_u32(&buf, static_cast<std::uint32_t>(s));
    }
    buf.push_back(spec.hasEosId ? '\x01' : '\x00');
    append_i64(&buf, spec.eosId);
    buf.push_back(spec.addBos ? '\x01' : '\x00');
    buf.push_back(spec.addEos ? '\x01' : '\x00');

    buf.append("GGUF", 4);
    append_u32(&buf, info.version);
    append_u64(&buf, info.nTensors);
    append_u64(&buf, info.nKv);
    for (const TensorEntry& t : info.tensors) {
        append_string(&buf, t.name);
        append_u32(&buf, static_cast<std::uint32_t>(t.dims.size()));
        for (std::uint64_t d : t.dims) append_u64(&buf, d);
        append_u32(&buf, t.typeId);
        append_u64(&buf, t.offset);
    }
    *outSha256 = plan::sha256_hex(buf);
    return Status{};
}

Status file_sha256(const std::string& path, std::string* outHex) {
    if (outHex == nullptr) return make_status(Code::IoError, "out", "输出指针为空");
    std::ifstream in(path, std::ios::binary);
    if (!in) return make_status(Code::IoError, path, "无法打开分片文件: " + path);
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    std::vector<char> chunk(static_cast<std::size_t>(kHashChunk));
    while (in) {
        in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            CC_SHA256_Update(&ctx, chunk.data(), static_cast<CC_LONG>(got));
        }
    }
    if (in.bad()) return make_status(Code::IoError, path, "读取分片文件失败: " + path);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(2 * CC_SHA256_DIGEST_LENGTH);
    for (unsigned char byte : digest) {
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0x0F]);
    }
    *outHex = std::move(out);
    return Status{};
}

bool ggml_type_id_from_name(const std::string& name, std::uint32_t* outId) {
    static const char* const kNames[] = {
        "F32",     "F16",     "Q4_0",    "Q4_1",    "Q4_2",    "Q4_3",    "Q5_0",    "Q5_1",
        "Q8_0",    "Q8_1",    "Q2_K",    "Q3_K",    "Q4_K",    "Q5_K",    "Q6_K",    "Q8_K",
        "IQ2_XXS", "IQ2_XS",  "IQ3_XXS", "IQ1_S",   "IQ4_NL",  "IQ3_S",   "IQ2_S",   "IQ4_XS",
        "I8",      "I16",     "I32",     "I64",     "F64",     "IQ1_M",   "BF16",
    };
    for (std::uint32_t i = 0; i < sizeof(kNames) / sizeof(kNames[0]); ++i) {
        if (name == kNames[i]) {
            if (outId != nullptr) *outId = i;
            return true;
        }
    }
    return false;
}

bool ggml_type_id_valid(std::uint32_t typeId) { return typeId <= 30; }

bool ggml_type_nbytes(const std::vector<std::uint64_t>& dims, std::uint32_t typeId,
                      std::uint64_t* outNbytes) {
    struct Block {
        std::uint32_t blockSize;
        std::uint32_t typeSize;
    };
    Block block{};
    switch (typeId) {
        case 0: block = {1, 4}; break;      // F32
        case 1: block = {1, 2}; break;      // F16
        case 2: block = {32, 18}; break;    // Q4_0
        case 3: block = {32, 20}; break;    // Q4_1
        case 6: block = {32, 22}; break;    // Q5_0
        case 7: block = {32, 24}; break;    // Q5_1
        case 8: block = {32, 34}; break;    // Q8_0
        case 10: block = {256, 84}; break;  // Q2_K
        case 11: block = {256, 110}; break; // Q3_K
        case 12: block = {256, 144}; break; // Q4_K
        case 13: block = {256, 176}; break; // Q5_K
        case 14: block = {256, 210}; break; // Q6_K
        case 20: block = {32, 18}; break;   // IQ4_NL
        case 23: block = {256, 136}; break; // IQ4_XS
        case 24: block = {1, 1}; break;     // I8
        case 25: block = {1, 2}; break;     // I16
        case 26: block = {1, 4}; break;     // I32
        case 27: block = {1, 8}; break;     // I64
        case 28: block = {1, 8}; break;     // F64
        case 30: block = {1, 2}; break;     // BF16
        default: return false;
    }
    std::uint64_t numel = 1;
    for (std::uint64_t d : dims) {
        if (d != 0 && numel > std::numeric_limits<std::uint64_t>::max() / d) return false;
        numel *= d;
    }
    if (numel == 0) {
        if (outNbytes != nullptr) *outNbytes = 0;
        return true;
    }
    const std::uint64_t blocks = (numel + block.blockSize - 1) / block.blockSize;
    if (blocks > std::numeric_limits<std::uint64_t>::max() / block.typeSize) return false;
    if (outNbytes != nullptr) *outNbytes = blocks * block.typeSize;
    return true;
}

}  // namespace fingerprint
}  // namespace compiler
