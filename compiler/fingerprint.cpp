// compiler/fingerprint.cpp —— 模型指纹 model_sha256 实现（卡 F03.plan.01）。
// 只读 GGUF 文件头 + KV（跳过）+ 张量目录，不读张量数据字节。
#include "fingerprint.hpp"

#include "plan.hpp"  // sha256_hex（全卡唯一 SHA-256 实现）

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace compiler {
namespace fingerprint {

namespace {

constexpr std::uint64_t kMaxStringBytes = 4ull * 1024 * 1024;          // 4 MiB
constexpr std::uint64_t kMaxArrayElements = 50000000ull;               // 5000 万元素
constexpr std::uint64_t kMaxArrayBytes = 512ull * 1024 * 1024;         // 512 MiB
constexpr std::uint32_t kMaxNDims = 8;
constexpr std::uint64_t kMaxCount = 1000000;  // n_tensors / n_kv 合理上限
constexpr std::uint32_t kGgufVersion = 3;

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
    std::uint64_t pos() const { return pos_; }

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

    bool read_string(std::string* out, std::uint64_t* consumed = nullptr) {
        std::uint64_t n = 0;
        if (!u64(&n)) return false;
        if (n > kMaxStringBytes) return false;
        out->assign(static_cast<std::size_t>(n), '\0');
        if (!read_bytes(out->data(), n)) return false;
        if (consumed != nullptr) *consumed = 8 + n;
        return true;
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
        case 8: {  // string
            std::string tmp;
            return r->read_string(&tmp);
        }
        case 9: {  // array
            std::uint32_t et = 0;
            std::uint64_t count = 0;
            if (!r->u32(&et)) return false;
            if (!r->u64(&count)) return false;
            if (et > 12 || count > kMaxArrayElements) return false;
            if (et == 8) {  // string 数组：逐个跳过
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
            if (et == 9) {  // 嵌套数组（GGUF 实际不出现；按深度限制处理）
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

struct TensorDirEntry {
    std::string name;
    std::uint32_t n_dims = 0;
    std::vector<std::uint64_t> dims;
    std::uint32_t type_id = 0;
    std::uint64_t offset = 0;
};

void append_u32(std::string* buf, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) buf->push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}

void append_u64(std::string* buf, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) buf->push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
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

Status compute_model_sha256(const std::string& ggufPath,
                            const std::vector<ShardInfo>& shards,
                            std::string* outSha256) {
    if (outSha256 == nullptr) {
        return make_status(Code::IoError, "out", "输出指针为空");
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(ggufPath, ec) || ec) {
        return make_status(Code::IoError, ggufPath, "模型路径不是可读的普通文件");
    }
    Reader r(ggufPath);
    if (!r.ok()) {
        return make_status(Code::IoError, ggufPath, "无法打开模型文件");
    }

    char magic[4] = {0, 0, 0, 0};
    std::uint32_t version = 0;
    std::uint64_t n_tensors = 0;
    std::uint64_t n_kv = 0;
    if (!r.read_bytes(magic, 4) || magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' ||
        magic[3] != 'F') {
        return make_status(Code::BadGguf, ggufPath, "模型文件 magic 不是 GGUF");
    }
    if (!r.u32(&version)) {
        return make_status(Code::BadGguf, ggufPath, "模型文件头被截断（version）");
    }
    if (version != kGgufVersion) {
        return make_status(Code::BadGguf, ggufPath,
                           "不支持的 GGUF 版本 " + std::to_string(version));
    }
    if (!r.u64(&n_tensors) || !r.u64(&n_kv)) {
        return make_status(Code::BadGguf, ggufPath, "模型文件头被截断（计数）");
    }
    if (n_tensors > kMaxCount || n_kv > kMaxCount) {
        return make_status(Code::BadGguf, ggufPath, "张量数或 KV 数超过上限");
    }

    // 跳过 KV 段。
    for (std::uint64_t i = 0; i < n_kv; ++i) {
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

    // 读张量目录。
    std::vector<TensorDirEntry> tensors;
    tensors.reserve(static_cast<std::size_t>(n_tensors));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        TensorDirEntry entry;
        if (!r.read_string(&entry.name)) {
            return make_status(Code::BadGguf, ggufPath,
                               "张量目录读取失败（第 " + std::to_string(i) + " 条 name）");
        }
        if (entry.name.empty()) {
            return make_status(Code::BadGguf, ggufPath, "张量目录含空名字");
        }
        if (!r.u32(&entry.n_dims)) {
            return make_status(Code::BadGguf, ggufPath, "张量 " + entry.name + " 缺 n_dims");
        }
        if (entry.n_dims > kMaxNDims) {
            return make_status(Code::BadGguf, ggufPath,
                               "张量 " + entry.name + " 的维度数超过 8");
        }
        entry.dims.reserve(entry.n_dims);
        for (std::uint32_t d = 0; d < entry.n_dims; ++d) {
            std::uint64_t dim = 0;
            if (!r.u64(&dim)) {
                return make_status(Code::BadGguf, ggufPath,
                                   "张量 " + entry.name + " 的 dims 被截断");
            }
            entry.dims.push_back(dim);
        }
        if (!r.u32(&entry.type_id) || !r.u64(&entry.offset)) {
            return make_status(Code::BadGguf, ggufPath,
                               "张量 " + entry.name + " 的 type/offset 被截断");
        }
        tensors.push_back(std::move(entry));
    }

    // 序列化后哈希（格式见 fingerprint.hpp 文件头注释）。
    std::string buf;
    buf.append("APPLMODEL1", 10);
    for (const ShardInfo& shard : shards) {
        append_string(&buf, shard.name);
        append_u64(&buf, shard.bytes);
        append_string(&buf, shard.sha256);
    }
    buf.append("GGUF", 4);
    append_u32(&buf, version);
    append_u64(&buf, n_tensors);
    append_u64(&buf, n_kv);
    for (const TensorDirEntry& t : tensors) {
        append_string(&buf, t.name);
        append_u32(&buf, t.n_dims);
        for (std::uint64_t d : t.dims) append_u64(&buf, d);
        append_u32(&buf, t.type_id);
        append_u64(&buf, t.offset);
    }
    *outSha256 = plan::sha256_hex(buf);
    return Status{};
}

}  // namespace fingerprint
}  // namespace compiler
