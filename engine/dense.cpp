// engine/dense.cpp —— F06.dense.single.01 / F06.dense.stack.01 /
// F06.dense.final.01 的实现（纯 C++20，不含 ObjC 类型）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§7.1 / §7.1.1 / §7.2 / §7.3 /
// §6.1 / §14.7 第 7 条 / §4.7。实现说明（权重加载、单层顺序、分块与暂存拷贝、
// 错误码、run_final 契约）见 engine/dense.hpp 的文件头注释。
#include "dense.hpp"

#include "json.hpp"
#include "q4_1_cpu.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine {
namespace {

constexpr std::uint32_t kSwiGLUChunk = 2048;  // §7.1.1：≤2048 元素的分块宽度
constexpr std::int32_t kTypeIdF32 = 0;
constexpr std::int32_t kTypeIdQ4_1 = 3;
constexpr std::uint32_t kMaxE04Len = 2049;  // E04 rmsnorm/residual/swiglu/rope 上限
constexpr std::uint32_t kMaxAttentionHeads = 1024;
constexpr std::uint32_t kMaxHeadDim = 256;
constexpr std::uint32_t kMaxContext = 1u << 24;
constexpr std::uint32_t kMaxLayers = 4096;  // block_count 上限（小模型 28）

DenseStatus okStatus(std::string_view task) {
    DenseStatus st;
    st.task = std::string(task);
    return st;
}

DenseStatus makeError(DenseCode code, std::string stage, std::string object,
                      std::string_view task, std::string message) {
    DenseStatus st;
    st.code = code;
    st.stage = std::move(stage);
    st.object = std::move(object);
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

DenseStatus invalidArg(std::string object, std::string message, std::string_view task) {
    return makeError(DenseCode::InvalidArgument, "engine", std::move(object), task,
                     std::move(message));
}

DenseStatus specError(std::string object, std::string message, std::string_view task) {
    return makeError(DenseCode::InvalidArgument, "spec", std::move(object), task,
                     std::move(message));
}

DenseStatus ioError(std::string object, std::string message, std::string_view task) {
    return makeError(DenseCode::IoError, "io", std::move(object), task, std::move(message));
}

DenseStatus runtimeError(const rt::Status& rs, std::string object, std::string_view task) {
    DenseStatus st = makeError(DenseCode::RuntimeError, "gpu", std::move(object), task, rs.message);
    st.runtime = rs;
    return st;
}

// ---- 文件读取 ----

bool readWholeFile(const std::string& path, std::string* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) {
        return false;
    }
    in.seekg(0, std::ios::beg);
    out->resize(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(out->data(), static_cast<std::streamsize>(size));
        if (in.gcount() != static_cast<std::streamsize>(size)) {
            return false;
        }
    }
    return true;
}

bool readRange(std::ifstream& in, std::uint64_t offset, std::uint64_t nbytes,
               std::uint8_t* out) {
    if (nbytes == 0) {
        return true;
    }
    in.clear();
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) {
        return false;
    }
    in.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(nbytes));
    return in.gcount() == static_cast<std::streamsize>(nbytes);
}

// ---- JSON 取值辅助 ----

const compiler::json::Value* member(const compiler::json::Value& obj, const char* key) {
    if (!obj.isObject()) {
        return nullptr;
    }
    return obj.find(key);
}

bool asInt(const compiler::json::Value* v, std::int64_t* out) {
    if (v == nullptr || !v->isNumber() || !v->isInteger) {
        return false;
    }
    *out = v->intValue;
    return true;
}

bool asNumber(const compiler::json::Value* v, double* out) {
    if (v == nullptr || !v->isNumber()) {
        return false;
    }
    *out = v->numberValue;
    return true;
}

bool asString(const compiler::json::Value* v, std::string* out) {
    if (v == nullptr || !v->isString()) {
        return false;
    }
    *out = v->stringValue;
    return true;
}

// 解析一个必需的正整数字段（>0 且不超过上限）。失败返回 false 并填 err。
bool requiredPositiveInt(const compiler::json::Value& kv, const char* key, std::uint64_t maxValue,
                         std::uint32_t* out, std::string* err) {
    std::int64_t value = 0;
    if (!asInt(member(kv, key), &value)) {
        *err = std::string("kv.") + key + " 缺失或不是整数";
        return false;
    }
    if (value <= 0) {
        *err = std::string("kv.") + key + " 必须 > 0（实为 " + std::to_string(value) + "）";
        return false;
    }
    if (static_cast<std::uint64_t>(value) > maxValue) {
        *err = std::string("kv.") + key + " 超出范围（实为 " + std::to_string(value) + "）";
        return false;
    }
    *out = static_cast<std::uint32_t>(value);
    return true;
}

// 解析一个必需的正有限浮点字段。
bool requiredPositiveNumber(const compiler::json::Value& kv, const char* key, double* out,
                            std::string* err) {
    double value = 0.0;
    if (!asNumber(member(kv, key), &value)) {
        *err = std::string("kv.") + key + " 缺失或不是数值";
        return false;
    }
    if (!std::isfinite(value) || value <= 0.0) {
        *err = std::string("kv.") + key + " 必须是有限正数";
        return false;
    }
    *out = value;
    return true;
}

// ---- 张量校验 ----

DenseStatus requireTensor(const std::unordered_map<std::string, DenseTensor>& table,
                          const char* name, DenseTensor* out, std::string_view task) {
    const auto it = table.find(name);
    if (it == table.end()) {
        return specError(name, std::string("spec.json tensors 缺少张量 ") + name, task);
    }
    *out = it->second;
    return okStatus(task);
}

// 校验张量的类型、dims、字节数。
//   expectedDims：非空时逐维比对；空时只校验 dims 非空。
//   typeId/typeName：期望的 GGML 类型（F32=0 / Q4_1=3）。
DenseStatus validateTensor(const DenseTensor& t, const char* typeName, std::int32_t typeId,
                           const std::vector<std::uint64_t>& expectedDims,
                           std::string_view task) {
    if (t.type_id != typeId || t.type != typeName) {
        return specError(t.name,
                         "张量类型不符：期望 " + std::string(typeName) + "(" +
                             std::to_string(typeId) + ")，实为 " + t.type + "(" +
                             std::to_string(t.type_id) + ")",
                         task);
    }
    if (!expectedDims.empty()) {
        if (t.dims.size() != expectedDims.size()) {
            return specError(t.name, "张量维数不符：期望 " + std::to_string(expectedDims.size()) +
                                         " 维，实为 " + std::to_string(t.dims.size()) + " 维",
                             task);
        }
        for (std::size_t i = 0; i < expectedDims.size(); ++i) {
            if (t.dims[i] != expectedDims[i]) {
                return specError(t.name, "张量 dims[" + std::to_string(i) + "] 期望 " +
                                             std::to_string(expectedDims[i]) + "，实为 " +
                                             std::to_string(t.dims[i]),
                                 task);
            }
        }
    }
    if (t.dims.empty()) {
        return specError(t.name, "张量 dims 为空", task);
    }
    if (typeId == kTypeIdF32) {
        std::uint64_t numel = 1;
        for (std::uint64_t d : t.dims) {
            numel *= d;
        }
        if (t.nbytes != numel * 4ull) {
            return specError(t.name, "F32 张量 nbytes 与 dims 不自洽：期望 " +
                                         std::to_string(numel * 4ull) + "，实为 " +
                                         std::to_string(t.nbytes),
                             task);
        }
    } else {
        // Q4_1 权重：2 维 [in, out]，行 = out，每行 q4_1_row_bytes(in)。
        if (t.dims.size() != 2) {
            return specError(t.name, "Q4_1 权重张量必须是 2 维", task);
        }
        if (t.dims[0] == 0 || (t.dims[0] % rt::kQ4_1BlockElems) != 0 ||
            t.dims[0] > 0xFFFFFFFFull) {
            return specError(t.name, "Q4_1 张量输入维 dims[0] 必须是 32 的整数倍", task);
        }
        const std::uint64_t rowBytes = rt::q4_1_row_bytes(static_cast<std::uint32_t>(t.dims[0]));
        const std::uint64_t expect = rowBytes * t.dims[1];
        if (t.nbytes != expect) {
            return specError(t.name, "Q4_1 张量 nbytes 与 dims 不自洽：期望 " +
                                         std::to_string(expect) + "，实为 " +
                                         std::to_string(t.nbytes),
                             task);
        }
    }
    return okStatus(task);
}

// ---- 缓冲分配 / 释放 ----

struct TempAlloc {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;

    ~TempAlloc() {
        if (pool != nullptr) {
            for (rt::BufferId id : ids) {
                if (id != 0) {
                    pool->release(id, "engine.dense.tmp");
                }
            }
        }
    }

    DenseStatus allocFloats(std::size_t count, rt::BufferId* outId, float** outPtr,
                            const char* object, std::string_view task) {
        if (count == 0) {
            return invalidArg(object, "内部缓冲元素数为 0", task);
        }
        rt::BufferDesc desc;
        desc.bytes = static_cast<rt::Bytes>(count) * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* pointer = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = pool->allocate(desc, id, pointer, outBytes, task);
        if (st.code != rt::Status::Code::Ok) {
            return runtimeError(st, object, task);
        }
        ids.push_back(id);
        *outId = id;
        *outPtr = static_cast<float*>(pointer);
        return okStatus(task);
    }
};

void copyFloats(const float* src, std::size_t count, std::vector<float>* out) {
    out->assign(src, src + count);
}

// 读一个张量的原始字节到 GPU 缓冲（按 spec 表 offset/nbytes）。
DenseStatus uploadTensor(std::ifstream& in, rt::BufferPool& pool, const DenseModel& model,
                         const DenseTensor& tensor, rt::BufferId* outId, std::string_view task) {
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(tensor.nbytes));
    const std::uint64_t absOffset = model.data_base + tensor.offset;
    if (!readRange(in, absOffset, tensor.nbytes, bytes.data())) {
        return ioError(model.gguf_path,
                       "读取张量 " + tensor.name + " 失败（offset=" + std::to_string(absOffset) +
                           ", nbytes=" + std::to_string(tensor.nbytes) + "）",
                       task);
    }
    rt::BufferDesc desc;
    desc.bytes = tensor.nbytes;
    desc.access = rt::Access::ReadWrite;
    rt::BufferId id = 0;
    void* pointer = nullptr;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, pointer, outBytes, task);
    if (st.code != rt::Status::Code::Ok) {
        return runtimeError(st, tensor.name, task);
    }
    std::memcpy(pointer, bytes.data(), bytes.size());
    *outId = id;
    return okStatus(task);
}

// ---- 单层算子辅助 ----

// 校验 [start, start+len) 的拷贝边界。
void copyHostToBuf(float* dst, const float* src, std::size_t offset, std::size_t count) {
    std::memcpy(dst, src + offset, count * sizeof(float));
}

void copyBufToHost(float* dst, const float* src, std::size_t offset, std::size_t count) {
    std::memcpy(dst + offset, src, count * sizeof(float));
}

// 三块暂存缓冲：stageA / stageB / stageC（各 ≥ max(2048, n_embd, n_heads*head_dim)）。
struct Stages {
    rt::BufferId a = 0;
    rt::BufferId b = 0;
    rt::BufferId c = 0;
    float* ap = nullptr;
    float* bp = nullptr;
    float* cp = nullptr;
};

DenseStatus allocStages(TempAlloc& tmp, std::size_t count, Stages* out, std::string_view task) {
    DenseStatus st = tmp.allocFloats(count, &out->a, &out->ap, "buffers", task);
    if (!st.ok()) {
        return st;
    }
    st = tmp.allocFloats(count, &out->b, &out->bp, "buffers", task);
    if (!st.ok()) {
        return st;
    }
    return tmp.allocFloats(count, &out->c, &out->cp, "buffers", task);
}

// 逐 token 的 rmsnorm（n = n_embd）：x 是 [T, n_embd] 缓冲（或主机指针），
// y 是 [T, n_embd] 缓冲。E04 rmsnorm 无偏移参数，按 token 切片走 stageA/B。
DenseStatus rmsnormRows(rt::PipelineCache& cache, rt::QueueSet& queues, const Stages& s,
                        const float* xHost, float* yHost, std::uint32_t tokens,
                        std::uint32_t n, rt::BufferId w, float eps, std::string_view task) {
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * n;
        copyHostToBuf(s.ap, xHost, off, n);
        const rt::Status rs = rt::rmsnorm(cache, queues, s.a, s.b, w, n, eps, task);
        if (rs.code != rt::Status::Code::Ok) {
            return runtimeError(rs, "rmsnorm", task);
        }
        copyBufToHost(yHost, s.bp, off, n);
    }
    return okStatus(task);
}

// 逐 token 的 residual：y = a + b（每 token n 个元素）。
DenseStatus residualRows(rt::PipelineCache& cache, rt::QueueSet& queues, const Stages& s,
                         const float* aHost, const float* bHost, float* yHost,
                         std::uint32_t tokens, std::uint32_t n, std::string_view task) {
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * n;
        copyHostToBuf(s.ap, aHost, off, n);
        copyHostToBuf(s.bp, bHost, off, n);
        const rt::Status rs = rt::residual(cache, queues, s.a, s.b, s.c, n, task);
        if (rs.code != rt::Status::Code::Ok) {
            return runtimeError(rs, "residual", task);
        }
        copyBufToHost(yHost, s.cp, off, n);
    }
    return okStatus(task);
}

// 逐头 rmsnorm：x/y 是 [T, n_heads, head_dim] 缓冲，权重 [head_dim] 按头广播
// （§6.1：q/k norm 在 rope 之前）。
DenseStatus rmsnormHeads(rt::PipelineCache& cache, rt::QueueSet& queues, const Stages& s,
                         float* xHost, std::uint32_t tokens, std::uint32_t n_heads,
                         std::uint32_t head_dim, rt::BufferId w, float eps,
                         std::string_view task) {
    const std::size_t perToken = static_cast<std::size_t>(n_heads) * head_dim;
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t h = 0; h < n_heads; ++h) {
            const std::size_t off = static_cast<std::size_t>(t) * perToken +
                                    static_cast<std::size_t>(h) * head_dim;
            copyHostToBuf(s.ap, xHost, off, head_dim);
            const rt::Status rs =
                rt::rmsnorm(cache, queues, s.a, s.b, w, head_dim, eps, task);
            if (rs.code != rt::Status::Code::Ok) {
                return runtimeError(rs, "rmsnorm", task);
            }
            copyBufToHost(xHost, s.bp, off, head_dim);
        }
    }
    return okStatus(task);
}

// 逐 token 的 RoPE（§6.1 / §14.2）：全 head_dim 维 NEOX，sections 退化
// [head_dim/2,0,0,0]、四轴同位置 pos={t,t,t,t}（与 F04 实测的退化调用一致）。
DenseStatus ropeRows(rt::PipelineCache& cache, rt::QueueSet& queues, const Stages& s,
                     float* xHost, std::uint32_t tokens, std::uint32_t n_heads,
                     std::uint32_t head_dim, double freqBase, std::string_view task) {
    const std::size_t perToken = static_cast<std::size_t>(n_heads) * head_dim;
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * perToken;
        copyHostToBuf(s.ap, xHost, off, perToken);
        rt::RopeParams p;
        p.n_heads = n_heads;
        p.head_dim = head_dim;
        p.n_dims_rot = head_dim;
        p.freq_base = freqBase;
        p.sections = {head_dim / 2u, 0u, 0u, 0u};
        p.pos = {t, t, t, t};
        const rt::Status rs = rt::rope(cache, queues, s.a, s.b, p, task);
        if (rs.code != rt::Status::Code::Ok) {
            return runtimeError(rs, "rope", task);
        }
        copyBufToHost(xHost, s.bp, off, perToken);
    }
    return okStatus(task);
}

// 分块 swiglu（§7.1.1）：每 token 把 [0, n_ff) 按 ≤2048 元素分块，逐块调用
// rt::swiglu（不改 E04 的 2049 上限）。逐元素运算，分块不改变任何元素的运算
// 顺序 → 与整段调用逐位相同。n_ff=2560 → 两块 [0,2048)+[2048,2560)，T=1 时
// 每层 2 次 dispatch。
DenseStatus swigluChunked(rt::PipelineCache& cache, rt::QueueSet& queues, const Stages& s,
                          const float* gateHost, const float* upHost, float* yHost,
                          std::uint32_t tokens, std::uint32_t n_ff, std::string_view task) {
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const std::size_t rowOff = static_cast<std::size_t>(t) * n_ff;
        for (std::uint32_t off = 0; off < n_ff; off += kSwiGLUChunk) {
            const std::uint32_t len = (n_ff - off) < kSwiGLUChunk ? (n_ff - off) : kSwiGLUChunk;
            copyHostToBuf(s.ap, gateHost, rowOff + off, len);
            copyHostToBuf(s.bp, upHost, rowOff + off, len);
            const rt::Status rs = rt::swiglu(cache, queues, s.a, s.b, s.c, len, task);
            if (rs.code != rt::Status::Code::Ok) {
                return runtimeError(rs, "swiglu", task);
            }
            copyBufToHost(yHost, s.cp, rowOff + off, len);
        }
    }
    return okStatus(task);
}

// ---- GGUF 头扫描（只为求张量数据区起点；不读权重、不解释 KV 语义） ----
//
// spec.json 的 tensors[].offset 与 gguf/view.py 的 TensorEntry.offset 同口径：
// 相对张量数据区的偏移。数据区起点 = align_up(header_end, general.alignment)
// （general.alignment 缺省 32；与 gguf/lookup/embd.py:tensor_data_base 一致）。
// 这里顺序走一遍 GGUF v3 头：magic/version/n_tensors/n_kv → 跳过 n_kv 条 KV
// （字符串/数组按 GGUF 值类型码跳过，只顺手取 general.alignment）→ 跳过
// n_tensors 条张量目录 → header_end。

constexpr std::uint32_t kGgufVersion = 3;
constexpr std::uint32_t kGgufMaxDims = 8;

class HeaderReader {
  public:
    HeaderReader(std::ifstream& in, std::uint64_t fileSize) : in_(in), size_(fileSize) {}

    bool readBytes(void* dst, std::uint64_t n) {
        if (n > size_ - pos_) {
            return false;
        }
        if (n > 0) {
            in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
            if (in_.gcount() != static_cast<std::streamsize>(n)) {
                return false;
            }
        }
        pos_ += n;
        return true;
    }

    bool skip(std::uint64_t n) {
        if (n > size_ - pos_) {
            return false;
        }
        if (n > 0) {
            in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
            if (!in_) {
                return false;
            }
        }
        pos_ += n;
        return true;
    }

    bool u32(std::uint32_t* out) {
        unsigned char b[4] = {0, 0, 0, 0};
        if (!readBytes(b, 4)) {
            return false;
        }
        *out = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8) |
               (static_cast<std::uint32_t>(b[2]) << 16) | (static_cast<std::uint32_t>(b[3]) << 24);
        return true;
    }

    bool u64(std::uint64_t* out) {
        std::uint32_t lo = 0;
        std::uint32_t hi = 0;
        if (!u32(&lo) || !u32(&hi)) {
            return false;
        }
        *out = static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
        return true;
    }

    bool skipString() {
        std::uint64_t len = 0;
        if (!u64(&len) || len > (1ull << 20)) {
            return false;
        }
        return skip(len);
    }

    std::uint64_t pos() const { return pos_; }

  private:
    std::ifstream& in_;
    std::uint64_t size_;
    std::uint64_t pos_ = 0;
};

// 跳过一个 GGUF KV 值；alignment 非空时把整数值记入（general.alignment）。
bool skipGgufValue(HeaderReader& r, std::uint32_t vtype, std::uint64_t* alignment,
                   bool* sawAlignment) {
    const auto recordInt = [&](std::uint64_t v) {
        if (alignment != nullptr && sawAlignment != nullptr) {
            *alignment = v;
            *sawAlignment = true;
        }
    };
    switch (vtype) {
        case 0:
        case 1:
        case 7:
            return r.skip(1);
        case 2:
        case 3:
            return r.skip(2);
        case 4: {
            std::uint32_t v = 0;
            if (!r.u32(&v)) {
                return false;
            }
            recordInt(v);
            return true;
        }
        case 5: {
            std::uint32_t v = 0;
            if (!r.u32(&v)) {
                return false;
            }
            const std::int32_t sv = static_cast<std::int32_t>(v);
            recordInt(sv > 0 ? static_cast<std::uint64_t>(sv) : 0);
            return true;
        }
        case 6:
            return r.skip(4);
        case 8:
            return r.skipString();
        case 9: {
            std::uint32_t elemType = 0;
            std::uint64_t count = 0;
            if (!r.u32(&elemType) || !r.u64(&count)) {
                return false;
            }
            if (elemType == 8) {
                for (std::uint64_t i = 0; i < count; ++i) {
                    if (!r.skipString()) {
                        return false;
                    }
                }
                return true;
            }
            std::uint64_t elemSize = 0;
            switch (elemType) {
                case 0:
                case 1:
                case 7:
                    elemSize = 1;
                    break;
                case 2:
                case 3:
                    elemSize = 2;
                    break;
                case 4:
                case 5:
                case 6:
                    elemSize = 4;
                    break;
                case 10:
                case 11:
                case 12:
                    elemSize = 8;
                    break;
                default:
                    return false;
            }
            if (count > (std::numeric_limits<std::uint64_t>::max)() / elemSize) {
                return false;
            }
            return r.skip(count * elemSize);
        }
        case 10: {
            std::uint64_t v = 0;
            if (!r.u64(&v)) {
                return false;
            }
            recordInt(v);
            return true;
        }
        case 11: {
            std::uint64_t v = 0;
            if (!r.u64(&v)) {
                return false;
            }
            const std::int64_t sv = static_cast<std::int64_t>(v);
            recordInt(sv > 0 ? static_cast<std::uint64_t>(sv) : 0);
            return true;
        }
        case 12:
            return r.skip(8);
        default:
            return false;
    }
}

DenseStatus scanGgufDataBase(const std::string& path, std::uint64_t fileSize,
                             std::uint64_t* outBase, std::uint64_t* outNTensors,
                             std::string_view task) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return ioError(path, "GGUF 文件不可打开", task);
    }
    HeaderReader r(in, fileSize);
    unsigned char magic[4] = {0, 0, 0, 0};
    if (!r.readBytes(magic, 4)) {
        return specError("gguf_path", "GGUF 头被截断", task);
    }
    if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
        return specError("gguf_path", "GGUF magic 不是 GGUF", task);
    }
    std::uint32_t version = 0;
    std::uint64_t nTensors = 0;
    std::uint64_t nKv = 0;
    if (!r.u32(&version) || !r.u64(&nTensors) || !r.u64(&nKv)) {
        return specError("gguf_path", "GGUF 头被截断", task);
    }
    if (version != kGgufVersion) {
        return specError("gguf_path", "不支持的 GGUF 版本 " + std::to_string(version), task);
    }
    std::uint64_t alignment = 0;
    bool sawAlignment = false;
    for (std::uint64_t i = 0; i < nKv; ++i) {
        std::uint64_t keyLen = 0;
        if (!r.u64(&keyLen) || keyLen > (1ull << 20)) {
            return specError("gguf_path", "GGUF KV 键被截断", task);
        }
        std::string key;
        key.resize(static_cast<std::size_t>(keyLen));
        if (keyLen > 0 && !r.readBytes(key.data(), keyLen)) {
            return specError("gguf_path", "GGUF KV 键被截断", task);
        }
        std::uint32_t vtype = 0;
        if (!r.u32(&vtype)) {
            return specError("gguf_path", "GGUF KV 类型被截断", task);
        }
        const bool isAlignment = key == "general.alignment";
        if (!skipGgufValue(r, vtype, isAlignment ? &alignment : nullptr,
                           isAlignment ? &sawAlignment : nullptr)) {
            return specError("gguf_path", "GGUF KV 值无法解析（key=" + key + "）", task);
        }
    }
    for (std::uint64_t i = 0; i < nTensors; ++i) {
        if (!r.skipString()) {
            return specError("gguf_path", "GGUF 张量目录被截断", task);
        }
        std::uint32_t nDims = 0;
        if (!r.u32(&nDims) || nDims > kGgufMaxDims) {
            return specError("gguf_path", "GGUF 张量维度数非法", task);
        }
        if (!r.skip(static_cast<std::uint64_t>(nDims) * 8ull)) {
            return specError("gguf_path", "GGUF 张量 dims 被截断", task);
        }
        std::uint32_t type = 0;
        std::uint64_t offset = 0;
        if (!r.u32(&type) || !r.u64(&offset)) {
            return specError("gguf_path", "GGUF 张量目录被截断", task);
        }
    }
    const std::uint64_t headerEnd = r.pos();
    if (!sawAlignment || alignment == 0) {
        alignment = 32;
    }
    if (alignment > (1ull << 20)) {
        return specError("gguf_path", "general.alignment 过大", task);
    }
    const std::uint64_t base = ((headerEnd + alignment - 1) / alignment) * alignment;
    if (base > fileSize) {
        return specError("gguf_path", "GGUF 数据区起点超过文件大小", task);
    }
    *outBase = base;
    *outNTensors = nTensors;
    return okStatus(task);
}

// 线性投影：T=1 走 gemv_q4_1，T>1 走 gemm_q4_1（§7.1）。
DenseStatus project(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferId w,
                    rt::BufferId x, rt::BufferId y, std::uint32_t n, std::uint32_t rows,
                    std::uint32_t tokens, std::string_view task) {
    rt::Status rs;
    if (tokens == 1) {
        rs = rt::gemv_q4_1(cache, queues, w, x, y, n, rows, nullptr, task);
    } else {
        rs = rt::gemm_q4_1(cache, queues, w, x, y, n, rows, tokens, nullptr, task);
    }
    if (rs.code != rt::Status::Code::Ok) {
        return runtimeError(rs, "projection", task);
    }
    return okStatus(task);
}

}  // namespace

// 单层前向核心（F06.01 run_layer0 与 F06.02 run_layers 共用，算子链完全一致；
// 注意力步骤由调用方通过 attentionPrefill 提供：run_layer0 用临时 KV 缓冲 +
// rt::attention_prefill，run_layers 用该层 KvSession::append_prefill）。
DenseStatus run_layer_core(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                           const DenseModel& model, const LayerWeights& weights,
                           std::uint32_t layerIndex, const float* input, std::uint32_t seq_len,
                           float* output, LayerOutputs* outputs,
                           const AttentionPrefillFn& attentionPrefill,
                           std::string_view task) {
    const Layer0Geometry& g = model.geometry;
    if (input == nullptr || output == nullptr) {
        return invalidArg(input == nullptr ? "input" : "output", "输入/输出指针为空", task);
    }
    if (seq_len == 0) {
        return invalidArg("seq_len", "seq_len 必须 >= 1", task);
    }
    if (seq_len > g.context_length) {
        return invalidArg("seq_len",
                          "seq_len " + std::to_string(seq_len) + " 超过 context_length " +
                              std::to_string(g.context_length),
                          task);
    }
    if (g.n_embd == 0 || g.n_ff == 0 || g.head_dim == 0) {
        return invalidArg("geometry", "模型几何无效（未 load_dense_model）", task);
    }
    if (weights.attn_norm == 0 || weights.attn_q == 0 || weights.attn_k == 0 ||
        weights.attn_v == 0 || weights.attn_q_norm == 0 || weights.attn_k_norm == 0 ||
        weights.attn_output == 0 || weights.ffn_norm == 0 || weights.ffn_gate == 0 ||
        weights.ffn_up == 0 || weights.ffn_down == 0) {
        return invalidArg("weights",
                          "权重缓冲未加载（layer " + std::to_string(layerIndex) + " 含 0 句柄）",
                          task);
    }

    const std::uint32_t T = seq_len;
    const std::uint32_t n_embd = g.n_embd;
    const std::uint32_t n_ff = g.n_ff;
    const std::uint32_t n_heads = g.n_heads;
    const std::uint32_t n_kv_heads = g.n_kv_heads;
    const std::uint32_t head_dim = g.head_dim;
    const std::uint32_t q_width = n_heads * head_dim;
    const std::uint32_t kv_width = n_kv_heads * head_dim;
    const std::size_t t = T;

    TempAlloc tmp;
    tmp.pool = &pool;

    // 暂存缓冲：max(2048, 逐点内核的最大 n)。
    std::size_t stageCount = kSwiGLUChunk;
    if (n_embd > stageCount) {
        stageCount = n_embd;
    }
    if (q_width > stageCount) {
        stageCount = q_width;
    }
    Stages s;
    DenseStatus st = allocStages(tmp, stageCount, &s, task);
    if (!st.ok()) {
        return st;
    }

    // 层内缓冲。
    rt::BufferId attnNormBuf = 0, qBuf = 0, kBuf = 0, vBuf = 0, ctxBuf = 0;
    rt::BufferId attnOutBuf = 0, h1Buf = 0, ffnNormBuf = 0, gateBuf = 0, upBuf = 0;
    rt::BufferId actBuf = 0, ffnOutBuf = 0;
    float *attnNormP = nullptr, *qP = nullptr, *kP = nullptr, *vP = nullptr, *ctxP = nullptr;
    float *attnOutP = nullptr, *h1P = nullptr, *ffnNormP = nullptr, *gateP = nullptr;
    float *upP = nullptr, *actP = nullptr, *ffnOutP = nullptr;
    const std::size_t qCount = t * q_width;
    const std::size_t kvCount = t * kv_width;
    const std::size_t embCount = t * n_embd;
    const std::size_t ffCount = t * n_ff;

    struct AllocReq {
        std::size_t count;
        rt::BufferId* id;
        float** ptr;
    };
    const AllocReq reqs[] = {
        {embCount, &attnNormBuf, &attnNormP},
        {qCount, &qBuf, &qP},
        {kvCount, &kBuf, &kP},
        {kvCount, &vBuf, &vP},
        {qCount, &ctxBuf, &ctxP},
        {embCount, &attnOutBuf, &attnOutP},
        {embCount, &h1Buf, &h1P},
        {embCount, &ffnNormBuf, &ffnNormP},
        {ffCount, &gateBuf, &gateP},
        {ffCount, &upBuf, &upP},
        {ffCount, &actBuf, &actP},
        {embCount, &ffnOutBuf, &ffnOutP},
    };
    for (const AllocReq& r : reqs) {
        st = tmp.allocFloats(r.count, r.id, r.ptr, "buffers", task);
        if (!st.ok()) {
            return st;
        }
    }
    // 1) attn_norm = rmsnorm(input, eps) * w_attn_norm（逐 token，n=n_embd）。
    st = rmsnormRows(cache, queues, s, input, attnNormP, T, n_embd, weights.attn_norm, g.rms_eps,
                     task);
    if (!st.ok()) {
        return st;
    }
    if (outputs != nullptr) {
        copyFloats(attnNormP, embCount, &outputs->attn_norm);
    }

    // 2) q/k/v 投影（T=1 gemv_q4_1；T>1 gemm_q4_1）。
    st = project(cache, queues, weights.attn_q, attnNormBuf, qBuf, n_embd, q_width, T, task);
    if (!st.ok()) {
        return st;
    }
    st = project(cache, queues, weights.attn_k, attnNormBuf, kBuf, n_embd, kv_width, T, task);
    if (!st.ok()) {
        return st;
    }
    st = project(cache, queues, weights.attn_v, attnNormBuf, vBuf, n_embd, kv_width, T, task);
    if (!st.ok()) {
        return st;
    }
    if (outputs != nullptr) {
        copyFloats(qP, qCount, &outputs->attn_q);
        copyFloats(kP, kvCount, &outputs->attn_k);
        copyFloats(vP, kvCount, &outputs->attn_v);
    }

    // 3) q/k per-head RMSNorm（rope 之前），再 RoPE（全 64 维 NEOX）。
    st = rmsnormHeads(cache, queues, s, qP, T, n_heads, head_dim, weights.attn_q_norm, g.rms_eps,
                      task);
    if (!st.ok()) {
        return st;
    }
    st = rmsnormHeads(cache, queues, s, kP, T, n_kv_heads, head_dim, weights.attn_k_norm,
                      g.rms_eps, task);
    if (!st.ok()) {
        return st;
    }
    st = ropeRows(cache, queues, s, qP, T, n_heads, head_dim, g.rope_freq_base, task);
    if (!st.ok()) {
        return st;
    }
    st = ropeRows(cache, queues, s, kP, T, n_kv_heads, head_dim, g.rope_freq_base, task);
    if (!st.ok()) {
        return st;
    }

    // 4) 因果注意力（GQA 14/2、scale=0.125；由 attentionPrefill 实现）。
    {
        const DenseStatus att = attentionPrefill(qBuf, kBuf, vBuf, ctxBuf, T);
        if (!att.ok()) {
            return att;
        }
    }
    if (outputs != nullptr) {
        copyFloats(ctxP, qCount, &outputs->attn_ctx);
    }

    // 5) attn_output 投影 + residual（h1 = input + attn_out）。
    st = project(cache, queues, weights.attn_output, ctxBuf, attnOutBuf, q_width, n_embd, T,
                 task);
    if (!st.ok()) {
        return st;
    }
    if (outputs != nullptr) {
        copyFloats(attnOutP, embCount, &outputs->attn_out);
    }
    st = residualRows(cache, queues, s, input, attnOutP, h1P, T, n_embd, task);
    if (!st.ok()) {
        return st;
    }

    // 6) ffn_norm = rmsnorm(h1, eps) * w_ffn_norm。
    st = rmsnormRows(cache, queues, s, h1P, ffnNormP, T, n_embd, weights.ffn_norm, g.rms_eps,
                     task);
    if (!st.ok()) {
        return st;
    }

    // 7) gate/up 投影 + 分块 swiglu（§7.1.1）。
    st = project(cache, queues, weights.ffn_gate, ffnNormBuf, gateBuf, n_embd, n_ff, T, task);
    if (!st.ok()) {
        return st;
    }
    st = project(cache, queues, weights.ffn_up, ffnNormBuf, upBuf, n_embd, n_ff, T, task);
    if (!st.ok()) {
        return st;
    }
    if (outputs != nullptr) {
        copyFloats(gateP, ffCount, &outputs->ffn_gate);
        copyFloats(upP, ffCount, &outputs->ffn_up);
    }
    st = swigluChunked(cache, queues, s, gateP, upP, actP, T, n_ff, task);
    if (!st.ok()) {
        return st;
    }
    if (outputs != nullptr) {
        copyFloats(actP, ffCount, &outputs->ffn_act);
    }

    // 8) down 投影 + residual（out = h1 + ffn_out）。
    st = project(cache, queues, weights.ffn_down, actBuf, ffnOutBuf, n_ff, n_embd, T, task);
    if (!st.ok()) {
        return st;
    }
    if (outputs != nullptr) {
        copyFloats(ffnOutP, embCount, &outputs->ffn_out);
    }
    st = residualRows(cache, queues, s, h1P, ffnOutP, output, T, n_embd, task);
    if (!st.ok()) {
        return st;
    }
    if (outputs != nullptr) {
        copyFloats(output, embCount, &outputs->hidden);
    }
    return okStatus(task);
}

const char* to_string(DenseCode code) {
    switch (code) {
        case DenseCode::Ok:
            return "OK";
        case DenseCode::InvalidArgument:
            return "INVALID_ARGUMENT";
        case DenseCode::IoError:
            return "IO_ERROR";
        case DenseCode::RuntimeError:
            return "RUNTIME_ERROR";
    }
    return "UNKNOWN";
}

DenseStatus load_dense_model(const std::string& spec_path, const std::string& gguf_path,
                             DenseModel* out, std::string_view task) {
    if (out == nullptr) {
        return invalidArg("out", "out 为空指针", task);
    }
    if (spec_path.empty()) {
        return invalidArg("spec_path", "spec 路径为空", task);
    }
    if (gguf_path.empty()) {
        return invalidArg("gguf_path", "GGUF 路径为空", task);
    }
    std::string text;
    if (!readWholeFile(spec_path, &text)) {
        return ioError(spec_path, "spec.json 不可读", task);
    }
    compiler::json::Value root;
    const compiler::json::ParseStatus ps = compiler::json::parse(text, &root);
    if (!ps.ok) {
        return specError(spec_path,
                         "spec.json 解析失败（offset " + std::to_string(ps.offset) + "）：" +
                             ps.message,
                         task);
    }
    if (!root.isObject()) {
        return specError(spec_path, "spec.json 顶层不是 object", task);
    }

    std::int64_t specVersion = 0;
    if (!asInt(member(root, "spec_version"), &specVersion) || specVersion != 1) {
        return specError("spec_version", "spec_version 必须为 1", task);
    }
    std::string architecture;
    if (!asString(member(root, "architecture"), &architecture)) {
        return specError("architecture", "architecture 缺失或不是字符串", task);
    }
    if (architecture != "qwen3") {
        return specError("architecture",
                         "不支持的架构 " + architecture + "（本卡只支持 qwen3）", task);
    }
    std::string modelLabel;
    asString(member(root, "model_label"), &modelLabel);

    // shards：本卡只支持单文件模型（与 F06-pre 参照一致）。
    const compiler::json::Value* shards = member(root, "shards");
    if (shards == nullptr || !shards->isArray() || shards->arrayValue.size() != 1) {
        return specError("shards", "shards 必须是长度为 1 的数组（本卡只支持单文件模型）", task);
    }
    const compiler::json::Value& shard = shards->arrayValue[0];
    std::string shardName;
    std::int64_t shardBytes = 0;
    if (!asString(member(shard, "name"), &shardName) || shardName.empty()) {
        return specError("shards", "shards[0].name 缺失或为空", task);
    }
    if (!asInt(member(shard, "bytes"), &shardBytes) || shardBytes <= 0) {
        return specError("shards", "shards[0].bytes 缺失或 <= 0", task);
    }

    // kv 几何。
    const compiler::json::Value* kv = member(root, "kv");
    if (kv == nullptr || !kv->isObject()) {
        return specError("kv", "kv 缺失或不是 object", task);
    }
    Layer0Geometry g;
    std::string err;
    std::uint32_t blockCount = 0;
    if (!requiredPositiveInt(*kv, "block_count", 1u << 20, &blockCount, &err)) {
        return specError("block_count", err, task);
    }
    if (!requiredPositiveInt(*kv, "embedding_length", kMaxE04Len, &g.n_embd, &err)) {
        return specError("embedding_length", err, task);
    }
    if (!requiredPositiveInt(*kv, "feed_forward_length", 1u << 20, &g.n_ff, &err)) {
        return specError("feed_forward_length", err, task);
    }
    if (!requiredPositiveInt(*kv, "head_count", kMaxAttentionHeads, &g.n_heads, &err)) {
        return specError("head_count", err, task);
    }
    if (!requiredPositiveInt(*kv, "head_count_kv", kMaxAttentionHeads, &g.n_kv_heads, &err)) {
        return specError("head_count_kv", err, task);
    }
    if (!requiredPositiveInt(*kv, "head_dim", kMaxHeadDim, &g.head_dim, &err)) {
        return specError("head_dim", err, task);
    }
    std::uint32_t valueLength = 0;
    if (!requiredPositiveInt(*kv, "value_length", kMaxHeadDim, &valueLength, &err)) {
        return specError("value_length", err, task);
    }
    if (!requiredPositiveInt(*kv, "context_length", kMaxContext, &g.context_length, &err)) {
        return specError("context_length", err, task);
    }
    double rmsEps = 0.0;
    if (!requiredPositiveNumber(*kv, "rms_eps", &rmsEps, &err)) {
        return specError("rms_eps", err, task);
    }
    double ropeFreqBase = 0.0;
    if (!requiredPositiveNumber(*kv, "rope_freq_base", &ropeFreqBase, &err)) {
        return specError("rope_freq_base", err, task);
    }
    const compiler::json::Value* sections = member(*kv, "rope_sections");
    if (sections != nullptr && !sections->isNull()) {
        return specError("rope_sections",
                         "qwen3 NEOX 要求 rope_sections=null（无 sections 键，§14.2）", task);
    }
    if (valueLength != g.head_dim) {
        return specError("value_length", "value_length 必须等于 head_dim", task);
    }
    if ((g.n_heads % g.n_kv_heads) != 0u) {
        return specError("head_count_kv", "head_count 必须能被 head_count_kv 整除", task);
    }
    if (g.head_dim < 2u || (g.head_dim % 2u) != 0u) {
        return specError("head_dim", "head_dim 必须为 ≥2 的偶数（rope 半分对）", task);
    }
    const std::uint64_t qWidth = static_cast<std::uint64_t>(g.n_heads) * g.head_dim;
    const std::uint64_t kvWidth = static_cast<std::uint64_t>(g.n_kv_heads) * g.head_dim;
    if (qWidth > kMaxE04Len) {
        return specError("head_count",
                         "head_count*head_dim 超过 E04 rope 上限 2049", task);
    }
    if (kvWidth > kMaxE04Len) {
        return specError("head_count_kv",
                         "head_count_kv*head_dim 超过 E04 rope 上限 2049", task);
    }
    // block_count 已校验 ≥ 1；F06.02 起按 block_count 校验全部层（上限 kMaxLayers）。
    if (blockCount > kMaxLayers) {
        return specError("block_count",
                         "block_count " + std::to_string(blockCount) + " 超过上限 " +
                             std::to_string(kMaxLayers),
                         task);
    }
    g.rms_eps = static_cast<float>(rmsEps);
    g.rope_freq_base = ropeFreqBase;
    g.attention_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(g.head_dim)));

    // tensors 表。
    const compiler::json::Value* tensors = member(root, "tensors");
    if (tensors == nullptr || !tensors->isArray()) {
        return specError("tensors", "tensors 缺失或不是数组", task);
    }
    std::int64_t tensorCount = 0;
    if (!asInt(member(root, "tensor_count"), &tensorCount)) {
        return specError("tensor_count", "tensor_count 缺失或不是整数", task);
    }
    if (tensorCount < 0 ||
        static_cast<std::uint64_t>(tensorCount) != tensors->arrayValue.size()) {
        return specError("tensor_count", "tensor_count 与 tensors 条数不一致", task);
    }
    std::unordered_map<std::string, DenseTensor> table;
    table.reserve(tensors->arrayValue.size());
    for (const compiler::json::Value& entry : tensors->arrayValue) {
        if (!entry.isObject()) {
            return specError("tensors", "tensors 条目不是 object", task);
        }
        DenseTensor t;
        if (!asString(member(entry, "name"), &t.name) || t.name.empty()) {
            return specError("tensors", "tensors 条目缺 name", task);
        }
        if (!asString(member(entry, "type"), &t.type)) {
            return specError(t.name, "tensor 缺 type", task);
        }
        std::int64_t typeId = -1;
        if (!asInt(member(entry, "type_id"), &typeId) || typeId < 0) {
            return specError(t.name, "tensor 缺 type_id", task);
        }
        t.type_id = static_cast<std::int32_t>(typeId);
        std::int64_t offset = -1;
        std::int64_t nbytes = -1;
        if (!asInt(member(entry, "offset"), &offset) || offset < 0) {
            return specError(t.name, "tensor offset 缺失或为负", task);
        }
        if (!asInt(member(entry, "nbytes"), &nbytes) || nbytes < 0) {
            return specError(t.name, "tensor nbytes 缺失或为负", task);
        }
        t.offset = static_cast<std::uint64_t>(offset);
        t.nbytes = static_cast<std::uint64_t>(nbytes);
        const compiler::json::Value* dims = member(entry, "dims");
        if (dims == nullptr || !dims->isArray() || dims->arrayValue.empty()) {
            return specError(t.name, "tensor dims 缺失或为空", task);
        }
        for (const compiler::json::Value& d : dims->arrayValue) {
            std::int64_t dv = -1;
            if (!asInt(&d, &dv) || dv < 0) {
                return specError(t.name, "tensor dims 含非整数或负值", task);
            }
            t.dims.push_back(static_cast<std::uint64_t>(dv));
        }
        std::string shardOf;
        if (!asString(member(entry, "shard"), &shardOf) || shardOf != shardName) {
            return specError(t.name, "tensor shard 与 shards[0].name 不一致", task);
        }
        if (t.offset > static_cast<std::uint64_t>(shardBytes) ||
            t.nbytes > static_cast<std::uint64_t>(shardBytes) - t.offset) {
            return specError(t.name, "tensor offset+nbytes 超出分片大小", task);
        }
        if (!table.emplace(t.name, t).second) {
            return specError(t.name, "tensor 名字重复", task);
        }
    }

    // GGUF 文件必须存在且大小等于 spec 的 shard bytes。
    std::error_code ec;
    const std::uint64_t fileSize = std::filesystem::file_size(gguf_path, ec);
    if (ec) {
        return ioError(gguf_path, "GGUF 文件不可访问：" + ec.message(), task);
    }
    if (fileSize != static_cast<std::uint64_t>(shardBytes)) {
        return specError("gguf_path",
                         "GGUF 文件大小 " + std::to_string(fileSize) + " 与 spec shards[0].bytes " +
                             std::to_string(shardBytes) + " 不一致",
                         task);
    }
    // GGUF 头扫描：spec 的 offset 相对张量数据区，data_base 由 GGUF 头求
    // （align_up(header_end, general.alignment)）；并核对 n_tensors 与
    // data_base+offset+nbytes 不越界。
    std::uint64_t dataBase = 0;
    std::uint64_t ggufTensors = 0;
    DenseStatus scan = scanGgufDataBase(gguf_path, fileSize, &dataBase, &ggufTensors, task);
    if (!scan.ok()) {
        return scan;
    }
    if (ggufTensors != static_cast<std::uint64_t>(tensorCount)) {
        return specError("gguf_path",
                         "GGUF 头 n_tensors " + std::to_string(ggufTensors) +
                             " 与 spec tensor_count " + std::to_string(tensorCount) + " 不一致",
                         task);
    }
    for (const auto& item : table) {
        const DenseTensor& t = item.second;
        if (dataBase > static_cast<std::uint64_t>(shardBytes) ||
            t.offset > static_cast<std::uint64_t>(shardBytes) - dataBase ||
            t.nbytes > static_cast<std::uint64_t>(shardBytes) - dataBase - t.offset) {
            return specError(t.name, "tensor 的 data_base+offset+nbytes 超出分片文件大小", task);
        }
    }

    DenseModel model;
    model.gguf_path = gguf_path;
    model.spec_path = spec_path;
    model.model_label = modelLabel;
    model.data_base = dataBase;
    model.geometry = g;

    struct TensorSpec {
        const char* name;
        DenseTensor* target;
    };
    const std::vector<std::uint64_t> dEmbd = {g.n_embd};
    const std::vector<std::uint64_t> dHead = {g.head_dim};
    const std::vector<std::uint64_t> dQ = {g.n_embd, qWidth};
    const std::vector<std::uint64_t> dKV = {g.n_embd, kvWidth};
    const std::vector<std::uint64_t> dOut = {qWidth, g.n_embd};
    const std::vector<std::uint64_t> dGateUp = {g.n_embd, g.n_ff};
    const std::vector<std::uint64_t> dDown = {g.n_ff, g.n_embd};

    struct Check {
        const char* name;
        DenseTensor* target;
        const char* typeName;
        std::int32_t typeId;
        const std::vector<std::uint64_t>* dims;
    };
    const Check checks[] = {
        {"blk.0.attn_norm.weight", &model.layer0_attn_norm, "F32", kTypeIdF32, &dEmbd},
        {"blk.0.attn_q.weight", &model.layer0_attn_q, "Q4_1", kTypeIdQ4_1, &dQ},
        {"blk.0.attn_k.weight", &model.layer0_attn_k, "Q4_1", kTypeIdQ4_1, &dKV},
        {"blk.0.attn_v.weight", &model.layer0_attn_v, "Q4_1", kTypeIdQ4_1, &dKV},
        {"blk.0.attn_q_norm.weight", &model.layer0_attn_q_norm, "F32", kTypeIdF32, &dHead},
        {"blk.0.attn_k_norm.weight", &model.layer0_attn_k_norm, "F32", kTypeIdF32, &dHead},
        {"blk.0.attn_output.weight", &model.layer0_attn_output, "Q4_1", kTypeIdQ4_1, &dOut},
        {"blk.0.ffn_norm.weight", &model.layer0_ffn_norm, "F32", kTypeIdF32, &dEmbd},
        {"blk.0.ffn_gate.weight", &model.layer0_ffn_gate, "Q4_1", kTypeIdQ4_1, &dGateUp},
        {"blk.0.ffn_up.weight", &model.layer0_ffn_up, "Q4_1", kTypeIdQ4_1, &dGateUp},
        {"blk.0.ffn_down.weight", &model.layer0_ffn_down, "Q4_1", kTypeIdQ4_1, &dDown},
    };
    for (const Check& c : checks) {
        DenseStatus st = requireTensor(table, c.name, c.target, task);
        if (!st.ok()) {
            return st;
        }
        st = validateTensor(*c.target, c.typeName, c.typeId, *c.dims, task);
        if (!st.ok()) {
            return st;
        }
    }
    {
        DenseStatus st = requireTensor(table, "token_embd.weight", &model.token_embd, task);
        if (!st.ok()) {
            return st;
        }
        if (model.token_embd.dims.size() != 2 || model.token_embd.dims[0] != g.n_embd ||
            model.token_embd.dims[1] == 0) {
            return specError("token_embd.weight",
                             "token_embd.weight 形状应为 [embedding_length, vocab_size]", task);
        }
        const std::vector<std::uint64_t> dEmbdVocab = {g.n_embd, model.token_embd.dims[1]};
        st = validateTensor(model.token_embd, "Q4_1", kTypeIdQ4_1, dEmbdVocab, task);
        if (!st.ok()) {
            return st;
        }
        if (model.token_embd.dims[1] > 0xFFFFFFFFull) {
            return specError("token_embd.weight", "vocab_size 超出 uint32 范围", task);
        }
        g.vocab_size = static_cast<std::uint32_t>(model.token_embd.dims[1]);
        model.geometry = g;
    }
    // F06.03：全局 output_norm.weight（F32 [n_embd]），final RMSNorm 权重。
    {
        DenseStatus st = requireTensor(table, "output_norm.weight", &model.output_norm, task);
        if (!st.ok()) {
            return st;
        }
        st = validateTensor(model.output_norm, "F32", kTypeIdF32, dEmbd, task);
        if (!st.ok()) {
            return st;
        }
    }
    // F06.02：校验全部 block_count 层（每层 11 个张量，blk.{l}.* 命名，类型/形状
    // 与 layer 0 相同几何）；layer 0 复用上面已校验的 layer0_* 字段。
    model.layers.resize(blockCount);
    {
        DenseLayer& l0 = model.layers[0];
        l0.attn_norm = model.layer0_attn_norm;
        l0.attn_q = model.layer0_attn_q;
        l0.attn_k = model.layer0_attn_k;
        l0.attn_v = model.layer0_attn_v;
        l0.attn_q_norm = model.layer0_attn_q_norm;
        l0.attn_k_norm = model.layer0_attn_k_norm;
        l0.attn_output = model.layer0_attn_output;
        l0.ffn_norm = model.layer0_ffn_norm;
        l0.ffn_gate = model.layer0_ffn_gate;
        l0.ffn_up = model.layer0_ffn_up;
        l0.ffn_down = model.layer0_ffn_down;
    }
    for (std::uint32_t l = 1; l < blockCount; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        DenseLayer& dl = model.layers[l];
        const std::string names[11] = {
            prefix + "attn_norm.weight",   prefix + "attn_q.weight",
            prefix + "attn_k.weight",      prefix + "attn_v.weight",
            prefix + "attn_q_norm.weight", prefix + "attn_k_norm.weight",
            prefix + "attn_output.weight", prefix + "ffn_norm.weight",
            prefix + "ffn_gate.weight",    prefix + "ffn_up.weight",
            prefix + "ffn_down.weight",
        };
        const Check layerChecks[] = {
            {names[0].c_str(), &dl.attn_norm, "F32", kTypeIdF32, &dEmbd},
            {names[1].c_str(), &dl.attn_q, "Q4_1", kTypeIdQ4_1, &dQ},
            {names[2].c_str(), &dl.attn_k, "Q4_1", kTypeIdQ4_1, &dKV},
            {names[3].c_str(), &dl.attn_v, "Q4_1", kTypeIdQ4_1, &dKV},
            {names[4].c_str(), &dl.attn_q_norm, "F32", kTypeIdF32, &dHead},
            {names[5].c_str(), &dl.attn_k_norm, "F32", kTypeIdF32, &dHead},
            {names[6].c_str(), &dl.attn_output, "Q4_1", kTypeIdQ4_1, &dOut},
            {names[7].c_str(), &dl.ffn_norm, "F32", kTypeIdF32, &dEmbd},
            {names[8].c_str(), &dl.ffn_gate, "Q4_1", kTypeIdQ4_1, &dGateUp},
            {names[9].c_str(), &dl.ffn_up, "Q4_1", kTypeIdQ4_1, &dGateUp},
            {names[10].c_str(), &dl.ffn_down, "Q4_1", kTypeIdQ4_1, &dDown},
        };
        for (const Check& c : layerChecks) {
            DenseStatus st = requireTensor(table, c.name, c.target, task);
            if (!st.ok()) {
                return st;
            }
            st = validateTensor(*c.target, c.typeName, c.typeId, *c.dims, task);
            if (!st.ok()) {
                return st;
            }
        }
    }
    *out = std::move(model);
    return okStatus(task);
}

DenseStatus load_layer0_weights(rt::BufferPool& pool, const DenseModel& model,
                                Layer0Weights* out, std::string_view task) {
    if (out == nullptr) {
        return invalidArg("out", "out 为空指针", task);
    }
    std::ifstream in(model.gguf_path, std::ios::binary);
    if (!in) {
        return ioError(model.gguf_path, "GGUF 文件不可打开", task);
    }
    Layer0Weights w;
    struct Entry {
        const DenseTensor* tensor;
        rt::BufferId* id;
    };
    const Entry entries[] = {
        {&model.layer0_attn_norm, &w.attn_norm},
        {&model.layer0_attn_q, &w.attn_q},
        {&model.layer0_attn_k, &w.attn_k},
        {&model.layer0_attn_v, &w.attn_v},
        {&model.layer0_attn_q_norm, &w.attn_q_norm},
        {&model.layer0_attn_k_norm, &w.attn_k_norm},
        {&model.layer0_attn_output, &w.attn_output},
        {&model.layer0_ffn_norm, &w.ffn_norm},
        {&model.layer0_ffn_gate, &w.ffn_gate},
        {&model.layer0_ffn_up, &w.ffn_up},
        {&model.layer0_ffn_down, &w.ffn_down},
    };
    for (const Entry& e : entries) {
        const DenseStatus st = uploadTensor(in, pool, model, *e.tensor, e.id, task);
        if (!st.ok()) {
            release_layer0_weights(pool, &w);
            return st;
        }
    }
    *out = w;
    return okStatus(task);
}

void release_layer0_weights(rt::BufferPool& pool, Layer0Weights* weights) {
    if (weights == nullptr) {
        return;
    }
    rt::BufferId* ids[] = {&weights->attn_norm,  &weights->attn_q,     &weights->attn_k,
                           &weights->attn_v,     &weights->attn_q_norm, &weights->attn_k_norm,
                           &weights->attn_output, &weights->ffn_norm,   &weights->ffn_gate,
                           &weights->ffn_up,     &weights->ffn_down};
    for (rt::BufferId* id : ids) {
        if (*id != 0) {
            pool.release(*id, "engine.dense.weights");
            *id = 0;
        }
    }
}

// ---- F06.dense.stack.01：全部层权重 / 每层 KvSession / run_layers ----

DenseStatus load_dense_weights(rt::BufferPool& pool, const DenseModel& model,
                               DenseWeights* out, std::string_view task) {
    if (out == nullptr) {
        return invalidArg("out", "out 为空指针", task);
    }
    if (model.layers.empty()) {
        return invalidArg("model", "model.layers 为空（未 load_dense_model）", task);
    }
    std::ifstream in(model.gguf_path, std::ios::binary);
    if (!in) {
        return ioError(model.gguf_path, "GGUF 文件不可打开", task);
    }
    DenseWeights w;
    w.layers.resize(model.layers.size());
    for (std::size_t l = 0; l < model.layers.size(); ++l) {
        const DenseLayer& lt = model.layers[l];
        LayerWeights& lw = w.layers[l];
        struct Entry {
            const DenseTensor* tensor;
            rt::BufferId* id;
        };
        const Entry entries[] = {
            {&lt.attn_norm, &lw.attn_norm},
            {&lt.attn_q, &lw.attn_q},
            {&lt.attn_k, &lw.attn_k},
            {&lt.attn_v, &lw.attn_v},
            {&lt.attn_q_norm, &lw.attn_q_norm},
            {&lt.attn_k_norm, &lw.attn_k_norm},
            {&lt.attn_output, &lw.attn_output},
            {&lt.ffn_norm, &lw.ffn_norm},
            {&lt.ffn_gate, &lw.ffn_gate},
            {&lt.ffn_up, &lw.ffn_up},
            {&lt.ffn_down, &lw.ffn_down},
        };
        for (const Entry& e : entries) {
            const DenseStatus st = uploadTensor(in, pool, model, *e.tensor, e.id, task);
            if (!st.ok()) {
                release_dense_weights(pool, &w);
                return st;
            }
        }
    }
    // F06.03：全局张量 output_norm（F32 [n_embd]，final RMSNorm 权重）与
    // token_embd（Q4_1 tied 输出头，rows=vocab_size、n=n_embd 行主序）。
    {
        const DenseStatus st =
            uploadTensor(in, pool, model, model.output_norm, &w.output_norm, task);
        if (!st.ok()) {
            release_dense_weights(pool, &w);
            return st;
        }
    }
    {
        const DenseStatus st =
            uploadTensor(in, pool, model, model.token_embd, &w.token_embd, task);
        if (!st.ok()) {
            release_dense_weights(pool, &w);
            return st;
        }
    }
    *out = std::move(w);
    return okStatus(task);
}

void release_dense_weights(rt::BufferPool& pool, DenseWeights* weights) {
    if (weights == nullptr) {
        return;
    }
    for (LayerWeights& lw : weights->layers) {
        Layer0Weights tmp;
        tmp.attn_norm = lw.attn_norm;
        tmp.attn_q = lw.attn_q;
        tmp.attn_k = lw.attn_k;
        tmp.attn_v = lw.attn_v;
        tmp.attn_q_norm = lw.attn_q_norm;
        tmp.attn_k_norm = lw.attn_k_norm;
        tmp.attn_output = lw.attn_output;
        tmp.ffn_norm = lw.ffn_norm;
        tmp.ffn_gate = lw.ffn_gate;
        tmp.ffn_up = lw.ffn_up;
        tmp.ffn_down = lw.ffn_down;
        release_layer0_weights(pool, &tmp);
        lw = LayerWeights{};
    }
    weights->layers.clear();
    if (weights->output_norm != 0) {
        pool.release(weights->output_norm, "engine.dense.weights");
        weights->output_norm = 0;
    }
    if (weights->token_embd != 0) {
        pool.release(weights->token_embd, "engine.dense.weights");
        weights->token_embd = 0;
    }
}

DenseStatus run_layer0(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                       const DenseModel& model, const Layer0Weights& weights,
                       const float* input, std::size_t inputFloats, std::uint32_t seq_len,
                       float* output, std::size_t outputFloats, Layer0Outputs* outputs,
                       std::string_view task) {
    const Layer0Geometry& g = model.geometry;
    if (input == nullptr || output == nullptr) {
        return invalidArg(input == nullptr ? "input" : "output", "输入/输出指针为空", task);
    }
    if (seq_len == 0) {
        return invalidArg("seq_len", "seq_len 必须 >= 1", task);
    }
    if (seq_len > g.context_length) {
        return invalidArg("seq_len",
                          "seq_len " + std::to_string(seq_len) + " 超过 context_length " +
                              std::to_string(g.context_length),
                          task);
    }
    if (g.n_embd == 0 || g.n_ff == 0 || g.head_dim == 0) {
        return invalidArg("geometry", "模型几何无效（未 load_dense_model）", task);
    }
    if (weights.attn_norm == 0 || weights.attn_q == 0 || weights.attn_k == 0 ||
        weights.attn_v == 0 || weights.attn_q_norm == 0 || weights.attn_k_norm == 0 ||
        weights.attn_output == 0 || weights.ffn_norm == 0 || weights.ffn_gate == 0 ||
        weights.ffn_up == 0 || weights.ffn_down == 0) {
        return invalidArg("weights", "权重缓冲未加载（weights 含 0 句柄）", task);
    }
    // 容量校验（找茬 N1）：input/output 至少 seq_len·n_embd 个 f32，不足则
    // 在读写任何元素之前拒收（不越界）。
    const std::uint64_t requiredEmb =
        static_cast<std::uint64_t>(seq_len) * static_cast<std::uint64_t>(g.n_embd);
    if (static_cast<std::uint64_t>(inputFloats) < requiredEmb) {
        return invalidArg("input",
                          "input 缓冲容量不足：需要 " + std::to_string(requiredEmb) +
                              " 个 f32（seq_len=" + std::to_string(seq_len) + " × n_embd=" +
                              std::to_string(g.n_embd) + "），实为 " +
                              std::to_string(inputFloats),
                          task);
    }
    if (static_cast<std::uint64_t>(outputFloats) < requiredEmb) {
        return invalidArg("output",
                          "output 缓冲容量不足：需要 " + std::to_string(requiredEmb) +
                              " 个 f32（seq_len=" + std::to_string(seq_len) + " × n_embd=" +
                              std::to_string(g.n_embd) + "），实为 " +
                              std::to_string(outputFloats),
                          task);
    }
    // 按 T 计算的内部必需缓冲：元素数在 64 位下检查不溢出 uint32 下标与
    // 单块分配上限（MSL 用 uint 下标，E04/attention 同口径 2^32−1）。
    {
        const std::uint64_t maxElems = 0xFFFFFFFFull;
        const std::uint64_t qWidth = static_cast<std::uint64_t>(g.n_heads) * g.head_dim;
        const std::uint64_t kvWidth = static_cast<std::uint64_t>(g.n_kv_heads) * g.head_dim;
        const std::uint64_t perT = requiredEmb;
        const std::uint64_t perQ = static_cast<std::uint64_t>(seq_len) * qWidth;
        const std::uint64_t perKV = static_cast<std::uint64_t>(seq_len) * kvWidth;
        const std::uint64_t perFF = static_cast<std::uint64_t>(seq_len) * g.n_ff;
        const std::uint64_t kvState = 2ull * g.n_kv_heads * seq_len * g.head_dim;
        if (perT > maxElems || perQ > maxElems || perKV > maxElems || perFF > maxElems ||
            kvState > maxElems) {
            return invalidArg("seq_len",
                              "seq_len 使按 T 计算的内部缓冲元素数超过 uint32 下标上限",
                              task);
        }
    }

    LayerWeights lw;
    lw.attn_norm = weights.attn_norm;
    lw.attn_q = weights.attn_q;
    lw.attn_k = weights.attn_k;
    lw.attn_v = weights.attn_v;
    lw.attn_q_norm = weights.attn_q_norm;
    lw.attn_k_norm = weights.attn_k_norm;
    lw.attn_output = weights.attn_output;
    lw.ffn_norm = weights.ffn_norm;
    lw.ffn_gate = weights.ffn_gate;
    lw.ffn_up = weights.ffn_up;
    lw.ffn_down = weights.ffn_down;
    // F06.01 单层路径：自建临时 kv_state [2, n_kv_heads, T, head_dim]（不依赖 F05），
    // rt::attention_prefill(max_ctx=T, pos_start=0)；算子链与 F06.02 共用 run_layer_core。
    const AttentionPrefillFn prefill = [&](rt::BufferId q, rt::BufferId k, rt::BufferId v,
                                           rt::BufferId out,
                                           std::uint32_t seqLen) -> DenseStatus {
        const std::uint64_t count = 2ull * g.n_kv_heads * seqLen * g.head_dim;
        rt::BufferDesc desc;
        desc.bytes = static_cast<rt::Bytes>(count) * sizeof(float);
        desc.access = rt::Access::ReadWrite;
        rt::BufferId kvBuf = 0;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status alloc = pool.allocate(desc, kvBuf, ptr, outBytes, task);
        if (alloc.code != rt::Status::Code::Ok) {
            return runtimeError(alloc, "buffers", task);
        }
        std::memset(ptr, 0, static_cast<std::size_t>(desc.bytes));
        const rt::Status rs =
            rt::attention_prefill(cache, queues, q, k, v, kvBuf, out, g.n_heads, g.n_kv_heads,
                                  g.head_dim, seqLen, 0u, seqLen, g.attention_scale, task);
        pool.release(kvBuf, "engine.dense.tmp");
        if (rs.code != rt::Status::Code::Ok) {
            return runtimeError(rs, "attention_prefill", task);
        }
        return okStatus(task);
    };
    return run_layer_core(cache, queues, pool, model, lw, 0u, input, seq_len, output, outputs,
                          prefill, task);
}

DenseStatus run_layer0(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                       const DenseModel& model, const Layer0Weights& weights,
                       const float* input, std::uint32_t seq_len, float* output,
                       Layer0Outputs* outputs, std::string_view task) {
    // 兼容旧签名：无容量信息 → 容量按无限处理（不校验容量）；新代码用带容量
    // 重载（见 dense.hpp 注释）。
    constexpr std::size_t kUnbounded = (std::numeric_limits<std::size_t>::max)();
    return run_layer0(cache, queues, pool, model, weights, input, kUnbounded, seq_len, output,
                      kUnbounded, outputs, task);
}

DenseStatus gather_embedding(const DenseModel& model, const std::uint32_t* token_ids,
                             std::uint32_t count, float* out, std::string_view task) {
    const Layer0Geometry& g = model.geometry;
    if (count == 0) {
        return invalidArg("count", "count 必须 >= 1", task);
    }
    if (token_ids == nullptr || out == nullptr) {
        return invalidArg(token_ids == nullptr ? "token_ids" : "out", "指针为空", task);
    }
    const DenseTensor& t = model.token_embd;
    if (t.type_id != kTypeIdQ4_1 || t.dims.size() != 2 || t.dims[0] != g.n_embd ||
        t.dims[1] == 0) {
        return invalidArg("token_embd", "token_embd 张量表无效（未 load_dense_model）", task);
    }
    const std::uint32_t rowBytes =
        static_cast<std::uint32_t>(rt::q4_1_row_bytes(static_cast<std::uint32_t>(t.dims[0])));
    std::ifstream in(model.gguf_path, std::ios::binary);
    if (!in) {
        return ioError(model.gguf_path, "GGUF 文件不可打开", task);
    }
    std::vector<std::uint8_t> row(rowBytes);
    for (std::uint32_t i = 0; i < count; ++i) {
        if (token_ids[i] >= t.dims[1]) {
            return invalidArg("token_ids",
                              "token id " + std::to_string(token_ids[i]) + " 越界（vocab_size=" +
                                  std::to_string(t.dims[1]) + "）",
                              task);
        }
        const std::uint64_t offset = model.data_base + t.offset +
                                     static_cast<std::uint64_t>(token_ids[i]) * rowBytes;
        if (!readRange(in, offset, rowBytes, row.data())) {
            return ioError(model.gguf_path,
                           "读取 token_embd 行失败（token " + std::to_string(token_ids[i]) + "）",
                           task);
        }
        if (!rt::q4_1_dequantize_row(row.data(), row.size(), g.n_embd,
                                     out + static_cast<std::size_t>(i) * g.n_embd)) {
            return invalidArg("token_embd", "token_embd 行 Q4_1 解码失败", task);
        }
    }
    return okStatus(task);
}

DenseStatus run_final(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                      const DenseModel& model, const DenseWeights& weights, const float* hidden,
                      std::uint32_t seq_len, float* logits, float* finalNormOut,
                      std::string_view task) {
    const Layer0Geometry& g = model.geometry;
    if (hidden == nullptr || logits == nullptr) {
        return invalidArg(hidden == nullptr ? "hidden" : "logits", "输入/输出指针为空", task);
    }
    if (seq_len == 0) {
        return invalidArg("seq_len", "seq_len 必须 >= 1", task);
    }
    if (seq_len > g.context_length) {
        return invalidArg("seq_len",
                          "seq_len " + std::to_string(seq_len) + " 超过 context_length " +
                              std::to_string(g.context_length),
                          task);
    }
    if (g.n_embd == 0 || g.vocab_size == 0) {
        return invalidArg("geometry", "模型几何无效（未 load_dense_model）", task);
    }
    if (weights.output_norm == 0 || weights.token_embd == 0) {
        return invalidArg("weights", "output_norm/token_embd 权重缓冲未加载（含 0 句柄）", task);
    }

    const std::uint32_t T = seq_len;
    const std::uint32_t n_embd = g.n_embd;
    const std::uint32_t vocab = g.vocab_size;
    const std::size_t embCount = static_cast<std::size_t>(T) * n_embd;
    const std::size_t logitCount = static_cast<std::size_t>(T) * vocab;

    TempAlloc tmp;
    tmp.pool = &pool;

    // 暂存缓冲：rmsnorm 逐 token 用 stageA/B，长度取 max(2048, n_embd)。
    std::size_t stageCount = kSwiGLUChunk;
    if (n_embd > stageCount) {
        stageCount = n_embd;
    }
    Stages s;
    DenseStatus st = allocStages(tmp, stageCount, &s, task);
    if (!st.ok()) {
        return st;
    }

    // 1) final_norm = rmsnorm(hidden, eps) * output_norm.weight（逐 token，
    //    n=n_embd=896 ≤ 2049；权重直接乘存储值，不折叠 1+delta，§14.7 第 7 条）。
    std::vector<float> finalNorm(embCount, 0.0f);
    st = rmsnormRows(cache, queues, s, hidden, finalNorm.data(), T, n_embd, weights.output_norm,
                     g.rms_eps, task);
    if (!st.ok()) {
        return st;
    }
    if (finalNormOut != nullptr) {
        std::memcpy(finalNormOut, finalNorm.data(), embCount * sizeof(float));
    }

    // 2) 输出头投影（tied token_embd：W 行主序 [rows=vocab_size, n=n_embd]；
    //    T=1 走 gemv_q4_1、T>1 走 gemm_q4_1）。
    rt::BufferId xBuf = 0;
    rt::BufferId yBuf = 0;
    float* xPtr = nullptr;
    float* yPtr = nullptr;
    st = tmp.allocFloats(embCount, &xBuf, &xPtr, "buffers", task);
    if (!st.ok()) {
        return st;
    }
    st = tmp.allocFloats(logitCount, &yBuf, &yPtr, "buffers", task);
    if (!st.ok()) {
        return st;
    }
    std::memcpy(xPtr, finalNorm.data(), embCount * sizeof(float));
    rt::Status rs;
    if (T == 1) {
        rs = rt::gemv_q4_1(cache, queues, weights.token_embd, xBuf, yBuf, n_embd, vocab, nullptr,
                           task);
    } else {
        rs = rt::gemm_q4_1(cache, queues, weights.token_embd, xBuf, yBuf, n_embd, vocab, T,
                           nullptr, task);
    }
    if (rs.code != rt::Status::Code::Ok) {
        return runtimeError(rs, "output_head", task);
    }
    std::memcpy(logits, yPtr, logitCount * sizeof(float));
    return okStatus(task);
}

}  // namespace engine
