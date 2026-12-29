// engine/qwen4exp.cpp —— G09：Qwen4 混合架构总装实现。
//
// 权威设计：docs/engine/design/G-engine.md v2 §1.3 / §2.1 / §2.2 / §2.4 / §3.2 /
// §3.3 / §4 / §5.1 / §5.2 / §7.2 G09 行 / §10.2-⑯ / §11。
//
// 布线契约（各模块头 docstring 为权威，G09 只做接线）：
//   - G02：hc_mix / hc_combine 布局 [T, hc, n_embd]；attn 侧与 ffn 侧各自
//     mix/combine；PLE 只在 PLE 层、attn mix 之前注入；输出头最终 mix
//     w_inject=0 只产 mixed。
//   - G03/G04：GDN 输入变换 → 短卷积（无膨胀、历史 3 步）→ q/k/v 准备
//     （CPU，L2 归一 + q/k 周期重复 h%n_k_heads）→ 递推（单 token AR，逐
//     token 循环、state 双缓冲交换）→ 门控归一（CPU）→ ssm_out gemm。
//   - G05/G06：QSA raw k 写 indexer cache →（每个查询 token）qsa_pool（只
//     整块）→ pooled 结果做 indexer_k_norm + IMROPE（位置 block*ratio）→
//     qsa_score → qsa_select（同分低 index）→ qsa_sparse_attn（因果 ∩ 选中，
//     kq_scale 恒 1/16，不重排/不去重选中集合）。
//   - G07/G08：moe_route → moe_experts（expert_ids/weights 0 基、顺序=权重
//     顺序=累加顺序，不排序不去重）。
//   - G00-tok / PLE：PLE 表 IQ4_NL 按行 CPU 解码（16 行 × head_dim）；
//     token_embd Q8_0 按行 CPU 解码后重复 hc 条流。
//
// 数值路径说明（G09 验收允许的简化，均记录在 REPORT）：
//   - 中间 readback（q/gate 拆包、indexer 打分、recall 等）在 CPU 上进行
//     （BufferPool 全部 Shared 存储，模块入口 wait 后才读）；CPU 端逐点运算
//     用 float（expf / 除法），与 ggml f32 逐点路径同量级。
//   - T>1 的 ATTN 层按 token 顺序逐个调 attention_qsa_prefill（seq_len=1），
//     与 1.1.1 的 batch prefill 数学等价（因果 mask 下逐 token 与整块同值）。
//   - HW 层 ATTN 的 Q/K 归一 + IMROPE 走 E04 rt::grouped_rmsnorm /
//     rt::rope（n_heads*head_dim ≤ 2049 分块，主模型按 8 头一片）。
#include "qwen4exp.hpp"

#include "attention.hpp"
#include "buffer.hpp"
#include "gemm.hpp"
#include "gemv.hpp"
#include "kernels.hpp"
#include "pipeline.hpp"
#include "q4_1_cpu.hpp"
#include "qwen4exp_kernels_hc.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "force_baseline.hpp"
#include "h05_switch.hpp"
#include "qwen4exp_precision.hpp"  // K03：分层精度实验开关（默认全关）
#include "qwen4exp_kernels_qsa.hpp"
#include "qwen4exp_overmem.hpp"  // VC04：超内存预检 / allocAndRead 拆分
#include "qwen4exp_profile.hpp"  // v2 埋点（QWEN4EXP_PROFILE；默认关零开销）
#include "h06_switch.hpp"        // 批1：H06 grouped 开关（与超内存槽位路径互斥判定）
#include "deferred_batch.hpp"    // 超内存路径延迟批次（提交-延迟等待）
#include "vd01_switch.hpp"       // 批4：VD01 同步按需读开关（显式同步路径 / 回退终点）
#include "qwen4exp_guard.hpp"    // VC03-2：§6.1 纯预算函数 guardSolveSlotBudget（准入反算 N）
#include "qwen4exp_scheduler.hpp"  // J04a：generate 的 QWEN4EXP_SCHEDULER=1 路径
#include "profile.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <cctype>
#include <vector>
#include <memory>  // B2d(c)：std::unique_ptr<rt::VESlotPool> 出参

namespace engine {
namespace {

// ---------------------------------------------------------------------------
// 状态辅助
// ---------------------------------------------------------------------------

HybridStatus okStatus(std::string_view task) {
    HybridStatus st;
    st.task = std::string(task);
    return st;
}

HybridStatus invalidArg(const std::string& object, std::string message, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::InvalidArgument;
    st.stage = "engine";
    st.object = object;
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

HybridStatus capacity(const std::string& object, std::string message, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::CapacityExceeded;
    st.stage = "engine";
    st.object = object;
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

HybridStatus ioError(const std::string& object, std::string message, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::IoError;
    st.stage = "io";
    st.object = object;
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

HybridStatus specError(const std::string& object, std::string message, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::SpecError;
    st.stage = "spec";
    st.object = object;
    st.task = std::string(task);
    st.message = std::move(message);
    return st;
}

HybridStatus runtimeError(const rt::Status& rs, const std::string& object, std::string_view task) {
    HybridStatus st;
    st.code = HybridCode::RuntimeError;
    st.stage = rs.stage.empty() ? "runtime" : rs.stage;
    st.object = object;
    st.task = std::string(task);
    st.message = rs.message;
    st.runtime = rs;
    return st;
}

HybridStatus fromHc(const Qwen4expStatus& s, std::string_view task) {
    if (s.ok()) return okStatus(task);
    HybridStatus st;
    st.stage = s.stage;
    st.object = s.object;
    st.task = std::string(task);
    st.message = s.message;
    st.runtime = s.runtime;
    if (s.code == Qwen4expCode::InvalidArgument && s.runtime.code == rt::Status::Code::Ok) {
        st.code = HybridCode::InvalidArgument;
        st.stage = "engine";
    } else {
        st.code = HybridCode::RuntimeError;
    }
    return st;
}

HybridStatus fromGdn(const GdnStatus& s, std::string_view task) {
    if (s.ok()) return okStatus(task);
    HybridStatus st;
    st.stage = s.stage;
    st.object = s.object;
    st.task = std::string(task);
    st.message = s.message;
    st.code = s.code == GdnCode::InvalidArgument ? HybridCode::InvalidArgument
                                                 : HybridCode::RuntimeError;
    return st;
}

HybridStatus fromQsa(const QsaStatus& s, std::string_view task) {
    if (s.ok()) return okStatus(task);
    HybridStatus st;
    st.stage = s.stage;
    st.object = s.object;
    st.task = std::string(task);
    st.message = s.message;
    st.runtime = s.runtime;
    st.code = s.code == QsaCode::InvalidArgument ? HybridCode::InvalidArgument
                                                 : HybridCode::RuntimeError;
    return st;
}

HybridStatus fromMoe(const MoeStatus& s, std::string_view task) {
    if (s.ok()) return okStatus(task);
    HybridStatus st;
    st.stage = s.stage;
    st.object = s.object;
    st.task = std::string(task);
    st.message = s.message;
    st.runtime = s.runtime;
    st.code = s.code == MoeCode::InvalidArgument ? HybridCode::InvalidArgument
                                                 : HybridCode::RuntimeError;
    return st;
}

// ---------------------------------------------------------------------------
// dtype 映射与解码辅助
// ---------------------------------------------------------------------------

bool weight_dtype_from_name(const std::string& name, WeightDtype* out) {
    if (name == "F32") {
        *out = WeightDtype::F32;
    } else if (name == "BF16") {
        *out = WeightDtype::BF16;
    } else if (name == "Q8_0") {
        *out = WeightDtype::Q8_0;
    } else if (name == "IQ4_NL") {
        *out = WeightDtype::IQ4_NL;
    } else if (name == "Q4_K") {
        *out = WeightDtype::Q4_K;
    } else if (name == "Q4_1") {
        *out = WeightDtype::Q4_1;
    } else {
        return false;
    }
    return true;
}

bool gdn_type_from_name(const std::string& name, GdnWeightType* out) {
    if (name == "F32") {
        *out = GdnWeightType::F32;
    } else if (name == "BF16") {
        *out = GdnWeightType::BF16;
    } else if (name == "Q8_0") {
        *out = GdnWeightType::Q8_0;
    } else {
        return false;
    }
    return true;
}

constexpr float kIq4NlLut[16] = {-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f,
                                 -22.0f,  -10.0f,  1.0f,   13.0f,  25.0f,  38.0f,
                                 53.0f,   69.0f,   89.0f,  113.0f};

// Q8_0 一行解码：n 个元素（n 是 32 的整数倍），row 指向该行量化字节。
void decode_q8_0_row(const std::uint8_t* row, std::uint32_t n, float* out) {
    const std::uint32_t n_blocks = n / 32u;
    for (std::uint32_t b = 0; b < n_blocks; ++b) {
        const std::uint8_t* p = row + static_cast<std::size_t>(b) * 34u;
        std::uint16_t bits = static_cast<std::uint16_t>(p[0]) |
                             static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8);
        const float d = rt::q4_1_fp16_to_float(bits);
        const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + 2);
        for (std::uint32_t j = 0; j < 32u; ++j) {
            out[b * 32u + j] = static_cast<float>(q[j]) * d;
        }
    }
}

// IQ4_NL 一行解码：n 个元素（32 的整数倍），row 指向该行量化字节。
void decode_iq4_nl_row(const std::uint8_t* row, std::uint32_t n, float* out) {
    const std::uint32_t n_blocks = n / 32u;
    for (std::uint32_t b = 0; b < n_blocks; ++b) {
        const std::uint8_t* p = row + static_cast<std::size_t>(b) * 18u;
        std::uint16_t bits = static_cast<std::uint16_t>(p[0]) |
                             static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8);
        const float d = rt::q4_1_fp16_to_float(bits);
        const std::uint8_t* qs = p + 2;
        for (std::uint32_t j = 0; j < 16u; ++j) {
            out[b * 32u + j] = d * kIq4NlLut[qs[j] & 0x0Fu];
            out[b * 32u + 16u + j] = d * kIq4NlLut[qs[j] >> 4];
        }
    }
}

// ---------------------------------------------------------------------------
// 临时缓冲管理（BufferPool 借还）
// ---------------------------------------------------------------------------

struct Scratch {
    rt::BufferPool& pool;
    std::vector<rt::BufferId> ids;
    bool keep_on_error = false;

    explicit Scratch(rt::BufferPool& p) : pool(p) {}

    HybridStatus alloc(std::uint64_t bytes, const std::string& name, std::string_view task,
                       rt::BufferId* outId, void** outPtr = nullptr) {
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = pool.allocate(desc, id, ptr, outBytes, task);
        if (st.code != rt::Status::Code::Ok) {
            return runtimeError(st, name, task);
        }
        ids.push_back(id);
        if (outId != nullptr) *outId = id;
        if (outPtr != nullptr) *outPtr = ptr;
        return okStatus(task);
    }

    void adopt(rt::BufferId id) {
        if (id != 0) ids.push_back(id);
    }

    // 失败后调用：若错误来自在途（Timeout），保留缓冲不释放；否则立即归还。
    void finishError(bool inFlight) {
        if (inFlight) {
            ids.clear();
            return;
        }
        releaseAll();
    }

    void releaseAll() {
        for (rt::BufferId id : ids) {
            if (id != 0) pool.release(id, "g09.hybrid");
        }
        ids.clear();
    }

    ~Scratch() { releaseAll(); }
};

bool statusInFlight(const HybridStatus& st) {
    return st.runtime.code == rt::Status::Code::Timeout ||
           st.runtime.code == rt::Status::Code::Cancelled;
}

// ---------------------------------------------------------------------------
// GGUF 头扫描（求张量数据区起点；不解释 KV 语义）
// ---------------------------------------------------------------------------

constexpr std::uint32_t kGgufVersion = 3;
constexpr std::uint32_t kGgufMaxDims = 8;

class HeaderReader {
  public:
    HeaderReader(std::ifstream& in, std::uint64_t fileSize) : in_(in), size_(fileSize) {}

    bool readBytes(void* dst, std::uint64_t n) {
        if (n > size_ - pos_) return false;
        if (n > 0) {
            in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
            if (in_.gcount() != static_cast<std::streamsize>(n)) return false;
        }
        pos_ += n;
        return true;
    }

    bool skip(std::uint64_t n) {
        if (n > size_ - pos_) return false;
        if (n > 0) {
            in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
            if (!in_) return false;
        }
        pos_ += n;
        return true;
    }

    bool u32(std::uint32_t* out) {
        unsigned char b[4] = {0, 0, 0, 0};
        if (!readBytes(b, 4)) return false;
        *out = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8) |
               (static_cast<std::uint32_t>(b[2]) << 16) |
               (static_cast<std::uint32_t>(b[3]) << 24);
        return true;
    }

    bool u64(std::uint64_t* out) {
        std::uint32_t lo = 0, hi = 0;
        if (!u32(&lo) || !u32(&hi)) return false;
        *out = static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
        return true;
    }

    bool skipString() {
        std::uint64_t len = 0;
        if (!u64(&len) || len > (1ull << 20)) return false;
        return skip(len);
    }

    std::uint64_t pos() const { return pos_; }

  private:
    std::ifstream& in_;
    std::uint64_t size_;
    std::uint64_t pos_ = 0;
};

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
            if (!r.u32(&v)) return false;
            recordInt(v);
            return true;
        }
        case 5: {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return false;
            recordInt(static_cast<std::int32_t>(v));
            return true;
        }
        case 6:
            return r.skip(4);
        case 8:
            return r.skipString();
        case 9: {
            std::uint32_t elemType = 0;
            std::uint64_t count = 0;
            if (!r.u32(&elemType) || !r.u64(&count)) return false;
            if (elemType == 8) {
                for (std::uint64_t i = 0; i < count; ++i) {
                    if (!r.skipString()) return false;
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
            if (count > std::numeric_limits<std::uint64_t>::max() / elemSize) return false;
            return r.skip(count * elemSize);
        }
        case 10: {
            std::uint64_t v = 0;
            if (!r.u64(&v)) return false;
            recordInt(v);
            return true;
        }
        case 11: {
            std::uint64_t v = 0;
            if (!r.u64(&v)) return false;
            recordInt(static_cast<std::int64_t>(v));
            return true;
        }
        case 12:
            return r.skip(8);
        default:
            return false;
    }
}

// 打开一个分片并求数据区起点。
struct ShardFile {
    std::ifstream in;
    std::uint64_t data_base = 0;
    std::uint64_t file_size = 0;
    // 段地址换算所需（VE01 固定槽位池 bindSegment 用；默认路径不读这两字段，off 逐位不变）。
    std::uint64_t header_end = 0;
    std::uint64_t alignment = 0;

    bool readAt(std::uint64_t offset, void* dst, std::uint64_t len) {
        if (!in) return false;
        in.clear();
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!in) return false;
        in.read(static_cast<char*>(dst), static_cast<std::streamsize>(len));
        return in.gcount() == static_cast<std::streamsize>(len);
    }
};

HybridStatus openShard(const std::string& path, ShardFile& out, std::string_view task) {
    std::error_code ec;
    const std::uint64_t fileSize = std::filesystem::file_size(path, ec);
    if (ec) {
        return ioError(path, "分片不可访问：" + ec.message(), task);
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return ioError(path, "分片不可打开", task);
    }
    HeaderReader r(in, fileSize);
    unsigned char magic[4] = {0, 0, 0, 0};
    if (!r.readBytes(magic, 4) || magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' ||
        magic[3] != 'F') {
        return specError(path, "GGUF magic 不是 GGUF", task);
    }
    std::uint32_t version = 0;
    std::uint64_t nTensors = 0, nKv = 0;
    if (!r.u32(&version) || !r.u64(&nTensors) || !r.u64(&nKv)) {
        return specError(path, "GGUF 头被截断", task);
    }
    if (version != kGgufVersion) {
        return specError(path, "不支持的 GGUF 版本 " + std::to_string(version), task);
    }
    std::uint64_t alignment = 0;
    bool sawAlignment = false;
    for (std::uint64_t i = 0; i < nKv; ++i) {
        std::uint64_t keyLen = 0;
        if (!r.u64(&keyLen) || keyLen > (1ull << 20)) {
            return specError(path, "GGUF KV 键被截断", task);
        }
        std::string key;
        key.resize(static_cast<std::size_t>(keyLen));
        if (keyLen > 0 && !r.readBytes(key.data(), keyLen)) {
            return specError(path, "GGUF KV 键被截断", task);
        }
        std::uint32_t vtype = 0;
        if (!r.u32(&vtype)) {
            return specError(path, "GGUF KV 类型被截断", task);
        }
        const bool isAlignment = key == "general.alignment";
        if (!skipGgufValue(r, vtype, isAlignment ? &alignment : nullptr,
                           isAlignment ? &sawAlignment : nullptr)) {
            return specError(path, "GGUF KV 值无法解析（key=" + key + "）", task);
        }
    }
    for (std::uint64_t i = 0; i < nTensors; ++i) {
        if (!r.skipString()) return specError(path, "GGUF 张量目录被截断", task);
        std::uint32_t nDims = 0;
        if (!r.u32(&nDims) || nDims > kGgufMaxDims) {
            return specError(path, "GGUF 张量维度数非法", task);
        }
        if (!r.skip(static_cast<std::uint64_t>(nDims) * 8ull)) {
            return specError(path, "GGUF 张量 dims 被截断", task);
        }
        std::uint32_t type = 0;
        std::uint64_t offset = 0;
        if (!r.u32(&type) || !r.u64(&offset)) {
            return specError(path, "GGUF 张量目录被截断", task);
        }
    }
    const std::uint64_t headerEnd = r.pos();
    if (!sawAlignment || alignment == 0) alignment = 32;
    if (alignment > (1ull << 20)) {
        return specError(path, "general.alignment 过大", task);
    }
    const std::uint64_t base = ((headerEnd + alignment - 1) / alignment) * alignment;
    if (base > fileSize) {
        return specError(path, "GGUF 数据区起点超过文件大小", task);
    }
    out.in = std::move(in);
    out.data_base = base;
    out.file_size = fileSize;
    out.header_end = headerEnd;
    out.alignment = alignment;
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// 张量上传（按 plan 条目）
// ---------------------------------------------------------------------------

struct LoadCtx {
    rt::BufferPool* pool = nullptr;
    std::vector<ShardFile> shards;
};

HybridStatus allocAndRead(LoadCtx& lc, const Qwen4expTensor& t, rt::BufferId* outId,
                          void** outPtr, std::string_view task,
                          OverMemReservationLedger* reserve = nullptr) {
    // VC04（architecture.md §2.1「预留与权重填充分开」）：默认路径（reserve==nullptr）
    // 与拆分前逐位一致（先分配后读取）；超内存路径先登记预留、再分配读取，任一步
    // 失败回滚预留登记，不留下半预留态。B2d（VE01 固定槽位池）接入后本登记接缝
    // 改为槽位预留；本步不改 BufferPool 语义。
    if (reserve != nullptr) {
        overmem_reserve_add(reserve, t.nbytes);
    }
    ShardFile& sf = lc.shards.at(t.shard_index);
    rt::BufferDesc desc;
    desc.bytes = t.nbytes;
    desc.access = rt::Access::ReadWrite;
    rt::BufferId id = 0;
    void* ptr = nullptr;
    rt::Bytes outBytes = 0;
    const rt::Status st = lc.pool->allocate(desc, id, ptr, outBytes, task);
    if (st.code != rt::Status::Code::Ok) {
        return runtimeError(st, t.name, task);
    }
    if (t.nbytes > 0 && !sf.readAt(sf.data_base + t.offset, ptr, t.nbytes)) {
        lc.pool->release(id, "g09.hybrid");
        return ioError(t.name, "读取张量失败", task);
    }
    *outId = id;
    if (outPtr != nullptr) *outPtr = ptr;
    return okStatus(task);
}

HybridStatus uploadSimple(LoadCtx& lc, const Qwen4expTensor* t, rt::BufferId* outId,
                          std::string_view task, void** outPtr = nullptr,
                          OverMemReservationLedger* reserve = nullptr) {
    if (t == nullptr) {
        return specError("tensor", "缺张量（plan 未提供）", task);
    }
    return allocAndRead(lc, *t, outId, outPtr, task, reserve);
}

// 读入主机 float 数组（F32 张量）。
HybridStatus readHostFloats(LoadCtx& lc, const Qwen4expTensor* t, std::vector<float>* out,
                            std::string_view task,
                            OverMemReservationLedger* reserve = nullptr) {
    if (t == nullptr) return specError("tensor", "缺张量（plan 未提供）", task);
    if (t->nbytes % 4u != 0) return specError(t->name, "F32 张量字节数非 4 的倍数", task);
    out->resize(static_cast<std::size_t>(t->nbytes / 4u));
    if (reserve != nullptr) {
        overmem_reserve_add(reserve, t->nbytes);
    }
    ShardFile& sf = lc.shards.at(t->shard_index);
    if (!sf.readAt(sf.data_base + t->offset, out->data(), t->nbytes)) {
        return ioError(t->name, "读取张量失败", task);
    }
    return okStatus(task);
}

// 融合张量 hc_*_down_inject [hc_dim, hc_lr+hc] 按输出行切成 down / inject 两块。
HybridStatus uploadSplitDownInject(LoadCtx& lc, const Qwen4expTensor* t, std::uint32_t hc_lr,
                                   std::uint32_t hc, WeightDtype* dtypeOut,
                                   rt::BufferId* downOut, rt::BufferId* injectOut,
                                   rt::BufferId* fusedOut, std::string_view task,
                                   OverMemReservationLedger* reserve = nullptr) {
    if (t == nullptr) return specError("hc_down_inject", "缺张量（plan 未提供）", task);
    WeightDtype dt;
    if (!weight_dtype_from_name(t->dtype, &dt)) {
        return specError(t->name, "不支持的 hc down_inject dtype " + t->dtype, task);
    }
    *dtypeOut = dt;
    const std::uint64_t rows = static_cast<std::uint64_t>(hc_lr) + hc;
    if (rows == 0 || t->nbytes % rows != 0) {
        return specError(t->name, "hc down_inject 字节数不能被行数整除", task);
    }
    const std::uint64_t rowBytes = t->nbytes / rows;
    std::vector<std::uint8_t> tmp(static_cast<std::size_t>(t->nbytes));
    // 预留登记由 allocCopy 按实际分配的子块字节数完成（H03 融合 = 整块一张缓冲；
    // 否则 = hc_lr 行 down + hc 行 inject，两者之和恰为 t->nbytes）。这里不再重复
    // 登记 t->nbytes，避免双计导致 reserved != total_weight_bytes。
    ShardFile& sf = lc.shards.at(t->shard_index);
    if (!sf.readAt(sf.data_base + t->offset, tmp.data(), t->nbytes)) {
        return ioError(t->name, "读取张量失败", task);
    }
    auto allocCopy = [&](std::uint64_t bytes, const std::uint8_t* src, const std::string& name,
                         rt::BufferId* outId) -> HybridStatus {
        if (reserve != nullptr) {
            overmem_reserve_add(reserve, bytes);
        }
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = lc.pool->allocate(desc, id, ptr, outBytes, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, name, task);
        std::memcpy(ptr, src, static_cast<std::size_t>(bytes));
        *outId = id;
        return okStatus(task);
    };
    if (h03_enabled(H03Switch::FuseHc)) {
        // H03 ①：开关开时不拆，整张融合张量一块缓冲（[hc_lr+hc, hc_dim] 行连续）；
        // hc_mix 的融合路径按 rows=hc_lr+hc 一次 gemm 后分段拆。
        HybridStatus fst = allocCopy(static_cast<std::uint64_t>(t->nbytes), tmp.data(), t->name,
                                     fusedOut);
        if (!fst.ok()) return fst;
        *downOut = 0;
        *injectOut = 0;
        return okStatus(task);
    }
    HybridStatus st = allocCopy(static_cast<std::uint64_t>(hc_lr) * rowBytes, tmp.data(), t->name,
                                downOut);
    if (!st.ok()) return st;
    st = allocCopy(static_cast<std::uint64_t>(hc) * rowBytes,
                   tmp.data() + static_cast<std::size_t>(hc_lr) * rowBytes, t->name, injectOut);
    if (!st.ok()) {
        lc.pool->release(*downOut, "g09.hybrid");
        *downOut = 0;
        return st;
    }
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// 几何参数（从 plan.hparams() 取，全部由 spec 驱动）
// ---------------------------------------------------------------------------

struct Geom {
    int n_embd = 0;
    int hc = 0;
    int hc_lr = 0;
    int hc_dim = 0;
    int n_expert = 0;
    int n_used = 0;
    int n_ff = 0;
    int n_ff_shexp = 0;
    int n_head = 0;
    int n_kv_head = 0;
    int head_dim = 0;
    int value_length = 0;
    int idx_h = 0;
    int idx_dim = 0;
    int idx_topk = 0;
    int ssm_k_heads = 0;
    int ssm_v_heads = 0;
    int ssm_head_dim = 0;
    int ssm_value_dim = 0;
    int conv_dim = 0;
    int qkv_gate_dim = 0;
    int ssm_conv_kernel = 0;
    int ple_ngram = 0;
    int ple_heads_per_ngram = 0;
    int ple_heads = 0;
    int ple_head_dim = 0;
    int ple_dim = 0;
    int ple_kernel = 0;
    int ple_eos = 0;
    int vocab = 0;
    std::uint64_t ple_rows = 0;
    double eps = 0.0;
    double rope_freq_base = 0.0;
    std::vector<int> rope_sections;
    std::vector<int> compress_ratios;
};

Geom geomFromHparams(const Qwen4expHparams& hp) {
    Geom g;
    g.n_embd = hp.n_embd;
    g.hc = hp.hc;
    g.hc_lr = hp.hc_lr;
    g.hc_dim = hp.hc_dim;
    g.n_expert = hp.n_expert;
    g.n_used = hp.n_expert_used;
    g.n_ff = hp.n_ff_exp;
    g.n_ff_shexp = hp.n_ff_shexp;
    g.n_head = hp.n_head;
    g.n_kv_head = hp.n_head_kv;
    g.head_dim = hp.head_dim;
    g.value_length = hp.value_length;
    g.idx_h = hp.indexer_head_count;
    g.idx_dim = hp.indexer_key_length;
    g.idx_topk = hp.indexer_top_k;
    g.ssm_k_heads = hp.ssm_group;
    g.ssm_v_heads = hp.ssm_dt_rank;
    g.ssm_head_dim = hp.ssm_state;
    g.ssm_value_dim = hp.ssm_value_dim;
    g.conv_dim = hp.ssm_conv_dim;
    g.qkv_gate_dim = hp.ssm_qkv_gate_dim;
    g.ssm_conv_kernel = hp.ssm_d_conv;
    g.ple_ngram = hp.ple_ngram_size;
    g.ple_heads_per_ngram = hp.ple_heads_per_ngram;
    g.ple_heads = hp.ple_heads_per_ngram * (hp.ple_ngram_size > 0 ? hp.ple_ngram_size - 1 : 0);
    g.ple_head_dim = hp.n_embd_per_layer;
    g.ple_dim = g.ple_heads * g.ple_head_dim;
    g.ple_kernel = hp.ple_conv_kernel;
    g.ple_eos = hp.ple_eos_token_id;
    g.vocab = static_cast<int>(hp.n_vocab);
    g.ple_rows = hp.ple_rows;
    g.eps = hp.rms_eps;
    g.rope_freq_base = hp.rope_freq_base;
    g.rope_sections = hp.rope_sections;
    g.compress_ratios = hp.compress_ratios;
    return g;
}

rt::RopeParams makeRopeParams(const Geom& g, std::uint32_t n_heads, std::uint32_t head_dim,
                          std::uint32_t n_dims_rot, std::uint32_t pos) {
    rt::RopeParams p;
    p.n_heads = n_heads;
    p.head_dim = head_dim;
    p.n_dims_rot = n_dims_rot;
    p.freq_base = g.rope_freq_base;
    for (int i = 0; i < 4; ++i) {
        p.sections[static_cast<std::size_t>(i)] =
            static_cast<std::uint32_t>(i < static_cast<int>(g.rope_sections.size())
                                           ? g.rope_sections[static_cast<std::size_t>(i)]
                                           : 0);
        p.pos[static_cast<std::size_t>(i)] = pos;
    }
    return p;
}

// ---------------------------------------------------------------------------
// 小工具：从缓冲/主机指针搬数据（BufferPool 全部 Shared 存储）
// ---------------------------------------------------------------------------

std::uint64_t floatsBytes(std::uint64_t n) { return n * sizeof(float); }

void copyToBuf(void* dst, const void* src, std::size_t bytes) {
    if (bytes > 0) std::memcpy(dst, src, bytes);
}

}  // namespace

const char* to_string(HybridCode code) {
    switch (code) {
        case HybridCode::Ok:
            return "OK";
        case HybridCode::InvalidArgument:
            return "INVALID_ARGUMENT";
        case HybridCode::CapacityExceeded:
            return "CAPACITY_EXCEEDED";
        case HybridCode::IoError:
            return "IO_ERROR";
        case HybridCode::SpecError:
            return "SPEC_ERROR";
        case HybridCode::RuntimeError:
            return "RUNTIME_ERROR";
    }
    return "UNKNOWN";
}

const std::uint8_t* ChunkedWeight::at(std::uint64_t off, std::uint64_t len) const {
    if (len == 0 || off > total_bytes || len > total_bytes - off) return nullptr;
    for (const Chunk& c : chunks) {
        if (off >= c.offset && off + len <= c.offset + c.bytes) {
            return c.ptr + (off - c.offset);
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// 权重加载 / 释放
// ---------------------------------------------------------------------------

HybridStatus load_qwen4exp_weights(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const std::string& model_dir, Qwen4expWeights& out,
                                   std::string_view task) {
    return load_qwen4exp_weights(pool, plan, model_dir, out, task, nullptr, nullptr, nullptr);
    // slot_pools_out 默认 nullptr：off/默认调用方不构造池，逐位不变。
}

// slot_pools_out（可空）：overmem 开启时（reserve!=nullptr）按层用预算反算 N（或
// 守卫关回落 top_k）构造 VESlotPool（注入段地址 trampoline，单一来源在引擎），就地填入
// 调用方持有的数组（大小 = block_count），供会话侧后续 MoE 分派消费；off 路径
// （reserve==nullptr）绝不构造池、不碰该出参，逐位不变。budget_out（可空）：把 load 期
// 反算 N 与预算分项（B2 起：按 session_max_ctx 保守估算 S_state/R_inflight 纳入，
// 0 = 旧口径四分项置 0 上界）交给调用方，供 execute 期会话复核（批1）。
// 详见 B2d VE01 固定槽位池会话侧生产接线。
HybridStatus load_qwen4exp_weights(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const std::string& model_dir, Qwen4expWeights& out,
                                   std::string_view task, const OverMemRequest* overmem,
                                   OverMemReservationLedger* reserve,
                                   std::vector<std::unique_ptr<rt::VESlotPool>>* slot_pools_out,
                                   OverMemSlotBudget* budget_out,
                                   std::uint32_t session_max_ctx) {
    // VC04（architecture.md §2.1「服务在 load_qwen4exp_weights 前完成模式准入，
    // 不能等首个 HTTP 请求才跳过整组加载」）：overmem 非空 = 调用方（execute 侧）
    // 已解析并通过加载前预检（overmem_precheck_load），此处按「预留→填充」两步
    // 走；为空 = 默认全内存路径，allocAndRead 内预留登记关闭（reserve 亦为空），
    // 与拆分前逐位一致。预留登记只记账（B2d 之后改槽位），失败时与正式缓冲一起
    // 由 fail 回滚，失败加载次数为零。
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (hp.shards.empty()) return specError("shards", "spec 无分片表", task);
    if (hp.block_count <= 0) return specError("block_count", "层数非法", task);
    if (budget_out != nullptr) {
        std::memset(budget_out, 0, sizeof(*budget_out));  // off / 未构造 = 全 0 = 无效
    }
    if (overmem != nullptr && reserve == nullptr) {
        return specError("overmem", "超内存加载缺预留记账（reserve）", task);
    }

    // 预算反算入参（从 plan/hp 现算，与守卫分项同口径；§6.1）。下方守卫准入块复用
    // 同一组数（不重算）。仅 overmem 开启时计算（off 路径逐位不变、不碰该出参）。
    //   per_expert_bytes           = Σ_l b_l（每层一个专家各段字节和，每段先 alignUp32 再求和）；
    //   total_aligned_experts_bytes = per_expert × n_expert（全部专家对齐后总字节；喂守卫
    //     NotNeeded 判据 residual ≥ total 即「剩余够全驻留」——须与 per_expert 同口径）；
    //   fixed = W_fix + S_state + T_peak + R_inflight（加载准入期会话态未知，S_state/T_peak/
    //     R_inflight 置 0——守卫口径同 serve 缺省保守；W_fix 从 plan 现算：非路由专家张量的
    //     字节和（常驻不可换出权重，§6.1「除路由专家外的全部权重」；口径与守卫分项一致，
    //     能复用 guard 的 breakdown 计算就复用，不另造））；top_k = n_expert_used（>=1）。
    // 批1 旧口径 b_l = alignUp(整层字节和)/n_expert = 120（微型 spec）与批2 槽位填充
    //   b_l=192 分歧；统一为每段先 alignUp 再求和（192）。
    std::uint64_t perExpert = 0;
    std::uint64_t maxLayerExpert = 0;  // max_l b_l（B2：R_inflight 保守估算口径，同 rInflightWorstCaseBytes）
    std::uint64_t wFix = 0;  // W_fix：计划里非路由专家张量字节（§6.1 常驻固定权重）
    bool budgetInputsOk = (hp.n_expert > 0);
    if (overmem != nullptr && reserve != nullptr) {
        const std::uint64_t align = engine::kOverMemDefaultAlignment;  // =32，与 openShard 一致
        auto alignUp = [&](std::uint64_t v) -> std::uint64_t {
            return (v + align - 1) / align * align;
        };
        for (int il = 0; il < hp.block_count && budgetInputsOk; ++il) {
            const auto& desc = plan.layer(il);
            std::uint64_t bLayer = 0;  // 本层一个专家各段字节和（每段 alignUp 后求和）
            for (const char* seg : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
                const Qwen4expTensor* t = desc.find(seg);
                if (t == nullptr) { budgetInputsOk = false; break; }
                // 每段字节 = 该张量 nbytes / n_expert（§5.1 单专家单段），段缓冲按 alignUp32
                // （与槽位填充 segBytes 同口径）；三段等大校验在槽位填充处。
                if (t->nbytes == 0 || t->nbytes % static_cast<std::uint64_t>(hp.n_expert) != 0) {
                    budgetInputsOk = false;
                    break;
                }
                bLayer += alignUp(t->nbytes / static_cast<std::uint64_t>(hp.n_expert));
            }
            if (!budgetInputsOk) break;
            if (bLayer == 0) { budgetInputsOk = false; break; }
            perExpert += bLayer;
            if (bLayer > maxLayerExpert) maxLayerExpert = bLayer;  // B2：max_l b_l
        }
        // W_fix（§6.1：常驻不可换出 = 除路由专家外的全部权重）：全局张量 + 层内非路由专家
        // 张量（路由专家 = 层内 ffn_{gate,up,down}_exps，与 plan 路由段识别同口径）。逐位
        // 现算不写死（合成小模型与真模型共用一条路径）；专家几何取不到（budgetInputsOk=
        // false）时 W_fix 不参与反算（下方 missing_field 分支确定性拒绝）。
        if (budgetInputsOk) {
            for (const Qwen4expTensor* t : plan.tensors_by_category(
                     Qwen4expTensorCategory::Global)) {
                wFix += t->nbytes;
            }
            for (int il = 0; il < hp.block_count && budgetInputsOk; ++il) {
                const auto& desc = plan.layer(il);
                for (const Qwen4expTensor& t : desc.tensors) {
                    const bool routedExpert =
                        t.slot == "ffn_gate_exps" || t.slot == "ffn_up_exps" ||
                        t.slot == "ffn_down_exps";
                    if (!routedExpert) wFix += t.nbytes;
                }
            }
        }
    }
    // total_aligned_experts_bytes = per_expert × n_expert（与 per_expert 同口径；§6.1）。
    const std::uint64_t totalExperts =
        budgetInputsOk ? perExpert * static_cast<std::uint64_t>(hp.n_expert) : 0;
    const int slotTopK = hp.n_expert_used > 0 ? hp.n_expert_used : 1;

    // B2 修复：load 期反算 N 时就把「配置可定」的保守会话态估算纳入——
    //   S_state_est = qwen4exp_estimate_session_state(plan, session_max_ctx, …)（与 open 期
    //     同几何口径、逐缓冲按页对齐向上取整 → 等于该 max_ctx 下真实 state_bytes 的上界）；
    //   R_inflight_est = n_expert × max_l b_l（与 rInflightWorstCaseBytes 同口径，取同步
    //     按需读路径上界 = 各路径最大）。
    // 这样 execute 期复核用真实值（S_state ≤ 估算、R_inflight 按路径 ≤ 保守值）自然通过，
    // 且 load 期 N 与预算分项（budget_out）写出的是保守值，总占用真正 ≤ L。
    // session_max_ctx == 0 = 旧口径（测试/未接线调用方，S_state/R_inflight 置 0 上界）：
    // 逐位不变。估算取不到 → 确定性拒绝（不得置 0 放行）。
    std::uint64_t sStateEst = 0;
    std::uint64_t rInflightEst = 0;
    std::string sessionEstimateReject;
    if (overmem != nullptr && reserve != nullptr && session_max_ctx != 0) {
        const std::uint64_t pageAlign = pool.usableAlignment();
        bool estOk = false;
        const Qwen4expSessionStateEstimate est =
            qwen4exp_estimate_session_state(plan, session_max_ctx, &estOk, pageAlign, task);
        if (!estOk) {
            sessionEstimateReject = "slot_budget_missing_s_state_estimate: session_max_ctx=" +
                                    std::to_string(session_max_ctx) +
                                    " (保守估算取不到，不得置 0 放行)";
        } else {
            sStateEst = static_cast<std::uint64_t>(est.s_state);
            rInflightEst = budgetInputsOk
                               ? static_cast<std::uint64_t>(hp.n_expert) * maxLayerExpert
                               : 0;
        }
    }

    if (overmem != nullptr && reserve != nullptr) {
        // L-VADMIT-B（口径修正）：命令行显式 --overmem-budget 时，即使守卫关
        // （QWEN4EXP_GUARD 默认 0），也在加载准入做强制预算校验（§3.1/§3.3：超限必须被
        // 确定性拒绝，现有拒绝码 CapacityExceeded + 缺额明细）。校验口径 = 超内存路径
        // **实际预留**（§6.1：逐槽位 N×Σ_l b_l，非整组全权重）：用 guardSolveSlotBudget
        // 反算 N（L 由 budget/M_avail/H 按既有 guardComputeLimit 口径取 min）——
        // N<top_k → 拒并列 B_min 缺额；N≥n_expert → 「不需要超内存」；N 合法 → 放行，
        // 逐槽位预留。守卫关但显式带预算同样按此口径（旧口径拿整组 32.89 GiB 比预算，任何
        // < 全权重的预算都被拒、≥ 全权重又触发 NotNeeded → 受限档永远跑不到槽位路径）。
        // 未给预算（overmem_cli_budget()==-1）跳过本校验，默认全内存路径逐位不变。
        // 专家几何取不到（无路由专家 / 张量缺失 / 段不整除）→ 不得静默放行，确定性拒绝。
        const long long cliBudget = overmem_cli_budget();
        if (cliBudget >= 0) {
            // 守卫 env 口径（与守卫准入块同公式；守卫关时 L 仅由 cliBudget 决定）。
            const bool guardOn = [&]() {
                const char* genv = std::getenv("QWEN4EXP_GUARD");
                return genv != nullptr && genv[0] != '\0' && std::strcmp(genv, "0") != 0 &&
                       std::strcmp(genv, "false") != 0 && std::strcmp(genv, "off") != 0;
            }();
            // 文案口径：守卫开 = "guard on"、守卫关 = "guard off"（显式 CLI 预算强制校验）。
            const char* const guardTag = guardOn ? "guard on" : "guard off";
            auto guardEnvLL = [](const char* name, long long def) -> long long {
                if (const char* e = std::getenv(name)) {
                    if (e[0] == '\0') return def;
                    try {
                        std::size_t idx = 0;
                        const long long v = std::stoll(e, &idx);
                        if (idx == std::char_traits<char>::length(e)) return v;
                    } catch (...) {
                        return def;
                    }
                }
                return def;
            };
            long long limitL = cliBudget;  // B_cap 侧：命令行预算（§3.2 请求硬上限）
            if (guardOn) {
                const long long mAvail = guardEnvLL("QWEN4EXP_GUARD_M_AVAIL", /*def=*/(1ll << 40));
                const long long hBytes = guardEnvLL("QWEN4EXP_GUARD_H", /*def=*/0);
                const long long envBCap = guardEnvLL("QWEN4EXP_GUARD_B_CAP", /*def=*/(1ll << 40));
                const long long bCap =
                    (cliBudget >= 0 && cliBudget < envBCap) ? cliBudget : envBCap;
                const engine::GuardLimit gl = engine::guardComputeLimit(
                    mAvail, hBytes, bCap, mAvail > 0);
                if (gl.available()) limitL = gl.limit;  // 与守卫准入同口径 min(M_avail−H, B_cap)
            }

            if (!sessionEstimateReject.empty()) {
                HybridStatus st;
                st.code = HybridCode::CapacityExceeded;
                st.stage = "load";
                st.object = "overmem";
                st.task = std::string(task);
                st.message = "overmem slot budget " + sessionEstimateReject +
                             "; forced budget check (" + std::string(guardTag) + ")";
                return st;
            }
            if (budgetInputsOk && perExpert > 0 && totalExperts > 0) {
                engine::GuardSlotBudgetInput in;
                in.has_limit = true;
                in.limit_bytes = static_cast<std::int64_t>(limitL);
                in.has_w_fix = true;
                // W_fix 计入（§6.1 常驻固定权重：计划里非路由专家张量字节；口径与守卫分项
                // 一致，从 plan 现算见上方）。B2：S_state/R_inflight 用配置保守估算（估算取
                // 不到已在上方确定性拒绝，不置 0 放行）；T_peak 仍为 0（准入期保守 0）。
                in.w_fix = static_cast<std::int64_t>(wFix);
                in.has_s_state = true;
                in.s_state = static_cast<std::int64_t>(sStateEst);
                in.has_t_peak = true;
                in.t_peak = 0;
                in.has_r_inflight = true;
                in.r_inflight = static_cast<std::int64_t>(rInflightEst);
                in.has_per_expert_bytes = true;
                in.per_expert_bytes = static_cast<std::int64_t>(perExpert);
                in.has_top_k = true;
                in.top_k = slotTopK;
                in.has_total_aligned_experts_bytes = true;
                in.total_aligned_experts_bytes = static_cast<std::int64_t>(totalExperts);
                const engine::GuardSlotBudgetResult r = engine::guardSolveSlotBudget(in);
                if (r.code == engine::GuardSlotBudgetCode::BelowTopK ||
                    r.code == engine::GuardSlotBudgetCode::NegativeResidual) {
                    std::string sf;
                    for (std::size_t i = 0; i < r.shortfall.size(); ++i) {
                        if (i) sf += "+";
                        sf += std::to_string(r.shortfall[i]);
                    }
                    HybridStatus st;
                    st.code = HybridCode::CapacityExceeded;
                    st.stage = "load";
                    st.object = "overmem";
                    st.task = std::string(task);
                    st.message = "overmem slot budget " +
                                 std::string(engine::toString(r.code)) +
                                 ": N=" + std::to_string(r.n) + " top_k=" + std::to_string(slotTopK) +
                                 " B_min=" + std::to_string(r.b_min) +
                                 " shortfall[" + sf + "] budget=" + std::to_string(cliBudget) +
                                 "; forced budget check (" + std::string(guardTag) + ")";
                    return st;
                }
                if (r.code == engine::GuardSlotBudgetCode::NotNeeded) {
                    HybridStatus st;
                    st.code = HybridCode::CapacityExceeded;
                    st.stage = "load";
                    st.object = "overmem";
                    st.task = std::string(task);
                    st.message = "over-memory not needed: residual " +
                                 std::to_string(r.residual_bytes) +
                                 " >= total_aligned_experts_bytes " +
                                 std::to_string(totalExperts) +
                                 "; forced budget check (" + std::string(guardTag) + ")";
                    return st;
                }
                // Ok / MissingField / InvalidField / Overflow：Ok 放行；其余为入参结构性
                // 缺陷（专家几何取不到），不得静默放行，确定性拒绝。
                if (r.code != engine::GuardSlotBudgetCode::Ok) {
                    HybridStatus st;
                    st.code = HybridCode::CapacityExceeded;
                    st.stage = "load";
                    st.object = "overmem";
                    st.task = std::string(task);
                    st.message = "overmem slot budget " + std::string(engine::toString(r.code)) +
                                 ": " + r.detail +
                                 "; forced budget check (" + std::string(guardTag) + ")";
                    return st;
                }
            } else {
                HybridStatus st;
                st.code = HybridCode::CapacityExceeded;
                st.stage = "load";
                st.object = "overmem";
                st.task = std::string(task);
                st.message = "overmem slot budget missing_field: per-expert budget inputs "
                            "unavailable; forced budget check (" + std::string(guardTag) + ")";
                return st;
            }
        }
    }

    LoadCtx lc;
    lc.pool = &pool;
    lc.shards.resize(hp.shards.size());
    for (std::size_t s = 0; s < hp.shards.size(); ++s) {
        const std::string path = (std::filesystem::path(model_dir) / hp.shards[s].name).string();
        const HybridStatus st = openShard(path, lc.shards[s], task);
        if (!st.ok()) return st;
    }

    constexpr std::uint64_t kChunkCap = 2ull << 30;  // min(maxBufferLength, 2GB) 的上界
    std::uint64_t cap = kChunkCap;

    Qwen4expWeights w;
    w.chunk_cap = cap;
    w.layers.resize(static_cast<std::size_t>(hp.block_count));
    std::uint64_t totalBytes = 0;
    auto fail = [&](const HybridStatus& st) {
        if (reserve != nullptr) overmem_reserve_rollback(reserve);
        release_qwen4exp_weights(pool, &w);
        return st;
    };
    // 预留提交：全部张量登记完成后一次性提交 pending（全有或全无；任一步失败
    // 走 fail 回滚，已分配正式缓冲释放、pending 清空）。
    auto commitReserve = [&]() {
        if (reserve == nullptr) return;
        overmem_reserve_commit(reserve, reserve->pending_count());
    };

    // ---- VE01 固定槽位池会话侧生产接线（B2d(c) + VC03-2 预算反算 N）----
    // 仅 overmem 开启（reserve!=nullptr）且调用方给出 slot_pools_out 时构造池：注入段
    // 地址 trampoline（单一来源在引擎 overmem_compute_segment_address，经
    // overmem_segment_address_trampoline），池就地填入 slot_pools_out[layer] 供会话侧 MoE
    // 分派消费。专家张量缓冲仍由 allocAndRead 正式分配填充（off 路径逐位不变）；池只提供
    // (层,专家)→槽位身份、借还与段地址换算的记账面。段数/每段字节由槽位表自记（§2.1
    // Buffer 条）；本棒最小接线，MoE 按槽位 buffer_id 分集体量属后续卡（VF02/VE03）。
    //
    // VC03-2（架构 §6.1）：把第一棒纯预算函数 guardSolveSlotBudget 接进准入——N 的来源由
    // 「固定 top_k」改为「预算反算」。在开分片/分配前（fail 回滚已在 :912 立好）按守卫同
    // 一口径取限额 L（env QWEN4EXP_GUARD_M_AVAIL/H/B_CAP，与 guardComputeLimit 同公式 min），
    // 从 plan/hp 取五分项与固定 per_expert/top_k/total_aligned_experts_bytes（上方已现算，
    // 本块复用），调纯函数反算 N 并按返回 code 裁决：Ok→N=result.n；BelowTopK/NegativeResidual
    // →确定性拒绝（带 B_min 与缺额分项，失败加载零）；NotNeeded→报错「不需要超内存」；
    // MissingField/InvalidField/Overflow→确定性拒绝。守卫关（QWEN4EXP_GUARD 未开 或 L 取不到）
    // 或缺预算入参时，回落原 top_k 等分（N=n_expert_used），保持行为可控、不静默误算。
    // off 路径（reserve==nullptr）绝不构造池、逐位不变。
    if (reserve != nullptr && slot_pools_out != nullptr) {
        slot_pools_out->clear();
        slot_pools_out->resize(static_cast<std::size_t>(hp.block_count));

        // 守卫准入开关 + 守卫限额 L（复用守卫 env 口径，与 guardComputeLimit 同公式
        // L=min(M_avail−H, B_cap)；不重算分项，纯函数只吃预算标量）。
        bool guardOn = false;
        {
            const char* genv = std::getenv("QWEN4EXP_GUARD");
            guardOn = (genv != nullptr && genv[0] != '\0' && std::strcmp(genv, "0") != 0 &&
                       std::strcmp(genv, "false") != 0 && std::strcmp(genv, "off") != 0);
        }
        auto guardEnvLL = [](const char* name, long long def) -> long long {
            if (const char* e = std::getenv(name)) {
                if (e[0] == '\0') return def;
                try {
                    std::size_t idx = 0;
                    const long long v = std::stoll(e, &idx);
                    if (idx == std::char_traits<char>::length(e)) return v;
                } catch (...) {
                    return def;
                }
            }
            return def;
        };
        long long limitL = -1;  // <0 = L 取不到（守卫关或非法）→ 回落 top_k
        if (guardOn) {
            const long long mAvail = guardEnvLL("QWEN4EXP_GUARD_M_AVAIL", /*def=*/(1ll << 40));
            const long long hBytes = guardEnvLL("QWEN4EXP_GUARD_H", /*def=*/0);
            const long long envBCap = guardEnvLL("QWEN4EXP_GUARD_B_CAP", /*def=*/(1ll << 40));
            const long long cliBudget = overmem_cli_budget();
            const long long bCap =
                (cliBudget >= 0 && cliBudget < envBCap) ? cliBudget : envBCap;
            const bool memAvail = mAvail > 0;
            const engine::GuardLimit gl =
                engine::guardComputeLimit(mAvail, hBytes, bCap, memAvail);
            if (gl.available()) limitL = gl.limit;
        } else {
            // 守卫关但命令行显式 --overmem-budget：L = cliBudget（与准入强制校验同口径，
            // §6.1 逐槽位反算 N）；未给预算 → limitL=-1 回落 top_k（逐位不变）。
            const long long cliBudget = overmem_cli_budget();
            if (cliBudget >= 0) limitL = cliBudget;
        }

        // 反算 N（Ok 时）或确定性拒绝。budgetDecided=Ok 时 N=反算值；守卫关且未给
        // CLI 预算时回落 top_k 等分（逐位不变）；守卫开但 L 算不出 → 确定性拒绝。
        // 守卫关但显式 CLI 预算（limitL>=0）→ 同样反算 N（与准入强制校验同口径）。
        bool budgetDecided = false;
        std::uint64_t solvedN = static_cast<std::uint64_t>(slotTopK);
        std::string budgetReject;  // 非空 = 确定性拒绝原因（带 B_min/缺额）
        const bool hasLimit = guardOn || limitL >= 0;  // 守卫开 或 守卫关但显式 CLI 预算
        if (hasLimit && limitL < 0) {
            // 守卫开但限额 L 取不到（env 非法 / guardComputeLimit 无合法 L）：不得回落
            // top_k 放行，在开分片/分配前确定性拒绝（带原因码，不建池）。
            budgetReject = "slot_budget_missing_limit: guard on but limit L unavailable";
        }
        if (hasLimit && limitL >= 0 && !(budgetInputsOk && perExpert > 0 && totalExperts > 0)) {
            // L 合法，但预算入参（专家几何）取不到 → 不得回落 top_k，确定性拒绝。
            budgetReject = "slot_budget_missing_field: limit set but per-expert budget inputs unavailable";
        }
        if (budgetReject.empty() && limitL >= 0 && !sessionEstimateReject.empty()) {
            // B2：会话态保守估算取不到 → 确定性拒绝（不得置 0 放行）。
            budgetReject = sessionEstimateReject;
        }
        if (budgetReject.empty() && limitL >= 0 && budgetInputsOk && perExpert > 0 &&
            totalExperts > 0) {
            engine::GuardSlotBudgetInput in;
            in.has_limit = true;
            in.limit_bytes = static_cast<std::int64_t>(limitL);
            in.has_w_fix = true;
            // W_fix 计入（§6.1 常驻固定权重：计划里非路由专家张量字节；口径与守卫分项一致，
            // 从 plan 现算见上方）。B2：S_state/R_inflight 用配置保守估算（已纳入反算，
            // execute 期用真实值复核 ≤ 保守值 → 通过）；T_peak 准入期保守 0。
            in.w_fix = static_cast<std::int64_t>(wFix);
            in.has_s_state = true;
            in.s_state = static_cast<std::int64_t>(sStateEst);
            in.has_t_peak = true;
            in.t_peak = 0;
            in.has_r_inflight = true;
            in.r_inflight = static_cast<std::int64_t>(rInflightEst);
            in.has_per_expert_bytes = true;
            in.per_expert_bytes = static_cast<std::int64_t>(perExpert);
            in.has_top_k = true;
            in.top_k = slotTopK;
            in.has_total_aligned_experts_bytes = true;
            in.total_aligned_experts_bytes = static_cast<std::int64_t>(totalExperts);
            const engine::GuardSlotBudgetResult r = engine::guardSolveSlotBudget(in);
            switch (r.code) {
                case engine::GuardSlotBudgetCode::Ok:
                    solvedN = r.n;
                    budgetDecided = true;
                    break;
                case engine::GuardSlotBudgetCode::NotNeeded:
                    // §3.3 末段：剩余足以驻留全部对齐专家 → 不需要超内存（不静默改跑全内存）。
                    budgetReject = "over-memory not needed: residual " +
                                  std::to_string(r.residual_bytes) +
                                  " >= total_aligned_experts_bytes " +
                                  std::to_string(in.total_aligned_experts_bytes);
                    break;
                case engine::GuardSlotBudgetCode::BelowTopK:
                case engine::GuardSlotBudgetCode::NegativeResidual: {
                    // 确定性拒绝，带 B_min 与缺额分项（口径同守卫，不另造分项算法）。
                    std::string sf;
                    for (std::size_t i = 0; i < r.shortfall.size(); ++i) {
                        if (i) sf += "+";
                        sf += std::to_string(r.shortfall[i]);
                    }
                    budgetReject = std::string(engine::toString(r.code)) + ": N=" +
                                  std::to_string(r.n) + " B_min=" + std::to_string(r.b_min) +
                                  " shortfall[" + sf + "] limit=" +
                                  std::to_string(in.limit_bytes);
                    break;
                }
                case engine::GuardSlotBudgetCode::MissingField:
                case engine::GuardSlotBudgetCode::InvalidField:
                case engine::GuardSlotBudgetCode::Overflow:
                    budgetReject = std::string(engine::toString(r.code)) + ": " + r.detail;
                    break;
            }
        }
        // 预算反算判为不可行/不需要 → 在开分片/分配前确定性拒绝（fail 回滚，失败加载零）。
        if (!budgetReject.empty()) {
            return fail(specError("overmem", "VC03 槽位预算准入拒绝: " + budgetReject, task));
        }
        // N 的来源：Ok→预算反算 solvedN；守卫关（L 未取也不拒）→回落原 top_k 等分（逐位不变）。
        // 守卫开但 L 算不出已在上面置 budgetReject 拒掉，不会走到这里。
        const int slots_per_layer = budgetDecided ? static_cast<int>(solvedN)
                                                 : static_cast<int>(slotTopK);

        // 批1：把 load 期反算结果交给调用方，供 execute 期会话复核（未知①）。W_fix 从 plan
        // 现算（§6.1 常驻固定权重）；S_state/T_peak/R_inflight 加载准入期会话态未知置 0——
        // execute 期用真实值复核 N（上界口径：N 在 W_fix 确定、会话态未知时最大）。budget_out
        // 为空（如 cmd/serve 未要预算）时不填。
        // slot_pools_out 为空时同样不写预算：调用方不要池（本批骨架的最小面 = off 逐位不变，
        // 不凭空多算）。槽位路径要池才需要预算。
        if (budget_out != nullptr && slot_pools_out != nullptr) {
            budget_out->valid = budgetDecided;
            budget_out->guard_on = hasLimit;  // 守卫开 或 守卫关但显式 CLI 预算 = 有反算
            budget_out->limit_bytes =
                hasLimit ? limitL : -1;  // 无反算 = execute 期不复核
            budget_out->w_fix = static_cast<std::int64_t>(wFix);  // §6.1 常驻固定权重（非路由专家张量字节和）
            budget_out->s_state = static_cast<std::int64_t>(sStateEst);      // B2：保守估算值（真实 ≤ 此值）
            budget_out->t_peak = 0;
            budget_out->r_inflight = static_cast<std::int64_t>(rInflightEst);  // B2：保守估算（同步路径上界）
            budget_out->per_expert_bytes = static_cast<std::int64_t>(perExpert);
            budget_out->top_k = static_cast<std::int64_t>(slotTopK);
            budget_out->total_aligned_experts_bytes =
                static_cast<std::int64_t>(totalExperts);
            budget_out->slots = static_cast<std::uint64_t>(slots_per_layer);
            rt::qprof::noteBudget(
                hasLimit ? static_cast<std::uint64_t>(limitL) : 0,
                static_cast<std::uint64_t>(wFix), static_cast<std::uint64_t>(sStateEst),
                0, static_cast<std::uint64_t>(rInflightEst),
                static_cast<std::uint64_t>(perExpert) * static_cast<std::uint64_t>(slots_per_layer),
                static_cast<std::uint64_t>(slots_per_layer),
                static_cast<std::uint64_t>(perExpert),
                static_cast<std::uint64_t>(totalExperts), "load");
        }

        for (int il = 0; il < hp.block_count; ++il) {
            // 每槽 3 段（gate/up/down），每段字节 = 该专家张量 nbytes / n_expert（§5.1），
            // 页对齐取 32（与 openShard 默认对齐一致）；段数 = 3（gate/up/down 三段）。
            // 槽位表 per_segment_bytes 与实分 alignUp32(每段) 一致（批3 MoE 分派按它定位）。
            const auto& desc = plan.layer(il);
            const Qwen4expTensor* gate = desc.find("ffn_gate_exps");
            const int segment_count = 3;
            std::uint64_t seg_raw = 0;
            if (gate != nullptr && gate->nbytes > 0 && hp.n_expert > 0) {
                // 三段等大（真实模型 gate/up/down 同型 [n_embd,ff,n_expert]）；取首张量。
                seg_raw = gate->nbytes / static_cast<std::uint64_t>(hp.n_expert);
            }
            const std::uint64_t seg_bytes = seg_raw > 0
                                                ? ((seg_raw + engine::kOverMemDefaultAlignment - 1) /
                                                   engine::kOverMemDefaultAlignment) *
                                                        engine::kOverMemDefaultAlignment
                                                : 0;
            // 池禁拷贝/移动：先在 unique_ptr 上默认构造，再由 build() 就地填槽位。
            auto pool_opt = std::unique_ptr<rt::VESlotPool>(new rt::VESlotPool(
                rt::VESlotPool::test_access::make()));
            if (!rt::VESlotPool::build(il + 1, slots_per_layer, segment_count, seg_bytes,
                                       hp.n_expert > 0 ? hp.n_expert : 1, pool_opt.get(),
                                       &overmem_segment_address_trampoline)) {
                return fail(specError("overmem", "VE01 槽位池建池失败", task));
            }
            // VE02：按架构 §7.2 用层内 LRU 选驱逐受害者（默认 LowSlotIndex 保 VE01 逐位
            // 不变，此处显式设 LRU）。只改选择策略，不改可驱逐判据与 off 路径。
            pool_opt->setEvictionPolicy(rt::EvictionPolicy::LRU);
            (*slot_pools_out)[static_cast<std::size_t>(il)] = std::move(pool_opt);
        }
    }

    // ---- 批4：真实存储读取器上下文（overmem 开时构建；off 不构建 = 逐位不变）----
    // 打开分片只读 fd（F_NOCACHE 绕页缓存）；记录三张量各自 shard/offset 的段几何
    // （§5.1：每段 = nbytes/n_expert，第 e 段相对偏移 = tensor.offset + e×每段字节；
    // 绝对地址经 overmem_compute_segment_address 单一来源换算，与批2 槽位填充同几何）；
    // 导入期按段核一遍算 SHA-256 校验表（§5.2）。VD01 同步按需读（§9.1）与批3 槽位
    // 驱逐重读共用本上下文；off（overmem==nullptr）不构建、逐位不变。
    if (overmem != nullptr) {
        auto storage = std::make_shared<OverMemStorage>();
        for (std::size_t si = 0; si < hp.shards.size(); ++si) {
            StorageShardInfo info;
            info.path = (std::filesystem::path(model_dir) / hp.shards[si].name).string();
            // 声明大小优先取 spec.shards[].bytes（实际 < 声明 → 读取器 Truncated 拒绝）。
            info.expected_file_size = hp.shards[si].bytes != 0 ? hp.shards[si].bytes
                                                               : lc.shards[si].file_size;
            info.header_end = lc.shards[si].header_end;
            info.alignment = lc.shards[si].alignment != 0
                                 ? lc.shards[si].alignment
                                 : engine::kOverMemDefaultAlignment;
            std::string oerr;
            if (!storage->openShard(static_cast<int>(si), info, &oerr)) {
                return fail(specError("overmem", "存储读取器打开分片失败: " + oerr, task));
            }
        }
        if (hp.n_expert <= 0 || !storage->setExpertCount(static_cast<std::uint32_t>(hp.n_expert))) {
            return fail(specError("overmem", "存储读取器专家数非法（n_expert<=0）", task));
        }
        constexpr std::uint64_t kAlign = engine::kOverMemDefaultAlignment;  // =32
        const char* segNames[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
        for (int il = 0; il < hp.block_count; ++il) {
            const Qwen4expLayerDesc& desc = plan.layer(il);
            for (int seg = 0; seg < 3; ++seg) {
                const Qwen4expTensor* t = desc.find(segNames[seg]);
                if (t == nullptr || t->nbytes == 0 || t->nbytes % static_cast<std::uint64_t>(hp.n_expert) != 0) {
                    return fail(specError(segNames[seg],
                                          "存储读取器段几何非法（缺张量或 nbytes 不整除 n_expert）",
                                          task));
                }
                const ShardFile& sf = lc.shards.at(t->shard_index);
                OverMemExpertGeom g;
                g.shard_index = static_cast<int>(t->shard_index);
                g.header_end = sf.header_end;
                g.alignment = sf.alignment != 0 ? sf.alignment : kAlign;
                g.file_size = sf.file_size;
                g.data_base = ((g.header_end + g.alignment - 1) / g.alignment) * g.alignment;
                g.tensor_offset = t->offset;
                g.seg_bytes = t->nbytes / static_cast<std::uint64_t>(hp.n_expert);
                g.seg_alloc_bytes = ((g.seg_bytes + kAlign - 1) / kAlign) * kAlign;
                // 异常对齐判定（Q4_K row_stride = ceil(in_dim/256)×144）：仅当整除段长时
                // 启用（真实模型成立；微型合成 spec 段几何不满足行步长，不作对齐拒绝）。
                const std::uint64_t inDim =
                    seg == 2 ? static_cast<std::uint64_t>(hp.n_ff_exp)
                             : static_cast<std::uint64_t>(hp.n_embd);
                const std::uint64_t rs0 = ((inDim + 255ull) / 256ull) * 144ull;
                g.row_stride = (rs0 != 0 && g.seg_bytes % rs0 == 0) ? rs0 : 0;
                g.valid = true;
                std::string gerr;
                if (!storage->setLayerGeom(il, seg, g, &gerr)) {
                    return fail(specError("overmem", "存储读取器段几何登记失败: " + gerr, task));
                }
            }
        }
        std::string cerr;
        if (!storage->buildChecksumTable(hp.block_count,
                                         static_cast<std::uint32_t>(hp.n_expert), &cerr)) {
            return fail(specError("overmem", "存储读取器校验表构建失败: " + cerr, task));
        }
        w.overmem_storage = std::move(storage);
    }

    // ---- 全局张量 ----
    {
        const Qwen4expTensor* t = plan.find_global("token_embd.weight");
        if (t == nullptr) return fail(specError("token_embd.weight", "缺全局张量", task));
        WeightDtype dt;
        if (!weight_dtype_from_name(t->dtype, &dt) ||
            (dt != WeightDtype::Q8_0 && dt != WeightDtype::F32)) {
            return fail(specError(t->name, "token_embd dtype 只支持 Q8_0/F32（实为 " + t->dtype + "）",
                                  task));
        }
        void* ptr = nullptr;
        HybridStatus st = allocAndRead(lc, *t, &w.token_embd, &ptr, task, reserve);
        if (!st.ok()) return fail(st);
        w.token_embd_host = static_cast<const std::uint8_t*>(ptr);
        w.token_embd_dtype = dt;
        w.token_embd_row_bytes = static_cast<std::uint32_t>(t->nbytes / hp.n_vocab);
        totalBytes += t->nbytes;
    }
    {
        const Qwen4expTensor* t = plan.find_global("output.weight");
        if (t == nullptr) return fail(specError("output.weight", "缺全局张量", task));
        WeightDtype dt;
        if (!weight_dtype_from_name(t->dtype, &dt) ||
            (dt != WeightDtype::Q8_0 && dt != WeightDtype::F32)) {
            return fail(specError(t->name, "output dtype 只支持 Q8_0/F32（实为 " + t->dtype + "）",
                                  task));
        }
        void* outPtr = nullptr;
        HybridStatus st = uploadSimple(lc, t, &w.output, task, &outPtr, reserve);
        if (!st.ok()) return fail(st);
        w.output_host = static_cast<const std::uint8_t*>(outPtr);
        w.output_row_bytes = static_cast<std::uint32_t>(t->nbytes / hp.n_vocab);
        w.output_dtype = dt;
        totalBytes += t->nbytes;
    }
    {
        const Qwen4expTensor* t = plan.find_global("output_hc_norm.weight");
        HybridStatus st = uploadSimple(lc, t, &w.output_hc_norm, task, nullptr, reserve);
        if (!st.ok()) return fail(st);
        totalBytes += t ? t->nbytes : 0;
    }
    {
        const Qwen4expTensor* t = plan.find_global("output_hc_down.weight");
        WeightDtype dt;
        if (t == nullptr || !weight_dtype_from_name(t->dtype, &dt)) {
            return fail(specError("output_hc_down.weight", "缺或 dtype 不支持", task));
        }
        HybridStatus st = uploadSimple(lc, t, &w.output_hc_down, task, nullptr, reserve);
        if (!st.ok()) return fail(st);
        w.output_hc_down_dtype = dt;
        totalBytes += t->nbytes;
    }
    {
        const Qwen4expTensor* t = plan.find_global("output_hc_up.weight");
        WeightDtype dt;
        if (t == nullptr || !weight_dtype_from_name(t->dtype, &dt)) {
            return fail(specError("output_hc_up.weight", "缺或 dtype 不支持", task));
        }
        HybridStatus st = uploadSimple(lc, t, &w.output_hc_up, task, nullptr, reserve);
        if (!st.ok()) return fail(st);
        w.output_hc_up_dtype = dt;
        totalBytes += t->nbytes;
    }
    // ---- PLE 表（分块上传，每块 ≤ min(maxBufferLength, 2GB)）----
    {
        const Qwen4expTensor* t = plan.find_global("per_layer_token_embd.weight");
        if (t == nullptr) return fail(specError("per_layer_token_embd.weight", "缺 PLE 表", task));
        WeightDtype dt;
        if (!weight_dtype_from_name(t->dtype, &dt) ||
            (dt != WeightDtype::IQ4_NL && dt != WeightDtype::F32)) {
            return fail(specError(t->name, "PLE 表 dtype 只支持 IQ4_NL/F32（实为 " + t->dtype + "）",
                                  task));
        }
        w.ple_table_dtype = dt;
        w.ple_table_row_bytes =
            dt == WeightDtype::F32
                ? static_cast<std::uint32_t>(static_cast<std::uint64_t>(g.ple_head_dim) * 4u)
                : static_cast<std::uint32_t>((static_cast<std::uint64_t>(g.ple_head_dim) / 32u) * 18u);
        ShardFile& sf = lc.shards.at(t->shard_index);
        std::uint64_t done = 0;
        while (done < t->nbytes) {
            const std::uint64_t thisChunk = std::min<std::uint64_t>(cap, t->nbytes - done);
            rt::BufferDesc desc;
            desc.bytes = thisChunk;
            desc.access = rt::Access::ReadWrite;
            rt::BufferId id = 0;
            void* ptr = nullptr;
            rt::Bytes outBytes = 0;
            rt::Status st = pool.allocate(desc, id, ptr, outBytes, task);
            if (st.code != rt::Status::Code::Ok) {
                if (st.code == rt::Status::Code::OutOfMemory && cap > (256ull << 20)) {
                    cap /= 2;
                    w.chunk_cap = cap;
                    continue;
                }
                return fail(runtimeError(st, t->name, task));
            }
            if (reserve != nullptr) {
                overmem_reserve_add(reserve, thisChunk);
            }
            if (!sf.readAt(sf.data_base + t->offset + done, ptr, thisChunk)) {
                pool.release(id, "g09.hybrid");
                return fail(ioError(t->name, "读取 PLE 表分块失败", task));
            }
            ChunkedWeight::Chunk c;
            c.id = id;
            c.ptr = static_cast<const std::uint8_t*>(ptr);
            c.offset = done;
            c.bytes = thisChunk;
            w.ple_table.chunks.push_back(c);
            done += thisChunk;
        }
        w.ple_table.total_bytes = t->nbytes;
        w.ple_table.chunk_cap = w.chunk_cap;
        totalBytes += t->nbytes;
    }

    // ---- 批2：overmem 槽位缓冲预建（按层×槽位分配 N 份/层真实缓冲，不整组常驻）----
    // 激活条件（全部满足）：reserve!=nullptr 且 slot_pools_out!=nullptr 且每层池已建
    // 且池已注入段地址 trampoline（VE01 接线，批1）。激活时：
    //   1. 先按 §6.1 逐槽位登记预留 N×Σ_l b_l（替换逐张量全量登记；逐张量登记不再
    //      发生，reserved 与 total_weight_bytes 的断言改为逐槽位口径）；
    //   2. 逐层逐槽逐段（gate/up/down）分配真实缓冲（页对齐 32），段地址经池注入的
    //      trampoline（单一来源在引擎 overmem_compute_segment_address）换算，逐段
    //      读入并校验落在分片文件范围内；任一失败在加载任何权重前回滚（fail）。
    // 未激活（off / 守卫关回落 / 调用方不要池）：整块跳过，allocAndRead 逐张量登记与
    // 整张量分配逐位不变。
    const bool slotFillActive = reserve != nullptr && slot_pools_out != nullptr;
    std::vector<Qwen4expWeights::OverMemSlotSegment> slotSegments;
    if (slotFillActive) {
        // 池已注入 trampoline（缺它 bindSegment 确定性拒绝）：没有段地址换算能力就
        // 不能建槽位缓冲，直接报错（不半激活）。
        for (int il = 0; il < hp.block_count; ++il) {
            if ((*slot_pools_out)[static_cast<std::size_t>(il)] == nullptr ||
                (*slot_pools_out)[static_cast<std::size_t>(il)]->segmentAddressFn() == nullptr) {
                return fail(specError("overmem", "槽位池缺段地址换算器（trampoline）", task));
            }
        }
        constexpr std::uint64_t kAlign = engine::kOverMemDefaultAlignment;  // =32
        auto alignUpU64 = [&](std::uint64_t v) -> std::uint64_t {
            return (v + kAlign - 1) / kAlign * kAlign;
        };
        slotSegments.reserve(static_cast<std::size_t>(hp.block_count) *
                             (*slot_pools_out)[0]->slotCount() * 3u);
        for (int il = 0; il < hp.block_count; ++il) {
            rt::VESlotPool& poolRef = *(*slot_pools_out)[static_cast<std::size_t>(il)];
            const int nSlots = poolRef.slotsPerLayer();
            // 本层段几何（§5.1 真实三张量）：gate/up/down 是三个独立张量，各含
            // n_expert 个专家段，单专家单段字节 = 该张量 nbytes / n_expert，第 e 个
            // 专家段在整张量内的偏移 = e × 每段字节。三张量的 offset 在分片数据区各占
            // 一段（互不相同），故三段分别用自己的 shard/offset/每段字节，不能拿
            // gate_exps 一张张量三等分当三段。
            const Qwen4expTensor* gt = plan.layer(il).find("ffn_gate_exps");
            const Qwen4expTensor* ut = plan.layer(il).find("ffn_up_exps");
            const Qwen4expTensor* dt = plan.layer(il).find("ffn_down_exps");
            if (gt == nullptr || ut == nullptr || dt == nullptr) {
                return fail(specError("ffn_gate_exps", "槽位填充缺专家张量", task));
            }
            const Qwen4expTensor* const segTensor[3] = {gt, ut, dt};
            if (hp.n_expert <= 0) {
                return fail(specError("overmem", "槽位填充缺专家数（n_expert<=0）", task));
            }
            // 每段几何：segRaw[seg] = 该张量 nbytes / n_expert；段缓冲按 alignUp32
            // （与 runtime/buffer.hpp「每段字节（页对齐后等大）」同口径）；段偏移
            // segOffset[seg] = 该专家段在整专家张量内 = e × segRaw。槽位表
            // per_segment_bytes 建池处须与此一致（批3 MoE 分派按它定位）。
            std::uint64_t segRaw[3] = {0, 0, 0};
            std::uint64_t segBytes[3] = {0, 0, 0};
            std::uint64_t segOffset[3] = {0, 0, 0};
            for (int seg = 0; seg < 3; ++seg) {
                const Qwen4expTensor* t = segTensor[seg];
                if (t->nbytes == 0 || t->nbytes % static_cast<std::uint64_t>(hp.n_expert) != 0) {
                    return fail(specError(t->name, "槽位填充专家段几何不整除", task));
                }
                segRaw[seg] = t->nbytes / static_cast<std::uint64_t>(hp.n_expert);
                segBytes[seg] = alignUpU64(segRaw[seg]);
                segOffset[seg] = segRaw[seg];  // 段缓冲按段顺序 0..N-1 逐槽位填充
            }
            if (segBytes[0] != segBytes[1] || segBytes[0] != segBytes[2]) {
                return fail(specError("overmem", "槽位填充三段段字节不等（建池口径不一致）", task));
            }
            const std::uint64_t segBufBytes = segBytes[0];  // 三段等大，建池 per_segment_bytes
            const std::uint64_t segRel = segBufBytes;       // 段 i 相对整专家张量的偏移（预留用）
            // 逐段分片来源：三张量各在自己的分片（offset 不同）。
            rt::VEShardSource shardSrc[3];
            for (int seg = 0; seg < 3; ++seg) {
                const Qwen4expTensor* t = segTensor[seg];
                ShardFile& sf = lc.shards.at(t->shard_index);
                shardSrc[seg] = rt::VEShardSource{
                    .shard_id = static_cast<int>(t->shard_index),
                    .header_end = sf.header_end,
                    .alignment = sf.alignment != 0 ? sf.alignment
                                                   : engine::kOverMemDefaultAlignment,
                    .file_size = sf.file_size,
                };
            }
            for (int si = 0; si < nSlots; ++si) {
                const rt::VESlot* slot = poolRef.getSlot(il, si);
                if (slot == nullptr) {
                    return fail(specError("overmem", "槽位表缺槽位", task));
                }
                if (slot->per_segment_bytes != segBufBytes) {
                    return fail(specError("overmem",
                                          "槽位表段字节与实分不一致: " +
                                              std::to_string(slot->per_segment_bytes) +
                                              " != " + std::to_string(segBufBytes),
                                          task));
                }
                for (int seg = 0; seg < 3; ++seg) {
                    // 段地址换算（池注入的 trampoline；与 bindSegment 同口径，单一
                    // 来源在引擎 overmem_compute_segment_address）。第 si 槽位放第 si
                    // 个专家：段相对整专家张量偏移 = si × 每段字节（§5.1 第 e 个专家段）。
                    const std::uint64_t expertSegOffset =
                        static_cast<std::uint64_t>(si) * segRaw[seg];
                    rt::VESegmentAddress segAddr{};
                    int addrCode = 0;
                    if (!poolRef.segmentAddressFn()(shardSrc[seg], expertSegOffset,
                                                    segRaw[seg], &segAddr, &addrCode)) {
                        return fail(specError("overmem",
                                              "槽位段地址换算失败: " +
                                                  std::to_string(addrCode),
                                              task));
                    }
                    // 预留逐槽位（§6.1 P_slot = N × Σ_l b_l；b_l 页对齐段字节）。
                    overmem_reserve_add(reserve, segRel);
                    // 分配真实缓冲（全有或全无由外层 fail 回滚兜住）。
                    rt::BufferDesc desc;
                    desc.bytes = segBufBytes;
                    desc.access = rt::Access::ReadWrite;
                    rt::BufferId id = 0;
                    void* ptr = nullptr;
                    rt::Bytes outBytes = 0;
                    const rt::Status st = pool.allocate(desc, id, ptr, outBytes, task);
                    if (st.code != rt::Status::Code::Ok) {
                        return fail(runtimeError(st, "overmem_slot_segment", task));
                    }
                    // 逐段读入（readAt 吃文件绝对偏移 = 段绝对起点 + 张量在分片内偏移；
                    // 与整张量读 sf.data_base + t.offset 同口径）。
                    const Qwen4expTensor* t = segTensor[seg];
                    ShardFile& sf = lc.shards.at(t->shard_index);
                    if (!sf.readAt(segAddr.absolute_start + t->offset,
                                   static_cast<std::uint8_t*>(ptr), segRaw[seg])) {
                        pool.release(id, "g09.hybrid.overmem_slot");
                        return fail(ioError("overmem_slot_segment", "读取槽位段失败", task));
                    }
                    Qwen4expWeights::OverMemSlotSegment rec;
                    rec.layer = il;
                    rec.slot_index = si;
                    rec.segment = seg;
                    rec.buffer_id = id;
                    rec.host = static_cast<const std::uint8_t*>(ptr);
                    rec.bytes = segBufBytes;
                    rec.read_bytes = segRaw[seg];
                    rec.seg_offset = segOffset[seg];
                    slotSegments.push_back(rec);
                }
            }
        }
    }

    // ---- 逐层张量 ----
    for (int il = 0; il < hp.block_count; ++il) {
        Qwen4expLayerWeights& lw = w.layers[static_cast<std::size_t>(il)];
        const Qwen4expLayerKind kind = plan.layer_kind(il);
        const auto& desc = plan.layer(il);
        auto slot = [&](const char* name) -> const Qwen4expTensor* {
            return desc.find(name);
        };
        HybridStatus st;
        auto up = [&](const char* name, rt::BufferId* dst, std::uint64_t nbytes,
                      bool expectMacro = true) -> HybridStatus {
            const Qwen4expTensor* t = slot(name);
            if (t == nullptr) return specError(name, "层 " + std::to_string(il) + " 缺张量", task);
            HybridStatus s = uploadSimple(lc, t, dst, task, nullptr, reserve);
            if (!s.ok()) return s;
            if (expectMacro) { totalBytes += nbytes != 0 ? nbytes : t->nbytes; }
            return okStatus(task);
        };

        // 共有：HC（down_inject 按输出行切分）
        st = up("hc_attn_norm", &lw.hc_attn_norm, 0);
        if (!st.ok()) return fail(st);
        st = uploadSplitDownInject(lc, slot("hc_attn_down_inject"), g.hc_lr, g.hc,
                                   &lw.hc_attn_down_dtype, &lw.hc_attn_down, &lw.hc_attn_inject,
                                   &lw.hc_attn_down_inject_fused, task, reserve);
        if (!st.ok()) return fail(st);
        lw.hc_attn_inject_dtype = lw.hc_attn_down_dtype;
        { auto* tt=slot("hc_attn_down_inject"); auto add=tt?tt->nbytes:0; totalBytes+=add; }
        st = up("hc_attn_up", &lw.hc_attn_up, 0);
        if (!st.ok()) return fail(st);
        {
            const Qwen4expTensor* t = slot("hc_attn_up");
            if (t == nullptr || !weight_dtype_from_name(t->dtype, &lw.hc_attn_up_dtype)) {
                return fail(specError("hc_attn_up", "dtype 不支持", task));
            }
        }
        st = up("hc_ffn_norm", &lw.hc_ffn_norm, 0);
        if (!st.ok()) return fail(st);
        st = uploadSplitDownInject(lc, slot("hc_ffn_down_inject"), g.hc_lr, g.hc,
                                   &lw.hc_ffn_down_dtype, &lw.hc_ffn_down, &lw.hc_ffn_inject,
                                   &lw.hc_ffn_down_inject_fused, task, reserve);
        if (!st.ok()) return fail(st);
        lw.hc_ffn_inject_dtype = lw.hc_ffn_down_dtype;
        { auto* tt=slot("hc_ffn_down_inject"); auto add=tt?tt->nbytes:0; totalBytes+=add; }
        st = up("hc_ffn_up", &lw.hc_ffn_up, 0);
        if (!st.ok()) return fail(st);
        {
            const Qwen4expTensor* t = slot("hc_ffn_up");
            if (t == nullptr || !weight_dtype_from_name(t->dtype, &lw.hc_ffn_up_dtype)) {
                return fail(specError("hc_ffn_up", "dtype 不支持", task));
            }
        }
        // 共有：MoE
        st = up("ffn_gate_inp", &lw.ffn_gate_inp, 0);
        if (!st.ok()) return fail(st);
        st = up("ffn_gate_inp_shexp", &lw.ffn_gate_inp_shexp, 0);
        if (!st.ok()) return fail(st);
        {
            const Qwen4expTensor* t = slot("ffn_gate_exps");
            if (t == nullptr || t->dtype != "Q4_K") {
                return fail(specError("ffn_gate_exps", "主模型 exps 必须 Q4_K（moe_experts 硬口径）",
                                      task));
            }
        }
        // 批2：槽位填充激活时，专家三段不整张量分配——lw.ffn_*_exps 保持 0，段缓冲
        // 记账在上方预建的 slotSegments 里（(层,槽,段)→缓冲 id/指针），供批3 MoE 分派
        // 消费；off / 未激活时本分支不走，逐张量分配逐位不变。
        if (slotFillActive) {
            if (slot("ffn_gate_exps") == nullptr || slot("ffn_up_exps") == nullptr ||
                slot("ffn_down_exps") == nullptr) {
                return fail(specError("ffn_gate_exps", "槽位填充缺专家张量", task));
            }
        } else {
            st = up("ffn_gate_exps", &lw.ffn_gate_exps, 0);
            if (!st.ok()) return fail(st);
            st = up("ffn_up_exps", &lw.ffn_up_exps, 0);
            if (!st.ok()) return fail(st);
            st = up("ffn_down_exps", &lw.ffn_down_exps, 0);
            if (!st.ok()) return fail(st);
        }
        // ---- VE01 固定槽位池（批1 接线 → 批2 槽位填充接管）----
        // 批1 此处只做了「逐专家 assign→bindSegment→release」的验地址消费；批2 槽位
        // 缓冲预建已在层循环前完成（真实段缓冲分配 + 逐槽位预留 + 逐段读入），池被真
        // 实接管，此处不再逐专家借还（批2 改动）。
        {
            const Qwen4expTensor* t = slot("ffn_gate_shexp");
            if (t == nullptr || t->dtype != "Q8_0") {
                return fail(specError("ffn_gate_shexp", "shexp 必须 Q8_0（moe_experts 硬口径）",
                                      task));
            }
        }
        st = up("ffn_gate_shexp", &lw.ffn_gate_shexp, 0);
        if (!st.ok()) return fail(st);
        st = up("ffn_up_shexp", &lw.ffn_up_shexp, 0);
        if (!st.ok()) return fail(st);
        st = up("ffn_down_shexp", &lw.ffn_down_shexp, 0);
        if (!st.ok()) return fail(st);

        if (kind == Qwen4expLayerKind::Ssm || kind == Qwen4expLayerKind::Ple) {
            st = up("attn_qkv_gate", &lw.attn_qkv_gate, 0);
            if (!st.ok()) return fail(st);
            {
                const Qwen4expTensor* t = slot("attn_qkv_gate");
                if (t == nullptr || !gdn_type_from_name(t->dtype, &lw.qkv_dtype)) {
                    return fail(specError("attn_qkv_gate", "dtype 不在 GDN 支持集", task));
                }
            }
            st = up("ssm_conv1d", &lw.ssm_conv1d, 0);
            if (!st.ok()) return fail(st);
            st = readHostFloats(lc, slot("ssm_dt_bias"), &lw.ssm_dt, task, reserve);
            if (!st.ok()) return fail(st);
            { const Qwen4expTensor* t = slot("ssm_dt_bias"); totalBytes += t ? t->nbytes : 0; }
            st = readHostFloats(lc, slot("ssm_a"), &lw.ssm_a, task, reserve);
            if (!st.ok()) return fail(st);
            { const Qwen4expTensor* t = slot("ssm_a"); totalBytes += t ? t->nbytes : 0; }
            st = up("ssm_beta_alpha", &lw.ssm_beta_alpha, 0);
            if (!st.ok()) return fail(st);
            {
                const Qwen4expTensor* t = slot("ssm_beta_alpha");
                if (t == nullptr || !gdn_type_from_name(t->dtype, &lw.beta_alpha_dtype)) {
                    return fail(specError("ssm_beta_alpha", "dtype 不在 GDN 支持集", task));
                }
            }
            st = readHostFloats(lc, slot("ssm_norm"), &lw.ssm_norm_host, task, reserve);
            if (!st.ok()) return fail(st);
            { const Qwen4expTensor* t = slot("ssm_norm"); totalBytes += t ? t->nbytes : 0; }
            st = up("ssm_out", &lw.ssm_out, 0);
            if (!st.ok()) return fail(st);
            {
                const Qwen4expTensor* t = slot("ssm_out");
                if (t == nullptr || !weight_dtype_from_name(t->dtype, &lw.ssm_out_dtype)) {
                    return fail(specError("ssm_out", "dtype 不支持", task));
                }
            }
            if (kind == Qwen4expLayerKind::Ple) {
                st = up("ple_key", &lw.ple_key, 0);
                if (!st.ok()) return fail(st);
                st = up("ple_value", &lw.ple_value, 0);
                if (!st.ok()) return fail(st);
                {
                    const Qwen4expTensor* t = slot("ple_key");
                    if (t == nullptr || !weight_dtype_from_name(t->dtype, &lw.ple_key_dtype)) {
                        return fail(specError("ple_key", "dtype 不支持", task));
                    }
                    t = slot("ple_value");
                    if (t == nullptr || !weight_dtype_from_name(t->dtype, &lw.ple_value_dtype)) {
                        return fail(specError("ple_value", "dtype 不支持", task));
                    }
                }
                st = up("ple_norm_key", &lw.ple_norm_key, 0);
                if (!st.ok()) return fail(st);
                st = up("ple_norm_query", &lw.ple_norm_query, 0);
                if (!st.ok()) return fail(st);
                st = up("ple_norm_conv", &lw.ple_norm_conv, 0);
                if (!st.ok()) return fail(st);
                st = up("ple_conv1d", &lw.ple_conv1d, 0);
                if (!st.ok()) return fail(st);
                {
                    const Qwen4expTensor* t = slot("ple_conv1d");
                    if (t == nullptr || (t->dtype != "BF16" && t->dtype != "F32")) {
                        return fail(specError("ple_conv1d", "dtype 只支持 BF16/F32", task));
                    }
                    lw.ple_conv_bf16 = t->dtype == "BF16";
                }
            }
        } else {  // ATTN
            auto attnUp = [&](const char* name, rt::BufferId* dst, WeightDtype* dtOut) -> HybridStatus {
                const Qwen4expTensor* t = slot(name);
                if (t == nullptr) return specError(name, "层 " + std::to_string(il) + " 缺张量", task);
                if (!weight_dtype_from_name(t->dtype, dtOut)) {
                    return specError(name, "dtype 不支持（" + t->dtype + "）", task);
                }
                HybridStatus s = uploadSimple(lc, t, dst, task, nullptr, reserve);
                if (!s.ok()) return s;
                totalBytes += t->nbytes;
                return okStatus(task);
            };
            st = attnUp("attn_q", &lw.attn_q, &lw.attn_q_dtype);
            if (!st.ok()) return fail(st);
            st = attnUp("attn_k", &lw.attn_k, &lw.attn_k_dtype);
            if (!st.ok()) return fail(st);
            st = attnUp("attn_v", &lw.attn_v, &lw.attn_v_dtype);
            if (!st.ok()) return fail(st);
            st = attnUp("attn_output", &lw.attn_output, &lw.attn_output_dtype);
            if (!st.ok()) return fail(st);
            st = up("attn_q_norm", &lw.attn_q_norm, 0);
            if (!st.ok()) return fail(st);
            st = up("attn_k_norm", &lw.attn_k_norm, 0);
            if (!st.ok()) return fail(st);
            st = attnUp("indexer_q_proj", &lw.indexer_q_proj, &lw.indexer_q_dtype);
            if (!st.ok()) return fail(st);
            st = attnUp("indexer_k_proj", &lw.indexer_k_proj, &lw.indexer_k_dtype);
            if (!st.ok()) return fail(st);
            st = up("indexer_q_norm", &lw.indexer_q_norm, 0);
            if (!st.ok()) return fail(st);
            st = up("indexer_k_norm", &lw.indexer_k_norm, 0);
            if (!st.ok()) return fail(st);
        }
    }

    w.total_weight_bytes = totalBytes;
    // 预留提交：所有张量登记完成且填充成功（§2.1「全有或全无分配，再填充」）。
    // 断言（B2d 硬前置①，lead 22:55 裁定）：overmem 路径下已登记预留字节必须与
    // total_weight_bytes 逐位相等（reserved == total_weight_bytes）；任何不一致即
    // 说明有路径漏登记或多登记，属记账错误，确定性拒绝（不静默放行）。off 路径
    // （reserve==nullptr）本断言不触发，逐位不变。
    // 批2：槽位填充激活时预留口径改为逐槽位 N×Σ_l b_l（§6.1 P_slot），专家张量不再
    // 逐张量登记——断言与 total_weight_bytes（仍计专家张量全量）解耦为逐槽位记账。
    if (reserve != nullptr && !slotFillActive && reserve->reserved != totalBytes) {
        return fail(specError(
            "overmem",
            "预留记账与总权重字节数不一致: reserved=" +
                std::to_string(reserve->reserved) +
                " total_weight_bytes=" + std::to_string(totalBytes),
            task));
    }
    // 批2：槽位路径预留提交（§2.1 全有或全无）：逐槽位登记在此一次性提交。
    if (slotFillActive) {
        w.slot_segments = std::move(slotSegments);
    }
    commitReserve();
    // 进度类输出走 stderr（stdout 只留给 JSONL 结果，便于管道消费）。
    // 打印的是分块上限（min(maxBufferLength, 2GB)），设备实测 maxBufferLength 见
    // selftest 的 INFO 行，两者分开两行以免误读。
    std::fprintf(stderr, "g09: weights loaded: %llu bytes (%.2f GB), chunk cap = min(maxBufferLength, 2GB) = %llu bytes\n",
                 static_cast<unsigned long long>(totalBytes),
                 static_cast<double>(totalBytes) / 1e9,
                 static_cast<unsigned long long>(w.chunk_cap));
    out = std::move(w);
    return okStatus(task);
}

void release_qwen4exp_weights(rt::BufferPool& pool, Qwen4expWeights* weights) {
    if (weights == nullptr) return;
    auto rel = [&](rt::BufferId& id) {
        if (id != 0) {
            pool.release(id, "g09.hybrid.weights");
            id = 0;
        }
    };
    rel(weights->token_embd);
    rel(weights->output);
    rel(weights->output_hc_norm);
    rel(weights->output_hc_down);
    rel(weights->output_hc_up);
    for (auto& c : weights->ple_table.chunks) {
        if (c.id != 0) {
            pool.release(c.id, "g09.hybrid.weights");
            c.id = 0;
        }
    }
    weights->ple_table.chunks.clear();
    for (auto& lw : weights->layers) {
        rel(lw.hc_attn_norm);
        rel(lw.hc_attn_down);
        rel(lw.hc_attn_inject);
        rel(lw.hc_attn_down_inject_fused);
        rel(lw.hc_attn_up);
        rel(lw.hc_ffn_norm);
        rel(lw.hc_ffn_down);
        rel(lw.hc_ffn_inject);
        rel(lw.hc_ffn_down_inject_fused);
        rel(lw.hc_ffn_up);
        rel(lw.ffn_gate_inp);
        rel(lw.ffn_gate_inp_shexp);
        // 批2：槽位填充激活时 lw.ffn_*_exps 为 0（rel 对 0 no-op），专家段缓冲由
        // slot_segments 记账单独归还。
        rel(lw.ffn_gate_exps);
        rel(lw.ffn_up_exps);
        rel(lw.ffn_down_exps);
        rel(lw.ffn_gate_shexp);
        rel(lw.ffn_up_shexp);
        rel(lw.ffn_down_shexp);
        rel(lw.attn_qkv_gate);
        rel(lw.ssm_conv1d);
        rel(lw.ssm_beta_alpha);
        rel(lw.ssm_norm);
        rel(lw.ssm_out);
        rel(lw.ple_key);
        rel(lw.ple_value);
        rel(lw.ple_norm_key);
        rel(lw.ple_norm_query);
        rel(lw.ple_norm_conv);
        rel(lw.ple_conv1d);
        rel(lw.attn_q);
        rel(lw.attn_k);
        rel(lw.attn_v);
        rel(lw.attn_output);
        rel(lw.attn_q_norm);
        rel(lw.attn_k_norm);
        rel(lw.indexer_q_proj);
        rel(lw.indexer_k_proj);
        rel(lw.indexer_q_norm);
        rel(lw.indexer_k_norm);
    }
    weights->layers.clear();
    weights->token_embd_host = nullptr;
    weights->output_host = nullptr;
    weights->output_row_bytes = 0;
    weights->total_weight_bytes = 0;
    // 批2：槽位段缓冲归还（overmem 激活时非空；off 时为空 no-op）。
    for (auto& seg : weights->slot_segments) {
        if (seg.buffer_id != 0) {
            pool.release(seg.buffer_id, "g09.hybrid.overmem_slot");
            seg.buffer_id = 0;
        }
        seg.host = nullptr;
    }
    weights->slot_segments.clear();
    weights->slot_segments.shrink_to_fit();
    // 批4：存储读取器上下文（关分片 fd；overmem off 时空 = no-op）。
    weights->overmem_storage.reset();
}

// ---------------------------------------------------------------------------
// J01：分页 KV/indexer 页的内部辅助
// ---------------------------------------------------------------------------

namespace {

bool parseU32Strict(const char* text, std::uint32_t* out) {
    if (text == nullptr || text[0] == '\0') return false;
    std::uint64_t v = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10 + static_cast<std::uint64_t>(*p - '0');
        if (v > 0xFFFFFFFFull) return false;
    }
    *out = static_cast<std::uint32_t>(v);
    return true;
}

// 解析分页 env：QWEN4EXP_PAGED（默认 0=关）与 QWEN4EXP_PAGE_TOKENS（默认 32）。
// paged 开时 page_tokens 必须为正整数且为 4 的倍数（QSA r=4 块对齐），并 ≤ max_ctx；
// 非法值 → InvalidArgument（open 拒收）。paged 关时不检查 PAGE_TOKENS（关态零变化）。
HybridStatus parsePagedEnv(std::uint32_t max_ctx, bool* outPaged, std::uint32_t* outPageTokens,
                           std::string_view task) {
    bool paged = false;
    const char* pagedEnv = rt::forceBaselineEnabled() ? nullptr : std::getenv("QWEN4EXP_PAGED");
    if (const char* env = pagedEnv) {
        if (env[0] == '\0' || std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
            std::strcmp(env, "off") == 0) {
            paged = false;
        } else if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
                   std::strcmp(env, "on") == 0) {
            paged = true;
        } else {
            return invalidArg("QWEN4EXP_PAGED", "QWEN4EXP_PAGED 非法值（应为 0 或 1）", task);
        }
    }
    std::uint32_t pageTokens = kQwen4expDefaultPageTokens;
    if (paged) {
        if (const char* env = std::getenv("QWEN4EXP_PAGE_TOKENS")) {
            if (!parseU32Strict(env, &pageTokens)) {
                return invalidArg("QWEN4EXP_PAGE_TOKENS",
                                  "QWEN4EXP_PAGE_TOKENS 非法值（应为正整数）", task);
            }
        }
        if (pageTokens == 0 || pageTokens > max_ctx || (pageTokens % 4u) != 0u) {
            return invalidArg("QWEN4EXP_PAGE_TOKENS",
                              "QWEN4EXP_PAGE_TOKENS 必须在 [4, max_ctx] 且为 4 的倍数", task);
        }
        const std::uint64_t pages =
            (static_cast<std::uint64_t>(max_ctx) + pageTokens - 1) / pageTokens;
        if (pages > kQwen4expMaxPagesPerLayer) {
            return invalidArg("max_ctx", "分页页数超过上限 kQwen4expMaxPagesPerLayer", task);
        }
    }
    *outPaged = paged;
    *outPageTokens = pageTokens;
    return okStatus(task);
}

HybridStatus allocZeroPage(rt::BufferPool& pool, std::uint64_t bytes, Qwen4expPagePtr* out,
                           std::string_view task) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::BufferId bid = 0;
    void* p = nullptr;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, bid, p, outBytes, task);
    if (st.code != rt::Status::Code::Ok) return runtimeError(st, "paged.page", task);
    std::memset(p, 0, static_cast<std::size_t>(outBytes));
    auto pg = std::make_shared<Qwen4expPage>();
    pg->id = bid;
    pg->cpu = p;
    pg->bytes = outBytes;
    pg->pool = &pool;
    *out = std::move(pg);
    return okStatus(task);
}

// 取可写页（内部核心）：缺页惰性分配（清零）；共享页（use_count>1）写时复制——
// 分配新页整页拷贝后替换页表项（旧页引用减 1、内容不被修改）；独占页原样返回。
HybridStatus writablePage(rt::BufferPool& pool, Qwen4expPagePtr& slot, std::uint64_t bytes,
                          std::string_view task) {
    if (bytes == 0) return invalidArg("page", "页字节数为 0（非分页会话）", task);
    if (!slot) {
        Qwen4expPagePtr pg;
        HybridStatus st = allocZeroPage(pool, bytes, &pg, task);
        if (st.ok()) slot = std::move(pg);
        return st;
    }
    if (slot.use_count() > 1) {
        Qwen4expPagePtr pg;
        HybridStatus st = allocZeroPage(pool, bytes, &pg, task);
        if (!st.ok()) return st;
        const std::uint64_t n = std::min(pg->bytes, slot->bytes);
        if (n > 0) std::memcpy(pg->cpu, slot->cpu, static_cast<std::size_t>(n));
        slot = std::move(pg);
    }
    return okStatus(task);
}

}  // namespace

Qwen4expPage::~Qwen4expPage() {
    if (id != 0 && pool != nullptr) pool->release(id, "j01.pages");
}

// ---------------------------------------------------------------------------
// 会话状态
// ---------------------------------------------------------------------------

// 会话侧消费面（批1）：把 load 期构造的池（unique_ptr 拥有）转 shared_ptr 挂进会话。
// 池禁拷贝/移动：只能转 shared_ptr 共享所有权。空数组 = 不改会话（逐位不变）。
// 单会话场景（cmd）用本函数；serve 多请求共享用 _shared 版（shared_ptr 向量常驻，
// 每会话复制引用，首会话结束不析构池）。批3 起 MoE 分派经 session.slot_pools 消费。
void qwen4exp_session_attach_slot_pools(
    Qwen4expSession& session, std::vector<std::unique_ptr<rt::VESlotPool>>&& pools) {
    if (pools.empty()) return;
    session.slot_pools.clear();
    session.slot_pools.reserve(pools.size());
    for (auto& p : pools) {
        session.slot_pools.push_back(std::shared_ptr<rt::VESlotPool>(p.release()));
    }
}

// 多请求共享版（serve）：池以 shared_ptr 向量常驻模型级资源，每会话 attach 时复制
// shared_ptr 引用（不独占、不移动）——首会话结束不析构池，后续会话仍可用。空向量
// = 不改会话（逐位不变）。
void qwen4exp_session_attach_slot_pools_shared(
    Qwen4expSession& session,
    const std::vector<std::shared_ptr<rt::VESlotPool>>& pools) {
    if (pools.empty()) return;
    session.slot_pools = pools;  // shared_ptr 复制：引用计数共享同一池对象
}

// B2 修复：按会话配置（max_ctx）估算会话态上界（load 期反算 N 用）。与 open_qwen4exp_session
// 同几何口径：ATTN 层 KV/indexer（paged 时只页 0）、H03 rope 派生缓存、SSM/conv 双缓冲、
// PLE hist 双缓冲；逐缓冲按页对齐（align = BufferPool::usableAlignment()）向上取整——open 期
// 每个 allocZero 的 outBytes 就是该对齐后的字节并计入 state_bytes，故估算值 = 该 max_ctx 下
// 真实 state_bytes 的上界（真实 ≤ 估算）。估算取不到（max_ctx 非法 / paged env 非法 / K03 与
// paged 冲突 / 页大小不与 ratio 对齐 / 对齐未知）→ ok=false，调用方须确定性拒绝，不得置 0 放行。
Qwen4expSessionStateEstimate qwen4exp_estimate_session_state(
    const Qwen4expPlan& plan, std::uint32_t max_ctx, bool* ok,
    std::uint64_t align, std::string_view task) {
    Qwen4expSessionStateEstimate est;
    if (ok != nullptr) *ok = false;
    if (max_ctx == 0 || max_ctx > (1u << 24)) return est;
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    bool paged = false;
    std::uint32_t pageTokens = kQwen4expDefaultPageTokens;
    const HybridStatus envSt = parsePagedEnv(max_ctx, &paged, &pageTokens, task);
    if (!envSt.ok()) return est;
    if (paged && k03::precision_switches().any()) return est;
    if (paged) {
        for (int il = 0; il < hp.block_count; ++il) {
            if (plan.layer_kind(il) != Qwen4expLayerKind::Attn) continue;
            const int ratio = (il < static_cast<int>(g.compress_ratios.size()))
                                  ? g.compress_ratios[static_cast<std::size_t>(il)]
                                  : 0;
            if (ratio <= 0 || (pageTokens % static_cast<std::uint32_t>(ratio)) != 0u) return est;
        }
    }
    if (align == 0) return est;  // 对齐未知 → 估算不可信（调用方确定性拒绝）
    const std::uint64_t al = align;
    auto alignUp = [al](std::uint64_t v) -> std::uint64_t {
        return ((v + al - 1) / al) * al;
    };
    const std::uint64_t hist_len =
        static_cast<std::uint64_t>(g.ple_kernel > 0 ? g.ple_kernel - 1 : 0) *
        static_cast<std::uint64_t>(g.ple_ngram > 0 ? g.ple_ngram : 0);
    const std::uint64_t convRows =
        static_cast<std::uint64_t>(g.ssm_conv_kernel > 0 ? g.ssm_conv_kernel - 1 : 0);
    std::uint64_t s = 0;
    for (int il = 0; il < hp.block_count; ++il) {
        const Qwen4expLayerKind kind = plan.layer_kind(il);
        if (kind == Qwen4expLayerKind::Attn) {
            if (paged) {
                // open 只分配页 0（KV + indexer 各一页）
                s += alignUp(2ull * static_cast<std::uint64_t>(g.n_kv_head) * pageTokens *
                             static_cast<std::uint64_t>(g.head_dim) * sizeof(float));
                s += alignUp(static_cast<std::uint64_t>(pageTokens) *
                             static_cast<std::uint64_t>(g.idx_dim) * sizeof(float));
            } else {
                s += alignUp(2ull * static_cast<std::uint64_t>(g.n_kv_head) * max_ctx *
                             static_cast<std::uint64_t>(g.head_dim) * sizeof(float));
                s += alignUp(static_cast<std::uint64_t>(max_ctx) *
                             static_cast<std::uint64_t>(g.idx_dim) * sizeof(float));
            }
            // H03 rope 缓存：open 期 registerClear=false（不计 state_bytes）；但若分配失败/
            // 合法值不满足则 open 会拒 —— 估算不计入（与 open 期 state_bytes 口径一致）。
        } else {
            const std::uint64_t convBytes =
                convRows * static_cast<std::uint64_t>(g.conv_dim) * sizeof(float);
            s += 2 * alignUp(convBytes);
            const std::uint64_t stateBytes =
                static_cast<std::uint64_t>(g.ssm_v_heads) * g.ssm_head_dim * g.ssm_head_dim *
                sizeof(float);
            s += 2 * alignUp(stateBytes);
            if (kind == Qwen4expLayerKind::Ple) {
                const std::uint64_t pleBytes =
                    hist_len * static_cast<std::uint64_t>(g.hc_dim) * sizeof(float);
                s += 2 * alignUp(pleBytes);
            }
        }
    }
    est.s_state = static_cast<std::int64_t>(s);
    if (ok != nullptr) *ok = true;
    return est;
}

HybridStatus open_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   std::uint32_t max_ctx, Qwen4expSession& out,
                                   std::string_view task) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (max_ctx == 0 || max_ctx > (1u << 24)) {
        return invalidArg("max_ctx", "max_ctx 必须在 [1, 2^24]", task);
    }
    bool paged = false;
    std::uint32_t pageTokens = kQwen4expDefaultPageTokens;
    {
        HybridStatus envSt = parsePagedEnv(max_ctx, &paged, &pageTokens, task);
        if (!envSt.ok()) return envSt;
    }
    // K03：精度实验只对非分页会话（默认路径）生效；分页会话 + 任一 K03 开关 → 拒收。
    if (paged && k03::precision_switches().any()) {
        return invalidArg("QWEN4EXP_K03_*",
                          "K03 精度实验只支持非分页会话（QWEN4EXP_PAGED 须关）", task);
    }
    if (paged) {
        for (int il = 0; il < hp.block_count; ++il) {
            if (plan.layer_kind(il) != Qwen4expLayerKind::Attn) continue;
            const int ratio = (il < static_cast<int>(g.compress_ratios.size()))
                                  ? g.compress_ratios[static_cast<std::size_t>(il)]
                                  : 0;
            if (ratio <= 0 || (pageTokens % static_cast<std::uint32_t>(ratio)) != 0u) {
                return invalidArg("QWEN4EXP_PAGE_TOKENS",
                                  "页大小必须与 QSA compress_ratio 对齐（page_tokens % ratio == 0）",
                                  task);
            }
        }
    }
    Qwen4expSession s;
    s.max_ctx = max_ctx;
    s.position = 0;
    s.n_layer = hp.block_count;
    const std::size_t nl = static_cast<std::size_t>(hp.block_count);
    s.paged = paged;
    s.page_tokens = paged ? pageTokens : 0;
    if (paged) {
        s.kv_page_bytes = 2ull * static_cast<std::uint64_t>(g.n_kv_head) * pageTokens *
                          static_cast<std::uint64_t>(g.head_dim) * sizeof(float);
        s.idx_page_bytes = static_cast<std::uint64_t>(pageTokens) *
                           static_cast<std::uint64_t>(g.idx_dim) * sizeof(float);
        const std::size_t maxPages =
            (static_cast<std::size_t>(max_ctx) + pageTokens - 1) / pageTokens;
        s.kv_pages.assign(nl, {});
        s.idx_pages.assign(nl, {});
        for (int il = 0; il < hp.block_count; ++il) {
            if (plan.layer_kind(il) == Qwen4expLayerKind::Attn) {
                s.kv_pages[static_cast<std::size_t>(il)].assign(maxPages, nullptr);
                s.idx_pages[static_cast<std::size_t>(il)].assign(maxPages, nullptr);
            }
        }
    }
    s.kv_state.assign(nl, 0);
    s.kv_state_cpu.assign(nl, nullptr);
    s.indexer_cache.assign(nl, 0);
    s.indexer_cache_cpu.assign(nl, nullptr);
    s.ssm_conv_a.assign(nl, 0);
    s.ssm_conv_b.assign(nl, 0);
    s.ssm_state_a.assign(nl, 0);
    s.ssm_state_b.assign(nl, 0);
    s.ssm_state_cpu_a.assign(nl, nullptr);  // K03：SSM state f16 舍入用的 CPU 视图
    s.ssm_state_cpu_b.assign(nl, nullptr);
    s.ssm_conv_cur.assign(nl, 0);
    s.ssm_state_cur.assign(nl, 0);
    s.ple_hist_a.assign(nl, 0);
    s.ple_hist_b.assign(nl, 0);
    s.ple_hist_cur.assign(nl, 0);
    s.h03_pooled_rope.assign(nl, 0);
    s.h03_pooled_rope_cpu.assign(nl, nullptr);
    s.h03_pooled_rope_blocks.assign(nl, 0);
    s.h03_pooled_rope_cap.assign(nl, 0);

    const std::uint64_t hist_len = static_cast<std::uint64_t>(g.ple_kernel > 0 ? g.ple_kernel - 1 : 0) *
                                   static_cast<std::uint64_t>(g.ple_ngram > 0 ? g.ple_ngram : 0);

    // 批1：会话状态字节（S_state 口径）从 open 期实际分配汇总（含 clear_ranges 登记
    // 的清零缓冲）；execute 期预算复核用它。
    std::uint64_t stateBytesTotal = 0;
    // I-fix（H03 rope cache × I01 布局）：H03 ④ 的 h03_pooled_rope 是可按块重算的派生
    // 加速缓存，不属于逐层状态，**不登记进 clear_ranges**。
    // 按固定布局逐层消费 clear_ranges（Attn 2 项 kv/idx、SSM 4 项、PLE 6 项，只容忍
    // 尾随附加项）——层间插入 rope cache 会让后续层全部错位；完全不登记则布局与 plan
    // 恒等。clear/fork/commit 也不再整块拷贝/清零该缓存：凡恢复（clear/fork/commit/
    // branch/accept/discard）都把已缓存块数清零，下一次 append 从块 0 重算
    // （语义见 invalidateRopeCache）。
    auto allocZero = [&](std::uint64_t bytes, const std::string& name, rt::BufferId* id,
                         void** ptr, bool registerClear = true) -> HybridStatus {
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        rt::BufferId bid = 0;
        void* p = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = pool.allocate(desc, bid, p, outBytes, task);
        if (st.code != rt::Status::Code::Ok) return runtimeError(st, name, task);
        std::memset(p, 0, static_cast<std::size_t>(outBytes));
        *id = bid;
        if (ptr != nullptr) *ptr = p;
        if (registerClear) s.clear_ranges.push_back({p, outBytes});
        // 批1 ④（S_state 口径）：只计会话状态（KV/indexer/SSM/PLE/采样历史，即
        // clear_ranges 登记的缓冲）；H03 rope 派生缓存（registerClear=false）不计入。
        if (registerClear) stateBytesTotal += outBytes;
        return okStatus(task);
    };

    auto fail = [&](const HybridStatus& st) {
        release_qwen4exp_session(pool, &s);
        return st;
    };

    for (int il = 0; il < hp.block_count; ++il) {
        const Qwen4expLayerKind kind = plan.layer_kind(il);
        const std::size_t li = static_cast<std::size_t>(il);
        HybridStatus st;
        if (kind == Qwen4expLayerKind::Attn) {
            if (s.paged) {
                // J01：按需分页——open 只分配页 0（KV + indexer，清零），其余页写入
                // 时惰性分配；不占 clear_ranges（页表自身管理清空/释放）。
                Qwen4expPagePtr pg;
                st = allocZeroPage(pool, s.kv_page_bytes, &pg, task);
                if (!st.ok()) return fail(st);
                s.kv_pages[li][0] = std::move(pg);
                st = allocZeroPage(pool, s.idx_page_bytes, &pg, task);
                if (!st.ok()) return fail(st);
                s.idx_pages[li][0] = std::move(pg);
            } else {
                const std::uint64_t kvBytes =
                    2ull * g.n_kv_head * max_ctx * g.head_dim * sizeof(float);
                st = allocZero(kvBytes, "kv_state", &s.kv_state[li], &s.kv_state_cpu[li]);
                if (!st.ok()) return fail(st);
                const std::uint64_t idxBytes =
                    static_cast<std::uint64_t>(max_ctx) * g.idx_dim * sizeof(float);
                void* idxPtr = nullptr;
                st = allocZero(idxBytes, "indexer_cache", &s.indexer_cache[li], &idxPtr);
                if (!st.ok()) return fail(st);
                s.indexer_cache_cpu[li] = idxPtr;
            }
            // merge-J：H03 ④ pooled rope 位置缓存是派生加速缓存（不进 clear_ranges，见上），
            // 与 KV/indexer 是否分页无关 → paged 与非 paged 会话都分配（主模型 paged 时
            // 同样走缓存路径；useCache 仍按 size/非 0 守卫）。
            if (h03_enabled(H03Switch::RopeCache)) {
                // H03 ④：pooled rope 按块位置缓存 [cap, idx_dim] f32（cap = max_ctx/ratio）。
                const int ratio = (li < g.compress_ratios.size()) ? g.compress_ratios[li] : 0;
                if (ratio <= 0) {
                    return fail(invalidArg("compress_ratios", "H03 rope cache: compress_ratio 非法", task));
                }
                const std::uint64_t capBlocks = max_ctx / static_cast<std::uint64_t>(ratio);
                if (capBlocks == 0) {
                    return fail(invalidArg("max_ctx", "H03 rope cache: max_ctx 小于一个池化块", task));
                }
                const std::uint64_t cacheBytes = capBlocks * g.idx_dim * sizeof(float);
                void* cachePtr = nullptr;
                // registerClear=false：派生加速缓存不进 clear_ranges（见上）。
                st = allocZero(cacheBytes, "h03_pooled_rope", &s.h03_pooled_rope[li], &cachePtr,
                               false);
                if (!st.ok()) return fail(st);
                s.h03_pooled_rope_cpu[li] = cachePtr;
                s.h03_pooled_rope_cap[li] = static_cast<std::uint32_t>(capBlocks);
                s.h03_pooled_rope_blocks[li] = 0;
            }
        } else {
            const std::uint64_t histRows = static_cast<std::uint64_t>(g.ssm_conv_kernel - 1);
            const std::uint64_t convBytes = histRows * g.conv_dim * sizeof(float);
            st = allocZero(convBytes, "ssm_conv_a", &s.ssm_conv_a[li], nullptr);
            if (!st.ok()) return fail(st);
            st = allocZero(convBytes, "ssm_conv_b", &s.ssm_conv_b[li], nullptr);
            if (!st.ok()) return fail(st);
            const std::uint64_t stateBytes = static_cast<std::uint64_t>(g.ssm_v_heads) *
                                             g.ssm_head_dim * g.ssm_head_dim * sizeof(float);
            st = allocZero(stateBytes, "ssm_state_a", &s.ssm_state_a[li],
                           &s.ssm_state_cpu_a[li]);
            if (!st.ok()) return fail(st);
            st = allocZero(stateBytes, "ssm_state_b", &s.ssm_state_b[li],
                           &s.ssm_state_cpu_b[li]);
            if (!st.ok()) return fail(st);
            if (kind == Qwen4expLayerKind::Ple) {
                const std::uint64_t pleBytes = hist_len * g.hc_dim * sizeof(float);
                st = allocZero(pleBytes, "ple_hist_a", &s.ple_hist_a[li], nullptr);
                if (!st.ok()) return fail(st);
                st = allocZero(pleBytes, "ple_hist_b", &s.ple_hist_b[li], nullptr);
                if (!st.ok()) return fail(st);
            }
        }
    }
    s.tokens_seen.reserve(max_ctx);
    // 批1：会话状态字节（S_state 口径）= open 期分配汇总（与 clear_ranges 登记一致）。
    s.state_bytes = stateBytesTotal;
    rt::qprof::noteEnginePeak(static_cast<std::uint64_t>(s.state_bytes));
    out = std::move(s);
    return okStatus(task);
}

void release_qwen4exp_session(rt::BufferPool& pool, Qwen4expSession* session) {
    if (session == nullptr) return;
    auto relVec = [&](std::vector<rt::BufferId>& v) {
        for (rt::BufferId& id : v) {
            if (id != 0) {
                pool.release(id, "g09.hybrid.session");
                id = 0;
            }
        }
    };
    relVec(session->kv_state);
    relVec(session->indexer_cache);
    relVec(session->ssm_conv_a);
    relVec(session->ssm_conv_b);
    relVec(session->ssm_state_a);
    relVec(session->ssm_state_b);
    relVec(session->ple_hist_a);
    relVec(session->ple_hist_b);
    if (session->nextn_kv != 0) {
        pool.release(session->nextn_kv, "g09.hybrid.session");
        session->nextn_kv = 0;
    }
    if (session->nextn_indexer != 0) {
        pool.release(session->nextn_indexer, "g09.hybrid.session");
        session->nextn_indexer = 0;
    }
    if (session->nextn_pending_h != 0) {
        pool.release(session->nextn_pending_h, "g09.hybrid.session");
        session->nextn_pending_h = 0;
    }
    if (session->nextn_pred != 0) {
        pool.release(session->nextn_pred, "g09.hybrid.session");
        session->nextn_pred = 0;
    }
    session->nextn_kv_cpu = nullptr;
    session->nextn_indexer_cpu = nullptr;
    session->nextn_pending_h_cpu = nullptr;
    session->nextn_pred_cpu = nullptr;
    relVec(session->h03_pooled_rope);
    session->h03_pooled_rope_cpu.assign(session->h03_pooled_rope_cpu.size(), nullptr);
    std::fill(session->h03_pooled_rope_blocks.begin(), session->h03_pooled_rope_blocks.end(), 0);
    {
        auto& tx = session->txn;
        if (tx.ssm_snap != 0) pool.release(tx.ssm_snap, "i01.txn");
        if (tx.conv_snap != 0) pool.release(tx.conv_snap, "i01.txn");
        tx = Qwen4expSession::Txn{};
    }
    session->kv_state_cpu.assign(session->kv_state_cpu.size(), nullptr);
    session->indexer_cache_cpu.assign(session->indexer_cache_cpu.size(), nullptr);
    session->kv_pages.clear();
    session->idx_pages.clear();
    session->paged = false;
    session->page_tokens = 0;
    session->kv_page_bytes = 0;
    session->idx_page_bytes = 0;
    session->clear_ranges.clear();
    session->position = 0;
    session->tokens_seen.clear();
}

HybridStatus clear_qwen4exp_session(rt::BufferPool& pool, Qwen4expSession& session,
                                    std::string_view task) {
    // N1（J01 评审）：paged 会话的 clear 事务化——先为每个 ATTN 层分配好清零的新页 0
    // （2×层数次分配）；任一次失败 → fresh 析构归还已分配的新页并原样返回，会话
    // 页表 / clear_ranges（SSM/conv/PLE）/ position / txn 一概不动（不留半清空态）。
    // 全部成功后才进入「提交阶段」——该阶段不再有可失败操作。
    struct FreshZeroPages {
        std::size_t li = 0;
        Qwen4expPagePtr kv;
        Qwen4expPagePtr idx;
    };
    std::vector<FreshZeroPages> fresh;
    if (session.paged) {
        for (std::size_t li = 0; li < session.kv_pages.size(); ++li) {
            if (session.kv_pages[li].empty()) continue;
            FreshZeroPages f;
            f.li = li;
            HybridStatus st = allocZeroPage(pool, session.kv_page_bytes, &f.kv, task);
            if (!st.ok()) return st;
            st = allocZeroPage(pool, session.idx_page_bytes, &f.idx, task);
            if (!st.ok()) return st;
            fresh.push_back(std::move(f));
        }
    }
    // ---- 提交阶段（无失败点）----
    for (const auto& r : session.clear_ranges) {
        if (r.ptr != nullptr && r.bytes > 0) std::memset(r.ptr, 0, static_cast<std::size_t>(r.bytes));
    }
    if (session.paged) {
        // 清空 = 释放全部 KV/indexer 页（引用计数减；共享页留给其他引用方），再装
        // 上预先分配好的清零页 0（与 open 后的新会话状态一致）。
        for (std::size_t li = 0; li < session.kv_pages.size(); ++li) {
            for (auto& pg : session.kv_pages[li]) pg.reset();
            for (auto& pg : session.idx_pages[li]) pg.reset();
        }
        for (auto& f : fresh) {
            session.kv_pages[f.li][0] = std::move(f.kv);
            session.idx_pages[f.li][0] = std::move(f.idx);
        }
    }
    {
        auto& tx = session.txn;
        if (tx.ssm_snap != 0) pool.release(tx.ssm_snap, "i01.txn");
        if (tx.conv_snap != 0) pool.release(tx.conv_snap, "i01.txn");
        tx = Qwen4expSession::Txn{};
    }
    session.position = 0;
    session.tokens_seen.clear();
    std::fill(session.ssm_conv_cur.begin(), session.ssm_conv_cur.end(), 0);
    std::fill(session.ssm_state_cur.begin(), session.ssm_state_cur.end(), 0);
    std::fill(session.ple_hist_cur.begin(), session.ple_hist_cur.end(), 0);
    std::fill(session.h03_pooled_rope_blocks.begin(), session.h03_pooled_rope_blocks.end(), 0);
    return okStatus(task);
}

HybridStatus qwen4exp_paged_writable_page(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                          Qwen4expSession& session, int il, bool indexer,
                                          std::uint32_t page_index, Qwen4expPagePtr* out,
                                          std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    *out = nullptr;
    if (!session.paged) return invalidArg("session", "会话未开启分页", task);
    if (il < 0 || il >= plan.layer_count()) return invalidArg("il", "层号越界", task);
    if (plan.layer_kind(il) != Qwen4expLayerKind::Attn) {
        return invalidArg("il", "非 ATTN 层没有 KV/indexer 页", task);
    }
    const std::size_t li = static_cast<std::size_t>(il);
    std::vector<Qwen4expPagePtr>& tbl = indexer ? session.idx_pages[li] : session.kv_pages[li];
    if (page_index >= tbl.size()) {
        return invalidArg("page_index", "页号超过页数上限", task);
    }
    const std::uint64_t bytes = indexer ? session.idx_page_bytes : session.kv_page_bytes;
    HybridStatus st = writablePage(pool, tbl[page_index], bytes, task);
    if (!st.ok()) return st;
    *out = tbl[page_index];
    return okStatus(task);
}

HybridStatus qwen4exp_session_page_stats(const Qwen4expSession& session, Qwen4expPageStats* out,
                                         std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    if (!session.paged) return invalidArg("session", "会话未开启分页", task);
    Qwen4expPageStats st;
    auto scan = [&](const std::vector<std::vector<Qwen4expPagePtr>>& tables, std::uint64_t* pages) {
        for (const auto& tbl : tables) {
            for (const auto& pg : tbl) {
                if (!pg) continue;
                ++(*pages);
                const std::uint64_t refs = static_cast<std::uint64_t>(pg.use_count());
                st.refs_total += refs;
                if (refs > 1) ++st.shared_pages;
                st.live_bytes += pg->bytes;
            }
        }
    };
    scan(session.kv_pages, &st.kv_pages);
    scan(session.idx_pages, &st.idx_pages);
    *out = st;
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// 输入嵌入（CPU 行解码 + 广播到 hc 条流）
// ---------------------------------------------------------------------------

HybridStatus qwen4exp_embed_tokens(const Qwen4expPlan& plan, const Qwen4expWeights& weights,
                                   const std::int32_t* token_ids, std::uint32_t tokens,
                                   float* res_hc_host, std::string_view task) {
    if (token_ids == nullptr || res_hc_host == nullptr) {
        return invalidArg("tokens", "token_ids / res_hc_host 不能为空", task);
    }
    if (tokens == 0) return invalidArg("tokens", "tokens 必须 >= 1", task);
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (weights.token_embd == 0 || weights.token_embd_host == nullptr) {
        return invalidArg("token_embd", "token_embd 未加载", task);
    }
    std::vector<float> row(static_cast<std::size_t>(g.n_embd));
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const std::int32_t id = token_ids[t];
        if (id < 0 || static_cast<std::uint64_t>(id) >= hp.n_vocab) {
            return invalidArg("token_ids", "token id 越界：" + std::to_string(id), task);
        }
        const std::uint8_t* rp =
            weights.token_embd_host + static_cast<std::uint64_t>(id) * weights.token_embd_row_bytes;
        if (weights.token_embd_dtype == WeightDtype::Q8_0) {
            decode_q8_0_row(rp, static_cast<std::uint32_t>(g.n_embd), row.data());
        } else {
            std::memcpy(row.data(), rp, static_cast<std::size_t>(g.n_embd) * sizeof(float));
        }
        for (int c = 0; c < g.hc; ++c) {
            float* dst = res_hc_host + (static_cast<std::size_t>(t) * g.hc + c) * g.n_embd;
            std::memcpy(dst, row.data(), static_cast<std::size_t>(g.n_embd) * sizeof(float));
        }
    }
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// 层内子块：SSM / ATTN / MoE
// ---------------------------------------------------------------------------

namespace {

HybridStatus runSsmBlock(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                         const Geom& g, const Qwen4expLayerWeights& lw, Qwen4expSession& session,
                         int il, rt::BufferId cur, rt::BufferId block_out, std::uint32_t tokens,
                         Scratch& sc, std::string_view task) {
    const std::size_t li = static_cast<std::size_t>(il);
    // 1) GDN 输入变换（qkv/z 融合切分 + beta/alpha/gate）
    GdnDims dims;
    dims.n_embd = static_cast<std::uint32_t>(g.n_embd);
    dims.n_k_heads = static_cast<std::uint32_t>(g.ssm_k_heads);
    dims.n_v_heads = static_cast<std::uint32_t>(g.ssm_v_heads);
    dims.head_dim = static_cast<std::uint32_t>(g.ssm_head_dim);
    dims.tokens = tokens;
    GdnInputProjectOutputs proj;
    GdnStatus gs;
    {
        RT_PROFILE_SCOPE("ssm.input_proj");
        gs = gdn_input_project(cache, queues, pool, cur, lw.attn_qkv_gate, lw.qkv_dtype,
                               lw.ssm_beta_alpha, lw.beta_alpha_dtype, lw.ssm_dt.data(),
                               lw.ssm_a.data(), dims, proj, task);
    }
    if (!gs.ok()) return fromGdn(gs, task);
    sc.adopt(proj.qkv);
    sc.adopt(proj.z);
    sc.adopt(proj.beta);
    sc.adopt(proj.gate);

    // 2) 短卷积（无膨胀；历史滚动 a↔b）
    rt::BufferId convOut = 0;
    void* convOutPtr = nullptr;
    HybridStatus st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.conv_dim),
                               "ssm.conv_out", task, &convOut, &convOutPtr);
    if (!st.ok()) return st;
    const bool convCur = session.ssm_conv_cur[li] != 0;
    rt::BufferId convIn = convCur ? session.ssm_conv_b[li] : session.ssm_conv_a[li];
    rt::BufferId convNext = convCur ? session.ssm_conv_a[li] : session.ssm_conv_b[li];
    {
        RT_PROFILE_SCOPE("ssm.conv");
        gs = gdn_conv_step(cache, queues, proj.qkv, convIn, lw.ssm_conv1d, convOut, convNext,
                           static_cast<std::uint32_t>(g.conv_dim),
                           static_cast<std::uint32_t>(g.ssm_conv_kernel), tokens, task);
    }
    if (!gs.ok()) {
        sc.finishError(statusInFlight(fromGdn(gs, task)));
        return fromGdn(gs, task);
    }
    session.ssm_conv_cur[li] = convCur ? 0 : 1;

    // 3) q/k/v 准备（CPU：L2 归一 + q/k 周期重复到 v 头）
    const std::uint64_t v_hd = static_cast<std::uint64_t>(g.ssm_v_heads) * g.ssm_head_dim;
    std::vector<float> qAll(static_cast<std::size_t>(tokens * v_hd));
    std::vector<float> kAll(static_cast<std::size_t>(tokens * v_hd));
    std::vector<float> vAll(static_cast<std::size_t>(tokens * v_hd));
    {
        RT_PROFILE_SCOPE("ssm.prepare_qkv_cpu");
        gs = gdn_prepare_qkv(static_cast<const float*>(convOutPtr), dims, g.eps, qAll.data(),
                             kAll.data(), vAll.data(), task);
    }
    if (!gs.ok()) return fromGdn(gs, task);

    // 4) 逐 token AR 递推（state 双缓冲）
    Scratch tokSc(pool);
    rt::BufferId qb = 0, kb = 0, vb = 0, gateB = 0, betaB = 0, outB = 0;
    void *qp = nullptr, *kp = nullptr, *vp = nullptr, *gp = nullptr, *bp = nullptr, *op = nullptr;
    st = tokSc.alloc(floatsBytes(v_hd), "ssm.q", task, &qb, &qp);
    if (!st.ok()) return st;
    st = tokSc.alloc(floatsBytes(v_hd), "ssm.k", task, &kb, &kp);
    if (!st.ok()) return st;
    st = tokSc.alloc(floatsBytes(v_hd), "ssm.v", task, &vb, &vp);
    if (!st.ok()) return st;
    st = tokSc.alloc(floatsBytes(static_cast<std::uint64_t>(g.ssm_v_heads)), "ssm.gate", task,
                     &gateB, &gp);
    if (!st.ok()) return st;
    st = tokSc.alloc(floatsBytes(static_cast<std::uint64_t>(g.ssm_v_heads)), "ssm.beta", task,
                     &betaB, &bp);
    if (!st.ok()) return st;
    st = tokSc.alloc(floatsBytes(v_hd), "ssm.out", task, &outB, &op);
    if (!st.ok()) return st;

    bool stateCur = session.ssm_state_cur[li] != 0;
    rt::BufferId stateIn = stateCur ? session.ssm_state_b[li] : session.ssm_state_a[li];
    rt::BufferId stateNext = stateCur ? session.ssm_state_a[li] : session.ssm_state_b[li];
    const bool ssmF16 = k03::precision_switches().ssm_f16;  // K03（默认关）
    std::vector<float> outAll(static_cast<std::size_t>(tokens * v_hd));
    {
        RT_PROFILE_SCOPE("ssm.recurrent_loop");
        for (std::uint32_t t = 0; t < tokens; ++t) {
            {
                RT_PROFILE_SCOPE("ssm.rec_cpu_pack");
                std::memcpy(qp, qAll.data() + static_cast<std::size_t>(t * v_hd),
                            v_hd * sizeof(float));
                std::memcpy(kp, kAll.data() + static_cast<std::size_t>(t * v_hd),
                            v_hd * sizeof(float));
                std::memcpy(vp, vAll.data() + static_cast<std::size_t>(t * v_hd),
                            v_hd * sizeof(float));
                std::memcpy(gp, proj.gate_host + static_cast<std::size_t>(t) * g.ssm_v_heads,
                            static_cast<std::size_t>(g.ssm_v_heads) * sizeof(float));
                std::memcpy(bp, proj.beta_host + static_cast<std::size_t>(t) * g.ssm_v_heads,
                            static_cast<std::size_t>(g.ssm_v_heads) * sizeof(float));
            }
            GdnDims one = dims;
            one.tokens = 1;
            {
                RT_PROFILE_SCOPE("ssm.rec_gpu");
                gs = gdn_recurrent_step(cache, queues, qb, kb, vb, gateB, betaB, stateIn, outB,
                                        stateNext, one, task);
            }
            if (!gs.ok()) {
                tokSc.finishError(statusInFlight(fromGdn(gs, task)));
                sc.finishError(statusInFlight(fromGdn(gs, task)));
                return fromGdn(gs, task);
            }
            std::swap(stateIn, stateNext);
            // K03 SSM_F16：刚写出的 stateNext（swap 后的 stateIn）按 f16 存储语义舍入；
            // 下一步递推读到的即 float(half(state))，与 f16 存储逐位等价（见 precision 头）。
            if (ssmF16) {
                void* sp = (stateIn == session.ssm_state_a[li]) ? session.ssm_state_cpu_a[li]
                                                                : session.ssm_state_cpu_b[li];
                if (sp == nullptr) {
                    sc.finishError(false);
                    return invalidArg("QWEN4EXP_K03_SSM_F16",
                                      "SSM state 无 CPU 视图（非分页会话才支持）", task);
                }
                k03::round_f16_inplace(static_cast<float*>(sp),
                                       static_cast<std::size_t>(g.ssm_v_heads) * g.ssm_head_dim *
                                           g.ssm_head_dim);
            }
            {
                RT_PROFILE_SCOPE("ssm.rec_cpu_out");
                std::memcpy(outAll.data() + static_cast<std::size_t>(t * v_hd), op,
                            v_hd * sizeof(float));
            }
        }
    }
    // G09 移入缺陷（G10 修）：循环内每 token 交换 stateIn/stateNext，最终状态总是落在
    // stateIn；仅 T 为奇数时 stateIn 恰为「写后翻转」的缓冲。原实现无条件翻转
    // （stateCur ? 0 : 1）在 T 偶数后把 cur 指向旧缓冲（停在 T-2 步状态），后续 append
    // 读到过期 SSM state。改为按 stateIn 实际所在缓冲登记（等价于 T 奇数翻转、偶数不变）。
    session.ssm_state_cur[li] = (stateIn == session.ssm_state_b[li]) ? 1 : 0;
    tokSc.releaseAll();

    // 5) 门控归一（CPU：rms_norm(output, ssm_norm) × sigmoid(z)）
    rt::BufferId normedBuf = 0;
    void* normedPtr = nullptr;
    {
        RT_PROFILE_SCOPE("ssm.norm_gated_cpu");
        std::vector<float> normedAll(static_cast<std::size_t>(tokens * v_hd));
        gs = gdn_norm_gated(outAll.data(), lw.ssm_norm_host.data(), proj.z_host, dims, g.eps,
                            normedAll.data(), task);
        if (!gs.ok()) return fromGdn(gs, task);
        st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * v_hd), "ssm.normed", task,
                      &normedBuf, &normedPtr);
        if (!st.ok()) return st;
        copyToBuf(normedPtr, normedAll.data(), normedAll.size() * sizeof(float));
    }

    // 6) ssm_out 投影 → block_out [T, n_embd]
    Qwen4expStatus gst;
    {
        RT_PROFILE_SCOPE("ssm.out_proj");
        gst = gemm_apply(lw.ssm_out_dtype, cache, queues, lw.ssm_out, normedBuf, block_out,
                         static_cast<std::uint32_t>(v_hd), static_cast<std::uint32_t>(g.n_embd),
                         tokens, task);
    }
    if (!gst.ok()) return fromHc(gst, task);
    return okStatus(task);
}

// 一层 ATTN：逐 token 投影 + QSA + 稀疏注意力 + gate + wo。
HybridStatus runAttnBlock(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                          const Geom& g, const Qwen4expLayerWeights& lw, Qwen4expSession& session,
                          int il, rt::BufferId cur, rt::BufferId block_out, std::uint32_t tokens,
                          std::uint32_t pos_start, Scratch& sc, std::string_view task) {
    const std::size_t li = static_cast<std::size_t>(il);
    const k03::PrecisionSwitches k03sw = k03::precision_switches();  // K03（默认全关）
    const bool kvF16 = k03sw.kv_f16;
    const bool idxF16 = k03sw.idx_f16;
    // N2（J01 评审）：错误出口统一走 finishFail——与 PLE/SSM/FFN 子块同口径：在途
    // （Timeout/Cancelled）保留本次 Scratch 缓冲不释放，其余错误立即归还。
    auto finishFail = [&](const HybridStatus& e) -> HybridStatus {
        sc.finishError(statusInFlight(e));
        return e;
    };
    const std::uint32_t q_rows =
        static_cast<std::uint32_t>(2 * g.n_head * g.head_dim);
    const std::uint32_t k_rows = static_cast<std::uint32_t>(g.n_kv_head * g.head_dim);
    const std::uint32_t v_rows = static_cast<std::uint32_t>(g.n_kv_head * g.value_length);
    const std::uint32_t idx_q_rows = static_cast<std::uint32_t>(g.idx_h * g.idx_dim);

    // 1) 线性投影（全部 T 个 token 一次 gemm）
    rt::BufferId qgate = 0, kraw = 0, vraw = 0, idxqraw = 0, idxkraw = 0;
    void *qgateP = nullptr, *krawP = nullptr, *vrawP = nullptr, *idxqP = nullptr, *idxkP = nullptr;
    HybridStatus st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * q_rows),
                               "attn.qgate", task, &qgate, &qgateP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * k_rows), "attn.kraw", task,
                  &kraw, &krawP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * v_rows), "attn.vraw", task,
                  &vraw, &vrawP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * idx_q_rows), "attn.idxqraw",
                  task, &idxqraw, &idxqP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.idx_dim), "attn.idxkraw",
                  task, &idxkraw, &idxkP);
    if (!st.ok()) return finishFail(st);

    auto gemm = [&](WeightDtype dt, rt::BufferId w, rt::BufferId x, rt::BufferId y,
                    std::uint32_t rows) -> HybridStatus {
        const Qwen4expStatus s = gemm_apply(dt, cache, queues, w, x, y,
                                            static_cast<std::uint32_t>(g.n_embd), rows, tokens,
                                            task);
        if (!s.ok()) return fromHc(s, task);
        return okStatus(task);
    };
    // 延迟批次（仅超内存路径 allowed）：5 路投影都只读 cur、写区间互不相交 →
    // 同一批次一次 submitBatch、一次 wait；之后 CPU unpack 才读 qgateP（已就绪）。
    rt::deferred::BatchScope projBatch(cache, queues, pool, task);
    {
        RT_PROFILE_SCOPE("attn.proj.q");
        st = gemm(lw.attn_q_dtype, lw.attn_q, cur, qgate, q_rows);
    }
    if (!st.ok()) return finishFail(st);
    {
        RT_PROFILE_SCOPE("attn.proj.k");
        st = gemm(lw.attn_k_dtype, lw.attn_k, cur, kraw, k_rows);
    }
    if (!st.ok()) return finishFail(st);
    {
        RT_PROFILE_SCOPE("attn.proj.v");
        st = gemm(lw.attn_v_dtype, lw.attn_v, cur, vraw, v_rows);
    }
    if (!st.ok()) return finishFail(st);
    {
        RT_PROFILE_SCOPE("attn.proj.idxq");
        st = gemm(lw.indexer_q_dtype, lw.indexer_q_proj, cur, idxqraw, idx_q_rows);
    }
    if (!st.ok()) return finishFail(st);
    {
        RT_PROFILE_SCOPE("attn.proj.idxk");
        st = gemm(lw.indexer_k_dtype, lw.indexer_k_proj, cur, idxkraw,
                  static_cast<std::uint32_t>(g.idx_dim));
    }
    if (!st.ok()) return finishFail(st);
    {
        const rt::Status bs = projBatch.commit();
        if (bs.code != rt::Status::Code::Ok) {
            return finishFail(runtimeError(bs, "attn.proj.batch", task));
        }
    }

    // 2) q/gate 拆包（按 head 交错 [q(head_dim) | gate(head_dim)]）
    const std::uint64_t hd_tot = static_cast<std::uint64_t>(g.n_head) * g.head_dim;
    std::vector<float> qHost(static_cast<std::size_t>(tokens * hd_tot));
    std::vector<float> gateHost(static_cast<std::size_t>(tokens * hd_tot));
    rt::BufferId qBuf = 0, qNormed = 0, kNormed = 0, idxQNormed = 0;
    void* qBufP = nullptr;
    void* qNormedP = nullptr;
    void* kNormedP = nullptr;
    void* idxQNormedP = nullptr;
    {
    RT_PROFILE_SCOPE("attn.unpack_cpu");
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const float* src = static_cast<const float*>(qgateP) + static_cast<std::size_t>(t) * q_rows;
        for (int h = 0; h < g.n_head; ++h) {
            std::memcpy(&qHost[(static_cast<std::size_t>(t) * g.n_head + h) * g.head_dim],
                        src + static_cast<std::size_t>(h) * 2 * g.head_dim,
                        static_cast<std::size_t>(g.head_dim) * sizeof(float));
            std::memcpy(&gateHost[(static_cast<std::size_t>(t) * g.n_head + h) * g.head_dim],
                        src + static_cast<std::size_t>(h) * 2 * g.head_dim + g.head_dim,
                        static_cast<std::size_t>(g.head_dim) * sizeof(float));
        }
    }
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * hd_tot), "attn.q", task, &qBuf,
                  &qBufP);
    if (!st.ok()) return finishFail(st);
    copyToBuf(qBufP, qHost.data(), qHost.size() * sizeof(float));
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * hd_tot), "attn.q_normed", task,
                  &qNormed, &qNormedP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * k_rows), "attn.k_normed", task,
                  &kNormed, &kNormedP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * idx_q_rows), "attn.idxq_normed",
                  task, &idxQNormed, &idxQNormedP);
    if (!st.ok()) return finishFail(st);
    }

    auto rms = [&](rt::BufferId x, rt::BufferId y, rt::BufferId normW, std::uint32_t n,
                   std::uint32_t rows, const char* what) -> HybridStatus {
        const rt::Status rs = rt::grouped_rmsnorm(cache, queues, x, y, normW, n, 1, rows,
                                                  static_cast<float>(g.eps), task);
        if (rs.code != rt::Status::Code::Ok) return finishFail(runtimeError(rs, what, task));
        return okStatus(task);
    };
    // 延迟批次（仅超内存路径 allowed）：3 路 rmsnorm 输入互不相干、写区间不相交 →
    // 一个 submitBatch、一次 wait；之后 rope 才消费输出。
    rt::deferred::BatchScope rmsBatch(cache, queues, pool, task);
    {
        RT_PROFILE_SCOPE("attn.rmsnorm");
        st = rms(qBuf, qNormed, lw.attn_q_norm, static_cast<std::uint32_t>(g.head_dim),
                 tokens * static_cast<std::uint32_t>(g.n_head), "attn.q_norm");
        if (!st.ok()) return finishFail(st);
        st = rms(kraw, kNormed, lw.attn_k_norm, static_cast<std::uint32_t>(g.head_dim),
                 tokens * static_cast<std::uint32_t>(g.n_kv_head), "attn.k_norm");
        if (!st.ok()) return finishFail(st);
        st = rms(idxqraw, idxQNormed, lw.indexer_q_norm, static_cast<std::uint32_t>(g.idx_dim),
                 tokens * static_cast<std::uint32_t>(g.idx_h), "attn.idxq_norm");
        if (!st.ok()) return finishFail(st);
    }
    {
        const rt::Status bs = rmsBatch.commit();
        if (bs.code != rt::Status::Code::Ok) {
            return finishFail(runtimeError(bs, "attn.rmsnorm.batch", task));
        }
    }

    // IMRoPE 旋转维数 = 2·Σsections（主模型 sections=[11,11,10,0] → 64）
    std::uint32_t n_dims_rot = 0;
    for (int v : g.rope_sections) n_dims_rot += static_cast<std::uint32_t>(v > 0 ? v : 0);
    n_dims_rot *= 2u;

    // rope 工作区（两块缓冲轮转，max(8 头 × head_dim, ...) 个 float）
    std::uint32_t scratchFloats = static_cast<std::uint32_t>(g.head_dim) * 8u;
    scratchFloats = std::max(scratchFloats, static_cast<std::uint32_t>(g.n_kv_head * g.head_dim));
    scratchFloats = std::max(scratchFloats, static_cast<std::uint32_t>(g.idx_h * g.idx_dim));
    scratchFloats = std::max(scratchFloats, static_cast<std::uint32_t>(g.idx_dim));
    rt::BufferId ropeA = 0, ropeB = 0;
    void *ropeAP = nullptr, *ropeBP = nullptr;
    st = sc.alloc(floatsBytes(scratchFloats), "attn.rope_a", task, &ropeA, &ropeAP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(scratchFloats), "attn.rope_b", task, &ropeB, &ropeBP);
    if (!st.ok()) return finishFail(st);
    auto doRope = [&](const float* src, std::uint32_t n_heads, std::uint32_t hd,
                      std::uint32_t pos, float* dst) -> HybridStatus {
        const std::size_t bytes = static_cast<std::size_t>(n_heads) * hd * sizeof(float);
        copyToBuf(ropeAP, src, bytes);
        const rt::RopeParams p = makeRopeParams(g, n_heads, hd, n_dims_rot, pos);
        const rt::Status rs = rt::rope(cache, queues, ropeA, ropeB, p, task);
        if (rs.code != rt::Status::Code::Ok) return finishFail(runtimeError(rs, "attn.rope", task));
        std::memcpy(dst, ropeBP, bytes);
        return okStatus(task);
    };

    // H05 submit（QWEN4EXP_H05_BATCH=1，默认关 = 下面逐片/逐块路径零变化）：
    // 多 row 一次 dispatch 的批量 IMROPE。与 doRope 的逐片/逐块调用逐位相同
    // （rope_batch 内核算术与 rt::rope 逐语句相同；第 r 个 row 的位置
    // = pos0 + r·pos_step，四轴同值 —— 与 makeRopeParams 的四轴同 pos 一致）。
    // 超内存路径（deferred allowed）自动走 H05 的 rope_batch 路径（同一 rope_batch
    // 内核、逐位一致；省掉逐片 doRope 的 CPU 往返），默认全内存路径仍只认 env 开关。
    const bool h05Batch = rt::h05BatchEnabled() || rt::deferred::allowed();
    auto ropeBatch = [&](rt::BufferId xBuf, rt::BufferId yBuf, std::uint32_t nHeadsPerRow,
                         std::uint32_t hd, std::uint32_t nRows, std::uint32_t pos0,
                         std::uint32_t posStep) -> HybridStatus {
        rt::RopeBatchParams rp;
        rp.n_heads_per_row = nHeadsPerRow;
        rp.head_dim = hd;
        rp.n_dims_rot = n_dims_rot;
        rp.freq_base = g.rope_freq_base;
        for (int i = 0; i < 4; ++i) {
            rp.sections[static_cast<std::size_t>(i)] =
                static_cast<std::uint32_t>(i < static_cast<int>(g.rope_sections.size())
                                               ? g.rope_sections[static_cast<std::size_t>(i)]
                                               : 0);
        }
        rp.pos0 = pos0;
        rp.pos_step = posStep;
        const rt::Status rs = rt::rope_batch(cache, queues, xBuf, yBuf, rp, nRows, task);
        if (rs.code != rt::Status::Code::Ok) return runtimeError(rs, "attn.rope", task);
        return okStatus(task);
    };

    // q rope（每个 token 按 ≤8 头一片调 rt::rope：n_heads*head_dim ≤ 2049）
    std::vector<float> qRope(static_cast<std::size_t>(tokens * hd_tot));
    std::vector<float> kRope(static_cast<std::size_t>(tokens) * k_rows);
    std::vector<float> idxQRope(static_cast<std::size_t>(tokens) * idx_q_rows);
    if (h05Batch) {
        // H05：q/k/idxq 全部 token 各一条 rope_batch。三者写区间互不相交、彼此无依赖
        // → 同一延迟批次一次 submitBatch、一次 wait，之后统一拷回主机（同核同序）。
        rt::BufferId qRopeOut = 0, kRopeOut = 0, idxQRopeOut = 0;
        void *qRopeOutP = nullptr, *kRopeOutP = nullptr, *idxQRopeOutP = nullptr;
        {
            rt::deferred::BatchScope ropeScope(cache, queues, pool, task);
            {
                RT_PROFILE_SCOPE("attn.rope.q");
                st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * hd_tot),
                              "attn.rope_q_out", task, &qRopeOut, &qRopeOutP);
                if (!st.ok()) return st;
                st = ropeBatch(qNormed, qRopeOut, static_cast<std::uint32_t>(g.n_head),
                               static_cast<std::uint32_t>(g.head_dim), tokens, pos_start, 1);
                if (!st.ok()) return st;
            }
            {
                RT_PROFILE_SCOPE("attn.rope.k");
                st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * k_rows),
                              "attn.rope_k_out", task, &kRopeOut, &kRopeOutP);
                if (!st.ok()) return st;
                st = ropeBatch(kNormed, kRopeOut, static_cast<std::uint32_t>(g.n_kv_head),
                               static_cast<std::uint32_t>(g.head_dim), tokens, pos_start, 1);
                if (!st.ok()) return st;
            }
            {
                RT_PROFILE_SCOPE("attn.rope.idxq");
                st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * idx_q_rows),
                              "attn.rope_idxq_out", task, &idxQRopeOut, &idxQRopeOutP);
                if (!st.ok()) return st;
                st = ropeBatch(idxQNormed, idxQRopeOut, static_cast<std::uint32_t>(g.idx_h),
                               static_cast<std::uint32_t>(g.idx_dim), tokens, pos_start, 1);
                if (!st.ok()) return st;
            }
            const rt::Status bs = ropeScope.commit();
            if (bs.code != rt::Status::Code::Ok) {
                return finishFail(runtimeError(bs, "attn.rope.batch", task));
            }
        }
        copyToBuf(qRope.data(), qRopeOutP, qRope.size() * sizeof(float));
        copyToBuf(kRope.data(), kRopeOutP, kRope.size() * sizeof(float));
        copyToBuf(idxQRope.data(), idxQRopeOutP, idxQRope.size() * sizeof(float));
    } else {
    RT_PROFILE_SCOPE("attn.rope.q");
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (int h0 = 0; h0 < g.n_head; h0 += 8) {
            const int chunk = std::min(8, g.n_head - h0);
            const float* src =
                static_cast<const float*>(qNormedP) +
                (static_cast<std::size_t>(t) * g.n_head + static_cast<std::size_t>(h0)) * g.head_dim;
            float* dst = &qRope[(static_cast<std::size_t>(t) * g.n_head +
                                 static_cast<std::size_t>(h0)) *
                                g.head_dim];
            st = doRope(src, static_cast<std::uint32_t>(chunk),
                        static_cast<std::uint32_t>(g.head_dim), pos_start + t, dst);
            if (!st.ok()) return finishFail(st);
        }
    }
    RT_PROFILE_SCOPE("attn.rope.k");
    for (std::uint32_t t = 0; t < tokens; ++t) {
        st = doRope(static_cast<const float*>(kNormedP) + static_cast<std::size_t>(t) * k_rows,
                    static_cast<std::uint32_t>(g.n_kv_head),
                    static_cast<std::uint32_t>(g.head_dim), pos_start + t,
                    &kRope[static_cast<std::size_t>(t) * k_rows]);
        if (!st.ok()) return finishFail(st);
    }
    RT_PROFILE_SCOPE("attn.rope.idxq");
    for (std::uint32_t t = 0; t < tokens; ++t) {
        st = doRope(static_cast<const float*>(idxQNormedP) + static_cast<std::size_t>(t) * idx_q_rows,
                    static_cast<std::uint32_t>(g.idx_h), static_cast<std::uint32_t>(g.idx_dim),
                    pos_start + t, &idxQRope[static_cast<std::size_t>(t) * idx_q_rows]);
        if (!st.ok()) return finishFail(st);
    }
    }

    // 3) indexer raw k 写入 cache（行 = token 位置；CPU 直写 Shared 存储）
    //    J01 paged：按页写入（页内行 = pos % page_tokens；缺页惰性分配、共享页 COW）。
    {
        RT_PROFILE_SCOPE("attn.cache_write_cpu");
        if (session.paged) {
            const std::uint32_t P = session.page_tokens;
            std::uint32_t lastPage = 0xFFFFFFFFu;
            for (std::uint32_t t = 0; t < tokens; ++t) {
                const std::uint32_t pos = pos_start + t;
                const std::uint32_t pidx = pos / P;
                const std::uint32_t row = pos % P;
                if (pidx != lastPage) {
                    st = writablePage(pool, session.idx_pages[li][pidx], session.idx_page_bytes,
                                      task);
                    if (!st.ok()) return finishFail(st);
                    lastPage = pidx;
                }
                std::memcpy(static_cast<float*>(session.idx_pages[li][pidx]->cpu) +
                                static_cast<std::size_t>(row) * g.idx_dim,
                            static_cast<const float*>(idxkP) + static_cast<std::size_t>(t) * g.idx_dim,
                            static_cast<std::size_t>(g.idx_dim) * sizeof(float));
            }
        } else {
            for (std::uint32_t t = 0; t < tokens; ++t) {
                float* dstRow = static_cast<float*>(session.indexer_cache_cpu[li]) +
                                static_cast<std::size_t>(pos_start + t) * g.idx_dim;
                std::memcpy(dstRow,
                            static_cast<const float*>(idxkP) + static_cast<std::size_t>(t) * g.idx_dim,
                            static_cast<std::size_t>(g.idx_dim) * sizeof(float));
                // K03 IDX_F16：indexer raw k 按 f16 存储语义舍入（写入即舍入；池化内核读到的
                // 即 float(half(x))，与 f16 存储逐位等价）。
                if (idxF16) k03::round_f16_inplace(dstRow, static_cast<std::size_t>(g.idx_dim));
            }
        }
    }

    // 4) 逐 token QSA + 稀疏注意力 + gate
    const int ratio = (il < static_cast<int>(g.compress_ratios.size()))
                          ? g.compress_ratios[static_cast<std::size_t>(il)]
                          : 0;
    if (ratio <= 0) {
        return finishFail(invalidArg("compress_ratios", "ATTN 层 compress_ratio 非法", task));
    }
    rt::BufferId qTok = 0, kTok = 0, vTok = 0, idxQTok = 0;
    void *qTokP = nullptr, *kTokP = nullptr, *vTokP = nullptr, *idxQTokP = nullptr;
    st = sc.alloc(floatsBytes(hd_tot), "attn.q_tok", task, &qTok, &qTokP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(k_rows), "attn.k_tok", task, &kTok, &kTokP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(v_rows), "attn.v_tok", task, &vTok, &vTokP);
    if (!st.ok()) return finishFail(st);
    st = sc.alloc(floatsBytes(idx_q_rows), "attn.idxq_tok", task, &idxQTok, &idxQTokP);
    if (!st.ok()) return finishFail(st);
    rt::BufferId pooledBuf = 0, pooledNormBuf = 0, pooledRopeBuf = 0, scoreBuf = 0;
    void *pooledNormP = nullptr, *scoreP = nullptr;
    std::vector<float> gatedHost(static_cast<std::size_t>(tokens * hd_tot));
    rt::BufferId pagedState = 0;
    if (session.paged) {
        st = sc.alloc(floatsBytes(3ull * static_cast<std::uint64_t>(g.n_head) *
                                      static_cast<std::uint64_t>(g.head_dim)),
                      "attn.paged_state", task, &pagedState, nullptr);
        if (!st.ok()) return finishFail(st);
    }

    {
    RT_PROFILE_SCOPE("attn.qsa_loop");
    for (std::uint32_t t = 0; t < tokens; ++t) {
        const std::uint32_t pos = pos_start + t;
        const std::uint32_t n_kv = pos + 1;
        {
            RT_PROFILE_SCOPE("attn.qsa.pack_cpu");
            copyToBuf(qTokP, &qRope[static_cast<std::size_t>(t) * hd_tot], hd_tot * sizeof(float));
            copyToBuf(kTokP, &kRope[static_cast<std::size_t>(t) * k_rows], k_rows * sizeof(float));
            copyToBuf(vTokP,
                      static_cast<const float*>(vrawP) + static_cast<std::size_t>(t) * v_rows,
                      v_rows * sizeof(float));
            copyToBuf(idxQTokP, &idxQRope[static_cast<std::size_t>(t) * idx_q_rows],
                      idx_q_rows * sizeof(float));
        }

        const std::uint32_t n_blocks = n_kv / static_cast<std::uint32_t>(ratio);
        std::vector<float> blockScores(n_blocks, 0.0f);
        // 延迟批次（仅超内存路径 allowed）：pool → pooled_norm → pooled_rope → score
        // 是同一批内按序执行的 GPU 链（H03 RopeCache 或非 h05Batch 的 CPU doRope 读
        // pooledNormP，需在 pooled_rope 之前先 commit）；CPU 读 score 之前 commit。
        if (n_blocks > 0) {
            const bool pooledRopeCache =
                h03_enabled(H03Switch::RopeCache) && li < session.h03_pooled_rope.size() &&
                session.h03_pooled_rope[li] != 0;
            // 作用域只覆盖本块的 GPU 链（pool→norm→[rope]→score），块外（qsa_sparse_attn
            // 等）必须保持同步；score 之后 CPU 读结果前 commit。
            rt::deferred::BatchScope qsaBatch(cache, queues, pool, task);
            {
                RT_PROFILE_SCOPE("attn.qsa.pool");
                st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(n_blocks) * g.idx_dim),
                              "attn.qsa_pooled", task, &pooledBuf, nullptr);
                if (!st.ok()) return finishFail(st);
                if (session.paged) {
                    // J01：页化 indexer cache 逐页池化（页大小与 ratio 对齐：每页整块数 = P/ratio）。
                    const std::uint32_t P = session.page_tokens;
                    if ((P % static_cast<std::uint32_t>(ratio)) != 0u) {
                        return finishFail(invalidArg("page_tokens", "页大小与 QSA ratio 不对齐", task));
                    }
                    const std::uint32_t blocksPerPage = P / static_cast<std::uint32_t>(ratio);
                    const std::uint32_t pagesNeeded =
                        (n_blocks + blocksPerPage - 1) / blocksPerPage;
                    for (std::uint32_t pg = 0; pg < pagesNeeded; ++pg) {
                        const Qwen4expPagePtr& page = session.idx_pages[li][pg];
                        if (!page) return finishFail(invalidArg("idx_pages", "indexer 页缺失", task));
                        const std::uint32_t rows =
                            std::min(P, n_kv - pg * P);
                        const std::uint32_t blocksHere = rows / static_cast<std::uint32_t>(ratio);
                        if (blocksHere == 0) continue;
                        const rt::Status rs = rt::qsa_pool_paged(
                            cache, queues, page->id, pooledBuf,
                            static_cast<std::uint32_t>(g.idx_dim),
                            static_cast<std::uint32_t>(ratio), blocksHere, pg * blocksPerPage, task);
                        if (rs.code != rt::Status::Code::Ok) {
                            return finishFail(runtimeError(rs, "attn.qsa.pool_paged", task));
                        }
                    }
                } else {
                    QsaStatus qs = engine::qsa_pool(cache, queues, session.indexer_cache[li], pooledBuf,
                                            static_cast<std::uint32_t>(g.idx_dim), n_kv,
                                            static_cast<std::uint32_t>(ratio), task);
                    if (!qs.ok()) return finishFail(fromQsa(qs, task));
                }
            }
            {
                RT_PROFILE_SCOPE("attn.qsa.pooled_norm");
                st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(n_blocks) * g.idx_dim),
                              "attn.qsa_pooled_norm", task, &pooledNormBuf, &pooledNormP);
                if (!st.ok()) return finishFail(st);
                st = rms(pooledBuf, pooledNormBuf, lw.indexer_k_norm,
                         static_cast<std::uint32_t>(g.idx_dim), n_blocks, "attn.indexer_k_norm");
                if (!st.ok()) return finishFail(st);
            }
            if (!h05Batch || pooledRopeCache) {
                const rt::Status bs = qsaBatch.commit();
                if (bs.code != rt::Status::Code::Ok) {
                    return finishFail(runtimeError(bs, "attn.qsa.batch", task));
                }
            }
            {
                RT_PROFILE_SCOPE("attn.qsa.pooled_rope");
                // pooled k 的 IMROPE：位置 = 块起始位置 block*ratio（四轴同值）
                // H03 ④（QWEN4EXP_H03_FUSE_ROPE_CACHE）：已完成块 b 的 pooled rope 只取决于
                // 该块的 indexer key（不随位置增长变化），按块缓存进 session；每步只算
                // [cached_blocks, n_blocks) 的新块，score 直接读缓存缓冲。
                // I-fix（nextn × rope cache SIGSEGV 根因）：I04 的 run_nextn 用合成 view
                // 会话（n_layer=1，只填 kv/indexer 槽）复用本函数，h03_pooled_rope* 为空
                // 向量；越界索引 [0] 会解引用空 data 指针。这里按 size 守卫：合成会话
                // 没有 rope cache 缓冲 → 不走缓存路径（与「未分配 = 关」同义）。
                const bool useCache = pooledRopeCache;
                if (useCache) {
                    if (n_blocks > session.h03_pooled_rope_cap[li]) {
                        return finishFail(invalidArg("h03_pooled_rope", "n_blocks 超过缓存的块数上限", task));
                    }
                    std::uint32_t cached = session.h03_pooled_rope_blocks[li];
                    if (cached > n_blocks) cached = 0;  // 防御：位置回退时重置（正常由 clear/回滚清）
                    float* cacheBase = static_cast<float*>(session.h03_pooled_rope_cpu[li]);
                    std::vector<float> row(static_cast<std::size_t>(g.idx_dim));
                    for (std::uint32_t b = cached; b < n_blocks; ++b) {
                        st = doRope(static_cast<const float*>(pooledNormP) +
                                        static_cast<std::size_t>(b) * g.idx_dim,
                                    1, static_cast<std::uint32_t>(g.idx_dim),
                                    b * static_cast<std::uint32_t>(ratio), row.data());
                        if (!st.ok()) return finishFail(st);
                        std::memcpy(cacheBase + static_cast<std::size_t>(b) * g.idx_dim,
                                    row.data(),
                                    static_cast<std::size_t>(g.idx_dim) * sizeof(float));
                    }
                    session.h03_pooled_rope_blocks[li] = n_blocks;
                    pooledRopeBuf = session.h03_pooled_rope[li];
                } else if (h05Batch) {
                    // H05 submit：多块 pooled rope 一次 dispatch（n_rows = n_blocks，
                    // 每块 1 个头、位置 b·ratio；输出缓冲直接给 score 用，不落 CPU）。
                    // 与 H03 ④ 位置缓存互斥：两者同开时缓存路径优先（不走本支）。
                    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(n_blocks) * g.idx_dim),
                                  "attn.qsa_pooled_rope", task, &pooledRopeBuf, nullptr);
                    if (!st.ok()) return finishFail(st);
                    st = ropeBatch(pooledNormBuf, pooledRopeBuf, 1,
                                   static_cast<std::uint32_t>(g.idx_dim), n_blocks, 0,
                                   static_cast<std::uint32_t>(ratio));
                    if (!st.ok()) return finishFail(st);
                } else {
                    std::vector<float> pooledRope(static_cast<std::size_t>(n_blocks) * g.idx_dim);
                    for (std::uint32_t b = 0; b < n_blocks; ++b) {
                        st = doRope(static_cast<const float*>(pooledNormP) +
                                        static_cast<std::size_t>(b) * g.idx_dim,
                                    1, static_cast<std::uint32_t>(g.idx_dim),
                                    b * static_cast<std::uint32_t>(ratio),
                                    &pooledRope[static_cast<std::size_t>(b) * g.idx_dim]);
                        if (!st.ok()) return finishFail(st);
                    }
                    void* pooledRopeUp = nullptr;
                    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(n_blocks) * g.idx_dim),
                                  "attn.qsa_pooled_rope", task, &pooledRopeBuf, &pooledRopeUp);
                    if (!st.ok()) return finishFail(st);
                    copyToBuf(pooledRopeUp, pooledRope.data(), pooledRope.size() * sizeof(float));
                }
            }
            {
                RT_PROFILE_SCOPE("attn.qsa.score");
                st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(n_blocks)), "attn.qsa_score",
                              task, &scoreBuf, &scoreP);
                if (!st.ok()) return finishFail(st);
                QsaStatus qs = engine::qsa_score(cache, queues, idxQTok, pooledRopeBuf, scoreBuf,
                                                 1, static_cast<std::uint32_t>(g.idx_h),
                                                 static_cast<std::uint32_t>(g.idx_dim), n_blocks,
                                                 task);
                if (!qs.ok()) return finishFail(fromQsa(qs, task));
                {
                    const rt::Status bs = qsaBatch.commit();
                    if (bs.code != rt::Status::Code::Ok) {
                        return finishFail(runtimeError(bs, "attn.qsa.batch", task));
                    }
                }
                std::memcpy(blockScores.data(), scoreP,
                            static_cast<std::size_t>(n_blocks) * sizeof(float));
            }
        }
        // 选择：展开（未满尾块 +1e9 恒可见）→ top_k（width = min(n_kv, top_k+ratio-1)）
        std::vector<std::uint32_t> selected;
        rt::BufferId topkBuf = 0;
        void* topkP = nullptr;
        {
            RT_PROFILE_SCOPE("attn.qsa.select_cpu");
            float dummyScore = 0.0f;
            const float* blockPtr = n_blocks > 0 ? blockScores.data() : &dummyScore;
            QsaStatus qs = qsa_select(blockPtr, n_blocks, n_kv, selected,
                                      static_cast<std::uint32_t>(g.idx_topk),
                                      static_cast<std::uint32_t>(ratio), kQsaTailBias, task);
            if (!qs.ok()) return finishFail(fromQsa(qs, task));
            const std::uint32_t topWidth = static_cast<std::uint32_t>(selected.size());
            st = sc.alloc(floatsBytes(topWidth), "attn.topk", task, &topkBuf, &topkP);
            if (!st.ok()) return finishFail(st);
            std::memcpy(topkP, selected.data(),
                        static_cast<std::size_t>(topWidth) * sizeof(std::uint32_t));
        }
        const std::uint32_t topWidth = static_cast<std::uint32_t>(selected.size());

        rt::BufferId attnOut = 0;
        void* attnOutP = nullptr;
        {
            RT_PROFILE_SCOPE("attn.qsa.attn");
            st = sc.alloc(floatsBytes(hd_tot), "attn.out", task, &attnOut, &attnOutP);
            if (!st.ok()) return finishFail(st);
            // 选中集合顺序 = qsa_top_k 输出顺序，不重排不去重；kq_scale 恒 1/16。
            if (session.paged) {
                // J01：页化稀疏注意力。写当前 token 的 k/v 行到所在页，再按 top_k
                // 原始顺序、把「连续落在同一页」的项切成若干段逐段累加（段间状态在
                // pagedState；首段走 prefill_paged 写 k/v，后续段走 decode_paged）。
                const std::uint32_t P = session.page_tokens;
                const std::uint32_t kvPageIdx = pos / P;
                st = writablePage(pool, session.kv_pages[li][kvPageIdx], session.kv_page_bytes,
                                  task);
                if (!st.ok()) return finishFail(st);
                // 先把当前 token 的 k/v 写入所在页（页内行 pos % P；跨距 P）。
                rt::Status wrs = rt::attention_qsa_kv_write_paged(
                    cache, queues, kTok, vTok, session.kv_pages[li][kvPageIdx]->id,
                    static_cast<std::uint32_t>(g.n_kv_head),
                    static_cast<std::uint32_t>(g.head_dim), P, pos % P, task);
                if (wrs.code != rt::Status::Code::Ok) {
                    return finishFail(runtimeError(wrs, "attn.qsa.kv_write_paged", task));
                }
                // 再按 top_k 原始顺序、把连续落在同一页的项切成段逐段累加（首段
                // First、末段 Last；段间状态在 pagedState）。
                std::uint32_t i = 0;
                while (i < topWidth) {
                    const std::uint32_t pgIdx = selected[i] / P;
                    std::uint32_t j = i + 1;
                    while (j < topWidth && (selected[j] / P) == pgIdx) ++j;
                    const Qwen4expPagePtr& page = session.kv_pages[li][pgIdx];
                    if (!page) return finishFail(invalidArg("kv_pages", "KV 页缺失", task));
                    std::uint32_t flags = 0;
                    if (i == 0) flags |= rt::kAttentionQsaPagedFirst;
                    if (j == topWidth) flags |= rt::kAttentionQsaPagedLast;
                    const rt::Status rs = rt::attention_qsa_decode_paged(
                        cache, queues, qTok, page->id, topkBuf, attnOut, pagedState,
                        static_cast<std::uint32_t>(g.n_head),
                        static_cast<std::uint32_t>(g.n_kv_head),
                        static_cast<std::uint32_t>(g.head_dim), P, pgIdx * P, pos, i, j - i,
                        topWidth, flags, kQsaAttnScale, task);
                    if (rs.code != rt::Status::Code::Ok) {
                        return finishFail(runtimeError(rs, "attn.qsa.attn_paged", task));
                    }
                    i = j;
                }
            } else {
                QsaStatus qs = qsa_sparse_attn(cache, queues, qTok, kTok, vTok, session.kv_state[li],
                                               topkBuf, attnOut, static_cast<std::uint32_t>(g.n_head),
                                               static_cast<std::uint32_t>(g.n_kv_head),
                                               static_cast<std::uint32_t>(g.head_dim),
                                               session.max_ctx, pos, 1, topWidth, kQsaAttnScale, task);
                if (!qs.ok()) return finishFail(fromQsa(qs, task));
            }
        }

        {
            RT_PROFILE_SCOPE("attn.qsa.gate_scale_cpu");
            const float* ao = static_cast<const float*>(attnOutP);
            const float* gt = gateHost.data() + static_cast<std::size_t>(t) * hd_tot;
            float* dst = gatedHost.data() + static_cast<std::size_t>(t) * hd_tot;
            for (std::uint64_t i = 0; i < hd_tot; ++i) {
                const float g = gt[i];
                const float sig = 1.0f / (1.0f + std::exp(-g));
                dst[i] = ao[i] * sig;
            }
        }
    }
    }

    // K03 KV_F16：本批写入的 KV 行 [pos_start, pos_start+tokens) 按 f16 存储语义舍入。
    // 后续 append 读 KV 时看到 float(half(x))；批内当前 token 读输入 f32 k/v（现内核数据流）。
    if (kvF16) {
        if (session.paged || session.kv_state_cpu[li] == nullptr) {
            return finishFail(invalidArg("QWEN4EXP_K03_KV_F16",
                                         "KV 无 CPU 视图（非分页会话才支持）", task));
        }
        float* kv = static_cast<float*>(session.kv_state_cpu[li]);
        const std::size_t hd = static_cast<std::size_t>(g.head_dim);
        const std::size_t ctx = static_cast<std::size_t>(session.max_ctx);
        const std::size_t kvh = static_cast<std::size_t>(g.n_kv_head);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            const std::size_t pos = static_cast<std::size_t>(pos_start + t);
            for (std::size_t kind = 0; kind < 2; ++kind) {
                for (std::size_t h = 0; h < kvh; ++h) {
                    k03::round_f16_inplace(
                        kv + ((kind * kvh + h) * ctx + pos) * hd, hd);
                }
            }
        }
    }

    // 5) attn_output 投影 → block_out [T, n_embd]
    rt::BufferId attnGated = 0;
    void* attnGatedP = nullptr;
    {
        RT_PROFILE_SCOPE("attn.out_gated_cpu");
        st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * hd_tot), "attn.gated", task,
                      &attnGated, &attnGatedP);
        if (!st.ok()) return finishFail(st);
        copyToBuf(attnGatedP, gatedHost.data(), gatedHost.size() * sizeof(float));
    }
    Qwen4expStatus wo;
    {
        RT_PROFILE_SCOPE("attn.out_proj");
        wo = gemm_apply(lw.attn_output_dtype, cache, queues, lw.attn_output, attnGated, block_out,
                        static_cast<std::uint32_t>(hd_tot),
                        static_cast<std::uint32_t>(g.n_embd), tokens, task);
    }
    if (!wo.ok()) return finishFail(fromHc(wo, task));
    return okStatus(task);
}

HybridStatus runFfnBlock(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                         const Geom& g, const Qwen4expLayerWeights& lw, rt::BufferId cur,
                         rt::BufferId ffn_out, std::uint32_t tokens, Scratch& sc,
                         std::string_view task, const Qwen4expWeights& weights,
                         const Qwen4expSession& session, int layer) {
    (void)sc;
    MoeRouteResult route;
    MoeStatus ms;
    {
        RT_PROFILE_SCOPE("moe.route");
        ms = moe_route(cache, queues, pool, cur, lw.ffn_gate_inp,
                       static_cast<std::uint32_t>(g.n_embd), tokens, route,
                       static_cast<std::uint32_t>(g.n_expert),
                       static_cast<std::uint32_t>(g.n_used), task);
    }
    if (!ms.ok()) return fromMoe(ms, task);
    {
        RT_PROFILE_SCOPE("moe.experts");
        // 批4 路径选择（off 逐位不变）：overmem 关 → 原整张量 moe_experts；overmem 开 →
        // 显式 QWEN4EXP_VD01_SYNCREAD=1 或槽位不可用（池空/段几何不全/填充未落地）→
        // VD01 同步按需读真执行（无槽位、无缓存；槽位/预取不可用时的回退终点）；
        // 否则槽位分派（批3 + 批4 驱逐/重读）。
        const bool overmemOn = weights.overmem_storage != nullptr;
        const bool poolReady = !session.slot_pools.empty() && layer >= 0 &&
                               layer < static_cast<int>(session.slot_pools.size()) &&
                               session.slot_pools[static_cast<std::size_t>(layer)] != nullptr;
        // 三护栏（批3）：池空 / 段几何不全 / 填充未落地 → 不走槽位；overmem 开时由
        // 同步按需读接住（回退终点），off 时回落原整张量路径（逐位不变）。
        bool slotGeomComplete = false;
        if (poolReady && !weights.slot_segments.empty()) {
            const int slotsPerLayer =
                session.slot_pools[static_cast<std::size_t>(layer)]->slotsPerLayer();
            const int need = slotsPerLayer > 0 ? slotsPerLayer * 3 : 0;
            std::vector<std::uint8_t> seen(static_cast<std::size_t>(need), 0);
            for (const auto& s : weights.slot_segments) {
                if (s.layer != layer || s.slot_index < 0 || s.slot_index >= slotsPerLayer ||
                    s.segment < 0 || s.segment > 2 || s.buffer_id == 0) {
                    continue;
                }
                seen[static_cast<std::size_t>(s.slot_index) * 3u +
                     static_cast<std::size_t>(s.segment)] = 1;
            }
            slotGeomComplete = need > 0;
            for (std::uint8_t v : seen) {
                if (v == 0) {
                    slotGeomComplete = false;
                    break;
                }
            }
        }
        const bool slotAvailable = poolReady && slotGeomComplete &&
                                   lw.ffn_gate_exps == 0 && lw.ffn_up_exps == 0 &&
                                   lw.ffn_down_exps == 0;
        const bool storageReady =
            overmemOn && layer >= 0 &&
            weights.overmem_storage->hasLayerGeom(layer);
        const engine::OverMemExpertPath expertPath = engine::selectOverMemExpertPath(
            overmemOn, rt::vd01SyncReadEnabled(), slotAvailable, storageReady);
        MoeExpertPathStats pathStats;
        MoeExpertPathStats* pathStatsPtr = rt::qprof::enabled() ? &pathStats : nullptr;
        if (rt::qprof::enabled() && overmemOn &&
            expertPath != engine::OverMemExpertPath::SlotDispatch) {
            const char* reason = "other";
            if (rt::vd01SyncReadEnabled()) reason = "sync_env";
            else if (!poolReady) reason = "no_slot_pool";
            else if (!slotAvailable) reason = "slot_geom_incomplete";
            else if (!storageReady) reason = "storage_not_ready";
            rt::qprof::noteFallback(layer, "moe_path", reason);
        }
        if (expertPath == engine::OverMemExpertPath::SyncRead) {
            ms = engine::moe_experts_sync_read_dispatch(
                cache, queues, pool, layer, *weights.overmem_storage, cur,
                lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                route.expert_ids.data(), route.weights.data(), ffn_out,
                static_cast<std::uint32_t>(g.n_embd), static_cast<std::uint32_t>(g.n_ff), tokens,
                static_cast<std::uint32_t>(g.n_expert), static_cast<std::uint32_t>(g.n_used),
                task, pathStatsPtr);
        } else if (expertPath == engine::OverMemExpertPath::SlotDispatch) {
            // 批4：槽位段缓冲按 slot_index 索引（内容随 assign/驱逐复用变化）；未命中由
            // slot_dispatch 从 weights.overmem_storage 重读并校验，唯一专家 > 槽数时分波。
            engine::MoeExpertSlotGeom geom;
            const int slotsPerLayer =
                session.slot_pools[static_cast<std::size_t>(layer)]->slotsPerLayer();
            geom.slot_gate_bufs.assign(static_cast<std::size_t>(slotsPerLayer), 0);
            geom.slot_up_bufs.assign(static_cast<std::size_t>(slotsPerLayer), 0);
            geom.slot_down_bufs.assign(static_cast<std::size_t>(slotsPerLayer), 0);
            for (const auto& s : weights.slot_segments) {
                if (s.layer != layer) continue;
                const std::size_t idx = static_cast<std::size_t>(s.slot_index);
                if (idx >= geom.slot_gate_bufs.size()) continue;
                switch (s.segment) {
                    case 0: geom.slot_gate_bufs[idx] = s.buffer_id; break;
                    case 1: geom.slot_up_bufs[idx] = s.buffer_id; break;
                    case 2: geom.slot_down_bufs[idx] = s.buffer_id; break;
                    default: break;
                }
            }
            ms = engine::moe_experts_slot_dispatch(
                cache, queues, pool, layer,
                *session.slot_pools[static_cast<std::size_t>(layer)], geom, cur,
                lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                route.expert_ids.data(), route.weights.data(), ffn_out,
                static_cast<std::uint32_t>(g.n_embd), static_cast<std::uint32_t>(g.n_ff), tokens,
                static_cast<std::uint32_t>(g.n_expert), static_cast<std::uint32_t>(g.n_used),
                task, weights.overmem_storage.get(), pathStatsPtr);
        } else {
            ms = moe_experts(cache, queues, pool, cur, lw.ffn_gate_exps, lw.ffn_up_exps,
                             lw.ffn_down_exps, lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp,
                             lw.ffn_up_shexp, lw.ffn_down_shexp, route.expert_ids.data(),
                             route.weights.data(), ffn_out, static_cast<std::uint32_t>(g.n_embd),
                             static_cast<std::uint32_t>(g.n_ff), tokens,
                             static_cast<std::uint32_t>(g.n_expert),
                             static_cast<std::uint32_t>(g.n_used), task);
        }
        if (rt::qprof::enabled() &&
            expertPath == engine::OverMemExpertPath::FullMemory) {
            rt::qprof::LayerNote ln;
            ln.layer = layer;
            ln.path = expertPath == engine::OverMemExpertPath::SyncRead
                          ? "SyncRead"
                          : (expertPath == engine::OverMemExpertPath::SlotDispatch ? "SlotDispatch"
                                                                                  : "FullMemory");
            ln.tokens = tokens;
            ln.routed = static_cast<std::uint64_t>(tokens) * g.n_used;
            ln.distinct = pathStats.unique_experts;
            ln.hits = pathStats.content_hits;
            ln.misses = pathStats.content_misses;
            ln.evictions = pathStats.evictions;
            ln.reads = pathStats.reads;
            ln.retries = pathStats.retries;
            ln.read_bytes = pathStats.read_bytes;
            ln.waves = pathStats.waves;
            if (poolReady) {
                const rt::VESlotPool& sp = *session.slot_pools[static_cast<std::size_t>(layer)];
                ln.slot_n = static_cast<std::uint64_t>(sp.slotsPerLayer());
                const rt::VEBufferStats ps = sp.stats();
                ln.slot_live = ps.liveCount;
                ln.slot_inflight = ps.inFlightCount;
                ln.slot_pins = ps.pinsTotal;
                if (ps.liveCount > 0 && ps.liveBytes > 0) {
                    const std::uint64_t perSlot = ps.liveBytes / ps.liveCount;
                    ln.slot_peak = perSlot > 0 ? ps.peakBytes / perSlot : 0;
                }
            }
            ln.wave_c = pathStats.wave_capacity;
            ln.prefetch_active = pathStats.prefetch_active;
            ln.prefetch_double = pathStats.prefetch_double_buffer;
            ln.prefetch_submitted = pathStats.prefetch_submitted;
            ln.prefetch_settled = pathStats.prefetch_settled;
            ln.prefetch_fallback_sync = pathStats.prefetch_fallback_sync;
            ln.prefetch_queue_full = pathStats.prefetch_queue_full;
            ln.prefetch_enq_timeouts = pathStats.prefetch_enqueue_timeouts;
            ln.prefetch_cancelled = pathStats.prefetch_cancelled;
            ln.prefetch_late_writes = pathStats.prefetch_late_writes;
            ln.prefetch_reclaimed = pathStats.prefetch_reclaimed;
            ln.prefetch_isolated = pathStats.prefetch_isolated;
            ln.fallback_reason = pathStats.fallback_reason.c_str();
            rt::qprof::noteLayer(ln);
        }
    }
    if (!ms.ok()) return fromMoe(ms, task);
    return okStatus(task);
}

}  // namespace

// ---------------------------------------------------------------------------
// 逐层 / 逐栈 / 输出头
// ---------------------------------------------------------------------------

// H03 ②（FUSE_RESNORM）内部入口：
//   prenormAttnXn — 非 0 时 attn 侧 hc_mix 跳过 rmsnorm，直接用这块已算好的 xn
//                   （[T, hc_dim]，由上一层 ffn 侧 hc_combine_norm 写出）；
//   outNextXn / nextAttnNorm — 非 0 时 ffn 侧 combine 用 hc_combine_norm 合并
//                   「下一层 attn 侧 rmsnorm」（gamma = nextAttnNorm），xn 写到 outNextXn。
// ---------------------------------------------------------------------------
// I07 截断式接受：PLE 层状态更新段（PLE 哈希查表 + ple_inject），显式给定 ping-pong
// 方向（histIn/histOut），输出写 out（[tokens, hc_dim]，调用方分配）。不改 cur 指针。
// runPleBlock（runLayerImpl 的 PLE 段）与 replayPleState（截断重放）共用同一份代码。
// ---------------------------------------------------------------------------
static HybridStatus pleStateUpdate(rt::PipelineCache& cache, rt::QueueSet& queues,
                                   rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const Qwen4expWeights& weights, Qwen4expSession& session,
                                   int il, rt::BufferId hcIn, const std::int32_t* token_ids,
                                   std::uint32_t tokens, std::uint32_t pos_start,
                                   rt::BufferId histIn, rt::BufferId histOut, rt::BufferId out,
                                   std::string_view task) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    const Qwen4expLayerWeights& lw = weights.layers[static_cast<std::size_t>(il)];
    if (token_ids == nullptr) {
        return invalidArg("token_ids", "PLE 层需要 token_ids", task);
    }
    if (g.ple_heads <= 0 || g.ple_head_dim <= 0 || g.ple_dim <= 0) {
        return invalidArg("ple", "PLE 几何非法", task);
    }
    if (g.ple_kernel <= 1 || g.ple_ngram <= 0) {
        return invalidArg("ple_conv", "PLE 卷积几何非法", task);
    }
    PleHashConfig cfg;
    cfg.layer_multipliers.assign(hp.ple_layer_multipliers.begin(),
                                 hp.ple_layer_multipliers.end());
    cfg.head_vocab_sizes.assign(hp.ple_head_vocab_sizes.begin(), hp.ple_head_vocab_sizes.end());
    cfg.head_offsets.assign(hp.ple_head_offsets.begin(), hp.ple_head_offsets.end());
    cfg.n_gram = static_cast<std::uint32_t>(g.ple_ngram);
    cfg.heads_per_ngram = static_cast<std::uint32_t>(g.ple_heads_per_ngram);
    if (static_cast<int>(cfg.layer_multipliers.size()) < g.ple_ngram ||
        static_cast<int>(cfg.head_vocab_sizes.size()) != g.ple_heads ||
        static_cast<int>(cfg.head_offsets.size()) != g.ple_heads) {
        return invalidArg("ple_hash_config", "PLE 哈希配置与几何不符", task);
    }
    Scratch sc(pool);
    rt::BufferId pleEmbBuf = 0;
    void* pleEmbP = nullptr;
    {
        RT_PROFILE_SCOPE("layer.ple_lookup_cpu");
        std::vector<float> pleEmbHost(static_cast<std::size_t>(tokens) * g.ple_dim);
        auto tokenAt = [&](std::uint32_t pos) -> std::int32_t {
            if (pos < pos_start) return session.tokens_seen[pos];
            return token_ids[pos - pos_start];
        };
        std::vector<std::int64_t> ctx(static_cast<std::size_t>(g.ple_ngram));
        std::vector<std::int64_t> rows(static_cast<std::size_t>(g.ple_heads));
        std::vector<std::int64_t> prev;
        for (std::uint32_t t = 0; t < tokens; ++t) {
            const std::uint32_t pos = pos_start + t;
            const std::uint32_t n_prev_max = static_cast<std::uint32_t>(g.ple_ngram - 1);
            prev.clear();
            for (std::uint32_t k = 1; k <= n_prev_max && k <= pos; ++k) {
                prev.push_back(tokenAt(pos - k));  // nearest-first
            }
            Qwen4expStatus qs = ple_context(token_ids[t], prev.empty() ? nullptr : prev.data(),
                                            prev.size(), static_cast<std::uint32_t>(g.ple_ngram),
                                            g.ple_eos, ctx.data(), task);
            if (!qs.ok()) return fromHc(qs, task);
            qs = ple_hash_rows(ctx.data(), cfg, rows.data(), task);
            if (!qs.ok()) return fromHc(qs, task);
            qs = ple_check_rows(rows.data(), rows.size(), hp.ple_rows, task);
            if (!qs.ok()) return fromHc(qs, task);
            for (int h = 0; h < g.ple_heads; ++h) {
                const std::uint64_t row = static_cast<std::uint64_t>(rows[static_cast<std::size_t>(h)]);
                const std::uint8_t* bytes =
                    weights.ple_table.at(row * weights.ple_table_row_bytes,
                                         weights.ple_table_row_bytes);
                if (bytes == nullptr) {
                    return invalidArg("ple_table", "PLE 表取行越界（row=" + std::to_string(row) + "）",
                                      task);
                }
                float* dst = &pleEmbHost[(static_cast<std::size_t>(t) * g.ple_heads + h) *
                                         g.ple_head_dim];
                if (weights.ple_table_dtype == WeightDtype::IQ4_NL) {
                    decode_iq4_nl_row(bytes, static_cast<std::uint32_t>(g.ple_head_dim), dst);
                } else {
                    std::memcpy(dst, bytes,
                                static_cast<std::size_t>(g.ple_head_dim) * sizeof(float));
                }
            }
        }
        HybridStatus st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.ple_dim),
                                   "ple.emb", task, &pleEmbBuf, &pleEmbP);
        if (!st.ok()) return st;
        copyToBuf(pleEmbP, pleEmbHost.data(), pleEmbHost.size() * sizeof(float));
    }
    const std::uint32_t histLen = static_cast<std::uint32_t>((g.ple_kernel - 1) * g.ple_ngram);
    PleInjectParams pp;
    pp.n_embd = static_cast<std::uint32_t>(g.n_embd);
    pp.hc = static_cast<std::uint32_t>(g.hc);
    pp.ple_dim = static_cast<std::uint32_t>(g.ple_dim);
    pp.kernel_size = static_cast<std::uint32_t>(g.ple_kernel);
    pp.dilation = static_cast<std::uint32_t>(g.ple_ngram);
    pp.tokens = tokens;
    pp.hist_len = histLen;
    pp.eps = static_cast<float>(g.eps);
    PleInjectWeights pw;
    pw.key = lw.ple_key;
    pw.value = lw.ple_value;
    pw.norm_key = lw.ple_norm_key;
    pw.norm_query = lw.ple_norm_query;
    pw.norm_conv = lw.ple_norm_conv;
    pw.conv1d = lw.ple_conv1d;
    pw.key_dtype = lw.ple_key_dtype;
    pw.value_dtype = lw.ple_value_dtype;
    pw.conv_bf16 = lw.ple_conv_bf16;
    Qwen4expStatus ps;
    {
        RT_PROFILE_SCOPE("layer.ple_inject");
        ps = ple_inject(cache, queues, pool, pp, pw, hcIn, pleEmbBuf, histIn, histOut, out,
                        nullptr, task);
    }
    if (!ps.ok()) {
        sc.finishError(statusInFlight(fromHc(ps, task)));
        return fromHc(ps, task);
    }
    return okStatus(task);
}

// PLE 层（runLayerImpl 的 PLE 段）：按当前 cur 选 histIn/histOut → pleStateUpdate → 翻转 cur。
static HybridStatus runPleBlock(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, Qwen4expSession& session, int il,
                                rt::BufferId hcIn, const std::int32_t* token_ids,
                                std::uint32_t tokens, std::uint32_t pos_start, rt::BufferId out,
                                std::string_view task) {
    const std::size_t li = static_cast<std::size_t>(il);
    const bool cur = session.ple_hist_cur[li] != 0;
    const rt::BufferId histIn = cur ? session.ple_hist_b[li] : session.ple_hist_a[li];
    const rt::BufferId histOut = cur ? session.ple_hist_a[li] : session.ple_hist_b[li];
    const HybridStatus st = pleStateUpdate(cache, queues, pool, plan, weights, session, il, hcIn,
                                           token_ids, tokens, pos_start, histIn, histOut, out,
                                           task);
    if (!st.ok()) return st;
    session.ple_hist_cur[li] = cur ? 0 : 1;
    return okStatus(task);
}

static HybridStatus runLayerImpl(rt::PipelineCache& cache, rt::QueueSet& queues,
                                 rt::BufferPool& pool, const Qwen4expPlan& plan,
                                 const Qwen4expWeights& weights, int il,
                                 Qwen4expSession& session, rt::BufferId res_hc,
                                 rt::BufferId res_hc_out, const std::int32_t* token_ids,
                                 std::uint32_t tokens, std::uint32_t pos_start,
                                 rt::BufferId prenormAttnXn, rt::BufferId outNextXn,
                                 rt::BufferId nextAttnNorm, const void* prenormAttnHost,
                                 void* outNextXnHost, std::string_view task,
                                 const Qwen4expLayerExport& export_spec,
                                 const Qwen4expAcceptCapture* capture = nullptr) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (il < 0 || il >= plan.layer_count()) {
        return invalidArg("il", "层号越界", task);
    }
    if (export_spec.count > 0) {
        if (export_spec.layers == nullptr ||
            (export_spec.outs_host == nullptr && export_spec.outs == nullptr &&
             export_spec.raw_outs == nullptr)) {
            return invalidArg("export", "export_layers / 导出目标全为空", task);
        }
        for (std::uint32_t ei = 0; ei < export_spec.count; ++ei) {
            if (export_spec.layers[ei] >= static_cast<std::uint32_t>(plan.layer_count())) {
                return invalidArg("export_layers", "导出层号越界", task);
            }
            if (export_spec.outs_host != nullptr && export_spec.outs_host[ei] == nullptr) {
                return invalidArg("export_outs_host", "导出主机数组为空", task);
            }
            if (export_spec.outs != nullptr) {
                if (export_spec.outs[ei] == 0) {
                    return invalidArg("export_outs", "导出缓冲为 0", task);
                }
                if (export_spec.outs[ei] == res_hc || export_spec.outs[ei] == res_hc_out) {
                    return invalidArg("export_outs", "导出缓冲与残差流缓冲别名", task);
                }
            }
            if (export_spec.raw_outs != nullptr) {
                if (export_spec.raw_outs[ei] == 0) {
                    return invalidArg("export_raw_outs", "导出缓冲为 0", task);
                }
                if (export_spec.raw_outs[ei] == res_hc || export_spec.raw_outs[ei] == res_hc_out) {
                    return invalidArg("export_raw_outs", "导出缓冲与残差流缓冲别名", task);
                }
            }
        }
        if (export_spec.outs != nullptr &&
            (weights.output_hc_norm == 0 || weights.output_hc_down == 0 ||
             weights.output_hc_up == 0)) {
            return invalidArg("export", "output hc_mix 权重未加载", task);
        }
    }
    if (weights.layers.size() != static_cast<std::size_t>(plan.layer_count())) {
        return invalidArg("weights", "权重层数与 plan 不符（未 load 或尺寸不符）", task);
    }
    if (tokens == 0) return invalidArg("tokens", "tokens 必须 >= 1", task);
    if (session.max_ctx == 0 || session.kv_state.size() != static_cast<std::size_t>(plan.layer_count())) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    if (static_cast<std::uint64_t>(pos_start) + tokens > session.max_ctx) {
        return capacity("pos_start", "pos_start + tokens 超过 max_ctx", task);
    }
    if (res_hc == 0 || res_hc_out == 0 || res_hc == res_hc_out) {
        return invalidArg("res_hc", "res_hc / res_hc_out 非法或相同", task);
    }
    RT_PROFILE_SCOPE("layer.total");
    const auto kind = plan.layer_kind(il);
    const Qwen4expLayerWeights& lw = weights.layers[static_cast<std::size_t>(il)];
    const bool hcF16 = k03::precision_switches().hc_f16;  // K03（默认关）
    const std::size_t hcStreamFloats = static_cast<std::size_t>(tokens) * g.hc_dim;
    Scratch sc(pool);

    rt::BufferId hcIn = res_hc;

    // I07 截断式接受：捕获 PLE 层输入 res_hc [tokens, hc_dim]（ple_inject 的 hidden；GPU 拷贝）。
    if (capture != nullptr && capture->ple_in_bufs != nullptr && kind == Qwen4expLayerKind::Ple &&
        capture->ple_in_bufs[il] != 0) {
        const rt::Status cs = rt::moe_copy_bytes(
            cache, queues, res_hc, capture->ple_in_bufs[il], 0, 0,
            static_cast<std::uint64_t>(tokens) * g.hc_dim * sizeof(float), task);
        if (cs.code != rt::Status::Code::Ok) {
            return runtimeError(cs, "i07.capture_ple_in", task);
        }
    }
    // 1) PLE 层：PLE 哈希查表 → ple_inject（attn 之前）
    if (kind == Qwen4expLayerKind::Ple) {
        HybridStatus st = okStatus(task);
        rt::BufferId pleOut = 0;
        void* pleOutP = nullptr;
        st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.hc_dim), "ple.out", task,
                      &pleOut, &pleOutP);
        if (!st.ok()) return st;
        st = runPleBlock(cache, queues, pool, plan, weights, session, il, hcIn, token_ids, tokens,
                         pos_start, pleOut, task);
        if (!st.ok()) {
            sc.finishError(statusInFlight(st));
            return st;
        }
        // K03 HC_F16：PLE 注入写出的残差流按 f16 存储语义舍入。
        if (hcF16) k03::round_f16_inplace(static_cast<float*>(pleOutP), hcStreamFloats);
        hcIn = pleOut;
    }

    // 2) attn 侧 HC mix
    rt::BufferId cur = 0, injectAttn = 0;
    void* curP = nullptr;
    HybridStatus st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.n_embd),
                               "hc.cur", task, &cur, &curP);
    if (!st.ok()) return st;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.hc), "hc.inject_attn", task,
                  &injectAttn, nullptr);
    if (!st.ok()) return st;
    HcMixParams mp;
    mp.n_embd = static_cast<std::uint32_t>(g.n_embd);
    mp.hc = static_cast<std::uint32_t>(g.hc);
    mp.hc_lr = static_cast<std::uint32_t>(g.hc_lr);
    mp.tokens = tokens;
    mp.eps = static_cast<float>(g.eps);
    auto mix = [&](rt::BufferId x, rt::BufferId norm, rt::BufferId down, rt::BufferId up,
                   rt::BufferId injectW, rt::BufferId fusedW, WeightDtype dDown, WeightDtype dUp,
                   WeightDtype dInj, rt::BufferId mixed, rt::BufferId injectOut,
                   rt::BufferId prenormXn, const char* what) -> HybridStatus {
        HcMixWeights mw;
        mw.w_norm = norm;
        mw.w_down = down;
        mw.w_up = up;
        mw.w_inject = injectW;
        mw.w_down_inject = fusedW;
        mw.down_inject_dtype = dDown;
        mw.down_dtype = dDown;
        mw.up_dtype = dUp;
        mw.inject_dtype = dInj;
        HcMixParams mpp = mp;
        mpp.prenorm_xn = prenormXn;
        const Qwen4expStatus s = hc_mix(cache, queues, pool, mpp, x, mw, mixed, injectOut, nullptr,
                                        task);
        if (!s.ok()) {
            sc.finishError(statusInFlight(fromHc(s, task)));
            return fromHc(s, task);
        }
        (void)what;
        return okStatus(task);
    };
    const std::uint32_t hcDimTotal = tokens * static_cast<std::uint32_t>(g.hc_dim);
    // H03 观察钩子（默认空）：报告 attn/ffn 侧 hc_mix 实际消费的 xn。
    //   未融合（或本层 attn 无 prenorm，如层 0 / PLE 层）：hc_mix 内部 rmsnorm 后报告；
    //   融合 prenorm：层侧用 prenormAttnHost / xnFfnHost 显式报告。
    {
        RT_PROFILE_SCOPE("layer.hc_mix_attn");
        h03_observer_arm(il, H03ObsKind::MixAttnXn);
        st = mix(hcIn, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject,
                 lw.hc_attn_down_inject_fused, lw.hc_attn_down_dtype, lw.hc_attn_up_dtype,
                 lw.hc_attn_inject_dtype, cur, injectAttn, prenormAttnXn, "attn");
    }
    if (!st.ok()) return st;
    if (prenormAttnXn != 0) {
        h03_observer_report(il, H03ObsKind::MixAttnXn, static_cast<const float*>(prenormAttnHost),
                            hcDimTotal);
    }
    // I07 截断式接受：捕获 SSM 子块的输入 cur [tokens, n_embd]（attn 侧 HC mix 输出；GPU 拷贝）。
    if (capture != nullptr && capture->layer_bufs != nullptr &&
        capture->layer_bufs[il] != 0 && kind != Qwen4expLayerKind::Attn) {
        const rt::Status cs = rt::moe_copy_bytes(
            cache, queues, cur, capture->layer_bufs[il], 0, 0,
            static_cast<std::uint64_t>(tokens) * g.n_embd * sizeof(float), task);
        if (cs.code != rt::Status::Code::Ok) {
            return runtimeError(cs, "i07.capture_ssm_in", task);
        }
    }

    // I05 中间层 hidden 导出（旁路读取，零副作用）：命中导出层时把本层 attention 的
    // 输入读（attn 侧 HC mix 的 mixed [T, n_embd]，即 sglang qwen4_exp 在 DFlash2
    // target capture 点拿到的单流 hidden）拷进调用方主机数组。不改 cur / 层间接力。
    if (export_spec.count > 0 && export_spec.outs_host != nullptr) {
        for (std::uint32_t ei = 0; ei < export_spec.count; ++ei) {
            if (export_spec.layers[ei] != static_cast<std::uint32_t>(il)) continue;
            RT_PROFILE_SCOPE("layer.export_copy");
            std::memcpy(export_spec.outs_host[ei], curP,
                        static_cast<std::size_t>(tokens) * g.n_embd * sizeof(float));
        }
    }

    // 3) attn / linear 子块
    rt::BufferId blockOut = 0;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.n_embd), "hc.block_out", task,
                  &blockOut, nullptr);
    if (!st.ok()) return st;
    if (kind == Qwen4expLayerKind::Ssm || kind == Qwen4expLayerKind::Ple) {
        RT_PROFILE_SCOPE("layer.ssm_block");
        st = runSsmBlock(cache, queues, pool, g, lw, session, il, cur, blockOut, tokens, sc, task);
    } else {
        RT_PROFILE_SCOPE("layer.attn_block");
        st = runAttnBlock(cache, queues, pool, g, lw, session, il, cur, blockOut, tokens,
                          pos_start, sc, task);
    }
    if (!st.ok()) return st;

    // 4) attn 侧 HC combine（residual = hcIn，用 attn 侧 inject）
    rt::BufferId res2 = 0;
    void* res2P = nullptr;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.hc_dim), "hc.res2", task,
                  &res2, &res2P);
    if (!st.ok()) return st;
    HcCombineParams cp;
    cp.n_embd = static_cast<std::uint32_t>(g.n_embd);
    cp.hc = static_cast<std::uint32_t>(g.hc);
    cp.tokens = tokens;
    const bool fuseNorm = h03_enabled(H03Switch::FuseResnorm);
    rt::BufferId xnFfn = 0;
    void* xnFfnHost = nullptr;
    if (fuseNorm) {
        // H03 ②：attn 侧 combine 与 ffn 侧 mix 的 grouped rmsnorm 合成一个 kernel。
        st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.hc_dim), "hc.xn_ffn",
                      task, &xnFfn, &xnFfnHost);
        if (!st.ok()) return st;
    }
    Qwen4expStatus cs;
    {
        RT_PROFILE_SCOPE("layer.hc_combine_attn");
        cs = fuseNorm ? hc_combine_norm(cache, queues, cp, static_cast<float>(g.eps), hcIn,
                                        blockOut, injectAttn, lw.hc_ffn_norm, res2, xnFfn, task)
                      : hc_combine(cache, queues, cp, hcIn, blockOut, injectAttn, res2, task);
    }
    if (!cs.ok()) {
        sc.finishError(statusInFlight(fromHc(cs, task)));
        return fromHc(cs, task);
    }
    if (fuseNorm && xnFfn != 0) {
        h03_observer_report(il, H03ObsKind::CombineAttnXn, static_cast<const float*>(xnFfnHost),
                            hcDimTotal);
    }
    // K03 HC_F16：attn 侧 combine 写出的残差流（res2 = ffn 侧 mix/residual 的输入）按 f16 舍入。
    if (hcF16) k03::round_f16_inplace(static_cast<float*>(res2P), hcStreamFloats);

    // 5) ffn 侧 HC mix（独立的 ffn 侧权重）
    rt::BufferId cur2 = 0, injectFfn = 0;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.n_embd), "hc.cur2", task,
                  &cur2, nullptr);
    if (!st.ok()) return st;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.hc), "hc.inject_ffn", task,
                  &injectFfn, nullptr);
    if (!st.ok()) return st;
    {
        RT_PROFILE_SCOPE("layer.hc_mix_ffn");
        h03_observer_arm(il, H03ObsKind::MixFfnXn);
        st = mix(res2, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject,
                 lw.hc_ffn_down_inject_fused, lw.hc_ffn_down_dtype, lw.hc_ffn_up_dtype,
                 lw.hc_ffn_inject_dtype, cur2, injectFfn, xnFfn, "ffn");
    }
    if (!st.ok()) return st;
    if (xnFfn != 0) {
        h03_observer_report(il, H03ObsKind::MixFfnXn, static_cast<const float*>(xnFfnHost),
                            hcDimTotal);
    }

    // 6) MoE（路由 + 选中专家 + 共享专家 + 合并）
    rt::BufferId ffnOut = 0;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.n_embd), "moe.out", task,
                  &ffnOut, nullptr);
    if (!st.ok()) return st;
    {
        RT_PROFILE_SCOPE("layer.moe_block");
        st = runFfnBlock(cache, queues, pool, g, lw, cur2, ffnOut, tokens, sc, task, weights,
                         session, il);
    }
    if (!st.ok()) return st;

    // 7) ffn 侧 HC combine（residual = res2，用 ffn 侧 inject）→ res_hc_out
    {
        RT_PROFILE_SCOPE("layer.hc_combine_ffn");
        if (fuseNorm && outNextXn != 0 && nextAttnNorm != 0) {
            // H03 ②：ffn 侧 combine 与下一层 attn 侧 mix 的 grouped rmsnorm 合成一个 kernel。
            cs = hc_combine_norm(cache, queues, cp, static_cast<float>(g.eps), res2, ffnOut,
                                 injectFfn, nextAttnNorm, res_hc_out, outNextXn, task);
        } else {
            cs = hc_combine(cache, queues, cp, res2, ffnOut, injectFfn, res_hc_out, task);
        }
    }
    if (!cs.ok()) {
        sc.finishError(statusInFlight(fromHc(cs, task)));
        return fromHc(cs, task);
    }
    if (fuseNorm && outNextXn != 0 && nextAttnNorm != 0) {
        h03_observer_report(il, H03ObsKind::CombineFfnXn,
                            static_cast<const float*>(outNextXnHost), hcDimTotal);
    }

    // 8) 中间层导出（旁路读取，零副作用）：命中导出层时
    //    - raw_outs[i]：res_hc_out [T, hc, n_embd] 原样拷出（I04 MTP 8192 宽 hidden 路）；
    //    - outs[i]：res_hc_out 经 output hc_mix（w_inject=0）归约为 mixed [T, n_embd]。
    //    不参与层间接力、不改 res_hc_out。
    if (export_spec.count > 0 &&
        (export_spec.outs != nullptr || export_spec.raw_outs != nullptr)) {
        for (std::uint32_t ei = 0; ei < export_spec.count; ++ei) {
            if (export_spec.layers[ei] != static_cast<std::uint32_t>(il)) continue;
            if (export_spec.raw_outs != nullptr) {
                RT_PROFILE_SCOPE("layer.export_raw");
                const rt::Status rs = rt::moe_copy_bytes(
                    cache, queues, res_hc_out, export_spec.raw_outs[ei], 0, 0,
                    static_cast<std::uint64_t>(tokens) * g.hc_dim * sizeof(float), task);
                if (rs.code != rt::Status::Code::Ok) {
                    sc.finishError(statusInFlight(runtimeError(rs, "export_raw_outs", task)));
                    return runtimeError(rs, "export_raw_outs", task);
                }
            }
            if (export_spec.outs != nullptr) {
                HcMixParams xmp;
                xmp.n_embd = static_cast<std::uint32_t>(g.n_embd);
                xmp.hc = static_cast<std::uint32_t>(g.hc);
                xmp.hc_lr = static_cast<std::uint32_t>(g.hc_lr);
                xmp.tokens = tokens;
                xmp.eps = static_cast<float>(g.eps);
                HcMixWeights xmw;
                xmw.w_norm = weights.output_hc_norm;
                xmw.w_down = weights.output_hc_down;
                xmw.w_up = weights.output_hc_up;
                xmw.w_inject = 0;
                xmw.down_dtype = weights.output_hc_down_dtype;
                xmw.up_dtype = weights.output_hc_up_dtype;
                Qwen4expStatus xs;
                {
                    RT_PROFILE_SCOPE("layer.export_mix");
                    xs = hc_mix(cache, queues, pool, xmp, res_hc_out, xmw, export_spec.outs[ei],
                                0, nullptr, task);
                }
                if (!xs.ok()) {
                    sc.finishError(statusInFlight(fromHc(xs, task)));
                    return fromHc(xs, task);
                }
            }
        }
    }
    return okStatus(task);
}

HybridStatus run_qwen4exp_layer(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, int il,
                                Qwen4expSession& session, rt::BufferId res_hc,
                                rt::BufferId res_hc_out, const std::int32_t* token_ids,
                                std::uint32_t tokens, std::uint32_t pos_start,
                                std::string_view task, const Qwen4expLayerExport& export_spec) {
    return runLayerImpl(cache, queues, pool, plan, weights, il, session, res_hc, res_hc_out,
                        token_ids, tokens, pos_start, 0, 0, 0, nullptr, nullptr, task,
                        export_spec);
}

// 完整层栈内部实现（run_qwen4exp_stack 与 append 共用；H03 ② 的跨层融合在此接线：
// 第 il 层 ffn combine 用 hc_combine_norm 同时算出第 il+1 层 attn mix 的 xn）。
static HybridStatus runLayerChain(rt::PipelineCache& cache, rt::QueueSet& queues,
                                  rt::BufferPool& pool, const Qwen4expPlan& plan,
                                  const Qwen4expWeights& weights, Qwen4expSession& session,
                                  rt::BufferId res_hc_in, rt::BufferId res_hc_out,
                                  const std::int32_t* token_ids, std::uint32_t tokens,
                                  std::uint32_t pos_start, std::string_view task,
                                  const Qwen4expLayerExport& export_spec,
                                  const Qwen4expAcceptCapture* capture = nullptr,
                                  void* res_hc_out_host = nullptr) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (hp.block_count <= 0) return invalidArg("block_count", "层数非法", task);
    const bool hcF16 = k03::precision_switches().hc_f16;  // K03（默认关）
    const std::size_t hcStreamFloats = static_cast<std::size_t>(tokens) * g.hc_dim;
    if (res_hc_in == 0 || res_hc_out == 0 || res_hc_in == res_hc_out) {
        return invalidArg("res_hc", "缓冲为 0 或相同", task);
    }
    if (tokens == 0) return invalidArg("tokens", "tokens 必须 >= 1", task);
    const bool fuseNorm = h03_enabled(H03Switch::FuseResnorm);
    if (fuseNorm && weights.layers.size() != static_cast<std::size_t>(hp.block_count)) {
        return invalidArg("weights", "权重层数与 plan 不符（未 load 或尺寸不符）", task);
    }
    if (hp.block_count == 1) {
        return runLayerImpl(cache, queues, pool, plan, weights, 0, session, res_hc_in,
                            res_hc_out, token_ids, tokens, pos_start, 0, 0, 0, nullptr, nullptr,
                            task, export_spec, capture);
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(tokens) * g.hc_dim * sizeof(float);
    Scratch sc(pool);
    rt::BufferId tmpA = 0, tmpB = 0;
    void* tmpAP = nullptr;
    void* tmpBP = nullptr;
    HybridStatus st = sc.alloc(bytes, "stack.a", task, &tmpA, &tmpAP);
    if (!st.ok()) return st;
    st = sc.alloc(bytes, "stack.b", task, &tmpB, &tmpBP);
    if (!st.ok()) return st;
    // K03 HC_F16：残差流（层间 res_hc）按 f16 存储语义舍入——每层 ffn 侧 combine 写出后舍入。
    // res_hc_out（末层输出 / 逻辑输入）的 CPU 视图由调用方给；直调 run_qwen4exp_stack 时
    // 为 nullptr，仅中间层（stack.a/b）被舍入（实验测量走 append/generate 路径，视图齐全）。
    auto roundStreamIfOn = [&](rt::BufferId id) {
        if (!hcF16) return;
        void* p = nullptr;
        if (id == tmpA) p = tmpAP;
        else if (id == tmpB) p = tmpBP;
        else if (id == res_hc_out) p = res_hc_out_host;
        if (p != nullptr) k03::round_f16_inplace(static_cast<float*>(p), hcStreamFloats);
    };
    rt::BufferId xnA = 0, xnB = 0;
    void* xnAP = nullptr;
    void* xnBP = nullptr;
    if (fuseNorm) {
        st = sc.alloc(bytes, "stack.xn_a", task, &xnA, &xnAP);
        if (!st.ok()) return st;
        st = sc.alloc(bytes, "stack.xn_b", task, &xnB, &xnBP);
        if (!st.ok()) return st;
    }
    rt::BufferId in = res_hc_in;
    rt::BufferId outA = tmpA;
    rt::BufferId xnPrev = 0;    // 上一层 ffn combine 为 layer il 的 attn mix 写出的 xn
    rt::BufferId xnNext = xnA;  // layer il 的 ffn combine 为下一层写 xn 的缓冲
    for (int il = 0; il < hp.block_count; ++il) {
        const bool last = (il == hp.block_count - 1);
        rt::BufferId dst = last ? res_hc_out : outA;
        // 跨层融合只对「下一层的 attn mix 输入 == 本层输出」成立；下一层是 PLE 层时
        // 其 attn mix 的输入是 PLE 注入后的 pleOut（rmsnorm 必须照常算在 pleOut 上）。
        const bool fuseNext =
            fuseNorm && !last && plan.layer_kind(il + 1) != Qwen4expLayerKind::Ple;
        rt::BufferId outXn = 0, nextNorm = 0;
        void* outXnHost = nullptr;
        if (fuseNext) {
            outXn = xnNext;
            nextNorm = weights.layers[static_cast<std::size_t>(il + 1)].hc_attn_norm;
            outXnHost = (xnNext == xnA) ? xnAP : xnBP;
        }
        const rt::BufferId prenorm = (fuseNorm && il > 0) ? xnPrev : 0;
        const void* prenormHost =
            (prenorm == 0) ? nullptr : ((prenorm == xnA) ? xnAP : xnBP);
        st = runLayerImpl(cache, queues, pool, plan, weights, il, session, in, dst, token_ids,
                          tokens, pos_start, prenorm, outXn, nextNorm, prenormHost, outXnHost,
                          task, export_spec, capture);
        if (!st.ok()) {
            sc.finishError(statusInFlight(st));
            return st;
        }
        roundStreamIfOn(dst);  // K03 HC_F16：本层输出残差流 f16 舍入
        in = dst;
        outA = (outA == tmpA) ? tmpB : tmpA;
        if (fuseNext) {
            xnPrev = xnNext;
            xnNext = (xnNext == xnA) ? xnB : xnA;
        } else {
            xnPrev = 0;
        }
    }
    return okStatus(task);
}

HybridStatus run_qwen4exp_stack(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, Qwen4expSession& session,
                                rt::BufferId res_hc_in, rt::BufferId res_hc_out,
                                const std::int32_t* token_ids, std::uint32_t tokens,
                                std::uint32_t pos_start, std::string_view task,
                                const Qwen4expLayerExport& export_spec) {
    return runLayerChain(cache, queues, pool, plan, weights, session, res_hc_in, res_hc_out,
                         token_ids, tokens, pos_start, task, export_spec);
}

// 输出头内部实现：argmaxHost == nullptr 时走原 logits 路径（gemm 写 [T, vocab]）；
// 非空时（H03 ⑤，仅 tokens == 1、F32/Q8_0 权重）走 output_argmax_* 融合核，
// 只把 argmax token id 写到 *argmaxHost，不写 logits。
static HybridStatus runFinalStage(rt::PipelineCache& cache, rt::QueueSet& queues,
                                  rt::BufferPool& pool, const Qwen4expPlan& plan,
                                  const Qwen4expWeights& weights, rt::BufferId res_hc,
                                  rt::BufferId logits, std::int32_t* argmaxHost,
                                  std::uint32_t tokens, std::string_view task) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (res_hc == 0 || (logits == 0 && argmaxHost == nullptr)) {
        return invalidArg("buffers", "res_hc / logits 不能为 0", task);
    }
    if (tokens == 0) return invalidArg("tokens", "tokens 必须 >= 1", task);
    if (g.hc < 2 || g.n_embd <= 0 || g.vocab <= 0) {
        return invalidArg("geometry", "输出头几何非法", task);
    }
    Scratch sc(pool);
    rt::BufferId mixed = 0;
    HybridStatus st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(tokens) * g.n_embd),
                               "final.mixed", task, &mixed, nullptr);
    if (!st.ok()) return st;
    HcMixParams mp;
    mp.n_embd = static_cast<std::uint32_t>(g.n_embd);
    mp.hc = static_cast<std::uint32_t>(g.hc);
    mp.hc_lr = static_cast<std::uint32_t>(g.hc_lr);
    mp.tokens = tokens;
    mp.eps = static_cast<float>(g.eps);
    HcMixWeights mw;
    mw.w_norm = weights.output_hc_norm;
    mw.w_down = weights.output_hc_down;
    mw.w_up = weights.output_hc_up;
    mw.w_inject = 0;  // 最终 mixer 只产 mixed，不产 inject
    mw.down_dtype = weights.output_hc_down_dtype;
    mw.up_dtype = weights.output_hc_up_dtype;
    Qwen4expStatus hs;
    {
        RT_PROFILE_SCOPE("final.hc_mix");
        hs = hc_mix(cache, queues, pool, mp, res_hc, mw, mixed, 0, nullptr, task);
    }
    if (!hs.ok()) {
        sc.finishError(statusInFlight(fromHc(hs, task)));
        return fromHc(hs, task);
    }
    if (argmaxHost != nullptr) {
        // H03 ⑤：输出头 gemv + argmax 融合（不写 logits；部分量主机侧归约）。
        if (tokens != 1) {
            return invalidArg("tokens", "H03 OUTARGMAX 融合只支持 tokens == 1", task);
        }
        const bool isQ8 = weights.output_dtype == WeightDtype::Q8_0;
        const bool isF32 = weights.output_dtype == WeightDtype::F32;
        if (!isQ8 && !isF32) {
            return invalidArg("output_dtype", "H03 OUTARGMAX 融合只支持 F32/Q8_0 权重", task);
        }
        const std::uint32_t n = static_cast<std::uint32_t>(g.n_embd);
        const std::uint32_t rows = static_cast<std::uint32_t>(g.vocab);
        const std::uint64_t groups = (static_cast<std::uint64_t>(rows) + 255u) / 256u;
        rt::BufferId partsBuf = 0;
        void* partsP = nullptr;
        HybridStatus pst = sc.alloc(
            static_cast<std::uint64_t>(groups) * 2u * sizeof(std::uint32_t),
            "final.argmax_parts", task, &partsBuf, &partsP);
        if (!pst.ok()) return pst;
        rt::Status ast;
        {
            RT_PROFILE_SCOPE("final.output_argmax");
            ast = isQ8 ? rt::output_argmax_q8_0(cache, queues, weights.output, mixed, partsBuf, n,
                                                rows, task)
                       : rt::output_argmax_f32(cache, queues, weights.output, mixed, partsBuf, n,
                                               rows, task);
        }
        if (ast.code != rt::Status::Code::Ok) return runtimeError(ast, "output_argmax", task);
        const std::uint32_t* parts = static_cast<const std::uint32_t*>(partsP);
        std::uint32_t bestIdx = 0;
        float bestV = 0.0f;
        bool have = false;
        for (std::uint64_t gr = 0; gr < groups; ++gr) {
            const std::uint32_t bits = parts[gr * 2];
            const std::uint32_t idx = parts[gr * 2 + 1];
            float v = 0.0f;
            std::memcpy(&v, &bits, sizeof(v));
            if (!have || v > bestV || (v == bestV && idx < bestIdx)) {
                bestV = v;
                bestIdx = idx;
                have = true;
            }
        }
        *argmaxHost = static_cast<std::int32_t>(bestIdx);
        return okStatus(task);
    }
    Qwen4expStatus gs;
    {
        RT_PROFILE_SCOPE("final.output_gemv");
        gs = gemm_apply(weights.output_dtype, cache, queues, weights.output, mixed, logits,
                        static_cast<std::uint32_t>(g.n_embd),
                        static_cast<std::uint32_t>(g.vocab), tokens, task);
    }
    if (!gs.ok()) return fromHc(gs, task);
    return okStatus(task);
}

HybridStatus run_qwen4exp_final(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, rt::BufferId res_hc,
                                rt::BufferId logits, std::uint32_t tokens,
                                std::string_view task) {
    return runFinalStage(cache, queues, pool, plan, weights, res_hc, logits, nullptr, tokens,
                         task);
}

// ---------------------------------------------------------------------------
// 追加 / 生成
// ---------------------------------------------------------------------------

// 会话状态缓冲的逐层 CPU 视图（按 open_qwen4exp_session 的分配顺序解析
// clear_ranges；布局与 plan 不符时返回 false）。
// I-int 集成（I01 × I04）：MtpDraftSource::attach_session 在 open 之后向 clear_ranges
// **尾随追加** nextn 槽（nextn_kv / nextn_indexer / nextn_pending_h / nextn_pred）。
// 逐层状态视图只消费前「层数对应」的范围，尾随附加范围不参与逐状态 branch/accept/
// discard 的快照与清零（它们由 fork/commit 的整块 clear_ranges 拷贝恢复；discard 后
// nextn 预测槽 position 失配 → 草稿源空块退回单步、nextn KV 超出 position 的行在
// 被读到之前先被覆盖写入，主路径数值不受影响）。
struct LayerStateView {
    void* kv = nullptr;
    std::uint64_t kvBytes = 0;
    void* idx = nullptr;
    std::uint64_t idxBytes = 0;
    void* convA = nullptr;
    void* convB = nullptr;
    std::uint64_t convBytes = 0;
    void* stateA = nullptr;
    void* stateB = nullptr;
    std::uint64_t stateBytes = 0;
    void* histA = nullptr;
    void* histB = nullptr;
    std::uint64_t histBytes = 0;
};

bool collectLayerStateViews(const Qwen4expSession& s, const Qwen4expPlan& plan,
                            std::vector<LayerStateView>& out) {
    if (s.max_ctx == 0 || s.n_layer != plan.layer_count()) return false;
    out.assign(static_cast<std::size_t>(plan.layer_count()), LayerStateView{});
    std::size_t r = 0;
    auto next = [&](void** p, std::uint64_t* b) -> bool {
        if (r >= s.clear_ranges.size()) return false;
        if (s.clear_ranges[r].ptr == nullptr || s.clear_ranges[r].bytes == 0) return false;
        *p = s.clear_ranges[r].ptr;
        *b = s.clear_ranges[r].bytes;
        ++r;
        return true;
    };
    for (int il = 0; il < plan.layer_count(); ++il) {
        LayerStateView& v = out[static_cast<std::size_t>(il)];
        std::uint64_t bytes = 0;
        if (plan.layer_kind(il) == Qwen4expLayerKind::Attn) {
            if (s.paged) {
                // J01：分页会话的 KV/indexer 在页表里，不在 clear_ranges 中；
                // v.kv / v.idx 保持 nullptr（discard 走页化清零路径）。
            } else {
                if (!next(&v.kv, &v.kvBytes)) return false;
                if (!next(&v.idx, &v.idxBytes)) return false;
            }
        } else {
            if (!next(&v.convA, &v.convBytes)) return false;
            if (!next(&v.convB, &bytes)) return false;
            if (bytes != v.convBytes) return false;
            if (!next(&v.stateA, &v.stateBytes)) return false;
            if (!next(&v.stateB, &bytes)) return false;
            if (bytes != v.stateBytes) return false;
            if (plan.layer_kind(il) == Qwen4expLayerKind::Ple) {
                if (!next(&v.histA, &v.histBytes)) return false;
                if (!next(&v.histB, &bytes)) return false;
                if (bytes != v.histBytes) return false;
            }
        }
    }
    // 允许尾随附加范围（见上：I04 attach 的 nextn 槽）；逐层范围本身必须恰好消费完。
    return r <= s.clear_ranges.size();
}

namespace {

// J04a：append 的共享核心（校验 + 嵌入 + 40 层 + 输出头 + 记账）。
// resA/resB 是 [tokens, hc_dim] f32 的 ping-pong 残差缓冲（a=resA, b=resB 起步），
// resAP 是 resA 的 CPU 指针（嵌入写入口）；缓冲由调用方给出：
//   - append_qwen4exp_session（现路径）：本次调用的局部 Scratch（借还语义不变）；
//   - qwen4exp_run_block（J04a 块步骤）：会话级执行器的跨块 Scratch（块间不释放）。
// 除缓冲来源外逐行等同原 append 函数体（关态等价：同一段代码、同一顺序）。
// merge-J 合入：main 侧 appendImpl 的全部增强并入本核心（尾参默认值 = 关态零变化）：
//   argmaxHost（H03 ⑤ 融合 argmax）、export_spec（I04/I05 层导出）、nextn（I04 内联
//   nextn 钩子）、capture（I07 截断式接受捕获）；成层链改走 runLayerChain（与 main 的
//   appendImpl 同款：H03 ② 跨层融合 + export/capture 透传，与 run_qwen4exp_stack 同链）。
HybridStatus appendCore(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
                        const Qwen4expPlan& plan, const Qwen4expWeights& weights,
                        Qwen4expSession& session, const std::int32_t* token_ids,
                        std::uint32_t tokens, rt::BufferId logits_out, rt::BufferId resA,
                        void* resAP, rt::BufferId resB, std::string_view task,
                        void* resBP = nullptr,
                        std::int32_t* argmaxHost = nullptr,
                        const Qwen4expLayerExport& export_spec = Qwen4expLayerExport{},
                        const Qwen4expNextnHook* nextn = nullptr,
                        const Qwen4expAcceptCapture* capture = nullptr) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (token_ids == nullptr) return invalidArg("token_ids", "token_ids 不能为空", task);
    if (tokens == 0) return invalidArg("tokens", "tokens 必须 >= 1", task);
    if (logits_out == 0) return invalidArg("logits_out", "logits_out 不能为 0", task);
    if (session.max_ctx == 0) return invalidArg("session", "会话未 open", task);
        // 延迟批次开关：仅超内存路径（overmem_storage 非空）允许 BatchScope 接管提交；
    // 默认全内存路径 allowed=false → 所有 BatchScope 不接管，逐句同步路径不变。
    const rt::deferred::AllowedGuard deferredAllowGuard(weights.overmem_storage != nullptr);
const std::uint32_t posStart = session.position;
    if (static_cast<std::uint64_t>(posStart) + tokens > session.max_ctx) {
        return capacity("position", "position + tokens 超过 max_ctx", task);
    }
    if (session.tokens_seen.size() != posStart) {
        return invalidArg("session", "tokens_seen 与 position 不一致", task);
    }
    if (resA == 0 || resB == 0 || resA == resB || resAP == nullptr) {
        return invalidArg("res", "块残差缓冲非法（resA/resB 为空或相同）", task);
    }
    if (capture != nullptr) {
        if (capture->tokens != tokens) {
            return invalidArg("capture", "capture.tokens 与本次 append 的 tokens 不一致", task);
        }
        // I07：批量前把各 SSM/PLE 层的**非活跃** ping-pong 缓冲拷进 capture->inactive_bufs
        // （仅 m==0 截断到分支点时用于精确复原「直接推进 0 步」的状态；见 truncate）。
        if (capture->inactive_bufs != nullptr) {
            // 用会话实际分配的状态缓冲尺寸（clear_ranges 的字节数，含池对齐填充——与 fork/
            // 快照/比较的口径一致，保证「直接推进 0 步」的终态逐字节一致）。
            std::vector<LayerStateView> capViews;
            if (!collectLayerStateViews(session, plan, capViews)) {
                return invalidArg("session", "会话状态缓冲布局与 plan 不匹配", task);
            }
            for (int il = 0; il < hp.block_count; ++il) {
                const LayerStateView& cv = capViews[static_cast<std::size_t>(il)];
                const std::uint64_t stateBytes = cv.stateBytes;
                const std::uint64_t convBytes = cv.convBytes;
                const std::uint64_t pleBytes = cv.histBytes;
                const Qwen4expLayerKind kind = plan.layer_kind(il);
                if (kind == Qwen4expLayerKind::Attn) continue;
                const std::size_t li = static_cast<std::size_t>(il);
                auto copyOut = [&](rt::BufferId src, rt::BufferId* dstSlot,
                                   std::uint64_t nbytes) -> HybridStatus {
                    if (dstSlot == nullptr || *dstSlot == 0) return okStatus(task);
                    const rt::Status cs =
                        rt::moe_copy_bytes(cache, queues, src, *dstSlot, 0, 0, nbytes, task);
                    if (cs.code != rt::Status::Code::Ok) {
                        return runtimeError(cs, "i07.capture_inactive", task);
                    }
                    return okStatus(task);
                };
                // 非活跃缓冲 = cur 指向的另一块。
                const rt::BufferId stOther =
                    session.ssm_state_cur[li] != 0 ? session.ssm_state_a[li] : session.ssm_state_b[li];
                const rt::BufferId cvOther =
                    session.ssm_conv_cur[li] != 0 ? session.ssm_conv_a[li] : session.ssm_conv_b[li];
                HybridStatus cs = copyOut(stOther, &capture->inactive_bufs[li * 3 + 0], stateBytes);
                if (!cs.ok()) return cs;
                cs = copyOut(cvOther, &capture->inactive_bufs[li * 3 + 1], convBytes);
                if (!cs.ok()) return cs;
                if (kind == Qwen4expLayerKind::Ple) {
                    const rt::BufferId phOther =
                        session.ple_hist_cur[li] != 0 ? session.ple_hist_a[li] : session.ple_hist_b[li];
                    cs = copyOut(phOther, &capture->inactive_bufs[li * 3 + 2], pleBytes);
                    if (!cs.ok()) return cs;
                }
            }
        }
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(tokens) * g.hc_dim * sizeof(float);
    HybridStatus st;
    {
        RT_PROFILE_SCOPE("append.embed_cpu");
        std::vector<float> resHost(static_cast<std::size_t>(tokens) * g.hc_dim);
        st = qwen4exp_embed_tokens(plan, weights, token_ids, tokens, resHost.data(), task);
        if (!st.ok()) return st;
        copyToBuf(resAP, resHost.data(), resHost.size() * sizeof(float));
    }

    // K03 HC_F16：嵌入写出的残差流（resA）按 f16 存储语义舍入。
    if (k03::precision_switches().hc_f16) {
        k03::round_f16_inplace(static_cast<float*>(resAP),
                               static_cast<std::size_t>(tokens) * g.hc_dim);
    }
    st = runLayerChain(cache, queues, pool, plan, weights, session, resA, resB, token_ids,
                       tokens, posStart, task, export_spec, capture, resBP);
    if (!st.ok()) return st;
    // I07：捕获本批 trunk 末层输出 res_hc [tokens, hc_dim]（MTP nextn 的 pending_h 回退用）。
    if (capture != nullptr && capture->trunk_buf != 0) {
        const rt::Status cs = rt::moe_copy_bytes(cache, queues, resB, capture->trunk_buf, 0, 0,
                                                 bytes, task);
        if (cs.code != rt::Status::Code::Ok) {
            return runtimeError(cs, "i07.capture_trunk", task);
        }
    }
    st = runFinalStage(cache, queues, pool, plan, weights, resB, logits_out, argmaxHost, tokens,
                       task);
    if (!st.ok()) return st;
    // I07：批量前 nextn_pending_h 快照（nextn 步会覆盖它；截断 m==0 时回退用）。
    if (capture != nullptr && capture->nextn_pending_buf != 0 && session.nextn_pending_h != 0) {
        const rt::Status cs = rt::moe_copy_bytes(cache, queues, session.nextn_pending_h,
                                                 capture->nextn_pending_buf, 0, 0,
                                                 static_cast<std::uint64_t>(g.hc_dim) * sizeof(float),
                                                 task);
        if (cs.code != rt::Status::Code::Ok) {
            return runtimeError(cs, "i07.capture_pending", task);
        }
    }
    // I04 内联 nextn：trunk 前向跑完后顺带跑 blk.40 + nextn 头（可选钩子；失败不影响主路径，
    // 预测槽保持无效 → 草稿源返回空块）。res_hc = 本批末层输出（resB）。
    if (nextn != nullptr && nextn->run != nullptr) {
        (void)nextn->run(nextn->ctx, cache, queues, pool, session, resB, token_ids, tokens,
                         posStart);
    }
    session.position = posStart + tokens;
    session.tokens_seen.insert(session.tokens_seen.end(), token_ids, token_ids + tokens);
    // I01 transaction：分支期间记录 KV / indexer 写过的最高位置（discard 清行用）。
    if (session.txn.mask != 0) {
        if (session.txn.mask & kQwen4expStateKv) {
            session.txn.kv_high_water = std::max(session.txn.kv_high_water, session.position);
        }
        if (session.txn.mask & kQwen4expStateIndexer) {
            session.txn.idx_high_water = std::max(session.txn.idx_high_water, session.position);
        }
    }
    return okStatus(task);
}

}  // namespace

// 本次调用局部 Scratch 的 append 包装（原 main 侧 appendImpl 口径；argmaxHost 供 H03 ⑤ 融合
// argmax 路径，公共 append_qwen4exp_session 传 nullptr）。缓冲由 appendCore 之外的调用方给。
static HybridStatus appendImpl(rt::PipelineCache& cache, rt::QueueSet& queues,
                               rt::BufferPool& pool, const Qwen4expPlan& plan,
                               const Qwen4expWeights& weights, Qwen4expSession& session,
                               const std::int32_t* token_ids, std::uint32_t tokens,
                               rt::BufferId logits_out, std::int32_t* argmaxHost,
                               std::string_view task, const Qwen4expLayerExport& export_spec,
                               const Qwen4expNextnHook* nextn,
                               const Qwen4expAcceptCapture* capture = nullptr) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (token_ids == nullptr) return invalidArg("token_ids", "token_ids 不能为空", task);
    if (tokens == 0) return invalidArg("tokens", "tokens 必须 >= 1", task);
    if (logits_out == 0) return invalidArg("logits_out", "logits_out 不能为 0", task);
    if (session.max_ctx == 0) return invalidArg("session", "会话未 open", task);
    const std::uint32_t posStart = session.position;
    if (static_cast<std::uint64_t>(posStart) + tokens > session.max_ctx) {
        return capacity("position", "position + tokens 超过 max_ctx", task);
    }
    if (session.tokens_seen.size() != posStart) {
        return invalidArg("session", "tokens_seen 与 position 不一致", task);
    }
    Scratch sc(pool);
    const std::uint64_t bytes = static_cast<std::uint64_t>(tokens) * g.hc_dim * sizeof(float);
    rt::BufferId resA = 0, resB = 0;
    void* resAP = nullptr;
    void* resBP = nullptr;
    HybridStatus st = sc.alloc(bytes, "append.res_a", task, &resA, &resAP);
    if (!st.ok()) return st;
    st = sc.alloc(bytes, "append.res_b", task, &resB, &resBP);
    if (!st.ok()) return st;
    return appendCore(cache, queues, pool, plan, weights, session, token_ids, tokens, logits_out,
                      resA, resAP, resB, task, resBP, argmaxHost, export_spec, nextn, capture);
}

HybridStatus append_qwen4exp_session(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights, Qwen4expSession& session,
                                     const std::int32_t* token_ids, std::uint32_t tokens,
                                     rt::BufferId logits_out, std::string_view task,
                                     const Qwen4expLayerExport& export_spec,
                                     const Qwen4expNextnHook* nextn,
                                     const Qwen4expAcceptCapture* capture) {
    return appendImpl(cache, queues, pool, plan, weights, session, token_ids, tokens, logits_out,
                      nullptr, task, export_spec, nextn, capture);
}

bool qwen4exp_spec_enabled() {
    if (rt::forceBaselineEnabled()) return false;  // K04 强制基线：投机关闭
    const char* v = std::getenv("QWEN4EXP_SPEC");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// ---------------------------------------------------------------------------
// J04a：会话级块执行器（跨块 Scratch）+ 块步骤入口
// ---------------------------------------------------------------------------

struct Qwen4expBlockExecutor {
    rt::BufferPool* pool = nullptr;
    std::uint32_t block_tokens = 0;  // 当前容量（token 数）
    std::uint32_t vocab = 0;
    std::uint32_t hc_dim = 0;
    rt::BufferId resA = 0;
    rt::BufferId resB = 0;
    void* resAP = nullptr;
    void* resBP = nullptr;
    rt::BufferId logits = 0;
    void* logitsP = nullptr;
    std::uint64_t res_bytes = 0;
    std::uint64_t logits_bytes = 0;
    std::uint64_t pool_allocs = 0;   // 实际从池分配次数（create/扩容）
    std::uint64_t blocks_run = 0;
    std::uint32_t last_tokens = 0;
};

const char* to_string(Qwen4expBlockKind kind) {
    switch (kind) {
        case Qwen4expBlockKind::PrefillChunk:
            return "prefill_chunk";
        case Qwen4expBlockKind::DecodeStep:
            return "decode_step";
        case Qwen4expBlockKind::SpecVerify:
            return "spec_verify";
    }
    return "unknown";
}

namespace {

HybridStatus allocExecBuffer(rt::BufferPool& pool, std::uint64_t bytes, rt::BufferId* id,
                             void** ptr, const char* name, std::string_view task) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    void* dummy = nullptr;
    void** dst = ptr != nullptr ? ptr : &dummy;
    const rt::Status st = pool.allocate(desc, *id, *dst, outBytes, task);
    if (st.code != rt::Status::Code::Ok) return runtimeError(st, name, task);
    return okStatus(task);
}

// 保证执行器容量 ≥ tokens：容量已够 → 原样复用（不分配、不释放）；
// 不够 → 先按新容量分配三块（任一失败则归还已分配的新块、保留旧缓冲原样返回错误），
// 全部成功后才释放旧缓冲并换新。
HybridStatus ensureExecCapacity(Qwen4expBlockExecutor& ex, std::uint32_t tokens,
                                std::string_view task) {
    if (tokens <= ex.block_tokens) return okStatus(task);
    const std::uint64_t resBytes = static_cast<std::uint64_t>(tokens) * ex.hc_dim * sizeof(float);
    const std::uint64_t logitsBytes =
        static_cast<std::uint64_t>(tokens) * ex.vocab * sizeof(float);
    rt::BufferId newA = 0, newB = 0, newL = 0;
    void* pA = nullptr;
    void* pB = nullptr;
    void* pL = nullptr;
    HybridStatus st = allocExecBuffer(*ex.pool, resBytes, &newA, &pA, "block.res_a", task);
    if (!st.ok()) return st;
    st = allocExecBuffer(*ex.pool, resBytes, &newB, &pB, "block.res_b", task);
    if (!st.ok()) {
        ex.pool->release(newA, "j04.scheduler");
        return st;
    }
    st = allocExecBuffer(*ex.pool, logitsBytes, &newL, &pL, "block.logits", task);
    if (!st.ok()) {
        ex.pool->release(newA, "j04.scheduler");
        ex.pool->release(newB, "j04.scheduler");
        return st;
    }
    if (ex.resA != 0) ex.pool->release(ex.resA, "j04.scheduler");
    if (ex.resB != 0) ex.pool->release(ex.resB, "j04.scheduler");
    if (ex.logits != 0) ex.pool->release(ex.logits, "j04.scheduler");
    ex.resA = newA;
    ex.resAP = pA;
    ex.resB = newB;
    ex.resBP = pB;
    ex.logits = newL;
    ex.logitsP = pL;
    ex.block_tokens = tokens;
    ex.res_bytes = resBytes;
    ex.logits_bytes = logitsBytes;
    ex.pool_allocs += 3;
    return okStatus(task);
}

}  // namespace

HybridStatus qwen4exp_block_executor_create(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                            std::uint32_t block_tokens,
                                            Qwen4expBlockExecutor** out,
                                            std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    *out = nullptr;
    if (block_tokens == 0) return invalidArg("block_tokens", "block_tokens 必须 >= 1", task);
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (g.vocab <= 0 || g.hc_dim <= 0) return invalidArg("plan", "plan 几何非法", task);
    auto ex = std::make_unique<Qwen4expBlockExecutor>();
    ex->pool = &pool;
    ex->vocab = static_cast<std::uint32_t>(g.vocab);
    ex->hc_dim = static_cast<std::uint32_t>(g.hc_dim);
    HybridStatus st = ensureExecCapacity(*ex, block_tokens, task);
    if (!st.ok()) return st;
    *out = ex.release();
    return okStatus(task);
}

void qwen4exp_block_executor_release(rt::BufferPool& pool, Qwen4expBlockExecutor** exec) {
    if (exec == nullptr || *exec == nullptr) return;
    Qwen4expBlockExecutor* ex = *exec;
    if (ex->resA != 0) pool.release(ex->resA, "j04.scheduler");
    if (ex->resB != 0) pool.release(ex->resB, "j04.scheduler");
    if (ex->logits != 0) pool.release(ex->logits, "j04.scheduler");
    delete ex;
    *exec = nullptr;
}

HybridStatus qwen4exp_block_executor_stats(const Qwen4expBlockExecutor& exec,
                                           Qwen4expBlockExecutorStats* out,
                                           std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    out->block_tokens = exec.block_tokens;
    out->res_bytes = exec.res_bytes;
    out->logits_bytes = exec.logits_bytes;
    out->pool_allocs = exec.pool_allocs;
    out->blocks_run = exec.blocks_run;
    out->last_tokens = exec.last_tokens;
    return okStatus(task);
}

rt::BufferId qwen4exp_block_executor_logits_id(const Qwen4expBlockExecutor& exec) {
    return exec.logits;
}

const float* qwen4exp_block_executor_logits_host(const Qwen4expBlockExecutor& exec) {
    return static_cast<const float*>(exec.logitsP);
}

HybridStatus qwen4exp_run_block(rt::PipelineCache& cache, rt::QueueSet& queues,
                                rt::BufferPool& pool, const Qwen4expPlan& plan,
                                const Qwen4expWeights& weights, Qwen4expBlockExecutor& exec,
                                Qwen4expSession& session, Qwen4expBlockKind kind,
                                const std::int32_t* token_ids, std::uint32_t tokens,
                                std::string_view task) {
    if (exec.pool != &pool) return invalidArg("exec", "块执行器与 BufferPool 不匹配", task);
    if (token_ids == nullptr) return invalidArg("token_ids", "token_ids 不能为空", task);
    if (tokens == 0) return invalidArg("tokens", "tokens 必须 >= 1", task);
    switch (kind) {
        case Qwen4expBlockKind::PrefillChunk:
        case Qwen4expBlockKind::DecodeStep:
        case Qwen4expBlockKind::SpecVerify:
            break;
        default:
            return invalidArg("kind", "块类型非法", task);
    }
    if (kind == Qwen4expBlockKind::DecodeStep && tokens != 1u) {
        return invalidArg("tokens", "DecodeStep 块必须 tokens == 1", task);
    }
    {
        const Qwen4expHparams& hp = plan.hparams();
        const Geom g = geomFromHparams(hp);
        if (static_cast<std::uint32_t>(g.vocab) != exec.vocab ||
            static_cast<std::uint32_t>(g.hc_dim) != exec.hc_dim) {
            return invalidArg("exec", "块执行器与 plan 几何不匹配（vocab/hc_dim）", task);
        }
        if (session.max_ctx == 0) return invalidArg("session", "会话未 open", task);
        if (static_cast<std::uint64_t>(session.position) + tokens > session.max_ctx) {
            return capacity("position", "position + tokens 超过 max_ctx", task);
        }
    }
    HybridStatus st = ensureExecCapacity(exec, tokens, task);
    if (!st.ok()) return st;
    st = appendCore(cache, queues, pool, plan, weights, session, token_ids, tokens, exec.logits,
                    exec.resA, exec.resAP, exec.resB, task, exec.resBP);
    if (!st.ok()) return st;
    ++exec.blocks_run;
    exec.last_tokens = tokens;
    return okStatus(task);
}

HybridStatus generate_qwen4exp(rt::PipelineCache& cache, rt::QueueSet& queues,
                               rt::BufferPool& pool, const Qwen4expPlan& plan,
                               const Qwen4expWeights& weights, Qwen4expSession& session,
                               const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                               std::int32_t eos_id, std::uint32_t max_tokens,
                               bool collect_logits, Qwen4expGenerateResult& out,
                               const std::function<bool()>& should_cancel,
                               std::string_view task) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (prompt_ids == nullptr || prompt_tokens == 0) {
        return invalidArg("prompt", "prompt 不能为空", task);
    }
    if (session.position != 0) {
        return invalidArg("session", "generate 需要新会话（position==0）", task);
    }
    out = Qwen4expGenerateResult{};
    out.prompt_tokens = prompt_tokens;
    out.prompt_ids.assign(prompt_ids, prompt_ids + prompt_tokens);
    out.step_logits.clear();
    const std::int64_t qreq = rt::qprof::nextRequestId();
    const std::int64_t qArrival = rt::qprof::enabled() ? rt::qprof::nowNs() : 0;
    std::int64_t qPrefillNs = 0, qDecodeNs = 0;
    if (rt::qprof::enabled()) rt::qprof::noteRequestArrival(qreq, "generate");
    auto qEnd = [&](const char* reason, std::uint64_t tokens) {
        if (!rt::qprof::enabled()) return;
        rt::qprof::noteRequestEnd(qreq, reason, tokens, rt::qprof::nowNs() - qArrival, qPrefillNs,
                                  qDecodeNs, 0);
    };

    // J04a：开关 QWEN4EXP_SCHEDULER=1 → 同一个请求交给调度器（单 job、块步骤驱动）；
    // 默认关 → 下面的直通循环一行未变（关态等价）。
    bool schedulerOn = false;
    {
        HybridStatus envSt = qwen4exp_scheduler_enabled(&schedulerOn, task);
        if (!envSt.ok()) return envSt;
    }
    if (schedulerOn) {
        Qwen4expScheduler sched(cache, queues, pool, plan, weights);
        Qwen4expSchedJobId job = 0;
        HybridStatus st = sched.submit(session, prompt_ids, prompt_tokens, eos_id, max_tokens,
                                       collect_logits, &job, should_cancel, 1u, task);
        if (!st.ok()) return st;
        sched.setProfileReq(job, qreq);
        st = sched.run(task);
        const Qwen4expGenerateResult* res = sched.job_result(job);
        const HybridStatus* jst = sched.job_status(job);
        if (res != nullptr) out = *res;
        HybridStatus finalSt = okStatus(task);
        if (jst != nullptr && !jst->ok()) {
            finalSt = *jst;
        } else if (!st.ok()) {
            finalSt = st;
        }
        qEnd(finalSt.ok() ? out.finish_reason.c_str() : "error", out.tokens.size());
        sched.prune(job);
        return finalSt;
    }

    Scratch sc(pool);
    // append 的 logits 输出是 [T, vocab]：多 token prompt 的 prefill 需要
    // prompt_tokens*vocab 的缓冲（取最后一行的 logits）；后续单 token 追加复用首行。
    rt::BufferId logitsBuf = 0;
    void* logitsP = nullptr;
    HybridStatus st = sc.alloc(
        floatsBytes(static_cast<std::uint64_t>(g.vocab) * prompt_tokens), "gen.logits", task,
        &logitsBuf, &logitsP);
    if (!st.ok()) return st;
    // H03 ⑤：不收集 logits 时输出头走融合 argmax（只需 token id，不写/不读 logits）。
    const bool fuseOut = h03_enabled(H03Switch::OutArgmax) && !collect_logits &&
                         (weights.output_dtype == WeightDtype::Q8_0 ||
                          weights.output_dtype == WeightDtype::F32);
    rt::BufferId argmaxBuf = 0;
    std::int32_t* argmaxP = nullptr;
    if (fuseOut) {
        void* argmaxPtr = nullptr;
        st = sc.alloc(sizeof(std::int32_t), "gen.argmax", task, &argmaxBuf, &argmaxPtr);
        if (!st.ok()) return st;
        argmaxP = static_cast<std::int32_t*>(argmaxPtr);
        *argmaxP = 0;
    }
    const bool prefillFused = fuseOut && prompt_tokens == 1;

    // prompt prefill（T = prompt_tokens）：logits 取最后一个位置
    {
        RT_PROFILE_SCOPE("gen.prefill");
        const std::int64_t t0 = rt::qprof::enabled() ? rt::qprof::nowNs() : 0;
        st = appendImpl(cache, queues, pool, plan, weights, session, prompt_ids, prompt_tokens,
                        logitsBuf, prefillFused ? argmaxP : nullptr, task, Qwen4expLayerExport{},
                        nullptr);
        if (rt::qprof::enabled()) {
            qPrefillNs = rt::qprof::nowNs() - t0;
            rt::qprof::notePrefill(qreq, prompt_tokens, qPrefillNs, prompt_tokens, "cold");
        }
    }
    if (!st.ok()) {
        qEnd("error", 0);
        return st;
    }

    auto argmaxRow = [&](const float* row) -> std::int32_t {
        std::int32_t best = 0;
        float bestV = row[0];
        for (std::uint32_t i = 1; i < static_cast<std::uint32_t>(g.vocab); ++i) {
            if (row[i] > bestV) {
                bestV = row[i];
                best = static_cast<std::int32_t>(i);
            }
        }
        return best;
    };

    std::uint32_t generated = 0;
    std::int64_t qPrevConfirm = rt::qprof::enabled() ? rt::qprof::nowNs() : 0;
    std::int64_t qLastStepNs = 0;
    while (generated < max_tokens) {
        if (should_cancel && should_cancel()) {
            out.cancelled = true;
            out.finish_reason = "cancelled";
            break;
        }
        const float* row =
            generated == 0
                ? static_cast<const float*>(logitsP) +
                      static_cast<std::size_t>(prompt_tokens - 1) * g.vocab
                : static_cast<const float*>(logitsP);
        if (collect_logits) {
            out.step_logits.emplace_back(row, row + g.vocab);
        }
        std::int32_t tok = 0;
        const bool stepFused = (generated == 0) ? prefillFused : fuseOut;
        if (stepFused) {
            RT_PROFILE_SCOPE("gen.argmax_fused");
            tok = *argmaxP;
        } else {
            RT_PROFILE_SCOPE("gen.argmax_cpu");
            tok = argmaxRow(row);
        }
        if (tok == eos_id) {
            out.finish_reason = "eos";
            break;
        }
        out.tokens.push_back(tok);
        ++generated;
        if (rt::qprof::enabled()) {
            const std::int64_t now = rt::qprof::nowNs();
            if (generated > 1) {
                rt::qprof::noteDecode(qreq, generated - 1, qLastStepNs, now - qPrevConfirm, 1);
            }
            qPrevConfirm = now;
        }
        if (generated >= max_tokens) {
            out.finish_reason = "length";
            break;
        }
        // 追加刚生成的 token，等下步 logits
        const std::int32_t one = tok;
        {
            RT_PROFILE_SCOPE("gen.decode_step");
            const std::int64_t t0 = rt::qprof::enabled() ? rt::qprof::nowNs() : 0;
            st = appendImpl(cache, queues, pool, plan, weights, session, &one, 1, logitsBuf,
                            fuseOut ? argmaxP : nullptr, task, Qwen4expLayerExport{}, nullptr);
            if (rt::qprof::enabled()) {
                qLastStepNs = rt::qprof::nowNs() - t0;
                qDecodeNs += qLastStepNs;
            }
        }
        if (!st.ok()) {
            qEnd("error", out.tokens.size());
            return st;
        }
    }
    qEnd(out.finish_reason.empty() ? "length" : out.finish_reason.c_str(), out.tokens.size());
    return okStatus(task);
}



// ---------------------------------------------------------------------------
// G10 replay 辅助：会话 fork / 检查点 / 提交回滚（设计 §4.3、§10.2-⑫）
// merge-J：J 侧的 paged fork/commit/布局检查保留；main 侧的 H03 rope 缓存失效 + I04 nextn 透传并入。
// ---------------------------------------------------------------------------

namespace {

// 两个会话的缓冲布局是否一致（同 plan/max_ctx 下 open 的分配顺序与字节数相同；
// clear_ranges 逐项对应同一组状态缓冲：KV/indexer/SSM conv+state/PLE 历史）。
bool sessionLayoutMatches(const Qwen4expSession& a, const Qwen4expSession& b) {
    if (a.max_ctx != b.max_ctx || a.n_layer != b.n_layer) return false;
    if (a.paged != b.paged || a.page_tokens != b.page_tokens) return false;
    if (a.kv_page_bytes != b.kv_page_bytes || a.idx_page_bytes != b.idx_page_bytes) return false;
    if (a.clear_ranges.size() != b.clear_ranges.size()) return false;
    for (std::size_t i = 0; i < a.clear_ranges.size(); ++i) {
        if (a.clear_ranges[i].bytes != b.clear_ranges[i].bytes) return false;
        if (a.clear_ranges[i].ptr == nullptr || b.clear_ranges[i].ptr == nullptr) return false;
    }
    return true;
}

// 全量状态缓冲逐字节拷贝（Shared 存储 CPU 可见；各函数返回前已等待在途命令）。
void copySessionBuffers(const Qwen4expSession& src, Qwen4expSession& dst) {
    for (std::size_t i = 0; i < src.clear_ranges.size(); ++i) {
        std::memcpy(dst.clear_ranges[i].ptr, src.clear_ranges[i].ptr,
                    static_cast<std::size_t>(src.clear_ranges[i].bytes));
    }
}

}  // namespace

HybridStatus fork_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const Qwen4expSession& src, Qwen4expSession& dst,
                                   std::string_view task) {
    (void)pool;
    if (src.max_ctx == 0 || src.n_layer != plan.layer_count()) {
        return invalidArg("src", "源会话未 open 或与 plan 不匹配", task);
    }
    if (dst.max_ctx == 0 || dst.n_layer != src.n_layer) {
        return invalidArg("dst", "目标会话未 open 或与源会话不匹配", task);
    }
    if (src.paged != dst.paged || src.page_tokens != dst.page_tokens) {
        return invalidArg("dst",
                          "目标会话的分页布局与源会话不一致（paged/page_tokens 不同；"
                          "QWEN4EXP_PAGED / QWEN4EXP_PAGE_TOKENS 应在进程启动时设定）",
                          task);
    }
    if (!sessionLayoutMatches(src, dst)) {
        return invalidArg("dst", "目标会话缓冲布局与源会话不一致（max_ctx/plan 不同）", task);
    }
    if (src.h03_pooled_rope.size() != dst.h03_pooled_rope.size() ||
        src.h03_pooled_rope_blocks.size() != dst.h03_pooled_rope_blocks.size()) {
        return invalidArg("dst", "H03 rope 缓存布局与源会话不一致", task);
    }
    if (src.txn.mask != 0 || dst.txn.mask != 0) {
        return invalidArg("txn", "会话有活动分支（先 accept/discard 再 fork/commit）", task);
    }
    copySessionBuffers(src, dst);
    if (src.paged) {
        // J01：分页会话的 fork 共享页引用（refs +1，不拷贝页内容）——写方在写入
        // 共享页前做 COW（writablePage），只读方看到的页内容不被修改。页表按值复制
        // shared_ptr（dst 原有页在此释放）。
        dst.kv_pages = src.kv_pages;
        dst.idx_pages = src.idx_pages;
    }
    dst.position = src.position;
    dst.tokens_seen = src.tokens_seen;
    dst.ssm_conv_cur = src.ssm_conv_cur;
    dst.ssm_state_cur = src.ssm_state_cur;
    dst.ple_hist_cur = src.ple_hist_cur;
    // H03 rope cache 不随 fork/commit 拷贝（不在 clear_ranges 里）：已缓存块数清零 →
    // 目标会话下一次 append 从块 0 重算（见 invalidateRopeCache 的语义说明）。
    std::fill(dst.h03_pooled_rope_blocks.begin(), dst.h03_pooled_rope_blocks.end(), 0);
    return okStatus(task);
}

HybridStatus commit_qwen4exp_session(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     const Qwen4expWeights& weights, Qwen4expSession& session,
                                     const Qwen4expSession& checkpoint, std::uint32_t target,
                                     std::uint32_t* out_replayed_steps, rt::BufferId next_logits,
                                     std::string_view task, const Qwen4expNextnHook* nextn) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (out_replayed_steps != nullptr) *out_replayed_steps = 0;
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    if (checkpoint.max_ctx == 0 || checkpoint.n_layer != session.n_layer) {
        return invalidArg("checkpoint", "检查点未 open 或与 session 不匹配", task);
    }
    if (checkpoint.paged != session.paged || checkpoint.page_tokens != session.page_tokens) {
        return invalidArg("checkpoint",
                          "检查点与 session 的分页布局不一致（paged/page_tokens 不同；"
                          "QWEN4EXP_PAGED / QWEN4EXP_PAGE_TOKENS 应在进程启动时设定）",
                          task);
    }
    if (!sessionLayoutMatches(checkpoint, session)) {
        return invalidArg("checkpoint", "检查点缓冲布局与 session 不一致", task);
    }
    if (target < checkpoint.position) {
        return invalidArg("target", "target 不能早于 checkpoint.position", task);
    }
    if (target > session.position) {
        return invalidArg("target", "target 超过 session.position", task);
    }
    if (session.tokens_seen.size() != session.position) {
        return invalidArg("session", "tokens_seen 与 position 不一致", task);
    }
    // 重放来源：session 尚未被 checkpoint 覆盖前的 tokens_seen 前缀。
    const std::vector<std::int32_t> replayTokens(
        session.tokens_seen.begin() + static_cast<std::ptrdiff_t>(checkpoint.position),
        session.tokens_seen.begin() + static_cast<std::ptrdiff_t>(target));

    // 1) 按 checkpoint 恢复全量状态（position/tokens_seen/cur 指针）。
    HybridStatus st = fork_qwen4exp_session(pool, plan, checkpoint, session, task);
    if (!st.ok()) return st;

    // 2) 滚动重算：逐 token 重放（T=1 append 重建 KV/indexer/SSM state/conv/PLE 历史）。
    Scratch sc(pool);
    rt::BufferId scratchLogits = 0;
    void* scratchP = nullptr;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(g.vocab)), "commit.logits", task,
                  &scratchLogits, &scratchP);
    if (!st.ok()) return st;
    for (std::size_t i = 0; i < replayTokens.size(); ++i) {
        const bool last = (i + 1 == replayTokens.size());
        const rt::BufferId dst = (last && next_logits != 0) ? next_logits : scratchLogits;
        const std::int32_t one = replayTokens[i];
        st = append_qwen4exp_session(cache, queues, pool, plan, weights, session, &one, 1, dst,
                                     task, Qwen4expLayerExport{}, nextn);
        if (!st.ok()) return st;
    }

    // 3) 丢弃 target 之后的 token：append 已把 position 推进到 target，
    //    tokens_seen 也恰好是 checkpoint 前缀 + 重放段 = [0, target)。
    if (session.position != target) {
        return invalidArg("session", "重放后 position 与 target 不一致", task);
    }
    session.tokens_seen.resize(target);
    if (out_replayed_steps != nullptr) {
        *out_replayed_steps = static_cast<std::uint32_t>(replayTokens.size());
    }
    return okStatus(task);
}

// ---------------------------------------------------------------------------
// I01 transaction：逐状态类型临时分支（branch / accept / discard）
// ---------------------------------------------------------------------------
// 策略（每状态类型）：
//   Kv / Indexer  —— 按位置 COW：分支不拷贝状态缓冲，只记分支点 position 与
//                    分支期间写到的最高位置（append 成功时更新 high_water）；
//                    引擎只写位置 [pos, pos+T) 的行，前缀 [0, pos) 不被改写；
//                    discard 把 [分支点, high_water) 行清零（回到「位置 ≥ position
//                    的行恒为 0」的未分支不变式）。快照内存 = 0。
//   Ssm           —— 分支时把每个 SSM/PLE 层的活跃状态缓冲（cur 指向的那一个）
//                    拷进一块连续快照缓冲（只存一份）；discard 时把快照同时写回
//                    两块 ping-pong 缓冲并恢复 cur 指针——不变式：discard 后两块
//                    ping-pong 缓冲均等于分支时刻活跃缓冲，cur=分支时刻活跃。
//                    快照内存 = n_ssm层 × [n_v_heads, head_dim, head_dim] f32
//                    （60 MiB @ 主模型；discard 多一次同量 memcpy）。
//   Conv          —— 同 Ssm：快照 SSM conv 历史 + PLE conv 历史的活跃缓冲（一份），
//                    discard 把快照同时写回两块 ping-pong 缓冲并恢复
//                    ssm_conv_cur / ple_hist_cur（不变式同 Ssm）。
//   Sample        —— 不存快照：discard 时 position 回到分支点、tokens_seen
//                    截断到分支点（便宜状态，O(1) 重算/截断）。

namespace {


// 清零位置 [posBegin, posEnd) 的行：每行 sliceDim 个 float，每个 slice 连续
// maxCtx 行（KV：slice = part * n_kv_head + head；indexer：单 slice）。
void zeroPositionRows(void* base, std::uint32_t nSlices, std::uint32_t maxCtx,
                      std::uint32_t sliceDim, std::uint32_t posBegin, std::uint32_t posEnd) {
    if (base == nullptr || posEnd <= posBegin) return;
    const std::uint64_t rowBytes = static_cast<std::uint64_t>(sliceDim) * sizeof(float);
    const std::uint64_t bytes = static_cast<std::uint64_t>(posEnd - posBegin) * rowBytes;
    auto* p = static_cast<std::uint8_t*>(base);
    for (std::uint32_t s = 0; s < nSlices; ++s) {
        const std::uint64_t off = (static_cast<std::uint64_t>(s) * maxCtx + posBegin) * rowBytes;
        std::memset(p + off, 0, static_cast<std::size_t>(bytes));
    }
}

// J01：分页会话按位置清零 KV/indexer 行 [posBegin, posEnd)。共享页先写时复制
// （只读共享页不被修改）；缺页跳过（未分配页的行恒为 0）。
HybridStatus zeroPagedPositionRows(rt::BufferPool& pool, Qwen4expSession& session,
                                   std::vector<Qwen4expPagePtr>& table, std::uint64_t pageBytes,
                                   std::uint32_t nSlices, std::uint32_t sliceDim,
                                   std::uint32_t posBegin, std::uint32_t posEnd,
                                   std::string_view task) {
    if (posEnd <= posBegin) return okStatus(task);
    const std::uint32_t P = session.page_tokens;
    const std::uint32_t firstPage = posBegin / P;
    const std::uint32_t lastPage = (posEnd - 1) / P;
    const std::uint64_t rowBytes = static_cast<std::uint64_t>(sliceDim) * sizeof(float);
    for (std::uint32_t pg = firstPage; pg <= lastPage; ++pg) {
        Qwen4expPagePtr& slot = table[pg];
        if (!slot) continue;
        HybridStatus st = writablePage(pool, slot, pageBytes, task);
        if (!st.ok()) return st;
        const std::uint32_t pageStart = pg * P;
        const std::uint32_t lo = (posBegin > pageStart ? posBegin : pageStart) - pageStart;
        const std::uint32_t hi = (posEnd < pageStart + P ? posEnd : pageStart + P) - pageStart;
        auto* base = static_cast<std::uint8_t*>(slot->cpu);
        const std::uint64_t bytes = static_cast<std::uint64_t>(hi - lo) * rowBytes;
        for (std::uint32_t sl = 0; sl < nSlices; ++sl) {
            const std::uint64_t off = (static_cast<std::uint64_t>(sl) * P + lo) * rowBytes;
            std::memset(base + off, 0, static_cast<std::size_t>(bytes));
        }
    }
    return okStatus(task);
}

// J01：discard(Kv|Indexer) 在 paged 会话上的联合 COW——同一页号的 KV 页与 indexer
// 页「同生死」：区间内任一表该页被共享（refs>1）→ 两张表同页号一起 COW 成本会话
// 私有；任一侧缺页 → 另一侧也补一块清零页（缺页语义=全零行）。只读共享方逐位不变；
// 之后清零只写本会话私有页。
HybridStatus pairPagedPagesForDiscard(rt::BufferPool& pool, Qwen4expSession& session,
                                      std::size_t li, std::uint32_t pageFirst,
                                      std::uint32_t pageLast, std::string_view task) {
    const std::size_t n = std::min(session.kv_pages[li].size(), session.idx_pages[li].size());
    for (std::uint32_t pg = pageFirst; pg <= pageLast && pg < n; ++pg) {
        Qwen4expPagePtr& sk = session.kv_pages[li][pg];
        Qwen4expPagePtr& si = session.idx_pages[li][pg];
        if (!sk && !si) continue;  // 未分配页：两表都视为全零，无需配对
        const bool shared = (sk && sk.use_count() > 1) || (si && si.use_count() > 1);
        if (!sk || !si || shared) {
            HybridStatus st = writablePage(pool, sk, session.kv_page_bytes, task);
            if (!st.ok()) return st;
            st = writablePage(pool, si, session.idx_page_bytes, task);
            if (!st.ok()) return st;
        }
    }
    return okStatus(task);
}

HybridStatus allocTxnSnap(rt::BufferPool& pool, std::uint64_t bytes, const char* name,
                          rt::BufferId* id, void** ptr, std::string_view task) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, *id, *ptr, outBytes, task);
    if (st.code != rt::Status::Code::Ok) {
        *id = 0;
        *ptr = nullptr;
        return runtimeError(st, name, task);
    }
    return okStatus(task);
}

void releaseSnap(rt::BufferPool& pool, rt::BufferId* id, void** ptr, std::uint64_t* bytes) {
    if (*id != 0) pool.release(*id, "i01.txn");
    *id = 0;
    *ptr = nullptr;
    *bytes = 0;
}

// H03 ④ rope cache 在 I01 事务下的语义（I-fix 写死）：它是可按块重算的派生加速缓存，
// 不参与任何快照（不登记 clear_ranges；逐状态快照/清零只覆盖逐层固定布局）。
// branch / accept / discard 后一律作废（已缓存块数清零）→ 下一次 append 从块 0 重算
// （缓存不保证跨分支一致性，恢复后首趟重算）；数值与无缓存路径逐位一致
// （缓存命中 vs 重算逐位同一口径）。clear / fork / commit 同样以「清零块数」作废。
void invalidateRopeCache(Qwen4expSession& session) {
    std::fill(session.h03_pooled_rope_blocks.begin(), session.h03_pooled_rope_blocks.end(), 0);
}

}  // namespace

// J02 prefix 挂接：把 collectLayerStateViews 的布局解析暴露给前缀模块（检查点快照
// 捕获/恢复与全状态对拍）。既有路径不调用；这里是前缀模块与会话状态布局的唯一边界。
HybridStatus qwen4exp_session_state_views(const Qwen4expSession& session, const Qwen4expPlan& plan,
                                          std::vector<Qwen4expStateLayerView>* out,
                                          std::string_view task) {
    if (out == nullptr) return invalidArg("out", "out 不能为空", task);
    out->clear();
    std::vector<LayerStateView> views;
    if (!collectLayerStateViews(session, plan, views)) {
        return invalidArg("session", "会话状态缓冲布局与 plan 不匹配", task);
    }
    out->resize(views.size());
    for (std::size_t li = 0; li < views.size(); ++li) {
        const LayerStateView& v = views[li];
        Qwen4expStateLayerView& d = (*out)[li];
        const Qwen4expLayerKind kind = plan.layer_kind(static_cast<int>(li));
        d.attn = (kind == Qwen4expLayerKind::Attn);
        d.ple = (kind == Qwen4expLayerKind::Ple);
        d.kv = v.kv;
        d.kv_bytes = v.kvBytes;
        d.idx = v.idx;
        d.idx_bytes = v.idxBytes;
        d.conv[0] = v.convA;
        d.conv[1] = v.convB;
        d.conv_bytes = v.convBytes;
        d.ssm[0] = v.stateA;
        d.ssm[1] = v.stateB;
        d.ssm_bytes = v.stateBytes;
        d.ple_hist[0] = v.histA;
        d.ple_hist[1] = v.histB;
        d.ple_hist_bytes = v.histBytes;
    }
    return okStatus(task);
}

HybridStatus branch_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     Qwen4expSession& session, std::uint32_t branch_mask,
                                     std::string_view task) {
    const std::uint32_t unknown = branch_mask & ~kQwen4expStateAll;
    if (unknown != 0) {
        return invalidArg("branch_mask", "未知状态类型位: " + std::to_string(unknown), task);
    }
    if (branch_mask == 0) return okStatus(task);  // 默认 0：现行为零变化
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    if (session.tokens_seen.size() != session.position) {
        return invalidArg("session", "tokens_seen 与 position 不一致", task);
    }
    auto& tx = session.txn;
    if ((tx.mask & branch_mask) != 0) {
        return invalidArg("branch_mask", "选中状态类型已在活动分支中（先 accept/discard）", task);
    }
    std::vector<LayerStateView> views;
    if (!collectLayerStateViews(session, plan, views)) {
        return invalidArg("session", "会话状态缓冲布局与 plan 不匹配", task);
    }
    const std::size_t nl = views.size();

    // 1) 先分配快照缓冲（失败不修改 txn，也不改任何状态）。
    rt::BufferId ssmId = 0;
    void* ssmPtr = nullptr;
    std::uint64_t ssmBytes = 0;
    rt::BufferId convId = 0;
    void* convPtr = nullptr;
    std::uint64_t convBytes = 0;
    if (branch_mask & kQwen4expStateSsm) {
        for (const auto& v : views) ssmBytes += v.stateBytes;
        if (ssmBytes > 0) {
            const HybridStatus st = allocTxnSnap(pool, ssmBytes, "txn.ssm_snap", &ssmId, &ssmPtr,
                                                 task);
            if (!st.ok()) return st;
        }
    }
    if (branch_mask & kQwen4expStateConv) {
        for (const auto& v : views) convBytes += v.convBytes + v.histBytes;
        if (convBytes > 0) {
            const HybridStatus st = allocTxnSnap(pool, convBytes, "txn.conv_snap", &convId,
                                                 &convPtr, task);
            if (!st.ok()) {
                if (ssmId != 0) pool.release(ssmId, "i01.txn");
                return st;
            }
        }
    }

    // 2) 记分支点 / 拷贝快照（只读状态缓冲）。
    const std::uint32_t pos = session.position;
    if (branch_mask & kQwen4expStateKv) {
        tx.branch_pos[0] = pos;
        tx.kv_high_water = pos;
    }
    if (branch_mask & kQwen4expStateIndexer) {
        tx.branch_pos[3] = pos;
        tx.idx_high_water = pos;
    }
    if (branch_mask & kQwen4expStateSample) tx.branch_pos[4] = pos;
    if (branch_mask & kQwen4expStateSsm) {
        std::uint64_t off = 0;
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.stateBytes == 0) continue;
            const bool cur = session.ssm_state_cur[li] != 0;
            const void* src = cur ? v.stateB : v.stateA;
            std::memcpy(static_cast<std::uint8_t*>(ssmPtr) + off, src,
                        static_cast<std::size_t>(v.stateBytes));
            off += v.stateBytes;
        }
        tx.ssm_snap = ssmId;
        tx.ssm_snap_ptr = ssmPtr;
        tx.ssm_snap_bytes = ssmBytes;
        tx.ssm_snap_cur = session.ssm_state_cur;
    }
    if (branch_mask & kQwen4expStateConv) {
        std::uint64_t off = 0;
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.convBytes == 0) continue;
            const bool cur = session.ssm_conv_cur[li] != 0;
            const void* src = cur ? v.convB : v.convA;
            std::memcpy(static_cast<std::uint8_t*>(convPtr) + off, src,
                        static_cast<std::size_t>(v.convBytes));
            off += v.convBytes;
        }
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.histBytes == 0) continue;
            const bool cur = session.ple_hist_cur[li] != 0;
            const void* src = cur ? v.histB : v.histA;
            std::memcpy(static_cast<std::uint8_t*>(convPtr) + off, src,
                        static_cast<std::size_t>(v.histBytes));
            off += v.histBytes;
        }
        tx.conv_snap = convId;
        tx.conv_snap_ptr = convPtr;
        tx.conv_snap_bytes = convBytes;
        tx.conv_snap_ssm_cur = session.ssm_conv_cur;
        tx.conv_snap_ple_cur = session.ple_hist_cur;
    }
    // H03 rope cache：分支即作废（不快照、不参与逐状态恢复；见 invalidateRopeCache）。
    invalidateRopeCache(session);
    tx.mask |= branch_mask;
    return okStatus(task);
}

HybridStatus accept_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                     Qwen4expSession& session, std::uint32_t mask,
                                     std::string_view task) {
    const std::uint32_t unknown = mask & ~kQwen4expStateAll;
    if (unknown != 0) {
        return invalidArg("mask", "未知状态类型位: " + std::to_string(unknown), task);
    }
    if (mask == 0) return okStatus(task);
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    auto& tx = session.txn;
    if ((tx.mask & mask) != mask) {
        return invalidArg("mask", "选中的状态类型不在活动分支中", task);
    }
    if (mask & kQwen4expStateSsm) {
        releaseSnap(pool, &tx.ssm_snap, &tx.ssm_snap_ptr, &tx.ssm_snap_bytes);
        tx.ssm_snap_cur.clear();
    }
    if (mask & kQwen4expStateConv) {
        releaseSnap(pool, &tx.conv_snap, &tx.conv_snap_ptr, &tx.conv_snap_bytes);
        tx.conv_snap_ssm_cur.clear();
        tx.conv_snap_ple_cur.clear();
    }
    // H03 rope cache：accept 后作废 → 下一次 append 首趟重算（见 invalidateRopeCache）。
    invalidateRopeCache(session);
    // J01：accept 后同样把 high_water 收回到分支点（非活动状态不残留跨分支区间）。
    if (mask & kQwen4expStateKv) tx.kv_high_water = tx.branch_pos[0];
    if (mask & kQwen4expStateIndexer) tx.idx_high_water = tx.branch_pos[3];    tx.mask &= ~mask;
    return okStatus(task);
}

HybridStatus discard_qwen4exp_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                      Qwen4expSession& session, std::uint32_t mask,
                                      std::string_view task) {
    const std::uint32_t unknown = mask & ~kQwen4expStateAll;
    if (unknown != 0) {
        return invalidArg("mask", "未知状态类型位: " + std::to_string(unknown), task);
    }
    if (mask == 0) return okStatus(task);
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    auto& tx = session.txn;
    if ((tx.mask & mask) != mask) {
        return invalidArg("mask", "选中的状态类型不在活动分支中", task);
    }
    const Geom g = geomFromHparams(plan.hparams());
    std::vector<LayerStateView> views;
    if (!collectLayerStateViews(session, plan, views)) {
        return invalidArg("session", "会话状态缓冲布局与 plan 不匹配", task);
    }
    const std::size_t nl = views.size();
    if (mask & kQwen4expStateSample) {
        const std::uint32_t p = tx.branch_pos[4];
        if (session.position < p || session.tokens_seen.size() < p) {
            return invalidArg("sample", "状态长度早于分支点，无法取消", task);
        }
    }
    // 0) J01：paged 会话且同时 discard Kv+Indexer 时，区间涉及页号先做联合 COW
    //    （两表同页号一起私有化/补齐零页；只读共享方逐位不变），再进入清零。
    if (session.paged && (mask & kQwen4expStateKv) && (mask & kQwen4expStateIndexer)) {
        const std::uint32_t P = session.page_tokens;
        const std::uint32_t pK = tx.branch_pos[0];
        const std::uint32_t hwK = tx.kv_high_water;
        const std::uint32_t pI = tx.branch_pos[3];
        const std::uint32_t hwI = tx.idx_high_water;
        const bool hasK = hwK > pK;
        const bool hasI = hwI > pI;
        if (hasK || hasI) {
            const std::uint32_t first =
                std::min(hasK ? pK : pI, hasI ? pI : pK) / P;
            const std::uint32_t last =
                (std::max(hasK ? hwK : pI, hasI ? hwI : pK) - 1) / P;
            for (std::size_t li = 0; li < nl; ++li) {
                if (session.kv_pages[li].empty()) continue;
                HybridStatus pst = pairPagedPagesForDiscard(pool, session, li, first, last, task);
                if (!pst.ok()) return pst;
            }
        }
    }
    // 1) KV / indexer：按位置 COW —— 清零分支期间写过的行（前缀不改）。
    if (mask & kQwen4expStateKv) {
        const std::uint32_t p = tx.branch_pos[0];
        const std::uint32_t hw = tx.kv_high_water;
        if (session.paged) {
            for (std::size_t li = 0; li < nl; ++li) {
                if (session.kv_pages[li].empty()) continue;
                HybridStatus zst = zeroPagedPositionRows(
                    pool, session, session.kv_pages[li], session.kv_page_bytes,
                    static_cast<std::uint32_t>(2 * g.n_kv_head),
                    static_cast<std::uint32_t>(g.head_dim), p, hw, task);
                if (!zst.ok()) return zst;
            }
        } else {
            for (std::size_t li = 0; li < nl; ++li) {
                if (views[li].kvBytes == 0) continue;
                zeroPositionRows(views[li].kv, static_cast<std::uint32_t>(2 * g.n_kv_head),
                                 session.max_ctx, static_cast<std::uint32_t>(g.head_dim), p, hw);
            }
        }
    }
    if (mask & kQwen4expStateIndexer) {
        const std::uint32_t p = tx.branch_pos[3];
        const std::uint32_t hw = tx.idx_high_water;
        if (session.paged) {
            for (std::size_t li = 0; li < nl; ++li) {
                if (session.idx_pages[li].empty()) continue;
                HybridStatus zst = zeroPagedPositionRows(
                    pool, session, session.idx_pages[li], session.idx_page_bytes, 1,
                    static_cast<std::uint32_t>(g.idx_dim), p, hw, task);
                if (!zst.ok()) return zst;
            }
        } else {
            for (std::size_t li = 0; li < nl; ++li) {
                if (views[li].idxBytes == 0) continue;
                zeroPositionRows(views[li].idx, 1, session.max_ctx,
                                 static_cast<std::uint32_t>(g.idx_dim), p, hw);
            }
        }
    }
    // 2) SSM state：把分支时刻活跃缓冲的快照同时写回两块 ping-pong 缓冲，并恢复
    //    cur 指针。不变式：discard 后两块 ping-pong 缓冲均等于分支时刻活跃缓冲；
    //    cur = 分支时刻活跃（非活跃缓冲不再残留推进后的值）。
    if (mask & kQwen4expStateSsm) {
        std::uint64_t off = 0;
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.stateBytes == 0) continue;
            const bool cur = tx.ssm_snap_cur[li] != 0;
            void* dstLive = cur ? v.stateB : v.stateA;
            void* dstOther = cur ? v.stateA : v.stateB;
            if (tx.ssm_snap_ptr != nullptr) {
                const auto* src = static_cast<const std::uint8_t*>(tx.ssm_snap_ptr) + off;
                std::memcpy(dstLive, src, static_cast<std::size_t>(v.stateBytes));
                std::memcpy(dstOther, src, static_cast<std::size_t>(v.stateBytes));
            }
            off += v.stateBytes;
        }
        session.ssm_state_cur = tx.ssm_snap_cur;
        releaseSnap(pool, &tx.ssm_snap, &tx.ssm_snap_ptr, &tx.ssm_snap_bytes);
        tx.ssm_snap_cur.clear();
    }
    // 3) conv 历史：把快照同时写回 SSM conv 与 PLE conv 历史的两块 ping-pong 缓冲，
    //    并恢复 cur 指针（不变式同 SSM state）。
    if (mask & kQwen4expStateConv) {
        std::uint64_t off = 0;
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.convBytes == 0) continue;
            const bool cur = tx.conv_snap_ssm_cur[li] != 0;
            void* dstLive = cur ? v.convB : v.convA;
            void* dstOther = cur ? v.convA : v.convB;
            if (tx.conv_snap_ptr != nullptr) {
                const auto* src = static_cast<const std::uint8_t*>(tx.conv_snap_ptr) + off;
                std::memcpy(dstLive, src, static_cast<std::size_t>(v.convBytes));
                std::memcpy(dstOther, src, static_cast<std::size_t>(v.convBytes));
            }
            off += v.convBytes;
        }
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.histBytes == 0) continue;
            const bool cur = tx.conv_snap_ple_cur[li] != 0;
            void* dstLive = cur ? v.histB : v.histA;
            void* dstOther = cur ? v.histA : v.histB;
            if (tx.conv_snap_ptr != nullptr) {
                const auto* src = static_cast<const std::uint8_t*>(tx.conv_snap_ptr) + off;
                std::memcpy(dstLive, src, static_cast<std::size_t>(v.histBytes));
                std::memcpy(dstOther, src, static_cast<std::size_t>(v.histBytes));
            }
            off += v.histBytes;
        }
        session.ssm_conv_cur = tx.conv_snap_ssm_cur;
        session.ple_hist_cur = tx.conv_snap_ple_cur;
        releaseSnap(pool, &tx.conv_snap, &tx.conv_snap_ptr, &tx.conv_snap_bytes);
        tx.conv_snap_ssm_cur.clear();
        tx.conv_snap_ple_cur.clear();
    }
    // 4) 采样/贪心状态：position 回分支点、tokens_seen 截断。
    if (mask & kQwen4expStateSample) {
        const std::uint32_t p = tx.branch_pos[4];
        session.position = p;
        session.tokens_seen.resize(p);
    }
    // H03 rope cache：discard 后作废 → 下一次 append 从块 0 重算（见 invalidateRopeCache）。
    invalidateRopeCache(session);
    // 5) J01：discard 后清 txn 记账——high_water 回到各自分支点（区间为空），
    //    不残留跨分支的 [branch_pos, high_water)；下次 branch 会重新置位。
    if (mask & kQwen4expStateKv) tx.kv_high_water = tx.branch_pos[0];
    if (mask & kQwen4expStateIndexer) tx.idx_high_water = tx.branch_pos[3];    tx.mask &= ~mask;
    return okStatus(task);
}


// ---------------------------------------------------------------------------
// I07 截断式接受：状态重放 + truncate_qwen4exp_session
// ---------------------------------------------------------------------------
namespace {

// SSM 层「只更新状态」重放：从当前（已恢复为分支点 p 的）conv 历史与 SSM state 出发，用
// 捕获的层输入 cur [m, hc_dim] 把前 m 个 token 的 conv 历史 + 递推状态推进到 p+m。
// 不跑 norm_gated / ssm_out 投影（不写残差流、不算 logits）——只做状态更新段：
// gdn_input_project → gdn_conv_step → gdn_prepare_qkv → gdn_recurrent_step × m。
// 结果与「直接推进 m 步」逐位一致：递推每步把新状态写进另一块 ping-pong 缓冲（旧状态保留），
// 所以 m 步后两块缓冲 = (S_m, S_{m−1}) 且 cur 指向 S_m——与 m 次 T=1 推进相同；conv 历史
// 同理用 tokens=m 与 tokens=m−1 两次 gdn_conv_step 分别写活跃/非活跃缓冲（历史内容只取决于
// 最近 (kernel−1) 个输入，两次调用的输出分别等于推进 m 步与 m−1 步后的历史）。
// doConv / doRecurrent：m<k 截断时两者都要；m==k（全对，批量 append 的 SSM 递推状态已
// 与直接推进 k 步逐位一致）只需 doConv=true/doRecurrent=false 修正 conv 历史的 ping-pong
// 布局（批量 conv 只翻转一次 cur，k 次 T=1 翻转 k 次）。
static HybridStatus replaySsmState(rt::PipelineCache& cache, rt::QueueSet& queues,
                                   rt::BufferPool& pool, const Geom& g,
                                   const Qwen4expLayerWeights& lw, Qwen4expSession& session,
                                   int il, rt::BufferId cur, std::uint32_t m, bool doConv,
                                   bool doRecurrent, std::string_view task) {
    if (m == 0) return okStatus(task);
    const std::size_t li = static_cast<std::size_t>(il);
    Scratch sc(pool);
    GdnDims dims;
    dims.n_embd = static_cast<std::uint32_t>(g.n_embd);
    dims.n_k_heads = static_cast<std::uint32_t>(g.ssm_k_heads);
    dims.n_v_heads = static_cast<std::uint32_t>(g.ssm_v_heads);
    dims.head_dim = static_cast<std::uint32_t>(g.ssm_head_dim);
    dims.tokens = m;
    GdnInputProjectOutputs proj;
    GdnStatus gs = gdn_input_project(cache, queues, pool, cur, lw.attn_qkv_gate, lw.qkv_dtype,
                                     lw.ssm_beta_alpha, lw.beta_alpha_dtype, lw.ssm_dt.data(),
                                     lw.ssm_a.data(), dims, proj, task);
    if (!gs.ok()) return fromGdn(gs, task);
    sc.adopt(proj.qkv);
    sc.adopt(proj.z);
    sc.adopt(proj.beta);
    sc.adopt(proj.gate);

    // 1) conv 历史（状态更新；conv_out 只为给 prepare_qkv 用）。
    const std::uint32_t convDim0 = static_cast<std::uint32_t>(g.conv_dim);
    const std::uint32_t kernel0 = static_cast<std::uint32_t>(g.ssm_conv_kernel);
    const std::uint64_t convStateBytes0 =
        static_cast<std::uint64_t>(kernel0 - 1) * convDim0 * sizeof(float);
    rt::BufferId convOut = 0;
    void* convOutPtr = nullptr;
    HybridStatus st = okStatus(task);
    if (doConv) {
    const bool convCur = session.ssm_conv_cur[li] != 0;  // 已恢复为分支点 p 的 cur
    const rt::BufferId convSnap = convCur ? session.ssm_conv_b[li] : session.ssm_conv_a[li];
    const std::uint32_t convDim = convDim0;
    const std::uint32_t kernel = kernel0;
    const std::uint64_t convStateBytes = convStateBytes0;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(m) * convDim),
                               "i07.conv_out", task, &convOut, &convOutPtr);
    if (!st.ok()) return st;
    rt::BufferId convScratch = 0;
    st = sc.alloc(convStateBytes, "i07.conv_state", task, &convScratch, nullptr);
    if (!st.ok()) return st;
    // convBase = 分支点快照的只读副本：m 为偶数时活跃缓冲就是快照缓冲本身，第一次写回会
    // 覆盖快照，第二次（m−1 步）必须从副本读。
    rt::BufferId convBase = 0;
    st = sc.alloc(convStateBytes, "i07.conv_base", task, &convBase, nullptr);
    if (!st.ok()) return st;
    {
        const rt::Status cs =
            rt::moe_copy_bytes(cache, queues, convSnap, convBase, 0, 0, convStateBytes, task);
        if (cs.code != rt::Status::Code::Ok) {
            // 在途（Timeout/Cancelled）时不归还 sc 的缓冲（照 runSsmBlock 主路径口径）。
            sc.finishError(statusInFlight(runtimeError(cs, "i07.conv_base", task)));
            return runtimeError(cs, "i07.conv_base", task);
        }
    }
    auto convStepTo = [&](std::uint32_t tokens, rt::BufferId dst, const char* what) -> HybridStatus {
        gs = gdn_conv_step(cache, queues, proj.qkv, convBase, lw.ssm_conv1d, convOut, convScratch,
                           convDim, kernel, tokens, task);
        if (!gs.ok()) {
            sc.finishError(statusInFlight(fromGdn(gs, task)));
            return fromGdn(gs, task);
        }
        const rt::Status cs =
            rt::moe_copy_bytes(cache, queues, convScratch, dst, 0, 0, convStateBytes, task);
        if (cs.code != rt::Status::Code::Ok) {
            sc.finishError(statusInFlight(runtimeError(cs, what, task)));
            return runtimeError(cs, what, task);
        }
        return okStatus(task);
    };
    const bool actCur = convCur ^ ((m & 1u) != 0);
    st = convStepTo(m, actCur ? session.ssm_conv_b[li] : session.ssm_conv_a[li], "i07.conv_act");
    if (!st.ok()) return st;
    if (m >= 2) {
        const bool inactCur = convCur ^ (((m - 1u) & 1u) != 0);
        st = convStepTo(m - 1, inactCur ? session.ssm_conv_b[li] : session.ssm_conv_a[li],
                        "i07.conv_inact");
        if (!st.ok()) return st;
    }
    session.ssm_conv_cur[li] = actCur ? 1 : 0;
    }
    if (!doRecurrent) return okStatus(task);

    // 2) q/k/v 准备（CPU：L2 归一 + q/k 周期重复到 v 头）。
    const std::uint64_t vHd = static_cast<std::uint64_t>(g.ssm_v_heads) * g.ssm_head_dim;
    std::vector<float> qAll(static_cast<std::size_t>(m * vHd));
    std::vector<float> kAll(static_cast<std::size_t>(m * vHd));
    std::vector<float> vAll(static_cast<std::size_t>(m * vHd));
    gs = gdn_prepare_qkv(static_cast<const float*>(convOutPtr), dims, g.eps, qAll.data(),
                         kAll.data(), vAll.data(), task);
    if (!gs.ok()) {
        sc.finishError(statusInFlight(fromGdn(gs, task)));
        return fromGdn(gs, task);
    }

    // 3) 逐 token AR 递推（state 双缓冲；两块均已恢复为分支点状态，cur = 分支点 cur）。
    rt::BufferId qb = 0, kb = 0, vb = 0, gateB = 0, betaB = 0, outB = 0;
    void *qp = nullptr, *kp = nullptr, *vp = nullptr, *gp = nullptr, *bp = nullptr, *op = nullptr;
    st = sc.alloc(floatsBytes(vHd), "i07.q", task, &qb, &qp);
    if (!st.ok()) return st;
    st = sc.alloc(floatsBytes(vHd), "i07.k", task, &kb, &kp);
    if (!st.ok()) return st;
    st = sc.alloc(floatsBytes(vHd), "i07.v", task, &vb, &vp);
    if (!st.ok()) return st;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(g.ssm_v_heads)), "i07.gate", task, &gateB,
                  &gp);
    if (!st.ok()) return st;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(g.ssm_v_heads)), "i07.beta", task, &betaB,
                  &bp);
    if (!st.ok()) return st;
    st = sc.alloc(floatsBytes(vHd), "i07.out", task, &outB, &op);
    if (!st.ok()) return st;
    bool stateCur = session.ssm_state_cur[li] != 0;
    rt::BufferId stateIn = stateCur ? session.ssm_state_b[li] : session.ssm_state_a[li];
    rt::BufferId stateNext = stateCur ? session.ssm_state_a[li] : session.ssm_state_b[li];
    for (std::uint32_t t = 0; t < m; ++t) {
        std::memcpy(qp, qAll.data() + static_cast<std::size_t>(t * vHd), vHd * sizeof(float));
        std::memcpy(kp, kAll.data() + static_cast<std::size_t>(t * vHd), vHd * sizeof(float));
        std::memcpy(vp, vAll.data() + static_cast<std::size_t>(t * vHd), vHd * sizeof(float));
        std::memcpy(gp, proj.gate_host + static_cast<std::size_t>(t) * g.ssm_v_heads,
                    static_cast<std::size_t>(g.ssm_v_heads) * sizeof(float));
        std::memcpy(bp, proj.beta_host + static_cast<std::size_t>(t) * g.ssm_v_heads,
                    static_cast<std::size_t>(g.ssm_v_heads) * sizeof(float));
        GdnDims one = dims;
        one.tokens = 1;
        gs = gdn_recurrent_step(cache, queues, qb, kb, vb, gateB, betaB, stateIn, outB, stateNext,
                                one, task);
        if (!gs.ok()) {
            sc.finishError(statusInFlight(fromGdn(gs, task)));
            return fromGdn(gs, task);
        }
        std::swap(stateIn, stateNext);
    }
    session.ssm_state_cur[li] = (stateIn == session.ssm_state_b[li]) ? 1 : 0;
    return okStatus(task);
}

// PLE 层「只更新状态」重放：从分支点快照（已写回两块 ping-pong 缓冲）出发，用捕获的层输入
// cur [m, hc_dim] 与已确认 token（session.tokens_seen[p..p+m)）重放 PLE 历史更新 m 步。
// 活跃历史 = 推进 m 步后的历史（写 buffer(c0^(m&1))），非活跃 = 推进 m−1 步后的历史（m≥2 时
// 再算一次 m−1 步写入 buffer(c0^((m−1)&1))；m==1 时非活跃就是快照 = 推进 0 步，无需再算）。
static HybridStatus replayPleState(rt::PipelineCache& cache, rt::QueueSet& queues,
                                   rt::BufferPool& pool, const Qwen4expPlan& plan,
                                   const Qwen4expWeights& weights, Qwen4expSession& session,
                                   int il, rt::BufferId cur, std::uint32_t m,
                                   std::uint32_t pos_start, std::string_view task) {
    if (m == 0) return okStatus(task);
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    const std::size_t li = static_cast<std::size_t>(il);
    const bool c0 = session.ple_hist_cur[li] != 0;  // 已恢复为分支点 p 的 cur
    const rt::BufferId snapBuf = c0 ? session.ple_hist_b[li] : session.ple_hist_a[li];
    const std::uint32_t histLen = static_cast<std::uint32_t>((g.ple_kernel - 1) * g.ple_ngram);
    const std::uint64_t histBytes =
        static_cast<std::uint64_t>(histLen) * g.hc_dim * sizeof(float);
    Scratch sc(pool);
    rt::BufferId histScratch = 0;
    HybridStatus st = sc.alloc(histBytes, "i07.ple_hist", task, &histScratch, nullptr);
    if (!st.ok()) return st;
    rt::BufferId out = 0;
    st = sc.alloc(floatsBytes(static_cast<std::uint64_t>(m) * g.hc_dim), "i07.ple_out", task, &out,
                  nullptr);
    if (!st.ok()) return st;
    // histBase = 分支点快照的只读副本（m 偶数时活跃缓冲就是快照缓冲，第一次写回会覆盖它）。
    rt::BufferId histBase = 0;
    st = sc.alloc(histBytes, "i07.ple_hist_base", task, &histBase, nullptr);
    if (!st.ok()) return st;
    {
        const rt::Status cs =
            rt::moe_copy_bytes(cache, queues, snapBuf, histBase, 0, 0, histBytes, task);
        if (cs.code != rt::Status::Code::Ok) {
            // 在途（Timeout/Cancelled）时不归还 sc 的缓冲（照 runPleBlock 主路径口径）。
            sc.finishError(statusInFlight(runtimeError(cs, "i07.ple_hist_base", task)));
            return runtimeError(cs, "i07.ple_hist_base", task);
        }
    }
    const std::int32_t* tok = session.tokens_seen.data() + pos_start;
    auto copyHist = [&](rt::BufferId dst) -> HybridStatus {
        const rt::Status cs =
            rt::moe_copy_bytes(cache, queues, histScratch, dst, 0, 0, histBytes, task);
        if (cs.code != rt::Status::Code::Ok) {
            sc.finishError(statusInFlight(runtimeError(cs, "i07.ple_hist", task)));
            return runtimeError(cs, "i07.ple_hist", task);
        }
        return okStatus(task);
    };
    const bool actCur = c0 ^ ((m & 1u) != 0);
    st = pleStateUpdate(cache, queues, pool, plan, weights, session, il, cur, tok, m, pos_start,
                        histBase, histScratch, out, task);
    if (!st.ok()) {
        sc.finishError(statusInFlight(st));
        return st;
    }
    st = copyHist(actCur ? session.ple_hist_b[li] : session.ple_hist_a[li]);
    if (!st.ok()) return st;
    if (m >= 2) {
        const bool inactCur = c0 ^ (((m - 1u) & 1u) != 0);
        st = pleStateUpdate(cache, queues, pool, plan, weights, session, il, cur, tok, m - 1,
                            pos_start, histBase, histScratch, out, task);
        if (!st.ok()) {
            sc.finishError(statusInFlight(st));
            return st;
        }
        st = copyHist(inactCur ? session.ple_hist_b[li] : session.ple_hist_a[li]);
        if (!st.ok()) return st;
    }
    session.ple_hist_cur[li] = actCur ? 1 : 0;
    return okStatus(task);
}

}  // namespace

Qwen4expAcceptMode qwen4exp_accept_mode_from_env() {
    const char* v = std::getenv("QWEN4EXP_ACCEPT_MODE");
    if (v != nullptr && std::strcmp(v, "truncate") == 0) return Qwen4expAcceptMode::Truncate;
    return Qwen4expAcceptMode::Replay;
}

HybridStatus truncate_qwen4exp_session(rt::PipelineCache& cache, rt::QueueSet& queues,
                                       rt::BufferPool& pool, const Qwen4expPlan& plan,
                                       const Qwen4expWeights& weights, Qwen4expSession& session,
                                       std::uint32_t target, const Qwen4expAcceptCapture& capture,
                                       std::string_view task) {
    const Qwen4expHparams& hp = plan.hparams();
    const Geom g = geomFromHparams(hp);
    if (session.max_ctx == 0 || session.n_layer != plan.layer_count()) {
        // 会话与 plan 不匹配也要释放可能残留的分支快照（失败出口一律不泄漏）。
        auto& badTx = session.txn;
        releaseSnap(pool, &badTx.ssm_snap, &badTx.ssm_snap_ptr, &badTx.ssm_snap_bytes);
        badTx.ssm_snap_cur.clear();
        releaseSnap(pool, &badTx.conv_snap, &badTx.conv_snap_ptr, &badTx.conv_snap_bytes);
        badTx.conv_snap_ssm_cur.clear();
        badTx.conv_snap_ple_cur.clear();
        badTx.mask &= ~kQwen4expStateAll;
        return invalidArg("session", "会话未 open 或与 plan 不匹配", task);
    }
    auto& tx = session.txn;
    // 失败出口统一释放分支快照（照 accept(All) 的释放口径）：截断失败后会话状态未定义，
    // 分支作废——不保留可回退的分支点，也不泄漏 ssm_snap / conv_snap（失败路径不再有
    // 悬空的快照句柄；下次 branch 不会覆盖旧快照指针）。所有失败 return 都经 fail(...)。
    auto fail = [&](HybridStatus st) -> HybridStatus {
        releaseSnap(pool, &tx.ssm_snap, &tx.ssm_snap_ptr, &tx.ssm_snap_bytes);
        tx.ssm_snap_cur.clear();
        releaseSnap(pool, &tx.conv_snap, &tx.conv_snap_ptr, &tx.conv_snap_bytes);
        tx.conv_snap_ssm_cur.clear();
        tx.conv_snap_ple_cur.clear();
        tx.mask &= ~kQwen4expStateAll;
        return st;
    };
    if (tx.mask != kQwen4expStateAll) {
        return fail(invalidArg("txn", "截断式接受要求 branch(All) 的活动分支", task));
    }
    const std::uint32_t p = tx.branch_pos[4];
    if (tx.branch_pos[0] != p || tx.branch_pos[3] != p) {
        return fail(invalidArg("txn", "分支点不一致（需 branch(All)）", task));
    }
    if (session.position < p) return fail(invalidArg("position", "position 早于分支点", task));
    if (target < p || target > session.position) {
        return fail(invalidArg("target", "target 必须在 [分支点, position] 内", task));
    }
    const std::uint32_t k = session.position - p;
    if (capture.tokens != k) {
        return fail(invalidArg("capture", "capture.tokens 与批量大小不一致", task));
    }
    if (session.tokens_seen.size() != session.position) {
        return fail(invalidArg("session", "tokens_seen 与 position 不一致", task));
    }
    std::vector<LayerStateView> views;
    if (!collectLayerStateViews(session, plan, views)) {
        return fail(invalidArg("session", "会话状态缓冲布局与 plan 不匹配", task));
    }
    const std::size_t nl = views.size();
    const std::uint32_t m = target - p;
    const std::uint32_t end = session.position;  // p + k
    // 分支快照恢复（SSM state / conv 历史 / PLE 历史；两块 ping-pong 均写回快照并恢复 cur
    // ——复用 I01 discard 的恢复口径）。restoreSsm=false 时只恢复 conv/PLE（m==k 全对：
    // 批量 append 的 SSM 递推状态已与直接推进 k 步逐位一致，不恢复也不重放）。
    auto restoreConvPle = [&]() {
        std::uint64_t off = 0;
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.convBytes == 0) continue;
            const bool cur = tx.conv_snap_ssm_cur[li] != 0;
            void* dstLive = cur ? v.convB : v.convA;
            void* dstOther = cur ? v.convA : v.convB;
            if (tx.conv_snap_ptr != nullptr) {
                const auto* src = static_cast<const std::uint8_t*>(tx.conv_snap_ptr) + off;
                std::memcpy(dstLive, src, static_cast<std::size_t>(v.convBytes));
                std::memcpy(dstOther, src, static_cast<std::size_t>(v.convBytes));
            }
            off += v.convBytes;
        }
        for (std::size_t li = 0; li < nl; ++li) {
            const auto& v = views[li];
            if (v.histBytes == 0) continue;
            const bool cur = tx.conv_snap_ple_cur[li] != 0;
            void* dstLive = cur ? v.histB : v.histA;
            void* dstOther = cur ? v.histA : v.histB;
            if (tx.conv_snap_ptr != nullptr) {
                const auto* src = static_cast<const std::uint8_t*>(tx.conv_snap_ptr) + off;
                std::memcpy(dstLive, src, static_cast<std::size_t>(v.histBytes));
                std::memcpy(dstOther, src, static_cast<std::size_t>(v.histBytes));
            }
            off += v.histBytes;
        }
        session.ssm_conv_cur = tx.conv_snap_ssm_cur;
        session.ple_hist_cur = tx.conv_snap_ple_cur;
    };
    auto replaySequential = [&](std::uint32_t steps, bool doSsmRecurrent) -> HybridStatus {
        if (capture.layer_bufs == nullptr) {
            return invalidArg("capture", "缺少层输入捕获（layer_bufs）", task);
        }
        for (int il = 0; il < plan.layer_count(); ++il) {
            const Qwen4expLayerKind kind = plan.layer_kind(il);
            if (kind == Qwen4expLayerKind::Attn) continue;
            if (capture.layer_bufs[il] == 0) {
                return invalidArg("capture", "缺少层输入捕获（层 " + std::to_string(il) + "）",
                                  task);
            }
            const Qwen4expLayerWeights& lw = weights.layers[static_cast<std::size_t>(il)];
            // PLE 层同样有 SSM 子块（recurrent 层）：先按捕获的 cur 重放 SSM 子块状态段，再
            // 按捕获的层输入重放 PLE 历史（两者互相独立：SSM 子块读 cur，PLE 历史读 hcIn）。
            {
                const HybridStatus st = replaySsmState(cache, queues, pool, g, lw, session, il,
                                                       capture.layer_bufs[il], steps, true,
                                                       doSsmRecurrent, task);
                if (!st.ok()) return st;
            }
            if (kind == Qwen4expLayerKind::Ple) {
                if (capture.ple_in_bufs == nullptr || capture.ple_in_bufs[il] == 0) {
                    return invalidArg("capture", "缺少 PLE 层输入捕获（层 " + std::to_string(il) + "）",
                                      task);
                }
                const HybridStatus st = replayPleState(cache, queues, pool, plan, weights,
                                                       session, il, capture.ple_in_bufs[il], steps,
                                                       p, task);
                if (!st.ok()) return st;
            }
        }
        return okStatus(task);
    };
    if (m == k) {
        // 全对：SSM 递推状态 / KV / indexer 已与「直接推进 k 步」逐位一致（批量 T=k 的
        // 逐 token AR 循环翻转 k 次）；只有 conv 历史 / PLE 历史的 ping-pong 布局是「一次
        // 调用翻转一次」——恢复快照后按 k 步重放 conv/PLE 状态段，使其与 k 次 T=1 逐位一致。
        // 例外 k==1：批量只有 1 个 token → conv/PLE 只翻转一次 = 直接推进 1 步的布局
        // （活跃 = 推进 1 步后、非活跃 = 快照 = 推进 0 步后），无需修正（省 ~0.3 s/轮）。
        if (k > 1) {
            restoreConvPle();
            const HybridStatus rs = replaySequential(k, false);
            if (!rs.ok()) return fail(rs);
        }
    } else {
        // 1) KV / indexer：COW 部分丢弃——清零 [target, end) 行，保留已接受的 [p, target) 行。
        for (std::size_t li = 0; li < nl; ++li) {
            if (views[li].kvBytes != 0) {
                zeroPositionRows(views[li].kv, static_cast<std::uint32_t>(2 * g.n_kv_head),
                                 session.max_ctx, static_cast<std::uint32_t>(g.head_dim), target,
                                 end);
            }
            if (views[li].idxBytes != 0) {
                zeroPositionRows(views[li].idx, 1, session.max_ctx,
                                 static_cast<std::uint32_t>(g.idx_dim), target, end);
            }
        }
        // 2) 顺序状态恢复分支点快照（SSM state / conv 历史 / PLE 历史；两块 ping-pong 均写回
        //    快照并恢复 cur——复用 I01 discard 的恢复口径）。
        {
            std::uint64_t off = 0;
            for (std::size_t li = 0; li < nl; ++li) {
                const auto& v = views[li];
                if (v.stateBytes == 0) continue;
                const bool cur = tx.ssm_snap_cur[li] != 0;
                void* dstLive = cur ? v.stateB : v.stateA;
                void* dstOther = cur ? v.stateA : v.stateB;
                if (tx.ssm_snap_ptr != nullptr) {
                    const auto* src = static_cast<const std::uint8_t*>(tx.ssm_snap_ptr) + off;
                    std::memcpy(dstLive, src, static_cast<std::size_t>(v.stateBytes));
                    std::memcpy(dstOther, src, static_cast<std::size_t>(v.stateBytes));
                }
                off += v.stateBytes;
            }
            session.ssm_state_cur = tx.ssm_snap_cur;
        }
        restoreConvPle();
        if (m == 0) {
            // 全错（截断到分支点）：把非活跃 ping-pong 缓冲恢复成批量前的样子（= 直接推进 0 步
            // 的状态），使终态与「直接推进 0 步」逐位一致（含非活跃缓冲）。
            if (capture.inactive_bufs == nullptr) {
                return fail(invalidArg("capture",
                                       "m==0 截断需要 capture.inactive_bufs（非活跃缓冲快照）",
                                       task));
            }
            for (std::size_t li = 0; li < nl; ++li) {
                const auto& v = views[li];
                const rt::BufferId stOther = session.ssm_state_cur[li] != 0 ? session.ssm_state_a[li]
                                                                            : session.ssm_state_b[li];
                const rt::BufferId cvOther = session.ssm_conv_cur[li] != 0 ? session.ssm_conv_a[li]
                                                                           : session.ssm_conv_b[li];
                if (v.stateBytes != 0) {
                    const rt::BufferId snap = capture.inactive_bufs[li * 3 + 0];
                    if (snap == 0) {
                        return fail(invalidArg("capture", "缺少非活跃 state 快照", task));
                    }
                    const rt::Status cs = rt::moe_copy_bytes(cache, queues, snap, stOther, 0, 0,
                                                             v.stateBytes, task);
                    if (cs.code != rt::Status::Code::Ok) {
                        return fail(runtimeError(cs, "i07.restore_inactive_state", task));
                    }
                }
                if (v.convBytes != 0) {
                    const rt::BufferId snap = capture.inactive_bufs[li * 3 + 1];
                    if (snap == 0) {
                        return fail(invalidArg("capture", "缺少非活跃 conv 快照", task));
                    }
                    const rt::Status cs = rt::moe_copy_bytes(cache, queues, snap, cvOther, 0, 0,
                                                             v.convBytes, task);
                    if (cs.code != rt::Status::Code::Ok) {
                        return fail(runtimeError(cs, "i07.restore_inactive_conv", task));
                    }
                }
                if (v.histBytes != 0) {
                    const rt::BufferId snap = capture.inactive_bufs[li * 3 + 2];
                    if (snap == 0) {
                        return fail(invalidArg("capture", "缺少非活跃 PLE 历史快照", task));
                    }
                    const rt::BufferId phOther = session.ple_hist_cur[li] != 0
                                                     ? session.ple_hist_a[li]
                                                     : session.ple_hist_b[li];
                    const rt::Status cs = rt::moe_copy_bytes(cache, queues, snap, phOther, 0, 0,
                                                             v.histBytes, task);
                    if (cs.code != rt::Status::Code::Ok) {
                        return fail(runtimeError(cs, "i07.restore_inactive_ple", task));
                    }
                }
            }
        } else {
            // 重放 m 个 token 的状态更新段（只跑 SSM/PLE 层的状态更新，不跑 ATTN/MoE/输出头）。
            const HybridStatus rs = replaySequential(m, true);
            if (!rs.ok()) return fail(rs);
        }
    }
    // 3) 释放分支快照（等价 accept(All)）；Sample：position / tokens_seen 截断到 target。
    releaseSnap(pool, &tx.ssm_snap, &tx.ssm_snap_ptr, &tx.ssm_snap_bytes);
    tx.ssm_snap_cur.clear();
    releaseSnap(pool, &tx.conv_snap, &tx.conv_snap_ptr, &tx.conv_snap_bytes);
    tx.conv_snap_ssm_cur.clear();
    tx.conv_snap_ple_cur.clear();
    session.position = target;
    session.tokens_seen.resize(target);
    // H03 rope 缓存：行未变的块 [0, target/ratio) 仍有效（批量写入与截断保留），其余作废待重算。
    for (int il = 0; il < plan.layer_count(); ++il) {
        if (plan.layer_kind(il) != Qwen4expLayerKind::Attn) continue;
        const std::size_t li = static_cast<std::size_t>(il);
        if (li >= session.h03_pooled_rope_blocks.size()) continue;
        const int ratio = (li < g.compress_ratios.size()) ? g.compress_ratios[li] : 0;
        if (ratio <= 0) continue;
        const std::uint32_t valid = target / static_cast<std::uint32_t>(ratio);
        if (session.h03_pooled_rope_blocks[li] > valid) session.h03_pooled_rope_blocks[li] = valid;
    }
    tx.mask &= ~kQwen4expStateAll;
    return okStatus(task);
}


// ---------------------------------------------------------------------------
// VC04：超内存预检 / 来源选择 / 预留记账（engine/qwen4exp_overmem.hpp 实现）
//
// 参考：ws-va02/vc04/vc04_source_selection（Python 候选，逐位对照；不作运行时
// 依赖）。码表对齐 SourceSelectionCode / vc04 README「口径」。
// ---------------------------------------------------------------------------

const char* to_string(OverMemAddrCode code) {
    switch (code) {
        case engine::OverMemAddrCode::HeaderEndNegative:
            return "header_end_negative";
        case engine::OverMemAddrCode::AlignmentNotPositive:
            return "alignment_not_positive";
        case engine::OverMemAddrCode::AlignmentTooLarge:
            return "alignment_too_large";
        case engine::OverMemAddrCode::DataBaseOverFileSize:
            return "data_base_over_filesize";
        case engine::OverMemAddrCode::RelativeOffsetNegative:
            return "relative_offset_negative";
        case engine::OverMemAddrCode::AddressOverflow:
            return "address_overflow";
        case engine::OverMemAddrCode::SegmentEndOverFileSize:
            return "segment_end_over_filesize";
    }
    return "unknown";
}

// 段地址换算（overmem_compute_segment_address / overmem_segment_address_trampoline）
// 批4 起与真实存储读取器同址于 engine/qwen4exp_storage.cpp（单一来源，链接任一处即可）。

namespace {
// 命令行 --overmem-budget 的进程级登记（-1 = 未给；入口在起线程前登记一次）。
std::atomic<long long> g_overmem_cli_budget{-1};
}  // namespace

long long overmem_budget_bytes(const std::string& budget) {
    if (budget.empty()) return -1;
    const long long kMax = std::numeric_limits<long long>::max();
    long long v = 0;
    for (const char c : budget) {
        if (c < '0' || c > '9') return -1;
        const int d = c - '0';
        if (v > (kMax - d) / 10) return kMax;  // 饱和：过大等同不设额外上限
        v = v * 10 + d;
    }
    return v;
}

void overmem_set_cli_budget(long long bytes) {
    g_overmem_cli_budget.store(bytes, std::memory_order_release);
}

long long overmem_cli_budget() {
    return g_overmem_cli_budget.load(std::memory_order_acquire);
}

// ---------------------------------------------------------------------------
// 批1：execute 期会话预算复核 + H06 互斥
// ---------------------------------------------------------------------------

// 守卫口径的限额 L（与准入反算同公式：L = min(M_avail − H, B_cap)）。
OverMemBudgetLimit qwen4exp_overmem_budget_limit() {
    OverMemBudgetLimit out;
    const char* genv = std::getenv("QWEN4EXP_GUARD");
    out.guard_on = (genv != nullptr && genv[0] != '\0' && std::strcmp(genv, "0") != 0 &&
                    std::strcmp(genv, "false") != 0 && std::strcmp(genv, "off") != 0);
    if (!out.guard_on) return out;  // 守卫关：无反算，execute 期也不复核（逐位不变）
    auto guardEnvLL = [](const char* name, long long def) -> long long {
        if (const char* e = std::getenv(name)) {
            if (e[0] == '\0') return def;
            try {
                std::size_t idx = 0;
                const long long v = std::stoll(e, &idx);
                if (idx == std::char_traits<char>::length(e)) return v;
            } catch (...) {
                return def;
            }
        }
        return def;
    };
    const long long mAvail = guardEnvLL("QWEN4EXP_GUARD_M_AVAIL", /*def=*/(1ll << 40));
    const long long hBytes = guardEnvLL("QWEN4EXP_GUARD_H", /*def=*/0);
    const long long envBCap = guardEnvLL("QWEN4EXP_GUARD_B_CAP", /*def=*/(1ll << 40));
    const long long cliBudget = overmem_cli_budget();
    const long long bCap = (cliBudget >= 0 && cliBudget < envBCap) ? cliBudget : envBCap;
    const engine::GuardLimit gl = engine::guardComputeLimit(mAvail, hBytes, bCap, mAvail > 0);
    if (gl.available() && gl.limit > 0) {
        out.limit_valid = true;
        out.limit_bytes = gl.limit;
    }
    return out;
}

// execute 期会话预算复核（未知①）。load 期反算 N 的四分项全置 0 → N 是上界；本函数用
// 真实 W_fix/S_state/T_peak/R_inflight 复核 N，口径与守卫一致（同一纯函数
// guardSolveSlotBudget）：不满足 → 准入拒绝（CapacityExceeded，带 B_min/缺额分项）。
// 会话未带反算预算（overmem 关 / 守卫关回落 top_k / 守卫开但 L 取不到）→ 直接通过
// （逐位不变；load 期已拒绝过 L 取不到的情况，不会走到 execute）。
HybridStatus qwen4exp_session_slot_budget_recheck(const Qwen4expSession& session,
                                                  const Qwen4expSessionBudgetInput& in,
                                                  std::string_view task) {
    if (!session.slot_budget.valid) return okStatus(task);  // 无反算 = 不走复核（逐位不变）
    if (!session.slot_budget.guard_on) return okStatus(task);
    engine::GuardSlotBudgetInput gin;
    gin.has_limit = in.limit_bytes >= 0;
    gin.limit_bytes = in.limit_bytes;
    gin.has_w_fix = true;
    gin.w_fix = in.w_fix;
    gin.has_s_state = true;
    gin.s_state = in.s_state;
    gin.has_t_peak = true;
    gin.t_peak = in.t_peak;
    gin.has_r_inflight = true;
    gin.r_inflight = in.r_inflight;
    gin.has_per_expert_bytes = true;
    gin.per_expert_bytes = session.slot_budget.per_expert_bytes;
    gin.has_top_k = true;
    gin.top_k = session.slot_budget.top_k;
    gin.has_total_aligned_experts_bytes = true;
    gin.total_aligned_experts_bytes = session.slot_budget.total_aligned_experts_bytes;
    const engine::GuardSlotBudgetResult r = engine::guardSolveSlotBudget(gin);
    if (r.code == engine::GuardSlotBudgetCode::Ok &&
        r.n >= static_cast<std::uint64_t>(session.slot_budget.slots)) {
        return okStatus(task);
    }
    std::string sf;
    for (std::size_t i = 0; i < r.shortfall.size(); ++i) {
        if (i) sf += "+";
        sf += std::to_string(r.shortfall[i]);
    }
    HybridStatus st;
    st.code = HybridCode::CapacityExceeded;
    st.stage = "execute";
    st.object = "overmem";
    st.task = std::string(task);
    st.message = "session slot budget recheck failed: load-time N=" +
                 std::to_string(session.slot_budget.slots) + " recheck N=" +
                 std::to_string(r.n) + " (" + std::string(engine::toString(r.code)) +
                 "; W_fix=" + std::to_string(in.w_fix) + " S_state=" +
                 std::to_string(in.s_state) + " T_peak=" + std::to_string(in.t_peak) +
                 " R_inflight=" + std::to_string(in.r_inflight) + " B_min=" +
                 std::to_string(r.b_min) + " shortfall[" + sf + "] limit=" +
                 std::to_string(in.limit_bytes);
    return st;
}

// 批4：execute 期 R_inflight 口径（同步按需读路径计入在途读字节；槽位阶段为 0）。
std::int64_t qwen4exp_overmem_r_inflight(const Qwen4expWeights& weights,
                                         bool slot_pools_available) {
    if (!weights.overmem_storage) return 0;  // overmem 关：逐位不变
    const bool syncPath = rt::vd01SyncReadEnabled() || !slot_pools_available ||
                          weights.slot_segments.empty();
    if (!syncPath) return 0;  // 槽位分派阶段：R_inflight = 0（§6.1）
    return static_cast<std::int64_t>(weights.overmem_storage->rInflightWorstCaseBytes());
}

// H06 grouped 与超内存槽位路径互斥（未知④）：超内存开时 H06 grouped 同开 =
// 不支持的组合（不静默二选一）。返回 true = 冲突；错误码稳定：
// overmem_h06_grouped_conflict。
bool qwen4exp_overmem_h06_conflict(bool overmem_on, std::string* code_out,
                                   std::string* message_out) {
    if (!overmem_on) return false;
    if (!rt::h06GroupEnabled()) return false;
    if (code_out != nullptr) *code_out = "overmem_h06_grouped_conflict";
    if (message_out != nullptr) {
        *message_out = "unsupported combination: H06 grouped (QWEN4EXP_H06_GROUP=1 with H02/H05 "
                       "layout) conflicts with explicit over-memory slot dispatch";
    }
    return true;
}

engine::OverMemParseResult overmem_parse_request(
    const std::vector<std::pair<std::string, std::string>>& kv) {
    // 五入口统一解析（VC04：五入口拒绝样例）。默认全内存 = 完全没带超内存参数；
    // 带了其一而缺另一 = 拒绝；显式非法一律拒绝、不回落默认来源
    // （vc04 README「口径（来源选择）」）。
    engine::OverMemParseResult r;
    auto find = [&](const char* key, std::string* val, bool* present) -> bool {
        for (const auto& e : kv) {
            if (e.first == key) {
                *val = e.second;
                *present = true;
                return true;
            }
        }
        return false;
    };
    std::string modeRaw, budgetRaw, sourceRaw;
    bool modePresent = false, budgetPresent = false, sourcePresent = false;
    find("overmem-mode", &modeRaw, &modePresent);
    find("overmem-budget", &budgetRaw, &budgetPresent);
    find("overmem-source", &sourceRaw, &sourcePresent);

    if (!modePresent && !budgetPresent && !sourcePresent) {
        r.is_overmem = false;  // 默认全内存请求
        r.success = true;
        return r;
    }
    r.is_overmem = true;
    if (!modePresent || modeRaw.empty() || !budgetPresent || budgetRaw.empty()) {
        r.code = "overmem_params_missing";  // 超内存请求必填显式模式和预算
        r.message = "超内存请求必须带显式模式和预算（architecture.md:51）";
        return r;
    }
    // 预算 = 十进制字节（不用 strtoll：与 v1 其它入口同口径手解析，拒绝空/非法）。
    if (budgetRaw.empty()) {
        r.code = "overmem_budget_invalid";
        r.message = "预算为空";
        return r;
    }
    // 预填 request（即使后续校验拒绝也带上 mode/budget，供入口摘要人可读）。
    r.request.mode = modeRaw;
    r.request.budget = budgetRaw;
    r.request.has_source = sourcePresent;
    r.request.source = sourceRaw;
    for (const char c : budgetRaw) {
        if (c < '0' || c > '9') {
            r.code = "overmem_budget_invalid";
            r.message = "预算须为十进制字节";
            return r;
        }
    }
    if (budgetRaw.size() > 1 && budgetRaw[0] == '0') {
        r.code = "overmem_budget_invalid";
        r.message = "预算前导零非法";
        return r;
    }

    if (!sourcePresent) {
        // 省略位置：仅当存在经审定来源时才用它（预检阶段以 has_valid_source
        // 接缝判定；解析层只记 present）。
        r.success = true;
        r.request.has_authorized = false;  // 由预检结合上游判定
        return r;
    }
    r.request.has_authorized = false;
    // 显式来源：空 → EXPLICIT_SOURCE_KIND_MISSING；非 gguf_shard → pack 拒绝 /
    // EXPLICIT_SOURCE_KIND_UNKNOWN；gguf_shard 授权接缝由预检核。
    std::string kind = sourceRaw;
    // trim + 小写（对齐 _kind_from_str 的 strip().lower()）。
    std::size_t b = 0, e = kind.size();
    while (b < e && std::isspace(static_cast<unsigned char>(kind[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(kind[e - 1]))) --e;
    kind = kind.substr(b, e - b);
    for (auto& c : kind) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (kind.empty()) {
        r.code = "explicit_source_kind_missing";
        r.message = "显式来源 kind 为空：拒绝（不回退默认来源）";
        return r;
    }
    if (kind == "pack") {
        r.code = "source_pack_refused";
        r.message = "pack 来源在 v1 无产品（VA01.01/02 双源已核）；需审定地址规则，"
                    "属扩范围，须用户另行批准（VA03.01 0b83b3c2）。唯一来源=GGUF 源分片。";
        return r;
    }
    if (kind != "gguf_shard") {
        r.code = "explicit_source_kind_unknown";
        r.message = "显式来源 kind 不在词表：拒绝（不回退默认来源）";
        return r;
    }
    // kind = gguf_shard：授权接缝（authorized_sources 非空 + 上游判定）由预检核；
    // 解析层只负责「显式合法类别」。
    r.success = true;
    return r;
}

engine::OverMemPrecheckResult overmem_precheck_load(const engine::OverMemPrecheckInput& in) {
    // §3.3 准入的子集，顺序照 §3.3；预算路径容纳（第 2 步，VC03 预算）与缓冲
    // 全部分配成功（第 4 步，加载预留）不在本预检。
    engine::OverMemPrecheckResult r;
    if (in.request == nullptr) {
        r.code = "overmem_request_missing";
        r.message = "预检缺 execute 侧已解析的请求";
        return r;
    }
    // 1. 有路由专家（索引构建的接缝；「索引构建并逐块核对通过」由 VC01 卡落地）。
    if (in.moe_expert_count <= 0) {
        r.code = "no_experts";
        r.message = "计划无路由专家：超内存加载无意义（vc04 验收：注入无专家必拒）";
        return r;
    }
    // 2. 模式非空（参数面已拒空；此处再核 execute 侧传入）。
    if (in.request->mode.empty()) {
        r.code = "overmem_mode_missing";
        r.message = "超内存请求缺显式模式（architecture.md:51）";
        return r;
    }
    // 3. 来源（对齐 select_source 口径）。
    if (!in.request->has_source) {
        if (!in.has_valid_source) {
            r.code = "source_none";
            r.message = "未显式指定来源且无经审定的可读来源：拒绝（不默认）";
            return r;
        }
        r.ok = true;
        return r;
    }
    std::string kind = in.request->source;
    std::size_t b = 0, e = kind.size();
    while (b < e && std::isspace(static_cast<unsigned char>(kind[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(kind[e - 1]))) --e;
    kind = kind.substr(b, e - b);
    for (auto& c : kind) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (kind.empty()) {
        r.code = "explicit_source_kind_missing";
        r.message = "显式来源 kind 为空：拒绝（不回退默认来源）";
        return r;
    }
    if (kind == "pack") {
        r.code = "source_pack_refused";
        r.message = "pack 来源在 v1 无产品：拒绝（待用户扩范围）";
        return r;
    }
    if (kind != "gguf_shard") {
        r.code = "explicit_source_kind_unknown";
        r.message = "显式来源 kind 不在词表：拒绝（不回退默认来源）";
        return r;
    }
    // 显式 gguf_shard：授权接缝（authorized_sources 非空 + 上游判定）通过才采用。
    if (!in.has_valid_source) {
        r.code = "source_not_authorized";
        r.message = "显式 GGUF 源分片来源授权接缝未通过：拒绝（不回退默认来源）";
        return r;
    }
    r.ok = true;
    return r;
}

void overmem_reserve_add(engine::OverMemReservationLedger* ledger, std::uint64_t bytes) {
    if (ledger == nullptr) return;
    ledger->pending_bytes.push_back(bytes);
    ledger->reserved += bytes;
}

bool overmem_reserve_commit(engine::OverMemReservationLedger* ledger, std::size_t count) {
    if (ledger == nullptr) return true;
    if (count > ledger->pending_bytes.size()) return false;
    for (std::size_t i = 0; i < count; ++i) ledger->committed += ledger->pending_bytes[i];
    ledger->pending_bytes.erase(ledger->pending_bytes.begin(),
                                ledger->pending_bytes.begin() + static_cast<std::ptrdiff_t>(count));
    return true;
}

void overmem_reserve_rollback(engine::OverMemReservationLedger* ledger) {
    if (ledger == nullptr) return;
    ledger->pending_bytes.clear();
    ledger->reserved = 0;
}

}  // namespace engine
