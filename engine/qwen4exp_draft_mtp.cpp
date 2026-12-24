// engine/qwen4exp_draft_mtp.cpp —— I04 MTP（nextn）侧车草稿源实现（v1 单位置）。
//
// 公式、位置对齐、私有 KV 生命周期、Q4_0 转换口径与拒收清单见
// engine/qwen4exp_draft_mtp.hpp 文件头。本文件不写任何输出/日志/文件（错误经返回值
// 的 err 串交回调用方）；只用标准库 + engine/runtime 既有入口（gemm_apply / hc_mix /
// grouped_rmsnorm / moe_copy_bytes / run_qwen4exp_layer / open/clear/release session）。
#include "qwen4exp_draft_mtp.hpp"

#include "buffer.hpp"
#include "gemm.hpp"
#include "pipeline.hpp"
#include "q4_1_cpu.hpp"
#include "qwen4exp_hc.hpp"
#include "qwen4exp_kernels_hc.hpp"
#include "qwen4exp_kernels_moe.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace engine {
namespace {

// ---------------------------------------------------------------------------
// fp16 / 量化块辅助
// ---------------------------------------------------------------------------

std::uint16_t f32ToFp16(float f) {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
    const std::int32_t exp = static_cast<std::int32_t>((x >> 23) & 0xFFu) - 127;
    const std::uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) {
        return static_cast<std::uint16_t>(mant != 0 ? 0x7E00u : (sign | 0x7C00u));
    }
    if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (exp >= -14) {
        std::uint32_t h = static_cast<std::uint32_t>(sign) |
                          (static_cast<std::uint32_t>(exp + 15) << 10) | (mant >> 13);
        const std::uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        return static_cast<std::uint16_t>(h);
    }
    if (exp >= -24) {
        const std::uint32_t m = mant | 0x800000u;
        const int shift = (-14 - exp) + 13;
        std::uint32_t h = static_cast<std::uint32_t>(sign) | (m >> shift);
        const std::uint32_t rem = m & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) h++;
        return static_cast<std::uint16_t>(h);
    }
    return sign;
}

float fp16ToF32(std::uint16_t bits) { return rt::q4_1_fp16_to_float(bits); }

// Q4_0 块：18 字节 = d(fp16) + qs[16]；元素 j<16 → (qs[j]&0xF)-8，j>=16 → (qs[j-16]>>4)-8。
void decodeQ40Row(const std::uint8_t* row, std::uint32_t n, float* out) {
    const std::uint32_t nb = n / 32u;
    for (std::uint32_t b = 0; b < nb; ++b) {
        const std::uint8_t* p = row + static_cast<std::size_t>(b) * 18u;
        const float d = fp16ToF32(static_cast<std::uint16_t>(p[0] | (p[1] << 8)));
        const std::uint8_t* qs = p + 2;
        for (std::uint32_t j = 0; j < 16u; ++j) {
            out[b * 32u + j] = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
            out[b * 32u + 16u + j] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
        }
    }
}

// Q4_0 → Q4_1（精确）：value = d0*(q-8) = q*d0 + (-8*d0)。块内 nibble 序一致。
bool convertQ40ToQ41(const std::uint8_t* src, std::uint64_t nbytes, std::vector<std::uint8_t>* dst,
                     std::string* err) {
    if (nbytes % 18u != 0) {
        if (err) *err = "Q4_0 字节数不是 18 的倍数";
        return false;
    }
    const std::uint64_t nb = nbytes / 18u;
    dst->assign(static_cast<std::size_t>(nb * 20u), 0);
    for (std::uint64_t b = 0; b < nb; ++b) {
        const std::uint8_t* s = src + b * 18u;
        std::uint8_t* o = dst->data() + b * 20u;
        const std::uint16_t dbits = static_cast<std::uint16_t>(s[0] | (s[1] << 8));
        const float d = fp16ToF32(dbits);
        const float m = -8.0f * d;
        const std::uint16_t mbits = f32ToFp16(m);
        if (fp16ToF32(mbits) != m) {
            if (err) *err = "Q4_0→Q4_1：-8*d 不能由 fp16 精确表示（d=" + std::to_string(d) + "）";
            return false;
        }
        o[0] = s[0];
        o[1] = s[1];
        o[2] = static_cast<std::uint8_t>(mbits & 0xFFu);
        o[3] = static_cast<std::uint8_t>(mbits >> 8);
        std::memcpy(o + 4, s + 2, 16);
    }
    return true;
}

// Q4_0 → Q4_K（有损；仅 ffn_*_exps）：每 256 元素超块 = 8 个 Q4_0 块。
// 口径见头文件：D = fp16(max|d0|/63)，sc_j = round(|d0_j|/D)∈[1,63]，
// dmin = 8D；d0_j>0 → m_j = sc_j；d0_j<0 → m_j = round(7*sc_j/8)；逐元素
// q = round((v + dmin*m_j)/(D*sc_j)) ∈ [0,15]。
bool convertQ40ToQ4K(const std::uint8_t* src, std::uint64_t n_elems, std::vector<std::uint8_t>* dst,
                     std::string* err) {
    if (n_elems == 0 || n_elems % 256u != 0) {
        if (err) *err = "Q4_0→Q4_K：元素数不是 256 的倍数";
        return false;
    }
    const std::uint64_t nsb = n_elems / 256u;
    dst->assign(static_cast<std::size_t>(nsb * 144u), 0);
    for (std::uint64_t sb = 0; sb < nsb; ++sb) {
        float d0[8];
        int q0[8][32];
        const std::uint8_t* sbase = src + sb * (8u * 18u);
        for (int j = 0; j < 8; ++j) {
            const std::uint8_t* p = sbase + static_cast<std::size_t>(j) * 18u;
            d0[j] = fp16ToF32(static_cast<std::uint16_t>(p[0] | (p[1] << 8)));
            const std::uint8_t* qs = p + 2;
            for (int e = 0; e < 16; ++e) {
                q0[j][e] = static_cast<int>(qs[e] & 0x0Fu);
                q0[j][16 + e] = static_cast<int>(qs[e] >> 4);
            }
        }
        float amax = 0.0f;
        for (int j = 0; j < 8; ++j) amax = std::max(amax, std::fabs(d0[j]));
        std::uint8_t* ob = dst->data() + sb * 144u;
        float D = 0.0f;
        float dmin = 0.0f;
        if (amax > 0.0f) {
            const std::uint16_t dbits = f32ToFp16(amax / 63.0f);
            D = fp16ToF32(dbits);
            ob[0] = static_cast<std::uint8_t>(dbits & 0xFFu);
            ob[1] = static_cast<std::uint8_t>(dbits >> 8);
            const std::uint16_t dmbits = f32ToFp16(8.0f * D);
            dmin = fp16ToF32(dmbits);
            ob[2] = static_cast<std::uint8_t>(dmbits & 0xFFu);
            ob[3] = static_cast<std::uint8_t>(dmbits >> 8);
        }
        int sc[8];
        int mm[8];
        for (int j = 0; j < 8; ++j) {
            const float a = std::fabs(d0[j]);
            int s = 1;
            if (D > 0.0f) {
                long r = std::lround(a / D);
                s = static_cast<int>(std::min<long>(63, std::max<long>(1, r)));
            } else {
                s = 1;
            }
            sc[j] = s;
            if (d0[j] < 0.0f) {
                mm[j] = static_cast<int>(std::min<long>(63, std::max<long>(0, std::lround(7.0 * s / 8.0))));
            } else {
                mm[j] = s;
            }
        }
        // scales / mins 打包（与 runtime gemv_q4k_scale / gemv_q4k_min 互逆）
        for (int j = 0; j < 4; ++j) {
            ob[4 + j] = static_cast<std::uint8_t>((sc[j] & 0x3F) | ((sc[j + 4] >> 4) << 6));
            ob[8 + j] = static_cast<std::uint8_t>((mm[j] & 0x3F) | ((mm[j + 4] >> 4) << 6));
            ob[12 + j] = static_cast<std::uint8_t>((sc[j + 4] & 0x0F) | ((mm[j + 4] & 0x0F) << 4));
        }
        std::uint8_t* qs = ob + 16;
        for (int j = 0; j < 8; ++j) {
            const float step = D * static_cast<float>(sc[j]);
            const float off = dmin * static_cast<float>(mm[j]);
            for (int e = 0; e < 32; ++e) {
                const float t = d0[j] * static_cast<float>(q0[j][e] - 8);
                int q = 0;
                if (step > 0.0f) {
                    const long r = std::lround((t + off) / step);
                    q = static_cast<int>(std::min<long>(15, std::max<long>(0, r)));
                }
                const int idx = j * 32 + e;       // 超块内元素号 0..255
                const int g = idx / 64;           // 64 元素大组
                const int k = idx % 64;
                if (k < 32) {
                    qs[g * 32 + k] = static_cast<std::uint8_t>((qs[g * 32 + k] & 0xF0u) | (q & 0x0F));
                } else {
                    qs[g * 32 + (k - 32)] =
                        static_cast<std::uint8_t>((qs[g * 32 + (k - 32)] & 0x0Fu) | ((q & 0x0F) << 4));
                }
            }
        }
    }
    return true;
}

struct DtypeDef {
    const char* name;
    int type_id;
    std::uint64_t block_elems;
    std::uint64_t block_bytes;
};

bool dtypeById(int type_id, DtypeDef* out) {
    switch (type_id) {
        case 0: *out = {"F32", 0, 1, 4}; return true;
        case 2: *out = {"Q4_0", 2, 32, 18}; return true;
        case 8: *out = {"Q8_0", 8, 32, 34}; return true;
        case 30: *out = {"BF16", 30, 1, 2}; return true;
        default: return false;
    }
}

std::uint64_t nbytesOf(const std::vector<std::uint64_t>& dims, const DtypeDef& d) {
    unsigned __int128 n = 1;
    for (std::uint64_t v : dims) n *= static_cast<unsigned __int128>(v);
    if (n == 0) return 0;
    const unsigned __int128 blocks =
        (n + static_cast<unsigned __int128>(d.block_elems) - 1) /
        static_cast<unsigned __int128>(d.block_elems);
    return static_cast<std::uint64_t>(blocks * static_cast<unsigned __int128>(d.block_bytes));
}

std::uint64_t numel(const std::vector<std::uint64_t>& dims) {
    std::uint64_t n = 1;
    for (std::uint64_t v : dims) n *= v;
    return n;
}

// ---------------------------------------------------------------------------
// GGUF 只读解析（头 + KV + 张量表；不读权重数据）
// ---------------------------------------------------------------------------
class GgufReader {
public:
    explicit GgufReader(const std::string& path) : f_(path, std::ios::binary) {}

    bool ok() const { return static_cast<bool>(f_); }

    bool readBytes(void* dst, std::size_t n) {
        f_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (!f_) return false;
        pos_ += n;
        return true;
    }
    bool skip(std::uint64_t n) {
        if (n > (1ull << 40)) return false;
        f_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        if (!f_) return false;
        pos_ += n;
        return true;
    }
    bool u8(std::uint8_t* v) { return readBytes(v, 1); }
    bool u16(std::uint16_t* v) {
        std::uint8_t b[2];
        if (!readBytes(b, 2)) return false;
        *v = static_cast<std::uint16_t>(b[0] | (b[1] << 8));
        return true;
    }
    bool u32(std::uint32_t* v) {
        std::uint8_t b[4];
        if (!readBytes(b, 4)) return false;
        *v = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8) |
             (static_cast<std::uint32_t>(b[2]) << 16) | (static_cast<std::uint32_t>(b[3]) << 24);
        return true;
    }
    bool u64(std::uint64_t* v) {
        std::uint32_t lo = 0, hi = 0;
        if (!u32(&lo) || !u32(&hi)) return false;
        *v = static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
        return true;
    }
    bool f32(float* v) {
        std::uint32_t b = 0;
        if (!u32(&b)) return false;
        std::memcpy(v, &b, 4);
        return true;
    }
    bool f64(double* v) {
        std::uint64_t b = 0;
        if (!u64(&b)) return false;
        std::memcpy(v, &b, 8);
        return true;
    }
    bool str(std::string* v) {
        std::uint64_t n = 0;
        if (!u64(&n) || n > (1ull << 26)) return false;
        v->resize(static_cast<std::size_t>(n));
        if (n > 0 && !readBytes(v->data(), static_cast<std::size_t>(n))) return false;
        return true;
    }
    bool skipValue(std::uint32_t type) {
        switch (type) {
            case 0: case 1: case 7: return skip(1);
            case 2: case 3: return skip(2);
            case 4: case 5: case 6: return skip(4);
            case 10: case 11: case 12: return skip(8);
            case 8: {
                std::uint64_t n = 0;
                return u64(&n) && skip(n);
            }
            case 9: {
                std::uint32_t et = 0;
                std::uint64_t n = 0;
                if (!u32(&et) || !u64(&n)) return false;
                if (et == 8) {
                    for (std::uint64_t i = 0; i < n; ++i) {
                        std::uint64_t len = 0;
                        if (!u64(&len) || !skip(len)) return false;
                    }
                    return true;
                }
                std::uint64_t elem = 0;
                switch (et) {
                    case 0: case 1: case 7: elem = 1; break;
                    case 2: case 3: elem = 2; break;
                    case 4: case 5: case 6: elem = 4; break;
                    case 10: case 11: case 12: elem = 8; break;
                    default: return false;
                }
                return skip(elem * n);
            }
            default: return false;
        }
    }
    // 数组整数读取（元素类型 0/1/2/3/4/5/10/11）。
    bool intArray(std::vector<long long>* out) {
        std::uint32_t et = 0;
        std::uint64_t n = 0;
        if (!u32(&et) || !u64(&n) || n > (1ull << 24)) return false;
        out->clear();
        out->reserve(static_cast<std::size_t>(n));
        for (std::uint64_t i = 0; i < n; ++i) {
            long long v = 0;
            switch (et) {
                case 0: { std::uint8_t x; if (!u8(&x)) return false; v = x; break; }
                case 1: { std::uint8_t x; if (!u8(&x)) return false; v = static_cast<std::int8_t>(x); break; }
                case 2: { std::uint16_t x; if (!u16(&x)) return false; v = x; break; }
                case 3: { std::uint16_t x; if (!u16(&x)) return false; v = static_cast<std::int16_t>(x); break; }
                case 4: { std::uint32_t x; if (!u32(&x)) return false; v = x; break; }
                case 5: { std::uint32_t x; if (!u32(&x)) return false; v = static_cast<std::int32_t>(x); break; }
                case 10: { std::uint64_t x; if (!u64(&x)) return false; v = static_cast<long long>(x); break; }
                case 11: { std::uint64_t x; if (!u64(&x)) return false; v = static_cast<long long>(x); break; }
                case 7: { std::uint8_t x; if (!u8(&x)) return false; v = x != 0 ? 1 : 0; break; }
                default: return false;
            }
            out->push_back(v);
        }
        return true;
    }
    std::uint64_t pos() const { return pos_; }

private:
    std::ifstream f_;
    std::uint64_t pos_ = 0;
};

}  // namespace

float mtp_fp16_to_f32(std::uint16_t bits) { return fp16ToF32(bits); }
std::uint16_t mtp_f32_to_fp16(float f) { return f32ToFp16(f); }
void mtp_decode_q40_row(const std::uint8_t* row, std::uint32_t n, float* out) {
    decodeQ40Row(row, n, out);
}
bool mtp_convert_q40_to_q41(const std::uint8_t* src, std::uint64_t nbytes,
                            std::vector<std::uint8_t>* dst, std::string* err) {
    return convertQ40ToQ41(src, nbytes, dst, err);
}
bool mtp_convert_q40_to_q4k(const std::uint8_t* src, std::uint64_t n_elems,
                            std::vector<std::uint8_t>* dst, std::string* err) {
    return convertQ40ToQ4K(src, n_elems, dst, err);
}

// ---------------------------------------------------------------------------
// 侧车解析 / plan 构造（纯 CPU）
// ---------------------------------------------------------------------------

bool mtp_parse_sidecar(const std::string& path, MtpSidecarInfo* out, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (out == nullptr) return fail("out 为空");
    *out = MtpSidecarInfo{};
    std::error_code ec;
    const std::uint64_t fsz = static_cast<std::uint64_t>(std::filesystem::file_size(path, ec));
    if (ec) return fail("侧车文件不可读: " + path);
    GgufReader r(path);
    if (!r.ok()) return fail("侧车文件打不开: " + path);
    char magic[4];
    if (!r.readBytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return fail("不是 GGUF 文件");
    std::uint32_t version = 0;
    std::uint64_t n_tensors = 0, n_kv = 0;
    if (!r.u32(&version) || !r.u64(&n_tensors) || !r.u64(&n_kv)) return fail("GGUF 头截断");
    if (version != 3) return fail("只支持 GGUF v3（实为 " + std::to_string(version) + "）");
    std::uint64_t alignment = 32;
    MtpSidecarInfo info;
    info.file_name = std::filesystem::path(path).filename().string();
    info.file_bytes = fsz;
    info.tensor_count = static_cast<std::uint32_t>(n_tensors);
    bool has_tok_embd_dims = false;
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        std::uint32_t type = 0;
        if (!r.str(&key) || !r.u32(&type)) return fail("KV 截断");
        const bool is_str = type == 8;
        const bool is_arr = type == 9;
        if (key == "general.architecture" && is_str) {
            if (!r.str(&info.architecture)) return fail("KV general.architecture 截断");
        } else if (key == "general.alignment" && type == 4) {
            std::uint32_t a = 0;
            if (!r.u32(&a)) return fail("KV general.alignment 截断");
            alignment = a;
        } else if (key == "qwen4exp.block_count" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV block_count 截断");
            info.block_count = static_cast<int>(v);
        } else if (key == "qwen4exp.nextn_predict_layers" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV nextn_predict_layers 截断");
            info.nextn_predict_layers = static_cast<int>(v);
        } else if (key == "qwen4exp.embedding_length" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV embedding_length 截断");
            info.n_embd = static_cast<int>(v);
        } else if (key == "qwen4exp.attention.head_count" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV head_count 截断");
            info.n_head = static_cast<int>(v);
        } else if (key == "qwen4exp.attention.head_count_kv" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV head_count_kv 截断");
            info.n_head_kv = static_cast<int>(v);
        } else if (key == "qwen4exp.attention.key_length" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV key_length 截断");
            info.head_dim = static_cast<int>(v);
        } else if (key == "qwen4exp.attention.value_length" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV value_length 截断");
            info.value_length = static_cast<int>(v);
        } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon" && type == 6) {
            float v = 0;
            if (!r.f32(&v)) return fail("KV rms_eps 截断");
            info.rms_eps = static_cast<double>(v);
        } else if (key == "qwen4exp.attention.indexer.head_count" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV indexer head_count 截断");
            info.idx_h = static_cast<int>(v);
        } else if (key == "qwen4exp.attention.indexer.key_length" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV indexer key_length 截断");
            info.idx_dim = static_cast<int>(v);
        } else if (key == "qwen4exp.attention.indexer.top_k" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV indexer top_k 截断");
            info.idx_topk = static_cast<int>(v);
        } else if (key == "qwen4exp.attention.compress_ratios" && is_arr) {
            std::vector<long long> a;
            if (!r.intArray(&a)) return fail("KV compress_ratios 非法");
            info.compress_ratios.assign(a.begin(), a.end());
        } else if (key == "qwen4exp.attention.recurrent_layers" && is_arr) {
            std::vector<long long> a;
            if (!r.intArray(&a)) return fail("KV recurrent_layers 非法");
            info.recurrent_layers.clear();
            for (long long v : a) info.recurrent_layers.push_back(v != 0 ? 1 : 0);
        } else if (key == "qwen4exp.expert_count" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV expert_count 截断");
            info.n_expert = static_cast<int>(v);
        } else if (key == "qwen4exp.expert_used_count" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV expert_used_count 截断");
            info.n_expert_used = static_cast<int>(v);
        } else if (key == "qwen4exp.expert_feed_forward_length" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV expert_ff 截断");
            info.n_ff = static_cast<int>(v);
        } else if (key == "qwen4exp.expert_shared_feed_forward_length" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV expert_shexp_ff 截断");
            info.n_ff_shexp = static_cast<int>(v);
        } else if (key == "qwen4exp.hyper_connection.count" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV hc count 截断");
            info.hc = static_cast<int>(v);
        } else if (key == "qwen4exp.hyper_connection.low_rank" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV hc low_rank 截断");
            info.hc_lr = static_cast<int>(v);
        } else if (key == "qwen4exp.rope.freq_base" && type == 6) {
            float v = 0;
            if (!r.f32(&v)) return fail("KV rope freq_base 截断");
            info.rope_freq_base = static_cast<double>(v);
        } else if (key == "qwen4exp.rope.dimension_sections" && is_arr) {
            std::vector<long long> a;
            if (!r.intArray(&a)) return fail("KV rope dimension_sections 非法");
            info.rope_sections.assign(a.begin(), a.end());
        } else if (key == "qwen4exp.ssm.conv_kernel" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV ssm conv_kernel 截断");
            info.ssm_d_conv = static_cast<int>(v);
        } else if (key == "qwen4exp.ssm.inner_size" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV ssm inner_size 截断");
            info.ssm_inner = static_cast<int>(v);
        } else if (key == "qwen4exp.ssm.state_size" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV ssm state_size 截断");
            info.ssm_state = static_cast<int>(v);
        } else if (key == "qwen4exp.ssm.time_step_rank" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV ssm time_step_rank 截断");
            info.ssm_dt_rank = static_cast<int>(v);
        } else if (key == "qwen4exp.ssm.group_count" && type == 4) {
            std::uint32_t v = 0;
            if (!r.u32(&v)) return fail("KV ssm group_count 截断");
            info.ssm_group = static_cast<int>(v);
        } else {
            if (!r.skipValue(type)) return fail("KV 跳过失败: " + key);
        }
    }
    (void)has_tok_embd_dims;
    if (info.architecture != "qwen4exp") {
        return fail("侧车 architecture 不是 qwen4exp（实为 '" + info.architecture + "'）");
    }
    if (info.nextn_predict_layers != 1) {
        return fail("侧车 nextn_predict_layers 必须为 1（实为 " +
                    std::to_string(info.nextn_predict_layers) + "）");
    }
    if (info.block_count < 2 || static_cast<int>(info.compress_ratios.size()) != info.block_count ||
        static_cast<int>(info.recurrent_layers.size()) != info.block_count) {
        return fail("侧车 block_count / compress_ratios / recurrent_layers 不自洽");
    }
    info.tensors.clear();
    info.tensors.reserve(static_cast<std::size_t>(n_tensors));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        MtpSidecarInfo::Tensor t;
        std::uint32_t nd = 0, tt = 0;
        if (!r.str(&t.name) || !r.u32(&nd) || nd > 8) return fail("张量表截断");
        for (std::uint32_t d = 0; d < nd; ++d) {
            std::uint64_t dv = 0;
            if (!r.u64(&dv)) return fail("张量 dims 截断");
            t.dims.push_back(dv);
        }
        if (!r.u32(&tt) || !r.u64(&t.offset)) return fail("张量 type/offset 截断");
        DtypeDef dd;
        if (!dtypeById(static_cast<int>(tt), &dd)) {
            return fail("侧车张量 " + t.name + " dtype 不受支持（type_id=" + std::to_string(tt) +
                        "）");
        }
        t.type_id = static_cast<int>(tt);
        t.dtype = dd.name;
        t.nbytes = nbytesOf(t.dims, dd);
        info.tensors.push_back(std::move(t));
    }
    const std::uint64_t after_info = r.pos();
    info.data_start = (after_info + alignment - 1) / alignment * alignment;
    if (info.data_start > fsz) return fail("侧车数据区起点越界");
    for (const auto& t : info.tensors) {
        if (info.data_start + t.offset + t.nbytes > fsz) {
            return fail("侧车张量 " + t.name + " 数据超出文件尾");
        }
    }
    // MTP 层号：blk.<N>.* 必须唯一且 N == block_count-1
    int layerIdx = -1;
    for (const auto& t : info.tensors) {
        if (t.name.rfind("blk.", 0) == 0) {
            const std::size_t dot = t.name.find('.', 4);
            if (dot == std::string::npos) return fail("张量名非法: " + t.name);
            int idx = -1;
            try {
                idx = std::stoi(t.name.substr(4, dot - 4));
            } catch (...) {
                return fail("张量名非法: " + t.name);
            }
            if (layerIdx < 0) layerIdx = idx;
            else if (layerIdx != idx) return fail("侧车 blk 张量分属多层");
        }
    }
    if (layerIdx != info.block_count - 1) {
        return fail("侧车 blk 层号 " + std::to_string(layerIdx) + " != block_count-1 " +
                    std::to_string(info.block_count - 1));
    }
    if (info.recurrent_layers[static_cast<std::size_t>(layerIdx)] != 0 ||
        info.compress_ratios[static_cast<std::size_t>(layerIdx)] <= 0) {
        return fail("侧车 MTP 层不是 ATTN 层（recurrent/compress_ratio 不符）");
    }
    info.mtp_layer_index = layerIdx;
    info.mtp_compress_ratio = info.compress_ratios[static_cast<std::size_t>(layerIdx)];
    // 必需张量集合 + 形状
    auto find = [&](const std::string& n) -> const MtpSidecarInfo::Tensor* {
        for (const auto& t : info.tensors) {
            if (t.name == n) return &t;
        }
        return nullptr;
    };
    const std::string p = "blk." + std::to_string(layerIdx) + ".";
    const std::uint64_t ne = static_cast<std::uint64_t>(info.n_embd);
    const std::uint64_t hcDim = static_cast<std::uint64_t>(info.hc) * ne;
    const std::uint64_t hcFused = static_cast<std::uint64_t>(info.hc_lr) + info.hc;
    struct Want {
        std::string name;
        std::vector<std::uint64_t> dims;
    };
    std::vector<Want> wants = {
        {"token_embd.weight", {ne, 0}},
        {"output.weight", {ne, 0}},
        {p + "hc_attn_norm.weight", {hcDim}},
        {p + "hc_attn_down_inject.weight", {hcDim, hcFused}},
        {p + "hc_attn_up.weight", {static_cast<std::uint64_t>(info.hc_lr), hcDim}},
        {p + "hc_ffn_norm.weight", {hcDim}},
        {p + "hc_ffn_down_inject.weight", {hcDim, hcFused}},
        {p + "hc_ffn_up.weight", {static_cast<std::uint64_t>(info.hc_lr), hcDim}},
        {p + "ffn_gate_inp.weight", {ne, static_cast<std::uint64_t>(info.n_expert)}},
        {p + "ffn_gate_inp_shexp.weight", {ne}},
        {p + "ffn_gate_exps.weight", {ne, static_cast<std::uint64_t>(info.n_ff), static_cast<std::uint64_t>(info.n_expert)}},
        {p + "ffn_up_exps.weight", {ne, static_cast<std::uint64_t>(info.n_ff), static_cast<std::uint64_t>(info.n_expert)}},
        {p + "ffn_down_exps.weight", {static_cast<std::uint64_t>(info.n_ff), ne, static_cast<std::uint64_t>(info.n_expert)}},
        {p + "ffn_gate_shexp.weight", {ne, static_cast<std::uint64_t>(info.n_ff_shexp)}},
        {p + "ffn_up_shexp.weight", {ne, static_cast<std::uint64_t>(info.n_ff_shexp)}},
        {p + "ffn_down_shexp.weight", {static_cast<std::uint64_t>(info.n_ff_shexp), ne}},
        {p + "attn_q.weight", {ne, static_cast<std::uint64_t>(2 * info.n_head * info.head_dim)}},
        {p + "attn_k.weight", {ne, static_cast<std::uint64_t>(info.n_head_kv * info.head_dim)}},
        {p + "attn_v.weight", {ne, static_cast<std::uint64_t>(info.n_head_kv * info.value_length)}},
        {p + "attn_output.weight", {static_cast<std::uint64_t>(info.n_head * info.head_dim), ne}},
        {p + "attn_q_norm.weight", {static_cast<std::uint64_t>(info.head_dim)}},
        {p + "attn_k_norm.weight", {static_cast<std::uint64_t>(info.head_dim)}},
        {p + "indexer.q_proj.weight", {ne, static_cast<std::uint64_t>(info.idx_h * info.idx_dim)}},
        {p + "indexer.k_proj.weight", {ne, static_cast<std::uint64_t>(info.idx_dim)}},
        {p + "indexer.q_norm.weight", {static_cast<std::uint64_t>(info.idx_dim)}},
        {p + "indexer.k_norm.weight", {static_cast<std::uint64_t>(info.idx_dim)}},
        {p + "nextn.eh_proj.weight", {2 * ne, ne}},
        {p + "nextn.enorm.weight", {ne}},
        {p + "nextn.hnorm.weight", {hcDim}},
        {p + "nextn.hc_head_norm.weight", {hcDim}},
        {p + "nextn.hc_head_down.weight", {hcDim, static_cast<std::uint64_t>(info.hc_lr)}},
        {p + "nextn.hc_head_up.weight", {static_cast<std::uint64_t>(info.hc_lr), hcDim}},
    };
    for (auto& w : wants) {
        const MtpSidecarInfo::Tensor* t = find(w.name);
        if (t == nullptr) return fail("侧车缺张量: " + w.name);
        if (w.dims.size() == 2 && w.dims[1] == 0) {
            // token_embd / output: [n_embd, n_vocab]（n_vocab 由这里取）
            if (t->dims.size() != 2 || t->dims[0] != w.dims[0] || t->dims[1] == 0) {
                return fail("侧车张量形状不符: " + w.name);
            }
            if (w.name == "token_embd.weight") {
                info.n_vocab = static_cast<int>(t->dims[1]);
            } else if (static_cast<std::uint64_t>(info.n_vocab) != t->dims[1]) {
                return fail("侧车 output.weight 与 token_embd.weight 的 vocab 不一致");
            }
        } else {
            bool same = t->dims.size() == w.dims.size();
            for (std::size_t i = 0; same && i < w.dims.size(); ++i) same = t->dims[i] == w.dims[i];
            if (!same) return fail("侧车张量形状不符: " + w.name);
        }
    }
    if (info.tensors.size() != wants.size()) {
        return fail("侧车张量数 " + std::to_string(info.tensors.size()) + " != 32");
    }
    if (info.n_embd <= 0 || info.hc < 2 || info.hc_lr <= 0 || info.n_vocab <= 0 ||
        info.n_head <= 0 || info.n_head_kv <= 0 || info.head_dim <= 0 ||
        info.value_length <= 0 || info.n_expert <= 0 || info.n_expert_used <= 0 ||
        info.n_ff <= 0 || info.n_ff_shexp <= 0 || info.idx_h <= 0 || info.idx_dim <= 0 ||
        info.idx_topk <= 0 || info.rms_eps <= 0.0 || info.rope_freq_base <= 0.0 ||
        info.rope_sections.empty()) {
        return fail("侧车元数据缺字段或非法");
    }
    *out = std::move(info);
    return true;
}

bool mtp_build_plan(const MtpSidecarInfo& info, Qwen4expPlan* out, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (out == nullptr) return fail("out 为空");
    const std::uint64_t ne = static_cast<std::uint64_t>(info.n_embd);
    const std::uint64_t hcDim = static_cast<std::uint64_t>(info.hc) * ne;
    const std::uint64_t hcLr = static_cast<std::uint64_t>(info.hc_lr);
    const std::string p = "blk." + std::to_string(info.mtp_layer_index) + ".";
    auto find = [&](const std::string& n) -> const MtpSidecarInfo::Tensor* {
        for (const auto& t : info.tensors) {
            if (t.name == n) return &t;
        }
        return nullptr;
    };
    std::ostringstream o;
    o.precision(17);
    o << "{\n  \"spec_version\": 1,\n  \"model_label\": \"mtp-sidecar\",\n"
      << "  \"architecture\": \"qwen4exp\",\n"
      << "  \"shards\": [{\"name\": \"" << info.file_name << "\", \"bytes\": " << info.file_bytes
      << "}],\n"
      << "  \"tensor_count\": 30,\n  \"tensors\": [\n";
    struct TEntry {
        std::string name;
        std::vector<std::uint64_t> dims;
        const char* dtype;
        int type_id;
        std::uint64_t nbytes;
        std::uint64_t offset;
    };
    std::vector<TEntry> ts;
    // 全局：token_embd/output 用真实条目；其余 4 个占位（MTP 加载器不读它们，只满足 plan 校验）
    for (const char* g : {"token_embd.weight", "output.weight"}) {
        const MtpSidecarInfo::Tensor* t = find(g);
        if (t == nullptr) return fail("侧车缺全局张量");
        ts.push_back({t->name, t->dims, t->dtype.c_str(), t->type_id, t->nbytes, t->offset});
    }
    auto addF32 = [&](const std::string& name, std::vector<std::uint64_t> dims) {
        DtypeDef dd{"F32", 0, 1, 4};
        ts.push_back({name, dims, "F32", 0, nbytesOf(dims, dd), 0});
    };
    addF32("output_hc_norm.weight", {hcDim});
    addF32("output_hc_down.weight", {hcDim, hcLr});
    addF32("output_hc_up.weight", {hcLr, hcDim});
    addF32("per_layer_token_embd.weight", {128, 1});
    for (const char* suffix :
         {"hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
          "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
          "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_exps.weight",
          "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
          "ffn_up_shexp.weight", "ffn_down_shexp.weight", "attn_q.weight", "attn_k.weight",
          "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
          "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight",
          "indexer.k_norm.weight"}) {
        const std::string src = p + suffix;
        const MtpSidecarInfo::Tensor* t = find(src);
        if (t == nullptr) return fail("侧车缺张量: " + src);
        const std::string dst = std::string("blk.0.") + suffix;
        ts.push_back({dst, t->dims, t->dtype.c_str(), t->type_id, t->nbytes, t->offset});
    }
    for (std::size_t i = 0; i < ts.size(); ++i) {
        const TEntry& t = ts[i];
        o << "    {\"name\": \"" << t.name << "\", \"dims\": [";
        for (std::size_t d = 0; d < t.dims.size(); ++d) {
            if (d > 0) o << ", ";
            o << t.dims[d];
        }
        o << "], \"type\": \"" << t.dtype << "\", \"type_id\": " << t.type_id
          << ", \"offset\": " << t.offset << ", \"nbytes\": " << t.nbytes << ", \"shard\": \""
          << info.file_name << "\"}" << (i + 1 == ts.size() ? "\n" : ",\n");
    }
    o << "  ],\n"
      << "  \"kv\": {\"block_count\": 1, \"embedding_length\": " << info.n_embd
      << ", \"feed_forward_length\": null, \"head_count\": " << info.n_head
      << ", \"head_count_kv\": " << info.n_head_kv << ", \"head_dim\": " << info.head_dim
      << ", \"value_length\": " << info.value_length << ", \"context_length\": 1048576"
      << ", \"rms_eps\": " << info.rms_eps << ", \"rope_freq_base\": " << info.rope_freq_base
      << ", \"rope_sections\": [";
    for (std::size_t i = 0; i < info.rope_sections.size(); ++i) {
        if (i > 0) o << ", ";
        o << info.rope_sections[i];
    }
    o << "]},\n"
      << "  \"tokenizer\": {\"eos_id\": 248046, \"add_bos\": false, \"add_eos\": false},\n"
      << "  \"qwen4exp\": {\n"
      << "    \"hyper_connection_count\": " << info.hc << ",\n"
      << "    \"hyper_connection_low_rank\": " << info.hc_lr << ",\n"
      << "    \"expert_count\": " << info.n_expert << ",\n"
      << "    \"expert_used_count\": " << info.n_expert_used << ",\n"
      << "    \"expert_feed_forward_length\": " << info.n_ff << ",\n"
      << "    \"expert_shared_feed_forward_length\": " << info.n_ff_shexp << ",\n"
      << "    \"embedding_length_per_layer_input\": 128,\n"
      << "    \"full_attention_interval\": 4,\n"
      << "    \"ssm_conv_kernel\": " << info.ssm_d_conv << ",\n"
      << "    \"ssm_inner_size\": " << info.ssm_inner << ",\n"
      << "    \"ssm_state_size\": " << info.ssm_state << ",\n"
      << "    \"ssm_time_step_rank\": " << info.ssm_dt_rank << ",\n"
      << "    \"ssm_group_count\": " << info.ssm_group << ",\n"
      << "    \"indexer_head_count\": " << info.idx_h << ",\n"
      << "    \"indexer_key_length\": " << info.idx_dim << ",\n"
      << "    \"indexer_top_k\": " << info.idx_topk << ",\n"
      << "    \"ple_ngram_size\": 3,\n"
      << "    \"ple_heads_per_ngram\": 8,\n"
      << "    \"ple_conv_kernel\": 4,\n"
      << "    \"ple_eos_token_id\": 248044,\n"
      << "    \"recurrent_layers\": [false],\n"
      << "    \"compress_ratios\": [" << info.mtp_compress_ratio << "],\n"
      << "    \"ple_layers\": []\n"
      << "  }\n}\n";
    Qwen4expPlan plan;
    const Qwen4expPlanStatus st = Qwen4expPlan::parse(o.str(), plan);
    if (!st.ok()) return fail("MTP plan 构造失败: " + st.object + ": " + st.message);
    *out = std::move(plan);
    return true;
}

// ---------------------------------------------------------------------------
// MtpDraftSource::Impl
// ---------------------------------------------------------------------------
struct MtpDraftSource::Impl {
    rt::PipelineCache* cache = nullptr;
    rt::QueueSet* queues = nullptr;
    rt::BufferPool* pool = nullptr;
    bool loaded = false;
    std::vector<rt::BufferId> owned;
    Qwen4expWeights mtp_weights;  // layers[0] 填 blk.40 的 24 张量
    // nextn 头权重
    rt::BufferId eh_proj = 0;
    WeightDtype eh_proj_dtype = WeightDtype::F32;
    rt::BufferId enorm = 0;
    rt::BufferId hnorm = 0;
    const float* enorm_host = nullptr;
    std::vector<std::uint8_t> enorm_host_storage;
    rt::BufferId hc_head_norm = 0;
    rt::BufferId hc_head_down = 0;
    rt::BufferId hc_head_up = 0;
    WeightDtype hc_head_down_dtype = WeightDtype::F32;
    WeightDtype hc_head_up_dtype = WeightDtype::F32;
    rt::BufferId output = 0;
    WeightDtype output_dtype = WeightDtype::F32;
    // token_embd（CPU 行解码）
    bool token_embd_q40 = true;
    std::vector<std::uint8_t> token_embd_bytes;
    std::uint32_t token_embd_row_bytes = 0;
    // 几何
    int n_embd = 0, hc = 0, hc_lr = 0, hc_dim = 0;
    int n_head = 0, n_kv_head = 0, head_dim = 0, value_length = 0;
    int n_vocab = 0, idx_dim = 0;
    double eps = 0.0;
    // 已 attach 会话的预测槽：BufferId → MtpNextnPred*
    std::vector<std::pair<std::int32_t, MtpNextnPred*>> preds;
    std::uint64_t nextn_fail = 0;
};

namespace {

bool readTensorData(const std::string& path, const MtpSidecarInfo& info,
                    const MtpSidecarInfo::Tensor& t, std::vector<std::uint8_t>* out,
                    std::string* err) {
    out->assign(static_cast<std::size_t>(t.nbytes), 0);
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "侧车打不开: " + path;
        return false;
    }
    f.seekg(static_cast<std::streamoff>(info.data_start + t.offset));
    f.read(reinterpret_cast<char*>(out->data()), static_cast<std::streamsize>(t.nbytes));
    if (!f) {
        if (err) *err = "侧车读取失败: " + t.name;
        return false;
    }
    return true;
}

struct MtpScratch {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;
    ~MtpScratch() {
        if (pool != nullptr) {
            for (rt::BufferId id : ids) {
                if (id != 0) pool->release(id, "i04.mtp.scratch");
            }
        }
    }
    bool alloc(rt::BufferPool& p, std::uint64_t bytes, rt::BufferId* outId, void** outPtr) {
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = p.allocate(desc, id, ptr, outBytes, "i04.mtp.scratch");
        if (st.code != rt::Status::Code::Ok) return false;
        pool = &p;
        ids.push_back(id);
        *outId = id;
        if (outPtr) *outPtr = ptr;
        return true;
    }
};

bool thunkRun(void* ctx, rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
              Qwen4expSession& session, rt::BufferId res_hc, const std::int32_t* token_ids,
              std::uint32_t tokens, std::uint32_t pos_start) {
    return static_cast<MtpDraftSource*>(ctx)->run_nextn(cache, queues, pool, session, res_hc,
                                                        token_ids, tokens, pos_start);
}

}  // namespace

// ---------------------------------------------------------------------------
// MtpDraftSource
// ---------------------------------------------------------------------------

bool mtp_draft_env_enabled() {
    const char* v = std::getenv("QWEN4EXP_DRAFT_MTP");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

bool mtp_draft_config_valid(const MtpDraftConfig& cfg, std::string* reason) {
    if (cfg.max_block != kMtpMaxBlock) {
        if (reason) {
            *reason = "max_block 必须为 " + std::to_string(kMtpMaxBlock) + "（v1 单位置，实为 " +
                      std::to_string(cfg.max_block) + "）";
        }
        return false;
    }
    if (cfg.sidecar_path.empty()) {
        if (reason) *reason = "sidecar_path 为空";
        return false;
    }
    return true;
}

MtpDraftSource::MtpDraftSource(MtpDraftConfig cfg)
    : impl_(new Impl), cfg_(std::move(cfg)) {
    config_valid_ = mtp_draft_config_valid(cfg_, nullptr);
}

MtpDraftSource::~MtpDraftSource() { release(); }

void MtpDraftSource::bind_runtime(rt::PipelineCache& cache, rt::QueueSet& queues,
                                  rt::BufferPool& pool) {
    impl_->cache = &cache;
    impl_->queues = &queues;
    impl_->pool = &pool;
}

void MtpDraftSource::release() {
    Impl& im = *impl_;
    if (im.pool != nullptr) {
        for (rt::BufferId id : im.owned) {
            if (id != 0) im.pool->release(id, "i04.mtp");
        }
    }
    im.owned.clear();
    im.mtp_weights = Qwen4expWeights{};
    im.eh_proj = im.enorm = im.hnorm = 0;
    im.hc_head_norm = im.hc_head_down = im.hc_head_up = im.output = 0;
    im.enorm_host = nullptr;
    im.enorm_host_storage.clear();
    im.token_embd_bytes.clear();
    im.preds.clear();
    im.loaded = false;
}

bool MtpDraftSource::load(std::string* err) {
    Impl& im = *impl_;
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!config_valid_) {
        std::string why;
        mtp_draft_config_valid(cfg_, &why);
        return fail("配置非法: " + why);
    }
    if (im.pool == nullptr || im.cache == nullptr || im.queues == nullptr) {
        return fail("未绑定运行时（bind_runtime）");
    }
    release();
    MtpSidecarInfo info;
    if (!mtp_parse_sidecar(cfg_.sidecar_path, &info, err)) return false;
    Qwen4expPlan plan;
    if (!mtp_build_plan(info, &plan, err)) return false;
    const std::string path = cfg_.sidecar_path;
    auto find = [&](const std::string& n) -> const MtpSidecarInfo::Tensor* {
        for (const auto& t : info.tensors) {
            if (t.name == n) return &t;
        }
        return nullptr;
    };
    rt::BufferPool& pool = *im.pool;
    auto upload = [&](const void* src, std::uint64_t bytes, rt::BufferId* outId,
                      void** outPtr) -> bool {
        rt::BufferDesc desc;
        desc.bytes = bytes;
        desc.access = rt::Access::ReadWrite;
        rt::BufferId id = 0;
        void* ptr = nullptr;
        rt::Bytes outBytes = 0;
        const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "i04.mtp.load");
        if (st.code != rt::Status::Code::Ok) {
            if (err) *err = "缓冲分配失败: " + st.message;
            return false;
        }
        if (bytes > 0) std::memcpy(ptr, src, static_cast<std::size_t>(bytes));
        im.owned.push_back(id);
        *outId = id;
        if (outPtr) *outPtr = ptr;
        return true;
    };
    enum class Conv { Raw, Q40ToQ41, Q40ToQ4K };
    auto uploadTensor = [&](const std::string& name, Conv conv, WeightDtype* dtOut,
                            rt::BufferId* outId, void** outPtr) -> bool {
        const MtpSidecarInfo::Tensor* t = find(name);
        if (t == nullptr) {
            if (err) *err = "缺张量 " + name;
            return false;
        }
        std::vector<std::uint8_t> raw;
        if (!readTensorData(path, info, *t, &raw, err)) return false;
        std::vector<std::uint8_t> conv_buf;
        const void* data = raw.data();
        std::uint64_t bytes = raw.size();
        WeightDtype dt = WeightDtype::F32;
        if (t->dtype == "F32") dt = WeightDtype::F32;
        else if (t->dtype == "BF16") dt = WeightDtype::BF16;
        else if (t->dtype == "Q8_0") dt = WeightDtype::Q8_0;
        else if (t->dtype == "Q4_0") {
            if (conv == Conv::Q40ToQ41) {
                if (!convertQ40ToQ41(raw.data(), raw.size(), &conv_buf, err)) return false;
                data = conv_buf.data();
                bytes = conv_buf.size();
                dt = WeightDtype::Q4_1;
            } else if (conv == Conv::Q40ToQ4K) {
                if (!convertQ40ToQ4K(raw.data(), numel(t->dims), &conv_buf, err)) return false;
                data = conv_buf.data();
                bytes = conv_buf.size();
                dt = WeightDtype::Q4_K;
            } else {
                if (err) *err = "Q4_0 张量 " + name + " 需要转换口径";
                return false;
            }
        } else {
            if (err) *err = "张量 " + name + " dtype 不支持: " + t->dtype;
            return false;
        }
        if (!upload(data, bytes, outId, outPtr)) return false;
        if (dtOut) *dtOut = dt;
        return true;
    };
    auto uploadSplitDownInject = [&](const std::string& name, WeightDtype* dtOut,
                                     rt::BufferId* downId, rt::BufferId* injId) -> bool {
        const MtpSidecarInfo::Tensor* t = find(name);
        if (t == nullptr) {
            if (err) *err = "缺张量 " + name;
            return false;
        }
        std::vector<std::uint8_t> raw;
        if (!readTensorData(path, info, *t, &raw, err)) return false;
        WeightDtype dt = WeightDtype::F32;
        std::vector<std::uint8_t> conv_buf;
        const std::uint8_t* data = raw.data();
        std::uint64_t rowBytes = 0;
        const std::uint64_t hcDim64 = static_cast<std::uint64_t>(info.hc) * info.n_embd;
        if (t->dtype == "Q4_0") {
            if (!convertQ40ToQ41(raw.data(), raw.size(), &conv_buf, err)) return false;
            data = conv_buf.data();
            dt = WeightDtype::Q4_1;
            rowBytes = (hcDim64 / 32u) * 20u;
        } else if (t->dtype == "Q8_0") {
            dt = WeightDtype::Q8_0;
            rowBytes = (hcDim64 / 32u) * 34u;
        } else if (t->dtype == "BF16") {
            dt = WeightDtype::BF16;
            rowBytes = hcDim64 * 2u;
        } else if (t->dtype == "F32") {
            dt = WeightDtype::F32;
            rowBytes = hcDim64 * 4u;
        } else {
            if (err) *err = "hc down_inject dtype 不支持: " + t->dtype;
            return false;
        }
        const std::uint64_t rows = static_cast<std::uint64_t>(info.hc_lr) + info.hc;
        const std::uint64_t totalBytes = conv_buf.empty() ? raw.size() : conv_buf.size();
        if (rows * rowBytes != totalBytes) {
            if (err) *err = name + " 行几何不符";
            return false;
        }
        if (!upload(data, static_cast<std::uint64_t>(info.hc_lr) * rowBytes, downId, nullptr)) {
            return false;
        }
        if (!upload(data + static_cast<std::uint64_t>(info.hc_lr) * rowBytes,
                    static_cast<std::uint64_t>(info.hc) * rowBytes, injId, nullptr)) {
            return false;
        }
        *dtOut = dt;
        return true;
    };

    im.n_embd = info.n_embd;
    im.hc = info.hc;
    im.hc_lr = info.hc_lr;
    im.hc_dim = info.hc * info.n_embd;
    im.n_head = info.n_head;
    im.n_kv_head = info.n_head_kv;
    im.head_dim = info.head_dim;
    im.value_length = info.value_length;
    im.n_vocab = info.n_vocab;
    im.idx_dim = info.idx_dim;
    im.eps = info.rms_eps;

    // ---- token_embd（CPU 行解码；Q4_0 原始字节或 F32）----
    {
        const MtpSidecarInfo::Tensor* t = find("token_embd.weight");
        if (t == nullptr) return fail("缺 token_embd.weight");
        if (!readTensorData(path, info, *t, &im.token_embd_bytes, err)) return false;
        if (t->dtype == "Q4_0") {
            im.token_embd_q40 = true;
            im.token_embd_row_bytes = static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(info.n_embd) / 32u * 18u);
        } else if (t->dtype == "F32") {
            im.token_embd_q40 = false;
            im.token_embd_row_bytes = static_cast<std::uint32_t>(info.n_embd * 4);
        } else {
            return fail("token_embd dtype 只支持 Q4_0/F32");
        }
    }
    const std::string p = "blk." + std::to_string(info.mtp_layer_index) + ".";
    if (!uploadTensor(p + "nextn.eh_proj.weight", Conv::Q40ToQ41, &im.eh_proj_dtype, &im.eh_proj,
                      nullptr)) {
        return false;
    }
    if (!uploadTensor(p + "nextn.enorm.weight", Conv::Raw, nullptr, &im.enorm, nullptr)) {
        return false;
    }
    if (!uploadTensor(p + "nextn.hnorm.weight", Conv::Raw, nullptr, &im.hnorm, nullptr)) {
        return false;
    }
    if (!uploadTensor(p + "nextn.hc_head_norm.weight", Conv::Raw, nullptr, &im.hc_head_norm,
                      nullptr)) {
        return false;
    }
    if (!uploadTensor(p + "nextn.hc_head_down.weight", Conv::Q40ToQ41, &im.hc_head_down_dtype,
                      &im.hc_head_down, nullptr)) {
        return false;
    }
    if (!uploadTensor(p + "nextn.hc_head_up.weight", Conv::Q40ToQ41, &im.hc_head_up_dtype,
                      &im.hc_head_up, nullptr)) {
        return false;
    }
    if (!uploadTensor("output.weight", Conv::Q40ToQ41, &im.output_dtype, &im.output, nullptr)) {
        return false;
    }
    // ---- blk.40 层权重（Qwen4expWeights.layers[0]）----
    im.mtp_weights.layers.resize(1);
    Qwen4expLayerWeights& lw = im.mtp_weights.layers[0];
    auto up = [&](const std::string& suffix, Conv conv, WeightDtype* dt, rt::BufferId* id) -> bool {
        return uploadTensor(p + suffix, conv, dt, id, nullptr);
    };
    if (!up("hc_attn_norm.weight", Conv::Raw, nullptr, &lw.hc_attn_norm)) return false;
    if (!uploadSplitDownInject(p + "hc_attn_down_inject.weight", &lw.hc_attn_down_dtype,
                               &lw.hc_attn_down, &lw.hc_attn_inject)) {
        return false;
    }
    lw.hc_attn_inject_dtype = lw.hc_attn_down_dtype;
    if (!up("hc_attn_up.weight", Conv::Q40ToQ41, &lw.hc_attn_up_dtype, &lw.hc_attn_up)) return false;
    if (!up("hc_ffn_norm.weight", Conv::Raw, nullptr, &lw.hc_ffn_norm)) return false;
    if (!uploadSplitDownInject(p + "hc_ffn_down_inject.weight", &lw.hc_ffn_down_dtype,
                               &lw.hc_ffn_down, &lw.hc_ffn_inject)) {
        return false;
    }
    lw.hc_ffn_inject_dtype = lw.hc_ffn_down_dtype;
    if (!up("hc_ffn_up.weight", Conv::Q40ToQ41, &lw.hc_ffn_up_dtype, &lw.hc_ffn_up)) return false;
    if (!up("ffn_gate_inp.weight", Conv::Raw, nullptr, &lw.ffn_gate_inp)) return false;
    if (!up("ffn_gate_inp_shexp.weight", Conv::Raw, nullptr, &lw.ffn_gate_inp_shexp)) {
        return false;
    }
    if (!up("ffn_gate_exps.weight", Conv::Q40ToQ4K, nullptr, &lw.ffn_gate_exps)) return false;
    if (!up("ffn_up_exps.weight", Conv::Q40ToQ4K, nullptr, &lw.ffn_up_exps)) return false;
    if (!up("ffn_down_exps.weight", Conv::Q40ToQ4K, nullptr, &lw.ffn_down_exps)) return false;
    if (!up("ffn_gate_shexp.weight", Conv::Q40ToQ41, nullptr, &lw.ffn_gate_shexp)) return false;
    if (!up("ffn_up_shexp.weight", Conv::Q40ToQ41, nullptr, &lw.ffn_up_shexp)) return false;
    if (!up("ffn_down_shexp.weight", Conv::Q40ToQ41, nullptr, &lw.ffn_down_shexp)) return false;
    if (!up("attn_q.weight", Conv::Q40ToQ41, &lw.attn_q_dtype, &lw.attn_q)) return false;
    if (!up("attn_k.weight", Conv::Q40ToQ41, &lw.attn_k_dtype, &lw.attn_k)) return false;
    if (!up("attn_v.weight", Conv::Q40ToQ41, &lw.attn_v_dtype, &lw.attn_v)) return false;
    if (!up("attn_output.weight", Conv::Q40ToQ41, &lw.attn_output_dtype, &lw.attn_output)) {
        return false;
    }
    if (!up("attn_q_norm.weight", Conv::Raw, nullptr, &lw.attn_q_norm)) return false;
    if (!up("attn_k_norm.weight", Conv::Raw, nullptr, &lw.attn_k_norm)) return false;
    if (!up("indexer.q_proj.weight", Conv::Q40ToQ41, &lw.indexer_q_dtype, &lw.indexer_q_proj)) {
        return false;
    }
    if (!up("indexer.k_proj.weight", Conv::Q40ToQ41, &lw.indexer_k_dtype, &lw.indexer_k_proj)) {
        return false;
    }
    if (!up("indexer.q_norm.weight", Conv::Raw, nullptr, &lw.indexer_q_norm)) return false;
    if (!up("indexer.k_norm.weight", Conv::Raw, nullptr, &lw.indexer_k_norm)) return false;
    // enorm host（F32）：e_norm 在 CPU 算。
    {
        const MtpSidecarInfo::Tensor* t = find(p + "nextn.enorm.weight");
        if (t == nullptr || t->dtype != "F32") return fail("nextn.enorm 必须 F32");
        std::vector<std::uint8_t> raw;
        if (!readTensorData(path, info, *t, &raw, err)) return false;
        im.enorm_host_storage.assign(raw.begin(), raw.end());
        im.enorm_host = reinterpret_cast<const float*>(im.enorm_host_storage.data());
    }
    plan_ = std::move(plan);
    info_ = info;
    im.loaded = true;
    return true;
}

bool MtpDraftSource::attach_session(rt::BufferPool& pool, Qwen4expSession& session,
                                    std::string* err) {
    Impl& im = *impl_;
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!im.loaded) return fail("未 load 侧车");
    if (session.max_ctx == 0) return fail("会话未 open");
    if (session.nextn_kv == 0) {
        struct Slot {
            rt::BufferId* id;
            void** ptr;
            std::uint64_t bytes;
        };
        const std::uint64_t kvBytes = 2ull * static_cast<std::uint64_t>(im.n_kv_head) *
                                      session.max_ctx * static_cast<std::uint64_t>(im.head_dim) *
                                      sizeof(float);
        const std::uint64_t idxBytes = static_cast<std::uint64_t>(session.max_ctx) *
                                       static_cast<std::uint64_t>(im.idx_dim) * sizeof(float);
        const std::uint64_t pendBytes =
            static_cast<std::uint64_t>(im.hc_dim) * sizeof(float);
        const std::uint64_t predBytes = sizeof(MtpNextnPred);
        Slot slots[4] = {{&session.nextn_kv, &session.nextn_kv_cpu, kvBytes},
                         {&session.nextn_indexer, &session.nextn_indexer_cpu, idxBytes},
                         {&session.nextn_pending_h, &session.nextn_pending_h_cpu, pendBytes},
                         {&session.nextn_pred, &session.nextn_pred_cpu, predBytes}};
        for (Slot& sl : slots) {
            rt::BufferDesc desc;
            desc.bytes = sl.bytes;
            desc.access = rt::Access::ReadWrite;
            rt::BufferId id = 0;
            void* ptr = nullptr;
            rt::Bytes outBytes = 0;
            const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "i04.mtp.attach");
            if (st.code != rt::Status::Code::Ok) {
                // 回滚已分配槽
                for (Slot& back : slots) {
                    if (back.id != nullptr && *back.id != 0) {
                        pool.release(*back.id, "i04.mtp.attach");
                        *back.id = 0;
                        *back.ptr = nullptr;
                    }
                }
                return fail("nextn 槽分配失败: " + st.message);
            }
            std::memset(ptr, 0, static_cast<std::size_t>(outBytes));
            *sl.id = id;
            *sl.ptr = ptr;
            session.clear_ranges.push_back({ptr, outBytes});
        }
    }
    if (session.nextn_pred_cpu == nullptr || session.nextn_pred == 0) {
        return fail("会话 nextn 槽不完整");
    }
    const std::int32_t pid = static_cast<std::int32_t>(session.nextn_pred);
    for (const auto& e : im.preds) {
        if (e.first == pid) return true;
    }
    im.preds.emplace_back(pid, static_cast<MtpNextnPred*>(session.nextn_pred_cpu));
    return true;
}

Qwen4expNextnHook MtpDraftSource::hook() {
    Qwen4expNextnHook h;
    h.ctx = this;
    h.run = &thunkRun;
    return h;
}

std::int32_t MtpDraftSource::prediction_buffer(const Qwen4expSession& session) {
    return static_cast<std::int32_t>(session.nextn_pred);
}

bool MtpDraftSource::nextn_state_zero(const Qwen4expSession& session) const {
    const Impl& im = *impl_;
    if (session.nextn_kv == 0) return true;
    auto allZero = [](const void* p, std::uint64_t bytes) -> bool {
        if (p == nullptr) return true;
        const std::uint8_t* b = static_cast<const std::uint8_t*>(p);
        for (std::uint64_t i = 0; i < bytes; ++i) {
            if (b[i] != 0) return false;
        }
        return true;
    };
    const std::uint64_t kvBytes = 2ull * static_cast<std::uint64_t>(im.n_kv_head) *
                                  session.max_ctx * static_cast<std::uint64_t>(im.head_dim) *
                                  sizeof(float);
    const std::uint64_t idxBytes = static_cast<std::uint64_t>(session.max_ctx) *
                                   static_cast<std::uint64_t>(im.idx_dim) * sizeof(float);
    return allZero(session.nextn_kv_cpu, kvBytes) &&
           allZero(session.nextn_indexer_cpu, idxBytes) &&
           allZero(session.nextn_pending_h_cpu, static_cast<std::uint64_t>(im.hc_dim) * sizeof(float)) &&
           allZero(session.nextn_pred_cpu, sizeof(MtpNextnPred));
}

std::uint64_t MtpDraftSource::nextn_fail_count() const { return impl_->nextn_fail; }

std::string MtpDraftSource::name() const { return "mtp"; }

std::uint32_t MtpDraftSource::max_block() const { return cfg_.max_block; }

bool MtpDraftSource::available() const {
    return config_valid_ && impl_->loaded &&
           (!cfg_.require_env || mtp_draft_env_enabled());
}

bool MtpDraftSource::run_nextn(rt::PipelineCache& cache, rt::QueueSet& queues,
                               rt::BufferPool& pool, Qwen4expSession& session,
                               rt::BufferId res_hc, const std::int32_t* token_ids,
                               std::uint32_t tokens, std::uint32_t pos_start) {
    Impl& im = *impl_;
    if (!available() || session.nextn_kv == 0 || session.nextn_kv_cpu == nullptr ||
        session.nextn_indexer_cpu == nullptr || session.nextn_pending_h == 0 ||
        session.nextn_pred_cpu == nullptr || token_ids == nullptr || res_hc == 0 || tokens == 0 ||
        static_cast<std::uint64_t>(pos_start) + tokens > session.max_ctx) {
        ++im.nextn_fail;
        return false;
    }
    MtpNextnPred* pred = static_cast<MtpNextnPred*>(session.nextn_pred_cpu);
    pred->valid = 0;
    for (std::uint32_t i = 0; i < tokens; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= im.n_vocab) {
            ++im.nextn_fail;
            return false;
        }
    }
    const std::uint32_t T = tokens;
    const std::uint32_t ne = static_cast<std::uint32_t>(im.n_embd);
    const std::uint32_t hc = static_cast<std::uint32_t>(im.hc);
    const std::uint32_t hcDim = static_cast<std::uint32_t>(im.hc_dim);
    const std::uint32_t vocab = static_cast<std::uint32_t>(im.n_vocab);
    const float eps = static_cast<float>(im.eps);
    const std::uint64_t rows = static_cast<std::uint64_t>(T) * hc;

    MtpScratch sc;
    rt::BufferId hIn = 0, hNorm = 0, concat = 0, inpL = 0, resOut = 0, xLast = 0, mixed = 0,
                 logits = 0;
    void *hInP = nullptr, *hNormP = nullptr, *concatP = nullptr, *inpLP = nullptr,
         *resOutP = nullptr, *xLastP = nullptr, *mixedP = nullptr, *logitsP = nullptr;
    const std::uint64_t hcBytes = static_cast<std::uint64_t>(T) * hcDim * sizeof(float);
    const std::uint64_t concatBytes = static_cast<std::uint64_t>(T) * hc * (2u * ne) * sizeof(float);
    if (!sc.alloc(pool, hcBytes, &hIn, &hInP) || !sc.alloc(pool, hcBytes, &hNorm, &hNormP) ||
        !sc.alloc(pool, concatBytes, &concat, &concatP) || !sc.alloc(pool, hcBytes, &inpL, &inpLP) ||
        !sc.alloc(pool, hcBytes, &resOut, &resOutP) ||
        !sc.alloc(pool, static_cast<std::uint64_t>(hcDim) * sizeof(float), &xLast, &xLastP) ||
        !sc.alloc(pool, static_cast<std::uint64_t>(ne) * sizeof(float), &mixed, &mixedP) ||
        !sc.alloc(pool, static_cast<std::uint64_t>(vocab) * sizeof(float), &logits, &logitsP)) {
        ++im.nextn_fail;
        return false;
    }
    // 1) hidden 输入 [T, hc, n_embd]：位置首 = pending_h；批内后续 = res_hc 右移一位。
    {
        rt::Status cs = rt::moe_copy_bytes(cache, queues, session.nextn_pending_h, hIn, 0, 0,
                                           static_cast<std::uint64_t>(hcDim) * sizeof(float),
                                           "i04.mtp");
        if (cs.code != rt::Status::Code::Ok) {
            ++im.nextn_fail;
            return false;
        }
        if (T > 1) {
            cs = rt::moe_copy_bytes(cache, queues, res_hc, hIn, 0,
                                    static_cast<std::uint64_t>(hcDim) * sizeof(float),
                                    static_cast<std::uint64_t>(T - 1) * hcDim * sizeof(float),
                                    "i04.mtp");
            if (cs.code != rt::Status::Code::Ok) {
                ++im.nextn_fail;
                return false;
            }
        }
        // 更新 pending_h = 本批末位 trunk res_hc（下一次 append 的右移输入）。
        cs = rt::moe_copy_bytes(cache, queues, res_hc, session.nextn_pending_h,
                                static_cast<std::uint64_t>(T - 1) * hcDim * sizeof(float), 0,
                                static_cast<std::uint64_t>(hcDim) * sizeof(float), "i04.mtp");
        if (cs.code != rt::Status::Code::Ok) {
            ++im.nextn_fail;
            return false;
        }
    }
    // 2) h_norm = grouped RMSNorm（每流 2048 独立 + 每流 gamma hnorm[8192]）
    {
        const rt::Status rs = rt::grouped_rmsnorm(cache, queues, hIn, hNorm, im.hnorm, ne, hc,
                                                  static_cast<std::uint32_t>(rows), eps, "i04.mtp");
        if (rs.code != rt::Status::Code::Ok) {
            ++im.nextn_fail;
            return false;
        }
    }
    // 3) e_norm（CPU）+ concat（每流 [e_norm; h_norm_c]）
    {
        const float* hNormHost = static_cast<const float*>(hNormP);
        float* concatHost = static_cast<float*>(concatP);
        std::vector<float> emb(static_cast<std::size_t>(ne));
        std::vector<float> en(static_cast<std::size_t>(T) * ne);
        for (std::uint32_t j = 0; j < T; ++j) {
            const std::int32_t tok = token_ids[j];
            const std::uint8_t* row =
                im.token_embd_bytes.data() + static_cast<std::size_t>(tok) * im.token_embd_row_bytes;
            if (im.token_embd_q40) {
                decodeQ40Row(row, ne, emb.data());
            } else {
                std::memcpy(emb.data(), row, static_cast<std::size_t>(ne) * sizeof(float));
            }
            double ss = 0.0;
            for (std::uint32_t i = 0; i < ne; ++i) ss += static_cast<double>(emb[i]) * emb[i];
            const float scale =
                static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(ne) +
                                                   static_cast<double>(eps)));
            float* dst = en.data() + static_cast<std::size_t>(j) * ne;
            for (std::uint32_t i = 0; i < ne; ++i) dst[i] = emb[i] * scale * im.enorm_host[i];
        }
        for (std::uint32_t j = 0; j < T; ++j) {
            const float* e = en.data() + static_cast<std::size_t>(j) * ne;
            for (std::uint32_t c = 0; c < hc; ++c) {
                const std::size_t rowIdx = static_cast<std::size_t>(j) * hc + c;
                float* dst = concatHost + rowIdx * (2u * ne);
                std::memcpy(dst, e, static_cast<std::size_t>(ne) * sizeof(float));
                std::memcpy(dst + ne, hNormHost + rowIdx * ne,
                            static_cast<std::size_t>(ne) * sizeof(float));
            }
        }
    }
    // 4) inpL = eh_proj(concat)
    {
        const Qwen4expStatus gs = gemm_apply(im.eh_proj_dtype, cache, queues, im.eh_proj, concat,
                                             inpL, 2u * ne, ne, static_cast<std::uint32_t>(rows),
                                             "i04.mtp");
        if (!gs.ok()) {
            ++im.nextn_fail;
            return false;
        }
    }
    // 5) blk.40：复用 run_qwen4exp_layer 的 ATTN 路径（KV/indexer 用会话的 nextn_* 槽）。
    {
        Qwen4expSession view;
        view.max_ctx = session.max_ctx;
        view.n_layer = 1;
        view.position = pos_start;
        view.kv_state = {session.nextn_kv};
        view.indexer_cache = {session.nextn_indexer};
        view.indexer_cache_cpu = {session.nextn_indexer_cpu};
        const HybridStatus ls = run_qwen4exp_layer(cache, queues, pool, plan_, im.mtp_weights, 0,
                                                   view, inpL, resOut, nullptr, T, pos_start,
                                                   "i04.mtp");
        if (!ls.ok()) {
            ++im.nextn_fail;
            return false;
        }
    }
    // 6) hc_head：末位行 → hc_mix（w_inject=0）→ mixed [n_embd]
    {
        const rt::Status cs = rt::moe_copy_bytes(
            cache, queues, resOut, xLast,
            static_cast<std::uint64_t>(T - 1) * hcDim * sizeof(float), 0,
            static_cast<std::uint64_t>(hcDim) * sizeof(float), "i04.mtp");
        if (cs.code != rt::Status::Code::Ok) {
            ++im.nextn_fail;
            return false;
        }
        HcMixParams mp;
        mp.n_embd = ne;
        mp.hc = hc;
        mp.hc_lr = static_cast<std::uint32_t>(im.hc_lr);
        mp.tokens = 1;
        mp.eps = eps;
        HcMixWeights mw;
        mw.w_norm = im.hc_head_norm;
        mw.w_down = im.hc_head_down;
        mw.w_up = im.hc_head_up;
        mw.w_inject = 0;
        mw.down_dtype = im.hc_head_down_dtype;
        mw.up_dtype = im.hc_head_up_dtype;
        const Qwen4expStatus hs = hc_mix(cache, queues, pool, mp, xLast, mw, mixed, 0, nullptr,
                                         "i04.mtp");
        if (!hs.ok()) {
            ++im.nextn_fail;
            return false;
        }
    }
    // 7) output gemv → logits [vocab]
    {
        const Qwen4expStatus gs = gemm_apply(im.output_dtype, cache, queues, im.output, mixed,
                                             logits, ne, vocab, 1, "i04.mtp");
        if (!gs.ok()) {
            ++im.nextn_fail;
            return false;
        }
    }
    // 8) argmax + softmax p_max → 写会话预测槽（position = pos_start + T）
    const float* lg = static_cast<const float*>(logitsP);
    std::int32_t best = 0;
    float bestV = lg[0];
    for (std::uint32_t i = 1; i < vocab; ++i) {
        if (lg[i] > bestV) {
            bestV = lg[i];
            best = static_cast<std::int32_t>(i);
        }
    }
    double sum = 0.0;
    for (std::uint32_t i = 0; i < vocab; ++i) sum += std::exp(static_cast<double>(lg[i] - bestV));
    const float pmax = static_cast<float>(1.0 / sum);
    if (debug_ != nullptr) {
        MtpDebugDump& d = *debug_;
        d.pos_start = pos_start;
        d.tokens = T;
        d.h_input.assign(static_cast<const float*>(hInP),
                         static_cast<const float*>(hInP) + static_cast<std::size_t>(T) * hcDim);
        d.h_norm.assign(static_cast<const float*>(hNormP),
                        static_cast<const float*>(hNormP) + static_cast<std::size_t>(T) * hcDim);
        d.e_norm.resize(static_cast<std::size_t>(T) * ne);
        for (std::uint32_t j = 0; j < T; ++j) {
            std::memcpy(&d.e_norm[static_cast<std::size_t>(j) * ne],
                        static_cast<const float*>(concatP) +
                            (static_cast<std::size_t>(j) * hc) * (2u * ne),
                        static_cast<std::size_t>(ne) * sizeof(float));
        }
        d.concat.assign(static_cast<const float*>(concatP),
                        static_cast<const float*>(concatP) +
                            static_cast<std::size_t>(T) * hc * (2u * ne));
        d.inp_l.assign(static_cast<const float*>(inpLP),
                       static_cast<const float*>(inpLP) + static_cast<std::size_t>(T) * hcDim);
        d.res_hc.assign(static_cast<const float*>(resOutP),
                        static_cast<const float*>(resOutP) + static_cast<std::size_t>(T) * hcDim);
        d.mixed.assign(static_cast<const float*>(mixedP),
                       static_cast<const float*>(mixedP) + ne);
        d.logits.assign(lg, lg + vocab);
    }
    pred->position = pos_start + T;
    pred->token = best;
    pred->confidence = pmax;
    pred->valid = 1;
    return true;
}

DraftBlock MtpDraftSource::draft(const PromptState& st, const Qwen4expPlan& plan,
                                 std::string_view task) {
    (void)task;
    Impl& im = *impl_;
    if (!available()) return DraftBlock{};
    const std::uint32_t P = st.position;
    if (P == 0) return DraftBlock{};
    if (st.tokens_seen.size() != static_cast<std::size_t>(P)) return DraftBlock{};
    if (st.last_hidden_ptr == 0) return DraftBlock{};
    const MtpNextnPred* pred = nullptr;
    for (const auto& e : im.preds) {
        if (e.first == st.last_hidden_ptr) {
            pred = e.second;
            break;
        }
    }
    if (pred == nullptr || pred->valid != 1 || pred->position != P) return DraftBlock{};
    if (pred->token < 0 || pred->token >= im.n_vocab) return DraftBlock{};
    // 主模型 plan 几何必须与侧车一致（防错配）。
    {
        const Qwen4expHparams& hp = plan.hparams();
        const Qwen4expHparams& mp = plan_.hparams();
        if (hp.n_embd != mp.n_embd || hp.hc != mp.hc || hp.hc_lr != mp.hc_lr ||
            hp.n_head != mp.n_head || hp.n_head_kv != mp.n_head_kv ||
            hp.head_dim != mp.head_dim || hp.value_length != mp.value_length ||
            hp.n_expert != mp.n_expert || hp.n_expert_used != mp.n_expert_used ||
            hp.n_ff_exp != mp.n_ff_exp || hp.n_ff_shexp != mp.n_ff_shexp ||
            hp.indexer_head_count != mp.indexer_head_count ||
            hp.indexer_key_length != mp.indexer_key_length ||
            hp.indexer_top_k != mp.indexer_top_k ||
            hp.n_vocab != static_cast<std::uint64_t>(im.n_vocab) ||
            hp.rope_freq_base != mp.rope_freq_base || hp.rope_sections != mp.rope_sections ||
            static_cast<float>(hp.rms_eps) != static_cast<float>(mp.rms_eps)) {
            return DraftBlock{};
        }
    }
    DraftBlock out;
    out.tokens.push_back(pred->token);
    out.confidence.push_back(pred->confidence);
    out.source = name();
    out.block_len = 1;
    return out;
}

bool MtpDraftSource::debug_run_blk40(const float* inp_l_host, std::uint32_t P,
                                     std::vector<float>* res_hc_host) {
    Impl& im = *impl_;
    if (!im.loaded || inp_l_host == nullptr || res_hc_host == nullptr || P == 0 ||
        im.pool == nullptr) {
        return false;
    }
    rt::BufferPool& pool = *im.pool;
    Qwen4expSession tmp;
    if (!open_qwen4exp_session(pool, plan_, P, tmp, "i04.mtp.dbg").ok()) return false;
    const std::uint32_t hcDim = static_cast<std::uint32_t>(im.hc_dim);
    const std::uint64_t bytes = static_cast<std::uint64_t>(P) * hcDim * sizeof(float);
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::BufferId inId = 0, outId = 0;
    void *inP = nullptr, *outP = nullptr;
    rt::Bytes outBytes = 0;
    bool ok = false;
    if (pool.allocate(desc, inId, inP, outBytes, "i04.mtp.dbg").code == rt::Status::Code::Ok) {
        if (pool.allocate(desc, outId, outP, outBytes, "i04.mtp.dbg").code ==
            rt::Status::Code::Ok) {
            std::memcpy(inP, inp_l_host, static_cast<std::size_t>(bytes));
            const HybridStatus ls = run_qwen4exp_layer(*im.cache, *im.queues, pool, plan_,
                                                       im.mtp_weights, 0, tmp, inId, outId,
                                                       nullptr, P, 0, "i04.mtp.dbg");
            if (ls.ok()) {
                res_hc_host->assign(
                    static_cast<const float*>(outP),
                    static_cast<const float*>(outP) + static_cast<std::size_t>(P) * hcDim);
                ok = true;
            }
            pool.release(outId, "i04.mtp.dbg");
        }
        pool.release(inId, "i04.mtp.dbg");
    }
    release_qwen4exp_session(pool, &tmp);
    return ok;
}

}  // namespace engine
