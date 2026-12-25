// src/qwen4exp_prefix_fp.hpp —— J-wire：serve 侧前缀指纹构造函数（J02 N1 调用方契约落实）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §3.1（key 与守卫）；J02 报告 §N1（调用方
// 契约：domain/model/templ 必须覆盖所有会改变数值/输入 token 序列/位置语义的要素）。
// 本头文件只做「确定性字符串构造」，纯头文件、无状态、不读 env：
//
//   model 指纹 = "qwen4exp-spec-md5:" + MD5(spec.json 原文字节)
//     —— 与 H07 tune 表 fingerprint.spec_md5（`.runs/G01/qwen4-main.spec.json` 的
//        MD5 = 6eb106dd78d9a1f48aed2c8a5f67e14f）同源同算法（RFC 1321 MD5，小写 hex）。
//     spec.json 覆盖 ModelSpec 架构（层数/层型/hparams/张量表：tensor 名/shape/dtype
//     /量化类型）与 tokenizer 段——任何改变数值的模型侧要素变化都会改变 spec 字节。
//
//   templ 指纹 = 固定要素清单拼接（顺序写死，见 prefix_templ_fingerprint）：
//     1. prompt 模板：serve 的 chat 拼接规则 "<role>: <content>\n"，role ∈
//        {system,user,assistant}（chat=role-colon；roles 列表；join 分隔符）；
//     2. tokenizer：qwen4 字节级 BPE（GGUF 词表 + 合并规则），encode 口径
//        parse_special=1 / add_special=0（tok::Tokenizer 版本串写死为 qwen4-bpe-gguf-v1）；
//     3. BOS/EOS 规则：不自动加 BOS/EOS（bos=0/eos=0），eos_id = 服务实际用的 EOS；
//     4. PLE n-gram 配置：ple_ngram_size / ple_heads_per_ngram / ple_conv_kernel /
//        ple_eos_token_id（来自 plan.hparams()）；
//     5. KV/indexer dtype：f32（当前单一精度；precision 字段常量占位 0，与 J02 N3 一致）。
//     任一要素变化 → templ 字符串变化 → 不同指纹树 → lookup 返回 fingerprint_miss。
//     （任一项拿不准时宁可多并入一个版本串：templ 开头带 serve-templ-v1 版本号。）
#ifndef A04_QWEN4EXP_PREFIX_FP_HPP
#define A04_QWEN4EXP_PREFIX_FP_HPP

#include "qwen4exp_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace a04 {
namespace serve {

// RFC 1321 MD5（小写 hex，32 字符）。纯函数、可重入；用于 spec.json 内容指纹。
inline std::string md5_hex(std::string_view data) {
    static const std::uint32_t k[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au,
        0xa8304613u, 0xfd469501u, 0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
        0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u, 0xf61e2562u, 0xc040b340u,
        0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
        0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u,
        0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
        0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u, 0x289b7ec6u, 0xeaa127fau,
        0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
        0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u,
        0xffeff47du, 0x85845dd1u, 0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
        0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};
    static const std::uint32_t s[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17,
                                        22, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,
                                        14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4,
                                        11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
                                        6, 10, 15, 21};
    auto rotl = [](std::uint32_t v, std::uint32_t n) -> std::uint32_t {
        return (v << n) | (v >> (32u - n));
    };
    std::string msg(data);
    const std::uint64_t bitLen = static_cast<std::uint64_t>(data.size()) * 8u;
    msg.push_back(static_cast<char>(0x80));
    while ((msg.size() % 64u) != 56u) msg.push_back('\0');
    for (int i = 0; i < 8; ++i) {
        msg.push_back(static_cast<char>((bitLen >> (8 * i)) & 0xffu));
    }
    std::uint32_t a0 = 0x67452301u, b0 = 0xefcdab89u, c0 = 0x98badcfeu, d0 = 0x10325476u;
    for (std::size_t off = 0; off < msg.size(); off += 64u) {
        std::uint32_t M[16];
        for (int i = 0; i < 16; ++i) {
            const std::size_t p = off + static_cast<std::size_t>(i) * 4u;
            M[i] = static_cast<std::uint32_t>(static_cast<unsigned char>(msg[p])) |
                   (static_cast<std::uint32_t>(static_cast<unsigned char>(msg[p + 1])) << 8) |
                   (static_cast<std::uint32_t>(static_cast<unsigned char>(msg[p + 2])) << 16) |
                   (static_cast<std::uint32_t>(static_cast<unsigned char>(msg[p + 3])) << 24);
        }
        std::uint32_t A = a0, B = b0, C = c0, D = d0;
        for (int i = 0; i < 64; ++i) {
            std::uint32_t F = 0;
            int g = 0;
            if (i < 16) {
                F = (B & C) | (~B & D);
                g = i;
            } else if (i < 32) {
                F = (D & B) | (~D & C);
                g = (5 * i + 1) % 16;
            } else if (i < 48) {
                F = B ^ C ^ D;
                g = (3 * i + 5) % 16;
            } else {
                F = C ^ (B | ~D);
                g = (7 * i) % 16;
            }
            F = F + A + k[i] + M[g];
            A = D;
            D = C;
            C = B;
            B = B + rotl(F, s[i]);
        }
        a0 += A;
        b0 += B;
        c0 += C;
        d0 += D;
    }
    static const char* hex = "0123456789abcdef";
    std::string out;
    out.reserve(32);
    const std::uint32_t words[4] = {a0, b0, c0, d0};
    for (std::uint32_t w : words) {
        for (int i = 0; i < 4; ++i) {
            const unsigned byte = (w >> (8 * i)) & 0xffu;
            out.push_back(hex[byte >> 4]);
            out.push_back(hex[byte & 0x0fu]);
        }
    }
    return out;
}

// 模型指纹（J02 N1）：spec.json 原文 MD5，前缀写死 "qwen4exp-spec-md5:"（与 H07 同源）。
inline std::string prefix_model_fingerprint_from_spec(std::string_view spec_bytes) {
    return "qwen4exp-spec-md5:" + md5_hex(spec_bytes);
}

// 模板指纹（J02 N1）：固定要素清单拼接（见文件头；顺序/字面量写死，改要素即改版本）。
inline std::string prefix_templ_fingerprint(const engine::Qwen4expHparams& hp,
                                            std::int32_t eos_id) {
    std::string t = "serve-templ-v1";
    t += "|chat=role-colon";
    t += "|roles=system,user,assistant";
    t += "|join=LF";
    t += "|tok=qwen4-bpe-gguf-v1";
    t += "|parse_special=1";
    t += "|add_special=0";
    t += "|bos=0";
    t += "|eos=0";
    t += "|eos_id=" + std::to_string(eos_id);
    t += "|ple=ngram:" + std::to_string(hp.ple_ngram_size) +
         ",heads_per_ngram:" + std::to_string(hp.ple_heads_per_ngram) +
         ",conv:" + std::to_string(hp.ple_conv_kernel) +
         ",eos:" + std::to_string(hp.ple_eos_token_id);
    t += "|kv=f32";
    t += "|idx=f32";
    return t;
}

}  // namespace serve
}  // namespace a04

#endif  // A04_QWEN4EXP_PREFIX_FP_HPP
