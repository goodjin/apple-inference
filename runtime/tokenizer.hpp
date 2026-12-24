// runtime/tokenizer.hpp —— G00-tok：qwen4exp 主模型的字节级 BPE 分词/反分词
// （纯 C++20，只用标准库，不依赖 Metal / Python）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §7.2 G00-tok 行、§11 调用链。
//
// 口径（均以主模型 GGUF 的 tokenizer KV 与 llama.cpp 1.1.1 实测为准）：
//   - tokenizer.ggml.model = "gpt2"（字节级 BPE，GPT-2 byte encoder）；
//   - tokenizer.ggml.pre   = "qwen4"：预分词与 llama.cpp 的
//     LLAMA_VOCAB_PRE_TYPE_QWEN35 正则同款（字母段把组合记号 \p{M} 一并
//     吞入：`[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`，标点段 `[^\s\p{L}\p{M}\p{N}]`）；
//     它比 Qwen2 板（`\p{L}+`）多了 \p{M}，实测 "ที่" 在 llama.cpp 里是单 token
//     148285，而 Qwen2 预分词会拆成 [34694, 45596]。本实现按 qwen4 / QWEN35 板。
//   - eos = 248046（<|im_end|>），pad = 248044（<|endoftext|>），add_bos=False，
//     add_eos=False，vocab=248320，merges=247587（KV 实测）。
//   - 特殊 token（token_type=3 CONTROL，如 <|im_end|>/<|endoftext|>）在
//     parse_special=true（默认）时按字面串识别为单个 token（与 llama-tokenize
//     默认行为一致）；parse_special=false 时按普通文本走 BPE。
//   - encode：文本（UTF-8）→ token ids；decode：ids → 原始字节串（字节级可逆，
//     合法 UTF-8 文本 encode 后再 decode 无损往返；CONTROL 等非 NORMAL token
//     的 decode 直接回其字面文本，供 G09 输出 special token 时保留原名）。
//   - 口径边界（评审①/②）：「与 llama-tokenize 逐 id 一致」只对**合法 UTF-8**
//     文本保证。畸形输入（孤立代理项 ED A0 80 / 截断多字节 / 裸 0x80 起始字节
//     等）本实现 utf8Decode 按 Unicode 规则逐字节回 U+FFFD（最小非法子序列），
//     其中孤立代理项与 llama.cpp 有已知分歧：llama.cpp 不拒绝代理码点，把
//     ED A0 80 当 U+D800 参与 BPE（`a<ED A0 80>b` llama=[64,169,61084,65]，
//     本实现=[64,55413,65]）；其余畸形（裸 0x80、截断 2/3/4 字节、超长编码）
//     实测与 llama-tokenize 逐 id 一致（见 selftest malformed_utf8_boundaries）。
//   - UNUSED token（token_type=5）decode：返回空串（对齐 llama.cpp
//     token_to_piece 对 UNUSED 的 `break`→空串，src/llama-vocab.cpp:3713-3733）；
//     CONTROL token 仍返回字面文本。
//   - 加载入口：直接读 GGUF 的 tokenizer KV 段（tokens / merges / token_type /
//     model / pre / eos / padding / add_bos / add_eos）。多分片模型请传含
//     tokenizer KV 的分片（主模型为 00001-of-00003 分片，其余分片没有这些 KV）。
//
// 失败语义：所有入口用 bool 返回 + error 字符串（非空时带可定位信息）；
// encode/decode 失败时输出参数保持调用前内容不变（先算局部结果再 swap）。

#ifndef RT_TOKENIZER_HPP
#define RT_TOKENIZER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tok {

class Tokenizer {
  public:
    // 从 GGUF 文件（含 tokenizer KV 的分片）加载分词器。
    // 成功返回 true 并填充 out；失败返回 false、写 error（out 不变）。
    // 校验：model=="gpt2"、pre=="qwen4"、tokens 非空且无重复、token_type 与
    // tokens 同长（若存在）、merges 每行恰两段且两侧都在词表内。
    static bool loadFromGguf(const std::string& ggufPath, Tokenizer& out,
                             std::string* error = nullptr);

    // 文本 → token ids。parse_special=true 时识别 CONTROL 类特殊 token 字面串。
    // add_special=false（默认，本模型 add_bos/add_eos 均 False）：不自动加
    // bos/eos；add_special=true 时按模型 add_bos 在最前加 bos（无 bos_token_id
    // 则失败）、add_eos 在末尾加 eos。本模型两者均 False，两档输出恒相同。
    bool encode(std::string_view text, std::vector<std::int32_t>& out,
                std::string* error = nullptr, bool parse_special = true,
                bool add_special = false) const;

    // token ids → 字节串。越界 id → 失败；id 可以是特殊 token。
    bool decode(const std::vector<std::int32_t>& ids, std::string& out,
                std::string* error = nullptr) const;

    // 单个 token 的展示文本：NORMAL token 经字节级反编码（UTF-8）；
    // CONTROL 等非 NORMAL token 返回字面文本；UNUSED(5) 返回空串（对齐
    // llama.cpp，见文件头口径边界）。
    bool decodeToken(std::int32_t id, std::string& out,
                     std::string* error = nullptr) const;

    // KV 实测常量与只读元信息。
    std::int32_t eosId() const { return eosId_; }
    std::int32_t padId() const { return padId_; }
    bool addBos() const { return addBos_; }
    bool addEos() const { return addEos_; }
    const std::string& modelName() const { return model_; }
    const std::string& preName() const { return pre_; }
    std::size_t vocabSize() const { return tokens_.size(); }
    std::size_t mergeCount() const { return mergeCount_; }
    std::int32_t tokenType(std::int32_t id) const;

  private:
    // token 类型（GGUF token_type）：1 NORMAL、3 CONTROL、5 UNUSED。
    std::vector<std::string> tokens_;
    std::vector<std::int32_t> tokenType_;
    std::unordered_map<std::string, std::int32_t> tokenToId_;
    // merges 优先级：key = left + '\0' + right → rank（越小越先合并）。
    std::unordered_map<std::string, std::int32_t> mergeRank_;
    std::size_t mergeCount_ = 0;

    // 特殊 token（CONTROL / USER_DEFINED）字面串 → id，按串长降序便于最长匹配。
    std::vector<std::pair<std::string, std::int32_t>> specialTokens_;

    std::string model_;
    std::string pre_;
    std::int32_t eosId_ = -1;
    std::int32_t padId_ = -1;
    std::int32_t bosId_ = -1;
    bool addBos_ = false;
    bool addEos_ = false;

    // GPT-2 字节级字母表：byte → UTF-8 字符串；反向 cpt → byte（-1 不存在）。
    std::string byteToUtf8_[256];
    std::unordered_map<std::uint32_t, int> cptToByte_;

    bool tokenizePlain(std::string_view text, std::vector<std::int32_t>& out,
                       std::string* error) const;
    bool bpePiece(std::string_view pieceUtf8, std::vector<std::int32_t>& out,
                  std::string* error) const;
};

}  // namespace tok

#endif  // RT_TOKENIZER_HPP
