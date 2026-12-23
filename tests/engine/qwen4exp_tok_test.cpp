// tests/engine/qwen4exp_tok_test.cpp —— G00-tok 自测：qwen4exp 主模型 tokenizer。
//
// 权威设计：docs/engine/design/G-engine.md v2 §7.2 G00-tok 行、§11 调用链。
//
// 用例清单（共 14 条）：
//   1. metadata_kv                 词表 248320 / merges 247587 / eos=248046 /
//                                  pad=248044 / add_bos=False / add_eos=False /
//                                  model=gpt2 / pre=qwen4；token_type 计数
//   2. encode_hello                "hello" → [14556]（llama-tokenize 实测）
//   3. encode_mixed_text           "Hello, world! 12345 — 你好，世界！😀" 逐 id
//                                  与 llama-tokenize 一致
//   4. encode_qwen4_combining      "ที่" → [148285]（\p{M} 并入字母段，qwen4 规则）
//   5. encode_whitespace           "  hello\n\nworld  " 逐 id 一致
//   6. encode_empty                空串 → []；decode([]) == ""
//   7. special_tokens              <|im_end|>→248046、<|endoftext|>→248044、
//                                  a<|im_end|>b→[64,248046,65]；
//                                  parse_special=false 时按普通文本 BPE
//   8. decode_roundtrip            decode(encode(s)) == s（中文/emoji/空白/特殊 token）
//   9. decode_special_token_text   decode([248046]) == "<|im_end|>"；多 token 拼接
//  10. errors                      越界 id、缺文件、坏 GGUF magic 拒绝且输出不变
//  11. malformed_utf8_boundaries   畸形 UTF-8（孤立代理项 ED A0 80 / ED B2 80、
//                                  裸 0x80 起始字节、截断 2/3/4 字节、超长编码、
//                                  单字节 0xFF）；断言当前 U+FFFD 口径（除孤立
//                                  代理项外与 llama-tokenize 实测逐 id 一致）
//  12. unused_token_decode         UNUSED(5) 248077 decode → 空串（对齐 llama）
//  13. single_byte_and_emoji       单字节 "a"→[64]、完整 4 字节 😀→[169706]
//  14. encode_add_special          add_special 默认 false；本模型 add_bos/add_eos
//                                  恒 False，两档输出相同
//
// 模型路径：默认主模型 00001 分片，可用环境变量 QWEN4EXP_TOK_MODEL 覆盖。
// 退出码（src/exit_codes.h）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "exit_codes.h"

namespace {

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("PASS %s\n", name.c_str());
        return;
    }
    ++g_failures;
    std::printf("FAIL %s: %s\n", name.c_str(), detail.c_str());
}

std::string idsToString(const std::vector<std::int32_t>& ids) {
    std::string s = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) s += ", ";
        s += std::to_string(ids[i]);
    }
    s += "]";
    return s;
}

const char* modelPath() {
    const char* env = std::getenv("QWEN4EXP_TOK_MODEL");
    if (env != nullptr && env[0] != '\0') return env;
    return QWEN4EXP_TOK_MODEL;
}

const tok::Tokenizer& tokenizer() {
    static tok::Tokenizer t;
    static bool loaded = false;
    if (!loaded) {
        std::string err;
        if (!tok::Tokenizer::loadFromGguf(modelPath(), t, &err)) {
            std::printf("FATAL load tokenizer: %s\n", err.c_str());
            std::exit(a04::kExitTestFailure);
        }
        loaded = true;
    }
    return t;
}

bool encodeEquals(const std::string& text, const std::vector<std::int32_t>& expected,
                  const char* label) {
    std::vector<std::int32_t> ids;
    std::string err;
    if (!tokenizer().encode(text, ids, &err)) {
        report(label, false, "encode 失败: " + err);
        return false;
    }
    if (ids != expected) {
        report(label, false,
               "期望 " + idsToString(expected) + "，实为 " + idsToString(ids));
        return false;
    }
    return true;
}

void test_metadata_kv() {
    const tok::Tokenizer& t = tokenizer();
    std::string failure;
    if (t.vocabSize() != 248320) failure = "vocabSize=" + std::to_string(t.vocabSize());
    else if (t.mergeCount() != 247587) failure = "mergeCount=" + std::to_string(t.mergeCount());
    else if (t.eosId() != 248046) failure = "eos=" + std::to_string(t.eosId());
    else if (t.padId() != 248044) failure = "pad=" + std::to_string(t.padId());
    else if (t.addBos()) failure = "add_bos 应为 false";
    else if (t.addEos()) failure = "add_eos 应为 false";
    else if (t.modelName() != "gpt2") failure = "model=" + t.modelName();
    else if (t.preName() != "qwen4") failure = "pre=" + t.preName();
    else if (t.tokenType(248046) != 3) failure = "248046 应为 CONTROL";
    else if (t.tokenType(14556) != 1) failure = "14556 应为 NORMAL";
    report("metadata_kv", failure.empty(), failure);
}

void test_encode_hello() {
    report("encode_hello", encodeEquals("hello", {14556}, "encode_hello"), "");
}

void test_encode_mixed_text() {
    const std::string text = "Hello, world! 12345 — 你好，世界！😀";
    const std::vector<std::int32_t> expected = {9419, 11, 1814, 0, 220, 16, 17, 18, 19, 20,
                                                1892, 220, 109266, 3709, 96748, 6115, 169706};
    report("encode_mixed_text", encodeEquals(text, expected, "encode_mixed_text"), "");
}

void test_encode_qwen4_combining() {
    // "ที่" = U+0E17 (Lo) + U+0E35 (Mn) + U+0E48 (Mn)：只有把 \p{M} 并进字母段
    // 的 qwen4/QWEN35 预分词才产出单 token 148285（llama-tokenize 实测）。
    const std::string thai = "\xe0\xb8\x97\xe0\xb8\xb5\xe0\xb9\x88";
    bool ok = encodeEquals(thai, {148285}, "encode_qwen4_combining");
    // "é"（预组合 U+00E9）→ [933]；"e" + U+0301（分解）→ [68, 52033]（llama-tokenize 实测）。
    if (ok) ok = encodeEquals("\xc3\xa9", {933}, "encode_qwen4_combining");
    if (ok) ok = encodeEquals("e\xcc\x81", {68, 52033}, "encode_qwen4_combining");
    report("encode_qwen4_combining", ok, "");
}

void test_encode_whitespace() {
    report("encode_whitespace",
           encodeEquals("  hello\n\nworld  ", {220, 23066, 271, 14194, 256},
                        "encode_whitespace"),
           "");
}

void test_encode_empty() {
    std::vector<std::int32_t> ids;
    std::string err;
    std::string failure;
    if (!tokenizer().encode("", ids, &err)) failure = "encode 失败: " + err;
    else if (!ids.empty()) failure = "空串应得空 ids，实为 " + idsToString(ids);
    else {
        std::string text;
        if (!tokenizer().decode(ids, text, &err)) failure = "decode 失败: " + err;
        else if (!text.empty()) failure = "空 ids 应得空串";
    }
    report("encode_empty", failure.empty(), failure);
}

void test_special_tokens() {
    std::string failure;
    std::vector<std::int32_t> ids;
    std::string err;
    if (!tokenizer().encode("<|im_end|>", ids, &err) || ids != std::vector<std::int32_t>{248046})
        failure = "<|im_end|> 应为 [248046]，实为 " + idsToString(ids) + " " + err;
    else if (!tokenizer().encode("<|endoftext|>", ids, &err) ||
             ids != std::vector<std::int32_t>{248044})
        failure = "<|endoftext|> 应为 [248044]，实为 " + idsToString(ids) + " " + err;
    else if (!tokenizer().encode("a<|im_end|>b", ids, &err) ||
             ids != std::vector<std::int32_t>{64, 248046, 65})
        failure = "a<|im_end|>b 应为 [64,248046,65]，实为 " + idsToString(ids) + " " + err;
    else if (!tokenizer().encode("<|im_end|>", ids, &err, /*parse_special=*/false) ||
             ids != std::vector<std::int32_t>{27, 91, 316, 6018, 91, 29})
        failure = "parse_special=false 应得 [27,91,316,6018,91,29]，实为 " + idsToString(ids) +
                  " " + err;
    report("special_tokens", failure.empty(), failure);
}

void test_decode_roundtrip() {
    const std::vector<std::string> samples = {
        "hello",
        "Hello, world! 12345 — 你好，世界！😀",
        "  hello\n\nworld  ",
        "Qwen4 是一个混合架构模型。",
        "\xe0\xb8\x97\xe0\xb8\xb5\xe0\xb9\x88",
        "a<|im_end|>b",
        "<|endoftext|>",
    };
    std::string failure;
    for (const std::string& s : samples) {
        std::vector<std::int32_t> ids;
        std::string err;
        if (!tokenizer().encode(s, ids, &err)) {
            failure = "encode 失败: " + err + " on " + s;
            break;
        }
        std::string back;
        if (!tokenizer().decode(ids, back, &err)) {
            failure = "decode 失败: " + err;
            break;
        }
        if (back != s) {
            failure = "往返不一致: in='" + s + "' out='" + back + "'";
            break;
        }
    }
    report("decode_roundtrip", failure.empty(), failure);
}

void test_decode_special_token_text() {
    std::string failure;
    std::string text;
    std::string err;
    if (!tokenizer().decode({248046}, text, &err)) failure = "decode 失败: " + err;
    else if (text != "<|im_end|>") failure = "decode([248046])='" + text + "'";
    else {
        std::vector<std::int32_t> ids;
        if (!tokenizer().encode("hello world", ids, &err)) failure = "encode 失败: " + err;
        else if (!tokenizer().decode(ids, text, &err)) failure = "decode 失败: " + err;
        else if (text != "hello world") failure = "decode(encode(hello world))='" + text + "'";
    }
    report("decode_special_token_text", failure.empty(), failure);
}

void test_errors() {
    std::string failure;
    std::string err;
    std::string text = "unchanged";
    const std::vector<std::int32_t> bad = {999999};
    if (tokenizer().decode(bad, text, &err)) failure = "越界 id 应失败";
    else if (text != "unchanged") failure = "失败时输出应保持不变";

    if (failure.empty()) {
        tok::Tokenizer t;
        if (tok::Tokenizer::loadFromGguf("/nonexistent/does-not-exist.gguf", t, &err))
            failure = "缺文件应失败";
        else if (err.empty()) failure = "缺文件错误信息为空";
    }
    if (failure.empty()) {
        // 构造坏 magic 的临时 GGUF。
        const std::string badPath = "/tmp/qwen4exp_tok_bad_magic.gguf";
        FILE* f = std::fopen(badPath.c_str(), "wb");
        if (f != nullptr) {
            const unsigned char junk[16] = {'N', 'O', 'P', 'E', 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            std::fwrite(junk, 1, sizeof(junk), f);
            std::fclose(f);
        }
        tok::Tokenizer t;
        if (tok::Tokenizer::loadFromGguf(badPath, t, &err)) failure = "坏 magic 应失败";
        else if (err.find("magic") == std::string::npos) failure = "坏 magic 错误信息不明确: " + err;
        std::remove(badPath.c_str());
    }
    report("errors", failure.empty(), failure);
}

// 畸形 UTF-8：逐 id 期望来自本实现实跑（2026-12-23）与 llama-tokenize 1.1.1
// 对拍。除孤立代理项外，其余畸形输入与 llama-tokenize 逐 id 一致：
//   \x80abc → [5513,13290]；a\xE4\xB8 → [64,9678]；\xF0\x9F\x98 → [55413]；
//   \xC3 → [5513]；\xFF → [5513]；\xC0\xAF → [9678]（llama-tokenize 实测同值）。
// 孤立代理项是已知分歧：llama 把 ED A0 80 当 U+D800 参与 BPE（a<ED A0 80>b →
// [64,169,61084,65]；a<ED B2 80>b → [64,169,110,222,65]），本实现 utf8Decode 拒绝
// 代理码点、按最小非法子序列回 U+FFFD，故得 [64,55413,65]。
// 口径：与 llama 逐 id 一致仅对合法 UTF-8 文本保证。
void test_malformed_utf8_boundaries() {
    bool ok = true;
    ok = encodeEquals(std::string("a\xED\xA0\x80""b"), {64, 55413, 65},
                      "malformed_utf8_boundaries") && ok;
    ok = encodeEquals(std::string("a\xED\xB2\x80""b"), {64, 55413, 65},
                      "malformed_utf8_boundaries") && ok;
    ok = encodeEquals(std::string("\x80""abc"), {5513, 13290},
                      "malformed_utf8_boundaries") && ok;
    ok = encodeEquals(std::string("a\xE4\xB8"), {64, 9678},
                      "malformed_utf8_boundaries") && ok;
    ok = encodeEquals(std::string("\xF0\x9F\x98"), {55413},
                      "malformed_utf8_boundaries") && ok;
    ok = encodeEquals(std::string("\xC3"), {5513}, "malformed_utf8_boundaries") && ok;
    ok = encodeEquals(std::string("\xFF"), {5513}, "malformed_utf8_boundaries") && ok;
    ok = encodeEquals(std::string("\xC0\xAF"), {9678}, "malformed_utf8_boundaries") && ok;
    report("malformed_utf8_boundaries", ok, "");
}

// UNUSED token（token_type=5）：decode 返回空串（对齐 llama.cpp token_to_piece
// 对 UNUSED 的 break→空串，src/llama-vocab.cpp:3713-3733）。CONTROL 仍回字面。
void test_unused_token_decode() {
    std::string failure;
    std::string err;
    std::string piece = "stale";
    if (tokenizer().tokenType(248077) != 5)
        failure = "248077 应为 UNUSED(5)，实为 " + std::to_string(tokenizer().tokenType(248077));
    else if (!tokenizer().decodeToken(248077, piece, &err))
        failure = "decodeToken(248077) 失败: " + err;
    else if (!piece.empty()) failure = "UNUSED token decode 应为空串，实为 '" + piece + "'";
    else {
        std::string text = "stale";
        if (!tokenizer().decode({248077, 248046}, text, &err))
            failure = "decode({248077,248046}) 失败: " + err;
        else if (text != "<|im_end|>") failure = "UNUSED+CONTROL decode='" + text + "'";
    }
    report("unused_token_decode", failure.empty(), failure);
}

void test_single_byte_and_emoji() {
    bool ok = encodeEquals("a", {64}, "single_byte_and_emoji");
    ok = encodeEquals("\xF0\x9F\x98\x80", {169706}, "single_byte_and_emoji") && ok;
    report("single_byte_and_emoji", ok, "");
}

void test_encode_add_special() {
    std::string failure;
    std::vector<std::int32_t> ids;
    std::string err;
    if (tokenizer().addBos() || tokenizer().addEos())
        failure = "本模型 add_bos/add_eos 应恒为 False";
    else if (!tokenizer().encode("hello", ids, &err, /*parse_special=*/true,
                                 /*add_special=*/true))
        failure = "encode(add_special=true) 失败: " + err;
    else if (ids != std::vector<std::int32_t>{14556})
        failure = "add_special=true 应得 [14556]（本模型无 bos/eos），实为 " + idsToString(ids);
    else if (!tokenizer().encode("hello", ids, &err, /*parse_special=*/false,
                                 /*add_special=*/true))
        failure = "encode(add_special=true, parse_special=false) 失败: " + err;
    else if (ids != std::vector<std::int32_t>{14556})
        failure = "add_special=true/parse_special=false 应得 [14556]，实为 " + idsToString(ids);
    report("encode_add_special", failure.empty(), failure);
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> cases = {
        {"metadata_kv", test_metadata_kv},
        {"encode_hello", test_encode_hello},
        {"encode_mixed_text", test_encode_mixed_text},
        {"encode_qwen4_combining", test_encode_qwen4_combining},
        {"encode_whitespace", test_encode_whitespace},
        {"encode_empty", test_encode_empty},
        {"special_tokens", test_special_tokens},
        {"decode_roundtrip", test_decode_roundtrip},
        {"decode_special_token_text", test_decode_special_token_text},
        {"errors", test_errors},
        {"malformed_utf8_boundaries", test_malformed_utf8_boundaries},
        {"unused_token_decode", test_unused_token_decode},
        {"single_byte_and_emoji", test_single_byte_and_emoji},
        {"encode_add_special", test_encode_add_special},
    };

    for (const auto& entry : cases) {
        entry.second();
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
