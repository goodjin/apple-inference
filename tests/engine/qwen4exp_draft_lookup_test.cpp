// tests/engine/qwen4exp_draft_lookup_test.cpp —— I03 lookupdraft 自测
// （qwen4exp_draft_lookup_selftest）。
//
// 任务卡 docs/engine/tasks/I.md I03：从已输入 token 查重复片段，有限候选、未命中直接
// 退回。验收：空、重复、边界匹配均不外发未经确认内容。权威设计：docs/engine/design/
// I-engine.md v1 §2.1（DraftBlock）、§3.0（PromptState/DraftSource）、§3.1（lookupdraft）。
//
// 纯 CPU、只用标准库（不链 runtime/Metal，不依赖模型或 spec，无 SKIP）：
//   A. 空/未命中：无历史、尾部不足 n-gram 最小长度、全不重复历史、部分匹配长度 1..n-1
//      （低于阈值 → 空块；阈值降到 r 时同一历史命中）、最小历史 L=n+1；
//   B. 重复：基本重复的候选 = 命中片段之后的 token 序列；候选上限 max_block 截断
//      （1/3/5/8）；历史尾部可用长度不足上限时按实际长度截断；ngram_min=2/8；
//   C. 最长后缀匹配：更长的旧匹配胜过更近的短匹配；长度相同取最近一次出现；
//   D. 周期序列自重叠：[1,2,3] 周期、[4,5] 周期、全同 token（k=1）以及 L=4096 长历史；
//   E. 置信度：hits/(hits+1)（hits=1/2/3/4 与全同长历史）；
//   F. 确定性 + 只读：同输入两跑逐位相同、跨会话调用穿插不污染；tokens_seen/position
//      调用前后逐位不变；
//   G. 隐私红线（验收核心）：两会话不同历史，draft 只取本会话；A 的尾部只在 B 出现过
//      时 A 仍为空块；接口层编译期断言（PromptState 恰 3 字段、tokens_seen 为 const
//      引用、LookupDraftSource trivially copyable 无缓存容器）；运行期 stdout/stderr
//      捕获 0 字节 + 源码扫描无任何输出/日志调用（候选验证前不外发）；
//   H. 非法参数拒收：配置 max_block/ngram_min 越界（0、9、100）→ available()==false、
//      draft 空块；PromptState position != tokens_seen.size()、负 token id → 空块；
//   I. 开关 QWEN4EXP_DRAFT_LOOKUP：默认关（未设置/"0"/"true"/"10"/" 1" → 关；"1" → 开）；
//      关态 draft 空块；require_env=false 显式开启；同进程切换两态；
//   J. 与穷举参考（枚举全部 (p,ℓ)）随机对拍 3000 例（长度 0..40、字母表 1..32、
//      n∈{1,2,3,4}、max_block∈{1,2,3,5,8}、含周期/复制/全同结构）+ L=4096 长历史；
//   K. 多轮连贯（I03 findings N5）：截断到 8 后把候选当作已确认 token 追加进历史，下一轮
//      draft 从新尾部再匹配，锚点衔接正确（5 轮逐轮对显式期望 + 穷举参考）。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp_draft.hpp"
#include "qwen4exp_draft_lookup.hpp"
#include "qwen4exp_plan.hpp"

#include "exit_codes.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

using engine::DraftBlock;
using engine::DraftSource;
using engine::LookupDraftConfig;
using engine::LookupDraftSource;
using engine::PromptState;
using engine::Qwen4expPlan;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_draft_lookup_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_draft_lookup_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_draft_lookup_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

std::string vecStr(const std::vector<std::int32_t>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i != 0) s += ",";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

bool isEmptyBlock(const DraftBlock& b) {
    return b.tokens.empty() && b.confidence.empty() && b.source.empty() && b.block_len == 0;
}

bool blocksBitwiseEqual(const DraftBlock& a, const DraftBlock& b) {
    if (a.tokens != b.tokens) return false;
    if (a.source != b.source) return false;
    if (a.block_len != b.block_len) return false;
    if (a.confidence.size() != b.confidence.size()) return false;
    if (!a.confidence.empty() &&
        std::memcmp(a.confidence.data(), b.confidence.data(),
                    a.confidence.size() * sizeof(float)) != 0) {
        return false;
    }
    return true;
}

// 测试夹具：持有配置好的源与一个空的 plan（lookup 不读 plan；Qwen4expPlan 默认构造
// 不调用任何 out-of-line 符号，纯头文件对象，不链 qwen4exp_plan.cpp）。
struct Fixture {
    mutable LookupDraftSource source;  // draft 非 const 成员；夹具方法保持 const 便于局部用法
    Qwen4expPlan plan;

    explicit Fixture(LookupDraftConfig cfg) : source(cfg) {}

    DraftBlock draft(const std::vector<std::int32_t>& h) const {
        PromptState st{h, 0, static_cast<std::uint32_t>(h.size())};
        return source.draft(st, plan);
    }
    DraftBlock draftWith(const std::vector<std::int32_t>& h, std::uint32_t position,
                         std::int32_t last_hidden_ptr = 0) const {
        PromptState st{h, last_hidden_ptr, position};
        return source.draft(st, plan);
    }
};

LookupDraftConfig explicitCfg(std::uint32_t max_block = engine::kLookupDraftMaxBlock,
                              std::uint32_t ngram_min = engine::kLookupDraftDefaultNgram) {
    LookupDraftConfig c;
    c.max_block = max_block;
    c.ngram_min = ngram_min;
    c.require_env = false;  // 测试显式开启，不依赖进程环境
    return c;
}

// 期望块检查：tokens 逐位相等、confidence 各位 == expect_conf、source=="lookup"、
// block_len==tokens.size()。
std::string checkBlock(const DraftBlock& got, const std::vector<std::int32_t>& expect_tokens,
                       float expect_conf) {
    if (got.source != "lookup") return "source != \"lookup\"（实际 \"" + got.source + "\"）";
    if (got.block_len != got.tokens.size()) return "block_len != tokens.size()";
    if (got.tokens != expect_tokens) {
        return "tokens 不符：期望 " + vecStr(expect_tokens) + " 实际 " + vecStr(got.tokens);
    }
    if (got.block_len != static_cast<std::uint32_t>(expect_tokens.size())) {
        return "block_len 不符";
    }
    if (got.confidence.size() != expect_tokens.size()) return "confidence 长度 != tokens 长度";
    for (std::size_t i = 0; i < got.confidence.size(); ++i) {
        if (std::memcmp(&got.confidence[i], &expect_conf, sizeof(float)) != 0) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "confidence[%zu]=%.9g 期望 %.9g", i,
                          static_cast<double>(got.confidence[i]),
                          static_cast<double>(expect_conf));
            return buf;
        }
    }
    return std::string();
}

// ---------------------------------------------------------------------------
// 穷举参考实现（直接按设计口径，不依赖锚点/向左延伸的优化）：
//   对 ℓ 从 L-1 递减到 n，找所有满足 p+ℓ < L 且 H[p, p+ℓ) == H[L-ℓ, L) 的 p；
//   第一个有匹配的 ℓ 即最长匹配，取 p 最大者（最近一次出现）；候选 = H[p+ℓ, ...) 截断
//   到 max_block；hits = H 中与尾部 n-gram 相同且带后续的出现次数；confidence =
//   hits/(hits+1)。
// ---------------------------------------------------------------------------
struct RefResult {
    bool hit = false;
    std::vector<std::int32_t> tokens;
    float confidence = 0.0f;
    std::uint32_t hits = 0;
    std::size_t match_len = 0;
    std::size_t pos = 0;
};

RefResult referenceLookup(const std::vector<std::int32_t>& h, std::uint32_t n,
                          std::uint32_t max_block) {
    RefResult r;
    const std::size_t L = h.size();
    if (L < static_cast<std::size_t>(n) + 1) return r;
    for (std::int32_t v : h) {
        if (v < 0) return r;
    }
    for (std::size_t len = L - 1;; --len) {
        bool found = false;
        std::size_t bestP = 0;
        for (std::size_t p = 0; p + len < L; ++p) {
            bool eq = true;
            for (std::size_t i = 0; i < len; ++i) {
                if (h[p + i] != h[L - len + i]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                found = true;
                bestP = p;  // 升序遍历，最后留下的是最大的 p
            }
        }
        if (found) {
            r.hit = true;
            r.match_len = len;
            r.pos = bestP;
            const std::size_t cont = bestP + len;
            std::size_t k = L - cont;
            if (k > max_block) k = max_block;
            r.tokens.assign(h.begin() + static_cast<std::ptrdiff_t>(cont),
                            h.begin() + static_cast<std::ptrdiff_t>(cont + k));
            std::uint32_t hits = 0;
            for (std::size_t q = 0; q + n < L; ++q) {
                bool eq = true;
                for (std::size_t i = 0; i < n; ++i) {
                    if (h[q + i] != h[L - n + i]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) ++hits;
            }
            r.hits = hits;
            r.confidence = static_cast<float>(hits) / static_cast<float>(hits + 1u);
            return r;
        }
        if (len == n) break;
    }
    return r;
}

// 参考结果 vs 实现结果对拍。
std::string compareWithReference(const DraftBlock& got, const RefResult& ref) {
    if (!ref.hit) {
        if (!isEmptyBlock(got)) {
            return "参考：未命中（期望空块），实现返回 tokens=" + vecStr(got.tokens);
        }
        return std::string();
    }
    if (got.source != "lookup") return "source != \"lookup\"";
    if (got.block_len != got.tokens.size()) return "block_len != tokens.size()";
    if (got.tokens != ref.tokens) {
        return "tokens 与参考不符：参考 " + vecStr(ref.tokens) + " 实际 " + vecStr(got.tokens);
    }
    if (got.confidence.size() != ref.tokens.size()) return "confidence 长度不符";
    for (float c : got.confidence) {
        if (std::memcmp(&c, &ref.confidence, sizeof(float)) != 0) {
            return "confidence 与参考不符";
        }
    }
    return std::string();
}

// ---------------------------------------------------------------------------
// A. 空/未命中/阈值边界
// ---------------------------------------------------------------------------
void testEmptyAndThreshold() {
    const Fixture fx(explicitCfg());

    // A1 无历史。
    report("empty_no_history", isEmptyBlock(fx.draft({})), "空历史应返回空 DraftBlock");

    // A2 尾部不足 n-gram 最小长度（L = 1..n=4）。
    bool okShort = true;
    std::string whyShort;
    for (std::size_t L = 1; L <= 4 && okShort; ++L) {
        std::vector<std::int32_t> h(L, 7);
        const DraftBlock b = fx.draft(h);
        if (!isEmptyBlock(b)) {
            okShort = false;
            whyShort = "L=" + std::to_string(L) + " 应返回空块，实际 " + vecStr(b.tokens);
        }
    }
    report("empty_tail_shorter_than_ngram", okShort, whyShort);

    // A3 全不重复历史（无锚命中）。
    {
        std::vector<std::int32_t> h;
        for (std::int32_t i = 0; i < 64; ++i) h.push_back(1000 + i);
        report("empty_no_repeat", isEmptyBlock(fx.draft(h)), "全不重复历史应返回空块");
    }

    // A4 最小历史 L = n+1：全同 token → 命中 1 个 token（k=1）。
    {
        const std::vector<std::int32_t> h = {7, 7, 7, 7, 7};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {7}, 0.5f);
        report("min_history_len_n_plus_1_hit", err.empty(), err);
    }

    // A5 ngram_min=1：L=1 → 空；L=2 [5,5] → [5]；L=2 [5,6] → 空。
    {
        const Fixture f1(explicitCfg(8, 1));
        const DraftBlock b0 = f1.draft({5});
        const DraftBlock b1 = f1.draft({5, 5});
        const DraftBlock b2 = f1.draft({5, 6});
        bool ok = isEmptyBlock(b0) && isEmptyBlock(b2);
        std::string why = "ngram_min=1 边界不符";
        if (ok) {
            const std::string err = checkBlock(b1, {5}, 0.5f);
            ok = err.empty();
            why = err;
        }
        report("ngram_min_1_boundary", ok, why);
    }

    // A6 ngram_min=8：L=8 → 空；L=9 全同 → [x]（k=1）。
    {
        const Fixture f8(explicitCfg(8, 8));
        std::vector<std::int32_t> h8(8, 3);
        const DraftBlock b8 = f8.draft(h8);
        std::vector<std::int32_t> h9(9, 3);
        const DraftBlock b9 = f8.draft(h9);
        bool ok = isEmptyBlock(b8);
        std::string why = "L=n=8 应返回空块";
        if (ok) {
            const std::string err = checkBlock(b9, {3}, 0.5f);
            ok = err.empty();
            why = err;
        }
        report("ngram_min_8_boundary", ok, why);
    }

    // A7 部分匹配（后缀匹配长度 r = 1..n-1）低于阈值 → 空块；阈值降到 r → 同一历史命中。
    //    历史 = [300,301, M(r), C(2), 900, M(r)]，M = [200,201,202]；末 r 个 token 在
    //    前面出现过且带后续，但末 n 个 token（含分隔 900 与唯一前缀）从未出现过。
    bool okPartial = true;
    std::string whyPartial;
    std::string infoPartial;
    for (std::uint32_t r = 1; r <= 3 && okPartial; ++r) {
        std::vector<std::int32_t> h = {300, 301};
        for (std::uint32_t i = 0; i < r; ++i) h.push_back(200 + static_cast<std::int32_t>(i));
        h.push_back(210);
        h.push_back(211);
        h.push_back(900);
        for (std::uint32_t i = 0; i < r; ++i) h.push_back(200 + static_cast<std::int32_t>(i));

        // n=4（默认阈值）→ 空块。
        const DraftBlock b4 = fx.draft(h);
        if (!isEmptyBlock(b4)) {
            okPartial = false;
            whyPartial = "r=" + std::to_string(r) + "（<n=4）应返回空块，实际 " +
                         vecStr(b4.tokens);
            break;
        }
        // 阈值降到 r → 命中：锚 M(r) 在 q=2 处，候选 = 命中片段之后 [210,211,900,M(r)]。
        const Fixture fr(explicitCfg(8, r));
        const DraftBlock br = fr.draft(h);
        std::vector<std::int32_t> expect = {210, 211, 900};
        for (std::uint32_t i = 0; i < r; ++i) expect.push_back(200 + static_cast<std::int32_t>(i));
        const std::string err = checkBlock(br, expect, 0.5f);
        if (!err.empty()) {
            okPartial = false;
            whyPartial = "r=" + std::to_string(r) + "：阈值降到 r 时应命中：" + err;
            break;
        }
        infoPartial += "r=" + std::to_string(r) + " 低于阈值空/达阈值命中；";
    }
    report("boundary_partial_match_below_threshold", okPartial, whyPartial,
           okPartial ? infoPartial : std::string());
}

// ---------------------------------------------------------------------------
// B. 重复 + 候选上限截断
// ---------------------------------------------------------------------------
void testRepeatAndTruncation() {
    // B1 基本重复：尾 4 = [1,2,3,4]，早先出现在 q=0，后续 = [5,6,7,8,1,2,3,4]。
    const std::vector<std::int32_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4};
    {
        const Fixture fx(explicitCfg());
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {5, 6, 7, 8, 1, 2, 3, 4}, 0.5f);
        report("repeat_basic_candidate_equals_continuation", err.empty(), err);
    }
    // B2 候选上限 max_block 截断：1/3/5/8。
    {
        bool ok = true;
        std::string why;
        const std::uint32_t caps[] = {1, 3, 5, 8};
        for (std::uint32_t cap : caps) {
            const Fixture fx(explicitCfg(cap));
            const DraftBlock b = fx.draft(h);
            const std::vector<std::int32_t> full = {5, 6, 7, 8, 1, 2, 3, 4};
            std::vector<std::int32_t> expect(full.begin(),
                                             full.begin() + static_cast<std::ptrdiff_t>(cap));
            const std::string err = checkBlock(b, expect, 0.5f);
            if (!err.empty()) {
                ok = false;
                why = "cap=" + std::to_string(cap) + "：" + err;
                break;
            }
        }
        report("repeat_truncated_to_max_block", ok, why);
    }
    // B3 更长的后续仍截断到 8（候选数上限有限）：[1,2,3,4, 10..20, 1,2,3,4]。
    {
        std::vector<std::int32_t> hl = {1, 2, 3, 4};
        for (std::int32_t v = 10; v <= 20; ++v) hl.push_back(v);
        hl.insert(hl.end(), {1, 2, 3, 4});
        const Fixture fx(explicitCfg());
        const DraftBlock b = fx.draft(hl);
        const std::string err = checkBlock(b, {10, 11, 12, 13, 14, 15, 16, 17}, 0.5f);
        report("repeat_long_continuation_capped_at_8", err.empty(), err);
    }
    // B4 历史尾部可用长度不足上限：命中片段后只剩 5 个 token（[9,1,2,3,4]）→ k=5。
    {
        const std::vector<std::int32_t> hs = {1, 2, 3, 4, 9, 1, 2, 3, 4};
        const Fixture fx(explicitCfg());
        const DraftBlock b = fx.draft(hs);
        const std::string err = checkBlock(b, {9, 1, 2, 3, 4}, 0.5f);
        report("repeat_short_continuation_below_cap", err.empty(), err);
    }
    // B5 ngram_min=2：H=[1,2, 9,8,7, 1,2] → 锚 [1,2]@q=0 → [9,8,7,1,2]。
    {
        const std::vector<std::int32_t> h2 = {1, 2, 9, 8, 7, 1, 2};
        const Fixture fx(explicitCfg(8, 2));
        const DraftBlock b = fx.draft(h2);
        const std::string err = checkBlock(b, {9, 8, 7, 1, 2}, 0.5f);
        report("ngram_min_2_hit", err.empty(), err);
    }
    // B6 ngram_min=8：H=[1..8, 100, 1..8] → 锚 1..8@q=0 → [100,1..8]（k=8）。
    {
        std::vector<std::int32_t> h8;
        for (std::int32_t v = 1; v <= 8; ++v) h8.push_back(v);
        h8.push_back(100);
        for (std::int32_t v = 1; v <= 8; ++v) h8.push_back(v);
        const Fixture fx(explicitCfg(8, 8));
        const DraftBlock b = fx.draft(h8);
        const std::string err = checkBlock(b, {100, 1, 2, 3, 4, 5, 6, 7}, 0.5f);
        report("ngram_min_8_hit", err.empty(), err);
    }
}

// ---------------------------------------------------------------------------
// C. 最长后缀匹配 + 平局取最近
// ---------------------------------------------------------------------------
void testLongestMatchAndTieBreak() {
    const Fixture fx(explicitCfg());
    // C1 更长的旧匹配（q=3，ℓ=7，后续 [30,31,1,2,3,4,40,41]）胜过更近的短匹配
    //    （q=9，ℓ=4，后续 [40,41,42,5,6,7,1,2]）。
    {
        const std::vector<std::int32_t> h = {5, 6, 7, 1, 2, 3, 4, 30, 31, 1, 2, 3, 4,
                                             40, 41, 42, 5, 6, 7, 1, 2, 3, 4};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {30, 31, 1, 2, 3, 4, 40, 41}, 2.0f / 3.0f);
        report("longest_match_beats_more_recent_short", err.empty(), err);
    }
    // C2 平局（都只有 ℓ=4）取最近一次出现 q=11 → [7,8,1,2,3,4]。
    {
        const std::vector<std::int32_t> h = {1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 6,
                                             1, 2, 3, 4, 7, 8, 1, 2, 3, 4};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {7, 8, 1, 2, 3, 4}, 0.75f);
        report("tie_break_most_recent_occurrence", err.empty(), err);
    }
    // C3 只取最长匹配：左延伸长度受 q 限制（q=0 时不能向左延伸，ℓ=n）。
    {
        const std::vector<std::int32_t> h = {1, 2, 3, 4, 9, 1, 2, 3, 4};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {9, 1, 2, 3, 4}, 0.5f);
        report("longest_match_left_extension_bounded_by_q0", err.empty(), err);
    }
}

// ---------------------------------------------------------------------------
// D. 周期序列自重叠 + 长历史
// ---------------------------------------------------------------------------
void testPeriodicSelfOverlap() {
    const Fixture fx(explicitCfg());
    // D1 周期 3：H=[1,2,3]×3 + [1,2]，L=11；最长后缀匹配 ℓ=8（q=4）→ 候选 [3,1,2]。
    {
        const std::vector<std::int32_t> h = {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {3, 1, 2}, 2.0f / 3.0f);
        report("periodic_period3_self_overlap", err.empty(), err);
    }
    // D2 周期 2：[4,5]×5，L=10；最长 ℓ=8（q=4）→ 候选 [4,5]。
    {
        std::vector<std::int32_t> h;
        for (int i = 0; i < 10; ++i) h.push_back((i % 2 == 0) ? 4 : 5);
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {4, 5}, 0.75f);
        report("periodic_period2_self_overlap", err.empty(), err);
    }
    // D3 全同 token：最长匹配吃掉全部可延伸前缀 → 只剩 1 个候选 token（k=1）。
    //    L=8：[9]×8；q≤3 全命中（hits=4，conf=4/5=0.8），ℓ 最大在 q=3（ℓ=7）。
    {
        std::vector<std::int32_t> h(8, 9);
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {9}, 0.8f);
        report("periodic_all_same_self_overlap_k1", err.empty(), err);
    }
    // D4 L=4096 长历史（位置越界/大下标）：周期 3 → 候选 [2,3,1]，hits=1364。
    {
        std::vector<std::int32_t> h(4096);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] = static_cast<std::int32_t>(i % 3) + 1;
        const DraftBlock b = fx.draft(h);
        const float conf = 1364.0f / 1365.0f;
        const std::string err = checkBlock(b, {2, 3, 1}, conf);
        report("long_history_4096_period3", err.empty(), err);
    }
    // D5 L=4096 全同：候选 [9]（k=1），hits = L-n = 4092，conf = 4092/4093。
    {
        std::vector<std::int32_t> h(4096, 9);
        const DraftBlock b = fx.draft(h);
        const float conf = 4092.0f / 4093.0f;
        const std::string err = checkBlock(b, {9}, conf);
        report("long_history_4096_all_same", err.empty(), err);
    }
    // D6 L=4096 种植重复：伪随机填充（大范围），把 [100,104) 的 4-gram 复制到尾部；
    //    期望候选 = h[104..112)（8 个），锚只出现 1 次 → conf 0.5。
    {
        std::vector<std::int32_t> h(4096);
        std::uint64_t s = 0x9E3779B97F4A7C15ULL;
        for (std::size_t i = 0; i < h.size(); ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            h[i] = static_cast<std::int32_t>(1000000u + (s >> 33) % 2000000000u);
        }
        for (std::size_t i = 0; i < 4; ++i) h[h.size() - 4 + i] = h[100 + i];
        std::vector<std::int32_t> expect(h.begin() + 104, h.begin() + 112);
        // 测试侧核对锚只出现 1 次（避免伪随机碰撞导致期望不稳）。
        std::uint32_t anchors = 0;
        for (std::size_t q = 0; q + 4 < h.size(); ++q) {
            bool eq = true;
            for (std::size_t i = 0; i < 4; ++i) {
                if (h[q + i] != h[h.size() - 4 + i]) {
                    eq = false;
                    break;
                }
            }
            if (eq) ++anchors;
        }
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, expect, anchors == 1 ? 0.5f : 0.0f);
        report("long_history_4096_planted_repeat", err.empty(),
               err.empty() ? ("anchors=" + std::to_string(anchors)) : err);
    }
}

// ---------------------------------------------------------------------------
// E. 置信度 = 命中频次归一 hits/(hits+1)
// ---------------------------------------------------------------------------
void testConfidenceHitFrequency() {
    // hits=1 → 0.5（重复基本用例已覆盖，这里再显式断言）。
    {
        const Fixture fx(explicitCfg());
        const std::vector<std::int32_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {5, 6, 7, 8, 1, 2, 3, 4}, 0.5f);
        report("confidence_hits1", err.empty(), err);
    }
    // hits=2 → 2/3；最近一次出现 q=5 → 候选 [8,1,2,3,4]。
    {
        const Fixture fx(explicitCfg());
        const std::vector<std::int32_t> h = {1, 2, 3, 4, 9, 1, 2, 3, 4, 8, 1, 2, 3, 4};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {8, 1, 2, 3, 4}, 2.0f / 3.0f);
        report("confidence_hits2", err.empty(), err);
    }
    // hits=3 → 3/4；最近一次出现 q=10 → 候选 [7,1,2,3,4]。
    {
        const Fixture fx(explicitCfg());
        const std::vector<std::int32_t> h = {1, 2, 3, 4, 9, 1, 2, 3, 4, 8,
                                             1, 2, 3, 4, 7, 1, 2, 3, 4};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {7, 1, 2, 3, 4}, 3.0f / 4.0f);
        report("confidence_hits3", err.empty(), err);
    }
    // 候选被 max_block 截断时 confidence 仍与块等长、同值。
    {
        const Fixture fx(explicitCfg(2));
        const std::vector<std::int32_t> h = {1, 2, 3, 4, 9, 1, 2, 3, 4, 8, 1, 2, 3, 4};
        const DraftBlock b = fx.draft(h);
        const std::string err = checkBlock(b, {8, 1}, 2.0f / 3.0f);
        report("confidence_truncated_block_same_length", err.empty(), err);
    }
}

// ---------------------------------------------------------------------------
// F. 确定性 + 只读
// ---------------------------------------------------------------------------
void testDeterminismAndReadOnly() {
    const Fixture fx(explicitCfg());
    std::vector<std::int32_t> h = {5, 6, 7, 1, 2, 3, 4, 30, 31, 1, 2, 3, 4,
                                   40, 41, 42, 5, 6, 7, 1, 2, 3, 4};
    const std::vector<std::int32_t> before = h;
    const std::uint32_t pos = static_cast<std::uint32_t>(h.size());

    PromptState st{h, 0, pos};
    const DraftBlock b1 = fx.source.draft(st, fx.plan);
    const DraftBlock b2 = fx.source.draft(st, fx.plan);
    // 中间穿插另一个会话的调用，再回到本会话 → 仍与第一次逐位相同。
    std::vector<std::int32_t> other = {1, 2, 3, 4, 77, 78, 79, 80, 1, 2, 3, 4};
    const DraftBlock bo = fx.draft(other);
    (void)bo;
    const DraftBlock b3 = fx.source.draft(st, fx.plan);

    bool ok = blocksBitwiseEqual(b1, b2) && blocksBitwiseEqual(b1, b3) && !isEmptyBlock(b1);
    std::string why;
    if (!ok) why = "同输入多次调用结果不逐位相同";
    if (ok && h != before) {
        ok = false;
        why = "draft 改写了 tokens_seen";
    }
    if (ok && st.position != pos) {
        ok = false;
        why = "draft 改写了 PromptState::position";
    }
    report("determinism_two_runs_bitwise_equal", ok, why);

    // 两次独立的源实例（重新构造）结果也逐位相同。
    const Fixture fx2(explicitCfg());
    const DraftBlock b4 = fx2.draft(h);
    const std::string err4 =
        blocksBitwiseEqual(b1, b4) ? std::string() : std::string("新实例结果与旧实例不逐位相同");
    report("determinism_fresh_instance_bitwise_equal", err4.empty(), err4);
}

// ---------------------------------------------------------------------------
// G. 隐私红线
// ---------------------------------------------------------------------------
void testPrivacyRedline() {
    // ---- 编译期证明（接口层拿不到别的会话数据 / 改不了主会话）----
    // G1a PromptState 的 tokens_seen 恰为「const 引用」：draft 只能读、不能写主会话。
    static_assert(std::is_same_v<decltype(PromptState::tokens_seen),
                                 const std::vector<std::int32_t>&>,
                  "PromptState::tokens_seen 必须是 const 引用（只读视图）");
    // G1b PromptState 是只有 3 个字段的聚合：无会话句柄、无其他会话引用/指针。
    //     结构化绑定只能拆出 3 个成员才编译通过（多一个字段即编译失败）。
    static_assert(std::is_aggregate_v<PromptState>, "PromptState 必须是 3 字段聚合");
    {
        std::vector<std::int32_t> v;
        PromptState probe{v, 0, 0};
        const auto& [toks, hidden, position] = probe;
        static_assert(std::is_same_v<std::remove_cvref_t<decltype(toks)>,
                                     std::vector<std::int32_t>>);
        static_assert(std::is_same_v<std::remove_cvref_t<decltype(hidden)>, std::int32_t>);
        static_assert(std::is_same_v<std::remove_cvref_t<decltype(position)>, std::uint32_t>);
        (void)toks;
        (void)hidden;
        (void)position;
    }
    // G1c LookupDraftSource 只占「vptr + 配置 + 校验结果」这点字节：没有 vector/string
    //     等可缓存其他会话数据的容器成员（加一个 std::vector 就会超出上界、编译失败），
    //     跨调用不留任何会话历史。
    static_assert(std::is_final_v<LookupDraftSource>, "LookupDraftSource 应为 final");
    static_assert(sizeof(LookupDraftSource) <= 2 * sizeof(void*) + sizeof(LookupDraftConfig),
                  "LookupDraftSource 只能有配置 + 校验结果，不得持有容器/指针成员");
    // G1d 接口带虚析构（经 DraftSource 基类指针安全释放）。
    static_assert(std::has_virtual_destructor_v<DraftSource>,
                  "DraftSource 需要虚析构");

    // ---- 运行期：两会话隔离 ----
    const Fixture fx(explicitCfg());
    std::vector<std::int32_t> a = {1, 2, 3, 4, 50, 51, 52, 53, 1, 2, 3, 4};
    std::vector<std::int32_t> b = {1, 2, 3, 4, 60, 61, 62, 63, 1, 2, 3, 4};
    const std::vector<std::int32_t> aBefore = a;
    const std::vector<std::int32_t> bBefore = b;

    const DraftBlock aAlone = fx.draft(a);
    const DraftBlock bAlone = fx.draft(b);
    // 穿插调用：A,B,A,B → 各自结果与独跑逐位相同（源无跨会话状态）。
    const DraftBlock a1 = fx.draft(a);
    const DraftBlock b1 = fx.draft(b);
    const DraftBlock a2 = fx.draft(a);
    const DraftBlock b2 = fx.draft(b);

    bool ok = true;
    std::string why;
    const std::string errA = checkBlock(aAlone, {50, 51, 52, 53, 1, 2, 3, 4}, 0.5f);
    const std::string errB = checkBlock(bAlone, {60, 61, 62, 63, 1, 2, 3, 4}, 0.5f);
    if (!errA.empty()) {
        ok = false;
        why = "会话 A：" + errA;
    } else if (!errB.empty()) {
        ok = false;
        why = "会话 B：" + errB;
    } else if (!blocksBitwiseEqual(aAlone, a1) || !blocksBitwiseEqual(aAlone, a2) ||
               !blocksBitwiseEqual(bAlone, b1) || !blocksBitwiseEqual(bAlone, b2)) {
        ok = false;
        why = "穿插调用后结果变化（存在跨会话状态）";
    } else if (a != aBefore || b != bBefore) {
        ok = false;
        why = "draft 改写了某一会话的 tokens_seen";
    }
    report("privacy_two_sessions_isolated", ok, why,
           ok ? "A→[50,51,52,53,1,2,3,4] B→[60,61,62,63,1,2,3,4] 穿插调用逐位不变" : std::string());

    // A 的尾部 n-gram 只在 B 出现过（B 有 [1,2,3,4] 重复），A 自身无重复 → A 必须为空块。
    {
        std::vector<std::int32_t> a2h = {1, 2, 3, 4, 5, 6, 7};
        const DraftBlock ba = fx.draft(a2h);
        const DraftBlock bb = fx.draft(b);
        const bool okIso = isEmptyBlock(ba) && !isEmptyBlock(bb) &&
                           bb.tokens == std::vector<std::int32_t>{60, 61, 62, 63, 1, 2, 3, 4};
        report("privacy_no_cross_session_lookup", okIso,
               okIso ? std::string()
                     : "A 无本会话重复却命中（或 B 受影响）：A=" + vecStr(ba.tokens));
    }

    // ---- 运行期：候选验证前不外发（draft 不写 stdout/stderr 一个字节）----
    {
        std::fflush(stdout);
        std::fflush(stderr);
        FILE* tmpOut = std::tmpfile();
        FILE* tmpErr = std::tmpfile();
        bool okCap = tmpOut != nullptr && tmpErr != nullptr;
        std::string whyCap;
        std::size_t outBytes = 0;
        std::size_t errBytes = 0;
        if (okCap) {
            const int outFd = fileno(stdout);
            const int errFd = fileno(stderr);
            const int savedOut = dup(outFd);
            const int savedErr = dup(errFd);
            if (savedOut < 0 || savedErr < 0) {
                okCap = false;
                whyCap = "dup 失败";
            } else {
                dup2(fileno(tmpOut), outFd);
                dup2(fileno(tmpErr), errFd);
                // 捕获窗口内：命中、未命中、拒收、关态四类调用各一次。
                const DraftBlock hit = fx.draft(a);
                const DraftBlock miss = fx.draft({1, 2, 3, 4, 5});
                const DraftBlock bad = fx.draftWith(a, 3);
                LookupDraftConfig offCfg;
                offCfg.require_env = true;  // 默认关（测试进程未设 env）
                const Fixture fxOff(offCfg);
                const DraftBlock off = fxOff.draft(a);
                (void)hit;
                (void)miss;
                (void)bad;
                (void)off;
                std::fflush(stdout);
                std::fflush(stderr);
                dup2(savedOut, outFd);
                dup2(savedErr, errFd);
                close(savedOut);
                close(savedErr);
                std::fflush(tmpOut);
                std::fflush(tmpErr);
                std::fseek(tmpOut, 0, SEEK_END);
                std::fseek(tmpErr, 0, SEEK_END);
                const long nOut = std::ftell(tmpOut);
                const long nErr = std::ftell(tmpErr);
                outBytes = nOut > 0 ? static_cast<std::size_t>(nOut) : 0;
                errBytes = nErr > 0 ? static_cast<std::size_t>(nErr) : 0;
                if (outBytes != 0 || errBytes != 0) {
                    okCap = false;
                    whyCap = "draft 期间 stdout/stderr 非空（out=" + std::to_string(outBytes) +
                             " err=" + std::to_string(errBytes) + "）";
                }
            }
            std::fclose(tmpOut);
            std::fclose(tmpErr);
        } else {
            whyCap = "tmpfile 失败";
        }
        report("privacy_no_output_during_draft", okCap, whyCap,
               okCap ? "stdout=0 B stderr=0 B（命中/未命中/拒收/关态）" : std::string());
    }

    // ---- 源码扫描：草稿源三个文件去掉注释后不含任何输出/日志/文件写 API ----
    {
        const std::string root = I03_REPO_ROOT;
        const char* files[] = {"/engine/qwen4exp_draft.hpp", "/engine/qwen4exp_draft_lookup.hpp",
                               "/engine/qwen4exp_draft_lookup.cpp"};
        const char* forbidden[] = {"printf", "fprintf", "snprintf", "std::cout", "std::cerr",
                                   "std::clog", "std::endl", "puts(", "fputs", "fwrite",
                                   "fopen", "ofstream", "syslog", "os_log", "perror",
                                   "std::print", "write("};
        bool okScan = true;
        std::string whyScan;
        std::string infoScan;
        for (const char* rel : files) {
            std::ifstream in(root + rel, std::ios::binary);
            if (!in) {
                okScan = false;
                whyScan = std::string("读不到 ") + rel;
                break;
            }
            std::stringstream ss;
            ss << in.rdbuf();
            const std::string raw = ss.str();
            // 去掉 // 行注释后再扫（注释里可以提到这些词做说明，代码里不许出现）。
            std::string code;
            std::istringstream lines(raw);
            std::string line;
            while (std::getline(lines, line)) {
                const std::size_t p = line.find("//");
                if (p != std::string::npos) line.erase(p);
                code += line;
                code += '\n';
            }
            for (const char* bad : forbidden) {
                if (code.find(bad) != std::string::npos) {
                    okScan = false;
                    whyScan = std::string(rel) + " 含输出/日志调用: " + bad;
                    break;
                }
            }
            if (!okScan) break;
            infoScan += std::string(rel) + "=" + std::to_string(raw.size()) + "B ";
        }
        // 扫描非空洞：lookup 实现确实被读到且含 draft 入口。
        if (okScan) {
            std::ifstream in(root + "/engine/qwen4exp_draft_lookup.cpp", std::ios::binary);
            std::stringstream ss;
            ss << in.rdbuf();
            const std::string raw = ss.str();
            if (raw.find("LookupDraftSource::draft") == std::string::npos ||
                raw.find("tokens_seen") == std::string::npos) {
                okScan = false;
                whyScan = "扫描非空洞检查失败（未找到 draft 入口/tokens_seen）";
            }
        }
        report("privacy_source_scan_no_output_apis", okScan, whyScan,
               okScan ? infoScan : std::string());
    }
}

// ---------------------------------------------------------------------------
// H. 非法参数拒收
// ---------------------------------------------------------------------------
void testInvalidArgumentsRejected() {
    // H1 配置越界：max_block/ngram_min = 0、9、100 → 校验失败带原因、available()==false、
    //    draft 空块（即使历史里有明显重复）。
    {
        const std::vector<std::int32_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4};
        bool ok = true;
        std::string why;
        struct Bad {
            std::uint32_t max_block;
            std::uint32_t ngram_min;
            const char* what;
        };
        const Bad bads[] = {{0, 4, "max_block=0"},  {9, 4, "max_block=9"},
                            {100, 4, "max_block=100"}, {8, 0, "ngram_min=0"},
                            {8, 9, "ngram_min=9"},   {8, 100, "ngram_min=100"}};
        for (const Bad& bad : bads) {
            LookupDraftConfig cfg;
            cfg.max_block = bad.max_block;
            cfg.ngram_min = bad.ngram_min;
            cfg.require_env = false;
            std::string reason;
            if (engine::lookup_draft_config_valid(cfg, &reason)) {
                ok = false;
                why = std::string(bad.what) + " 应被校验拒收";
                break;
            }
            if (reason.empty()) {
                ok = false;
                why = std::string(bad.what) + " 拒收未给原因";
                break;
            }
            LookupDraftSource src(cfg);
            if (src.available()) {
                ok = false;
                why = std::string(bad.what) + " available() 应为 false";
                break;
            }
            PromptState st{h, 0, static_cast<std::uint32_t>(h.size())};
            Qwen4expPlan plan;
            const DraftBlock b = src.draft(st, plan);
            if (!isEmptyBlock(b)) {
                ok = false;
                why = std::string(bad.what) + " draft 应返回空块";
                break;
            }
        }
        report("invalid_config_rejected", ok, why);
    }
    // H2 合法边界：max_block 1..8 × ngram_min 1..8 全合法；available()==true（显式开启）；
    //    max_block() 回显配置；name()=="lookup"。
    {
        bool ok = true;
        std::string why;
        for (std::uint32_t mb = 1; mb <= 8 && ok; ++mb) {
            for (std::uint32_t ng = 1; ng <= 8 && ok; ++ng) {
                const LookupDraftConfig cfg = explicitCfg(mb, ng);
                std::string reason;
                if (!engine::lookup_draft_config_valid(cfg, &reason)) {
                    ok = false;
                    why = "合法边界被拒收 mb=" + std::to_string(mb) + " ng=" + std::to_string(ng);
                    break;
                }
                if (!reason.empty()) {
                    ok = false;
                    why = "合法配置写了拒收原因";
                    break;
                }
                LookupDraftSource src(cfg);
                if (!src.available() || src.max_block() != mb || src.name() != "lookup") {
                    ok = false;
                    why = "合法配置 available/max_block/name 不符";
                    break;
                }
            }
        }
        report("valid_config_boundaries_1_to_8", ok, why, ok ? "64 组全合法" : std::string());
    }
    // H3 PromptState 非法：position != tokens_seen.size() → 空块。
    {
        const Fixture fx(explicitCfg());
        const std::vector<std::int32_t> h = {1, 2, 3, 4, 9, 1, 2, 3, 4};  // 合法时命中 [9,1,2,3,4]
        bool ok = true;
        std::string why;
        const std::uint32_t badPos[] = {0, 1, 4, 8, 10, 4096};
        for (std::uint32_t pos : badPos) {
            const DraftBlock b = fx.draftWith(h, pos);
            if (!isEmptyBlock(b)) {
                ok = false;
                why = "position=" + std::to_string(pos) + "（size=9）应返回空块，实际 " +
                      vecStr(b.tokens);
                break;
            }
        }
        // 同一源、同一历史在合法 position 下仍正常命中（拒收不改状态）。
        if (ok) {
            const DraftBlock good = fx.draftWith(h, 9);
            const std::string err = checkBlock(good, {9, 1, 2, 3, 4}, 0.5f);
            if (!err.empty()) {
                ok = false;
                why = "拒收后合法调用失败：" + err;
            }
        }
        report("invalid_prompt_state_position_rejected", ok, why);
    }
    // H4 负 token id（历史任意位置）→ 整段历史拒收、空块。
    {
        const Fixture fx(explicitCfg());
        bool ok = true;
        std::string why;
        const std::vector<std::vector<std::int32_t>> bads = {
            {-1, 1, 2, 3, 4, 9, 1, 2, 3, 4},          // 历史开头
            {1, 2, 3, 4, 9, 1, 2, 3, -5},             // 尾部锚内
            {1, 2, 3, 4, -7, 9, 10, 11, 12, 1, 2, 3, 4},  // 中段（锚可正常命中也要拒收）
        };
        for (std::size_t i = 0; i < bads.size(); ++i) {
            const DraftBlock b = fx.draft(bads[i]);
            if (!isEmptyBlock(b)) {
                ok = false;
                why = "负 token id 用例 " + std::to_string(i) + " 应返回空块，实际 " +
                      vecStr(b.tokens);
                break;
            }
        }
        report("invalid_negative_token_id_rejected", ok, why);
    }
}

// ---------------------------------------------------------------------------
// I. 开关 QWEN4EXP_DRAFT_LOOKUP + 统一接口
// ---------------------------------------------------------------------------
void testEnvSwitchAndInterface() {
    // 保存原环境值，结束时恢复。
    const char* orig = std::getenv("QWEN4EXP_DRAFT_LOOKUP");
    const std::string origVal = orig != nullptr ? std::string(orig) : std::string();
    const bool hadOrig = orig != nullptr;

    const std::vector<std::int32_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4};
    LookupDraftSource srcDefault;  // require_env=true（默认配置）
    Qwen4expPlan plan;

    // 默认配置值照设计 v1 §3.1：max_block=8、ngram_min=4、require_env=true。
    const bool defaultsOk = srcDefault.max_block() == 8 && srcDefault.name() == "lookup" &&
                            srcDefault.config().ngram_min == 4 &&
                            srcDefault.config().max_block == 8 && srcDefault.config().require_env;
    report("default_config_matches_design", defaultsOk, "默认配置应为 max_block=8 ngram_min=4");

    // 未设置 → 关：available()==false、draft 空块（即使历史有重复）。
    unsetenv("QWEN4EXP_DRAFT_LOOKUP");
    {
        PromptState st{h, 0, static_cast<std::uint32_t>(h.size())};
        const DraftBlock b = srcDefault.draft(st, plan);
        const bool ok = !engine::lookup_draft_env_enabled() && !srcDefault.available() &&
                        isEmptyBlock(b);
        report("env_unset_default_off", ok,
               ok ? std::string() : "未设置 QWEN4EXP_DRAFT_LOOKUP 时应关态、返回空块");
    }
    // 非 "1" 值 → 仍关（口径照 QWEN4EXP_PROFILE：只认恰好 "1"）。
    {
        const char* offVals[] = {"0", "true", "10", " 1", "1 ", "on", ""};
        bool ok = true;
        std::string why;
        for (const char* v : offVals) {
            setenv("QWEN4EXP_DRAFT_LOOKUP", v, 1);
            PromptState st{h, 0, static_cast<std::uint32_t>(h.size())};
            if (engine::lookup_draft_env_enabled() || srcDefault.available() ||
                !isEmptyBlock(srcDefault.draft(st, plan))) {
                ok = false;
                why = std::string("值 \"") + v + "\" 应视为关态";
                break;
            }
        }
        report("env_non_1_values_stay_off", ok, why);
    }
    // "1" → 开：available()==true、draft 返回正确候选。
    {
        setenv("QWEN4EXP_DRAFT_LOOKUP", "1", 1);
        PromptState st{h, 0, static_cast<std::uint32_t>(h.size())};
        const DraftBlock b = srcDefault.draft(st, plan);
        const bool avail = engine::lookup_draft_env_enabled() && srcDefault.available();
        const std::string err = avail ? checkBlock(b, {5, 6, 7, 8, 1, 2, 3, 4}, 0.5f)
                                      : std::string("env=1 时 available() 应为 true");
        report("env_1_enables_and_drafts", err.empty(), err);
    }
    // 同进程切换回关：同一实例立刻回到空块（env 每次现读）。
    {
        setenv("QWEN4EXP_DRAFT_LOOKUP", "0", 1);
        PromptState st{h, 0, static_cast<std::uint32_t>(h.size())};
        const bool ok = !srcDefault.available() && isEmptyBlock(srcDefault.draft(st, plan));
        report("env_toggle_back_to_off_same_instance", ok,
               ok ? std::string() : "切回 0 后同一实例应立刻回到空块");
    }
    // require_env=false：显式开启，不受 env 影响（env=0 时仍可用）。
    {
        setenv("QWEN4EXP_DRAFT_LOOKUP", "0", 1);
        const Fixture fx(explicitCfg());
        const bool avail = fx.source.available();
        const DraftBlock b = fx.draft(h);
        const std::string err = avail ? checkBlock(b, {5, 6, 7, 8, 1, 2, 3, 4}, 0.5f)
                                      : std::string("require_env=false 时 available() 应为 true");
        report("explicit_enable_ignores_env", err.empty(), err);
    }
    // 统一接口（DraftSource 基类指针多态调用 + 虚析构）。
    {
        setenv("QWEN4EXP_DRAFT_LOOKUP", "1", 1);
        std::unique_ptr<DraftSource> base =
            std::make_unique<LookupDraftSource>(LookupDraftConfig{});
        PromptState st{h, 0, static_cast<std::uint32_t>(h.size())};
        const DraftBlock b = base->draft(st, plan, "i03.lookup");
        const std::string err = checkBlock(b, {5, 6, 7, 8, 1, 2, 3, 4}, 0.5f);
        const bool metaOk = base->name() == "lookup" && base->max_block() == 8 &&
                            base->available();
        report("draftsource_base_interface", err.empty() && metaOk,
               err.empty() ? (metaOk ? std::string() : "name/max_block/available 不符") : err);
    }

    // 恢复原环境。
    if (hadOrig) {
        setenv("QWEN4EXP_DRAFT_LOOKUP", origVal.c_str(), 1);
    } else {
        unsetenv("QWEN4EXP_DRAFT_LOOKUP");
    }
}

// ---------------------------------------------------------------------------
// J. 与穷举参考随机对拍 + 结构化对拍
// ---------------------------------------------------------------------------
struct Lcg {
    std::uint64_t s;
    explicit Lcg(std::uint64_t seed) : s(seed) {}
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 33);
    }
    std::uint32_t below(std::uint32_t n) { return next() % n; }
};

void testAgainstReference() {
    Lcg rng(0xC0FFEE123456789ULL);
    std::uint32_t cases = 0;
    std::uint32_t hits = 0;
    bool ok = true;
    std::string why;
    // 3000 例：长度 0..40、字母表 1..32、n∈{1,2,3,4}、max_block∈{1,2,3,5,8}。
    const std::uint32_t caps[] = {1, 2, 3, 5, 8};
    for (std::uint32_t iter = 0; iter < 3000 && ok; ++iter) {
        const std::uint32_t L = rng.below(41);
        const std::uint32_t alpha = 1 + rng.below(32);
        const std::uint32_t n = 1 + rng.below(4);
        const std::uint32_t cap = caps[rng.below(5)];
        std::vector<std::int32_t> h(L);
        const std::uint32_t mode = rng.below(4);
        if (mode == 0) {
            for (std::uint32_t i = 0; i < L; ++i) h[i] = static_cast<std::int32_t>(rng.below(alpha));
        } else if (mode == 1) {
            const std::uint32_t period = 1 + rng.below(6);
            for (std::uint32_t i = 0; i < L; ++i) {
                h[i] = static_cast<std::int32_t>((i % period) % alpha);
            }
        } else if (mode == 2) {
            // 复制早先片段（制造重复/自重叠）。
            for (std::uint32_t i = 0; i < L; ++i) h[i] = static_cast<std::int32_t>(rng.below(alpha));
            for (std::uint32_t c = 0; c < 2; ++c) {
                if (L < 4) break;
                const std::uint32_t src = rng.below(L);
                const std::uint32_t len = 1 + rng.below(L - src);
                const std::uint32_t dst = rng.below(L);
                for (std::uint32_t i = 0; i < len && dst + i < L; ++i) h[dst + i] = h[src + i];
            }
        } else {
            const std::int32_t v = static_cast<std::int32_t>(rng.below(alpha));
            for (std::uint32_t i = 0; i < L; ++i) h[i] = v;
        }

        const Fixture fx(explicitCfg(cap, n));
        const DraftBlock got = fx.draft(h);
        const RefResult ref = referenceLookup(h, n, cap);
        if (ref.hit) ++hits;
        const std::string err = compareWithReference(got, ref);
        if (!err.empty()) {
            ok = false;
            why = "iter=" + std::to_string(iter) + " L=" + std::to_string(L) + " n=" +
                  std::to_string(n) + " cap=" + std::to_string(cap) + " mode=" +
                  std::to_string(mode) + "：" + err;
        }
        ++cases;
    }
    report("randomized_against_bruteforce_reference", ok, why,
           ok ? ("cases=" + std::to_string(cases) + " hits=" + std::to_string(hits)) : std::string());

    // 结构化：周期 p=1..7 × L∈{16,31,64,127} × n∈{1,2,3,4} 对拍参考。
    bool okStruct = true;
    std::string whyStruct;
    std::uint32_t structCases = 0;
    for (std::uint32_t p = 1; p <= 7 && okStruct; ++p) {
        const std::uint32_t lens[] = {16, 31, 64, 127};
        for (std::uint32_t L : lens) {
            for (std::uint32_t n = 1; n <= 4 && okStruct; ++n) {
                std::vector<std::int32_t> h(L);
                for (std::uint32_t i = 0; i < L; ++i) h[i] = static_cast<std::int32_t>(i % p);
                const Fixture fx(explicitCfg(8, n));
                const std::string err =
                    compareWithReference(fx.draft(h), referenceLookup(h, n, 8));
                if (!err.empty()) {
                    okStruct = false;
                    whyStruct = "p=" + std::to_string(p) + " L=" + std::to_string(L) + " n=" +
                                std::to_string(n) + "：" + err;
                }
                ++structCases;
            }
        }
    }
    report("periodic_structured_against_reference", okStruct, whyStruct,
           okStruct ? ("cases=" + std::to_string(structCases)) : std::string());
}

// ---------------------------------------------------------------------------
// K. 多轮连贯（I03 findings N5）：截断到 8 后下一轮从截断处再匹配
// ---------------------------------------------------------------------------
void testMultiRoundTruncationContinuity() {
    const Fixture fx(explicitCfg());
    // 历史 = [1,2,3,4] + 20 个后续 token（10..29）+ 尾部锚 [1,2,3,4]。后续 20 个 token 超过
    // max_block=8，须分 3 轮取完（8+8+4）；第 4/5 轮进入下一周期（锚出现 2 次 → conf 2/3）。
    std::vector<std::int32_t> h = {1, 2, 3, 4};
    for (std::int32_t v = 10; v <= 29; ++v) h.push_back(v);
    h.insert(h.end(), {1, 2, 3, 4});

    struct Round {
        std::vector<std::int32_t> tokens;
        float conf;
    };
    const std::vector<Round> expect = {
        {{10, 11, 12, 13, 14, 15, 16, 17}, 0.5f},         // 第 1 轮：锚 [1,2,3,4]，截断到 8
        {{18, 19, 20, 21, 22, 23, 24, 25}, 0.5f},         // 第 2 轮：锚 [14,15,16,17] 左延伸 ℓ=12
        {{26, 27, 28, 29, 1, 2, 3, 4}, 0.5f},             // 第 3 轮：ℓ=20，取完 20 个后续
        {{10, 11, 12, 13, 14, 15, 16, 17}, 2.0f / 3.0f},  // 第 4 轮：周期续接，锚出现 2 次
        {{18, 19, 20, 21, 22, 23, 24, 25}, 2.0f / 3.0f},  // 第 5 轮：ℓ=36
    };

    bool ok = true;
    std::string why;
    std::string trace;
    for (std::size_t r = 0; r < expect.size() && ok; ++r) {
        const DraftBlock got = fx.draft(h);
        // (a) 显式期望（候选切片 + confidence + source/block_len）。
        const std::string err = checkBlock(got, expect[r].tokens, expect[r].conf);
        if (!err.empty()) {
            ok = false;
            why = "第 " + std::to_string(r + 1) + " 轮：" + err;
            break;
        }
        // (b) 与穷举参考对拍（同一历史）。
        const std::string errRef = compareWithReference(got, referenceLookup(h, 4, 8));
        if (!errRef.empty()) {
            ok = false;
            why = "第 " + std::to_string(r + 1) + " 轮参考对拍：" + errRef;
            break;
        }
        // (c) 模拟引擎：验证确认后把候选追加进已确认历史，下一轮从新尾部再匹配。
        h.insert(h.end(), got.tokens.begin(), got.tokens.end());
        trace += "r" + std::to_string(r + 1) + "=k" + std::to_string(got.block_len) + " L=" +
                 std::to_string(h.size()) + "；";
    }
    report("multiround_truncation_then_next_draft_continues", ok, why,
           ok ? ("5 轮：" + trace) : std::string());
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("[qwen4exp_draft_lookup_selftest] I03 lookupdraft selftest（纯 CPU，无模型依赖）\n");
    testEmptyAndThreshold();
    testRepeatAndTruncation();
    testLongestMatchAndTieBreak();
    testPeriodicSelfOverlap();
    testConfidenceHitFrequency();
    testDeterminismAndReadOnly();
    testPrivacyRedline();
    testInvalidArgumentsRejected();
    testEnvSwitchAndInterface();
    testAgainstReference();
    testMultiRoundTruncationContinuity();
    std::printf("[qwen4exp_draft_lookup_selftest] summary: ran=%d failures=%d skipped=0\n", g_ran,
                g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
