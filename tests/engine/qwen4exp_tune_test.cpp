// tests/engine/qwen4exp_tune_test.cpp —— H07 tune 验收自测（h07_tune_selftest）。
//
// 权威设计：docs/engine/design/H-engine.md v2 §4.1 开关矩阵 / §4.2 回退语义 /
// §5.1 分尺寸决策表 / §7；任务卡 docs/engine/tasks/H.md H07 行。
//
// 覆盖（纯 CPU，不碰 GPU / 真模型）：
//   - 候选表加载/保存往返（仓库数据文件 engine/qwen4exp_tune_table.json）与非法输入拒收；
//   - 档位解析（decode_t1 / prefill_t5 / prefill_t64 / prefill_t256）；
//   - 表项级 override（逐项可关闭：QWEN4EXP_TUNE_OFF / ON / ALL_OFF / SIZE）；
//   - 组合写 env（9 个开关显式 1/0 + H06_MIN_TOKENS）与全关 = G10 路径；
//   - 前 16 步 token 逐 id 对拍；
//   - 失配自动降级全关（故障注入：组合产出与基线不一致的 token → 切回 G10 结果）；
//   - 候选表内容约束（4 档齐全、留出集 ≥5 条覆盖三档、禁用清单非空）。
//
// 退出码（src/exit_codes.h，不改）：0=全过、4=有失败、5=无用例。
#include "qwen4exp_tune.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

#include "exit_codes.h"

namespace {

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[h07_tune_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[h07_tune_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

// ---- env 保存/恢复 ----
const char* const kTuneEnvNames[] = {
    "QWEN4EXP_H02_PACK", "QWEN4EXP_H03_FUSE_HC", "QWEN4EXP_H03_FUSE_GATE",
    "QWEN4EXP_H03_FUSE_RESNORM", "QWEN4EXP_H03_FUSE_ROPE_CACHE",
    "QWEN4EXP_H03_FUSE_OUTARGMAX", "QWEN4EXP_H04_SIMDGROUP", "QWEN4EXP_H05_BATCH",
    "QWEN4EXP_H06_GROUP", "QWEN4EXP_H06_MIN_TOKENS", "QWEN4EXP_TUNE_OFF",
    "QWEN4EXP_TUNE_ON", "QWEN4EXP_TUNE_ALL_OFF", "QWEN4EXP_TUNE_SIZE",
};

struct EnvGuard {
    std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved;
    EnvGuard() {
        for (const char* n : kTuneEnvNames) save(n);
    }
    void save(const char* name) {
        const char* v = std::getenv(name);
        saved.push_back({name, {v != nullptr, v != nullptr ? std::string(v) : std::string()}});
    }
    ~EnvGuard() {
        for (auto& e : saved) {
            if (e.second.first) {
                setenv(e.first.c_str(), e.second.second.c_str(), 1);
            } else {
                unsetenv(e.first.c_str());
            }
        }
    }
};

void clearTuneEnv() {
    for (const char* n : kTuneEnvNames) unsetenv(n);
}

std::string envOf(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string("<unset>");
}

bool allSwitchesAre(const char* value) {
    for (int i = 0; i < engine::kTuneSwitchCount; ++i) {
        const std::string got = envOf(engine::tuneSwitchEnv(static_cast<engine::TuneSwitch>(i)));
        if (got != value) return false;
    }
    return true;
}

std::string tempPath(const char* tag) {
    return std::string("/tmp/h07_tune_selftest_") + std::to_string(getpid()) + "_" + tag;
}

bool writeText(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(f);
}

engine::TuneCombo comboOf(std::initializer_list<engine::TuneSwitch> on) {
    engine::TuneCombo c = engine::tuneComboAllOff();
    for (auto sw : on) c[static_cast<int>(sw)] = 1;
    return c;
}

bool comboEquals(const engine::TuneCombo& a, const engine::TuneCombo& b) {
    return a == b;
}

const char* kTablePath = H07_TUNE_TABLE;

// ---------------------------------------------------------------------------
// 1. 候选表加载 + 内容约束
// ---------------------------------------------------------------------------
void test_table_load() {
    engine::TuneTable t;
    std::string err;
    const bool loaded = engine::loadTuneTable(kTablePath, t, &err);
    if (!loaded) {
        report("h07_table_load", false, "加载失败: " + err);
        return;
    }
    std::string why;
    if (t.version != 1) why = "version != 1";
    for (int i = 0; i < engine::kTuneSizeCount && why.empty(); ++i) {
        const engine::TuneEntry& e = t.entries[static_cast<std::size_t>(i)];
        if (!e.present) {
            why = std::string("缺档位 ") + engine::tuneSizeKey(static_cast<engine::TuneSize>(i));
        } else if (e.tokens != engine::tuneSizeTokens(static_cast<engine::TuneSize>(i))) {
            why = std::string("档位 tokens 不符: ") + engine::tuneSizeKey(static_cast<engine::TuneSize>(i));
        } else if (e.label.empty()) {
            why = std::string("档位缺 label: ") + engine::tuneSizeKey(static_cast<engine::TuneSize>(i));
        } else if (engine::tuneComboIsAllOff(e.combo)) {
            why = std::string("推荐档位组合不应全关: ") + engine::tuneSizeKey(static_cast<engine::TuneSize>(i));
        }
    }
    if (why.empty() && (t.fingerprint.specMd5.size() != 32 ||
                        t.fingerprint.specMd5.find_first_not_of("0123456789abcdef") != std::string::npos)) {
        why = "fingerprint.spec_md5 缺失或非 32 位十六进制";
    }
    if (why.empty() && t.banned.empty()) why = "禁用清单为空";
    if (why.empty() && t.holdout.size() < 5) why = "留出集少于 5 条";
    bool hasDecode = false, hasT64 = false, hasT256 = false, hasT5 = false;
    for (const auto& p : t.holdout) {
        if (p.id.empty() || p.text.empty()) why = "留出集条目缺 id/text";
        if (p.maxTokens < 1) why = "留出集条目 max_tokens < 1";
        if (p.text == "hello" || p.text == "hello world how are you") {
            why = "留出集不得使用开发期 prompt: " + p.id;
        }
        if (p.size == engine::TuneSize::DecodeT1) hasDecode = true;
        if (p.size == engine::TuneSize::PrefillT5) hasT5 = true;
        if (p.size == engine::TuneSize::PrefillT64) hasT64 = true;
        if (p.size == engine::TuneSize::PrefillT256) hasT256 = true;
    }
    if (why.empty() && !(hasDecode && hasT64 && hasT256)) {
        why = "留出集未覆盖 decode_t1 / prefill_t64 / prefill_t256 三档";
    }
    for (std::size_t i = 0; i < t.holdout.size() && why.empty(); ++i) {
        for (std::size_t j = i + 1; j < t.holdout.size(); ++j) {
            if (t.holdout[i].id == t.holdout[j].id) why = "留出集 id 重复: " + t.holdout[i].id;
        }
    }
    (void)hasT5;
    report("h07_table_load", why.empty(),
           why + " (entries=" + std::to_string(engine::kTuneSizeCount) +
               " holdout=" + std::to_string(t.holdout.size()) +
               " banned=" + std::to_string(t.banned.size()) + ")");
}

// ---------------------------------------------------------------------------
// 2. 保存/加载往返
// ---------------------------------------------------------------------------
void test_table_roundtrip() {
    engine::TuneTable t;
    std::string err;
    if (!engine::loadTuneTable(kTablePath, t, &err)) {
        report("h07_table_roundtrip", false, "加载失败: " + err);
        return;
    }
    const std::string p1 = tempPath("rt1.json");
    const std::string p2 = tempPath("rt2.json");
    std::string why;
    if (!engine::saveTuneTable(p1, t, &err)) {
        report("h07_table_roundtrip", false, "保存失败: " + err);
        return;
    }
    engine::TuneTable t2;
    if (!engine::loadTuneTable(p1, t2, &err)) {
        report("h07_table_roundtrip", false, "重载失败: " + err);
        return;
    }
    const std::string j1 = engine::tuneTableToJson(t);
    const std::string j2 = engine::tuneTableToJson(t2);
    if (j1 != j2) why = "save→load→toJson 不稳定";
    if (why.empty() && !engine::saveTuneTable(p2, t2, &err)) why = "二次保存失败: " + err;
    if (why.empty()) {
        std::ifstream a(p1, std::ios::binary), b(p2, std::ios::binary);
        const std::string sa((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
        const std::string sb((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
        if (sa != sb) why = "两次保存字节不同";
        if (sa.find("decode_t1") == std::string::npos || sa.find("prefill_t256") == std::string::npos) {
            why = "保存内容缺档位键";
        }
    }
    if (why.empty()) {
        for (int i = 0; i < engine::kTuneSizeCount; ++i) {
            const auto& a = t.entries[static_cast<std::size_t>(i)];
            const auto& b = t2.entries[static_cast<std::size_t>(i)];
            if (a.present != b.present || a.tokens != b.tokens || a.label != b.label ||
                a.combo != b.combo || a.minTokens != b.minTokens || a.note != b.note) {
                why = std::string("往返后档位内容不同: ") +
                      engine::tuneSizeKey(static_cast<engine::TuneSize>(i));
                break;
            }
        }
        if (why.empty() && (t.banned.size() != t2.banned.size() ||
                            t.holdout.size() != t2.holdout.size())) {
            why = "往返后 banned/holdout 条数不同";
        }
        if (why.empty() && (t.fingerprint.specMd5 != t2.fingerprint.specMd5 ||
                            t.fingerprint.model != t2.fingerprint.model ||
                            t.fingerprint.device != t2.fingerprint.device ||
                            t.fingerprint.builtFrom != t2.fingerprint.builtFrom ||
                            t.fingerprint.maxCtx != t2.fingerprint.maxCtx)) {
            why = "往返后 fingerprint 不同";
        }
        for (std::size_t i = 0; i < t.holdout.size() && why.empty(); ++i) {
            if (t.holdout[i].id != t2.holdout[i].id || t.holdout[i].text != t2.holdout[i].text ||
                t.holdout[i].size != t2.holdout[i].size ||
                t.holdout[i].maxTokens != t2.holdout[i].maxTokens ||
                t.holdout[i].lang != t2.holdout[i].lang ||
                t.holdout[i].domain != t2.holdout[i].domain) {
                why = "往返后留出集条目不同: " + t.holdout[i].id;
            }
        }
    }
    std::remove(p1.c_str());
    std::remove(p2.c_str());
    report("h07_table_roundtrip", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 3. 非法表拒收
// ---------------------------------------------------------------------------
void test_table_reject() {
    struct Case {
        const char* name;
        std::string json;
    };
    const std::string good =
        "{\"version\":1,\"sizes\":{\"decode_t1\":{\"tokens\":1,\"label\":\"x\","
        "\"combo\":{\"H05_BATCH\":1},\"min_tokens\":8}}}";
    std::vector<Case> cases = {
        {"syntax", "{\"version\":1,"},
        {"root_array", "[]"},
        {"no_version", "{\"sizes\":{}}"},
        {"bad_version", "{\"version\":2,\"sizes\":{}}"},
        {"version_string", "{\"version\":\"1\",\"sizes\":{}}"},
        {"no_sizes", "{\"version\":1}"},
        {"unknown_size", "{\"version\":1,\"sizes\":{\"decode_t2\":{\"tokens\":1,\"combo\":{}}}}"},
        {"missing_tokens", "{\"version\":1,\"sizes\":{\"decode_t1\":{\"label\":\"x\",\"combo\":{}}}}"},
        {"zero_tokens", "{\"version\":1,\"sizes\":{\"decode_t1\":{\"tokens\":0,\"combo\":{}}}}"},
        {"unknown_switch",
         "{\"version\":1,\"sizes\":{\"decode_t1\":{\"tokens\":1,\"combo\":{\"H99\":1}}}}"},
        {"combo_value_2",
         "{\"version\":1,\"sizes\":{\"decode_t1\":{\"tokens\":1,\"combo\":{\"H05_BATCH\":2}}}}"},
        {"combo_value_bool",
         "{\"version\":1,\"sizes\":{\"decode_t1\":{\"tokens\":1,\"combo\":{\"H05_BATCH\":true}}}}"},
        {"combo_not_object",
         "{\"version\":1,\"sizes\":{\"decode_t1\":{\"tokens\":1,\"combo\":[]}}}"},
        {"min_tokens_negative",
         "{\"version\":1,\"sizes\":{\"decode_t1\":{\"tokens\":1,\"combo\":{},\"min_tokens\":-1}}}"},
        {"banned_no_reason", "{\"version\":1,\"sizes\":{},\"banned\":[{\"name\":\"x\"}]}"},
        {"holdout_unknown_size",
         "{\"version\":1,\"sizes\":{},\"holdout\":{\"prompts\":[{\"id\":\"p\",\"size\":\"x\","
         "\"text\":\"t\"}]}}"},
        {"holdout_no_text",
         "{\"version\":1,\"sizes\":{},\"holdout\":{\"prompts\":[{\"id\":\"p\",\"size\":\"decode_t1\"}]}}"},
        {"duplicate_key",
         "{\"version\":1,\"version\":1,\"sizes\":{}}"},
        {"fingerprint_not_object", "{\"version\":1,\"fingerprint\":[],\"sizes\":{}}"},
        {"fingerprint_bad_md5",
         "{\"version\":1,\"fingerprint\":{\"spec_md5\":\"xyz\"},\"sizes\":{}}"},
        {"fingerprint_short_md5",
         "{\"version\":1,\"fingerprint\":{\"spec_md5\":\"abc\"},\"sizes\":{}}"},
        {"fingerprint_non_string",
         "{\"version\":1,\"fingerprint\":{\"spec_md5\":123},\"sizes\":{}}"},
    };
    std::string why;
    {
        engine::TuneTable t;
        std::string err;
        if (!engine::parseTuneTable(good, t, &err) || !t.entries[0].present ||
            t.entries[0].combo[static_cast<int>(engine::TuneSwitch::H05Batch)] != 1) {
            why = "合法样例被拒或字段不对: " + err;
        }
    }
    for (const auto& c : cases) {
        if (!why.empty()) break;
        engine::TuneTable t;
        std::string err;
        if (engine::parseTuneTable(c.json, t, &err)) {
            why = std::string("非法表被接受: ") + c.name;
        } else if (err.empty()) {
            why = std::string("拒收但无错误信息: ") + c.name;
        }
    }
    if (why.empty()) {
        engine::TuneTable t;
        std::string err;
        if (engine::loadTuneTable(tempPath("does_not_exist.json"), t, &err) || err.empty()) {
            why = "不存在的表文件未拒收";
        }
    }
    report("h07_table_reject", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 4. 档位解析
// ---------------------------------------------------------------------------
void test_size_resolution() {
    std::string why;
    struct Case {
        std::uint32_t tokens;
        engine::TuneSize expect;
    };
    const Case cases[] = {
        {0, engine::TuneSize::DecodeT1}, {1, engine::TuneSize::DecodeT1},
        {2, engine::TuneSize::DecodeT1}, {3, engine::TuneSize::PrefillT5},
        {4, engine::TuneSize::PrefillT5}, {5, engine::TuneSize::PrefillT5},
        {6, engine::TuneSize::PrefillT5}, {16, engine::TuneSize::PrefillT5},
        {32, engine::TuneSize::PrefillT64}, {48, engine::TuneSize::PrefillT64},
        {64, engine::TuneSize::PrefillT64}, {100, engine::TuneSize::PrefillT64},
        {128, engine::TuneSize::PrefillT64}, {200, engine::TuneSize::PrefillT256},
        {256, engine::TuneSize::PrefillT256}, {1000, engine::TuneSize::PrefillT256},
    };
    for (const auto& c : cases) {
        const auto got = engine::tuneSizeForTokens(c.tokens);
        if (got != c.expect) {
            why = "tokens=" + std::to_string(c.tokens) + " → " +
                  engine::tuneSizeKey(got) + "，期望 " + engine::tuneSizeKey(c.expect);
            break;
        }
    }
    for (int i = 0; i < engine::kTuneSizeCount && why.empty(); ++i) {
        const auto s = static_cast<engine::TuneSize>(i);
        engine::TuneSize back;
        if (!engine::tuneSizeFromKey(engine::tuneSizeKey(s), &back) || back != s) {
            why = std::string("档位键往返失败: ") + engine::tuneSizeKey(s);
        }
    }
    engine::TuneSize dummy;
    if (why.empty() && engine::tuneSizeFromKey("decode_t2", &dummy)) why = "未知档位键被接受";
    for (int i = 0; i < engine::kTuneSwitchCount && why.empty(); ++i) {
        const auto sw = static_cast<engine::TuneSwitch>(i);
        engine::TuneSwitch back;
        if (!engine::tuneSwitchFromName(engine::tuneSwitchName(sw), &back) || back != sw) {
            why = std::string("开关名往返失败: ") + engine::tuneSwitchName(sw);
        }
        if (engine::tuneSwitchEnv(sw) == std::string("")) why = "开关 env 名为空";
    }
    engine::TuneSwitch dummySw;
    if (why.empty() && engine::tuneSwitchFromName("H99", &dummySw)) why = "未知开关名被接受";
    report("h07_size_resolution", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 5. 表项级 override（逐项可关闭）
// ---------------------------------------------------------------------------
void test_item_level_override() {
    std::string why;
    engine::TuneEntry entry;
    entry.present = true;
    entry.tokens = 64;
    entry.label = "recommended";
    entry.combo = comboOf({engine::TuneSwitch::H05Batch, engine::TuneSwitch::H06Group,
                           engine::TuneSwitch::H03FuseHc});
    entry.minTokens = 8;

    auto parse = [&](const std::string& off, const std::string& on, const std::string& allOff,
                     const std::string& size, engine::TuneOverride* ov) {
        return engine::parseTuneOverrideText(off, on, allOff, size, ov, &why);
    };

    engine::TuneOverride ov;
    if (!parse("", "", "", "", &ov)) {
        report("h07_item_level_override", false, "空 override 解析失败: " + why);
        return;
    }
    std::uint32_t mt = 0;
    if (why.empty()) {
        const auto c = engine::tuneEffectiveCombo(entry, ov, &mt);
        if (!comboEquals(c, entry.combo) || mt != 8) why = "无 override 时生效组合应等于表项";
    }

    // 逐项关：OFF=H06_GROUP → 只关 H06，其余保留。
    if (why.empty() && parse("H06_GROUP", "", "", "", &ov)) {
        const auto c = engine::tuneEffectiveCombo(entry, ov, &mt);
        const auto expect = comboOf({engine::TuneSwitch::H05Batch, engine::TuneSwitch::H03FuseHc});
        if (!comboEquals(c, expect)) why = "TUNE_OFF=H06_GROUP 未按项关闭";
    }
    // 逐项关两项 → 只剩 H05。
    if (why.empty() && parse("H06_GROUP, H03_FUSE_HC", "", "", "", &ov)) {
        const auto c = engine::tuneEffectiveCombo(entry, ov, &mt);
        if (!comboEquals(c, comboOf({engine::TuneSwitch::H05Batch}))) why = "TUNE_OFF 多项未按项关闭";
    }
    // 全部关（表项级 override 关闭所有开着的项）→ 全关。
    if (why.empty() && parse("H05_BATCH,H06_GROUP,H03_FUSE_HC", "", "", "", &ov)) {
        const auto c = engine::tuneEffectiveCombo(entry, ov, &mt);
        if (!engine::tuneComboIsAllOff(c)) why = "逐项全关后应 all-off";
    }
    // ON 追加一项（bisect 单开用）。
    if (why.empty() && parse("", "H04_SIMDGROUP", "", "", &ov)) {
        const auto c = engine::tuneEffectiveCombo(entry, ov, &mt);
        const auto expect = comboOf({engine::TuneSwitch::H05Batch, engine::TuneSwitch::H06Group,
                                     engine::TuneSwitch::H03FuseHc,
                                     engine::TuneSwitch::H04Simdgroup});
        if (!comboEquals(c, expect)) why = "TUNE_ON 未追加开关";
    }
    // ALL_OFF=1 → 全关；ALL_OFF=1 + ON=H05_BATCH → 只开 H05（单开基线）。
    if (why.empty() && parse("", "", "1", "", &ov)) {
        const auto c = engine::tuneEffectiveCombo(entry, ov, &mt);
        if (!engine::tuneComboIsAllOff(c)) why = "TUNE_ALL_OFF=1 未全关";
    }
    if (why.empty() && parse("", "H05_BATCH", "1", "", &ov)) {
        const auto c = engine::tuneEffectiveCombo(entry, ov, &mt);
        if (!comboEquals(c, comboOf({engine::TuneSwitch::H05Batch}))) {
            why = "ALL_OFF+ON 单开未生效";
        }
    }
    // SIZE 覆盖。
    if (why.empty() && parse("", "", "", "prefill_t64", &ov)) {
        if (!ov.hasSize || ov.size != engine::TuneSize::PrefillT64) why = "TUNE_SIZE 覆盖失败";
    }
    // 冲突 / 非法值拒收。
    if (why.empty()) {
        engine::TuneOverride bad;
        std::string e2;
        if (engine::parseTuneOverrideText("H05_BATCH", "H05_BATCH", "", "", &bad, &e2)) {
            why = "OFF/ON 冲突未拒收";
        }
        if (engine::parseTuneOverrideText("H99", "", "", "", &bad, &e2)) {
            why = "未知开关名未拒收";
        }
        if (engine::parseTuneOverrideText("", "", "2", "", &bad, &e2)) {
            why = "ALL_OFF=2 未拒收";
        }
        if (engine::parseTuneOverrideText("", "", "", "decode_t2", &bad, &e2)) {
            why = "未知档位键未拒收";
        }
        if (e2.empty()) why = "非法 override 拒收无错误信息";
    }
    // 从 env 读取。
    if (why.empty()) {
        EnvGuard g;
        clearTuneEnv();
        setenv("QWEN4EXP_TUNE_OFF", "H06_GROUP", 1);
        setenv("QWEN4EXP_TUNE_ON", "H04_SIMDGROUP", 1);
        setenv("QWEN4EXP_TUNE_SIZE", "prefill_t5", 1);
        engine::TuneOverride eov;
        std::string e2;
        if (!engine::parseTuneOverrideEnv(&eov, &e2)) {
            why = "parseTuneOverrideEnv 失败: " + e2;
        } else {
            const auto c = engine::tuneEffectiveCombo(entry, eov, &mt);
            const auto expect = comboOf({engine::TuneSwitch::H05Batch, engine::TuneSwitch::H03FuseHc,
                                         engine::TuneSwitch::H04Simdgroup});
            if (!comboEquals(c, expect)) why = "env override 生效组合不对";
            if (!eov.hasSize || eov.size != engine::TuneSize::PrefillT5) why = "env TUNE_SIZE 不对";
        }
    }
    report("h07_item_level_override", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 6. 组合写 env / 全关 = G10 路径
// ---------------------------------------------------------------------------
void test_env_apply() {
    EnvGuard g;
    std::string why;
    clearTuneEnv();
    // 先弄脏：全部置 "1"（模拟调用方遗留），组合必须覆盖成权威值。
    for (int i = 0; i < engine::kTuneSwitchCount; ++i) {
        setenv(engine::tuneSwitchEnv(static_cast<engine::TuneSwitch>(i)), "1", 1);
    }
    setenv("QWEN4EXP_H06_MIN_TOKENS", "1", 1);
    const auto combo = comboOf({engine::TuneSwitch::H05Batch, engine::TuneSwitch::H06Group});
    engine::tuneApplyCombo(combo, 8);
    for (int i = 0; i < engine::kTuneSwitchCount && why.empty(); ++i) {
        const auto sw = static_cast<engine::TuneSwitch>(i);
        const std::string want = combo[i] != 0 ? "1" : "0";
        if (envOf(engine::tuneSwitchEnv(sw)) != want) {
            why = std::string("tuneApplyCombo 后 ") + engine::tuneSwitchEnv(sw) + " 应为 " + want +
                  "，实际 " + envOf(engine::tuneSwitchEnv(sw));
        }
    }
    if (why.empty() && envOf("QWEN4EXP_H06_MIN_TOKENS") != "8") {
        why = "MIN_TOKENS 应为 8，实际 " + envOf("QWEN4EXP_H06_MIN_TOKENS");
    }
    // 全关 = G10 路径：9 个开关全 "0"。
    engine::tuneApplyAllOff();
    if (why.empty() && !allSwitchesAre("0")) why = "tuneApplyAllOff 后不是全 0";
    if (why.empty() && envOf("QWEN4EXP_H06_MIN_TOKENS") != "0") why = "全关后 MIN_TOKENS 应为 0";
    // 组合名。
    if (why.empty() && engine::tuneComboName(combo) != "H05_BATCH+H06_GROUP") {
        why = "tuneComboName 不对: " + engine::tuneComboName(combo);
    }
    if (why.empty() && engine::tuneComboName(engine::tuneComboAllOff()) != "all-off") {
        why = "全关组合名应为 all-off";
    }
    const std::string envStr = engine::tuneComboEnvString(combo);
    if (why.empty() && (envStr.find("H05_BATCH=1") == std::string::npos ||
                        envStr.find("H02_PACK=0") == std::string::npos ||
                        envStr.find("H04_SIMDGROUP=0") == std::string::npos)) {
        why = "tuneComboEnvString 不对: " + envStr;
    }
    report("h07_env_apply", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 7. 前 16 步 token 对拍
// ---------------------------------------------------------------------------
void test_tokens_compare() {
    std::string why;
    std::vector<std::int32_t> a;
    for (int i = 0; i < 16; ++i) a.push_back(100 + i);
    auto check = [&](const std::vector<std::int32_t>& x, const std::vector<std::int32_t>& y,
                     bool expectMatch, std::size_t expectCompared, std::int64_t expectFirst,
                     const char* tag) {
        if (!why.empty()) return;
        std::size_t compared = 999;
        std::int64_t first = 999;
        const bool match = engine::tuneCompareTokens(x, y, &compared, &first);
        if (match != expectMatch || compared != expectCompared || first != expectFirst) {
            why = std::string(tag) + ": match=" + (match ? "1" : "0") + " compared=" +
                  std::to_string(compared) + " first=" + std::to_string(first);
        }
    };
    check(a, a, true, 16, -1, "equal16");
    {
        auto b = a;
        b[3] = 7;
        check(a, b, false, 16, 3, "diff3");
    }
    {
        std::vector<std::int32_t> longer = a;
        longer.push_back(5);
        longer.push_back(6);
        check(a, longer, true, 16, -1, "first16_only");
    }
    {
        std::vector<std::int32_t> s5(a.begin(), a.begin() + 5);
        check(s5, s5, true, 5, -1, "equal5");
        check(s5, a, false, 16, 5, "early_end5");
        auto s5b = s5;
        s5b[4] = 0;
        check(s5, s5b, false, 5, 4, "diff4of5");
    }
    {
        std::vector<std::int32_t> empty;
        check(empty, empty, false, 0, -1, "empty_both");
        check(empty, a, false, 16, 0, "tuned_empty");
        std::vector<std::int32_t> one = {42};
        std::vector<std::int32_t> one2 = {42};
        std::vector<std::int32_t> one3 = {43};
        check(one, one2, true, 1, -1, "prefill_1_match");
        check(one, one3, false, 1, 0, "prefill_1_diff");
    }
    report("h07_tokens_compare", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 8. 失配自动降级全关（故障注入）
// ---------------------------------------------------------------------------
void test_fallback_fault_injection() {
    EnvGuard g;
    clearTuneEnv();
    std::string why;

    std::vector<std::int32_t> baseline;
    for (int i = 0; i < 16; ++i) baseline.push_back(200 + i);
    auto faultyTokens = [&](const engine::TuneCombo& c) {
        std::vector<std::int32_t> t = baseline;
        // 故障注入：只要 H04_SIMDGROUP 开，第 3 步（0 起）就吐一个与基线不同的 token。
        if (c[static_cast<int>(engine::TuneSwitch::H04Simdgroup)] != 0) t[3] = 999999;
        return t;
    };
    struct Call {
        engine::TuneCombo combo;
        std::uint32_t minTokens;
        std::string envH04;
    };
    std::vector<Call> calls;
    auto runFn = [&](const engine::TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                     std::string* err) -> bool {
        (void)err;
        calls.push_back({c, mt, envOf("QWEN4EXP_H04_SIMDGROUP")});
        *toks = faultyTokens(c);
        return true;
    };
    const auto h04 = comboOf({engine::TuneSwitch::H04Simdgroup});

    // (a) 带基线 ref：H04 开 → 第 3 步失配 → 自动写全关 env 重跑（G10）→ 采用全关结果。
    {
        calls.clear();
        bool ok = false;
        std::string err;
        const auto out = engine::runTunedWithFallback(runFn, h04, 8, baseline, &ok, &err);
        if (!ok) why = "(a) ok=false: " + err;
        else if (!out.fallback) why = "(a) 应判失配降级";
        else if (out.tokens != baseline) why = "(a) 应采用全关基线结果";
        else if (out.compared != 16 || out.firstDiff != 3) why = "(a) compared/firstDiff 不对";
        else if (out.fromBaselineRun) why = "(a) 带 ref 时结果来自重跑而非先跑基线";
        else if (calls.size() != 2) why = "(a) 应跑两次（组合 + 全关）";
        else if (calls[0].envH04 != "1") why = "(a) 第一次跑前 env 应已写入组合";
        else if (calls[1].envH04 != "0" || !allSwitchesAre("0")) why = "(a) 降级后 env 应全关";
        else if (out.detail.find("mismatch at step 3") == std::string::npos) {
            why = "(a) detail 未记录失配步: " + out.detail;
        }
    }

    // (b) 无 ref：先跑全关基线，再跑组合，失配 → 采用已得的全关结果（fallback/fromBaselineRun）。
    if (why.empty()) {
        calls.clear();
        bool ok = false;
        std::string err;
        const auto out = engine::runTunedWithFallback(runFn, h04, 8, {}, &ok, &err);
        if (!ok) why = "(b) ok=false: " + err;
        else if (!out.fallback || !out.fromBaselineRun) why = "(b) 应判失配并回用基线结果";
        else if (out.tokens != baseline) why = "(b) 结果应等于全关基线";
        else if (calls.size() != 2) why = "(b) 应跑两次（全关基线 + 组合）";
        else if (!engine::tuneComboIsAllOff(calls[0].combo) || calls[0].envH04 != "0") {
            why = "(b) 第一次应先跑全关";
        } else if (calls[1].envH04 != "1") why = "(b) 第二次应跑组合";
        else if (!allSwitchesAre("0")) why = "(b) 降级后 env 应切回全关（G10 路径）";
    }

    // (c) 一致：不降级，只跑一次，采用组合结果。
    if (why.empty()) {
        calls.clear();
        bool ok = false;
        std::string err;
        const auto h05 = comboOf({engine::TuneSwitch::H05Batch});
        auto goodRun = [&](const engine::TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                           std::string* e) -> bool {
            (void)mt;
            (void)e;
            calls.push_back({c, mt, envOf("QWEN4EXP_H04_SIMDGROUP")});
            *toks = baseline;
            return true;
        };
        const auto out = engine::runTunedWithFallback(goodRun, h05, 8, baseline, &ok, &err);
        if (!ok) why = "(c) ok=false: " + err;
        else if (out.fallback) why = "(c) 一致不应降级";
        else if (out.tokens != baseline) why = "(c) 应采用组合结果";
        else if (out.compared != 16 || out.firstDiff != -1) why = "(c) compared/firstDiff 不对";
        else if (calls.size() != 1) why = "(c) 一致时应只跑一次";
        else if (envOf("QWEN4EXP_H05_BATCH") != "1" || envOf("QWEN4EXP_H06_GROUP") != "0") {
            why = "(c) env 应保留组合值";
        }
    }

    // (d) 无 ref 且一致：两次（基线 + 组合），不降级，采用组合结果。
    if (why.empty()) {
        calls.clear();
        bool ok = false;
        std::string err;
        auto goodRun = [&](const engine::TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                           std::string* e) -> bool {
            (void)mt;
            (void)e;
            calls.push_back({c, mt, envOf("QWEN4EXP_H04_SIMDGROUP")});
            *toks = baseline;
            return true;
        };
        const auto h05 = comboOf({engine::TuneSwitch::H05Batch});
        const auto out = engine::runTunedWithFallback(goodRun, h05, 8, {}, &ok, &err);
        if (!ok) why = "(d) ok=false: " + err;
        else if (out.fallback || out.fromBaselineRun) why = "(d) 一致不应降级";
        else if (calls.size() != 2 || !engine::tuneComboIsAllOff(calls[0].combo) ||
                 calls[1].envH04 != "0") {
            why = "(d) 应先全关再组合";
        } else if (out.compared != 16 || out.firstDiff != -1) why = "(d) compared/firstDiff 不对";
    }

    // (e) 组合本身全关：只跑一次，不对拍。
    if (why.empty()) {
        calls.clear();
        bool ok = false;
        std::string err;
        const auto out = engine::runTunedWithFallback(runFn, engine::tuneComboAllOff(), 8, baseline,
                                                      &ok, &err);
        if (!ok) why = "(e) ok=false: " + err;
        else if (out.fallback) why = "(e) 全关不应降级";
        else if (calls.size() != 1) why = "(e) 全关应只跑一次";
        else if (out.compared != 0 || out.detail != "all-off") why = "(e) 全关不做对拍";
        else if (!allSwitchesAre("0")) why = "(e) 全关后 env 应全 0";
    }

    // (f) 提前 EOS（短序列是基线前缀）→ 长度提前结束也算失配。
    if (why.empty()) {
        calls.clear();
        bool ok = false;
        std::string err;
        auto shortRun = [&](const engine::TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                            std::string* e) -> bool {
            (void)mt;
            (void)e;
            calls.push_back({c, mt, ""});
            if (c[static_cast<int>(engine::TuneSwitch::H03FuseHc)] != 0) {
                toks->assign(baseline.begin(), baseline.begin() + 5);  // 提前 EOS
            } else {
                *toks = baseline;
            }
            return true;
        };
        const auto hc = comboOf({engine::TuneSwitch::H03FuseHc});
        const auto out = engine::runTunedWithFallback(shortRun, hc, 8, baseline, &ok, &err);
        if (!ok) why = "(f) ok=false: " + err;
        else if (!out.fallback) why = "(f) 提前结束应判失配";
        else if (out.firstDiff != 5 || out.compared != 16) why = "(f) 应在第 5 步判长度失配";
        else if (out.tokens != baseline) why = "(f) 应采用全关结果";
    }

    // (g) 预填单 token（max_tokens=1）：1 步不同也降级；相同则一致。
    if (why.empty()) {
        bool ok = false;
        std::string err;
        auto oneRun = [&](const engine::TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                          std::string* e) -> bool {
            (void)mt;
            (void)e;
            toks->assign(1, c[static_cast<int>(engine::TuneSwitch::H04Simdgroup)] != 0 ? 43 : 42);
            return true;
        };
        const auto out = engine::runTunedWithFallback(oneRun, h04, 8, {42}, &ok, &err);
        if (!ok) why = "(g) ok=false: " + err;
        else if (!out.fallback || out.firstDiff != 0 || out.compared != 1) {
            why = "(g) 单 token 失配未降级";
        } else if (out.tokens.size() != 1 || out.tokens[0] != 42) why = "(g) 应采用全关 token";
        if (why.empty()) {
            std::vector<std::int32_t> ref = {42};
            const auto h05 = comboOf({engine::TuneSwitch::H05Batch});
            auto sameRun = [&](const engine::TuneCombo& c, std::uint32_t mt,
                               std::vector<std::int32_t>* toks, std::string* e) -> bool {
                (void)c;
                (void)mt;
                (void)e;
                toks->assign(1, 42);
                return true;
            };
            const auto out2 = engine::runTunedWithFallback(sameRun, h05, 8, ref, &ok, &err);
            if (!ok || out2.fallback || out2.compared != 1) why = "(g) 单 token 一致时不应降级";
        }
    }

    // (h) runFn 失败：ok=false、错误透传、不重试。
    if (why.empty()) {
        calls.clear();
        bool ok = true;
        std::string err;
        auto failRun = [&](const engine::TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                           std::string* e) -> bool {
            (void)mt;
            (void)toks;
            calls.push_back({c, mt, ""});
            *e = "injected failure";
            return false;
        };
        const auto out = engine::runTunedWithFallback(failRun, h04, 8, baseline, &ok, &err);
        if (ok) why = "(h) runFn 失败应 ok=false";
        else if (err != "injected failure") why = "(h) 错误未透传: " + err;
        else if (calls.size() != 1) why = "(h) 失败后不应重试";
        else if (out.fallback) why = "(h) 失败不应标 fallback";
    }

    report("h07_fallback_fault_injection", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 9. 指纹（N8）：MD5 已知向量 / 文件 MD5 / 表指纹比对 / 不符 → 全关
// ---------------------------------------------------------------------------
void test_fingerprint() {
    std::string why;
    auto expectMd5 = [&](const std::string& content, const char* expect, const char* tag) {
        if (!why.empty()) return;
        const std::string f = tempPath(tag);
        writeText(f, content);
        std::string hex, err;
        if (!engine::tuneFileMd5(f, &hex, &err)) {
            why = std::string(tag) + " tuneFileMd5 失败: " + err;
        } else if (hex != expect) {
            why = std::string(tag) + " MD5 不对: got " + hex + " want " + expect;
        }
        std::remove(f.c_str());
    };
    expectMd5("", "d41d8cd98f00b204e9800998ecf8427e", "md5_empty");
    expectMd5("abc", "900150983cd24fb0d6963f7d28e17f72", "md5_abc");
    expectMd5("The quick brown fox jumps over the lazy dog",
              "9e107d9d372bb6826bd81d3542a419d6", "md5_fox");
    {
        std::string big;
        big.reserve(100000);
        for (int i = 0; i < 6250; ++i) big += "0123456789abcdef";
        expectMd5(big, "c9f2f7db06f1915bbf035eba63660b92", "md5_big100k");
    }
    if (why.empty()) {
        std::string hex, err;
        if (engine::tuneFileMd5(tempPath("missing_md5.bin"), &hex, &err)) why = "不存在的文件 MD5 未拒收";
    }
    // 表指纹：加载仓库表 → 与 .runs spec 文件比对（文件在时）；不符 → 走 allOff 覆盖 = 全关
    if (why.empty()) {
        engine::TuneTable t;
        std::string err;
        if (!engine::loadTuneTable(kTablePath, t, &err)) {
            why = "加载表失败: " + err;
        } else {
            const std::string spec = H07_SPEC_FILE;
            std::ifstream probe(spec, std::ios::binary);
            if (probe) {
                std::string actual;
                if (!engine::tuneFileMd5(spec, &actual, &err)) {
                    why = "spec MD5 失败: " + err;
                } else if (!engine::tuneFingerprintMatches(t, actual)) {
                    why = "表 fingerprint.spec_md5 与 .runs/G01 spec 不符";
                }
            }
            // 匹配：大小写不敏感；不符：false
            engine::TuneTable t2;
            t2.fingerprint.specMd5 = "900150983cd24fb0d6963f7d28e17f72";
            if (why.empty() && !engine::tuneFingerprintMatches(t2, "900150983CD24FB0D6963F7D28E17F72")) {
                why = "指纹比对应大小写不敏感";
            }
            if (why.empty() && engine::tuneFingerprintMatches(t2, "00000000000000000000000000000000")) {
                why = "指纹不符应返回 false";
            }
            engine::TuneTable t3;  // 未记指纹 → 不校验
            if (why.empty() && !engine::tuneFingerprintMatches(t3, "anything")) {
                why = "无指纹表应视为通过";
            }
            // 不符 → 强制全关（CLI 语义：ov.allOff = true → 生效组合全关）
            if (why.empty()) {
                engine::TuneEntry entry = t.entries[static_cast<int>(engine::TuneSize::PrefillT64)];
                engine::TuneOverride ov;
                std::string oerr;
                if (!engine::parseTuneOverrideText("", "", "", "", &ov, &oerr)) {
                    why = "空 override 解析失败: " + oerr;
                } else {
                    if (!engine::tuneFingerprintMatches(t, "00000000000000000000000000000000")) {
                        ov.allOff = true;
                    }
                    std::uint32_t mt = 0;
                    const auto c = engine::tuneEffectiveCombo(entry, ov, &mt);
                    if (!engine::tuneComboIsAllOff(c)) why = "指纹不符应强制全关";
                }
            }
        }
    }
    report("h07_fingerprint", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 10. 基线 ref token 文件读取
// ---------------------------------------------------------------------------
void test_ref_loader() {
    std::string why;
    const std::string pJsonl = tempPath("ref.jsonl");
    const std::string pPlain = tempPath("ref.ids");
    const std::string pBad = tempPath("ref_bad.jsonl");
    const std::string pEmpty = tempPath("ref_empty.ids");
    writeText(pJsonl,
              "{\"step\":0,\"token\":11}\n{\"step\":1,\"token\":353}\n"
              "{\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n");
    writeText(pPlain, "11\n353\n\n42\n");
    writeText(pBad, "11\nabc\n");
    writeText(pEmpty, "\n\n");
    std::vector<std::int32_t> toks;
    std::string err;
    if (!engine::loadTuneRefTokens(pJsonl, &toks, &err) ||
        toks != std::vector<std::int32_t>({11, 353})) {
        why = "jsonl ref 读取不对: " + err;
    }
    if (why.empty() && (!engine::loadTuneRefTokens(pPlain, &toks, &err) ||
                        toks != std::vector<std::int32_t>({11, 353, 42}))) {
        why = "纯整数 ref 读取不对: " + err;
    }
    if (why.empty() && engine::loadTuneRefTokens(pBad, &toks, &err)) why = "非法 ref 未拒收";
    if (why.empty() && engine::loadTuneRefTokens(pEmpty, &toks, &err)) why = "空 ref 未拒收";
    if (why.empty() && engine::loadTuneRefTokens(tempPath("missing.jsonl"), &toks, &err)) {
        why = "不存在的 ref 未拒收";
    }
    std::remove(pJsonl.c_str());
    std::remove(pPlain.c_str());
    std::remove(pBad.c_str());
    std::remove(pEmpty.c_str());
    report("h07_ref_loader", why.empty(), why);
}

}  // namespace

int main() {
    test_table_load();
    test_table_roundtrip();
    test_table_reject();
    test_size_resolution();
    test_item_level_override();
    test_env_apply();
    test_tokens_compare();
    test_fallback_fault_injection();
    test_fingerprint();
    test_ref_loader();
    std::printf("[h07_tune_selftest] ran=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
