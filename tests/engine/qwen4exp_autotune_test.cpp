// tests/engine/qwen4exp_autotune_test.cpp —— K04 autotune 验收自测（k04_autotune_selftest）。
//
// 任务卡 docs/engine/tasks/K.md K04 行「合并场景选择表，覆盖冷启动、内存压力、版本变化和
// 温度；验收：验证不会选择不兼容计划，保留强制基线路径」。
//
// 覆盖（纯 CPU，不碰 GPU / 真模型）：
//   1) 仓库场景表（engine/qwen4exp_scenario_table.json）加载、序列化往返、16 场景齐全、
//      联合指纹与仓库 spec / tune 表实测 MD5 一致；
//   2) 场景检测器：冷/热、内存低/高压（J03 live÷quota 阈值 0.70，含边界与 quota=0）、
//      load 低/高（阈值 6.0，含边界）、指纹两态；16 个场景键往返；
//   3) 场景矩阵选择：16 个场景逐一断言 profile 与配置（组合位/min_tokens/serve/J03/草稿源），
//      并逐维度配对断言（冷↔热、低压↔高压、匹配↔失配、低 load↔高 load）；
//   4) 联合指纹：spec_md5 / model / tune_table_md5 任一失配 → mismatch → 强制基线；
//   5) 强制基线：FORCE_BASELINE=1 → 全部优化关闭（压过表与显式 env），落 env 全关，
//      组合 == tuneComboAllOff() == 默认基线组合（token 口径的代码级等价；真模型对拍见报告）；
//   6) env 优先级链：显式 env > 场景表 > 默认基线；非法显式值按未设（落回表值）；
//   7) 不兼容防护：坏表拒载（守卫违反 / 缺场景 / 重复键 / 未知开关 / 未知字段 / 非法指纹 /
//      并发>队列 / 非法草稿源 / 非法键）且 out 不被污染；显式 env 造成的守卫违反在决策层
//      收敛并记 repairs（不出不兼容组合）；
//   8) 观测：决策 JSON（seq/场景键/配置/来源/依据/repairs）与历史摘要 JSON 结构完整；
//   9) 默认零变化：AUTOTUNE/FORCE_BASELINE 未设 → 判定为关；decide 不写 env；基线配置等于
//      main 现状默认（9 开关全 0 / MIN_TOKENS 0 / serve 2/8 / J03 关 / 草稿源 off）。
//
// 真模型 spec 门控（照 qwen4exp_plan_selftest 的 G01 门控）：k04_shipped_table 的联合指纹一项
// 要拿仓库真 spec 的实测 MD5 与场景表表头比对，spec 文件（编译期默认
// <source>/.runs/G01/qwen4-main.spec.json，不入库）缺失时该用例 SKIP（其余 9 项照跑，退出 0）；
// G01_SPEC=<路径> 可换路径；G01_RUN_REAL=1 强制要求存在（缺文件算 FAIL），G01_RUN_REAL=0
// 强制跳过。
//
// 退出码（src/exit_codes.h，不改）：0=全过、4=有失败、5=无用例。
#include "qwen4exp_autotune.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[k04_autotune_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[k04_autotune_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[k04_autotune_selftest] SKIP %s: %s\n", name.c_str(), why.c_str());
    std::fflush(stdout);
}

#ifndef K04_SPEC_FILE
#define K04_SPEC_FILE ""
#endif

// 真模型 spec 路径：`G01_SPEC=<路径>` 覆盖，否则用编译期默认路径。
std::string specPath() {
    const char* env_path = std::getenv("G01_SPEC");
    if (env_path != nullptr && env_path[0] != '\0') return env_path;
    return K04_SPEC_FILE;
}

// 门控：文件存在才跑依赖真 spec 实测 MD5 的用例；缺失（或 G01_RUN_REAL=0）→ SKIP 并返回 false；
// G01_RUN_REAL=1 强制要求存在（缺失时放行到用例里按 FAIL 报）。
bool specGate(const std::string& name) {
    const char* env_flag = std::getenv("G01_RUN_REAL");
    const bool forced_off = env_flag != nullptr && std::string(env_flag) == "0";
    const bool forced_on = env_flag != nullptr && std::string(env_flag) == "1";
    const std::string path = specPath();
    std::error_code ec;
    const bool exists = !path.empty() && std::filesystem::exists(path, ec);
    if (forced_off) {
        skip(name, "G01_RUN_REAL=0 强制跳过（" + path + "）");
        return false;
    }
    if (!exists && !forced_on) {
        skip(name, "spec 文件不存在（" + path +
                       "）；导出：python3 -m gguf.spec_export <模型目录> --out "
                       ".runs/G01/qwen4-main.spec.json，或设 G01_SPEC=<路径>；"
                       "G01_RUN_REAL=1 强制要求");
        return false;
    }
    return true;
}

const char* const kKnobEnvNames[] = {
    "QWEN4EXP_H02_PACK",          "QWEN4EXP_H03_FUSE_HC",       "QWEN4EXP_H03_FUSE_GATE",
    "QWEN4EXP_H03_FUSE_RESNORM",  "QWEN4EXP_H03_FUSE_ROPE_CACHE",
    "QWEN4EXP_H03_FUSE_OUTARGMAX", "QWEN4EXP_H04_SIMDGROUP",    "QWEN4EXP_H05_BATCH",
    "QWEN4EXP_H06_GROUP",         "QWEN4EXP_H06_MIN_TOKENS",    "QWEN4EXP_SERVE_MAX_CONCURRENT",
    "QWEN4EXP_SERVE_MAX_QUEUE",   "QWEN4EXP_J03_EVICT",         "QWEN4EXP_J03_PRESSURE",
    "QWEN4EXP_SPEC",              "QWEN4EXP_DRAFT_SOURCE",      "QWEN4EXP_DRAFT_LOOKUP",
    "QWEN4EXP_DRAFT_MTP",         "QWEN4EXP_DRAFT_DFLASH",      "QWEN4EXP_ADAPTIVE",
    "QWEN4EXP_AUTOTUNE",          "QWEN4EXP_FORCE_BASELINE",
};

struct EnvGuard {
    std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved;
    EnvGuard() {
        for (const char* n : kKnobEnvNames) {
            const char* v = std::getenv(n);
            saved.push_back({n, {v != nullptr, v != nullptr ? std::string(v) : std::string()}});
        }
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

void clearKnobEnv() {
    for (const char* n : kKnobEnvNames) unsetenv(n);
}

std::string envOf(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string("<unset>");
}

std::string tablePath() {
    return std::string(K04_REPO_ROOT) + "/engine/qwen4exp_scenario_table.json";
}

std::string readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string replaceOnce(std::string* s, const std::string& from, const std::string& to) {
    const std::size_t p = s->find(from);
    if (p == std::string::npos) return "未找到待替换片段: " + from;
    s->replace(p, from.size(), to);
    return std::string();
}

int swIndex(engine::TuneSwitch sw) { return static_cast<int>(sw); }

// 有效配置的独立期望（不读表，写死在用例里）。
struct ExpectedBits {
    std::vector<engine::TuneSwitch> on;
    std::uint32_t minTokens;
    std::uint32_t maxConcurrent;
    std::uint32_t maxQueue;
    bool evict;
    bool pressure;
    std::string draft;
};

ExpectedBits expectedBitsForProfile(const std::string& profile) {
    using S = engine::TuneSwitch;
    if (profile == "cold_warmup" || profile == "conservative") {
        return {{S::H05Batch, S::H03FuseHc, S::H03FuseResnorm, S::H03FuseRopeCache},
                8, 1, 4, true, false, "off"};
    }
    if (profile == "aggressive") {
        return {{S::H05Batch, S::H06Group, S::H03FuseHc, S::H03FuseResnorm, S::H03FuseRopeCache,
                 S::H04Simdgroup},
                8, 2, 8, true, false, "lookup"};
    }
    if (profile == "pressure") {
        return {{S::H05Batch, S::H03FuseHc, S::H03FuseResnorm}, 8, 1, 2, true, true, "off"};
    }
    // baseline / baseline_fingerprint_mismatch / forced_baseline
    return {{}, 0, 2, 8, false, false, "off"};
}

std::string expectedProfile(const engine::AutotuneScenario& s) {
    if (s.fingerprint == engine::AutotuneFpState::Mismatch) {
        return "baseline_fingerprint_mismatch";
    }
    if (s.memory == engine::AutotuneMemory::High) return "pressure";
    if (s.phase == engine::AutotunePhase::Cold) return "cold_warmup";
    return s.load == engine::AutotuneLoad::Low ? "aggressive" : "conservative";
}

// 断言 decision.config 与 profile 的独立期望一致；返回空串 = 通过。
std::string checkConfig(const engine::AutotuneDecision& d, const std::string& profile) {
    const ExpectedBits ex = expectedBitsForProfile(profile);
    for (int i = 0; i < engine::kTuneSwitchCount; ++i) {
        bool want = false;
        for (const auto sw : ex.on) {
            if (swIndex(sw) == i) want = true;
        }
        const bool got = d.config.combo[static_cast<std::size_t>(i)] != 0;
        if (got != want) {
            return "组合位不符: " + std::string(engine::tuneSwitchName(static_cast<engine::TuneSwitch>(i))) +
                   (got ? "=1（应 0）" : "=0（应 1）") + " profile=" + profile;
        }
    }
    if (d.config.min_tokens != ex.minTokens) {
        return "min_tokens=" + std::to_string(d.config.min_tokens) + " 应 " + std::to_string(ex.minTokens);
    }
    if (d.config.max_concurrent != ex.maxConcurrent || d.config.max_queue != ex.maxQueue) {
        return "serve " + std::to_string(d.config.max_concurrent) + "/" +
               std::to_string(d.config.max_queue) + " 应 " + std::to_string(ex.maxConcurrent) + "/" +
               std::to_string(ex.maxQueue);
    }
    if (d.config.j03_evict != ex.evict || d.config.j03_pressure != ex.pressure) {
        return "j03 evict/pressure 不符 profile=" + profile;
    }
    if (d.config.draft_source != ex.draft) {
        return "draft_source=" + d.config.draft_source + " 应 " + ex.draft;
    }
    return std::string();
}

engine::AutotuneActualFingerprint goodActual(const engine::AutotuneTable& t) {
    engine::AutotuneActualFingerprint a;
    std::string err;
    if (!engine::tuneFileMd5(specPath(), &a.specMd5, &err)) a.specMd5 = t.fingerprint.specMd5;
    if (!engine::tuneFileMd5(K04_TUNE_TABLE, &a.tuneTableMd5, &err)) {
        a.tuneTableMd5 = t.fingerprint.tuneTableMd5;
    }
    a.model = t.fingerprint.model;
    return a;
}

engine::AutotuneObservation obsFor(const engine::AutotuneScenario& s) {
    engine::AutotuneObservation o;
    o.first_request_completed = s.phase == engine::AutotunePhase::Warm;
    o.quota_bytes = 1000;
    o.pool_live_bytes = s.memory == engine::AutotuneMemory::High ? 800 : 100;
    o.load1 = s.load == engine::AutotuneLoad::High ? 10.0 : 1.0;
    o.fingerprint_match = s.fingerprint == engine::AutotuneFpState::Match;
    return o;
}

// JSON 轻量结构自检（不引解析器）：括号/引号配平 + 双引号成对（允许 \" 转义）。
bool jsonBalanced(const std::string& s) {
    int brace = 0, bracket = 0;
    bool inStr = false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (inStr) {
            if (c == '\\') {
                ++i;
                continue;
            }
            if (c == '"') inStr = false;
            continue;
        }
        if (c == '"') inStr = true;
        else if (c == '{') ++brace;
        else if (c == '}') {
            if (--brace < 0) return false;
        } else if (c == '[') ++bracket;
        else if (c == ']') {
            if (--bracket < 0) return false;
        }
    }
    return !inStr && brace == 0 && bracket == 0;
}

bool contains(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

// ---------------------------------------------------------------------------
// 1. 仓库场景表：加载 / 往返 / 16 场景齐全 / 指纹与仓库实测 MD5 一致
// ---------------------------------------------------------------------------
void test_shipped_table() {
    if (!specGate("k04_shipped_table")) return;
    std::string why;
    engine::AutotuneTable t;
    std::string err;
    if (!engine::loadAutotuneTable(tablePath(), t, &err)) {
        report("k04_shipped_table", false, "加载失败: " + err);
        return;
    }
    if (t.version != 1) why = "version 应 1";
    if (why.empty()) {
        for (int i = 0; i < engine::kAutotuneDimCount; ++i) {
            const auto& e = t.entries[static_cast<std::size_t>(i)];
            const engine::AutotuneScenario s = engine::autotuneScenarioAtIndex(i);
            if (e.scenario.index() != i) why = "entries[" + std::to_string(i) + "] 场景下标不符";
            if (e.profile.empty()) why = "entries[" + std::to_string(i) + "].profile 为空";
            if (e.reason.empty()) why = "entries[" + std::to_string(i) + "].reason 为空";
            if (e.scenario.index() != s.index()) why = "场景下标不稳定";
            if (!why.empty()) break;
        }
    }
    // 联合指纹：仓库 spec / tune 表的实测 MD5 与表头一致（否则默认启动即失配）。
    if (why.empty()) {
        std::string specMd5, tuneMd5;
        std::string ferr;
        if (!engine::tuneFileMd5(specPath(), &specMd5, &ferr)) why = "读 spec 失败: " + ferr;
        else if (specMd5 != t.fingerprint.specMd5) why = "表 fingerprint.spec_md5 与仓库 spec 实测不符";
        if (why.empty() && !engine::tuneFileMd5(K04_TUNE_TABLE, &tuneMd5, &ferr)) {
            why = "读 tune 表失败: " + ferr;
        } else if (why.empty() && tuneMd5 != t.fingerprint.tuneTableMd5) {
            why = "表 fingerprint.tune_table_md5 与仓库 tune 表实测不符";
        }
        if (why.empty() && !engine::autotuneIsMd5Hex(specMd5)) why = "spec md5 格式非法";
        if (why.empty() && t.fingerprint.model != "Qwen4-35B-A3B-Q4_K_M") why = "model 指纹不符";
        if (why.empty() && t.thresholds.pressure_high_ratio != 0.70) why = "pressure_high_ratio 应 0.70";
        if (why.empty() && t.thresholds.load_high != 6.0) why = "load_high 应 6.0";
    }
    // 序列化往返：toJson → parse → toJson 稳定。
    if (why.empty()) {
        const std::string s1 = engine::autotuneTableToJson(t);
        engine::AutotuneTable t2;
        std::string perr;
        if (!engine::parseAutotuneTable(s1, t2, &perr)) why = "往返 parse 失败: " + perr;
        else if (engine::autotuneTableToJson(t2) != s1) why = "往返序列化不稳定";
        else if (t2.fingerprint.tuneTableMd5 != t.fingerprint.tuneTableMd5) why = "往返指纹丢失";
    }
    report("k04_shipped_table", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 2. 场景检测器与场景键
// ---------------------------------------------------------------------------
void test_scenario_detection() {
    using namespace engine;
    std::string why;
    // 默认观测（未完成请求、无配额、load 0）→ 冷 / 低内存 / 匹配 / 低 load。
    {
        AutotuneObservation o;
        const AutotuneScenario s = detectAutotuneScenario(o);
        if (s.phase != AutotunePhase::Cold || s.memory != AutotuneMemory::Low ||
            s.fingerprint != AutotuneFpState::Match || s.load != AutotuneLoad::Low) {
            why = "默认观测应为 cold/low/match/low，实际 " + autotuneScenarioKey(s);
        }
    }
    // 冷/热。
    if (why.empty()) {
        AutotuneObservation o;
        o.first_request_completed = true;
        if (detectAutotuneScenario(o).phase != AutotunePhase::Warm) why = "first_request_completed → warm";
    }
    // 内存水位：live/quota 0.699→low、0.70→high（阈值边界）、quota=0→low。
    if (why.empty()) {
        AutotuneObservation o;
        o.quota_bytes = 1000;
        o.pool_live_bytes = 699;
        if (detectAutotuneScenario(o).memory != AutotuneMemory::Low) why = "0.699 应 low";
        o.pool_live_bytes = 700;
        if (why.empty() && detectAutotuneScenario(o).memory != AutotuneMemory::High) {
            why = "0.70 应 high（阈值边界）";
        }
        o.pool_live_bytes = 5000000;
        o.quota_bytes = 0;
        if (why.empty() && detectAutotuneScenario(o).memory != AutotuneMemory::Low) {
            why = "quota=0 应 low（观测不到压力）";
        }
    }
    // load 边界：5.999→low、6.0→high；指纹两态。
    if (why.empty()) {
        AutotuneObservation o;
        o.load1 = 5.999;
        if (detectAutotuneScenario(o).load != AutotuneLoad::Low) why = "load 5.999 应 low";
        o.load1 = 6.0;
        if (why.empty() && detectAutotuneScenario(o).load != AutotuneLoad::High) {
            why = "load 6.0 应 high（阈值边界）";
        }
        o.fingerprint_match = false;
        if (why.empty() && detectAutotuneScenario(o).fingerprint != AutotuneFpState::Mismatch) {
            why = "fingerprint_match=false → mismatch";
        }
    }
    // 16 个场景键往返 + index 一致。
    if (why.empty()) {
        for (int i = 0; i < kAutotuneDimCount; ++i) {
            const AutotuneScenario s = autotuneScenarioAtIndex(i);
            if (s.index() != i) {
                why = "autotuneScenarioAtIndex(" + std::to_string(i) + ").index()=" +
                      std::to_string(s.index());
                break;
            }
            AutotuneScenario p;
            if (!autotuneScenarioFromKey(autotuneScenarioKey(s), &p) || p.index() != i) {
                why = "场景键往返失败: " + autotuneScenarioKey(s);
                break;
            }
        }
    }
    // 非规范键拒收（顺序错 / 缺项 / 非法值 / 多一项）。
    if (why.empty()) {
        AutotuneScenario p;
        const char* bad[] = {
            "phase=cold;mem=low;fp=match;load=low;extra=1",
            "mem=low;phase=cold;fp=match;load=low",
            "phase=hot;mem=low;fp=match;load=low",
            "phase=cold;mem=low;fp=match",
            "phase=cold;mem=low;fp=match;load=",
            "",
        };
        for (const char* k : bad) {
            if (autotuneScenarioFromKey(k, &p)) {
                why = std::string("非法键未拒收: '") + k + "'";
                break;
            }
        }
    }
    report("k04_scenario_detection", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 3. 场景矩阵选择（16 场景逐一 + 逐维度配对断言）
// ---------------------------------------------------------------------------
void test_selection_matrix() {
    using namespace engine;
    std::string why;
    AutotuneTable t;
    std::string err;
    if (!loadAutotuneTable(tablePath(), t, &err)) {
        report("k04_selection_matrix", false, "加载失败: " + err);
        return;
    }
    const AutotuneActualFingerprint good = goodActual(t);
    const std::map<std::string, std::string> noExplicit;

    std::array<AutotuneDecision, kAutotuneDimCount> decisions;
    for (int i = 0; i < kAutotuneDimCount; ++i) {
        const AutotuneScenario s = autotuneScenarioAtIndex(i);
        AutotuneActualFingerprint a = good;
        if (s.fingerprint == AutotuneFpState::Mismatch) a.tuneTableMd5 = std::string(32, '0');
        const AutotuneDecision d = autotuneDecide(t, a, obsFor(s), noExplicit, false);
        decisions[static_cast<std::size_t>(i)] = d;
        if (why.empty() && d.scenario_key != autotuneScenarioKey(s)) {
            why = "场景键不符: " + d.scenario_key + " 应 " + autotuneScenarioKey(s);
        }
        const std::string wantProfile = expectedProfile(s);
        if (why.empty() && d.profile != wantProfile) {
            why = d.scenario_key + " profile=" + d.profile + " 应 " + wantProfile;
        }
        if (why.empty()) {
            const std::string cfgWhy = checkConfig(d, wantProfile);
            if (!cfgWhy.empty()) why = d.scenario_key + ": " + cfgWhy;
        }
        if (why.empty() && d.force_baseline) why = "常规决策 force_baseline 不应为 true";
        if (why.empty() && !d.repairs.empty()) why = "合法表项决策不应有 repairs";
        if (why.empty() && d.fingerprint.match != (s.fingerprint == AutotuneFpState::Match)) {
            why = "指纹判定与场景不一致";
        }
    }

    // 逐维度配对断言（每个维度至少 2 个场景 → 正确配置）。
    auto dec = [&](AutotunePhase ph, AutotuneMemory mem, AutotuneLoad ld, bool fpOk) {
        AutotuneScenario s;
        s.phase = ph;
        s.memory = mem;
        s.load = ld;
        s.fingerprint = fpOk ? AutotuneFpState::Match : AutotuneFpState::Mismatch;
        AutotuneActualFingerprint a = good;
        if (!fpOk) a.specMd5 = std::string(32, 'f');
        return autotuneDecide(t, a, obsFor(s), noExplicit, false);
    };
    const AutotuneDecision cold = dec(AutotunePhase::Cold, AutotuneMemory::Low, AutotuneLoad::Low, true);
    const AutotuneDecision warm = dec(AutotunePhase::Warm, AutotuneMemory::Low, AutotuneLoad::Low, true);
    const AutotuneDecision memHigh = dec(AutotunePhase::Warm, AutotuneMemory::High, AutotuneLoad::Low, true);
    const AutotuneDecision loadHigh = dec(AutotunePhase::Warm, AutotuneMemory::Low, AutotuneLoad::High, true);
    const AutotuneDecision fpBad = dec(AutotunePhase::Warm, AutotuneMemory::Low, AutotuneLoad::Low, false);
    if (why.empty()) {
        // 冷 ↔ 热：冷启动 warmup 不含 H04/H06；热态低压低负荷换激进组合（含 H04/H06 与草稿源）。
        if (cold.profile != "cold_warmup" || warm.profile != "aggressive") {
            why = "冷/热 profile 不符: " + cold.profile + " / " + warm.profile;
        } else if (cold.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
                   cold.config.combo[swIndex(TuneSwitch::H06Group)] != 0) {
            why = "冷启动组合不应含 H04/H06";
        } else if (warm.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 1 ||
                   warm.config.combo[swIndex(TuneSwitch::H06Group)] != 1) {
            why = "热态激进组合应含 H04/H06";
        } else if (cold.config.draft_source != "off" || warm.config.draft_source != "lookup") {
            why = "冷/热草稿源不符";
        } else if (cold.config.max_concurrent != 1 || warm.config.max_concurrent != 2) {
            why = "冷/热 serve 并发不符";
        }
    }
    if (why.empty()) {
        // 低压 ↔ 高压：高压关 H04/h06/ROPE_CACHE、并发压到 1/2、J03 压力降级打开。
        if (memHigh.profile != "pressure") why = "高压 profile 应 pressure，实际 " + memHigh.profile;
        else if (memHigh.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
                 memHigh.config.combo[swIndex(TuneSwitch::H06Group)] != 0 ||
                 memHigh.config.combo[swIndex(TuneSwitch::H03FuseRopeCache)] != 0) {
            why = "高压组合应关 H04/H06/ROPE_CACHE";
        } else if (!memHigh.config.j03_evict || !memHigh.config.j03_pressure) {
            why = "高压应开 J03 驱逐 + 压力降级";
        } else if (memHigh.config.max_concurrent != 1 || memHigh.config.max_queue != 2) {
            why = "高压 serve 并发应为 1/2";
        } else if (warm.config.combo[swIndex(TuneSwitch::H05Batch)] != 1 ||
                   memHigh.config.combo[swIndex(TuneSwitch::H05Batch)] != 1) {
            why = "激进/高压都应保留 H05（只有 H05 是共同基础项）";
        }
    }
    if (why.empty()) {
        // 低 load ↔ 高 load：高负荷退保守档（关 H04/H06、并发 1/4、草稿源关）。
        if (loadHigh.profile != "conservative") {
            why = "高 load profile 应 conservative，实际 " + loadHigh.profile;
        } else if (loadHigh.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
                   loadHigh.config.combo[swIndex(TuneSwitch::H06Group)] != 0) {
            why = "高 load 保守组合不应含 H04/H06";
        } else if (loadHigh.config.max_concurrent != 1 || loadHigh.config.max_queue != 4 ||
                   loadHigh.config.draft_source != "off") {
            why = "高 load 应为 1/4 + 草稿源 off";
        }
    }
    if (why.empty()) {
        // 指纹匹配 ↔ 失配：失配 → 全部优化关闭（强制基线），与表项无关。
        if (fpBad.profile != "baseline_fingerprint_mismatch" || fpBad.force_baseline) {
            why = "失配 profile 应 baseline_fingerprint_mismatch 且 force_baseline=false";
        } else if (!tuneComboIsAllOff(fpBad.config.combo) || fpBad.config.min_tokens != 0 ||
                   fpBad.config.j03_evict || fpBad.config.j03_pressure ||
                   fpBad.config.draft_source != "off" || fpBad.config.max_concurrent != 2) {
            why = "失配配置应全关（基线）";
        } else if (fpBad.fingerprint.match || fpBad.fingerprint.mismatched.size() != 1 ||
                   fpBad.fingerprint.mismatched[0] != "spec_md5") {
            why = "失配字段记录应只含 spec_md5";
        }
    }
    report("k04_selection_matrix", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 4. 联合指纹：spec_md5 / model / tune_table_md5 任一失配 → mismatch → 基线
// ---------------------------------------------------------------------------
void test_joint_fingerprint() {
    using namespace engine;
    std::string why;
    AutotuneTable t;
    std::string err;
    if (!loadAutotuneTable(tablePath(), t, &err)) {
        report("k04_joint_fingerprint", false, "加载失败: " + err);
        return;
    }
    const AutotuneActualFingerprint good = goodActual(t);
    const AutotuneFingerprintCheck okc = autotuneCheckFingerprint(t.fingerprint, good);
    if (!okc.match || !okc.mismatched.empty()) why = "匹配指纹应 match 且无失配字段";

    const char* fields[3] = {"spec_md5", "model", "tune_table_md5"};
    for (int k = 0; k < 3 && why.empty(); ++k) {
        AutotuneActualFingerprint a = good;
        if (k == 0) a.specMd5 = std::string(32, 'a');
        if (k == 1) a.model = "Qwen4-Other-Model";
        if (k == 2) a.tuneTableMd5 = std::string(32, 'b');
        const AutotuneFingerprintCheck c = autotuneCheckFingerprint(t.fingerprint, a);
        if (c.match || c.mismatched.size() != 1 || c.mismatched[0] != fields[k]) {
            why = std::string("单项失配 ") + fields[k] + " 判定不符";
            break;
        }
        // 失配 → 决策强制基线（无论场景多"激进"：热态/低压/低 load）。
        AutotuneObservation o;
        o.first_request_completed = true;
        o.quota_bytes = 1000;
        o.pool_live_bytes = 100;
        o.load1 = 1.0;
        o.fingerprint_match = true;  // 故意传 true：决策必须自己重算联合指纹
        const AutotuneDecision d = autotuneDecide(t, a, o, {}, false);
        if (d.profile != "baseline_fingerprint_mismatch") {
            why = "失配后 profile 应 baseline_fingerprint_mismatch，实际 " + d.profile;
        } else if (!tuneComboIsAllOff(d.config.combo) || d.config.min_tokens != 0 ||
                   d.config.j03_evict || d.config.j03_pressure || d.config.draft_source != "off") {
            why = "失配后配置应全关";
        } else if (!contains(d.reason, fields[k])) {
            why = "失配 reason 应点名失配字段 " + std::string(fields[k]);
        } else if (d.repairs.size() != 0) {
            why = "失配基线不应有 repairs";
        } else if (d.sourceOf("QWEN4EXP_H05_BATCH") != AutotuneSource::ForcedBaseline) {
            why = "失配基线来源应为 forced-baseline";
        }
    }
    // 空 actual 字段（读失败）也算失配。
    if (why.empty()) {
        AutotuneActualFingerprint a = good;
        a.model.clear();
        const AutotuneFingerprintCheck c = autotuneCheckFingerprint(t.fingerprint, a);
        if (c.match || c.mismatched.size() != 1 || c.mismatched[0] != "model") {
            why = "actual 空字段应判失配";
        }
    }
    report("k04_joint_fingerprint", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 5. 强制基线：FORCE_BASELINE=1 → 全部优化关闭（压过表与显式 env）
// ---------------------------------------------------------------------------
void test_force_baseline() {
    using namespace engine;
    std::string why;
    EnvGuard guard;
    clearKnobEnv();

    // env 判定：只认 "1"。
    if (autotuneEnvFlag(kAutotuneForceBaselineEnv)) why = "未设时 forceBaseline 应为 false";
    setenv("QWEN4EXP_FORCE_BASELINE", "true", 1);
    if (why.empty() && autotuneEnvFlag(kAutotuneForceBaselineEnv)) why = "true 不应算强制基线（只认 \"1\"）";
    setenv("QWEN4EXP_FORCE_BASELINE", "1", 1);
    if (why.empty() && !forceBaselineFromEnv()) why = "FORCE_BASELINE=1 应判定为 true";
    unsetenv("QWEN4EXP_FORCE_BASELINE");

    AutotuneTable t;
    std::string err;
    if (why.empty() && !loadAutotuneTable(tablePath(), t, &err)) why = "加载失败: " + err;
    const AutotuneActualFingerprint good = why.empty() ? goodActual(t) : AutotuneActualFingerprint{};

    // 最"激进"的场景（热态/低压/低 load）→ 表项为 aggressive；强制基线仍全关。
    AutotuneObservation warm;
    warm.first_request_completed = true;
    warm.quota_bytes = 1000;
    warm.pool_live_bytes = 100;
    warm.load1 = 1.0;
    if (why.empty()) {
        const AutotuneDecision d = autotuneDecide(t, good, warm, {}, true);
        if (!d.force_baseline) why = "force_baseline 标志应为 true";
        if (why.empty() && d.profile != "forced_baseline") why = "profile 应 forced_baseline";
        if (why.empty() && !tuneComboIsAllOff(d.config.combo)) why = "强制基线组合应全关";
        if (why.empty()) {
            const std::string cw = checkConfig(d, "forced_baseline");
            if (!cw.empty()) why = "强制基线配置不符: " + cw;
        }
        if (why.empty() && d.scenario_key != "phase=warm;mem=low;fp=match;load=low") {
            why = "场景键仍应如实记录（决策结果强制基线）";
        }
        if (why.empty()) {
            for (const auto& k : d.knobs) {
                if (k.source != AutotuneSource::ForcedBaseline) {
                    why = "强制基线所有 knob 来源应为 forced-baseline，实际 " + k.env + "=" +
                          autotuneSourceName(k.source);
                    break;
                }
            }
        }
    }

    // 显式 env 也不能把优化重新打开：源全为 ForcedBaseline，落 env 全关。
    if (why.empty()) {
        std::map<std::string, std::string> explicit_env = {
            {"QWEN4EXP_H02_PACK", "1"},       {"QWEN4EXP_H04_SIMDGROUP", "1"},
            {"QWEN4EXP_H05_BATCH", "1"},      {"QWEN4EXP_H06_GROUP", "1"},
            {"QWEN4EXP_H06_MIN_TOKENS", "0"}, {"QWEN4EXP_SERVE_MAX_CONCURRENT", "8"},
            {"QWEN4EXP_SERVE_MAX_QUEUE", "16"}, {"QWEN4EXP_J03_EVICT", "1"},
            {"QWEN4EXP_J03_PRESSURE", "1"},   {"QWEN4EXP_SPEC", "1"},
            {"QWEN4EXP_DRAFT_SOURCE", "lookup"}, {"QWEN4EXP_DRAFT_LOOKUP", "1"},
            {"QWEN4EXP_ADAPTIVE", "1"},
        };
        // 先把显式 env 真的设进进程环境（模拟操作员已设）。
        for (const auto& kv : explicit_env) setenv(kv.first.c_str(), kv.second.c_str(), 1);
        const AutotuneDecision d = autotuneDecide(t, good, warm, explicit_env, true);
        if (d.config.combo[swIndex(TuneSwitch::H05Batch)] != 0 ||
            d.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
            d.config.combo[swIndex(TuneSwitch::H06Group)] != 0) {
            why = "强制基线应压过显式优化 env";
        }
        if (why.empty() && (d.config.max_concurrent != 2 || d.config.max_queue != 8 ||
                            d.config.j03_evict || d.config.j03_pressure ||
                            d.config.draft_source != "off" || d.config.min_tokens != 0)) {
            why = "强制基线配置应回到默认基线 2/8、J03 关、草稿源 off、MIN_TOKENS 0";
        }
        if (why.empty()) {
            std::string aerr;
            if (!autotuneApplyEnv(d, &aerr)) why = "apply 失败: " + aerr;
        }
        if (why.empty()) {
            for (int i = 0; i < kTuneSwitchCount; ++i) {
                const std::string got =
                    envOf(tuneSwitchEnv(static_cast<TuneSwitch>(i)));
                if (got != "0") {
                    why = std::string("落 env 后 ") + tuneSwitchEnv(static_cast<TuneSwitch>(i)) +
                          "=" + got + "（应 0）";
                    break;
                }
            }
        }
        if (why.empty() && envOf("QWEN4EXP_H06_MIN_TOKENS") != "0") why = "MIN_TOKENS 应 0";
        if (why.empty() && envOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != "2") why = "并发应 2";
        if (why.empty() && envOf("QWEN4EXP_SERVE_MAX_QUEUE") != "8") why = "队列应 8";
        if (why.empty() && envOf("QWEN4EXP_J03_EVICT") != "0") why = "J03_EVICT 应 0";
        if (why.empty() && envOf("QWEN4EXP_J03_PRESSURE") != "0") why = "J03_PRESSURE 应 0";
        if (why.empty() && envOf("QWEN4EXP_SPEC") != "0") why = "SPEC 应 0";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_SOURCE") != "off") why = "DRAFT_SOURCE 应 off";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_LOOKUP") != "0") why = "DRAFT_LOOKUP 应 0";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_MTP") != "0") why = "DRAFT_MTP 应 0";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_DFLASH") != "0") why = "DRAFT_DFLASH 应 0";
        if (why.empty() && envOf("QWEN4EXP_ADAPTIVE") != "0") why = "ADAPTIVE 应 0";
        if (why.empty()) {
            // token 口径的代码级等价：强制基线落地的组合 == H07 全关 == 无 autotune 的基线组合
            // （tuneComboAllOff）；两路生成用同一组合 → 同一代码路径（真模型 token 逐 id 对拍见报告）。
            TuneOverride ov;
            TuneEntry offEntry;
            std::uint32_t offMin = 99;
            const TuneCombo viaTune = tuneEffectiveCombo(offEntry, ov, &offMin);
            if (!tuneComboIsAllOff(viaTune) || offMin != 8) why = "H07 全关组合应全关（min=8 无关）";
            if (why.empty() && d.config.combo != viaTune) why = "强制基线组合应等于 tuneComboAllOff()";
            if (why.empty() && d.config.combo != autotuneBaselineConfig().combo) {
                why = "强制基线组合应等于默认基线组合";
            }
        }
    }
    report("k04_force_baseline", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 6. env 优先级链：显式 env > 场景表 > 默认基线
// ---------------------------------------------------------------------------
void test_env_priority() {
    using namespace engine;
    std::string why;
    EnvGuard guard;
    clearKnobEnv();
    AutotuneTable t;
    std::string err;
    if (!loadAutotuneTable(tablePath(), t, &err)) {
        report("k04_env_priority", false, "加载失败: " + err);
        return;
    }
    const AutotuneActualFingerprint good = goodActual(t);
    AutotuneObservation warm;
    warm.first_request_completed = true;
    warm.quota_bytes = 1000;
    warm.pool_live_bytes = 100;
    warm.load1 = 1.0;  // aggressive：H05=1 H06=1 H04=1 H03*3=1；serve 2/8；j03 1/0；draft lookup

    // (a) 表 > 默认：表项显式给的值来源 = table。
    {
        const AutotuneDecision d = autotuneDecide(t, good, warm, {}, false);
        if (d.profile != "aggressive") why = "基准决策应 aggressive";
        if (why.empty() && d.sourceOf("QWEN4EXP_H05_BATCH") != AutotuneSource::Table) {
            why = "H05 来源应 table";
        }
        if (why.empty() && d.sourceOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != AutotuneSource::Table) {
            why = "serve 并发来源应 table";
        }
        if (why.empty() && d.sourceOf("QWEN4EXP_DRAFT_SOURCE") != AutotuneSource::Table) {
            why = "draft 源来源应 table";
        }
        if (why.empty() && d.valueOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != "2") why = "并发应 2";
    }
    // (b) 显式 > 表：显式值生效且来源 = explicit；未显式的仍取表。
    if (why.empty()) {
        const std::map<std::string, std::string> ex = {
            {"QWEN4EXP_SERVE_MAX_CONCURRENT", "5"},
            {"QWEN4EXP_H06_MIN_TOKENS", "16"},
            {"QWEN4EXP_H03_FUSE_HC", "0"},
            {"QWEN4EXP_J03_PRESSURE", "1"},
            {"QWEN4EXP_DRAFT_SOURCE", "adaptive"},
        };
        const AutotuneDecision d = autotuneDecide(t, good, warm, ex, false);
        if (d.valueOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != "5" ||
            d.sourceOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != AutotuneSource::Explicit) {
            why = "显式并发 5 应胜表值 2";
        }
        if (why.empty() && (d.config.max_concurrent != 5 ||
                            d.sourceOf("QWEN4EXP_SERVE_MAX_QUEUE") != AutotuneSource::Table ||
                            d.config.max_queue != 8)) {
            why = "显式只覆盖并发，队列仍取表 8";
        }
        if (why.empty() && (d.config.min_tokens != 16 ||
                            d.sourceOf("QWEN4EXP_H06_MIN_TOKENS") != AutotuneSource::Explicit)) {
            why = "显式 MIN_TOKENS=16 应生效";
        }
        if (why.empty() && (d.config.combo[swIndex(TuneSwitch::H03FuseHc)] != 0 ||
                            d.sourceOf("QWEN4EXP_H03_FUSE_HC") != AutotuneSource::Explicit)) {
            why = "显式关 H03_FUSE_HC 应生效";
        }
        // 显式 J03_PRESSURE=1：表里 evict=1（aggressive 有驱逐）→ 合法，免收敛。
        if (why.empty() && (!d.config.j03_pressure || d.repairs.size() != 0)) {
            why = "显式 J03_PRESSURE=1 应生效且无需收敛";
        }
        if (why.empty() && (d.config.draft_source != "adaptive" ||
                            d.valueOf("QWEN4EXP_ADAPTIVE") != "1" ||
                            d.valueOf("QWEN4EXP_SPEC") != "1" ||
                            d.sourceOf("QWEN4EXP_ADAPTIVE") != AutotuneSource::ExplicitDerived ||
                            d.valueOf("QWEN4EXP_DRAFT_LOOKUP") != "0")) {
            why = "显式草稿源 adaptive 应派生 ADAPTIVE=1、SPEC=1、DRAFT_LOOKUP=0（来源 explicit-derived）";
        }
        if (why.empty() && (d.valueOf("QWEN4EXP_H05_BATCH") != "1" ||
                            d.sourceOf("QWEN4EXP_H05_BATCH") != AutotuneSource::Table)) {
            why = "未显式的 H05 仍取表 1";
        }
    }
    // (c) 非法显式值 = 未设（落回表值）。
    if (why.empty()) {
        const std::map<std::string, std::string> ex = {
            {"QWEN4EXP_SERVE_MAX_CONCURRENT", "999"}, {"QWEN4EXP_H06_MIN_TOKENS", "abc"},
            {"QWEN4EXP_DRAFT_SOURCE", "eagle"},       {"QWEN4EXP_H05_BATCH", "true"},
        };
        const AutotuneDecision d = autotuneDecide(t, good, warm, ex, false);
        if (d.config.max_concurrent != 2 ||
            d.sourceOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != AutotuneSource::Table) {
            why = "非法并发 999 应被忽略（落回表 2）";
        }
        if (why.empty() && d.config.min_tokens != 8) why = "非法 MIN_TOKENS 应被忽略";
        if (why.empty() && (d.config.draft_source != "lookup" ||
                            d.sourceOf("QWEN4EXP_DRAFT_SOURCE") != AutotuneSource::Table)) {
            why = "非法草稿源应被忽略（落回表 lookup）";
        }
        // 开关只认 "1"（与下游 h04/h05/h06 同形）："true" → 0（仍是显式覆盖）。
        if (why.empty() && (d.config.combo[swIndex(TuneSwitch::H05Batch)] != 0 ||
                            d.sourceOf("QWEN4EXP_H05_BATCH") != AutotuneSource::Explicit)) {
            why = "显式 H05=\"true\" 按下游语义应归一为 0";
        }
    }
    // (d) 默认基线：表项省略全部配置字段 → 各开关来源 = default，值 = 默认基线。
    if (why.empty()) {
        AutotuneTable minimal = t;
        AutotuneScenario ws;
        ws.phase = AutotunePhase::Warm;
        ws.memory = AutotuneMemory::Low;
        ws.fingerprint = AutotuneFpState::Match;
        ws.load = AutotuneLoad::Low;
        const int idx = ws.index();
        AutotuneEntry en;
        en.scenario = ws;
        en.profile = "minimal_default";
        en.reason = "省略全部配置字段 → 默认基线（test）";
        // config.has_* 全 false。
        minimal.entries[static_cast<std::size_t>(idx)] = en;
        const AutotuneDecision d = autotuneDecide(minimal, good, warm, {}, false);
        if (d.profile != "minimal_default") why = "最小表项 profile 不符";
        if (why.empty() && !tuneComboIsAllOff(d.config.combo)) why = "默认组合应全关";
        if (why.empty() && d.config.min_tokens != 8) why = "默认 MIN_TOKENS 应 8（H06 出厂默认）";
        if (why.empty() && (d.config.max_concurrent != 2 || d.config.max_queue != 8)) {
            why = "默认 serve 并发应 2/8";
        }
        if (why.empty() && (d.config.j03_evict || d.config.j03_pressure ||
                            d.config.draft_source != "off")) {
            why = "默认 J03 关、草稿源 off";
        }
        if (why.empty()) {
            for (const auto& k : d.knobs) {
                if (k.source != AutotuneSource::Default) {
                    why = "最小表项所有来源应为 default，实际 " + k.env + "=" +
                          autotuneSourceName(k.source);
                    break;
                }
            }
        }
        // 显式 > 默认：显式值仍然胜出。
        if (why.empty()) {
            const std::map<std::string, std::string> ex = {
                {"QWEN4EXP_H05_BATCH", "1"}, {"QWEN4EXP_SERVE_MAX_CONCURRENT", "4"},
                {"QWEN4EXP_DRAFT_SOURCE", "lookup"}};
            const AutotuneDecision d2 = autotuneDecide(minimal, good, warm, ex, false);
            if (d2.config.combo[swIndex(TuneSwitch::H05Batch)] != 1 ||
                d2.sourceOf("QWEN4EXP_H05_BATCH") != AutotuneSource::Explicit ||
                d2.config.max_concurrent != 4 || d2.config.draft_source != "lookup") {
                why = "显式 env 应胜默认基线";
            }
            if (why.empty() && d2.sourceOf("QWEN4EXP_SERVE_MAX_QUEUE") != AutotuneSource::Default) {
                why = "未显式的队列仍应为 default 8";
            }
        }
    }
    report("k04_env_priority", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 7. 不兼容防护：坏表拒载 + 决策层收敛
// ---------------------------------------------------------------------------
void test_bad_tables() {
    using namespace engine;
    std::string why;
    const std::string base = readFile(tablePath());
    if (base.empty()) {
        report("k04_bad_tables", false, "读场景表失败");
        return;
    }
    struct Mut {
        const char* name;
        const char* from;
        const char* to;
        const char* expect;
    };
    // 说明：mutations 只改一处，期望 parse 失败且 error 含 expect 关键词。
    const Mut muts[] = {
        {"H06_without_H02_or_H05", "\"H05_BATCH\": 0,\n        \"H06_GROUP\": 0",
         "\"H05_BATCH\": 0,\n        \"H06_GROUP\": 1", "守卫"},
        {"H04_H05_without_H06", "\"H04_SIMDGROUP\": 0,\n        \"H05_BATCH\": 1,\n        \"H06_GROUP\": 0",
         "\"H04_SIMDGROUP\": 1,\n        \"H05_BATCH\": 1,\n        \"H06_GROUP\": 0", "守卫"},
        {"pressure_without_evict", "\"j03\": {\n        \"evict\": 1,\n        \"pressure\": 0\n      },",
         "\"j03\": {\n        \"evict\": 0,\n        \"pressure\": 1\n      },", "守卫"},
        {"unknown_switch", "\"H02_PACK\": 0,", "\"H02_PACKX\": 0,", "未知开关名"},
        {"unknown_top_field", "\"protocol\":", "\"protocolx\":", "未知字段"},
        {"unknown_entry_field", "\"profile\": \"cold_warmup\",", "\"profile\": \"cold_warmup\",\n      \"weights\": 1,",
         "未知字段"},
        {"bad_draft_source", "\"draft_source\": \"lookup\"", "\"draft_source\": \"eagle\"", "draft_source"},
        {"bad_scenario_key", "\"key\": \"phase=cold;mem=low;fp=match;load=low\"",
         "\"key\": \"phase=hot;mem=low;fp=match;load=low\"", "key 非法"},
        {"missing_fingerprint_field", "\"tune_table_md5\":", "\"tune_md5\":", "fingerprint"},
        {"bad_md5", "\"spec_md5\": \"6eb106dd78d9a1f48aed2c8a5f67e14f\"",
         "\"spec_md5\": \"NOT-AN-MD5\"", "spec_md5"},
        {"concurrent_gt_queue", "\"max_concurrent\": 1,\n        \"max_queue\": 4",
         "\"max_concurrent\": 9,\n        \"max_queue\": 4", "max_concurrent"},
        {"min_tokens_out_of_range", "\"min_tokens\": 8,", "\"min_tokens\": 99999,", "min_tokens"},
        {"bad_combo_value", "\"H02_PACK\": 0,", "\"H02_PACK\": 2,", "combo"},
        {"missing_reason", "\"reason\": \"冷启动", "\"reasonx\": \"冷启动", "reason"},
        {"missing_profile", "\"profile\": \"cold_warmup\",", "\"profilex\": \"cold_warmup\",", "profile"},
        {"bad_version", "\"version\": 1,", "\"version\": 2,", "version"},
    };
    for (const auto& m : muts) {
        if (!why.empty()) break;
        std::string s = base;
        const std::string r = replaceOnce(&s, m.from, m.to);
        if (!r.empty()) {
            why = std::string(m.name) + ": " + r;
            break;
        }
        AutotuneTable marker;
        marker.version = 7;
        marker.protocol = "marker-untouched";
        AutotuneTable out = marker;
        std::string err;
        if (parseAutotuneTable(s, out, &err)) {
            why = std::string(m.name) + ": 坏表未被拒收";
            break;
        }
        if (!contains(err, m.expect)) {
            why = std::string(m.name) + ": 错误信息未含 '" + m.expect + "'，实际: " + err;
            break;
        }
        if (out.version != marker.version || out.protocol != marker.protocol) {
            why = std::string(m.name) + ": 拒收时污染了 out";
            break;
        }
    }
    // 缺场景：删掉最后一个场景对象（最后一个 "    }" 前的那个对象）。
    if (why.empty()) {
        std::string s = base;
        const std::size_t pos = s.rfind(",\n    {");
        if (pos == std::string::npos) why = "找不到最后一个场景对象";
        else {
            const std::size_t end = s.rfind("\n  ]");
            s.erase(pos, end - pos);
            AutotuneTable out;
            std::string err;
            if (parseAutotuneTable(s, out, &err)) why = "缺场景表未被拒收";
            else if (!contains(err, "不完整")) why = "缺场景错误信息未含『不完整』: " + err;
        }
    }
    // 重复场景键：把第二个场景的 key 改成第一个的 key。
    if (why.empty()) {
        std::string s = base;
        const std::string first = "phase=cold;mem=low;fp=match;load=low";
        const std::string second = "phase=cold;mem=low;fp=match;load=high";
        const std::size_t p1 = s.find(first);
        const std::size_t p2 = s.find(second);
        if (p1 == std::string::npos || p2 == std::string::npos) why = "找不到场景键";
        else {
            s.replace(p2, second.size(), first);
            AutotuneTable out;
            std::string err;
            if (parseAutotuneTable(s, out, &err)) why = "重复场景键未被拒收";
            else if (!contains(err, "重复")) why = "重复键错误信息未含『重复』: " + err;
        }
    }
    // 语法坏 JSON。
    if (why.empty()) {
        AutotuneTable out;
        std::string err;
        if (parseAutotuneTable("{\"version\": 1,", out, &err)) why = "坏 JSON 未被拒收";
    }

    // 决策层收敛：合法表 + 显式 env 造成守卫违反 → 不出不兼容组合，记 repairs + source=guard。
    if (why.empty()) {
        AutotuneTable t;
        std::string err;
        if (!loadAutotuneTable(tablePath(), t, &err)) {
            why = "加载失败: " + err;
        } else {
            const AutotuneActualFingerprint good = goodActual(t);
            AutotuneObservation warm;
            warm.first_request_completed = true;
            warm.quota_bytes = 1000;
            warm.pool_live_bytes = 100;
            warm.load1 = 1.0;  // aggressive：H05=1 H06=1 H04=1
            // R2：显式关 H06 → H04+H05 无 H06 → 收敛关 H04。
            {
                const std::map<std::string, std::string> ex = {{"QWEN4EXP_H06_GROUP", "0"}};
                const AutotuneDecision d = autotuneDecide(t, good, warm, ex, false);
                if (d.config.combo[swIndex(TuneSwitch::H06Group)] != 0 ||
                    d.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
                    d.config.combo[swIndex(TuneSwitch::H05Batch)] != 1) {
                    why = "R2 收敛不对：H06=0 时应关 H04、保留 H05";
                } else if (d.repairs.size() != 1 || d.repairs[0].rule != "R2") {
                    why = "R2 应收敛 1 条（R2）";
                } else if (d.sourceOf("QWEN4EXP_H04_SIMDGROUP") != AutotuneSource::Guard) {
                    why = "被收敛的 H04 来源应为 guard";
                } else {
                    AutotuneConfig copy = d.config;
                    if (!autotuneRepairConfig(&copy).empty()) why = "收敛后仍不满足守卫";
                }
            }
            // R1：显式关 H05（H02 也 0）→ H06 失去布局依赖 → 收敛关 H06；H04 单独留（无 H05 不触发 R2）。
            if (why.empty()) {
                const std::map<std::string, std::string> ex = {{"QWEN4EXP_H05_BATCH", "0"}};
                const AutotuneDecision d = autotuneDecide(t, good, warm, ex, false);
                if (d.config.combo[swIndex(TuneSwitch::H06Group)] != 0 ||
                    d.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 1) {
                    why = "R1+R2 收敛不对：关 H05 后 H06→0，H04 留 1（无 H05 不构成 H04+H05 变慢组合）";
                } else if (d.repairs.size() != 1 || d.repairs[0].rule != "R1") {
                    why = "应只有 R1 一条收敛";
                }
            }
            // R3：压力场景显式关 J03_EVICT → J03_PRESSURE 收敛为 0。
            if (why.empty()) {
                AutotuneObservation hi = warm;
                hi.pool_live_bytes = 900;  // pressure：j03 evict=1 pressure=1
                const std::map<std::string, std::string> ex = {{"QWEN4EXP_J03_EVICT", "0"}};
                const AutotuneDecision d = autotuneDecide(t, good, hi, ex, false);
                if (d.profile != "pressure") why = "基准应 pressure";
                else if (d.config.j03_evict || d.config.j03_pressure) {
                    why = "R3 收敛不对：evict=0 时 pressure 必须为 0";
                } else if (d.repairs.size() != 1 || d.repairs[0].rule != "R3") {
                    why = "应只有 R3 一条收敛";
                } else if (d.sourceOf("QWEN4EXP_J03_PRESSURE") != AutotuneSource::Guard) {
                    why = "被收敛的 J03_PRESSURE 来源应为 guard";
                }
            }
            // 全量：合法表 16 个场景（空显式 env）的决策全部满足守卫。
            if (why.empty()) {
                for (int i = 0; i < kAutotuneDimCount && why.empty(); ++i) {
                    const AutotuneScenario s = autotuneScenarioAtIndex(i);
                    AutotuneActualFingerprint a = good;
                    if (s.fingerprint == AutotuneFpState::Mismatch) {
                        a.tuneTableMd5 = std::string(32, 'c');
                    }
                    const AutotuneDecision d = autotuneDecide(t, a, obsFor(s), {}, false);
                    AutotuneConfig copy = d.config;
                    if (!autotuneRepairConfig(&copy).empty()) {
                        why = "场景 " + autotuneScenarioKey(s) + " 决策后仍不满足守卫";
                    }
                }
            }
        }
    }
    report("k04_bad_tables", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 8. env 应用：值逐项写对；显式 env 不被覆盖
// ---------------------------------------------------------------------------
void test_apply_env() {
    using namespace engine;
    std::string why;
    EnvGuard guard;
    clearKnobEnv();
    AutotuneTable t;
    std::string err;
    if (!loadAutotuneTable(tablePath(), t, &err)) {
        report("k04_apply_env", false, "加载失败: " + err);
        return;
    }
    const AutotuneActualFingerprint good = goodActual(t);
    AutotuneObservation warm;
    warm.first_request_completed = true;
    warm.quota_bytes = 1000;
    warm.pool_live_bytes = 100;
    warm.load1 = 1.0;

    // 场景表值落到 env（无显式 env）。
    {
        const AutotuneDecision d = autotuneDecide(t, good, warm, {}, false);
        std::string aerr;
        if (!autotuneApplyEnv(d, &aerr)) why = "apply 失败: " + aerr;
        if (why.empty()) {
            for (int i = 0; i < kTuneSwitchCount; ++i) {
                const char* env = tuneSwitchEnv(static_cast<TuneSwitch>(i));
                const std::string want = d.config.combo[static_cast<std::size_t>(i)] != 0 ? "1" : "0";
                if (envOf(env) != want && why.empty()) why = std::string(env) + " 落 env 不符";
            }
        }
        if (why.empty() && envOf("QWEN4EXP_H06_MIN_TOKENS") != "8") why = "MIN_TOKENS 应 8";
        if (why.empty() && envOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != "2") why = "并发应 2";
        if (why.empty() && envOf("QWEN4EXP_SERVE_MAX_QUEUE") != "8") why = "队列应 8";
        if (why.empty() && envOf("QWEN4EXP_J03_EVICT") != "1") why = "J03_EVICT 应 1";
        if (why.empty() && envOf("QWEN4EXP_J03_PRESSURE") != "0") why = "J03_PRESSURE 应 0";
        if (why.empty() && envOf("QWEN4EXP_SPEC") != "1") why = "SPEC 应 1";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_SOURCE") != "lookup") why = "DRAFT_SOURCE 应 lookup";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_LOOKUP") != "1") why = "DRAFT_LOOKUP 应 1";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_MTP") != "0") why = "DRAFT_MTP 应 0";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_DFLASH") != "0") why = "DRAFT_DFLASH 应 0";
        if (why.empty() && envOf("QWEN4EXP_ADAPTIVE") != "0") why = "ADAPTIVE 应 0";
    }
    // 显式 env 不被覆盖：先设进程 env，并把它们放进 explicit 快照。
    if (why.empty()) {
        clearKnobEnv();
        setenv("QWEN4EXP_SERVE_MAX_CONCURRENT", "5", 1);
        setenv("QWEN4EXP_H03_FUSE_HC", "0", 1);
        setenv("QWEN4EXP_J03_EVICT", "0", 1);
        const std::map<std::string, std::string> ex = {
            {"QWEN4EXP_SERVE_MAX_CONCURRENT", "5"},
            {"QWEN4EXP_H03_FUSE_HC", "0"},
            {"QWEN4EXP_J03_EVICT", "0"},
        };
        const AutotuneDecision d = autotuneDecide(t, good, warm, ex, false);
        std::string aerr;
        if (!autotuneApplyEnv(d, &aerr)) why = "apply 失败: " + aerr;
        if (why.empty() && envOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != "5") {
            why = "显式并发 5 被覆盖为 " + envOf("QWEN4EXP_SERVE_MAX_CONCURRENT");
        }
        if (why.empty() && envOf("QWEN4EXP_H03_FUSE_HC") != "0") why = "显式 H03_FUSE_HC=0 被覆盖";
        if (why.empty() && envOf("QWEN4EXP_J03_EVICT") != "0") why = "显式 J03_EVICT=0 被覆盖";
        // 未显式的项由表写入（SPEC/DRAFT_* 等）。
        if (why.empty() && envOf("QWEN4EXP_H05_BATCH") != "1") why = "未显式的 H05 应由表写 1";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_LOOKUP") != "1") why = "DRAFT_LOOKUP 应由表写 1";
    }
    // 显式 DRAFT_SOURCE=adaptive（未显式 SPEC/ADAPTIVE）→ 派生开关必须由 apply 写入 env。
    if (why.empty()) {
        clearKnobEnv();
        setenv("QWEN4EXP_DRAFT_SOURCE", "adaptive", 1);
        const std::map<std::string, std::string> ex = {{"QWEN4EXP_DRAFT_SOURCE", "adaptive"}};
        const AutotuneDecision d = autotuneDecide(t, good, warm, ex, false);
        std::string aerr;
        if (!autotuneApplyEnv(d, &aerr)) why = "apply 失败: " + aerr;
        if (why.empty() && envOf("QWEN4EXP_DRAFT_SOURCE") != "adaptive") why = "显式 DRAFT_SOURCE 应保留 adaptive";
        if (why.empty() && envOf("QWEN4EXP_SPEC") != "1") why = "显式 adaptive 应派生写入 SPEC=1";
        if (why.empty() && envOf("QWEN4EXP_ADAPTIVE") != "1") why = "显式 adaptive 应派生写入 ADAPTIVE=1";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_LOOKUP") != "0") why = "显式 adaptive 应派生写入 DRAFT_LOOKUP=0";
        if (why.empty() && d.sourceOf("QWEN4EXP_ADAPTIVE") != AutotuneSource::ExplicitDerived) {
            why = "派生项来源应 explicit-derived";
        }
    }
    // baseline（失配）→ 草稿源 off 落 env：SPEC 0 / DRAFT_SOURCE off / DRAFT_* 0 / ADAPTIVE 0。
    if (why.empty()) {
        clearKnobEnv();
        setenv("QWEN4EXP_SPEC", "1", 1);
        setenv("QWEN4EXP_DRAFT_LOOKUP", "1", 1);
        setenv("QWEN4EXP_DRAFT_SOURCE", "lookup", 1);
        setenv("QWEN4EXP_ADAPTIVE", "1", 1);
        AutotuneActualFingerprint bad = good;
        bad.tuneTableMd5 = std::string(32, 'd');
        const AutotuneDecision d = autotuneDecide(t, bad, warm, {}, false);
        std::string aerr;
        if (!autotuneApplyEnv(d, &aerr)) why = "apply 失败: " + aerr;
        if (why.empty() && envOf("QWEN4EXP_SPEC") != "0") why = "基线 SPEC 应 0";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_SOURCE") != "off") why = "基线 DRAFT_SOURCE 应 off";
        if (why.empty() && envOf("QWEN4EXP_DRAFT_LOOKUP") != "0") why = "基线 DRAFT_LOOKUP 应 0";
        if (why.empty() && envOf("QWEN4EXP_ADAPTIVE") != "0") why = "基线 ADAPTIVE 应 0";
        if (why.empty() && envOf("QWEN4EXP_H05_BATCH") != "0") why = "基线 H05 应 0";
    }
    report("k04_apply_env", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 9. 可观测：决策 JSON 与历史摘要
// ---------------------------------------------------------------------------
void test_observability() {
    using namespace engine;
    std::string why;
    AutotuneTable t;
    std::string err;
    if (!loadAutotuneTable(tablePath(), t, &err)) {
        report("k04_observability", false, "加载失败: " + err);
        return;
    }
    const AutotuneActualFingerprint good = goodActual(t);
    AutotuneObservation warm;
    warm.first_request_completed = true;
    warm.quota_bytes = 1000;
    warm.pool_live_bytes = 100;
    warm.load1 = 1.0;

    const AutotuneDecision d = autotuneDecide(t, good, warm, {}, false);
    const std::string j = autotuneDecisionJson(d, 7);
    if (!jsonBalanced(j)) why = "决策 JSON 括号/引号不配平";
    if (why.empty() && !contains(j, "\"seq\":7")) why = "缺 seq";
    if (why.empty() && !contains(j, "\"key\":\"phase=warm;mem=low;fp=match;load=low\"")) {
        why = "缺场景键";
    }
    if (why.empty() && !contains(j, "\"profile\":\"aggressive\"")) why = "缺 profile";
    if (why.empty() && !contains(j, "\"combo\":" + std::string("\"") + tuneComboName(d.config.combo) + "\"")) {
        why = "缺组合名";
    }
    if (why.empty() && !contains(j, "\"combo_all_off\":false")) why = "缺 combo_all_off";
    if (why.empty() && !contains(j, "\"min_tokens\":8")) why = "缺 min_tokens";
    if (why.empty() && !contains(j, "\"serve\":{\"max_concurrent\":2,\"max_queue\":8}")) why = "缺 serve";
    if (why.empty() && !contains(j, "\"j03\":{\"evict\":true,\"pressure\":false}")) why = "缺 j03";
    if (why.empty() && !contains(j, "\"draft_source\":\"lookup\"")) why = "缺 draft_source";
    if (why.empty() && !contains(j, "\"spec\":true,\"adaptive\":false")) why = "缺 spec/adaptive";
    if (why.empty() && !contains(j, "\"QWEN4EXP_H05_BATCH\":\"table\"")) why = "缺 sources 依据";
    if (why.empty() && !contains(j, "\"fingerprint\":{\"status\":\"match\",\"mismatched\":[]}")) {
        why = "缺指纹状态";
    }
    if (why.empty() && !contains(j, "\"repairs\":[]")) why = "缺 repairs";
    if (why.empty() && !contains(j, "\"reason\":\"")) why = "缺 reason";
    // 失配决策：status mismatch + 失配字段 + forced-baseline 来源。
    if (why.empty()) {
        AutotuneActualFingerprint bad = good;
        bad.model = "Other";
        const AutotuneDecision dm = autotuneDecide(t, bad, warm, {}, false);
        const std::string jm = autotuneDecisionJson(dm, 8);
        if (!jsonBalanced(jm)) why = "失配决策 JSON 不配平";
        else if (!contains(jm, "\"status\":\"mismatch\",\"mismatched\":[\"model\"]")) why = "失配字段记录不符";
        else if (!contains(jm, "\"QWEN4EXP_H05_BATCH\":\"forced-baseline\"")) why = "失配来源应 forced-baseline";
        else if (!contains(jm, "\"combo_all_off\":true")) why = "失配应 combo_all_off=true";
    }
    // 收敛决策：repairs 带 rule 名。
    if (why.empty()) {
        const std::map<std::string, std::string> ex = {{"QWEN4EXP_H06_GROUP", "0"}};
        const AutotuneDecision dr = autotuneDecide(t, good, warm, ex, false);
        const std::string jr = autotuneDecisionJson(dr, 9);
        if (!jsonBalanced(jr)) why = "收敛决策 JSON 不配平";
        else if (!contains(jr, "\"repairs\":[{\"rule\":\"R2\"")) why = "repairs 未记录 R2";
        else if (!contains(jr, "\"QWEN4EXP_H04_SIMDGROUP\":\"guard\"")) why = "收敛项来源应为 guard";
    }
    // 历史摘要。
    if (why.empty()) {
        const std::string b = autotuneDecisionBriefJson(d, 7);
        if (!jsonBalanced(b)) why = "历史摘要 JSON 不配平";
        else if (!contains(b, "\"seq\":7") || !contains(b, "\"profile\":\"aggressive\"") ||
                 !contains(b, "\"combo\":\"" + tuneComboName(d.config.combo) + "\"")) {
            why = "历史摘要字段不全";
        }
    }
    report("k04_observability", why.empty(), why);
}

// ---------------------------------------------------------------------------
// 10. 默认零变化
// ---------------------------------------------------------------------------
void test_default_zero_change() {
    using namespace engine;
    std::string why;
    EnvGuard guard;
    clearKnobEnv();
    // 未设 AUTOTUNE / FORCE_BASELINE → 判定为关（serveMain 据此完全不进 autotune 路径）。
    if (autotuneEnvFlag(kAutotuneEnableEnv)) why = "未设 AUTOTUNE 应判定为关";
    if (why.empty() && autotuneEnvFlag(kAutotuneForceBaselineEnv)) why = "未设 FORCE_BASELINE 应判定为关";
    if (why.empty() && forceBaselineFromEnv()) why = "forceBaselineFromEnv 未设应 false";
    setenv("QWEN4EXP_AUTOTUNE", "1", 1);
    if (why.empty() && !autotuneEnvFlag(kAutotuneEnableEnv)) why = "AUTOTUNE=1 应判定为开";
    unsetenv("QWEN4EXP_AUTOTUNE");
    // 决策模块纯函数：decide 不写 env（env 由 autotuneApplyEnv 显式写）。
    if (why.empty()) {
        AutotuneTable t;
        std::string err;
        if (!loadAutotuneTable(tablePath(), t, &err)) why = "加载失败: " + err;
        else {
            AutotuneObservation o;
            (void)autotuneDecide(t, goodActual(t), o, {}, false);
            if (envOf("QWEN4EXP_H05_BATCH") != "<unset>") why = "autotuneDecide 不应写 env";
            if (envOf("QWEN4EXP_H04_SIMDGROUP") != "<unset>") why = "autotuneDecide 不应写 env";
        }
    }
    // 默认基线配置 = main 现状默认（serve 2/8、9 开关全 0、MIN_TOKENS 0、J03 关、草稿源 off）。
    if (why.empty()) {
        const AutotuneConfig b = autotuneBaselineConfig();
        if (b.combo != tuneComboAllOff() || b.min_tokens != 0 || b.max_concurrent != 2 ||
            b.max_queue != 8 || b.j03_evict || b.j03_pressure || b.draft_source != "off") {
            why = "autotuneBaselineConfig 应等于 main 默认（全关 / 2/8 / J03 关 / off）";
        }
    }
    // 草稿源合法值集合。
    if (why.empty()) {
        if (!autotuneDraftSourceValid("off") || !autotuneDraftSourceValid("lookup") ||
            !autotuneDraftSourceValid("mtp") || !autotuneDraftSourceValid("dflash") ||
            !autotuneDraftSourceValid("adaptive") || autotuneDraftSourceValid("eagle")) {
            why = "草稿源合法值集合不符";
        }
    }
    report("k04_default_zero_change", why.empty(), why);
}

}  // namespace

int main() {
    test_shipped_table();
    test_scenario_detection();
    test_selection_matrix();
    test_joint_fingerprint();
    test_force_baseline();
    test_env_priority();
    test_bad_tables();
    test_apply_env();
    test_observability();
    test_default_zero_change();
    std::printf("[k04_autotune_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
