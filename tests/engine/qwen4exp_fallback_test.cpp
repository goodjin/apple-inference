// tests/engine/qwen4exp_fallback_test.cpp —— K06 fallback 合成回归（k06_fallback_selftest）。
//
// 任务卡 docs/engine/tasks/K.md K06 行「逐个关闭候选并模拟不可用后端、缓存失效及资源不足；
// 验收：自动回到已验证路径或明确错误，不降级模型质量」。本文件只做**合成层**回归（纯 CPU、
// 不加载真模型，确定性、秒级）：把 K04 autotune 场景表、H07 tune 候选表 / runTunedWithFallback、
// 强制基线、K03 精度开关（默认关）、I03 lookup 草稿源（不可用 → 空块）这些**真实模块**串成
// 「叠加态」编排（AUTOTUNE + 场景表 + 故障注入），并用一个确定性虚拟引擎（从进程 env 读出生效
// 开关，任一注入的坏开关为 1 就在固定步吐错 token）验证：
//
//   T1 k06_knob_off_matrix        逐个关闭候选（全开叠加态下单个关 9 个 tune 开关）→ 决策守卫
//                                 （不兼容组合被收敛）+ 虚拟引擎 token 与全关基线逐 id 一致；
//                                 负对照：不关坏候选 → 虚拟引擎吐错 token（测试有判别力）。
//   T2 k06_all_off_and_defaults   全关基线 == main 默认（全 0 / MIN_TOKENS 0 / J03 关 / 草稿源 off /
//                                 K03 四开关与 K02 关）；AUTOTUNE 决策器永不产出 K03/K02/PAGED/
//                                 PREFIX/SCHEDULER 开关；16 场景键决策全部合法且 token == 基线。
//   T3 k06_tune_fingerprint       候选表指纹失配（模拟 spec md5 变化）→ 强制全关 + 警告 + 走
//                                 runTunedWithFallback 全关路径 token == 基线；autotune 联合指纹
//                                 （tune 表 md5 变化）→ baseline_fingerprint_mismatch 全关；
//                                 候选表缺失/损坏 → 明确错误（error 非空，不返回 token）。
//   T4 k06_scenario_table_faults  AUTOTUNE=1 + 坏场景表（缺键/重复/守卫违反/截断/未知字段/
//                                 坏指纹）→ 拒载（error 非空）→ 回默认基线路径（全关）token ==
//                                 基线；var 指纹失配 → 强制基线；FORCE_BASELINE 压过噪声显式 env；
//                                 显式 env 造成的守卫违反 → 决策层收敛。
//   T5 k06_tune_runtime_fallback  runTunedWithFallback 故障注入：带 ref 失配 → 全关重跑采用
//                                 全关结果；无 ref 失配 → 回用基线并切回全关 env；一致不降级；
//                                 全关单跑；提前 EOS / 长度不一致算失配；runFn 失败透传不重试；
//                                 全关路径也坏 → 明确错误，绝不静默返回错 token。
//   T6 k06_draft_source_faults    草稿源不可用（DRAFT_SOURCE=bogus 非法显式值被忽略 → 落回表值；
//                                 无源 → 单步）；I03 LookupDraftSource 关态 available()==false、
//                                 draft() 返回空块（单步退回），开态给非空候选；显式关 DRAFT_LOOKUP
//                                 让 aggressive 的 lookup 源不可用 → 空块单步、token == 基线。
//   T7 k06_resource_pressure      水位注入（live/quota 0.699 vs 0.70 边界）→ pressure 场景配置
//                                 （关 H04/H06/ROPE_CACHE、J03 驱逐+压力、serve 1/2、草稿源 off、
//                                 guard 合法）+ token == 基线；兑压场景显式关 J03_EVICT → R3 收敛；
//                                 quota=0 → 不触发；资源不足降级路径不让坏候选留在生效集里。
//   T8 k06_default_zero_change    未设 AUTOTUNE/FORCE_BASELINE → 判定关；forceBaselineEnabled() 关；
//                                 K03 精度四开关默认全关；lookup 默认关；决策纯函数不写 env。
//
// 叠加态复证（K06 独特价值）= T1/T4/T5/T6/T7 里同一个 CompositeRun：真实 autotune 决策 →
// autotuneApplyEnv 写 env →（可选）H07 tune 编排 → 虚拟引擎读 env 产出 token；故障注入
// （坏开关 / 坏表 / 指纹失配 / 水位 / 草稿源不可用）与 K04/K03/K02 等开关同时存在。
// 真模型 16 步硬门（代表性 ≥10 条）与 serve 叠加态由 .runs/K06 的真模型脚本执行并写进 REPORT。
//
// 真模型 spec 门控（照 qwen4exp_plan_selftest 的 G01 门控）：叠加态的联合指纹 / tune 指纹要拿
// 仓库真 spec 的实测 MD5 与两表表头比对，spec 文件（编译期默认
// <source>/.runs/G01/qwen4-main.spec.json，不入库）缺失时依赖它的 6 项（T1、T3–T7）SKIP；
// 不依赖 spec 的 T2、T8 照跑；G01_SPEC=<路径> 可换路径；G01_RUN_REAL=1 强制要求存在
// （缺文件算 FAIL），G01_RUN_REAL=0 强制跳过。
//
// 退出码（src/exit_codes.h，不改）：0=全过、4=有失败、5=无用例。
#include "qwen4exp_autotune.hpp"
#include "qwen4exp_draft_lookup.hpp"
#include "qwen4exp_plan.hpp"
#include "qwen4exp_precision.hpp"
#include "qwen4exp_tune.hpp"

#include "force_baseline.hpp"

#include "exit_codes.h"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& detail) {
    ++g_ran;
    if (passed) {
        std::printf("[k06_fallback_selftest] PASS %s", name.c_str());
        if (!detail.empty()) std::printf("  [%s]", detail.c_str());
        std::printf("\n");
    } else {
        ++g_failures;
        std::printf("[k06_fallback_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[k06_fallback_selftest] SKIP %s: %s\n", name.c_str(), why.c_str());
    std::fflush(stdout);
}

#ifndef K06_SPEC_FILE
#define K06_SPEC_FILE ""
#endif

// 真模型 spec 路径：`G01_SPEC=<路径>` 覆盖，否则用编译期默认路径。
std::string specPath() {
    const char* env_path = std::getenv("G01_SPEC");
    if (env_path != nullptr && env_path[0] != '\0') return env_path;
    return K06_SPEC_FILE;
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

bool contains(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

std::string ll(long long v) { return std::to_string(v); }

// 全部与 fallback 相关的 env 名：守卫保存/恢复 + 每用例清零。
const char* const kAllEnvNames[] = {
    // tune 9 开关 + 阈值
    "QWEN4EXP_H02_PACK",          "QWEN4EXP_H03_FUSE_HC",       "QWEN4EXP_H03_FUSE_GATE",
    "QWEN4EXP_H03_FUSE_RESNORM",  "QWEN4EXP_H03_FUSE_ROPE_CACHE",
    "QWEN4EXP_H03_FUSE_OUTARGMAX", "QWEN4EXP_H04_SIMDGROUP",    "QWEN4EXP_H05_BATCH",
    "QWEN4EXP_H06_GROUP",         "QWEN4EXP_H06_MIN_TOKENS",
    // serve 并发/队列 + J03
    "QWEN4EXP_SERVE_MAX_CONCURRENT", "QWEN4EXP_SERVE_MAX_QUEUE", "QWEN4EXP_J03_EVICT",
    "QWEN4EXP_J03_PRESSURE",      "QWEN4EXP_J03_QUOTA_BYTES",
    // I 投机 / 草稿源
    "QWEN4EXP_SPEC",              "QWEN4EXP_DRAFT_SOURCE",     "QWEN4EXP_DRAFT_LOOKUP",
    "QWEN4EXP_DRAFT_MTP",         "QWEN4EXP_DRAFT_DFLASH",     "QWEN4EXP_ADAPTIVE",
    "QWEN4EXP_SPEC_K",            "QWEN4EXP_ACCEPT_MODE",      "QWEN4EXP_SAMPLING",
    // K04
    "QWEN4EXP_AUTOTUNE",          "QWEN4EXP_FORCE_BASELINE",   "QWEN4EXP_SCENARIO_TABLE",
    "QWEN4EXP_TUNE_TABLE",
    // H07 override / tune
    "QWEN4EXP_TUNE_OFF",          "QWEN4EXP_TUNE_ON",          "QWEN4EXP_TUNE_ALL_OFF",
    "QWEN4EXP_TUNE_SIZE",
    // J
    "QWEN4EXP_PAGED",             "QWEN4EXP_PREFIX",           "QWEN4EXP_SCHEDULER",
    "QWEN4EXP_PREFILL_CHUNK",
    // K02 / K03
    "QWEN4EXP_K02_OVERLAP",       "QWEN4EXP_K03_KV_F16",       "QWEN4EXP_K03_IDX_F16",
    "QWEN4EXP_K03_SSM_F16",       "QWEN4EXP_K03_HC_F16",
};

struct EnvGuard {
    std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved;
    EnvGuard() {
        for (const char* n : kAllEnvNames) {
            const char* v = std::getenv(n);
            saved.push_back({n, {v != nullptr, v != nullptr ? std::string(v) : std::string()}});
        }
    }
    ~EnvGuard() {
        for (auto& e : saved) {
            if (e.second.first) setenv(e.first.c_str(), e.second.second.c_str(), 1);
            else unsetenv(e.first.c_str());
        }
    }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

void clearAllEnv() {
    for (const char* n : kAllEnvNames) unsetenv(n);
}

std::string envOf(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string("<unset>");
}

std::string readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool writeText(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << text;
    return static_cast<bool>(f);
}

std::string replaceOnce(std::string* s, const std::string& from, const std::string& to) {
    const std::size_t p = s->find(from);
    if (p == std::string::npos) return "未找到待替换片段: " + from;
    s->replace(p, from.size(), to);
    return std::string();
}

std::string shippedTablePath() { return std::string(K06_REPO_ROOT) + "/engine/qwen4exp_scenario_table.json"; }

// 模拟「版本变化」：把 32 位 hex 的最后一位翻转（仍是合法 hex，但不再相等）。
std::string flipHex(std::string md5) {
    if (md5.empty()) return md5;
    char& c = md5.back();
    c = (c == '0') ? '1' : '0';
    return md5;
}

// ---------------------------------------------------------------------------
// 确定性虚拟引擎（合成层 token 源）
// ---------------------------------------------------------------------------
// 口径：只读进程 env 里生效的优化开关（与真引擎各读取点同形：只认 "1"；阈值/块长非 0）。
//   - 没有任何优化开关为 1 → 输出「全关基线」16 步 token 序列；
//   - 注入了坏开关（bad_knobs）且其中任一在 env 里为 1 → 在第 bad_step 步输出坏 token
//     （模拟候选静默吐错 token——正是「不降质」硬门要防的情况）；
//   - 与真实 engine 无关，只用于验证「决策 → env → 编排兜底 → 输出」链路。
std::vector<std::int32_t> baselineTokens() {
    return {101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616};
}

std::vector<std::string> activeOptimizations() {
    std::vector<std::string> on;
    for (int i = 0; i < engine::kTuneSwitchCount; ++i) {
        const char* name = engine::tuneSwitchEnv(static_cast<engine::TuneSwitch>(i));
        if (envOf(name) == "1") on.push_back(name);
    }
    const char* const flagNames[] = {
        "QWEN4EXP_SPEC",          "QWEN4EXP_DRAFT_LOOKUP", "QWEN4EXP_DRAFT_MTP",
        "QWEN4EXP_DRAFT_DFLASH",  "QWEN4EXP_ADAPTIVE",     "QWEN4EXP_J03_EVICT",
        "QWEN4EXP_J03_PRESSURE",  "QWEN4EXP_PAGED",        "QWEN4EXP_PREFIX",
        "QWEN4EXP_SCHEDULER",     "QWEN4EXP_K03_KV_F16",   "QWEN4EXP_K03_IDX_F16",
        "QWEN4EXP_K03_SSM_F16",   "QWEN4EXP_K03_HC_F16",   "QWEN4EXP_K02_OVERLAP",
    };
    for (const char* n : flagNames) {
        if (envOf(n) == "1") on.push_back(n);
    }
    // 阈值/块长只有对应的开关打开时才构成生效的优化（全关时 MIN_TOKENS=8 不是优化）。
    const std::string mt = envOf("QWEN4EXP_H06_MIN_TOKENS");
    if (envOf("QWEN4EXP_H06_GROUP") == "1" && mt != "<unset>" && mt != "0" && !mt.empty()) {
        on.push_back("QWEN4EXP_H06_MIN_TOKENS");
    }
    const std::string pc = envOf("QWEN4EXP_PREFILL_CHUNK");
    if (envOf("QWEN4EXP_SCHEDULER") == "1" && pc != "<unset>" && pc != "0" && !pc.empty()) {
        on.push_back("QWEN4EXP_PREFILL_CHUNK");
    }
    return on;
}

std::string joinNames(const std::vector<std::string>& v) {
    if (v.empty()) return "all-off";
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i != 0) s += "+";
        s += v[i];
    }
    return s;
}

struct VirtualEngine {
    std::set<std::string> bad_knobs;   // 故障注入：这些 env 为 "1" 时吐错 token
    std::size_t bad_step = 3;
    std::int32_t bad_token = 999999;
    bool corrupt_all_off = false;      // 模拟连全关基线路径本身也坏了（硬门必须判不合格）
    std::vector<std::string> call_log; // 每次调用时的生效优化集（"all-off" 或 "A+B"）
    int corrupt_calls = 0;
    int single_step_draft_calls = 0;   // SPEC=1 但草稿源不可用 → 空块单步
    bool fail_next = false;            // 注入 runFn 失败（会话/设备错误）

    std::vector<std::int32_t> generate() {
        const std::vector<std::string> on = activeOptimizations();
        call_log.push_back(joinNames(on));
        bool corrupt = corrupt_all_off;
        for (const auto& n : on) {
            if (bad_knobs.count(n) != 0) corrupt = true;
        }
        // 草稿源不可用模拟：SPEC=1 且 DRAFT_SOURCE 为空/bogus/off 或 lookup 未开 → 单步。
        if (envOf("QWEN4EXP_SPEC") == "1") {
            const std::string src = envOf("QWEN4EXP_DRAFT_SOURCE");
            const std::string lk = envOf("QWEN4EXP_DRAFT_LOOKUP");
            const bool usable = (src == "lookup" && lk == "1") || src == "mtp" || src == "dflash" ||
                                src == "adaptive";
            if (!usable) ++single_step_draft_calls;
        }
        std::vector<std::int32_t> t = baselineTokens();
        if (corrupt) {
            ++corrupt_calls;
            if (bad_step < t.size()) t[bad_step] = bad_token;
            else t.push_back(bad_token);
        }
        return t;
    }

    bool run(const engine::TuneCombo&, std::uint32_t, std::vector<std::int32_t>* tokens,
             std::string* error) {
        if (fail_next) {
            fail_next = false;
            if (error != nullptr) *error = "注入故障: 虚拟引擎执行失败";
            return false;
        }
        if (tokens != nullptr) *tokens = generate();
        return true;
    }
};

// ---------------------------------------------------------------------------
// 合成编排（叠加态）：AUTOTUNE 场景表决策 → apply env →（可选）H07 tune 编排 → 虚拟引擎
// ---------------------------------------------------------------------------
struct ObsInput {
    bool warm = true;
    std::uint64_t live = 100;
    std::uint64_t quota = 1000;
    double load1 = 1.0;
};

struct CompositeInput {
    bool autotune = false;
    std::string scenario_table_path;  // 空 = 仓库场景表
    bool tune = false;
    std::string tune_table_path;      // 空 = 仓库 tune 表
    bool spec_tamper = false;         // 模拟 spec md5 变化
    bool tune_table_tamper = false;   // 模拟 tune 表 md5 变化
    bool model_tamper = false;        // 模拟 model label 变化
    bool force_baseline = false;
    std::map<std::string, std::string> explicit_env;  // 调用方显式设定（进入显式快照）
    ObsInput obs;
    bool use_ref = true;              // tune 编排：是否给外部基线 ref
    std::uint32_t prompt_tokens = 1;  // tune 档位解析（1 → decode_t1）
};

struct CompositeResult {
    bool ok = false;
    std::string error;
    std::vector<std::string> warnings;
    std::vector<std::int32_t> tokens;
    bool quality_ok = false;          // tokens == 基线（仅 ok 时有意义）
    std::string profile;
    bool have_decision = false;
    engine::AutotuneDecision decision;
    bool table_rejected = false;
    bool baseline_fallback = false;
    bool tune_fp_ok = true;
    std::string tune_combo;
    bool tune_fallback = false;
    std::string tune_detail;
    int virtual_calls = 0;
    std::vector<std::string> call_log;
    std::vector<std::string> active;  // 返回前（env 恢复前）的生效优化集
};

CompositeResult compositeRun(const CompositeInput& in, VirtualEngine& eng) {
    CompositeResult r;
    EnvGuard guard;
    clearAllEnv();
    for (const auto& kv : in.explicit_env) setenv(kv.first.c_str(), kv.second.c_str(), 1);
    if (in.autotune) setenv("QWEN4EXP_AUTOTUNE", "1", 1);
    if (in.force_baseline) setenv("QWEN4EXP_FORCE_BASELINE", "1", 1);
    if (!in.scenario_table_path.empty()) {
        setenv("QWEN4EXP_SCENARIO_TABLE", in.scenario_table_path.c_str(), 1);
    }
    if (!in.tune_table_path.empty()) setenv("QWEN4EXP_TUNE_TABLE", in.tune_table_path.c_str(), 1);

    engine::AutotuneTable shipped;
    std::string serr;
    const bool shippedOk = engine::loadAutotuneTable(shippedTablePath(), shipped, &serr);

    engine::AutotuneActualFingerprint actual;
    std::string ferr;
    if (!engine::tuneFileMd5(specPath(), &actual.specMd5, &ferr)) actual.specMd5.clear();
    if (!engine::tuneFileMd5(K06_TUNE_TABLE, &actual.tuneTableMd5, &ferr)) actual.tuneTableMd5.clear();
    if (shippedOk) actual.model = shipped.fingerprint.model;
    if (in.spec_tamper) actual.specMd5 = flipHex(actual.specMd5);
    if (in.tune_table_tamper) actual.tuneTableMd5 = flipHex(actual.tuneTableMd5);
    if (in.model_tamper) actual.model += "-changed";

    engine::AutotuneObservation o;
    o.first_request_completed = in.obs.warm;
    o.pool_live_bytes = in.obs.live;
    o.quota_bytes = in.obs.quota;
    o.load1 = in.obs.load1;

    // ---- 1) AUTOTUNE 场景表决策（叠加态第一层）----
    if (in.autotune) {
        if (!shippedOk) {
            r.ok = false;
            r.error = "仓库场景表加载失败: " + serr;
            return r;
        }
        const std::string tp = in.scenario_table_path.empty() ? shippedTablePath() : in.scenario_table_path;
        engine::AutotuneTable t;
        std::string terr;
        if (!engine::loadAutotuneTable(tp, t, &terr)) {
            // 坏表拒载 → 回默认基线路径（全关；真实 serve 在启动时以退出码 2 明确报错）。
            r.table_rejected = true;
            r.baseline_fallback = true;
            r.warnings.push_back("autotune_table_rejected: " + terr);
            const engine::AutotuneDecision fb = engine::autotuneDecide(shipped, actual, o, {}, true);
            r.decision = fb;
            r.have_decision = true;
            r.profile = "fallback_default_baseline";
            std::string aerr;
            if (!engine::autotuneApplyEnv(fb, &aerr)) {
                r.ok = false;
                r.error = "autotuneApplyEnv 失败: " + aerr;
                return r;
            }
        } else {
            std::map<std::string, std::string> explicitSnapshot;
            for (int i = 0; i < engine::kAutotuneKnobCount; ++i) {
                const char* name = engine::autotuneKnobEnv(i);
                if (name == nullptr || name[0] == '\0') continue;
                const char* v = std::getenv(name);
                if (v != nullptr && v[0] != '\0') explicitSnapshot[name] = std::string(v);
            }
            const engine::AutotuneDecision d =
                engine::autotuneDecide(t, actual, o, explicitSnapshot, in.force_baseline);
            r.decision = d;
            r.have_decision = true;
            r.profile = d.profile;
            if (!d.fingerprint.match) {
                std::string mm;
                for (const auto& m : d.fingerprint.mismatched) {
                    if (!mm.empty()) mm += ",";
                    mm += m;
                }
                r.warnings.push_back("joint_fingerprint_mismatch: " + mm);
            }
            std::string aerr;
            if (!engine::autotuneApplyEnv(d, &aerr)) {
                r.ok = false;
                r.error = "autotuneApplyEnv 失败: " + aerr;
                return r;
            }
        }
    }

    // ---- 2) H07 tune 编排（叠加态第二层；候选表 + 指纹 + 运行期对拍降级）----
    if (in.tune) {
        const std::string tp = in.tune_table_path.empty() ? K06_TUNE_TABLE : in.tune_table_path;
        engine::TuneTable tt;
        std::string terr;
        if (!engine::loadTuneTable(tp, tt, &terr)) {
            r.ok = false;
            r.error = "tune_table_rejected: " + terr;
            return r;
        }
        const engine::TuneSize sz = engine::tuneSizeForTokens(in.prompt_tokens);
        const engine::TuneEntry& entry = tt.entries[static_cast<int>(sz)];
        if (!entry.present) {
            r.ok = false;
            r.error = std::string("tune_table_rejected: 缺档位 ") + engine::tuneSizeKey(sz);
            return r;
        }
        engine::TuneOverride ov;
        r.tune_fp_ok = engine::tuneFingerprintMatches(tt, actual.specMd5);
        if (!r.tune_fp_ok) {
            ov.allOff = true;
            r.warnings.push_back("tune_fingerprint_mismatch: 强制全关（G10 路径）");
        }
        std::uint32_t minTokens = 0;
        const engine::TuneCombo combo = engine::tuneEffectiveCombo(entry, ov, &minTokens);
        r.tune_combo = engine::tuneComboName(combo);
        // QWEN4EXP_FORCE_BASELINE 在 tuneEffectiveCombo 内部直接生效（全关 / min 0）。
        const std::vector<std::int32_t> ref = in.use_ref ? baselineTokens() : std::vector<std::int32_t>();
        bool ok = true;
        std::string rerr;
        auto runFn = [&eng](const engine::TuneCombo& c, std::uint32_t mt,
                            std::vector<std::int32_t>* toks, std::string* err) -> bool {
            return eng.run(c, mt, toks, err);
        };
        const engine::TuneRunOutcome out =
            engine::runTunedWithFallback(runFn, combo, minTokens, ref, &ok, &rerr);
        r.tune_fallback = out.fallback;
        r.tune_detail = out.detail;
        if (!ok) {
            r.ok = false;
            r.error = rerr.empty() ? "tune_run_failed" : rerr;
            return r;
        }
        r.tokens = out.tokens;
        r.ok = true;
    } else {
        r.tokens = eng.generate();
        r.ok = true;
    }
    r.quality_ok = (r.tokens == baselineTokens());
    r.virtual_calls = static_cast<int>(eng.call_log.size());
    r.call_log = eng.call_log;
    r.active = activeOptimizations();
    return r;
}

int swIndex(engine::TuneSwitch sw) { return static_cast<int>(sw); }

// ---------------------------------------------------------------------------
// T1. 逐个关闭候选（全开叠加态下单个关 9 个 tune 开关）+ 全关基线 + 负对照
// ---------------------------------------------------------------------------
void testKnobOffMatrix() {
    if (!specGate("k06_knob_off_matrix")) return;
    using namespace engine;
    std::string why;
    std::vector<std::string> rows;
    int rows_ok = 0;
    // 全开叠加态（显式 env）：9 个开关全 1 + MIN_TOKENS=8，AUTOTUNE 场景表 aggressive（热态低压低负荷）。
    auto allOnExcept = [](const char* closedEnv) {
        std::map<std::string, std::string> ex;
        for (int i = 0; i < kTuneSwitchCount; ++i) {
            const char* name = tuneSwitchEnv(static_cast<TuneSwitch>(i));
            ex[name] = (closedEnv != nullptr && std::strcmp(name, closedEnv) == 0) ? "0" : "1";
        }
        ex["QWEN4EXP_H06_MIN_TOKENS"] = "8";
        return ex;
    };

    // 负对照：全开 + 坏候选（H05_BATCH）在叠加态里激活 → 虚拟引擎吐错 token（测试有判别力）。
    {
        VirtualEngine eng;
        eng.bad_knobs.insert("QWEN4EXP_H05_BATCH");
        CompositeInput in;
        in.autotune = true;
        in.explicit_env = allOnExcept(nullptr);
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok) {
            why = "负对照跑失败（应为 ok+错 token）: " + r.error;
        } else if (r.quality_ok) {
            why = "负对照：坏候选 H05_BATCH 全开激活时虚拟引擎应吐错 token（判别力缺失）";
        } else if (r.warnings.size() != 0) {
            why = "负对照不应有警告/降级（叠加态未关坏候选）";
        }
        if (why.empty()) rows.push_back("control_not_closed:H05 -> corrupt(ok)");
    }

    // 全关基线（显式全 0 + 空 env 两种）——都应 all-off 且 token == 基线。
    for (int mode = 0; mode < 2 && why.empty(); ++mode) {
        VirtualEngine eng;
        eng.bad_knobs = {"QWEN4EXP_H05_BATCH", "QWEN4EXP_H04_SIMDGROUP", "QWEN4EXP_H03_FUSE_HC"};
        CompositeInput in;
        in.autotune = (mode == 1);
        if (mode == 1) in.force_baseline = true;  // FORCE_BASELINE 锚点 → 全关
        if (mode == 0) {  // 全部显式 "0"（含 MIN_TOKENS=0）
            for (int i = 0; i < kTuneSwitchCount; ++i) {
                in.explicit_env[tuneSwitchEnv(static_cast<TuneSwitch>(i))] = "0";
            }
            in.explicit_env["QWEN4EXP_H06_MIN_TOKENS"] = "0";
        }
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "全关基线不通过: " + r.error;
        else if (r.call_log.size() != 1 || r.call_log[0] != "all-off") why = "全关基线生效集应 all-off";
        else if (mode == 1 && r.decision.valueOf("QWEN4EXP_H05_BATCH") != "0") {
            why = "强制基线应 H05=0，实际 " + r.decision.valueOf("QWEN4EXP_H05_BATCH");
        }
        if (why.empty()) ++rows_ok;
    }

    // 逐个关闭：全开叠加态里把开关 X 显式设 0；坏的候选正好是 X；期望：决策把 X（及守卫连带项）
    // 关掉、结果合法、虚拟引擎不吐错、token == 基线。
    for (int i = 0; i < kTuneSwitchCount && why.empty(); ++i) {
        const TuneSwitch sw = static_cast<TuneSwitch>(i);
        const char* closed = tuneSwitchEnv(sw);
        VirtualEngine eng;
        eng.bad_knobs.insert(closed);
        CompositeInput in;
        in.autotune = true;
        in.explicit_env = allOnExcept(closed);
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok) {
            why = std::string(closed) + ": 跑失败 " + r.error;
            break;
        }
        const bool xOff = r.decision.config.combo[static_cast<std::size_t>(i)] == 0;
        AutotuneConfig copy = r.decision.config;
        const bool valid = autotuneRepairConfig(&copy).empty();
        if (!xOff) {
            why = std::string(closed) + ": 关闭后决策仍为 1";
            break;
        }
        if (!valid) {
            why = std::string(closed) + ": 决策输出不满足守卫";
            break;
        }
        if (!r.quality_ok || eng.corrupt_calls != 0) {
            why = std::string(closed) + ": 关掉坏候选后虚拟引擎仍吐错 token（silent degradation）";
            break;
        }
        if (sw == TuneSwitch::H06Group) {
            // 关 H06：H04+H05 且无 H06 = 禁用变慢组合 → R2 收敛关 H04。
            if (r.decision.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
                r.decision.repairs.size() != 1 || r.decision.repairs[0].rule != "R2") {
                why = "关 H06 应触发 R2 收敛（H04→0）";
                break;
            }
        } else {
            // 其余 8 个：显式关闭本身不触发守卫收敛（H02=1 仍满足 H06 布局；H05=0 时 R2 不触发）。
            if (!r.decision.repairs.empty()) {
                why = std::string(closed) + ": 不应触发守卫收敛";
                break;
            }
        }
        ++rows_ok;
        rows.push_back(std::string("off:") + closed);
    }

    report("k06_knob_off_matrix", why.empty(),
           why.empty() ? ("rows=" + std::to_string(rows_ok + 2) + " control=ok") : why);
}

// ---------------------------------------------------------------------------
// T2. 全关基线 / 默认值 / K03·K02 永不进决策 / 16 场景全扫
// ---------------------------------------------------------------------------
void testAllOffAndDefaults() {
    using namespace engine;
    std::string why;
    // 未设 env：K03 四开关默认全关、lookup 默认关、force baseline 关、autotune 关。
    {
        EnvGuard g;
        clearAllEnv();
        const k03::PrecisionSwitches p = k03::precision_switches();
        if (p.any()) why = "K03 精度开关默认应全关";
        if (why.empty() && lookup_draft_env_enabled()) why = "lookup 草稿源默认应关";
        if (why.empty() && rt::forceBaselineEnabled()) why = "forceBaseline 默认应关";
        if (why.empty() && autotuneEnvFlag(kAutotuneEnableEnv)) why = "AUTOTUNE 默认应关";
        if (why.empty() && autotuneEnvFlag(kAutotuneForceBaselineEnv)) why = "FORCE_BASELINE 默认应关";
        const AutotuneConfig b = autotuneBaselineConfig();
        if (why.empty() && (b.combo != tuneComboAllOff() || b.min_tokens != 0 || b.max_concurrent != 2 ||
                            b.max_queue != 8 || b.j03_evict || b.j03_pressure || b.draft_source != "off")) {
            why = "autotuneBaselineConfig 应等于 main 默认（全关 / MIN 0 / 2·8 / J03 关 / off）";
        }
        // K03 / K02 开关不在 autotune 可写的 20 个 knob 里（autotune 永不启用有损精度/重叠实验）。
        for (int i = 0; i < kAutotuneKnobCount && why.empty(); ++i) {
            const std::string n = autotuneKnobEnv(i);
            if (contains(n, "K03_") || contains(n, "K02_") || contains(n, "PAGED") ||
                contains(n, "PREFIX") || contains(n, "SCHEDULER")) {
                why = "autotune 可写 env 不应含 " + n;
            }
        }
        // 场景表 / tune 表原文里不出现 K03 / K02 开关名（候选表与场景表都不启用有损/重叠实验）。
        const std::string scen = readFile(shippedTablePath());
        const std::string tune = readFile(K06_TUNE_TABLE);
        if (why.empty() && (scen.empty() || tune.empty())) why = "读场景表/tune 表失败";
        for (const char* n : {"QWEN4EXP_K03_", "K03_KV_F16", "K03_IDX_F16", "K03_SSM_F16", "K03_HC_F16",
                              "K02_OVERLAP", "QWEN4EXP_K02"}) {
            if (why.empty() && contains(scen, n)) why = std::string("场景表不应含 ") + n;
            if (why.empty() && contains(tune, n)) why = std::string("tune 表不应含 ") + n;
        }
        if (why.empty() && (contains(scen, "\"PAGED\"") || contains(scen, "\"PREFIX\""))) {
            why = "场景表不应含 PAGED/PREFIX";
        }
    }
    // 16 个场景全扫：AUTOTUNE=1 + 空显式 env，每个场景键的决策都合法且叠加态 token == 基线；
    // 同时任何场景的决策都不会把 K03/K02/PAGED/PREFIX/SCHEDULER 写进 env。
    int scen_ok = 0;
    for (int i = 0; i < kAutotuneDimCount && why.empty(); ++i) {
        const AutotuneScenario s = autotuneScenarioAtIndex(i);
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.obs.warm = s.phase == AutotunePhase::Warm;
        in.obs.live = s.memory == AutotuneMemory::High ? 800 : 100;
        in.obs.quota = 1000;
        in.obs.load1 = s.load == AutotuneLoad::High ? 10.0 : 1.0;
        in.spec_tamper = s.fingerprint == AutotuneFpState::Mismatch;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok) {
            why = autotuneScenarioKey(s) + ": 失败 " + r.error;
            break;
        }
        if (!r.quality_ok) {
            why = autotuneScenarioKey(s) + ": token 与全关基线不一致";
            break;
        }
        for (const auto& n : r.active) {
            if (contains(n, "K03_") || contains(n, "K02_") || contains(n, "PAGED") ||
                contains(n, "PREFIX") || contains(n, "SCHEDULER")) {
                why = std::string("场景 ") + autotuneScenarioKey(s) + " 不应启用 " + n;
                break;
            }
        }
        if (!why.empty()) break;
        ++scen_ok;
    }
    report("k06_all_off_and_defaults", why.empty(),
           why.empty() ? ("scenarios=" + std::to_string(scen_ok) + "/16") : why);
}

// ---------------------------------------------------------------------------
// T3. 指纹失配（tune 表 → 强制全关 + 警告；autotune 联合指纹 → 基线）+ 候选表坏/缺 → 明确错误
// ---------------------------------------------------------------------------
void testTuneFingerprint() {
    if (!specGate("k06_tune_fingerprint")) return;
    using namespace engine;
    std::string why;
    const std::vector<std::int32_t> base = baselineTokens();

    // 3a. 正常 tune（无故障）：decode_t1 推荐组合生效 → 虚拟引擎 token == 基线（无坏候选）。
    {
        VirtualEngine eng;
        CompositeInput in;
        in.tune = true;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "正常 tune 失败: " + r.error;
        else if (!r.tune_fp_ok || r.tune_fallback) why = "正常 tune 应指纹匹配且不降级";
        else if (r.tune_combo == "all-off") why = "正常 tune 不应全关";
        else if (r.tune_detail != "match") why = "正常 tune detail 应 match，实际: " + r.tune_detail;
    }
    // 3b. 指纹失配（模拟 spec md5 变化）→ 强制全关 + 警告 + 全关单跑 token == 基线；
    //     坏候选（H05_BATCH，推荐组合里有）不生效 → 不吐错。
    if (why.empty()) {
        VirtualEngine eng;
        eng.bad_knobs.insert("QWEN4EXP_H05_BATCH");
        CompositeInput in;
        in.tune = true;
        in.spec_tamper = true;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "指纹失配后应回到全关基线: " + r.error;
        else if (r.tune_fp_ok) why = "指纹失配判定应为 false";
        else if (r.tune_combo != "all-off") why = "指纹失配应强制全关，实际 combo=" + r.tune_combo;
        else if (r.tune_fallback) why = "全关单跑不应标 fallback";
        else if (r.tune_detail != "all-off") why = "detail 应 all-off，实际 " + r.tune_detail;
        else if (r.warnings.empty() || !contains(r.warnings[0], "tune_fingerprint_mismatch")) {
            why = "指纹失配应有警告";
        } else if (eng.corrupt_calls != 0) why = "指纹失配后坏候选不应激活";
        if (why.empty() && (r.call_log.size() != 1 || r.call_log[0] != "all-off")) {
            why = "失配路径生效集应 all-off";
        }
    }
    // 3c. AUTOTUNE 联合指纹：tune 表 md5 变化 → baseline_fingerprint_mismatch → 全关。
    if (why.empty()) {
        VirtualEngine eng;
        eng.bad_knobs.insert("QWEN4EXP_H05_BATCH");
        CompositeInput in;
        in.autotune = true;
        in.tune_table_tamper = true;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "联合指纹失配应回基线: " + r.error;
        else if (r.profile != "baseline_fingerprint_mismatch") why = "profile 应 baseline_fingerprint_mismatch，实际 " + r.profile;
        else if (r.decision.config.combo != tuneComboAllOff()) why = "失配应对角全关";
        else if (r.warnings.empty() || !contains(r.warnings[0], "tune_table_md5")) why = "失配警告应点名字段";
        else if (r.call_log.size() != 1 || r.call_log[0] != "all-off") why = "失配路径生效集应 all-off";
    }
    // 3d. model 变化 → 联合指纹失配。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.model_tamper = true;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok || r.profile != "baseline_fingerprint_mismatch") {
            why = "model 变化应触发联合指纹失配回基线（profile=" + r.profile + "）";
        }
    }
    // 3e. spec md5 变化 → AUTOTUNE 联合指纹失配 + tune 指纹失配（叠加）。
    if (why.empty()) {
        VirtualEngine eng;
        eng.bad_knobs.insert("QWEN4EXP_H05_BATCH");
        CompositeInput in;
        in.autotune = true;
        in.tune = true;
        in.spec_tamper = true;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "spec 变化叠加态应回基线: " + r.error;
        else if (r.profile != "baseline_fingerprint_mismatch") why = "spec 变化 autotune 应失配";
        else if (r.tune_fp_ok || r.tune_combo != "all-off") why = "spec 变化 tune 应强制全关";
        else if (eng.corrupt_calls != 0) why = "spec 变化后坏候选不应激活";
    }
    // 3f. 候选表缺失 → 明确错误（不返回 token）。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        in.tune = true;
        in.tune_table_path = "/nonexistent/k06_no_such_tune_table.json";
        const CompositeResult r = compositeRun(in, eng);
        if (r.ok) why = "候选表缺失应失败";
        else if (!contains(r.error, "tune_table_rejected") || r.error.size() < 20) why = "错误信息不明确: " + r.error;
        else if (!r.tokens.empty()) why = "明确错误路径不应返回 token";
        else if (eng.call_log.size() != 0) why = "拒收前不应跑引擎";
    }
    // 3g. 候选表损坏（截断）→ 明确错误。
    if (why.empty()) {
        const std::string dir = std::string(K06_REPO_ROOT) + "/.runs/K06/tmp";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string bad = dir + "/k06_fallback_bad_tune_table.json";
        writeText(bad, "{\"version\": 1, \"model\": ");
        VirtualEngine eng;
        CompositeInput in;
        in.tune = true;
        in.tune_table_path = bad;
        const CompositeResult r = compositeRun(in, eng);
        std::filesystem::remove(bad, ec);
        if (r.ok) why = "损坏候选表应失败";
        else if (!contains(r.error, "tune_table_rejected")) why = "错误信息应标明 tune_table_rejected: " + r.error;
        else if (!r.tokens.empty()) why = "损坏表不应返回 token";
    }
    report("k06_tune_fingerprint", why.empty(), why.empty() ? "a..g ok" : why);
}

// ---------------------------------------------------------------------------
// T4. AUTOTUNE=1 + 坏场景表 → 拒载 → 回默认基线；显式 env 收敛；FORCE_BASELINE 锚点
// ---------------------------------------------------------------------------
void testScenarioTableFaults() {
    if (!specGate("k06_scenario_table_faults")) return;
    using namespace engine;
    std::string why;
    const std::string base = readFile(shippedTablePath());
    if (base.empty()) {
        report("k06_scenario_table_faults", false, "读场景表失败");
        return;
    }
    struct Mut {
        const char* name;
        const char* from;
        const char* to;
        const char* expect;
    };
    // 坏表负例（K06 复证 K04 拒载口径在叠加态下：AUTOTUNE=1 + 坏表 → 拒载 → 回默认基线路径）。
    const Mut muts[] = {
        {"H06_without_H02_or_H05", "\"H05_BATCH\": 0,\n        \"H06_GROUP\": 0",
         "\"H05_BATCH\": 0,\n        \"H06_GROUP\": 1", "守卫"},
        {"H04_H05_without_H06", "\"H04_SIMDGROUP\": 0,\n        \"H05_BATCH\": 1,\n        \"H06_GROUP\": 0",
         "\"H04_SIMDGROUP\": 1,\n        \"H05_BATCH\": 1,\n        \"H06_GROUP\": 0", "守卫"},
        {"pressure_without_evict", "\"j03\": {\n        \"evict\": 1,\n        \"pressure\": 0\n      },",
         "\"j03\": {\n        \"evict\": 0,\n        \"pressure\": 1\n      },", "守卫"},
        {"unknown_switch", "\"H02_PACK\": 0,", "\"H02_PACKX\": 0,", "未知开关名"},
        {"unknown_top_field", "\"protocol\":", "\"protocolx\":", "未知字段"},
        {"bad_draft_source", "\"draft_source\": \"lookup\"", "\"draft_source\": \"eagle\"", "draft_source"},
        {"bad_version", "\"version\": 1,", "\"version\": 2,", "version"},
        {"bad_md5", "\"spec_md5\": \"6eb106dd78d9a1f48aed2c8a5f67e14f\"",
         "\"spec_md5\": \"NOT-AN-MD5\"", "spec_md5"},
    };
    const std::string dir = std::string(K06_REPO_ROOT) + "/.runs/K06/tmp";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    int bad_ok = 0;
    for (const auto& m : muts) {
        if (!why.empty()) break;
        std::string s = base;
        const std::string rp = replaceOnce(&s, m.from, m.to);
        if (!rp.empty()) {
            why = std::string(m.name) + ": " + rp;
            break;
        }
        const std::string badPath = dir + "/k06_fallback_" + m.name + ".json";
        writeText(badPath, s);
        AutotuneTable marker;
        marker.version = 7;
        marker.protocol = "marker";
        AutotuneTable out = marker;
        std::string perr;
        if (parseAutotuneTable(s, out, &perr)) {
            why = std::string(m.name) + ": 坏表未被拒收";
            break;
        }
        if (!contains(perr, m.expect)) {
            why = std::string(m.name) + ": 错误信息未含 '" + m.expect + "'，实际: " + perr;
            break;
        }
        if (out.version != 7 || out.protocol != "marker") {
            why = std::string(m.name) + ": 拒收污染 out";
            break;
        }
        // 叠加态：AUTOTUNE=1 + SCENARIO_TABLE=坏表 → 拒载 → 警告 + 回默认基线路径（全关）。
        VirtualEngine eng;
        eng.bad_knobs = {"QWEN4EXP_H05_BATCH", "QWEN4EXP_H04_SIMDGROUP", "QWEN4EXP_H03_FUSE_HC"};
        CompositeInput in;
        in.autotune = true;
        in.scenario_table_path = badPath;
        in.obs.warm = true;
        in.obs.load1 = 1.0;
        const CompositeResult r = compositeRun(in, eng);
        std::filesystem::remove(badPath, ec);
        if (!r.ok || !r.quality_ok) {
            why = std::string(m.name) + ": 拒载后应回默认基线：ok=" + (r.ok ? "1" : "0") +
                  " quality=" + (r.quality_ok ? "1" : "0") + " err=" + r.error;
            break;
        }
        if (!r.table_rejected || !r.baseline_fallback) {
            why = std::string(m.name) + ": 应标记 table_rejected + baseline_fallback";
            break;
        }
        if (r.warnings.empty() || !contains(r.warnings[0], "autotune_table_rejected")) {
            why = std::string(m.name) + ": 应有拒载警告";
            break;
        }
        if (r.call_log.size() != 1 || r.call_log[0] != "all-off") {
            why = std::string(m.name) + ": 回退后生效集应 all-off，实际 " + joinNames(r.call_log);
            break;
        }
        ++bad_ok;
    }
    // 缺一个场景键（16 → 15）+ 重复键 + 语法坏 JSON：同样拒载 + 回基线。
    if (why.empty()) {
        std::string s = base;
        const std::size_t pos = s.rfind(",\n    {");
        const std::size_t end = s.rfind("\n  ]");
        if (pos == std::string::npos || end == std::string::npos) why = "找不到最后一个场景对象";
        else {
            s.erase(pos, end - pos);
            const std::string badPath = dir + "/k06_fallback_missing_key.json";
            writeText(badPath, s);
            VirtualEngine eng;
            CompositeInput in;
            in.autotune = true;
            in.scenario_table_path = badPath;
            const CompositeResult r = compositeRun(in, eng);
            std::filesystem::remove(badPath, ec);
            if (!r.ok || !r.quality_ok || !r.table_rejected) why = "缺场景键坏表应拒载并回基线";
            else if (r.warnings.empty() || !contains(r.warnings[0], "不完整")) why = "缺键错误信息应含『不完整』";
            else ++bad_ok;
        }
    }
    // 重复场景键。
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
            std::string perr;
            if (parseAutotuneTable(s, out, &perr)) why = "重复键未被拒收";
            else if (!contains(perr, "重复")) why = "重复键错误未含『重复』: " + perr;
            else ++bad_ok;
        }
    }
    // 语法坏 JSON。
    if (why.empty()) {
        AutotuneTable out;
        std::string perr;
        if (parseAutotuneTable("{\"version\": 1,", out, &perr)) why = "坏 JSON 未被拒收";
        else if (perr.empty()) why = "坏 JSON 错误信息为空";
        else ++bad_ok;
    }
    // 场景表存在但坏 → serveMain 直接拒载退出码 2；synthetic 侧的「回默认基线」是库级兜底。
    // 显式 env 造成的守卫违反 → 决策层收敛（aggressive + 显式关 H06 → R2 关 H04）。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.explicit_env["QWEN4EXP_H06_GROUP"] = "0";
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "显式关 H06 收敛后应回基线: " + r.error;
        else if (r.decision.config.combo[swIndex(TuneSwitch::H06Group)] != 0 ||
                 r.decision.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
                 r.decision.config.combo[swIndex(TuneSwitch::H05Batch)] != 1) {
            why = "R2 收敛不对：关 H06 → H04=0 且 H05=1";
        } else if (r.decision.repairs.size() != 1 || r.decision.repairs[0].rule != "R2") {
            why = "应只有 R2 一条收敛";
        } else if (r.decision.sourceOf("QWEN4EXP_H04_SIMDGROUP") != AutotuneSource::Guard) {
            why = "被收敛项来源应为 guard";
        }
    }
    // FORCE_BASELINE=1 压过噪声显式 env（9 开关 + MIN_TOKENS + J03 + SPEC/草稿源）→ 全关 → 基线。
    if (why.empty()) {
        VirtualEngine eng;
        eng.bad_knobs = {"QWEN4EXP_H05_BATCH", "QWEN4EXP_H04_SIMDGROUP", "QWEN4EXP_H06_GROUP",
                         "QWEN4EXP_H03_FUSE_HC", "QWEN4EXP_SPEC", "QWEN4EXP_J03_EVICT"};
        CompositeInput in;
        in.autotune = true;
        in.force_baseline = true;
        for (int i = 0; i < kTuneSwitchCount; ++i) {
            in.explicit_env[tuneSwitchEnv(static_cast<TuneSwitch>(i))] = "1";
        }
        in.explicit_env["QWEN4EXP_H06_MIN_TOKENS"] = "1";
        in.explicit_env["QWEN4EXP_J03_EVICT"] = "1";
        in.explicit_env["QWEN4EXP_J03_PRESSURE"] = "1";
        in.explicit_env["QWEN4EXP_SPEC"] = "1";
        in.explicit_env["QWEN4EXP_DRAFT_SOURCE"] = "lookup";
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "FORCE_BASELINE 应压过噪声 env 回基线: " + r.error;
        else if (r.profile != "forced_baseline") why = "profile 应 forced_baseline，实际 " + r.profile;
        else if (r.decision.config.combo != tuneComboAllOff()) why = "FORCE_BASELINE 应组合全关";
        else if (r.call_log.size() != 1 || r.call_log[0] != "all-off") why = "生效集应 all-off";
    }
    report("k06_scenario_table_faults", why.empty(),
           why.empty() ? ("bad_tables=" + std::to_string(bad_ok)) : why);
}

// ---------------------------------------------------------------------------
// T5. runTunedWithFallback 故障注入（H07 机制；K06 复证 + 坏候选即错 token 的模型）
// ---------------------------------------------------------------------------
void testTuneRuntimeFallback() {
    if (!specGate("k06_tune_runtime_fallback")) return;
    using namespace engine;
    std::string why;
    const std::vector<std::int32_t> base = baselineTokens();
    const TuneCombo tuned = []() {
        TuneCombo c{};
        c[swIndex(TuneSwitch::H05Batch)] = 1;
        c[swIndex(TuneSwitch::H03FuseHc)] = 1;
        c[swIndex(TuneSwitch::H03FuseResnorm)] = 1;
        c[swIndex(TuneSwitch::H03FuseRopeCache)] = 1;
        return c;
    }();

    // 5a. 带外部 ref：坏候选 H05 → 虚拟引擎第 3 步吐错 → 对拍失配 → 切全关重跑 → 采用全关结果。
    if (why.empty()) {
        EnvGuard g;
        clearAllEnv();
        VirtualEngine eng;
        eng.bad_knobs = {"QWEN4EXP_H05_BATCH"};
        auto runFn = [&eng](const TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                            std::string* err) { return eng.run(c, mt, toks, err); };
        bool ok = true;
        std::string err;
        const TuneRunOutcome out = runTunedWithFallback(runFn, tuned, 8, base, &ok, &err);
        if (!ok) why = "5a 不应失败: " + err;
        else if (!out.fallback) why = "5a 应触发回退";
        else if (out.fromBaselineRun) why = "5a 带 ref 失配应重跑全关（非回用基线）";
        else if (out.firstDiff != 3 || out.compared != 16) why = "5a firstDiff 应 3 / compared 16";
        else if (out.tokens != base) why = "5a 回退后 token 应 == 基线";
        else if (!contains(out.detail, "all-off")) why = "5a detail 应含 all-off: " + out.detail;
        else if (eng.call_log.size() != 2) why = "5a 应跑两次（组合 + 全关）";
        else if (eng.call_log[1] != "all-off") why = "5a 第二次应全关，实际 " + eng.call_log[1];
        else if (envOf("QWEN4EXP_H05_BATCH") != "0" || envOf("QWEN4EXP_H06_MIN_TOKENS") != "0") {
            why = "5a 回退后进程 env 应切回全关";
        }
    }
    // 5b. 无 ref：先跑全关基线（好）→ 再跑组合（坏）→ 失配 → 回用基线结果 + env 切回全关。
    if (why.empty()) {
        EnvGuard g;
        clearAllEnv();
        VirtualEngine eng;
        eng.bad_knobs = {"QWEN4EXP_H03_FUSE_HC"};
        auto runFn = [&eng](const TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                            std::string* err) { return eng.run(c, mt, toks, err); };
        bool ok = true;
        std::string err;
        const TuneRunOutcome out = runTunedWithFallback(runFn, tuned, 8, {}, &ok, &err);
        if (!ok) why = "5b 不应失败: " + err;
        else if (!out.fallback || !out.fromBaselineRun) why = "5b 应标 fallback + fromBaselineRun";
        else if (out.tokens != base) why = "5b 回退 token 应 == 基线";
        else if (eng.call_log.size() != 2 || eng.call_log[0] != "all-off") why = "5b 应先跑全关再跑组合";
        else if (envOf("QWEN4EXP_H05_BATCH") != "0" || envOf("QWEN4EXP_H03_FUSE_HC") != "0") {
            why = "5b 失配后 env 应切回全关";
        }
    }
    // 5c. 一致不降级（无坏候选）：跑组合 → 对拍一致 → 采用组合结果、fallback=false。
    if (why.empty()) {
        EnvGuard g;
        clearAllEnv();
        VirtualEngine eng;
        auto runFn = [&eng](const TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                            std::string* err) { return eng.run(c, mt, toks, err); };
        bool ok = true;
        std::string err;
        const TuneRunOutcome out = runTunedWithFallback(runFn, tuned, 8, base, &ok, &err);
        if (!ok || out.fallback || out.detail != "match" || out.tokens != base || out.compared != 16) {
            why = "5c 一致时不应降级（detail=" + out.detail + "）";
        } else if (eng.call_log.size() != 1) why = "5c 一致时只应跑一次组合";
    }
    // 5d. 全关组合：只跑一次全关、不对拍、fallback=false。
    if (why.empty()) {
        EnvGuard g;
        clearAllEnv();
        VirtualEngine eng;
        auto runFn = [&eng](const TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                            std::string* err) { return eng.run(c, mt, toks, err); };
        bool ok = true;
        std::string err;
        const TuneRunOutcome out = runTunedWithFallback(runFn, tuneComboAllOff(), 0, base, &ok, &err);
        if (!ok || out.fallback || out.detail != "all-off" || out.compared != 0 || out.tokens != base) {
            why = "5d 全关单跑口径不对";
        } else if (eng.call_log.size() != 1 || eng.call_log[0] != "all-off") why = "5d 应只跑一次全关";
    }
    // 5e. 提前结束（EOS）也算失配：tuned 只给 5 个 token（与基线前 5 相同）→ 失配 → 回退。
    if (why.empty()) {
        EnvGuard g;
        clearAllEnv();
        int calls = 0;
        auto runFn = [&](const TuneCombo& c, std::uint32_t, std::vector<std::int32_t>* toks,
                         std::string*) {
            ++calls;
            const bool allOff = tuneComboIsAllOff(c);
            if (toks != nullptr) {
                if (allOff) *toks = base;
                else *toks = std::vector<std::int32_t>(base.begin(), base.begin() + 5);
            }
            return true;
        };
        bool ok = true;
        std::string err;
        const TuneRunOutcome out = runTunedWithFallback(runFn, tuned, 8, base, &ok, &err);
        if (!ok || !out.fallback || out.firstDiff != 5 || out.tokens != base) {
            why = "5e 提前结束应判失配回退（firstDiff=" + ll(out.firstDiff) + "）";
        } else if (calls != 2) why = "5e 应跑两次";
    }
    // 5f. runFn 失败 → 透传错误、不重试。
    if (why.empty()) {
        EnvGuard g;
        clearAllEnv();
        VirtualEngine eng;
        eng.fail_next = true;
        auto runFn = [&eng](const TuneCombo& c, std::uint32_t mt, std::vector<std::int32_t>* toks,
                            std::string* err) { return eng.run(c, mt, toks, err); };
        bool ok = true;
        std::string err;
        const TuneRunOutcome out = runTunedWithFallback(runFn, tuned, 8, base, &ok, &err);
        if (ok) why = "5f runFn 失败应 ok=false";
        else if (err.empty()) why = "5f 应透传错误";
        else if (eng.call_log.size() != 0) why = "5f 失败后不应重试";
        else if (!out.tokens.empty()) why = "5f 失败不应返回 token";
    }
    // 5g. 全关路径本身也坏（静默错 token）→ 编排不回退到坏组合、不静默放行：
    //     带 ref 失配 → 重跑全关 → 全关结果与 ref 不同 → 硬门判不合格（Composite 的 quality_ok=false）。
    if (why.empty()) {
        VirtualEngine eng;
        eng.bad_knobs = {"QWEN4EXP_H05_BATCH", "QWEN4EXP_H03_FUSE_HC"};
        CompositeInput in;
        in.tune = true;
        in.explicit_env["QWEN4EXP_H05_BATCH"] = "0";  // 无 autotune：显式 OFF 不生效，combo 会把它写 1
        // 让引擎跑组合：推荐组合含 H05/HC；坏候选激活 → tuned 错 → 回退全关（H05/HC=0）→ 基线。
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok) why = "5g 应 ok（回退成功）: " + r.error;
        else if (!r.quality_ok) why = "5g 回退后应 == 基线";
        else if (!r.tune_fallback) why = "5g 应触发 fallback";
        else if (eng.corrupt_calls != 1) why = "5g 坏候选只应在组合那一次激活（全关不激活）";
    }
    // 5h. 硬门判别力：连全关基线路径本身都坏（虚拟引擎注错）→ 结果 ok 但 quality_ok=false，
    //     不静默放行错 token（验收「绝不静默输出错的 token」）。
    if (why.empty()) {
        VirtualEngine eng;
        eng.bad_knobs.insert("QWEN4EXP_H05_BATCH");
        eng.corrupt_all_off = true;
        CompositeInput in;
        in.tune = true;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok) why = "5h 编排应返回 ok（结果照常产出）";
        else if (r.quality_ok) why = "5h 全关路径也坏时硬门应判不合格（判别力缺失）";
        else if (!r.tune_fallback) why = "5h 仍应先因 tuned 失配回退全关";
        else if (r.tokens == baselineTokens()) why = "5h 坏 token 不应等于基线";
    }
    report("k06_tune_runtime_fallback", why.empty(), why.empty() ? "a..h ok" : why);
}

// ---------------------------------------------------------------------------
// T6. 草稿源不可用（bogus / 关态）→ 空块退回单步；显式值非法落回表值；lookup 真实源
// ---------------------------------------------------------------------------
void testDraftSourceFaults() {
    if (!specGate("k06_draft_source_faults")) return;
    using namespace engine;
    std::string why;

    // 6a. 显式 DRAFT_SOURCE=bogus：决策层当非法显式值忽略 → 落回表值（aggressive → lookup）。
    {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.explicit_env["QWEN4EXP_DRAFT_SOURCE"] = "bogus";
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "6a 应回基线: " + r.error;
        else if (r.decision.valueOf("QWEN4EXP_DRAFT_SOURCE") != "lookup") {
            why = "6a 非法显式值应落回表值 lookup，实际 " + r.decision.valueOf("QWEN4EXP_DRAFT_SOURCE");
        } else if (r.decision.sourceOf("QWEN4EXP_DRAFT_SOURCE") != AutotuneSource::Table) {
            why = "6a 来源应为 table";
        } else if (r.call_log.size() != 1 || !contains(r.call_log[0], "QWEN4EXP_DRAFT_LOOKUP")) {
            why = "6a lookup 派生开关应入 env: " + joinNames(r.call_log);
        }
    }
    // 6b. 显式 DRAFT_SOURCE=bogus + cold_warmup 场景（表值 off）→ 落回 off；SPEC 0 → 无源单步。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.obs.warm = false;  // cold → cold_warmup（draft off）
        in.explicit_env["QWEN4EXP_DRAFT_SOURCE"] = "bogus";
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "6b 应回基线: " + r.error;
        else if (r.decision.valueOf("QWEN4EXP_DRAFT_SOURCE") != "off") why = "6b 应落回表值 off";
        else if (r.decision.valueOf("QWEN4EXP_SPEC") != "0") why = "6b cold_warmup 的 SPEC 应为 0";
    }
    // 6c. 无 autotune：显式 SPEC=1 + DRAFT_SOURCE=bogus → 空块退回单步（虚拟引擎记 single_step）→ 基线。
    if (why.empty()) {
        EnvGuard g;
        clearAllEnv();
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = false;
        in.explicit_env["QWEN4EXP_SPEC"] = "1";
        in.explicit_env["QWEN4EXP_DRAFT_SOURCE"] = "bogus";
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "6c bogus 源应退回单步且 token == 基线";
        else if (eng.single_step_draft_calls != 1) why = "6c 应命中无源单步路径";
    }
    // 6d. aggressive 场景 lookup 源 + 显式关 DRAFT_LOOKUP=0 → lookup 不可用 → 空块单步 → 基线。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.explicit_env["QWEN4EXP_DRAFT_LOOKUP"] = "0";
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "6d 应回基线: " + r.error;
        else if (r.decision.valueOf("QWEN4EXP_DRAFT_SOURCE") != "lookup") why = "6d 源仍 lookup";
        else if (r.decision.valueOf("QWEN4EXP_SPEC") != "1") why = "6d SPEC 仍由 lookup 派生";
        else if (r.decision.valueOf("QWEN4EXP_DRAFT_LOOKUP") != "0") why = "6d DRAFT_LOOKUP 应保持显式 0";
        else if (eng.single_step_draft_calls != 1) why = "6d 应空块单步";
    }
    // 6e. 显式 DRAFT_SOURCE=mtp（合法）→ 派生 SPEC=1 / DRAFT_MTP=1；坏候选 DRAFT_MTP 激活 → 错 token；
    //     显式 DRAFT_SOURCE=off 关闭 → 回基线。
    if (why.empty()) {
        {
            VirtualEngine eng;
            eng.bad_knobs.insert("QWEN4EXP_DRAFT_MTP");
            CompositeInput in;
            in.autotune = true;
            in.explicit_env["QWEN4EXP_DRAFT_SOURCE"] = "mtp";
            const CompositeResult r = compositeRun(in, eng);
            if (!r.ok) why = "6e/on 跑失败: " + r.error;
            else if (r.quality_ok) why = "6e/on 坏候选 MTP 激活时应吐错（判别力）";
            else if (r.decision.valueOf("QWEN4EXP_DRAFT_MTP") != "1") why = "6e/on MTP 应派生为 1";
        }
        if (why.empty()) {
            VirtualEngine eng;
            eng.bad_knobs.insert("QWEN4EXP_DRAFT_MTP");
            CompositeInput in;
            in.autotune = true;
            in.explicit_env["QWEN4EXP_DRAFT_SOURCE"] = "off";
            const CompositeResult r = compositeRun(in, eng);
            if (!r.ok || !r.quality_ok) why = "6e/off 关闭草稿源后应回基线: " + r.error;
            else if (r.decision.valueOf("QWEN4EXP_DRAFT_MTP") != "0") why = "6e/off MTP 应派生为 0";
            else if (r.decision.valueOf("QWEN4EXP_SPEC") != "0") why = "6e/off SPEC 应 0";
            else if (eng.single_step_draft_calls != 0) why = "6e/off SPEC=0 不进投机（无单步计数）";
        }
    }
    // 6f. I03 lookup 真实模块：关态 available()==false + 空块；开态 available()==true + 非空候选。
    if (why.empty()) {
        EnvGuard g;
        clearAllEnv();
        LookupDraftSource offSrc;
        if (offSrc.available()) why = "6f lookup 关态应不可用";
        std::vector<std::int32_t> seen = {11, 12, 13, 14, 15, 11, 12, 13, 14};
        PromptState st{seen, 0, static_cast<std::uint32_t>(seen.size())};
        Qwen4expPlan plan;
        const DraftBlock b0 = offSrc.draft(st, plan);
        if (why.empty() && (!b0.tokens.empty() || b0.block_len != 0)) why = "6f 关态 draft 应返回空块";
        setenv("QWEN4EXP_DRAFT_LOOKUP", "1", 1);
        LookupDraftSource onSrc;
        if (why.empty() && !onSrc.available()) why = "6f lookup 开态应可用";
        const DraftBlock b1 = onSrc.draft(st, plan);
        if (why.empty() && (b1.tokens.empty() || b1.block_len == 0)) why = "6f 开态应给非空候选";
        if (why.empty() && b1.tokens[0] != 15) why = "6f 候选首 token 应为历史后继 15";
    }
    report("k06_draft_source_faults", why.empty(), why.empty() ? "a..f ok" : why);
}

// ---------------------------------------------------------------------------
// T7. 资源不足：池水位注入（0.699 / 0.70 边界）→ pressure 场景降级配置 + token == 基线；R3 收敛
// ---------------------------------------------------------------------------
void testResourcePressure() {
    if (!specGate("k06_resource_pressure")) return;
    using namespace engine;
    std::string why;

    // 7a. live/quota = 699/1000 < 0.70 → 低压 → warm/low load → aggressive（H04/H06 开）。
    {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.obs.warm = true;
        in.obs.live = 699;
        in.obs.quota = 1000;
        in.obs.load1 = 1.0;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "7a 失败: " + r.error;
        else if (r.profile != "aggressive") why = "7a 699/1000 应 aggressive，实际 " + r.profile;
        else if (r.decision.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 1 ||
                 r.decision.config.combo[swIndex(TuneSwitch::H06Group)] != 1) {
            why = "7a aggressive 应开 H04+H06";
        }
    }
    // 7b. 700/1000 ≥ 0.70 → 高压 → pressure：H05+HC+RESNORM；关 H04/H06/ROPE_CACHE；
    //     J03 驱逐+压力；serve 1/2；草稿源 off；守卫合法；坏候选（H04/H06/H05/HC）注入 → 配置
    //     只保留「已验证」的 H05+HC+RESNORM（不启用坏候选时 token == 基线）。
    if (why.empty()) {
        VirtualEngine eng;
        eng.bad_knobs = {"QWEN4EXP_H04_SIMDGROUP", "QWEN4EXP_H06_GROUP", "QWEN4EXP_H03_FUSE_ROPE_CACHE"};
        CompositeInput in;
        in.autotune = true;
        in.obs.warm = true;
        in.obs.live = 700;
        in.obs.quota = 1000;
        in.obs.load1 = 1.0;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "7b pressure 降级后应回基线: " + r.error;
        else if (r.profile != "pressure") why = "7b 700/1000 应 pressure，实际 " + r.profile;
        else if (r.decision.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
                 r.decision.config.combo[swIndex(TuneSwitch::H06Group)] != 0 ||
                 r.decision.config.combo[swIndex(TuneSwitch::H03FuseRopeCache)] != 0) {
            why = "7b pressure 应关 H04/H06/ROPE_CACHE";
        } else if (r.decision.config.combo[swIndex(TuneSwitch::H05Batch)] != 1 ||
                   r.decision.config.combo[swIndex(TuneSwitch::H03FuseHc)] != 1 ||
                   r.decision.config.combo[swIndex(TuneSwitch::H03FuseResnorm)] != 1) {
            why = "7b pressure 应保留 H05+HC+RESNORM";
        } else if (!r.decision.config.j03_evict || !r.decision.config.j03_pressure) {
            why = "7b pressure 应 J03 驱逐+压力";
        } else if (r.decision.config.max_concurrent != 1 || r.decision.config.max_queue != 2) {
            why = "7b pressure 应 serve 1/2";
        } else if (r.decision.config.draft_source != "off") why = "7b pressure 草稿源应 off";
        else {
            AutotuneConfig copy = r.decision.config;
            if (!autotuneRepairConfig(&copy).empty()) why = "7b pressure 决策不满足守卫";
        }
    }
    // 7c. 高压 + 坏候选 H05_BATCH（pressure 仍启用 H05）→ 显式关闭坏候选 H05 → 生效集不再含坏候选
    //     （剩余 H03 HC/RESNORM 均非坏）→ token == 基线。
    if (why.empty()) {
        VirtualEngine eng;
        eng.bad_knobs.insert("QWEN4EXP_H05_BATCH");
        CompositeInput in;
        in.autotune = true;
        in.obs.warm = true;
        in.obs.live = 900;
        in.obs.quota = 1000;
        in.explicit_env["QWEN4EXP_H05_BATCH"] = "0";
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "7c 关坏候选 H05 后应回基线: " + r.error;
        else if (eng.corrupt_calls != 0) why = "7c 坏候选不应激活";
        else if (r.decision.config.combo[swIndex(TuneSwitch::H05Batch)] != 0) why = "7c H05 应 0";
    }
    // 7d. 高压场景显式关 J03_EVICT → R3 收敛（pressure→0，evict=0）→ 仍不致不兼容。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.obs.warm = true;
        in.obs.live = 900;
        in.obs.quota = 1000;
        in.explicit_env["QWEN4EXP_J03_EVICT"] = "0";
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "7d 失败: " + r.error;
        else if (r.decision.config.j03_evict || r.decision.config.j03_pressure) {
            why = "7d R3 应收敛为 evict=0 pressure=0";
        } else if (r.decision.repairs.size() != 1 || r.decision.repairs[0].rule != "R3") {
            why = "7d 应只有 R3 一条收敛";
        } else if (r.decision.sourceOf("QWEN4EXP_J03_PRESSURE") != AutotuneSource::Guard) {
            why = "7d 被收敛项来源应为 guard";
        }
    }
    // 7e. quota=0（未设配额）→ 观测不到压力 → low（即使 live 很大）。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.obs.warm = true;
        in.obs.live = 999999;
        in.obs.quota = 0;
        in.obs.load1 = 1.0;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "7e 失败: " + r.error;
        else if (r.profile != "aggressive") why = "7e quota=0 应观测低水位 → aggressive，实际 " + r.profile;
    }
    // 7f. 高负荷（load1 ≥ 6.0）→ conservative（关 H04/H06）；边界 5.999 → aggressive。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        in.autotune = true;
        in.obs.warm = true;
        in.obs.live = 100;
        in.obs.quota = 1000;
        in.obs.load1 = 6.0;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok || r.profile != "conservative") {
            why = "7f load1=6.0 应 conservative，实际 " + r.profile;
        } else if (r.decision.config.combo[swIndex(TuneSwitch::H04Simdgroup)] != 0 ||
                   r.decision.config.combo[swIndex(TuneSwitch::H06Group)] != 0) {
            why = "7f conservative 应关 H04/H06";
        }
    }
    report("k06_resource_pressure", why.empty(), why.empty() ? "a..f ok" : why);
}

// ---------------------------------------------------------------------------
// T8. 默认零变化：未设开关 = main 现状；决策纯函数不写 env；forceBaselineEnabled 只认 "1"
// ---------------------------------------------------------------------------
void testDefaultZeroChange() {
    using namespace engine;
    std::string why;
    EnvGuard g;
    clearAllEnv();
    if (rt::forceBaselineEnabled()) why = "forceBaselineEnabled 未设应 false";
    if (why.empty() && autotuneEnvFlag(kAutotuneEnableEnv)) why = "AUTOTUNE 未设应 false";
    if (why.empty() && forceBaselineFromEnv()) why = "forceBaselineFromEnv 未设应 false";
    if (why.empty()) {
        setenv("QWEN4EXP_FORCE_BASELINE", "1", 1);
        if (!rt::forceBaselineEnabled() || !forceBaselineFromEnv()) why = "FORCE_BASELINE=1 应 true";
        setenv("QWEN4EXP_FORCE_BASELINE", "true", 1);
        if (rt::forceBaselineEnabled()) why = "FORCE_BASELINE 只认恰好的 \"1\"";
        unsetenv("QWEN4EXP_FORCE_BASELINE");
    }
    // 决策纯函数：autotuneDecide 不写 env。
    if (why.empty()) {
        AutotuneTable t;
        std::string err;
        if (!loadAutotuneTable(shippedTablePath(), t, &err)) why = "加载失败: " + err;
        else {
            AutotuneActualFingerprint a;
            a.specMd5 = t.fingerprint.specMd5;
            a.tuneTableMd5 = t.fingerprint.tuneTableMd5;
            a.model = t.fingerprint.model;
            AutotuneObservation o;
            o.first_request_completed = true;
            o.quota_bytes = 1000;
            o.pool_live_bytes = 100;
            o.load1 = 1.0;
            (void)autotuneDecide(t, a, o, {}, false);
            for (const char* n : {"QWEN4EXP_H05_BATCH", "QWEN4EXP_H04_SIMDGROUP", "QWEN4EXP_SPEC",
                                  "QWEN4EXP_DRAFT_SOURCE", "QWEN4EXP_J03_EVICT", "QWEN4EXP_AUTOTUNE"}) {
                if (envOf(n) != "<unset>") {
                    why = std::string("autotuneDecide 不应写 env: ") + n;
                    break;
                }
            }
        }
    }
    // 无 autotune、无 tune、无显式优化 env → 虚拟引擎 all-off == 基线（main 现状）。
    if (why.empty()) {
        VirtualEngine eng;
        CompositeInput in;
        const CompositeResult r = compositeRun(in, eng);
        if (!r.ok || !r.quality_ok) why = "空 env 基线应 == 基线";
        else if (r.call_log.size() != 1 || r.call_log[0] != "all-off") why = "空 env 生效集应 all-off";
    }
    report("k06_default_zero_change", why.empty(), why.empty() ? "ok" : why);
}

}  // namespace

int main() {
    testKnobOffMatrix();
    testAllOffAndDefaults();
    testTuneFingerprint();
    testScenarioTableFaults();
    testTuneRuntimeFallback();
    testDraftSourceFaults();
    testResourcePressure();
    testDefaultZeroChange();
    std::printf("[k06_fallback_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
