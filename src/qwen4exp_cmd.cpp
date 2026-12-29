// src/qwen4exp_cmd.cpp —— `a04 generate-qwen4exp` 实现（G09）。
#include "qwen4exp_cmd.hpp"

#include "exit_codes.h"
#include "qwen4exp.hpp"
#include "qwen4exp_hc.hpp"
#include "qwen4exp_int.hpp"
#include "qwen4exp_overmem.hpp"  // VC04：五入口参数面 + 加载前预检
#include "qwen4exp_verify.hpp"
#include "qwen4exp_plan.hpp"
#include "qwen4exp_precision.hpp"  // K03：精度实验开关 + logits 导出（默认关）
#include "qwen4exp_tune.hpp"
#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "qwen4exp_profile.hpp"
#include "tokenizer.hpp"
#include "profile.hpp"
#include "force_baseline.hpp"

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace a04 {
namespace qwen4exp {
namespace {

namespace fs = std::filesystem;

volatile std::sig_atomic_t g_interrupted = 0;
void handleSigint(int) { g_interrupted = 1; }

bool parseInt64(const std::string& text, std::int64_t* out) {
    if (text.empty()) return false;
    std::size_t i = 0;
    bool neg = false;
    if (text[0] == '-' || text[0] == '+') {
        neg = text[0] == '-';
        i = 1;
        if (text.size() == 1) return false;
    }
    std::int64_t value = 0;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (c < '0' || c > '9') return false;
        const int d = c - '0';
        if (value > (9223372036854775807LL - d) / 10) return false;
        value = value * 10 + d;
    }
    *out = neg ? -value : value;
    return true;
}

void printUsage(const char* program) {
    std::fprintf(stderr,
                 "usage: %s generate-qwen4exp --model <dir> [--spec <spec.json>]\n"
                 "        (--prompt <text> | --ids <ids.txt|->) --max-tokens <N>\n"
                 "        [--eos-id <id>] [--max-ctx <N>] [--out <jsonl>]\n"
                 "        [--tune <table.json>] [--tune-ref <jsonl>] [--tune-report <json>]\n"
                 "  overmem (optional; default = full-memory, zero path change):\n"
                 "        --overmem-mode <name> --overmem-budget <bytes>\n"
                 "        [--overmem-source gguf_shard|pack]  (explicit required;\n"
                 "         pack refused; omitted source needs authorized shard)\n",
                 program);
}

bool readIds(const std::string& path, std::vector<std::int32_t>* out, std::string* error) {
    std::ifstream file;
    std::istream* in = nullptr;
    if (path == "-") {
        in = &std::cin;
    } else {
        file.open(path);
        if (!file) {
            *error = "ids 文件不可打开: " + path;
            return false;
        }
        in = &file;
    }
    std::string line;
    while (std::getline(*in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        if (line.empty()) continue;
        std::int64_t v = 0;
        if (!parseInt64(line, &v) || v < 0) {
            *error = "ids 文件含非法行: '" + line + "'";
            return false;
        }
        out->push_back(static_cast<std::int32_t>(v));
    }
    if (out->empty()) {
        *error = "ids 为空";
        return false;
    }
    return true;
}

std::string hybridText(const engine::HybridStatus& st) {
    return std::string("code=") + engine::to_string(st.code) + " stage='" + st.stage +
           "' object='" + st.object + "' message='" + st.message + "'";
}

int exitCodeForLoad(const engine::HybridStatus& st) {
    if (st.code == engine::HybridCode::SpecError || st.code == engine::HybridCode::IoError) {
        return a04::kExitRuntimeError;  // 3：模型/spec 被拒
    }
    return a04::kExitTestFailure;  // 4
}

int exitCodeForRun(const engine::HybridStatus& st) {
    if (st.code == engine::HybridCode::InvalidArgument) return a04::kExitInvalidUsage;
    return a04::kExitTestFailure;
}

// ---- I07 CLI 投机接线：a04 generate-qwen4exp 消费的投机 env ----
//   QWEN4EXP_SPEC=1                  投机总开关（I02；默认关 = G10 原路径，零变化）
//   QWEN4EXP_DRAFT_SOURCE=lookup|mtp|dflash|adaptive（自适应）
//   QWEN4EXP_SAMPLING=1              采样模式（I06；与 SPEC 同开生效）
//   QWEN4EXP_ACCEPT_MODE=replay|truncate（接受路径；默认 replay = 现状）
//   QWEN4EXP_SPEC_K=1..8             请求草稿块长（默认 4；≤ 源 max_block 才生效）
//   QWEN4EXP_ADAPTIVE=1              自适应选择器（等价 DRAFT_SOURCE=adaptive）
// 未设/非 "1" 时 QWEN4EXP_SPEC 关：走 generate_qwen4exp（G10 原路径），其余 env 一律不读。
struct SpecCliEnv {
    bool specOn = false;
    std::uint32_t k = 4;
    std::string acceptMode;  // "replay" / "truncate"（诊断打印用）
};

SpecCliEnv parseSpecCliEnv() {
    SpecCliEnv e;
    const char* v = std::getenv("QWEN4EXP_SPEC");
    e.specOn = (v != nullptr && v[0] == '1' && v[1] == '\0');
    if (rt::forceBaselineEnabled()) e.specOn = false;  // K04 强制基线：投机关闭
    if (const char* kv = std::getenv("QWEN4EXP_SPEC_K")) {
        std::int64_t n = 0;
        if (parseInt64(kv, &n) && n >= 1 && n <= 8) {
            e.k = static_cast<std::uint32_t>(n);
        } else {
            std::fprintf(stderr, "a04 generate-qwen4exp: QWEN4EXP_SPEC_K='%s' 非法（1..8），按 4\n", kv);
        }
    }
    const char* am = std::getenv("QWEN4EXP_ACCEPT_MODE");
    if (am != nullptr && am[0] != '\0') {
        if (std::strcmp(am, "truncate") == 0 || std::strcmp(am, "replay") == 0) {
            e.acceptMode = am;
        } else {
            std::fprintf(stderr,
                         "a04 generate-qwen4exp: QWEN4EXP_ACCEPT_MODE='%s' 只认 replay/truncate，按 replay\n",
                         am);
            e.acceptMode = "replay";
        }
    } else {
        e.acceptMode = "replay";
    }
    return e;
}

// 投机模式生成（贪心 / 采样由 QWEN4EXP_SAMPLING 决定，源由 QWEN4EXP_DRAFT_SOURCE / 自适应决定）。
engine::HybridStatus generateSpecCli(rt::PipelineCache& cache, rt::QueueSet& queues,
                                     rt::BufferPool& pool, const engine::Qwen4expPlan& plan,
                                     const engine::Qwen4expWeights& weights,
                                     engine::Qwen4expSession& s, const std::vector<std::int32_t>& ids,
                                     std::uint32_t maxTokens, std::int32_t eosId, bool collectLogits,
                                     const SpecCliEnv& se, engine::Qwen4expSpecResult& spec,
                                     engine::Qwen4expIntStats& stats, const std::function<bool()>& cancel) {
    engine::Qwen4expSpecConfig cfg;
    cfg.block_len = se.k;
    cfg.collect_step_logits = collectLogits;
    cfg.collect_rounds = true;
    engine::Qwen4expIntOptions opt;  // 源/路径全由 env 驱动
    const engine::HybridStatus st = engine::generate_qwen4exp_spec_integrated(
        cache, queues, pool, plan, weights, s, ids.data(), static_cast<std::uint32_t>(ids.size()),
        eosId, maxTokens, cfg, opt, spec, &stats, cancel);
    if (st.ok()) {
        const engine::Qwen4expSpecStats& q = spec.stats;
        const std::uint64_t accepted = q.accepted_tokens;
        const std::uint64_t drafted = q.drafted_tokens;
        const double accRate = drafted > 0 ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0;
        std::fprintf(stderr,
                     "a04 generate-qwen4exp: spec source=%s accept_mode=%s k=%u active=%d "
                     "adaptive=%d candidates=%u disabled=%u active_source=%s active_k=%u "
                     "rounds=%llu draft_calls=%llu empty_blocks=%llu drafted=%llu accepted=%llu "
                     "corrections=%llu bonus=%llu replay_steps=%llu truncated_rounds=%llu "
                     "truncate_steps=%llu accept_rate=%.4f emitted=%zu finish=%s "
                     "prefill_wall=%.4f draft_wall=%.4f verify_wall=%.4f truncate_wall=%.4f "
                     "generate_wall=%.4f k02_jobs=%llu k02_hits=%llu k02_misses=%llu "
                     "k02_dropped=%llu k02_used=%llu k02_pos_match=%llu k02_anchor_match=%llu "
                     "k02_spec_wall=%.4f k02_wasted_wall=%.4f "
                     "k02_join_wait=%.4f k02_saved=%.4f k02_overlap=%.4f k02_spawn=%.6f\n",
                     stats.source.c_str(), se.acceptMode.c_str(), se.k,
                     stats.adaptive_active ? static_cast<int>(stats.adaptive_active_k) : 0,
                     stats.adaptive_active ? 1 : 0, stats.adaptive_candidates,
                     static_cast<unsigned>(stats.adaptive_disabled),
                     stats.adaptive_active_source.empty() ? "-" : stats.adaptive_active_source.c_str(),
                     stats.adaptive_active_k, static_cast<unsigned long long>(q.rounds),
                     static_cast<unsigned long long>(q.draft_calls),
                     static_cast<unsigned long long>(q.empty_blocks),
                     static_cast<unsigned long long>(q.drafted_tokens),
                     static_cast<unsigned long long>(q.accepted_tokens),
                     static_cast<unsigned long long>(q.correction_tokens),
                     static_cast<unsigned long long>(q.bonus_tokens),
                     static_cast<unsigned long long>(q.replay_steps),
                     static_cast<unsigned long long>(q.truncated_rounds),
                     static_cast<unsigned long long>(q.truncate_steps), accRate, spec.tokens.size(),
                     spec.finish_reason.c_str(), q.prefill_wall_sec, q.draft_wall_sec,
                     q.verify_wall_sec, q.truncate_wall_sec, q.generate_wall_sec,
                     static_cast<unsigned long long>(q.k02_jobs),
                     static_cast<unsigned long long>(q.k02_hits),
                     static_cast<unsigned long long>(q.k02_misses),
                     static_cast<unsigned long long>(q.k02_dropped),
                     static_cast<unsigned long long>(q.k02_used),
                     static_cast<unsigned long long>(q.k02_pos_match),
                     static_cast<unsigned long long>(q.k02_anchor_match), q.k02_spec_wall_sec,
                     q.k02_wasted_wall_sec, q.k02_join_wait_sec, q.k02_saved_wall_sec,
                     q.k02_overlap_wall_sec, q.k02_spawn_wall_sec);
    }
    return st;
}

}  // namespace

int generateMain(int argc, char** argv) {
    // H01 插桩（QWEN4EXP_PROFILE=1 才生效）：AutoDump 在任意 return 路径上落盘。
    rt::profile::AutoDump prof_auto_dump;
    rt::qprof::AutoDump qprof_auto_dump;
    RT_PROFILE_SCOPE("cmd.total");
    // H05 开关的 env 解析：QWEN4EXP_H05_BATCH 只认 "1"（开）/ "0" 或未设（关），
    // 与 rt::h05BatchEnabled() 同口径；其它取值按关处理并提示一条 stderr，
    // 避免写错值静默失效。开关本身在各调用点现读（不缓存），不在 cmd 里传递。
    if (const char* h05v = std::getenv("QWEN4EXP_H05_BATCH")) {
        const bool on = (h05v[0] == '1' && h05v[1] == '\0');
        const bool off = (h05v[0] == '\0') || (h05v[0] == '0' && h05v[1] == '\0');
        if (!on && !off) {
            std::fprintf(stderr,
                         "a04 generate-qwen4exp: QWEN4EXP_H05_BATCH='%s' 只认 \"1\"（开）与 "
                         "\"0\"/未设（关），按关处理\n",
                         h05v);
        }
    }
    std::string modelDir, specPath, prompt, idsPath, outPath;
    // H07 tune：候选表路径 / 基线 ref / 结果报告（都缺省空 = 不走 tune，行为同 G10 路径）。
    std::string tunePath, tuneRefPath, tuneReportPath;
    bool havePrompt = false;
    bool haveIds = false;
    // VC04 五入口参数面（原始值；present = 是否带了任一 --overmem-* 参数）。
    bool ovPresent = false;
    std::string ovMode, ovBudget, ovSource;
    std::uint32_t maxTokens = 16;
    std::uint32_t maxCtx = 4096;
    std::int64_t eosId = -1;

    for (int i = 2; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto needValue = [&](std::string* dst, const char* name) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "a04 generate-qwen4exp: 选项 %s 缺参数\n", name);
                return false;
            }
            *dst = argv[++i];
            return true;
        };
        std::string val;
        if (a == "--model") {
            if (!needValue(&modelDir, "--model")) return a04::kExitInvalidUsage;
        } else if (a == "--spec") {
            if (!needValue(&specPath, "--spec")) return a04::kExitInvalidUsage;
        } else if (a == "--prompt") {
            if (!needValue(&prompt, "--prompt")) return a04::kExitInvalidUsage;
            havePrompt = true;
        } else if (a == "--ids") {
            if (!needValue(&idsPath, "--ids")) return a04::kExitInvalidUsage;
            haveIds = true;
        } else if (a == "--out") {
            if (!needValue(&outPath, "--out")) return a04::kExitInvalidUsage;
        } else if (a == "--tune") {
            if (!needValue(&tunePath, "--tune")) return a04::kExitInvalidUsage;
        } else if (a == "--tune-ref") {
            if (!needValue(&tuneRefPath, "--tune-ref")) return a04::kExitInvalidUsage;
        } else if (a == "--tune-report") {
            if (!needValue(&tuneReportPath, "--tune-report")) return a04::kExitInvalidUsage;
        } else if (a == "--max-tokens") {
            if (!needValue(&val, "--max-tokens")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseInt64(val, &v) || v <= 0 || v > 1000000) {
                std::fprintf(stderr, "a04 generate-qwen4exp: --max-tokens 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            maxTokens = static_cast<std::uint32_t>(v);
        } else if (a == "--max-ctx") {
            if (!needValue(&val, "--max-ctx")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseInt64(val, &v) || v <= 0 || v > (1 << 24)) {
                std::fprintf(stderr, "a04 generate-qwen4exp: --max-ctx 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            maxCtx = static_cast<std::uint32_t>(v);
        } else if (a == "--eos-id") {
            if (!needValue(&val, "--eos-id")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseInt64(val, &v) || v < 0) {
                std::fprintf(stderr, "a04 generate-qwen4exp: --eos-id 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            eosId = v;
        } else if (a == "--help" || a == "-h") {
            printUsage(argv[0]);
            return a04::kExitOk;
        } else if (a.rfind("--overmem-", 0) == 0) {
            // VC04 五入口统一参数面：显式模式 / 预算 / 来源（architecture.md:51；
            // 解析语义对齐 ws-va02/vc04/vc04_source_selection，拒绝码一致）。只收集
            // 原始值，统一在下方解析（默认全内存 = 完全没带超内存参数）。
            std::string* dst = nullptr;
            const char* name = "";
            if (a == "--overmem-mode") { dst = &ovMode; name = "--overmem-mode"; }
            else if (a == "--overmem-budget") { dst = &ovBudget; name = "--overmem-budget"; }
            else if (a == "--overmem-source") { dst = &ovSource; name = "--overmem-source"; }
            if (dst == nullptr) {
                std::fprintf(stderr, "a04 generate-qwen4exp: 未知选项 '%.*s'\n",
                             static_cast<int>(a.size()), a.data());
                return a04::kExitInvalidUsage;
            }
            if (!needValue(dst, name)) return a04::kExitInvalidUsage;
            ovPresent = true;
        } else {
            std::fprintf(stderr, "a04 generate-qwen4exp: 未知选项 '%.*s'\n",
                         static_cast<int>(a.size()), a.data());
            return a04::kExitInvalidUsage;
        }
    }

    if (modelDir.empty()) {
        std::fprintf(stderr, "a04 generate-qwen4exp: 缺少 --model\n");
        return a04::kExitInvalidUsage;
    }
    if (havePrompt == haveIds) {
        std::fprintf(stderr, "a04 generate-qwen4exp: 必须且只能给 --prompt 或 --ids 之一\n");
        return a04::kExitInvalidUsage;
    }
    std::error_code ec;
    if (!fs::is_directory(modelDir, ec) || ec) {
        std::fprintf(stderr, "a04 generate-qwen4exp: --model 不是目录: %s\n", modelDir.c_str());
        return a04::kExitInvalidUsage;
    }
    if (specPath.empty()) {
        specPath = (fs::path(modelDir) / "spec.json").string();
    }
    if (!fs::is_regular_file(specPath, ec) || ec) {
        std::fprintf(stderr, "a04 generate-qwen4exp: spec.json 不存在: %s\n", specPath.c_str());
        return a04::kExitInvalidUsage;
    }

    // 1) plan
    engine::Qwen4expPlan plan;
    engine::Qwen4expPlanStatus pst;
    {
        RT_PROFILE_SCOPE("cmd.plan_load");
        pst = engine::Qwen4expPlan::load(specPath, plan);
    }
    if (!pst.ok()) {
        std::fprintf(stderr, "a04 generate-qwen4exp: spec 加载失败 [%s] %s: %s\n",
                     engine::to_string(pst.code), pst.object.c_str(), pst.message.c_str());
        return a04::kExitRuntimeError;
    }
    const engine::Qwen4expHparams& hp = plan.hparams();

    // ---- VC04：五入口参数面解析 + 加载前预检（architecture.md §2.1/§3.3）----
    // 预检必须在碰设备/加载之前完成（服务在 load_qwen4exp_weights 前完成模式
    // 准入）。默认全内存路径（未带 --overmem-*）解析直接通过、行为逐位不变。
    const engine::OverMemRequest* ovReq = nullptr;
    engine::OverMemRequest ovReqStorage;
    engine::OverMemReservationLedger ovReserve;
    std::vector<std::pair<std::string, std::string>> ovKv;
    if (ovPresent) {
        if (!ovMode.empty()) ovKv.emplace_back("overmem-mode", ovMode);
        if (!ovBudget.empty()) ovKv.emplace_back("overmem-budget", ovBudget);
        if (!ovSource.empty()) ovKv.emplace_back("overmem-source", ovSource);
        const engine::OverMemParseResult ovp = engine::overmem_parse_request(ovKv);
        if (!ovp.success) {
            std::fprintf(stderr, "a04 generate-qwen4exp: 超内存参数拒绝 [%s] %s\n",
                         ovp.code.c_str(), ovp.message.c_str());
            return a04::kExitInvalidUsage;
        }
        if (ovp.is_overmem) {
            // 来源授权接缝：has_valid_source = 计划确有路由专家（索引构建的
            // 接缝；VC01 卡落地逐块核对）。显式来源合法但无授权 → 预检拒绝。
            const bool hasValidSource = hp.n_expert > 0;
            const engine::OverMemPrecheckInput pci{&ovp.request, hp.n_expert,
                                                   hasValidSource};
            const engine::OverMemPrecheckResult pcr = engine::overmem_precheck_load(pci);
            if (!pcr.ok) {
                std::fprintf(stderr, "a04 generate-qwen4exp: 超内存预检拒绝 [%s] %s\n",
                             pcr.code.c_str(), pcr.message.c_str());
                return a04::kExitInvalidUsage;
            }
            ovReqStorage = ovp.request;
            ovReq = &ovReqStorage;
            // 命令行 --overmem-budget → 守卫准入 B_cap（预算维度接线；未给则保持 -1）。
            engine::overmem_set_cli_budget(engine::overmem_budget_bytes(ovReqStorage.budget));
            std::fprintf(stderr,
                         "a04 generate-qwen4exp: overmem mode=%s budget=%s source=%s\n",
                         ovReqStorage.mode.c_str(), ovReqStorage.budget.c_str(),
                         ovReqStorage.has_source ? ovReqStorage.source.c_str() : "(default)");
        }
    }

    // 2) token ids（文本 prompt 走 G00-tok encode）
    std::vector<std::int32_t> ids;
    {
        RT_PROFILE_SCOPE("cmd.tokenizer");
    if (havePrompt) {
        tok::Tokenizer tokenizer;
        std::string tokErr;
        bool loaded = false;
        // G00-tok 契约：QWEN4EXP_TOK_MODEL 环境变量可覆盖分词器 GGUF 路径（优先于
        // model 目录内的分片）；未设或加载失败则回退逐分片尝试（含 tokenizer KV 的那片）。
        if (const char* env = std::getenv("QWEN4EXP_TOK_MODEL")) {
            if (env[0] != '\0') {
                loaded = tok::Tokenizer::loadFromGguf(env, tokenizer, &tokErr);
            }
        }
        if (!loaded) {
            for (const auto& shard : hp.shards) {
                const std::string path = (fs::path(modelDir) / shard.name).string();
                if (tok::Tokenizer::loadFromGguf(path, tokenizer, &tokErr)) {
                    loaded = true;
                    break;
                }
            }
        }
        if (!loaded) {
            std::fprintf(stderr, "a04 generate-qwen4exp: 分词器加载失败: %s\n", tokErr.c_str());
            return a04::kExitRuntimeError;
        }
        std::string encErr;
        if (!tokenizer.encode(prompt, ids, &encErr, true, false) || ids.empty()) {
            std::fprintf(stderr, "a04 generate-qwen4exp: prompt 编码失败: %s\n", encErr.c_str());
            return a04::kExitInvalidUsage;
        }
    } else {
        std::string idsErr;
        if (!readIds(idsPath, &ids, &idsErr)) {
            std::fprintf(stderr, "a04 generate-qwen4exp: %s\n", idsErr.c_str());
            return a04::kExitInvalidUsage;
        }
    }
    }
    if (eosId < 0) {
        eosId = hp.eos_id;  // spec.json tokenizer.eos_id（主模型 248046）
    }

    // H07 tune（编排层）：候选表加载 + 档位解析（prompt token 数；env 可覆盖）+ 表项级
    // override → 生效组合。表/override/ref 的任何问题都在碰设备之前拒收（退出码 2）。
    const bool tuneMode = !tunePath.empty();
    engine::TuneTable tuneTable;
    engine::TuneEntry tuneEntry;
    engine::TuneCombo tuneCombo{};
    std::uint32_t tuneMinTokens = 8;
    std::vector<std::int32_t> tuneRef;
    std::string tuneSizeKeyStr;
    std::string tuneLabel;
    bool tuneFingerprintOk = true;
    const SpecCliEnv specCli = parseSpecCliEnv();
    if (tuneMode) {
        std::string terr;
        if (!engine::loadTuneTable(tunePath, tuneTable, &terr)) {
            std::fprintf(stderr, "a04 generate-qwen4exp: %s\n", terr.c_str());
            return a04::kExitInvalidUsage;
        }
        engine::TuneOverride ov;
        if (!engine::parseTuneOverrideEnv(&ov, &terr)) {
            std::fprintf(stderr, "a04 generate-qwen4exp: %s\n", terr.c_str());
            return a04::kExitInvalidUsage;
        }
        const engine::TuneSize sz =
            ov.hasSize ? ov.size : engine::tuneSizeForTokens(static_cast<std::uint32_t>(ids.size()));
        tuneSizeKeyStr = engine::tuneSizeKey(sz);
        tuneEntry = tuneTable.entries[static_cast<int>(sz)];
        if (!tuneEntry.present) {
            std::fprintf(stderr, "a04 generate-qwen4exp: 候选表没有档位 %s\n", tuneSizeKeyStr.c_str());
            return a04::kExitInvalidUsage;
        }
        tuneLabel = tuneEntry.label;
        // N8：模型/环境指纹——表头记了 fingerprint.spec_md5 时与当前 --spec 文件 MD5 比对；
        // 不符（或读失败）→ stderr 警告 + 强制全关（G10 路径，不采用表的推荐组合）。
        if (!tuneTable.fingerprint.specMd5.empty()) {
            std::string actualMd5;
            std::string ferr;
            if (!engine::tuneFileMd5(specPath, &actualMd5, &ferr)) {
                tuneFingerprintOk = false;
                ov.allOff = true;
                std::fprintf(stderr,
                             "a04 generate-qwen4exp: 警告: 候选表指纹校验读 spec 失败（%s）→ 强制全关（G10 路径）\n",
                             ferr.c_str());
            } else if (!engine::tuneFingerprintMatches(tuneTable, actualMd5)) {
                tuneFingerprintOk = false;
                ov.allOff = true;
                std::fprintf(stderr,
                             "a04 generate-qwen4exp: 警告: 候选表 fingerprint.spec_md5=%s 与当前 spec(%s) 不符 → "
                             "强制全关（G10 路径）\n",
                             tuneTable.fingerprint.specMd5.c_str(), actualMd5.c_str());
            }
        }
        tuneCombo = engine::tuneEffectiveCombo(tuneEntry, ov, &tuneMinTokens);
        if (!tuneRefPath.empty() &&
            !engine::loadTuneRefTokens(tuneRefPath, &tuneRef, &terr)) {
            std::fprintf(stderr, "a04 generate-qwen4exp: %s\n", terr.c_str());
            return a04::kExitInvalidUsage;
        }
    }

    // 3) 设备 / 运行时
    rt::Device device;
    if (!device.available()) {
        std::fprintf(stderr, "a04 generate-qwen4exp: 设备不可用: %s\n", device.reason().c_str());
        return a04::kExitTestFailure;
    }
    rt::BufferPool pool(device);
    rt::PipelineCache cache(device);
    rt::QueueSet queues(device, pool);

    engine::Qwen4expWeights weights;
    engine::OverMemSlotBudget slotBudget;
    std::vector<std::unique_ptr<rt::VESlotPool>> slotPools;  // 批1：load 期建池，转会话共享
    engine::HybridStatus st;
    {
        RT_PROFILE_SCOPE("cmd.weights_load");
        // VC04：ovReq 非空 = 已通过加载前预检，按「预留→填充」加载；为空 =
        // 默认全内存路径，逐位不变。overmem 未请求时传 (nullptr, nullptr) 回到
        // 原 5 参重载路径（off 逐位不变走到实际调用点）。
        // 批1 接入面骨架：overmem 开（ovReq 非空）时传 slot_pools_out —— 生产路径真正
        // 建池；同时要预算出参（load 期反算 N，供 execute 期会话复核）。off 时两者为
        // 空出参，与现状逐位一致。
        st = engine::load_qwen4exp_weights(pool, plan, modelDir, weights, "g09.hybrid",
                                           ovReq,
                                           ovReq != nullptr ? &ovReserve : nullptr,
                                           ovReq != nullptr ? &slotPools : nullptr,
                                           ovReq != nullptr ? &slotBudget : nullptr,
                                           maxCtx);  // B2：load 期按配置（max_ctx）保守估算 S_state/R_inflight
    }
    if (!st.ok()) {
        std::fprintf(stderr, "a04 generate-qwen4exp: 权重加载失败: %s\n", hybridText(st).c_str());
        return exitCodeForLoad(st);
    }
    // 批1：H06 grouped 与超内存槽位路径互斥（未知④）——不支持的组合显式拒绝（不静默
    // 二选一）。只在 overmem 开时检查；off 路径不检查、逐位不变。
    if (ovReq != nullptr) {
        std::string conflictCode, conflictMsg;
        if (engine::qwen4exp_overmem_h06_conflict(true, &conflictCode, &conflictMsg)) {
            std::fprintf(stderr, "a04 generate-qwen4exp: %s: %s\n", conflictCode.c_str(),
                         conflictMsg.c_str());
            engine::release_qwen4exp_weights(pool, &weights);
            return a04::kExitInvalidUsage;
        }
    }
    engine::Qwen4expSession session;
    {
        RT_PROFILE_SCOPE("cmd.session_open");
        st = engine::open_qwen4exp_session(pool, plan, maxCtx, session);
    }
    if (!st.ok()) {
        std::fprintf(stderr, "a04 generate-qwen4exp: 会话创建失败: %s\n", hybridText(st).c_str());
        engine::release_qwen4exp_weights(pool, &weights);
        return exitCodeForRun(st);
    }
    // 批1 接入面骨架：load 期建好的槽位池转共享挂进会话（供 MoE 分派消费面；本批只到
    // 会话持有，moe_experts 本体批3 改）。空数组 = 不改会话。
    engine::qwen4exp_session_attach_slot_pools(session, std::move(slotPools));
    // B1：把 load 期反算的预算对象挂进会话（serve 同款；否则 execute 复核读到默认空对象直接放行）。
    session.slot_budget = slotBudget;
    // 批1：execute 期会话预算复核（未知①）。load 期反算 N 四分项全置 0 = 上界；open 期
    // 拿到真实 S_state 后用同一纯函数口径复核 N，不满足 → 准入拒绝（CapacityExceeded，
    // 带 B_min/缺额）。会话未带预算（守卫关回落 top_k 等分）→ 通过（逐位不变）。
    {
        engine::Qwen4expSessionBudgetInput binput;
        binput.limit_bytes = session.slot_budget.limit_bytes;  // 守卫口径 L（load 期已存）
        binput.w_fix = session.slot_budget.w_fix;  // §6.1 常驻固定权重（load 期 plan 现算）
        binput.s_state = static_cast<std::int64_t>(session.state_bytes);
        // 批4：同步按需读路径（显式同步 env 或槽位不可用）在途读计入 R_inflight；
        // 槽位分派阶段为 0（§6.1）；overmem 关为 0（逐位不变）。
        binput.r_inflight = engine::qwen4exp_overmem_r_inflight(weights, !session.slot_pools.empty());
        st = engine::qwen4exp_session_slot_budget_recheck(session, binput, "g09.hybrid");
        if (!st.ok()) {
            std::fprintf(stderr, "a04 generate-qwen4exp: 会话预算复核拒绝: %s\n",
                         hybridText(st).c_str());
            engine::release_qwen4exp_session(pool, &session);
            engine::release_qwen4exp_weights(pool, &weights);
            return exitCodeForRun(st);
        }
    }
    if (!st.ok()) {
        std::fprintf(stderr, "a04 generate-qwen4exp: 会话创建失败: %s\n", hybridText(st).c_str());
        engine::release_qwen4exp_weights(pool, &weights);
        return exitCodeForRun(st);
    }

    std::signal(SIGINT, handleSigint);
    g_interrupted = 0;
    engine::Qwen4expGenerateResult result;
    if (tuneMode) {
        // tune 编排：每次生成开一个全新会话（同一批已加载权重复用）；组合 env 由
        // runTunedWithFallback 写入（tuneApplyCombo）。H03 开关在进程内首次读取后缓存，
        // 每次跑之前用 H03 既有公开钩子 h03_set_switch(-1) 复位为「按 env 读取」，
        // 使同一进程内多次不同组合的运行真实反映 env；其余开关在各调用点现读 env。
        std::string lastFinish = "length";
        auto runOnce = [&](const engine::TuneCombo& combo, std::uint32_t minTokens,
                           std::vector<std::int32_t>* toks, std::string* rerr) -> bool {
            (void)combo;
            (void)minTokens;
            for (int i = 0; i < 5; ++i) {
                engine::h03_set_switch(static_cast<engine::H03Switch>(i), -1);
            }
            RT_PROFILE_SCOPE("cmd.generate");
            engine::Qwen4expSession s;
            engine::HybridStatus ost = engine::open_qwen4exp_session(pool, plan, maxCtx, s);
            if (!ost.ok()) {
                *rerr = "session 创建失败: " + hybridText(ost);
                return false;
            }
            engine::Qwen4expGenerateResult r;
            if (specCli.specOn) {
                // I07：--tune 与投机同开——tune 组合 env 由 runTunedWithFallback 写入，
                // 生成走投机路径（贪心硬门：token 与关闭态逐 id 一致，否则 tune 对拍判失配降级）。
                engine::Qwen4expSpecResult spec;
                engine::Qwen4expIntStats stats;
                ost = generateSpecCli(cache, queues, pool, plan, weights, s, ids, maxTokens,
                                      static_cast<std::int32_t>(eosId), false, specCli, spec,
                                      stats, []() { return g_interrupted != 0; });
                engine::release_qwen4exp_session(pool, &s);
                if (!ost.ok()) {
                    *rerr = "投机生成失败: " + hybridText(ost);
                    return false;
                }
                lastFinish = spec.finish_reason;
                *toks = std::move(spec.tokens);
                return true;
            }
            ost = engine::generate_qwen4exp(cache, queues, pool, plan, weights, s, ids.data(),
                                            static_cast<std::uint32_t>(ids.size()),
                                            static_cast<std::int32_t>(eosId), maxTokens, false, r,
                                            []() { return g_interrupted != 0; });
            engine::release_qwen4exp_session(pool, &s);
            if (!ost.ok()) {
                *rerr = "生成失败: " + hybridText(ost);
                return false;
            }
            lastFinish = r.finish_reason;
            *toks = std::move(r.tokens);
            return true;
        };
        bool tuneOk = true;
        std::string terr;
        engine::TuneRunOutcome outcome = engine::runTunedWithFallback(
            runOnce, tuneCombo, tuneMinTokens, tuneRef, &tuneOk, &terr);
        if (!tuneOk) {
            std::fprintf(stderr, "a04 generate-qwen4exp: tune 生成失败: %s\n", terr.c_str());
            engine::release_qwen4exp_session(pool, &session);
            engine::release_qwen4exp_weights(pool, &weights);
            return a04::kExitTestFailure;
        }
        result.prompt_tokens = static_cast<std::uint32_t>(ids.size());
        result.tokens = std::move(outcome.tokens);
        result.finish_reason = lastFinish;
        std::fprintf(stderr,
                     "a04 generate-qwen4exp: tune size=%s label=%s combo=%s min_tokens=%u "
                     "fallback=%d compared=%zu first_diff=%lld detail=\"%s\"\n",
                     tuneSizeKeyStr.c_str(), tuneLabel.c_str(),
                     engine::tuneComboName(tuneCombo).c_str(), tuneMinTokens,
                     outcome.fallback ? 1 : 0, outcome.compared,
                     static_cast<long long>(outcome.firstDiff), outcome.detail.c_str());
        if (!tuneReportPath.empty()) {
            std::ofstream rf(tuneReportPath, std::ios::binary | std::ios::trunc);
            if (!rf) {
                std::fprintf(stderr, "a04 generate-qwen4exp: 无法写 tune 报告: %s\n",
                             tuneReportPath.c_str());
                engine::release_qwen4exp_session(pool, &session);
                engine::release_qwen4exp_weights(pool, &weights);
                return a04::kExitTestFailure;
            }
            auto esc = [](const std::string& v) {
                std::string o;
                for (const char c : v) {
                    if (c == '"' || c == '\\') o.push_back('\\');
                    o.push_back(c);
                }
                return o;
            };
            rf << "{\n";
            rf << "  \"size\": \"" << tuneSizeKeyStr << "\",\n";
            rf << "  \"label\": \"" << esc(tuneLabel) << "\",\n";
            rf << "  \"combo\": \"" << engine::tuneComboName(tuneCombo) << "\",\n";
            rf << "  \"combo_env\": \"" << engine::tuneComboEnvString(tuneCombo) << "\",\n";
            rf << "  \"min_tokens\": " << tuneMinTokens << ",\n";
            rf << "  \"fingerprint_ok\": " << (tuneFingerprintOk ? "true" : "false") << ",\n";
            rf << "  \"fallback\": " << (outcome.fallback ? "true" : "false") << ",\n";
            rf << "  \"from_baseline_run\": " << (outcome.fromBaselineRun ? "true" : "false")
               << ",\n";
            rf << "  \"compared\": " << outcome.compared << ",\n";
            rf << "  \"first_diff\": " << outcome.firstDiff << ",\n";
            rf << "  \"detail\": \"" << esc(outcome.detail) << "\",\n";
            rf << "  \"ref_source\": \""
               << (!tuneRefPath.empty() ? "file" : "baseline-run") << "\"\n";
            rf << "}\n";
            rf.flush();
            if (!rf) {
                std::fprintf(stderr, "a04 generate-qwen4exp: tune 报告写入失败: %s\n",
                             tuneReportPath.c_str());
                engine::release_qwen4exp_session(pool, &session);
                engine::release_qwen4exp_weights(pool, &weights);
                return a04::kExitTestFailure;
            }
        }
    } else if (specCli.specOn) {
        // I07 CLI 投机接线：QWEN4EXP_SPEC=1 → int 驱动层（选源/胶水/接受路径/自适应）。
        RT_PROFILE_SCOPE("cmd.generate");
        engine::Qwen4expSpecResult spec;
        engine::Qwen4expIntStats stats;
        st = generateSpecCli(cache, queues, pool, plan, weights, session, ids, maxTokens,
                             static_cast<std::int32_t>(eosId), false, specCli, spec, stats,
                             []() { return g_interrupted != 0; });
        if (!st.ok()) {
            std::fprintf(stderr, "a04 generate-qwen4exp: 投机生成失败: %s\n", hybridText(st).c_str());
            engine::release_qwen4exp_session(pool, &session);
            engine::release_qwen4exp_weights(pool, &weights);
            return exitCodeForRun(st);
        }
        result.prompt_tokens = spec.prompt_tokens;
        result.tokens = std::move(spec.tokens);
        result.finish_reason = spec.finish_reason;
    } else {
        RT_PROFILE_SCOPE("cmd.generate");
        // I07：关闭态（SPEC 关）也打一行观测量汇总（generate_wall = 生成循环墙钟，不含权重
        // 加载），供对比矩阵与 --tune 基线口径使用；行为与 G10 原路径逐位相同。
        // K03（默认关）：QWEN4EXP_K03_LOGITS_OUT=<path> 时收集并写出每步 logits（对拍用）。
        // 不设该 env 时 collect_logits=false，调用与 main 完全一致。
        const char* k03LogitsOut = std::getenv("QWEN4EXP_K03_LOGITS_OUT");
        const bool k03CollectLogits = (k03LogitsOut != nullptr && k03LogitsOut[0] != '\0');
        {
            const engine::k03::PrecisionSwitches ps = engine::k03::precision_switches();
            if (ps.any() || k03CollectLogits) {
                std::fprintf(stderr,
                             "a04 generate-qwen4exp: k03 precision switches: kv_f16=%d idx_f16=%d "
                             "ssm_f16=%d hc_f16=%d logits_out=%d\n",
                             ps.kv_f16 ? 1 : 0, ps.idx_f16 ? 1 : 0, ps.ssm_f16 ? 1 : 0,
                             ps.hc_f16 ? 1 : 0, k03CollectLogits ? 1 : 0);
            }
        }
        const auto genT0 = std::chrono::steady_clock::now();
        st = engine::generate_qwen4exp(cache, queues, pool, plan, weights, session, ids.data(),
                                       static_cast<std::uint32_t>(ids.size()),
                                       static_cast<std::int32_t>(eosId), maxTokens,
                                       k03CollectLogits, result,
                                       []() { return g_interrupted != 0; });
        const double genWall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - genT0).count();
        // K03：每步 logits 二进制落盘（小端）：magic "K03L"[4] u32 version=1 u32 steps u32 vocab
        // u32 prompt_len i32 prompt_ids[prompt_len] f32 logits[steps*vocab]。
        if (st.ok() && k03CollectLogits) {
            std::ofstream lf(k03LogitsOut, std::ios::binary | std::ios::trunc);
            bool wok = static_cast<bool>(lf);
            auto put32 = [&](std::uint32_t v) {
                lf.write(reinterpret_cast<const char*>(&v), 4);
            };
            if (wok) {
                lf.write("K03L", 4);
                put32(1u);
                put32(static_cast<std::uint32_t>(result.step_logits.size()));
                put32(static_cast<std::uint32_t>(plan.hparams().n_vocab));
                put32(static_cast<std::uint32_t>(result.prompt_ids.size()));
                for (std::int32_t id : result.prompt_ids) {
                    lf.write(reinterpret_cast<const char*>(&id), 4);
                }
                for (const auto& row : result.step_logits) {
                    lf.write(reinterpret_cast<const char*>(row.data()),
                             static_cast<std::streamsize>(row.size() * sizeof(float)));
                }
                wok = static_cast<bool>(lf);
            }
            if (!wok) {
                std::fprintf(stderr, "a04 generate-qwen4exp: 无法写 K03 logits 文件: %s\n",
                             k03LogitsOut);
                engine::release_qwen4exp_session(pool, &session);
                engine::release_qwen4exp_weights(pool, &weights);
                return a04::kExitTestFailure;
            }
        }
        if (st.ok()) {
            std::fprintf(stderr,
                         "a04 generate-qwen4exp: gen source=off accept_mode=- k=0 emitted=%zu "
                         "finish=%s generate_wall=%.4f\n",
                         result.tokens.size(), result.finish_reason.c_str(), genWall);
        }
        if (!st.ok()) {
            std::fprintf(stderr, "a04 generate-qwen4exp: 生成失败: %s\n", hybridText(st).c_str());
            engine::release_qwen4exp_session(pool, &session);
            engine::release_qwen4exp_weights(pool, &weights);
            return exitCodeForRun(st);
        }
    }

    // 4) JSONL 输出（与 F07 `a04 generate` 同格式）
    {
    RT_PROFILE_SCOPE("cmd.output");
    std::ofstream fileOut;
    std::ostream* os = &std::cout;
    if (!outPath.empty()) {
        fileOut.open(outPath, std::ios::binary | std::ios::trunc);
        if (!fileOut) {
            std::fprintf(stderr, "a04 generate-qwen4exp: 无法写输出文件: %s\n", outPath.c_str());
            engine::release_qwen4exp_session(pool, &session);
            engine::release_qwen4exp_weights(pool, &weights);
            return a04::kExitTestFailure;
        }
        os = &fileOut;
    }
    for (std::size_t i = 0; i < result.tokens.size(); ++i) {
        *os << "{\"step\":" << i << ",\"token\":" << result.tokens[i] << "}\n";
    }
    *os << "{\"usage\":{\"prompt_tokens\":" << result.prompt_tokens
        << ",\"completion_tokens\":" << result.tokens.size()
        << ",\"finish_reason\":\"" << result.finish_reason << "\"}}\n";
    os->flush();

    engine::release_qwen4exp_session(pool, &session);
    engine::release_qwen4exp_weights(pool, &weights);
    }
    if (result.finish_reason == "cancelled") return a04::kExitTestFailure;
    return a04::kExitOk;
}

}  // namespace qwen4exp
}  // namespace a04
