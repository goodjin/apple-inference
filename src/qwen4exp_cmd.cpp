// src/qwen4exp_cmd.cpp —— `a04 generate-qwen4exp` 实现（G09）。
#include "qwen4exp_cmd.hpp"

#include "exit_codes.h"
#include "qwen4exp.hpp"
#include "qwen4exp_hc.hpp"
#include "qwen4exp_plan.hpp"
#include "qwen4exp_tune.hpp"
#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "tokenizer.hpp"
#include "profile.hpp"

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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
                 "        [--tune <table.json>] [--tune-ref <jsonl>] [--tune-report <json>]\n",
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

}  // namespace

int generateMain(int argc, char** argv) {
    // H01 插桩（QWEN4EXP_PROFILE=1 才生效）：AutoDump 在任意 return 路径上落盘。
    rt::profile::AutoDump prof_auto_dump;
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
    engine::HybridStatus st;
    {
        RT_PROFILE_SCOPE("cmd.weights_load");
        st = engine::load_qwen4exp_weights(pool, plan, modelDir, weights);
    }
    if (!st.ok()) {
        std::fprintf(stderr, "a04 generate-qwen4exp: 权重加载失败: %s\n", hybridText(st).c_str());
        return exitCodeForLoad(st);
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
    } else {
        RT_PROFILE_SCOPE("cmd.generate");
        st = engine::generate_qwen4exp(cache, queues, pool, plan, weights, session, ids.data(),
                                       static_cast<std::uint32_t>(ids.size()),
                                       static_cast<std::int32_t>(eosId), maxTokens, false, result,
                                       []() { return g_interrupted != 0; });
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
