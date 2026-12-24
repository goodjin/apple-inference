// src/generate_cmd.cpp —— `a04 generate` 子命令实现（卡 F07.greedy.01）。
#include "generate_cmd.hpp"

#include "compile_cmd.hpp"
#include "exit_codes.h"
#include "greedy.hpp"
#include "json.hpp"
#include "plan.hpp"

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace a04 {
namespace generate {

namespace {

namespace fs = std::filesystem;
using compiler::json::Value;

// SIGINT 标志（generateMain 安装处理器；runGenerate 的 shouldCancel 由
// generateMain 注入读取本标志的 lambda）。
volatile std::sig_atomic_t g_interrupted = 0;

void handleSigint(int) { g_interrupted = 1; }

bool parseInt64(const std::string& text, std::int64_t* out) {
    if (text.empty()) {
        return false;
    }
    std::size_t i = 0;
    bool neg = false;
    if (text[0] == '-' || text[0] == '+') {
        neg = text[0] == '-';
        i = 1;
        if (text.size() == 1) {
            return false;
        }
    }
    std::int64_t value = 0;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (c < '0' || c > '9') {
            return false;
        }
        const int d = c - '0';
        if (value > (9223372036854775807LL - d) / 10) {
            return false;
        }
        value = value * 10 + d;
    }
    *out = neg ? -value : value;
    return true;
}

std::string trim(const std::string& s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return s.substr(b, e - b);
}

// 读 --ids（每行一个整数；"-" = stdin）。任何非整数/越界/空输入 → false。
bool readIds(const std::string& path, std::vector<std::uint32_t>* ids, std::string* error) {
    std::istream* in = nullptr;
    std::ifstream file;
    if (path == "-") {
        in = &std::cin;
    } else {
        file.open(path);
        if (!file) {
            *error = "无法打开 ids 文件: " + path;
            return false;
        }
        in = &file;
    }
    std::string line;
    std::size_t lineNo = 0;
    while (std::getline(*in, line)) {
        ++lineNo;
        const std::string t = trim(line);
        if (t.empty()) {
            continue;
        }
        std::int64_t v = 0;
        if (!parseInt64(t, &v) || v < 0 || v > 2147483647LL) {
            *error = "ids 第 " + std::to_string(lineNo) + " 行不是合法 token id: '" + t + "'";
            return false;
        }
        ids->push_back(static_cast<std::uint32_t>(v));
    }
    if (ids->empty()) {
        *error = "ids 为空（空输入：本模型 add_bos=False，不暗补）";
        return false;
    }
    return true;
}

// 从 spec.json 读 tokenizer.eos_id：缺失/null/非整数 → false（调用方要求显式
// --eos-id，否则退出 2）。
bool readSpecEosId(const std::string& specPath, std::int64_t* eosId, std::string* error) {
    std::ifstream in(specPath, std::ios::binary);
    if (!in) {
        *error = "无法打开 spec.json: " + specPath;
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    Value root;
    const compiler::json::ParseStatus ps = compiler::json::parse(text, &root);
    if (!ps.ok) {
        *error = "spec.json 解析失败: " + ps.message + " @ " + std::to_string(ps.offset);
        return false;
    }
    const Value* tokenizer = root.find("tokenizer");
    if (tokenizer == nullptr || !tokenizer->isObject()) {
        return false;
    }
    const Value* eos = tokenizer->find("eos_id");
    if (eos == nullptr || !eos->isNumber() || !eos->isInteger || eos->intValue < 0) {
        return false;
    }
    *eosId = eos->intValue;
    return true;
}

std::string planCodeName(compiler::plan::Code code) {
    return compiler::plan::to_string(code);
}

// Plan 错误 → 退出码（§4.7）：完整性/版本/模型不匹配 → 3；IO → 4。
int planErrorExitCode(compiler::plan::Code code) {
    switch (code) {
        case compiler::plan::Code::BadMagic:
        case compiler::plan::Code::UnknownVersion:
        case compiler::plan::Code::Corrupted:
        case compiler::plan::Code::ModelMismatch:
        case compiler::plan::Code::InvalidArgument:
            return a04::kExitRuntimeError;
        case compiler::plan::Code::IoError:
            return a04::kExitTestFailure;
        case compiler::plan::Code::Ok:
            return a04::kExitOk;
    }
    return a04::kExitRuntimeError;
}

int denseErrorExitCode(engine::GreedyCode code) {
    switch (code) {
        case engine::GreedyCode::InvalidArgument:
            return a04::kExitRuntimeError;  // 模型/spec/张量被拒 → 3
        case engine::GreedyCode::IoError:
        case engine::GreedyCode::RuntimeError:
        case engine::GreedyCode::Cancelled:
            return a04::kExitTestFailure;  // 运行时/IO/取消 → 4
        case engine::GreedyCode::Ok:
            return a04::kExitOk;
    }
    return a04::kExitTestFailure;
}

std::string greedyText(const engine::GreedyStatus& st) {
    return std::string("code=") + engine::to_string(st.code) + " stage='" + st.stage +
           "' object='" + st.object + "' message='" + st.message + "'";
}

void writeTokenLine(std::ostream& os, const engine::GeneratedToken& t, bool withTopK) {
    Value obj = Value::object();
    obj.set("step", Value::integer(t.step));
    obj.set("token", Value::integer(t.token));
    if (withTopK) {
        Value top = Value::array();
        for (const engine::TopKEntry& e : t.logits_top) {
            Value pair = Value::array();
            pair.push(Value::integer(e.token));
            pair.push(Value::number(static_cast<double>(e.score)));
            top.push(std::move(pair));
        }
        obj.set("logits_top", std::move(top));
    }
    os << compiler::json::serialize(obj, false) << "\n";
    os.flush();
}

void writeUsageLine(std::ostream& os, const engine::GenerateOutcome& outcome) {
    Value usage = Value::object();
    usage.set("prompt_tokens", Value::integer(outcome.prompt_tokens));
    usage.set("completion_tokens", Value::integer(outcome.completion_tokens));
    usage.set("finish_reason", Value::string(outcome.finish_reason));
    Value obj = Value::object();
    obj.set("usage", std::move(usage));
    os << compiler::json::serialize(obj, false) << "\n";
    os.flush();
}

}  // namespace

int runGenerate(const GenerateRequest& req, std::ostream& out, std::ostream& err) {
    // 1) 用法校验（退出码 2）。
    if (req.planDir.empty()) {
        err << "a04 generate: 缺少 --plan-dir\n";
        return a04::kExitInvalidUsage;
    }
    if (req.modelPath.empty()) {
        err << "a04 generate: 缺少 --model\n";
        return a04::kExitInvalidUsage;
    }
    if (req.idsPath.empty()) {
        err << "a04 generate: 缺少 --ids\n";
        return a04::kExitInvalidUsage;
    }
    if (req.maxTokens == 0) {
        err << "a04 generate: --max-tokens 必须 >= 1\n";
        return a04::kExitInvalidUsage;
    }
    std::error_code ec;
    const std::string specPath =
        req.specPath.empty() ? (fs::path(req.planDir) / "spec.json").string() : req.specPath;
    if (!fs::is_regular_file(specPath, ec) || ec) {
        err << "a04 generate: spec.json 不存在: " << specPath << "\n";
        return a04::kExitInvalidUsage;
    }
    if (!fs::is_regular_file(req.modelPath, ec) || ec) {
        err << "a04 generate: 模型文件不存在: " << req.modelPath << "\n";
        return a04::kExitInvalidUsage;
    }

    // 2) 输入 token IDs（raw token IDs；空输入 → 2）。
    std::vector<std::uint32_t> ids;
    std::string idsError;
    if (!readIds(req.idsPath, &ids, &idsError)) {
        err << "a04 generate: " << idsError << "\n";
        return a04::kExitInvalidUsage;
    }

    // 3) eos_id：--eos-id 优先；缺省取 spec.json tokenizer.eos_id；缺失 → 2。
    std::int64_t eosId = req.eosId;
    if (eosId < 0) {
        std::string eosError;
        if (!readSpecEosId(specPath, &eosId, &eosError)) {
            if (!eosError.empty()) {
                err << "a04 generate: " << eosError << "\n";
                return a04::kExitInvalidUsage;
            }
            err << "a04 generate: spec.json 无 tokenizer.eos_id，必须显式 --eos-id\n";
            return a04::kExitInvalidUsage;
        }
    }

    // 4) Plan 取法（B4）：调内部 compile（幂等）确保 <plan-dir> 有 prefill 与
    //    decode 两份 Plan；缺哪份补哪份，失败码按 §4.7 传播。
    const a04::compile::CompileOutcome comp =
        a04::compile::compile(specPath, req.modelPath, req.planDir);
    if (comp.exitCode != a04::kExitOk) {
        err << "a04 generate: compile 失败: " << comp.error << "\n";
        return comp.exitCode;
    }

    // 5) 加载两份 Plan 并校验 phase / model_sha256 一致（不一致 → 3）。
    const std::string prefillPath =
        req.planPrefill.empty() ? comp.summary.prefillPlan : req.planPrefill;
    const std::string decodePath =
        req.planDecode.empty() ? comp.summary.decodePlan : req.planDecode;
    if (!fs::is_regular_file(prefillPath, ec) || ec) {
        err << "a04 generate: prefill Plan 不存在: " << prefillPath << "\n";
        return a04::kExitInvalidUsage;
    }
    if (!fs::is_regular_file(decodePath, ec) || ec) {
        err << "a04 generate: decode Plan 不存在: " << decodePath << "\n";
        return a04::kExitInvalidUsage;
    }
    compiler::plan::PlanDocument preDoc;
    compiler::plan::PlanDocument decDoc;
    {
        const compiler::plan::Status ps = compiler::plan::load_file(prefillPath, &preDoc);
        if (!ps.ok()) {
            err << "a04 generate: prefill Plan 加载失败 [" << planCodeName(ps.code) << "] "
                << ps.object << ": " << ps.message << "\n";
            return planErrorExitCode(ps.code);
        }
        if (preDoc.phase != "prefill") {
            err << "a04 generate: " << prefillPath << " 不是 prefill Plan（phase=" << preDoc.phase
                << "）\n";
            return a04::kExitRuntimeError;
        }
        const compiler::plan::Status ds =
            compiler::plan::load_file(decodePath, &decDoc, preDoc.modelSha256);
        if (!ds.ok()) {
            err << "a04 generate: decode Plan 加载失败 [" << planCodeName(ds.code) << "] "
                << ds.object << ": " << ds.message << "\n";
            return planErrorExitCode(ds.code);
        }
        if (decDoc.phase != "decode") {
            err << "a04 generate: " << decodePath << " 不是 decode Plan（phase=" << decDoc.phase
                << "）\n";
            return a04::kExitRuntimeError;
        }
        if (decDoc.modelSha256 != preDoc.modelSha256) {
            err << "a04 generate: prefill 与 decode Plan 的 model_sha256 不一致\n";
            return a04::kExitRuntimeError;
        }
    }

    // 6) 打开 generator（加载权重、28 个 KvSession、decode 缓冲）。
    engine::GreedyGenerator gen;
    engine::GreedyStatus gst = gen.open(specPath, req.modelPath);
    if (!gst.ok()) {
        err << "a04 generate: open 失败: " << greedyText(gst) << "\n";
        return denseErrorExitCode(gst.code);
    }

    // 7) 输出流（--out 或 stdout）。
    std::ofstream fileOut;
    std::ostream* os = &out;
    if (!req.outPath.empty()) {
        fileOut.open(req.outPath, std::ios::binary | std::ios::trunc);
        if (!fileOut) {
            err << "a04 generate: 无法写输出文件: " << req.outPath << "\n";
            return a04::kExitTestFailure;
        }
        os = &fileOut;
    }

    // 8) generate。
    engine::GenerateOptions opt;
    opt.max_tokens = req.maxTokens;
    opt.eos_id = eosId;
    opt.ignore_eos = req.ignoreEos;
    opt.top_k = req.topK;
    opt.should_cancel = req.shouldCancel;
    engine::GenerateOutcome outcome;
    gst = gen.generate(ids, opt, &outcome);
    if (!gst.ok()) {
        err << "a04 generate: generate 失败: " << greedyText(gst) << "\n";
        return gst.code == engine::GreedyCode::InvalidArgument
                   ? a04::kExitInvalidUsage
                   : a04::kExitTestFailure;
    }

    // 9) JSONL：每行 {step, token[, logits_top]}；末行 {usage:{...}}。
    for (const engine::GeneratedToken& t : outcome.tokens) {
        writeTokenLine(*os, t, req.topK > 0);
    }
    writeUsageLine(*os, outcome);
    if (fileOut) {
        fileOut.flush();
    }
    if (outcome.finish_reason == "cancelled") {
        return a04::kExitTestFailure;  // 用户取消 → 4（§4.7）
    }
    return a04::kExitOk;
}

namespace {

void printUsage(const char* program) {
    std::fprintf(stderr,
                 "usage: %s generate --plan-dir <dir> --model <model.gguf> --ids <ids.txt|-> "
                 "--max-tokens <N>\n"
                 "                 [--spec <spec.json>] [--eos-id <id>] [--ignore-eos] "
                 "[--top-k <K>]\n"
                 "                 [--out <jsonl>] [--plan-prefill <path>] "
                 "[--plan-decode <path>]\n",
                 program);
}

}  // namespace

int generateMain(int argc, char** argv) {
    GenerateRequest req;
    bool havePlanDir = false;
    bool haveModel = false;
    bool haveSpec = false;
    bool haveIds = false;
    bool haveOut = false;
    bool havePre = false;
    bool haveDec = false;
    bool haveMaxTokens = false;
    bool haveEos = false;
    bool haveTopK = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto take = [&](std::string* dst, bool* flag) -> bool {
            if (*flag) {
                std::fprintf(stderr, "a04 generate: 选项 %.*s 重复\n",
                             static_cast<int>(arg.size()), arg.data());
                return false;
            }
            if (i + 1 >= argc) {
                std::fprintf(stderr, "a04 generate: 选项 %.*s 缺参数\n",
                             static_cast<int>(arg.size()), arg.data());
                return false;
            }
            *dst = argv[++i];
            *flag = true;
            return true;
        };
        auto takeUint = [&](std::uint32_t* dst, bool* flag, std::uint32_t lo,
                            std::uint32_t hi) -> bool {
            if (*flag) {
                std::fprintf(stderr, "a04 generate: 选项 %.*s 重复\n",
                             static_cast<int>(arg.size()), arg.data());
                return false;
            }
            if (i + 1 >= argc) {
                std::fprintf(stderr, "a04 generate: 选项 %.*s 缺参数\n",
                             static_cast<int>(arg.size()), arg.data());
                return false;
            }
            const std::string v = argv[++i];
            std::int64_t parsed = 0;
            if (!parseInt64(v, &parsed) || parsed < static_cast<std::int64_t>(lo) ||
                parsed > static_cast<std::int64_t>(hi)) {
                std::fprintf(stderr, "a04 generate: %.*s 非法: '%s'\n",
                             static_cast<int>(arg.size()), arg.data(), v.c_str());
                return false;
            }
            *dst = static_cast<std::uint32_t>(parsed);
            *flag = true;
            return true;
        };
        bool ok = true;
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return a04::kExitOk;
        } else if (arg == "--plan-dir") {
            ok = take(&req.planDir, &havePlanDir);
        } else if (arg == "--model") {
            ok = take(&req.modelPath, &haveModel);
        } else if (arg == "--spec") {
            ok = take(&req.specPath, &haveSpec);
        } else if (arg == "--ids") {
            ok = take(&req.idsPath, &haveIds);
        } else if (arg == "--out") {
            ok = take(&req.outPath, &haveOut);
        } else if (arg == "--plan-prefill") {
            ok = take(&req.planPrefill, &havePre);
        } else if (arg == "--plan-decode") {
            ok = take(&req.planDecode, &haveDec);
        } else if (arg == "--max-tokens") {
            ok = takeUint(&req.maxTokens, &haveMaxTokens, 1u, 2147483647u);
        } else if (arg == "--eos-id") {
            if (haveEos) {
                std::fprintf(stderr, "a04 generate: 选项 --eos-id 重复\n");
                ok = false;
            } else if (i + 1 >= argc) {
                std::fprintf(stderr, "a04 generate: 选项 --eos-id 缺参数\n");
                ok = false;
            } else {
                const std::string v = argv[++i];
                std::int64_t parsed = 0;
                if (!parseInt64(v, &parsed) || parsed < 0 || parsed > 2147483647LL) {
                    std::fprintf(stderr, "a04 generate: --eos-id 非法: '%s'\n", v.c_str());
                    ok = false;
                } else {
                    req.eosId = parsed;
                    haveEos = true;
                }
            }
        } else if (arg == "--top-k") {
            ok = takeUint(&req.topK, &haveTopK, 1u, 1048576u);
        } else if (arg == "--ignore-eos") {
            req.ignoreEos = true;
        } else {
            std::fprintf(stderr, "a04 generate: 未知选项 '%.*s'\n",
                         static_cast<int>(arg.size()), arg.data());
            printUsage(argv[0]);
            return a04::kExitInvalidUsage;
        }
        if (!ok) {
            printUsage(argv[0]);
            return a04::kExitInvalidUsage;
        }
    }
    if (!havePlanDir || !haveModel || !haveIds || !haveMaxTokens) {
        std::fprintf(stderr,
                     "a04 generate: 缺少必需选项（--plan-dir/--model/--ids/--max-tokens）\n");
        printUsage(argv[0]);
        return a04::kExitInvalidUsage;
    }

    // SIGINT → 取消标志（在安全点停下，finish_reason="cancelled"，退出码 4）。
    g_interrupted = 0;
    std::signal(SIGINT, handleSigint);
    req.shouldCancel = []() { return g_interrupted != 0; };

    const int rc = runGenerate(req, std::cout, std::cerr);
    return rc;
}

}  // namespace generate
}  // namespace a04
