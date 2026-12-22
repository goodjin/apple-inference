// tests/engine/f07_greedy_test.cpp —— F07.greedy.01（确定性最大值 + 停止条件
// + generate 入口）的自测。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§1.4（generate 入口、参数、
// raw token IDs、--eos-id 缺省、JSONL、退出码）、§4.7（退出码唯一表 0/2/3/4）、
// §8.1（argmax 并列取最小 id；停止条件 eos/length/cancel；consumed_ids 与
// pending_token 分开）、§8.3（128 步对拍）、§9.1（判据层级）、§14.6/§14.7
// （小模型 KV 实测：eos 65512、rms_eps≈1e-6、freq_base 1e6）。
//
// 用例清单（7 条）：
//   1. argmax_ties      纯逻辑：argmax 并列取最小 id（含全等/负数/单元素）；
//                       top-k 分数降序、同分 id 升序、k 越界/0；GreedyState
//                       append_token 把 pending 移入 consumed。
//   2. loop_logic       纯逻辑 generate 循环（注入假 logits 回调）：EOS 停
//                       （finish eos，不输出 eos token）；ignore_eos 跑满；
//                       max_tokens 限长（finish length）；取消（finish
//                       cancelled，安全点）；consumed/pending 分开；top_k
//                       填充；非法参数拒收。
//   3. generator_contract  GPU 生成器契约：非法路径拒收；open/close/重开；
//                       prefill 空 ids / decode 前未 prefill 拒收；prefill
//                       hello → argmax 4229（case_hello 期望）；reset 后可重
//                       跑；device/deviceKey 非空（真实 Metal 后端证明）。
//   4. greedy_128_v2     **V2 核心**：prompt_ids=[12149,5157,264,881]，
//                       max_tokens=128，ignore_eos=true（fixture eos_policy：
//                       参照遇 EOS 不停）→ 128 个 token 与 sampled_ids 逐个
//                       相同（无容差）；每步采样 score 与 argmax_values 的差
//                       作 sanity 打印；并核 hello→4229、capital→264。
//   5. cli_jsonl         runGenerate：4 步 JSONL 逐行可解析（step/token +
//                       末行 usage）；--out 与 stdout 逐字节相同；--top-k 3
//                       的 logits_top 首项 = token、分数降序、同分 id 升序；
//                       --eos-id 命中 → finish eos（0 token）；--ignore-eos
//                       --max-tokens 4 → finish length。
//   6. cli_errors        退出码：空 ids / 非法 ids / 缺文件 / 缺 eos（spec 无
//                       tokenizer.eos_id 且未给 --eos-id）→ 2；给 --eos-id 后
//                       成功；Plan 覆盖 phase 不符 / 损坏 → 3；覆盖文件不存在
//                       → 2；generateMain 缺参数 / 未知选项 → 2，--help → 0。
//   7. cancel            注入取消回调（generator 直调 + runGenerate）→ 已生成
//                       token 保留、finish_reason="cancelled"、退出码 4；取消后
//                       新会话重跑前 N 步 token 一致（无污染）；真实 SIGINT
//                       子进程 → 退出码 4、JSONL 末行 cancelled。
//
// 模型/spec：默认小模型路径 + `python -m gguf.spec_export` 现导 spec.json 到
// 临时目录；可用 F07_MODEL / F07_SPEC / F07_PYTHON 覆盖。
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "generate_cmd.hpp"
#include "greedy.hpp"
#include "json.hpp"
#include "plan.hpp"

#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "exit_codes.h"

namespace {

namespace fs = std::filesystem;
using compiler::json::Value;

constexpr const char* kDefaultModel =
    "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf";
constexpr const char* kDefaultPython = "/Users/good/local-ai/envs/qwen3.8/bin/python";
constexpr std::int64_t kEosId = 65512;

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure) {
    ++g_ran;
    if (passed) {
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    std::fflush(stdout);
}

std::string greedyText(const engine::GreedyStatus& st) {
    return std::string("code=") + engine::to_string(st.code) + " stage='" + st.stage +
           "' object='" + st.object + "' message='" + st.message + "'";
}

bool readFileBytes(const fs::path& path, std::string* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) {
        return false;
    }
    in.seekg(0, std::ios::beg);
    out->resize(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(out->data(), static_cast<std::streamsize>(size));
        if (in.gcount() != static_cast<std::streamsize>(size)) {
            return false;
        }
    }
    return true;
}

bool writeFileBytes(const fs::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

bool runCommand(const std::string& command) {
    const int rc = std::system(command.c_str());
    return rc != -1 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0;
}

struct ModelPaths {
    std::string model;
    std::string spec;
    fs::path tempDir;
    bool available = false;
    std::string note;
};

ModelPaths prepareModelPaths() {
    ModelPaths p;
    const char* envModel = std::getenv("F07_MODEL");
    p.model = envModel != nullptr ? envModel : kDefaultModel;
    const char* envSpec = std::getenv("F07_SPEC");
    std::error_code ec;
    if (envSpec != nullptr && envSpec[0] != '\0') {
        p.spec = envSpec;
    } else {
        std::string python = kDefaultPython;
        const char* envPython = std::getenv("F07_PYTHON");
        if (envPython != nullptr && envPython[0] != '\0') {
            python = envPython;
        }
        if (!fs::exists(python)) {
            python = "python3";
        }
        if (!fs::exists(p.model, ec)) {
            p.note = "模型不存在: " + p.model;
            return p;
        }
        p.tempDir = fs::temp_directory_path() /
                    ("f07_greedy_" + std::to_string(static_cast<long>(::getpid())));
        fs::create_directories(p.tempDir, ec);
        if (ec) {
            p.note = "临时目录创建失败: " + ec.message();
            return p;
        }
        const fs::path specPath = p.tempDir / "spec.json";
        const std::string cmd = "cd \"" + std::string(F07_REPO_ROOT) + "\" && \"" + python +
                                "\" -m gguf.spec_export \"" + p.model + "\" --out \"" +
                                specPath.string() + "\" >/dev/null 2>&1";
        if (!runCommand(cmd)) {
            p.note = "spec.json 导出失败（python -m gguf.spec_export）";
            return p;
        }
        p.spec = specPath.string();
    }
    if (!fs::exists(p.model, ec)) {
        p.note = "模型不存在: " + p.model;
        return p;
    }
    if (!fs::exists(p.spec, ec)) {
        p.note = "spec.json 不存在: " + p.spec;
        return p;
    }
    p.available = true;
    return p;
}

// ---- greedy_128.json 夹具 ----

struct GreedyFixture {
    std::vector<std::uint32_t> prompt_ids;
    std::vector<std::uint32_t> sampled_ids;
    std::vector<double> argmax_values;
};

bool loadGreedyFixture(GreedyFixture* out, std::string* err) {
    std::string text;
    const fs::path path = fs::path(F07_FIXTURE_DIR) / "greedy_128.json";
    if (!readFileBytes(path, &text)) {
        *err = "读取 greedy_128.json 失败: " + path.string();
        return false;
    }
    Value root;
    const compiler::json::ParseStatus ps = compiler::json::parse(text, &root);
    if (!ps.ok) {
        *err = "greedy_128.json 解析失败: " + ps.message;
        return false;
    }
    auto readIds = [&](const char* key, std::vector<std::uint32_t>* dst) -> bool {
        const Value* arr = root.find(key);
        if (arr == nullptr || !arr->isArray() || arr->arrayValue.empty()) {
            *err = std::string("greedy_128.json 缺 ") + key;
            return false;
        }
        for (const Value& v : arr->arrayValue) {
            if (!v.isNumber() || !v.isInteger || v.intValue < 0 || v.intValue > 2147483647LL) {
                *err = std::string("greedy_128.json 的 ") + key + " 含非法值";
                return false;
            }
            dst->push_back(static_cast<std::uint32_t>(v.intValue));
        }
        return true;
    };
    if (!readIds("prompt_ids", &out->prompt_ids)) return false;
    if (!readIds("sampled_ids", &out->sampled_ids)) return false;
    const Value* av = root.find("argmax_values");
    if (av == nullptr || !av->isArray() || av->arrayValue.size() != out->sampled_ids.size()) {
        *err = "greedy_128.json 的 argmax_values 缺失或长度不符";
        return false;
    }
    for (const Value& v : av->arrayValue) {
        if (!v.isNumber()) {
            *err = "greedy_128.json 的 argmax_values 含非数字";
            return false;
        }
        out->argmax_values.push_back(v.isInteger ? static_cast<double>(v.intValue)
                                                 : v.numberValue);
    }
    return true;
}

// ---- JSONL 解析 ----

struct JsonlData {
    std::vector<std::uint32_t> tokens;
    std::vector<std::vector<std::pair<std::uint32_t, double>>> topk;
    std::size_t tokenLines = 0;
    bool hasUsage = false;
    std::uint32_t promptTokens = 0;
    std::uint32_t completionTokens = 0;
    std::string finishReason;
};

bool parseJsonl(const std::string& text, JsonlData* out, std::string* err) {
    std::istringstream in(text);
    std::string line;
    std::size_t lineNo = 0;
    while (std::getline(in, line)) {
        ++lineNo;
        if (line.empty()) {
            continue;
        }
        Value obj;
        const compiler::json::ParseStatus ps = compiler::json::parse(line, &obj);
        if (!ps.ok || !obj.isObject()) {
            *err = "JSONL 第 " + std::to_string(lineNo) + " 行不可解析: " + ps.message;
            return false;
        }
        const Value* usage = obj.find("usage");
        if (usage != nullptr) {
            if (!usage->isObject()) {
                *err = "usage 不是 object";
                return false;
            }
            const Value* pt = usage->find("prompt_tokens");
            const Value* ct = usage->find("completion_tokens");
            const Value* fr = usage->find("finish_reason");
            if (pt == nullptr || !pt->isInteger || ct == nullptr || !ct->isInteger ||
                fr == nullptr || !fr->isString()) {
                *err = "usage 字段不全";
                return false;
            }
            out->hasUsage = true;
            out->promptTokens = static_cast<std::uint32_t>(pt->intValue);
            out->completionTokens = static_cast<std::uint32_t>(ct->intValue);
            out->finishReason = fr->stringValue;
            continue;
        }
        const Value* step = obj.find("step");
        const Value* token = obj.find("token");
        if (step == nullptr || !step->isInteger || token == nullptr || !token->isInteger ||
            token->intValue < 0) {
            *err = "token 行缺 step/token";
            return false;
        }
        if (step->intValue != static_cast<std::int64_t>(out->tokens.size())) {
            *err = "step 不连续（期望 " + std::to_string(out->tokens.size()) + "，实为 " +
                   std::to_string(step->intValue) + "）";
            return false;
        }
        out->tokens.push_back(static_cast<std::uint32_t>(token->intValue));
        ++out->tokenLines;
        const Value* top = obj.find("logits_top");
        std::vector<std::pair<std::uint32_t, double>> entries;
        if (top != nullptr) {
            if (!top->isArray()) {
                *err = "logits_top 不是 array";
                return false;
            }
            for (const Value& pair : top->arrayValue) {
                if (!pair.isArray() || pair.arrayValue.size() != 2 ||
                    !pair.arrayValue[0].isInteger || !pair.arrayValue[1].isNumber()) {
                    *err = "logits_top 元素应为 [id, score]";
                    return false;
                }
                const double score = pair.arrayValue[1].isInteger
                                         ? static_cast<double>(pair.arrayValue[1].intValue)
                                         : pair.arrayValue[1].numberValue;
                entries.emplace_back(static_cast<std::uint32_t>(pair.arrayValue[0].intValue),
                                     score);
            }
        }
        out->topk.push_back(std::move(entries));
    }
    if (!out->hasUsage) {
        *err = "JSONL 缺末行 usage";
        return false;
    }
    if (out->completionTokens != out->tokens.size()) {
        *err = "usage.completion_tokens 与 token 行数不一致";
        return false;
    }
    return true;
}

// ---- 用例 1：纯逻辑 argmax / top-k / 状态 ----

void caseArgmaxTies() {
    std::string failure;
    {
        const float logits[] = {1.0f, 3.0f, 3.0f, 2.0f};
        if (engine::argmax_token(logits, 4) != 1) {
            failure = "并列最大 {1,3,3,2} 应取最小 id 1";
        }
    }
    if (failure.empty()) {
        const float logits[] = {5.0f, 5.0f, 5.0f};
        if (engine::argmax_token(logits, 3) != 0) {
            failure = "全等 {5,5,5} 应取 id 0";
        }
    }
    if (failure.empty()) {
        const float logits[] = {-2.0f, -1.0f, -1.0f, -5.0f};
        if (engine::argmax_token(logits, 4) != 1) {
            failure = "负数并列 {-2,-1,-1,-5} 应取 id 1";
        }
    }
    if (failure.empty()) {
        const float logits[] = {7.0f};
        if (engine::argmax_token(logits, 1) != 0) {
            failure = "单元素应取 id 0";
        }
    }
    if (failure.empty()) {
        // top-k：分数降序、同分 id 升序（稳定排序）。
        const float logits[] = {1.0f, 5.0f, 5.0f, 3.0f, 5.0f};
        const std::vector<engine::TopKEntry> top3 = engine::top_k_tokens(logits, 5, 3);
        if (top3.size() != 3 || top3[0].token != 1 || top3[1].token != 2 ||
            top3[2].token != 4) {
            failure = "top3 应为 token [1,2,4]（同分 5 按 id 升序）";
        } else if (top3[0].score != 5.0f || top3[1].score != 5.0f || top3[2].score != 5.0f) {
            failure = "top3 分数应为 5";
        }
    }
    if (failure.empty()) {
        const float logits[] = {1.0f, 5.0f, 5.0f, 3.0f, 5.0f};
        const std::vector<engine::TopKEntry> all = engine::top_k_tokens(logits, 5, 10);
        if (all.size() != 5 || all[3].token != 3 || all[4].token != 0) {
            failure = "top-k 大于 vocab 应截到 vocab，且尾部按分数降序";
        }
        if (!engine::top_k_tokens(logits, 5, 0).empty()) {
            failure = "k=0 应返回空表";
        }
    }
    if (failure.empty()) {
        engine::GreedyState st;
        if (st.append_token() || st.pending_token != -1 || !st.consumed_ids.empty()) {
            failure = "无 pending 时 append_token 应失败且不改状态";
        } else {
            st.pending_token = 7;
            if (!st.append_token() || st.pending_token != -1 || st.consumed_ids.size() != 1 ||
                st.consumed_ids[0] != 7) {
                failure = "append_token 应把 pending 移入 consumed";
            }
        }
    }
    report("argmax_ties", failure.empty(), failure);
}

// ---- 用例 2：纯逻辑 generate 循环 ----

void caseLoopLogic() {
    std::string failure;
    const std::vector<std::uint32_t> prompt = {1, 2};
    auto makeLogits = [](std::size_t vocab, std::uint32_t maxId) {
        std::vector<float> v(vocab, 0.0f);
        v[maxId] = 10.0f;
        return v;
    };

    // EOS 命中：max 是 eos 5 → finish eos，不输出 token。
    if (failure.empty()) {
        engine::GenerateOptions opt;
        opt.max_tokens = 4;
        opt.eos_id = 5;
        engine::GenerateOutcome out;
        const std::vector<float> init = makeLogits(10, 5);
        const engine::GreedyStatus st = engine::run_generate_loop(
            prompt, opt,
            [&](std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            [&](std::uint32_t, std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            &out);
        if (!st.ok() || out.finish_reason != "eos" || !out.tokens.empty() ||
            out.completion_tokens != 0 || out.prompt_tokens != 2 ||
            out.state.consumed_ids != prompt || out.state.pending_token != -1) {
            failure = "EOS 命中应为 finish_reason=eos 且 0 token（实为 " + out.finish_reason +
                      "，tokens=" + std::to_string(out.tokens.size()) + "）";
        }
    }

    // ignore_eos：跑满 max_tokens（全部输出 5）。
    if (failure.empty()) {
        engine::GenerateOptions opt;
        opt.max_tokens = 3;
        opt.eos_id = 5;
        opt.ignore_eos = true;
        engine::GenerateOutcome out;
        const std::vector<float> init = makeLogits(10, 5);
        const engine::GreedyStatus st = engine::run_generate_loop(
            prompt, opt,
            [&](std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            [&](std::uint32_t, std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            &out);
        if (!st.ok() || out.finish_reason != "length" || out.tokens.size() != 3 ||
            out.tokens[0].token != 5 || out.tokens[2].step != 2 ||
            out.state.consumed_ids.size() != 5 || out.state.consumed_ids[4] != 5) {
            failure = "ignore_eos 应跑满 3 步且 finish_reason=length";
        }
    }

    // 限长（非 eos）：3 步 token=2，consumed = prompt + [2,2,2]，pending=-1。
    if (failure.empty()) {
        engine::GenerateOptions opt;
        opt.max_tokens = 3;
        opt.eos_id = 9;
        engine::GenerateOutcome out;
        const std::vector<float> init = makeLogits(10, 2);
        const engine::GreedyStatus st = engine::run_generate_loop(
            prompt, opt,
            [&](std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            [&](std::uint32_t, std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            &out);
        if (!st.ok() || out.finish_reason != "length" || out.tokens.size() != 3 ||
            out.state.consumed_ids.size() != 5 || out.state.consumed_ids[2] != 2 ||
            out.state.pending_token != -1 || out.completion_tokens != 3) {
            failure = "限长 3 步：finish length / consumed 5 / pending -1";
        }
    }

    // 取消：第 3 次调用 should_cancel 返回 true（top iter0 / before decode0 之后
    // → 在第 1 个 token 输出、decode 前停）。
    if (failure.empty()) {
        engine::GenerateOptions opt;
        opt.max_tokens = 10;
        opt.eos_id = 9;
        int calls = 0;
        opt.should_cancel = [&calls]() {
            ++calls;
            return calls >= 2;
        };
        engine::GenerateOutcome out;
        const std::vector<float> init = makeLogits(10, 2);
        int decodes = 0;
        const engine::GreedyStatus st = engine::run_generate_loop(
            prompt, opt,
            [&](std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            [&](std::uint32_t, std::vector<float>* l) {
                ++decodes;
                *l = init;
                return engine::GreedyStatus{};
            },
            &out);
        if (!st.ok() || out.finish_reason != "cancelled" || out.tokens.size() != 1 ||
            decodes != 0) {
            failure = "取消（第 2 次检查置位）应输出 1 token、finish cancelled、不再 decode";
        }
    }

    // top_k 填充 + 非法参数。
    if (failure.empty()) {
        engine::GenerateOptions opt;
        opt.max_tokens = 1;
        opt.eos_id = 9;
        opt.top_k = 2;
        engine::GenerateOutcome out;
        std::vector<float> init(10, 0.0f);
        init[3] = 4.0f;
        init[7] = 9.0f;
        const engine::GreedyStatus st = engine::run_generate_loop(
            prompt, opt,
            [&](std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            [&](std::uint32_t, std::vector<float>* l) {
                *l = init;
                return engine::GreedyStatus{};
            },
            &out);
        if (!st.ok() || out.tokens.size() != 1 || out.tokens[0].logits_top.size() != 2 ||
            out.tokens[0].logits_top[0].token != 7 || out.tokens[0].logits_top[1].token != 3) {
            failure = "top_k=2 应填 [7,3]";
        }
    }
    if (failure.empty()) {
        engine::GenerateOptions opt;
        opt.max_tokens = 1;
        opt.eos_id = 9;
        engine::GenerateOutcome out;
        const engine::InitialLogitsFn init = [](std::vector<float>* l) {
            l->assign(4, 0.0f);
            return engine::GreedyStatus{};
        };
        const engine::DecodeLogitsFn dec = [](std::uint32_t, std::vector<float>* l) {
            l->assign(4, 0.0f);
            return engine::GreedyStatus{};
        };
        if (engine::run_generate_loop({}, opt, init, dec, &out).object != "prompt_ids") {
            failure = "空 prompt 应拒收（object=prompt_ids）";
        } else if (engine::run_generate_loop(prompt, opt, init, dec, nullptr).object != "out") {
            failure = "空 out 应拒收";
        } else {
            engine::GenerateOptions bad = opt;
            bad.max_tokens = 0;
            if (engine::run_generate_loop(prompt, bad, init, dec, &out).object != "max_tokens") {
                failure = "max_tokens=0 应拒收";
            }
            bad = opt;
            bad.eos_id = -1;
            if (engine::run_generate_loop(prompt, bad, init, dec, &out).object != "eos_id") {
                failure = "eos_id=-1 应拒收";
            }
        }
    }
    report("loop_logic", failure.empty(), failure);
}

// ---- 用例 3：generator 契约 + GPU 后端证明 ----

void caseGeneratorContract(const ModelPaths& paths, const GreedyFixture& fixture) {
    std::string failure;
    if (!paths.available) {
        report("generator_contract", false, "模型不可用: " + paths.note);
        return;
    }
    {
        engine::GreedyGenerator gen;
        engine::GreedyStatus st = gen.open("", paths.model);
        if (st.code != engine::GreedyCode::InvalidArgument || st.object != "spec_path") {
            failure = "空 spec 路径应拒收（object=spec_path），实为 " + greedyText(st);
        }
        if (failure.empty()) {
            st = gen.open(paths.spec, paths.model + ".missing");
            if (st.code != engine::GreedyCode::IoError) {
                failure = "不存在的 GGUF 应 IoError，实为 " + greedyText(st);
            }
        }
        if (failure.empty()) {
            st = gen.open(paths.spec, paths.model);
            if (!st.ok()) {
                failure = "open 失败: " + greedyText(st);
            } else if (!gen.opened() || gen.model().layers.size() != 28 ||
                       gen.position() != 0) {
                failure = "open 后状态不符（layers/position）";
            } else if (gen.device().deviceName().empty() || gen.device().deviceKey().empty()) {
                failure = "Metal device name/key 为空（GPU 后端证明失败）";
            } else {
                std::printf("  generator: device=%s deviceKey=%s layers=%zu kv_sessions=28 "
                            "vocab=%u\n",
                            gen.device().deviceName().c_str(), gen.device().deviceKey().c_str(),
                            gen.model().layers.size(), gen.model().geometry.vocab_size);
            }
        }
        if (failure.empty()) {
            const engine::GreedyStatus dup = gen.open(paths.spec, paths.model);
            if (dup.code != engine::GreedyCode::InvalidArgument) {
                failure = "重复 open 应拒收";
            }
        }
        if (failure.empty()) {
            std::vector<float> logits;
            engine::GreedyStatus st = gen.prefill({}, &logits);
            if (st.code != engine::GreedyCode::InvalidArgument || st.object != "ids") {
                failure = "prefill 空 ids 应拒收（object=ids）";
            }
        }
        if (failure.empty()) {
            std::vector<float> logits;
            const engine::GreedyStatus st = gen.decode_step(5, &logits);
            if (st.code != engine::GreedyCode::InvalidArgument || st.object != "position") {
                failure = "未 prefill 就 decode 应拒收（object=position）";
            }
        }
        // prefill hello → 末位置 argmax = 4229（case_hello 期望）。
        if (failure.empty()) {
            std::vector<float> logits;
            engine::GreedyStatus st = gen.prefill({14337}, &logits);
            if (!st.ok()) {
                failure = "prefill hello 失败: " + greedyText(st);
            } else if (logits.size() != 65536) {
                failure = "logits 维度应为 65536";
            } else if (engine::argmax_token(logits.data(), logits.size()) != 4229) {
                failure = "hello argmax 应为 4229，实为 " +
                          std::to_string(engine::argmax_token(logits.data(), logits.size()));
            } else if (gen.position() != 1) {
                failure = "prefill 后 position 应为 1";
            }
        }
        // 未 reset 再 prefill 应拒收；reset 后可重跑；decode 单步可用。
        if (failure.empty()) {
            std::vector<float> logits;
            engine::GreedyStatus st = gen.prefill({14337}, &logits);
            if (st.code != engine::GreedyCode::InvalidArgument || st.object != "position") {
                failure = "未 reset 的第二次 prefill 应拒收（object=position）";
            }
        }
        if (failure.empty()) {
            engine::GreedyStatus st = gen.reset();
            if (!st.ok() || gen.position() != 0) {
                failure = "reset 失败: " + greedyText(st);
            } else {
                std::vector<float> logits;
                st = gen.prefill({14337}, &logits);
                if (!st.ok()) {
                    failure = "reset 后 prefill 失败: " + greedyText(st);
                } else {
                    st = gen.decode_step(4229, &logits);
                    if (!st.ok() || gen.position() != 2 || logits.size() != 65536) {
                        failure = "decode_step 失败: " + greedyText(st);
                    }
                }
            }
        }
        if (failure.empty()) {
            gen.close();
            if (gen.opened()) {
                failure = "close 后 opened 应 false";
            }
        }
        // prompt 长度超 context_length 拒收（不实际分配）。
        if (failure.empty()) {
            engine::GreedyGenerator gen2;
            engine::GreedyStatus st = gen2.open(paths.spec, paths.model);
            if (!st.ok()) {
                failure = "gen2 open 失败: " + greedyText(st);
            } else {
                std::vector<std::uint32_t> tooLong(40961, 0);
                std::vector<float> logits;
                st = gen2.prefill(tooLong, &logits);
                if (st.code != engine::GreedyCode::InvalidArgument || st.object != "ids") {
                    failure = "prompt 超 context_length 应拒收（object=ids）";
                }
            }
        }
    }
    (void)fixture;
    report("generator_contract", failure.empty(), failure);
}

// ---- 用例 4：V2 核心 128 步对拍 ----

void caseGreedy128(const ModelPaths& paths, const GreedyFixture& fixture) {
    std::string failure;
    if (!paths.available) {
        report("greedy_128_v2", false, "模型不可用: " + paths.note);
        return;
    }
    if (fixture.prompt_ids.size() != 4 || fixture.sampled_ids.size() != 128) {
        report("greedy_128_v2", false, "夹具尺寸不符（prompt 4 / sampled 128）");
        return;
    }
    engine::GreedyGenerator gen;
    engine::GreedyStatus st = gen.open(paths.spec, paths.model);
    if (!st.ok()) {
        report("greedy_128_v2", false, "open 失败: " + greedyText(st));
        return;
    }
    engine::GenerateOptions opt;
    opt.max_tokens = 128;
    opt.eos_id = kEosId;
    opt.ignore_eos = true;  // fixture eos_policy：参照遇 EOS 不停，固定 128 步
    engine::GenerateOutcome out;
    st = gen.generate(fixture.prompt_ids, opt, &out);
    if (!st.ok()) {
        report("greedy_128_v2", false, "generate 失败: " + greedyText(st));
        return;
    }
    if (out.finish_reason != "length" || out.tokens.size() != 128 ||
        out.prompt_tokens != 4 || out.completion_tokens != 128) {
        failure = "128 步未跑满：finish=" + out.finish_reason + " tokens=" +
                  std::to_string(out.tokens.size());
    }
    std::size_t mismatches = 0;
    std::size_t firstMismatch = 0;
    double maxArgmaxDiff = 0.0;
    double sumArgmaxDiff = 0.0;
    std::size_t compared = 0;
    if (failure.empty()) {
        for (std::size_t i = 0; i < 128; ++i) {
            if (out.tokens[i].token != fixture.sampled_ids[i]) {
                if (mismatches == 0) {
                    firstMismatch = i;
                }
                ++mismatches;
            }
            const double diff = std::fabs(static_cast<double>(out.tokens[i].score) -
                                          fixture.argmax_values[i]);
            if (diff > maxArgmaxDiff) {
                maxArgmaxDiff = diff;
            }
            sumArgmaxDiff += diff;
            ++compared;
        }
        if (mismatches > 0) {
            failure = "128 步逐 token 比较有 " + std::to_string(mismatches) + " 处不同，首个在 step " +
                      std::to_string(firstMismatch) + "（实为 " +
                      std::to_string(out.tokens[firstMismatch].token) + "，期望 " +
                      std::to_string(fixture.sampled_ids[firstMismatch]) + "）";
        }
        std::printf("  greedy_128_v2: tokens=%zu/128 identical=%s mismatches=%zu\n",
                    out.tokens.size(), mismatches == 0 ? "true" : "false", mismatches);
        std::printf("  greedy_128_v2: sampled score vs argmax_values: max_abs=%.6e mean_abs=%.6e "
                    "over %zu steps\n",
                    maxArgmaxDiff, compared > 0 ? sumArgmaxDiff / compared : 0.0, compared);
        std::printf("  greedy_128_v2: first 8 tokens = [%u,%u,%u,%u,%u,%u,%u,%u] "
                    "last 4 = [%u,%u,%u,%u]\n",
                    out.tokens[0].token, out.tokens[1].token, out.tokens[2].token,
                    out.tokens[3].token, out.tokens[4].token, out.tokens[5].token,
                    out.tokens[6].token, out.tokens[7].token, out.tokens[124].token,
                    out.tokens[125].token, out.tokens[126].token, out.tokens[127].token);
        std::printf("  greedy_128_v2: final consumed_ids=%zu pending_token=%lld\n",
                    out.state.consumed_ids.size(),
                    static_cast<long long>(out.state.pending_token));
    }
    // 单步 argmax 对照：capital → 264。
    if (failure.empty()) {
        std::vector<float> logits;
        st = gen.reset();
        if (!st.ok()) {
            failure = "reset 失败: " + greedyText(st);
        } else {
            st = gen.prefill({784, 6649, 315, 9454, 374}, &logits);
            if (!st.ok()) {
                failure = "prefill capital 失败: " + greedyText(st);
            } else if (engine::argmax_token(logits.data(), logits.size()) != 264) {
                failure = "capital argmax 应为 264，实为 " +
                          std::to_string(engine::argmax_token(logits.data(), logits.size()));
            }
        }
    }
    report("greedy_128_v2", failure.empty(), failure);
}

// ---- 用例 5：CLI JSONL ----

void caseCliJsonl(const ModelPaths& paths, const GreedyFixture& fixture, const fs::path& tmpDir) {
    std::string failure;
    if (!paths.available) {
        report("cli_jsonl", false, "模型不可用: " + paths.note);
        return;
    }
    const fs::path planDir = tmpDir / "plans";
    const fs::path idsPath = tmpDir / "ids.txt";
    std::string idsText;
    for (std::size_t i = 0; i < fixture.prompt_ids.size(); ++i) {
        if (i > 0) idsText += "\n";
        idsText += std::to_string(fixture.prompt_ids[i]);
    }
    idsText += "\n";
    if (!writeFileBytes(idsPath, idsText)) {
        report("cli_jsonl", false, "写 ids 文件失败");
        return;
    }

    a04::generate::GenerateRequest req;
    req.planDir = planDir.string();
    req.modelPath = paths.model;
    req.specPath = paths.spec;
    req.idsPath = idsPath.string();
    req.maxTokens = 4;

    // 1) 4 步：JSONL 解析 + 与夹具前 4 token 一致 + finish length。
    std::ostringstream out1;
    std::ostringstream err1;
    int rc = a04::generate::runGenerate(req, out1, err1);
    JsonlData data;
    std::string parseErr;
    if (rc != a04::kExitOk) {
        failure = "runGenerate 退出码 " + std::to_string(rc) + "，stderr: " + err1.str();
    } else if (!parseJsonl(out1.str(), &data, &parseErr)) {
        failure = "JSONL 解析失败: " + parseErr;
    } else if (data.tokenLines != 4 || data.promptTokens != 4 || data.completionTokens != 4 ||
               data.finishReason != "length") {
        failure = "4 步 JSONL 字段不符（lines=" + std::to_string(data.tokenLines) +
                  " finish=" + data.finishReason + "）";
    } else {
        for (std::size_t i = 0; i < 4; ++i) {
            if (data.tokens[i] != fixture.sampled_ids[i]) {
                failure = "CLI 第 " + std::to_string(i) + " 个 token 不符（实为 " +
                          std::to_string(data.tokens[i]) + "，期望 " +
                          std::to_string(fixture.sampled_ids[i]) + "）";
                break;
            }
        }
    }

    // 2) --out 与 stdout 逐字节相同。
    if (failure.empty()) {
        req.outPath = (tmpDir / "out.jsonl").string();
        std::ostringstream out2;
        std::ostringstream err2;
        rc = a04::generate::runGenerate(req, out2, err2);
        std::string fileText;
        if (rc != a04::kExitOk || !readFileBytes(req.outPath, &fileText)) {
            failure = "--out 运行失败（rc=" + std::to_string(rc) + "）";
        } else if (fileText.empty() || !out2.str().empty()) {
            failure = "指定 --out 时 stdout 应为空且文件非空";
        } else if (fileText != out1.str()) {
            failure = "--out 文件与 stdout 输出不一致";
        }
        req.outPath.clear();
    }

    // 3) --top-k 3：logits_top 首项 = token、分数降序、同分 id 升序。
    if (failure.empty()) {
        req.maxTokens = 2;
        req.topK = 3;
        std::ostringstream out3;
        std::ostringstream err3;
        rc = a04::generate::runGenerate(req, out3, err3);
        JsonlData d3;
        std::string pe;
        if (rc != a04::kExitOk || !parseJsonl(out3.str(), &d3, &pe)) {
            failure = "top-k 运行/解析失败: " + pe + " " + err3.str();
        } else if (d3.topk.size() != 2 || d3.topk[0].size() != 3) {
            failure = "logits_top 应有 3 项";
        } else {
            for (std::size_t i = 0; i < d3.topk.size(); ++i) {
                if (d3.topk[i][0].first != d3.tokens[i]) {
                    failure = "logits_top 首项应等于该行 token";
                    break;
                }
                for (std::size_t k = 1; k < d3.topk[i].size(); ++k) {
                    const auto& a = d3.topk[i][k - 1];
                    const auto& b = d3.topk[i][k];
                    if (a.second < b.second ||
                        (a.second == b.second && a.first > b.first)) {
                        failure = "logits_top 排序应为分数降序、同分 id 升序";
                        break;
                    }
                }
                if (!failure.empty()) break;
            }
        }
        req.topK = 0;
    }

    // 4) --eos-id 命中：首 token 5928 即 eos → finish eos、0 token、退出 0。
    if (failure.empty()) {
        req.maxTokens = 4;
        req.eosId = static_cast<std::int64_t>(fixture.sampled_ids[0]);
        std::ostringstream out4;
        std::ostringstream err4;
        rc = a04::generate::runGenerate(req, out4, err4);
        JsonlData d4;
        std::string pe;
        if (rc != a04::kExitOk || !parseJsonl(out4.str(), &d4, &pe)) {
            failure = "eos 命中运行失败: rc=" + std::to_string(rc) + " " + pe;
        } else if (d4.finishReason != "eos" || d4.tokenLines != 0 ||
                   d4.completionTokens != 0) {
            failure = "eos 命中应为 finish eos / 0 token，实为 " + d4.finishReason + " / " +
                      std::to_string(d4.tokenLines);
        }
        req.eosId = -1;
    }

    // 5) --ignore-eos：eos 不命中（用 eos=5928）仍跑满 max_tokens=4。
    if (failure.empty()) {
        req.maxTokens = 4;
        req.eosId = static_cast<std::int64_t>(fixture.sampled_ids[0]);
        req.ignoreEos = true;
        std::ostringstream out5;
        std::ostringstream err5;
        rc = a04::generate::runGenerate(req, out5, err5);
        JsonlData d5;
        std::string pe;
        if (rc != a04::kExitOk || !parseJsonl(out5.str(), &d5, &pe)) {
            failure = "ignore-eos 运行失败: rc=" + std::to_string(rc) + " " + pe;
        } else if (d5.finishReason != "length" || d5.tokenLines != 4 ||
                   d5.tokens[0] != fixture.sampled_ids[0]) {
            failure = "ignore-eos 应跑满 4 步（finish length）";
        }
        req.ignoreEos = false;
        req.eosId = -1;
    }
    report("cli_jsonl", failure.empty(), failure);
}

// ---- 用例 6：CLI 退出码 ----

void caseCliErrors(const ModelPaths& paths, const GreedyFixture& fixture, const fs::path& tmpDir) {
    std::string failure;
    if (!paths.available) {
        report("cli_errors", false, "模型不可用: " + paths.note);
        return;
    }
    const fs::path planDir = tmpDir / "plans";
    const fs::path idsPath = tmpDir / "ids.txt";
    if (!writeFileBytes(idsPath, "12149\n5157\n264\n881\n")) {
        report("cli_errors", false, "写 ids 失败");
        return;
    }
    auto baseReq = [&]() {
        a04::generate::GenerateRequest r;
        r.planDir = planDir.string();
        r.modelPath = paths.model;
        r.specPath = paths.spec;
        r.idsPath = idsPath.string();
        r.maxTokens = 1;
        return r;
    };
    auto run = [](const a04::generate::GenerateRequest& r, int* rc) {
        std::ostringstream out;
        std::ostringstream err;
        *rc = a04::generate::runGenerate(r, out, err);
        return err.str();
    };

    // 空 ids → 2。
    if (failure.empty()) {
        const fs::path emptyIds = tmpDir / "empty_ids.txt";
        writeFileBytes(emptyIds, "\n\n");
        a04::generate::GenerateRequest r = baseReq();
        r.idsPath = emptyIds.string();
        int rc = 0;
        run(r, &rc);
        if (rc != a04::kExitInvalidUsage) {
            failure = "空 ids 应退出 2，实为 " + std::to_string(rc);
        }
    }
    // 非法 ids → 2。
    if (failure.empty()) {
        const fs::path badIds = tmpDir / "bad_ids.txt";
        writeFileBytes(badIds, "12\nabc\n");
        a04::generate::GenerateRequest r = baseReq();
        r.idsPath = badIds.string();
        int rc = 0;
        run(r, &rc);
        if (rc != a04::kExitInvalidUsage) {
            failure = "非法 ids 应退出 2，实为 " + std::to_string(rc);
        }
    }
    // 缺 ids 文件 / 缺 model / 缺 spec / max_tokens=0 → 2。
    if (failure.empty()) {
        a04::generate::GenerateRequest r = baseReq();
        r.idsPath = (tmpDir / "nope.txt").string();
        int rc = 0;
        run(r, &rc);
        if (rc != a04::kExitInvalidUsage) failure = "缺 ids 文件应退出 2";
    }
    if (failure.empty()) {
        a04::generate::GenerateRequest r = baseReq();
        r.modelPath = (tmpDir / "nope.gguf").string();
        int rc = 0;
        run(r, &rc);
        if (rc != a04::kExitInvalidUsage) failure = "缺 model 应退出 2";
    }
    if (failure.empty()) {
        a04::generate::GenerateRequest r = baseReq();
        r.planDir = (tmpDir / "no_such_plan_dir").string();
        r.specPath.clear();  // 缺省 spec = <plan-dir>/spec.json（不存在）
        int rc = 0;
        run(r, &rc);
        if (rc != a04::kExitInvalidUsage) failure = "缺 spec.json（plan-dir 无 spec）应退出 2";
    }
    if (failure.empty()) {
        a04::generate::GenerateRequest r = baseReq();
        r.maxTokens = 0;
        int rc = 0;
        run(r, &rc);
        if (rc != a04::kExitInvalidUsage) failure = "max_tokens=0 应退出 2";
    }
    // spec 无 tokenizer.eos_id 且未给 --eos-id → 2；给了 --eos-id → 0。
    if (failure.empty()) {
        std::string specText;
        if (!readFileBytes(paths.spec, &specText)) {
            failure = "读 spec.json 失败";
        } else {
            const std::string from = "\"eos_id\": 65512";
            const std::size_t pos = specText.find(from);
            if (pos == std::string::npos) {
                failure = "spec.json 里找不到 \"eos_id\": 65512";
            } else {
                specText.replace(pos, from.size(), "\"eos_id\": null");
                const fs::path noEosSpec = tmpDir / "spec_no_eos.json";
                writeFileBytes(noEosSpec, specText);
                const fs::path noEosPlanDir = tmpDir / "plans_no_eos";
                a04::generate::GenerateRequest r = baseReq();
                r.specPath = noEosSpec.string();
                r.planDir = noEosPlanDir.string();
                int rc = 0;
                run(r, &rc);
                if (rc != a04::kExitInvalidUsage) {
                    failure = "spec 无 eos_id 且未给 --eos-id 应退出 2，实为 " +
                              std::to_string(rc);
                } else {
                    r.eosId = kEosId;
                    rc = 0;
                    const std::string errText = run(r, &rc);
                    if (rc != a04::kExitOk) {
                        failure = "给 --eos-id 后应退出 0，实为 " + std::to_string(rc) +
                                  " err=" + errText;
                    }
                }
            }
        }
    }
    // Plan 覆盖：正常跑一次确保 plans 存在，再找 prefill/decode 文件。
    if (failure.empty()) {
        a04::generate::GenerateRequest r = baseReq();
        int rc = 0;
        run(r, &rc);
        if (rc != a04::kExitOk) {
            failure = "基准运行失败（rc=" + std::to_string(rc) + "）";
        } else {
            std::string prefillPath;
            std::string decodePath;
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(planDir, ec)) {
                if (entry.path().extension() != ".plan") continue;
                compiler::plan::PlanDocument doc;
                if (compiler::plan::load_file(entry.path().string(), &doc).ok()) {
                    if (doc.phase == "prefill") prefillPath = entry.path().string();
                    if (doc.phase == "decode") decodePath = entry.path().string();
                }
            }
            if (prefillPath.empty() || decodePath.empty()) {
                failure = "plan-dir 里找不到 prefill/decode 两份 Plan";
            } else {
                // phase 不符 → 3。
                a04::generate::GenerateRequest bad = baseReq();
                bad.planPrefill = decodePath;
                int rc2 = 0;
                run(bad, &rc2);
                if (rc2 != a04::kExitRuntimeError) {
                    failure = "phase 不符的 --plan-prefill 应退出 3，实为 " +
                              std::to_string(rc2);
                }
                // 覆盖文件不存在 → 2。
                if (failure.empty()) {
                    bad = baseReq();
                    bad.planDecode = (tmpDir / "missing.plan").string();
                    rc2 = 0;
                    run(bad, &rc2);
                    if (rc2 != a04::kExitInvalidUsage) {
                        failure = "不存在的 --plan-decode 应退出 2，实为 " +
                                  std::to_string(rc2);
                    }
                }
                // 损坏 Plan → 3。
                if (failure.empty()) {
                    std::string bytes;
                    if (!readFileBytes(prefillPath, &bytes) || bytes.size() < 400) {
                        failure = "读 prefill Plan 失败";
                    } else {
                        bytes[300] = static_cast<char>(bytes[300] ^ 0x5A);
                        const fs::path corrupt = tmpDir / "corrupt.plan";
                        writeFileBytes(corrupt, bytes);
                        bad = baseReq();
                        bad.planPrefill = corrupt.string();
                        rc2 = 0;
                        run(bad, &rc2);
                        if (rc2 != a04::kExitRuntimeError) {
                            failure = "损坏 Plan 应退出 3，实为 " + std::to_string(rc2);
                        }
                    }
                }
            }
        }
    }
    // generateMain 用法：缺参数 / 未知选项 → 2；--help → 0。
    if (failure.empty()) {
        const std::string bin = A04_BIN;
        {
            // system 返回 wait status：退出码 2 → WEXITSTATUS=2。
            const int raw = std::system(("\"" + bin + "\" generate >/dev/null 2>&1").c_str());
            if (!(raw != -1 && WIFEXITED(raw) && WEXITSTATUS(raw) == 2)) {
                failure = "generate 缺参数应退出 2（raw=" + std::to_string(raw) + "）";
            }
        }
        if (failure.empty()) {
            const int raw = std::system(
                ("\"" + bin + "\" generate --bogus >/dev/null 2>&1").c_str());
            if (!(raw != -1 && WIFEXITED(raw) && WEXITSTATUS(raw) == 2)) {
                failure = "generate 未知选项应退出 2";
            }
        }
        if (failure.empty()) {
            const int raw = std::system(("\"" + bin + "\" generate --help >/dev/null 2>&1").c_str());
            if (!(raw != -1 && WIFEXITED(raw) && WEXITSTATUS(raw) == 0)) {
                failure = "generate --help 应退出 0";
            }
        }
    }
    (void)fixture;
    report("cli_errors", failure.empty(), failure);
}

// ---- 用例 7：取消（注入回调 + 真实 SIGINT 子进程） ----

void caseCancel(const ModelPaths& paths, const GreedyFixture& fixture, const fs::path& tmpDir) {
    std::string failure;
    if (!paths.available) {
        report("cancel", false, "模型不可用: " + paths.note);
        return;
    }
    engine::GreedyGenerator gen;
    engine::GreedyStatus st = gen.open(paths.spec, paths.model);
    if (!st.ok()) {
        report("cancel", false, "open 失败: " + greedyText(st));
        return;
    }
    // 1) 注入取消：第 3 次检查置位 → 输出 2 token 后 cancelled。
    //    （调用序：top0、before-decode0、top1、before-decode1、top2 → 第 5 次命中
    //    之前先在第 3 次命中：top1 → 输出 1 token。用计数精确断言。）
    engine::GenerateOptions opt;
    opt.max_tokens = 10;
    opt.eos_id = kEosId;
    opt.ignore_eos = true;
    int calls = 0;
    opt.should_cancel = [&calls]() {
        ++calls;
        return calls >= 5;  // top0(1) before0(2) top1(3) before1(4) top2(5) → 2 tokens
    };
    engine::GenerateOutcome cancelled;
    st = gen.generate(fixture.prompt_ids, opt, &cancelled);
    if (!st.ok()) {
        failure = "取消运行失败: " + greedyText(st);
    } else if (cancelled.finish_reason != "cancelled" || cancelled.tokens.size() != 2 ||
               cancelled.completion_tokens != 2) {
        failure = "取消应输出 2 token 并 finish cancelled，实为 " +
                  std::to_string(cancelled.tokens.size()) + " / " + cancelled.finish_reason;
    } else if (cancelled.tokens[0].token != fixture.sampled_ids[0] ||
               cancelled.tokens[1].token != fixture.sampled_ids[1]) {
        failure = "取消前输出的 2 个 token 应与夹具一致";
    }
    // 2) 取消后新会话重跑：前 2 步一致（KV 清空，无污染）。
    if (failure.empty()) {
        engine::GenerateOptions opt2;
        opt2.max_tokens = 2;
        opt2.eos_id = kEosId;
        opt2.ignore_eos = true;
        engine::GenerateOutcome rerun;
        st = gen.generate(fixture.prompt_ids, opt2, &rerun);
        if (!st.ok()) {
            failure = "取消后重跑失败: " + greedyText(st);
        } else if (rerun.finish_reason != "length" || rerun.tokens.size() != 2 ||
                   rerun.tokens[0].token != fixture.sampled_ids[0] ||
                   rerun.tokens[1].token != fixture.sampled_ids[1]) {
            failure = "取消后重跑前 2 步应与未取消一致";
        }
    }
    // 3) runGenerate 注入取消 → 退出 4 + JSONL 末行 cancelled。
    if (failure.empty()) {
        const fs::path planDir = tmpDir / "plans";
        const fs::path idsPath = tmpDir / "ids.txt";
        writeFileBytes(idsPath, "12149\n5157\n264\n881\n");
        a04::generate::GenerateRequest req;
        req.planDir = planDir.string();
        req.modelPath = paths.model;
        req.specPath = paths.spec;
        req.idsPath = idsPath.string();
        req.maxTokens = 10;
        req.ignoreEos = true;
        int cliCalls = 0;
        req.shouldCancel = [&cliCalls]() {
            ++cliCalls;
            return cliCalls >= 5;
        };
        std::ostringstream out;
        std::ostringstream err;
        const int rc = a04::generate::runGenerate(req, out, err);
        JsonlData d;
        std::string pe;
        if (rc != a04::kExitTestFailure) {
            failure = "runGenerate 取消应退出 4，实为 " + std::to_string(rc);
        } else if (!parseJsonl(out.str(), &d, &pe)) {
            failure = "取消 JSONL 解析失败: " + pe;
        } else if (d.finishReason != "cancelled" || d.tokenLines != 2 ||
                   d.tokens[0] != fixture.sampled_ids[0]) {
            failure = "取消 JSONL 应为 2 行 token + usage cancelled";
        }
    }
    // 4) 真实 SIGINT 子进程：a04 generate --ignore-eos --max-tokens 128；
    //    先跑 1 步预热 Plan，再 fork/exec 并发送 SIGINT → 退出 4、末行 cancelled。
    if (failure.empty()) {
        const fs::path planDir = tmpDir / "plans";
        const fs::path idsPath = tmpDir / "ids.txt";
        const fs::path outPath = tmpDir / "sigint.jsonl";
        std::error_code ec;
        fs::remove(outPath, ec);
        const std::string bin = A04_BIN;
        const std::string planStr = planDir.string();
        const std::string idsStr = idsPath.string();
        const std::string outStr = outPath.string();
        const std::string maxStr = "128";
        std::vector<std::string> args = {bin,           "generate",     "--plan-dir", planStr,
                                         "--model",     paths.model,    "--spec",     paths.spec,
                                         "--ids",       idsStr,         "--max-tokens", maxStr,
                                         "--ignore-eos", "--out",       outStr};
        const pid_t pid = ::fork();
        if (pid < 0) {
            failure = "fork 失败";
        } else if (pid == 0) {
            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for (std::string& a : args) {
                argv.push_back(const_cast<char*>(a.c_str()));
            }
            argv.push_back(nullptr);
            ::execv(bin.c_str(), argv.data());
            ::_exit(127);
        } else {
            // 等 1.2s（compile 幂等 + open + 进入 generate 中段）再发 SIGINT。
            ::usleep(1200 * 1000);
            ::kill(pid, SIGINT);
            int status = 0;
            ::waitpid(pid, &status, 0);
            const bool exited = WIFEXITED(status);
            const int code = exited ? WEXITSTATUS(status) : -1;
            std::string text;
            if (!exited) {
                failure = "SIGINT 子进程未正常退出（被信号终止）";
            } else if (code != 4) {
                failure = "SIGINT 子进程应退出 4，实为 " + std::to_string(code);
            } else if (!readFileBytes(outPath, &text)) {
                failure = "SIGINT 子进程未写输出文件";
            } else {
                JsonlData d;
                std::string pe;
                if (!parseJsonl(text, &d, &pe)) {
                    failure = "SIGINT JSONL 解析失败: " + pe;
                } else if (d.finishReason != "cancelled" || d.tokenLines >= 128) {
                    failure = "SIGINT 应 finish cancelled 且未跑满 128（实为 " +
                              d.finishReason + " / " + std::to_string(d.tokenLines) + "）";
                } else {
                    std::printf("  cancel: SIGINT child exit=4 tokens=%zu finish_reason=%s\n",
                                d.tokenLines, d.finishReason.c_str());
                }
            }
        }
    }
    report("cancel", failure.empty(), failure);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s\n", argv[0]);
        return a04::kExitInvalidUsage;
    }
    {
        rt::Device probe;
        if (probe.deviceName().empty() || probe.deviceKey().empty()) {
            std::fprintf(stderr, "FAIL: empty Metal device name/key\n");
            return a04::kExitTestFailure;
        }
        std::printf("device=%s\n", probe.deviceName().c_str());
        std::printf("deviceKey=%s\n", probe.deviceKey().c_str());
    }
    const ModelPaths paths = prepareModelPaths();
    std::printf("model=%s\nspec=%s\nmodel_available=%s%s%s\n", paths.model.c_str(),
                paths.spec.c_str(), paths.available ? "true" : "false",
                paths.note.empty() ? "" : " note=", paths.note.c_str());
    GreedyFixture fixture;
    std::string fixtureErr;
    if (!loadGreedyFixture(&fixture, &fixtureErr)) {
        std::fprintf(stderr, "FAIL: %s\n", fixtureErr.c_str());
        return a04::kExitTestFailure;
    }
    const fs::path tmpDir = fs::temp_directory_path() /
                            ("f07_greedy_tmp_" + std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    fs::create_directories(tmpDir, ec);

    caseArgmaxTies();
    caseLoopLogic();
    caseGeneratorContract(paths, fixture);
    caseGreedy128(paths, fixture);
    caseCliJsonl(paths, fixture, tmpDir);
    caseCliErrors(paths, fixture, tmpDir);
    caseCancel(paths, fixture, tmpDir);

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    fs::remove_all(tmpDir, ec);
    if (!paths.tempDir.empty()) {
        fs::remove_all(paths.tempDir, ec);
    }
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
