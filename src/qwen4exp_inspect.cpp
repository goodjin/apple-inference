// src/qwen4exp_inspect.cpp —— `a04 inspect` 子命令（VC04 五入口之三）。
//
// 只读检查：加载 spec → 打印摘要（模式/张量数/分片数/专家数/来源）。不跑推理、
// 不加载权重到 GPU（architecture.md §3.4「检查只产出摘要，不加载权重」）。
// 五入口参数面（--overmem-*）走共享预检（qwen4exp_overmem_cli.hpp）。
#include "qwen4exp_inspect.hpp"

#include "exit_codes.h"
#include "qwen4exp_overmem_cli.hpp"
#include "qwen4exp_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>

namespace a04 {
namespace qwen4exp {
namespace {

void printInspectUsage(const char* program) {
    std::fprintf(stderr,
                 "usage: %s inspect --model <dir> [--spec <spec.json>]\n"
                 "  overmem (optional; default = full-memory, zero path change):\n"
                 "        --overmem-mode <name> --overmem-budget <bytes>\n"
                 "        [--overmem-source gguf_shard|pack]\n",
                 program);
}

}  // namespace

int inspectMain(int argc, char** argv) {
    std::string modelDir, specPath;
    bool ovPresent = false;
    std::string ovMode, ovBudget, ovSource;

    for (int i = 2; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto needValue = [&](std::string* dst, const char* name) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "a04 inspect: 选项 %s 缺参数\n", name);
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
        } else if (a.rfind("--overmem-", 0) == 0) {
            std::string* dst = nullptr;
            const char* name = "";
            if (a == "--overmem-mode") { dst = &ovMode; name = "--overmem-mode"; }
            else if (a == "--overmem-budget") { dst = &ovBudget; name = "--overmem-budget"; }
            else if (a == "--overmem-source") { dst = &ovSource; name = "--overmem-source"; }
            if (dst == nullptr) {
                std::fprintf(stderr, "a04 inspect: 未知选项 '%.*s'\n",
                             static_cast<int>(a.size()), a.data());
                return a04::kExitInvalidUsage;
            }
            if (!needValue(dst, name)) return a04::kExitInvalidUsage;
            ovPresent = true;
        } else if (a == "--help" || a == "-h") {
            printInspectUsage(argv[0]);
            return a04::kExitOk;
        } else {
            std::fprintf(stderr, "a04 inspect: 未知选项 '%.*s'\n",
                         static_cast<int>(a.size()), a.data());
            return a04::kExitInvalidUsage;
        }
    }

    if (modelDir.empty()) {
        std::fprintf(stderr, "a04 inspect: 缺少 --model\n");
        return a04::kExitInvalidUsage;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(modelDir, ec) || ec) {
        std::fprintf(stderr, "a04 inspect: --model 不是目录: %s\n", modelDir.c_str());
        return a04::kExitInvalidUsage;
    }
    if (specPath.empty()) {
        specPath = (std::filesystem::path(modelDir) / "spec.json").string();
    }
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        std::fprintf(stderr, "a04 inspect: spec.json 不存在: %s\n", specPath.c_str());
        return a04::kExitInvalidUsage;
    }

    // plan
    engine::Qwen4expPlan plan;
    const engine::Qwen4expPlanStatus pst = engine::Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        std::fprintf(stderr, "a04 inspect: spec 加载失败 [%s] %s: %s\n",
                     engine::to_string(pst.code), pst.object.c_str(), pst.message.c_str());
        return a04::kExitRuntimeError;
    }
    const engine::Qwen4expHparams& hp = plan.hparams();

    // VC04：五入口参数面 + 加载前预检（inspect 是准入检查入口，超内存请求
    // 必须过预检才给「可进入超内存模式」结论）。默认全内存路径直接通过。
    const OverMemPrecheckOutcome ov =
        overmemRunPrecheck(ovPresent, ovMode, ovBudget, ovSource, hp.n_expert);
    if (!ov.success) {
        std::fprintf(stderr, "a04 inspect: 超内存参数拒绝 [%s] %s\n", ov.code.c_str(),
                     ov.message.c_str());
        return a04::kExitInvalidUsage;
    }

    // 摘要（只读，不加载权重）。
    std::printf("{\n");
    std::printf("  \"model_label\": \"%s\",\n", hp.model_label.c_str());
    std::printf("  \"tensor_count\": %d,\n",
                static_cast<int>(plan.tensor_count()));
    std::printf("  \"shard_count\": %d,\n",
                static_cast<int>(hp.shards.size()));
    std::printf("  \"expert_count\": %d,\n", hp.n_expert);
    std::printf("  \"expert_used_count\": %d,\n", hp.n_expert_used);
    std::printf("  \"block_count\": %d,\n", hp.block_count);
    std::printf("  \"overmem_mode\": \"%s\"\n",
                ov.is_overmem ? ov.request.mode.c_str() : "full_memory");
    std::printf("}\n");
    return a04::kExitOk;
}

}  // namespace qwen4exp
}  // namespace a04
