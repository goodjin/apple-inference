// Main entry point of the minimal A04 target.
//
// Scope is limited to a clean C++20 build plus an offline command line whose
// exit codes separate a valid from an invalid invocation. Device enumeration,
// Metal work and inference belong to A05 and later cards.
#include "build_info.h"
#include "cli_options.h"
#include "compile_cmd.hpp"
#include "exit_codes.h"
#include "generate_cmd.hpp"
#include "qwen4exp_bench.hpp"
#include "qwen4exp_cmd.hpp"
#include "qwen4exp_inspect.hpp"
#include "qwen4exp_serve.hpp"

#include <cstdio>
#include <string_view>

namespace {

int runVersion() {
    std::printf("a04 build identity\n");
    std::printf("  compiler id      : %s\n", a04::build_info::compilerId());
    std::printf("  compiler version : %s\n", a04::build_info::compilerVersion());
    std::printf("  target system    : %s\n", a04::build_info::targetSystem());
    std::printf("  build type       : %s\n", a04::build_info::buildType());
    return a04::kExitOk;
}

// Positive path: a well-formed invocation succeeds, whatever the input count.
int runReady(int inputCount) {
    std::printf("a04 ready: %d input(s)\n", inputCount);
    return a04::kExitOk;
}

}  // namespace

int main(int argc, char** argv) {
    // F03：compile 子命令先分派（其余命令/选项行为不变）。
    if (argc >= 2 && std::string_view(argv[1]) == "compile") {
        return a04::compile::compileMain(argc, argv);
    }
    // F07：generate 子命令（其余命令/选项行为不变）。
    if (argc >= 2 && std::string_view(argv[1]) == "generate") {
        return a04::generate::generateMain(argc, argv);
    }
    // G09：generate-qwen4exp 子命令（Qwen4 混合架构端到端生成）。
    if (argc >= 2 && std::string_view(argv[1]) == "generate-qwen4exp") {
        return a04::qwen4exp::generateMain(argc, argv);
    }
    // J05：serve 子命令（本地端口服务；显式子命令才启动，不影响既有 CLI）。
    if (argc >= 2 && std::string_view(argv[1]) == "serve") {
        return a04::serve::serveMain(argc, argv);
    }
    // VC04：inspect 子命令（只读检查摘要；显式子命令才启动，不影响既有 CLI）。
    if (argc >= 2 && std::string_view(argv[1]) == "inspect") {
        return a04::qwen4exp::inspectMain(argc, argv);
    }
    // VC04：bench 子命令（本机测量入口骨架；显式子命令才启动，不影响既有 CLI）。
    if (argc >= 2 && std::string_view(argv[1]) == "bench") {
        return a04::qwen4exp::benchMain(argc, argv);
    }
    a04::cli::ParseResult parsed = a04::cli::parseArguments(argc, argv);
    if (parsed.exitCode != a04::kExitOk) {
        std::fprintf(stderr, "a04: unknown option '%s'\n", parsed.unknownOption.c_str());
        a04::cli::printUsage(argv[0]);
        return parsed.exitCode;
    }

    const a04::cli::Options& options = parsed.options;
    if (options.showHelp) {
        a04::cli::printUsage(argv[0]);
        return a04::kExitOk;
    }
    if (options.version) {
        return runVersion();
    }
    if (options.selfTest) {
        return a04::kExitNoSelfTestCases;
    }
    return runReady(static_cast<int>(options.inputs.size()));
}
