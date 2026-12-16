// Argument parsing shared by the CLI and the offline test suite.
#include "cli_options.h"

#include "exit_codes.h"

#include <cstdio>
#include <utility>

namespace a04::cli {

ParseResult parseArguments(int argc, char** argv) {
    ParseResult result;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            result.options.showHelp = true;
        } else if (arg == "--version" || arg == "-V") {
            result.options.version = true;
        } else if (arg == "--self-test") {
            result.options.selfTest = true;
        } else if (!arg.empty() && arg.front() == '-') {
            // Negative case of the A04 acceptance check: a malformed option must
            // not be accepted as an input.
            if (result.unknownOption.empty()) result.unknownOption = std::string(arg);
            result.exitCode = kExitInvalidUsage;
            return result;
        } else {
            result.options.inputs.emplace_back(arg);
        }
    }
    return result;
}

void printUsage(const char* program) {
    std::printf(
        "usage: %s [options] [input ...]\n"
        "\n"
        "  --version      print build identity and exit 0\n"
        "  --self-test    run the built-in offline checks and exit\n"
        "  --help, -h     show this message and exit 0\n"
        "\n"
        "Without --version or --self-test the program counts its inputs and exits 0.\n"
        "Exit codes (src/exit_codes.h): 0 ok, 2 invalid usage, 3 runtime error,\n"
        "4 test failure, 5 no tests run, 6 no self-test cases.\n",
        program);
}

}  // namespace a04::cli
