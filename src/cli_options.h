// Argument parsing shared by the CLI and the offline test suite.
//
// The parser is deliberately the only place that knows the CLI grammar, so a
// test cannot drift from the shipped behaviour. Card A04 (docs/engine/tasks/A.md)
// requires one positive and one negative input that produce *different* exit
// codes; those inputs are driven through this function.
#ifndef A04_CLI_OPTIONS_H
#define A04_CLI_OPTIONS_H

#include <string>
#include <string_view>
#include <vector>

namespace a04::cli {

struct Options {
    bool showHelp = false;
    bool version = false;
    bool selfTest = false;
    std::vector<std::string> inputs;
};

// Result of parsing one argv.
struct ParseResult {
    int exitCode = 0;                       // 0 = parsed, otherwise a kExit* code
    std::string unknownOption;              // only set when exitCode != 0
    Options options;
};

// Unknown '-'/'-' prefixed tokens are rejected with kExitInvalidUsage instead of
// being treated as input, so a typo cannot silently start a run.
ParseResult parseArguments(int argc, char** argv);

void printUsage(const char* program);

}  // namespace a04::cli

#endif  // A04_CLI_OPTIONS_H
