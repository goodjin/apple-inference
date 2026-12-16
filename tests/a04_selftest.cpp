// Offline test entry point for card A04 (docs/engine/tasks/A.md, card A04).
//
// Runs with no network, device or model access. Each case drives the production
// parser directly, so a test cannot drift from the shipped grammar. Two rules are
// enforced here because verification.md V0 makes them failures rather than
// warnings: an empty run must not count as a pass, and a negative case that
// stops being negative must fail the suite.
#include "build_info.h"
#include "cli_options.h"
#include "exit_codes.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int (*run)();  // 0 = pass, 1 = failure
};

struct Results {
    int executed = 0;
    int failed = 0;
    std::vector<std::string> failures;
};

Results runCases(const std::vector<Case>& cases) {
    Results results;
    for (const Case& c : cases) {
        ++results.executed;
        if (c.run() != 0) {
            ++results.failed;
            results.failures.emplace_back(c.name);
        }
    }
    return results;
}

// Builds an argv on the stack; every token outlives the call, so the pointers
// stay valid for the duration of the parse. Slot 0 is the program name and is
// never read by the parser, so the real arguments start at index 1.
template <typename... Args>
a04::cli::ParseResult parse(Args... args) {
    std::vector<std::string> tokens = {args...};
    std::vector<char*> argv;
    argv.reserve(tokens.size() + 1);
    argv.push_back(const_cast<char*>("a04_test"));
    for (std::string& token : tokens) argv.push_back(token.data());
    return a04::cli::parseArguments(static_cast<int>(argv.size()), argv.data());
}

// --- positive cases ---------------------------------------------------------
int caseNoInputIsAccepted() {
    a04::cli::ParseResult r = parse();
    if (r.exitCode != a04::kExitOk) return 1;
    if (r.options.showHelp || r.options.version || r.options.selfTest) return 2;
    if (!r.options.inputs.empty()) return 3;
    return 0;
}

int casePositionalInputsAreAccepted() {
    // Ordinary positional inputs are accepted regardless of their spelling; only
    // the four recognised option tokens (--help/-h, --version/-V, --self-test)
    // and the rejection of unknown '-'-prefixed tokens are the contract. This
    // case pins that a run of file-like inputs is taken verbatim.
    a04::cli::ParseResult r = parse("model.gguf", "prompt.txt", "out.txt");
    if (r.exitCode != a04::kExitOk) return 1;
    if (r.options.inputs.size() != 3) return 2;
    if (r.options.inputs[0] != "model.gguf") return 3;
    if (r.options.inputs[1] != "prompt.txt") return 4;
    if (r.options.inputs[2] != "out.txt") return 5;
    return 0;
}

int caseHelpIsAccepted() {
    a04::cli::ParseResult r = parse("--help");
    if (r.exitCode != a04::kExitOk) return 1;
    if (!r.options.showHelp) return 2;
    if (r.options.version || r.options.selfTest) return 3;
    if (!r.options.inputs.empty()) return 4;
    return 0;
}

int caseVersionIsAccepted() {
    a04::cli::ParseResult r = parse("-V");
    if (r.exitCode != a04::kExitOk) return 1;
    if (!r.options.version) return 2;
    if (!r.options.inputs.empty()) return 3;
    return 0;
}

int caseSelfTestIsAccepted() {
    a04::cli::ParseResult r = parse("--self-test");
    if (r.exitCode != a04::kExitOk) return 1;
    if (!r.options.selfTest) return 2;
    return 0;
}

// --- negative cases ---------------------------------------------------------
// If any of these stops being rejected the suite fails: a silently permissive
// CLI is the defect this card exists to catch.
int expectRejected(const std::string& option) {
    a04::cli::ParseResult r = parse(option);
    if (r.exitCode != a04::kExitInvalidUsage) return 1;
    if (r.unknownOption != option) return 2;
    if (!r.options.inputs.empty()) return 3;
    if (r.options.showHelp || r.options.version || r.options.selfTest) return 4;
    return 0;
}

int caseUnknownLongOptionRejected() { return expectRejected("--bogus"); }

int caseUnknownShortOptionRejected() { return expectRejected("-x"); }

int caseBareDashRejected() { return expectRejected("-"); }

int caseUnknownLongOptionRejected2() { return expectRejected("--nope"); }

int caseErrorIsSticky() {
    // A valid option must not clear an earlier unknown-option error.
    a04::cli::ParseResult r = parse("--bogus", "--version");
    if (r.exitCode != a04::kExitInvalidUsage) return 1;
    if (r.options.version) return 2;
    return 0;
}

// --- build identity ---------------------------------------------------------
// A binary whose identity fields are empty would make every later build record
// untraceable, so an incomplete identity fails here rather than printing blanks.
int caseToolchainIdentityComplete() {
    if (!a04::build_info::toolchainMetadataComplete()) return 1;
    if (std::strcmp(a04::build_info::compilerId(), "") == 0) return 2;
    if (std::strcmp(a04::build_info::compilerVersion(), "") == 0) return 3;
    if (std::strcmp(a04::build_info::targetSystem(), "") == 0) return 4;
    if (std::strcmp(a04::build_info::buildType(), "") == 0) return 5;
    return 0;
}

const std::vector<Case>& registeredCases() {
    static const std::vector<Case> cases = {
        {"positive_no_input_accepted", caseNoInputIsAccepted},
        {"positive_positional_inputs_accepted", casePositionalInputsAreAccepted},
        {"positive_help_accepted", caseHelpIsAccepted},
        {"positive_version_accepted", caseVersionIsAccepted},
        {"positive_self_test_accepted", caseSelfTestIsAccepted},
        {"negative_unknown_long_option_rejected", caseUnknownLongOptionRejected},
        {"negative_unknown_short_option_rejected", caseUnknownShortOptionRejected},
        {"negative_bare_dash_rejected", caseBareDashRejected},
        {"negative_unknown_long_option_rejected2", caseUnknownLongOptionRejected2},
        {"negative_error_is_sticky", caseErrorIsSticky},
        {"build_toolchain_identity_complete", caseToolchainIdentityComplete},
    };
    return cases;
}

}  // namespace

int main() {
    const std::vector<Case>& cases = registeredCases();
    if (cases.empty()) {
        std::fprintf(stderr, "A04 offline suite: no cases registered; not a pass\n");
        return a04::kExitNoTestsRun;
    }

    Results results = runCases(cases);
    std::printf("A04 offline suite: cases=%d executed=%d failed=%d\n", static_cast<int>(cases.size()),
                results.executed, results.failed);
    for (const std::string& name : results.failures) {
        std::printf("  FAIL %s\n", name.c_str());
    }
    if (results.failed > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
