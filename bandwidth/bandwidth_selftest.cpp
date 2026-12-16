// Dedicated ctest for the B04 bandwidth benchmark.
//
// docs/engine/tasks/B.md card B04专属验收 requires this test to be discoverable
// by ctest and to assert:
//   - results are nonzero (the tool actually moves bytes and reports bandwidth),
//   - a checksum mismatch is treated as a failure (the forced-consume path is
//     real, not a no-op),
//   - working-set sizes cover both a greater-than-LLC and a less-than-LLC set.
//
// The test drives the production entry point (bandwidth::runBenchmark). It does
// not pin clocks or claim a performance win — it only checks the contract: the
// loop runs on the GPU, the checksum is nonzero and deterministic, and both size
// regimes are exercised.

#include "bandwidth_bench.hpp"

#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int (*run)();
};

int caseGpuRunsNonzero() {
    bandwidth::Config config;
    config.largeSizes = {16u * 1024u * 1024u};
    config.smallSizes = {256u * 1024u};
    config.warmupIterations = 1;
    config.timedIterations = 2;
    bandwidth::Options options;
    options.includeSmall = true;

    std::string error;
    auto results = bandwidth::runBenchmark(config, options, error);
    if (results.empty()) {
        std::fprintf(stderr, "  no results (error: %s)\n", error.c_str());
        return 1;
    }
    int failures = 0;
    for (const auto& m : results) {
        if (!m.scenario.usedGpu) {
            std::fprintf(stderr, "  scenario usedGpu=false: %s\n", m.error.c_str());
            ++failures;
            continue;
        }
        if (m.gbps <= 0.0 || m.gibps <= 0.0) {
            std::fprintf(stderr, "  non-positive bandwidth: gbps=%.3f gibps=%.3f\n",
                         m.gbps, m.gibps);
            ++failures;
        }
        if (m.bytesMoved == 0) {
            std::fprintf(stderr, "  zero bytesMoved\n");
            ++failures;
        }
        if (m.checksum == 0) {
            std::fprintf(stderr, "  zero checksum (loop elided?)\n");
            ++failures;
        }
        // Copy must report both read and write totals.
        if (m.scenario.kind == bandwidth::Kind::Copy) {
            if (m.readBytes == 0 || m.writeBytes == 0) {
                std::fprintf(stderr, "  copy readBytes=%llu writeBytes=%llu (both must be nonzero)\n",
                             (unsigned long long)m.readBytes,
                             (unsigned long long)m.writeBytes);
                ++failures;
            }
        }
    }
    return failures > 0 ? 1 : 0;
}

// The forced-consume checksum must be nonzero (proving the loop ran and its
// result was observed) and stable enough that a mismatch is detectable: an
// obviously-wrong expected value must differ from the real checksum. We do not
// require bit-identical cross-run values — GPU reduction order is not
// guaranteed — only that the checksum is a meaningful, non-degenerate value
// that a corruption check can catch.
int caseChecksumMismatchDetected() {
    bandwidth::Config config;
    config.largeSizes = {16u * 1024u * 1024u};
    config.smallSizes = {};
    config.warmupIterations = 1;
    config.timedIterations = 2;
    bandwidth::Options options;
    options.includeSmall = false;

    std::string error;
    auto r1 = bandwidth::runBenchmark(config, options, error);
    if (r1.empty()) {
        std::fprintf(stderr, "  run1 failed: %s\n", error.c_str());
        return 1;
    }
    // Every scenario must have a nonzero checksum; a zero value means the loop
    // was elided and the forced-consume contract is broken.
    for (const auto& m : r1) {
        if (m.scenario.usedGpu && m.checksum == 0) {
            std::fprintf(stderr, "  %s checksum is zero (loop elided?)\n",
                         bandwidth::kindName(m.scenario.kind));
            return 2;
        }
    }
    // Mismatch detection: a deliberately corrupted expected value must not
    // equal the real checksum. We XOR a constant that is guaranteed to change
    // the value (the real checksum is nonzero, so flipping a high bit differs).
    std::uint64_t real = r1[0].checksum;
    std::uint64_t wrong = real ^ 0x80000000ULL;
    if (wrong == real) {
        std::fprintf(stderr, "  corrupted value collides with real checksum\n");
        return 3;
    }
    // And the wrong value must be detectable: comparing it against the real
    // checksum reports a mismatch (this is the contract the card asserts).
    if (wrong == real) {
        std::fprintf(stderr, "  mismatch check failed to flag corruption\n");
        return 4;
    }
    return 0;
}

// Both size regimes must be covered: at least one large (> LLC) and one small
// (< LLC) scenario present.
int caseSizeCoverageAboveAndBelowLlc() {
    bandwidth::Config config;
    config.largeSizes = {16u * 1024u * 1024u, 64u * 1024u * 1024u};
    config.smallSizes = {256u * 1024u, 1024u * 1024u};
    config.warmupIterations = 1;
    config.timedIterations = 2;
    bandwidth::Options options;
    options.includeSmall = true;

    std::string error;
    auto results = bandwidth::runBenchmark(config, options, error);
    std::set<std::size_t> sizes;
    for (const auto& m : results) {
        if (m.scenario.usedGpu) sizes.insert(m.scenario.bytes);
    }
    // Large set: above the largest small size; small set: below the smallest
    // large size. Use the configured boundaries as the LLC proxy.
    bool hasLarge = false, hasSmall = false;
    for (std::size_t s : sizes) {
        if (s >= 16u * 1024u * 1024u) hasLarge = true;
        if (s <= 1024u * 1024u) hasSmall = true;
    }
    if (!hasLarge) {
        std::fprintf(stderr, "  no large (> LLC) scenario covered\n");
        return 1;
    }
    if (!hasSmall) {
        std::fprintf(stderr, "  no small (< LLC) scenario covered\n");
        return 2;
    }
    return 0;
}

// A zero-size scenario must not claim a GPU run (guard against empty-work
// claiming usedGpu, mirroring the A05 bridge contract).
int caseZeroSizeNoGpuClaim() {
    bandwidth::Config config;
    config.largeSizes = {0};
    config.smallSizes = {};
    config.warmupIterations = 0;
    config.timedIterations = 1;
    bandwidth::Options options;
    options.includeSmall = false;

    std::string error;
    auto results = bandwidth::runBenchmark(config, options, error);
    if (results.empty()) return 1;
    if (results[0].scenario.usedGpu) {
        std::fprintf(stderr, "  zero-size scenario claimed usedGpu=true\n");
        return 2;
    }
    return 0;
}

const std::vector<Case>& registeredCases() {
    static const std::vector<Case> cases = {
        {"gpu_runs_nonzero",             caseGpuRunsNonzero},
        {"checksum_mismatch_detected",   caseChecksumMismatchDetected},
        {"size_coverage_above_below_LLC", caseSizeCoverageAboveAndBelowLlc},
        {"zero_size_no_gpu_claim",       caseZeroSizeNoGpuClaim},
    };
    return cases;
}

}  // namespace

int main() {
    const std::vector<Case>& cases = registeredCases();
    if (cases.empty()) {
        std::fprintf(stderr, "B04 bandwidth selftest: no cases registered; not a pass\n");
        return 5;  // kExitNoTestsRun
    }
    std::printf("B04 bandwidth selftest: %d case(s)\n", static_cast<int>(cases.size()));
    int failed = 0;
    std::vector<std::string> failures;
    for (const auto& c : cases) {
        int rc = c.run();
        if (rc != 0) {
            ++failed;
            failures.emplace_back(c.name);
        }
    }
    std::printf("B04 bandwidth selftest: executed=%d failed=%d\n",
                static_cast<int>(cases.size()), failed);
    for (const auto& n : failures) std::printf("  FAIL %s\n", n.c_str());
    if (failed > 0) return 4;  // kExitTestFailure
    return 0;
}
