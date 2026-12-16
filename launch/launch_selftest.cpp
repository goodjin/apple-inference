// Dedicated ctest for the B05 launch benchmark.
//
// docs/engine/tasks/B.md card B05专属验收 requires this test to be discoverable
// by ctest and to assert:
//   - every timed measurement is positive (the tool actually submits and waits),
//   - batched submit is distinguishable from single submit (different batch
//     sizes produce separate, correctly-labeled measurements),
//   - the empty (control) submission has a checksum and is proven not to be
//     optimized away (its result is 0, while the real task's result is nonzero
//     and identical across batch sizes — the "result matches" evidence).
//
// The test drives the production entry point (launch::runBenchmark). It does
// not pin clocks or claim a performance win — it only checks the contract: the
// work runs on the GPU, the timings are positive, and the empty/real results
// differ in the way that proves the real task was not optimized away.

#include "launch_bench.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int (*run)();
};

int caseGpuRunsNonzero() {
    launch::Config config;
    config.elements = 4096;
    config.batchSizes = {1, 2, 4, 8, 16};
    config.warmupIterations = 1;
    config.timedIterations = 2;
    config.includeEmpty = true;

    std::string error;
    auto results = launch::runBenchmark(config, error);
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
        if (m.cpuEncodeSeconds <= 0.0) {
            std::fprintf(stderr, "  non-positive CPU encode time\n");
            ++failures;
        }
        if (m.gpuSeconds <= 0.0) {
            std::fprintf(stderr, "  non-positive GPU time\n");
            ++failures;
        }
    }
    return failures > 0 ? 1 : 0;
}

// Batched submit must be distinguishable from single submit: the run must
// produce one Real measurement per requested batch size, each labeled with the
// right batch size, and the measurements must be independent values (not one
// number copied across all batches).
int caseBatchDistinguishable() {
    launch::Config config;
    config.elements = 4096;
    config.batchSizes = {1, 2, 4};
    config.warmupIterations = 1;
    config.timedIterations = 2;
    config.includeEmpty = false;

    std::string error;
    auto results = launch::runBenchmark(config, error);
    if (results.size() != 3) {
        std::fprintf(stderr, "  expected 3 scenarios, got %zu\n", results.size());
        return 1;
    }
    const int expectedBatch[] = {1, 2, 4};
    int failures = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (results[i].scenario.kind != launch::WorkKind::Real) {
            std::fprintf(stderr, "  scenario %zu is not Real\n", i);
            ++failures;
        }
        if (results[i].scenario.batchSize != expectedBatch[i]) {
            std::fprintf(stderr, "  scenario %zu batchSize=%d expected %d\n",
                         i, results[i].scenario.batchSize, expectedBatch[i]);
            ++failures;
        }
    }
    // The batch=1 CPU encode time must be a finite, distinct measurement from
    // batch=4 (different batch sizes measure different amounts of work, so the
    // raw per-iteration encode time should not be identical across all of them).
    bool allSame = true;
    for (std::size_t i = 1; i < results.size(); ++i) {
        if (results[i].cpuEncodeSeconds != results[0].cpuEncodeSeconds) {
            allSame = false;
            break;
        }
    }
    if (allSame) {
        std::fprintf(stderr, "  all batch sizes report the same CPU encode time "
                             "(batches not distinguishable)\n");
        ++failures;
    }
    return failures > 0 ? 1 : 0;
}

// The empty (control) submission must have a checksum and be proven not to be
// optimized away: the real task's result is nonzero and identical across batch
// sizes, while the empty control's result is 0. A zero real result would mean
// the loop was elided; an equal result would mean the control is not a control.
int caseEmptyVsRealResult() {
    launch::Config config;
    config.elements = 4096;
    config.batchSizes = {1, 2};
    config.warmupIterations = 1;
    config.timedIterations = 2;
    config.includeEmpty = true;

    std::string error;
    auto results = launch::runBenchmark(config, error);
    if (results.empty()) {
        std::fprintf(stderr, "  no results (error: %s)\n", error.c_str());
        return 1;
    }
    std::uint64_t realResult = 0;
    bool haveReal = false;
    bool haveEmpty = false;
    int failures = 0;
    for (const auto& m : results) {
        if (!m.scenario.usedGpu) {
            std::fprintf(stderr, "  scenario usedGpu=false: %s\n", m.error.c_str());
            ++failures;
            continue;
        }
        if (m.scenario.kind == launch::WorkKind::Real) {
            if (!haveReal) { realResult = m.result; haveReal = true; }
            else if (m.result != realResult) {
                std::fprintf(stderr, "  real result %llu != %llu\n",
                             static_cast<unsigned long long>(m.result),
                             static_cast<unsigned long long>(realResult));
                ++failures;
            }
        } else {  // Empty
            haveEmpty = true;
            if (m.result != 0) {
                std::fprintf(stderr, "  empty result %llu (expected 0)\n",
                             static_cast<unsigned long long>(m.result));
                ++failures;
            }
        }
    }
    if (!haveReal) { std::fprintf(stderr, "  no Real scenario\n"); ++failures; }
    if (!haveEmpty) { std::fprintf(stderr, "  no Empty scenario\n"); ++failures; }
    if (haveReal && realResult == 0) {
        std::fprintf(stderr, "  real result is zero (loop elided?)\n");
        ++failures;
    }
    return failures > 0 ? 1 : 0;
}

const std::vector<Case>& registeredCases() {
    static const std::vector<Case> cases = {
        {"gpu_runs_nonzero",          caseGpuRunsNonzero},
        {"batch_distinguishable",     caseBatchDistinguishable},
        {"empty_vs_real_result",      caseEmptyVsRealResult},
    };
    return cases;
}

}  // namespace

int main() {
    const std::vector<Case>& cases = registeredCases();
    if (cases.empty()) {
        std::fprintf(stderr, "B05 launch selftest: no cases registered; not a pass\n");
        return 5;  // kExitNoTestsRun
    }
    std::printf("B05 launch selftest: %d case(s)\n", static_cast<int>(cases.size()));
    int failed = 0;
    std::vector<std::string> failures;
    for (const auto& c : cases) {
        int rc = c.run();
        if (rc != 0) {
            ++failed;
            failures.emplace_back(c.name);
        }
    }
    std::printf("B05 launch selftest: executed=%d failed=%d\n",
                static_cast<int>(cases.size()), failed);
    for (const auto& n : failures) std::printf("  FAIL %s\n", n.c_str());
    if (failed > 0) return 4;  // kExitTestFailure
    return 0;
}
