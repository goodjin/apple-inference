// B05 launch benchmark tool entry point.
//
// docs/engine/tasks/B.md card B05: a minimal Metal submit/wait latency benchmark
// that measures single submit+wait and batched submit, separates CPU encode
// time from GPU execution time using GPU event timestamps, and compares an
// empty submission against a real task so an empty task is proven not to be
// optimized away (its result must match the real task's result).
//
// This card ships the tool and a short self-test only. Formal timing is a
// later card's job: this run does not pin clocks, does not throttle other
// load, and does not claim a performance win — it only reports what it measured.

#include "launch_bench.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

// Default batch sizes measured by the tool (the 1/2/4/8/16 ladder from the
// card). A later formal run may override these.
constexpr int kDefaultBatchSizes[] = {1, 2, 4, 8, 16};

// Default element count for the real task. Small on purpose: this is a launch
// latency tool, not a throughput tool — the goal is to measure submit/wait
// overhead, so the per-command work should be tiny.
constexpr std::size_t kDefaultElements = 4096;

void printUsage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s [--selftest] [--elements N] [--no-empty]\n"
        "  Measures Metal single submit+wait and batched submit latency for\n"
        "  batch sizes 1/2/4/8/16. CPU encode time and GPU execution time are\n"
        "  reported separately (GPU time uses the GPU's own timestamps). An empty\n"
        "  submission is run as a control. This is a short self-test run, not a\n"
        "  formal timing measurement.\n",
        prog);
}

// Run the short self-test: measure every batch size plus the empty control,
// assert every timed measurement is positive, the real-task result is nonzero
// and identical across batch sizes, and the empty control's result is 0.
int runSelftest(std::size_t elements, bool includeEmpty) {
    launch::Config config;
    config.elements = elements;
    config.batchSizes.assign(std::begin(kDefaultBatchSizes), std::end(kDefaultBatchSizes));
    config.warmupIterations = 2;
    config.timedIterations = 5;
    config.includeEmpty = includeEmpty;

    std::string error;
    auto results = launch::runBenchmark(config, error);
    if (results.empty() && !error.empty()) {
        std::fprintf(stderr, "launch selftest: run failed: %s\n", error.c_str());
        return 1;
    }

    int failures = 0;
    std::uint64_t realResult = 0;
    bool haveReal = false;
    std::printf("launch selftest: %zu scenario(s)\n", results.size());
    for (const auto& m : results) {
        if (m.scenario.usedGpu) {
            std::printf("  %-5s batch=%2d  cpu_enc=%9.6f s  gpu=%9.6f s  "
                        "wait=%9.6f s  result=%llu\n",
                        launch::workKindName(m.scenario.kind), m.scenario.batchSize,
                        m.cpuEncodeSeconds, m.gpuSeconds, m.cpuWaitSeconds,
                        static_cast<unsigned long long>(m.result));
            // gpuStartToEndSeconds is the same as gpuSeconds for a single
            // command buffer per iteration; it is kept as a named field in the
            // result struct (see header) but not printed here to avoid a
            // redundant column.
            if (m.cpuEncodeSeconds <= 0.0) {
                std::fprintf(stderr, "  FAIL: non-positive CPU encode time\n");
                ++failures;
            }
            if (m.gpuSeconds <= 0.0) {
                std::fprintf(stderr, "  FAIL: non-positive GPU time\n");
                ++failures;
            }
            if (m.scenario.kind == launch::WorkKind::Real) {
                if (!haveReal) { realResult = m.result; haveReal = true; }
                else if (m.result != realResult) {
                    std::fprintf(stderr,
                                 "  FAIL: real-task result %llu != first real result %llu\n",
                                 static_cast<unsigned long long>(m.result),
                                 static_cast<unsigned long long>(realResult));
                    ++failures;
                }
                if (m.result == 0) {
                    std::fprintf(stderr, "  FAIL: real-task result is zero (loop elided?)\n");
                    ++failures;
                }
            } else {  // Empty control
                if (m.result != 0) {
                    std::fprintf(stderr, "  FAIL: empty control result %llu (expected 0)\n",
                                 static_cast<unsigned long long>(m.result));
                    ++failures;
                }
            }
        } else {
            std::printf("  %-5s batch=%2d  (no GPU: %s)\n",
                        launch::workKindName(m.scenario.kind), m.scenario.batchSize,
                        m.error.empty() ? "unknown" : m.error.c_str());
            ++failures;
        }
    }

    if (failures > 0) {
        std::fprintf(stderr, "launch selftest: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("launch selftest: PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t elements = kDefaultElements;
    bool includeEmpty = true;
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--selftest") {
            selftest = true;
        } else if (arg == "--elements" && i + 1 < argc) {
            elements = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--no-empty") {
            includeEmpty = false;
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "launch: unknown option '%s'\n", arg.c_str());
            printUsage(argv[0]);
            return 2;
        }
    }

    if (selftest) return runSelftest(elements, includeEmpty);
    printUsage(argv[0]);
    return 0;
}
