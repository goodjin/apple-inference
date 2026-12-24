// B05 launch benchmark tool entry point.
//
// docs/engine/tasks/B.md card B05: a minimal Metal submit/wait latency benchmark
// that measures single submit+wait and batched submit, separates CPU encode
// time from GPU execution time using GPU event timestamps, and compares an
// empty submission against a real task so an empty task is proven not to be
// optimized away (its result must match the real task's result).
//
// Two entry points:
//   --selftest  a short fixed-iteration self-check (warmup=2, timed=5); its
//               behavior and the 3 ctest cases are unchanged.
//   --measure   the formal measurement entry: defaults to 30 timed iterations
//               (V3 wants >=30 raw samples per scenario), configurable warmup,
//               and emits structured per-iteration JSON to stdout (or --out).
//               Aggregation (mean/P50/P99) is the measurement side's job; the
//               tool only emits raw per-iteration values, keeping it minimal.

#include "launch_bench.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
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

// Default iteration counts.
constexpr int kDefaultMeasureIterations = 30;  // V3: >=30 raw samples
constexpr int kDefaultWarmup = 2;

// Escape a string for JSON. The only strings emitted are the device name and
// kind names; escape quotes, backslashes, and control chars defensively.
std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

// Run the short self-test: measure every batch size plus the empty control,
// assert every timed measurement is positive, the real-task result is nonzero
// and identical across batch sizes, and the empty control's result is 0.
int runSelftest(std::size_t elements, bool includeEmpty) {
    launch::Config config;
    config.elements = elements;
    config.batchSizes.assign(std::begin(kDefaultBatchSizes), std::end(kDefaultBatchSizes));
    config.warmupIterations = kDefaultWarmup;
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

// Build the structured per-iteration JSON for a measurement run.
std::string buildMeasureJson(const std::vector<launch::MeasurementSamples>& scenarios,
                             std::size_t elements, int warmup, int timed) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"tool\": \"b05_launch\",\n";
    os << "  \"elements\": " << elements << ",\n";
    os << "  \"warmupIterations\": " << warmup << ",\n";
    os << "  \"timedIterations\": " << timed << ",\n";
    os << "  \"scenarios\": [";
    bool firstScenario = true;
    for (const auto& sc : scenarios) {
        if (!firstScenario) os << ",";
        firstScenario = false;
        os << "\n    {\n";
        os << "      \"kind\": \"" << jsonEscape(launch::workKindName(sc.scenario.kind)) << "\",\n";
        os << "      \"batchSize\": " << sc.scenario.batchSize << ",\n";
        os << "      \"usedGpu\": " << (sc.scenario.usedGpu ? "true" : "false") << ",\n";
        os << "      \"gpuTimestamp\": " << (sc.gpuTimestamp ? "true" : "false") << ",\n";
        os << "      \"elements\": " << sc.elements << ",\n";
        os << "      \"result\": " << static_cast<unsigned long long>(sc.result) << ",\n";
        if (!sc.error.empty()) {
            os << "      \"error\": \"" << jsonEscape(sc.error) << "\",\n";
        }
        os << "      \"iterations\": [";
        bool firstSample = true;
        for (const auto& s : sc.samples) {
            if (!firstSample) os << ",";
            firstSample = false;
            os << "\n        {";
            os << "\"cpuEncodeSeconds\": " << s.cpuEncodeSeconds << ", ";
            os << "\"gpuSeconds\": " << s.gpuSeconds << ", ";
            os << "\"cpuWaitSeconds\": " << s.cpuWaitSeconds << ", ";
            os << "\"result\": " << static_cast<unsigned long long>(s.result);
            os << "}";
        }
        os << (sc.samples.empty() ? "" : "\n      ") << "]\n";
        os << "    }";
    }
    os << (scenarios.empty() ? "" : "\n  ") << "]\n";
    os << "}\n";
    return os.str();
}

// Run the formal measurement and emit per-iteration JSON. Returns the process
// exit code (0 ok, 1 if the run failed or no GPU was used).
int runMeasure(std::size_t elements, int warmup, int timed, bool includeEmpty,
               const std::string& outPath) {
    launch::Config config;
    config.elements = elements;
    config.batchSizes.assign(std::begin(kDefaultBatchSizes), std::end(kDefaultBatchSizes));
    config.warmupIterations = warmup;
    config.timedIterations = timed;
    config.includeEmpty = includeEmpty;

    std::string error;
    auto scenarios = launch::runBenchmarkPerIteration(config, error);
    if (scenarios.empty() && !error.empty()) {
        std::fprintf(stderr, "launch measure: run failed: %s\n", error.c_str());
        return 1;
    }

    std::string json = buildMeasureJson(scenarios, elements, warmup, timed);
    if (outPath.empty()) {
        std::fputs(json.c_str(), stdout);
    } else {
        std::ofstream f(outPath, std::ios::binary | std::ios::trunc);
        if (!f) {
            std::fprintf(stderr, "launch measure: cannot open --out '%s'\n", outPath.c_str());
            return 1;
        }
        f << json;
        if (!f) {
            std::fprintf(stderr, "launch measure: write failed for '%s'\n", outPath.c_str());
            return 1;
        }
        std::fprintf(stderr, "launch measure: wrote %zu scenario(s) to %s\n",
                     scenarios.size(), outPath.c_str());
    }

    // Verify every scenario used the GPU and produced samples; a scenario that
    // did not run on the GPU is a failure for this tool.
    int failures = 0;
    for (const auto& sc : scenarios) {
        if (!sc.scenario.usedGpu) {
            std::fprintf(stderr, "launch measure: scenario kind=%s batch=%d did not use GPU: %s\n",
                         launch::workKindName(sc.scenario.kind), sc.scenario.batchSize,
                         sc.error.empty() ? "unknown" : sc.error.c_str());
            ++failures;
            continue;
        }
        if (static_cast<int>(sc.samples.size()) != timed) {
            std::fprintf(stderr, "launch measure: scenario kind=%s batch=%d has %zu samples, expected %d\n",
                         launch::workKindName(sc.scenario.kind), sc.scenario.batchSize,
                         sc.samples.size(), timed);
            ++failures;
        }
        // GPU timestamp validation (conservative): a scenario that used the
        // GPU but whose timestamps were never populated has an untrustworthy
        // gpuSeconds. Fail the run rather than emit a bogus zero.
        if (sc.gpuTimestamp != true) {
            std::fprintf(stderr, "launch measure: scenario kind=%s batch=%d lacks GPU timestamps; gpuSeconds untrustworthy\n",
                         launch::workKindName(sc.scenario.kind), sc.scenario.batchSize);
            ++failures;
        }
        // Checksum contract: real nonzero, empty 0.
        if (sc.scenario.kind == launch::WorkKind::Real && sc.result == 0) {
            std::fprintf(stderr, "launch measure: real-task result is zero (loop elided?)\n");
            ++failures;
        }
    }
    return failures > 0 ? 1 : 0;
}

void printUsage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s [--selftest | --measure] [--elements N]\n"
        "        [--iterations N] [--warmup N] [--no-empty] [--out PATH]\n"
        "  Measures Metal single submit+wait and batched submit latency for\n"
        "  batch sizes 1/2/4/8/16. CPU encode time and GPU execution time are\n"
        "  reported separately (GPU time uses the GPU's own timestamps). An empty\n"
        "  submission is run as a control.\n"
        "\n"
        "  --selftest           short fixed self-check (warmup=2, timed=5), prints\n"
        "                       per-scenario means and asserts the checksum contract.\n"
        "  --measure            formal measurement: emits structured per-iteration\n"
        "                       JSON to stdout. Default 30 iterations (override with\n"
        "                       --iterations), warmup default 2 (--warmup). Aggregation\n"
        "                       (mean/P50/P99) is computed by the measurement side.\n"
        "  --elements N         real-task element count (default %zu).\n"
        "  --iterations N       --measure timed iterations (default %d, >=1).\n"
        "  --warmup N           untimed warmup iterations (default %d).\n"
        "  --no-empty           skip the empty control scenario.\n"
        "  --out PATH           write --measure JSON to PATH instead of stdout.\n"
        "  --help, -h           show this message.\n",
        prog, kDefaultElements, kDefaultMeasureIterations, kDefaultWarmup);
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t elements = kDefaultElements;
    int warmup = kDefaultWarmup;
    int iterations = kDefaultMeasureIterations;
    bool includeEmpty = true;
    bool selftest = false;
    bool measure = false;
    std::string outPath;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--selftest") {
            selftest = true;
        } else if (arg == "--measure") {
            measure = true;
        } else if (arg == "--elements" && i + 1 < argc) {
            elements = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--iterations" && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (arg == "--no-empty") {
            includeEmpty = false;
        } else if (arg == "--out" && i + 1 < argc) {
            outPath = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "launch: unknown option '%s'\n", arg.c_str());
            printUsage(argv[0]);
            return 2;
        }
    }

    if (selftest && measure) {
        std::fprintf(stderr, "launch: --selftest and --measure are mutually exclusive\n");
        return 2;
    }
    if (iterations < 1) iterations = 1;
    if (warmup < 0) warmup = 0;

    if (measure) return runMeasure(elements, warmup, iterations, includeEmpty, outPath);
    if (selftest) return runSelftest(elements, includeEmpty);
    printUsage(argv[0]);
    return 0;
}
