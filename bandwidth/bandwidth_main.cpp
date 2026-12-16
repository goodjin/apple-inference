// B04 bandwidth tool entry point.
//
// docs/engine/tasks/B.md card B04: a minimal Metal memory-bandwidth benchmark
// that measures read / write / copy for large (> LLC) and small (< LLC) working
// sets, forces consumption of a checksum so the loop cannot be optimized away,
// and reports raw events plus sustained GB/s and GiB/s separately.
//
// This card ships the tool and a short self-test only. Formal timing is a later
// card's job: this run does not pin clocks, does not throttle other load, and
// does not claim a performance win — it only reports what it measured.

#include "bandwidth_bench.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

// Default working sets. The large set is sized well above a typical Apple-Silicon
// LLC; the small set sits below it. Exact LLC boundaries are device-specific and
// owned by the formal run; these defaults just exercise both regimes.
constexpr std::size_t kDefaultLargeSizes[] = {
    16u * 1024u * 1024u,        // 16 MiB
    64u * 1024u * 1024u,        // 64 MiB
};
constexpr std::size_t kDefaultSmallSizes[] = {
    256u * 1024u,               // 256 KiB
    1024u * 1024u,              // 1 MiB
};

void printUsage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s [--selftest] [--read] [--write] [--copy] [--no-small]\n"
        "  Measures Metal read/write/copy bandwidth for large (> LLC) and small\n"
        "  (< LLC) working sets. Reports GB/s and GiB/s separately. This is a short\n"
        "  self-test run, not a formal timing measurement.\n",
        prog);
}

int runSelftest() {
    bandwidth::Config config;
    config.largeSizes.assign(std::begin(kDefaultLargeSizes), std::end(kDefaultLargeSizes));
    config.smallSizes.assign(std::begin(kDefaultSmallSizes), std::end(kDefaultSmallSizes));
    config.warmupIterations = 1;
    config.timedIterations = 3;
    bandwidth::Options options;  // all on, small included

    std::string error;
    auto results = bandwidth::runBenchmark(config, options, error);
    if (results.empty() && !error.empty()) {
        std::fprintf(stderr, "bandwidth selftest: run failed: %s\n", error.c_str());
        return 1;
    }

    int failures = 0;
    std::printf("bandwidth selftest: %zu scenario(s)\n", results.size());
    for (const auto& m : results) {
        if (m.scenario.usedGpu) {
            std::printf("  %-6s %8zu B  %8.3f GB/s  %8.3f GiB/s  moved=%llu B  cs=%llu\n",
                        bandwidth::kindName(m.scenario.kind), m.scenario.bytes,
                        m.gbps, m.gibps,
                        static_cast<unsigned long long>(m.bytesMoved),
                        static_cast<unsigned long long>(m.checksum));
            if (m.checksum == 0) {
                std::fprintf(stderr, "  FAIL: checksum is zero (loop may have been elided)\n");
                ++failures;
            }
            if (m.gbps <= 0.0) {
                std::fprintf(stderr, "  FAIL: non-positive bandwidth\n");
                ++failures;
            }
        } else {
            std::printf("  %-6s %8zu B  (no GPU: %s)\n",
                        bandwidth::kindName(m.scenario.kind), m.scenario.bytes,
                        m.error.empty() ? "unknown" : m.error.c_str());
            // A scenario that reported usedGpu=false is a failure for this card:
            // the tool must actually run on the GPU or say so explicitly.
            ++failures;
        }
    }

    if (failures > 0) {
        std::fprintf(stderr, "bandwidth selftest: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("bandwidth selftest: PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--selftest") {
            selftest = true;
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "bandwidth: unknown option '%s'\n", arg.c_str());
            printUsage(argv[0]);
            return 2;
        }
    }

    if (selftest) return runSelftest();
    printUsage(argv[0]);
    return 0;
}
