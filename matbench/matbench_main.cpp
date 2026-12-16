// B06 matrix benchmark tool entry point.
//
// docs/engine/tasks/B.md card B06: a minimal Metal matrix-multiply benchmark
// that measures the model's real shapes across vector / short-block / large-block
// M groups, records the CPU reference vs GPU max abs/rel error, device-path proof
// (kernel name + GPU event timestamps) and timing with the reduce kept outside
// the timed window, and reports "unknown" when the GPU path cannot be proven.
//
// This card ships the tool and a short self-test only. Formal timing is a later
// card's job: this run does not pin clocks, does not throttle other load, and
// does not claim a performance win — it only reports what it measured.

#include "matbench_bench.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void printUsage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s [--selftest] [--m M1,M2,...] [--warmup N] [--timed N]\n"
        "  Measures the model's real matrix shapes (QKV/KV/router/expert-FFN/output\n"
        "  projection) across vector (M=1), short-block (M=4/8/16) and large-block\n"
        "  (M=256/1024) groups. Reports CPU vs GPU max abs/rel error, kernel name\n"
        "  and GPU event timing. Sizes that cannot be proven on the GPU report\n"
        "  \"unknown\". This is a short self-test run, not a formal timing\n"
        "  measurement.\n",
        prog);
}

int runSelftest(int warmup, int timed) {
    matbench::Config config;
    config.warmupIterations = warmup;
    config.timedIterations = timed;

    std::string error;
    auto results = matbench::runBenchmark(config, error);
    if (results.empty() && !error.empty()) {
        std::fprintf(stderr, "matbench selftest: run failed: %s\n", error.c_str());
        return 1;
    }

    int failures = 0;
    std::printf("matbench selftest: %zu scenario(s)\n", results.size());
    for (const auto& m : results) {
        const char* sz = matbench::sizeGroupName(m.scenario.m);
        if (m.usedGpu) {
            std::printf("  %-18s M=%-5d %-12s  gpu=%9.6f s  maxAbs=%.3e maxRel=%.3e  "
                        "cs=%llu  kernel=%s\n",
                        matbench::shapeName(m.scenario.shape), m.scenario.m, sz,
                        m.gpuSeconds, m.error.maxAbs, m.error.maxRel,
                        static_cast<unsigned long long>(m.checksum),
                        m.kernelName.c_str());
            if (m.error.maxAbs > 1e-3f || m.error.maxRel > 1e-3f) {
                // N2: graded tolerance — only re-check with the shape's own bound
                // when the tight 1e-3 is exceeded; K=2048 uses 5e-2. Read the
                // real K from the shape's own dims (no reverse-inference from
                // the shape's enum identity).
                std::size_t kk = matbench::shapeK(m.scenario.shape);
                double ta = 0, tr = 0;
                matbench::toleranceFor(kk, ta, tr);
                if (m.error.maxAbs > ta || m.error.maxRel > tr) {
                    std::fprintf(stderr, "  FAIL: error above tolerance (K=%zu tol=%.1e)\n", kk, ta);
                    ++failures;
                }
            }
            if (m.gpuSeconds <= 0.0) {
                std::fprintf(stderr, "  FAIL: non-positive GPU time\n");
                ++failures;
            }
            if (m.kernelName.empty()) {
                std::fprintf(stderr, "  FAIL: GPU used but kernel name empty\n");
                ++failures;
            }
            if (m.checksum == 0) {
                std::fprintf(stderr, "  FAIL: checksum is zero (loop may have been elided)\n");
                ++failures;
            }
        } else {
            std::printf("  %-18s M=%-5d %-12s  (unknown: %s)\n",
                        matbench::shapeName(m.scenario.shape), m.scenario.m, sz,
                        m.timingUnknown.empty() ? "unknown" : m.timingUnknown.c_str());
            // A scenario that reported usedGpu=false is a failure for this card:
            // the tool must actually run on the GPU or say "unknown".
            ++failures;
        }
    }

    if (failures > 0) {
        std::fprintf(stderr, "matbench selftest: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("matbench selftest: PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    int warmup = 2;
    int timed = 5;
    std::string mList;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--selftest") {
            selftest = true;
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (arg == "--timed" && i + 1 < argc) {
            timed = std::atoi(argv[++i]);
        } else if (arg == "--m" && i + 1 < argc) {
            mList = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "matbench: unknown option '%s'\n", arg.c_str());
            printUsage(argv[0]);
            return 2;
        }
    }

    if (selftest) {
        if (!mList.empty()) {
            matbench::Config c;
            c.warmupIterations = warmup;
            c.timedIterations = timed;
            // parse M list
            std::string cur;
            for (char ch : mList) {
                if (ch == ',') { if (!cur.empty()) { c.mLadder.push_back(std::atoi(cur.c_str())); cur.clear(); } }
                else cur += ch;
            }
            if (!cur.empty()) c.mLadder.push_back(std::atoi(cur.c_str()));
            std::string err;
            auto r = matbench::runBenchmark(c, err);
            if (r.empty() && !err.empty()) { std::fprintf(stderr, "matbench: %s\n", err.c_str()); return 1; }
            int fails = 0;
            std::printf("matbench selftest: %zu scenario(s)\n", r.size());
            for (const auto& m : r) {
                const char* sz = matbench::sizeGroupName(m.scenario.m);
                if (m.usedGpu) {
                    std::printf("  %-18s M=%-5d %-12s  gpu=%9.6f s  maxAbs=%.3e maxRel=%.3e  "
                                "cs=%llu  kernel=%s\n",
                                matbench::shapeName(m.scenario.shape), m.scenario.m, sz,
                                m.gpuSeconds, m.error.maxAbs, m.error.maxRel,
                                static_cast<unsigned long long>(m.checksum), m.kernelName.c_str());
                    // N2: graded tolerance by the shape's real K (read from the
                    // shape's own dims, not reverse-inferred from its identity).
                    std::size_t kk = matbench::shapeK(m.scenario.shape);
                    double ta = 0, tr = 0;
                    matbench::toleranceFor(kk, ta, tr);
                    if (m.error.maxAbs > ta || m.error.maxRel > tr || m.gpuSeconds <= 0.0 || m.kernelName.empty() || m.checksum == 0) ++fails;
                } else {
                    std::printf("  %-18s M=%-5d %-12s  (unknown: %s)\n",
                                matbench::shapeName(m.scenario.shape), m.scenario.m, sz,
                                m.timingUnknown.empty() ? "unknown" : m.timingUnknown.c_str());
                    ++fails;
                }
            }
            if (fails) { std::fprintf(stderr, "matbench selftest: %d failure(s)\n", fails); return 1; }
            std::printf("matbench selftest: PASS\n");
            return 0;
        }
        return runSelftest(warmup, timed);
    }
    printUsage(argv[0]);
    return 0;
}
