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

// N3: the forced-consume checksum must be checked against a CPU reference, not
// by self-proving (real ^ 0x80000000 is always != real). The GPU kernel
// computes the XOR of elemHash over all live elements — independent of
// threadgroup width — so the CPU can reproduce it exactly. We recompute that
// XOR-fold on the CPU over the same seeded source pattern and assert the GPU
// checksum equals it. A mismatch means the kernel is not hashing the data it
// touched (a real corruption of the forced-consume path).

namespace {

// Mirror of the MSL elemHash (FNV-like) on the raw uint32 bits of a float4.
std::uint32_t elemHashBits(std::uint32_t x, std::uint32_t y,
                           std::uint32_t z, std::uint32_t w) {
    return x ^ (y * 16777619u) ^ (z * 2246822519u) ^ (w * 2654435761u);
}

// CPU reference for the read/copy checksum: the source buffer is seeded with
// `uint32 slot = slot * 2654435761` for slot in [0, elements*4), so element i
// holds four consecutive uint32 slots (4i, 4i+1, 4i+2, 4i+3). The checksum is
// the XOR of elemHash over all elements, exactly as the GPU computes it. This
// is independent of threadgroup width, so the comparison is exact.
std::uint64_t cpuReferenceChecksum(std::size_t elements) {
    const std::uint32_t kGolden = 2654435761u;
    std::uint32_t sink = 0u;
    for (std::size_t i = 0; i < elements; ++i) {
        std::uint32_t v[4];
        for (int k = 0; k < 4; ++k) {
            std::size_t slot = (i * 4) + k;
            v[k] = static_cast<std::uint32_t>(slot * kGolden);
        }
        sink ^= elemHashBits(v[0], v[1], v[2], v[3]);
    }
    return sink;
}

}  // namespace

int caseChecksumMatchesCpuReference() {
    bandwidth::Config config;
    config.largeSizes = {16u * 1024u * 1024u};
    config.smallSizes = {};
    config.warmupIterations = 1;
    config.timedIterations = 2;
    bandwidth::Options options;
    options.includeSmall = false;

    std::string error;
    auto r = bandwidth::runBenchmark(config, options, error);
    if (r.empty()) {
        std::fprintf(stderr, "  run failed: %s\n", error.c_str());
        return 1;
    }
    // The read scenario (r[0]) hashes the seeded source pattern; its checksum
    // must equal the CPU reference computed over the same pattern.
    const auto& m = r[0];
    if (!m.scenario.usedGpu) {
        std::fprintf(stderr, "  read scenario not on GPU: %s\n", m.error.c_str());
        return 2;
    }
    if (m.scenario.kind != bandwidth::Kind::Read) {
        std::fprintf(stderr, "  expected first scenario to be read\n");
        return 3;
    }
    std::size_t elements = (16u * 1024u * 1024u) / 16u;
    std::uint64_t ref = cpuReferenceChecksum(elements);
    if (ref == 0) {
        std::fprintf(stderr, "  CPU reference is zero (test setup bug)\n");
        return 4;
    }
    if (static_cast<std::uint64_t>(m.checksum) != ref) {
        std::fprintf(stderr,
                     "  GPU checksum %llu != CPU reference %llu\n",
                     static_cast<unsigned long long>(m.checksum),
                     static_cast<unsigned long long>(ref));
        return 5;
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
    bool hasLarge = false, hasSmall = false;
    for (const auto& m : results) {
        if (!m.scenario.usedGpu) continue;
        if (m.scenario.sizeClass == bandwidth::SizeClass::Large) hasLarge = true;
        if (m.scenario.sizeClass == bandwidth::SizeClass::Small) hasSmall = true;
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
        {"checksum_matches_cpu_reference", caseChecksumMatchesCpuReference},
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
