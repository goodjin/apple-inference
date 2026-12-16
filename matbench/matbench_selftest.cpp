// Dedicated ctest for the B06 matrix benchmark.
//
// docs/engine/tasks/B.md card B06专属验收 requires this test to be discoverable
// by ctest and to assert:
//   - every scenario's GPU result is within tolerance of the CPU reference
//     (max abs/rel error small), the GPU path is proven (kernel name + GPU time),
//     and the forced-consume checksum is nonzero,
//   - the CPU reference is computed independently (not by the kernel under test),
//   - all three M groups (vector / short-block / large-block) and all required
//     shapes are covered,
//   - a scenario that cannot be proven on the GPU reports "unknown" rather than
//     silently passing as GPU.

#include "matbench_bench.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int (*run)();
};

// Required shapes (card B06): QKV, KV, router, expert FFN, output projection.
// SSM is optional and checked separately.
int caseRequiredShapesOnGpu() {
    matbench::Config config;
    config.shapes = {matbench::Shape::QkvProjection, matbench::Shape::KvProjection,
                     matbench::Shape::Router, matbench::Shape::ExpertFfn,
                     matbench::Shape::OutputProjection};
    config.mLadder = {1, 4, 8, 16, 256, 1024};
    config.warmupIterations = 1;
    config.timedIterations = 2;

    std::string error;
    auto results = matbench::runBenchmark(config, error);
    if (results.empty()) {
        std::fprintf(stderr, "  no results (error: %s)\n", error.c_str());
        return 1;
    }
    int failures = 0;
    bool sawVector = false, sawShort = false, sawLarge = false;
    for (const auto& m : results) {
        if (!m.usedGpu) {
            std::fprintf(stderr, "  %s M=%d not proven on GPU: %s\n",
                         matbench::shapeName(m.scenario.shape), m.scenario.m,
                         m.timingUnknown.c_str());
            ++failures;
            continue;
        }
        const char* sz = matbench::sizeGroupName(m.scenario.m);
        if (std::string(sz) == "vector") sawVector = true;
        if (std::string(sz) == "short-block") sawShort = true;
        if (std::string(sz) == "large-block") sawLarge = true;
        if (m.error.maxAbs > 1e-3f || m.error.maxRel > 1e-3f) {
            std::fprintf(stderr, "  %s M=%d error above tolerance: maxAbs=%.3e maxRel=%.3e\n",
                         matbench::shapeName(m.scenario.shape), m.scenario.m,
                         m.error.maxAbs, m.error.maxRel);
            ++failures;
        }
        if (m.kernelName.empty()) {
            std::fprintf(stderr, "  %s M=%d kernel name empty\n",
                         matbench::shapeName(m.scenario.shape), m.scenario.m);
            ++failures;
        }
        if (m.checksum == 0) {
            std::fprintf(stderr, "  %s M=%d checksum zero\n",
                         matbench::shapeName(m.scenario.shape), m.scenario.m);
            ++failures;
        }
        if (m.gpuSeconds <= 0.0) {
            std::fprintf(stderr, "  %s M=%d non-positive GPU time\n",
                         matbench::shapeName(m.scenario.shape), m.scenario.m);
            ++failures;
        }
    }
    if (!sawVector) { std::fprintf(stderr, "  no vector (M=1) scenario\n"); ++failures; }
    if (!sawShort) { std::fprintf(stderr, "  no short-block scenario\n"); ++failures; }
    if (!sawLarge) { std::fprintf(stderr, "  no large-block scenario\n"); ++failures; }
    return failures > 0 ? 1 : 0;
}

// The CPU reference must be independent of the GPU kernel: verify cpuMatmul
// produces the known result for a small case and rejects mismatched shapes.
int caseCpuReferenceIndependent() {
    // 2x3 @ 3x2 = 2x2, hand-computable.
    std::vector<float> a = {1, 2, 3, 4, 5, 6};   // [2,3]
    std::vector<float> b = {1, 0, 0, 1, 1, 1};   // [3,2]
    std::vector<float> out;
    if (!matbench::cpuMatmul(a, 2, 3, b, 2, out)) {
        std::fprintf(stderr, "  cpuMatmul returned false on valid input\n");
        return 1;
    }
    // Row0: [1*1+2*0+3*1, 1*0+2*1+3*1] = [4, 5]
    // Row1: [4*1+5*0+6*1, 4*0+5*1+6*1] = [10, 11]
    std::vector<float> expect = {4, 5, 10, 11};
    for (std::size_t i = 0; i < expect.size(); ++i) {
        if (out[i] != expect[i]) {
            std::fprintf(stderr, "  cpuMatmul[%zu]=%f expected %f\n", i, out[i], expect[i]);
            return 2;
        }
    }
    // Mismatched shape must be rejected.
    std::vector<float> short_a = {1, 2};
    if (matbench::cpuMatmul(short_a, 2, 3, b, 2, out)) {
        std::fprintf(stderr, "  cpuMatmul accepted a mismatched A shape\n");
        return 3;
    }
    return 0;
}

// A scenario with a degenerate M must not claim a GPU run.
int caseNoGpuClaimOnBadInput() {
    matbench::Config config;
    config.shapes = {matbench::Shape::Router};
    config.mLadder = {0};  // degenerate
    config.warmupIterations = 0;
    config.timedIterations = 1;
    std::string error;
    auto results = matbench::runBenchmark(config, error);
    if (results.empty()) return 1;
    if (results[0].usedGpu) {
        std::fprintf(stderr, "  M=0 claimed usedGpu=true\n");
        return 2;
    }
    return 0;
}

const std::vector<Case>& registeredCases() {
    static const std::vector<Case> cases = {
        {"required_shapes_on_gpu", caseRequiredShapesOnGpu},
        {"cpu_reference_independent", caseCpuReferenceIndependent},
        {"no_gpu_claim_on_bad_input", caseNoGpuClaimOnBadInput},
    };
    return cases;
}

}  // namespace

int main() {
    const std::vector<Case>& cases = registeredCases();
    if (cases.empty()) {
        std::fprintf(stderr, "B06 matbench selftest: no cases registered; not a pass\n");
        return 5;  // kExitNoTestsRun
    }
    std::printf("B06 matbench selftest: %d case(s)\n", static_cast<int>(cases.size()));
    int failed = 0;
    std::vector<std::string> failures;
    for (const auto& c : cases) {
        int rc = c.run();
        if (rc != 0) {
            ++failed;
            failures.emplace_back(c.name);
        }
    }
    std::printf("B06 matbench selftest: executed=%d failed=%d\n",
                static_cast<int>(cases.size()), failed);
    for (const auto& n : failures) std::printf("  FAIL %s\n", n.c_str());
    if (failed > 0) return 4;  // kExitTestFailure
    return 0;
}
