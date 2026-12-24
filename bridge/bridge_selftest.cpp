// Self-test for the A05 bridge module.
//
// docs/engine/tasks/A.md card A05 acceptance:
//   - Real MTLDevice enumeration (the Metal-capable GPU of the running machine).
//   - Objective-C++ runtime-compiled MSL, loaded, executed.
//   - GPU result exactly equals CPU reference, including tail-block boundaries.
//   - No device → explicit failure reason (no silent CPU fallback).
//
// V0 requires: each stage (MSL compile, pipeline, execution) is a separate
// evidence point. This test drives all three through the production bridge
// entry points and checks CPU == GPU bit-for-bit for float32 addition.

#include "metal_bridge.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int (*run)();  // 0 = pass, non-zero = failure (return value = diagnostic code)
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
        int rc = c.run();
        if (rc != 0) {
            ++results.failed;
            results.failures.emplace_back(c.name);
        }
    }
    return results;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

bool vectorsEqual(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        // Exact bit-for-bit comparison — float32 addition is deterministic
        // when both operands and operation are identical.
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return false;
    }
    return true;
}

// Generate a vector of `n` floats with a deterministic pattern.
std::vector<float> makePattern(std::size_t n, float seed) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = seed + static_cast<float>(i) * 0.001f;
    }
    return v;
}

// ---------------------------------------------------------------------------
// Positive test cases
// ---------------------------------------------------------------------------

// Test 1: device enumeration returns at least one device on this Apple Silicon Mac.
int caseDeviceEnumeration() {
    std::string reason;
    auto devices = bridge::enumerateDevices(reason);
    if (devices.empty()) {
        std::fprintf(stderr, "  device enumeration failed: %s\n", reason.c_str());
        return 1;
    }
    if (devices[0].name.empty()) {
        std::fprintf(stderr, "  device name is empty\n");
        return 2;
    }
    std::printf("  found device: %s (registry=%s, lowPower=%d, headless=%d)\n",
                devices[0].name.c_str(), devices[0].registryId.c_str(),
                devices[0].isLowPower, devices[0].isHeadless);
    return 0;
}

// Test 2: GPU vector-add with a size that is NOT a multiple of any typical
// threadgroup width (e.g. 1024), to exercise the tail block.
int caseGpuVectorAddBasic() {
    const std::size_t n = 1025;  // 1 element past a round 1024
    auto a = makePattern(n, 1.0f);
    auto b = makePattern(n, 2.0f);

    bridge::VectorAddResult gpuResult;
    std::string error;
    if (!bridge::runVectorAddGpu(a, b, gpuResult, error)) {
        std::fprintf(stderr, "  GPU runVectorAddGpu failed: %s\n", error.c_str());
        return 1;
    }

    if (!gpuResult.usedGpu) {
        std::fprintf(stderr, "  result.usedGpu is false — not a real GPU run\n");
        return 2;
    }
    if (gpuResult.output.size() != n) {
        std::fprintf(stderr, "  output size %zu != expected %zu\n", gpuResult.output.size(), n);
        return 3;
    }

    auto cpuResult = bridge::runVectorAddCpu(a, b);
    if (!vectorsEqual(gpuResult.output, cpuResult.output)) {
        // Find first divergence for diagnostics.
        for (std::size_t i = 0; i < n; ++i) {
            if (gpuResult.output[i] != cpuResult.output[i]) {
                std::fprintf(stderr,
                             "  mismatch at index %zu: gpu=%.9g cpu=%.9g\n",
                             i, gpuResult.output[i], cpuResult.output[i]);
                break;
            }
        }
        return 4;
    }
    return 0;
}

// Test 3: GPU vector-add with boundary sizes: 0, 1, 2, 3, 7, 128, 1023, 1024.
int caseGpuVectorAddBoundaries() {
    const std::size_t sizes[] = {0, 1, 2, 3, 7, 128, 1023, 1024};
    for (std::size_t n : sizes) {
        auto a = makePattern(n, 0.5f);
        auto b = makePattern(n, 1.5f);

        bridge::VectorAddResult gpuResult;
        std::string error;
        if (n > 0) {
            if (!bridge::runVectorAddGpu(a, b, gpuResult, error)) {
                std::fprintf(stderr, "  GPU failed for n=%zu: %s\n", n, error.c_str());
                return 1;
            }
            if (!gpuResult.usedGpu) {
                std::fprintf(stderr, "  not GPU for n=%zu\n", n);
                return 2;
            }
        } else {
            // n == 0: empty input, should succeed with empty output
            if (!bridge::runVectorAddGpu(a, b, gpuResult, error)) {
                std::fprintf(stderr, "  GPU failed for n=0: %s\n", error.c_str());
                return 3;
            }
        }

        auto cpuResult = bridge::runVectorAddCpu(a, b);
        if (!vectorsEqual(gpuResult.output, cpuResult.output)) {
            std::fprintf(stderr, "  mismatch for n=%zu\n", n);
            return 4;
        }
    }
    return 0;
}

// Test 4: larger vector to exercise multiple threadgroups.
int caseGpuVectorAddLarge() {
    const std::size_t n = 1 << 20;  // 1M elements
    auto a = makePattern(n, -1.0f);
    auto b = makePattern(n, 1.0f);

    bridge::VectorAddResult gpuResult;
    std::string error;
    if (!bridge::runVectorAddGpu(a, b, gpuResult, error)) {
        std::fprintf(stderr, "  GPU failed for n=%zu: %s\n", n, error.c_str());
        return 1;
    }

    auto cpuResult = bridge::runVectorAddCpu(a, b);
    if (!vectorsEqual(gpuResult.output, cpuResult.output)) {
        for (std::size_t i = 0; i < n; ++i) {
            if (gpuResult.output[i] != cpuResult.output[i]) {
                std::fprintf(stderr, "  mismatch at index %zu of %zu\n", i, n);
                break;
            }
        }
        return 2;
    }
    return 0;
}

// Test 5: verify GPU error string is meaningful when GPU is unavailable
// (simulated by passing mismatched sizes — this exercises the error path
// without requiring actual GPU removal).
int caseGpuInputMismatch() {
    std::vector<float> a = {1.0f, 2.0f};
    std::vector<float> b = {1.0f};  // different size

    bridge::VectorAddResult result;
    std::string error;
    bool ok = bridge::runVectorAddGpu(a, b, result, error);
    if (ok) {
        std::fprintf(stderr, "  mismatched input sizes should have failed\n");
        return 1;
    }
    if (error.empty()) {
        std::fprintf(stderr, "  error detail should not be empty\n");
        return 2;
    }
    return 0;
}

// Test 6: CPU reference is self-consistent for known values.
int caseCpuReference() {
    std::vector<float> a = {1.0f, 2.0f, 3.0f};
    std::vector<float> b = {4.0f, 5.0f, 6.0f};
    auto result = bridge::runVectorAddCpu(a, b);
    if (result.output.size() != 3) return 1;
    if (result.output[0] != 5.0f) return 2;
    if (result.output[1] != 7.0f) return 3;
    if (result.output[2] != 9.0f) return 4;
    return 0;
}

// ---------------------------------------------------------------------------

const std::vector<Case>& registeredCases() {
    static const std::vector<Case> cases = {
        {"device_enumeration",              caseDeviceEnumeration},
        {"gpu_vector_add_basic",            caseGpuVectorAddBasic},
        {"gpu_vector_add_boundaries",       caseGpuVectorAddBoundaries},
        {"gpu_vector_add_large",            caseGpuVectorAddLarge},
        {"gpu_input_mismatch_error",        caseGpuInputMismatch},
        {"cpu_reference_correctness",       caseCpuReference},
    };
    return cases;
}

}  // namespace

int main() {
    const std::vector<Case>& cases = registeredCases();
    if (cases.empty()) {
        std::fprintf(stderr, "A05 bridge selftest: no cases registered; not a pass\n");
        return 5;  // kExitNoTestsRun
    }

    std::printf("A05 bridge selftest: %d case(s)\n", static_cast<int>(cases.size()));
    Results results = runCases(cases);
    std::printf("A05 bridge selftest: executed=%d failed=%d\n",
                results.executed, results.failed);
    for (const std::string& name : results.failures) {
        std::printf("  FAIL %s\n", name.c_str());
    }
    if (results.failed > 0) return 4;  // kExitTestFailure
    return 0;
}
