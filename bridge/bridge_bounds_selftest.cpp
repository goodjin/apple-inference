// Dedicated boundary/error-path tests for the A05 bridge.
//
// These cases exist because review 9c57a9cc found four gaps in the original
// bridge that the main selftest did not cover:
//   A. runVectorAddCpu read b out of bounds when b was shorter than a.
//   B. runVectorAddGpu accepted "a empty, b non-empty" and reported usedGpu.
//   C. A zero-length GPU run claimed usedGpu without submitting any work.
//   D. A failed GPU call left the previous successful run's output/backend/
//      usedGpu in the caller's VectorAddResult (stale success residue).
//   Plus: nil NSString -> std::string is undefined behaviour.
//
// Each case below drives the production bridge entry points and asserts the
// corrected contract. Nothing here calls a model, installs anything, or touches
// the network — it only links the bridge and runs on the local Metal device.

#include "metal_bridge.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int (*run)();  // 0 = pass, non-zero = failure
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

std::vector<float> pattern(std::size_t n, float seed) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = seed + static_cast<float>(i) * 0.001f;
    }
    return v;
}

bool bitEqual(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Finding A — CPU reference must not read b past its end when b is shorter.
// ---------------------------------------------------------------------------
int caseCpuLengthGuard() {
    // a longer than b: previously read past b (ASan heap-buffer-overflow).
    std::vector<float> a = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> b = {1, 2};
    auto r = bridge::runVectorAddCpu(a, b);
    // The contract is "no out-of-bounds read". A mismatched-length CPU call
    // produces no meaningful output; it must be empty rather than garbage.
    if (!r.output.empty()) {
        std::fprintf(stderr, "  CPU mismatched lengths produced %zu outputs, expected 0\n",
                     r.output.size());
        return 1;
    }
    if (r.usedGpu) {
        std::fprintf(stderr, "  CPU reference reported usedGpu=true\n");
        return 2;
    }

    // b longer than a: symmetric case.
    std::vector<float> a2 = {1, 2};
    std::vector<float> b2 = {1, 2, 3, 4, 5, 6, 7, 8};
    auto r2 = bridge::runVectorAddCpu(a2, b2);
    if (!r2.output.empty()) {
        std::fprintf(stderr, "  CPU (b longer) produced %zu outputs, expected 0\n",
                     r2.output.size());
        return 3;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Finding B — GPU must reject "a empty, b non-empty" (both directions).
// ---------------------------------------------------------------------------
int caseGpuRejectEmptyVsNonEmpty() {
    // a empty, b non-empty.
    {
        std::vector<float> a;
        std::vector<float> b = {1.0f, 2.0f, 3.0f};
        bridge::VectorAddResult result;
        std::string error;
        bool ok = bridge::runVectorAddGpu(a, b, result, error);
        if (ok) {
            std::fprintf(stderr, "  a=0 b=3 was accepted; must be rejected\n");
            return 1;
        }
        if (result.usedGpu) {
            std::fprintf(stderr, "  a=0 b=3 reported usedGpu=true on failure\n");
            return 2;
        }
        if (!result.output.empty()) {
            std::fprintf(stderr, "  a=0 b=3 left %zu outputs on failure\n",
                         result.output.size());
            return 3;
        }
        if (error.empty()) {
            std::fprintf(stderr, "  a=0 b=3 gave no error detail\n");
            return 4;
        }
    }
    // b empty, a non-empty (the reverse direction).
    {
        std::vector<float> a = {1.0f, 2.0f, 3.0f};
        std::vector<float> b;
        bridge::VectorAddResult result;
        std::string error;
        bool ok = bridge::runVectorAddGpu(a, b, result, error);
        if (ok) {
            std::fprintf(stderr, "  a=3 b=0 was accepted; must be rejected\n");
            return 5;
        }
        if (result.usedGpu) {
            std::fprintf(stderr, "  a=3 b=0 reported usedGpu=true on failure\n");
            return 6;
        }
        if (!result.output.empty()) {
            std::fprintf(stderr, "  a=3 b=0 left %zu outputs on failure\n",
                         result.output.size());
            return 7;
        }
        if (error.empty()) {
            std::fprintf(stderr, "  a=3 b=0 gave no error detail\n");
            return 8;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Finding C — zero-length input must NOT claim usedGpu.
// ---------------------------------------------------------------------------
int caseGpuZeroLengthNoGpuClaim() {
    std::vector<float> a, b;
    bridge::VectorAddResult result;
    std::string error;
    bool ok = bridge::runVectorAddGpu(a, b, result, error);
    if (!ok) {
        std::fprintf(stderr, "  zero-length run failed: %s\n", error.c_str());
        return 1;
    }
    // It is a valid (trivial) request, but it submitted no GPU work.
    if (result.usedGpu) {
        std::fprintf(stderr, "  zero-length run claimed usedGpu=true without GPU work\n");
        return 2;
    }
    if (!result.output.empty()) {
        std::fprintf(stderr, "  zero-length run produced %zu outputs, expected 0\n",
                     result.output.size());
        return 3;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Finding D — a failed call must not leave the previous success in place.
// ---------------------------------------------------------------------------
int caseGpuNoStaleResidueOnFailure() {
    // First, a successful GPU run so `result` holds a real success state.
    auto a = pattern(1025, 1.0f);  // tail-block size, forces GPU work
    auto b = pattern(1025, 2.0f);
    bridge::VectorAddResult result;
    std::string error;
    if (!bridge::runVectorAddGpu(a, b, result, error)) {
        std::fprintf(stderr, "  setup GPU run failed: %s\n", error.c_str());
        return 1;
    }
    if (!result.usedGpu || result.output.size() != 1025) {
        std::fprintf(stderr, "  setup GPU run not a real success (usedGpu=%d size=%zu)\n",
                     result.usedGpu, result.output.size());
        return 2;
    }

    // Now reuse the SAME result object with a failing (mismatched) input.
    error.clear();
    std::vector<float> badA = {1, 2, 3, 4};
    std::vector<float> badB = {1, 2};
    bool ok = bridge::runVectorAddGpu(badA, badB, result, error);
    if (ok) {
        std::fprintf(stderr, "  mismatched reuse was accepted; must be rejected\n");
        return 3;
    }
    // The failed call must have cleared the previous success completely.
    if (result.usedGpu) {
        std::fprintf(stderr, "  failed reuse left usedGpu=true (stale residue)\n");
        return 4;
    }
    if (!result.output.empty()) {
        std::fprintf(stderr, "  failed reuse left %zu stale outputs\n", result.output.size());
        return 5;
    }
    if (result.backend == "metal") {
        std::fprintf(stderr, "  failed reuse left backend='metal' (stale residue)\n");
        return 6;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// nil-string handling — device name must not crash / read garbage.
// ---------------------------------------------------------------------------
int caseDeviceNameNoNilString() {
    // We cannot force MTLDevice.name to be nil, but we can at least confirm the
    // enumeration + a real GPU run both leave a non-empty, non-garbage name and
    // that the GPU result still equals the CPU reference.
    std::string reason;
    auto devices = bridge::enumerateDevices(reason);
    if (devices.empty()) {
        // No GPU on this machine: the no-device path is the contract here.
        std::printf("  (no Metal device; enumeration reason: %s)\n", reason.c_str());
        return 0;
    }
    if (devices[0].name.empty()) {
        std::fprintf(stderr, "  enumerated device has empty name\n");
        return 1;
    }

    auto a = pattern(4096, -1.0f);
    auto b = pattern(4096, 1.0f);
    bridge::VectorAddResult gpu;
    std::string error;
    if (!bridge::runVectorAddGpu(a, b, gpu, error)) {
        std::fprintf(stderr, "  GPU run failed: %s\n", error.c_str());
        return 2;
    }
    if (!gpu.usedGpu) {
        std::fprintf(stderr, "  GPU run did not use GPU\n");
        return 3;
    }
    auto cpu = bridge::runVectorAddCpu(a, b);
    if (!bitEqual(gpu.output, cpu.output)) {
        std::fprintf(stderr, "  GPU and CPU results differ for n=4096\n");
        return 4;
    }
    std::printf("  device name='%s' GPU==CPU for n=4096\n", gpu.deviceName.c_str());
    return 0;
}

// ---------------------------------------------------------------------------
// Real GPU vs CPU equality across the review-relevant boundary sizes, both
// non-empty directions, so a passing GPU path is never a CPU impostor.
// ---------------------------------------------------------------------------
int caseGpuEqualsCpuBoundaries() {
    const std::size_t sizes[] = {1, 2, 3, 7, 128, 1023, 1024, 1025};
    for (std::size_t n : sizes) {
        auto a = pattern(n, 0.5f);
        auto b = pattern(n, 1.5f);
        bridge::VectorAddResult gpu;
        std::string error;
        if (!bridge::runVectorAddGpu(a, b, gpu, error)) {
            std::fprintf(stderr, "  GPU failed for n=%zu: %s\n", n, error.c_str());
            return 1;
        }
        if (!gpu.usedGpu) {
            std::fprintf(stderr, "  not GPU for n=%zu\n", n);
            return 2;
        }
        if (gpu.output.size() != n) {
            std::fprintf(stderr, "  output size %zu != %zu for n=%zu\n",
                         gpu.output.size(), n, n);
            return 3;
        }
        auto cpu = bridge::runVectorAddCpu(a, b);
        if (!bitEqual(gpu.output, cpu.output)) {
            std::fprintf(stderr, "  GPU!=CPU for n=%zu\n", n);
            return 4;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------

const std::vector<Case>& registeredCases() {
    static const std::vector<Case> cases = {
        {"cpu_length_guard_no_oob",        caseCpuLengthGuard},
        {"gpu_reject_empty_vs_nonempty",   caseGpuRejectEmptyVsNonEmpty},
        {"gpu_zero_length_no_gpu_claim",   caseGpuZeroLengthNoGpuClaim},
        {"gpu_no_stale_residue_on_failure", caseGpuNoStaleResidueOnFailure},
        {"device_name_no_nil_string",      caseDeviceNameNoNilString},
        {"gpu_equals_cpu_boundaries",      caseGpuEqualsCpuBoundaries},
    };
    return cases;
}

}  // namespace

int main() {
    const std::vector<Case>& cases = registeredCases();
    if (cases.empty()) {
        std::fprintf(stderr, "A05 bounds selftest: no cases registered; not a pass\n");
        return 5;  // kExitNoTestsRun
    }

    std::printf("A05 bounds selftest: %d case(s)\n", static_cast<int>(cases.size()));
    Results results = runCases(cases);
    std::printf("A05 bounds selftest: executed=%d failed=%d\n",
                results.executed, results.failed);
    for (const std::string& name : results.failures) {
        std::printf("  FAIL %s\n", name.c_str());
    }
    if (results.failed > 0) return 4;  // kExitTestFailure
    return 0;
}
