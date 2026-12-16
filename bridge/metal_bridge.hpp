// Bridge layer for A05: Metal device enumeration and minimal GPU vector add.
//
// docs/engine/tasks/A.md card A05 requires real MTLDevice enumeration, an
// Objective-C++ runtime path that compiles embedded MSL, loads it, executes a
// minimal vector-add kernel, and an exact CPU reference comparison covering the
// tail block and boundaries.
//
// The public interface is C++20 only (no ObjC types in the header). The
// implementation file is compiled as Objective-C++ (.mm) so it can call the
// Metal framework directly.
#ifndef BRIDGE_METAL_BRIDGE_HPP
#define BRIDGE_METAL_BRIDGE_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace bridge {

// ---------------------------------------------------------------------------
// Device enumeration
// ---------------------------------------------------------------------------

struct DeviceInfo {
    std::string name;
    std::string registryId;
    bool isLowPower = false;
    bool isHeadless = false;
};

// Returns every Metal-capable device on this machine. If no device is found
// the vector is empty and `reason` explains why (no Metal, no devices, etc.).
std::vector<DeviceInfo> enumerateDevices(std::string& reason);

// ---------------------------------------------------------------------------
// Minimal vector-add kernel
// ---------------------------------------------------------------------------

// Result of a single vector-add attempt (GPU or CPU reference).
struct VectorAddResult {
    std::vector<float> output;   // output[i] = a[i] + b[i] for all i
    std::string backend;         // "metal" or "cpu-reference"
    std::string deviceName;      // empty for CPU reference
    bool usedGpu = false;
};

// Error codes returned by runVectorAddGpu.
enum class GpuError : int {
    NoDevice = 1,
    DeviceCreateFailed = 2,
    LibraryCompileFailed = 3,
    PipelineFailed = 4,
    BufferCreateFailed = 5,
    CommandBufferFailed = 6,
    SubmissionFailed = 7,
    WaitFailed = 8,
    MslCompileFailed = 9,       // runtime MSL compilation error (distinct from offline)
    Unknown = 99,
};

const char* gpuErrorString(GpuError err);

// Run vector-add on the GPU. Returns false and fills `error` on failure.
// If no Metal device is available the error is NoDevice with a descriptive
// reason in the string. The caller must NOT fall back to CPU silently —
// the error path is the contract.
bool runVectorAddGpu(const std::vector<float>& a,
                     const std::vector<float>& b,
                     VectorAddResult& result,
                     std::string& errorDetail);

// CPU reference: exact element-wise addition. Always succeeds.
VectorAddResult runVectorAddCpu(const std::vector<float>& a,
                                const std::vector<float>& b);

}  // namespace bridge

#endif  // BRIDGE_METAL_BRIDGE_HPP
