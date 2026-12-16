// B05 launch benchmark: minimal Metal submit / wait latency measurement tool.
//
// docs/engine/tasks/B.md card B05 (with verification.md V3) requires measuring
// single submit+wait and batched submit latency, separating CPU encode time
// from GPU execution time using GPU event timestamps (GPUStartTime/GPUEndTime),
// and comparing an empty submission against a real task submission so an empty
// task is proven not to be optimized away (its result must match the real
// task's result — empty=0, real=nonzero and identical across batch sizes).
//
// This header is C++20 only (no ObjC types). The implementation lives in
// launch/launch_bench.mm and reuses the bridge/ device-enumeration and
// runtime-MSL-compilation path. This card implements the tool and a short
// self-test only; formal timing is a later card that owns the device, so
// nothing here pins a clock, throttles other load, or claims a performance win.
#ifndef LAUNCH_LAUNCH_BENCH_HPP
#define LAUNCH_LAUNCH_BENCH_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace launch {

// What kind of work a scenario submits.
enum class WorkKind {
    Real,  // a kernel that actually writes every element of an output buffer
    Empty, // a zero-element dispatch: encodes, commits, and completes, but no
           // kernel body runs — used as the control for submit/wait overhead
};

// One measured scenario: a work kind, how many commands were encoded and
// committed before the single wait, and how many timed repetitions were
// averaged.
struct Scenario {
    WorkKind kind = WorkKind::Real;
    int batchSize = 1;   // commands encoded+committed before one wait (>= 1)
    int iterations = 1;  // timed repetitions that were averaged (>= 1)
    bool usedGpu = false;  // true only if the work actually ran on the GPU
};

// Raw + derived result of one scenario.
struct Measurement {
    Scenario scenario;
    bool usedGpu = false;          // true only if the work actually ran on the GPU
    double cpuEncodeSeconds = 0.0; // mean CPU time to encode + commit
                                   // (steady_clock around encode/commit only)
    double gpuSeconds = 0.0;       // mean GPU execution time, from the GPU's
                                   // own timestamps (GPUStartTime/GPUEndTime),
                                   // NOT a CPU busy-wait approximation
    double gpuStartToEndSeconds = 0.0;  // mean GPU start -> end (end minus start;
                                        // the full GPU-side span). Same as
                                        // gpuSeconds for a single command buffer
                                        // per iteration; kept as a named field
                                        // so a multi-buffer batch's span is
                                        // explicit rather than silently equal.
    double cpuWaitSeconds = 0.0;   // mean CPU time blocked in waitUntilCompleted
                                   // for the FIRST command of the batch (the
                                   // submit+wait latency signal)
    std::uint64_t result = 0;      // forced-consume checksum of the work
    std::size_t elements = 0;      // elements processed by the real task
    std::string deviceName;        // empty when no GPU was used
    std::string error;             // non-empty on failure
};

// Configuration for a benchmark run.
struct Config {
    std::size_t elements = 0;              // elements the real task processes
    std::vector<int> batchSizes;           // batch sizes to measure (>= 1)
    int warmupIterations = 2;              // untimed warmup before measuring
    int timedIterations = 5;               // timed repetitions averaged per scenario
    bool includeEmpty = true;              // also run the empty (control) scenario
};

// Run the launch benchmark on the default Metal device. Never throws and never
// silently falls back to CPU: if there is no device or a kernel fails, the
// corresponding Measurement has usedGpu=false and a non-empty error. The device
// is enumerated through the same bridge path as the rest of the engine.
//
// Returned Measurements are in a stable order: one Real scenario per batch size
// (in the given batchSizes order), then the Empty scenario (when included).
std::vector<Measurement> runBenchmark(const Config& config,
                                      std::string& errorOut);

// Human-readable names.
const char* workKindName(WorkKind kind);

}  // namespace launch

#endif  // LAUNCH_LAUNCH_BENCH_HPP
