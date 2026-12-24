// B06 matrix benchmark: real-shape Metal matrix-multiply measurement tool.
//
// docs/engine/tasks/B.md card B06 (with verification.md V3) requires measuring
// the model's real matrix shapes across three size groups — vector (GEMV, M=1),
// short block (M=4/8/16) and large block (M=256/1024) — for every K→N shape the
// main model actually uses: QKV projection, KV projection, expert routing, the
// expert FFN intermediate and the output projection. Each size records the CPU
// reference result and the GPU result's
// max absolute / relative error (fixed seed), device-path proof (whether the GPU
// was really used, kernel name and GPU event timestamps), and timing taken from
// the GPU's own events with the reduce helper kept OUTSIDE the timed window.
// A size that cannot be proven to run on an accelerator reports "unknown"
// rather than silently defaulting to GPU.
//
// The header is C++20 only (no ObjC types); the implementation lives in
// matbench/matbench_bench.mm and reuses the bridge/ device-enumeration and
// runtime-MSL-compilation path (MTLCreateSystemDefaultDevice +
// newLibraryWithSource). This card implements the tool and a short self-test
// only; the formal measurement run is a later card that owns the device.
#ifndef MATBENCH_MATBENCH_BENCH_HPP
#define MATBENCH_MATBENCH_BENCH_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace matbench {

// Which real model shape a scenario exercises. The label names the module the
// K→N pair belongs to; dims come from the B02 modelmap and B03 semantics.
// Only the five dense projection shapes are modelled here. The GDN recurrence
// (state=state+k⊗delta: two 256-long dot products + a rank-1 outer product per
// head per step, NOT a 256x256 dense contraction) is a different kernel and
// belongs to a later engine-kernel card; this matrix tool does not fake it as
// a dense matmul.
enum class Shape {
    QkvProjection,    // K=2048 -> N=8192  (attn.q [2048,8192]; 16 heads x (256+256+256))
    KvProjection,     // K=2048 -> N=512   (attn.k/v [2048,512]; GQA 2 kv heads x 256)
    Router,           // K=2048 -> N=256   (ffn.gate_inp [2048,256]; 256 experts)
    ExpertFfn,        // K=2048 -> N=512   (ffn.gate/up_exps [2048,512,256]; expert SwiGLU middle)
    OutputProjection, // K=2048 -> N=4096  (attn.output [4096,2048]; 16 heads x 256)
};

// One measured (M, shape) scenario. M is the number of rows (tokens); the K and
// N dims are fixed by the shape so the reported matrix is M×K @ K×N.
struct Scenario {
    Shape shape = Shape::QkvProjection;
    int m = 1;          // rows: 1 (vector) / 4 / 8 / 16 (short block) / 256 / 1024 (large)
    int iterations = 1; // timed repetitions that were averaged (>= 1)
};

// Max error of the GPU result against the CPU reference, elementwise.
struct Error {
    double maxAbs = 0.0;  // max |gpu - cpu| over all elements
    double maxRel = 0.0;  // max |gpu - cpu| / max(|cpu|, tiny) over all elements
    std::size_t compared = 0;  // elements compared (m*n)
};

// Raw + derived result of one scenario.
struct Measurement {
    Scenario scenario;
    bool usedGpu = false;          // true only if the work actually ran on the GPU
    std::string kernelName;        // MSL kernel that produced the result (empty if not on GPU)
    double gpuSeconds = 0.0;       // mean GPU execution time from GPU event timestamps
    double gpuStartToEndSeconds = 0.0;  // GPU start->end span (equals gpuSeconds for one buffer)
    double cpuReferenceSeconds = 0.0;  // CPU reference matmul wall time (for the same work)
    std::uint64_t checksum = 0;    // forced-consume XOR of the GPU output
    Error error;                   // GPU vs CPU reference error
    std::string deviceName;        // empty when no GPU was used
    // "unknown" when the GPU path could not be proven (no device / kernel fail);
    // empty when the GPU path was proven and timed.
    std::string timingUnknown;
    std::string errorReason;       // non-empty on failure
};

// Configuration for a benchmark run.
struct Config {
    // M ladders per the card: vector / short block / large block.
    std::vector<int> mLadder = {1, 4, 8, 16, 256, 1024};
    // Which shapes to run. Empty means "the required set" (QKV, KV, router,
    // expert FFN, output projection).
    std::vector<Shape> shapes;
    int warmupIterations = 2;  // untimed warmup before measuring
    int timedIterations = 5;   // timed repetitions averaged per scenario
};

// Run the matrix benchmark on the default Metal device. Never throws and never
// silently falls back to a CPU result: a scenario that cannot be proven on the
// GPU has usedGpu=false and a non-empty timingUnknown ("unknown"); a failed
// scenario has a non-empty error. The device is enumerated through the same
// bridge path as the rest of the engine.
//
// Returned Measurements are in a stable order: for each shape (in the given
// shapes order) one Measurement per M (in mLadder order).
std::vector<Measurement> runBenchmark(const Config& config, std::string& errorOut);

// Human-readable names.
const char* shapeName(Shape shape);
const char* sizeGroupName(int m);  // "vector" / "short-block" / "large-block"

// The K (contraction length) of a shape, read from the same table that drives
// the benchmark's real dims. Exposed so callers (self-test / CLI) can pick the
// tolerance for the shape's actual K instead of reverse-inferring it from the
// shape's identity — keeps the tolerance bound tied to the real kernel dim.
std::size_t shapeK(Shape shape);

// The CPU reference matmul for one scenario: out[m,n] = sum_k a[m,k]*b[k,n],
// computed independently of the GPU kernel (verification.md V1: the reference
// must not be generated by the kernel under test). Returns false on bad shape.
bool cpuMatmul(const std::vector<float>& a, std::size_t m, std::size_t k,
               const std::vector<float>& b, std::size_t n,
               std::vector<float>& out);

// Per-shape max-abs / max-rel tolerance for the GPU-vs-CPU check. The GPU sums
// in float with tiled/reordered accumulation while the CPU reference sums in
// double, so the gap grows with K: for K<=512 a 1e-3 abs / 1e-3 rel bound is
// comfortable, but at K=2048 the float reordering error reaches ~1e-2, so the
// limit is loosened to 5e-2 abs / 5e-2 rel there. The bound is a fixed property
// of the shape's K, not tuned per failing run.
void toleranceFor(std::size_t k, double& maxAbs, double& maxRel);

}  // namespace matbench

#endif  // MATBENCH_MATBENCH_BENCH_HPP
