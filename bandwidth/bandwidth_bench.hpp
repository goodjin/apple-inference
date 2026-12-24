// B04 bandwidth benchmark: minimal Metal memory-bandwidth measurement tool.
//
// docs/engine/tasks/B.md card B04 (with verification.md V3) requires measuring
// read / write / copy bandwidth for working sets larger than the LLC, plus a
// small working-set group, with a forced-consume checksum so the loop cannot be
// optimized away, and reporting raw events plus sustained GB/s and GiB/s.
//
// This header is C++20 only (no ObjC types). The implementation lives in
// bandwidth/bandwidth_bench.mm and reuses the bridge/ device-enumeration and
// runtime-MSL-compilation path. This card implements the tool and a short
// self-test only; the formal timing run is executed by a later card that owns
// the device, so nothing here pins a clock, throttles other load, or claims a
// "performance win".
#ifndef BANDWIDTH_BANDWIDTH_BENCH_HPP
#define BANDWIDTH_BANDWIDTH_BENCH_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace bandwidth {

// One measured bandwidth scenario: a kind (read/write/copy), a working-set byte
// size, and how many timed repetitions were averaged. Whether the working set
// belongs to the large (> LLC) or small (< LLC) group is carried on the
// Scenario so the reported kind stays the operation (read/write/copy) and the
// size class is tracked separately.
enum class Kind {
    Read,    // load bytes from a device buffer (stream read)
    Write,   // store bytes into a device buffer (stream write)
    Copy,    // device-to-device buffer copy
};

enum class SizeClass {
    Large,  // greater than the LLC
    Small,  // less than the LLC
};

struct Scenario {
    Kind kind = Kind::Read;
    SizeClass sizeClass = SizeClass::Large;
    std::size_t bytes = 0;        // working-set size in bytes (>= 0)
    int iterations = 1;           // timed repetitions that were averaged
    bool usedGpu = false;         // true only if the work actually ran on the GPU
};

// Raw + derived result of one bandwidth scenario.
struct Measurement {
    Scenario scenario;
    double seconds = 0.0;            // sustained wall time for the timed loop
    std::uint64_t bytesMoved = 0;    // total bytes actually moved (per iteration)
    // Read and write totals are tracked separately (a copy moves both a read and
    // a write); these two fields make that split explicit.
    std::uint64_t readBytes = 0;
    std::uint64_t writeBytes = 0;
    double gbps = 0.0;               // bytesMoved / seconds / 1e9  (GB/s, decimal)
    double gibps = 0.0;             // bytesMoved / seconds / 2^30 (GiB/s, binary)
    // Forced-consume checksum: a deterministic reduction of the buffer(s) the
    // kernel touched. A nonzero, well-defined value proves the loop ran and its
    // result was observed; a zero value means nothing was actually computed.
    std::uint64_t checksum = 0;
    std::string deviceName;          // empty when no GPU was used
    std::string error;               // non-empty on failure
};

// Configuration for a benchmark run.
struct Config {
    std::vector<std::size_t> largeSizes;  // > LLC working-set sizes (bytes)
    std::vector<std::size_t> smallSizes;  // sub-LLC working-set sizes (bytes)
    int warmupIterations = 2;             // untimed warmup before measuring
    int timedIterations = 5;              // timed repetitions averaged per scenario
};

// Which sizes a scenario kind maps to. Large scenarios are the "greater than
// cache" set; Small scenarios are the "less than cache" set. Copy/Read/Write
// each get both a large and a small group, so the tool reports four quadrants:
//   large-read, large-write, large-copy, small-(read|write|copy).
struct Options {
    bool runRead = true;
    bool runWrite = true;
    bool runCopy = true;
    bool includeSmall = true;   // also run the small working-set group
};

// Run the bandwidth benchmark on the default Metal device. Never throws and never
// silently falls back to CPU: if there is no device or a kernel fails, the
// corresponding Measurement has usedGpu=false and a non-empty error. The device
// is enumerated through the same bridge path as the rest of the engine.
//
// The returned vector has one Measurement per (kind, size) scenario that ran,
// in a stable order: all large read, large write, large copy, then small read,
// small write, small copy. Each Measurement carries its SizeClass so the large
// (> LLC) and small (< LLC) groups stay distinguishable while the kind stays
// the operation (read/write/copy). Callers that need a machine-readable summary
// should format this; the tool prints both GB/s and GiB/s separately.
std::vector<Measurement> runBenchmark(const Config& config,
                                      const Options& options,
                                      std::string& errorOut);

// Human-readable kind name ("read", "write", "copy").
const char* kindName(Kind kind);

}  // namespace bandwidth

#endif  // BANDWIDTH_BANDWIDTH_BENCH_HPP
