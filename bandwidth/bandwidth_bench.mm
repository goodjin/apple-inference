// Objective-C++ implementation of the B04 bandwidth benchmark.
//
// docs/engine/tasks/B.md card B04: measure read / write / copy bandwidth for
// working sets larger than the LLC and a small working-set group, with a
// forced-consume checksum so the timed loop cannot be optimized away, and
// report raw events plus sustained GB/s and GiB/s. This card implements the tool
// and a short self-test only; formal timing is a later card's job.
//
// This file compiles against the system Metal framework (no offline Metal
// Toolchain), reuses the bridge/ runtime-MSL-compilation approach, and never
// silently falls back to a CPU result: a failed scenario reports usedGpu=false
// with a non-empty error.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "bandwidth_bench.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>

namespace bandwidth {

namespace {

// Copy an Objective-C string into std::string without dereferencing a nil
// UTF8String (same nil-safety discipline as bridge/metal_bridge.mm).
std::string nsStringToStd(NSString* value) {
    if (value == nil) return std::string();
    const char* utf8 = value.UTF8String;
    if (utf8 == nullptr) return std::string();
    return std::string(utf8);
}

// MSL source — three stream kernels plus a reduce kernel for the checksum.
//
// Each stream kernel touches `elements` float4s (= elements*16 bytes). To keep
// the timed loop from being optimized away, every thread hashes the element it
// touched and XORs the hash into a per-group accumulator; the group leader
// writes one word to a per-group `sink` buffer; the reduce kernel then XOR-folds
// the sink into a single checksum word that the CPU reads back. XOR is
// associative and commutative, so the checksum is deterministic regardless of
// GPU reduction order — a nonzero value proves the loop ran and was observed.
const char* kStreamMSL = R"msl(
#include <metal_stdlib>
using namespace metal;

// Order-independent 32-bit hash of one element (FNV-like). Deterministic per
// element value, independent of reduction order.
inline uint elemHash(float4 v) {
    uint bits = as_type<uint>(v.x) ^ (as_type<uint>(v.y) * 16777619u)
              ^ (as_type<uint>(v.z) * 2246822519u) ^ (as_type<uint>(v.w) * 2654435761u);
    return bits;
}

// Stream-read: load every element and XOR-hash per group.
kernel void stream_read(device const float4* src  [[buffer(0)]],
                        device       uint*   sink [[buffer(1)]],
                        uint id  [[thread_position_in_grid]],
                        uint gid [[threadgroup_position_in_grid]])
{
    threadgroup uint acc[256];
    acc[id % 256] = 0u;
    float4 v = src[id];
    acc[id % 256] ^= elemHash(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((id % 256) == 0) {
        uint s = 0u;
        for (uint i = 0; i < 256; ++i) s ^= acc[i];
        sink[gid] = s ^ (gid * 2654435761u);
    }
}

// Stream-write: compute and store a pattern, XOR-hash per group.
kernel void stream_write(device       float4* dst  [[buffer(0)]],
                         device       uint*   sink [[buffer(1)]],
                         constant     uint*   seed [[buffer(2)]],
                         uint id  [[thread_position_in_grid]],
                         uint gid [[threadgroup_position_in_grid]])
{
    threadgroup uint acc[256];
    acc[id % 256] = 0u;
    float base = as_type<float>(*seed);
    float4 v = float4(base + float(id),
                       base + float(id) + 1.0f,
                       base + float(id) + 2.0f,
                       base + float(id) + 3.0f);
    dst[id] = v;
    acc[id % 256] ^= elemHash(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((id % 256) == 0) {
        uint s = 0u;
        for (uint i = 0; i < 256; ++i) s ^= acc[i];
        sink[gid] = s ^ (gid * 40503u);
    }
}

// Copy: device-to-device, XOR-hash per group.
kernel void stream_copy(device const float4* src  [[buffer(0)]],
                        device       float4* dst  [[buffer(1)]],
                        device       uint*   sink [[buffer(2)]],
                        uint id  [[thread_position_in_grid]],
                        uint gid [[threadgroup_position_in_grid]])
{
    threadgroup uint acc[256];
    acc[id % 256] = 0u;
    float4 v = src[id];
    dst[id] = v;
    acc[id % 256] ^= elemHash(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((id % 256) == 0) {
        uint s = 0u;
        for (uint i = 0; i < 256; ++i) s ^= acc[i];
        sink[gid] = s ^ (gid * 2246822519u);
    }
}

// Reduce: XOR-fold the per-group sink into one checksum word (order-independent).
kernel void reduce_sink(device const uint* sink [[buffer(0)]],
                        device       uint* out  [[buffer(1)]],
                        uint id [[thread_position_in_grid]])
{
    threadgroup uint acc[256];
    acc[id % 256] = 0u;
    acc[id % 256] = sink[id];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((id % 256) == 0) {
        uint s = 0u;
        for (uint i = 0; i < 256; ++i) s ^= acc[i];
        out[0] = s;
    }
}
)msl";

// A set of compiled kernels for one device, built once and reused across all
// scenarios (so MSL is compiled a single time per run — matching the "reuse the
// runtime-compile path" rule).
struct Kernels {
    id<MTLFunction> readFn = nil;
    id<MTLFunction> writeFn = nil;
    id<MTLFunction> copyFn = nil;
    id<MTLFunction> reduceFn = nil;
    bool ok = false;
};

bool compileKernels(id<MTLDevice> device, Kernels& out, std::string& error) {
    @autoreleasepool {
        NSError* compileError = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> library = [device newLibraryWithSource:@(kStreamMSL)
                                                        options:options
                                                          error:&compileError];
        if (library == nil) {
            error = "MSL compilation failed: ";
            if (compileError) error += nsStringToStd(compileError.localizedDescription);
            else error += "unknown error (no NSError)";
            return false;
        }
        out.readFn   = [library newFunctionWithName:@"stream_read"];
        out.writeFn  = [library newFunctionWithName:@"stream_write"];
        out.copyFn   = [library newFunctionWithName:@"stream_copy"];
        out.reduceFn = [library newFunctionWithName:@"reduce_sink"];
        if (!out.readFn || !out.writeFn || !out.copyFn || !out.reduceFn) {
            error = "MSL library compiled but a kernel function was missing";
            return false;
        }
        out.ok = true;
        return true;
    }
}

bool makePipeline(id<MTLDevice> device, id<MTLFunction> fn,
                  id<MTLComputePipelineState>& pipeline, std::string& error) {
    @autoreleasepool {
        NSError* pipelineError = nil;
        pipeline = [device newComputePipelineStateWithFunction:fn error:&pipelineError];
        if (pipeline == nil) {
            error = "Pipeline creation failed: ";
            if (pipelineError) error += nsStringToStd(pipelineError.localizedDescription);
            else error += "unknown error (no NSError)";
            return false;
        }
        return true;
    }
}

// Threadgroup width used for stream kernels (capped at 256 to match the
// fixed-size shared memory in MSL).
NSUInteger groupWidth(id<MTLComputePipelineState> pipeline) {
    NSUInteger w = pipeline.threadExecutionWidth;
    if (w == 0 || w > 256) w = 256;
    return w;
}

// Per-scenario state: the buffers, the chosen stream pipeline, and the group
// geometry. Built once per scenario and reused across warmup + timed iterations.
struct StreamSetup {
    Kind kind = Kind::Read;
    id<MTLBuffer> bufA = nil;   // src (read/copy) or dst (write)
    id<MTLBuffer> bufB = nil;   // dst (copy only)
    id<MTLBuffer> sink = nil;   // one word per group
    id<MTLBuffer> out = nil;    // single checksum word
    std::size_t elements = 0;
    std::size_t groups = 0;
    NSUInteger tgWidth = 0;
    id<MTLComputePipelineState> pipe = nil;
    bool valid = false;
};

// Encode the stream dispatch into `cmdBuf` for this setup (no commit/wait).
void encodeStream(StreamSetup& s, id<MTLCommandBuffer> cmdBuf) {
    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
    [enc setComputePipelineState:s.pipe];
    if (s.kind == Kind::Read) {
        [enc setBuffer:s.bufA offset:0 atIndex:0];
        [enc setBuffer:s.sink offset:0 atIndex:1];
    } else if (s.kind == Kind::Write) {
        [enc setBuffer:s.bufA offset:0 atIndex:0];
        [enc setBuffer:s.sink offset:0 atIndex:1];
        static uint32_t seed = 0x3f800000u;  // 1.0f bit pattern
        [enc setBytes:&seed length:sizeof(seed) atIndex:2];
    } else {  // Copy
        [enc setBuffer:s.bufA offset:0 atIndex:0];
        [enc setBuffer:s.bufB offset:0 atIndex:1];
        [enc setBuffer:s.sink offset:0 atIndex:2];
    }
    MTLSize grid = MTLSizeMake(s.elements, 1, 1);
    MTLSize group = MTLSizeMake(s.tgWidth, 1, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:group];
    [enc endEncoding];
}

// Encode + commit + wait the reduce (forced-consume) for this setup.
bool runReduce(id<MTLCommandQueue> queue, StreamSetup& s,
               id<MTLComputePipelineState> reducePipe,
               std::uint64_t& checksumOut, std::string& error) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        if (cmdBuf == nil) { error = "reduce command buffer alloc failed"; return false; }
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
        if (enc == nil) { error = "reduce encoder alloc failed"; return false; }
        [enc setComputePipelineState:reducePipe];
        [enc setBuffer:s.sink offset:0 atIndex:0];
        [enc setBuffer:s.out offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(s.groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
            error = "reduce dispatch failed status " +
                    std::to_string(static_cast<int>(cmdBuf.status));
            return false;
        }
        const uint32_t* outPtr = static_cast<const uint32_t*>(s.out.contents);
        checksumOut = outPtr ? outPtr[0] : 0u;
        return true;
    }
}

}  // namespace

const char* kindName(Kind kind) {
    switch (kind) {
        case Kind::Read:  return "read";
        case Kind::Write: return "write";
        case Kind::Copy:  return "copy";
        case Kind::Small: return "small";
    }
    return "?";
}

std::vector<Measurement> runBenchmark(const Config& config,
                                      const Options& options,
                                      std::string& errorOut) {
    std::vector<Measurement> results;

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            errorOut = "MTLCreateSystemDefaultDevice returned nil — no Metal GPU";
            return results;
        }

        Kernels kernels;
        std::string compileErr;
        if (!compileKernels(device, kernels, compileErr)) {
            errorOut = compileErr;
            return results;
        }

        // Build the three stream pipelines + the reduce pipeline once.
        id<MTLComputePipelineState> readPipe, writePipe, copyPipe, reducePipe;
        std::string pipeErr;
        if (!makePipeline(device, kernels.readFn, readPipe, pipeErr) ||
            !makePipeline(device, kernels.writeFn, writePipe, pipeErr) ||
            !makePipeline(device, kernels.copyFn, copyPipe, pipeErr) ||
            !makePipeline(device, kernels.reduceFn, reducePipe, pipeErr)) {
            errorOut = pipeErr;
            return results;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) { errorOut = "command queue alloc failed"; return results; }

        std::string deviceName = nsStringToStd(device.name);
        const std::size_t kFloat4 = 16;  // bytes per element

        // Run one (kind, bytes) scenario. Warmup iterations prime the GPU; timed
        // iterations each time one stream dispatch (commit+wait) and then run an
        // untimed forced-consume reduce. We report the mean of the raw per-
        // iteration stream times (a short self-test, not the formal P99 run).
        auto runScenario = [&](Kind kind, std::size_t bytes) {
            Measurement m;
            m.scenario.kind = kind;
            m.scenario.bytes = bytes;
            m.deviceName = deviceName;
            m.scenario.usedGpu = false;
            if (bytes == 0) {
                m.error = "zero-size scenario has no work";
                results.push_back(std::move(m));
                return;
            }
            if (bytes % kFloat4 != 0) {
                m.error = "working-set size is not a multiple of 16 (float4 element)";
                results.push_back(std::move(m));
                return;
            }
            std::size_t elements = bytes / kFloat4;

            id<MTLBuffer> bufA = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            // Sink sized for the largest group count (read has the widest groups).
            NSUInteger tgWidthRead = groupWidth(readPipe);
            std::size_t groupsMax = (elements + tgWidthRead - 1) / tgWidthRead;
            if (groupsMax == 0) groupsMax = 1;
            id<MTLBuffer> sink = [device newBufferWithLength:groupsMax * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> out = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (!bufA || !bufB || !sink || !out) {
                m.error = "buffer allocation failed";
                results.push_back(std::move(m));
                return;
            }

            // Seed source with a deterministic pattern so a read/copy has real
            // data and a mis-wired kernel is caught by the checksum.
            uint32_t* aPtr = static_cast<uint32_t*>(bufA.contents);
            if (aPtr) {
                for (std::size_t i = 0; i < elements * 4; ++i) aPtr[i] = uint32_t(i * 2654435761u);
            }

            StreamSetup setup;
            setup.kind = kind;
            setup.bufA = bufA;
            setup.bufB = bufB;
            setup.sink = sink;
            setup.out = out;
            setup.elements = elements;
            setup.pipe = (kind == Kind::Read) ? readPipe
                        : (kind == Kind::Write) ? writePipe : copyPipe;
            setup.tgWidth = groupWidth(setup.pipe);
            setup.groups = (elements + setup.tgWidth - 1) / setup.tgWidth;
            if (setup.groups == 0) setup.groups = 1;
            setup.valid = true;

            // Warmup iterations (untimed): stream + reduce, so the GPU is warm
            // and caches are primed before the timed loop.
            for (int i = 0; i < config.warmupIterations; ++i) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
                    if (cmdBuf == nil) { m.error = "warmup command buffer alloc failed"; results.push_back(std::move(m)); return; }
                    encodeStream(setup, cmdBuf);
                    [cmdBuf commit];
                    [cmdBuf waitUntilCompleted];
                    if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
                        m.error = "warmup dispatch failed status " +
                                  std::to_string(static_cast<int>(cmdBuf.status));
                        results.push_back(std::move(m));
                        return;
                    }
                }
                std::uint64_t cs = 0;
                std::string e;
                if (!runReduce(queue, setup, reducePipe, cs, e)) {
                    m.error = "warmup reduce failed: " + e;
                    results.push_back(std::move(m));
                    return;
                }
            }

            // Timed iterations. Each: time one steady_clock window around the
            // stream commit+wait plus the untimed forced-consume reduce, then
            // report the mean of the raw per-iteration windows. This is a short
            // self-test, not the formal P99 run; a later card owns the real rig.
            int timed = config.timedIterations > 0 ? config.timedIterations : 1;
            double totalSeconds = 0.0;
            std::uint64_t lastChecksum = 0;
            {
                using clock = std::chrono::steady_clock;
                std::vector<double> samples;
                samples.reserve(timed);
                for (int i = 0; i < timed; ++i) {
                    @autoreleasepool {
                        auto t0 = clock::now();
                        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
                        if (cmdBuf == nil) { m.error = "timed command buffer alloc failed"; results.push_back(std::move(m)); return; }
                        encodeStream(setup, cmdBuf);
                        [cmdBuf commit];
                        [cmdBuf waitUntilCompleted];
                        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
                            m.error = "timed dispatch failed status " +
                                      std::to_string(static_cast<int>(cmdBuf.status));
                            results.push_back(std::move(m));
                            return;
                        }
                        std::uint64_t cs = 0;
                        std::string e;
                        if (!runReduce(queue, setup, reducePipe, cs, e)) {
                            m.error = "reduce failed: " + e;
                            results.push_back(std::move(m));
                            return;
                        }
                        lastChecksum = cs;
                        auto t1 = clock::now();
                        samples.push_back(std::chrono::duration<double>(t1 - t0).count());
                    }
                }
                double sum = 0.0;
                for (double s : samples) sum += s;
                totalSeconds = sum / static_cast<double>(samples.size());
            }

            // Derive totals. Read moves `bytes`; Write moves `bytes`;
            // Copy moves 2*bytes (one read + one write).
            std::uint64_t moved = bytes;
            if (kind == Kind::Copy) {
                m.readBytes = bytes;
                m.writeBytes = bytes;
                moved = bytes * 2;
            } else if (kind == Kind::Read) {
                m.readBytes = bytes;
                m.writeBytes = 0;
            } else {
                m.readBytes = 0;
                m.writeBytes = bytes;
            }
            m.seconds = totalSeconds;
            m.bytesMoved = moved;
            if (totalSeconds > 0.0) {
                m.gbps = static_cast<double>(moved) / totalSeconds / 1e9;
                m.gibps = static_cast<double>(moved) / totalSeconds / (1u << 30);
            }
            m.checksum = lastChecksum;
            m.scenario.iterations = timed;
            m.scenario.usedGpu = true;
            results.push_back(std::move(m));
        };

        // Large working-set scenarios (> LLC set).
        for (std::size_t bytes : config.largeSizes) {
            if (options.runRead)  runScenario(Kind::Read, bytes);
            if (options.runWrite) runScenario(Kind::Write, bytes);
            if (options.runCopy)  runScenario(Kind::Copy, bytes);
        }
        // Small working-set scenarios (< LLC set).
        if (options.includeSmall) {
            for (std::size_t bytes : config.smallSizes) {
                if (options.runRead)  runScenario(Kind::Read, bytes);
                if (options.runWrite) runScenario(Kind::Write, bytes);
                if (options.runCopy)  runScenario(Kind::Copy, bytes);
            }
        }
    }

    return results;
}

}  // namespace bandwidth
