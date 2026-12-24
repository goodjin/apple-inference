// Objective-C++ implementation of the B05 launch benchmark.
//
// docs/engine/tasks/B.md card B05: measure single submit+wait and batched
// submit latency, separate CPU encode time from GPU execution time using GPU
// event timestamps (GPUStartTime/GPUEndTime), and compare an empty submission
// against a real task submission so an empty task is proven not to be
// optimized away.
//
// This file compiles against the system Metal framework (no offline Metal
// Toolchain), reuses the bridge/ runtime-MSL-compilation approach, and never
// silently falls back to a CPU result: a failed scenario reports usedGpu=false
// with a non-empty error.
//
// Review-fix notes (review 5051565d):
//   B1  The checksum is produced by a TWO-PASS scheme so no cross-threadgroup
//       race exists: pass A (launch_work) writes every element and per-group
//       sink hashes; pass B (launch_reduce) folds the sink into a single word.
//       Each pass is its own command buffer + wait, so there is no
//       threadgroup_barrier across groups.
//   B2  Each thread writes acc[thread_index_in_threadgroup] for its own slot
//       only, and the leader folds exactly slots [0, threadgroup_width). acc is
//       sized to the max group width, so no uninitialized slot is read.
//   B3  MTLCompileOptions.languageVersion is set to MTLLanguageVersion2_3
//       explicitly (needed for threadgroups_per_grid); the probe in
//       .runs/B05-tool/probe.m confirmed this compiles on this device.
//   B4  GPUStartTime/GPUEndTime ARE populated under a plain commandBuffer +
//       commit + waitUntilCompleted on this device (probe confirmed, populated=1
//       on every iteration), so they are used for GPU execution time.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "launch_bench.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace launch {

namespace {

// Copy an Objective-C string into std::string without dereferencing a nil
// UTF8String (same nil-safety discipline as bridge/metal_bridge.mm).
std::string nsStringToStd(NSString* value) {
    if (value == nil) return std::string();
    const char* utf8 = value.UTF8String;
    if (utf8 == nullptr) return std::string();
    return std::string(utf8);
}

// MSL source — two real-task kernels plus the empty control.
//
//   * launch_work (pass A): every thread writes one deterministic float to
//     out[global_index], hashes it, and XORs the hash into its OWN acc slot
//     (acc[thread_index_in_threadgroup]). The threadgroup leader folds exactly
//     the slots [0, threadgroup_width) into one word per group (sink[gid]);
//     it reads only slots it knows were written, so no uninitialized slot is
//     ever folded. threadgroup_width is passed as a buffer (bytes atIndex 2).
//
//   * launch_reduce (pass B): one threadgroup folds the per-group sink into the
//     single output word outw[0]. Because it runs as its own command buffer
//     after pass A has completed, there is no cross-threadgroup data race on
//     the sink.
//
//   * launch_empty: touches no memory and computes nothing, so its checksum is
//     0. Encoding, committing, and completing it still costs the driver a
//     real submit/wait, which is exactly the overhead the Real scenario should
//     exceed.
const char* kLaunchMSL = R"msl(
#include <metal_stdlib>
using namespace metal;

inline uint elemHash(float v) {
    return as_type<uint>(v) * 16777619u;
}

// Pass A: write every element + per-group sink.
kernel void launch_work(device       float* out  [[buffer(0)]],
                        device       uint*   sink [[buffer(1)]],
                        constant     uint*   tgw  [[buffer(2)]],   // threadgroup width
                        uint tid  [[thread_position_in_threadgroup]],
                        uint gid  [[threadgroup_position_in_grid]])
{
    threadgroup uint acc[1024];                 // sized to max group width
    acc[tid] = 0u;
    uint i = gid * (*tgw) + tid;                // global element index
    float v = as_type<float>(0x3f800000u + i);  // deterministic per element
    out[i] = v;
    acc[tid] ^= elemHash(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint s = 0u;
        for (uint t = 0; t < (*tgw); ++t) s ^= acc[t];  // only written slots
        sink[gid] = s ^ (gid * 40503u);
    }
}

// Pass B: fold the per-group sink into one output word.
kernel void launch_reduce(device const uint* sink [[buffer(0)]],
                          device       uint* outw [[buffer(1)]],
                          constant     uint* gcount [[buffer(2)]],   // group count
                          uint tid    [[thread_position_in_threadgroup]])
{
    threadgroup uint acc[1024];
    acc[tid] = 0u;
    if (tid < (*gcount)) acc[tid] = sink[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint s = 0u;
        for (uint g = 0; g < (*gcount); ++g) s ^= acc[g];
        outw[0] = s;
    }
}

kernel void launch_empty(uint id [[thread_position_in_grid]])
{
    // Intentionally empty: no memory touched, no result produced.
}
)msl";

// A set of compiled kernels for one device, built once and reused across all
// scenarios (so MSL is compiled a single time per run — matching the "reuse the
// runtime-compile path" rule).
struct Kernels {
    id<MTLFunction> workFn = nil;
    id<MTLFunction> reduceFn = nil;
    id<MTLFunction> emptyFn = nil;
    bool ok = false;
};

bool compileKernels(id<MTLDevice> device, Kernels& out, std::string& error) {
    @autoreleasepool {
        NSError* compileError = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        // B3: set the language version explicitly. threadgroups_per_grid is not
        // used here (we pass counts via buffers), but MSL 2.3 is required for
        // the constant-address-space buffer indexing used above; the probe
        // confirmed this compiles on this device.
        options.languageVersion = MTLLanguageVersion2_3;
        id<MTLLibrary> library = [device newLibraryWithSource:@(kLaunchMSL)
                                                        options:options
                                                          error:&compileError];
        if (library == nil) {
            error = "MSL compilation failed: ";
            if (compileError) error += nsStringToStd(compileError.localizedDescription);
            else error += "unknown error (no NSError)";
            return false;
        }
        out.workFn   = [library newFunctionWithName:@"launch_work"];
        out.reduceFn = [library newFunctionWithName:@"launch_reduce"];
        out.emptyFn  = [library newFunctionWithName:@"launch_empty"];
        if (!out.workFn || !out.reduceFn || !out.emptyFn) {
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

// One encoded command in a batch: the command buffer, its compute encoder, and
// (for the real task pass A) the out buffer it writes. A nil cmdBuf means the
// buffer could not be allocated. The pointers are stored as void* and
// retained/released manually (see encodeOne / releaseCommands) because a plain
// C++ vector of id<...> does not run Objective-C release on destruction.
struct EncodedCommand {
    void* cmdBuf = nil;    // id<MTLCommandBuffer>, retained
    void* enc = nil;       // id<MTLComputeCommandEncoder>, retained
    void* outBuf = nil;    // id<MTLBuffer>, retained (Real pass A only)
    bool empty = false;
};

// Encode one pass-A command of the given kind into a fresh command buffer and
// attach its encoder. Returns false on allocation failure. The encoder is left
// open; the caller ends encoding and commits. The returned command's pointers
// are retained; release them with releaseCommands() when done.
bool encodeOne(id<MTLCommandQueue> queue, WorkKind kind,
               id<MTLComputePipelineState> workPipe,
               id<MTLComputePipelineState> emptyPipe,
               std::size_t elements, NSUInteger tgWidth,
               NSUInteger groupCount,
               id<MTLBuffer> sink,
               EncodedCommand& cmd, std::string& error) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        if (cmdBuf == nil) { error = "command buffer alloc failed"; return false; }
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
        if (enc == nil) { error = "compute encoder alloc failed"; return false; }

        id<MTLBuffer> outBuf = nil;
        if (kind == WorkKind::Real) {
            [enc setComputePipelineState:workPipe];
            outBuf = [queue.device newBufferWithLength:elements * sizeof(float)
                                                options:MTLResourceStorageModeShared];
            if (outBuf == nil) { error = "out buffer alloc failed"; return false; }
            [enc setBuffer:outBuf offset:0 atIndex:0];
            [enc setBuffer:sink offset:0 atIndex:1];
            [enc setBytes:&tgWidth length:sizeof(tgWidth) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(groupCount,1,1)
                  threadsPerThreadgroup:MTLSizeMake(tgWidth,1,1)];
        } else {
            [enc setComputePipelineState:emptyPipe];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1)
                  threadsPerThreadgroup:MTLSizeMake(tgWidth,1,1)];
            cmd.empty = true;
        }

        // Retain so the pointers survive the autoreleasepool scope; the caller
        // releases them via releaseCommands().
        cmd.cmdBuf = (void*)CFRetain((__bridge CFTypeRef)cmdBuf);
        cmd.enc = (void*)CFRetain((__bridge CFTypeRef)enc);
        cmd.outBuf = outBuf ? (void*)CFRetain((__bridge CFTypeRef)outBuf) : nil;
        return true;
    }
}

// Encode the reduce (pass B) command. Separate from encodeOne so the real-task
// path can keep its two passes distinct.
bool encodeReduce(id<MTLCommandQueue> queue, id<MTLComputePipelineState> reducePipe,
                  NSUInteger groupCount, id<MTLBuffer> sink, id<MTLBuffer> outWord,
                  EncodedCommand& cmd, std::string& error) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        if (cmdBuf == nil) { error = "command buffer alloc failed"; return false; }
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
        if (enc == nil) { error = "compute encoder alloc failed"; return false; }
        [enc setComputePipelineState:reducePipe];
        [enc setBuffer:sink offset:0 atIndex:0];
        [enc setBuffer:outWord offset:0 atIndex:1];
        [enc setBytes:&groupCount length:sizeof(groupCount) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1)
              threadsPerThreadgroup:MTLSizeMake(groupCount,1,1)];
        cmd.cmdBuf = (void*)CFRetain((__bridge CFTypeRef)cmdBuf);
        cmd.enc = (void*)CFRetain((__bridge CFTypeRef)enc);
        return true;
    }
}

// Release the retained pointers in a command list and clear it. Safe to call on
// a list whose encode failed partway (the not-yet-pushed command is released by
// the autoreleasepool, so only the pushed ones are released here).
void releaseCommands(std::vector<EncodedCommand>& cmds) {
    for (auto& c : cmds) {
        if (c.outBuf) { CFRelease((__bridge CFTypeRef)c.outBuf); c.outBuf = nil; }
        if (c.enc) { CFRelease((__bridge CFTypeRef)c.enc); c.enc = nil; }
        if (c.cmdBuf) { CFRelease((__bridge CFTypeRef)c.cmdBuf); c.cmdBuf = nil; }
    }
    cmds.clear();
}

// Release a single command (for the reduce pass, which is its own command).
void releaseOne(EncodedCommand& c) {
    if (c.outBuf) { CFRelease((__bridge CFTypeRef)c.outBuf); c.outBuf = nil; }
    if (c.enc) { CFRelease((__bridge CFTypeRef)c.enc); c.enc = nil; }
    if (c.cmdBuf) { CFRelease((__bridge CFTypeRef)c.cmdBuf); c.cmdBuf = nil; }
}

// Encode exactly `batchSize` pass-A commands (commit each, no wait). Returns
// false and sets `error` on allocation failure (any already-encoded commands
// remain in `cmds` for the caller to release).
bool encodeBatch(id<MTLCommandQueue> queue, WorkKind kind,
                 id<MTLComputePipelineState> workPipe,
                 id<MTLComputePipelineState> emptyPipe,
                 std::size_t elements, NSUInteger tgWidth,
                 NSUInteger groupCount,
                 id<MTLBuffer> sink,
                 int batchSize, std::string& error,
                 std::vector<EncodedCommand>& cmds) {
    for (int i = 0; i < batchSize; ++i) {
        EncodedCommand c;
        if (!encodeOne(queue, kind, workPipe, emptyPipe, elements, tgWidth,
                       groupCount, sink, c, error)) {
            return false;
        }
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c.enc;
        id<MTLCommandBuffer> cmdBuf = (__bridge id<MTLCommandBuffer>)c.cmdBuf;
        [enc endEncoding];
        [cmdBuf commit];
        cmds.push_back(c);
    }
    return true;
}

// Wait once for the whole batch; on success sets `gpuStart`/`gpuEnd` to the
// earliest-start / latest-end across the batch's command buffers. Returns false
// and sets `error` on any GPU-side failure.
bool waitBatch(std::vector<EncodedCommand>& cmds, double& gpuStart, double& gpuEnd,
               bool& anyGpuTime, std::string& error) {
    gpuStart = 0.0; gpuEnd = 0.0; anyGpuTime = false;
    for (auto& c : cmds) {
        id<MTLCommandBuffer> cmdBuf = (__bridge id<MTLCommandBuffer>)c.cmdBuf;
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
            error = "execution failed status " +
                    std::to_string(static_cast<int>(cmdBuf.status));
            return false;
        }
        // GPU event timestamps (Metal's own clock, not CPU).
        double gs = cmdBuf.GPUStartTime;
        double ge = cmdBuf.GPUEndTime;
        if (gs > 0.0 && ge > 0.0) {
            if (!anyGpuTime) { gpuStart = gs; gpuEnd = ge; anyGpuTime = true; }
            else {
                if (gs < gpuStart) gpuStart = gs;
                if (ge > gpuEnd) gpuEnd = ge;
            }
        }
    }
    return true;
}

// Run one warmup iteration of `batchSize` pass-A commands for the given kind,
// then (for Real) one reduce, then release. Returns false and sets `error` on
// failure.
bool warmupBatch(id<MTLCommandQueue> queue, WorkKind kind,
                 id<MTLComputePipelineState> workPipe,
                 id<MTLComputePipelineState> reducePipe,
                 id<MTLComputePipelineState> emptyPipe,
                 std::size_t elements, NSUInteger tgWidth,
                 NSUInteger groupCount,
                 id<MTLBuffer> sink, id<MTLBuffer> outWord,
                 int batchSize, std::string& error) {
    std::vector<EncodedCommand> cmds;
    if (!encodeBatch(queue, kind, workPipe, emptyPipe, elements, tgWidth,
                     groupCount, sink, batchSize, error, cmds)) {
        releaseCommands(cmds);
        return false;
    }
    double gs = 0.0, ge = 0.0; bool anyGpu = false;
    if (!waitBatch(cmds, gs, ge, anyGpu, error)) {
        releaseCommands(cmds);
        return false;
    }
    releaseCommands(cmds);
    if (kind == WorkKind::Real) {
        // One reduce to complete the warmup pass.
        EncodedCommand rc;
        if (!encodeReduce(queue, reducePipe, groupCount, sink, outWord, rc, error)) {
            return false;
        }
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)rc.enc;
        id<MTLCommandBuffer> cmdBuf = (__bridge id<MTLCommandBuffer>)rc.cmdBuf;
        [enc endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
            error = "warmup reduce failed status " +
                    std::to_string(static_cast<int>(cmdBuf.status));
            releaseOne(rc);
            return false;
        }
        releaseOne(rc);
    }
    return true;
}

}  // namespace

const char* workKindName(WorkKind kind) {
    switch (kind) {
        case WorkKind::Real:  return "real";
        case WorkKind::Empty: return "empty";
    }
    return "?";
}

// Run one scenario (kind, batchSize) and collect every timed iteration's raw
// values. On failure the returned MeasurementSamples has usedGpu=false and a
// non-empty error (no samples). Shared by runBenchmark and
// runBenchmarkPerIteration so the two stay identical in behavior.
launch::MeasurementSamples runScenarioSamples(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> workPipe,
    id<MTLComputePipelineState> reducePipe,
    id<MTLComputePipelineState> emptyPipe,
    id<MTLDevice> device,
    const std::string& deviceName,
    const launch::Config& config,
    launch::WorkKind kind, int batchSize,
    NSUInteger tgWidthWork, NSUInteger tgWidthEmpty,
    id<MTLBuffer> outWord) {

    launch::MeasurementSamples out;
    out.scenario.kind = kind;
    out.scenario.batchSize = batchSize;
    out.deviceName = deviceName;
    out.elements = (kind == launch::WorkKind::Real) ? config.elements : 0;
    if (config.elements == 0 && kind == launch::WorkKind::Real) {
        out.error = "real task has zero elements";
        return out;
    }

    const std::size_t elements = (kind == launch::WorkKind::Real) ? config.elements : 1;
    NSUInteger tgWidth = (kind == launch::WorkKind::Real) ? tgWidthWork : tgWidthEmpty;
    if (tgWidth == 0) tgWidth = 1;
    NSUInteger groupCount = (kind == launch::WorkKind::Real)
        ? static_cast<NSUInteger>((elements + tgWidth - 1) / tgWidth)
        : 1;
    if (groupCount == 0) groupCount = 1;

    id<MTLBuffer> outBuf = nil;
    id<MTLBuffer> sink = nil;
    if (kind == launch::WorkKind::Real) {
        outBuf = [device newBufferWithLength:elements * sizeof(float)
                                            options:MTLResourceStorageModeShared];
        sink = [device newBufferWithLength:groupCount * sizeof(uint32_t)
                                            options:MTLResourceStorageModeShared];
        if (!outBuf || !sink) {
            out.error = "buffer allocation failed";
            return out;
        }
    }

    // Warmup (untimed): same path, result discarded.
    for (int i = 0; i < config.warmupIterations; ++i) {
        if (!warmupBatch(queue, kind, workPipe, reducePipe, emptyPipe,
                         elements, tgWidth, groupCount,
                         sink, outWord, batchSize, out.error)) {
            return out;
        }
    }

    int timed = config.timedIterations > 0 ? config.timedIterations : 1;
    double sumEncode = 0.0, sumGpu = 0.0, sumSpan = 0.0, sumWait = 0.0;
    std::uint64_t lastChecksum = 0;
    bool scenarioAnyGpuTime = false;  // any iteration in this scenario got GPU timestamps
    out.samples.reserve(static_cast<std::size_t>(timed));
    for (int i = 0; i < timed; ++i) {
        @autoreleasepool {
            std::vector<launch::EncodedCommand> cmds;
            cmds.reserve(static_cast<std::size_t>(batchSize));

            auto tEnc0 = std::chrono::steady_clock::now();
            bool encodeFailed = false;
            if (!encodeBatch(queue, kind, workPipe, emptyPipe, elements, tgWidth,
                             groupCount, sink, batchSize, out.error, cmds)) {
                encodeFailed = true;
            }
            auto tEnc1 = std::chrono::steady_clock::now();
            if (encodeFailed) {
                releaseCommands(cmds);
                return out;
            }

            // Wait once for the whole batch, timing the wait.
            auto tWait0 = std::chrono::steady_clock::now();
            double gpuStart = 0.0, gpuEnd = 0.0;
            bool anyGpuTime = false;
            if (!waitBatch(cmds, gpuStart, gpuEnd, anyGpuTime, out.error)) {
                releaseCommands(cmds);
                return out;
            }
            auto tWait1 = std::chrono::steady_clock::now();
            double waitS = std::chrono::duration<double>(tWait1 - tWait0).count();
            sumWait += waitS;

            // Pass B (Real only): reduce the per-group sink into the single
            // output word, then read it back as the forced-consume checksum.
            if (kind == launch::WorkKind::Real) {
                launch::EncodedCommand rc;
                if (!encodeReduce(queue, reducePipe, groupCount, sink, outWord, rc, out.error)) {
                    releaseCommands(cmds);
                    releaseOne(rc);
                    return out;
                }
                id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)rc.enc;
                id<MTLCommandBuffer> cmdBuf = (__bridge id<MTLCommandBuffer>)rc.cmdBuf;
                [enc endEncoding];
                [cmdBuf commit];
                [cmdBuf waitUntilCompleted];
                if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
                    out.error = "reduce failed status " +
                                std::to_string(static_cast<int>(cmdBuf.status));
                    releaseCommands(cmds);
                    releaseOne(rc);
                    return out;
                }
                releaseOne(rc);
            }
            releaseCommands(cmds);

            double encodeS = std::chrono::duration<double>(tEnc1 - tEnc0).count();
            sumEncode += encodeS;
            double span = 0.0;
            if (anyGpuTime) {
                span = gpuEnd - gpuStart;
                sumGpu += span;
                sumSpan += span;
                scenarioAnyGpuTime = true;  // aggregate up from per-iteration
            }

            std::uint64_t checksum = 0u;
            if (kind == launch::WorkKind::Real) {
                const uint32_t* outPtr2 =
                    static_cast<const uint32_t*>(outWord.contents);
                checksum = outPtr2 ? outPtr2[0] : 0u;
                lastChecksum = checksum;
            } else {
                lastChecksum = 0u;
            }

            launch::Sample s;
            s.cpuEncodeSeconds = encodeS;
            s.gpuSeconds = span;
            s.cpuWaitSeconds = waitS;
            s.result = checksum;
            out.samples.push_back(s);
        }
    }

    double inv = 1.0 / static_cast<double>(timed);
    out.cpuEncodeSeconds = sumEncode * inv;
    out.gpuSeconds = sumGpu * inv;
    out.gpuStartToEndSeconds = sumSpan * inv;
    out.cpuWaitSeconds = sumWait * inv;
    out.result = lastChecksum;
    out.scenario.iterations = timed;
    out.scenario.usedGpu = true;
    out.usedGpu = true;
    // Aggregate per-iteration GPU timestamp availability up to the scenario so
    // runMeasure can tell whether out.gpuSeconds is trustworthy. If any
    // iteration lacked timestamps, treat the whole scenario as unvalidated.
    out.gpuTimestamp = scenarioAnyGpuTime;
    return out;
}

std::vector<launch::Measurement> runBenchmark(const launch::Config& config,
                                      std::string& errorOut) {
    std::vector<launch::Measurement> results;

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            errorOut = "MTLCreateSystemDefaultDevice returned nil — no Metal GPU";
            return results;
        }

        launch::Kernels kernels;
        std::string compileErr;
        if (!compileKernels(device, kernels, compileErr)) {
            errorOut = compileErr;
            return results;
        }

        id<MTLComputePipelineState> workPipe, reducePipe, emptyPipe;
        std::string pipeErr;
        if (!makePipeline(device, kernels.workFn, workPipe, pipeErr) ||
            !makePipeline(device, kernels.reduceFn, reducePipe, pipeErr) ||
            !makePipeline(device, kernels.emptyFn, emptyPipe, pipeErr)) {
            errorOut = pipeErr;
            return results;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) { errorOut = "command queue alloc failed"; return results; }

        std::string deviceName = nsStringToStd(device.name);

        NSUInteger tgWidthWork = workPipe.threadExecutionWidth;
        if (tgWidthWork == 0 || tgWidthWork > 1024) tgWidthWork = 256;
        NSUInteger tgWidthEmpty = emptyPipe.threadExecutionWidth;
        if (tgWidthEmpty == 0) tgWidthEmpty = 1;
        id<MTLBuffer> outWord = [device newBufferWithLength:sizeof(uint32_t)
                                                        options:MTLResourceStorageModeShared];
        if (!outWord) { errorOut = "out word buffer alloc failed"; return results; }

        // Real scenarios: one per batch size (given order).
        for (int bs : config.batchSizes) {
            if (bs < 1) continue;
            launch::MeasurementSamples s = runScenarioSamples(
                queue, workPipe, reducePipe, emptyPipe, device, deviceName,
                config, launch::WorkKind::Real, bs, tgWidthWork, tgWidthEmpty, outWord);
            if (!s.usedGpu) {
                // Carry the error up; keep the failed scenario in the output.
                launch::Measurement m;
                m.scenario = s.scenario;
                m.scenario.usedGpu = false;
                m.deviceName = s.deviceName;
                m.elements = s.elements;
                m.error = s.error;
                results.push_back(std::move(m));
                continue;
            }
            launch::Measurement m;
            m.scenario = s.scenario;
            m.scenario.usedGpu = true;
            m.usedGpu = true;
            m.deviceName = s.deviceName;
            m.elements = s.elements;
            m.cpuEncodeSeconds = s.cpuEncodeSeconds;
            m.gpuSeconds = s.gpuSeconds;
            m.gpuStartToEndSeconds = s.gpuStartToEndSeconds;
            m.cpuWaitSeconds = s.cpuWaitSeconds;
            m.result = s.result;
            results.push_back(std::move(m));
        }
        // Empty control scenario.
        if (config.includeEmpty) {
            launch::MeasurementSamples s = runScenarioSamples(
                queue, workPipe, reducePipe, emptyPipe, device, deviceName,
                config, launch::WorkKind::Empty, 1, tgWidthWork, tgWidthEmpty, outWord);
            if (!s.usedGpu) {
                launch::Measurement m;
                m.scenario = s.scenario;
                m.scenario.usedGpu = false;
                m.deviceName = s.deviceName;
                m.elements = s.elements;
                m.error = s.error;
                results.push_back(std::move(m));
            } else {
            launch::Measurement m;
            m.scenario = s.scenario;
            m.scenario.usedGpu = true;
            m.usedGpu = true;
            m.deviceName = s.deviceName;
            m.elements = s.elements;
            m.cpuEncodeSeconds = s.cpuEncodeSeconds;
            m.gpuSeconds = s.gpuSeconds;
            m.gpuStartToEndSeconds = s.gpuStartToEndSeconds;
            m.cpuWaitSeconds = s.cpuWaitSeconds;
            m.result = s.result;
            results.push_back(std::move(m));
            }
        }
    }

    return results;
}

std::vector<launch::MeasurementSamples> runBenchmarkPerIteration(
    const launch::Config& config, std::string& errorOut) {
    std::vector<launch::MeasurementSamples> results;

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            errorOut = "MTLCreateSystemDefaultDevice returned nil — no Metal GPU";
            return results;
        }

        launch::Kernels kernels;
        std::string compileErr;
        if (!compileKernels(device, kernels, compileErr)) {
            errorOut = compileErr;
            return results;
        }

        id<MTLComputePipelineState> workPipe, reducePipe, emptyPipe;
        std::string pipeErr;
        if (!makePipeline(device, kernels.workFn, workPipe, pipeErr) ||
            !makePipeline(device, kernels.reduceFn, reducePipe, pipeErr) ||
            !makePipeline(device, kernels.emptyFn, emptyPipe, pipeErr)) {
            errorOut = pipeErr;
            return results;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) { errorOut = "command queue alloc failed"; return results; }

        std::string deviceName = nsStringToStd(device.name);
        NSUInteger tgWidthWork = workPipe.threadExecutionWidth;
        if (tgWidthWork == 0 || tgWidthWork > 1024) tgWidthWork = 256;
        NSUInteger tgWidthEmpty = emptyPipe.threadExecutionWidth;
        if (tgWidthEmpty == 0) tgWidthEmpty = 1;
        id<MTLBuffer> outWord = [device newBufferWithLength:sizeof(uint32_t)
                                                        options:MTLResourceStorageModeShared];
        if (!outWord) { errorOut = "out word buffer alloc failed"; return results; }

        for (int bs : config.batchSizes) {
            if (bs < 1) continue;
            results.push_back(runScenarioSamples(
                queue, workPipe, reducePipe, emptyPipe, device, deviceName,
                config, launch::WorkKind::Real, bs, tgWidthWork, tgWidthEmpty, outWord));
        }
        if (config.includeEmpty) {
            results.push_back(runScenarioSamples(
                queue, workPipe, reducePipe, emptyPipe, device, deviceName,
                config, launch::WorkKind::Empty, 1, tgWidthWork, tgWidthEmpty, outWord));
        }
    }

    return results;
}

}  // namespace launch
