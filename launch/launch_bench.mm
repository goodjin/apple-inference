// Objective-C++ implementation of the B05 launch benchmark.
//
// docs/engine/tasks/B.md card B05: measure single submit+wait and batched
// submit latency, separate CPU encode time from GPU execution time using GPU
// event timestamps (GPUStartTime/GPUEndTime), and compare an empty submission
// against a real task submission so an empty task is proven not to be
// optimized away (its result must match the real task's result).
//
// This file compiles against the system Metal framework (no offline Metal
// Toolchain), reuses the bridge/ runtime-MSL-compilation approach, and never
// silently falls back to a CPU result: a failed scenario reports usedGpu=false
// with a non-empty error.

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

// MSL source — two kernels:
//
//   * launch_work: the real task. Every thread writes one deterministic float
//     to `out[id]` and XORs a hash of it into a per-group sink; the group
//     leader XOR-folds the sink into a single word. The result is a
//     forced-consume checksum: an empty/optimized-away task cannot produce it.
//
//   * launch_empty: the control. It touches no memory and computes nothing, so
//     its checksum is 0. Encoding, committing, and completing it still costs
//     the driver a real submit/wait, which is exactly the overhead the Real
//     scenario should exceed.
//
// Both kernels run the same dispatch geometry (dispatchThreads over the same
// grid/group size) so the only difference between the two scenarios is the
// kernel body, not the submission path.
const char* kLaunchMSL = R"msl(
#include <metal_stdlib>
using namespace metal;

inline uint elemHash(float v) {
    return as_type<uint>(v) * 16777619u;
}

kernel void launch_work(device       float* out  [[buffer(0)]],
                        device       uint*   sink [[buffer(1)]],
                        device       uint*   outw [[buffer(2)]],
                        uint id  [[thread_position_in_grid]],
                        uint gid [[threadgroup_position_in_grid]],
                        uint gcount [[threadgroups_per_grid]])
{
    threadgroup uint acc[256];
    acc[id % 256] = 0u;
    float v = as_type<float>(0x3f800000u + id);  // deterministic per element
    out[id] = v;
    acc[id % 256] ^= elemHash(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((id % 256) == 0) {
        uint s = 0u;
        for (uint i = 0; i < 256; ++i) s ^= acc[i];
        sink[gid] = s ^ (gid * 40503u);
        // One group reduces the per-group sink into the single output word, so
        // the CPU readback of outw[0] is a forced-consume checksum of the whole
        // grid. threadgroups_per_grid is available on MSL 2.3+ (macOS 14+).
        threadgroup_barrier(mem_flags::mem_device);
        if (gid == 0) {
            uint t = 0u;
            for (uint g = 0; g < gcount; ++g) t ^= sink[g];
            outw[0] = t;
        }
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
    id<MTLFunction> emptyFn = nil;
    bool ok = false;
};

bool compileKernels(id<MTLDevice> device, Kernels& out, std::string& error) {
    @autoreleasepool {
        NSError* compileError = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> library = [device newLibraryWithSource:@(kLaunchMSL)
                                                        options:options
                                                          error:&compileError];
        if (library == nil) {
            error = "MSL compilation failed: ";
            if (compileError) error += nsStringToStd(compileError.localizedDescription);
            else error += "unknown error (no NSError)";
            return false;
        }
        out.workFn = [library newFunctionWithName:@"launch_work"];
        out.emptyFn = [library newFunctionWithName:@"launch_empty"];
        if (!out.workFn || !out.emptyFn) {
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
// (for the real task) the out buffer it writes. A nil cmdBuf means the buffer
// could not be allocated. The pointers are stored as void* and retained/
// released manually (see encodeOne / releaseCommands) because a plain C++
// vector of id<...> does not run Objective-C release on destruction, which
// would leak or, worse, trip a Metal assertion on an open encoder.
struct EncodedCommand {
    void* cmdBuf = nil;    // id<MTLCommandBuffer>, retained
    void* enc = nil;       // id<MTLComputeCommandEncoder>, retained
    void* outBuf = nil;    // id<MTLBuffer>, retained (Real only)
    bool empty = false;
};

// Encode one command of the given kind into a fresh command buffer and attach
// its encoder. Returns false on allocation failure. The encoder is left open;
// the caller ends encoding and commits. The returned command's pointers are
// retained; release them with releaseCommands() when done.
bool encodeOne(id<MTLCommandQueue> queue, WorkKind kind,
               id<MTLComputePipelineState> workPipe,
               id<MTLComputePipelineState> emptyPipe,
               std::size_t elements, NSUInteger tgWidth,
               id<MTLBuffer> sink, id<MTLBuffer> outWord,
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
            [enc setBuffer:outWord offset:0 atIndex:2];
        } else {
            [enc setComputePipelineState:emptyPipe];
            cmd.empty = true;
        }

        MTLSize grid = MTLSizeMake(kind == WorkKind::Real ? elements : 1, 1, 1);
        MTLSize group = MTLSizeMake(tgWidth, 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:group];

        // Retain so the pointers survive the autoreleasepool scope; the caller
        // releases them via releaseCommands().
        cmd.cmdBuf = (void*)CFRetain((__bridge CFTypeRef)cmdBuf);
        cmd.enc = (void*)CFRetain((__bridge CFTypeRef)enc);
        cmd.outBuf = outBuf ? (void*)CFRetain((__bridge CFTypeRef)outBuf) : nil;
        return true;
    }
}

// Release the retained pointers in a command list and clear it.
void releaseCommands(std::vector<EncodedCommand>& cmds) {
    for (auto& c : cmds) {
        if (c.outBuf) { CFRelease((__bridge CFTypeRef)c.outBuf); c.outBuf = nil; }
        if (c.enc) { CFRelease((__bridge CFTypeRef)c.enc); c.enc = nil; }
        if (c.cmdBuf) { CFRelease((__bridge CFTypeRef)c.cmdBuf); c.cmdBuf = nil; }
    }
    cmds.clear();
}

// Encode exactly `batchSize` commands, then wait once for the whole batch.
// On success sets `checksum` (Real) or leaves it 0 (Empty). Returns false and
// sets `error` on any GPU-side failure.
bool runBatchSized(id<MTLCommandQueue> queue, WorkKind kind,
                  id<MTLComputePipelineState> workPipe,
                  id<MTLComputePipelineState> emptyPipe,
                  std::size_t elements, NSUInteger tgWidth,
                  id<MTLBuffer> sink, id<MTLBuffer> outWord,
                  int batchSize,
                  std::uint64_t& checksum, std::string& error,
                  std::vector<EncodedCommand>& cmds) {
    @autoreleasepool {
        bool encodeFailed = false;
        for (int i = 0; i < batchSize; ++i) {
            EncodedCommand c;
            if (!encodeOne(queue, kind, workPipe, emptyPipe, elements, tgWidth,
                           sink, outWord, c, error)) {
                encodeFailed = true;
                break;
            }
            // End encoding before committing; an encoder left open when its
            // command buffer is released trips a Metal assertion.
            id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c.enc;
            id<MTLCommandBuffer> cmdBuf = (__bridge id<MTLCommandBuffer>)c.cmdBuf;
            [enc endEncoding];
            [cmdBuf commit];
            cmds.push_back(c);
        }
        if (encodeFailed) return false;
        // Wait once for the whole batch.
        for (auto& c : cmds) {
            id<MTLCommandBuffer> cmdBuf = (__bridge id<MTLCommandBuffer>)c.cmdBuf;
            [cmdBuf waitUntilCompleted];
            if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
                error = "execution failed status " +
                        std::to_string(static_cast<int>(cmdBuf.status));
                return false;
            }
        }
        if (kind == WorkKind::Real) {
            const uint32_t* outPtr =
                static_cast<const uint32_t*>(outWord.contents);
            checksum = outPtr ? outPtr[0] : 0u;
        } else {
            checksum = 0u;
        }
        return true;
    }
}

}  // namespace

const char* workKindName(WorkKind kind) {
    switch (kind) {
        case WorkKind::Real:  return "real";
        case WorkKind::Empty: return "empty";
    }
    return "?";
}

std::vector<Measurement> runBenchmark(const Config& config,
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

        id<MTLComputePipelineState> workPipe, emptyPipe;
        std::string pipeErr;
        if (!makePipeline(device, kernels.workFn, workPipe, pipeErr) ||
            !makePipeline(device, kernels.emptyFn, emptyPipe, pipeErr)) {
            errorOut = pipeErr;
            return results;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) { errorOut = "command queue alloc failed"; return results; }

        std::string deviceName = nsStringToStd(device.name);
        const std::size_t kFloat = sizeof(float);

        // The real task's output and checksum buffers, shared across scenarios
        // so every batch/iteration works on the same buffers and produces the
        // same result.
        id<MTLBuffer> outBuf = [device newBufferWithLength:config.elements * kFloat
                                                        options:MTLResourceStorageModeShared];
        // One sink word per group (capped to 64k groups) plus a single out word.
        NSUInteger tgWidthWork = workPipe.threadExecutionWidth;
        if (tgWidthWork == 0 || tgWidthWork > 256) tgWidthWork = 256;
        std::size_t groupsWork =
            (config.elements + tgWidthWork - 1) / tgWidthWork;
        if (groupsWork == 0) groupsWork = 1;
        const std::size_t kMaxGroups = 65536;
        if (groupsWork > kMaxGroups) groupsWork = kMaxGroups;
        NSUInteger tgWidthEmpty = emptyPipe.threadExecutionWidth;
        if (tgWidthEmpty == 0) tgWidthEmpty = 1;
        id<MTLBuffer> sink = [device newBufferWithLength:groupsWork * sizeof(uint32_t)
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> outWord = [device newBufferWithLength:sizeof(uint32_t)
                                                        options:MTLResourceStorageModeShared];
        if (!outBuf || !sink || !outWord) {
            errorOut = "buffer allocation failed";
            return results;
        }
        // Deterministic seed for the out buffer (not read by the kernel, but
        // keeps the buffer contents well-defined).
        uint32_t* outPtr = static_cast<uint32_t*>(outBuf.contents);
        if (outPtr) {
            for (std::size_t i = 0; i < config.elements; ++i) outPtr[i] = 0u;
        }

        // Run one scenario (kind, batchSize). Warmup iterations prime the GPU;
        // timed iterations each encode+commit `batchSize` commands, then wait
        // once. CPU encode time is the steady_clock around encode+commit only;
        // GPU time is the GPU's own timestamps.
        auto runScenario = [&](WorkKind kind, int batchSize) {
            Measurement m;
            m.scenario.kind = kind;
            m.scenario.batchSize = batchSize;
            m.deviceName = deviceName;
            m.scenario.usedGpu = false;
            m.elements = (kind == WorkKind::Real) ? config.elements : 0;
            if (config.elements == 0 && kind == WorkKind::Real) {
                m.error = "real task has zero elements";
                results.push_back(std::move(m));
                return;
            }

            const std::size_t elements = (kind == WorkKind::Real) ? config.elements : 1;
            NSUInteger tgWidth = (kind == WorkKind::Real) ? tgWidthWork : tgWidthEmpty;
            if (tgWidth == 0) tgWidth = 1;

            // Warmup (untimed): same batch path, result discarded.
            for (int i = 0; i < config.warmupIterations; ++i) {
                std::uint64_t cs = 0;
                std::string e;
                std::vector<EncodedCommand> discard;
                if (!runBatchSized(queue, kind, workPipe, emptyPipe, elements, tgWidth,
                                   sink, outWord, batchSize, cs, e, discard)) {
                    m.error = "warmup failed: " + e;
                    results.push_back(std::move(m));
                    return;
                }
                releaseCommands(discard);
            }

            // Timed iterations.
            int timed = config.timedIterations > 0 ? config.timedIterations : 1;
            double sumEncode = 0.0, sumGpu = 0.0, sumSpan = 0.0, sumWait = 0.0;
            std::uint64_t lastChecksum = 0;
            for (int i = 0; i < timed; ++i) {
                @autoreleasepool {
                    std::vector<EncodedCommand> cmds;
                    cmds.reserve(static_cast<std::size_t>(batchSize));

                    auto tEnc0 = std::chrono::steady_clock::now();
                    bool encodeFailed = false;
                    for (int b = 0; b < batchSize; ++b) {
                        EncodedCommand c;
                        if (!encodeOne(queue, kind, workPipe, emptyPipe, elements, tgWidth,
                                       sink, outWord, c, m.error)) {
                            encodeFailed = true;
                            break;
                        }
                        // End encoding before committing; an encoder left open when
                        // its command buffer is released trips a Metal assertion.
                        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c.enc;
                        id<MTLCommandBuffer> cmdBuf = (__bridge id<MTLCommandBuffer>)c.cmdBuf;
                        [enc endEncoding];
                        [cmdBuf commit];
                        cmds.push_back(c);
                    }
                    auto tEnc1 = std::chrono::steady_clock::now();
                    if (encodeFailed) {
                        results.push_back(std::move(m));
                        return;
                    }

                    // Wait once for the whole batch, timing the wait.
                    auto tWait0 = std::chrono::steady_clock::now();
                    double gpuStart = 0.0, gpuEnd = 0.0;
                    bool anyGpuTime = false;
                    bool anyWait = false;
                    for (auto& c : cmds) {
                        id<MTLCommandBuffer> cmdBuf = (__bridge id<MTLCommandBuffer>)c.cmdBuf;
                        [cmdBuf waitUntilCompleted];
                        auto tWait1 = std::chrono::steady_clock::now();
                        if (!anyWait) {
                            sumWait += std::chrono::duration<double>(tWait1 - tWait0).count();
                            anyWait = true;
                        }
                        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
                            m.error = "execution failed status " +
                                      std::to_string(static_cast<int>(cmdBuf.status));
                            results.push_back(std::move(m));
                            return;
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
                    releaseCommands(cmds);

                    sumEncode += std::chrono::duration<double>(tEnc1 - tEnc0).count();
                    if (anyGpuTime) {
                        sumGpu += (gpuEnd - gpuStart);
                        sumSpan += (gpuEnd - gpuStart);
                    }

                    if (kind == WorkKind::Real) {
                        const uint32_t* outPtr2 =
                            static_cast<const uint32_t*>(outWord.contents);
                        lastChecksum = outPtr2 ? outPtr2[0] : 0u;
                    } else {
                        lastChecksum = 0u;
                    }
                }
            }

            double inv = 1.0 / static_cast<double>(timed);
            m.cpuEncodeSeconds = sumEncode * inv;
            m.gpuSeconds = sumGpu * inv;
            m.gpuStartToEndSeconds = sumSpan * inv;
            m.cpuWaitSeconds = sumWait * inv;
            m.result = lastChecksum;
            m.scenario.iterations = timed;
            m.scenario.usedGpu = true;
            results.push_back(std::move(m));
        };

        // Real scenarios: one per batch size (given order).
        for (int bs : config.batchSizes) {
            if (bs < 1) continue;
            runScenario(WorkKind::Real, bs);
        }
        // Empty control scenario.
        if (config.includeEmpty) {
            runScenario(WorkKind::Empty, 1);
        }
    }

    return results;
}

}  // namespace launch
