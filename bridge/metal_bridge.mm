// Objective-C++ implementation of the Metal bridge for A05.
//
// docs/engine/tasks/A.md card A05: real MTLDevice enumeration, runtime-compiled
// MSL for a minimal vector-add kernel, GPU execution, and CPU reference
// comparison. The offline Metal Toolchain is NOT installed, so this file
// compiles against the system Metal framework only — no xcrun metal or
// metallib calls.
//
// Three distinct evidence points required by V0:
//   1. MSL compilation  — [device newLibraryWithSource:options:error:]
//   2. Pipeline creation — [device newComputePipelineStateWithFunction:error:]
//   3. GPU execution    — command buffer commit + waitUntilCompleted

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_bridge.hpp"

#include <cstdio>
#include <cstring>
#include <sstream>

namespace bridge {

// ---------------------------------------------------------------------------
// MSL source — embedded, compiled at runtime by the Metal driver
// ---------------------------------------------------------------------------
static const char* kVectorAddMSL = R"msl(
#include <metal_stdlib>
using namespace metal;

kernel void vector_add(device const float* a       [[buffer(0)]],
                       device const float* b        [[buffer(1)]],
                       device       float* output   [[buffer(2)]],
                       uint id [[thread_position_in_grid]])
{
    output[id] = a[id] + b[id];
}
)msl";

// ---------------------------------------------------------------------------
// Device enumeration
// ---------------------------------------------------------------------------

std::vector<DeviceInfo> enumerateDevices(std::string& reason) {
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        if (devices == nil || devices.count == 0) {
            reason = "No Metal-capable devices found on this system";
            return {};
        }

        std::vector<DeviceInfo> result;
        result.reserve(devices.count);
        for (id<MTLDevice> dev in devices) {
            DeviceInfo info;
            info.name = std::string(dev.name.UTF8String);
            info.registryId = std::to_string(dev.registryID);
            info.isLowPower = dev.isLowPower;
            info.isHeadless = dev.isHeadless;
            result.push_back(std::move(info));
        }

        if (result.empty()) {
            reason = "MTLCopyAllDevices returned zero devices";
        }
        return result;
    }
}

// ---------------------------------------------------------------------------
// Error string helper
// ---------------------------------------------------------------------------

const char* gpuErrorString(GpuError err) {
    switch (err) {
        case GpuError::NoDevice:               return "No Metal device available";
        case GpuError::DeviceCreateFailed:      return "Failed to create Metal device";
        case GpuError::LibraryCompileFailed:    return "Failed to compile MSL source at runtime";
        case GpuError::PipelineFailed:          return "Failed to create compute pipeline state";
        case GpuError::BufferCreateFailed:      return "Failed to allocate Metal buffer";
        case GpuError::CommandBufferFailed:     return "Failed to create command buffer";
        case GpuError::SubmissionFailed:        return "Failed to commit command buffer";
        case GpuError::WaitFailed:              return "GPU wait/execution failed";
        case GpuError::MslCompileFailed:        return "MSL runtime compilation error";
        case GpuError::Unknown:                 return "Unknown GPU error";
    }
    return "Unknown GPU error";
}

// ---------------------------------------------------------------------------
// GPU vector-add
// ---------------------------------------------------------------------------

bool runVectorAddGpu(const std::vector<float>& a,
                     const std::vector<float>& b,
                     VectorAddResult& result,
                     std::string& errorDetail) {
    @autoreleasepool {
        // --- 1. Device -------------------------------------------------------
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            errorDetail = "MTLCreateSystemDefaultDevice returned nil — "
                          "no Metal-capable GPU on this machine";
            return false;
        }

        result.deviceName = std::string(device.name.UTF8String);

        // --- 2. MSL compilation (V0 evidence #1) -----------------------------
        NSError* compileError = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> library = [device newLibraryWithSource:@(kVectorAddMSL)
                                                        options:options
                                                          error:&compileError];
        if (library == nil) {
            errorDetail = "MSL compilation failed: ";
            if (compileError) {
                errorDetail += std::string(compileError.localizedDescription.UTF8String);
            } else {
                errorDetail += "unknown error (no NSError)";
            }
            return false;
        }

        // --- 3. Pipeline state (V0 evidence #2) -------------------------------
        id<MTLFunction> kernelFunc = [library newFunctionWithName:@"vector_add"];
        if (kernelFunc == nil) {
            errorDetail = "MSL library compiled but function 'vector_add' not found";
            return false;
        }

        NSError* pipelineError = nil;
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:kernelFunc
                                                   error:&pipelineError];
        if (pipeline == nil) {
            errorDetail = "Pipeline creation failed: ";
            if (pipelineError) {
                errorDetail += std::string(pipelineError.localizedDescription.UTF8String);
            } else {
                errorDetail += "unknown error (no NSError)";
            }
            return false;
        }

        // --- 4. Command queue and buffer --------------------------------------
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            errorDetail = "Failed to create command queue";
            return false;
        }

        NSUInteger count = a.size();
        if (count == 0) {
            result.output = {};
            result.backend = "metal";
            result.usedGpu = true;
            return true;
        }

        if (b.size() != count) {
            errorDetail = "Input vector size mismatch: a=" +
                          std::to_string(a.size()) + " b=" +
                          std::to_string(b.size());
            return false;
        }

        NSUInteger bufferSize = count * sizeof(float);
        id<MTLBuffer> bufA = [device newBufferWithBytes:a.data()
                                                length:bufferSize
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [device newBufferWithBytes:b.data()
                                                length:bufferSize
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOut = [device newBufferWithLength:bufferSize
                                                options:MTLResourceStorageModeShared];

        if (!bufA || !bufB || !bufOut) {
            errorDetail = "Buffer allocation failed (one or more buffers nil)";
            return false;
        }

        // --- 5. Encode and dispatch (V0 evidence #3) ---------------------------
        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        if (cmdBuf == nil) {
            errorDetail = "Failed to create command buffer";
            return false;
        }

        id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
        if (encoder == nil) {
            errorDetail = "Failed to create compute command encoder";
            return false;
        }

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:bufA offset:0 atIndex:0];
        [encoder setBuffer:bufB offset:0 atIndex:1];
        [encoder setBuffer:bufOut offset:0 atIndex:2];

        NSUInteger threadWidth = pipeline.threadExecutionWidth;
        NSUInteger threadsPerGroup = threadWidth;
        if (threadsPerGroup == 0) threadsPerGroup = 1;

        MTLSize gridSize = MTLSizeMake(count, 1, 1);
        MTLSize groupSize = MTLSizeMake(threadsPerGroup, 1, 1);

        [encoder dispatchThreads:gridSize
           threadsPerThreadgroup:groupSize];
        [encoder endEncoding];

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];

        MTLCommandBufferStatus status = cmdBuf.status;
        if (status != MTLCommandBufferStatusCompleted) {
            errorDetail = "GPU execution failed with status " +
                          std::to_string(static_cast<int>(status));
            if (cmdBuf.error) {
                errorDetail += ": ";
                errorDetail += std::string(cmdBuf.error.localizedDescription.UTF8String);
            }
            return false;
        }

        // --- 6. Read back ------------------------------------------------------
        void* rawPtr = bufOut.contents;
        const float* raw = static_cast<const float*>(rawPtr);
        result.output.assign(raw, raw + count);
        result.backend = "metal";
        result.usedGpu = true;
        return true;
    }
}

// ---------------------------------------------------------------------------
// CPU reference — exact element-wise addition
// ---------------------------------------------------------------------------

VectorAddResult runVectorAddCpu(const std::vector<float>& a,
                                const std::vector<float>& b) {
    VectorAddResult result;
    result.backend = "cpu-reference";
    result.usedGpu = false;
    result.output.resize(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        result.output[i] = a[i] + b[i];
    }
    return result;
}

}  // namespace bridge
