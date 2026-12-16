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

// Copy an Objective-C string into std::string without relying on UTF8String
// being non-nil. `[nil UTF8String]` returns nil, and passing that to the
// std::string(const char*) constructor is undefined behaviour, so the nil
// case is handled explicitly with an empty string instead.
static std::string nsStringToStd(NSString* value) {
    if (value == nil) return std::string();
    const char* utf8 = value.UTF8String;
    if (utf8 == nullptr) return std::string();
    return std::string(utf8);
}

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
            info.name = nsStringToStd(dev.name);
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
// GPU vector-add
// ---------------------------------------------------------------------------

bool runVectorAddGpu(const std::vector<float>& a,
                     const std::vector<float>& b,
                     VectorAddResult& result,
                     std::string& errorDetail) {
    @autoreleasepool {
        // Start from a clean slate so a failed call never leaves the previous
        // run's output/backend/usedGpu/deviceName in place for the caller to
        // misread as this call's outcome. Every early return below leaves
        // `result` empty and usedGpu false unless it returns true.
        result = VectorAddResult{};

        // --- 0. Input validation (entry point) ----------------------------
        // a and b must describe the same number of elements. This is checked
        // before any GPU work so a mismatched request is rejected instead of
        // doing a full device/library/pipeline setup and then failing, and so
        // the CPU reference never reads b out of bounds when b is shorter.
        if (a.size() != b.size()) {
            errorDetail = "Input vector size mismatch: a=" +
                          std::to_string(a.size()) + " b=" +
                          std::to_string(b.size());
            return false;
        }

        // A zero-length addition has no elements to compute. It is a valid
        // request but it never touches the GPU, so it must not be reported as
        // a GPU run: usedGpu stays false and the backend stays at the default
        // (empty), keeping `usedGpu` an honest claim about work submitted.
        if (a.empty()) {
            result.output.clear();
            return true;
        }

        // --- 1. Device -------------------------------------------------------
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            errorDetail = "MTLCreateSystemDefaultDevice returned nil — "
                          "no Metal-capable GPU on this machine";
            return false;
        }

        result.deviceName = nsStringToStd(device.name);

        // --- 2. MSL compilation (V0 evidence #1) -----------------------------
        NSError* compileError = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> library = [device newLibraryWithSource:@(kVectorAddMSL)
                                                        options:options
                                                          error:&compileError];
        if (library == nil) {
            errorDetail = "MSL compilation failed: ";
            if (compileError) {
                errorDetail += nsStringToStd(compileError.localizedDescription);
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
                errorDetail += nsStringToStd(pipelineError.localizedDescription);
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
                errorDetail += nsStringToStd(cmdBuf.error.localizedDescription);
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
    // Same contract as the GPU path: a and b must describe the same number of
    // elements. Without this check a shorter b would be read past its end.
    if (a.size() != b.size()) {
        result.output.clear();
        return result;
    }
    result.output.resize(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        result.output[i] = a[i] + b[i];
    }
    return result;
}

}  // namespace bridge
