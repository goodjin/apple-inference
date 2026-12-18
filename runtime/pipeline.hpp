// runtime/pipeline.hpp — 编译缓存（PipelineCache）与共享编译例程声明。
// 权威设计：docs/engine/design/E-runtime-core.md v5.3（§1.2 接口、§2.6 键组成、
// §1.3 并发契约、§10.3 自测用例）；实现卡 E03.pipeline.01。
//
// 缓存键：deviceKey + 内核名 + 源码 SHA-256 + 全部编译选项（宏按 key 排序）。
// 调度几何（Dispatch）不进键：同键内核按提交期几何跑任意 grid。
//
// 失败不入缓存：get 编译失败时不修改缓存表，out 置空（与入参无关，一律覆盖）。
// invalidate 幂等：名字不存在也返 Ok。
//
// 并发契约（照设计 §1.3，违反即未定义行为）：
//   - 不得在持有缓冲池锁、提交器锁或队列锁的线程上调本头任何方法；
//   - 不得在完成回调或任何测试钩子里调；
//   - 析构时不得有线程还在调用（调用方保证）；
//   - 已从 get 拿到 Kernel 的在途提交批次不受 invalidate / 析构影响
//     （Kernel 是 shared_ptr 共享句柄）。

#pragma once

#include "runtime.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rt {

// MSL 编译选项。字段语义照设计 §1.2；值域照 SDK 头 MSLCompileOptions：
//   - 0 = 不设置，用系统默认（四个 uint32 字段均如此）；
//   - fastMathEnabled 恒显式设置（SDK 默认是 YES，false→NO 是真实变化）；
//   - preprocessorMacros 为空 = 空宏表（仍显式传，不用 nil）。
// 非法值（SDK 枚举之外的数字、低版本系统上的 macOS 15+ 选项）在编译层报
// InvalidArgument(stage=pipeline)。
struct CompileOptions {
    std::uint32_t languageVersion = 0;              // MTLLanguageVersion
    std::uint32_t mathMode = 0;                     // MTLMathMode（macOS 15+）
    std::uint32_t mathFloatingPointFunctions = 0;   // MTLMathFloatingPointFunctions（macOS 15+）
    std::uint32_t optimizationLevel = 0;            // MTLLibraryOptimizationLevel
    bool fastMathEnabled = false;
    std::vector<std::pair<std::string, std::string>> preprocessorMacros;
};

namespace detail {

// MSL → Kernel 的唯一编译例程（E03 起测试支撑与 PipelineCache 共用）。
// 成功时用 detail::makeKernelHandle 装配 outHandle（接管 library/function/
// pipelineState 三个原生对象的所有权）；失败时 outHandle 置空并返回：
//   设备不可用 → DeviceLost；源码或函数名无法编译 → InvalidArgument；
//   pipeline state 创建失败 → Internal。全部 stage="pipeline"。
// 声明与 device.hpp 的前置声明 / friend、runtime.mm 的定义三处签名必须一致，改签名时三处一起改。
Status compileKernel(Device& device, const std::string& kernelSource,
                     const std::string& kernelName, const CompileOptions& options,
                     std::shared_ptr<void>& outHandle, std::string_view task, bool* attempted);

// 缓存键纯函数：不碰设备。输入是已解析的 deviceKey 与全部键成分；
// 输出完整 SHA-256 摘要渲染成的 64 个小写 hex 字符（源码经 SHA-256，
// 选项按 §2.6 序列化）。重复宏 key 不在此检查（返回 string 报不了错），
// 由 PipelineCache::get 拒收。
std::string makeKey(const std::string& deviceKey, const std::string& kernelName,
                    const std::string& kernelSource, const CompileOptions& options);

}  // namespace detail

// MSL 编译缓存。一把自己的 mutex 保护键表与两个计数器；get 在锁内完成
// 查找 →（未命中时）编译 → 入表，编译不碰缓冲池 / 提交器 / 队列，不违反
// §1.3 的锁纪律。compileCount 只在真正发起编译（newLibraryWithSource）时 +1，
// 编译失败也算；hitCount 只在命中时 +1。Device 必须比本缓存活得长（本缓存
// 只持引用、不拥有 Device）。
class PipelineCache {
public:
    explicit PipelineCache(Device& device);
    ~PipelineCache();

    // source 前、name 后（设计 §1.2 逐字）。重复宏 key → InvalidArgument
    // （stage=pipeline），不编译、不入缓存、两个计数器都不动。
    Status get(const std::string& kernelSource, const std::string& kernelName,
               const CompileOptions& options, Kernel& out);

    // 删除该内核名下所有键的缓存项；名字不存在也返 Ok。
    Status invalidate(const std::string& kernelName);

    std::uint64_t compileCount() const;
    std::uint64_t hitCount() const;

    PipelineCache(const PipelineCache&) = delete;
    PipelineCache& operator=(const PipelineCache&) = delete;

private:
    Device& device_;
    mutable std::mutex mutex_;
    // 表项带内核名：键是纯哈希（makeKey 输出不含明文名），invalidate(kernelName)
    // 靠遍历比对名字删除该名字下所有键；表规模小、invalidate 低频，O(n) 可接受。
    struct CacheEntry {
        Kernel kernel;
        std::string kernelName;
    };
    std::unordered_map<std::string, CacheEntry> entries_;
    std::uint64_t compileCount_ = 0;
    std::uint64_t hitCount_ = 0;
};

} // namespace rt
