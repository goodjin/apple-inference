// E01：rt::Device —— 三类共用的设备句柄（设计 §1.0）。
//
// 设备不可用时构造给出 reason、available()==false；E01 的每个公开方法在设备
// 不可用时显式失败（DeviceLost），不做 CPU 回退。
//
// 构造注入缝有两个（设计 G6 + v5.1 §10.2 用例 8）：页大小查询与设备工厂，
// 都只在构造时调用一次。页大小查询取到的值即 usableAlignment()；查询失败
//（<=0）时 usableAlignment()==0，后续 allocate 显式报 Internal(stage="buffer")，
// 不按 1 兜底（设计 N22）。设备工厂返回 +1（bridge retained）的 void*，nil =
// 无设备；默认实现取系统默认设备，行为与原实现完全一致（测试用返回 nil 的
// 工厂造 available()==false，不真拔设备）。
#ifndef RT_DEVICE_HPP
#define RT_DEVICE_HPP

#include "runtime.hpp"

#include <functional>
#include <memory>
#include <string>
#include <string_view>

// 默认页大小查询（sysconf(_SC_PAGESIZE)），定义在 runtime.mm。
long sysconf_page_size();

namespace rt {

// E03：MSL 编译选项（完整定义在 pipeline.hpp）与共享编译例程的原型。
// 原型先于 Device 声明，Device 内的限定名 friend 才合法。
struct CompileOptions;

namespace detail {
// MSL → Kernel 的唯一编译例程（实现与完整说明在 pipeline.hpp / runtime.mm）。
// 需要 Device 私有访问：只取 nativeDevice() 与 available()。
Status compileKernel(Device& device, const std::string& kernelSource,
                     const std::string& kernelName, const CompileOptions& options,
                     std::shared_ptr<void>& outHandle, std::string_view task, bool* attempted);
}  // namespace detail

class Device {
  public:
    // G6 + v5.1：两条注入缝（页大小 / 设备工厂）。deviceFactory 缺省时取系统
    // 默认设备；测试注入返回 nullptr 的工厂造不可用设备（§10.2 用例 8）。
    explicit Device(std::function<long()> pageSizeQuery = ::sysconf_page_size,
                    std::function<void*()> deviceFactory = {});
    ~Device();

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    bool available() const { return available_; }
    const std::string& reason() const { return reason_; }
    // registryID + 设备名 + 系统/SDK 版本串（设计 §1.0 / F3）。
    const std::string& deviceKey() const { return deviceKey_; }
    const std::string& deviceName() const { return deviceName_; }

    // 用构造时注入的 pageSizeQuery 得到的对齐值；失败返回 0。
    Bytes usableAlignment() const { return alignment_; }

  private:
    friend class BufferPool;
    friend class Submitter;
    friend struct test_support_access;
    // E03：共享编译例程需要 nativeDevice()/available()。
    friend Status detail::compileKernel(Device&, const std::string&, const std::string&,
                                        const CompileOptions&, std::shared_ptr<void>&,
                                        std::string_view, bool*);

    // 原生设备句柄（id<MTLDevice>），只在实现文件里解释；头里只有不透明指针。
    void* nativeDevice() const { return native_.get(); }
    // 设备允许的单缓冲最大字节数（MTLDevice.maxBufferLength）。
    Bytes maxBufferLength() const;

    std::shared_ptr<void> native_;  // id<MTLDevice>
    bool available_ = false;
    Bytes alignment_ = 0;
    std::string reason_;
    std::string deviceName_;
    std::string deviceKey_;
};

}  // namespace rt

#endif  // RT_DEVICE_HPP
