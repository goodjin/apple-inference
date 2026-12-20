// E01：rt::Device —— 三类共用的设备句柄（设计 §1.0）。
//
// 设备不可用时构造给出 reason、available()==false；E01 的每个公开方法在设备
// 不可用时显式失败（DeviceLost），不做 CPU 回退。
//
// 页大小是唯一的注入缝（设计 G6）：Device 构造时调用注入的 pageSizeQuery
// 一次，取到的值即 usableAlignment()；查询失败（<=0）时 usableAlignment()==0，
// 后续 allocate 显式报 Internal(stage="buffer")，不按 1 兜底（设计 N22）。
#ifndef RT_DEVICE_HPP
#define RT_DEVICE_HPP

#include "runtime.hpp"

#include <functional>
#include <memory>
#include <string>

// 默认页大小查询（sysconf(_SC_PAGESIZE)），定义在 runtime.mm。
long sysconf_page_size();

namespace rt {

class Device {
  public:
    // G6：唯一注入缝。默认实现取系统页大小。
    explicit Device(std::function<long()> pageSizeQuery = ::sysconf_page_size);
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
