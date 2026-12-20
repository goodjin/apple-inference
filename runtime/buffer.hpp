// E01：rt::BufferPool —— 共享设备上的缓冲池（设计 §2）。
//
// 存储模式只用 MTLResourceStorageModeShared（设计 §2.1）：CPU 直读
// MTLBuffer.contents，不引 Managed/Private/MTLHeap。
//
// 每块两个量：callerReleased（调用方是否已 release）与「在途条目表」
// （每条 = SubmissionId + Access）。状态由这两个量派生：
//   Idle      = 条目表空 且 callerReleased 且在桶里（可复用）
//   Allocated = 条目表空 且 !callerReleased（调用方持有）
//   InFlight  = 条目表非空（可带 released 标记）
//
// live 口径（G4）：live = 已借出块（调用方持有或在途）；桶里空闲块计入 idle。
#ifndef RT_BUFFER_HPP
#define RT_BUFFER_HPP

#include "runtime.hpp"

#include <memory>
#include <string>
#include <vector>

namespace rt {

struct BufferStats {
    Bytes liveBytes = 0;         // 已借出块（调用方持有或在途）
    std::uint64_t liveCount = 0;
    Bytes idleBytes = 0;         // 桶里空闲块
    std::uint64_t idleCount = 0;
    Bytes inFlightBytes = 0;     // 条目表非空的块
    std::uint64_t inFlightCount = 0;
    std::uint64_t allocCount = 0;
    std::uint64_t freeCount = 0;
    std::uint64_t reuseHits = 0;
    Bytes peakBytes = 0;         // liveBytes 的历史最大值
};

struct BufferDesc {
    Bytes bytes = 0;
    Access access = Access::ReadWrite;
};

class BufferPool {
  public:
    explicit BufferPool(Device& device);
    ~BufferPool();

    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;

    // 配额：初始未设 = 不限；setQuotaBytes(0) = 零上限（任何非零分配
    // OutOfMemory）。超限返回 OutOfMemory(retryable=true)（设计 §2.4）。
    Status setQuotaBytes(Bytes quota);

    // 锁内取一致性快照。
    BufferStats stats() const;

    // 分配一块。outBytes 是对齐后的实际字节数；cpuPtr 是 CPU 可见指针
    // （Shared 存储的 contents）。
    Status allocate(const BufferDesc& desc, BufferId& out, void*& cpuPtr, Bytes& outBytes,
                    std::string_view task = {});

    // 调用方交还块。release 只置 callerReleased=true；块在途时保持 InFlight，
    // 完成事件到达后才入桶（设计 §2.4 不变式 2）。
    Status release(BufferId id, std::string_view task = {});

    // 纯转发 Device::usableAlignment()。
    Bytes usableAlignment() const;

  private:
    friend class Submitter;
    friend struct test_support_access;

    // 一次提交要绑定的块（设计 §3.4 的提交期绑定表）。
    struct BindRequest {
        BufferId buffer = 0;
        Access access = Access::ReadWrite;
    };

    struct Impl;
    std::unique_ptr<Impl> impl_;
    Device& device_;

    // 提交期绑定（单块）：加一条 (submit, access) 在途条目。校验调用方仍持有
    // 该块、同一提交内不重复绑定、且不与别的在途写条目重叠（设计 §2.4 不变式
    // 3/6）。outNative（可空）回传该块的原生缓冲句柄。
    Status bindForSubmit(BufferId id, SubmissionId submit, Access access, std::string_view task,
                         const void** outNative);

    // 提交期绑定（整批）：一次持池锁逐块校验绑定；任一块失败就回滚本次已绑定
    // 的条目并返回失败。outNative 与 requests 同序。
    Status bindAllForSubmit(const std::vector<BindRequest>& requests, SubmissionId submit,
                            std::string_view task, std::vector<const void*>& outNative);

    // 回滚：删掉一条在途条目，不做「已释放 → 入桶」的转移。
    Status unbindForSubmit(BufferId id, SubmissionId submit, std::string_view task);

    // 完成事件：删掉 (id, submit) 条目；条目表随之清空时按设计 §2.4 转移状态
    // （调用方已 release 则入桶，否则回到 Allocated）。条目不存在（含重复
    // 调用）返回 NotFound，计数不变。
    Status onLastComplete(BufferId id, SubmissionId submit, std::string_view task);
};

}  // namespace rt

#endif  // RT_BUFFER_HPP
