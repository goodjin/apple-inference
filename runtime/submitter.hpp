// E01：rt::Submitter —— 回调式提交原语（设计 §3.0、§3.4）。
//
// 本卡不做批次层：没有批次号、批次状态机、wait、cancel、错误分档、batchInfo
// （那些是 E02 的 QueueSet）。E01 只提供 submitOnce：编码一次 dispatch、先
// 注册回调再 commit；回调里读 status/error、对绑定块 onLastComplete、最后调
// onDone。
//
// 并发口径（设计 §1.3）：提交器锁只保护命令队列对象——建命令缓冲、编码、
// commit 三者串行化；池锁与提交器锁任何路径都不同时持有，回滚前先放提交器锁。
#ifndef RT_SUBMITTER_HPP
#define RT_SUBMITTER_HPP

#include "runtime.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rt {

class Submitter {
  public:
    Submitter(Device& device, BufferPool& pool);
    ~Submitter();

    Submitter(const Submitter&) = delete;
    Submitter& operator=(const Submitter&) = delete;

    // 提交一次 dispatch。返回的 SubmissionId 单调从 1 起，供 E02 记账。
    // 完成事实通过 onDone 以中性的 Completion 交给调用方（E01 不分档）。
    Status submitOnce(const Kernel& kernel, const std::vector<KernelArgDesc>& args,
                      const Dispatch& dispatch,
                      std::function<void(const Completion&)> onDone,
                      SubmissionId& out, std::string_view task = {});

  private:
    Device& device_;
    BufferPool& pool_;

    std::mutex queueMutex_;             // 提交器锁：只保护命令队列对象
    std::shared_ptr<void> queue_;       // id<MTLCommandQueue>
    std::atomic<SubmissionId> nextSubmit_{1};
};

}  // namespace rt

#endif  // RT_SUBMITTER_HPP
