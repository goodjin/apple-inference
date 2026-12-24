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

    // H05 submit（纯追加；既有 submitOnce 一行不动）：把一批命令编进**同一个**
    // 命令缓冲、一次 commit、一个完成回调（onDone 只调一次，Completion 是整批
    // 的完成事实与整批的 GPU 起止时间戳）。提交号与 submitOnce 共用同一计数器
    // （全局单调、不重复）。语义：
    //   - commands 为空 → InvalidArgument(stage="queue")，不分配提交号、不碰池；
    //   - 逐条命令做与 submitOnce 相同的提交前校验（空 kernel / 无 pipeline、
    //     dispatch 任一维为 0、threadsPerGroup 超流水线上限、ConstBytes 实参
    //     > 4 KiB），另加 ConstBytes 实参 byteLen 之和 == constBytes.size()
    //     （否则 InvalidArgument）；任一条失败都不分配提交号、不碰池；
    //   - 资源绑定复用：整批按缓冲 id 去重后**一次** bindAllForSubmit——同一
    //     缓冲被多条命令引用时只绑一次，Access 取并（Read + 写 → ReadWrite）；
    //     声明的只读块在批内被写绑定、同一批与其他在途提交的写重叠等池规则
    //     照旧（与 submitOnce 同一套不变式，只是粒度是整批 = 一个提交号）；
    //   - 批内顺序：命令按 commands 顺序编码进同一个 compute encoder，相邻
    //     命令之间插 MTLBarrierScopeBuffers 屏障——同一缓冲的写后读/读后写
    //     在批内合法且按编码顺序串行（等价于逐条 submit+wait 的执行序）；
    //   - 完成回调：先按去重后的绑定表逐块 onLastComplete（每块恰一次），再调
    //     onDone；编码/commit 失败时回滚全部绑定、返 Internal(stage="queue")、
    //     out=0（与 submitOnce 同形）。
    //   - 执行失败（N2）：整批一个完成回调、一个完成事实；批内任一命令 GPU 失败
    //     即整批失败，输出缓冲为未定义的部分写（调用方不得消费）。失败覆盖范围
    //     以整批为单位，不与逐条 submit 的「前 k−1 条已落盘」对齐。
    //   - 提交前校验（H06 找茬 B1）：除空批/空 kernel/dispatch 含 0/threadsPerGroup
    //     超限/ConstBytes 超 4 KiB 外，groupsPerGrid[0..2] > 65535 也拒绝
    //     （InvalidArgument(stage="queue")、out=0、不绑块、不留批次记录）。
    Status submitBatchOnce(const std::vector<BatchCommand>& commands,
                           std::function<void(const Completion&)> onDone, SubmissionId& out,
                           std::string_view task = {});

  private:
    Device& device_;
    BufferPool& pool_;

    std::mutex queueMutex_;             // 提交器锁：只保护命令队列对象
    std::shared_ptr<void> queue_;       // id<MTLCommandQueue>
    std::atomic<SubmissionId> nextSubmit_{1};
};

}  // namespace rt

#endif  // RT_SUBMITTER_HPP
