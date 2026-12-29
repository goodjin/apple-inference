// runtime/deferred_batch.hpp —— 延迟批次（提交-延迟等待）作用域（header-only）。
//
// 目的：把一段连续、无 CPU 读取依赖的 GPU 小内核合并进同一个 submitBatch，
// 只在作用域末尾一次 commit（submitBatch + wait + forget）。批内命令按追加
// 顺序执行（相邻命令之间有 buffer 屏障），内核/实参/调度与逐次提交逐项相同
// → 数值逐位一致（同核同序）。
//
// 开关口径（保证默认路径零变化）：
//   - deferred::setAllowed(true) 只在超内存路径（appendCore 里 overmem_storage
//     非空）设置；默认 false。
//   - BatchScope 只有 allowed() 为 true 时才接管提交；否则作用域内所有调用
//     照旧同步 submit + wait（默认全内存路径逐句不变）。
//
// 接管范围（各 runtime 文件的 submitAndWait / gemvRun / gemmRun / 批量构造点
// 调用 tryAppendCommand / appendCommands / adoptTemps）：
//   - tryAppendCommand：内核已编译、args/paramBytes/dispatch 已就绪时，若当前
//     有活跃作用域则改追加为一条 BatchCommand 并返回 true（调用方直接返回 ok）；
//   - appendCommands：已经构造好 BatchCommand 列表的批量入口（per_expert /
//     grouped / mulMatIdBatch / rope_batch）整体移入作用域；
//   - adoptTemps：把「批次完成后才能归还」的临时缓冲所有权交给作用域，作用域
//     commit/destroy 时统一 release。
//
// 约束（调用方必读）：作用域内不得对 GPU 输出做 CPU 读取（memcpy / 标量读），
// 也不得把同一缓冲既作为批内后续命令输入又由 CPU 改写——那些点必须先 commit。
#ifndef RT_DEFERRED_BATCH_HPP
#define RT_DEFERRED_BATCH_HPP

#include "buffer.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rt {
namespace deferred {

inline constexpr std::uint64_t kDeferredWaitTimeoutMs = 60000;

struct Pending {
    std::vector<BatchCommand> commands;
    std::vector<BufferId> temps;
};

inline thread_local Pending* t_active = nullptr;
inline thread_local bool t_allowed = false;

inline bool allowed() { return t_allowed; }
inline void setAllowed(bool v) { t_allowed = v; }
inline Pending* active() { return t_active; }

// 作用域开关的 RAII 守卫（appendCore 入口按 overmem 开/关设置）。
class AllowedGuard {
  public:
    explicit AllowedGuard(bool on) : prev_(t_allowed) { t_allowed = on; }
    ~AllowedGuard() { t_allowed = prev_; }
    AllowedGuard(const AllowedGuard&) = delete;
    AllowedGuard& operator=(const AllowedGuard&) = delete;

  private:
    bool prev_;
};

// 把一条已就绪的命令追加进当前作用域（若没有活跃作用域返回 false）。
// args 里的 ConstBytes 实参：字节拷进 cmd.constBytes，实参 bytes 指针清空
// （BatchCommand 契约：批量路径不读 args[i].bytes）。
// 入参为左值引用：只有活跃作用域存在时才 move 走（不活跃时调用方的 kernel/args
// 保持原样，继续走同步 submit）。
inline bool tryAppendCommand(Kernel& kernel, std::vector<KernelArgDesc>& args,
                             const Dispatch& dispatch) {
    Pending* p = t_active;
    if (p == nullptr) return false;
    BatchCommand cmd;
    cmd.kernel = std::move(kernel);
    cmd.args = std::move(args);
    cmd.dispatch = dispatch;
    for (auto& a : cmd.args) {
        if (a.kind == KernelArgDesc::Kind::ConstBytes) {
            if (a.bytes != nullptr && a.byteLen > 0) {
                const unsigned char* b = static_cast<const unsigned char*>(a.bytes);
                cmd.constBytes.insert(cmd.constBytes.end(), b, b + a.byteLen);
            }
            a.bytes = nullptr;
        }
    }
    p->commands.push_back(std::move(cmd));
    return true;
}

// 把已构造的 BatchCommand 列表整体移入当前作用域（没有活跃作用域返回 false）。
inline bool appendCommands(std::vector<BatchCommand>& commands) {
    Pending* p = t_active;
    if (p == nullptr) return false;
    for (auto& c : commands) p->commands.push_back(std::move(c));
    commands.clear();
    return true;
}

// 把临时缓冲所有权移入当前作用域（批完成后统一 release）。没有活跃作用域
// 时不动（调用方照旧自己 release）。
inline void adoptTemps(std::vector<BufferId>& temps) {
    Pending* p = t_active;
    if (p == nullptr) return;
    p->temps.insert(p->temps.end(), temps.begin(), temps.end());
    temps.clear();
}

// 延迟批次作用域：构造时（allowed() 为真）接管提交；commit() 一次提交+等待；
// 析构时若未 commit，归还已收养的临时缓冲（命令不提交）。
class BatchScope {
  public:
    BatchScope(PipelineCache& cache, QueueSet& queues, BufferPool& pool, std::string_view task)
        : queues_(queues), pool_(pool), task_(task), prev_(t_active) {
        (void)cache;
        if (t_allowed) {
            t_active = &pending_;
            engaged_ = true;
        }
    }
    ~BatchScope() {
        if (engaged_ && t_active == &pending_) t_active = prev_;
        if (!committed_) releaseTemps();
    }
    BatchScope(const BatchScope&) = delete;
    BatchScope& operator=(const BatchScope&) = delete;

    bool active() const { return engaged_ && t_active == &pending_; }

    Status commit() {
        if (committed_) return ok();
        if (engaged_ && t_active == &pending_) t_active = prev_;
        committed_ = true;
        if (!engaged_) {
            // 作用域未接管（allowed() 为 false）：命令都已同步执行完。
            return ok();
        }
        Status st = ok();
        if (!pending_.commands.empty()) {
            BatchId batch = 0;
            st = queues_.submitBatch(1, pending_.commands, batch, task_);
            if (st.code == Status::Code::Ok) {
                BatchInfo info;
                st = queues_.wait(batch, kDeferredWaitTimeoutMs, info);
                if (st.code != Status::Code::Timeout) queues_.forget(batch, task_);
            }
            pending_.commands.clear();
        }
        releaseTemps();
        st.task = std::string(task_);
        return st;
    }

  private:
    void releaseTemps() {
        for (auto it = pending_.temps.rbegin(); it != pending_.temps.rend(); ++it) {
            pool_.release(*it, task_);
        }
        pending_.temps.clear();
    }

    QueueSet& queues_;
    BufferPool& pool_;
    std::string_view task_;
    Pending pending_;
    Pending* prev_ = nullptr;
    bool engaged_ = false;
    bool committed_ = false;
};

}  // namespace deferred
}  // namespace rt

#endif  // RT_DEFERRED_BATCH_HPP
