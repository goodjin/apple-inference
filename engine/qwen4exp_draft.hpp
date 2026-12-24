// engine/qwen4exp_draft.hpp —— I 阶段草稿源统一接口（I03/I04/I05 共用，提供端契约）。
//
// 权威设计：docs/engine/design/I-engine.md v1 §2.1（DraftBlock）、§3.0（PromptState /
// DraftSource 统一接口）、§3.1（I03 lookupdraft）。任务卡 docs/engine/tasks/I.md I03。
//
// 本头文件只定义设计 v1 的三个共享结构，不含任何实现、不依赖 runtime/ 或模型：
//   - DraftBlock  草稿块：候选 token 序列 + 逐位 confidence + 来源名 + 块长；
//   - PromptState 会话只读视图：只携带「本会话」的已确认 token 只读引用 + 两个标量；
//   - DraftSource 草稿源接口：name()/draft()/max_block()/available()。
//
// 隐私红线（I03 验收核心，设计 v1 §3.1）：
//   1. PromptState 只有 tokens_seen（本会话已消费 token 的 const 引用）、last_hidden_ptr、
//      position 三个字段——没有 Qwen4expSession 句柄、没有其他会话/请求的引用或指针、
//      没有全局会话表，草稿源在类型上就拿不到别的会话的数据；
//   2. tokens_seen 是 const 引用：draft 只读，不能改主会话任何状态；
//   3. draft() 返回的候选只是「候选」：验证器（I02）确认前不进任何输出/日志；草稿源自身
//      不写任何输出（I03 源码无 printf/cout/文件写入，selftest 用 stdout/stderr 捕获与
//      源码扫描两条用例证明）。
#ifndef ENGINE_QWEN4EXP_DRAFT_HPP
#define ENGINE_QWEN4EXP_DRAFT_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// 前向声明：DraftSource::draft 的签名照设计 v1 §3.0 带 plan 参数；lookup 源不读 plan
// （纯 CPU n-gram），因此本头文件不 include qwen4exp_plan.hpp。
class Qwen4expPlan;

// 草稿块（设计 v1 §2.1）。
//   tokens     ：候选 token 块 D[0..k)，k∈[1,k_max]；空块（tokens 空、block_len==0）表示
//                未命中/不可用，调用方退回单步（不报错、不阻塞）。
//   confidence ：与 tokens 等长；语义由草稿源私有（验证器不解释，只透传，I06/I07 读）。
//   source     ："lookup"|"mtp"|"dflash"（I07 分组用）；空块时为空串。
//   block_len  ：== tokens.size()。
struct DraftBlock {
    std::vector<std::int32_t> tokens;
    std::vector<float>        confidence;
    std::string               source;
    std::uint32_t             block_len = 0;
};

// 本会话已确认 token 的只读视图（设计 v1 §3.0）。字段恰为 3 个（聚合初始化：
// PromptState{vec, hidden_ptr, position}）；无所有权、无会话句柄。
struct PromptState {
    const std::vector<std::int32_t>& tokens_seen;  // 本会话已消费 token（只读视图）
    std::int32_t                     last_hidden_ptr;  // 主模型末位 hidden 的 BufferId（MTP/DFlash 用）
    std::uint32_t                    position;         // == tokens_seen.size()（不一致即拒收）
};

// 草稿源统一接口（设计 v1 §3.0）。三源各自实现：I03 lookup / I04 mtp / I05 dflash。
// 共性：draft 只读 PromptState、产 DraftBlock、不改主会话；未命中/不可用返回空块；
// available() 供 I07 判断是否可选；max_block() 为合法块长上界。
struct DraftSource {
    virtual ~DraftSource() = default;
    virtual std::string name() const = 0;
    virtual DraftBlock draft(const PromptState& st,
                             const Qwen4expPlan& plan,
                             std::string_view task = "i.draft") = 0;
    virtual std::uint32_t max_block() const = 0;
    virtual bool available() const = 0;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_DRAFT_HPP
