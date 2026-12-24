// engine/qwen4exp_draft.hpp —— I 阶段草稿源统一接口（I03/I04/I05 共用，提供端契约）。
//
// 权威设计：docs/engine/design/I-engine.md v3 §3.0（统一接口定稿契约）、§2.1（DraftBlock）、
// §3.1（I03 lookupdraft）；任务卡 docs/engine/tasks/I.md I03。v3 §3.0 把 I03 findings
// B1/B2/N1/N2/N6/N7 的契约写进统一接口，下面的 docstring 逐条落进代码（I03 小修，只改注释）。
//
// 本头文件只定义三个共享结构，不含任何实现、不依赖 runtime/ 或模型：
//   - DraftBlock  草稿块：候选 token 序列（未验证，合法性由验证器兜底）+ 逐位 confidence + 来源名 + 块长；
//   - PromptState 会话只读视图：只携带「本会话」的已确认 token 只读引用 + 两个标量；
//   - DraftSource 草稿源接口：name()/draft()/max_block()/available()。
//
// 隐私红线（I03 验收核心，设计 §3.1）：
//   1. PromptState 只有 tokens_seen（本会话已确认 token 的 const 引用）、last_hidden_ptr、
//      position 三个字段——没有 Qwen4expSession 句柄、没有其他会话/请求的引用或指针、
//      没有全局会话表，草稿源在类型上就拿不到别的会话的数据；字段来自本会话、且
//      tokens_seen 全为已确认 token，由调用方（I02）保证（v3 §3.0，草稿源不校验会话来源）；
//   2. tokens_seen 是 const 引用：draft 只读，不能改主会话任何状态；
//   3. draft() 返回的候选只是「未验证的候选」：验证器（I02）确认前不进任何输出/日志；草稿源
//      自身不写任何输出（I03 源码无任何输出/日志/文件写调用，selftest 用 stdout/stderr 捕获
//      与源码扫描两条用例证明）。
#ifndef ENGINE_QWEN4EXP_DRAFT_HPP
#define ENGINE_QWEN4EXP_DRAFT_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// 前向声明：DraftSource::draft 的签名照设计 v3 §3.0 带 plan 参数；plan 是 I04/I05 的输入
// （层数/hparams/导出层配置），lookup 源不读（纯 CPU n-gram，实现里 (void)plan），因此本
// 头文件不 include qwen4exp_plan.hpp。
class Qwen4expPlan;

// 草稿块（设计 §2.1；v3 §3.0 定稿契约）。
//   tokens     ：候选 token 块 D[0..k)，k∈[1,k_max]；空块（tokens 空、block_len==0）表示
//                未命中/不可用，调用方退回单步（不报错、不阻塞）。
//                【候选合法性由验证器兜底（v3 §3.0 ① / I03 findings B1）】tokens 是**未验证
//                的候选**，可能含 eos（248046）或 ≥ vocab（248320）的越界 id；验证器（I02）
//                **必须逐位判合法**——eos/越界/非法 id 一律视该位为不匹配、不采纳，按不匹配
//                截断（设计 §2.3）；eos 停止语义由消费端（I02/调用方）处理。草稿源不判
//                eos/vocab、不因非法 id 截断候选（lookup 只拒收负 id 的整段历史，见 lookup 头）。
//   confidence ：与 tokens 等长；语义由草稿源私有（验证器不解释，只透传，I06/I07 读）。
//                当前 I03 给 hits/(hits+1) 为**占位**，语义待 I06/I07 消费后定稿（v3 §3.0 ④ /
//                I03 findings N2）；贪心路径 I02 不读。
//   source     ："lookup"|"mtp"|"dflash"（I07 分组用）；空块时为空串。
//   block_len  ：== tokens.size()。
struct DraftBlock {
    std::vector<std::int32_t> tokens;
    std::vector<float>        confidence;
    std::string               source;
    std::uint32_t             block_len = 0;
};

// 本会话已确认 token 的只读视图（设计 v3 §3.0；I03 findings B2/N1/N7）。字段恰为 3 个
// （聚合初始化：PromptState{vec, hidden_ptr, position}）；无所有权、无会话句柄。
// v3 契约：调用方（I02）负责保证这些字段来自本会话、且 tokens_seen 全部是「已确认」token；
// 草稿源不校验会话来源（I03 隐私红线靠此结构约束 + I02 接入时保证）。
struct PromptState {
    // 本会话已确认 token（n-gram 窗口 / MTP 输入），只读视图。
    // 全已确认（v3 §3.0 ③ / I03 findings N1）：分支未决期由调用方（I02）保证不喂草稿位
    // （不把分支期草稿位塞进 tokens_seen，或 draft 只在 commit 后调用）；lookup 不校验
    // 会话来源。position 必须 == tokens_seen.size()（不一致即拒收，lookup 返回空块）。
    const std::vector<std::int32_t>& tokens_seen;
    // 导出末位 hidden 的 BufferId：调用方（I02）保证形状/所有权/生命周期；当前消费方（I02）
    // 恒 0；I04/I05 接入时按设计 v3 §3.0 的形状契约扩展；lookup 不读此字段（I03 findings B2）。
    //   - 当前 v3 定 I04 消费 trunk 末位 hc 流 res_hc [T, hc=4, n_embd=2048]（8192 宽，对应
    //     nextn 头的 pre_fc_norm_hidden [8192]，§3.2）；T=1 取末位；
    //   - 裸 int32 BufferId 不携带形状——I04 拿到后须能从 plan 推出形状并校验（I04 卡实现时
    //     校验，或 I02 填充时附带形状描述，二选一，见 §3.2）；
    //   - 生命周期：指向主模型 final mix 之前的 hc 流缓冲，I02 在 draft 调用期间保证其有效
    //     （不被复用/释放）。
    std::int32_t last_hidden_ptr;
    // 已消费 token 数；必须 == tokens_seen.size()（不一致即拒收，lookup 返回空块）。
    std::uint32_t position;
};

// 草稿源统一接口（设计 v3 §3.0）。三源各自实现：I03 lookup / I04 mtp / I05 dflash。
// 共性：draft 只读 PromptState、产 DraftBlock、不改主会话；未命中/不可用返回空块；
// available() 供 I07 判断是否可选；max_block() 为合法块长上界（源私有，非全局上限）。
struct DraftSource {
    virtual ~DraftSource() = default;
    virtual std::string name() const = 0;
    // 产候选：返回 k 个草稿 token（k≤source->max_block()），confidence 与之等长；
    // 无法产（冷启动/未命中/权重缺失）→ 返回空块（调用方退回单步，不报错）。
    // 产出的 tokens 是未验证候选、可能含 eos/越界 id：验证器（I02）必须逐位判合法（见 DraftBlock）。
    // plan 参数（v3 §3.0 ⑤ / I03 findings N6）：是 I04/I05 的输入（层数/hparams/导出层配置）；
    // I03 lookup 不读（纯 CPU n-gram，实现里 (void)plan）。task 仅作调用方标注（lookup 不报错）。
    virtual DraftBlock draft(const PromptState& st,
                             const Qwen4expPlan& plan,
                             std::string_view task = "i.draft") = 0;
    virtual std::uint32_t max_block() const = 0;
    virtual bool available() const = 0;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_DRAFT_HPP
