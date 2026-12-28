// src/qwen4exp_overmem_cli.hpp —— VC04 五入口共享：参数面收集 + 加载前预检。
//
// generate-qwen4exp / serve / inspect / bench 四个 C++ 入口共用同一套
// 「--overmem-* 参数面解析 + 加载前预检」逻辑（architecture.md §3.4 五入口
// 统一显式参数与拒绝码；§3.3 服务/检查在 load_qwen4exp_weights 前完成模式
// 准入）。本头文件把这段重复收成一处，各入口只负责收集原始值后调
// engine::overmemRunPrecheck。
//
// 语义（与各入口既有实现逐字一致，只是抽取共享）：
//   - present=false（完全没带 --overmem-*）→ 默认全内存请求，success=true；
//   - present=true → 收集 kv → overmem_parse_request → 失败即拒（success=
//     false，带 code/message）；成功且 is_overmem → overmem_precheck_load
//     （有专家/模式非空/来源口径），失败即拒；成功 → 填 out_request。
// 拒绝时不回落默认来源（vc04 README「口径（来源选择）」）。
#ifndef A04_QWEN4EXP_OVERMEM_CLI_HPP
#define A04_QWEN4EXP_OVERMEM_CLI_HPP

#include "qwen4exp_overmem.hpp"

#include <string>
#include <utility>
#include <vector>

namespace a04 {
namespace qwen4exp {

// 预检结果（execute 侧加载前准入结论）。
struct OverMemPrecheckOutcome {
    bool success = false;               // false = 参数/预检拒绝（调用方返回
                                        // kExitInvalidUsage）；true 且
                                        // is_overmem=false = 默认全内存请求
    bool is_overmem = false;            // 是否进入超内存路径
    engine::OverMemRequest request;     // 预检通过后的显式参数（is_overmem
                                        // 时有效）
    std::string code;                   // 拒绝码（成功时为空）
    std::string message;                // 人读原因（拒绝时填）
};

// 跑五入口共享的参数面解析 + 加载前预检。
//   present  —— 是否带了任一 --overmem-* 参数；
//   mode/budget/source —— 收集到的原始值（空 = 未给该项）；
//   n_expert —— 计划路由专家数（预检第 1 步「有路由专家」的接缝）。
OverMemPrecheckOutcome overmemRunPrecheck(bool present, const std::string& mode,
                                           const std::string& budget,
                                           const std::string& source, int n_expert);

}  // namespace qwen4exp
}  // namespace a04

#endif  // A04_QWEN4EXP_OVERMEM_CLI_HPP
