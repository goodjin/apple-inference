// src/qwen4exp_inspect.hpp —— `a04 inspect` 子命令（VC04 五入口之三）。
//
// 用途：只读检查——加载 spec 与分片元数据并打印摘要（模式/张量数/分片数/专家
// 数/来源），不跑推理、不加载权重到 GPU。architecture.md §3.4「检查与编译只
// 产出摘要，不加载权重」。
//
// 五入口参数面（--overmem-*）与 generate-qwen4exp / serve 同口径（复用
// engine::overmem_parse_request + overmem_precheck_load）：inspect 是准入
// 检查入口，超内存请求必须过预检才给「可进入超内存模式」的结论；显式非法
// （缺模式/预算、pack 来源、未知 kind、无来源）一律拒绝、不回落默认来源。
//
// 退出码沿用 src/exit_codes.h：0 正常；2 用法/参数拒绝（含预检拒绝）；3
// spec/模型被拒；4 运行时错误。
#ifndef A04_QWEN4EXP_INSPECT_HPP
#define A04_QWEN4EXP_INSPECT_HPP

namespace a04 {
namespace qwen4exp {

// argv[1] == "inspect"（argv[0] 为程序名）。
int inspectMain(int argc, char** argv);

}  // namespace qwen4exp
}  // namespace a04

#endif  // A04_QWEN4EXP_INSPECT_HPP
