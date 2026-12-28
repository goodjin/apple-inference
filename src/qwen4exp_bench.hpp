// src/qwen4exp_bench.hpp —— `a04 bench` 子命令（VC04 五入口之四）。
//
// 用途：本机测量入口骨架——读 spec、做准入预检（含超内存预检）、算预算分项
// 摘要并打印；真正的计时/基准/压测部分只编译审查、不真跑（verification
// 白名单：禁性能/计时/压测/全量 ctest/整目录 pytest/长跑）。architecture.md
// §3.4「测量仅本机」；本卡只交付可编译的骨架 + 预检接线 + 拒绝测试。
//
// 五入口参数面（--overmem-*）与 generate-qwen4exp / serve / inspect 同口径
// （复用 engine::overmem_parse_request + overmem_precheck_load）。
//
// 退出码沿用 src/exit_codes.h：0 正常；2 用法/参数拒绝（含预检拒绝）；3
// spec/模型被拒；4 运行时错误。
#ifndef A04_QWEN4EXP_BENCH_HPP
#define A04_QWEN4EXP_BENCH_HPP

namespace a04 {
namespace qwen4exp {

// argv[1] == "bench"（argv[0] 为程序名）。
int benchMain(int argc, char** argv);

}  // namespace qwen4exp
}  // namespace a04

#endif  // A04_QWEN4EXP_BENCH_HPP
