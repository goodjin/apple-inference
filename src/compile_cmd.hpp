// src/compile_cmd.hpp —— `a04 compile` 子命令（卡 F03.plan.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §1.3（compile 命令）、§4.7
// （退出码唯一表）、§16（代表性路径）。
//
// 用法：a04 compile --spec <spec.json> --model <gguf> --plan-dir <dir>
//   - 读 spec.json（compiler::json 解析器）→ F01 build_ir（prefill/decode 两份）
//   - F02 planner 计算布局 → compiler::plan 序列化两份版本化 Plan
//   - 键 = plan_key(model_sha256, device_key, phase)（device_key 取 rt::Device）
//   - 原子发布到 <plan-dir>/<plan_key>.plan（已存在且校验通过则跳过）
//   - stdout 输出 JSON 摘要：
//     {ok, prefill_plan, decode_plan, plan_key_prefix, op_count, buffer_count}
//       plan_key_prefix = prefill 计划键的前 16 个 hex 字符
//       op_count / buffer_count = 两份 Plan 的公共计数（prefill 与 decode 相同）
//
// 退出码（只用 §4.7 表）：
//   0 成功；2 用法错误（缺参数/未知选项/spec 或模型路径不存在/spec.json
//   解析失败）；3 模型被拒（不支持架构/指纹不合法/构建或布局失败/Plan 校验
//   失败）；4 运行时错误（IO/设备不可用/发布失败）。
#ifndef A04_COMPILE_CMD_HPP
#define A04_COMPILE_CMD_HPP

#include <string>

namespace a04 {
namespace compile {

struct CompileSummary {
    std::string prefillPlan;
    std::string decodePlan;
    std::string planKeyPrefix;
    int opCount = 0;
    int bufferCount = 0;
    std::string summaryJson;  // 单行 JSON（stdout 输出）
};

struct CompileOutcome {
    int exitCode = 0;
    CompileSummary summary;
    std::string error;  // 非 0 退出时的诊断文本
};

// 执行一次 compile（不打印；供 main 与自测直接调用）。
CompileOutcome compile(const std::string& specPath, const std::string& modelPath,
                       const std::string& planDir);

// 子命令入口：argv[1] == "compile"（argv[0] 为程序名）。
int compileMain(int argc, char** argv);

}  // namespace compile
}  // namespace a04

#endif  // A04_COMPILE_CMD_HPP
