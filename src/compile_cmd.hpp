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
    // VC04（lead O2）：compile 摘要须人可读——模式（默认 full_memory / 显式
    // overmem 模式名）+ 拒绝原因码（成功为空）。成功与拒绝都带 mode。
    std::string mode;        // "full_memory" | 显式模式名
    std::string reasonCode;  // 拒绝原因码（成功为空）
    std::string summaryJson;  // 单行 JSON（stdout 输出）
};

struct CompileOutcome {
    int exitCode = 0;
    CompileSummary summary;
    std::string error;  // 非 0 退出时的诊断文本
};

// 混合编译分支（VC02，VB04.plan 契约 + lead 09:46 O2 裁决）对一份 spec 的
// 校验结果摘要：模式识别 → plan_annotation 段校验 → 人可读摘要。通用 qwen3
// compile 路径**不经过**本分支（只在 architecture=="qwen4exp" 时触发）；
// 不产通用 Plan 文件、不改 compiler/plan.* 或 compiler/ir.*（plan_id 两侧
// 同公式，复用 compiler::plan::plan_key）。
struct MixCompileSummary {
    bool ok = false;  // 混合分支校验是否通过（通过=ok:true）
    std::string code;  // 失败原因码（见 kMixCode*）或 "ok"
    std::string message;
    std::string mode;  // 识别到的 architecture（识别到即回填）
    int annotation_version = 0;  // plan_annotation.annotation_version（已知才放行）
    std::string plan_id_prefix;  // plan_key 前 16 位 hex（可算则给，缺输入为空）
    long long n_solved = -1;     // 反算槽数（可算则给；-1 = 未算/缺值）
};

// 执行一次 compile（不打印；供 main 与自测直接调用）。
CompileOutcome compile(const std::string& specPath, const std::string& modelPath,
                       const std::string& planDir);

// VC04：带 mode 的 compile（五入口预检过后的模式名；默认 full_memory）。
CompileOutcome compile(const std::string& specPath, const std::string& modelPath,
                       const std::string& planDir, const std::string& mode);

// 子命令入口：argv[1] == "compile"（argv[0] 为程序名）。
int compileMain(int argc, char** argv);

}  // namespace compile
}  // namespace a04

#endif  // A04_COMPILE_CMD_HPP
