// src/qwen4exp_cmd.hpp —— `a04 generate-qwen4exp` 子命令（G09：hybrid 总装）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §7.2 G09 行、§11（调用链）、
// §6.2（greedy 采样口径：argmax、eos 停止、max_tokens）。
//
// 用法：
//   a04 generate-qwen4exp --model <dir> [--spec <spec.json>] \
//        (--prompt <text> | --ids <ids.txt|->) --max-tokens <N> \
//        [--eos-id <id>] [--max-ctx <N>] [--out <jsonl>]
//   - --model：模型分片所在目录（分片文件名取 spec.shards）；分词器从含
//     tokenizer KV 的分片加载（逐分片尝试；G00-tok）。
//   - --spec：缺省 <model>/spec.json（gguf/spec_export.py 导出）。
//   - --prompt：文本 prompt，走 G00-tok encode；--ids：每行一个 token id
//     （"-" 从 stdin 读）。二者互斥。
//   - --eos-id：缺省 spec.json tokenizer.eos_id（主模型 248046）。
//   - --max-tokens：默认 16。
//   - --max-ctx：默认 4096（设计 §4）。
//   - 输出 JSONL（stdout 或 --out）：{step, token} 逐行 + 末行 usage；
//     与 `a04 generate`（F07）同格式。退出码沿用 F §4.7：0 正常（eos/length）、
//     2 用法错误、3 模型/spec 被拒、4 运行时错误/取消（SIGINT）。
#ifndef A04_QWEN4EXP_CMD_HPP
#define A04_QWEN4EXP_CMD_HPP

namespace a04 {
namespace qwen4exp {

// argv[1] == "generate-qwen4exp"（argv[0] 为程序名）。
int generateMain(int argc, char** argv);

}  // namespace qwen4exp
}  // namespace a04

#endif  // A04_QWEN4EXP_CMD_HPP
