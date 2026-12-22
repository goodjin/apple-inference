// src/generate_cmd.hpp —— `a04 generate` 子命令（卡 F07.greedy.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §1.4（generate 入口、参数、
// 输入 raw token IDs、`--eos-id` 缺省、JSONL 输出、退出码）、§4.7（退出码
// 唯一表）、§8.1–§8.3（贪心 + 停止条件 + 128 步对拍）。
//
// 用法：
//   a04 generate --plan-dir <dir> --model <model.gguf> --ids <ids.txt|-> \
//                --max-tokens <N> [--spec <spec.json>] [--eos-id <id>] \
//                [--ignore-eos] [--top-k <K>] [--out <jsonl>] \
//                [--plan-prefill <path>] [--plan-decode <path>]
//   - --ids：每行一个 raw token ID；"-" 从 stdin 读；空输入 → 退出 2
//     （add_bos=False，不暗补）。
//   - --spec：缺省 <plan-dir>/spec.json（generate 需要 spec.json 加载权重与
//     算指纹；缺省文件不存在 → 退出 2）。
//   - --eos-id：缺省取 spec.json 的 tokenizer.eos_id；spec 无该字段且命令行
//     未给 → 退出 2（§1.4）。
//   - Plan 取法（B4）：调内部 compile（幂等）确保 <plan-dir> 下有 prefill 与
//     decode 两份 Plan（缺哪份补哪份；模型/spec 不一致或 Plan 校验失败按 §4.7
//     传播退出码 2/3/4）；--plan-prefill / --plan-decode 显式覆盖路径，加载时
//     校验 phase 与 model_sha256 一致（不一致 → 3）。
//   - --ignore-eos：遇到 eos_id 也不停（V2 的 128 步对拍用；§8.1 默认遇 EOS
//     停，finish_reason="eos"）。
//   - --top-k K：每行加 logits_top（top-K 的 [id, score]，分数降序、同分 id
//     升序）。
//   - 输出 JSONL（stdout 或 --out）：每行 {"step":k,"token":id[,"logits_top":
//     [[id,score],...]]}；末行 {"usage":{"prompt_tokens":P,
//     "completion_tokens":C,"finish_reason":"eos"|"length"|"cancelled"}}。
//   - SIGINT：置取消标志，在安全点停下（当前 GPU 步完成、KV 无在途写入），
//     输出已生成 token + usage(finish_reason="cancelled")，退出码 4（§4.7）。
//
// 退出码（§4.7 唯一表）：
//   0 正常结束（eos / length）；2 用法错误（缺参数/未知选项/路径不存在/
//   ids 非法或为空/--eos-id 缺失）；3 模型或 Plan 被拒（不支持架构/指纹或
//   Plan 校验失败/模型-Plan 不匹配）；4 运行时错误（IO/设备/GPU 错误）或
//   用户取消（finish_reason="cancelled"）。
#ifndef A04_GENERATE_CMD_HPP
#define A04_GENERATE_CMD_HPP

#include <cstdint>
#include <functional>
#include <ostream>
#include <string>

namespace a04 {
namespace generate {

struct GenerateRequest {
    std::string planDir;
    std::string modelPath;
    std::string specPath;     // 空 = <planDir>/spec.json
    std::string idsPath;      // 文件路径或 "-"（stdin）
    std::string outPath;      // 空 = stdout
    std::string planPrefill;  // 可选覆盖（空 = 用 compile 产出的 prefill Plan）
    std::string planDecode;   // 可选覆盖（空 = 用 compile 产出的 decode Plan）
    std::uint32_t maxTokens = 0;
    std::int64_t eosId = -1;  // -1 = 未给（缺省取 spec.json tokenizer.eos_id）
    bool ignoreEos = false;
    std::uint32_t topK = 0;   // 0 = 不输出 logits_top
    std::function<bool()> shouldCancel;  // 空 = 不取消
};

// 执行一次 generate（不依赖 argv；供 generateMain 与自测直接调用）。
// 返回进程退出码（§4.7）；诊断信息写 err，JSONL 写 out（或 outPath）。
int runGenerate(const GenerateRequest& request, std::ostream& out, std::ostream& err);

// 子命令入口：argv[1] == "generate"（argv[0] 为程序名）。
int generateMain(int argc, char** argv);

}  // namespace generate
}  // namespace a04

#endif  // A04_GENERATE_CMD_HPP
