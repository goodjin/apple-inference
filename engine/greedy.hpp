// engine/greedy.hpp —— F07.greedy.01：确定性最大值（贪心采样）+ 停止条件 +
// generate 入口（engine 层）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§1.4（generate 入口、参数、
// 输入 raw token IDs、`--eos-id` 缺省、JSONL 输出、退出码）、§4.7（退出码
// 唯一表：0/2/3/4，取消=4 + finish_reason:"cancelled"）、§8.1（贪心 argmax
// 并列取最小 token id = std::max_element 左到右；停止条件 eos/length/cancel；
// scores→sample→append 循环；consumed_ids 与 pending_token 分开记）、§8.3
// （128 步对拍）、§9.1（判据层级）、§14.6/§14.7（小模型 KV：eos 65512、
// padding 65510、无 bos、rms_eps≈1e-6、freq_base 1e6）。
//
// 本模块是纯 C++20（不含 Objective-C 类型），只通过 rt:: 公开接口与 F06 的
// engine/dense.hpp、F05 的 engine/kv.hpp 驱动 GPU。不改 E01–E07 / F01–F06
// 既有行为。
//
// 分层（任务要求「generate 循环（纯逻辑与 GPU 执行分开，便于测试）」）：
//   1. 纯逻辑：argmax_token / top_k_tokens / GreedyState（consumed_ids 与
//      pending_token 分开）/ run_generate_loop（注入 initial_logits 与
//      decode_logits 两个回调；不碰 GPU，可单测）；
//   2. GPU 执行：GreedyGenerator（open → prefill → decode_step → generate）。
//
// 会话状态（contracts.md:11）：
//   - consumed_ids：已 prefill / append 送入模型的 token（= KV 已写入的序列）；
//   - pending_token：刚采样、尚未送入模型的 token（-1 = 无）；
//   - append_token() 把 pending_token 移入 consumed_ids（pending 归 -1）。
//
// generate 循环（§8.1，scores→sample→append）：
//   prefill(prompt) → logits（末位置）
//   loop:
//     [取消安全点] should_cancel() → finish_reason="cancelled"（退出码 4）
//     token = argmax(logits)（并列取最小 id）
//     token == eos_id 且未 ignore_eos → finish_reason="eos"（该 token 不输出）
//     输出 {step, token[, logits_top]}；pending_token = token；append_token()
//     tokens.size() >= max_tokens → finish_reason="length"
//     [取消安全点] should_cancel() → "cancelled"
//     decode_step(token) → 下一步 logits（KV 追加单 token）
//   取消语义：只在安全点停——当前 GPU 步已完成、KV 无在途写入；不 cancel
//   在途批次，不留下 inflight 的 KvSession。
//
// V2 对拍口径（§8.3）：fixture greedy_128.json 的参照遇 EOS 不停、固定生成
// 128 步；llama-completion 侧用 --ignore-eos 对拍。本实现默认遇 EOS 停
// （§8.1），提供 `--ignore-eos` 旗标（GenerateOptions.ignore_eos=true）跑满
// 128 步与 sampled_ids 逐 token 比较（无容差）。
//
// 嵌入 gather（§1.4 N2）：复用 F06 的 engine::gather_embedding（按 spec 表从
// GGUF 读 token_embd 的 Q4_1 行、CPU 用 rt::q4_1_dequantize_row 解码）。
// 选择按需 gather（不缓存全表）：每次 1 行 = 560 字节文件读 + 896 元素解码，
// 4 prompt + 128 步合计 ~132 次，耗时毫秒级；不占 235MB 主机缓存
// （65536×896×4B）；与 Python lookup_token_embedding 的逐值一致性由
// F06 自测的 gather_embedding 验收覆盖（本卡测试再抽样对照一次）。
//
// decode 单 token 的层前向：F06 的 run_layers 只支持从 position=0 的 prefill
// 路径（rope 位置固定 0..T-1、注意力固定走 append_prefill）。本模块在
// GreedyGenerator 内实现 T=1 的 28 层 decode 前向（与 dense.cpp 的
// run_layer_core 同一算子顺序与同一分块规则），注意力走 F05 的
// KvSession::append_decode，rope 位置取该层会话的 position。prefill 仍复用
// engine::run_layers（28 层，KV pos 0..T-1），最终 norm + 输出头复用
// engine::run_final。
//
// 错误返回（GreedyStatus，contracts.md「错误带对象定位」）：
//   code = OK / INVALID_ARGUMENT / IO_ERROR / RUNTIME_ERROR / CANCELLED；
//   stage ∈ engine|spec|io|gpu；object 指出错对象（字段名 / 张量名 / 路径 /
//   "generator" / "layer.<l>.<op>" / "buffers" / "position"）；来自底层 rt 的
//   错误原样保留在 runtime 字段。
#ifndef ENGINE_GREEDY_HPP
#define ENGINE_GREEDY_HPP

#include "buffer.hpp"
#include "dense.hpp"
#include "device.hpp"
#include "kv.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

enum class GreedyCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    IoError,
    RuntimeError,
    Cancelled,
};

// "OK" / "INVALID_ARGUMENT" / "IO_ERROR" / "RUNTIME_ERROR" / "CANCELLED"。
const char* to_string(GreedyCode code);

struct GreedyStatus {
    GreedyCode code = GreedyCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task;
    std::string message;
    rt::Status runtime;  // 来自 rt 的错误原样保留（否则为默认 Ok）

    bool ok() const { return code == GreedyCode::Ok; }
};

// ---- 纯逻辑：确定性最大值 + 并列规则（§8.1） ----

// 确定性 argmax：从左到右扫描（std::max_element 语义），返回首个最大值的
// 下标；并列时因此取最小 token id（与参照 gguf/scalar/softmax.py 及
// llama.cpp greedy 的并列规则一致）。count 必须 ≥ 1（调用方保证；count==0
// 返回 0 且不读 logits）。NaN：按 `<` 比较（NaN 不大于任何值），行为与
// std::max_element 一致。
std::uint32_t argmax_token(const float* logits, std::size_t count);

struct TopKEntry {
    std::uint32_t token = 0;
    float score = 0.0f;
};

// top-K：分数降序、同分 token id 升序（稳定排序；k==0 或 k>=count 时取
// min(k,count) 项；count==0 或 k==0 返回空表）。logits 为空指针且 count>0 →
// 空表（调用方保证非空）。
std::vector<TopKEntry> top_k_tokens(const float* logits, std::size_t count, std::size_t k);

// 会话状态：consumed_ids（已 prefill/append 的）与 pending_token（刚采样、
// 下一步才送入）分开记（contracts.md:11）。
struct GreedyState {
    std::vector<std::uint32_t> consumed_ids;
    std::int64_t pending_token = -1;  // -1 = 无待送入 token

    void reset() {
        consumed_ids.clear();
        pending_token = -1;
    }

    // 把 pending_token 移入 consumed_ids（pending 归 -1）。无 pending →
    // 返回 false 并写 *err（不改变状态）。
    bool append_token(std::string* err = nullptr);
};

// 取消回调（注入式：CLI 用 SIGINT 标志；测试可注入任意谓词）。返回 true =
// 请求取消，generate 在下一个安全点停下（当前 GPU 步已完成）。
using CancelFn = std::function<bool()>;

struct GenerateOptions {
    std::uint32_t max_tokens = 0;  // 生成上限（输出 token 数），必须 ≥ 1
    std::int64_t eos_id = -1;      // ≥ 0 必需（缺省解析在 CLI 层完成）
    bool ignore_eos = false;       // true：遇到 eos_id 也不停（V2 128 步对拍）
    std::uint32_t top_k = 0;       // 0 = 不输出 logits_top；>0 = top-K [id, score]
    CancelFn should_cancel;        // 空 = 不取消
};

struct GeneratedToken {
    std::uint32_t step = 0;   // 0 起
    std::uint32_t token = 0;
    float score = 0.0f;       // 采样时该 token 的 logit（sanity 对照，不写 JSONL）
    std::vector<TopKEntry> logits_top;  // 仅 top_k > 0 时填充
};

struct GenerateOutcome {
    std::vector<GeneratedToken> tokens;
    std::string finish_reason;  // "eos" | "length" | "cancelled"
    std::uint32_t prompt_tokens = 0;
    std::uint32_t completion_tokens = 0;
    GreedyState state;  // 结束时 consumed_ids / pending_token
};

// 纯逻辑 generate 循环（不碰 GPU）：initial_logits 给 prefill 后的末位置
// logits（vocab 维），decode_logits(token, logits) 给单步 logits。
// 返回 Ok 时 outcome 含 tokens / finish_reason / usage；回调返回错误时原样
// 传播（outcome 不写）。校验：out 非空、prompt_ids 非空、max_tokens ≥ 1、
// eos_id ≥ 0（ignore_eos=true 时也要求 ≥0，由调用方解析缺省）；违反 →
// InvalidArgument（object = out/prompt_ids/max_tokens/eos_id）。
using InitialLogitsFn = std::function<GreedyStatus(std::vector<float>*)>;
using DecodeLogitsFn = std::function<GreedyStatus(std::uint32_t, std::vector<float>*)>;

GreedyStatus run_generate_loop(const std::vector<std::uint32_t>& prompt_ids,
                               const GenerateOptions& options,
                               const InitialLogitsFn& initial_logits,
                               const DecodeLogitsFn& decode_logits, GenerateOutcome* out,
                               std::string_view task = {});

// ---- GPU 执行：GreedyGenerator ----
//
// open：load_dense_model（spec.json + GGUF）→ load_dense_weights（28 层 +
// output_norm + token_embd 上传 GPU）→ open_layer_sessions（28 个 F05
// KvSession，小模型 28×40MB=1.12GB）→ 分配 decode 临时缓冲（三块暂存 +
// 层内缓冲，各 ≤ 2048 / n_ff / n_embd 元素）。
// prefill：embedding gather（engine::gather_embedding）→ run_layers（28 层，
// KV pos 0..T-1）→ run_final（取末位置 logits [vocab]）。
// decode_step：embedding gather 单 token → 28 层 T=1（每层 append_decode，
// rope pos = 会话 position）→ run_final（[1, vocab] logits）。
// generate：reset（clear 28 个会话）→ run_generate_loop（prefill 作
// initial_logits，decode_step 作 decode_logits）。
class GreedyGenerator {
  public:
    GreedyGenerator();
    ~GreedyGenerator();

    GreedyGenerator(const GreedyGenerator&) = delete;
    GreedyGenerator& operator=(const GreedyGenerator&) = delete;

    // 打开模型与设备资源。失败返回错误（object = 字段名/张量名/路径/
    // "device"/"buffers"）；部分分配失败时已分配的资源全部释放。
    GreedyStatus open(const std::string& spec_path, const std::string& gguf_path,
                      std::string_view task = {});
    // 释放全部资源（幂等；析构自动调用）。
    void close();
    bool opened() const { return opened_; }

    const DenseModel& model() const { return model_; }
    // 真实设备信息（GPU 后端证明：deviceKey / deviceName）。
    const rt::Device& device() const;
    // 当前 KV 会话 position（28 层一致；未打开返回 0）。
    std::uint32_t position() const;

    // 清空 28 个 KvSession（新会话；position 归 0）。在途/Timeout 的会话
    // clear 被 F05 拒绝 → 返回 RuntimeError（object = "layer.<l>.session"）。
    GreedyStatus reset(std::string_view task = {});

    // prefill：要求会话 position == 0（否则 InvalidArgument(object="position")）；
    // ids 非空、长度 ≤ context_length；logits 输出 [vocab] 末位置 logits。
    GreedyStatus prefill(const std::vector<std::uint32_t>& ids, std::vector<float>* logits,
                         std::string_view task = {});

    // decode 单 token：要求会话 position ≥ 1 且 28 层一致；logits [vocab]。
    GreedyStatus decode_step(std::uint32_t token, std::vector<float>* logits,
                             std::string_view task = {});

    // 完整 generate（见 run_generate_loop）。先 reset（清空会话）再 prefill。
    GreedyStatus generate(const std::vector<std::uint32_t>& prompt_ids,
                          const GenerateOptions& options, GenerateOutcome* out,
                          std::string_view task = {});

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    DenseModel model_;
    bool opened_ = false;
};

}  // namespace engine

#endif  // ENGINE_GREEDY_HPP
