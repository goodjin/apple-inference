// engine/kv.hpp —— F05.kv.01：连续 KV 缓冲 + 长度检查 + 会话清空（engine 层）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§6.3（KV 布局
// [2, n_kv_heads, max_ctx, head_dim] f32、位置上限、长度检查 CAPACITY_EXCEEDED
// 且旧状态不变、会话清空、取消语义）、§6.4（prefill / 单步 dispatch）、§9.1
// （分层判据）、§11.2 F05 行、§13 验收映射。
//
// 本模块是纯 C++20（不含 Objective-C 类型），只通过 rt:: 公开接口（BufferPool
// / QueueSet / PipelineCache / attention_prefill / attention_decode）驱动 GPU。
// 不改 F04 / E01–E07 既有行为。
//
// KV 布局（与 F04 attention.hpp 的交接约定一致）：
//   kv_state shape = [2, n_kv_heads, max_ctx, head_dim] f32 行主序，
//   kind 0 = K、kind 1 = V；元素 (kind, kv_head, pos, d) 线性下标 =
//     (((kind * n_kv_heads + kv_head) * max_ctx + pos) * head_dim + d)。
//   小模型 [2, 2, 40960, 64] f32 = 10,485,760 元素 = 41,943,040 字节（40 MB）。
//
// 谁写 kv_state（追加方案）：
//   - prefill：rt::attention_prefill 在同一内核里把 k/v 写进
//     kv_state[pos_start, pos_start+seq_len) 并算因果注意力（F04 已实现）。
//   - decode（单 token）：F04 的 attention_decode 只读 kv_state[0..pos]、不写
//     kv_state。本模块在调 attention_decode 之前，先提交一个自带的极小 MSL
//     拷贝内核（kv_append_main，经 rt::PipelineCache 编译）把本步 k/v 从调用
//     方缓冲逐位拷进 kv_state[position]，等真实完成后才提交 attention_decode。
//     两次 dispatch 在同一个 QueueSet 上串行、且每次都等真实完成才返回，所以
//     CPU / GPU 对 kv_state 没有并发写；写入的位是直接拷贝（无算术），与
//     prefill 内核写入的位相同 → 整段 prefill 与逐步 decode 的 kv_state 逐位
//     相同。为什么不用 CPU 写：BufferPool 只把 cpuPtr 交给 allocate 的调用方，
//     本模块拿到的 k/v 是 BufferId，没有合法途径取得它们的 CPU 指针。
//
// 清空策略（设计 §6.3 允许二选一）：clear() 把 kv_state 全填 0，position 归 0。
// 选 0（不选 NaN 哨兵）：与 F04 的初始全 0 口径一致；合法区 [0, position) 之外
// 不会被读到（decode 只读 [0..pos]，prefill 只读 [0, pos_start)），清空后重算
// 结果与全新会话逐位一致。
//
// 状态与失败语义：
//   - position = 已写入的 token 数（合法 KV 区 [0, position)）。
//   - 长度检查先于任何 GPU 提交：append_prefill 的 position + seq_len > max_ctx、
//     append_decode 的 position >= max_ctx → CAPACITY_EXCEEDED（object =
//     "position"），position 与 kv_state 全块逐位不变（缓存与在途计数也不动）。
//   - 失败 / 取消：position 不前进；合法区 [0, position) 不被破坏（prefill 只写
//     [position, position+seq_len)、decode 只写 kv_state[position]）。取消按 E02
//     语义等真实完成才返回（wait 对 Cancelled 批不提前返回），所以返回时 GPU
//     已不再写 kv_state。
//   - Timeout（F04 的 wait 上限 60 s）：批次仍在途、未 forget，GPU 可能继续写
//     kv_state。此时本会话置为 inflight，之后的 append / clear 一律返回
//     RUNTIME_ERROR（object = "session"），不得继续使用；调用方等真实完成后开
//     新会话（或丢弃本会话）。
//   - 单会话单写者：同一 KvSession 的 append / clear 不得并发调用；并发只读
//     （外部只读 kv_state）在无写入在途时由 BufferPool 的 Access 记账管。
//
// 错误返回（KvStatus，contracts.md「错误带对象定位」）：
//   code = OK / INVALID_ARGUMENT / CAPACITY_EXCEEDED / RUNTIME_ERROR；
//   to_string 给出稳定大写码名；stage 固定 "engine"；object 指出错对象
//   （配置字段名 / "session" / "position" / "seq_len" / "buffers" / "kv_state"）；
//   来自底层 rt 的错误原样保留在 runtime 字段（Cancelled / Timeout / OutOfMemory…）。
#ifndef ENGINE_KV_HPP
#define ENGINE_KV_HPP

#include "attention.hpp"
#include "buffer.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace engine {

enum class KvCode : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    CapacityExceeded,
    RuntimeError,
};

// "OK" / "INVALID_ARGUMENT" / "CAPACITY_EXCEEDED" / "RUNTIME_ERROR"。
const char* to_string(KvCode code);

struct KvStatus {
    KvCode code = KvCode::Ok;
    std::string stage = "engine";
    std::string object;
    std::string task;
    std::string message;
    rt::Status runtime;  // 来自 rt 的错误原样保留（否则为默认 Ok）

    bool ok() const { return code == KvCode::Ok; }
};

// 小模型：n_heads=14、n_kv_heads=2、head_dim=64、max_ctx=40960、scale=0.125。
struct KvConfig {
    std::uint32_t n_heads = 0;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t max_ctx = 0;
    float scale = 0.0f;
};

class KvSession {
  public:
    KvSession(rt::BufferPool& pool, rt::PipelineCache& cache, rt::QueueSet& queues);
    ~KvSession();

    KvSession(const KvSession&) = delete;
    KvSession& operator=(const KvSession&) = delete;
    KvSession(KvSession&&) = delete;
    KvSession& operator=(KvSession&&) = delete;

    // 打开：校验配置（与 F04 attention 同口径：n_heads ∈ [1,1024]、
    // n_kv_heads ∈ [1,n_heads] 且整除、head_dim ∈ [1,256]、max_ctx ∈ [1,2^24]、
    // scale 有限且 > 0、kv 元素数 ≤ 2^32−1）→ 向 BufferPool 分配 kv_state
    // [2, n_kv_heads, max_ctx, head_dim] f32 → 全填 0 → position = 0。
    // 配置非法 → INVALID_ARGUMENT（object = 字段名）；分配失败 → RUNTIME_ERROR
    // （runtime = OutOfMemory，object = "kv_state"）；重复 open → INVALID_ARGUMENT
    // （object = "session"）。
    KvStatus open(const KvConfig& config, std::string_view task = {});

    // 清空：kv_state 全填 0，position = 0（未 open / inflight 返错）。
    KvStatus clear(std::string_view task = {});

    // 释放 kv_state（析构时也自动调；幂等）。
    void close();

    bool opened() const { return kv_state_ != 0; }
    std::uint32_t position() const { return position_; }
    rt::BufferId kv_state() const { return kv_state_; }
    const KvConfig& config() const { return config_; }
    std::uint64_t element_count() const { return elements_; }
    std::uint64_t byte_count() const { return elements_ * sizeof(float); }
    // CPU 只读视图（Shared 存储；生命周期与 kv_state 相同）。仅供诊断 / 自测
    // 读取；不得在写入在途时读取。
    const float* cpu_view() const { return cpu_; }

    // prefill 追加（seq_len ≥ 1）：先长度检查（position + seq_len > max_ctx →
    // CAPACITY_EXCEEDED，不碰 GPU），再调 rt::attention_prefill(…,
    // pos_start = position, seq_len, …) 写 kv_state[position, position+seq_len)
    // 并算因果注意力；等真实完成后 position += seq_len。
    // q [seq_len, n_heads, head_dim]、k/v [seq_len, n_kv_heads, head_dim]、
    // out [seq_len, n_heads, head_dim]，f32；q/k/v/out/kv_state 两两不同。
    KvStatus append_prefill(rt::BufferId q, rt::BufferId k, rt::BufferId v, rt::BufferId out,
                            std::uint32_t seq_len, std::string_view task = {});

    // decode 追加（单 token）：position >= max_ctx → CAPACITY_EXCEEDED（不碰
    // GPU）；否则先用 kv_append_main 把 k/v 拷进 kv_state[position]，再调
    // rt::attention_decode(…, pos = position, …) 算输出；等真实完成后
    // position += 1。q/out 是 [1, n_heads, head_dim]（等价 [n_heads, head_dim]），
    // k/v 是 [1, n_kv_heads, head_dim]（等价 [n_kv_heads, head_dim]），f32；
    // q/k/v/out/kv_state 两两不同。
    KvStatus append_decode(rt::BufferId q, rt::BufferId k, rt::BufferId v, rt::BufferId out,
                           std::string_view task = {});

  private:
    KvStatus copyKvAppend(rt::BufferId k, rt::BufferId v, std::uint32_t pos,
                          std::string_view task);

    rt::BufferPool& pool_;
    rt::PipelineCache& cache_;
    rt::QueueSet& queues_;
    KvConfig config_;
    rt::BufferId kv_state_ = 0;
    float* cpu_ = nullptr;
    std::uint64_t elements_ = 0;
    std::uint32_t position_ = 0;
    bool inflight_ = false;  // 上一次调用 Timeout：GPU 可能仍在写 kv_state
};

}  // namespace engine

#endif  // ENGINE_KV_HPP
