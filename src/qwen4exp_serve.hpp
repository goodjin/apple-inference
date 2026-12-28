// src/qwen4exp_serve.hpp —— J05：本地端口服务（`a04 serve` 子命令，HTTP/1.1 + SSE）。
//
// 权威设计：docs/engine/design/J-engine.md v2 §6（§6.1 服务形态与动机、§6.2 契约、
// §6.3 会话生命周期与断连回收、线程模型、§6.4 与 J04/J02 的关系）；契约
// docs/engine/contracts.md（§4 CLI/serve、Result 行）；任务卡 docs/engine/tasks/J.md
// J05「分卡接健康检查、模型列表、聊天、SSE、取消与错误响应」——专属验收「仅本地
// 独立端口；断连回收，UTF-8 和终止事件正确」。
//
// 形态：进程常驻、权重加载一次；仅绑定 127.0.0.1（硬编码，无外部接口配置）；
// 手写最小 HTTP/1.1 + SSE（Connection: close；请求行 + 头 + Content-Length body；
// 其他传输编码/版本明确拒绝）。端点：
//   GET  /health                        健康检查（200 + 权重就绪状态/调度器状态）
//   GET  /v1/models                     已加载模型清单（单模型实例）
//   POST /v1/chat/completions           聊天（stream:false 完整 JSON；stream:true SSE）
//   POST /v1/cancel                     {"request_id":"..."} 取消（200 确认）
//   DELETE /v1/chat/completions/{id}    同上（路径形式）
//   GET  /debug/blocks                  J06 观测（仅 prefix_enabled 时存在；开关关 = 404 不变）：
//                                       块日志（含 request_id/first_block/wait_blocks/start_ns/
//                                       elapsed_ns）、pool_live_bytes、prefix 计数
//   POST /debug/pressure                J06 测试钩子（仅 prefix_enabled 时存在）：{"live_bytes",
//                                       "quota_bytes"} → 调度线程执行 J03 apply_pressure
//                                       （保持 evictor 单写者）并返回压力评估结果
// 错误：统一 JSON {"error":{"code","message","status"}}；未实现字段明确拒绝
// （400 unsupported_parameter），不宣称 OpenAI 完全兼容。
//
// 线程模型（§6.3，与 J04 §11 N7/N8 对齐）：
//   - accept 线程（1）：poll 监听 127.0.0.1:PORT，把已连接 fd 交给工作线程池；
//   - HTTP 工作线程（N；**实际数 = max(workers, max_queue + 2)**）：解析请求、
//     tokenize、入队；SSE 由工作线程写（从请求状态的已确认 token 列表读，与调度
//     线程解耦；空闲 heartbeat_ms 发注释帧 ": keepalive\n\n"）；断连检测（写
//     失败 / poll EOF/RST）→ 取消。工作线程下限绑定 max_queue + 2（控制余量）：
//     长生成请求最多占 max_queue 个 worker，余下 2 个保证 /health、/v1/models、
//     /v1/cancel 等控制端点与会触发 429 的超限请求总能在 worker 池里得到处理
//     （找茬 B1：控制/观测端点不被生成请求饿死；选方案 ②，理由见报告）。
//   - 调度线程（1）：等待 J05 线程安全请求队列（mutex + cv；**选 J04 §11 N7 的
//     方案 (a)**：不改调度器、不给调度器加锁——HTTP 线程只把请求放进 J05 自己的
//     队列，调度线程出队后调 `Qwen4expScheduler::submit`，即「同一队列两端」），
//     对每个就绪会话跑一块（`sched.step()`），块后把已确认 token 发布到请求状态
//     并唤醒 SSE 线程；空队列时 wait 在 cv 上（不 busy-poll step）；终态按
//     `prune(job)` → `release_qwen4exp_session` 回收（J04 §11 N2）。
//   - 取消：`request_cancel`（J04 唯一跨线程入口）在块边界生效；已输出保留、
//     不再输出（J04 §11 第 7 条，api 层不补偿/不回滚）。
//   - 权重 `Qwen4expWeights` 只读共享（加载后不变）；每个请求独立会话。
//
// 与 CLI 的关系：`serve` 只在显式子命令 `a04 serve` 时启动（src/main.cpp 分派），
// 不读开关、不影响既有 CLI 路径。
#ifndef A04_QWEN4EXP_SERVE_HPP
#define A04_QWEN4EXP_SERVE_HPP

#include "qwen4exp.hpp"
#include "qwen4exp_overmem.hpp"  // OverMemSlotBudget（批1 会话侧持有）

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rt {
class PipelineCache;
class QueueSet;
class BufferPool;
}  // namespace rt

namespace engine {
class Qwen4expPrefixIndex;
class Qwen4expEvictor;
}  // namespace engine

namespace a04 {
namespace serve {

// 分词钩子（默认实现用 tok::Tokenizer；测试可注入假实现以覆盖 UTF-8 跨 token
// 拆分与中文用例）。encode：文本 → token ids（失败写 error）；decode：单 token
// → 原始字节串（**可以是半个 UTF-8 序列**；SSE/JSON 侧负责按完整 UTF-8 码点
// 拼装，见实现）。
struct TokenizerHooks {
    std::function<bool(const std::string& text, std::vector<std::int32_t>* ids,
                       std::string* error)>
        encode;
    std::function<bool(std::int32_t id, std::string* bytes, std::string* error)> decode;
};

// 服务配置（默认值即 CLI 默认；env 覆盖见 serveMain）。
struct ServeConfig {
    std::uint16_t port = 8317;           // 监听 127.0.0.1:port；0 = 临时端口（测试）
    std::uint32_t max_ctx = 4096;        // 每请求会话 max_ctx
    std::uint32_t workers = 4;           // HTTP 工作线程数（下限）；实际 = max(workers, max_queue + 2)
    std::uint32_t max_queue = 8;         // 未结束请求上限（排队 + 运行），1..64；超出 429
    std::uint32_t max_concurrent = 2;    // 同时打开的会话上限；其余排队
    std::uint32_t heartbeat_ms = 10000;  // SSE 空闲心跳间隔（ms；0 = 关）；空闲时发注释帧 ": keepalive\n\n"
    std::uint32_t default_max_tokens = 32;
    std::uint32_t max_max_tokens = 4096;
    std::size_t max_header_bytes = 16 * 1024;   // 请求行 + 头字节上限（超出 431）
    std::size_t max_body_bytes = 1024 * 1024;   // body 上限（超出 413）
    std::string model_id = "qwen4-35b-a3b";
    std::int32_t eos_id = 248046;
    bool start_ready = true;  // false：先监听（/health 报 loading，其余 503），权重加载后 setReady(true)

    // ---- J-wire：J02 前缀 / J03 驱逐接线（默认全关 = J05 现状零变化）----
    // prefix_enabled=false（默认；serveMain 按 env QWEN4EXP_PREFIX 解析）：serve 完全不调
    // 前缀/驱逐 API，请求里的 "domain" 字段按未知字段拒绝（400 unsupported_parameter），
    // 响应/快照/块日志与 J05 逐字节一致。
    // prefix_enabled=true 时：只有「请求带 domain 字段」或「prefix_default_domain 非空
    // （env QWEN4EXP_PREFIX_DOMAIN）」的请求才走前缀路径；两者都空 = 不启用（隐私红线：
    // 默认域为空不启用前缀）。跨域不复用由 J02 索引按 domain 分区保证。
    bool prefix_enabled = false;
    std::string prefix_default_domain;  // env QWEN4EXP_PREFIX_DOMAIN；空 = 无默认域
    // 指纹（J02 N1；构造见 src/qwen4exp_prefix_fp.hpp）：
    //   prefix_model = prefix_model_fingerprint_from_spec(spec.json 原文字节)
    //   prefix_templ = prefix_templ_fingerprint(plan.hparams(), eos_id)
    // 两项在 prefix_enabled 时必须非空（否则带 domain 的请求返回 500 prefix_not_configured）。
    std::string prefix_model;
    std::string prefix_templ;
    // 可选注入（测试/嵌入）：外部创建的前缀索引与 evictor（非拥有，生命周期须覆盖
    // Server；同一时刻只有一个 Server 的调度线程访问它们——单写者口径同 J02/J03）。
    // nullptr 且 prefix_enabled → Server 自建并拥有。prefix_evictor 非空要求
    // prefix_index 非空。prefix_evictor 为 null 而 prefix_index 非空 → Server 在该索引
    // 上自建 evictor（拥有）。
    engine::Qwen4expPrefixIndex* prefix_index = nullptr;
    engine::Qwen4expEvictor* prefix_evictor = nullptr;
};

// 请求终态快照（测试/观测用；终态后保留在 completed 表里）。
struct RequestSnapshot {
    std::string id;
    std::string state;          // queued | running | done | cancelled | failed
    std::string finish_reason;  // eos | length | cancelled | error
    std::vector<std::int32_t> token_ids;
    std::uint32_t prompt_tokens = 0;
    std::uint64_t blocks_run = 0;
    std::uint32_t session_position = 0;  // 回收前会话 position（J04 取消不变量）
    std::uint64_t tokens_seen = 0;       // 回收前会话 tokens_seen 大小
    bool cancel_requested = false;
    std::string error_code;
    std::string error_message;
    // J-wire 前缀观测（prefix_enabled 且本请求带域时才非空/非 0；其余 = 空/0）。
    std::string prefix_domain;           // 生效隔离域（请求 domain 或默认域）
    std::string prefix_outcome;          // computed_new | resumed_from_checkpoint | recomputed_after_eviction | disabled
    std::string prefix_lookup;           // J02 lookup outcome：disabled|hit|domain_miss|fingerprint_miss|no_match|no_checkpoint|hash_collision
    std::uint32_t prefix_seeded_tokens = 0;  // 命中续起的 L（= 省下的 prefill 前向步数）
    std::uint64_t prefix_checkpoint_id = 0;  // 命中的检查点 id（未命中 0）
};

// 前缀接线累计观测（线程安全；Server::prefixStats()）。三态计数来自 J03
// Qwen4expEvictor::open_session_with_prefix 的分类结果（serve 调度线程每次 open 后透出）。
struct PrefixStats {
    bool enabled = false;                     // Server 是否挂了前缀索引
    std::uint64_t requests = 0;               // 走前缀 open 的请求数（带域）
    std::uint64_t computed_new = 0;           // 三态：新算
    std::uint64_t resumed = 0;                // 三态：命中检查点续起
    std::uint64_t recomputed_after_eviction = 0;  // 三态：被 J03 驱逐后重算
    std::uint64_t seeded_tokens_total = 0;    // 命中续起累计省下的 prefill 步数（Σ L）
    std::uint64_t registrations = 0;          // 成功登记的检查点数
    std::uint64_t register_rejected = 0;      // 登记被拒（J02 上限/J03 压力第 3 级；非错误）
    std::uint64_t checkpoints = 0;            // 当前存活检查点数（最近一次同步）
    std::uint64_t evictions = 0;              // J03 累计驱逐的检查点数（无引用 + 活跃）
};

struct BlockLogEntry {
    std::uint32_t job = 0;
    int kind = 0;  // Qwen4expBlockKind：0 预填 / 1 decode / 2 投机
    std::uint32_t tokens = 0;
    // ---- J06 观测扩展（追加字段；既有调用方按前三个字段读，不受影响）----
    // 调度器块日志的时序/公平性字段（J04b/J04c）：first_block 的首块 wait_blocks =
    // 该请求首块排队延迟（排队 TTFT，块数口径）；start_ns/elapsed_ns 为 steady_clock
    // 纳秒时刻/块耗时；request_id 为 serve 侧请求号（调度线程按 job 映射）。
    bool first_block = false;
    std::uint32_t wait_blocks = 0;
    std::uint64_t start_ns = 0;
    std::uint64_t elapsed_ns = 0;
    std::string request_id;
};

// 常驻服务（一个实例 = 一个监听端口 + 调度线程 + 工作线程池）。不拥有
// cache/queues/pool/plan/weights：调用方保证它们的生命周期覆盖 Server。
class Server {
  public:
    Server(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
           const engine::Qwen4expPlan& plan, const engine::Qwen4expWeights& weights,
           ServeConfig config, TokenizerHooks hooks);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    // 绑定 127.0.0.1:port 并启动 accept / 工作 / 调度线程。失败返回 false 并写 error
    // （端口占用、socket 失败等）；不留下半启动状态。
    bool start(std::string* error);
    // 优雅关停（写死口径：停止接受 → 取消全部活动请求 → 调度线程把在途块跑完、
    // 按 prune→release 回收会话 → 工作线程写完终止事件并关闭连接 → join 全部线程）。
    // 幂等。
    void stop();
    bool running() const;

    // 权重就绪状态（/health 的 status 字段：loading/ok/error；未 ready 时模型列表
    // 与聊天返回 503 model_not_ready）。
    void setReady(bool ready, std::string detail = std::string());
    bool ready() const;
    std::string readyDetail() const;

    std::uint16_t port() const;
    std::string boundHost() const;  // getsockname 得到的实际绑定地址（应为 127.0.0.1）

    // 观测（线程安全）：请求快照（活动或最近完成的）、块日志快照、计数。
    bool snapshot(const std::string& request_id, RequestSnapshot* out) const;
    std::vector<BlockLogEntry> blockLog() const;
    std::uint64_t jobsSubmitted() const;
    std::uint64_t jobsCompleted() const;
    std::uint64_t requestsRejected() const;
    std::uint32_t activeRequests() const;  // 已打开会话/已提交调度的请求数
    PrefixStats prefixStats() const;       // J-wire 前缀三态/登记/驱逐累计观测（线程安全）

    // K04 autotune 观测：把决策 JSON 对象（含场景键/选中配置/依据/历史）设为 /health 的
    // "autotune" 字段。仅 QWEN4EXP_AUTOTUNE=1 时由 serveMain 设置；空串（默认）= 字段不
    // 出现 → 默认 /health 与 J05 逐字节一致（零变化）。
    void setAutotuneStatus(const std::string& json);
    std::string autotuneStatus() const;

  private:
    struct Impl;
    friend struct Impl;  // serveMain 注入共享模型级资源（批1 槽位池/预算）
    std::unique_ptr<Impl> impl_;

    // 批1 接线（共享模型级资源）：load 期构造的槽位池与预算出参。startReq 每次开会话时
    // 把池转 shared_ptr 挂进会话（attach），预算出参只读复核。空 = off / 未带预算，不改会话。
    std::vector<std::unique_ptr<rt::VESlotPool>> shared_slot_pools;
    engine::OverMemSlotBudget slot_budget;

    // load 后由 serveMain 注入（一次所有权转移 / 只读引用）。
    void inject_shared_slot_pools(std::vector<std::unique_ptr<rt::VESlotPool>> pools);
    void inject_slot_budget(const engine::OverMemSlotBudget& budget);
    const engine::OverMemSlotBudget& shared_slot_budget() const;

    // 会话侧消费面（Impl 内 startReq 使用）。
    std::vector<std::shared_ptr<rt::VESlotPool>> take_shared_slot_pools();
    void set_session_budget(engine::OverMemSlotBudget* budget);
    engine::OverMemSlotBudget* shared_slot_budget_ref();

  public:
    // serveMain 是 Server 的友元（注入批1 共享模型级资源）。
    friend int serveMain(int argc, char** argv);

    // 批1 测试 seam：自测经真实 HTTP→startReq 链验证 execute 期复核（不绕 startReq）。
    // 生产不用；仅 qwen4exp_serve_selftest 调用。注入后下一个请求的会话即带该预算。
    void test_inject_overmem_for_test(std::vector<std::shared_ptr<rt::VESlotPool>> pools,
                                      const engine::OverMemSlotBudget& budget);
};

// `a04 serve` 子命令入口（argv[1] == "serve"）。显式子命令才启动服务。
int serveMain(int argc, char** argv);

}  // namespace serve
}  // namespace a04

#endif  // A04_QWEN4EXP_SERVE_HPP
