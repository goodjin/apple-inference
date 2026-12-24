// engine/qwen4exp_evict.hpp —— J03 eviction：无引用回收 / 压力降级 / 可选本地快照。
//
// 权威设计：docs/engine/design/J-engine.md v2 §4（§4.1 四级回收 + B4 目录节点驱逐、
// §4.2 损坏快照重算、§4.3 隐私红线、§4.4 与 J02 的交接）；任务卡 tasks/J.md J03：
// 实现无引用回收、压力降级和可选本地快照；验收 = 损坏快照重算，活跃状态不可回收；
// 默认不持久化私有请求。
//
// 本模块坐在 J02 的 Qwen4expPrefixIndex 之上（不改 J02 的登记/查找/续起语义），
// 消费 J02 的挂接点（qwen4exp_prefix.hpp 的 Qwen4expPrefixHooks / shrink_orphans /
// checkpoint_view / checkpoint_ids）与 J01 的页引用计数（Qwen4expPagePtr shared_ptr，
// 归零由 ~Qwen4expPage 归还 BufferPool）：
//
//   A. 无引用回收（§4.1-1）
//      * 页：refcount 归零 → 归还池（J01 已有；本模块只保证驱逐/解引用不泄漏）。
//      * 检查点级：LRU 账本记录每个检查点的登记/使用次序；无会话引用（pins==0）的
//        检查点按 LRU 最旧优先驱逐（上限触发：register 遇 J02 上限 CapacityExceeded
//        时自动让位后重试；或显式 evict_unreferenced / evict_checkpoint）。
//      * 目录节点：驱逐/移除后调 J02 shrink_orphans()——没有任何检查点挂靠的深层
//        块节点由深到浅回收，已无检查点的指纹树/域分区一并移除（B4：节点驱逐是
//        释放 N×63.09 MiB 检查点的唯一路径）。
//
//   B. 压力降级三级（§4.1-2；env QWEN4EXP_J03_PRESSURE=1 时生效；阈值写死）：
//      触发看两类水位：① BufferPool liveBytes / quota 比例；② 检查点全局开销
//      （快照 63.09 MiB/检查点 + 检查点页引用字节，入账见 watermark()）。
//        第 1 级：驱逐目录节点——按 LRU 驱逐「无会话引用（pins==0）」的检查点 +
//                孤儿节点收缩，直到开销/水位回落到第 1 级阈值以下。
//        第 2 级：第 1 级仍不够时——按 LRU 驱逐「活跃检查点」中**非当前会话**的
//                （pins>0 且 id != current_checkpoint）；当前会话的检查点不动。
//                活跃会话的页由 shared_ptr 引用计数保活（refs>0 不归还池）、会话
//                状态缓冲是会话私有拷贝——驱逐检查点不回收也不改动任何活跃状态。
//        第 3 级：仍不够 → 降级：拒收新 register（CapacityExceeded；语义 = 本次不
//                登记、非错误，调用方回退无前缀模式全量算）+ 停止分配新本地磁盘
//                快照。水位回落（下一次 evaluate/apply_pressure）自动解除降级。
//      阈值写死：ratio 0.70 / 0.85 / 0.95；检查点全局开销 4 / 8 个检查点当量
//      （当量 = 实测每检查点快照字节，主模型 66,158,592 B = 63.09 MiB）。
//      活跃状态不可回收（硬门）：有会话引用的检查点在 L1 绝不动；页 refs>0 绝不
//      归还；当前会话的检查点在 L2 不动；任何级别都不改活跃会话的状态缓冲与页内容。
//
//   C. 可选本地磁盘快照（§4.3；默认关）
//      * QWEN4EXP_SNAPSHOT 默认 0：不创建目录、不写文件（隐私红线：默认不持久化）。
//      * 开启时仍需两道显式闸门：① 域在显式白名单（config.snapshot_domains 或
//        env QWEN4EXP_SNAPSHOT_DOMAINS，空 = 任何域都不允许）；② 调用方对本次
//        检查点显式声明 public_prefix_declared=true（公开 prompt/系统提示模板）——
//        私有请求（未声明）永不落盘。文件权限 0600、进程内创建、析构/退出清理。
//      * 快照内容 = 检查点全状态：指纹、位置 L、tokens[0,L)、SSM/conv/PLE 活跃态
//        快照、KV/indexer L 段页内容；校验 = 魔数 + 版本 + 长度 + 双哈希
//        （xxhash64 + FNV-1a 64，覆盖整个 body）。
//      * 损坏快照重算（§4.2）：load_snapshot 校验失败 → 丢弃快照文件（删除）+ 返回
//        非 Ok；调用方按未命中处理，从零全量 prefill 重算（不报错、不影响其他请求）。
//        语义：快照是加速缓存不是真相源，任何快照问题都以「重算得正确结果」兜底。
//      * 加载 = 反序列化为新页 + 恢复会话状态（§4.4「直接用」分支：不自动进目录；
//        调用方需要时自行 register_checkpoint）。加载续起 == 从头算逐位（硬门）。
//
// 开关（默认全关 = J02 路径零变化）：
//   QWEN4EXP_J03_EVICT=0（默认）：构造时不挂观察者、不自动驱逐、不收缩孤儿、不落盘；
//     register_checkpoint 直接转发 J02，其余操作 no-op / 返回 Disabled。
//   QWEN4EXP_J03_PRESSURE=0（默认）：压力降级不生效（evaluate/apply_pressure 返回
//     evaluated=false）。
//   QWEN4EXP_SNAPSHOT=0（默认）：本地快照不生效。
//   QWEN4EXP_SNAPSHOT_DIR / QWEN4EXP_SNAPSHOT_DOMAINS / QWEN4EXP_J03_QUOTA_BYTES：
//     见各字段注释。开关在构造时读取（进程启动/首次调用前设定）。
//
// 生命周期：BufferPool 与 Qwen4expPrefixIndex 必须比本对象活得久；析构时卸下观察者
// 并清理本进程写出的快照文件。单写者（同 J02 索引口径，调用方串行化）。同一索引同时
// 只应挂一个 evictor（后构造者覆盖观察者；析构时卸下）。上限触发的自动让位只在
// evictor.register_checkpoint 路径生效；直接调 index.register_checkpoint 仍按 J02
// 语义返回 CapacityExceeded（观察者只记账，不代驱）。
#ifndef ENGINE_QWEN4EXP_EVICT_HPP
#define ENGINE_QWEN4EXP_EVICT_HPP

#include "qwen4exp.hpp"
#include "qwen4exp_prefix.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// ---- 压力降级阈值（写死；见文件头 B）----
inline constexpr double kQwen4expPressureLevel1Ratio = 0.70;  // live/quota ≥ 70% → 第 1 级
inline constexpr double kQwen4expPressureLevel2Ratio = 0.85;  // ≥ 85% → 第 2 级
inline constexpr double kQwen4expPressureLevel3Ratio = 0.95;  // ≥ 95% → 第 3 级
// 检查点全局开销水位：4 / 8 个检查点当量（当量 = 实测每检查点快照字节；主模型 63.09 MiB）。
inline constexpr std::uint32_t kQwen4expPressureLevel1Checkpoints = 4;
inline constexpr std::uint32_t kQwen4expPressureLevel2Checkpoints = 8;
// 主模型每检查点快照当量（66,158,592 B = 63.09 MiB，J02 实测）；无检查点时用作参考当量。
inline constexpr std::uint64_t kQwen4expCheckpointUnitBytes = 66158592ull;

// 可选配置（均可不设，走 env/默认）。
struct Qwen4expEvictConfig {
    std::uint64_t quota_bytes = 0;  // 压力水位配额（字节）；0 = 不按 pool 比例触发（env QWEN4EXP_J03_QUOTA_BYTES）
    std::string snapshot_dir;       // 快照目录；空 = env QWEN4EXP_SNAPSHOT_DIR，再空 = ./.qwen4exp-snapshots
    std::vector<std::string> snapshot_domains;  // 显式域白名单；空 = env QWEN4EXP_SNAPSHOT_DOMAINS（再空 = 无域允许）
};

// 一次驱逐/收缩的汇总（显式 evict / 上限让位）。
struct Qwen4expEvictSummary {
    std::uint32_t checkpoints_evicted = 0;  // 驱逐的检查点数
    std::uint64_t snapshot_bytes_freed = 0; // 释放的快照缓冲字节
    std::uint64_t page_bytes_freed = 0;     // 因 refs 归零归还池的页字节（仅检查点独占页）
    std::uint64_t nodes_removed = 0;        // 孤儿块节点回收数
    std::uint64_t trees_removed = 0;        // 空指纹树移除数
    std::uint64_t domains_removed = 0;      // 空域分区移除数
};

// 压力降级一次评估的结果。
struct Qwen4expPressureResult {
    bool evaluated = false;            // 压力降级开关是否启用（J03_EVICT=1 && J03_PRESSURE=1）
    std::uint32_t level_before = 0;    // 触发前水位等级（按注入/采样样本）0..3
    std::uint32_t level = 0;           // 本次实际生效的最高等级 0..3
    std::uint32_t level1_evicted = 0;  // 第 1 级驱逐的无引用检查点数
    std::uint32_t level2_evicted = 0;  // 第 2 级驱逐的非当前活跃检查点数
    std::uint64_t nodes_removed = 0;   // 伴随的孤儿节点回收数
    bool register_rejected = false;    // 第 3 级生效：拒收新 register（调用方回退无前缀模式）
    bool snapshot_paused = false;      // 第 3 级生效：停止分配新本地磁盘快照
    std::uint64_t live_bytes = 0;      // 评估后的 live 估算/采样（字节）
    std::uint64_t quota_bytes = 0;     // 配额（字节；0 = 未设）
    std::uint64_t checkpoint_overhead_bytes = 0;  // 评估后的检查点全局开销（快照+页引用字节）
};

// 累计统计。
struct Qwen4expEvictStats {
    std::uint64_t pinned_checkpoints = 0;        // 当前有会话引用（pins>0）的检查点数
    std::uint64_t unreferenced_checkpoints = 0;  // 当前无会话引用（pins==0）的检查点数
    std::uint64_t evicted_unreferenced = 0;      // 累计驱逐的无引用检查点数（显式/上限/压力）
    std::uint64_t evicted_active = 0;            // 累计驱逐的活跃检查点数（仅第 2 级）
    std::uint64_t evictions_on_limit = 0;        // 上限触发让位驱逐次数（检查点数）
    std::uint64_t pressure_level1 = 0;           // 第 1 级触发次数
    std::uint64_t pressure_level2 = 0;           // 第 2 级触发次数
    std::uint64_t pressure_level3 = 0;           // 第 3 级触发次数
    std::uint64_t level3_register_rejects = 0;   // 第 3 级拒收新 register 次数
    std::uint64_t orphan_nodes_removed = 0;      // 孤儿块节点累计回收数
    std::uint64_t orphan_trees_removed = 0;      // 空指纹树累计移除数
    std::uint64_t orphan_domains_removed = 0;    // 空域分区累计移除数
    std::uint64_t snapshots_written = 0;         // 成功写盘快照数
    std::uint64_t snapshots_loaded = 0;          // 成功加载快照数
    std::uint64_t snapshots_corrupt = 0;         // 校验失败（损坏）丢弃数
    std::uint64_t snapshots_skipped_private = 0; // 因未声明公开而拒绝落盘数（私有请求）
    std::uint64_t snapshots_skipped_domain = 0;  // 因域不在白名单而拒绝落盘数
    std::uint64_t snapshots_skipped_pressure = 0;// 因压力第 3 级暂停落盘数
    std::uint64_t snapshot_bytes_written = 0;    // 写盘总字节
    std::uint64_t snapshot_bytes_loaded = 0;     // 加载总字节
    std::uint64_t snapshot_files_cleaned = 0;    // 退出清理删除的文件数
    bool pressure_degraded = false;              // 第 3 级生效中（降级）
};

// 水位表补全（v2 B4）：检查点全局开销入账 = 每检查点 63.09 MiB 快照 + 页引用字节。
struct Qwen4expWatermarkEntry {
    std::uint64_t checkpoints = 0;
    std::uint64_t checkpoint_snapshot_bytes = 0;   // 全部检查点快照缓冲字节
    std::uint64_t checkpoint_page_refs = 0;        // 检查点持有的页引用项数
    std::uint64_t checkpoint_page_bytes = 0;       // 检查点持有的页字节合计
    std::uint64_t checkpoint_total_bytes = 0;      // = checkpoint_snapshot_bytes + checkpoint_page_bytes
    std::uint64_t per_checkpoint_snapshot_bytes = 0;  // 平均每检查点快照字节（主模型 66,158,592 = 63.09 MiB）
    std::uint64_t per_checkpoint_page_refs = 0;    // 平均每检查点页引用项数
    std::uint64_t pinned_checkpoints = 0;
    std::uint64_t unreferenced_checkpoints = 0;
    std::uint64_t nodes = 0;                       // trie 块节点数
    std::uint64_t trees = 0;                       // 指纹树数
    std::uint64_t domains = 0;                     // 域分区数
    std::uint64_t pool_live_bytes = 0;
    std::uint64_t pool_peak_bytes = 0;
    std::uint64_t pool_idle_bytes = 0;
    std::uint64_t quota_bytes = 0;
};

// 本地快照落盘结果（outcome != Written 均为「跳过、非错误」，HybridStatus 返回 Ok）。
enum class Qwen4expSnapshotOutcome : std::uint8_t {
    Disabled = 0,        // QWEN4EXP_SNAPSHOT=0（默认）或 J03_EVICT=0：不建目录、不写文件
    NotWhitelisted,      // 域不在显式白名单
    NotDeclaredPublic,   // 调用方未显式声明可快照（私有请求不落盘）
    PressurePaused,      // 压力第 3 级：停止分配新磁盘快照
    Written,             // 已写盘（权限 0600）
    IoError,             // 写文件/建目录失败（HybridStatus 同时返回 IoError）
};

struct Qwen4expSnapshotInfo {
    Qwen4expSnapshotOutcome outcome = Qwen4expSnapshotOutcome::Disabled;
    std::string path;            // Written 时 = 快照文件路径
    std::uint64_t file_bytes = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t hash1 = 0;     // xxhash64(body)
    std::uint64_t hash2 = 0;     // FNV-1a 64(body)
    std::uint32_t position = 0;
};

struct Qwen4expSnapshotLoadInfo {
    bool loaded = false;
    bool corrupt = false;    // 校验失败（魔数/版本/长度/双哈希/布局）
    bool discarded = false;  // 损坏文件已丢弃（删除）
    std::string reason;      // 失败原因
    std::uint64_t file_bytes = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t hash1 = 0;
    std::uint64_t hash2 = 0;
    std::uint32_t position = 0;
};

// ---------------------------------------------------------------------------
// Qwen4expEvictor
// ---------------------------------------------------------------------------
class Qwen4expEvictor {
public:
    Qwen4expEvictor(rt::BufferPool& pool, Qwen4expPrefixIndex& index);
    ~Qwen4expEvictor();
    Qwen4expEvictor(const Qwen4expEvictor&) = delete;
    Qwen4expEvictor& operator=(const Qwen4expEvictor&) = delete;

    void set_config(const Qwen4expEvictConfig& config);
    Qwen4expEvictConfig config() const;

    bool enabled() const;           // QWEN4EXP_J03_EVICT=1
    bool pressure_enabled() const;  // enabled && QWEN4EXP_J03_PRESSURE=1
    bool snapshot_enabled() const;  // enabled && QWEN4EXP_SNAPSHOT=1

    // ---- 会话引用账本（活跃状态不可回收的判据）----
    // 续起成功 → pin（引用 +1，刷新 LRU 使用时刻）；会话结束 → unpin（引用 -1）。
    // 有会话引用（pins>0）的检查点：第 1 级与显式 evict_unreferenced 绝不动。
    void pin_checkpoint(std::uint64_t checkpoint_id);
    void unpin_checkpoint(std::uint64_t checkpoint_id);
    void release_session_reference(std::uint64_t checkpoint_id) { unpin_checkpoint(checkpoint_id); }
    // 当前会话的检查点（第 2 级保护：驱逐活跃检查点时保留它；0 = 无）。
    void set_current_checkpoint(std::uint64_t checkpoint_id);
    std::uint64_t current_checkpoint() const;
    std::uint64_t pin_count(std::uint64_t checkpoint_id) const;

    // ---- 检查点 LRU 驱逐 ----
    // 显式驱逐：按 LRU（最旧在前）驱逐无会话引用（pins==0）的检查点，最多 max_count 个
    // （默认全部）；每次驱逐后收缩孤儿节点。J03 关 → 不做事，返回全 0。
    Qwen4expEvictSummary evict_unreferenced(std::uint32_t max_count = 0xFFFFFFFFu);
    // 显式驱逐指定检查点（不看引用计数；管理/L2 用）；返回是否移除。J03 关 → false。
    bool evict_checkpoint(std::uint64_t checkpoint_id, Qwen4expEvictSummary* summary = nullptr);

    // 登记包装：
    //   J03 关 → 直接转发 J02 index.register_checkpoint（J02 路径零变化）。
    //   J03 开 → ① 压力第 3 级生效中：拒收（CapacityExceeded，语义 = 本次不登记、
    //   非错误；调用方回退无前缀模式全量算）；② 调 J02 register；③ 遇 J02 上限
    //   （CapacityExceeded）→ 按 LRU 驱逐无引用检查点让位（超全局上限驱逐任意域最旧；
    //   超每域上限驱逐该域最旧）→ 重试；仍失败（全被引用）返回 CapacityExceeded；
    //   ④ 成功且配置了配额时评估一次压力水位。
    HybridStatus register_checkpoint(const Qwen4expPlan& plan, const Qwen4expSession& session,
                                     const Qwen4expPrefixFingerprint& fp, std::uint64_t* out_id,
                                     std::string_view task = "j03.evict");

    // 续起包装：转发 qwen4exp_prefix_open_session；命中则 pin 检查点（活跃引用）。
    // 会话结束由调用方 unpin_checkpoint(result.pinned_checkpoint_id)（或 release_session_reference）。
    struct OpenResult {
        Qwen4expPrefixOpenResult prefix;
        std::uint64_t pinned_checkpoint_id = 0;
        bool pinned = false;
    };
    HybridStatus open_session_with_prefix(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                          const Qwen4expPrefixFingerprint& fp,
                                          const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                                          std::uint32_t max_ctx, Qwen4expSession& out,
                                          OpenResult* result = nullptr,
                                          std::string_view task = "j03.evict");

    // ---- 压力降级三级 ----
    // evaluate_pressure：采样 pool.stats().liveBytes 与 config.quota_bytes 后执行分级动作。
    // apply_pressure：注入水位样本（测试/嵌入方用）——live_bytes/quota_bytes 由调用方给。
    // 两者都要求 pressure_enabled()；否则返回 evaluated=false 且不改任何状态。
    Qwen4expPressureResult evaluate_pressure();
    Qwen4expPressureResult apply_pressure(std::uint64_t live_bytes, std::uint64_t quota_bytes);
    bool pressure_degraded() const;

    // ---- 孤儿节点收缩（没有任何检查点挂靠的深层节点回收）----
    Qwen4expPrefixShrinkStats shrink_orphans();

    // ---- 可选本地磁盘快照 ----
    // 落盘：默认关/域不在白名单/未声明公开/压力暂停 → 不写文件（Ok + outcome 说明）。
    HybridStatus save_snapshot(std::uint64_t checkpoint_id, bool public_prefix_declared,
                               Qwen4expSnapshotInfo* info = nullptr,
                               std::string_view task = "j03.evict");
    // 加载：校验（魔数/版本/长度/双哈希/布局）失败 → 丢弃文件（删除）+ 非 Ok
    // （info.corrupt=true）；调用方按未命中从零全量 prefill 重算。成功 → out 为恢复
    // 到位置 L 的新分页会话（页 + SSM/conv/PLE 两块 ping-pong 缓冲 + cur + tokens_seen）。
    // 前置：QWEN4EXP_PAGED=1（分页会话布局；否则 InvalidArgument）。out 传入前须为
    // 未打开状态；失败时 out 保持未打开（不泄漏）。
    HybridStatus load_snapshot(const Qwen4expPlan& plan, const std::string& path,
                               std::uint32_t max_ctx, Qwen4expSession& out,
                               Qwen4expSnapshotLoadInfo* info = nullptr,
                               std::string_view task = "j03.evict");
    // 退出清理：删除本进程写出的快照文件（析构自动调用；幂等）。
    void cleanup_snapshots();

    // ---- 统计 / 水位表 ----
    void stats(Qwen4expEvictStats* out) const;
    void watermark(Qwen4expWatermarkEntry* out) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_EVICT_HPP
