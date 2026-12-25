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
//      （当量 = 实测每检查点快照字节，主模型 66,158,592 B = 63.09 MiB）。阈值是
//      经验锚点（0.70 ≈ 留 30% 给新请求/会话工作集；0.85 ≈ 逼近配额时先牺牲非当前
//      活跃检查点；0.95 = 兜底降级；4/8 当量 ≈ 252/505 MiB ≈ 0.8×/1.6× 单会话状态
//      地板），J06 实测后可调（改常量）。
//      水位口径（N1）：池水位 = BufferPool liveBytes（池实占，含检查点快照缓冲与
//      页）+ quota；检查点全局开销 = 检查点快照字节 + 检查点页引用字节。**磁盘快照
//      文件占用不入水位**（snapshot_bytes_written 仅观测；压力第 3 级只暂停新落盘）。
//      活跃状态不可回收（硬门）：有会话引用的检查点在 L1 绝不动；页 refs>0 绝不
//      归还；当前会话的检查点在 L2 不动；任何级别都不改活跃会话的状态缓冲与页内容。
//
//   C. 可选本地磁盘快照（§4.3；默认关）
//      * QWEN4EXP_SNAPSHOT 默认 0：不创建目录、不写文件（隐私红线：默认不持久化）。
//      * 开启时仍需两道显式闸门：① 域在显式白名单（config.snapshot_domains 或
//        env QWEN4EXP_SNAPSHOT_DOMAINS，空 = 任何域都不允许）；② 调用方对本次
//        检查点显式声明 public_prefix_declared=true（公开 prompt/系统提示模板）——
//        私有请求（未声明）永不落盘。文件权限 0600、进程内创建、析构/退出清理。
//      * 快照内容 = 检查点全状态：身份字段（checkpoint_id、domain/model/templ/
//        precision、position、tokens_digest）+ tokens[0,L) + SSM/conv/PLE 活跃态快照
//        + KV/indexer L 段页内容；校验 = 魔数 + 版本 + 长度 + 双哈希（xxhash64 +
//        FNV-1a 64，覆盖整个 body）+ 布局。
//      * 身份绑定（找茬 B1）：文件是「某检查点」的快照，不只是「一段自洽的字节」。
//        文件名 = snap_<domain_hash16>_cp<checkpoint_id>_L<position>_<xxh64>.q4snap；
//        加载时 ① 文件名编码的身份（domain 哈希 / checkpoint_id / position / 内容
//        哈希）必须与 body 记录的身份一致；② 给了 expected 身份（Qwen4expSnapshotIdentity）
//        时逐项比对 checkpoint_id（非 0 时）/ domain / model / templ / precision /
//        position（非 0 时）/ tokens_digest（非 0 时）。任一不符 → 与损坏同一兜底：
//        丢弃文件（删除）+ 非 Ok + out 不打开 → 调用方从零重算。双哈希只证明「读到
//        的字节没坏」，身份绑定才证明「读到的文件就是请求的那个检查点」。
//        跨进程冷启动无 checkpoint_id 时 expected.checkpoint_id 置 0（不比对 id，
//        其余身份项仍必须匹配；文件名身份仍自动校验）。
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
// 只应挂一个 evictor：后构造者被运行期断言拒绝（N4：不挂观察者、不接管账本，
// stats().single_evictor_violations++、check_invariants 失败、修改操作被拒），先构造者
// 继续有效。上限触发的自动让位只在 evictor.register_checkpoint 路径生效；直接调
// index.register_checkpoint 仍按 J02 语义返回 CapacityExceeded（观察者只记账，不代驱）。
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
    std::uint64_t snapshots_identity_rejected = 0;  // 身份不符被拒（按损坏丢弃）数（B1）
    // J06 观测（逐请求三态）：open_session_with_prefix 的累计分类计数。
    std::uint64_t requests_total = 0;              // open_session_with_prefix 调用总数
    std::uint64_t requests_computed_new = 0;       // 新算：未命中且非「曾被驱逐」的前缀（全量算）
    std::uint64_t requests_resumed_checkpoint = 0; // 命中检查点续起（seeded_tokens = L）
    std::uint64_t requests_recomputed_after_eviction = 0;  // 被驱后重算：未命中但前缀曾被 J03 驱逐
    std::uint64_t requests_seeded_tokens_total = 0;        // 命中续起累计省下的 prefill 步数（= Σ L）
    std::uint64_t evicted_prefix_digests_tracked = 0;      // 被驱逐前缀摘要账本当前条数（有界）
    // N4：单 evictor / 单写者契约的运行期断言计数（应恒为 0）。
    std::uint64_t single_evictor_violations = 0;   // 同一索引上出现第二个 evictor 的次数
    std::uint64_t invariant_violations = 0;        // check_invariants 失败导致操作被拒的次数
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
    std::uint64_t checkpoint_id = 0;   // 落盘检查点 id（B1 身份字段）
    std::uint64_t tokens_digest = 0;   // xxhash64(tokens[0,L) 字节)（B1 身份字段）
    std::string domain;
};

// 快照身份（B1）：加载时「文件 == 请求的检查点」的绑定依据。
//   - domain / model / templ 必须给（空 → InvalidArgument）；其余字段为 0 表示不比对
//     （跨进程冷启动无 checkpoint_id / position 时）。
//   - 比对项：checkpoint_id（非 0）、domain、model、templ、precision（当前常量占位，
//     随身份比对，N6：未来量化启用时即被校验）、position（非 0）、tokens_digest（非 0，
//     = xxhash64(prompt[0,L) 字节)，绑定前缀内容）。
//   - 任一不符 → 按损坏处理（丢弃文件 + 非 Ok + out 不打开 → 调用方从零重算）。
//   - 构造：从活检查点取用 snapshot_identity(checkpoint_id, &id)；按 prompt 反查用
//     make_snapshot_identity(fp, L, prompt, prompt_tokens)。
struct Qwen4expSnapshotIdentity {
    std::uint64_t checkpoint_id = 0;
    std::string domain;
    std::string model;
    std::string templ;
    std::uint64_t precision = 0;
    std::uint32_t position = 0;
    std::uint64_t tokens_digest = 0;
};

struct Qwen4expSnapshotLoadInfo {
    bool loaded = false;
    bool corrupt = false;         // 校验失败（魔数/版本/长度/双哈希/布局）或身份不符
    bool identity_mismatch = false;  // 身份不符（B1；同样按损坏丢弃）
    bool discarded = false;       // 损坏/身份不符文件已丢弃（删除）
    std::string reason;           // 失败原因
    std::uint64_t file_bytes = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t hash1 = 0;
    std::uint64_t hash2 = 0;
    std::uint32_t position = 0;
    std::uint64_t checkpoint_id = 0;
    std::uint64_t tokens_digest = 0;
    std::string domain;
};

// 快照内容哈希（与快照双哈希同算法；测试/诊断/调用方自算 tokens_digest 用）。
std::uint64_t qwen4exp_snapshot_hash_xxh64(const void* data, std::size_t len);
std::uint64_t qwen4exp_snapshot_hash_fnv1a64(const void* data, std::size_t len);

// 逐请求三态观测（J06 命中位置核对数据源）：open_session_with_prefix 的分类结果。
enum class Qwen4expRequestOutcome : std::uint8_t {
    ComputedNew = 0,          // 新算：未命中检查点（且不是曾被 J03 驱逐的前缀）→ 从零全量算
    ResumedFromCheckpoint = 1,// 命中检查点续起（seeded_tokens = L，省下 L 步 prefill）
    RecomputedAfterEviction = 2,  // 被驱后重算：未命中，但同域同 tokens 前缀的检查点曾被 J03 驱逐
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
    // 契约（N2）：检查点被驱逐（L1/L2/显式）后账本条目删除；此后对该 id 的 pin/unpin
    // 均为安全 no-op（幂等）。已续起会话不受影响（页 shared_ptr 保活、状态私有拷贝），
    // 但该检查点不再可命中——服务层不得依赖「会话 ↔ 检查点」双存。
    void pin_checkpoint(std::uint64_t checkpoint_id);
    void unpin_checkpoint(std::uint64_t checkpoint_id);
    void release_session_reference(std::uint64_t checkpoint_id) { unpin_checkpoint(checkpoint_id); }
    // 当前会话的检查点（第 2 级保护：驱逐活跃检查点时保留它；0 = 无）。
    // 语义（N3）：单值——只保护「最近一次 set 的那个」；多会话交替时调用方每次切换
    // 都要更新；未更新时 L2 可能驱逐真正活跃会话的检查点（数值仍安全：页保活 + 状态
    // 私有，只是该检查点不可再命中）。id 单调递增不复用，悬空 current 不会误保护新
    // 检查点。多会话 current 集合/代际归 J04b/J05 服务层定。
    void set_current_checkpoint(std::uint64_t checkpoint_id);
    std::uint64_t current_checkpoint() const;
    std::uint64_t pin_count(std::uint64_t checkpoint_id) const;
    // N4：单 evictor / 单写者契约的运行期自检。检查 ① 索引所有者（若 J03 开）是本对象；
    // ② 账本与索引检查点集合一致（无漏记/幽灵条目）；③ current 在账本内（或 0）；
    // ④ written_files 无重复。返回 false 时 why 给出原因。所有修改操作入口都先自检：
    // debug 构建断言失败（assert），release 构建拒绝本次操作（+invariant_violations）。
    bool check_invariants(std::string* why = nullptr) const;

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
        Qwen4expRequestOutcome outcome = Qwen4expRequestOutcome::ComputedNew;  // 三态（J06 观测）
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
    // 构造「请求的检查点」身份（B1）：按 prompt 反查 / 冷启动用 (fp, L, prompt[0,L))。
    // tokens_digest = xxhash64(prompt[0, L) 字节)（tokens_count 必须 ≥ position）。
    static Qwen4expSnapshotIdentity make_snapshot_identity(const Qwen4expPrefixFingerprint& fp,
                                                           std::uint32_t position,
                                                           const std::int32_t* tokens,
                                                           std::uint32_t tokens_count,
                                                           std::uint64_t checkpoint_id = 0);
    // 从活检查点取身份（id 不存在返回 false）。
    bool snapshot_identity(std::uint64_t checkpoint_id, Qwen4expSnapshotIdentity* out) const;
    // 只读探针（B1，按 prompt 反查接口预留）：校验文件完整性 + 文件名身份 + expected
    // 身份，不删文件、不分配会话。返回 true 表示可安全交给 load_snapshot(expected)；
    // 返回 false 时 info.reason 说明（**不丢弃文件**——反查枚举候选时不得因身份不符
    // 删掉别的检查点的快照；load_snapshot 才做丢弃兜底）。
    bool probe_snapshot(const std::string& path, const Qwen4expSnapshotIdentity* expected,
                        Qwen4expSnapshotLoadInfo* info = nullptr) const;
    // 加载：完整性校验（魔数/版本/长度/双哈希/布局）或身份绑定（文件名身份 + expected
    // 身份，B1）失败 → 丢弃文件（删除）+ 非 Ok（info.corrupt=true；身份不符时
    // info.identity_mismatch=true）；调用方按未命中从零全量 prefill 重算。成功 → out
    // 为恢复到位置 L 的新分页会话（页 + SSM/conv/PLE 两块 ping-pong 缓冲 + cur +
    // tokens_seen）。expected 建议始终传入（nullptr 时仅做文件名身份校验 + 完整性）。
    // 前置：QWEN4EXP_PAGED=1（分页会话布局；否则 InvalidArgument）；expected 给了则
    // domain/model/templ 必须非空。out 传入前须为未打开状态；失败时 out 保持未打开。
    HybridStatus load_snapshot(const Qwen4expPlan& plan, const std::string& path,
                               std::uint32_t max_ctx, Qwen4expSession& out,
                               Qwen4expSnapshotLoadInfo* info = nullptr,
                               const Qwen4expSnapshotIdentity* expected = nullptr,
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
