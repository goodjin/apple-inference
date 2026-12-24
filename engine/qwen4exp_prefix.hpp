// engine/qwen4exp_prefix.hpp —— J02 prefix：同域最长精确前缀匹配 + 混合状态检查点。
//
// 权威设计：docs/engine/design/J-engine.md v2 §3（§3.1 key 与守卫、§3.2 匹配结构与
// 查找、§3.3 混合状态检查点 + B3 前置门、§3.4 异租户/变模板/哈希冲突、§3.5 验收
// 口径）。任务卡：docs/engine/tasks/J.md J02 —— 同域最长精确前缀匹配及混合状态
// 检查点；验收：相同前缀少计算；异租户、变模板、哈希冲突均不复用。
//
// 结构（本模块只做「索引 + 混合检查点登记/查找/续起」，不碰会话状态推进内核）：
//
//   Qwen4expPrefixIndex —— 进程内前缀目录。
//     * 按隔离域 domain 分区（map<domain, Domain>）：跨域检索不可能（异租户硬隔离）。
//     * 域内按 (model, templ, precision) 指纹分树——任一指纹不同 → 无树可查，
//       不复用（变模板/变模型）。precision 当前是常量占位（本会话 f32 单一精度，
//       不参与实际区分；仅当未来引入 KV 量化才激活），见设计 §3.1 N3。
//     * 每棵树 = 64 token 块 trie：节点 = 一块 64 token（存 token 原文），边键 =
//       块哈希链值（prev 块哈希 → 本块哈希，64 bit）。节点最多挂 1 个检查点。
//       同一 (哈希值, token 原文) 复用同一节点；同哈希不同 token 原文 = 哈希冲突，
//       在桶里作为兄弟节点并存（哈希只做粗筛，逐 token 精确比对做最终裁决）。
//     * 查找（最长精确前缀）：从根逐 64 token 块按块哈希下行，桶内**逐 token
//       精确比对**；哈希命中但 token 不符 → 哈希冲突：不进入该子树、不误命中
//       （至多回退到此前已精确匹配的检查点）。命中点 L 必为 64 的倍数，且
//       L ≤ 待查 token 数。
//
//   混合状态检查点（Qwen4expPrefixIndex::register_checkpoint 捕获）：
//     * KV/indexer：会话页表项 shared_ptr 拷贝（引用 +1，不拷贝页内容；只读共享）；
//     * SSM state / SSM conv / PLE conv 历史：L 点活跃态快照（一块 BufferPool
//       缓冲；内容 = I01 branch(Ssm+Conv) 同款，~63 MiB @ 主模型）；
//     * position = L、tokens_seen[0, L)（截断点；可从前缀 token 重推，同时保存）。
//     * 捕获要求：分页会话（QWEN4EXP_PAGED=1，J01 页机制）、无活动 txn 分支、
//       position == L == tokens_seen.size()、L 为 64 的正整数倍。
//
//   命中续起（qwen4exp_prefix_open_session）：
//     命中 L → 新会话 open 后套用检查点：页表改为共享 L 段页（refs +1，不拷贝）+
//     SSM/conv/PLE 快照拷入会话 ping-pong 两块缓冲（与 I01 discard 同不变式：两块
//     都等于快照，cur = 检查点 cur）+ position/tokens_seen = L；调用方从 L 继续
//     append 剩余 token（省下 L 步前向）。命中点之后本会话的写经 J01 COW 只影响
//     私有页，共享前缀段只读。会话 fast-path 的「续起后数值」= 与从头算推进逐位
//     一致（前置验证门 B3 用真模型两独立会话同前缀 L 点全状态逐位对拍确认，见
//     tests/engine/qwen4exp_prefix_test.cpp 的 real_prefix_b3_*）。
//
// 开关（默认关 = 现路径零变化）：
//   QWEN4EXP_PREFIX=0/false/off（默认）或 1/true/on；其他值 → InvalidArgument。
//   关：lookup 返回 Disabled；qwen4exp_prefix_open_session 退化为普通
//       open_qwen4exp_session（不查索引、不续起，seeded_tokens=0）；
//       register_checkpoint 拒收（InvalidArgument）。现路径（open/append/fork/
//       txn/pages）一行未改，默认关零变化。
//   开：全部能力生效；命中续起要求分页会话（QWEN4EXP_PAGED=1），非分页会话命中 →
//       InvalidArgument（不静默退化为全量算）。与 J01 env 同理：应在进程启动
//       （首次 open/调用前）设定。
//
// 隐私红线：检查点只在同域内共享；索引按 domain 分区，跨域检索不可能。
// 检查点内存（v2 B4）：Qwen4expPrefixLimits 给全局/每域检查点数上限，超限注册返回
//   CapacityExceeded（= 本次不登记、非错误；调用方照常全量算，等价未命中）；无引用
//   回收与节点驱逐留给 J03（在本模块的 register/remove/clear 登记接口上挂接——本卡
//   只做登记接口，不自动驱逐）。注意：上限只约束「检查点数」，不约束 trie 节点数
//   ——节点数随登记过的不同前缀块数增长（被拒收的登记不建节点，见 B2 原子性）。
//
// 生命周期契约（同 J01 N4）：BufferPool 必须比索引及其全部检查点活得久；索引析构
//   时释放全部检查点快照缓冲、并归还检查点持有的页引用（refs 减、归零由
//   ~Qwen4expPage 归还池）。与 J01 会话同口径：先销毁索引/释放全部会话，再销毁池。
//   单写者：索引、检查点捕获/续起非线程安全（与 J04 并发模型对齐由调用方串行化）。
#ifndef ENGINE_QWEN4EXP_PREFIX_HPP
#define ENGINE_QWEN4EXP_PREFIX_HPP

#include "qwen4exp.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// 块粒度：检查点位置 L 与 trie 边都是 64 token 块（设计 §3.2）。
inline constexpr std::uint32_t kQwen4expPrefixBlockTokens = 64;

// 前缀 key 的指纹部分（设计 §3.1）：隔离域 + 模型指纹 + 模板指纹 + 精度指纹。
// 任一不同 → 不复用（不同分区/不同树，lookup 返回 domain_miss/fingerprint_miss）。
//
// 调用方契约（N1，硬性前置——模块只做等值匹配 + 非空/长度校验，不解释内容；
// 本契约由服务层/J06 落实并自检）：
//   1) `domain`：隔离域 = 租户/服务实例标识。**不同租户必须给不同的 domain**；
//      同一租户内不同请求共用同一 domain。domain 是索引分区键（跨域查找不可能）。
//   2) `model`：模型指纹，必须覆盖所有会改变数值的模型侧要素——ModelSpec 架构
//      （层数/层型/hparams：n_embd、head_dim、n_head、n_head_kv、indexer 维度、
//      SSM v_heads/head_dim、PLE 维度等）+ 权重张量表哈希（tensor 名/shape/dtype
//      与权重分片内容指纹，含量化类型）。换了模型、权重、量化类型都必须不同。
//   3) `templ`：模板指纹，必须覆盖所有会改变输入 token 序列或位置语义的要素——
//      prompt 模板（chatml/角色标记/系统提示拼接规则）+ tokenizer（词表/合并规则
//      与版本）+ BOS/EOS 规则（是否加、加什么、位置）+ PLE n-gram 配置（kernel/
//      ngram/dilation）——以及会改变状态数值的精度相关配置：KV/indexer 的
//      dtype/precision（当前 f32 单一精度，未来 KV 量化必须纳入，见 precision）。
//      模板、tokenizer 配置、BOS/EOS 规则、PLE n-gram 配置、KV dtype 任一变化 →
//      templ 必须不同；任一项拿不准时宁可多并入一个版本串，不得漏。
//   4) `precision`：精度指纹。当前 f32 单一精度下为**常量占位**（不参与实际区分，
//      设计 §3.1 N3）；一旦引入 KV/indexer 量化或其他数值精度档，必须把精度档
//      编码进该字段（或并入 templ），跨精度绝不复用。
//   5) 各字段必须是稳定、确定性的字符串（同配置每次调用相同；不得含 NUL；UTF-8
//      或 ASCII；非空；长度 ≤ kQwen4expPrefixFingerprintMaxBytes）。register 对
//      domain/model/templ 三项做「非空 + 长度上限 + 无 NUL」校验，违反 → InvalidArgument；
//      lookup 不校验（不存在的分区/树自然返回 domain_miss/fingerprint_miss）。
//   6) 上述任一要素遗漏都会让两棵本应分开的树合并而静默复用错误状态；因此 J06
//      命中核对的「指纹 -> 树」对照用例必须覆盖每类要素各变一位 → fingerprint_miss。
struct Qwen4expPrefixFingerprint {
    std::string domain;           // 隔离域（租户/服务实例 ID）——硬隔离，索引按域分区
    std::string model;            // 模型指纹（ModelSpec 架构 + tensor 表哈希）
    std::string templ;            // 模板指纹（tokenizer 模板 + BOS/EOS + PLE n-gram 配置哈希）
    std::uint64_t precision = 0;  // 精度指纹：常量占位（当前 f32 单一精度，不参与区分）
};
// 指纹字符串字段（domain/model/templ）各自的字节长度上限（register 校验；N1）。
inline constexpr std::size_t kQwen4expPrefixFingerprintMaxBytes = 256;

// 块哈希函数：prev = 前缀上一块的块哈希（首块为 0），tokens/count = 本块 64 token；
// 返回 64 bit 块哈希链值。默认实现 qwen4exp_prefix_default_hash（FNV-1a 64 + 雪崩
// 终结）。可注入（set_hash_function）用于冲突守卫构造用例/诊断；哈希只做粗筛，
// 正确性由逐 token 精确比对保证（冲突 → 不误命中）。
using Qwen4expPrefixHashFn = std::uint64_t (*)(std::uint64_t prev, const std::int32_t* tokens,
                                               std::uint32_t count, void* ctx);
std::uint64_t qwen4exp_prefix_default_hash(std::uint64_t prev, const std::int32_t* tokens,
                                           std::uint32_t count, void* ctx);

// 查找结论（守卫可观测）。
enum class Qwen4expPrefixOutcome : std::uint8_t {
    Disabled = 0,     // QWEN4EXP_PREFIX 关（或 env 值非法——见 lookup 注释）
    Hit,              // 命中检查点（同域 + 同指纹 + 逐 token 精确匹配到 L）
    DomainMiss,       // 该 domain 无索引分区（异租户）
    FingerprintMiss,  // 域存在但 (model, templ, precision) 无树（变模板/变模型）
    NoMatch,          // 首块即无候选（前缀不足 64 / 未登记过此前缀）
    NoCheckpoint,     // 有块精确匹配但沿途没有挂检查点（前缀长于已登记检查点）
    HashCollision,    // 块哈希桶命中但逐 token 不符（哈希冲突：不进入该子树，不误命中）
};
// 查找结果。命中时 hit=true、outcome=Hit、matched_tokens=L、checkpoint_id>0；
// blocks_matched = 逐 token 精确匹配的块数；blocks_hashed = 计算过的粗筛哈希数；
// hash_collisions = 粗筛命中但逐 token 不符的块数（即便最终在更短 L 命中也会计数）。
struct Qwen4expPrefixLookup {
    Qwen4expPrefixOutcome outcome = Qwen4expPrefixOutcome::Disabled;
    bool hit = false;
    std::uint32_t matched_tokens = 0;
    std::uint64_t checkpoint_id = 0;
    std::uint32_t blocks_matched = 0;
    std::uint32_t blocks_hashed = 0;
    std::uint32_t hash_collisions = 0;
};

// 检查点登记上限（v2 B4；驱逐留给 J03——本卡只在注册时按上限拒收）。
struct Qwen4expPrefixLimits {
    std::uint32_t max_checkpoints_total = 64;       // 索引全局存活检查点数上限
    std::uint32_t max_checkpoints_per_domain = 32;  // 单个隔离域的检查点数上限
};

// 索引观测量（测试/报告用；saved_token_steps 是「省下的前向步数」观测量，功能卡
// 不做计时结论）。
struct Qwen4expPrefixStats {
    std::uint64_t domains = 0;                  // 有索引分区的域数
    std::uint64_t fingerprint_trees = 0;        // 各域指纹树数之和
    std::uint64_t nodes = 0;                    // 块节点数（不含根）
    std::uint64_t checkpoints = 0;              // 当前存活检查点数
    std::uint64_t checkpoint_snapshot_bytes = 0;  // 全部检查点快照缓冲字节（池对齐后）
    std::uint64_t checkpoint_page_refs = 0;     // 检查点页表持有的页引用项数（每层每页 1 项）
    std::uint64_t checkpoint_page_bytes = 0;    // 检查点页表持有的页字节合计（J03 水位表入账：每检查点 63.09 MiB + 页引用）
    // 注：上限为「每域 + 全局」两级（索引按隔离域分区；单会话在同一位置只登记 1 个
    // 检查点，跨位置/跨会话登记统一计入域与全局上限）。无引用回收/节点驱逐留 J03。
    std::uint64_t lookups = 0;                  // 启用态 lookup 次数
    std::uint64_t hits = 0;
    std::uint64_t domain_misses = 0;
    std::uint64_t fingerprint_misses = 0;
    std::uint64_t hash_collision_misses = 0;    // 粗筛哈希桶命中但逐 token 不符的块次数（含回退到更短检查点的情形）
    std::uint64_t registrations = 0;            // 成功注册次数（含替换）
    std::uint64_t replaced = 0;                 // 替换已有检查点次数
    std::uint64_t removed = 0;                  // remove_checkpoint 移除次数
    std::uint64_t resumed_sessions = 0;         // 命中续起会话数
    std::uint64_t saved_token_steps = 0;        // 命中续起累计省下的前向步数（= Σ L）
};

// 命中续起会话的观测结果（由 qwen4exp_prefix_open_session 写出）。
// seeded_tokens 即「从检查点续起的 token 数 = L」：调用方只需从 L 起算剩余 token，
// 省下的 prefill 前向步数 = seeded_tokens（观测量；不再单列重复字段）。
struct Qwen4expPrefixOpenResult {
    Qwen4expPrefixLookup lookup;         // 查找结论（关闭态 outcome=Disabled；未命中带原因）
    std::uint32_t seeded_tokens = 0;     // 从检查点续起的 token 数（= L；未命中/关闭 0）
};

// ---------------------------------------------------------------------------
// J03 挂接点（eviction：目录节点生命周期 / 检查点只读视图 / 孤儿收缩）
// ---------------------------------------------------------------------------

// 检查点生命周期观察者（可选；默认全 nullptr = 零变化——J02 路径一行不变）。
// J03 evict 模块挂接它维护 LRU 账本与 pin 引用；直接调用本索引的 register /
// remove / clear / 命中续起时都会通知：
//   on_register(id, fp, position)：新检查点挂接成功（替换场景先 on_remove(old) 再 on_register(new)）；
//   on_remove(id)                ：检查点被移除（显式 remove / 替换 / J03 驱逐）；
//   on_clear()                   ：clear() 清空全部检查点（随后不再逐个 on_remove）；
//   on_resume(id)                ：命中续起成功（刷新 LRU 使用时刻）。
// 回调内不得再调用本索引的修改接口（单写者；只做账本更新）。
struct Qwen4expPrefixHooks {
    void* ctx = nullptr;
    void (*on_register)(void* ctx, std::uint64_t checkpoint_id,
                        const Qwen4expPrefixFingerprint& fp, std::uint32_t position) = nullptr;
    void (*on_remove)(void* ctx, std::uint64_t checkpoint_id) = nullptr;
    void (*on_clear)(void* ctx) = nullptr;
    void (*on_resume)(void* ctx, std::uint64_t checkpoint_id) = nullptr;
};

// 孤儿节点收缩结果（J03：没有任何检查点挂靠的深层节点收缩）。
struct Qwen4expPrefixShrinkStats {
    std::uint64_t nodes_before = 0;
    std::uint64_t nodes_after = 0;
    std::uint64_t nodes_removed = 0;   // 子树里没有任何检查点的块节点（由深到浅回收）
    std::uint64_t trees_removed = 0;   // 根下已无任何检查点的指纹树
    std::uint64_t domains_removed = 0; // 已无任何树的域分区
};

// 检查点全状态只读视图（J03 本地磁盘快照序列化用；指针在检查点存活且未被替换/
// 移除期间有效，单写者口径同索引）。
struct Qwen4expCheckpointView {
    std::uint64_t id = 0;
    Qwen4expPrefixFingerprint fp;
    std::uint32_t position = 0;
    std::uint32_t max_ctx = 0;
    std::uint32_t page_tokens = 0;
    std::size_t n_layer = 0;
    const std::vector<std::int32_t>* tokens = nullptr;  // tokens_seen[0, position)
    const std::vector<std::vector<Qwen4expPagePtr>>* kv_pages = nullptr;   // [n_layer][page]
    const std::vector<std::vector<Qwen4expPagePtr>>* idx_pages = nullptr;  // [n_layer][page]
    const void* snap_ptr = nullptr;        // SSM/conv/PLE 活跃态快照缓冲（snap_bytes）
    std::uint64_t snap_bytes = 0;          // 池实际分配字节（对齐后）
    std::uint64_t ssm_bytes = 0;           // 快照布局分段字节：SSM state 各层
    std::uint64_t conv_bytes = 0;          // SSM conv 各层
    std::uint64_t hist_bytes = 0;          // PLE hist 各层
    const std::vector<std::uint8_t>* ssm_state_cur = nullptr;
    const std::vector<std::uint8_t>* ssm_conv_cur = nullptr;
    const std::vector<std::uint8_t>* ple_hist_cur = nullptr;
    std::uint64_t page_refs = 0;           // 页引用项数
    std::uint64_t page_bytes = 0;          // 页字节合计
    std::uint64_t page_bytes_only_checkpoint = 0;  // 仅由本检查点持有（refs==1）的页字节——驱逐即归还池
};

// ---------------------------------------------------------------------------
// Qwen4expPrefixIndex：前缀目录 + 混合状态检查点
// ---------------------------------------------------------------------------

class Qwen4expPrefixIndex {
public:
    explicit Qwen4expPrefixIndex(rt::BufferPool& pool);
    ~Qwen4expPrefixIndex();
    Qwen4expPrefixIndex(const Qwen4expPrefixIndex&) = delete;
    Qwen4expPrefixIndex& operator=(const Qwen4expPrefixIndex&) = delete;

    void set_limits(const Qwen4expPrefixLimits& limits);
    Qwen4expPrefixLimits limits() const;
    // 注入块哈希函数（诊断/守卫构造用例）；fn==nullptr 恢复默认哈希。
    // 注意：只在同一哈希函数下登记与查找才保证命中；切换后旧节点仍在但边键不同。
    void set_hash_function(Qwen4expPrefixHashFn fn, void* ctx);

    // 登记混合状态检查点：以 session 当前状态（position = L，tokens_seen = [0, L)）
    // 在 fp 对应的树下登记 L 点检查点，返回 id（>0，out_id 必填）。同一前缀节点
    // 已有检查点时替换为新检查点（旧快照/页引用释放，replaced 计数 +1）。
    // 前置：QWEN4EXP_PREFIX 开；session 为分页会话且无活动 txn 分支；out_id 非空；
    // fp.domain / fp.model / fp.templ 非空、无 NUL、各 ≤ kQwen4expPrefixFingerprintMaxBytes
    // （参见 Qwen4expPrefixFingerprint 调用方契约）；position ∈ [64, max_ctx] 且为
    // 64 的倍数；tokens_seen.size() == position；会话状态缓冲布局与 plan 匹配。
    // 失败原子性（B2）：任一校验失败 / 上限拒收 / 快照分配失败都在创建任何 trie 结构
    // 之前返回——不建域、不建树、不建节点、不改任何计数（无孤儿节点），索引与池
    // 保持调用前状态；out_id 保持 0。
    // 超上限 → CapacityExceeded（语义：**本次不登记、非错误**——调用方照常全量算
    // 并继续，等价于未命中；J03 接管驱逐后再有机会登记）。分配失败 → RuntimeError。
    // 成功时检查点持有：页引用 +1（只读共享）、快照缓冲 1 块（SSM state + SSM conv
    // + PLE hist 活跃态）。
    HybridStatus register_checkpoint(const Qwen4expPlan& plan, const Qwen4expSession& session,
                                     const Qwen4expPrefixFingerprint& fp, std::uint64_t* out_id,
                                     std::string_view task = "j02.prefix");

    // 查找同域最长精确前缀（逐 token 精确比对决定命中；哈希只做粗筛）。
    // 返回 outcome/hit/matched_tokens/checkpoint_id 与粗筛计数。QWEN4EXP_PREFIX 关
    // 或 env 非法 → outcome=Disabled（不报错，不计入 lookups 统计）。
    // 计数口径（N6）：若在更短 L 命中后继续下行时更深块出现哈希冲突，结果仍为
    // Hit（matched_tokens=更短 L、outcome=Hit），但本次 hash_collisions 与
    // stats.hash_collision_misses 仍会 +1（冲突不一定等于未命中；观测命中安全度
    // 请同时看 outcome 与 hash_collisions/trees 的 blocks 总数）。
    Qwen4expPrefixLookup lookup(const Qwen4expPrefixFingerprint& fp,
                                const std::int32_t* prompt_ids, std::uint32_t prompt_tokens);

    // 移除检查点（登记接口；J03 回收会调用）：释放快照缓冲、归还页引用、清节点挂载。
    // 不存在的 id → removed=false 且返回 Ok（幂等）；id==0 → InvalidArgument。
    HybridStatus remove_checkpoint(std::uint64_t checkpoint_id, bool* removed = nullptr,
                                   std::string_view task = "j02.prefix");

    // 清空全部域/树/检查点（释放全部快照与页引用）。
    HybridStatus clear(std::string_view task = "j02.prefix");

    // 当前统计口径（见 Qwen4expPrefixStats）。
    void stats(Qwen4expPrefixStats* out) const;

    // 当前存活检查点数 / 某域存活检查点数。
    std::uint64_t checkpoint_count() const;
    std::uint64_t checkpoint_count(std::string_view domain) const;

    // ---- J03 挂接点（纯追加；默认不调用 = J02 路径零变化）----
    // 挂接/卸下检查点生命周期观察者（见 Qwen4expPrefixHooks）。默认全 nullptr。
    void set_hooks(const Qwen4expPrefixHooks& hooks);
    // 孤儿节点收缩：回收「子树里没有任何检查点挂靠」的块节点（由深到浅），并移除
    // 已无任何检查点的指纹树与域分区；返回计数（out 可空）。只动无检查点子树——
    // 仍挂有检查点的节点（含其祖先路径）一律保留。clear() 之外的回收路径由调用方
    // 决定何时收缩（J03 evict 在驱逐/移除后调用）。
    HybridStatus shrink_orphans(Qwen4expPrefixShrinkStats* out = nullptr,
                                std::string_view task = "j03.evict");
    // 检查点全状态只读视图（快照序列化用）；id 不存在返回 false（out 不修改）。
    bool checkpoint_view(std::uint64_t checkpoint_id, Qwen4expCheckpointView* out) const;
    // 当前存活检查点 id 列表（升序；J03 账本接管已有检查点用）。
    std::vector<std::uint64_t> checkpoint_ids() const;

private:
    struct Impl;
    // 续起：把检查点套用到新会话（仅供 qwen4exp_prefix_open_session 调用）。
    HybridStatus apply_checkpoint(const Qwen4expPlan& plan, std::uint64_t checkpoint_id,
                                  Qwen4expSession& session, std::string_view task);
    std::unique_ptr<Impl> impl_;
    friend HybridStatus qwen4exp_prefix_open_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                                     Qwen4expPrefixIndex& index,
                                                     const Qwen4expPrefixFingerprint& fp,
                                                     const std::int32_t* prompt_ids,
                                                     std::uint32_t prompt_tokens,
                                                     std::uint32_t max_ctx, Qwen4expSession& out,
                                                     Qwen4expPrefixOpenResult* result,
                                                     std::string_view task);
};

// 打开会话（J02 命中路径挂接：open + 检查点续起）：
//   - QWEN4EXP_PREFIX 关：等价于 open_qwen4exp_session（不查索引、不续起；
//     result.lookup.outcome=Disabled、seeded_tokens=0）。env 非法 → InvalidArgument。
//   - 开：用 prompt_ids[0, prompt_tokens) 查索引（最长精确前缀 L ≤ prompt_tokens）。
//     命中 L → open 会话（要求分页：QWEN4EXP_PAGED=1；否则释放后 InvalidArgument）
//     → 套用检查点（页表共享 L 段页 refs+1；SSM/conv/PLE 快照拷入两块 ping-pong
//     缓冲；position=L、tokens_seen=prompt_ids[0,L)）。调用方随后 append
//     prompt_ids[L, prompt_tokens) 等剩余 token。result 给出 lookup / seeded_tokens=L
//     （省下的 prefill 前向步数观测量 = seeded_tokens）。
//     未命中（异域/变模板/哈希冲突/无检查点）→ 普通 open（position=0，全量算），
//     result.lookup 给出未命中原因，seeded_tokens=0。
// 任一步失败：out 保持 released（不泄漏）。
HybridStatus qwen4exp_prefix_open_session(rt::BufferPool& pool, const Qwen4expPlan& plan,
                                          Qwen4expPrefixIndex& index,
                                          const Qwen4expPrefixFingerprint& fp,
                                          const std::int32_t* prompt_ids, std::uint32_t prompt_tokens,
                                          std::uint32_t max_ctx, Qwen4expSession& out,
                                          Qwen4expPrefixOpenResult* result = nullptr,
                                          std::string_view task = "j02.prefix");

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_PREFIX_HPP
