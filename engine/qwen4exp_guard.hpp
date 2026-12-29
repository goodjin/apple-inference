// engine/qwen4exp_guard.hpp —— VG01：统一预算守卫（总预留 / 压力动作 / 失效采样）。
//
// 权威依据：ws-va02/vg01/guard.py + trace.py（已 ACCEPTED 的 Python 候选，逐位
// 对照，不作运行时依赖）；v2/architecture.md §2.1/§6.1/§11/§14；v2/tasks/VG.md
// VG01；join 计划 B2h。本文件只落「守卫编排 + 不变式断言 + 分项/压力记录」，绝不
// 另造限额 / 分项 / 在途 / 终态机制：
//   - 限额 L 复用 VB02 口径 L = min(M_avail − H, B_cap)（engine::guardComputeLimit，
//     与 qwen4exp_overmem / 计划口径同公式，不重造）；
//   - 分项口径复用 VC03 PlanBytes（w_fix/s_state/t_peak/r_inflight/per_expert_bytes）
//     与 VD01.03 槽位四量（content/load/pins/inflight，可驱逐判据）；本模块只读
//     引用调用方给的字节，不另记一份字节账；
//   - 会话准入复用 VG02 会话表口径（共享常驻只计一次 + Σ 私有 ≤ L）；守卫在其上
//     做压力动作编排，不另写会话准入；
//   - 在途/终态复用 VD01.02 语义（取消不写 finished、迟到完成粘住、在途只标记不清零）。
//
// 三件核心职责（VG.md VG01）：
//   1. 总预留可核：五分项 W_fix/S_state/T_peak/R_inflight/P_slot 之和 = 总预留；与
//      限额 L 严格 ≤（多一字节即拒）。L 算不出（缺采样/缺 H/缺 B_cap）即拒，绝不
//      把缺采样当 0 放行。
//   2. 压力动作：超限按「去无引用副本→缩批→暂停接收→仍不足终止」次序升级；每步只
//      做该步该做的——去无引用副本只交还无引用临时缓冲（不杀其他进程）；缩批只缩
//      预填块/波容量/合批大小；暂停接收只停新准入（已在途不动、不强收）；仍不足才
//      终止会话并报错（不静默降级、不切回全内存）。
//   3. 失效采样一致：按可观察口径采样（分项计数/在途/占用/驱逐），核「采样计数 =
//      实际登记数」无漂移；采样器只读引用分项追踪器，不另记一份字节账。
//
// 纯逻辑边界：只用十进制字节（std::uint64_t / std::int64_t 大整数由调用方保证），
// 不读时钟、不联网、不跑推理、不加载模型、不杀进程、不用全局随机、不提交。数值
// 路径若无法证明与原路径一致即停，不实现。
#ifndef ENGINE_QWEN4EXP_GUARD_HPP
#define ENGINE_QWEN4EXP_GUARD_HPP

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// 前向声明（守卫只返回 HybridStatus 作裁决，不依赖其定义——避免把 qwen4exp.hpp
// 拉进守卫头，保持守卫是独立纯逻辑模块）。真实定义在 qwen4exp.hpp。
struct HybridStatus;

// ---------------------------------------------------------------------------
// 限额 L 单一来源（VB02 口径：L = min(M_avail − H, B_cap)；缺采样/缺 H/缺 B_cap
// 即拒，绝不默认 0）。守卫只调用本函数取 L，不重算公式。
// ---------------------------------------------------------------------------

// 预算失败码（与 ws-va02/vb02 BudgetFailureCode 同义、独立成码，便于报告按守卫
// 语义引用）。只取守卫实际用到的子集（与 Python compute_limit 返回码对齐）。
enum class GuardBudgetCode {
    Ok = 0,
    SnapshotMemoryUnavailable,  // memory_available=false：缺内存采样
    MAvailMissing,             // m_avail 缺失
    MAvailNotFinite,           // m_avail 非有限（bool/inf/nan/字符串/非整数）
    MAvailNegative,            // m_avail < 0
    HeadroomMissing,           // H 缺失
    HeadroomNotFinite,         // H 非有限
    HeadroomNegative,          // H < 0
    HeadroomExceedsAvailable,  // H > M_avail
    BcapMissing,               // B_cap 缺失
    BcapNotFinite,             // B_cap 非有限
    BcapNegative,              // B_cap < 0
    LimitLessThanHeadroom,     // M_avail − H < 0（兜底）
    LimitNegative,             // L < 0
};

// 限额结果：limit 为 0 且 code!=Ok 即「算不出」（守卫不得放行）。
struct GuardLimit {
    std::uint64_t limit = 0;
    GuardBudgetCode code = GuardBudgetCode::Ok;
    bool available() const { return code == GuardBudgetCode::Ok; }
};

// 计算限额 L = min(M_avail − H, B_cap)（VB02 口径，纯函数）。任一输入非法即返
// 对应失败码、available()=false。m_avail/h/b_cap 用十进制字节（有符号入参，负数
// 即非法）；memory_available=false 即缺内存采样。
GuardLimit guardComputeLimit(long long m_avail, long long h_bytes, long long b_cap_bytes,
                             bool memory_available = true);

// 预算守卫开关（env QWEN4EXP_GUARD，默认 0 = 关 = 现路径逐位不变）。语义与
// qwen4exp_scheduler_enabled 同口径：未设/空/"0"/"false"/"off" → 关；"1"/"true"/"on"
// → 开；其它非法值 → ok=false（调用方以 invalidArg 拒收，不静默）。开态下 submit
// 在准入侧调用统一预算守卫核「并发总预留 ≤ 限额 L」（architecture.md §2.1/§11）。
HybridStatus guardEnabledFromEnv(bool* out, std::string_view task = "j04.scheduler");

// ---------------------------------------------------------------------------
// 五分项标签与快照（architecture.md §6.1 表）
// ---------------------------------------------------------------------------

// 五分项（顺序与 architecture.md §6.1 表一致，便于逐项核对）。
enum class GuardCategory {
    WFix,       // 常驻不可换出（权重 + 索引 + 读取线程栈等）
    SState,     // 会话状态（KV 页 / 递归索引 / 采样历史）
    TPeak,      // 临时区峰值（激活与中间量最大批）
    RInflight,  // 在途读取（同步按需读阶段临时缓冲）
    PSlot,      // 槽位池 = N × Σ_l b_l
};

constexpr int kGuardCategoryCount = 5;

// 分项取值（五分项；total = 五项之和 = 总预留）。分项缺失/非法由调用方在构造前
// 核过（GuardBreakdown 只装有限非负整数）。
struct GuardBreakdown {
    std::uint64_t w_fix = 0;
    std::uint64_t s_state = 0;
    std::uint64_t t_peak = 0;
    std::uint64_t r_inflight = 0;
    std::uint64_t p_slot = 0;

    // 总预留 = 五分项之和（architecture.md §6.1）。
    std::uint64_t total() const {
        return w_fix + s_state + t_peak + r_inflight + p_slot;
    }

    // 对限额 L 的缺额分项（每分项 max(需求 − L, 0)；对齐 VC03 缺额口径）。返回
    // 按 W_FIX/S_STATE/T_PEAK/R_INFLIGHT/P_SLOT 顺序的缺额向量（调用方方便核对）。
    std::vector<std::uint64_t> shortfallToLimit(long long limit_bytes) const;

    void shortfallTo(long long limit_bytes, std::uint64_t out[kGuardCategoryCount]) const;
};

// ---------------------------------------------------------------------------
// 压力动作（architecture.md §11）：超限按「去无引用副本→缩批→暂停接收→终止」处理
// ---------------------------------------------------------------------------

// 压力动作类型（次序固定，不可调换）。
enum class GuardPressureKind {
    EvictNoref,   // 去无引用副本：交还无引用临时缓冲、作废未开始预取（不杀进程）
    ShrinkBatch,  // 缩批：缩小预填块 / 波容量 / 合批大小（不杀进程）
    PauseAdmit,   // 暂停接收：停新准入（已在途不动、不强收）
    Terminate,    // 仍不足：结束会话并报错（不静默降级、不切回全内存）
};

// 压力动作次序（architecture.md §11 固定次序，不可调换）。
extern const GuardPressureKind kGuardPressureOrder[4];

// 一条压力动作记录（可逐位核对：做了哪步、释放/缩了多少、之后是否够）。
struct GuardPressureAction {
    GuardPressureKind kind = GuardPressureKind::EvictNoref;
    int seq = 0;                     // 动作序号（从 1 起，按次序）
    std::uint64_t freed_bytes = 0;  // 本步释放的字节（去无引用副本交还的）
    std::uint64_t shrunk_bytes = 0; // 本步缩出的字节（缩批缩小的）
    std::uint64_t after_total = 0;  // 本步之后的总预留（核对是否降到 ≤ L）
    bool sufficient_after = false;  // 本步之后是否够（总预留 ≤ L）
    std::string detail;             // 本步做了什么（不复制原始私有负载）
};

// 一次压力处理的动作序列（按固定次序逐步升级，可逐位核对）。
class GuardPressureTrace {
public:
    void add(const GuardPressureAction& a) { actions_.push_back(a); }

    int count() const { return static_cast<int>(actions_.size()); }

    // 动作类型序列（按登记顺序）。
    std::vector<GuardPressureKind> kinds() const;

    // 累计释放字节（去无引用副本交还的）。
    std::uint64_t freedTotal() const;

    // 累计缩出字节（缩批缩小的）。
    std::uint64_t shrunkTotal() const;

    // 是否升级到终止动作（architecture.md §11「仍不行则结束会话并报错」）。
    bool escalatedToTerminate() const;

    // 最后一次动作后是否够（总预留 ≤ L）。
    bool finalSufficient() const;

    // 核动作次序严格按固定次序（不跳步、不回头）。
    bool isMonotonicOrder() const;

    const std::vector<GuardPressureAction>& actions() const { return actions_; }

private:
    std::vector<GuardPressureAction> actions_;
};

// ---------------------------------------------------------------------------
// 分项追踪器：守卫判定过程里分项快照的可核对登记（失效采样用）
// ---------------------------------------------------------------------------

class GuardBreakdownTracker {
public:
    // 登记一个分项快照，返回其序号（从 1 起）。
    int snapshot(const GuardBreakdown& b);

    // 登记的快照数（采样计数的期望值）。
    int count() const { return static_cast<int>(snapshots_.size()); }

    // 重置/缩短登记（清空已登记快照；模拟 tracker 被重置/缩短，供失效采样
    // 收缩边界核对）。
    void reset() { snapshots_.clear(); }

    // 最近一个快照（无则全 0 分项）。
    GuardBreakdown latest() const;

    // 某分项的取值序列（按登记顺序；供失效采样逐点核对）。
    std::vector<std::uint64_t> categorySeries(GuardCategory c) const;

    const std::vector<GuardBreakdown>& snapshots() const { return snapshots_; }

private:
    std::vector<GuardBreakdown> snapshots_;
};

// ---------------------------------------------------------------------------
// 守卫失败码 / 阶段标签（VG guard 专属；与 VB02/VC03/VD01.02/VG02/VG03 同风格，
// 独立成码不复用其码值——守卫是「编排 + 断言」层，码值便于报告按守卫语义引用）
// ---------------------------------------------------------------------------

enum class GuardCode {
    // ---- 准入：总预留可核 ----
    Ok = 0,                        // 守卫通过（总预留 ≤ L）
    LimitUnavailable,              // 限额 L 算不出（缺采样/缺 H/缺 B_cap）
    BreakdownIncomplete,           // 分项缺失/非法（缺 W_fix 等）
    OverBudget,                    // 总预留 > L（多一字节即拒）
    OverBudgetTerminated,          // 升级到终止仍未降到 ≤ L（超支不继续）

    // ---- 压力动作 ----
    PressureEvicted,               // 去无引用副本后降到 ≤ L
    PressureShrunk,                // 缩批后降到 ≤ L
    PressurePaused,                // 暂停接收后降到 ≤ L
    PressureTerminated,            // 仍不足，终止会话并报错

    // ---- 失效采样 ----
    SampleDrift,                   // 采样计数与登记漂移（失效）
    SampleInflightDrift,           // 在途采样与槽位在途漂移

    // ---- 拒绝无未确认输出 ----
    UnconfirmedOutput,             // 守卫拒绝却仍产了未确认输出
};

// 阶段标签（诊断用）。
enum class GuardStage {
    Admit,    // 准入（总预留可核）
    Pressure, // 压力动作（次序升级）
    Sample,   // 失效采样（计数一致）
};

const char* toString(GuardCode c);       // 稳定字符串值（供日志/报告按码引用）
const char* toString(GuardStage s);
const char* toString(GuardBudgetCode c);
const char* toString(GuardPressureKind k);

// ---------------------------------------------------------------------------
// 守卫裁决：一次守卫判定的可观察结果
// ---------------------------------------------------------------------------

struct GuardDecision {
    GuardCode code = GuardCode::Ok;
    std::string stage;                          // "admit" / "pressure" / "sample"
    std::uint64_t total = 0;                    // 总预留（五分项之和）
    bool has_limit = false;                     // 限额 L 是否可得（缺则 false）
    std::uint64_t limit_bytes = 0;              // 限额 L（缺则 0，见 has_limit）
    bool has_breakdown = false;                 // 是否带分项快照
    GuardBreakdown breakdown;                   // 分项快照
    bool has_pressure = false;                  // 是否带压力动作序列（pressure 阶段才有）
    GuardPressureTrace pressure;                // 压力动作序列
    std::string detail;                         // 人读原因（不复制原始负载）

    // 守卫是否通过（Ok 或某压力动作后降到 ≤ L）。
    bool ok() const;

    // 是否升级到终止（超支不继续）。
    bool terminated() const;
};

// ---------------------------------------------------------------------------
// 统一预算守卫：总预留可核 + 压力动作次序 + 拒绝无未确认输出（纯逻辑）
// ---------------------------------------------------------------------------

class MemoryGuard {
public:
    // 以系统快照与策略参数构造守卫（L 复用 guardComputeLimit，不重算）。
    MemoryGuard(long long m_avail, long long h_bytes, long long b_cap_bytes,
               bool memory_available = true);

    // 限额 L（委托 guardComputeLimit）。
    GuardLimit limit() const { return limit_; }
    bool limitUnavailable() const { return !limit_.available(); }

    // 分项装配（只读引用调用方给的字节；本方法只做有限性校验）。任一分项非法
    // （非有限非负整数）即返 false（调用方转 BreakdownIncomplete 拒绝，绝不静默
    // 放行）。out 五分项按 W_FIX/S_STATE/T_PEAK/R_INFLIGHT/P_SLOT 顺序填。
    bool breakdown(std::uint64_t w_fix, std::uint64_t s_state, std::uint64_t t_peak,
                   std::uint64_t r_inflight, std::uint64_t p_slot, GuardBreakdown* out) const;

    // 从分项装配（显式给 p_slot，或 p_slot = n_value × per_expert 由调用方核对）。
    // per_expert<=0 或 n_value<0 或 p_slot != n_value×per_expert 即返 false（防漂移）。
    bool breakdownFromPlan(std::uint64_t w_fix, std::uint64_t s_state, std::uint64_t t_peak,
                           std::uint64_t r_inflight, std::uint64_t per_expert,
                           std::uint64_t n_value, std::uint64_t slot_pool_bytes,
                           GuardBreakdown* out) const;

    // 准入核：总预留 ≤ L 才放行（多一字节即拒）。拒绝无未确认输出：本方法只返
    // GuardDecision（裁决），不产任何输出对象。登记分项快照到追踪器（供失效采样）。
    GuardDecision admit(const GuardBreakdown& breakdown);

    // 压力动作核：总预留 > L 时按固定次序逐步升级。每步只做该步该做的；升级到
    // 终止仍未降到 ≤ L 即 OverBudgetTerminated（超支不继续）。evict_fn/shrink_fn
    // 可选回调返回本步实际释放/缩出字节（默认用 evictable/shrinkable_bytes）。守卫
    // 只记账，真去驱/缩批由调用方据其机制做（本模块不另造驱逐/缩批机制）。
    GuardDecision pressureCheck(const GuardBreakdown& breakdown,
                                std::uint64_t evictable_bytes = 0,
                                std::uint64_t shrinkable_bytes = 0,
                                const std::function<std::uint64_t()>& evict_fn = nullptr,
                                const std::function<std::uint64_t()>& shrink_fn = nullptr);

    // 终止标志（核对用）。终止后新准入/压力判定一律拒绝（超支不继续）。
    bool terminated() const { return terminated_; }

    // 暂停标志（核对用）。暂停接收后新准入被拒。
    bool admitPaused() const { return admit_paused_; }

    // 恢复接收（压力解除后调用；守卫只记账，不另做）。
    void resumeAdmit() { admit_paused_ = false; }

    // 埋点（qwen4exp_profile）：admit/pressureCheck 的公开入口在返回前记一笔。
    GuardDecision admitImpl(const GuardBreakdown& breakdown);
    GuardDecision pressureCheckImpl(const GuardBreakdown& breakdown,
                                    std::uint64_t evictable_bytes,
                                    std::uint64_t shrinkable_bytes,
                                    const std::function<std::uint64_t()>& evict_fn,
                                    const std::function<std::uint64_t()>& shrink_fn);

    // 分项追踪器（失效采样只读引用其登记，不另记一份字节账）。
    GuardBreakdownTracker& tracker() { return tracker_; }
    const GuardBreakdownTracker& tracker() const { return tracker_; }

private:
    GuardLimit limit_;
    GuardBreakdownTracker tracker_;
    bool admit_paused_ = false;  // 暂停接收标志（PauseAdmit 后置位）
    bool terminated_ = false;     // 终止标志（升级到 Terminate 后置位；超支不继续）
};

// ---------------------------------------------------------------------------
// 槽位池统计快照（VD01.03 口径：在途/占用只读引用，不另记）
// ---------------------------------------------------------------------------

// 槽位池统计（只读引用 VD01.03 VESlotStats 子集；本采样器只读引用，不另记一份账）。
struct GuardSlotStats {
    std::uint64_t slot_count = 0;
    std::uint64_t live_slots = 0;    // 占用（pin>0）或在途的槽位
    std::uint64_t live_bytes = 0;
    std::uint64_t idle_slots = 0;
    std::uint64_t idle_bytes = 0;
    std::uint64_t inflight_slots = 0;
    std::uint64_t inflight_bytes = 0;
    std::uint64_t alloc_count = 0;
    std::uint64_t free_count = 0;
    std::uint64_t reuse_hits = 0;
    std::uint64_t evict_count = 0;
    std::uint64_t pin_slots = 0;
    std::uint64_t pinned_bytes = 0;
};

// ---------------------------------------------------------------------------
// 失效采样：按可观察口径核「采样计数 = 实际登记数」无漂移（纯逻辑）
// ---------------------------------------------------------------------------

class FailureSampler {
public:
    explicit FailureSampler(GuardBreakdownTracker* tracker) : tracker_(tracker) {}

    // 采一笔分项快照：从追踪器读「当前登记数」记为采样，返回该笔。
    // 一笔采样记录：{snapshot_count, latest_total, tracker_count_at_sample}。
    bool sample(std::uint64_t* latest_total_out = nullptr);

    // 采一笔分项 + 槽位池统计（在途/占用只读引用 GuardSlotStats）。
    bool sampleWithPool(const GuardSlotStats& stats,
                        std::uint64_t* latest_total_out = nullptr);

    // 核「采样计数 = 实际登记数」无漂移（只读引用 tracker，不另记一份字节账）。
    // 核对口径（单一来源）：每笔采样读到的登记数（snapshot_count）应等于该笔采样
    // 时刻的追踪器登记数（tracker_count_at_sample）；覆盖完整 = 追踪器当前登记数
    // 不得大于采样器见过的最大登记数（有登记从未被采样即漂移）。登记顺序无关
    // （先登记后采样是真实形态），不把「采样笔数 == 登记笔数」当期望。
    bool checkCount(bool* ok_out, std::vector<std::string>* drift_out);

    // 核在途采样与槽位池在途一致（只读引用 GuardSlotStats，不另记）。任一笔采样
    // 记的 inflight_slots 与当前 stats 不同即漂移。
    bool checkInflight(const GuardSlotStats& stats, bool* ok_out,
                       std::vector<std::string>* drift_out);

    // 已发现的漂移（失效清单）。
    std::vector<std::string> drift() const { return drift_; }

    // 覆写失效清单（聚合口径用：合并 count+inflight 漂移后写回，使 drift() 与聚合 ok 一致）。
    void setDrift(const std::vector<std::string>& d) { drift_ = d; }

    // 已采笔数。
    int sampleCount() const { return static_cast<int>(samples_.size()); }

    bool hasDrift() const { return !drift_.empty(); }

    // 测试/反例注入用：把第 index 笔采样的 snapshot_count 篡改成给定值（模拟「采样器
    // 另记一份、与 tracker 不同步」的失效模式，对照 Python
    // test_defect_separate_ledger_caught_by_check 的 sampler._samples[0]
    // ["snapshot_count"]=99）。仅供缺陷可判别性反例测试调用，不在生产路径使用。
    void tamperSampleSnapshotCount(std::size_t index, std::uint64_t snapshot_count) {
        if (index < samples_.size()) samples_[index].snapshot_count = snapshot_count;
    }

private:
    struct Sample {
        std::uint64_t snapshot_count = 0;        // 采样器读到的登记数（= 采样时刻 tracker.count）
        std::uint64_t latest_total = 0;          // 最近快照总预留
        std::uint64_t tracker_count_at_sample = 0;  // 采样时刻的追踪器登记数
        bool has_inflight = false;
        std::uint64_t inflight_slots = 0;
    };

    GuardBreakdownTracker* tracker_;
    std::vector<Sample> samples_;
    std::vector<std::string> drift_;
};

// ---------------------------------------------------------------------------
// 模块级便捷核查函数（VG01「云端验证」逐条入口；各函数驱动一个守卫/采样器并
// 返回 ok + 人读 detail，与 VG02/VG03/VF04 的 check_* 同口径，便于测试与报告
// 按条调用）。
// ---------------------------------------------------------------------------

// 准入核（委托 MemoryGuard::admit）。detail 含稳定码值与总预留/限额。
bool guardAdmit(MemoryGuard& guard, const GuardBreakdown& b, bool* ok_out,
                std::string* detail_out);

// 压力动作核（委托 MemoryGuard::pressureCheck）。detail 含稳定码值与动作次序。
bool guardPressureCheck(MemoryGuard& guard, const GuardBreakdown& b,
                        std::uint64_t evictable_bytes, std::uint64_t shrinkable_bytes,
                        bool* ok_out, std::string* detail_out);

// 失效采样核对（委托 FailureSampler::checkCount）。detail 含笔数与是否漂移。
bool guardSampleCheck(FailureSampler& sampler, bool* ok_out, std::string* detail_out);

// 失效采样核对（聚合口径，N1 修复配套）：同时调 checkCount + checkInflight，ok=两者
// 皆无漂移、drift 合并两者。pool_stats 给在途槽位口径（只读引用）；无在途采样笔时
// checkInflight 自然无漂移。供 serve 全入口失效采样接线用（一次核对覆盖计数与在途）。
bool guardSampleCheck(FailureSampler& sampler, const GuardSlotStats& pool_stats, bool* ok_out,
                      std::string* detail_out);

// ---------------------------------------------------------------------------
// VC03 §6.1 槽位预算纯函数（N 求解 + 边界拒绝；不接准入、不读系统状态）
// ---------------------------------------------------------------------------
//
// 公式（v2/architecture.md §6.1）：
//   N = ⌊(L − W_fix − S_state − T_peak − R_inflight) / Σ_l b_l⌋
// 边界规则（§6.1 可行性 + §3.3 末段）：
//   - N < 0 按 0 处理并走拒绝分支（本函数对「负剩余」给 NegativeResidual 码）；
//   - N < top-k：拒绝（BelowTopK），带最小预算 B_min 与五分项缺额分项
//     （B_min = W_fix + S_state + T_peak + R_inflight + top-k × Σ_l b_l）；
//   - 剩余容量足以驻留全部对齐的路由专家（residual ≥ 全部专家对齐后总字节）：
//     报错「不需要超内存」（NotNeeded），不静默改跑全内存；
//   - 缺字段 / 字段非法（负值、per_expert<=0、top_k<=0、无路由专家）/
//     乘加溢出（中间量或 B_min 超出 int64 可表示范围）：确定性拒绝。
// 分项口径复用 GuardBreakdown：B_min 的五分项装进 GuardBreakdown（p_slot =
// top-k × Σ_l b_l），缺额分项直接调 GuardBreakdown::shortfallToLimit，不另造
// 分项算法。纯函数：不读系统状态、不分配资源、不接准入（接入留给后续棒）。
// ---------------------------------------------------------------------------

// 槽位预算失败码（稳定字符串值见 toString）。
enum class GuardSlotBudgetCode {
    Ok = 0,            // N ≥ top-k 且未覆盖全部专家：准入可行
    BelowTopK,         // N < top-k：拒绝，带 B_min 与缺额分项
    NegativeResidual,  // L < W_fix+S_state+T_peak+R_inflight（负剩余）：拒绝
    NotNeeded,         // 剩余足以驻留全部对齐路由专家：报错「不需要超内存」
    MissingField,      // 缺字段（has_* = false）
    InvalidField,      // 字段非法（负值 / per_expert<=0 / top_k<=0 / 无路由专家）
    Overflow,          // 乘加溢出（fixed / top_k×Σ_l b_l / B_min 超出 int64）
};

const char* toString(GuardSlotBudgetCode c);

// 纯预算函数输入。每个字段带 has_* 存在标志（缺字段即确定性拒绝，绝不默认 0
// 放行）；数值用有符号十进制字节，负值即非法。
struct GuardSlotBudgetInput {
    bool has_limit = false;
    std::int64_t limit_bytes = 0;                   // L（限额）
    bool has_w_fix = false;
    std::int64_t w_fix = 0;                         // W_fix
    bool has_s_state = false;
    std::int64_t s_state = 0;                       // S_state
    bool has_t_peak = false;
    std::int64_t t_peak = 0;                        // T_peak
    bool has_r_inflight = false;
    std::int64_t r_inflight = 0;                    // R_inflight
    bool has_per_expert_bytes = false;
    std::int64_t per_expert_bytes = 0;              // Σ_l b_l（每层一个专家各段字节和）
    bool has_top_k = false;
    std::int64_t top_k = 0;                         // top-k
    bool has_total_aligned_experts_bytes = false;
    std::int64_t total_aligned_experts_bytes = 0;   // 全部专家对齐后总字节
};

// 纯预算函数结果。code=Ok 时 n 为求解出的槽位数；非 Ok 时 n 仍按公式给出
// （负剩余按 0），便于报告逐项核对。
struct GuardSlotBudgetResult {
    GuardSlotBudgetCode code = GuardSlotBudgetCode::Ok;
    std::uint64_t n = 0;                  // N（负剩余时为 0）
    std::uint64_t fixed_bytes = 0;        // W_fix + S_state + T_peak + R_inflight
    std::uint64_t residual_bytes = 0;     // L − fixed（负剩余时为 0）
    bool has_min_breakdown = false;       // B_min 五分项是否可得（输入合法且未溢出）
    GuardBreakdown min_breakdown;         // B_min 五分项（p_slot = top-k × Σ_l b_l）
    std::uint64_t b_min = 0;              // B_min = fixed + top-k × Σ_l b_l
    std::vector<std::uint64_t> shortfall; // 对 L 的缺额分项（GuardBreakdown::shortfallToLimit）
    std::string detail;                   // 人读原因（含稳定码值）
};

// §6.1 纯预算函数：输入 L 与五分项口径，输出 N 或确定性拒绝码。纯函数，不读
// 系统状态、不分配资源、不接准入。
GuardSlotBudgetResult guardSolveSlotBudget(const GuardSlotBudgetInput& in);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_GUARD_HPP
