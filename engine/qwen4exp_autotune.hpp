// engine/qwen4exp_autotune.hpp —— K04 autotune：合并场景选择表（场景检测 → 配置决策）。
//
// 任务卡：docs/engine/tasks/K.md K04 行「合并场景选择表，覆盖冷启动、内存压力、版本变化
// 和温度；验收：验证不会选择不兼容计划，保留强制基线路径」。本模块是纯逻辑层（标准库
// + qwen4exp_tune 的开关命名/组合类型；无 Metal / 无运行时依赖），把 H07 候选表、J03
// 压力水位、J05 serve 并发、I07 草稿源选择器合成一张「场景 → 配置」总表 + 场景检测器。
//
// 一、四个场景维度（每个维度 2 档 → 16 个场景键，全表必须 16 个齐全，缺一拒载）
//   phase  cold | warm      冷启动：权重加载后尚未完成任何请求（cold）→ 已完成 ≥1 请求（warm）；
//                           冷启动档用保守 warmup 组合（不含 H04/H06），首个请求成功后重新评估
//   mem    low | high       内存压力：J03 水位口径 pool_live_bytes / quota_bytes；quota=0
//                           （未设 QWEN4EXP_J03_QUOTA_BYTES）→ 观测不到压力 → low；
//                           比例 ≥ thresholds.pressure_high_ratio（默认 0.70 = J03 第 1 级阈值）→ high
//   fp     match | mismatch 版本变化：spec_md5 + model + tune_table_md5 联合指纹；
//                           任一项不符 → mismatch → 强制基线（不看表项，全部优化关闭）
//   load   low | high       温度/环境：1 分钟 load average 观测；≥ thresholds.load_high → high
//                           （保守档）。不直接读温度传感器（不装系统组件），以 load 作环境代理
//
// 二、表结构（engine/qwen4exp_scenario_table.json）
//   { version, model, protocol, tune_table,
//     fingerprint: { spec_md5, model, tune_table_md5, device?, built_from?, max_ctx? },
//     thresholds: { pressure_high_ratio, load_high },
//     scenarios: [ { key: "phase=cold;mem=low;fp=match;load=low", profile, combo?,
//                    min_tokens?, serve?: {max_concurrent, max_queue},
//                    j03?: {evict, pressure}, draft_source?, reason } × 16 ] }
//   场景键 → 配置值：tune 9 开关组合（H07 的组合名）+ H06 阈值 + serve 并发/队列 +
//   J03 驱逐/压力策略 + 草稿源（off|lookup|mtp|dflash|adaptive；含源自身的 DRAFT_* 开关）。
//   配置字段可省略：省略 = 默认基线值（source=default）。
//
// 三、不兼容防护（两道）
//   1) 表加载静态校验：16 个场景键必须齐全且唯一；所有显式/默认组合必须满足卡层守卫
//      （见 autotuneRepairConfig：H06 需 H02 或 H05；H04+H05 必须同时有 H06 = H07 禁用
//      变慢组合；J03_PRESSURE 需 J03_EVICT）；任一违反 → 整表拒载并写 error。
//   2) 决策层收敛：显式 env 覆盖后若组合违反守卫（如显式关掉 H05 而表里 H06=1）→
//      强制收敛（H06→0 / H04→0 / J03_PRESSURE→0），被改写开关来源记 guard 并写入
//      repairs；决策输出永不含不兼容组合。
//
// 四、优先级（每个开关独立）
//   QWEN4EXP_FORCE_BASELINE=1  >  显式 env  >  场景表  >  默认基线
//   - 强制基线（FORCE_BASELINE=1）：绝对锚点（K06 fallback）——忽略表与显式 env，全部
//     优化关闭（9 开关全 0、MIN_TOKENS=0、J03 全关、SPEC/草稿源全关、serve 2/8 默认）；
//   - 联合指纹失配：不看表项，配置 = 默认基线（全部优化关闭），显式 env 仍可按开关覆盖；
//   - 显式 env：调用方传入的「已显式设定」的 env 快照（getenv 非空 + CLI 显式参数）；
//     显式开关的值按各卡既有语义归一（开关只认 "1"；非法值按未设处理，落回表值）。
//     显式 DRAFT_SOURCE 是复合设置：未被单独显式覆盖的 SPEC/DRAFT_*/ADAPTIVE 随它派生
//     （来源 explicit-derived，apply 时写入）；单独显式这些派生开关时以显式值为准。
//
// 五、默认零变化
//   QWEN4EXP_AUTOTUNE / QWEN4EXP_FORCE_BASELINE 未设时本模块不参与任何路径（serve 不读表、
//   不写 env、/health 不出现 autotune 字段）；FORCE_BASELINE=1 只影响各优化开关读取点。
//
// 六、可观测
//   autotuneDecisionJson(decision, seq)：场景键 + 选中配置 + 每个开关的来源（依据）+
//   指纹状态 + 收敛记录；autotuneDecisionBriefJson：历史摘要。serve 每次决策写 stderr
//   日志并把最新决策 + 历史放进 GET /health 的 "autotune" 字段（仅 AUTOTUNE=1 时出现）。
#ifndef ENGINE_QWEN4EXP_AUTOTUNE_HPP
#define ENGINE_QWEN4EXP_AUTOTUNE_HPP

#include "qwen4exp_tune.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// ---- env 名（外部读取点共用）----
inline constexpr const char* kAutotuneEnableEnv = "QWEN4EXP_AUTOTUNE";
inline constexpr const char* kAutotuneForceBaselineEnv = "QWEN4EXP_FORCE_BASELINE";
inline constexpr const char* kAutotuneTableEnv = "QWEN4EXP_SCENARIO_TABLE";
inline constexpr const char* kAutotuneTuneTableEnv = "QWEN4EXP_TUNE_TABLE";

inline constexpr int kAutotuneDimCount = 16;  // 2^4 场景键
inline constexpr const char* kAutotuneTableRelPath = "engine/qwen4exp_scenario_table.json";
inline constexpr const char* kAutotuneTuneTableRelPath = "engine/qwen4exp_tune_table.json";
inline constexpr int kAutotuneKnobCount = 20;

// 只认 "1"（与 QWEN4EXP_PROFILE / 各卡开关判定同形）；未设/其它值 → false。
bool autotuneEnvFlag(const char* name);
// QWEN4EXP_FORCE_BASELINE=1（全局强制基线，各优化开关读取点 + 本模块共用）。
bool forceBaselineFromEnv();

// ---- 场景维度 ----
enum class AutotunePhase : int { Cold = 0, Warm = 1 };
enum class AutotuneMemory : int { Low = 0, High = 1 };
enum class AutotuneFpState : int { Match = 0, Mismatch = 1 };
enum class AutotuneLoad : int { Low = 0, High = 1 };

const char* autotunePhaseName(AutotunePhase v);
const char* autotuneMemoryName(AutotuneMemory v);
const char* autotuneFingerprintName(AutotuneFpState v);
const char* autotuneLoadName(AutotuneLoad v);
bool autotunePhaseFromName(std::string_view s, AutotunePhase* out);
bool autotuneMemoryFromName(std::string_view s, AutotuneMemory* out);
bool autotuneFingerprintFromName(std::string_view s, AutotuneFpState* out);
bool autotuneLoadFromName(std::string_view s, AutotuneLoad* out);

struct AutotuneScenario {
    AutotunePhase phase = AutotunePhase::Cold;
    AutotuneMemory memory = AutotuneMemory::Low;
    AutotuneFpState fingerprint = AutotuneFpState::Match;
    AutotuneLoad load = AutotuneLoad::Low;
    // 0..15：phase*8 + memory*4 + fingerprint*2 + load（表项数组下标）。
    int index() const;
};
// 规范键串 "phase=cold;mem=low;fp=match;load=low"（顺序固定；解析只认规范写法）。
std::string autotuneScenarioKey(const AutotuneScenario& s);
bool autotuneScenarioFromKey(std::string_view key, AutotuneScenario* out);
AutotuneScenario autotuneScenarioAtIndex(int index);

// ---- 检测器 ----
struct AutotuneObservation {
    bool first_request_completed = false;  // false = 冷（权重加载后首个请求尚未完成）
    std::uint64_t pool_live_bytes = 0;     // J03 水位：池实占字节
    std::uint64_t quota_bytes = 0;         // QWEN4EXP_J03_QUOTA_BYTES；0 = 未设配额 → 低水位
    bool fingerprint_match = true;         // 联合指纹判定结果（autotuneCheckFingerprint）
    double load1 = 0.0;                    // 1 分钟 load average（温度/环境代理）
};
struct AutotuneThresholds {
    double pressure_high_ratio = 0.70;  // live/quota ≥ 该比例 → 高压（J03 L1 阈值同口径）
    double load_high = 6.0;             // load1 ≥ 该值 → 高负荷（保守档）
};
AutotuneScenario detectAutotuneScenario(const AutotuneObservation& obs,
                                        const AutotuneThresholds& th = {});

// ---- 配置值 ----
// 字段可缺省（has_* = false）：决策时缺省字段取默认基线值并记 source=default。
struct AutotuneConfig {
    bool has_combo = false;
    TuneCombo combo{};  // 9 开关 0/1（零初始化 = 全关）
    bool has_min_tokens = false;
    std::uint32_t min_tokens = 8;
    bool has_serve = false;
    std::uint32_t max_concurrent = 2;
    std::uint32_t max_queue = 8;
    bool has_j03 = false;
    bool j03_evict = false;
    bool j03_pressure = false;
    bool has_draft = false;
    std::string draft_source = "off";  // off | lookup | mtp | dflash | adaptive
};

// 默认基线配置（主现状）：9 开关全关、MIN_TOKENS=0、serve 2/8、J03 全关、草稿源 off。
AutotuneConfig autotuneBaselineConfig();
bool autotuneDraftSourceValid(std::string_view s);

// 不兼容收敛：把违反卡层守卫的字段强制收敛并返回每条修复（空 = 输入合法）。
//   R1 H06_GROUP=1 需要 H02_PACK=1 或 H05_BATCH=1            → H06=0
//   R2 H04_SIMDGROUP=1 + H05_BATCH=1 且 H06_GROUP=0            → H04=0
//      （H07 禁用变慢组合：H04 分支先于 H05 合批，MoE 退回逐 slot 同步）
//   R3 J03_PRESSURE=1 需要 J03_EVICT=1                         → pressure=false
struct AutotuneRepair {
    std::string rule;    // "R1" / "R2" / "R3"
    std::string detail;  // 人读说明
};
std::vector<AutotuneRepair> autotuneRepairConfig(AutotuneConfig* cfg);

// ---- 联合指纹（spec / 模型 / tune 表）----
struct AutotuneFingerprint {
    std::string specMd5;       // spec.json 原文 MD5（32 位小写十六进制）
    std::string model;         // model_label（如 Qwen4-35B-A3B-Q4_K_M）
    std::string tuneTableMd5;  // H07 候选表 qwen4exp_tune_table.json 文件 MD5
    std::string device;        // 记录用（不参与判定）
    std::string builtFrom;     // 记录用
    std::string maxCtx;        // 记录用
};
struct AutotuneActualFingerprint {
    std::string specMd5;
    std::string model;
    std::string tuneTableMd5;
};
struct AutotuneFingerprintCheck {
    bool match = true;
    std::vector<std::string> mismatched;  // 不符/缺失的字段名（spec_md5 / model / tune_table_md5）
};
// 三项联合：expected 非空 且 与 actual 逐字符相等 → 该字段 match；否则记入 mismatched。
AutotuneFingerprintCheck autotuneCheckFingerprint(const AutotuneFingerprint& expected,
                                                  const AutotuneActualFingerprint& actual);
bool autotuneIsMd5Hex(std::string_view s);

// ---- 表 ----
struct AutotuneEntry {
    AutotuneScenario scenario;
    std::string profile;  // 档位名（如 cold_warmup / aggressive / conservative / pressure / baseline）
    AutotuneConfig config;
    std::string reason;   // 选择依据（进决策记录）
};
struct AutotuneTable {
    int version = 1;
    std::string model;
    std::string protocol;
    std::string tuneTable;  // 引用 H07 候选表路径（记录用；指纹取 tune_table_md5）
    AutotuneFingerprint fingerprint;
    AutotuneThresholds thresholds;
    std::array<AutotuneEntry, kAutotuneDimCount> entries{};
};
// 严格解析：未知字段/未知开关名/非法值/重复键/缺场景/重复场景/守卫违反/指纹不全 → 拒收
// （out 保持不变），error 写明原因。
bool parseAutotuneTable(const std::string& json, AutotuneTable& out, std::string* error);
bool loadAutotuneTable(const std::string& path, AutotuneTable& out, std::string* error);
std::string autotuneTableToJson(const AutotuneTable& table);
bool saveAutotuneTable(const std::string& path, const AutotuneTable& table, std::string* error);

// ---- 决策 ----
enum class AutotuneSource : std::uint8_t {
    Explicit = 0,       // 显式 env（或 CLI 显式参数）
    Table = 1,          // 场景表项
    Default = 2,        // 表项省略 → 默认基线值
    ForcedBaseline = 3, // QWEN4EXP_FORCE_BASELINE=1 或联合指纹失配 → 强制基线
    Guard = 4,          // 守卫收敛改写（见 repairs：显式 env 与表合并后违反卡层约束）
    ExplicitDerived = 5, // 显式 DRAFT_SOURCE 的派生开关（SPEC/DRAFT_*/ADAPTIVE 随显示草稿源；仍会被 apply 写入）
};
const char* autotuneSourceName(AutotuneSource s);

struct AutotuneKnobValue {
    std::string env;    // 完整 env 名
    std::string value;  // 生效值（组合开关 "0"/"1"；数值为十进制；草稿源 "off"/...）
    AutotuneSource source = AutotuneSource::Default;
};
struct AutotuneDecision {
    bool force_baseline = false;  // true = FORCE_BASELINE=1（绝对锚点）
    AutotuneScenario scenario;
    std::string scenario_key;
    std::string profile;
    std::string reason;
    AutotuneFingerprintCheck fingerprint;
    AutotuneConfig config;  // 最终生效配置（已收敛；has_* 全部置 true）
    std::vector<AutotuneRepair> repairs;
    std::vector<AutotuneKnobValue> knobs;  // 固定 kAutotuneKnobCount 项，顺序见 autotuneKnobEnv

    // 查询某 env 的生效值与来源（不存在 → value 空、source Default）。
    std::string valueOf(std::string_view env) const;
    AutotuneSource sourceOf(std::string_view env) const;
};

// 第 i 个可写 env 名（0..kAutotuneKnobCount-1）：
//   0..8  9 个 tune 开关（H02_PACK…H06_GROUP）
//   9     QWEN4EXP_H06_MIN_TOKENS
//   10/11 QWEN4EXP_SERVE_MAX_CONCURRENT / QWEN4EXP_SERVE_MAX_QUEUE
//   12/13 QWEN4EXP_J03_EVICT / QWEN4EXP_J03_PRESSURE
//   14    QWEN4EXP_SPEC
//   15    QWEN4EXP_DRAFT_SOURCE
//   16/17/18 QWEN4EXP_DRAFT_LOOKUP / _MTP / _DFLASH
//   19    QWEN4EXP_ADAPTIVE
const char* autotuneKnobEnv(int i);

// 决策：检测场景 → 选表项（或强制基线/指纹失配基线）→ 逐开关合并显式 env → 守卫收敛。
// explicit_env：键 = 完整 env 名；只放「调用方确认已显式设定」的项（getenv 非空或 CLI 显式参数）。
// 约束：force_baseline=true 时忽略 explicit_env；指纹失配时表项不参与，显式 env 仍生效。
AutotuneDecision autotuneDecide(const AutotuneTable& table,
                                const AutotuneActualFingerprint& actual,
                                const AutotuneObservation& obs,
                                const std::map<std::string, std::string>& explicit_env,
                                bool force_baseline);

// 把决策写进进程环境：只写 source != Explicit 的开关（显式 env 原样保留）；写 9 开关
// 全量 "1"/"0" + MIN_TOKENS + serve + J03 + 草稿源（off 时 SPEC=0/ADAPTIVE=0/DRAFT_*=0）。
// 注意：H03 开关在 engine 进程内缓存，调用后需由调用方复位（h03_set_switch(-1)）。
bool autotuneApplyEnv(const AutotuneDecision& d, std::string* error = nullptr);

// 观测记录 JSON（/health 与 stderr 日志用；值全部转义）。
// 决策：{seq, force_baseline, scenario:{key,phase,memory,fingerprint,load},
//        profile, reason, fingerprint:{status,mismatched}, selected:{combo, combo_all_off,
//        min_tokens, serve:{max_concurrent,max_queue}, j03:{evict,pressure},
//        draft_source, spec, adaptive}, sources:{env: source 名...}, repairs:[...]}
std::string autotuneDecisionJson(const AutotuneDecision& d, std::uint64_t seq = 0);
// 历史摘要：{seq, scenario, profile, combo, reason}
std::string autotuneDecisionBriefJson(const AutotuneDecision& d, std::uint64_t seq = 0);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_AUTOTUNE_HPP
