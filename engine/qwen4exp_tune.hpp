// engine/qwen4exp_tune.hpp —— H07 tune：分尺寸候选表（编排层）。
//
// 权威设计：docs/engine/design/H-engine.md v2 §4.1 开关矩阵 / §4.2 回退语义 /
// §5.1 分尺寸决策表 / §7；任务卡 docs/engine/tasks/H.md H07 行。
//
// 本模块只做「编排」：按尺寸（decode T=1 / prefill T=5 / T=64 / T=256，H01 场景口径）
// 读候选表 → 把该档的开关组合写进环境变量（各卡开关语义一行不改，仍是各自调用点
// 现读 env；H03 的进程内缓存在 CLI 每次跑之前用既有 h03_set_switch(-1) 复位）→
// 生成后把前 16 步 token 序列与基线（全关 = G10 路径）对拍，失配则整档降级全关重跑。
//
// 候选表文件（仓库内数据文件 engine/qwen4exp_tune_table.json）：
//   - version / model / protocol
//   - fingerprint: {spec_md5, model, device, built_from}（N8：模型/环境指纹；
//     `--tune` 加载时比对 spec_md5，不符 → stderr 警告 + 强制全关（G10 路径）；
//     表里不记 spec_md5 时不做指纹校验）
//   - sizes: 4 个档位键 decode_t1 / prefill_t5 / prefill_t64 / prefill_t256；
//     每档 {tokens, label, combo:{开关名:0|1}, min_tokens, note}
//   - banned: 禁用清单 [{name, reason}]（变慢/无收益组合，数字依据）
//   - holdout: 留出集提示词 [{id, size, lang, domain, text, max_tokens}]
//
// 逐项可关闭（表项级 override，env）：
//   QWEN4EXP_TUNE_OFF=<开关名,开关名,...>   把表里这些项强制关
//   QWEN4EXP_TUNE_ON=<开关名,...>           把表里这些项强制开（bisect 单开用）
//   QWEN4EXP_TUNE_ALL_OFF=1                 整表全关（G10 路径）
//   QWEN4EXP_TUNE_SIZE=<档位键>             覆盖尺寸档位选择
// 开关名：H02_PACK / H03_FUSE_HC / H03_FUSE_GATE / H03_FUSE_RESNORM /
//         H03_FUSE_ROPE_CACHE / H03_FUSE_OUTARGMAX / H04_SIMDGROUP / H05_BATCH / H06_GROUP
//
// 失配切回 G10（设计 §4.2 的 H07 收口口径）：组合下生成的 token 序列与基线（全关）
// 前 kTuneCheckSteps=16 步逐 id 比较；任一位置不同（或长度提前结束）即判失配 →
// 自动降级为全关（G10 路径）重新生成并采用其结果（runTunedWithFallback）。
//
// 本文件只依赖标准库（无 Metal / 无其它 engine 模块），便于纯 CPU 自测。
#ifndef ENGINE_QWEN4EXP_TUNE_HPP
#define ENGINE_QWEN4EXP_TUNE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

inline constexpr int kTuneSwitchCount = 9;
inline constexpr int kTuneSizeCount = 4;
inline constexpr std::size_t kTuneCheckSteps = 16;

enum class TuneSwitch : int {
    H02Pack = 0,
    H03FuseHc = 1,
    H03FuseGate = 2,
    H03FuseResnorm = 3,
    H03FuseRopeCache = 4,
    H03FuseOutArgmax = 5,
    H04Simdgroup = 6,
    H05Batch = 7,
    H06Group = 8,
};

enum class TuneSize : int {
    DecodeT1 = 0,
    PrefillT5 = 1,
    PrefillT64 = 2,
    PrefillT256 = 3,
};

using TuneCombo = std::array<int, kTuneSwitchCount>;

// 开关名（"H05_BATCH" 等，表文件/override 用）与对应 env 名（"QWEN4EXP_H05_BATCH"）。
const char* tuneSwitchName(TuneSwitch sw);
const char* tuneSwitchEnv(TuneSwitch sw);
bool tuneSwitchFromName(std::string_view name, TuneSwitch* out);

// 档位键（"decode_t1" 等）与 tokens → 档位解析。
const char* tuneSizeKey(TuneSize size);
bool tuneSizeFromKey(std::string_view key, TuneSize* out);
// tokens（一次 append 的位置数 / prompt token 数）→ 档位：1 → decode_t1；
// 5/64/256 精确命中；其它按 log2 距离取最近档（平手取小档）。表只对 4 个标定尺寸
// 给出组合，未标定尺寸的解析结果如实记录在 tune report 里。
TuneSize tuneSizeForTokens(std::uint32_t tokens);
std::uint32_t tuneSizeTokens(TuneSize size);

TuneCombo tuneComboAllOff();
bool tuneComboIsAllOff(const TuneCombo& combo);
// "all-off" 或 "H02_PACK+H05_BATCH+H06_GROUP"（按枚举序，仅列开的项）。
std::string tuneComboName(const TuneCombo& combo);
// "H02_PACK=0,H03_FUSE_HC=1,..."（9 项全列，便于报告/证据）。
std::string tuneComboEnvString(const TuneCombo& combo);

struct TuneEntry {
    bool present = false;
    std::uint32_t tokens = 0;      // 该档位口径的 T（decode_t1=1 / prefill_t5=5 / ...）
    std::string label;             // 如 "recommended"
    TuneCombo combo{};             // 0/1（零初始化 = 全关）
    std::uint32_t minTokens = 8;   // H06 阈值（QWEN4EXP_H06_MIN_TOKENS；0 = 不设阈值）
    std::string note;
};

struct TuneHoldoutPrompt {
    std::string id;
    TuneSize size = TuneSize::DecodeT1;
    std::string lang;
    std::string domain;
    std::string text;
    std::uint32_t maxTokens = 1;
};

struct TuneBanned {
    std::string name;
    std::string reason;
};

// N8：表头指纹（模型/环境变化时避免静默沿用旧推荐）。spec_md5 为空 = 不校验。
struct TuneFingerprint {
    std::string specMd5;    // 导出 spec.json（.runs/G01/qwen4-main.spec.json）的 MD5（小写十六进制）
    std::string model;
    std::string device;
    std::string builtFrom;
    std::string maxCtx;
};

struct TuneTable {
    int version = 1;
    std::string model;
    std::string protocol;
    TuneFingerprint fingerprint;
    std::array<TuneEntry, kTuneSizeCount> entries{};
    std::vector<TuneHoldoutPrompt> holdout;
    std::vector<TuneBanned> banned;
};

// 文件 MD5（小写十六进制 32 字符）；打不开/读失败返回 false 并写 error。
bool tuneFileMd5(const std::string& path, std::string* hexOut, std::string* error);
// 指纹校验：表未记 spec_md5 → 不校验（true）；记了 → 必须与 actualSpecMd5 逐字符相等。
bool tuneFingerprintMatches(const TuneTable& table, const std::string& actualSpecMd5);

// 加载/保存候选表。解析严格：未知开关名、combo 值非 0/1、未知档位键、缺 tokens、
// 非整数版本、fingerprint 字段非字符串等一律拒收并写 error（out 保持不变）。
bool parseTuneTable(const std::string& json, TuneTable& out, std::string* error);
bool loadTuneTable(const std::string& path, TuneTable& out, std::string* error);
std::string tuneTableToJson(const TuneTable& table);
bool saveTuneTable(const std::string& path, const TuneTable& table, std::string* error);

// 表项级 override（从 env 解析；只在 --tune 路径使用）。
struct TuneOverride {
    bool allOff = false;
    TuneCombo forceOff{};   // 1 = 强制关
    TuneCombo forceOn{};    // 1 = 强制开
    bool hasSize = false;
    TuneSize size = TuneSize::DecodeT1;
};

bool parseTuneOverrideEnv(TuneOverride* out, std::string* error);
bool parseTuneOverrideText(const std::string& off, const std::string& on,
                           const std::string& allOff, const std::string& sizeKey,
                           TuneOverride* out, std::string* error);
// 生效组合 = 表项 combo → ALL_OFF（清零）→ forceOff → forceOn；minTokens 取自表项。
TuneCombo tuneEffectiveCombo(const TuneEntry& entry, const TuneOverride& ov,
                             std::uint32_t* minTokens);

// 把组合写进进程环境（9 个开关全部显式 "1"/"0"，表/组合是权威，覆盖调用方旧值）；
// 同时写 QWEN4EXP_H06_MIN_TOKENS=<minTokens>。
void tuneApplyCombo(const TuneCombo& combo, std::uint32_t minTokens);
// 全关 = G10 路径（9 个开关 "0"，MIN_TOKENS "0"）。
void tuneApplyAllOff();

// 前 16 步 token 逐 id 对拍。compared = min(kTuneCheckSteps, max(len_a, len_b))；
// 任一位置不同或一侧提前结束 → 失配（firstDiff = 首个不一致/缺失位置）。两侧都空 → 失配。
// 返回 true 表示一致。
bool tuneCompareTokens(const std::vector<std::int32_t>& tuned,
                       const std::vector<std::int32_t>& baseline,
                       std::size_t* compared = nullptr, std::int64_t* firstDiff = nullptr);

struct TuneRunOutcome {
    std::vector<std::int32_t> tokens;   // 最终采用的 token 序列
    bool fallback = false;              // 失配 → 已降级全关（G10 路径）
    bool fromBaselineRun = false;       // 结果直接来自先跑的全关基线（无 ref 且失配）
    std::size_t compared = 0;           // 实际对拍步数
    std::int64_t firstDiff = -1;        // 首个不一致步（-1 = 无 / 未对拍）
    std::string detail;                 // "match" / "all-off" / "mismatch at step k: ..." 等
};

// 编排执行：runFn(combo, minTokens, &tokens, &error) 跑一次生成（由调用方注入：
// CLI 用真实 engine 生成，自测用故障注入）。
//   - baselineRef 非空（外部基线 ref）：先跑组合；前 16 步与 ref 一致 → 采用；
//     失配 → 写全关 env 再跑一次（G10），采用全关结果，fallback=true。
//   - baselineRef 为空：先跑全关基线得 ref，再跑组合对拍；失配 → 采用已得的全关结果。
//   - 组合本身全关：只跑一次全关，不做对拍（compared=0）。
// runFn 失败时 *ok=false 并写 error（不再重试）。
TuneRunOutcome runTunedWithFallback(const std::function<bool(const TuneCombo& combo,
                                                             std::uint32_t minTokens,
                                                             std::vector<std::int32_t>* tokens,
                                                             std::string* error)>& runFn,
                                    const TuneCombo& combo, std::uint32_t minTokens,
                                    const std::vector<std::int32_t>& baselineRef,
                                    bool* ok, std::string* error);

// 读基线 token 文件：每行 {"step":k,"token":id}（out.jsonl 同格式，忽略 usage 行）或
// 纯整数一行一个。失败返回 false 并写 error。
bool loadTuneRefTokens(const std::string& path, std::vector<std::int32_t>* out,
                       std::string* error);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_TUNE_HPP
