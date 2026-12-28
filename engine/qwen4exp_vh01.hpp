// engine/qwen4exp_vh01.hpp —— VH01：超内存装载门的存储带宽自测与读线程数 / 单双缓冲
// 默认值决策、装载前预检顺序证据、超内存证据记录。
//
// 依据（v2/tasks/VH.md VH01 + v2/architecture.md §9.4 / §12–§13、§13 真机验证表
// :371「真机验证的型号与『超过物理内存』的阈值 本设计不预设，由用户定」、
// v2/local.md L-VH01「先测本机单/多线程存储，按实测和预算选线程、单双缓冲、波容量和
// 并发；只读核不重计的权重净字节严格大于物理内存且满足用户阈值，预检通过才装载」）：
//   - 件1：先测本机单/多线程存储顺序读带宽，据实测定读取线程数默认值与单双缓冲
//     默认值。测量是纯文件顺序读计时（std::thread + std::chrono 读合成临时文件），
//     不是性能/压测框架、不跑真推理、不碰 GPU。
//   - 件3：把「型号 / 权重净字节 / 物理内存 / 阈值 / 是否超出」落成可查结构，供装载
//     路径记录证据；阈值真机由用户启动再定（本结构留位、不预设、不猜值）。
//
// 职责边界（写界）：本模块只立可核对的只读结构 + 纯逻辑决策 + 测量原语。不建槽位池
// （VE01）、不做预算公式 L 的反算（VC03/VG01）、不改 overmem_precheck_load（VC04 只调用）、
// 不改任何加载/数值路径。默认全内存路径（off）逐位不变：所有函数都是纯逻辑/只读，无
// 全局副作用、无 env 门、无状态。
#ifndef ENGINE_QWEN4EXP_VH01_HPP
#define ENGINE_QWEN4EXP_VH01_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace engine {

// ---------------------------------------------------------------------------
// 件1 · 存储带宽自测（纯顺序读计时；单例由调用方限 ≤30s，批 ≤120s）
// ---------------------------------------------------------------------------

// 一次顺序读测量的条件与结果（可查结构）。
struct VH01BandwidthSample {
    int threads = 1;              // 并发读线程数（≥1）
    std::uint64_t total_bytes = 0;  // 参与测量的文件总字节（多线程时被均分）
    double seconds = 0.0;         // 墙钟耗时（秒）
    double mib_per_s = 0.0;       // 聚合吞吐 = total_bytes / seconds（MiB/s）
    bool ok = false;              // false = 测量失败（无有效数据）
};

// 单线程顺序读吞吐（MiB/s）：把 file_bytes 个字节顺序读一遍计时。file_bytes==0 或读失败
// 返回 0（不抛）。纯计时，不做缓存预热以外的假设。
double vh01MeasureSingleThreadReadMiBPerS(const std::string& path, std::uint64_t file_bytes);

// N 线程顺序读吞吐（MiB/s）：把文件按线程数均分成 N 段，各线程并行顺序读自己那段，聚合
// 吞吐 = 文件总字节 / 墙钟。threads<=1 时等价单线程读。纯计时。
double vh01MeasureMultiThreadReadMiBPerS(const std::string& path, std::uint64_t file_bytes, int threads);

// 一组测量（单线程 + 指定的多线程档）。threads 为空时默认 {2,4,8}。任一档失败该档
// ok=false、其余照测（不因单档失败整组失败）。file_bytes 由调用方给定（合成临时文件）。
std::vector<VH01BandwidthSample> vh01MeasureBandwidth(const std::string& path, std::uint64_t file_bytes,
                                                      const std::vector<int>& threads = {});

// ---------------------------------------------------------------------------
// 件1 · 读线程数 / 单双缓冲 默认值决策（据几何，供装载路径采用）
// ---------------------------------------------------------------------------

// 分波单双缓冲的几何前置（architecture.md §9.4）：N≥2·top-k 才可双缓冲（C=⌊N/2⌋，
// 本波算、读下一波）；否则单缓冲（C=N）。N = 槽位数（= n_expert_used，VE01 池口径）。
struct VH01BufferDecision {
    int slot_count = 0;        // N（槽位数）
    int top_k = 0;             // top-k（n_expert_used）
    bool double_buffer = false;  // 是否可双缓冲
    int wave_capacity = 0;     // 波容量 C（双缓冲=⌊N/2⌋，单缓冲=N）
};

// 据几何定单双缓冲与波容量（architecture.md §9.4 逐字）。N、top_k 非正 → 保守单缓冲、
// 波容量取 N（防御性，不猜默认）。
VH01BufferDecision vh01DecideBuffering(int slot_count, int top_k);

// 读取线程数默认值：据单/多线程实测吞吐给推荐值。threads<=1 或没有档快过单线程（无并行
// 收益）→ 1（单线程，避免并发掉带宽，architecture.md §13 注记：并发时带宽可能下降）；
// 否则取吞吐最高的档。samples 为空 → 1。纯逻辑，可核对。
int vh01ChooseReadThreads(const std::vector<VH01BandwidthSample>& samples);

// 一次性的装载门默认决策（可查结构，供后续装载路径采用，不另造机制）。
struct VH01LoadDefaults {
    int read_threads = 1;                 // 读取线程数默认值（据实测）
    VH01BufferDecision buffering;         // 单双缓冲 + 波容量默认（据几何）
    std::vector<VH01BandwidthSample> samples;  // 支撑 read_threads 的实测数据
};

// 据实测带宽样本 + 几何算出装载门默认决策（read_threads 取样本最优档、buffering 取几何）。
VH01LoadDefaults vh01DecideLoadDefaults(const std::vector<VH01BandwidthSample>& samples,
                                        int slot_count, int top_k);

// ---------------------------------------------------------------------------
// 件3 · 超内存证据记录（型号 / 权重净字节 / 物理内存 / 阈值 / 是否超出）
// ---------------------------------------------------------------------------

// 物理内存（字节）：sysctl hw.memsize（本机实测口径；137,438,953,472 = 128GiB/137GB）。
// 取不到返回 0（调用方据此标注「物理内存未知」，不猜）。
std::uint64_t vh01PhysicalMemoryBytes();

// 超内存证据（装载门记录用）。threshold_bytes<=0 = 阈值未定（真机由用户启动再定，
// 本结构留位、不预设、不猜值）；exceeds 仅在 threshold_bytes>0 时有判定意义。
struct VH01OvermemEvidence {
    std::string model;               // 型号（plan 元数据 model_label）
    std::uint64_t weight_bytes = 0;  // 权重净字节（total_weight_bytes，只读核不重计）
    std::uint64_t physical_bytes = 0;  // 物理内存字节（vh01PhysicalMemoryBytes）
    std::uint64_t threshold_bytes = 0;  // 用户阈值（字节）；<=0 = 未定（启动再定）
    bool exceeds = false;            // weight_bytes > threshold_bytes（仅阈值>0 判定）
};

// 组装证据（纯逻辑）：exceeds = threshold_bytes>0 && weight_bytes>threshold_bytes。型号、
// 字节、物理内存由调用方填入（serve 侧从 plan 元数据与 total_weight_bytes 取，物理内存
// 从 vh01PhysicalMemoryBytes 取）。阈值留启动再定位。
VH01OvermemEvidence vh01MakeOvermemEvidence(const std::string& model, std::uint64_t weight_bytes,
                                            std::uint64_t physical_bytes,
                                            std::uint64_t threshold_bytes);

// 一行可核对的证据串（装载门日志用）：型号 / 权重字节 / 物理内存 / 阈值 / 是否超出。
// 阈值未定（<=0）时阈值位显示「(启动时定)」，exceeds 位显示「n/a」。
std::string vh01FormatOvermemEvidence(const VH01OvermemEvidence& ev);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_VH01_HPP
