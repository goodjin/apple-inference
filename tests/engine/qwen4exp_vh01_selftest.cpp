// tests/engine/qwen4exp_vh01_selftest.cpp —— VH01 装载门轻测（存储带宽自测→读线程数/单双缓冲
// 默认值决策 + 装载前预检顺序证据 + 超内存证据记录）。
//
// 权威依据：v2/tasks/VH.md VH01「准备只读存储单/多线程与缓冲组合测试及超物理装载前检查；
// 云端只生成计划，用假数据验证拒绝分支」；v2/architecture.md §9.4（分波单双缓冲 N≥2·top-k）/
// §12–§13（真机先测本机单/多线程存储带宽，再定读取线程数与单双缓冲默认值；真机阈值本设计
// 不预设、由用户定）/ §13 真机验证表:371「真机验证的型号与『超过物理内存』的阈值 本设计不
// 预设，由用户定」；v2/local.md L-VH01。
//
// 覆盖（全部纯逻辑 + 只读存储顺序读计时；无真推理/GPU/压测/全量 ctest/整目录 pytest/长跑）：
//   A. 存储带宽自测（件1）：单线程与 N=2/4/8 顺序读合成临时文件，吞吐为正、多线程不慢到 0；
//      单例小临时文件、批 ≤120s（4 档 × ~10MiB 顺序读，秒级）。
//   B. 读线程数 / 单双缓冲默认值决策（件1）：据几何（N≥2·top-k 双缓冲）与实测样本选档；
//      无并行收益退单线程；样本空退 1；几何非法退单缓冲。
//   C. 装载前预检顺序证据（件2）：overmem_precheck_load 各拒绝分支（no_experts /
//      overmem_mode_missing / source_none / source_pack_refused / source_not_authorized）逐条
//      有证据；预检通过路径（authorized gguf_shard + 省略位置有审定来源）有证据；serve 装载
//      调用点在预检之后（源码顺序断言：预检块在 load_qwen4exp_weights 之前）。
//   D. 超内存证据记录（件3）：结构（型号/权重字节/物理内存/阈值/是否超出）+ v1 主模型示例
//      （30.63GiB）+ 本机 137GB 物理内存口径；阈值未定留位、exceeds=n/a；阈值已定按 > 判定。
//   E. off 默认路径逐位不变：证据与预检均为纯逻辑/只读，无 env 门、无全局副作用；预检默认
//      全内存路径不触发（parse 无 --overmem-* → is_overmem=false）。
//
// 退出码：0 全过、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "exit_codes.h"
#include "qwen4exp_overmem.hpp"
#include "qwen4exp_plan.hpp"
#include "qwen4exp_vh01.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using engine::OverMemParseResult;
using engine::OverMemPrecheckInput;
using engine::OverMemPrecheckResult;
using engine::OverMemRequest;
using engine::VH01BandwidthSample;
using engine::VH01BufferDecision;
using engine::VH01LoadDefaults;
using engine::VH01OvermemEvidence;
using engine::vh01ChooseReadThreads;
using engine::vh01DecideBuffering;
using engine::vh01DecideLoadDefaults;
using engine::vh01FormatOvermemEvidence;
using engine::vh01MakeOvermemEvidence;
using engine::vh01MeasureBandwidth;
using engine::vh01MeasureMultiThreadReadMiBPerS;
using engine::vh01MeasureSingleThreadReadMiBPerS;
using engine::vh01PhysicalMemoryBytes;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = "",
            const std::string& info = "") {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_vh01_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_vh01_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_vh01_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_vh01_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

// 构造样本的辅助（供决策用例调用；纯数据，无副作用）。
VH01BandwidthSample makeSample(int threads, double mibs) {
    VH01BandwidthSample s;
    s.threads = threads;
    s.total_bytes = 0;
    s.seconds = 0.0;
    s.mib_per_s = mibs;
    s.ok = true;
    return s;
}
VH01BandwidthSample makeSampleOk(int threads, double mibs, bool ok) {
    VH01BandwidthSample s = makeSample(threads, mibs);
    s.ok = ok;
    return s;
}

// 合成临时文件路径（mkstemp 唯一）；用后 unlink。
std::string makeTempFile() {
    char tmpl[] = "/tmp/qwen4exp_vh01_bw_XXXXXX";
    int fd = ::mkstemp(tmpl);
    if (fd >= 0) ::close(fd);
    return std::string(tmpl);
}

// 往 path 写 size 字节的确定性内容（顺序读计时用；不解析）。
bool writeFill(const std::string& path, std::uint64_t size) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<char> buf(1u << 20);
    for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<char>(i * 31 + 7);
    std::uint64_t left = size;
    while (left > 0) {
        const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(left, buf.size()));
        f.write(buf.data(), static_cast<std::streamsize>(n));
        if (!f) return false;
        left -= n;
    }
    return static_cast<bool>(f);
}

// ---------------------------------------------------------------------------
// A. 存储带宽自测（件1）
// ---------------------------------------------------------------------------

// 单线程顺序读吞吐为正、可复测（读得越多越稳，但本测只证 >0 且可测）。
void testBandwidthSingleThread() {
    const std::string path = makeTempFile();
    const std::uint64_t size = 8u << 20;  // 8 MiB（单例小文件，秒级）
    const bool wrote = writeFill(path, size);
    if (!wrote) {
        ::unlink(path.c_str());
        skip("bandwidth_single_thread_pos", "临时文件写入失败");
        return;
    }
    const double mibs = vh01MeasureSingleThreadReadMiBPerS(path, size);
    ::unlink(path.c_str());
    report("bandwidth_single_thread_pos", mibs > 0.0,
           "单线程读吞吐应 >0，实为 " + std::to_string(mibs) + " MiB/s",
           std::to_string(mibs) + " MiB/s");
}

// 单线程读 0 字节 / 不存在文件 → 0（防御，不抛）。
void testBandwidthDegenerate() {
    report("bandwidth_zero_bytes", vh01MeasureSingleThreadReadMiBPerS("/tmp/does_not_vh01", 0) == 0.0);
    // 文件存在但长度给 0 → 0。
    const std::string path = makeTempFile();
    writeFill(path, 1024);
    const double m = vh01MeasureSingleThreadReadMiBPerS(path, 0);
    ::unlink(path.c_str());
    report("bandwidth_zero_len_zero", m == 0.0);
}

// 回归：文件打不开（不存在）/ seek 失败 → ok=false 且吞吐 0（旧实现静默返近零时长→
// 吞吐算出极大正值且 ok 恒 true，会把「打不开」当成有效测量）。
void testBandwidthUnopenableIsInvalid() {
    const std::vector<VH01BandwidthSample> s = vh01MeasureBandwidth(
        "/tmp/does_not_vh01_missing_file", 4u << 20, {2, 4});
    // 样本 = 单线程 + 2 档多线程 = 3 条；全部 ok=false、吞吐 0。
    bool shape = (s.size() == 3);
    report("bandwidth_unopenable_shape", shape, "样本数应=3，实为 " + std::to_string(s.size()));
    if (!shape) return;
    bool allInvalid = true;
    std::string info;
    for (const auto& x : s) {
        info += "threads=" + std::to_string(x.threads) + " ok=" + std::to_string((int)x.ok) +
                " mib=" + std::to_string(x.mib_per_s) + "; ";
        if (x.ok || x.mib_per_s != 0.0) allInvalid = false;
    }
    report("bandwidth_unopenable_all_invalid", allInvalid,
           "文件打不开时各档应 ok=false 且吞吐 0（不得报出正值）", info);
}

// N 线程顺序读：单线程 + N=2/4/8 一组，全部吞吐为正；多线程不慢到 0（能测到聚合带宽）。
void testBandwidthMultiThread() {
    const std::string path = makeTempFile();
    const std::uint64_t size = 16u << 20;  // 16 MiB（多线程均分后每段仍够大，秒级）
    const bool wrote = writeFill(path, size);
    if (!wrote) {
        ::unlink(path.c_str());
        skip("bandwidth_multi_thread_pos", "临时文件写入失败");
        return;
    }
    const std::vector<int>档 = {2, 4, 8};
    const std::vector<VH01BandwidthSample> s = vh01MeasureBandwidth(path, size, 档);
    ::unlink(path.c_str());
    // 样本 = 单线程 + 三档多线程 = 4 条。
    bool shape = (s.size() == 4);
    report("bandwidth_sample_shape", shape, "样本数应=4，实为 " + std::to_string(s.size()));
    if (!shape) return;
    bool allPos = true;
    std::string info;
    for (const auto& x : s) {
        info += "threads=" + std::to_string(x.threads) + " " + std::to_string(x.mib_per_s) +
                " MiB/s; ";
        if (!(x.mib_per_s > 0.0) || !x.ok) allPos = false;
    }
    report("bandwidth_all_positive", allPos, "各档吞吐均应 >0 且 ok", info);
    // 首档必为单线程基线。
    report("bandwidth_first_is_single", s.front().threads == 1 && s.front().ok);
}

// 多线程 threads<=1 退化为单线程读。
void testBandwidthThreadsOneIsSingle() {
    const std::string path = makeTempFile();
    const std::uint64_t size = 4u << 20;
    writeFill(path, size);
    const double single = vh01MeasureSingleThreadReadMiBPerS(path, size);
    const double multi1 = vh01MeasureMultiThreadReadMiBPerS(path, size, 1);
    ::unlink(path.c_str());
    // threads=1 走单线程分支：两次独立测量，量级一致（都 >0；不要求逐位相等，计时有抖动）。
    report("bandwidth_threads_one_is_single", single > 0.0 && multi1 > 0.0,
           "single=" + std::to_string(single) + " multi1=" + std::to_string(multi1));
}

// ---------------------------------------------------------------------------
// B. 读线程数 / 单双缓冲默认值决策（件1）
// ---------------------------------------------------------------------------

// 几何：N≥2·top-k → 双缓冲、C=⌊N/2⌋；否则单缓冲、C=N。
void testDecideBuffering() {
    // v1 主模型：N=32 槽位、top-8 → 32 ≥ 16 → 双缓冲，C=16。
    const VH01BufferDecision dbl = vh01DecideBuffering(32, 8);
    report("buffering_double_n32_top8", dbl.double_buffer && dbl.wave_capacity == 16,
           "应双缓冲 C=16，实为 double=" + std::to_string(dbl.double_buffer) +
               " C=" + std::to_string(dbl.wave_capacity));
    // N=top-k（8,8）：8 < 16 → 单缓冲，C=8。
    const VH01BufferDecision single = vh01DecideBuffering(8, 8);
    report("buffering_single_n8_top8", !single.double_buffer && single.wave_capacity == 8);
    // N=2·top-k−1（15,8）：15 < 16 → 单缓冲 C=15。
    const VH01BufferDecision just = vh01DecideBuffering(15, 8);
    report("buffering_single_15_8", !just.double_buffer && just.wave_capacity == 15);
    // 几何非法 → 保守单缓冲、波容量取 N。
    const VH01BufferDecision bad = vh01DecideBuffering(0, 8);
    report("buffering_illegal_single", !bad.double_buffer && bad.wave_capacity == 0);
}

// 选读取线程数：最优档快过单线程 → 取该档；无并行收益（多线程≤单线程）→ 1；样本空 → 1。
void testChooseReadThreads() {
    // 样本空 → 1。
    report("choose_threads_empty", vh01ChooseReadThreads({}) == 1);

    // 构造样本：单线程 100，4 线程 250（更快）→ 选 4。
    std::vector<VH01BandwidthSample> faster = {
        makeSample(1, 100.0), makeSample(2, 180.0), makeSample(4, 250.0), makeSample(8, 240.0)};
    report("choose_threads_pick_fastest", vh01ChooseReadThreads(faster) == 4);

    // 多线程不快过单线程（都 ≤ 单线程）→ 退 1。
    std::vector<VH01BandwidthSample> noGain = {
        makeSample(1, 300.0), makeSample(2, 280.0), makeSample(4, 260.0), makeSample(8, 250.0)};
    report("choose_threads_no_gain_single", vh01ChooseReadThreads(noGain) == 1);

    // 含无效样本（2 线程 ok=false, 200MiB/s 最高但被忽略）→ 有效最优为 4 线程（180）。
    std::vector<VH01BandwidthSample> withInvalid = {
        makeSample(1, 100.0), makeSampleOk(2, 200.0, false), makeSample(4, 180.0)};
    report("choose_threads_skip_invalid", vh01ChooseReadThreads(withInvalid) == 4);
}

// 一次性默认决策：read_threads 取样本最优、buffering 取几何。
void testDecideLoadDefaults() {
    std::vector<VH01BandwidthSample> samples = {makeSample(1, 100.0), makeSample(4, 250.0)};
    const VH01LoadDefaults d = vh01DecideLoadDefaults(samples, 32, 8);
    report("load_defaults_read_threads", d.read_threads == 4,
           "read_threads 应=4，实为 " + std::to_string(d.read_threads));
    report("load_defaults_buffering_double", d.buffering.double_buffer &&
                                                 d.buffering.wave_capacity == 16);
    report("load_defaults_samples_carried", d.samples.size() == samples.size());
}

// ---------------------------------------------------------------------------
// C. 装载前预检顺序证据（件2）
// ---------------------------------------------------------------------------

// 预检各拒绝分支逐条有证据（no_experts / overmem_mode_missing / source_none /
// source_pack_refused / source_not_authorized）。
void testPrecheckRejectBranches() {
    OverMemRequest req;
    req.mode = "moeara";
    req.budget = "1073741824";
    req.has_source = false;
    req.has_authorized = true;

    // 1. 无专家（moe_expert_count<=0）→ no_experts。
    {
        const OverMemPrecheckInput in{&req, 0, true};
        const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
        report("precheck_reject_no_experts", !r.ok && r.code == "no_experts", r.code);
    }
    // 2. 缺模式（mode 空）→ overmem_mode_missing（有专家）。
    {
        OverMemRequest m = req;
        m.mode.clear();
        const OverMemPrecheckInput in{&m, 8, true};
        const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
        report("precheck_reject_mode_missing", !r.ok && r.code == "overmem_mode_missing",
               r.code);
    }
    // 3. 省略来源且无审定来源（has_valid_source=false）→ source_none。
    {
        const OverMemPrecheckInput in{&req, 8, false};
        const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
        report("precheck_reject_source_none", !r.ok && r.code == "source_none", r.code);
    }
    // 4. 显式 pack → source_pack_refused。
    {
        OverMemRequest p = req;
        p.has_source = true;
        p.source = "pack";
        const OverMemPrecheckInput in{&p, 8, true};
        const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
        report("precheck_reject_pack_refused", !r.ok && r.code == "source_pack_refused", r.code);
    }
    // 5. 显式 gguf_shard 但授权接缝未过（has_valid_source=false）→ source_not_authorized。
    {
        OverMemRequest g = req;
        g.has_source = true;
        g.source = "gguf_shard";
        const OverMemPrecheckInput in{&g, 8, false};
        const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
        report("precheck_reject_not_authorized",
               !r.ok && r.code == "source_not_authorized", r.code);
    }
}

// 预检通过路径：省略位置有审定来源 → 通过；显式 gguf_shard + 授权 → 通过。
void testPrecheckPassPaths() {
    OverMemRequest req;
    req.mode = "moeara";
    req.budget = "1073741824";
    req.has_source = false;
    req.has_authorized = true;
    // 省略位置 + 有审定来源 → 通过。
    {
        const OverMemPrecheckInput in{&req, 8, true};
        const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
        report("precheck_pass_omitted_authorized", r.ok, r.code);
    }
    // 显式 gguf_shard + 授权 → 通过。
    {
        OverMemRequest g = req;
        g.has_source = true;
        g.source = "gguf_shard";
        const OverMemPrecheckInput in{&g, 8, true};
        const OverMemPrecheckResult r = engine::overmem_precheck_load(in);
        report("precheck_pass_explicit_authorized", r.ok, r.code);
    }
}

// 装载调用顺序证据：serve 装载路径上，预检块（overmem_precheck_load）必须先于
// load_qwen4exp_weights（预检通过才允许加载）。用源码顺序断言（读 src/qwen4exp_serve.cpp
// 文本：overmem_precheck_load 出现位置 < load_qwen4exp_weights 出现位置）。
void testLoadOrderPrecheckBeforeLoad() {
    const std::string path = "src/qwen4exp_serve.cpp";
    std::ifstream f(path);
    if (!f) {
        skip("load_order_precheck_before_load", "读不到 " + path);
        return;
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    // 用「实际调用」形态定位，避开注释里的同名提及（注释在预检块之前）。
    const std::string::size_type precheckPos = text.find("overmem_precheck_load(pci");
    const std::string::size_type loadPos = text.find("load_qwen4exp_weights(pool");
    const bool ordered = precheckPos != std::string::npos && loadPos != std::string::npos &&
                         precheckPos < loadPos;
    report("load_order_precheck_before_load", ordered,
           "预检（" + std::to_string(precheckPos) + "）应先于装载（" + std::to_string(loadPos) +
               "）");
}

// ---------------------------------------------------------------------------
// D. 超内存证据记录（件3）
// ---------------------------------------------------------------------------

// 物理内存可取且为 137GB 量级（本机 137,438,953,472；允许 100–200GB 区间容本机差异）。
void testPhysicalMemoryPlausible() {
    const std::uint64_t m = vh01PhysicalMemoryBytes();
    const bool ok = m > (100ull << 30) && m < (200ull << 30);
    report("physical_memory_plausible", ok,
           "物理内存应在 100–200GiB，实为 " + std::to_string(m) + " 字节",
           std::to_string(m) + " 字节");
}

// 结构 + v1 主模型示例（30.63GiB）+ 137GB 物理内存：阈值未定 → exceeds=n/a、结构可用。
void testOvermemEvidenceThresholdUndetermined() {
    const std::uint64_t physical = 137438953472ull;  // 137GB 实测口径
    const std::uint64_t v1_weight = 32876760448ull;  // ≈30.63 GiB（v1 主模型总权重示例）
    const VH01OvermemEvidence ev =
        vh01MakeOvermemEvidence("qwen4exp-v1.0", v1_weight, physical, /*threshold=*/0);
    report("evidence_fields", ev.model == "qwen4exp-v1.0" && ev.weight_bytes == v1_weight &&
                               ev.physical_bytes == physical && ev.threshold_bytes == 0);
    report("evidence_threshold_undetermined_exceeds_false", !ev.exceeds,
           "阈值未定时 exceeds 应为 false");
    const std::string s = vh01FormatOvermemEvidence(ev);
    const bool hasNA = s.find("启动时定") != std::string::npos && s.find("n/a") != std::string::npos;
    report("evidence_format_undetermined_na", hasNA, "阈值未定格式应含『(启动时定)』与『n/a」", s);
    // v1 主模型 30.63GiB < 137GB：即便阈值给到物理内存，也不超。
    const VH01OvermemEvidence ev2 =
        vh01MakeOvermemEvidence("qwen4exp-v1.0", v1_weight, physical, physical);
    report("evidence_v1_under_physical", !ev2.exceeds, "v1 主模型不应超物理内存");
}

// 阈值已定：weight > threshold → exceeds=yes；weight ≤ threshold → exceeds=no。
void testOvermemEvidenceThresholdDetermined() {
    const std::uint64_t physical = 137438953472ull;
    // 真机示例：一个 >137GB 的假想超物理模型（不预设真机型号/阈值，仅证结构判定逻辑）。
    const std::uint64_t over_weight = 200ull << 30;  // 200 GiB > 137GB
    const VH01OvermemEvidence over =
        vh01MakeOvermemEvidence("hypothetical-over-physical", over_weight, physical, physical);
    report("evidence_over_yes", over.exceeds, "超阈值应 exceeds=yes");
    const std::string s = vh01FormatOvermemEvidence(over);
    report("evidence_over_format_yes", s.find("exceeds=yes") != std::string::npos, s);
    // 阈值已定但权重不足 → no。
    const VH01OvermemEvidence under =
        vh01MakeOvermemEvidence("small", 1000ull, physical, physical);
    report("evidence_under_no", !under.exceeds, "未超阈值应 exceeds=no");
}

// ---------------------------------------------------------------------------
// E. off 默认路径逐位不变（证据与预检纯逻辑、无 env 门、无全局副作用）
// ---------------------------------------------------------------------------

// 默认全内存请求（未带 --overmem-*）解析 → is_overmem=false，预检不触发。
void testOffDefaultPathUnchanged() {
    const OverMemParseResult r = engine::overmem_parse_request({});
    report("off_default_full_memory", !r.is_overmem && r.success && r.code.empty());
}

// 决策函数无状态、可重复（纯逻辑）：同输入同输出。
void testDecisionsPure() {
    const VH01BufferDecision a = vh01DecideBuffering(32, 8);
    const VH01BufferDecision b = vh01DecideBuffering(32, 8);
    report("buffering_pure", a.double_buffer == b.double_buffer &&
                                 a.wave_capacity == b.wave_capacity);
}

}  // namespace

int main() {
    std::printf("[qwen4exp_vh01_selftest] start\n");

    // A. 带宽自测
    testBandwidthSingleThread();
    testBandwidthDegenerate();
    testBandwidthUnopenableIsInvalid();
    testBandwidthMultiThread();
    testBandwidthThreadsOneIsSingle();
    // B. 决策
    testDecideBuffering();
    testChooseReadThreads();
    testDecideLoadDefaults();
    // C. 预检顺序证据
    testPrecheckRejectBranches();
    testPrecheckPassPaths();
    testLoadOrderPrecheckBeforeLoad();
    // D. 超内存证据
    testPhysicalMemoryPlausible();
    testOvermemEvidenceThresholdUndetermined();
    testOvermemEvidenceThresholdDetermined();
    // E. off 默认逐位不变
    testOffDefaultPathUnchanged();
    testDecisionsPure();

    std::printf("[qwen4exp_vh01_selftest] ran=%d failures=%d skipped=%d\n", g_ran, g_failures,
                g_skipped);
    if (g_failures > 0) return 4;
    if (g_ran == 0) return 5;
    return 0;
}
