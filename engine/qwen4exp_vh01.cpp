// engine/qwen4exp_vh01.cpp —— VH01 实现：存储带宽自测（纯顺序读计时）+ 读线程数/单双缓冲
// 默认值决策 + 超内存证据记录。见 qwen4exp_vh01.hpp 文件头。
//
// 本文件只做三件与装载门相关、可核对的事：
//   1. 测量：std::thread + std::chrono 顺序读合成临时文件计时（非性能/压测框架、不跑
//      真推理、不碰 GPU）；聚合吞吐 = 总字节 / 墙钟。
//   2. 决策：据几何（architecture.md §9.4）定单双缓冲与波容量，据实测样本选读取线程数
//      默认值。纯逻辑，可核对，供装载路径采用。
//   3. 证据：把型号/权重净字节/物理内存/阈值/是否超出组成可查结构 + 一行日志串。阈值
//      真机由用户启动再定（本结构留位、不预设、不猜值）。
#include "qwen4exp_vh01.hpp"

#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <thread>
#include <vector>

namespace engine {

namespace {

// 顺序读 [begin, begin+len) 一遍并丢弃（计时用；不解析内容）。返回是否整段读完：
// 打不开文件、seek 失败或中途读不满（got<=0 / 收尾有剩余）→ false。读失败不抛，由上层
// 把该样本标 ok=false（避免「打不开→近零时长→吞吐算出极大正值」被当成有效测量）。
// 注：仅自测用（vh01 自测），未接入生产加载/推理路径。
bool readRangeSequential(const std::string& path, std::uint64_t begin, std::uint64_t len) {
    if (len == 0) return true;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(static_cast<std::streamoff>(begin));
    if (!f) return false;
    constexpr std::size_t kBuf = 4u << 20;  // 4 MiB 读缓冲（顺序读，足够大）
    std::vector<char> buf(kBuf);
    std::uint64_t left = len;
    while (left > 0) {
        const std::size_t want = static_cast<std::size_t>(std::min<std::uint64_t>(left, kBuf));
        f.read(buf.data(), static_cast<std::streamsize>(want));
        const std::streamsize got = f.gcount();
        if (got <= 0) break;  // 读失败/到文件尾
        left -= static_cast<std::uint64_t>(got);
    }
    return left == 0;
}
// 注意：readRangeSequential 仅自测用（vh01 自测），未接入生产加载/推理路径。

double bytesToMiBPerS(std::uint64_t bytes, double seconds) {
    if (seconds <= 0.0) return 0.0;
    return static_cast<double>(bytes) / (1024.0 * 1024.0) / seconds;
}

}  // namespace

double vh01MeasureSingleThreadReadMiBPerS(const std::string& path, std::uint64_t file_bytes) {
    if (file_bytes == 0) return 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool read_ok = readRangeSequential(path, 0, file_bytes);
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    if (!read_ok || sec <= 0.0) return 0.0;
    return bytesToMiBPerS(file_bytes, sec);
}

double vh01MeasureMultiThreadReadMiBPerS(const std::string& path, std::uint64_t file_bytes,
                                         int threads) {
    if (file_bytes == 0) return 0.0;
    if (threads <= 1) return vh01MeasureSingleThreadReadMiBPerS(path, file_bytes);
    // 文件按线程数均分（余数并入首段），各线程顺序读自己那段。
    const std::uint64_t seg = file_bytes / static_cast<std::uint64_t>(threads);
    const std::uint64_t used = seg * static_cast<std::uint64_t>(threads);
    std::vector<std::thread> pool;
    std::vector<char> ok(static_cast<std::size_t>(threads), 1);  // 每线程读成功标记
    pool.reserve(static_cast<std::size_t>(threads));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < threads; ++i) {
        const std::uint64_t begin = static_cast<std::uint64_t>(i) * seg;
        std::uint64_t len = seg;
        if (i == 0) len += (file_bytes - used);  // 首段吃掉余数，覆盖到文件尾
        pool.emplace_back([path, begin, len, &ok, i]() {
            ok[static_cast<std::size_t>(i)] = readRangeSequential(path, begin, len) ? 1 : 0;
        });
    }
    for (auto& t : pool) t.join();
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    if (sec <= 0.0) return 0.0;
    for (char k : ok)
        if (!k) return 0.0;  // 有线程未读完 → 该样本无效
    return bytesToMiBPerS(file_bytes, sec);
}

std::vector<VH01BandwidthSample> vh01MeasureBandwidth(const std::string& path, std::uint64_t file_bytes,
                                                      const std::vector<int>& threads) {
    std::vector<VH01BandwidthSample> out;
    // 单线程基线先测（作对照，也是 threads 缺省 {2,4,8} 之外的参照档）。
    {
        VH01BandwidthSample s;
        s.threads = 1;
        s.total_bytes = file_bytes;
        const double mibs = vh01MeasureSingleThreadReadMiBPerS(path, file_bytes);
        s.mib_per_s = mibs;
        s.seconds = (file_bytes > 0 && mibs > 0.0)
                        ? static_cast<double>(file_bytes) / (1024.0 * 1024.0) / mibs
                        : 0.0;
        s.ok = (file_bytes > 0 && mibs > 0.0);
        out.push_back(s);
    }
    for (int n : threads) {
        if (n <= 1) continue;
        VH01BandwidthSample s;
        s.threads = n;
        s.total_bytes = file_bytes;
        const double mibs = vh01MeasureMultiThreadReadMiBPerS(path, file_bytes, n);
        s.mib_per_s = mibs;
        s.seconds = (file_bytes > 0 && mibs > 0.0)
                        ? static_cast<double>(file_bytes) / (1024.0 * 1024.0) / mibs
                        : 0.0;
        s.ok = (mibs > 0.0);
        out.push_back(s);
    }
    return out;
}

VH01BufferDecision vh01DecideBuffering(int slot_count, int top_k) {
    VH01BufferDecision d;
    d.slot_count = slot_count;
    d.top_k = top_k;
    if (slot_count <= 0 || top_k <= 0) {
        // 几何非法：保守单缓冲、波容量取 N（防御性，不猜默认）。
        d.double_buffer = false;
        d.wave_capacity = slot_count > 0 ? slot_count : 0;
        return d;
    }
    // architecture.md §9.4：N ≥ 2·top-k 才可双缓冲（C=⌊N/2⌋）；否则单缓冲（C=N）。
    if (slot_count >= 2 * top_k) {
        d.double_buffer = true;
        d.wave_capacity = slot_count / 2;
    } else {
        d.double_buffer = false;
        d.wave_capacity = slot_count;
    }
    return d;
}

int vh01ChooseReadThreads(const std::vector<VH01BandwidthSample>& samples) {
    if (samples.empty()) return 1;
    const VH01BandwidthSample* best = nullptr;
    for (const auto& s : samples) {
        if (!s.ok || s.threads <= 0) continue;
        if (best == nullptr || s.mib_per_s > best->mib_per_s) best = &s;
    }
    // 无任何有效样本，或最优档不快过单线程 → 单线程（无并行收益，避免并发掉带宽）。
    if (best == nullptr) return 1;
    const VH01BandwidthSample* single = nullptr;
    for (const auto& s : samples) {
        if (s.ok && s.threads == 1) single = &s;
    }
    if (single != nullptr && best->mib_per_s <= single->mib_per_s) return 1;
    return best->threads;
}

VH01LoadDefaults vh01DecideLoadDefaults(const std::vector<VH01BandwidthSample>& samples,
                                        int slot_count, int top_k) {
    VH01LoadDefaults d;
    d.read_threads = vh01ChooseReadThreads(samples);
    d.buffering = vh01DecideBuffering(slot_count, top_k);
    d.samples = samples;
    return d;
}

std::uint64_t vh01PhysicalMemoryBytes() {
    std::uint64_t bytes = 0;
    std::size_t len = sizeof(bytes);
    // hw.memsize：物理内存字节（本机 137,438,953,472）。取不到返回 0（不猜）。
    if (sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) != 0) return 0;
    return bytes;
}

VH01OvermemEvidence vh01MakeOvermemEvidence(const std::string& model, std::uint64_t weight_bytes,
                                            std::uint64_t physical_bytes,
                                            std::uint64_t threshold_bytes) {
    VH01OvermemEvidence ev;
    ev.model = model;
    ev.weight_bytes = weight_bytes;
    ev.physical_bytes = physical_bytes;
    ev.threshold_bytes = threshold_bytes;
    // 仅在阈值已定时判定「是否超出」；阈值未定（启动再定）→ exceeds=false（结构留位）。
    ev.exceeds = (threshold_bytes > 0) && (weight_bytes > threshold_bytes);
    return ev;
}

std::string vh01FormatOvermemEvidence(const VH01OvermemEvidence& ev) {
    char buf[512];
    // 阈值未定（<=0）显示「(启动时定)」，超出位显示「n/a」；否则显字节数与 是/否。
    if (ev.threshold_bytes > 0) {
        std::snprintf(buf, sizeof(buf),
                      "overmem-evidence: model=%s weight_bytes=%llu physical_bytes=%llu "
                      "threshold_bytes=%llu exceeds=%s",
                      ev.model.c_str(),
                      static_cast<unsigned long long>(ev.weight_bytes),
                      static_cast<unsigned long long>(ev.physical_bytes),
                      static_cast<unsigned long long>(ev.threshold_bytes),
                      ev.exceeds ? "yes" : "no");
    } else {
        std::snprintf(buf, sizeof(buf),
                      "overmem-evidence: model=%s weight_bytes=%llu physical_bytes=%llu "
                      "threshold_bytes=(启动时定) exceeds=n/a",
                      ev.model.c_str(),
                      static_cast<unsigned long long>(ev.weight_bytes),
                      static_cast<unsigned long long>(ev.physical_bytes));
    }
    return std::string(buf);
}

}  // namespace engine
