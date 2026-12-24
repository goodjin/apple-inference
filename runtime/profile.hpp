// runtime/profile.hpp —— H01 性能分项插桩（header-only，零依赖）。
//
// 开关：环境变量 QWEN4EXP_PROFILE=1（默认关；关时每个插桩点只做一次
// enabled() 分支，section_id 首次调用后缓存为 -1，Scope 构造/析构直接返回）。
// 输出：进程退出前由 profile::AutoDump 写 JSON 到 QWEN4EXP_PROFILE_OUT
// （默认 ./qwen4exp-profile.json）。
//
// 口径（H01 报告用）：
//   - wall：该 section 墙钟（含子 section，闭合嵌套）；
//   - submit：该 section 内 QueueSet::submit 的墙钟合计（CPU 编码 + commit）；
//   - wait：该 section 内 QueueSet::wait 的墙钟合计（GPU 执行 + 唤醒延迟）；
//   - gpu：该 section 内完成回调给出的 GPU 时间戳差（GPUStartTime 到
//     GPUEndTime）合计——纯 GPU 执行时间；
//   - submits / waits：同步提交次数（一次 submit+wait = 一次同步 dispatch）；
//   - 事件（submit/wait）会记到所有当前打开的 section 上（父 section 拿到
//     包含子 section 的合计），所以父 section 的 submit/wait/gpu 不要与子
//     section 相加；墙钟同理。
// 本文件不在任何仓外目录写东西，也不改任何算子行为：不打开时插桩不改变
// 计算顺序与结果。
#ifndef RT_PROFILE_HPP
#define RT_PROFILE_HPP

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace rt {
namespace profile {

struct Rec {
    std::string name;
    std::int64_t calls = 0;
    std::int64_t wall_ns = 0;
    std::int64_t submit_ns = 0;
    std::int64_t wait_ns = 0;
    double gpu_ns = 0.0;
    std::int64_t submits = 0;
    std::int64_t waits = 0;
};

struct Totals {
    std::int64_t submits = 0;
    std::int64_t waits = 0;
    std::int64_t submit_ns = 0;
    std::int64_t wait_ns = 0;
    double gpu_ns = 0.0;
};

namespace detail {

inline bool& enabled_ref() {
    static bool e = [] {
        const char* v = std::getenv("QWEN4EXP_PROFILE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return e;
}

inline std::mutex& mtx() {
    static std::mutex m;
    return m;
}

inline std::vector<Rec>& recs() {
    static std::vector<Rec> r;
    return r;
}

inline std::vector<int>& stack() {
    static std::vector<int> s;
    return s;
}

inline Totals& totals() {
    static Totals t;
    return t;
}

inline std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline std::int64_t origin_ns() {
    static std::int64_t t = now_ns();
    return t;
}

inline void dump_default() {
    if (!enabled_ref()) return;
    const char* path = std::getenv("QWEN4EXP_PROFILE_OUT");
    if (path == nullptr || path[0] == '\0') path = "qwen4exp-profile.json";
    std::FILE* f = std::fopen(path, "wb");
    if (f == nullptr) {
        std::fprintf(stderr, "qw4exp profile: 无法写 %s\n", path);
        return;
    }
    const std::int64_t total_ns = now_ns() - origin_ns();
    std::lock_guard<std::mutex> lock(mtx());
    const Totals& t = totals();
    std::fprintf(f,
                 "{\"enabled\":true,\n"
                 " \"total_wall_ms\":%.3f,\n"
                 " \"totals\":{\"submits\":%lld,\"waits\":%lld,\"submit_ms\":%.3f,"
                 "\"wait_ms\":%.3f,\"gpu_ms\":%.3f},\n"
                 " \"sections\":[\n",
                 static_cast<double>(total_ns) / 1e6, static_cast<long long>(t.submits),
                 static_cast<long long>(t.waits), static_cast<double>(t.submit_ns) / 1e6,
                 static_cast<double>(t.wait_ns) / 1e6, t.gpu_ns / 1e6);
    const std::vector<Rec>& rs = recs();
    for (std::size_t i = 0; i < rs.size(); ++i) {
        const Rec& r = rs[i];
        std::fprintf(f,
                     "  {\"name\":\"%s\",\"calls\":%lld,\"wall_ms\":%.3f,"
                     "\"submit_ms\":%.3f,\"wait_ms\":%.3f,\"gpu_ms\":%.3f,"
                     "\"submits\":%lld,\"waits\":%lld}%s\n",
                     r.name.c_str(), static_cast<long long>(r.calls),
                     static_cast<double>(r.wall_ns) / 1e6,
                     static_cast<double>(r.submit_ns) / 1e6,
                     static_cast<double>(r.wait_ns) / 1e6, r.gpu_ns / 1e6,
                     static_cast<long long>(r.submits), static_cast<long long>(r.waits),
                     i + 1 < rs.size() ? "," : "");
    }
    std::fprintf(f, " ]}\n");
    std::fclose(f);
}

}  // namespace detail

inline bool enabled() { return detail::enabled_ref(); }

inline std::int64_t now_ns() { return detail::now_ns(); }

// 注册（或取回）section 名对应的稳定下标；开关关闭时返回 -1。
inline int section_id(const char* name) {
    if (!enabled()) return -1;
    std::lock_guard<std::mutex> lock(detail::mtx());
    std::vector<Rec>& rs = detail::recs();
    for (std::size_t i = 0; i < rs.size(); ++i) {
        if (rs[i].name == name) return static_cast<int>(i);
    }
    Rec r;
    r.name = name;
    rs.push_back(r);
    return static_cast<int>(rs.size() - 1);
}

// 一次 submit 的墙钟（ns）——由 QueueSet::submit 调。
inline void note_submit(std::int64_t ns) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lock(detail::mtx());
    Totals& t = detail::totals();
    t.submits += 1;
    t.submit_ns += ns;
    std::vector<Rec>& rs = detail::recs();
    for (int id : detail::stack()) {
        Rec& r = rs[static_cast<std::size_t>(id)];
        r.submits += 1;
        r.submit_ns += ns;
    }
}

// 一次 wait 的墙钟（ns）与 GPU 时间戳（秒）——由 QueueSet::wait 调。
inline void note_wait(std::int64_t ns, double gpu_start_s, double gpu_end_s) {
    if (!enabled()) return;
    double gpu_ns = 0.0;
    if (gpu_end_s > gpu_start_s && gpu_start_s > 0.0) {
        gpu_ns = (gpu_end_s - gpu_start_s) * 1e9;
    }
    std::lock_guard<std::mutex> lock(detail::mtx());
    Totals& t = detail::totals();
    t.waits += 1;
    t.wait_ns += ns;
    t.gpu_ns += gpu_ns;
    std::vector<Rec>& rs = detail::recs();
    for (int id : detail::stack()) {
        Rec& r = rs[static_cast<std::size_t>(id)];
        r.waits += 1;
        r.wait_ns += ns;
        r.gpu_ns += gpu_ns;
    }
}

class Scope {
  public:
    explicit Scope(int id) : id_(id) {
        if (id_ < 0) return;
        t0_ = detail::now_ns();
        std::lock_guard<std::mutex> lock(detail::mtx());
        detail::stack().push_back(id_);
    }
    ~Scope() {
        if (id_ < 0) return;
        const std::int64_t t1 = detail::now_ns();
        std::lock_guard<std::mutex> lock(detail::mtx());
        std::vector<int>& st = detail::stack();
        if (!st.empty()) st.pop_back();
        Rec& r = detail::recs()[static_cast<std::size_t>(id_)];
        r.calls += 1;
        r.wall_ns += t1 - t0_;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    Scope(Scope&&) = delete;
    Scope& operator=(Scope&&) = delete;

  private:
    int id_ = -1;
    std::int64_t t0_ = 0;
};

// 在作用域退出时把 profile JSON 落盘（仅在 QWEN4EXP_PROFILE=1 时做事）。
struct AutoDump {
    AutoDump() {
        if (enabled()) (void)detail::origin_ns();  // 起点 = 进入 harness 的时刻
    }
    ~AutoDump() { detail::dump_default(); }
    AutoDump(const AutoDump&) = delete;
    AutoDump& operator=(const AutoDump&) = delete;
};

}  // namespace profile
}  // namespace rt

// 用法：在函数/语句块作用域里写一行 RT_PROFILE_SCOPE("name");
#define RT_PROFILE_SCOPE_CONCAT2(a, b) a##b
#define RT_PROFILE_SCOPE_CONCAT(a, b) RT_PROFILE_SCOPE_CONCAT2(a, b)
#define RT_PROFILE_SCOPE(name)                                                          \
    static const int RT_PROFILE_SCOPE_CONCAT(_rt_prof_id_, __LINE__) =                  \
        ::rt::profile::section_id(name);                                                \
    ::rt::profile::Scope RT_PROFILE_SCOPE_CONCAT(_rt_prof_scope_, __LINE__)(            \
        RT_PROFILE_SCOPE_CONCAT(_rt_prof_id_, __LINE__))

#endif  // RT_PROFILE_HPP
