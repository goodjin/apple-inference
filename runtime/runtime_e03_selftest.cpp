// E03 自测主体（设计 §10.3 全部 9 条用例 + 主管追加的 get_on_unavailable_device、
// 收口小修二追加的 invalid_utf8_input_rejected，共 11 条；外加设计 §7 的退出码口径）。
//
// 权威设计：docs/engine/design/E-runtime-core.md（v5.3）。本文件只测 E03 编译
// 缓存层：rt::PipelineCache 的命中/重建（§10.3 用例 1–4）、几何不进键与宏特化
//（用例 5–6）、rt::detail::makeKey 的纯函数性质（用例 7）、编译失败不入缓存与 invalidate
// 的幂等与在途安全（用例 8）、经缓存与直编编译产物一致（用例 9）、设备不可用
// 显式失败（用例 10，主管追加）、非法 UTF-8 输入在发起编译前被拒且计数不动
//（用例 11，收口小修二追加）。不改 E01/E02 自测（§3.0：下层单测独立）。
//
// 用例清单（名字对应设计 §10.3 编号）：
//   1  hit_no_recompile            同键两次 get：一次编译、一次命中、内核可用
//   2  source_change_rebuilds      源码变体 → 键变 → 重建；两键并存、旧键仍命中
//   3  option_change_rebuilds      逐个改编译选项字段 → 各自重建；改回 → 命中
//   4  macro_change_rebuilds       宏变 → 重建且输出随宏变；宏顺序无关；重复宏 key 拒收
//   5  shape_via_grid_not_recompile 同键内核两种几何：计数不变、两次结果都对
//   6  shape_specialized_via_macro 形状特化写进宏 → 进键、重建、输出不同
//   7  make_key_device_isolation   纯函数：设备隔离、各成分进键、宏排序无关
//   8  pipeline_nil_no_cache       坏源码/缺函数名每次失败 +1 不入缓存；
//                                  invalidate 幂等；在途旧批照常完成回收
//   9  cache_equals_direct_compile 经 get 与直编 rt::detail::compileKernel 同源同结果；
//                                  直编不进缓存、计数不动
//   10 get_on_unavailable_device   不可用设备：get 与直编都 DeviceLost(stage=pipeline)，
//                                  计数保持 0
//   11 invalid_utf8_input_rejected 非法 UTF-8 输入（源码/函数名/宏 key/宏 value）
//                                  在发起编译前被拒；计数不动、缓存不污染
//
// 退出码 0/2/4/5（设计 §7）：0 = 全过；2 = 未知用例名（用法错误）；
// 4 = 有失败；5 = 无用例。退出码取自 src/exit_codes.h（不改该文件）。
//
// GPU 用例须真实后端（设计 §7 / verification.md）：本文件打印设备名与
// deviceKey，设备不可用的用例走设备工厂注入缝，不做 CPU 回退。
//
// 断言口径（设计 §10 / N25）：不断言 message 文本；断言 code/stage/计数。
// 计数口径（§2.6 / pipeline.hpp）：compileCount 只在真正发起编译时 +1（编译
// 失败也算）；hitCount 只在命中时 +1；被拒的调用（设备不可用、重复宏 key）
// 两个计数器都不动。
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"

#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::Access;
using rt::BatchId;
using rt::BatchInfo;
using rt::BufferDesc;
using rt::BufferId;
using rt::Bytes;
using rt::CompileOptions;
using rt::Device;
using rt::Dispatch;
using rt::Kernel;
using rt::KernelArgDesc;
using rt::QueueId;
using rt::Status;

const char* kTask = "runtime_e03_selftest";

// 块大小：8192 B（2048 个 uint32）。几何用例写 out[gid]=1000+gid（20 线程），
// 其余用例只用前几个字；清零块后任何残留写入都能被断言发现。
constexpr Bytes kBlockBytes = 8192;
constexpr std::size_t kWordsPerBlock = static_cast<std::size_t>(kBlockBytes / sizeof(std::uint32_t));

// ---- 测试内核源码（内嵌；全部唯一函数名，编译选项走默认值除非用例另给） ----

// 用例 1/2/3/9 的公共形状：tid==0 写结果字。111/222 两变体必须等长
//（static_assert 把「等长」钉成编译期事实：键只差源码内容这一处）。
constexpr const char* kE03HitMsl = R"METAL(
kernel void rt_e03_hit_kernel(device volatile uint* out [[buffer(0)]],
                              uint gid [[thread_position_in_threadgroup]]) {
    if (gid == 0) { out[1] = 1234; }
}
)METAL";

constexpr const char* kE03SrcAMsl = R"METAL(
kernel void rt_e03_src_kernel(device volatile uint* out [[buffer(0)]],
                              uint gid [[thread_position_in_threadgroup]]) {
    if (gid == 0) { out[1] = 111; }
}
)METAL";

constexpr const char* kE03SrcBMsl = R"METAL(
kernel void rt_e03_src_kernel(device volatile uint* out [[buffer(0)]],
                              uint gid [[thread_position_in_threadgroup]]) {
    if (gid == 0) { out[1] = 222; }
}
)METAL";
static_assert(sizeof(kE03SrcAMsl) == sizeof(kE03SrcBMsl), "源变体必须等长（键只差内容）");

constexpr const char* kE03OptMsl = R"METAL(
kernel void rt_e03_opt_kernel(device volatile uint* out [[buffer(0)]],
                              uint gid [[thread_position_in_threadgroup]]) {
    if (gid == 0) { out[1] = 5000; }
}
)METAL";

// 用例 4：宏 A 决定输出值；无宏时写 7。dispatch 后读 out[0] 就能看到
//「编译产物真的随宏变」，不只是键变。
constexpr const char* kE03MacroMsl = R"METAL(
kernel void rt_e03_macro_kernel(device volatile uint* out [[buffer(0)]],
                                uint gid [[thread_position_in_threadgroup]]) {
#ifdef A
    out[gid] = A;
#else
    out[gid] = 7;
#endif
}
)METAL";

// 用例 5：按线程号写 1000+gid；同键内核用两种几何跑（8 / 20 线程）。
constexpr const char* kE03ShapeMsl = R"METAL(
kernel void rt_e03_shape_kernel(device volatile uint* out [[buffer(0)]],
                                uint gid [[thread_position_in_threadgroup]]) {
    out[gid] = 1000 + gid;
}
)METAL";

// 用例 6：形状特化写进宏 RT_TILE；2/4 两档输出不同。
constexpr const char* kE03TileMsl = R"METAL(
kernel void rt_e03_tile_kernel(device volatile uint* out [[buffer(0)]],
                               uint gid [[thread_position_in_threadgroup]]) {
#ifdef RT_TILE
    out[gid] = RT_TILE;
#else
    out[gid] = 0;
#endif
}
)METAL";

// 用例 9：与直编 rt::detail::compileKernel 对照的内核（16 线程写 3000+gid）。
constexpr const char* kE03DirectMsl = R"METAL(
kernel void rt_e03_direct_kernel(device volatile uint* out [[buffer(0)]],
                                 uint gid [[thread_position_in_threadgroup]]) {
    out[gid] = 3000 + gid;
}
)METAL";

// 用例 8a：语法错误源码（缺右括号与分号），newLibraryWithSource 必然失败。
constexpr const char* kE03BrokenMsl = R"METAL(
kernel void rt_e03_broken_kernel(device volatile uint* out [[buffer(0)]] {
    out[1] = 1;
}
)METAL";

// 用例 8b：源码里只有 rt_e03_actual_kernel；get 传不存在的函数名。
constexpr const char* kE03ActualMsl = R"METAL(
kernel void rt_e03_actual_kernel(device volatile uint* out [[buffer(0)]],
                                 uint gid [[thread_position_in_threadgroup]]) {
    if (gid == 0) { out[1] = 42; }
}
)METAL";

// 用例 8c：自旋核（与 test_support 的 rt_spin_kernel 同语义）：纯有界自旋到
// cap=600000000 后写完成标记（words[1]=42）与自旋次数（words[2]，恰为 cap）。
// 只为制造一段确定的在途窗口，验证 invalidate 后在途批次照常完成回收。
constexpr const char* kE03SpinMsl = R"METAL(
kernel void rt_e03_spin_kernel(device volatile uint* words [[buffer(0)]],
                               uint tid [[thread_position_in_threadgroup]]) {
    uint64_t acc = 0;
    uint64_t spins = 0;
    const uint64_t cap = 600000000ull;
    while (true) {
        acc += (uint64_t)words[0];
        spins += 1;
        if (spins >= cap) break;
    }
    if (tid == 0) {
        words[1] = 42;
        words[2] = (uint)spins;
    }
}
)METAL";

// 自旋次数恰为 kSpinCap（600000000 < 2^32，uint 装得下）。
constexpr std::uint64_t kE03SpinCap = 600000000ull;

// ---- 断言与共享上下文 -------------------------------------------------

bool check(bool ok, const std::string& what, std::string& failure) {
    if (!ok) {
        if (failure.empty()) failure = what;
        return false;
    }
    return true;
}

// 错误状态断言 code + stage（expectedStage 为 nullptr 时不校验 stage——
// 成功状态 ok() 不填 stage，对 Ok 只断 code）。
bool checkStatus(const Status& s, Status::Code expected, const char* expectedStage,
                 const std::string& what, std::string& failure) {
    if (s.code != expected) {
        failure = what + ": expected code=" + std::to_string(static_cast<int>(expected)) +
                  " got=" + std::to_string(static_cast<int>(s.code)) + ": " + s.message;
        return false;
    }
    if (expectedStage != nullptr && s.stage != expectedStage) {
        failure = what + ": expected stage=" + expectedStage + " got=" + s.stage;
        return false;
    }
    return true;
}

// 每个用例各自建一套设备 / 池 / 队列 / 缓存（用例之间互不影响计数）。
//
// 成员声明顺序不得调整：device → pool → queues → cache → 三个测试内核，
// 析构按逆序进行（内核与缓存先于队列先于池先于设备释放）；缓存持 Device&
//，必须先于 device 析构（§3.4 析构顺序）。带自旋核的用例等真实完成后才
// 出作用域（§6）。
struct Fixture {
    Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    Kernel spinKernel;   // 测试支撑直编（不经缓存；本文件多数用例用不到）
    Kernel quickKernel;  // 立即完成核
    Kernel copyKernel;   // 拷贝结果字核

    Fixture()
        : pool(device), queues(device, pool), cache(device) {
        rt::test_support::compileSpinKernel(device, spinKernel, kTask);
        rt::test_support::compileQuickKernel(device, quickKernel, kTask);
        rt::test_support::compileCopyWordKernel(device, copyKernel, kTask);
    }
};

struct Block {
    BufferId id = 0;
    void* cpu = nullptr;
    std::uint32_t* words = nullptr;  // Shared 内存按 uint32 读
};

bool allocateBlock(Fixture& f, Block& out, std::string& failure) {
    BufferDesc desc;
    desc.bytes = kBlockBytes;
    desc.access = Access::ReadWrite;
    Bytes gotBytes = 0;
    const Status s = f.pool.allocate(desc, out.id, out.cpu, gotBytes, kTask);
    if (!checkStatus(s, Status::Code::Ok, nullptr, "allocate", failure)) return false;
    if (!check(out.id != 0 && out.cpu != nullptr, "allocate returned null block", failure)) {
        return false;
    }
    out.words = static_cast<std::uint32_t*>(out.cpu);
    for (std::size_t i = 0; i < kWordsPerBlock; ++i) out.words[i] = 0;
    return true;
}

// 单线程 / n 线程的 dispatch 几何（几何是提交期参数，不进缓存键，设计 G9）。
Dispatch gridDispatch(std::uint32_t threads) {
    Dispatch dispatch;
    dispatch.groupsPerGrid[0] = 1;
    dispatch.groupsPerGrid[1] = 1;
    dispatch.groupsPerGrid[2] = 1;
    dispatch.threadsPerGroup[0] = threads;
    dispatch.threadsPerGroup[1] = 1;
    dispatch.threadsPerGroup[2] = 1;
    return dispatch;
}

KernelArgDesc bufferArg(BufferId id, Access access) {
    KernelArgDesc arg;
    arg.kind = KernelArgDesc::Kind::BufferRef;
    arg.buffer = id;
    arg.access = access;
    return arg;
}

// 提交 + 等真实完成（快核；自旋核的等待在用例 8 里单独写）。成功状态不校验
// stage（ok() 不填）。
bool dispatchAndWait(Fixture& f, const Kernel& kernel, const std::vector<KernelArgDesc>& args,
                     const Dispatch& dispatch, const std::string& what, std::string& failure) {
    BatchId batch = 0;
    const Status s = f.queues.submit(1, args, kernel, dispatch, batch, kTask);
    if (!checkStatus(s, Status::Code::Ok, nullptr, what + " submit", failure)) return false;
    BatchInfo info;
    const Status w = f.queues.wait(batch, rt::test_support::kCompletionWaitMs, info);
    if (!checkStatus(w, Status::Code::Ok, nullptr, what + " wait", failure)) return false;
    return true;
}

// ---- 用例 1：hit_no_recompile -----------------------------------------

bool runHitNoRecompile(std::string& failure) {
    Fixture f;
    const CompileOptions opts;
    const std::string name = "rt_e03_hit_kernel";

    Kernel k1;
    const Status s1 = f.cache.get(kE03HitMsl, name, opts, k1);
    if (!checkStatus(s1, Status::Code::Ok, nullptr, "first get", failure)) return false;
    if (!check(static_cast<bool>(k1), "first get returned empty kernel", failure)) return false;
    if (!check(f.cache.compileCount() == 1 && f.cache.hitCount() == 0,
               "first get: expected compile=1 hit=0", failure)) return false;

    Kernel k2;
    const Status s2 = f.cache.get(kE03HitMsl, name, opts, k2);
    if (!checkStatus(s2, Status::Code::Ok, nullptr, "second get", failure)) return false;
    if (!check(static_cast<bool>(k2), "second get returned empty kernel", failure)) return false;
    // 同键第二次：compileCount 不变、hitCount +1（设计 §10.3 用例 1）。
    if (!check(f.cache.compileCount() == 1 && f.cache.hitCount() == 1,
               "second get: expected compile=1 hit=1", failure)) return false;

    // 第二次返回的内核必须真的可用：dispatch 后读到结果字 1234。
    Block b;
    if (!allocateBlock(f, b, failure)) return false;
    if (!dispatchAndWait(f, k2, {bufferArg(b.id, Access::ReadWrite)}, gridDispatch(1),
                         "cached kernel", failure)) {
        return false;
    }
    return check(b.words[1] == 1234, "cached kernel wrote wrong result word", failure);
}

// ---- 用例 2：source_change_rebuilds -----------------------------------

bool runSourceChangeRebuilds(std::string& failure) {
    Fixture f;
    const CompileOptions opts;
    const std::string name = "rt_e03_src_kernel";

    Kernel kA;
    if (!checkStatus(f.cache.get(kE03SrcAMsl, name, opts, kA), Status::Code::Ok, nullptr,
                     "get variant A", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1, "variant A: expected compile=1", failure)) {
        return false;
    }

    Kernel kB;
    if (!checkStatus(f.cache.get(kE03SrcBMsl, name, opts, kB), Status::Code::Ok, nullptr,
                     "get variant B", failure)) {
        return false;
    }
    // 源码变体 → 键变 → 重建（+1）；编译失败才 +1 的口径在这里同样成立：
    // 这次是真编译（键不同、缓存里没有）。
    if (!check(f.cache.compileCount() == 2 && f.cache.hitCount() == 0,
               "variant B: expected compile=2 hit=0", failure)) return false;

    // 两个键并存：再取 A 命中，不再编译。
    Kernel kA2;
    if (!checkStatus(f.cache.get(kE03SrcAMsl, name, opts, kA2), Status::Code::Ok, nullptr,
                     "re-get variant A", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 2 && f.cache.hitCount() == 1,
               "re-get variant A: expected compile=2 hit=1", failure)) return false;

    // 两个内核各自跑一遍，输出随源码变体走（111 / 222）。
    Block bA;
    if (!allocateBlock(f, bA, failure)) return false;
    if (!dispatchAndWait(f, kA, {bufferArg(bA.id, Access::ReadWrite)}, gridDispatch(1),
                         "variant A kernel", failure)) {
        return false;
    }
    if (!check(bA.words[1] == 111, "variant A wrote wrong result", failure)) return false;

    Block bB;
    if (!allocateBlock(f, bB, failure)) return false;
    if (!dispatchAndWait(f, kB, {bufferArg(bB.id, Access::ReadWrite)}, gridDispatch(1),
                         "variant B kernel", failure)) {
        return false;
    }
    return check(bB.words[1] == 222, "variant B wrote wrong result", failure);
}

// ---- 用例 3：option_change_rebuilds -----------------------------------

bool runOptionChangeRebuilds(std::string& failure) {
    Fixture f;
    const std::string name = "rt_e03_opt_kernel";

    // SDK 枚举值（证据：MTLMathMode{Safe=0,Relaxed=1,Fast=2}、
    // MTLMathFloatingPointFunctions{Fast=0,Precise=1}、
    // MTLLibraryOptimizationLevel{Default=0,Size=1}；0 = 不设置用系统默认）。
    const CompileOptions base;
    Kernel k0;
    if (!checkStatus(f.cache.get(kE03OptMsl, name, base, k0), Status::Code::Ok, nullptr,
                     "get base options", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1, "base: expected compile=1", failure)) return false;

    CompileOptions relaxed = base;
    relaxed.mathMode = 1;  // MTLMathModeRelaxed（macOS 15+）
    if (!checkStatus(f.cache.get(kE03OptMsl, name, relaxed, k0), Status::Code::Ok, nullptr,
                     "get mathMode=1", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 2, "mathMode=1: expected compile=2", failure)) {
        return false;
    }

    CompileOptions fast = base;
    fast.mathMode = 2;  // MTLMathModeFast（macOS 15+）
    if (!checkStatus(f.cache.get(kE03OptMsl, name, fast, k0), Status::Code::Ok, nullptr,
                     "get mathMode=2", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 3, "mathMode=2: expected compile=3", failure)) {
        return false;
    }

    CompileOptions precise = base;
    precise.mathFloatingPointFunctions = 1;  // MTLMathFloatingPointFunctionsPrecise
    if (!checkStatus(f.cache.get(kE03OptMsl, name, precise, k0), Status::Code::Ok, nullptr,
                     "get mathFPF=1", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 4, "mathFPF=1: expected compile=4", failure)) {
        return false;
    }

    CompileOptions sized = base;
    sized.optimizationLevel = 1;  // MTLLibraryOptimizationLevelSize
    if (!checkStatus(f.cache.get(kE03OptMsl, name, sized, k0), Status::Code::Ok, nullptr,
                     "get optimizationLevel=1", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 5, "optimizationLevel=1: expected compile=5", failure)) {
        return false;
    }

    CompileOptions fastMath = base;
    fastMath.fastMathEnabled = true;  // fastMathEnabled 恒显式设置，false→true 是键变化
    if (!checkStatus(f.cache.get(kE03OptMsl, name, fastMath, k0), Status::Code::Ok, nullptr,
                     "get fastMathEnabled=true", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 6, "fastMathEnabled=true: expected compile=6", failure)) {
        return false;
    }

    // 改回已编译过的选项组合 → 命中（每个字段都进键，改回即同键）。
    Kernel kRelaxed;
    if (!checkStatus(f.cache.get(kE03OptMsl, name, relaxed, kRelaxed), Status::Code::Ok, nullptr,
                     "re-get mathMode=1", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 6 && f.cache.hitCount() == 1,
               "re-get mathMode=1: expected compile=6 hit=1", failure)) return false;
    return true;
}

// ---- 用例 4：macro_change_rebuilds ------------------------------------

bool runMacroChangeRebuilds(std::string& failure) {
    Fixture f;
    const std::string name = "rt_e03_macro_kernel";
    const auto oneArg = [](const Block& b) {
        return std::vector<KernelArgDesc>{bufferArg(b.id, Access::ReadWrite)};
    };

    // 无宏 → out==7。
    const CompileOptions none;
    Kernel kNone;
    if (!checkStatus(f.cache.get(kE03MacroMsl, name, none, kNone), Status::Code::Ok, nullptr,
                     "get without macros", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1, "no macros: expected compile=1", failure)) {
        return false;
    }
    Block b0;
    if (!allocateBlock(f, b0, failure)) return false;
    if (!dispatchAndWait(f, kNone, oneArg(b0), gridDispatch(1), "no-macro kernel", failure)) {
        return false;
    }
    if (!check(b0.words[0] == 7, "no-macro kernel wrote wrong value", failure)) return false;

    // 宏 A=1 → 重建且输出 1（编译产物真的随宏变）。
    CompileOptions a1;
    a1.preprocessorMacros = {{"A", "1"}};
    Kernel kA1;
    if (!checkStatus(f.cache.get(kE03MacroMsl, name, a1, kA1), Status::Code::Ok, nullptr,
                     "get A=1", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 2, "A=1: expected compile=2", failure)) return false;
    Block b1;
    if (!allocateBlock(f, b1, failure)) return false;
    if (!dispatchAndWait(f, kA1, oneArg(b1), gridDispatch(1), "A=1 kernel", failure)) {
        return false;
    }
    if (!check(b1.words[0] == 1, "A=1 kernel wrote wrong value", failure)) return false;

    // 宏 A=2 → 再重建且输出 2。
    CompileOptions a2;
    a2.preprocessorMacros = {{"A", "2"}};
    Kernel kA2;
    if (!checkStatus(f.cache.get(kE03MacroMsl, name, a2, kA2), Status::Code::Ok, nullptr,
                     "get A=2", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 3, "A=2: expected compile=3", failure)) return false;
    Block b2;
    if (!allocateBlock(f, b2, failure)) return false;
    if (!dispatchAndWait(f, kA2, oneArg(b2), gridDispatch(1), "A=2 kernel", failure)) {
        return false;
    }
    if (!check(b2.words[0] == 2, "A=2 kernel wrote wrong value", failure)) return false;

    // 多宏：{A=1,B=2} 与 {B=2,A=1} 同键（宏按 (key,value) 排序后进键，顺序无关）。
    CompileOptions ab1;
    ab1.preprocessorMacros = {{"A", "1"}, {"B", "2"}};
    if (!checkStatus(f.cache.get(kE03MacroMsl, name, ab1, kA1), Status::Code::Ok, nullptr,
                     "get A=1,B=2", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 4, "A=1,B=2: expected compile=4", failure)) {
        return false;
    }
    CompileOptions ab2;
    ab2.preprocessorMacros = {{"B", "2"}, {"A", "1"}};
    Kernel kAb;
    if (!checkStatus(f.cache.get(kE03MacroMsl, name, ab2, kAb), Status::Code::Ok, nullptr,
                     "get B=2,A=1", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 4 && f.cache.hitCount() == 1,
               "B=2,A=1: expected compile=4 hit=1 (macro order must not matter)", failure)) {
        return false;
    }

    // 重复宏 key 拒收：InvalidArgument(stage=pipeline)、不编译、不入缓存、
    // 两个计数器都不动（pipeline.hpp 契约）。
    CompileOptions dup;
    dup.preprocessorMacros = {{"A", "1"}, {"A", "2"}};
    Kernel kDup;
    const uint64_t cBefore = f.cache.compileCount();
    const uint64_t hBefore = f.cache.hitCount();
    const Status sd = f.cache.get(kE03MacroMsl, name, dup, kDup);
    if (!checkStatus(sd, Status::Code::InvalidArgument, "pipeline", "duplicate macro key",
                     failure)) {
        return false;
    }
    if (!check(!static_cast<bool>(kDup), "duplicate macro key returned a kernel", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == cBefore && f.cache.hitCount() == hBefore,
               "duplicate macro key changed counters", failure)) return false;
    return true;
}

// ---- 用例 5：shape_via_grid_not_recompile -----------------------------

bool runShapeViaGrid(std::string& failure) {
    Fixture f;
    const CompileOptions opts;
    const std::string name = "rt_e03_shape_kernel";

    Kernel k1;
    if (!checkStatus(f.cache.get(kE03ShapeMsl, name, opts, k1), Status::Code::Ok, nullptr,
                     "get shape kernel", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1, "shape kernel: expected compile=1", failure)) {
        return false;
    }

    // 几何一：8 线程。只写 out[0..7]，out[8] 起不得被动。
    Block b1;
    if (!allocateBlock(f, b1, failure)) return false;
    if (!dispatchAndWait(f, k1, {bufferArg(b1.id, Access::ReadWrite)}, gridDispatch(8),
                         "8-thread dispatch", failure)) {
        return false;
    }
    if (!check(b1.words[7] == 1007, "8-thread: out[7] wrong", failure)) return false;
    if (!check(b1.words[8] == 0, "8-thread: out[8] was written (geometry leaked)", failure)) {
        return false;
    }

    // 同键再取：命中、不编译。
    Kernel k2;
    if (!checkStatus(f.cache.get(kE03ShapeMsl, name, opts, k2), Status::Code::Ok, nullptr,
                     "re-get shape kernel", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1 && f.cache.hitCount() == 1,
               "re-get shape kernel: expected compile=1 hit=1", failure)) return false;

    // 几何二：20 线程，同一（命中拿到的）内核。计数不动（G9：几何不进键），
    // out[0..19] 全对、out[20] 起不得被动。
    Block b2;
    if (!allocateBlock(f, b2, failure)) return false;
    if (!dispatchAndWait(f, k2, {bufferArg(b2.id, Access::ReadWrite)}, gridDispatch(20),
                         "20-thread dispatch", failure)) {
        return false;
    }
    if (!check(b2.words[19] == 1019, "20-thread: out[19] wrong", failure)) return false;
    if (!check(b2.words[20] == 0, "20-thread: out[20] was written (geometry leaked)", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1,
               "two geometries must not recompile (shape must not enter the key)", failure)) {
        return false;
    }
    return true;
}

// ---- 用例 6：shape_specialized_via_macro ------------------------------

bool runShapeSpecializedViaMacro(std::string& failure) {
    Fixture f;
    const std::string name = "rt_e03_tile_kernel";

    // 特化写进宏 → 进键：RT_TILE=2 / 4 各自重建、输出不同。
    CompileOptions t2;
    t2.preprocessorMacros = {{"RT_TILE", "2"}};
    Kernel k2t;
    if (!checkStatus(f.cache.get(kE03TileMsl, name, t2, k2t), Status::Code::Ok, nullptr,
                     "get RT_TILE=2", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1, "RT_TILE=2: expected compile=1", failure)) {
        return false;
    }
    Block b2;
    if (!allocateBlock(f, b2, failure)) return false;
    if (!dispatchAndWait(f, k2t, {bufferArg(b2.id, Access::ReadWrite)}, gridDispatch(1),
                         "RT_TILE=2 kernel", failure)) {
        return false;
    }
    if (!check(b2.words[0] == 2, "RT_TILE=2 kernel wrote wrong value", failure)) return false;

    CompileOptions t4;
    t4.preprocessorMacros = {{"RT_TILE", "4"}};
    Kernel k4t;
    if (!checkStatus(f.cache.get(kE03TileMsl, name, t4, k4t), Status::Code::Ok, nullptr,
                     "get RT_TILE=4", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 2, "RT_TILE=4: expected compile=2", failure)) {
        return false;
    }
    Block b4;
    if (!allocateBlock(f, b4, failure)) return false;
    if (!dispatchAndWait(f, k4t, {bufferArg(b4.id, Access::ReadWrite)}, gridDispatch(1),
                         "RT_TILE=4 kernel", failure)) {
        return false;
    }
    if (!check(b4.words[0] == 4, "RT_TILE=4 kernel wrote wrong value", failure)) return false;
    return true;
}

// ---- 用例 7：make_key_device_isolation --------------------------------

bool isLowerHex(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
        if (std::tolower(static_cast<unsigned char>(c)) != c) return false;  // 拒大写
    }
    return true;
}

bool runMakeKeyDeviceIsolation(std::string& failure) {
    // 纯函数：不碰设备（设计 F3）。直接调 pipeline.hpp 声明的 rt::detail::makeKey。
    const CompileOptions base;
    const std::string key0 = rt::detail::makeKey("dev-a", "n", "src", base);

    // 同输入两次同键。
    if (!check(rt::detail::makeKey("dev-a", "n", "src", base) == key0,
               "makeKey is not deterministic for identical input", failure)) return false;

    // 设备隔离：不同 deviceKey → 不同键。
    if (!check(rt::detail::makeKey("dev-b", "n", "src", base) != key0,
               "deviceKey does not affect the key", failure)) return false;

    // 其余成分各自进键。
    if (!check(rt::detail::makeKey("dev-a", "m", "src", base) != key0,
               "kernelName does not affect the key", failure)) return false;
    if (!check(rt::detail::makeKey("dev-a", "n", "src2", base) != key0,
               "kernelSource does not affect the key", failure)) return false;
    CompileOptions lang = base;
    lang.languageVersion = 131072;  // MTLLanguageVersion3_0
    if (!check(rt::detail::makeKey("dev-a", "n", "src", lang) != key0,
               "languageVersion does not affect the key", failure)) return false;
    CompileOptions mm = base;
    mm.mathMode = 1;
    if (!check(rt::detail::makeKey("dev-a", "n", "src", mm) != key0,
               "mathMode does not affect the key", failure)) return false;
    CompileOptions fpf = base;
    fpf.mathFloatingPointFunctions = 1;
    if (!check(rt::detail::makeKey("dev-a", "n", "src", fpf) != key0,
               "mathFloatingPointFunctions does not affect the key", failure)) return false;
    CompileOptions ol = base;
    ol.optimizationLevel = 1;
    if (!check(rt::detail::makeKey("dev-a", "n", "src", ol) != key0,
               "optimizationLevel does not affect the key", failure)) return false;
    CompileOptions fm = base;
    fm.fastMathEnabled = true;
    if (!check(rt::detail::makeKey("dev-a", "n", "src", fm) != key0,
               "fastMathEnabled does not affect the key", failure)) return false;

    // 宏：(key,value) 排序后进键 → 顺序无关；值变 → 键变。
    CompileOptions ab1;
    ab1.preprocessorMacros = {{"A", "1"}, {"B", "2"}};
    CompileOptions ab2;
    ab2.preprocessorMacros = {{"B", "2"}, {"A", "1"}};
    if (!check(rt::detail::makeKey("dev-a", "n", "src", ab1) == rt::detail::makeKey("dev-a", "n", "src", ab2),
               "macro order affects the key (must be sorted)", failure)) return false;
    CompileOptions a1;
    a1.preprocessorMacros = {{"A", "1"}};
    CompileOptions a2;
    a2.preprocessorMacros = {{"A", "2"}};
    if (!check(rt::detail::makeKey("dev-a", "n", "src", a1) != rt::detail::makeKey("dev-a", "n", "src", a2),
               "macro value does not affect the key", failure)) return false;

    // 键形状：完整 SHA-256 摘要渲染成 64 个小写 hex 字符（口径以 pipeline.hpp
    // 注释为准）。
    if (!check(key0.size() == 64, "key length is not 64 hex chars: " + std::to_string(key0.size()),
               failure)) {
        return false;
    }
    return check(isLowerHex(key0), "key is not lowercase hex: " + key0, failure);
}

// ---- 用例 8：pipeline_nil_no_cache ------------------------------------

bool runPipelineNilNoCache(std::string& failure) {
    Fixture f;
    const CompileOptions opts;

    // a. 坏源码：InvalidArgument(stage=pipeline)、out 置空、真发起编译所以
    //    compileCount +1；不缓存 → 再取再失败再 +1（每次失败都编译）。
    Kernel bad;
    if (!checkStatus(f.cache.get(kE03BrokenMsl, "rt_e03_broken_kernel", opts, bad),
                     Status::Code::InvalidArgument, "pipeline", "broken source (1st)", failure)) {
        return false;
    }
    if (!check(!static_cast<bool>(bad), "broken source returned a kernel", failure)) return false;
    if (!check(f.cache.compileCount() == 1 && f.cache.hitCount() == 0,
               "broken source (1st): expected compile=1 hit=0", failure)) return false;
    Kernel bad2;
    if (!checkStatus(f.cache.get(kE03BrokenMsl, "rt_e03_broken_kernel", opts, bad2),
                     Status::Code::InvalidArgument, "pipeline", "broken source (2nd)", failure)) {
        return false;
    }
    if (!check(!static_cast<bool>(bad2), "broken source (2nd) returned a kernel", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 2 && f.cache.hitCount() == 0,
               "broken source (2nd): expected compile=2 hit=0 (failures must not be cached)",
               failure)) {
        return false;
    }

    // b. 缺函数名：好源码 + 不存在的内核名 → 同样 InvalidArgument、+1、不入缓存。
    Kernel miss;
    if (!checkStatus(f.cache.get(kE03ActualMsl, "rt_e03_missing_kernel", opts, miss),
                     Status::Code::InvalidArgument, "pipeline", "missing function name",
                     failure)) {
        return false;
    }
    if (!check(!static_cast<bool>(miss), "missing function name returned a kernel", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 3 && f.cache.hitCount() == 0,
               "missing function name: expected compile=3 hit=0", failure)) return false;

    // c. invalidate 与在途批次（约 14 s：自旋核转到上界后完成）。
    Kernel spin;
    if (!checkStatus(f.cache.get(kE03SpinMsl, "rt_e03_spin_kernel", opts, spin), Status::Code::Ok,
                     nullptr, "get spin kernel", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 4, "spin kernel: expected compile=4", failure)) {
        return false;
    }

    Block b;
    if (!allocateBlock(f, b, failure)) return false;
    BatchId batch = 0;
    const Status s = f.queues.submit(1, {bufferArg(b.id, Access::ReadWrite)}, spin,
                                     gridDispatch(1), batch, kTask);
    if (!checkStatus(s, Status::Code::Ok, nullptr, "spin submit", failure)) return false;
    // 在途证明：提交返回、回调未到（自旋 ≥10 s），池在途计数恰为 1。
    if (!check(f.pool.stats().inFlightCount == 1,
               "spin batch is not in flight (inFlightCount != 1)", failure)) return false;

    // 在途时 invalidate → Ok；同键再 get → 真重编（+1）；旧批的完成回调
    // 不受影响（Kernel 是共享句柄，设计 §1.3）。
    if (!checkStatus(f.cache.invalidate("rt_e03_spin_kernel"), Status::Code::Ok, nullptr,
                     "invalidate in-flight name", failure)) {
        return false;
    }
    Kernel spin2;
    if (!checkStatus(f.cache.get(kE03SpinMsl, "rt_e03_spin_kernel", opts, spin2), Status::Code::Ok,
                     nullptr, "re-get spin kernel after invalidate", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 5 && f.cache.hitCount() == 0,
               "after invalidate: expected compile=5 hit=0 (recompiled)", failure)) return false;

    // invalidate 不存在的名字：幂等返 Ok、计数不动。
    if (!checkStatus(f.cache.invalidate("rt_e03_missing_kernel"), Status::Code::Ok, nullptr,
                     "invalidate unknown name", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 5, "unknown-name invalidate changed counters", failure)) {
        return false;
    }

    // 等真实完成（60 s 超时，上界墙钟约 14 s 的 3 倍）：旧批照常完成、回收。
    BatchInfo info;
    const Status w = f.queues.wait(batch, rt::test_support::kCompletionWaitMs, info);
    if (!checkStatus(w, Status::Code::Ok, nullptr, "spin wait", failure)) return false;
    if (!check(info.finished && info.state == rt::BatchState::Completed,
               "in-flight batch did not complete normally after invalidate", failure)) {
        return false;
    }
    if (!check(f.pool.stats().inFlightCount == 0,
               "in-flight count did not return to zero after completion", failure)) return false;
    // 自旋核的落盘值：完成标记 42、自旋次数恰为 cap。
    if (!check(b.words[1] == rt::test_support::kCompletedMarker,
               "spin completion marker wrong", failure)) return false;
    return check(static_cast<std::uint64_t>(b.words[2]) == kE03SpinCap,
                 "spin count is not the cap", failure);
}

// ---- 用例 9：cache_equals_direct_compile ------------------------------

bool runCacheEqualsDirectCompile(std::string& failure) {
    Fixture f;
    const CompileOptions opts;
    const std::string name = "rt_e03_direct_kernel";

    Kernel k1;
    if (!checkStatus(f.cache.get(kE03DirectMsl, name, opts, k1), Status::Code::Ok, nullptr,
                     "get via cache", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1 && f.cache.hitCount() == 0,
               "get via cache: expected compile=1 hit=0", failure)) return false;

    // 直编同一源码（rt::detail::compileKernel 是 PipelineCache 与测试支撑共用的例程），
    // 再经 test_support_access::makeKernel 装成 Kernel。
    std::shared_ptr<void> handle;
    const Status ds = rt::detail::compileKernel(f.device, kE03DirectMsl, name, opts, handle, kTask,
                                                nullptr);
    if (!checkStatus(ds, Status::Code::Ok, nullptr, "direct compile", failure)) return false;
    if (!check(handle != nullptr, "direct compile returned empty handle", failure)) return false;
    const Kernel k2 = rt::test_support_access::makeKernel(handle);
    if (!check(static_cast<bool>(k2), "makeKernel returned empty kernel", failure)) return false;
    // 直编不进缓存、计数不动。
    if (!check(f.cache.compileCount() == 1 && f.cache.hitCount() == 0,
               "direct compile must not touch cache counters", failure)) return false;

    // 两个内核各跑一遍 16 线程，输出逐字相同。
    Block b1;
    if (!allocateBlock(f, b1, failure)) return false;
    if (!dispatchAndWait(f, k1, {bufferArg(b1.id, Access::ReadWrite)}, gridDispatch(16),
                         "cached kernel", failure)) {
        return false;
    }
    Block b2;
    if (!allocateBlock(f, b2, failure)) return false;
    if (!dispatchAndWait(f, k2, {bufferArg(b2.id, Access::ReadWrite)}, gridDispatch(16),
                         "direct kernel", failure)) {
        return false;
    }
    for (std::size_t i = 0; i < kWordsPerBlock; ++i) {
        if (b1.words[i] != b2.words[i]) {
            failure = "cached and direct kernels differ at word " + std::to_string(i);
            return false;
        }
    }
    if (!check(b1.words[15] == 3015, "kernel wrote wrong value at out[15]", failure)) {
        return false;
    }

    // 缓存语义自证：同键再取命中（直编期间缓存没被碰过）。
    Kernel k3;
    if (!checkStatus(f.cache.get(kE03DirectMsl, name, opts, k3), Status::Code::Ok, nullptr,
                     "re-get via cache", failure)) {
        return false;
    }
    return check(f.cache.compileCount() == 1 && f.cache.hitCount() == 1,
                 "re-get via cache: expected compile=1 hit=1", failure);
}

// ---- 用例 10：get_on_unavailable_device（主管追加） --------------------

bool runGetOnUnavailableDevice(std::string& failure) {
    // 设备工厂注入缝造不可用设备（与 E02 用例 8 同一手段，§7）。
    Device badDevice(::sysconf_page_size, []() -> void* { return nullptr; });
    if (!check(!badDevice.available(), "bad device unexpectedly available", failure)) return false;
    if (!check(!badDevice.reason().empty(), "bad device reason is empty", failure)) return false;

    rt::PipelineCache cache(badDevice);
    const CompileOptions opts;
    Kernel out;
    const Status s = cache.get(kE03HitMsl, "rt_e03_hit_kernel", opts, out);
    if (!checkStatus(s, Status::Code::DeviceLost, "pipeline", "get on unavailable device",
                     failure)) {
        return false;
    }
    if (!check(!static_cast<bool>(out), "get on unavailable device returned a kernel", failure)) {
        return false;
    }
    // 设备检查在最前、被拒调用不计数（DeviceLost 早退，§2.6）。
    if (!check(cache.compileCount() == 0 && cache.hitCount() == 0,
               "rejected get changed counters", failure)) return false;
    if (!check(!s.retryable(), "DeviceLost must not be retryable", failure)) return false;

    // 直编同一例程在不可用设备上同样显式失败（compileKernel 契约：设备不可用
    // → DeviceLost(stage=pipeline)、outHandle 置空）。
    std::shared_ptr<void> handle;
    const Status ds = rt::detail::compileKernel(badDevice, kE03HitMsl, "rt_e03_hit_kernel", opts,
                                                handle, kTask, nullptr);
    if (!checkStatus(ds, Status::Code::DeviceLost, "pipeline",
                     "direct compile on unavailable device", failure)) {
        return false;
    }
    return check(handle == nullptr, "direct compile on unavailable device returned a handle",
                 failure);
}

// ---- 用例 11：invalid_utf8_input_rejected ------------------------------

// 非法 UTF-8 输入（源码 / 函数名 / 宏 value / 宏 key）在编译例程里于发起
// newLibraryWithSource 之前被拒 → InvalidArgument(stage=pipeline)、out 置空；
// compileCount 不动（§5.2：计真正发起编译的次数）、缓存不污染。
bool runInvalidUtf8InputRejected(std::string& failure) {
    Fixture f;
    const CompileOptions opts;
    const std::string name = "rt_e03_hit_kernel";

    // a. 合法源码先成功编译一次。
    Kernel valid;
    if (!checkStatus(f.cache.get(kE03HitMsl, name, opts, valid), Status::Code::Ok, nullptr,
                     "valid get", failure)) {
        return false;
    }
    if (!check(static_cast<bool>(valid), "valid get returned empty kernel", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1 && f.cache.hitCount() == 0,
               "valid get: expected compile=1 hit=0", failure)) {
        return false;
    }

    // b. 四种非法 UTF-8 输入逐次被拒；每次失败后 out 变空、计数器不动。
    const std::string badSource = std::string(kE03HitMsl) + "\xff";
    const std::string badName = "rt_e03_bad\xff_kernel";
    CompileOptions badValue;
    badValue.preprocessorMacros = {{"RT_E03_WIDTH", std::string("\xff")}};
    CompileOptions badKey;
    badKey.preprocessorMacros = {{std::string("\xff"), "1"}};
    const auto expectRejected = [&](const char* what, const std::string& source,
                                    const std::string& kernelName,
                                    const CompileOptions& options) {
        Kernel out = valid;  // 每次先把 out 设成 a 步的非空 Kernel，确认失败后被置空。
        const Status st = f.cache.get(source, kernelName, options, out);
        return checkStatus(st, Status::Code::InvalidArgument, "pipeline", what, failure) &&
               check(!static_cast<bool>(out), std::string(what) + ": out not cleared", failure) &&
               check(f.cache.compileCount() == 1 && f.cache.hitCount() == 0,
                     std::string(what) + ": expected compile=1 hit=0 (not attempted)", failure);
    };
    if (!expectRejected("invalid source", badSource, name, opts)) return false;
    if (!expectRejected("invalid function name", kE03HitMsl, badName, opts)) return false;
    if (!expectRejected("invalid macro value", kE03HitMsl, name, badValue)) return false;
    if (!expectRejected("invalid macro key", kE03HitMsl, name, badKey)) return false;

    // c. 同键再 get → 命中；换一个合法选项再 get → 真正编译 +1。失败没有污染缓存。
    Kernel k;
    if (!checkStatus(f.cache.get(kE03HitMsl, name, opts, k), Status::Code::Ok, nullptr,
                     "same key get after failures", failure)) {
        return false;
    }
    if (!check(f.cache.compileCount() == 1 && f.cache.hitCount() == 1,
               "same key get: expected compile=1 hit=1", failure)) {
        return false;
    }
    CompileOptions alt;
    alt.preprocessorMacros = {{"RT_E03_ALT", "1"}};
    if (!checkStatus(f.cache.get(kE03HitMsl, name, alt, k), Status::Code::Ok, nullptr,
                     "alt options get", failure)) {
        return false;
    }
    return check(f.cache.compileCount() == 2 && f.cache.hitCount() == 1,
                 "alt options get: expected compile=2 hit=1", failure);
}

// ---- 表驱动与入口 ------------------------------------------------------

struct Case {
    const char* name;
    bool usesGate;  // 1 = 等自旋核真实完成（约 14 s）
    bool (*run)(std::string&);
};

int g_failures = 0;
int g_ran = 0;

const Case kCases[] = {
    {"hit_no_recompile", false, runHitNoRecompile},
    {"source_change_rebuilds", false, runSourceChangeRebuilds},
    {"option_change_rebuilds", false, runOptionChangeRebuilds},
    {"macro_change_rebuilds", false, runMacroChangeRebuilds},
    {"shape_via_grid_not_recompile", false, runShapeViaGrid},
    {"shape_specialized_via_macro", false, runShapeSpecializedViaMacro},
    {"make_key_device_isolation", false, runMakeKeyDeviceIsolation},
    {"pipeline_nil_no_cache", true, runPipelineNilNoCache},
    {"cache_equals_direct_compile", false, runCacheEqualsDirectCompile},
    {"get_on_unavailable_device", false, runGetOnUnavailableDevice},
    {"invalid_utf8_input_rejected", false, runInvalidUtf8InputRejected},
};

}  // namespace

int main(int argc, char** argv) {
    // 真实后端证明（设计 §7 / verification.md）：打印设备名与 deviceKey。
    {
        Device probe;
        std::printf("device: name=%s key=%s available=%d\n", probe.deviceName().c_str(),
                    probe.deviceKey().c_str(), probe.available() ? 1 : 0);
    }

    std::vector<std::string> wanted;
    for (int i = 1; i < argc; ++i) wanted.emplace_back(argv[i]);
    if (!wanted.empty()) {
        for (const std::string& name : wanted) {
            bool known = false;
            for (const Case& c : kCases) {
                if (name == c.name) {
                    known = true;
                    break;
                }
            }
            if (!known) {
                std::printf("unknown case name: %s\n", name.c_str());
                return a04::kExitInvalidUsage;
            }
        }
    }

    for (const Case& c : kCases) {
        if (!wanted.empty()) {
            bool selected = false;
            for (const std::string& name : wanted) {
                if (name == c.name) {
                    selected = true;
                    break;
                }
            }
            if (!selected) continue;
        }

        std::string failure;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        const bool passed = c.run(failure);
        const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
        const double wall = std::chrono::duration<double>(t1 - t0).count();
        ++g_ran;
        if (passed) {
            std::printf("PASS %s gate=%d wall_seconds=%.3f\n", c.name, c.usesGate ? 1 : 0, wall);
        } else {
            ++g_failures;
            std::printf("FAIL %s gate=%d wall_seconds=%.3f: %s\n", c.name, c.usesGate ? 1 : 0,
                        wall, failure.c_str());
        }
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
