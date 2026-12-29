// tests/engine/qwen4exp_profile_test.cpp —— v2 埋点（QWEN4EXP_PROFILE）自测
// （qwen4exp_profile_selftest）。
//
// 覆盖：
//   A. 开关：未设 / "" / "0" / "false" / "off" → 关（零开销：所有 note 立即返回、
//      不产生事件/计数、dump 不写文件）；"1" / "counters" → Counters；"timeline" → Timeline。
//   B. 关态逐位不变：同一真实槽位分派（存储重读+驱逐+分波）在关态与 timeline 态下
//      输出 float 逐位相等（复用 storage 测试的合成 fixture 与逐位比较）。
//   C. counters 档：真实运行（slots=2 < 唯一专家 4 → 2 波、2 驱逐、12 次读）后快照
//      含预期计数：read_calls==12、read_bytes==4*b_l、content_hits/misses 自洽、
//      waves_total==2、slot_n_max==2、evictions==2；无事件行。
//   D. timeline 档：事件序列单调（t_ns 非降）、事件类型齐全（request_*/layer/wave/
//      budget/guard/fallback/submit/wait/counters）、JSON 可解析（python3 json.loads）。
//   E. 容量上限与采样率：CAP=8 → 只保留最近 8 条事件并计 dropped；RATE=4 → 每 4 条记 1 条。
//
// 退出码：0=全过、4=有失败。
#define main qwen4exp_storage_selftest_unused_main
#include "qwen4exp_storage_test.cpp"
#undef main

#include "qwen4exp_profile.hpp"

#include <sys/wait.h>

namespace {

void prof_report(const std::string& name, bool passed, const std::string& detail = "") {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_profile_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_profile_selftest] FAIL %s: %s\n", name.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

std::vector<std::string> readLines(const std::string& path) {
    std::vector<std::string> lines;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

std::uint64_t extractUint(const std::string& line, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    const std::size_t p = line.find(pat);
    if (p == std::string::npos) return 0;
    std::size_t i = p + pat.size();
    std::uint64_t v = 0;
    while (i < line.size() && line[i] >= '0' && line[i] <= '9') {
        v = v * 10 + static_cast<std::uint64_t>(line[i] - '0');
        ++i;
    }
    return v;
}

bool jsonParseOk(const std::string& path) {
    const std::string cmd =
        "python3 -c \"import json,sys\nfor l in open(sys.argv[1]): json.loads(l)\" '" + path +
        "' >/dev/null 2>&1";
    const int rc = std::system(cmd.c_str());
    return rc == 0;
}

std::string tmpOut(const char* tag) {
    return tempDir(tag) + "/prof.jsonl";
}

// A. 开关取值矩阵 + 关态零行为。
void test_switch_matrix_and_off_noop() {
    struct Case {
        const char* v;
        rt::qprof::Mode expect;
    };
    const Case cases[] = {{nullptr, rt::qprof::Mode::Off}, {"", rt::qprof::Mode::Off},
                          {"0", rt::qprof::Mode::Off},       {"false", rt::qprof::Mode::Off},
                          {"off", rt::qprof::Mode::Off},     {"1", rt::qprof::Mode::Counters},
                          {"counters", rt::qprof::Mode::Counters},
                          {"timeline", rt::qprof::Mode::Timeline}};
    bool ok = true;
    std::string why;
    for (const Case& c : cases) {
        if (c.v == nullptr) {
            ::unsetenv("QWEN4EXP_PROFILE");
        } else {
            ::setenv("QWEN4EXP_PROFILE", c.v, 1);
        }
        rt::qprof::reloadForTest();
        if (rt::qprof::mode() != c.expect) {
            ok = false;
            why = std::string("mode mismatch for '") + (c.v ? c.v : "unset") + "'";
            break;
        }
    }
    // 关态：所有入口 no-op、不写文件。
    ::unsetenv("QWEN4EXP_PROFILE");
    rt::qprof::reloadForTest();
    const std::string out = tmpOut("prof_off");
    ::setenv("QWEN4EXP_PROFILE_OUT", out.c_str(), 1);
    const std::int64_t req = rt::qprof::nextRequestId();
    rt::qprof::noteRequestArrival(req, "test");
    rt::qprof::notePrefill(req, 10, 100, 10, "cold");
    rt::qprof::noteDecode(req, 1, 50, 60, 1);
    rt::qprof::noteRequestEnd(req, "length", 1, 200, 100, 50, 0);
    rt::qprof::noteLayer(rt::qprof::LayerNote{});
    rt::qprof::noteWave(0, 1, 1, 1, 1, 1, 1, 1, 0, "sync_slot");
    rt::qprof::noteRead(128, true, false);
    rt::qprof::noteBudget(1, 2, 3, 4, 5, 6, 7, 8, 9, "test");
    rt::qprof::noteSubmit(10);
    rt::qprof::noteWait(20, 10.0);
    rt::qprof::noteGuard("admit", "ok", 1, 2, true);
    rt::qprof::noteFallback(0, "moe_path", "sync_env");
    const rt::qprof::Counters ct = rt::qprof::counters();
    const bool zero = ct.requests_total == 0 && ct.prefill_count == 0 && ct.read_calls == 0 &&
                      ct.layer_calls == 0 && ct.events_recorded == 0 && ct.submit_calls == 0 &&
                      ct.guard_admit_calls == 0 && ct.sync_fallbacks == 0 && req == 0;
    const bool noDump = !rt::qprof::dumpNow() && !std::filesystem::exists(out);
    prof_report("switch_matrix_and_off_noop", ok && zero && noDump,
                !ok ? why : (!zero ? "off 态计数非零" : "off 态仍写文件"));
    ::unsetenv("QWEN4EXP_PROFILE_OUT");
}

// B. 关态 vs timeline 态：真实槽位分派输出逐位相等。
void test_off_vs_timeline_bitwise() {
    auto runOne = [](const char* mode, std::vector<float>* out, std::string* why) -> bool {
        if (mode == nullptr) {
            ::unsetenv("QWEN4EXP_PROFILE");
        } else {
            ::setenv("QWEN4EXP_PROFILE", mode, 1);
        }
        rt::qprof::reloadForTest();
        StorageFixture fx;
        if (!setupStorageFixture(&fx, why)) return false;
        SlotEnv env;
        if (!setupSlotEnv(fx, 2, 2, env, *why)) return false;
        const std::vector<std::uint32_t> ids = {3, 1, 0, 2};
        const std::vector<float> w = {0.4f, 0.3f, 0.2f, 0.25f};
        MoeExpertPathStats st;
        const MoeStatus ms = runSlotEnv(fx, env, ids, w, 2, 2, &st);
        if (!ms.ok()) {
            *why = ms.message;
            teardownSlotEnv(fx, env);
            return false;
        }
        *out = envOut(env);
        teardownSlotEnv(fx, env);
        return true;
    };
    std::vector<float> offOut, onOut;
    std::string why;
    const bool a = runOne(nullptr, &offOut, &why);
    const bool b = runOne("timeline", &onOut, &why);
    std::string diff;
    const bool same = a && b && bitwiseEqual(offOut, onOut, &diff);
    prof_report("off_vs_timeline_bitwise", same,
                !a || !b ? why : (!same ? "输出不一致: " + diff : ""));
    ::unsetenv("QWEN4EXP_PROFILE");
    rt::qprof::reloadForTest();
}

// C. counters 档：真实运行后的快照字段与真实计数一致。
void test_counters_snapshot_real_run() {
    const std::string out = tmpOut("prof_counters");
    ::setenv("QWEN4EXP_PROFILE", "counters", 1);
    ::setenv("QWEN4EXP_PROFILE_OUT", out.c_str(), 1);
    ::unsetenv("QWEN4EXP_PROFILE_CAP");
    ::unsetenv("QWEN4EXP_PROFILE_RATE");
    rt::qprof::reloadForTest();
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        prof_report("counters_snapshot_real_run", false, why);
        return;
    }
    SlotEnv env;
    if (!setupSlotEnv(fx, 2, 2, env, why)) {
        prof_report("counters_snapshot_real_run", false, why);
        return;
    }
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};  // 唯一 4 专家 > 2 槽 → 2 波
    const std::vector<float> w = {0.4f, 0.3f, 0.2f, 0.25f};
    MoeExpertPathStats st1;
    const MoeStatus ms1 = runSlotEnv(fx, env, ids, w, 2, 2, &st1);
    // 第二次只路由到最后驻留的 {0,2}：全命中、零读。
    const std::vector<std::uint32_t> idsHit = {0, 2, 2, 0};
    const std::vector<float> wHit = {0.4f, 0.3f, 0.2f, 0.25f};
    MoeExpertPathStats st2;
    const MoeStatus ms2 = runSlotEnv(fx, env, idsHit, wHit, 2, 2, &st2);
    const std::uint64_t b_l = fx.storage.layerExpertBytes(0);
    teardownSlotEnv(fx, env);
    const bool dumped = rt::qprof::dumpNow();
    const std::vector<std::string> lines = readLines(out);
    const bool oneLine = lines.size() == 1;
    const std::string& cl = oneLine ? lines[0] : std::string();
    const bool ok =
        ms1.ok() && ms2.ok() && dumped && oneLine && contains(cl, "\"ev\":\"counters\"") &&
        extractUint(cl, "read_calls") == 12 && extractUint(cl, "read_bytes") == 4u * b_l &&
        extractUint(cl, "layer_calls") == 2 && extractUint(cl, "distinct_experts_total") == 6 &&
        extractUint(cl, "content_misses") == 4 && extractUint(cl, "content_hits") == 2 &&
        extractUint(cl, "content_hits") + extractUint(cl, "content_misses") ==
            extractUint(cl, "distinct_experts_total") &&
        extractUint(cl, "evictions") == 2 && extractUint(cl, "waves_total") == 3 &&
        extractUint(cl, "slot_n_max") == 2 && extractUint(cl, "routed_experts_total") == 8 &&
        extractUint(cl, "events_recorded") == 0;
    prof_report("counters_snapshot_real_run", ok,
                !ms1.ok() ? ms1.message
                          : (!ms2.ok() ? ms2.message
                                       : (!oneLine ? "行数=" + std::to_string(lines.size())
                                                   : "快照字段不符: " + cl)));
    ::unsetenv("QWEN4EXP_PROFILE");
    ::unsetenv("QWEN4EXP_PROFILE_OUT");
    rt::qprof::reloadForTest();
}

// D. timeline 档：真实运行 + 请求/预算/守卫/提交事件，单调时间 + 类型齐全 + JSON 可解析。
void test_timeline_events_real_run() {
    const std::string out = tmpOut("prof_timeline");
    ::setenv("QWEN4EXP_PROFILE", "timeline", 1);
    ::setenv("QWEN4EXP_PROFILE_OUT", out.c_str(), 1);
    ::unsetenv("QWEN4EXP_PROFILE_CAP");
    ::unsetenv("QWEN4EXP_PROFILE_RATE");
    rt::qprof::reloadForTest();
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        prof_report("timeline_events_real_run", false, why);
        return;
    }
    SlotEnv env;
    if (!setupSlotEnv(fx, 2, 2, env, why)) {
        prof_report("timeline_events_real_run", false, why);
        return;
    }
    const std::int64_t req = rt::qprof::nextRequestId();
    rt::qprof::noteRequestArrival(req, "test");
    rt::qprof::noteRequestQueued(req, 1000);
    rt::qprof::noteBudget(1000, 100, 50, 0, 20, 30, 2, 10, 500, "load");
    rt::qprof::noteSubmit(10);
    rt::qprof::noteWait(20, 5.0);
    rt::qprof::noteGuard("admit", "ok", 200, 1000, true);
    rt::qprof::noteFallback(0, "moe_path", "sync_env");
    rt::qprof::notePrefill(req, 4, 5000, 4, "cold");
    rt::qprof::noteDecode(req, 1, 700, 800, 1);
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};
    const std::vector<float> w = {0.4f, 0.3f, 0.2f, 0.25f};
    MoeExpertPathStats st;
    const MoeStatus ms = runSlotEnv(fx, env, ids, w, 2, 2, &st);
    teardownSlotEnv(fx, env);
    rt::qprof::noteRequestEnd(req, "length", 2, 9000, 5000, 700, 1000);
    const bool dumped = rt::qprof::dumpNow();
    const std::vector<std::string> lines = readLines(out);
    bool mono = true;
    std::int64_t last = -1;
    bool hasLayer = false, hasWave = false, hasEnd = false;
    for (const std::string& l : lines) {
        const std::int64_t t = static_cast<std::int64_t>(extractUint(l, "t_ns"));
        if (t < last) mono = false;
        last = t;
        if (contains(l, "\"ev\":\"layer\"") && contains(l, "\"path\":\"SlotDispatch\"") &&
            contains(l, "\"N\":2") && contains(l, "\"C\":2") && contains(l, "\"distinct\":4") &&
            contains(l, "\"reads\":12") && contains(l, "\"waves\":2"))
            hasLayer = true;
        if (contains(l, "\"ev\":\"wave\"")) hasWave = true;
        if (contains(l, "\"ev\":\"counters\"")) hasEnd = true;
    }
    std::string all;
    for (const auto& l : lines) all += l + "\n";
    bool types = true;
    for (const char* ev : {"request_arrival", "request_queued", "request_prefill", "request_decode",
                           "request_end", "budget", "guard", "fallback", "submit", "wait",
                           "layer", "wave", "counters"}) {
        if (!contains(all, std::string("\"ev\":\"") + ev + "\"")) {
            types = false;
            why = std::string("缺事件类型 ") + ev;
            break;
        }
    }
    const bool jsonOk = jsonParseOk(out);
    const bool ok = ms.ok() && dumped && !lines.empty() && mono && hasLayer && hasWave && hasEnd &&
                    types && jsonOk &&
                    contains(lines.back(), "\"requests_total\":1") &&
                    contains(lines.back(), "\"finish_length\":1") &&
                    contains(lines.back(), "\"decode_steps_total\":1") &&
                    contains(lines.back(), "\"read_calls\":12") &&
                    contains(lines.back(), "\"guard_admit_calls\":1") &&
                    contains(lines.back(), "\"sync_fallbacks\":1") &&
                    contains(lines.back(), "\"submit_calls\":1") &&
                    contains(lines.back(), "\"wait_calls\":1") &&
                    contains(lines.back(), "\"budget_limit\":1000") &&
                    contains(lines.back(), "\"budget_n\":2") &&
                    contains(lines.back(), "\"budget_p_slot\":30");
    prof_report("timeline_events_real_run", ok,
                !ms.ok() ? ms.message
                         : (!dumped ? "dump 失败"
                                    : (!mono ? "时间戳非单调"
                                             : (!hasLayer ? "layer 事件字段不符"
                                                          : (!hasWave ? "缺 wave 事件"
                                                                      : (!hasEnd ? "缺 counters"
                                                                                 : (!types ? why
                                                                                           : (!jsonOk ? "JSON 解析失败"
                                                                                                      : "counters 字段不符"))))))));
    ::unsetenv("QWEN4EXP_PROFILE");
    ::unsetenv("QWEN4EXP_PROFILE_OUT");
    rt::qprof::reloadForTest();
}

// F. timeline 档 + 异步预取开启（QWEN4EXP_VF02_PREFETCH=1）：验证异步分支的 layer/wave
//    事件 pf_*/async 字段与 overlap 估算有回归保护。
//
//    夹具与 E4/E5 的存储/异步用例同形：合成 fixture、4 专家 {3,1,0,2} 全路由；槽数 4 ≥ 2·n_used
//    → 双缓冲（C=⌊N/2⌋=2）→ 2 波（{3,1}/{0,2}）；读线程默认足够快 → 波0 计算时波1 预取已入队
//    且大概率完成，overlap 估算稳定取到正值（估算口径见 v2/profile-points.md §2.3）。
//    预取无回退（无队满/撤销/隔离）→ pf_* 计数干净。
void test_timeline_async_prefetch_events() {
    const std::string out = tmpOut("prof_timeline_async");
    ::setenv("QWEN4EXP_PROFILE", "timeline", 1);
    ::setenv("QWEN4EXP_PROFILE_OUT", out.c_str(), 1);
    ::setenv("QWEN4EXP_VF02_PREFETCH", "1", 1);
    ::unsetenv("QWEN4EXP_PROFILE_CAP");
    ::unsetenv("QWEN4EXP_PROFILE_RATE");
    rt::qprof::reloadForTest();
    StorageFixture fx;
    std::string why;
    if (!setupStorageFixture(&fx, &why)) {
        prof_report("timeline_async_prefetch_events", false, why);
        ::unsetenv("QWEN4EXP_VF02_PREFETCH");
        ::unsetenv("QWEN4EXP_PROFILE");
        ::unsetenv("QWEN4EXP_PROFILE_OUT");
        rt::qprof::reloadForTest();
        return;
    }
    SlotEnv env;
    if (!setupSlotEnv(fx, 4, 4, env, why)) {  // n_expert=4, tokens=4：与下方 runSlotEnv(tokens=4) 的缓冲尺寸一致（原 tokens=2 会越界）
        prof_report("timeline_async_prefetch_events", false, why);
        teardownSlotEnv(fx, env);
        ::unsetenv("QWEN4EXP_VF02_PREFETCH");
        ::unsetenv("QWEN4EXP_PROFILE");
        ::unsetenv("QWEN4EXP_PROFILE_OUT");
        rt::qprof::reloadForTest();
        return;
    }
    const std::vector<std::uint32_t> ids = {3, 1, 0, 2};  // 4 位置各 1 专家 → 4 唯一专家
    const std::vector<float> w = {0.4f, 0.3f, 0.2f, 0.25f};
    // n_used=1（每位置 1 专家）：4 位置路由 {3,1,0,2} 全不同 → 4 唯一专家；槽数 4 ≥ 2·1
    // → 双缓冲（C=2）→ 2 波（{3,1}/{0,2}），每波 2 专家各 3 段 → 12 次读。
    MoeExpertPathStats st;
    const MoeStatus ms = runSlotEnv(fx, env, ids, w, 4, 1, &st);
    teardownSlotEnv(fx, env);
    const bool dumped = rt::qprof::dumpNow();
    const std::vector<std::string> lines = readLines(out);
    std::int64_t last = -1;
    bool mono = true, hasAsyncLayer = false, hasAsyncWave = false, hasOverlap = false;
    for (const std::string& l : lines) {
        const std::int64_t t = static_cast<std::int64_t>(extractUint(l, "t_ns"));
        if (t < last) mono = false;
        last = t;
        if (contains(l, "\"ev\":\"layer\"") && contains(l, "\"path\":\"SlotDispatch\"") &&
            contains(l, "\"prefetch\":true") && contains(l, "\"double_buffer\":true") &&
            contains(l, "\"pf_submitted\":4") && contains(l, "\"pf_settled\":4") &&
            contains(l, "\"pf_fallback_sync\":0") && contains(l, "\"pf_cancelled\":0") &&
            contains(l, "\"pf_isolated\":0") && contains(l, "\"fallback_reason\":\"\""))
            hasAsyncLayer = true;
        if (contains(l, "\"ev\":\"wave\"") && contains(l, "\"mode\":\"async_double\""))
            hasAsyncWave = true;
        // overlap 是估算：异步分支才有意义；取到正值即说明「本波计算与下一波预取在途
        // 窗口重叠」的估算口径在走（夹到 [0, compute_ns]）。
        if (contains(l, "\"ev\":\"wave\"")) {
            const std::size_t p = l.find("\"overlap_ns\":");
            if (p != std::string::npos) {
                const std::size_t q = l.find(',', p);
                if (q != std::string::npos && extractUint(l.substr(p, q - p), "overlap_ns") > 0)
                    hasOverlap = true;
            }
        }
    }
    const bool jsonOk = jsonParseOk(out);
    const bool ok = ms.ok() && dumped && !lines.empty() && mono && hasAsyncLayer &&
                    hasAsyncWave && hasOverlap && jsonOk &&
                    contains(lines.back(), "\"prefetch_submitted\":4") &&
                    contains(lines.back(), "\"prefetch_settled\":4") &&
                    contains(lines.back(), "\"prefetch_fallback_sync\":0") &&
                    contains(lines.back(), "\"prefetch_cancelled\":0") &&
                    contains(lines.back(), "\"waves_total\":2");
    prof_report("timeline_async_prefetch_events", ok,
                !ms.ok() ? ms.message
                         : (!dumped ? "dump 失败"
                                    : (!mono ? "时间戳非单调"
                                             : (!hasAsyncLayer
                                                    ? "layer 事件缺异步 pf_* 字段"
                                                    : (!hasAsyncWave ? "缺 async_double wave 事件"
                                                                     : (!hasOverlap
                                                                            ? "overlap_ns 未取到正值（估算口径回归）"
                                                                            : (!jsonOk ? "JSON 解析失败"
                                                                                       : "counters 异步字段不符")))))));
    ::unsetenv("QWEN4EXP_VF02_PREFETCH");
    ::unsetenv("QWEN4EXP_PROFILE");
    ::unsetenv("QWEN4EXP_PROFILE_OUT");
    rt::qprof::reloadForTest();
}

// E. 环形缓冲容量上限与采样率。
void test_cap_and_rate() {
    const std::string out = tmpOut("prof_cap");
    ::setenv("QWEN4EXP_PROFILE", "timeline", 1);
    ::setenv("QWEN4EXP_PROFILE_OUT", out.c_str(), 1);
    ::setenv("QWEN4EXP_PROFILE_CAP", "8", 1);
    ::setenv("QWEN4EXP_PROFILE_RATE", "1", 1);
    rt::qprof::reloadForTest();
    for (int i = 0; i < 20; ++i) rt::qprof::noteGuard("admit", "ok", 1, 2, true);
    rt::qprof::dumpNow();
    std::vector<std::string> lines = readLines(out);
    const bool capOk = lines.size() == 9 && !lines.empty() &&
                       contains(lines.back(), "\"events_dropped\":12") &&
                       contains(lines.back(), "\"events_recorded\":20");
    // 采样率 1/4：20 条只记 5 条（seq 4,8,12,16,20）。
    ::setenv("QWEN4EXP_PROFILE_CAP", "100", 1);
    ::setenv("QWEN4EXP_PROFILE_RATE", "4", 1);
    rt::qprof::reloadForTest();
    for (int i = 0; i < 20; ++i) rt::qprof::noteGuard("admit", "ok", 1, 2, true);
    rt::qprof::dumpNow();
    lines = readLines(out);
    const bool rateOk = lines.size() == 6 && !lines.empty() &&
                        contains(lines.back(), "\"events_recorded\":5") &&
                        contains(lines.back(), "\"events_dropped\":0");
    prof_report("cap_and_rate", capOk && rateOk,
                !capOk ? "cap 上限/丢弃计数不符（行数=" + std::to_string(lines.size()) + "）"
                       : "采样率不符");
    ::unsetenv("QWEN4EXP_PROFILE");
    ::unsetenv("QWEN4EXP_PROFILE_OUT");
    ::unsetenv("QWEN4EXP_PROFILE_CAP");
    ::unsetenv("QWEN4EXP_PROFILE_RATE");
    rt::qprof::reloadForTest();
}

}  // namespace

int main() {
    test_switch_matrix_and_off_noop();
    test_off_vs_timeline_bitwise();
    test_counters_snapshot_real_run();
    test_timeline_events_real_run();
    test_timeline_async_prefetch_events();
    test_cap_and_rate();
    std::printf("[qwen4exp_profile_selftest] %d ran, %d failed\n", g_ran, g_failures);
    if (g_ran == 0) return 5;
    return g_failures == 0 ? 0 : 4;
}
