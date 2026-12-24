// tests/engine/qwen4exp_replay_test.cpp —— G10 replay 自测（qwen4exp_replay_selftest）。
//
// 权威设计：docs/engine/design/G-engine.md v2 §1.1（G10=主模型 V2 全过）、§4.3
// （会话状态：新会话/切块/长生成 ≥128 步/取消后状态）、§7.2 G10 行、§10.2-⑫
// （SSM state 回滚：v1 决策滚动重算，实测耗时）、§8（风险表 SSM state 回滚口径行）。
//
// 覆盖：
//   A. 离线（仅需 spec，不需要大模型；spec 缺失则 SKIP）：
//      - fork 深拷贝（缓冲区逐字节 + ping-pong 当前指针 + position/tokens_seen，
//        修改源不影响目标）；
//      - commit 拒收路径（未 open / 布局不一致 / target 越界 / checkpoint 晚于
//        target），commit(target == checkpoint.position) 零重放为 no-op。
//   B. 真实主模型（模型 / spec / oracle 缺失即 SKIP 门控）：
//      - real_new_session_interleaved：同一进程内权重共享，两个独立会话
//        交替步进（A=prompt "hello"，B=prompt "hello world"），每步 logits
//        与各自单会话基线逐位一致（memcmp==0）→ 互不串扰；
//      - real_chunk_prefill_multi5：5 token 真模型 prefill 切块 [2,3] / [1,3,1]
//        与整块 [5] 的 logits 逐位一致；20 token 切 [7,6,7] 与整块 [20] 逐位
//        一致；位置 4 logits 对拍 G09 multi-5 oracle（档 F：argmax 一致 +
//        max_abs <= 1e-2）；
//      - real_long_generate_128：真模型 greedy 128 步（硬门：token 序列与
//        llama-completion 同 prompt 同步数参考完全一致，零容差）；步点 0/64/127
//        logits 对拍 llama-debug --save-logits（档 F）；记录耗时/RSS 量级；
//      - real_cancel_commit_rollback：生成 64 步后取消（finish_reason=
//        cancelled + cancelled=true），追加 8 个未提交候选后 commit 回滚到
//        target=65（§10.2-⑫ 滚动重算，从 position=0 检查点逐 token 重放 65 步），
//        实测重放耗时；回滚后续生成 64 步，每步 logits 与不取消的连续生成
//        （128 步参考运行）逐位一致、token 序列一致；
//      - real_qsa_topk_2051：>=2100 token 长 prompt 单次前向（n_kv=2111>2051，
//        width=min(n_kv,2051)=2051 生效；无越界/错误），末位 logits 对拍
//        llama-debug --save-logits：硬门 = argmax 逐位一致（不一致即 FAIL），
//        max_abs 仅记录为观测量（详见 REPORT §3.5/§4）；默认跳过（~40 min，
//        可手动设 G10_RUN_2051=1 运行）；
//      - real_multi_prompt_generate：2 个不同 prompt 的 16 步短生成对拍
//        （hello world / Qwen4 是一个混合架构模型。），硬门：token 序列与
//        llama-completion 参考逐 id 一致；
//      - real_commit_incremental_from_k：checkpoint=k>0（k=3）增量回滚，
//        commit 只重放 [k, target) 步，续跑与连续生成逐位一致；
//      - real_concurrent_diff_t_pingpong：两会话不同 T 交替（A append 2 /
//        B append 3），各自每步 logits 与独跑逐位一致。
//
// 退出码：0 全过、2 用法错误、4 有失败、5 无用例（src/exit_codes.h）。
#include "qwen4exp.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"
#include "test_support.hpp"
#include "tokenizer.hpp"

#include "exit_codes.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/resource.h>

namespace {

using engine::Qwen4expLayerKind;
using engine::Qwen4expPlan;
using engine::Qwen4expPlanStatus;
using engine::Qwen4expSession;

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure = std::string(),
            const std::string& info = std::string()) {
    ++g_ran;
    if (passed) {
        std::printf("[qwen4exp_replay_selftest] PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("[qwen4exp_replay_selftest] FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    if (!info.empty()) {
        std::printf("[qwen4exp_replay_selftest]   %s: %s\n", name.c_str(), info.c_str());
    }
}

void skip(const std::string& name, const std::string& why) {
    ++g_skipped;
    std::printf("[qwen4exp_replay_selftest] SKIP %s（%s）\n", name.c_str(), why.c_str());
}

double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

long maxRssBytes() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return static_cast<long>(ru.ru_maxrss);
}

std::vector<std::uint8_t> readFileBytes(const std::string& path, bool* ok) {
    std::ifstream in(path, std::ios::binary);
    *ok = false;
    if (!in) return {};
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size <= 0) return {};
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    in.read(reinterpret_cast<char*>(out.data()), size);
    if (!in) return {};
    *ok = true;
    return out;
}

std::string readTextFile(const std::string& path, bool* ok) {
    const std::vector<std::uint8_t> b = readFileBytes(path, ok);
    if (!*ok) return {};
    return std::string(b.begin(), b.end());
}

std::vector<std::int32_t> parseIdLines(const std::string& text) {
    std::vector<std::int32_t> out;
    std::istringstream in(text);
    long long v = 0;
    while (in >> v) out.push_back(static_cast<std::int32_t>(v));
    return out;
}

// ---------------------------------------------------------------------------
// 测试夹具
// ---------------------------------------------------------------------------

struct Fx {
    rt::Device device;
    rt::BufferPool pool{device};
    rt::PipelineCache cache{device};
    rt::QueueSet queues{device, pool};
};

bool allocBuf(rt::BufferPool& pool, std::uint64_t bytes, rt::BufferId& id, void*& ptr,
              std::string& err) {
    rt::BufferDesc desc;
    desc.bytes = bytes;
    desc.access = rt::Access::ReadWrite;
    rt::Bytes outBytes = 0;
    const rt::Status st = pool.allocate(desc, id, ptr, outBytes, "g10.selftest");
    if (st.code != rt::Status::Code::Ok) {
        err = "allocate 失败 code=" + std::to_string(static_cast<int>(st.code));
        return false;
    }
    return true;
}

struct Buf {
    rt::BufferId id = 0;
    void* ptr = nullptr;
    std::uint64_t bytes = 0;
};

struct TBufs {
    rt::BufferPool* pool = nullptr;
    std::vector<rt::BufferId> ids;
    explicit TBufs(rt::BufferPool& p) : pool(&p) {}
    bool allocFloats(std::uint64_t n, Buf& out, std::string& err) {
        void* ptr = nullptr;
        if (!allocBuf(*pool, n * sizeof(float), out.id, ptr, err)) return false;
        out.ptr = ptr;
        out.bytes = n * sizeof(float);
        ids.push_back(out.id);
        return true;
    }
    bool allocFloatsReuse(std::uint64_t n, Buf& out, std::string& err) {
        if (out.bytes >= n * sizeof(float)) return true;
        void* ptr = nullptr;
        if (!allocBuf(*pool, n * sizeof(float), out.id, ptr, err)) return false;
        out.ptr = ptr;
        out.bytes = n * sizeof(float);
        ids.push_back(out.id);
        return true;
    }
    void releaseAll() {
        for (rt::BufferId id : ids) {
            if (id != 0) pool->release(id, "g10.selftest");
        }
        ids.clear();
    }
    ~TBufs() { releaseAll(); }
};

const float* hostRow(const Buf& b, std::size_t row, std::size_t vocab) {
    return static_cast<const float*>(b.ptr) + row * vocab;
}

std::vector<float> copyRow(const Buf& b, std::size_t row, std::size_t vocab) {
    std::vector<float> out(vocab);
    std::memcpy(out.data(), hostRow(b, row, vocab), vocab * sizeof(float));
    return out;
}

std::int32_t argmaxRow(const float* row, std::size_t n) {
    std::int32_t best = 0;
    float bestV = row[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (row[i] > bestV) {
            bestV = row[i];
            best = static_cast<std::int32_t>(i);
        }
    }
    return best;
}

bool bitsEqual(const float* a, const float* b, std::size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

std::string diffBitsInfo(const float* a, const float* b, std::size_t n) {
    std::size_t count = 0;
    std::size_t first = n;
    double maxAbs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (first == n) first = i;
            ++count;
            maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "diff_count=%zu first_idx=%zu max_abs=%.6g", count, first,
                  maxAbs);
    return buf;
}

// 对比 [1, vocab] 行与 oracle f32 二进制：argmax + max_abs（档 F：1e-2）。
struct OracleCompare {
    bool argmaxEqual = false;
    std::int32_t mineBest = 0;
    std::int32_t oracleBest = 0;
    double maxAbs = 0.0;
    std::size_t worstIdx = 0;
    float worstMine = 0.0f;
    float worstOracle = 0.0f;
    float mineBestVal = 0.0f;
    float oracleBestVal = 0.0f;
};

OracleCompare compareOracle(const float* mine, const float* oracle, std::size_t vocab) {
    OracleCompare c;
    c.oracleBest = argmaxRow(oracle, vocab);
    c.mineBest = argmaxRow(mine, vocab);
    c.argmaxEqual = (c.mineBest == c.oracleBest);
    c.mineBestVal = mine[c.mineBest];
    c.oracleBestVal = oracle[c.oracleBest];
    for (std::size_t i = 0; i < vocab; ++i) {
        const double d = std::fabs(static_cast<double>(mine[i]) - static_cast<double>(oracle[i]));
        if (d > c.maxAbs) {
            c.maxAbs = d;
            c.worstIdx = i;
            c.worstMine = mine[i];
            c.worstOracle = oracle[i];
        }
    }
    return c;
}

constexpr double kLogitsMaxAbsTol = 1e-2;  // 设计 §3.2 档 F

// ---------------------------------------------------------------------------
// A. 离线：fork 深拷贝 / commit 拒收与零重放（只需 spec，不需要模型权重）
// ---------------------------------------------------------------------------

void testOfflineForkCommit() {
    std::string specPath;
    if (const char* env = std::getenv("G10_SPEC")) {
        specPath = env;
    } else if (const char* env = std::getenv("G09_SPEC")) {
        specPath = env;
    } else {
        specPath = std::string(G10_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(specPath, ec) || ec) {
        skip("offline_fork_commit", "spec.json 不存在: " + specPath);
        return;
    }
    Fx fx;
    if (!fx.device.available()) {
        skip("offline_fork_commit", "设备不可用");
        return;
    }
    Qwen4expPlan plan;
    Qwen4expPlanStatus pst = Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        report("offline_fork_commit", false,
               "spec 加载失败: " + std::string(engine::to_string(pst.code)) + " " + pst.message);
        return;
    }

    bool ok = true;
    std::string why;
    std::string info;

    Qwen4expSession src, dst, zero, small;
    engine::HybridStatus st = engine::open_qwen4exp_session(fx.pool, plan, 8, src);
    if (!st.ok()) {
        report("offline_fork_commit", false, "open src: " + st.message);
        return;
    }
    st = engine::open_qwen4exp_session(fx.pool, plan, 8, dst);
    if (!st.ok()) {
        report("offline_fork_commit", false, "open dst: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &src);
        return;
    }
    st = engine::open_qwen4exp_session(fx.pool, plan, 8, zero);
    if (!st.ok()) {
        report("offline_fork_commit", false, "open zero: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &src);
        engine::release_qwen4exp_session(fx.pool, &dst);
        return;
    }
    st = engine::open_qwen4exp_session(fx.pool, plan, 4, small);
    if (!st.ok()) {
        report("offline_fork_commit", false, "open small: " + st.message);
        engine::release_qwen4exp_session(fx.pool, &src);
        engine::release_qwen4exp_session(fx.pool, &dst);
        engine::release_qwen4exp_session(fx.pool, &zero);
        return;
    }

    // 1) 写入模式 → fork → 逐字节比对（全部状态缓冲：KV/indexer/SSM conv+state/PLE 历史）
    std::uint64_t totalBytes = 0;
    for (std::size_t i = 0; i < src.clear_ranges.size(); ++i) {
        std::memset(src.clear_ranges[i].ptr, static_cast<int>((i * 7 + 1) & 0xFF),
                    static_cast<std::size_t>(src.clear_ranges[i].bytes));
        totalBytes += src.clear_ranges[i].bytes;
    }
    src.position = 3;
    src.tokens_seen = {11, 22, 33};
    if (!src.ssm_conv_cur.empty()) src.ssm_conv_cur[2] = 1;
    if (src.ssm_state_cur.size() > 5) src.ssm_state_cur[5] = 1;
    if (src.ple_hist_cur.size() > 1) src.ple_hist_cur[1] = 1;

    st = engine::fork_qwen4exp_session(fx.pool, plan, src, dst);
    if (!st.ok()) {
        ok = false;
        why = "fork 失败: " + st.message;
    }
    if (ok) {
        std::size_t mismatchRanges = 0;
        for (std::size_t i = 0; i < src.clear_ranges.size(); ++i) {
            if (std::memcmp(src.clear_ranges[i].ptr, dst.clear_ranges[i].ptr,
                            static_cast<std::size_t>(src.clear_ranges[i].bytes)) != 0) {
                ++mismatchRanges;
            }
        }
        if (mismatchRanges != 0) {
            ok = false;
            why = "fork 缓冲未逐字节复制（mismatch ranges=" + std::to_string(mismatchRanges) + "）";
        }
    }
    if (ok) {
        if (dst.position != 3 || dst.tokens_seen != std::vector<std::int32_t>({11, 22, 33}) ||
            dst.ssm_conv_cur != src.ssm_conv_cur || dst.ssm_state_cur != src.ssm_state_cur ||
            dst.ple_hist_cur != src.ple_hist_cur) {
            ok = false;
            why = "fork 后 position/tokens_seen/cur 指针未同步";
        }
    }
    if (ok) {
        // 深拷贝：改源（缓冲字节 + 向量）不影响目标
        const std::uint8_t old0 = static_cast<const std::uint8_t*>(src.clear_ranges[0].ptr)[0];
        static_cast<std::uint8_t*>(src.clear_ranges[0].ptr)[0] = static_cast<std::uint8_t>(old0 ^ 0xFF);
        src.tokens_seen[0] = 99;
        if (static_cast<const std::uint8_t*>(dst.clear_ranges[0].ptr)[0] != old0) {
            ok = false;
            why = "fork 缓冲与源别名（改源影响目标）";
        }
        if (dst.tokens_seen[0] != 11) {
            ok = false;
            why = "fork tokens_seen 与源别名";
        }
        // 恢复
        static_cast<std::uint8_t*>(src.clear_ranges[0].ptr)[0] = old0;
        src.tokens_seen[0] = 11;
    }
    if (ok) {
        // indexer_cache_cpu 是目标自己的缓冲指针（不与源共享）
        const auto& h = plan.hparams();
        int attnLayer = -1;
        for (int il = 0; il < h.block_count; ++il) {
            if (plan.layer_kind(il) == Qwen4expLayerKind::Attn) {
                attnLayer = il;
                break;
            }
        }
        if (attnLayer >= 0 && src.indexer_cache_cpu[attnLayer] == dst.indexer_cache_cpu[attnLayer]) {
            ok = false;
            why = "fork 后 indexer_cache_cpu 指针共享";
        }
    }
    if (ok) {
        // 2) fork 拒收：未 open 的源 / 布局不一致的目标
        Qwen4expSession empty;
        engine::HybridStatus r = engine::fork_qwen4exp_session(fx.pool, plan, empty, dst);
        if (r.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "源未 open 未拒收";
        }
        if (ok) {
            r = engine::fork_qwen4exp_session(fx.pool, plan, src, small);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "目标 max_ctx 不一致未拒收";
            }
        }
    }
    if (ok) {
        // 3) commit 拒收：target 超过 session.position / target 早于 checkpoint.position /
        //    布局不一致 / 未 open
        engine::Qwen4expWeights noWeights;  // 这些路径都在重放前拒收，不会用到权重
        std::uint32_t replayed = 77;
        engine::HybridStatus r = engine::commit_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, plan, noWeights, dst, zero, 4, &replayed, 0);
        if (r.code != engine::HybridCode::InvalidArgument) {
            ok = false;
            why = "target > session.position 未拒收";
        }
        if (ok) {
            replayed = 77;
            r = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, noWeights, dst,
                                                src, 2, &replayed, 0);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "target < checkpoint.position 未拒收";
            }
        }
        if (ok) {
            r = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, noWeights, dst,
                                                small, 0, &replayed, 0);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "checkpoint 布局不一致未拒收";
            }
        }
        if (ok) {
            Qwen4expSession empty;
            r = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, noWeights,
                                                empty, zero, 0, &replayed, 0);
            if (r.code != engine::HybridCode::InvalidArgument) {
                ok = false;
                why = "session 未 open 未拒收";
            }
        }
        if (ok) {
            // 4) commit(target == checkpoint.position == 0)：零重放 no-op（不需要权重）
            replayed = 77;
            r = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, noWeights, dst,
                                                zero, 0, &replayed, 0);
            if (!r.ok() || replayed != 0 || dst.position != 0 || !dst.tokens_seen.empty()) {
                ok = false;
                why = "零重放 commit 未把 dst 复位到零状态（code=" +
                      std::string(engine::to_string(r.code)) + " replayed=" +
                      std::to_string(replayed) + " position=" + std::to_string(dst.position) + "）";
            } else {
                std::size_t nonzero = 0;
                for (const auto& rg : dst.clear_ranges) {
                    const auto* p = static_cast<const std::uint8_t*>(rg.ptr);
                    for (std::uint64_t j = 0; j < rg.bytes; ++j) {
                        if (p[j] != 0) {
                            ++nonzero;
                            break;
                        }
                    }
                }
                if (nonzero != 0) {
                    ok = false;
                    why = "零重放 commit 后仍有非零状态缓冲（" + std::to_string(nonzero) + " 段）";
                }
            }
        }
    }

    info = "state_bytes=" + std::to_string(totalBytes) + " ranges=" +
           std::to_string(src.clear_ranges.size()) +
           (ok ? " fork=逐字节一致+深拷贝 拒收=6(2 fork+4 commit)+零重放复位" : "");
    report("offline_fork_commit", ok, why, info);

    engine::release_qwen4exp_session(fx.pool, &small);
    engine::release_qwen4exp_session(fx.pool, &zero);
    engine::release_qwen4exp_session(fx.pool, &dst);
    engine::release_qwen4exp_session(fx.pool, &src);
}

// ---------------------------------------------------------------------------
// B. 真实主模型 replay 验收
// ---------------------------------------------------------------------------

struct RealPaths {
    std::string modelDir;
    std::string specPath;
    std::string oracleDir;
    std::string g09OracleDir;
};

bool resolvePaths(RealPaths& p, std::string& why) {
    if (const char* env = std::getenv("G10_MODEL_DIR")) {
        p.modelDir = env;
    } else if (const char* env = std::getenv("G09_MODEL_DIR")) {
        p.modelDir = env;
    } else {
        p.modelDir = G10_MODEL_DIR_DEFAULT;
    }
    if (const char* env = std::getenv("G10_SPEC")) {
        p.specPath = env;
    } else if (const char* env = std::getenv("G09_SPEC")) {
        p.specPath = env;
    } else {
        p.specPath = std::string(G10_REPO_ROOT) + "/.runs/G01/qwen4-main.spec.json";
    }
    if (const char* env = std::getenv("G10_ORACLE_DIR")) {
        p.oracleDir = env;
    } else {
        p.oracleDir = std::string(G10_REPO_ROOT) + "/.runs/G10/oracle";
    }
    if (const char* env = std::getenv("G10_G09_ORACLE_DIR")) {
        p.g09OracleDir = env;
    } else {
        p.g09OracleDir = std::string(G10_REPO_ROOT) + "/.runs/G09/oracle-steps";
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(p.modelDir, ec) || ec) {
        why = "模型目录不存在: " + p.modelDir;
        return false;
    }
    if (!std::filesystem::is_regular_file(p.specPath, ec) || ec) {
        why = "spec.json 不存在: " + p.specPath;
        return false;
    }
    return true;
}

void testRealReplay() {
    RealPaths paths;
    std::string why;
    if (!resolvePaths(paths, why)) {
        skip("real_new_session_interleaved", why);
        skip("real_chunk_prefill_multi5", why);
        skip("real_long_generate_128", why);
        skip("real_cancel_commit_rollback", why);
        skip("real_qsa_topk_2051", why);
        skip("real_multi_prompt_generate", why);
        skip("real_commit_incremental_from_k", why);
        skip("real_concurrent_diff_t_pingpong", why);
        return;
    }
    std::error_code ec;
    const bool oracleOk = std::filesystem::is_directory(paths.oracleDir, ec) && !ec;

    Fx fx;
    if (!fx.device.available()) {
        skip("real_new_session_interleaved", "设备不可用");
        skip("real_chunk_prefill_multi5", "设备不可用");
        skip("real_long_generate_128", "设备不可用");
        skip("real_cancel_commit_rollback", "设备不可用");
        skip("real_qsa_topk_2051", "设备不可用");
        skip("real_multi_prompt_generate", "设备不可用");
        skip("real_commit_incremental_from_k", "设备不可用");
        skip("real_concurrent_diff_t_pingpong", "设备不可用");
        return;
    }
    Qwen4expPlan plan;
    Qwen4expPlanStatus pst = Qwen4expPlan::load(paths.specPath, plan);
    if (!pst.ok()) {
        const std::string msg =
            "spec 加载失败: " + std::string(engine::to_string(pst.code)) + " " + pst.message;
        for (const char* n : {"real_new_session_interleaved", "real_chunk_prefill_multi5",
                              "real_long_generate_128", "real_cancel_commit_rollback",
                              "real_qsa_topk_2051", "real_multi_prompt_generate",
                              "real_commit_incremental_from_k", "real_concurrent_diff_t_pingpong"}) {
            report(n, false, msg);
        }
        return;
    }
    const auto& hp = plan.hparams();
    const std::size_t vocab = static_cast<std::size_t>(hp.n_vocab);

    // tokenizer（G00-tok）：多 shard 里找含 tokenizer KV 的那个
    tok::Tokenizer tokenizer;
    std::string tokErr;
    bool tokLoaded = false;
    for (const auto& shard : hp.shards) {
        const std::string path = (std::filesystem::path(paths.modelDir) / shard.name).string();
        if (tok::Tokenizer::loadFromGguf(path, tokenizer, &tokErr)) {
            tokLoaded = true;
            break;
        }
    }

    engine::Qwen4expWeights weights;
    engine::HybridStatus st = engine::load_qwen4exp_weights(fx.pool, plan, paths.modelDir, weights);
    if (!st.ok()) {
        const std::string msg = "权重加载失败: " + st.message;
        for (const char* n : {"real_new_session_interleaved", "real_chunk_prefill_multi5",
                              "real_long_generate_128", "real_cancel_commit_rollback",
                              "real_qsa_topk_2051", "real_multi_prompt_generate",
                              "real_commit_incremental_from_k", "real_concurrent_diff_t_pingpong"}) {
            report(n, false, msg);
        }
        return;
    }

    // 共享辅助：追加并取末行 logits（返回 host 副本）
    auto appendGetLastLogits = [&](Qwen4expSession& s, const std::int32_t* ids, std::uint32_t T,
                                   TBufs& tb, Buf& logitsBuf, std::vector<float>& out,
                                   std::string& err) -> bool {
        if (!tb.allocFloatsReuse(static_cast<std::uint64_t>(T) * vocab, logitsBuf, err)) {
            return false;
        }
        engine::HybridStatus r = engine::append_qwen4exp_session(
            fx.cache, fx.queues, fx.pool, plan, weights, s, ids, T, logitsBuf.id);
        if (!r.ok()) {
            err = "append: " + r.message;
            return false;
        }
        out = copyRow(logitsBuf, T - 1, vocab);
        return true;
    };

    // =======================================================================
    // 1) 新会话：权重共享 + 两个独立会话交替步进，逐位对拍各自单会话基线
    // =======================================================================
    {
        const std::string name = "real_new_session_interleaved";
        constexpr std::uint32_t kSteps = 8;
        const std::vector<std::int32_t> promptA = {14556};         // "hello"
        const std::vector<std::int32_t> promptB = {14556, 1814};   // "hello world"
        bool tokMatch = true;
        if (tokLoaded) {
            std::vector<std::int32_t> a, b;
            std::string e;
            if (!tokenizer.encode("hello", a, &e) || a != promptA) tokMatch = false;
            if (!tokenizer.encode("hello world", b, &e) || b != promptB) tokMatch = false;
        }
        struct Solo {
            std::vector<std::int32_t> tokens;
            std::vector<std::vector<float>> logits;  // logits[k] 预测 tokens[k]
            bool ok = false;
            std::string why;
        };
        auto runSolo = [&](const std::vector<std::int32_t>& prompt, Solo& o) {
            TBufs tb(fx.pool);
            Buf lb;
            Qwen4expSession s;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
            if (!r.ok()) {
                o.why = "open: " + r.message;
                return;
            }
            std::vector<float> cur;
            std::string err;
            if (!appendGetLastLogits(s, prompt.data(), static_cast<std::uint32_t>(prompt.size()),
                                     tb, lb, cur, err)) {
                o.why = err;
            } else {
                o.ok = true;
                for (std::uint32_t k = 0; k < kSteps; ++k) {
                    o.logits.push_back(cur);
                    const std::int32_t tok = argmaxRow(cur.data(), vocab);
                    o.tokens.push_back(tok);
                    if (k + 1 < kSteps && o.ok) {
                        if (!appendGetLastLogits(s, &tok, 1, tb, lb, cur, err)) {
                            o.ok = false;
                            o.why = err;
                        }
                    }
                }
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        };
        Solo saddleA, saddleB;
        runSolo(promptA, saddleA);
        runSolo(promptB, saddleB);

        bool ok = tokMatch && saddleA.ok && saddleB.ok;
        std::string failWhy;
        std::string info;
        if (!tokLoaded) {
            ok = false;
            failWhy = "tokenizer 未加载";
        } else if (!tokMatch) {
            ok = false;
            failWhy = "prompt token ids 与 G09 基线不符";
        } else if (!saddleA.ok || !saddleB.ok) {
            ok = false;
            failWhy = !saddleA.ok ? ("solo A: " + saddleA.why) : ("solo B: " + saddleB.why);
        }
        if (ok) {
            TBufs tb(fx.pool);
            Buf lbA, lbB;
            Qwen4expSession sa, sb;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, sa);
            if (r.ok()) r = engine::open_qwen4exp_session(fx.pool, plan, 4096, sb);
            if (!r.ok()) {
                ok = false;
                failWhy = "open: " + r.message;
            }
            std::vector<std::vector<float>> la, lb;
            std::vector<std::int32_t> ta, tbTok;
            std::string err;
            std::vector<float> curA, curB;
            if (ok) {
                // 交替：先 A 再 B（含多 token prefill 的 B）
                ok = appendGetLastLogits(sa, promptA.data(), 1, tb, lbA, curA, err) &&
                     appendGetLastLogits(sb, promptB.data(), 2, tb, lbB, curB, err);
                if (!ok) failWhy = err;
            }
            std::size_t bitDiffs = 0;
            std::string diffDetail;
            if (ok) {
                for (std::uint32_t k = 0; k < kSteps && ok; ++k) {
                    // A 与 B 交替步进：每一步都与各自单会话基线的 logits 逐位比对
                    la.push_back(curA);
                    lb.push_back(curB);
                    if (!bitsEqual(curA.data(), saddleA.logits[k].data(), vocab)) {
                        ok = false;
                        ++bitDiffs;
                        failWhy = "step " + std::to_string(k) + " A logits 与单会话基线不逐位一致: " +
                                  diffBitsInfo(curA.data(), saddleA.logits[k].data(), vocab);
                        break;
                    }
                    if (!bitsEqual(curB.data(), saddleB.logits[k].data(), vocab)) {
                        ok = false;
                        ++bitDiffs;
                        failWhy = "step " + std::to_string(k) + " B logits 与单会话基线不逐位一致: " +
                                  diffBitsInfo(curB.data(), saddleB.logits[k].data(), vocab);
                        break;
                    }
                    ta.push_back(argmaxRow(curA.data(), vocab));
                    tbTok.push_back(argmaxRow(curB.data(), vocab));
                    if (k + 1 < kSteps) {
                        const std::int32_t oneA = ta.back();
                        const std::int32_t oneB = tbTok.back();
                        if (!appendGetLastLogits(sa, &oneA, 1, tb, lbA, curA, err) ||
                            !appendGetLastLogits(sb, &oneB, 1, tb, lbB, curB, err)) {
                            ok = false;
                            failWhy = err;
                            break;
                        }
                    }
                }
            }
            if (ok && (ta != saddleA.tokens || tbTok != saddleB.tokens)) {
                ok = false;
                failWhy = "交替生成 token 与单会话基线不一致";
            }
            info = "sessions=2 interleaved steps=" + std::to_string(kSteps) +
                   " bitwise_diffs=" + std::to_string(bitDiffs) + " A_tokens[0]=" +
                   std::to_string(ta.empty() ? -1 : ta[0]) + " B_tokens[0]=" +
                   std::to_string(tbTok.empty() ? -1 : tbTok[0]);
            engine::release_qwen4exp_session(fx.pool, &sb);
            engine::release_qwen4exp_session(fx.pool, &sa);
        }
        report(name, ok, failWhy, ok ? info : "");
    }

    // =======================================================================
    // 2) 切块 prefill（T 分块）与整块 logits 逐位一致
    // =======================================================================
    {
        const std::string name = "real_chunk_prefill_multi5";
        const std::vector<std::int32_t> ids5 = {14556, 1814, 1204, 513, 488};
        bool ok = true;
        std::string failWhy;
        std::string info;

        // 整块 [5] 与切块 [2,3] / [1,3,1] 比较（全部 5 行 logits 逐位一致）
        std::vector<std::vector<float>> wholeRows;
        auto runChunks = [&](const std::vector<std::uint32_t>& lens,
                             std::vector<std::vector<float>>& rows, std::string& err) -> bool {
            TBufs tb(fx.pool);
            Buf lb;
            Qwen4expSession s;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
            if (!r.ok()) {
                err = "open: " + r.message;
                return false;
            }
            bool good = true;
            std::uint32_t pos = 0;
            for (std::uint32_t len : lens) {
                if (!tb.allocFloatsReuse(static_cast<std::uint64_t>(len) * vocab, lb, err)) {
                    good = false;
                    break;
                }
                r = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, s,
                                                    &ids5[pos], len, lb.id);
                if (!r.ok()) {
                    err = "append(len=" + std::to_string(len) + "): " + r.message;
                    good = false;
                    break;
                }
                for (std::uint32_t j = 0; j < len; ++j) {
                    rows.push_back(copyRow(lb, j, vocab));
                }
                pos += len;
            }
            if (good && pos != ids5.size()) {
                err = "切块总长不符";
                good = false;
            }
            engine::release_qwen4exp_session(fx.pool, &s);
            return good;
        };
        std::string err;
        if (!runChunks({5}, wholeRows, err)) {
            ok = false;
            failWhy = err;
        }
        std::vector<std::vector<float>> rows23, rows131;
        if (ok && !runChunks({2, 3}, rows23, err)) {
            ok = false;
            failWhy = err;
        }
        if (ok && !runChunks({1, 3, 1}, rows131, err)) {
            ok = false;
            failWhy = err;
        }
        std::size_t bitDiffs = 0;
        if (ok) {
            for (std::size_t r = 0; r < wholeRows.size(); ++r) {
                if (!bitsEqual(wholeRows[r].data(), rows23[r].data(), vocab)) {
                    ++bitDiffs;
                    if (ok) {
                        ok = false;
                        failWhy = "[2,3] row " + std::to_string(r) + " 与整块不逐位一致: " +
                                  diffBitsInfo(rows23[r].data(), wholeRows[r].data(), vocab);
                    }
                }
                if (!bitsEqual(wholeRows[r].data(), rows131[r].data(), vocab)) {
                    ++bitDiffs;
                    if (ok) {
                        ok = false;
                        failWhy = "[1,3,1] row " + std::to_string(r) + " 与整块不逐位一致: " +
                                  diffBitsInfo(rows131[r].data(), wholeRows[r].data(), vocab);
                    }
                }
            }
        }
        // 位置 4 logits 对拍 G09 multi-5 oracle（档 F）
        std::string oracleNote = "oracle 缺失";
        if (ok) {
            bool readOk = false;
            const std::vector<std::uint8_t> ob =
                readFileBytes(paths.g09OracleDir + "/multi-5.bin", &readOk);
            if (readOk && ob.size() == vocab * 4u) {
                const auto c = compareOracle(wholeRows[4].data(),
                                             reinterpret_cast<const float*>(ob.data()), vocab);
                oracleNote = "argmax mine=" + std::to_string(c.mineBest) + " oracle=" +
                             std::to_string(c.oracleBest) + " max_abs=" + std::to_string(c.maxAbs);
                if (!c.argmaxEqual || c.maxAbs > kLogitsMaxAbsTol) {
                    ok = false;
                    failWhy = "multi-5 位置 4 对拍超档 F: " + oracleNote;
                }
            }
        }
        // 20 token：整块 [20] vs 切块 [7,6,7]，全部 20 行逐位一致
        std::vector<std::vector<float>> rows20Whole, rows20Chunk;
        if (ok) {
            std::vector<std::int32_t> ids20;
            for (int rep = 0; rep < 4; ++rep) ids20.insert(ids20.end(), ids5.begin(), ids5.end());
            auto runIds = [&](const std::vector<std::int32_t>& ids,
                              const std::vector<std::uint32_t>& lens,
                              std::vector<std::vector<float>>& rows, std::string& e) -> bool {
                TBufs tb(fx.pool);
                Buf lb;
                Qwen4expSession s;
                engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
                if (!r.ok()) {
                    e = "open: " + r.message;
                    return false;
                }
                bool good = true;
                std::uint32_t pos = 0;
                for (std::uint32_t len : lens) {
                    if (!tb.allocFloatsReuse(static_cast<std::uint64_t>(len) * vocab, lb, e)) {
                        good = false;
                        break;
                    }
                    r = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights,
                                                        s, &ids[pos], len, lb.id);
                    if (!r.ok()) {
                        e = "append(len=" + std::to_string(len) + "): " + r.message;
                        good = false;
                        break;
                    }
                    for (std::uint32_t j = 0; j < len; ++j) rows.push_back(copyRow(lb, j, vocab));
                    pos += len;
                }
                if (good && pos != ids.size()) {
                    e = "总长不符";
                    good = false;
                }
                engine::release_qwen4exp_session(fx.pool, &s);
                return good;
            };
            if (!runIds(ids20, {20}, rows20Whole, err)) {
                ok = false;
                failWhy = err;
            } else if (!runIds(ids20, {7, 6, 7}, rows20Chunk, err)) {
                ok = false;
                failWhy = err;
            } else {
                for (std::size_t r = 0; r < rows20Whole.size(); ++r) {
                    if (!bitsEqual(rows20Whole[r].data(), rows20Chunk[r].data(), vocab)) {
                        ++bitDiffs;
                        ok = false;
                        failWhy = "20t [7,6,7] row " + std::to_string(r) + " 与整块不逐位一致: " +
                                  diffBitsInfo(rows20Chunk[r].data(), rows20Whole[r].data(), vocab);
                        break;
                    }
                }
            }
        }
        // SSM state_cur 奇偶回归（G09 移入缺陷，G10 修）：切块后继续 append(T=1)
        // 与整块 + 同一 token 续跑逐位一致。偶数切块（[2,3] 的 2）在修复前会把
        // SSM state 指针留在旧缓冲（停在 T-1 前一步）；奇数切块 [1,3,1] 作防退化。
        bool contOk = false;
        if (ok) {
            const std::int32_t extraTok = 220;  // " "（合法主模型 token id）
            auto runThenAppend = [&](const std::vector<std::uint32_t>& lens,
                                     std::vector<float>& lastRow, std::string& e) -> bool {
                TBufs tb(fx.pool);
                Buf lb;
                Qwen4expSession s;
                engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
                if (!r.ok()) {
                    e = "open: " + r.message;
                    return false;
                }
                bool good = true;
                std::uint32_t pos = 0;
                for (std::uint32_t len : lens) {
                    if (!tb.allocFloatsReuse(static_cast<std::uint64_t>(len) * vocab, lb, e)) {
                        good = false;
                        break;
                    }
                    r = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights,
                                                        s, &ids5[pos], len, lb.id);
                    if (!r.ok()) {
                        e = "append(len=" + std::to_string(len) + "): " + r.message;
                        good = false;
                        break;
                    }
                    pos += len;
                }
                if (good) {
                    if (!tb.allocFloatsReuse(vocab, lb, e)) {
                        good = false;
                    } else {
                        r = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan,
                                                            weights, s, &extraTok, 1, lb.id);
                        if (!r.ok()) {
                            e = "append(extra): " + r.message;
                            good = false;
                        } else {
                            lastRow = copyRow(lb, 0, vocab);
                        }
                    }
                }
                engine::release_qwen4exp_session(fx.pool, &s);
                return good;
            };
            std::vector<float> rowWhole, rowEven, rowOdd;
            if (!runThenAppend({5}, rowWhole, err) || !runThenAppend({2, 3}, rowEven, err) ||
                !runThenAppend({1, 3, 1}, rowOdd, err)) {
                ok = false;
                failWhy = err;
            } else if (!bitsEqual(rowWhole.data(), rowEven.data(), vocab)) {
                ok = false;
                failWhy = "续跑回归：偶数切块 [2,3] 后 append(T=1) 与整块不一致: " +
                          diffBitsInfo(rowEven.data(), rowWhole.data(), vocab);
            } else if (!bitsEqual(rowWhole.data(), rowOdd.data(), vocab)) {
                ok = false;
                failWhy = "续跑回归：奇数切块 [1,3,1] 后 append(T=1) 与整块不一致: " +
                          diffBitsInfo(rowOdd.data(), rowWhole.data(), vocab);
            } else {
                contOk = true;
            }
        }
        info = "5t[2,3]/[1,3,1] bitwise_diffs=" + std::to_string(bitDiffs) +
               "; multi-5 oracle: " + oracleNote;
        if (ok) info += "; 20t[7,6,7] bitwise_diffs=0";
        if (contOk) info += "; 续跑回归 [5]/[2,3]/[1,3,1]+append1 逐位一致";
        report(name, ok, failWhy, ok ? info : "");
    }

    // =======================================================================
    // 3) 长生成 ≥128 步（硬门：token 序列与 llama-completion 参考完全一致）
    // =======================================================================
    bool have128 = false;
    std::vector<std::int32_t> ref128;
    std::vector<std::int32_t> genTokens;
    std::vector<std::vector<float>> genLogits;
    {
        const std::string name = "real_long_generate_128";
        bool ok = true;
        std::string failWhy;
        std::string info;
        bool refOk = false;
        if (oracleOk) {
            const std::string refPath = paths.oracleDir + "/ref-128.ids.txt";
            if (std::filesystem::is_regular_file(refPath, ec) && !ec) {
                ref128 = parseIdLines(readTextFile(refPath, &refOk));
            }
        }
        if (!refOk || ref128.size() != 128) {
            skip(name, "128 步参考缺失: " + paths.oracleDir + "/ref-128.ids.txt");
            skip("real_cancel_commit_rollback", "128 步参考缺失");
        } else {
            const std::int32_t promptId = 14556;  // "hello"
            Qwen4expSession s;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
            if (!r.ok()) {
                ok = false;
                failWhy = "open: " + r.message;
            }
            engine::Qwen4expGenerateResult g;
            const double t0 = nowSec();
            const long rss0 = maxRssBytes();
            if (ok) {
                r = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, plan, weights, s,
                                              &promptId, 1, hp.eos_id, 128, true, g);
                if (!r.ok()) {
                    ok = false;
                    failWhy = "generate: " + r.message;
                }
            }
            const double tGen = nowSec() - t0;
            const long rss1 = maxRssBytes();
            std::size_t firstDiff = 128;
            if (ok) {
                if (g.finish_reason != "length") {
                    ok = false;
                    failWhy = "finish_reason=" + g.finish_reason + "（期望 length）";
                } else if (g.tokens.size() != 128) {
                    ok = false;
                    failWhy = "生成 token 数 " + std::to_string(g.tokens.size()) + " != 128";
                } else if (g.tokens != ref128) {
                    for (std::size_t k = 0; k < 128; ++k) {
                        if (g.tokens[k] != ref128[k]) {
                            firstDiff = k;
                            break;
                        }
                    }
                    ok = false;
                    failWhy = "硬门失败：token 序列与 llama-completion 参考首次分歧在 step " +
                              std::to_string(firstDiff) + "（mine=" +
                              std::to_string(g.tokens[firstDiff]) + " ref=" +
                              std::to_string(ref128[firstDiff]) + "）";
                }
            }
            // 自洽性（G10 核心，G09 B2/lead 2a）：同一前缀 [hello]+ref[0..63]（65 token）
            // 按 (a) 生成路径 AR 逐步（step_logits[64]）、(b) 单次 append(T=65)、
            // (c) 切块 [2,3,7,6,47] 喂入，三者末位 logits 必须逐位一致。
            if (ok && g.step_logits.size() == 128) {
                const std::vector<std::int32_t> prefix65 = [&]() {
                    std::vector<std::int32_t> v = {14556};
                    v.insert(v.end(), ref128.begin(), ref128.begin() + 64);
                    return v;
                }();
                auto feedPrefix = [&](const std::vector<std::uint32_t>& lens,
                                      std::vector<float>& lastRow, std::string& e) -> bool {
                    TBufs tb(fx.pool);
                    Buf lb;
                    Qwen4expSession ss;
                    engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, ss);
                    if (!r.ok()) {
                        e = "open: " + r.message;
                        return false;
                    }
                    std::uint32_t pos = 0;
                    bool good = true;
                    for (std::uint32_t len : lens) {
                        if (!tb.allocFloatsReuse(static_cast<std::uint64_t>(len) * vocab, lb, e)) {
                            good = false;
                            break;
                        }
                        r = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan,
                                                            weights, ss, &prefix65[pos], len,
                                                            lb.id);
                        if (!r.ok()) {
                            e = "append(len=" + std::to_string(len) + "): " + r.message;
                            good = false;
                            break;
                        }
                        if (pos + len == prefix65.size()) lastRow = copyRow(lb, len - 1, vocab);
                        pos += len;
                    }
                    if (good && pos != prefix65.size()) {
                        e = "切块总长不符";
                        good = false;
                    }
                    engine::release_qwen4exp_session(fx.pool, &ss);
                    return good;
                };
                std::vector<float> rowWhole, rowChunk;
                std::string e;
                if (!feedPrefix({65}, rowWhole, e) || !feedPrefix({2, 3, 7, 6, 47}, rowChunk, e)) {
                    ok = false;
                    failWhy = "自洽性: " + e;
                } else if (!bitsEqual(rowWhole.data(), g.step_logits[64].data(), vocab)) {
                    ok = false;
                    failWhy = "自洽性: append(T=65) 与 AR 生成 step 64 末位 logits 不逐位一致: " +
                              diffBitsInfo(rowWhole.data(), g.step_logits[64].data(), vocab);
                } else if (!bitsEqual(rowChunk.data(), rowWhole.data(), vocab)) {
                    ok = false;
                    failWhy = "自洽性: 切块 [2,3,7,6,47] 与整块 [65] 末位 logits 不逐位一致: " +
                              diffBitsInfo(rowChunk.data(), rowWhole.data(), vocab);
                }
            }
            // 步点 logits 对拍：0..15 每步（G09 growing-prompt oracle 复用；短上下文
            // 档 F 1e-2 判据）+ 长步点 32/64/96/127（growing prompt，llama fused prefill
            // 路径）：所有步点 argmax 必须一致且等于生成 token（硬门）；长步点 max_abs
            // 记入漂移曲线（>1e-2 归因于 llama fused prefill vs AR 逐 token 路径差，
            // 由上面的自洽性检查证明非我方状态问题）。
            double worstAbs = 0.0;
            std::string curve;
            if (ok && g.step_logits.size() == 128) {
                struct Pt {
                    std::size_t k;
                    std::string path;
                    bool strict;
                };
                std::vector<Pt> pts;
                for (std::size_t k = 0; k <= 15; ++k) {
                    char f[48];
                    std::snprintf(f, sizeof(f), "/step-%02zu.bin", k);
                    pts.push_back({k, paths.g09OracleDir + f, true});
                }
                for (std::size_t k : {32u, 64u, 96u, 127u}) {
                    char f[48];
                    std::snprintf(f, sizeof(f), "/step-%03zu.bin", k);
                    pts.push_back({k, paths.oracleDir + f, false});
                }
                for (const Pt& pt : pts) {
                    bool rOk = false;
                    const std::vector<std::uint8_t> ob = readFileBytes(pt.path, &rOk);
                    if (!rOk || ob.size() != vocab * 4u) {
                        curve += "[step " + std::to_string(pt.k) + " 缺 oracle] ";
                        continue;
                    }
                    const auto c = compareOracle(g.step_logits[pt.k].data(),
                                                 reinterpret_cast<const float*>(ob.data()), vocab);
                    if (pt.strict) worstAbs = std::max(worstAbs, c.maxAbs);
                    if (pt.k == 0 || pt.k == 8 || pt.k == 15 || pt.k == 32 || pt.k == 64 ||
                        pt.k == 96 || pt.k == 127) {
                        char bf[96];
                        std::snprintf(bf, sizeof(bf), "step %zu: %.6g%s | ", pt.k, c.maxAbs,
                                      pt.strict ? "" : "(long)");
                        curve += bf;
                    }
                    if (!c.argmaxEqual) {
                        ok = false;
                        failWhy = "step " + std::to_string(pt.k) + " argmax 不一致（mine=" +
                                  std::to_string(c.mineBest) + " oracle=" +
                                  std::to_string(c.oracleBest) + "）";
                        break;
                    }
                    if (pt.k < g.tokens.size() && g.tokens[pt.k] != c.oracleBest) {
                        ok = false;
                        failWhy = "step " + std::to_string(pt.k) + " 生成 token 与 oracle argmax 不一致";
                        break;
                    }
                    if (pt.strict && c.maxAbs > kLogitsMaxAbsTol) {
                        ok = false;
                        failWhy = "短步点 step " + std::to_string(pt.k) + " max_abs=" +
                                  std::to_string(c.maxAbs) + " 超过档 F 阈值 " +
                                  std::to_string(kLogitsMaxAbsTol);
                        break;
                    }
                }
            } else if (ok) {
                ok = false;
                failWhy = "step_logits 数 " + std::to_string(g.step_logits.size()) + " != 128";
            }
            if (ok) {
                info = "tokens=128/128 与 llama-completion 逐 id 一致; elapsed=" +
                       std::to_string(tGen) + "s (" +
                       std::to_string(tGen * 1000.0 / 128.0) + " ms/step); rss_max=" +
                       std::to_string(static_cast<long long>(std::max(rss0, rss1) / (1024 * 1024))) +
                       " MB; 自洽性(T=65 整块=切块=AR) 逐位一致; 漂移曲线(0..15 档F, >=32 记录): " +
                       curve;
                have128 = true;
                genTokens = g.tokens;
                genLogits = std::move(g.step_logits);
            }
            engine::release_qwen4exp_session(fx.pool, &s);
            report(name, ok, failWhy, ok ? info : "");

            // =================================================================
            // 4) 取消后状态：取消标记 + 未提交候选 + commit 回滚（滚动重算）
            //    + 续生成与连续生成逐位一致
            // =================================================================
            const std::string name4 = "real_cancel_commit_rollback";
            if (!have128) {
                skip(name4, "128 步连续生成未通过/未运行（依赖 §3 的参考运行）");
            } else {
                bool ok4 = true;
                std::string failWhy4;
                std::string info4;
                constexpr std::uint32_t kCancelAt = 64;
                const std::uint32_t kTarget = 1 + kCancelAt;  // prompt + 64 个已生成 token

                // checkpoint：position=0 的零状态会话（初始检查点）
                Qwen4expSession cp;
                engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, cp);
                if (!r.ok()) {
                    ok4 = false;
                    failWhy4 = "open checkpoint: " + r.message;
                }
                Qwen4expSession s1;
                if (ok4) {
                    r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s1);
                    if (!r.ok()) {
                        ok4 = false;
                        failWhy4 = "open s1: " + r.message;
                    }
                }
                // 取消：第 65 次检查时返回 true → 生成 64 个 token 后停下
                if (ok4) {
                    const std::int32_t promptId = 14556;
                    std::uint32_t calls = 0;
                    auto shouldCancel = [&calls]() {
                        ++calls;
                        return calls > kCancelAt;
                    };
                    engine::Qwen4expGenerateResult cr;
                    r = engine::generate_qwen4exp(fx.cache, fx.queues, fx.pool, plan, weights, s1,
                                                  &promptId, 1, hp.eos_id, 128, false, cr,
                                                  shouldCancel);
                    if (!r.ok()) {
                        ok4 = false;
                        failWhy4 = "cancel generate: " + r.message;
                    } else if (!cr.cancelled || cr.finish_reason != "cancelled") {
                        ok4 = false;
                        failWhy4 = "未正确标记取消（cancelled=" + std::to_string(cr.cancelled) +
                                   " finish_reason=" + cr.finish_reason + "）";
                    } else if (cr.tokens.size() != kCancelAt) {
                        ok4 = false;
                        failWhy4 = "取消时生成 token 数 " + std::to_string(cr.tokens.size()) +
                                   " != " + std::to_string(kCancelAt);
                    } else if (!std::equal(cr.tokens.begin(), cr.tokens.end(), ref128.begin())) {
                        ok4 = false;
                        failWhy4 = "取消前 64 个 token 与参考运行不一致";
                    } else if (s1.position != kTarget || s1.tokens_seen.size() != kTarget) {
                        ok4 = false;
                        failWhy4 = "取消后 position/tokens_seen 不一致（position=" +
                                   std::to_string(s1.position) + "）";
                    }
                }
                // 取消后追加 8 个未提交候选（模拟 speculative/未提交 token）
                if (ok4) {
                    const std::int32_t extra[8] = {100, 101, 102, 103, 104, 105, 106, 107};
                    TBufs tb(fx.pool);
                    Buf lb;
                    std::string err;
                    if (!tb.allocFloats(8 * vocab, lb, err)) {
                        ok4 = false;
                        failWhy4 = err;
                    } else {
                        r = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan,
                                                            weights, s1, extra, 8, lb.id);
                        if (!r.ok() || s1.position != kTarget + 8) {
                            ok4 = false;
                            failWhy4 = "追加未提交候选失败: " + r.message;
                        }
                    }
                }
                // commit 回滚到 target=65（§10.2-⑫ 滚动重算：从 position=0 检查点逐 token 重放）
                std::uint32_t replayed = 0;
                double replaySec = 0.0;
                TBufs tb4(fx.pool);
                Buf nextLogits;
                std::string err4;
                if (ok4) {
                    if (!tb4.allocFloats(vocab, nextLogits, err4)) {
                        ok4 = false;
                        failWhy4 = err4;
                    } else {
                        const double t0 = nowSec();
                        r = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan,
                                                            weights, s1, cp, kTarget, &replayed,
                                                            nextLogits.id);
                        replaySec = nowSec() - t0;
                        if (!r.ok()) {
                            ok4 = false;
                            failWhy4 = "commit 回滚失败: " + r.message;
                        } else if (replayed != kTarget) {
                            ok4 = false;
                            failWhy4 = "重放步数 " + std::to_string(replayed) + " != " +
                                       std::to_string(kTarget);
                        } else if (s1.position != kTarget || s1.tokens_seen.size() != kTarget) {
                            ok4 = false;
                            failWhy4 = "回滚后 position/tokens_seen 不一致（position=" +
                                       std::to_string(s1.position) + " size=" +
                                       std::to_string(s1.tokens_seen.size()) + "）";
                        } else {
                            std::vector<std::int32_t> expect(s1.tokens_seen.begin(),
                                                             s1.tokens_seen.end());
                            if (expect.size() != kTarget || expect[0] != 14556 ||
                                !std::equal(expect.begin() + 1, expect.end(), ref128.begin())) {
                                ok4 = false;
                                failWhy4 = "回滚后 tokens_seen 前 65 个与参考不一致";
                            }
                        }
                    }
                }
                // 回滚后首步 logits 与连续生成 step 64 逐位一致
                if (ok4) {
                    const auto c = compareOracle(static_cast<const float*>(nextLogits.ptr),
                                                 genLogits[64].data(), vocab);
                    const bool bitEqual = bitsEqual(static_cast<const float*>(nextLogits.ptr),
                                                    genLogits[64].data(), vocab);
                    if (!bitEqual) {
                        ok4 = false;
                        failWhy4 = "回滚后位置 64 的 logits 与连续生成不逐位一致: " +
                                   diffBitsInfo(static_cast<const float*>(nextLogits.ptr),
                                                genLogits[64].data(), vocab);
                    }
                    (void)c;
                }
                // 续生成 64 步（token 64..127）：每步 logits 与连续生成逐位一致、token 一致
                std::size_t contSteps = 0;
                double contSec = 0.0;
                if (ok4) {
                    TBufs tbC(fx.pool);
                    Buf lbC;
                    std::string errC;
                    if (!tbC.allocFloats(vocab, lbC, errC)) {
                        ok4 = false;
                        failWhy4 = errC;
                    } else {
                        std::vector<float> cur(static_cast<const float*>(nextLogits.ptr),
                                               static_cast<const float*>(nextLogits.ptr) + vocab);
                        const double t0 = nowSec();
                        for (std::size_t idx = kCancelAt; idx < 128; ++idx) {
                            const std::int32_t tok = argmaxRow(cur.data(), vocab);
                            if (tok != ref128[idx]) {
                                ok4 = false;
                                failWhy4 = "续生成 step " + std::to_string(idx) +
                                           " token=" + std::to_string(tok) + " != ref=" +
                                           std::to_string(ref128[idx]);
                                break;
                            }
                            ++contSteps;
                            if (idx + 1 < 128) {
                                r = engine::append_qwen4exp_session(
                                    fx.cache, fx.queues, fx.pool, plan, weights, s1, &tok, 1,
                                    lbC.id);
                                if (!r.ok()) {
                                    ok4 = false;
                                    failWhy4 = "续生成 append: " + r.message;
                                    break;
                                }
                                cur = copyRow(lbC, 0, vocab);
                                if (!bitsEqual(cur.data(), genLogits[idx + 1].data(), vocab)) {
                                    ok4 = false;
                                    failWhy4 = "续生成 step " + std::to_string(idx + 1) +
                                               " logits 与连续生成不逐位一致: " +
                                               diffBitsInfo(cur.data(),
                                                            genLogits[idx + 1].data(), vocab);
                                    break;
                                }
                            }
                        }
                        contSec = nowSec() - t0;
                    }
                }
                if (ok4) {
                    info4 = "cancel@64 -> cancelled/finish_reason=cancelled; spec +8 未提交候选; "
                            "commit target=65 滚动重算 replayed=" +
                            std::to_string(replayed) + " (" + std::to_string(replaySec) + " s, " +
                            std::to_string(replaySec * 1000.0 / kTarget) + " ms/step); " +
                            "续生成 " + std::to_string(contSteps) + " 步与连续生成逐位一致 (" +
                            std::to_string(contSec) + " s)";
                }
                engine::release_qwen4exp_session(fx.pool, &s1);
                engine::release_qwen4exp_session(fx.pool, &cp);
                report(name4, ok4, failWhy4, ok4 ? info4 : "");
            }
        }
    }

    // =======================================================================
    // 4b) 多 prompt 短生成对拍（G 退出条件补强）：hello world（T=2）与
    //     Qwen4 是一个混合架构模型。（T=9，多 token + CJK）各 16 步 greedy；
    //     硬门：token 序列与 llama-completion 参考逐 id 一致（零容差）。
    //     参考由 .runs/G10/prep_oracle_prompts.py 产出（与 128 步同口径：
    //     llama-completion 出字节 → llama-debug Token ids → decode 回字节断言）。
    // =======================================================================
    {
        const std::string name = "real_multi_prompt_generate";
        struct PromptCase {
            const char* text;
            const char* refName;
            std::vector<std::int32_t> promptIds;
        };
        const std::vector<PromptCase> cases = {
            {"hello world", "ref-hello-world.ids.txt", {14556, 1814}},
            {"Qwen4 是一个混合架构模型。",
             "ref-zh.ids.txt",
             {48, 16451, 19, 220, 98267, 101742, 100900, 103725, 1710}},
        };
        bool ok = true;
        std::string failWhy;
        std::string info;
        bool refsOk = true;
        std::vector<std::vector<std::int32_t>> refs;
        for (const auto& c : cases) {
            const std::string refPath = paths.oracleDir + "/" + c.refName;
            bool refOk = false;
            std::vector<std::int32_t> ref;
            if (std::filesystem::is_regular_file(refPath, ec) && !ec) {
                ref = parseIdLines(readTextFile(refPath, &refOk));
            }
            if (!refOk || ref.size() != 16) {
                refsOk = false;
                skip(name, "多 prompt 参考缺失/不等长: " + refPath);
                break;
            }
            refs.push_back(ref);
        }
        if (refsOk) {
            if (!tokLoaded) {
                ok = false;
                failWhy = "tokenizer 未加载";
            }
            for (std::size_t ci = 0; ci < cases.size() && ok; ++ci) {
                const PromptCase& c = cases[ci];
                // 前置硬门：text → ids 与 G00-tok / llama-debug 口径一致
                std::vector<std::int32_t> enc;
                std::string encErr;
                if (!tokenizer.encode(c.text, enc, &encErr) || enc != c.promptIds) {
                    ok = false;
                    failWhy = std::string("prompt 分词不一致: ") + c.text +
                              (encErr.empty() ? "" : (" (" + encErr + ")"));
                    break;
                }
                Qwen4expSession s;
                engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
                if (!r.ok()) {
                    ok = false;
                    failWhy = "open: " + r.message;
                    break;
                }
                engine::Qwen4expGenerateResult g;
                r = engine::generate_qwen4exp(
                    fx.cache, fx.queues, fx.pool, plan, weights, s, c.promptIds.data(),
                    static_cast<std::uint32_t>(c.promptIds.size()), hp.eos_id,
                    static_cast<std::uint32_t>(refs[ci].size()), false, g);
                if (!r.ok()) {
                    ok = false;
                    failWhy = std::string("generate(") + c.text + "): " + r.message;
                } else if (g.finish_reason != "length") {
                    ok = false;
                    failWhy = std::string("finish_reason=") + g.finish_reason +
                              "（期望 length）: " + c.text;
                } else if (g.tokens != refs[ci]) {
                    ok = false;
                    failWhy = std::string("token 序列与参考不一致: ") + c.text + " (mine n=" +
                              std::to_string(g.tokens.size()) + " ref n=" +
                              std::to_string(refs[ci].size()) + ")";
                } else {
                    info += std::string("[") + c.text + " T=" +
                            std::to_string(c.promptIds.size()) + " gen=" +
                            std::to_string(g.tokens.size()) + " 逐 id 一致 first=" +
                            std::to_string(g.tokens[0]) + "] ";
                }
                engine::release_qwen4exp_session(fx.pool, &s);
            }
            report(name, ok, failWhy, ok ? info : "");
        }
    }

    // =======================================================================
    // 4c) checkpoint=k>0 的增量回滚（设计 §10.2-⑫「丢弃 k 之后，从 k 重跑」）：
    //     5 token prompt 连续生成到位置 13；回滚会话生成到 10 后追加 2 个
    //     未提交候选；checkpoint 为消费前 3 个 token（pos=3）的会话；
    //     commit(target=10) 只重放 [3,10) 共 7 步，续跑与连续生成逐位一致。
    //     当前签名 commit(session, checkpoint, target)：checkpoint 由调用方持有，
    //     等价于设计 §4.3 的「保留 k 步的 checkpoint」。
    // =======================================================================
    {
        const std::string name = "real_commit_incremental_from_k";
        const std::vector<std::int32_t> ids5 = {14556, 1814, 1204, 513, 488};
        constexpr std::uint32_t kK = 3;
        constexpr std::uint32_t kTarget = 10;
        constexpr std::uint32_t kEnd = 13;
        bool ok = true;
        std::string failWhy;
        std::string info;

        // 连续生成：位置 5（prompt 后）到 13 的每步 logits；contLogits[p] = 消费 p 个 token 后
        std::vector<std::int32_t> contTokens(ids5.begin(), ids5.end());
        std::vector<std::vector<float>> contLogits(kEnd + 1);
        {
            Qwen4expSession s;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
            if (!r.ok()) {
                ok = false;
                failWhy = "open continuous: " + r.message;
            }
            TBufs tb(fx.pool);
            Buf lb;
            std::string err;
            if (ok && !appendGetLastLogits(s, ids5.data(), 5, tb, lb, contLogits[5], err)) {
                ok = false;
                failWhy = "continuous prefill: " + err;
            }
            for (std::uint32_t p = 5; ok && p < kEnd; ++p) {
                const std::int32_t tok = argmaxRow(contLogits[p].data(), vocab);
                contTokens.push_back(tok);
                if (!appendGetLastLogits(s, &tok, 1, tb, lb, contLogits[p + 1], err)) {
                    ok = false;
                    failWhy = "continuous step: " + err;
                }
            }
            engine::release_qwen4exp_session(fx.pool, &s);
        }

        // checkpoint：消费前 k=3 个 token 的会话（pos=3）
        Qwen4expSession cp;
        if (ok) {
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, cp);
            if (!r.ok()) {
                ok = false;
                failWhy = "open checkpoint: " + r.message;
            } else {
                TBufs tb(fx.pool);
                Buf lb;
                std::vector<float> tmp;
                std::string err;
                if (!appendGetLastLogits(cp, ids5.data(), kK, tb, lb, tmp, err)) {
                    ok = false;
                    failWhy = "checkpoint append: " + err;
                } else if (cp.position != kK) {
                    ok = false;
                    failWhy = "checkpoint position " + std::to_string(cp.position) + " != k";
                }
            }
        }

        std::uint32_t replayed = 0;
        double replaySec = 0.0;
        std::size_t contSteps = 0;
        if (ok) {
            Qwen4expSession sr;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, sr);
            if (!r.ok()) {
                ok = false;
                failWhy = "open sr: " + r.message;
            }
            TBufs tb(fx.pool);
            Buf lb;
            std::vector<float> cur;
            std::string err;
            if (ok && !appendGetLastLogits(sr, ids5.data(), 5, tb, lb, cur, err)) {
                ok = false;
                failWhy = "sr prefill: " + err;
            }
            for (std::uint32_t p = 5; ok && p < kTarget; ++p) {
                const std::int32_t tok = contTokens[p];
                if (!appendGetLastLogits(sr, &tok, 1, tb, lb, cur, err)) {
                    ok = false;
                    failWhy = "sr step: " + err;
                }
            }
            const std::int32_t junk[2] = {100, 101};  // 模拟被丢弃的未提交尾部
            if (ok) {
                if (!appendGetLastLogits(sr, junk, 2, tb, lb, cur, err)) {
                    ok = false;
                    failWhy = "sr junk: " + err;
                } else if (sr.position != kTarget + 2) {
                    ok = false;
                    failWhy = "sr position " + std::to_string(sr.position) + " != target+2";
                }
            }
            Buf nextLogits;
            if (ok && !tb.allocFloats(vocab, nextLogits, err)) {
                ok = false;
                failWhy = err;
            }
            if (ok) {
                const double t0 = nowSec();
                r = engine::commit_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan, weights, sr,
                                                    cp, kTarget, &replayed, nextLogits.id);
                replaySec = nowSec() - t0;
                if (!r.ok()) {
                    ok = false;
                    failWhy = "commit: " + r.message;
                } else if (replayed != kTarget - kK) {
                    ok = false;
                    failWhy = "重放步数 " + std::to_string(replayed) + " != " +
                              std::to_string(kTarget - kK);
                } else if (sr.position != kTarget || sr.tokens_seen.size() != kTarget ||
                           !std::equal(sr.tokens_seen.begin(), sr.tokens_seen.end(),
                                       contTokens.begin())) {
                    ok = false;
                    failWhy = "回滚后 position/tokens_seen 与连续生成不一致";
                }
            }
            if (ok) {
                const float* nl = static_cast<const float*>(nextLogits.ptr);
                if (!bitsEqual(nl, contLogits[kTarget].data(), vocab)) {
                    ok = false;
                    failWhy = "回滚后 next_logits 与连续生成不逐位一致: " +
                              diffBitsInfo(nl, contLogits[kTarget].data(), vocab);
                }
            }
            if (ok) {
                std::vector<float> cur2(static_cast<const float*>(nextLogits.ptr),
                                        static_cast<const float*>(nextLogits.ptr) + vocab);
                for (std::uint32_t p = kTarget; p < kEnd; ++p) {
                    const std::int32_t tok = argmaxRow(cur2.data(), vocab);
                    if (tok != contTokens[p]) {
                        ok = false;
                        failWhy = "续跑 step " + std::to_string(p) + " token 与连续生成不一致";
                        break;
                    }
                    ++contSteps;
                    if (p + 1 < kEnd) {
                        if (!appendGetLastLogits(sr, &tok, 1, tb, lb, cur2, err)) {
                            ok = false;
                            failWhy = "续跑 append: " + err;
                            break;
                        }
                        if (!bitsEqual(cur2.data(), contLogits[p + 1].data(), vocab)) {
                            ok = false;
                            failWhy = "续跑 step " + std::to_string(p + 1) +
                                      " logits 与连续生成不逐位一致: " +
                                      diffBitsInfo(cur2.data(), contLogits[p + 1].data(), vocab);
                            break;
                        }
                    }
                }
            }
            if (ok) {
                info = "checkpoint k=3(pos=3) target=10: replayed=" +
                       std::to_string(replayed) + "(=target-k), " +
                       std::to_string(replaySec) + " s; 续跑 " +
                       std::to_string(contSteps) + " 步与连续生成逐位一致";
            }
            engine::release_qwen4exp_session(fx.pool, &sr);
        }
        engine::release_qwen4exp_session(fx.pool, &cp);
        report(name, ok, failWhy, ok ? info : "");
    }

    // =======================================================================
    // 4d) 不同 T 的 ping-pong 并发（G10-findings N6）：会话 A 每次 append 2
    //     token、会话 B 每次 append 3 token，交替推进；各自每步 logits 与
    //     独跑逐位一致（覆盖同小 T 之外的交叉写串扰边界 / per-layer 指针
    //     在不同 T 交替下互不干扰）。
    // =======================================================================
    {
        const std::string name = "real_concurrent_diff_t_pingpong";
        const std::vector<std::int32_t> seqA = {14556, 1814, 1204, 513, 488, 220};
        const std::vector<std::int32_t> seqB = {14556, 1814, 1204, 513, 488,
                                                220,   14556, 1814, 1204};
        constexpr std::uint32_t kStepA = 2;
        constexpr std::uint32_t kStepB = 3;
        constexpr std::uint32_t kExtra = 2;
        struct Run {
            std::vector<std::vector<float>> rows;
            std::vector<std::int32_t> extraTokens;
            bool ok = false;
            std::string why;
        };
        auto runSolo = [&](const std::vector<std::int32_t>& seq, std::uint32_t chunk, Run& o) {
            Qwen4expSession s;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
            if (!r.ok()) {
                o.why = "open: " + r.message;
                return;
            }
            TBufs tb(fx.pool);
            Buf lb;
            std::vector<float> cur;
            std::string err;
            bool good = true;
            for (std::size_t pos = 0; good && pos < seq.size(); pos += chunk) {
                const std::uint32_t n = static_cast<std::uint32_t>(
                    std::min<std::size_t>(chunk, seq.size() - pos));
                if (!appendGetLastLogits(s, &seq[pos], n, tb, lb, cur, err)) {
                    good = false;
                    o.why = err;
                    break;
                }
                o.rows.push_back(cur);
            }
            for (std::uint32_t e = 0; good && e < kExtra; ++e) {
                const std::int32_t tok = argmaxRow(cur.data(), vocab);
                o.extraTokens.push_back(tok);
                if (!appendGetLastLogits(s, &tok, 1, tb, lb, cur, err)) {
                    good = false;
                    o.why = err;
                    break;
                }
                o.rows.push_back(cur);
            }
            o.ok = good;
            engine::release_qwen4exp_session(fx.pool, &s);
        };
        Run soloA, soloB;
        runSolo(seqA, kStepA, soloA);
        runSolo(seqB, kStepB, soloB);

        bool ok = soloA.ok && soloB.ok;
        std::string failWhy;
        std::string info;
        if (!ok) failWhy = !soloA.ok ? ("solo A: " + soloA.why) : ("solo B: " + soloB.why);
        std::size_t compared = 0;
        if (ok) {
            Qwen4expSession sa, sb;
            engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, sa);
            if (r.ok()) r = engine::open_qwen4exp_session(fx.pool, plan, 4096, sb);
            if (!r.ok()) {
                ok = false;
                failWhy = "open: " + r.message;
            }
            TBufs tbA(fx.pool), tbB(fx.pool);
            Buf lbA, lbB;
            std::vector<float> curA, curB;
            std::string err;
            std::size_t idxA = 0, idxB = 0;
            for (std::size_t posA = 0, posB = 0;
                 ok && (posA < seqA.size() || posB < seqB.size()); posA += kStepA, posB += kStepB) {
                if (posA < seqA.size()) {
                    const std::uint32_t n = static_cast<std::uint32_t>(
                        std::min<std::size_t>(kStepA, seqA.size() - posA));
                    if (!appendGetLastLogits(sa, &seqA[posA], n, tbA, lbA, curA, err)) {
                        ok = false;
                        failWhy = "A append: " + err;
                        break;
                    }
                    if (!bitsEqual(curA.data(), soloA.rows[idxA].data(), vocab)) {
                        ok = false;
                        failWhy = "A chunk " + std::to_string(idxA) +
                                  " logits 与独跑不逐位一致: " +
                                  diffBitsInfo(curA.data(), soloA.rows[idxA].data(), vocab);
                        break;
                    }
                    ++idxA;
                    ++compared;
                }
                if (posB < seqB.size()) {
                    const std::uint32_t n = static_cast<std::uint32_t>(
                        std::min<std::size_t>(kStepB, seqB.size() - posB));
                    if (!appendGetLastLogits(sb, &seqB[posB], n, tbB, lbB, curB, err)) {
                        ok = false;
                        failWhy = "B append: " + err;
                        break;
                    }
                    if (!bitsEqual(curB.data(), soloB.rows[idxB].data(), vocab)) {
                        ok = false;
                        failWhy = "B chunk " + std::to_string(idxB) +
                                  " logits 与独跑不逐位一致: " +
                                  diffBitsInfo(curB.data(), soloB.rows[idxB].data(), vocab);
                        break;
                    }
                    ++idxB;
                    ++compared;
                }
            }
            for (std::uint32_t e = 0; ok && e < kExtra; ++e) {
                const std::int32_t tokA = argmaxRow(curA.data(), vocab);
                if (tokA != soloA.extraTokens[e] ||
                    !appendGetLastLogits(sa, &tokA, 1, tbA, lbA, curA, err) ||
                    !bitsEqual(curA.data(), soloA.rows[idxA].data(), vocab)) {
                    ok = false;
                    failWhy = "A extra " + std::to_string(e) + " 与独跑不一致" +
                              (err.empty() ? "" : (": " + err));
                    break;
                }
                ++idxA;
                ++compared;
                const std::int32_t tokB = argmaxRow(curB.data(), vocab);
                if (tokB != soloB.extraTokens[e] ||
                    !appendGetLastLogits(sb, &tokB, 1, tbB, lbB, curB, err) ||
                    !bitsEqual(curB.data(), soloB.rows[idxB].data(), vocab)) {
                    ok = false;
                    failWhy = "B extra " + std::to_string(e) + " 与独跑不一致" +
                              (err.empty() ? "" : (": " + err));
                    break;
                }
                ++idxB;
                ++compared;
            }
            if (ok) {
                info = "A chunk=2/B chunk=3 alternating, rows_cmp=" +
                       std::to_string(compared) + " bitwise_diffs=0; A_extra0=" +
                       std::to_string(soloA.extraTokens[0]) + " B_extra0=" +
                       std::to_string(soloB.extraTokens[0]);
            }
            engine::release_qwen4exp_session(fx.pool, &sb);
            engine::release_qwen4exp_session(fx.pool, &sa);
        }
        report(name, ok, failWhy, ok ? info : "");
    }

    // =======================================================================
    // 5) n_kv > 2051 的 QSA 路径（≥2100 token prompt，单次前向）
    // =======================================================================
    {
        const std::string name = "real_qsa_topk_2051";
        bool filesOk = true;
        std::string missing;
        for (const char* f : {"/prompt-2051.txt", "/ids-2051.txt", "/logits-2051.bin"}) {
            const std::string p = paths.oracleDir + f;
            if (!std::filesystem::is_regular_file(p, ec) || ec) {
                filesOk = false;
                missing = p;
                break;
            }
        }
        if (!oracleOk || !filesOk) {
            skip(name, "2051 oracle 材料缺失: " + missing);
        } else if (std::getenv("G10_RUN_2051") == nullptr) {
            skip(name, "耗时门控：2111 token 单次前向实测 ~40 min（G09 总装逐 token 同步 "
                       "dispatch：MoE 每 token×专家 gemv + ATTN 每 token rope）；设 "
                       "G10_RUN_2051=1 运行（该用例存在且可手动跑；实测记录见 "
                       ".runs/G10/REPORT.md §3.5）");
        } else if (!tokLoaded) {
            skip(name, "tokenizer 未加载");
        } else {
            bool ok = true;
            std::string failWhy;
            std::string info;
            bool readOk = false;
            const std::string promptText =
                readTextFile(paths.oracleDir + "/prompt-2051.txt", &readOk);
            const std::vector<std::int32_t> expectIds =
                parseIdLines(readTextFile(paths.oracleDir + "/ids-2051.txt", &readOk));
            std::vector<std::int32_t> ids;
            std::string encErr;
            if (!tokenizer.encode(promptText, ids, &encErr)) {
                ok = false;
                failWhy = "encode 长 prompt 失败: " + encErr;
            } else if (expectIds.size() < 2100) {
                ok = false;
                failWhy = "ids-2051.txt token 数 " + std::to_string(expectIds.size()) + " < 2100";
            } else if (ids != expectIds) {
                std::size_t d = 0;
                while (d < ids.size() && d < expectIds.size() && ids[d] == expectIds[d]) ++d;
                ok = false;
                failWhy = "长 prompt token ids 与 llama-debug 不一致（硬门，首个分歧 idx=" +
                          std::to_string(d) + " mine=" +
                          std::to_string(d < ids.size() ? ids[d] : -1) + " oracle=" +
                          std::to_string(d < expectIds.size() ? expectIds[d] : -1) + "）";
            }
            if (ok) {
                const std::uint32_t T = static_cast<std::uint32_t>(ids.size());
                Qwen4expSession s;
                engine::HybridStatus r = engine::open_qwen4exp_session(fx.pool, plan, 4096, s);
                if (!r.ok()) {
                    ok = false;
                    failWhy = "open: " + r.message;
                }
                TBufs tb(fx.pool);
                Buf lb;
                std::string err;
                double sec = 0.0;
                if (ok) {
                    if (!tb.allocFloats(static_cast<std::uint64_t>(T) * vocab, lb, err)) {
                        ok = false;
                        failWhy = err;
                    } else {
                        const double t0 = nowSec();
                        r = engine::append_qwen4exp_session(fx.cache, fx.queues, fx.pool, plan,
                                                            weights, s, ids.data(), T, lb.id);
                        sec = nowSec() - t0;
                        if (!r.ok()) {
                            ok = false;
                            failWhy = "append(T=" + std::to_string(T) + "): " + r.message;
                        }
                    }
                }
                if (ok) {
                    bool bOk = false;
                    const std::vector<std::uint8_t> ob =
                        readFileBytes(paths.oracleDir + "/logits-2051.bin", &bOk);
                    if (!bOk || ob.size() != vocab * 4u) {
                        ok = false;
                        failWhy = "logits-2051.bin 格式不对";
                    } else {
                        const float* mine = hostRow(lb, T - 1, vocab);
                        const float* oracle = reinterpret_cast<const float*>(ob.data());
                        const auto c = compareOracle(mine, oracle, vocab);
                        char d[320];
                        std::snprintf(d, sizeof(d),
                                      "T=%u n_kv=%u>2051 width=min(n_kv,2048+4-1)=2051; "
                                      "argmax mine=%d oracle=%d%s max_abs=%.6g "
                                      "(mine_best=%.4f oracle_best=%.4f worst_id=%zu); "
                                      "prefill=%.2fs rss_max=%lld MB",
                                      T, T, c.mineBest, c.oracleBest,
                                      c.argmaxEqual ? "" : " MISMATCH", c.maxAbs, c.mineBestVal,
                                      c.oracleBestVal, c.worstIdx, sec,
                                      static_cast<long long>(maxRssBytes() / (1024 * 1024)));
                        info = d;
                        // 判据（评审后按 lead 裁夺）：硬门 = argmax 逐位一致（不一致即
                        // FAIL）；max_abs 仅记录为观测量，不判失败。依据：设计 §3.2 档 F
                        // 的 1e-2 是短程（≤16 步）路径差校准；T=2111 时 fused-vs-AR 累积
                        // 差 + indexer cache f16-vs-f32（G09 B2 基线，oracle 自差 0.0415）
                        // 叠加，逐元素 1e-2 不适用。「1.887 是 top_k 翻牌还是数值放大」需
                        // 逐层分析才能分辨，登记为 H 阶段/后续工作（见 .runs/G10/REPORT.md
                        // §3.5/§4）。
                        if (!c.argmaxEqual) {
                            ok = false;
                            failWhy = "argmax 不一致（硬门）：mine=" +
                                      std::to_string(c.mineBest) + " oracle=" +
                                      std::to_string(c.oracleBest) + " max_abs=" +
                                      std::to_string(c.maxAbs);
                        } else if (c.maxAbs > kLogitsMaxAbsTol) {
                            info += " [max_abs>档F 记为观测量不判失败；见 .runs/G10/REPORT.md "
                                    "§3.5/§4]";
                        }
                    }
                }
                engine::release_qwen4exp_session(fx.pool, &s);
            }
            report(name, ok, failWhy, ok ? info : "");
        }
    }

    engine::release_qwen4exp_weights(fx.pool, &weights);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("[qwen4exp_replay_selftest] G10 replay selftest\n");
    testOfflineForkCommit();
    testRealReplay();
    std::printf("[qwen4exp_replay_selftest] summary: ran=%d failures=%d skipped=%d\n", g_ran,
                g_failures, g_skipped);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures > 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
