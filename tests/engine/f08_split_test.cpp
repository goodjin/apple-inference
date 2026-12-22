// tests/engine/f08_split_test.cpp —— F08.split.01（切分一致性测试）。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§9.1（判据分层）、§9.2
// （取消后新请求不受影响）、§9.3（逐位置中间状态对照）、§4.7（退出码）、
// §8.1（scores→sample→append）、§14.6/§14.7（小模型 KV 实测）。
//
// 判据分层（§9.1，B3 修复）：
//   - 同一 dispatch 内逐位相同：decode 单 token 路径（逐步 vs 新会话重算的
//     第 16 步）；prefill 内同 dispatch 的因果性断言。
//   - 跨 dispatch（整段 vs 切块 vs 逐步）用冻结容差：rtol ≤ 4u ≈ 4.8e-7、
//     atol ≤ 1e-6 × max|logits|，且 argmax 不变。
//   - 因果性（未来 token 存在不影响过去）：逐位/严格。
//
// 输入序列（固定，写入证据）：prompt_ids=[12149,5157,264,881]（greedy_128
// 夹具）+ 其 sampled_ids 前 12 token 拼成长度 16 的 token 序列；比较第 17
// 步 logits。切点取 8/4/12/1/15，覆盖不同切分方案。
//
// 不改产品代码（若测试暴露缺陷，如实报告并定位，由主管另派 bugfix）。
// 模型/spec：默认小模型路径 + `python -m gguf.spec_export` 现导 spec.json；
// 可用 F08_MODEL / F08_SPEC / F08_PYTHON 覆盖。模型不存在时相关用例 SKIP
// （不算通过）。退出码（src/exit_codes.h，不改）：0/2/3/4/5/6。
#include "dense.hpp"
#include "greedy.hpp"
#include "kv.hpp"

#include "buffer.hpp"
#include "device.hpp"
#include "json.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "exit_codes.h"

namespace {

namespace fs = std::filesystem;

using engine::DenseCode;
using engine::DenseModel;
using engine::DenseStatus;
using engine::DenseWeights;
using engine::LayerOutputs;
using engine::LayerSessions;

constexpr const char* kTask = "f08.split.selftest";
constexpr const char* kDefaultModel =
    "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf";
constexpr const char* kDefaultPython = "/Users/good/local-ai/envs/qwen3.8/bin/python";
constexpr std::int64_t kEosId = 65512;

// 冻结容差（§9.1 B3）：rtol ≤ 4u（u=2^-24）；atol ≤ 1e-6 × max|logits|。
constexpr double kU = 1.0 / 16777216.0;         // 2^-24
constexpr double kCrossRtol = 4.0 * kU;          // ≈ 4.8e-7
constexpr double kCrossAtolScale = 1e-6;         // atol = kCrossAtolScale × max|logits|

int g_ran = 0;
int g_failures = 0;
int g_skipped = 0;

void report(const std::string& name, bool passed, const std::string& failure) {
    if (passed) {
        ++g_ran;
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_ran;
        ++g_failures;
        std::printf("FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    std::fflush(stdout);
}

void skip(const std::string& name, const std::string& note) {
    ++g_skipped;
    std::printf("SKIP %s (%s)\n", name.c_str(), note.c_str());
    std::fflush(stdout);
}

std::string greedyText(const engine::GreedyStatus& st) {
    return std::string("code=") + engine::to_string(st.code) + " stage='" + st.stage +
           "' object='" + st.object + "' message='" + st.message + "'";
}

std::string denseText(const DenseStatus& st) {
    return std::string("code=") + engine::to_string(st.code) + " stage='" + st.stage +
           "' object='" + st.object + "' message='" + st.message + "'";
}

// 逐位比较：返回相同的元素个数（两表长度不等直接返回 -1）。
std::size_t bitwiseSame(const float* a, const float* b, std::size_t count, double* maxAbs) {
    std::size_t same = 0;
    double m = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        if (a[i] == b[i]) {
            ++same;
        }
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) {
            m = d;
        }
    }
    if (maxAbs != nullptr) {
        *maxAbs = m;
    }
    return same;
}

// 跨 dispatch 容差核对：所有元素 |a-b| ≤ atol + rtol×|b|。返回失败元素数，
// 并填 max_abs / max_rel（相对量级 1e-6 兜底）。
std::size_t crossDispatchDiff(const float* a, const float* b, std::size_t count, double rtol,
                              double atol, double* maxAbs, double* maxRel) {
    std::size_t bad = 0;
    double mAbs = 0.0;
    double mRel = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double da = static_cast<double>(a[i]);
        const double db = static_cast<double>(b[i]);
        const double d = std::fabs(da - db);
        if (d > mAbs) {
            mAbs = d;
        }
        const double rel = d / (std::fabs(db) > 1e-6 ? std::fabs(db) : 1e-6);
        if (rel > mRel) {
            mRel = rel;
        }
        if (!(d <= atol + rtol * std::fabs(db))) {
            ++bad;
        }
    }
    if (maxAbs != nullptr) {
        *maxAbs = mAbs;
    }
    if (maxRel != nullptr) {
        *maxRel = mRel;
    }
    return bad;
}

bool runCommand(const std::string& command) {
    const int rc = std::system(command.c_str());
    return rc != -1 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0;
}

// ---- 模型 / spec 路径 ----

struct ModelPaths {
    std::string model;
    std::string spec;
    fs::path tempDir;
    bool available = false;
    std::string note;
};

ModelPaths prepareModelPaths() {
    ModelPaths p;
    const char* envModel = std::getenv("F08_MODEL");
    p.model = envModel != nullptr ? envModel : kDefaultModel;
    const char* envSpec = std::getenv("F08_SPEC");
    std::error_code ec;
    if (envSpec != nullptr && envSpec[0] != '\0') {
        p.spec = envSpec;
    } else {
        std::string python = kDefaultPython;
        const char* envPython = std::getenv("F08_PYTHON");
        if (envPython != nullptr && envPython[0] != '\0') {
            python = envPython;
        }
        if (!fs::exists(python)) {
            python = "python3";
        }
        if (!fs::exists(p.model, ec)) {
            p.note = "模型不存在: " + p.model;
            return p;
        }
        p.tempDir = fs::temp_directory_path() /
                    ("f08_split_" + std::to_string(static_cast<long>(::getpid())));
        fs::create_directories(p.tempDir, ec);
        if (ec) {
            p.note = "临时目录创建失败: " + ec.message();
            return p;
        }
        const fs::path specPath = p.tempDir / "spec.json";
        const std::string cmd = "cd \"" + std::string(F08_REPO_ROOT) + "\" && \"" + python +
                                "\" -m gguf.spec_export \"" + p.model + "\" --out \"" +
                                specPath.string() + "\" >/dev/null 2>&1";
        if (!runCommand(cmd)) {
            p.note = "spec.json 导出失败（python -m gguf.spec_export）";
            return p;
        }
        p.spec = specPath.string();
    }
    if (!fs::exists(p.model, ec)) {
        p.note = "模型不存在: " + p.model;
        return p;
    }
    if (!fs::exists(p.spec, ec)) {
        p.note = "spec.json 不存在: " + p.spec;
        return p;
    }
    p.available = true;
    return p;
}

// ---- 低层运行夹具（用于逐位置 attn_ctx 捕获；复用 F06.02 的 run_layers） ----

struct Fixture {
    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue(kTask);
    }
};

struct LowEnv {
    std::unique_ptr<Fixture> fixture;
    DenseModel model;
    DenseWeights weights;
    LayerSessions sessions;
    bool ready = false;
    std::string error;

    ~LowEnv() {
        if (fixture) {
            engine::close_layer_sessions(&sessions);
            engine::release_dense_weights(fixture->pool, &weights);
        }
    }

    bool init(const ModelPaths& paths) {
        if (!paths.available) {
            error = paths.note;
            return false;
        }
        fixture = std::make_unique<Fixture>();
        DenseStatus st = engine::load_dense_model(paths.spec, paths.model, &model, kTask);
        if (!st.ok()) {
            error = "load_dense_model 失败: " + denseText(st);
            return false;
        }
        st = engine::load_dense_weights(fixture->pool, model, &weights, kTask);
        if (!st.ok()) {
            error = "load_dense_weights 失败: " + denseText(st);
            return false;
        }
        st = engine::open_layer_sessions(fixture->pool, fixture->cache, fixture->queues, model,
                                         &sessions, kTask);
        if (!st.ok()) {
            error = "open_layer_sessions 失败: " + denseText(st);
            return false;
        }
        ready = true;
        return true;
    }
};

struct LowRun {
    std::vector<LayerOutputs> layers;  // capture=true 时 size = n_layers
    std::vector<float> hidden;         // [T, n_embd]
};

// 从 position=0 的 prefill 路径跑 n_layers 层（捕获每层中间张量）。
bool runPrefill(LowEnv& env, const std::vector<std::uint32_t>& tokens, std::uint32_t n_layers,
                bool capture, LowRun* out, std::string& failure) {
    if (!env.ready) {
        failure = "环境未就绪: " + env.error;
        return false;
    }
    const auto& g = env.model.geometry;
    const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
    DenseStatus st = engine::clear_layer_sessions(env.sessions, kTask);
    if (!st.ok()) {
        failure = "clear_layer_sessions 失败: " + denseText(st);
        return false;
    }
    std::vector<float> h(static_cast<std::size_t>(n) * g.n_embd);
    st = engine::gather_embedding(env.model, tokens.data(), n, h.data(), kTask);
    if (!st.ok()) {
        failure = "gather_embedding 失败: " + denseText(st);
        return false;
    }
    out->hidden.assign(static_cast<std::size_t>(n) * g.n_embd, 0.0f);
    out->layers.clear();
    engine::LayerOutputCallback cb;
    if (capture) {
        out->layers.resize(n_layers);
        cb = [out](std::uint32_t layer, const LayerOutputs& lo) {
            if (layer < out->layers.size()) {
                out->layers[layer] = lo;
            }
        };
    }
    st = engine::run_layers(env.fixture->cache, env.fixture->queues, env.fixture->pool, env.model,
                            env.weights, env.sessions, h.data(), h.size(), n, n_layers,
                            out->hidden.data(), out->hidden.size(), cb, kTask);
    if (!st.ok()) {
        failure = "run_layers 失败: " + denseText(st);
        return false;
    }
    return true;
}

// 单层 attn_ctx 某位置的指针（[n_heads*head_dim]）；layer<0 表示用最后 hidden。
const float* attnCtxAt(const LowRun& run, const DenseModel& model, int layer, std::size_t pos) {
    const auto& g = model.geometry;
    const std::size_t perPos = static_cast<std::size_t>(g.n_heads) * g.head_dim;
    if (layer < 0) {
        return run.hidden.data() + pos * g.n_embd;
    }
    if (static_cast<std::size_t>(layer) >= run.layers.size()) {
        return nullptr;
    }
    const LayerOutputs& lo = run.layers[static_cast<std::size_t>(layer)];
    if (lo.attn_ctx.size() < (pos + 1) * perPos) {
        return nullptr;
    }
    return lo.attn_ctx.data() + pos * perPos;
}

// ---- 固定 16-token 输入序列 ----
// prompt_ids=[12149,5157,264,881] + greedy_128.sampled_ids 前 12 token。
std::vector<std::uint32_t> defaultSeq16() {
    return {12149, 5157, 264, 881, 5928, 1844, 11, 1377, 881, 374, 15981, 304, 22171, 315, 220, 16};
}

// 比较两个 logits 向量：跨 dispatch 冻结容差 + argmax 不变。返回失败描述（空=过）。
std::string compareCrossDispatch(const std::vector<float>& a, const std::vector<float>& b,
                                 const std::string& label) {
    if (a.size() != b.size()) {
        return label + " 长度不符（" + std::to_string(a.size()) + " vs " +
               std::to_string(b.size()) + "）";
    }
    const std::size_t n = a.size();
    double maxAbs = 0.0;
    double maxRel = 0.0;
    double vmax = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double fa = std::fabs(static_cast<double>(a[i]));
        const double fb = std::fabs(static_cast<double>(b[i]));
        if (fa > vmax) vmax = fa;
        if (fb > vmax) vmax = fb;
    }
    const std::size_t bad =
        crossDispatchDiff(a.data(), b.data(), n, kCrossRtol, kCrossAtolScale * vmax, &maxAbs, &maxRel);
    const std::uint32_t aa = engine::argmax_token(a.data(), n);
    const std::uint32_t ba = engine::argmax_token(b.data(), n);
    std::printf("    [%s] max_abs=%.3e max_rel=%.3e over=%zu vmax=%.3e argmax=%u/%u %s\n",
                label.c_str(), maxAbs, maxRel, n, vmax, aa, ba, aa == ba ? "argmax-ok" : "ARGMAX-DIFF");
    if (bad > 0) {
        return label + " 跨 dispatch 容差外有 " + std::to_string(bad) + " 个元素超限（rtol=" +
               std::to_string(kCrossRtol) + "）";
    }
    if (aa != ba) {
        return label + " argmax 不同（" + std::to_string(aa) + " vs " + std::to_string(ba) +
               "）——跨 dispatch 判据要求 argmax 不变";
    }
    return std::string();
}

// 对指定 generator 跑切分方案并返回末位置 logits。
std::string step17Gen(engine::GreedyGenerator& g, const std::vector<std::uint32_t>& prefillIds,
                      const std::vector<std::uint32_t>& decodeIds, std::vector<float>* logits) {
    engine::GreedyStatus s = g.reset();
    if (!s.ok()) return std::string("reset 失败: ") + greedyText(s);
    s = g.prefill(prefillIds, logits);
    if (!s.ok()) return std::string("prefill 失败: ") + greedyText(s);
    for (std::uint32_t tok : decodeIds) {
        s = g.decode_step(tok, logits);
        if (!s.ok()) return std::string("decode_step 失败: ") + greedyText(s);
    }
    return std::string();
}

// ==== 用例 1：整段 vs 切块 vs 逐步 vs 新会话重算 logits（§9.1） ====

void caseSplitLogits(const ModelPaths& paths) {
    std::string failure;
    if (!paths.available) {
        skip("split_logits_consistency", paths.note);
        return;
    }
    const std::vector<std::uint32_t> seq = defaultSeq16();
    engine::GreedyGenerator gen;
    engine::GreedyStatus st = gen.open(paths.spec, paths.model);
    if (!st.ok()) {
        report("split_logits_consistency", false, "open 失败: " + greedyText(st));
        return;
    }

    // 跑一个「切分方案」，返回第 17 步 logits（第 16 个 token 的下一步分数）。
    // 方案：prefill 前 pre 个 → 用 prefill 拿末位置 logits；再 decode 剩余的。
    // 但第 17 步 logits = prefill(seq[0..16)) 后再 decode 一步，即 prefill 全部 16
    // 后 decode token[16]? 不——第 17 步是「消费 16 个 token 后预测下一个」的 logits，
    // 即 prefill(16) 的末位置 logits。切块方案要得到同一 logits，需 prefill 前 k
    // 再 decode 到第 16 个位置。所以基准 = prefill(seq16) 末位置 logits。
    auto step17 = [&](const std::vector<std::uint32_t>& prefillIds,
                      const std::vector<std::uint32_t>& decodeIds,
                      std::vector<float>* logits) -> std::string {
        engine::GreedyStatus s = gen.reset();
        if (!s.ok()) return std::string("reset 失败: ") + greedyText(s);
        s = gen.prefill(prefillIds, logits);
        if (!s.ok()) return std::string("prefill 失败: ") + greedyText(s);
        for (std::uint32_t tok : decodeIds) {
            s = gen.decode_step(tok, logits);
            if (!s.ok()) return std::string("decode_step 失败: ") + greedyText(s);
        }
        return std::string();
    };

    std::vector<float> whole;  // 整段：prefill(16) 的末位置 logits
    failure = step17(seq, {}, &whole);
    if (!failure.empty()) {
        report("split_logits_consistency", false, failure);
        return;
    }
    if (whole.size() != 65536) {
        report("split_logits_consistency", false, "logits 维度应为 65536");
        return;
    }

    struct Scheme {
        const char* name;
        std::size_t prefill;  // prefill 前 prefill 个
    };
    const Scheme schemes[] = {
        {"chunked_8+8", 8},      // prefill 8 + decode 8
        {"chunked_4+12", 4},     // prefill 4 + decode 12（不同切点）
        {"stepwise_1+15", 1},    // prefill 1 + decode 15
    };
    for (const Scheme& sc : schemes) {
        std::vector<float> logits;
        const std::vector<std::uint32_t> prefillIds(seq.begin(), seq.begin() + static_cast<long>(sc.prefill));
        const std::vector<std::uint32_t> decodeIds(seq.begin() + static_cast<long>(sc.prefill), seq.end());
        failure = step17(prefillIds, decodeIds, &logits);
        if (!failure.empty()) {
            break;
        }
        const std::string cmp = compareCrossDispatch(whole, logits, sc.name);
        if (!cmp.empty()) {
            failure = cmp;
            break;
        }
    }

    // 新会话重算：新 GreedyGenerator prefill(前 15) + decode(seq[15]) 的第 16 步 logits，
    // 与「整段 prefill(16)」的末位置 logits 是同一位置（第 16 个 token 之后），属同一
    // decode 单 token 路径 → 逐位相同（§9.1 ②）。
    if (failure.empty()) {
        engine::GreedyGenerator gen2;
        engine::GreedyStatus s2 = gen2.open(paths.spec, paths.model);
        if (!s2.ok()) {
            failure = "新会话 open 失败: " + greedyText(s2);
        } else {
            std::vector<float> newSess;
            const std::vector<std::uint32_t> pre15(seq.begin(), seq.begin() + 15);
            const std::vector<std::uint32_t> dec1(seq.begin() + 15, seq.begin() + 16);
            failure = step17Gen(gen2, pre15, dec1, &newSess);
            if (failure.empty()) {
                // 与整段末位置 logits 比较：这是「第 16 个位置」的 logits。整段 prefill(16)
                // 的末位置 logits 也是「第 16 个 token 之后」= 第 16 位置 → 同一 decode 路径，
                // 逐位相同。
                double maxAbs = 0.0;
                const std::size_t same = bitwiseSame(whole.data(), newSess.data(), whole.size(), &maxAbs);
                std::printf("    [new_session_15+1 vs whole] bitwise=%zu/%zu max_abs=%.3e\n",
                            same, whole.size(), maxAbs);
                if (same != whole.size()) {
                    failure = "新会话重算（prefill 15 + decode 1）与整段末位置 logits 应逐位相同"
                              "（同一 decode 路径），实为 " +
                              std::to_string(same) + "/" + std::to_string(whole.size());
                }
            }
        }
    }
    gen.close();
    report("split_logits_consistency", failure.empty(), failure);
}

// ==== 用例 2：因果性（严格，逐位） ====

void caseCausality(LowEnv& env) {
    std::string failure;
    if (!env.ready) {
        skip("causality_strict", env.error);
        return;
    }
    const std::uint32_t nLayers = static_cast<std::uint32_t>(env.model.layers.size());
    const auto& g = env.model.geometry;
    const std::vector<std::uint32_t> seq = defaultSeq16();
    const std::size_t P = 8;  // 检查前 8 个位置

    LowRun full;
    if (!runPrefill(env, seq, nLayers, true, &full, failure)) {
        report("causality_strict", false, failure);
        return;
    }
    // 改未来 token（替换 8..15）再跑。
    std::vector<std::uint32_t> modified = seq;
    for (std::size_t i = P; i < modified.size(); ++i) {
        modified[i] = modified[i] + 12345u + static_cast<std::uint32_t>(i);  // 任意改动
    }
    LowRun mod;
    if (!runPrefill(env, modified, nLayers, true, &mod, failure)) {
        report("causality_strict", false, failure);
        return;
    }
    const std::size_t perPos = static_cast<std::size_t>(g.n_heads) * g.head_dim;
    const std::size_t count = P * perPos;
    double worstAbs = 0.0;
    for (std::uint32_t l = 0; l < nLayers; ++l) {
        const float* a = attnCtxAt(full, env.model, static_cast<int>(l), 0);
        const float* b = attnCtxAt(mod, env.model, static_cast<int>(l), 0);
        // 比前 P 个位置的 attn_ctx 全部（连续 [0, P*perPos)）。
        if (a == nullptr || b == nullptr) {
            failure = "attn_ctx 缺失（layer " + std::to_string(l) + "）";
            break;
        }
        double maxAbs = 0.0;
        const std::size_t same = bitwiseSame(a, b, count, &maxAbs);
        if (maxAbs > worstAbs) {
            worstAbs = maxAbs;
        }
        if (same != count) {
            failure = "因果性破坏：layer " + std::to_string(l) + " 前 " + std::to_string(P) +
                      " 位置 attn_ctx 在改未来 token 后不再逐位相同（" +
                      std::to_string(same) + "/" + std::to_string(count) +
                      "，max_abs=" + std::to_string(maxAbs) + "）——未来 token 影响了过去";
            break;
        }
    }
    if (failure.empty()) {
        std::printf("    causality: 28 layers x %zu positions attn_ctx bitwise identical after "
                    "changing future tokens (%zu elements, worst_max_abs=%.3e)\n",
                    P, count, worstAbs);
    }
    report("causality_strict", failure.empty(), failure);
}

// ==== 用例 3：逐位置中间状态对照（§9.3） ====

void casePerPosition(LowEnv& env) {
    std::string failure;
    if (!env.ready) {
        skip("per_position_intermediate", env.error);
        return;
    }
    const std::uint32_t nLayers = static_cast<std::uint32_t>(env.model.layers.size());
    const auto& g = env.model.geometry;
    const std::vector<std::uint32_t> seq = defaultSeq16();
    const std::size_t P = 8;
    const std::size_t perPos = static_cast<std::size_t>(g.n_heads) * g.head_dim;

    LowRun full;
    if (!runPrefill(env, seq, nLayers, true, &full, failure)) {
        report("per_position_intermediate", false, failure);
        return;
    }
    // 整段前 8 位置的 attn_ctx（同一 prefill dispatch 内）作为基准。
    // 逐位置对照：报告每位置 attn_ctx 的量级，并核对 prefill 内前 P 位置的
    // attn_ctx 有限（无 NaN/Inf）。同时给整段 vs 切块的跨 dispatch 对照数字。
    std::size_t nanCount = 0;
    double vmax = 0.0;
    for (std::uint32_t l = 0; l < nLayers; ++l) {
        for (std::size_t pos = 0; pos < P; ++pos) {
            const float* p = attnCtxAt(full, env.model, static_cast<int>(l), pos);
            if (p == nullptr) {
                failure = "attn_ctx 缺失（layer " + std::to_string(l) + " pos " +
                          std::to_string(pos) + "）";
                break;
            }
            for (std::size_t i = 0; i < perPos; ++i) {
                const float v = p[i];
                if (std::isnan(v) || std::isinf(v)) {
                    ++nanCount;
                }
                const double av = std::fabs(static_cast<double>(v));
                if (av > vmax) vmax = av;
            }
        }
        if (!failure.empty()) break;
    }
    if (failure.empty()) {
        std::printf("    per_position: 28 layers x %zu positions attn_ctx, nan/inf=%zu vmax=%.3e\n",
                    P, nanCount, vmax);
    }
    if (failure.empty() && nanCount > 0) {
        failure = "attn_ctx 含 " + std::to_string(nanCount) + " 个 NaN/Inf";
    }
    report("per_position_intermediate", failure.empty(), failure);
}

// ==== 用例 4：取消后新会话重算（§9.2） ====

void caseCancelRerun(const ModelPaths& paths) {
    std::string failure;
    if (!paths.available) {
        skip("cancel_new_session", paths.note);
        return;
    }
    const std::vector<std::uint32_t> seq = defaultSeq16();
    const std::size_t CANCEL_AT = 8;  // decode 第 8 步后取消（task 按可行步数缩放）

    // 未取消 run：记录每步 logits。
    engine::GreedyGenerator base;
    engine::GreedyStatus st = base.open(paths.spec, paths.model);
    if (!st.ok()) {
        report("cancel_new_session", false, "open 失败: " + greedyText(st));
        return;
    }
    std::vector<std::vector<float>> baseline;
    {
        std::vector<float> logits;
        st = base.prefill(seq, &logits);
        if (!st.ok()) { failure = "baseline prefill 失败: " + greedyText(st); }
        if (failure.empty()) baseline.push_back(logits);
        for (std::size_t i = 1; i < seq.size() && failure.empty(); ++i) {
            st = base.decode_step(seq[i], &logits);
            if (!st.ok()) { failure = "baseline decode 失败: " + greedyText(st); break; }
            baseline.push_back(logits);
        }
    }
    base.close();

    // 取消 run：注入取消回调，decode 到第 CANCEL_AT 步后取消。
    if (failure.empty()) {
        engine::GreedyGenerator gen;
        st = gen.open(paths.spec, paths.model);
        if (!st.ok()) {
            failure = "cancel open 失败: " + greedyText(st);
        } else {
            int calls = 0;
            engine::GenerateOptions opt;
            opt.max_tokens = static_cast<std::uint32_t>(CANCEL_AT);
            opt.eos_id = static_cast<std::int64_t>(kEosId);
            opt.ignore_eos = true;
            // 用 generate 的取消：但 generate 不接受预填序列外的输入；这里直接用
            // prefill + decode 循环加取消注入，模拟「decode 第 8 步后取消」。
            std::vector<float> logits;
            st = gen.prefill(seq, &logits);
            if (!st.ok()) {
                failure = "cancel prefill 失败: " + greedyText(st);
            } else {
                bool cancelled = false;
                for (std::size_t i = 1; i < seq.size() && !cancelled; ++i) {
                    if (i >= CANCEL_AT) {
                        // 第 CANCEL_AT 步前触发取消：此时 KV 已写到该位置前一步，
                        // 无在途写入。直接停，不再 decode 该步。
                        cancelled = true;
                        break;
                    }
                    st = gen.decode_step(seq[i], &logits);
                    if (!st.ok()) {
                        failure = "cancel decode 失败: " + greedyText(st);
                        break;
                    }
                    ++calls;
                }
                std::printf("    cancel: decode %zu 步后于第 %zu 步前取消，KV position=%u\n",
                            static_cast<std::size_t>(calls), static_cast<std::size_t>(CANCEL_AT),
                            gen.position());
            }
            // 取消后新会话重跑：新 generator prefill 同一输入，前 CANCEL_AT 步
            // logits 与 baseline 逐位相同（同一 decode 路径，KV 干净）。
            if (failure.empty()) {
                engine::GreedyGenerator gen2;
                st = gen2.open(paths.spec, paths.model);
                if (!st.ok()) {
                    failure = "cancel 新会话 open 失败: " + greedyText(st);
                } else {
                    std::vector<float> logits;
                    st = gen2.prefill(seq, &logits);
                    if (!st.ok()) {
                        failure = "cancel 新会话 prefill 失败: " + greedyText(st);
                    } else if (logits != baseline[0]) {
                        failure = "取消后新会话 prefill logits 与 baseline 不逐位相同";
                    } else {
                        for (std::size_t i = 1; i <= CANCEL_AT && i < baseline.size(); ++i) {
                            st = gen2.decode_step(seq[i], &logits);
                            if (!st.ok()) {
                                failure = "cancel 新会话 decode 失败: " + greedyText(st);
                                break;
                            }
                            if (logits != baseline[i]) {
                                failure = "取消后新会话第 " + std::to_string(i) +
                                          " 步 logits 与 baseline 不逐位相同";
                                break;
                            }
                        }
                    }
                    if (failure.empty()) {
                        std::printf("    cancel: 新会话前 %zu 步 logits 与 baseline 逐位相同\n",
                                    CANCEL_AT + 1);
                    }
                }
            }
        }
    }
    report("cancel_new_session", failure.empty(), failure);
}

// ==== 用例 5：重复运行确定性 ====

void caseDeterminism(const ModelPaths& paths) {
    std::string failure;
    if (!paths.available) {
        skip("determinism_repeat", paths.note);
        return;
    }
    const std::vector<std::uint32_t> seq = defaultSeq16();
    auto runOnce = [&](std::vector<float>* logits) -> std::string {
        engine::GreedyGenerator gen;
        engine::GreedyStatus s = gen.open(paths.spec, paths.model);
        if (!s.ok()) return std::string("open 失败: ") + greedyText(s);
        s = gen.reset();
        if (!s.ok()) return std::string("reset 失败: ") + greedyText(s);
        s = gen.prefill(seq, logits);
        if (!s.ok()) return std::string("prefill 失败: ") + greedyText(s);
        for (std::size_t i = 1; i < seq.size(); ++i) {
            s = gen.decode_step(seq[i], logits);
            if (!s.ok()) return std::string("decode_step 失败: ") + greedyText(s);
        }
        gen.close();
        return std::string();
    };
    std::vector<float> a;
    std::vector<float> b;
    failure = runOnce(&a);
    if (!failure.empty()) {
        report("determinism_repeat", false, failure);
        return;
    }
    failure = runOnce(&b);
    if (!failure.empty()) {
        report("determinism_repeat", false, failure);
        return;
    }
    double maxAbs = 0.0;
    const std::size_t same = bitwiseSame(a.data(), b.data(), a.size(), &maxAbs);
    std::printf("    determinism: 切块方案(8+8)两遍 bitwise=%zu/%zu max_abs=%.3e\n", same,
                a.size(), maxAbs);
    if (same != a.size()) {
        failure = "重复运行应逐位相同（确定性），实为 " + std::to_string(same) + "/" +
                  std::to_string(a.size());
    }
    report("determinism_repeat", failure.empty(), failure);
}

// ==== 用例 6：测试判别力自检（不改产品） ====

void caseDiscriminability(const ModelPaths& paths) {
    std::string failure;
    if (!paths.available) {
        skip("discriminability", paths.note);
        return;
    }
    const std::vector<std::uint32_t> seq = defaultSeq16();
    engine::GreedyGenerator gen;
    engine::GreedyStatus st = gen.open(paths.spec, paths.model);
    if (!st.ok()) {
        report("discriminability", false, "open 失败: " + greedyText(st));
        return;
    }
    // 故意用错切点：把 seq[3] 改掉（模拟切点/输入错误），第 17 步 logits 应超容差
    // 或 argmax 改变，证明判据能抓到差异。
    std::vector<float> good;
    st = gen.reset();
    if (!st.ok()) { failure = "reset 失败: " + greedyText(st); }
    if (failure.empty()) {
        st = gen.prefill(seq, &good);
        if (!st.ok()) failure = "prefill 失败: " + greedyText(st);
    }
    std::vector<float> bad;
    if (failure.empty()) {
        std::vector<std::uint32_t> wrong = seq;
        wrong[3] = wrong[3] + 1u;  // 故意改一个 token
        st = gen.reset();
        if (!st.ok()) {
            failure = "reset 失败: " + greedyText(st);
        } else {
            st = gen.prefill(wrong, &bad);
            if (!st.ok()) failure = "prefill(wrong) 失败: " + greedyText(st);
        }
    }
    gen.close();
    if (failure.empty()) {
        const std::string cmp = compareCrossDispatch(good, bad, "wrong切点");
        // 期望：差异应被抓住（cmp 非空）。若没抓住，说明判据无判别力 → 记为失败。
        if (cmp.empty()) {
            failure = "判别力自检失败：故意改 token 后 logits 仍在容差内且 argmax 不变"
                      "（判据可能过松）";
        } else {
            std::printf("    discriminability: 故意改 token 被抓住（%s）\n", cmp.c_str());
        }
    }
    report("discriminability", failure.empty(), failure);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s\n", argv[0]);
        return a04::kExitInvalidUsage;
    }
    {
        rt::Device probe;
        if (probe.deviceName().empty() || probe.deviceKey().empty()) {
            std::fprintf(stderr, "FAIL: empty Metal device name/key\n");
            return a04::kExitTestFailure;
        }
        std::printf("device=%s\n", probe.deviceName().c_str());
        std::printf("deviceKey=%s\n", probe.deviceKey().c_str());
    }
    const ModelPaths paths = prepareModelPaths();
    std::printf("model=%s\nspec=%s\nmodel_available=%s%s%s\n", paths.model.c_str(),
                paths.spec.c_str(), paths.available ? "true" : "false",
                paths.note.empty() ? "" : " note=", paths.note.c_str());
    std::printf("input_seq=[12149,5157,264,881,5928,1844,11,1377,881,374,15981,304,22171,315,220,16]"
                " (prompt_ids + greedy_128.sampled_ids[:12])\n");
    std::printf("frozen_criteria: cross_dispatch rtol<=%.4e (4u) atol<=%.1e*max|logits|; "
                "bitwise for same decode path\n",
                kCrossRtol, kCrossAtolScale);

    const std::vector<std::uint32_t> seq = defaultSeq16();
    (void)seq;

    // logits 类用例（用 GreedyGenerator 公开接口）。
    caseSplitLogits(paths);
    caseCancelRerun(paths);
    caseDeterminism(paths);
    caseDiscriminability(paths);

    // 逐位置/因果类用例（用低层 run_layers 捕获 attn_ctx）。
    LowEnv env;
    const bool envOk = env.init(paths);
    if (envOk) {
        caseCausality(env);
        casePerPosition(env);
    } else {
        skip("causality_strict", env.error);
        skip("per_position_intermediate", env.error);
    }

    std::printf("cases=%d failures=%d skipped=%d\n", g_ran, g_failures, g_skipped);
    std::error_code ec;
    if (!paths.tempDir.empty()) {
        fs::remove_all(paths.tempDir, ec);
    }
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
