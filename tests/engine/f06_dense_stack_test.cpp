// tests/engine/f06_dense_stack_test.cpp —— F06.dense.stack.01（F06.02 堆叠 28 层）的自测。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§7.1（F06.02：
// engine::run_layers 循环调单层，验收「逐层输出对 F06-pre 期望」）、§7.2/§7.3
// （参照来源与首偏差报告格式）、§6.1（qwen3 注意力语义）、§6.3（KV 布局
// [2, n_kv_heads, max_ctx, head_dim] f32，每层 40MB，28 层 = 1.12GB）、§7.1.1
// （swiglu 分块 2048/512，逐位等价）、§9.1（判据分层）、§14.7 第 7 条（归一化
// 权重直接乘存储值，不折叠 1+delta）。
//
// 用例清单（6 条）：
//   1. stack_hello        hello（T=1）：28 层 × 7 张量（attn_norm/attn_q/
//                         attn_k/attn_v/attn_ctx/attn_out/ffn_out）+ 每层 hidden
//                         对照 F06-pre 参照；逐张量 max_abs/max_rel 摘要；
//                         超差时按 §7.3 输出首偏差报告（层/算子/位置/actual/
//                         expected/abs/rel/failure_count/tolerance）
//   2. stack_capital      capital（T=5）：28 层 × 5 位置 × 7 张量 + hidden 对照
//   3. layer0_crosscheck  hello/capital 的 layer 0：run_layers（KvSession 路径）
//                         与 F06.01 run_layer0（临时 KV 路径）逐位或容差内一致
//   4. causality_prefix   (a) 严格因果性：改未来 token 3/4，28 层所有层的位置
//                         0..2 的 7 张量 + hidden 逐位不变；
//                         (b) 前缀：capital 只喂前 k 个 token（k=1..4）跑 28 层，
//                         位置 0..k-1 的每层 hidden 与整段 T=5 一致（跨 dispatch
//                         判据 §9.1：rtol=4u、atol=f32ceil(4u·Vmax)；同 dispatch
//                         逐位则报告 bitwise=true）
//   5. determinism_clear  同权重多次运行确定性（clear 后重跑逐位相同）；每层
//                         KvSession 独立 position（运行后 = T、clear 后 = 0 且
//                         kv_state 的 [0, T) 区全 0）
//   6. illegal_arguments  缺 spec / 缺 GGUF / n_layers=0 / 层数越界 / seq_len=0 /
//                         空指针 / 空权重 / 空会话均拒收且带对象
//   main 打印 device/deviceKey（真实 Metal 后端证明）与 pipeline 编译/命中计数。
//
// 容差来源与冻结（与 F06.01 同一口径，MANIFEST tolerances.gpu_vs_cpu_reference）：
//   atol = 1e-4、rtol = 1e-3，判据 |actual−expected| ≤ atol + rtol·|expected|。
//   依据：F06-pre 的 f32_vs_f64 实测（max_abs = 2.7447e-06、argmax 一致），本
//   容差比实测量级留出约 36× 裕度且不掩盖算法错误（错权重/错 rope/错 scale 的
//   偏差在 1e-2 量级以上）。测试头不改容差；超差时按 §7.3 报告首偏差。
//   跨 dispatch（前缀对照，§9.1）：rtol = 4u（u = 2^-24）、atol = f32ceil(4u·Vmax)。
//
// 参照输入 h：与 F06-pre 参照 embed() 同口径（token_embd 行 Q4_1 解量化，CPU）。
// hidden 参照：h_0 取 CPU gather 的 f32 值（≤1 ulp 于参照 f64），逐层按
//   hidden_l = hidden_{l-1} + attn_out_l + ffn_out_l（double 累加）推算，
//   与参照 gen_f06_expectations.py 的 h = h + attn_out; h = h + ffn_out 同序。
//
// 模型/spec：默认小模型路径 + `python -m gguf.spec_export` 现导 spec.json 到
// 临时目录；可用 F06_STACK_MODEL / F06_STACK_SPEC / F06_STACK_PYTHON 覆盖。
// 模型不存在时模型相关用例打印 SKIP（不算通过），其余用例照跑；无任何用例
// 执行时退出 5。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "dense.hpp"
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
using engine::Layer0Weights;
using engine::LayerOutputs;
using engine::LayerSessions;

constexpr const char* kTask = "f06.dense.stack.selftest";
constexpr const char* kDefaultModel =
    "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf";
constexpr const char* kDefaultPython = "/Users/good/local-ai/envs/qwen3.8/bin/python";

// 冻结容差（来源见文件头注释）。
constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-3;
constexpr double kU = 1.0 / 16777216.0;  // 2^-24

int g_ran = 0;
int g_failures = 0;

void report(const std::string& name, bool passed, const std::string& failure) {
    ++g_ran;
    if (passed) {
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("FAIL %s: %s\n", name.c_str(), failure.c_str());
    }
    std::fflush(stdout);
}

std::string denseText(const DenseStatus& st) {
    return std::string("code=") + engine::to_string(st.code) + " stage='" + st.stage +
           "' object='" + st.object + "' message='" + st.message + "'";
}

// 向上取到下一个可表示的 float32（§9.1 的 atol 上界，与 F05/F06.01 自测同口径）。
double f32Ceil(double v) {
    if (v <= 0.0) {
        return 0.0;
    }
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        bits += 1u;
        std::memcpy(&f, &bits, sizeof(bits));
    }
    return static_cast<double>(f);
}

bool readFileBytes(const fs::path& path, std::string* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) {
        return false;
    }
    in.seekg(0, std::ios::beg);
    out->resize(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(out->data(), static_cast<std::streamsize>(size));
        if (in.gcount() != static_cast<std::streamsize>(size)) {
            return false;
        }
    }
    return true;
}

// ---- 模型/spec 路径准备 ----

struct ModelPaths {
    std::string model;
    std::string spec;
    fs::path tempDir;
    bool available = false;
    std::string note;
};

bool runCommand(const std::string& command) {
    const int rc = std::system(command.c_str());
    return rc != -1 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0;
}

ModelPaths prepareModelPaths() {
    ModelPaths p;
    const char* envModel = std::getenv("F06_STACK_MODEL");
    p.model = envModel != nullptr ? envModel : kDefaultModel;
    const char* envSpec = std::getenv("F06_STACK_SPEC");
    if (envSpec != nullptr && envSpec[0] != '\0') {
        p.spec = envSpec;
    } else {
        std::string python = kDefaultPython;
        const char* envPython = std::getenv("F06_STACK_PYTHON");
        if (envPython != nullptr && envPython[0] != '\0') {
            python = envPython;
        }
        if (!fs::exists(python)) {
            python = "python3";
        }
        std::error_code ec;
        if (!fs::exists(p.model, ec)) {
            p.note = "模型不存在: " + p.model;
            return p;
        }
        p.tempDir =
            fs::temp_directory_path() / ("f06_dense_stack_" + std::to_string(static_cast<long>(::getpid())));
        fs::create_directories(p.tempDir, ec);
        if (ec) {
            p.note = "临时目录创建失败: " + ec.message();
            return p;
        }
        const fs::path specPath = p.tempDir / "spec.json";
        const std::string cmd = "cd \"" + std::string(F06_STACK_REPO_ROOT) + "\" && \"" + python +
                                "\" -m gguf.spec_export \"" + p.model + "\" --out \"" +
                                specPath.string() + "\" >/dev/null 2>&1";
        if (!runCommand(cmd)) {
            p.note = "spec.json 导出失败（python -m gguf.spec_export）";
            return p;
        }
        p.spec = specPath.string();
    }
    std::error_code ec;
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

// ---- 运行夹具 ----

struct Fixture {
    rt::Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queues.createQueue(kTask);
    }
};

// ---- F06-pre 参照 case 读取 ----

struct CaseData {
    std::vector<std::uint32_t> prompt_ids;
    std::unordered_map<std::string, std::vector<float>> tensors;
};

bool loadCaseData(const std::string& name, CaseData* out, std::string* err) {
    const fs::path dir = fs::path(F06_STACK_FIXTURE_DIR);
    std::string jsonText;
    if (!readFileBytes(dir / ("case_" + name + ".json"), &jsonText)) {
        *err = "读取 case_" + name + ".json 失败";
        return false;
    }
    std::string bin;
    if (!readFileBytes(dir / ("case_" + name + ".bin"), &bin)) {
        *err = "读取 case_" + name + ".bin 失败";
        return false;
    }
    compiler::json::Value root;
    const compiler::json::ParseStatus ps = compiler::json::parse(jsonText, &root);
    if (!ps.ok) {
        *err = "case_" + name + ".json 解析失败: " + ps.message;
        return false;
    }
    const compiler::json::Value* ids = root.find("prompt_ids");
    if (ids == nullptr || !ids->isArray()) {
        *err = "case_" + name + ".json 缺 prompt_ids";
        return false;
    }
    for (const compiler::json::Value& v : ids->arrayValue) {
        if (!v.isNumber() || !v.isInteger || v.intValue < 0) {
            *err = "prompt_ids 含非法值";
            return false;
        }
        out->prompt_ids.push_back(static_cast<std::uint32_t>(v.intValue));
    }
    const compiler::json::Value* tensors = root.find("tensors");
    if (tensors == nullptr || !tensors->isArray()) {
        *err = "case_" + name + ".json 缺 tensors";
        return false;
    }
    for (const compiler::json::Value& entry : tensors->arrayValue) {
        const compiler::json::Value* tname = entry.find("name");
        const compiler::json::Value* offset = entry.find("offset");
        const compiler::json::Value* bytes = entry.find("bytes");
        if (tname == nullptr || !tname->isString() || offset == nullptr || !offset->isInteger ||
            bytes == nullptr || !bytes->isInteger || offset->intValue < 0 || bytes->intValue < 0) {
            *err = "tensors 条目字段非法";
            return false;
        }
        const std::uint64_t off = static_cast<std::uint64_t>(offset->intValue);
        const std::uint64_t len = static_cast<std::uint64_t>(bytes->intValue);
        if ((len % 4ull) != 0 || off > bin.size() || len > bin.size() - off) {
            *err = "tensor " + tname->stringValue + " 的 offset/bytes 越界";
            return false;
        }
        std::vector<float> values(static_cast<std::size_t>(len / 4ull));
        if (len > 0) {
            std::memcpy(values.data(), bin.data() + off, static_cast<std::size_t>(len));
        }
        out->tensors[tname->stringValue] = std::move(values);
    }
    return true;
}

// ---- 张量对照 ----

struct TensorResult {
    std::string name;
    std::size_t count = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double max_abs_ref = 0.0;  // 取到 max_abs 的那个元素的 |expected|（量级上下文）
    std::size_t failures = 0;
    std::size_t first_position = 0;
    double first_actual = 0.0;
    double first_expected = 0.0;
    double first_abs = 0.0;
    double first_rel = 0.0;
};

TensorResult compareTensor(const std::string& name, const float* actual, const float* expected,
                           std::size_t count, std::size_t positionStride, double atol,
                           double rtol) {
    TensorResult r;
    r.name = name;
    r.count = count;
    for (std::size_t i = 0; i < count; ++i) {
        const double a = static_cast<double>(actual[i]);
        const double b = static_cast<double>(expected[i]);
        if (std::isnan(a) || std::isnan(b) || std::isinf(a) || std::isinf(b)) {
            ++r.failures;
            if (r.failures == 1) {
                r.first_position = positionStride == 0 ? 0 : i / positionStride;
                r.first_actual = a;
                r.first_expected = b;
                r.first_abs = std::fabs(a - b);
                r.first_rel = r.first_abs;
            }
            continue;
        }
        const double diff = std::fabs(a - b);
        const double absb = std::fabs(b);
        if (diff > r.max_abs) {
            r.max_abs = diff;
            r.max_abs_ref = absb;
        }
        const double rel = diff / (absb > 1e-6 ? absb : 1e-6);
        if (rel > r.max_rel) {
            r.max_rel = rel;
        }
        const double limit = atol + rtol * absb;
        if (!(diff <= limit)) {
            ++r.failures;
            if (r.failures == 1) {
                r.first_position = positionStride == 0 ? 0 : i / positionStride;
                r.first_actual = a;
                r.first_expected = b;
                r.first_abs = diff;
                r.first_rel = rel;
            }
        }
    }
    return r;
}

// §7.3 首偏差报告（一条 JSON 一行）。
void printFirstDeviation(std::uint32_t layer, const std::string& tensorSuffix,
                         const TensorResult& r, double atol, double rtol) {
    std::printf(
        "FIRST_DEVIATION {\"layer\":%u,\"op\":\"op.%u.%s\",\"tensor\":\"%s\",\"position\":%zu,"
        "\"metric\":\"max_abs\",\"actual\":%.9g,\"expected\":%.9g,\"abs_error\":%.9g,"
        "\"rel_error\":%.9g,\"failure_count\":%zu,\"tolerance\":{\"atol\":%.9g,\"rtol\":%.9g}}\n",
        layer, layer, tensorSuffix.c_str(), r.name.c_str(), r.first_position, r.first_actual,
        r.first_expected, r.first_abs, r.first_rel, r.failures, atol, rtol);
}

// ---- 堆叠运行环境（模型、28 层权重、28 个 KvSession；各用例共享） ----

struct StackEnv {
    bool ready = false;
    std::string error;
    std::unique_ptr<Fixture> fixture;
    DenseModel model;
    DenseWeights weights;
    LayerSessions sessions;

    ~StackEnv() {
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

struct StackRun {
    std::vector<LayerOutputs> layers;  // capture=true 时 size = n_layers
    std::vector<float> hidden;         // [T, n_embd]
};

bool runStack(StackEnv& env, const std::vector<std::uint32_t>& tokens, std::uint32_t n_layers,
              bool capture, StackRun* out, std::string& failure) {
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

struct CaptureEntry {
    const char* suffix;  // F06-pre 张量后缀
    const std::vector<float>* actual;
    std::size_t perPos;
};

std::vector<CaptureEntry> captureEntries(const LayerOutputs& o, const DenseModel& model) {
    const auto& g = model.geometry;
    return {
        {"attn_norm", &o.attn_norm, static_cast<std::size_t>(g.n_embd)},
        {"attn_q", &o.attn_q, static_cast<std::size_t>(g.n_heads) * g.head_dim},
        {"attn_k", &o.attn_k, static_cast<std::size_t>(g.n_kv_heads) * g.head_dim},
        {"attn_v", &o.attn_v, static_cast<std::size_t>(g.n_kv_heads) * g.head_dim},
        {"attn_ctx", &o.attn_ctx, static_cast<std::size_t>(g.n_heads) * g.head_dim},
        {"attn_out", &o.attn_out, static_cast<std::size_t>(g.n_embd)},
        {"ffn_out", &o.ffn_out, static_cast<std::size_t>(g.n_embd)},
    };
}

struct SummaryStat {
    double max_abs = 0.0;
    double max_abs_ref = 0.0;
    double max_rel = 0.0;
    std::size_t failures = 0;
    std::size_t count = 0;
};

// 对照 28 层的全部中间张量 + 每层 hidden。返回失败描述（空=全过）。
std::string compareStackCase(const std::string& caseName, StackEnv& env, const CaseData& ref,
                             const std::vector<std::uint32_t>& tokens, const StackRun& run) {
    const auto& g = env.model.geometry;
    const std::size_t T = tokens.size();
    const std::size_t nLayers = run.layers.size();
    const std::size_t n_embd = g.n_embd;
    if (nLayers == 0) {
        return "run.layers 为空（未 capture）";
    }
    // hidden 参照（double 递推，§见文件头）。
    std::vector<float> h0(T * n_embd);
    DenseStatus st =
        engine::gather_embedding(env.model, tokens.data(), static_cast<std::uint32_t>(T),
                                 h0.data(), kTask);
    if (!st.ok()) {
        return "gather_embedding 失败: " + denseText(st);
    }
    std::vector<double> expectedHidden(T * n_embd);
    for (std::size_t i = 0; i < T * n_embd; ++i) {
        expectedHidden[i] = static_cast<double>(h0[i]);
    }
    std::vector<double> nextHidden(T * n_embd, 0.0);

    const char* suffixNames[8] = {"attn_norm", "attn_q",     "attn_k", "attn_v",
                                  "attn_ctx",  "attn_out",   "ffn_out", "hidden"};
    SummaryStat summary[8];
    std::string failure;
    std::size_t totalFailedTensors = 0;
    double overallMaxAbs = 0.0;
    double overallMaxRel = 0.0;
    bool firstReported = false;

    std::printf("[%s] stack %zu layers x %zu tokens vs F06-pre reference (atol=%.1e rtol=%.1e):\n",
                caseName.c_str(), nLayers, T, kAtol, kRtol);
    for (std::size_t l = 0; l < nLayers && failure.empty(); ++l) {
        const LayerOutputs& lo = run.layers[l];
        double layerMaxAbs = 0.0;
        double layerMaxRel = 0.0;
        std::size_t layerFailedTensors = 0;
        const auto entries = captureEntries(lo, env.model);
        for (std::size_t s = 0; s < entries.size() && failure.empty(); ++s) {
            const CaptureEntry& e = entries[s];
            if (e.actual->size() != T * e.perPos) {
                failure = "layer " + std::to_string(l) + " " + e.suffix + " 输出长度不符（期望 " +
                          std::to_string(T * e.perPos) + "，实为 " +
                          std::to_string(e.actual->size()) + "）";
                break;
            }
            for (std::size_t pos = 0; pos < T && failure.empty(); ++pos) {
                const std::string refName = "layer" + std::to_string(l) + ".pos" +
                                            std::to_string(pos) + "." + e.suffix;
                const auto it = ref.tensors.find(refName);
                if (it == ref.tensors.end()) {
                    failure = "参照缺张量 " + refName;
                    break;
                }
                if (it->second.size() != e.perPos) {
                    failure = "参照张量 " + refName + " 长度不符";
                    break;
                }
                const TensorResult r = compareTensor(
                    refName, e.actual->data() + pos * e.perPos, it->second.data(), e.perPos,
                    e.perPos, kAtol, kRtol);
                if (r.max_abs > layerMaxAbs) {
                    layerMaxAbs = r.max_abs;
                }
                if (r.max_rel > layerMaxRel) {
                    layerMaxRel = r.max_rel;
                }
                if (r.max_abs > summary[s].max_abs) {
                    summary[s].max_abs = r.max_abs;
                    summary[s].max_abs_ref = r.max_abs_ref;
                }
                if (r.max_rel > summary[s].max_rel) {
                    summary[s].max_rel = r.max_rel;
                }
                summary[s].count += r.count;
                summary[s].failures += r.failures;
                if (r.failures > 0) {
                    ++layerFailedTensors;
                    ++totalFailedTensors;
                    if (!firstReported) {
                        printFirstDeviation(static_cast<std::uint32_t>(l), e.suffix, r, kAtol,
                                            kRtol);
                        firstReported = true;
                        failure = "首偏差: layer" + std::to_string(l) + ".pos" +
                                  std::to_string(pos) + "." + e.suffix + " failures=" +
                                  std::to_string(r.failures) +
                                  " max_abs=" + std::to_string(r.max_abs);
                    }
                }
            }
        }
        if (!failure.empty()) {
            break;
        }
        // hidden：expectedHidden_{l} = expectedHidden_{l-1} + attn_out_l + ffn_out_l（double）。
        for (std::size_t pos = 0; pos < T && failure.empty(); ++pos) {
            const auto& ao =
                ref.tensors.at("layer" + std::to_string(l) + ".pos" + std::to_string(pos) +
                               ".attn_out");
            const auto& fo =
                ref.tensors.at("layer" + std::to_string(l) + ".pos" + std::to_string(pos) +
                               ".ffn_out");
            std::vector<float> expected(n_embd);
            for (std::size_t i = 0; i < n_embd; ++i) {
                const std::size_t idx = pos * n_embd + i;
                const double v = expectedHidden[idx] + static_cast<double>(ao[i]) +
                                 static_cast<double>(fo[i]);
                nextHidden[idx] = v;
                expected[i] = static_cast<float>(v);
            }
            if (lo.hidden.size() != T * n_embd) {
                failure = "layer " + std::to_string(l) + " hidden 输出长度不符";
                break;
            }
            const TensorResult r = compareTensor(
                "layer" + std::to_string(l) + ".pos" + std::to_string(pos) + ".hidden",
                lo.hidden.data() + pos * n_embd, expected.data(), n_embd, n_embd, kAtol, kRtol);
            if (r.max_abs > layerMaxAbs) {
                layerMaxAbs = r.max_abs;
            }
            if (r.max_rel > layerMaxRel) {
                layerMaxRel = r.max_rel;
            }
            if (r.max_abs > summary[7].max_abs) {
                summary[7].max_abs = r.max_abs;
                summary[7].max_abs_ref = r.max_abs_ref;
            }
            if (r.max_rel > summary[7].max_rel) {
                summary[7].max_rel = r.max_rel;
            }
            summary[7].count += r.count;
            summary[7].failures += r.failures;
            if (r.failures > 0) {
                ++layerFailedTensors;
                ++totalFailedTensors;
                if (!firstReported) {
                    printFirstDeviation(static_cast<std::uint32_t>(l), "hidden", r, kAtol, kRtol);
                    firstReported = true;
                    failure = "首偏差: layer" + std::to_string(l) + ".pos" +
                              std::to_string(pos) + ".hidden failures=" +
                              std::to_string(r.failures) +
                              " max_abs=" + std::to_string(r.max_abs);
                }
            }
        }
        expectedHidden.swap(nextHidden);
        if (layerMaxAbs > overallMaxAbs) {
            overallMaxAbs = layerMaxAbs;
        }
        if (layerMaxRel > overallMaxRel) {
            overallMaxRel = layerMaxRel;
        }
        std::printf("  layer %02zu: max_abs=%.3e max_rel=%.3e failed_tensors=%zu\n", l,
                    layerMaxAbs, layerMaxRel, layerFailedTensors);
    }
    if (failure.empty()) {
        std::printf("[%s] per-tensor summary (28 layers x %zu positions):\n", caseName.c_str(), T);
        for (int s = 0; s < 8; ++s) {
            std::printf("  SUMMARY %-10s max_abs=%.3e (at |expected|=%.3e) max_rel=%.3e "
                        "failures=%zu/%zu\n",
                        suffixNames[s], summary[s].max_abs, summary[s].max_abs_ref,
                        summary[s].max_rel, summary[s].failures, summary[s].count);
        }
        std::printf("[%s] overall max_abs=%.3e max_rel=%.3e failed_tensors=%zu "
                    "first_deviation: none (0 elements out of tolerance)\n",
                    caseName.c_str(), overallMaxAbs, overallMaxRel, totalFailedTensors);
    }
    return failure;
}

// ---- 用例 ----

ModelPaths g_paths;
StackEnv g_env;

void caseStackHello() {
    if (!g_paths.available) {
        std::printf("SKIP stack_hello（%s）\n", g_paths.note.c_str());
        return;
    }
    if (!g_env.ready) {
        report("stack_hello", false, g_env.error);
        return;
    }
    std::string failure;
    CaseData ref;
    if (!loadCaseData("hello", &ref, &failure)) {
        report("stack_hello", false, failure);
        return;
    }
    const std::uint32_t nLayers = static_cast<std::uint32_t>(g_env.model.layers.size());
    StackRun run;
    if (runStack(g_env, ref.prompt_ids, nLayers, true, &run, failure)) {
        failure = compareStackCase("hello", g_env, ref, ref.prompt_ids, run);
    }
    if (failure.empty()) {
        for (std::uint32_t l = 0; l < nLayers; ++l) {
            if (g_env.sessions.layers[l]->position() != ref.prompt_ids.size()) {
                failure = "layer " + std::to_string(l) + " KvSession position=" +
                          std::to_string(g_env.sessions.layers[l]->position()) + "（期望 " +
                          std::to_string(ref.prompt_ids.size()) + "）";
                break;
            }
        }
    }
    report("stack_hello", failure.empty(), failure);
}

void caseStackCapital() {
    if (!g_paths.available) {
        std::printf("SKIP stack_capital（%s）\n", g_paths.note.c_str());
        return;
    }
    if (!g_env.ready) {
        report("stack_capital", false, g_env.error);
        return;
    }
    std::string failure;
    CaseData ref;
    if (!loadCaseData("capital", &ref, &failure)) {
        report("stack_capital", false, failure);
        return;
    }
    const std::uint32_t nLayers = static_cast<std::uint32_t>(g_env.model.layers.size());
    StackRun run;
    if (runStack(g_env, ref.prompt_ids, nLayers, true, &run, failure)) {
        failure = compareStackCase("capital", g_env, ref, ref.prompt_ids, run);
    }
    report("stack_capital", failure.empty(), failure);
}

// 逐位比较两段 float；返回相同个数，并给出 max_abs。
std::size_t bitwiseCompare(const std::vector<float>& a, const std::vector<float>& b,
                           std::size_t count, double* maxAbs) {
    std::size_t same = 0;
    double m = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        if (a[i] == b[i] && std::memcmp(&a[i], &b[i], sizeof(float)) == 0) {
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

void caseLayer0Crosscheck() {
    if (!g_paths.available) {
        std::printf("SKIP layer0_crosscheck（%s）\n", g_paths.note.c_str());
        return;
    }
    if (!g_env.ready) {
        report("layer0_crosscheck", false, g_env.error);
        return;
    }
    std::string failure;
    const auto& g = g_env.model.geometry;
    Layer0Weights w0;
    DenseStatus st = engine::load_layer0_weights(g_env.fixture->pool, g_env.model, &w0, kTask);
    if (!st.ok()) {
        report("layer0_crosscheck", false, "load_layer0_weights 失败: " + denseText(st));
        return;
    }
    const std::size_t n_embd = g.n_embd;
    struct CaseTokens {
        const char* name;
        std::vector<std::uint32_t> tokens;
    };
    const CaseTokens cases[] = {
        {"hello", {14337}},
        {"capital", {784, 6649, 315, 9454, 374}},
    };
    for (const CaseTokens& c : cases) {
        if (!failure.empty()) {
            break;
        }
        const std::uint32_t T = static_cast<std::uint32_t>(c.tokens.size());
        // 路径 A：F06.01 run_layer0（临时 KV）。
        std::vector<float> h(static_cast<std::size_t>(T) * n_embd);
        st = engine::gather_embedding(g_env.model, c.tokens.data(), T, h.data(), kTask);
        if (!st.ok()) {
            failure = "gather_embedding 失败: " + denseText(st);
            break;
        }
        LayerOutputs singleOut;
        std::vector<float> singleHidden(static_cast<std::size_t>(T) * n_embd, 0.0f);
        st = engine::run_layer0(g_env.fixture->cache, g_env.fixture->queues, g_env.fixture->pool,
                                g_env.model, w0, h.data(), h.size(), T, singleHidden.data(),
                                singleHidden.size(), &singleOut, kTask);
        if (!st.ok()) {
            failure = "run_layer0 失败: " + denseText(st);
            break;
        }
        // 路径 B：run_layers（n_layers=1，KvSession prefill）。
        StackRun stackRun;
        if (!runStack(g_env, c.tokens, 1, true, &stackRun, failure)) {
            break;
        }
        const LayerOutputs& stackOut = stackRun.layers[0];
        const auto entriesA = captureEntries(singleOut, g_env.model);
        const auto entriesB = captureEntries(stackOut, g_env.model);
        std::size_t totalSame = 0;
        std::size_t totalCount = 0;
        double maxAbs = 0.0;
        bool bitwiseAll = true;
        bool withinAll = true;
        const double rtol = 4.0 * kU;
        for (std::size_t s = 0; s < entriesA.size(); ++s) {
            const std::size_t count = entriesA[s].perPos * T;
            double m = 0.0;
            const std::size_t same =
                bitwiseCompare(*entriesA[s].actual, *entriesB[s].actual, count, &m);
            totalSame += same;
            totalCount += count;
            if (m > maxAbs) {
                maxAbs = m;
            }
            if (same != count) {
                bitwiseAll = false;
            }
            // 跨 dispatch 容差（§9.1）：rtol=4u、atol=f32ceil(4u*Vmax)。
            double vmax = 0.0;
            for (std::size_t i = 0; i < count; ++i) {
                const double a = std::fabs(static_cast<double>((*entriesA[s].actual)[i]));
                const double b = std::fabs(static_cast<double>((*entriesB[s].actual)[i]));
                if (a > vmax) vmax = a;
                if (b > vmax) vmax = b;
            }
            const double atol = f32Ceil(rtol * vmax);
            for (std::size_t i = 0; i < count; ++i) {
                const double a = static_cast<double>((*entriesA[s].actual)[i]);
                const double b = static_cast<double>((*entriesB[s].actual)[i]);
                if (!(std::fabs(a - b) <= atol + rtol * std::fabs(b))) {
                    withinAll = false;
                    break;
                }
            }
        }
        // hidden（最终输出）。
        {
            double m = 0.0;
            const std::size_t count = static_cast<std::size_t>(T) * n_embd;
            const std::size_t same = bitwiseCompare(singleHidden, stackRun.hidden, count, &m);
            totalSame += same;
            totalCount += count;
            if (m > maxAbs) maxAbs = m;
            if (same != count) bitwiseAll = false;
            double vmax = 0.0;
            for (std::size_t i = 0; i < count; ++i) {
                const double a = std::fabs(static_cast<double>(singleHidden[i]));
                const double b = std::fabs(static_cast<double>(stackRun.hidden[i]));
                if (a > vmax) vmax = a;
                if (b > vmax) vmax = b;
            }
            const double atol = f32Ceil(rtol * vmax);
            for (std::size_t i = 0; i < count; ++i) {
                const double a = static_cast<double>(singleHidden[i]);
                const double b = static_cast<double>(stackRun.hidden[i]);
                if (!(std::fabs(a - b) <= atol + rtol * std::fabs(b))) {
                    withinAll = false;
                    break;
                }
            }
        }
        std::printf("  layer0_crosscheck %s: run_layer0(temporary KV) vs run_layers(KvSession): "
                    "bitwise=%zu/%zu max_abs=%.3e bitwise_all=%s within_tol(rtol=4u)=%s\n",
                    c.name, totalSame, totalCount, maxAbs, bitwiseAll ? "true" : "false",
                    withinAll ? "true" : "false");
        if (!bitwiseAll && !withinAll) {
            failure = std::string("layer0_crosscheck ") + c.name +
                      " 两路径不一致且超跨 dispatch 容差（max_abs=" + std::to_string(maxAbs) + "）";
            break;
        }
    }
    engine::release_layer0_weights(g_env.fixture->pool, &w0);
    report("layer0_crosscheck", failure.empty(), failure);
}

void caseCausalityPrefix() {
    if (!g_paths.available) {
        std::printf("SKIP causality_prefix（%s）\n", g_paths.note.c_str());
        return;
    }
    if (!g_env.ready) {
        report("causality_prefix", false, g_env.error);
        return;
    }
    std::string failure;
    const std::uint32_t nLayers = static_cast<std::uint32_t>(g_env.model.layers.size());
    const std::size_t n_embd = g_env.model.geometry.n_embd;
    const std::vector<std::uint32_t> tokens = {784, 6649, 315, 9454, 374};
    const std::size_t T = tokens.size();

    StackRun full;
    if (!runStack(g_env, tokens, nLayers, true, &full, failure)) {
        report("causality_prefix", false, failure);
        return;
    }

    // (a) 严格因果性：改未来 token 3/4，28 层的位置 0..2 的 7 张量 + hidden 逐位不变。
    std::vector<std::uint32_t> modified = tokens;
    modified[3] = 0;
    modified[4] = 0;
    StackRun alt;
    if (!runStack(g_env, modified, nLayers, true, &alt, failure)) {
        report("causality_prefix", false, failure);
        return;
    }
    const std::size_t past = 3;
    std::size_t pastElements = 0;
    std::size_t pastSame = 0;
    for (std::uint32_t l = 0; l < nLayers && failure.empty(); ++l) {
        const auto fa = captureEntries(full.layers[l], g_env.model);
        const auto fb = captureEntries(alt.layers[l], g_env.model);
        for (std::size_t s = 0; s < fa.size(); ++s) {
            const std::size_t count = past * fa[s].perPos;
            double m = 0.0;
            const std::size_t same = bitwiseCompare(*fa[s].actual, *fb[s].actual, count, &m);
            pastElements += count;
            pastSame += same;
            if (same != count) {
                failure = "因果性失败：layer " + std::to_string(l) + " " + fa[s].suffix +
                          " 位置 0..2 不逐位相同（max_abs=" + std::to_string(m) + "）";
                break;
            }
        }
        if (!failure.empty()) {
            break;
        }
        const std::size_t count = past * n_embd;
        double m = 0.0;
        const std::size_t same =
            bitwiseCompare(full.layers[l].hidden, alt.layers[l].hidden, count, &m);
        pastElements += count;
        pastSame += same;
        if (same != count) {
            failure = "因果性失败：layer " + std::to_string(l) +
                      " hidden 位置 0..2 不逐位相同（max_abs=" + std::to_string(m) + "）";
            break;
        }
    }
    if (failure.empty()) {
        // 未来位置确实改变了（防测试空转）：最后一层位置 4 的 hidden。
        const std::size_t off = 4 * n_embd;
        bool changed = false;
        for (std::size_t i = off; i < off + n_embd; ++i) {
            if (full.layers[nLayers - 1].hidden[i] != alt.layers[nLayers - 1].hidden[i]) {
                changed = true;
                break;
            }
        }
        if (!changed) {
            failure = "改未来 token 后最后一层位置 4 的 hidden 未变（测试空转）";
        } else {
            std::printf("  causality_future_change: 28 layers x (7 tensors + hidden), positions "
                        "0..2 bitwise identical after changing tokens 3/4 (%zu/%zu elements, "
                        "strict causality)\n",
                        pastSame, pastElements);
        }
    }

    // (b) 前缀：k=1..4（k=5 即整段 full）只喂前 k 个 token 跑 28 层，位置 0..k-1
    // 的每层 hidden 与整段一致（跨 dispatch 判据：rtol=4u、atol=f32ceil(4u*Vmax)）。
    const double rtol = 4.0 * kU;
    for (std::size_t k = 1; k < T && failure.empty(); ++k) {
        std::vector<std::uint32_t> prefix(tokens.begin(), tokens.begin() + static_cast<long>(k));
        StackRun pre;
        if (!runStack(g_env, prefix, nLayers, true, &pre, failure)) {
            break;
        }
        std::size_t bitwiseLayers = 0;
        double maxAbs = 0.0;
        bool within = true;
        for (std::uint32_t l = 0; l < nLayers && within; ++l) {
            const std::size_t count = k * n_embd;
            double m = 0.0;
            const std::size_t same =
                bitwiseCompare(pre.layers[l].hidden, full.layers[l].hidden, count, &m);
            if (same == count) {
                ++bitwiseLayers;
            }
            if (m > maxAbs) {
                maxAbs = m;
            }
            double vmax = 0.0;
            for (std::size_t i = 0; i < count; ++i) {
                const double a = std::fabs(static_cast<double>(pre.layers[l].hidden[i]));
                const double b = std::fabs(static_cast<double>(full.layers[l].hidden[i]));
                if (a > vmax) vmax = a;
                if (b > vmax) vmax = b;
            }
            const double atol = f32Ceil(rtol * vmax);
            for (std::size_t i = 0; i < count; ++i) {
                const double a = static_cast<double>(pre.layers[l].hidden[i]);
                const double b = static_cast<double>(full.layers[l].hidden[i]);
                if (!(std::fabs(a - b) <= atol + rtol * std::fabs(b))) {
                    within = false;
                    failure = "prefix k=" + std::to_string(k) + " layer " + std::to_string(l) +
                              " hidden 与整段不一致（跨 dispatch 容差外，max_abs=" +
                              std::to_string(m) + "）";
                    break;
                }
            }
        }
        std::printf("  prefix k=%zu: layers=%u bitwise_layers=%zu max_abs=%.3e "
                    "within(cross-dispatch rtol=4u)=%s\n",
                    k, nLayers, bitwiseLayers, maxAbs, within ? "true" : "false");
        if (failure.empty()) {
            // 最终输出（最后一层 hidden）单独报告。
            const std::size_t count = k * n_embd;
            double m = 0.0;
            const std::size_t same = bitwiseCompare(pre.hidden, full.hidden, count, &m);
            std::printf("  prefix k=%zu final_hidden: bitwise=%zu/%zu max_abs=%.3e\n", k, same,
                        count, m);
        }
    }
    report("causality_prefix", failure.empty(), failure);
}

void caseDeterminismClear() {
    if (!g_paths.available) {
        std::printf("SKIP determinism_clear（%s）\n", g_paths.note.c_str());
        return;
    }
    if (!g_env.ready) {
        report("determinism_clear", false, g_env.error);
        return;
    }
    std::string failure;
    const std::uint32_t nLayers = static_cast<std::uint32_t>(g_env.model.layers.size());
    const std::size_t n_embd = g_env.model.geometry.n_embd;
    const std::vector<std::uint32_t> tokens = {784, 6649, 315, 9454, 374};
    const std::size_t T = tokens.size();
    const std::size_t embCount = T * n_embd;

    StackRun run1;
    if (!runStack(g_env, tokens, nLayers, true, &run1, failure)) {
        report("determinism_clear", false, failure);
        return;
    }
    // 每层 KvSession 独立 position：运行后都等于 T。
    for (std::uint32_t l = 0; l < nLayers && failure.empty(); ++l) {
        const std::uint32_t pos = g_env.sessions.layers[l]->position();
        if (pos != T) {
            failure = "运行后 layer " + std::to_string(l) + " position=" + std::to_string(pos) +
                      "（期望 " + std::to_string(T) + "）";
        }
    }
    // 第二遍（runStack 开头 clear 每层 KvSession）：与第一遍逐位相同。
    StackRun run2;
    if (failure.empty() && runStack(g_env, tokens, nLayers, true, &run2, failure)) {
        if (std::memcmp(run1.hidden.data(), run2.hidden.data(), embCount * sizeof(float)) != 0) {
            failure = "第二遍（clear 后重跑）final hidden 与第一遍不逐位相同";
        }
        for (std::uint32_t l = 0; l < nLayers && failure.empty(); ++l) {
            const auto a = captureEntries(run1.layers[l], g_env.model);
            const auto b = captureEntries(run2.layers[l], g_env.model);
            for (std::size_t s = 0; s < a.size(); ++s) {
                double m = 0.0;
                const std::size_t count = a[s].perPos * T;
                if (bitwiseCompare(*a[s].actual, *b[s].actual, count, &m) != count) {
                    failure = "第二遍 layer " + std::to_string(l) + " " + a[s].suffix +
                              " 不逐位相同（max_abs=" + std::to_string(m) + "）";
                    break;
                }
            }
            if (failure.empty()) {
                double m = 0.0;
                if (bitwiseCompare(run1.layers[l].hidden, run2.layers[l].hidden, embCount, &m) !=
                    embCount) {
                    failure = "第二遍 layer " + std::to_string(l) +
                              " hidden 不逐位相同（max_abs=" + std::to_string(m) + "）";
                }
            }
        }
        if (failure.empty()) {
            std::printf("  determinism: second run after clear() is bitwise identical to first "
                        "run (28 layers x 7 tensors + hidden, %zu elements)\n",
                        embCount);
        }
    }
    // clear()：每层 position 归 0，kv_state 的 [0, T) 合法区全 0。
    if (failure.empty()) {
        const DenseStatus st = engine::clear_layer_sessions(g_env.sessions, kTask);
        if (!st.ok()) {
            failure = "clear_layer_sessions 失败: " + denseText(st);
        } else {
            const auto& g = g_env.model.geometry;
            for (std::uint32_t l = 0; l < nLayers && failure.empty(); ++l) {
                const auto* session = g_env.sessions.layers[l].get();
                if (session->position() != 0) {
                    failure = "clear 后 layer " + std::to_string(l) + " position=" +
                              std::to_string(session->position());
                    break;
                }
                const float* view = session->cpu_view();
                for (std::uint32_t kind = 0; kind < 2 && failure.empty(); ++kind) {
                    for (std::uint32_t h = 0; h < g.n_kv_heads && failure.empty(); ++h) {
                        for (std::uint32_t pos = 0; pos < T; ++pos) {
                            for (std::uint32_t d = 0; d < g.head_dim; ++d) {
                                const std::size_t idx =
                                    (((static_cast<std::size_t>(kind) * g.n_kv_heads + h) *
                                          g.context_length +
                                      pos) *
                                         g.head_dim +
                                     d);
                                if (view[idx] != 0.0f) {
                                    failure = "clear 后 layer " + std::to_string(l) +
                                              " kv_state 合法区非 0（kind=" +
                                              std::to_string(kind) + " h=" + std::to_string(h) +
                                              " pos=" + std::to_string(pos) + "）";
                                    break;
                                }
                            }
                            if (!failure.empty()) break;
                        }
                    }
                }
            }
            if (failure.empty()) {
                std::printf("  clear: all 28 KvSession position=0 and kv_state[0,%zu) region all "
                            "zero\n",
                            T);
            }
        }
    }
    report("determinism_clear", failure.empty(), failure);
}

void caseIllegalArguments() {
    std::string failure;
    DenseModel model;
    // 1) 缺 spec → IoError(object=spec 路径)。
    {
        const std::string missing = "/nonexistent/f06_stack_spec_missing.json";
        const DenseStatus st = engine::load_dense_model(missing, g_paths.model, &model, kTask);
        if (st.ok() || st.code != DenseCode::IoError || st.object != missing) {
            failure = "缺 spec 应 IoError(object=" + missing + ")，实为 " + denseText(st);
        }
    }
    if (failure.empty() && g_paths.available && g_env.ready) {
        // 2) 缺 GGUF → IoError(object=gguf 路径)。
        const std::string missingGguf = "/nonexistent/f06_stack_model_missing.gguf";
        DenseStatus st = engine::load_dense_model(g_paths.spec, missingGguf, &model, kTask);
        if (st.ok() || st.code != DenseCode::IoError || st.object != missingGguf) {
            failure = "缺 GGUF 应 IoError(object=" + missingGguf + ")，实为 " + denseText(st);
        }
        // 3) run_layers 非法参数。
        if (failure.empty()) {
            const auto& g = g_env.model.geometry;
            const std::uint32_t nLayers = static_cast<std::uint32_t>(g_env.model.layers.size());
            std::vector<float> h(g.n_embd, 0.0f);
            std::vector<float> out(g.n_embd, 0.0f);
            auto expectInvalid = [&](const char* what, const DenseStatus& s,
                                     const std::string& object) -> bool {
                if (s.ok() || s.code != DenseCode::InvalidArgument || s.object != object) {
                    failure = std::string(what) + " 应 InvalidArgument(object=" + object +
                              ")，实为 " + denseText(s);
                    return false;
                }
                return true;
            };
            // n_layers = 0
            st = engine::run_layers(g_env.fixture->cache, g_env.fixture->queues,
                                    g_env.fixture->pool, g_env.model, g_env.weights, g_env.sessions,
                                    h.data(), h.size(), 1, 0, out.data(), out.size(), {}, kTask);
            if (expectInvalid("n_layers=0", st, "n_layers")) {
                // n_layers 越界（block_count + 1）
                st = engine::run_layers(g_env.fixture->cache, g_env.fixture->queues,
                                        g_env.fixture->pool, g_env.model, g_env.weights,
                                        g_env.sessions, h.data(), h.size(), 1, nLayers + 1,
                                        out.data(), out.size(), {}, kTask);
                if (expectInvalid("n_layers 越界", st, "n_layers")) {
                    // seq_len = 0
                    st = engine::run_layers(g_env.fixture->cache, g_env.fixture->queues,
                                            g_env.fixture->pool, g_env.model, g_env.weights,
                                            g_env.sessions, h.data(), h.size(), 0, 1, out.data(),
                                            out.size(), {}, kTask);
                    if (expectInvalid("seq_len=0", st, "seq_len")) {
                        // 空输入指针
                        st = engine::run_layers(g_env.fixture->cache, g_env.fixture->queues,
                                                g_env.fixture->pool, g_env.model, g_env.weights,
                                                g_env.sessions, nullptr, 0, 1, 1, out.data(),
                                                out.size(), {}, kTask);
                        if (expectInvalid("空 input", st, "input")) {
                            // 空权重
                            DenseWeights emptyWeights;
                            st = engine::run_layers(g_env.fixture->cache, g_env.fixture->queues,
                                                    g_env.fixture->pool, g_env.model, emptyWeights,
                                                    g_env.sessions, h.data(), h.size(), 1, 1,
                                                    out.data(), out.size(), {}, kTask);
                            if (expectInvalid("空 weights", st, "weights")) {
                                // 空会话
                                LayerSessions emptySessions;
                                st = engine::run_layers(g_env.fixture->cache,
                                                        g_env.fixture->queues,
                                                        g_env.fixture->pool, g_env.model,
                                                        g_env.weights, emptySessions, h.data(),
                                                        h.size(), 1, 1, out.data(), out.size(),
                                                        {}, kTask);
                                expectInvalid("空 sessions", st, "sessions");
                            }
                        }
                    }
                }
            }
        }
    }
    if (failure.empty()) {
        std::printf("  illegal_arguments: missing spec, missing GGUF, n_layers=0, n_layers out "
                    "of range, seq_len=0, null input, empty weights, empty sessions all rejected "
                    "with object names\n");
    }
    report("illegal_arguments", failure.empty(), failure);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s\n", argv[0]);
        return a04::kExitInvalidUsage;
    }
    {
        Fixture probe;
        if (probe.device.deviceName().empty() || probe.device.deviceKey().empty()) {
            std::fprintf(stderr, "FAIL: empty Metal device name/key\n");
            return a04::kExitTestFailure;
        }
        std::printf("device=%s\n", probe.device.deviceName().c_str());
        std::printf("deviceKey=%s\n", probe.device.deviceKey().c_str());
    }
    g_paths = prepareModelPaths();
    std::printf("model=%s\nspec=%s\nmodel_available=%s%s%s\n", g_paths.model.c_str(),
                g_paths.spec.c_str(), g_paths.available ? "true" : "false",
                g_paths.note.empty() ? "" : " note=", g_paths.note.c_str());
    if (g_paths.available) {
        const bool ok = g_env.init(g_paths);
        if (ok) {
            std::printf("stack_env: layers=%zu kv_sessions=%zu kv_bytes_per_layer=%llu "
                        "total_kv_bytes=%llu\n",
                        g_env.model.layers.size(), g_env.sessions.layers.size(),
                        static_cast<unsigned long long>(
                            g_env.sessions.layers.empty() ? 0
                                                          : g_env.sessions.layers[0]->byte_count()),
                        static_cast<unsigned long long>(
                            g_env.sessions.layers.empty()
                                ? 0
                                : g_env.sessions.layers[0]->byte_count() *
                                      g_env.sessions.layers.size()));
        } else {
            std::printf("stack_env: init failed: %s\n", g_env.error.c_str());
        }
    }

    const std::pair<const char*, void (*)()> cases[] = {
        {"stack_hello", caseStackHello},
        {"stack_capital", caseStackCapital},
        {"layer0_crosscheck", caseLayer0Crosscheck},
        {"causality_prefix", caseCausalityPrefix},
        {"determinism_clear", caseDeterminismClear},
        {"illegal_arguments", caseIllegalArguments},
    };
    for (const auto& entry : cases) {
        entry.second();
    }
    if (g_env.ready) {
        std::printf("pipeline_cache: compileCount=%llu hitCount=%llu\n",
                    static_cast<unsigned long long>(g_env.fixture->cache.compileCount()),
                    static_cast<unsigned long long>(g_env.fixture->cache.hitCount()));
    }
    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (!g_paths.tempDir.empty()) {
        std::error_code ec;
        fs::remove_all(g_paths.tempDir, ec);
    }
    if (g_ran == 0) {
        return a04::kExitNoTestsRun;
    }
    return g_failures == 0 ? a04::kExitOk : a04::kExitTestFailure;
}
