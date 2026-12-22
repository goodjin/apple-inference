// tests/engine/f06_dense_final_test.cpp —— F06.dense.final.01（F06.03 最终 norm +
// 输出头）的自测。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§7.1（F06.03：
// engine::run_final = final RMSNorm + output gemv/gemm，tied token_embd 权重，
// 产出 [T, 65536] logits）、§7.2（参照来源：F06-pre CPU 参照逐层 + llama-debug
// 1.1.1 logits oracle）、§7.3（首偏差报告格式）、§14.1（llama-debug 已实测支持
// qwen3）、§14.7 第 7 条（qwen3 归一化权重直接乘存储值，不折叠 1+delta）、
// §4.7（退出码）。
//
// 用例清单（4 条）：
//   1. final_hello    hello（T=1）：28 层 run_layers → run_final → final_norm
//                     [896] 与 logits [65536] 对照 F06-pre 参照（atol=1e-4、
//                     rtol=1e-3，MANIFEST tolerances.gpu_vs_cpu_reference）；
//                     对照 llama-debug oracle（argmax 相等 + atol=0.5、
//                     rtol=0.05，MANIFEST tolerances.llama_debug）；打印两组
//                     数字（CPU 参照 vs GPU、GPU vs llama-debug、CPU 参照 vs
//                     llama-debug）；超差时按 §7.3 输出首偏差报告。
//   2. final_capital  capital（T=5）：同上；末位置 final_norm/logits 对照参照与
//                     oracle；检查完整维度 [5, 65536] 与有限性。
//   3. output_contract 不打开任何 KvSession 的独立 Fixture（证明 run_final KV
//                     无关）：合成 hidden [5, 896] → final_norm/logits 完整维度
//                     [T, 896]/[T, 65536]、全部有限无 NaN/Inf；两次运行逐位
//                     相同（确定性）；同一行 hidden 的 T=1（gemv_q4_1）与
//                     T=5（gemm_q4_1）两路径对照（同 dispatch 逐位或跨
//                     dispatch 容差 rtol=4u 内）。
//   4. illegal_arguments  空 hidden / 空 logits / seq_len=0 / seq_len 超
//                     context_length / 空权重（含 output_norm 或 token_embd
//                     句柄为 0）/ spec 缺 output_norm.weight / 缺
//                     token_embd.weight 均拒收且带对象。
//   main 打印 device/deviceKey（真实 Metal 后端证明）与 pipeline 编译/命中计数。
//
// 容差来源与冻结（与 F06.01/02 同一口径，MANIFEST tolerances）：
//   gpu_vs_cpu_reference：atol=1e-4、rtol=1e-3，
//     判据 |actual−expected| ≤ atol + rtol·|expected|。
//   llama_debug：atol=0.5、rtol=0.05（MANIFEST 注：只用于「同一实现族的一致性」，
//     不能用来判 GPU 内核精度——llama.cpp 的 Q4_1 点积把激活量化到 Q8_0，每次
//     矩阵乘带 ~1e-3 相对误差，逐层放大后到 ~1e-2；GPU 内核精度应与 CPU 参照比）。
//   跨 dispatch（§9.1）：rtol=4u（u = 2^-24）、atol = f32ceil(4u·Vmax)。
//
// 模型/spec：默认小模型路径 + `python -m gguf.spec_export` 现导 spec.json 到
// 临时目录；可用 F06_FINAL_MODEL / F06_FINAL_SPEC / F06_FINAL_PYTHON 覆盖。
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
using engine::LayerSessions;

constexpr const char* kTask = "f06.dense.final.selftest";
constexpr const char* kDefaultModel =
    "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf";
constexpr const char* kDefaultPython = "/Users/good/local-ai/envs/qwen3.8/bin/python";

// 冻结容差（来源见文件头注释，MANIFEST tolerances 段）。
constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-3;
constexpr double kLlamaAtol = 0.5;
constexpr double kLlamaRtol = 0.05;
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

bool writeFileBytes(const fs::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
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
    const char* envModel = std::getenv("F06_FINAL_MODEL");
    p.model = envModel != nullptr ? envModel : kDefaultModel;
    const char* envSpec = std::getenv("F06_FINAL_SPEC");
    if (envSpec != nullptr && envSpec[0] != '\0') {
        p.spec = envSpec;
    } else {
        std::string python = kDefaultPython;
        const char* envPython = std::getenv("F06_FINAL_PYTHON");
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
            fs::temp_directory_path() / ("f06_dense_final_" + std::to_string(static_cast<long>(::getpid())));
        fs::create_directories(p.tempDir, ec);
        if (ec) {
            p.note = "临时目录创建失败: " + ec.message();
            return p;
        }
        const fs::path specPath = p.tempDir / "spec.json";
        const std::string cmd = "cd \"" + std::string(F06_FINAL_REPO_ROOT) + "\" && \"" + python +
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
    const fs::path dir = fs::path(F06_FINAL_FIXTURE_DIR);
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

// §7.3 首偏差报告（一条 JSON 一行；全局 op 用 op.global.{kind}，layer=block_count）。
void printFirstDeviationFinal(std::uint32_t afterLayer, const char* opKind, const char* tensor,
                              const TensorResult& r, double atol, double rtol) {
    std::printf(
        "FIRST_DEVIATION {\"layer\":%u,\"op\":\"op.global.%s\",\"tensor\":\"%s\",\"position\":%zu,"
        "\"metric\":\"max_abs\",\"actual\":%.9g,\"expected\":%.9g,\"abs_error\":%.9g,"
        "\"rel_error\":%.9g,\"failure_count\":%zu,\"tolerance\":{\"atol\":%.9g,\"rtol\":%.9g}}\n",
        afterLayer, opKind, tensor, r.first_position, r.first_actual, r.first_expected,
        r.first_abs, r.first_rel, r.failures, atol, rtol);
}

// logits 与 oracle 的差异统计（与 F06-pre 生成器 compare_logits 同口径）。
struct OracleStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double max_rel = 0.0;
    std::size_t argmax_a = 0;
    std::size_t argmax_b = 0;
    bool argmax_equal = false;
    double cosine = 0.0;
    std::size_t failures = 0;
};

// argmax：并列取最小 token id（严格 > 才更新；与 numpy argmax 及 §8.1 一致）。
std::size_t argmaxOf(const float* v, std::size_t n) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < n; ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

OracleStats compareLogits(const float* a, const float* b, std::size_t n, double atol,
                          double rtol) {
    OracleStats s;
    double sum_abs = 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double av = static_cast<double>(a[i]);
        const double bv = static_cast<double>(b[i]);
        if (std::isnan(av) || std::isnan(bv) || std::isinf(av) || std::isinf(bv)) {
            ++s.failures;
            continue;
        }
        const double diff = std::fabs(av - bv);
        if (diff > s.max_abs) {
            s.max_abs = diff;
        }
        sum_abs += diff;
        const double denom = std::fabs(bv) > 1e-12 ? std::fabs(bv) : 1e-12;
        const double rel = diff / denom;
        if (rel > s.max_rel) {
            s.max_rel = rel;
        }
        if (!(diff <= atol + rtol * std::fabs(bv))) {
            ++s.failures;
        }
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    s.mean_abs = n > 0 ? sum_abs / static_cast<double>(n) : 0.0;
    s.argmax_a = argmaxOf(a, n);
    s.argmax_b = argmaxOf(b, n);
    s.argmax_equal = s.argmax_a == s.argmax_b;
    const double norm = std::sqrt(na) * std::sqrt(nb);
    s.cosine = norm > 0.0 ? dot / norm : 0.0;
    return s;
}

bool allFinite(const float* v, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(static_cast<double>(v[i]))) {
            return false;
        }
    }
    return true;
}

// ---- 堆叠运行环境（模型、28 层权重 + 全局 output_norm/token_embd、28 个 KvSession） ----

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

// 跑全部 28 层，返回最终 hidden [T, n_embd]。
bool runStack(StackEnv& env, const std::vector<std::uint32_t>& tokens, std::vector<float>* hidden,
              std::string& failure) {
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
    hidden->assign(static_cast<std::size_t>(n) * g.n_embd, 0.0f);
    const std::uint32_t nLayers = static_cast<std::uint32_t>(env.model.layers.size());
    st = engine::run_layers(env.fixture->cache, env.fixture->queues, env.fixture->pool, env.model,
                            env.weights, env.sessions, h.data(), h.size(), n, nLayers,
                            hidden->data(), hidden->size(), {}, kTask);
    if (!st.ok()) {
        failure = "run_layers 失败: " + denseText(st);
        return false;
    }
    return true;
}

// ---- 用例 ----

ModelPaths g_paths;
StackEnv g_env;

// hello / capital 共用：28 层 → run_final → 对照 F06-pre 参照与 llama-debug oracle。
std::string runFinalCase(const std::string& caseName, const CaseData& ref,
                         const std::vector<std::uint32_t>& tokens, const DenseModel& model,
                         const DenseWeights& weights, rt::PipelineCache& cache,
                         rt::QueueSet& queues, rt::BufferPool& pool, const float* hidden,
                         std::vector<float>* logitsOut, std::vector<float>* finalNormOut) {
    const auto& g = model.geometry;
    const std::size_t T = tokens.size();
    const std::size_t n_embd = g.n_embd;
    const std::size_t vocab = g.vocab_size;
    if (T == 0) {
        return "tokens 为空";
    }
    std::vector<float> logits(T * vocab, 0.0f);
    std::vector<float> finalNorm(T * n_embd, 0.0f);
    const DenseStatus st = engine::run_final(cache, queues, pool, model, weights, hidden,
                                             static_cast<std::uint32_t>(T), logits.data(),
                                             finalNorm.data(), kTask);
    if (!st.ok()) {
        return "run_final 失败: " + denseText(st);
    }
    if (logitsOut != nullptr) {
        *logitsOut = logits;
    }
    if (finalNormOut != nullptr) {
        *finalNormOut = finalNorm;
    }
    const std::size_t lastPos = T - 1;
    const float* lastFinalNorm = finalNorm.data() + lastPos * n_embd;
    const float* lastLogits = logits.data() + lastPos * vocab;

    // 1) final_norm（末位置 [896]）对照 F06-pre 参照。
    {
        const auto it = ref.tensors.find("final_norm");
        if (it == ref.tensors.end() || it->second.size() != n_embd) {
            return "参照缺 final_norm 或长度不符";
        }
        const TensorResult r = compareTensor("final_norm", lastFinalNorm, it->second.data(),
                                             n_embd, n_embd, kAtol, kRtol);
        std::printf("[%s] final_norm vs ref: max_abs=%.3e (at |ref|=%.3e) max_rel=%.3e "
                    "failures=%zu/%zu (atol=%.1e rtol=%.1e)\n",
                    caseName.c_str(), r.max_abs, r.max_abs_ref, r.max_rel, r.failures, r.count,
                    kAtol, kRtol);
        if (r.failures > 0) {
            printFirstDeviationFinal(static_cast<std::uint32_t>(model.layers.size()),
                                     "final_norm", "final_norm", r, kAtol, kRtol);
            return caseName + " final_norm 超差: failures=" + std::to_string(r.failures) +
                   " max_abs=" + std::to_string(r.max_abs);
        }
    }

    // 2) logits（末位置 [65536]）对照 F06-pre 参照。
    std::vector<float> refLogits;
    {
        const auto it = ref.tensors.find("logits");
        if (it == ref.tensors.end() || it->second.size() != vocab) {
            return "参照缺 logits 或长度不符";
        }
        refLogits = it->second;
        const TensorResult r = compareTensor("logits", lastLogits, refLogits.data(), vocab, vocab,
                                             kAtol, kRtol);
        std::printf("[%s] logits vs ref: max_abs=%.3e (at |ref|=%.3e) max_rel=%.3e "
                    "failures=%zu/%zu (atol=%.1e rtol=%.1e)\n",
                    caseName.c_str(), r.max_abs, r.max_abs_ref, r.max_rel, r.failures, r.count,
                    kAtol, kRtol);
        if (r.failures > 0) {
            printFirstDeviationFinal(static_cast<std::uint32_t>(model.layers.size()),
                                     "output_head", "logits", r, kAtol, kRtol);
            return caseName + " logits 超差: failures=" + std::to_string(r.failures) +
                   " max_abs=" + std::to_string(r.max_abs);
        }
    }

    // 3) 完整维度与有限性。
    if (logits.size() != T * vocab || !allFinite(logits.data(), logits.size())) {
        return "logits 维度或有限性检查失败";
    }
    if (finalNorm.size() != T * n_embd || !allFinite(finalNorm.data(), finalNorm.size())) {
        return "final_norm 维度或有限性检查失败";
    }
    std::printf("[%s] logits_shape=[%zu,%zu] final_norm_shape=[%zu,%zu] finite=true\n",
                caseName.c_str(), T, vocab, T, n_embd);

    // 4) 对照 llama-debug oracle（65536×f32，末位置 logits）。
    const fs::path oraclePath =
        fs::path(F06_FINAL_FIXTURE_DIR) / ("case_" + caseName + "_llama_logits.bin");
    std::string oracleBytes;
    if (!readFileBytes(oraclePath, &oracleBytes)) {
        return "读取 oracle 失败: " + oraclePath.string();
    }
    if (oracleBytes.size() != vocab * sizeof(float)) {
        return "oracle 字节数不符（期望 " + std::to_string(vocab * sizeof(float)) + "，实为 " +
               std::to_string(oracleBytes.size()) + "）";
    }
    std::vector<float> oracle(vocab);
    std::memcpy(oracle.data(), oracleBytes.data(), oracleBytes.size());
    const OracleStats gpuVsOracle = compareLogits(lastLogits, oracle.data(), vocab, kLlamaAtol,
                                                  kLlamaRtol);
    const OracleStats refVsOracle = compareLogits(refLogits.data(), oracle.data(), vocab,
                                                  kLlamaAtol, kLlamaRtol);
    std::printf("[%s] gpu logits vs llama-debug oracle: max_abs=%.6g mean_abs=%.6g "
                "argmax_gpu=%zu argmax_oracle=%zu argmax_equal=%s failures=%zu/%zu "
                "(atol=%.1f rtol=%.2f)\n",
                caseName.c_str(), gpuVsOracle.max_abs, gpuVsOracle.mean_abs, gpuVsOracle.argmax_a,
                gpuVsOracle.argmax_b, gpuVsOracle.argmax_equal ? "true" : "false",
                gpuVsOracle.failures, vocab, kLlamaAtol, kLlamaRtol);
    std::printf("[%s] cpu_ref logits vs llama-debug oracle: max_abs=%.6g mean_abs=%.6g "
                "argmax_cpu=%zu argmax_oracle=%zu argmax_equal=%s cosine=%.9f "
                "(MANIFEST comparison_cpu_vs_oracle 同口径)\n",
                caseName.c_str(), refVsOracle.max_abs, refVsOracle.mean_abs, refVsOracle.argmax_a,
                refVsOracle.argmax_b, refVsOracle.argmax_equal ? "true" : "false",
                refVsOracle.cosine);
    if (!gpuVsOracle.argmax_equal) {
        return caseName + " GPU logits argmax=" + std::to_string(gpuVsOracle.argmax_a) +
               " 与 llama-debug oracle argmax=" + std::to_string(gpuVsOracle.argmax_b) + " 不相等";
    }
    if (gpuVsOracle.failures > 0) {
        return caseName + " GPU logits 与 llama-debug oracle 超容差: failures=" +
               std::to_string(gpuVsOracle.failures) +
               " max_abs=" + std::to_string(gpuVsOracle.max_abs);
    }
    return {};
}

void caseFinalHello() {
    if (!g_paths.available) {
        std::printf("SKIP final_hello（%s）\n", g_paths.note.c_str());
        return;
    }
    if (!g_env.ready) {
        report("final_hello", false, g_env.error);
        return;
    }
    std::string failure;
    CaseData ref;
    if (!loadCaseData("hello", &ref, &failure)) {
        report("final_hello", false, failure);
        return;
    }
    std::vector<float> hidden;
    if (runStack(g_env, ref.prompt_ids, &hidden, failure)) {
        failure = runFinalCase("hello", ref, ref.prompt_ids, g_env.model, g_env.weights,
                               g_env.fixture->cache, g_env.fixture->queues, g_env.fixture->pool,
                               hidden.data(), nullptr, nullptr);
    }
    report("final_hello", failure.empty(), failure);
}

void caseFinalCapital() {
    if (!g_paths.available) {
        std::printf("SKIP final_capital（%s）\n", g_paths.note.c_str());
        return;
    }
    if (!g_env.ready) {
        report("final_capital", false, g_env.error);
        return;
    }
    std::string failure;
    CaseData ref;
    if (!loadCaseData("capital", &ref, &failure)) {
        report("final_capital", false, failure);
        return;
    }
    std::vector<float> hidden;
    if (runStack(g_env, ref.prompt_ids, &hidden, failure)) {
        failure = runFinalCase("capital", ref, ref.prompt_ids, g_env.model, g_env.weights,
                               g_env.fixture->cache, g_env.fixture->queues, g_env.fixture->pool,
                               hidden.data(), nullptr, nullptr);
    }
    report("final_capital", failure.empty(), failure);
}

// 逐位比较两段 float；返回相同个数，并给出 max_abs。
std::size_t bitwiseCompare(const std::vector<float>& a, const std::vector<float>& b,
                           std::size_t count, double* maxAbs) {
    std::size_t same = 0;
    double m = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) {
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

void caseOutputContract() {
    if (!g_paths.available) {
        std::printf("SKIP output_contract（%s）\n", g_paths.note.c_str());
        return;
    }
    // 独立 Fixture：只 load_dense_model + load_dense_weights，**不打开任何
    // KvSession**（证明 run_final 与 KV 无关）。
    Fixture f;
    DenseModel model;
    DenseWeights weights;
    std::string failure;
    DenseStatus st = engine::load_dense_model(g_paths.spec, g_paths.model, &model, kTask);
    if (!st.ok()) {
        report("output_contract", false, "load_dense_model 失败: " + denseText(st));
        return;
    }
    st = engine::load_dense_weights(f.pool, model, &weights, kTask);
    if (!st.ok()) {
        report("output_contract", false, "load_dense_weights 失败: " + denseText(st));
        return;
    }
    const auto& g = model.geometry;
    const std::uint32_t T = 5;
    const std::size_t n_embd = g.n_embd;
    const std::size_t vocab = g.vocab_size;
    std::vector<float> hidden(T * n_embd);
    // 确定性合成 hidden（覆盖正负与不同量级）。
    for (std::uint32_t t = 0; t < T; ++t) {
        for (std::size_t i = 0; i < n_embd; ++i) {
            const double x = static_cast<double>(t * 131u + i * 7u);
            hidden[t * n_embd + i] =
                static_cast<float>(std::sin(x * 0.017) * 0.8 + std::cos(x * 0.0031) * 0.4);
        }
    }
    std::vector<float> logits5(T * vocab, 0.0f);
    std::vector<float> norm5(T * n_embd, 0.0f);
    st = engine::run_final(f.cache, f.queues, f.pool, model, weights, hidden.data(), T,
                           logits5.data(), norm5.data(), kTask);
    if (!st.ok()) {
        engine::release_dense_weights(f.pool, &weights);
        report("output_contract", false, "run_final(T=5) 失败: " + denseText(st));
        return;
    }
    if (logits5.size() != T * vocab || !allFinite(logits5.data(), logits5.size())) {
        failure = "T=5 logits 维度或有限性检查失败";
    }
    if (failure.empty() && (norm5.size() != T * n_embd || !allFinite(norm5.data(), norm5.size()))) {
        failure = "T=5 final_norm 维度或有限性检查失败";
    }
    // 确定性：第二次运行逐位相同。
    if (failure.empty()) {
        std::vector<float> logits5b(T * vocab, 0.0f);
        std::vector<float> norm5b(T * n_embd, 0.0f);
        st = engine::run_final(f.cache, f.queues, f.pool, model, weights, hidden.data(), T,
                               logits5b.data(), norm5b.data(), kTask);
        if (!st.ok()) {
            failure = "run_final 第二次失败: " + denseText(st);
        } else if (std::memcmp(logits5.data(), logits5b.data(),
                               logits5.size() * sizeof(float)) != 0 ||
                   std::memcmp(norm5.data(), norm5b.data(), norm5.size() * sizeof(float)) != 0) {
            failure = "第二次 run_final 与第一次不逐位相同（确定性失败）";
        }
    }
    // T=1（gemv_q4_1）vs T=5（gemm_q4_1）同一行：末位置 hidden 单独喂 T=1。
    if (failure.empty()) {
        std::vector<float> logits1(vocab, 0.0f);
        std::vector<float> norm1(n_embd, 0.0f);
        st = engine::run_final(f.cache, f.queues, f.pool, model, weights,
                               hidden.data() + (T - 1) * n_embd, 1, logits1.data(), norm1.data(),
                               kTask);
        if (!st.ok()) {
            failure = "run_final(T=1) 失败: " + denseText(st);
        } else {
            std::vector<float> rowLogits(logits5.begin() + static_cast<long>((T - 1) * vocab),
                                         logits5.end());
            std::vector<float> rowNorm(norm5.begin() + static_cast<long>((T - 1) * n_embd),
                                       norm5.end());
            double maxAbsL = 0.0;
            double maxAbsN = 0.0;
            const std::size_t sameL = bitwiseCompare(logits1, rowLogits, vocab, &maxAbsL);
            const std::size_t sameN = bitwiseCompare(norm1, rowNorm, n_embd, &maxAbsN);
            const bool bitwiseAll = (sameL == vocab) && (sameN == n_embd);
            // 跨 dispatch 容差（§9.1）：rtol=4u、atol=f32ceil(4u*Vmax)。
            const double rtol = 4.0 * kU;
            bool within = true;
            for (std::size_t i = 0; i < vocab; ++i) {
                double vmax = 0.0;
                const double a = std::fabs(static_cast<double>(logits1[i]));
                const double b = std::fabs(static_cast<double>(rowLogits[i]));
                if (a > vmax) vmax = a;
                if (b > vmax) vmax = b;
                const double atol = f32Ceil(rtol * vmax);
                if (!(std::fabs(static_cast<double>(logits1[i]) -
                                static_cast<double>(rowLogits[i])) <=
                      atol + rtol * std::fabs(static_cast<double>(rowLogits[i])))) {
                    within = false;
                    break;
                }
            }
            std::printf("  output_contract: no KvSession opened (KV-independent run_final); "
                        "logits_shape=[%u,%zu] final_norm_shape=[%u,%zu] finite=true "
                        "deterministic=true\n",
                        T, vocab, T, n_embd);
            std::printf("  output_contract: T=1(gemv_q4_1) vs T=5(gemm_q4_1) last row: "
                        "logits bitwise=%zu/%zu max_abs=%.3e; final_norm bitwise=%zu/%zu "
                        "max_abs=%.3e; within(cross-dispatch rtol=4u)=%s\n",
                        sameL, vocab, maxAbsL, sameN, n_embd, maxAbsN,
                        within ? "true" : "false");
            if (!bitwiseAll && !within) {
                failure = "T=1 与 T>1 两路径不一致且超跨 dispatch 容差（max_abs=" +
                          std::to_string(maxAbsL) + "）";
            }
        }
    }
    engine::release_dense_weights(f.pool, &weights);
    report("output_contract", failure.empty(), failure);
}

void caseIllegalArguments() {
    std::string failure;
    DenseModel emptyModel;
    DenseWeights emptyWeights;
    std::vector<float> logits(1, 0.0f);
    std::vector<float> hidden(1, 0.0f);
    auto expectInvalid = [&](const std::string& what, const DenseStatus& s, const std::string& object,
                             const char* stage = nullptr) -> bool {
        if (s.ok() || s.code != DenseCode::InvalidArgument || s.object != object ||
            (stage != nullptr && s.stage != stage)) {
            failure = std::string(what) + " 应 InvalidArgument(object=" + object +
                      (stage != nullptr ? std::string(", stage=") + stage : std::string()) +
                      ")，实为 " + denseText(s);
            return false;
        }
        return true;
    };

    // 1) 空 hidden / 空 logits / seq_len=0 / 空模型 geometry。
    //    空指针与 seq_len 校验发生在几何校验之前，用独立 Fixture（只做参数校验，
    //    不加载模型，不依赖 g_env 是否就绪）。
    Fixture f;
    {
        DenseStatus st = engine::run_final(f.cache, f.queues, f.pool, emptyModel, emptyWeights,
                                           nullptr, 1, logits.data(), nullptr, kTask);
        expectInvalid("空 hidden", st, "hidden");
    }
    if (failure.empty()) {
        DenseStatus st = engine::run_final(f.cache, f.queues, f.pool, emptyModel, emptyWeights,
                                           hidden.data(), 1, nullptr, nullptr, kTask);
        expectInvalid("空 logits", st, "logits");
    }
    if (failure.empty()) {
        DenseStatus st = engine::run_final(f.cache, f.queues, f.pool, emptyModel, emptyWeights,
                                           hidden.data(), 0, logits.data(), nullptr, kTask);
        expectInvalid("seq_len=0", st, "seq_len");
    }
    if (failure.empty()) {
        // geometry 无效（context_length 有效但 n_embd/vocab_size 为 0）→ object=geometry。
        DenseModel badGeom;
        badGeom.geometry.context_length = 16;
        DenseStatus st = engine::run_final(f.cache, f.queues, f.pool, badGeom, emptyWeights,
                                           hidden.data(), 1, logits.data(), nullptr, kTask);
        expectInvalid("无效 geometry", st, "geometry");
    }

    // 2) 真实模型：seq_len 超 context_length、空权重、output_norm/token_embd 句柄为 0、
    //    spec 缺 output_norm.weight / token_embd.weight。
    if (failure.empty() && g_paths.available && g_env.ready) {
        const auto& g = g_env.model.geometry;
        std::vector<float> h(g.n_embd, 0.0f);
        std::vector<float> out(g.vocab_size, 0.0f);
        DenseStatus st = engine::run_final(g_env.fixture->cache, g_env.fixture->queues,
                                           g_env.fixture->pool, g_env.model, g_env.weights,
                                           h.data(), g.context_length + 1, out.data(), nullptr,
                                           kTask);
        if (expectInvalid("seq_len 超 context_length", st, "seq_len")) {
            st = engine::run_final(g_env.fixture->cache, g_env.fixture->queues, g_env.fixture->pool,
                                   g_env.model, emptyWeights, h.data(), 1, out.data(), nullptr,
                                   kTask);
            if (expectInvalid("空 weights", st, "weights")) {
                DenseWeights noGlobals = g_env.weights;
                noGlobals.output_norm = 0;
                noGlobals.token_embd = 0;
                st = engine::run_final(g_env.fixture->cache, g_env.fixture->queues,
                                       g_env.fixture->pool, g_env.model, noGlobals, h.data(), 1,
                                       out.data(), nullptr, kTask);
                expectInvalid("全局权重句柄为 0", st, "weights");
            }
        }
        // spec 缺张量：把 spec.json 里的张量名改掉（保持 tensor_count 与 GGUF
        // n_tensors 一致，走到对应张量的校验处）。
        std::string specText;
        if (failure.empty() && readFileBytes(g_paths.spec, &specText)) {
            const fs::path tmpDir = fs::temp_directory_path() /
                                    ("f06_dense_final_badspec_" +
                                     std::to_string(static_cast<long>(::getpid())));
            std::error_code ec;
            fs::create_directories(tmpDir, ec);
            struct BadSpec {
                const char* from;
                const char* to;
                const char* object;
            };
            const BadSpec badSpecs[] = {
                {"\"output_norm.weight\"", "\"output_norm.weight_x\"", "output_norm.weight"},
                {"\"token_embd.weight\"", "\"token_embd.weight_x\"", "token_embd.weight"},
            };
            for (const BadSpec& b : badSpecs) {
                if (!failure.empty()) {
                    break;
                }
                std::string text = specText;
                const std::size_t pos = text.find(b.from);
                if (pos == std::string::npos) {
                    failure = std::string("spec.json 里找不到 ") + b.from;
                    break;
                }
                text.replace(pos, std::strlen(b.from), b.to);
                const fs::path badPath = tmpDir / (std::string("spec_") + b.object + ".json");
                if (!writeFileBytes(badPath, text)) {
                    failure = "写坏 spec 失败: " + badPath.string();
                    break;
                }
                DenseModel badModel;
                st = engine::load_dense_model(badPath.string(), g_paths.model, &badModel, kTask);
                expectInvalid(std::string("spec 缺 ") + b.object, st, b.object, "spec");
            }
            fs::remove_all(tmpDir, ec);
        }
    }
    if (failure.empty()) {
        std::printf("  illegal_arguments: null hidden, null logits, seq_len=0, empty geometry, "
                    "seq_len>context_length, empty weights, zero global weight handles, missing "
                    "output_norm.weight, missing token_embd.weight all rejected with object names\n");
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
            std::printf("final_env: layers=%zu kv_sessions=%zu vocab_size=%u output_norm_buf=%llu "
                        "token_embd_buf=%llu\n",
                        g_env.model.layers.size(), g_env.sessions.layers.size(),
                        g_env.model.geometry.vocab_size,
                        static_cast<unsigned long long>(g_env.weights.output_norm),
                        static_cast<unsigned long long>(g_env.weights.token_embd));
        } else {
            std::printf("final_env: init failed: %s\n", g_env.error.c_str());
        }
    }

    const std::pair<const char*, void (*)()> cases[] = {
        {"final_hello", caseFinalHello},
        {"final_capital", caseFinalCapital},
        {"output_contract", caseOutputContract},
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
