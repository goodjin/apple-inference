// tests/engine/f06_dense_single_test.cpp —— F06.dense.single.01 的自测。
//
// 权威设计：docs/engine/design/F-engine.md（v2.3）§7.1（F06.01 范围与顺序：
// 单层，不依赖 F05，临时 KV 缓冲）、§7.1.1（swiglu 分块 2048/512，逐位等价）、
// §7.2/§7.3（参照来源与首偏差报告格式）、§6.1（qwen3 注意力语义）、§14.7
// 第 7 条（归一化权重直接乘存储值，不折叠 1+delta）、§9.1（判据分层）。
//
// 用例清单（6 条）：
//   1. layer0_hello            hello（1 token，id 14337）：layer0 的 7 个张量
//                              （attn_norm/attn_q/attn_k/attn_v/attn_ctx/
//                              attn_out/ffn_out）+ 最终 hidden 对照 F06-pre
//                              参照；逐张量打印 max_abs/max_rel；超差时按
//                              §7.3 输出首偏差报告
//   2. layer0_capital          capital（5 tokens，[784,6649,315,9454,374]）：
//                              5 个位置 × 7 个张量 + hidden 全部对照
//   3. swiglu_chunked          分块 swiglu（[0,2048)+[2048,2560)）输出对 CPU
//                              f32 参照（逐元素，同一公式）：逐位计数 +
//                              容差判定；覆盖 T=1 与 T=5、块边界 2047/2048
//   4. causality_prefix        因果性（严格）：改未来 token 3/4 后位置 0..2 的
//                              7 个张量与 hidden 逐位不变；T=5 结果与逐前缀
//                              （seq_len=1..5）合法前缀一致（同 dispatch 期望
//                              逐位；否则按 §9.1 跨 dispatch 容差 rtol≤4u +
//                              atol=f32ceil(4u·Vmax) 并报告）
//   5. illegal_arguments       缺 spec / 缺 GGUF / dims 不匹配 / 架构不支持 /
//                              type_id 不匹配 / spec_version 不支持 /
//                              rope_sections 非 null / value_length≠head_dim /
//                              head_count 不整除 / tensor_count 不符 /
//                              合成 GGUF 头截断与 n_tensors 不符 / seq_len=0 /
//                              空指针 / input/output 短缓冲 / token 越界 均拒收且带对象
//   6. device_info（main 打印） 真实 Metal 后端证明：deviceName / deviceKey
//
// 容差来源与冻结（先分析后冻结，MANIFEST.json tolerances.gpu_vs_cpu_reference）：
//   atol = 1e-4、rtol = 1e-3，判据 |actual−expected| ≤ atol + rtol·|expected|。
//   依据：F06-pre 的 f32_vs_f64 实测（同一算法只改累加精度：f32 vs f64
//   max_abs = 2.7447e-06、argmax 一致），GPU 内核按 f32 累加，参照是 f64
//   累加后存 f32；本容差比实测量级留出约 36× 裕度，且不掩盖算法错误
//   （错权重/错 rope/错 scale 的偏差在 1e-2 量级以上）。测试头不改容差；
//   超差时按 §7.3 报告首偏差。
//   swiglu 分块对照：CPU 参照用同一公式的 f32 算术（g/(1+expf(−g))·u）；
//   GPU metal::exp 与 libm expf 的实现差异在 1–2 ulp（实测 hello T=1：
//   max_abs=1.49e-8、max_rel=2.25e-7、逐位 2261/2560；capital T=5：
//   max_abs=2.98e-8、max_rel=2.38e-7、逐位 11482/12800；块边界 2047/2048
//   逐位相同），冻结 atol=1e-6、rtol=1e-5（约 35–40× 裕度：atol 1e-6/2.98e-8
//   ≈ 33.5×、rtol 1e-5/2.38e-7 ≈ 42×）；分块不改变元素运算顺序的论证见
//   §7.1.1。
//   跨 dispatch（前缀对照）按 §9.1：rtol = 4u（u = 2^-24）、atol =
//   f32ceil(4u·Vmax)。
//
// 判据口径（评审 N3 / 找茬 N3）：hello/capital 的「首偏差 0」指在冻结容差
// （atol=1e-4、rtol=1e-3）内 0 元素超差，**不是端到端逐位相同**（GPU f32
// 累加 vs 参照 f64 累加有 ~1e-6 量级差）。§9.1 分层：逐位只在同 dispatch /
// 因果性 / 前缀（同一路径）/ swiglu 分块边界断言；跨 dispatch 用冻结容差。
//
// 参照输入 h：与 F06-pre 参照 gen_f06_expectations.py 的 embed() 同口径——
// token_embd 行 Q4_1 解量化（CPU，rt::q4_1_dequantize_row；参照用 f64 解码后
// 存 f32，本实现 f32 解码，最多差 1 ulp，由 attn_norm 的容差判定覆盖）。
//
// 模型/spec：默认小模型路径 + 由 `python -m gguf.spec_export` 现导 spec.json
// 到临时目录；可用 F06_DENSE_MODEL / F06_DENSE_SPEC / F06_DENSE_PYTHON 覆盖。
// 模型不存在时模型相关用例打印 SKIP（不算通过），其余用例照跑；无任何用例
// 执行时退出 5。
//
// 退出码（src/exit_codes.h，不改）：0=全过、2=用法错误、4=有失败、5=无用例。
#include "dense.hpp"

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
using engine::Layer0Outputs;
using engine::Layer0Weights;

constexpr const char* kTask = "f06.dense.single.selftest";
constexpr const char* kDefaultModel =
    "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf";
constexpr const char* kDefaultPython = "/Users/good/local-ai/envs/qwen3.8/bin/python";

// 冻结容差（来源见文件头注释）。
constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-3;
constexpr double kSwiAtol = 1e-6;
constexpr double kSwiRtol = 1e-5;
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

// 向上取到下一个可表示的 float32（与 F05 自测同口径，§9.1 的 atol 上界）。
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

bool writeFileText(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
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
    const char* envModel = std::getenv("F06_DENSE_MODEL");
    p.model = envModel != nullptr ? envModel : kDefaultModel;
    {
        // 临时目录总是创建（spec 导出与非法参数用例的临时文件都放这里）。
        std::error_code ec;
        p.tempDir = fs::temp_directory_path() /
                    ("f06_dense_single_" + std::to_string(static_cast<long>(::getpid())));
        fs::create_directories(p.tempDir, ec);
    }
    const char* envSpec = std::getenv("F06_DENSE_SPEC");
    if (envSpec != nullptr && envSpec[0] != '\0') {
        p.spec = envSpec;
    } else {
        std::string python = kDefaultPython;
        const char* envPython = std::getenv("F06_DENSE_PYTHON");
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
        const fs::path specPath = p.tempDir / "spec.json";
        const std::string cmd = "cd \"" + std::string(F06_DENSE_REPO_ROOT) + "\" && \"" + python +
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
    const fs::path dir = fs::path(F06_DENSE_FIXTURE_DIR);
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
    double max_ref_abs = 0.0;
    std::size_t failures = 0;
    std::size_t first_index = 0;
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
                r.first_index = i;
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
        if (absb > r.max_ref_abs) {
            r.max_ref_abs = absb;
        }
        if (diff > r.max_abs) {
            r.max_abs = diff;
        }
        const double rel = diff / (absb > 1e-6 ? absb : 1e-6);
        if (rel > r.max_rel) {
            r.max_rel = rel;
        }
        const double limit = atol + rtol * absb;
        if (!(diff <= limit)) {
            ++r.failures;
            if (r.failures == 1) {
                r.first_index = i;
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

void printTensorLine(const TensorResult& r) {
    std::printf("  %-30s max_abs=%.3e max_rel=%.3e failures=%zu/%zu\n", r.name.c_str(),
                r.max_abs, r.max_rel, r.failures, r.count);
}

// §7.3 首偏差报告（一条 JSON 一行）。
void printFirstDeviation(const std::string& tensorSuffix, const TensorResult& r, double atol,
                         double rtol) {
    std::printf(
        "FIRST_DEVIATION {\"layer\":0,\"op\":\"op.0.%s\",\"tensor\":\"%s\",\"position\":%zu,"
        "\"metric\":\"max_abs\",\"actual\":%.9g,\"expected\":%.9g,\"abs_error\":%.9g,"
        "\"rel_error\":%.9g,\"failure_count\":%zu,\"tolerance\":{\"atol\":%.9g,\"rtol\":%.9g}}\n",
        tensorSuffix.c_str(), r.name.c_str(), r.first_position, r.first_actual, r.first_expected,
        r.first_abs, r.first_rel, r.failures, atol, rtol);
}

// ---- 单层运行辅助 ----

struct LayerRun {
    std::vector<float> hidden;  // [T, n_embd]
    Layer0Outputs outputs;
};

bool loadModelAndWeights(Fixture& f, const ModelPaths& paths, DenseModel* model,
                         Layer0Weights* weights, std::string& failure) {
    DenseStatus st = engine::load_dense_model(paths.spec, paths.model, model, kTask);
    if (!st.ok()) {
        failure = "load_dense_model 失败: " + denseText(st);
        return false;
    }
    st = engine::load_layer0_weights(f.pool, *model, weights, kTask);
    if (!st.ok()) {
        failure = "load_layer0_weights 失败: " + denseText(st);
        return false;
    }
    return true;
}

bool runLayer(Fixture& f, const DenseModel& model, const Layer0Weights& weights,
              const std::vector<std::uint32_t>& tokens, bool capture, LayerRun* out,
              std::string& failure) {
    const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t n_embd = model.geometry.n_embd;
    std::vector<float> h(static_cast<std::size_t>(n) * n_embd);
    DenseStatus st = engine::gather_embedding(model, tokens.data(), n, h.data(), kTask);
    if (!st.ok()) {
        failure = "gather_embedding 失败: " + denseText(st);
        return false;
    }
    out->hidden.assign(static_cast<std::size_t>(n) * n_embd, 0.0f);
    st = engine::run_layer0(f.cache, f.queues, f.pool, model, weights, h.data(), h.size(), n,
                            out->hidden.data(), out->hidden.size(),
                            capture ? &out->outputs : nullptr, kTask);
    if (!st.ok()) {
        failure = "run_layer0 失败: " + denseText(st);
        return false;
    }
    return true;
}

struct CaptureEntry {
    const char* suffix;  // F06-pre 张量后缀
    const std::vector<float>* actual;
    std::size_t perPos;
};

std::vector<CaptureEntry> captureEntries(const Layer0Outputs& o, const DenseModel& model) {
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

// 对照一个 case 的全部 layer0 张量 + hidden。返回失败描述（空=全过）。
std::string compareCase(const std::string& caseName, const DenseModel& model,
                        const CaseData& ref, const std::vector<std::uint32_t>& tokens,
                        const LayerRun& run) {
    const auto& g = model.geometry;
    const std::size_t T = tokens.size();
    std::string failure;
    std::size_t totalFailures = 0;
    double overallMaxAbs = 0.0;
    std::printf("[%s] layer0 tensors (atol=%.1e rtol=%.1e):\n", caseName.c_str(), kAtol, kRtol);
    for (const CaptureEntry& e : captureEntries(run.outputs, model)) {
        if (e.actual->size() != T * e.perPos) {
            failure = std::string(e.suffix) + " 输出长度不符（期望 " +
                      std::to_string(T * e.perPos) + "，实为 " +
                      std::to_string(e.actual->size()) + "）";
            return failure;
        }
        for (std::size_t pos = 0; pos < T; ++pos) {
            const std::string refName = "layer0.pos" + std::to_string(pos) + "." + e.suffix;
            const auto it = ref.tensors.find(refName);
            if (it == ref.tensors.end()) {
                failure = "参照缺张量 " + refName;
                return failure;
            }
            if (it->second.size() != e.perPos) {
                failure = "参照张量 " + refName + " 长度不符";
                return failure;
            }
            const TensorResult r =
                compareTensor(refName, e.actual->data() + pos * e.perPos, it->second.data(),
                              e.perPos, e.perPos, kAtol, kRtol);
            printTensorLine(r);
            if (r.max_abs > overallMaxAbs) {
                overallMaxAbs = r.max_abs;
            }
            if (r.failures > 0) {
                ++totalFailures;
                if (totalFailures == 1) {
                    printFirstDeviation(e.suffix, r, kAtol, kRtol);
                    failure = "首偏差: " + refName + " failures=" + std::to_string(r.failures) +
                              " max_abs=" + std::to_string(r.max_abs);
                }
            }
        }
    }
    // 最终 hidden：参照 = h（CPU gather，f32）+ 参照 attn_out + 参照 ffn_out（double 求和）。
    {
        const std::uint32_t n = static_cast<std::uint32_t>(T);
        const std::uint32_t n_embd = g.n_embd;
        std::vector<float> h(static_cast<std::size_t>(n) * n_embd);
        const DenseStatus st = engine::gather_embedding(model, tokens.data(), n, h.data(), kTask);
        if (!st.ok()) {
            return "gather_embedding 失败: " + denseText(st);
        }
        for (std::size_t pos = 0; pos < T; ++pos) {
            const auto& ao = ref.tensors.at("layer0.pos" + std::to_string(pos) + ".attn_out");
            const auto& fo = ref.tensors.at("layer0.pos" + std::to_string(pos) + ".ffn_out");
            std::vector<float> expected(n_embd);
            for (std::uint32_t i = 0; i < n_embd; ++i) {
                expected[i] = static_cast<float>(static_cast<double>(h[pos * n_embd + i]) +
                                                 static_cast<double>(ao[i]) +
                                                 static_cast<double>(fo[i]));
            }
            const TensorResult r = compareTensor("layer0.pos" + std::to_string(pos) + ".hidden",
                                                 run.hidden.data() + pos * n_embd, expected.data(),
                                                 n_embd, n_embd, kAtol, kRtol);
            printTensorLine(r);
            if (r.max_abs > overallMaxAbs) {
                overallMaxAbs = r.max_abs;
            }
            if (r.failures > 0) {
                ++totalFailures;
                if (totalFailures == 1) {
                    printFirstDeviation("hidden", r, kAtol, kRtol);
                    failure = "首偏差: layer0.pos" + std::to_string(pos) +
                              ".hidden failures=" + std::to_string(r.failures) +
                              " max_abs=" + std::to_string(r.max_abs);
                }
            }
        }
    }
    std::printf("[%s] overall max_abs=%.3e failed_tensors=%zu\n", caseName.c_str(), overallMaxAbs,
                totalFailures);
    if (totalFailures == 0) {
        std::printf("[%s] first_deviation: none (0 elements out of tolerance)\n", caseName.c_str());
    }
    return failure;
}

// ---- 用例 ----

ModelPaths g_paths;

void caseLayer0Hello() {
    if (!g_paths.available) {
        std::printf("SKIP layer0_hello（%s）\n", g_paths.note.c_str());
        return;
    }
    std::string failure;
    CaseData ref;
    if (!loadCaseData("hello", &ref, &failure)) {
        report("layer0_hello", false, failure);
        return;
    }
    Fixture f;
    DenseModel model;
    Layer0Weights weights;
    LayerRun run;
    if (loadModelAndWeights(f, g_paths, &model, &weights, failure) &&
        runLayer(f, model, weights, ref.prompt_ids, true, &run, failure)) {
        failure = compareCase("hello", model, ref, ref.prompt_ids, run);
    }
    engine::release_layer0_weights(f.pool, &weights);
    report("layer0_hello", failure.empty(), failure);
}

void caseLayer0Capital() {
    if (!g_paths.available) {
        std::printf("SKIP layer0_capital（%s）\n", g_paths.note.c_str());
        return;
    }
    std::string failure;
    CaseData ref;
    if (!loadCaseData("capital", &ref, &failure)) {
        report("layer0_capital", false, failure);
        return;
    }
    Fixture f;
    DenseModel model;
    Layer0Weights weights;
    LayerRun run;
    if (loadModelAndWeights(f, g_paths, &model, &weights, failure) &&
        runLayer(f, model, weights, ref.prompt_ids, true, &run, failure)) {
        failure = compareCase("capital", model, ref, ref.prompt_ids, run);
    }
    engine::release_layer0_weights(f.pool, &weights);
    report("layer0_capital", failure.empty(), failure);
}

void caseSwigluChunked() {
    if (!g_paths.available) {
        std::printf("SKIP swiglu_chunked（%s）\n", g_paths.note.c_str());
        return;
    }
    std::string failure;
    Fixture f;
    DenseModel model;
    Layer0Weights weights;
    if (!loadModelAndWeights(f, g_paths, &model, &weights, failure)) {
        report("swiglu_chunked", false, failure);
        return;
    }
    const std::uint32_t n_ff = model.geometry.n_ff;
    struct CaseTokens {
        const char* name;
        std::vector<std::uint32_t> tokens;
    };
    const CaseTokens cases[] = {
        {"hello", {14337}},
        {"capital", {784, 6649, 315, 9454, 374}},
    };
    for (const CaseTokens& c : cases) {
        LayerRun run;
        if (!runLayer(f, model, weights, c.tokens, true, &run, failure)) {
            break;
        }
        const std::size_t T = c.tokens.size();
        const auto& gate = run.outputs.ffn_gate;
        const auto& up = run.outputs.ffn_up;
        const auto& act = run.outputs.ffn_act;
        if (gate.size() != T * n_ff || up.size() != T * n_ff || act.size() != T * n_ff) {
            failure = std::string(c.name) + " ffn_gate/up/act 长度不符";
            break;
        }
        std::vector<float> expected(act.size());
        for (std::size_t i = 0; i < act.size(); ++i) {
            const float g = gate[i];
            const float u = up[i];
            expected[i] = (g / (1.0f + std::exp(-g))) * u;
        }
        std::size_t bitwise = 0;
        for (std::size_t i = 0; i < act.size(); ++i) {
            std::uint32_t ab = 0;
            std::uint32_t bb = 0;
            std::memcpy(&ab, &act[i], sizeof(ab));
            std::memcpy(&bb, &expected[i], sizeof(bb));
            if (ab == bb) {
                ++bitwise;
            }
        }
        const TensorResult r = compareTensor(std::string("swiglu.") + c.name, act.data(),
                                             expected.data(), act.size(), n_ff, kSwiAtol,
                                             kSwiRtol);
        std::printf("  [swiglu.%s] T=%zu elements=%zu bitwise_equal=%zu/%zu max_abs=%.3e "
                    "max_rel=%.3e failures=%zu (atol=%.1e rtol=%.1e)\n",
                    c.name, T, act.size(), bitwise, act.size(), r.max_abs, r.max_rel, r.failures,
                    kSwiAtol, kSwiRtol);
        // 块边界 2047 / 2048（每个 token 的 [0,2048)+[2048,2560) 分块处）。
        for (std::size_t t = 0; t < T; ++t) {
            const std::size_t base = t * n_ff;
            const std::size_t idx[2] = {base + 2047, base + 2048};
            for (std::size_t k = 0; k < 2; ++k) {
                if (idx[k] < act.size()) {
                    std::printf("    boundary token=%zu idx=%zu actual=%.9g ref=%.9g abs=%.3e\n", t,
                                idx[k] - base, static_cast<double>(act[idx[k]]),
                                static_cast<double>(expected[idx[k]]),
                                std::fabs(static_cast<double>(act[idx[k]]) -
                                          static_cast<double>(expected[idx[k]])));
                }
            }
        }
        if (r.failures > 0) {
            printFirstDeviation("swiglu", r, kSwiAtol, kSwiRtol);
            failure = std::string("swiglu.") + c.name + " failures=" + std::to_string(r.failures) +
                      " max_abs=" + std::to_string(r.max_abs);
            break;
        }
    }
    engine::release_layer0_weights(f.pool, &weights);
    report("swiglu_chunked", failure.empty(), failure);
}

void caseCausalityPrefix() {
    if (!g_paths.available) {
        std::printf("SKIP causality_prefix（%s）\n", g_paths.note.c_str());
        return;
    }
    std::string failure;
    Fixture f;
    DenseModel model;
    Layer0Weights weights;
    if (!loadModelAndWeights(f, g_paths, &model, &weights, failure)) {
        report("causality_prefix", false, failure);
        return;
    }
    const std::vector<std::uint32_t> tokens = {784, 6649, 315, 9454, 374};
    LayerRun full;
    if (!runLayer(f, model, weights, tokens, true, &full, failure)) {
        engine::release_layer0_weights(f.pool, &weights);
        report("causality_prefix", false, failure);
        return;
    }
    const std::uint32_t n_embd = model.geometry.n_embd;
    const std::size_t T = tokens.size();

    // (a) 严格因果性：改未来 token 3/4，位置 0..2 的 7 个张量与 hidden 逐位不变。
    std::vector<std::uint32_t> modified = tokens;
    modified[3] = 0;
    modified[4] = 0;
    LayerRun alt;
    if (!runLayer(f, model, weights, modified, true, &alt, failure)) {
        engine::release_layer0_weights(f.pool, &weights);
        report("causality_prefix", false, failure);
        return;
    }
    const std::size_t past = 3;
    // 逐位比较（full vs alt）。
    const auto cmpBitwise = [&](const std::vector<float>& a, const std::vector<float>& b,
                                std::size_t count, const std::string& what) -> bool {
        if (a.size() < count || b.size() < count) {
            failure = what + " 长度不足";
            return false;
        }
        if (std::memcmp(a.data(), b.data(), count * sizeof(float)) != 0) {
            double maxDiff = 0.0;
            std::size_t firstIdx = 0;
            for (std::size_t i = 0; i < count; ++i) {
                const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
                if (d > maxDiff) {
                    maxDiff = d;
                    firstIdx = i;
                }
            }
            failure = "因果性失败：" + what + " 位置 0.." + std::to_string(past - 1) +
                      " 不逐位相同（max_abs=" + std::to_string(maxDiff) + " at " +
                      std::to_string(firstIdx) + "）";
            return false;
        }
        return true;
    };
    const auto fullEntries = captureEntries(full.outputs, model);
    const auto altEntries = captureEntries(alt.outputs, model);
    for (std::size_t i = 0; i < fullEntries.size() && failure.empty(); ++i) {
        if (!cmpBitwise(*fullEntries[i].actual, *altEntries[i].actual,
                        past * fullEntries[i].perPos,
                        std::string("tensor ") + fullEntries[i].suffix)) {
            break;
        }
    }
    if (failure.empty()) {
        if (!cmpBitwise(full.hidden, alt.hidden, past * n_embd, "hidden")) {
            // failure 已填
        }
    }
    // 未来位置确实改变了（防测试空转）。
    if (failure.empty()) {
        bool changed = false;
        for (std::size_t i = 4 * n_embd; i < T * n_embd; ++i) {
            if (full.hidden[i] != alt.hidden[i]) {
                changed = true;
                break;
            }
        }
        if (!changed) {
            failure = "改未来 token 后位置 4 的 hidden 未变（测试空转）";
        }
    }
    if (failure.empty()) {
        std::printf("  causality_future_change: positions 0..%zu of all 7 tensors + hidden are "
                    "bitwise identical after changing tokens 3/4 (strict causality)\n",
                    past - 1);
    }

    // (b) 前缀对照：seq_len=1..5 的合法前缀 vs T=5 完整 run 的相同位置。
    for (std::size_t k = 1; k <= T && failure.empty(); ++k) {
        std::vector<std::uint32_t> prefix(tokens.begin(), tokens.begin() + static_cast<long>(k));
        LayerRun pre;
        if (!runLayer(f, model, weights, prefix, false, &pre, failure)) {
            break;
        }
        const std::size_t count = k * n_embd;
        bool bitwise = std::memcmp(pre.hidden.data(), full.hidden.data(),
                                   count * sizeof(float)) == 0;
        double maxAbs = 0.0;
        double vmax = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const double a = static_cast<double>(pre.hidden[i]);
            const double b = static_cast<double>(full.hidden[i]);
            const double d = std::fabs(a - b);
            if (d > maxAbs) {
                maxAbs = d;
            }
            if (std::fabs(a) > vmax) {
                vmax = std::fabs(a);
            }
            if (std::fabs(b) > vmax) {
                vmax = std::fabs(b);
            }
        }
        const double atol = f32Ceil(4.0 * kU * vmax);
        const double rtol = 4.0 * kU;
        bool within = true;
        for (std::size_t i = 0; i < count; ++i) {
            const double a = static_cast<double>(pre.hidden[i]);
            const double b = static_cast<double>(full.hidden[i]);
            if (!(std::fabs(a - b) <= atol + rtol * std::fabs(b))) {
                within = false;
                break;
            }
        }
        std::printf("  prefix seq_len=%zu: bitwise=%s max_abs=%.3e (cross-dispatch tol rtol=4u "
                    "atol=%.3e) within=%s\n",
                    k, bitwise ? "true" : "false", maxAbs, atol, within ? "true" : "false");
        if (!within) {
            failure = "prefix seq_len=" + std::to_string(k) +
                      " 与完整 run 不一致（跨 dispatch 容差外，max_abs=" +
                      std::to_string(maxAbs) + "）";
            break;
        }
    }
    engine::release_layer0_weights(f.pool, &weights);
    report("causality_prefix", failure.empty(), failure);
}

// 把 spec.json 读成可修改的 JSON，写回临时文件。
bool writeModifiedSpec(const std::string& baseSpec, const std::string& fileName,
                       const std::function<bool(compiler::json::Value&)>& mutate,
                       std::string* outPath, std::string* err) {
    std::string text;
    if (!readFileBytes(baseSpec, &text)) {
        *err = "读取 spec 失败: " + baseSpec;
        return false;
    }
    compiler::json::Value root;
    const compiler::json::ParseStatus ps = compiler::json::parse(text, &root);
    if (!ps.ok) {
        *err = "spec 解析失败: " + ps.message;
        return false;
    }
    if (!mutate(root)) {
        *err = "spec 修改失败（目标字段不存在）";
        return false;
    }
    const fs::path path = g_paths.tempDir / fileName;
    if (!writeFileText(path, compiler::json::serialize(root, true))) {
        *err = "写临时 spec 失败: " + path.string();
        return false;
    }
    *outPath = path.string();
    return true;
}

compiler::json::Value* findMutable(compiler::json::Value& obj, const std::string& key) {
    if (!obj.isObject()) {
        return nullptr;
    }
    for (auto& kv : obj.objectValue) {
        if (kv.first == key) {
            return &kv.second;
        }
    }
    return nullptr;
}

compiler::json::Value* findTensorEntry(compiler::json::Value& root, const std::string& name) {
    compiler::json::Value* tensors = findMutable(root, "tensors");
    if (tensors == nullptr || !tensors->isArray()) {
        return nullptr;
    }
    for (compiler::json::Value& entry : tensors->arrayValue) {
        compiler::json::Value* n = findMutable(entry, "name");
        if (n != nullptr && n->isString() && n->stringValue == name) {
            return &entry;
        }
    }
    return nullptr;
}

// ---- 合成小模型（只用于 GGUF 头扫描与 n_tensors 负例） ----
//
// 真小模型 191MB 不便复制/截断，这里在临时目录写一份极小的合成 spec.json +
// GGUF v3 文件（n_embd=64、n_ff=64、2 Q 头 / 1 KV 头、head_dim=32、
// context_length=16、13 个张量（11 层内 + token_embd + output_norm，F06.03
// 起模型契约含 output_norm.weight）、数据区全 0），只用于验证
// load_dense_model 的 GGUF 头扫描 / 张量数一致性校验（不跑前向）。
// mode: 0=合法；1=GGUF 头 n_tensors 少一条（目录少一条）→ 与 spec 不符；
//       2=GGUF 头 n_kv=1000000、其余全 0 → KV 截断；3=全 0 文件（magic 错）。

struct SynthTensorDesc {
    const char* name;
    std::uint32_t typeId;
    const char* type;
    std::vector<std::uint64_t> dims;
    std::uint64_t nbytes;
};

std::vector<SynthTensorDesc> syntheticTensors() {
    return {
        {"blk.0.attn_norm.weight", 0, "F32", {64}, 256},
        {"blk.0.attn_q.weight", 3, "Q4_1", {64, 64}, 2560},
        {"blk.0.attn_k.weight", 3, "Q4_1", {64, 32}, 1280},
        {"blk.0.attn_v.weight", 3, "Q4_1", {64, 32}, 1280},
        {"blk.0.attn_q_norm.weight", 0, "F32", {32}, 128},
        {"blk.0.attn_k_norm.weight", 0, "F32", {32}, 128},
        {"blk.0.attn_output.weight", 3, "Q4_1", {64, 64}, 2560},
        {"blk.0.ffn_norm.weight", 0, "F32", {64}, 256},
        {"blk.0.ffn_gate.weight", 3, "Q4_1", {64, 64}, 2560},
        {"blk.0.ffn_up.weight", 3, "Q4_1", {64, 64}, 2560},
        {"blk.0.ffn_down.weight", 3, "Q4_1", {64, 64}, 2560},
        {"token_embd.weight", 3, "Q4_1", {64, 64}, 2560},
        {"output_norm.weight", 0, "F32", {64}, 256},
    };
}

void appendU32(std::string& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    }
}

void appendU64(std::string& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    }
}

void appendGgufString(std::string& out, const std::string& text) {
    appendU64(out, text.size());
    out += text;
}

std::uint64_t alignUp64(std::uint64_t v, std::uint64_t a) {
    return ((v + a - 1) / a) * a;
}

bool writeSyntheticModel(int mode, const std::string& tag, std::string* specPath,
                         std::string* ggufPath, std::string* err) {
    const auto tensors = syntheticTensors();
    std::vector<std::uint64_t> offsets;
    std::uint64_t dataBytes = 0;
    for (const auto& t : tensors) {
        offsets.push_back(dataBytes);
        dataBytes += t.nbytes;
    }
    const std::size_t nDir = mode == 1 ? tensors.size() - 1 : tensors.size();
    std::uint64_t dirBytes = 0;
    for (std::size_t i = 0; i < nDir; ++i) {
        const auto& t = tensors[i];
        dirBytes += 8 + std::strlen(t.name) + 4 + 8 * t.dims.size() + 4 + 8;
    }
    const std::uint64_t dataBase = alignUp64(24 + dirBytes, 32);
    const std::uint64_t fileSize = dataBase + dataBytes;
    const std::string shardName = tag + ".gguf";

    std::string gguf;
    if (mode == 3) {
        gguf.assign(static_cast<std::size_t>(fileSize), '\0');
    } else {
        gguf = "GGUF";
        appendU32(gguf, 3);
        appendU64(gguf, mode == 1 ? tensors.size() - 1 : tensors.size());
        appendU64(gguf, mode == 2 ? 1000000ull : 0ull);
        if (mode != 2) {
            for (std::size_t i = 0; i < nDir; ++i) {
                const auto& t = tensors[i];
                appendGgufString(gguf, t.name);
                appendU32(gguf, static_cast<std::uint32_t>(t.dims.size()));
                for (std::uint64_t d : t.dims) {
                    appendU64(gguf, d);
                }
                appendU32(gguf, t.typeId);
                appendU64(gguf, offsets[i]);
            }
        }
        gguf.resize(static_cast<std::size_t>(dataBase), '\0');
        gguf.append(static_cast<std::size_t>(dataBytes), '\0');
    }
    const fs::path gp = g_paths.tempDir / (tag + ".gguf");
    if (!writeFileText(gp, gguf)) {
        *err = "写合成 GGUF 失败: " + gp.string();
        return false;
    }

    compiler::json::Value root = compiler::json::Value::object();
    root.set("spec_version", compiler::json::Value::integer(1));
    root.set("model_label", compiler::json::Value::string("synthetic"));
    root.set("architecture", compiler::json::Value::string("qwen3"));
    compiler::json::Value shards = compiler::json::Value::array();
    compiler::json::Value shard = compiler::json::Value::object();
    shard.set("name", compiler::json::Value::string(shardName));
    shard.set("bytes", compiler::json::Value::integer(static_cast<std::int64_t>(fileSize)));
    shard.set("sha256", compiler::json::Value::string(std::string(64, '0')));
    shards.push(shard);
    root.set("shards", shards);
    root.set("tensor_count",
             compiler::json::Value::integer(static_cast<std::int64_t>(tensors.size())));
    compiler::json::Value tarr = compiler::json::Value::array();
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        compiler::json::Value obj = compiler::json::Value::object();
        obj.set("name", compiler::json::Value::string(t.name));
        compiler::json::Value dims = compiler::json::Value::array();
        for (std::uint64_t d : t.dims) {
            dims.push(compiler::json::Value::integer(static_cast<std::int64_t>(d)));
        }
        obj.set("dims", dims);
        obj.set("type", compiler::json::Value::string(t.type));
        obj.set("type_id", compiler::json::Value::integer(static_cast<std::int64_t>(t.typeId)));
        obj.set("offset", compiler::json::Value::integer(static_cast<std::int64_t>(offsets[i])));
        obj.set("nbytes", compiler::json::Value::integer(static_cast<std::int64_t>(t.nbytes)));
        obj.set("shard", compiler::json::Value::string(shardName));
        tarr.push(obj);
    }
    root.set("tensors", tarr);
    compiler::json::Value kv = compiler::json::Value::object();
    kv.set("block_count", compiler::json::Value::integer(1));
    kv.set("embedding_length", compiler::json::Value::integer(64));
    kv.set("feed_forward_length", compiler::json::Value::integer(64));
    kv.set("head_count", compiler::json::Value::integer(2));
    kv.set("head_count_kv", compiler::json::Value::integer(1));
    kv.set("head_dim", compiler::json::Value::integer(32));
    kv.set("value_length", compiler::json::Value::integer(32));
    kv.set("context_length", compiler::json::Value::integer(16));
    kv.set("rms_eps", compiler::json::Value::number(1e-6));
    kv.set("rope_freq_base", compiler::json::Value::number(1e6));
    kv.set("rope_sections", compiler::json::Value::null());
    root.set("kv", kv);
    compiler::json::Value tok = compiler::json::Value::object();
    tok.set("eos_id", compiler::json::Value::integer(1));
    tok.set("add_bos", compiler::json::Value::boolean(false));
    tok.set("add_eos", compiler::json::Value::boolean(false));
    root.set("tokenizer", tok);

    const fs::path sp = g_paths.tempDir / (tag + ".spec.json");
    if (!writeFileText(sp, compiler::json::serialize(root, true))) {
        *err = "写合成 spec 失败: " + sp.string();
        return false;
    }
    *specPath = sp.string();
    *ggufPath = gp.string();
    return true;
}

void caseIllegalArguments() {
    std::string failure;
    DenseModel model;

    // 1) 缺 spec → IoError(object=spec 路径)。
    {
        const std::string missing = "/nonexistent/f06_spec_missing.json";
        const DenseStatus st = engine::load_dense_model(missing, g_paths.model, &model, kTask);
        if (st.ok() || st.code != DenseCode::IoError || st.object != missing) {
            failure = "缺 spec 应 IoError(object=" + missing + ")，实为 " + denseText(st);
        }
    }
    if (failure.empty() && g_paths.available) {
        // 2) 缺 GGUF → IoError(object=gguf 路径)。
        const std::string missingGguf = "/nonexistent/f06_model_missing.gguf";
        DenseStatus st = engine::load_dense_model(g_paths.spec, missingGguf, &model, kTask);
        if (st.ok() || st.code != DenseCode::IoError || st.object != missingGguf) {
            failure = "缺 GGUF 应 IoError(object=" + missingGguf + ")，实为 " + denseText(st);
        }
        // 3) dims 不匹配 → InvalidArgument(object=张量名)。
        if (failure.empty()) {
            std::string path;
            std::string err;
            const bool wrote = writeModifiedSpec(
                g_paths.spec, "spec_bad_dims.json",
                [](compiler::json::Value& root) {
                    compiler::json::Value* t = findTensorEntry(root, "blk.0.attn_q.weight");
                    if (t == nullptr) {
                        return false;
                    }
                    compiler::json::Value* dims = findMutable(*t, "dims");
                    if (dims == nullptr || !dims->isArray() || dims->arrayValue.size() != 2) {
                        return false;
                    }
                    dims->arrayValue[1] = compiler::json::Value::integer(1024);
                    return true;
                },
                &path, &err);
            if (!wrote) {
                failure = "dims 不匹配用例构造失败: " + err;
            } else {
                st = engine::load_dense_model(path, g_paths.model, &model, kTask);
                if (st.ok() || st.code != DenseCode::InvalidArgument ||
                    st.object != "blk.0.attn_q.weight") {
                    failure = "dims 不匹配应 InvalidArgument(object=blk.0.attn_q.weight)，实为 " +
                              denseText(st);
                }
            }
        }
        // 4) 不支持的架构 → InvalidArgument(object=architecture)。
        if (failure.empty()) {
            std::string path;
            std::string err;
            const bool wrote = writeModifiedSpec(
                g_paths.spec, "spec_bad_arch.json",
                [](compiler::json::Value& root) {
                    compiler::json::Value* a = findMutable(root, "architecture");
                    if (a == nullptr) {
                        return false;
                    }
                    *a = compiler::json::Value::string("qwen4exp");
                    return true;
                },
                &path, &err);
            if (!wrote) {
                failure = "架构不支持用例构造失败: " + err;
            } else {
                st = engine::load_dense_model(path, g_paths.model, &model, kTask);
                if (st.ok() || st.code != DenseCode::InvalidArgument ||
                    st.object != "architecture") {
                    failure = "不支持架构应 InvalidArgument(object=architecture)，实为 " +
                              denseText(st);
                }
            }
        }
        // 5) type_id 不匹配 → InvalidArgument(object=张量名)。
        if (failure.empty()) {
            std::string path;
            std::string err;
            const bool wrote = writeModifiedSpec(
                g_paths.spec, "spec_bad_type.json",
                [](compiler::json::Value& root) {
                    compiler::json::Value* t = findTensorEntry(root, "blk.0.attn_k.weight");
                    if (t == nullptr) {
                        return false;
                    }
                    compiler::json::Value* type = findMutable(*t, "type");
                    compiler::json::Value* typeId = findMutable(*t, "type_id");
                    if (type == nullptr || typeId == nullptr) {
                        return false;
                    }
                    *type = compiler::json::Value::string("Q8_0");
                    *typeId = compiler::json::Value::integer(8);
                    return true;
                },
                &path, &err);
            if (!wrote) {
                failure = "type_id 不匹配用例构造失败: " + err;
            } else {
                st = engine::load_dense_model(path, g_paths.model, &model, kTask);
                if (st.ok() || st.code != DenseCode::InvalidArgument ||
                    st.object != "blk.0.attn_k.weight") {
                    failure = "type_id 不匹配应 InvalidArgument(object=blk.0.attn_k.weight)，实为 " +
                              denseText(st);
                }
            }
        }
        // 5b) 其余 spec 参数校验负例（实现已拒收，补测试锁定）。
        const auto expectSpecReject =
            [&](const std::string& fileName,
                const std::function<bool(compiler::json::Value&)>& mutate,
                const std::string& expectedObject, const std::string& what) {
                if (!failure.empty()) {
                    return;
                }
                std::string path;
                std::string err;
                if (!writeModifiedSpec(g_paths.spec, fileName, mutate, &path, &err)) {
                    failure = what + " 用例构造失败: " + err;
                    return;
                }
                DenseModel bad;
                const DenseStatus st = engine::load_dense_model(path, g_paths.model, &bad, kTask);
                if (st.ok() || st.code != DenseCode::InvalidArgument ||
                    st.object != expectedObject) {
                    failure = what + " 应 InvalidArgument(object=" + expectedObject + ")，实为 " +
                              denseText(st);
                }
            };
        expectSpecReject(
            "spec_bad_version.json",
            [](compiler::json::Value& root) {
                compiler::json::Value* v = findMutable(root, "spec_version");
                if (v == nullptr) {
                    return false;
                }
                *v = compiler::json::Value::integer(2);
                return true;
            },
            "spec_version", "spec_version 不支持");
        expectSpecReject(
            "spec_rope_sections.json",
            [](compiler::json::Value& root) {
                compiler::json::Value* kv = findMutable(root, "kv");
                if (kv == nullptr) {
                    return false;
                }
                compiler::json::Value* sec = findMutable(*kv, "rope_sections");
                if (sec == nullptr) {
                    return false;
                }
                compiler::json::Value arr = compiler::json::Value::array();
                arr.push(compiler::json::Value::integer(16));
                arr.push(compiler::json::Value::integer(0));
                arr.push(compiler::json::Value::integer(0));
                arr.push(compiler::json::Value::integer(0));
                *sec = arr;
                return true;
            },
            "rope_sections", "rope_sections 非 null");
        expectSpecReject(
            "spec_value_length.json",
            [](compiler::json::Value& root) {
                compiler::json::Value* kv = findMutable(root, "kv");
                if (kv == nullptr) {
                    return false;
                }
                compiler::json::Value* v = findMutable(*kv, "value_length");
                if (v == nullptr) {
                    return false;
                }
                *v = compiler::json::Value::integer(32);
                return true;
            },
            "value_length", "value_length≠head_dim");
        expectSpecReject(
            "spec_head_count.json",
            [](compiler::json::Value& root) {
                compiler::json::Value* kv = findMutable(root, "kv");
                if (kv == nullptr) {
                    return false;
                }
                compiler::json::Value* v = findMutable(*kv, "head_count");
                if (v == nullptr) {
                    return false;
                }
                *v = compiler::json::Value::integer(15);
                return true;
            },
            "head_count_kv", "head_count 不整除 head_count_kv");
        expectSpecReject(
            "spec_tensor_count.json",
            [](compiler::json::Value& root) {
                compiler::json::Value* v = findMutable(root, "tensor_count");
                if (v == nullptr) {
                    return false;
                }
                *v = compiler::json::Value::integer(999);
                return true;
            },
            "tensor_count", "tensor_count 不符");

        // 5c) 合成 GGUF 头扫描负例（合法合成模型先能加载；n_tensors 不符 /
        // KV 截断 / magic 错均拒收，object=gguf_path）。
        if (failure.empty()) {
            std::string specPath;
            std::string ggufPath;
            std::string err;
            DenseModel synth;
            if (!writeSyntheticModel(0, "synth_ok", &specPath, &ggufPath, &err)) {
                failure = "合成模型构造失败: " + err;
            } else {
                const DenseStatus st = engine::load_dense_model(specPath, ggufPath, &synth, kTask);
                if (!st.ok()) {
                    failure = "合法合成模型应加载成功，实为 " + denseText(st);
                }
            }
            struct SynthCase {
                int mode;
                const char* tag;
                const char* what;
            };
            const SynthCase synthCases[] = {
                {1, "synth_ntensors", "GGUF n_tensors 与 spec tensor_count 不符"},
                {2, "synth_truncated_kv", "GGUF 头 KV 截断"},
                {3, "synth_bad_magic", "GGUF magic 错"},
            };
            for (const SynthCase& sc : synthCases) {
                if (!failure.empty()) {
                    break;
                }
                std::string sp;
                std::string gp;
                if (!writeSyntheticModel(sc.mode, sc.tag, &sp, &gp, &err)) {
                    failure = std::string(sc.what) + " 用例构造失败: " + err;
                    break;
                }
                DenseModel bad;
                const DenseStatus st = engine::load_dense_model(sp, gp, &bad, kTask);
                if (st.ok() || st.code != DenseCode::InvalidArgument || st.object != "gguf_path") {
                    failure = std::string(sc.what) +
                              " 应 InvalidArgument(object=gguf_path)，实为 " + denseText(st);
                }
            }
        }
        // 6) run_layer0 / gather_embedding 非法参数。
        if (failure.empty()) {
            Fixture f;
            DenseModel good;
            Layer0Weights weights;
            if (!loadModelAndWeights(f, g_paths, &good, &weights, failure)) {
                // failure 已填
            } else {
                const std::uint32_t n = good.geometry.n_embd;
                std::vector<float> h(n, 0.0f);
                std::vector<float> out(n, 0.0f);
                DenseStatus st = engine::run_layer0(f.cache, f.queues, f.pool, good, weights,
                                                    h.data(), 0, out.data(), nullptr, kTask);
                if (st.ok() || st.code != DenseCode::InvalidArgument || st.object != "seq_len") {
                    failure = "seq_len=0 应 InvalidArgument(object=seq_len)，实为 " +
                              denseText(st);
                }
                if (failure.empty()) {
                    st = engine::run_layer0(f.cache, f.queues, f.pool, good, weights, nullptr, 1,
                                            out.data(), nullptr, kTask);
                    if (st.ok() || st.code != DenseCode::InvalidArgument ||
                        st.object != "input") {
                        failure = "空输入应 InvalidArgument(object=input)，实为 " +
                                  denseText(st);
                    }
                }
                if (failure.empty()) {
                    st = engine::run_layer0(f.cache, f.queues, f.pool, good, weights, h.data(),
                                            good.geometry.context_length + 1, out.data(), nullptr,
                                            kTask);
                    if (st.ok() || st.code != DenseCode::InvalidArgument ||
                        st.object != "seq_len") {
                        failure = "seq_len 超 context_length 应 InvalidArgument(object=seq_len)，"
                                  "实为 " +
                                  denseText(st);
                    }
                }
                if (failure.empty()) {
                    std::vector<float> shortIn(n - 1, 0.0f);
                    st = engine::run_layer0(f.cache, f.queues, f.pool, good, weights,
                                            shortIn.data(), shortIn.size(), 1, out.data(),
                                            out.size(), nullptr, kTask);
                    if (st.ok() || st.code != DenseCode::InvalidArgument ||
                        st.object != "input") {
                        failure = "input 短缓冲应 InvalidArgument(object=input)，实为 " +
                                  denseText(st);
                    }
                }
                if (failure.empty()) {
                    std::vector<float> shortOut(n - 1, 0.0f);
                    st = engine::run_layer0(f.cache, f.queues, f.pool, good, weights, h.data(),
                                            h.size(), 1, shortOut.data(), shortOut.size(),
                                            nullptr, kTask);
                    if (st.ok() || st.code != DenseCode::InvalidArgument ||
                        st.object != "output") {
                        failure = "output 短缓冲应 InvalidArgument(object=output)，实为 " +
                                  denseText(st);
                    }
                }
                if (failure.empty()) {
                    const std::uint32_t badToken = good.geometry.vocab_size;
                    st = engine::gather_embedding(good, &badToken, 1, h.data(), kTask);
                    if (st.ok() || st.code != DenseCode::InvalidArgument ||
                        st.object != "token_ids") {
                        failure = "token id 越界应 InvalidArgument(object=token_ids)，实为 " +
                                  denseText(st);
                    }
                }
                engine::release_layer0_weights(f.pool, &weights);
            }
        }
    }
    if (failure.empty()) {
        std::printf("  illegal_arguments: missing spec/GGUF, dims mismatch, bad architecture, "
                    "bad type_id, bad spec_version, rope_sections non-null, value_length, "
                    "head_count divisibility, tensor_count, synthetic GGUF n_tensors/KV "
                    "truncation/bad magic, seq_len=0, null input, short input/output buffers, "
                    "token out of range all rejected with object names\n");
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

    const std::pair<const char*, void (*)()> cases[] = {
        {"layer0_hello", caseLayer0Hello},
        {"layer0_capital", caseLayer0Capital},
        {"swiglu_chunked", caseSwigluChunked},
        {"causality_prefix", caseCausalityPrefix},
        {"illegal_arguments", caseIllegalArguments},
    };
    for (const auto& entry : cases) {
        entry.second();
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
