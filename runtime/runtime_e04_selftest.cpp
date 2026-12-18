// E04 自测主体（实现卡 E04.01：产品入口骨架 + rmsnorm + l2norm，共 34 条用例）。
//
// 权威设计：docs/engine/design/E-kernels.md（v3.1）。本文件只测 E04.01 的两个
// 内核：rt::rmsnorm 与 rt::l2norm（设计 §1.1 / §1.2 的数学定义与 eps 位置、
// §3 调度几何、§4 参照与容差、§5 提交期拒收、§6.5 入口签名与收尾、§7 测试
// 结构）。E04.02（silu / swiglu / residual / rope）在同一文件里追加用例，
// 仍是一个可执行文件、一个 ctest 登记。
//
// 用例清单（34 条）：
//   数值（20，走产品入口 + 期望文件对照）
//     rmsnorm_2048 / rmsnorm_896 / rmsnorm_100 / rmsnorm_2049 / rmsnorm_1
//     rmsnorm_bigmag / rmsnorm_smallmag / rmsnorm_zeros / rmsnorm_w_one
//     rmsnorm_w_big / rmsnorm_nan
//     l2norm_2048 / l2norm_896 / l2norm_100 / l2norm_2049 / l2norm_1
//     l2norm_bigmag / l2norm_smallmag / l2norm_zeros / l2norm_nan
//   非法（10，提交前拒收）
//     rmsnorm_n0 / rmsnorm_n2050 / rmsnorm_alias / rmsnorm_eps0 / rmsnorm_epsnan
//     l2norm_n0 / l2norm_n2050 / l2norm_alias / l2norm_eps0 / l2norm_epsnan
//   缓存与重复（4）
//     rmsnorm_cache_hit / l2norm_cache_hit / rmsnorm_repeat / l2norm_repeat
//
// 判定口径（设计 §4.3 / §5.2）：
//   - 数值：|double(actual) − expected| ≤ atol + rtol·|expected|；两边都是
//     NaN 算相等；+0 / −0 不区分。容差写死在期望文件里，自测不重算。
//   - 非法：返回 InvalidArgument、stage=="queue"、object==0；缓冲池在途计数
//     为 0；PipelineCache 的 compileCount / hitCount 不变（证明没碰 GPU）。
//   - 缓存：第一次调用 compileCount==1 / hitCount==0；第二次同键
//     hitCount==1、compileCount 不变。
//   - 重复：同输入两次提交，输出逐元素按位严格相等。
//
// 退出码 0/2/4/5（设计 §7）：0 = 全过；2 = 用法错误（缺期望目录 / 未知用例名）；
// 4 = 有失败；5 = 无用例。退出码取自 src/exit_codes.h（不改该文件）。
//
// GPU 用例须真实后端（设计 §7 / verification.md）：本文件打印设备名与
// deviceKey，不做 CPU 回退。
//
// 参照独立性（设计 §4.1）：输入、期望值、容差全部来自期望文件，由
// tests/runtime/e04/gen_e04_expectations.py 用仓库的 Python 标量模块
// （gguf/scalar/rmsnorm.py、gguf/scalar/l2norm.py）现算。自测不生成输入、
// 不重算参照、不重算容差。
#include "e04_test_support.hpp"
#include "kernels.hpp"
#include "pipeline.hpp"
#include "queue.hpp"
#include "runtime.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "exit_codes.h"

namespace {

using rt::Access;
using rt::BufferDesc;
using rt::BufferId;
using rt::Bytes;
using rt::Device;
using rt::Status;

constexpr const char* kTask = "e04.selftest";

// 一个用例一份全新运行时：自己的 Device / BufferPool / QueueSet /
// PipelineCache（卡要求：每条用例用全新夹具）。声明顺序不得调整，析构按
// 逆序进行（cache → queues → pool → device）。
struct Fixture {
    Device device;
    rt::BufferPool pool;
    rt::QueueSet queues;
    rt::PipelineCache cache;
    rt::QueueId queue = 0;

    Fixture() : device(), pool(device), queues(device, pool), cache(device) {
        queue = queues.createQueue(kTask);
    }
};

std::string statusText(const Status& status) {
    return "code=" + std::to_string(static_cast<int>(status.code)) + " stage='" + status.stage +
           "' object=" + std::to_string(status.object);
}

bool allocFloats(rt::BufferPool& pool, std::size_t count, BufferId& id, float*& pointer,
                  std::string& failure) {
    BufferDesc desc;
    desc.bytes = static_cast<Bytes>(count * sizeof(float));
    desc.access = Access::ReadWrite;
    void* cpu = nullptr;
    Bytes bytes = 0;
    const Status status = pool.allocate(desc, id, cpu, bytes, kTask);
    if (status.code != Status::Code::Ok) {
        failure = "allocate failed: " + statusText(status);
        return false;
    }
    pointer = static_cast<float*>(cpu);
    return true;
}

// 数值用例：装输入 → 调产品入口 → 与期望文件逐元素对照。
bool runNumericCase(const std::string& directory, const std::string& name, std::string& failure) {
    e04test::Expectation expected;
    std::string error;
    if (!e04test::loadExpectation(directory, name, expected, error)) {
        failure = error;
        return false;
    }
    if (expected.kernel != "rmsnorm" && expected.kernel != "l2norm") {
        failure = "unknown kernel in expectation file: " + expected.kernel;
        return false;
    }

    Fixture fixture;
    std::vector<BufferId> inputIds;
    std::vector<float*> inputPointers;
    for (std::size_t i = 0; i < expected.inputs.size(); ++i) {
        BufferId id = 0;
        float* pointer = nullptr;
        if (!allocFloats(fixture.pool, expected.n, id, pointer, failure)) return false;
        e04test::copyInput(pointer, expected.inputs[i]);
        inputIds.push_back(id);
        inputPointers.push_back(pointer);
    }

    BufferId outputId = 0;
    float* output = nullptr;
    if (!allocFloats(fixture.pool, expected.n, outputId, output, failure)) return false;
    // 先填哨兵值：核若没写满输出缓冲，比对会立刻发现。
    for (std::uint32_t i = 0; i < expected.n; ++i) output[i] = -12345.0f;

    const float eps = static_cast<float>(expected.eps);
    Status status;
    if (expected.kernel == "rmsnorm") {
        if (inputIds.size() != 2 || expected.input_names[0] != "x" ||
            expected.input_names[1] != "w") {
            failure = "rmsnorm expectation must have input x then input w";
            return false;
        }
        status = rt::rmsnorm(fixture.cache, fixture.queues, inputIds[0], outputId, inputIds[1],
                              expected.n, eps, kTask);
    } else {
        if (inputIds.size() != 1 || expected.input_names[0] != "x") {
            failure = "l2norm expectation must have exactly one input x";
            return false;
        }
        status = rt::l2norm(fixture.cache, fixture.queues, inputIds[0], outputId, expected.n, eps,
                            kTask);
    }
    if (status.code != Status::Code::Ok) {
        failure = "kernel entry returned non-Ok: " + statusText(status);
        return false;
    }
    if (!e04test::compareBuffers(output, expected.expected, expected.atol, expected.rtol,
                                 error)) {
        failure = error;
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a completed batch";
        return false;
    }

    fixture.pool.release(outputId, kTask);
    for (BufferId id : inputIds) fixture.pool.release(id, kTask);
    return true;
}

// 非法用例的共同判定（设计 §5.2）。
bool checkRejected(const Fixture& fixture, std::uint64_t compileBefore, std::uint64_t hitBefore,
                   const Status& status, std::string& failure) {
    if (status.code != Status::Code::InvalidArgument) {
        failure = "expected InvalidArgument, got " + statusText(status);
        return false;
    }
    if (status.stage != "queue") {
        failure = "expected stage=queue, got " + statusText(status);
        return false;
    }
    if (status.object != 0) {
        failure = "expected object=0, got " + statusText(status);
        return false;
    }
    if (fixture.cache.compileCount() != compileBefore ||
        fixture.cache.hitCount() != hitBefore) {
        failure = "cache counters changed (compile " +
                  std::to_string(fixture.cache.compileCount()) + " vs " +
                  std::to_string(compileBefore) + ", hit " +
                  std::to_string(fixture.cache.hitCount()) + " vs " +
                  std::to_string(hitBefore) + ")";
        return false;
    }
    if (fixture.pool.stats().inFlightCount != 0) {
        failure = "pool in-flight count is not zero after a rejected call";
        return false;
    }
    return true;
}

// 非法用例的公共准备：借三个互不相同的块（x / y / w）。
struct RejectSetup {
    Fixture fixture;
    BufferId x = 0;
    BufferId y = 0;
    BufferId w = 0;

    bool prepare(std::string& failure) {
        float* pointer = nullptr;
        if (!allocFloats(fixture.pool, 16, x, pointer, failure)) return false;
        if (!allocFloats(fixture.pool, 16, y, pointer, failure)) return false;
        if (!allocFloats(fixture.pool, 16, w, pointer, failure)) return false;
        return true;
    }
};

bool caseRmsnormN0(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::rmsnorm(setup.fixture.cache, setup.fixture.queues, setup.x,
                                       setup.y, setup.w, 0, 1e-6f, kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

bool caseRmsnormN2050(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::rmsnorm(setup.fixture.cache, setup.fixture.queues, setup.x,
                                       setup.y, setup.w, 2050, 1e-6f, kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

bool caseRmsnormAlias(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    // 三种两两相同都要被拒（设计 §5.2 K5）。
    const Status xy = rt::rmsnorm(setup.fixture.cache, setup.fixture.queues, setup.x, setup.x,
                                   setup.w, 16, 1e-6f, kTask);
    if (!checkRejected(setup.fixture, compileBefore, hitBefore, xy, failure)) return false;
    const Status xw = rt::rmsnorm(setup.fixture.cache, setup.fixture.queues, setup.x, setup.y,
                                   setup.x, 16, 1e-6f, kTask);
    if (!checkRejected(setup.fixture, compileBefore, hitBefore, xw, failure)) return false;
    const Status yw = rt::rmsnorm(setup.fixture.cache, setup.fixture.queues, setup.x, setup.w,
                                   setup.w, 16, 1e-6f, kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, yw, failure);
}

bool caseRmsnormEps0(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::rmsnorm(setup.fixture.cache, setup.fixture.queues, setup.x,
                                       setup.y, setup.w, 16, 0.0f, kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

bool caseRmsnormEpsNan(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::rmsnorm(setup.fixture.cache, setup.fixture.queues, setup.x,
                                       setup.y, setup.w, 16, std::nanf(""), kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

bool caseL2normN0(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::l2norm(setup.fixture.cache, setup.fixture.queues, setup.x, setup.y,
                                      0, 1e-6f, kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

bool caseL2normN2050(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::l2norm(setup.fixture.cache, setup.fixture.queues, setup.x, setup.y,
                                      2050, 1e-6f, kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

bool caseL2normAlias(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::l2norm(setup.fixture.cache, setup.fixture.queues, setup.x, setup.x,
                                      16, 1e-6f, kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

bool caseL2normEps0(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::l2norm(setup.fixture.cache, setup.fixture.queues, setup.x, setup.y,
                                      16, 0.0f, kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

bool caseL2normEpsNan(std::string& failure) {
    RejectSetup setup;
    if (!setup.prepare(failure)) return false;
    const std::uint64_t compileBefore = setup.fixture.cache.compileCount();
    const std::uint64_t hitBefore = setup.fixture.cache.hitCount();
    const Status status = rt::l2norm(setup.fixture.cache, setup.fixture.queues, setup.x, setup.y,
                                      16, std::nanf(""), kTask);
    return checkRejected(setup.fixture, compileBefore, hitBefore, status, failure);
}

// 缓存命中用例：第一次调用编译一次，第二次同键命中（不重编）。
bool caseCacheHit(const std::string& directory, bool rmsnorm, std::string& failure) {
    const std::string source = rmsnorm ? "rmsnorm_100" : "l2norm_100";
    e04test::Expectation expected;
    std::string error;
    if (!e04test::loadExpectation(directory, source, expected, error)) {
        failure = error;
        return false;
    }

    Fixture fixture;
    std::vector<BufferId> inputIds;
    for (std::size_t i = 0; i < expected.inputs.size(); ++i) {
        BufferId id = 0;
        float* pointer = nullptr;
        if (!allocFloats(fixture.pool, expected.n, id, pointer, failure)) return false;
        e04test::copyInput(pointer, expected.inputs[i]);
        inputIds.push_back(id);
    }
    BufferId outputId = 0;
    float* output = nullptr;
    if (!allocFloats(fixture.pool, expected.n, outputId, output, failure)) return false;

    const float eps = static_cast<float>(expected.eps);
    Status status;
    if (rmsnorm) {
        status = rt::rmsnorm(fixture.cache, fixture.queues, inputIds[0], outputId, inputIds[1],
                              expected.n, eps, kTask);
    } else {
        status = rt::l2norm(fixture.cache, fixture.queues, inputIds[0], outputId, expected.n, eps,
                            kTask);
    }
    if (status.code != Status::Code::Ok) {
        failure = "first call returned non-Ok: " + statusText(status);
        return false;
    }
    if (fixture.cache.compileCount() != 1 || fixture.cache.hitCount() != 0) {
        failure = "after first call expected compileCount=1 hitCount=0, got compile " +
                  std::to_string(fixture.cache.compileCount()) + " hit " +
                  std::to_string(fixture.cache.hitCount());
        return false;
    }

    if (rmsnorm) {
        status = rt::rmsnorm(fixture.cache, fixture.queues, inputIds[0], outputId, inputIds[1],
                              expected.n, eps, kTask);
    } else {
        status = rt::l2norm(fixture.cache, fixture.queues, inputIds[0], outputId, expected.n, eps,
                            kTask);
    }
    if (status.code != Status::Code::Ok) {
        failure = "second call returned non-Ok: " + statusText(status);
        return false;
    }
    if (fixture.cache.compileCount() != 1 || fixture.cache.hitCount() != 1) {
        failure = "after second call expected compileCount=1 hitCount=1, got compile " +
                  std::to_string(fixture.cache.compileCount()) + " hit " +
                  std::to_string(fixture.cache.hitCount());
        return false;
    }

    fixture.pool.release(outputId, kTask);
    for (BufferId id : inputIds) fixture.pool.release(id, kTask);
    return true;
}

// 重复提交用例：同输入两次提交，输出逐元素按位严格相等。
bool caseRepeat(const std::string& directory, bool rmsnorm, std::string& failure) {
    const std::string source = rmsnorm ? "rmsnorm_100" : "l2norm_100";
    e04test::Expectation expected;
    std::string error;
    if (!e04test::loadExpectation(directory, source, expected, error)) {
        failure = error;
        return false;
    }

    Fixture fixture;
    std::vector<BufferId> inputIds;
    for (std::size_t i = 0; i < expected.inputs.size(); ++i) {
        BufferId id = 0;
        float* pointer = nullptr;
        if (!allocFloats(fixture.pool, expected.n, id, pointer, failure)) return false;
        e04test::copyInput(pointer, expected.inputs[i]);
        inputIds.push_back(id);
    }
    BufferId firstId = 0;
    BufferId secondId = 0;
    float* first = nullptr;
    float* second = nullptr;
    if (!allocFloats(fixture.pool, expected.n, firstId, first, failure)) return false;
    if (!allocFloats(fixture.pool, expected.n, secondId, second, failure)) return false;

    const float eps = static_cast<float>(expected.eps);
    for (int round = 0; round < 2; ++round) {
        const BufferId outputId = round == 0 ? firstId : secondId;
        Status status;
        if (rmsnorm) {
            status = rt::rmsnorm(fixture.cache, fixture.queues, inputIds[0], outputId,
                                  inputIds[1], expected.n, eps, kTask);
        } else {
            status = rt::l2norm(fixture.cache, fixture.queues, inputIds[0], outputId, expected.n,
                                eps, kTask);
        }
        if (status.code != Status::Code::Ok) {
            failure = "call " + std::to_string(round) + " returned non-Ok: " + statusText(status);
            return false;
        }
    }

    for (std::uint32_t i = 0; i < expected.n; ++i) {
        std::uint32_t firstBits = 0;
        std::uint32_t secondBits = 0;
        std::memcpy(&firstBits, &first[i], sizeof(firstBits));
        std::memcpy(&secondBits, &second[i], sizeof(secondBits));
        if (firstBits != secondBits) {
            failure = "index " + std::to_string(i) + ": repeated run differs (first=" +
                      std::to_string(first[i]) + ", second=" + std::to_string(second[i]) + ")";
            return false;
        }
    }

    fixture.pool.release(firstId, kTask);
    fixture.pool.release(secondId, kTask);
    for (BufferId id : inputIds) fixture.pool.release(id, kTask);
    return true;
}

struct Case {
    const char* name;
    std::function<bool(std::string&)> run;
};

std::vector<Case> buildCases(const std::string& directory) {
    std::vector<Case> cases;
    // 数值用例：期望文件名与用例名同名。
    const char* const numeric[] = {
        "rmsnorm_2048", "rmsnorm_896",    "rmsnorm_100",    "rmsnorm_2049", "rmsnorm_1",
        "rmsnorm_bigmag", "rmsnorm_smallmag", "rmsnorm_zeros", "rmsnorm_w_one",
        "rmsnorm_w_big", "rmsnorm_nan",    "l2norm_2048",    "l2norm_896",   "l2norm_100",
        "l2norm_2049", "l2norm_1",        "l2norm_bigmag",  "l2norm_smallmag",
        "l2norm_zeros", "l2norm_nan",
    };
    for (const char* name : numeric) {
        cases.push_back(
            Case{name, [directory, name](std::string& failure) {
                 return runNumericCase(directory, name, failure);
             }});
    }
    // 非法用例。
    cases.push_back(Case{"rmsnorm_n0", caseRmsnormN0});
    cases.push_back(Case{"rmsnorm_n2050", caseRmsnormN2050});
    cases.push_back(Case{"rmsnorm_alias", caseRmsnormAlias});
    cases.push_back(Case{"rmsnorm_eps0", caseRmsnormEps0});
    cases.push_back(Case{"rmsnorm_epsnan", caseRmsnormEpsNan});
    cases.push_back(Case{"l2norm_n0", caseL2normN0});
    cases.push_back(Case{"l2norm_n2050", caseL2normN2050});
    cases.push_back(Case{"l2norm_alias", caseL2normAlias});
    cases.push_back(Case{"l2norm_eps0", caseL2normEps0});
    cases.push_back(Case{"l2norm_epsnan", caseL2normEpsNan});
    // 缓存与重复。
    cases.push_back(Case{"rmsnorm_cache_hit", [directory](std::string& failure) {
                         return caseCacheHit(directory, true, failure);
                     }});
    cases.push_back(Case{"l2norm_cache_hit", [directory](std::string& failure) {
                         return caseCacheHit(directory, false, failure);
                     }});
    cases.push_back(Case{"rmsnorm_repeat", [directory](std::string& failure) {
                         return caseRepeat(directory, true, failure);
                     }});
    cases.push_back(Case{"l2norm_repeat", [directory](std::string& failure) {
                         return caseRepeat(directory, false, failure);
                     }});
    return cases;
}

int g_ran = 0;
int g_failures = 0;

}  // namespace

int main(int argc, char** argv) {
    // 真实后端证明（设计 §7 / verification.md）：打印设备名与 deviceKey。
    {
        Device probe;
        std::printf("device: name=%s key=%s available=%d\n", probe.deviceName().c_str(),
                    probe.deviceKey().c_str(), probe.available() ? 1 : 0);
    }

    if (argc < 2) {
        std::printf("usage: runtime_e04_selftest <expectation-dir> [case-name ...]\n");
        return a04::kExitInvalidUsage;
    }
    const std::string directory = argv[1];

    const std::vector<Case> cases = buildCases(directory);

    std::vector<std::string> wanted;
    for (int i = 2; i < argc; ++i) wanted.emplace_back(argv[i]);
    for (const std::string& name : wanted) {
        bool known = false;
        for (const Case& entry : cases) {
            if (name == entry.name) {
                known = true;
                break;
            }
        }
        if (!known) {
            std::printf("unknown case name: %s\n", name.c_str());
            return a04::kExitInvalidUsage;
        }
    }

    for (const Case& entry : cases) {
        if (!wanted.empty()) {
            bool selected = false;
            for (const std::string& name : wanted) {
                if (name == entry.name) {
                    selected = true;
                    break;
                }
            }
            if (!selected) continue;
        }

        std::string failure;
        const bool passed = entry.run(failure);
        ++g_ran;
        if (passed) {
            std::printf("PASS %s\n", entry.name);
        } else {
            ++g_failures;
            std::printf("FAIL %s: %s\n", entry.name, failure.c_str());
        }
    }

    std::printf("cases=%d failures=%d\n", g_ran, g_failures);
    if (g_ran == 0) return a04::kExitNoTestsRun;
    if (g_failures != 0) return a04::kExitTestFailure;
    return a04::kExitOk;
}
