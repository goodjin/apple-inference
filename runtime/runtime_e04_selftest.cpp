// E04 自测主体（实现卡 E04.01 是产品入口骨架 + rmsnorm + l2norm；实现卡 E04.02
// 追加 silu、swiglu、residual、rope；共 102 条用例，一个可执行文件、一个 ctest 登记）。
//
// 权威设计：docs/engine/design/E-kernels.md（v3.4）。本文件测六个内核：
// rt::rmsnorm、rt::l2norm、rt::silu、rt::swiglu、rt::residual 与 rt::rope
// （设计 §1.1–§1.6 的数学定义与 eps 位置、§3 调度几何、§4 参照与容差、
// §5 提交期拒收、§6.5 入口签名与收尾、§7 测试结构）。
//
// 用例清单（102 条；逐条名字见下面的注册表 buildCases）：
//   数值（60，走产品入口 + 期望文件对照）
//     rmsnorm 11 / l2norm 9 / silu 9 / swiglu 9 / residual 9 / rope 13
//     （rope 含 rope_pos_0 逐位相等、rope_pos_<p> 数值、rope_partial_rot、
//       rope_axis_sections、rope_nan、rope_nan_unrotated）
//   非法（30，提交前拒收）
//     rmsnorm 5 / l2norm 5 / silu 3 / swiglu 3 / residual 3 / rope 11
//   缓存与重复（12）：六个内核各「缓存命中不重编」与「重复提交结果一致」两条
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

// rope 的调用方参数（设计 §6.5 的 RopeParams）从期望文件的头字段装配。
rt::RopeParams ropeParamsFrom(const e04test::Expectation& expected) {
    rt::RopeParams params;
    params.n_heads = expected.n_heads;
    params.head_dim = expected.head_dim;
    params.n_dims_rot = expected.n_dims_rot;
    params.freq_base = expected.freq_base;
    params.sections = expected.sections;
    params.pos = expected.pos;
    return params;
}

// 数值用例：装输入 → 调产品入口 → 与期望文件逐元素对照。
bool runNumericCase(const std::string& directory, const std::string& name, std::string& failure) {
    e04test::Expectation expected;
    std::string error;
    if (!e04test::loadExpectation(directory, name, expected, error)) {
        failure = error;
        return false;
    }
    if (expected.kernel != "rmsnorm" && expected.kernel != "l2norm" &&
        expected.kernel != "silu" && expected.kernel != "swiglu" &&
        expected.kernel != "residual" && expected.kernel != "rope") {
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
    } else if (expected.kernel == "l2norm") {
        if (inputIds.size() != 1 || expected.input_names[0] != "x") {
            failure = "l2norm expectation must have exactly one input x";
            return false;
        }
        status = rt::l2norm(fixture.cache, fixture.queues, inputIds[0], outputId, expected.n, eps,
                            kTask);
    } else if (expected.kernel == "silu") {
        if (inputIds.size() != 1 || expected.input_names[0] != "x") {
            failure = "silu expectation must have exactly one input x";
            return false;
        }
        status = rt::silu(fixture.cache, fixture.queues, inputIds[0], outputId, expected.n, kTask);
    } else if (expected.kernel == "swiglu") {
        if (inputIds.size() != 2 || expected.input_names[0] != "gate" ||
            expected.input_names[1] != "up") {
            failure = "swiglu expectation must have input gate then input up";
            return false;
        }
        status = rt::swiglu(fixture.cache, fixture.queues, inputIds[0], inputIds[1], outputId,
                            expected.n, kTask);
    } else if (expected.kernel == "residual") {
        if (inputIds.size() != 2 || expected.input_names[0] != "a" ||
            expected.input_names[1] != "b") {
            failure = "residual expectation must have input a then input b";
            return false;
        }
        status = rt::residual(fixture.cache, fixture.queues, inputIds[0], inputIds[1], outputId,
                              expected.n, kTask);
    } else {
        if (inputIds.size() != 1 || expected.input_names[0] != "x") {
            failure = "rope expectation must have exactly one input x";
            return false;
        }
        status = rt::rope(fixture.cache, fixture.queues, inputIds[0], outputId,
                           ropeParamsFrom(expected), kTask);
    }
    if (status.code != Status::Code::Ok) {
        failure = "kernel entry returned non-Ok: " + statusText(status);
        return false;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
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
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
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

// ---- E04.02：silu / swiglu / residual / rope 的用例骨架 ----

// 非法用例的公共准备：借三个互不相同的块。
struct TripleBuffers {
    Fixture fixture;
    BufferId a = 0;
    BufferId b = 0;
    BufferId c = 0;

    bool prepare(std::string& failure) {
        float* pointer = nullptr;
        if (!allocFloats(fixture.pool, 16, a, pointer, failure)) return false;
        if (!allocFloats(fixture.pool, 16, b, pointer, failure)) return false;
        if (!allocFloats(fixture.pool, 16, c, pointer, failure)) return false;
        return true;
    }
};

// rope 的合法参数基准（非法用例只改其中一项）。
rt::RopeParams baseRopeParams() {
    rt::RopeParams params;
    params.n_heads = 2;
    params.head_dim = 64;
    params.n_dims_rot = 64;
    params.freq_base = 1e7;
    params.sections = {11, 11, 10, 0};
    params.pos = {1, 2, 3, 4};
    return params;
}

// 非法用例的公共判定：调用一次入口 → checkRejected（设计 §5.2）。
template <typename Call>
bool rejectWith(Call&& call, std::string& failure) {
    TripleBuffers buffers;
    if (!buffers.prepare(failure)) return false;
    const std::uint64_t compileBefore = buffers.fixture.cache.compileCount();
    const std::uint64_t hitBefore = buffers.fixture.cache.hitCount();
    const Status status = call(buffers.fixture, buffers.a, buffers.b, buffers.c);
    return checkRejected(buffers.fixture, compileBefore, hitBefore, status, failure);
}

bool caseSiluN0(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            return rt::silu(f.cache, f.queues, x, y, 0, kTask);
        },
        failure);
}

bool caseSiluN2050(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            return rt::silu(f.cache, f.queues, x, y, 2050, kTask);
        },
        failure);
}

bool caseSiluAlias(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId, BufferId) {
            return rt::silu(f.cache, f.queues, x, x, 16, kTask);
        },
        failure);
}

bool caseSwigluN0(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId gate, BufferId up, BufferId y) {
            return rt::swiglu(f.cache, f.queues, gate, up, y, 0, kTask);
        },
        failure);
}

bool caseSwigluN2050(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId gate, BufferId up, BufferId y) {
            return rt::swiglu(f.cache, f.queues, gate, up, y, 2050, kTask);
        },
        failure);
}

bool caseSwigluAlias(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId gate, BufferId, BufferId y) {
            return rt::swiglu(f.cache, f.queues, gate, gate, y, 16, kTask);
        },
        failure);
}

bool caseResidualN0(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId a, BufferId b, BufferId y) {
            return rt::residual(f.cache, f.queues, a, b, y, 0, kTask);
        },
        failure);
}

bool caseResidualN2050(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId a, BufferId b, BufferId y) {
            return rt::residual(f.cache, f.queues, a, b, y, 2050, kTask);
        },
        failure);
}

bool caseResidualAlias(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId a, BufferId, BufferId y) {
            return rt::residual(f.cache, f.queues, a, a, y, 16, kTask);
        },
        failure);
}

bool caseRopeNHeads0(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.n_heads = 0;
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopeHeadDim257(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.head_dim = 257;
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopeNDimsRotOdd(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.n_dims_rot = 63;
            params.sections = {11, 11, 10, 1};
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopeNDimsRot0(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.n_dims_rot = 0;
            params.sections = {0, 0, 0, 0};
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopeNDimsRotTooBig(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.n_dims_rot = 128;
            params.sections = {22, 22, 20, 0};
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopeSectionsMismatch(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.sections = {11, 11, 10, 1};
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopeFreqBase0(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.freq_base = 0.0;
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopeFreqBaseNan(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            std::uint64_t nanBits = 0x7ff8000000000000ULL;
            double nanValue = 0.0;
            std::memcpy(&nanValue, &nanBits, sizeof(nanValue));
            params.freq_base = nanValue;
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopePosTooBig(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.pos = {1, 2, 3, (1u << 24) + 1u};
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

bool caseRopeAlias(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId, BufferId) {
            return rt::rope(f.cache, f.queues, x, x, baseRopeParams(), kTask);
        },
        failure);
}

// rope 的「n_heads * head_dim 过大」用例：n_heads=41、head_dim=50 → 乘积恰为 2050，
// 只撞「乘积 > 2049」这一条校验（head_dim ≤ 256、n_dims_rot=2 偶数且 ≤ head_dim、
// sections 和=1=n_dims_rot/2、freq_base、pos 全部合法）。
bool caseRopeTotalTooBig(std::string& failure) {
    return rejectWith(
        [](Fixture& f, BufferId x, BufferId y, BufferId) {
            rt::RopeParams params = baseRopeParams();
            params.n_heads = 41;
            params.head_dim = 50;
            params.n_dims_rot = 2;
            params.sections = {1, 0, 0, 0};
            params.pos = {1, 2, 3, 4};
            return rt::rope(f.cache, f.queues, x, y, params, kTask);
        },
        failure);
}

// 新内核的统一调用（缓存命中 / 重复提交用例用）。
Status callNewKernel(Fixture& fixture, const e04test::Expectation& expected,
                      const std::vector<BufferId>& inputIds, BufferId outputId) {
    if (expected.kernel == "silu") {
        return rt::silu(fixture.cache, fixture.queues, inputIds[0], outputId, expected.n, kTask);
    }
    if (expected.kernel == "swiglu") {
        return rt::swiglu(fixture.cache, fixture.queues, inputIds[0], inputIds[1], outputId,
                           expected.n, kTask);
    }
    if (expected.kernel == "residual") {
        return rt::residual(fixture.cache, fixture.queues, inputIds[0], inputIds[1], outputId,
                             expected.n, kTask);
    }
    return rt::rope(fixture.cache, fixture.queues, inputIds[0], outputId,
                    ropeParamsFrom(expected), kTask);
}

// 装输入并借一个输出缓冲。
bool prepareNewKernelRun(Fixture& fixture, const e04test::Expectation& expected,
                          std::vector<BufferId>& inputIds, BufferId& outputId,
                          std::string& failure) {
    for (std::size_t i = 0; i < expected.inputs.size(); ++i) {
        BufferId id = 0;
        float* pointer = nullptr;
        if (!allocFloats(fixture.pool, expected.n, id, pointer, failure)) return false;
        e04test::copyInput(pointer, expected.inputs[i]);
        inputIds.push_back(id);
    }
    float* output = nullptr;
    return allocFloats(fixture.pool, expected.n, outputId, output, failure);
}

// 缓存命中用例：同一个内核跑两次，第二次必须命中缓存、不重编。
bool caseCacheHitNew(const std::string& directory, const char* source, std::string& failure) {
    e04test::Expectation expected;
    std::string error;
    if (!e04test::loadExpectation(directory, source, expected, error)) {
        failure = error;
        return false;
    }
    Fixture fixture;
    std::vector<BufferId> inputIds;
    BufferId outputId = 0;
    if (!prepareNewKernelRun(fixture, expected, inputIds, outputId, failure)) return false;

    Status status = callNewKernel(fixture, expected, inputIds, outputId);
    if (status.code != Status::Code::Ok) {
        failure = "first call returned non-Ok: " + statusText(status);
        return false;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
        return false;
    }
    if (fixture.cache.compileCount() != 1 || fixture.cache.hitCount() != 0) {
        failure = "expected compile=1 hit=0 after the first call, got compile=" +
                  std::to_string(fixture.cache.compileCount()) + " hit=" +
                  std::to_string(fixture.cache.hitCount());
        return false;
    }

    status = callNewKernel(fixture, expected, inputIds, outputId);
    if (status.code != Status::Code::Ok) {
        failure = "second call returned non-Ok: " + statusText(status);
        return false;
    }
    if (status.task != std::string(kTask)) {
        failure = "expected task=" + std::string(kTask) + ", got " + status.task;
        return false;
    }
    if (fixture.cache.compileCount() != 1 || fixture.cache.hitCount() != 1) {
        failure = "expected compile=1 hit=1 after the second call, got compile=" +
                  std::to_string(fixture.cache.compileCount()) + " hit=" +
                  std::to_string(fixture.cache.hitCount());
        return false;
    }

    fixture.pool.release(outputId, kTask);
    for (BufferId id : inputIds) fixture.pool.release(id, kTask);
    return true;
}

// 重复提交用例：同一输入跑两次，两次输出逐位相同。
bool caseRepeatNew(const std::string& directory, const char* source, std::string& failure) {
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

    for (int round = 0; round < 2; ++round) {
        const BufferId outputId = round == 0 ? firstId : secondId;
        const Status status = callNewKernel(fixture, expected, inputIds, outputId);
        if (status.code != Status::Code::Ok) {
            failure = "call " + std::to_string(round) + " returned non-Ok: " + statusText(status);
            return false;
        }
        if (status.task != std::string(kTask)) {
            failure = "expected task=" + std::string(kTask) + ", got " + status.task;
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
        // E04.02 新增：silu 9 条、swiglu 8 条、residual 8 条、rope 13 条。
        "silu_2048", "silu_896",     "silu_100",        "silu_2049",    "silu_1",
        "silu_bigmag", "silu_smallmag", "silu_zeros",   "silu_nan",
        "swiglu_2048", "swiglu_896", "swiglu_100",      "swiglu_2049",  "swiglu_1",
        "swiglu_bigmag", "swiglu_smallmag", "swiglu_zeros", "swiglu_nan",
        "residual_2048", "residual_896", "residual_100", "residual_2049",
        "residual_1", "residual_bigmag", "residual_smallmag", "residual_zeros",
        "residual_nan",
        // rope_pos_0 走逐位相等（atol=rtol=0）：它依赖 cos(0)=1、sin(0)=0 精确，
        // 换 GPU 或改角度路径后要重验。
        "rope_pos_0", "rope_pos_1",   "rope_pos_2",      "rope_pos_7",   "rope_pos_64",
        "rope_pos_1000", "rope_pos_40959", "rope_partial_rot", "rope_axis_sections",
        "rope_nheads_32", "rope_nheads_3", "rope_nan", "rope_nan_unrotated",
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
    // E04.02 新增的非法用例（全部 InvalidArgument(stage=queue)）。
    cases.push_back(Case{"silu_n0", caseSiluN0});
    cases.push_back(Case{"silu_n2050", caseSiluN2050});
    cases.push_back(Case{"silu_alias", caseSiluAlias});
    cases.push_back(Case{"swiglu_n0", caseSwigluN0});
    cases.push_back(Case{"swiglu_n2050", caseSwigluN2050});
    cases.push_back(Case{"swiglu_alias", caseSwigluAlias});
    cases.push_back(Case{"residual_n0", caseResidualN0});
    cases.push_back(Case{"residual_n2050", caseResidualN2050});
    cases.push_back(Case{"residual_alias", caseResidualAlias});
    cases.push_back(Case{"rope_nheads0", caseRopeNHeads0});
    cases.push_back(Case{"rope_headdim257", caseRopeHeadDim257});
    cases.push_back(Case{"rope_ndimsrot_odd", caseRopeNDimsRotOdd});
    cases.push_back(Case{"rope_ndimsrot0", caseRopeNDimsRot0});
    cases.push_back(Case{"rope_ndimsrot_gt", caseRopeNDimsRotTooBig});
    cases.push_back(Case{"rope_sections_sum", caseRopeSectionsMismatch});
    cases.push_back(Case{"rope_freqbase0", caseRopeFreqBase0});
    cases.push_back(Case{"rope_freqbasenan", caseRopeFreqBaseNan});
    cases.push_back(Case{"rope_pos_overflow", caseRopePosTooBig});
    cases.push_back(Case{"rope_alias", caseRopeAlias});
    cases.push_back(Case{"rope_nheads_dim", caseRopeTotalTooBig});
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
    // E04.02 新增：四个内核各一条「缓存命中不重编」与一条「重复提交结果一致」。
    cases.push_back(Case{"silu_cache_hit", [directory](std::string& failure) {
                             return caseCacheHitNew(directory, "silu_100", failure);
                         }});
    cases.push_back(Case{"silu_repeat", [directory](std::string& failure) {
                             return caseRepeatNew(directory, "silu_100", failure);
                         }});
    cases.push_back(Case{"swiglu_cache_hit", [directory](std::string& failure) {
                             return caseCacheHitNew(directory, "swiglu_100", failure);
                         }});
    cases.push_back(Case{"swiglu_repeat", [directory](std::string& failure) {
                             return caseRepeatNew(directory, "swiglu_100", failure);
                         }});
    cases.push_back(Case{"residual_cache_hit", [directory](std::string& failure) {
                             return caseCacheHitNew(directory, "residual_100", failure);
                         }});
    cases.push_back(Case{"residual_repeat", [directory](std::string& failure) {
                             return caseRepeatNew(directory, "residual_100", failure);
                         }});
    cases.push_back(Case{"rope_cache_hit", [directory](std::string& failure) {
                             return caseCacheHitNew(directory, "rope_pos_1", failure);
                         }});
    cases.push_back(Case{"rope_repeat", [directory](std::string& failure) {
                             return caseRepeatNew(directory, "rope_pos_1", failure);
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
