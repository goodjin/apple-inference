// src/qwen4exp_overmem_cli.cpp —— VC04 五入口共享：参数面收集 + 加载前预检。
#include "qwen4exp_overmem_cli.hpp"

#include "qwen4exp_overmem.hpp"

namespace a04 {
namespace qwen4exp {

OverMemPrecheckOutcome overmemRunPrecheck(bool present, const std::string& mode,
                                           const std::string& budget,
                                           const std::string& source, int n_expert) {
    OverMemPrecheckOutcome out;
    if (!present) {
        // 默认全内存请求：未带任何 --overmem-* 参数。
        out.success = true;
        out.is_overmem = false;
        return out;
    }
    std::vector<std::pair<std::string, std::string>> kv;
    if (!mode.empty()) kv.emplace_back("overmem-mode", mode);
    if (!budget.empty()) kv.emplace_back("overmem-budget", budget);
    if (!source.empty()) kv.emplace_back("overmem-source", source);

    const engine::OverMemParseResult ovp = engine::overmem_parse_request(kv);
    if (!ovp.success) {
        out.success = false;
        out.code = ovp.code;
        out.message = ovp.message;
        out.request = ovp.request;  // 带上已解析的显式参数（供入口摘要人可读）
        return out;
    }
    if (!ovp.is_overmem) {
        // 带了 --overmem-* 但解析后非超内存（理论上 present=true 时不会发生；
        // 保守按默认全内存通过）。
        out.success = true;
        out.is_overmem = false;
        return out;
    }
    // 超内存请求：来源授权接缝 = 计划确有路由专家（索引构建的接缝；VC01 卡
    // 落地逐块核对）。显式来源合法但无授权 → 预检拒绝。
    const bool hasValidSource = n_expert > 0;
    const engine::OverMemPrecheckInput pci{&ovp.request, n_expert, hasValidSource};
    const engine::OverMemPrecheckResult pcr = engine::overmem_precheck_load(pci);
    if (!pcr.ok) {
        out.success = false;
        out.code = pcr.code;
        out.message = pcr.message;
        out.request = ovp.request;  // 带上显式参数（供入口摘要人可读 mode）
        return out;
    }
    out.success = true;
    out.is_overmem = true;
    out.request = ovp.request;
    return out;
}

}  // namespace qwen4exp
}  // namespace a04
