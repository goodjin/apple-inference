# apple-inference · Apple Silicon 本地推理引擎

面向 Apple Silicon（M5 Max）的本地 GGUF 推理引擎，只在本地仓库开发（无远端）。项目按 [docs/engine/phases.md](../../../docs/engine/phases.md) 的 A→L 阶段推进，每张卡的定义见 [docs/engine/tasks/](../../../docs/engine/tasks/)。

第一次上手看 [从零开始](#从零开始)：工具链前置 → clone → 构建 → 导入 spec → 生成 → `a04 serve`。完整运维手册（本地构建、启动、选计划、故障定位、停服与回退、全部 `QWEN4EXP_*` 开关总表）见 [docs/engine/operations.md](docs/engine/operations.md)。

当前状态：

- `main`：A–D 四个阶段与 E01–E07（运行时核心 + 六个逐点内核 + 五格式量化矩阵向量乘 + 五格式多位置矩阵乘 + 压力与回收自测）全部合入；2026-12-21 把 D 阶段四张补做卡（qwen3 spec、Q4_1 嵌入表、小模型用例、Q4_1 真模型门禁）与 E01–E04 一起合进来，随后合入 E05、E06；2026-12-22 合入 E07（`1d3d6b8`）、F 阶段前 4 张前置/实现卡（`merge-F-20261222`）、F 阶段第二批 3 张卡（`merge-F-20261222b`：F02.planner.01、F04.attention.01、F03-pre.Q4_1.gemv.01）与第三批 2 张卡（`merge-F-20261222c`：F03.plan.01、F05.kv.01）与第四批 5 张卡（`merge-F-20261222d`：F06.dense.single.01、F06.dense.stack.01、F06.dense.final.01、F07.greedy.01、F08.split.01）；F 阶段正式卡 F01–F08 全部合入 main；2026-12-23 合入 G 阶段首批 3 张卡（`merge-G-20261223`：G00-pre 四块标量参照、G00-tok qwen4 主模型分词器、G01 qwen4exp 层描述表 + spec 导出器 qwen4exp 段）；2026-12-23 合入 G 阶段第二批 4 张卡（`merge-G-20261223b`：G02 residual（HC mix/combine + PLE 注入）、G03 conv（GDN 输入变换 + 短卷积）、G05 index（QSA 池化/打分/top_k）、G07 MoE 路由）；2026-12-24 合入 G 阶段第三批 3 张卡（`merge-G-20261224`：G04 recurrence（GDN 递推 + 门控归一）、G06 sparse（QSA 稀疏注意力 + 因果遮罩）、G08 experts（MoE 专家 + 共享专家 + 合并））；2026-12-24 合入 G 阶段总装卡（`merge-G-20261224b`：G09 hybrid 总装（40 层混合层序 + 输出头 + `a04 generate-qwen4exp`））；2026-12-24 合入 G 阶段收尾卡（`merge-G-20261224c`：G10 replay（新会话/切块/长生成 ≥128 步/取消回滚）与 G09 移入 SSM state 指针缺陷修复）；2026-12-24 合入 H 阶段首卡（`merge-H-20261224`：H01 profile env 门控插桩，`QWEN4EXP_PROFILE=1` 开、默认零开销）；2026-12-24 合入 H 阶段批一三张卡（`merge-H-20261224d`：H02 pack（`QWEN4EXP_H02_PACK`）、H03 HC 五融合候选（`QWEN4EXP_H03_FUSE_*`）、H04 simdgroup 矩阵原语（`QWEN4EXP_H04_SIMDGROUP`），开关默认全关）；2026-12-24 合入 H 阶段批二两张卡（`merge-H-20261224e`：H05 submit（`QWEN4EXP_H05_BATCH`，E02 纯追加 `submitBatch` 合批 + MoE/rope 批处理）、H06 grouped（`QWEN4EXP_H06_GROUP`，跨位置聚合同层专家，依赖 H02/H05 布局、阈值 `QWEN4EXP_H06_MIN_TOKENS` 默认 8），开关默认全关；H 阶段 H01–H06 已全部合入 main）；2026-12-25 合入 H 阶段收官卡（`merge-H-20261225`：H07 tune（`--tune` 候选表、分尺寸推荐组合、禁用清单、留出集 N=10 正式数字、失配自动降级 G10、指纹校验），开关默认全关、仅 `--tune` 时按表写 env；H 阶段 H01–H07 全部合入 main，H 阶段实现完成，验收口径见报告）；2026-12-25 合入 I 阶段集成分支（`merge-I-20261225`：I01 transaction、I02 verifier、I03 lookupdraft、I04 mtp（内联 nextn）、I05 dflash、I06 sampling 与联调胶水/闭环测试；投机开关 `QWEN4EXP_SPEC`/`QWEN4EXP_DRAFT_SOURCE`/`QWEN4EXP_SAMPLING` 默认全关；I 阶段 I01–I06+联调已合入 main，剩 I07）；2026-12-25 合入兼容修复卡（`merge-Ifix-20261225`：`task/ifix-ropcache` @ aba3107——H03 rope cache × I01 事务布局修复（`h03_pooled_rope` 不登记 `clear_ranges`；branch/accept/discard/fork/clear 后缓存作废、首趟重算）、I04 nextn 合成会话 × rope cache 的 `runAttnBlock` size 守卫（n4 SIGSEGV 根因）、新用例 `synth_rope_cache_txn`；开关默认全关、ctest 仍 71 项）；2026-12-25 合入 I 阶段收官合并卡（`merge-I7-20261225`：`task/I07` @ 9ec82cb——截断式接受（`QWEN4EXP_ACCEPT_MODE=truncate`，默认 replay 零变化）、自适应选择器（`QWEN4EXP_ADAPTIVE=1` / `DRAFT_SOURCE=adaptive`）、`a04 generate-qwen4exp` CLI 投机接线（`QWEN4EXP_SPEC/DRAFT_SOURCE/SAMPLING/ACCEPT_MODE/SPEC_K/ADAPTIVE`，`--tune` 与投机同开）；85/85 矩阵格 token 逐 id 一致；截断相对 replay −11.1%（重放 ≥2 步的 22 对中 20 对更快）、相对 H07-tuned 基线留出集无净胜（负结论如实）；开关默认全关、ctest 71→72 项；I01–I07 全部合入 main，I 阶段实现完成）；2026-12-25 合入 J 阶段整栈合并卡（`merge-J-20261225`：`task/J06` @ cfa3e7b——J01 按需分页、J02 同域前缀匹配与混合检查点、J03 无引用回收/压力降级/可选快照、J04a/b/c 调度（可重入块步骤、策略、分块预填）、J05 本地 HTTP+SSE 服务（`a04 serve`）、J-wire（前缀/驱逐接进 serve）、J06 多 Agent 负载（59/59 请求 token 与各自独立运行逐 id 一致；A 类共享前缀 23 次命中累计省 2944 步 prefill = 81.2%）；J 系开关默认全关；与 H/I 引擎合并冲突 3 文件 14 处逐函数裁决；ctest 72→77 项；J01–J06 全部合入 main，J 阶段实现完成）；2026-12-26 合入 K 阶段三张实现卡（`merge-K-20261226`：K02 overlap 实验（`QWEN4EXP_K02_OVERLAP` 默认关，负结论：dflash 重叠配对 5/5 更慢）、K03 精度实验（`QWEN4EXP_K03_KV_F16`/`_IDX_F16`/`_SSM_F16`/`_HC_F16` 四开关默认关，KV/IDX 为有损观察点 −90 MiB、SSM/HC 不建议，默认路径一行未改）、K04 autotune 场景表（`engine/qwen4exp_scenario_table.json` 16 场景键 + 决策器 + `QWEN4EXP_FORCE_BASELINE=1` 绝对锚点，默认关零变化）；ctest 77→78 项；K01–K05 已完成（K01/K05 调研报告在 `.runs/`））；2026-12-26 合入 K 阶段收官卡 K06（`merge-K6-20261226`：K06 fallback（合成回归 `k06_fallback_selftest` 8/8 + 真模型故障矩阵 56/56（CLI 47 + serve 9）+ 不降质硬门 37/37 + 叠加态复证 + 明确错误 7/7；产品路径零改动——只加 tests 与 CMake target），ctest 78→79 项；K01–K06 全部合入，K 阶段完成）。
- `integration` 分支停在 `4eeda27`（A–D 合入后的状态），只用来放非版本化的运行产物与证据（`.runs/`）。D 阶段 2026-12-18 独立验收通过（报告在 `.runs/D-accept/report.md`），门禁已在 main 上重跑全绿。
- E 阶段 2026-12-18 开始：E01–E07 已合入 main（E07 为 `1d3d6b8`）；没有任何性能结论（E07 是正确性压力，不做计时）。
- F 阶段（编译器与小模型端到端）2026-12-22 开始：设计稿 `docs/engine/design/F-engine.md`（v2.3，不入 git）已定稿；前 4 张卡（spec.json 导出器、Q4_1 gemm 内核 + CPU 解码辅助、小模型逐层参照期望、IR 图与校验器）、第二批 3 张卡（F02 planner、F04 attention、Q4_1 gemv 内核）、第三批 2 张卡（F03 plan + compile 子命令、F05 KV 会话）与第四批 5 张卡（F06.01/02/03 逐层接通、F07 greedy + generate 入口、F08 切分一致性测试）已合入 main；F 阶段正式卡 F01–F08 全部合入，待 F 阶段收口（真模型端到端验证与优化效果估算）。
- G 阶段（Qwen4 混合架构，G01–G10）2026-12-23 开始：设计稿 `docs/engine/design/G-engine.md`（v2，不入 git）已定稿；首批 3 张卡（G00-pre 标量参照、G00-tok 分词器、G01 层描述表）已合入 main；第二批 4 张卡（G02、G03、G05、G07）已合入 main；第三批 3 张卡（G04、G06、G08）已合入 main；总装卡 G09（hybrid 总装 + 真模型 16 步 logits 对拍）与收尾卡 G10（replay：新会话/切块/长生成 ≥128 步/取消回滚）已合入 main；**G00–G10 全部合入，G 阶段实现完成，待收口验收**。G10 硬门：token 序列完全一致（不容差近似）。
- H 阶段（访存与编译优化，H01–H07）2026-12-24 开始：设计稿 `docs/engine/design/H-engine.md`（v2，不入 git）；H01（profile 插桩）、H02（pack）、H03（fusion）、H04（tensor）、H05（submit）、H06（grouped）、H07（tune）全部合入 main；**H01–H07 全部合入，H 阶段实现完成，验收口径见报告**（`.runs/H07/REPORT.md` §6，V3 四分类）：**工程完成**——候选表（4 档 + `banned` + `holdout` + `fingerprint`）、表项级 override、失配自动降级 G10、指纹失配强制全关、bisect 185/185 组合 token 一致、留出集协议与 N=10 配对数字、pre64 六项逐项消融、表与加载代码进仓库、`h07_tune_selftest` 10/10；**性能胜负**——四档推荐组合对 G10 全关正式胜出（decode EN −60.7%、decode ZH −61.4%、prefill t5 −77.1%、t64 −94.0%、t256 −94.5%，均 10/10 对为负、95% 区间排除零，V3 正式 ≥10 对口径达标）；**未解决限制**——含 H04 的组合无逐位承诺（token 级逐 id 补齐）、decode wait−GPU 仍 ~199 ms/token、逐项消融只 pre64 全量（t5/t256/decode 部分）、2051 长上下文未跑、T=8–19 插值缺口、t256 非 H05 两两组合未逐对筛、`banned` 无代码强制；**待验收**——主管自验收（用户已授权），依据见报告 §6.2 末条与 §7。H01 插桩是 H02–H06 对照测量的基线口径；H02–H06 开关默认全关，组合态矩阵与口径见 H 阶段条目。
- I 阶段（多位置验证与预测，I01–I07）2026-12-24 开始：设计稿 `docs/engine/design/I-engine.md`（不入 git）；I01（transaction 逐状态临时分支）、I02（verifier 因果块验证与首个不匹配纠正）、I03（lookupdraft 本会话查重草稿源）、I04（mtp 内联 nextn 侧车草稿源）、I05（dflash DFlash2 特征提取与块预测）、I06（sampling 温度/top-k/top-p/随机源/投机拒绝校正）与联调卡（三源胶水 + 闭环对拍）已合入 main；**I01–I07 全部合入，I 阶段实现完成（I07：adaptive——截断式接受 + 自适应选择器 + CLI 投机接线；V 口径四分类摘录见 §I07 条目与 `.runs/I07/REPORT.md` §6）**。硬门：投机 greedy == 无投机逐位（真模型 128 步硬门 token 128/128、step_logits 128 行逐位；三源真模型 16 步闭环 == G10 greedy）；接受率观测量（lookup 长 prompt 71.4% / mtp 23.1% / dflash 21.7%，只是观测量、不做性能结论）；投机路径已由 I07 接到 `a04 generate-qwen4exp` CLI（`QWEN4EXP_SPEC=1` 走 int 驱动层；`QWEN4EXP_DRAFT_SOURCE=lookup|mtp|dflash|adaptive`；各源开关 `QWEN4EXP_DRAFT_LOOKUP/_MTP/_DFLASH=1` 仍须同开；`QWEN4EXP_ACCEPT_MODE=replay|truncate`、`QWEN4EXP_SPEC_K`、`QWEN4EXP_ADAPTIVE`、`QWEN4EXP_SAMPLING`；`--tune` 与投机同开）；H03 rope cache × 投机兼容缺陷已由 ifix 卡修复（`task/ifix-ropcache` @ aba3107，2026-12-25 经 `merge-Ifix-20261225` 合入 main）。

- J 阶段（上下文与多会话，J01–J06）2026-12-24 开始：设计稿 `docs/engine/design/J-engine.md`（v2，不入 git）；J01（按需分页 / 引用计数 / 尾页写时复制）、J02（同域最长精确前缀匹配与混合状态检查点）、J03（无引用回收 / 压力降级三级 / 可选本地快照）、J04a/b/c（可重入块步骤与调度骨架 / 策略：加权轮转、老化防饿死、同模型分批、TTFT 块日志 / 分块预填）、J05（本地 loopback HTTP/1.1 + SSE 服务 `a04 serve`）、J-wire（前缀 / 驱逐接进 serve）、J06（共享前缀多 Agent 与完全不同前缀两类负载复现）全部合入 main；**J01–J06 全部合入，J 阶段实现完成**（V 口径四分类摘录见 §J06 条目与 `.runs/J06/REPORT.md` §10）。硬门：J06 负载 59/59 请求 token 与各自独立运行逐 id 一致、A 类 23 次前缀命中累计省 2944 步 prefill（占 A 类总 prompt 步数 3626 的 81.2%）、B 类零命中、驱逐链三态完整；`a04 serve` 入口落成（J 系 env 默认全关）。

- K 阶段（ANE 调研、重叠与精度实验、场景表、前沿评估、fallback 收官，K01–K06）2026-12-25 开始：K01（Core ML / ANE 可转换算子与固定形状草稿开销调研）、K02（重叠执行实验）、K03（分层精度实验）、K04（合并场景选择表 / autotune）、K05（前沿评估）、K06（fallback：逐个关闭候选 / 不可用后端 / 缓存失效 / 资源不足）已完成——**K01–K06 全部合入 main，K 阶段完成**（K01/K05 调研报告在 `.runs/`）；K02–K04 三张实现卡（`merge-K-20261226`）与收官卡 K06（`merge-K6-20261226`，只加 tests 与 CMake target）已合入 main，环境开关默认全关；结论摘录见下节。

## 仓库里有什么

### A 阶段（环境与隔离）

- **A04 最小 C++20 目标与离线测试入口**：`src/`（`build_info` 构建身份、`cli_options` 参数解析、`exit_codes` 退出码表、`main`）、`tests/a04_selftest.cpp`、`scripts/run_offline_tests.sh`。
- **A05 Metal 桥**：`bridge/`（`metal_bridge.mm` 等）——设备枚举与最小 Metal 向量相加；两个自测目标 `a05_bridge_selftest`、`a05_bridge_bounds_selftest`（边界与错误路径）。
- **A06 资源限额**：`limits/`（`cli`、`collector`、`policy`）——内存/磁盘/交换记录与准入判定，测试在 `tests/test_limits/`。

### B 阶段（参考实现与硬件测量）

三个 Metal 基准工具，均只做实现与短自测，不宣称性能胜负：

- **B04 内存带宽**：`bandwidth/`——大于/小于缓存的读、写、复制，强制消费校验值防空转。
- **B05 提交/等待延迟**：`launch/`——单次与批量提交、CPU 编码时间与 GPU 时间分列（GPU 硬件事件时间戳），空提交对照；`--measure` 输出逐次原始值 JSON。
- **B06 真实矩阵形状**：`matbench/`——按目标模型真实矩阵形状测向量/短块/大块计算，GPU 路径无法证明时标 unknown。

### C 阶段（测试平台与基线）

- **C01 合成语料**：`cases/`（中文、代码、JSON、多轮、重复前缀等输入生成），语料测试在 `tests/test_limits/test_cases_corpus.py`。
- **C02 逐请求指标**：`metrics/`（事件流与首字、吞吐、间隔分位数计算），测试在 `tests/test_metrics/`。
- **C03 参考引擎适配器**：`adapters/`（llama.cpp CLI 与 Splash 服务器适配器，仅封装本地启动/生成/退出/错误捕捉），测试在 `tests/adapters/`。
- **C04 逐层导出与对照**：`oracle/`（`compare.py`、`run_export.sh`）。
- **C05/C06**：基线测量与独立复算审计，运行产物在非版本化目录 `.runs/`（不入版本库）。

### D 阶段（模型导入与 CPU 参照，已合入 main）

Python 参照链，核心包 `gguf/`：

- **D01 只读视图**：`gguf/view.py`——GGUF 头、键值、分片与张量目录的只读解析，截断/重复名/超长字段/偏移溢出均拒绝。
- **D02 量化类型 CPU 解码**：`gguf/types/`（`q8_0`、`q4_k`、`iq4_nl`、`bf16`、`q4_1`）。
- **D03 分词器**：`tokenizer/`（字节级 BPE + Qwen2 预分词 + 特殊符号 + 增量反分词），测试在 `tests/test_tokenizer/`。
- **D04 ModelSpec 绑定**：`gguf/spec.py`——qwen4exp 层结构的必需张量集与逐张量形状绑定，缺层或形状不符执行前报错。
- **D05 逐行取数**：`gguf/lookup/`（`embd` 输入嵌入、`ple` per_layer_token_embd）。
- **D06 CPU 数值参照**：`gguf/scalar/`（`activation`、`softmax`、`rmsnorm`、`l2norm`、`rope`、`matmul`、`mul_mat_id`、`moe_route`、`hc`）。
- **D07 inspect 入口**：`gguf/imports.py`——接到两模型导入链，成功出结构报告，失败出带 `error.stage`/`error.code` 的 JSON 并非零退出。

测试在 `tests/test_gguf/`。

### E 阶段（运行时与基础内核，E01–E07 已合入 main）

- **E01 缓冲池与提交**：`runtime/buffer.hpp`、`runtime/submitter.hpp`、`runtime/device.hpp`（页对齐的缓冲池、配额、在途引用记账、单次提交）。
- **E02 批次与取消**：`runtime/queue.hpp`（多批登记、等待、取消、失败分类、`forget`、析构 drain）。
- **E03 编译缓存**：`runtime/pipeline.hpp`（运行时编译 MSL，按源码与选项缓存，编译/命中计数）。
- **E04 逐点内核**：`runtime/kernels.hpp` + `runtime/kernels.cpp`（rmsnorm、l2norm、rope、silu、swiglu、residual 六个内核的产品入口，MSL 源码内嵌）。
- **E05 量化矩阵向量乘**：`runtime/gemv.hpp` + `runtime/gemv.cpp`（F32、BF16、Q8_0、IQ4_NL、Q4_K 五种格式边读边解量化的单向量乘入口，MSL 源码内嵌）。
- **E06 多位置矩阵乘**：`runtime/gemm.hpp` + `runtime/gemm.cpp`（F32、BF16、Q8_0、IQ4_NL、Q4_K 五种格式边读边解量化的多位置矩阵乘入口，一次提交算完 T 个位置，MSL 源码内嵌）。
- **E07 压力与回收自测**：`runtime/runtime_e07_selftest.cpp`（30 条压力用例：重复提交 100 轮、取消含在途、资源不足与回收记录、gemm 适配；无产品模块改动），逐轮期望文件在 `tests/runtime/e07/`（176 个文件、约 5.5 MB）。

测试在 `runtime/runtime_e0{1,2,3,4,5,6,7}_selftest.cpp`，E04 / E05 / E06 / E07 的期望文件与生成脚本在 `tests/runtime/e04/`、`tests/runtime/e05/`、`tests/runtime/e06/` 与 `tests/runtime/e07/`。

### F 阶段（编译器与小模型端到端，前 14 张卡已合入 main）

设计稿：`docs/engine/design/F-engine.md`（v2.3，不入 git）。

- **F-pre.spec.export.01**：`gguf/spec_export.py`（spec.json 导出器：模型结构、张量清单、tokenizer 与量化参数，供 compile/generate 消费）+ `tests/test_gguf/test_spec_export.py`。
- **F03-pre.Q4_1.gemm.01**：`runtime/q4_1_cpu.cpp`（CPU 侧 Q4_1 行解码辅助）+ `runtime/runtime_q4_1_selftest.cpp`（Q4_1 gemm 内核自测，32 cases）+ 期望数据在 `tests/runtime/q4_1/`；引擎侧 swiglu 的 2560 元素按 E04 2049 上限分块调用（逐位等价）。
- **F06-pre.expectations.01**：`tests/engine/fixtures/`（小模型逐层参照期望：CPU 参照 + llama-debug oracle + 128 步贪心）+ `tests/engine/test_f06_expectations.py`（4 passed）。
- **F01.ir.01**：`compiler/ir.hpp` + `compiler/ir.cpp`（qwen3 计算图 IR 与校验器：环、未定义输入、形状不符，Kahn 拓扑序稳定）+ `tests/compiler/f01_ir_test.cpp`（15 cases）。
- **F02.planner.01**：`compiler/planner.hpp` + `compiler/planner.cpp`（临时区生存期、对齐槽位分配与着色复用、重叠写入拒绝，O(4096) 对齐）+ `tests/compiler/f02_planner_test.cpp`（11 cases）。
- **F04.attention.01**：`runtime/attention.hpp` + `runtime/attention.cpp`（MSL 在线 softmax 因果注意力，prefill 与单步 decode 分开，kv_state 为 Session 资源）+ `tests/runtime/f04_attention/`（45 cases + §14.2 rope 退化等价实测）。
- **F03-pre.Q4_1.gemv.01**：`runtime/runtime_q4_1_gemv_selftest.cpp`（Q4_1 gemv 内核自测 27 cases + 真权重对拍，T=1 与 gemm 逐位交叉核对）+ `tests/runtime/q4_1_gemv/` 期望数据。
- **F03.plan.01**：`compiler/{json,plan,fingerprint}.{hpp,cpp}`（最小 JSON 解析、版本化 Plan 序列化/校验 + SHA-256、指纹含 spec 与 GGUF 目录 + KV 段、原子发布 .tmp→fsync→rename、spec↔GGUF 一致性校验）+ `src/compile_cmd.{hpp,cpp}`（compile 子命令接入 a04，main.cpp 仅分派 `compile`）+ `tests/compiler/f03_plan_test.cpp`；真模型冒烟由 `F03_PLAN_RUN_REAL=1` 门控。自测 `cases=19 failures=0`（真模型冒烟未开时 SKIP 1 条）。
- **F05.kv.01**：`engine/kv.{hpp,cpp}`（连续 KV 缓冲 `[2, n_kv_heads, max_ctx, head_dim]` f32、长度检查超限拒收且旧状态不变、会话清空、在途写入时 append/clear 均拒绝）+ `tests/engine/f05_kv_test.cpp`（12 cases，含在途后 clear 被拒）。自测 `cases=12 failures=0`。
- **F06.dense.single.01**：`engine/dense.{hpp,cpp}`（qwen3 layer 0 单层前向：attn_norm → q/k/v 投影 → q/k per-head norm → rope → 因果注意力（临时 KV 缓冲，不依赖 F05）→ attn_output + residual → ffn_norm → gate/up → 分块 swiglu → down + residual；带容量校验重载，短 input/output 拒收；合成 GGUF 头扫描负例）+ `tests/engine/f06_dense_single_test.cpp`（5 cases，hello/capital 对照 F06-pre 逐层参照）。自测 `cases=5 failures=0`。
- **F06.dense.stack.01**：`engine::run_layers`（28 层堆叠，每层一个 F05 KvSession；`load_dense_weights`/`release_dense_weights`；`run_layers` 带容量校验重载，28 层入口同样拒收短缓冲）+ `tests/engine/f06_dense_stack_test.cpp`（6 cases：28 层 × 7 张量 + hidden 对照、run_layer0/run_layers 路径交叉核对、因果性与前缀、确定性与 clear）。自测 `cases=6 failures=0`。
- **F06.dense.final.01**：`engine::run_final`（final RMSNorm + tied `token_embd` 输出头，T=1 走 gemv、T>1 走 gemm，产出 [T, 65536] logits；模型契约新增 `output_norm.weight`）+ `tests/engine/f06_dense_final_test.cpp`（4 cases：final_norm/logits 对照 F06-pre 与 llama-debug oracle、完整维度与输出契约）。自测 `cases=4 failures=0`。
- **F07.greedy.01**：`engine/greedy.{hpp,cpp}`（argmax 并列取最小 id、eos/length/cancel 停止条件、consumed_ids 与 pending_token 分开、GreedyGenerator + 可注入的纯逻辑循环）+ `src/generate_cmd.{hpp,cpp}`（`a04 generate` 子命令：raw token IDs、JSONL 输出、`--eos-id` 缺省取 spec 的 `tokenizer.eos_id`、SIGINT 取消退出 4）+ `tests/engine/f07_greedy_test.cpp`（7 cases：hello→argmax 4229、capital→264、128 步 V2 对拍）。自测 `cases=7 failures=0`。
- **F08.split.01**：`tests/engine/f08_split_test.cpp`（切分一致性测试 6 cases：整段/切块/逐步/新会话重算、因果性、逐位置中间状态、取消重跑、确定性、判别力；判据按设计 §9.1 分层——同 dispatch 逐位、跨 dispatch rtol≤4u + atol 且 argmax 不变、因果性逐位严格；不改产品代码）。自测 `cases=6 failures=0`。

### G 阶段（Qwen4 混合架构，G00–G10 已合入 main，G 阶段实现完成，待收口验收）

设计稿：`docs/engine/design/G-engine.md`（v2，不入 git）。

- **G00-pre（`task/G00-pre` @ 647cb03）**：`gguf/scalar/qwen4exp_{gdn,qsa,moe,ple}.py`（Qwen4 混合架构四块 CPU 数值参照：GDN 递推与卷积、QSA 池化/打分/top_k/稀疏注意力、共享专家与 MoE 合并、PLE 哈希与注入，带手算锚点与 llama-debug dump 真值交叉）+ `tests/test_gguf/test_qwen4exp_{gdn,qsa,moe,ple}.py`（新增 68 条）；`pytest tests/test_gguf` 701 passed / 35 skipped。
- **G00-tok（`task/G00-tok` @ ba90bab）**：`runtime/tokenizer.{hpp,cpp}`（qwen4 主模型分词器：qwen4 预分词 + 字节级 BPE + encode/decode + 特殊 token，eos=248046、pad=248044、无 BOS，口径对齐 llama.cpp）+ `tests/engine/qwen4exp_tok_test.cpp` + `CMakeLists.txt` 追加 `qwen4exp_tok_selftest`。自测 `cases=14 failures=0`。
- **G01（`task/G01` @ 7f7f216）**：`engine/qwen4exp_plan.{hpp,cpp}`（spec.json 驱动的 qwen4exp 层描述表：层型、张量数、维度查询与负例校验）+ `tests/engine/qwen4exp_plan_test.cpp` + `CMakeLists.txt` 追加 `qwen4exp_plan_selftest` + `gguf/spec_export.py` 末尾追加 qwen4exp 段（仅 `architecture=="qwen4exp"` 时输出，qwen3 导出逐字节不变）+ `tests/test_gguf/test_spec_export.py`。自测 29 通过 / 0 失败 / 0 跳过（真实主模型 spec 门控默认跑）。
- **G02（`task/G02` @ de55dbe）**：`engine/qwen4exp_hc.{hpp,cpp}` + `engine/qwen4exp_ple.{hpp,cpp}` + `runtime/qwen4exp_kernels_hc.{hpp,cpp}`（HC mix/combine：grouped_rmsnorm、hc_gate_mean、hc_combine、silu_scale；PLE 注入：ple_gate/ple_gated/ple_conv/ple_history/ple_add3，CPU 侧 `ple_context`/`ple_hash_rows`）+ `tests/engine/qwen4exp_{hc,ple}_test.cpp` + `CMakeLists.txt` 追加 `qwen4exp_hc_selftest`、`qwen4exp_ple_selftest` + `tests/test_gguf/test_qwen4exp_real_dump.py`（真 GGUF 切片与 gen-clean.out 真值对拍 3 条，dump 或主模型缺失则 SKIP）。自测 `qwen4exp_hc` 12/12、`qwen4exp_ple` 11/11。
- **G03（`task/G03` @ 432fd72）**：`engine/qwen4exp_gdn.{hpp,cpp}`（GDN 输入变换：qkv 8192 / z 4096 切分、beta=sigmoid、alpha→softplus×ssm_a gate；`gdn_conv_step` 调度）+ `runtime/qwen4exp_kernels_gdn.{hpp,cpp}`（depthwise 因果短卷积 MSL 内核，同趟滚动历史）+ `tests/engine/qwen4exp_gdn_test.cpp` + `CMakeLists.txt` 追加 `qwen4exp_gdn_selftest`。自测 36/36。
- **G04（`task/G04` @ 8876cc7）**：`runtime/qwen4exp_kernels_gdn.{hpp,cpp}` 追加 MSL 内核 `gdn_recurrent`（delta-net AR 单 token 路径：q×1/√S_k、state×exp(gate)、d=(v−stateᵀk)×beta、state+=k⊗d、out=Σ(state·q)）+ `engine/qwen4exp_gdn.{hpp,cpp}` 追加 `gdn_prepare_qkv`、`gdn_recurrent_step`、`gdn_norm_gated` + `tests/engine/qwen4exp_gdn_test.cpp`（容差档 C 按 512 步对抗曲线重冻 rtol=2u、atol=7.8e-6）。自测 56/56。
- **G05（`task/G05` @ d8249dd）**：`engine/qwen4exp_qsa.{hpp,cpp}` + `runtime/qwen4exp_kernels_qsa.{hpp,cpp}`（QSA 块池化 `qsa_pool`、lightning indexer 打分 `qsa_score`、CPU top_k `qsa_top_k_select` 与展开/选择）+ `tests/engine/qwen4exp_qsa_test.cpp` + `CMakeLists.txt` 追加 `qwen4exp_qsa_selftest`。自测 18/18（含 1 条 dump 真值锚点，dump 缺失时 SKIP 记 17+1skip）。
- **G06（`task/G06` @ 058b40d）**：`runtime/attention.{hpp,cpp}` 追加 `attention_qsa_prefill` / `attention_qsa_decode`（QSA 稀疏注意力 MSL 内核：在线 softmax、可见集合 = top_k 选中 cell ∩ 因果可见、GQA）+ `engine/qwen4exp_qsa.{hpp,cpp}` 追加 `qsa_sparse_attn` / `qsa_sparse_attn_decode` + `tests/runtime/qwen4exp_qsa_attn_test.cpp` + `CMakeLists.txt` 追加 `qwen4exp_qsa_attn_selftest`（并把 `qwen4exp_qsa_selftest` 的 dump 真值锚点默认路径改为仓库根 `.runs/G05/qsa-multitok.out`，`G05_QSA_DUMP` 覆盖保留；该 target 源列表加 `$<TARGET_OBJECTS:runtime_attention>`）。自测 `qwen4exp_qsa_attn` 18/18、`qwen4exp_qsa` 18/18。
- **G07（`task/G07` @ acd3d1a）**：`engine/qwen4exp_moe.{hpp,cpp}`（路由 logits 走 E05 gemv / E06 gemm + CPU softmax/top-8 选取/重归一 clamp 2^-14）+ `runtime/qwen4exp_kernels_moe.{hpp,cpp}`（CPU 路由辅助）+ `tests/engine/qwen4exp_moe_test.cpp` + `CMakeLists.txt` 追加 `qwen4exp_moe_selftest`。自测 15/15。
- **G08（`task/G08` @ 05eb4e2）**：`runtime/qwen4exp_kernels_moe.{hpp,cpp}` 追加 `mul_mat_id`（Q4_K 三维专家权重按 id 切片、逐次复用 E05 `gemv_q4_k`）、`moe_swiglu`、`moe_shexp_gate`、`moe_merge` + `engine/qwen4exp_moe.{hpp,cpp}` 追加 `moe_experts`（选中专家 SwiGLU + 共享专家 sigmoid 门 + 按 slot 0..7 累加合并）+ `tests/engine/qwen4exp_moe_test.cpp`（15 → 28 条）。自测 28/28（G07 15 + G08 13）。
- **G09（`task/G09` @ e155990）**：hybrid 总装（40 层混合层序 + 输出头）。`engine/qwen4exp.{hpp,cpp}`（权重分块加载、层/栈/final 执行、会话状态与 `append`、`generate_qwen4exp`）+ `src/qwen4exp_cmd.{hpp,cpp}`（`a04 generate-qwen4exp --model <dir> [--spec <spec.json>] --prompt <text>|--ids <file|-> --max-tokens N [--eos-id] [--max-ctx] [--out]`，JSONL 输出到 stdout、横幅走 stderr，`QWEN4EXP_TOK_MODEL` 可覆盖分词器 GGUF）+ `src/main.cpp` 分派 + `tests/engine/qwen4exp_test.cpp`（7 条合成 + 5 条真模型，共 12 条）+ `CMakeLists.txt` 追加 `qwen4exp_selftest`。真实主模型 prompt "hello" greedy 16 步与 llama-debug `--save-logits` 逐步 oracle 对拍：16/16 步 argmax 一致、logits max_abs 最差 8.64e-4（档 F 阈值 1e-2）、token 序列与 oracle 完全一致；多 token prompt 真模型对拍 T=2（"hello world"，max_abs 7.65e-4）、T=5（"hello world how are you"，max_abs 5.65e-4）同样 argmax 与 token 序列逐 id 一致。自测 `ran=12 failures=0 skipped=0`（真模型用例真跑，模型或 oracle 证据 `.runs/G09/` 缺失则 SKIP）。**G10 硬门：token 序列完全一致（不容差近似）——G10 长生成对拍除 logits 档 F 容差外，必须保留「生成 token 序列与 oracle 完全一致」作为通过前置；任一步 argmax 不一致即判失败、不继续后续步。**
- **G10（`task/G10` @ 7e043be）**：replay —— 新会话 / 切块 / 长生成 ≥128 步 / 取消后状态对拍。`engine/qwen4exp.{hpp,cpp}` 追加 `fork_qwen4exp_session`（会话深拷贝）/ `commit_qwen4exp_session`（checkpoint + 逐 token 重放回滚）+ 一行 G09 移入缺陷修复（SSM state 指针奇偶翻转）；`tests/engine/qwen4exp_replay_test.cpp` + `CMakeLists.txt` 追加 `qwen4exp_replay_selftest`（纳入 ctest，58→59 项）。四条默认验收：① 长生成 128 步 token 序列与 `llama-completion` 参考 128/128 完全一致（硬门）；② 切块逐位一致（5 token [2,3]/[1,3,1] vs [5]；20 token [7,6,7] vs [20]）；③ 取消后状态：commit 回滚 replayed=7（k=3→target=10）续跑逐位一致，cancel@64 全量重放 replayed=65 续 64 步逐位一致；④ 双 prompt 16 步对拍（"hello world" 与中文 CJK prompt，token 序列逐 id 一致）。自测 `ran=8 failures=0 skipped=1`（2051 QSA 路径用例默认 SKIP，`G10_RUN_2051=1` 开启，单次前向 ~40 min，硬门 argmax 一致）。

G09 布线注意（摘自各卡 REPORT）：

- G06：QSA 选中集合的顺序是契约（f32 累加顺序敏感），G09 布线不得重排或去重；尾块 cell 读自身 KV、不钳位（真实位置 ≥ tail_start 的 cell 用自己的下标参与注意力；indexer 池化键对未满块的钳位仅在得分侧）。
- G08：`ffn_{gate,up}_exps` 权重维度口径 `ne=[in, out, n_expert]`（实测 nb=[144, 1152, 589824]），与 E05 `gemv_q4_k` / E06 `gemm_q4_k` 的 [rows=out_dim, cols=in_dim] 行主序逐字节同构，加载后整块传入、按 `id×sliceBytes` 切，无需转置重排；topk 顺序 == MUL_MAT_ID slot 顺序 == 权重与累加顺序（slot 0→7，不排序不去重）。

### H 阶段（访存与编译优化，H01–H07 已合入 main）

- **H01（`task/H01` @ 788d737）**：env 门控 profile 插桩，默认关、零行为变化。新头文件 `runtime/profile.hpp`（`RT_PROFILE_SCOPE("name")` 作用域计时 + `note_submit`/`note_wait` 事件 + `AutoDump` 落盘 JSON）；`runtime/runtime.mm` 在 `QueueSet::submit`/`wait` 记 submit/wait 墙钟与 GPU 时间戳；`engine/qwen4exp*.cpp`、`runtime/qwen4exp_kernels_moe.cpp` 打点 GDN/HC/MoE/索引/注意力/PLE/输出头分项；`src/qwen4exp_cmd.cpp` 阶段作用域 + `cmd.total`。**用法与口径**：`QWEN4EXP_PROFILE=1` 开启，输出 `QWEN4EXP_PROFILE_OUT`（默认 `qwen4exp-profile.json`）；未设时 `Scope` 构造/析构首行即返回、只多一次 `enabled()` 分支（16 步 token 序列 关/开/G09 基线 三方逐 id 一致）。每个分项记 wall/submit/wait/gpu 四个量与提交次数，事件记到当时打开的全体作用域（父含子），顶层分组只用互斥父项、父与子不相加；本 runtime 每个算子 submit 后立即 wait（全程 submits == waits），不把并行时间直接相加。**基线结论**（真实主模型 `--prompt "hello" --max-tokens 128`，N=5 中位数）：decode 每 token 1064.2 ms（范围 1053.3–1241.3），**MoE 专家段 769.0 ms（72.3%）居首**，残差/HC 175.9 ms（16.5%）、稀疏注意力 63.4 ms（6.0%，含 `attn.qsa_loop` 互斥父项）、GDN 43.8 ms（4.1%）、输出头 4.0 ms（0.4%）、PLE 2.0 ms（0.2%）；全局 GPU 时间戳 busy 266.6 ms（25.0%）、wait 中非 GPU 固定开销 750.6 ms（70.5%，平均每次提交 ~144 µs）、submit 编码 39.5 ms（3.7%）；判断为 **dispatch/等待受限，不是带宽受限**（墙钟带宽达成 4.3 GB/s、GPU-only 17.3 GB/s）。张量估算（非实测，与实测分列）：4.625 GB/token（含 `mul_mat_id` 内部拷贝 1.157 GB；权重读 3.273 GB 与 `architecture.md` 一致）、6.752 GFLOP/token。**基线数字表位置**：`.runs/H01/tables.md`（分场景 dec128/pre5/pre64/pre256 分项表与叶表）；完整报告 `.runs/H01/REPORT.md`（含评审修正后的注意力段切分），两者都在非版本化目录 `.runs/`。

- **H02（`task/H02` @ abe30d4）**：pack —— 消除 `mul_mat_id` 的 `copy_w` 重拷。E05 纯追加 `gemv_q4_k_offset`（Q4_K 带 64 位字节偏移的 gemv，既有 `gemv_q4_k` 一行不动）；`mul_mat_id_q4_k` 在 `QWEN4EXP_H02_PACK=1` 时直接按 `id×sliceBytes` 从专家缓冲取切片（不再 `copy_w` 拷切片；`sliceBytes = out_dim×ceil(in_dim/256)×144`，主模型 gate/up 与 down 均 589824），默认关 = G10 路径零变化。开关两态输出**逐位相同**（合成 256 专家 + 真模型 `blk.0.ffn_gate_exps` 实权重 + G10 replay 128 步/16 步 oracle）。**收益**（A/B 配对交替 5 对，10/10 对为负）：dec128 每 token 中位 1562.91 → 805.64 ms（配对差中位 −646.38 ms，−41.4%）；pre64 每 append 中位 48152.58 → 39189.82 ms（−9349.73 ms，−19.4%）；每 token 省 960 次 `copy_w` 同步（submit 5213→4253/token）与 0.566 GB 拷贝读量（读写流量 1.13 GB/token）。观察（如实记录）：开态 `mulmatid.gemv` 段反而变慢（dec128 +44.8 ms/token，切片改为从大权重缓冲冷读），净收益仍为大。新增 `qwen4exp_moe_pack_selftest`（ctest 59→60）：通过 5 / 失败 0 / SKIP 0。报告 `.runs/H02/REPORT.md`、配对表 `.runs/H02/ab-tables.md`。
- **H03（`task/H03` @ 7ad72a7）**：fusion —— HC 五融合候选，各自独立 env 开关、默认全关 = G10 原路径，逐位等价（合成 16 步 logits 逐位 + 真模型 16 步 token 序列 md5 同 G09 基线）。开关与叶分项收益（dec128 配对中位，N=5 对）：`QWEN4EXP_H03_FUSE_HC`（hc down+inject 一次 `rows=hc_lr+hc` gemm + `hc_split_silu` 分段，−51.7 ms/token、提交 −80/token；开时 `FUSE_GATE` 不生效）｜`QWEN4EXP_H03_FUSE_RESNORM`（`hc_combine_norm` 单核两出口：combine + 下一趟 grouped RMSNorm，层内 40 + 跨层 38 次/token，−11.9 ms/token）｜`QWEN4EXP_H03_FUSE_GATE`（down 投影 + silu 单核，F32/Q8_0/BF16，−13.4 ms/token）｜`QWEN4EXP_H03_FUSE_ROPE_CACHE`（pooled rope 按块位置缓存，−24.0 ms/token、pre64 −0.70 s/append，随上下文增长）｜`QWEN4EXP_H03_FUSE_OUTARGMAX`（输出头最大值融合，**负结果**：净 −0.2 ms/token，噪声带内，不建议启用）。端到端 wall 受同机并行基准污染（测量时 H02/H04 在并行跑），只有 ROPE_CACHE 的 wall 5/5 对为负（中位 −41.9 ms/token）；其余候选以叶分项为准，正式胜负留 H07 静机复测。自测 `qwen4exp_hc_selftest` 19/19、`qwen4exp_selftest` 20/20（含 RESNORM xn 逐层观察 160 次逐位比较），ctest 仍 59 项（新用例进既有目标，不新增 target）。报告 `.runs/H03/REPORT.md`、原始表 `.runs/H03/tables.md`。
- **H04（`task/H04` @ 1618c9d）**：tensor —— Metal `simdgroup_matrix<float,8,8>` 新内核（9 个新文件：`runtime/gemm_q4_k_simdgroup.*`、`runtime/gemm_q8_0_simdgroup.*`、`runtime/mul_mat_id_q4_k_simdgroup.*`、`runtime/h04_switch.hpp`、`tests/runtime/h04_simdgroup_{selftest,bench}.cpp`），`QWEN4EXP_H04_SIMDGROUP=1` 时分派（`engine/qwen4exp_hc.cpp` 的 `gemm_apply` Q8_0/Q4_K 分支、`engine/qwen4exp_moe.cpp` 的 `mul_mat_id` 与共享专家），默认关 = 现路径。simdgroup 改累加序 → **不逐位**（档 B 容差、argmax 全同；每元素末位舍入差）。**kernel 级 25 组形状 24 组 GPU 变快**（1.99–6.40×；Q4_K 专家切片 1.99–4.14×、Q8_0 形状受限项 2.99–6.40×），**唯一不赚是输出头**（2048×248320，T=1：368→208 GB/s，0.56×，每 token 约 +1.2 ms，负结果，建议 H07 加形状门控）。**端到端**（配对 A/B）：dec128 每 token 墙钟 1073→940 ms（−12.4%，GPU 271→144 ms、−46.8%）；pre64 append 墙钟 46675→41458 ms（−11.2%，GPU −54.2%）；token 序列与 G10 参考 128/128 逐 id 一致。未覆盖：`gdn.in_proj.gemm_qkv`（直调 `rt::gemm_q8_0`，不经 `gemm_apply`）与 HC ffn 侧 BF16 权重。新增 `h04_simdgroup_selftest`（ctest 60→61）：ran=10 failures=0。报告 `.runs/H04/REPORT.md`。
- **H05（`task/H05` @ bac59f1）**：submit —— 命令合批与减少等待。E02 纯追加 `submitBatch`（`runtime/runtime.hpp` 的 `BatchCommand` + `Submitter::submitBatchOnce` + `QueueSet::submitBatch`：整批编进同一个 command buffer 一个 compute encoder、相邻命令间 buffer 屏障、按缓冲 id 去重只绑一次、一次 commit/回调/wait；既有 `submit`/`submitOnce` 一行不动）。`QWEN4EXP_H05_BATCH=1` 时：MoE `mul_mat_id_q4_k` 每 (token×专家) 的 `copy_x → gemv_q4_k_offset → copy_y` 编进同一批（每批 ≤512 slot；**H05 开隐含 H02 偏移直取切片布局生效**）；`rope_batch` 新内核（多 token/多块一次 dispatch，按头切块每块 ≤65535、同批一次 wait；与 H03 ④ `QWEN4EXP_H03_FUSE_ROPE_CACHE` 同开时缓存路径优先）。默认关 = 现路径零变化。**收益（A/B 配对交替 5 对，机器不静，只信同轮配对差）**：dec128 每 token 中位 1079.99 → 419.75 ms（**−60.5%**，5/5 对为负），submits/token 5212.8 → 1335.1（**−74.4%**），wait−GPU −77.6%；pre64 每 append 中位 44109.8 → 7676.5 ms（**−82.6%**，5/5），submits/append 258,776 → 6,256（**−97.6%**），wait−GPU −97.1%。**正确性**：`h05_submit_selftest` **10/10**（队列级校验/绑定复用/多缓冲链/取消/失败语义 + `mul_mat_id` 六态逐位与峰值 + `rope_batch` 9 组逐位与大 prefill 切块）；16 步 CLI token 序列开关两态逐字节相同 = G09 基线；G10 replay 两态 `ran=8 failures=0 skipped=1`（SKIP 仅 `real_qsa_topk_2051` 耗时门控）。报告 `.runs/H05/REPORT.md`。
- **H06（`task/H06` @ 206b64a）**：grouped —— 跨位置聚合同层专家（基于 H05）。`QWEN4EXP_H06_GROUP=1` 且布局依赖满足（`QWEN4EXP_H02_PACK=1` 或 `QWEN4EXP_H05_BATCH=1`，H05 开隐含 H02）且 tokens ≥ `QWEN4EXP_H06_MIN_TOKENS`（默认 **8**）时：调用侧按 expert_id 稳定排序聚合 ids（`moe.h06.group_plan`），runtime `mul_mat_id_q4_k_grouped` 聚集拷贝 x 行 → 每专家一次多位置 `gemm_q4_k_offset`（E06 纯追加 `gemm_q4_k_offset_{command,commands}`，按 T 切块守 grid ≤65535）→ 散射回原逐 slot 布局 `y[(t*n_used+k)*out_dim+j]` → 原 `moe_merge` 一行不动；整批 `submitBatch`（每批 ≤512 slot）。默认关 = H05/G10 路径零变化。**收益（A/B，A=`H05=1/H06=0`，B=`H05=1/H06=1`，机器不静）**：pre256 每 append wall 40222.1 → 15177.3 ms（**−68.4%**，3/3 对为负）、GPU busy −68.9%；pre64 wall 14381.7 → 10135.4 ms（**−31.5%**，5/5）、GPU busy −69.4%；dec128 强制聚组（`H06_MIN_TOKENS=1`）wall +9.8%（1/3）→ 默认阈值 8 下 T=1 decode 不启用。**正确性**：`h06_grouped_selftest` **7/7**（B3 三硬门：聚组后 down 布局==逐 slot 逐位（含真实维度 in=2048/out=512、in=512/out=2048、T=65/257、尾块 nibble）；engine 全流程逐位；完全重复/完全分散；大形状切块与 grid 守卫；计划拒收；开关矩阵）；G10 replay 两态 `ran=8 failures=0 skipped=1`（128 步硬门 128/128 逐 id 一致）。单 token 内 slot 0→7 累加顺序不变。报告 `.runs/H06/REPORT.md`。
- **开关组合口径（合并卡 `merge-H-20261224d` 集成发现）**：三卡开关默认全关、互不依赖；`QWEN4EXP_H03_FUSE_HC` 的 `rows=hc_lr+hc` 融合 gemm 与 `hc_split_silu` 分段在 H04 开时正常走 simdgroup 分派。**H03 的逐位验收按候选孤立口径**：`qwen4exp_selftest` 的 `h03_synth_*` 逐位断言期间把 `QWEN4EXP_H04_SIMDGROUP` 钉为 0（保存/恢复）——基线路径走 `gemm_apply`，其内核选择受环境里的 H04 开关影响而 simdgroup 不逐位，属外部变量；`QWEN4EXP_H03_FUSE_GATE` 的融合核 `hc_down_silu_*` 没有 simdgroup 版本，与 H04 同开时与基线只差末位（16 步 token 序列一致）。**组合态语义以 token 序列一致为准**：CLI 16 步四态（全关 / 只开 `H03_FUSE_HC` / 只开 `H04_SIMDGROUP` / 两开）token 序列逐 id 一致（= G09 基线）；两开态 `qwen4exp_hc_selftest` 19/19、`qwen4exp_selftest` 20/20。逐位/容差混合组合的取舍与 bisect 归 H07（同开组合无逐位承诺）。
- **组合开关矩阵（合并卡 `merge-H-20261224e`；H05/H06 口径，照各卡报告摘录）**：`QWEN4EXP_H05_BATCH` 与 `QWEN4EXP_H06_GROUP` 默认全关。① `H05=1`：MoE `mul_mat_id` 走合批（profile 作用域 `mulmatid.batch`）+ `attn.rope.*`/`attn.qsa.pooled_rope` 走 `rope_batch`；**隐含 H02 偏移直取布局生效**（`QWEN4EXP_H02_PACK` 取值不再改变行为）。② `H06=1` 单独开：卡层守卫要求 `H02=1` 或 `H05=1`，两者都关时 H06 无效 → 回落主路径（= 全关，`mulmatid.gemv`），不报错、不拒收。③ `H05=1+H06=1`：MoE `mulMatIdQ4K` 首分支 `if (grouped)` → **聚组优先、取代 H05 合批**（`mulmatid.grouped` + `moe.h06.group_plan`）；rope 仍走 H05 批处理；`H06_MIN_TOKENS` 默认 8，T=1 decode 默认不启用 H06（走 H05 路径），T≥8 的 prefill 启用，`H06_MIN_TOKENS=1` 可强制（decode 强制聚组无收益，见 H06 报告）。④ `H02=1+H05=1+H06=1` 同 ③（H05 隐含 H02）。⑤ 其余同开组合**无逐位承诺、也未做专项对拍**，照各卡报告留 H07 bisect：`H05+H04` → MoE 的 `mul_mat_id` 走 simdgroup（不经 H05 合批，H05 只对 rope 生效）；`H06+H04` → MoE 走聚组、共享专家仍走 H04 simdgroup；`H05+H03_FUSE_ROPE_CACHE` → 缓存路径优先（pooled rope 不合批）；`H06` 与 H03 各子项、`H03_FUSE_GATE+H04` 组合未专项对拍；设计稿 §4.1/§4.2 口径：跨候选默认不承诺同开语义，复测变滑或对拍超差逐项 bisect，定位不到的组合作「组合禁用」留反例，由 H07 收口。**本合并卡实测（合并树，32.89 GB 真模型）**：五态组合 16 步 CLI（任务书 ①–⑤；④⑤ 各跑默认阈值与 `H06_MIN_TOKENS=1` 强制两种，共 7 次：全关 / `H05=1` / `H06=1` / `H05=1+H06=1` / `H05=1+H06=1+MIN_TOKENS=1` / `H02=1+H05=1+H06=1` / `H02=1+H05=1+H06=1+MIN_TOKENS=1`）全部 rc=0、token 序列逐 id 一致 = G09 基线 `[11,353,599,264,3377,440,821,220,18,5188,31915,11,353,557,5442,264]`（JSONL md5 同为 `6222ba9f5c925b57a738c812cd66f9f0`）；profile 诊断确认各态实际路径（② `mulmatid.batch`、③ `mulmatid.gemv`、④默认 `mulmatid.batch`、④强制与⑤强制 `mulmatid.grouped`+`moe.h06.group_plan`）；128 步硬门在 `H05=1+H06=1`（默认阈值）、`H05=1+H06=1+MIN_TOKENS=1`、`H02=1+H05=1+H06=1+MIN_TOKENS=1` 三态均 **128/128 逐 id 一致**（= G10 `ref-128.ids.txt`）。
- **H07（`task/H07` @ dbe8d44）**：tune —— 分尺寸候选表 + 留出集复测 + 禁用变慢组合 + V3（H 阶段收官）。新增编排层 `engine/qwen4exp_tune.{hpp,cpp}`（纯标准库，不依赖 Metal 与其它 engine 模块）、数据文件 `engine/qwen4exp_tune_table.json`、`tests/engine/qwen4exp_tune_test.cpp`（`h07_tune_selftest`）与 `a04 generate-qwen4exp --tune <table.json>` / `--tune-ref <jsonl>` / `--tune-report <json>`；`runtime/*` 与各卡实现一行未改，不带 `--tune` 时行为与 G10 路径相同。**候选表**：4 档 `decode_t1`/`prefill_t5`/`prefill_t64`/`prefill_t256`（`combo`/`min_tokens`/`note`）+ `banned` 禁用清单（带数字依据）+ `holdout` 5 条留出集 prompt + `protocol` + `fingerprint`（`spec_md5`=`.runs/G01/qwen4-main.spec.json` 的 MD5 `6eb106dd78d9a1f48aed2c8a5f67e14f`，另记 model/device/built_from/max_ctx）。**档位与 override**：按 prompt token 数选档（精确 1/5/64/256，其它按 log2 距离取最近档、平手取小档）；`QWEN4EXP_TUNE_SIZE`、`QWEN4EXP_TUNE_OFF`/`ON`/`ALL_OFF` 逐项可关/可开（冲突或非法值退出码 2、不碰设备）；生效时把 9 个开关显式写 "1"/"0" + `QWEN4EXP_H06_MIN_TOKENS`。**失配降级与指纹**：组合下前 16 步 token 与全关基线逐 id 对拍，不一致（含提前 EOS）→ 自动全关重跑/回用基线（`fallback=true`，`first_diff` 记首个不一致步；故障注入覆盖 8 分支 + CLI 端到端）；表指纹 `spec_md5` 与 `--spec` 文件 MD5 不符或读失败 → stderr 警告 + 强制全关（`fingerprint_ok=false`）。**推荐组合**：`decode_t1` 与 `prefill_t5` = `H05_BATCH`+`H03_FUSE_HC`+`H03_FUSE_RESNORM`+`H03_FUSE_ROPE_CACHE`；`prefill_t64` 与 `prefill_t256` 再加 `H06_GROUP`+`H04_SIMDGROUP`；`min_tokens`=8（`H02_PACK` 隐含在 H05 内、`FUSE_GATE` 被 HC 吸收、`FUSE_OUTARGMAX` 不赚）。**留出集正式数字（5 条 prompt × N=10 对配对交替；全关 → 推荐；配对差中位、95% 区间、B<A 对数）**：decode EN `ho_dec_en` 1174.9→454.5 ms/token **−60.7%** [−721.0,−706.7] 10/10；decode ZH `ho_dec_zh` 1164.4→450.0 **−61.4%** [−718.7,−709.1] 10/10；prefill t5 `ho_pre5_en` 4084.2→938.9 ms/append **−77.1%** [−3156.4,−3138.9] 10/10；prefill t64 `ho_pre64_en` 48253.3→2923.1 **−94.0%** [−45551.4,−45271.1] 10/10；prefill t256 `ho_pre256_zh` 205479.1→11316.3 **−94.5%** [−200699.1,−193087.1] 10/10；B 全部 rc=0、`fallback=false`、token 序列与 A 逐 id 相同。**消融（N=5 对，pre64 逐项去掉推荐组合中的一项）**：H05+H06 为主力（`rec−H06_GROUP` 41712.9 ms、`rec−H05_BATCH` 41922.8 ms，缺一即从 −94.0% 退到 −13% 档，约 14.3×）；`rec−H04_SIMDGROUP` +169.2 ms（+5.8%，t256 复测 +5.6%）、`rec−H03_FUSE_ROPE_CACHE` +88.8 ms（+3.0%）、`rec−H03_FUSE_RESNORM` +15.0 ms（+0.51%）、`rec−H03_FUSE_HC` +7.3 ms（+0.25%）→ 六项全为正、无拖后腿项；补充 t5 三项 H03 +0.7%–1.9%、decode `rec−HC` 噪声内（保留）。**banned 清单（6 条，数字依据见表）**：`H03_FUSE_OUTARGMAX@all`（−0.2 ms/token，噪声带内）；`H06_GROUP+H05_BATCH@decode_t1(强制MIN_TOKENS=1)`（wall +9.8%）；`H06_GROUP+H05_BATCH@prefill_t5(强制MIN_TOKENS=1)`（仅 2/3 对为负，噪声内）；`H04_SIMDGROUP+H05_BATCH@T<8(H06未激活)`（变慢组合：H04 分支优先于 H05 合批，decode 单跑 21.0 s vs H05 13.3 s）；`H04_SIMDGROUP+输出头形状(T=1,2048x248320)`（0.56×）；`H06_GROUP` 单开（空开关，无 H02/H05 时不生效）。**bisect**：185/185 组合前 8–16 步 token 序列与全关基线逐 id 一致（decode_t1 58、prefill_t5 58、prefill_t64 43、prefill_t256 26；含 H04×H03 等无逐位承诺组合；t256 非 H05 两两组合未逐对筛）。**自测/门禁**：`h07_tune_selftest` **10/10**（含 18 类非法表拒收、8 分支失配降级故障注入、MD5 指纹比对）；合并卡 `merge-H-20261225` 门禁：干净构建 0 warning、ctest `-E matbench` 64/64、pytest 706/35、`--tune` CLI 冒烟（见合并证据 `.worktrees/integration/.runs/merge-H-20261225/evidence.txt`）。报告 `.runs/H07/REPORT.md`（V3 四分类见 §6，未验证项 §8，复现命令 §9，N1–N10 处置 §10）。

### I 阶段（多位置验证与预测，I01–I07 全部合入 main，I 阶段实现完成）

- **I01（`task/I01` @ e56a370）**：transaction —— 逐状态类型临时分支。`engine/qwen4exp.{hpp,cpp}` 追加 `branch_qwen4exp_session` / `accept_qwen4exp_session` / `discard_qwen4exp_session`（位掩码 `kQwen4expState{Kv,Ssm,Conv,Indexer,Sample,All}`，默认 0 = G10 现行为零变化；有活动分支时 `fork`/`commit` 拒收）。五状态各自独立分支：KV/indexer 按位置 COW（分支零拷贝，discard 清 `[分支点, high-water)` 行）；SSM/conv 分支时快照活跃缓冲一份（discard 写回两块 ping-pong 缓冲并恢复 cur，找茬 B1 修复）；sample 记分支点 position/tokens_seen（O(1) 重算截断）。单次 `branch(All)` 峰值增量 63.1 MiB（66,158,592 B = SSM 60 MiB + conv 3.1 MiB；多会话线性叠加）。`qwen4exp_txn_selftest` **17/17**（离线 12 + 真模型 5；含 32 组混合掩码、13 组真模型混合接受；两次重跑逐位）。报告 `.runs/I01/REPORT.md`。
- **I02（`task/I02` @ 8addcf4）**：verifier —— 因果块验证与首个不匹配纠正（贪心先行）。`engine/qwen4exp_verify.{hpp,cpp}`：`verify_draft`（`branch(All)` → 一次 T=k 批量 append → 逐位 argmax 对拍 → `accept(All)` → `commit` 滚动重放到 p+accepted；eos/max_tokens/预算边界与 G10 对齐）、`ScriptedDraftSource`（确定性测试源：全对/部分/全错/空块）、`generate_qwen4exp_spec`（`QWEN4EXP_SPEC=1` 开；关态直接委托 G10 原路径、草稿源零调用）；共享头 `engine/qwen4exp_draft.hpp`（`DraftBlock`/`PromptState`/`DraftSource`）。**硬门**：真模型 128 步投机循环（混合全对/部分/全错注入）vs G10 直接 greedy，token 128/128 逐 id 一致、step_logits 128 行逐位、终态全缓冲逐位；k=2..8 合成 / k=6..8 真模型批量前向与 k 次 T=1 逐位一致、argmax 全一致（k 上限保持 8）。`qwen4exp_verify_selftest` **13/13**（合成 10 + 真模型 3）。报告 `.runs/I02/REPORT.md`。
- **I03（`task/I03` @ 45707dc）**：lookupdraft —— 本会话 token 历史查重草稿源（纯 CPU、只用标准库、不链 runtime/Metal）。`engine/qwen4exp_draft_lookup.{hpp,cpp}`：`LookupDraftSource`（最长后缀 n-gram 匹配，同长取最近一次出现，`max_block` 上界 8，`QWEN4EXP_DRAFT_LOOKUP=1` 开、默认关、关态 `available()==false`）；隐私红线：只读本会话 `PromptState`、接口层拿不到别的会话、候选在验证前不外发（源码扫描 + 编译期/运行期断言）。`qwen4exp_draft_lookup_selftest` **46/46**（含 3000 例穷举参考对拍；找茬 N5 多轮连贯用例后 45→46）。报告 `.runs/I03/REPORT.md`。
- **I04（`task/I04` @ 0ebcdf8）**：mtp —— MTP（nextn）侧车草稿源（v1 单位置，**内联架构**，GGUF 侧车参数化）。`engine/qwen4exp_draft_mtp.{hpp,cpp}`：侧车 GGUF 只读解析 + Q4_0→Q4_1 精确 / Q4_0→Q4_K 有损转换 + 单层 ATTN plan 合成 + nextn 内联步（trunk 前向里顺带跑 blk.40 + nextn 头，写会话 nextn 槽；`draft()` 只读缓存 0.41–1.25 µs）；`Qwen4expSession` 增 nextn 槽（nextn_kv/nextn_indexer/nextn_pending_h/nextn_pred），`append_qwen4exp_session`/`commit_qwen4exp_session` 尾参 `const Qwen4expNextnHook*`（默认 nullptr = 零变化）；开关 `QWEN4EXP_DRAFT_MTP=1` 默认关。找茬后由「每次 draft 重算私有 KV」改为内联（内联开销 29–110 ms/步、约 trunk step 的 4–5%，draft 读取 µs 级）。`qwen4exp_draft_mtp_selftest` **39/39**（合成小侧车逐段对拍 + 拒收负例 + 真侧车/真主模型短/长窗口校准 + 128 步主路径 logits_mismatch=0）。报告 `.runs/I04/REPORT.md`。
- **I05（`task/I05` @ d19438f）**：dflash —— DFlash2 特征提取、块预测与草稿源。`engine/qwen4exp_draft_dflash.{hpp,cpp}`（纯 CPU：config.json + safetensors 加载、concat→fc→hidden_norm 特征投影、上下文 KV、5 层 GQA sliding + 分组卷积 + SwiGLU 块前向、lm_head top-16 + candidate_selector 格点贪心）；`engine/qwen4exp.{hpp,cpp}` 加层导出 `Qwen4expLayerExport{layers, outs_host, outs, raw_outs, count}`（口径 = 各目标层 attention 输入读，按 sglang 参考）与 `output_host`/`output_row_bytes`（复用主模型 lm_head 的 CPU 读取）；开关 `QWEN4EXP_DRAFT_DFLASH=1` 默认关；不混 MTP 状态（自有上下文 KV/anchor，可与 lookup 并存）。真模型 hello 16 步基线一致率 agreement_predicted 4.76%（anchor 16/16）、5-token prompt 21.43%（短上下文基线，供 I07 复测）；CPU 前向约 4 s/步（不做性能结论）。`qwen4exp_draft_dflash_selftest` **49/49**（含独立 numpy 参考对拍、导出与手工 attn 侧 hc_mix 逐位对拍）。报告 `.runs/I05/REPORT.md`。
- **I06（`task/I06` @ a885bdb）**：sampling —— 温度 / top-k / top-p / 随机源 / 投机拒绝校正。`engine/qwen4exp_sampling.{hpp,cpp}`：`TemperatureSampler`/`TopKSampler`/`TopPSampler`/`SpecRejectSampler`（耦合拒绝校正）/`SamplingPipeline`/`RandomSource`，`generate_qwen4exp_sample`（逐步采样参照）与 `generate_qwen4exp_spec_sampling`（投机采样循环）；`verify_draft` 增采样模式（`VerifyMode::Sampling`，原贪心路径逐字未改；`verify_draft` 采样模式要求 `pipeline != nullptr`）；开关 `QWEN4EXP_SAMPLING=1`（只在 `QWEN4EXP_SPEC=1` 时生效，否则仍委托 G10 greedy）。每策略一实例；蒙特卡洛校验拒绝分布、零概率与回退（证明不足回普通采样）；同 seed 同策略采样投机 vs 逐步采样逐位。`qwen4exp_sampling_selftest` **10/10**（含真模型）。报告 `.runs/I06/REPORT.md`。
- **联调（`task/I-int` @ ce9562b，集成分支）**：六卡按 I01→I02→I03→I04→I05→I06 顺序 `--no-ff` 合并（冲突按段并集；唯一集成语义修复：I01 `collectLayerStateViews` 容忍 I04 `attach_session` 尾随追加的 4 个 nextn 槽 → `return r <= s.clear_ranges.size();`，逐层状态视图只消费层数对应范围）。胶水：`engine/qwen4exp_verify.{hpp,cpp}` 增可选 `Qwen4expSpecGlue`（attach_session/hook/prompt_hidden_ptr/export_layers/feed_features/before_draft；默认 nullptr 时与原循环逐位相同）+ `VerifyOptions::{nextn,batch_export}` 纯透传；新驱动层 `engine/qwen4exp_int.{hpp,cpp}` 的 `generate_qwen4exp_spec_integrated`（按 env 显式选源、构造源、装胶水、调 `generate_qwen4exp_spec`）。**开关**：`QWEN4EXP_SPEC=1` 总开关（关态驱动不构造/不加载任何源，直接委托 G10 greedy）；`QWEN4EXP_DRAFT_SOURCE=lookup|mtp|dflash` 显式选源（未设/空/其他 = 无源 → 每轮空块退回单步 == G10；未知非空值 → `InvalidArgument`）；各源自己的开关 `QWEN4EXP_DRAFT_LOOKUP/_MTP/_DFLASH` 仍生效（关 → 不挂胶水、零额外开销）；`QWEN4EXP_MTP_SIDECAR`/`QWEN4EXP_MTP_MODEL_DIR`/`QWEN4EXP_DFLASH_DIR` 可改路径。**接受率观测量**（`Qwen4expSpecStats`：rounds/draft_calls/empty_blocks/drafted_tokens/accepted_tokens/correction_tokens/bonus_tokens/replay_steps/verify_wall_sec + MTP `nextn_fail_count`、DFlash `features_fed`）：真模型 16 步闭环 lookup 长 prompt（72 token）接受率 **71.4%**（10/14，命中 4/7 轮）、lookup hello 0/16（单 token 上下文无重复 4-gram，每轮回退单步，== G10）、mtp hello **23.1%**（3/13，`nextn_fail_count=0`）、dflash France（5 token）**21.7%**（10/46，`features_fed=20==endPos`）。**硬门**：投机 greedy == 无投机逐位（token + step_logits + 终态）——`qwen4exp_int_selftest` 合成 5 条（三源闭环 12 步、dflash anchor 对齐、开关矩阵 9 组 + 未知源拒收）+ 真模型 6 条（lookup hello16、lookup 长 prompt16、mtp hello16、mtp N4 硬门「commit 重放带 hook == 直接 append 带 hook」nextn 状态逐字节、dflash France16、dflash anchor 对齐）= **11/11**。**已知限制**：胶水只挂 I02 贪心循环——`QWEN4EXP_SAMPLING=1` 时采样循环不读 glue（lookup 仍可用；mtp/dflash 空块退回单步采样），采样 × 真实源闭环归 I07；discard 路径的 MTP nextn 槽不恢复（仅 append 失败回退路径；正常 verify 路径由 commit 的 fork 整块恢复，N4 硬门实测）；`a04 generate-qwen4exp` CLI 未接投机路径。报告 `.runs/I-int/REPORT.md`。
- **I07（`task/I07` @ 9ec82cb）**：adaptive —— 截断式接受 + 自适应选择器 + CLI 投机接线（I 阶段收官）。**截断式接受**：`QWEN4EXP_ACCEPT_MODE=truncate`（默认 replay 零变化，只认恰好 `truncate`）——接受 m<k 时不再做 m 次 T=1 全层重放，改为 KV/indexer 清 `[p+m, p+k)` 行 + SSM/conv/PLE 状态段重放（`truncate_qwen4exp_session`；实测 m=0 9–20 ms、m=1 34–56 ms、m=3 58–85 ms；矩阵全部 truncate 格中位 0.014 s、最大 0.489 s），终态与「直接推进 m 步」逐位一致（`qwen4exp_adaptive_selftest`：`synth_truncate_state_gate` k=1/4/8 × m=0/1/2/3/k、`real_truncate_state_gate`、`real_truncate_mtp_state_gate`、`synth_truncate_rope_cache`、`synth_truncate_generate_hard_gate`、`synth_truncate_failure_releases_snapshots` 失败出口快照释放；`qwen4exp_sampling_selftest` 新增 `synth_truncate_sampling_matches_stepwise` 采样 × 截断 3 策略 × 32 步同 seed 逐位）。**自适应选择器**：新 `engine/qwen4exp_adaptive.{hpp,cpp}`——`AdaptiveSelector`（滚动窗口接受率 + 成本模型 → 已确认 token/秒；停用退避/探测恢复/切换迟滞/乐观预筛/关闭基线）与 `AdaptiveDraftSource`（候选 lookup@8/4、mtp@1、dflash@8，按候选 k 裁剪）；`QWEN4EXP_ADAPTIVE=1` 或 `QWEN4EXP_DRAFT_SOURCE=adaptive`；逻辑用例 `adaptive_high_low_high`/`adaptive_low_hit_hysteresis`/`adaptive_switch_margin`/`adaptive_off_when_replay_loses`/`adaptive_cost_model` 两次重跑逐行相同。**CLI 接线**（`src/qwen4exp_cmd.cpp`）：`a04 generate-qwen4exp` 消费 `QWEN4EXP_SPEC/DRAFT_SOURCE/SAMPLING/ACCEPT_MODE/SPEC_K/ADAPTIVE`（`SPEC=1` 走 `generate_qwen4exp_spec_integrated`，`SPEC` 关仍走 G10 原路径、其余 env 不读；`SPEC=1` 时 stderr 打一行观测量汇总），`--tune` 与投机同开（`fallback=0 compared=16 first_diff=-1 detail="match"`）。**对比矩阵 85 格**（5 条留出集 prompt × {off, lookup k=1/4/8, mtp k=1, dflash k=8, adaptive} × {replay, truncate}，H07-tuned 组合为基线；`lookup`/`mtp`/`dflash` 源须同时开各自 `QWEN4EXP_DRAFT_*` 开关）：**85/85 格 token 与关闭格逐 id 一致**。**结论（V 口径四分类摘录，详见 `.runs/I07/REPORT.md` §6）**：① 工程完成——截断式接受、自适应选择器、CLI 接线全部落成并有硬门（截断终态逐位、85/85 格逐 id、CLI 两态 16 步逐 id、`--tune`+投机 `compared=16 first_diff=-1`、自适应切换/停用/恢复用例过、干净构建 0 warning、ctest 72/72、pytest 706/35）；② 性能胜负——**截断路径相对 replay：明确胜**（同 (prompt, source, k) 35 对里 truncate 快 27 对；replay 真正重放 ≥2 步的 22 对中 20 对 truncate 更快、中位 −4.57 s（−11.1%）、最大 −52%；失败重算从 m×0.34–0.5 s 全层重放降为一次 0.01–0.5 s 状态段重放）；**相对 H07-tuned 基线：留出集 5 条 prompt 上没有任何配置显示稳定净胜（负结论）**——单样本噪声内无分辨力（off 自身重测 −26%…+61%，85 格里 11 格相对 off ≥1.0 系 off 首测偏慢的镜像），按结构量三源都够不到盈亏平衡接受率 p*（k=8 0.773、k=4 0.732、k=2 0.800、k=1 无解），高接受率重复 prompt 上 `lookup k=8 truncate + H06_GROUP` 最好只到 −5.6%（单次，噪声内，不记胜负）；③ 未解决限制——采样 × MTP/DFlash 真实源闭环未接线（采样 × 截断已接；采样模式下自适应观测断线、退化为静态首候选）、DFlash 纯 CPU 草稿 ~4 s/次（降到 <~0.3 s 前必亏）、k=1 永不净胜、纠正位仍需一次 T=1 append、自适应成本模型为硬编码常数、单格时序噪声 ±30–60%（V3 正式胜负需独占窗口 ≥10 对配对复测）；④ 主管自验收——材料齐备待主管核验。合并卡 `merge-I7-20261225` 门禁：干净构建 0 error 0 warning、ctest `-E matbench` **72/72**、pytest **706 passed / 35 skipped**、投机 CLI 冒烟（hello 16 步：lookup k=8 truncate、mtp k=1 truncate 均与无投机基线逐 id 一致，mtp 真走截断路径 `truncated_rounds=10 truncate_steps=3`；重复 72-token prompt lookup k=8 truncate `drafted=19 accepted=11 truncated_rounds=2` 逐 id 一致；`--tune` + 投机同开 token 一致 `fallback=0 compared=16 first_diff=-1`；证据 `.worktrees/integration/.runs/merge-I7-20261225/evidence.txt`）。报告 `.runs/I07/REPORT.md`（评审两轮：0 阻断 + 两轮整改：错误路径守卫、截断失败释放快照、采样×截断测试）。
- **开关与口径（合并卡 `merge-I-20261225` 摘录）**：`QWEN4EXP_SPEC`、`QWEN4EXP_DRAFT_LOOKUP/_MTP/_DFLASH`、`QWEN4EXP_SAMPLING` 只认恰好 `"1"`，默认全关；`QWEN4EXP_DRAFT_SOURCE` 只在 `QWEN4EXP_SPEC=1` 时由驱动层消费。**「投机 greedy == 无投机逐位」硬门**：`QWEN4EXP_SPEC=1`（贪心，未开采样）下 token 序列、每步 logits 与终态缓冲必须与 G10 直接 greedy 逐位一致（I02 真模型 128 步硬门 + I-int 三源真模型 16 步闭环；I-int 各条含 `step_logits` 逐位与多轮滚动不变量）。合并卡 `merge-I-20261225` 门禁：干净构建 0 warning、ctest `-E matbench` **71/71**、pytest **706 passed / 35 skipped**、selftest 分项 txn 17 / verify 13 / lookup 46 / mtp 39 / dflash 49 / sampling 10 / int 11、真模型投机冒烟（lookup/mtp 两源 + H07 推荐组合 env 下的投机对拍，证据 `.worktrees/integration/.runs/merge-I-20261225/evidence.txt`）。
- **已知限制（合并卡 `merge-I-20261225` 实测）——rope cache × 投机不兼容：已修复（`task/ifix-ropcache` @ aba3107，`merge-Ifix-20261225` 合入 main）**：原症状——`QWEN4EXP_H03_FUSE_ROPE_CACHE=1` 下 `open_qwen4exp_session` 给每个 Attn 层多分配一块 `h03_pooled_rope` 并紧接 kv/indexer 推进 `clear_ranges`，I01 的 `collectLayerStateViews` 按固定布局（Attn 层 2 项）遍历被层间插入项错位 → `branch_qwen4exp_session` 报「会话状态缓冲布局与 plan 不匹配」（`qwen4exp_int_selftest real` 下 lookup 长 prompt、mtp hello16 FAIL）；I04 `run_nextn` 的合成 view 会话（`h03_pooled_rope*` 为空向量）在 `runAttnBlock` 越界索引 `[0]` 解引用空指针 → `n4` 模式 SIGSEGV。修复（三处 + 新用例）：① `h03_pooled_rope` 是可按块重算的派生加速缓存，不登记 `clear_ranges`（`clear`/`fork`/`commit` 也不整块拷贝/清零）；② `branch`/`accept`/`discard`/`fork`/`clear` 一律把已缓存块数清零（不随分支快照），下一次 append 从块 0 重算，数值与无缓存路径逐位一致；③ `runAttnBlock` 的 rope cache 按 size 守卫（合成会话没有缓存缓冲 → 不走缓存路径）；④ `qwen4exp_int_selftest` 新增 `synth_rope_cache_txn`（cfg4 ATTN 居中；branch/discard、branch/accept、fork 三情形：缓存作废 + 首趟重算 + logits/终态逐位）。验证（`merge-Ifix-20261225` 门禁，合并树 7d30992）：干净构建 0 error 0 warning；ctest `-E matbench` **71/71**；pytest **706 passed / 35 skipped**；红转绿——`QWEN4EXP_H03_FUSE_ROPE_CACHE=1` 单开 `qwen4exp_int_selftest real` **6/6**；H07 推荐 `decode_t1` 组合 env（`H03_FUSE_HC`+`H03_FUSE_RESNORM`+`H03_FUSE_ROPE_CACHE`+`H05_BATCH`）+ `QWEN4EXP_SPEC=1` + `QWEN4EXP_DRAFT_SOURCE=mtp` 下 `qwen4exp_int_selftest real` **6/6**、`n4` 门直跑 **PASS**；`QWEN4EXP_H03_FUSE_ROPE_CACHE=1` 单开无投机 `qwen4exp_selftest` **20/20**；`qwen4exp_int_selftest` 合成 6/6（含新用例 `synth_rope_cache_txn`）。开关默认全关，默认路径不变；证据 `.worktrees/integration/.runs/merge-Ifix-20261225/evidence.txt`。

### J 阶段（上下文与多会话，J01–J06 全部合入 main，J 阶段实现完成）

- **J01（`task/J01` @ 60134b1，基于 `task/I01`）**：pages —— 按需分页 / 引用计数 / 尾页写时复制。`QWEN4EXP_PAGED=1`（默认 0 = 现路径零变化）+ `QWEN4EXP_PAGE_TOKENS`（默认 32；须为 4 的倍数且 ≤ max_ctx；非法值 open 拒收）。`Qwen4expPage`（shared_ptr 引用计数，析构归还 BufferPool）+ 会话页表 `kv_pages[层][页]`/`idx_pages[层][页]`：open 只分配页 0，缺页惰性分配；fork 复制页表 shared_ptr（refs+1，不拷内容）；写共享页前整页 COW（`qwen4exp_paged_writable_page`）；`open/clear/release/append/runAttnBlock/fork/commit/branch/accept/discard` 的 paged 分支。runtime 纯追加：`attention_qsa_{kv_write_paged,prefill_paged,decode_paged}` 三个 MSL 内核（QSA 参数块尾部追加 5 字段，旧字段一行不动）与 `qsa_pool_paged`。B1 修复：discard/accept 复位 high_water 记账、`pairPagedPagesForDiscard`（KV/indexer 同页号页联合 COW）。`qwen4exp_pages_selftest` **13/13**（离线 env/COW/引用计数/txn/内存账本/fork+txn discard/clear 失败注入 + GPU 合成内核 + 真模型 paged vs 非 paged 逐位、T=100 跨 4 页）。报告 `.runs/J01/REPORT.md`。
- **J02（`task/J02` @ fabe4fc）**：prefix —— 同域最长精确前缀匹配与混合状态检查点。`engine/qwen4exp_prefix.{hpp,cpp}`：域分区块 trie（64 token 块、哈希桶 + 冲突兄弟、逐 token 精确比对裁决）、混合检查点（页表 shared_ptr 拷贝 + SSM/conv/PLE 活跃态快照一块缓冲，≈ 60 MiB 池水位）、命中续起（页表共享 + 快照写回 ping-pong + cur + position/tokens_seen=L）；守卫：异租户（domain）、变模板（templ 指纹）、哈希冲突（逐 token 裁决）均不复用。`QWEN4EXP_PREFIX=1` 默认关（关态零变化）；检查点/续起只支持分页会话（非分页拒收，不静默退化）。`qwen4exp_prefix_selftest` **9/9**（离线 5 + 真模型 4：B3 前置门、续起 L=64、续起 L=256）。报告 `.runs/J02/REPORT.md`。
- **J03（`task/J03` @ 6408687）**：eviction —— 无引用回收 / 压力降级 / 可选本地快照。`engine/qwen4exp_evict.{hpp,cpp}`：LRU 检查点驱逐 + 孤儿节点收缩、压力降级三级（`apply_pressure`，水位注入）、可选本地快照（`QWEN4EXP_SNAPSHOT=1` + 域白名单 + 显式声明；双哈希 xxhash64 + FNV-1a、0600/0700、损坏重算、默认不落盘）；开关 `QWEN4EXP_J03_EVICT` / `QWEN4EXP_J03_PRESSURE` / `QWEN4EXP_SNAPSHOT` 默认全关；单 evictor 运行期断言；有引用的活跃状态不可回收。`qwen4exp_evict_selftest` **11/11**（离线 10 + 真模型 1）。报告 `.runs/J03/REPORT.md`。
- **J04a（`task/J04` @ 3776493）**：scheduler 第一卡 —— 可重入块步骤 + 调度骨架。`engine/qwen4exp.{hpp,cpp}`：`appendCore` 拆分（`qwen4exp_run_block` 可重入块步骤，块 = 一次 append；`Qwen4expBlockExecutor` 会话级 Scratch 跨块保持）与 `QWEN4EXP_SCHEDULER=1` 时 `generate_qwen4exp` 把请求交给调度器（默认 0 = 单会话直通路径零变化）；`engine/qwen4exp_scheduler.{hpp,cpp}`：就绪队列 + 单线程调度循环 + 块粒度轮转 + 取消标记 + 块日志。`qwen4exp_scheduler_selftest` ran=12（本卡基线）。
- **J04b（`task/J04b` @ b0f816e）**：策略 —— `QWEN4EXP_SCHED_POLICY=rr|weighted|aging`（加权配额、老化防饿死）、同模型分批（`model`）、TTFT/块日志观测；ran=18。**J04c（`task/J04c` @ cb6d46b）**：分块预填 —— `QWEN4EXP_PREFILL_CHUNK`（默认 0 = 整段 prompt 一块；块间可切换会话；执行器 logits 按块上限建；块边界取消）；ran=18。**J04bc（`task/J04bc` @ 28fed5b）**：J04b × J04c 合并 + 策略×分块组合用例 5 条，ran=29；J-int 补 `sched_resumed_session_prefix`（J02 续起会话进调度器）→ **30**。报告 `.runs/J04/REPORT.md`、`.runs/J04b/`、`.runs/J04c/REPORT.md`、`.runs/J04bc/REPORT.md`。
- **J05（`task/J05` @ a4256c7）**：api —— `src/qwen4exp_serve.{hpp,cpp}` 手写 HTTP/1.1 + SSE 服务，`a04 serve` 子命令（`src/main.cpp` 仅加 `serve` 分派）：健康检查 `/health`、模型列表、聊天 `/v1/chat/completions`（非流式 + SSE：`event: delta/done`、按完整 UTF-8 码点分帧、`: keepalive` 心跳 `QWEN4EXP_SERVE_HEARTBEAT_MS` 默认 10 s）、取消与错误响应、幂等；仅监听 127.0.0.1 独立端口（`--port`）；accept 线程 + HTTP 工作线程池 + 调度线程；断连回收、取消×完成竞态以取消为准、SIGTERM 优雅关停。`qwen4exp_serve_selftest` ran=12（首版）。报告 `.runs/J05/REPORT.md`。
- **联调与接线**：**J-int（`task/J-int` @ 2de5281）** J01→J03→J04bc→J05 合流，唯一集成语义修复：调度器 `submit` 放开 `position>0`（J02 续起会话能进调度器；新会话行为逐字不变）+ `sched_resumed_session_prefix`；**J-wire（`task/J-wire` @ d3ced3b）** 把 J02 前缀 / J03 驱逐接进 serve 会话路径（`src/qwen4exp_serve.{hpp,cpp}` + `src/qwen4exp_prefix_fp.hpp`；`QWEN4EXP_PREFIX=1` 启动即要求 `QWEN4EXP_PAGED=1`，`QWEN4EXP_PREFIX_DOMAIN` 默认域；`a04`/`qwen4exp_serve_selftest` 追加 `engine/qwen4exp_prefix.cpp`、`engine/qwen4exp_evict.cpp`）；serve selftest 12 → 17。报告 `.runs/J-int/REPORT.md`、`.runs/J-wire/REPORT.md`。
- **J06（`task/J06` @ cfa3e7b，J 阶段收官）**：agents —— 共享前缀多 Agent（A 类）与完全不同前缀（B 类）两类负载在真模型 `a04 serve` 上复现（`scripts/j06_agents_load.py`、`scripts/j06_agents_run.sh` 固化）。**硬门**：59/59 个负载请求（A 24 + B 24 + burst 8 + 驱逐 3）响应 token 与「前缀关闭的独立运行」逐 id 一致；A 类首条 computed_new 登记 L=64/128、其余 23 条 resumed_from_checkpoint（seeded=saved=128，累计省 **2944 步 prefill**，占 A 类 24 个请求总 prompt 步数 3626 的 **81.2%**）；B 类 24 个全 computed_new 零命中（异域零共享）；驱逐链三态完整（computed_new → recomputed_after_eviction → resumed）；burst N=8 无饿死（首块 wait_blocks=0..7，rr 界 N−1=7 未突破；TTFT 中位 411.1 s、总墙钟 594.8 s）；并发/串行 token 均与同一份独立参照逐位一致。serve 改动：`/debug/blocks`、`/debug/pressure`（仅 `prefix_enabled` 时存在，开关关 404 = J05 零变化）、续起会话不重复登记同位置；selftest 17 → **21**（+4 条负载级合成回归）。**V 四分类（J06 §10 摘录）**：① 工程完成——J 系各卡 selftest（pages 13、prefix 9、evict 11、scheduler 30、serve 21）全绿、`a04 serve` 入口与负载脚本落成、逐请求核对 59/59；② 性能胜负（观测口径，非正式结论）——步数口径命中收益 A 类 2944 步（81.2%），TTFT 观测 A 类首条 132.7 s → 续起 36.9–39.4 s（−72%），无 ≥10 对配对结论；③ 未解决限制——负载结论在 J 线引擎（未含 H/I 优化）上测得、H07 tune 未接 serve、检查点 ~60 MiB/个且默认不主动驱逐、登记粒度 64 对齐（默认 chunk=0 只有总长 64 倍数才登记，负载统一 `QWEN4EXP_PREFILL_CHUNK=16`）、突发预填 TTFT 随总预填量线性（无短请求 TTFT 有界承诺）、prefix/evict 只在 serve 侧消费（CLI 不读 `QWEN4EXP_PREFIX`）、真模型取消/断连 × 续起未单测、1M 长上下文与 30–60 min 稳定性未跑；④ 主管自验收——材料齐备，建议主管验收通过。报告 `.runs/J06/REPORT.md`。
- **开关与口径（合并卡 `merge-J-20261225` 摘录）**：J 系 env 默认全关：`QWEN4EXP_PAGED`/`QWEN4EXP_PAGE_TOKENS`、`QWEN4EXP_PREFIX`/`QWEN4EXP_PREFIX_DOMAIN`、`QWEN4EXP_J03_EVICT`/`QWEN4EXP_J03_PRESSURE`/`QWEN4EXP_SNAPSHOT`/`QWEN4EXP_SNAPSHOT_DIR`/`QWEN4EXP_SNAPSHOT_DOMAINS`/`QWEN4EXP_J03_QUOTA_BYTES`、`QWEN4EXP_SCHEDULER`/`QWEN4EXP_SCHED_POLICY`/`QWEN4EXP_PREFILL_CHUNK`、`QWEN4EXP_SERVE_*`。`a04 serve` 是唯一消费前缀/驱逐的入口（`a04 generate-qwen4exp` 不读 `QWEN4EXP_PREFIX`）；`PREFIX=1` 依赖 `PAGED=1`（serve 启动即校验）。合并卡 `merge-J-20261225` 门禁（合并树 `9d7be4b`）：干净构建 0 error 0 warning、ctest `-E matbench` **77/77**、pytest **706 passed / 35 skipped**、组合复证（J×全引擎 serve 两请求同前缀续起 + 四开分页/前缀/调度/分块 16 步、I×J 投机 lookup、H×J `--tune`、tune+spec+paged 三者叠加均 token 逐 id 一致）；证据 `.worktrees/integration/.runs/merge-J-20261225/evidence.txt`。

### K 阶段（ANE 调研、重叠与精度实验、场景表、前沿评估、fallback 收官，K01–K06 全部合入，K 阶段完成）

- **K01（ANE 调研，只读；报告 `.runs/K01/report.md`）**：Core ML 枚举到 ANE 设备、ANE 配置可加载并前向无 fallback 报错；草稿块核心算子（matmul / RMSNorm / SiLU·GELU / softmax / topk / gather）经 coremltools 实际转成 MLProgram 成功；但本尺寸固定形状草稿块（[1,2048] → up 6144 → down 2048，FP16）实测 **GPU 最快（≈275–290 µs）、ANE ≈425–431 µs（比 GPU 慢约 1.5×、比 CPU 约 610–645 µs 快约 1.4×）** → ANE 不作为草稿加速的押注方向；`MLComputePlan` 逐层设备归属 API 在 macOS 26 对本模型崩溃，无法逐层证明 ANE 执行每一层（未核实项）。
- **K02（`task/K02` @ 4c81927）**：overlap —— 草稿(k+1) 与 verify(k) 并发（`QWEN4EXP_K02_OVERLAP=1` 开；默认关、不接 `--tune`；关闭时回到现有串行 dflash 路径，token 逐位不变）。**负结论**：dflash 源（CPU 草稿 ≈4.28 s/轮 ≫ verify ≈1.85 s/轮）配对 5 对的 gen_wall 全部更长（中位 36.29→52.28 s，+44%；配对 Δ 中位 +16.64 s），三项成本计入——错分支浪费 17.7 s/次、verify 每轮 +37%（1.85→2.53 s）带宽竞争、同步 join ≈9.8 s/次；命中 0/5（零占位上下文使 anchor 几乎必失）；理想重叠上限 24.43 s 仍比关闭投机的 H07-tuned 基线 6.55 s 慢 3.7×、零成本草稿 14.4 s 仍 2.2× 慢 → **负结论不依赖命中率点估计**。token 硬门：14/14 次运行（off/serial/overlap_s1/overlap_s2）16/16 与 off 逐 id 一致。**给 K06 的 fallback 口径**：dflash 不进默认与候选表，推荐默认仍是投机关闭（G10 / H07-tuned）；重叠关 → 串行 dflash → 再关 `QWEN4EXP_SPEC` 回 G10。报告 `.runs/K02/REPORT.md`。
- **K03（`task/K03` @ d7f93be）**：precision —— 四个精度开关默认全关（`QWEN4EXP_K03_KV_F16` / `QWEN4EXP_K03_IDX_F16` / `QWEN4EXP_K03_SSM_F16` / `QWEN4EXP_K03_HC_F16`），**默认路径一行未改**；f16 存储语义用「写后舍入」位精确模拟（`round_f16` 与硬件 `_Float16` 2000 万+ 位 0 不一致），内存只记落地字节账（缓冲实际仍 f32 分配，真实 f16 带宽收益需改 MSL 内核、不在本卡范围）。**结论表摘录**（「无损/有损观察点」只是 16 步口径的观察点、**不代表批准**；**降质决定留给用户**——卡只列实验，不改默认、不进 tune 表与场景表）：**KV cache f16** 16 步 token 16/16、128 步 argmax 128/128（logits 漂移峰值 3.57，非单调）→ 有损观察点，KV 160→80 MiB（**−80 MiB**）；**indexer f16** 16 步逐位相同（logits 0/0）、128 步 argmax 128/128（step 43 起漂移，末段 1.30）→ 有损观察点，20→10 MiB（−10 MiB）；**SSM state f16** 16 步 16/16 但 128 步仅 76/128（首翻 step 60）→ **有损，不建议**，120→60 MiB；**HC 残差流 f16** 16 步即翻 token（hello 15/16）、128 步 20/128 → **有损（明显），不建议**，常驻 0；**MoE 中间激活 f16** 不可行（无 f16 激活内核，且收益上限低）。合计落地字节账 300→150 MiB（−50%）。基线自检：默认关 128/128 == G10 oracle（`.runs/G10/oracle/ref-128.ids.txt`）、step 32/64/96/127 的 logits max_abs 与 G10 报告一致到 4 位有效数字。`QWEN4EXP_PAGED=1` 与任一 K03 开关同开 → open 拒收（InvalidArgument）。报告 `.runs/K03/REPORT.md`、汇总表 `.runs/K03/tables.md`。
- **K04（`task/K04` @ cabc5c8）**：autotune —— 合并场景选择表 `engine/qwen4exp_scenario_table.json`（4 维 × 2 档 = 16 个场景键 → 配置：`cold_warmup` / `aggressive` / `conservative` / `pressure` / `baseline_fingerprint_mismatch`）+ 场景检测器 + 决策器 `engine/qwen4exp_autotune.{hpp,cpp}` + `runtime/force_baseline.hpp`。**不兼容防护**：表加载静态校验（16 键齐全 + 卡层守卫 R1 `H06_GROUP` 需 `H02_PACK`|`H05_BATCH`、R2 `H04_SIMDGROUP`+`H05_BATCH` 需 `H06_GROUP`、R3 `J03_PRESSURE` 需 `J03_EVICT`；20 个坏表负例全部拒载且不污染输出）与决策层收敛（显式 env 造成的守卫违反强制收敛并记 `repairs`）。**env 优先级**：`FORCE_BASELINE` > 显式 env > 场景表 > 默认基线；`QWEN4EXP_FORCE_BASELINE=1` 是**绝对锚点**（压过场景表与显式 env，全部优化开关关闭；H02–H06、H07 tune、I07 投机、J01 分页、J02 前缀、J04 调度器/分块预填、J03 驱逐·压力·快照在每个开关读取点直接门控）——K06 的 fallback 锚点。**联合指纹** = `spec_md5` + `model` + `tune_table_md5`（H07 tune 表 MD5），任一失配/缺失 → 强制基线（不看表项）。**serve 接线**仅 `QWEN4EXP_AUTOTUNE=1` 时进入（`QWEN4EXP_SCENARIO_TABLE` 可改表路径；启动决策 + 运行期场景键变化重决策，env 层开关只在无活动请求时写入；`GET /health` 出 `autotune` 字段 + stderr 决策日志；默认零变化、无该字段）。自测 `k04_autotune_selftest` **10/10**；真模型 serve e2e 6 配置 80 断言 ALL PASS、CLI 三跑 token 16/16 逐 id 一致（`AUTOTUNE=1 FORCE_BASELINE=1` + 噪声优化 env → `forced_baseline`/all-off、来源全 forced-baseline）。**已知限制**：serve 并发/队列与 J03 策略在启动时固定（运行期不热改，只重写 tune 组合/草稿源 env 且需空闲）；草稿源只落 env、serve 不消费（aggressive 的 lookup 在 serve 无效果）；内存高压场景只在 selftest 覆盖；温度用 loadavg 代理（`load_high=6.0` 经验阈值）。报告 `.runs/K04/REPORT.md`。
- **K05（frontier 评估，只读；报告 `.runs/K05/report.md`）**：五项结论——① **EAGLE**：等条件（训练提案）——本仓已有 hidden 导出、验证器、`DraftSource` 接口，但缺一个比出厂 MTP 头更好的草稿头（现有三源接受率 0.33–0.78，距盈亏平衡 p*≈0.77 只差一档），需训练管线（本仓无）；② **树验证**：等条件（前置：出现留出集接受率稳定 >0.80 的草稿源）——唯一不依赖训练预算的纯工程项，但要动已验收的 I01/I02，且是「放大器不是发动机」，现有源不够时开是浪费；③ **训练预测器**：等条件，与 EAGLE 合并（本质同为「训一个更好的草稿」）；④ **稀疏/低秩**：第 1 类（推理时 KV 稀疏）与 QSA 重叠、已做；第 2 类（训练时低秩/稀疏）改权重/语义，与 G 冻结口径冲突，等条件、并入 K03 授权框架；⑤ **扩散生成**：放弃（与 SSM/ATTN+MoE 自回归架构根本冲突：需换模型 + 放弃 KV cache + 重写状态机）。**训练预算提案**：五项里三项卡在同一前置条件——**本仓没有训练管线**；建议主管在 K 阶段决策是否投入训练预算：若有，EAGLE-3 式草稿头 + 树验证是最该做的两件（EAGLE-3 文献报告 up to 6.5× 加速，是唯一未榨干的杠杆）；若无，诚实结论是现有三源已接近该架构的无训练上限。外部数字来自论文摘要（web_fetch 核对 arXiv），未在本仓模型交叉验证。
- **K06（`task/K06` @ ae8897d）**：fallback —— 逐个关闭候选 / 不可用后端 / 缓存失效 / 资源不足（K 阶段收官）。**产品路径零改动**：只新增 `tests/engine/qwen4exp_fallback_test.cpp`（纯 CPU 合成层叠加态回归，链接真实 `qwen4exp_autotune` / `qwen4exp_tune` / `qwen4exp_draft_lookup` 模块 + `qwen4exp_precision.hpp` / `force_baseline.hpp` 头）与 `CMakeLists.txt` 末尾追加 `k06_fallback_selftest` target，`engine/` / `runtime/` / `src/` 一行未改。**合成回归 `k06_fallback_selftest` 8/8**（`ran=8 failures=0`）：全开叠加态逐个关 9 个开关 → 基线 token 一致（含负对照：不关坏候选吐错 token）、默认全关与 16 场景全扫、tune 指纹失配强制全关 + 警告、8 类坏场景表拒载回默认基线、`runTunedWithFallback` 故障注入 8 分支、草稿源不可用空块单步、池水位 0.699/0.70 边界与 pressure 降级、默认零变化。**真模型故障矩阵 56/56**（CLI 47 + serve 9）：单候选开 9 行、全开叠加态逐个关 9 行、tune 指纹失配、坏场景表（缺键 / 守卫违反）、`FORCE_BASELINE` 压过噪声显式 env、压力水位、前缀驱逐 L1/L3、草稿源不可用、K03 有损观测（HC_F16 在 hello 15/16）逐条复证。**不降质硬门 37/37**：非报错、非 K03 有损观测的全部真模型 16 步 token 逐 id 与各自基线一致（含 `autotune_force_baseline`、`autotune_pressure`、`autotune_prefix_evict` 叠加态）；**明确错误 7/7**（CLI 5 + serve 2：缺场景表 / 坏场景表缺键 / 坏场景表守卫违反 / mtp 缺文件 / dflash 缺目录 / `PAGED`+`K03` 互斥，rc 非零、stderr 含对象与原因）。**K 阶段四分类（K06 收口）**：① 工程完成——K01–K06 全部交付；② 性能胜负——K 阶段无新胜负结论（K01/K05 调研与提案、K02 重叠负结论、K03 精度实验未批准降质、K04 选择表不排名、K06 只证不降质；默认路径与 H07 正式性能结论不变）；③ 未解决限制——真模型矩阵为 16 步贪心 × 4 prompt、J03 压力 L2 未在真模型触发、`pressure` 场景在 serve 启动冷态不生效（并发/队列与 J03 策略启动时固定）、rope cache 跨分支仅 token 级真模型复证；④ 待验收——主管自验收。报告 `.runs/K06/REPORT.md`；评审 `K06-review.md`：通过、0 阻断、非阻断 3 条均为口径/覆盖说明（不要求改）。
- **开关与口径（合并卡 `merge-K-20261226` 摘录）**：K 系 env 默认全关：`QWEN4EXP_K02_OVERLAP` / `QWEN4EXP_K02_SPEC_S`、`QWEN4EXP_K03_KV_F16` / `_IDX_F16` / `_SSM_F16` / `_HC_F16`、`QWEN4EXP_AUTOTUNE` / `QWEN4EXP_FORCE_BASELINE` / `QWEN4EXP_SCENARIO_TABLE`（只认恰好 `"1"`；K03 开关与 `QWEN4EXP_PAGED=1` 互斥）。合并卡门禁（合并树 `11b9947`）：干净构建 0 error 0 warning、ctest `-E matbench` **78/78**（串行 -j1，6831.29 s，无失败无重跑）、pytest **706 passed / 35 skipped**、selftest 分项（`k04_autotune_selftest` 10/10、K02 合成自测 4 条、K03 舍入位精确校验 20069654 位 0 不一致）、组合冒烟（场景表 + `FORCE_BASELINE=1` 16 步 token 逐 id 一致；`QWEN4EXP_K03_KV_F16=1` 16 步一致）；证据 `.worktrees/integration/.runs/merge-K-20261226/evidence.txt`。三卡评审 `K234-review.md`：K03/K04 无阻断、K02 报告门禁口径整改后通过；三卡各自全量 ctest 因并行环境未跑完的部分由本合并卡在静机串行补跑（即本行数字）。
- **开关与口径（合并卡 `merge-K6-20261226` 摘录）**：K06 不新增环境开关；产品路径、默认行为与 K 系 env 默认全关口径不变（同 `merge-K-20261226` 行）。合并卡门禁（合并树 `c67368c`，父提交 622dc6e 与 ae8897d，零冲突纯追加 2 文件 +1431 行）：干净构建 0 error 0 warning、ctest `-E matbench` **79/79**（串行 -j1，6052.03 s，无失败无重跑；含新增 `k06_fallback_selftest`（ctest #79））、pytest **706 passed / 35 skipped**、`k06_fallback_selftest` 单跑 **8/8**（`ran=8 failures=0`）、真模型冒烟（`QWEN4EXP_FORCE_BASELINE=1` + 噪声优化 env 16 步 token 与全关基线逐 id 一致）；证据 `.worktrees/integration/.runs/merge-K6-20261226/evidence.txt`。**K01–K06 全部合入 main，K 阶段完成**。

## 从零开始

从干净克隆走到「16 步生成 + `a04 serve` 冒烟」的最短路径。每条命令后的「预期」是 2026-12-26 在干净克隆（`env -i` 清洗环境、无 `.runs/`）实测的结果，完整记录见 `.runs/L01/REPORT.md`。

### 前置

- macOS arm64（Apple Silicon）；Xcode 命令行工具：`xcode-select --install`（提供 Apple clang 等）。
- `cmake` ≥ 4.4.2、`ninja`（`brew install cmake ninja`；实测 cmake 4.4.2 / ninja 1.13.2）；构建类型 `Release`。
- `python3`（实测 3.15.2；`gguf.spec_export` 只用标准库）。跑 pytest 另需 `pytest`（实测 9.2.0）与 `numpy`（实测 2.5.5）；ctest 里的 Python 项在 configure 时取 PATH 上的 `pytest`。
- `curl`（serve 冒烟用）。

### 1. 克隆与构建

```sh
git clone https://github.com/goodjin/apple-inference.git apple-inference
cd apple-inference
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # 预期：-- A04 toolchain: id=AppleClang version=21.0.0.21000101 system=Darwin build=Release
cmake --build build --parallel 2                           # 预期：末尾 [435/435] Linking CXX executable k06_fallback_selftest；约 2m19s，0 warning
build/a04 --version                                        # 预期：compiler id AppleClang / compiler version 21.0.0.21000101 / target system Darwin / build type Release
```

构建与测试的完整说明见下节「构建与测试」。

### 2. 模型目录

模型权重不随仓库分发，放在任意目录，下文写作 `<MODEL_DIR>`（作者机路径 `/Users/good/local-ai/models/qwen4-35b-a3b-gguf`，别的机器换成自己的目录）。目录内容：`Qwen4-35B-A3B-Q4_K_M-0000{1,2,3}-of-00003.gguf` 三分片 + `mmproj-Qwen4-35B-A3B-Q8_0.gguf` + `mtp-Qwen4-35B-A3B-Q4_0.gguf` + `README.md` + `models/` 元数据（真模型用例与 16 步基线按这组文件名找权重）。目录里**没有** `spec.json`，要先导出（下一步）。

### 3. 导入：导出 spec.json

`generate-qwen4exp` 与 `serve` 的 `--spec` 缺省是 `<MODEL_DIR>/spec.json`，没有它直接退出 2（`spec.json 不存在: ...`）。先导出：

```sh
mkdir -p .runs/G01
python3 -m gguf.spec_export <MODEL_DIR> --out .runs/G01/qwen4-main.spec.json
# 预期：stdout 摘要 {"ok": true, ..., "model_label": "Qwen4-35B-A3B-Q4_K_M", "architecture": "qwen4exp", "tensor_count": 882, "shard_count": 3}，约 12 s
#       产物 230,624 B，md5 6eb106dd78d9a1f48aed2c8a5f67e14f（也是场景表 / 候选表表头的 spec_md5）
```

导出到 `.runs/G01/qwen4-main.spec.json` 是约定位置（ctest 的真模型 spec 用例默认读它）。放在别处时：CLI 用 `--spec <该文件>`；测试用 `G01_SPEC=<该文件>`（见第 6 步）。

### 4. 生成示例（16 步贪心）

```sh
build/a04 generate-qwen4exp --model <MODEL_DIR> --spec .runs/G01/qwen4-main.spec.json \
  --prompt hello --max-tokens 16 --out .runs/gen-hello-16.jsonl
# 预期（约 27 s，stdout 为空，stderr 两行）：
#   g09: weights loaded: 32886810624 bytes (32.89 GB), chunk cap = min(maxBufferLength, 2GB) = 2147483648 bytes
#   a04 generate-qwen4exp: gen source=off accept_mode=- k=0 emitted=16 finish=length generate_wall=20.9
```

`--out` 写 17 行 JSONL：16 行 `{"step":0,"token":11}` … `{"step":15,"token":264}` 加 1 行 usage；token 序列固定为 `[11,353,599,264,3377,440,821,220,18,5188,31915,11,353,557,5442,264]`（文件 md5 `6222ba9f5c925b57a738c812cd66f9f0`，逐 id 等于 G09 oracle 与 G10 ref-128 前 16 步）。全部参数见 `build/a04 generate-qwen4exp --help`（`--ids <ids.txt|->` 代替 `--prompt`、`--eos-id`、`--max-ctx`、`--tune <table.json>` 等）。

### 5. 启动接口：`a04 serve`

```sh
build/a04 serve --model <MODEL_DIR> --spec .runs/G01/qwen4-main.spec.json --port 18317 &
# 预期：stderr 依次 a04 serve: listening on http://127.0.0.1:18317 (model=Qwen4-35B-A3B-Q4_K_M max_ctx=4096) → g09: weights loaded: ... → a04 serve: ready (...)；约 6.5 s 后 /health 返回 200
curl -s http://127.0.0.1:18317/health          # 预期：{"status":"ok","model":"Qwen4-35B-A3B-Q4_K_M",...,"max_queue":8,"max_concurrent":2,"max_ctx":4096,...}
curl -s http://127.0.0.1:18317/v1/models       # 预期：{"object":"list","data":[{"id":"Qwen4-35B-A3B-Q4_K_M","object":"model","owned_by":"local","context_length":4096,...}]}
curl -s -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-Q4_K_M","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"stream":false}' \
  http://127.0.0.1:18317/v1/chat/completions
# 预期：choices[0].message.content "bot: hi there"，token_ids [6132,25,15131,1017]，finish_reason "length"，HTTP 200
kill -TERM %1                                  # 或 kill -TERM <pid>；预期：stderr 尾行 a04 serve: shutting down (stop accepting, cancel active, drain)，rc=0，端口释放
```

请求体约定（贪心-only 本地服务）：

- 顶层只接受 `model`、`messages`、`max_tokens`、`stream`、`request_id`（仅 `QWEN4EXP_PREFIX=1` 时另有可选 `domain`）；其它字段（如 `temperature`）一律 400 `unsupported_parameter`；`model` 不在列表 → 404 `model_not_found`。
- `messages[]` 每项只接受 `role` 与 `content`，按 `role: content\n` 逐条拼成 prompt（上例 prompt 是 `user: hello\n`，所以 token 与 CLI `--prompt hello` 不同）。
- `stream: true` → `Content-Type: text/event-stream`：每 token 一条 `event: delta`（`data: {"request_id","index","token_id","text"}`），最后 `event: done`（`token_ids`、`finish_reason`、`usage`）；`token_ids` 与非流式响应的 `token_ids` 逐 id 一致。
- 只监听 `127.0.0.1`（`QWEN4EXP_SERVE_HOST` 也只接受 `127.0.0.1`）；端口、并发、队列等参数与 env 默认值见 `build/a04 serve --help`（`--port` 缺省 8317）。
- 其它错误路径：未知路径 → 404 `not_found`；`POST /health` → 405 `method_not_allowed`。

### 6. spec 门控（无 spec 的干净克隆上 ctest 怎么表现）

`.runs/` 不入库。需要真模型 spec 的用例按「文件存在才跑」门控：

- 约定路径 `.runs/G01/qwen4-main.spec.json`（第 3 步导出到那里即可）。`qwen4exp_plan_selftest`、`k04_autotune_selftest`、`k06_fallback_selftest` 默认读它；`h07_tune_selftest` 在文件存在时才比对候选表指纹（缺文件照跑）。
- `G01_SPEC=<路径>` 覆盖 spec 路径；`G01_RUN_REAL=1` 强制要求存在（缺文件算 FAIL），`G01_RUN_REAL=0` 强制跳过。
- 缺文件时：`qwen4exp_plan_selftest` 的 `real_spec_main_model` 1 条 SKIP（其余 28 条照跑）；`k04_autotune_selftest` 的 `k04_shipped_table` 1 条 SKIP（其余 9 条照跑）；`k06_fallback_selftest` 依赖真 spec 指纹的 6 条（T1、T3–T7）SKIP（T2、T8 照跑）。三者均打印 `SKIP` 行并退出 0，ctest 记 Passed、不 FAIL。
- 其它真模型用例的门控（`D0x_RUN_REAL`、`G10_RUN_2051`、`G09_MODEL_DIR` / `G10_MODEL_DIR` / `G09_SPEC` / `G10_SPEC` 等 `<前缀>_MODEL_DIR` / `<前缀>_SPEC` 覆盖）见「真模型用例怎么开」。

## 构建与测试

### 构建（A04 起）

前置：macOS arm64 + Xcode 命令行工具（`xcode-select --install`，提供 Apple clang）；`cmake` ≥ 4.4.2 与 `ninja`（`brew install cmake ninja`）；跑 ctest 的 Python 项需要 configure 时 PATH 上有 `pytest` 与 `numpy`（缺了这两项会在 `c01_corpus_pytest` / `c02_metrics_pytest` 报错，见「Python 测试」）。

工具链（构建时实测，记录在 `.runs/a04_test_run.log`）：

- Apple clang `21.0.0.21000101`
- CMake `4.4.2`，生成器 Ninja
- 目标系统 `Darwin`，构建类型 `Release`

命令：

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
```

`src/build_info_config.hpp.in` 里的 `@A04_*@` 占位符由 CMake 在配置时用真实工具链值替换。若替换失败、或占位符残留，`CMakeLists.txt` 直接中止配置，`build_info.cpp` 也会拒绝返回空身份——宁可构建失败，也不产出一份不可核验的身份。

### 一键离线测试（A04 入口）

```sh
./scripts/run_offline_tests.sh
```

脚本从零配置、构建、跑离线单测、跑一正一负 CLI 检查，并用 `ctest` 复核仓库声明的测试。全程无联网、无安装、无设备。每条命令和退出码都写进 `.runs/a04_test_run.log`。

每次运行使用一个本次专属的新构建目录（`build/a04-offline-<pid>`），不删固定目录、不 `rm -rf` 固定路径；若该路径已存在且不是本工作区内的真实目录，脚本直接拒绝，避免符号链接被跟随覆盖外部文件。`.runs/` 整个目录为非版本化运行目录，不入版本库，复跑不会弄脏工作区。

### 退出码约定

定义在 `src/exit_codes.h`，CLI 与测试共用同一张表：

| 码 | 含义 |
|---|---|
| 0 | 正常 |
| 2 | 非法用法（未知选项） |
| 3 | 运行时错误 |
| 4 | 测试失败 |
| 5 | 没有跑任何测试（空测不算通过） |
| 6 | 自测模式无用例 |

一正一负：`a04` 无参 → 退出 0；`a04 --definitely-not-an-option` → 退出 2。两者不同，可区分。

### ctest（C++ 与离线套件）

```sh
cmake -S . -B .runs/full-build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build .runs/full-build --parallel 2
ctest --test-dir .runs/full-build -E matbench --output-on-failure
```

`-E matbench` 排除 B06 的 GPU 基准自测；其余 79 个用例（A04×2、A05×2、B04、B05、C01/C02/C03 语料/指标/适配器 pytest、D01–D07 各套件、E01–E07 七个运行时自测、F01 IR 自测、Q4_1 gemm 自测、Q4_1 gemv 自测、F02 planner 自测、F04 attention 自测、F03 plan 自测、F05 KV 自测、F06 dense 单层/堆叠/final 自测、F07 greedy 自测、F08 切分一致性自测、G00-tok 分词器自测、G01 层描述表自测、G02 HC 自测、G02 PLE 自测、G03 GDN 自测、G05 QSA 自测、G06 QSA 稀疏注意力自测、G07 MoE 自测、G04 GDN 递推自测、G08 MoE 专家自测、G09 总装自测、G10 replay 自测、H02 pack 自测、H04 simdgroup 自测、H05 submit 自测、H06 grouped 自测、H07 tune 自测、I01 txn 自测、I02 verify 自测、I03 lookup 自测、I04 mtp 自测、I05 dflash 自测、I06 sampling 自测、I-int 联调自测、I07 adaptive 自测、J01 pages 自测、J02 prefix 自测、J03 evict 自测、J04 scheduler 自测、J05 serve 自测、K04 autotune 自测、K06 fallback 自测）应全部通过。合入 H01（profile 插桩，默认关）后为 59 项（插桩不新增测试）；合入 H 阶段批一（H02、H03、H04）后为 61 项（新增 `qwen4exp_moe_pack_selftest`、`h04_simdgroup_selftest`；H03 新用例进既有 `qwen4exp_hc_selftest` / `qwen4exp_selftest`；注册总数 62，`-E matbench` 排除 `matbench_selftest`）；合入 H 阶段批二（H05、H06）后为 63 项（新增 `h05_submit_selftest`、`h06_grouped_selftest`；注册总数 64，`-E matbench` 排除 `matbench_selftest`）；合入 H 阶段收官卡 H07（tune）后为 64 项（新增 `h07_tune_selftest`；注册总数 65，`-E matbench` 排除 `matbench_selftest`）；合入 I 阶段集成分支（I01–I06+联调）后为 **71 项**（新增 `qwen4exp_txn_selftest`、`qwen4exp_verify_selftest`、`qwen4exp_draft_lookup_selftest`、`qwen4exp_draft_mtp_selftest`、`qwen4exp_draft_dflash_selftest`、`qwen4exp_sampling_selftest`、`qwen4exp_int_selftest` 七个；注册总数 72，`-E matbench` 排除 `matbench_selftest`）；合入 I07（adaptive）后为 **72 项**（新增 `qwen4exp_adaptive_selftest`；注册总数 73，`-E matbench` 排除 `matbench_selftest`）；合入 J 阶段整栈（J01–J06，`merge-J-20261225`）后为 **77 项**（新增 `qwen4exp_pages_selftest`、`qwen4exp_prefix_selftest`、`qwen4exp_evict_selftest`、`qwen4exp_scheduler_selftest`、`qwen4exp_serve_selftest` 五个 target；注册总数 78，`-E matbench` 排除 `matbench_selftest`）；合入 K 阶段三张实现卡（K02/K03/K04，`merge-K-20261226`）后为 **78 项**（新增 `k04_autotune_selftest` 一个 target；注册总数 79，`-E matbench` 排除 `matbench_selftest`）；合入 K 阶段收官卡 K06（`merge-K6-20261226`）后为 **79 项**（新增 `k06_fallback_selftest` 一个 target；注册总数 80，`-E matbench` 排除 `matbench_selftest`）。

`runtime_e06_selftest` / `runtime_e07_selftest` 的部分用例走系统临时目录；若 `TMPDIR` 指向不存在的目录，先建目录再跑（`mkdir -p "$TMPDIR"`）。

### Python 测试

用 PATH 上的 `python3`（需 `pytest`；数值用例另需 `numpy`；实测 python3 3.15.2 / pytest 9.2.0 / numpy 2.5.5）。ctest 的 `c01_corpus_pytest` / `c02_metrics_pytest` 是 configure 时从 PATH 找到的 `pytest` 可执行文件，不是这里的 `python3 -m pytest`；两者跑的是同一批用例（历史记录里的 `/Users/good/local-ai/envs/qwen3.8/bin/python` 只是作者机当时的环境，换机器不必照抄）。

```sh
# D 阶段套件（2026-12-21 实测：612 passed, 32 skipped；32 条全是真模型用例，按门控分布：D07 16、D02 5、D04 4、D01 3、D05 4）
python3 -m pytest tests/test_gguf -q -p no:cacheprovider

# 2026-12-22 合入 F 前置卡后：默认 633 passed, 35 skipped；
# F_PRE_SPEC_RUN_REAL=1 时 636 passed, 32 skipped（多出 4 条真模型 spec 导出用例）
python3 -m pytest tests/test_gguf -q -p no:cacheprovider

# 2026-12-23 合入 G 阶段首批 3 张卡后：703 passed, 35 skipped
# 2026-12-23 合入 G 阶段第二批 4 张卡后：706 passed, 35 skipped
# 2026-12-24 合入 G 阶段第三批 3 张卡（G04、G06、G08）后：706 passed, 35 skipped（不变）
# 2026-12-24 合入 G 阶段收尾卡 G10（replay）后：706 passed, 35 skipped（不变）
# 2026-12-24 合入 H 阶段首卡 H01（profile 插桩）后：706 passed, 35 skipped（不变）
# 2026-12-24 合入 H 阶段批一（H02、H03、H04）后：706 passed, 35 skipped（不变）
# 2026-12-24 合入 H 阶段批二（H05、H06）后：706 passed, 35 skipped（不变）
# 2026-12-25 合入 H 阶段收官卡 H07（tune）后：706 passed, 35 skipped（不变）
# 2026-12-25 合入 I 阶段集成分支（I01–I06+联调）后：706 passed, 35 skipped（不变）
# 2026-12-25 合入 I07（adaptive）后：706 passed, 35 skipped（不变）
# 2026-12-25 合入 J 阶段整栈（J01–J06，merge-J-20261225）后：706 passed, 35 skipped（不变）
# 2026-12-26 合入 K 阶段三卡（K02/K03/K04，merge-K-20261226）后：706 passed, 35 skipped（不变）
# 2026-12-26 合入 K 阶段收官卡 K06（merge-K6-20261226）后：706 passed, 35 skipped（不变）
# （缺非版本化 dump 文件 .runs/G00-pre/hello-world.out 时是 702 passed, 36 skipped：
#   G00-pre 的「两位置 PLE 真值交叉」用例按文件存在与否门控；
#   缺 .runs/G00-oracle-g4/logs/gen-clean.out（G00-oracle-g4 整图 dump）时，
#   G02 的真 GGUF 切片/真值对拍 3 条按文件存在与否门控跳过 → 703 passed, 38 skipped；
#   ctest 的 qwen4exp_qsa_selftest 的 dump 真值锚点默认读仓库根 .runs/G05/qsa-multitok.out，
#   可用环境变量 G05_QSA_DUMP 覆盖；dump 文件不存在时该用例 SKIP（记 17 通过 + 1 跳过））
python3 -m pytest tests/test_gguf -q -p no:cacheprovider

# F06 小模型逐层参照套件（2026-12-22 实测：4 passed）
python3 -m pytest tests/engine -q -p no:cacheprovider

# C 阶段与 D03 套件（2026-12-21 实测：220 passed, 2 skipped）
python3 -m pytest tests/adapters tests/test_metrics tests/test_limits tests/test_tokenizer -q
```

## 真模型用例怎么开

真模型用例默认跳过，按卡设环境变量后才会跑（缺模型文件仍会跳过，不联网、不装、不加载权重之外的东西）：

| 环境变量 | 覆盖内容 |
|---|---|
| `D01_RUN_REAL=1` | 真模型只读解析冒烟（主模型三分片 + mtp sidecar） |
| `D02_RUN_REAL=1` | 各量化类型真模型首块抽查 |
| `D03_RUN_REAL=1` | 真模型词表只读冒烟 |
| `D04_RUN_REAL=1` | ModelSpec 真模型绑定 |
| `D05_RUN_REAL=1` | 输入嵌入 / PLE 逐行取数真模型抽查 |
| `D07_RUN_REAL=1` | inspect 接真模型导入链 |
| `G10_RUN_2051=1` | 开启 `qwen4exp_replay_selftest` 的 2051 QSA 路径用例（n_kv>2051，单次前向 ~40 min，默认 SKIP；模型或 `.runs/G09`、`.runs/G10` oracle 证据缺失时真模型用例也 SKIP） |
| `G01_SPEC=<路径>` / `G01_RUN_REAL=1` | 改真模型 spec 路径（默认 `.runs/G01/qwen4-main.spec.json`）/ 强制要求它存在（缺文件算 FAIL；`=0` 强制跳过；缺文件默认 SKIP，见「从零开始」第 6 步） |

模型路径：pytest 的真模型用例把模型目录写死为作者机路径 `/Users/good/local-ai/models/qwen4-35b-a3b-gguf`（目录里没有 `spec.json`，真模型 spec 用例要先导出到 `.runs/G01/qwen4-main.spec.json`，或设 `F_PRE_SPEC_RUN_REAL=1` 让用例自己导出到临时文件）；C++ 自测（G09/G10 及 I/J 系真模型用例）的默认模型目录是 `$HOME/local-ai/models/qwen4-35b-a3b-gguf` 或作者机路径，可用 `<前缀>_MODEL_DIR`（如 `G09_MODEL_DIR`、`G10_MODEL_DIR`、`J02_MODEL_DIR`）与 `<前缀>_SPEC` / `G09_SPEC` / `G10_SPEC` 覆盖；`a04` 的 CLI 与 serve 用 `--model <dir>` 显式指定。示例：

```sh
D04_RUN_REAL=1 python3 -m pytest tests/test_gguf/test_spec_real.py -q
```

调试 ctest 的 Python 项时，不要把仓库克隆在会向上继承到外部 `pytest.ini` 的目录里（例如 `/tmp` 下若有别人留下的 `pytest.ini`），否则 pytest 会把它当 rootdir 配置去解析 `addopts`。

五个真模型门控全开（D01/D02/D04/D05/D07_RUN_REAL）时 `tests/test_gguf` 为 644 passed, 0 skipped（2026-12-21 实测）。

## 还没有什么

- 服务入口与收口验证——spec.json 导出器、Q4_1 gemm/gemv 内核、逐层参照期望、IR 图与校验器、planner、attention、Plan 与 compile 子命令、KV 会话、F06 逐层接通、`a04 generate` 与 F08 切分一致性测试（F 阶段 14 张卡）与 G 阶段 12 张卡（G00-pre、G00-tok、G01–G10）与 H 阶段首卡 H01（profile 插桩）与 H 阶段批一三张卡（H02 pack、H03 fusion、H04 tensor）与 H 阶段批二两张卡（H05 submit、H06 grouped）与 H 阶段收官卡 H07（tune：候选表、留出集复测、禁用变慢组合）与 I 阶段七卡及联调（I01 transaction、I02 verifier、I03 lookupdraft、I04 mtp、I05 dflash、I06 sampling、I07 adaptive（截断式接受 + 自适应选择器 + CLI 投机接线）、联调胶水与闭环测试）与 J 阶段七卡及联调/接线（J01 pages、J02 prefix、J03 eviction、J04a/b/c scheduler、J05 api（`a04 serve`）、J-wire、J06 agents 负载）已合入；K 阶段 K01–K06 全部合入，K 阶段完成（K01 ANE 调研与 K05 frontier 评估报告在 `.runs/K01`、`.runs/K05`；K02 重叠负结论、K03 精度实验四开关默认关、K04 autotune 场景表 + `FORCE_BASELINE` 锚点、K06 fallback 故障矩阵 + 不降质硬门已合入 main，报告在 `.runs/K02`–`.runs/K06`）；H 阶段 H01–H07 全部合入，H 阶段实现完成（验收口径见 `.runs/H07/REPORT.md` §6，主管自验收）；I 阶段 I01–I07 全部合入，I 阶段实现完成（验收口径见 `.runs/I07/REPORT.md` §6，主管自验收）；J 阶段 J01–J06 全部合入，J 阶段实现完成（验收口径见 `.runs/J06/REPORT.md` §10，主管自验收）；投机路径入口：`a04 generate-qwen4exp` CLI 消费 `QWEN4EXP_SPEC/DRAFT_SOURCE/SAMPLING/ACCEPT_MODE/SPEC_K/ADAPTIVE`（`--tune` 与投机同开）；服务入口：`a04 serve`（仅 loopback 独立端口；前缀/驱逐开关默认全关）；F 阶段收口（真模型端到端验证与优化效果估算）、G 阶段收口验收待做。
- 性能结论——B 阶段的复测与正式测量欠账等机器空闲；H01 只给了基线分项占比与张量估算（非优化对照）；H02（逐位等价 + 配对 A/B）、H03（叶分项）、H04（档 B 容差 + 配对 A/B）、H05（逐位等价 + 配对 A/B）、H06（逐位等价 + 配对 A/B）已给出各自对照结论；H02–H06 各卡 A/B 都在机器不静时测得（只信同轮配对差）；H07 在独占静机窗口用 5 条留出集 prompt × N=10 对配对交替复测：四档推荐组合对 G10 全关 decode EN −60.7% / decode ZH −61.4% / prefill t5 −77.1% / t64 −94.0% / t256 −94.5%（10/10 对为负，95% 区间排除零），pre64 逐项消融 H05+H06 为主力、六项全为正无拖后腿项；H 阶段性能结论已按 V3 正式口径（≥10 对）给出；I 阶段各卡为功能/正确性卡，不做性能结论（接受率、verify_wall 等只是观测量）；I07 按 V3 复测（留出集 5 条 × 85 格 + 补充 7 格）：截断式接受相对 replay 明确胜（重放 ≥2 步的 22 对中 20 对更快、中位 −11.1%、最大 −52%），相对 H07-tuned 基线留出集无净胜（负结论：单样本噪声内无分辨力，三源接受率均够不到 p*≈0.77，高接受率重复 prompt 上 `lookup k=8 truncate + H06_GROUP` 单次 −5.6% 不记胜负；正式胜负需独占窗口 ≥10 对配对复测）。

## 已知局限

- D04 独有张量的转置查不出（形状绑定不校验独有张量的转置）。
- I07（adaptive）：采样 × MTP/DFlash 真实源闭环未接线（`QWEN4EXP_SAMPLING=1` 时 lookup 可用，mtp/dflash 退回单步采样；采样 × 截断已接并有 `synth_truncate_sampling_matches_stepwise`）；采样模式下自适应观测断线（采样循环不触发 `on_round` → 选择器停在首候选，token 正确、功能 inert）；DFlash 草稿为纯 CPU 前向（~4 s/次，降到 <~0.3 s 前必亏）；k=1 永不净胜（每轮 2 次 T=1 前向）；纠正位仍需一次 T=1 append；自适应成本模型为硬编码常数（verify/dflash 成本变化时 hopeless 判定与 p* 不会跟随）；矩阵 k∈{1,4,8}（k=2/3/6 未实测，p*(k) 复算 0.73–0.80 不改变结论方向）；单格时序噪声 ±30–60%（机器有常驻负载），V3 正式胜负需独占窗口 ≥10 对配对复测；矩阵中 lookup/mtp/dflash 源须同时开各自 `QWEN4EXP_DRAFT_*` 开关（只设 `DRAFT_SOURCE` 时源不可用 → 每轮空块退回单步，token 仍与基线一致）。
- J 阶段（多会话，J01–J06）：J06 负载结论在 J 线引擎（未含 H/I 优化；预填 ~0.73 s/token、decode ~1.2 s/token）上测得，合入 main 后未重跑 63.7 min 真模型负载（合并卡只做组合复证冒烟：serve 两请求同前缀续起 + tune/spec/paged 叠加 16 步 token 一致）；J06 只给观测口径（步数命中收益 2944 步 / 81.2%、TTFT 单次观测），无 ≥10 对配对性能结论；H07 `--tune` 未接 serve（serve 不消费候选表，用 env 直接开前缀/分块/驱逐开关）；前缀/驱逐只在 `a04 serve` 侧消费，`a04 generate-qwen4exp` 不读 `QWEN4EXP_PREFIX`（CLI 上为空操作）；`QWEN4EXP_PREFIX=1` 依赖 `QWEN4EXP_PAGED=1`（serve 启动即校验，缺则 exit 2）；检查点 ≈ 60 MiB 池水位（36.0 MB 快照 + 页引用）/个、默认不主动驱逐（需 `J03_EVICT=1`；LRU 上限/压力需 `J03_PRESSURE=1` + 配额或 `/debug/pressure` 注入）、上限 64 全局 / 32 每域；登记粒度 64 对齐（默认 `PREFILL_CHUNK=0` 时只有总长 64 倍数才登记；J06 统一 `PREFILL_CHUNK=16`）、`L==P` 同 prompt 不复用、`templ` 为进程级常量；突发全新前缀预填的墙钟 TTFT 随总预填量线性（N=8：307–434 s；无短请求 TTFT 有界承诺）；`/debug/blocks` 与 `/debug/pressure` 仅 prefix 开时存在（`/debug/pressure` 为单调用者测试钩子）；真模型取消/断连 × 续起未单测；1M 长上下文、30–60 min 长期稳定性、16 并发、多模型并发未跑；`QWEN4EXP_SCHEDULER=1` 调度器路径与 H07 tune / I 投机的组合未专项对拍（合并卡门禁 d 只做了 16 步 token 一致冒烟）。
- K 阶段（K01–K06）：K01 的 `MLComputePlan` 逐层设备归属 API 在 macOS 26 崩溃（未能逐层证明 ANE 执行每一层）；ANE 实测是单块 MLP 形状、非完整草稿块，未做 ANE 端到端。K02 负结论来自 dflash 单源、单 prompt（ho_dec_en）、16 步、5 对配对（测量期机器不静，load 4.6–19.1），理想重叠上限与零成本草稿均输给关闭投机基线（结论不依赖命中率），但 ANE 草稿整条未实测、重叠只接贪心路径、自适应模式不挂重叠。K03 的 f16 是「写后舍入」语义模拟：质量数字即 f16 存储的质量数字，但内存/带宽收益只是落地字节账（缓冲仍按 f32 分配），真实 f16 带宽收益需改 MSL 内核（本卡边界）；KV/IDX「无损观察点」只在 16 步口径成立、128 步 logits 有混沌放大漂移（非单调，KV 峰值 3.57 / IDX 1.30），SSM/HC 有损不建议，MoE 中间 f16 不可行；`QWEN4EXP_PAGED=1` 与 K03 开关互斥（open 拒收）；采样 / txn / prefix 与 K03 的组合未覆盖；**降质是否批准留给用户**（默认关、不进 tune 表与场景表）。K04：serve 并发/队列与 J03 策略启动时固定（运行期不热改，只重写 tune 组合/草稿源 env 且需空闲）；草稿源只落 env、serve 不消费；内存高压场景（pressure）只在 selftest 覆盖、未在真模型上把水位推到 0.70；温度用 loadavg 代理（`load_high=6.0` 经验阈值、未读温度传感器）；aggressive 组合在 serve 混合负载下无性能对照；场景表自身 md5 不进联合指纹（改表靠加载校验与评审把关）；autotune 运行期动态切换未做长时间并发压测。K05 为只读调研：外部数字来自论文摘要、未在本仓模型交叉验证；本仓无训练管线，训练类建议只交提案、未实施。K06：真模型矩阵为 16 步贪心 × 4 prompt（128 步门由既有套件覆盖）；J03 压力第 2 级（L2）未在真模型 serve 触发（由离线水位与合成模型用例覆盖）；rope cache 跨分支失效重算在真模型只做 token 级复证（逐位状态依赖 ifix 的合成用例）；`pressure` 场景在 serve 启动冷态不生效（启动决策在权重加载前，并发/队列与 J03 策略启动时固定，组合层开关在主循环重决策后生效）；合成层的虚拟引擎是确定性注入模型、不是真引擎；K03 有损开关的质量判定仍归用户（K06 只证默认关、不进两表与 autotune、与 PAGED 互斥报错，并复现 HC_F16 hello 15/16）。
- E05：行尾不整除且跨多块时，「不读越界元素」的守卫没有能判别的用例（单块尾有毒值用例；多块尾只有数值用例，去掉守卫结果不变）。真实张量行长是块大小的整数倍，不受影响。
- E06：17 条位置可分性用例按设计 §7.3 做了豁免（见 `docs/engine/design/E-gemm.md`）；不做计时与 GPU 性能测量、不做真模型端到端。
- E07：取消族用例为单批；在途块外发只验同尺寸；析构后 `freeCount` 公开 API 读不到，用例以析构前等价判据断言；期望目录 176 文件约 5.5 MB；自旋窗口对 60 s 等待上限约 3 倍余量（机器极慢时有超时风险）；不做计时与 GPU 性能测量。
