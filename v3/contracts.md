# v3.0 技术契约｜实现前先定字段与失败语义

[架构](architecture.md) · 2026-12-24。以下是拟定接口语义，不是假定已有 API。本包约定的接口名在实现卡落地后以实际代码与 `--help` 为准；字段与原因码一经实现即冻结，改动走契约卡。

## 1. 通用约定

- 单位：字节十进制；时间单调时钟纳秒；token 位置从 0 起；区间左闭右开。
- 字节算术全部带溢出检查；对齐值向设备要求（`rt::Device::maxBufferLength()` 为单块上限）。
- 跨模块错误带：task、stage、code、object、是否可重试；不记录原始私有文本。
- 未知版本拒绝；缺字段不猜。
- 诊断事件只含稳定字段，见 §4。

## 2. 设备快照 `DeviceSnapshot`

| 字段 | 含义 | 来源 |
| --- | --- | --- |
| `available_bytes` (A) | 当前可回收量。沿用 A06 口径：free + inactive，不含 speculative 与 purgeable | `limits.collector.MemoryStats.available_bytes` |
| `total_bytes`、`active`、`wired`、`compressor` | 压力比例用 | A06 |
| `swap_used/total`、`disk_used/total` | A06 压力检查沿用其阈值（内存 0.85、交换 0.90、磁盘 0.95） | A06 `limits.policy` |
| `device_id`、`os_version`、`metal_caps`、`max_buffer_length` | 设备身份、系统、Metal 能力、单块上限（3M01 新增） | 设备适配 |
| `model_key`、`workload_key` | 模型指纹与负载键（上下文、并发、模式） | 调用方 |
| `sampled_at_ns`、`generation`、`confidence` | 采样时刻、单调代次、`measured | estimated | stale | missing` | 提供者 |
| `missing_fields[]` | 缺失或不可信字段 | 提供者 |

规则：必需字段（A、`max_buffer_length`、`sampled_at_ns`）缺失或过期且无法刷新 → 拒绝；可选性能计数缺失标未知，不编造。A06 既有 Python 判定保留，C++ 侧的快照结构与之字段一一对应，由一条可移植测试对账（同一组数字两边结论一致）。

## 3. 预算报告 `BudgetReport`

| 字段 | 含义 |
| --- | --- |
| `mode` | `full` / `oversubscribed` |
| `plan_fingerprint`、`sidecar_version` | 所属 Plan 指纹与侧车版本 |
| `stage_blocks[]` | 逐阶段物理块：阶段名、块名、字节、对齐、生存期 |
| `base_peak` (F) | 基础峰值 |
| `components` | 固定权重与索引、会话状态（承诺并发）、最低工作区、必要 I/O、中转、管理开销、恢复空间 |
| `optional_tiers[]` | 可选档：名称、额外峰值、前提 |
| `min_peak` (Fmin) | 满足服务要求的计划中最小 F |
| `limits` | 进程硬上限（可缺）、可用预算 L₀、会话上限、专家上限（O） |
| `shortfall_bytes` | max(0, Fmin − L₀) |
| `failure` | `none | unsupported | temporarily_insufficient | single_block_limit | missing_measurement | alloc_failed | pressure_exit` |
| `retry_hint` | 可重试条件 |

预览模式不读大权重：只凭张量表与形状档算出 `BudgetReport`。

## 4. 准入决定与原因码

`AdmissionDecision { verdict: admit | wait | reject, reason_code, retry_after_ns?, reservation_id? }`

| 原因码 | 含义 |
| --- | --- |
| `OK` | 批准 |
| `SNAPSHOT_STALE` | 快照过期无法刷新 |
| `MISSING_REQUIRED` | 必需字段缺失 |
| `OVER_HARD_LIMIT` | 超进程硬上限 |
| `OVER_AVAILABLE` | 超当前可用预算 |
| `OVER_SESSION_LIMIT` / `OVER_EXPERT_LIMIT` | 会话或专家上限 |
| `SINGLE_BLOCK_LIMIT` | 硬件单块超限 |
| `A06_PRESSURE` | A06 压力检查不过 |
| `NO_COMPAT_PLAN` | 无兼容计划（不是字节缺口） |
| `WOULD_DEADLOCK` | 两个请求各自可放、合计不可放时拒绝后到者 |

账本不变量：任一时刻 Σ 已承诺 ≤ 允许上限；同一物理块不重复计入；撤销两次不重复释放；分配中断不泄漏；缓存同块多引用只释放一次。每条路径结束有断言。

## 5. 开关与环境变量

| 名称（本包约定） | 默认 | 作用 |
| --- | --- | --- |
| `QWEN4EXP_V3_BUDGET` | 0 | 开启预算准入与侧车读取；0 时与 v1 相同 |
| `QWEN4EXP_V3_FIXED_PLAN` | 1 | 固定计划开关；置 0 才允许动态切换 |
| `QWEN4EXP_V3_TIER` | 空 | 强制档位名；空表示按侧车选最低档 |
| `QWEN4EXP_V3_POLICY` | 空 | 策略文件路径；空则不启用压力响应与升档 |
| `QWEN4EXP_V3_INPLACE`、`_FUSE`、`_DIRECT` | 各 0 | S5 各候选，逐个独立 |
| `QWEN4EXP_V3_SHARE_DECODE` | 0 | 3B04 多位置共享解码块 |
| `QWEN4EXP_V3_O_FILL`、`_O_LAYER_WINDOW`、`_O_PREFETCH`、`_O_PREDICT` | 各 0 | S6 各候选；`_O_PREDICT` 仅限测试实读 |
| `QWEN4EXP_V3_EVENTS` | 空 | 诊断事件输出路径 |

规则：这些开关名是本包的建议，待用户确认。新开关不改变任何既有开关（`QWEN4EXP_H02_PACK`、`QWEN4EXP_H03_FUSE_*`、`QWEN4EXP_H04_SIMDGROUP`、`QWEN4EXP_PROFILE`）的语义。v3 候选与 H 组开关组合时，逐位承诺只对「全关 vs 只开本候选」成立；其余组合按 token 序列一致。

## 6. 视图描述与冲突

`BufferView { buffer, byte_offset, byte_len, stride, dtype, access, generation, readers[] }`

- 视图只改描述不复制数据。
- 第一版按整块判冲突：同一块上同时存活的写区互斥；有读者时拒绝写；`release`、命令提交、取消请求都不是完成事件。
- 运行时现有检查保留：`rt::QueueSet::submit` 的参数里同一块不重复绑定。原地内核只绑定一次（读写模式），不经由视图把同一块塞两次。
- 不支持任意偏移时走旧内核并记 `UNSUPPORTED_VIEW`。

## 7. 预测事件（O）

`PrefetchEvent { request_id, generation, layer, expert, t_proposed_ns, t_issued_ns?, t_ready_ns?, t_first_demand_ns?, t_end_ns?, end_kind: consumed | evicted | wasted | cancelled, slot_id }`

真实需求事件另记：`DemandEvent { layer, expert, t_demand_ns, hit_kind: resident | inflight | miss }`。目标指标是「真实缺失中在使用前到达且被消费的比例」，不是全部专家命中率。

## 8. 诊断事件（F/O 共用）

`Event { t_ns, kind, plan_version, snapshot_generation, mode, reason_code?, retryable?, fields{} }`

kind 至少：`admit`、`reject`、`upscale`、`downscale`、`fallback`、`release`、`pressure`、`prefetch`、`demand`。不含用户原文。

## 9. 交付基线、指纹与文件

### 代码基线（云端会话不自行提交时的交付方式）

云端会话不提交；开发快照由用户授权的发布者按本清单提交并公开，发版门槛不变。交付物 = **v1 发布 SHA + 有序补丁清单**：

- 清单每行：序号、补丁文件、补丁原始字节 SHA-256、是否新增文件、 touched 路径列表。新增文件以补丁内的完整内容交付，不另存副本。
- 补丁按应用顺序编号；应用在从发布 SHA 检出的干净树上必须逐个成功，任一失败即整批无效。
- **候选指纹** = 对清单文本（固定格式：每行 `序号 空格 补丁文件 空格 SHA-256 空格 路径…`，按序号升序，换行 `\n`）按 UTF-8 字节算的 SHA-256。补丁文件名以 `NNNN-<卡>-<实例>-<attempt>.patch` 命名。
- 每个实例交自己的补丁；里程碑集成者把本里程碑补丁按依赖排成有序栈，在一个临时树上应用并跑可移植测试，产出里程碑候选指纹。本机验收针对里程碑候选指纹。
- 独立接收者须能仅凭发布 SHA 与清单从干净树恢复出逐字节相同的树；这是交付标准的一部分。

### 契约指纹清单（由 v2 包提供，v3 复算）

规则与 v2 本机验证凭据逐字一致：

- 列全交接基线提交的已审契约文件，仓根相对路径用 `/` 分隔，不带前导 `./`，按路径的 UTF-8 字节升序排列。
- 对每个文件的原始字节计算 SHA-256，不转换编码、换行或空白。
- 清单为 UTF-8 无 BOM、无表头；每行严格为「仓根相对路径＋两个 ASCII 空格＋64 位小写十六进制文件摘要＋LF」，末行也有 LF。
- **契约指纹为整个清单原始字节的 SHA-256**，另列于清单外。
- v2 包把清单和指纹随契约版本、位置及提交 SHA 交给 v3。v3 从该提交按相同规则重建清单并复算指纹，清单逐字节与指纹均一致才通过；缺失、重复或不一致即拒收，O 相关项保持 `WAIT`。
- v3 自己的契约文件（本文、[architecture.md](architecture.md)、各卡「接口冻结」行）在每次冻结时按同一规则生成 v3 契约指纹清单，写进侧车头部与证据。

### 文件

| 文件 | 格式 | 写者 | 发布方式 |
| --- | --- | --- | --- |
| 预算侧车 `<plan>.budget`（建议） | 头（版本、长度、SHA-256：载荷、Plan、模型、契约指纹清单）+ 载荷 | compile | 临时文件 → fsync → rename，沿用 F03 的原子发布 |
| 策略文件 `policy-<fingerprint>.json`（建议） | JSON：H、阈值、窗口、冷却、档位表 | 调优卡或人工 | 版本化，指纹写入证据 |
| 路由轨迹 `trace-<scene>.jsonl` | 每行一条（层、专家号列表、用时、相对时序） | 3C03 采集 | 运行目录，按域限权，实验后清理 |
| 事件流 `events-<run>.jsonl` | §8 | 运行时 | 运行目录 |
| 实测记录 `measure-<ID>.json` | [templates.md](templates.md) 实测记录 | 测量脚本 | 运行目录 → 复制进证据目录 |
| 补丁清单 `patches/MANIFEST` | §9 代码基线 | 实例执行者、集成者 | 运行目录 → 证据目录 |

## 10. 与 v1、v2 契约的对应

- v1 Plan：不变。ModelSpec：不变。Buffer：不变（视图是引擎侧登记，不进缓冲池）。Session：新增预算分项、固定池句柄、视图登记（F）；O 另加存储句柄与预测调度。Result：新增 `budget` 段与回退原因。
- v2：O 线接入点只有两个——`ExpertStorePort`（专家键 → 目标地址读取与校验）与槽位准入规则。两者以 v2 本机验证包里的契约为准；v3 按 §9 复算 v2 契约指纹清单，不符不接入。
- 错误语义沿用 v1 五要素；新增原因码只出现在 v3 开关开启时。
- 事件与证据里的 `code_baseline` = {发布 SHA, 补丁清单指纹}；`plan_version` = {侧车版本, 档位 ID, 侧车指纹, 契约指纹}。两者分字段记录，不互相推导。
