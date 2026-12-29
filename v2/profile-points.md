# v2 超内存 MoE 埋点说明（QWEN4EXP_PROFILE）

实现文件：`runtime/qwen4exp_profile.hpp`（header-only 埋点模块）。本文列出每个埋点的
「指标名 → 埋点位置（文件:行/函数）→ 口径公式 → 字段名 → 对应性能问题 / 怎么定位」。

## 1. 开关、档位与导出

| 项 | 口径 |
|---|---|
| `QWEN4EXP_PROFILE` | 未设 / `""` / `0` / `false` / `off` → **关**（首次调用读一次 getenv 并缓存；关时所有埋点入口第一行 `if (!enabled()) return;`，不读时钟、不加计数、不写文件，主路径数值与输出逐位不变）；`1` 或 `counters` → 轻量档（只记计数，不产生事件；`1` 同时保留 H01 `runtime/profile.hpp` 原行为）；`timeline` → 详细档（计数 + 时间线事件）。 |
| `QWEN4EXP_PROFILE_CAP` | 事件环形缓冲容量（默认 65536）。满了丢最旧并累加 `events_dropped`，内存有界。 |
| `QWEN4EXP_PROFILE_RATE` | 高频事件采样率 1/N（默认 1 = 全记；N=4 = 每 4 条事件记 1 条）。 |
| `QWEN4EXP_PROFILE_OUT` | 输出文件（默认 `./qwen4exp-prof.jsonl`）。退出时由 `AutoDump`（`generateMain` / `serveMain`）或按需 `qprof::dumpNow(path)` 写盘；写失败只打 stderr，不崩溃、不改返回值。 |
| 输出格式 | JSON 行（JSONL），每行 `{"t_ns":<单调时钟相对纳秒>,"t_us":<微秒>,"ev":"<事件类型>",<字段>...}`；末行 `ev="counters"` 为计数快照。 |
| 时间口径 | 全部用 `std::chrono::steady_clock`（单调时钟），`t_ns = steady_now - origin_ns`（origin = 首次调用 `originRef()` 的时刻）；不读墙钟。 |
| 线程安全 | 所有计数/事件在单把 `std::mutex` 下更新（仅开态有锁；关态无锁无分支开销之外的动作）。 |

## 2. 指标与埋点索引

### 2.1 请求级分解（到达 → 排队 → 预填 → 逐 token → 结束）

| 指标名 | 埋点位置 | 口径公式 / 字段 | 用途 |
|---|---|---|---|
| 请求到达 | `src/qwen4exp_serve.cpp:2440`（`submitChat`）；`engine/qwen4exp.cpp:4723`（`generate_qwen4exp`）；`engine/qwen4exp_int.cpp:169`（spec 集成入口） | 事件 `request_arrival`：`req`（请求 id）、`kind`（serve/generate/generate_spec）；计数 `requests_total` | 与 `request_end` 配对算端到端墙钟。 |
| 服务排队时长 | `src/qwen4exp_serve.cpp:1615-1622`（调度线程 `submit` 前） | 事件 `request_queued`：`wait_ns = 提交时刻 − 到达时刻`；计数 `request_queue_wait_ns` | 区分「排队」与「计算」：TTFT 高但 prefill 短 → 排队瓶颈（并发/调度策略），不是内核慢。 |
| 预填 | `engine/qwen4exp.cpp:4786-4793`（`generate_qwen4exp` prefill 块）；`engine/qwen4exp_scheduler.cpp:445-451`（调度器每个 PrefillChunk 块） | 事件 `request_prefill`：`tokens`（实际新算输入数）、`ns`（耗时）、`batch`（合批大小）、`cache_state`；计数 `prefill_count/prefill_tokens_total/prefill_ns_total/batch_max` | 预填吞吐 = `prefill_tokens_total / prefill_ns_total`；热/前缀命中见 `cache_state`。 |
| 逐 token（每次确认） | `engine/qwen4exp.cpp:4844-4864`（decode 循环）；`engine/qwen4exp_scheduler.cpp:449-452`（DecodeStep 块） | 事件 `request_decode`：`idx`（第几次确认）、`compute_ns`（本步计算）、`interval_ns`（距上次确认的间隔，直通循环有；调度器路径为 0，仅块耗时）、`batch`；计数 `decode_steps_total/decode_ns_total` | 每 token 停等 = `interval_ns`；`interval_ns − compute_ns` ≈ 提交/等待/调度开销。 |
| 结束与终止原因 | `engine/qwen4exp.cpp:4724-4728`；`engine/qwen4exp_int.cpp:170-173`；`src/qwen4exp_serve.cpp:1735-1739`（`finalizeTerminal`）、`1803-1807`（`finishNoSession`） | 事件 `request_end`：`reason`（length/eos/cancelled/error/…）、`tokens`、`wall_ns`、`prefill_ns`、`decode_ns`、`queue_ns`；计数 `finish_length/finish_eos/finish_cancelled/finish_guard_over_budget/finish_other`、`requests_done/requests_cancelled/requests_error` | 按终止原因分桶算完成率/取消率；`guard_over_budget` 归入含 guard/over_budget/overmem 的原因串。 |
| 冷/暖/前缀命中 | `src/qwen4exp_serve.cpp:1621`（调度器提交时）；`engine/qwen4exp.cpp:4792`（CLI 直通 = `cold`） | 事件 `cache_state`：`state`（prefix_hit / prefix_miss / cold）、`seeded`（续起的 L） | 区分冷启动与暖/前缀命中；前缀命中 `seeded>0` 时 prefill 新算数应下降。 |

### 2.2 预填 vs 解码分开

- 见 2.1 的 `request_prefill`（`tokens` = 实际新算输入数，热命中不计）与 `request_decode`
  （`compute_ns`、`interval_ns`）。冷/暖/前缀标记见 `cache_state`。
- 口径公式：prefill 吞吐 = `prefill_tokens_total / prefill_ns_total`；decode 单步停等 =
  相邻 `request_decode` 的 `t_ns` 差（直通循环的 `interval_ns` 即该差值）；每 token 停等
  的「纯等待」= `interval_ns − compute_ns`。
- 限制：spec 集成路径（`QWEN4EXP_SPEC=1`）目前只记 `request_arrival/request_end`，其内部
  预填/解码循环未逐 token 拆（仍可按 `layer` 事件看逐层耗时）；调度器路径 `interval_ns=0`。

### 2.3 逐层 / 逐波（带归属）

| 指标名 | 埋点位置 | 口径公式 / 字段 | 用途 |
|---|---|---|---|
| 逐层事件（槽位/同步读路径） | `engine/qwen4exp_moe.cpp:2298-2335`（`moe_experts_slot_dispatch` 末尾）、`2653-2666`（`moe_experts_sync_read_dispatch` 末尾） | 事件 `layer`：`layer`、`path`（SlotDispatch/SyncRead）、`tokens`、`routed`（= tokens×n_used）、`distinct`（去重路由专家数）、`hits`、`misses`、`evictions`、`reads`、`retries`、`read_bytes`、`waves`、`N`（每层槽位数）、`C`（波容量）、`prefetch`、`double_buffer`、`pf_*`、`slot_live/slot_peak/slot_pins/slot_inflight`、`fallback_reason` | 定位哪一层、哪条路径慢：`read_bytes` 大 + `misses` 高 → 读/驱逐瓶颈；`waves` 多 → 波切分过碎。 |
| 逐层事件（全内存路径） | `engine/qwen4exp.cpp:3475-3518`（`runFfnBlock`） | 同上，`path="FullMemory"`，计数项为 0 | 对照基线；off 态不产生事件（仅开态）。 |
| 逐波事件（同步槽位分派） | `engine/qwen4exp_moe.cpp:1706-1796` | 事件 `wave`：`layer`、`wave`（第几波）、`waves`（总波数）、`experts`（本波专家数）、`N`、`C`、`compute_ns`（computeSlots 耗时）、`read_ns`（assign+重读耗时）、`overlap_ns`（同步路径恒 0）、`mode="sync_slot"` | 每波「读多少 vs 算多少」：`read_ns ≫ compute_ns` → 读等待主导。 |
| 逐波事件（异步预取） | `engine/qwen4exp_moe.cpp:1988-2141` | 同上，`mode="async_double"` 或 `"async_single"`；`read_ns` = 等待本波预取就绪的 `waitFor` 耗时；`overlap_ns` = 下一波已入队时本波计算结束时刻 − 下一波入队完成时刻（夹到 `[0, compute_ns]`，**估算上界**） | 重叠不足：`overlap_ns` 接近 0 或 `read_ns` 仍大 → 预取没盖住读时间；双缓冲是否生效看 `C` 与 `N`（`C=⌊N/2⌋`）。 |

### 2.4 读取与带宽

| 指标名 | 埋点位置 | 口径公式 / 字段 | 用途 |
|---|---|---|---|
| 读取字节（**推算/估算**） | `engine/qwen4exp_storage.cpp:729`（`OverMemStorage::readExpertSegments` 每段 `readSegment` 后） | 每次段读 `noteRead(len, ok, retried)`：计数 `read_calls`、`read_bytes += len`（**按段长累加的推算值，不是硬件计数器实测**）、`read_retries`、`read_failures`；逐层 `layer` 事件同时给 `reads/retries/read_bytes`（`StorageReader` 计数差） | 读带宽估算 = `read_bytes / 总墙钟`；与 V3「硬件计数器才称实测」区分：本字段只称**推算**。 |
| 读次数/重试/失败 | 同上；`layer` 事件 `reads/retries`；计数 `read_failures` | 失败读（`ok=false`）仍计 `read_calls` 与 `read_failures`，可重试一次的重读计 `read_retries` | 读错误定位（配合 VD02 错误分类消息）。 |
| 孤立读 / 迟到写 / 回收 / 隔离 | `engine/qwen4exp_moe.cpp:2135` 起的 `layer` 事件 `pf_cancelled/pf_orphaned/pf_late_writes/pf_reclaimed/pf_isolated`；计数同名（`prefetch_cancelled/prefetch_orphaned/prefetch_late_writes/prefetch_reclaimed/prefetch_isolated`） | 来自 `PrefetchReader` 终态计数：`cancelled` 含孤儿；`late_writes` = 隔离放弃后旧读才返回；`reclaimed` = 真实排空后回收（只一次）；`isolated` = 隔离计费次数 | 预取故障回退：迟到写/回收不为 0 说明出现过旧读未停的隔离路径。 |

### 2.5 槽位 / 队列

| 指标名 | 埋点位置 | 口径公式 / 字段 | 用途 |
|---|---|---|---|
| 槽利用率（live/peak/N） | `engine/qwen4exp_moe.cpp:2317-2331`（`slot_pool.stats()`）；`engine/qwen4exp.cpp:3484-3493` | `layer` 事件 `slot_live`（当前 live 槽数）、`slot_peak`（峰值槽数 ≈ `peakBytes / 每槽字节`）、`slot_pins`（全部槽 pin 之和，`VEBufferStats::pinsTotal`）、`slot_inflight`（在途槽数）、`N`；计数 `slot_n_max/slot_live_max/slot_peak_max/slot_pins_max/slot_inflight_max` | 槽利用率 = `slot_live / N`；长期满且 `evictions` 高 → 加槽或换更优波容量。 |
| 驱逐次数 | `layer` 事件 `evictions`；计数 `evictions` | `assign` 无空槽复用受害者次数（`VESlotResult.evicted`） | 驱逐率高 → 命中率低/工作集 > N。 |
| 命中/缺失 | `layer` 事件 `hits/misses`；计数 `content_hits/content_misses` | `assign` 命中已有内容 = hit；否则 miss；恒有 `hits + misses == distinct`（逐层） | 命中率 = `hits/(hits+misses)`。 |
| 预取队列深度/队满/入队超时/回退同步 | `engine/qwen4exp_prefetch_async.hpp`（`queueDepthMax()` 在 `submit` 入队后更新）；`engine/qwen4exp_moe.cpp:2194`（`notePrefetchQueueDepth`）与 `layer` 事件 `pf_*` | 计数 `prefetch_submitted/prefetch_settled/prefetch_fallback_sync/prefetch_queue_full/prefetch_enqueue_timeouts/prefetch_cancelled/prefetch_orphaned/prefetch_queue_depth_max`；`layer` 事件 `pf_submitted/pf_settled/pf_fallback_sync/pf_queue_full/pf_enq_timeouts/pf_cancelled/pf_orphaned`、`fallback_reason`（首个回退原因稳定码） | `prefetch_fallback_sync > 0` / `queue_full` / `enqueue_timeouts` → 队列过小或读线程跟不上；`fallback_reason` 给原因码（如 `prefetch_queue_full`、`prefetch_cancel_unclaimed`）。 |

### 2.6 预算 / 内存（引擎自报）

| 指标名 | 埋点位置 | 口径公式 / 字段 | 用途 |
|---|---|---|---|
| 预算五分项与 N | `engine/qwen4exp.cpp:1298-1306`（load 期 `budget_out` 写入处） | 事件 `budget`：`L`、`W_fix`、`S_state`、`T_peak`、`R_inflight`、`P_slot`（= `per_expert × N`）、`N`、`per_expert`、`total_aligned`、`source="load"`；计数 `budget_*` 与 `budget_snapshots` | 预算各项对照：`P_slot` 主导 → 槽位预算紧；`W_fix` 主导 → 常驻权重。 |
| 引擎自报峰值 | `engine/qwen4exp.cpp:2384`（`open_qwen4exp_session` 写入 `state_bytes` 后）；`noteBudget` 里 `w_fix+s_state+t_peak+r_inflight+p_slot` 取大 | 计数 `engine_peak_bytes` | 仅**引擎自报**；与系统外证对账用。 |
| 系统采样（compression/swap/RSS） | **不在引擎内**（外部采样器做） | 说明：引擎不读系统内存压力、不轮询 RSS/swap/compression；外部采样器按固定间隔记录目标 PID 的 RSS、`vm_stat` 压缩页、swap 用量与时间戳，与本 JSONL 的 `t_ns` 对齐；预算/峰值字段提供引擎侧对账锚点。 | V3/L-VB02 要求独立采样器，仅引擎自报不通过。 |

### 2.7 提交 / 等待时间线

| 指标名 | 埋点位置 | 口径公式 / 字段 | 用途 |
|---|---|---|---|
| CPU 提交 | `runtime/runtime.mm:1347`（`QueueSet::submit` 末尾）、`1424`（`QueueSet::submitBatch` 末尾） | 事件 `submit`：`ns` = `profile::now_ns() − profT0`（本次 submit 调用墙钟，CPU 编码+commit）；计数 `submit_calls/submit_ns` | 提交开销大 → CPU 编码瓶颈（合批/内核数）。 |
| GPU 等待 | `runtime/runtime.mm:1494-1500`（`QueueSet::wait` 返回前） | 事件 `wait`：`ns` = 本次 wait 墙钟（GPU 执行+唤醒）；`gpu_ns` = 完成回调 GPU 时间戳差（`GPUEndTime − GPUStartTime`，秒→纳秒）；计数 `wait_calls/wait_ns/gpu_ns` | `wait_ns − gpu_ns` ≈ 唤醒/调度延迟；两者分开看 CPU 提交与 GPU 等待。 |

### 2.8 守卫 / 同步回退

| 指标名 | 埋点位置 | 口径公式 / 字段 | 用途 |
|---|---|---|---|
| 守卫准入/压力 | `engine/qwen4exp_guard.cpp:280-284`（`MemoryGuard::admit` 包装）、`364-372`（`pressureCheck` 包装） | 事件 `guard`：`kind`（admit/pressure）、`code`（稳定码字符串）、`total`、`limit`、`ok`；计数 `guard_admit_calls/guard_admit_rejected/guard_pressure_calls/guard_pressure_evict/guard_pressure_shrink/guard_pressure_pause/guard_pressure_terminate` | 准入拒绝率高 → 预算/并发压力；pressure 动作分布看是否常触发缩批/暂停/终止。 |
| 同步回退次数与原因 | `engine/qwen4exp.cpp:3421-3428`（`runFfnBlock` 路径选择：overmem 开但非 SlotDispatch 时） | 事件 `fallback`：`layer`、`what="moe_path"`、`reason`（`sync_env` = 显式 `QWEN4EXP_VD01_SYNCREAD=1`；`no_slot_pool` = 池不可用；`slot_geom_incomplete` = 段几何不全；`storage_not_ready` = 存储未就绪；其它 `other`）；计数 `sync_fallbacks/fallback_env_sync/fallback_no_slot_pool/fallback_slot_geom/fallback_storage_not_ready/fallback_other` | 本该走槽位却回退同步读 → 看 reason 定位配置/加载期问题。预取回退同步补读见 2.5 `pf_fallback_sync`。 |

## 3. 缺项与口径说明（如实列出）

1. **FullMemory 路径**不产生 `wave` 事件（无槽位/分波概念），只有 `layer` 事件（`path=FullMemory`，统计字段为 0）。
2. **spec 集成路径**（`QWEN4EXP_SPEC=1`）请求级只有 `request_arrival/request_end`，无 prefill/decode 分拆；逐层 `layer` 事件仍完整。
3. **调度器路径（serve）** 的 `request_decode.interval_ns` 为 0（只记块耗时 `compute_ns`）；`request_prefill` 每个 PrefillChunk 块一条（分块预填时有多条）。
4. **读字节是推算值**（段长累加），非硬件计数器；硬件计数器流量才是实测。
5. **`overlap_ns` 是估算**：同步路径恒 0（无重叠）；异步路径 = 本波计算结束 − 下一波入队完成（夹到 `[0, compute_ns]`），不等同于硬件级重叠。
6. **系统采样**（RSS/compression/swap）不在引擎内，由外部采样器完成（见 2.6）。
7. 关态零开销：所有埋点入口先查缓存的 `mode()`（一次 getenv 后静态缓存）；关时 `nextRequestId()` 返回 0、所有 `note*` 立即返回、`AutoDump` 析构不写文件；`qwen4exp_profile_selftest` 的 `off_vs_timeline_bitwise` 用真实槽位分派（驱逐+重读+分波）验证关态与开态输出逐位一致。
