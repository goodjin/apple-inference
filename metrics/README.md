# C02 — 逐请求单调时间事件与指标计算（metrics/）

里程碑 [docs/engine/tasks/C.md](../../docs/engine/tasks/C.md) 的 C02 卡：定义逐请求的单调时间事件流，
计算首 token 延迟、总吞吐和逐 token 间隔分位数。这是里程碑引擎的**指标定义与计算层**——只定义和计算，
不产数据；实际事件由 C05 baseline、C06 audit 等下游卡片提供。

## 内容

- `events.py` — 逐请求事件流的数据结构与校验。事件词汇：
  `request_start` / `first_token` / `token_i`（带单调纳秒时间戳与 token 计数）/ 结尾
  `request_end`（`outcome` ∈ `complete`/`cancelled`/`timeout`）或旧别名 `request_cancelled` /
  `request_timeout`；可序列化为 JSON。校验器 `validate_request` 拒绝非法输入：时间戳非单调、
  事件顺序错（`first_token` 前必有 `request_start`、token 计数不递增、结尾前无 start 等）。
- `compute.py` — 指标计算。首 token 延迟（TTFT）、总吞吐（token/秒）、逐 token 间隔的
  P50/P90/P99，以及按结果分组的汇总 `summarize`。全部从已校验的事件流算出。
- `cli.py` — 命令行入口，校验一个 JSON 事件流并打印指标（`--selftest` 跑四个手算样例）。

所有时间戳是**单调纳秒**（`time.monotonic_ns()` 语义，任意本地起点），不是墙钟、不是裸设备计数器；
秒值由纳秒除以 1e9 得到，亚毫秒间隔不会丢。模块纯标准库，不读时钟、不联网、不跑推理。

## 指标口径

- **TTFT（首 token 延迟）** = `first_token.t − request_start.t`，含排队。请求未产出任何 token 时
  TTFT **未定义**，如实报 `None`（不报假的 0）。
- **总吞吐** = 确认 token 数 / 请求墙钟时长（start → 结尾事件）。取消/超时的请求按**到取消/超时
  时刻**为止的实际产出计，所以吞吐只算真正产出的 token。
  - 注意：`summarize()` 的**组级**总吞吐 = 组内 tokens / Σ各请求 duration，是逐请求指标的便利
    汇总层；V2 的组级「共同墙钟」口径（全体确认数 / 共同墙钟时间）由 C05 baseline 定义。两口径
    不得混用。
- **单流生成吞吐** = (确认数 − 1) / (末次确认 − 首次确认)，照 V2；不足两次确认或窗口零时长记
  `None`，不做除零。
- **逐 token 间隔** = 相邻 token 确认点（`first_token` 与各 `token` 事件）之间的间隔。
- **分位数方法**：最近秩法（nearest-rank），1 位秩 `ceil(p·N/100)`，即「至少 p% 的值 ≤ x」的最小 x。
  可复现、不虚构样本之间的值；N=1 时任意分位数都是该值，N=0 时为 `None`。若改用线性插值法，
  N≤2 结果相同、N≥3 会有差异；本模块统一用最近秩法，`RequestMetrics.percentile_method` 里写明。

## 手算样例（专属验收）

四个样例，时间戳为整数毫秒（距请求到达），期望值全部人工可复算。完整对照表在
`tests/test_metrics/test_metrics_compute.py` 的 `TestHandComputedSamples`，命令行可用
`python3 -m metrics.cli --selftest` 打印。

| 样例 | 事件（t 单位 ms，括号内为 n/outcome） | 确认数 | 时长 | TTFT | 总吞吐 | 单流吞吐 | 间隔 | P50 | P90 | P99 |
|---|---|---|---|---|---|---|---|---|---|---|
| 零输出 | start@0, end@80(complete) | 0 | 80 | 未定义 | 未定义 | 未定义 | — | 未定义 | 未定义 | 未定义 |
| 一输出 | start@0, first@150, token@190(n=2), end@220(complete) | 2 | 220 | 150 | 2/0.220 | 1/0.040 | 40 | 40 | 40 | 40 |

（单流生成吞吐按「末次确认 − 首次确认」的窗口算：一输出 = (2−1)/(0.190−0.150) = 1/0.040。）
| 取消 | start@0, first@40, token@50(n=1), token@60(n=2), cancel@70 | 3 | 70 | 40 | 3/0.070 | 2/0.020 | 10,10 | 10 | 10 | 10 |
| 超时 | start@0, first@20, token@50(n=1), token@90(n=2), timeout@150 | 3 | 150 | 20 | 3/0.150 | 2/0.070 | 30,40 | 30 | 40 | 40 |

- 零输出：无 token，首字延迟与吞吐如实记未定义，不报 0。
- 一输出：单 token 时间隔为 40ms，所有分位数都是 40。
- 取消：吞吐算到取消时刻 70ms，不算后面的 end。
- 超时：吞吐算到超时时刻 150ms。

## 复现（离线，不跑推理、不联网）

```
TMPDIR="$PWD/.runs/C02" PYTHONDONTWRITEBYTECODE=1 \
  python3 -m pytest tests/test_metrics/test_metrics_compute.py -q

# 命令行跑四个手算样例并打印期望/实际值：
python3 -m metrics.cli --selftest
```

该 pytest 套件也已注册进 ctest（CMakeLists 里 `add_test(NAME c02_metrics_pytest …)`，
用 `find_program` 定位 Python 与 pytest，缺失时该 ctest 项标记为 WILL_FAIL 占位而不阻断配置）。
所以也可以用 ctest 一并跑：

```
ctest --test-dir <build> -R c02_metrics_pytest --output-on-failure
```

覆盖 C02 专属验收：四个手算样例逐项断言（零输出/一输出/取消/超时）、非法事件流报错不静默、
分位数方法与口径一致、JSON 往返、CLI 自测与失败传递（被篡改的流使 CLI 退出码非 0）、
模块纯标准库且只读事件流不读时钟/不联网。

与 C01 语料无耦合：本卡只定义与计算指标，不产数据。
