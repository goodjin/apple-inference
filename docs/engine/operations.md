# apple-inference 运维手册：本地构建、启动、选计划、故障定位、停服与回退

- 适用版本：main `579d560`（2026-12-27，L-fix 已合入；A–K 全部完成）。核对时间：2026-12-27，实测环境 macOS 26.5.2 / Apple M5 Max（128 GiB）/ cmake 4.4.2 / ninja 1.13.2 / AppleClang 21.0.0.21000101 / Python 3.15.2。
- 与 README 的分工：README「从零开始」是最短路径速查（同一套命令，附预期输出）；本手册是完整版——多了构建产物指纹口径、两张计划表（H07 tune / K04 autotune）、全部 `QWEN4EXP_*` 开关总表、故障定位、停服与回退。命令相同，不重复讲原理；两边冲突以本手册为准并回改 README。
- 命令约定：`<MODEL_DIR>` 是模型权重目录（作者机示例 `/Users/good/local-ai/models/qwen4-35b-a3b-gguf`，别的机器换成自己的）；`<REPO>` 是仓库根（主工作区或某个 `.worktrees/<卡号>` 隔离工作区）。所谓「清洗环境」指 `env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin TMPDIR=/tmp LANG=en_US.UTF-8`——没有残留的 `QWEN4EXP_*`（排查前先 `env | grep QWEN4EXP_` 看一眼）。
- 本次 L05 的实测与静态核对逐条记在 §6；原始日志在 `.worktrees/L05/.runs/L05/`。

## 0. 按要办的事找章节

| 你要做的事 | 去哪 |
|---|---|
| 新机器从零构建、开隔离工作区、记录产物指纹 | §1 |
| 导出 spec、跑 16 步生成、起 `a04 serve`、查参数/env 默认 | §2 |
| 选性能计划：CLI 用 tune 表、serve 用场景表、或手动设开关 | §3 |
| token 对不上、serve 没响应、生成慢、测试 SKIP | §4 |
| 停服、不改代码回退某个优化、把版本退回旧提交并验证 | §5 |
| 看手册本身怎么验收的（哪些实跑、哪些静态核对） | §6 |

---

## 1. 本地构建

### 1.1 前置与工具链（实测版本）

| 项 | 要求 | 2026-12-27 实测 |
|---|---|---|
| 系统/硬件 | macOS arm64（Apple Silicon，Metal 设备） | macOS 26.5.2 (25F84)，Apple M5 Max，18 核，128 GiB |
| 编译器 | Xcode 命令行工具（`xcode-select --install`）提供 Apple clang | Apple clang 21.0.0 (clang-2100.1.1.101)；CMake 识别 `AppleClang 21.0.0.21000101`；`xcode-select -p` → `/Applications/Xcode.app/Contents/Developer` |
| 构建工具 | `cmake` ≥ 4.4.2、`ninja`（`brew install cmake ninja`），类型 `Release` | cmake 4.4.2（`/opt/homebrew/bin/cmake`）、ninja 1.13.2 |
| Python | `python3`（导出 spec 只用标准库）；跑测试另需 `pytest`、`numpy` | python3 3.15.2、pytest 9.2.0、numpy 2.5.5 |
| curl | serve 冒烟用 | curl 8.7.1 |
| 模型权重 | 自备 `<MODEL_DIR>`（§2.1），不进仓库 | 三分片 + mmproj + mtp + README.md + `models/` |
| 磁盘/内存 | `build/` 约 77 MB；生成/服务时真模型权重 32.89 GB 常驻（进程峰值 RSS ~32 GB） | 同左 |

### 1.2 从零到可用（实测命令）

在已有仓库里动手时，先开隔离工作区，不碰主工作区、不碰正在跑的服务（纪律见 §5.4）：

```sh
# A. 全新克隆
git clone https://github.com/goodjin/apple-inference.git apple-inference && cd apple-inference
# 或 B. 在已有仓库里开隔离工作区（从 main 起）
git worktree add .worktrees/<卡号> -b task/<卡号> main && cd .worktrees/<卡号>
```

构建（A、B 相同，在仓库根执行；全程可在清洗环境里跑）：

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
build/a04 --version
```

预期（2026-12-27 main `579d560` 实测，日志 `.worktrees/L05/.runs/L05/01-configure.log`、`02-build.log`）：

- configure rc=0，打印 `-- A04 toolchain: id=AppleClang version=21.0.0.21000101 system=Darwin build=Release`；
- build rc=0：`[435/435]` 全部目标、`warning:` 0 次、`error:` 0 次，`--parallel 2` 用时 2m23s。最后链接的目标名随并行调度而变（本次是 `k04_autotune_selftest`，README 记的是 `k06_fallback_selftest`）——以 `[435/435]` 和 rc=0 为准；
- `build/a04 --version` 输出 `compiler id : AppleClang` / `compiler version : 21.0.0.21000101` / `target system : Darwin` / `build type : Release`。

`build/` 与 `.runs/` 都在 `.gitignore` 里，不入库。**构建只写自己的 `build/` 目录，不影响任何已在运行的 a04 进程**（在跑的服务用的是它启动时加载的旧二进制；换版本要重启，见 §5.1）。

### 1.3 构建产物指纹口径

目的：换机器、隔天复现时能说清「跑的是不是同一份东西」。分三层，可跨机比对的只有前两层：

1. **源码身份**（可跨机比对）：`git rev-parse HEAD` + `git status --short`（应为空；主仓会有一个既有的 `?? .runs_E_survey.json`）。
2. **工具链身份**（可跨机比对）：`cmake --version | head -1`、`ninja --version`、`clang --version | head -1`、`build/a04 --version`。
3. **产物哈希**（只在「同 commit + 同工具链 + 同生成器 + 同构建目录路径 + 同构建类型」时可复现比对）：对关键二进制记 sha256。

```sh
git rev-parse HEAD
for b in a04 qwen4exp_plan_selftest k04_autotune_selftest k06_fallback_selftest h07_tune_selftest qwen4exp_serve_selftest; do
  shasum -a 256 "build/$b"
done | tee artifact-sha256.txt
```

本机 main `579d560`、Ninja、`build/`、Release、`--parallel 2` 的实测值（`.worktrees/L05/.runs/L05/03-artifact-sha256.txt`）：

| 产物 | sha256 |
|---|---|
| `build/a04` | `8904b5f5c70757f4d9076cd0f9cd9cf3d929f165666f3dde34a8e0b025aee257` |
| `build/qwen4exp_plan_selftest` | `c0f3ca1928a841a4eb181f1c6ac81a9eb4d4584bedf038d8781ed71982975e85` |
| `build/k04_autotune_selftest` | `d3bad99005f270da817c2aff02c4e1d3d69a68ee73438e03b004cdba18791b70` |
| `build/k06_fallback_selftest` | `45f5b149815f7f3fe7ca2d3e5d987b3f35b0e95c4290b25e8fb40441ebab3182` |
| `build/h07_tune_selftest` | `c2603e8f5619ee778bfbea02ce51b7970f7e7be202951c98349e08b0762bf49c` |
| `build/qwen4exp_serve_selftest` | `5f0d0e14dc818266184206aec8b773170b337f4ee3b9dffc8cd14ece7efa2d50` |

**为什么不能跨构建目录比**：`build/a04` 里编入了源目录路径（`strings -a build/a04 | grep worktrees` 可见 1 处），所以同一棵树换构建目录、或换生成器（Ninja ↔ Unix Makefiles），哈希就不同。实例：merge-Lfix 卡在 `.worktrees/integration/.runs/merge-build` 用 Makefiles 构建的 a04 sha256 是 `17d991ab0fec10ab…`，与上表 `8904b5f5…` 不同，但源码树完全一样。跨机判断「是不是同一版」用第 1+2 层，再跑一次 §6 的 16 步 token 基线（md5 `6222ba9f5c925b57a738c812cd66f9f0`），不要拿产物哈希对。

### 1.4 常见构建/测试失败

| 现象 | 原因 | 处理 |
|---|---|---|
| configure 报占位符残留 / `build_info` 拒绝空身份 | CMake 没拿到工具链值 | 用 Xcode CLT 的 clang（`xcode-select -p`），删掉 `build/` 重新 configure |
| ctest 的 `c01_corpus_pytest` / `c02_metrics_pytest` 失败：pytest 报 `unrecognized arguments: -n --maxprocesses --timeout=60 --timeout-method=thread`，`inifile: /private/tmp/pytest.ini` | 工作区位于会向上继承外部 `pytest.ini` 的目录（`/tmp` 下有别的项目遗留的 `pytest.ini`，把 rootdir 判成 `/private/tmp`） | 把克隆/工作区放到没有 `pytest.ini` 祖先目录的位置（`~/...`、`/private/var/tmp/...`），或手动 `python3 -m pytest -c /dev/null`；不要改 `/tmp/pytest.ini`（不归本仓库管）。见 L01 报告 E8 |
| 干净克隆上 `k04_autotune_selftest` / `k06_fallback_selftest` FAIL（`读 spec 失败: 文件打不开: .../.runs/G01/qwen4-main.spec.json`，`ran=10 failures=1` / `ran=8 failures=6`） | 这是 `579d560` 之前旧版本的已知缺陷（L01 E7） | `579d560` 起缺 spec 改为 SKIP 退出 0（k04 `ran=9 failures=0 skipped=1`、k06 `ran=2 failures=0 skipped=6`）。仍 FAIL 时先确认 HEAD ≥ `579d560`，再查是不是自己设了 `G01_RUN_REAL=1`（§4.4） |
| 多个依赖 spec 的自测突然 FAIL（rc=4），信息是 `读 spec 失败` | 环境里留着 `G01_RUN_REAL=1`（强制要求 spec 存在） | `unset G01_RUN_REAL`，或把 spec 导出到 `.runs/G01/qwen4-main.spec.json`（§2.1） |
| `runtime_e06_selftest` / `runtime_e07_selftest` 报临时目录相关失败 | `TMPDIR` 指向不存在的目录 | `mkdir -p "$TMPDIR"` 后再跑 |
| `runtime_e07_selftest` 偶发失败：`completion callbacks 3, expected 4` | E07 压力用例的已知偶发（H07 四轮 ctest 撞到 3 轮、每次不同用例与轮次；单独重跑 6/6 通过） | 单跑 `./build/runtime_e07_selftest` 确认；不是新改动引入 |
| 生成/服务进程被系统杀掉 | 加载 32.89 GB 权重，峰值 RSS ~32 GB | 保证 ≥64 GB 空闲内存；不要同时跑两个真模型进程 |
| ctest 里有项显示 SKIP 或 `Passed` 但用例数变少 | 门控，不是失败 | 见 §4.4 |

---

## 2. 启动

### 2.1 模型目录与 spec 导出

`<MODEL_DIR>` 内容（真模型用例与 16 步基线按这组文件名找权重）：

| 文件 | 用途 |
|---|---|
| `Qwen4-35B-A3B-Q4_K_M-0000{1,2,3}-of-00003.gguf` | 主模型三分片（分词器取自含 tokenizer KV 的那片，代码逐片尝试） |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf` | 多模态投影（本手册流程不读；目录约定带它） |
| `mtp-Qwen4-35B-A3B-Q4_0.gguf` | MTP 侧车（I04 投机草稿源；仅 `QWEN4EXP_DRAFT_MTP=1` 且选 mtp 时用） |
| `README.md`、`models/` | 模型元数据（真模型用例按此目录结构找） |

目录里**没有** `spec.json`，而 `generate-qwen4exp` / `serve` 的 `--spec` 缺省是 `<MODEL_DIR>/spec.json`，没有它直接退出 2（`spec.json 不存在: ...`）。先导出：

```sh
mkdir -p .runs/G01
python3 -m gguf.spec_export <MODEL_DIR> --out .runs/G01/qwen4-main.spec.json
md5 .runs/G01/qwen4-main.spec.json
```

预期（实测 11.4 s）：stdout 摘要 `{"ok": true, "model_label": "Qwen4-35B-A3B-Q4_K_M", "architecture": "qwen4exp", "tensor_count": 882, "shard_count": 3}`；产物 230,624 B；md5 `6eb106dd78d9a1f48aed2c8a5f67e14f`。这个 md5 是 H07 候选表与 K04 场景表表头的 `spec_md5`——**指纹失配的根本原因几乎都是 spec 不是这份**。导出到 `.runs/G01/qwen4-main.spec.json` 是约定位置（ctest 真模型 spec 用例默认读它、`G01_SPEC` 可覆盖）；放别处时 CLI 传 `--spec <该文件>`。

### 2.2 `a04 generate-qwen4exp`（离线生成 / 调优）

```sh
build/a04 generate-qwen4exp --model <MODEL_DIR> --spec .runs/G01/qwen4-main.spec.json \
  --prompt hello --max-tokens 16 --out .runs/L05/gen-hello-16.jsonl
```

| 参数 | 必填 | 说明（默认） |
|---|---|---|
| `--model <dir>` | 是 | 模型目录；不是目录 → rc=2 `--model 不是目录` |
| `--spec <spec.json>` | 否 | 缺省 `<MODEL_DIR>/spec.json`；不存在 → rc=2 `spec.json 不存在: ...` |
| `--prompt <text>` | 与 `--ids` 二选一 | 文本 prompt，经 G00-tok 分词（`QWEN4EXP_TOK_MODEL` 可覆盖分词器 GGUF） |
| `--ids <file\|->` | 与 `--prompt` 二选一 | 每行一个十进制 token id 的文本文件；`-` 读 stdin；空文件或非法行 → rc=2 |
| `--max-tokens <N>` | 否 | 1..1000000，缺省 16（usage 把它写成必填形式，源码初值就是 16） |
| `--eos-id <id>` | 否 | 缺省取 spec 的 `tokenizer.eos_id`（主模型 248046） |
| `--max-ctx <N>` | 否 | 1..16777216，缺省 4096 |
| `--out <jsonl>` | 否 | 不传写 stdout；JSONL 每 token 一行 `{"step":k,"token":id}`，末行 `{"usage":{...}}` |
| `--tune <table.json>` | 否 | 启用 H07 候选表（§3.2）；不传 = G10 原路径 |
| `--tune-ref <jsonl>` | 否 | 外部基线 ref（`--out` 的 JSONL 或每行一个 id 的文本）；不传时 tune 先跑一遍全关基线再对拍 |
| `--tune-report <json>` | 否 | 写 tune 结果报告（字段见 §3.2）；写失败 rc=4 |
| `--help` / `-h` | — | 打印 usage 到 stderr，rc=0 |

运行表现（实测，干净环境）：stderr 两行——

```
g09: weights loaded: 32886810624 bytes (32.89 GB), chunk cap = min(maxBufferLength, 2GB) = 2147483648 bytes
a04 generate-qwen4exp: gen source=off accept_mode=- k=0 emitted=16 finish=length generate_wall=18.1061
```

`--out` 写 17 行 JSONL，16 步贪心 token 固定为 `[11,353,599,264,3377,440,821,220,18,5188,31915,11,353,557,5442,264]`（md5 `6222ba9f5c925b57a738c812cd66f9f0`，等于 G09 oracle 与 G10 ref-128 前 16 步）。本次实测整条命令 24.7 s（其中生成墙钟 18.1 s；首步含 32.89 GB 权重加载 ~6 s）。

退出码：0 正常；2 用法/参数/表/override 错；3 模型/spec 被拒（`SpecError`/`IoError`）；4 生成或会话运行失败（含 `finish_reason=cancelled`、写文件失败）。SIGINT 取消 → 结束为 `cancelled`、rc=4。

### 2.3 `a04 serve`（本地 HTTP/1.1 + SSE 服务）

```sh
build/a04 serve --model <MODEL_DIR> --spec .runs/G01/qwen4-main.spec.json --port 18319 &
# 预期 stderr 三行：
#   a04 serve: listening on http://127.0.0.1:18319 (model=Qwen4-35B-A3B-Q4_K_M max_ctx=4096)
#   g09: weights loaded: 32886810624 bytes (32.89 GB), chunk cap = min(maxBufferLength, 2GB) = 2147483648 bytes
#   a04 serve: ready (Qwen4-35B-A3B-Q4_K_M, 32886810624 bytes weights)
```

启动顺序：先监听（此时 `/health` 返回 200 `status:"loading"`，其余端点 503 `model_not_ready`）→ 加载权重（~6.5 s）→ `/health` 变 `status:"ok"`。只监听 `127.0.0.1`（硬编码回环）。缺 `--model` / 目录不存在 / spec 不存在 / env 非法 / 场景表拒载 → rc=2，原因在 stderr。

**参数表**（CLI 优先于 env；env 的 0 与未设等效，保持默认）：

| 参数 | 对应 env | 默认 | 范围/说明 |
|---|---|---|---|
| `--port <N>` | `QWEN4EXP_SERVE_PORT` | 8317 | 0..65535；`--port 0` = 临时端口（测试用）。**默认 8317 可能已有服务，起自己的实例时换端口** |
| `--max-ctx <N>` | `QWEN4EXP_SERVE_MAX_CTX` | 4096 | 1..2^24 |
| `--workers <N>` | `QWEN4EXP_SERVE_WORKERS` | 4 | 1..64；**实际 worker 数 = max(workers, max_queue + 2)**（默认 10；`/health.workers` 回报实际值，最大 66） |
| `--max-queue <N>` | `QWEN4EXP_SERVE_MAX_QUEUE` | 8 | 1..64；未结束请求（排队+运行）上限，超出 429 `queue_full` |
| `--max-concurrent <N>` | `QWEN4EXP_SERVE_MAX_CONCURRENT` | 2 | 1..64；同时打开的会话上限，其余排队 |
| `--eos-id <id>` | — | spec 的 `tokenizer.eos_id` | ≥0 |
| — | `QWEN4EXP_SERVE_HOST` | 空 | 只接受 `127.0.0.1` 或空；其它值启动即拒（rc=2） |
| — | `QWEN4EXP_SERVE_HEARTBEAT_MS` | 10000 | 1..600000；SSE 空闲超过该间隔发一行 `: keepalive` 注释帧。usage 写「0 = off」，但源码对 0 与未设同样处理（保持 10000）；env 不能关心跳 |
| — | `QWEN4EXP_SERVE_MAX_BODY` | 1 MiB | 1..67108864（64 MiB）；`Content-Length` 超过 → 413 |
| — | `QWEN4EXP_PREFIX` / `QWEN4EXP_PREFIX_DOMAIN` | 关 / 空 | 见 §3.4 J 组；`PREFIX=1` 需要 `PAGED=1`，缺则启动 rc=2 |
| — | `QWEN4EXP_AUTOTUNE` 等 | 关 | 见 §3.3 |

**端点**（详见 `.runs/J05/REPORT.md` §1；错误统一 `{"error":{"code","message","status"}}`）：

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 始终 200。字段：`status`（`ok`/`loading`/`error`）、`model`、`weights`、`scheduler`（`idle`/`busy`）、`active`、`queued`、`outstanding`、`max_queue`、`max_concurrent`、`max_ctx`、`workers`、`heartbeat_ms`、`jobs_submitted`、`jobs_completed`、`detail`；`PREFIX=1` 时多 `prefix{...}`；`AUTOTUNE=1` 时多 `autotune{...}`（默认都没有） |
| `GET /v1/models` | 单模型列表（`id`、`context_length`、`max_output_tokens`）；未就绪 503 |
| `POST /v1/chat/completions` | 请求体顶层只收 `model`、`messages`、`max_tokens`、`stream`、`request_id`（仅 `PREFIX=1` 时另有 `domain`）；`messages[]` 每项只收 `role`（system/user/assistant）与 `content`；按 `role: content\n` 逐条拼成 prompt 再分词（所以 `user: hello\n` 的 token 与 CLI `--prompt hello` 不同）。`max_tokens` 缺省 `min(32, max_ctx - prompt)`、上限 4096。其它字段（如 `temperature`）400 `unsupported_parameter` |
| `POST /v1/cancel` 或 `DELETE /v1/chat/completions/{request_id}` | 取消排队/运行中的请求；未知 id 404 `request_not_found` |
| `GET /debug/blocks`、`POST /debug/pressure` | 仅 `PREFIX=1` 时存在（否则 404）；块日志/池水位/前缀计数、压力注入（J06） |

响应与 SSE：非流式 200 JSON 含 `choices[0].message.content`、`token_ids`、`finish_reason`（`eos`/`length`/`cancelled`/`error`）、`usage`、`plan`。`stream:true` → `Content-Type: text/event-stream; charset=utf-8`，每 token 一条 `event: delta`（`data: {"request_id","index","token_id","text"}`），空闲超心跳发 `: keepalive` 注释帧，最后唯一一条 `event: done`（`token_ids`、`finish_reason`、`usage`、`plan`）；没有 `data: [DONE]`。重复 `request_id` + 相同 payload → 返回同一结果（不新建 job）；同 id 不同 payload → 409 `duplicate_request_id`；`srv-` 前缀保留给服务端自动 id。

常见错误码：400 `invalid_json` / `invalid_request` / `unsupported_parameter` / `capacity_exceeded` / `empty_prompt` / `unsupported_transfer_encoding`；404 `not_found` / `model_not_found` / `request_not_found`；405 `method_not_allowed`（带 `Allow`）；409 `duplicate_request_id`；413 `payload_too_large`；415 `unsupported_media_type`（Content-Type 须 `application/json`）；429 `queue_full`；431 `header_too_large`；500 `generation_failed`；503 `model_not_ready` / `shutting_down`；505 `http_version_not_supported`。

冒烟（实测，用自己占的空闲端口，例如 18319）：

```sh
curl -s http://127.0.0.1:18319/health
curl -s http://127.0.0.1:18319/v1/models
curl -s -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-Q4_K_M","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"stream":false}' \
  http://127.0.0.1:18319/v1/chat/completions
# 预期：content "bot: hi there"，token_ids [6132,25,15131,1017]，finish_reason "length"，HTTP 200
# /health 预期（默认参数）：status ok、max_queue 8、max_concurrent 2、max_ctx 4096、workers 10、heartbeat_ms 10000
```

停服见 §5.1。

---

## 3. 选计划（调优）

三种方式，按场景取一：

| 场景 | 用什么 | 一句话 |
|---|---|---|
| CLI 单次生成 / 基准 / 批量脚本 | **H07 tune 表**：`--tune engine/qwen4exp_tune_table.json` | 按 prompt token 数选档，自动套推荐组合并做前 16 步对拍，失配自动降级回全关 |
| 常驻 `a04 serve` | **K04 场景表**：`QWEN4EXP_AUTOTUNE=1` | 启动 + 运行期按「冷热 / 内存水位 / 指纹 / load」选档，写 tune 组合 env（显式 env 优先） |
| 只想要一个固定组合 / 做对照 | 手动设 `QWEN4EXP_H*` env（§3.4），或不设（= 全关基线） | `QWEN4EXP_FORCE_BASELINE=1` 是绝对基线锚点（压过一切） |

### 3.1 推荐组合速查（= H07 候选表定稿）

| 档位（prompt token 数） | 推荐组合（env 打开项） | `min_tokens` | 留出集正式数字（全关 → 推荐，N=10 对，10/10 对为负） |
|---|---|---|---|
| `decode_t1`（T=1；T=0 也归此档） | `H05_BATCH` + `H03_FUSE_HC` + `H03_FUSE_RESNORM` + `H03_FUSE_ROPE_CACHE` | 8 | EN 1174.9→454.5 ms/token（−60.7%）；ZH 1164.4→450.0（−61.4%） |
| `prefill_t5`（T=5；**T=8–19 也按最近档归这里**） | 同 `decode_t1` | 8 | 4084.2→938.9 ms/append（−77.1%） |
| `prefill_t64`（T=64） | 上面四项 + `H06_GROUP` + `H04_SIMDGROUP` | 8 | 48253.3→2923.1 ms/append（−94.0%） |
| `prefill_t256`（T=256） | 同 `prefill_t64` | 8 | 205479.1→11316.3 ms/append（−94.5%） |

说明：`H05_BATCH=1` 隐含 H02 偏移直取布局（`H02_PACK` 不再改变行为）；`H03_FUSE_HC=1` 时 `H03_FUSE_GATE` 不生效（被吸收）；`H03_FUSE_OUTARGMAX` 是负结果，不进表。**T=8–19 插值缺口**（表 note 已写）：该区间归 `prefill_t5` 档（无 H06），但 T≥8 时 H06 阈值满足，可能次优——覆盖办法：`QWEN4EXP_TUNE_SIZE=prefill_t64`，或 `QWEN4EXP_TUNE_ON=H06_GROUP`。以上数字只在 H07 独占静机窗口成立；共享机上绝对值会飘（L03 实测 decode 638.7 ms/token，同二进制定因为机器/GPU 状态差），只信同轮配对差。

### 3.2 H07 tune（CLI 编排层：`--tune`）

数据文件 `engine/qwen4exp_tune_table.json`（md5 `665d4633c0b477483e085f69e37c6b3a`），加载代码 `engine/qwen4exp_tune.{hpp,cpp}`。

**表结构**（`version: 1`）：

```
{ version, model, protocol,
  fingerprint: { spec_md5, model, device, built_from, max_ctx },   # 只 spec_md5 参与校验
  sizes: { decode_t1, prefill_t5, prefill_t64, prefill_t256 }:
        { tokens, label, combo: {9 个开关名: 0|1}, min_tokens, note },
  banned:  [ { name, reason } × 6 ],        # 禁用清单（只作文档，无代码强制）
  holdout: { prompts: [ { id, size, lang, domain, max_tokens, text, note } × 5 ] } }
```

9 个开关名：`H02_PACK`、`H03_FUSE_HC`、`H03_FUSE_GATE`、`H03_FUSE_RESNORM`、`H03_FUSE_ROPE_CACHE`、`H03_FUSE_OUTARGMAX`、`H04_SIMDGROUP`、`H05_BATCH`、`H06_GROUP`（对应 env `QWEN4EXP_<名>`）。

**档位选择**：按 prompt 的 token 数（不是字数）。`tokens ≤ 1` → `decode_t1`；精确等于 5/64/256 取对应档；其它按与各档 log2 距离取最近（平手取小档）。`QWEN4EXP_TUNE_SIZE` 可强制档位。

**表项级 override（env，仅 `--tune` 时读）**：

| env | 作用 | 取值 |
|---|---|---|
| `QWEN4EXP_TUNE_OFF` | 从表项组合里逐项关 | 只写开关名，逗号/空格分隔（如 `H03_FUSE_ROPE_CACHE`；不接受 `=0/1` 写法）；未知名字 rc=2 |
| `QWEN4EXP_TUNE_ON` | 在表项组合上逐项开 | 同上，如 `H06_GROUP`；与 OFF 同时指定同一项 → rc=2 |
| `QWEN4EXP_TUNE_ALL_OFF` | 全部关（忽略表项组合），仍保留档位/阈值 | 只认 `"1"` 或 `"0"`/未设 |
| `QWEN4EXP_TUNE_SIZE` | 强制档位 | `decode_t1`/`prefill_t5`/`prefill_t64`/`prefill_t256`；未知值 rc=2、不碰设备 |

生效顺序：`FORCE_BASELINE=1` 压过一切（全关、min_tokens 0）；否则从表项组合出发 → `ALL_OFF=1` 先清成全关 → `TUNE_OFF` 逐项关 → `TUNE_ON` 逐项开（所以 ON 可以在 `ALL_OFF` 之上再开某一项）。生效时 tune 会把 9 个开关和 `QWEN4EXP_H06_MIN_TOKENS` 用 `setenv` 写进本进程（所以 `--tune` 期间手动设的这 9 个 env 不起作用，要用 OFF/ON 表达）。

**指纹**：表头 `fingerprint.spec_md5 = 6eb106dd78d9a1f48aed2c8a5f67e14f` 与当前 `--spec` 文件 MD5 比对。不符或读失败 → stderr 警告 `警告: 候选表 fingerprint.spec_md5=... 与当前 spec(...) 不符 → 强制全关（G10 路径）` + 全关运行；报告里 `fingerprint_ok=false`。

**失配降级**：组合生效后，前 16 步 token 逐 id 与全关基线对拍（`compared = min(16, max(len))`）。有两种 ref：
- 不给 `--tune-ref`（默认）：先跑一遍全关基线，再跑组合，再对拍（本次实测：decode 档 16 步整条命令 36 s，含两次运行；stderr `detail="match (baseline run first)"`）。失配 → 采用已得的全关结果，`fallback=true`、`from_baseline_run=true`；
- 给 `--tune-ref <jsonl|ids.txt>`：只跑组合再对拍；失配 → 写全关 env 重跑一遍 G10，`fallback=true`、`ref_source="file"`。ref 可读 `--out` 的 JSONL（忽略 `usage` 行）或每行一个 id 的文本。
- 任一不一致（含提前 EOS）→ `first_diff` 记首个不一致步，`detail` 形如 `mismatch at step 3 of 16 (tuned=… baseline=…) → all-off (G10 rerun)`（无 ref 时为 `→ all-off (baseline run result)`），并把进程 env 切回全关。组合本身全关时只跑一次，`detail="all-off"`。

**`--tune-report` 字段**（实测输出）：`size`、`label`、`combo`（`+` 连接的名字，全关时 `all-off`）、`combo_env`（9 项 `名=0/1`）、`min_tokens`、`fingerprint_ok`、`fallback`、`from_baseline_run`、`compared`、`first_diff`（一致为 −1）、`detail`、`ref_source`（`baseline-run` / `file`）。

本次实测（`--prompt hello`，16 步，`.runs/L05/tune-report.json`）：

```
tune size=decode_t1 label=recommended combo=H03_FUSE_HC+H03_FUSE_RESNORM+H03_FUSE_ROPE_CACHE+H05_BATCH
min_tokens=8 fallback=0 compared=16 first_diff=-1 detail="match (baseline run first)"
```

输出 JSONL md5 与全关完全相同（`6222ba9f…`）。

**查表用的小抄**：`banned` 六条 = `H03_FUSE_OUTARGMAX@all`（−0.2 ms/token 噪声内）；`H06_GROUP+H05_BATCH@decode_t1(强制MIN_TOKENS=1)`；`H06_GROUP+H05_BATCH@prefill_t5(强制MIN_TOKENS=1)`；`H04_SIMDGROUP+H05_BATCH@T<8(H06未激活)`（变慢组合：decode 单跑 21.0 s vs H05 13.3 s vs 全关 22.2 s）；`H04_SIMDGROUP+输出头形状(T=1,2048x248320)`（0.56×）；`H06_GROUP` 单开（无 H02/H05 时空开关）。

### 3.3 K04 autotune（serve 编排层：`QWEN4EXP_AUTOTUNE=1`）

数据文件 `engine/qwen4exp_scenario_table.json`（表头 `tune_table_md5=665d4633c0b477483e085f69e37c6b3a`、`spec_md5=6eb106dd…`、`model=Qwen4-35B-A3B-Q4_K_M`），代码 `engine/qwen4exp_autotune.{hpp,cpp}` + `runtime/force_baseline.hpp`。**仅 `a04 serve` 在 `QWEN4EXP_AUTOTUNE=1` 时进入**；不设时 serve 不读表、不写 env、`/health` 无 `autotune` 字段（与默认逐字节一致）。

**16 个场景键** = 4 维 × 2 档：`phase=<cold|warm>;mem=<low|high>;fp=<match|mismatch>;load=<low|high>`。维度口径：`phase` 权重加载后是否完成过请求（cold→warm）；`mem` = J03 池水位 `live / QWEN4EXP_J03_QUOTA_BYTES` ≥ 0.70（表内 `thresholds.pressure_high_ratio`），quota 未设观测不到 → low；`fp` = 联合指纹（spec md5 + model_label + tune 表文件 md5）任一失配/缺失 → mismatch；`load` = 1 分钟 loadavg ≥ 6.0（`thresholds.load_high`，温度用 load 代理；serve 运行期有 10% 回落迟滞）。

**场景 → 配置（5 档 profile）**：

| profile | 触发（fp=match） | tune 组合（9 开关） | min_tokens | serve 并发/队列 | J03 evict/pressure | 草稿源 |
|---|---|---|---|---|---|---|
| `cold_warmup` | cold、mem=low | H05_BATCH + H03 HC/RESNORM/ROPE_CACHE | 8 | 1 / 4 | 开 / 关 | off |
| `aggressive` | warm、mem=low、load=low | H05+H06+H03 HC/RESNORM/ROPE_CACHE+H04 | 8 | 2 / 8 | 开 / 关 | lookup |
| `conservative` | warm、mem=low、load=high | 同 `cold_warmup` | 8 | 1 / 4 | 开 / 关 | off |
| `pressure` | mem=high（任意 phase/load） | H05 + H03 HC/RESNORM（关 H04/H06/ROPE_CACHE） | 8 | 1 / 2 | 开 / 开 | off |
| `baseline`（决策器名 `baseline_fingerprint_mismatch`） | fp=mismatch | all-off | 0 | 2 / 8 | 关 / 关 | off |
| `forced_baseline` | `QWEN4EXP_FORCE_BASELINE=1` | all-off（不读表） | 0 | 2 / 8 | 关 / 关 | off |

**优先级链**：`QWEN4EXP_FORCE_BASELINE=1` ＞ 显式 env（进程 env 非空 + CLI `--max-concurrent/--max-queue`）＞ 场景表 ＞ 默认基线。相关 env：`QWEN4EXP_AUTOTUNE`（只认 `"1"`）、`QWEN4EXP_SCENARIO_TABLE`（默认仓库内 `engine/qwen4exp_scenario_table.json`）、`QWEN4EXP_TUNE_TABLE`（默认 `engine/qwen4exp_tune_table.json`，只用于算 md5 指纹）。

**不兼容防护**：表加载期静态校验 16 键齐全 + 卡层守卫（R1 `H06_GROUP` 需 `H02_PACK`|`H05_BATCH`；R2 `H04_SIMDGROUP`+`H05_BATCH` 需 `H06_GROUP`；R3 `J03_PRESSURE` 需 `J03_EVICT`），坏表整表拒载 → serve 启动 rc=2（stderr `a04 serve: autotune 场景表拒载: ...`）。决策层对显式 env 造成的守卫违反强制收敛并在决策记录 `repairs` 里写明。

**可观测**：每次决策写 stderr `a04 serve: autotune decision seq=N scenario=<键> profile=<档> combo=<组合> repairs=<n> reason=<依据>`，空闲真正写 env 时再写 `autotune applied seq=N ... (idle)`；`GET /health` 的 `autotune` 字段含 `enabled`、`force_baseline`、`decisions`、`current{seq, scenario{key,...}, profile, reason, fingerprint{status,mismatched[]}, selected{combo, min_tokens, serve, j03, draft_source,...}, sources{20 个 env → 来源}, repairs}`、`history`（最近 8 条）、`applied_at_startup`、`apply_scope`。

**已知限制**：serve 并发/队列与 J03 策略只在启动时固定（`applied_at_startup` 是实际生效值；运行期重决策只重写 tune 组合/草稿源 env，且需无活动请求时才写）；草稿源只落 env，serve 不消费（aggressive 的 lookup 在 serve 无效果）；`--tune` 不接 serve（两者是不同入口）。

### 3.4 各阶段开关总表（`QWEN4EXP_*` 索引）

取值识别分两种：**「只认 1」** = 仅当值恰好是 `"1"` 才开，其它（含 `true`、`0`、空）都算关；**「1/true/on」** = `1`/`true`/`on` 开，`0`/`false`/`off`/空关，其它非法值报错。默认全部关（未设 = 关 = 各阶段合入前的路径）。「风险」列是使用前要知道的已知副作用/限制。

#### 性能候选（H02–H06；CLI 与 serve 都生效）

| 开关 | 作用 | 默认 | 取值 / 依赖 | 风险与备注 |
|---|---|---|---|---|
| `QWEN4EXP_H02_PACK` | H02：`mul_mat_id` 按 `id×sliceBytes` 偏移直取专家切片，去掉 `copy_w` 重拷 | 关 | 只认 1 | 两态逐位相同（合成+真权重+G10 replay）；`H05_BATCH=1` 时隐含生效，本开关不再改变行为 |
| `QWEN4EXP_H03_FUSE_HC` | H03：HC down+inject 合成一次 `rows=hc_lr+hc` gemm + `hc_split_silu` 分段 | 关 | 只认 1 | 逐位等价（无 H04 同开时）；开时 `H03_FUSE_GATE` 被吸收不生效 |
| `QWEN4EXP_H03_FUSE_RESNORM` | H03：`hc_combine_norm` 单核两出口（combine + 下一趟 grouped RMSNorm） | 关 | 只认 1 | 逐位等价；收益小（pre64 消融 +0.51%） |
| `QWEN4EXP_H03_FUSE_GATE` | H03：down 投影 + silu 单核（F32/Q8_0/BF16） | 关 | 只认 1 | 与 `FUSE_HC` 同开时不生效；融合核无 simdgroup 版本，与 H04 同开只差末位 |
| `QWEN4EXP_H03_FUSE_ROPE_CACHE` | H03：pooled rope 按块位置缓存 | 关 | 只认 1 | 缓存是派生量：`branch/accept/discard/fork/clear` 后作废重算（ifix 已修 rope cache × 事务/投机）；与 `H05_BATCH` 同开缓存优先；pre64 消融 +3.0% |
| `QWEN4EXP_H03_FUSE_OUTARGMAX` | H03：输出头最大值融合 | 关 | 只认 1 | **负结果** −0.2 ms/token 噪声内，不推荐（banned） |
| `QWEN4EXP_H04_SIMDGROUP` | H04：Metal `simdgroup_matrix<float,8,8>` 新内核分派（HC 的 Q8_0/Q4_K gemm、MoE `mul_mat_id`、共享专家） | 关 | 只认 1 | **不逐位**（档 B 容差、argmax 全同）；`H04+H05` 且 H06 未激活（T<8）是变慢组合（H04 分支优先于 H05 合批）；T=1 输出头形状 0.56×；`gdn.in_proj` 与 HC ffn BF16 未覆盖 |
| `QWEN4EXP_H05_BATCH` | H05：`submitBatch` 合批——MoE 每 (token×专家) 的 `copy_x→gemv_q4_k_offset→copy_y` 编进同一批一次 wait；pooled rope 走 `rope_batch` | 关 | 只认 1 | 逐位等价；隐含 H02 布局；与 `FUSE_ROPE_CACHE` 同开时缓存优先（pooled rope 不合批）；CLI 对非 `0/1` 的值会在 stderr 提示并按关处理 |
| `QWEN4EXP_H06_GROUP` | H06：同层专家跨位置聚组，每专家一次多位置 `gemm_q4_k_offset` + 散射回原 slot 布局 | 关 | 只认 1；需 `H02_PACK=1` 或 `H05_BATCH=1`（都不满足 = 空开关，不报错） | 还要求本次 append/块 tokens ≥ `H06_MIN_TOKENS`；`H05+H06` 时聚组优先于 H05 合批；T=1 decode 默认不激活（强制开 wall +9.8%）；与 H03/H04 的部分组合无专项对拍，以 token 一致为准 |
| `QWEN4EXP_H06_MIN_TOKENS` | H06 的位置数阈值 | 8 | 十进制非负整数；非法 → 8；0 = 不设阈值 | 按**单次 append 的 tokens** 计（分块预填块 <8 则聚组静默不触发）；`1` 可强制 decode 聚组（不推荐） |

#### 编排与回退锚点（H07 tune / K04 autotune / 强制基线）

| 开关 | 作用 | 默认 | 取值 / 依赖 | 风险与备注 |
|---|---|---|---|---|
| `QWEN4EXP_FORCE_BASELINE` | 绝对基线锚点：所有优化开关按关处理（H02–H06、H07 tune 组合、I 投机、J 分页/前缀/调度器/分块/驱逐/压力/快照、K04 场景表），压过显式 env 与场景表 | 关 | 只认 1；CLI 与 serve 都生效 | 不确定时的一键回退；不涉及无开关路径 |
| `QWEN4EXP_AUTOTUNE` | serve 启用 K04 场景表决策 | 关 | 只认 1；仅 `serve` | 见 §3.3 限制（并发/J03 启动固定；草稿源 serve 不消费） |
| `QWEN4EXP_SCENARIO_TABLE` | serve 场景表路径覆盖 | 仓库内 `engine/qwen4exp_scenario_table.json` | 非空路径；坏表启动 rc=2 | 场景表自身 md5 不进联合指纹 |
| `QWEN4EXP_TUNE_TABLE` | serve autotune 用来算联合指纹的 tune 表路径 | 仓库内 `engine/qwen4exp_tune_table.json` | 非空路径；读失败 → 指纹失配 → 强制基线 | 改了 tune 表而不同步场景表表头 → 永远失配 |
| `QWEN4EXP_TUNE_OFF` / `_ON` / `_ALL_OFF` / `_SIZE` | CLI `--tune` 的表项级覆盖 | 未设 | 见 §3.2；非法值 rc=2 | 只在 `--tune` 时读；`--tune` 会覆盖手动设的 9 个 H 开关 env 与 `H06_MIN_TOKENS` |

#### 其他实验（K02 重叠；默认关，负结论，不进 tune 表 / 场景表）

| 开关 | 作用 | 默认 | 取值 / 依赖 | 风险与备注 |
|---|---|---|---|---|
| `QWEN4EXP_K02_OVERLAP` | K02：草稿(k+1) 与 verify(k) 并发重叠 | 关 | 只认 1；还要求胶水带草稿回调（dflash 源 + `SPEC=1`） | **负结论**：配对 5 对 gen_wall 全部更长（中位 +44%），命中 0/5；不接 tune/场景表；不推荐 |
| `QWEN4EXP_K02_SPEC_S` | K02 重叠时假设的接受位数 s_hat | 1 | 0..6；非法值按 1 | 仅 K02 实验用 |

#### 精度实验（K03；默认全关，「不批准降质」，不进 tune 表 / 场景表）

| 开关 | 作用 | 默认 | 取值 / 依赖 | 风险与备注 |
|---|---|---|---|---|
| `QWEN4EXP_K03_KV_F16` | KV cache f16 存储语义（写后舍入模拟） | 关 | 只认 1；**与 `QWEN4EXP_PAGED=1` 互斥**（open 拒收 InvalidArgument，CLI rc=2） | 有损观察点：16 步 16/16、128 步 argmax 128/128 但 logits 漂移峰值 3.57（非单调）；只记字节账 −80 MiB，缓冲仍 f32 分配 |
| `QWEN4EXP_K03_IDX_F16` | indexer cache f16 | 关 | 同上 | 有损观察点：16 步逐位同、128 步 128/128，step 43 起漂移 1.30；−10 MiB |
| `QWEN4EXP_K03_SSM_F16` | SSM state f16 | 关 | 同上 | **有损，不建议**：128 步 76/128（首翻 step 60）；−60 MiB |
| `QWEN4EXP_K03_HC_F16` | HC 残差流 f16 | 关 | 同上 | **明显有损，不建议**：hello 15/16、128 步 20/128 |
| `QWEN4EXP_K03_LOGITS_OUT` | 对拍用：把每步 logits 写到该路径，并打一行 `k03 precision switches:` stderr | 不设 | 文件路径 | 只用于观测；不设时行为不变 |

#### 投机与草稿源（I02–I07；**只走 `a04 generate-qwen4exp` CLI**，serve 不消费）

| 开关 | 作用 | 默认 | 取值 / 依赖 | 风险与备注 |
|---|---|---|---|---|
| `QWEN4EXP_SPEC` | 投机总开关（I02 验证器 + I-int 驱动） | 关 | 只认 1；关 = G10 原路径，其余投机 env 一律不读；`FORCE_BASELINE` 关 | 硬门：投机贪心 == 无投机逐位；已知相对 H07-tuned 基线在留出集无稳定净胜（I07 负结论），默认不建议用于追求速度 |
| `QWEN4EXP_DRAFT_SOURCE` | 选草稿源 | 未设（无源） | `lookup` / `mtp` / `dflash` / `adaptive`；其它值按无源处理（空块退回单步，token == G10） | 仅 `SPEC=1` 时消费；要用某源须同时开它自己的 `QWEN4EXP_DRAFT_*` |
| `QWEN4EXP_ADAPTIVE` | 自适应选择器 | 关 | 只认 1；等价 `DRAFT_SOURCE=adaptive` | 采样模式下自适应观测断线（停在首候选）；成本模型为硬编码常数 |
| `QWEN4EXP_DRAFT_LOOKUP` | lookup 草稿源（本会话 n-gram 查重，纯 CPU） | 关 | 只认 1 | 只读本会话历史（隐私红线）；source=lookup 但本开关未开 → 源不可用 → 空块单步 |
| `QWEN4EXP_DRAFT_MTP` | MTP nextn 侧车草稿源 | 关 | 只认 1 | 侧车缺文件 → rc=2 `MTP 侧车加载失败 (...)`；内联开销约 trunk step 的 4–5% |
| `QWEN4EXP_DRAFT_DFLASH` | DFlash2 块预测草稿源 | 关 | 只认 1 | 纯 CPU 前向 ~4 s/次；缺目录 → rc=2 `DFlash2 模型加载失败 (...)` |
| `QWEN4EXP_MTP_SIDECAR` / `QWEN4EXP_MTP_MODEL_DIR` | MTP 侧车文件 / 模型目录覆盖 | `$HOME/local-ai/models/qwen4-35b-a3b-gguf/mtp-Qwen4-35B-A3B-Q4_0.gguf` | 路径 | MTP 侧车加载失败为明确错误 |
| `QWEN4EXP_DFLASH_DIR` | DFlash2 模型目录覆盖 | `$HOME/local-ai/models/qwen4-35b-a3b-dflash2` | 路径 | 同上 |
| `QWEN4EXP_SPEC_K` | 每轮请求草稿块长 | 4 | 1..8；非法值 stderr 警告并按 4 | k=1 永不净胜 |
| `QWEN4EXP_ACCEPT_MODE` | 接受 m<k 时的处理 | `replay` | `replay` / `truncate`；其它值警告并按 replay | truncate 相对 replay 明确更快（I07），但相对 H07-tuned 仍无稳定净胜 |
| `QWEN4EXP_SAMPLING` | 采样模式（温度/top-k/top-p/拒绝校正） | 关 | 只认 1；只在 `SPEC=1` 时生效，否则仍走 G10 贪心 | 采样 × MTP/DFlash 真实源闭环未接线（lookup 可用，mtp/dflash 退回单步采样） |

#### 上下文 / 多会话 / 服务（J01–J06）

| 开关 | 作用 | 默认 | 取值 / 依赖 | 风险与备注 |
|---|---|---|---|---|
| `QWEN4EXP_PAGED` | J01 按需分页会话（页表/引用计数/尾页 COW） | 关 | 1/true/on；非法值 open 拒收；与任一 K03 开关互斥；`PREFIX=1` 的前置 | `FORCE_BASELINE` 门控；CLI 与 serve 都读 |
| `QWEN4EXP_PAGE_TOKENS` | 每页 token 数 | 32 | 正整数、4 的倍数、≤ max_ctx；非法 open 拒收；`PAGED` 关时不检查 | 页数超上限报 `max_ctx` 相关 InvalidArgument |
| `QWEN4EXP_PREFIX` | J02 同域最长精确前缀匹配 + 检查点续起 | 关 | 1/true/on；非法值启动 rc=2；**需要 `PAGED=1`**（serve 启动即校验，缺则 rc=2）；只 `a04 serve` 消费（CLI 不读） | `FORCE_BASELINE` 关；异租户/变模板/哈希冲突不复用；检查点 ≈60 MiB/个 |
| `QWEN4EXP_PREFIX_DOMAIN` | 默认隔离域 | 空 | ≤256 字节无 NUL；非法启动 rc=2 | 空 = 只有请求体带 `domain` 字段的请求走前缀（隐私红线：默认域为空不启用） |
| `QWEN4EXP_J03_EVICT` | J03 无引用检查点 LRU 驱逐 | 关 | 1/true/on；`FORCE_BASELINE` 关 | 需要前缀索引；被驱后请求重算（`recomputed_after_eviction`），token 不变 |
| `QWEN4EXP_J03_PRESSURE` | J03 三级压力降级（L1 驱逐无引用 → L2 驱逐非活跃 → L3 拒登记+暂停快照） | 关 | 1/true/on；**需要 `J03_EVICT=1`**（否则空开关） | 非错误；水位口径 live/quota |
| `QWEN4EXP_J03_QUOTA_BYTES` | 池配额（字节，十进制） | 0（不设） | 无符号整数 | quota=0 → 水位观测不到（K04 mem 永远 low；pressure 不触发） |
| `QWEN4EXP_SNAPSHOT` | J03 可选本地快照落盘 | 关 | 1/true/on；需要 `J03_EVICT=1` | 默认不落盘；仅白名单域 + 显式声明才写 |
| `QWEN4EXP_SNAPSHOT_DIR` | 快照目录 | `./.qwen4exp-snapshots` | 路径 | — |
| `QWEN4EXP_SNAPSHOT_DOMAINS` | 快照域白名单 | 空（= 不落盘） | 逗号分隔 | — |
| `QWEN4EXP_SCHEDULER` | J04 调度器（块粒度轮转、取消、块日志） | 关 | 1/true/on；非法值 serve 启动即报（rc=2）、CLI 调用报错；`FORCE_BASELINE` 关 | serve 始终经调度器；CLI 用 `QWEN4EXP_SCHEDULER=1` 才把请求交给调度器 |
| `QWEN4EXP_SCHED_POLICY` | 调度策略 | `rr` | `rr` / `weighted` / `aging`；非法拒收 | — |
| `QWEN4EXP_PREFILL_CHUNK` | 分块预填块大小 | 0（整段一块） | 0 或 4 的正整数倍；非法拒收；`FORCE_BASELINE` 关 | 块大小 <8 时 H06 聚组静默不触发；前缀登记粒度 64 对齐（J06 用 16） |
| `QWEN4EXP_SERVE_PORT` / `_HOST` / `_MAX_CTX` / `_WORKERS` / `_MAX_QUEUE` / `_MAX_CONCURRENT` / `_HEARTBEAT_MS` / `_MAX_BODY` | serve 运行参数 | 见 §2.3 表 | 见 §2.3 表 | 命令行参数优先于 env；`FORCE_BASELINE` 下前缀与 K04 场景覆盖被压过 |

#### 诊断与路径

| 开关 | 作用 | 默认 | 取值 / 依赖 | 风险与备注 |
|---|---|---|---|---|
| `QWEN4EXP_PROFILE` | H01 分项 profile 插桩（各作用域 wall/submit/wait/gpu + 提交次数） | 关 | 只认 1；未设时零开销 | 输出 JSON 到 `QWEN4EXP_PROFILE_OUT`，未设写当前目录 `qwen4exp-profile.json` |
| `QWEN4EXP_PROFILE_OUT` | profile 输出路径 | `qwen4exp-profile.json` | 路径 | — |
| `QWEN4EXP_TOK_MODEL` | 分词器 GGUF 路径覆盖（CLI 与 serve） | 从 `--model` 目录分片里找 | 路径；加载失败回退逐分片尝试 | — |

### 3.5 不要把哪些组合一起开（H07 禁用清单 + K06 合成回归）

- `H03_FUSE_OUTARGMAX`：任何场景都不赚（−0.2 ms/token 噪声内）。
- `H04_SIMDGROUP + H05_BATCH` 且 H06 未激活（T<8）：H04 抢占 H05 合批，MoE 退回逐 slot 同步——decode 单跑 21.0 s vs H05 13.3 s vs 全关 22.2 s。
- `H06_GROUP + H05_BATCH` 在 T=1 强制 `H06_MIN_TOKENS=1`：wall +9.8%。
- `H06_GROUP` 单开（无 H02/H05）：空开关。
- `QWEN4EXP_K03_*` 与 `QWEN4EXP_PAGED=1`：互斥（open 拒收）。
- `QWEN4EXP_PREFIX=1` 不带 `QWEN4EXP_PAGED=1`：serve 启动 rc=2。
- 组合态口径：跨候选同开不承诺逐位（H04 改累加序），以 **token 序列逐 id 一致**为准；H07 已 bisect 185/185 组合前 8–16 步一致；K06 合成/真模型矩阵证「全开叠加态逐个关任一候选 → 回到基线 token」。

### 3.6 一键回到基线（任何不确定的时候）

- 临时对照：所有 `QWEN4EXP_*` 都不设，或显式 `QWEN4EXP_FORCE_BASELINE=1`（压过 tune、场景表与噪声 env；`--tune` 报告会写 `combo=all-off, min_tokens=0, fallback=false`）。
- `a04 serve` 带 `FORCE_BASELINE=1`：`/health.autotune`（若 `AUTOTUNE=1`）显示 `profile=forced_baseline`、`combo=all-off`，serve 并发/队列 2/8。

---

## 4. 故障定位

### 4.1 日志与证据在哪

| 位置 | 是什么 | 是否入库 |
|---|---|---|
| 主仓 `.runs/`（约 1.4 GB） | 各卡证据目录：`H01/ … H07/`、`I01/ … I07/`、`J01/ … J06/`、`K01/ … K06/`、`L04/` 等；每目录有 `REPORT.md` + 原始日志/脚本/数据/表。真模型测试依赖：`G00-pre/`、`G00-oracle-g4/`、`G01/`、`G05/`、`G09/`、`G10/`、`H01/`、`H05/`、`H06/`、`H07/`、`I-int/`（合并卡复制清单 11 个目录，约 153 MB） | 否（`.gitignore` 有 `/.runs/`） |
| `.worktrees/integration/.runs/` | 合并卡证据 `merge-<批次>/evidence.txt`（合并前后 HEAD、门禁数字、日志）；`reviews/*.md`（评审/找茬报告）；`merge-*-2026*/` 产物 | 否 |
| 各实现 worktree 的 `.runs/<卡号>/REPORT.md` | 实现卡的交付报告（如 `.worktrees/L01/.runs/L01/REPORT.md`、`.worktrees/Lfix/.runs/L-fix/report.md`） | 否 |
| `QWEN4EXP_PROFILE=1` 的 `QWEN4EXP_PROFILE_OUT` 或 `qwen4exp-profile.json` | profile JSON：`total_wall_ms`、`totals{submits,waits,submit_ms,wait_ms,gpu_ms}`、各作用域记录（`dec128` 的 `wait−GPU`、提交次数、`mulmatid.batch/grouped/gemv` 等） | 运行产物 |
| `--out <jsonl>`、`--tune-report <json>` | 生成的 token 序列 / tune 结果 | 运行产物 |
| `a04 serve` 的 stderr | `listening on ...`、`g09: weights loaded ...`、`ready (...)`、`autotune decision ...`、`shutting down ...` 及所有错误信息；**serve 不写日志文件，重定向 stderr 才有留存** | 运行产物 |

### 4.2 故障模式 → 定位路径

| 症状 | 先查 | 按结果处理 |
|---|---|---|
| 16 步 token 与基线不一致 | ① 是不是 `--tune` / 设了开关？看 stderr 的 `tune ... combo=... fallback=...` 或 `tune-report.json` 的 `fingerprint_ok/fallback/first_diff/detail`；② `md5 .runs/G01/qwen4-main.spec.json` 是否 `6eb106dd…`；③ 是否开了 K03 有损开关（stderr 有 `k03 precision switches:` 行） | ① `fallback=1` 说明组合失配已自动回全关，输出就是全关结果；`fingerprint_ok=false` 说明 spec 不是表头那份（或用了改过的 tune 表）→ 换回约定 spec 或用原表；② 跑一遍 `QWEN4EXP_FORCE_BASELINE=1`（或全不设 + 不带 `--tune`）看是否回到基线 `[11,353,599,…,264]`：回得来 = 优化组合问题（逐个关定位，H07 bisect 口径）；回不来 = spec/模型/环境变了（比对 spec md5、`.runs/G10/oracle/ref-128.ids.txt`）；③ `K03_HC_F16` 在 hello 上本来 15/16（已知有损）；其余三开关 16 步应与基线一致但属实验，默认关 |
| serve 上 `/health.autotune` 显示指纹失配 / `baseline_fingerprint_mismatch` | `current.fingerprint.status`、`mismatched[]`（`spec_md5` / `model` / `tune_table_md5`） | `spec_md5` → spec 不是 `6eb106dd…`；`tune_table_md5` → tune 表被改（应为 `665d4633c0b477483e085f69e37c6b3a`）或 `QWEN4EXP_TUNE_TABLE` 指错；失配时决策器强制 all-off（安全） |
| 启动 serve 直接退出 2 | stderr 最后一行 | `spec.json 不存在: ...` → 导出 spec（§2.1）；`--model 不是目录` → 路径错；`autotune 场景表拒载: ...` → 场景表缺键/重复/守卫违反/坏 JSON（看信息里的键名，修表或不起 autotune）；`QWEN4EXP_PREFIX=1 需要 QWEN4EXP_PAGED=1` → 补 `PAGED=1` 或关 PREFIX；`QWEN4EXP_SERVE_HOST=... 被拒` → 只许 `127.0.0.1`；`QWEN4EXP_SCHEDULER/... 非法值` → 按提示改成合法值 |
| serve 无响应 / 连接被拒 | `pgrep -fl "a04 serve"`；`lsof -nP -iTCP:<port> -sTCP:LISTEN`；`curl -s http://127.0.0.1:<port>/health`；stderr 是否停在 `listening on ...` 之后 | 进程在、端口 LISTEN 但 `/health` 是 `loading` → 还在加载 32.89 GB 权重（~6.5 s，冷盘更久），等；`status:"error"` → 看 `detail` 与 stderr（权重加载失败 rc=3/4 后进程已退）；进程不在 → 看 stderr（被 OOM 杀 / 端口被占 / 启动校验失败）；`/health` 200 说明服务本身活着，再查路由/字段（错误的请求体得到 400/404 而不是无响应） |
| 请求返回 429 / 503 / 长时间没有输出 | `/health` 的 `active`、`queued`、`outstanding`、`max_queue`、`max_concurrent`、`workers`、`heartbeat_ms`；SSE 是否有 `: keepalive` | 429 `queue_full` → 未结束请求达 `max_queue`，等或调大；503 `model_not_ready` → 权重还在加载；503 `shutting_down` → 正在关停；SSE 长时间无 delta 但有 `: keepalive` → 正常保活（预填阶段），不是卡死；`workers` 应 = max(workers, max_queue+2)（默认 10），控制端点被占满属缺陷，留证据 |
| 想停掉某个请求 | `POST /v1/cancel {"request_id":"..."}` 或 `DELETE /v1/chat/completions/{request_id}` | 返回 `cancelled:true, accepted:true` 表示受理；最终以 `done`/JSON 的终态为准（取消与完成竞态以取消为准） |
| 生成慢 | ① 机器状态：`uptime`（loadavg；H07 在 load ~2.0 的独占窗口测得推荐数字，L03 在慢态下同二进制 decode 638.7 vs 454.5 ms/token）；② 组合是否生效：CLI 看 `--tune` 的 stderr / report，serve 看 `/health.autotune.current.profile` 与 `selected.combo`（或 `env \| grep QWEN4EXP_`）；③ 只读 profile：`QWEN4EXP_PROFILE=1 QWEN4EXP_PROFILE_OUT=/tmp/p.json ...` 看 `totals.wait_ms − gpu_ms` 与 submits | decode 推荐组合后剩余瓶颈仍是等待固定开销（wait−GPU ~199 ms/token，占 44%；1250 次提交/token）——这是 H07/I07 已记录的现状，不是配置错；若看到 `mulmatid.gemv`（而不是 `mulmatid.batch`/`grouped`），说明 H05 没生效或被 H04 抢占（`H04+H05` 且 T<8 是禁用组合）；若 `mulmatid.grouped` 出现在 decode，说明 `H06_MIN_TOKENS` 被设成了 1（强制聚组 +9.8%）；T=8–19 归 `prefill_t5` 档是已知插值缺口（§3.1）；机器不静时只信同轮配对差 |
| autotune 档位与预期不符 | `/health.autotune.current.scenario`（phase/mem/fp/load）与 `history`；stderr 的 `autotune decision` 行 | load 高（≥6.0）会落 `conservative`，热态才升 `aggressive`；`mem=high` 需要设了 `QWEN4EXP_J03_QUOTA_BYTES` 且 live/quota ≥0.70；冷启动第一次决策总是 `cold_warmup`；运行期选中的并发/队列不会热改（看 `applied_at_startup`） |
| 测试里大量 SKIP / `ran` 变小 | 看 SKIP 行里的原因（每条都打 `SKIP <name>: <why>`）与 §4.4 | 补 `.runs/G01/qwen4-main.spec.json`（或 `G01_SPEC=<path>`）；缺 dump/oracle 的用例属按文件存在门控；`G10_RUN_2051=1` 才跑 40 min 的长用例 |
| 报 `position + tokens 超过 max_ctx`（rc=4） | `--max-ctx`（CLI 默认 4096）或 serve `--max-ctx` 与 prompt+max_tokens 的关系 | 调大 `--max-ctx` 或缩短 prompt/`max_tokens`；serve 侧同类错误是 400 `capacity_exceeded`（不静默截断） |
| 明确错误：草稿源不可用 | `QWEN4EXP_SPEC=1` + `DRAFT_SOURCE=mtp` 缺文件 → rc=2 `MTP 侧车加载失败 (...): 侧车文件不可读`；`dflash` 缺目录 → rc=2 `DFlash2 模型加载失败 (...)`；`DRAFT_SOURCE` 写错值 → 按无源处理（空块单步、16/16 一致，stderr `draft_calls=0 empty_blocks=16`） | 检查 `QWEN4EXP_MTP_MODEL_DIR`/`_SIDECAR`/`QWEN4EXP_DFLASH_DIR` 或改用 `lookup`/关掉 `SPEC` |
| 明确错误：坏 tune 表 | rc=2，stderr `...: 候选表 JSON 解析失败: ...` 或 `候选表没有档位 ...` 或 `QWEN4EXP_TUNE_OFF 与 QWEN4EXP_TUNE_ON 同时指定了 ...` | 表坏 / override 冲突；`--tune` 在碰设备前拒收，不会产生不完整输出 |

### 4.3 常见明确错误与退出码

| 退出码 | 含义 | 典型场景 |
|---|---|---|
| 0 | 正常（serve：SIGTERM/SIGINT 优雅关停后也是 0） | — |
| 2 | 非法用法/参数/env/表 | 未知选项；缺 `--model`；`spec.json 不存在`；`--max-tokens 0`；坏 tune 表/override；坏场景表；`PREFIX=1` 缺 `PAGED=1`；`PAGED=1` + `K03_*` 互斥（InvalidArgument）；MTP/DFlash 缺文件；SERVE_* env 越界 |
| 3 | 运行时错误 | 权重加载被拒（SpecError/IoError）；serve 启动失败（绑定端口失败等） |
| 4 | 运行/测试失败 | 生成失败（如 `CAPACITY_EXCEEDED`）；写输出文件失败；`finish_reason=cancelled`；自测有失败项 |
| 5 / 6 | 没有跑任何测试 / 自测模式无用例 | 自测框架 |

K06 故障矩阵（真模型 56/56 PASS）逐行结果在 `.runs/K06/matrix.md` 与 `REPORT.md` §5：可作为「某配置应得什么结果」的对照表（含每个单开关、叠加态逐个关、指纹失配、坏表、FORCE_BASELINE、压力水位、前缀驱逐、草稿源不可用、K03 有损观测 5 行与明确错误 7 行）。

### 4.4 测试 SKIP 与 spec 门控

ctest 的 Python 项与真模型用例靠「文件存在才跑」门控；**SKIP 不算通过**，要分清是缺料跳过还是缺陷。

| 门控 | 影响的对象 | 行为 |
|---|---|---|
| `.runs/G01/qwen4-main.spec.json`（约定路径） | `qwen4exp_plan_selftest`、`k04_autotune_selftest`、`k06_fallback_selftest`；`h07_tune_selftest` 文件存在时才比对表指纹 | 缺文件：plan 1 条 SKIP（`real_spec_main_model`，其余 28 条 PASS，`通过 28 / 失败 0 / 跳过 1`）、k04 1 条 SKIP（`ran=9 failures=0 skipped=1`）、k06 6 条 SKIP（T1、T3–T7；`ran=2 failures=0 skipped=6`）、h07 照跑；均退出 0、ctest 记 Passed。文件在：plan 29/0/0、k04 10/0/0、k06 8/0/0、h07 10/0 |
| `G01_SPEC=<path>` | 上面三个 selftest | 改 spec 路径（一处指定三个共用） |
| `G01_RUN_REAL=1` / `=0` | 同上 | `=1` 强制要求 spec 存在（缺文件 FAIL：plan `失败 1` rc=1；k04 `ran=10 failures=1` rc=4；k06 `ran=8 failures=6` rc=4）；`=0` 强制跳过（即使文件在） |
| `.runs/G00-pre/hello-world.out`、`.runs/G00-oracle-g4/logs/gen-clean.out`、`.runs/G05/qsa-multitok.out`（`G05_QSA_DUMP` 可覆盖） | pytest 的 G00-pre/G02 真值对拍、`qwen4exp_qsa_selftest` 的 dump 锚点 | 缺文件那几条 SKIP（pytest 706 passed, 35 skipped 的完整数需要这些 dump；缺了会变成 702/36 或 703/38，仍通过） |
| `G10_RUN_2051=1` | `qwen4exp_replay_selftest` 的 2051 QSA 路径用例 | 默认 SKIP（单次前向 ~40 min）；另真模型用例缺 `.runs/G09`、`.runs/G10` oracle 时也 SKIP |
| `D0x_RUN_REAL=1`、`F_PRE_SPEC_RUN_REAL=1` | pytest 真模型用例 | 默认跳过，见 README「真模型用例怎么开」；C++ 真模型自测的模型/spec 用 `<前缀>_MODEL_DIR` / `<前缀>_SPEC` 覆盖 |
| `-E matbench` | ctest 排除 B06 GPU 基准自测 | 常规口径跑 `ctest --test-dir build -E matbench --output-on-failure`（79 项）；全量含 matbench 为 80 项 |

只跑某个自测：`./build/<target>`（如 `./build/k04_autotune_selftest`）；ctest 过滤：`ctest --test-dir build -R 'k04_autotune|k06_fallback|qwen4exp_plan' --output-on-failure`。

---

## 5. 停服与回退

### 5.1 停服（SIGTERM 语义：drain）

`SIGTERM` 与 `SIGINT` 进同一个处理器（置停止标志），主循环退出后执行：**停止接受新连接 → 取消全部活动请求 → drain 在途块 → 回收会话/缓冲 → 在途 SSE 连接收到唯一 `event: done`（`finish_reason:"cancelled"`）→ 释放权重 → 返回 0**。stderr 尾行是 `a04 serve: shutting down (stop accepting, cancel active, drain)`。在途连接写超时在 join 前缩到 200 ms（不读的客户端最多拖 200 ms/worker）；drain 受在途块（秒级）约束。

```sh
PID=$(pgrep -f "a04 serve .*--port 18319" | head -1)   # 只找自己启的那个实例（按端口/命令行区分）
kill -TERM "$PID"
# 等待并核对（进程退出、端口释放、无残留）
while kill -0 "$PID" 2>/dev/null; do sleep 0.2; done
lsof -nP -iTCP:18319 -sTCP:LISTEN        # 预期：无输出
pgrep -fl "a04 serve"                    # 预期：没有自己那个进程；别人的服务不要动
```

本次实测（§6）：`sigterm_exit=0`，`port_after=not_listening`，无残留 a04。`kill -KILL` 只在进程卡死时用（不走 drain，在途请求直接断，不保证清理）；不要对不属于自己的 PID 发信号。`a04 generate-qwen4exp` 的取消是 SIGINT（结束为 `cancelled`、rc=4）。

### 5.2 运行期回退（不改代码、不换版本）

按影响面从小到大：

1. **只关一个候选**：`unset QWEN4EXP_H05_BATCH`（或设 `=0`）后重启进程；或在 `--tune` 下用 `QWEN4EXP_TUNE_OFF=<名字>`；serve autotune 下用显式 `QWEN4EXP_H*_=0`（显式 env 优先于场景表）。
2. **回到全关基线**：不设任何 `QWEN4EXP_*`，或显式 `QWEN4EXP_FORCE_BASELINE=1`（连 tune 组合、场景表、分页/前缀/调度器/投机一起压掉；见 §3.6）。CLI 不带 `--tune` 也是 G10 原路径。
3. **改计划表**：`--tune` 用另一份表文件；serve 用 `QWEN4EXP_SCENARIO_TABLE` 指向改过的表（改表会触发联合指纹失配 → 强制基线，除非表头指纹同步为当前 spec/tune 表 md5——改表后同步表头，或先关 `AUTOTUNE`）。
4. 这些都只影响**下一次启动/下一次请求**；运行中的进程环境不变，需要重启（§5.1）才生效。

### 5.3 版本回退（git revert 合并提交）

原则：main 只放验证过的状态。版本回退有两种做法，按是否需要长期停在旧版选：

**A. 正式回退（改 main 历史的新提交，可审计）——`git revert -m 1`**。对合并提交（`Merge branch 'task/…' into …`）用 `-m 1` 表示「保留第一父（合并前所在分支），撤掉被合入的改动」：

```sh
git switch main && git pull --ff-only            # 确认起点
git revert -m 1 --no-edit <合并提交>              # 生成一个反向提交；出冲突就按「要退回的状态」解
# 重建 + 验证（§1.2 + §6 的 16 步基线）后，按授权决定是否 push
```

要退到更早的整阶段，按时间倒序逐个 revert 其后的合并/批次提交（后一个先 revert，否则冲突多）。**不要**用 `push --force` 改公共历史，除非明确授权并由负责人执行。

**B. 并排跑旧版（不动 main、不影响正在跑的服务；做对照或临时恢复旧版本的首选）**：

```sh
git worktree add --detach <目录> <回滚点提交>    # 例如 git worktree add --detach /private/tmp/rollback 36596ee
cd <目录> && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel 2
# 旧的 spec 仍用同一份 .runs/G01/qwen4-main.spec.json（md5 6eb106dd… 的模型文件）
```

本次做的实测（§6.1 R7）：在临时 detached worktree 上 `git revert -m 1 --no-edit 579d560` → 树与 `36596ee` 逐字节相同 → 干净构建 435/435、0 warning、0 error → 16 步生成 token 与当前完全一致（md5 `6222ba9f…`）→ 移除临时 worktree。**证明「回退后 16 步 token 仍与基线一致」**。

**回滚点表（main 的关键提交；需回退某批时 revert 它之后的提交，或并排检出该提交）**：

| 回滚到 | 日期 | 提交 | 说明（该状态） |
|---|---|---|---|
| A–D 完成 | 2026-12-18 | `4eeda27` | D 阶段合入 + 交叉验证（E 之前） |
| E 阶段完成 | 2026-12-22 | `1d3d6b8` | E01–E07（运行时/内核/压测） |
| F 第一批 | 2026-12-22 | `58dd37c` | spec 导出、IR、Q4_1 gemm/gemv、planner、attention |
| F 第二批 | 2026-12-22 | `f89b6cc` | F02/F04/F03-pre 合入标记（含 `0bd1ba2` 合并） |
| F 第三批 | 2026-12-22 | `c1730fc` | F03 plan + F05 KV |
| F 完成 | 2026-12-23 | `4c29171` | F06 dense 单层/堆叠/final、F07 greedy、F08 split |
| G 第一批 | 2026-12-23 | `adaae00` | G00-pre、G00-tok、G01 |
| G 第二批 | 2026-12-23 | `5d17ffc` | G02/G03/G05/G07 |
| G 第三批 | 2026-12-24 | `cc0db3a` | G04/G06/G08 |
| G 第四批 | 2026-12-24 | `c23243f` | G09 总装 |
| G 完成 | 2026-12-24 | `f318be6` | G10 replay（G 阶段收口） |
| H01（profile） | 2026-12-24 | `408dc59` | profile 插桩 |
| H 批一 | 2026-12-24 | `60ac11c` | H02 pack / H03 fusion / H04 tensor |
| H 批二 | 2026-12-24 | `58aa9e8` | H05 submit / H06 grouped |
| H 完成 | 2026-12-25 | `c23018f` | H07 tune（H 阶段收口） |
| I 批一 | 2026-12-25 | `2310d7c` | I01–I06 + I-int 联调 |
| I 修（rope cache × 投机） | 2026-12-25 | `07eaf30` | ifix-ropcache |
| I 完成 | 2026-12-25 | `386fa37` | I07 adaptive + CLI 投机接线 |
| J 完成 | 2026-12-25 | `a47525f` | J01–J06 整栈（`a04 serve`） |
| K 批一 | 2026-12-26 | `622dc6e` | K02 重叠（负）、K03 精度（默认关）、K04 autotune |
| K 完成 | 2026-12-26 | `36596ee` | K06 fallback 收官（ctest 79 项） |
| L-fix | 2026-12-27 | `579d560` | README「从零开始」+ E7 spec 缺文件 SKIP 门控（本手册基线） |

表中的中间批次提交是「该批合入并同步 README 后」的 main 头；阶段的合并提交本体（如 H07 的 `05ed52c`、K06 的 `c67368c`、L-fix 的 `579d560`）可用 `git log --first-parent --merges main` 查，revert 时对合并提交本体用 `-m 1`。

**回退后必做的验证**（与正向验收同一套基线）：

```sh
build/a04 --version
build/a04 generate-qwen4exp --model <MODEL_DIR> --spec .runs/G01/qwen4-main.spec.json \
  --prompt hello --max-tokens 16 --out /tmp/rollback-16.jsonl
md5 /tmp/rollback-16.jsonl     # 预期 6222ba9f5c925b57a738c812cd66f9f0（16 个 token 与 §2.2 逐 id 相同）
```

若回退到的版本早于 `579d560`：干净克隆/无 spec 工作区里 k04/k06 自测缺 spec 会 FAIL（E7 旧行为，不是回退失败）；带 spec 则正常。

### 5.4 「不影响已有服务」的操作纪律

1. 动手前先看现状：`pgrep -fl "a04 serve"`、`lsof -nP -iTCP -sTCP:LISTEN | grep -i a04`、`uptime`（load 高时不要做性能结论）。**不要**对不是自己启动的 PID 发信号；不要停默认 8317 上可能存在的他人实例。
2. 端口：冒烟/测试不占默认 8317，用自己确认空闲的端口（`lsof -nP -iTCP:<port> -sTCP:LISTEN` 无输出）——本次用 18319；若该端口被别人占了，换一个。测试结束 `kill -TERM` 自己那个 PID 并核对端口释放。
3. 构建与运行目录：在隔离 worktree（`.worktrees/<卡号>`）里用自己的 `build/`，不覆盖别人的构建目录、不改主工作区 tracked 文件；`build/`、`.runs/` 本来就不入库。
4. 进程名与资源：重模型加载 32.89 GB 权重；同时只跑一个真模型进程（除非确要并发测多会话），结束核对 `pgrep -fl a04` 无残留。
5. 写锁：文档卡只写自己的文件（L05：`docs/engine/operations.md` 新增 + README 一行链接），不改代码/测试；不提交、不推送、不合并，除非分工明确要求。
6. 观察者视角的验收：改动前后各取一次监听端口清单与 a04 进程清单做 diff；本次实测见 §6.3（唯一差异是无关 mDNS 服务 airupnp 的临时端口轮换，a04 零新增）。

---

## 6. 手册自测（验收自测：「新会话照手册走」模拟检查）

方法照 L01：不重跑全链，**逐条静态核对命令可执行性 + 关键命令实跑**。全部在 `.worktrees/L05`（task/L05，从 main `579d560` 起）执行，清洗环境（`env -i` 只留 HOME/USER/LOGNAME/PATH/TMPDIR/LANG），原始日志在 `.worktrees/L05/.runs/L05/`。

### 6.1 实跑（7 条）

| # | 手册位置 | 实跑命令（要点） | 结果 | 证据 |
|---|---|---|---|---|
| R1 | §1.2 构建 | `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release` → `cmake --build build --parallel 2` → `build/a04 --version` | configure rc=0（A04 toolchain 行一致）；build rc=0，`[435/435]`，0 warning / 0 error，2m23s；version 四行一致 | `01-configure.log`、`02-build.log`、`03-artifact-sha256.txt` |
| R2 | §1.3 指纹 | `shasum -a 256` 6 个关键二进制 + `git rev-parse HEAD` | 输出即 §1.3 表（HEAD `579d560392e5…`） | `03-artifact-sha256.txt` |
| R3 | §2.1 spec 导出 | `python3 -m gguf.spec_export <MODEL_DIR> --out .runs/G01/qwen4-main.spec.json` | rc=0，11.4 s，230,624 B，md5 `6eb106dd…`；tune 表 md5 `665d4633…` | `04-spec-export.log` |
| R4 | §2.2 16 步生成 | `build/a04 generate-qwen4exp --model … --spec … --prompt hello --max-tokens 16 --out …` | rc=0，24.7 s（generate_wall 18.1 s）；JSONL 17 行 md5 `6222ba9f…`，16 token 与 §2.2 逐 id 一致 | `05-generate.log/.err`、`gen-hello-16.jsonl` |
| R5 | §3.2 + §2.2 tune | 同 R4 加 `--tune engine/qwen4exp_tune_table.json --tune-report .runs/L05/tune-report.json` | rc=0，36.0 s；stderr `size=decode_t1 label=recommended combo=H03_FUSE_HC+H03_FUSE_RESNORM+H03_FUSE_ROPE_CACHE+H05_BATCH min_tokens=8 fallback=0 compared=16 first_diff=-1 detail="match (baseline run first)"`；输出 md5 同为 `6222ba9f…`；report 字段与 §3.2 一致 | `06-generate-tune.log/.err`、`tune-report.json`、`gen-hello-16-tune.jsonl` |
| R6 | §2.3 + §5.1 serve 冒烟 | `build/a04 serve --model … --spec … --port 18319`（脚本 `run_serve_smoke.sh`）：轮询 `/health`、`/v1/models`、非流式 chat、SSE chat、错误路径、`kill -TERM` | 8 次轮询就绪；`/health` `status ok, max_queue 8, max_concurrent 2, max_ctx 4096, workers 10, heartbeat_ms 10000`；chat 200 `content "bot: hi there"` `token_ids [6132,25,15131,1017]`；SSE 4×delta + 唯一 done，token 相同；`temperature` → 400 `unsupported_parameter`；未知模型 → 404 `model_not_found`；SIGTERM 后 rc=0、stderr 尾行 `shutting down (stop accepting, cancel active, drain)`、端口不再监听、无残留 a04 | `07-serve-smoke.log`、`serve/`、`listen-before.txt`/`listen-after.txt` |
| R7（回退验证，§5.3-B） | §5.3 | 临时 worktree `/private/tmp/l05-revert-check`（detached at main）→ `git revert -m 1 --no-edit 579d560` → 比对树、构建、16 步生成 → 移除临时 worktree | revert 提交 `7ba9603`，树 `0fee62f9…` == `36596ee` 树，`diff 36596ee` 0 行；构建 435/435、0 warning/0 error、2m23s；16 步生成 rc=0，md5 `6222ba9f…`、token 逐 id 一致；临时 worktree 已删（`git worktree list` 无残留） | `08-rollback-*.log/.txt`、`08-rollback-gen-hello-16.jsonl` |

### 6.2 静态核对（未实跑，逐条对照源码/报告/实测输出）

| 手册内容 | 核对来源 | 结论 |
|---|---|---|
| `generate-qwen4exp` 参数表/默认值/退出码 | `src/qwen4exp_cmd.cpp` 参数解析与 usage；本工作区实测 `--help` / `--version` / 无参 / 未知选项输出（`04-identity-help.log`）；`src/exit_codes.h` | 一致（`--max-tokens` 缺省 16 取自源码初值，usage 写必填形式） |
| `serve` 参数表与 env 默认/范围/0 语义 | `src/qwen4exp_serve.hpp` `ServeConfig` 默认值；`src/qwen4exp_serve.cpp` `serveMain` 的 env 解析与 usage（2578–2860 行） | 一致；`HEARTBEAT_MS` 的「0 = off」文案与代码 `if (v != 0)` 不符已在 §2.3 注明 |
| 端点/请求体白名单/SSE/错误码表 | `.runs/J05/REPORT.md` §1（端点、SSE、错误码）+ `src/qwen4exp_serve.cpp` 请求处理；README「从零开始」第 5 步；R6 实测 400/404/SSE | 一致 |
| `/health` 字段 | `handleHealth`（`src/qwen4exp_serve.cpp`）+ R6 实测 JSON | 一致 |
| 开关总表 60 余项的作用/默认/依赖/风险 | 逐项对照源码读取点：`runtime/{h04,h05,h06}_switch.hpp`、`runtime/force_baseline.hpp`、`runtime/profile.hpp`、`engine/qwen4exp_hc.cpp`（H03）、`engine/qwen4exp_precision.hpp`（K03）、`engine/qwen4exp_int.cpp` + `qwen4exp_cmd.cpp`（I）、`engine/qwen4exp.cpp`（PAGED/SPEC/ACCEPT_MODE）、`engine/qwen4exp_prefix.cpp`、`qwen4exp_evict.cpp`、`qwen4exp_scheduler.cpp`、`qwen4exp_tune.cpp`、`qwen4exp_autotune.cpp`、`qwen4exp_verify.cpp`、`qwen4exp_sampling.cpp`、`src/qwen4exp_serve.cpp`；风险列取自 README 各阶段条目、H07 候选表 `banned`、K03/K06 报告 | 一致 |
| H07 tune 表结构/档位/override/指纹/失配降级/report 字段 | `engine/qwen4exp_tune_table.json` 实际解析；`engine/qwen4exp_tune.cpp`（`tuneSizeForTokens`、`parseTuneOverrideText`、`tuneEffectiveCombo`、`runTunedWithFallback`、`loadTuneRefTokens`）；`src/qwen4exp_cmd.cpp` 报告写出；R5 实测 | 一致 |
| K04 场景表 16 键/5 profile/阈值/优先级/防护/观测 | `engine/qwen4exp_scenario_table.json` 实际解析（16 键齐全）；`.runs/K04/REPORT.md` §1–§7；`src/qwen4exp_serve.cpp` autotune 段（2909–2986、3100–3123） | 一致 |
| 推荐组合数字与禁用清单 | `.runs/H07/REPORT.md` §4.3/§5/§6；`qwen4exp_tune_table.json` 的 `sizes.*.note` 与 `banned` | 一致（数字为 H07 窗口转述） |
| 故障模式→定位路径 | `.runs/K06/REPORT.md` §2/§5/§7（故障矩阵 56 行、明确错误 7 行）、`.runs/K04/REPORT.md` §4/§6、`.runs/H07/REPORT.md` §5/§9、`.runs/L03/.runs/L03/REPORT.md` 摘要 | 一致 |
| 测试 SKIP 与 spec 门控两态数字 | README「从零开始」第 6 步；`.worktrees/Lfix/.runs/L-fix/report.md` §1–§2；merge-Lfix 证据（plan 有 spec 29/0/0、缺 spec 28/0/1；k04 9/0/1；k06 2/0/6） | 一致 |
| 回滚点表 22 个提交 | `git log --first-parent --format='%h %ad %s' --date=short main` 逐条摘录；`git branch --merged main`（分支均在 main 内） | 一致 |
| 回退方法（revert -m 1 / 并排 worktree） | R7 实跑（revert 得到与 `36596ee` 相同的树）；merge-Lfix 卡记录的回滚点写法 | 已验证 |
| `.runs/` 结构与大小 | 主仓 `ls .runs`、`du -sh .runs`（1.4 GB）、`.worktrees/integration/.runs` 列表、`.gitignore` | 一致 |
| 构建失败清单 | L01 报告 §3（E7/E8/E9）、L-fix 报告 §1–§2、H07 报告 §7.1（e07 偶发）、L03 报告（RSS 32 GB）、README `TMPDIR` 说明 | 一致 |

### 6.3 「不影响已有服务」的声明（本次 L05 的实测证据）

- 构建只发生在 `.worktrees/L05/build`（+ 临时 `/private/tmp/l05-revert-check/build`，验证后已删）；未在主仓或他人 worktree 写构建产物。
- serve 冒烟只监听 `127.0.0.1:18319`（启动前 `lsof` 确认空闲；默认 8317 未触碰），用 `exec ... &` 拿到确切 PID，`kill -TERM` 只打这个 PID；结束后 `sigterm_exit=0`、`port_after=not_listening`、`pgrep -fl "a04 serve"` 为空。
- 启动前/后各取一次全机监听清单（`listen-before.txt` / `listen-after.txt`）：唯一差异是无关 mDNS 服务 `airupnp` 的临时端口轮换（5103→5109），a04 零新增监听；未触碰任何非本任务进程。`uptime` 期间 load 3.5–4.2（非独占；本手册不做性能结论）。
- 只改了工作区里 2 个文件（`docs/engine/operations.md` 新增、`README.md` 加 1 行链接），代码/测试/CMake 零改动；未提交、未推送、未合并。

### 6.4 未覆盖 / 如实说明

- 未在第二台物理 Mac 上复验；「干净克隆」路径来自 L01 报告（`/tmp/l01-clean` 实测 435/435 2m19s）与 merge-Lfix；L05 自己在 worktree 里实跑，`.runs/` 用本工作区导出的 spec。
- 未在 L05 跑 ctest / pytest（纯文档零代码改动，分工明确不要求）；引用的是 L02 的全量数字（ctest 79/79、pytest 706/35，`.worktrees/L02/.runs/L02/REPORT.md`）。
- serve 只做了 4 token 短冒烟与 2 条错误路径；取消、SSE 心跳、并发排队、前缀/驱逐、autotune 的 serve 端到端未在 L05 重跑（引自 J05/J06/K04/K06 报告与 selftest）。
- 回退验证做的是「回退 L-fix 合并（`579d560`）」一条；更早阶段的回退按同一机制（revert 后树等于对应回滚点），未逐个阶段实跑。
- 本手册的开关表是 `579d560` 时点的快照；新合并改动开关后，先更新本表再依赖它。
