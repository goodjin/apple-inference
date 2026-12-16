# A04 · 最小 C++20 目标与离线测试入口

里程碑 [docs/engine/tasks/A.md](../../docs/engine/tasks/A.md) 的 A04 卡：建立最小可构建目标和离线测试入口，登记实际构建与测试命令，并让一正一负输入产生可区分的退出码。

范围只到「干净构建 + 可复现离线测试」。设备枚举、Metal 向量相加等属于 A05，推理更靠后，本卡不实现。

## 构建

工具链（构建时实测，记录在 `.runs/a04_test_run.log`）：

- Apple clang `21.0.0.21000101`
- CMake `4.4.2`，生成器 Ninja
- 目标系统 `Darwin`，构建类型 `Release`

命令：

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
```

## 一键离线测试

```sh
./scripts/run_offline_tests.sh
```

脚本从零配置、构建、跑离线单测、跑一正一负 CLI 检查，并用 `ctest` 复核仓库声明的测试。全程无联网、无安装、无设备。每条命令和退出码都写进 `.runs/a04_test_run.log`。

每次运行使用一个本次专属的新构建目录（`build/a04-offline-<pid>`），不删固定目录、不 `rm -rf` 固定路径；若该路径已存在且不是本工作区内的真实目录，脚本直接拒绝，避免符号链接被跟随覆盖外部文件。`.runs/` 整个目录为非版本化运行目录，不入版本库，复跑不会弄脏工作区。

## 退出码约定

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

## 目录

- `src/` — `build_info`（构建身份）、`cli_options`（唯一参数解析）、`exit_codes`、`main`
- `tests/a04_selftest.cpp` — 离线单测，直接调用生产解析器
- `scripts/run_offline_tests.sh` — 可复现入口
- `.runs/` — 非版本化运行目录（整目录忽略，日志不入版本库）

## 构建身份如何保证真实

`src/build_info_config.hpp.in` 里的 `@A04_*@` 占位符由 CMake 在配置时用真实工具链值替换。若替换失败、或占位符残留，`CMakeLists.txt` 直接中止配置，`build_info.cpp` 也会拒绝返回空身份——宁可构建失败，也不产出一份不可核验的身份。

## B05 提交/等待延迟基准工具

里程碑 [docs/engine/tasks/B.md](../../docs/engine/tasks/B.md) 的 B05 卡：一个最小的 Metal 提交/等待延迟基准工具，测单次提交与等待、批量提交（1/2/4/8/16 档）、空提交与真任务提交对照（空任务不被优化掉：校验计数与结果一致），并把 CPU 编码时间与 GPU 执行时间分列（GPU 时间用 GPU 事件时间戳，不用 CPU 忙等近似）。

- `launch/launch_bench.hpp` / `.mm` — 公共接口与实现。复用 bridge/ 的运行时 MSL 编译路径（`MTLCreateSystemDefaultDevice` + `newLibraryWithSource`，显式设 `MTLLanguageVersion2_3`）。真任务用两趟 kernel（`launch_work` 写每元素与逐组建 sink，`launch_reduce` 把 sink 折成单字，CPU 读回作强制消费校验字），空任务用 `launch_empty`（不碰内存、不算结果，仅作提交/等待开销对照）。相同工作量下真任务校验字非零、空任务为 0，证明真任务未被优化掉。
- `launch/launch_main.cpp` — 工具入口，两个入口：`--selftest` 跑一遍短测并打印每场景的 CPU 编码时间、GPU 时间、等待时间与校验值；`--measure` 正式测量入口，默认 30 次迭代（V3 要求 ≥30 个逐次原始值），输出结构化 JSON（每场景含 per-iteration 的 cpuEncodeSeconds/gpuSeconds/cpuWaitSeconds/校验值）到 stdout 或 `--out PATH`。聚合统计（mean/P50/P99）由测量方算，工具只负责逐次原始值，保持工具最小。
- `launch/launch_selftest.cpp` — 专属测试，已注册为 ctest 用例 `b05_launch_selftest`；断言计时非零、批量与单次可区分、空任务有校验（真任务结果非零且各批量一致，空任务结果为 0）。

### 构建与测试

```sh
cmake -S . -B .runs/B05-tool/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build .runs/B05-tool/build --parallel 2
ctest --test-dir .runs/B05-tool/build --output-on-failure
```

`ctest` 现共 6 个用例：A04 的 2 个、A05 的 2 个、B05 的 1 个。B05 工具只做实现与短自测，不锁频、不限制其他负载，也不宣称性能胜负；正式测量由后续 P 卡独占设备执行。

### 退出码

`b05_launch` 沿用同一张退出码表（见 `src/exit_codes.h`）：`--selftest` 通过返回 0，计时或校验失败返回 4，未知选项返回 2。
