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
