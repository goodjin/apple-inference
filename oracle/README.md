# C04 — oracle 参考导出（oracle/）

里程碑 C 卡的 C04 卡（任务说明在仓库外 `/Users/good/local-ai/docs/engine/tasks/C.md`，docs/engine 不在本仓库内，故此处不连相对链接）。oracle 参考资产用 Homebrew
llama.cpp 1.1.1 的 `llama-debug` 对主模型（qwen4exp Q4_K_M 三分片）与小模型（MNN-Pocket-0.3B Q4_1）
各 2 个 C01 短样例做确定性导出，作为后续 E/F 阶段对比的参考基线。

源码树 0.4.1-dev 版（C04.build）连主模型也加载不了（pre-tokenizer 只到 qwen35、hc_head_norm
名不匹配），故本卡改用 Homebrew 1.1.1 二进制（C03 冒烟已证它能加载主模型）。

## 结论（bit_diff=0，逐位一致）

两模型各 2 样例、同配置两次独立进程导出，**logits 与逐层张量均逐位完全一致**
（IEEE754 位不一致计数 0，最大绝对/相对误差 0），含用户安卓模拟器负载条件下：

| tag | case | logits 维度 | logits bit_diff | 张量交集 | tensor bit_diff | max_abs | max_rel |
|---|---|---|---|---|---|---|---|
| main | C01-zh_short-short-04 | 248320 | 0 | 43 | 0/1458 | 0 | 0 |
| main | C01-code-short-02 | 248320 | 0 | 43 | 0/1458 | 0 | 0 |
| small | C01-zh_short-short-04 | 65536 | 0 | 87 | 0/3012 | 0 | 0 |
| small | C01-code-short-02 | 65536 | 0 | 87 | 0/3012 | 0 | 0 |

**比对口径（不可误读为整张量逐位验证）**：
- **logits 侧**是完整 float32 `.bin` 的**逐位**比对（每个元素都比，bit_diff=0 即全等）。
- **逐层张量侧**：`tensors.log` 对大张量用 `...` 截断，只打印部分数值；比对脚本**只覆盖已打印的可见值**，
  **不是整张量逐位验证**。上表 `0/1458`、`0/3012` 是**可见值计数**（matched 张量里实际打印出来参与比对的
  浮点个数），不是张量元素总数。bit_diff=0 表示「两次运行打印出来的可见值彼此逐位一致」，不能推出被截断
  的张量其余位也一致。

完整报告见 [MANIFEST.md](MANIFEST.md)。逐文件 SHA-256 见 [MANIFEST.md](MANIFEST.md)，确定性结论见 [determinism.md](determinism.md)。
**两份 determinism.md 并存**：`oracle/determinism.md` 为策展超集（含机制说明、mtp 结果、C01 token 对照与结论表），
`.runs/C04/determinism.md` 为 `compare.py` 的原始输出（仅结果表）；二者内容一致，原始输出那份在 gitignore 的 .runs 下不入库。

## 关键机制：logits 与逐层张量互斥（双趟法）

`llama-debug`（`examples/debug/debug.cpp:230`）只有 `if (!params.save_logits)` 才创建
tensor-filter 回调。**同一次运行里 `--save-logits` 与 `--tensor-filter` 不能同时生效**：
带 `--save-logits` 时导出末 token 的 logits 但不打印张量；不带时打印逐层张量但不导出 logits。

本模块对每样例跑**两趟独立进程**（同模型、同输入、同 seed）：
- **logits 趟**：`--save-logits` → 得末 token 的 n_vocab 维 logits 向量（`.bin`/`.txt`/`-prompt.txt`/`-tokens.bin`）。
- **张量趟**：`--verbose --tensor-filter <re>`（不带 `--save-logits`）→ 得逐层边界张量数值块（`tensors.log`）。

两趟产物放同一 run 目录，确定性结论对两趟分别成立。

## tensor-filter 正则口径

- 模式会被加 `^` 锚定、用 `std::regex_search` 匹配（`common/debug.cpp:25-26`、157）。
- 多张量名用 `|` 分隔，如 `attn_norm|ffn_norm|ffn_out|embd|result_norm|result_output`。
- 图内张量是计算图**短名**（`attn_norm-N` / `ffn_norm-N` / `ffn_out-N` / `embd` / `ple_embd` /
  `result_norm` / `result_output`），不带 `blk.N.` 前缀；权重名（`blk.0.attn_q.weight`）匹配不到。
- 主模型 qwen4exp 把注意力/norm 融合，图内只暴露 `ffn_out-0..39` + `ple_embd` + `result_norm` +
  `result_output`（43 个）；小模型 pocket 暴露 `attn_norm-0..27` + `ffn_norm-0..27` + `ffn_out-0..27`
  + `embd` + `result_norm` + `result_output`（87 个）。

## logits .bin 维度

`--save-logits` 导出的 `.bin` 恒为 float32 × n_vocab 的**末位置** logits（与 n_predict 无关，
n_predict=1 与 4 同大小）。主模型 qwen4exp padded vocab = 248320；小模型 pocket = 65536。

## 复现命令

固定参数（全部导出一致）：`-n 4 -s 1234 -ngl 0 -t 4 --no-warmup`。

```
# logits 趟（每样例一次）
llama-debug -m <模型.gguf> -f <prompt.txt> -n 4 -s 1234 -ngl 0 -t 4 \
    --no-warmup --save-logits --logits-output-dir <outdir> > <outdir>/debug.log 2>&1

# 张量趟（每样例一次，不带 --save-logits）
llama-debug -m <模型.gguf> -f <prompt.txt> -n 4 -s 1234 -ngl 0 -t 4 \
    --no-warmup --verbose \
    --tensor-filter 'attn_norm|ffn_norm|ffn_out|embd|result_norm|result_output' \
    --logits-output-dir <outdir> > <outdir>/tensors.log 2>&1
```

一键复跑（脚本已参数化 repo 根，可用 `RUN_DIR` 覆盖产物目录）：

```
bash oracle/run_export.sh main  C01-zh_short-short-04 r1
bash oracle/run_export.sh main  C01-zh_short-short-04 r2
bash oracle/run_export.sh main  C01-code-short-02      r1
bash oracle/run_export.sh main  C01-code-short-02      r2
bash oracle/run_export.sh small C01-zh_short-short-04 r1
bash oracle/run_export.sh small C01-zh_short-short-04 r2
bash oracle/run_export.sh small C01-code-short-02      r1
bash oracle/run_export.sh small C01-code-short-02      r2
# 比对两次运行（默认读 <repo>/.runs/C04）
python3 oracle/compare.py
```

## 模型与样例

| 角色 | 路径 | 说明 |
|---|---|---|
| 主模型 | `/Users/good/local-ai/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | arch qwen4exp，40 层，Q4_K_M 三分片，共享只读模型目录 |
| 小模型 | `/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf` | arch qwen3，28 层，Q4_1 |
| 样例 | `cases/data/cases.jsonl` 的 `C01-zh_short-short-04`、`C01-code-short-02` | text 写入 prompt.txt，由模型自身分词器分词 |

## mtp sidecar（独立加载，失败，不阻塞）

`mtp-Qwen4-35B-A3B-Q4_0.gguf`（arch qwen4exp，32 张量，MTP draft 头）独立加载**段错误退出**
（exit 139 / SIGSEGV，stderr/stdout 均空）。与 C04.build 结论一致：这版 llama.cpp 对 qwen4exp
MTP draft 支持不完整，非模型损坏。复跑：`bash oracle/run_export.sh mtp-probe`。

## 约束

- `-ngl 0` CPU-only、固定 seed、`--no-warmup`、`n_predict ≤ 8`；不联网/安装/再派/停用户进程/跑新推理。
- 原始 `.bin` 在 `.runs/`（gitignore，不入库）；本模块入库的是脚本 + README + MANIFEST（校验和）+ determinism.md。
- 不动既有模块（cases/metrics/bridge/bandwidth/launch/matbench/src/tests/limits）。
