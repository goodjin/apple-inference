# C04 确定性比对报告

比对对象：主模型（qwen4exp Q4_K_M 三分片，Homebrew llama.cpp 1.1.1 llama-debug）与小模型
（MNN-Pocket-0.3B Q4_1）各 2 个 C01 短样例，每个样例同配置跑两次（独立进程、KV 全新）。

## 口径说明

- **logits**：`--save-logits` 导出的 `.bin`（float32，n_vocab 个，**完整逐位比对**）。经核实该向量
  恒为**最后一个位置**的 logits（与 n_predict 无关，n_predict=1 与 2 的 .bin 同样大小）。
  视为「选定位置（末 token）分数」。比对覆盖 .bin 的全部 float32 元素。
- **逐层张量**：`--tensor-filter` 匹配层边界张量（计算图短名 attn_norm-N / ffn_norm-N /
  ffn_out-N / embd / result_norm / result_output），比对两次运行 tensors.log 里的**已打印可见数值块**。
  **注意口径**：tensors.log 对大张量用 `...` 截断，只打印部分数值；本比对**只覆盖已打印的可见值**，
  **不是整张量逐位验证**。下表的 `0/1458`、`0/3012` 是**可见值计数**（matched 张量里实际打印出来参与比对的
  浮点个数），不是张量元素总数。
- 比对指标：逐位 diff（IEEE754 位不一致计数）、最大绝对误差、最大相对误差。

## 结果

| tag | case | logits bit_diff | logits max_abs | logits max_rel | tensors 交集数 | tensor bit_diff | tensor max_abs | tensor max_rel |
|---|---|---|---|---|---|---|---|---|
| main | C01-code-short-02 | 0 | 0.000e+00 | 0.000e+00 | 43 | 0 | 0.000e+00 | 0.000e+00 |
| main | C01-zh_short-short-04 | 0 | 0.000e+00 | 0.000e+00 | 43 | 0 | 0.000e+00 | 0.000e+00 |
| small | C01-code-short-02 | 0 | 0.000e+00 | 0.000e+00 | 87 | 0 | 0.000e+00 | 0.000e+00 |
| small | C01-zh_short-short-04 | 0 | 0.000e+00 | 0.000e+00 | 87 | 0 | 0.000e+00 | 0.000e+00 |

### main / C01-code-short-02
- logits：n=248320，逐位不一致 0，max_abs=0.000e+00，max_rel=0.000e+00
- 逐层张量：交集 43 个，仅 r1 有 无，仅 r2 有 无，逐位不一致 0/1458，max_abs=0.000e+00，max_rel=0.000e+00

### main / C01-zh_short-short-04
- logits：n=248320，逐位不一致 0，max_abs=0.000e+00，max_rel=0.000e+00
- 逐层张量：交集 43 个，仅 r1 有 无，仅 r2 有 无，逐位不一致 0/1458，max_abs=0.000e+00，max_rel=0.000e+00

### small / C01-code-short-02
- logits：n=65536，逐位不一致 0，max_abs=0.000e+00，max_rel=0.000e+00
- 逐层张量：交集 87 个，仅 r1 有 无，仅 r2 有 无，逐位不一致 0/3012，max_abs=0.000e+00，max_rel=0.000e+00

### small / C01-zh_short-short-04
- logits：n=65536，逐位不一致 0，max_abs=0.000e+00，max_rel=0.000e+00
- 逐层张量：交集 87 个，仅 r1 有 无，仅 r2 有 无，逐位不一致 0/3012，max_abs=0.000e+00，max_rel=0.000e+00

## 关键机制说明（影响口径，已实测）

### 1. logits 与逐层张量互斥（重要）
`llama-debug`（examples/debug/debug.cpp:230）只有 `if(!params.save_logits)` 才创建
tensor-filter 回调。因此同一次运行里 `--save-logits` 与 `--tensor-filter` 不能同时生效：
- 带 `--save-logits`：导出末 token 的 logits（.bin/.txt/-prompt.txt/-tokens.bin），但**不打印**逐层张量。
- 不带 `--save-logits`、带 `--tensor-filter --verbose`：打印逐层张量数值块，但**不导出** logits。

本卡在导出目录里对每样例跑两趟独立进程（logits 趟 + 张量趟），两者同模型同输入同 seed，
确定性结论对两趟分别成立。

### 2. tensor-filter 正则
- 模式会被加 `^` 锚定、用 `std::regex_search` 匹配（common/debug.cpp:25-26、157）。
- 多个张量名用 `|` 分隔（如 `attn_norm|ffn_norm|ffn_out|embd|result_norm|result_output`）。
- 图内张量名是计算图短名（attn_norm-N / ffn_norm-N / ffn_out-N / embd / ple_embd /
  result_norm / result_output），不带 blk.N. 前缀；权重名（blk.0.attn_q.weight）匹配不到。
- 主模型 qwen4exp 计算图把注意力/norm 融合，图内只暴露 ffn_out-0..39 + ple_embd +
  result_norm + result_output（共 43 个匹配张量）；attn_norm/ffn_norm 名在图内不出现。
- 小模型 pocket 图内为 attn_norm-0..27 + ffn_norm-0..27 + ffn_out-0..27 + embd +
  result_norm + result_output（共 87 个匹配张量）。

### 3. logits .bin 维度
- 主模型 qwen4exp：248320 float32（padded vocab）。
- 小模型 pocket：65536 float32。
- 该向量恒为最后一个 prompt 位置的 logits，与 n_predict 无关（n_predict=1 与 4 的 .bin 同大小）。

## mtp sidecar 独立加载（如实记录，未阻塞）
- 对象：models/qwen4-35b-a3b-gguf/mtp-Qwen4-35B-A3B-Q4_0.gguf（arch qwen4exp，32 张量，MTP draft 头）。
- 命令：llama-debug -m <mtp> -p "Hello" -n 4 -s 1234 -ngl 0 -t 4 --no-warmup [--save-logits]。
- 结果：**失败，进程段错误退出（exit 139 / SIGSEGV）**，stderr 与 stdout 均为空（崩溃发生在
  任何日志输出之前）。与 C04.build 结论一致：这版 llama.cpp 对 qwen4exp 的 MTP draft 支持不完整，
  非模型文件损坏。未阻塞主/小模型导出。

## C01 语料 token_ids 与引擎分词对照（如实记录）
- C01-zh_short-short-04：llama-debug 分词（14 ids）与 cases.jsonl manifest 的 token_ids **完全一致**。
- C01-code-short-02：llama-debug 文件输入分词得 15 ids（以 `... 220, 15` 结尾），manifest 记 16 ids
  （以 `... 220, 15, 198` 结尾，多一个末尾换行 token 198）。prompt.txt 字节与 manifest text 完全一致
  （含末尾 `\n`），差异来自引擎文件读取路径对末尾换行的处理，属引擎分词细节，不影响 logits/张量确定性
  结论（两趟用同一分词输入，r1/r2 分词一致）。
- 本次导出统一以 cases.jsonl 的 text 写入 prompt.txt，由 llama-debug 用模型自身分词器分词，
  未直接喂 manifest 的 token_ids（qwen4exp 主模型的 tokenizer 与 manifest 所基于的 tokenizer 是否同一，
  本卡未做独立验证）。

## 结论
- 主模型（qwen4exp Q4_K_M 三分片）与小模型（MNN-Pocket-0.3B Q4_1）各 2 个 C01 短样例，
  同配置两次独立进程导出，**logits 逐位一致（bit_diff=0）、逐层张量逐位一致（bit_diff=0）、
  最大绝对/相对误差均为 0**。Homebrew llama.cpp 1.1.1 llama-debug 在本机 CPU （-ngl 0、固定 seed、
  --no-warmup）下对这两个模型与输入是确定性的（含用户安卓模拟器在跑的负载条件下）。
