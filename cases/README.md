# C01 — 公开合成测试输入集（cases/）

为里程碑引擎下游卡片（C02 metrics、C03 adapters、C04 oracle、C05 baseline、
C06 audit）提供一批**公开、可合成**的测试输入。所有内容是通用句子、代码片段
与结构化数据，不含任何私有提示、真实凭据或用户敏感信息。

## 内容

- `casegen.py` — 纯标准库的确定性语料生成器。固定随机种子，不读时钟、不联网、
  不依赖任何全局随机状态（每样例用独立种子，种子派生用 SHA-256 而非 Python
  内建 `hash()`，与 `PYTHONHASHSEED` 无关）。覆盖：
  - 中文短文 / 中文长文（`zh_short` / `zh_long`）
  - 代码片段（`code`）
  - 结构化 JSON（`json_struct`）
  - 多轮对话（`multiturn`，短档 4 轮、长档 6 轮，均 ≥4 轮）
  - 重复前缀 + 不同尾部（`prefix_tail`，同档共享同一前缀、尾部互异）
  - 每类各有 short / long 两档长度
- `tokenizer.py` — 离线分词桥。主用 llama.cpp 的 `llama-tokenize`（vocab-only，
  只读 GGUF 的 tokenizer 表，**不加载权重、不做推理**），得到主模型真实 token
  ID；词表大小 248320 取自 B02 modelmap 证据（`token_embd` 维度
  `[2048, 248320]`）。llama-tokenize 不可用时提供纯 Python 字节级 BPE 兜底
  （读 GGUF 头里的真实 merges），但兜底结果在 manifest 里被标记为
  `fallback-bpe` 且不带 Qwen4 预分词正则，不能冒充引擎准确结果。
- `generate.py` — 命令行入口，生成数据文件与指纹清单。
- `data/cases.jsonl` — 每行一个样例：内容、字符数、内容 SHA-256、token ID 列表、
  token 数、token 序列 SHA-256。
- `data/manifest.json` — tokenizer 方法与版本、词表大小、每样例指纹清单（与
  样例一一对应）、覆盖计数。

## 复现（离线，不加载权重、不联网）

```
TMPDIR="$PWD/.runs/C01" PYTHONDONTWRITEBYTECODE=1 \
  python3 -m cases.generate --out cases/data
```

强制要求 llama.cpp（缺失即报错退出，不静默兜底）：

```
python3 -m cases.generate --out cases/data --tokenizer llama
```

允许兜底分词（结果标记为 `fallback-bpe`）：

```
python3 -m cases.generate --out cases/data --tokenizer fallback --allow-fallback
```

两次生成逐字节一致（内容 + token + 指纹均相同）。

## 测试

直接用 pytest 跑：

```
python3 -m pytest tests/test_limits/test_cases_corpus.py -q
```

该 pytest 套件也已注册进 ctest（CMakeLists 里 `add_test(NAME c01_corpus_pytest …)`，
用 `find_program` 定位 Python 与 pytest，缺失时该 ctest 项标记为 skipped 而不阻断配置）。所以也可以用 ctest 一并跑：

```
ctest --test-dir <build> -R c01_corpus_pytest --output-on-failure
```

覆盖 C01 专属验收：重复生成一致性（含跨进程）、每类样例非空、token ID 均在词表范围内
（0 ≤ id < 248320）、指纹清单与样例一一对应、分词方法为引擎真实 tokenizer、
失败可传递（用篡改越界 token 的临时语料跑该套件，进程退出码非 0）。
