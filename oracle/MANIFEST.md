# C04 oracle 产物清单与校验和（MANIFEST）

生成时间：2026-12-17 08:13:55 CST
工作区：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04`（分支 task/C04）

说明：两模型 × 2 样例 × 2 次（r1/r2 独立进程）的全部产物。原始 `.bin` 较大，
**不入库**（在 .gitignore 的 .runs/ 下）；本文件登记每个文件的 SHA-256 与 .runs 绝对路径，
供后续 E/F 阶段按校验和定位与再生。

## 文件命名

每个 run 目录含：

| 文件 | 内容 |
|---|---|
| `llamacpp-<model>.bin` | logits 二进制，float32 × n_vocab（末位置 logits）。主模型 248320、小模型 65536。 |
| `llamacpp-<model>.txt` | logits 文本，每行 `i: 值`。 |
| `llamacpp-<model>-prompt.txt` | prompt 文本与 token ids。 |
| `llamacpp-<model>-tokens.bin` | prompt token id 二进制（int32）。 |
| `tensors.log` | 张量趟 --verbose --tensor-filter 逐层边界张量数值块。 |
| `debug.log` | logits 趟运行日志。 |
| `CMD.txt` | 该次运行的 binary 版本与命令。 |

## 校验和（SHA-256）

### oracle-main / C01-zh_short-short-04 / r1

绝对路径：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04/oracle-main/C01-zh_short-short-04/r1`

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `CMD.txt` | 576 | `bdf18ce6218b20e5712c161178ed09d383545eebc188304713d258bf9dae8d5b` |
| `debug.log` | 1340 | `a9b72b379cd76adc6ad0131c33084be85f3ebe232e2c3bdd357c665b3aa3146d` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003-prompt.txt` | 210 | `4b6ae22f42781a22b78a4dfc03c6d3f215331960973427236cd81aa7467aabd8` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003-tokens.bin` | 56 | `a843379e1176daf27a7945ee8769e1b2bd9abce8e655aa70b26f182b32116849` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.bin` | 993280 | `f994b3ab9d6413c4eef48460babf85fe8df6119727d0a60adc3245090adc53ae` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.txt` | 4102213 | `ad7b84a6ce9ceae79f6c916c176822774d557bacb5adfc3cad83b9ccb966f455` |
| `tensors.log` | 663531 | `c9202a2929ad3922e3ada559b4aaf351965534b6b194deb4511302ce7f5fda6a` |

### oracle-main / C01-zh_short-short-04 / r2

绝对路径：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04/oracle-main/C01-zh_short-short-04/r2`

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `CMD.txt` | 576 | `a27b206fa21c00e50877055b04f398ee5ae027cb7cdcc895d35d694aa9ee2ea7` |
| `debug.log` | 1340 | `42fe87c0307da0012b04d48cb52fe195b1728934c1e18ba7bdfdd1e6f2ed5eb5` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003-prompt.txt` | 210 | `4b6ae22f42781a22b78a4dfc03c6d3f215331960973427236cd81aa7467aabd8` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003-tokens.bin` | 56 | `a843379e1176daf27a7945ee8769e1b2bd9abce8e655aa70b26f182b32116849` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.bin` | 993280 | `f994b3ab9d6413c4eef48460babf85fe8df6119727d0a60adc3245090adc53ae` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.txt` | 4102213 | `ad7b84a6ce9ceae79f6c916c176822774d557bacb5adfc3cad83b9ccb966f455` |
| `tensors.log` | 663531 | `1addfaa36f760de826239f9909b24ab59ba5eb42d6adda72fc2d96793c5c41f8` |

### oracle-main / C01-code-short-02 / r1

绝对路径：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04/oracle-main/C01-code-short-02/r1`

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `CMD.txt` | 568 | `c872b56634d1eba2ba7d0b369b6306898d4d6fefcf1d0cf7458cc804bd0fbcdd` |
| `debug.log` | 1223 | `8b0948cb3b74414cc139dd72ba071b67e38268aff9d6396b2d47eac39009eefe` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003-prompt.txt` | 146 | `cf48e9e800d054d3529c78dbca9d9d9e60481b89c558a9c28d3cf3b9d54bca9d` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003-tokens.bin` | 60 | `d9c2a578b5fa1d44481594f21798bbcece5af44ff7a1590496fed50998027569` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.bin` | 993280 | `b7020ac55f4a5a6b11df837eb23dd8ba5d717297eb4c0cf0f4643a7d651f037e` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.txt` | 4129772 | `341798037c677b057ad19937f31a9c99703fb72358fbea37134000cd3d8c1d45` |
| `tensors.log` | 663439 | `593e2e07d67bfa59566cd6f65e528fbb69189b9ad25f46842008c6e77c210b05` |

### oracle-main / C01-code-short-02 / r2

绝对路径：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04/oracle-main/C01-code-short-02/r2`

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `CMD.txt` | 568 | `6c15645c468d88858ef3b7c5deed89f18334605a55686a94f6bd9fe91ed52c65` |
| `debug.log` | 1223 | `148198229cf8b66edef4bf2cdc49a49fa6aa6726fc5245cfd77bd1ade4ad6384` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003-prompt.txt` | 146 | `cf48e9e800d054d3529c78dbca9d9d9e60481b89c558a9c28d3cf3b9d54bca9d` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003-tokens.bin` | 60 | `d9c2a578b5fa1d44481594f21798bbcece5af44ff7a1590496fed50998027569` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.bin` | 993280 | `b7020ac55f4a5a6b11df837eb23dd8ba5d717297eb4c0cf0f4643a7d651f037e` |
| `llamacpp-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.txt` | 4129772 | `341798037c677b057ad19937f31a9c99703fb72358fbea37134000cd3d8c1d45` |
| `tensors.log` | 663439 | `7178abe4fa06c4e89f1121d47c8914050e14a664876d0651c0816170f5c8d9da` |

### oracle-small / C01-zh_short-short-04 / r1

绝对路径：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04/oracle-small/C01-zh_short-short-04/r1`

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `CMD.txt` | 572 | `2cf8274b77d5b6c746d0e12e3cd5163ec4ecbe1b435e3dff4272f45195a62538` |
| `debug.log` | 1336 | `cb4710bb854ab7dc9e53484f6361934da3f041b9001e536c37fbb5bab5e191db` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1-prompt.txt` | 223 | `a5710e539026608482d4d654ba5cb236a6007ed8a26f63bb97c11e89bf586ea3` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1-tokens.bin` | 68 | `eeb7f496c6a681d9ab8e5456f153db1240d22ee0a2f6ff56b83c0c8e330b54ac` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1.bin` | 262144 | `9904825551e96ce13be89e56f6686e6a81acae1012e0e9fe55f8994e91d201de` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1.txt` | 1030649 | `34cd2ba383a302928245f9d8bb78c3981cb10fc7ecec3da80c91baf16eb0ed08` |
| `tensors.log` | 534585 | `3b9ea5e6f1d4e058f1d28797d775458939367f1be16c56fac2de0bf40a7e5e68` |

### oracle-small / C01-zh_short-short-04 / r2

绝对路径：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04/oracle-small/C01-zh_short-short-04/r2`

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `CMD.txt` | 572 | `f6cf6ca2366e28c52ed81b435d136990ba150c6f7ccbe4ca32537b73202788d7` |
| `debug.log` | 1336 | `5db9afb9a47c5f36f913061214709c38e185b6477c27ad8540dca4b89fabbea8` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1-prompt.txt` | 223 | `a5710e539026608482d4d654ba5cb236a6007ed8a26f63bb97c11e89bf586ea3` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1-tokens.bin` | 68 | `eeb7f496c6a681d9ab8e5456f153db1240d22ee0a2f6ff56b83c0c8e330b54ac` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1.bin` | 262144 | `9904825551e96ce13be89e56f6686e6a81acae1012e0e9fe55f8994e91d201de` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1.txt` | 1030649 | `34cd2ba383a302928245f9d8bb78c3981cb10fc7ecec3da80c91baf16eb0ed08` |
| `tensors.log` | 534585 | `8dfb0667542430e04d790a2376a13458772aaa7b40f2a5c855026099ab941217` |

### oracle-small / C01-code-short-02 / r1

绝对路径：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04/oracle-small/C01-code-short-02/r1`

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `CMD.txt` | 564 | `1ae05d68393587f6bc352f572dcd1e936dc124122eee7ca73eb9f6b67fde90d9` |
| `debug.log` | 1197 | `26a6cca15fa6b2cdf0105d36647634fb4a27e867fc3dbc2b476edc422f8b1b3c` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1-prompt.txt` | 141 | `daccaa7c4d851abce820551c8d386870e709b6f076ac2868e107bf429a82deac` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1-tokens.bin` | 56 | `1e1aa6e701060342dba07d32d46b0cbc36db17dc429e2c8cde0b368648f71e48` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1.bin` | 262144 | `3088521e980b721754a0fc7dc56bfbffef95ea2d1c6d60340d78fbdfca187225` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1.txt` | 1030475 | `19fcf5da44868a4287d4191d2f617c06d196bead0b92002780e1026cfdeb4634` |
| `tensors.log` | 534436 | `fed3b2e8d7f680a5c9d5f4969a749cc3f0f4feb1f94fef37235fc88c927ed7c9` |

### oracle-small / C01-code-short-02 / r2

绝对路径：`/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04/oracle-small/C01-code-short-02/r2`

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `CMD.txt` | 564 | `9d788515e2214a4d03532ba1c7443e42ae9234508df33b85d6ce8d3725619954` |
| `debug.log` | 1197 | `7404b62ad43be0b5f7c2bca893325cdd24849fb57f97897e98c55506b37d39cb` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1-prompt.txt` | 141 | `daccaa7c4d851abce820551c8d386870e709b6f076ac2868e107bf429a82deac` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1-tokens.bin` | 56 | `1e1aa6e701060342dba07d32d46b0cbc36db17dc429e2c8cde0b368648f71e48` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1.bin` | 262144 | `3088521e980b721754a0fc7dc56bfbffef95ea2d1c6d60340d78fbdfca187225` |
| `llamacpp-MNN-Pocket-0.3B-Instruct-Q4_1.txt` | 1030475 | `19fcf5da44868a4287d4191d2f617c06d196bead0b92002780e1026cfdeb4634` |
| `tensors.log` | 534436 | `88f926a7f903aa880191324847e588d323cda001f1bc9714065ab06844592ae0` |

