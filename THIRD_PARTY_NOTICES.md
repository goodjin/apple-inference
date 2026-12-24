# 第三方组件说明（THIRD-PARTY NOTICES）

本仓库是开发快照，下面列出它引用或派生自的第三方材料。第三方材料各自适用其原有许可证，
许可证原文随本快照一并放在 `third_party/` 下。

本快照不包含任何模型权重文件；`third_party/` 里只有许可证原文。

## 1. llama.cpp / ggml

- 用途：本仓库的部分量化类型解码、注意力层描述表与 CPU 参照，语义按 llama.cpp 的实现逐行核对
  （源码引用见 `gguf/` 下各模块的注释）。
- 许可证：MIT。
- 许可证原文：`third_party/llama.cpp/LICENSE`
  （SHA-256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`）。

本仓库不含 llama.cpp 的源码，只含与之对照写出的实现与用例。

## 2. MNN Pocket 0.3B（GGUF 量化版）模型数据

- 用途：小模型用例与逐层参照期望数据的来源模型（`MNN-Pocket-0.3B-Instruct-Q4_1.gguf`）。
  本快照只保留其许可证原文，不含权重文件，也不含由该权重导出的运行产物。
- 许可证：Apache License 2.0。
- 许可证原文：`third_party/mnn-pocket-0.3b-gguf/LICENSE.txt`
  （SHA-256 `c4082a47027777530d49447f8f105002466257bcb2985f5aded0736d10061729`）。

## 3. 本项目自身的许可证

本快照尚未指定项目许可证，故仓库根目录没有 LICENSE 文件。许可证由版权所有者另行确定后再补入；
在此之前，第三方材料仍按上面各自的许可证使用。
