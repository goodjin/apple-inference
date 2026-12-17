#!/usr/bin/env bash
# C04 oracle export runner (Homebrew llama.cpp 1.1.1 llama-debug).
# Determinism export: same model + same input + fixed seed, two independent processes.
#
# 双趟法（重要）：llama-debug 的 --save-logits 与 --tensor-filter 互斥
# （examples/debug/debug.cpp: 仅当 !params.save_logits 时才创建 tensor-filter 回调）。
# 因此本脚本对每样例跑两趟独立进程：
#   - logits 趟（--save-logits）        -> 末 token 的 n_vocab 维 logits 向量（.bin/.txt/-prompt.txt/-tokens.bin）
#   - 张量趟（--tensor-filter --verbose）-> 逐层边界张量的数值块（tensors.log），不带 --save-logits
# 两趟同模型、同输入、同 seed，确定性结论对两趟分别成立。
#
# 用法： run_export.sh {main|small|mtp-probe} <case_id> <run_id>
#   产物默认落在 <repo>/.runs/C04/oracle-{main,small}/<case_id>/<run_id>/
#   环境变量 RUN_DIR 可覆盖产物根目录（默认 <repo>/.runs/C04）。
set -euo pipefail

# repo 根：默认取本脚本所在目录的上级（oracle/ 的上一级）；可用 REPO 覆盖。
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUN_DIR="${RUN_DIR:-$REPO/.runs/C04}"
LOGDBG="${LLAMA_DEBUG:-/opt/homebrew/bin/llama-debug}"
TMPDIR="$RUN_DIR/tmp"
export TMPDIR
mkdir -p "$TMPDIR"

# Fixed config for ALL runs
SEED=1234
NGL=0
THREADS=4
N_PREDICT=4

MAIN_MODEL="/Users/good/local-ai/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
SMALL_MODEL="/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf"
MTP_MODEL="/Users/good/local-ai/models/qwen4-35b-a3b-gguf/mtp-Qwen4-35B-A3B-Q4_0.gguf"

# tensor-filter regex: per-layer boundary tensors (short graph names, no blk.N. prefix).
# 注：模式会被加 '^' 锚定、用 regex_search 匹配；多张量名用 '|' 分隔。
TF_REGEX='attn_norm|ffn_norm|ffn_out|embd|result_norm|result_output'

usage() { echo "usage: $0 {main|small|mtp-probe} <case_id> <run_id>"; exit 2; }

run_one() {
  local model="$1" case="$2" runid="$3" tag="$4"
  local outdir="$RUN_DIR/$tag/$case/$runid"
  local logf="$outdir/debug.log"
  mkdir -p "$outdir"
  local promptf="$RUN_DIR/$tag/$case/prompt.txt"
  echo "[run] tag=$tag case=$case run=$runid model=$(basename "$model") out=$outdir" | tee "$outdir/CMD.txt"
  {
    echo "binary: $LOGDBG"
    "$LOGDBG" --version 2>&1 | head -3
    echo "command:"
    echo "$LOGDBG -m <model> -f <prompt> -n $N_PREDICT -s $SEED -ngl $NGL -t $THREADS --no-warmup --verbose --save-logits --logits-output-dir <out> --tensor-filter \"$TF_REGEX\""
  } | tee -a "$outdir/CMD.txt"
  # run (logits-only, no tensor filter) -> .bin/.txt/-prompt.txt/-tokens.bin
  "$LOGDBG" -m "$model" -f "$promptf" -n "$N_PREDICT" -s "$SEED" -ngl "$NGL" -t "$THREADS" \
     --no-warmup --save-logits --logits-output-dir "$outdir" > "$logf" 2>&1
  echo "  logits-run exit=$? log=$logf"
  # run (tensor filter, verbose) -> per-layer boundary tensors in tensors.log; NO --save-logits
  # (debug.cpp: if(!params.save_logits) cb_data.emplace(...) -- tensor callback only when save_logits is OFF)
  "$LOGDBG" -m "$model" -f "$promptf" -n "$N_PREDICT" -s "$SEED" -ngl "$NGL" -t "$THREADS" \
     --no-warmup --verbose --tensor-filter "$TF_REGEX" \
     --logits-output-dir "$outdir" > "$outdir/tensors.log" 2>&1
  echo "  tensor-run exit=$? log=$outdir/tensors.log"
  echo "$outdir"
}

case "$1" in
  main)     run_one "$MAIN_MODEL"  "$2" "$3" "oracle-main" ;;
  small)    run_one "$SMALL_MODEL" "$2" "$3" "oracle-small" ;;
  mtp-probe)
     outdir="$RUN_DIR/mtp-probe"
     mkdir -p "$outdir"
     echo "[mtp-probe] independent load attempt of mtp sidecar" | tee "$outdir/CMD.txt"
     "$LOGDBG" -m "$MTP_MODEL" -p "Hello" -n 4 -s "$SEED" -ngl "$NGL" -t "$THREADS" \
        --no-warmup --save-logits --logits-output-dir "$outdir" > "$outdir/mtp.log" 2>&1 \
        && echo "  mtp load: SUCCESS" \
        || echo "  mtp load: FAILED (see mtp.log)"
     ;;
  *) usage ;;
esac
