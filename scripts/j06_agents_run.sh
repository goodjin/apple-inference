#!/bin/bash
# J06 agents load 真模型运行编排（a04 serve，J 线引擎）：
#   lane R：reference（前缀关，16 条唯一 prompt 独立串行跑 = 各自独立运行的 token 参照）
#   lane S：a（A 类：共享前缀多 Agent 4+8 × 串行/并发）→ b（B 类：完全不同前缀 4+8 同域/异域 × 串行/并发）
#   两 lane 并行（2 个 serve 进程；J 线引擎 wait 占比高，两进程可重叠等待，省墙钟）；
#   burst（N=8 同时提交，TTFT/wait_blocks 观测）在两 lane 结束后独占运行；
#   最后 verify：逐请求 token 核对 + 命中统计断言 → summary.json / tables.md。
set -u
ROOT=/Users/good/local-ai/apps/apple-inference/.worktrees/J06
PY=/Users/good/local-ai/envs/qwen3.8/bin/python
LOAD=$ROOT/scripts/j06_agents_load.py
OUT=${OUT:-$ROOT/.runs/J06/load}
A04=${A04:-$ROOT/.runs/build-j06-clean/a04}
SPEC=${SPEC:-$ROOT/.runs/G01/qwen4-main.spec.json}
mkdir -p "$OUT"
run() { "$PY" "$LOAD" --a04 "$A04" --spec "$SPEC" --out "$OUT" "$@"; }
echo "start $(date '+%F %T') loadavg=$(uptime | sed 's/.*load averages: //')" | tee "$OUT/run.log"

run --phase reference --port 18411 > "$OUT/reference.out" 2>&1 &
pr=$!
( run --phase a --port 18412 > "$OUT/a.out" 2>&1 && run --phase b --port 18413 > "$OUT/b.out" 2>&1 ) &
ps=$!
wait $pr; r1=$?
echo "reference done $(date '+%F %T') rc=$r1" | tee -a "$OUT/run.log"
wait $ps; r2=$?
echo "a+b done $(date '+%F %T') rc=$r2" | tee -a "$OUT/run.log"

echo "burst start $(date '+%F %T') loadavg=$(uptime | sed 's/.*load averages: //')" | tee -a "$OUT/run.log"
run --phase burst --port 18414 > "$OUT/burst.out" 2>&1; r3=$?
echo "burst done $(date '+%F %T') rc=$r3" | tee -a "$OUT/run.log"

run --phase verify > "$OUT/verify.out" 2>&1; r4=$?
cat "$OUT/verify.out" | tee -a "$OUT/run.log"
echo "done $(date '+%F %T') rc reference=$r1 a+b=$r2 burst=$r3 verify=$r4" | tee -a "$OUT/run.log"
exit $(( r1 || r2 || r3 || r4 ))
