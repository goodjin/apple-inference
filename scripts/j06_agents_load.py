#!/usr/bin/env python3
"""J06 agents load: shared-prefix multi-agent (A) vs disjoint-prefix (B) loads on `a04 serve`.

J 阶段 J06 卡：复现「共享前缀多 Agent」与「完全不同前缀」两类负载，对照各自独立运行
（前缀关闭）逐请求核对 token 与命中位置统计。本脚本只做观测与记录；断言/汇总在
`--phase verify` 里做（读取各 phase 落盘的 JSON 与 reference.json）。

Phases（每个 phase 自己起一个 a04 serve 子进程、跑完 SIGTERM 停服并落盘）：
  reference  前缀关（PAGED=1 + PREFILL_CHUNK=16 + J03_EVICT=1，不设 PREFIX）：16 条唯一 prompt
             串行独立跑，得逐请求 token 参照（= 各自独立运行）。
  a          前缀开（PREFIX=1 + PAGED=1 + PREFILL_CHUNK=16 + J03_EVICT=1）：A 类（共享 system
             前缀 ≥128 token + 每 Agent 不同短后缀）四轮：A4 串行 / A4 并发 / A8 串行 / A8 并发。
  b          同前缀开：B 类（8 条完全不同的长 prompt）四轮：同域串行 N=4 / 同域并发 N=8 /
             异域串行 N=4 / 异域并发 N=8。
  burst      N=8 同时提交的突发到达（SSE 流式量客户端 TTFT；/debug/blocks 取 first_block 的
             wait_blocks/start_ns）——应独占运行（不与其它 lane 并行），否则 TTFT 被污染。
  eviction   前缀开 + J03_PRESSURE=1：ev-1 新算登记 → POST /debug/pressure 注入 75%/100MiB
             → J03 第 1 级 LRU 驱逐 → ev-2 recomputed_after_eviction（全量重算）→ ev-3 恢复命中。
  verify     读全部结果 + reference，逐请求断言并输出 summary.json / tables.md。

环境：/Users/good/local-ai/envs/qwen3.8/bin/python 或 python3（只用标准库）。
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

MODEL_DIR = "/Users/good/local-ai/models/qwen4-35b-a3b-gguf"
MODEL_ID = "Qwen4-35B-A3B-Q4_K_M"
MAX_TOKENS = 16
MAX_CTX = 512
MAX_CONCURRENT = 8
MAX_QUEUE = 16

# ---------------------------------------------------------------------------
# Prompt 集（固化；token 数由真模型 tokenizer 实测，见 REPORT §2）
# ---------------------------------------------------------------------------
# A 类共享 system 前缀：system: + SHARED_SYSTEM = 134 token（≥128，64/128 两个 64 对齐检查点
# 都落在共享段内）；每个 Agent 的 prompt = 150–153 token（<192，预填/16 步 decode 不跨 192）。
SHARED_SYSTEM = (
    "You are the shared assistant for a small team of agents. "
    "All agents use the same operating notes, so read them once and reuse them. "
    "Operating notes: answer briefly and accurately; prefer plain words; never invent facts; "
    "keep the same tone for every agent; check your arithmetic before answering; "
    "when a question is ambiguous, state the assumption you used. "
    "Shared rules: keep responses concise; use the facts in this context; "
    "do not repeat the question; finish within a short paragraph; "
    "number lists when asked; stay consistent with earlier answers. "
    "Shared rule 1: be brief and accurate. Shared rule 2: be brief and accurate. "
    "Always reply in English."
)

AGENT_QUESTIONS = [
    "Agent 0 asks: what is the capital of France?",
    "Agent 1 asks: name a prime number below twenty.",
    "Agent 2 asks: how many days are in a leap year?",
    "Agent 3 asks: what gas do plants absorb from air?",
    "Agent 4 asks: which planet is closest to the sun?",
    "Agent 5 asks: what is the boiling point of water in Celsius?",
    "Agent 6 asks: who wrote the play Romeo and Juliet?",
    "Agent 7 asks: what is the square root of eighty one?",
]

# B 类：8 条完全不同的长 prompt（无共享段；每条 65–77 token，>64 → 各自在 64 位登记检查点，
# 但 token[0:64] 互不相同 → 互不命中）。
B_PROMPTS = [
    "Astronomers classify stars by their spectra. Blue stars are hot and young, while red giants "
    "are cool and old. Describe in two sentences how a star's colour tells us about its "
    "temperature. Mention what the dark lines in a spectrum reveal about the elements present in "
    "the outer layers of the star, and why the same pattern can appear in a laboratory flame.",
    "To make a good vegetable stock, start with cold water and add onions, carrots, celery, and a "
    "few peppercorns. Simmer gently for an hour and skim the foam. Explain why the stock should "
    "never boil hard. Include what happens to the vegetables if the pot is left on high heat for "
    "too long, and how the flavour of the finished stock changes.",
    "The printing press changed Europe in the fifteenth century. Books became cheaper and ideas "
    "travelled faster than ever before. Summarise two consequences of this change for ordinary "
    "readers. Then say why printers were sometimes punished for what they published, and how a "
    "single printed sheet could reach hundreds of people in a short time in Europe.",
    "In Python, a list stores references to objects, while a tuple is immutable. Slicing a list "
    "makes a shallow copy. Explain briefly when a tuple is a better choice than a list. Give one "
    "example where using a list instead of a tuple could cause a subtle bug, and say how a test "
    "could catch that bug early.",
    "Mitochondria produce most of the energy a cell needs. They have their own DNA and are "
    "inherited from the mother in humans. Describe one reason this matters for studying inherited "
    "disease. Explain why a mutation in mitochondrial DNA can affect tissues like muscle and brain "
    "more than others, and why symptoms often appear in childhood or during periods of illness.",
    "The Amazon river carries more water than any other river on Earth. Its basin covers millions "
    "of square kilometres and supports enormous biodiversity. Name two ways the river shapes life "
    "in the region. Then describe one seasonal change that affects animals living along its banks, "
    "and how local people adapt their farming to the rise and fall of the water.",
    "A jazz quartet usually includes saxophone, piano, bass, and drums. The players trade solos "
    "around a shared chord progression. Explain what keeps the performance together when nobody "
    "is conducting. Say what the rhythm section does while a soloist is playing, and how a sudden "
    "change of key would be signalled to the group.",
    "When a central bank raises interest rates, borrowing becomes more expensive. Spending and "
    "investment usually slow, and inflation may ease after a delay. State one trade-off of raising "
    "interest rates quickly. Explain how that trade-off might affect someone who is trying to buy "
    "a first home, and why savers may benefit at the same time.",
]

# 环境（prefix 开 / 关；均保留 PAGED + PREFILL_CHUNK=16：前缀边界 64/128 落在分块边界上）
ENV_ON = {
    "QWEN4EXP_PREFIX": "1",
    "QWEN4EXP_PAGED": "1",
    "QWEN4EXP_PREFILL_CHUNK": "16",
    "QWEN4EXP_J03_EVICT": "1",
}
ENV_OFF = {
    "QWEN4EXP_PAGED": "1",
    "QWEN4EXP_PREFILL_CHUNK": "16",
    "QWEN4EXP_J03_EVICT": "1",
}


def agent_body(i: int) -> dict:
    return {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": SHARED_SYSTEM},
            {"role": "user", "content": AGENT_QUESTIONS[i]},
        ],
        "max_tokens": MAX_TOKENS,
    }


def b_body(i: int) -> dict:
    return {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": B_PROMPTS[i]}],
        "max_tokens": MAX_TOKENS,
    }


def chat(port: int, body: dict, request_id: str, domain: str | None = None,
         stream: bool = False, timeout: float = 3600.0) -> dict:
    b = dict(body)
    b["request_id"] = request_id
    if domain is not None:
        b["domain"] = domain
    if stream:
        b["stream"] = True
    data = json.dumps(b).encode("utf-8")
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", body=data,
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if not stream:
        raw = resp.read().decode("utf-8")
        elapsed = time.time() - t0
        conn.close()
        if resp.status != 200:
            raise RuntimeError(f"{request_id}: HTTP {resp.status} {raw[:400]}")
        j = json.loads(raw)
        return {"json": j, "elapsed_s": round(elapsed, 3), "t0": t0}
    # SSE：event: delta / event: done + data: {...}（见 serve streamResponse）。
    # TTFT = 从发出请求到首个 delta 事件（首个可见输出）的客户端墙钟。
    ttft = None
    done = None
    ev_name = None
    buf = b""
    while True:
        chunk = resp.read1(65536)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if line.startswith(b"event:"):
                ev_name = line[6:].strip().decode("utf-8")
                continue
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            try:
                ev = json.loads(payload.decode("utf-8"))
            except Exception:
                continue
            if ev_name == "delta" and ttft is None:
                ttft = time.time() - t0
            if ev_name == "done":
                done = ev
    elapsed = time.time() - t0
    conn.close()
    if resp.status != 200 or done is None:
        raise RuntimeError(f"{request_id}: SSE failed status={resp.status}")
    return {"json": done, "elapsed_s": round(elapsed, 3), "ttft_s": None if ttft is None else round(ttft, 3), "t0": t0}


def get_json(port: int, path: str, timeout: float = 60.0) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(port: int, path: str, body: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Server:
    def __init__(self, a04: str, spec: str, port: int, env_extra: dict, log_path: Path):
        self.port = port
        self.log_path = log_path
        env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN4EXP_")}
        env.update(env_extra)
        self.log = open(log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [a04, "serve", "--model", MODEL_DIR, "--spec", spec, "--port", str(port),
             "--max-ctx", str(MAX_CTX), "--max-concurrent", str(MAX_CONCURRENT),
             "--max-queue", str(MAX_QUEUE)],
            env=env, stdout=self.log, stderr=subprocess.STDOUT)

    def wait_ready(self, timeout: float = 300.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server died rc={self.proc.returncode} (see {self.log_path})")
            try:
                h = get_json(self.port, "/health", timeout=5)
                if h.get("status") == "ok":
                    return
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError(f"server not ready in {timeout}s (see {self.log_path})")

    def stop(self) -> int:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()
        return self.proc.returncode


def blocks_for(port: int, ids: list[str]) -> dict[str, list[dict]]:
    """从 /debug/blocks 取指定请求的块日志（按 request_id 归组）。"""
    dbg = get_json(port, "/debug/blocks")
    out: dict[str, list[dict]] = {i: [] for i in ids}
    for e in dbg.get("blocks", []):
        rid = e.get("request_id", "")
        if rid in out:
            out[rid].append(e)
    return out


def record_request(res: dict, rid: str, phase: str, round_name: str, domain: str | None,
                   prompt_key: str, blks: list[dict]) -> dict:
    j = res["json"]
    plan = j.get("plan", {})
    pfx = plan.get("prefix")
    rec = {
        "id": rid,
        "phase": phase,
        "round": round_name,
        "domain": domain,
        "prompt_key": prompt_key,
        "prompt_tokens": j["usage"]["prompt_tokens"],
        "tokens": j["token_ids"],
        "finish_reason": j.get("finish_reason"),
        "elapsed_s": res["elapsed_s"],
        "t0": round(res.get("t0", 0.0), 3),
        "prefix": pfx,
        "blocks": [{"kind": b["kind"], "tokens": b["tokens"], "first_block": b["first_block"],
                    "wait_blocks": b["wait_blocks"], "start_ns": b["start_ns"],
                    "elapsed_ns": b["elapsed_ns"]} for b in blks],
    }
    if "ttft_s" in res:
        rec["ttft_s"] = res["ttft_s"]
    return rec


def save(out_dir: Path, name: str, obj) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------
def phase_reference(args, out: Path) -> None:
    srv = Server(args.a04, args.spec, args.port, ENV_OFF, out / "serve-reference.log")
    try:
        srv.wait_ready()
        health_before = get_json(args.port, "/health")
        reqs = []
        for i in range(8):
            res = chat(args.port, agent_body(i), f"ref-A{i}")
            reqs.append(record_request(res, f"ref-A{i}", "reference", "ref-A", None, f"A{i}", []))
        for i in range(8):
            res = chat(args.port, b_body(i), f"ref-B{i}")
            reqs.append(record_request(res, f"ref-B{i}", "reference", "ref-B", None, f"B{i}", []))
        health_after = get_json(args.port, "/health")
    finally:
        rc = srv.stop()
    save(out, "reference.json", {"phase": "reference", "env": ENV_OFF, "requests": reqs,
                                 "health_before": health_before, "health_after": health_after,
                                 "server_rc": rc})
    print(f"[reference] {len(reqs)} requests, stop_rc={rc}")


def _run_round(port: int, body_fn, phase: str, round_name: str, agents: list[int],
               domains: list[str | None], serial: bool, out: Path, use_stream: bool = False):
    ids = [f"{round_name}-a{i}" for i in agents]
    if serial:
        recs = []
        for i, rid, dom in zip(agents, ids, domains):
            res = chat(port, body_fn(i), rid, dom, stream=use_stream)
            blks = blocks_for(port, [rid])[rid]
            recs.append(record_request(res, rid, phase, round_name, dom, f"P{i}", blks))
        return recs
    barrier = threading.Barrier(len(agents))
    results: dict[str, dict] = {}

    def worker(i, rid, dom):
        barrier.wait()
        try:
            results[rid] = chat(port, body_fn(i), rid, dom, stream=use_stream)
        except Exception as e:  # noqa: BLE001
            results[rid] = {"error": str(e)}

    ths = [threading.Thread(target=worker, args=(i, rid, dom))
           for i, rid, dom in zip(agents, ids, domains)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    for rid in ids:
        if "error" in results[rid]:
            raise RuntimeError(f"{rid}: {results[rid]['error']}")
    allb = blocks_for(port, ids)
    return [record_request(results[rid], rid, phase, round_name, dom, f"P{i}", allb[rid])
            for i, rid, dom in zip(agents, ids, domains)]


def phase_a(args, out: Path) -> None:
    srv = Server(args.a04, args.spec, args.port, ENV_ON, out / "serve-a.log")
    try:
        srv.wait_ready()
        health_before = get_json(args.port, "/health")
        rounds = []
        spec = [
            ("A4-serial", [0, 1, 2, 3], ["tenant-a"] * 4, True),
            ("A4-concurrent", [0, 1, 2, 3], ["tenant-a"] * 4, False),
            ("A8-serial", list(range(8)), ["tenant-a"] * 8, True),
            ("A8-concurrent", list(range(8)), ["tenant-a"] * 8, False),
        ]
        for rname, agents, domains, serial in spec:
            recs = _run_round(args.port, agent_body, "a", rname, agents, domains, serial, out)
            rounds.append({"round": rname, "serial": serial, "requests": recs,
                           "prefix_stats": get_json(args.port, "/health").get("prefix"),
                           "pool_live_bytes": get_json(args.port, "/debug/blocks").get("pool_live_bytes")})
            print(f"[a] {rname}: {len(recs)} requests")
        health_after = get_json(args.port, "/health")
        dbg = get_json(args.port, "/debug/blocks")
    finally:
        rc = srv.stop()
    save(out, "a.json", {"phase": "a", "env": ENV_ON, "rounds": rounds,
                         "health_before": health_before, "health_after": health_after,
                         "pool_live_bytes_end": dbg.get("pool_live_bytes"), "server_rc": rc})
    print(f"[a] done, stop_rc={rc}")


def phase_b(args, out: Path) -> None:
    srv = Server(args.a04, args.spec, args.port, ENV_ON, out / "serve-b.log")
    try:
        srv.wait_ready()
        health_before = get_json(args.port, "/health")
        rounds = []
        spec = [
            # 同 domain 两档 N=4/8：N=4 串行、N=8 并发。每轮各用一个全新的同域
            # （tenant-b / tenant-b2）：B 类各 Agent 前缀完全不同，域内不应出现命中；
            # 若复用同一域，上一轮同 prompt 的检查点会让「同 prompt 复访」命中（那是
            # A 类的复用语义，不是 B 类负载）。
            ("B4-same-serial", [0, 1, 2, 3], ["tenant-b"] * 4, True),
            ("B8-same-concurrent", list(range(8)), ["tenant-b2"] * 8, False),
            # 异 domain 两档 N=4/8：每个 Agent 各自一个域
            ("B4-diff-serial", [0, 1, 2, 3], [f"tenant-d{i}" for i in range(4)], True),
            ("B8-diff-concurrent", list(range(8)), [f"tenant-x{i}" for i in range(8)], False),
        ]
        for rname, agents, domains, serial in spec:
            recs = _run_round(args.port, b_body, "b", rname, agents, domains, serial, out)
            rounds.append({"round": rname, "serial": serial, "requests": recs,
                           "prefix_stats": get_json(args.port, "/health").get("prefix"),
                           "pool_live_bytes": get_json(args.port, "/debug/blocks").get("pool_live_bytes")})
            print(f"[b] {rname}: {len(recs)} requests")
        health_after = get_json(args.port, "/health")
        dbg = get_json(args.port, "/debug/blocks")
    finally:
        rc = srv.stop()
    save(out, "b.json", {"phase": "b", "env": ENV_ON, "rounds": rounds,
                         "health_before": health_before, "health_after": health_after,
                         "pool_live_bytes_end": dbg.get("pool_live_bytes"), "server_rc": rc})
    print(f"[b] done, stop_rc={rc}")


def phase_burst(args, out: Path) -> None:
    """N=8 同时提交（barrier 齐发；流式量客户端 TTFT；块日志取 first_block wait_blocks）。"""
    srv = Server(args.a04, args.spec, args.port, ENV_ON, out / "serve-burst.log")
    try:
        srv.wait_ready()
        health_before = get_json(args.port, "/health")
        recs = _run_round(args.port, b_body, "burst", "BURST8", list(range(8)),
                          ["tenant-burst"] * 8, False, out, use_stream=True)
        health_after = get_json(args.port, "/health")
        dbg = get_json(args.port, "/debug/blocks")
        loadavg = os.getloadavg()
    finally:
        rc = srv.stop()
    save(out, "burst.json", {"phase": "burst", "env": ENV_ON, "rounds": [
        {"round": "BURST8", "serial": False, "requests": recs,
         "prefix_stats": health_after.get("prefix")}],
        "health_before": health_before, "health_after": health_after,
        "pool_live_bytes_end": dbg.get("pool_live_bytes"), "loadavg": loadavg, "server_rc": rc})
    print(f"[burst] done, stop_rc={rc}")


def phase_eviction(args, out: Path) -> None:
    env = dict(ENV_ON)
    env["QWEN4EXP_J03_PRESSURE"] = "1"
    srv = Server(args.a04, args.spec, args.port, env, out / "serve-eviction.log")
    try:
        srv.wait_ready()
        health_before = get_json(args.port, "/health")
        recs = []
        r1 = chat(args.port, agent_body(0), "EV1-a0", "tenant-ev")
        blks = blocks_for(args.port, ["EV1-a0"])["EV1-a0"]
        recs.append(record_request(r1, "EV1-a0", "eviction", "EV", "tenant-ev", "A0", blks))
        stats_after_ev1 = get_json(args.port, "/health").get("prefix")
        dbg_after_ev1 = get_json(args.port, "/debug/blocks")
        # 真模型 prompt 150+ token 在 L=64 与 L=128 各登记一个检查点（2 个快照）。第 1 级
        # 压力「驱逐到开销 < 4×unit 或水位 < 70%」——注入 75%/100MiB 一次驱逐 1 个
        # （LRU 最旧 = L=64），再注入一次驱逐剩下的 L=128，直到无引用检查点耗尽。
        pressures = []
        for _ in range(3):
            pr = post_json(args.port, "/debug/pressure",
                           {"live_bytes": 75 * 1024 * 1024, "quota_bytes": 100 * 1024 * 1024})
            pressures.append(pr)
            if (pr.get("prefix") or {}).get("checkpoints", 1) == 0:
                break
        pressure = pressures[0]
        stats_after_pressure = get_json(args.port, "/health").get("prefix")
        r2 = chat(args.port, agent_body(1), "EV2-a1", "tenant-ev")
        blks = blocks_for(args.port, ["EV2-a1"])["EV2-a1"]
        recs.append(record_request(r2, "EV2-a1", "eviction", "EV", "tenant-ev", "A1", blks))
        stats_after_ev2 = get_json(args.port, "/health").get("prefix")
        r3 = chat(args.port, agent_body(2), "EV3-a2", "tenant-ev")
        blks = blocks_for(args.port, ["EV3-a2"])["EV3-a2"]
        recs.append(record_request(r3, "EV3-a2", "eviction", "EV", "tenant-ev", "A2", blks))
        stats_after_ev3 = get_json(args.port, "/health").get("prefix")
        health_after = get_json(args.port, "/health")
        dbg = get_json(args.port, "/debug/blocks")
    finally:
        rc = srv.stop()
    save(out, "eviction.json", {
        "phase": "eviction", "env": env, "requests": recs, "pressure": pressure,
        "pressures": pressures,
        "stats_after_ev1": stats_after_ev1, "stats_after_pressure": stats_after_pressure,
        "stats_after_ev2": stats_after_ev2, "stats_after_ev3": stats_after_ev3,
        "pool_live_bytes_after_ev1": dbg_after_ev1.get("pool_live_bytes"),
        "pool_live_bytes_end": dbg.get("pool_live_bytes"), "server_rc": rc})
    print(f"[eviction] pressure={json.dumps(pressure)} stop_rc={rc}")


# ---------------------------------------------------------------------------
# Verify：逐请求断言 + 表格
# ---------------------------------------------------------------------------
def load(out: Path, name: str):
    p = out / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def all_rounds(doc: dict) -> list[dict]:
    if doc is None:
        return []
    if "rounds" in doc:
        return doc["rounds"]
    return [{"round": doc.get("phase", "?"), "requests": doc.get("requests", [])}]


def seq_of(rec: dict) -> list[tuple[int, int]]:
    return [(b["kind"], b["tokens"]) for b in rec["blocks"]]


def phase_verify(args, out: Path) -> int:
    ref_doc = load(out, "reference.json")
    if ref_doc is None:
        print("verify: reference.json missing")
        return 2
    refs = {r["prompt_key"]: r for r in ref_doc["requests"]}
    docs = {k: load(out, f"{k}.json") for k in ("a", "b", "burst", "eviction")}
    errors: list[str] = []
    warnings: list[str] = []

    def check(cond: bool, msg: str):
        if not cond:
            errors.append(msg)

    # ---- reference 自检 ----
    for k, r in refs.items():
        check(len(r["tokens"]) == MAX_TOKENS, f"reference {k}: 生成 {len(r['tokens'])} token（期望 {MAX_TOKENS}）")
        check(r["finish_reason"] == "length", f"reference {k}: finish_reason={r['finish_reason']}")
        check("prefix" not in (r["prefix"] or {}), f"reference {k}: 前缀关响应不应有 prefix 字段")
    check(ref_doc["health_after"].get("prefix") is None, "reference: 前缀关 /health 不应有 prefix")

    # ---- 逐请求 token 一致（全部 load 请求）----
    token_rows = []
    for pname in ("a", "b", "burst", "eviction"):
        for rnd in all_rounds(docs[pname]):
            for rec in rnd["requests"]:
                key = rec["prompt_key"]
                if key.startswith("P"):
                    # eviction / 轮次里用 P{i} 记 prompt 编号（A 类 Agent 号 / B 类编号）
                    key = ("A" if rec["phase"] in ("a", "eviction") else "B") + key[1:]
                ref = refs.get(key)
                if ref is None:
                    errors.append(f"{rec['id']}: 无 reference 条目（key={key}）")
                    continue
                same = rec["tokens"] == ref["tokens"]
                check(same, f"{rec['id']}: token 与独立运行不一致（ref={ref['tokens']} got={rec['tokens']}）")
                token_rows.append({
                    "id": rec["id"], "round": rnd["round"], "prompt_key": key,
                    "prompt_tokens": rec["prompt_tokens"], "gen_tokens": len(rec["tokens"]),
                    "match": same, "elapsed_s": rec["elapsed_s"],
                })

    # ---- A 类：命中统计 / 块序列 ----
    a_doc = docs["a"]
    a_rows = []
    if a_doc is not None:
        for rnd in a_doc["rounds"]:
            for rec in rnd["requests"]:
                p = rec["prefix"] or {}
                blk = rec["blocks"]
                pre = [b for b in blk if b["kind"] == 0]
                dec = [b for b in blk if b["kind"] == 1]
                pre_tokens = sum(b["tokens"] for b in pre)
                seeded = p.get("seeded_tokens", 0)
                a_rows.append({
                    "id": rec["id"], "round": rnd["round"], "domain": rec["domain"],
                    "prompt_tokens": rec["prompt_tokens"], "outcome": p.get("outcome"),
                    "lookup": p.get("lookup"), "seeded": seeded,
                    "saved": p.get("saved_prefill_steps"), "checkpoint_id": p.get("checkpoint_id"),
                    "prefill_blocks": [b["tokens"] for b in pre], "prefill_tokens": pre_tokens,
                    "decode_blocks": len(dec), "first_wait": blk[0]["wait_blocks"] if blk else None,
                    "elapsed_s": rec["elapsed_s"],
                })
                check(p.get("outcome") in ("computed_new", "resumed_from_checkpoint"),
                      f"{rec['id']}: outcome={p.get('outcome')}")
                check(p.get("saved_prefill_steps") == seeded, f"{rec['id']}: saved_prefill_steps != seeded_tokens")
                # 块数：剩余预填 = prompt_tokens - seeded，按 16 分块（末块可余）
                remain = rec["prompt_tokens"] - seeded
                want_blocks = []
                r = remain
                while r > 0:
                    want_blocks.append(min(16, r))
                    r -= 16
                check([b["tokens"] for b in pre] == want_blocks,
                      f"{rec['id']}: 预填块 {[b['tokens'] for b in pre]} != 期望 {want_blocks}（seeded={seeded}）")
                check(pre_tokens == remain, f"{rec['id']}: 预填 token {pre_tokens} != {remain}")
                # max_tokens=16：首 token 来自预填块 logits，之后 15 个 decode 块（D1×15）
                check(len(dec) == MAX_TOKENS - 1, f"{rec['id']}: decode 块 {len(dec)} != {MAX_TOKENS - 1}")
                # 块序：全部预填块在前，decode 块在后
                kinds = [b["kind"] for b in blk]
                check(kinds == [0] * len(pre) + [1] * len(dec), f"{rec['id']}: 块序应预填在前 decode 在后")
        # 轮次语义：A4 串行第一轮首条 computed_new，其余 resumed；后续轮全 resumed
        rounds_by_name = {r["round"]: r["requests"] for r in a_doc["rounds"]}
        for rname, recs in rounds_by_name.items():
            for idx, rec in enumerate(recs):
                p = rec["prefix"] or {}
                if rname == "A4-serial" and idx == 0:
                    check(p.get("outcome") == "computed_new" and p.get("seeded_tokens") == 0,
                          f"{rec['id']}: 首条应 computed_new/seeded=0，实为 {p.get('outcome')}/{p.get('seeded_tokens')}")
                    check(p.get("lookup") == "domain_miss", f"{rec['id']}: 首条 lookup 应 domain_miss")
                else:
                    check(p.get("outcome") == "resumed_from_checkpoint" and p.get("lookup") == "hit",
                          f"{rec['id']}: 应 resumed/hit，实为 {p.get('outcome')}/{p.get('lookup')}")
                    check(p.get("seeded_tokens") == 128 and p.get("saved_prefill_steps") == 128,
                          f"{rec['id']}: seeded/saved 应 128/128，实为 {p.get('seeded_tokens')}/{p.get('saved_prefill_steps')}")
                    check((p.get("checkpoint_id") or 0) > 0, f"{rec['id']}: checkpoint_id 应 > 0")
        # 并发轮块交错
        for rnd in a_doc["rounds"]:
            if "concurrent" not in rnd["round"]:
                continue
            jobs = []
            for rec in rnd["requests"]:
                for b in rec["blocks"]:
                    jobs.append(rec["id"])
            # 按时间排序块（start_ns）看交错
            flat = sorted(((b["start_ns"], rec["id"]) for rec in rnd["requests"] for b in rec["blocks"]))
            seq = [rid for _, rid in flat]
            switches = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
            check(switches >= len(rnd["requests"]),
                  f"{rnd['round']}: 块交错切换次数 {switches} < {len(rnd['requests'])}（未按块粒度交替）")
            # 无饿死（rr 界）：每个请求首块就绪后的排队块数 ≤ N−1（真模型请求到达受
            # tok_mu 串行分词影响有先后，故不要求「前 N 块恰覆盖 N 个请求」）
            waits = [rec["blocks"][0]["wait_blocks"] for rec in rnd["requests"] if rec["blocks"]]
            check(len(waits) == len(rnd["requests"]) and max(waits) <= len(rnd["requests"]) - 1,
                  f"{rnd['round']}: 首块 wait_blocks {waits} 超出 rr 界 N−1={len(rnd['requests']) - 1}")
        # 统计
        st = a_doc["health_after"].get("prefix") or {}
        n_a = sum(len(r["requests"]) for r in a_doc["rounds"])
        check(st.get("requests") == n_a, f"a: stats.requests={st.get('requests')} != {n_a}")
        check(st.get("computed_new") == 1, f"a: computed_new={st.get('computed_new')} != 1")
        check(st.get("resumed") == n_a - 1, f"a: resumed={st.get('resumed')} != {n_a - 1}")
        check(st.get("seeded_tokens_total") == 128 * (n_a - 1),
              f"a: seeded_total={st.get('seeded_tokens_total')} != {128 * (n_a - 1)}")
        check(st.get("registrations") == 2, f"a: registrations={st.get('registrations')} != 2（64/128 各一次）")
        check(st.get("checkpoints") == 2, f"a: checkpoints={st.get('checkpoints')} != 2")
        check(st.get("register_rejected") == 0, f"a: register_rejected={st.get('register_rejected')} != 0")

    # ---- B 类：零命中 ----
    b_doc = docs["b"]
    b_rows = []
    if b_doc is not None:
        for rnd in b_doc["rounds"]:
            for rec in rnd["requests"]:
                p = rec["prefix"] or {}
                blk = rec["blocks"]
                pre = [b for b in blk if b["kind"] == 0]
                dec = [b for b in blk if b["kind"] == 1]
                b_rows.append({
                    "id": rec["id"], "round": rnd["round"], "domain": rec["domain"],
                    "prompt_tokens": rec["prompt_tokens"], "outcome": p.get("outcome"),
                    "lookup": p.get("lookup"), "seeded": p.get("seeded_tokens"),
                    "saved": p.get("saved_prefill_steps"), "checkpoint_id": p.get("checkpoint_id"),
                    "prefill_blocks": [b["tokens"] for b in pre],
                    "prefill_tokens": sum(b["tokens"] for b in pre),
                    "decode_blocks": len(dec),
                    "elapsed_s": rec["elapsed_s"],
                })
                check(p.get("outcome") == "computed_new", f"{rec['id']}: B 应 computed_new，实为 {p.get('outcome')}")
                check(p.get("lookup") in ("domain_miss", "fingerprint_miss", "no_match"),
                      f"{rec['id']}: B lookup 应无命中（domain_miss/fingerprint_miss/no_match），实为 {p.get('lookup')}")
                check(p.get("seeded_tokens") == 0 and p.get("saved_prefill_steps") == 0,
                      f"{rec['id']}: B seeded/saved 应 0")
                check(p.get("checkpoint_id") == 0, f"{rec['id']}: B checkpoint_id 应 0")
                want = []
                r = rec["prompt_tokens"]
                while r > 0:
                    want.append(min(16, r))
                    r -= 16
                check([b["tokens"] for b in pre] == want,
                      f"{rec['id']}: B 预填块 {[b['tokens'] for b in pre]} != {want}")
                check(len(dec) == MAX_TOKENS - 1, f"{rec['id']}: B decode 块 {len(dec)} != {MAX_TOKENS - 1}")
        # 并发轮交错
        for rnd in b_doc["rounds"]:
            if "concurrent" not in rnd["round"]:
                continue
            flat = sorted(((b["start_ns"], rec["id"]) for rec in rnd["requests"] for b in rec["blocks"]))
            seq = [rid for _, rid in flat]
            switches = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
            check(switches >= len(rnd["requests"]),
                  f"{rnd['round']}: 块交错切换次数 {switches} < {len(rnd['requests'])}")
            waits = [rec["blocks"][0]["wait_blocks"] for rec in rnd["requests"] if rec["blocks"]]
            check(len(waits) == len(rnd["requests"]) and max(waits) <= len(rnd["requests"]) - 1,
                  f"{rnd['round']}: 首块 wait_blocks {waits} 超出 rr 界 N−1={len(rnd['requests']) - 1}")
        st = b_doc["health_after"].get("prefix") or {}
        n_b = sum(len(r["requests"]) for r in b_doc["rounds"])
        check(st.get("requests") == n_b, f"b: stats.requests={st.get('requests')} != {n_b}")
        check(st.get("computed_new") == n_b, f"b: computed_new={st.get('computed_new')} != {n_b}")
        check(st.get("resumed") == 0 and st.get("recomputed_after_eviction") == 0,
              f"b: resumed/recomputed 应 0，实为 {st.get('resumed')}/{st.get('recomputed_after_eviction')}")
        check(st.get("seeded_tokens_total") == 0, f"b: seeded_total={st.get('seeded_tokens_total')} != 0")
        check(st.get("evictions") == 0, f"b: evictions={st.get('evictions')} != 0")
        check(st.get("registrations") == n_b and st.get("checkpoints") == n_b,
              f"b: registrations/checkpoints={st.get('registrations')}/{st.get('checkpoints')} != {n_b}（每条唯一 prompt×域 各登记 1 个，但从未被复用）")

    # ---- burst ----
    burst_doc = docs["burst"]
    burst_rows = []
    burst_summary = {}
    if burst_doc is not None:
        rnd = burst_doc["rounds"][0]
        recs = rnd["requests"]
        check(len(recs) == 8, f"burst: 请求数 {len(recs)} != 8")
        for rec in recs:
            p = rec["prefix"] or {}
            check(p.get("outcome") == "computed_new", f"{rec['id']}: burst 应 computed_new（新域）")
            check(p.get("lookup") in ("domain_miss", "fingerprint_miss", "no_match"),
                  f"{rec['id']}: burst lookup 应无命中，实为 {p.get('lookup')}")
            blk = rec["blocks"]
            first = [b for b in blk if b["first_block"]]
            check(len(first) == 1, f"{rec['id']}: first_block 条目应恰 1 个")
            fb = first[0] if first else None
            burst_rows.append({
                "id": rec["id"], "domain": rec["domain"], "prompt_tokens": rec["prompt_tokens"],
                "outcome": p.get("outcome"), "ttft_s": rec.get("ttft_s"),
                "first_block_wait_blocks": fb["wait_blocks"] if fb else None,
                "first_block_tokens": fb["tokens"] if fb else None,
                "first_block_start_ns": fb["start_ns"] if fb else None,
                "blocks": len(blk), "elapsed_s": rec["elapsed_s"],
            })
        waits = sorted(r["first_block_wait_blocks"] for r in burst_rows if r["first_block_wait_blocks"] is not None)
        check(len(waits) == 8, f"burst: first_block 条目 {len(waits)} != 8")
        check(bool(waits) and waits[0] == 0, f"burst: 最小首块 wait_blocks {waits[:1]} != 0")
        check(bool(waits) and waits[-1] <= 7,
              f"burst: 首块 wait_blocks 最大 {waits[-1] if waits else None} > N−1=7（B3 界被突破）")
        # 真模型请求到达受服务端 tok_mu 串行分词影响有先后（arrival spread 见 burst_summary）；
        # 无饿死以 rr 界「每个请求就绪后等待 ≤ N−1 块」判定（wait_blocks 即该等待）。
        # 另外：每请求总块数 = 5 预填（16×4+余数）+ 15 decode = 20。
        for rec in recs:
            npre = sum(1 for b in rec["blocks"] if b["kind"] == 0)
            ndec = sum(1 for b in rec["blocks"] if b["kind"] == 1)
            check(npre == 5 and ndec == 15,
                  f"{rec['id']}: 块数 预填/ decode = {npre}/{ndec}（期望 5/15）")
        ttfts = [r["ttft_s"] for r in burst_rows if r["ttft_s"] is not None]
        check(len(ttfts) == 8, f"burst: 仅 {len(ttfts)}/8 个请求测得客户端 TTFT")
        if ttfts:
            st = sorted(ttfts)
            t0s = [rec.get("t0", 0.0) for rec in recs]
            burst_summary = {
                # 8 个值的中位数 = 中间两数均值（statistics.median；勿取 st[len//2] = 上中位）
                "ttft_s_min": st[0], "ttft_s_median": round(statistics.median(st), 3),
                "ttft_s_max": st[-1],
                "wait_blocks_sorted": waits,
                "arrival_spread_s": round(max(t0s) - min(t0s), 3) if t0s else None,
                "loadavg": burst_doc.get("loadavg"),
                "total_wall_s": round(max(r["elapsed_s"] for r in burst_rows), 3),
            }
        st = burst_doc["health_after"].get("prefix") or {}
        check(st.get("requests") == 8 and st.get("computed_new") == 8 and st.get("resumed") == 0,
              f"burst: stats requests/computed_new/resumed={st.get('requests')}/{st.get('computed_new')}/{st.get('resumed')}")

    # ---- eviction ----
    ev_doc = docs["eviction"]
    ev_rows = []
    ev_summary = {}
    if ev_doc is not None:
        recs = ev_doc["requests"]
        check(len(recs) == 3, f"eviction: 请求数 {len(recs)} != 3")
        by = {r["id"]: r for r in recs}
        for rec in recs:
            p = rec["prefix"] or {}
            blk = rec["blocks"]
            pre = [b for b in blk if b["kind"] == 0]
            dec = [b for b in blk if b["kind"] == 1]
            ev_rows.append({
                "id": rec["id"], "outcome": p.get("outcome"), "lookup": p.get("lookup"),
                "seeded": p.get("seeded_tokens"), "saved": p.get("saved_prefill_steps"),
                "checkpoint_id": p.get("checkpoint_id"),
                "prefill_tokens": sum(b["tokens"] for b in pre),
                "prefill_blocks": [b["tokens"] for b in pre], "decode_blocks": len(dec),
                "elapsed_s": rec["elapsed_s"],
            })
        ev1 = by.get("EV1-a0", {}).get("prefix") or {}
        ev2 = by.get("EV2-a1", {}).get("prefix") or {}
        ev3 = by.get("EV3-a2", {}).get("prefix") or {}
        check(ev1.get("outcome") == "computed_new" and ev1.get("seeded_tokens") == 0,
              f"EV1: 应 computed_new，实为 {ev1.get('outcome')}")
        prs = ev_doc.get("pressures") or [ev_doc["pressure"]]
        check(all(p.get("evaluated") is True and p.get("level") == 1 for p in prs),
              f"pressure: 各次注入 evaluated/level={[(p.get('evaluated'), p.get('level')) for p in prs]}（应全 true/1）")
        check(sum((p.get("level1_evicted") or 0) for p in prs) >= 2,
              f"pressure: 累计 level1_evicted={sum((p.get('level1_evicted') or 0) for p in prs)} < 2（L=64/128 两个检查点）")
        check((ev_doc.get("stats_after_pressure") or {}).get("checkpoints") == 0,
              f"pressure 后 checkpoints={(ev_doc.get('stats_after_pressure') or {}).get('checkpoints')} != 0")
        check(ev2.get("outcome") == "recomputed_after_eviction",
              f"EV2: 应 recomputed_after_eviction，实为 {ev2.get('outcome')}")
        check(ev2.get("lookup") in ("domain_miss", "no_match") and ev2.get("seeded_tokens") == 0,
              f"EV2: lookup/seeded 应 domain_miss|no_match / 0，实为 {ev2.get('lookup')}/{ev2.get('seeded_tokens')}")
        ev2_rec = by.get("EV2-a1")
        if ev2_rec is not None:
            pre = [b for b in ev2_rec["blocks"] if b["kind"] == 0]
            check(sum(b["tokens"] for b in pre) == ev2_rec["prompt_tokens"],
                  f"EV2: 预填应全量 {ev2_rec['prompt_tokens']}，实为 {sum(b['tokens'] for b in pre)}")
        check(ev3.get("outcome") == "resumed_from_checkpoint" and ev3.get("seeded_tokens") == 128,
              f"EV3: 应 resumed/seeded=128，实为 {ev3.get('outcome')}/{ev3.get('seeded_tokens')}")
        s3 = ev_doc["stats_after_ev3"] or {}
        check(s3.get("requests") == 3 and s3.get("computed_new") == 1 and s3.get("resumed") == 1
              and s3.get("recomputed_after_eviction") == 1,
              f"eviction stats: {s3}")
        check((s3.get("evictions") or 0) >= 1, f"eviction stats.evictions={s3.get('evictions')} < 1")
        check(s3.get("seeded_tokens_total") == 128,
              f"eviction stats.seeded_tokens_total={s3.get('seeded_tokens_total')} != 128")
        check(s3.get("registrations") == 4 and s3.get("checkpoints") == 2,
              f"eviction stats registrations/checkpoints={s3.get('registrations')}/{s3.get('checkpoints')} != 4/2")
        ev_summary = {"pressure": ev_doc["pressure"], "pressures": prs,
                      "stats_after_ev1": ev_doc["stats_after_ev1"],
                      "stats_after_pressure": ev_doc["stats_after_pressure"],
                      "stats_after_ev2": ev_doc["stats_after_ev2"],
                      "stats_after_ev3": ev_doc["stats_after_ev3"],
                      "pool_live_bytes_after_ev1": ev_doc.get("pool_live_bytes_after_ev1"),
                      "pool_live_bytes_end": ev_doc.get("pool_live_bytes_end")}

    # ---- 汇总 ----
    total = len(token_rows)
    matched = sum(1 for r in token_rows if r["match"])
    summary = {
        "errors": errors, "warnings": warnings,
        "token_match": {"matched": matched, "total": total},
        "token_rows": token_rows,
        "a_rows": a_rows, "b_rows": b_rows, "burst_rows": burst_rows, "eviction_rows": ev_rows,
        "burst_summary": burst_summary, "eviction_summary": ev_summary,
        "a_stats": (a_doc or {}).get("health_after", {}).get("prefix"),
        "b_stats": (b_doc or {}).get("health_after", {}).get("prefix"),
        "a_pool_live_bytes_end": (a_doc or {}).get("pool_live_bytes_end"),
        "b_pool_live_bytes_end": (b_doc or {}).get("pool_live_bytes_end"),
    }
    save(out, "summary.json", summary)

    # tables.md
    L = []
    L.append("# J06 agents load — 逐请求核对与命中统计（自动生成）\n")
    L.append(f"- 逐请求 token 与独立运行（前缀关闭）逐 id 一致：**{matched}/{total}**\n")
    L.append(f"- 断言失败：**{len(errors)}** 条\n")
    if errors:
        for e in errors[:50]:
            L.append(f"  - FAIL: {e}")
    L.append("\n## A 类（共享前缀多 Agent）\n")
    L.append("| 请求 | 轮次 | 域 | prompt tok | outcome | lookup | seeded | saved | ckpt_id | 预填块 | 预填 tok | decode 块 | 首块 wait | 耗时 s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in a_rows:
        L.append(f"| {r['id']} | {r['round']} | {r['domain']} | {r['prompt_tokens']} | {r['outcome']} | {r['lookup']} | {r['seeded']} | {r['saved']} | {r['checkpoint_id']} | {r['prefill_blocks']} | {r['prefill_tokens']} | {r['decode_blocks']} | {r['first_wait']} | {r['elapsed_s']} |")
    L.append("\n## B 类（完全不同前缀）\n")
    L.append("| 请求 | 轮次 | 域 | prompt tok | outcome | lookup | seeded | ckpt_id | 预填块 | 预填 tok | decode 块 | 耗时 s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in b_rows:
        L.append(f"| {r['id']} | {r['round']} | {r['domain']} | {r['prompt_tokens']} | {r['outcome']} | {r['lookup']} | {r['seeded']} | {r['checkpoint_id']} | {r['prefill_blocks']} | {r['prefill_tokens']} | {r['decode_blocks']} | {r['elapsed_s']} |")
    L.append("\n## burst（N=8 同时提交）\n")
    L.append("| 请求 | prompt tok | outcome | TTFT s | 首块 wait_blocks | 首块 tok | 块数 | 耗时 s |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in burst_rows:
        L.append(f"| {r['id']} | {r['prompt_tokens']} | {r['outcome']} | {r['ttft_s']} | {r['first_block_wait_blocks']} | {r['first_block_tokens']} | {r['blocks']} | {r['elapsed_s']} |")
    if burst_summary:
        L.append(f"\nburst TTFT：min {burst_summary['ttft_s_min']}s / median {burst_summary['ttft_s_median']}s / max {burst_summary['ttft_s_max']}s；first_block wait_blocks 排序 {burst_summary['wait_blocks_sorted']}；loadavg {burst_summary.get('loadavg')}\n")
    L.append("\n## 驱逐链\n")
    L.append("| 请求 | outcome | lookup | seeded | ckpt_id | 预填块 | 预填 tok | decode 块 | 耗时 s |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in ev_rows:
        L.append(f"| {r['id']} | {r['outcome']} | {r['lookup']} | {r['seeded']} | {r['checkpoint_id']} | {r['prefill_blocks']} | {r['prefill_tokens']} | {r['decode_blocks']} | {r['elapsed_s']} |")
    if ev_summary:
        L.append(f"\npressure: `{json.dumps(ev_summary['pressure'], ensure_ascii=False)}`\n")
    L.append("\n## 逐请求 token 核对\n")
    L.append("| 请求 | 轮次 | prompt key | prompt tok | gen tok | 一致 | 耗时 s |")
    L.append("|---|---|---|---|---|---|---|")
    for r in token_rows:
        L.append(f"| {r['id']} | {r['round']} | {r['prompt_key']} | {r['prompt_tokens']} | {r['gen_tokens']} | {'YES' if r['match'] else 'NO'} | {r['elapsed_s']} |")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"verify: token_match {matched}/{total}, errors={len(errors)}")
    for e in errors[:20]:
        print("  FAIL:", e)
    return 0 if not errors else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["reference", "a", "b", "burst", "eviction", "verify"])
    ap.add_argument("--a04", default=str(Path(__file__).resolve().parents[1] / ".runs/build-j06-clean/a04"))
    ap.add_argument("--spec", default=str(Path(__file__).resolve().parents[1] / ".runs/G01/qwen4-main.spec.json"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / ".runs/J06/load"))
    ap.add_argument("--port", type=int, default=18410)
    ap.add_argument("--print-prompts", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.print_prompts:
        for i in range(8):
            print(json.dumps(agent_body(i), ensure_ascii=False))
        for i in range(8):
            print(json.dumps(b_body(i), ensure_ascii=False))
        return 0
    fn = {"reference": phase_reference, "a": phase_a, "b": phase_b, "burst": phase_burst,
          "eviction": phase_eviction, "verify": phase_verify}[args.phase]
    return fn(args, out) or 0


if __name__ == "__main__":
    sys.exit(main())
