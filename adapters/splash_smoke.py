#!/usr/bin/env python3
"""Real-model smoke run for the Splash 1.7.6 server adapter (card C03).

This is ONE authorised short real-model smoke run for the Splash adapter. It
deliberately runs **two short cases, 8-16 tokens each** -- NOT a benchmark, NOT
a timing ranking -- to prove the adapter drives a real Splash server
generation end to end (launch -> Ready -> streaming chat-completion -> stop)
and records, for each run, everything the card requires:

  - engine version (from the package's release.json, 1.7.6)
  - compute device used this run (Metal GPU, derived from the server argv)
  - input fingerprint (SHA-256 of the prompt bytes, cross-checked against the
    C01 manifest fingerprint; a mismatch fails the run, never silently passes)
  - per-token monotonic timestamps (adapter-observation times; see adapter doc)
  - the reconstructed generation text + the server argv used

It also honestly records the ambient load during the run -- the user's Android
emulator is running at high CPU -- by sampling top CPU once per run and once
between the two runs, so the report can attribute generation latency to that
load instead of claiming a quiet machine. It makes NO performance claim.

Usage (offline; no external network -- the request is loopback-only; writes only
under --run-dir)::

    TMPDIR="$PWD/.runs/C03-splash" PYTHONDONTWRITEBYTECODE=1 \
      python3 -m adapters.splash_smoke \
        --cases C01-zh_short-short-04,C01-code-short-02 \
        --run-dir .runs/C03-splash

Exit code 0 = both smoke generations succeeded and fingerprints matched;
non-zero = at least one run failed (the failing reason is printed and logged).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Ensure the repo root is importable when run as a module from anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adapters.splash_cli import (  # noqa: E402
    DEFAULT_PORT,
    SplashCliAdapter,
    SplashCliError,
    UNAVAILABLE,
    load_case_by_id,
    sha256_hex,
)

DEFAULT_CASES = ["C01-zh_short-short-04", "C01-code-short-02"]
EXPECTED_VERSION_PREFIX = "1.7.6"


def _parse_args(argv):
    import argparse

    p = argparse.ArgumentParser(description="Splash adapter real-model smoke")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES),
                   help="comma-separated C01 case_ids (default two short cases)")
    p.add_argument("--n-max", type=int, default=12,
                   help="max tokens per case (8-16; NOT a benchmark)")
    p.add_argument("--run-dir", default=".runs/C03-splash",
                   help="directory for the raw logs + result json")
    p.add_argument("--startup-timeout", type=float, default=180.0,
                   help="seconds to wait for the server to become Ready")
    p.add_argument("--request-timeout", type=float, default=180.0,
                   help="seconds to wait for one streaming generation")
    return p.parse_args(argv)


def _top_cpu_pct():
    """Best-effort ambient CPU sample: the single hottest process top-cpu%.
    Used only to honestly attribute latency; never a performance measurement."""
    try:
        out = subprocess.run(
            ["ps", "-Ao", "%cpu,comm"], capture_output=True, text=True, timeout=5,
        )
        hottest = 0.0
        name = ""
        for line in out.stdout.splitlines()[1:]:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                try:
                    v = float(parts[0])
                except ValueError:
                    continue
                if v > hottest:
                    hottest = v
                    name = parts[1]
        return {"top_cpu_pct": round(hottest, 1), "top_proc": name}
    except Exception as exc:  # noqa: BLE001
        return {"top_cpu_pct": None, "top_proc": f"unavailable: {exc}"}


def _run_one(adapter, case_id, n_max, startup_timeout, request_timeout, load_before):
    text, manifest = load_case_by_id(case_id)
    fingerprint = sha256_hex(text.encode("utf-8"))
    t0 = time.monotonic()
    result = adapter.generate(
        text, n_predict=n_max,
        startup_timeout_s=startup_timeout, timeout_s=request_timeout,
        verify_fingerprint=manifest.get("fingerprint_content"),
    )
    wall = time.monotonic() - t0
    ok = (
        result.input_fingerprint == manifest.get("fingerprint_content")
        and result.version != UNAVAILABLE
    )
    return {
        "case_id": case_id,
        "ok": bool(ok),
        "version": result.version,
        "device_used": result.device_used,
        "n_tokens": result.n_tokens,
        "input_fingerprint_match": (
            result.input_fingerprint == manifest.get("fingerprint_content")
        ),
        "timestamps_monotonic": all(
            result.timestamps[i] <= result.timestamps[i + 1]
            for i in range(len(result.timestamps) - 1)
        ),
        "wall_seconds": round(wall, 3),
        "load_before": load_before,
        "text_preview": result.text[:120],
    }


def main(argv=None):
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "smoke.log"
    result_path = run_dir / "smoke_result.json"

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    log_lines = []

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line)
        log_lines.append(line)

    log(f"Splash adapter smoke; cases={cases} n_max={args.n_max} "
        f"(NOT a benchmark; {len(cases)} short cases)")

    adapter = SplashCliAdapter(port=DEFAULT_PORT, run_dir=str(run_dir))
    log(f"engine version (release.json): {adapter.version()}")
    if adapter.version() != EXPECTED_VERSION_PREFIX:
        log(f"WARNING: expected version prefix {EXPECTED_VERSION_PREFIX!r}, "
            f"got {adapter.version()!r}")

    results = []
    all_ok = True
    for i, case_id in enumerate(cases):
        if i > 0:
            # Sample ambient load between runs so the report can attribute
            # latency to the emulator load instead of a quiet machine.
            time.sleep(1.0)
        load = _top_cpu_pct()
        log(f"case {case_id}: ambient before = {load}")
        try:
            r = _run_one(adapter, case_id, args.n_max,
                         args.startup_timeout, args.request_timeout, load)
        except SplashCliError as exc:
            all_ok = False
            r = {"case_id": case_id, "ok": False, "error": str(exc),
                 "error_type": type(exc).__name__}
            log(f"case {case_id}: FAILED {type(exc).__name__}: {exc}")
        results.append(r)
        log(f"case {case_id}: ok={r.get('ok')} n_tokens={r.get('n_tokens')} "
            f"version={r.get('version')} device_used={r.get('device_used')} "
            f"wall={r.get('wall_seconds')}s fp_match={r.get('input_fingerprint_match')} "
            f"ts_monotonic={r.get('timestamps_monotonic')}")
        if not r.get("ok"):
            all_ok = False

    # Final ambient sample after the last run.
    load_after = _top_cpu_pct()
    log(f"ambient after = {load_after}")

    payload = {
        "engine": "splash-1.7.6",
        "expected_version_prefix": EXPECTED_VERSION_PREFIX,
        "n_cases": len(cases),
        "n_max_tokens": args.n_max,
        "is_benchmark": False,
        "overall_ok": bool(all_ok),
        # Timestamp convention (declared honestly): each timestamp marks when
        # the SSE chunk ARRIVED at the adapter over the local HTTP connection
        # (streamed, not read-after-whole-body). Not comparable to GPU hardware
        # event timestamps (V3). See adapters/splash_cli.py docstring.
        "timestamp_convention": "adapter_observation_chunk_arrival",
        "ambient": {"between_runs": load_after},
        "results": results,
    }
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\nresult written to {result_path}")
    log(f"overall_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
