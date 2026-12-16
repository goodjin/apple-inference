#!/usr/bin/env python3
"""Real-model smoke run for the llama.cpp adapter (card C03).

This is the ONE authorised real-model smoke run for the card. It deliberately
runs **two short cases, 8-16 tokens each** -- not a benchmark, not a timing
ranking -- to prove the adapter drives a real llama-cli generation end to end
and records, for each run, everything the card requires:

  - engine version args (``llama-cli --version`` output)
  - actual device used this run (from ``--list-devices``)
  - input fingerprint (SHA-256 of the prompt bytes, cross-checked against the
    C01 manifest fingerprint; a mismatch fails the run, never silently passes)
  - per-token monotonic timestamps (adapter-observation times; see adapter doc)
  - the reconstructed generation text + the exact argv used

It also honestly records the ambient load during the run -- the user's Android
emulator is running at ~370% CPU -- by sampling top CPU once per run and once
between the two runs, so the report can attribute generation latency to that
load instead of claiming a quiet machine. It makes NO performance claim.

Usage (offline; no network; writes only under --run-dir)::

    TMPDIR="$PWD/.runs/C03-llama" PYTHONDONTWRITEBYTECODE=1 \
      python3 -m adapters.smoke \
        --cases C01-zh_short-short-04,C01-code-short-02 \
        --run-dir .runs/C03-llama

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

from adapters.llama_cli import (  # noqa: E402
    DEFAULT_MODEL,
    UNAVAILABLE,
    LlamaCliAdapter,
    LlamaCliError,
    SamplingParams,
    load_case_by_id,
    sha256_hex,
)

DEFAULT_CASES = ["C01-zh_short-short-04", "C01-code-short-02"]
EXPECTED_VERSION_PREFIX = "version: 1.1.1"


def _parse_args(argv):
    p = argparse.ArgumentParser(description="C03 llama.cpp adapter smoke run")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES),
                   help="comma-separated C01 case ids (default: two short cases)")
    p.add_argument("--run-dir", default=str(_REPO_ROOT / ".runs" / "C03-llama"),
                   help="directory for the smoke log + result JSON")
    p.add_argument("--model", default=DEFAULT_MODEL, help="GGUF (of-00001) path")
    p.add_argument("--cli", default=os.environ.get("C03_LLAMA_CLI", "llama-cli"))
    p.add_argument("--n-max", type=int, default=16,
                   help="max tokens to request per case (cap; 8-16)")
    p.add_argument("--timeout", type=float, default=600.0,
                   help="per-generation timeout seconds")
    return p.parse_args(argv)


def _top_cpu_percent():
    """Best-effort single-sample top CPU% across all processes (no new deps).

    Uses ``ps -Ao pcpu`` (a one-shot sample), so it captures whatever competing
    load is present at that instant -- the Android emulator shows up here. It is
    an honest ambient-load sample, not a per-process continuous measurement."""
    try:
        out = subprocess.run(["ps", "-Ao", "pcpu"], capture_output=True, text=True,
                             timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    vals = []
    for ln in out.splitlines()[1:]:
        ln = ln.strip()
        if not ln:
            continue
        try:
            vals.append(float(ln))
        except ValueError:
            continue
    return round(sum(vals), 1) if vals else None


def _write_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(text)


def main(argv=None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "smoke.log"
    result_path = run_dir / "smoke_result.json"

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    _write_log(log_path, f"=== C03 adapter smoke run @ {time.strftime('%Y-%m-%dT%H:%M:%S%z')} ===\n")

    adapter = LlamaCliAdapter(cli=args.cli, model=args.model)
    sampling = SamplingParams()  # B02 general.sampling: temp1.0/top_k20/top_p0.95

    results = []
    overall_ok = True
    for case_id in cases:
        # Ambient load sample immediately before this generation.
        cpu_before = _top_cpu_percent()
        _write_log(log_path, f"[{case_id}] ambient top-cpu% before run: {cpu_before}\n")
        try:
            text, entry = load_case_by_id(case_id)
        except LlamaCliError as exc:
            overall_ok = False
            _write_log(log_path, f"[{case_id}] LOAD CASE FAILED: {exc}\n")
            results.append({"case_id": case_id, "ok": False, "stage": "load_case",
                            "error": str(exc)})
            continue

        manifest_fp = entry.get("fingerprint_content", "")
        actual_fp = sha256_hex(text.encode("utf-8"))
        fp_ok = (manifest_fp == actual_fp)
        _write_log(log_path, f"[{case_id}] manifest_fp={manifest_fp}\n"
                             f"[{case_id}] actual_fp  ={actual_fp}\n"
                             f"[{case_id}] fingerprint match={fp_ok}\n")
        if not fp_ok:
            overall_ok = False
            _write_log(log_path, f"[{case_id}] FINGERPRINT MISMATCH -- refusing to generate\n")
            results.append({"case_id": case_id, "ok": False, "stage": "fingerprint",
                            "manifest_fp": manifest_fp, "actual_fp": actual_fp})
            continue

        t0 = time.monotonic()
        try:
            res = adapter.generate(
                text, n_predict=args.n_max, sampling=sampling,
                timeout_s=args.timeout, verify_fingerprint=manifest_fp,
            )
        except LlamaCliError as exc:
            overall_ok = False
            _write_log(log_path,
                       f"[{case_id}] GENERATION FAILED ({type(exc).__name__}): {exc}\n")
            results.append({"case_id": case_id, "ok": False, "stage": "generate",
                            "error_type": type(exc).__name__, "error": str(exc)})
            continue
        dt = round(time.monotonic() - t0, 3)

        cpu_after = _top_cpu_percent()
        version_ok = res.version.startswith(EXPECTED_VERSION_PREFIX)
        record = {
            "case_id": case_id,
            "ok": True,
            "version": res.version,
            "version_ok": version_ok,
            "version_unavailable": res.version == UNAVAILABLE,
            "device": res.device,
            "device_unavailable": res.device == UNAVAILABLE,
            "device_used": res.device_used,
            "n_tokens": res.n_tokens,
            "n_predict": res.n_predict,
            "wall_seconds": dt,
            "ambient_top_cpu_pct_before": cpu_before,
            "ambient_top_cpu_pct_after": cpu_after,
            "input_fingerprint": res.input_fingerprint,
            "manifest_fingerprint": manifest_fp,
            "timestamps_monotonic": all(
                b >= a for a, b in zip(res.timestamps, res.timestamps[1:])
            ),
            "first_timestamp": res.timestamps[0] if res.timestamps else None,
            "last_timestamp": res.timestamps[-1] if res.timestamps else None,
            "text": res.text,
        }
        results.append(record)
        _write_log(log_path,
                   f"[{case_id}] version={res.version}\n"
                   f"[{case_id}] device={res.device}\n"
                   f"[{case_id}] n_tokens={res.n_tokens} wall={dt}s "
                   f"cpu_before={cpu_before} cpu_after={cpu_after}\n"
                   f"[{case_id}] text={res.text!r}\n")

    # Between-runs / final ambient sample for the report.
    final_cpu = _top_cpu_percent()
    summary = {
        "card": "C03",
        "engine": "llama.cpp",
        "cli": args.cli,
        "model": args.model,
        "model_is_sharded_3": True,
        "n_cases": len(cases),
        "n_max_tokens_per_case": args.n_max,
        "ambient_top_cpu_pct_final": final_cpu,
        "results": results,
        "overall_ok": overall_ok,
        "note": ("not a benchmark; 2 short cases, 8-16 tokens, no timing "
                 "ranking; ambient Android-emulator load sampled, not quiet"),
    }
    result_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    _write_log(log_path, f"=== overall_ok={overall_ok} final_top_cpu={final_cpu} ===\n")
    _write_log(log_path, f"result JSON: {result_path}\n")
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
