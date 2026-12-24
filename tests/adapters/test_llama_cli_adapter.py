"""C03 acceptance tests for the llama.cpp CLI adapter.

Card C03 (docs/engine/tasks/C.md) requires an ``adapters/`` module that wraps a
locally-installed llama.cpp CLI: it launches the process, generates, exits, and
captures errors, recording version + actual device + input fingerprint per run,
turning each failure mode into a distinct error type, never silently scoring a
failure as zero, and never leaving an orphan process.

These unit tests drive the adapter through a FAKE llama-cli (no real model) so
the logic is provable without loading the 35B weights. They cover:
  - command construction (sampling params from the B02 evidence, fixed flags)
  - streaming output parsing (banner/device/load lines skipped, tokens kept)
  - error classification (startup failure / non-zero exit / timeout, each a type)
  - input-fingerprint cross-check against the C01 manifest
  - monotonic per-token timestamps
  - process cleanup on every exit path (no orphan)
  - a real-subprocess contract test (trivial local program, NOT the model) to
    prove the real Popen+readline+wait loop drives and reaps a child.

The one real-model smoke run is exercised separately by ``adapters/smoke.py``
and its log; it is not a unit test.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adapters import llama_cli as A  # noqa: E402
from adapters.llama_cli import (  # noqa: E402
    AdapterDeps,
    LlamaCliAdapter,
    LlamaCliError,
    NonZeroExitError,
    SamplingParams,
    StartupError,
    TimeoutError_,
    build_generate_command,
    derive_device_used,
    load_case_by_id,
    parse_devices_from_version_output,
    parse_generation_line,
    parse_version,
    sha256_hex,
)


# ---------------------------------------------------------------------------
# 1. Pure parsing helpers (source-independent expected values).
# ---------------------------------------------------------------------------
class TestParseHelpers:
    def test_parse_version_takes_first_nonempty_line(self):
        out = "\nversion: 1.1.1 (build 12977, commit 1579b0254)\nbuilt with AppleClang\n"
        assert parse_version(out) == "version: 1.1.1 (build 12977, commit 1579b0254)"

    def test_parse_version_empty(self):
        assert parse_version("") == ""
        assert parse_version("\n\n") == ""

    def test_parse_devices_from_list_devices(self):
        out = (
            "Available devices:\n"
            "  BLAS: Accelerate (0 MiB, 0 MiB free)\n"
            "  MTL0: Apple M5 Max (110100 MiB, 110099 MiB free)\n"
        )
        assert parse_devices_from_version_output(out) == ["BLAS", "MTL0"]

    def test_parse_devices_empty(self):
        assert parse_devices_from_version_output("no devices here\n") == []

    def test_parse_generation_line_skips_banner_and_keeps_text(self):
        # llama-cli chrome is skipped.
        assert parse_generation_line("build      : b12977-1579b0254\n") is None
        assert parse_generation_line("model      : /x/y.gguf\n") is None
        assert parse_generation_line("ftype      : Q4_K - Medium\n") is None
        assert parse_generation_line("available commands:\n") is None
        assert parse_generation_line("  /exit or Ctrl+C     stop or exit\n") is None
        assert parse_generation_line("[ Prompt: 14.8 t/s | Generation: 11.6 t/s ]\n") is None
        assert parse_generation_line("> The capital of France is\n") is None
        assert parse_generation_line("Exiting...\n") is None
        assert parse_generation_line("\n") is None
        # The ASCII-art banner (block glyphs) is skipped.
        assert parse_generation_line("██ ██  ▄████ ████▄ ████▄\n") is None
        # Generated text is kept.
        assert parse_generation_line("The capital is Paris\n") == "The capital is Paris"
        assert parse_generation_line(" Paris\n") == " Paris"

    def test_parse_generation_line_none_input(self):
        assert parse_generation_line(None) is None

    def test_sha256_hex_matches_hashlib(self):
        import hashlib
        assert sha256_hex("abc".encode("utf-8")) == hashlib.sha256(b"abc").hexdigest()


# ---------------------------------------------------------------------------
# 2. Command construction: sampling from B02 evidence + fixed determinism flags.
# ---------------------------------------------------------------------------
class TestCommandConstruction:
    def test_sampling_defaults_from_b02_evidence(self):
        s = SamplingParams()
        assert s.temp == 1.0
        assert s.top_k == 20
        assert s.top_p == 0.95

    def test_command_contains_sampling_and_model(self):
        cmd = build_generate_command(
            "/opt/llama-cli", "/models/m.gguf", "hi", SamplingParams(),
            n_predict=8, device=None, mtp=None,
        )
        assert cmd[0] == "/opt/llama-cli"
        assert "-m" in cmd and "/models/m.gguf" in cmd
        assert "-p" in cmd and "hi" in cmd
        assert "-n" in cmd and "8" in cmd
        # sampling present and fixed
        assert "--temp" in cmd and "1.0" in cmd
        assert "--top-k" in cmd and "20" in cmd
        assert "--top-p" in cmd and "0.95" in cmd

    def test_command_is_non_interactive_and_deterministic(self):
        cmd = build_generate_command(
            "llama-cli", "m.gguf", "x", SamplingParams(), n_predict=4,
        )
        joined = " ".join(cmd)
        for flag in ("-st", "-co", "off", "--no-display-prompt", "-ngl", "0",
                     "-fa", "off", "--simple-io"):
            assert flag in joined, f"missing determinism/non-interactive flag: {flag}"
        assert "-s" in cmd  # fixed seed -> reproducible

    def test_command_includes_device_and_mtp_when_given(self):
        cmd = build_generate_command(
            "llama-cli", "m.gguf", "x", SamplingParams(), n_predict=4,
            device="BLAS", mtp="/models/mtp.gguf",
        )
        joined = " ".join(cmd)
        assert "--device BLAS" in joined
        assert "--spec-type draft-mtp" in joined
        assert "-md /models/mtp.gguf" in joined

    def test_command_omits_device_and_mtp_when_none(self):
        cmd = build_generate_command(
            "llama-cli", "m.gguf", "x", SamplingParams(), n_predict=4,
            device=None, mtp=None,
        )
        joined = " ".join(cmd)
        assert "--device" not in joined
        assert "--spec-type" not in joined


# ---------------------------------------------------------------------------
# 2b. Actual compute device derived from the flags (not guessed).
# ---------------------------------------------------------------------------
class TestDeviceUsed:
    def test_ngl0_fa_off_is_cpu(self):
        # The flags the adapter actually passes: no GPU offload.
        cmd = build_generate_command(
            "llama-cli", "m.gguf", "x", SamplingParams(), n_predict=4,
            device=None, mtp=None,
        )
        assert derive_device_used(cmd) == "CPU(BLAS)"

    def test_ngl0_is_cpu_even_with_metal_available(self):
        # Even though --list-devices shows MTL0, with -ngl 0 compute is CPU.
        cmd = ["llama-cli", "-m", "m", "-ngl", "0", "-fa", "off"]
        assert derive_device_used(cmd) == "CPU(BLAS)"

    def test_ngl_positive_is_metal(self):
        cmd = ["llama-cli", "-m", "m", "-ngl", "99"]
        assert derive_device_used(cmd) == "Metal(GPU)"


# ---------------------------------------------------------------------------
# 3. Main path: fake-ok generation -> tokens, timestamps, version, device.
# ---------------------------------------------------------------------------
class TestGenerateHappyPath:
    def test_generate_returns_tokens_and_monotonic_timestamps(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        res = adapter.generate("hello world", n_predict=8, timeout_s=30)
        assert res.returncode == 0
        assert res.n_tokens == 8
        assert res.tokens == [f"tok{i}" for i in range(8)]
        # timestamps: one per token, strictly non-decreasing (monotonic clock)
        assert len(res.timestamps) == 8
        assert all(b >= a for a, b in zip(res.timestamps, res.timestamps[1:]))
        assert res.text == "".join(res.tokens)

    def test_generate_records_version(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        res = adapter.generate("hi", n_predict=4, timeout_s=30)
        assert res.version.startswith("version: 1.1.1")

    def test_generate_records_device_from_list_devices(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=True)
        res = adapter.generate("hi", n_predict=4, timeout_s=30)
        assert "BLAS" in res.device and "MTL0" in res.device

    def test_generate_records_input_fingerprint(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        prompt = "指纹核对样例"
        res = adapter.generate(prompt, n_predict=4, timeout_s=30)
        assert res.input_fingerprint == sha256_hex(prompt.encode("utf-8"))
        assert res.prompt_sha256 == res.input_fingerprint

    def test_generate_records_sampling(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        s = SamplingParams(temp=0.7, top_k=10, top_p=0.8, seed=5)
        res = adapter.generate("hi", n_predict=4, sampling=s, timeout_s=30)
        assert res.sampling == {"temp": 0.7, "top_k": 10, "top_p": 0.8, "seed": 5}

    def test_n_predict_caps_token_count(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        res = adapter.generate("hi", n_predict=3, timeout_s=30)
        # adapter passes -n to the fake; the fake emits min(n_predict,16) tokens
        assert res.n_tokens == 3


# ---------------------------------------------------------------------------
# 4. Error classification: startup / non-zero exit / timeout, each a type.
# ---------------------------------------------------------------------------
class TestErrorClassification:
    def test_startup_failure_raises_startup_error(self, tmp_path):
        # A missing binary: which() returns None -> StartupError before any
        # subprocess is spawned. (This is the real startup-failure path; a fake
        # script that exits non-zero is modelled instead as a NonZeroExitError.)
        deps = AdapterDeps(which=lambda name: None)
        adapter = LlamaCliAdapter(cli="definitely-not-on-path",
                                  model=str(tmp_path / "m.gguf"), deps=deps,
                                  list_devices=False)
        with pytest.raises(StartupError):
            adapter.generate("hi", n_predict=4, timeout_s=30)

    def test_missing_binary_raises_startup_error(self, tmp_path):
        deps = AdapterDeps(which=lambda name: None)  # not found
        adapter = LlamaCliAdapter(cli="definitely-not-on-path", model=str(tmp_path / "m.gguf"),
                                  deps=deps, list_devices=False)
        with pytest.raises(StartupError):
            adapter.generate("hi", n_predict=4, timeout_s=30)

    def test_missing_model_raises_startup_error(self, deps_factory):
        deps, cli_name, _ = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model="/no/such/model.gguf",
                                  deps=deps, list_devices=False)
        with pytest.raises(StartupError):
            adapter.generate("hi", n_predict=4, timeout_s=30)

    def test_nonzero_exit_raises_nonzero_error_with_returncode(self, deps_factory):
        deps, cli_name, model_path = deps_factory("nonzero")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        with pytest.raises(NonZeroExitError) as ei:
            adapter.generate("hi", n_predict=4, timeout_s=30)
        assert ei.value.returncode == 3
        assert ei.value.command is not None

    def test_timeout_raises_timeout_error_and_kills_process(self, deps_factory, monkeypatch):
        deps, cli_name, model_path = deps_factory("noexit")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        procs = []
        real_popen = deps.popen
        def _spy_popen(*a, **k):
            p = real_popen(*a, **k)
            procs.append(p)
            return p
        monkeypatch.setattr(deps, "popen", _spy_popen)
        with pytest.raises(TimeoutError_):
            adapter.generate("hi", n_predict=4, timeout_s=1.0)
        # the noexit fake sleeps 30s; the adapter must have killed it and it must
        # be reaped (poll() returns a code -> not an orphan).
        assert procs, "no subprocess was started"
        p = procs[0]
        # give wait() a moment; the adapter already called wait() in _kill
        assert p.poll() is not None, "child still running after timeout (orphan risk)"

    def test_all_error_types_share_base(self):
        for exc in (StartupError, NonZeroExitError, TimeoutError_):
            assert issubclass(exc, LlamaCliError)
        assert issubclass(LlamaCliError, RuntimeError)


# ---------------------------------------------------------------------------
# 5. Fingerprint cross-check: mismatch fails, never silently passes.
# ---------------------------------------------------------------------------
class TestFingerprintCheck:
    def test_fingerprint_mismatch_raises_before_generation(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        with pytest.raises(LlamaCliError) as ei:
            adapter.generate("real prompt", n_predict=4, timeout_s=30,
                             verify_fingerprint="deadbeef" * 8)
        assert "fingerprint mismatch" in str(ei.value)

    def test_fingerprint_match_passes(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        prompt = "real prompt"
        fp = sha256_hex(prompt.encode("utf-8"))
        res = adapter.generate(prompt, n_predict=4, timeout_s=30,
                               verify_fingerprint=fp)
        assert res.input_fingerprint == fp

    def test_empty_prompt_rejected(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        with pytest.raises(LlamaCliError):
            adapter.generate("", n_predict=4, timeout_s=30)


# ---------------------------------------------------------------------------
# 6. C01 integration: load a real committed case and check its fingerprint.
# ---------------------------------------------------------------------------
class TestC01CaseLoading:
    def test_load_known_case_text_and_fingerprint(self):
        text, entry = load_case_by_id("C01-zh_short-short-04")
        assert isinstance(text, str) and text
        assert entry.get("case_id") == "C01-zh_short-short-04"
        # the manifest content fingerprint must equal SHA-256 of the loaded text
        assert entry.get("fingerprint_content") == sha256_hex(text.encode("utf-8"))

    def test_unknown_case_raises(self):
        with pytest.raises(LlamaCliError):
            load_case_by_id("no-such-case-xyz")

    def test_generate_from_real_case_fingerprint_matches(self, deps_factory):
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        text, entry = load_case_by_id("C01-zh_short-short-04")
        manifest_fp = entry["fingerprint_content"]
        res = adapter.generate(text, n_predict=4, timeout_s=30,
                               verify_fingerprint=manifest_fp)
        assert res.input_fingerprint == manifest_fp


# ---------------------------------------------------------------------------
# 7. Real-subprocess contract: prove the real Popen+readline+wait loop drives
#    and reaps a child (NOT the model -- a trivial local program).
# ---------------------------------------------------------------------------
class TestRealSubprocessContract:
    def test_real_popen_drives_and_reaps_child(self, tmp_path):
        # A trivial child that prints a few lines and exits 0. This exercises
        # the adapter's REAL subprocess path (real Popen, iter(stdout.readline),
        # communicate/wait) without loading the 35B model.
        # A faithful mini llama-cli: it answers --version / --list-devices like
        # the real tool (instant, exit 0) and otherwise streams a banner + a few
        # generated lines. This exercises the adapter's REAL subprocess path
        # (real Popen, background readline thread, communicate/wait, kill/reap)
        # without loading the 35B model.
        script = tmp_path / "real-child.py"
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "if '--version' in args:\n"
            "    sys.stdout.write('version: 1.1.1 (build 12977, commit 1579b0254)\\n')\n"
            "    sys.exit(0)\n"
            "if '--list-devices' in args:\n"
            "    sys.stdout.write('Available devices:\\n')\n"
            "    sys.stdout.write('  BLAS: Accelerate\\n')\n"
            "    sys.exit(0)\n"
            "sys.stdout.write('Loading model...\\n\\n')\n"
            "sys.stdout.write('build: b12977-1579b0254\\n')\n"
            "sys.stdout.write('> anything\\n')\n"
            "for i in range(3):\n"
            "    sys.stdout.write('tok%d\\n' % i)\n"
            "sys.stdout.write('Exiting...\\n')\n"
            "sys.stdout.flush()\n"
            "sys.exit(0)\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUFfake")
        # Real deps (actual subprocess + real clock + real which).
        deps = AdapterDeps()
        adapter = LlamaCliAdapter(cli=str(script), model=str(model), deps=deps,
                                  list_devices=False)
        res = adapter.generate("anything", n_predict=3, timeout_s=30)
        assert res.returncode == 0
        assert res.tokens == ["tok0", "tok1", "tok2"]
        assert res.n_tokens == 3
        assert res.version.startswith("version: 1.1.1")


# ---------------------------------------------------------------------------
# 8. Process-cleanup guarantee: no orphan left on ANY exit path.
# ---------------------------------------------------------------------------
class TestProcessCleanup:
    def test_no_orphan_on_nonzero_exit(self, deps_factory, monkeypatch):
        deps, cli_name, model_path = deps_factory("nonzero")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        procs = []
        real = deps.popen
        monkeypatch.setattr(deps, "popen",
                            lambda *a, **k: procs.append(real(*a, **k)) or procs[-1])
        with pytest.raises(NonZeroExitError):
            adapter.generate("hi", n_predict=4, timeout_s=30)
        assert procs and procs[0].poll() is not None

    def test_no_orphan_on_timeout(self, deps_factory, monkeypatch):
        deps, cli_name, model_path = deps_factory("noexit")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        procs = []
        real = deps.popen
        monkeypatch.setattr(deps, "popen",
                            lambda *a, **k: procs.append(real(*a, **k)) or procs[-1])
        with pytest.raises(TimeoutError_):
            adapter.generate("hi", n_predict=4, timeout_s=1.0)
        assert procs and procs[0].poll() is not None


# ---------------------------------------------------------------------------
# 9. Module hygiene: standard library only, no network/inference imports.
# ---------------------------------------------------------------------------
class TestModuleHygiene:
    def test_llama_cli_is_pure_stdlib(self):
        src = (_REPO_ROOT / "adapters" / "llama_cli.py").read_text(encoding="utf-8")
        for forbidden in ("import requests", "import urllib", "import http",
                          "import socket", "import torch", "import numpy",
                          "import transformers"):
            assert forbidden not in src, f"llama_cli.py imports forbidden: {forbidden}"

    def test_smoke_has_no_network_or_install_calls(self):
        src = (_REPO_ROOT / "adapters" / "smoke.py").read_text(encoding="utf-8")
        for forbidden in ("pip install", "conda install", "urllib.request",
                          "requests.get", "http.client"):
            assert forbidden not in src, f"smoke.py references forbidden: {forbidden}"


# ---------------------------------------------------------------------------
# 10. Review 0bb48b2d regressions.
# ---------------------------------------------------------------------------
class TestStderrDrain:
    """N1: the stderr pipe must be drained for the whole run, else a >64KB
    stderr volume stalls the child and trips a FALSE timeout."""

    def test_large_stderr_does_not_stall(self, deps_factory):
        # The bigstderr fake emits ~160KB to stderr + 2 stdout tokens, then
        # exits 0. Without a stderr-drain thread the child would block once the
        # 64KB pipe buffer filled; the adapter must instead finish cleanly and
        # record the tokens (NOT a false TimeoutError_).
        import time
        deps, cli_name, model_path = deps_factory("bigstderr")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        t0 = time.monotonic()
        res = adapter.generate("hi", n_predict=4, timeout_s=30)
        dt = time.monotonic() - t0
        assert res.returncode == 0
        # Both stdout lines arrive in one write; the adapter keeps them verbatim
        # as a single token, so assert on content rather than an exact count.
        assert "alpha" in res.text and "beta" in res.text, f"got {res.text!r}"
        # It must NOT have hit the timeout; a stalled child would take >=timeout_s.
        assert dt < 25, f"took {dt:.1f}s -- looks like a stderr-stall false timeout"


class TestVersionDeviceUnavailable:
    """N4: version/device collection failure is an explicit marker, not a
    silent empty string."""

    def test_version_unavailable_when_binary_missing(self, tmp_path):
        # which() resolves, but --version returns nothing parseable -> unavailable.
        deps = AdapterDeps(which=lambda name: str(tmp_path / "fake"))
        adapter = LlamaCliAdapter(cli="llama-cli", model=str(tmp_path / "m.gguf"),
                                  deps=deps, list_devices=False)
        # _capture_version with a present-but-empty version path: simulate by
        # pointing at a script that prints nothing for --version.
        fake = tmp_path / "fake"
        fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake.chmod(0o755)
        deps = AdapterDeps(which=lambda name: str(fake))
        adapter = LlamaCliAdapter(cli="llama-cli", model=str(tmp_path / "m.gguf"),
                                  deps=deps, list_devices=False)
        assert adapter.version() == "unavailable"

    def test_device_unavailable_when_list_devices_empty(self, tmp_path):
        fake = tmp_path / "fake"
        # --list-devices prints no device lines -> empty -> UNAVAILABLE marker.
        fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake.chmod(0o755)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUFfake")
        deps = AdapterDeps(which=lambda name: str(fake))
        adapter = LlamaCliAdapter(cli="llama-cli", model=str(model), deps=deps,
                                  list_devices=False)
        res = adapter.generate("hi", n_predict=4, timeout_s=30)
        assert res.device == "unavailable", f"got {res.device!r}"
        assert res.device != ""

    def test_device_unavailable_not_passed_to_argv(self, deps_factory, monkeypatch):
        # When device collection is unavailable, --device must NOT be passed.
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        captured = {}
        real_popen = deps.popen
        def _spy_popen(cmd, *a, **k):
            captured["cmd"] = list(cmd)
            return real_popen(cmd, *a, **k)
        monkeypatch.setattr(deps, "popen", _spy_popen)
        # Force device detection to return UNAVAILABLE by emptying the parser.
        monkeypatch.setattr(
            "adapters.llama_cli.parse_devices_from_version_output",
            lambda stdout: [],
        )
        adapter.generate("hi", n_predict=4, timeout_s=30)
        assert "--device" not in captured["cmd"], (
            f"UNAVAILABLE leaked into argv: {captured['cmd']}")


# ---------------------------------------------------------------------------
# 11. C05 defect: truly invalid UTF-8 byte in stdout (真因版).
# ---------------------------------------------------------------------------
class TestInvalidUtf8Byte:
    """C05 (真因): llama-cli can emit a TRULY INVALID UTF-8 byte sequence
    (a bare continuation byte with no lead, from a mangled CJK token under
    temp=1.0 sampling). A strict decoder raises UnicodeDecodeError and fails
    the run; errors="replace" must yield U+FFFD and let generation complete.
    Reproduction (commit 1877a8a follow-up) pinned this at byte 1413 of a real
    64-token run on C01-prefix_tail-long-01: bytes e9 83 bd (要) with the lead
    e9 dropped -> 83 bd, where 0x83 is a continuation byte (0x80-0xBF) with no
    lead. That is genuinely illegal UTF-8, NOT a chunk-boundary split."""

    def test_invalid_byte_does_not_raise_and_is_replaced(self, deps_factory):
        # The invalidbyte fake writes 通 + b'\x83\xbd' (illegal) + 定.
        deps, cli_name, model_path = deps_factory("invalidbyte")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        # Must NOT raise UnicodeDecodeError; the run completes.
        res = adapter.generate("hi", n_predict=4, timeout_s=30)
        assert res.returncode == 0
        # The valid neighbours survive; the illegal byte became U+FFFD.
        assert "通" in res.text and "定" in res.text, f"got {res.text!r}"
        assert "�" in res.text, f"expected a replacement marker, got {res.text!r}"
        # The substitution is OBSERVABLE, not silent: the counter recorded it.
        assert adapter.utf8_replacements >= 1, (
            f"expected >=1 U+FFFD counted, got {adapter.utf8_replacements}")

    def test_clean_run_counts_zero_replacements(self, deps_factory):
        # A clean UTF-8 run must record zero substitutions (counter is not sticky
        # and not spuriously non-zero).
        deps, cli_name, model_path = deps_factory("ok")
        adapter = LlamaCliAdapter(cli=cli_name, model=model_path, deps=deps,
                                  list_devices=False)
        adapter.generate("hi", n_predict=4, timeout_s=30)
        assert adapter.utf8_replacements == 0, (
            f"clean run should count 0, got {adapter.utf8_replacements}")



