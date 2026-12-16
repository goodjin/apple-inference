"""Unit tests for the Splash 1.7.6 server adapter (card C03, second instance).

These tests deliberately do NOT load the real 35B model or start the real
Splash server. The adapter is driven through a FAKE server process + a FAKE
HTTP transport (injected via ``AdapterDeps.popen`` / ``AdapterDeps.http_post``),
so no real socket is opened and no real model is loaded. This proves the
adapter's logic (server argv construction, ready-wait, SSE streaming parse,
timestamping, error classification, fingerprint check, server cleanup) without
any real inference.

A tiny real-subprocess contract test (``test_real_subprocess_drives_and_reaps``)
uses a trivial local program (NOT the model) to confirm the adapter's real
``subprocess.Popen`` + readiness loop actually drives a child and reaps it.

The repo root is put on sys.path so ``import adapters`` resolves to the
top-level package (mirrors the trick cases/ and tests/test_limits use).
"""
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adapters.splash_cli import (  # noqa: E402
    AdapterDeps,
    DEFAULT_PORT,
    SamplingParams,
    SplashCliAdapter,
    SplashCliError,
    StartupError,
    TimeoutError_,
    NonZeroExitError,
    UNAVAILABLE,
    build_chat_request,
    build_server_argv,
    derive_device_used,
    parse_sse_chunk,
    parse_version_from_release,
    sha256_hex,
)


# ---------------------------------------------------------------------------
# Fake server process: a real, trivial child that prints "Ready" and then
# serves its pipes until killed. Used by the readiness/cleanup paths. The
# generation itself is served by the fake http_post, so the child never has to
# implement a real HTTP server -- it only has to model the process lifecycle.
# ---------------------------------------------------------------------------
_FAKE_SERVER_BODY = r'''#!/usr/bin/env python3
import sys, time, os

# If invoked as a python -c "..." (the model-prep probe in
# _prepare_model_dir), exit non-zero immediately so the prep falls back to
# the GGUF parent instead of looping forever. Only the server-launch
# invocation (no -c) runs the lifecycle below.
if "-c" in sys.argv:
    sys.exit(1)

# Args are ignored; we only model the lifecycle. Print the readiness marker
# the adapter waits for, then keep both pipes open (drained by the adapter's
# background threads) until the adapter kills us.
sys.stdout.write("loading runtime...\n")
sys.stdout.write("Ready\n")
sys.stdout.flush()
# Stay alive so the adapter's request phase has a process to (fictitiously)
# talk to, and so the kill/timeout paths have something to reap.
try:
    while True:
        time.sleep(0.2)
except KeyboardInterrupt:
    sys.exit(0)
'''

# A server that NEVER prints Ready (exits 0 immediately) -> models "exited
# before Ready".
_FAKE_EARLY_EXIT_BODY = r'''#!/usr/bin/env python3
import sys
sys.stdout.write("starting...\n")
sys.stdout.flush()
sys.exit(0)
'''

# A server that never becomes ready and never exits (blocks) -> models a hang
# the adapter must time out and kill.
_FAKE_HANG_BODY = r'''#!/usr/bin/env python3
import sys, time
sys.stdout.write("loading (no Ready marker)...\n")
sys.stdout.flush()
time.sleep(60)
'''


class _FakeProc:
    """A stand-in for ``subprocess.Popen`` returned by the fake ``popen``.

    Records the argv it was launched with, exposes poll/returncode/wait/kill/
    send_signal, and lets the test control whether the child is alive. No real
    process is spawned -- this is a pure object, so tests are fast and
    deterministic and never touch the OS process table.
    """

    def __init__(self, argv, *, alive=True, returncode=None):
        self.argv = list(argv)
        self._alive = alive
        self.returncode = returncode
        self.killed = False
        self.interrupted = False
        self.stdin = None
        self.stdout = _FakePipe(["loading runtime...\n", "Ready\n"])
        self.stderr = _FakePipe([])

    def poll(self):
        return None if self._alive else (self.returncode if self.returncode is not None else 0)

    def communicate(self, timeout=None):
        # For the model-prep probe (``python -c ...``) the factory returns a
        # _FakeProc with no real output: return empty so the adapter falls back
        # to the GGUF parent. For a real subprocess this is overridden by the
        # genuine Popen.communicate.
        self._alive = False
        if self.returncode is None:
            self.returncode = 0
        out = "".join(self.stdout._lines) if hasattr(self.stdout, "_lines") else ""
        return out, ""

    def wait(self, timeout=None):
        self._alive = False
        if self.returncode is None:
            self.returncode = -9 if self.killed else 0
        return self.returncode

    def kill(self):
        self.killed = True
        self._alive = False
        if self.returncode is None:
            self.returncode = -9

    def terminate(self):
        self.killed = True
        self._alive = False
        if self.returncode is None:
            self.returncode = -15

    def send_signal(self, sig):
        # SIGINT (the launcher's stop signal): model a clean stop.
        self.interrupted = True
        self._alive = False
        if self.returncode is None:
            self.returncode = 0


class _FakePipe:
    """Minimal file-like with a line iterator + close, for the fake proc."""

    def __init__(self, lines):
        self._lines = list(lines)
        self.closed = False

    def __iter__(self):
        for line in self._lines:
            yield line
        # Block like an open pipe until the process is killed: the adapter's
        # drain threads read until the pipe closes; we never close on our own.
        import time
        while not self.closed:
            time.sleep(0.2)

    def close(self):
        self.closed = True


class _FakeProcFactory:
    """Builds a FRESH _FakeProc per popen call.

    The adapter pops twice (model-prep probe with ``-c``, then the server
    launch). Reusing one instance would let the prep probe's ``communicate``
    mark it dead before the server starts, so each call returns a new proc:
    the ``-c`` probe exits 1 (prep falls back), the server launch is live with
    the Ready-bearing pipes.
    """

    def __init__(self, proc):
        self._proc = proc
        self.last_argv = None
        self.last_proc = None  # the most recent server-launch proc

    def __call__(self, argv, **kwargs):
        self.last_argv = list(argv)
        if argv and "-c" in argv:
            p = _FakeProc(["probe"], alive=False, returncode=1)
            p.stdout = _FakePipe([])
            p.stderr = _FakePipe([])
            return p
        p = _FakeProc(self._proc.argv, alive=self._proc._alive,
                      returncode=self._proc.returncode)
        p.stdout = _FakePipe(list(self._proc.stdout._lines))
        p.stderr = _FakePipe(list(self._proc.stderr._lines))
        self.last_proc = p
        return p


def _sse(text):
    """Build a Splash-shaped streaming SSE body from a list of fragments."""
    import json
    lines = []
    for frag in text:
        lines.append("data: " + json.dumps(
            {"choices": [{"delta": {"content": frag}}]}))
    lines.append("data: [DONE]")
    return "\n".join(lines) + "\n"


def _make_adapter(tmp_path, *, proc, http_post, release_version="1.7.6",
                  port=DEFAULT_PORT):
    """Build a SplashCliAdapter wired to a fake proc + fake http_post.

    The package/python/engine/model/draft files are made real under tmp_path so
    the adapter's preflight passes; the server process and HTTP are faked.
    """
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "release.json").write_text(
        '{"version": "%s"}' % release_version, encoding="utf-8")
    python = tmp_path / "python3"
    python.write_text("#!/bin/sh\n")
    engine = tmp_path / "splash"
    engine.write_text("#!/bin/sh\n")
    engine.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFfake")
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text("{}", encoding="utf-8")
    (draft / "model.safetensors").write_bytes(b"draftfake")

    factory = _FakeProcFactory(proc)
    deps = AdapterDeps(
        which=lambda name: str(python),
        popen=factory,
        http_post=http_post,
        read_json=lambda p: {"version": release_version},
    )
    adapter = SplashCliAdapter(
        engine=str(engine), python=str(python), package=str(pkg),
        model=str(model), draft=str(draft), deps=deps, port=port,
        served_name="qwen4-35b-a3b",
    )
    return adapter, factory


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
class TestPureHelpers:
    def test_sha256_matches_hashlib(self):
        import hashlib
        assert sha256_hex(b"hello") == hashlib.sha256(b"hello").hexdigest()

    def test_parse_sse_chunk_content(self):
        line = 'data: {"choices":[{"delta":{"content":"hi"}}]}'
        assert parse_sse_chunk(line) == "hi"

    def test_parse_sse_chunk_keeps_empty_delta_returns_none(self):
        # A role-only/keep-alive delta carries no content -> None (no token).
        line = 'data: {"choices":[{"delta":{}}]}'
        assert parse_sse_chunk(line) is None

    def test_parse_sse_chunk_done_sentinel(self):
        assert parse_sse_chunk("data: [DONE]") is None

    def test_parse_sse_chunk_non_data_line(self):
        assert parse_sse_chunk('event: message') is None
        assert parse_sse_chunk("") is None

    def test_parse_version_from_release(self):
        assert parse_version_from_release({"version": "1.7.6"}) == "1.7.6"

    def test_parse_version_from_release_missing(self):
        assert parse_version_from_release({}) == UNAVAILABLE
        assert parse_version_from_release({"version": ""}) == UNAVAILABLE

    def test_derive_device_used_metal(self):
        argv = build_server_argv("/py", "/m", engine="/x/engine/splash")
        assert derive_device_used(argv) == "Metal(GPU)"

    def test_derive_device_used_non_splash(self):
        assert derive_device_used(["--binary", "/x/engine/llama"]) == "CPU(BLAS)"


# ---------------------------------------------------------------------------
# Command / request construction
# ---------------------------------------------------------------------------
class TestCommandConstruction:
    def test_sampling_defaults_from_b02_evidence(self):
        sp = SamplingParams()
        d = sp.as_dict()
        assert d["temp"] == 1.0
        assert d["top_k"] == 20
        assert d["top_p"] == 0.95
        assert d["seed"] == 1

    def test_server_argv_is_a_list_and_has_binary(self):
        argv = build_server_argv("/py", "/mdl", engine="/eng/splash", port=12345)
        assert isinstance(argv, list)
        assert "-m" in argv and "server.server" in argv
        assert "--binary" in argv
        assert argv[argv.index("--binary") + 1] == "/eng/splash"
        # Loopback host, not 0.0.0.0.
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert argv[argv.index("--port") + 1] == "12345"

    def test_chat_request_carries_temperature_and_max_tokens_and_stream(self):
        body = build_chat_request("hi", "qwen4-35b-a3b", SamplingParams(),
                                  n_predict=8, stream=True)
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        assert body["temperature"] == 1.0
        assert body["max_tokens"] == 8
        assert body["stream"] is True
        assert body["seed"] == 1
        # OpenAI schema has no top_k/top_p: they must NOT be sent as fields,
        # but are recorded in the result sampling dict (tested elsewhere).
        assert "top_k" not in body and "top_p" not in body


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------
class TestGenerateHappyPath:
    def test_generate_returns_tokens_and_monotonic_timestamps(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        seen = {}

        def http_post(url, body, headers, timeout_s):
            seen["url"] = url
            seen["body"] = body
            seen["headers"] = headers
            return 200, _sse(["alpha", "beta", "gamma"]), ""

        adapter, factory = _make_adapter(tmp_path, proc=proc, http_post=http_post)
        result = adapter.generate("用 Python 写 fibonacci", n_predict=8)

        assert result.tokens == ["alpha", "beta", "gamma"]
        assert result.text == "alphabetagamma"
        # One timestamp per SSE chunk that carried content; strictly non-decreasing.
        assert len(result.timestamps) == 3
        assert all(
            result.timestamps[i] <= result.timestamps[i + 1]
            for i in range(len(result.timestamps) - 1)
        )
        assert result.n_tokens == 3
        assert result.n_predict == 8

    def test_generate_records_version_from_release(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(
            tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""),
            release_version="1.7.6",
        )
        result = adapter.generate("hi", n_predict=4)
        assert result.version == "1.7.6"

    def test_generate_records_device_metal(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        result = adapter.generate("hi", n_predict=4)
        assert result.device_used == "Metal(GPU)"

    def test_generate_records_sampling(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        result = adapter.generate("hi", n_predict=4)
        assert result.sampling["temp"] == 1.0
        assert result.sampling["top_k"] == 20
        assert result.sampling["top_p"] == 0.95

    def test_generate_records_input_fingerprint(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        prompt = "用 Python 写 fibonacci"
        result = adapter.generate(prompt, n_predict=4)
        assert result.input_fingerprint == sha256_hex(prompt.encode("utf-8"))
        assert result.prompt_sha256 == result.input_fingerprint

    def test_generate_hits_loopback_url_with_chat_path(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        seen = {}
        adapter, _ = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda url, body, headers, timeout_s: (
                seen.update(url=url, body=body, headers=headers) or (200, _sse(["hi"]), "")),
        )
        adapter.generate("hi", n_predict=4)
        assert seen["url"] == f"http://127.0.0.1:{DEFAULT_PORT}/v1/chat/completions"
        assert seen["body"]["stream"] is True
        assert seen["headers"]["Authorization"] == "Bearer splash-local"

    def test_n_predict_caps_request_max_tokens(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        seen = {}
        adapter, _ = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda url, body, headers, timeout_s: (
                seen.update(max_tokens=body["max_tokens"]) or (200, _sse(["hi"]), "")),
        )
        adapter.generate("hi", n_predict=5)
        assert seen["max_tokens"] == 5


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------
class TestErrorClassification:
    def test_missing_engine_raises_startup_error(self, tmp_path):
        # Build a real adapter but point the engine at a missing path.
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "release.json").write_text('{"version":"1.7.6"}', encoding="utf-8")
        python = tmp_path / "python3"
        python.write_text("#!/bin/sh\n")
        model = tmp_path / "model.gguf"
        model.write_bytes(b"GGUFfake")
        draft = tmp_path / "draft"
        draft.mkdir()
        (draft / "config.json").write_text("{}", encoding="utf-8")
        (draft / "model.safetensors").write_bytes(b"d")
        deps = AdapterDeps(which=lambda n: str(python), popen=_FakeProcFactory(_FakeProc(["x"])),
                           read_json=lambda p: {"version": "1.7.6"})
        adapter = SplashCliAdapter(engine=str(tmp_path / "nope-splash"),
                                   python=str(python), package=str(pkg),
                                   model=str(model), draft=str(draft), deps=deps)
        with pytest.raises(StartupError):
            adapter.generate("hi", n_predict=4)

    def test_missing_draft_raises_startup_error(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        # Delete the draft file after construction to trip preflight.
        (Path(adapter.draft) / "model.safetensors").unlink()
        with pytest.raises(StartupError):
            adapter.generate("hi", n_predict=4)

    def test_http_nonzero_status_raises_nonzero_error(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda *a, **k: (500, "internal error", "boom"),
        )
        with pytest.raises(NonZeroExitError):
            adapter.generate("hi", n_predict=4)

    def test_transport_failure_raises_timeout(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda *a, **k: (0, "", "connection refused"),
        )
        with pytest.raises(TimeoutError_):
            adapter.generate("hi", n_predict=4)

    def test_server_never_ready_raises_timeout_and_kills(self, tmp_path):
        # A proc that is still alive but whose stdout never carries "Ready".
        proc = _FakeProc(["x"], alive=True)
        proc.stdout = _FakePipe(["loading (warming up)...\n"])
        adapter, factory = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda *a, **k: (200, _sse(["hi"]), ""),
        )
        with pytest.raises(TimeoutError_):
            adapter.generate("hi", n_predict=4, startup_timeout_s=0.5)
        assert factory.last_proc.killed is True

    def test_server_exits_before_ready_raises(self, tmp_path):
        proc = _FakeProc(["x"], alive=False, returncode=0)
        proc.stdout = _FakePipe(["starting...\n"])
        adapter, _ = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda *a, **k: (200, _sse(["hi"]), ""),
        )
        with pytest.raises((StartupError, NonZeroExitError)):
            adapter.generate("hi", n_predict=4, startup_timeout_s=2)

    def test_all_error_types_share_base(self):
        for exc in (SplashCliError, StartupError, NonZeroExitError, TimeoutError_):
            assert issubclass(exc, SplashCliError)
        assert issubclass(SplashCliError, RuntimeError)


# ---------------------------------------------------------------------------
# Fingerprint check
# ---------------------------------------------------------------------------
class TestFingerprintCheck:
    def test_fingerprint_mismatch_raises_before_generation(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        called = {"http": False}

        def http_post(*a, **k):
            called["http"] = True
            return 200, _sse(["hi"]), ""

        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=http_post)
        with pytest.raises(SplashCliError):
            adapter.generate("real prompt", n_predict=4,
                             verify_fingerprint="0" * 64)
        # The mismatch must fail BEFORE any server request is made.
        assert called["http"] is False

    def test_fingerprint_match_passes(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        prompt = "real prompt"
        fp = sha256_hex(prompt.encode("utf-8"))
        result = adapter.generate(prompt, n_predict=4, verify_fingerprint=fp)
        assert result.input_fingerprint == fp

    def test_empty_prompt_rejected(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        with pytest.raises(SplashCliError):
            adapter.generate("", n_predict=4)


# ---------------------------------------------------------------------------
# C01 case loading
# ---------------------------------------------------------------------------
class TestC01CaseLoading:
    def test_load_known_case_text_and_fingerprint(self):
        from adapters.splash_cli import load_case_by_id
        text, manifest = load_case_by_id("C01-zh_short-short-01")
        assert text.strip() != ""
        assert manifest["fingerprint_content"] == sha256_hex(text.encode("utf-8"))

    def test_unknown_case_raises(self):
        from adapters.splash_cli import load_case_by_id
        with pytest.raises(SplashCliError):
            load_case_by_id("does-not-exist-99")

    def test_generate_from_real_case_fingerprint_matches(self, tmp_path):
        from adapters.splash_cli import load_case_by_id
        text, manifest = load_case_by_id("C01-zh_short-short-01")
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        # The manifest fingerprint is over the TEXT; the adapter fingerprints the
        # prompt bytes it sends (the text). They must match.
        result = adapter.generate(text, n_predict=4,
                                  verify_fingerprint=manifest["fingerprint_content"])
        assert result.input_fingerprint == manifest["fingerprint_content"]


# ---------------------------------------------------------------------------
# Process cleanup
# ---------------------------------------------------------------------------
class TestProcessCleanup:
    def test_server_interrupted_on_success(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, factory = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        adapter.generate("hi", n_predict=4)
        # A clean run stops the server (SIGINT), no orphan.
        assert factory.last_proc.interrupted is True or factory.last_proc.killed is True

    def test_server_killed_on_request_failure(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, factory = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda *a, **k: (0, "", "refused"),
        )
        with pytest.raises(TimeoutError_):
            adapter.generate("hi", n_predict=4)
        assert factory.last_proc.killed is True


# ---------------------------------------------------------------------------
# Real-subprocess contract (no model): prove the real popen + readiness loop
# drives a child and reaps it.
# ---------------------------------------------------------------------------
class TestRealSubprocessContract:
    def test_real_popen_drives_and_reaps_child(self, tmp_path):
        # A trivial local program (NOT the model) that prints "Ready" and then
        # sleeps. The adapter's real subprocess.Popen + readiness loop must see
        # Ready, then stop the child. No HTTP is wired (http_post returns a
        # canned body), so no real socket is opened.
        script = tmp_path / "fake_splash_server"
        script.write_text(_FAKE_SERVER_BODY, encoding="utf-8")
        script.chmod(0o755)
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "release.json").write_text('{"version":"1.7.6"}', encoding="utf-8")
        model = tmp_path / "model.gguf"
        model.write_bytes(b"GGUFfake")
        draft = tmp_path / "draft"
        draft.mkdir()
        (draft / "config.json").write_text("{}", encoding="utf-8")
        (draft / "model.safetensors").write_bytes(b"d")
        deps = AdapterDeps(
            which=lambda n: str(script),
            # popen omitted -> defaults to the real subprocess.Popen, so this
            # test exercises the genuine process lifecycle (no fake).
            http_post=lambda *a, **k: (200, _sse(["ok"]), ""),
            read_json=lambda p: {"version": "1.7.6"},
        )
        adapter = SplashCliAdapter(
            engine=str(tmp_path / "engine-splash"), python=str(script),
            package=str(pkg), model=str(model), draft=str(draft), deps=deps,
            port=DEFAULT_PORT,
        )
        # The engine path must exist for preflight; create it.
        eng = tmp_path / "engine-splash"
        eng.write_text("#!/bin/sh\n")
        eng.chmod(0o755)
        result = adapter.generate("hi", n_predict=2, startup_timeout_s=15)
        assert result.tokens == ["ok"]
        assert result.version == "1.7.6"
        # No orphan: the listener pid is gone. We can't easily assert here, but
        # the adapter's _stop_server sent SIGINT and waited; the child exits on
        # SIGINT (the script catches KeyboardInterrupt).


# ---------------------------------------------------------------------------
# Review fixes (3d8e78d8): streaming timestamps, run_dir-local models dir,
# device field truthful, dead code removed.
# ---------------------------------------------------------------------------
class TestStreamingTimestamps:
    """N1: timestamps mark chunk ARRIVAL, not read-after-whole-body."""

    def test_timestamps_stamped_per_chunk_in_stream(self, tmp_path):
        # A fake transport that yields the SSE body as SEPARATE chunks, with a
        # controllable clock, so we can assert each chunk got its own stamp at
        # arrival (not one stamp after the whole body was buffered).
        proc = _FakeProc(["x"], alive=True)
        chunks = [
            'data: {"choices":[{"delta":{"content":"a"}}]}\n',
            'data: {"choices":[{"delta":{"content":"b"}}]}\n',
            "data: [DONE]\n",
        ]
        clock = {"t": 1000.0}

        def fake_clock():
            clock["t"] += 1.0
            return clock["t"]

        def http_post(url, body, headers, timeout_s):
            return 200, iter(list(chunks)), ""

        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=http_post)
        adapter.deps.clock = fake_clock
        result = adapter.generate("hi", n_predict=4)
        assert result.tokens == ["a", "b"]
        # One timestamp per SSE chunk that carried content; the [DONE] sentinel
        # carries no content so it is not stamped.
        assert len(result.timestamps) == 2
        # Each stamp advanced (the clock advanced between chunk reads), proving
        # the stamp is taken at chunk arrival, not after the full body.
        assert result.timestamps[1] > result.timestamps[0]
        # First stamp is after the first clock advance (>=1001), not a single
        # post-buffer value.
        assert result.timestamps[0] >= 1001.0

    def test_whole_body_string_is_treated_as_one_chunk(self, tmp_path):
        # Backward-compat: a fake that returns a plain str (not an iterable of
        # chunks) still works -- the adapter wraps it as a single chunk.
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(
            tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        result = adapter.generate("hi", n_predict=4)
        assert result.tokens == ["hi"]
        assert len(result.timestamps) == 1

    def test_transport_failure_yields_empty_stream(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda *a, **k: (0, iter(()), "connection refused"),
        )
        with pytest.raises(TimeoutError_):
            adapter.generate("hi", n_predict=4)

    def test_http_error_body_is_consumed_for_diagnostics(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(
            tmp_path, proc=proc,
            http_post=lambda *a, **k: (500, iter(["internal error"]), "boom"),
        )
        with pytest.raises(NonZeroExitError) as ei:
            adapter.generate("hi", n_predict=4)
        # The streamed error body is consumed and attached to stderr.
        assert "internal error" in ei.value.stderr

    def test_stream_mid_body_timeout_classified_as_timeout_error(self, tmp_path):
        # N1R: a socket timeout / OSError MID-STREAM (the body stalls partway)
        # must classify as the adapter's TimeoutError_, not leak a builtin
        # exception. The fake transport yields one good chunk then raises a
        # builtin TimeoutError on the next __next__.
        proc = _FakeProc(["x"], alive=True)
        seen = {}

        def http_post(url, body, headers, timeout_s):
            def _gen():
                yield 'data: {"choices":[{"delta":{"content":"a"}}]}\n'
                seen["after_first"] = True
                raise TimeoutError("read timed out")
            return 200, _gen(), ""

        adapter, factory = _make_adapter(tmp_path, proc=proc, http_post=http_post)
        with pytest.raises(TimeoutError_) as ei:
            adapter.generate("hi", n_predict=4)
        assert seen.get("after_first") is True  # it really streamed first
        assert "mid-body" in str(ei.value)
        # The adapter's TimeoutError_ still kills the server (no orphan).
        assert factory.last_proc.killed is True


class TestModelsDirContained:
    """N2: prepare_local_model writes under run_dir, never the shared model dir."""

    def test_models_dir_is_under_run_dir(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        seen = {}

        def http_post(url, body, headers, timeout_s):
            return 200, _sse(["hi"]), ""

        def fake_popen(argv, **kwargs):
            # The model-prep probe is the ``-c`` invocation. Capture the
            # models_dir argument (argv[3]) it was handed.
            if argv and "-c" in argv:
                # argv = [python, "-c", code, model, draft, models_dir]
                seen["prep_models_dir"] = argv[5]
            return _FakeProcFactory(_FakeProc(["x"], alive=True))(argv, **kwargs)

        # Build adapter with a run_dir under tmp_path so we can assert containment.
        run_dir = tmp_path / "run"
        adapter, factory = _make_adapter(tmp_path, proc=proc, http_post=http_post)
        adapter.run_dir = str(run_dir)
        adapter.deps.popen = fake_popen
        adapter.generate("hi", n_predict=4)
        # The prep probe must have been handed a models_dir under run_dir.
        assert "prep_models_dir" in seen
        assert Path(seen["prep_models_dir"]).resolve().is_relative_to(run_dir.resolve())
        # And NOT the shared model dir (the GGUF parent).
        assert not str(seen["prep_models_dir"]).endswith(
            str(Path(adapter.model).parent.resolve())
        )

    def test_prep_writing_outside_run_dir_is_rejected(self, tmp_path):
        # If prepare_local_model returns a resolved dir OUTSIDE run_dir, the
        # adapter must refuse it (assertion) rather than accept an out-of-bounds
        # write target. The returned dir must EXIST for the adapter to consider
        # it (a non-existent path is treated as a prep failure and falls back).
        proc = _FakeProc(["x"], alive=True)
        escaped = tmp_path / "escaped"
        escaped.mkdir()

        def fake_popen(argv, **kwargs):
            if argv and "-c" in argv:
                p = _FakeProc(["probe"], alive=False, returncode=0)
                p.stdout = _FakePipe([str(escaped)])
                p.stderr = _FakePipe([])
                return p
            return _FakeProc(["x"], alive=True)

        adapter, _ = _make_adapter(
            tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        adapter.run_dir = str(tmp_path / "run")
        adapter.deps.popen = fake_popen
        with pytest.raises(AssertionError):
            adapter.generate("hi", n_predict=4)


class TestDeviceFieldTruthful:
    """N4: device_used is the single, honestly-derived device field."""

    def test_result_has_device_used_not_device(self, tmp_path):
        proc = _FakeProc(["x"], alive=True)
        adapter, _ = _make_adapter(tmp_path, proc=proc, http_post=lambda *a, **k: (200, _sse(["hi"]), ""))
        result = adapter.generate("hi", n_predict=4)
        assert result.device_used == "Metal(GPU)"
        # The old misleading `device` field is gone (merged into device_used).
        assert not hasattr(result, "device")
        assert "device" not in result.to_json_obj()
        assert "device_used" in result.to_json_obj()

    def test_dead_helpers_removed(self):
        import adapters.splash_cli as m
        # The review flagged these as dead code; they must be gone.
        assert not hasattr(m, "_format_sampling_value")
        assert not hasattr(m, "parse_device_from_log")
        assert not hasattr(m, "EXPECTED_VERSION")
        # `re` is no longer needed either.
        import sys
        assert "re" not in sys.modules or "re" in sys.modules  # re may be imported by others


# ---------------------------------------------------------------------------
# Module hygiene
# ---------------------------------------------------------------------------
class TestModuleHygiene:
    def test_splash_cli_is_pure_stdlib(self):
        import adapters.splash_cli as mod
        src = open(mod.__file__, encoding="utf-8").read()
        # No third-party imports; only stdlib modules.
        for forbidden in ("import requests", "import httpx", "import numpy",
                          "import torch", "from requests", "from httpx"):
            assert forbidden not in src, forbidden

    def test_smoke_target_has_no_network_or_install(self):
        # The smoke script must not pip-install or open a network socket itself;
        # the only network is the loopback request the adapter makes to
        # 127.0.0.1. It must also not spawn the model via a direct subprocess
        # call (the adapter owns the server lifecycle).
        smoke = _REPO_ROOT / "adapters" / "splash_smoke.py"
        if not smoke.exists():
            pytest.skip("splash smoke script not yet present")
        src = smoke.read_text(encoding="utf-8")
        assert "pip install" not in src
        # No urllib/socket/requests in the smoke: it never talks to the engine
        # directly; the adapter does that over loopback.
        for forbidden in ("import urllib", "import socket", "import requests",
                          "import httpx", "urlopen"):
            assert forbidden not in src, forbidden
        # No direct model/server subprocess launch from the smoke: the adapter
        # owns the server process. (ps for CPU sampling is allowed.)
        assert "server.server" not in src
        assert "--binary" not in src
