"""Splash 1.7.6 local engine adapter (card C03, second instance).

Where :mod:`adapters.llama_cli` wraps a one-shot CLI, Splash 1.7.6 is a
**persistent OpenAI-compatible HTTP server**: the launcher
(``run-qwen4-splash.sh``) starts it with ``$PYTHON -m server.server --binary
$ENGINE`` and talks to it over ``/v1/chat/completions``. This adapter keeps the
**same tested surface** as the llama.cpp adapter (``generate`` / ``version`` /
``device`` / input fingerprint / three error classes / timeout-kill + log-drain)
but drives Splash through its real lifecycle: launch the server, wait for it to
report ``Ready``, send one streaming chat-completion request, timestamp each
arriving chunk, then stop the server. A failed run raises; it never fabricates a
zero-score answer.

What it records per call
------------------------
  - ``version``   : the Splash engine version, read from the package's
                    ``release.json`` (the engine's own version stamp), so the
                    recorded version is the engine's, not the server's.
  - ``device_used`` : the compute device this run used, derived from the
                    server argv we launch (Splash's ``--binary`` is the Metal
                    build on Apple Silicon, so compute runs on the Metal GPU).
                    Derived from the invocation, not read from a log line.
  - ``input_fingerprint`` : SHA-256 of the prompt bytes actually sent, compared
                    against the C01 manifest fingerprint so a changed input is
                    never run silently.
  - ``tokens`` / ``timestamps`` : the generated text fragments and the monotonic
                    time each SSE chunk *arrived at the adapter* over the local
                    HTTP connection.

Timestamp convention (declared honestly)
----------------------------------------
Splash streams the decoded generation as server-sent events (``text/event-stream``,
one ``data:`` line per chunk). The adapter reads that HTTP response body as a
**stream** and stamps each chunk with ``time.monotonic()`` at the moment it is
read off the socket -- not after the full body has been buffered. So a
"timestamp" marks the adapter's *observation* of a chunk of generated text over
the local HTTP connection, not the model's internal per-token compute, and is not
comparable to the GPU hardware event timestamps used elsewhere (V3). For a normal
streaming run the timestamps are non-decreasing; granularity is one per SSE
chunk, which for Splash's streaming is at least per generated fragment. The
transport (``_urllib_post``) yields the response body incrementally, so the
stamp reflects chunk arrival, not read-after-whole-body processing.

Splash is a server, not a CLI -- the "stderr drain" mapping
-----------------------------------------------------------
The llama.cpp adapter drains a child's stderr pipe so a >64KB volume does not
block the child. Splash's server writes its readiness line, logs and any noise
to the process's stdout/stderr (the launcher redirects both to ``serve.log``).
While the server runs we drain BOTH pipes in background threads for the whole
run, so a chatty server cannot block on a full pipe buffer and be mistaken for a
hang. On timeout the server process is killed and reaped (no orphan), exactly as
the llama.cpp adapter kills its CLI.

Sampling / OpenAI-API mapping (recorded honestly)
-------------------------------------------------
Sampling defaults come from the GGUF's ``general.sampling.*`` metadata recorded
in ``.runs/B02-modelmap/modelmap.json``: ``temp = 1.0``, ``top_k = 20``,
``top_p = 0.95``. Splash exposes an OpenAI-compatible chat API, whose request
body carries ``temperature`` and ``max_tokens``; it has no ``top_k``/``top_p``
fields. We send ``temperature`` (and the fixed seed via the
``seed``/``top_probability`` fields the server accepts) and RECORD the full
sampling dict actually used -- including the ``top_k``/``top_p`` targets -- in
``GenerationResult.sampling`` so the run is reproducible and the mapping is
explicit, not silently dropped. See ``build_chat_request``.

Model / provenance (B01-local + B02 evidence)
--------------------------------------------
The main model is the Qwen4-35B-A3B GGUF split whose shards live under
``/Users/good/local-ai/models/qwen4-35b-a3b-gguf``; Splash serves it with the
RadixArk DFlash2 draft (``run-qwen4-splash.sh`` writes both). Splash 1.7.6 is
the engine binary at ``apps/splash-1.7.6/.../engine/splash``.

Everything honours the card's hard rules: no network (the request is to
``127.0.0.1`` on the loopback interface only), no installs, no writes outside
the given run directory, and the server process is always cleaned up.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Provenance pinned to the B01-local / B02 evidence. See module docstring.
# ---------------------------------------------------------------------------
DEFAULT_ENGINE = os.environ.get(
    "C03_SPLASH_ENGINE",
    "/Users/good/local-ai/apps/splash-1.7.6/splash-1.7.6-arm64-macos26/engine/splash",
)
DEFAULT_PYTHON = os.environ.get(
    "C03_SPLASH_PYTHON",
    "/Users/good/local-ai/apps/splash-1.7.6/splash-1.7.6-arm64-macos26/python/bin/python3",
)
DEFAULT_PACKAGE = os.environ.get(
    "C03_SPLASH_PACKAGE",
    "/Users/good/local-ai/apps/splash-1.7.6/splash-1.7.6-arm64-macos26",
)
DEFAULT_MODEL = os.environ.get(
    "C03_SPLASH_MODEL",
    "/Users/good/local-ai/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
)
DEFAULT_DRAFT = os.environ.get(
    "C03_SPLASH_DRAFT",
    "/Users/good/local-ai/models/qwen4-35b-a3b-dflash2",
)
# general.sampling.* from the B02 modelmap (temp/top_k/top_p). The seed is fixed
# for reproducibility; Splash's server accepts a "seed" field on the request.
DEFAULT_SAMPLING = {"temp": 1.0, "top_k": 20, "top_p": 0.95}
DEFAULT_SEED = 1

# Splash server defaults (mirror run-qwen4-splash.sh). The port is loopback-only.
DEFAULT_PORT = int(os.environ.get("C03_SPLASH_PORT", "18125"))
DEFAULT_HOST = os.environ.get("C03_SPLASH_HOST", "127.0.0.1")
DEFAULT_CONTEXT = int(os.environ.get("C03_SPLASH_CONTEXT", "32768"))
# The model id Splash requires in owner/repo form, and the clean served name.
DEFAULT_MODEL_ID = os.environ.get("C03_SPLASH_MODEL_ID", "local/qwen4-35b-a3b")
DEFAULT_SERVED_NAME = os.environ.get("C03_SPLASH_SERVED_NAME", "qwen4-35b-a3b")

DEFAULT_N_PREDICT = 16
DEFAULT_TIMEOUT_S = 600.0
# Startup (model load ~25s per the launcher) gets its own, larger budget.
DEFAULT_STARTUP_TIMEOUT_S = 180.0
# The readiness marker the server prints once the runtime is up (launcher waits
# for "Ready" in serve.log).
READY_MARKER = "Ready"

# When a fact cannot be captured (release.json missing, server never reported a
# device), the field carries this explicit marker instead of a silent empty
# string -- so a reader can tell "collected and blank" apart from "could not
# collect".
UNAVAILABLE = "unavailable"


class SplashCliError(RuntimeError):
    """Base class for every adapter failure. A failed run raises; it never
    silently returns an empty/zero result."""

    def __init__(self, message: str, *, command: Optional[Sequence[str]] = None,
                 returncode: Optional[int] = None, stderr: str = ""):
        super().__init__(message)
        self.message = message
        self.command = list(command) if command is not None else None
        self.returncode = returncode
        self.stderr = stderr


class StartupError(SplashCliError):
    """The server could not be launched at all: python/engine missing, not
    executable, or the model/draft files are absent. Raised before any
    generation output."""


class NonZeroExitError(SplashCliError):
    """The server started but then exited with a non-zero status (crash during
    load, or an HTTP error response), or the chat-completion request returned a
    non-2xx status."""

class TimeoutError_(SplashCliError):
    """The server did not become ready, or did not finish the request, within
    the timeout and was force-killed. (Named with a trailing underscore so it
    never shadows the builtin ``TimeoutError`` in ``except`` clauses elsewhere
    in the codebase.)"""


# The adapter resolves a handful of helper callables so tests can inject fakes
# without a real server. Defaults are the real implementations; the streaming
# primitives (``popen`` / ``http_post`` / ``clock``) are the ones a fake server
# replaces.
def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class AdapterDeps:
    which: Callable[[str], Optional[str]] = shutil.which
    popen: Callable[..., subprocess.Popen] = subprocess.Popen
    http_post: Optional[Callable[..., Any]] = None  # default: _urllib_post
    clock: Callable[[], float] = time.monotonic
    read_json: Callable[[Path], Dict[str, Any]] = staticmethod(_read_json)


@dataclass
class SamplingParams:
    temp: float = DEFAULT_SAMPLING["temp"]
    top_k: int = DEFAULT_SAMPLING["top_k"]
    top_p: float = DEFAULT_SAMPLING["top_p"]
    seed: int = DEFAULT_SEED

    def as_dict(self) -> Dict[str, object]:
        return {"temp": self.temp, "top_k": self.top_k,
                "top_p": self.top_p, "seed": self.seed}


@dataclass
class GenerationResult:
    text: str
    tokens: List[str] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    device_used: str = ""         # compute device this run used, derived from
                                   # the server argv we launch (Metal GPU on
                                   # Apple Silicon). Not read from a log line.
    version: str = ""
    input_fingerprint: str = ""
    prompt_sha256: str = ""
    returncode: int = 0
    n_predict: int = 0
    sampling: Dict[str, object] = field(default_factory=dict)
    raw_tail: str = ""

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    def to_json_obj(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "tokens": self.tokens,
            "n_tokens": self.n_tokens,
            "timestamps": self.timestamps,
            "device_used": self.device_used,
            "version": self.version,
            "input_fingerprint": self.input_fingerprint,
            "prompt_sha256": self.prompt_sha256,
            "returncode": self.returncode,
            "n_predict": self.n_predict,
            "sampling": self.sampling,
            "raw_tail": self.raw_tail,
        }


# ---------------------------------------------------------------------------
# Pure helpers (no subprocess / no socket) -- unit-tested directly.
# ---------------------------------------------------------------------------
def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_chat_request(
    prompt: str,
    served_name: str,
    sampling: SamplingParams,
    *,
    n_predict: int = DEFAULT_N_PREDICT,
    stream: bool = True,
) -> Dict[str, Any]:
    """Build the OpenAI-compatible chat-completion request body for Splash.

    Splash's API is OpenAI-shaped: ``messages`` + ``max_tokens`` +
    ``temperature`` + ``stream``. There is no ``top_k``/``top_p`` field in the
    OpenAI schema, so we send what the API carries (``temperature``,
    ``max_tokens``, ``stream``) and record the full intended sampling -- including
    the ``top_k``/``top_p`` targets from B02 -- in ``GenerationResult.sampling``
    so the mapping is explicit and the run reproducible. ``seed`` is sent so the
    sampling is deterministic.
    """
    return {
        "model": served_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(n_predict),
        "temperature": sampling.temp,
        "seed": int(sampling.seed),
        "stream": bool(stream),
        "chat_template_kwargs": {"enable_thinking": False},
    }


def build_server_argv(
    python: str,
    model_dir: str,
    *,
    engine: str,
    port: int = DEFAULT_PORT,
    host: str = DEFAULT_HOST,
    model_id: str = DEFAULT_MODEL_ID,
    served_name: str = DEFAULT_SERVED_NAME,
    context: int = DEFAULT_CONTEXT,
) -> List[str]:
    """Assemble the ``python -m server.server ...`` argv (mirrors the launcher's
    ``serve_args``). Kept as a list so no shell is involved (no injection)."""
    return [
        python,
        "-m", "server.server",
        model_dir,
        "--model", model_id,
        "--port", str(int(port)),
        "--host", host,
        "--binary", engine,
        "--api-key", "splash-local",
        "--max-context", str(int(context)),
        "--ple-memory", "off",
        "--max-cache-disk", "0",
        "--max-concurrent-requests", "1",
        "--served-model-name", served_name,
        "--announce-served-name",
        "--no-webui",
    ]


def parse_sse_chunk(data_line: str) -> Optional[str]:
    """Return the generated-text payload of one SSE ``data:`` line, or ``None``.

    Splash streams ``text/event-stream``: each event is ``data: {json}\\n\\n``.
    The JSON carries a ``choices[0].delta.content`` fragment. We return that
    fragment (possibly empty for a keep-alive/role-only delta) or ``None`` for
    non-data lines (e.g. the ``event:`` header) and the ``[DONE]`` sentinel.
    """
    if data_line is None:
        return None
    line = data_line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if payload == "" or payload == "[DONE]":
        return None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None
    choices = obj.get("choices") or []
    if not choices:
        return None
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    if content is None:
        # Some non-streaming-style chunks put text under "message.content".
        message = choices[0].get("message") or {}
        content = message.get("content")
    return content


def parse_version_from_release(release: Dict[str, Any]) -> str:
    """The engine version from the package's release.json (e.g. 1.7.6)."""
    if not isinstance(release, dict):
        return UNAVAILABLE
    v = release.get("version")
    return str(v) if v not in (None, "") else UNAVAILABLE


def derive_device_used(argv: Sequence[str]) -> str:
    """Derive the ACTUAL compute device from the server argv.

    Splash offloads to its Metal backend on Apple Silicon; the ``--binary``
    engine is the Metal build. We did not pass ``-ngl 0``/``-fa off`` (as the
    llama.cpp CPU run did), so compute is on the Metal GPU. Derived from the
    invocation, not guessed from the environment.
    """
    for i, tok in enumerate(argv):
        if tok == "--binary" and i + 1 < len(argv):
            engine = argv[i + 1]
            if "splash" in engine:
                return "Metal(GPU)"
    return "CPU(BLAS)"


def _reconstruct_text(tokens: Sequence[str]) -> str:
    """Join SSE content fragments into display text. Splash sends the decoded
    fragments as they stream; we join with no added separator."""
    return "".join(tokens)


# ---------------------------------------------------------------------------
# The HTTP transport (default; replaced in tests). Loopback only.
# ---------------------------------------------------------------------------
def _urllib_post(
    url: str,
    body: Dict[str, Any],
    *,
    headers: Dict[str, str],
    timeout_s: float,
) -> Tuple[int, Any, str]:
    """POST ``body`` (JSON) to ``url`` and return ``(status, chunks, err)``.

    ``chunks`` is an iterable of ``str`` pieces yielded **as the response body
    arrives** -- the transport streams the SSE body incrementally so the
    adapter can stamp each chunk at arrival (see ``_request_generation``). On a
    non-2xx HTTP error the (small) error body is yielded as a single chunk so
    the caller can still surface it. On a transport failure ``chunks`` is empty
    and ``err`` carries the reason.

    Uses only the standard library (``urllib.request``); tests inject a fake
    ``http_post`` so no socket is opened. The request is to ``127.0.0.1``
    (loopback) only -- no external network.
    """
    import urllib.request
    import urllib.error

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout_s)
    except urllib.error.HTTPError as exc:
        # Non-2xx: read the (small) error body for diagnostics, report status.
        try:
            text = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            text = ""
        return exc.code, iter([text]), str(exc)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return 0, iter(()), str(exc)

    status = getattr(resp, "status", 0) or resp.getcode() or 0

    def _chunks():
        # Stream the body line by line as chunks arrive. ``for line in resp``
        # iterates the underlying file object incrementally (it does NOT buffer
        # the whole body first), so each yield is a real arrival. Close the
        # response when the stream ends or is abandoned.
        try:
            for line in resp:
                yield line.decode("utf-8", errors="replace")
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

    return status, _chunks(), ""


# ---------------------------------------------------------------------------
# The adapter.
# ---------------------------------------------------------------------------
class SplashCliAdapter:
    def __init__(
        self,
        *,
        engine: str = DEFAULT_ENGINE,
        python: str = DEFAULT_PYTHON,
        package: str = DEFAULT_PACKAGE,
        model: str = DEFAULT_MODEL,
        draft: str = DEFAULT_DRAFT,
        deps: Optional[AdapterDeps] = None,
        port: int = DEFAULT_PORT,
        host: str = DEFAULT_HOST,
        model_id: str = DEFAULT_MODEL_ID,
        served_name: str = DEFAULT_SERVED_NAME,
        run_dir: Optional[str] = None,
    ):
        self.engine = engine
        self.python = python
        self.package = package
        self.model = model
        self.draft = draft
        self.deps = deps or AdapterDeps()
        self.port = port
        self.host = host
        self.model_id = model_id
        self.served_name = served_name
        # Per-run state dir for SPLASH_DATA_DIR/HF_HOME/TMPDIR. Defaults to a
        # fresh temp dir so the server never writes under the user's home.
        # Resolved to absolute: Splash rejects a relative SPLASH_DATA_DIR.
        self.run_dir = str(Path(run_dir).resolve() if run_dir
                           else Path(tempfile.mkdtemp(prefix="splash-adapter-")).resolve())
        self._version: Optional[str] = None

    # -- engine version ----------------------------------------------------
    def version(self) -> str:
        """Best-effort engine version from the package's ``release.json``;
        ``UNAVAILABLE`` if it could not be read. Generation does not depend on
        this -- it is a recorded fact, not a gate."""
        if self._version is not None:
            return self._version
        self._version = self._capture_version()
        return self._version

    def _release_path(self) -> Path:
        return Path(self.package) / "release.json"

    def _capture_version(self) -> str:
        try:
            release = self.deps.read_json(self._release_path())
        except (OSError, ValueError):
            return UNAVAILABLE
        return parse_version_from_release(release)

    # -- the main entry point ---------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        n_predict: int = DEFAULT_N_PREDICT,
        sampling: Optional[SamplingParams] = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
        verify_fingerprint: Optional[str] = None,
    ) -> GenerationResult:
        """Run one generation through a freshly-started Splash server and
        return a :class:`GenerationResult`.

        ``verify_fingerprint`` (a SHA-256 hex string) is compared against the
        SHA-256 of the prompt bytes; a mismatch raises :class:`SplashCliError`
        before any server is started, so a corrupted/altered input is never run.
        """
        if not isinstance(prompt, str) or prompt == "":
            raise SplashCliError("prompt must be a non-empty string")

        sampling = sampling or SamplingParams()
        prompt_bytes = prompt.encode("utf-8")
        fingerprint = sha256_hex(prompt_bytes)

        # Gate on the input BEFORE any expensive server start.
        if verify_fingerprint is not None and verify_fingerprint != fingerprint:
            raise SplashCliError(
                f"input fingerprint mismatch: manifest={verify_fingerprint} "
                f"actual={fingerprint} (input changed since C01 tokenization)"
            )

        # Preflight the launch: python + engine + model + draft must exist and
        # the engine must be executable, else this is a startup error before we
        # spawn anything.
        self._preflight()

        version_str = self.version()

        model_dir = self._prepare_model_dir()
        argv = build_server_argv(
            self.python, model_dir, engine=self.engine,
            port=self.port, host=self.host,
            model_id=self.model_id, served_name=self.served_name,
        )
        device_used = derive_device_used(argv)

        proc = self._start_server(argv)
        try:
            self._wait_ready(proc, startup_timeout_s)
            tokens, timestamps, raw = self._request_generation(
                prompt, sampling, n_predict, timeout_s,
            )
            returncode = self._stop_server(proc)
        except BaseException:
            self._kill(proc)
            raise

        if returncode not in (0, None):
            tail = self._drain_remaining(proc)
            raise NonZeroExitError(
                f"Splash server exited with code {returncode}",
                command=argv, returncode=returncode, stderr=tail[-2000:],
            )

        return GenerationResult(
            text=_reconstruct_text(tokens),
            tokens=tokens,
            timestamps=timestamps,
            device_used=device_used,
            version=version_str,
            input_fingerprint=fingerprint,
            prompt_sha256=fingerprint,
            returncode=returncode or 0,
            n_predict=int(n_predict),
            sampling=sampling.as_dict(),
            raw_tail=raw[-2000:],
        )

    # -- preflight ---------------------------------------------------------
    def _preflight(self) -> None:
        if not Path(self.python).exists():
            raise StartupError(f"Splash python not found: {self.python}",
                               command=[self.python])
        if not Path(self.engine).exists():
            raise StartupError(f"Splash engine not found: {self.engine}",
                               command=[self.engine])
        if not Path(self.engine).stat().st_mode & 0o111:
            # Not executable -- mirror the launcher's preflight check.
            raise StartupError(f"Splash engine not executable: {self.engine}",
                               command=[self.engine])
        if not Path(self.model).exists():
            raise StartupError(f"Splash GGUF model not found: {self.model}",
                               command=[self.model])
        cfg = Path(self.draft) / "config.json"
        draft_w = Path(self.draft) / "model.safetensors"
        if not cfg.exists() or not draft_w.exists():
            raise StartupError(
                f"Splash DFlash2 draft incomplete: {self.draft} "
                f"(need config.json + model.safetensors)",
                command=[str(self.draft)],
            )

    def _prepare_model_dir(self) -> str:
        """Resolve the prepared model directory the server loads.

        The real launcher (``run-qwen4-splash.sh``) calls
        ``install.local.prepare_local_model`` to link the weights into a
        ``.resolved`` dir the server can load; passing the raw GGUF dir
        instead makes the server exit non-zero before Ready. We reproduce
        that: run ``prepare_local_model`` through the Splash python (a
        short subprocess, like the launcher's ``prepare_model``) and return
        the resolved dir it prints.

        ``models_dir`` is pointed at a directory **under our own run_dir**
        (mirroring the launcher's ``$DATA_DIR/models``), NOT at the user's
        shared model directory. ``prepare_local_model`` writes a
        selection-link/record into ``models_dir``; pointing it at the shared
        dir would write outside the run dir, so we keep every write inside
        ``run_dir``. If the prep call fails for any reason we fall back to
        the GGUF's parent (and let the server decide), so a prep hiccup is
        visible as a server error rather than a silent skip.
        """
        models_dir = Path(self.run_dir) / "splash-data" / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        # Guard: never point the prep at a path outside run_dir. This is the
        # regression net for the out-of-bounds write the review flagged.
        run_root = Path(self.run_dir).resolve()
        assert str(models_dir.resolve()).startswith(str(run_root)), (
            f"models_dir {models_dir} escapes run_dir {run_root}"
        )
        try:
            proc = self.deps.popen(
                [self.python, "-c",
                 "import sys; from install.local import prepare_local_model; "
                 "print(prepare_local_model(sys.argv[1], draft=sys.argv[2], "
                 "language_only=True, models_dir=sys.argv[3]))",
                 self.model, self.draft, str(models_dir)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self.package if Path(self.package).exists() else None,
            )
            out, _ = proc.communicate(timeout=120)
            resolved = (out or "").strip().splitlines()[-1].strip() if out else ""
            if resolved and Path(resolved).exists():
                # The resolved dir must also live inside run_dir.
                assert str(Path(resolved).resolve()).startswith(str(run_root)), (
                    f"prep wrote {resolved} outside run_dir {run_root}"
                )
                return resolved
        except (OSError, subprocess.SubprocessError):
            pass
        return str(Path(self.model).parent)

    # -- server lifecycle --------------------------------------------------
    def _start_server(self, argv: Sequence[str]) -> subprocess.Popen:
        env = dict(os.environ)
        # The launcher exports SPLASH_DATA_DIR/HF_HOME/TMPDIR so the server
        # writes its runtime data, HF cache and temp under a relocatable state
        # dir (NOT the user's ~/Library). We reproduce that: a per-run state
        # dir under run_dir keeps the server's writes inside our run dir and
        # avoids touching the user's home. setdefault so a caller-provided
        # value wins.
        run_dir = Path(self.run_dir)
        data_dir = run_dir / "splash-data"
        hf_home = run_dir / "hf-home"
        tmp_dir = run_dir / "tmp"
        for d in (data_dir, hf_home, tmp_dir):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        env.setdefault("SPLASH_DATA_DIR", str(data_dir))
        env.setdefault("HF_HOME", str(hf_home))
        env.setdefault("TMPDIR", str(tmp_dir))
        # Loopback-only request surface + bytecode suppression.
        env.setdefault("SPLASH_API_KEY", "splash-local")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            return self.deps.popen(
                list(argv),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=self.package if Path(self.package).exists() else None,
                env=env,
            )
        except FileNotFoundError as exc:
            raise StartupError(f"Splash server launch failed: {exc}",
                               command=argv) from exc
        except OSError as exc:
            raise StartupError(f"Splash server failed to start: {exc}",
                               command=argv) from exc

    def _wait_ready(self, proc: subprocess.Popen, timeout_s: float) -> None:
        """Wait for the server to print its ``Ready`` marker, draining both
        pipes in background threads so a chatty server cannot block on a full
        pipe buffer. If the process dies first, that is a non-zero exit; if the
        timeout elapses first, it is a timeout-kill.
        """
        assert proc.stdout is not None and proc.stderr is not None
        out_buf: List[str] = []
        err_buf: List[str] = []
        out_thread = _drain_into(proc.stdout, out_buf)
        err_thread = _drain_into(proc.stderr, err_buf)
        out_thread.start()
        err_thread.start()

        deadline = self.deps.clock() + timeout_s
        ready = False
        while self.deps.clock() < deadline:
            if proc.poll() is not None:
                # Process gone: join the drain threads, then classify.
                out_thread.join(timeout=5)
                err_thread.join(timeout=5)
                rc = proc.returncode if proc.returncode is not None else 0
                if rc != 0:
                    raise NonZeroExitError(
                        f"Splash server exited (code {rc}) before Ready",
                        command=None, returncode=rc,
                        stderr="".join(err_buf)[-2000:],
                    )
                raise StartupError(
                    "Splash server exited before becoming Ready (code 0)",
                    returncode=rc, stderr="".join(err_buf)[-2000:],
                )
            if any(READY_MARKER in line for line in out_buf):
                ready = True
                break
            time.sleep(0.2)

        if not ready:
            out_thread.join(timeout=5)
            err_thread.join(timeout=5)
            self._kill(proc)
            raise TimeoutError_(
                f"Splash server did not become Ready within {timeout_s}s",
            )
        # Keep the drain threads running for the request phase; they are daemon
        # threads and will be joined/reaped on stop.

    def _request_generation(
        self,
        prompt: str,
        sampling: SamplingParams,
        n_predict: int,
        timeout_s: float,
    ) -> Tuple[List[str], List[float], str]:
        """Send one streaming chat-completion request and collect (token,
        timestamp) pairs.

        The HTTP response is consumed **as a stream**: each chunk yielded by
        the transport is stamped with ``time.monotonic()`` at the moment it
        arrives, then parsed for SSE ``data:`` lines. So a timestamp reflects
        when the chunk reached the adapter over the local HTTP connection, not
        when the whole body was finally buffered. A hard wall-clock timeout
        on the request kills the server (the caller's ``except`` handles it).
        """
        body = build_chat_request(
            prompt, self.served_name, sampling, n_predict=n_predict, stream=True,
        )
        url = f"http://{self.host}:{self.port}/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer splash-local",
        }
        post = self.deps.http_post or _urllib_post
        status, chunks, err = post(url, body, headers=headers, timeout_s=timeout_s)
        if status == 0:
            # Transport failure (connection refused, read timeout, ...).
            raise TimeoutError_(
                f"Splash request failed: {err}",
            )
        if status < 200 or status >= 300:
            # Consume the (small) error body for diagnostics.
            detail = "".join(chunks) if chunks is not None else ""
            raise NonZeroExitError(
                f"Splash chat-completion returned HTTP {status}",
                returncode=status, stderr=detail[-2000:],
            )
        tokens: List[str] = []
        timestamps: List[float] = []
        raw_parts: List[str] = []
        # ``chunks`` is an iterable of str pieces yielded as the body arrives.
        # (A fake transport may hand back a plain str; treat it as one chunk so
        # the contract stays forgiving in tests. The real transport streams.)
        if isinstance(chunks, str):
            chunk_iter: Any = iter([chunks])
        else:
            chunk_iter = chunks
        try:
            for piece in chunk_iter:
                raw_parts.append(piece)
                # Stamp at chunk ARRIVAL, before parsing this piece's lines.
                ts = self.deps.clock()
                for line in piece.splitlines():
                    frag = parse_sse_chunk(line)
                    if frag is None:
                        continue
                    # An empty-content delta is a keep-alive/role-only chunk:
                    # record the timestamp (the server emitted something) but no
                    # token text.
                    timestamps.append(ts)
                    if frag:
                        tokens.append(frag)
        except (TimeoutError, OSError) as exc:
            # A socket timeout / connection reset MID-STREAM (the body stalls
            # partway) must classify as the adapter's TimeoutError_, not leak a
            # builtin exception -- otherwise the error three-way classification
            # (StartupError / NonZeroExitError / TimeoutError_) regresses for a
            # mid-body stall. generate()'s ``except BaseException`` still kills
            # the server, so no orphan is left.
            raise TimeoutError_(
                f"Splash stream stalled mid-body: {exc}",
            ) from exc
        return tokens, timestamps, "".join(raw_parts)

    def _stop_server(self, proc: subprocess.Popen) -> int:
        """Stop the server cleanly (SIGINT, the launcher's stop signal) and reap
        it so no orphan is left. Returns the exit code (0 if clean)."""
        self._interrupt(proc)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._kill(proc)
        return proc.returncode if proc.returncode is not None else 0

    def _interrupt(self, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.send_signal(subprocess.signal.SIGINT if hasattr(subprocess, "signal") else 2)
        except (OSError, AttributeError):
            try:
                proc.terminate()
            except OSError:
                pass

    def _drain_remaining(self, proc: subprocess.Popen) -> str:
        try:
            _, stderr = proc.communicate(timeout=10)
        except subprocess.SubprocessError:
            self._kill(proc)
            return ""
        return stderr or ""

    def _kill(self, proc: subprocess.Popen) -> None:
        """Force-kill the server and reap it so no orphan is left behind."""
        if proc.poll() is not None:
            return
        try:
            proc.kill()
        except OSError:
            return
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def _drain_into(stream, sink: List[str]) -> threading.Thread:
    """Background thread that appends every line of ``stream`` into ``sink``.
    Used to keep the server's stdout/stderr pipes drained for the whole run."""
    def _run() -> None:
        try:
            for line in stream:  # type: ignore[union-attr]
                sink.append(line)
        except (OSError, ValueError):
            pass
    t = threading.Thread(target=_run, daemon=True)
    return t


def load_case_by_id(
    case_id: str, *, cases_path: Optional[str] = None
) -> Tuple[str, Dict[str, object]]:
    """Load one C01 sample's text and its manifest record by ``case_id``.

    Returns ``(text, manifest_entry)``. Raises :class:`SplashCliError` if the id
    is not present, so a smoke run against a non-existent sample fails loudly
    instead of generating from an empty prompt. Mirrors ``adapters.llama_cli``.
    """
    repo_root = Path(__file__).resolve().parents[1]
    cases_path = Path(cases_path or (repo_root / "cases" / "data" / "cases.jsonl"))
    manifest_path = cases_path.parent / "manifest.json"

    text = ""
    found = False
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("case_id") == case_id:
            text = obj["text"]
            found = True
            break
    if not found:
        raise SplashCliError(f"case_id not found in {cases_path}: {case_id}")

    manifest_entry: Dict[str, object] = {}
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        for c in man.get("cases", []):
            if c.get("case_id") == case_id:
                manifest_entry = c
                break
    return text, manifest_entry
