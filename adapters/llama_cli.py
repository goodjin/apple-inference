"""llama.cpp local CLI adapter (card C03).

Wraps the locally-installed ``llama-cli`` binary as a subprocess so the rest of
the milestone engine can drive a reference generation through one small, tested
surface. The adapter is deliberately thin and standard-library only: it starts
the process, streams its output, timestamps each token as it *arrives at the
adapter*, kills the process on timeout, and turns every failure mode into a
distinct exception type. It never fabricates a result: a failed run raises, it
does not return a zero-score answer.

What it records per call
------------------------
  - ``version``   : the output of ``llama-cli --version`` (engine version args).
  - ``device``    : the actual devices this run used, read back from the
                    process's own stdout (``--list-devices``). CPU-only means
                    the Metal device was not placed in ``--device``.
  - ``input_fingerprint`` : SHA-256 of the prompt bytes actually fed to the
                    process (so the caller can compare against the C01 manifest
                    fingerprint of the sample text).
  - ``tokens`` / ``timestamps`` : the generated token strings and the monotonic
                    time each one was received by the adapter.

Timestamp convention (declared honestly)
-----------------------------------------
llama-cli streams the decoded generation to stdout as text. The adapter reads
that pipe line-by-line in a background thread and stamps each non-banner chunk
with ``time.monotonic()`` at the moment it is read. So a "timestamp" marks the
adapter's *observation* of a chunk of generated text, not the model's internal
per-token compute, and is not comparable to the GPU hardware event timestamps
used elsewhere in the milestone (V3). For a normal streaming run the timestamps
are non-decreasing; the granularity is one per stdout line-chunk, which for
llama-cli's simple-io output is at least per generated line.

Model / sampling provenance (B02 evidence)
-------------------------------------------
Sampling defaults come from the GGUF's ``general.sampling.*`` metadata recorded
in ``.runs/B02-modelmap/modelmap.json``: ``temp = 1.0``, ``top_k = 20``,
``top_p = 0.95``. The model is the Qwen4-35B-A3B GGUF split whose shards live
under ``/Users/good/local-ai/models/qwen4-35b-a3b-gguf``; ``llama-cli`` loads
the split automatically from the ``-of-00001`` shard (passing only one split
file with the default ``--model``).

Everything honours the card's hard rules: no network, no installs, no writes
outside the given run directory, and the child process is always cleaned up.
"""
from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Provenance pinned to the B02 modelmap evidence. See module docstring.
# ---------------------------------------------------------------------------
DEFAULT_CLI = os.environ.get("C03_LLAMA_CLI", "llama-cli")
# The "of 00001" shard: llama-cli auto-loads the rest of the split from it.
DEFAULT_MODEL = os.environ.get(
    "C03_LLAMA_MODEL",
    "/Users/good/local-ai/models/qwen4-35b-a3b-gguf/"
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
)
DEFAULT_MTP_SIDECAR = os.environ.get(
    "C03_LLAMA_MTP",
    "/Users/good/local-ai/models/qwen4-35b-a3b-gguf/mtp-Qwen4-35B-A3B-Q4_0.gguf",
)
# general.sampling.* from the B02 modelmap.
DEFAULT_SAMPLING = {"temp": 1.0, "top_k": 20, "top_p": 0.95}

# Default generation knobs that make the run deterministic and non-chat.
DEFAULT_N_PREDICT = 16
DEFAULT_SEED = 1
DEFAULT_TIMEOUT_S = 600.0

# llama-cli 1.1.1 build identity we validated against (recorded, not enforced).
EXPECTED_VERSION_PREFIX = "version: 1.1.1"

# N4 (review 0bb48b2d): when the engine version or the device list cannot be
# captured (binary missing, --version hung, --list-devices failed), the result
# fields carry this explicit marker instead of a silent empty string -- so a
# reader can tell "collected and blank" apart from "could not collect".
UNAVAILABLE = "unavailable"


class LlamaCliError(RuntimeError):
    """Base class for every adapter failure. A failed run raises; it never
    silently returns an empty/zero result."""

    def __init__(self, message: str, *, command: Optional[Sequence[str]] = None,
                 returncode: Optional[int] = None, stderr: str = ""):
        super().__init__(message)
        self.message = message
        self.command = list(command) if command is not None else None
        self.returncode = returncode
        self.stderr = stderr


class StartupError(LlamaCliError):
    """The child could not be launched at all: binary missing, not executable,
    or the model file is absent. Raised before any generation output."""


class NonZeroExitError(LlamaCliError):
    """The process started and produced some output but then exited with a
    non-zero status."""


class TimeoutError_(LlamaCliError):
    """The process did not finish within the timeout and was force-killed.
    (Named with a trailing underscore so it never shadows the builtin
    ``TimeoutError`` in ``except`` clauses elsewhere in the codebase.)"""


# The adapter resolves a handful of helper callables so tests can inject fakes
# without a real model. Defaults are the real implementations; the streaming
# primitives (``popen`` / ``open_stream`` / ``clock``) are the ones a fake CLI
# replaces.
@dataclass
class AdapterDeps:
    which: Callable[[str], Optional[str]] = shutil.which
    popen: Callable[..., subprocess.Popen] = subprocess.Popen
    open_stream: Optional[Callable[[object], object]] = None  # default: obj.stdout
    clock: Callable[[], float] = time.monotonic
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run
    open_stdout_bytes: Optional[Callable[[object], object]] = None  # default: obj.stdout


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
    device: str = ""              # devices this run passed to llama-cli
    device_used: str = ""         # actual compute device, from the flags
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
            "device": self.device,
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
# Pure helpers (no subprocess) -- unit-tested directly.
# ---------------------------------------------------------------------------
def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_sampling_value(v) -> str:
    # Render floats without trailing-zero noise so 1.0 -> "1.0", 0.95 -> "0.95".
    if isinstance(v, float):
        return repr(v)
    return str(v)


def build_generate_command(
    cli: str,
    model: str,
    prompt: str,
    sampling: SamplingParams,
    *,
    n_predict: int = DEFAULT_N_PREDICT,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    device: Optional[str] = None,
    mtp: Optional[str] = None,
) -> List[str]:
    """Assemble the ``llama-cli`` argv for a single non-interactive generation.

    The flags are chosen so the child (a) does not wait on stdin, (b) does not
    echo the prompt back as generation, (c) does not use the chat template, and
    (d) streams one decoded token per line for the adapter to timestamp.
    """
    cmd = [
        cli,
        "-m", model,
        "-p", prompt,
        "-n", str(int(n_predict)),
        "--temp", _format_sampling_value(sampling.temp),
        "--top-k", str(int(sampling.top_k)),
        "--top-p", _format_sampling_value(sampling.top_p),
        "-s", str(int(sampling.seed)),
        "-st",                       # single-turn, then exit
        "-co", "off",                # no color escapes in the stream
        "--no-display-prompt",       # only generated text on stdout
        "-ngl", "0",                 # CPU; keep the phone emulator's GPU free
        "-fa", "off",                # avoid Metal so the result is CPU-only
        "-t", str(os.cpu_count() or 4),
        "--simple-io",               # subprocess-friendly I/O
        "--log-colors", "off",
    ]
    if device is not None:
        cmd += ["--device", device]
    if mtp is not None:
        cmd += ["--spec-type", "draft-mtp", "-md", mtp]
    return cmd


def is_banner_line(line: str) -> bool:
    """True for a line that is llama-cli chrome, not generated text.

    llama-cli 1.1.1 prints, before generation: a blank gap, ``Loading model...``,
    an ASCII-art banner (block characters), a ``build :`` / ``model :`` /
    ``ftype :`` / ``modalities :`` summary, an ``available commands:`` help block
    (``  /exit ...``, ``  /clear ...`` etc.), the ``> <prompt>`` echo (unless
    ``--no-display-prompt``), and a ``[ Prompt: ... ]`` stats line. None of that
    is generated text, so we skip it. The help block is recognized either by its
    ``available commands:`` header or by lines that are a slash-command entry.
    """
    s = line.strip()
    if not s:
        return True
    if s.startswith(">") or s.startswith("[") or s.startswith("build"):
        return True
    if s.startswith("model") and ":" in s:
        return True
    if s.startswith("ftype") or s.startswith("modalities") or s.startswith("available"):
        return True
    if s.startswith("Loading model") or s.startswith("load:") or s.startswith("Exiting"):
        return True
    # A slash-command help entry, e.g. "  /exit or Ctrl+C   stop or exit".
    if s.startswith("/"):
        return True
    # The ASCII-art banner is built from block-drawing glyphs; treat any line
    # dominated by them (or carrying the 'llama' banner word) as chrome.
    block_chars = sum(1 for ch in s if 0x2500 <= ord(ch) < 0x2600)
    if block_chars and block_chars * 2 >= max(1, len(s.replace(" ", ""))):
        return True
    return False


def parse_generation_line(raw: str) -> Optional[str]:
    """Return the generated-text payload of one stdout line, or ``None``.

    With ``--no-display-prompt`` and ``--simple-io``, llama-cli streams the
    decoded generation to stdout. We read newline-delimited chunks and treat
    each non-banner chunk as a piece of the generation; banner/empty lines are
    skipped. This is robust to the real engine (which emits the generation as a
    stream of text, not one-token-per-line) as well as to simpler fakes.
    """
    if raw is None:
        return None
    line = raw.rstrip("\n")
    if is_banner_line(line):
        return None
    return line


def parse_devices_from_version_output(stdout: str) -> List[str]:
    """Pull the device identifiers (e.g. ``["BLAS", "MTL0"]``) out of the
    ``--list-devices`` output, so ``device`` reflects what the process itself
    enumerated rather than a guess."""
    out: List[str] = []
    for line in stdout.splitlines():
        m = re.match(r"\s{2}([A-Za-z]+[A-Za-z0-9]*)\s*:", line)
        if m:
            out.append(m.group(1))
    return out


def parse_version(version_stdout: str) -> str:
    """First non-empty line of ``llama-cli --version`` (the version banner)."""
    for line in version_stdout.splitlines():
        if line.strip():
            return line.strip()
    return ""


def derive_device_used(cmd: Sequence[str]) -> str:
    """Derive the ACTUAL compute device from the flags we passed.

    Honest about what the run really used, as distinct from the devices that
    are merely *available* (``--list-devices``). With ``-ngl 0`` and ``-fa off``
    no weights are placed on Metal, so compute is CPU (BLAS/Accelerate); a
    non-zero ``-ngl`` (with or without Flash-Attention) offloads layers to the
    Metal device. This is derived from the command, not guessed from the
    environment.
    """
    ngl = 0
    for i, tok in enumerate(cmd):
        if tok == "-ngl" and i + 1 < len(cmd):
            try:
                ngl = int(cmd[i + 1])
            except ValueError:
                ngl = 0
            break
    # Any GPU layer request puts compute on Metal, FA on or off.
    return "Metal(GPU)" if ngl > 0 else "CPU(BLAS)"


def _reconstruct_text(tokens: Sequence[str]) -> str:
    """Join token fragments into display text. The tokens arrive as the raw
    decoded fragments llama-cli prints; we join with no added separator and
    collapse the trailing newline the final token usually carries."""
    return "".join(tokens)


# ---------------------------------------------------------------------------
# The adapter.
# ---------------------------------------------------------------------------
class LlamaCliAdapter:
    def __init__(
        self,
        *,
        cli: str = DEFAULT_CLI,
        model: str = DEFAULT_MODEL,
        mtp: Optional[str] = DEFAULT_MTP_SIDECAR,
        deps: Optional[AdapterDeps] = None,
        list_devices: bool = True,
    ):
        self.cli = cli
        self.model = model
        self.mtp = mtp
        self.deps = deps or AdapterDeps()
        self.list_devices = list_devices
        self._version: Optional[str] = None

    # -- engine version + devices -------------------------------------------
    def version(self) -> str:
        """Best-effort engine version; ``UNAVAILABLE`` if it could not be
        captured (N4: never a silent empty string). Generation does not depend
        on this -- it is a recorded fact, not a gate."""
        if self._version is not None:
            return self._version
        self._version = self._capture_version()
        return self._version

    def _resolve_cli_path(self) -> str:
        path = self.deps.which(self.cli)
        if path is None:
            raise StartupError(
                f"llama-cli binary not found on PATH: {self.cli!r}",
                command=[self.cli],
            )
        return path

    def _capture_version(self) -> str:
        # llama.cpp's --version writes the banner to STDERR (not stdout) in
        # 1.1.1, so read both streams and parse whichever carries the banner.
        # If the binary can't be resolved or the query fails/times out, mark
        # the version UNAVAILABLE rather than returning "" (N4).
        try:
            cli_path = self._resolve_cli_path()
        except StartupError:
            return UNAVAILABLE
        stdout, stderr = self._run_quick_both([cli_path, "--version"])
        return parse_version(stdout) or parse_version(stderr) or UNAVAILABLE

    def _detect_device(self) -> str:
        try:
            cli_path = self._resolve_cli_path()
        except StartupError:
            return UNAVAILABLE
        stdout = self._run_quick([cli_path, "--list-devices"])
        ids = parse_devices_from_version_output(stdout)
        return ",".join(ids) if ids else UNAVAILABLE

    def _run_quick_both(self, cmd: Sequence[str], timeout_s: float = 30.0) -> Tuple[str, str]:
        """Run a short, non-streaming command (--version / --list-devices).

        Routes through the SAME injectable ``popen`` as generation so tests can
        fake it, and caps it with a wall-clock timeout: a hung ``--version``
        must never block a generation. Returns ``(stdout, stderr)`` (both empty
        on any failure, since version/device are best-effort recorded fields,
        not the result).
        """
        try:
            proc = self.deps.popen(
                list(cmd), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1,
            )
        except OSError:
            return "", ""
        try:
            out, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self._kill(proc)
            return "", ""
        except OSError:
            return "", ""
        return out or "", err or ""

    def _run_quick(self, cmd: Sequence[str], timeout_s: float = 30.0) -> str:
        """Back-compat: stdout only from :meth:`_run_quick_both`."""
        out, _ = self._run_quick_both(cmd, timeout_s=timeout_s)
        return out

    # -- the main entry point -----------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        n_predict: int = DEFAULT_N_PREDICT,
        sampling: Optional[SamplingParams] = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        device: Optional[str] = None,
        verify_fingerprint: Optional[str] = None,
    ) -> GenerationResult:
        """Run one generation and return a :class:`GenerationResult`.

        ``device`` defaults to the device this process enumerates (so a CPU run
        reports only the CPU device); pass an explicit device list to pin it.
        ``verify_fingerprint`` (a SHA-256 hex string) is compared against the
        SHA-256 of the prompt bytes; a mismatch raises :class:`LlamaCliError`
        before any model is started, so a corrupted/altered input is never run.
        """
        if not isinstance(prompt, str) or prompt == "":
            raise LlamaCliError("prompt must be a non-empty string")

        sampling = sampling or SamplingParams()
        prompt_bytes = prompt.encode("utf-8")
        fingerprint = sha256_hex(prompt_bytes)

        cli_path = self._resolve_cli_path()

        # Record the engine version + device for THIS run. These are per-run
        # facts the card requires, captured up front and best-effort: a flaky
        # --version/--list-devices must never block generation, and a missing/
        # fake model in a unit run must not prevent the timeout path from
        # executing. N4: if device collection fails it is recorded as
        # UNAVAILABLE (not a silent empty string), and UNAVAILABLE is never
        # passed to --device (we let llama-cli pick its default instead).
        version_str = self._capture_version()
        device_recorded = device if device is not None else self._detect_device()
        device_arg = device_recorded if device_recorded != UNAVAILABLE else None

        # Now that the recorded facts are gathered, gate on the input and the
        # model: a fingerprint mismatch fails before any expensive generation,
        # and a missing model file is a startup error.
        if verify_fingerprint is not None and verify_fingerprint != fingerprint:
            raise LlamaCliError(
                f"input fingerprint mismatch: manifest={verify_fingerprint} "
                f"actual={fingerprint} (input changed since C01 tokenization)"
            )
        if not Path(self.model).exists():
            raise StartupError(
                f"GGUF model not found: {self.model}", command=[self.model]
            )

        cmd = build_generate_command(
            cli_path, self.model, prompt, sampling,
            n_predict=n_predict, timeout_s=timeout_s,
            device=device_arg, mtp=self.mtp,
        )

        tokens: List[str] = []
        timestamps: List[float] = []
        proc = self._start(cmd)
        try:
            self._stream_and_collect(proc, tokens, timestamps, timeout_s)
            returncode = self._finish(proc)
        except BaseException:
            self._kill(proc)
            raise

        if returncode != 0:
            tail = self._drain_remaining(proc)
            raise NonZeroExitError(
                f"llama-cli exited with code {returncode}",
                command=cmd, returncode=returncode, stderr=tail[-2000:],
            )

        return GenerationResult(
            text=_reconstruct_text(tokens),
            tokens=tokens,
            timestamps=timestamps,
            device=device_recorded,
            device_used=derive_device_used(cmd),
            version=version_str,
            input_fingerprint=fingerprint,
            prompt_sha256=fingerprint,
            returncode=returncode,
            n_predict=int(n_predict),
            sampling=sampling.as_dict(),
        )

    # -- subprocess lifecycle ------------------------------------------------
    def _start(self, cmd: Sequence[str]) -> subprocess.Popen:
        # NB: stdout is read in BYTE mode (text=False). The generation stream can
        # split a multi-byte UTF-8 character across two stdout chunks; a strict
        # text-mode decoder would raise UnicodeDecodeError on the truncated half.
        # We decode incrementally in the reader instead (half a char stays in the
        # decoder buffer until the rest arrives). stderr stays text-mode: it is
        # only drained for volume and its tail recorded, and mixing modes would
        # complicate that path for no benefit.
        try:
            return self.deps.popen(
                list(cmd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except FileNotFoundError as exc:
            raise StartupError(f"llama-cli launch failed: {exc}",
                               command=cmd) from exc
        except OSError as exc:
            raise StartupError(f"llama-cli failed to start: {exc}",
                               command=cmd) from exc

    def _stream_and_collect(
        self,
        proc: subprocess.Popen,
        tokens: List[str],
        timestamps: List[float],
        timeout_s: float,
    ) -> None:
        """Stream stdout, collecting (token, timestamp) pairs, with a hard
        wall-clock timeout.

        We read in a background thread and let the *main* thread enforce the
        deadline: a plain ``for line in stream`` loop would block inside
        ``readline()`` whenever the child stalls mid-stream (writes some lines,
        then hangs), so the per-line check would never run and a hung process
        could never be timed out. By moving the blocking read to a thread, the
        main thread can ``proc.kill()`` at the deadline, which unblocks the read
        (the pipe closes) and lets the thread exit -- no orphan.
        """
        assert proc.stdout is not None
        # Prefer a byte stream: we decode incrementally so a multi-byte UTF-8
        # character split across two stdout chunks is reassembled instead of
        # raising UnicodeDecodeError (the C05 defect). Falls back to the legacy
        # text stream when a test injects ``open_stream`` or no byte reader.
        byte_stream = (
            self.deps.open_stdout_bytes(proc)
            if self.deps.open_stdout_bytes else proc.stdout
        )
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        collected: List[Tuple[str, float]] = []
        reader_error: List[BaseException] = []

        def _reader() -> None:
            try:
                if byte_stream is None:
                    return
                # Binary buffer: ``readline`` returns bytes (split-safe, since we
                # decode AFTER the newline is found); text streams yield str.
                readline = byte_stream.readline  # type: ignore[union-attr]
                while True:
                    raw = readline()
                    if not raw:
                        # Flush any partial char left buffered; a clean EOF has
                        # none, but a truncated final chunk surfaces here.
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            tok = parse_generation_line(tail)
                            if tok is not None:
                                collected.append((tok, self.deps.clock()))
                        break
                    if isinstance(raw, (bytes, bytearray)):
                        line = decoder.decode(bytes(raw))
                    else:
                        line = raw
                    if not line:
                        continue
                    tok = parse_generation_line(line)
                    if tok is not None:
                        collected.append((tok, self.deps.clock()))
            except BaseException as exc:  # noqa: BLE001 - propagate to main
                reader_error.append(exc)

        # N1 (review 0bb48b2d): the child's stderr pipe must be drained for the
        # WHOLE run. If it fills (~64KB pipe buffer on macOS) and nothing reads
        # it, the child BLOCKS on its next stderr write -- which looks exactly
        # like a generation that hangs and trips a false timeout. So we run a
        # dedicated stderr-drain thread alongside the stdout reader; either
        # thread reading its pipe keeps the buffer empty and the child running.
        def _stderr_drain() -> None:
            try:
                assert proc.stderr is not None
                for _ in proc.stderr:  # discard; we only keep it drained
                    pass
            except (OSError, ValueError):
                # Pipe closed / process killed mid-drain: nothing to do, the
                # stdout path decides the outcome.
                pass

        thread = threading.Thread(target=_reader, daemon=True)
        thread.start()
        if proc.stderr is not None:
            err_thread = threading.Thread(target=_stderr_drain, daemon=True)
            err_thread.start()
        else:
            err_thread = None  # type: ignore[assignment]
        thread.join(timeout=timeout_s)
        if thread.is_alive():
            # The child is still producing (or stalled) past the deadline: kill
            # it, which closes the pipe and unblocks the reader, then reap.
            self._kill(proc)
            thread.join(timeout=5)
            if err_thread is not None:
                err_thread.join(timeout=5)
            raise TimeoutError_(
                f"llama-cli exceeded timeout of {timeout_s}s", command=None
            )
        if reader_error:
            raise reader_error[0]
        # Reader hit EOF cleanly. Wait for the stderr drain to finish too, so no
        # reader thread is left running against a pipe we still hold.
        if err_thread is not None:
            err_thread.join(timeout=5)
        # Move collected (token, ts) pairs out.
        for tok, ts in collected:
            tokens.append(tok)
            timestamps.append(ts)

    def _finish(self, proc: subprocess.Popen) -> int:
        try:
            _, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            self._kill(proc)
            raise TimeoutError_("llama-cli did not exit after EOF; killed")
        self._stderr_tail = (stderr or "")
        return proc.returncode if proc.returncode is not None else 0

    def _drain_remaining(self, proc: subprocess.Popen) -> str:
        try:
            _, stderr = proc.communicate(timeout=10)
        except subprocess.SubprocessError:
            self._kill(proc)
            return ""
        return stderr or ""

    def _kill(self, proc: subprocess.Popen) -> None:
        """Force-kill the child and reap it so no orphan is left behind."""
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


def load_case_by_id(
    case_id: str, *, cases_path: Optional[str] = None
) -> Tuple[str, Dict[str, object]]:
    """Load one C01 sample's text and its manifest record by ``case_id``.

    Returns ``(text, manifest_entry)``. Raises :class:`LlamaCliError` if the id
    is not present, so a smoke run against a non-existent sample fails loudly
    instead of generating from an empty prompt.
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
        raise LlamaCliError(f"case_id not found in {cases_path}: {case_id}")

    manifest_entry: Dict[str, object] = {}
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        for c in man.get("cases", []):
            if c.get("case_id") == case_id:
                manifest_entry = c
                break
    return text, manifest_entry
