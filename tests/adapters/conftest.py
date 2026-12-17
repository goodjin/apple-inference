"""Shared fixtures for the C03 adapter tests.

These tests deliberately do NOT load the real 35B model. The adapter is driven
through a FAKE llama-cli: ``FakeProc`` stands in for ``subprocess.Popen`` and a
per-test temp script emits canned llama-cli-shaped output. This proves the
adapter's logic (command construction, streaming parse, timestamping, error
classification, process cleanup, fingerprint check) without any real inference.

A tiny real-subprocess contract test (``test_real_subprocess_contract``) uses a
trivial local program (NOT the model) to confirm the adapter's real
``subprocess.Popen`` + ``iter(stdout.readline)`` loop actually drives a child
and reaps it -- the integration evidence the fake can't provide.

The repo root is put on sys.path so ``import adapters`` resolves to the
top-level package (mirrors the trick cases/ and tests/test_limits use).
"""
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adapters.llama_cli import AdapterDeps  # noqa: E402,F401  (re-exported for tests)


# A fake llama-cli body. It reads argv from sys.argv[1:] and prints canned
# llama-cli-shaped output. Behaviour is selected by the script name (the
# resolved cli path's basename):
#   fake-ok-*            -> banner + N token lines (one per line) + exit 0
#   fake-noexit-*        -> banner + some token lines, then blocks (never EOF)
#   fake-nonzero-*       -> banner + some token lines, then exit 3
#   fake-startupfail-*   -> exit 127 immediately (so Popen raises FileNotFoundError)
# NOTE: this is a RAW string (r''') on purpose -- the embedded source contains
# "\n" that must reach the generated script literally, not be turned into real
# newlines by Python's own string escaping.
_FAKE_CLI_BODY = r'''#!/usr/bin/env python3
import sys, time

name = sys.argv[0].rsplit("/", 1)[-1]
args = sys.argv[1:]

# --version and --list-devices ALWAYS answer and exit, whatever the generation
# mode. This matches real llama-cli, where these are instant non-generation
# queries; the adapter issues them before every generate().
if "--version" in args:
    sys.stdout.write("version: 1.1.1 (build 12977, commit 1579b0254)\n")
    sys.stdout.write("built with AppleClang 21.0.0.21000401 for Darwin arm64\n")
    sys.stdout.flush()
    sys.exit(0)
if "--list-devices" in args:
    sys.stdout.write("Available devices:\n")
    sys.stdout.write("  BLAS: Accelerate (0 MiB, 0 MiB free)\n")
    sys.stdout.write("  MTL0: Apple M5 Max (110100 MiB, 110099 MiB free)\n")
    sys.stdout.flush()
    sys.exit(0)

# Generation modes (selected by the script name). NB: we do NOT model a
# "binary that fails to start" via the fake (exit 127 before any I/O): that
# path is covered by the which->None test, and a 127-with-stdout would be
# reclassified as a non-zero exit by the adapter. Startup failure is about the
# process never launching, which the fake (a working script) cannot represent.
if "splitchar" in name:
    # C05 defect regression: emit a multi-byte UTF-8 char whose bytes straddle a
    # stdout CHUNK boundary. We flush after the first 2 of a 4-byte emoji so the
    # reader receives a half-character, then the remaining bytes. A strict
    # text-mode decoder would raise UnicodeDecodeError here -> false failure;
    # the incremental decoder must reassemble it into the whole glyph.
    import sys as _sys
    emoji = "😀"  # U+1F600, 4 UTF-8 bytes: f0 9f 98 80
    b = emoji.encode("utf-8")
    _sys.stdout.buffer.write(b"prefix-")
    _sys.stdout.buffer.flush()
    _sys.stdout.buffer.write(b[:2])  # first half of the emoji, flushed alone
    _sys.stdout.flush()
    import time as _time
    _time.sleep(0.2)
    _sys.stdout.buffer.write(b[2:])  # second half completes the char
    _sys.stdout.buffer.write(b"-suffix\n")
    _sys.stdout.buffer.flush()
    _sys.stdout.write("[ Prompt: 14.8 t/s | Generation: 11.6 t/s ]\n")
    _sys.stdout.flush()
    _sys.exit(0)
if "bigstderr" in name:
    # N1 regression: emit a stderr volume far larger than the ~64KB pipe
    # buffer, WHILE slowly trickling stdout. Without a dedicated stderr-drain
    # thread the child would block on its stderr write once the buffer fills,
    # and the adapter's stdout-only reader would see a hang -> false timeout.
    # With the drain in place, the child finishes quickly and exits 0.
    for i in range(4000):  # ~4000 * ~40 bytes = ~160KB on stderr
        sys.stderr.write("X%d: this is a verbose llama-cli stderr line\\n" % i)
    sys.stdout.write("alpha\\n")
    sys.stdout.write("beta\\n")
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(0)
if "nonzero" in name:
    # Realistic banner, then some generated text, then a failure exit.
    sys.stdout.write("\nLoading model...\n\n")
    sys.stdout.write("▄▄ ▄▄\n██ ██\n")  # ASCII-art banner (block glyphs)
    sys.stdout.write("build      : b12977-1579b0254\n")
    sys.stdout.write("model      : fake.gguf\n")
    sys.stdout.write("ftype      : Q4_K - Medium\n")
    sys.stdout.write("available commands:\n")
    sys.stdout.write("  /exit or Ctrl+C     stop or exit\n")
    sys.stdout.write("> hello\n")
    sys.stdout.write("hello\n")
    sys.stdout.write("world\n")
    sys.stdout.flush()
    sys.exit(3)
if "noexit" in name:
    sys.stdout.write("\nLoading model...\n\n")
    sys.stdout.write("▄▄ ▄▄\n██ ██\n")
    sys.stdout.write("build      : b12977-1579b0254\n")
    sys.stdout.write("> hello\n")
    sys.stdout.write("alpha\n")
    sys.stdout.write("beta\n")
    sys.stdout.flush()
    time.sleep(30)  # never reach EOF -> adapter must time out and kill it
    sys.exit(0)

# default "ok" path: realistic banner + N generated text lines + stats line.
# The adapter passes "-n <N>"; find it so the fake emits exactly N tokens.
ntok = 8
if "-n" in args:
    i = args.index("-n")
    if i + 1 < len(args) and args[i + 1].isdigit():
        ntok = max(1, min(16, int(args[i + 1])))
sys.stdout.write("\nLoading model...\n\n")
sys.stdout.write("▄▄ ▄▄\n██ ██\n")  # ASCII-art banner (block glyphs)
sys.stdout.write("build      : b12977-1579b0254\n")
sys.stdout.write("model      : fake.gguf\n")
sys.stdout.write("ftype      : Q4_K - Medium\n")
sys.stdout.write("modalities : text\n")
sys.stdout.write("available commands:\n")
sys.stdout.write("  /exit or Ctrl+C     stop or exit\n")
sys.stdout.write("  /clear              clear the chat history\n")
sys.stdout.write("> hello\n")  # prompt echo (suppressed with --no-display-prompt)
for i in range(ntok):
    sys.stdout.write("tok%d\n" % i)  # generated text
sys.stdout.write("[ Prompt: 14.8 t/s | Generation: 11.6 t/s ]\n")
sys.stdout.write("Exiting...\n")
sys.stdout.flush()
sys.exit(0)
'''


@pytest.fixture
def fake_cli(tmp_path):
    """Write the fake llama-cli and return its (absolute) path. The adapter
    resolves the cli via ``which``; we point ``which`` directly at this path so
    no real binary is consulted."""
    script = tmp_path / "fake-ok-llama-cli"
    script.write_text(_FAKE_CLI_BODY, encoding="utf-8")
    script.chmod(0o755)
    return str(script)


class _Which:
    """Minimal ``which`` replacement: maps the adapter's configured cli name to
    a fixed resolved path, and returns None for the startup-failure probe."""

    def __init__(self, mapping):
        self.mapping = dict(mapping)

    def __call__(self, name):
        return self.mapping.get(name)


@pytest.fixture
def deps_factory(fake_cli, tmp_path):
    """Build AdapterDeps wired to a fake cli.

    ``mode`` selects the fake-cli script name (ok / nonzero / noexit /
    startupfail). ``which`` is patched to resolve the configured cli name to the
    chosen fake script so the real binary is never used.
    """
    script = Path(fake_cli)

    def _make(mode="ok", model_present=True, model=None):
        cli_name = "llama-cli"
        resolved = script.with_name(f"fake-{mode}-llama-cli")
        # Recreate the chosen-mode fake at the resolved name.
        resolved.write_text(_FAKE_CLI_BODY, encoding="utf-8")
        resolved.chmod(0o755)
        model_path = model if model is not None else tmp_path / "model.gguf"
        if model_present:
            model_path.write_bytes(b"GGUFfake")
        return AdapterDeps(
            which=_Which({cli_name: str(resolved)}),
            open_stream=None,  # default: read from proc.stdout
            open_stdout_bytes=None,  # default: read from proc.stdout (bytes)
        ), cli_name, str(model_path)

    return _make
