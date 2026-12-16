"""Offline tokenizer bridge for the C01 test-input corpus (card C01).

The C01 acceptance criterion requires each sample to carry the *real model*
token IDs, produced by an offline tokenizer (no weight loading / inference).

Primary method
--------------
llama.cpp's ``llama-tokenize`` with ``--ids`` on the model's GGUF. In this build
it runs in vocab-only mode (``vocab_only = 1``, prints ``n_vocab = 248320``),
i.e. it reads only the tokenizer tables from the GGUF header -- it does NOT load
the 35B weights and performs no inference. This is the tokenizer the main model
actually uses (``tokenizer.ggml.model = gpt2``, ``tokenizer.ggml.pre = qwen4``),
so the token IDs are exactly the engine's.

The vocab size (248320) is taken from the B02 modelmap evidence
(``apps/apple-inference/.runs/B02-modelmap/modelmap.json``), where the token
embedding is ``token_embd.weight`` with ``dims=[2048, 248320]``. That same
number is reported live by ``llama-tokenize -v`` as ``n_vocab = 248320``.

Fallback method (only if llama-tokenize is unavailable)
-------------------------------------------------------
A small pure-Python byte-level BPE that reproduces the *GPT-2 byte-level base
alphabet* and then applies the model's merge ranks parsed from the GGUF's
``tokenizer.ggml.merges`` KV. This is a genuine BPE over the real merge table,
not a hand-written approximation. However, it does NOT implement the Qwen4
pre-tokenizer regex, so its output can differ from the real tokenizer for
punctuation/whitespace boundaries. Because of that, any result produced by the
fallback is tagged ``"method": "fallback-bpe"`` in the manifest and the
``tokenizer_method`` field of the data file, and the tests assert the primary
method was used (``assert_tokenizer_method``), so a fallback-only run is
distinguishable and does not silently pass as the engine-accurate result.

Everything here honours the hard rules: no network, no model inference, no GPU,
no installs. If neither llama-tokenize nor a GGUF is reachable, functions raise
``TokenizerError`` rather than fabricating token IDs.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants pinned to the B02 evidence (see module docstring).
# ---------------------------------------------------------------------------
# The GGUF shards that hold the tokenizer tables (shard 0 carries the KV).
DEFAULT_GGUF = Path(
    "/Users/good/local-ai/models/qwen4-35b-a3b-gguf/"
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
)
# Vocab size from B02 modelmap evidence: token_embd dims=[2048, 248320].
N_VOCAB_EXPECTED = 248320

# The llama-tokenize binary actually used (recorded for the evidence log).
LLAMA_TOKENIZE = os.environ.get("C01_LLAMA_TOKENIZE", "llama-tokenize")
LLAMA_TOKENIZE_VERSION = "1.1.1 (build 12977, commit 1579b0254)"


class TokenizerError(RuntimeError):
    """Raised when a real tokenizer cannot be produced (no llama.cpp, no GGUF,
    or parse failure). We never fabricate token IDs."""


# ---------------------------------------------------------------------------
# Primary: llama-tokenize (vocab-only, no weights loaded).
# ---------------------------------------------------------------------------
def _run_llama_tokenize(gguf: Path, texts: Sequence[str]) -> List[List[int]]:
    """Tokenize a batch of texts with llama.cpp in vocab-only mode.

    llama-tokenize reads a prompt from ``-f`` (or ``-p``) and prints one JSON
    array of token IDs per invocation when ``--ids`` is passed. To keep the
    run deterministic and avoid shell-quoting issues with arbitrary unicode, we
    write each text to its own temp file under the given TMPDIR and pass the
    path via ``-f``.
    """
    results: List[List[int]] = []
    with tempfile.TemporaryDirectory(prefix="c01-tok-") as tmp:
        for i, text in enumerate(texts):
            prompt_path = Path(tmp) / f"prompt-{i:04d}.txt"
            # Write UTF-8 exactly; do NOT process escapes (--no-escape) so the
            # bytes we tokenize are the bytes in the corpus.
            prompt_path.write_bytes(text.encode("utf-8"))
            cmd = [
                LLAMA_TOKENIZE,
                "-m", str(gguf),
                "-f", str(prompt_path),
                "--ids",
                "--no-escape",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise TokenizerError(
                    f"llama-tokenize failed (rc={proc.returncode}) for sample {i}: "
                    f"{proc.stderr.strip()[:300]}"
                )
            ids = _parse_ids_output(proc.stdout)
            results.append(ids)
    return results


def _parse_ids_output(stdout: str) -> List[int]:
    """Extract the JSON array of token IDs from llama-tokenize's stdout.

    The last non-empty line is the ``[ ... ]`` array. Earlier lines may carry
    warnings; we parse the first line that starts with ``[`` and parses as a
    JSON list of ints.
    """
    for line in reversed([ln.strip() for ln in stdout.splitlines() if ln.strip()]):
        if line.startswith("[") and line.endswith("]"):
            arr = json.loads(line)
            if isinstance(arr, list) and all(isinstance(x, int) for x in arr):
                return arr
    raise TokenizerError(f"could not parse token IDs from llama-tokenize output: {stdout!r}")


def llama_available() -> bool:
    """True if the llama-tokenize binary can be located on PATH."""
    from shutil import which
    return which(LLAMA_TOKENIZE) is not None


def tokenize_texts(
    texts: Sequence[str],
    gguf: Optional[Path] = None,
) -> Tuple[List[List[int]], Dict[str, str]]:
    """Tokenize ``texts`` with the real model tokenizer.

    Returns ``(list_of_id_lists, meta)`` where ``meta`` records the method and
    version used, so it can be written into the data file and manifest. Raises
    ``TokenizerError`` if the primary method is unavailable (we do NOT fall
    back silently here; callers may opt into the fallback explicitly).
    """
    gguf = gguf or DEFAULT_GGUF
    if not llama_available():
        raise TokenizerError(
            f"llama-tokenize not found on PATH as '{LLAMA_TOKENIZE}'; "
            "real tokenizer unavailable. Set C01_LLAMA_TOKENIZE or use the "
            "explicit fallback path."
        )
    if not Path(gguf).exists():
        raise TokenizerError(f"GGUF not found: {gguf}")
    ids = _run_llama_tokenize(Path(gguf), texts)
    meta = {
        "method": "llama-cpp-llama-tokenize",
        "version": LLAMA_TOKENIZE_VERSION,
        "gguf": str(gguf),
        "n_vocab": N_VOCAB_EXPECTED,
        "load_mode": "vocab_only (no weights loaded, no inference)",
    }
    return ids, meta


def tokenize_one(text: str, gguf: Optional[Path] = None) -> List[int]:
    return tokenize_texts([text], gguf=gguf)[0][0]


# ---------------------------------------------------------------------------
# Fallback: pure-Python byte-level BPE over the real GGUF merge table.
# Used ONLY when llama-tokenize is unavailable, and always tagged as fallback.
# ---------------------------------------------------------------------------
# GPT-2 byte-level base alphabet: maps byte value -> unicode char so that all
# 256 bytes are printable and unique. This is the standard construction.
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _read_gguf_merges_and_tokens(gguf: Path) -> Tuple[List[str], List[str]]:
    """Read ``tokenizer.ggml.tokens`` and ``tokenizer.ggml.merges`` from a GGUF.

    Minimal GGUF v2/v3 reader for the metadata KV section only -- it does not
    touch tensor data. Supports the array-of-string (type 8) and string
    (type 0) value types, which is all the tokenizer tables need.
    """
    data = Path(gguf).read_bytes()
    return _parse_gguf_kv_string_arrays(data, {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"})


def _parse_gguf_kv_string_arrays(
    data: bytes, want: set
) -> Tuple[List[str], List[str]]:
    import struct

    pos = 0

    def rd(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise TokenizerError("GGUF truncated while reading KV")
        b = data[pos:pos + n]
        pos += n
        return b

    magic = rd(4)
    if magic != b"GGUF":
        raise TokenizerError("not a GGUF file")
    version = struct.unpack("<I", rd(4))[0]
    if version not in (2, 3):
        raise TokenizerError(f"unsupported GGUF version {version}")
    n_tensors = struct.unpack("<Q", rd(8))[0]
    n_kv = struct.unpack("<Q", rd(8))[0]

    # We don't need tensor info; skip it. Tensor info layout depends on the
    # gguf type, which we can't parse without the string table. Instead, we
    # scan KV entries by walking them in order; the GGUF spec puts all KV
    # metadata BEFORE the tensor infos, so we can stop once we have what we
    # want without ever reaching the tensor section.
    out: Dict[str, object] = {}
    for _ in range(n_kv):
        key = _rd_gguf_string(rd)
        vtype = struct.unpack("<I", rd(4))[0]
        val = _rd_gguf_value(rd, vtype)
        if key in want:
            out[key] = val
        if out.keys() >= want:
            break
    tokens = out.get("tokenizer.ggml.tokens")
    merges = out.get("tokenizer.ggml.merges")
    if not isinstance(tokens, list) or not isinstance(merges, list):
        raise TokenizerError("GGUF missing tokenizer.ggml.tokens / .merges")
    return tokens, merges


def _rd_gguf_string(rd) -> str:
    import struct
    n = struct.unpack("<Q", rd(8))[0]
    return rd(n).decode("utf-8")


# GGUF metadata value type ids.
_GGUF_UINT8, _GGF_INT8, _GGUF_UINT16, _GGF_INT16 = 0, 1, 2, 3
_GGUF_UINT32, _GGF_INT32, _GGUF_FLOAT32, _GGUF_BOOL = 4, 5, 6, 7
_GGUF_STRING, _GGUF_ARRAY, _GGUF_UINT64, _GGF_INT64, _GGUF_FLOAT64 = 8, 9, 10, 11, 12


def _rd_gguf_value(rd, vtype: int):
    import struct
    if vtype == _GGUF_UINT8:
        return rd(1)[0]
    if vtype == _GGF_INT8:
        return struct.unpack("<b", rd(1))[0]
    if vtype == _GGUF_UINT16:
        return struct.unpack("<H", rd(2))[0]
    if vtype == _GGF_INT16:
        return struct.unpack("<h", rd(2))[0]
    if vtype == _GGUF_UINT32:
        return struct.unpack("<I", rd(4))[0]
    if vtype == _GGF_INT32:
        return struct.unpack("<i", rd(4))[0]
    if vtype == _GGUF_FLOAT32:
        return struct.unpack("<f", rd(4))[0]
    if vtype == _GGUF_BOOL:
        return rd(1)[0] != 0
    if vtype == _GGUF_STRING:
        return _rd_gguf_string(rd)
    if vtype == _GGUF_UINT64:
        return struct.unpack("<Q", rd(8))[0]
    if vtype == _GGF_INT64:
        return struct.unpack("<q", rd(8))[0]
    if vtype == _GGUF_FLOAT64:
        return struct.unpack("<d", rd(8))[0]
    if vtype == _GGUF_ARRAY:
        import struct as _s
        etype = _s.unpack("<I", rd(4))[0]
        n = _s.unpack("<Q", rd(8))[0]
        items = []
        for _ in range(n):
            items.append(_rd_gguf_value(rd, etype))
        return items
    raise TokenizerError(f"unsupported GGUF value type {vtype}")


def _fallback_bpe_tokenize(
    text: str, tokens: List[str], merges: List[str]
) -> List[int]:
    """Byte-level BPE using the real merge ranks; returns token IDs.

    NOTE: no Qwen4 pre-tokenizer regex is applied, so this is a *fallback*
    approximation of boundary behaviour only. It is deterministic and uses the
    model's own vocab + merge table, but is tagged as fallback by callers.
    """
    b2u = _bytes_to_unicode()
    # Build the inverse vocab map: token string -> id, restricted to real vocab.
    tok_to_id = {t: i for i, t in enumerate(tokens)}
    merge_rank = {m: i for i, m in enumerate(merges)}

    # Encode text to the byte-level base alphabet.
    symbols = [b2u[b] for b in text.encode("utf-8")]

    # Standard BPE merge loop.
    while len(symbols) > 1:
        best_rank = None
        best_i = None
        for i in range(len(symbols) - 1):
            pair = symbols[i] + " " + symbols[i + 1]
            r = merge_rank.get(pair)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_i = i
        if best_i is None:
            break
        symbols[best_i] = symbols[best_i] + symbols[best_i + 1]
        del symbols[best_i + 1]

    ids: List[int] = []
    for sym in symbols:
        if sym in tok_to_id:
            ids.append(tok_to_id[sym])
        else:
            raise TokenizerError(
                f"fallback BPE produced unknown token {sym!r}; vocab/merge mismatch"
            )
    return ids


def tokenize_texts_fallback(
    texts: Sequence[str], gguf: Optional[Path] = None
) -> Tuple[List[List[int]], Dict[str, str]]:
    """Fallback tokenizer (see module docstring). Always tagged ``fallback-bpe``.

    Only use when ``llama-tokenize`` is genuinely unavailable. Results are NOT
    identical to the engine tokenizer for punctuation/whitespace boundaries.
    """
    gguf = gguf or DEFAULT_GGUF
    if not Path(gguf).exists():
        raise TokenizerError(f"GGUF not found: {gguf}")
    tokens, merges = _read_gguf_merges_and_tokens(Path(gguf))
    if len(tokens) != N_VOCAB_EXPECTED:
        raise TokenizerError(
            f"GGUF vocab size {len(tokens)} != expected {N_VOCAB_EXPECTED}"
        )
    ids = [_fallback_bpe_tokenize(t, tokens, merges) for t in texts]
    meta = {
        "method": "fallback-bpe",
        "version": "python-fallback-1",
        "gguf": str(gguf),
        "n_vocab": N_VOCAB_EXPECTED,
        "load_mode": "GGUF header KV only (no weights loaded, no inference)",
        "warning": "no Qwen4 pre-tokenizer; boundary results may differ from engine",
    }
    return ids, meta


def sha256_ids(ids: Sequence[int]) -> str:
    """Stable SHA-256 of a token-id sequence (canonical form)."""
    import hashlib
    payload = ",".join(str(int(i)) for i in ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
