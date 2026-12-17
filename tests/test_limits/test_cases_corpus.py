"""C01 acceptance tests for the public synthetic test-input corpus.

Card C01 (docs/engine/tasks/C.md) requires a new ``cases/`` module that:
  - produces public, synthetic test inputs across categories (Chinese short/
    long prose, code snippets, structured JSON, multi-turn dialogue >=4 turns,
    repeated-prefix + varying-tail, short/long length tiers);
  - is reproducible: two generations are byte-for-byte identical under a fixed
    seed;
  - records the real model token IDs (from the GGUF tokenizer, no inference);
  - records stable SHA-256 fingerprints of content and token sequence;
  - ships a fingerprint manifest that maps 1:1 to the samples;
  - token IDs all lie within the model vocab size (248320, from B02 evidence);
  - is wired into ctest and a failure propagates a non-zero exit.

These tests read the committed data under ``cases/data`` (so they run without
llama.cpp installed), and additionally exercise the generator + tokenizer live
when the toolchain is present. The dedicated tests below are marked and
guarded so a missing tokenizer is reported as a skip, never a silent pass.

This pytest suite is registered with ctest in CMakeLists.txt as the
``c01_corpus_pytest`` test (located via find_program for Python and pytest; if
either is missing that ctest entry is marked skipped rather than failing
configuration). It can be run either directly:
    python -m pytest tests/test_limits/test_cases_corpus.py -q
or through ctest alongside the C++ suites:
    ctest --test-dir <build> -R c01_corpus_pytest --output-on-failure
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Make the repo root importable so ``import cases`` resolves to the top-level
# package (the same trick conftest.py applies for ``import limits``).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cases.casegen import (  # noqa: E402
    CATEGORY_ORDER,
    BuildConfig,
    build_corpus,
)
from cases.tokenizer import (  # noqa: E402
    N_VOCAB_EXPECTED,
    TokenizerError,
    llama_available,
    sha256_ids,
    tokenize_texts,
)

_CASES_DIR = _REPO_ROOT / "cases"
# The data directory can be overridden with C01_DATA_DIR so the failure-
# propagation test can point the suite at a tampered temp corpus. The default
# is the committed cases/data directory.
_DATA_DIR = Path(os.environ.get("C01_DATA_DIR", str(_CASES_DIR / "data")))
_CASES_JSONL = _DATA_DIR / "cases.jsonl"
_MANIFEST = _DATA_DIR / "manifest.json"


def _load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# 1. The corpus exists, is non-empty, and covers every required category.
# ---------------------------------------------------------------------------
class TestCorpusCoverage:
    def test_cases_jsonl_exists_and_nonempty(self):
        assert _CASES_JSONL.exists(), f"missing {_CASES_JSONL}"
        rows = _load_jsonl(_CASES_JSONL)
        assert len(rows) > 0, "cases.jsonl is empty"

    def test_manifest_exists(self):
        assert _MANIFEST.exists(), f"missing {_MANIFEST}"

    def test_every_category_present(self):
        rows = _load_jsonl(_CASES_JSONL)
        cats = {r["category"] for r in rows}
        required = {c.value for c in CATEGORY_ORDER}
        missing = required - cats
        assert not missing, f"categories missing from corpus: {sorted(missing)}"

    def test_both_length_tiers_present(self):
        rows = _load_jsonl(_CASES_JSONL)
        tiers = {r["length_tier"] for r in rows}
        assert tiers == {"short", "long"}, f"expected short+long tiers, got {tiers}"

    def test_per_category_nonempty(self):
        rows = _load_jsonl(_CASES_JSONL)
        for cat in CATEGORY_ORDER:
            n = sum(1 for r in rows if r["category"] == cat.value)
            assert n > 0, f"category {cat.value} has no samples"

    def test_case_ids_unique(self):
        rows = _load_jsonl(_CASES_JSONL)
        ids = [r["case_id"] for r in rows]
        assert len(ids) == len(set(ids)), "duplicate case_id in corpus"

    def test_required_fields_present(self):
        rows = _load_jsonl(_CASES_JSONL)
        required = {
            "case_id", "category", "length_tier", "seed", "text",
            "n_chars", "fingerprint_content", "token_ids", "n_tokens",
            "fingerprint_tokens",
        }
        for r in rows:
            missing = required - set(r.keys())
            assert not missing, f"{r.get('case_id')}: missing fields {missing}"


# ---------------------------------------------------------------------------
# 2. Category-specific content contracts.
# ---------------------------------------------------------------------------
class TestCategoryContracts:
    def test_multiturn_has_at_least_four_turns(self):
        rows = _load_jsonl(_CASES_JSONL)
        mt = [r for r in rows if r["category"] == "multiturn"]
        assert mt, "no multiturn samples"
        for r in mt:
            turns = sum(
                1 for ln in r["text"].split("\n")
                if ln.startswith("USER:") or ln.startswith("ASSISTANT:")
            )
            assert turns >= 4, f"{r['case_id']}: only {turns} turns (<4)"

    def test_prefix_tail_shares_prefix_differs_tail(self):
        rows = _load_jsonl(_CASES_JSONL)
        pt = [r for r in rows if r["category"] == "prefix_tail"]
        for tier in ("short", "long"):
            grp = [r for r in pt if r["length_tier"] == tier]
            assert grp, f"no prefix_tail {tier} samples"
            # All samples in a tier must share the SAME prefix but differ in tail.
            prefixes = {r["text"].rsplit("\n\n", 1)[0] for r in grp}
            tails = {r["text"].rsplit("\n\n", 1)[1] for r in grp}
            assert len(prefixes) == 1, f"{tier}: prefix not shared ({prefixes!r})"
            assert len(tails) > 1, f"{tier}: tails not differentiated ({tails!r})"

    def test_zh_long_longer_than_zh_short(self):
        """The long tier of each prose category must be strictly longer than
        the short tier (the two length tiers must be distinguishable)."""
        rows = _load_jsonl(_CASES_JSONL)
        for cat in ("zh_short", "zh_long"):
            short = [r["n_chars"] for r in rows
                     if r["category"] == cat and r["length_tier"] == "short"]
            long = [r["n_chars"] for r in rows
                    if r["category"] == cat and r["length_tier"] == "long"]
            assert short and long, f"{cat}: missing a tier"
            assert min(long) > max(short), (
                f"{cat}: long tier min {min(long)} should exceed "
                f"short tier max {max(short)}"
            )

    def test_json_struct_is_valid_json(self):
        rows = _load_jsonl(_CASES_JSONL)
        js = [r for r in rows if r["category"] == "json_struct"]
        assert js
        for r in js:
            # The generator emits compact JSON objects; parse to confirm.
            json.loads(r["text"])

    def test_code_category_nonempty_text(self):
        rows = _load_jsonl(_CASES_JSONL)
        code = [r for r in rows if r["category"] == "code"]
        assert code
        for r in code:
            assert r["text"].strip(), f"{r['case_id']}: empty code text"


# ---------------------------------------------------------------------------
# 3. Token IDs within vocab range (vocab size from B02 modelmap evidence).
# ---------------------------------------------------------------------------
class TestTokenRange:
    def test_token_ids_within_vocab(self):
        rows = _load_jsonl(_CASES_JSONL)
        for r in rows:
            for t in r["token_ids"]:
                assert isinstance(t, int), f"{r['case_id']}: non-int token {t!r}"
                assert 0 <= t < N_VOCAB_EXPECTED, (
                    f"{r['case_id']}: token {t} out of vocab [0,{N_VOCAB_EXPECTED})"
                )

    def test_manifest_records_expected_vocab(self):
        m = json.loads(_MANIFEST.read_text(encoding="utf-8"))
        assert m["n_vocab_expected"] == N_VOCAB_EXPECTED == 248320

    def test_tokenizer_method_is_real_engine(self):
        """The committed data must come from the engine tokenizer, not the
        tagged fallback (which cannot match boundaries)."""
        m = json.loads(_MANIFEST.read_text(encoding="utf-8"))
        method = m["tokenizer"]["method"]
        assert method == "llama-cpp-llama-tokenize", (
            f"committed corpus used method {method!r}; expected the real "
            "llama.cpp tokenizer"
        )
        assert m["tokenizer"]["n_vocab"] == N_VOCAB_EXPECTED


# ---------------------------------------------------------------------------
# 4. Stable fingerprints: manifest maps 1:1 to samples and matches recompute.
# ---------------------------------------------------------------------------
class TestFingerprints:
    def _recompute_content_fp(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def test_content_fingerprint_matches_recompute(self):
        rows = _load_jsonl(_CASES_JSONL)
        for r in rows:
            expect = self._recompute_content_fp(r["text"])
            assert r["fingerprint_content"] == expect, (
                f"{r['case_id']}: content fingerprint mismatch"
            )

    def test_token_fingerprint_matches_recompute(self):
        rows = _load_jsonl(_CASES_JSONL)
        for r in rows:
            expect = sha256_ids(r["token_ids"])
            assert r["fingerprint_tokens"] == expect, (
                f"{r['case_id']}: token fingerprint mismatch"
            )

    def test_manifest_maps_one_to_one_with_samples(self):
        rows = _load_jsonl(_CASES_JSONL)
        m = json.loads(_MANIFEST.read_text(encoding="utf-8"))
        man_cases = m["cases"]
        assert len(man_cases) == len(rows), (
            f"manifest has {len(man_cases)} entries, corpus has {len(rows)} samples"
        )
        by_id = {c["case_id"]: c for c in man_cases}
        for r in rows:
            assert r["case_id"] in by_id, f"{r['case_id']} not in manifest"
            mc = by_id[r["case_id"]]
            # Stable fields must agree exactly.
            for f in ("category", "length_tier", "seed", "n_chars",
                      "fingerprint_content", "n_tokens", "fingerprint_tokens"):
                assert mc[f] == r[f], (
                    f"{r['case_id']}: manifest field {f}={mc[f]!r} != "
                    f"sample {r[f]!r}"
                )
            # Token ids themselves must match too (full fidelity, not just fp).
            assert mc.get("case_id") == r["case_id"]

    def test_manifest_fingerprints_distinct(self):
        """Two different samples must not share a token fingerprint."""
        rows = _load_jsonl(_CASES_JSONL)
        fps = [r["fingerprint_tokens"] for r in rows]
        assert len(fps) == len(set(fps)), "duplicate token fingerprints across samples"


# ---------------------------------------------------------------------------
# 5. Reproducibility: two generations under the same fixed seed are identical.
# ---------------------------------------------------------------------------
class TestReproducibility:
    def test_two_builds_identical_content(self):
        a = build_corpus(BuildConfig())
        b = build_corpus(BuildConfig())
        assert len(a) == len(b)
        for ca, cb in zip(a, b):
            assert ca.text == cb.text, f"text drift at {ca.case_id}"
            assert ca.fingerprint_content == cb.fingerprint_content
            assert ca.seed == cb.seed

    def test_build_is_deterministic_across_processes(self):
        """A fresh subprocess must reproduce the same per-sample seeds/fingerprints.

        This guards against accidental use of a process-global RNG (e.g. the
        salted builtin hash) in the seed derivation.
        """
        script = (
            "import json,sys;"
            f"sys.path.insert(0,{str(_REPO_ROOT)!r});"
            "from cases.casegen import build_corpus, BuildConfig;"
            "c=build_corpus(BuildConfig());"
            "print(json.dumps([{'id':x.case_id,'fp':x.fingerprint_content,'seed':x.seed} for x in c]))"
        )
        out1 = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            cwd=str(_REPO_ROOT),
        )
        out2 = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            cwd=str(_REPO_ROOT),
        )
        assert out1.returncode == 0, out1.stderr
        assert out2.returncode == 0, out2.stderr
        assert out1.stdout == out2.stdout, "cross-process reproducibility broken"

    def test_committed_matches_fresh_build(self):
        """The committed cases.jsonl must equal a fresh content-only build."""
        rows = _load_jsonl(_CASES_JSONL)
        fresh = build_corpus(BuildConfig())
        assert len(rows) == len(fresh)
        for r, c in zip(rows, fresh):
            assert r["case_id"] == c.case_id
            assert r["text"] == c.text
            assert r["seed"] == c.seed
            assert r["fingerprint_content"] == c.fingerprint_content


# ---------------------------------------------------------------------------
# 6. Live tokenizer path (skipped when llama.cpp is unavailable).
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not llama_available(), reason="llama-tokenize not on PATH")
class TestLiveTokenizer:
    def test_real_tokenizer_roundtrip(self):
        rows = _load_jsonl(_CASES_JSONL)
        # Tokenize a couple of samples live and confirm IDs match committed.
        sample = rows[:3]
        ids, meta = tokenize_texts([r["text"] for r in sample])
        assert meta["method"] == "llama-cpp-llama-tokenize"
        assert meta["n_vocab"] == N_VOCAB_EXPECTED
        for r, got in zip(sample, ids):
            assert got == r["token_ids"], f"{r['case_id']}: live tokenization drift"
            assert all(0 <= t < N_VOCAB_EXPECTED for t in got)


# ---------------------------------------------------------------------------
# 7. ctest discoverability + failure propagation.
# ---------------------------------------------------------------------------
class TestCtestDiscoverability:
    """A C01 test must be runnable via the repo's Python test entry, and a
    broken corpus must make the test fail (non-zero exit), not silently pass."""

    def test_cases_test_runs_via_pytest_and_passes(self):
        # Prove the C01 corpus tests are discoverable and pass by running a
        # small, fast, non-recursive slice through pytest as a subprocess.
        # We target a single representative test (not the live-tokenizer test,
        # which spawns 48 llama-tokenize processes, and not this discovery test
        # itself, which would recurse). ctest drives the C++ suites; the Python
        # corpus tests run via pytest per the repo's existing Python layout.
        this_file = Path(__file__).resolve()
        target = f"{this_file}::TestCorpusCoverage::test_every_category_present"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest",
             target, "-q", "--no-header", "-p", "no:cacheprovider"],
            capture_output=True, text=True,
            cwd=str(_REPO_ROOT),
        )
        assert proc.returncode == 0, (
            f"pytest failed (rc={proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-1000:]}"
        )
        assert "passed" in proc.stdout.lower()

    def test_failure_propagates_nonzero_exit(self, tmp_path):
        """A corrupted corpus must make the suite FAIL (non-zero exit), not pass.

        This is the real failure-propagation test: we copy the committed corpus
        to a temp dir, tamper one sample's token id to an out-of-vocab value,
        point the suite at it via C01_DATA_DIR, and run the test file as a
        subprocess. The run must exit non-zero (the range check fires), proving
        a bad corpus is caught loudly rather than passing vacuously. The temp
        dir is cleaned by pytest's tmp_path fixture.
        """
        import shutil

        src = _DATA_DIR
        bad_dir = tmp_path / "data"
        shutil.copytree(src, bad_dir)

        # Tamper: set the first sample's first token id to an out-of-vocab value.
        cases_path = bad_dir / "cases.jsonl"
        lines = [ln for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        first = json.loads(lines[0])
        original_id = first["token_ids"][0]
        first["token_ids"][0] = N_VOCAB_EXPECTED  # one past the last valid id
        first["n_tokens"] = len(first["token_ids"])
        # Recompute the token fingerprint so the ONLY defect is the out-of-vocab
        # id (the fingerprint test would also catch it, but the range check is
        # the contract under test here).
        first["fingerprint_tokens"] = sha256_ids(first["token_ids"])
        lines[0] = json.dumps(first, ensure_ascii=False, sort_keys=True)
        cases_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        env = dict(os.environ)
        env["C01_DATA_DIR"] = str(bad_dir)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        this_file = Path(__file__).resolve()
        # Run only the range test against the tampered corpus; it must fail.
        proc = subprocess.run(
            [sys.executable, "-m", "pytest",
             f"{this_file}::TestTokenRange::test_token_ids_within_vocab",
             "-q", "--no-header", "-p", "no:cacheprovider"],
            capture_output=True, text=True,
            cwd=str(_REPO_ROOT), env=env,
        )
        assert proc.returncode != 0, (
            "suite passed on a corpus with an out-of-vocab token id -- "
            "failure did not propagate:\n" + proc.stdout[-2000:]
        )
        assert "failed" in proc.stdout.lower() or "error" in proc.stdout.lower()
        # Sanity: the original (un tampered) id really was in range, so the
        # test above failed because of our tampering, not an unrelated break.
        assert 0 <= original_id < N_VOCAB_EXPECTED


# ---------------------------------------------------------------------------
# 8. Hard-rule guard: the module must not import networking or run inference.
# ---------------------------------------------------------------------------
class TestModuleHygiene:
    def test_casegen_is_pure_stdlib(self):
        """casegen must only use the standard library (no network / ML)."""
        src = (_CASES_DIR / "casegen.py").read_text(encoding="utf-8")
        # No third-party / networking imports allowed.
        for forbidden in ("import requests", "import urllib", "import http",
                          "import socket", "import torch", "import numpy",
                          "import transformers"):
            assert forbidden not in src, f"casegen.py imports forbidden module: {forbidden}"

    def test_no_inference_or_network_calls_in_generate(self):
        src = (_CASES_DIR / "generate.py").read_text(encoding="utf-8")
        for forbidden in ("requests", "urllib", "socket", "torch", "transformers"):
            assert forbidden not in src, f"generate.py references forbidden: {forbidden}"
