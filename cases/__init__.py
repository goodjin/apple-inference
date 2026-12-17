"""Public synthetic test-input set for the milestone engine (card C01).

This package produces a deterministic, reproducible corpus of public test
inputs in several categories (Chinese short/long prose, code snippets,
structured JSON, multi-turn dialogue, repeated-prefix + varying-tail, and
short/long length tiers). Every sample carries the real model token IDs
(tokenized offline with llama.cpp, no weight loading) plus stable SHA-256
fingerprints of both the content and the token sequence.

The corpus is a data fixture for downstream cards (metrics, adapters, oracle,
baseline, audit). It contains only public synthetic content -- nothing private,
no credentials, no real prompts.

Layout
------
- ``casegen.py``   : pure-stdlib deterministic corpus generator (fixed seeds).
- ``tokenizer.py`` : offline tokenizer bridge (llama.cpp ``llama-tokenize``,
  vocab-only) with a recorded, fingerprint-checked fallback.
- ``generate.py``  : CLI entry point that writes data files + fingerprint
  manifest into an output directory.
- ``data/``        : the generated JSONL cases + fingerprint manifest
  (committed so tests can run without the tokenizer installed).
"""
from .casegen import (
    CaseCategory,
    SampleCase,
    build_corpus,
    category_short_names,
)
from .tokenizer import (
    TokenizerError,
    tokenize_texts,
    tokenize_one,
)

__all__ = [
    "CaseCategory",
    "SampleCase",
    "build_corpus",
    "category_short_names",
    "TokenizerError",
    "tokenize_texts",
    "tokenize_one",
]
