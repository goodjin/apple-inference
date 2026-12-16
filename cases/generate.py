"""CLI entry point: build the corpus, tokenize it, write data + manifest.

Usage (offline, no inference, no network)::

    # Default: llama.cpp llama-tokenize (primary, engine-accurate) if available.
    python -m cases.generate --out cases/data

    # Force the pure-Python fallback tokenizer (e.g. on a machine without
    # llama.cpp installed). Results are tagged 'fallback-bpe' in the manifest.
    python -m cases.generate --out cases/data --tokenizer fallback

    # Skip tokenization (content only) -- e.g. CI without a GGUF present.
    python -m cases.generate --out cases/data --no-tokens

Outputs (written into ``--out``):
  - ``cases.jsonl``     one JSON object per sample (content + token ids)
  - ``manifest.json``   tokenizer metadata, per-case fingerprints, coverage counts

Exit codes:
  0  success
  2  tokenizer requested but unavailable (llama-tokenize missing / GGUF missing)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

from .casegen import CATEGORY_ORDER, BuildConfig, build_corpus
from .tokenizer import (
    N_VOCAB_EXPECTED,
    TokenizerError,
    llama_available,
    tokenize_texts,
    tokenize_texts_fallback,
)


def _sha256_ids(ids: List[int]) -> str:
    import hashlib
    payload = ",".join(str(int(i)) for i in ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cases.generate",
        description="Build the C01 synthetic test-input corpus (offline).",
    )
    p.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "data"),
        help="output directory for cases.jsonl + manifest.json",
    )
    p.add_argument(
        "--tokenizer",
        choices=("auto", "llama", "fallback"),
        default="auto",
        help="tokenizer method: auto=use llama.cpp if present else fail; "
        "llama=require llama-tokenize; fallback=require --allow-fallback",
    )
    p.add_argument(
        "--allow-fallback",
        action="store_true",
        help="with --tokenizer fallback, permit the pure-Python fallback BPE",
    )
    p.add_argument(
        "--no-tokens",
        action="store_true",
        help="generate content fingerprints only; do not tokenize",
    )
    p.add_argument("--master-seed", type=int, default=BuildConfig.master_seed)
    p.add_argument(
        "--per-category-count",
        type=int,
        default=BuildConfig.per_category_count,
        help="samples per (category, tier)",
    )
    return p


def main(argv: List[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = BuildConfig(
        master_seed=args.master_seed,
        per_category_count=args.per_category_count,
    )
    cases = build_corpus(cfg)

    tok_meta: Dict[str, object] = {
        "method": "none",
        "note": "tokenization skipped via --no-tokens",
    }
    if not args.no_tokens:
        texts = [c.text for c in cases]
        try:
            if args.tokenizer in ("auto", "llama"):
                if llama_available():
                    ids_list, tok_meta = tokenize_texts(texts)
                elif args.tokenizer == "llama":
                    raise TokenizerError(
                        "llama-tokenize required but not found on PATH"
                    )
                else:
                    raise TokenizerError(
                        "auto tokenizer: llama-tokenize not on PATH; pass "
                        "--tokenizer fallback --allow-fallback to use the "
                        "tagged fallback BPE instead"
                    )
            else:  # fallback
                if not args.allow_fallback:
                    sys.stderr.write(
                        "REFUSE: --tokenizer fallback requires --allow-fallback\n"
                    )
                    return 2
                ids_list, tok_meta = tokenize_texts_fallback(texts)
        except TokenizerError as exc:
            sys.stderr.write(f"TOKENIZER ERROR: {exc}\n")
            return 2

        if len(ids_list) != len(cases):
            sys.stderr.write("internal error: tokenizer returned wrong count\n")
            return 2
        for c, ids in zip(cases, ids_list):
            c.token_ids = list(ids)
            c.n_tokens = len(ids)
            c.fingerprint_tokens = _sha256_ids(ids)

    # --- Write cases.jsonl ---------------------------------------------------
    cases_path = out_dir / "cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as fh:
        for c in cases:
            obj = c.to_json_obj()
            fh.write(json.dumps(obj, ensure_ascii=False, sort_keys=True))
            fh.write("\n")

    # --- Write manifest.json -------------------------------------------------
    manifest = {
        "card": "C01",
        "master_seed": cfg.master_seed,
        "per_category_count": cfg.per_category_count,
        "categories": [c.value for c in CATEGORY_ORDER],
        "n_cases": len(cases),
        "n_vocab_expected": N_VOCAB_EXPECTED,
        "tokenizer": tok_meta,
        "cases": [
            {
                "case_id": c.case_id,
                "category": c.category,
                "length_tier": c.length_tier,
                "seed": c.seed,
                "n_chars": c.n_chars,
                "n_tokens": getattr(c, "n_tokens", 0),
                "fingerprint_content": c.fingerprint_content,
                "fingerprint_tokens": getattr(c, "fingerprint_tokens", ""),
            }
            for c in cases
        ],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    sys.stdout.write(
        f"C01 generate: {len(cases)} cases -> {cases_path}\n"
        f"  manifest: {manifest_path}\n"
        f"  tokenizer method: {tok_meta.get('method')}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
