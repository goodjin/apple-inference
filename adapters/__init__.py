"""Reference-engine adapters for the milestone engine (card C03).

An adapter wraps one locally-installed reference engine behind a single,
tested surface so the rest of the engine can drive it without depending on
that engine's CLI quirks. This package ships the llama.cpp adapter
(:mod:`adapters.llama_cli`); more engines (mlx, vLLM, …) get their own
module here as the milestone grows.

Standard-library only. No network, no installs, no writes outside the given
run directory.
"""
from .llama_cli import (
    AdapterDeps,
    GenerationResult,
    LlamaCliAdapter,
    LlamaCliError,
    NonZeroExitError,
    SamplingParams,
    StartupError,
    TimeoutError_,
    build_generate_command,
    load_case_by_id,
    parse_devices_from_version_output,
    parse_generation_line,
    parse_version,
    sha256_hex,
)

__all__ = [
    "AdapterDeps",
    "GenerationResult",
    "LlamaCliAdapter",
    "LlamaCliError",
    "NonZeroExitError",
    "SamplingParams",
    "StartupError",
    "TimeoutError_",
    "build_generate_command",
    "load_case_by_id",
    "parse_devices_from_version_output",
    "parse_generation_line",
    "parse_version",
    "sha256_hex",
]
