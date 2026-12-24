"""Reference-engine adapters for the milestone engine (card C03).

An adapter wraps one locally-installed reference engine behind a single,
tested surface so the rest of the engine can drive it without depending on
that engine's CLI quirks. This package ships the llama.cpp adapter
(:mod:`adapters.llama_cli`) and the Splash 1.7.6 server adapter
(:mod:`adapters.splash_cli`); more engines (mlx, vLLM, …) get their own module
here as the milestone grows.

Standard-library only. No network (the Splash request is loopback-only), no
installs, no writes outside the given run directory.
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
from .splash_cli import (
    AdapterDeps as SplashAdapterDeps,
    GenerationResult as SplashGenerationResult,
    SamplingParams as SplashSamplingParams,
    SplashCliAdapter,
    SplashCliError,
    NonZeroExitError as SplashNonZeroExitError,
    StartupError as SplashStartupError,
    TimeoutError_ as SplashTimeoutError_,
    build_chat_request,
    build_server_argv,
    load_case_by_id as splash_load_case_by_id,
    parse_sse_chunk,
    parse_version_from_release,
    sha256_hex as splash_sha256_hex,
)

__all__ = [
    # llama.cpp adapter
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
    # Splash 1.7.6 server adapter (C03 second instance)
    "SplashAdapterDeps",
    "SplashGenerationResult",
    "SplashSamplingParams",
    "SplashCliAdapter",
    "SplashCliError",
    "SplashNonZeroExitError",
    "SplashStartupError",
    "SplashTimeoutError_",
    "build_chat_request",
    "build_server_argv",
    "splash_load_case_by_id",
    "parse_sse_chunk",
    "parse_version_from_release",
    "splash_sha256_hex",
]
