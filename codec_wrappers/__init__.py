"""Codec wrapper package -- unified interface for all neural audio codecs."""
from __future__ import annotations

from codec_wrappers.base import CodecWrapper, CodecMeta, StreamingTestResult

CODEC_REGISTRY: dict[str, type[CodecWrapper]] = {}


def register_codec(cls: type[CodecWrapper]) -> type[CodecWrapper]:
    """Class decorator that registers a codec wrapper."""
    CODEC_REGISTRY[cls.name] = cls
    return cls


def get_codec(name: str) -> CodecWrapper:
    """Instantiate a codec wrapper by name."""
    if name not in CODEC_REGISTRY:
        raise KeyError(f"Unknown codec '{name}'. Available: {list(CODEC_REGISTRY.keys())}")
    return CODEC_REGISTRY[name]()


def list_codecs() -> list[str]:
    return list(CODEC_REGISTRY.keys())


# ── Lazy-import all wrappers so they self-register ──
def _import_all_wrappers() -> None:
    import importlib
    _wrappers = [
        "codec_wrappers.encodec_wrapper",
        "codec_wrappers.audiodec_wrapper",
        "codec_wrappers.hilcodec_wrapper",
        "codec_wrappers.mimi_wrapper",
        "codec_wrappers.past_wrapper",
        "codec_wrappers.focalcodec_wrapper",
        "codec_wrappers.dac_wrapper",
        "codec_wrappers.lyra_wrapper",
    ]
    for mod_name in _wrappers:
        try:
            importlib.import_module(mod_name)
        except ImportError:
            pass  # optional dependency missing – skip silently


_import_all_wrappers()

__all__ = [
    "CodecWrapper",
    "CodecMeta",
    "StreamingTestResult",
    "CODEC_REGISTRY",
    "register_codec",
    "get_codec",
    "list_codecs",
]
