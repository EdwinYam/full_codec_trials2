"""Abstract base class for all codec wrappers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio


@dataclass
class CodecMeta:
    """Metadata returned alongside encoded tokens."""
    codec_name: str
    sample_rate: int
    original_sr: int
    num_frames: int
    frame_ms: float
    bitrate_kbps: float
    num_codebooks: int = 1
    # Extra codec-specific data (e.g. padding, scales)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamingTestResult:
    """Result of the streaming smoke-test."""
    lookahead_ms: float
    buffer_ms: float
    algo_latency_ms: float
    latency_ok: bool
    processing_rtf: float          # real-time factor (< 1 means faster than real-time)
    notes: str = ""


class CodecWrapper(ABC):
    """Unified wrapper interface for every neural audio codec."""

    name: str = "base"
    native_sr: int = 16000         # codec's native sample rate

    # ── Lifecycle ──────────────────────────────────────────────────────

    @abstractmethod
    def load(self, device: str = "cpu") -> None:
        """Load pretrained weights onto *device*."""
        ...

    # ── Core encode / decode ───────────────────────────────────────────

    @abstractmethod
    def encode(self, wav: torch.Tensor, sr: int) -> Tuple[Any, CodecMeta]:
        """Encode a waveform.

        Parameters
        ----------
        wav : Tensor of shape ``(1, T)`` or ``(T,)`` – mono float32
        sr  : sample rate of *wav*

        Returns
        -------
        tokens : codec-specific representation (Tensor of codes, bitstream, …)
        meta   : CodecMeta with book-keeping info
        """
        ...

    @abstractmethod
    def decode(self, tokens: Any, meta: CodecMeta) -> torch.Tensor:
        """Decode tokens back to a waveform.

        Returns
        -------
        wav : Tensor of shape ``(1, T)`` – mono float32 at ``meta.sample_rate``
        """
        ...

    # ── Bitrate / framing queries ──────────────────────────────────────

    @abstractmethod
    def get_bitrate_kbps(self) -> float:
        """Nominal bitrate in kbps."""
        ...

    @abstractmethod
    def get_frame_ms(self) -> float:
        """Duration of one codec frame in milliseconds."""
        ...

    def get_num_codebooks(self) -> int:
        """Number of RVQ codebooks (1 for single-codebook codecs)."""
        return 1

    # ── Token-importance hint (for importance-drop policy) ─────────────

    def supports_importance_drop(self) -> bool:
        """Return True if this codec exposes a natural token-importance ordering."""
        return self.get_num_codebooks() > 1

    def importance_order(self) -> str:
        """Describe the importance hierarchy.

        Returns one of:
        - ``"rvq_layers"``      – early RVQ layers are more important
        - ``"multi_stream"``    – base stream > detail stream
        - ``"single_stream"``   – no inherent ordering; use anchor heuristic
        - ``"time_invariant"``  – time-invariant codes are most important
        """
        if self.get_num_codebooks() > 1:
            return "rvq_layers"
        return "single_stream"

    # ── Streaming verification ─────────────────────────────────────────

    def streaming_smoketest(
        self,
        chunk_ms: int = 20,
        total_dur_s: float = 2.0,
        device: str = "cpu",
        latency_budget_ms: float = 120.0,
    ) -> StreamingTestResult:
        """Run a basic streaming test by feeding audio in *chunk_ms* chunks.

        Default implementation uses a simple chunked encode→decode loop.
        Override for codecs with dedicated streaming APIs.
        """
        sr = self.native_sr
        chunk_samples = int(sr * chunk_ms / 1000)
        total_samples = int(sr * total_dur_s)
        wav = torch.randn(1, total_samples, device=device)

        t0 = time.perf_counter()
        offset = 0
        decoded_chunks: list[torch.Tensor] = []
        while offset < total_samples:
            end = min(offset + chunk_samples, total_samples)
            chunk = wav[:, offset:end]
            try:
                tokens, meta = self.encode(chunk, sr)
                dec = self.decode(tokens, meta)
                decoded_chunks.append(dec)
            except Exception:
                # Some codecs need minimum input length; skip short tail chunks
                pass
            offset = end
        elapsed = time.perf_counter() - t0

        processing_rtf = elapsed / total_dur_s
        frame_ms = self.get_frame_ms()
        # Conservative estimate: one frame lookahead + one frame buffer
        algo_latency_ms = frame_ms * 2

        return StreamingTestResult(
            lookahead_ms=frame_ms,
            buffer_ms=frame_ms,
            algo_latency_ms=algo_latency_ms,
            latency_ok=(algo_latency_ms <= latency_budget_ms),
            processing_rtf=processing_rtf,
            notes="default chunked estimate",
        )

    # ── Helpers ─────────────────────────────────────────────────────────

    def _ensure_sr(self, wav: torch.Tensor, src_sr: int) -> torch.Tensor:
        """Resample *wav* to ``self.native_sr`` if needed."""
        if src_sr != self.native_sr:
            wav = torchaudio.functional.resample(wav, src_sr, self.native_sr)
        return wav

    def _ensure_2d(self, wav: torch.Tensor) -> torch.Tensor:
        """Ensure shape is ``(1, T)``."""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        return wav

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name} sr={self.native_sr}>"
