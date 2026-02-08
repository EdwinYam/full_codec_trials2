"""Mimi wrapper -- Kyutai's streaming neural audio codec.

Model: ``kyutai/mimi`` on Hugging Face.
The model card explicitly states "streaming encoder-decoder".
Uses RVQ with layered importance.
"""

from __future__ import annotations

from typing import Any, Tuple

import torch

from codec_wrappers.base import CodecMeta, CodecWrapper

try:
    from codec_wrappers import register_codec as _register
except ImportError:
    _register = lambda cls: cls  # noqa: E731


@_register
class MimiWrapper(CodecWrapper):
    name = "mimi"
    native_sr = 24000

    def __init__(self):
        self.model = None
        self._device = "cpu"

    def load(self, device: str = "cpu") -> None:
        from transformers import MimiModel

        self.model = MimiModel.from_pretrained("kyutai/mimi")
        self.model.eval()
        self.model.to(device)
        self._device = device

    def encode(self, wav: torch.Tensor, sr: int) -> Tuple[Any, CodecMeta]:
        wav = self._ensure_2d(wav)
        wav = self._ensure_sr(wav, sr)
        wav = wav.unsqueeze(0) if wav.dim() == 2 else wav  # (B, 1, T)

        with torch.no_grad():
            encoder_outputs = self.model.encode(wav.to(self._device))
            codes = encoder_outputs.audio_codes  # (B, n_codebooks, n_frames)

        n_codebooks = codes.shape[1]
        n_frames = codes.shape[-1]

        meta = CodecMeta(
            codec_name=self.name,
            sample_rate=self.native_sr,
            original_sr=sr,
            num_frames=n_frames,
            frame_ms=self.get_frame_ms(),
            bitrate_kbps=self.get_bitrate_kbps(),
            num_codebooks=n_codebooks,
        )
        return codes, meta

    def decode(self, tokens: Any, meta: CodecMeta) -> torch.Tensor:
        with torch.no_grad():
            wav = self.model.decode(tokens).audio_values
        return wav

    def get_bitrate_kbps(self) -> float:
        # Mimi operates at ~1.1 kbps with 8 codebooks at 12.5 Hz each
        return 1.1

    def get_frame_ms(self) -> float:
        # 12.5 Hz → 80 ms per frame
        return 80.0

    def get_num_codebooks(self) -> int:
        return 8

    def importance_order(self) -> str:
        return "rvq_layers"
