"""EnCodec wrapper -- Meta's streaming neural audio codec.

Uses the ``encodec`` official package or ``transformers.EncodecModel``.
Default: 24 kHz bandwidth=1.5 model (causal streaming supported).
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
class EnCodecWrapper(CodecWrapper):
    name = "encodec"
    native_sr = 24000

    def __init__(self, bandwidth: float = 1.5):
        self.bandwidth = bandwidth
        self.model = None
        self.processor = None
        self._device = "cpu"

    # ── Lifecycle ──────────────────────────────────────────────────────

    def load(self, device: str = "cpu") -> None:
        from transformers import EncodecModel, AutoProcessor

        self.model = EncodecModel.from_pretrained("facebook/encodec_24khz")
        self.processor = AutoProcessor.from_pretrained("facebook/encodec_24khz")
        self.model.eval()
        self.model.to(device)
        self._device = device

    # ── Encode / Decode ────────────────────────────────────────────────

    def encode(self, wav: torch.Tensor, sr: int) -> Tuple[Any, CodecMeta]:
        wav = self._ensure_2d(wav)
        wav = self._ensure_sr(wav, sr)

        inputs = self.processor(
            raw_audio=wav.squeeze(0).cpu().numpy(),
            sampling_rate=self.native_sr,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            encoder_outputs = self.model.encode(
                inputs["input_values"],
                inputs.get("padding_mask"),
                bandwidth=self.bandwidth,
            )

        codes = encoder_outputs.audio_codes  # (batch, n_codebooks, n_frames)
        n_frames = codes.shape[-1]
        frame_ms = self.get_frame_ms()

        meta = CodecMeta(
            codec_name=self.name,
            sample_rate=self.native_sr,
            original_sr=sr,
            num_frames=n_frames,
            frame_ms=frame_ms,
            bitrate_kbps=self.get_bitrate_kbps(),
            num_codebooks=codes.shape[1],
            extra={"audio_scales": encoder_outputs.audio_scales},
        )
        return codes, meta

    def decode(self, tokens: Any, meta: CodecMeta) -> torch.Tensor:
        codes = tokens  # (batch, n_codebooks, n_frames)
        audio_scales = meta.extra.get("audio_scales")
        with torch.no_grad():
            wav = self.model.decode(codes, audio_scales).audio_values
        return wav  # (batch, 1, T)

    # ── Queries ────────────────────────────────────────────────────────

    def get_bitrate_kbps(self) -> float:
        return self.bandwidth  # 1.5, 3, 6, 12, 24

    def get_frame_ms(self) -> float:
        # EnCodec 24k: 320 samples per frame → 320/24000*1000 ≈ 13.33 ms
        return 320 / self.native_sr * 1000

    def get_num_codebooks(self) -> int:
        # Depends on bandwidth: 1.5→2, 3→4, 6→8, 12→16, 24→32
        bw_to_nq = {1.5: 2, 3.0: 4, 6.0: 8, 12.0: 16, 24.0: 32}
        return bw_to_nq.get(self.bandwidth, 2)

    def importance_order(self) -> str:
        return "rvq_layers"
