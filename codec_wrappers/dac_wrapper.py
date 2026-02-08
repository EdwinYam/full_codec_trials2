"""DAC (Descript Audio Codec) wrapper -- high-quality baseline.

Uses the ``descript-audio-codec`` package or ``transformers`` DAC model.
Operates at higher bitrate (~8 kbps); used as quality ceiling reference.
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
class DACWrapper(CodecWrapper):
    name = "dac"
    native_sr = 16000  # DAC has 16k, 24k, 44.1k models; use 16k for speech

    def __init__(self, model_type: str = "16khz"):
        self.model_type = model_type
        self.model = None
        self._device = "cpu"

    def load(self, device: str = "cpu") -> None:
        try:
            import dac

            model_path = dac.utils.download(model_type=self.model_type)
            self.model = dac.DAC.load(model_path)
            self.model.eval()
            self.model.to(device)
            self._use_dac_pkg = True
        except ImportError:
            # Fallback to transformers
            from transformers import DacModel

            self.model = DacModel.from_pretrained("descript/dac_16khz")
            self.model.eval()
            self.model.to(device)
            self._use_dac_pkg = False

        self._device = device

    def encode(self, wav: torch.Tensor, sr: int) -> Tuple[Any, CodecMeta]:
        wav = self._ensure_2d(wav)
        wav = self._ensure_sr(wav, sr)

        with torch.no_grad():
            if self._use_dac_pkg:
                # dac expects (B, 1, T)
                x = wav.unsqueeze(0) if wav.dim() == 2 else wav
                x = x.to(self._device)
                z, codes, latents, commitment_loss, codebook_loss = self.model.encode(x)
                meta_extra = {"z": z, "latents": latents}
                n_codebooks = codes.shape[1]
                n_frames = codes.shape[-1]
            else:
                # transformers DAC
                inputs = {"input_values": wav.unsqueeze(0).to(self._device)}
                enc_out = self.model.encode(**inputs)
                codes = enc_out.audio_codes
                n_codebooks = codes.shape[1]
                n_frames = codes.shape[-1]
                meta_extra = {}

        meta = CodecMeta(
            codec_name=self.name,
            sample_rate=self.native_sr,
            original_sr=sr,
            num_frames=n_frames,
            frame_ms=self.get_frame_ms(),
            bitrate_kbps=self.get_bitrate_kbps(),
            num_codebooks=n_codebooks,
            extra=meta_extra,
        )
        return codes, meta

    def decode(self, tokens: Any, meta: CodecMeta) -> torch.Tensor:
        with torch.no_grad():
            if self._use_dac_pkg:
                z = meta.extra.get("z")
                if z is not None:
                    wav = self.model.decode(z)
                else:
                    z, *_ = self.model.quantizer.from_codes(tokens)
                    wav = self.model.decode(z)
            else:
                wav = self.model.decode(tokens).audio_values
        return wav

    def get_bitrate_kbps(self) -> float:
        return 8.0  # 16khz model default

    def get_frame_ms(self) -> float:
        # DAC 16k: hop_length=320 → 320/16000*1000 = 20 ms
        return 20.0

    def get_num_codebooks(self) -> int:
        return 9  # DAC 16k uses 9 codebooks

    def importance_order(self) -> str:
        return "rvq_layers"
