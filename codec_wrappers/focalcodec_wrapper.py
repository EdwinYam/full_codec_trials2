"""FocalCodec-Stream wrapper -- causal low-bitrate speech codec.

Model: ``lucadellalib/focalcodec_50hz_4k_causal`` on Hugging Face.
This is the causal (streaming) checkpoint of FocalCodec based on
focal modulation networks, compressing speech at ~0.6 kbps with
a single binary codebook.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Tuple

import torch

from codec_wrappers.base import CodecMeta, CodecWrapper

try:
    from codec_wrappers import register_codec as _register
except ImportError:
    _register = lambda cls: cls  # noqa: E731


@_register
class FocalCodecStreamWrapper(CodecWrapper):
    name = "focalcodec_stream"
    native_sr = 16000

    def __init__(self, model_id: str = "lucadellalib/focalcodec_50hz_4k_causal"):
        self.model_id = model_id
        self.model = None
        self._device = "cpu"

    def load(self, device: str = "cpu") -> None:
        try:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True)
            self.model.eval()
            self.model.to(device)
        except Exception:
            # Fallback: clone the FocalCodec repo and load
            try:
                from huggingface_hub import snapshot_download

                local_dir = snapshot_download(self.model_id)
                if local_dir not in sys.path:
                    sys.path.insert(0, local_dir)
                import importlib

                mod = importlib.import_module("model")
                self.model = mod.load_model(local_dir, device=device)
            except Exception as e:
                raise RuntimeError(
                    f"Could not load FocalCodec model '{self.model_id}': {e}\n"
                    "Install with: pip install focalcodec  (or clone the repo)"
                )

        self._device = device

    def encode(self, wav: torch.Tensor, sr: int) -> Tuple[Any, CodecMeta]:
        wav = self._ensure_2d(wav)
        wav = self._ensure_sr(wav, sr)

        with torch.no_grad():
            if hasattr(self.model, "encode"):
                result = self.model.encode(wav.to(self._device))
                if isinstance(result, tuple):
                    codes = result[0]
                else:
                    codes = result.audio_codes if hasattr(result, "audio_codes") else result
            else:
                out = self.model(wav.to(self._device))
                codes = out

        if isinstance(codes, torch.Tensor):
            n_frames = codes.shape[-1]
        else:
            n_frames = 0

        meta = CodecMeta(
            codec_name=self.name,
            sample_rate=self.native_sr,
            original_sr=sr,
            num_frames=n_frames,
            frame_ms=self.get_frame_ms(),
            bitrate_kbps=self.get_bitrate_kbps(),
            num_codebooks=1,  # single codebook design
        )
        return codes, meta

    def decode(self, tokens: Any, meta: CodecMeta) -> torch.Tensor:
        with torch.no_grad():
            if hasattr(self.model, "decode"):
                wav = self.model.decode(tokens)
                if hasattr(wav, "audio_values"):
                    wav = wav.audio_values
            else:
                wav = self.model(tokens)
        return wav

    def get_bitrate_kbps(self) -> float:
        # 50 Hz × log2(4096) = 50 × 12 = 600 bps = 0.6 kbps
        return 0.6

    def get_frame_ms(self) -> float:
        # 50 Hz → 20 ms per frame
        return 20.0

    def get_num_codebooks(self) -> int:
        return 1  # single binary codebook

    def supports_importance_drop(self) -> bool:
        return False  # single stream → use anchor heuristic

    def importance_order(self) -> str:
        return "single_stream"
