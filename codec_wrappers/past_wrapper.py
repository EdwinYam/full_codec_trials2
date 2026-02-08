"""PAST wrapper -- streamable causal speech codec.

Model: ``slprl/PAST`` on Hugging Face.
The HF page indicates a streamable, causal variant exists.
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
class PASTWrapper(CodecWrapper):
    name = "past"
    native_sr = 16000

    def __init__(self, model_id: str = "slprl/PAST"):
        self.model_id = model_id
        self.model = None
        self._device = "cpu"

    def load(self, device: str = "cpu") -> None:
        # PAST may need its own model loading mechanism
        # Try transformers AutoModel first; fall back to custom loading
        try:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True)
            self.model.eval()
            self.model.to(device)
        except Exception:
            # Fallback: try loading from a local clone or custom code
            try:
                from huggingface_hub import snapshot_download

                local_dir = snapshot_download(self.model_id)
                if local_dir not in sys.path:
                    sys.path.insert(0, local_dir)
                # Try importing from the downloaded repo
                import importlib

                mod = importlib.import_module("model")
                self.model = mod.load_model(local_dir, device=device)
            except Exception as e:
                raise RuntimeError(
                    f"Could not load PAST model from '{self.model_id}': {e}\n"
                    "Ensure the model repo is accessible and dependencies are installed."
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
                # Generic forward pass and extract codes
                out = self.model(wav.to(self._device))
                codes = out.audio_codes if hasattr(out, "audio_codes") else out

        if isinstance(codes, torch.Tensor):
            n_codebooks = codes.shape[1] if codes.dim() >= 3 else 1
            n_frames = codes.shape[-1]
        else:
            n_codebooks = 1
            n_frames = 0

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
            if hasattr(self.model, "decode"):
                wav = self.model.decode(tokens)
                if hasattr(wav, "audio_values"):
                    wav = wav.audio_values
            else:
                wav = self.model(tokens)
        return wav

    def get_bitrate_kbps(self) -> float:
        return 1.0  # PAST targets ~1 kbps

    def get_frame_ms(self) -> float:
        return 20.0  # 20 ms frames (typical)

    def get_num_codebooks(self) -> int:
        return 4  # multi-stream design

    def importance_order(self) -> str:
        return "multi_stream"
