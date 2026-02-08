"""AudioDec wrapper -- streaming high-fidelity neural audio codec.

AudioDec uses a symAD / asymAD architecture with pretrained models from
the official repo: https://github.com/facebookresearch/AudioDec

Requires cloning the repo and pointing to the pretrained checkpoint.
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
class AudioDecWrapper(CodecWrapper):
    name = "audiodec"
    native_sr = 48000  # AudioDec default: 48 kHz

    def __init__(
        self,
        repo_path: str | None = None,
        config_name: str = "autoencoder/symAD_vctk_48000_hop300",
    ):
        self.repo_path = repo_path or os.environ.get("AUDIODEC_REPO", "third_party/AudioDec")
        self.config_name = config_name
        self.encoder = None
        self.decoder = None
        self._device = "cpu"

    def load(self, device: str = "cpu") -> None:
        # AudioDec requires its repo on sys.path
        repo = os.path.abspath(self.repo_path)
        if repo not in sys.path:
            sys.path.insert(0, repo)

        try:
            from utils.audiodec import AudioDec as _AudioDec  # type: ignore
            self._model = _AudioDec(self.config_name, device=device)
            self._model.load_pretrained()
        except ImportError:
            raise ImportError(
                f"AudioDec repo not found at '{repo}'. Clone it with:\n"
                "  git clone https://github.com/facebookresearch/AudioDec third_party/AudioDec"
            )

        self._device = device

    def encode(self, wav: torch.Tensor, sr: int) -> Tuple[Any, CodecMeta]:
        wav = self._ensure_2d(wav)
        wav = self._ensure_sr(wav, sr)

        with torch.no_grad():
            tokens = self._model.encode(wav.to(self._device))

        if isinstance(tokens, tuple):
            codes, extras = tokens[0], tokens[1:]
        else:
            codes = tokens
            extras = ()

        n_frames = codes.shape[-1] if codes.dim() >= 2 else 1
        meta = CodecMeta(
            codec_name=self.name,
            sample_rate=self.native_sr,
            original_sr=sr,
            num_frames=n_frames,
            frame_ms=self.get_frame_ms(),
            bitrate_kbps=self.get_bitrate_kbps(),
            num_codebooks=codes.shape[1] if codes.dim() >= 3 else 1,
            extra={"encoder_extras": extras},
        )
        return codes, meta

    def decode(self, tokens: Any, meta: CodecMeta) -> torch.Tensor:
        extras = meta.extra.get("encoder_extras", ())
        with torch.no_grad():
            if extras:
                wav = self._model.decode(tokens, *extras)
            else:
                wav = self._model.decode(tokens)
        return wav

    def get_bitrate_kbps(self) -> float:
        return 12.0  # typical AudioDec bitrate; depends on config

    def get_frame_ms(self) -> float:
        # symAD_vctk_48000_hop300: hop=300, sr=48k → 6.25 ms
        return 300 / self.native_sr * 1000

    def get_num_codebooks(self) -> int:
        return 8  # typical RVQ depth for AudioDec

    def importance_order(self) -> str:
        return "multi_stream"
