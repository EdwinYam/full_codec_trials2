"""HILCodec wrapper -- high-fidelity lightweight neural audio codec.

Uses ONNX weights from the official repo:
https://github.com/aask1357/hilcodec  (onnx/ directory)
"""

from __future__ import annotations

import os
from typing import Any, Tuple

import numpy as np
import torch

from codec_wrappers.base import CodecMeta, CodecWrapper

try:
    from codec_wrappers import register_codec as _register
except ImportError:
    _register = lambda cls: cls  # noqa: E731


@_register
class HILCodecWrapper(CodecWrapper):
    name = "hilcodec"
    native_sr = 16000

    def __init__(
        self,
        onnx_dir: str | None = None,
    ):
        self.onnx_dir = onnx_dir or os.environ.get(
            "HILCODEC_ONNX_DIR", "third_party/hilcodec/onnx"
        )
        self.enc_session = None
        self.dec_session = None
        self._device = "cpu"

    def load(self, device: str = "cpu") -> None:
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "cuda" in device else ["CPUExecutionProvider"]

        enc_path = os.path.join(self.onnx_dir, "encoder.onnx")
        dec_path = os.path.join(self.onnx_dir, "decoder.onnx")

        if not os.path.isfile(enc_path) or not os.path.isfile(dec_path):
            raise FileNotFoundError(
                f"HILCodec ONNX models not found in '{self.onnx_dir}'.\n"
                "Clone the repo and ensure onnx/encoder.onnx and onnx/decoder.onnx exist:\n"
                "  git clone https://github.com/aask1357/hilcodec third_party/hilcodec"
            )

        self.enc_session = ort.InferenceSession(enc_path, providers=providers)
        self.dec_session = ort.InferenceSession(dec_path, providers=providers)
        self._device = device

    def encode(self, wav: torch.Tensor, sr: int) -> Tuple[Any, CodecMeta]:
        wav = self._ensure_2d(wav)
        wav = self._ensure_sr(wav, sr)

        wav_np = wav.cpu().numpy().astype(np.float32)
        # Run ONNX encoder
        enc_inputs = {self.enc_session.get_inputs()[0].name: wav_np}
        enc_outputs = self.enc_session.run(None, enc_inputs)
        codes = enc_outputs[0]  # typically (batch, n_codebooks, n_frames)

        codes_tensor = torch.from_numpy(codes)
        n_cb = codes_tensor.shape[1] if codes_tensor.dim() >= 3 else 1
        n_frames = codes_tensor.shape[-1]

        meta = CodecMeta(
            codec_name=self.name,
            sample_rate=self.native_sr,
            original_sr=sr,
            num_frames=n_frames,
            frame_ms=self.get_frame_ms(),
            bitrate_kbps=self.get_bitrate_kbps(),
            num_codebooks=n_cb,
            extra={"enc_extra_outputs": enc_outputs[1:] if len(enc_outputs) > 1 else []},
        )
        return codes_tensor, meta

    def decode(self, tokens: Any, meta: CodecMeta) -> torch.Tensor:
        codes_np = tokens.cpu().numpy() if isinstance(tokens, torch.Tensor) else np.asarray(tokens)
        codes_np = codes_np.astype(np.int64)

        dec_input_name = self.dec_session.get_inputs()[0].name
        dec_outputs = self.dec_session.run(None, {dec_input_name: codes_np})
        wav_np = dec_outputs[0]
        return torch.from_numpy(wav_np).float()

    def get_bitrate_kbps(self) -> float:
        return 4.0  # varies by config; 4 kbps is typical for HILCodec

    def get_frame_ms(self) -> float:
        return 10.0  # typical: 160 samples at 16 kHz

    def get_num_codebooks(self) -> int:
        return 4

    def importance_order(self) -> str:
        return "rvq_layers"
