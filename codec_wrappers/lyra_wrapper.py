"""Lyra v2 wrapper -- Google's real-time speech codec (baseline).

Uses the third-party ``pylyra`` Python binding for Google's Lyra codec.
Lyra operates at 3.2 / 6 / 9.2 kbps with 20 ms latency.

Installation: pip install pylyra  (may require Bazel build steps)
If unavailable, the wrapper gracefully fails with status=FAIL.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import torch

from codec_wrappers.base import CodecMeta, CodecWrapper

try:
    from codec_wrappers import register_codec as _register
except ImportError:
    _register = lambda cls: cls  # noqa: E731


@_register
class LyraWrapper(CodecWrapper):
    name = "lyra_v2"
    native_sr = 16000

    def __init__(self, bitrate: int = 3200):
        self.bitrate = bitrate  # 3200, 6000, or 9200
        self.encoder = None
        self.decoder = None
        self._device = "cpu"

    def load(self, device: str = "cpu") -> None:
        try:
            import lyra  # pylyra package
        except ImportError:
            raise ImportError(
                "Lyra v2 requires the 'pylyra' package. Install with:\n"
                "  pip install pylyra\n"
                "Or build from source: https://github.com/google/lyra"
            )

        self.encoder = lyra.LyraEncoder(
            sample_rate_hz=self.native_sr,
            num_channels=1,
            bitrate=self.bitrate,
        )
        self.decoder = lyra.LyraDecoder(
            sample_rate_hz=self.native_sr,
            num_channels=1,
            bitrate=self.bitrate,
        )
        self._device = device  # Lyra runs on CPU only

    def encode(self, wav: torch.Tensor, sr: int) -> Tuple[Any, CodecMeta]:
        wav = self._ensure_2d(wav)
        wav = self._ensure_sr(wav, sr)

        # Lyra expects int16 PCM
        wav_np = wav.squeeze(0).cpu().numpy()
        wav_int16 = (wav_np * 32767).astype(np.int16)

        # Encode in 20ms frames
        frame_size = int(self.native_sr * 0.020)  # 320 samples
        packets: list[bytes] = []
        for i in range(0, len(wav_int16), frame_size):
            frame = wav_int16[i : i + frame_size]
            if len(frame) < frame_size:
                frame = np.pad(frame, (0, frame_size - len(frame)))
            encoded = self.encoder.encode(frame.tobytes())
            if encoded is not None:
                packets.append(encoded)

        meta = CodecMeta(
            codec_name=self.name,
            sample_rate=self.native_sr,
            original_sr=sr,
            num_frames=len(packets),
            frame_ms=20.0,
            bitrate_kbps=self.bitrate / 1000,
            num_codebooks=1,
            extra={"original_length": len(wav_int16)},
        )
        return packets, meta

    def decode(self, tokens: Any, meta: CodecMeta) -> torch.Tensor:
        packets = tokens
        decoded_frames: list[np.ndarray] = []

        for pkt in packets:
            decoded = self.decoder.decode(pkt)
            if decoded is not None:
                frame = np.frombuffer(decoded, dtype=np.int16)
                decoded_frames.append(frame)

        if decoded_frames:
            wav_int16 = np.concatenate(decoded_frames)
        else:
            wav_int16 = np.zeros(320, dtype=np.int16)

        original_length = meta.extra.get("original_length", len(wav_int16))
        wav_int16 = wav_int16[:original_length]
        wav_float = wav_int16.astype(np.float32) / 32767.0
        return torch.from_numpy(wav_float).unsqueeze(0)

    def get_bitrate_kbps(self) -> float:
        return self.bitrate / 1000

    def get_frame_ms(self) -> float:
        return 20.0

    def get_num_codebooks(self) -> int:
        return 1

    def supports_importance_drop(self) -> bool:
        return False

    def importance_order(self) -> str:
        return "single_stream"
