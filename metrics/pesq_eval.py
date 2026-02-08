"""PESQ NB MOS-LQO evaluation.

ITU-T P.862 narrowband mode requires both reference and degraded
signals at 8 kHz.
"""

from __future__ import annotations

import numpy as np
import torch
import torchaudio


PESQ_NB_RATE = 8000


def compute_pesq_nb(
    ref: torch.Tensor | np.ndarray,
    deg: torch.Tensor | np.ndarray,
    sr: int,
) -> float:
    """Compute PESQ NB MOS-LQO.

    Parameters
    ----------
    ref : reference (clean) waveform, 1-D or (1, T)
    deg : degraded waveform, same shape / sr as *ref*
    sr  : sample rate of both signals

    Returns
    -------
    PESQ MOS-LQO score (typically 1.0 to 4.5)
    """
    from pesq import pesq

    ref_np = _to_numpy_1d(ref)
    deg_np = _to_numpy_1d(deg)

    # Resample to 8 kHz for NB mode
    if sr != PESQ_NB_RATE:
        ref_np = _resample_np(ref_np, sr, PESQ_NB_RATE)
        deg_np = _resample_np(deg_np, sr, PESQ_NB_RATE)

    # Align lengths
    min_len = min(len(ref_np), len(deg_np))
    ref_np = ref_np[:min_len]
    deg_np = deg_np[:min_len]

    try:
        score = pesq(PESQ_NB_RATE, ref_np, deg_np, "nb")
    except Exception:
        score = float("nan")

    return float(score)


def _to_numpy_1d(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float32).squeeze()
    if x.ndim > 1:
        x = x.mean(axis=0)
    return x


def _resample_np(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample using torchaudio (fast, high-quality)."""
    t = torch.from_numpy(wav).unsqueeze(0)
    t = torchaudio.functional.resample(t, orig_sr, target_sr)
    return t.squeeze(0).numpy()
