"""STOI (Short-Time Objective Intelligibility) evaluation."""

from __future__ import annotations

import numpy as np
import torch


def compute_stoi(
    ref: torch.Tensor | np.ndarray,
    deg: torch.Tensor | np.ndarray,
    sr: int,
) -> float:
    """Compute STOI score.

    Parameters
    ----------
    ref : reference (clean) waveform, 1-D or (1, T)
    deg : degraded waveform
    sr  : sample rate

    Returns
    -------
    STOI score (0.0 to 1.0, higher is better)
    """
    from pystoi import stoi

    ref_np = _to_numpy_1d(ref)
    deg_np = _to_numpy_1d(deg)

    # Align lengths
    min_len = min(len(ref_np), len(deg_np))
    ref_np = ref_np[:min_len]
    deg_np = deg_np[:min_len]

    try:
        score = stoi(ref_np, deg_np, sr, extended=False)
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
