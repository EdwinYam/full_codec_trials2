#!/usr/bin/env python3
"""Build a small eval set of 20 WAV files (EN / zh-CN / zh-TW).

Reads config from ``configs/ims_neural_codec_eval.yaml``.
Uses HF datasets in streaming mode to avoid full-dataset downloads.

Outputs:
  data/eval/{en,zh_cn,zh_tw}/*.wav
  data/eval/manifest.jsonl
"""

from __future__ import annotations

import json
import os
import random
import sys
import traceback
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "ims_neural_codec_eval.yaml"
EVAL_DIR = ROOT / "data" / "eval"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav
    import torchaudio, torch
    t = torch.from_numpy(wav).unsqueeze(0).float()
    t = torchaudio.functional.resample(t, orig_sr, target_sr)
    return t.squeeze(0).numpy()


def _to_mono(wav: np.ndarray) -> np.ndarray:
    if wav.ndim == 2:
        return wav.mean(axis=-1)
    return wav


# ---------------------------------------------------------------------------
# Streaming loaders -- fetch only what we need, no full dataset download
# ---------------------------------------------------------------------------

def _load_librispeech_streaming(n: int, seed: int, clip_sec: dict, target_sr: int) -> list:
    """Stream LibriSpeech test-clean and pick *n* utterances."""
    from datasets import load_dataset

    ds = load_dataset(
        "librispeech_asr", "clean", split="test", streaming=True, trust_remote_code=True
    )
    ds = ds.shuffle(seed=seed, buffer_size=500)

    results = []
    for row in ds:
        if len(results) >= n:
            break
        audio = row["audio"]
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = audio["sampling_rate"]
        dur = len(wav) / sr
        if dur < clip_sec["min"] or dur > clip_sec["max"]:
            continue
        wav = _to_mono(wav)
        wav = _resample(wav, sr, target_sr)
        utt_id = f"en_{row['id']}"
        results.append({
            "utt_id": utt_id, "lang": "en",
            "wav": wav, "sr": target_sr,
            "dur_s": round(len(wav) / target_sr, 3),
        })
    return results


def _load_aishell_streaming(n: int, seed: int, clip_sec: dict, target_sr: int) -> list:
    """Stream an AISHELL mirror and pick *n* utterances."""
    from datasets import load_dataset

    mirrors = [
        ("carlot/AIShell", "test", None),
        ("speech_data/aishell", "test", None),
    ]

    for ds_id, split, lang in mirrors:
        try:
            kwargs = {"split": split, "streaming": True, "trust_remote_code": True}
            if lang:
                ds = load_dataset(ds_id, lang, **kwargs)
            else:
                ds = load_dataset(ds_id, **kwargs)
            ds = ds.shuffle(seed=seed, buffer_size=200)
            print(f"  AISHELL streaming from {ds_id}")

            results = []
            for row in ds:
                if len(results) >= n:
                    break
                audio = row["audio"]
                wav = np.asarray(audio["array"], dtype=np.float32)
                sr = audio["sampling_rate"]
                dur = len(wav) / sr
                if dur < clip_sec["min"] or dur > clip_sec["max"]:
                    continue
                wav = _to_mono(wav)
                wav = _resample(wav, sr, target_sr)
                idx = len(results)
                utt_id = f"zh_cn_{idx:04d}"
                results.append({
                    "utt_id": utt_id, "lang": "zh_cn",
                    "wav": wav, "sr": target_sr,
                    "dur_s": round(len(wav) / target_sr, 3),
                })
            return results
        except Exception as e:
            print(f"  Failed {ds_id}: {e}")
            continue

    print("  [WARN] All AISHELL mirrors failed, skipping zh-CN.")
    return []


def _load_cv_zh_tw_streaming(n: int, seed: int, clip_sec: dict, target_sr: int) -> list:
    """Stream Common Voice zh-TW and pick *n* utterances."""
    from datasets import load_dataset

    mirrors = [
        ("mozilla-foundation/common_voice_13_0", "zh-TW", "test"),
        ("mozilla-foundation/common_voice_11_0", "zh-TW", "test"),
    ]

    for ds_id, lang, split in mirrors:
        try:
            ds = load_dataset(
                ds_id, lang, split=split, streaming=True, trust_remote_code=True
            )
            ds = ds.shuffle(seed=seed, buffer_size=200)
            print(f"  Common Voice zh-TW streaming from {ds_id}")

            results = []
            for row in ds:
                if len(results) >= n:
                    break
                audio = row["audio"]
                wav = np.asarray(audio["array"], dtype=np.float32)
                sr = audio["sampling_rate"]
                dur = len(wav) / sr
                if dur < clip_sec["min"] or dur > clip_sec["max"]:
                    continue
                wav = _to_mono(wav)
                wav = _resample(wav, sr, target_sr)
                idx = len(results)
                utt_id = f"zh_tw_{idx:04d}"
                results.append({
                    "utt_id": utt_id, "lang": "zh_tw",
                    "wav": wav, "sr": target_sr,
                    "dur_s": round(len(wav) / target_sr, 3),
                })
            return results
        except Exception as e:
            print(f"  Failed {ds_id}: {e}")
            continue

    print("  [WARN] All Common Voice zh-TW mirrors failed, skipping zh-TW.")
    return []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = load_config()
    ds_cfg = cfg["dataset"]
    seed = ds_cfg["seed"]
    clip_sec = ds_cfg["clip_seconds"]
    target_sr = cfg["audio"]["sample_rate_hz"]
    per_lang = ds_cfg["per_lang"]

    print(f"[make_eval_set] seed={seed}, target_sr={target_sr}, per_lang={per_lang}")

    all_utts = []

    # ── EN ──
    print("[make_eval_set] Loading LibriSpeech EN (streaming) ...")
    try:
        en_utts = _load_librispeech_streaming(per_lang["en"], seed, clip_sec, target_sr)
        print(f"  -> got {len(en_utts)} EN utterances")
        all_utts.extend(en_utts)
    except Exception as e:
        print(f"  [FAIL] LibriSpeech: {e}")
        traceback.print_exc()

    # ── zh-CN ──
    print("[make_eval_set] Loading AISHELL zh-CN (streaming) ...")
    try:
        zh_cn_utts = _load_aishell_streaming(per_lang["zh_cn"], seed, clip_sec, target_sr)
        print(f"  -> got {len(zh_cn_utts)} zh-CN utterances")
        all_utts.extend(zh_cn_utts)
    except Exception as e:
        print(f"  [FAIL] AISHELL: {e}")
        traceback.print_exc()

    # ── zh-TW ──
    print("[make_eval_set] Loading Common Voice zh-TW (streaming) ...")
    try:
        zh_tw_utts = _load_cv_zh_tw_streaming(per_lang["zh_tw"], seed, clip_sec, target_sr)
        print(f"  -> got {len(zh_tw_utts)} zh-TW utterances")
        all_utts.extend(zh_tw_utts)
    except Exception as e:
        print(f"  [FAIL] Common Voice zh-TW: {e}")
        traceback.print_exc()

    if not all_utts:
        print("[make_eval_set] ERROR: No utterances collected! Check network / HF access.")
        sys.exit(1)

    # ── Write WAV files + manifest ──
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries = []

    for utt in all_utts:
        lang_dir = EVAL_DIR / utt["lang"]
        lang_dir.mkdir(parents=True, exist_ok=True)
        wav_path = lang_dir / f"{utt['utt_id']}.wav"
        sf.write(str(wav_path), utt["wav"], utt["sr"])
        rel_path = str(wav_path.relative_to(ROOT))
        manifest_entries.append({
            "utt_id": utt["utt_id"],
            "lang": utt["lang"],
            "path": rel_path,
            "dur_s": utt["dur_s"],
            "sr": utt["sr"],
        })

    manifest_path = EVAL_DIR / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"[make_eval_set] Wrote {len(manifest_entries)} files -> {EVAL_DIR}")
    print(f"[make_eval_set] Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
