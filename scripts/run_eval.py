#!/usr/bin/env python3
"""Main evaluation runner -- iterate all codecs x conditions x policies x PLC.

Reads config from ``configs/ims_neural_codec_eval.yaml``.
Outputs ``reports/metrics_raw.parquet`` and per-utterance WAV reconstructions.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
import yaml
from tqdm import tqdm

# ── Ensure project root is on sys.path ──
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from codec_wrappers import CODEC_REGISTRY, get_codec, list_codecs, _import_all_wrappers  # noqa: E402
from codec_wrappers.base import CodecWrapper, CodecMeta  # noqa: E402
from loss_sim.packetizer import packetize, packets_to_codes, Packet  # noqa: E402
from loss_sim.iid_loss import apply_iid_loss, get_iid_param_grid  # noqa: E402
from loss_sim.gilbert_elliott import apply_gilbert_elliott_loss, get_ge_param_grid  # noqa: E402
from drop_policy.random_drop import apply_random_drop  # noqa: E402
from drop_policy.importance_drop import apply_importance_drop  # noqa: E402
from plc.repeat_last import conceal_repeat_last  # noqa: E402
from plc.zero_fill import conceal_zero_fill  # noqa: E402
from plc.token_interp import conceal_token_interp  # noqa: E402
from metrics.pesq_eval import compute_pesq_nb  # noqa: E402
from metrics.stoi_eval import compute_stoi  # noqa: E402
from metrics.si_sdr import compute_si_sdr  # noqa: E402
from profiling.complexity import profile_codec, ComplexityResult  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "ims_neural_codec_eval.yaml"
MANIFEST_PATH = ROOT / "data" / "eval" / "manifest.jsonl"
REPORTS_DIR = ROOT / "reports"
RECON_DIR = ROOT / "data" / "reconstructions"

# PLC method registry
PLC_METHODS = {
    "repeat_last": conceal_repeat_last,
    "zero_fill": conceal_zero_fill,
    "token_interp": conceal_token_interp,
}

# Drop policy registry
DROP_POLICIES = {
    "random_drop": apply_random_drop,
    "importance_drop": None,  # handled separately with extra params
}


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_manifest() -> list[dict]:
    entries = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def load_wav(path: str, target_sr: int) -> torch.Tensor:
    """Load a WAV file and return (1, T) tensor at target_sr."""
    wav, sr = torchaudio.load(str(ROOT / path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav


def _resample_decoded(wav_hat: torch.Tensor, codec_sr: int, target_sr: int) -> torch.Tensor:
    """Resample decoded audio back to target_sr for fair metric comparison."""
    if codec_sr == target_sr:
        return wav_hat
    # Ensure 2D for resample: (1, T) or (B, T)
    if wav_hat.dim() == 1:
        wav_hat = wav_hat.unsqueeze(0)
    elif wav_hat.dim() == 3:
        wav_hat = wav_hat.squeeze(1)  # (B, 1, T) -> (B, T)
    wav_hat = torchaudio.functional.resample(wav_hat.cpu().float(), codec_sr, target_sr)
    return wav_hat


def compute_all_metrics(ref: torch.Tensor, deg: torch.Tensor, sr: int, compute_optional: bool = False) -> dict:
    """Compute PESQ NB, STOI, and optionally SI-SDR."""
    results = {}
    results["pesq_nb"] = compute_pesq_nb(ref, deg, sr)
    results["stoi"] = compute_stoi(ref, deg, sr)
    if compute_optional:
        results["si_sdr"] = compute_si_sdr(ref, deg, sr)
    return results


def _deep_copy_packets(packets: list[Packet]) -> list[Packet]:
    """Deep-copy a packet list so loss/drop/plc mutations don't leak."""
    new_packets = []
    for pkt in packets:
        new_pkt = Packet(
            seq=pkt.seq,
            time_ms=pkt.time_ms,
            tokens=pkt.tokens.clone() if isinstance(pkt.tokens, torch.Tensor) else pkt.tokens,
            is_anchor=pkt.is_anchor,
            lost=pkt.lost,
            codebook_indices=pkt.codebook_indices.clone() if isinstance(pkt.codebook_indices, torch.Tensor) else pkt.codebook_indices,
        )
        new_packets.append(new_pkt)
    return new_packets


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_evaluation() -> None:
    cfg = load_config()
    target_sr = cfg["audio"]["sample_rate_hz"]
    latency_budget = cfg["audio"]["latency_budget_ms"]
    compute_si_sdr_flag = "si_sdr" in cfg["metrics"].get("optional", [])
    trials_per_condition = cfg["loss"]["trials_per_condition"]
    rtp_frame_ms = cfg["packetization"]["rtp_frame_ms"]
    pack_modes = cfg["packetization"]["modes"]

    # ── Build param grids ──
    loss_grids = {}
    for lm in cfg["loss"]["models"]:
        if lm["name"] == "iid":
            loss_grids["iid"] = get_iid_param_grid(lm["loss_rates"])
        elif lm["name"] == "gilbert_elliott":
            loss_grids["gilbert_elliott"] = get_ge_param_grid(
                lm["avg_loss_rates"], lm["avg_burst_lengths_packets"]
            )

    # ── PLC methods ──
    plc_names = cfg["plc"]["concealment_methods"] if cfg["plc"]["enabled"] else []

    # ── Drop policy config ──
    drop_policy_cfgs = cfg["drop_policy"]
    importance_rules = {}
    for dp in drop_policy_cfgs:
        if isinstance(dp, dict) and dp.get("name") == "importance_drop":
            importance_rules = dp.get("rules", {})

    # ── Candidate list ──
    _import_all_wrappers()
    candidates = cfg["candidates_must_test"]
    # Add optional candidates if present and uncommented
    for opt in cfg.get("candidates_optional", []) or []:
        if opt not in candidates:
            candidates.append(opt)

    print(f"[run_eval] Candidates: {candidates}")
    print(f"[run_eval] Pack modes: {pack_modes}")
    print(f"[run_eval] Loss models: {list(loss_grids.keys())}")
    print(f"[run_eval] PLC methods: {plc_names}")

    # ── Load manifest ──
    manifest = load_manifest()
    print(f"[run_eval] Loaded {len(manifest)} utterances from manifest")

    # ── Results accumulator ──
    all_rows: list[dict] = []
    complexity_rows: list[dict] = []
    streaming_rows: list[dict] = []

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RECON_DIR.mkdir(parents=True, exist_ok=True)

    # ── Main loop: iterate ALL candidates (Rule 0) ──
    for codec_name in tqdm(candidates, desc="Codecs"):
        print(f"\n{'='*60}")
        print(f"[run_eval] Testing codec: {codec_name}")
        print(f"{'='*60}")

        # Try to instantiate and load
        try:
            codec = get_codec(codec_name)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            codec.load(device)
            codec_ok = True
        except Exception as e:
            print(f"  [FAIL] Could not load '{codec_name}': {e}")
            traceback.print_exc()
            all_rows.append({
                "codec": codec_name,
                "status": "FAIL",
                "reason": str(e),
            })
            continue

        # ── Streaming smoke-test ──
        try:
            streaming_result = codec.streaming_smoketest(
                chunk_ms=20,
                device=device,
                latency_budget_ms=latency_budget,
            )
            streaming_rows.append({
                "codec": codec_name,
                "lookahead_ms": streaming_result.lookahead_ms,
                "buffer_ms": streaming_result.buffer_ms,
                "algo_latency_ms": streaming_result.algo_latency_ms,
                "latency_ok": streaming_result.latency_ok,
                "processing_rtf": streaming_result.processing_rtf,
                "notes": streaming_result.notes,
            })
            print(f"  Streaming: latency={streaming_result.algo_latency_ms:.1f}ms "
                  f"ok={streaming_result.latency_ok} rtf={streaming_result.processing_rtf:.3f}")
        except Exception as e:
            print(f"  Streaming test failed: {e}")
            streaming_rows.append({"codec": codec_name, "latency_ok": False, "notes": str(e)})

        # ── Complexity profiling ──
        try:
            comp_results = profile_codec(codec, audio_dur_s=3.0, device_gpu=device)
            for component, cr in comp_results.items():
                complexity_rows.append({
                    "codec": codec_name,
                    "component": cr.component,
                    "params_total": cr.params_total,
                    "model_size_mb": cr.model_size_mb,
                    "flops_per_sec_audio": cr.flops_per_sec_audio,
                    "wmops_approx": cr.wmops_approx,
                    "rtf_cpu_1thread": cr.rtf_cpu_1thread,
                    "rtf_cpu_4thread": cr.rtf_cpu_4thread,
                    "rtf_gpu": cr.rtf_gpu,
                })
        except Exception as e:
            print(f"  Complexity profiling failed: {e}")

        # ── Per-utterance evaluation ──
        for utt in tqdm(manifest, desc=f"  {codec_name} utterances", leave=False):
            utt_id = utt["utt_id"]
            wav_ref = load_wav(utt["path"], target_sr)

            # ── Step 1: No-loss baseline ──
            try:
                tokens, meta = codec.encode(wav_ref, target_sr)
                wav_hat = codec.decode(tokens, meta)
                wav_hat = _resample_decoded(wav_hat, codec.native_sr, target_sr)
                metrics_noloss = compute_all_metrics(wav_ref, wav_hat, target_sr, compute_si_sdr_flag)
                row_base = {
                    "codec": codec_name,
                    "utt_id": utt_id,
                    "lang": utt["lang"],
                    "loss_model": "none",
                    "loss_rate": 0.0,
                    "burst_length": 0,
                    "packetization": "none",
                    "drop_policy": "none",
                    "plc_method": "none",
                    "trial": 0,
                    "bitrate_kbps": codec.get_bitrate_kbps(),
                    "status": "OK",
                    "reason": "",
                }
                row_base.update(metrics_noloss)
                all_rows.append(row_base)
            except Exception as e:
                all_rows.append({
                    "codec": codec_name,
                    "utt_id": utt_id,
                    "lang": utt["lang"],
                    "loss_model": "none",
                    "status": "FAIL",
                    "reason": str(e),
                })
                print(f"    [FAIL] {utt_id}: {e}")
                continue

            # ── Step 2: Loss sweep ──
            for pack_mode in pack_modes:
                try:
                    packets_base = packetize(
                        tokens, pack_mode, meta.frame_ms,
                        num_codebooks=meta.num_codebooks,
                        rtp_frame_ms=rtp_frame_ms,
                    )
                except Exception as e:
                    print(f"    [FAIL] packetize {pack_mode}: {e}")
                    continue

                for loss_type, param_grid in loss_grids.items():
                    for loss_params in param_grid:
                        for trial in range(trials_per_condition):
                            seed = 42 + trial * 1000

                            # Apply loss
                            packets_lossy = _deep_copy_packets(packets_base)
                            try:
                                if loss_type == "iid":
                                    apply_iid_loss(packets_lossy, loss_params["loss_rate"], seed)
                                    lr_label = loss_params["loss_rate"]
                                    bl_label = 0
                                elif loss_type == "gilbert_elliott":
                                    apply_gilbert_elliott_loss(
                                        packets_lossy,
                                        loss_params["avg_loss_rate"],
                                        loss_params["avg_burst_length"],
                                        seed,
                                    )
                                    lr_label = loss_params["avg_loss_rate"]
                                    bl_label = loss_params["avg_burst_length"]
                            except Exception as e:
                                continue

                            # ── Drop policies ──
                            for dp_name in ["random_drop", "importance_drop"]:
                                pkts_dropped = _deep_copy_packets(packets_lossy)

                                try:
                                    if dp_name == "random_drop":
                                        apply_random_drop(pkts_dropped)
                                    else:
                                        apply_importance_drop(
                                            pkts_dropped,
                                            importance_type=codec.importance_order(),
                                            num_codebooks=codec.get_num_codebooks(),
                                            config_rules=importance_rules,
                                        )
                                except Exception:
                                    continue

                                # ── PLC methods ──
                                for plc_name in plc_names:
                                    pkts_plc = _deep_copy_packets(pkts_dropped)

                                    try:
                                        plc_fn = PLC_METHODS[plc_name]
                                        plc_fn(pkts_plc)
                                    except Exception:
                                        continue

                                    # Reconstruct codes from packets
                                    try:
                                        codes_recon = packets_to_codes(
                                            pkts_plc,
                                            total_frames=meta.num_frames,
                                            num_codebooks=meta.num_codebooks,
                                        )
                                        wav_recon = codec.decode(codes_recon.to(device), meta)
                                        wav_recon = _resample_decoded(wav_recon, codec.native_sr, target_sr)
                                        m = compute_all_metrics(wav_ref, wav_recon, target_sr, compute_si_sdr_flag)

                                        row = {
                                            "codec": codec_name,
                                            "utt_id": utt_id,
                                            "lang": utt["lang"],
                                            "loss_model": loss_type,
                                            "loss_rate": lr_label,
                                            "burst_length": bl_label,
                                            "packetization": pack_mode,
                                            "drop_policy": dp_name,
                                            "plc_method": plc_name,
                                            "trial": trial,
                                            "bitrate_kbps": codec.get_bitrate_kbps(),
                                            "status": "OK",
                                            "reason": "",
                                        }
                                        row.update(m)
                                        all_rows.append(row)
                                    except Exception as e:
                                        all_rows.append({
                                            "codec": codec_name,
                                            "utt_id": utt_id,
                                            "lang": utt["lang"],
                                            "loss_model": loss_type,
                                            "loss_rate": lr_label,
                                            "burst_length": bl_label,
                                            "packetization": pack_mode,
                                            "drop_policy": dp_name,
                                            "plc_method": plc_name,
                                            "trial": trial,
                                            "status": "FAIL",
                                            "reason": str(e),
                                        })

    # ── Save results ──
    df_metrics = pd.DataFrame(all_rows)
    metrics_path = REPORTS_DIR / "metrics_raw.parquet"
    df_metrics.to_parquet(metrics_path, index=False)
    print(f"\n[run_eval] Saved {len(df_metrics)} rows → {metrics_path}")

    # Also save CSV for convenience
    df_metrics.to_csv(REPORTS_DIR / "metrics_raw.csv", index=False)

    if complexity_rows:
        df_comp = pd.DataFrame(complexity_rows)
        df_comp.to_csv(REPORTS_DIR / "complexity.csv", index=False)
        print(f"[run_eval] Saved complexity → {REPORTS_DIR / 'complexity.csv'}")

    if streaming_rows:
        df_stream = pd.DataFrame(streaming_rows)
        df_stream.to_csv(REPORTS_DIR / "latency_streaming.csv", index=False)
        print(f"[run_eval] Saved streaming → {REPORTS_DIR / 'latency_streaming.csv'}")

    print("[run_eval] Done!")


if __name__ == "__main__":
    run_evaluation()
