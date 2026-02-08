#!/usr/bin/env python3
"""Generate markdown report tables from raw evaluation results.

Reads:
  - reports/metrics_raw.parquet  (or .csv)
  - reports/complexity.csv
  - reports/latency_streaming.csv

Produces:
  1. reports/no_loss_leaderboard.md
  2. reports/robustness_table.md
  3. reports/importance_gain.md
  4. reports/robustness_curves/*.csv  (for plotting)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from tabulate import tabulate

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPORTS_DIR = ROOT / "reports"
CURVES_DIR = REPORTS_DIR / "robustness_curves"


def load_metrics() -> pd.DataFrame:
    """Load the raw metrics DataFrame."""
    parquet = REPORTS_DIR / "metrics_raw.parquet"
    csv = REPORTS_DIR / "metrics_raw.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    elif csv.exists():
        return pd.read_csv(csv)
    else:
        raise FileNotFoundError("No metrics_raw.parquet or .csv found in reports/")


def load_complexity() -> pd.DataFrame | None:
    p = REPORTS_DIR / "complexity.csv"
    return pd.read_csv(p) if p.exists() else None


def load_streaming() -> pd.DataFrame | None:
    p = REPORTS_DIR / "latency_streaming.csv"
    return pd.read_csv(p) if p.exists() else None


# ---------------------------------------------------------------------------
# 1. No-Loss Leaderboard
# ---------------------------------------------------------------------------

def generate_no_loss_leaderboard(df: pd.DataFrame) -> str:
    """Table 1: No-loss codec comparison."""
    noloss = df[df["loss_model"] == "none"].copy()
    if noloss.empty:
        return "# No-Loss Leaderboard\n\nNo data available.\n"

    # Average over utterances
    agg = noloss.groupby("codec").agg(
        bitrate_kbps=("bitrate_kbps", "first"),
        pesq_nb=("pesq_nb", "mean"),
        stoi=("stoi", "mean"),
        status=("status", "first"),
    ).reset_index()

    # Merge complexity data if available
    df_comp = load_complexity()
    if df_comp is not None:
        # Pivot encoder/decoder into separate columns
        enc = df_comp[df_comp["component"] == "encoder"].rename(columns={
            "params_total": "enc_params",
            "flops_per_sec_audio": "enc_flops_s",
            "wmops_approx": "enc_wmops",
            "rtf_cpu_1thread": "rtf_enc_cpu1",
            "rtf_cpu_4thread": "rtf_enc_cpu4",
            "rtf_gpu": "rtf_enc_gpu",
        })[["codec", "enc_params", "enc_flops_s", "enc_wmops", "rtf_enc_cpu1", "rtf_enc_cpu4", "rtf_enc_gpu"]]

        dec = df_comp[df_comp["component"] == "decoder"].rename(columns={
            "params_total": "dec_params",
            "flops_per_sec_audio": "dec_flops_s",
            "wmops_approx": "dec_wmops",
            "rtf_cpu_1thread": "rtf_dec_cpu1",
            "rtf_cpu_4thread": "rtf_dec_cpu4",
            "rtf_gpu": "rtf_dec_gpu",
        })[["codec", "dec_params", "dec_flops_s", "dec_wmops", "rtf_dec_cpu1", "rtf_dec_cpu4", "rtf_dec_gpu"]]

        agg = agg.merge(enc, on="codec", how="left").merge(dec, on="codec", how="left")

    # Merge streaming/latency data
    df_stream = load_streaming()
    if df_stream is not None:
        agg = agg.merge(
            df_stream[["codec", "algo_latency_ms", "latency_ok"]],
            on="codec", how="left",
        )

    # Sort by PESQ descending
    agg = agg.sort_values("pesq_nb", ascending=False)

    md = "# No-Loss Leaderboard\n\n"
    md += tabulate(agg, headers="keys", tablefmt="github", showindex=False, floatfmt=".4f")
    md += "\n"
    return md


# ---------------------------------------------------------------------------
# 2. Robustness Table
# ---------------------------------------------------------------------------

def generate_robustness_table(df: pd.DataFrame) -> str:
    """Table 2: Robustness under packet loss."""
    loss_df = df[df["loss_model"] != "none"].copy()
    if loss_df.empty:
        return "# Robustness Table\n\nNo loss experiment data.\n"

    # Get no-loss baselines for delta computation
    noloss = df[df["loss_model"] == "none"].copy()
    noloss_avg = noloss.groupby("codec").agg(
        pesq_noloss=("pesq_nb", "mean"),
        stoi_noloss=("stoi", "mean"),
    ).reset_index()

    # Average over trials and utterances
    agg = loss_df.groupby(
        ["codec", "loss_model", "loss_rate", "burst_length", "packetization", "drop_policy", "plc_method"]
    ).agg(
        pesq_nb=("pesq_nb", "mean"),
        stoi=("stoi", "mean"),
        status=("status", "first"),
    ).reset_index()

    # Merge no-loss baselines for delta
    agg = agg.merge(noloss_avg, on="codec", how="left")
    agg["delta_pesq"] = agg["pesq_nb"] - agg.get("pesq_noloss", 0)
    agg["delta_stoi"] = agg["stoi"] - agg.get("stoi_noloss", 0)

    md = "# Robustness Table\n\n"

    # Split by loss model and packetization
    for loss_model in sorted(agg["loss_model"].unique()):
        for pack_mode in sorted(agg["packetization"].unique()):
            sub = agg[(agg["loss_model"] == loss_model) & (agg["packetization"] == pack_mode)]
            if sub.empty:
                continue
            md += f"## {loss_model.upper()} / {pack_mode}\n\n"
            display_cols = [
                "codec", "loss_rate", "burst_length", "drop_policy", "plc_method",
                "pesq_nb", "stoi", "delta_pesq", "delta_stoi", "status",
            ]
            display_cols = [c for c in display_cols if c in sub.columns]
            md += tabulate(
                sub[display_cols].sort_values(["loss_rate", "codec"]),
                headers="keys", tablefmt="github", showindex=False, floatfmt=".4f",
            )
            md += "\n\n"

    return md


# ---------------------------------------------------------------------------
# 3. Importance-Drop Gain
# ---------------------------------------------------------------------------

def generate_importance_gain(df: pd.DataFrame) -> str:
    """Table 3: Compare importance_drop vs random_drop."""
    loss_df = df[df["loss_model"] != "none"].copy()
    if loss_df.empty:
        return "# Importance-Drop Gain\n\nNo data.\n"

    # Average over trials and utterances for each (codec, loss, pack, drop_policy, plc)
    agg = loss_df.groupby(
        ["codec", "loss_model", "loss_rate", "burst_length", "packetization", "drop_policy", "plc_method"]
    ).agg(
        pesq_nb=("pesq_nb", "mean"),
        stoi=("stoi", "mean"),
    ).reset_index()

    # Pivot: random_drop vs importance_drop
    random_rows = agg[agg["drop_policy"] == "random_drop"].copy()
    importance_rows = agg[agg["drop_policy"] == "importance_drop"].copy()

    if random_rows.empty or importance_rows.empty:
        return "# Importance-Drop Gain\n\nInsufficient data (need both drop policies).\n"

    merge_keys = ["codec", "loss_model", "loss_rate", "burst_length", "packetization", "plc_method"]
    merged = random_rows.merge(
        importance_rows, on=merge_keys, suffixes=("_rand", "_imp"), how="inner"
    )

    if merged.empty:
        return "# Importance-Drop Gain\n\nNo matching conditions.\n"

    merged["pesq_gain"] = merged["pesq_nb_imp"] - merged["pesq_nb_rand"]
    merged["stoi_gain"] = merged["stoi_imp"] - merged["stoi_rand"]

    # Average gains per codec and loss condition
    gain_agg = merged.groupby(
        ["codec", "loss_model", "packetization", "loss_rate"]
    ).agg(
        pesq_gain_vs_random=("pesq_gain", "mean"),
        stoi_gain_vs_random=("stoi_gain", "mean"),
    ).reset_index().sort_values(["codec", "loss_rate"])

    md = "# Importance-Drop Gain\n\n"
    md += "Positive values mean importance-aware dropping outperforms random dropping.\n\n"
    md += tabulate(gain_agg, headers="keys", tablefmt="github", showindex=False, floatfmt=".4f")
    md += "\n"
    return md


# ---------------------------------------------------------------------------
# 4. Robustness curves (CSV for plotting)
# ---------------------------------------------------------------------------

def generate_robustness_curves(df: pd.DataFrame) -> None:
    """Export per-condition CSV files for charting."""
    CURVES_DIR.mkdir(parents=True, exist_ok=True)

    loss_df = df[df["loss_model"] != "none"].copy()
    if loss_df.empty:
        return

    # Average over trials and utterances
    agg = loss_df.groupby(
        ["codec", "loss_model", "loss_rate", "burst_length", "packetization", "drop_policy", "plc_method"]
    ).agg(
        pesq_nb=("pesq_nb", "mean"),
        stoi=("stoi", "mean"),
    ).reset_index()

    for loss_model in agg["loss_model"].unique():
        for pack_mode in agg["packetization"].unique():
            sub = agg[(agg["loss_model"] == loss_model) & (agg["packetization"] == pack_mode)]
            fname = f"{loss_model}_{pack_mode}.csv"
            sub.to_csv(CURVES_DIR / fname, index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("[generate_reports] Loading metrics …")
    df = load_metrics()
    print(f"  Loaded {len(df)} rows")

    # Table 1
    md1 = generate_no_loss_leaderboard(df)
    p1 = REPORTS_DIR / "no_loss_leaderboard.md"
    p1.write_text(md1, encoding="utf-8")
    print(f"  → {p1}")

    # Table 2
    md2 = generate_robustness_table(df)
    p2 = REPORTS_DIR / "robustness_table.md"
    p2.write_text(md2, encoding="utf-8")
    print(f"  → {p2}")

    # Table 3
    md3 = generate_importance_gain(df)
    p3 = REPORTS_DIR / "importance_gain.md"
    p3.write_text(md3, encoding="utf-8")
    print(f"  → {p3}")

    # Robustness curves
    generate_robustness_curves(df)
    print(f"  → {CURVES_DIR}/")

    # Combined summary
    summary = f"{md1}\n---\n\n{md2}\n---\n\n{md3}"
    summary_path = REPORTS_DIR / "metrics_summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    print(f"  → {summary_path}")

    print("[generate_reports] Done!")


if __name__ == "__main__":
    main()
