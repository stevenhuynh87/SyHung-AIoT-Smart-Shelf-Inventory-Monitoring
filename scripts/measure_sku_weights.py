"""Sprint 04 (S04-C3): SKU Mean Weight (mu_w) & Standard Deviation (sigma_w) Profiler.

Computes per-SKU weight statistics (count >= 30 check, mean mu_w, std sigma_w,
95% confidence interval, CV%, and inter-SKU separability) from:
  1. Offline CSV logs (`--input path/to/sku_samples.csv`)
  2. Live ESP32 Serial stream (`--port COM3 --sku coca_cola_330ml --samples 35`)
  3. Synthetic demonstration dataset (`--demo`) for offline verification.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MIN_SAMPLES_PER_SKU = 30


@dataclass(frozen=True)
class SkuWeightStats:
    """Statistical profile for a single retail SKU."""

    sku: str
    sample_count: int
    meets_min_30: bool
    mu_w_g: float
    sigma_w_g: float
    cv_percent: float
    min_g: float
    max_g: float
    ci95_half_width_g: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_sku_statistics(
    df: pd.DataFrame,
    sku_col: str = "sku",
    weight_col: str = "weight_grams",
    min_samples: int = MIN_SAMPLES_PER_SKU,
) -> list[SkuWeightStats]:
    """Compute mu_w, sigma_w, CV%, and sample-count compliance for each SKU."""
    if sku_col not in df.columns:
        raise ValueError(f"Missing SKU column {sku_col!r} in input data.")
    if weight_col not in df.columns:
        if "filtered_grams" in df.columns:
            weight_col = "filtered_grams"
        else:
            raise ValueError(f"Missing weight column {weight_col!r} in input data.")

    results: list[SkuWeightStats] = []
    for sku_name, group in df.groupby(sku_col, sort=True):
        vals = pd.to_numeric(group[weight_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        n = int(len(vals))
        if n == 0:
            continue
        mu = float(np.mean(vals))
        sigma = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        cv = (sigma / mu * 100.0) if mu > 0 else 0.0
        ci95 = 1.96 * sigma / np.sqrt(n) if n > 1 else 0.0
        results.append(
            SkuWeightStats(
                sku=str(sku_name),
                sample_count=n,
                meets_min_30=(n >= min_samples),
                mu_w_g=round(mu, 2),
                sigma_w_g=round(sigma, 3),
                cv_percent=round(cv, 3),
                min_g=round(float(np.min(vals)), 2),
                max_g=round(float(np.max(vals)), 2),
                ci95_half_width_g=round(float(ci95), 3),
            )
        )
    return results


def generate_demo_sku_samples(
    samples_per_sku: int = 35,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic synthetic samples (>=30 per SKU) for 5 common retail SKUs."""
    rng = np.random.default_rng(seed)
    catalog = [
        ("coca_cola_330ml", 355.0, 1.8),
        ("aquafina_500ml", 522.0, 2.2),
        ("vinamilk_180ml", 198.0, 1.4),
        ("omachi_cup_noodle", 82.0, 1.1),
        ("oreo_pack_120g", 132.0, 1.5),
    ]
    rows: list[dict[str, object]] = []
    for sku, mean_g, std_g in catalog:
        measurements = rng.normal(loc=mean_g, scale=std_g, size=samples_per_sku)
        for idx, val in enumerate(measurements, start=1):
            rows.append(
                {
                    "sku": sku,
                    "sample_idx": idx,
                    "weight_grams": round(float(val), 2),
                }
            )
    return pd.DataFrame(rows)


def capture_live_sku_samples(
    port: str,
    baudrate: int,
    sku: str,
    target_samples: int = 35,
) -> pd.DataFrame:
    """Capture settled weight samples for one SKU from ESP32 Serial (lazy pyserial import)."""
    try:
        import serial  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "pyserial is required for live COM capture. Install with `pip install pyserial` "
            "or use `--input` / `--demo`."
        ) from exc

    rows: list[dict[str, object]] = []
    with serial.Serial(port=port, baudrate=baudrate, timeout=1.0) as ser:
        while len(rows) < target_samples:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line or not raw_line.startswith("{"):
                continue
            try:
                data = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if not bool(data.get("is_settled", True)):
                continue
            weight_g = float(data.get("filtered_grams", 0.0))
            rows.append(
                {
                    "sku": sku,
                    "sample_idx": len(rows) + 1,
                    "weight_grams": round(weight_g, 2),
                }
            )
    return pd.DataFrame(rows)


def plot_sku_distributions(
    df: pd.DataFrame,
    stats: Iterable[SkuWeightStats],
    output_png: Path,
    sku_col: str = "sku",
    weight_col: str = "weight_grams",
) -> None:
    """Render boxplot + mean/std summary chart for measured SKUs."""
    stats_list = list(stats)
    if not stats_list:
        return

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
    labels = [s.sku for s in stats_list]
    grouped = [
        pd.to_numeric(df.loc[df[sku_col] == s.sku, weight_col], errors="coerce").dropna().to_numpy()
        for s in stats_list
    ]
    ax.boxplot(grouped, tick_labels=labels, patch_artist=True)
    for idx, s in enumerate(stats_list, start=1):
        ax.text(
            idx,
            s.max_g + 8.0,
            f"mu={s.mu_w_g:.1f}g\nsig={s.sigma_w_g:.2f}g\nn={s.sample_count}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title("Sprint 04 SKU Weight Profiling (mu_w & sigma_w, N >= 30)")
    ax.set_ylabel("Weight (grams)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)


def format_stats_markdown(stats: Iterable[SkuWeightStats]) -> str:
    """Format SKU statistics into a thesis-ready Markdown table."""
    lines = [
        "| SKU | N mẫu | Đạt >=30 | Trung bình $\\mu_w$ (g) | Độ lệch chuẩn $\\sigma_w$ (g) | CV (%) | 95% CI (±g) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in stats:
        ok = "PASS" if s.meets_min_30 else "FAIL"
        lines.append(
            f"| `{s.sku}` | {s.sample_count} | {ok} | {s.mu_w_g:.2f} | {s.sigma_w_g:.3f} | "
            f"{s.cv_percent:.3f}% | ±{s.ci95_half_width_g:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure per-SKU mu_w and sigma_w (Sprint 04 S04-C3).")
    parser.add_argument("--demo", action="store_true", help="Generate synthetic 5-SKU dataset (35 samples each).")
    parser.add_argument("--input", type=Path, help="Path to CSV with columns `sku,weight_grams`.")
    parser.add_argument("--port", type=str, help="Serial COM port for live ESP32 capture.")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate.")
    parser.add_argument("--sku", type=str, default="sku_sample", help="SKU label when capturing via --port.")
    parser.add_argument("--samples", type=int, default=35, help="Target samples per SKU (>=30).")
    parser.add_argument("--output-csv", type=Path, default=Path("output/sprint04/sku_weight_stats.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("output/sprint04/sku_weight_stats.md"))
    parser.add_argument("--output-png", type=Path, default=Path("output/sprint04/sku_weight_distribution.png"))
    args = parser.parse_args(argv)

    if args.demo:
        df = generate_demo_sku_samples(samples_per_sku=max(MIN_SAMPLES_PER_SKU, args.samples))
    elif args.input is not None:
        df = pd.read_csv(args.input)
    elif args.port is not None:
        df = capture_live_sku_samples(args.port, args.baud, args.sku, target_samples=args.samples)
    else:
        parser.error("Specify one of --demo, --input, or --port.")
        return 2

    weight_col = "weight_grams" if "weight_grams" in df.columns else "filtered_grams"
    stats = compute_sku_statistics(df, sku_col="sku", weight_col=weight_col)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([s.to_dict() for s in stats]).to_csv(args.output_csv, index=False)

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(format_stats_markdown(stats), encoding="utf-8")

    plot_sku_distributions(df, stats, args.output_png, sku_col="sku", weight_col=weight_col)
    print(format_stats_markdown(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
