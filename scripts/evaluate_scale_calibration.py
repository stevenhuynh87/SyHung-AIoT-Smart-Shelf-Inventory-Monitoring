"""Sprint 03-H2 & 03-H3: Linearity (<= 1% FS DoD) & Repeatability Evaluation Script.

Reads experimental benchtop calibration logs from CSV and checks whether the
physical load-cell + HX711 hardware meets Sprint 03 Definition of Done:
- Linearity error <= 1.0% of Full Scale (e.g., <= 50g on a 5000g load cell)
- Repeatability statistics across 30 place/remove trials (`mean`, `std`, `max_abs_err`)
Generates visual linearity and repeatability charts for the thesis manuscript.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class LinearityMetrics:
    """Linearity summary across reference weights."""

    levels: int
    full_scale_g: float
    max_abs_error_g: float
    max_fs_error_pct: float
    rmse_g: float
    r_squared: float
    passes_dod: bool


@dataclass(frozen=True)
class RepeatabilityMetrics:
    """Repeatability summary across N repeated place/remove trials."""

    trials: int
    reference_g: float
    mean_g: float
    std_g: float
    bias_g: float
    max_abs_error_g: float
    cv_pct: float


def evaluate_linearity(
    reference_grams: Sequence[float],
    measured_grams: Sequence[float],
    full_scale_g: float = 5000.0,
    dod_max_pct: float = 1.0,
) -> LinearityMetrics:
    """Evaluate load-cell linearity and Sprint 03 <= 1% FS DoD compliance."""
    if len(reference_grams) != len(measured_grams) or len(reference_grams) < 2:
        raise ValueError("Need at least 2 matching reference and measured weight points.")
    if full_scale_g <= 0:
        raise ValueError("full_scale_g must be positive.")

    ref = np.asarray(reference_grams, dtype=float)
    meas = np.asarray(measured_grams, dtype=float)
    errors = np.abs(meas - ref)
    max_abs_err = float(np.max(errors))
    max_fs_pct = (max_abs_err / full_scale_g) * 100.0
    rmse = float(np.sqrt(np.mean((meas - ref) ** 2)))

    ss_res = float(np.sum((meas - ref) ** 2))
    ss_tot = float(np.sum((meas - np.mean(meas)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    return LinearityMetrics(
        levels=len(ref),
        full_scale_g=float(full_scale_g),
        max_abs_error_g=max_abs_err,
        max_fs_error_pct=max_fs_pct,
        rmse_g=rmse,
        r_squared=r2,
        passes_dod=max_fs_pct <= dod_max_pct,
    )


def evaluate_repeatability(
    reference_g: float,
    measured_trials_g: Sequence[float],
) -> RepeatabilityMetrics:
    """Evaluate repeatability across repeated loading trials (e.g. 30 cycles)."""
    if len(measured_trials_g) < 2:
        raise ValueError("Need at least 2 repeatability trials.")

    arr = np.asarray(measured_trials_g, dtype=float)
    mean_g = float(np.mean(arr))
    std_g = float(np.std(arr, ddof=1))
    bias_g = mean_g - float(reference_g)
    max_abs_err = float(np.max(np.abs(arr - float(reference_g))))
    cv_pct = (std_g / mean_g * 100.0) if abs(mean_g) > 1e-9 else 0.0

    return RepeatabilityMetrics(
        trials=len(arr),
        reference_g=float(reference_g),
        mean_g=mean_g,
        std_g=std_g,
        bias_g=bias_g,
        max_abs_error_g=max_abs_err,
        cv_pct=cv_pct,
    )


def load_linearity_csv(path: Path) -> tuple[list[float], list[float]]:
    refs: list[float] = []
    meas: list[float] = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            refs.append(float(row["reference_g"]))
            meas.append(float(row["measured_g"]))
    return refs, meas


def load_repeatability_csv(path: Path) -> tuple[float, list[float]]:
    refs: list[float] = []
    meas: list[float] = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            refs.append(float(row["reference_g"]))
            meas.append(float(row["measured_g"]))
    if not refs:
        raise ValueError(f"No rows found in {path}")
    return refs[0], meas


def plot_linearity_chart(
    reference_g: Sequence[float],
    measured_g: Sequence[float],
    metrics: LinearityMetrics,
    output_png: Path,
) -> Path:
    """Save linearity scatter + ideal y=x line for Sprint 03 deliverables."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    ref = np.asarray(reference_g, dtype=float)
    meas = np.asarray(measured_g, dtype=float)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    max_val = max(float(np.max(ref)), float(np.max(meas)), 100.0)
    ax.plot([0, max_val], [0, max_val], linestyle="--", color="#64748b", label="Ideal Reference (y = x)")
    ax.scatter(ref, meas, color="#1d4ed8", s=65, zorder=3, label="Measured HX711 Mean")
    ax.set_xlabel("Reference Mass (g)")
    ax.set_ylabel("Measured Mass (g)")
    status = "PASS (<= 1.0% FS)" if metrics.passes_dod else "FAIL (> 1.0% FS)"
    ax.set_title(
        f"Sprint 03-H2 Load Cell Linearity ({status})\n"
        f"Max Error: {metrics.max_abs_error_g:.2f}g ({metrics.max_fs_error_pct:.3f}% FS) | R² = {metrics.r_squared:.5f}"
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)
    return output_png


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sprint 03-H2/H3 Linearity & Repeatability Evaluator")
    parser.add_argument("--linearity-csv", type=Path, required=True, help="CSV with reference_g,measured_g columns")
    parser.add_argument("--repeatability-csv", type=Path, help="Optional CSV with 30 repeatability trials")
    parser.add_argument("--full-scale-g", type=float, default=5000.0, help="Load cell capacity in grams (default: 5000)")
    parser.add_argument(
        "--output-png",
        type=Path,
        default=Path("output/sprint03/linearity_curve.png"),
        help="Linearity chart PNG output path",
    )
    args = parser.parse_args(argv)

    refs, meas = load_linearity_csv(args.linearity_csv)
    lin = evaluate_linearity(refs, meas, full_scale_g=args.full_scale_g)
    chart_path = plot_linearity_chart(refs, meas, lin, args.output_png)

    print("=== LINEARITY EVALUATION (S03-H2) ===")
    print(f"Levels          : {lin.levels}")
    print(f"Max Abs Error   : {lin.max_abs_error_g:.2f} g ({lin.max_fs_error_pct:.3f}% FS)")
    print(f"RMSE            : {lin.rmse_g:.2f} g")
    print(f"R^2             : {lin.r_squared:.5f}")
    print(f"Sprint 03 DoD   : {'PASS' if lin.passes_dod else 'FAIL'} (<= 1.0% FS)")
    print(f"Saved Chart     : {chart_path}")

    if args.repeatability_csv is not None:
        ref_val, trials = load_repeatability_csv(args.repeatability_csv)
        rep = evaluate_repeatability(ref_val, trials)
        print("\n=== REPEATABILITY EVALUATION (S03-H3) ===")
        print(f"Trials          : {rep.trials}")
        print(f"Reference Mass  : {rep.reference_g:.2f} g")
        print(f"Mean ± Std      : {rep.mean_g:.2f} ± {rep.std_g:.2f} g (CV={rep.cv_pct:.2f}%)")
        print(f"Bias / Max Err  : {rep.bias_g:+.2f} g / {rep.max_abs_error_g:.2f} g")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
