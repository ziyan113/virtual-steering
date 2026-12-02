"""Log raw vs. One-Euro filtered steering angles to CSV and plot comparison charts."""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from core.signal_filter import OneEuroFilter

DEFAULT_CSV_PATH = Path("benchmarks/filter_telemetry.csv")
DEFAULT_PLOT_PATH = Path("benchmarks/filter_comparison.png")


@dataclass
class BenchmarkMetrics:
    """Quantitative smoothing and responsiveness metrics."""

    raw_idle_rms: float
    filtered_idle_rms: float
    jitter_reduction_pct: float
    mean_turn_lag_ms: float


class FilterBenchmarkLogger:
    """Streams live or synthetic steering telemetry samples to CSV."""

    def __init__(self, csv_path: str | Path = DEFAULT_CSV_PATH) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(
            ["timestamp_s", "ground_truth", "raw_angle", "filtered_angle", "velocity", "cutoff_hz"]
        )

    def log(
        self,
        timestamp_s: float,
        raw_angle: float,
        filtered_angle: float,
        velocity: float = 0.0,
        cutoff_hz: float = 1.0,
        ground_truth: float | None = None,
    ) -> None:
        """Append one telemetry sample to the CSV log."""
        gt = "" if ground_truth is None else f"{ground_truth:.6f}"
        self._writer.writerow(
            [
                f"{timestamp_s:.6f}",
                gt,
                f"{raw_angle:.6f}",
                f"{filtered_angle:.6f}",
                f"{velocity:.6f}",
                f"{cutoff_hz:.6f}",
            ]
        )

    def close(self) -> None:
        """Flush and close the underlying CSV file handle."""
        if not self._file.closed:
            self._file.flush()
            self._file.close()


def generate_synthetic_trace(
    duration_s: float = 8.0,
    fps: float = 60.0,
    seed: int = 42,
    min_cutoff: float = 1.0,
    beta: float = 1.5,
    d_cutoff: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a steering trace with realistic MediaPipe landmark jitter and filter it."""
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * fps)
    timestamps = np.linspace(0.0, duration_s, n_samples, endpoint=False)

    # Smooth continuous driving trajectory: steady hold -> chicane -> rapid turn -> hold
    ground_truth = np.zeros(n_samples, dtype=float)
    for idx, t in enumerate(timestamps):
        if 2.0 <= t < 4.5:
            env = math.sin(math.pi * (t - 2.0) / 2.5)
            ground_truth[idx] = 0.72 * env * math.sin(2.0 * math.pi * 0.8 * (t - 2.0))
        elif 4.5 <= t < 6.5:
            entry = 0.5 * (1.0 + math.tanh(7.0 * (t - 4.9)))
            exit_ = 0.5 * (1.0 - math.tanh(7.0 * (t - 6.0)))
            ground_truth[idx] = 0.85 * entry * exit_

    # High-frequency webcam landmark jitter (~0.024 normalized RMS) + occasional micro-spikes
    jitter = rng.normal(0.0, 0.024, size=n_samples)
    spikes = rng.choice([0.0, 0.06, -0.06], size=n_samples, p=[0.97, 0.015, 0.015])
    raw = np.clip(ground_truth + jitter + spikes, -1.0, 1.0)

    euro = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    filtered = np.zeros(n_samples, dtype=float)
    velocities = np.zeros(n_samples, dtype=float)
    cutoffs = np.zeros(n_samples, dtype=float)

    for idx, (t, val) in enumerate(zip(timestamps, raw)):
        filtered[idx] = euro.filter(float(val), timestamp=float(t))
        velocities[idx] = abs(euro.last_velocity)
        cutoffs[idx] = euro.last_cutoff

    return timestamps, ground_truth, raw, filtered, velocities, cutoffs


def compute_metrics(
    timestamps: np.ndarray,
    ground_truth: np.ndarray | None,
    raw: np.ndarray,
    filtered: np.ndarray,
) -> BenchmarkMetrics:
    """Compute idle RMS jitter reduction and turn lag statistics."""
    if ground_truth is not None:
        # Evaluate steady idle hold after filter warm-up (excluding dynamic transitions)
        idle_mask = (np.abs(ground_truth) < 1e-3) & (timestamps >= 0.2) & (timestamps <= 1.9)
        if not np.any(idle_mask):
            idle_mask = np.abs(ground_truth) < 1e-3
        if np.any(idle_mask):
            raw_idle_rms = float(np.sqrt(np.mean((raw[idle_mask] - ground_truth[idle_mask]) ** 2)))
            filtered_idle_rms = float(
                np.sqrt(np.mean((filtered[idle_mask] - ground_truth[idle_mask]) ** 2))
            )
        else:
            raw_idle_rms = float(np.std(np.diff(raw)))
            filtered_idle_rms = float(np.std(np.diff(filtered)))
    else:
        raw_idle_rms = float(np.std(np.diff(raw)))
        filtered_idle_rms = float(np.std(np.diff(filtered)))

    reduction = (
        100.0 * (1.0 - (filtered_idle_rms / raw_idle_rms)) if raw_idle_rms > 1e-9 else 0.0
    )

    # Estimate lag via cross-correlation during active steering
    dt_ms = float(np.median(np.diff(timestamps)) * 1000.0) if len(timestamps) > 1 else 16.67
    ref = ground_truth if ground_truth is not None else raw
    corr = np.correlate(filtered - np.mean(filtered), ref - np.mean(ref), mode="full")
    lag_samples = int(np.argmax(corr) - (len(ref) - 1))
    mean_turn_lag_ms = max(0.0, lag_samples * dt_ms)

    return BenchmarkMetrics(
        raw_idle_rms=raw_idle_rms,
        filtered_idle_rms=filtered_idle_rms,
        jitter_reduction_pct=reduction,
        mean_turn_lag_ms=mean_turn_lag_ms,
    )


def save_comparison_plot(
    timestamps: np.ndarray,
    raw: np.ndarray,
    filtered: np.ndarray,
    cutoffs: np.ndarray,
    velocities: np.ndarray,
    output_path: str | Path = DEFAULT_PLOT_PATH,
    ground_truth: np.ndarray | None = None,
    metrics: BenchmarkMetrics | None = None,
) -> Path:
    """Render and save a two-panel Matplotlib comparison chart."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    fig.patch.set_facecolor("#0f141b")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161d27")
        ax.tick_params(colors="#d0d8e0")
        ax.grid(True, color="#263242", linestyle="--", linewidth=0.7, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color("#2e3b4e")

    if ground_truth is not None:
        ax1.plot(
            timestamps,
            ground_truth,
            label="Target Steering Trajectory",
            color="#6ee7b7",
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
        )
    ax1.plot(
        timestamps,
        raw,
        label="Raw Webcam Landmarks (Noisy)",
        color="#f87171",
        linewidth=1.0,
        alpha=0.55,
    )
    ax1.plot(
        timestamps,
        filtered,
        label="One-Euro Filtered Output",
        color="#38bdf8",
        linewidth=2.2,
    )

    title = "SteerCV One-Euro Filter: Jitter Suppression vs. Responsiveness"
    if metrics is not None:
        title += (
            f"\nIdle Jitter Reduction: {metrics.jitter_reduction_pct:.1f}%  |  "
            f"Estimated Lag: {metrics.mean_turn_lag_ms:.1f} ms"
        )
    ax1.set_title(title, color="#f1f5f9", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Steering Angle [-1, 1]", color="#cbd5e1")
    ax1.set_ylim(-1.12, 1.12)
    ax1.legend(loc="upper right", facecolor="#0f141b", edgecolor="#334155", labelcolor="#e2e8f0")

    ax2.plot(timestamps, cutoffs, label="Adaptive Cutoff $f_c$ (Hz)", color="#fbbf24", linewidth=1.8)
    ax2.plot(
        timestamps,
        velocities,
        label="Angular Speed $|\\dot{x}|$ (1/s)",
        color="#a78bfa",
        linewidth=1.1,
        alpha=0.8,
    )
    ax2.set_xlabel("Time (seconds)", color="#cbd5e1")
    ax2.set_ylabel("Cutoff / Speed", color="#cbd5e1")
    ax2.legend(loc="upper right", facecolor="#0f141b", edgecolor="#334155", labelcolor="#e2e8f0")

    fig.tight_layout()
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target


def run_benchmark(
    csv_in: str | Path | None = None,
    csv_out: str | Path = DEFAULT_CSV_PATH,
    plot_out: str | Path = DEFAULT_PLOT_PATH,
    min_cutoff: float = 1.0,
    beta: float = 1.5,
) -> tuple[Path, Path, BenchmarkMetrics]:
    """Run filter benchmark from an existing CSV or a generated synthetic trace."""
    if csv_in is not None and Path(csv_in).exists():
        rows = list(csv.DictReader(Path(csv_in).open("r", encoding="utf-8")))
        timestamps = np.array([float(r["timestamp_s"]) for r in rows], dtype=float)
        raw = np.array([float(r["raw_angle"]) for r in rows], dtype=float)
        filtered = np.array([float(r["filtered_angle"]) for r in rows], dtype=float)
        velocities = np.array([abs(float(r.get("velocity", 0.0))) for r in rows], dtype=float)
        cutoffs = np.array([float(r.get("cutoff_hz", min_cutoff)) for r in rows], dtype=float)
        gt_vals = [r.get("ground_truth", "") for r in rows]
        ground_truth = (
            np.array([float(v) for v in gt_vals], dtype=float) if all(gt_vals) else None
        )
        csv_path = Path(csv_in)
    else:
        timestamps, ground_truth, raw, filtered, velocities, cutoffs = generate_synthetic_trace(
            min_cutoff=min_cutoff, beta=beta
        )
        logger = FilterBenchmarkLogger(csv_out)
        try:
            for t, gt, r, f, v, c in zip(
                timestamps, ground_truth, raw, filtered, velocities, cutoffs
            ):
                logger.log(
                    timestamp_s=float(t),
                    raw_angle=float(r),
                    filtered_angle=float(f),
                    velocity=float(v),
                    cutoff_hz=float(c),
                    ground_truth=float(gt),
                )
        finally:
            logger.close()
        csv_path = Path(csv_out)

    metrics = compute_metrics(timestamps, ground_truth, raw, filtered)
    saved_plot = save_comparison_plot(
        timestamps=timestamps,
        raw=raw,
        filtered=filtered,
        cutoffs=cutoffs,
        velocities=velocities,
        output_path=plot_out,
        ground_truth=ground_truth,
        metrics=metrics,
    )
    return csv_path, saved_plot, metrics


def main() -> None:
    """CLI entrypoint for generating benchmark CSV logs and Matplotlib charts."""
    parser = argparse.ArgumentParser(
        description="Log raw vs. One-Euro filtered steering angles and render comparison chart."
    )
    parser.add_argument("--csv-in", type=str, default=None, help="Existing telemetry CSV to plot.")
    parser.add_argument(
        "--csv-out", type=str, default=str(DEFAULT_CSV_PATH), help="Output CSV path."
    )
    parser.add_argument(
        "--plot-out", type=str, default=str(DEFAULT_PLOT_PATH), help="Output PNG chart path."
    )
    parser.add_argument("--min-cutoff", type=float, default=1.0, help="One-Euro min_cutoff (Hz).")
    parser.add_argument("--beta", type=float, default=1.5, help="One-Euro beta coefficient.")
    args = parser.parse_args()

    csv_path, plot_path, metrics = run_benchmark(
        csv_in=args.csv_in,
        csv_out=args.csv_out,
        plot_out=args.plot_out,
        min_cutoff=args.min_cutoff,
        beta=args.beta,
    )
    print(f"Saved CSV telemetry: {csv_path}")
    print(f"Saved comparison chart: {plot_path}")
    print(
        f"Idle RMS: raw={metrics.raw_idle_rms:.4f}, filtered={metrics.filtered_idle_rms:.4f} "
        f"({metrics.jitter_reduction_pct:.1f}% reduction), lag={metrics.mean_turn_lag_ms:.1f} ms"
    )


if __name__ == "__main__":
    main()
