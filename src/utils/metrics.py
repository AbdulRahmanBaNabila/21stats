"""
metrics.py — Post-run metric computation from logged CSV data.

Provides rolling win-rate curves, convergence diagnostics, and
per-method summary statistics that feed into plotter.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


# ── Loading ───────────────────────────────────────────────────────────────────

def load_episodes(log_dir: str | Path) -> pd.DataFrame:
    """Load episodes.csv from a single run directory."""
    path = Path(log_dir) / "episodes.csv"
    return pd.read_csv(path)


def load_all_runs(experiment_log_dir: str | Path) -> Dict[str, pd.DataFrame]:
    """
    Load every run subdirectory inside an experiment log dir.

    Returns {run_name: DataFrame}.
    """
    root = Path(experiment_log_dir)
    runs = {}
    for d in sorted(root.iterdir()):
        ep_file = d / "episodes.csv"
        if d.is_dir() and ep_file.exists():
            runs[d.name] = pd.read_csv(ep_file)
    return runs


def load_accuracy_curves(experiment_log_dir: str | Path) -> Dict[str, pd.DataFrame]:
    """
    Load accuracy_curve.csv from every run subdirectory.

    Returns {run_name: DataFrame} with columns:
        episode, accuracy, deviation, n_states_visited
    """
    root = Path(experiment_log_dir)
    curves: Dict[str, pd.DataFrame] = {}
    for d in sorted(root.iterdir()):
        acc_file = d / "accuracy_curve.csv"
        if d.is_dir() and acc_file.exists():
            df = pd.read_csv(acc_file)
            df["accuracy"] = df["accuracy"].astype(float)
            df["deviation"] = df["deviation"].astype(float)
            curves[d.name] = df
    return curves


# ── Rolling metrics ───────────────────────────────────────────────────────────

def rolling_win_rate(
    df: pd.DataFrame,
    window: int = 10_000,
) -> pd.DataFrame:
    """
    Return DataFrame with columns [episode, win_rate, avg_reward].

    win_rate  : fraction of hands won in the rolling window.
    avg_reward: mean reward in the rolling window.
    """
    wins = (df["outcome"] == "win").astype(float)
    result = pd.DataFrame(
        {
            "episode": df["episode"],
            "win_rate": wins.rolling(window, min_periods=1).mean(),
            "avg_reward": df["reward"].rolling(window, min_periods=1).mean(),
        }
    )
    return result


def convergence_curve(
    df: pd.DataFrame,
    n_points: int = 500,
) -> pd.DataFrame:
    """
    Downsample to n_points for plotting convergence trajectories.
    """
    step = max(1, len(df) // n_points)
    sampled = df.iloc[::step].copy()
    return sampled


# ── Summary statistics ────────────────────────────────────────────────────────

def run_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Return a flat dict of aggregate statistics for a single run."""
    wins = df["outcome"] == "win"
    losses = df["outcome"] == "loss"
    pushes = df["outcome"] == "push"
    n = len(df)
    return {
        "total_episodes": n,
        "win_rate": wins.mean(),
        "loss_rate": losses.mean(),
        "push_rate": pushes.mean(),
        "avg_reward": df["reward"].mean(),
        "std_reward": df["reward"].std(),
        "final_win_rate_10k": wins.iloc[-10_000:].mean() if n >= 10_000 else wins.mean(),
    }


def compare_runs(runs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a comparison DataFrame: one row per run."""
    rows = []
    for name, df in runs.items():
        row = {"run": name, **run_summary(df)}
        rows.append(row)
    return pd.DataFrame(rows).set_index("run")


# ── Convergence detection ─────────────────────────────────────────────────────

def episodes_to_convergence(
    df: pd.DataFrame,
    target_win_rate: float = 0.425,
    tolerance: float = 0.005,
    window: int = 50_000,
) -> int | None:
    """
    Return the episode index at which rolling win-rate first stabilises
    within `tolerance` of `target_win_rate` for at least `window` episodes.
    Returns None if convergence not reached.
    """
    wr = rolling_win_rate(df, window=window)["win_rate"].values
    stable = np.abs(wr - target_win_rate) < tolerance
    # Find first run of `window` consecutive stable steps.
    for i in range(len(stable) - window):
        if stable[i : i + window].all():
            return int(df["episode"].iloc[i])
    return None
