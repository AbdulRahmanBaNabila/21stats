"""
logger.py — Structured logging for experiments.

Writes three artefacts per run:
  1. <log_dir>/episodes.csv       — one row per episode.
  2. <log_dir>/accuracy_curve.csv — accuracy vs basic strategy at checkpoints.
  3. <log_dir>/run_meta.json      — hyperparameters and run identity.

All consumers (plotter.py, notebooks) read these files.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any


class ExperimentLogger:
    """
    Lightweight CSV + JSON logger.

    Parameters
    ----------
    log_dir : directory for this run's artefacts (created if absent).
    run_name: human-readable label (agent name, method, etc.).
    meta    : dict of hyperparameters / run config to persist as JSON.
    checkpoint_every: flush episode buffer to disk every N episodes (default 10 000).
    """

    EPISODE_FIELDS = [
        "episode",
        "reward",
        "outcome",           # "win" | "loss" | "push"
        "player_total",
        "dealer_total",
        "actions_taken",     # comma-separated action codes
        "episodes_per_sec",  # throughput sample
    ]

    ACCURACY_FIELDS = [
        "episode",
        "accuracy",          # fraction of states matching basic strategy  [0, 1]
        "deviation",         # 1 - accuracy
        "n_states_visited",  # number of unique states in the Q-table so far
    ]

    def __init__(
        self,
        log_dir: str | Path,
        run_name: str,
        meta: dict[str, Any] | None = None,
        checkpoint_every: int = 10_000,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.checkpoint_every = checkpoint_every

        self._episode_path  = self.log_dir / "episodes.csv"
        self._accuracy_path = self.log_dir / "accuracy_curve.csv"
        self._meta_path     = self.log_dir / "run_meta.json"

        # Write metadata once.
        run_meta = {
            "run_name": run_name,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **(meta or {}),
        }
        self._meta_path.write_text(json.dumps(run_meta, indent=2))

        # Open episode CSV writer.
        self._csv_file = open(self._episode_path, "w", newline="")
        self._writer = csv.DictWriter(self._csv_file, fieldnames=self.EPISODE_FIELDS)
        self._writer.writeheader()

        # Open accuracy CSV writer (one row per eval checkpoint).
        self._acc_file = open(self._accuracy_path, "w", newline="")
        self._acc_writer = csv.DictWriter(self._acc_file, fieldnames=self.ACCURACY_FIELDS)
        self._acc_writer.writeheader()

        self._buffer: list[dict] = []
        self._t0 = time.perf_counter()
        self._last_t = self._t0
        self._last_ep = 0

    # ── Episode logging ───────────────────────────────────────────────────────

    def log_episode(
        self,
        episode: int,
        reward: float,
        outcome: str,
        player_total: int,
        dealer_total: int,
        actions: list[int],
    ) -> None:
        now = time.perf_counter()
        elapsed = now - self._last_t or 1e-9
        eps = (episode - self._last_ep) / elapsed

        row = {
            "episode": episode,
            "reward": reward,
            "outcome": outcome,
            "player_total": player_total,
            "dealer_total": dealer_total,
            "actions_taken": ",".join(map(str, actions)),
            "episodes_per_sec": f"{eps:.1f}",
        }
        self._buffer.append(row)

        if len(self._buffer) >= self.checkpoint_every:
            self._flush()
            self._last_t = now
            self._last_ep = episode

    # ── Accuracy checkpoint logging ───────────────────────────────────────────

    def log_accuracy_checkpoint(
        self,
        episode: int,
        accuracy: float,
        n_states_visited: int,
    ) -> None:
        """
        Record the agent's current policy accuracy vs basic strategy.

        Called externally (from the experiment runner) every eval_every episodes.

        Parameters
        ----------
        episode         : current training episode number.
        accuracy        : fraction of (dealer, total, soft) states where the
                          agent's greedy action matches basic strategy [0, 1].
        n_states_visited: number of unique states seen so far (len of Q-table).
        """
        row = {
            "episode": episode,
            "accuracy": f"{accuracy:.6f}",
            "deviation": f"{1.0 - accuracy:.6f}",
            "n_states_visited": n_states_visited,
        }
        self._acc_writer.writerow(row)
        self._acc_file.flush()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _flush(self) -> None:
        self._writer.writerows(self._buffer)
        self._csv_file.flush()
        self._buffer.clear()

    def close(self) -> None:
        self._flush()
        self._csv_file.close()
        self._acc_file.close()
        # Append final timing to meta.
        meta = json.loads(self._meta_path.read_text())
        meta["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        meta["total_seconds"] = round(time.perf_counter() - self._t0, 1)
        self._meta_path.write_text(json.dumps(meta, indent=2))

    def __enter__(self) -> "ExperimentLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
