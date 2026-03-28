"""
plotter.py — Publication-quality plots for 21Beater experiments.

Output layout
-------------
  plots/individual/   — per-agent strategy heatmaps (hard / soft / pairs)
  plots/subplots/     — all agents as panel subplots per metric
  plots/combined/     — all agents overlaid on a single axes
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.utils.metrics import load_all_runs, load_accuracy_curves, rolling_win_rate
from src.utils.strategy_table import (
    _BASIC_HARD, _BASIC_SOFT, _DEALER_UPCARD_ORDER,
    basic_strategy_action,
)
from src.env.rules import STAND, HIT, DOUBLE, SPLIT

# ══════════════════════════════════════════════════════════════════════════════
# Global style
# ══════════════════════════════════════════════════════════════════════════════

_MONO_CANDIDATES = ["DejaVu Sans Mono", "Courier New", "Courier", "monospace"]

def _resolve_font(candidates: List[str]) -> str:
    available = {f.name for f in mpl.font_manager.fontManager.ttflist}
    for c in candidates:
        if c in available:
            return c
    return candidates[-1]

MONO_FONT = _resolve_font(_MONO_CANDIDATES)

RC = {
    "font.family":           "monospace",
    "font.monospace":        MONO_FONT,
    "font.size":             13,
    "axes.titlesize":        16,
    "axes.labelsize":        14,
    "xtick.labelsize":       12,
    "ytick.labelsize":       12,
    # Legend — explicit monospace + large enough to read in a PDF
    "legend.fontsize":       14,
    "legend.title_fontsize": 15,
    "legend.framealpha":     0.92,
    "legend.edgecolor":      "#cccccc",
    "lines.linewidth":       2.2,
    "axes.linewidth":        1.2,
    "grid.linewidth":        0.7,
    "figure.dpi":            300,
    "savefig.dpi":           300,
    "savefig.bbox":          "tight",
    "savefig.pad_inches":    0.15,
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "axes.grid":             True,
    "grid.alpha":            0.35,
    "grid.linestyle":        "--",
}
mpl.rcParams.update(RC)

# Wong (2011) colorblind-safe palette
PALETTE = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # pink
]

BASELINE_KW  = dict(color="#222222", linestyle="--", linewidth=1.8, zorder=3)
BASELINE_WIN = 0.425
BASELINE_ACC = 1.0

AGENT_NAMES = {
    "q_learning":                    "Q-Learning",
    "double_q_learning":             "Double Q-Learning",
    "sarsa":                         "SARSA",
    "expected_sarsa":                "Expected SARSA",
    "monte_carlo":                   "Monte Carlo",
    "td_lambda":                     "SARSA(\u03bb)",
    "q_learning_no_extras":          "No Side Players",
    "q_learning_1_random":           "1 Random Player",
    "q_learning_3_basic":            "3 Basic-Strategy Players",
    "q_learning_5_mixed":            "5 Mixed Players",
    "q_learning_5_hilo":             "5 Hi-Lo Players",
    "BasicState_NoCount":            "Agent A \u2014 Base State",
    "BasicState_HiLo_FlatBet":       "Agent B \u2014 +True Count",
    "BasicState_HiLo_BetAdjust":     "Agent C \u2014 +Bet Spread",
}

ACTION_ABBREV = {STAND: "S", HIT: "H", DOUBLE: "D", SPLIT: "P"}

def _pretty(name: str) -> str:
    return AGENT_NAMES.get(name, name.replace("_", " ").title())


# ══════════════════════════════════════════════════════════════════════════════
# Axis / format helpers
# ══════════════════════════════════════════════════════════════════════════════

def _millions_formatter(x: float, _pos) -> str:
    m = x / 1_000_000
    if m == 0:
        return "0"
    return f"{int(m)}M" if m == int(m) else f"{m:.1f}M"

def _pct_formatter(x: float, _pos) -> str:
    return f"{x * 100:.0f}%"

def _style_ax(ax: plt.Axes, xlabel: str = "Training Episodes",
              ylabel: str = "", title: str = "") -> None:
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    if title:
        ax.set_title(title, pad=10, fontweight="bold")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_millions_formatter))
    ax.tick_params(axis="both", which="both", length=4)

def _add_baseline(ax: plt.Axes, y: float, label: str) -> None:
    ax.axhline(y, label=label, **BASELINE_KW)

def _finalize(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"    Saved: {path.name}  →  {path.parent.name}/")

def _format_ep_tag(n: int) -> str:
    """Convert an episode count to a compact string: 5000000 → '5M', 500000 → '500k'."""
    if n >= 1_000_000:
        m = n / 1_000_000
        return f"{int(m)}M" if m == int(m) else f"{m:.1f}M"
    if n >= 1_000:
        k = n / 1_000
        return f"{int(k)}k" if k == int(k) else f"{k:.1f}k"
    return str(n)

def _tag_path(path: Path, ep_tag: str) -> Path:
    """Insert the episode tag into the filename stem: foo.png → foo_5M.png."""
    if not ep_tag:
        return path
    return path.with_name(f"{path.stem}_{ep_tag}{path.suffix}")

def _read_episode_count(log_root: Path) -> int | None:
    """Read the episode count from the first available run_meta.json."""
    for d in sorted(log_root.iterdir()):
        meta_path = d / "run_meta.json"
        if d.is_dir() and meta_path.exists():
            data = json.loads(meta_path.read_text())
            ep = data.get("episodes")
            if ep:
                return int(ep)
    return None

def _wr_data(df: pd.DataFrame, window: int) -> pd.DataFrame:
    return rolling_win_rate(df, window=window)

def _subplot_grid(n: int) -> Tuple[int, int]:
    ncols = min(n, 3)
    nrows = math.ceil(n / ncols)
    return nrows, ncols


# ══════════════════════════════════════════════════════════════════════════════
# Strategy heatmaps — per agent (individual/)
# ══════════════════════════════════════════════════════════════════════════════

# ── Basic strategy split table (H17, 6-deck, no surrender) ───────────────────
# Dealer upcards: 2  3  4  5  6  7  8  9  10  A
_BS_SPLITS: Dict[str, List[bool]] = {
    "2":   [True,  True,  True,  True,  True,  True,  False, False, False, False],
    "3":   [True,  True,  True,  True,  True,  True,  False, False, False, False],
    "4":   [False, False, False, True,  True,  False, False, False, False, False],
    "5":   [False, False, False, False, False, False, False, False, False, False],
    "6":   [True,  True,  True,  True,  True,  False, False, False, False, False],
    "7":   [True,  True,  True,  True,  True,  True,  False, False, False, False],
    "8":   [True,  True,  True,  True,  True,  True,  True,  True,  True,  True ],
    "9":   [True,  True,  True,  True,  True,  False, True,  True,  False, False],
    "10":  [False, False, False, False, False, False, False, False, False, False],
    "A":   [True,  True,  True,  True,  True,  True,  True,  True,  True,  True ],
}

# (display label, pair_str, player_total, usable_ace)
_PAIR_INFO: List[Tuple[str, str, int, bool]] = [
    ("A-A",  "A",  12, True ),
    ("2-2",  "2",  4,  False),
    ("3-3",  "3",  6,  False),
    ("4-4",  "4",  8,  False),
    ("5-5",  "5",  10, False),
    ("6-6",  "6",  12, False),
    ("7-7",  "7",  14, False),
    ("8-8",  "8",  16, False),
    ("9-9",  "9",  18, False),
    ("10-10","10", 20, False),
]

_DEALER_LABELS = ["2","3","4","5","6","7","8","9","10","A"]

# Heatmap colours
_COLOR_AGREE   = "#27AE60"   # green   — matches basic strategy
_COLOR_DISAGREE = "#C0392B"  # red     — deviates from basic strategy
_COLOR_UNKNOWN  = "#7F8C8D"  # grey    — state never visited

def _bs_action_for_pair(pair_str: str, col_idx: int,
                        total: int, soft: bool, dealer_val: int) -> int:
    """Return the full basic-strategy action for a pair state."""
    if _BS_SPLITS[pair_str][col_idx]:
        return SPLIT
    return basic_strategy_action((dealer_val, total, soft))


def _draw_heatmap_panel(
    ax: plt.Axes,
    row_labels: List[str],
    data_text: List[List[str]],   # agent action abbrev per cell
    data_color: List[List[str]],  # _COLOR_* per cell
    title: str,
    xlabel: str = "Dealer Upcard",
    ylabel: str = "",
) -> None:
    """Core renderer shared by hard / soft / pairs panels."""
    nrows = len(row_labels)
    ncols = len(_DEALER_LABELS)

    # Build numeric color matrix (0=unknown, 1=disagree, 2=agree)
    cmap = mpl.colors.ListedColormap([_COLOR_UNKNOWN, _COLOR_DISAGREE, _COLOR_AGREE])
    code = {"unknown": 0, "disagree": 1, "agree": 2}
    color_key = {_COLOR_UNKNOWN: 0, _COLOR_DISAGREE: 1, _COLOR_AGREE: 2}
    mat = np.array([[color_key[c] for c in row] for row in data_color], dtype=float)

    ax.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest")

    # Cell text
    for i in range(nrows):
        for j in range(ncols):
            txt = data_text[i][j]
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=11, fontweight="bold", color="white",
                    fontfamily="monospace")

    # Grid lines between cells
    ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Major ticks = labels
    ax.set_xticks(range(ncols))
    ax.set_xticklabels(_DEALER_LABELS, fontsize=11, fontfamily="monospace")
    ax.set_yticks(range(nrows))
    ax.set_yticklabels(row_labels, fontsize=11, fontfamily="monospace")

    ax.set_xlabel(xlabel, labelpad=6, fontsize=12)
    ax.set_ylabel(ylabel, labelpad=6, fontsize=12)
    ax.set_title(title, pad=8, fontsize=13, fontweight="bold")

    # Remove default grid (we draw our own white cell grid)
    ax.grid(which="major", visible=False)
    ax.spines[:].set_visible(False)


def _build_hard_panel(policy: Dict) -> Tuple[List, List, List]:
    """Return (row_labels, text_matrix, color_matrix) for hard hands."""
    hard_totals = list(range(5, 22))   # 5–21
    row_labels = [str(t) for t in hard_totals]
    text_mat, color_mat = [], []

    for total in hard_totals:
        txt_row, col_row = [], []
        for dealer_val in _DEALER_UPCARD_ORDER:
            state = (dealer_val, total, False)
            bs_act = basic_strategy_action(state)
            learned = policy.get(state)
            if learned is None:
                txt_row.append("·")
                col_row.append(_COLOR_UNKNOWN)
            else:
                txt_row.append(ACTION_ABBREV.get(learned, "?"))
                col_row.append(_COLOR_AGREE if learned == bs_act else _COLOR_DISAGREE)
        text_mat.append(txt_row)
        color_mat.append(col_row)

    return row_labels, text_mat, color_mat


def _build_soft_panel(policy: Dict) -> Tuple[List, List, List]:
    """Return (row_labels, text_matrix, color_matrix) for soft hands."""
    soft_totals = list(range(13, 22))  # soft 13–21
    row_labels = [f"A+{t-11}" if t <= 20 else "A+10" for t in soft_totals]
    text_mat, color_mat = [], []

    for total in soft_totals:
        txt_row, col_row = [], []
        for dealer_val in _DEALER_UPCARD_ORDER:
            state = (dealer_val, total, True)
            bs_act = basic_strategy_action(state)
            learned = policy.get(state)
            if learned is None:
                txt_row.append("·")
                col_row.append(_COLOR_UNKNOWN)
            else:
                txt_row.append(ACTION_ABBREV.get(learned, "?"))
                col_row.append(_COLOR_AGREE if learned == bs_act else _COLOR_DISAGREE)
        text_mat.append(txt_row)
        color_mat.append(col_row)

    return row_labels, text_mat, color_mat


def _build_splits_panel(policy: Dict) -> Tuple[List, List, List]:
    """Return (row_labels, text_matrix, color_matrix) for pair hands."""
    row_labels = [label for label, *_ in _PAIR_INFO]
    text_mat, color_mat = [], []

    for _label, pair_str, total, soft in _PAIR_INFO:
        txt_row, col_row = [], []
        for col_idx, dealer_val in enumerate(_DEALER_UPCARD_ORDER):
            state = (dealer_val, total, soft)
            bs_act = _bs_action_for_pair(pair_str, col_idx, total, soft, dealer_val)
            learned = policy.get(state)
            if learned is None:
                txt_row.append("·")
                col_row.append(_COLOR_UNKNOWN)
            else:
                txt_row.append(ACTION_ABBREV.get(learned, "?"))
                col_row.append(_COLOR_AGREE if learned == bs_act else _COLOR_DISAGREE)
        text_mat.append(txt_row)
        color_mat.append(col_row)

    return row_labels, text_mat, color_mat


def plot_strategy_heatmaps(result_root: Path, plot_dir: Path, experiment: int,
                           ep_tag: str = "") -> None:
    """
    For each agent, produce one figure with three side-by-side panels:
      [Hard Hands]  [Soft Hands]  [Pairs / Splits]

    Cells are coloured green (agrees with basic strategy) or red (deviates).
    Saved to plots/individual/strategy_<agent>.png
    """
    out_dir = plot_dir / "individual"
    out_dir.mkdir(parents=True, exist_ok=True)

    for agent_dir in sorted(result_root.iterdir()):
        if not agent_dir.is_dir():
            continue
        pkl_files = list(agent_dir.glob("*.pkl"))
        if not pkl_files:
            continue

        agent_name = agent_dir.name
        with open(pkl_files[0], "rb") as f:
            data = pickle.load(f)
        Q = data.get("Q", {})
        policy = {s: int(np.argmax(q)) for s, q in Q.items()}

        # Build the three panels
        hard_rows,   hard_text,   hard_col   = _build_hard_panel(policy)
        soft_rows,   soft_text,   soft_col   = _build_soft_panel(policy)
        split_rows,  split_text,  split_col  = _build_splits_panel(policy)

        # Width ratios: all 10 columns wide, height driven by row counts
        # Hard=17 rows, Soft=9 rows, Splits=10 rows — use gridspec heights
        n_hard  = len(hard_rows)
        n_soft  = len(soft_rows)
        n_split = len(split_rows)
        max_rows = max(n_hard, n_soft, n_split)

        fig = plt.figure(figsize=(24, 2.0 + max_rows * 0.52))
        gs = fig.add_gridspec(
            1, 3,
            wspace=0.38,
            left=0.06, right=0.97,
            top=0.88,  bottom=0.10,
        )

        ax_hard  = fig.add_subplot(gs[0, 0])
        ax_soft  = fig.add_subplot(gs[0, 1])
        ax_split = fig.add_subplot(gs[0, 2])

        _draw_heatmap_panel(ax_hard,  hard_rows,  hard_text,  hard_col,
                            title="Hard Hands", ylabel="Player Total")
        _draw_heatmap_panel(ax_soft,  soft_rows,  soft_text,  soft_col,
                            title="Soft Hands")
        _draw_heatmap_panel(ax_split, split_rows, split_text, split_col,
                            title="Pairs / Splits")

        # Shared legend
        legend_handles = [
            mpatches.Patch(color=_COLOR_AGREE,    label="Agrees with Basic Strategy"),
            mpatches.Patch(color=_COLOR_DISAGREE, label="Deviates from Basic Strategy"),
            mpatches.Patch(color=_COLOR_UNKNOWN,  label="State Not Visited"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=3,
            fontsize=13,
            framealpha=0.92,
            edgecolor="#cccccc",
            bbox_to_anchor=(0.5, 0.01),
        )

        fig.suptitle(
            f"Experiment {experiment}  —  {_pretty(agent_name)}\n"
            "Learned Strategy vs. Basic Strategy  (H = Hit, S = Stand, D = Double, P = Split,  · = Unvisited)",
            fontsize=15, fontweight="bold", y=0.97,
        )

        _finalize(fig, _tag_path(out_dir / f"strategy_{agent_name}.png", ep_tag))


# ══════════════════════════════════════════════════════════════════════════════
# Win-rate  —  subplots + combined
# ══════════════════════════════════════════════════════════════════════════════

def plot_win_rate_subplots(
    runs: Dict[str, pd.DataFrame],
    plot_dir: Path,
    window: int = 50_000,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    names = list(runs.keys())
    nrows, ncols = _subplot_grid(len(names))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 5.5 * nrows),
                             sharex=False, sharey=True)
    axes_flat = np.array(axes).flatten()

    for i, name in enumerate(names):
        ax = axes_flat[i]
        wr = _wr_data(runs[name], window)
        colour = PALETTE[i % len(PALETTE)]
        ax.plot(wr["episode"], wr["win_rate"], color=colour, label=_pretty(name))
        _add_baseline(ax, BASELINE_WIN, "Basic Strategy")
        ax.fill_between(wr["episode"], wr["win_rate"], BASELINE_WIN,
                        where=wr["win_rate"] >= BASELINE_WIN,
                        alpha=0.12, color=colour)
        _style_ax(ax,
                  ylabel="Win Rate" if i % ncols == 0 else "",
                  title=_pretty(name))
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct_formatter))
        ax.set_ylim(0.25, 0.58)
        ax.legend(loc="lower right")

    for j in range(len(names), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        f"Experiment {experiment} — Win Rate per RL Method\n"
        f"rolling {window // 1000}k-hand window  |  Basic Strategy baseline \u2248 42.5%",
        fontsize=16, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _finalize(fig, _tag_path(plot_dir / "subplots" / "win_rate_subplots.png", ep_tag))


def plot_win_rate_combined(
    runs: Dict[str, pd.DataFrame],
    plot_dir: Path,
    window: int = 50_000,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (name, df) in enumerate(runs.items()):
        wr = _wr_data(df, window)
        ax.plot(wr["episode"], wr["win_rate"],
                color=PALETTE[i % len(PALETTE)], label=_pretty(name))
    _add_baseline(ax, BASELINE_WIN, f"Basic Strategy (\u224842.5%)")
    _style_ax(ax,
              ylabel=f"Win Rate  (rolling {window // 1000}k hands)",
              title=f"Experiment {experiment} — Win Rate Convergence Across All RL Methods")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct_formatter))
    ax.set_ylim(0.25, 0.58)
    ax.legend(loc="lower right", ncol=2)
    _finalize(fig, _tag_path(plot_dir / "combined" / "win_rate_combined.png", ep_tag))


# ══════════════════════════════════════════════════════════════════════════════
# Average reward  —  subplots + combined
# ══════════════════════════════════════════════════════════════════════════════

def plot_avg_reward_subplots(
    runs: Dict[str, pd.DataFrame],
    plot_dir: Path,
    window: int = 50_000,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    names = list(runs.keys())
    nrows, ncols = _subplot_grid(len(names))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 5.5 * nrows),
                             sharex=False, sharey=True)
    axes_flat = np.array(axes).flatten()

    for i, name in enumerate(names):
        ax = axes_flat[i]
        wr = _wr_data(runs[name], window)
        ax.plot(wr["episode"], wr["avg_reward"], color=PALETTE[i % len(PALETTE)])
        ax.axhline(0, color="#555555", linestyle=":", linewidth=1.6, label="Break-even")
        _style_ax(ax,
                  ylabel=f"Avg. Reward  (rolling {window // 1000}k)" if i % ncols == 0 else "",
                  title=_pretty(name))
        ax.legend(loc="lower right")

    for j in range(len(names), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        f"Experiment {experiment} — Average Reward per Hand per RL Method",
        fontsize=16, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _finalize(fig, _tag_path(plot_dir / "subplots" / "avg_reward_subplots.png", ep_tag))


def plot_avg_reward_combined(
    runs: Dict[str, pd.DataFrame],
    plot_dir: Path,
    window: int = 50_000,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (name, df) in enumerate(runs.items()):
        wr = _wr_data(df, window)
        ax.plot(wr["episode"], wr["avg_reward"],
                color=PALETTE[i % len(PALETTE)], label=_pretty(name))
    ax.axhline(0, color="#555555", linestyle=":", linewidth=1.6, label="Break-even (0)")
    _style_ax(ax,
              ylabel=f"Avg. Reward per Hand  (rolling {window // 1000}k hands)",
              title=f"Experiment {experiment} — Average Reward per Hand Across All RL Methods")
    ax.legend(loc="lower right", ncol=2)
    _finalize(fig, _tag_path(plot_dir / "combined" / "avg_reward_combined.png", ep_tag))


# ══════════════════════════════════════════════════════════════════════════════
# Accuracy vs. basic strategy  —  subplots + combined
# ══════════════════════════════════════════════════════════════════════════════

def plot_accuracy_subplots(
    curves: Dict[str, pd.DataFrame],
    plot_dir: Path,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    names = list(curves.keys())
    nrows, ncols = _subplot_grid(len(names))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 5.5 * nrows),
                             sharex=False, sharey=True)
    axes_flat = np.array(axes).flatten()

    for i, name in enumerate(names):
        ax = axes_flat[i]
        df = curves[name]
        acc = df["accuracy"].astype(float)
        colour = PALETTE[i % len(PALETTE)]
        ax.plot(df["episode"], acc, color=colour, label=_pretty(name))
        ax.fill_between(df["episode"], acc, 0, alpha=0.09, color=colour)
        _add_baseline(ax, BASELINE_ACC, "Basic Strategy (100%)")
        _style_ax(ax,
                  ylabel="Policy Accuracy" if i % ncols == 0 else "",
                  title=_pretty(name))
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct_formatter))
        ax.set_ylim(0, 1.12)
        ax.legend(loc="lower right")

    for j in range(len(names), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        f"Experiment {experiment} — Policy Accuracy vs. Basic Strategy per RL Method\n"
        "greedy policy evaluated against full basic-strategy table at each checkpoint",
        fontsize=16, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _finalize(fig, _tag_path(plot_dir / "subplots" / "accuracy_subplots.png", ep_tag))


def plot_accuracy_combined(
    curves: Dict[str, pd.DataFrame],
    plot_dir: Path,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (name, df) in enumerate(curves.items()):
        acc = df["accuracy"].astype(float)
        ax.plot(df["episode"], acc,
                color=PALETTE[i % len(PALETTE)], label=_pretty(name))
    _add_baseline(ax, BASELINE_ACC, "Basic Strategy (100%)")
    _style_ax(ax,
              ylabel="Policy Accuracy vs. Basic Strategy",
              title=f"Experiment {experiment} — Policy Accuracy Convergence Across All RL Methods")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct_formatter))
    ax.set_ylim(0, 1.12)
    ax.legend(loc="lower right", ncol=2)
    _finalize(fig, _tag_path(plot_dir / "combined" / "accuracy_combined.png", ep_tag))


# ══════════════════════════════════════════════════════════════════════════════
# Deviation (log scale)  —  subplots + combined
# ══════════════════════════════════════════════════════════════════════════════

def plot_deviation_subplots(
    curves: Dict[str, pd.DataFrame],
    plot_dir: Path,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    names = list(curves.keys())
    nrows, ncols = _subplot_grid(len(names))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 5.5 * nrows),
                             sharex=False, sharey=False)
    axes_flat = np.array(axes).flatten()

    for i, name in enumerate(names):
        ax = axes_flat[i]
        dev = curves[name]["deviation"].astype(float).clip(lower=1e-4)
        ax.plot(curves[name]["episode"], dev, color=PALETTE[i % len(PALETTE)],
                label=_pretty(name))
        ax.set_yscale("log")
        _style_ax(ax,
                  ylabel="Deviation  (log scale)" if i % ncols == 0 else "",
                  title=_pretty(name))
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct_formatter))
        ax.legend(loc="upper right")

    for j in range(len(names), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        f"Experiment {experiment} — Deviation from Basic Strategy per RL Method  (log scale)",
        fontsize=16, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _finalize(fig, _tag_path(plot_dir / "subplots" / "deviation_subplots.png", ep_tag))


def plot_deviation_combined(
    curves: Dict[str, pd.DataFrame],
    plot_dir: Path,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (name, df) in enumerate(curves.items()):
        dev = df["deviation"].astype(float).clip(lower=1e-4)
        ax.plot(df["episode"], dev,
                color=PALETTE[i % len(PALETTE)], label=_pretty(name))
    ax.set_yscale("log")
    _style_ax(ax,
              ylabel="Deviation from Basic Strategy  (log scale)",
              title=f"Experiment {experiment} — Deviation from Basic Strategy Across All RL Methods")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct_formatter))
    ax.legend(loc="upper right", ncol=2)
    _finalize(fig, _tag_path(plot_dir / "combined" / "deviation_combined.png", ep_tag))


# ══════════════════════════════════════════════════════════════════════════════
# Final accuracy bar  +  states visited  —  combined only
# ══════════════════════════════════════════════════════════════════════════════

def plot_final_accuracy_bar(result_root: Path, plot_dir: Path, experiment: int,
                            ep_tag: str = "") -> None:
    names, accs = [], []
    for sub in sorted(result_root.iterdir()):
        acc_file = sub / "accuracy.txt"
        if sub.is_dir() and acc_file.exists():
            text = acc_file.read_text()
            val = float(text.split(":")[1].strip().split()[0])
            names.append(sub.name)
            accs.append(val)
    if not names:
        return

    pretty  = [_pretty(n) for n in names]
    colours = [PALETTE[i % len(PALETTE)] for i in range(len(names))]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 2.0), 6))
    bars = ax.bar(pretty, accs, color=colours, width=0.55, zorder=3,
                  edgecolor="white", linewidth=0.8)
    _add_baseline(ax, BASELINE_ACC, "Perfect Accuracy (100%)")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.014,
                f"{acc:.1%}",
                ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.22)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct_formatter))
    _style_ax(ax, xlabel="RL Method",
              ylabel="Final Policy Accuracy vs. Basic Strategy",
              title=f"Experiment {experiment} — Final Policy Accuracy After Training")
    ax.set_xticks(range(len(pretty)))
    ax.set_xticklabels(pretty, rotation=20, ha="right")
    ax.legend(loc="upper right")
    _finalize(fig, _tag_path(plot_dir / "combined" / "final_accuracy_bar.png", ep_tag))


def plot_states_visited_combined(
    curves: Dict[str, pd.DataFrame],
    plot_dir: Path,
    experiment: int = 1,
    ep_tag: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (name, df) in enumerate(curves.items()):
        ax.plot(df["episode"], df["n_states_visited"],
                color=PALETTE[i % len(PALETTE)], label=_pretty(name))
    _style_ax(ax,
              ylabel="Unique States in Q-Table",
              title=f"Experiment {experiment} — State Space Coverage over Training")
    ax.legend(loc="lower right", ncol=2)
    _finalize(fig, _tag_path(plot_dir / "combined" / "states_visited.png", ep_tag))


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def generate_plots(experiment: int) -> None:
    log_root    = Path(f"logs/experiment{experiment}")
    result_root = Path(f"results/experiment{experiment}")
    plot_dir    = result_root / "plots"

    for sub in ("individual", "subplots", "combined"):
        (plot_dir / sub).mkdir(parents=True, exist_ok=True)

    if not log_root.exists():
        print(f"No logs found at {log_root}. Run the experiment first.")
        return

    runs = load_all_runs(log_root)
    if not runs:
        print("No episode data found.")
        return

    # ── Determine episode count from logs ─────────────────────────────────────
    ep_count = _read_episode_count(log_root)
    ep_tag   = _format_ep_tag(ep_count) if ep_count else ""

    n = len(runs)
    print(f"\n  Generating plots for Experiment {experiment}  ({n} agents)")
    print(f"  Episodes: {ep_count:,}  →  tag: '{ep_tag}'")
    print(f"  Font: {MONO_FONT}  |  DPI: 300\n")

    # ── individual/ : per-agent strategy heatmaps ─────────────────────────────
    print("  [Strategy Heatmaps — Hard / Soft / Pairs per agent]")
    plot_strategy_heatmaps(result_root, plot_dir, experiment, ep_tag=ep_tag)

    # ── subplots/ : panel grids per metric ────────────────────────────────────
    print("  [Win Rate — subplots]")
    plot_win_rate_subplots(runs, plot_dir, experiment=experiment, ep_tag=ep_tag)

    print("  [Average Reward — subplots]")
    plot_avg_reward_subplots(runs, plot_dir, experiment=experiment, ep_tag=ep_tag)

    curves = load_accuracy_curves(log_root)
    if curves:
        print("  [Accuracy — subplots]")
        plot_accuracy_subplots(curves, plot_dir, experiment=experiment, ep_tag=ep_tag)

        print("  [Deviation — subplots]")
        plot_deviation_subplots(curves, plot_dir, experiment=experiment, ep_tag=ep_tag)

    # ── combined/ : all agents overlaid ───────────────────────────────────────
    print("  [Win Rate — combined]")
    plot_win_rate_combined(runs, plot_dir, experiment=experiment, ep_tag=ep_tag)

    print("  [Average Reward — combined]")
    plot_avg_reward_combined(runs, plot_dir, experiment=experiment, ep_tag=ep_tag)

    if curves:
        print("  [Accuracy — combined]")
        plot_accuracy_combined(curves, plot_dir, experiment=experiment, ep_tag=ep_tag)

        print("  [Deviation — combined]")
        plot_deviation_combined(curves, plot_dir, experiment=experiment, ep_tag=ep_tag)

        print("  [State Coverage — combined]")
        plot_states_visited_combined(curves, plot_dir, experiment=experiment, ep_tag=ep_tag)

    print("  [Final Accuracy Bar — combined]")
    plot_final_accuracy_bar(result_root, plot_dir, experiment=experiment, ep_tag=ep_tag)

    # Summary
    ind   = len(list((plot_dir / "individual").glob("*.png")))
    sub   = len(list((plot_dir / "subplots").glob("*.png")))
    comb  = len(list((plot_dir / "combined").glob("*.png")))
    print(f"\n  Done.  {ind + sub + comb} plots written to {plot_dir}/")
    print(f"    ├── individual/  {ind} files  (hard/soft/pairs heatmap per agent)")
    print(f"    ├── subplots/    {sub} files  (panel grid per metric)")
    print(f"    └── combined/    {comb} files  (all agents overlaid)")
