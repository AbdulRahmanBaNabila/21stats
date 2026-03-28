# 21Beater

**Author:** Abdulrahman Muammar Ali Banabila
**Date:** March 2026

A modular reinforcement-learning framework for blackjack.
Multiple RL agents learn to play a 6-deck American-style blackjack table and are benchmarked against the mathematical ground truth of **basic strategy** — tracking both final accuracy and how quickly each method converges.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Setup](#setup)
3. [Experiment 1 — Basic Strategy Validation](#experiment-1--basic-strategy-validation)
4. [Experiment 2 — Learning Under the Influence](#experiment-2--learning-under-the-influence)
5. [Experiment 3 — State / Action Expansion](#experiment-3--state--action-expansion)
6. [Visualisation](#visualisation)
7. [Plotting & Analysis](#plotting--analysis)
8. [Logging & Output Files](#logging--output-files)
9. [Game Rules Reference](#game-rules-reference)

---

## Project Structure

```
21Stats/
├── main.py                          # Unified CLI entry point
├── environment.yml                  # Conda environment (Python 3.11, arm64-native)
├── setup.sh                         # One-shot env creation + smoke-test
├── .gitignore
│
├── config/
│   ├── experiment1.yaml             # Hyperparams for Experiment 1
│   ├── experiment2.yaml             # Hyperparams for Experiment 2
│   └── experiment3.yaml             # Hyperparams for Experiment 3
│
├── src/
│   ├── env/
│   │   ├── deck.py                  # Card + Shoe (6-deck, random cut card)
│   │   ├── rules.py                 # Hand value, valid actions, reward, dealer logic
│   │   └── blackjack_env.py         # Multi-player gym-style environment
│   │
│   ├── agents/
│   │   ├── base_agent.py            # Abstract BaseAgent / TabularAgent
│   │   ├── random_agent.py          # Uniform-random baseline
│   │   ├── basic_strategy_agent.py  # Deterministic hard-coded basic strategy
│   │   ├── q_learning_agent.py      # Q-Learning + Double Q-Learning
│   │   ├── monte_carlo_agent.py     # First-visit Monte Carlo Control
│   │   ├── sarsa_agent.py           # SARSA + Expected SARSA
│   │   ├── td_agent.py              # SARSA(λ) with eligibility traces
│   │   └── counting/
│   │       ├── hilo_counter.py      # Hi-Lo running / true count
│   │       └── betting_agent.py     # Count-based bet-sizing wrapper
│   │
│   ├── experiments/
│   │   ├── experiment1.py           # Exp 1 runner
│   │   ├── experiment2.py           # Exp 2 runner
│   │   └── experiment3.py           # Exp 3 runner
│   │
│   ├── visualization/
│   │   ├── renderer.py              # Pygame real-time table (1 hand / 5 s)
│   │   └── plotter.py               # Matplotlib / seaborn post-run plots
│   │
│   └── utils/
│       ├── logger.py                # CSV + JSON logging + accuracy checkpoints
│       ├── metrics.py               # Rolling win-rate, convergence, accuracy curves
│       └── strategy_table.py        # Basic strategy lookup + policy comparison
│
├── logs/                            # Written during training (git-ignored)
│   ├── experiment1/<agent>/
│   │   ├── episodes.csv             # One row per episode
│   │   ├── accuracy_curve.csv       # Accuracy vs basic strategy at checkpoints
│   │   └── run_meta.json
│   ├── experiment2/
│   └── experiment3/
│
└── results/                         # Strategy tables, accuracy scores, saved models
    ├── experiment1/<agent>/
    │   ├── strategy_hard.csv        # committed — small, human-readable
    │   ├── strategy_soft.csv        # committed — small, human-readable
    │   ├── accuracy.txt             # committed — single-line accuracy score
    │   ├── <agent>.pkl              # git-ignored — arch-specific, regenerable
    │   └── plots/                   # git-ignored — fully regenerable from logs
    │       ├── individual/          # strategy heatmaps per agent
    │       ├── subplots/            # panel grids (all agents per metric)
    │       └── combined/            # all agents overlaid per metric
    ├── experiment2/
    └── experiment3/
```

---

## Setup

### Requirements
- macOS with Apple Silicon (M1/M2/M3/M4) — the script guards against x86_64/Rosetta traps
- [Miniconda for arm64](https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh)

### Create the environment

```bash
bash setup.sh
```

The script will:
1. Detect your chip architecture and verify conda is arm64-native
2. Create (or update) the `21beater` conda environment from `environment.yml`
3. Verify the Python binary is arm64
4. Run an import smoke-test for all dependencies
5. Print usage instructions

To force a clean rebuild (e.g. after a dependency conflict):

```bash
bash setup.sh --force
```

### Activate

```bash
conda activate 21beater
python main.py --help
```

---

## Experiment 1 — Basic Strategy Validation

### What it does

Six RL methods are each trained independently in a single-player, no-counting environment. At regular checkpoints during training, the agent's current greedy policy is evaluated against the known basic-strategy table. This measures both **final accuracy** and **speed of convergence**.

| Property | Value |
|----------|-------|
| State space | `(dealer_upcard ∈ 2–A, player_total ∈ 4–21, usable_ace ∈ {T,F})` |
| Actions | Stand · Hit · Double · Split |
| Card counting | None |
| Players | 1 RL agent |
| Accuracy checkpoint | Every 50,000 episodes (configurable in `config/experiment1.yaml`) |

### RL methods compared

| Agent key | Algorithm |
|-----------|-----------|
| `q_learning` | Off-policy Q-Learning |
| `double_q_learning` | Double Q-Learning (reduced maximisation bias) |
| `sarsa` | On-policy SARSA TD(0) |
| `expected_sarsa` | Expected SARSA (lower variance than SARSA) |
| `monte_carlo` | First-visit Monte Carlo Control |
| `td_lambda` | SARSA(λ) with eligibility traces (λ = 0.9) |

### Run commands

```bash
conda activate 21beater

# Full run — 5M episodes per agent (default from config):
python main.py --experiment 1

# Quick smoke-test — 500k episodes per agent (~2 min each):
python main.py --experiment 1 --episodes 500000

# Recommended first run — 1M episodes per agent:
python main.py --experiment 1 --episodes 1000000

# Full research run — 10M episodes per agent:
python main.py --experiment 1 --episodes 10000000

# Fix the random seed for reproducibility:
python main.py --experiment 1 --episodes 5000000 --seed 42
```

### Output files

```
logs/experiment1/
└── <agent_name>/
    ├── episodes.csv          # reward, outcome, totals, actions, throughput — per episode
    ├── accuracy_curve.csv    # episode | accuracy | deviation | n_states_visited
    └── run_meta.json         # hyperparams, timestamps, total runtime

results/experiment1/
└── <agent_name>/
    ├── strategy_hard.csv     # Learned strategy grid — hard hands (rows=total, cols=dealer)
    ├── strategy_soft.csv     # Learned strategy grid — soft hands
    ├── accuracy.txt          # Final accuracy vs basic strategy
    └── <agent_name>.pkl      # Saved Q-table (reload for visualisation)
```

### Generate plots

```bash
python main.py --plot --experiment 1
```

Plots are saved to `results/experiment1/plots/` under three subdirectories.
Filenames include the episode count tag (e.g. `_5M`, `_10M`).
Re-running with the same count overwrites; a different count adds new files alongside the old ones.

**`individual/` — strategy heatmaps, one figure per agent:**

Each figure has three side-by-side panels (Hard Hands / Soft Hands / Pairs).
Cells are coloured **green** (agrees with basic strategy) or **red** (deviates), with the agent's action letter (H/S/D/P) printed inside.

| File | Description |
|------|-------------|
| `strategy_<agent>_<N>.png` | Hard · Soft · Pairs heatmap for one agent |

**`subplots/` — panel grid, all agents per metric:**

| File | Description |
|------|-------------|
| `win_rate_subplots_<N>.png` | 2×3 grid of win-rate curves, one panel per agent |
| `avg_reward_subplots_<N>.png` | 2×3 grid of average-reward curves |
| `accuracy_subplots_<N>.png` | 2×3 grid of policy-accuracy vs. basic strategy |
| `deviation_subplots_<N>.png` | 2×3 grid of deviation (log scale) |

**`combined/` — all agents overlaid on one axes:**

| File | Description |
|------|-------------|
| `win_rate_combined_<N>.png` | All 6 win-rate curves + basic-strategy baseline |
| `avg_reward_combined_<N>.png` | All 6 average-reward curves |
| `accuracy_combined_<N>.png` | All 6 accuracy curves + 100% baseline |
| `deviation_combined_<N>.png` | All 6 deviation curves (log scale) |
| `states_visited_<N>.png` | Q-table state coverage over training |
| `final_accuracy_bar_<N>.png` | Bar chart of final accuracy per agent |

---

## Experiment 2 — Learning Under the Influence

### What it does

The RL agent (Q-Learning) sits at a table with up to 5 side players following fixed policies. Side players alter shoe composition (card removal effects), changing what the RL agent observes and potentially degrading or accelerating its convergence to basic strategy. Five side-player configurations are swept in sequence.

| Property | Value |
|----------|-------|
| State space | Same as Experiment 1 |
| Actions | Stand · Hit · Double · Split |
| Card counting | None (RL agent) / HiLo flat-bet (one side-player type) |
| Players | 1 RL agent + 0–5 side players |
| Accuracy checkpoint | Every 100,000 episodes |

### Side-player configurations

| Config label | # Side players | Types |
|---|---|---|
| `no_extras` | 0 | — (baseline, same as Exp 1) |
| `1_random` | 1 | Random |
| `3_basic` | 3 | Basic Strategy × 3 |
| `5_mixed` | 5 | Random, Basic, HiLo, Basic, Random |
| `5_hilo` | 5 | HiLo Flat-Bet × 5 |

### Run commands

```bash
conda activate 21beater

# Full run — all 5 configs × 10M episodes each:
python main.py --experiment 2

# Quick run — 1M episodes per config:
python main.py --experiment 2 --episodes 1000000

# Recommended — 5M episodes per config:
python main.py --experiment 2 --episodes 5000000
```

### Output files

```
logs/experiment2/
└── q_learning_<config_label>/
    ├── episodes.csv
    ├── accuracy_curve.csv    # accuracy vs basic strategy at 100k-episode checkpoints
    └── run_meta.json

results/experiment2/
└── q_learning_<config_label>/
    ├── strategy_hard.csv
    ├── strategy_soft.csv
    ├── accuracy.txt          # includes side-player config label
    └── q_learning_<config_label>.pkl
```

### Generate plots

```bash
python main.py --plot --experiment 2
```

Same three-directory structure as Experiment 1 (`individual/`, `subplots/`, `combined/`), all files tagged with the episode count.
The `accuracy_combined_<N>.png` plot shows one line per side-player configuration on the same axes — the primary result for this experiment.

---

## Experiment 3 — State / Action Expansion

### What it does

Three agent archetypes with progressively richer state and action spaces are compared. All agents are warm-started from basic strategy (Q-table pre-populated so greedy policy = basic strategy from episode 0) to isolate the effect of extra state/action information rather than initial exploration noise.

| Property | Value |
|----------|-------|
| Accuracy checkpoint | Every 100,000 episodes |

### Agent archetypes

| Agent | ID | State | Bet | Description |
|-------|----|-------|-----|-------------|
| **A** | `agent_a` | `(dealer, total, soft)` | Fixed 1× | Pure play-action learning, same state as Exp 1 |
| **B** | `agent_b` | `(dealer, total, soft, true_count_bin)` | Fixed 1× | Hi-Lo count added to state, flat bet |
| **C** | `agent_c` | `(dealer, total, soft, true_count_bin)` | Adjustable 1×–10× | Full card-counting agent with bet-spreading action |

Agent C has two independent Q-tables: one for play actions (Hit/Stand/Double/Split) and one for bet multiplier selection (1×/2×/4×/6×/8×/10×).

### Run commands

```bash
conda activate 21beater

# Full run — all 3 agents × 10M episodes:
python main.py --experiment 3

# Quick run — 1M episodes per agent:
python main.py --experiment 3 --episodes 1000000

# Recommended — 5M episodes per agent:
python main.py --experiment 3 --episodes 5000000
```

### Output files

```
logs/experiment3/
└── <agent_label>/
    ├── episodes.csv
    ├── accuracy_curve.csv
    └── run_meta.json

results/experiment3/
└── <agent_label>/
    ├── strategy_hard.csv
    ├── accuracy.txt
    └── <agent_label>.pkl
```

### Generate plots

```bash
python main.py --plot --experiment 3
```

Same three-directory structure. The `states_visited_<N>.png` combined plot is especially informative here — Agent B and C have larger state spaces (state includes a true-count bin) so their Q-tables grow more slowly.

---

## Visualisation

Opens a Pygame window running at 1 hand every 5 seconds with animated card dealing. Requires a display (not headless).

```bash
conda activate 21beater

# Visualise the trained Q-Learning agent from Experiment 1:
python main.py --visualize --agent q_learning

# Visualise without a saved model (fresh untrained agent):
python main.py --visualize
```

### Keyboard controls

| Key | Action |
|-----|--------|
| `T` | Toggle between Agent mode and Human mode |
| `H` | Hit (human mode only) |
| `S` | Stand (human mode only) |
| `D` | Double Down (human mode only) |
| `P` | Split (human mode only) |
| `Q` | Quit |

---

## Plotting & Analysis

```bash
conda activate 21beater

# Generate plots for each experiment after training:
python main.py --plot --experiment 1
python main.py --plot --experiment 2
python main.py --plot --experiment 3
```

Plots are written to `results/experiment<N>/plots/` with three subdirectories and episode-count tags in every filename (e.g. `_5M`, `_10M`).

- **Same episode count** as a previous run → files are overwritten (identical name).
- **Different episode count** → new files are written alongside the old ones, preserving both.

### Complete plot inventory

| Subdirectory | File pattern | Experiments | Description |
|---|---|---|---|
| `individual/` | `strategy_<agent>_<N>.png` | 1, 2, 3 | Hard / Soft / Pairs strategy heatmap for one agent — green = agrees with basic strategy, red = deviates |
| `subplots/` | `win_rate_subplots_<N>.png` | 1, 2, 3 | Panel grid: win-rate curve per agent |
| `subplots/` | `avg_reward_subplots_<N>.png` | 1, 2, 3 | Panel grid: average reward per hand per agent |
| `subplots/` | `accuracy_subplots_<N>.png` | 1, 2, 3 | Panel grid: policy accuracy vs. basic strategy per agent |
| `subplots/` | `deviation_subplots_<N>.png` | 1, 2, 3 | Panel grid: deviation (log scale) per agent |
| `combined/` | `win_rate_combined_<N>.png` | 1, 2, 3 | All agents overlaid — win rate |
| `combined/` | `avg_reward_combined_<N>.png` | 1, 2, 3 | All agents overlaid — average reward |
| `combined/` | `accuracy_combined_<N>.png` | 1, 2, 3 | All agents overlaid — policy accuracy vs. basic strategy |
| `combined/` | `deviation_combined_<N>.png` | 1, 2, 3 | All agents overlaid — deviation (log scale) |
| `combined/` | `states_visited_<N>.png` | 1, 2, 3 | Q-table state coverage over training |
| `combined/` | `final_accuracy_bar_<N>.png` | 1, 2, 3 | Bar chart of final accuracy per agent |

All plots use 300 DPI, DejaVu Sans Mono font, and a colorblind-safe palette (Wong 2011). X-axis ticks are formatted as `1M`, `2M`, … `5M`.

---

## Run All Experiments Back-to-Back

```bash
conda activate 21beater

python main.py --experiment 1 --episodes 5000000 && \
python main.py --experiment 2 --episodes 5000000 && \
python main.py --experiment 3 --episodes 5000000 && \
python main.py --plot --experiment 1 && \
python main.py --plot --experiment 2 && \
python main.py --plot --experiment 3
```

---

## Expected Artifacts per Experiment

A complete run of all three experiments produces the following files.

### Experiment 1 (6 agents × N episodes)

```
logs/experiment1/                        ← git-ignored entirely
├── q_learning/
│   ├── episodes.csv                     ~5M rows, ~300 MB at 5M episodes
│   ├── accuracy_curve.csv               101 rows (episode 0 + every 50k)
│   └── run_meta.json                    hyperparams + timestamps + runtime
├── double_q_learning/  (same)
├── sarsa/              (same)
├── expected_sarsa/     (same)
├── monte_carlo/        (same)
└── td_lambda/          (same)

results/experiment1/
├── q_learning/
│   ├── strategy_hard.csv               ✓ committed — 17 rows × 10 cols
│   ├── strategy_soft.csv               ✓ committed — 9 rows × 10 cols
│   ├── accuracy.txt                    ✓ committed — "Accuracy: 0.3700 (37.0%)"
│   └── q_learning.pkl                  ✗ ignored   — arch-specific, ~270 states
├── double_q_learning/  (same)
├── sarsa/              (same)
├── expected_sarsa/     (same)
├── monte_carlo/        (same)
├── td_lambda/          (same)
└── plots/                               ✗ ignored entirely
    ├── individual/
    │   ├── strategy_q_learning_5M.png
    │   ├── strategy_sarsa_5M.png
    │   └── ...  (1 file per agent)
    ├── subplots/
    │   ├── win_rate_subplots_5M.png
    │   ├── avg_reward_subplots_5M.png
    │   ├── accuracy_subplots_5M.png
    │   └── deviation_subplots_5M.png
    └── combined/
        ├── win_rate_combined_5M.png
        ├── avg_reward_combined_5M.png
        ├── accuracy_combined_5M.png    ← PRIMARY RESULT
        ├── deviation_combined_5M.png
        ├── states_visited_5M.png
        └── final_accuracy_bar_5M.png
```

### Experiment 2 (5 side-player configs × N episodes)

```
logs/experiment2/                        ← git-ignored
├── q_learning_no_extras/
│   ├── episodes.csv
│   ├── accuracy_curve.csv               101 rows (every 100k)
│   └── run_meta.json
├── q_learning_1_random/    (same)
├── q_learning_3_basic/     (same)
├── q_learning_5_mixed/     (same)
└── q_learning_5_hilo/      (same)

results/experiment2/
├── q_learning_no_extras/
│   ├── strategy_hard.csv               ✓ committed
│   ├── strategy_soft.csv               ✓ committed
│   ├── accuracy.txt                    ✓ committed — includes config label
│   └── q_learning_no_extras.pkl        ✗ ignored
├── q_learning_1_random/    (same)
├── q_learning_3_basic/     (same)
├── q_learning_5_mixed/     (same)
├── q_learning_5_hilo/      (same)
└── plots/                               ✗ ignored
    ├── individual/   (5 strategy heatmaps — one per config)
    ├── subplots/     (4 panel grids)
    └── combined/     (6 overlaid plots — accuracy_combined is PRIMARY RESULT)
```

### Experiment 3 (3 agent archetypes × N episodes)

```
logs/experiment3/                        ← git-ignored
├── BasicState_NoCount/
│   ├── episodes.csv
│   ├── accuracy_curve.csv               101 rows (every 100k)
│   └── run_meta.json
├── BasicState_HiLo_FlatBet/  (same)
└── BasicState_HiLo_BetAdjust/(same)

results/experiment3/
├── BasicState_NoCount/
│   ├── strategy_hard.csv               ✓ committed
│   ├── accuracy.txt                    ✓ committed
│   └── BasicState_NoCount.pkl          ✗ ignored
├── BasicState_HiLo_FlatBet/  (same)
├── BasicState_HiLo_BetAdjust/(same)
└── plots/                               ✗ ignored
    ├── individual/   (3 strategy heatmaps — one per agent)
    ├── subplots/     (4 panel grids)
    └── combined/     (6 overlaid — states_visited shows larger state space for B/C)
```

---

## Logging & Output Files

### Per-episode log (`episodes.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `episode` | int | Episode number (1-indexed) |
| `reward` | float | Net reward for the hand (positive=win, negative=loss, 0=push) |
| `outcome` | str | `win` / `loss` / `push` |
| `player_total` | int | Player's final hand value |
| `dealer_total` | int | Dealer's final hand value |
| `actions_taken` | str | Comma-separated action codes (0=Stand, 1=Hit, 2=Double, 3=Split) |
| `episodes_per_sec` | float | Training throughput at this checkpoint |

### Accuracy curve log (`accuracy_curve.csv`)

Written at episode 0 (pre-training) and every `eval_every` episodes thereafter.

| Column | Type | Description |
|--------|------|-------------|
| `episode` | int | Episode number when snapshot was taken |
| `accuracy` | float | Fraction of basic-strategy states where greedy action matches [0, 1] |
| `deviation` | float | `1 − accuracy` — how far the policy is from basic strategy |
| `n_states_visited` | int | Number of unique states in the Q-table at this point |

The checkpoint frequency is set per experiment in the YAML configs:
- Experiment 1: `eval_every: 50_000`
- Experiment 2: `eval_every: 100_000`
- Experiment 3: `eval_every: 100_000`

---

## Game Rules Reference

| Rule | Value |
|------|-------|
| Decks | 6 |
| Cut card | ~75% penetration (~1.5 decks behind cut) |
| Dealing | American style — one face-up per player, dealer gets one up + one hole |
| Dealer peek | Yes — on Ace or 10-value upcard |
| Soft 17 | Dealer hits (H17) |
| Blackjack payout | 3:2 |
| Surrender | Not available |
| Double down | Any two cards |
| Split | Up to 3 resplits; Aces receive one card only, no resplit |
| Max players | 6 (1 RL agent + up to 5 side players) |
