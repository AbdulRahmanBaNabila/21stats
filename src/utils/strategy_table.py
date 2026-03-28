"""
strategy_table.py — Convert learned Q-tables into human-readable strategy grids
                    and compare them to basic strategy.

Basic strategy reference (H17, no surrender, European / American):
  Rows    : player total (hard 4–21) or pair / soft hand
  Columns : dealer upcard (2–A)
  Entries : action code (STAND/HIT/DOUBLE/SPLIT)

The comparison metric is "% of states matching basic strategy".
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.env.rules import STAND, HIT, DOUBLE, SPLIT, ACTION_NAMES


# ── Basic strategy tables ─────────────────────────────────────────────────────
# Source: standard H17 basic strategy (6-deck, no surrender).
# Dealer upcards: 2 3 4 5 6 7 8 9 10 A
# H = HIT, S = STAND, D = DOUBLE, P = SPLIT

_BASIC_HARD: Dict[int, list] = {
    #  2       3       4       5       6       7       8       9      10       A
    4:  [HIT,  HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT],
    5:  [HIT,  HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT],
    6:  [HIT,  HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT],
    7:  [HIT,  HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT],
    8:  [HIT,  HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT,   HIT],
    9:  [HIT,  DOUBLE,DOUBLE,DOUBLE,DOUBLE,HIT,   HIT,   HIT,   HIT,   HIT],
    10: [DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,HIT,  HIT],
    11: [DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,DOUBLE,HIT],
    12: [HIT,  HIT,   STAND, STAND, STAND, HIT,   HIT,   HIT,   HIT,   HIT],
    13: [STAND,STAND, STAND, STAND, STAND, HIT,   HIT,   HIT,   HIT,   HIT],
    14: [STAND,STAND, STAND, STAND, STAND, HIT,   HIT,   HIT,   HIT,   HIT],
    15: [STAND,STAND, STAND, STAND, STAND, HIT,   HIT,   HIT,   HIT,   HIT],
    16: [STAND,STAND, STAND, STAND, STAND, HIT,   HIT,   HIT,   HIT,   HIT],
    17: [STAND,STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND],
    18: [STAND,STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND],
    19: [STAND,STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND],
    20: [STAND,STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND],
    21: [STAND,STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND],
}

_BASIC_SOFT: Dict[int, list] = {
    # Soft hands: player_total 13–21, usable_ace=True
    #  2       3       4       5       6       7       8       9      10       A
    13: [HIT,  HIT,   HIT,   DOUBLE,DOUBLE,HIT,   HIT,   HIT,   HIT,   HIT],
    14: [HIT,  HIT,   HIT,   DOUBLE,DOUBLE,HIT,   HIT,   HIT,   HIT,   HIT],
    15: [HIT,  HIT,   DOUBLE,DOUBLE,DOUBLE,HIT,   HIT,   HIT,   HIT,   HIT],
    16: [HIT,  HIT,   DOUBLE,DOUBLE,DOUBLE,HIT,   HIT,   HIT,   HIT,   HIT],
    17: [HIT,  DOUBLE,DOUBLE,DOUBLE,DOUBLE,HIT,   HIT,   HIT,   HIT,   HIT],
    18: [STAND,DOUBLE,DOUBLE,DOUBLE,DOUBLE,STAND, STAND, HIT,   HIT,   HIT],
    19: [STAND,STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND],
    20: [STAND,STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND],
    21: [STAND,STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND, STAND],
}

_DEALER_UPCARD_ORDER = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]  # 11=Ace


def basic_strategy_action(state: Tuple) -> int:
    """
    Return the basic strategy action for state (dealer_val, player_total, usable_ace).
    """
    dealer_val, player_total, usable_ace = state[:3]
    col = _DEALER_UPCARD_ORDER.index(dealer_val)
    table = _BASIC_SOFT if usable_ace else _BASIC_HARD
    row_key = min(player_total, 21)
    if row_key not in table:
        return STAND
    return table[row_key][col]


# ── Comparison ─────────────────────────────────────────────────────────────────

def accuracy_vs_basic(learned_policy: Dict[Tuple, int]) -> float:
    """
    Fraction of states (from basic strategy table) where the learned
    policy matches basic strategy.
    """
    total = 0
    correct = 0
    for dealer_val in _DEALER_UPCARD_ORDER:
        for player_total in range(4, 22):
            for usable_ace in (False, True):
                state = (dealer_val, player_total, usable_ace)
                bs_action = basic_strategy_action(state)
                learned_action = learned_policy.get(state)
                if learned_action is not None:
                    total += 1
                    correct += int(learned_action == bs_action)
    return correct / total if total else 0.0


# ── Pretty-print ───────────────────────────────────────────────────────────────

def policy_to_dataframe(
    policy: Dict[Tuple, int],
    usable_ace: bool = False,
) -> pd.DataFrame:
    """
    Format a learned policy (or basic strategy) as a DataFrame.

    Rows    : player_total (4–21)
    Columns : dealer_upcard (2–A)
    Values  : action abbreviation
    """
    abbrev = {STAND: "S", HIT: "H", DOUBLE: "D", SPLIT: "P"}
    cols = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
    rows = range(4, 22)
    data = {}
    for player_total in rows:
        row = {}
        for dealer_val, col_name in zip(_DEALER_UPCARD_ORDER, cols):
            state = (dealer_val, player_total, usable_ace)
            action = policy.get(state, basic_strategy_action(state))
            row[col_name] = abbrev.get(action, "?")
        data[player_total] = row
    df = pd.DataFrame(data).T
    df.index.name = "Player Total"
    return df


def print_strategy_comparison(
    learned_policy: Dict[Tuple, int],
    title: str = "Learned Strategy",
) -> None:
    acc = accuracy_vs_basic(learned_policy)
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"  Accuracy vs Basic Strategy: {acc:.1%}")
    print(f"{'='*60}")
    for usable_ace in (False, True):
        label = "Soft" if usable_ace else "Hard"
        df = policy_to_dataframe(learned_policy, usable_ace)
        print(f"\n{label} hands:\n{df.to_string()}\n")
