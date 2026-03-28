"""
betting_agent.py — Wraps any play-action agent with HiLo-based bet sizing.

Bet multipliers are chosen based on the true count at the start of each hand.
A standard spread is 1 unit at TC ≤ 1, scaling up to 10 units at TC ≥ 6.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from src.agents.base_agent import BaseAgent
from src.agents.counting.hilo_counter import HiLoCounter


# True count → bet multiplier mapping (standard Kelly-inspired spread).
_DEFAULT_SPREAD: List[Tuple[float, float]] = [
    (6.0, 10.0),
    (5.0,  8.0),
    (4.0,  6.0),
    (3.0,  4.0),
    (2.0,  2.0),
    (1.0,  1.0),   # TC ≤ 1 → minimum bet
]


def count_to_multiplier(
    true_count: float,
    spread: List[Tuple[float, float]] = _DEFAULT_SPREAD,
) -> float:
    for tc_threshold, multiplier in spread:
        if true_count >= tc_threshold:
            return multiplier
    return 1.0  # negative or zero count → minimum


class BettingAgent(BaseAgent):
    """
    Decorator-style agent that adds Hi-Lo bet sizing on top of any play agent.

    The inner `play_agent` handles hit/stand/double/split decisions.
    This wrapper adjusts the bet for each hand based on the current true count.

    Parameters
    ----------
    play_agent  : any BaseAgent subclass for play-action decisions.
    base_bet    : unit bet (multiplied by count_to_multiplier).
    spread      : list of (tc_threshold, multiplier) pairs.
    """

    def __init__(
        self,
        play_agent: BaseAgent,
        base_bet: float = 1.0,
        spread: Optional[List[Tuple[float, float]]] = None,
    ) -> None:
        super().__init__(name=f"betting_{play_agent.name}")
        self.play_agent = play_agent
        self.base_bet = base_bet
        self.spread = spread or _DEFAULT_SPREAD
        self.counter = HiLoCounter()
        self._current_bet = base_bet

    def compute_bet(self, decks_remaining: float) -> float:
        tc = self.counter.true_count(decks_remaining)
        return self.base_bet * count_to_multiplier(tc, self.spread)

    def see_card(self, card) -> None:
        """Called by the environment after each face-up card is dealt."""
        self.counter.see_card(card)

    def on_shoe_shuffle(self) -> None:
        """Reset counter when the shoe is reshuffled."""
        self.counter.reset()

    # ── Delegate play decisions to inner agent ─────────────────────────────────

    def select_action(self, state: Tuple, valid_actions: List[int]) -> int:
        return self.play_agent.select_action(state, valid_actions)

    def update(self, state, action, reward, next_state, done) -> None:
        self.play_agent.update(state, action, reward, next_state, done)

    def on_episode_end(self) -> None:
        self.play_agent.on_episode_end()

    def reset_episode(self) -> None:
        self.play_agent.reset_episode()

    def get_strategy_table(self):
        return self.play_agent.get_strategy_table()
