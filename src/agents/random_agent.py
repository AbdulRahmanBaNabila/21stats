"""
random_agent.py — Uniformly random action selection.

Used as a worst-case baseline and as a side-player type in Experiment 2.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple

from src.agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    def __init__(self, name: str = "random") -> None:
        super().__init__(name)

    def select_action(self, state: Tuple, valid_actions: List[int]) -> int:
        return np.random.choice(valid_actions)

    def update(self, state, action, reward, next_state, done) -> None:
        pass

    def on_episode_end(self) -> None:
        pass
