"""
experiment3.py — State / Action Expansion.

Three agent archetypes with progressively richer state and action spaces:

  Agent A — Basic state (dealer, total, soft), play actions only.
             Initialised from basic strategy warm-start.

  Agent B — Basic state + discretised true count (Hi-Lo).
             Flat bet, play actions only.

  Agent C — Basic state + true count, AND bet-adjustment actions
             (multipliers 1x–10x on top of play actions).
             Models a full card-counting + bet-spreading agent.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from src.env.blackjack_env import BlackjackEnv
from src.env.rules import (
    HIT, STAND, DOUBLE, SPLIT, NUM_ACTIONS,
    get_state_with_count, hand_value, valid_actions as compute_valid_actions,
)
from src.agents.base_agent import TabularAgent
from src.agents.basic_strategy_agent import BasicStrategyAgent
from src.agents.counting.hilo_counter import HiLoCounter
from src.utils.logger import ExperimentLogger
from src.utils.strategy_table import (
    accuracy_vs_basic, basic_strategy_action, policy_to_dataframe,
    _DEALER_UPCARD_ORDER,
)


# ── Warm-start helper ─────────────────────────────────────────────────────────

def warm_start_from_basic(agent: TabularAgent) -> None:
    """
    Pre-populate Q-table so that greedy(Q) == basic strategy.
    Assigns +1.0 to the basic-strategy action, 0 to others.
    """
    for dealer_val in _DEALER_UPCARD_ORDER:
        for player_total in range(4, 22):
            for usable_ace in (False, True):
                state_core = (dealer_val, player_total, usable_ace)
                bs_action = basic_strategy_action(state_core)
                # Populate for all count bins (agent B/C) or just core (A).
                count_bins = getattr(agent, "_count_bins", 1)
                for tc_bin in range(count_bins):
                    s = state_core if count_bins == 1 else (*state_core, tc_bin)
                    q = agent._q(s)
                    q[:] = 0.0
                    q[bs_action] = 1.0


# ── Agent A — basic state, play actions ───────────────────────────────────────

class AgentA(TabularAgent):
    """Standard Q-Learning on (dealer, total, soft) state."""

    def __init__(self, cfg: dict) -> None:
        super().__init__(
            name=cfg["label"],
            gamma=cfg["gamma"],
            epsilon_start=cfg["epsilon_start"],
            epsilon_end=cfg["epsilon_end"],
            epsilon_decay=cfg["epsilon_decay"],
        )
        self.alpha = cfg["alpha"]

    def update(self, state, action, reward, next_state, done) -> None:
        q_sa = self._q(state)[action]
        target = reward if (done or next_state is None) else \
            reward + self.gamma * np.max(self._q(next_state))
        self._q(state)[action] += self.alpha * (target - q_sa)


# ── Agent B — state + true count, flat bet ────────────────────────────────────

class AgentB(TabularAgent):
    """Q-Learning with extended state including Hi-Lo true count."""

    _count_bins = 16
    _count_lo = -5
    _count_hi = 10

    def __init__(self, cfg: dict) -> None:
        super().__init__(
            name=cfg["label"],
            gamma=cfg["gamma"],
            epsilon_start=cfg["epsilon_start"],
            epsilon_end=cfg["epsilon_end"],
            epsilon_decay=cfg["epsilon_decay"],
        )
        self.alpha = cfg["alpha"]
        self.counter = HiLoCounter()

    def make_state(self, player_hand, dealer_upcard) -> Tuple:
        tc = self.counter.true_count(1.0)  # updated by runner
        return get_state_with_count(
            player_hand, dealer_upcard, tc,
            self._count_bins, self._count_lo, self._count_hi,
        )

    def update(self, state, action, reward, next_state, done) -> None:
        q_sa = self._q(state)[action]
        target = reward if (done or next_state is None) else \
            reward + self.gamma * np.max(self._q(next_state))
        self._q(state)[action] += self.alpha * (target - q_sa)


# ── Agent C — state + count + bet sizing action ───────────────────────────────

BET_MULTIPLIERS = [1, 2, 4, 6, 8, 10]
BET_ACTIONS = {i: m for i, m in enumerate(BET_MULTIPLIERS)}
N_BET_ACTIONS = len(BET_MULTIPLIERS)


class AgentC(TabularAgent):
    """
    Extended Q-Learning that includes bet-adjustment as an action dimension.

    Q_play[state] -> argmax over {Stand, Hit, Double, Split}
    Q_bet[state]  -> argmax over bet multipliers {1x, 2x, 4x, 6x, 8x, 10x}

    The two Q-tables are trained independently: Q_bet is updated
    once per hand (based on final reward scaled by multiplier).
    """

    _count_bins = 16
    _count_lo = -5
    _count_hi = 10

    def __init__(self, cfg: dict) -> None:
        super().__init__(
            name=cfg["label"],
            gamma=cfg["gamma"],
            epsilon_start=cfg["epsilon_start"],
            epsilon_end=cfg["epsilon_end"],
            epsilon_decay=cfg["epsilon_decay"],
        )
        self.alpha = cfg["alpha"]
        self.counter = HiLoCounter()
        self.Q_bet: dict = {}
        self._current_bet_action = 0

    def _q_bet(self, state) -> np.ndarray:
        if state not in self.Q_bet:
            self.Q_bet[state] = np.zeros(N_BET_ACTIONS)
        return self.Q_bet[state]

    def make_state(self, player_hand, dealer_upcard) -> Tuple:
        tc = self.counter.true_count(1.0)
        return get_state_with_count(
            player_hand, dealer_upcard, tc,
            self._count_bins, self._count_lo, self._count_hi,
        )

    def select_bet(self, state) -> Tuple[int, float]:
        """Choose a bet multiplier (ε-greedy over Q_bet)."""
        if np.random.random() < self.epsilon:
            idx = np.random.randint(N_BET_ACTIONS)
        else:
            idx = int(np.argmax(self._q_bet(state)))
        self._current_bet_action = idx
        return idx, BET_MULTIPLIERS[idx]

    def update_bet(self, state, bet_action: int, reward: float) -> None:
        q = self._q_bet(state)[bet_action]
        self._q_bet(state)[bet_action] += self.alpha * (reward - q)

    def update(self, state, action, reward, next_state, done) -> None:
        q_sa = self._q(state)[action]
        target = reward if (done or next_state is None) else \
            reward + self.gamma * np.max(self._q(next_state))
        self._q(state)[action] += self.alpha * (target - q_sa)


# ── Rollout helpers ────────────────────────────────────────────────────────────

def _play_hand(env: BlackjackEnv, agent, state_fn=None) -> Tuple[float, int, int, list]:
    """Generic single-seat hand rollout. Returns (reward, player_total, dealer_total, actions)."""
    hand_idx = 0
    actions: List[int] = []

    if state_fn:
        state = state_fn(env.player_hands[0][0].cards, env.dealer_upcard)
    else:
        state = env.get_state(0, 0)

    while True:
        hands = env.player_hands[0]
        if hand_idx >= len(hands):
            break
        hand = hands[hand_idx]
        if hand.done:
            hand_idx += 1
            continue
        valid = env.valid_actions_for(0, hand_idx)
        action = agent.select_action(state, valid)
        actions.append(action)
        next_state, reward, done, _ = env.step(0, hand_idx, action)
        if state_fn:
            next_state_ext = state_fn(
                env.player_hands[0][hand_idx].cards, env.dealer_upcard
            ) if not done else None
        else:
            next_state_ext = next_state

        if done:
            agent.update(state, action, reward, None, True)
            hand_idx += 1
        else:
            agent.update(state, action, 0.0, next_state_ext, False)
            state = next_state_ext or next_state

    rewards = env.resolve_dealer()
    agent.on_episode_end()
    total_r = sum(rewards[0])
    pt = env.player_hands[0][0].value
    dt, _ = hand_value(env.dealer_hand)
    return total_r, pt, dt, actions


# ── Accuracy checkpoint helper ────────────────────────────────────────────────

def _checkpoint_accuracy(agent, logger, episode: int) -> None:
    policy = agent.get_strategy_table()
    if policy is None:
        return
    acc = accuracy_vs_basic(policy)
    logger.log_accuracy_checkpoint(episode, acc, len(policy))


# ── Main runner ────────────────────────────────────────────────────────────────

def run_experiment3(config: dict, episodes_override: int | None = None) -> None:
    env_cfg = config["env"]
    train_cfg = config["training"]
    n_episodes = episodes_override or train_cfg["episodes"]

    log_root = Path("logs/experiment3")
    result_root = Path("results/experiment3")

    env = BlackjackEnv(
        num_players=1,
        num_decks=env_cfg["num_decks"],
        penetration=env_cfg["penetration"],
        hit_soft_17=env_cfg["hit_soft_17"],
        blackjack_payout=env_cfg["blackjack_payout"],
        max_splits=env_cfg["max_splits"],
        rng_seed=train_cfg.get("seed"),
    )

    for agent_cfg in config["agents"]:
        agent_id = agent_cfg["id"]

        if agent_id == "agent_a":
            agent = AgentA(agent_cfg)
            state_fn = None
        elif agent_id == "agent_b":
            agent = AgentB(agent_cfg)
            state_fn = agent.make_state
        else:
            agent = AgentC(agent_cfg)
            state_fn = agent.make_state

        if agent_cfg.get("init_from_basic_strategy"):
            warm_start_from_basic(agent)

        label = agent_cfg["label"]
        print(f"\n{'='*60}")
        print(f"  Experiment 3 | {label}")
        print(f"  {n_episodes:,} episodes")
        print(f"{'='*60}")

        log_dir = log_root / label
        result_dir = result_root / label
        result_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "experiment": 3,
            "agent_id": agent_id,
            "label": label,
            "episodes": n_episodes,
            **{k: v for k, v in agent_cfg.items() if k not in ("id", "label")},
        }

        eval_every = train_cfg.get("eval_every", 100_000)

        with ExperimentLogger(log_dir, label, meta) as logger:
            _checkpoint_accuracy(agent, logger, episode=0)

            for ep in tqdm(range(1, n_episodes + 1), desc=label, unit="ep"):
                agent.reset_episode()

                # For Agent C, choose bet before reset to use pre-hand state.
                bet = 1.0
                if isinstance(agent, AgentC):
                    pre_state = (7, 12, False, 8)  # placeholder pre-deal state
                    bet_idx, mult = agent.select_bet(pre_state)
                    bet = mult

                states = env.reset(bets=[bet])

                # Update counter for newly dealt face-up cards.
                if hasattr(agent, "counter"):
                    if env.shoe.needs_shuffle:
                        agent.counter.reset()
                    for card in env.player_hands[0][0].cards:
                        agent.counter.see_card(card)
                    agent.counter.see_card(env.dealer_upcard)

                reward, player_total, dealer_total, actions = _play_hand(
                    env, agent, state_fn
                )

                # Update bet Q-table for Agent C.
                if isinstance(agent, AgentC):
                    agent.update_bet(pre_state, bet_idx, reward)

                outcome = "win" if reward > 0 else ("loss" if reward < 0 else "push")
                logger.log_episode(
                    episode=ep,
                    reward=reward,
                    outcome=outcome,
                    player_total=player_total,
                    dealer_total=dealer_total,
                    actions=actions,
                )

                if ep % eval_every == 0:
                    _checkpoint_accuracy(agent, logger, episode=ep)

            if n_episodes % eval_every != 0:
                _checkpoint_accuracy(agent, logger, episode=n_episodes)

        policy = agent.get_strategy_table()
        if policy:
            acc = accuracy_vs_basic(policy)
            print(f"  Accuracy vs Basic Strategy: {acc:.1%}")
            hard_df = policy_to_dataframe(policy, usable_ace=False)
            hard_df.to_csv(result_dir / "strategy_hard.csv")
            (result_dir / "accuracy.txt").write_text(
                f"Accuracy vs Basic Strategy: {acc:.4f} ({acc:.1%})\n"
            )

        agent.save(str(result_dir / f"{label}.pkl"))

    print("\n[Experiment 3 complete]")
