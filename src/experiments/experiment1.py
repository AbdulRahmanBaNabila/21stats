"""
experiment1.py — Basic Strategy Validation.

Runs all configured RL agents for N episodes in a single-player,
no-counting environment and measures convergence to basic strategy.

Each agent is trained independently. Results are logged to:
    logs/experiment1/<agent_name>/episodes.csv
    logs/experiment1/<agent_name>/run_meta.json

Strategy tables and accuracy scores are written to:
    results/experiment1/<agent_name>/strategy.csv
    results/experiment1/<agent_name>/accuracy.txt
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from src.env.blackjack_env import BlackjackEnv
from src.env.rules import HIT, STAND, valid_actions as compute_valid_actions
from src.agents.base_agent import BaseAgent
from src.agents.q_learning_agent import QLearningAgent, DoubleQLearningAgent
from src.agents.monte_carlo_agent import MonteCarloAgent
from src.agents.sarsa_agent import SARSAAgent, ExpectedSARSAAgent
from src.agents.td_agent import TDLambdaAgent
from src.utils.logger import ExperimentLogger  # noqa: F401 (used in type hint)
from src.utils.strategy_table import (
    accuracy_vs_basic,
    policy_to_dataframe,
    print_strategy_comparison,
)


# ── Agent factory ─────────────────────────────────────────────────────────────

def build_agent(cfg: dict) -> BaseAgent:
    name = cfg["name"]
    common = {k: v for k, v in cfg.items() if k != "name"}

    if name == "q_learning":
        return QLearningAgent(**common)
    if name == "double_q_learning":
        return DoubleQLearningAgent(**common)
    if name == "sarsa":
        return SARSAAgent(**common)
    if name == "expected_sarsa":
        return ExpectedSARSAAgent(**common)
    if name == "monte_carlo":
        return MonteCarloAgent(**common)
    if name == "td_lambda":
        return TDLambdaAgent(**common)
    raise ValueError(f"Unknown agent: {name}")


# ── Single-episode rollout ─────────────────────────────────────────────────────

def run_episode(env: BlackjackEnv, agent: BaseAgent) -> Dict:
    """
    Run one complete blackjack hand for a single RL agent (seat 0).

    Returns a dict with outcome, reward, player_total, dealer_total, actions.
    """
    agent.reset_episode()
    states = env.reset(bets=[1.0])
    state = states[0]

    actions_taken: List[int] = []
    hand_idx = 0
    terminal_reward = 0.0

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
        actions_taken.append(action)

        next_state, reward, done, info = env.step(0, hand_idx, action)

        # Immediate bust reward — finalise this hand.
        if done and reward != 0.0:
            terminal_reward += reward
            agent.update(state, action, reward, None, True)
            hand_idx += 1
        elif done:
            # Hand ended without immediate reward (stand/double) — defer.
            agent.update(state, action, 0.0, None, True)
            hand_idx += 1
        else:
            agent.update(state, action, 0.0, next_state, False)
            state = next_state

    # Dealer plays; compute deferred rewards.
    rewards = env.resolve_dealer()
    for seat_rewards in rewards.values():
        for r in seat_rewards:
            if r != 0.0:  # skip immediate busts already accounted for
                terminal_reward += r

    agent.on_episode_end()

    player_total = env.player_hands[0][0].value
    dealer_total, _ = __import__("src.env.rules", fromlist=["hand_value"]).hand_value(
        env.dealer_hand
    )
    reward_total = sum(r for r in rewards[0])

    # Classify outcome.
    if reward_total > 0:
        outcome = "win"
    elif reward_total < 0:
        outcome = "loss"
    else:
        outcome = "push"

    return {
        "reward": reward_total,
        "outcome": outcome,
        "player_total": player_total,
        "dealer_total": dealer_total,
        "actions": actions_taken,
    }


# ── Accuracy checkpoint helper ────────────────────────────────────────────────

def _checkpoint_accuracy(
    agent: BaseAgent,
    logger: "ExperimentLogger",
    episode: int,
) -> None:
    """
    Snapshot the agent's current greedy policy, compute accuracy vs basic
    strategy, and write one row to accuracy_curve.csv.
    """
    policy = agent.get_strategy_table()
    if policy is None:
        return
    acc = accuracy_vs_basic(policy)
    n_states = len(policy)
    logger.log_accuracy_checkpoint(episode, acc, n_states)


# ── Main experiment runner ────────────────────────────────────────────────────

def run_experiment1(config: dict, episodes_override: int | None = None) -> None:
    env_cfg = config["env"]
    train_cfg = config["training"]
    n_episodes = episodes_override or train_cfg["episodes"]

    env = BlackjackEnv(
        num_players=1,
        num_decks=env_cfg["num_decks"],
        penetration=env_cfg["penetration"],
        hit_soft_17=env_cfg["hit_soft_17"],
        blackjack_payout=env_cfg["blackjack_payout"],
        max_splits=env_cfg["max_splits"],
        rng_seed=train_cfg.get("seed"),
    )

    log_root = Path("logs/experiment1")
    result_root = Path("results/experiment1")

    for agent_cfg in config["agents"]:
        agent = build_agent(agent_cfg)
        print(f"\n{'='*60}")
        print(f"  Training: {agent.name}  ({n_episodes:,} episodes)")
        print(f"{'='*60}")

        log_dir = log_root / agent.name
        result_dir = result_root / agent.name
        result_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "experiment": 1,
            "agent": agent.name,
            "episodes": n_episodes,
            "env": env_cfg,
            **{k: v for k, v in agent_cfg.items() if k != "name"},
        }

        eval_every = train_cfg.get("eval_every", 50_000)

        with ExperimentLogger(log_dir, agent.name, meta) as logger:
            # Log accuracy at episode 0 (pre-training baseline — all zeros).
            _checkpoint_accuracy(agent, logger, episode=0)

            for ep in tqdm(range(1, n_episodes + 1), desc=agent.name, unit="ep"):
                result = run_episode(env, agent)
                logger.log_episode(
                    episode=ep,
                    reward=result["reward"],
                    outcome=result["outcome"],
                    player_total=result["player_total"],
                    dealer_total=result["dealer_total"],
                    actions=result["actions"],
                )

                if ep % eval_every == 0:
                    _checkpoint_accuracy(agent, logger, episode=ep)

            # Always log a final checkpoint at the last episode.
            if n_episodes % eval_every != 0:
                _checkpoint_accuracy(agent, logger, episode=n_episodes)

        # Save strategy table and accuracy.
        policy = agent.get_strategy_table()
        if policy:
            acc = accuracy_vs_basic(policy)
            print_strategy_comparison(policy, title=agent.name)

            hard_df = policy_to_dataframe(policy, usable_ace=False)
            soft_df = policy_to_dataframe(policy, usable_ace=True)
            hard_df.to_csv(result_dir / "strategy_hard.csv")
            soft_df.to_csv(result_dir / "strategy_soft.csv")

            (result_dir / "accuracy.txt").write_text(
                f"Accuracy vs Basic Strategy: {acc:.4f} ({acc:.1%})\n"
            )
            print(f"  → Saved strategy tables to {result_dir}/")

        # Save model weights.
        agent.save(str(result_dir / f"{agent.name}.pkl"))
        print(f"  → Saved model to {result_dir}/{agent.name}.pkl")

    print("\n[Experiment 1 complete]")
