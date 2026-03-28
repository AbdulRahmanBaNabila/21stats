"""
experiment2.py — Learning Under the Influence.

The RL agent sits at a table alongside 0–5 side players who follow
fixed policies (random, basic strategy, or HiLo flat-bet).

Side players alter shoe dynamics (card removal effects) and thus
affect what the RL agent observes.  This experiment measures whether
their presence degrades convergence to basic strategy.

Logs: logs/experiment2/<rl_agent>_<side_config>/
Results: results/experiment2/<rl_agent>_<side_config>/
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from tqdm import tqdm

from src.env.blackjack_env import BlackjackEnv
from src.env.rules import hand_value
from src.agents.base_agent import BaseAgent
from src.agents.q_learning_agent import QLearningAgent
from src.agents.basic_strategy_agent import BasicStrategyAgent
from src.agents.random_agent import RandomAgent
from src.agents.counting.hilo_counter import HiLoCounter
from src.utils.logger import ExperimentLogger
from src.utils.strategy_table import accuracy_vs_basic, policy_to_dataframe


# ── Side-player factory ────────────────────────────────────────────────────────

def build_side_player(player_type: str) -> BaseAgent:
    if player_type == "random":
        return RandomAgent()
    if player_type == "basic_strategy":
        return BasicStrategyAgent()
    if player_type == "hilo":
        # HiLo flat-bet = basic strategy play decisions + counting (no bet change)
        return BasicStrategyAgent(name="hilo_flatbet")
    raise ValueError(f"Unknown side player type: {player_type}")


def resolve_side_player_types(cfg: dict) -> List[str]:
    if "side_player_types" in cfg:
        return cfg["side_player_types"]
    n = cfg.get("num_side_players", 0)
    ptype = cfg.get("side_player_type", "random")
    return [ptype] * n


# ── Episode rollout (multi-player) ────────────────────────────────────────────

def run_episode_multi(
    env: BlackjackEnv,
    rl_agent: BaseAgent,
    side_agents: List[BaseAgent],
) -> dict:
    """
    Roll out a hand where seat 0 = rl_agent, seats 1..N = side_agents.
    Returns the RL agent's outcome dict.
    """
    n_players = 1 + len(side_agents)
    rl_agent.reset_episode()

    states = env.reset(bets=[1.0] * n_players)
    rl_state = states[0]
    rl_actions: List[int] = []

    # ── RL agent's hands ───────────────────────────────────────────────────────
    hand_idx = 0
    while True:
        hands = env.player_hands[0]
        if hand_idx >= len(hands):
            break
        hand = hands[hand_idx]
        if hand.done:
            hand_idx += 1
            continue
        valid = env.valid_actions_for(0, hand_idx)
        action = rl_agent.select_action(rl_state, valid)
        rl_actions.append(action)
        next_state, reward, done, _ = env.step(0, hand_idx, action)
        if done:
            rl_agent.update(rl_state, action, reward, None, True)
            hand_idx += 1
        else:
            rl_agent.update(rl_state, action, 0.0, next_state, False)
            rl_state = next_state

    # ── Side players' hands ────────────────────────────────────────────────────
    for seat, agent in enumerate(side_agents, start=1):
        hand_idx = 0
        while True:
            hands = env.player_hands[seat]
            if hand_idx >= len(hands):
                break
            hand = hands[hand_idx]
            if hand.done:
                hand_idx += 1
                continue
            state = env.get_state(seat, hand_idx)
            valid = env.valid_actions_for(seat, hand_idx)
            action = agent.select_action(state, valid)
            _, _, done, _ = env.step(seat, hand_idx, action)
            if done:
                hand_idx += 1

    rewards = env.resolve_dealer()
    rl_agent.on_episode_end()

    rl_total_reward = sum(rewards[0])
    player_total = env.player_hands[0][0].value
    dealer_total, _ = hand_value(env.dealer_hand)

    if rl_total_reward > 0:
        outcome = "win"
    elif rl_total_reward < 0:
        outcome = "loss"
    else:
        outcome = "push"

    return {
        "reward": rl_total_reward,
        "outcome": outcome,
        "player_total": player_total,
        "dealer_total": dealer_total,
        "actions": rl_actions,
    }


# ── Accuracy checkpoint helper ────────────────────────────────────────────────

def _checkpoint_accuracy(agent, logger, episode: int) -> None:
    policy = agent.get_strategy_table()
    if policy is None:
        return
    from src.utils.strategy_table import accuracy_vs_basic
    acc = accuracy_vs_basic(policy)
    logger.log_accuracy_checkpoint(episode, acc, len(policy))


# ── Main runner ────────────────────────────────────────────────────────────────

def run_experiment2(config: dict, episodes_override: int | None = None) -> None:
    env_cfg = config["env"]
    train_cfg = config["training"]
    rl_cfg = config["rl_agent"]
    n_episodes = episodes_override or train_cfg["episodes"]

    log_root = Path("logs/experiment2")
    result_root = Path("results/experiment2")

    for side_cfg in config["side_player_configs"]:
        label = side_cfg["label"]
        side_types = resolve_side_player_types(side_cfg)
        n_side = len(side_types)

        side_agents = [build_side_player(t) for t in side_types]
        rl_agent = QLearningAgent(
            **{k: v for k, v in rl_cfg.items() if k != "name"}
        )

        run_label = f"{rl_agent.name}_{label}"
        print(f"\n{'='*60}")
        print(f"  Experiment 2 | Config: {label}  ({n_side} side players)")
        print(f"  RL agent: {rl_agent.name} | {n_episodes:,} episodes")
        print(f"{'='*60}")

        env = BlackjackEnv(
            num_players=1 + n_side,
            num_decks=env_cfg["num_decks"],
            penetration=env_cfg["penetration"],
            hit_soft_17=env_cfg["hit_soft_17"],
            blackjack_payout=env_cfg["blackjack_payout"],
            max_splits=env_cfg["max_splits"],
            rng_seed=train_cfg.get("seed"),
        )

        meta = {
            "experiment": 2,
            "label": label,
            "side_player_types": side_types,
            "n_side_players": n_side,
            "rl_agent": rl_cfg["name"],
            "episodes": n_episodes,
        }

        log_dir = log_root / run_label
        result_dir = result_root / run_label
        result_dir.mkdir(parents=True, exist_ok=True)

        eval_every = train_cfg.get("eval_every", 100_000)

        with ExperimentLogger(log_dir, run_label, meta) as logger:
            _checkpoint_accuracy(rl_agent, logger, episode=0)

            for ep in tqdm(range(1, n_episodes + 1), desc=run_label, unit="ep"):
                result = run_episode_multi(env, rl_agent, side_agents)
                logger.log_episode(
                    episode=ep,
                    reward=result["reward"],
                    outcome=result["outcome"],
                    player_total=result["player_total"],
                    dealer_total=result["dealer_total"],
                    actions=result["actions"],
                )

                if ep % eval_every == 0:
                    _checkpoint_accuracy(rl_agent, logger, episode=ep)

            if n_episodes % eval_every != 0:
                _checkpoint_accuracy(rl_agent, logger, episode=n_episodes)

        policy = rl_agent.get_strategy_table()
        if policy:
            acc = accuracy_vs_basic(policy)
            print(f"  Accuracy vs Basic Strategy: {acc:.1%}")
            hard_df = policy_to_dataframe(policy, usable_ace=False)
            soft_df = policy_to_dataframe(policy, usable_ace=True)
            hard_df.to_csv(result_dir / "strategy_hard.csv")
            soft_df.to_csv(result_dir / "strategy_soft.csv")
            (result_dir / "accuracy.txt").write_text(
                f"Accuracy vs Basic Strategy: {acc:.4f} ({acc:.1%})\n"
                f"Side player config: {label}\n"
            )

        rl_agent.save(str(result_dir / f"{run_label}.pkl"))

    print("\n[Experiment 2 complete]")
