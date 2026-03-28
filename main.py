"""
main.py — 21Beater entry point.

Usage examples:
  # Train all agents for Experiment 1 (5M episodes):
  python main.py --experiment 1

  # Override episode count:
  python main.py --experiment 1 --episodes 1000000

  # Run Experiment 2 or 3:
  python main.py --experiment 2 --episodes 5000000
  python main.py --experiment 3 --episodes 5000000

  # Visualise a trained agent (opens pygame window):
  python main.py --visualize --agent q_learning

  # Generate plots from logged results:
  python main.py --plot --experiment 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


# ── Config loader ─────────────────────────────────────────────────────────────

def load_config(experiment: int) -> dict:
    path = Path(f"config/experiment{experiment}.yaml")
    if not path.exists():
        sys.exit(f"Config not found: {path}")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="21Beater — Blackjack RL Experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--experiment", "-e",
        type=int,
        choices=[1, 2, 3],
        help="Which experiment to run (1, 2, or 3).",
    )
    p.add_argument(
        "--episodes", "-n",
        type=int,
        default=None,
        help="Override episode count from config.",
    )
    p.add_argument(
        "--visualize", "-v",
        action="store_true",
        help="Open the pygame visualisation window.",
    )
    p.add_argument(
        "--agent", "-a",
        type=str,
        default="q_learning",
        help="Agent to visualise (name must match a saved model in results/).",
    )
    p.add_argument(
        "--plot", "-p",
        action="store_true",
        help="Generate plots from experiment logs.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed override.",
    )
    return p.parse_args()


# ── Dispatch ──────────────────────────────────────────────────────────────────

def run_training(args: argparse.Namespace) -> None:
    config = load_config(args.experiment)
    if args.seed is not None:
        config["training"]["seed"] = args.seed

    if args.experiment == 1:
        from src.experiments.experiment1 import run_experiment1
        run_experiment1(config, episodes_override=args.episodes)

    elif args.experiment == 2:
        from src.experiments.experiment2 import run_experiment2
        run_experiment2(config, episodes_override=args.episodes)

    elif args.experiment == 3:
        from src.experiments.experiment3 import run_experiment3
        run_experiment3(config, episodes_override=args.episodes)


def run_visualize(args: argparse.Namespace) -> None:
    import pickle
    from src.env.blackjack_env import BlackjackEnv
    from src.visualization.renderer import Renderer

    # Attempt to load a saved model.
    model_path = Path(f"results/experiment1/{args.agent}/{args.agent}.pkl")
    if not model_path.exists():
        # Fall back to a fresh Q-learning agent.
        print(f"No saved model found at {model_path}. Using untrained Q-Learning agent.")
        from src.agents.q_learning_agent import QLearningAgent
        agent = QLearningAgent()
    else:
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        from src.agents.q_learning_agent import QLearningAgent
        agent = QLearningAgent(epsilon_start=0.0, epsilon_end=0.0)
        agent.Q = data["Q"]
        agent.epsilon = 0.02  # small exploration during visualisation

    env = BlackjackEnv(num_players=1)
    renderer = Renderer(agent=agent, env=env, agent_name=args.agent)
    renderer.run()


def run_plots(args: argparse.Namespace) -> None:
    if args.experiment is None:
        sys.exit("Specify --experiment when using --plot.")
    from src.visualization.plotter import generate_plots
    generate_plots(args.experiment)


# ── Entry ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.visualize:
        run_visualize(args)
    elif args.plot:
        run_plots(args)
    elif args.experiment:
        run_training(args)
    else:
        print("No action specified. Use --help for usage information.")
        sys.exit(1)


if __name__ == "__main__":
    main()
