#!/usr/bin/env python3
"""
Monte Carlo Prediction on Blackjack (Gymnasium)

Tested with:
- Python 3.12.3 (Ubuntu / WSL2)
- pip install gymnasium[toy-text] numpy

Usage:
  python mc_prediction_blackjack.py --episodes 50000 --first-visit true --seed 0
  python mc_prediction_blackjack.py --episodes 50000 --first-visit false --seed 0

Notes:
- Environment: Blackjack-v1 (Sutton & Barto variant via sab=True)
- Fixed policy: stick at >= 20, else hit
- Gamma = 1.0 (undiscounted) for Blackjack
- Outputs a few sample state-value estimates and basic stats
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import sys
import numpy as np

try:
    import gymnasium as gym
except Exception as e:
    print(
        "ERROR: gymnasium is not installed. Install with:\n"
        "  pip install gymnasium[toy-text]\n"
        f"Underlying error: {e}",
        file=sys.stderr,
    )
    sys.exit(1)


# ----------------------------
# Fixed policy: stick at >=20
# ----------------------------
def policy(state: tuple[int, int, bool]) -> int:
    """
    Return action for Blackjack:
      action 0 = stick, 1 = hit
    """
    player_sum, dealer_card, usable_ace = state
    return 0 if player_sum >= 20 else 1


def generate_episode(env: gym.Env, policy_fn) -> list[tuple[tuple[int, int, bool], int, float]]:
    """
    Run one episode under policy_fn.
    Returns a list of (state, action, reward) tuples.
    """
    episode: list[tuple[tuple[int, int, bool], int, float]] = []
    state, _ = env.reset()
    done = False
    while not done:
        action = policy_fn(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        episode.append((state, action, float(reward)))
        state = next_state
        done = terminated or truncated
    return episode


def mc_prediction(
    env: gym.Env,
    policy_fn,
    episodes: int = 50_000,
    first_visit: bool = True,
    progress_interval: int = 5_000,
) -> tuple[dict, dict]:
    """
    Monte Carlo prediction for V^pi(s) using sample averages.
    - first_visit=True  -> update only on first visit per episode
    - first_visit=False -> update on every visit per episode

    Returns:
      V: dict mapping state -> value estimate
      N: dict mapping state -> visit count (updates applied)
    """
    returns_sum = defaultdict(float)
    returns_count = defaultdict(int)
    V = defaultdict(float)

    for i in range(episodes):
        episode = generate_episode(env, policy_fn)
        visited = set()

        # Compute returns by walking backward (gamma=1.0 for Blackjack)
        G = 0.0
        for t in range(len(episode) - 1, -1, -1):
            state, action, reward = episode[t]
            G += reward

            if first_visit:
                if state in visited:
                    continue
                visited.add(state)

            returns_sum[state] += G
            returns_count[state] += 1
            # incremental mean (explicit for clarity)
            V[state] = returns_sum[state] / returns_count[state]

        if progress_interval and (i + 1) % progress_interval == 0:
            print(f"[MC] Completed {i + 1} / {episodes} episodes")

    return V, returns_count


def sample_states() -> list[tuple[int, int, bool]]:
    """
    A few interesting Blackjack states to inspect.
    Format: (player_sum, dealer_showing, usable_ace)
    """
    return [
        (20, 10, False),
        (20, 10, True),
        (13, 2, False),
        (18, 6, True),
        (12, 4, False),
        (21, 1, True),
    ]


def summarize_values(V: dict, N: dict, label: str) -> None:
    states = sample_states()
    print(f"\n=== {label} ===")
    for s in states:
        v = V.get(s, float("nan"))
        n = N.get(s, 0)
        print(f"State {str(s):>20} -> V ≈ {v: .4f}  (updates: {n})")

    # Basic summary of coverage
    total_states = len(V)
    total_updates = sum(N.values())
    print(f"States updated: {total_states} | Total updates: {total_updates}")


def parse_bool(s: str) -> bool:
    s = s.strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got: {s}")


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo Prediction on Blackjack-v1")
    parser.add_argument("--episodes", type=int, default=50_000, help="Number of episodes to sample")
    parser.add_argument("--first-visit", type=parse_bool, default=True, help="Use first-visit MC if true, else every-visit")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--both", type=parse_bool, default=True, help="Run both first-visit and every-visit for comparison")
    parser.add_argument("--progress-interval", type=int, default=5_000, help="Print progress every N episodes (0 to disable)")
    args = parser.parse_args()

    # Seed everything deterministically
    np.random.seed(args.seed)

    # Create environment (Sutton & Barto variant)
    env = gym.make("Blackjack-v1", sab=True)
    env.reset(seed=args.seed)

    if args.both:
        print("\nRunning FIRST-VISIT Monte Carlo...")
        V_first, N_first = mc_prediction(
            env, policy, episodes=args.episodes, first_visit=True, progress_interval=args.progress_interval
        )

        print("\nRunning EVERY-VISIT Monte Carlo...")
        V_every, N_every = mc_prediction(
            env, policy, episodes=args.episodes, first_visit=False, progress_interval=args.progress_interval
        )

        summarize_values(V_first, N_first, "First-Visit MC")
        summarize_values(V_every, N_every, "Every-Visit MC")

        # Optional: show differences on sampled states
        print("\n=== Difference (Every - First) on sample states ===")
        for s in sample_states():
            v1 = V_first.get(s, np.nan)
            v2 = V_every.get(s, np.nan)
            if np.isnan(v1) or np.isnan(v2):
                diff = np.nan
            else:
                diff = v2 - v1
            print(f"State {str(s):>20} -> ΔV ≈ {diff: .6f}")

    else:
        # Single mode based on --first-visit flag
        mode = "FIRST-VISIT" if args.first_visit else "EVERY-VISIT"
        print(f"\nRunning {mode} Monte Carlo...")
        V, N = mc_prediction(
            env, policy, episodes=args.episodes, first_visit=args.first_visit, progress_interval=args.progress_interval
        )
        summarize_values(V, N, mode)


if __name__ == "__main__":
    main()

