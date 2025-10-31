#!/usr/bin/env python3
"""
Monte Carlo Control (First-Visit, ε-soft) on Blackjack
with Return Curve + Policy Heatmaps at Every Report-Out.

Report-outs:
- "progress" report: every --progress-interval episodes
- "eval" report:     every --eval-interval episodes
- Heatmaps saved at each report (configurable via --heatmap-on)

Tested with:
- Python 3.12.3 (Ubuntu / WSL2)
- pip install gymnasium[toy-text] numpy matplotlib
"""

from __future__ import annotations

import argparse
import math
import os
import random
from collections import defaultdict
from typing import Dict, Tuple, List

import numpy as np

try:
    import gymnasium as gym
except Exception as e:
    raise SystemExit(
        "ERROR: gymnasium is not installed. Install with:\n"
        "  pip install gymnasium[toy-text]\n"
        f"Underlying error: {e}"
    )

# Matplotlib for file-only rendering (WSL-safe)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
except Exception as e:
    raise SystemExit(
        "ERROR: matplotlib is not installed. Install with:\n"
        "  pip install matplotlib\n"
        f"Underlying error: {e}"
    )

State = Tuple[int, int, bool]  # (player_sum, dealer_upcard, usable_ace)


# ----------------------------
# ε-greedy action selection
# ----------------------------
def epsilon_greedy_action(
    state: State, Q: Dict[State, np.ndarray], n_actions: int, epsilon: float
) -> int:
    if random.random() < epsilon:
        return random.randrange(n_actions)
    q = Q[state]
    return int(np.argmax(q))


# ----------------------------
# Episode generation (ε-greedy)
# ----------------------------
def generate_episode(
    env: gym.Env, Q: Dict[State, np.ndarray], n_actions: int, epsilon: float
) -> List[Tuple[State, int, float]]:
    episode: List[Tuple[State, int, float]] = []
    state, _ = env.reset()
    done = False
    while not done:
        action = epsilon_greedy_action(state, Q, n_actions, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        episode.append((state, action, float(reward)))
        state = next_state
        done = terminated or truncated
    return episode


# ----------------------------
# Plotting helpers
# ----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def moving_average(x: List[float], window: int) -> np.ndarray:
    if window <= 1 or window > len(x):
        return np.array(x, dtype=float)
    c = np.cumsum(np.insert(np.array(x, dtype=float), 0, 0.0))
    return (c[window:] - c[:-window]) / float(window)


def greedy_action(Q: Dict[State, np.ndarray], s: State) -> int:
    q = Q.get(s)
    if q is None or q.size == 0:
        return 0  # default to stick if unseen
    return int(np.argmax(q))


def policy_grid_from_Q(Q: Dict[State, np.ndarray], usable_ace: bool) -> np.ndarray:
    """
    2D grid shape (10,10) for player_sum 12..21 vs dealer 1..10
    entries in {0,1}: 0=stick, 1=hit (greedy)
    """
    grid = np.zeros((10, 10), dtype=int)
    for ps in range(12, 22):
        for dealer in range(1, 11):
            s = (ps, dealer, usable_ace)
            grid[ps - 12, dealer - 1] = greedy_action(Q, s)
    return grid


def save_policy_heatmap(grid: np.ndarray, usable_ace: bool, outdir: str, label: str) -> str:
    ensure_dir(outdir)
    plt.figure()
    # two discrete colors: blue=stick(0), orange=hit(1)
    cmap = ListedColormap(["#1f77b4", "#ff7f0e"])
    plt.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=1, aspect="auto")
    plt.title(f"Greedy Policy (usable_ace={usable_ace}) — {label}")
    plt.xlabel("Dealer showing (1..10)")
    plt.ylabel("Player sum (12..21)")
    plt.xticks(ticks=np.arange(0, 10), labels=[str(i) for i in range(1, 11)])
    plt.yticks(ticks=np.arange(0, 10), labels=[str(i) for i in range(12, 22)])
    legend_handles = [Patch(color="#1f77b4", label="Stick (0)"),
                      Patch(color="#ff7f0e", label="Hit (1)")]
    plt.legend(handles=legend_handles, loc="upper right", frameon=True)
    outpath = os.path.join(outdir, f"policy_heatmap_ua{int(usable_ace)}_{label}.png")
    plt.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close()
    return outpath


def save_return_curve(episode_returns: List[float], outdir: str, window: int) -> str:
    ensure_dir(outdir)
    y = moving_average(episode_returns, window)
    x = np.arange(len(y)) + 1
    plt.figure()
    plt.plot(x, y)
    plt.title(f"MC Control: Moving-Average Return (window={window})")
    plt.xlabel("Episode (approx; post-window)")
    plt.ylabel("Average return")
    plt.grid(True, alpha=0.4)
    outpath = os.path.join(outdir, f"return_curve_window{window}.png")
    plt.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close()
    return outpath


# ----------------------------
# MC Control (first-visit) with report-out heatmaps
# ----------------------------
def mc_control_first_visit_with_reports(
    env: gym.Env,
    episodes: int,
    epsilon_start: float,
    epsilon_min: float,
    epsilon_decay: float,
    progress_interval: int,
    eval_interval: int,
    heatmap_on: str,  # "eval" | "progress" | "both" | "none"
    outdir: str,
    seed: int,
):
    """
    Trains MC control and saves heatmaps at each report-out per heatmap_on.
    Returns (Q, episode_returns).
    """
    random.seed(seed)
    np.random.seed(seed)

    n_actions = env.action_space.n
    Q: Dict[State, np.ndarray] = defaultdict(lambda: np.zeros(n_actions, dtype=np.float64))
    returns_sum: Dict[Tuple[State, int], float] = defaultdict(float)
    returns_count: Dict[Tuple[State, int], int] = defaultdict(int)

    episode_returns: List[float] = []
    epsilon = float(epsilon_start)

    def do_heatmap(ep: int, tag: str):
        label = f"ep{ep:06d}_{tag}"
        grid_no = policy_grid_from_Q(Q, usable_ace=False)
        grid_ua = policy_grid_from_Q(Q, usable_ace=True)
        p1 = save_policy_heatmap(grid_no, usable_ace=False, outdir=outdir, label=label)
        p2 = save_policy_heatmap(grid_ua, usable_ace=True, outdir=outdir, label=label)
        print(f"[HEATMAP] Saved: {p1}\n[HEATMAP] Saved: {p2}")

    for ep in range(1, episodes + 1):
        traj = generate_episode(env, Q, n_actions, epsilon)
        G_total = sum(r for (_, _, r) in traj)
        episode_returns.append(G_total)

        visited_sa = set()
        G = 0.0
        for t in range(len(traj) - 1, -1, -1):
            s, a, r = traj[t]
            G += r
            if (s, a) in visited_sa:
                continue
            visited_sa.add((s, a))
            returns_sum[(s, a)] += G
            returns_count[(s, a)] += 1
            Q[s][a] = returns_sum[(s, a)] / returns_count[(s, a)]

        # ε decay (linear)
        if epsilon_decay > 0.0:
            epsilon = max(epsilon_min, epsilon - epsilon_decay)

        progress_hit = (progress_interval and ep % progress_interval == 0)
        eval_hit = (eval_interval and ep % eval_interval == 0)

        if progress_hit:
            print(f"[MC-CONTROL] Completed {ep} / {episodes} episodes | ε={epsilon:.4f}")
            if heatmap_on in {"progress", "both"}:
                do_heatmap(ep, "progress")

        if eval_hit:
            recent = episode_returns[-eval_interval:]
            avg_recent = float(np.mean(recent))
            print(f"[MC-CONTROL]   Avg return (last {eval_interval}): {avg_recent:+.4f}")
            if heatmap_on in {"eval", "both"}:
                do_heatmap(ep, "eval")

    return Q, episode_returns


def main():
    parser = argparse.ArgumentParser(
        description="MC Control (First-Visit, ε-soft) on Blackjack with heatmaps every report-out"
    )
    parser.add_argument("--episodes", type=int, default=50_000)
    parser.add_argument("--epsilon-start", type=float, default=0.20)
    parser.add_argument("--epsilon-min", type=float, default=0.01)
    parser.add_argument("--epsilon-decay", type=float, default=3e-6)
    parser.add_argument("--progress-interval", type=int, default=5_000)
    parser.add_argument("--eval-interval", type=int, default=5_000)
    parser.add_argument(
        "--heatmap-on",
        type=str,
        default="both",
        help="Where to emit heatmaps: 'eval', 'progress', 'both', or 'none'",
    )
    parser.add_argument("--outdir", type=str, default="plots")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = gym.make("Blackjack-v1", sab=True)
    env.reset(seed=args.seed)

    Q, ep_returns = mc_control_first_visit_with_reports(
        env=env,
        episodes=args.episodes,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        progress_interval=args.progress_interval,
        eval_interval=args.eval_interval,
        heatmap_on=args.heatmap_on.strip().lower(),
        outdir=args.outdir,
        seed=args.seed,
    )

    # Console snapshot for a few informative states
    sample = [
        (20, 10, False), (20, 10, True), (13, 2, False), (18, 6, True),
        (12, 4, False), (21, 1, True), (16, 10, False), (11, 6, False)
    ]
    print("\n=== Greedy Policy Snapshot (0=stick, 1=hit) ===")
    for s in sample:
        q = Q.get(s, np.zeros(env.action_space.n))
        a = int(np.argmax(q)) if q.size else 0
        print(f"State {str(s):>20} -> greedy action: {a}  | Q={q}")

    # Save a return curve at the end (window ~= episodes/10, min 1000, rounded)
    win = max(1000, (args.episodes // 10) // 1000 * 1000)
    curve_path = save_return_curve(ep_returns, args.outdir, window=win)
    print(f"\n[CURVE] Return curve saved: {curve_path}")


if __name__ == "__main__":
    main()

