#!/usr/bin/env python3
"""
REINFORCE (Monte Carlo Policy Gradient) on CartPole-v1

- Python 3.12.3 (tested on Ubuntu / WSL2)
- CPU only, minimal dependencies

Install:
  pip install torch gymnasium[classic-control] numpy matplotlib

Examples:
  # Quick demo (plots on; moving-average baseline; prints progress)
  python reinforce_cartpole.py --episodes 400 --batch-episodes 10 --baseline moving_avg --plot true

  # No baseline (no variance reduction) + smaller LR
  python reinforce_cartpole.py --episodes 500 --batch-episodes 10 --baseline none --lr 0.005 --plot true

  # Longer, steadier run
  python reinforce_cartpole.py --episodes 800 --batch-episodes 20 --baseline moving_avg --lr 0.005 --plot true

Outputs:
  - Console progress with moving-average (MA) episodic return
  - ./plots/reinforce_returns.png (MA return line chart) when --plot true
"""

from __future__ import annotations

import argparse
import math
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# Torch
import torch
import torch.nn as nn
import torch.optim as optim

# Gymnasium
import gymnasium as gym

# Matplotlib (file-only rendering; no GUI required)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------- Utilities ----------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def moving_average(values: List[float], window: int) -> Tuple[List[float], List[float]]:
    """
    Returns (xs, ys) suitable for plotting MA curve (skip first window-1 points).
    """
    if window <= 1 or len(values) < window:
        xs = list(range(1, len(values) + 1))
        ys = values[:]
        return xs, ys
    csum = np.cumsum(np.insert(np.array(values, dtype=float), 0, 0.0))
    ma = (csum[window:] - csum[:-window]) / float(window)
    xs = list(range(window, len(values) + 1))
    ys = ma.tolist()
    return xs, ys


def plot_returns(episode_returns: List[float], window: int, outdir: str) -> str:
    ensure_dir(outdir)
    xs, ys = moving_average(episode_returns, window=window)
    plt.figure()
    plt.plot(xs, ys)
    plt.title(f"REINFORCE on CartPole — Moving Avg Return (window={window})")
    plt.xlabel("Episode")
    plt.ylabel("Average Return")
    plt.grid(True, alpha=0.4)
    outpath = os.path.join(outdir, "reinforce_returns.png")
    plt.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close()
    return outpath


# ---------- Policy Network ----------

class PolicyMLP(nn.Module):
    """
    Tiny policy network for CartPole-v1:
      state(4) -> 128 -> logits(2)  (actions: left/right)
    """
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),  # logits for 2 discrete actions
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # logits


# ---------- Experience Dataclasses ----------

@dataclass
class EpisodeData:
    log_probs: List[torch.Tensor]
    rewards: List[float]


# ---------- REINFORCE Core ----------

def discount_returns(rewards: List[float], gamma: float) -> List[float]:
    """
    Compute discounted returns G_t for a single episode (right-to-left).
    """
    G = 0.0
    out = [0.0] * len(rewards)
    for t in range(len(rewards) - 1, -1, -1):
        G = rewards[t] + gamma * G
        out[t] = G
    return out


def collect_episode(env: gym.Env, policy: PolicyMLP, device: torch.device, gamma: float) -> Tuple[EpisodeData, float]:
    """
    Run one episode using the current policy (stochastic: sample from Categorical(logits)).
    Returns the episode data and the total undiscounted return.
    """
    log_probs: List[torch.Tensor] = []
    rewards: List[float] = []

    state, _ = env.reset()
    done = False
    total_return = 0.0

    while not done:
        s_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)  # shape (1,4)
        logits = policy(s_t)  # (1,2)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        next_state, reward, terminated, truncated, _ = env.step(action.item())
        log_probs.append(log_prob.squeeze(0))
        rewards.append(float(reward))
        total_return += float(reward)
        state = next_state
        done = terminated or truncated

    return EpisodeData(log_probs=log_probs, rewards=rewards), total_return


def reinforce_update(
    optimizer: optim.Optimizer,
    batch_episodes: List[EpisodeData],
    gamma: float,
    baseline_mode: str,
    running_baseline: float | None,
    grad_clip: float | None,
) -> float:
    """
    Apply a single REINFORCE update from a batch of episodes.
    Returns the mean (possibly normalized/baselined) return used in the loss for reference.
    """
    # Compute (concatenated) discounted returns for the whole batch
    all_returns: List[float] = []
    for ep in batch_episodes:
        Gs = discount_returns(ep.rewards, gamma=gamma)
        all_returns.extend(Gs)

    returns_tensor = torch.tensor(all_returns, dtype=torch.float32)

    # Baselines:
    if baseline_mode == "moving_avg":
        # Subtract a scalar baseline (running mean across *past* returns)
        if running_baseline is None:
            running_baseline = returns_tensor.mean().item()  # init baseline to current batch mean
        adv = returns_tensor - float(running_baseline)
    elif baseline_mode == "normalize":
        # Zero mean / unit std across the batch
        mean, std = returns_tensor.mean(), returns_tensor.std(unbiased=False)
        adv = (returns_tensor - mean) / (std + 1e-8)
    else:
        adv = returns_tensor  # no baseline

    # Build the loss: sum over episodes and time steps of -log_pi * advantage
    loss_terms: List[torch.Tensor] = []
    idx = 0
    for ep in batch_episodes:
        T = len(ep.log_probs)
        # slice the right portion of advantages
        adv_ep = adv[idx: idx + T]
        idx += T
        # Stack log_probs to vector
        logp = torch.stack(ep.log_probs)  # shape (T,)
        loss_terms.append(-(logp * adv_ep).sum())

    loss = torch.stack(loss_terms).sum() / len(batch_episodes)  # average over episodes

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    if grad_clip is not None and grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], max_norm=grad_clip)

    optimizer.step()

    # Return the (mean) baseline-adjusted return magnitude for optional logging
    return float(torch.mean(adv).item())


# ---------- Main Training Loop ----------

def train(
    episodes: int,
    batch_episodes: int,
    gamma: float,
    lr: float,
    baseline: str,
    seed: int,
    progress_interval: int,
    plot: bool,
    grad_clip: float | None,
) -> None:
    device = torch.device("cpu")
    set_seed(seed)

    env = gym.make("CartPole-v1")
    env.reset(seed=seed)

    policy = PolicyMLP(hidden=128).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    episode_returns: List[float] = []
    running_baseline: float | None = None  # for "moving_avg" mode
    ma_window = max(20, episodes // 20)  # a reasonable smooth MA by default

    # Train
    ep_count = 0
    while ep_count < episodes:
        batch: List[EpisodeData] = []
        # Collect a batch of episodes
        for _ in range(batch_episodes):
            ep_data, R = collect_episode(env, policy, device, gamma)
            batch.append(ep_data)
            episode_returns.append(R)
            ep_count += 1
            if ep_count >= episodes:
                break

        # Update running baseline before using it (moving average of recent returns)
        if baseline == "moving_avg":
            if running_baseline is None and len(episode_returns) > 0:
                running_baseline = float(np.mean(episode_returns[-min(len(episode_returns), 50):]))
            elif len(episode_returns) > 0:
                # exponential moving average for stability
                ema_alpha = 0.05
                running_baseline = (1 - ema_alpha) * (running_baseline or 0.0) + ema_alpha * float(
                    np.mean(episode_returns[-min(len(episode_returns), 50):])
                )

        # Perform the REINFORCE update
        reinforce_update(
            optimizer=optimizer,
            batch_episodes=batch,
            gamma=gamma,
            baseline_mode=baseline,
            running_baseline=running_baseline,
            grad_clip=grad_clip,
        )

        # Progress report
        if progress_interval and (ep_count % progress_interval == 0 or ep_count == episodes):
            recent = episode_returns[-progress_interval:] if len(episode_returns) >= progress_interval else episode_returns
            avg_recent = float(np.mean(recent)) if recent else math.nan
            xs, ys = moving_average(episode_returns, window=ma_window)
            ma_tail = ys[-1] if ys else float("nan")
            print(
                f"[REINFORCE] Episodes: {ep_count:5d} | "
                f"Avg(last {len(recent):4d}): {avg_recent:7.2f} | "
                f"MA(window={ma_window}): {ma_tail:7.2f}"
            )

    env.close()

    # Plot curve
    if plot:
        outpath = plot_returns(episode_returns, window=ma_window, outdir="plots")
        print(f"[PLOT] Saved moving-average return curve: {outpath}")

    # Final quick greedy eval (deterministic argmax)
    eval_episodes = 5
    env = gym.make("CartPole-v1")
    total = 0.0
    for _ in range(eval_episodes):
        state, _ = env.reset(seed=seed)
        done = False
        ep_ret = 0.0
        while not done:
            with torch.no_grad():
                s_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                logits = policy(s_t)
                action = int(torch.argmax(logits, dim=-1).item())
            state, reward, terminated, truncated, _ = env.step(action)
            ep_ret += float(reward)
            done = terminated or truncated
        total += ep_ret
    env.close()
    print(f"[EVAL] Greedy avg return over {eval_episodes} eval episodes: {total / eval_episodes:.2f}")


# ---------- CLI ----------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="REINFORCE (Monte Carlo Policy Gradient) on CartPole-v1")
    p.add_argument("--episodes", type=int, default=400, help="Total training episodes")
    p.add_argument("--batch-episodes", type=int, default=10, help="Episodes per policy update")
    p.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    p.add_argument("--lr", type=float, default=1e-2, help="Learning rate")
    p.add_argument(
        "--baseline",
        type=str,
        default="moving_avg",
        choices=["none", "moving_avg", "normalize"],
        help="Variance reduction baseline: none | moving_avg | normalize (per-batch)",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--progress-interval", type=int, default=50, help="Print progress every N episodes")
    p.add_argument("--plot", type=str, default="true", help="true/false to save moving-average plot")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Max-norm gradient clipping (<=0 to disable)")
    return p.parse_args()


def str_to_bool(s: str) -> bool:
    return s.strip().lower() in {"1", "true", "t", "yes", "y"}


def main():
    args = parse_args()
    plot_flag = str_to_bool(args.plot)
    grad_clip = args.grad_clip if args.grad_clip and args.grad_clip > 0 else None

    train(
        episodes=args.episodes,
        batch_episodes=args.batch_episodes,
        gamma=args.gamma,
        lr=args.lr,
        baseline=args.baseline,
        seed=args.seed,
        progress_interval=args.progress_interval,
        plot=plot_flag,
        grad_clip=grad_clip,
    )


if __name__ == "__main__":
    main()

