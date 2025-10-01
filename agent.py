# agent.py
from __future__ import annotations
import argparse
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from environment import DroneTSPEnv
from memory import MemoryPPO
from actor import DroneActor
from critic import DroneCritic

class PPOAgent:
    def __init__(self,
                 battery_capacity: float,
                 device: torch.device,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 1e-3,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_coef: float = 0.2,
                 ent_coef: float = 0.01,
                 vf_coef: float = 0.5,
                 max_grad_norm: float = 0.5,
                 hidden_dim: int = 256):
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

        self.actor = DroneActor(battery_capacity=battery_capacity, hidden_dim=hidden_dim).to(device)
        self.critic = DroneCritic(battery_capacity=battery_capacity, hidden_dim=hidden_dim).to(device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, eps=1e-5)

    @torch.no_grad()
    def _obs_to_tensors(self, obs: dict) -> tuple[torch.Tensor, ...]:
        tm = torch.tensor(obs["time_matrix"][None], dtype=torch.float32, device=self.device)
        vc = torch.tensor(obs["visited_clients"][None], dtype=torch.bool, device=self.device)
        st = torch.tensor(obs["is_station"][None], dtype=torch.bool, device=self.device)
        ci = torch.tensor([obs["current_index"]], dtype=torch.long, device=self.device)
        br = torch.tensor([obs["battery_remaining"]], dtype=torch.float32, device=self.device)
        return tm, vc, st, ci, br

    @torch.no_grad()
    def select_action(self, obs: dict) -> tuple[int, float, float]:
        tm, vc, st, ci, br = self._obs_to_tensors(obs)
        action_t, logp_t = self.actor.act(tm, vc, st, ci, br)
        value_t = self.critic(tm, vc, st, ci, br)
        return int(action_t.item()), float(logp_t.item()), float(value_t.item())

    @torch.no_grad()
    def value(self, obs: dict) -> float:
        tm, vc, st, ci, br = self._obs_to_tensors(obs)
        v = self.critic(tm, vc, st, ci, br)
        return float(v.squeeze(0).item())

    def update(self, buffer: MemoryPPO, epochs: int, batch_size: int) -> dict:
        # Normalize advantages
        with torch.no_grad():
            adv = torch.tensor(buffer.advantages, dtype=torch.float32, device=self.device)
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            buffer.advantages = adv.cpu().numpy()

        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}
        steps = 0

        for _ in range(epochs):
            for batch in buffer.iterate_minibatches(batch_size, self.device):
                logits = self.actor(batch["time_matrix"],
                                    batch["visited_clients"],
                                    batch["is_station"],
                                    batch["current_index"],
                                    batch["battery_remaining"])
                dist = torch.distributions.Categorical(logits=logits)
                new_logprobs = dist.log_prob(batch["actions"])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logprobs - batch["logprobs"])
                pg_loss1 = -ratio * batch["advantages"]
                pg_loss2 = -torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * batch["advantages"]
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                values = self.critic(batch["time_matrix"],
                                     batch["visited_clients"],
                                     batch["is_station"],
                                     batch["current_index"],
                                     batch["battery_remaining"])
                value_loss = F.mse_loss(values, batch["returns"])

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.actor_opt.step()
                self.critic_opt.step()

                with torch.no_grad():
                    approx_kl = (batch["logprobs"] - new_logprobs).mean().abs().item()
                    clipfrac = (torch.gt(torch.abs(ratio - 1.0), self.clip_coef)).float().mean().item()

                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy.item())
                metrics["approx_kl"] += approx_kl
                metrics["clipfrac"] += clipfrac
                steps += 1

        if steps > 0:
            for k in metrics:
                metrics[k] /= steps
        return metrics


def train(args: argparse.Namespace):
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    env = DroneTSPEnv(battery_capacity=args.battery, n_clients=args.n_clients, n_stations=args.n_stations, seed=args.seed)
    agent = PPOAgent(
        battery_capacity=args.battery,
        device=device,
        actor_lr=args.actor_lr, critic_lr=args.critic_lr,
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip_coef=args.clip_coef,
        ent_coef=args.ent_coef, vf_coef=args.vf_coef, max_grad_norm=args.max_grad_norm,
        hidden_dim=args.hidden_dim
    )

    if args.instance_csv is None:
        raise ValueError("You must pass --instance-csv path to a 25x25 CSV time matrix (20 clients + 5 stations).")

    buffer = MemoryPPO()
    obs = env.reset(instance_csv=args.instance_csv, start_station=None if args.start_station < 0 else args.start_station)

    ep_return, ep_len = 0.0, 0
    returns_hist, lens_hist = [], []
    t0 = time.time()

    for update in range(1, args.updates + 1):
        buffer.clear()

        for _ in range(args.rollout_steps):
            action, logp, value = agent.select_action(obs.__dict__)
            next_obs, reward, done, _info = env.step(action)

            buffer.add(obs.__dict__, action, logp, reward, done, value)
            ep_return += reward
            ep_len += 1
            obs = next_obs

            if done:
                returns_hist.append(ep_return)
                lens_hist.append(ep_len)
                obs = env.reset(instance_csv=args.instance_csv, start_station=None if args.start_station < 0 else args.start_station)
                ep_return, ep_len = 0.0, 0

        last_v = agent.value(obs.__dict__)
        buffer.compute_returns_advantages(last_v, gamma=args.gamma, lam=args.gae_lambda)
        metrics = agent.update(buffer, epochs=args.epochs, batch_size=args.minibatch_size)

        avg_r = float(np.mean(returns_hist[-10:])) if returns_hist else 0.0
        avg_len = float(np.mean(lens_hist[-10:])) if lens_hist else 0.0
        sps = args.rollout_steps / max(1e-6, (time.time() - t0))
        print(
            f"Update {update:4d} | avg_ep_return(last10)={avg_r:8.3f} | avg_ep_len(last10)={avg_len:6.1f} | "
            f"policy_loss={metrics['policy_loss']:.4f} | value_loss={metrics['value_loss']:.4f} | "
            f"entropy={metrics['entropy']:.4f} | kl={metrics['approx_kl']:.4f} | clipfrac={metrics['clipfrac']:.3f} | "
            f"steps/s={sps:.1f}"
        )
        t0 = time.time()

    # Final greedy evaluation
    print("\n=== Greedy evaluation on the same instance ===")
    obs = env.reset(instance_csv=args.instance_csv, start_station=None if args.start_station < 0 else args.start_station)
    total = 0.0
    while True:
        with torch.no_grad():
            tm = torch.tensor(obs.time_matrix[None], dtype=torch.float32, device=device)
            vc = torch.tensor(obs.visited_clients[None], dtype=torch.bool, device=device)
            st = torch.tensor(obs.is_station[None], dtype=torch.bool, device=device)
            ci = torch.tensor([obs.current_index], dtype=torch.long, device=device)
            br = torch.tensor([obs.battery_remaining], dtype=torch.float32, device=device)
            logits = agent.actor(tm, vc, st, ci, br)
            action = torch.argmax(logits, dim=-1).item()
        obs, r, done, info = env.step(action)
        total += r
        if done:
            print(f"Total flight time: {info['total_time']:.3f} s (return: {total:.3f})")
            print(f"Route (indices): {info['route']}")
            break


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PPO for Drone TSP with battery + stations (CSV time matrix)")
    # Instance & problem
    p.add_argument("--instance-csv", type=str, required=False, help="Path to NxN CSV time matrix (N = n_clients + n_stations).")
    p.add_argument("--n-clients", type=int, default=20)
    p.add_argument("--n-stations", type=int, default=5)
    p.add_argument("--battery", type=float, default=3600.0, help="Battery capacity (seconds of flight).")
    p.add_argument("--start-station", type=int, default=-1,
                   help="Start station: -1=random; [0..n_stations-1]=k-th station; or global index [n_clients..N-1].")

    # PPO
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--rollout-steps", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden-dim", type=int, default=256)

    # System
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Enforce the expected size if CSV is present
    if args.instance_csv is not None:
        expected_N = args.n_clients + args.n_stations
        mat = np.loadtxt(args.instance_csv, delimiter=",", dtype=np.float32)
        if mat.shape[0] != expected_N or mat.shape[1] != expected_N:
            raise ValueError(f"CSV must be {expected_N}x{expected_N} given n_clients={args.n_clients}, n_stations={args.n_stations}")
    train(args)
