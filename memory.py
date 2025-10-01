# memory.py
from __future__ import annotations
from typing import List, Dict, Any, Iterator
import numpy as np
import torch

class MemoryPPO:
    """
    On-policy rollout buffer with GAE(λ) for Drone TSP.
    Stores raw observations sufficient to recompute policy/value on the fly.
    """

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.time_matrices: List[np.ndarray] = []
        self.visited_clients: List[np.ndarray] = []
        self.is_station: List[np.ndarray] = []
        self.current_index: List[int] = []
        self.battery_remaining: List[float] = []

        self.actions: List[int] = []
        self.logprobs: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.values: List[float] = []

        self.returns = None
        self.advantages = None

    def add(self, obs: Dict[str, Any], action: int, logprob: float, reward: float, done: bool, value: float) -> None:
        self.time_matrices.append(np.array(obs["time_matrix"], copy=True))
        self.visited_clients.append(np.array(obs["visited_clients"], copy=True))
        self.is_station.append(np.array(obs["is_station"], copy=True))
        self.current_index.append(int(obs["current_index"]))
        self.battery_remaining.append(float(obs["battery_remaining"]))

        self.actions.append(int(action))
        self.logprobs.append(float(logprob))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.values.append(float(value))

    def __len__(self) -> int:
        return len(self.actions)

    def compute_returns_advantages(self, last_value: float, gamma: float, lam: float) -> None:
        T = len(self.rewards)
        assert T == len(self.values) == len(self.dones)
        values = np.asarray(self.values + [float(last_value)], dtype=np.float32)  # length T+1
        rewards = np.asarray(self.rewards, dtype=np.float32)
        dones = np.asarray(self.dones, dtype=np.bool_)

        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            nonterm = 0.0 if dones[t] else 1.0
            delta = rewards[t] + gamma * values[t + 1] * nonterm - values[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae

        self.advantages = adv
        self.returns = adv + np.asarray(self.values, dtype=np.float32)

    def as_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        assert self.returns is not None and self.advantages is not None, "Call compute_returns_advantages() first"
        time_matrix = torch.tensor(np.stack(self.time_matrices, axis=0), dtype=torch.float32, device=device)   # (T, N, N)
        visited_clients = torch.tensor(np.stack(self.visited_clients, axis=0), dtype=torch.bool, device=device) # (T, N)
        is_station = torch.tensor(np.stack(self.is_station, axis=0), dtype=torch.bool, device=device)           # (T, N)
        current_index = torch.tensor(np.array(self.current_index), dtype=torch.long, device=device)             # (T,)
        battery_remaining = torch.tensor(np.array(self.battery_remaining), dtype=torch.float32, device=device)  # (T,)

        actions = torch.tensor(np.array(self.actions), dtype=torch.long, device=device)
        logprobs = torch.tensor(np.array(self.logprobs), dtype=torch.float32, device=device)
        returns = torch.tensor(self.returns, dtype=torch.float32, device=device)
        advantages = torch.tensor(self.advantages, dtype=torch.float32, device=device)
        values = torch.tensor(np.array(self.values), dtype=torch.float32, device=device)

        return dict(
            time_matrix=time_matrix,
            visited_clients=visited_clients,
            is_station=is_station,
            current_index=current_index,
            battery_remaining=battery_remaining,
            actions=actions,
            logprobs=logprobs,
            returns=returns,
            advantages=advantages,
            values=values,
        )

    def iterate_minibatches(self, batch_size: int, device: torch.device) -> Iterator[Dict[str, torch.Tensor]]:
        tensors = self.as_tensors(device)
        T = tensors["actions"].shape[0]
        idx = np.arange(T)
        np.random.shuffle(idx)
        for start in range(0, T, batch_size):
            sel = idx[start:start + batch_size]
            yield {k: v[sel] for k, v in tensors.items()}
