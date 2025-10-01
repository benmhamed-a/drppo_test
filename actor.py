# actor.py
from __future__ import annotations
import torch
import torch.nn as nn

class DroneActor(nn.Module):
    """
    Policy network for Drone TSP with battery + stations.
    Produces masked logits over N nodes using per-node features.

    Features per node j (all normalized/scalar):
        1) time_from_current_to_j / battery_capacity
        2) is_station[j] (0/1)
        3) is_current (j == current_index)
        4) visited_client[j] (1 if visited AND not a station; else 0)
        5) battery_remaining / battery_capacity   (global, repeated)
        6) min_time_from_j_to_any_station / battery_capacity
        7) clients_left_ratio = (#unvisited_clients / n_clients)   (global, repeated)
    """
    def __init__(self, battery_capacity: float, hidden_dim: int = 256):
        super().__init__()
        self.battery_capacity = float(battery_capacity)
        self.feature_dim = 7

        self.mlp = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.out = nn.Linear(hidden_dim, 1, bias=False)

    def _build_features_and_mask(self,
                                 time_matrix: torch.Tensor,          # (B, N, N)
                                 visited_clients: torch.Tensor,      # (B, N) bool
                                 is_station: torch.Tensor,           # (B, N) bool
                                 current_index: torch.Tensor,        # (B,) long
                                 battery_remaining: torch.Tensor     # (B,) float
                                 ) -> tuple[torch.Tensor, torch.Tensor]:
        device = time_matrix.device
        B, N, _ = time_matrix.shape
        arangeB = torch.arange(B, device=device)
        arangeN = torch.arange(N, device=device).unsqueeze(0).expand(B, N)

        # Row of times from current node to each candidate
        t_cur = time_matrix[arangeB, current_index]  # (B, N)

        # Min time from each candidate j to any station
        # time_matrix[:, j, k] for all station k; select via boolean mask along last dim
        station_mask3 = is_station.unsqueeze(1).expand(B, N, N)  # (B, N, N)
        station_times = time_matrix.masked_fill(~station_mask3, float('inf'))  # (B, N, N)
        min_to_station = station_times.min(dim=-1).values  # (B, N)
        min_to_station[torch.isinf(min_to_station)] = 0.0

        # Globals
        battery_ratio = (battery_remaining / self.battery_capacity).clamp(0.0, 1.0).unsqueeze(1).expand(B, N)
        n_clients = (~is_station).sum(dim=1)  # (B,)
        visited_clients_only = visited_clients & (~is_station)
        clients_visited = visited_clients_only.sum(dim=1)  # (B,)
        clients_left_ratio = ((n_clients - clients_visited).float() / n_clients.clamp(min=1).float()).unsqueeze(1).expand(B, N)

        is_current = (arangeN == current_index.unsqueeze(1))
        visited_flag = visited_clients_only.float()  # (B, N)

        # Features
        x = torch.stack([
            (t_cur / self.battery_capacity).clamp(min=0.0),
            is_station.float(),
            is_current.float(),
            visited_flag,
            battery_ratio,
            (min_to_station / self.battery_capacity).clamp(min=0.0),
            clients_left_ratio,
        ], dim=-1)  # (B, N, F)

        # Valid-action mask
        feasible = t_cur <= (battery_remaining.unsqueeze(1) + 1e-6)          # battery check
        not_current = ~is_current
        not_visited_or_station = (~visited_clients) | is_station             # visited clients forbidden; stations always ok

        clients_left_bool = (n_clients - clients_visited) > 0               # (B,)
        allowed = torch.where(
            clients_left_bool.unsqueeze(1),
            not_visited_or_station,
            is_station                                                      # when all clients done, only stations allowed
        )
        valid = feasible & not_current & allowed  # (B, N)

        return x, valid

    def forward(self,
                time_matrix: torch.Tensor,
                visited_clients: torch.Tensor,
                is_station: torch.Tensor,
                current_index: torch.Tensor,
                battery_remaining: torch.Tensor) -> torch.Tensor:
        """
        Returns masked logits of shape (B, N).
        """
        x, valid = self._build_features_and_mask(time_matrix, visited_clients, is_station, current_index, battery_remaining)
        B, N, F = x.shape
        h = self.mlp(x.reshape(B * N, F))
        logits = self.out(h).reshape(B, N).squeeze(-1)  # (B, N)

        masked_logits = logits.masked_fill(~valid, -1e9)
        return masked_logits

    @torch.no_grad()
    def act(self,
            time_matrix: torch.Tensor,
            visited_clients: torch.Tensor,
            is_station: torch.Tensor,
            current_index: torch.Tensor,
            battery_remaining: torch.Tensor):
        logits = self.forward(time_matrix, visited_clients, is_station, current_index, battery_remaining)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action, logp
