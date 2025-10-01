# critic.py
from __future__ import annotations
import torch
import torch.nn as nn

class DroneCritic(nn.Module):
    """
    Value network using the same per-node features as the actor.
    Aggregates node embeddings (masked mean over valid nodes) + current-node embedding + global scalars.
    """
    def __init__(self, battery_capacity: float, hidden_dim: int = 256):
        super().__init__()
        self.battery_capacity = float(battery_capacity)
        self.feature_dim = 7

        self.embed = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),  # pooled + current + globals(2)
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _features_and_masks(self,
                            time_matrix: torch.Tensor,          # (B, N, N)
                            visited_clients: torch.Tensor,      # (B, N) bool
                            is_station: torch.Tensor,           # (B, N) bool
                            current_index: torch.Tensor,        # (B,)
                            battery_remaining: torch.Tensor):   # (B,)
        device = time_matrix.device
        B, N, _ = time_matrix.shape
        arangeB = torch.arange(B, device=device)
        arangeN = torch.arange(N, device=device).unsqueeze(0).expand(B, N)

        t_cur = time_matrix[arangeB, current_index]  # (B, N)

        station_mask3 = is_station.unsqueeze(1).expand(B, N, N)
        station_times = time_matrix.masked_fill(~station_mask3, float('inf'))
        min_to_station = station_times.min(dim=-1).values
        min_to_station[torch.isinf(min_to_station)] = 0.0

        battery_ratio = (battery_remaining / self.battery_capacity).clamp(0.0, 1.0).unsqueeze(1).expand(B, N)
        n_clients = (~is_station).sum(dim=1)
        visited_clients_only = visited_clients & (~is_station)
        clients_visited = visited_clients_only.sum(dim=1)
        clients_left_ratio = ((n_clients - clients_visited).float() / n_clients.clamp(min=1).float()).unsqueeze(1).expand(B, N)

        is_current = (arangeN == current_index.unsqueeze(1))
        visited_flag = visited_clients_only.float()

        x = torch.stack([
            (t_cur / self.battery_capacity).clamp(min=0.0),
            is_station.float(),
            is_current.float(),
            visited_flag,
            battery_ratio,
            (min_to_station / self.battery_capacity).clamp(min=0.0),
            clients_left_ratio,
        ], dim=-1)  # (B, N, F)

        feasible = t_cur <= (battery_remaining.unsqueeze(1) + 1e-6)
        not_current = ~is_current
        not_visited_or_station = (~visited_clients) | is_station
        clients_left_bool = (n_clients - clients_visited) > 0
        allowed = torch.where(
            clients_left_bool.unsqueeze(1),
            not_visited_or_station,
            is_station
        )
        valid = feasible & not_current & allowed  # (B, N)

        return x, valid, battery_ratio[:, 0], (n_clients - clients_visited).float() / n_clients.clamp(min=1).float()

    def forward(self,
                time_matrix: torch.Tensor,
                visited_clients: torch.Tensor,
                is_station: torch.Tensor,
                current_index: torch.Tensor,
                battery_remaining: torch.Tensor) -> torch.Tensor:
        x, valid, battery_ratio_scalar, clients_left_ratio_scalar = self._features_and_masks(
            time_matrix, visited_clients, is_station, current_index, battery_remaining
        )
        B, N, F = x.shape
        emb = self.embed(x.reshape(B * N, F)).reshape(B, N, -1)  # (B, N, H)

        # masked mean over valid actions; fallback to mean over all nodes if no valid (rare)
        valid_f = valid.float()
        denom = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (emb * valid_f.unsqueeze(-1)).sum(dim=1) / denom  # (B, H)

        # current-node embedding
        arangeB = torch.arange(B, device=x.device)
        current_emb = emb[arangeB, current_index]  # (B, H)

        # two global scalars
        globals_ = torch.stack([battery_ratio_scalar, clients_left_ratio_scalar], dim=1)  # (B, 2)

        v = self.head(torch.cat([pooled, current_emb, globals_], dim=1)).squeeze(-1)  # (B,)
        return v
