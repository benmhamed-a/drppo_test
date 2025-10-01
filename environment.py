# environment.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from reward import step_reward, invalid_action_penalty

@dataclass
class DroneTSPObservation:
    """
    Observation for the Drone TSP environment.
    time_matrix: (N, N) float32 of flight times (seconds).
    visited_clients: (N,) bool; only first n_clients entries are used (stations are always False here).
    is_station: (N,) bool; last n_stations entries should be True.
    current_index: int; current node index in [0, N).
    battery_remaining: float (seconds).
    n_clients: int
    n_stations: int
    start_index: int (the station we started from)
    """
    time_matrix: np.ndarray
    visited_clients: np.ndarray
    is_station: np.ndarray
    current_index: int
    battery_remaining: float
    n_clients: int
    n_stations: int
    start_index: int


class DroneTSPEnv:
    """
    Drone TSP environment with battery and recharging stations.

    - Nodes: N = n_clients + n_stations
      * indices [0 .. n_clients-1]   -> clients
      * indices [n_clients .. N-1]   -> stations
      CSV instances must be square N x N with the above convention.

    - Start: at a station node (random by default, or selectable)
    - End: episode terminates only when *all clients are visited* AND the drone is *at a station*.
    - Battery: decreases by travel time between nodes. When arriving at a station, battery resets to full capacity
               (instant recharge; no added time).
    - Reward: per step = -travel_time. Total return = negative of total flight time.
    - Invalid action: trying to move farther than remaining battery, selecting an already visited client,
                      selecting current node, or (after all clients visited) selecting a non-station -> small penalty; no move.
    """

    def __init__(self,
                 battery_capacity: float = 3600.0,
                 n_clients: int = 20,
                 n_stations: int = 5,
                 seed: Optional[int] = None):
        assert n_clients > 0 and n_stations > 0, "Need at least 1 client and 1 station"
        self.battery_capacity = float(battery_capacity)
        self.n_clients = int(n_clients)
        self.n_stations = int(n_stations)
        self.N = self.n_clients + self.n_stations

        self.rng = np.random.default_rng(seed)

        # Episode state (filled by load/reset)
        self.time_matrix: Optional[np.ndarray] = None  # (N, N) float32
        self.is_station: Optional[np.ndarray] = None   # (N,) bool
        self.visited_clients: Optional[np.ndarray] = None  # (N,) bool
        self.current_index: int = 0
        self.start_index: int = 0
        self.battery_remaining: float = self.battery_capacity
        self.total_time: float = 0.0
        self.route: List[int] = []
        self.done: bool = True

    # ---------- Instance loading ----------

    def load_instance_csv(self, path: str) -> None:
        mat = np.loadtxt(path, delimiter=",", dtype=np.float32)
        assert mat.ndim == 2 and mat.shape[0] == mat.shape[1], "CSV must be a square matrix"
        assert mat.shape[0] == self.N, f"CSV must be {self.N}x{self.N} (got {mat.shape})"
        self.time_matrix = mat
        self.is_station = np.zeros((self.N,), dtype=bool)
        self.is_station[self.n_clients:] = True  # last n_stations are stations

    # ---------- Helpers ----------

    def _obs(self) -> DroneTSPObservation:
        assert self.time_matrix is not None and self.is_station is not None and self.visited_clients is not None
        return DroneTSPObservation(
            time_matrix=self.time_matrix.copy(),
            visited_clients=self.visited_clients.copy(),
            is_station=self.is_station.copy(),
            current_index=int(self.current_index),
            battery_remaining=float(self.battery_remaining),
            n_clients=self.n_clients,
            n_stations=self.n_stations,
            start_index=int(self.start_index),
        )

    def _all_clients_visited(self) -> bool:
        # Only client indices [0 .. n_clients-1] matter
        return bool(self.visited_clients[:self.n_clients].all())

    # ---------- API ----------

    def reset(self,
              instance_csv: Optional[str] = None,
              start_station: Optional[int] = None) -> DroneTSPObservation:
        """
        Args:
            instance_csv: path to CSV time matrix. Required on first reset().
            start_station:
                - If None: randomly choose one of the station indices [n_clients..N-1]
                - If int in [0..n_stations-1]: choose the k-th station (global index = n_clients + k)
                - If int in [n_clients..N-1]: treated as the global station index directly
        """
        if instance_csv is not None or self.time_matrix is None:
            assert instance_csv is not None, "Provide --instance-csv on the first reset()"
            self.load_instance_csv(instance_csv)

        assert self.time_matrix is not None
        assert self.is_station is not None

        if start_station is None:
            self.start_index = int(self.rng.choice(np.arange(self.n_clients, self.N)))
        else:
            if 0 <= start_station < self.n_stations:
                self.start_index = self.n_clients + int(start_station)
            else:
                assert self.n_clients <= start_station < self.N, "start_station must be a station index"
                self.start_index = int(start_station)

        self.current_index = self.start_index
        self.visited_clients = np.zeros((self.N,), dtype=bool)  # stations always False here
        self.battery_remaining = float(self.battery_capacity)
        self.total_time = 0.0
        self.route = [self.start_index]
        self.done = False
        return self._obs()

    def step(self, action: int) -> Tuple[DroneTSPObservation, float, bool, Dict[str, Any]]:
        """
        Action = next node index in [0, N).
        Invalid actions produce a small penalty and do not change the state (keeps episode running).
        """
        if self.done:
            raise RuntimeError("Episode already done; call reset()")

        assert self.time_matrix is not None and self.is_station is not None and self.visited_clients is not None
        N = self.N

        # Basic validation
        if not (0 <= action < N) or action == self.current_index:
            return self._obs(), invalid_action_penalty(), False, {"invalid_action": True, "reason": "out_of_range_or_self"}

        travel = float(self.time_matrix[self.current_index, action])

        # Battery feasibility
        if travel > self.battery_remaining + 1e-8:
            return self._obs(), invalid_action_penalty(), False, {"invalid_action": True, "reason": "battery"}

        # Already-visited client? (stations are always allowed)
        if (action < self.n_clients) and self.visited_clients[action]:
            return self._obs(), invalid_action_penalty(), False, {"invalid_action": True, "reason": "visited_client"}

        # If all clients already visited, we must go to a station
        if self._all_clients_visited() and not self.is_station[action]:
            return self._obs(), invalid_action_penalty(), False, {"invalid_action": True, "reason": "must_finish_at_station"}

        # --- apply transition ---
        reward = step_reward(travel)   # negative travel time
        self.total_time += travel
        self.battery_remaining -= travel
        self.current_index = action
        self.route.append(action)

        # Recharge if at station (instant, no time added)
        if self.is_station[action]:
            self.battery_remaining = float(self.battery_capacity)
        else:
            # Mark client visited
            self.visited_clients[action] = True

        # Termination: all clients visited AND at a station
        if self._all_clients_visited() and self.is_station[self.current_index]:
            self.done = True
            info = {
                "route": self.route.copy(),
                "total_time": float(self.total_time),
                "start_index": int(self.start_index),
            }
            return self._obs(), reward, True, info

        return self._obs(), reward, False, {}
