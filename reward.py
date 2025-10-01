# reward.py
def step_reward(travel_time: float) -> float:
    """Per-step reward: negative of flight time (seconds)."""
    return -float(travel_time)

def invalid_action_penalty() -> float:
    """
    Small penalty for invalid/blocked actions.
    Keep modest so PPO can recover; tune if agent gets stuck.
    """
    return -10.0
