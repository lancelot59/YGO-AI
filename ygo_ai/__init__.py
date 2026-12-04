"""Starter agent and duel runner for the ygo-env project."""

from .agent import RandomLegalAgent, legal_action_indices
from .rewards import terminal_reward
from .runner import (
    DuelResult,
    SimulationResult,
    run_random_duel,
    run_random_simulation,
    write_simulation_json,
)

__all__ = [
    "RandomLegalAgent",
    "legal_action_indices",
    "terminal_reward",
    "DuelResult",
    "SimulationResult",
    "run_random_duel",
    "run_random_simulation",
    "write_simulation_json",
]

# PPO is imported lazily by users who need training; torch is already a ygo-env dependency.
from .policy import ActionScoringPolicy, PolicyObservation
from .ppo import PPOConfig, PPOTrainer, compute_gae

__all__ += [
    "ActionScoringPolicy",
    "PolicyObservation",
    "PPOConfig",
    "PPOTrainer",
    "compute_gae",
]
