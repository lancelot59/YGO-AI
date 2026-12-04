"""Minimal agents that choose only from actions supplied by ygo-env."""

from __future__ import annotations

from typing import Mapping

import numpy as np


def _action_matrix(observation: Mapping[str, np.ndarray], env_index: int = 0) -> np.ndarray:
    if "actions_" not in observation:
        raise KeyError("observation is missing 'actions_'")

    actions = np.asarray(observation["actions_"])
    if actions.ndim == 3:
        if not 0 <= env_index < actions.shape[0]:
            raise IndexError(f"env_index {env_index} outside batch of {actions.shape[0]}")
        actions = actions[env_index]
    elif actions.ndim != 2:
        raise ValueError(
            "actions_ must have shape (n_actions, n_features) or "
            "(n_envs, n_actions, n_features); "
            f"got {actions.shape}"
        )
    return actions


def legal_action_indices(
    observation: Mapping[str, np.ndarray], env_index: int = 0
) -> np.ndarray:
    """Return row indices containing legal action candidates.

    The native observation pads the action matrix with all-zero rows. A row is
    considered populated when any feature is nonzero, matching ygo-env's own
    decoder's validity check.
    """
    actions = _action_matrix(observation, env_index)
    if actions.ndim != 2 or actions.shape[1] != 12:
        raise ValueError(f"expected actions_ with 12 features per row, got {actions.shape}")
    return np.flatnonzero(np.any(actions != 0, axis=1))


class RandomLegalAgent:
    """Uniformly sample one of the currently legal action candidates."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(
        self, observation: Mapping[str, np.ndarray], env_index: int = 0
    ) -> int:
        candidates = legal_action_indices(observation, env_index)
        if candidates.size == 0:
            raise RuntimeError("the environment supplied no legal action candidates")
        return int(self.rng.choice(candidates))
