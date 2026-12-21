"""Generic ordered-action tracking and reward shaping for scripted combos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .combos import ComboSpec, FAIRY_TAIL_COMBO, FAIRY_TAIL_SPEC

COMBO_REWARD = 2.0
WRONG_ACTION_PENALTY = -0.1


def action_matches(action: Any, expected: dict[str, Any]) -> bool:
    if getattr(action, "msg_name", None) != "SELECT_IDLECMD":
        return False
    if "phase_id" in expected:
        return int(getattr(action, "phase_id", -1)) == int(expected["phase_id"])
    if getattr(action, "act_name", None) != expected["act"]:
        return False
    if str(getattr(action, "card_id", None)) != str(expected["card"]):
        return False
    effect_id = expected.get("effect_id")
    return effect_id is None or int(getattr(action, "effect_id", -1)) == int(effect_id)


@dataclass
class ComboTracker:
    """Track the next expected combo action independently of any specific deck."""

    spec: ComboSpec = FAIRY_TAIL_SPEC
    next_step: int = 0
    armed: bool = False
    completed: bool = False
    steps_completed: int = 0
    wrong_actions: int = 0
    out_of_order_actions: int = 0
    total_reward: float = 0.0
    broken_attempts: int = 0

    def progress_vector(self):
        return self.spec.progress_vector(self.next_step)

    def _reset_attempt(self) -> None:
        self.next_step = 0
        self.armed = False
        self.broken_attempts += 1

    def score(self, legal_actions: Sequence[Any], selected_index: int) -> float:
        if not legal_actions:
            return 0.0
        if not 0 <= int(selected_index) < len(legal_actions):
            raise IndexError(f"selected action index out of range: {selected_index}")

        selected = legal_actions[int(selected_index)]
        if getattr(selected, "msg_name", None) != "SELECT_IDLECMD" or self.completed:
            return 0.0

        first = self.spec.steps[0]
        if not self.armed:
            self.armed = any(action_matches(action, first) for action in legal_actions)
            if not self.armed:
                return 0.0

        expected = self.spec.steps[self.next_step]
        if not any(action_matches(action, expected) for action in legal_actions):
            self._reset_attempt()
            if any(action_matches(action, first) for action in legal_actions):
                self.armed = True
                if action_matches(selected, first):
                    self.next_step = 1
                    self.steps_completed += 1
                    self.total_reward += COMBO_REWARD
                    return COMBO_REWARD
            return 0.0

        if action_matches(selected, expected):
            self.next_step += 1
            self.steps_completed += 1
            reward = COMBO_REWARD
            if self.next_step == len(self.spec.steps):
                self.completed = True
        else:
            self.wrong_actions += 1
            if any(
                action_matches(selected, step)
                for step in self.spec.steps[self.next_step + 1 :]
            ):
                self.out_of_order_actions += 1
            reward = WRONG_ACTION_PENALTY

        self.total_reward += reward
        return reward


# Backwards-compatible name for existing Fairy Tail training scripts.
FairyTailComboTracker = ComboTracker
