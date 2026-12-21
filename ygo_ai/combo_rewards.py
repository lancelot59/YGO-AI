"""Ordered action rewards for the Magistus / Fairy Tail combo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


COMBO_REWARD = 2.0
WRONG_ACTION_PENALTY = -0.1

# Keep this order identical to COMBO in scripts/run_magistus_fairy_tail_combo.py.
# Only actions chosen from SELECT_IDLECMD are represented here. Resolver prompts
# (chain links, card/target/material selections, options, and zones) are ignored.
FAIRY_TAIL_COMBO = (
    {"act": "Activate", "card": "96228804", "effect_id": 2},  # Regulus
    {"act": "Activate", "card": "34041788"},                 # Empire of Endymion
    {"act": "Activate", "card": "22623509"},                 # Verre
    {"act": "SpSummon", "card": "34755994"},                 # Artemis
    {"act": "SpSummon", "card": "20714553"},                 # Endymion
    {"act": "Activate", "card": "34755994"},                 # Artemis effect
    {"act": "Activate", "card": "42544773"},                 # Spenta
    {"act": "Activate", "card": "73664385"},                 # Verre Magic - Lacrima
    {"act": "Activate", "card": "64756282"},                 # Genni
    {"act": "Activate", "card": "36099130"},                 # Zoroa, Magistus of Flame
    {"act": "Activate", "card": "42544773"},                 # Spenta again
    {"act": "SpSummon", "card": "66532962"},                 # First Chorozo
    {"act": "SpSummon", "card": "27548199"},                 # Borreload Savage Dragon
    {"act": "Activate", "card": "37260677"},                 # Zoroa Verethragna
    {"act": "SpSummon", "card": "66532962"},                 # Second Chorozo
    {"act": "SpSummon", "card": "27632520"},                 # Wiccat
    {"act": "Activate", "card": "27632520"},                 # Wiccat effect
    {"act": "Activate", "card": "19144622"},                 # Matchgiru
    {"act": "Activate", "card": "56725612"},                 # Fairy Tail Ball
    {"act": "Activate", "card": "82119326"},                 # Tails equips to Wiccat
    {"act": "Summon", "card": "86937530"},                   # Luna
    {"act": "Activate", "card": "82119326"},                 # Tails fusion summon
    {"act": "SpSummon", "card": "65301952"},                 # Alchemic Magician
    {"act": "Set", "card": "48130397"},                      # Set Super Polymerization
)


def _matches(action: Any, expected: dict[str, Any]) -> bool:
    if getattr(action, "msg_name", None) != "SELECT_IDLECMD":
        return False
    if getattr(action, "act_name", None) != expected["act"]:
        return False
    if str(getattr(action, "card_id", None)) != expected["card"]:
        return False
    effect_id = expected.get("effect_id")
    return effect_id is None or int(getattr(action, "effect_id", -1)) == effect_id


@dataclass
class FairyTailComboTracker:
    """Reward the exact next combo action and penalize every other idle action.

    Penalties are dormant until Regulus becomes a legal idle action. Once it
    appears, the tracker stays armed until the combo is started. After the
    first correct action, every incorrect idle action is penalized without
    resetting or advancing combo progress.
    """

    next_step: int = 0
    armed: bool = False
    completed: bool = False
    steps_completed: int = 0
    wrong_actions: int = 0
    out_of_order_actions: int = 0
    total_reward: float = 0.0
    broken_attempts: int = 0

    def progress_vector(self):
        import numpy as np
        progress = np.zeros(len(FAIRY_TAIL_COMBO) + 1, dtype=np.float32)
        progress[min(self.next_step, len(FAIRY_TAIL_COMBO))] = 1.0
        return progress

    def _reset_attempt(self):
        self.next_step = 0
        self.armed = False
        self.broken_attempts += 1

    def score(self, legal_actions, selected_index: int) -> float:
        if not legal_actions:
            return 0.0
        if not 0 <= int(selected_index) < len(legal_actions):
            raise IndexError(f"selected action index out of range: {selected_index}")

        selected = legal_actions[int(selected_index)]
        if getattr(selected, "msg_name", None) != "SELECT_IDLECMD":
            return 0.0
        if self.completed:
            return 0.0

        if not self.armed:
            first = FAIRY_TAIL_COMBO[0]
            self.armed = any(_matches(action, first) for action in legal_actions)
            if not self.armed:
                return 0.0

        expected = FAIRY_TAIL_COMBO[self.next_step]
        # Only assess availability at an open-board decision. If the expected
        # action is no longer legal, this attempt cannot continue. Do not keep
        # punishing unrelated actions against an impossible milestone.
        if not any(_matches(action, expected) for action in legal_actions):
            self._reset_attempt()
            first = FAIRY_TAIL_COMBO[0]
            if any(_matches(action, first) for action in legal_actions):
                self.armed = True
                if _matches(selected, first):
                    self.next_step = 1
                    self.steps_completed += 1
                    reward = COMBO_REWARD
                    self.total_reward += reward
                    return reward
            return 0.0

        if _matches(selected, expected):
            self.next_step += 1
            self.steps_completed += 1
            reward = COMBO_REWARD
            if self.next_step == len(FAIRY_TAIL_COMBO):
                self.completed = True
        else:
            self.wrong_actions += 1
            if any(
                _matches(selected, step)
                for step in FAIRY_TAIL_COMBO[self.next_step + 1 :]
            ):
                self.out_of_order_actions += 1
            reward = WRONG_ACTION_PENALTY

        self.total_reward += reward
        return reward
