"""Reusable combo definitions shared by data collection, cloning, and PPO."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


FAIRY_TAIL_STEPS = (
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
    {"act": "SpSummon", "card": "65301952"},                 # Alchemic Magician
)


@dataclass(frozen=True)
class ComboSpec:
    """An ordered sequence of open-board actions; resolver prompts are not steps."""

    name: str
    steps: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("combo name cannot be empty")
        if not self.steps:
            raise ValueError("a combo must contain at least one step")
        for index, step in enumerate(self.steps):
            if "card" not in step:
                raise ValueError(f"combo step {index} needs a 'card' key")
            if "phase_id" not in step and not step.get("act"):
                raise ValueError(f"combo step {index} needs 'act' or 'phase_id'")

    @property
    def progress_size(self) -> int:
        # One-hot state includes the completed state.
        return len(self.steps) + 1

    def progress_vector(self, next_step: int):
        import numpy as np

        if not 0 <= next_step <= len(self.steps):
            raise ValueError(f"next_step out of range: {next_step}")
        result = np.zeros(self.progress_size, dtype=np.float32)
        result[next_step] = 1.0
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "steps": [dict(step) for step in self.steps]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ComboSpec":
        return cls(
            name=str(data["name"]),
            steps=tuple(dict(step) for step in data["steps"]),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "ComboSpec":
        source = Path(path)
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))


FAIRY_TAIL_COMBO = FAIRY_TAIL_STEPS
FAIRY_TAIL_SPEC = ComboSpec(name="fairy_tail", steps=FAIRY_TAIL_STEPS)
