"""Terminal and event-based rewards for PPO training."""

from __future__ import annotations

from typing import Literal

import numpy as np


Outcome = Literal["win", "loss", "draw"]

REWARD_BY_OUTCOME: dict[Outcome, float] = {
    "win": 3.0,
    "loss": -1.0,
    "draw": 1.0,
}

# Attack reward values
ATTACK_WEAKER_MONSTER_REWARD = 0.05
DIRECT_ATTACK_REWARD = 0.10
ATTACK_STRONGER_MONSTER_PENALTY = -0.50
ZERO_ATK_ATTACK_PENALTY = -0.50
EQUAL_STAT_ATTACK_PENALTY = -0.05


def terminal_reward(outcome: Outcome) -> float:
    """Map a confirmed duel outcome to the agreed terminal reward."""
    try:
        return REWARD_BY_OUTCOME[outcome]
    except KeyError as exc:
        raise ValueError(f"unsupported duel outcome: {outcome!r}") from exc


def attack_event_rewards(
    battle_events,
    battle_event_count,
) -> tuple[float, dict[str, int]]:
    """Calculate rewards from resolved battles made by our monsters.

    Each event contains:
        attacker_atk
        defender_atk
        defender_def
        defender_is_defense
        has_target
    """
    events = {
        "attacks_weaker": 0,
        "direct_attacks": 0,
        "attacks_stronger": 0,
        "zero_atk_attacks": 0,
        "equal_stat_attacks": 0,
    }

    if battle_events is None or battle_event_count is None:
        return 0.0, events

    rows = np.asarray(battle_events)

    # Native info may retain a leading single-environment dimension.
    if rows.ndim == 3:
        if rows.shape[0] != 1:
            raise ValueError(
                "attack_event_rewards expects one environment"
            )
        rows = rows[0]

    # The C++ wrapper exports a flat fixed-size event array.
    if rows.ndim == 1:
        if rows.size % 5 != 0:
            raise ValueError(
                f"unexpected flattened battle_events size: {rows.size}"
            )
        rows = rows.reshape(-1, 5)

    if rows.ndim != 2 or rows.shape[1] < 5:
        raise ValueError(
            f"unexpected battle_events shape: {rows.shape}"
        )

    count_array = np.asarray(battle_event_count)
    count = int(count_array.reshape(-1)[0]) if count_array.size else 0
    count = max(0, min(count, len(rows)))

    reward = 0.0

    for row in rows[:count]:
        attacker_atk = int(row[0])
        defender_atk = int(row[1])
        defender_def = int(row[2])
        defender_is_defense = bool(row[3])
        has_target = bool(row[4])

        # This penalty takes priority over every other attack reward.
        if attacker_atk == 0:
            events["zero_atk_attacks"] += 1
            reward += ZERO_ATK_ATTACK_PENALTY
            continue

        if not has_target:
            events["direct_attacks"] += 1
            reward += DIRECT_ATTACK_REWARD
            continue

        defender_stat = (
            defender_def if defender_is_defense else defender_atk
        )

        if attacker_atk > defender_stat:
            events["attacks_weaker"] += 1
            reward += ATTACK_WEAKER_MONSTER_REWARD
        elif attacker_atk < defender_stat:
            events["attacks_stronger"] += 1
            reward += ATTACK_STRONGER_MONSTER_PENALTY
        else:
            events["equal_stat_attacks"] += 1
            reward += EQUAL_STAT_ATTACK_PENALTY

    return reward, events


def transition_reward(
    *,
    battle_events=None,
    battle_event_count=None,
) -> tuple[float, dict[str, int]]:
    """Calculate shaping rewards from resolved attacks.

    Monster-specific summon, Graveyard, and banishment rewards are
    intentionally omitted; this curriculum uses attack events only.
    """
    reward, events = attack_event_rewards(
        battle_events,
        battle_event_count,
    )
    return reward, events
