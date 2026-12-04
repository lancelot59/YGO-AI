"""Terminal and event-based rewards for PPO training."""

from __future__ import annotations

from collections import Counter
from typing import Literal

import numpy as np


Outcome = Literal["win", "loss", "draw"]

REWARD_BY_OUTCOME: dict[Outcome, float] = {
    "win": 3.0,
    "loss": -1.0,
    "draw": 1.0,
}

# Deus Machinex and Oracle King d'Arc
MACHINEX_CARD_ID = "46593546"
ORACLE_KING_DARC_CARD_ID = "79559912"

# Reward for successfully summoning Oracle King d'Arc from the Extra Deck.
ORACLE_KING_DARC_SUMMON_REWARD = 0.30

# Location penalties for both protected Extra Deck monsters
MACHINEX_TO_GY_REWARD = -1.0
MACHINEX_BANISHED_REWARD = -1.0
ORACLE_KING_DARC_TO_GY_REWARD = -1.0
ORACLE_KING_DARC_BANISHED_REWARD = -1.0

# Attack reward values
ATTACK_WEAKER_MONSTER_REWARD = 0.05
DIRECT_ATTACK_REWARD = 0.10
ATTACK_STRONGER_MONSTER_PENALTY = -0.50
ZERO_ATK_ATTACK_PENALTY = -0.50


def terminal_reward(outcome: Outcome) -> float:
    """Map a confirmed duel outcome to the agreed terminal reward."""
    try:
        return REWARD_BY_OUTCOME[outcome]
    except KeyError as exc:
        raise ValueError(f"unsupported duel outcome: {outcome!r}") from exc


def card_location_counts(observation) -> Counter[tuple[str, str]]:
    """Count our visible cards by card ID and location.

    The observation is decoded using ygo-env's canonical card decoder.
    Only cards owned by the observing player are included.
    """
    if "cards_" not in observation:
        return Counter()

    from ygoenv.decoding import decode_cards

    cards = np.asarray(observation["cards_"]).copy()

    if cards.ndim == 3:
        if cards.shape[0] != 1:
            raise ValueError(
                "card_location_counts currently expects one environment"
            )
        cards = cards[0]
    elif cards.ndim != 2:
        raise ValueError(
            f"unexpected cards_ shape: {cards.shape}"
        )

    decoded_cards = decode_cards(cards)

    counts: Counter[tuple[str, str]] = Counter()

    for card in decoded_cards:
        if card.card_id is None:
            continue

        if card.owner != "me" or card.location is None:
            continue

        counts[(str(card.card_id), str(card.location))] += 1

    return counts


def _count_location_transition(
    before: Counter[tuple[str, str]],
    after: Counter[tuple[str, str]],
    card_id: str,
    source: str,
    destination: str,
) -> int:
    """Count cards of a given ID moving from one location to another.

    Uses both the decrease at the source and increase at the destination,
    avoiding false positives from unrelated changes in card counts.
    """
    source_left = max(
        0,
        before[(card_id, source)] - after[(card_id, source)],
    )

    destination_entered = max(
        0,
        after[(card_id, destination)] - before[(card_id, destination)],
    )

    return min(source_left, destination_entered)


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

    return reward, events


def transition_reward(
    previous_locations: Counter[tuple[str, str]],
    current_observation,
    *,
    battle_events=None,
    battle_event_count=None,
) -> tuple[float, dict[str, int], Counter[tuple[str, str]]]:
    """Calculate rewards from card-location changes and resolved attacks.

    Returns:
        reward:
            Total shaping reward for this transition.

        events:
            Counts of the individual reward events.

        current_locations:
            Card-location counts for the current observation, to reuse
            as the previous state on the next transition.
    """
    current_locations = card_location_counts(current_observation)

    events = {
        "oracle_king_darc_summons": 0,
        "machinex_to_gy": 0,
        "machinex_banished": 0,
        "oracle_king_darc_to_gy": 0,
        "oracle_king_darc_banished": 0,
        "attacks_weaker": 0,
        "direct_attacks": 0,
        "attacks_stronger": 0,
        "zero_atk_attacks": 0,
        "equal_stat_attacks": 0,
    }

    # Reward a successful Oracle King d'Arc summon from the Extra Deck.
    events["oracle_king_darc_summons"] = _count_location_transition(
        previous_locations,
        current_locations,
        ORACLE_KING_DARC_CARD_ID,
        "Extra Deck",
        "Main Monster Zone",
    )

    # Count Machinex entering the Graveyard.
    events["machinex_to_gy"] = max(
        0,
        current_locations[(MACHINEX_CARD_ID, "Graveyard")]
        - previous_locations[(MACHINEX_CARD_ID, "Graveyard")],
    )

    # Count Machinex entering the banished location.
    events["machinex_banished"] = max(
        0,
        current_locations[(MACHINEX_CARD_ID, "Banished")]
        - previous_locations[(MACHINEX_CARD_ID, "Banished")],
    )

    # Apply the same location penalties to Oracle King d'Arc.
    events["oracle_king_darc_to_gy"] = max(
        0,
        current_locations[(ORACLE_KING_DARC_CARD_ID, "Graveyard")]
        - previous_locations[(ORACLE_KING_DARC_CARD_ID, "Graveyard")],
    )
    events["oracle_king_darc_banished"] = max(
        0,
        current_locations[(ORACLE_KING_DARC_CARD_ID, "Banished")]
        - previous_locations[(ORACLE_KING_DARC_CARD_ID, "Banished")],
    )

    reward = (
        events["oracle_king_darc_summons"]
        * ORACLE_KING_DARC_SUMMON_REWARD
        + events["machinex_to_gy"] * MACHINEX_TO_GY_REWARD
        + events["machinex_banished"] * MACHINEX_BANISHED_REWARD
        + events["oracle_king_darc_to_gy"]
        * ORACLE_KING_DARC_TO_GY_REWARD
        + events["oracle_king_darc_banished"]
        * ORACLE_KING_DARC_BANISHED_REWARD
    )

    attack_reward, attack_events = attack_event_rewards(
        battle_events,
        battle_event_count,
    )
    reward += attack_reward
    events.update(attack_events)

    return reward, events, current_locations