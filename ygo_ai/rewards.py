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

# Deus Machinex
MACHINEX_CARD_ID = "46593546"

# Event reward values
EXTRA_DECK_SUMMON_REWARD = 0.10
MACHINEX_SUMMON_REWARD = 0.30
MACHINEX_TO_GY_REWARD = -1.0
MACHINEX_BANISHED_REWARD = -1.0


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


def transition_reward(
    previous_locations: Counter[tuple[str, str]],
    current_observation,
) -> tuple[float, dict[str, int], Counter[tuple[str, str]]]:
    """Calculate rewards from card-location changes between observations.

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
        "extra_deck_summons": 0,
        "machinex_summons": 0,
        "machinex_to_gy": 0,
        "machinex_banished": 0,
    }

    # Count successful Extra Deck summons.
    #
    # A card must leave the Extra Deck and appear in our Main Monster Zone.
    all_card_ids = {
        card_id
        for card_id, _ in previous_locations
    } | {
        card_id
        for card_id, _ in current_locations
    }

    for card_id in all_card_ids:
        if card_id is None:
            continue

        summoned = _count_location_transition(
            previous_locations,
            current_locations,
            card_id,
            "Extra Deck",
            "Main Monster Zone",
        )

        events["extra_deck_summons"] += summoned

        if card_id == MACHINEX_CARD_ID:
            events["machinex_summons"] += summoned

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

    reward = (
        events["extra_deck_summons"] * EXTRA_DECK_SUMMON_REWARD
        + events["machinex_summons"] * MACHINEX_SUMMON_REWARD
        + events["machinex_to_gy"] * MACHINEX_TO_GY_REWARD
        + events["machinex_banished"] * MACHINEX_BANISHED_REWARD
    )

    return reward, events, current_locations