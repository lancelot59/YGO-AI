
#!/usr/bin/env python3
"""
Magistus / Fairy Tail combo probe.

Starts a controlled YGOEnv board with:
    - Regulus, the Prince of Endymion
    - Fairy Tail - Luna

Prints and records the simulator's legal actions, decoded cards,
and action history.

This is the diagnostic foundation for the full scripted combo executor.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ygoenv import GameMode, YGOEnv
from ygoenv.decoding import decode_all_batch


DECK = "magistus fairy tail"

REGULUS = "96228804"
LUNA = "86937530"
REGULUS = 96228804
TRIPLE_TACTICS_TALENT = 25311006
CALLED_BY_THE_GRAVE = 24224830
DROLL_AND_LOCK_BIRD = 94145021

OPENING_HAND = [
    REGULUS,
    LUNA,
    TRIPLE_TACTICS_TALENT,
    CALLED_BY_THE_GRAVE,
    DROLL_AND_LOCK_BIRD,
]


def serialise(value):
    if is_dataclass(value):
        return asdict(value)

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (list, tuple)):
        return [serialise(v) for v in value]

    if isinstance(value, dict):
        return {str(k): serialise(v) for k, v in value.items()}

    return value


def get_decoded(env):
    decoded = decode_all_batch(env._obs, False)[0]
    cards, actions, history = decoded
    return list(cards), list(actions), list(history)


def print_cards(cards):
    print("\n=== BOARD ===")

    for card in cards:
        print(
            f"{card.card_id or '?':>10} | "
            f"{card.owner:<5} | "
            f"{str(card.location):<20} | "
            f"{str(card.position):<18} | "
            f"overlay={card.overlay}"
        )


def print_actions(actions):
    print("\n=== LEGAL ACTIONS ===")

    if not actions:
        print("No legal actions.")
        return

    for index, action in enumerate(actions):
        print(
            f"{index:>2}: "
            f"{action.msg_name:<22} "
            f"act={str(action.act_name):<12} "
            f"card={str(action.card_id):<12} "
            f"effect={action.effect_id:<5} "
            f"finish={action.finish}"
        )


def print_history(history):
    print("\n=== RECENT ACTION HISTORY ===")

    for action in history[-20:]:
        print(
            f"{action.msg_name:<22} "
            f"act={str(action.act_name):<12} "
            f"card={str(action.card_id):<12} "
            f"effect={action.effect_id}"
        )


def snapshot(env):
    cards, actions, history = get_decoded(env)

    return {
        "timestamp": datetime.now().isoformat(),
        "cards": serialise(cards),
        "actions": serialise(actions),
        "history": serialise(history),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--deck",
        default=DECK,
        help="Deck filename stem in ygo-env/assets/deck/",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--output",
        default="runs/magistus_combo_probe.json",
    )
    args = parser.parse_args()

    print("Starting Magistus / Fairy Tail combo probe")
    print(f"Deck: {args.deck}")
    print(f"Opening hand: {OPENING_HAND}")
    print(f"Seed: {args.seed}")

    env = YGOEnv(
        mode=GameMode.BOARD_SETUP,
        deck=args.deck,
        num_envs=1,
        seed_mode="full_det",
        base_seed=args.seed,
        opening_hand=OPENING_HAND,
        reward_mode="duel",
        episode_done_mode="turn",
        oppo_info=True,
    )

    try:
        cards, actions, history = get_decoded(env)

        print_cards(cards)
        print_actions(actions)
        print_history(history)

        result = {
            "deck": args.deck,
            "seed": args.seed,
            "opening_hand": OPENING_HAND,
            "initial_state": snapshot(env),
        }

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

        print(f"\nSaved diagnostic data to: {output}")

        print("\n=== INITIAL STATE CHECK ===")

        for card_id, label in [
            (REGULUS, "Regulus"),
            (LUNA, "Luna"),
        ]:
            present = any(
                c.card_id == card_id
                and c.owner == "me"
                and c.location == "Hand"
                for c in cards
            )
            print(f"{label}: {'OK' if present else 'MISSING'}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
