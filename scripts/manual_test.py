"""Interactive terminal harness for manually testing Fairy Tail combo actions.

Run from the repository root in the ygo-env Python environment:
    PYTHONPATH="$HOME/ygo-env/ygoenv:$HOME/ygo-env" \
        python -m scripts.manual_test --seed 42

Every engine action is exposed, including resolver prompts such as card,
target, option, chain, and zone selections. The script does not auto-resolve
those prompts: each selection is a separate manual decision and reward step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

from ygoenv import GameMode, YGOEnv
from ygoenv.decoding import decode_all_batch

from ygo_ai.combo_rewards import FairyTailComboTracker
from ygo_ai.rewards import transition_reward


CARD_NAMES_PATH = Path(__file__).with_name("script_name_helper.json")
with CARD_NAMES_PATH.open(encoding="utf-8") as _names_file:
    CARD_NAMES = json.load(_names_file)


def _card_name(card_id: Any) -> str:
    if card_id is None:
        return "-"
    card_id = str(card_id)
    return CARD_NAMES.get(card_id, f"Unknown card ({card_id})")


DEFAULT_OPENING_HAND = [
    "96228804",  # Regulus
    "86937530",  # Fairy Tail - Luna
    "25311006",  # Triple Tactics Talent
    "24224830",  # Called by the Grave
    "94145021",  # Droll & Lock Bird
]


def _plain(value: Any) -> dict[str, Any]:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return value
    return {"value": str(value)}


def _decoded(env):
    cards, actions, history = decode_all_batch(env._obs, False)[0]
    return list(cards), list(actions), list(history)


def _card_label(card: Any) -> str:
    data = _plain(card)
    card_id = data.get("card_id")
    name = data.get("name") or data.get("card_name") or _card_name(card_id)
    owner = data.get("owner", "?")
    location = data.get("location", data.get("loc", "?"))
    position = data.get("position", "")
    prefix = f"{name} " if name else ""
    suffix = f" [{position}]" if position not in ("", None, 0) else ""
    return f"{prefix}owner={owner} location={location}{suffix}"


def _action_label(index: int, action: Any) -> str:
    data = _plain(action)
    return (
        f"{index:>3}. {data.get('msg_name', '?'):<22} "
        f"{str(data.get('act_name', '?')):<12} "
        f"card={_card_name(data.get('card_id')):<42} "
        f"effect={str(data.get('effect_id', '-')):<4} "
        f"place={str(data.get('place', '-')):<4} "
        f"finish={data.get('finish', '-')}"
    )


def _print_state(env, turn: int, decision: int) -> list[Any]:
    cards, actions, _ = _decoded(env)
    print("\n" + "=" * 92)
    print(f"TURN/DECISION: turn={turn}  decision={decision}")
    print("-" * 92)

    groups: dict[str, list[Any]] = {
        "Hand": [],
        "Monster zones": [],
        "Spell/Trap zones": [],
        "Graveyard": [],
        "Banished / other": [],
    }
    #for card in cards:
    #    data = _plain(card)
    #    location = str(data.get("location", data.get("loc", ""))).lower()
    #    if "hand" in location:
    #        groups["Hand"].append(card)
    #    elif "grave" in location:
    #        groups["Graveyard"].append(card)
    #    elif "monster" in location or "mzone" in location:
    #        groups["Monster zones"].append(card)
    #    elif "spell" in location or "szone" in location or "trap" in location:
    #        groups["Spell/Trap zones"].append(card)
    #    else:
    #        groups["Banished / other"].append(card)

#    for heading, group in groups.items():
#        print(f"\n{heading}:")
#        if not group:
#            print("  (empty / not visible)")
#        else:
#            for card in group:
#                print("  - " + _card_label(card))

    print("\nLegal actions:")
    if not actions:
        print("  (none)")
    else:
        for i, action in enumerate(actions, start=1):
            print(_action_label(i, action))
    return actions


def _reward_components(infos: Any) -> tuple[float, dict[str, int]]:
    info = infos[0] if infos else {}
    reward, events = transition_reward(
        battle_events=info.get("battle_events"),
        battle_event_count=info.get("battle_event_count"),
    )
    return reward, events


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Manually play a Fairy Tail / Magistus duel and inspect rewards."
    )
    parser.add_argument("--deck", default="magistus fairy tail")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--opening-hand",
        default=",".join(DEFAULT_OPENING_HAND),
        help="Comma-separated card IDs. Pass an empty string to use a random hand.",
    )
    parser.add_argument(
        "--max-decisions",
        type=int,
        default=500,
        help="Safety limit for manual decisions.",
    )
    args = parser.parse_args()

    opening_hand = (
        [card.strip() for card in args.opening_hand.split(",") if card.strip()]
        if args.opening_hand.strip()
        else None
    )

    env = YGOEnv(
        mode=GameMode.BOARD_SETUP,
        deck=args.deck,
        num_envs=1,
        seed_mode="full_det",
        base_seed=args.seed,
        opening_hand=opening_hand,
        reward_mode="duel",
        episode_done_mode="turn",
        oppo_info=True,
    )
    tracker = FairyTailComboTracker()
    cumulative = {"environment": 0.0, "combo": 0.0, "attack": 0.0}
    decision = 0
    turn = 1

    print("Manual Fairy Tail testing")
    print("Enter an action number to execute it; 'q' quits; 'r' redraws the state.")
    print("Resolver selections are deliberately manual and count as separate actions.")

    try:
        while decision < args.max_decisions:
            actions = _print_state(env, turn, decision)
            if not actions:
                print("\nNo legal actions available. Stopping.")
                break

            try:
                raw = input("\nSelect action number [q/r]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if raw in {"q", "quit", "exit"}:
                break
            if raw in {"r", "refresh", ""}:
                continue
            try:
                selected_number = int(raw)
            except ValueError:
                print("Please enter a listed number, 'r', or 'q'.")
                continue
            if not 1 <= selected_number <= len(actions):
                print(f"Invalid action. Choose 1 through {len(actions)}.")
                continue

            selected_index = selected_number - 1
            selected = actions[selected_index]
            combo_reward = tracker.score(actions, selected_index)

            observation, env_rewards, terminated, truncated, infos = env.step(
                np.asarray([selected_index], dtype=np.int32)
            )
            attack_reward, attack_events = _reward_components(infos)
            environment_reward = float(np.asarray(env_rewards).reshape(-1)[0])
            cumulative["environment"] += environment_reward
            cumulative["combo"] += combo_reward
            cumulative["attack"] += attack_reward
            decision += 1

            print("\n" + "-" * 92)
            print("EXECUTED: " + _action_label(selected_number, selected))
            print(
                "REWARD: "
                f"environment={environment_reward:+.3f} | "
                f"combo={combo_reward:+.3f} | "
                f"attack-shaping={attack_reward:+.3f} | "
                f"manual total={environment_reward + combo_reward + attack_reward:+.3f}"
            )
            print(
                f"COMBO: step {tracker.next_step}/{len(tracker.progress_vector()) - 1}, "
                f"completed={tracker.steps_completed}, wrong idle actions={tracker.wrong_actions}, "
                f"broken attempts={tracker.broken_attempts}"
            )
            if attack_reward or any(attack_events.values()):
                print(f"ATTACK EVENTS: {attack_events}")
            print(
                "CUMULATIVE: "
                f"environment={cumulative['environment']:+.3f}, "
                f"combo={cumulative['combo']:+.3f}, "
                f"attack-shaping={cumulative['attack']:+.3f}"
            )

            if bool(np.asarray(terminated).reshape(-1)[0]) or bool(
                np.asarray(truncated).reshape(-1)[0]
            ):
                print("\nDuel/episode ended.")
                print(f"Terminal info: {infos[0] if infos else {}}")
                break

            # Turn is informational; the decoded global observation remains
            # authoritative. Incrementing here gives a useful decision counter
            # even if this environment mode does not expose a turn field.
            if getattr(selected, "msg_name", "") == "SELECT_IDLECMD":
                turn += 1

    finally:
        env.close()

    print("\nSession summary")
    print(f"Decisions: {decision}")
    print(f"Environment reward: {cumulative['environment']:+.3f}")
    print(f"Combo reward:       {cumulative['combo']:+.3f}")
    print(f"Attack shaping:     {cumulative['attack']:+.3f}")
    print(
        f"Combo progress: {tracker.steps_completed}/{len(tracker.progress_vector()) - 1}; "
        f"wrong idle actions: {tracker.wrong_actions}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
