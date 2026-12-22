
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ygoenv import GameMode, YGOEnv
from ygoenv.decoding import decode_all_batch
from ygo_ai.behavior_cloning import DemonstrationRecorder
from ygo_ai.combos import ComboSpec


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DECK = "magistus fairy tail"

# Opening hand:
# Regulus, Luna, Triple Tactics Talent, Called by the Grave, Droll
OPENING_HAND = [
    "96228804",  # Regulus, the Prince of Endymion
    "86937530",  # Fairy Tail - Luna
    "25311006",  # Triple Tactics Talent
    "24224830",  # Called by the Grave
    "94145021",  # Droll & Lock Bird
]

# The selected ComboSpec is loaded in main(); this global is populated before execution.
COMBO = []


# Environment helpers
# ---------------------------------------------------------------------------

def decoded(env):
    return decode_all_batch(env._obs, False)[0]


def get_actions(env):
    return list(decoded(env)[1])


def get_cards(env):
    return list(env.decoded_cards[0])


def format_actions(env):
    lines = []
    for i, a in enumerate(get_actions(env)):
        lines.append(
            f"{i:>3}: {a.msg_name:<20} "
            f"act={a.act_name!s:<12} "
            f"card={a.card_id!s:<12} "
            f"eff={a.effect_id:<3} "
            f"phase={a.phase_id:<3} "
            f"place={a.place:<4} "
            f"finish={a.finish}"
        )
    return "\n".join(lines)


def current_messages(env):
    return {a.msg_name for a in get_actions(env)}


def find_action(
    env,
    *,
    msg=None,
    act=None,
    card=None,
    effect_id=None,
    phase_id=None,
    finish=None,
):
    for i, a in enumerate(get_actions(env)):
        if msg is not None and a.msg_name != msg:
            continue
        if act is not None and a.act_name != act:
            continue
        if card is not None and str(a.card_id) != str(card):
            continue
        if effect_id is not None and a.effect_id != effect_id:
            continue
        if phase_id is not None and a.phase_id != phase_id:
            continue
        if finish is not None and a.finish != finish:
            continue
        return i
    return None


def take_action(
    env, index, log, description, *, recorder=None, combo_index=0, seed=0
):
    actions = get_actions(env)
    if not 0 <= index < len(actions):
        raise RuntimeError(f"Invalid action index {index}")

    action = actions[index]
    if recorder is not None:
        recorder.record(
            env._obs,
            action_index=index,
            step_index=combo_index,
            seed=seed,
        )

    log.append({
        "description": description,
        "action": asdict(action) if is_dataclass(action) else str(action),
    })

    _, rewards, terminated, truncated, infos = env.step(
        np.array([index], dtype=np.int32)
    )

    print(
        f"      -> {action.msg_name} / {action.act_name} "
        f"card={action.card_id} effect={action.effect_id}"
    )

    if bool(terminated[0]) or bool(truncated[0]):
        raise RuntimeError(
            f"Environment ended unexpectedly after: {description}\n"
            f"terminated={terminated}, truncated={truncated}, infos={infos}"
        )

    return float(rewards[0])


def choose_preferred(env, preferred, *, finish=None):
    actions = get_actions(env)

    for wanted in preferred:
        for i, action in enumerate(actions):
            if str(action.card_id) != str(wanted):
                continue
            if finish is not None and action.finish != finish:
                continue
            return i

    return None


# ---------------------------------------------------------------------------
# Prompt resolver
# ---------------------------------------------------------------------------

def resolve_prompts(
    env,
    *,
    prefer=(),
    prefer_unselect=None,
    activate=(),
    option_index=0,
    max_prompts=60,
    place_choices=(),
    log,
    step_description,
    recorder=None,
    combo_index=0,
    seed=0,
):
    """
    Resolve prompts until SELECT_IDLECMD is reached.

    Card selection uses the step's preferred card IDs.
    Chain/effect prompts use the step's activation priority.
    """

    preferred = list(prefer)
    remaining_cards = Counter(preferred)

    if prefer_unselect is None:
        # Preserve the original shared preference counter for existing steps.
        preferred_unselect = list(preferred)
        remaining_unselect = remaining_cards
    else:
        # Some effects need independent preferences for their different
        # prompt types, e.g. Spenta selects Crowley, then Crowley's effect
        # selects Zoroa, then Crowley + Endymion as Fusion Materials.
        preferred_unselect = list(prefer_unselect)
        remaining_unselect = Counter(preferred_unselect)
    total_reward = 0.0
    place_choice_index = 0

    for prompt_number in range(max_prompts):
        actions = get_actions(env)
        messages = {a.msg_name for a in actions}

        if "SELECT_IDLECMD" in messages:
            return total_reward

        if not actions:
            raise RuntimeError("No legal actions were returned.")

        # Zone or battle-position choice.
        if "SELECT_PLACE" in messages or "SELECT_POSITION" in messages:
            if "SELECT_PLACE" in messages and place_choice_index < len(place_choices):
                wanted_place = int(place_choices[place_choice_index])
                idx = next(
                    (
                        i
                        for i, action in enumerate(actions)
                        if action.place == wanted_place
                    ),
                    None,
                )
                if idx is None:
                    raise RuntimeError(
                        f"Requested SELECT_PLACE value {wanted_place} is unavailable.\n"
                        f"Actions:\n{format_actions(env)}"
                    )
                place_choice_index += 1
            else:
                idx = 0

        # Optional chain/effect activation.
        elif (
            "SELECT_CHAIN" in messages
            or "SELECT_EFFECTYN" in messages
            or "SELECT_YESNO" in messages
        ):
            idx = None

            # Activate the first desired effect currently available.
            for card_id in activate:
                idx = find_action(
                    env,
                    act="Activate",
                    card=card_id,
                )
                if idx is not None:
                    break

            # Some prompts expose explicit Yes/No actions.
            if idx is None:
                for i, action in enumerate(actions):
                    if action.act_name in ("Yes", "yes"):
                        idx = i
                        break

            # If none of our desired effects is available, decline.
            if idx is None:
                idx = find_action(env, act="Cancel")

            if idx is None:
                for i, action in enumerate(actions):
                    if action.act_name in ("No", "no"):
                        idx = i
                        break

            if idx is None:
                raise RuntimeError(
                    "Could not safely resolve an effect/chain prompt."
                )

        # Choose a card or tribute.
        elif "SELECT_CARD" in messages or "SELECT_TRIBUTE" in messages:
            idx = None

            for wanted in preferred:
                if remaining_cards[wanted] <= 0:
                    continue

                idx = choose_preferred(env, [wanted])
                if idx is not None:
                    remaining_cards[wanted] -= 1
                    break

            # If the desired card isn't offered, stop rather than silently
            # selecting a potentially incorrect target/material.
            if idx is None:
                raise RuntimeError(
                    "None of the preferred cards are available for this "
                    "selection.\n"
                    f"Preferred: {preferred}\n"
                    f"Actions:\n{format_actions(env)}"
                )

        # Multi-card selection. Select the requested materials, then finish.
        elif "SELECT_UNSELECT_CARD" in messages:
            idx = None

            for wanted in preferred_unselect:
                if remaining_unselect[wanted] <= 0:
                    continue

                idx = choose_preferred(env, [wanted], finish=False)
                if idx is not None:
                    remaining_unselect[wanted] -= 1
                    break

            if idx is None:
                idx = find_action(
                    env,
                    msg="SELECT_UNSELECT_CARD",
                    finish=True,
                )

            if idx is None:
                raise RuntimeError(
                    "Could not finish multi-card selection.\n"
                    f"Preferred materials: {preferred_unselect}\n"
                    f"Actions:\n{format_actions(env)}"
                )

        # Option selection. Defaults to option 0, but logs the options.
        elif "SELECT_OPTION" in messages:
            if not 0 <= option_index < len(actions):
                raise RuntimeError(
                    f"Option index {option_index} is out of range."
                )
            idx = option_index
            print(
                "      OPTION PROMPT:",
                [
                    {
                        "index": i,
                        "card": a.card_id,
                        "number": a.number,
                        "act": a.act_name,
                    }
                    for i, a in enumerate(actions)
                ],
            )

        else:
            raise RuntimeError(
                f"Unhandled prompt: {messages}\n{format_actions(env)}"
            )

        total_reward += take_action(
            env,
            idx,
            log,
            f"{step_description} [prompt {prompt_number + 1}]",
            recorder=recorder,
            combo_index=combo_index,
            seed=seed,
        )

    raise RuntimeError(
        f"Exceeded {max_prompts} prompts without returning to idle.\n"
        f"{format_actions(env)}"
    )


# ---------------------------------------------------------------------------
# Combo execution
# ---------------------------------------------------------------------------

def execute_step(env, step, log, *, recorder=None, combo_index=0, seed=0):
    description = f"Step {step['step']}: {step['description']}"
    print(f"\n[{description}]")

    if "phase_id" in step:
        idx = find_action(
            env,
            msg="SELECT_IDLECMD",
            phase_id=step["phase_id"],
        )
    else:
        idx = find_action(
            env,
            msg="SELECT_IDLECMD",
            act=step["act"],
            card=step["card"],
            effect_id=step.get("effect_id"),
        )

    if idx is None:
        raise RuntimeError(
            f"Requested action is not currently legal:\n{description}\n\n"
            f"Current legal actions:\n{format_actions(env)}"
        )

    reward = take_action(
        env,
        idx,
        log,
        description,
        recorder=recorder,
        combo_index=combo_index,
        seed=seed,
    )

    reward += resolve_prompts(
        env,
        prefer=step.get("prefer", ()),
        prefer_unselect=step.get("prefer_unselect"),
        activate=step.get("activate", ()),
        option_index=step.get("option_index", 0),
        place_choices=step.get("place_choices", ()),
        log=log,
        step_description=description,
        recorder=recorder,
        combo_index=combo_index + 1,
        seed=seed,
    )

    print(f"      Reward from this step: {reward:+.3f}")
    return reward


def print_endboard(env):
    """Print the cards currently on the field after the scripted combo."""
    cards = [
        card for card in get_cards(env)
        if card.location in ("Main Monster Zone", "Spell & Trap Zone")
    ]

    print("\\n" + "=" * 70)
    print("FINAL ENDBOARD")
    print("=" * 70)

    for owner, label in (("me", "YOUR FIELD"), ("oppo", "OPPONENT FIELD")):
        field_cards = [card for card in cards if card.owner == owner]
        print(f"\\n{label} ({len(field_cards)} cards)")
        if not field_cards:
            print("  (empty)")
            continue

        field_cards.sort(
            key=lambda card: (
                card.location or "",
                card.seq if card.seq is not None else -1,
                card.overlay,
            )
        )
        for card in field_cards:
            zone = card.location or "Unknown zone"
            sequence = f" #{card.seq}" if card.seq is not None else ""
            flags = []
            if card.overlay:
                flags.append("overlay")
            if card.negated:
                flags.append("negated")
            flag_text = f" [{', '.join(flags)}]" if flags else ""
            stats = f"ATK {card.atk_raw} / DEF {card.def_raw}"
            position = card.position or "unknown position"
            print(
                f"  {zone}{sequence}: card {card.card_id} — "
                f"{position}, {stats}{flag_text}"
            )

    print("=" * 70)


def snapshot(env):
    cards, actions, history = decoded(env)

    def convert(value):
        return asdict(value) if is_dataclass(value) else str(value)

    return {
        "timestamp": datetime.now().isoformat(),
        "cards": [convert(c) for c in cards],
        "actions": [convert(a) for a in actions],
        "history": [convert(h) for h in history],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deck", default=DECK)
    parser.add_argument(
        "--combo-spec",
        default="combos/fairy_tail.json",
        help="JSON combo plan, including action milestones and prompt resolver preferences.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument(
        "--num-successful-runs",
        type=int,
        default=None,
        help="Keep trying until this many complete scripted demonstrations succeed.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum attempts when --num-successful-runs is set (default: 5x target).",
    )
    parser.add_argument("--output", default="magistus_combo_attempt.json")
    parser.add_argument(
        "--stop-after",
        type=int,
        default=37,
        help="Stop after this many combo actions (useful for debugging).",
    )
    parser.add_argument(
        "--opening-hand",
        nargs="+",
        default=None,
        help="Cards pinned into the opening five; remaining slots are filled randomly (card names or IDs).",
    )
    parser.add_argument(
        "--opening-hands-file",
        help="JSON list of pinned-card lists; unpinned opening slots are filled randomly.",
    )
    parser.add_argument(
        "--record-demonstrations",
        help="Optional .npz path for supervised policy examples.",
    )
    args = parser.parse_args()

    if args.num_seeds <= 0:
        parser.error("--num-seeds must be positive")
    if args.stop_after <= 0:
        parser.error("--stop-after must be positive")
    if args.num_successful_runs is not None:
        if args.num_successful_runs <= 0:
            parser.error("--num-successful-runs must be positive")
        max_attempts = (
            args.max_attempts
            if args.max_attempts is not None
            else args.num_successful_runs * 5
        )
        if max_attempts <= 0:
            parser.error("--max-attempts must be positive")
    else:
        if args.max_attempts is not None:
            parser.error("--max-attempts requires --num-successful-runs")
        max_attempts = args.num_seeds

    if args.opening_hands_file and args.opening_hand:
        parser.error("use either --opening-hand or --opening-hands-file, not both")
    if args.opening_hands_file:
        opening_hands = json.loads(Path(args.opening_hands_file).read_text(encoding="utf-8"))
        if not isinstance(opening_hands, list) or not opening_hands:
            parser.error("--opening-hands-file must contain a non-empty JSON list")
        if any(not isinstance(hand, list) or not hand or len(hand) > 5 for hand in opening_hands):
            parser.error("each opening hand must be a non-empty list of at most five cards")
    else:
        opening_hands = [args.opening_hand or OPENING_HAND]

    global COMBO
    combo_spec = ComboSpec.from_file(args.combo_spec)
    COMBO = [dict(step) for step in combo_spec.steps]
    for index, step in enumerate(COMBO):
        step.setdefault("step", index + 1)
        step.setdefault("description", f"{combo_spec.name} action {index + 1}")
    recorder = (
        DemonstrationRecorder(combo_spec.name, combo_spec.progress_size)
        if args.record_demonstrations
        else None
    )
    successful_runs = 0
    failed_runs = 0
    failed_seeds = []
    attempt_count = 0

    while attempt_count < max_attempts and (
        args.num_successful_runs is None
        or successful_runs < args.num_successful_runs
    ):
        run_index = attempt_count
        attempt_count += 1
        seed = args.seed + run_index
        opening_hand = opening_hands[run_index % len(opening_hands)]
        env = YGOEnv(
            mode=GameMode.BOARD_SETUP,
            deck=args.deck,
            num_envs=1,
            seed_mode="full_det",
            base_seed=seed,
            opening_hand=opening_hand,
            reward_mode="duel",
            episode_done_mode="turn",
            oppo_info=True,
        )

        actual_opening_hand = [
            str(card.card_id)
            for card in get_cards(env)
            if card.owner == "me" and card.location == "Hand"
        ]
        log = []
        total_reward = 0.0
        completed_steps = []
        run_output = Path(args.output)
        if max_attempts > 1:
            run_output = run_output.with_name(
                f"{run_output.stem}_{seed}{run_output.suffix}"
            )

        recorded_rows_before_run = len(recorder.rows) if recorder is not None else 0
        try:
            print(
                f"\n{'=' * 70}\n"
                f"SCRIPTED COMBO DEMONSTRATION seed={seed} "
                f"(attempt {attempt_count}/{max_attempts})\n{'=' * 70}"
            )
            print(f"Pinned opening cards: {opening_hand}")
            print(f"Actual opening hand: {actual_opening_hand}")
            print("Initial state:")
            print(format_actions(env))

            for combo_index, step in enumerate(COMBO):
                if combo_index >= args.stop_after:
                    break
                total_reward += execute_step(
                    env,
                    step,
                    log,
                    recorder=recorder,
                    combo_index=combo_index,
                    seed=seed,
                )
                completed_steps.append(step["step"])

            expected_count = min(args.stop_after, len(COMBO))
            result = {
                "combo": combo_spec.name,
                "deck": args.deck,
                "seed": seed,
                "opening_hand": opening_hand,
                "actual_opening_hand": actual_opening_hand,
                "completed_steps": completed_steps,
                "total_reward": total_reward,
                "success": len(completed_steps) == expected_count,
                "log": log,
                "final_state": snapshot(env),
            }
            run_output.parent.mkdir(parents=True, exist_ok=True)
            run_output.write_text(json.dumps(result, indent=2), encoding="utf-8")

            if not result["success"]:
                raise RuntimeError("Script stopped before completing the requested combo prefix.")

            print_endboard(env)
            successful_runs += 1
            print(f"\nCompleted {len(completed_steps)}/{len(COMBO)} combo actions.")
            print(
                f"Successful demonstrations: {successful_runs}/"
                f"{args.num_successful_runs or args.num_seeds}"
            )
            print(f"Run log: {run_output.resolve()}")

        except Exception as exc:
            failure_result = {
                "combo": combo_spec.name,
                "deck": args.deck,
                "seed": seed,
                "opening_hand": opening_hand,
                "actual_opening_hand": actual_opening_hand,
                "completed_steps": completed_steps,
                "total_reward": total_reward,
                "success": False,
                "error": repr(exc),
                "log": log,
                "failure_state": snapshot(env),
            }
            run_output.parent.mkdir(parents=True, exist_ok=True)
            run_output.write_text(json.dumps(failure_result, indent=2), encoding="utf-8")
            print("\nSCRIPTED COMBO FAILED")
            print(exc)
            failed_runs += 1
            failed_seeds.append(seed)
            if recorder is not None:
                # A failed hand must not contribute a partial trajectory.
                del recorder.rows[recorded_rows_before_run:]
            if args.num_successful_runs is None:
                raise
            print("Skipping this hand and trying the next seeded opening hand.")
        finally:
            env.close()

    if recorder is not None and recorder.rows:
        dataset_path = recorder.save(
            args.record_demonstrations,
            metadata={
                "combo_spec": combo_spec.to_dict(),
                "deck": args.deck,
                "opening_hand_constraints": opening_hands,
                "attempts": attempt_count,
                "successful_runs": successful_runs,
                "failed_runs": failed_runs,
                "failed_seeds": failed_seeds,
            },
        )
        print(
            f"\nSaved {len(recorder.rows)} supervised examples from "
            f"{successful_runs} successful runs "
            f"({failed_runs} failed attempts) to {dataset_path.resolve()}"
        )
    elif recorder is not None:
        print("\nNo complete demonstrations succeeded; no dataset was written.")

    if (
        args.num_successful_runs is not None
        and successful_runs < args.num_successful_runs
    ):
        raise SystemExit(
            f"Only collected {successful_runs}/{args.num_successful_runs} "
            f"successful demonstrations in {attempt_count} attempts. "
            f"Increase --max-attempts and rerun."
        )




if __name__ == "__main__":
    main()
