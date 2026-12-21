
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
from ygo_ai.combos import FAIRY_TAIL_SPEC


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

# Card IDs
REGULUS = "96228804"
LUNA = "86937530"
TALENT = "25311006"
CALLED_BY = "24224830"
DROLL = "94145021"

EMPIRE = "34041788"
VERRE = "22623509"
LACRIMA = "73664385"

ARTEMIS = "34755994"
ENDYMION = "20714553"
SPENTA = "42544773"
CROWLEY = "875572"

ZOROA_VERETHRAGNA = "37260677"
GENNI = "64756282"
ZOROA_FLAME = "36099130"

CHOROZO = "66532962"
SAVAGE = "27548199"
WICCAT = "27632520"

MATCHGIRU = "19144622"
TAILS = "82119326"
BALL = "56725612"
SNOW = "55623480"
TELLER = "4026187"
ALCHEMIC = "65301952"

SUPER_POLY = "48130397"


# ---------------------------------------------------------------------------
# Combo plan
#
# These are the explicit actions taken from SELECT_IDLECMD.
# Trigger effects and their target selections are handled by the resolver.
#
# "prefer" is the card-selection priority for prompts caused by that action.
# "activate" is the chain/effect activation priority during its resolution.
# ---------------------------------------------------------------------------

COMBO = [
    {
        "step": 1,
        "description": "Activate Regulus in hand",
        "act": "Activate",
        "card": REGULUS,
        "effect_id": 2,
        "prefer": [LUNA],
        "activate": [REGULUS],
    },
    {
        "step": 3,
        "description": "Activate Empire of Endymion",
        "act": "Activate",
        "card": EMPIRE,
        "prefer": [VERRE],
        "activate": [VERRE],
    },
    {
        "step": 4,
        "description": "Activate Verre to Special Summon itself",
        "act": "Activate",
        "card": VERRE,
        "prefer": [LACRIMA],
        "activate": [VERRE],
    },
    {
        "step": 6,
        "description": "Link Summon Artemis",
        "act": "SpSummon",
        "card": ARTEMIS,
        "prefer": [REGULUS],
    },
    {
        "step": 7,
        "description": "Link Summon Endymion",
        "act": "SpSummon",
        "card": ENDYMION,
        "prefer": [VERRE, ARTEMIS],
        "activate": [ENDYMION],
    },
    {
        "step": 9,
        "description": "Activate Artemis",
        "act": "Activate",
        "card": ARTEMIS,
        "prefer": [SPENTA],
    },
    {
        "step": 10,
        "description": "Activate Spenta",
        "act": "Activate",
        "card": SPENTA,
        # SELECT_CARD: Crowley for Spenta, then Zoroa as the Fusion Monster.
        "prefer": [CROWLEY, ZOROA_VERETHRAGNA],
        # SELECT_UNSELECT_CARD: Fusion Materials, tracked independently.
        "prefer_unselect": [CROWLEY, ENDYMION],
        "activate": [CROWLEY],
    },
    {
        "step": 14,
        "description": "Activate Verre Magic - Lacrima of Light",
        "act": "Activate",
        "card": LACRIMA,
        "prefer": [GENNI],
    },
    {
        "step": 15,
        "description": "Activate Genni",
        "act": "Activate",
        "card": GENNI,
        "prefer": [LACRIMA, ZOROA_FLAME],
        "option_index": 1,
        "activate": [ZOROA_FLAME],
    },
    {
        "step": 16,
        "description": "Activate Zoroa, the Magistus of Flame",
        "act": "Activate",
        "card": ZOROA_FLAME,
        "prefer": [ZOROA_FLAME, ARTEMIS, REGULUS],
        "activate": [ZOROA_FLAME],
    },
    {
        "step": 18,
        "description": "Activate Spenta again",
        "act": "Activate",
        "card": SPENTA,
        "prefer": [REGULUS, ENDYMION],
    },
    {
        "step": 19,
        "description": "Synchro Summon first Magistus Chorozo",
        "act": "SpSummon",
        "card": CHOROZO,
        "prefer": [ENDYMION, ARTEMIS],
    },
    {
        "step": 20,
        "description": "Synchro Summon Borreload Savage Dragon",
        "act": "SpSummon",
        "card": SAVAGE,
        "prefer": [ZOROA_FLAME, REGULUS, ENDYMION],
        "activate": [SAVAGE],
    },
    {
        "step": 13,
        "description": "Activate Zoroa, the Magistus Verethragna",
        "act": "Activate",
        "card": ZOROA_VERETHRAGNA,
        "prefer": [ARTEMIS],
    },
    {
        "step": 22,
        "description": "Synchro Summon second Magistus Chorozo",
        "act": "SpSummon",
        "card": CHOROZO,
        "prefer": [ENDYMION, ARTEMIS],
    },
    {
        "step": 23,
        "description": "Xyz Summon Wiccat",
        "act": "SpSummon",
        "card": WICCAT,
        "prefer": [CHOROZO, CHOROZO],
    },
    {
        "step": 24,
        "description": "Activate Wiccat",
        "act": "Activate",
        "card": WICCAT,
        "prefer": [CHOROZO, CHOROZO, MATCHGIRU, TAILS],
    },
    {
        "step": 25,
        "description": "Activate Matchgiru",
        "act": "Activate",
        "card": MATCHGIRU,
        "prefer": [BALL],
        "activate": [MATCHGIRU],
    },
    {
        "step": 27,
        "description": "Activate Fairy Tail Ball",
        "act": "Activate",
        "card": BALL,
        "prefer": [LUNA],
        "activate": [BALL],
    },
    {
        "step": 29,
        "description": "Activate Tails of the Fairy Tails",
        "act": "Activate",
        "card": TAILS,
        "prefer": [WICCAT, LUNA, LUNA],
        "activate": [TAILS, LUNA],
    },
    {
        "step": 32,
        "description": "Normal Summon Luna",
        "act": "Summon",
        "card": LUNA,
        "prefer": [SNOW],
        "activate": [LUNA],
    },
    {
        "step": 34,
        "description": "Activate Tails to Fusion Summon Teller of the Fairy Tails",
        "act": "Activate",
        "card": TAILS,
        "prefer": [WICCAT, SNOW],
    },
    {
        "step": 35,
        "description": "Xyz Summon Alchemic Magician",
        "act": "SpSummon",
        "card": ALCHEMIC,
        "prefer": [LUNA, LUNA, MATCHGIRU],
    }
]


# ---------------------------------------------------------------------------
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
    step_number=None,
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
    step20_place_prompts = 0

    for prompt_number in range(max_prompts):
        actions = get_actions(env)
        messages = {a.msg_name for a in actions}

        if "SELECT_IDLECMD" in messages:
            return total_reward

        if not actions:
            raise RuntimeError("No legal actions were returned.")

        # Zone or battle-position choice.
        if "SELECT_PLACE" in messages or "SELECT_POSITION" in messages:
            if "SELECT_PLACE" in messages and step_number == 20:
                step20_place_prompts += 1

                if step20_place_prompts == 1:
                    # The first SELECT_PLACE in Step 20 is Savage Dragon's
                    # summon location. Place 6 is the Extra Monster Zone used
                    # by Endymion's Link Summon in the recorded run.
                    idx = next(
                        (
                            i
                            for i, action in enumerate(actions)
                            if action.place == 6
                        ),
                        None,
                    )
                    if idx is None:
                        raise RuntimeError(
                            "Could not find the Extra Monster Zone placement "
                            "for Savage Dragon (expected place=6).\n"
                            f"Actions:\n{format_actions(env)}"
                        )
                else:
                    # Later SELECT_PLACE prompts in Step 20 belong to Savage
                    # Dragon's equip effect, so keep the normal default choice.
                    idx = 0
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
        step_number=step["step"],
        log=log,
        step_description=description,
        recorder=recorder,
        combo_index=combo_index,
        seed=seed,
    )

    print(f"      Reward from this step: {reward:+.3f}")
    return reward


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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--output", default="magistus_combo_attempt.json")
    parser.add_argument(
        "--stop-after",
        type=int,
        default=37,
        help="Stop after this combo step (useful for debugging).",
    )
    parser.add_argument(
        "--opening-hand",
        nargs="+",
        default=OPENING_HAND,
        help="Cards forced into the opening hand (card names or IDs).",
    )
    parser.add_argument(
        "--record-demonstrations",
        help="Optional .npz path for supervised policy examples.",
    )
    args = parser.parse_args()

    if args.num_seeds <= 0:
        parser.error("--num-seeds must be positive")

    if len(COMBO) != len(FAIRY_TAIL_SPEC.steps):
        raise RuntimeError("Scripted combo plan and FAIRY_TAIL_SPEC have different lengths")
    for index, (plan_step, policy_step) in enumerate(zip(COMBO, FAIRY_TAIL_SPEC.steps)):
        for key in ("act", "card", "effect_id"):
            if plan_step.get(key) != policy_step.get(key):
                raise RuntimeError(
                    f"Scripted combo and policy spec disagree at step {index}, field {key!r}"
                )

    recorder = (
        DemonstrationRecorder(
            FAIRY_TAIL_SPEC.name,
            FAIRY_TAIL_SPEC.progress_size,
        )
        if args.record_demonstrations
        else None
    )
    successful_runs = 0

    for run_index in range(args.num_seeds):
        seed = args.seed + run_index
        env = YGOEnv(
            mode=GameMode.BOARD_SETUP,
            deck=args.deck,
            num_envs=1,
            seed_mode="full_det",
            base_seed=seed,
            opening_hand=args.opening_hand,
            reward_mode="duel",
            episode_done_mode="turn",
            oppo_info=True,
        )

        log = []
        total_reward = 0.0
        completed_steps = []
        run_output = Path(args.output)
        if args.num_seeds > 1:
            run_output = run_output.with_name(
                f"{run_output.stem}_{seed}{run_output.suffix}"
            )

        try:
            print(f"\n{'=' * 70}\nSCRIPTED COMBO DEMONSTRATION seed={seed}\n{'=' * 70}")
            print("Initial state:")
            print(format_actions(env))

            for combo_index, step in enumerate(COMBO):
                if step["step"] > args.stop_after:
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

            expected_count = sum(step["step"] <= args.stop_after for step in COMBO)
            result = {
                "combo": "fairy_tail",
                "deck": args.deck,
                "seed": seed,
                "opening_hand": args.opening_hand,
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

            successful_runs += 1
            print(f"\nCompleted {len(completed_steps)}/{len(COMBO)} combo actions.")
            print(f"Run log: {run_output.resolve()}")

        except Exception as exc:
            failure_result = {
                "combo": "fairy_tail",
                "deck": args.deck,
                "seed": seed,
                "opening_hand": args.opening_hand,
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
            raise
        finally:
            env.close()

    if recorder is not None:
        dataset_path = recorder.save(
            args.record_demonstrations,
            metadata={
                "combo_spec": FAIRY_TAIL_SPEC.to_dict(),
                "deck": args.deck,
                "opening_hand": args.opening_hand,
                "seeds": [args.seed + i for i in range(args.num_seeds)],
                "successful_runs": successful_runs,
            },
        )
        print(
            f"\nSaved {len(recorder.rows)} supervised examples from "
            f"{successful_runs} runs to {dataset_path.resolve()}"
        )




if __name__ == "__main__":
    main()
