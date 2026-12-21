"""Compare combo-progress-conditioned policy probabilities on a replayed duel state.

Replays a deterministic evaluation game until the combo tracker expects a
specific milestone, then evaluates the same observation twice:
  1. with the real combo progress vector;
  2. with combo progress forced to step 0.

No actions are sampled at the target decision, and no checkpoint is modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .combo_rewards import FAIRY_TAIL_COMBO, FairyTailComboTracker
from .policy import ActionScoringPolicy, PolicyObservation


DEFAULT_CARD_NAMES = Path(__file__).resolve().parent.parent / "scripts" / "script_name_helper.json"


def load_card_names(path: Path) -> dict[str, str]:
    if not path.exists():
        print(f"Warning: card-name mapping not found at {path}; showing IDs.")
        return {}
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {str(key): str(value) for key, value in raw.items() if isinstance(value, str)}


def action_description(action, names: dict[str, str]) -> str:
    msg_name = getattr(action, "msg_name", None)
    act_name = getattr(action, "act_name", None)
    card_id = getattr(action, "card_id", None)
    effect_id = getattr(action, "effect_id", None)

    action_name = act_name or msg_name or "Unknown"
    if card_id is None:
        description = str(action_name)
    else:
        card_id = str(card_id)
        card_name = names.get(card_id, f"Unknown card ({card_id})")
        description = f"{action_name}: {card_name} [id={card_id}]"

    if effect_id not in (None, -1):
        description += f" [effect={effect_id}]"
    return description


def has_target_actions(actions, target_step: int) -> bool:
    """Wait for the intended action and its known out-of-order competitor."""
    expected = FAIRY_TAIL_COMBO[target_step]
    expected_found = False
    competitor_found = False

    competitors = {
        2: ("42544773", "Activate"),  # Spenta competing with Verre
        3: ("20714553", "SpSummon"),  # Endymion competing with Artemis
    }
    competitor = competitors.get(target_step)

    for action in actions:
        if getattr(action, "msg_name", None) != "SELECT_IDLECMD":
            continue

        card_id = str(getattr(action, "card_id", None))
        act_name = getattr(action, "act_name", None)
        effect_id = getattr(action, "effect_id", None)

        if (
            card_id == str(expected["card"])
            and act_name == expected["act"]
            and (
                "effect_id" not in expected
                or int(effect_id if effect_id is not None else -1) == expected["effect_id"]
            )
        ):
            expected_found = True

        if competitor and card_id == competitor[0] and act_name == competitor[1]:
            competitor_found = True

    if competitor:
        return expected_found and competitor_found
    return expected_found

def print_comparison(model, state, device, actions, card_names, target_step: int):
    tensors = state.as_tensors(device)

    with torch.no_grad():
        actual_logits, actual_value = model(**tensors)
        actual_probs = torch.softmax(actual_logits[0], dim=-1).cpu().numpy()

        forced_results = {}
        for forced_step in (0, 4):
            forced_tensors = {
                key: value.clone()
                for key, value in tensors.items()
            }
            forced_tensors["combo_progress"].zero_()
            forced_tensors["combo_progress"][0, forced_step] = 1.0
            forced_logits, forced_value = model(**forced_tensors)
            forced_results[forced_step] = (
                torch.softmax(forced_logits[0], dim=-1).cpu().numpy(),
                float(forced_value.item()),
            )

    print("\n" + "=" * 92)
    print("COMBO POLICY DIAGNOSTIC")
    print("=" * 92)
    print(f"Tracker next_step: {target_step}")
    print(
        "Actual progress active index:",
        np.flatnonzero(state.combo_progress).tolist(),
    )
    print("Actual value estimate:", f"{float(actual_value.item()):.6f}")
    print("Step-0 value estimate:", f"{forced_results[0][1]:.6f}")
    print("Step-4 value estimate:", f"{forced_results[4][1]:.6f}")
    print()
    print(
        f"{'Slot':>4}  {'Actual':>10}  {'Step 0':>10}  {'Step 4':>10}  "
        f"{'Δ vs 0':>10}  {'Δ vs 4':>10}  Action"
    )
    print("-" * 125)

    rows = []
    step0_probs = forced_results[0][0]
    step4_probs = forced_results[4][0]
    for index, action in enumerate(actions):
        if index >= len(actual_probs):
            break
        rows.append((
            float(actual_probs[index]),
            index,
            float(step0_probs[index]),
            float(step4_probs[index]),
            action,
        ))

    rows.sort(reverse=True, key=lambda row: row[0])
    for actual, index, step0, step4, action in rows:
        print(
            f"{index + 1:>4}  {actual:>9.2%}  {step0:>9.2%}  {step4:>9.2%}  "
            f"{actual - step0:>+9.2%}  {actual - step4:>+9.2%}  "
            f"{action_description(action, card_names)}"
        )

    print("-" * 125)
    print("Probabilities are compared on the exact same observation and legal actions.")
    print("Only combo_progress is changed in the Step 0 and Step 4 comparisons.")
    print("No action was taken at this decision; the checkpoint was not changed.")
    print("=" * 92 + "\n")

def diagnose(
    checkpoint: Path,
    *,
    deck: str,
    opponent_deck: str,
    seed: int,
    ai_player: int,
    device_name: str,
    target_step: int,
    max_decisions: int,
    names_path: Path,
) -> int:
    from ygoenv import GameMode, OpponentMode, YGOEnv
    from ygoenv.decoding import decode_actions

    device = torch.device(device_name)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = ActionScoringPolicy(**payload.get("model_shapes", {})).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    # Reuse the exact custom opening hand saved with the training checkpoint.
    # This keeps the diagnostic replay aligned with the conditions the policy
    # was trained under, without duplicating hand IDs in this script.
    opening_hand = payload.get("opening_hand")

    card_names = load_card_names(names_path)
    env = YGOEnv(
        mode=GameMode.PLAY_VS_OPPONENT,
        deck=deck,
        num_envs=1,
        opponent_deck=opponent_deck,
        opponent_mode=OpponentMode.BOT,
        ai_player=ai_player,
        seed_mode="full_det",
        base_seed=seed,
        obs_format="raw",
        reward_mode="duel",
        episode_done_mode="duel",
        oppo_info=False,
        opening_hand=opening_hand,
    )

    print(f"Checkpoint deck metadata: {payload.get('deck')!r}")
    print(f"Checkpoint opponent metadata: {payload.get('opponent_deck')!r}")
    print(f"Checkpoint AI player metadata: {payload.get('ai_player')!r}")
    print(f"Replay settings: deck={deck!r}, opponent={opponent_deck!r}, ai_player={ai_player}")
    print(f"Opening hand from checkpoint: {opening_hand or 'none (random)'}")
    print(f"Replay mode: force combo steps 0-{target_step - 1}, then inspect the policy.")

    tracker = FairyTailComboTracker()
    observation = env.obs

    try:
        for decision in range(1, max_decisions + 1):
            state = PolicyObservation.from_raw(
                observation,
                combo_progress=tracker.progress_vector(),
            )

            if tracker.armed and tracker.next_step == target_step:
                actions = decode_actions(state.actions)
                if has_target_actions(actions, target_step):
                    print(f"Replayed seed {seed}; reached decision {decision}.")
                    print(f"Deck: {deck} | Opponent: {opponent_deck} | AI player: {ai_player}")
                    print_comparison(
                        model,
                        state,
                        device,
                        actions,
                        card_names,
                        target_step,
                    )
                    return 0

            decoded_actions = decode_actions(state.actions)

            # Teacher-force the combo prefix before the target decision. A
            # greedy replay can choose a bad action before the target and end
            # the duel, which tells us nothing about the target-step policy.
            forced_step = None
            forced_index = None
            if target_step > 0 and not tracker.armed:
                first = FAIRY_TAIL_COMBO[0]
                for index, candidate in enumerate(decoded_actions):
                    if (
                        getattr(candidate, "msg_name", None) == "SELECT_IDLECMD"
                        and getattr(candidate, "act_name", None) == first["act"]
                        and str(getattr(candidate, "card_id", None)) == first["card"]
                        and int(getattr(candidate, "effect_id", None) if getattr(candidate, "effect_id", None) is not None else -1) == first.get("effect_id", -1)
                    ):
                        forced_step, forced_index = 0, index
                        break
            elif tracker.next_step < target_step:
                expected = FAIRY_TAIL_COMBO[tracker.next_step]
                for index, candidate in enumerate(decoded_actions):
                    if (
                        getattr(candidate, "msg_name", None) == "SELECT_IDLECMD"
                        and getattr(candidate, "act_name", None) == expected["act"]
                        and str(getattr(candidate, "card_id", None)) == expected["card"]
                        and (
                            "effect_id" not in expected
                            or int(getattr(candidate, "effect_id", None) if getattr(candidate, "effect_id", None) is not None else -1) == expected["effect_id"]
                        )
                    ):
                        forced_step, forced_index = tracker.next_step, index
                        break

            if forced_index is not None:
                action_index = forced_index
            else:
                with torch.no_grad():
                    tensors = state.as_tensors(device)
                    logits, _ = model(**tensors)
                    action_index = int(logits.argmax(dim=-1).item())

            observation, _, terminated, truncated, infos = env.step(
                np.asarray([action_index], dtype=np.int32)
            )
            tracker.score(decoded_actions, action_index)

            if bool(terminated[0]) or bool(truncated[0]):
                terminal_info = infos[0] if infos else {}
                print(
                    f"The duel ended before the diagnostic target was reached "
                    f"(after decision {decision})."
                )
                print(
                    f"Tracker state: armed={tracker.armed}, next_step={tracker.next_step}, "
                    f"steps_completed={tracker.steps_completed}, "
                    f"broken_attempts={tracker.broken_attempts}."
                )
                print(
                    f"Winner={getattr(terminal_info, 'winner', None) if not isinstance(terminal_info, dict) else terminal_info.get('winner')}, "
                    f"win_reason={getattr(terminal_info, 'win_reason', None) if not isinstance(terminal_info, dict) else terminal_info.get('win_reason')}."
                )
                return 2

        print(
            f"Reached the decision limit ({max_decisions}) without reaching "
            f"combo step {target_step}."
        )
        return 2
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare policy probabilities with and without combo progress."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/custom_hand/latest.pt"))
    parser.add_argument("--deck", default="magistus fairy tail")
    parser.add_argument("--opponent-deck", default="Branded")
    parser.add_argument("--seed", type=int, default=30006)
    parser.add_argument("--ai-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--target-step",
        type=int,
        default=3,
        help="Tracker next_step to inspect (3 means Artemis is expected).",
    )
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--names", type=Path, default=DEFAULT_CARD_NAMES)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.target_step < 0 or args.target_step >= len(FairyTailComboTracker().progress_vector()) - 1:
        parser.error("--target-step is outside the combo sequence")

    return diagnose(
        args.checkpoint,
        deck=args.deck,
        opponent_deck=args.opponent_deck,
        seed=args.seed,
        ai_player=args.ai_player,
        device_name=args.device,
        target_step=args.target_step,
        max_decisions=args.max_decisions,
        names_path=args.names,
    )


if __name__ == "__main__":
    raise SystemExit(main())
