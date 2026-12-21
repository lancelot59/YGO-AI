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
    """Wait for the actual open-board choice, not an intermediate resolver prompt."""
    expected = FAIRY_TAIL_COMBO[target_step]
    expected_found = False
    spenta_found = False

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

        # At step 2, compare Verre against the out-of-order Spenta activation.
        if card_id == "42544773" and act_name == "Activate":
            spenta_found = True

    if target_step == 2:
        return expected_found and spenta_found
    return expected_found


def print_comparison(model, state, device, actions, card_names, target_step: int):
    tensors = state.as_tensors(device)

    with torch.no_grad():
        actual_logits, actual_value = model(**tensors)
        actual_probs = torch.softmax(actual_logits[0], dim=-1).cpu().numpy()

        baseline_tensors = {
            key: value.clone()
            for key, value in tensors.items()
        }
        baseline_tensors["combo_progress"].zero_()
        baseline_tensors["combo_progress"][0, 0] = 1.0

        baseline_logits, baseline_value = model(**baseline_tensors)
        baseline_probs = torch.softmax(baseline_logits[0], dim=-1).cpu().numpy()

    print("\n" + "=" * 78)
    print("COMBO POLICY DIAGNOSTIC")
    print("=" * 78)
    print(f"Tracker next_step: {target_step}")
    print(
        "Actual progress active index:",
        np.flatnonzero(state.combo_progress).tolist(),
    )
    print("Actual value estimate:   ", f"{float(actual_value.item()):.6f}")
    print("Step-0 value estimate:   ", f"{float(baseline_value.item()):.6f}")
    print()
    print(
        f"{'Slot':>4}  {'Actual':>10}  {'Step 0':>10}  {'Delta':>10}  Action"
    )
    print("-" * 110)

    rows = []
    for index, action in enumerate(actions):
        if index >= len(actual_probs):
            break
        actual = float(actual_probs[index])
        baseline = float(baseline_probs[index])
        rows.append((actual, index, baseline, action))

    rows.sort(reverse=True, key=lambda row: row[0])
    for actual, index, baseline, action in rows:
        delta = actual - baseline
        print(
            f"{index + 1:>4}  {actual:>9.2%}  {baseline:>9.2%}  "
            f"{delta:>+9.2%}  {action_description(action, card_names)}"
        )

    print("-" * 110)
    print(
        "Delta = actual probability minus probability with progress forced to step 0."
    )
    print("No action was taken at this decision; the checkpoint was not changed.")
    print("=" * 78 + "\n")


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
    )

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

            # Match ygo_ai.evaluate's deterministic action selection exactly.
            with torch.no_grad():
                tensors = state.as_tensors(device)
                logits, _ = model(**tensors)
                action_index = int(logits.argmax(dim=-1).item())

            decoded_actions = decode_actions(state.actions)
            observation, _, terminated, truncated, _ = env.step(
                np.asarray([action_index], dtype=np.int32)
            )
            tracker.score(decoded_actions, action_index)

            if bool(terminated[0]) or bool(truncated[0]):
                print(
                    f"The duel ended before the tracker reached step {target_step} "
                    f"(after decision {decision})."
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
        default=2,
        help="Tracker next_step to inspect (2 means Verre is expected).",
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
