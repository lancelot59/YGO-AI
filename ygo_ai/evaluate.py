"""Evaluate a saved PPO policy against the built-in opponent bot."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from .policy import ActionScoringPolicy, PolicyObservation
from .combos import ComboSpec, FAIRY_TAIL_SPEC
from .combo_rewards import ComboTracker


def _info_int(info, key):
    if key not in info:
        return None
    value = np.asarray(info[key])
    return int(value.reshape(-1)[0]) if value.size else None


def _trace_snapshot(observation):
    """Return a JSON-safe snapshot of the information available to the policy."""
    from ygoenv.decoding import decode_cards, decode_actions

    cards_raw = np.asarray(observation["cards_"])
    actions_raw = np.asarray(observation["actions_"])
    history_raw = np.asarray(observation["h_actions_"])
    global_raw = np.asarray(observation["global_"])

    if cards_raw.ndim == 3:
        cards_raw = cards_raw[0]
    if actions_raw.ndim == 3:
        actions_raw = actions_raw[0]
    if history_raw.ndim == 3:
        history_raw = history_raw[0]
    if global_raw.ndim == 2:
        global_raw = global_raw[0]

    decoded_cards = decode_cards(cards_raw)
    decoded_actions = decode_actions(actions_raw)
    valid_slots = np.flatnonzero(np.any(actions_raw != 0, axis=-1))

    legal_actions = []
    for slot, record in zip(valid_slots, decoded_actions):
        legal_actions.append({
            "slot": int(slot),
            "decoded": asdict(record),
            "raw": actions_raw[int(slot)].astype(int).tolist(),
        })

    # Match the policy's history visibility exactly: historical card IDs are
    # masked because the hidden-target history path has not been fully audited.
    visible_history = history_raw.copy()
    if visible_history.ndim == 2 and visible_history.shape[-1] >= 3:
        visible_history[:, 1:3] = 0
    nonempty_history = visible_history[np.any(visible_history != 0, axis=-1)]

    return {
        "cards": [asdict(record) for record in decoded_cards],
        "global_raw": global_raw.astype(int).tolist(),
        "legal_actions": legal_actions,
        "history_policy_visible_raw": nonempty_history.astype(int).tolist(),
    }


def _trace_policy_decision(model, state, device, deterministic):
    """Select an action and expose probabilities without changing the policy."""
    tensors = state.as_tensors(device)
    with torch.no_grad():
        logits, value = model(**tensors)
        distribution = Categorical(logits=logits)
        action_tensor = (
            logits.argmax(dim=-1)
            if deterministic
            else distribution.sample()
        )
        action = int(action_tensor.item())
        probabilities = distribution.probs[0].cpu().numpy()
        log_probability = float(distribution.log_prob(action_tensor).item())
        value_estimate = float(value.item())

    legal_slots = np.flatnonzero(state.action_mask)
    return action, {
        "selected_slot": action,
        "selected_log_probability": log_probability,
        "selected_probability": float(probabilities[action]),
        "value_estimate": value_estimate,
        "legal_action_probabilities": [
            {"slot": int(slot), "probability": float(probabilities[slot])}
            for slot in legal_slots
        ],
    }


def evaluate(checkpoint, deck, opponent_deck, *, games=100, seed_start=50000,
             device="cpu", deterministic=False, ai_player=0, max_decisions=2000,
             trace_dir=None, opening_hand=None, combo_name=None):
    from ygoenv import GameMode, OpponentMode, YGOEnv

    if games <= 0:
        raise ValueError("games must be positive")
    if opening_hand and ai_player != 0:
        raise ValueError(
            "custom opening hands currently apply to player 0; use --ai-player 0"
        )
    opening_hand = list(opening_hand) if opening_hand else None
    device = torch.device(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = ActionScoringPolicy(**payload.get("model_shapes", {})).to(device)
    model.load_state_dict(payload["model_state_dict"])
    progress_width = int(payload.get("model_shapes", {}).get("combo_progress_size", 0))
    combo_spec = None
    progress_offset = 0
    # Combined behaviour-cloning checkpoints retain every demonstration spec.
    # These trackers are evaluation-only and never enter the policy observation.
    tracking_specs = [
        ComboSpec.from_dict(item) for item in payload.get("combo_specs", [])
    ]
    if progress_width:
        if payload.get("combo_specs"):
            if not combo_name:
                available = [item["name"] for item in payload["combo_specs"]]
                raise ValueError(
                    "legacy multi-route checkpoint requires --combo-name; "
                    f"available: {', '.join(available)}"
                )
            combo_data = next(
                (item for item in payload["combo_specs"] if item["name"] == combo_name),
                None,
            )
            if combo_data is None:
                raise ValueError(f"unknown combo {combo_name!r}")
            combo_spec = ComboSpec.from_dict(combo_data)
            layout = next(
                item for item in payload.get("combo_progress_layout", [])
                if item["name"] == combo_name
            )
            progress_offset = int(layout["progress_start"])
        else:
            combo_spec = (
                ComboSpec.from_dict(payload["combo_spec"])
                if payload.get("combo_spec") else FAIRY_TAIL_SPEC
            )
        if progress_offset + combo_spec.progress_size > progress_width:
            raise ValueError("selected combo progress range exceeds checkpoint input width")
        model.eval()

    env = YGOEnv(
        mode=GameMode.PLAY_VS_OPPONENT,
        deck=deck,
        num_envs=1,
        opponent_deck=opponent_deck,
        opponent_mode=OpponentMode.BOT,
        ai_player=ai_player,
        seed_mode="full_det",
        base_seed=seed_start,
        obs_format="raw",
        reward_mode="duel",
        episode_done_mode="duel",
        oppo_info=False,
        opening_hand=opening_hand,
    )
    outcomes = Counter()
    decisions = []
    records = []
    observation = env.obs
    try:
        for game_idx in range(games):
            seed = seed_start + game_idx
            if game_idx:
                observation = env.reset(seed=seed)
            done = False
            count = 0
            info = {}
            trace_steps = [] if trace_dir is not None else None
            combo_trackers = {
                spec.name: ComboTracker(spec) for spec in tracking_specs
            }
            if not combo_trackers and combo_spec:
                combo_trackers[combo_spec.name] = ComboTracker(combo_spec)
            # Preserve the legacy progress-input path for older single-route
            # checkpoints. Combined zero-progress checkpoints use trackers only.
            combo_tracker = combo_trackers.get(combo_spec.name) if combo_spec else None
            while count < max_decisions:
                progress = np.zeros(progress_width, dtype=np.float32)
                if combo_tracker:
                    progress[progress_offset:progress_offset + combo_tracker.spec.progress_size] = combo_tracker.progress_vector()
                state = PolicyObservation.from_raw(
                    observation, combo_progress=progress, combo_progress_size=progress_width
                )
                if trace_steps is not None:
                    before = _trace_snapshot(observation)
                    action, policy_trace = _trace_policy_decision(
                        model, state, device, deterministic
                    )
                else:
                    action = model.act(state, device, deterministic=deterministic)[0]
                if combo_trackers:
                    from ygoenv.decoding import decode_actions
                    decoded_legal_actions = decode_actions(state.actions)
                    for tracker in combo_trackers.values():
                        tracker.score(
                            decoded_legal_actions,
                            action,
                            require_start_action=True,
                        )
                observation, _, terminated, truncated, infos = env.step(
                    np.asarray([action], dtype=np.int32)
                )
                count += 1
                info = infos[0] if infos else {}
                is_terminated = bool(terminated[0])
                is_truncated = bool(truncated[0])
                if trace_steps is not None:
                    trace_steps.append({
                        "decision": count,
                        "before": before,
                        "policy": policy_trace,
                        "after": _trace_snapshot(observation),
                        "terminated": is_terminated,
                        "truncated": is_truncated,
                    })
                if is_terminated or is_truncated:
                    done = True
                    break
            winner = _info_int(info, "winner") if done else None
            if not done:
                outcome = "incomplete"
            elif winner == ai_player:
                outcome = "win"
            elif winner == 1 - ai_player:
                outcome = "loss"
            else:
                outcome = "unknown"
            outcomes[outcome] += 1
            decisions.append(count)
            record = {
                "seed": seed,
                "outcome": outcome,
                "winner_player": winner,
                "decisions": count,
                "win_reason": _info_int(info, "win_reason") if done else None,
            }
            if combo_trackers:
                record["combos"] = {
                    name: {
                        "attempts_started": tracker.attempts_started,
                        "steps_completed": tracker.steps_completed,
                        "full_completions": int(tracker.completed),
                        "completed": tracker.completed,
                        "broken_attempts": tracker.broken_attempts,
                    }
                    for name, tracker in combo_trackers.items()
                }
            records.append(record)
            if trace_steps is not None:
                trace_path = Path(trace_dir)
                trace_path.mkdir(parents=True, exist_ok=True)
                trace_record = {
                    "checkpoint": str(checkpoint),
                    "deck": deck,
                    "opponent_deck": opponent_deck,
                    "seed": seed,
                    "ai_player": ai_player,
                    "deterministic": deterministic,
                    "opening_hand": opening_hand,
                    "outcome": outcome,
                    "winner_player": winner,
                    "win_reason": _info_int(info, "win_reason") if done else None,
                    "decisions": count,
                    "steps": trace_steps,
                }
                (trace_path / f"game_{seed}.json").write_text(
                    json.dumps(trace_record, indent=2), encoding="utf-8"
                )
    finally:
        env.close()

    resolved = outcomes["win"] + outcomes["loss"] + outcomes["draw"]
    return {
        "checkpoint": str(checkpoint),
        "deck": deck,
        "opponent_deck": opponent_deck,
        "opening_hand": opening_hand,
        "games_requested": games,
        "games_completed": games - outcomes["incomplete"],
        "wins": outcomes["win"],
        "losses": outcomes["loss"],
        "draws": outcomes["draw"],
        "unknown": outcomes["unknown"],
        "incomplete": outcomes["incomplete"],
        "win_rate": outcomes["win"] / resolved if resolved else None,
        "average_decisions": float(np.mean(decisions)) if decisions else 0.0,
        "combo_metrics": {
            name: {
                "attempts_started": sum(
                    record.get("combos", {}).get(name, {}).get("attempts_started", 0)
                    for record in records
                ),
                "steps_completed_total": sum(
                    record.get("combos", {}).get(name, {}).get("steps_completed", 0)
                    for record in records
                ),
                "full_completions": sum(
                    record.get("combos", {}).get(name, {}).get("full_completions", 0)
                    for record in records
                ),
                "games_with_completion": sum(
                    bool(record.get("combos", {}).get(name, {}).get("completed", False))
                    for record in records
                ),
            }
            for name in (
                tracking_specs and [spec.name for spec in tracking_specs]
                or ([combo_spec.name] if combo_spec else [])
            )
        },
        "combo_steps_completed_total": None,
        "full_combo_completions": None,
        "deterministic": deterministic,
        "games": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO policy")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--combo-name", default=None, help="only needed for legacy multi-route checkpoints")
    parser.add_argument("--deck", default="tear")
    parser.add_argument("--opponent-deck", default="garnet")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=50000)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--ai-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument(
        "--opening-hand",
        default=None,
        help="comma-separated card IDs or exact card names for player 0's opening hand",
    )
    parser.add_argument("--output")
    parser.add_argument(
        "--trace-dir",
        help="optional directory for per-game decision traces (large JSON files)",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="save aggregate results without individual game records",
    )
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint, args.deck, args.opponent_deck,
        games=args.games, seed_start=args.seed_start, device=args.device,
        deterministic=args.deterministic, ai_player=args.ai_player,
        max_decisions=args.max_decisions, trace_dir=args.trace_dir,
        opening_hand=(
            [card.strip() for card in args.opening_hand.split(",") if card.strip()]
            if args.opening_hand is not None and args.opening_hand.strip()
            else None
        ),
        combo_name=args.combo_name,
    )
    summary = dict(result)
    summary.pop("games")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        output_result = summary if args.summary_only else result
        Path(args.output).write_text(
            json.dumps(output_result, indent=2),
            encoding="utf-8",
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
