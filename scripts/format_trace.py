#!/usr/bin/env python3
"""Convert YGO-AI evaluation trace JSON files into readable decision logs.

Examples:
    python scripts/format_trace.py runs/stage1_Dracotail/eval_traces/game_60013.json
    python scripts/format_trace.py runs/stage1_Dracotail/eval_traces/
    python scripts/format_trace.py path/to/game_60013.json --names path/to/script_name_helper.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


DEFAULT_NAMES_PATH = Path(__file__).with_name("script_name_helper.json")


def load_card_names(path: Path) -> dict[str, str]:
    """Load the optional card ID -> card name mapping."""
    if not path.exists():
        print(
            f"Warning: card-name file not found: {path}. "
            "Card IDs will be shown instead.",
            file=sys.stderr,
        )
        return {}

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(
            f"{path} must contain a JSON object mapping card IDs to names."
        )

    names: dict[str, str] = {}
    for card_id, name in data.items():
        if isinstance(name, str):
            names[str(card_id)] = name
    return names


def card_label(card_id: Any, card_names: dict[str, str]) -> str | None:
    """Translate a card ID, falling back to its literal ID."""
    if card_id is None:
        return None

    key = str(card_id)
    return card_names.get(key, f"Unknown card ({key})")


def describe_action(action: dict[str, Any], card_names: dict[str, str]) -> str:
    """Describe only fields explicitly present in the decoded action."""
    decoded = action.get("decoded") or {}
    action_name = decoded.get("act_name") or decoded.get("msg_name") or "Unknown action"
    name = card_label(decoded.get("card_id"), card_names)

    if name:
        return f"{action_name}: {name}"
    return str(action_name)


def format_probability(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "unavailable"


def format_trace(trace: dict[str, Any], card_names: dict[str, str]) -> str:
    """Render the decisions in a trace; deliberately omit match/game metadata."""
    steps = trace.get("steps")
    if not isinstance(steps, list):
        raise ValueError("Trace does not contain a valid 'steps' array.")

    output: list[str] = []
    decision_number = 0
    for step in steps:
        if not isinstance(step, dict):
            continue

        before = step.get("before") or {}
        policy = step.get("policy") or {}
        legal_actions = before.get("legal_actions") or []
        probabilities = policy.get("legal_action_probabilities") or []

        selected_slot = policy.get("selected_slot")
        try:
            selected_slot = int(selected_slot)
        except (TypeError, ValueError):
            selected_slot = None

        # Placement choices are usually low-level board-position selections
        # and add substantial noise to the decision log. Skip the entire
        # decision when SELECT_PLACE was the action actually selected.
        selected_action = next(
            (
                action for action in legal_actions
                if isinstance(action, dict)
                and action.get("slot") is not None
                and str(action.get("slot")) == str(selected_slot)
            ),
            None,
        )
        if selected_action is not None:
            selected_decoded = selected_action.get("decoded") or {}
            selected_action_name = (
                selected_decoded.get("act_name")
                or selected_decoded.get("msg_name")
            )
            if selected_action_name == "SELECT_PLACE":
                continue

        decision_number += 1

        probability_by_slot: dict[int, Any] = {}
        for entry in probabilities:
            if isinstance(entry, dict) and "slot" in entry:
                try:
                    probability_by_slot[int(entry["slot"])] = entry.get("probability")
                except (TypeError, ValueError):
                    continue

        actions: list[tuple[bool, float, str, str]] = []
        for action in legal_actions:
            if not isinstance(action, dict):
                continue
            try:
                slot = int(action["slot"])
            except (KeyError, TypeError, ValueError):
                continue

            probability = probability_by_slot.get(slot)
            try:
                sort_probability = float(probability)
            except (TypeError, ValueError):
                sort_probability = -1.0

            actions.append((
                slot == selected_slot,
                sort_probability,
                describe_action(action, card_names),
                format_probability(probability),
            ))

        # Keep the chosen action first; list remaining options from most to
        # least probable. The values come directly from the policy trace.
        actions.sort(key=lambda item: (not item[0], -item[1]))

        output.append(f"Decision {decision_number}")
        chosen = next((item for item in actions if item[0]), None)

        if chosen is None:
            output.append("  Chosen: unavailable")
        else:
            output.append(f"  Chosen: {chosen[2]}")
            output.append(f"  Probability: {chosen[3]}")

        alternatives = [item for item in actions if not item[0]]
        if alternatives:
            output.append("  Alternatives:")
            for _, _, description, probability in alternatives:
                output.append(f"    {description} — {probability}")
        elif chosen is None and actions:
            output.append("  Available actions:")
            for _, _, description, probability in actions:
                output.append(f"    {description} — {probability}")

        output.append("")

    return "\n".join(output).rstrip() + "\n"


def format_file(path: Path, card_names: dict[str, str]) -> Path:
    with path.open("r", encoding="utf-8") as handle:
        trace = json.load(handle)

    if not isinstance(trace, dict):
        raise ValueError("Trace root must be a JSON object.")

    output_path = path.with_suffix(".txt")
    rendered = format_trace(trace, card_names)
    output_path.write_text(rendered, encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Turn YGO-AI evaluation trace JSON into readable decision logs."
    )
    parser.add_argument(
        "path",
        type=Path,
        help="A game trace JSON file or a directory containing game_*.json traces.",
    )
    parser.add_argument(
        "--names",
        type=Path,
        default=DEFAULT_NAMES_PATH,
        help=f"Card ID/name mapping JSON (default: {DEFAULT_NAMES_PATH}).",
    )
    args = parser.parse_args()

    try:
        card_names = load_card_names(args.names)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Could not load card-name mapping: {error}", file=sys.stderr)
        return 1

    if args.path.is_file():
        files = [args.path]
    elif args.path.is_dir():
        files = sorted(args.path.glob("game_*.json"))
    else:
        print(f"Input path does not exist: {args.path}", file=sys.stderr)
        return 1

    if not files:
        print(f"No game_*.json trace files found in: {args.path}", file=sys.stderr)
        return 1

    succeeded = 0
    failed = 0
    for path in files:
        try:
            output_path = format_file(path, card_names)
            print(f"Formatted: {path} -> {output_path}")
            succeeded += 1
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
            print(f"Failed: {path}: {error}", file=sys.stderr)
            failed += 1

    print(f"\nFinished: {succeeded} formatted, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
