"""CLI entry point for the first end-to-end random-legal duel."""

from __future__ import annotations

import argparse
import json

from .runner import run_random_duel


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a duel with a random-legal agent")
    parser.add_argument("--deck", default="tear", help="player deck name (without .ydk)")
    parser.add_argument("--opponent-deck", default="garnet", help="opponent deck name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-decisions", type=int, default=2000)
    args = parser.parse_args()

    result = run_random_duel(
        deck=args.deck,
        opponent_deck=args.opponent_deck,
        seed=args.seed,
        max_decisions=args.max_decisions,
    )
    print(json.dumps(result.to_dict(), indent=2, default=str))


if __name__ == "__main__":
    main()
