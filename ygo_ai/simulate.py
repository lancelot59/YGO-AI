"""CLI for reproducible random-agent simulation batches."""

from __future__ import annotations

import argparse
import json

from .runner import run_random_simulation, write_simulation_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a batch of random-legal Yu-Gi-Oh duels against the built-in bot"
    )
    parser.add_argument("--deck", default="tear", help="player deck name (without .ydk)")
    parser.add_argument("--opponent-deck", default="garnet", help="opponent deck name")
    parser.add_argument("--games", type=int, default=100, help="number of duels to run")
    parser.add_argument("--seed-start", type=int, default=42, help="first game seed")
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--ai-player", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--output",
        help="optional path for the full JSON report, including per-game results",
    )
    args = parser.parse_args()

    result = run_random_simulation(
        deck=args.deck,
        opponent_deck=args.opponent_deck,
        games=args.games,
        seed_start=args.seed_start,
        max_decisions=args.max_decisions,
        ai_player=args.ai_player,
    )
    if args.output:
        write_simulation_json(result, args.output)

    summary = result.to_dict()
    summary.pop("games")
    summary["output"] = args.output
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
