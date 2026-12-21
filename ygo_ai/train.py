"""Command-line entry point for PPO training."""

from __future__ import annotations

import argparse
import json

from .combos import ComboSpec
from .ppo import PPOConfig, PPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Yu-Gi-Oh policy with PPO")
    parser.add_argument("--deck", default="tear")
    parser.add_argument("--opponent-deck", default="garnet")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--games-per-update", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--output-dir", default="runs/ppo_tear")
    parser.add_argument("--resume", help="checkpoint to resume from")
    parser.add_argument(
        "--resume-weights-only",
        action="store_true",
        help="Load model weights but do not restore the checkpoint optimizer (useful after behavioural cloning).",
    )
    parser.add_argument(
        "--combo-spec",
        help="Path to a JSON combo specification. Defaults to Fairy Tail.",
    )
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--ai-player", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--opening-hand",
        nargs="+",
        help="Cards forced into every opening hand (card names or numeric IDs; max 5)",
    )
    args = parser.parse_args()

    config = PPOConfig(
        learning_rate=args.learning_rate,
        games_per_update=args.games_per_update,
        total_games=args.games,
        seed_start=args.seed_start,
        max_decisions=args.max_decisions,
        update_epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        entropy_coef=args.entropy_coef,
        checkpoint_every=args.checkpoint_every,
    )
    trainer = PPOTrainer(
        args.deck,
        args.opponent_deck,
        config=config,
        device=args.device,
        output_dir=args.output_dir,
        ai_player=args.ai_player,
        opening_hand=args.opening_hand,
        combo_spec=ComboSpec.from_file(args.combo_spec) if args.combo_spec else None,
    )
    if args.resume:
        trainer.load_checkpoint(
            args.resume,
            load_optimizer=not args.resume_weights_only,
        )
    history = trainer.train()
    print(json.dumps({"updates": len(history), "games_trained": trainer.games_trained, "checkpoint": str(trainer.output_dir / "latest.pt")}, indent=2))




if __name__ == "__main__":
    main()
