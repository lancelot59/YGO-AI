"""Run single duels and aggregate reproducible simulation batches."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json

import numpy as np

from .agent import RandomLegalAgent, legal_action_indices
from .rewards import terminal_reward


@dataclass(frozen=True)
class DuelResult:
    deck: str
    opponent_deck: str
    seed: int
    ai_player: int
    decisions: int
    outcome: str
    winner_player: int | None
    reward: float | None
    win_reason: int | None
    max_legal_actions: int
    card_exposure: list[str]
    card_usage: dict[str, int]
    terminal_info: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SimulationResult:
    deck: str
    opponent_deck: str
    seed_start: int
    games_requested: int
    games_completed: int
    wins: int
    losses: int
    draws: int
    unknown: int
    incomplete: int
    win_rate: float | None
    loss_rate: float | None
    draw_rate: float | None
    average_decisions: float
    max_decisions: int
    max_legal_actions: int
    card_exposure_games: dict[str, int]
    card_usage: dict[str, int]
    games: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _info_int(info: dict[str, Any], key: str) -> int | None:
    if key not in info:
        return None
    value = np.asarray(info[key])
    if value.size == 0:
        return None
    return int(value.reshape(-1)[0])


def _observe_cards(observation: dict[str, np.ndarray]) -> set[str]:
    """Return currently visible card IDs, using ygo-env's canonical decoder."""
    if "cards_" not in observation:
        return set()
    from ygoenv.decoding import decode_cards

    # The canonical decoder normalizes legacy scale bytes in-place; keep the
    # live observation untouched for the policy.
    cards = np.asarray(observation["cards_"]).copy()
    if cards.ndim == 3:
        cards = cards[0]
    return {
        str(card.card_id)
        for card in decode_cards(cards)
        if card.card_id is not None and card.owner == "me"
    }


def _selected_card_id(observation: dict[str, np.ndarray], action_index: int) -> str | None:
    """Resolve the selected action's associated card, if it has one."""
    if "actions_" not in observation or "cards_" not in observation:
        return None
    from ygoenv.decoding import decode_actions

    actions = np.asarray(observation["actions_"])
    if actions.ndim == 3:
        actions = actions[0]
    decoded = decode_actions(actions)
    if action_index >= len(decoded):
        return None
    card_id = decoded[action_index].card_id
    return str(card_id) if card_id is not None else None


def run_random_duel(
    deck: str = "tear",
    opponent_deck: str = "garnet",
    *,
    seed: int = 42,
    max_decisions: int = 2000,
    ai_player: int = 0,
) -> DuelResult:
    """Play one duel with a random-legal agent versus the built-in bot.

    A missing winner is classified as unknown, never assumed to be a draw.
    Card exposure counts distinct visible card IDs over the duel; usage counts
    selected actions that are associated with a card ID in the decoder.
    """
    if max_decisions <= 0:
        raise ValueError("max_decisions must be positive")
    if ai_player not in (0, 1):
        raise ValueError("ai_player must be 0 or 1")

    from ygoenv import GameMode, OpponentMode, YGOEnv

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
    agent = RandomLegalAgent(seed=seed)
    decisions = 0
    max_actions = 0
    exposed: set[str] = set()
    usage: Counter[str] = Counter()
    terminal_info: dict[str, Any] = {}
    done = False

    try:
        observation = env.obs
        while decisions < max_decisions:
            exposed.update(_observe_cards(observation))
            candidates = legal_action_indices(observation, env_index=0)
            max_actions = max(max_actions, int(candidates.size))
            action = agent.select_action(observation, env_index=0)
            selected_card = _selected_card_id(observation, action)
            # Count only cards already identified as belonging to our deck.
            # Target-selection actions can otherwise refer to an opponent card.
            if selected_card is not None and selected_card in exposed:
                usage[selected_card] += 1

            observation, _, terminated, truncated, infos = env.step(
                np.asarray([action], dtype=np.int32)
            )
            decisions += 1
            terminal_info = infos[0] if infos else {}
            if bool(terminated[0]) or bool(truncated[0]):
                done = True
                exposed.update(_observe_cards(observation))
                break
    finally:
        env.close()

    winner = _info_int(terminal_info, "winner") if done else None
    win_reason = _info_int(terminal_info, "win_reason")
    if not done:
        outcome, reward = "incomplete", None
    elif winner == ai_player:
        outcome, reward = "win", terminal_reward("win")
    elif winner == 1 - ai_player:
        outcome, reward = "loss", terminal_reward("loss")
    else:
        outcome, reward = "unknown", None

    return DuelResult(
        deck=deck,
        opponent_deck=opponent_deck,
        seed=seed,
        ai_player=ai_player,
        decisions=decisions,
        outcome=outcome,
        winner_player=winner if winner in (0, 1) else None,
        reward=reward,
        win_reason=win_reason,
        max_legal_actions=max_actions,
        card_exposure=sorted(exposed),
        card_usage=dict(sorted(usage.items())),
        terminal_info=terminal_info,
    )


def run_random_simulation(
    deck: str = "tear",
    opponent_deck: str = "garnet",
    *,
    games: int = 100,
    seed_start: int = 42,
    max_decisions: int = 2000,
    ai_player: int = 0,
) -> SimulationResult:
    """Run a reproducible sequence of independent random-agent duels."""
    if games <= 0:
        raise ValueError("games must be positive")
    results = [
        run_random_duel(
            deck,
            opponent_deck,
            seed=seed_start + i,
            max_decisions=max_decisions,
            ai_player=ai_player,
        )
        for i in range(games)
    ]

    counts = Counter(result.outcome for result in results)
    wins, losses, draws = counts["win"], counts["loss"], counts["draw"]
    resolved = wins + losses + draws
    exposure_games: Counter[str] = Counter()
    usage_total: Counter[str] = Counter()
    for result in results:
        exposure_games.update(result.card_exposure)
        usage_total.update(result.card_usage)

    decisions = [result.decisions for result in results]
    return SimulationResult(
        deck=deck,
        opponent_deck=opponent_deck,
        seed_start=seed_start,
        games_requested=games,
        games_completed=sum(result.outcome not in ("incomplete",) for result in results),
        wins=wins,
        losses=losses,
        draws=draws,
        unknown=counts["unknown"],
        incomplete=counts["incomplete"],
        win_rate=(wins / resolved) if resolved else None,
        loss_rate=(losses / resolved) if resolved else None,
        draw_rate=(draws / resolved) if resolved else None,
        average_decisions=float(np.mean(decisions)) if decisions else 0.0,
        max_decisions=max(decisions, default=0),
        max_legal_actions=max((r.max_legal_actions for r in results), default=0),
        card_exposure_games=dict(sorted(exposure_games.items())),
        card_usage=dict(sorted(usage_total.items())),
        games=[result.to_dict() for result in results],
    )


def write_simulation_json(result: SimulationResult, output_path: str | Path) -> None:
    """Write the complete summary and per-game records as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
