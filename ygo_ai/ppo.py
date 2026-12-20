"""A compact, episode-based PPO implementation for ygo-env."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json
import math
import random

import numpy as np
import torch
from torch import nn

from .policy import ActionScoringPolicy, PolicyObservation
from .rewards import (
    ComboRewardTracker,
    MAGISTUS_FAIRY_TAILS_COMBO,
    terminal_reward,
    transition_reward,
)

from ygoenv.decoding import decode_actions, decode_cards


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0#0.99
    gae_lambda: float = 0#0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 128
    games_per_update: int = 8
    max_decisions: int = 2000
    seed_start: int = 42
    total_games: int = 1000
    checkpoint_every: int = 10
    enable_basic_rewards: bool = True
    enable_combo_rewards: bool = True


def compute_gae(
    rewards,
    values,
    *,
    gamma: float,
    gae_lambda: float,
    bootstrap_value: float = 0.0,
    terminal: bool = True,
):
    """Compute GAE for one episode, including optional time-limit bootstrap."""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)

    if rewards.shape != values.shape:
        raise ValueError("rewards and values must have the same shape")

    advantages = np.zeros_like(rewards)
    gae = 0.0
    next_value = 0.0 if terminal else float(bootstrap_value)

    for t in range(len(rewards) - 1, -1, -1):
        nonterminal = 0.0 if (terminal and t == len(rewards) - 1) else 1.0

        delta = (
            rewards[t]
            + gamma * next_value * nonterminal
            - values[t]
        )

        gae = (
            delta
            + gamma * gae_lambda * nonterminal * gae
        )

        advantages[t] = gae
        next_value = values[t]

    returns = advantages + values
    return advantages, returns


def _stack_observations(
    observations: list[PolicyObservation],
    device: torch.device,
):
    return {
        "cards": torch.as_tensor(
            np.stack([o.cards for o in observations]),
            dtype=torch.float32,
            device=device,
        ) / 255.0,

        "global_state": torch.as_tensor(
            np.stack([o.global_state for o in observations]),
            dtype=torch.float32,
            device=device,
        ) / 255.0,

        "history": torch.as_tensor(
            np.stack([o.history for o in observations]),
            dtype=torch.float32,
            device=device,
        ) / 255.0,

        "actions": torch.as_tensor(
            np.stack([o.actions for o in observations]),
            dtype=torch.float32,
            device=device,
        ) / 255.0,

        "action_mask": torch.as_tensor(
            np.stack([o.action_mask for o in observations]),
            dtype=torch.bool,
            device=device,
        ),
        "combo_progress": torch.as_tensor(
            np.stack([
                o.combo_progress
                if o.combo_progress is not None
                else np.zeros(len(MAGISTUS_FAIRY_TAILS_COMBO) + 1, dtype=np.float32)
                for o in observations
            ]),
            dtype=torch.float32,
            device=device,
        ),
    }


def _info_int(info: dict[str, Any], key: str) -> int | None:
    if key not in info:
        return None

    value = np.asarray(info[key])
    return int(value.reshape(-1)[0]) if value.size else None


class PPOTrainer:
    def __init__(
        self,
        deck: str,
        opponent_deck: str,
        *,
        config: PPOConfig | None = None,
        device: str = "cpu",
        output_dir: str | Path = "runs/ppo",
        ai_player: int = 0,
        opening_hand: list[int | str] | None = None,
    ) -> None:
        self.deck = deck
        self.opponent_deck = opponent_deck
        self.config = config or PPOConfig()
        self.device = torch.device(device)

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.ai_player = ai_player
        self.opening_hand = list(opening_hand) if opening_hand else None

        # Seed model initialization and minibatch shuffling reproducibly.
        torch.manual_seed(self.config.seed_start)
        np.random.seed(self.config.seed_start)
        random.seed(self.config.seed_start)

        self.model = ActionScoringPolicy().to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
        )

        self.games_trained = 0
        self.update_count = 0

    def save_checkpoint(self, name: str = "latest.pt") -> Path:
        path = self.output_dir / name

        payload = {
            "format_version": 2,
            "algorithm": "PPO",
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": asdict(self.config),
            "deck": self.deck,
            "opponent_deck": self.opponent_deck,
            "ai_player": self.ai_player,
            "opening_hand": self.opening_hand,
            "games_trained": self.games_trained,
            "update_count": self.update_count,
            "model_shapes": {
                "card_shape": self.model.card_shape,
                "global_size": self.model.global_size,
                "history_shape": self.model.history_shape,
                "action_shape": self.model.action_shape,
                "combo_progress_size": self.model.combo_progress_size,
                "state_hidden": self.model.state_hidden,
                "state_size": self.model.state_size,
            },
        }

        torch.save(payload, path)
        return path

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        load_optimizer: bool = True,
    ) -> None:
        payload = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        self.model.load_state_dict(payload["model_state_dict"])

        if load_optimizer and "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(
                payload["optimizer_state_dict"]
            )

        self.games_trained = int(payload.get("games_trained", 0))
        self.update_count = int(payload.get("update_count", 0))

    def _make_env(self, seed: int):
        from ygoenv import GameMode, OpponentMode, YGOEnv

        return YGOEnv(
            mode=GameMode.PLAY_VS_OPPONENT,
            deck=self.deck,
            num_envs=1,
            opponent_deck=self.opponent_deck,
            opponent_mode=OpponentMode.BOT,
            ai_player=self.ai_player,
            seed_mode="full_det",
            base_seed=seed,
            obs_format="raw",
            reward_mode="duel",
            episode_done_mode="duel",
            oppo_info=False,
            opening_hand=self.opening_hand,
        )

    def _collect_episode(self, env, observation, seed: int):
        states: list[PolicyObservation] = []
        actions: list[int] = []
        old_log_probs: list[float] = []
        values: list[float] = []
        rewards: list[float] = []

        done = False
        terminal_info: dict[str, Any] = {}
        decisions = 0

        # Keep counts of the shaping events for diagnostics and training logs.
        reward_events = {
            "attacks_weaker": 0,
            "direct_attacks": 0,
            "attacks_stronger": 0,
            "equal_stat_attacks": 0,
            "monster_sets": 0,
            "summoned_borreload_savage_dragon": 0,
            "summoned_zoroa_verethragna": 0,
            "summoned_teller_of_fairy_tails": 0,
            "combo_steps_completed": 0,
            "combo_resets": 0,
            "combo_completions": 0,
            "non_combo_actions_penalized": 0,
        }

        shaped_reward_total = 0.0
        basic_reward_total = 0.0
        combo_reward_total = 0.0
        combo_tracker = (
            ComboRewardTracker()
            if self.config.enable_combo_rewards
            else None
        )

        self.model.eval()

        while decisions < self.config.max_decisions:
            state = PolicyObservation.from_raw(
                observation,
                combo_progress_index=(
                    combo_tracker.index if combo_tracker is not None else None
                ),
            )

            action, log_prob, value = self.model.act(
                state,
                self.device,
            )

            states.append(state)
            actions.append(action)
            old_log_probs.append(log_prob)
            values.append(value)
            rewards.append(0.0)

            # Decode the selected legal action and the board before stepping.
            decoded_actions = decode_actions(observation["actions_"])
            selected_action = (
                decoded_actions[action]
                if 0 <= action < len(decoded_actions)
                else None
            )
            previous_cards = decode_cards(observation["cards_"])

            # Take the action and receive the next observation.
            observation, _, terminated, truncated, infos = env.step(
                np.asarray([action], dtype=np.int32)
            )

            decisions += 1
            terminal_info = infos[0] if infos else {}
            current_cards = decode_cards(observation["cards_"])

            if self.config.enable_basic_rewards:
                basic_step_reward, basic_events = transition_reward(
                    action=selected_action,
                    previous_cards=previous_cards,
                    current_cards=current_cards,
                    battle_events=terminal_info.get("battle_events"),
                    battle_event_count=terminal_info.get("battle_event_count"),
                )
            else:
                basic_step_reward = 0.0
                basic_events = {}

            combo_step_reward = 0.0
            combo_events = {}
            if combo_tracker is not None:
                combo_step_reward, combo_events = combo_tracker.observe(
                    selected_action,
                    current_cards,
                    previous_cards,
                )

            step_reward = basic_step_reward + combo_step_reward
            rewards[-1] += step_reward
            shaped_reward_total += step_reward
            basic_reward_total += basic_step_reward
            combo_reward_total += combo_step_reward

            for event_name, event_count in {**basic_events, **combo_events}.items():
                reward_events[event_name] += event_count

            if bool(terminated[0]) or bool(truncated[0]):
                done = True
                winner = _info_int(terminal_info, "winner")

                # Terminal rewards are added to any shaping reward already
                # assigned to this final decision.
                if self.config.enable_basic_rewards:
                    if winner == self.ai_player:
                        rewards[-1] += terminal_reward("win")
                    elif winner == 1 - self.ai_player:
                        rewards[-1] += terminal_reward("loss")
                    else:
                        rewards[-1] += terminal_reward("draw")

                break

        # Bootstrap the value function if the episode hit the decision limit.
        bootstrap = 0.0

        if not done:
            final_state = PolicyObservation.from_raw(
                observation,
                combo_progress_index=(
                    combo_tracker.index if combo_tracker is not None else None
                ),
            )

            bootstrap = self.model.act(
                final_state,
                self.device,
                deterministic=True,
            )[2]

        advantages, returns = compute_gae(
            rewards,
            values,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            bootstrap_value=bootstrap,
            terminal=done,
        )

        winner = (
            _info_int(terminal_info, "winner")
            if done
            else None
        )

        # Determine outcome from the engine's winner field, not from the
        # final reward, because the final reward can now contain shaping.
        if not done:
            outcome = "incomplete"
        elif winner == self.ai_player:
            outcome = "win"
        elif winner == 1 - self.ai_player:
            outcome = "loss"
        else:
            outcome = "draw"

        episode = {
            "states": states,
            "actions": actions,
            "old_log_probs": old_log_probs,
            "advantages": advantages,
            "returns": returns,
            "outcome": outcome,
            "decisions": decisions,
            "seed": seed,
            "winner": winner,
            "win_reason": (
                _info_int(terminal_info, "win_reason")
                if done
                else None
            ),
            "reward_events": reward_events,
            "shaped_reward": shaped_reward_total,
            "basic_shaped_reward": basic_reward_total,
            "combo_shaped_reward": combo_reward_total,
        }

        return episode, observation

    def _update(
        self,
        episodes: list[dict[str, Any]],
    ) -> dict[str, float]:
        observations = [
            state
            for episode in episodes
            for state in episode["states"]
        ]

        actions = np.asarray(
            [
                action
                for episode in episodes
                for action in episode["actions"]
            ],
            dtype=np.int64,
        )

        old_log_probs = torch.as_tensor(
            [
                value
                for episode in episodes
                for value in episode["old_log_probs"]
            ],
            dtype=torch.float32,
            device=self.device,
        )

        advantages = torch.as_tensor(
            np.concatenate([
                episode["advantages"]
                for episode in episodes
            ]),
            dtype=torch.float32,
            device=self.device,
        )

        returns = torch.as_tensor(
            np.concatenate([
                episode["returns"]
                for episode in episodes
            ]),
            dtype=torch.float32,
            device=self.device,
        )

        if len(observations) == 0:
            raise RuntimeError("PPO rollout contained no decisions")

        batch = _stack_observations(observations, self.device)

        action_tensor = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device,
        )

        if len(advantages) > 1:
            advantages = (
                advantages - advantages.mean()
            ) / (
                advantages.std(unbiased=False) + 1e-8
            )

        self.model.train()

        policy_losses = []
        value_losses = []
        entropies = []
        clip_fractions = []

        n = len(actions)

        for epoch in range(self.config.update_epochs):
            indices = np.random.permutation(n)

            for start in range(
                0,
                n,
                self.config.minibatch_size,
            ):
                mb_indices = indices[
                    start:start + self.config.minibatch_size
                ]

                mb = torch.as_tensor(
                    mb_indices,
                    dtype=torch.long,
                    device=self.device,
                )

                mb_batch = {
                    key: value.index_select(0, mb)
                    for key, value in batch.items()
                }

                mb_actions = action_tensor.index_select(0, mb)

                new_log_probs, entropy, new_values = (
                    self.model.evaluate_actions(
                        mb_batch,
                        mb_actions,
                    )
                )

                old_mb_log_probs = old_log_probs.index_select(0, mb)

                log_ratio = new_log_probs - old_mb_log_probs
                ratio = log_ratio.exp()

                mb_advantages = advantages.index_select(0, mb)
                mb_returns = returns.index_select(0, mb)

                pg_loss_1 = -mb_advantages * ratio

                pg_loss_2 = -mb_advantages * torch.clamp(
                    ratio,
                    1.0 - self.config.clip_coef,
                    1.0 + self.config.clip_coef,
                )

                policy_loss = torch.maximum(
                    pg_loss_1,
                    pg_loss_2,
                ).mean()

                value_loss = 0.5 * (
                    new_values - mb_returns
                ).pow(2).mean()

                entropy_mean = entropy.mean()

                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
                )

                self.optimizer.zero_grad(set_to_none=True)

                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )

                self.optimizer.step()

                with torch.no_grad():
                    clip_fraction = (
                        (ratio - 1.0).abs() > self.config.clip_coef
                    ).float().mean()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                clip_fractions.append(float(clip_fraction.item()))

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clip_fractions)),
            "transitions": float(n),
        }

    def train(
        self,
        *,
        total_games: int | None = None,
        seed_start: int | None = None,
    ):
        total_games = int(
            self.config.total_games
            if total_games is None
            else total_games
        )

        seed_start = int(
            self.config.seed_start
            if seed_start is None
            else seed_start
        )

        if total_games <= 0:
            raise ValueError("total_games must be positive")

        first_seed = seed_start + self.games_trained

        env = self._make_env(first_seed)
        observation = env.obs

        history: list[dict[str, Any]] = []

        try:
            while self.games_trained < total_games:
                batch_episodes = []

                batch_count = min(
                    self.config.games_per_update,
                    total_games - self.games_trained,
                )

                for batch_index in range(batch_count):
                    seed = seed_start + self.games_trained

                    episode, observation = self._collect_episode(
                        env,
                        observation,
                        seed,
                    )

                    batch_episodes.append(episode)

                    self.games_trained += 1

                    reset_seed = seed_start + self.games_trained
                    observation = env.reset(seed=reset_seed)

                metrics = self._update(batch_episodes)

                self.update_count += 1

                wins = sum(
                    episode["outcome"] == "win"
                    for episode in batch_episodes
                )

                losses = sum(
                    episode["outcome"] == "loss"
                    for episode in batch_episodes
                )

                draws = sum(
                    episode["outcome"] == "draw"
                    for episode in batch_episodes
                )

                incomplete = sum(
                    episode["outcome"] == "incomplete"
                    for episode in batch_episodes
                )

                # Aggregate shaping events for this PPO update.
                event_totals = {
                    event_name: sum(
                        episode["reward_events"][event_name]
                        for episode in batch_episodes
                    )
                    for event_name in (
                        "attacks_weaker",
                        "direct_attacks",
                        "attacks_stronger",
                        "equal_stat_attacks",
                        "monster_sets",
                        "summoned_borreload_savage_dragon",
                        "summoned_zoroa_verethragna",
                        "summoned_teller_of_fairy_tails",
                        "combo_steps_completed",
                        "combo_resets",
                        "combo_completions",
                        "non_combo_actions_penalized",
                    )
                }

                shaped_reward = sum(
                    episode["shaped_reward"]
                    for episode in batch_episodes
                )
                basic_shaped_reward = sum(
                    episode["basic_shaped_reward"]
                    for episode in batch_episodes
                )
                combo_shaped_reward = sum(
                    episode["combo_shaped_reward"]
                    for episode in batch_episodes
                )

                row = {
                    "update": self.update_count,
                    "games_trained": self.games_trained,
                    "wins": wins,
                    "losses": losses,
                    "draws": draws,
                    "incomplete": incomplete,
                    "win_rate": wins / max(1, wins + losses),
                    "average_decisions": float(
                        np.mean([
                            episode["decisions"]
                            for episode in batch_episodes
                        ])
                    ),
                    "shaped_reward": shaped_reward,
                    "basic_shaped_reward": basic_shaped_reward,
                    "combo_shaped_reward": combo_shaped_reward,
                    **event_totals,
                    **metrics,
                }

                history.append(row)

                self.save_checkpoint("latest.pt")

                if (
                    self.config.checkpoint_every > 0
                    and self.update_count % self.config.checkpoint_every == 0
                ):
                    checkpoint_name = (
                        f"checkpoint_{self.update_count:05d}.pt"
                    )
                    self.save_checkpoint(checkpoint_name)

                print("update row: " + json.dumps(row))

        finally:
            env.close()

        history_path = self.output_dir / "training_log.json"

        existing = []

        if history_path.exists():
            try:
                existing = json.loads(
                    history_path.read_text(encoding="utf-8")
                )
            except Exception:
                existing = []

        history_path.write_text(
            json.dumps(existing + history, indent=2),
            encoding="utf-8",
        )

        return history