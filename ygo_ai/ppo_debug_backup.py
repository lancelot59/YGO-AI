"""A compact, episode-based PPO implementation for ygo-env."""

from __future__ import annotations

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
from .rewards import terminal_reward


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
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


def compute_gae(rewards, values, *, gamma: float, gae_lambda: float, bootstrap_value: float = 0.0, terminal: bool = True):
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
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def _stack_observations(observations: list[PolicyObservation], device: torch.device):
    return {
        "cards": torch.as_tensor(np.stack([o.cards for o in observations]), dtype=torch.float32, device=device) / 255.0,
        "global_state": torch.as_tensor(np.stack([o.global_state for o in observations]), dtype=torch.float32, device=device) / 255.0,
        "history": torch.as_tensor(np.stack([o.history for o in observations]), dtype=torch.float32, device=device) / 255.0,
        "actions": torch.as_tensor(np.stack([o.actions for o in observations]), dtype=torch.float32, device=device) / 255.0,
        "action_mask": torch.as_tensor(np.stack([o.action_mask for o in observations]), dtype=torch.bool, device=device),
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
    ) -> None:
        self.deck = deck
        self.opponent_deck = opponent_deck
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ai_player = ai_player
        # Seed model initialization and minibatch shuffling reproducibly.
        torch.manual_seed(self.config.seed_start)
        np.random.seed(self.config.seed_start)
        random.seed(self.config.seed_start)
        self.model = ActionScoringPolicy().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.games_trained = 0
        self.update_count = 0

    def save_checkpoint(self, name: str = "latest.pt") -> Path:
        path = self.output_dir / name
        payload = {
            "format_version": 1,
            "algorithm": "PPO",
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": asdict(self.config),
            "deck": self.deck,
            "opponent_deck": self.opponent_deck,
            "ai_player": self.ai_player,
            "games_trained": self.games_trained,
            "update_count": self.update_count,
            "model_shapes": {
                "card_shape": self.model.card_shape,
                "global_size": self.model.global_size,
                "history_shape": self.model.history_shape,
                "action_shape": self.model.action_shape,
                "state_hidden": self.model.state_hidden,
                "state_size": self.model.state_size,
            },
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str | Path, *, load_optimizer: bool = True) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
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
        self.model.eval()

        while decisions < self.config.max_decisions:
            print(f"[DEBUG] Decision {decisions}: before from_raw()", flush=True)
            state = PolicyObservation.from_raw(observation)
            print(f"[DEBUG] Decision {decisions}: after from_raw()", flush=True)

            print(f"[DEBUG] Decision {decisions}: before model.act()", flush=True)
            action, log_prob, value = self.model.act(state, self.device)
            print(f"[DEBUG] Decision {decisions}: after model.act(), action={action}", flush=True)

            states.append(state)
            actions.append(action)
            old_log_probs.append(log_prob)
            values.append(value)
            rewards.append(0.0)

            print(f"[DEBUG] Decision {decisions}: before env.step()", flush=True)
            observation, _, terminated, truncated, infos = env.step(
                np.asarray([action], dtype=np.int32)
            )
            print(f"[DEBUG] Decision {decisions}: after env.step()", flush=True)

            print("[DEBUG] Before decisions increment", flush=True)
            decisions += 1
            print("[DEBUG] After decisions increment", flush=True)

            print("[DEBUG] Before terminal_info assignment", flush=True)
            terminal_info = infos[0] if infos else {}
            print("[DEBUG] After terminal_info assignment", flush=True)

            print(f"[DEBUG] terminated={terminated}", flush=True)
            print(f"[DEBUG] truncated={truncated}", flush=True)

            print("[DEBUG] Before terminal condition", flush=True)
            if bool(terminated[0]) or bool(truncated[0]):
                print("[DEBUG] Episode terminated or truncated", flush=True)
                done = True
                winner = _info_int(terminal_info, "winner")
                print(f"[DEBUG] Winner: {winner}", flush=True)

                if winner == self.ai_player:
                    print("[DEBUG] Before win reward", flush=True)
                    rewards[-1] = terminal_reward("win")
                    print("[DEBUG] After win reward", flush=True)
                elif winner == 1 - self.ai_player:
                    print("[DEBUG] Before loss reward", flush=True)
                    rewards[-1] = terminal_reward("loss")
                    print("[DEBUG] After loss reward", flush=True)

                print("[DEBUG] Before terminal break", flush=True)
                break

            print("[DEBUG] After terminal condition", flush=True)

            print("[DEBUG] After terminal condition", flush=True)
        print("[DEBUG] Exited episode loop", flush=True)

        bootstrap = 0.0
        if not done:
            print("[DEBUG] Before bootstrap", flush=True)
            final_state = PolicyObservation.from_raw(observation)
            bootstrap = self.model.act(
                final_state, self.device, deterministic=True
            )[2]
            print("[DEBUG] After bootstrap", flush=True)

        print("[DEBUG] Before compute_gae", flush=True)
        advantages, returns = compute_gae(
            rewards,
            values,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            bootstrap_value=bootstrap,
            terminal=done,
        )
        print("[PPO-DEBUG] after compute_gae; before episode dictionary", flush=True)
        episode = {
            "states": states,
            "actions": actions,
            "old_log_probs": old_log_probs,
            "advantages": advantages,
            "returns": returns,
            "outcome": (
                "incomplete" if not done else
                "win" if rewards[-1] == 3.0 else
                "loss" if rewards[-1] == -1.0 else "unknown"
            ),
            "decisions": decisions,
            "seed": seed,
            "winner": _info_int(terminal_info, "winner") if done else None,
            "win_reason": _info_int(terminal_info, "win_reason") if done else None,
        }
        print(
            f"[PPO-DEBUG] episode dictionary constructed: "
            f"outcome={episode['outcome']}, decisions={episode['decisions']}",
            flush=True,
        )
        print("[PPO-DEBUG] before constructing _collect_episode return tuple", flush=True)
        result = (episode, observation)
        print("[PPO-DEBUG] return tuple constructed; leaving _collect_episode", flush=True)
        return result

    def _update(self, episodes: list[dict[str, Any]]) -> dict[str, float]:
        print(f"[PPO-DEBUG] _update entered with {len(episodes)} episode(s)", flush=True)
        observations = [state for episode in episodes for state in episode["states"]]
        print(f"[PPO-DEBUG] _update flattened {len(observations)} states", flush=True)
        actions = np.asarray([a for ep in episodes for a in ep["actions"]], dtype=np.int64)
        old_log_probs = torch.as_tensor(
            [x for ep in episodes for x in ep["old_log_probs"]],
            dtype=torch.float32, device=self.device,
        )
        advantages = torch.as_tensor(
            np.concatenate([ep["advantages"] for ep in episodes]),
            dtype=torch.float32, device=self.device,
        )
        returns = torch.as_tensor(
            np.concatenate([ep["returns"] for ep in episodes]),
            dtype=torch.float32, device=self.device,
        )
        if len(observations) == 0:
            raise RuntimeError("PPO rollout contained no decisions")
        print("[PPO-DEBUG] _update before _stack_observations", flush=True)
        batch = _stack_observations(observations, self.device)
        print("[PPO-DEBUG] _update after _stack_observations", flush=True)
        action_tensor = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        print("[PPO-DEBUG] _update after action tensor", flush=True)

        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        print("[PPO-DEBUG] _update before model.train()", flush=True)
        self.model.train()
        print("[PPO-DEBUG] _update after model.train()", flush=True)
        policy_losses, value_losses, entropies, clip_fractions = [], [], [], []
        n = len(actions)
        print(f"[PPO-DEBUG] _update prepared n={n}, minibatch_size={self.config.minibatch_size}", flush=True)
        for epoch in range(self.config.update_epochs):
            print(f"[PPO-DEBUG] _update epoch {epoch + 1}/{self.config.update_epochs}: before permutation", flush=True)
            indices = np.random.permutation(n)
            print(f"[PPO-DEBUG] _update epoch {epoch + 1}: after permutation", flush=True)
            for start in range(0, n, self.config.minibatch_size):
                print(f"[PPO-DEBUG] minibatch start={start}: before index tensor", flush=True)
                mb_indices = indices[start:start + self.config.minibatch_size]
                mb = torch.as_tensor(
                    mb_indices,
                    dtype=torch.long, device=self.device,
                )
                print(f"[PPO-DEBUG] minibatch start={start}: after index tensor shape={tuple(mb.shape)}", flush=True)

                print(f"[PPO-DEBUG] minibatch start={start}: before batch index_selects", flush=True)
                mb_batch = {key: value.index_select(0, mb) for key, value in batch.items()}
                print(f"[PPO-DEBUG] minibatch start={start}: after batch index_selects", flush=True)

                print(f"[PPO-DEBUG] minibatch start={start}: before action index_select", flush=True)
                mb_actions = action_tensor.index_select(0, mb)
                print(f"[PPO-DEBUG] minibatch start={start}: after action index_select", flush=True)

                print(f"[PPO-DEBUG] minibatch start={start}: before model.evaluate_actions", flush=True)
                new_log_probs, entropy, new_values = self.model.evaluate_actions(
                    mb_batch, mb_actions
                )
                print(
                    f"[PPO-DEBUG] minibatch start={start}: after evaluate_actions "
                    f"(log_probs={tuple(new_log_probs.shape)}, entropy={tuple(entropy.shape)}, "
                    f"values={tuple(new_values.shape)})",
                    flush=True,
                )

                print(f"[PPO-DEBUG] minibatch start={start}: before PPO loss calculations", flush=True)
                old_mb_log_probs = old_log_probs.index_select(0, mb)
                log_ratio = new_log_probs - old_mb_log_probs
                ratio = log_ratio.exp()
                mb_advantages = advantages.index_select(0, mb)
                mb_returns = returns.index_select(0, mb)
                pg_loss_1 = -mb_advantages * ratio
                pg_loss_2 = -mb_advantages * torch.clamp(
                    ratio, 1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef
                )
                policy_loss = torch.maximum(pg_loss_1, pg_loss_2).mean()
                value_loss = 0.5 * (new_values - mb_returns).pow(2).mean()
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
                )
                print("[PPO-DEBUG] after PPO loss calculations", flush=True)

                print("[PPO-DEBUG] before optimizer.zero_grad", flush=True)
                self.optimizer.zero_grad(set_to_none=True)
                print("[PPO-DEBUG] after optimizer.zero_grad", flush=True)

                print("[PPO-DEBUG] before loss.backward", flush=True)
                loss.backward()
                print("[PPO-DEBUG] after loss.backward", flush=True)

                print("[PPO-DEBUG] before clip_grad_norm_", flush=True)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                print("[PPO-DEBUG] after clip_grad_norm_", flush=True)

                print("[PPO-DEBUG] before optimizer.step", flush=True)
                self.optimizer.step()
                print("[PPO-DEBUG] after optimizer.step", flush=True)

                print("[PPO-DEBUG] before clip_fraction calculation", flush=True)
                with torch.no_grad():
                    clip_fraction = ((ratio - 1.0).abs() > self.config.clip_coef).float().mean()
                print("[PPO-DEBUG] after clip_fraction calculation", flush=True)

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                clip_fractions.append(float(clip_fraction.item()))
                print("[PPO-DEBUG] minibatch metrics appended", flush=True)

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clip_fractions)),
            "transitions": float(n),
        }

    def train(self, *, total_games: int | None = None, seed_start: int | None = None):
        total_games = int(self.config.total_games if total_games is None else total_games)
        seed_start = int(self.config.seed_start if seed_start is None else seed_start)
        if total_games <= 0:
            raise ValueError("total_games must be positive")

        first_seed = seed_start + self.games_trained
        print("[DEBUG] Before _make_env()", flush=True)
        env = self._make_env(first_seed)
        print("[DEBUG] After _make_env()", flush=True)

        observation = env.obs
        print("[DEBUG] Initial observation retrieved", flush=True)
        history: list[dict[str, Any]] = []
        try:
            while self.games_trained < total_games:
                batch_episodes = []
                batch_count = min(self.config.games_per_update, total_games - self.games_trained)
                print(f"[PPO-DEBUG] train batch begins: batch_count={batch_count}", flush=True)
                for batch_index in range(batch_count):
                    seed = seed_start + self.games_trained
                    print(
                        f"[PPO-DEBUG] before _collect_episode: "
                        f"batch_index={batch_index}, seed={seed}",
                        flush=True,
                    )
                    episode, observation = self._collect_episode(env, observation, seed)
                    print(
                        f"[PPO-DEBUG] after _collect_episode: "
                        f"outcome={episode['outcome']}, decisions={episode['decisions']}",
                        flush=True,
                    )

                    print("[PPO-DEBUG] before batch_episodes.append", flush=True)
                    batch_episodes.append(episode)
                    print("[PPO-DEBUG] after batch_episodes.append", flush=True)

                    self.games_trained += 1
                    print(f"[PPO-DEBUG] games_trained now {self.games_trained}", flush=True)

                    # Intentionally preserve the original reset behavior for this test.
                    # This tells us whether resetting immediately after a completed
                    # duel (even after the final requested game) triggers the abort.
                    reset_seed = seed_start + self.games_trained
                    print(f"[PPO-DEBUG] BEFORE env.reset(seed={reset_seed})", flush=True)
                    observation = env.reset(seed=reset_seed)
                    print("[PPO-DEBUG] AFTER env.reset", flush=True)

                print("[PPO-DEBUG] before _update", flush=True)
                metrics = self._update(batch_episodes)
                print("[PPO-DEBUG] after _update", flush=True)
                self.update_count += 1
                wins = sum(ep["outcome"] == "win" for ep in batch_episodes)
                losses = sum(ep["outcome"] == "loss" for ep in batch_episodes)
                unknown = sum(ep["outcome"] == "unknown" for ep in batch_episodes)
                incomplete = sum(ep["outcome"] == "incomplete" for ep in batch_episodes)
                row = {
                    "update": self.update_count,
                    "games_trained": self.games_trained,
                    "wins": wins,
                    "losses": losses,
                    "unknown": unknown,
                    "incomplete": incomplete,
                    "win_rate": wins / max(1, wins + losses),
                    "average_decisions": float(np.mean([ep["decisions"] for ep in batch_episodes])),
                    **metrics,
                }
                print("[PPO-DEBUG] before history.append", flush=True)
                history.append(row)
                print("[PPO-DEBUG] after history.append", flush=True)

                print("[PPO-DEBUG] BEFORE save_checkpoint latest.pt", flush=True)
                self.save_checkpoint("latest.pt")
                print("[PPO-DEBUG] AFTER save_checkpoint latest.pt", flush=True)
                if self.config.checkpoint_every > 0 and self.update_count % self.config.checkpoint_every == 0:
                    checkpoint_name = f"checkpoint_{self.update_count:05d}.pt"
                    print(f"[PPO-DEBUG] BEFORE save_checkpoint {checkpoint_name}", flush=True)
                    self.save_checkpoint(checkpoint_name)
                    print(f"[PPO-DEBUG] AFTER save_checkpoint {checkpoint_name}", flush=True)
                print("[PPO-DEBUG] update row: " + json.dumps(row), flush=True)
        finally:
            print("[PPO-DEBUG] BEFORE env.close()", flush=True)
            env.close()
            print("[PPO-DEBUG] AFTER env.close()", flush=True)

        print("[PPO-DEBUG] before training_log.json handling", flush=True)
        history_path = self.output_dir / "training_log.json"
        existing = []
        if history_path.exists():
            try:
                existing = json.loads(history_path.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        print("[PPO-DEBUG] before writing training_log.json", flush=True)
        history_path.write_text(json.dumps(existing + history, indent=2), encoding="utf-8")
        print("[PPO-DEBUG] after writing training_log.json", flush=True)
        print("[PPO-DEBUG] train returning history", flush=True)
        return history
