"""Neural policy that scores each legal action against the current duel state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .rewards import MAGISTUS_FAIRY_TAILS_COMBO

COMBO_PROGRESS_SIZE = len(MAGISTUS_FAIRY_TAILS_COMBO) + 1  # final slot represents a pending final-resolution prompt


@dataclass
class PolicyObservation:
    cards: np.ndarray
    global_state: np.ndarray
    history: np.ndarray
    actions: np.ndarray
    action_mask: np.ndarray
    combo_progress: np.ndarray | None = None

    @classmethod
    def from_raw(
        cls,
        observation: Mapping[str, np.ndarray],
        env_index: int = 0,
        combo_progress_index: int | None = None,
    ):
        required = ("cards_", "global_", "h_actions_", "actions_")
        missing = [key for key in required if key not in observation]
        if missing:
            raise KeyError(f"raw observation is missing: {', '.join(missing)}")

        def select(value, key):
            arr = np.asarray(value)
            # Batched raw observations: cards/actions/history are rank 3,
            # global state is rank 2. Unbatched observations are rank 2/rank 1.
            expected_batched_rank = 2 if key == "global_" else 3
            if arr.ndim == expected_batched_rank:
                if not 0 <= env_index < arr.shape[0]:
                    raise IndexError(f"env_index {env_index} outside batch of {arr.shape[0]}")
                return arr[env_index]
            return arr

        cards = select(observation["cards_"], "cards_")
        global_state = select(observation["global_"], "global_")
        history = select(observation["h_actions_"], "h_actions_").copy()
        actions = select(observation["actions_"], "actions_")

        # Native history rows retain the selected card ID in bytes 1-2.
        # A rare hidden-target history path has not yet been exhaustively
        # audited, so do not expose historical card identities to the policy.
        if history.ndim == 2 and history.shape[-1] >= 3:
            history[:, 1:3] = 0

        if cards.ndim != 2 or global_state.ndim != 1 or history.ndim != 2:
            raise ValueError("unexpected raw observation dimensions")
        if actions.ndim != 2 or actions.shape[-1] != 12:
            raise ValueError(f"actions_ must have shape (n_actions, 12), got {actions.shape}")
        mask = np.any(actions != 0, axis=-1)
        if not np.any(mask):
            raise RuntimeError("environment supplied no legal action candidates")

        progress = np.zeros(COMBO_PROGRESS_SIZE, dtype=np.float32)
        if combo_progress_index is not None:
            if not 0 <= combo_progress_index < COMBO_PROGRESS_SIZE:
                raise ValueError(
                    f\"combo_progress_index must be in [0, {COMBO_PROGRESS_SIZE}), got {combo_progress_index}\"
                )
            progress[combo_progress_index] = 1.0

        return cls(
            cards=np.asarray(cards, dtype=np.uint8).copy(),
            global_state=np.asarray(global_state, dtype=np.uint8).copy(),
            history=np.asarray(history, dtype=np.uint8).copy(),
            actions=np.asarray(actions, dtype=np.uint8).copy(),
            action_mask=mask.astype(np.bool_, copy=True),
            combo_progress=progress,
        )

    def as_tensors(self, device: torch.device):
        return {
            "cards": torch.as_tensor(self.cards, dtype=torch.float32, device=device).unsqueeze(0) / 255.0,
            "global_state": torch.as_tensor(self.global_state, dtype=torch.float32, device=device).unsqueeze(0) / 255.0,
            "history": torch.as_tensor(self.history, dtype=torch.float32, device=device).unsqueeze(0) / 255.0,
            "actions": torch.as_tensor(self.actions, dtype=torch.float32, device=device).unsqueeze(0) / 255.0,
            "action_mask": torch.as_tensor(self.action_mask, dtype=torch.bool, device=device).unsqueeze(0),
            "combo_progress": torch.as_tensor(
                self.combo_progress
                if self.combo_progress is not None
                else np.zeros(COMBO_PROGRESS_SIZE, dtype=np.float32),
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0),
        }


class ActionScoringPolicy(nn.Module):
    """One shared state encoder and a shared scorer for every legal action row."""

    def __init__(
        self,
        *,
        card_shape: tuple[int, int] = (160, 54),
        global_size: int = 23,
        history_shape: tuple[int, int] = (300, 14),
        action_shape: tuple[int, int] = (99, 12),
        combo_progress_size: int = COMBO_PROGRESS_SIZE,
        state_hidden: int = 128,
        state_size: int = 256,
    ) -> None:
        super().__init__()
        self.card_shape = tuple(card_shape)
        self.global_size = int(global_size)
        self.history_shape = tuple(history_shape)
        self.action_shape = tuple(action_shape)
        self.combo_progress_size = int(combo_progress_size)
        self.state_hidden = int(state_hidden)
        self.state_size = int(state_size)
        # Encode rows independently, then flatten them before the state fusion
        # layers. This keeps card/history slot order while avoiding a huge
        # first dense layer over all raw bytes.
        self.card_row_encoder = nn.Sequential(
            nn.Linear(card_shape[-1], 16),
            nn.Tanh(),
        )
        self.card_slot_encoder = nn.Sequential(
            nn.Linear(card_shape[0] * 16, 128),
            nn.Tanh(),
        )
        self.history_row_encoder = nn.Sequential(
            nn.Linear(history_shape[-1], 8),
            nn.Tanh(),
        )
        self.history_slot_encoder = nn.Sequential(
            nn.Linear(history_shape[0] * 8, 32),
            nn.Tanh(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(global_size, 32),
            nn.Tanh(),
        )
        self.combo_progress_encoder = nn.Sequential(
            nn.Linear(self.combo_progress_size, 16),
            nn.Tanh(),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(128 + 32 + 32 + 16, state_hidden),
            nn.Tanh(),
            nn.Linear(state_hidden, state_size),
            nn.Tanh(),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(action_shape[-1], 32),
            nn.Tanh(),
        )
        self.action_scorer = nn.Sequential(
            nn.Linear(state_size + 32, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(
        self, cards, global_state, history, actions, action_mask,
        combo_progress=None,
    ):
        batch = cards.shape[0]
        card_rows = self.card_row_encoder(cards)
        card_features = self.card_slot_encoder(card_rows.reshape(batch, -1))
        history_rows = self.history_row_encoder(history)
        history_features = self.history_slot_encoder(history_rows.reshape(batch, -1))
        global_features = self.global_encoder(global_state.reshape(batch, -1))
        if combo_progress is None:
            combo_progress = torch.zeros(
                (batch, self.combo_progress_size),
                dtype=cards.dtype,
                device=cards.device,
            )
        progress_features = self.combo_progress_encoder(combo_progress)
        state_features = torch.cat(
            (card_features, history_features, global_features, progress_features),
            dim=-1,
        )
        state = self.state_encoder(state_features)
        action_features = self.action_encoder(actions)
        expanded_state = state.unsqueeze(1).expand(-1, actions.shape[1], -1)
        logits = self.action_scorer(
            torch.cat((expanded_state, action_features), dim=-1)
        ).squeeze(-1)
        if not torch.all(action_mask.any(dim=-1)):
            raise ValueError("each observation must contain at least one legal action")
        logits = logits.masked_fill(~action_mask, torch.finfo(logits.dtype).min)
        value = self.value_head(state).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, observation: PolicyObservation, device: torch.device, deterministic=False):
        tensors = observation.as_tensors(device)
        logits, value = self(**tensors)
        distribution = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else distribution.sample()
        return (
            int(action.item()),
            float(distribution.log_prob(action).item()),
            float(value.item()),
        )

    def evaluate_actions(self, batch, action_indices):
        logits, values = self(**batch)
        distribution = Categorical(logits=logits)
        log_probs = distribution.log_prob(action_indices)
        entropy = distribution.entropy()
        return log_probs, entropy, values
