"""Supervised pretraining from scripted Yu-Gi-Oh combo demonstrations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .policy import ActionScoringPolicy


OBSERVATION_FIELDS = (
    "cards",
    "global_state",
    "history",
    "actions",
    "action_mask",
    "combo_progress",
)


class DemonstrationRecorder:
    """Collect exact legal-action labels from a scripted combo execution."""

    def __init__(self, combo_name: str, combo_progress_size: int):
        self.combo_name = combo_name
        self.combo_progress_size = int(combo_progress_size)
        self.rows: list[dict[str, Any]] = []

    def record(
        self,
        raw_observation,
        *,
        action_index: int,
        step_index: int,
        seed: int,
    ) -> None:
        from .policy import PolicyObservation

        progress = np.zeros(self.combo_progress_size, dtype=np.float32)
        if not 0 <= step_index < self.combo_progress_size:
            raise ValueError(f"invalid combo progress index: {step_index}")
        progress[step_index] = 1.0

        state = PolicyObservation.from_raw(
            raw_observation,
            combo_progress=progress,
            combo_progress_size=self.combo_progress_size,
        )
        if not 0 <= int(action_index) < len(state.action_mask):
            raise IndexError(f"action index out of range: {action_index}")
        if not state.action_mask[int(action_index)]:
            raise ValueError("script attempted to label an illegal action")

        row = {field: getattr(state, field) for field in OBSERVATION_FIELDS}
        row.update(
            action_index=np.int64(action_index),
            step_index=np.int64(step_index),
            seed=np.int64(seed),
        )
        self.rows.append(row)

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        if not self.rows:
            raise RuntimeError("no demonstrations were recorded")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            field: np.stack([row[field] for row in self.rows])
            for field in OBSERVATION_FIELDS
        }
        arrays.update(
            action_index=np.asarray([row["action_index"] for row in self.rows], dtype=np.int64),
            step_index=np.asarray([row["step_index"] for row in self.rows], dtype=np.int64),
            seed=np.asarray([row["seed"] for row in self.rows], dtype=np.int64),
            metadata=np.asarray(json.dumps({
                "combo_name": self.combo_name,
                "num_examples": len(self.rows),
                **(metadata or {}),
            })),
        )
        np.savez_compressed(output, **arrays)
        return output


@dataclass
class BehaviorCloningConfig:
    learning_rate: float = 1e-3
    batch_size: int = 64
    epochs: int = 150
    patience: int = 15
    validation_fraction: float = 0.2
    weight_decay: float = 1e-5
    seed: int = 42


def _tensor_batch(data: dict[str, np.ndarray], indices: np.ndarray, device):
    return {
        "cards": torch.as_tensor(data["cards"][indices], dtype=torch.float32, device=device) / 255.0,
        "global_state": torch.as_tensor(data["global_state"][indices], dtype=torch.float32, device=device) / 255.0,
        "history": torch.as_tensor(data["history"][indices], dtype=torch.float32, device=device) / 255.0,
        "actions": torch.as_tensor(data["actions"][indices], dtype=torch.float32, device=device) / 255.0,
        "action_mask": torch.as_tensor(data["action_mask"][indices], dtype=torch.bool, device=device),
        "combo_progress": torch.as_tensor(data["combo_progress"][indices], dtype=torch.float32, device=device),
    }


def _split_indices(data: dict[str, np.ndarray], fraction: float, seed: int):
    count = len(data["action_index"])
    if count < 2 or fraction <= 0:
        indices = np.arange(count)
        return indices, indices

    rng = np.random.default_rng(seed)
    unique_seeds = np.unique(data["seed"])
    if len(unique_seeds) > 1:
        shuffled = rng.permutation(unique_seeds)
        val_seed_count = max(1, int(round(len(unique_seeds) * fraction)))
        val_seeds = set(shuffled[:val_seed_count].tolist())
        val_mask = np.asarray([value in val_seeds for value in data["seed"]])
        train_indices = np.flatnonzero(~val_mask)
        val_indices = np.flatnonzero(val_mask)
        if len(train_indices) and len(val_indices):
            return train_indices, val_indices

    indices = rng.permutation(count)
    val_count = min(count - 1, max(1, int(round(count * fraction))))
    return indices[val_count:], indices[:val_count]


def _evaluate(model, data, indices, device, batch_size):
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            batch = _tensor_batch(data, batch_indices, device)
            labels = torch.as_tensor(
                data["action_index"][batch_indices],
                dtype=torch.long,
                device=device,
            )
            logits, _ = model(**batch)
            loss = nn.functional.cross_entropy(logits, labels, reduction="sum")
            total_loss += float(loss.item())
            correct += int((logits.argmax(dim=-1) == labels).sum().item())
            count += len(batch_indices)
    return total_loss / max(1, count), correct / max(1, count)


def train_behavior_cloning(
    dataset_path: str | Path,
    output_path: str | Path,
    *,
    config: BehaviorCloningConfig | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    config = config or BehaviorCloningConfig()
    if config.epochs <= 0 or config.batch_size <= 0 or config.patience <= 0:
        raise ValueError("epochs, batch_size, and patience must be positive")

    with np.load(dataset_path, allow_pickle=False) as archive:
        data = {field: archive[field].copy() for field in OBSERVATION_FIELDS}
        data["action_index"] = archive["action_index"].copy()
        data["step_index"] = archive["step_index"].copy()
        data["seed"] = archive["seed"].copy()
        metadata = json.loads(str(archive["metadata"].item()))

    count = len(data["action_index"])
    if count == 0:
        raise ValueError("demonstration dataset is empty")
    if not np.all(data["action_mask"][np.arange(count), data["action_index"]]):
        raise ValueError("dataset contains a labelled action that is masked as illegal")
    if data["combo_progress"].ndim != 2:
        raise ValueError("combo_progress must be a rank-2 array")
    if metadata.get("combo_spec"):
        from .combos import ComboSpec
        spec = ComboSpec.from_dict(metadata["combo_spec"])
        if spec.progress_size != data["combo_progress"].shape[-1]:
            raise ValueError(
                "demonstration combo_progress width does not match combo specification"
            )

    device_obj = torch.device(device)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    model = ActionScoringPolicy(
        card_shape=tuple(data["cards"].shape[1:]),
        global_size=int(data["global_state"].shape[-1]),
        history_shape=tuple(data["history"].shape[1:]),
        action_shape=tuple(data["actions"].shape[1:]),
        combo_progress_size=int(data["combo_progress"].shape[-1]),
    ).to(device_obj)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    train_indices, val_indices = _split_indices(
        data, config.validation_fraction, config.seed
    )
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        shuffled = np.random.permutation(train_indices)
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0

        for start in range(0, len(shuffled), config.batch_size):
            batch_indices = shuffled[start : start + config.batch_size]
            batch = _tensor_batch(data, batch_indices, device_obj)
            labels = torch.as_tensor(
                data["action_index"][batch_indices],
                dtype=torch.long,
                device=device_obj,
            )
            logits, _ = model(**batch)
            loss = nn.functional.cross_entropy(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += float(loss.item()) * len(batch_indices)
            train_correct += int((logits.argmax(dim=-1) == labels).sum().item())
            train_count += len(batch_indices)

        train_loss = train_loss_sum / max(1, train_count)
        train_accuracy = train_correct / max(1, train_count)
        val_loss, val_accuracy = _evaluate(
            model, data, val_indices, device_obj, config.batch_size
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        })
        print(json.dumps(history[-1]))

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    shapes = {
        "card_shape": model.card_shape,
        "global_size": model.global_size,
        "history_shape": model.history_shape,
        "action_shape": model.action_shape,
        "state_hidden": model.state_hidden,
        "state_size": model.state_size,
        "combo_progress_size": model.combo_progress_size,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 3,
        "algorithm": "behavior_cloning",
        "model_state_dict": model.state_dict(),
        "model_shapes": shapes,
        "combo_name": metadata.get("combo_name", "unknown"),
        "combo_spec": metadata.get("combo_spec"),
        "combo_specs": metadata.get("combo_specs"),
        "combo_progress_layout": metadata.get("combo_progress_layout"),
        "deck": metadata.get("deck"),
        "opponent_deck": metadata.get("opponent_deck"),
        "ai_player": metadata.get("ai_player", 0),
        "opening_hand": metadata.get("opening_hand"),
        "demonstrations": count,
        "behavior_cloning_config": asdict(config),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "history": history,
    }, output)

    return {
        "checkpoint": str(output),
        "examples": count,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "final_train_accuracy": history[-1]["train_accuracy"],
        "best_validation_accuracy": max(row["validation_accuracy"] for row in history),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain a YGO policy from scripted combo demonstrations")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    config = BehaviorCloningConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
    )
    result = train_behavior_cloning(
        args.dataset, args.output, config=config, device=args.device
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
