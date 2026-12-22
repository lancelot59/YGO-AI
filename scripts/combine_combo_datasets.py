"""Combine scripted combo demonstrations into one padded, weighted dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ygo_ai.behavior_cloning import OBSERVATION_FIELDS
from ygo_ai.combos import ComboSpec


AUXILIARY_FIELDS = ("action_index", "step_index", "seed")


def load_source(dataset_path: str, spec_path: str, repeat: int):
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    spec = ComboSpec.from_file(spec_path)
    with np.load(dataset_path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in (*OBSERVATION_FIELDS, *AUXILIARY_FIELDS)}
        metadata = json.loads(str(archive["metadata"].item()))

    if len(data["action_index"]) == 0:
        raise ValueError(f"dataset is empty: {dataset_path}")
    if data["combo_progress"].ndim != 2:
        raise ValueError(f"{dataset_path}: combo_progress must be rank 2")
    if data["combo_progress"].shape[1] != spec.progress_size:
        raise ValueError(
            f"{dataset_path}: progress width {data['combo_progress'].shape[1]} "
            f"does not match {spec.name} spec width {spec.progress_size}"
        )
    recorded_name = metadata.get("combo_name")
    if recorded_name and recorded_name != spec.name:
        raise ValueError(
            f"{dataset_path}: metadata names {recorded_name!r}, "
            f"but supplied spec is {spec.name!r}"
        )
    count = len(data["action_index"])
    if any(len(data[key]) != count for key in (*OBSERVATION_FIELDS, *AUXILIARY_FIELDS)):
        raise ValueError(f"{dataset_path}: arrays have inconsistent row counts")
    if not np.all(data["action_mask"][np.arange(count), data["action_index"]]):
        raise ValueError(f"{dataset_path}: contains an illegal labelled action")
    return spec, data, repeat


def combine(sources):
    if len(sources) < 2:
        raise ValueError("provide at least two --dataset/--spec pairs")

    progress_width = 0
    # Combo progress is deliberately omitted from policy input. The route
    # used by a demonstration must not be supplied as an oracle at inference.
    offsets = [0 for _ in sources]

    # All raw observation tensors must have identical shapes across routes.
    for field in ("cards", "global_state", "history", "actions", "action_mask"):
        expected = sources[0][1][field].shape[1:]
        for _, data, _ in sources[1:]:
            if data[field].shape[1:] != expected:
                raise ValueError(
                    f"incompatible {field} shapes: {expected} vs {data[field].shape[1:]}"
                )

    combined = {field: [] for field in (*OBSERVATION_FIELDS, *AUXILIARY_FIELDS)}
    layout = []
    next_seed = 0

    for (spec, data, repeat), progress_offset in zip(sources, offsets):
        progress = np.zeros((len(data["combo_progress"]), 0), dtype=np.float32)
        start = end = 0

        # Remap each source's seed IDs into a disjoint range. This keeps all
        # demonstrations from a single source game together in validation splits.
        unique_seeds = np.unique(data["seed"])
        seed_map = {int(old): next_seed + i for i, old in enumerate(unique_seeds)}
        remapped_seeds = np.asarray([seed_map[int(value)] for value in data["seed"]], dtype=np.int64)
        next_seed += len(unique_seeds)

        for field in OBSERVATION_FIELDS:
            values = progress if field == "combo_progress" else data[field]
            combined[field].append(np.concatenate([values] * repeat, axis=0))
        combined["action_index"].append(np.tile(data["action_index"], repeat))
        combined["step_index"].append(np.tile(data["step_index"], repeat))
        combined["seed"].append(np.tile(remapped_seeds, repeat))
        layout.append({
            "name": spec.name,
            "progress_start": start,
            "progress_end": end,
            "source_progress_size": spec.progress_size,
            "repeat": repeat,
            "source_examples": len(data["action_index"]),
            "weighted_examples": len(data["action_index"]) * repeat,
            "combo_spec": spec.to_dict(),
        })

    result = {key: np.concatenate(parts, axis=0) for key, parts in combined.items()}
    # A final shuffle avoids ordering all examples by combo; training still
    # performs its own epoch-level shuffle.
    rng = np.random.default_rng(42)
    permutation = rng.permutation(len(result["action_index"]))
    result = {key: value[permutation] for key, value in result.items()}

    # Identify exact same-observation states carrying different supervised
    # action labels. These are unavoidable route-choice conflicts unless the
    # opening-hand/game-state observations distinguish the routes.
    state_labels: dict[bytes, set[int]] = {}
    observation_fields = ("cards", "global_state", "history", "actions", "action_mask")
    for row_index in range(len(result["action_index"])):
        digest = hashlib.blake2b(digest_size=16)
        for field in observation_fields:
            digest.update(np.ascontiguousarray(result[field][row_index]).tobytes())
        key = digest.digest()
        state_labels.setdefault(key, set()).add(int(result["action_index"][row_index]))
    ambiguous_groups = sum(len(labels) > 1 for labels in state_labels.values())
    ambiguous_examples = sum(
        1 for row_index in range(len(result["action_index"]))
        if len(state_labels[hashlib.blake2b(
            b"".join(np.ascontiguousarray(result[field][row_index]).tobytes()
                     for field in observation_fields),
            digest_size=16,
        ).digest()]) > 1
    )

    metadata = {
        "combo_name": "combined",
        "combo_specs": [entry["combo_spec"] for entry in layout],
        "combo_progress_layout": layout,
        "progress_vector_size": progress_width,
        "route_selection_in_observation": False,
        "ambiguous_state_groups": ambiguous_groups,
        "ambiguous_state_examples": ambiguous_examples,
        "num_examples": len(result["action_index"]),
        "weighting": {entry["name"]: entry["repeat"] for entry in layout},
    }
    return result, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", action="append", required=True,
        help="source NPZ; repeat this option once per combo",
    )
    parser.add_argument(
        "--spec", action="append", required=True,
        help="matching combo JSON spec; repeat in the same order as --dataset",
    )
    parser.add_argument(
        "--repeat", action="append", type=int,
        help="integer sampling weight for each source (default 1)",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if len(args.dataset) != len(args.spec):
        parser.error("provide exactly one --spec for each --dataset")
    repeats = args.repeat or [1] * len(args.dataset)
    if len(repeats) != len(args.dataset):
        parser.error("provide exactly one --repeat per dataset, or omit --repeat")
    sources = [
        load_source(dataset, spec, repeat)
        for dataset, spec, repeat in zip(args.dataset, args.spec, repeats)
    ]
    arrays, metadata = combine(sources)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays, metadata=np.asarray(json.dumps(metadata)))
    print(json.dumps({
        "output": str(output),
        "examples": len(arrays["action_index"]),
        "progress_vector_size": metadata["progress_vector_size"],
        "ambiguous_state_groups": metadata["ambiguous_state_groups"],
        "ambiguous_state_examples": metadata["ambiguous_state_examples"],
        "combos": metadata["combo_progress_layout"],
    }, indent=2))
    if metadata["ambiguous_state_groups"]:
        print(
            "WARNING: identical policy observations have conflicting action labels. "
            "Add more diverse opening-hand demonstrations or resolve the route choice."
        )


if __name__ == "__main__":
    main()
