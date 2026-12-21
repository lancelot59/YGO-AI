import json
from pathlib import Path

import numpy as np

from ygo_ai.behavior_cloning import DemonstrationRecorder
from ygo_ai.combos import ComboSpec, FAIRY_TAIL_SPEC
from ygo_ai.combo_rewards import COMBO_REWARD, ComboTracker


class Action:
    def __init__(self, act, card, msg="SELECT_IDLECMD", effect=0, phase=0):
        self.act_name = act
        self.card_id = card
        self.msg_name = msg
        self.effect_id = effect
        self.phase_id = phase


def test_combo_spec_controls_progress_vector_size_and_position():
    spec = ComboSpec(
        name="tiny_test_combo",
        steps=(
            {"act": "Activate", "card": "100"},
            {"act": "SpSummon", "card": "200"},
        ),
    )
    tracker = ComboTracker(spec)

    assert tracker.progress_vector().shape == (3,)
    assert tracker.progress_vector().argmax() == 0
    assert tracker.score([Action("Activate", "100")], 0) == COMBO_REWARD
    assert tracker.progress_vector().argmax() == 1
    assert tracker.score([Action("SpSummon", "200")], 0) == COMBO_REWARD
    assert tracker.progress_vector().argmax() == 2
    assert tracker.completed


def test_demonstration_recorder_saves_observation_and_legal_action(tmp_path):
    observation = {
        "cards_": np.zeros((1, 160, 54), dtype=np.uint8),
        "global_": np.zeros((1, 23), dtype=np.uint8),
        "h_actions_": np.zeros((1, 300, 14), dtype=np.uint8),
        "actions_": np.zeros((1, 99, 12), dtype=np.uint8),
    }
    observation["actions_"][0, 0, 0] = 1
    observation["actions_"][0, 1, 0] = 2

    recorder = DemonstrationRecorder("tiny_test_combo", combo_progress_size=3)
    recorder.record(
        observation,
        action_index=1,
        step_index=0,
        seed=123,
    )
    output = recorder.save(
        tmp_path / "demo.npz",
        metadata={"deck": "test_deck"},
    )

    with np.load(output, allow_pickle=False) as archive:
        assert archive["action_index"].tolist() == [1]
        assert archive["step_index"].tolist() == [0]
        assert archive["seed"].tolist() == [123]
        assert archive["action_mask"][0, 1]
        assert archive["combo_progress"].shape == (1, 3)
        metadata = json.loads(str(archive["metadata"].item()))
        assert metadata["combo_name"] == "tiny_test_combo"
        assert metadata["deck"] == "test_deck"


def test_demonstration_recorder_rejects_illegal_label():
    observation = {
        "cards_": np.zeros((1, 160, 54), dtype=np.uint8),
        "global_": np.zeros((1, 23), dtype=np.uint8),
        "h_actions_": np.zeros((1, 300, 14), dtype=np.uint8),
        "actions_": np.zeros((1, 99, 12), dtype=np.uint8),
    }
    observation["actions_"][0, 1, 0] = 1
    recorder = DemonstrationRecorder("tiny_test_combo", combo_progress_size=3)
    try:
        recorder.record(observation, action_index=0, step_index=0, seed=1)
    except ValueError as exc:
        assert "illegal action" in str(exc)
    else:
        raise AssertionError("expected an illegal demonstration label to fail")



def test_fairy_tail_json_spec_matches_default_policy_milestones():
    spec = ComboSpec.from_file(Path("combos/fairy_tail.json"))
    assert spec.name == FAIRY_TAIL_SPEC.name
    assert spec.progress_size == FAIRY_TAIL_SPEC.progress_size
    json_milestones = [
        (step["act"], str(step["card"]), step.get("effect_id"))
        for step in spec.steps
    ]
    policy_milestones = [
        (step["act"], str(step["card"]), step.get("effect_id"))
        for step in FAIRY_TAIL_SPEC.steps
    ]
    assert json_milestones == policy_milestones



def test_combo_tracker_supports_phase_transition_steps():
    spec = ComboSpec(
        name="phase_test_combo",
        steps=(
            {"act": "SpSummon", "card": "100"},
            {"phase_id": 512, "card": None},
            {"act": "Activate", "card": "200"},
        ),
    )
    tracker = ComboTracker(spec)

    assert tracker.score([Action("SpSummon", "100")], 0) == COMBO_REWARD
    assert tracker.score([Action("Phase", None, phase=512)], 0) == COMBO_REWARD
    assert tracker.score([Action("Activate", "200")], 0) == COMBO_REWARD
    assert tracker.completed



def test_luna_weaver_combo_spec_includes_end_phase():
    spec = ComboSpec.from_file(Path("combos/fairy_tail_luna_weaver.json"))
    assert spec.name == "fairy_tail_luna_weaver"
    assert len(spec.steps) == 15
    assert spec.steps[13]["phase_id"] == 512
    assert spec.steps[14]["card"] == "65301952"
