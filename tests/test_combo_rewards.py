from types import SimpleNamespace

import pytest

from ygo_ai.combo_rewards import (
    COMBO_REWARD,
    FAIRY_TAIL_COMBO,
    WRONG_ACTION_PENALTY,
    FairyTailComboTracker,
)


def action(act, card, *, msg="SELECT_IDLECMD", effect=0):
    return SimpleNamespace(
        act_name=act,
        card_id=card,
        msg_name=msg,
        effect_id=effect,
    )


def test_tracker_waits_until_regulus_is_legal():
    tracker = FairyTailComboTracker()
    assert tracker.score([action("Activate", "34041788")], 0) == 0.0
    assert tracker.armed is False
    assert tracker.score([action("Activate", "96228804", effect=2)], 0) == COMBO_REWARD
    assert tracker.armed is True
    assert tracker.steps_completed == 1


def test_tracker_rewards_only_exact_next_action_and_does_not_advance_on_error():
    tracker = FairyTailComboTracker()
    regulus = action("Activate", "96228804", effect=2)
    assert tracker.score([regulus], 0) == COMBO_REWARD

    spenta = action("Activate", "42544773")
    empire = action("Activate", "34041788")
    assert tracker.score([spenta, empire], 0) == WRONG_ACTION_PENALTY
    assert tracker.next_step == 1
    assert tracker.score([spenta, empire], 1) == COMBO_REWARD
    assert tracker.next_step == 2


def test_later_combo_action_is_penalized_as_out_of_order():
    tracker = FairyTailComboTracker()
    assert tracker.score([action("Activate", "96228804", effect=2)], 0) == COMBO_REWARD
    assert tracker.score([action("SpSummon", "34755994")], 0) == WRONG_ACTION_PENALTY
    assert tracker.out_of_order_actions == 1
    assert tracker.next_step == 1


def test_prompt_actions_are_not_scored():
    tracker = FairyTailComboTracker()
    prompt = action("Activate", "96228804", msg="SELECT_CHAIN", effect=2)
    assert tracker.score([prompt], 0) == 0.0
    assert tracker.armed is False


def test_regulus_effect_id_is_part_of_match():
    tracker = FairyTailComboTracker()
    assert tracker.score([action("Activate", "96228804", effect=1)], 0) == 0.0
    assert tracker.armed is False


def test_tracker_stops_scoring_after_full_combo():
    tracker = FairyTailComboTracker()
    for step in FAIRY_TAIL_COMBO:
        current = action(step["act"], step["card"], effect=step.get("effect_id", 0))
        assert tracker.score([current], 0) == COMBO_REWARD
    assert tracker.completed is True
    assert tracker.steps_completed == len(FAIRY_TAIL_COMBO)
    assert tracker.score([action("Activate", "99999999")], 0) == 0.0
