from types import SimpleNamespace

import numpy as np
import pytest

from ygo_ai.rewards import (
    FAIRY_TAIL_BALL_ADDITIONAL_TURN_REWARD,
    FAIRY_TAIL_BALL_ACTIVATION_REWARD,
    FAIRY_TAIL_BALL_ID,
    MONSTER_END_OF_TURN_REWARD,
    TELLER_ADDITIONAL_TURN_REWARD,
    TELLER_OF_FAIRY_TAILS_ID,
    TELLER_SUMMON_REWARD,
    WICCAT_SUMMON_REWARD,
    FAIRY_TAIL_WICCAT_ID,
    FairyTailRewardTracker,
)


def card(card_id, *, location="Main Monster Zone", position="face-up attack", owner="me"):
    return SimpleNamespace(
        card_id=card_id,
        location=location,
        position=position,
        owner=owner,
    )


def observation(cards, *, turn=1, phase=2):
    global_state = np.zeros(23, dtype=np.uint8)
    global_state[4] = turn
    global_state[5] = phase
    return {"cards_": cards, "global_": global_state}


@pytest.fixture
def tracker(monkeypatch):
    monkeypatch.setattr(
        FairyTailRewardTracker,
        "_decode_cards",
        staticmethod(lambda obs: list(obs["cards_"])),
    )
    return FairyTailRewardTracker()


def test_teller_summon_is_one_time_and_retention_is_per_turn(tracker):
    tracker.reset(observation([]))

    reward, events = tracker.step(
        observation([card(TELLER_OF_FAIRY_TAILS_ID)])
    )
    assert reward == pytest.approx(TELLER_SUMMON_REWARD)
    assert events["summon_teller"] == 1

    # Repeated decisions in the same board state do not farm rewards.
    reward, events = tracker.step(
        observation([card(TELLER_OF_FAIRY_TAILS_ID)])
    )
    assert reward == 0.0
    assert events["summon_teller"] == 0

    # First completed turn gives the one-time +0.05 survival reward.
    reward, events = tracker.step(
        observation([card(TELLER_OF_FAIRY_TAILS_ID)], turn=2, phase=0)
    )
    assert reward == pytest.approx(MONSTER_END_OF_TURN_REWARD)
    assert events["teller_survived_turn"] == 1

    # A later completed turn gives the small +0.01 maintenance reward.
    reward, events = tracker.step(
        observation([card(TELLER_OF_FAIRY_TAILS_ID)], turn=3, phase=0)
    )
    assert reward == pytest.approx(TELLER_ADDITIONAL_TURN_REWARD)
    assert events["teller_retention_turns"] == 1

    # Further decisions within that turn cannot pay the same retention again.
    reward, events = tracker.step(
        observation([card(TELLER_OF_FAIRY_TAILS_ID)], turn=3, phase=1)
    )
    assert reward == 0.0
    assert events["teller_retention_turns"] == 0


def test_wiccat_summon_and_end_of_turn_reward_are_each_once(tracker):
    tracker.reset(observation([]))
    reward, events = tracker.step(observation([card(FAIRY_TAIL_WICCAT_ID)]))
    assert reward == pytest.approx(WICCAT_SUMMON_REWARD)
    assert events["summon_wiccat"] == 1

    reward, events = tracker.step(
        observation([card(FAIRY_TAIL_WICCAT_ID)], turn=2, phase=0)
    )
    assert reward == pytest.approx(MONSTER_END_OF_TURN_REWARD)
    assert events["wiccat_survived_turn"] == 1

    reward, events = tracker.step(
        observation([card(FAIRY_TAIL_WICCAT_ID)], turn=3, phase=0)
    )
    assert reward == 0.0
    assert events["wiccat_survived_turn"] == 0


def test_fairy_tail_ball_requires_face_up_activation_and_rewards_retention(tracker):
    face_down = card(
        FAIRY_TAIL_BALL_ID,
        location="Spell & Trap Zone",
        position="face-down",
    )
    face_up = card(
        FAIRY_TAIL_BALL_ID,
        location="Spell & Trap Zone",
        position="face-up",
    )
    tracker.reset(observation([face_down]))

    reward, events = tracker.step(observation([face_up]))
    assert reward == pytest.approx(FAIRY_TAIL_BALL_ACTIVATION_REWARD)
    assert events["activate_fairy_tail_ball"] == 1

    reward, events = tracker.step(observation([face_up], turn=2, phase=0))
    assert reward == pytest.approx(FAIRY_TAIL_BALL_ADDITIONAL_TURN_REWARD)
    assert events["fairy_tail_ball_retention_turns"] == 1

    reward, events = tracker.step(observation([face_up], turn=2, phase=1))
    assert reward == 0.0
    assert events["fairy_tail_ball_retention_turns"] == 0


def test_negated_summon_without_field_presence_gets_no_reward(tracker):
    tracker.reset(observation([]))

    # If the summon is negated, the resulting observation has no monster.
    reward, events = tracker.step(observation([]))
    assert reward == 0.0
    assert events["summon_teller"] == 0
    assert events["summon_wiccat"] == 0


def test_opponent_owned_target_does_not_receive_our_summon_reward(tracker):
    tracker.reset(observation([]))
    reward, events = tracker.step(
        observation([card(TELLER_OF_FAIRY_TAILS_ID, owner="oppo")])
    )
    assert reward == 0.0
    assert events["summon_teller"] == 0
