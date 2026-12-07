from types import SimpleNamespace

import numpy as np
import pytest

from ygo_ai.rewards import (
    FAIRY_TAIL_BALL_ADDITIONAL_TURN_REWARD,
    FAIRY_TAIL_BALL_ACTIVATION_REWARD,
    FAIRY_TAIL_BALL_ID,
    FAIRY_TAIL_BALL_DIRECT_ATTACK_BONUS,
    FAIRY_TAIL_BALL_SEARCH_ACTIVATION_REWARD,
    FAIRY_TAIL_BALL_SEARCH_REWARD,
    NORMAL_SUMMON_REWARD,
    NORMAL_SUMMONED_MONSTER_EFFECT_REWARD,
    SET_MONSTER_PENALTY,
    MONSTER_END_OF_TURN_REWARD,
    TELLER_ADDITIONAL_TURN_REWARD,
    TELLER_OF_FAIRY_TAILS_ID,
    TELLER_SUMMON_REWARD,
    WICCAT_SUMMON_REWARD,
    FAIRY_TAIL_WICCAT_ID,
    FairyTailRewardTracker,
    decode_selected_action,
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



def test_normal_summon_and_its_monster_effect_are_rewarded(tracker):
    monster_id = "12345678"
    tracker.reset(observation([]))

    # A selected Normal Summon is rewarded only once the monster appears.
    reward, events = tracker.step(
        observation([card(monster_id)]),
        selected_action={"act": 4, "card_id": monster_id},
    )
    assert NORMAL_SUMMON_REWARD > 0
    assert reward == pytest.approx(NORMAL_SUMMON_REWARD)
    assert reward > 0
    assert events["normal_summon"] == 1

    # Activating that same monster's effect later in the turn earns +0.10.
    reward, events = tracker.step(
        observation([card(monster_id)]),
        selected_action={"act": 8, "card_id": monster_id},
    )
    assert reward == pytest.approx(NORMAL_SUMMONED_MONSTER_EFFECT_REWARD)
    assert events["normal_summoned_monster_effect"] == 1


def test_negated_normal_summon_is_not_rewarded(tracker):
    monster_id = "12345678"
    tracker.reset(observation([]))
    reward, events = tracker.step(
        observation([]),
        selected_action={"act": 4, "card_id": monster_id},
    )
    assert reward == 0.0
    assert events["normal_summon"] == 0


def test_setting_a_monster_is_penalized(tracker):
    tracker.reset(observation([]))
    reward, events = tracker.step(
        observation([]),
        selected_action={"act": 5, "card_id": "12345678"},
    )
    assert SET_MONSTER_PENALTY < 0
    assert reward == pytest.approx(SET_MONSTER_PENALTY)
    assert reward < 0
    assert events["set_monster"] == 1


def test_first_fairy_tail_ball_move_from_deck_to_hand_is_rewarded(tracker):
    tracker.reset(observation([
        card(FAIRY_TAIL_BALL_ID, location="Deck", position="face-down")
    ]))

    reward, events = tracker.step(observation([
        card(FAIRY_TAIL_BALL_ID, location="Hand", position="face-up")
    ]))
    assert reward == pytest.approx(FAIRY_TAIL_BALL_SEARCH_REWARD)
    assert events["search_fairy_tail_ball"] == 1

    # Later copies/searches do not farm the one-time reward.
    reward, events = tracker.step(observation([
        card(FAIRY_TAIL_BALL_ID, location="Hand", position="face-up")
    ]))
    assert reward == 0.0
    assert events["search_fairy_tail_ball"] == 0


def test_normal_draw_of_fairy_tail_ball_is_not_counted_as_search(tracker):
    tracker.reset(observation([
        card(FAIRY_TAIL_BALL_ID, location="Deck", position="face-down")
    ]))
    reward, events = tracker.step(observation([
        card(FAIRY_TAIL_BALL_ID, location="Hand", position="face-up")
    ], phase=0))
    assert reward == 0.0
    assert events["search_fairy_tail_ball"] == 0


def test_activating_face_up_fairy_tail_ball_for_its_effect_is_rewarded(tracker):
    face_up = card(
        FAIRY_TAIL_BALL_ID,
        location="Spell & Trap Zone",
        position="face-up",
    )
    tracker.reset(observation([face_up]))
    reward, events = tracker.step(
        observation([face_up]),
        selected_action={"act": 8, "card_id": FAIRY_TAIL_BALL_ID},
    )
    assert reward == pytest.approx(FAIRY_TAIL_BALL_SEARCH_ACTIVATION_REWARD)
    assert events["activate_fairy_tail_ball_search"] == 1


def test_direct_attack_with_fairy_tail_ball_gets_additional_bonus(tracker):
    face_up = card(
        FAIRY_TAIL_BALL_ID,
        location="Spell & Trap Zone",
        position="face-up",
    )
    tracker.reset(observation([face_up]))
    battle_events = np.asarray([[1500, 0, 0, 0, 0]], dtype=np.int32)
    reward, events = tracker.step(
        observation([face_up]),
        selected_action={"act": 7, "card_id": "12345678"},
        battle_events=battle_events,
        battle_event_count=np.asarray([1]),
    )
    assert reward == pytest.approx(FAIRY_TAIL_BALL_DIRECT_ATTACK_BONUS)
    assert events["fairy_tail_ball_direct_attack"] == 1



def test_decode_selected_action_reads_action_type_and_card_id(monkeypatch):
    from ygoenv import decoding

    monkeypatch.setattr(decoding, "get_code_list", lambda: ["12345678"])
    actions = np.zeros((1, 99, 12), dtype=np.uint8)
    actions[0, 3] = [1, 0, 1, 1, 4, 0, 0, 0, 0, 0, 0, 0]

    result = decode_selected_action({"actions_": actions}, 3)
    assert result == {"act": 4, "card_id": "12345678"}


def test_compact_card_decoder_reads_hand_and_monster_zone(monkeypatch):
    from ygoenv import decoding

    monkeypatch.setattr(decoding, "get_code_list", lambda: ["12345678"])
    cards_raw = np.zeros((1, 160, 54), dtype=np.uint8)
    # Code-list index 1, Main Monster Zone, owned by us, face-up attack.
    cards_raw[0, 0, :6] = [0, 1, 3, 0, 0, 1]
    # Same card in Hand in a second observation slot.
    cards_raw[0, 1, :6] = [0, 1, 2, 0, 0, 1]

    decoded = FairyTailRewardTracker._decode_cards({"cards_": cards_raw})
    assert [(item.card_id, item.location, item.owner) for item in decoded] == [
        ("12345678", "Main Monster Zone", "me"),
        ("12345678", "Hand", "me"),
    ]
