from types import SimpleNamespace

from ygo_ai.combo_rewards import (
    CARD_IDS,
    END_BOARD_REWARD_VALUES,
    ComboTracker,
    EndboardRewardTracker,
)
from ygo_ai.combos import FAIRY_TAIL_COMBO


def card(card_id, location, *, owner="me", position="face-up attack"):
    return SimpleNamespace(
        card_id=card_id,
        location=location,
        owner=owner,
        position=position,
    )


def action(act, card_id, *, msg="SELECT_IDLECMD", effect=0):
    return SimpleNamespace(
        act_name=act,
        card_id=card_id,
        msg_name=msg,
        effect_id=effect,
    )


def test_combo_tracker_keeps_progress_without_reward_or_penalty():
    tracker = ComboTracker()
    regulus = action("Activate", "96228804", effect=2)

    assert tracker.score([regulus], 0) == 0.0
    assert tracker.next_step == 1
    assert tracker.steps_completed == 1

    spenta = action("Activate", "42544773")
    empire = action("Activate", "34041788")
    assert tracker.score([spenta, empire], 0) == 0.0
    assert tracker.next_step == 1
    assert tracker.wrong_actions == 1

    assert tracker.score([spenta, empire], 1) == 0.0
    assert tracker.next_step == 2


def test_combo_tracker_progress_vector_still_tracks_the_demonstrated_route():
    tracker = ComboTracker()
    assert tracker.progress_vector().argmax() == 0

    first = FAIRY_TAIL_COMBO[0]
    tracker.score(
        [action(first["act"], first["card"], effect=first.get("effect_id", 0))],
        0,
    )
    assert tracker.progress_vector().argmax() == 1

    for step in FAIRY_TAIL_COMBO[1:]:
        tracker.score(
            [action(step["act"], step["card"], effect=step.get("effect_id", 0))],
            0,
        )

    assert tracker.completed
    assert tracker.progress_vector().argmax() == len(FAIRY_TAIL_COMBO)


def test_endboard_rewards_are_awarded_from_actual_board_state_once():
    tracker = EndboardRewardTracker()
    cards = [
        card(CARD_IDS["verethragna"], "Main Monster Zone"),
        card(CARD_IDS["savage"], "Main Monster Zone"),
        card(CARD_IDS["weaver"], "Main Monster Zone"),
        card(CARD_IDS["teller"], "Main Monster Zone"),
        card(CARD_IDS["ball"], "Spell & Trap Zone"),
        card(CARD_IDS["luna"], "Main Monster Zone"),
        card(CARD_IDS["snow"], "Graveyard", position=None),
        card(
            CARD_IDS["super_poly"],
            "Spell & Trap Zone",
            position="face-down defense",
        ),
    ]

    events = tracker.observe(cards, [])
    expected = {
        "verethragna": 0.1,
        "savage": 0.2,
        "weaver": 0.1,
        "teller": 0.01,
        "ball": 0.05,
        "luna": 0.01,
        "snow_in_gy": 0.01,
        "super_poly_set": 0.1,
    }
    assert events == expected
    assert tracker.observe(cards, []) == {}


def test_opponent_cards_do_not_count_as_our_endboard():
    tracker = EndboardRewardTracker()
    cards = [
        card(CARD_IDS["savage"], "Main Monster Zone", owner="oppo"),
        card(CARD_IDS["snow"], "Graveyard", owner="oppo", position=None),
    ]
    assert tracker.observe(cards, []) == {}


def test_face_down_monster_does_not_count_as_established_piece():
    tracker = EndboardRewardTracker()
    cards = [
        card(CARD_IDS["savage"], "Main Monster Zone", position="face-down defense"),
    ]
    assert tracker.observe(cards, []) == {}


def test_super_poly_prince_to_teller_bonus_requires_the_teller_trigger_signal():
    tracker = EndboardRewardTracker()
    tracker.note_selected_action(action("Activate", CARD_IDS["super_poly"]))

    teller = card(CARD_IDS["teller"], "Main Monster Zone")
    teller_trigger = action(
        "Activate",
        CARD_IDS["teller"],
        msg="SELECT_CHAIN",
    )

    events = tracker.observe([teller], [teller_trigger])
    assert events == {
        "teller": END_BOARD_REWARD_VALUES["teller"],
        "super_poly_prince_to_teller": 3.0,
    }
    assert not tracker.super_poly_pending


def test_super_poly_without_prince_trigger_does_not_get_bonus():
    tracker = EndboardRewardTracker()
    tracker.note_selected_action(action("Activate", CARD_IDS["super_poly"]))

    teller = card(CARD_IDS["teller"], "Main Monster Zone")
    ordinary_idle_action = action("Activate", "34041788")
    events = tracker.observe([teller], [ordinary_idle_action])

    assert events == {"teller": END_BOARD_REWARD_VALUES["teller"]}
    assert not tracker.super_poly_pending


def test_super_poly_activation_must_precede_teller_trigger():
    tracker = EndboardRewardTracker()
    teller = card(CARD_IDS["teller"], "Main Monster Zone")
    teller_trigger = action("Activate", CARD_IDS["teller"], msg="SELECT_CHAIN")

    assert tracker.observe([teller], [teller_trigger]) == {
        "teller": END_BOARD_REWARD_VALUES["teller"]
    }
    assert "super_poly_prince_to_teller" not in tracker.awarded


def test_win_reward_is_two_and_loss_or_draw_has_no_penalty():
    tracker = EndboardRewardTracker()

    assert tracker.finish(winner=0, ai_player=0) == 2.0
    assert tracker.finish(winner=0, ai_player=0) == 0.0

    loser = EndboardRewardTracker()
    assert loser.finish(winner=1, ai_player=0) == 0.0

    draw = EndboardRewardTracker()
    assert draw.finish(winner=None, ai_player=0) == 0.0



def test_boss_leaving_field_is_penalized_once_per_departure():
    tracker = EndboardRewardTracker()
    bosses = [
        card(CARD_IDS["verethragna"], "Main Monster Zone"),
        card(CARD_IDS["savage"], "Main Monster Zone"),
        card(CARD_IDS["weaver"], "Main Monster Zone"),
        card(CARD_IDS["teller"], "Main Monster Zone"),
    ]

    # Establish the baseline while all four bosses are present.
    assert tracker.observe(bosses, []) == {}

    # Removing Savage and Teller from the field triggers their penalties.
    remaining = [
        card(CARD_IDS["verethragna"], "Main Monster Zone"),
        card(CARD_IDS["weaver"], "Main Monster Zone"),
    ]
    assert tracker.observe(remaining, []) == {
        "savage_leaves_field": -0.05,
        "teller_leaves_field": -0.05,
    }

    # No repeated penalty while they remain absent.
    assert tracker.observe(remaining, []) == {}


def test_set_summon_penalty_only_applies_to_face_down_monster_set():
    tracker = EndboardRewardTracker()

    monster_set = action("MSet", "12345678")
    assert tracker.note_selected_action(monster_set) == {"set_summon": -1.0}

    spell_trap_set = action("Set", "87654321")
    assert tracker.note_selected_action(spell_trap_set) == {}


def test_updated_reward_values_are_used():
    assert END_BOARD_REWARD_VALUES["savage"] == 0.2
    assert END_BOARD_REWARD_VALUES["super_poly_prince_to_teller"] == 3.0
    assert END_BOARD_REWARD_VALUES["verethragna_leaves_field"] == -0.05
    assert END_BOARD_REWARD_VALUES["savage_leaves_field"] == -0.05
    assert END_BOARD_REWARD_VALUES["weaver_leaves_field"] == -0.05
    assert END_BOARD_REWARD_VALUES["teller_leaves_field"] == -0.05
    assert END_BOARD_REWARD_VALUES["set_summon"] == -1.0
