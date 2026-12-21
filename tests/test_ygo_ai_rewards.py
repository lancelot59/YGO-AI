from types import SimpleNamespace

import numpy as np
import pytest

from ygo_ai.rewards import (
    ATTACK_STRONGER_MONSTER_PENALTY,
    ATTACK_WEAKER_MONSTER_REWARD,
    BOSS_SPECIAL_SUMMON_REWARD,
    COMBO_STEP_REWARD,
    DIRECT_ATTACK_REWARD,
    EQUAL_STAT_ATTACK_PENALTY,
    MONSTER_SET_PENALTY,
    NON_COMBO_ACTION_PENALTY,
    MAGISTUS_FAIRY_TAILS_COMBO,
    ComboRewardTracker,
    attack_event_rewards,
    board_transition_rewards,
    terminal_reward,
)


def card(card_id, *, location="Main Monster Zone", position="face-up attack",
         owner="me", overlay=False, seq=3):
    return SimpleNamespace(
        card_id=str(card_id),
        location=location,
        position=position,
        owner=owner,
        overlay=overlay,
        seq=seq,
    )


def action(card_id, act_name, *, effect_id=0, msg_name="SELECT_IDLECMD"):
    return SimpleNamespace(
        card_id=str(card_id),
        act_name=act_name,
        effect_id=effect_id,
        msg_name=msg_name,
    )


def test_terminal_rewards_match_agreed_values():
    assert terminal_reward("win") == 5.0
    assert terminal_reward("loss") == 0.0
    assert terminal_reward("draw") == 0.0


def test_attack_rewards_match_agreed_values():
    rows = np.asarray([
        [3000, 2500, 2500, 0, 1],  # beats weaker ATK
        [2000, 2500, 2500, 0, 1],  # attacks stronger ATK
        [2500, 2500, 2500, 0, 1],  # equal
        [1500, 0, 0, 0, 0],        # direct
    ], dtype=np.int32)

    reward, events = attack_event_rewards(rows, 4)
    assert reward == pytest.approx(
        ATTACK_WEAKER_MONSTER_REWARD
        + ATTACK_STRONGER_MONSTER_PENALTY
        + EQUAL_STAT_ATTACK_PENALTY
        + DIRECT_ATTACK_REWARD
    )
    assert events == {
        "attacks_weaker": 1,
        "direct_attacks": 1,
        "attacks_stronger": 1,
        "equal_stat_attacks": 1,
    }


def test_boss_summons_are_rewarded_only_when_they_enter_our_monster_zone():
    before = [card("123")]
    after = before + [
        card("27548199"),
        card("37260677"),
        card("4026187"),
    ]

    reward, events = board_transition_rewards(before, after)
    assert reward == pytest.approx(3 * BOSS_SPECIAL_SUMMON_REWARD)
    assert events["summoned_borreload_savage_dragon"] == 1
    assert events["summoned_zoroa_verethragna"] == 1
    assert events["summoned_teller_of_fairy_tails"] == 1


def test_monster_set_reward_requires_mset_and_new_face_down_monster():
    before = [card("123")]
    after = before + [card("456", position="face-down defense")]

    reward, events = board_transition_rewards(
        before, after, action("456", "MSet")
    )
    assert reward == MONSTER_SET_PENALTY
    assert events["monster_sets"] == 1

    no_set_reward, _ = board_transition_rewards(
        before, after, action("456", "Activate")
    )
    assert no_set_reward == 0.0


def test_regulus_empire_opening_rewards_three_separate_milestones():
    tracker = ComboRewardTracker()
    before = [
        card("96228804", location="Hand"),
        card("34041788", location="Deck"),
    ]

    # 1. Activating Regulus is rewarded immediately.
    reward, events = tracker.observe(
        action("96228804", "Activate", effect_id=2), before, before
    )
    assert reward == pytest.approx(COMBO_STEP_REWARD)
    assert events["combo_steps_completed"] == 1
    assert tracker.index == 1

    # 2. The search result advances progress but is not a player-facing action.
    after_search = [
        card("96228804", location="Hand"),
        card("34041788", location="Hand"),
    ]
    prompt = action("34041788", None, msg_name="SELECT_CARD")
    reward, events = tracker.observe(prompt, after_search, before)
    assert reward == 0.0
    assert events["combo_steps_completed"] == 0
    assert tracker.index == 2

    # 3. Activating Empire from the open-board menu is rewarded.
    reward, events = tracker.observe(
        action("34041788", "Activate", effect_id=1),
        after_search,
        after_search,
    )
    assert reward == pytest.approx(COMBO_STEP_REWARD)
    assert events["combo_steps_completed"] == 1
    assert tracker.index == 3

    assert tracker.events["combo_steps_completed"] == 2


def test_empire_search_advances_progress_without_reward_and_verre_action_is_rewarded():
    tracker = ComboRewardTracker()
    opening_hand = [
        card("96228804", location="Hand"),
        card("34041788", location="Deck"),
        card("22623509", location="Deck"),
    ]

    # Complete the Regulus -> Empire search -> Empire activation opening.
    tracker.observe(action("96228804", "Activate", effect_id=2), opening_hand, opening_hand)
    with_empire = [
        card("96228804", location="Hand"),
        card("34041788", location="Hand"),
        card("22623509", location="Deck"),
    ]
    tracker.observe(
        action("34041788", None, msg_name="SELECT_CARD"),
        with_empire,
        opening_hand,
    )
    reward, _ = tracker.observe(
        action("34041788", "Activate", effect_id=1),
        with_empire,
        with_empire,
    )
    assert reward == pytest.approx(COMBO_STEP_REWARD)
    assert tracker.index == 3

    # The search milestone advances progress when Verre enters hand, without reward.
    with_verre = [
        card("96228804", location="Hand"),
        card("34041788", location="Hand"),
        card("22623509", location="Hand"),
    ]
    reward, events = tracker.observe(
        action("22623509", None, msg_name="SELECT_CARD"),
        with_verre,
        with_empire,
    )
    assert reward == 0.0
    assert events["combo_steps_completed"] == 0
    assert tracker.index == 4

    # Verre is now the next expected player-facing action, and earns reward.
    reward, events = tracker.observe(
        action("22623509", "Activate", effect_id=2),
        with_verre,
        with_verre,
    )
    assert reward == pytest.approx(COMBO_STEP_REWARD)
    assert events["combo_steps_completed"] == 1
    assert tracker.index == 5


def test_non_combo_idle_commands_receive_small_penalty():
    tracker = ComboRewardTracker()

    # Non-combo idle commands are penalized even before the combo starts.
    reward, events = tracker.observe(action("111", "Activate"), [])
    assert reward == pytest.approx(NON_COMBO_ACTION_PENALTY)
    assert events["non_combo_actions_penalized"] == 1
    assert tracker.index == 0

    # Start the combo, then take another unrelated idle action.
    reward, _ = tracker.observe(action("96228804", "Activate", effect_id=2), [])
    assert reward == pytest.approx(COMBO_STEP_REWARD)
    reward, events = tracker.observe(action("111", "Summon"), [])
    assert reward == pytest.approx(NON_COMBO_ACTION_PENALTY)
    assert events["non_combo_actions_penalized"] == 1
    assert tracker.index == 0


def test_out_of_order_combo_action_is_penalized_even_if_it_appears_later():
    tracker = ComboRewardTracker()
    tracker.observe(action("96228804", "Activate", effect_id=2), [])

    # Spenta is part of the combo, but it is not the currently expected step.
    reward, events = tracker.observe(action("42544773", "Activate", effect_id=2), [])
    assert reward == pytest.approx(NON_COMBO_ACTION_PENALTY)
    assert events["non_combo_actions_penalized"] == 1
    assert events["combo_resets"] == 1
    assert tracker.index == 0


def test_regulus_reveal_from_hand_does_not_reset_pending_empire_search():
    tracker = ComboRewardTracker()
    opening_hand = [
        card("96228804", location="Hand"),
        card("42544773", location="Hand"),
        card("34041788", location="Deck"),
    ]
    tracker.observe(
        action("96228804", "Activate", effect_id=2),
        opening_hand,
        opening_hand,
    )

    # Regulus asks us to reveal a Spellcaster already in our hand.
    reward, events = tracker.observe(
        action("42544773", None, msg_name="SELECT_CARD"),
        opening_hand,
        opening_hand,
    )
    assert reward == 0.0
    assert events["non_combo_actions_penalized"] == 0
    assert events["combo_resets"] == 0
    assert tracker.index == 1


@pytest.mark.parametrize("prompt_name", ["SELECT_EFFECTYN", "SELECT_PLACE"])
def test_empire_search_advances_without_reward_on_any_prompt(prompt_name):
    tracker = ComboRewardTracker()
    opening_hand = [
        card("96228804", location="Hand"),
        card("34041788", location="Deck"),
    ]
    tracker.observe(
        action("96228804", "Activate", effect_id=2),
        opening_hand,
        opening_hand,
    )

    # The search resolves after a non-SELECT_CARD prompt. The transition
    # advances the combo tracker, but earns no reward.
    after_search = [
        card("96228804", location="Hand"),
        card("34041788", location="Hand"),
    ]
    reward, events = tracker.observe(
        action("96228804", None, msg_name=prompt_name),
        after_search,
        opening_hand,
    )
    assert reward == 0.0
    assert events["combo_steps_completed"] == 0
    assert events["non_combo_actions_penalized"] == 0
    assert tracker.index == 2


def test_wrong_empire_search_result_is_penalized_when_wrong_card_enters_hand():
    tracker = ComboRewardTracker()
    opening_hand = [
        card("96228804", location="Hand"),
        card("34041788", location="Deck"),
        card("42544773", location="Deck"),
    ]
    tracker.observe(
        action("96228804", "Activate", effect_id=2),
        opening_hand,
        opening_hand,
    )

    # A different card actually moves into hand while Empire is expected.
    after_wrong_search = [
        card("96228804", location="Hand"),
        card("34041788", location="Deck"),
        card("42544773", location="Hand"),
    ]
    reward, events = tracker.observe(
        action("42544773", None, msg_name="SELECT_PLACE"),
        after_wrong_search,
        opening_hand,
    )
    assert reward == pytest.approx(NON_COMBO_ACTION_PENALTY)
    assert events["non_combo_actions_penalized"] == 1
    assert events["combo_resets"] == 1
    assert tracker.index == 0


def test_combo_tracker_resets_on_an_unexpected_idle_command():
    tracker = ComboRewardTracker()
    tracker.observe(action("96228804", "Activate", effect_id=2), [])

    reward, events = tracker.observe(action("111", "Activate"), [])
    assert reward == pytest.approx(NON_COMBO_ACTION_PENALTY)
    assert events["non_combo_actions_penalized"] == 1
    assert events["combo_resets"] == 1
    assert tracker.index == 0


def test_combo_tracker_ignores_intermediate_selection_prompts():
    tracker = ComboRewardTracker()
    tracker.observe(action("96228804", "Activate", effect_id=2), [])

    prompt = action("34041788", None, msg_name="SELECT_CARD")
    reward, _ = tracker.observe(prompt, [])
    assert reward == 0.0
    assert tracker.index == 1



def test_teller_step_requires_wiccat_and_snow_in_graveyard():
    teller_step = MAGISTUS_FAIRY_TAILS_COMBO[-2]
    valid_board = [
        card("4026187"),
        card("27632520", location="Graveyard"),
        card("55623480", location="Graveyard"),
    ]
    assert ComboRewardTracker._step_complete(teller_step, valid_board)

    missing_snow = [
        card("4026187"),
        card("27632520", location="Graveyard"),
    ]
    assert not ComboRewardTracker._step_complete(teller_step, missing_snow)


def test_combo_requires_teller_and_alchemic_with_luna_luna_matchgiru():
    final_step = MAGISTUS_FAIRY_TAILS_COMBO[-1]
    valid_board = [
        card("65301952"),
        card("86937530", overlay=True),
        card("86937530", overlay=True),
        card("19144622", overlay=True),
    ]
    assert ComboRewardTracker._step_complete(final_step, valid_board)

    wrong_materials = [
        card("65301952"),
        card("86937530", overlay=True),
        card("86937530", overlay=True),
        card("55623480", overlay=True),
    ]
    assert not ComboRewardTracker._step_complete(final_step, wrong_materials)

    materials_under_another_xyz = [
        card("65301952", seq=3),
        card("86937530", overlay=True, seq=2),
        card("86937530", overlay=True, seq=2),
        card("19144622", overlay=True, seq=2),
    ]
    assert not ComboRewardTracker._step_complete(final_step, materials_under_another_xyz)


def test_combo_plan_contains_two_tails_activations_and_ends_at_alchemic():
    tails_activations = [
        step for step in MAGISTUS_FAIRY_TAILS_COMBO
        if step.card_id == "82119326" and step.act_name == "Activate"
    ]
    assert len(tails_activations) == 2
    assert MAGISTUS_FAIRY_TAILS_COMBO[-1].card_id == "65301952"



def test_full_combo_rewards_each_milestone_once():
    tracker = ComboRewardTracker()
    total = 0.0
    for index, step in enumerate(MAGISTUS_FAIRY_TAILS_COMBO):
        field_ids = {
            card_id
            for prior in MAGISTUS_FAIRY_TAILS_COMBO[:index + 1]
            for card_id in prior.required_field
        }
        graveyard_ids = set()
        if index >= len(MAGISTUS_FAIRY_TAILS_COMBO) - 2:
            field_ids.discard("27632520")
            graveyard_ids.update(("27632520", "55623480"))

        board = [card(card_id) for card_id in field_ids]
        board.extend(card(card_id, location="Graveyard") for card_id in graveyard_ids)
        if index == len(MAGISTUS_FAIRY_TAILS_COMBO) - 1:
            board.extend([
                card("86937530", overlay=True),
                card("86937530", overlay=True),
                card("19144622", overlay=True),
            ])

        previous_board = list(board)
        if step.act_name == "AddToHand":
            previous_board = list(board)
            previous_board.extend(
                card(card_id, location="Deck")
                for card_id in step.required_hand
            )
            board.extend(
                card(card_id, location="Hand")
                for card_id in step.required_hand
            )

        step_action = action(
            step.card_id,
            step.act_name if step.act_name != "AddToHand" else None,
            effect_id=step.effect_id or 0,
            msg_name="SELECT_IDLECMD" if step.act_name != "AddToHand" else "SELECT_CARD",
        )
        step_reward, _ = tracker.observe(
            step_action,
            board,
            previous_board,
        )
        total += step_reward

    expected_rewardable_actions = sum(
        step.act_name != "AddToHand" for step in MAGISTUS_FAIRY_TAILS_COMBO
    )
    assert total == pytest.approx(expected_rewardable_actions * COMBO_STEP_REWARD)
    assert tracker.index == 0



def test_search_milestones_are_reward_neutral_but_open_board_actions_are_rewarded():
    tracker = ComboRewardTracker()
    hand_before = [
        card("96228804", location="Hand"),
        card("34041788", location="Deck"),
    ]

    reward, _ = tracker.observe(
        action("96228804", "Activate", effect_id=2),
        hand_before,
        hand_before,
    )
    assert reward == pytest.approx(COMBO_STEP_REWARD)

    hand_after = [
        card("96228804", location="Hand"),
        card("34041788", location="Hand"),
    ]
    reward, events = tracker.observe(
        action("34041788", None, msg_name="SELECT_CARD"),
        hand_after,
        hand_before,
    )
    assert reward == 0.0
    assert events["combo_steps_completed"] == 0
    assert tracker.index == 2

    reward, events = tracker.observe(
        action("34041788", "Activate", effect_id=1),
        hand_after,
        hand_after,
    )
    assert reward == pytest.approx(COMBO_STEP_REWARD)
    assert events["combo_steps_completed"] == 1
    assert tracker.index == 3



@pytest.mark.parametrize(
    ("previous_index", "previous_card", "next_index", "next_card"),
    [
        # Artemis is used as Link Material to summon Endymion.
        (5, "34755994", 6, "20714553"),
        # Crowley is immediately used as Fusion Material by its trigger.
        (13, "66532962", 14, "27548199"),
    ],
)
def test_next_combo_action_is_not_reset_when_previous_monster_was_used_as_material(
    previous_index, previous_card, next_index, next_card
):
    tracker = ComboRewardTracker()
    tracker.index = previous_index

    # The previous summon succeeds and its monster is visible on the field.
    previous_step = MAGISTUS_FAIRY_TAILS_COMBO[previous_index]
    reward, events = tracker.observe(
        action(previous_step.card_id, previous_step.act_name,
               effect_id=previous_step.effect_id or 0),
        [card(previous_card)],
    )
    assert reward == pytest.approx(COMBO_STEP_REWARD)
    assert events["combo_resets"] == 0
    assert tracker.index == next_index

    # By the time the next open-board action is selected, the previous
    # monster has legitimately left the field as Link/Fusion Material.
    next_step = MAGISTUS_FAIRY_TAILS_COMBO[next_index]
    board_after_material_use = [
        card(previous_card, location="Graveyard"),
        card(next_card),
    ]
    reward, events = tracker.observe(
        action(next_step.card_id, next_step.act_name,
               effect_id=next_step.effect_id or 0),
        board_after_material_use,
    )
    assert reward == pytest.approx(COMBO_STEP_REWARD)
    assert events["combo_resets"] == 0
    assert events["combo_steps_completed"] == 1
    assert tracker.index == next_index + 1
