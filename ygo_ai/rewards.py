"""Basic duel rewards and the ordered Magistus/Fairy Tail combo reward."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np


Outcome = Literal["win", "loss", "draw"]

REWARD_BY_OUTCOME: dict[Outcome, float] = {
    "win": 0.0,
    "loss": 0.0,
    "draw": 0.0,
}

DIRECT_ATTACK_REWARD = 0#0.10
ATTACK_WEAKER_MONSTER_REWARD = 0#0.10
ATTACK_STRONGER_MONSTER_PENALTY = 0#-0.50
EQUAL_STAT_ATTACK_PENALTY = 0#-0.10
MONSTER_SET_PENALTY = 0#-0.10
BOSS_SPECIAL_SUMMON_REWARD = 0.0
COMBO_STEP_REWARD = 2.0
NON_COMBO_ACTION_PENALTY = -0.01

BORRELOAD_SAVAGE_DRAGON = "27548199"
ZOROA_VERETHRAGNA = "37260677"
TELLER_OF_FAIRY_TAILS = "4026187"
ALCHEMIC_MAGICIAN = "65301952"

BOSS_SUMMON_REWARDS = {
    BORRELOAD_SAVAGE_DRAGON,
    ZOROA_VERETHRAGNA,
    TELLER_OF_FAIRY_TAILS,
}

# Each entry is a deliberate player-facing action from the successful
# scripted line. Trigger-resolution prompts are not separate milestones:
# they are resolved by the engine between these commands.
@dataclass(frozen=True)
class ComboStep:
    card_id: str
    act_name: str
    effect_id: int | None = None
    required_field: tuple[str, ...] = ()
    required_graveyard: tuple[str, ...] = ()
    required_overlay: tuple[str, ...] = ()
    required_hand: tuple[str, ...] = ()
    reward_immediately: bool = False


MAGISTUS_FAIRY_TAILS_COMBO = (
    # Give the opening three separate learning signals:
    # 1) activate Regulus, 2) confirm Empire entered our hand, 3) activate Empire.
    ComboStep("96228804", "Activate", 2, reward_immediately=True),  # Regulus
    ComboStep(
        "34041788",
        "AddToHand",
        required_hand=("34041788",),
        reward_immediately=True,
    ),                                                            # Empire added
    ComboStep("34041788", "Activate", 1, reward_immediately=True), # Empire
    ComboStep(
        "22623509",
        "AddToHand",
        required_hand=("22623509",),
        reward_immediately=True,
    ),                                                            # Verre searched by Empire
    ComboStep("22623509", "Activate", 2),                         # Verre
    ComboStep("34755994", "SpSummon", required_field=("34755994",)),
    ComboStep("20714553", "SpSummon", required_field=("20714553",)),
    ComboStep("34755994", "Activate", 3),                 # Artemis
    ComboStep("42544773", "Activate", 2),                 # Spenta
    ComboStep("73664385", "Activate", 2),                 # Verre Magic
    ComboStep("64756282", "Activate", 3),                 # Genni
    ComboStep("36099130", "Activate", 2),                 # Zoroa of Flame
    ComboStep("42544773", "Activate", 3),                 # Spenta
    ComboStep("66532962", "SpSummon", required_field=("66532962",)),
    ComboStep("27548199", "SpSummon", required_field=("27548199",)),
    ComboStep("37260677", "Activate", 2),                 # Zoroa Verethragna
    ComboStep("66532962", "SpSummon", required_field=("66532962",)),
    ComboStep("27632520", "SpSummon", required_field=("27632520",)),
    ComboStep("27632520", "Activate", 2),                 # Wiccat
    ComboStep("19144622", "Activate", 2),                 # Matchgiru
    ComboStep("56725612", "Activate", 1),                 # Fairy Tail Ball
    ComboStep("82119326", "Activate", 3),                 # Tails equips to Wiccat
    ComboStep("86937530", "Summon"),                      # Luna
    # Second Tails activation Fusion Summons Teller. The next milestone
    # requires Teller to be on the field, confirming that the effect resolved.
    ComboStep(
        "82119326",
        "Activate",
        required_field=(TELLER_OF_FAIRY_TAILS,),
        required_graveyard=("27632520", "55623480"),
    ),
    ComboStep(
        ALCHEMIC_MAGICIAN,
        "SpSummon",
        required_field=(ALCHEMIC_MAGICIAN,),
        required_overlay=("86937530", "86937530", "19144622"),
    ),
)


def terminal_reward(outcome: Outcome) -> float:
    """Map a confirmed duel outcome to the agreed terminal reward."""
    try:
        return REWARD_BY_OUTCOME[outcome]
    except KeyError as exc:
        raise ValueError(f"unsupported duel outcome: {outcome!r}") from exc


def _as_rows(data):
    rows = np.asarray(data)
    if rows.ndim == 3:
        if rows.shape[0] != 1:
            raise ValueError("attack_event_rewards expects one environment")
        rows = rows[0]
    if rows.ndim == 1:
        if rows.size % 5 != 0:
            raise ValueError(f"unexpected flattened battle_events size: {rows.size}")
        rows = rows.reshape(-1, 5)
    if rows.ndim != 2 or rows.shape[1] < 5:
        raise ValueError(f"unexpected battle_events shape: {rows.shape}")
    return rows


def attack_event_rewards(battle_events, battle_event_count):
    """Reward resolved attacks using the attacker's ATK and target's battle stat."""
    events = {
        "attacks_weaker": 0,
        "direct_attacks": 0,
        "attacks_stronger": 0,
        "equal_stat_attacks": 0,
    }
    if battle_events is None or battle_event_count is None:
        return 0.0, events

    rows = _as_rows(battle_events)
    count_array = np.asarray(battle_event_count)
    count = int(count_array.reshape(-1)[0]) if count_array.size else 0
    count = max(0, min(count, len(rows)))

    reward = 0.0
    for row in rows[:count]:
        attacker_atk = int(row[0])
        defender_atk = int(row[1])
        defender_def = int(row[2])
        defender_is_defense = bool(row[3])
        has_target = bool(row[4])

        if not has_target:
            events["direct_attacks"] += 1
            reward += DIRECT_ATTACK_REWARD
            continue

        defender_stat = defender_def if defender_is_defense else defender_atk
        if attacker_atk > defender_stat:
            events["attacks_weaker"] += 1
            reward += ATTACK_WEAKER_MONSTER_REWARD
        elif attacker_atk < defender_stat:
            events["attacks_stronger"] += 1
            reward += ATTACK_STRONGER_MONSTER_PENALTY
        else:
            events["equal_stat_attacks"] += 1
            reward += EQUAL_STAT_ATTACK_PENALTY

    return reward, events


def _field_counts(cards, *, face_down_only=False):
    counts = Counter()
    for card in cards or ():
        if card.owner != "me" or card.location != "Main Monster Zone":
            continue
        if face_down_only and card.position not in ("face-down", "face-down attack", "face-down defense"):
            continue
        if card.card_id is not None:
            counts[str(card.card_id)] += 1
    return counts


def board_transition_rewards(previous_cards, current_cards, action=None):
    """Reward successful boss summons and a successful Monster Set transition."""
    previous_field = _field_counts(previous_cards)
    current_field = _field_counts(current_cards)
    events = {
        "monster_sets": 0,
        "summoned_borreload_savage_dragon": 0,
        "summoned_zoroa_verethragna": 0,
        "summoned_teller_of_fairy_tails": 0,
    }
    reward = 0.0

    # A Set reward requires both an MSet command and a newly face-down monster.
    if action is not None and action.act_name == "MSet":
        previous_down = _field_counts(previous_cards, face_down_only=True)
        current_down = _field_counts(current_cards, face_down_only=True)
        if sum(current_down.values()) > sum(previous_down.values()):
            events["monster_sets"] += 1
            reward += MONSTER_SET_PENALTY

    event_names = {
        BORRELOAD_SAVAGE_DRAGON: "summoned_borreload_savage_dragon",
        ZOROA_VERETHRAGNA: "summoned_zoroa_verethragna",
        TELLER_OF_FAIRY_TAILS: "summoned_teller_of_fairy_tails",
    }
    for card_id, event_name in event_names.items():
        added = max(0, current_field[card_id] - previous_field[card_id])
        if added:
            events[event_name] += added
            reward += added * BOSS_SPECIAL_SUMMON_REWARD

    return reward, events


def transition_reward(
    *,
    action=None,
    previous_cards=None,
    current_cards=None,
    battle_events=None,
    battle_event_count=None,
):
    """Combine battle and successful board-transition rewards."""
    attack_reward, attack_events = attack_event_rewards(
        battle_events,
        battle_event_count,
    )
    board_reward, board_events = board_transition_rewards(
        previous_cards,
        current_cards,
        action,
    )
    return attack_reward + board_reward, {**attack_events, **board_events}


class ComboRewardTracker:
    """Strict ordered tracker for the initial Magistus/Fairy Tail combo."""

    def __init__(self):
        self.reset()
        self.events = {
            "combo_steps_completed": 0,
            "combo_resets": 0,
            "combo_completions": 0,
        }

    def reset(self):
        self.index = 0
        self.pending_final = False

    @staticmethod
    def _on_field(cards, card_id):
        return any(
            card.owner == "me"
            and card.card_id == card_id
            and (card.location == "Main Monster Zone" or card.overlay)
            for card in (cards or ())
        )

    @classmethod
    def _step_complete(cls, step, cards):
        if not all(cls._on_field(cards, cid) for cid in step.required_field):
            return False
        if not all(
            any(
                card.owner == "me"
                and card.card_id == cid
                and card.location == "Hand"
                for card in (cards or ())
            )
            for cid in step.required_hand
        ):
            return False
        if not all(
            any(
                card.owner == "me"
                and card.card_id == cid
                and card.location == "Graveyard"
                for card in (cards or ())
            )
            for cid in step.required_graveyard
        ):
            return False
        if step.required_overlay:
            host_ids = set(step.required_field)
            host = next(
                (
                    card for card in (cards or ())
                    if card.owner == "me"
                    and card.card_id in host_ids
                    and card.location == "Main Monster Zone"
                ),
                None,
            )
            if host is None or host.seq is None:
                return False
            host_seq = host.seq
        else:
            host_seq = None

        overlay_counts = Counter(
            str(card.card_id)
            for card in (cards or ())
            if card.owner == "me"
            and card.overlay
            and card.card_id is not None
            and (host_seq is None or card.seq == host_seq)
        )
        required_counts = Counter(step.required_overlay)
        return all(overlay_counts[cid] >= count for cid, count in required_counts.items())

    @staticmethod
    def _matches(action, step):
        return (
            action is not None
            and action.msg_name == "SELECT_IDLECMD"
            and action.card_id == step.card_id
            and action.act_name == step.act_name
            and (step.effect_id is None or action.effect_id == step.effect_id)
        )

    @staticmethod
    def _deck_to_hand_counts(cards_before, cards_after):
        """Count card IDs that left our Deck and entered our Hand this step."""
        def counts(cards, location):
            result = Counter()
            for card in cards or ():
                if (
                    card.owner == "me"
                    and card.location == location
                    and card.card_id is not None
                ):
                    result[str(card.card_id)] += 1
            return result

        before_deck = counts(cards_before, "Deck")
        after_deck = counts(cards_after, "Deck")
        before_hand = counts(cards_before, "Hand")
        after_hand = counts(cards_after, "Hand")
        return {
            card_id: min(
                after_hand[card_id] - before_hand[card_id],
                before_deck[card_id] - after_deck[card_id],
            )
            for card_id in set(after_hand) | set(before_hand)
            if (
                after_hand[card_id] > before_hand[card_id]
                and before_deck[card_id] > after_deck[card_id]
            )
        }

    def observe(self, action, cards_after, cards_before=None):
        """Return (reward, event_counts) for this environment decision.

        AddToHand milestones are detected from board-state transitions, not
        from SELECT_CARD prompts. This is important because SELECT_CARD is
        also used for reveals (for example Regulus revealing a Spellcaster),
        while searches can resolve during other prompt types.
        """
        reward = 0.0
        emitted = {
            "combo_steps_completed": 0,
            "combo_resets": 0,
            "combo_completions": 0,
            "non_combo_actions_penalized": 0,
        }

        def penalize():
            nonlocal reward
            reward += NON_COMBO_ACTION_PENALTY
            emitted["non_combo_actions_penalized"] += 1

        def reset_attempt():
            self.reset()
            emitted["combo_resets"] += 1
            self.events["combo_resets"] += 1

        # A search milestone completes only when the expected card actually
        # enters our hand. Merely selecting/revealing a card already in hand
        # produces no hand-count transition and therefore cannot be mistaken
        # for a search target.
        if self.index < len(MAGISTUS_FAIRY_TAILS_COMBO):
            expected = MAGISTUS_FAIRY_TAILS_COMBO[self.index]
            if expected.act_name == "AddToHand":
                if cards_before is not None:
                    added_to_hand = self._deck_to_hand_counts(
                        cards_before,
                        cards_after,
                    )
                    if added_to_hand.get(expected.card_id, 0) > 0:
                        reward += COMBO_STEP_REWARD
                        emitted["combo_steps_completed"] += 1
                        self.events["combo_steps_completed"] += 1
                        self.index += 1
                        return reward, emitted

                    # A different card entering our hand while this exact
                    # search is pending is a wrong search result. Do not
                    # penalize selections that leave hand contents unchanged.
                    if added_to_hand:
                        penalize()
                        reset_attempt()
                        return reward, emitted

                # Reaching the next player-action menu without the required
                # card entering hand means the expected search was skipped.
                if action is not None and action.msg_name == "SELECT_IDLECMD":
                    penalize()
                    reset_attempt()
                return reward, emitted

        # The final summon may require subsequent material/position prompts.
        if self.pending_final:
            final_step = MAGISTUS_FAIRY_TAILS_COMBO[-1]
            if self._step_complete(final_step, cards_after):
                reward += COMBO_STEP_REWARD
                emitted["combo_steps_completed"] += 1
                emitted["combo_completions"] += 1
                self.events["combo_steps_completed"] += 1
                self.events["combo_completions"] += 1
                self.reset()
            elif self._on_field(cards_after, ALCHEMIC_MAGICIAN):
                reset_attempt()
            elif action is not None and action.msg_name == "SELECT_IDLECMD":
                reset_attempt()
            return reward, emitted

        if action is None or action.msg_name != "SELECT_IDLECMD":
            return reward, emitted

        expected = MAGISTUS_FAIRY_TAILS_COMBO[self.index]
        if self._matches(action, expected):
            if expected.reward_immediately:
                reward += COMBO_STEP_REWARD
                emitted["combo_steps_completed"] += 1
                self.events["combo_steps_completed"] += 1

            if self.index > 0:
                previous = MAGISTUS_FAIRY_TAILS_COMBO[self.index - 1]
                if not previous.reward_immediately:
                    if self._step_complete(previous, cards_after):
                        reward += COMBO_STEP_REWARD
                        emitted["combo_steps_completed"] += 1
                        self.events["combo_steps_completed"] += 1
                    elif previous.required_field:
                        reset_attempt()
                        if self._matches(action, MAGISTUS_FAIRY_TAILS_COMBO[0]):
                            self.index = 1
                        return reward, emitted

            self.index += 1
            if self.index == len(MAGISTUS_FAIRY_TAILS_COMBO):
                final_step = MAGISTUS_FAIRY_TAILS_COMBO[-1]
                if self._step_complete(final_step, cards_after):
                    reward += COMBO_STEP_REWARD
                    emitted["combo_steps_completed"] += 1
                    emitted["combo_completions"] += 1
                    self.events["combo_steps_completed"] += 1
                    self.events["combo_completions"] += 1
                    self.reset()
                else:
                    self.pending_final = True
            return reward, emitted

        # An action that appears later in the plan is still wrong now.
        penalize()
        if self.index:
            reset_attempt()

        # Permit a fresh combo attempt to start on this very action.
        if self._matches(action, MAGISTUS_FAIRY_TAILS_COMBO[0]):
            self.index = 1

        return reward, emitted
