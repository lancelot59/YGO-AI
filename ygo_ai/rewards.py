"""Terminal, battle-event, and experimental Fairy Tail rewards for PPO."""

from __future__ import annotations

from typing import Literal

import numpy as np


Outcome = Literal["win", "loss", "draw"]

REWARD_BY_OUTCOME: dict[Outcome, float] = {
    "win": 3.0,
    "loss": -1.0,
    "draw": 1.0,
}

# Existing attack reward values.
ATTACK_WEAKER_MONSTER_REWARD = 0.05
DIRECT_ATTACK_REWARD = 0.10
ATTACK_STRONGER_MONSTER_PENALTY = -0.50
ZERO_ATK_ATTACK_PENALTY = -0.50
EQUAL_STAT_ATTACK_PENALTY = -0.05

# Experimental Fairy Tail rewards. These are official card passcodes.
TELLER_OF_FAIRY_TAILS_ID = "4026187"
FAIRY_TAIL_WICCAT_ID = "27632520"
FAIRY_TAIL_BALL_ID = "56725612"

TELLER_SUMMON_REWARD = 0.20
WICCAT_SUMMON_REWARD = 0.20
FAIRY_TAIL_BALL_ACTIVATION_REWARD = 0.15
MONSTER_END_OF_TURN_REWARD = 0.05
TELLER_ADDITIONAL_TURN_REWARD = 0.01
FAIRY_TAIL_BALL_ADDITIONAL_TURN_REWARD = 0.01

# phase_to_id() in ygopro.h assigns IDs from zero in sorted phase-map order.
_DRAW_PHASE_ID = 0

FAIRY_TAIL_REWARD_EVENTS = (
    "summon_teller",
    "summon_wiccat",
    "activate_fairy_tail_ball",
    "teller_survived_turn",
    "wiccat_survived_turn",
    "teller_retention_turns",
    "fairy_tail_ball_retention_turns",
)


def terminal_reward(outcome: Outcome) -> float:
    """Map a confirmed duel outcome to the agreed terminal reward."""
    try:
        return REWARD_BY_OUTCOME[outcome]
    except KeyError as exc:
        raise ValueError(f"unsupported duel outcome: {outcome!r}") from exc


def attack_event_rewards(
    battle_events,
    battle_event_count,
) -> tuple[float, dict[str, int]]:
    """Calculate rewards from resolved battles made by our monsters."""
    events = {
        "attacks_weaker": 0,
        "direct_attacks": 0,
        "attacks_stronger": 0,
        "zero_atk_attacks": 0,
        "equal_stat_attacks": 0,
    }

    if battle_events is None or battle_event_count is None:
        return 0.0, events

    rows = np.asarray(battle_events)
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

        if attacker_atk == 0:
            events["zero_atk_attacks"] += 1
            reward += ZERO_ATK_ATTACK_PENALTY
            continue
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


def _is_face_up(card) -> bool:
    position = getattr(card, "position", None)
    return bool(position) and "face-down" not in position


def _own_monsters(cards) -> set[str]:
    return {
        str(card.card_id)
        for card in cards
        if card.card_id is not None
        and card.owner == "me"
        and card.location == "Main Monster Zone"
        and _is_face_up(card)
    }


def _own_face_up_ball(cards) -> bool:
    return any(
        str(card.card_id) == FAIRY_TAIL_BALL_ID
        and card.owner == "me"
        and card.location == "Spell & Trap Zone"
        and _is_face_up(card)
        for card in cards
    )


class FairyTailRewardTracker:
    """Per-duel tracker for one-time Fairy Tail rewards and turn retention.

    Rewards are derived from observed state transitions rather than action
    selection. A summon/activation that is negated and never resolves onto
    the field therefore receives no reward.
    """

    def __init__(self):
        self.previous_cards = None
        self.previous_raw_turn = None
        self.previous_phase = None
        self.turn_index = 0
        self.rewarded_summons: set[str] = set()
        self.ball_activation_rewarded = False
        self.first_seen_turn: dict[str, int] = {}
        self.end_turn_rewarded: set[str] = set()
        self.last_retention_reward_turn: dict[str, int] = {}

    @staticmethod
    def _decode_cards(observation):
        """Decode only the three target cards from the compact observation.

        This intentionally avoids running the full Numba card decoder on every
        PPO decision. The native observation stores a 1-based code-list index
        in bytes 0-1, location in byte 2, controller-relative owner in byte 4,
        and position in byte 5.
        """
        from types import SimpleNamespace
        from ygoenv.decoding import get_code_list

        rows = np.asarray(observation["cards_"])
        if rows.ndim == 3:
            if rows.shape[0] != 1:
                raise ValueError("FairyTailRewardTracker expects one environment")
            rows = rows[0]

        code_list = get_code_list()
        target_ids = {
            TELLER_OF_FAIRY_TAILS_ID,
            FAIRY_TAIL_WICCAT_ID,
            FAIRY_TAIL_BALL_ID,
        }
        location_names = {
            3: "Main Monster Zone",
            4: "Spell & Trap Zone",
        }
        position_names = {
            1: "face-up attack",
            4: "face-up defense",
            5: "face-up",
            2: "face-down attack",
            6: "face-down defense",
            7: "face-down",
        }

        decoded = []
        for row in rows:
            location = location_names.get(int(row[2]))
            if location is None:
                continue

            hi, lo = int(row[0]), int(row[1])
            if hi == 0 and lo == 0:
                continue
            code_index = (hi << 8) | lo
            if not 1 <= code_index <= len(code_list):
                code_index = lo | (hi << 8)
            if not 1 <= code_index <= len(code_list):
                continue

            card_id = str(code_list[code_index - 1])
            if card_id not in target_ids:
                continue

            decoded.append(SimpleNamespace(
                card_id=card_id,
                owner="me" if int(row[4]) == 0 else "oppo",
                location=location,
                position=position_names.get(int(row[5])),
            ))
        return decoded

    @staticmethod
    def _global_state(observation) -> tuple[int, int]:
        values = np.asarray(observation["global_"]).reshape(-1)
        return int(values[4]), int(values[5])

    def reset(self, observation) -> None:
        """Initialize tracker state at the beginning of a duel."""
        self.previous_cards = self._decode_cards(observation)
        self.previous_raw_turn, self.previous_phase = self._global_state(observation)
        self.turn_index = self.previous_raw_turn

        # Record any target already present without granting an entry reward.
        initial_monsters = _own_monsters(self.previous_cards)
        for card_id in (TELLER_OF_FAIRY_TAILS_ID, FAIRY_TAIL_WICCAT_ID):
            if card_id in initial_monsters:
                self.first_seen_turn[card_id] = self.turn_index
        if _own_face_up_ball(self.previous_cards):
            self.first_seen_turn[FAIRY_TAIL_BALL_ID] = self.turn_index

    def step(self, observation) -> tuple[float, dict[str, int]]:
        """Process one new observation and return reward plus event counters."""
        events = {name: 0 for name in FAIRY_TAIL_REWARD_EVENTS}
        if self.previous_cards is None:
            self.reset(observation)
            return 0.0, events

        current_cards = self._decode_cards(observation)
        raw_turn, phase = self._global_state(observation)
        previous_turn_index = self.turn_index

        # global_[4] is capped at 16. After that, count Draw Phase entries
        # to keep turn-based retention rewards working in longer duels.
        if raw_turn > self.previous_raw_turn:
            self.turn_index += raw_turn - self.previous_raw_turn
        elif phase == _DRAW_PHASE_ID and self.previous_phase != _DRAW_PHASE_ID:
            self.turn_index += 1

        previous_monsters = _own_monsters(self.previous_cards)
        current_monsters = _own_monsters(current_cards)
        reward = 0.0

        # Only a newly observed, face-up monster-zone presence counts as a
        # successful summon. Re-summons of the same card name cannot farm it.
        summon_rewards = {
            TELLER_OF_FAIRY_TAILS_ID: (TELLER_SUMMON_REWARD, "summon_teller"),
            FAIRY_TAIL_WICCAT_ID: (WICCAT_SUMMON_REWARD, "summon_wiccat"),
        }
        for card_id in current_monsters - previous_monsters:
            if card_id in summon_rewards:
                # Reset the continuous-presence clock even if this name was
                # summoned earlier; the one-time summon reward remains guarded.
                self.first_seen_turn[card_id] = self.turn_index
                if card_id not in self.rewarded_summons:
                    amount, event_name = summon_rewards[card_id]
                    reward += amount
                    events[event_name] += 1
                    self.rewarded_summons.add(card_id)

        # A face-up Field Spell in our S/T Zone is evidence that activation
        # resolved. Merely setting Fairy Tail Ball does not qualify.
        ball_was_active = _own_face_up_ball(self.previous_cards)
        ball_is_active = _own_face_up_ball(current_cards)
        if ball_is_active and not ball_was_active:
            self.first_seen_turn[FAIRY_TAIL_BALL_ID] = self.turn_index
            if not self.ball_activation_rewarded:
                reward += FAIRY_TAIL_BALL_ACTIVATION_REWARD
                events["activate_fairy_tail_ball"] += 1
                self.ball_activation_rewarded = True

        turn_advanced = self.turn_index > previous_turn_index
        if turn_advanced:
            # Award the one-time +0.05 only after the monster has remained
            # present across a full turn boundary.
            retained_monsters = previous_monsters & current_monsters
            for card_id, event_name in (
                (TELLER_OF_FAIRY_TAILS_ID, "teller_survived_turn"),
                (FAIRY_TAIL_WICCAT_ID, "wiccat_survived_turn"),
            ):
                if (
                    card_id in retained_monsters
                    and card_id in self.first_seen_turn
                    and self.turn_index > self.first_seen_turn[card_id]
                    and card_id not in self.end_turn_rewarded
                ):
                    reward += MONSTER_END_OF_TURN_REWARD
                    events[event_name] += 1
                    self.end_turn_rewarded.add(card_id)

            # Teller gets +0.01 for each additional completed turn after its
            # initial +0.05 survival reward. Ball gets +0.01 each completed
            # turn from the first one onward. Both are capped at once per turn.
            if (
                TELLER_OF_FAIRY_TAILS_ID in retained_monsters
                and TELLER_OF_FAIRY_TAILS_ID in self.first_seen_turn
                and self.turn_index > self.first_seen_turn[TELLER_OF_FAIRY_TAILS_ID] + 1
                and self.last_retention_reward_turn.get(TELLER_OF_FAIRY_TAILS_ID) != self.turn_index
            ):
                reward += TELLER_ADDITIONAL_TURN_REWARD
                events["teller_retention_turns"] += 1
                self.last_retention_reward_turn[TELLER_OF_FAIRY_TAILS_ID] = self.turn_index

            if (
                ball_was_active
                and ball_is_active
                and FAIRY_TAIL_BALL_ID in self.first_seen_turn
                and self.turn_index > self.first_seen_turn[FAIRY_TAIL_BALL_ID]
                and self.last_retention_reward_turn.get(FAIRY_TAIL_BALL_ID) != self.turn_index
            ):
                reward += FAIRY_TAIL_BALL_ADDITIONAL_TURN_REWARD
                events["fairy_tail_ball_retention_turns"] += 1
                self.last_retention_reward_turn[FAIRY_TAIL_BALL_ID] = self.turn_index

        # Retention is continuous: if a target leaves the relevant zone, its
        # retention clock resets. Its one-time achievement flags do not reset.
        for card_id in (TELLER_OF_FAIRY_TAILS_ID, FAIRY_TAIL_WICCAT_ID):
            if card_id not in current_monsters:
                self.first_seen_turn.pop(card_id, None)
        if not ball_is_active:
            self.first_seen_turn.pop(FAIRY_TAIL_BALL_ID, None)

        self.previous_cards = current_cards
        self.previous_raw_turn = raw_turn
        self.previous_phase = phase
        return reward, events


def transition_reward(
    *,
    battle_events=None,
    battle_event_count=None,
) -> tuple[float, dict[str, int]]:
    """Calculate the existing battle-event shaping rewards."""
    return attack_event_rewards(battle_events, battle_event_count)
