"""PPO reward shaping and combo-progress tracking.

The old ordered-action rewards have been removed. ComboTracker remains only
because combo progress is part of the policy observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .combos import ComboSpec, FAIRY_TAIL_SPEC


# Card passcodes used by the current Magistus / Fairy Tail endboard.
CARD_IDS = {
    "verethragna": "37260677",
    "savage": "27548199",
    "weaver": "78021082",
    "teller": "04026187",
    "ball": "56725612",
    "luna": "86937530",
    "snow": "55623480",
    "super_poly": "48130397",
}

END_BOARD_REWARD_VALUES = {
    "verethragna": 0.1,
    "savage": 0.2,
    "weaver": 0.1,
    "teller": 0.01,
    "ball": 0.05,
    "luna": 0.01,
    "snow_in_gy": 0.01,
    "super_poly_set": 0.1,
    "super_poly_prince_to_teller": 3.0,
    "win": 2.0,
    "verethragna_leaves_field": -0.05,
    "savage_leaves_field": -0.05,
    "weaver_leaves_field": -0.05,
    "teller_leaves_field": -0.05,
    "set_summon": -1.0,
}

MONSTER_ZONE = "Main Monster Zone"
SPELL_TRAP_ZONE = "Spell & Trap Zone"
GRAVEYARD = "Graveyard"


def _card_id(card: Any) -> str | None:
    value = getattr(card, "card_id", None)
    return None if value is None else str(value).zfill(8)


def _is_face_up(card: Any) -> bool:
    position = getattr(card, "position", None)
    return position is None or not str(position).lower().startswith("face-down")


def _is_face_down(card: Any) -> bool:
    position = getattr(card, "position", None)
    return position is not None and str(position).lower().startswith("face-down")


def _is_ours(card: Any) -> bool:
    return getattr(card, "owner", None) == "me"


def action_matches(action: Any, expected: dict[str, Any]) -> bool:
    if getattr(action, "msg_name", None) != "SELECT_IDLECMD":
        return False
    if "phase_id" in expected:
        return int(getattr(action, "phase_id", -1)) == int(expected["phase_id"])
    if getattr(action, "act_name", None) != expected["act"]:
        return False
    if str(getattr(action, "card_id", None)) != str(expected["card"]):
        return False
    effect_id = expected.get("effect_id")
    return effect_id is None or int(getattr(action, "effect_id", -1)) == int(effect_id)


@dataclass
class ComboTracker:
    """Track demonstrated combo progress without assigning rewards or penalties."""

    spec: ComboSpec = FAIRY_TAIL_SPEC
    next_step: int = 0
    armed: bool = False
    completed: bool = False
    steps_completed: int = 0
    attempts_started: int = 0
    wrong_actions: int = 0
    out_of_order_actions: int = 0
    broken_attempts: int = 0

    def progress_vector(self):
        return self.spec.progress_vector(self.next_step)

    def _reset_attempt(self) -> None:
        self.next_step = 0
        self.armed = False
        self.broken_attempts += 1

    def score(
        self,
        legal_actions: Sequence[Any],
        selected_index: int,
        *,
        require_start_action: bool = False,
    ) -> float:
        """Advance progress tracking; always return zero reward.

        When require_start_action is true, an attempt begins only when the
        policy actually selects the combo's first action. This is useful when
        independently measuring multiple overlapping combo routes.
        """
        if not legal_actions:
            return 0.0
        if not 0 <= int(selected_index) < len(legal_actions):
            raise IndexError(f"selected action index out of range: {selected_index}")

        selected = legal_actions[int(selected_index)]
        if getattr(selected, "msg_name", None) != "SELECT_IDLECMD" or self.completed:
            return 0.0

        first = self.spec.steps[0]
        if not self.armed:
            if require_start_action:
                if not action_matches(selected, first):
                    return 0.0
                self.armed = True
                self.next_step = 1
                self.steps_completed += 1
                self.attempts_started += 1
                if self.next_step == len(self.spec.steps):
                    self.completed = True
                return 0.0
            self.armed = any(action_matches(action, first) for action in legal_actions)
            if not self.armed:
                return 0.0

        expected = self.spec.steps[self.next_step]
        if not any(action_matches(action, expected) for action in legal_actions):
            self._reset_attempt()
            if any(action_matches(action, first) for action in legal_actions):
                if require_start_action:
                    if action_matches(selected, first):
                        self.armed = True
                        self.next_step = 1
                        self.steps_completed += 1
                        self.attempts_started += 1
                else:
                    self.armed = True
                    if action_matches(selected, first):
                        self.next_step = 1
                        self.steps_completed += 1
            return 0.0

        if action_matches(selected, expected):
            self.next_step += 1
            self.steps_completed += 1
            if self.next_step == len(self.spec.steps):
                self.completed = True
        else:
            self.wrong_actions += 1
            if any(
                action_matches(selected, step)
                for step in self.spec.steps[self.next_step + 1 :]
            ):
                self.out_of_order_actions += 1

        return 0.0


# Backwards-compatible name for existing Fairy Tail scripts.
FairyTailComboTracker = ComboTracker


class EndboardRewardTracker:
    """Award each requested board objective once, when it is actually present."""

    def __init__(self) -> None:
        self.awarded: set[str] = set()
        self.super_poly_pending = False
        self.previous_field_presence: dict[str, bool] | None = None

    def note_selected_action(self, action: Any | None) -> dict[str, float]:
        """Record action penalties and remember Super Polymerization activation."""
        if action is None:
            return {}

        events: dict[str, float] = {}
        if getattr(action, "msg_name", None) == "SELECT_IDLECMD":
            act_name = str(getattr(action, "act_name", "")).strip().lower()
            # ygo-env distinguishes a face-down monster summon (MSet) from
            # setting a Spell/Trap (Set). Only penalize the former.
            if act_name in {"mset", "setmonster", "monster set", "summon face-down defense"}:
                events["set_summon"] = END_BOARD_REWARD_VALUES["set_summon"]

            if (
                getattr(action, "act_name", None) == "Activate"
                and _card_id(action) == CARD_IDS["super_poly"]
            ):
                self.super_poly_pending = True

        return events

    def _award(self, objective: str, events: dict[str, float]) -> None:
        if objective in self.awarded:
            return
        self.awarded.add(objective)
        events[objective] = END_BOARD_REWARD_VALUES[objective]

    @staticmethod
    def _has_our_card(
        cards: Sequence[Any],
        card_id: str,
        *,
        location: str,
        face_up: bool = False,
        face_down: bool = False,
    ) -> bool:
        for card in cards:
            if not _is_ours(card) or _card_id(card) != card_id:
                continue
            if getattr(card, "location", None) != location:
                continue
            if face_up and not _is_face_up(card):
                continue
            if face_down and not _is_face_down(card):
                continue
            return True
        return False

    def observe(
        self,
        cards: Sequence[Any],
        actions: Sequence[Any],
    ) -> dict[str, float]:
        """Inspect the post-action state and return newly earned rewards."""
        events: dict[str, float] = {}

        # Penalize the loss of established boss monsters. Track field presence
        # rather than face-up status so flipping a monster face-down is not
        # mistaken for it leaving the field.
        tracked_bosses = ("verethragna", "savage", "weaver", "teller")
        current_field_presence = {
            objective: self._has_our_card(
                cards,
                CARD_IDS[objective],
                location=MONSTER_ZONE,
            )
            for objective in tracked_bosses
        }
        if self.previous_field_presence is not None:
            for objective in tracked_bosses:
                if self.previous_field_presence[objective] and not current_field_presence[objective]:
                    penalty_key = f"{objective}_leaves_field"
                    events[penalty_key] = END_BOARD_REWARD_VALUES[penalty_key]
        self.previous_field_presence = current_field_presence

        for objective in (
            "verethragna",
            "savage",
            "weaver",
            "teller",
            "ball",
            "luna",
        ):
            if self._has_our_card(
                cards,
                CARD_IDS[objective],
                location=MONSTER_ZONE if objective != "ball" else SPELL_TRAP_ZONE,
                face_up=True,
            ):
                self._award(objective, events)

        if self._has_our_card(
            cards,
            CARD_IDS["snow"],
            location=GRAVEYARD,
        ):
            self._award("snow_in_gy", events)

        if self._has_our_card(
            cards,
            CARD_IDS["super_poly"],
            location=SPELL_TRAP_ZONE,
            face_down=True,
        ):
            self._award("super_poly_set", events)

        if self.super_poly_pending:
            teller_is_on_field = self._has_our_card(
                cards,
                CARD_IDS["teller"],
                location=MONSTER_ZONE,
                face_up=True,
            )
            # Teller's optional Fusion-Summon trigger is only offered when
            # Prince of Fairies was used as material. Its availability is a
            # reliable engine-level signal; the card's printed name alone is
            # not exposed in CardRecord after an opponent monster is renamed.
            prince_trigger_available = any(
                _card_id(action) == CARD_IDS["teller"]
                and getattr(action, "act_name", None) == "Activate"
                and getattr(action, "msg_name", None) in ("SELECT_CHAIN", "SELECT_EFFECTYN", "SELECT_YESNO", "SELECT_IDLECMD")
                for action in actions
            )
            if teller_is_on_field and prince_trigger_available:
                self._award("super_poly_prince_to_teller", events)
                self.super_poly_pending = False
            elif any(
                getattr(action, "msg_name", None) == "SELECT_IDLECMD"
                for action in actions
            ):
                # The chain has returned to the normal action phase without
                # Teller's Prince-of-Fairies trigger becoming available.
                self.super_poly_pending = False

        return events

    def finish(self, winner: int | None, ai_player: int) -> float:
        """Award +2 for a win; losses and draws intentionally receive zero."""
        if winner != ai_player or "win" in self.awarded:
            return 0.0
        self.awarded.add("win")
        return END_BOARD_REWARD_VALUES["win"]
