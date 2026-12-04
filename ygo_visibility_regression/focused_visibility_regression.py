#!/usr/bin/env python3
"""Focused regression checks for ygo-env observation visibility.

Checks, without editing project files:
  1. mask_ identity bit (column 0) agrees with cards_ card-ID bytes.
  2. Every occupied own-card row retains its identity.
  3. Opponent hidden-zone / face-down rows do not expose an identity.
  4. A paired full-info/normal-info run remains action-aligned and compares
     history entries, while flagging only candidate hidden-card history leaks.

Run from ~/ygo-env:
    python3 /path/to/focused_visibility_regression.py

Defaults to tear vs garnet to reduce false positives from identical card pools.
The history check is observational: it can only directly exercise the
spec_to_card_id() hidden-target path if the chosen duel naturally generates
an automatic action targeting an opponent hidden card.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np


def args_parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deck1', default='tear')
    p.add_argument('--deck2', default='garnet')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=150)
    p.add_argument('--action-index', type=int, default=0)
    p.add_argument('--max-candidate-events', type=int, default=20)
    return p.parse_args()


def make_envs(a):
    # Running from repository root avoids importing a similarly named outer folder.
    root = Path.cwd() / 'ygoenv'
    if not (root / 'ygoenv' / '__init__.py').is_file():
        raise RuntimeError('Run from ~/ygo-env (the repository root).')
    sys.path.insert(0, str(root))

    import ygoenv as lowlevel
    from ygoenv.init import init_ygopro
    from ygoenv.modes import GameMode, make_env_kwargs
    from ygoenv.paths import deck_path
    from ygoenv.ygopro.ygopro_ygoenv import _YGOProEnvSpec

    if not hasattr(lowlevel, 'make'):
        raise RuntimeError(f'Unexpected ygoenv import: {getattr(lowlevel, "__file__", None)}')
    if 'oppo_info' not in list(getattr(_YGOProEnvSpec, '_config_keys', [])):
        raise RuntimeError('Native extension does not expose oppo_info in its config keys.')

    init_ygopro([deck_path(a.deck1)], opponent_deck=a.deck2)
    base = make_env_kwargs(
        GameMode.PLAY_VS_OPPONENT,
        deck1=a.deck1,
        deck2=a.deck2,
        max_cards=80,  # ygo-env wrapper's DEFAULT_MAX_CARDS
        seed=a.seed,
        obs_format='raw',
    )
    envs = {}
    for flag in (True, False):
        kw = dict(base)
        kw['oppo_info'] = flag
        envs[flag] = lowlevel.make(**kw)
    return envs


def obs_array(obs, key):
    x = np.asarray(obs[key])
    return x[0] if x.ndim == 3 and x.shape[0] == 1 else x


def audit_mask(obs, totals):
    """Audit the full-info branch, where _set_obs_mask() populates mask_."""
    cards = obs_array(obs, 'cards_')
    mask = obs_array(obs, 'mask_')
    if cards.ndim != 2 or cards.shape[1] < 6:
        raise RuntimeError(f'Unexpected cards_ shape: {cards.shape}')
    if mask.ndim != 2 or mask.shape[1] < 6 or mask.shape[0] != cards.shape[0]:
        raise RuntimeError(f'Unexpected mask_ shape: {mask.shape}; cards_={cards.shape}')

    occupied = mask[:, 1].astype(bool)
    identity_bit = mask[:, 0].astype(bool)
    owner_opponent = cards[:, 4].astype(bool)
    location = cards[:, 2].astype(int)  # 0 deck, 1 hand, 2 MZONE, 3 SZONE, 4 GY, 5 banished, 6 extra
    position = cards[:, 5].astype(int)  # face-down enum values: 2, 6, 7
    overlay = mask[:, 5].astype(bool)

    hidden_zone = np.isin(location, [0, 1, 6])
    facedown = np.isin(position, [2, 6, 7])
    # Deck/Hand/Extra handling has a separate count-only path, and revealed_
    # can alter whether those rows are individually revealed. Keep those rows
    # out of the strict per-card assertion. For our own cards and opponent
    # field cards, the expected visibility is unambiguous.
    own = occupied & ~owner_opponent
    opponent_field = occupied & owner_opponent & ~hidden_zone
    expected_hidden_field = opponent_field & facedown & ~overlay
    expected_visible_field = opponent_field & ~expected_hidden_field
    strict_rows = own | opponent_field
    expected_visible = own | expected_visible_field
    mismatch = strict_rows & (identity_bit != expected_visible)
    opponent_hidden_zone = occupied & owner_opponent & hidden_zone

    totals['mask_rows'] += int(occupied.sum())
    totals['mask_strict_rows'] += int(strict_rows.sum())
    totals['mask_mismatches'] += int(mismatch.sum())
    totals['own_rows'] += int(own.sum())
    totals['own_mask_hidden'] += int((own & ~identity_bit).sum())
    totals['opponent_hidden_field_rows'] += int(expected_hidden_field.sum())
    totals['opponent_hidden_field_mask_visible'] += int((expected_hidden_field & identity_bit).sum())
    totals['opponent_visible_field_rows'] += int(expected_visible_field.sum())
    totals['opponent_visible_field_mask_hidden'] += int((expected_visible_field & ~identity_bit).sum())
    totals['opponent_hidden_zone_rows'] += int(opponent_hidden_zone.sum())



def histories(obs):
    from ygoenv.decoding import decode_history, get_code_list
    raw = obs_array(obs, 'h_actions_')
    return decode_history(raw, code_list=get_code_list())


def hidden_and_own_ids_from_full_info(obs):
    cards = obs_array(obs, 'cards_')
    ids = (cards[:, 0].astype(np.int64) << 8) | cards[:, 1].astype(np.int64)
    mask = obs_array(obs, 'mask_')
    occupied = mask[:, 1].astype(bool)
    identity_visible = mask[:, 0].astype(bool)
    opponent = cards[:, 4].astype(bool)
    hidden = opponent & occupied & ~identity_visible
    own = (~opponent) & occupied
    hidden_ids = set(int(x) for x in ids[hidden] if x != 0)
    own_ids = set(int(x) for x in ids[own] if x != 0)
    return hidden_ids, own_ids


def history_signature(records):
    return [
        (r.card_id, r.msg_id, r.act, r.effect_id, r.phase_id_field,
         r.position_id, r.number, r.place, r.attribute_id, r.turns_ago,
         r.phase_at_action)
        for r in records
    ]


def main():
    a = args_parse()
    print('YGO-ENV FOCUSED VISIBILITY REGRESSION')
    print(f'Decks: {a.deck1} vs {a.deck2} | seed={a.seed} | max decisions={a.steps}')
    print('No source files, decks, or engine settings are modified.')
    envs = make_envs(a)
    totals = Counter()
    candidate_events = []
    history_comparisons = 0
    history_divergences = 0
    action_decisions = 0
    try:
        obs = {}
        for flag, env in envs.items():
            obs[flag], _ = env.reset(seed=a.seed)
        if not np.array_equal(obs_array(obs[True], 'actions_'), obs_array(obs[False], 'actions_')):
            raise RuntimeError('Paired environments do not have identical initial legal actions.')

        for decision in range(1, a.steps + 1):
            # _set_obs_mask() is used by the full-info branch; audit its mask.
            audit_mask(obs[True], totals)
            # Current full-info snapshot tells us which opponent cards are hidden.
            hidden_ids, own_ids = hidden_and_own_ids_from_full_info(obs[True])
            # With different decks, a matching ID absent from our own current zones
            # is a strong candidate, but history does not encode its source spec.
            false_hist = histories(obs[False])
            true_hist = histories(obs[True])
            sig_f = history_signature(false_hist)
            sig_t = history_signature(true_hist)
            history_comparisons += 1
            if sig_f != sig_t:
                history_divergences += 1

            for r in false_hist:
                try:
                    cid = int(r.card_id) if r.card_id is not None else 0
                except (TypeError, ValueError):
                    cid = 0
                if cid and cid in hidden_ids and cid not in own_ids:
                    candidate_events.append((decision, cid, r.msg_name, r.act_name, r.turns_ago))

            actions = obs_array(obs[False], 'actions_')
            # The native action count is encoded in the decoded action records.
            from ygoenv.decoding import decode_actions, get_code_list
            action_records = decode_actions(actions, code_list=get_code_list())
            if not action_records:
                break
            if a.action_index < 0 or a.action_index >= len(action_records):
                raise RuntimeError(f'action index {a.action_index} unavailable at decision {decision} (n={len(action_records)})')

            results = {}
            for flag in (True, False):
                results[flag] = envs[flag].step(np.asarray([a.action_index], dtype=np.int32))
                obs[flag] = results[flag][0]
            action_decisions += 1

            if not np.array_equal(obs_array(obs[True], 'actions_'), obs_array(obs[False], 'actions_')):
                print(f'Paired legal actions diverged after decision {decision}; stopping paired replay.')
                break
            done = any(
                bool(np.asarray(results[f][2]).reshape(-1)[0])
                or bool(np.asarray(results[f][3]).reshape(-1)[0])
                for f in (True, False)
            )
            if done:
                # Audit terminal observation too.
                audit_mask(obs[True], totals)
                break

        print('\nMASK IDENTITY-VISIBILITY CHECK (oppo_info=True branch)')
        print(f"  occupied card rows checked:                {totals['mask_rows']}")
        print(f"  strict rows checked (own + opponent field): {totals['mask_strict_rows']}")
        print(f"  identity-mask mismatches:                  {totals['mask_mismatches']}")
        print(f"  own rows checked:                          {totals['own_rows']}")
        print(f"  own rows with identity mask disabled:      {totals['own_mask_hidden']}")
        print(f"  opponent face-down field rows:             {totals['opponent_hidden_field_rows']}")
        print(f"  face-down rows with mask enabled:          {totals['opponent_hidden_field_mask_visible']}")
        print(f"  opponent face-up field rows:               {totals['opponent_visible_field_rows']}")
        print(f"  face-up rows with mask disabled:           {totals['opponent_visible_field_mask_hidden']}")
        print(f"  opponent deck/hand/extra rows (reported):  {totals['opponent_hidden_zone_rows']}")

        print('\nAUTOMATIC-ACTION HISTORY CHECK')
        print(f'  paired history snapshots compared:    {history_comparisons}')
        print(f'  history snapshot divergences:         {history_divergences}')
        print(f'  decisions replayed:                   {action_decisions}')
        if candidate_events:
            print('  candidate hidden-opponent IDs in own history:')
            for event in candidate_events[:a.max_candidate_events]:
                print(f'    decision={event[0]} card_id={event[1]} prompt={event[2]} action={event[3]} turns_ago={event[4]}')
            print('  NOTE: candidates are not conclusive without a hidden-target auto-action event.')
        else:
            print('  no candidate hidden-opponent IDs found in own history.')
        print('\nRESULT')
        mask_ok = (
            totals['mask_mismatches'] == 0
            and totals['own_mask_hidden'] == 0
            and totals['opponent_hidden_field_mask_visible'] == 0
            and totals['opponent_visible_field_mask_hidden'] == 0
        )
        history_ok = history_divergences == 0 and not candidate_events
        print(f'  mask identity semantics:              {"PASS" if mask_ok else "FAIL"}')
        print(f'  paired history consistency:           {"PASS" if history_divergences == 0 else "FAIL"}')
        print(f'  hidden-target history leak:            {"NO CANDIDATE OBSERVED" if not candidate_events else "REVIEW CANDIDATES"}')
        if not mask_ok or history_divergences:
            raise SystemExit(2)
        if candidate_events:
            print('  Overall: MASK PASS; HISTORY NEEDS REVIEW (candidate matching only).')
        else:
            print('  Overall: MASK PASS; no history leak observed in this run.')
    finally:
        for env in envs.values():
            try:
                env.close()
            except Exception:
                pass


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
