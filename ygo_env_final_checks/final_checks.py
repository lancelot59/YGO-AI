#!/usr/bin/env python3
"""Focused follow-up diagnostics for ygo-env.

Checks:
  1. Whether oppo_info=False preserves the current player's card identities.
  2. Raw ATK/DEF bytes vs the decoder and cards.cdb.
  3. Initial-state variation across different seeds.
  4. Whether hidden opponent-zone identities appear during a real duel.
  5. Terminal flags and all terminal info fields from complete duels.

Run from the ygo-env repository root:
    python3 ygo_env_final_checks/final_checks.py

The script does not modify source files, decks, or the database.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np


def parse_pairs(value):
    out = []
    for item in value.split(","):
        a, b = item.strip().split(":", 1)
        out.append((a.strip(), b.strip()))
    return out


def parse_ints(value):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def setup_imports():
    here = Path(__file__).resolve()
    for ancestor in (here.parent, *here.parents):
        candidate = ancestor / "ygoenv"
        if (candidate / "ygoenv" / "__init__.py").is_file():
            sys.path.insert(0, str(candidate))
            return
    # Fall back to the currently installed editable package.


def to_builtin(value):
    """Recursively convert NumPy and nested native info values to JSON-safe data."""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def raw_info(info):
    if isinstance(info, dict):
        return to_builtin(info)
    return {"raw": repr(info)}


def compare_arrays(a, b):
    out = {}
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            out[key] = "missing"
            continue
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != y.shape:
            out[key] = f"shape {x.shape} != {y.shape}"
        else:
            n = int(np.count_nonzero(x != y))
            if n:
                out[key] = n
    return out


def get_card_rows(obs, decoded_cards):
    """Pair decoded records with their corresponding non-empty raw card rows."""
    raw = np.asarray(obs["cards_"])
    if raw.ndim != 3:
        return []
    rows = raw[0]
    valid = [i for i, row in enumerate(rows) if np.any(row)]
    records = list(decoded_cards)
    return [(i, rows[i], records[j]) for j, i in enumerate(valid[:len(records)])]


def unsigned16(value):
    return int(value) & 0xFFFF


def card_db_audit(obs, decoded_cards, db_path, log):
    import sqlite3
    db = sqlite3.connect(str(db_path))
    mismatches = []
    missing = []
    total = 0
    try:
        for slot, row, card in get_card_rows(obs, decoded_cards):
            cid = card.card_id
            if not cid:
                continue
            total += 1
            result = db.execute(
                "SELECT t.name, d.atk, d.def "
                "FROM texts t LEFT JOIN datas d ON d.id=t.id WHERE t.id=? LIMIT 1",
                (int(cid),)
            ).fetchone()
            if result is None:
                missing.append((slot, cid, card.owner, card.location))
                continue
            name, db_atk, db_def = result
            raw_atk = (int(row[12]) << 8) | int(row[13])
            raw_def = (int(row[14]) << 8) | int(row[15])
            db_atk_u = unsigned16(db_atk) if db_atk is not None else None
            db_def_u = unsigned16(db_def) if db_def is not None else None
            atk_bad = db_atk_u is not None and raw_atk != db_atk_u
            def_bad = db_def_u is not None and raw_def != db_def_u
            dec_atk_bad = db_atk_u is not None and int(card.atk_raw) != db_atk_u
            dec_def_bad = db_def_u is not None and int(card.def_raw) != db_def_u
            if atk_bad or def_bad or dec_atk_bad or dec_def_bad:
                mismatches.append({
                    "slot": slot, "id": cid, "name": name,
                    "controller": card.owner, "zone": card.location,
                    "seq": card.seq, "position": card.position,
                    "raw_atk_bytes": [int(row[12]), int(row[13])],
                    "raw_atk_be": raw_atk, "decoder_atk": int(card.atk_raw),
                    "db_atk": db_atk, "db_atk_unsigned": db_atk_u,
                    "raw_def_bytes": [int(row[14]), int(row[15])],
                    "raw_def_be": raw_def, "decoder_def": int(card.def_raw),
                    "db_def": db_def, "db_def_unsigned": db_def_u,
                })
    finally:
        db.close()

    log(f"Card DB audit: {total} identified visible cards; "
        f"{len(missing)} IDs absent from DB; {len(mismatches)} stat mismatches.")
    for item in missing:
        log("  DB ID NOT FOUND: " + repr(item))
    for item in mismatches:
        log("  STAT MISMATCH: " + json.dumps(item, ensure_ascii=False))
    if not mismatches:
        log("  No raw big-endian ATK/DEF mismatches against DB in this initial state.")
    return mismatches


def card_visibility_counts(cards):
    zones = {"Deck", "Hand", "Extra Deck"}
    result = Counter()
    samples = []
    for c in cards:
        if c.owner == "me":
            result["me_cards"] += 1
            if c.card_id:
                result["me_with_identity"] += 1
            else:
                result["me_without_identity"] += 1
        elif c.owner == "oppo":
            result["oppo_cards"] += 1
            if c.location in zones:
                result["oppo_hidden_zone_cards"] += 1
                if c.card_id:
                    result["oppo_hidden_zone_with_identity"] += 1
                    if len(samples) < 20:
                        samples.append((c.card_id, c.location, c.position, c.seq))
                else:
                    result["oppo_hidden_zone_without_identity"] += 1
            elif c.card_id:
                result["oppo_public_zone_with_identity"] += 1
    return result, samples


def run_worker(args, deck1, deck2, seed, report_path):
    setup_imports()
    from ygoenv import make as lowlevel_make
    from ygoenv.decoding import decode_all
    from ygoenv.init import init_ygopro
    from ygoenv.modes import GameMode, make_env_kwargs
    from ygoenv.paths import cards_db, deck_path

    lines = []
    def log(s=""):
        s = str(s)
        lines.append(s)
        print(s, flush=True)

    log("=" * 76)
    log(f"FINAL CHECK: {deck1} vs {deck2}, seed={seed}")
    init_ygopro([deck_path(deck1)], opponent_deck=deck2)

    base = make_env_kwargs(
        GameMode.PLAY_VS_OPPONENT,
        deck1=deck1, deck2=deck2, max_cards=args.max_cards,
        seed=seed, obs_format="raw",
    )

    # A. Initial-state and visibility comparison.
    env_true = lowlevel_make(**{**base, "oppo_info": True})
    env_false = lowlevel_make(**{**base, "oppo_info": False})
    try:
        obs_t, info_t = env_true.reset(seed=seed)
        obs_f, info_f = env_false.reset(seed=seed)
        cards_t, actions_t, hist_t = decode_all(obs_t)
        cards_f, actions_f, hist_f = decode_all(obs_f)

        log("INITIAL OBSERVATION")
        log(f"  raw differences true vs false: {compare_arrays(obs_t, obs_f)}")
        count_t, _ = card_visibility_counts(cards_t)
        count_f, samples_f = card_visibility_counts(cards_f)
        log(f"  oppo_info=True card identity counts: {dict(count_t)}")
        log(f"  oppo_info=False card identity counts: {dict(count_f)}")
        log("  oppo_info=False hidden-zone identity samples: " + repr(samples_f))
        if count_f["me_without_identity"]:
            log("  IMPORTANT: current-player cards are missing identities with "
                "oppo_info=False. This would prevent an agent from identifying "
                "its own cards from cards_.")
        if count_f["oppo_hidden_zone_with_identity"]:
            log("  WARNING: opponent hidden-zone identities appear in oppo_info=False.")
        if count_f["me_with_identity"] == 0:
            log("  CRITICAL: no current-player card identities are present in cards_.")

        log("  Initial card DB / raw-byte ATK-DEF audit (oppo_info=True):")
        card_db_audit(obs_t, cards_t, cards_db("en"), log)

        # B. Same seed and different-seed initial states, using fresh envs.
        sigs = {}
        parsed_seeds = parse_ints(args.seeds)
        for test_seed in parsed_seeds:
            env = lowlevel_make(**{**base, "oppo_info": True})
            try:
                o, _ = env.reset(seed=test_seed)
                sigs[test_seed] = {
                    "cards_": np.asarray(o["cards_"]).copy(),
                    "actions_": np.asarray(o["actions_"]).copy(),
                    "global_": np.asarray(o["global_"]).copy(),
                }
                c, _, _ = decode_all(o)
                hand = [x.card_id for x in c if x.owner == "me" and x.location == "Hand"]
                log(f"SEED {test_seed}: own opening-hand IDs={hand}")
            finally:
                env.close()
        if len(sigs) > 1:
            first_seed = parsed_seeds[0]
            for other_seed in parsed_seeds[1:]:
                diffs = compare_arrays(sigs[first_seed], sigs[other_seed])
                log(f"SEED VARIATION {first_seed} vs {other_seed}: {diffs}")
                if not diffs:
                    log("  WARNING: tested initial arrays are identical across these seeds.")
        else:
            log("Seed variation skipped: provide at least two seeds.")

        # C. Paired live duel. Step the same action index in both settings while
        # legal action arrays agree; inspect hidden-zone identities every step.
        log("LIVE VISIBILITY / TERMINAL CHECK")
        step = 0
        leak_events = []
        paired = True
        terminal_data = {}
        while step < args.max_duel_steps:
            a_t = np.asarray(obs_t["actions_"])
            a_f = np.asarray(obs_f["actions_"])
            if a_t.shape != a_f.shape or not np.array_equal(a_t, a_f):
                paired = False
                log(f"  Paired actions diverged at step {step + 1}; ending comparison.")
                break
            _, act_f, _ = decode_all(obs_f)
            if not act_f:
                log(f"  No legal actions at step {step + 1}.")
                break
            action_idx = 0
            next_t = env_true.step(np.asarray([action_idx], dtype=np.int32))
            next_f = env_false.step(np.asarray([action_idx], dtype=np.int32))
            obs_t, rew_t, term_t, trunc_t, info_t = next_t
            obs_f, rew_f, term_f, trunc_f, info_f = next_f
            step += 1

            cards_t, _, _ = decode_all(obs_t)
            cards_f, _, _ = decode_all(obs_f)
            counts_f, samples_f = card_visibility_counts(cards_f)
            if counts_f["oppo_hidden_zone_with_identity"]:
                event = {
                    "step": step,
                    "hidden_zone_identity_count": counts_f["oppo_hidden_zone_with_identity"],
                    "samples": samples_f,
                    "full_info_hidden_zone_count": card_visibility_counts(cards_t)[0][
                        "oppo_hidden_zone_cards"
                    ],
                }
                leak_events.append(event)
                if len(leak_events) <= 10:
                    log("  HIDDEN-ZONE IDENTITY CANDIDATE: " + json.dumps(event))

            done_t = bool(np.asarray(term_t).reshape(-1)[0] or np.asarray(trunc_t).reshape(-1)[0])
            done_f = bool(np.asarray(term_f).reshape(-1)[0] or np.asarray(trunc_f).reshape(-1)[0])
            if done_t or done_f:
                terminal_data = to_builtin({
                    "step": step,
                    "terminated_true": term_t,
                    "truncated_true": trunc_t,
                    "terminated_false": term_f,
                    "truncated_false": trunc_f,
                    "reward_true": rew_t,
                    "reward_false": rew_f,
                    "info_true": raw_info(info_t),
                    "info_false": raw_info(info_f),
                })
                log("  TERMINAL: " + json.dumps(terminal_data, ensure_ascii=False, default=repr))
                break
            if step <= 8 or step % 100 == 0:
                log(f"  step={step}, prompt={act_f[0].msg_name if act_f else 'none'}, "
                    f"hidden-zone IDs in masked view={counts_f['oppo_hidden_zone_with_identity']}")
        else:
            log(f"  Reached configured safety cap of {args.max_duel_steps} decisions.")

        log(f"  Paired trajectory remained aligned: {paired}")
        log(f"  Decisions executed: {step}")
        log(f"  Opponent hidden-zone identity candidate events: {len(leak_events)}")
        if not terminal_data:
            log("  No terminal state captured within the configured decision cap.")
        else:
            log("  Terminal info keys: " + repr(sorted(terminal_data["info_false"].keys())))
            log("  Note: the public info struct may not expose winner_ directly; "
                "this report records only fields actually returned by the binding.")
    finally:
        env_true.close()
        env_false.close()

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", default="tear:garnet,tear:tear")
    p.add_argument("--seeds", default="42,43")
    p.add_argument("--max-cards", type=int, default=80)
    p.add_argument("--max-duel-steps", type=int, default=1500)
    p.add_argument("--out", default="ygo_env_final_checks_output")
    p.add_argument("--_worker", nargs=3, metavar=("DECK1", "DECK2", "SEED"),
                   help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._worker:
        d1, d2, seed_text = args._worker
        return run_worker(args, d1, d2, int(seed_text), Path(args.out))

    pairs = parse_pairs(args.pairs)
    seeds = parse_ints(args.seeds)
    if not pairs or not seeds:
        p.error("At least one pair and seed are required.")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    summary = []
    for d1, d2 in pairs:
        for seed in seeds:
            report = outdir / f"{d1}_vs_{d2}_seed{seed}.txt"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--pairs", f"{d1}:{d2}", "--seeds", args.seeds,
                "--max-cards", str(args.max_cards),
                "--max-duel-steps", str(args.max_duel_steps),
                "--out", str(report), "--_worker", d1, d2, str(seed),
            ]
            print(f"\nRunning focused checks: {d1} vs {d2}, seed {seed}", flush=True)
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.stdout:
                print(result.stdout[-3500:], end="", flush=True)
            if result.stderr:
                print(result.stderr[-5000:], file=sys.stderr, flush=True)
            summary.append(f"{d1} vs {d2}, seed {seed}: exit={result.returncode}; report={report}")
    (outdir / "SUMMARY.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"\nFinished. Reports: {outdir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
