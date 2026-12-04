# ygo-env final focused checks

This is a read-only follow-up diagnostic. It does not patch engine files or
modify decks/database contents.

## What it checks

- **Own-card identity preservation:** verifies that `oppo_info=False` still
  provides identities for cards controlled by the agent. This matters because
  hiding the opponent's cards must not also hide the agent's own hand/field.
- **Opponent hidden zones:** counts identities in the opponent's Deck, Hand,
  and Extra Deck during paired gameplay. Any visible identity is reported as
  a candidate; a legitimate reveal may be expected, so chronology matters.
- **ATK/DEF:** compares raw bytes (big-endian), decoded values, and database
  values. Unknown stat sentinel values are compared as unsigned 16-bit values.
- **Seed variation:** compares initial `cards_`, `actions_`, and `global_` arrays
  across the requested seeds and prints the agent's opening-hand IDs.
- **Terminal behavior:** runs a paired duel until terminal or the safety cap,
  recording terminated/truncated flags, rewards, and every info field returned.

## Run

Extract this directory into the `~/ygo-env/` checkout:

```bash
cd ~/ygo-env
python3 ygo_env_final_checks/final_checks.py
```

Defaults: `tear:garnet` and `tear:tear`, seeds 42 and 43, up to 1500 decisions
per duel. Output goes to `ygo_env_final_checks_output/`.

Each report now checks all requested seeds for opening-state variation, while
its duel uses the seed named in that report. Terminal information is recursively
converted from NumPy/native nested structures before being printed.

A shorter run:

```bash
python3 ygo_env_final_checks/final_checks.py --pairs tear:garnet --seeds 42,43 --max-duel-steps 400
```

Capture console output:

```bash
python3 ygo_env_final_checks/final_checks.py 2>&1 | tee final_checks.log
```

## Important interpretation

- If `oppo_info=False` shows zero IDs for the agent's own cards, that is a
  serious observation-path issue, even if legal actions remain available.
- Hidden-zone identity candidates need chronology review; a card explicitly
  revealed by a game effect can legitimately become known.
- ATK/DEF discrepancies are shown with raw bytes, big-endian reconstruction,
  decoder output, and database value. Runtime-modified values and special
  sentinels must be considered before treating a mismatch as a bug.
- Terminal info is limited to what the native binding actually exports.
  The C++ internal winner field may not be exposed through the public info dict.
