YGO-ENV FOCUSED VISIBILITY REGRESSION

Purpose
-------
Runs paired native environments with oppo_info=True and oppo_info=False to
check the observation mask's identity-visibility semantics and compare action
history snapshots. It does not edit project source, decks, or engine settings.

Requirements
------------
- Run from the ygo-env repository root (~/ygo-env).
- The native extension must already be rebuilt with the observation visibility
  patch.
- Python dependencies used by ygo-env must be installed.

Run
---
    python3 ygo_visibility_regression/focused_visibility_regression.py

Defaults: tear vs garnet, seed 42, 150 decisions, action index 0.

The script passes max_cards=80, matching ygo-env's DEFAULT_MAX_CARDS.

Interpretation
--------------
- MASK PASS means the mask identity bit agrees with the expected visibility
  for our own cards and opponent field cards in the full-info observation.
- HISTORY PASS / no divergence means the paired environments' history
  signatures remained consistent. This is a useful regression signal, but it
  does NOT by itself prove that spec_to_card_id() was exercised on an automatic
  action targeting a hidden opponent card.
- A candidate hidden-opponent ID in normal-info history is flagged for review;
  it is not automatically proof of a leak because history records do not
  identify the source card/spec in enough detail.

No rebuild is required for this Python-only diagnostic correction.
