# First playable agent

This package is deliberately separate from the `ygoenv` simulator. It contains
only the first agent-side integration layer.

## Run a random-legal duel

From the repository root, in the same Python environment where `ygoenv` is
installed:

```bash
python -m ygo_ai.play_random --deck tear --opponent-deck garnet --seed 42
```

The player agent samples uniformly from the non-zero rows of `actions_`. Those
rows are the engine-provided legal action candidates; the selected row index
is passed directly to `YGOEnv.step()`.

The opponent is the environment's built-in bot (`OpponentMode.BOT`, currently
GreedyAI), not another copy of this random agent. The runner explicitly uses
`oppo_info=False` so the player receives the normal player-facing observation.

## Initial reward mapping

The agreed terminal mapping is implemented in `ygo_ai.rewards`:

- Win: `+3`
- Loss: `-1`
- Draw: `+1`

The current native engine exposes a winner player index when it has one. It
does not yet expose a distinct draw signal; consequently, the runner reports
an absent/invalid winner as `unknown` with no reward rather than incorrectly
calling it a draw. The draw reward is ready for use once the environment can
identify draws unambiguously.

## What this is not yet

This is an integration smoke-test agent, not a learning model. It has no neural
network, replay buffer, PPO implementation, or training loop. Its purpose is
to prove that our code can consume observations, select only legal actions,
complete a duel, and retrieve the terminal result.

## Run a simulation batch

Run 100 independent duels with consecutive seeds:

```bash
python -m ygo_ai.simulate --deck tear --opponent-deck garnet \
    --games 100 --seed-start 42 --output results/tear_vs_garnet.json
```

The console prints aggregate outcomes, rates, decision counts, the maximum
number of legal action candidates seen, and card exposure/usage totals. The
optional JSON file also contains every individual game's result. Exposure is
the number of games in which one of our own card identities was visible in
the player's observations; usage counts selected actions associated with one
of those own card identities in the canonical action decoder. Actions without an associated card ID are not
included in per-card usage.

Unknown terminal winners and decision-limit exits are reported separately;
they are not silently counted as draws. Win/loss/draw rates use only resolved
games.


## PPO training

The first learning policy is a shared action scorer: it encodes the raw player-facing
card state, global state and action history, then scores every row in the engine's
legal-action list. Padded action rows are masked before sampling, so the policy can
only choose an action supplied by the engine.

Training uses terminal rewards only:

- Win: `+3`
- Loss: `-1`
- Confirmed draw: `+1`
- Unknown winner: `0` for this transition and logged as unknown (never assumed to be a draw)

The PPO implementation uses clipped policy updates, GAE, a value head, entropy
regularization and gradient clipping. Each rollout consists of complete duels
against the built-in GreedyAI opponent. The default device is CPU because CUDA
availability is not reliable in the current WSL setup.

The model receives the player-facing raw observation (`oppo_info=False`). It
also receives action history, but the historical card-ID bytes are zeroed until
the engine's rare hidden-target history path has been exhaustively audited. This
avoids accidentally training on card identities that should not be visible.

From `/tmp` (or another directory outside the repository root):

```bash
PYTHONPATH="$HOME/ygo-env/ygoenv:$HOME/ygo-env" \
python3 -m ygo_ai.train \
    --deck tear \
    --opponent-deck garnet \
    --games 4 \
    --games-per-update 2 \
    --seed-start 10000 \
    --output-dir "$HOME/ygo-env/runs/ppo_smoke"
```

This short run is an integration smoke test, not meaningful training. It should
create `latest.pt` and `training_log.json` in the output directory. Once verified,
increase `--games` substantially. `--games` is the target total game count stored
in the checkpoint; when resuming, specify a larger target to continue training.

Resume training:

```bash
PYTHONPATH="$HOME/ygo-env/ygoenv:$HOME/ygo-env" \
python3 -m ygo_ai.train \
    --deck tear --opponent-deck garnet \
    --games 1000 --resume "$HOME/ygo-env/runs/ppo_smoke/latest.pt" \
    --output-dir "$HOME/ygo-env/runs/ppo_smoke"
```

Evaluate a checkpoint on fresh seeds:

```bash
PYTHONPATH="$HOME/ygo-env/ygoenv:$HOME/ygo-env" \
python3 -m ygo_ai.evaluate \
    --checkpoint "$HOME/ygo-env/runs/ppo_smoke/latest.pt" \
    --deck tear --opponent-deck garnet \
    --games 100 --seed-start 50000
```

Evaluation is stochastic by default, matching the policy used during training.
Add `--deterministic` to choose the highest-scoring legal action at every decision.

The repository snapshot used to implement this currently contains `tear.ydk` and
`garnet.ydk`, but no D/D/D deck file. Use Tearlaments for the short integration
smoke test; use the intended D/D/D deck once it is added to `assets/deck/`.
