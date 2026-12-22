# Reusable combo specifications

A combo is a JSON object with a `name` and an ordered `steps` array. The same
specification is used by the scripted demonstration collector, the combo
progress tracker, PPO, and evaluation.

Each step contains:

- `step`: human-readable sequence label used in logs. The collector's `--stop-after` counts entries in the JSON array.
- `description`: readable label for logs.
- `act` and `card`: the expected open-board action.
- `effect_id` (optional): further distinguishes activations such as Regulus.
- `prefer`: card IDs preferred for `SELECT_CARD` / `SELECT_TRIBUTE`.
- `prefer_unselect`: card IDs and multiplicities for multi-card selection.
- `activate`: effect card IDs to prioritise during chain/effect prompts.
- `option_index`: option to choose for `SELECT_OPTION` (defaults to 0).
- `place_choices`: ordered `place` values for `SELECT_PLACE` prompts. Any
  additional placement prompts default to the first legal option.
- `phase_id`: select a phase transition from `SELECT_IDLECMD` instead of an
  ordinary card action; the End Phase value is `512` (`PHASE_END`).

The collector uses the existing deterministic `BOARD_SETUP` execution mode
and records **every decision**, including resolver prompts, with the exact
legal-action index selected by the script. This is important: the policy must
learn both the open-board combo actions and the target/material/option choices
needed to resolve them. PPO fine-tuning and evaluation still run in
`PLAY_VS_OPPONENT` mode against the configured bot.

## Run the pipeline

From the repository root:

```bash
make combo-pipeline
```

This runs the scripted collector over multiple deterministic seeds and then
behaviour-clones the existing action-scoring policy. It does not launch PPO.
The defaults use the full `magistus fairy tail` deck and the five-card opening
hand from the known scripted run. Override `COMBO_DECK` and
`COMBO_OPENING_HAND` to collect demonstrations under a different setup.

Evaluate the cloned policy against the configured opponent:

```bash
make combo-evaluate
```

The report includes average combo steps, full-combo completion rate, wrong
actions, and out-of-order actions, in addition to duel outcomes.

Optional PPO fine-tuning:

```bash
make combo-finetune
```

The Makefile variables `COMBO_SPEC`, `COMBO_DECK`, `COMBO_OPENING_HAND`,
`COMBO_DEMO_SEEDS`, `COMBO_DATASET`, and `COMBO_BC_CHECKPOINT` can be
overridden on the command line.

## Add another combo

Create another JSON file using the same schema and set `COMBO_SPEC` to its
path. The scripted runner supports the prompt types listed above. If a new
combo needs a different resolver rule, extend the generic resolver rather than
putting combo-specific conditions into the policy or PPO trainer.

The behaviour-cloning dataset stores raw policy observations, legal-action
masks, selected action indices, combo progress, step indices, and seed IDs.
The trainer uses seed-separated validation when multiple seeds are present and
early-stops on validation loss. The resulting checkpoint can be loaded by PPO
with `--resume-weights-only`, which deliberately starts a fresh PPO optimizer.

## Second Fairy Tail route: Luna into Weaver

The Luna -> Genia -> Wiccat -> Weaver route has its own specification,
demonstration data, and checkpoint. It reuses the same deck and fixed opening
hand as the original Fairy Tail route, but keeps all generated artifacts
separate:

```bash
make combo-luna-weaver-pipeline
make combo-luna-weaver-evaluate
```

The dedicated targets also support `combo-luna-weaver-demos`,
`combo-luna-weaver-pretrain`, and `combo-luna-weaver-finetune`. The route
specification includes the End Phase transition before Alchemic Magician's
Super Polymerization Set effect.


## Train one shared model for multiple routes

After collecting and evaluating the individual routes, combine their existing
demonstration datasets and train a fresh shared policy:

```bash
make combo-combined-pipeline
```

By default this reads the original Fairy Tail and Luna -> Weaver datasets,
assigns the original route a 3:1 example weight, and writes the combined
dataset and new checkpoint under `runs/combined_combos/`. The combiner pads
each route's one-hot progress vector into a separate range of one shared
progress vector; it also remaps seed IDs so validation keeps each source game
together. The existing individual checkpoints are not used to initialize the
new model.

To rebuild only the combined dataset or retrain it separately:

```bash
make combo-combine-datasets
make combo-combined-pretrain
```

Evaluate each route using the shared checkpoint:

```bash
make combo-combined-evaluate
```

This evaluates the two routes separately; it does not yet make the policy
choose a route autonomously. The selected route is supplied to the evaluator
with `--combo-name`.
