# ===== Config =====
SCRIPTS_REPO   := https://github.com/mycard/ygopro-scripts.git
SCRIPTS_DIR    := third_party/ygopro-scripts
# keep inside repo

# Always pull the latest database from the default branch (HEAD)
DATABASE_REPO  := https://raw.githubusercontent.com/mycard/ygopro-database/HEAD/locales
LOCALES        := en zh

# Where the built Python extension lands
YGOENV_PKG_DIR := ygoenv/ygoenv/ygopro
YGOENV_SO_GLOB := $(YGOENV_PKG_DIR)/ygopro_ygoenv*.so

# ===== Helper: fetch if newer =====
define FETCH_IF_NEWER
	@mkdir -p $(dir $@)
	curl -LsSf -z "$@" -o "$@" "$(1)"
	@echo "Fetched/kept up-to-date: $@"
endef

# ===== Phonies =====
.PHONY: all dev assets scripts py_install build_ext clean scripts/update scripts/link

# Default: get assets + scripts + install python pkg (no native rebuild)
all: assets scripts py_install

# Dev: also build the C++ extension with xmake
dev: assets scripts py_install build_ext

# ===== Python installs =====
py_install:
	pip install -e ./ygoenv

# ===== Build native extension via xmake =====
build_ext: $(YGOENV_SO_GLOB)

$(YGOENV_SO_GLOB):
	xmake f -m release -y
	xmake b ygopro_ygoenv

# ===== Scripts (card logic) =====
scripts: scripts/update scripts/link

# Always update/clone to the latest on the default branch
scripts/update:
	@# If SCRIPTS_DIR is a git repo, fast-forward to the default branch
	@if git -C "$(SCRIPTS_DIR)" rev-parse --is-inside-work-tree >/dev/null 2>&1; then \
		echo "Updating scripts repository..."; \
		default_branch=$$(git -C "$(SCRIPTS_DIR)" remote show origin | sed -n '/HEAD branch/s/.*: //p'); \
		if [ -z "$$default_branch" ]; then default_branch=main; fi; \
		git -C "$(SCRIPTS_DIR)" fetch origin "$$default_branch" --tags --prune; \
		git -C "$(SCRIPTS_DIR)" checkout -q "$$default_branch"; \
		git -C "$(SCRIPTS_DIR)" pull --ff-only origin "$$default_branch"; \
	else \
		echo "Recreating scripts directory (not a git repo or broken repo)..."; \
		rm -rf "$(SCRIPTS_DIR)"; \
		mkdir -p "$$(dirname "$(SCRIPTS_DIR)")"; \
		echo "Cloning scripts repository fresh..."; \
		git clone --depth=1 "$(SCRIPTS_REPO)" "$(SCRIPTS_DIR)"; \
	fi


scripts/link:
	@mkdir -p scripts
	ln -sfn "../$(SCRIPTS_DIR)" scripts/script
	@echo "Linked scripts -> scripts/script"

# ===== Assets (card DB + strings) =====
assets: $(LOCALES)

$(LOCALES): % : assets/locale/%/cards.cdb assets/locale/%/strings.conf

assets/locale/en assets/locale/zh:
	mkdir -p $@

assets/locale/en/cards.cdb: assets/locale/en
	$(call FETCH_IF_NEWER,$(DATABASE_REPO)/en-US/cards.cdb)

assets/locale/en/strings.conf: assets/locale/en
	$(call FETCH_IF_NEWER,$(DATABASE_REPO)/en-US/strings.conf)

assets/locale/zh/cards.cdb: assets/locale/zh
	$(call FETCH_IF_NEWER,$(DATABASE_REPO)/zh-CN/cards.cdb)

assets/locale/zh/strings.conf: assets/locale/zh
	$(call FETCH_IF_NEWER,$(DATABASE_REPO)/zh-CN/strings.conf)

# ===== Cleanup =====
clean:
	rm -r runs/*











































PYTHON          ?= python3
YGO_PYTHONPATH  := $(CURDIR)/ygoenv:$(CURDIR)

RUNS_DIR        := $(CURDIR)/runs
FAIRY_TAIL_DIR      := $(RUNS_DIR)/fairy_tail
CUSTOM_STAGE_DIR ?= $(RUNS_DIR)/custom_hand
CUSTOM_STAGE_CHECKPOINT ?= $(CUSTOM_STAGE_DIR)/latest.pt
CUSTOM_OPENING_HAND ?= 96228804 94145021

# Training
TRAIN_GAMES      ?= 10000
OPPONENT         ?= Branded
TRAIN_SEED       ?= 0
GAMES_PER_UPDATE ?= 10
CHECKPOINT_EVERY ?= 100
# "Magistus Fairy Tail"
DECK             ?= "Magistus Fairy Tail"

# Evaluation
EVAL_GAMES       ?= 200
EVAL_SEED        ?= 30000

STAGE_CHECKPOINT ?= $(FAIRY_TAIL_DIR)/latest.pt

# ===== AI training =====
.PHONY: training custom-training evaluation

training:
	@mkdir -p "$(FAIRY_TAIL_DIR)"
	@if [ -f "$(STAGE_CHECKPOINT)" ]; then \
		echo "Resuming training from $(STAGE_CHECKPOINT)"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck $(DECK) \
			--opponent-deck $(OPPONENT) \
			--games $(TRAIN_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--checkpoint-every $(CHECKPOINT_EVERY) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(FAIRY_TAIL_DIR)" \
			--resume "$(STAGE_CHECKPOINT)"; \
	else \
		echo "Starting training from scratch"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck $(DECK) \
			--opponent-deck $(OPPONENT) \
			--games $(TRAIN_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--checkpoint-every $(CHECKPOINT_EVERY) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(FAIRY_TAIL_DIR)"; \
	fi


# ===== AI training with a fixed opening hand =====
# Defaults to Regulus + Droll & Lock Bird. Uses the same deck/opponent/training
# settings as 'training', but keeps its checkpoint and log in a separate folder.
custom-training:
	@mkdir -p "$(CUSTOM_STAGE_DIR)"
	@if [ -f "$(CUSTOM_STAGE_CHECKPOINT)" ]; then \
		echo "Resuming custom-hand training from $(CUSTOM_STAGE_CHECKPOINT)"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck $(DECK) \
			--opponent-deck $(OPPONENT) \
			--games $(TRAIN_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--checkpoint-every $(CHECKPOINT_EVERY) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(CUSTOM_STAGE_DIR)" \
			--opening-hand $(CUSTOM_OPENING_HAND) \
			--resume "$(CUSTOM_STAGE_CHECKPOINT)"; \
	else \
		echo "Starting custom-hand training from scratch"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck $(DECK) \
			--opponent-deck $(OPPONENT) \
			--games $(TRAIN_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--checkpoint-every $(CHECKPOINT_EVERY) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(CUSTOM_STAGE_DIR)" \
			--opening-hand $(CUSTOM_OPENING_HAND); \
	fi


# ===== AI evaluation =====
eval:
	@mkdir -p "$(FAIRY_TAIL_DIR)"
	@echo "Running stochastic evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(STAGE_CHECKPOINT)" \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--summary-only \
		--output "$(FAIRY_TAIL_DIR)/evaluation_$(OPPONENT)_stochastic.json"

	@echo "Running deterministic evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(STAGE_CHECKPOINT)" \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--deterministic \
		--summary-only \
		--output "$(FAIRY_TAIL_DIR)/evaluation_$(OPPONENT)_deterministic.json"

# ===== Random baseline evaluation =====
RANDOM_EVAL_OUTPUT ?= $(FAIRY_TAIL_DIR)/evaluation_$(OPPONENT)_random.json

eval-random:
	@mkdir -p "$(FAIRY_TAIL_DIR)"
	@echo "Running random-action baseline evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.simulate \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--output "$(RANDOM_EVAL_OUTPUT)"


# ===== Individual evaluation traces =====
EVAL_TRACE_GAMES ?= 1
EVAL_TRACE_SEED ?= 30000
EVAL_TRACE_DIR ?= $(FAIRY_TAIL_DIR)/eval_traces

# ===== Individual evaluation games with traces =====
eval-traces:
	@set -e; \
	mkdir -p "$(EVAL_TRACE_DIR)"; \
	opening_hand=$$(echo "$(CUSTOM_OPENING_HAND)" | tr ' ' ','); \
	echo "Running $(EVAL_TRACE_GAMES) individual evaluation games..."; \
	for i in $$(seq 1 $(EVAL_TRACE_GAMES)); do \
		seed=$$(($(EVAL_TRACE_SEED) + i - 1)); \
		game=$$(printf "%03d" $$i); \
		echo ""; \
		echo "===== Evaluation game $$game (seed $$seed) ====="; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
			--checkpoint "$(STAGE_CHECKPOINT)" \
			--deck $(DECK) \
			--opponent-deck $(OPPONENT) \
			--games 1 \
			--seed-start $$seed \
			--opening-hand "$$opening_hand" \
			--deterministic \
			--trace-dir "$(EVAL_TRACE_DIR)"; \
	done; \
	echo ""; \
	echo "Evaluation traces saved in $(EVAL_TRACE_DIR)"


clean-eval-traces:
	rm -rf "$(EVAL_TRACE_DIR)"

eval-full:
	@mkdir -p "$(FAIRY_TAIL_DIR)"
	@echo "Running stochastic evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(STAGE_CHECKPOINT)" \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--output "$(FAIRY_TAIL_DIR)/evaluation_$(OPPONENT)_stochastic.json"

	@echo "Running deterministic evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(STAGE_CHECKPOINT)" \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--deterministic \
		--output "$(FAIRY_TAIL_DIR)/evaluation_$(OPPONENT)_deterministic.json"

format-script:
	python3 scripts/format_trace.py runs/fairy_tail/eval_traces/game_$(EVAL_TRACE_SEED).json
format-script-all:
	python3 scripts/format_trace.py runs/fairy_tail/eval_traces

zip:
	rm data.zip || true
	zip data.zip runs/fairy_tail/training_log.json combo.txt runs/fairy_tail/eval_traces/*

run: custom-training eval-traces format-script zip
	powershell.exe -c "[console]::beep(200,500)"










































# ===== Scripted combo learning pipeline =====
# Demonstrations are generated by the known-good scripted executor. Keep this
# deck/hand separate from the PPO defaults above so the collector can use the
# full combo deck even when DECK is a smaller curriculum deck.
COMBO_SPEC             ?= combos/fairy_tail.json
COMBO_DECK             ?= magistus fairy tail
COMBO_OPENING_HAND     ?= 96228804 86937530 25311006 24224830 94145021
COMBO_OPENING_HANDS_FILE ?=
COMBO_DEMO_SEEDS       ?= 32
COMBO_DEMO_SEED_START  ?= 42000
COMBO_DATASET          ?= runs/fairy_tail/demonstrations.npz
COMBO_RUN_LOG          ?= runs/fairy_tail/collector/attempt.json
COMBO_STOP_AFTER       ?= 22
COMBO_BC_CHECKPOINT    ?= runs/fairy_tail/behavior_cloning.pt
COMBO_BC_EPOCHS        ?= 150
COMBO_PPO_GAMES        ?= 1000
COMBO_EVAL_GAMES       ?= 100
COMBO_EVAL_SEED_START  ?= 52000
COMBO_EVAL_OUTPUT      ?= runs/fairy_tail/evaluation_bc.json
COMBO_EVAL_CHECKPOINT   ?= $(COMBO_BC_CHECKPOINT)
COMBO_PPO_DIR          ?= runs/fairy_tail/ppo
COMBO_DEVICE           ?= cpu

.PHONY: combo-demos combo-pretrain combo-pipeline combo-evaluate combo-finetune

# Stage 1: execute the combo with a scripted resolver and record the policy's
# exact observation/action labels at every decision, including resolver prompts.
combo-demos:
	@if [ -n "$(COMBO_OPENING_HANDS_FILE)" ]; then \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) scripts/collect_combo_demonstrations.py \
			--deck "$(COMBO_DECK)" --combo-spec "$(COMBO_SPEC)" \
			--opening-hands-file "$(COMBO_OPENING_HANDS_FILE)" \
			--seed $(COMBO_DEMO_SEED_START) --num-seeds $(COMBO_DEMO_SEEDS) \
			--stop-after $(COMBO_STOP_AFTER) --output "$(COMBO_RUN_LOG)" \
			--record-demonstrations "$(COMBO_DATASET)"; \
	else \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) scripts/collect_combo_demonstrations.py \
			--deck "$(COMBO_DECK)" --combo-spec "$(COMBO_SPEC)" \
			--opening-hand $(COMBO_OPENING_HAND) \
			--seed $(COMBO_DEMO_SEED_START) --num-seeds $(COMBO_DEMO_SEEDS) \
			--stop-after $(COMBO_STOP_AFTER) --output "$(COMBO_RUN_LOG)" \
			--record-demonstrations "$(COMBO_DATASET)"; \
	fi

# Stage 2: supervised pretraining. Early stopping selects the best validation
# checkpoint instead of blindly running every epoch.
combo-pretrain:
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.behavior_cloning \
		--dataset "$(COMBO_DATASET)" \
		--output "$(COMBO_BC_CHECKPOINT)" \
		--epochs $(COMBO_BC_EPOCHS) \
		--device $(COMBO_DEVICE)

# Stages 1 + 2. PPO fine-tuning is deliberately separate and optional.
combo-pipeline:
	$(MAKE) combo-demos
	$(MAKE) combo-pretrain

# Evaluate the cloned policy before deciding whether PPO fine-tuning is needed.
empty :=
space := $(empty) $(empty)
comma := ,
COMBO_OPENING_HAND_CSV ?= $(subst $(space),$(comma),$(strip $(COMBO_OPENING_HAND)))

combo-evaluate:
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(COMBO_EVAL_CHECKPOINT)" \
		--deck "$(COMBO_DECK)" \
		--opponent-deck $(OPPONENT) \
		--games $(COMBO_EVAL_GAMES) \
		--seed-start $(COMBO_EVAL_SEED_START) \
		--deterministic \
		--opening-hand "$(COMBO_OPENING_HAND_CSV)" \
		--output "$(COMBO_EVAL_OUTPUT)"

# Stage 3: optional PPO fine-tuning from the cloned policy. Optimizer state is
# intentionally reset because behavioural cloning uses a different objective.
combo-finetune:
	@mkdir -p "$(COMBO_PPO_DIR)"
	@if [ -f "$(COMBO_PPO_DIR)/latest.pt" ]; then \
		echo "Resuming existing PPO fine-tuning checkpoint"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck "$(COMBO_DECK)" \
			--opponent-deck $(OPPONENT) \
			--games $(COMBO_PPO_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(COMBO_PPO_DIR)" \
			--opening-hand $(COMBO_OPENING_HAND) \
			--combo-spec "$(COMBO_SPEC)" \
			--resume "$(COMBO_PPO_DIR)/latest.pt"; \
	else \
		echo "Starting PPO fine-tuning from behavioural-cloning weights"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck "$(COMBO_DECK)" \
			--opponent-deck $(OPPONENT) \
			--games $(COMBO_PPO_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(COMBO_PPO_DIR)" \
			--opening-hand $(COMBO_OPENING_HAND) \
			--combo-spec "$(COMBO_SPEC)" \
			--resume "$(COMBO_BC_CHECKPOINT)" \
			--resume-weights-only; \
	fi

# Separate artifacts and convenience targets for the Luna -> Weaver route.
LUNA_WEAVER_DIR          ?= runs/fairy_tail_luna_weaver
LUNA_WEAVER_SPEC         ?= combos/fairy_tail_luna_weaver.json
LUNA_WEAVER_DATASET      ?= $(LUNA_WEAVER_DIR)/demonstrations.npz
LUNA_WEAVER_RUN_LOG      ?= $(LUNA_WEAVER_DIR)/collector/attempt.json
LUNA_WEAVER_CHECKPOINT   ?= $(LUNA_WEAVER_DIR)/behavior_cloning.pt
LUNA_WEAVER_EVAL_OUTPUT ?= $(LUNA_WEAVER_DIR)/evaluation_bc.json
LUNA_WEAVER_PPO_DIR      ?= $(LUNA_WEAVER_DIR)/ppo

.PHONY: combo-luna-weaver-demos combo-luna-weaver-pretrain combo-luna-weaver-pipeline combo-luna-weaver-evaluate combo-luna-weaver-finetune

combo-luna-weaver-demos:
	$(MAKE) combo-demos \
		COMBO_SPEC="$(LUNA_WEAVER_SPEC)" \
		COMBO_STOP_AFTER=15 \
		COMBO_DATASET="$(LUNA_WEAVER_DATASET)" \
		COMBO_RUN_LOG="$(LUNA_WEAVER_RUN_LOG)"

combo-luna-weaver-pretrain:
	$(MAKE) combo-pretrain \
		COMBO_DATASET="$(LUNA_WEAVER_DATASET)" \
		COMBO_BC_CHECKPOINT="$(LUNA_WEAVER_CHECKPOINT)"

combo-luna-weaver-pipeline:
	$(MAKE) combo-luna-weaver-demos
	$(MAKE) combo-luna-weaver-pretrain

combo-luna-weaver-evaluate:
	$(MAKE) combo-evaluate \
		COMBO_EVAL_CHECKPOINT="$(LUNA_WEAVER_CHECKPOINT)" \
		COMBO_EVAL_OUTPUT="$(LUNA_WEAVER_EVAL_OUTPUT)"

combo-luna-weaver-finetune:
	$(MAKE) combo-finetune \
		COMBO_SPEC="$(LUNA_WEAVER_SPEC)" \
		COMBO_DATASET="$(LUNA_WEAVER_DATASET)" \
		COMBO_BC_CHECKPOINT="$(LUNA_WEAVER_CHECKPOINT)" \
		COMBO_PPO_DIR="$(LUNA_WEAVER_PPO_DIR)"

# ===== Shared behaviour-cloning model for multiple scripted combos =====
# Optional: collect fresh route demonstrations from curated, varied hands.
# ===== Shared behaviour-cloning model for multiple scripted combos =====
# Each pinned starter is guaranteed; the environment randomly fills the rest
# of the five-card opening hand from the main deck using the per-run seed.
COMBINED_DEMO_RUNS             ?= 500
COMBINED_DEMO_MAX_ATTEMPTS     ?= 2500
COMBINED_DEMO_SEED_START       ?= 42000
COMBINED_LUNA_DEMO_SEED_START  ?= 47000
COMBINED_DEMO_STOP_AFTER       ?= 999
COMBINED_REGULUS_REQUIRED_HAND ?= 96228804 86937530
COMBINED_LUNA_REQUIRED_HAND    ?= 86937530

.PHONY: combo-combined-demos
combo-combined-demos:
	@mkdir -p "$(COMBINED_COMBO_DIR)/collector"
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) scripts/collect_combo_demonstrations.py \
		--deck "$(COMBO_DECK)" \
		--combo-spec "$(COMBINED_ORIGINAL_SPEC)" \
		--opening-hand $(COMBINED_REGULUS_REQUIRED_HAND) \
		--seed $(COMBINED_DEMO_SEED_START) \
		--num-successful-runs $(COMBINED_DEMO_RUNS) \
		--max-attempts $(COMBINED_DEMO_MAX_ATTEMPTS) \
		--stop-after $(COMBINED_DEMO_STOP_AFTER) \
		--output "$(COMBINED_COMBO_DIR)/collector/regulus_attempt.json" \
		--record-demonstrations "$(COMBINED_ORIGINAL_DATASET)"
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) scripts/collect_combo_demonstrations.py \
		--deck "$(COMBO_DECK)" \
		--combo-spec "$(COMBINED_LUNA_SPEC)" \
		--opening-hand $(COMBINED_LUNA_REQUIRED_HAND) \
		--seed $(COMBINED_LUNA_DEMO_SEED_START) \
		--num-successful-runs $(COMBINED_DEMO_RUNS) \
		--max-attempts $(COMBINED_DEMO_MAX_ATTEMPTS) \
		--stop-after $(COMBINED_DEMO_STOP_AFTER) \
		--output "$(COMBINED_COMBO_DIR)/collector/luna_attempt.json" \
		--record-demonstrations "$(COMBINED_LUNA_DATASET)"

COMBINED_COMBO_DIR          ?= runs/combined_combos
COMBINED_COMBO_DATASET      ?= $(COMBINED_COMBO_DIR)/demonstrations.npz
COMBINED_COMBO_CHECKPOINT   ?= $(COMBINED_COMBO_DIR)/behavior_cloning.pt
COMBINED_ORIGINAL_DATASET   ?= runs/fairy_tail/demonstrations.npz
COMBINED_LUNA_DATASET       ?= runs/fairy_tail_luna_weaver/demonstrations.npz
COMBINED_ORIGINAL_SPEC      ?= combos/fairy_tail.json
COMBINED_LUNA_SPEC          ?= combos/fairy_tail_luna_weaver.json
COMBINED_ORIGINAL_WEIGHT    ?= 3
COMBINED_BC_EPOCHS          ?= 1000

.PHONY: combo-combine-datasets combo-combined-pretrain combo-combined-pipeline combo-combined-evaluate

combo-combine-datasets:
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) scripts/combine_combo_datasets.py \
		--dataset "$(COMBINED_ORIGINAL_DATASET)" \
		--spec "$(COMBINED_ORIGINAL_SPEC)" \
		--repeat $(COMBINED_ORIGINAL_WEIGHT) \
		--dataset "$(COMBINED_LUNA_DATASET)" \
		--spec "$(COMBINED_LUNA_SPEC)" \
		--repeat 1 \
		--output "$(COMBINED_COMBO_DATASET)"

combo-combined-pretrain:
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.behavior_cloning \
		--dataset "$(COMBINED_COMBO_DATASET)" \
		--output "$(COMBINED_COMBO_CHECKPOINT)" \
		--epochs $(COMBINED_BC_EPOCHS) \
		--device $(COMBO_DEVICE)

combo-combined-pipeline:
	$(MAKE) combo-combined-demos
	$(MAKE) combo-combine-datasets
	$(MAKE) combo-combined-pretrain

# Evaluate the shared policy once. It chooses its route from the duel state.
COMBINED_EVAL_GAMES      ?= 200
COMBINED_EVAL_SEED_START ?= 62000
COMBINED_EVAL_OUTPUT     ?= $(COMBINED_COMBO_DIR)/evaluation_autonomous.json

combo-combined-evaluate:
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(COMBINED_COMBO_CHECKPOINT)" \
		--deck "$(COMBO_DECK)" \
		--opponent-deck $(OPPONENT) \
		--games $(COMBINED_EVAL_GAMES) \
		--seed-start $(COMBINED_EVAL_SEED_START) \
		--deterministic \
		--output "$(COMBINED_EVAL_OUTPUT)"

# Fine-tune the route-independent combined checkpoint with PPO.
COMBINED_PPO_DIR    ?= $(COMBINED_COMBO_DIR)/ppo
COMBINED_PPO_GAMES  ?= 10000

.PHONY: combo-combined-finetune
combo-combined-finetune:
	@mkdir -p "$(COMBINED_PPO_DIR)"
	@if [ -f "$(COMBINED_PPO_DIR)/latest.pt" ]; then \
		echo "Resuming combined PPO fine-tuning"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck "$(COMBO_DECK)" \
			--opponent-deck $(OPPONENT) \
			--games $(COMBINED_PPO_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(COMBINED_PPO_DIR)" \
			--resume "$(COMBINED_PPO_DIR)/latest.pt"; \
	else \
		echo "Starting combined PPO from route-independent behaviour-cloning weights"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck "$(COMBO_DECK)" \
			--opponent-deck $(OPPONENT) \
			--games $(COMBINED_PPO_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(COMBINED_PPO_DIR)" \
			--resume "$(COMBINED_COMBO_CHECKPOINT)" \
			--resume-weights-only; \
	fi
