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
STAGE1_DIR      := $(RUNS_DIR)/custom_hand
CUSTOM_STAGE_DIR ?= $(RUNS_DIR)/custom_hand
CUSTOM_STAGE_CHECKPOINT ?= $(CUSTOM_STAGE_DIR)/latest.pt
CUSTOM_OPENING_HAND ?= 96228804 94145021

# Training
TRAIN_GAMES      ?= 500
OPPONENT         ?= Branded
TRAIN_SEED       ?= 0
GAMES_PER_UPDATE ?= 10
CHECKPOINT_EVERY ?= 100
# "Magistus Fairy Tail"
DECK             ?= "magistus fairy tail"

# Evaluation
EVAL_GAMES       ?= 200
EVAL_SEED        ?= 30000

STAGE_CHECKPOINT ?= $(STAGE1_DIR)/latest.pt

# ===== AI training =====
.PHONY: training custom-training evaluation

training:
	@mkdir -p "$(STAGE1_DIR)"
	@if [ -f "$(STAGE_CHECKPOINT)" ]; then \
		echo "Resuming training from $(STAGE_CHECKPOINT)"; \
		PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.train \
			--deck $(DECK) \
			--opponent-deck $(OPPONENT) \
			--games $(TRAIN_GAMES) \
			--games-per-update $(GAMES_PER_UPDATE) \
			--checkpoint-every $(CHECKPOINT_EVERY) \
			--seed-start $(TRAIN_SEED) \
			--output-dir "$(STAGE1_DIR)" \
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
			--output-dir "$(STAGE1_DIR)"; \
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
	@mkdir -p "$(STAGE1_DIR)"
	@echo "Running stochastic evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(STAGE_CHECKPOINT)" \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--summary-only \
		--output "$(STAGE1_DIR)/evaluation_$(OPPONENT)_stochastic.json"

	@echo "Running deterministic evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(STAGE_CHECKPOINT)" \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--deterministic \
		--summary-only \
		--output "$(STAGE1_DIR)/evaluation_$(OPPONENT)_deterministic.json"

# ===== Random baseline evaluation =====
RANDOM_EVAL_OUTPUT ?= $(STAGE1_DIR)/evaluation_$(OPPONENT)_random.json

eval-random:
	@mkdir -p "$(STAGE1_DIR)"
	@echo "Running random-action baseline evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.simulate \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--output "$(RANDOM_EVAL_OUTPUT)"


# ===== Individual evaluation traces =====
EVAL_TRACE_GAMES ?= 1
EVAL_TRACE_SEED ?= 30006
EVAL_TRACE_DIR ?= $(STAGE1_DIR)/eval_traces

# ===== Individual evaluation games with traces =====
eval-traces:
	@mkdir -p "$(EVAL_TRACE_DIR)"
	@echo "Running $(EVAL_TRACE_GAMES) individual evaluation games..."
	@for i in $$(seq 1 $(EVAL_TRACE_GAMES)); do \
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
			--deterministic \
			--trace-dir "$(EVAL_TRACE_DIR)"; \
	done
	@echo ""
	@echo "Evaluation traces saved in $(EVAL_TRACE_DIR)"


clean-eval-traces:
	rm -rf "$(EVAL_TRACE_DIR)"

eval-full:
	@mkdir -p "$(STAGE1_DIR)"
	@echo "Running stochastic evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(STAGE_CHECKPOINT)" \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--output "$(STAGE1_DIR)/evaluation_$(OPPONENT)_stochastic.json"

	@echo "Running deterministic evaluation..."
	PYTHONPATH="$(YGO_PYTHONPATH)" $(PYTHON) -m ygo_ai.evaluate \
		--checkpoint "$(STAGE_CHECKPOINT)" \
		--deck $(DECK) \
		--opponent-deck $(OPPONENT) \
		--games $(EVAL_GAMES) \
		--seed-start $(EVAL_SEED) \
		--deterministic \
		--output "$(STAGE1_DIR)/evaluation_$(OPPONENT)_deterministic.json"

EVAL_TRACE_INPUT ?= 30006
format-script:
	python3 scripts/format_trace.py runs/custom_hand/eval_traces/game_$(EVAL_TRACE_INPUT).json
format-script-all:
	python3 scripts/format_trace.py runs/custom_hand/eval_traces

zip:
	zip data.zip runs/custom_hand/training_log.json combo.txt runs/* runs/custom_hand/eval_traces/* runs/custom_hand/eval_traces/game_30005.json

run: training eval-traces format-script zip

testing:
	PYTHONPATH="$HOME/ygo-env/ygoenv:$HOME/ygo-env" \
	python3 -m scripts.manual_test --seed 30000