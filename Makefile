PYTHON ?= .venv/bin/python
CONFIG ?= configs/cpu.json
CHECKPOINT ?= checkpoints/step_2000.pt
PROMPT ?= fn main() {
MAX_TOKENS ?= 150

.PHONY: help setup setup-gpu collect prepare tokenizer tokenize \
        data test train resume generate pipeline clean

help:
	@echo "RustLM - Available commands"
	@echo "make setup       - Setup local CPU environment"
	@echo "make setup-gpu   - Install remote GPU dependencies"
	@echo "make collect     - Collect Rust repositories"
	@echo "make prepare     - Clean and split documents"
	@echo "make tokenizer   - Train BPE tokenizer"
	@echo "make tokenize    - Generate binary datasets"
	@echo "make data        - Execute complete data pipeline"
	@echo "make test        - Test model architecture"
	@echo "make train       - Train model"
	@echo "make resume      - Resume from checkpoint"
	@echo "make generate    - Generate text"
	@echo "make pipeline    - Prepare, test and train"
	@echo "make clean       - Remove Python cache files"

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PYTHON) -m pip install numpy tokenizers tqdm

setup-gpu:
	$(PYTHON) -m pip install numpy tokenizers tqdm

collect:
	$(PYTHON) scripts/collect_data.py

prepare:
	$(PYTHON) scripts/prepare_data.py

tokenizer:
	$(PYTHON) scripts/train_tokenizer.py

tokenize:
	$(PYTHON) scripts/tokenize_data.py

data:
	$(MAKE) collect
	$(MAKE) prepare
	$(MAKE) tokenizer
	$(MAKE) tokenize

test:
	$(PYTHON) test_model.py

train:
	$(PYTHON) train.py --config $(CONFIG)

resume:
	$(PYTHON) train.py --config $(CONFIG) --resume $(CHECKPOINT)

generate:
	$(PYTHON) generate.py \
		--checkpoint $(CHECKPOINT) \
		--prompt "$(PROMPT)" \
		--max-tokens $(MAX_TOKENS)

pipeline:
	$(MAKE) data
	$(MAKE) test
	$(MAKE) train

clean:
	find . -path './.venv' -prune -o \
		-type d -name '__pycache__' -exec rm -rf {} +