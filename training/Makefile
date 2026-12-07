PYTHON ?= uv run --with-requirements requirements.txt python
WORKERS ?= 8
WEIGHTS ?= ../models/rows.f32le
ARGS ?=

.PHONY: build train validate export

build:
	cargo build --release --locked --lib

train: RUN ?= work/run
train: SHELL := /bin/bash
train: build
	set -o pipefail; $(PYTHON) -u train.py --out "$(RUN)" --workers $(WORKERS) $(ARGS) | tee -a "$(RUN).log"

validate: build
	$(PYTHON) train.py --workers $(WORKERS) --validate --model $(WEIGHTS)

export:
	$(PYTHON) train.py --export $(EPOCH) $(if $(RUN),--out "$(RUN)") --model "$(WEIGHTS)"
