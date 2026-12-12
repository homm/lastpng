PYTHON ?= uv run --with-requirements requirements.txt python
WORKERS ?= 8
WEIGHTS ?= ../models/rows.f32le
ARGS ?=
TEACHER_ARG = $(if $(TEACHER),--teacher "$(TEACHER)")

ifneq ($(filter train label-strips export,$(MAKECMDGOALS)),)
ifeq ($(strip $(RUN)),)
$(error RUN is required. Specify RUN=work/<name>)
endif
endif

.PHONY: build train validate export label-strips

build:
	cargo build --release --locked --lib

train: SHELL := /bin/bash
train: build
	mkdir -p "$(dir $(RUN))"
	set -o pipefail; $(PYTHON) -u train.py $(TEACHER_ARG) --out "$(RUN)" --workers $(WORKERS) $(ARGS) 2>&1 | tee -a "$(RUN).log"


label-strips: SHELL := /bin/bash
label-strips: build
	mkdir -p "$(RUN)"
	set -o pipefail; $(PYTHON) -u train.py $(TEACHER_ARG) --out "$(RUN)" --workers $(WORKERS) --labels-only $(ARGS) 2>&1 | tee -a "$(RUN).log"

validate: build
	$(PYTHON) train.py --workers $(WORKERS) --validate --model $(WEIGHTS)

export:
	$(PYTHON) train.py --export $(EPOCH) --out "$(RUN)" --model "$(WEIGHTS)"
