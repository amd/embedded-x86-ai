# Setup and tests. `make help` lists the targets.
#
# Random VLA regression. BACKEND is mujoco or sapien.
BACKEND ?= mujoco
COUNT ?= 100
TASK ?= stack2-training
# FastFlowLM, the Gemma 4 runtime of the NPU voice backend.
FLM_VERSION ?= 1.0.13

.PHONY: help install-flm setup setup-env setup-voice setup-sapien sapien-setup setup-motion setup-sam3 setup-kernel \
        check open-check notebooks test random random-stacking

help:
	@echo "make install-flm   install FastFlowLM, once (asks for your sudo password)"
	@echo "make setup         everything the tests and the notebooks need; safe to run again"
	@echo "make check         what is set up and what is missing (read-only, takes seconds)"
	@echo "make notebooks     set up, then start JupyterLab on the notebooks"
	@echo "make test          the automated tests"
	@echo "steps of setup: setup-env setup-voice setup-sapien setup-motion setup-sam3 setup-kernel"

install-flm:
	FLM_VERSION=$(FLM_VERSION) ./scripts/install_flm.sh

setup:
	./scripts/setup.sh

setup-env:
	./scripts/setup_env.sh

setup-voice:
	./scripts/setup_voice.sh

setup-sapien:
	./scripts/setup_sapien_env.sh

# The name before the setup targets of 2026-12-15.
sapien-setup: setup-sapien

setup-motion:
	./scripts/setup_motion.sh

setup-sam3:
	./scripts/setup_sam3_ref.sh

setup-kernel:
	./notebooks/run_notebooks.sh --kernel-only

check:
	@./scripts/check_setup.py

# What the editor runs when the folder is opened (.vscode/tasks.json): the kernel is registered when the
# environment exists, then the check says what is missing. It never starts the long setup.
open-check:
	@if [ -x .venv/bin/jupyter ]; then ./notebooks/run_notebooks.sh --kernel-only; fi
	@./scripts/check_setup.py || true

notebooks:
	./notebooks/run_notebooks.sh

# Some tests show the Qt utilization table, so they need a display: $DISPLAY, else :0; on a machine with neither
# (a shell without a desktop) xvfb-run gives the run a virtual one.
PYTEST = PYTHONPATH=src .venv/bin/python -m pytest tests -v --tb=short -rA -s

test:
	@if [ -z "$$DISPLAY" ] && [ ! -S /tmp/.X11-unix/X0 ] && command -v xvfb-run >/dev/null; then \
	  echo "no display: running on a virtual one (xvfb-run)"; \
	  xvfb-run -a env $(PYTEST); \
	else \
	  env DISPLAY=$${DISPLAY:-:0} $(PYTEST); \
	fi

random:
	./scripts/run_random_regression.sh $(COUNT) --backend $(BACKEND) $(if $(STEPS),--steps $(STEPS),)

random-stacking:
	./scripts/run_random_stacking_regression.sh --count $(COUNT) --backend $(BACKEND) --task $(TASK) $(if $(STEPS),--steps $(STEPS),)
