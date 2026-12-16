# Linux Makefile for Qwen4-35B-A3B Engine (SM75 Turing / SM80 Ampere A100 & PG199 / SM86 / SM89)
# Usage:
#   make                  # auto-detects GPU via nvidia-smi (e.g. sm_80 on A100/PG199)
#   make ARCH=sm_80       # explicit Ampere A100 / PG199
#   make ARCH=sm_75       # explicit Turing RTX 2080 Ti
#   make ARCH=fat         # multi-arch fat binary (sm_75 + sm_80 + sm_86 + sm_89)
#   make clean

ARCH ?= auto
OUT  ?= qwen4-sm75

.PHONY: all clean

all:
	@bash scripts/build_linux.sh "$(ARCH)"

clean:
	rm -rf build/linux_obj "$(OUT)"
