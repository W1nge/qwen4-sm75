# Linux Makefile for Qwen4-35B-A3B Omni-Silicon Engine (SM75 / SM80 / SM86 / SM89 / SM90+ / Fatbin)
# Usage:
#   make                  # auto-detects GPU via nvidia-smi (e.g. sm_80 on A100/PG199, sm_86 on RTX 3090)
#   make ARCH=sm_80       # explicit Ampere A100 / PG199
#   make ARCH=sm_86       # explicit Ampere RTX 3090 / 3080 Ti / 3060
#   make ARCH=sm_89       # explicit Ada RTX 4090 / 4080 / 4070 / L40S
#   make ARCH=sm_75       # explicit Turing RTX 2080 Ti
#   make ARCH=fat         # multi-arch fat binary (auto CUDA 12.8+ sm_90/sm_120 + PTX fallback)
#   make OUT=qwen4-engine # optional custom binary name
#   make clean

ARCH ?= auto
OUT  ?= qwen4-sm75

.PHONY: all fat clean

all:
	@OUT="$(OUT)" bash scripts/build_linux.sh "$(ARCH)"

fat:
	@OUT="$(OUT)" bash scripts/build_linux.sh fat

clean:
	rm -rf build/linux_obj* "$(OUT)"
