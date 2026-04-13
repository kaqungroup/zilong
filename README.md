# zilong

A lightweight inference framework for Mixture-of-Experts (MoE) models, built on top of llama.cpp with dynamic expert offloading.

## Get Started

### Installation dependencies

```
sudo apt update
sudo apt install build-essential cmake ccache libcurl4-openssl-dev ninja-build
```

**CUDA is also required.**

### Build

```
git clone https://github.com/jklincn/zilong.git
cd zilong

# Build llama.cpp
./scripts/build_llama_cpp.sh

# Build zilong
uv sync
```

### Run

Usage is the same as [llama-server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server). 

Simply replace `llama-server` with `zilong`.

Example: [scripts/run_zilong.sh](scripts/run_zilong.sh)

## Development Setup

```
uv sync --extra dev
```

