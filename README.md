# n4-llama-probe

**Status: proof of concept.**

A minimal Rust program that drives [llama.cpp](https://github.com/ggml-org/llama.cpp)
through the [`llama-cpp-2`](https://crates.io/crates/llama-cpp-2) crate. It shows that a
GGUF model can be loaded fully onto a CUDA GPU, run with greedy decoding, and timed, all
from about 70 lines of Rust.

## What it does

1. Initialises the llama.cpp backend and loads the GGUF with every layer offloaded to the GPU.
2. Creates a 2048-token context, tokenizes the prompt and runs one prefill batch.
3. Greedily samples up to `n_tokens` tokens, streaming them to stdout, and stops early at end-of-generation.
4. Prints prefill and decode throughput in tokens per second.

## Requirements

- Rust toolchain with edition 2024 support (1.85+)
- CMake and a C/C++ compiler (the crate builds llama.cpp from source)
- CUDA toolkit (`nvcc`) and an NVIDIA GPU, because the `cuda` feature is enabled in `Cargo.toml`.
  If you want a CPU-only build, remove `features = ["cuda"]`.
- A GGUF model file

## Run

```sh
cargo build --release
./target/release/n4-llama-probe /path/to/model.gguf "The capital of Turkey is" 64
```

Arguments: `MODEL.gguf` (required), `prompt` (optional), `n_tokens` (optional, default 64).

The output ends with a line like this (illustrative numbers):

```
--- prefill 6 tok 410.2 tok/s | decode 64 tok 95.3 tok/s
```

(The numbers depend on your model and GPU.)
