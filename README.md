# candle-bench

Benchmarks the GLiNER2 PII model `fastino/gliner2-privacy-filter-PII-multi` with
[Candle](https://github.com/huggingface/candle), on CPU or on an NVIDIA GPU.
It uses the 42 PII labels from the litert-samples `text_classification` sample.

## Build

```sh
# CPU only (no CUDA dependencies)
cargo build --release

# CUDA (GTX 1080 Ti = compute capability 6.1; needs CUDA 12 toolkit and nvcc)
CUDA_COMPUTE_CAP=61 cargo build --release --features cuda --target-dir target-cuda
```

## Run

```sh
M=~/.cache/huggingface/hub/models--fastino--gliner2-privacy-filter-PII-multi/snapshots/<rev>
./target/release/candle-bench      --device cpu  --model-dir $M
./target-cuda/release/candle-bench --device cuda --model-dir $M
```

Options: `--text "..."`, `--repeat-text N` (repeats the text N times to make longer
input, up to the model's 512-token limit), `--iters 15`, `--warmup 3`.

The model folder must contain `config.json`, `encoder_config/config.json`, `tokenizer.json`
and `model.safetensors`.

## Patched crates in `vendor/`

- `gliner2` 0.1.3: `src/backends/candle/model.rs` creates its input tensors on the model's
  device instead of always on the CPU, so the CUDA build actually runs on the GPU.
- `candle-kernels` 0.10.2 (Pascal / sm_61 support), used through `[patch.crates-io]`:
  - `src/compatibility.cuh`: the commented-out fallback `atomicAdd(__half*)` for GPUs below
    compute capability 7.0 is turned back on.
  - `src/moe/moe_wmma.cu` and `src/moe/moe_wmma_gguf.cu` are replaced with stubs, because
    tensor-core WMMA needs sm_70+. They abort if called; this model never calls them.

## Portability

The CUDA binary is linked against `libcuda.so.1`, `libcublas.so.12`, `libcurand.so.10` and
`libcudart.so.12`, so it won't start on a computer without the NVIDIA driver and the CUDA 12
libraries, even with `--device cpu`. Its kernels are PTX for sm_61, so they run on Pascal and
newer GPUs. The CPU binary only needs the standard system libraries.

## Results on GTX 1080 Ti (median per call, end to end)

| Tokens | Candle GPU | Candle CPU | LiteRT, best setup (always pads to 512 tokens) |
|---|---|---|---|
| 221 | 64 ms | 554 ms | ~1,037 ms (CPU, 10 threads) |
| 480 | 205 ms | 2,058 ms | ~1,037 ms (CPU, 10 threads) |
