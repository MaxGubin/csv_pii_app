# CSV PII Filter

A desktop app that finds personal data (PII) in CSV files and writes a filtered copy. Detection
uses the multilingual GLiNER2 PII model `fastino/gliner2-privacy-filter-PII-multi` (42 entity types)
running on [Candle](https://github.com/huggingface/candle), on an NVIDIA GPU (CUDA) or on the CPU.
Everything runs locally.

![Columns view](docs/columns.png)

## Features

- **Column analysis:** the model checks the first rows of every column and suggests an action. For
  each column it shows the PII type, the share of cells with PII, and an example before → after.
- **Actions per column:**
  - **Keep**
  - **Mask:** letters and digits become `*`. Punctuation and email domains stay; optionally the
    last N characters stay visible.
  - **Redact:** `[EMAIL]` or `[REDACTED]`.
  - **Scrub PII in text:** only the PII inside free text is replaced, e.g. "Call [PHONE_NUMBER]".
  - **Pseudonymize:** a stable salted hash such as `ACCT_8c958d876056`; equal values stay equal,
    so joins and counts still work.
  - **Drop:** the column is removed.
- **Data preview:** the original data with the detected PII highlighted (hover a cell for the types
  and confidences), or the filtered result.
- **Settings:** confidence threshold, number of rows to analyze, and which of the 42 entity types to
  look for (grouped). Country and business dates are off by default. Settings are remembered between
  runs.
- **Files:** the delimiter (`,` `;` tab `|`) is detected automatically. Open files with the button,
  Ctrl+O, or drag and drop; Ctrl+S exports. Export runs in the background with progress, time left
  and a Cancel button. A cancelled or failed export leaves no partial file.
- **Without the model** (not downloaded, no network), suggestions fall back to column names, and
  scrubbing is disabled.

![Filtered data preview](docs/filtered.png)

## Build

```sh
# CPU only
cargo build --release

# With CUDA (GTX 1080 Ti = compute capability 6.1; needs the CUDA 12 toolkit with nvcc)
CUDA_COMPUTE_CAP=61 cargo build --release --features cuda --target-dir target-cuda
```

## Run

```sh
./target-cuda/release/csv_pii                          # GUI; uses the GPU if there is one
./target-cuda/release/csv_pii examples/customers.csv   # open a file directly
./target/release/csv_pii --device cpu                  # force the CPU

# No window: analyze, apply the suggested actions, write the file
./target-cuda/release/csv_pii input.csv --export output.csv
```

The model is read from `--model-dir DIR`, then `$CSV_PII_MODEL_DIR`, then a `model` folder next to the
program (as the installer puts it), then the Hugging Face cache. If it isn't in any of these, it is
downloaded from the Hugging Face Hub (about 1.2 GB). Builds with `--no-default-features` leave out
the download code and contain no network code at all; the Windows installer uses those. A model
folder must contain `config.json`, `encoder_config/config.json`, `tokenizer.json` and
`model.safetensors`.

With the CUDA build, `--device auto` (the default) uses the GPU when the NVIDIA driver and CUDA
libraries are present and a short GPU self-test passes; otherwise it uses the CPU.

## Examples

`examples/` has three files to try (also offered on the start screen):

| File | Shows |
|---|---|
| `customers.csv` | Structured records: names, emails, phones, SSNs, cards, IPs, birth dates |
| `support_tickets.csv` | PII inside free-text messages, in English, French, German and Spanish |
| `employees_eu.csv` | Semicolon-separated, accented names, IBANs, free-text remarks |

## How detection works

The model reads at most 512 tokens, and the prompt listing the entity types takes about 190 of
them. CSV cells are therefore **packed**: several cells of one column are joined into one model input,
with the column name in front as context, and the spans found are mapped back to their cells. Texts
that are too long are split at whitespace. This needs far fewer model calls than one call per cell.

A column is suggested for **Scrub** when it holds sentences, for **Pseudonymize** when it holds
identifiers (`account_id`, `username`, ...), and for **Mask** when at least 25% of its cells contain
PII. A column with fewer matches is kept but still shows what was found. Column names are a fallback
(and a hint shown as "by name").

## Performance (GTX 1080 Ti vs. CPU)

| Task | GPU | CPU |
|---|---|---|
| Analyze a 10–20 row example file | ~1 s | ~10 s |
| Export with scrubbing of a free-text column | ~38 rows/s | ~5 rows/s |
| Export with only mask / redact / pseudonymize / drop | file I/O speed | file I/O speed |

Scrubbing runs the model on every cell of the scrubbed columns, so that's where a GPU matters.

## Tests

```sh
cargo test --release                      # unit tests, plus model tests on CPU (skipped if no model)
CUDA_COMPUTE_CAP=61 cargo test --release --features cuda --target-dir target-cuda -- --nocapture
```

`tests/model.rs` runs the real model on the example files and checks the suggested actions, scrubbing,
chunking of long texts, and export (including cancel).

`src/bin/bench.rs` is the earlier Candle benchmark (`cargo run --release --bin bench -- --device cuda --model-dir DIR`).

## Patched crates in `vendor/`

- `gliner2` 0.1.3: `src/backends/candle/model.rs` creates its input tensors on the model's device
  instead of always on the CPU, so the CUDA build actually runs on the GPU.
- `candle-kernels` 0.10.2, used through `[patch.crates-io]`:
  - `src/compatibility.cuh`: the commented-out fallback `atomicAdd(__half*)` for GPUs below compute
    capability 7.0 is turned back on (Pascal / sm_61 support).
  - `src/moe/moe_wmma.cu` and `src/moe/moe_wmma_gguf.cu` are replaced with stubs, because
    tensor-core WMMA needs sm_70+. They abort if called; this model never calls them.
  - `build.rs`: on Linux the CUDA runtime is linked statically, so the program starts without
    CUDA installed. On Windows it stays `cudart64_12.dll`, which the installer ships.
- `candle-core` 0.10.2: only `Cargo.toml` changed. cudarc uses `dynamic-loading` instead of
  `dynamic-linking`, so the CUDA libraries are loaded when the GPU is first used, not at startup.
- `gliner2`: the model download code (`hf-hub`, `ureq`, `zip`) is behind a `download` feature.

## Windows

Two scripts in `scripts/`, run on an x64 Windows machine (a PC or a Google Cloud Windows Server VM):

- **`setup-windows.ps1`** (from an administrator PowerShell) installs Git, the Visual Studio 2022
  Build Tools with the x64 and ARM64 compilers, Rust with the ARM64 target, Inno Setup and the
  CUDA Toolkit (and, on a VM with an NVIDIA GPU, the driver). Then it builds the x64 and ARM64
  programs, exports an example file and runs the tests.

  ```powershell
  powershell -ExecutionPolicy Bypass -File setup-windows.ps1 -RepoUrl https://github.com/OWNER/csv_pii.git
  ```

  `-Cpu` skips CUDA. `-SourceDir` uses a copy of the project folder instead of cloning
  (default `C:\src\csv_pii`).

- **`build-installer.ps1`** builds the offline installer `dist\csv_pii-VERSION-setup.exe`
  (`installer\csv_pii.iss`, Inno Setup).
  - One installer covers x64 and ARM64 Windows 10/11.
  - It contains the x64 program (CPU + NVIDIA CUDA), the ARM64 program (CPU), the model, the CUDA
    DLLs (an optional component, x64 only), the example files and the licenses.
  - Size: about 1.3 GB of files (2.1 GB with the CUDA libraries), roughly 1–1.5 GB compressed.
  - It installs per user by default, without administrator rights. It adds the program to
    "Open with" for `.csv` files.
  - Silent install: `csv_pii-VERSION-setup.exe /VERYSILENT /SUPPRESSMSGBOXES`. Add `/ALLUSERS` to
    install for all users, or `/COMPONENTS=app` to install without the CUDA libraries.
  - Options: `-NoCuda`, `-NoArm64`, `-ModelDir DIR`, `-Split` (setup.exe plus .bin files).

On Windows the program has no console window. Started from a terminal, it prints `--help` and
`--export` output there; in PowerShell use `Start-Process -Wait -NoNewWindow` to wait for it.

The GPU needs an NVIDIA driver that supports the CUDA version used for the build: 570 or newer for
CUDA 12.8, the default. With an older driver, or no NVIDIA GPU, the program uses the CPU. The ARM64
program always uses the CPU: Windows on ARM has no CUDA.

## Portability

- **Linux CUDA build:** it starts on any x86-64 Linux, with or without the NVIDIA driver and CUDA
  libraries. It uses the GPU when `libcuda`, `libcublas`, `libcublasLt` and `libcurand` (CUDA 12)
  can be loaded. Its kernels are PTX for sm_61 (Pascal and newer).
- **Linux CPU build:** needs only the standard system libraries.
