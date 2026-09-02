# Installation

This project targets one NVIDIA Volta GPU (GV100 / SM70) per `llama-server` process. V4 is recommended. V1 and V2 remain available for reproducibility and rollback.

## Choose a version

| Version | Stable release name | Patch | Intended use |
|---|---|---|---|
| V1 | Volta GPU Optimizer V1 — Decode Priority | `decode-priority.patch` | Original fixed decode-priority scheduler |
| V2 | Volta GPU Optimizer V2 — Adaptive Concurrency | `decode-priority-v2.patch` | Adaptive scheduler and concurrent-prefill fairness |
| V4 | Volta GPU Optimizer V4 — MoE GPU Routing | `decode-priority-v4.patch` | Recommended: V2 plus SM70 MoE prefill acceleration |

V3 was an experimental branch and is intentionally not published as an installable release.

The older patch filenames remain unchanged for backward compatibility. Release titles, documentation, and future versions follow the `Volta GPU Optimizer Vn — Feature` convention.

## Requirements

- Linux x86-64;
- an NVIDIA GV100 / SM70 GPU and a working NVIDIA driver;
- a CUDA toolkit accepted by the pinned `llama.cpp` revision;
- Git, CMake, Ninja, and a C++ compiler.

On Debian or Ubuntu, the non-CUDA build tools can be installed with:

```bash
sudo apt update
sudo apt install -y git build-essential cmake ninja-build
```

Confirm that the GPU and CUDA compiler are visible before building:

```bash
nvidia-smi
nvcc --version
```

## Quick installation

The helper creates a new source and build directory. It does not overwrite an existing `llama.cpp` checkout, edit systemd, or replace a running server.

```bash
git clone https://github.com/ruizette34/llama.cpp-volta-gpu-optimizer.git
cd llama.cpp-volta-gpu-optimizer
bash install.sh v4
```

Use `v1` or `v2` instead of `v4` to build an older release. The resulting server is printed at the end; by default it is under `llama.cpp-v4/build/bin/llama-server`.

To choose another new source directory:

```bash
bash install.sh v4 /absolute/path/to/llama.cpp-v4
```

## Manual installation

Use a clean, dedicated checkout so the original server remains available for immediate rollback:

```bash
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-v4
cd llama.cpp-v4
git checkout --detach 3af988fabcf79fd81f8720505e684d2aa5bfc786
git apply --check ../llama.cpp-volta-gpu-optimizer/decode-priority-v4.patch
git apply ../llama.cpp-volta-gpu-optimizer/decode-priority-v4.patch

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DLLAMA_BUILD_SERVER=ON

cmake --build build --target llama-server -j "$(nproc)"
```

For V1 or V2, change both the directory suffix and patch filename. All published versions use the same pinned upstream commit.

## Verify the binary

```bash
./build/bin/llama-server --version
./build/bin/llama-server --help | grep -A 8 decode-priority
```

V1 exposes three decode-priority options. V2 and V4 expose five. A V4 build also contains the SM70 GPU-routing code, enabled at runtime with:

```bash
export GGML_CUDA_VOLTA_MOE_GPU_ROUTE=1
```

## Configure a service

Start from the template matching the selected version:

- V1: `examples/90-decode-priority.conf`;
- V2: `95-decode-priority-v2.conf`;
- V4: `99-volta-moe-v4.conf`.

Copy the template outside the repository, replace every placeholder path and model argument, then point `ExecStart` at the newly built binary. Keep the previous service file and binary until the new build has passed a health check and a short generation test.

Example activation after reviewing the edited drop-in:

```bash
sudo cp ./99-volta-moe-v4.conf /etc/systemd/system/llama-server.service.d/99-volta-moe-v4.conf
sudo systemctl daemon-reload
sudo systemctl restart llama-server
sudo systemctl --no-pager --full status llama-server
```

Do not use the example unchanged: its paths and model name are placeholders.

## Roll back

Because each version is built in a separate directory, rollback only requires restoring the previous `ExecStart` and environment lines, then reloading and restarting the service. Model files and KV-cache quality settings do not need to change.

## Future releases

Future stable versions will keep the same layout:

- one complete patch named `decode-priority-vN.patch`;
- one matching configuration template;
- a release note and benchmark report;
- a new `install.sh` selector;
- the same pinned-base and `git apply --check` validation documented in the release.

Experimental revisions will not be presented as installable stable versions.
