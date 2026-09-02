# llama.cpp Volta GPU Optimizer

An experimental `llama.cpp` optimization series dedicated exclusively to single-GPU NVIDIA Volta systems (GV100 / SM70). Its goal is to improve useful performance everywhere: isolated prefill, isolated generation, and mixed concurrent workloads, without reducing model or KV-cache quality.

V2 protects active generation slots from long prompt-prefill batches. V4 additionally accelerates MoE expert routing on SM70 while preserving the V2 generation policy and the isolated-generation baseline.

The target workload is one GPU serving several concurrent agents: some slots are already decoding while another slot starts a large prompt. The stock continuous-batching scheduler can admit a large amount of prefill work into the next graph, causing visible stalls on the decoding slots. This patch adds an opt-in time-slicing policy.

Tested on:

- NVIDIA V100 / Volta, 32 GiB, CUDA architecture 70
- `llama.cpp` commit `3af988fabcf79fd81f8720505e684d2aa5bfc786`
- Qwen3.6 35B-A3B MTP, GGUF Q4_K_M
- four independent 131,072-token slots

## V4 status

V4 is the recommended version for NVIDIA GV100/SM70 MoE workloads. It is running in production on the test system and was validated against V2 with cold 20k- and 50k-token mixed workloads. V2 remains available as [decode-priority-v2.patch](decode-priority-v2.patch); new Volta deployments should use [decode-priority-v4.patch](decode-priority-v4.patch).

V4 keeps the same model weights, GGUF quantization, KV-cache types, and matrix-multiplication paths. Deterministic validation produced identical output for all 1,024 generated tokens after a 20k-token prompt.

## Stable release names

| Tag | Release name | Main contribution |
|---|---|---|
| `v1.0.0` | Volta GPU Optimizer V1 — Decode Priority | Fixed prefill time-slicing to protect active generation |
| `v2.0.0` | Volta GPU Optimizer V2 — Adaptive Concurrency | Adaptive prompt budget and fair concurrent-prefill sharing |
| `v4.0.0` | Volta GPU Optimizer V4 — MoE GPU Routing | SM70 GPU-side expert routing plus the V2 scheduler |

V3 was experimental and is not a stable release. Historical patch filenames are retained so existing links and installation instructions continue to work.

## Project scope

- NVIDIA Volta only: GV100 / CUDA architecture SM70;
- one GPU per server process;
- dense and MoE models, with current V4 priority on MoE prefill;
- single-task use: prefill alone or generation alone;
- multitask use: concurrent generations and prefills;
- higher useful throughput and better concurrency without any quality reduction.

Other GPU architectures, multi-GPU execution, and hardware-specific autotuning are outside the current scope.

## Install

For a clean V4 build on Linux:

```bash
git clone https://github.com/ruizette34/llama.cpp-volta-gpu-optimizer.git
cd llama.cpp-volta-gpu-optimizer
bash install.sh v4
```

The installer also accepts `v1` and `v2`, uses separate source/build directories, and refuses to overwrite an existing path. See [INSTALL.md](INSTALL.md) for requirements, manual installation, systemd templates, verification, rollback, and the convention for future releases.

## What it adds

Five server options:

```text
--decode-priority
--decode-priority-steps N
--decode-priority-prefill N
--decode-priority-prefill-min N
--decode-priority-loss-pct N
```

When no slot is decoding, prompt prefill can use the normal full batch. When at least one slot is decoding, the scheduler measures decode cost and prompt cost, calculates a prompt slice from the requested generation-loss budget, and clamps it between the configured minimum and maximum. It then runs a configured number of decode-only scheduler iterations before admitting more prompt work. If several prefills are pending, each admitted slice is shared fairly between them.

The feature is disabled by default, so applying the patch alone does not change existing behavior.

On SM70, V4 moves large-batch MoE expert-ID grouping from the CPU to an existing CUDA helper. It creates the forward and inverse routing maps in one GPU pass and keeps the original CPU route for batches below 32 tokens. When three or more slots are generating, setting `GGML_CUDA_VOLTA_MOE_GPU_ROUTE=1` also applies a conservative prompt-slice guard to protect decoding.

## Recommended V100 starting point

```text
--batch-size 3072
--ubatch-size 1024
--decode-priority
--decode-priority-steps 16
--decode-priority-prefill 512
--decode-priority-prefill-min 8
--decode-priority-loss-pct 5
```

This profile deliberately prioritizes generation latency. Large prefills take longer than they would alone while active decode slots are protected.

## Results

### V4 Volta MoE validation

- Isolated prefill: +34.2% at 8k and +30.3% at 20k versus V2.
- Three generations plus one prefill: +12.9% at 20k with fixed slots and +13% to +20% across cold 50k A/B orders.
- Fixed-slot 20k mixed generation aggregate: +1.2% versus V2.
- Isolated generation: +0.37% across six candidate-first repetitions.
- Quality gate: 1,024/1,024 generated tokens identical after a 20k prompt.
- No quantization or KV-cache change; no thermal-throttling event.

Nsight Systems on one 8k prefill showed 984 fewer CUDA copies and synchronizations. The per-routing copy fell from 1,047,584 bytes to 1,028 bytes, and GPU-active share of the captured interval rose from 56.4% to 71.6%.

See [BENCHMARK-V4.md](BENCHMARK-V4.md) for the protocol, measurements, and limitations.

### One hot generation plus one cold 20k prefill

| Measurement | Previous production profile | Patched profile |
|---|---:|---:|
| Batch / ubatch | 256 / 256 | 3072 / 1024 |
| Generation during prefill | ~7.6 observed content events/s | 55.40 generated tokens/s |
| Generation inter-event p95 | 501.8 ms | 34.0 ms |
| Longest generation pause | 4.65 s | 0.76 s |
| 20k prefill throughput | 504.9 tokens/s | 529.6 tokens/s |
| 20k prefill wall time | 44.70 s | 38.47 s |

These are end-to-end workload results with different batch settings, not an isolated single-variable comparison.

### Three hot generations plus a fourth cold 20k prefill

- Generation speed per hot slot: 27.36, 32.25, and 32.43 tokens/s
- Prefill: 20,006 tokens in 61.97 s, or 331.60 tokens/s
- Generation inter-event p95: 84.75–90.78 ms
- Longest periodic pause: 843 ms

See [BENCHMARK.md](BENCHMARK.md) for the full summary.

### V2 cold 50k validation

| Mixed workload | Effective generation loss | Prefill throughput | V2 improvement over V1 |
|---|---:|---:|---:|
| 1 generation + 1 prefill | 6.85% | 447.58 tokens/s | New reference case |
| 3 generations + 1 prefill | 4.06% | 239.27 tokens/s | Server generation +41.7% |
| 2 generations + 2 prefills | 0.46% | 431.44 tokens/s aggregate | Server generation +59.1% |

The server was restarted before these tests to clear the RAM prompt cache. Every cold request reported `prompt_n = 50001`. In the 3+1 case, generation p99 pauses fell from roughly 0.85 s on V1 to roughly 0.19 s on V2.

See [BENCHMARK-50K.md](BENCHMARK-50K.md) for controls, server/effective throughput, latency percentiles, GPU measurements, and test interpretation.

## Manual apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 3af988fabcf79fd81f8720505e684d2aa5bfc786
git apply ../decode-priority-v4.patch

cmake -S . -B build-decode-priority -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DLLAMA_BUILD_SERVER=ON

cmake --build build-decode-priority --target llama-server -j
```

Run `build-decode-priority/bin/llama-server --help` and verify that the five `decode-priority` options are present.

## Example configuration

The [V4 systemd drop-in example](99-volta-moe-v4.conf) shows how to enable the Volta MoE route and scheduler guard. Replace every placeholder before using it. The V1 and V2 examples remain available for comparison.

## Tuning

- Increase `--decode-priority-steps` to protect generation more strongly, at the cost of slower prefill.
- Increase `--decode-priority-prefill` to allow larger adaptive prompt slices, at the cost of potentially longer periodic decode stalls.
- Decrease `--decode-priority-loss-pct` to protect generation more aggressively; increase it to favor prefill throughput.
- `--decode-priority-prefill-min` prevents the adaptive slice from shrinking below a useful amount.
- Keep the feature disabled if maximum aggregate throughput matters more than interactive generation latency.

## Status and limitations

This is an experimental out-of-tree patch, not an upstream `llama.cpp` feature. V4 is intentionally limited to GV100/SM70 for the new GPU-routing path. It was validated on one V100 workload and should be benchmarked again for other Volta cards, models, context layouts, speculative decoding settings, and upstream commits.

The patch uses server-wide adaptive measurements. The requested loss percentage is a scheduling target, not a hard real-time guarantee. It does not implement deadlines, per-request priorities, or preemptible CUDA graphs.

## Development note

This patch was developed with AI assistance and validated against real hardware with reproducible workload measurements. The repository maintainer remains responsible for reviewing, testing, and publishing it.

## License

MIT. See [LICENSE](LICENSE).
