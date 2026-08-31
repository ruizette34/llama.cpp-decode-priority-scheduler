# llama.cpp Decode-Priority Scheduler

An experimental `llama.cpp` server patch that protects active generation slots from long prompt-prefill batches. V2 adds an adaptive prompt budget and fair sharing between concurrent prefills.

The target workload is one GPU serving several concurrent agents: some slots are already decoding while another slot starts a large prompt. The stock continuous-batching scheduler can admit a large amount of prefill work into the next graph, causing visible stalls on the decoding slots. This patch adds an opt-in time-slicing policy.

Tested on:

- NVIDIA V100 / Volta, 32 GiB, CUDA architecture 70
- `llama.cpp` commit `3af988fabcf79fd81f8720505e684d2aa5bfc786`
- Qwen3.6 35B-A3B MTP, GGUF Q4_K_M
- four independent 131,072-token slots

## V2 status

V2 is the recommended version. It is running in production on the test system and was validated with cold 50k-token prompts under 1+1, 3+1, and 2+2 mixed workloads. V1 remains available as [decode-priority.patch](decode-priority.patch) for comparison; new deployments should use [decode-priority-v2.patch](decode-priority-v2.patch).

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

## Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 3af988fabcf79fd81f8720505e684d2aa5bfc786
git apply ../decode-priority-v2.patch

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

The [V2 systemd drop-in example](95-decode-priority-v2.conf) shows how to override an existing `llama-server.service`. Replace every placeholder before using it. The original V1 example is retained for reference.

## Tuning

- Increase `--decode-priority-steps` to protect generation more strongly, at the cost of slower prefill.
- Increase `--decode-priority-prefill` to allow larger adaptive prompt slices, at the cost of potentially longer periodic decode stalls.
- Decrease `--decode-priority-loss-pct` to protect generation more aggressively; increase it to favor prefill throughput.
- `--decode-priority-prefill-min` prevents the adaptive slice from shrinking below a useful amount.
- Keep the feature disabled if maximum aggregate throughput matters more than interactive generation latency.

## Status and limitations

This is an experimental out-of-tree patch, not an upstream `llama.cpp` feature. It was validated on one V100 workload and should be benchmarked again for other GPUs, models, context layouts, speculative decoding settings, and upstream commits.

The patch uses server-wide adaptive measurements. The requested loss percentage is a scheduling target, not a hard real-time guarantee. It does not implement deadlines, per-request priorities, or preemptible CUDA graphs.

## Development note

This patch was developed with AI assistance and validated against real hardware with reproducible workload measurements. The repository maintainer remains responsible for reviewing, testing, and publishing it.

## License

MIT. See [LICENSE](LICENSE).
