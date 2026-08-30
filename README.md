# llama.cpp Decode-Priority Scheduler

An experimental `llama.cpp` server patch that protects active generation slots from long prompt-prefill batches.

The target workload is one GPU serving several concurrent agents: some slots are already decoding while another slot starts a large prompt. The stock continuous-batching scheduler can admit a large amount of prefill work into the next graph, causing visible stalls on the decoding slots. This patch adds an opt-in time-slicing policy.

Tested on:

- NVIDIA V100 / Volta, 32 GiB, CUDA architecture 70
- `llama.cpp` commit `3af988fabcf79fd81f8720505e684d2aa5bfc786`
- Qwen3.6 35B-A3B MTP, GGUF Q4_K_M
- four independent 131,072-token slots

## What it adds

Three server options:

```text
--decode-priority
--decode-priority-steps N
--decode-priority-prefill N
```

When no slot is decoding, prompt prefill can use the normal full batch. When at least one slot is decoding, the scheduler admits at most `N` prompt tokens, then runs a configured number of decode-only scheduler iterations before admitting more prefill work.

The feature is disabled by default, so applying the patch alone does not change existing behavior.

## Recommended V100 starting point

```text
--batch-size 3072
--ubatch-size 1024
--decode-priority
--decode-priority-steps 16
--decode-priority-prefill 512
```

This profile deliberately prioritizes generation latency. With three active generation slots, a new 20k-token prefill takes longer than it would alone.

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

## Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 3af988fabcf79fd81f8720505e684d2aa5bfc786
git apply ../decode-priority.patch

cmake -S . -B build-decode-priority -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DLLAMA_BUILD_SERVER=ON

cmake --build build-decode-priority --target llama-server -j
```

Run `build-decode-priority/bin/llama-server --help` and verify that the three `decode-priority` options are present.

## Example configuration

The [systemd drop-in example](examples/90-decode-priority.conf) shows how to override an existing `llama-server.service`. Replace every placeholder before using it.

## Tuning

- Increase `--decode-priority-steps` to protect generation more strongly, at the cost of slower prefill.
- Increase `--decode-priority-prefill` to finish large prompts faster, at the cost of longer periodic decode stalls.
- Keep the feature disabled if maximum aggregate throughput matters more than interactive generation latency.

## Status and limitations

This is an experimental out-of-tree patch, not an upstream `llama.cpp` feature. It was validated on one V100 workload and should be benchmarked again for other GPUs, models, context layouts, speculative decoding settings, and upstream commits.

The patch uses a server-wide scheduling counter. It does not implement deadlines, per-request priorities, or preemptible CUDA graphs.

## Development note

This patch was developed with AI assistance and validated against real hardware with reproducible workload measurements. The repository maintainer remains responsible for reviewing, testing, and publishing it.

## License

MIT. See [LICENSE](LICENSE).
