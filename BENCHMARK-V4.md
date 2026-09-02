# llama.cpp Volta GPU Optimizer — V4 validation

Date: 2026-09-02

V4 combines the V2 adaptive decode-priority scheduler with a Volta-specific optimization of the large-batch `MUL_MAT_ID` routing path. The project is intentionally limited to single-GPU GV100/SM70 systems. Its goal is higher useful throughput in both isolated and concurrent workloads without changing model quality or reducing generation performance.

## Test configuration

- NVIDIA GV100 / SM70, 32 GiB
- `llama.cpp` commit `3af988fabcf79fd81f8720505e684d2aa5bfc786`
- Qwen3.6 35B-A3B MTP, GGUF Q4_K_M
- KV cache Q8_0 for K and V
- four independent 131,072-token slots
- batch / ubatch: 3072 / 1024
- Flash Attention enabled
- MTP speculative decoding, maximum draft length 4
- no unified KV cache

No model weights, quantization parameters, KV-cache types, attention path, or GEMM arithmetic were changed.

## Implementation

The V2 fallback copied roughly one MiB of expert IDs from GPU to CPU for each large MoE routing operation. The CPU grouped tokens by expert, copied the forward and inverse maps back to the GPU, and synchronized the stream.

V4 performs the grouping on the GPU with the existing `mm_ids_helper` kernel. A single pass creates both maps. Only the 1,028-byte expert-boundary table returns to the CPU. The original V2 CPU route remains active below 32 tokens, avoiding extra CUDA-launch overhead during small decode batches.

When `GGML_CUDA_VOLTA_MOE_GPU_ROUTE=1` and at least three slots are generating, the scheduler reduces the admitted prompt slice to 75% of its adaptive value, subject to the existing minimum. This protects decode service while the faster GPU route advances the prefill.

## Isolated performance

| Workload | V2 | V4 | Change |
|---|---:|---:|---:|
| 8k prefill | 878.14 tok/s | 1,178.30 tok/s | +34.2% |
| 20k prefill | 850.82 tok/s | 1,108.43 tok/s | +30.3% |
| 1,024-token generation, six-run mean | 109.10 tok/s | 109.51 tok/s | +0.37% |

## Mixed workload validation

With fixed slots and one cold 20k prefill running alongside three 1,024-token generations:

| Measurement | V2 | V4 | Change |
|---|---:|---:|---:|
| Cold prefill | 414.03 tok/s | 467.36 tok/s | +12.9% |
| Generation aggregate | 114.09 tok/s | 115.45 tok/s | +1.2% |
| Prefill wall time | 49.42 s | 43.86 s | -11.2% |

Cold 50k A/B tests measured a prefill improvement between approximately 13% and 20%, depending on run order and MTP acceptance. MTP acceptance can materially change raw generation throughput, so fixed-slot measurements and isolated generation repetitions are used as the regression gates.

## Quality gate

The deterministic, temperature-zero quality test used the same 20,014-token prompt for V2 and V4 and requested 1,024 generated tokens. Results:

- prompt hashes identical;
- content hashes identical;
- 1,024/1,024 generated token IDs identical;
- functional checks identical.

Shorter deterministic checks at 512, 8,192, and 20,000 prompt tokens also matched exactly for 256/256 generated tokens.

## Nsight Systems evidence

One controlled 8k prefill produced the following trace comparison:

| Measurement | V2 | V4 |
|---|---:|---:|
| CUDA memcpy API calls | 3,002 | 2,018 |
| CUDA stream synchronizations | 11,439 | 10,455 |
| Expert-routing copy size | 1,047,584 B | 1,028 B |
| Routing copies | 984 | 984 |
| Captured span | 11.803 s | 9.350 s |
| GPU active share of span | 56.4% | 71.6% |

The kernel-compute sum stayed nearly unchanged, confirming that the speedup comes from removing CPU routing, large transfers, and idle gaps rather than reducing model work.

## Thermal observations

The fixed-slot 20k test reached 65 °C. The reversed cold 50k validation reached 78 °C, held the configured clocks, and reported no active thermal-throttling reason. Every automated test used an 84 °C emergency stop.

## Scope and limitations

- The GPU-routing optimization is intentionally restricted to SM70 and batches of at least 32 tokens.
- The scheduler environment guard is opt-in.
- Results are from one GV100 system and one MoE model.
- MTP acceptance causes run-to-run throughput variance under concurrent generation; compare fixed prompts, fixed slots, and both A/B orders.
- Future work on kernel-launch reduction and removal of the final expert-boundary synchronization is reserved for V5.
