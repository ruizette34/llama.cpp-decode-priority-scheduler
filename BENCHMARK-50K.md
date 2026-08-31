# 50k-context concurrency validation

Date: 2026-08-30

Configuration:

- Qwen3.6 35B-A3B MTP Q4_K_M
- four 131,072-token slots
- `--batch-size 3072`
- `--ubatch-size 1024`
- `--decode-priority-steps 16`
- `--decode-priority-prefill 512`
- 50,001 prompt tokens per context
- 4,096 generated tokens per hot request

## Generation-only controls

### Three hot generations, no prefill

- Per slot: 30.38, 33.24, and 26.99 tokens/s
- Server aggregate: 90.61 tokens/s
- Effective aggregate: 79.04 tokens/s
- GPU: 80.61% average, 136.03 W average

### Two hot generations, no prefill

- Per slot: 44.08 and 45.59 tokens/s
- Server aggregate: 89.68 tokens/s
- Effective aggregate: 87.75 tokens/s
- GPU: 79.28% average, 147.53 W average

## Scenario 1: three hot generations plus one cold 50k prefill

- Generation per slot: 21.20, 22.67, and 21.95 tokens/s
- Generation aggregate: 65.83 tokens/s
- Aggregate generation loss versus the 50k control: 27.35%
- Inter-event p95: 125.36–125.87 ms
- Inter-event p99: 840.87–856.09 ms
- Longest periodic pause: 1.79 s
- Prefill: 50,001 tokens in 212.81 s
- Prefill rate: 238.84 tokens/s
- GPU: 80.64% average, 133.33 W average, 169.17 W maximum

## Scenario 2: two hot generations plus two cold 50k prefills

- Generation per slot: 26.61 and 27.24 tokens/s
- Generation aggregate: 53.85 tokens/s
- Aggregate generation loss versus the 50k control: 39.95%
- Inter-event p95: 84.36–84.41 ms
- Inter-event p99: 831.59–843.93 ms
- Longest periodic pause: 2.27 s
- Prefills: 100,002 tokens in 235.59 s wall time
- Aggregate prefill rate: 424.48 tokens/s
- GPU: 78.68% average, 133.92 W average, 172.97 W maximum

The two prefills were not scheduled fairly. One request evaluated its prompt for 178.28 s at 280.46 tokens/s and completed in 182.46 s. The other waited for much of the run, then evaluated for 65.15 s at 767.50 tokens/s and completed in 235.58 s.

## Interpretation

The scheduler patch prevents the severe generation collapse observed with the original scheduler, but it does not make prefill free. On the exact 50k controls, generation loses about 27% with one concurrent prefill and 40% with two concurrent prefills.

GPU utilization and power do not increase materially during the mixed workloads. The current implementation time-slices decode and prefill on the same execution path rather than filling otherwise-idle GPU resources concurrently.

Two improvements remain:

1. distribute each admitted prefill slice fairly across all pending prompt slots;
2. investigate actual concurrent decode/prefill CUDA execution or a stricter adaptive decode-latency budget.

## Adaptive scheduler v2 validation

Date: 2026-08-31

The v2 scheduler adds a measured adaptive prompt budget and fair sharing between
pending prompt slots. The retained production settings are:

- `--decode-priority-steps 16`
- `--decode-priority-prefill 512`
- `--decode-priority-prefill-min 8`
- `--decode-priority-loss-pct 5`

The server was restarted before this validation to clear the RAM prompt cache.
Every cold request below reports `prompt_n = 50001`, confirming that the entire
prompt was evaluated.

### One generation plus one cold 50k prefill

- Identical deterministic generation without prefill: 85.03 tokens/s
- Generation with the cold prefill: 79.21 tokens/s
- Generation loss: 6.85%
- Cold prefill: 447.58 tokens/s

### Three generations plus one cold 50k prefill

- Immediate generation-only control: 91.25 tokens/s server aggregate and 85.91
  tokens/s effective aggregate
- Mixed generation: 93.30 tokens/s server aggregate and 82.42 tokens/s effective
  aggregate
- Effective generation loss: 4.06%; server timing aggregate increased by 2.25%
- Cold prefill: 239.27 tokens/s, 210.45 s wall time
- Inter-event p95: 113.97-115.53 ms
- Inter-event p99: 186.54-187.64 ms
- Longest pause: 214.31 ms
- GPU: 81.89% average, 96% maximum, 120.37 W average, 178.13 W maximum

Compared with v1, generation server throughput increased from 65.83 to 93.30
tokens/s (+41.7%) while prefill throughput remained essentially unchanged
(238.84 to 239.27 tokens/s). The p99 pause fell from roughly 0.85 s to 0.19 s.

### Two generations plus two cold 50k prefills

- Immediate generation-only control: 82.44 tokens/s server aggregate and 80.63
  tokens/s effective aggregate
- Mixed generation: 85.69 tokens/s server aggregate and 80.26 tokens/s effective
  aggregate
- Effective generation loss: 0.46%; server timing aggregate increased by 3.95%
- Two cold prefills: 431.44 tokens/s aggregate, 231.78 s wall time
- Individual prompt timings: 218.87 and 294.76 tokens/s
- Inter-event p95: 90.46-91.97 ms
- Inter-event p99: 141.04-142.21 ms
- Longest isolated pause: 2.27 s
- GPU: 77.84% average, 93% maximum, 117.74 W average, 162.75 W maximum

Compared with v1, generation server throughput increased from 53.85 to 85.69
tokens/s (+59.1%) and aggregate prefill throughput increased from 424.48 to
431.44 tokens/s (+1.6%). Both prompts now make progress during the mixed phase;
the previous first-prompt monopoly is removed.

## V2 conclusion

The adaptive v2 configuration satisfies the generation-protection objective in
all tested 50k scenarios. Measured effective generation loss is 6.85% for 1+1,
4.06% for 3+1, and 0.46% for 2+2. It does not make prefill computationally free,
but it uses small mixed batches to preserve decode throughput while maintaining
useful prompt progress and substantially reducing periodic generation stalls.
