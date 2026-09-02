# Volta GPU Optimizer V4 — MoE GPU Routing

V4 accelerates MoE prefill on single-GPU NVIDIA Volta systems while preserving the V2 decode-priority scheduler, isolated-generation performance, and model quality. The project targets GV100/SM70 exclusively and covers both isolated and concurrent workloads.

Highlights:

- GPU-side large-batch expert routing on SM70;
- forward and inverse routing maps generated in one CUDA pass;
- original V2 CPU path retained below 32 tokens for decode efficiency;
- conservative scheduler guard when three or more slots generate;
- +30% to +34% isolated prefill in the tested 8k/20k workloads;
- +12.9% fixed-slot mixed prefill with three concurrent generations;
- +1.2% fixed-slot mixed generation aggregate;
- 1,024/1,024 deterministic output tokens identical to V2 at 20k;
- same model quantization and Q8_0 KV cache;
- no observed thermal throttling.

Base: `llama.cpp` commit `3af988fabcf79fd81f8720505e684d2aa5bfc786`.

Apply `decode-priority-v4.patch`, build for CUDA architecture 70, and use `99-volta-moe-v4.conf` as the configuration template.

The next experimental stage, V5, will investigate MMQ launch reduction and the remaining expert-boundary synchronization. Those changes are not part of this release.
