# llama.cpp decode-priority patch — V100 32 GiB

Base commit: `3af988fabcf79fd81f8720505e684d2aa5bfc786`

Active runtime: `/opt/llama-decode-priority/3af988f-dp1/runtime/llama-server`

Active scheduler settings:

- `--batch-size 3072`
- `--ubatch-size 1024`
- `--decode-priority`
- `--decode-priority-steps 16`
- `--decode-priority-prefill 512`

## Measured results

Baseline at batch/ubatch 256/256, one hot generation plus one cold 20k prefill:

- generation during prefill: about 7.6 content events/s
- prefill: 20,012 tokens in 44.70 s, 504.9 tokens/s
- generation inter-event p95: 501.8 ms; maximum: 4.65 s

Patched scheduler at batch/ubatch 3072/1024, one hot generation plus one cold 20k prefill:

- generation: 55.40 tokens/s
- prefill: 20,012 tokens in 38.47 s, 529.59 tokens/s
- generation inter-event p95: 33.96 ms; maximum: 759.74 ms
- three hot generations without prefill: 106.80 aggregate tokens/s

Patched scheduler, three hot generations plus a fourth cold 20k prefill:

- hot generations: 32.25, 32.43, and 27.36 tokens/s
- prefill: 20,006 tokens in 61.97 s, 331.60 tokens/s
- per-stream inter-event p95 during prefill: 84.75–90.78 ms
- longest periodic pause: 843.44 ms

## Rollback

The original `/usr/local/bin/llama-server` and its libraries were not replaced.
Removing `/etc/systemd/system/llama-server.service.d/90-decode-priority.conf`, followed by a systemd daemon reload and service restart, restores the base unit.
