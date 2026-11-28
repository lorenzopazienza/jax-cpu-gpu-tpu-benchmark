# Naive `pmap` TPU profiling

Profiling artifacts from the naive multi-device run in Part II of this repository: eight independent 4096 × 4096 `float32` matrix multiplications distributed with `pmap` across the eight chips of the Stanford course's TPU v5e 2×4 slice, with the inputs not pre-placed on the chips. This run reached 642 matmuls/s, below the 1,061 matmuls/s of a single Colab TPU v5e chip, and was profiled to see where the time went.

- **Platform:** Stanford course cluster, TPU v5e 2×4 slice (8 chips)
- **Framework:** JAX, `pmap`
- **Profiler:** JAX/XLA profiler; trace inspected in Perfetto
- **Profiled steps:** 5

## What the trace shows

| Event | Count | Duration |
|---|---:|---|
| `fusion.2` (the matrix multiplication) | 40 (8 chips × 5 steps) | about 709 µs each, on all chips at the same time |
| `barrier-cores` (waiting for the other chips) | 40 | from a few µs to about 9.3 ms (median about 5.1 ms) |

In every step, all chips leave the barrier together and run the multiplication simultaneously, but they enter the barrier about 1.4 ms apart, one after another. The chip that starts first waits about 9 ms; the one that starts last barely waits. Eight staggered starts plus the 0.7 ms multiplication account for the roughly 12.5 ms per step measured in the benchmark.

My interpretation is that the staggered start comes from the input handling of the naive version: in every step the trace shows the input being split on chip 0 (`jit__multi_slice`) and handed out to the other chips (`shard_args`) before each chip's program can begin. The trace shows no `all-reduce` or `all-gather`, so no collective communication operation is responsible. When the inputs were pre-sharded onto the chips before timing (Experiment 3 in the main README), the time per batch fell to about 1.32 ms.

At 137.44 GFLOP per multiplication and about 709 µs, each chip ran at about 194 TFLOP/s, close to the TPU v5e's bfloat16 peak of about 197 TFLOP/s, consistent with JAX's default single-pass bfloat16 matrix multiplication on TPUs for `float32` inputs.

## Files

- **`per_device_timeline.png`**: timeline of `barrier-cores` and `fusion.2` on each chip for the 5 profiled steps, plotted from `perfetto_trace.json.gz`.

  ![Per-device timeline](per_device_timeline.png)

- **`barrier_overhead.png`**: Perfetto screenshot of the `barrier-cores` regions.

  ![Barrier regions](barrier_overhead.png)

- **`device_timing_imbalance.png`**: Perfetto screenshot of the chips' staggered start times.

  ![Staggered start times](device_timing_imbalance.png)

- **`perfetto_trace.json.gz`**: the full trace; open it at [ui.perfetto.dev](https://ui.perfetto.dev).
- **`stanford-v5e-naive-profile-lorenzo-tcz4z.xplane.pb`**: the original XPlane file produced by the JAX/XLA profiler.

See the main [`README.md`](../../README.md) for the full Part II comparison.
