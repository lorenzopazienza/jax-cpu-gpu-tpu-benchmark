# Naive `pmap` TPU Profiling

This directory contains the profiling artifacts collected while investigating the performance of the naive multi-device JAX `pmap` implementation on the Stanford TPU v5e 2×4 podslice.

The profiling experiment was performed after the naive eight-device implementation achieved lower throughput than the single-device Google Colab TPU baseline.

The objective was to determine where the multi-device execution overhead was occurring.

## Profiling Environment

- **Platform:** Stanford TPU cluster
- **Accelerator:** TPU v5e 2×4 podslice
- **Devices:** 8 TPU devices
- **Framework:** JAX
- **Execution strategy:** `pmap`
- **Profiler:** JAX/XLA Profiler
- **Trace analysis:** Perfetto

The profiled workload consisted of eight independent `4096 × 4096` float32 matrix multiplications distributed across the eight TPU devices.

---

## Main Observation

The trace indicates that the poor scaling of the naive `pmap` implementation is primarily associated with **synchronization and runtime coordination overhead** relative to the amount of useful computation performed per device.

A representative fused compute operation executes in approximately:

```text
709 µs
```

while a representative `barrier-cores` region lasts approximately:

```text
9 ms
```

No explicit `all-reduce` or `all-gather` operation was observed in the inspected XLA operations.

The evidence therefore points primarily to synchronization and coordination overhead in the inspected trace rather than to a specific collective communication primitive.

---

## Profiling Artifacts

### `barrier_overhead.png`

![Barrier overhead](barrier_overhead.png)

Shows representative `barrier-cores` regions observed in the Perfetto trace.

These synchronization regions operate on a multi-millisecond timescale and are substantially longer than the selected useful compute operation.

---

### `device_timing_imbalance.png`

![Device timing imbalance](device_timing_imbalance.png)

Shows the execution timing across the TPU devices.

The device execution regions are not perfectly aligned, illustrating how synchronous multi-device execution can be affected by timing differences between participating devices.

---

### `naive_pmap_fusion_kernel_profile.png`

![Naive pmap fusion kernel](naive_pmap_fusion_kernel_profile.png)

Shows the selected XLA fused compute operation, `fusion.2`.

A representative execution lasts approximately **709 µs**, and the profiler reports approximately **137.44 GFLOPs** for the selected operation.

---

### `perfetto_trace.json.gz`

Complete Perfetto-compatible trace generated from the profiling run.

This file can be loaded into Perfetto for independent inspection of the execution timeline.

---

### `stanford-v5e-naive-profile-lorenzo-tcz4z.xplane.pb`

Original XPlane profiling artifact produced by the JAX/XLA profiler during the Stanford TPU run.

It is retained alongside the Perfetto trace to preserve the profiler output from the experiment.

---

## Interpretation

The profiling experiment provides additional context for the naive multi-device benchmark.

The individual TPU compute operation is relatively fast, but the amount of useful computation assigned to each device is small relative to the synchronization and runtime coordination visible in the trace.

This explains why simply distributing eight independent matrix multiplications across eight TPU devices with naive `pmap` did not automatically improve throughput.

The subsequent pre-sharded implementation reduced this problem substantially and achieved approximately **5.72× higher throughput** than the single-device Google Colab TPU baseline.

The experiment therefore illustrates a fundamental HPC principle:

> **More hardware does not guarantee better performance; the workload must be structured so that useful parallel computation can amortize the cost of coordinating the devices.**

For the complete benchmark methodology and comparison with the pre-sharded implementation, see the repository's main `README.md`.