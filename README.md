# JAX CPU vs GPU vs TPU Benchmark

**Stanford University, Summer Session 2026 (International Honors Program)**
**Course:** ME 344 Introduction to High Performance Computing
**Instructors:** Steve Jones and Mourad Bouache (Lecturer)
**Author:** Lorenzo Pazienza

---

## Overview

This repository contains the material for my part of an ME 344 lecture on 7 August 2026, which I co-delivered at the invitation of lecturer Mourad Bouache. My part covered hardware acceleration and JAX benchmarking across CPUs, GPUs, and TPUs, using the benchmarks I had built for the course assignment on deploying and benchmarking a JAX workload on Google Kubernetes Engine (GKE).

The repository has two parts:

- **Part I: Lecture (7 August 2026).** The same JAX pairwise-distance workload (a vectorized k-nearest-neighbors pipeline) benchmarked on a CPU, a GPU, and a TPU with the same method, plus the slides I presented.
- **Part II: Follow-up after the lecture.** After the lecture, a classmate asked whether the free TPU on Google Colab could compete with the course's eight-chip TPU slice. These experiments answer that question, and I shared the results with the class. The naive multi-device run was then profiled to find out where its time went.

---

## Repository structure

```text
jax-cpu-gpu-tpu-benchmark/
├── benchmarks/
│   ├── cpu_Benchmark.ipynb
│   ├── gpu_Benchmark.ipynb
│   ├── tpu_Benchmark.ipynb
│   └── tpu_Colab_vs_Stanford.ipynb      (Part II, Colab side)
├── aggregation/
│   └── aggregation_Benchmarks.ipynb
├── dataset/
│   └── Churn_Dataset.csv
├── results/
│   ├── cpu_metrics.json
│   ├── gpu_metrics.json
│   └── tpu_metrics.json
├── profiling/
│   └── naive_pmap/                      (Part II, profiling)
│       ├── README.md
│       ├── barrier_overhead.png
│       ├── device_timing_imbalance.png
│       ├── per_device_timeline.png
│       ├── perfetto_trace.json.gz
│       └── stanford-v5e-naive-profile-lorenzo-tcz4z.xplane.pb
├── presentation/
│   └── Scaling_JAX_Workloads_on_Google_Kubernetes_Engine_Lorenzo_Pazienza.pdf
├── LICENSE
└── README.md
```

---

# Part I: Lecture (7 August 2026)

## Slides

The slides I presented are in [`presentation/`](presentation/Scaling_JAX_Workloads_on_Google_Kubernetes_Engine_Lorenzo_Pazienza.pdf). They cover the course assignment (running the workload on the course's GKE cluster, where the TPU job stayed pending because no matching TPU resources were available), the move to Google Colab, the benchmark method, and the CPU, GPU, and TPU comparison.

## Hardware

All three runs used Google Colab runtimes, as reported by the notebooks:

| Platform | Hardware |
|---|---|
| CPU | Intel Xeon, 2 logical CPUs, 13.6 GB RAM |
| GPU | NVIDIA Tesla T4, 15 GB |
| TPU | Google TPU v5e (reported by JAX as "TPU v5 lite"), 1 chip |

## Method

Every run uses the same dataset, preprocessing, train/test split, and JAX implementation. Inputs are placed on the device with `jax.device_put()` before timing, so host-to-device transfers are excluded. Each benchmark:

- runs warm-up iterations first, so JIT/XLA compilation is not timed;
- times each execution with `block_until_ready()` and a high-resolution timer;
- reports the median (primary metric), mean, minimum, standard deviation, and interquartile range;
- exports all timings to a JSON file.

The median is the primary metric because Colab is a shared environment: a few slow runs can move the mean, while the median stays close to the typical run.

## Results

Two runs are reported. The slides show the run presented in the lecture (5 warm-up and 50 measured executions). The JSON files in `results/` contain a run with 10 warm-up and 100 measured executions.

| Median execution time | Lecture run (slides) | `results/` run |
|---|---:|---:|
| CPU | 5.83 ms | 20.29 ms |
| GPU (T4) | 0.53 ms | 0.50 ms |
| TPU (v5e, 1 chip) | 0.22 ms | 0.20 ms |
| CPU / GPU | 11× | 40× |
| CPU / TPU | 27× | 102× |
| GPU / TPU | 2.4× | 2.5× |

The GPU and TPU times are stable across runs, and the TPU was about 2.4 to 2.5 times as fast as the T4 GPU in both. The CPU times are not: in the `results/` run the CPU timings range from 6.9 ms to 45.3 ms (interquartile range 15.3 to 34.5 ms), so the CPU speedups depend heavily on the state of the shared Colab CPU and should be read as a range, not a single number. The output saved in the TPU notebooks comes from a different run (median 0.23 ms).

These results apply to this workload and these Colab runtimes only; they are not general performance ratios between CPUs, GPUs, and TPUs.

## Running Part I

The benchmarks are designed for Google Colab, which exposes one accelerator per session, so there is one notebook per platform.

1. In Google Drive, create `MyDrive/CPU_vs_GPU_vs_TPU/` and copy `dataset/Churn_Dataset.csv` into it.
2. Run `benchmarks/cpu_Benchmark.ipynb` on a CPU runtime, `benchmarks/gpu_Benchmark.ipynb` on a GPU runtime, and `benchmarks/tpu_Benchmark.ipynb` on a TPU runtime. Each writes `cpu_metrics.json`, `gpu_metrics.json`, or `tpu_metrics.json` to that folder.
3. Copy the cells of `aggregation/aggregation_Benchmarks.ipynb` to the end of the last notebook you ran and execute them to compare the three platforms. (The aggregation notebook is not meant to run on its own, because Colab allows one accelerator per session.)

Timings will differ between sessions, because cloud hardware allocation, software versions, and load vary.

---

# Part II: Follow-up after the lecture

## Question and setup

After the lecture, a classmate asked whether the free TPU on Google Colab could compete with the course's TPU slice. Both use the **same TPU generation**:

| Environment | Hardware | TPU chips visible to JAX |
|---|---|---:|
| Google Colab | TPU v5e ("TPU v5 lite"), JAX 0.7.2 | 1 |
| Stanford course cluster | TPU v5e 2×4 slice | 8 |

So the comparison is one v5e chip against eight. The Colab side is in `benchmarks/tpu_Colab_vs_Stanford.ipynb`. The Stanford-side scripts were run on the course cluster and are not included in this repository; the Stanford numbers below are from those runs, and the profiling artifacts of the naive run are in `profiling/naive_pmap/`.

All experiments use `float32` inputs, 10 warm-up and 100 measured runs, and `block_until_ready()`.

## Experiment 1: one 4096 × 4096 matrix multiplication

The Stanford run was not distributed across the eight chips, so this compares single-chip latency.

| Environment | Median latency |
|---|---:|
| Colab, 1 chip | 0.898 ms |
| Stanford, 1 of 8 chips used | 0.981 ms |

As expected for the same chip, the latencies are similar.

## Experiment 2: eight independent 4096 × 4096 matrix multiplications, naive

| Environment | Strategy | Median time per batch | Median throughput |
|---|---|---:|---:|
| Colab, 1 chip | `vmap` batch, inputs created on the chip | 7.54 ms | 1,061 matmuls/s |
| Stanford, 8 chips | `pmap`, inputs not pre-placed on the chips | about 12.5 ms | 642 matmuls/s |

The eight-chip run was slower than the single chip. The two runs also differ in where the inputs start: on Colab they are created directly on the chip, while the naive Stanford version passed `pmap` an input that was not already split across the chips.

## Profiling the naive run

The naive Stanford run was profiled with the JAX/XLA profiler and inspected in Perfetto (`profiling/naive_pmap/perfetto_trace.json.gz`, 5 profiled steps). The trace shows:

- **The computation itself is short and simultaneous.** The matrix multiplication (`fusion.2`) runs for about 709 µs on every chip, and all eight chips run it at the same time.
- **Most of each step is waiting.** Before the multiplication, each chip sits in a `barrier-cores` region, where a chip waits until all eight chips have reached the same point. These waits range from a few microseconds to about 9.3 ms.
- **The chips start at different times.** All chips leave the barrier together, but they enter it about 1.4 ms apart, one after another: the chip that starts first waits about 9 ms, the one that starts last almost not at all. The order changes from step to step.

![Per-device timeline of the naive pmap run](profiling/naive_pmap/per_device_timeline.png)

With eight chips starting about 1.4 ms apart, the last chip begins roughly 10 ms after the first, and adding the 0.7 ms multiplication gives a step of about 11 to 12.5 ms, which matches the measured batch time. My interpretation is that the staggered start comes from the input handling in the naive version: on every step the trace shows the input being split on chip 0 (`jit__multi_slice`) and handed out to the other chips (`shard_args`) before each chip's program can start. This is an interpretation of the trace; the trace shows no `all-reduce` or `all-gather`, so no collective communication operation is responsible.

**Precision note.** At 137.44 GFLOP per multiplication (as reported by the profiler) and about 709 µs, each chip ran at about 194 TFLOP/s, close to the TPU v5e's peak of about 197 TFLOP/s in bfloat16. This is consistent with JAX's default matrix-multiplication precision on TPUs, under which `float32` inputs are multiplied in a single bfloat16 pass rather than in full `float32`.

## Experiment 3: eight multiplications, inputs pre-sharded

The Stanford version was changed so that the eight input matrices were split across the eight chips (one per chip) and placed there before the timed region.

| Environment | Median time per batch | Median throughput |
|---|---:|---:|
| Colab, 1 chip | 7.54 ms | 1,061 matmuls/s |
| Stanford, 8 chips, pre-sharded | about 1.32 ms | 6,061 matmuls/s |

Stanford run details: P25 1.304 ms, P75 1.338 ms, min 1.263 ms, max 1.397 ms; mean throughput 6,055 matmuls/s.

With the inputs already on the chips, the eight chips delivered about **5.7 times** the throughput of the single Colab chip. Because both use TPU v5e chips, this corresponds to a scaling efficiency of about 5.72 / 8 ≈ 72%. The comparison still mixes two environments (different hosts and software versions), so the exact figure should be read with that in mind.

## Summary

| Experiment | Colab, 1 × v5e | Stanford, 8 × v5e |
|---|---:|---:|
| One matmul, latency | 0.898 ms | 0.981 ms (1 chip used) |
| 8 matmuls, naive | 1,061 matmuls/s | 642 matmuls/s |
| 8 matmuls, pre-sharded | 1,061 matmuls/s | **6,061 matmuls/s (about 5.7×)** |

Having eight chips did not help until the data was placed on them before the computation: in the naive version, each step spent most of its time getting the chips started, not multiplying matrices.

---

## License

The benchmark code written for this repository is released under the MIT License (see [`LICENSE`](LICENSE)). Course-provided material, including the dataset and the assignment templates in the notebooks, remains subject to its own terms and is not relicensed here.

## Contact

- GitHub: [github.com/lorenzopazienza](https://github.com/lorenzopazienza)
- LinkedIn: [linkedin.com/in/lorenzo-pazienza](https://www.linkedin.com/in/lorenzo-pazienza/)
- Email: [lorenzo.pazienza@gmail.com](mailto:lorenzo.pazienza@gmail.com)
