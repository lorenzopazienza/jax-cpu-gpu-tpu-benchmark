# JAX CPU vs GPU vs TPU Benchmark

**Stanford University**  
Summer Session 2026 – IHP

**Course:** Introduction to High Performance Computing and AI Systems  
**Student:** Lorenzo Pazienza  
**Professors:** Steve Jones, Mourad Bouache

---

# Overview

This repository contains the benchmarking material prepared for a student-led lecture in the Stanford University course **Introduction to High Performance Computing and AI Systems**.

The lecture, titled **Scaling JAX Workloads on Google Kubernetes Engine**, covers deployment, performance benchmarking, hardware acceleration, and the execution of JAX workloads across different computing architectures.

The repository contains:

- benchmark implementations for CPU, GPU, and TPU;
- the dataset used throughout the experiments;
- benchmark results exported as JSON files;
- an aggregation notebook used to compare the three hardware platforms;
- the presentation used during the lecture;
- additional experiments comparing a Google Colab TPU environment with a Stanford TPU v5e 2×4 podslice;
- JAX/XLA profiling artifacts and Perfetto traces used to investigate multi-device TPU execution.

The main benchmarking component evaluates the same JAX pairwise-distance workload on three different hardware architectures — CPU, NVIDIA GPU, and Google TPU — under equivalent experimental conditions.

The objective is to provide a reproducible comparison of their execution performance while illustrating how different hardware architectures affect highly parallel numerical workloads.

Following the lecture, additional TPU experiments were performed to investigate an important HPC question:

> **How does single-device TPU performance compare with a multi-device TPU configuration, and how much does workload placement affect scaling?**

The multi-device implementation was subsequently profiled using JAX/XLA profiling and Perfetto to identify the source of the performance overhead observed during naive multi-device execution.

---

# Repository Structure

```text
jax-cpu-gpu-tpu-benchmark/
│
├── benchmarks/
│   ├── CPU_Benchmark.ipynb
│   ├── GPU_Benchmark.ipynb
│   ├── TPU_Benchmark.ipynb
│   └── TPU_Colab_vs_Stanford.ipynb
│
├── aggregation/
│   └── Aggregation_Benchmarks.ipynb
│
├── dataset/
│   └── Churn_Dataset.csv
│
├── results/
│   ├── cpu_metrics.json
│   ├── gpu_metrics.json
│   └── tpu_metrics.json
│
├── profiling/
│   └── naive_pmap/
│       ├── README.md
│       ├── barrier_overhead.png
│       ├── device_timing_imbalance.png
│       ├── naive_pmap_fusion_kernel_profile.png
│       ├── perfetto_trace.json.gz
│       └── stanford-v5e-naive-profile-lorenzo-tcz4z.xplane.pb
│
├── presentation/
│   └── Scaling_JAX_Workloads_on_Google_Kubernetes_Engine_Lorenzo_Pazienza.pdf
│
├── LICENSE
├── .gitignore
└── README.md
```

---

# Lecture Presentation

The presentation accompanying the benchmark and used during the student-led lecture is available here:

**[Scaling JAX Workloads on Google Kubernetes Engine](presentation/Scaling_JAX_Workloads_on_Google_Kubernetes_Engine_Lorenzo_Pazienza.pdf)**

The lecture covers the deployment and execution of JAX workloads on Google Kubernetes Engine, performance benchmarking, hardware acceleration, and the experimental comparison of CPU, GPU, and TPU execution.

---

# Part I — CPU vs GPU vs TPU Benchmark

## Experimental Objective

The original benchmark evaluates the same JAX pairwise-distance workload on CPU, GPU, and TPU.

To ensure a fair comparison, every execution uses:

- the same dataset;
- the same preprocessing pipeline;
- the same train/test split;
- the same JAX implementation;
- the same benchmark methodology;
- the same workload.

For every hardware platform, the benchmark performs:

- **10 warm-up iterations** to remove JIT/XLA compilation and initialization overhead;
- **100 measured executions**;
- explicit synchronization using `block_until_ready()`;
- automatic computation of benchmark statistics;
- automatic export of benchmark metrics to a JSON file.

---

# Prerequisites

The original CPU/GPU/TPU benchmarks are designed to be executed in **Google Colab**, where CPU, GPU, and TPU runtimes can be selected independently.

Before running the benchmarks, clone or download this repository and make the required files available in Google Colab.

Inside **Google Drive → MyDrive**, create a folder named:

```text
CPU_vs_GPU_vs_TPU
```

Then copy:

```text
dataset/Churn_Dataset.csv
```

into that folder.

The initial structure should therefore be:

```text
MyDrive/
└── CPU_vs_GPU_vs_TPU/
    └── Churn_Dataset.csv
```

The benchmark notebooks use this location to access the dataset and store the generated benchmark metrics.

---

# Execution Workflow

Google Colab exposes **only one hardware accelerator at a time**.

For this reason, the original benchmark is divided into three independent notebooks.

Each notebook executes the same preprocessing, JAX workload, and benchmarking methodology while applying the configuration and checks required for its specific hardware backend.

---

## Step 1 — CPU Benchmark

Open:

```text
benchmarks/CPU_Benchmark.ipynb
```

Use a **CPU runtime** in Google Colab and execute the notebook.

The benchmark automatically generates:

```text
cpu_metrics.json
```

inside:

```text
MyDrive/CPU_vs_GPU_vs_TPU/
```

---

## Step 2 — GPU Benchmark

Open:

```text
benchmarks/GPU_Benchmark.ipynb
```

Select a **GPU runtime** in Google Colab and execute the notebook.

The benchmark automatically generates:

```text
gpu_metrics.json
```

inside:

```text
MyDrive/CPU_vs_GPU_vs_TPU/
```

---

## Step 3 — TPU Benchmark

Open:

```text
benchmarks/TPU_Benchmark.ipynb
```

Select a **TPU runtime** in Google Colab and execute the notebook.

The benchmark automatically generates:

```text
tpu_metrics.json
```

inside:

```text
MyDrive/CPU_vs_GPU_vs_TPU/
```

---

## Expected Google Drive Structure

After all three benchmarks have been executed:

```text
MyDrive/
└── CPU_vs_GPU_vs_TPU/
    ├── Churn_Dataset.csv
    ├── cpu_metrics.json
    ├── gpu_metrics.json
    └── tpu_metrics.json
```

These JSON files contain the timing measurements and summary statistics generated by each benchmark.

---

## Step 4 — Aggregate Results

After the CPU, GPU, and TPU benchmark notebooks have generated their corresponding JSON files, use the code contained in:

```text
aggregation/Aggregation_Benchmarks.ipynb
```

The aggregation code:

- loads the three benchmark JSON files;
- compares CPU, GPU, and TPU performance;
- computes hardware speedups;
- prints the final benchmark statistics;
- produces the performance summary used during the lecture.

> **Important**
>
> Google Colab allows only one hardware accelerator per session.
>
> Therefore, `Aggregation_Benchmarks.ipynb` is not intended to be executed as a standalone notebook.
>
> After completing the last hardware benchmark notebook — CPU, GPU, or TPU — copy the cells from `Aggregation_Benchmarks.ipynb` and paste them at the end of that notebook.
>
> The aggregation code will automatically load:
>
> ```text
> cpu_metrics.json
> gpu_metrics.json
> tpu_metrics.json
> ```
>
> from:
>
> ```text
> MyDrive/CPU_vs_GPU_vs_TPU/
> ```

---

# Benchmark Methodology

The benchmark is designed to measure **steady-state execution performance** rather than compilation or data-transfer overhead.

To make the comparison as consistent as possible:

- host-to-device memory transfers are excluded from the timed section;
- JAX/XLA compilation and initialization overhead is removed through warm-up iterations;
- **10 warm-up executions** are performed before collecting measurements;
- **100 timed executions** are collected for each hardware platform;
- every timed execution is synchronized using `block_until_ready()`;
- execution time is measured using a high-resolution Python performance timer.

Each benchmark computes:

- Median
- Mean
- Minimum
- Standard Deviation
- Interquartile Range (P25–P75)

The timing arrays are also preserved in the corresponding JSON result files.

---

# Why Median Is the Primary Metric

Although both the mean and median are reported, the **median** is used as the primary metric when comparing hardware performance.

Google Colab operates in a shared cloud environment. Execution times can occasionally fluctuate because of factors such as:

- resource contention;
- runtime scheduling;
- background system activity;
- temporary infrastructure variability.

A small number of unusually slow executions can noticeably increase the arithmetic mean even when most executions remain stable.

The median is substantially less sensitive to these sporadic outliers and therefore provides a more robust representation of typical steady-state execution time.

The mean, standard deviation, minimum, and interquartile range are still reported to characterize the complete timing distribution.

---

# CPU vs GPU vs TPU Results

The benchmark measurements generated during the original experiments are included in:

```text
results/
├── cpu_metrics.json
├── gpu_metrics.json
└── tpu_metrics.json
```

The measured median execution times were approximately:

| Hardware | Median Execution Time |
|---|---:|
| CPU | 20.2898 ms |
| GPU | 0.5024 ms |
| TPU | 0.1997 ms |

Using the median as the reference metric, these measurements correspond to approximately:

- **40× speedup** from CPU to GPU;
- **102× speedup** from CPU to TPU;
- **2.5× speedup** from GPU to TPU.

These results apply specifically to the JAX pairwise-distance workload and execution environments used for these measurements.

They should not be interpreted as universal performance ratios between CPU, GPU, and TPU hardware.

---

# Part II — Google Colab TPU vs Stanford v5e

Following a post-lecture discussion, an additional series of experiments was performed to compare TPU execution in **Google Colab** with a **Stanford TPU v5e 2×4 podslice**.

These experiments are separate from the CPU/GPU/TPU pairwise-distance benchmark described above.

The goal was to investigate the difference between:

1. single-operation TPU latency;
2. naive multi-device execution;
3. explicitly sharded multi-device execution.

The Colab-side implementation and results are included in:

```text
benchmarks/TPU_Colab_vs_Stanford.ipynb
```

---

# Experiment 1 — Single-Operation Baseline

The first experiment measured a single dense matrix multiplication.

Configuration:

- matrix size: `4096 × 4096`;
- data type: `float32`;
- 10 warm-up executions;
- 100 measured executions;
- synchronization using `block_until_ready()`.

The environments exposed:

| Environment | TPU Devices Visible to JAX |
|---|---:|
| Google Colab | 1 |
| Stanford v5e 2×4 podslice | 8 |

The Stanford workload was intentionally **not explicitly distributed across all eight devices** in this experiment.

It therefore represents a single-operation latency baseline rather than a test of aggregate eight-device throughput.

Measured median latency:

| Environment | Median Latency |
|---|---:|
| Google Colab TPU | 0.8984 ms |
| Stanford v5e | 0.9812 ms |

The two environments therefore exhibited similar latency for this individual matrix multiplication.

This result should not be interpreted as evidence that eight TPU devices provide no performance advantage. The additional Stanford devices were not being used to accelerate this single, non-sharded operation.

The experiment instead establishes a baseline before introducing explicit multi-device execution.

---

# Experiment 2 — Naive Multi-Device Execution

The second experiment increased the total workload to **eight independent matrix multiplications**.

Configuration:

- 8 independent matrices;
- each matrix: `4096 × 4096`;
- data type: `float32`;
- 10 warm-up executions;
- 100 measured runs.

In Google Colab, the eight matrices were executed as a vectorized batch on the single TPU device.

On Stanford, the workload was distributed across the eight available TPU devices using `pmap`.

Measured results:

| Environment | Strategy | Median Batch Time | Median Throughput |
|---|---|---:|---:|
| Google Colab TPU | 1 TPU, vectorized batch | 7.5431 ms | 1060.57 matmuls/s |
| Stanford v5e 2×4 | 8 TPU devices, `pmap` | ~12.47 ms | 641.73 matmuls/s |

At first sight, the single-device Colab execution appeared faster.

However, this experiment exposed an important HPC issue.

Multi-device execution introduces additional costs associated with:

- workload placement;
- dispatch;
- synchronization;
- runtime coordination;
- coordination between devices.

For this relatively small workload, these overheads dominated the useful computation in the naive multi-device implementation.

The result therefore motivated both a profiling analysis of the naive implementation and a third experiment designed to isolate computation from initial data-placement overhead.

---

# Profiling the Naive Multi-Device Execution

To understand why the naive eight-device `pmap` implementation performed worse than the single-device Colab execution, the Stanford workload was profiled using the **JAX/XLA profiler** and analyzed with **Perfetto**.

The profiling artifacts are included in:

```text
profiling/naive_pmap/
```

The complete trace is provided as:

```text
perfetto_trace.json.gz
```

and can be opened in the Perfetto trace viewer for detailed inspection.

The profiling analysis focuses on three aspects:

1. synchronization behavior;
2. device timing;
3. execution of the underlying compute kernel.

---

## Barrier and Synchronization Overhead

The trace shows repeated `barrier-cores` regions across the TPU execution timeline.

![Barrier overhead](profiling/naive_pmap/barrier_overhead.png)

A representative `barrier-cores` interval lasts approximately **9 ms**, which is large relative to the duration of the useful compute kernels observed in the same execution.

This indicates that a significant portion of the naive multi-device execution is associated with synchronization and runtime coordination rather than matrix multiplication itself.

No explicit `all-reduce` or `all-gather` operation was observed in the inspected XLA operations.

The profiling evidence therefore points primarily to synchronization and coordination overhead as the visible issue in the selected trace, rather than demonstrating that a specific collective communication primitive is responsible for the slowdown.

---

## Device Timing Imbalance

The trace also shows that execution across the TPU devices is not perfectly aligned.

![Device timing imbalance](profiling/naive_pmap/device_timing_imbalance.png)

The useful compute regions on different TPU devices can begin and complete at different times.

In a synchronous multi-device workload, synchronization points must account for the participating execution paths before the program can proceed.

Consequently, timing differences between devices can contribute additional wall-clock overhead when synchronization occurs frequently.

This illustrates an important property of synchronous parallel systems: application performance depends not only on the speed of individual compute kernels, but also on how efficiently execution is coordinated across the participating devices.

---

## Compute Kernel Profile

Inspection of the XLA operations associated with the workload identifies the fused operation `fusion.2`.

![Naive pmap fusion kernel](profiling/naive_pmap/naive_pmap_fusion_kernel_profile.png)

A representative execution of this fused operation lasts approximately:

```text
709 µs
```

The profiler reports approximately:

```text
137.44 GFLOPs
```

for the selected operation.

The useful compute operation therefore executes on a sub-millisecond timescale, while representative synchronization regions in the same trace operate on a multi-millisecond timescale.

This contrast helps explain why the naive `pmap` implementation scales poorly despite having eight TPU devices available.

The problem is not simply the computational capability of the individual TPU devices. Instead, the amount of useful computation performed between synchronization and runtime coordination events is too small to efficiently amortize the associated multi-device overhead.

---

## Profiling Interpretation

The Perfetto analysis refines the interpretation of Experiment 2.

The poor performance of the naive implementation should not simply be attributed to the TPU devices themselves.

The useful compute kernels execute relatively quickly.

Instead, the trace shows repeated synchronization and runtime coordination around those kernels.

A representative fused compute operation executes in approximately **709 µs**, while a representative `barrier-cores` interval lasts approximately **9 ms**.

For a workload consisting of only one independent matrix multiplication per device, the amount of useful computation between synchronization points is therefore relatively small compared with the surrounding multi-device overhead.

The profiling results provide direct evidence for a central HPC principle:

> **Adding parallel hardware is beneficial only when the useful computation is large enough, and structured appropriately, to amortize the cost of coordinating that hardware.**

This analysis motivated Experiment 3, where the input data was explicitly sharded and placed on the TPU devices before entering the timed execution region.

---

# Experiment 3 — Pre-Sharded Multi-Device Execution

The third experiment changed the Stanford implementation so that the workload was **explicitly sharded and placed across the eight TPU devices before the timed region**.

The batch dimension was partitioned across the Stanford TPU devices, allowing each TPU device to own one `4096 × 4096` matrix.

The host-to-device transfer and initial sharding operations were completed before performance measurement began.

The timed region therefore focused on execution of the already distributed workload.

Configuration:

- 8 independent matrix multiplications;
- each matrix: `4096 × 4096`;
- one matrix assigned to each Stanford TPU device;
- `float32`;
- input explicitly pre-sharded;
- data resident on TPU devices before timing;
- 10 warm-up executions;
- 100 measured executions;
- explicit synchronization.

Stanford measured:

```text
P25:               1.3042 ms
P75:               1.3382 ms
Min:               1.2633 ms
Max:               1.3970 ms

Median throughput: 6061.16 matmuls/s
Mean throughput:   6055.12 matmuls/s
```

A median throughput of `6061.16 matmuls/s` corresponds to a batch time of approximately **1.32 ms** for eight matrix multiplications.

The final comparison was therefore:

| Environment | TPU Devices | Workload | Median Batch Time | Median Throughput |
|---|---:|---|---:|---:|
| Google Colab | 1 | 8 × 4096² matmuls | 7.5431 ms | 1060.57 matmuls/s |
| Stanford v5e 2×4 | 8 | 8 × 4096² matmuls | ~1.32 ms | 6061.16 matmuls/s |

The observed throughput speedup was approximately:

```text
6061.16 / 1060.57 ≈ 5.72×
```

Therefore, for this explicitly distributed workload, the Stanford eight-device TPU configuration achieved approximately **5.7× higher throughput** than the single-device Colab TPU environment.

Relative to an ideal linear 8× scaling from eight devices, this corresponds to an approximate scaling efficiency of:

```text
5.72 / 8 ≈ 71.5%
```

Perfect 8× scaling is not expected because real multi-device systems still incur runtime, dispatch, synchronization, and other system overheads.

---

# Summary of the Additional TPU Experiments

| Experiment | Colab | Stanford v5e | Main Observation |
|---|---:|---:|---|
| Single matmul latency | 0.8984 ms | 0.9812 ms | Similar single-operation latency |
| 8-matmul naive multi-device throughput | 1060.57 matmuls/s | 641.73 matmuls/s | Synchronization/coordination overhead dominates |
| Naive `pmap` profiling | — | ~709 µs compute kernel vs ~9 ms representative barrier | Useful compute is small relative to synchronization |
| 8-matmul pre-sharded throughput | 1060.57 matmuls/s | **6061.16 matmuls/s** | Stanford achieves **~5.72×** throughput |

The progression across these experiments demonstrates that simply having access to more accelerator devices does not automatically produce higher application performance.

**How the workload is mapped onto the hardware is critical.**

---

# HPC Interpretation

The additional TPU experiments illustrate a central principle of High Performance Computing:

> **Parallel hardware only provides a performance advantage when the workload and data placement allow that parallelism to be exploited efficiently.**

The first experiment showed that exposing eight TPU devices does not make a single non-sharded matrix multiplication eight times faster.

The second experiment demonstrated that naive multi-device execution can even perform worse than optimized single-device execution when synchronization and runtime coordination overhead dominate useful computation.

Perfetto profiling provided direct evidence for this interpretation.

The trace showed repeated multi-millisecond `barrier-cores` regions surrounding substantially shorter compute operations. A representative fused compute operation executed in approximately **709 µs**, while a representative synchronization interval lasted approximately **9 ms**.

This makes the central bottleneck visible: the devices are capable of executing their assigned computation quickly, but the workload does not contain enough useful computation per device to efficiently amortize the synchronization and coordination costs of the naive multi-device execution.

The third experiment showed the opposite behavior once the data was explicitly placed and sharded before measurement.

Under those conditions, the Stanford v5e 2×4 podslice achieved approximately **5.7× the throughput** of the single-device Colab TPU for the same total eight-matrix workload.

The important result is therefore not simply the final speedup.

The sequence of experiments demonstrates the importance of:

- workload decomposition;
- data locality;
- explicit sharding;
- synchronization;
- accelerator utilization;
- runtime coordination;
- measurement methodology.

These factors can determine whether additional hardware produces a speedup or becomes an additional source of overhead.

---

# Profiling Artifacts

The raw profiling material for the naive Stanford `pmap` implementation is preserved in:

```text
profiling/naive_pmap/
```

The directory includes:

```text
README.md
barrier_overhead.png
device_timing_imbalance.png
naive_pmap_fusion_kernel_profile.png
perfetto_trace.json.gz
stanford-v5e-naive-profile-lorenzo-tcz4z.xplane.pb
```

The screenshots document the key observations discussed above, while `perfetto_trace.json.gz` contains the trace used for the Perfetto analysis.

The XPlane profiling artifact:

```text
stanford-v5e-naive-profile-lorenzo-tcz4z.xplane.pb
```

is also retained to preserve the profiler output generated during the Stanford TPU experiment.

The local profiling README explains the purpose of each artifact and summarizes the main observations from the trace.

These files make it possible to inspect the profiling evidence independently rather than relying only on the summarized performance measurements reported in this README.

---

# Reproducing the Original Benchmark

To reproduce the original CPU/GPU/TPU experiment:

1. Clone or download this repository.
2. Create `MyDrive/CPU_vs_GPU_vs_TPU/` in Google Drive.
3. Copy `dataset/Churn_Dataset.csv` into that folder.
4. Open `CPU_Benchmark.ipynb` in Google Colab and run it using the CPU runtime.
5. Open `GPU_Benchmark.ipynb` in a separate Colab session and run it using a GPU runtime.
6. Open `TPU_Benchmark.ipynb` in a separate Colab session and run it using a TPU runtime.
7. Verify that all three JSON files have been created inside `MyDrive/CPU_vs_GPU_vs_TPU/`.
8. Open `Aggregation_Benchmarks.ipynb`.
9. Copy its cells to the end of the last hardware benchmark notebook.
10. Execute the aggregation cells to generate the final comparison.

The additional Colab-side TPU experiments are contained in:

```text
benchmarks/TPU_Colab_vs_Stanford.ipynb
```

The Stanford multi-device experiments and profiling analysis require access to the corresponding Stanford TPU cluster environment and therefore cannot be reproduced using a standard Google Colab runtime alone.

The saved Perfetto trace can, however, be inspected independently using:

```text
profiling/naive_pmap/perfetto_trace.json.gz
```

Because cloud hardware allocation, runtime configuration, software versions, and system load can vary between sessions, reproduced timing measurements may differ from the values reported here.

---

# Engineering Takeaway

The purpose of these benchmarks is not simply to determine which hardware accelerator is the fastest.

Instead, they illustrate a broader principle:

> **There is no universally best hardware accelerator or universally optimal scaling strategy.**

The optimal hardware and execution strategy depend on factors such as:

- the workload;
- computational pattern;
- dataset size;
- degree of parallelism;
- memory behavior;
- data placement;
- synchronization frequency;
- runtime coordination;
- communication overhead;
- application requirements;
- execution environment.

For the original JAX pairwise-distance workload, the TPU achieved the lowest median execution time, followed by the GPU and then the CPU.

The additional Stanford experiments demonstrate another important distinction:

> **Device availability is not the same as effective device utilization.**

Eight TPU devices only provide substantial aggregate performance when the workload is structured and distributed so that those devices can execute useful computation concurrently without excessive synchronization and runtime overhead.

The naive `pmap` experiment demonstrates the failure case: additional devices were available and executing useful kernels, yet overall performance was worse because the useful computation was too small relative to the surrounding coordination cost.

The pre-sharded experiment demonstrates the opposite case. Once workload placement was improved and data was resident on the TPU devices before measurement, the same eight-device environment achieved approximately **5.72× higher throughput** than the single-device Colab execution.

Performance should therefore be evaluated not only in terms of the hardware being used, but also in terms of **how effectively the software maps the workload onto that hardware**.

---

# License

The original benchmark implementation contained in this repository is released under the **MIT License**.

Course-provided materials, including the dataset and any associated instructional material, remain subject to their respective ownership and terms and are not relicensed by this repository.

See the [`LICENSE`](LICENSE) file for details.

---

# Contact

If you have questions, suggestions, or would like to discuss the benchmark, feel free to reach out.

- **GitHub:** [github.com/lorenzopazienza](https://github.com/lorenzopazienza)
- **LinkedIn:** [linkedin.com/in/lorenzo-pazienza](https://www.linkedin.com/in/lorenzo-pazienza/)
- **Email:** [lorenzo.pazienza@gmail.com](mailto:lorenzo.pazienza@gmail.com)