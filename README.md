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

This repository contains:

- the benchmark implementations for CPU, GPU, and TPU;
- the dataset used throughout the experiments;
- the benchmark results exported as JSON files;
- the aggregation notebook used to compare the three hardware platforms;
- the presentation used during the lecture.

The benchmarking component evaluates the same JAX pairwise-distance workload on three different hardware architectures — CPU, NVIDIA GPU, and Google TPU — under equivalent experimental conditions.

The objective is to provide a reproducible comparison of their execution performance while illustrating how different hardware architectures affect the execution of highly parallel numerical workloads.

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
- automatic computation of benchmark statistics;
- automatic export of the benchmark metrics to a JSON file.

---

# Repository Structure

```text
jax-cpu-gpu-tpu-benchmark/
│
├── benchmarks/
│   ├── CPU_Benchmark.ipynb
│   ├── GPU_Benchmark.ipynb
│   └── TPU_Benchmark.ipynb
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

# Prerequisites

The benchmarks are designed to be executed in **Google Colab**, where CPU, GPU, and TPU runtimes can be selected independently.

Before running the benchmarks, clone or download this repository and make the required files available in Google Colab.

Inside **Google Drive → MyDrive**, create a folder named:

```text
CPU_vs_GPU_vs_TPU
```

The resulting directory should initially look like this:

```text
MyDrive/
└── CPU_vs_GPU_vs_TPU/
```

Then copy the dataset included in this repository:

```text
dataset/Churn_Dataset.csv
```

into that Google Drive folder.

The final initial structure should therefore be:

```text
MyDrive/
└── CPU_vs_GPU_vs_TPU/
    └── Churn_Dataset.csv
```

The benchmark notebooks use this location to access the dataset and store the generated benchmark metrics.

---

# Execution Workflow

Google Colab exposes **only one hardware accelerator at a time**.

For this reason, the benchmark is intentionally divided into three independent notebooks.

Each notebook executes the same preprocessing, JAX workload, and benchmarking methodology, while applying the configuration and checks required for its specific hardware backend.

The CPU, GPU, and TPU benchmarks should therefore be executed in separate Colab sessions with the appropriate runtime selected.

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

After all three hardware benchmarks have been executed, the Google Drive folder should contain:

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

After the CPU, GPU, and TPU benchmark notebooks have each generated their corresponding JSON file, use the code contained in:

```text
aggregation/Aggregation_Benchmarks.ipynb
```

The aggregation code automatically:

- loads the three benchmark JSON files;
- compares CPU, GPU, and TPU performance;
- computes the hardware speedups;
- prints the final benchmark statistics;
- produces the performance summary used during the lecture.

> **Important**
>
> Google Colab allows only one hardware accelerator per session.
>
> Therefore, **`Aggregation_Benchmarks.ipynb` is not intended to be executed as a standalone notebook**.
>
> After completing the **last benchmark notebook** — CPU, GPU, or TPU — copy all the cells from `Aggregation_Benchmarks.ipynb` and paste them at the end of that notebook.
>
> Execute those cells in the same Colab session.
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
>
> and generate the final CPU vs GPU vs TPU comparison.

---

# Benchmark Methodology

The benchmark is designed to measure **steady-state execution performance** rather than compilation or data-transfer overhead.

To make the comparison as consistent as possible:

- host-to-device memory transfers are excluded from the timed section;
- JAX/XLA compilation and initialization overhead is removed through warm-up iterations;
- **10 warm-up executions** are performed before collecting measurements;
- **100 timed executions** are collected for each hardware platform;
- every timed execution is synchronized using `block_until_ready()`;
- execution time is measured using `time.perf_counter_ns()`.

Each benchmark computes the following statistics:

- Median
- Mean
- Minimum
- Standard Deviation
- Interquartile Range (P25–P75)

The complete timing arrays are also preserved in the corresponding JSON result files.

---

# Why Median Is the Primary Metric

Although both the mean and the median are reported, the **median** is used as the primary metric when comparing hardware performance.

Google Colab operates in a shared cloud environment. Execution times can occasionally fluctuate because of factors such as:

- resource contention;
- runtime scheduling;
- background system activity;
- temporary infrastructure variability.

A small number of unusually slow executions can noticeably increase the arithmetic mean even when most executions remain stable.

The median is substantially less sensitive to these sporadic outliers.

For this reason, it provides a more robust representation of the typical steady-state execution time observed during the benchmark.

The mean, standard deviation, minimum, and interquartile range are still reported to provide additional information about the complete timing distribution.

---

# Benchmark Results

The benchmark measurements generated during the experiments are included in:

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

These results apply specifically to the JAX pairwise-distance workload and the execution environments used for these measurements. They should not be interpreted as universal performance ratios between CPU, GPU, and TPU hardware.

---

# Reproducing the Benchmark

To reproduce the experiment:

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

Because Google Colab hardware allocation can vary between sessions, reproduced timing measurements may differ from the values included in this repository.

---

# Engineering Takeaway

The purpose of this benchmark is not simply to determine which hardware accelerator is the fastest.

Instead, it illustrates an important principle of High Performance Computing:

> **There is no universally best hardware accelerator.**

The optimal hardware choice depends on factors such as:

- the workload;
- the computational pattern;
- the dataset size;
- the degree of parallelism;
- memory behavior;
- application requirements;
- the execution environment.

For the JAX pairwise-distance workload measured here, the TPU achieved the lowest median execution time, followed by the GPU and then the CPU.

However, this ranking is specific to this workload and experimental setup.

A different algorithm, data size, computational pattern, memory-access behavior, or system constraint could produce a different result.

Performance should therefore be evaluated in the context of the specific problem being solved rather than assuming that one accelerator is universally superior.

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