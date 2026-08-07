# JAX CPU vs GPU vs TPU Benchmark

**Stanford University**  
Summer Session 2026 – IHP

**Course:** Introduction to High Performance Computing and AI Systems  
**Student:** Lorenzo Pazienza  
**Professors:** Steve Jones, Mourad Bouache

---

# Overview

This repository contains all the material prepared for an in-class presentation for the Stanford University course **Introduction to High Performance Computing and AI Systems**.

It includes:

- the benchmark implementations for CPU, GPU and TPU;
- the dataset used throughout the experiments;
- the benchmark results exported as JSON files;
- the aggregation notebook used to compare the three hardware platforms;
- the presentation used during the lecture.

The objective is to benchmark the same JAX pairwise-distance workload on three different hardware architectures (CPU, GPU and TPU) under identical experimental conditions, providing a reproducible comparison of their execution performance.

To ensure a fair comparison, every execution uses:

- the same dataset;
- the same preprocessing pipeline;
- the same train/test split;
- the same JAX implementation;
- the same benchmark methodology;
- the same workload.

For every hardware platform, the benchmark performs:

- **10 warm-up iterations** to remove JIT/XLA compilation overhead;
- **100 measured executions**;
- automatic computation of benchmark statistics;
- automatic export of the benchmark metrics to a JSON file.

---

# Repository Structure

```text
HPC/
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
│   └── Presentation.pdf
│
├── LICENSE
├── .gitignore
└── README.md
```

---

# Prerequisites

Before running any benchmark, clone this repository and upload it to your Google Drive.

Inside **MyDrive**, create the following folder:

```text
MyDrive/
└── CPU_vs_GPU_vs_TPU/
```

Copy the dataset included in this repository

```text
dataset/Churn_Dataset.csv
```

into that folder.

Initially, your Google Drive should look like this:

```text
MyDrive/
└── CPU_vs_GPU_vs_TPU/
    └── Churn_Dataset.csv
```

Each benchmark notebook automatically exports its benchmark statistics into the same folder.

After executing the CPU, GPU and TPU benchmarks, the folder will contain:

```text
MyDrive/
└── CPU_vs_GPU_vs_TPU/
    ├── Churn_Dataset.csv
    ├── cpu_metrics.json
    ├── gpu_metrics.json
    └── tpu_metrics.json
```

These JSON files are automatically loaded by the aggregation notebook to generate the final hardware comparison.

---

# Execution Workflow

Google Colab exposes **only one hardware accelerator at a time**.

For this reason, the benchmark has been divided into three independent notebooks. Each notebook executes exactly the same benchmarking pipeline, with only the hardware-specific configuration changing.

## Step 1 — CPU Benchmark

Run

```text
benchmarks/CPU_Benchmark.ipynb
```

Output

```text
cpu_metrics.json
```

---

## Step 2 — GPU Benchmark

Run

```text
benchmarks/GPU_Benchmark.ipynb
```

Output

```text
gpu_metrics.json
```

---

## Step 3 — TPU Benchmark

Run

```text
benchmarks/TPU_Benchmark.ipynb
```

Output

```text
tpu_metrics.json
```

---

## Step 4 — Aggregate Results

After the CPU, GPU and TPU benchmark notebooks have each generated their corresponding JSON file, execute the code contained in

```text
aggregation/Aggregation_Benchmarks.ipynb
```

The aggregation automatically:

- loads the three benchmark JSON files;
- compares CPU, GPU and TPU performance;
- computes the hardware speedups;
- prints the final benchmark statistics;
- generates the summary used in the final presentation.

> **Important**
>
> Google Colab allows only one hardware accelerator per session.
>
> Therefore, **Aggregation_Benchmarks.ipynb is not intended to be executed as a standalone notebook**.
>
> After finishing the **last benchmark notebook** (CPU, GPU or TPU), simply copy all the cells from **Aggregation_Benchmarks.ipynb** and paste them at the end of that notebook.
>
> The aggregation code will automatically load the three JSON files stored inside `MyDrive/CPU_vs_GPU_vs_TPU/` and generate the final hardware comparison.

---

# Benchmark Methodology

To measure only steady-state execution performance:

- host-to-device memory transfers are excluded from the timed section;
- JAX/XLA compilation overhead is removed through warm-up iterations;
- every execution is synchronized using `block_until_ready()`;
- execution time is measured using `time.perf_counter_ns()`.

Each benchmark computes the following statistics:

- Median
- Mean
- Minimum
- Standard Deviation
- Interquartile Range (P25–P75)

Although both the mean and the median are reported, the **median** is considered the primary performance metric.

Google Colab is a shared cloud environment where execution times naturally fluctuate because of resource contention, scheduling delays and background activity. These occasional slow executions influence the arithmetic mean much more than the median.

For this reason, the median provides a more robust estimate of steady-state kernel performance and enables a fairer comparison between different hardware architectures.

---

# Engineering Takeaway

The purpose of this benchmark is not simply to determine which hardware accelerator is the fastest.

Instead, it illustrates one of the fundamental principles of High Performance Computing:

> **There is no universally best hardware accelerator.**

The optimal choice always depends on:

- the workload;
- the computational pattern;
- the dataset size;
- the application requirements;
- the execution environment.

Although the TPU achieved the best performance for this JAX pairwise-distance workload, a different algorithm, computational pattern or system constraint could easily produce a different ranking.

Performance should therefore always be evaluated in the context of the specific problem being solved rather than assuming that one accelerator is universally superior.

---

# License

The original benchmark implementation contained in this repository is released under the MIT License.

Course materials, including the dataset and assignment specification, remain subject to their respective ownership and terms.

---

# Contact

If you have questions, suggestions, or would like to discuss this benchmark, feel free to reach out.

- **GitHub:** https://github.com/lorenzopazienza
- **LinkedIn:** https://www.linkedin.com/in/lorenzo-pazienza/
- **Email:** <lorenzo.pazienza@gmail.com>