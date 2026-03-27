# I-GCN Hardware Accelerator on FPGA Platforms

**Master's Thesis | George Mason University | Dec 2024 – Dec 2025**

## Overview

This project implements and enhances the **I-GCN accelerator** (originally proposed at MICRO '21) on a **Zynq UltraScale+ FPGA** using **Xilinx Vitis HLS 2025.1**. The work evaluates graph convolutional network (GCN) inference acceleration with hardware-level optimizations targeting latency, resource efficiency, and accuracy preservation.

## Key Results

| Metric | Improvement |
|---|---|
| Pruning Ratio | Up to **53%** |
| Latency Reduction | Up to **35%** over naive GCN baseline |
| DSP Utilization | Reduced via mixed-precision arithmetic |
| Accuracy Loss | None |

Evaluated on: **Cora**, **Citeseer**, and **Pubmed** datasets.

## Extensions to Original Design

- **Mixed-Precision Arithmetic**: FP16/INT8 computation with FP32 accumulation for reduced DSP usage
- **On-Chip BRAM Feature Caching**: Minimizes off-chip memory accesses during inference
- **Adaptive Threshold Sweeping**: Dynamic pruning threshold selection to balance sparsity and accuracy

## Project Structure

```
igcn-fpga-accelerator/
├── hls/                    # Xilinx Vitis HLS source files
│   ├── gcn_accelerator.cpp # Top-level HLS design
│   ├── gcn_accelerator.h   # Header definitions
│   ├── sparse_mm.cpp       # Sparse matrix-matrix multiply
│   ├── mixed_precision.cpp # FP16/INT8 + FP32 accumulation
│   └── bram_cache.cpp      # On-chip BRAM feature caching
├── scripts/
│   ├── threshold_sweep.py  # Adaptive threshold sweeping
│   ├── evaluate.py         # Accuracy/latency evaluation
│   └── dataset_loader.py   # Cora/Citeseer/Pubmed loaders
├── constraints/
│   └── zynq_ultrascale.xdc # FPGA pin/timing constraints
├── results/
│   └── benchmarks.csv      # Benchmark results across datasets
└── README.md
```

## Hardware Platform

- **FPGA**: Zynq UltraScale+
- **Tool**: Xilinx Vitis HLS 2025.1
- **Architecture**: I-GCN (Iterative Graph Convolutional Network accelerator)

## Datasets

| Dataset | Nodes | Edges | Classes |
|---|---|---|---|
| Cora | 2,708 | 5,429 | 7 |
| Citeseer | 3,327 | 4,732 | 6 |
| Pubmed | 19,717 | 44,338 | 3 |

## Getting Started

### Prerequisites

- Xilinx Vitis HLS 2025.1
- Python 3.8+
- PyTorch Geometric (for dataset loading)

### Running HLS Synthesis

```bash
cd hls/
vitis_hls -f run_hls.tcl
```

### Running Evaluation

```bash
pip install -r requirements.txt
python scripts/evaluate.py --dataset cora --threshold 0.5
```

## References

- Original I-GCN paper: *"I-GCN: A Graph Convolutional Network Accelerator with Runtime Locality Enhancement through Islandization"* — MICRO '21

## Author

**Rohith** | MS Computer Science | George Mason University
