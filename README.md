# Registration-Free Monitoring 

Implementation of RFM methods (**RFM-RL** &amp; **RFM-HM**) for monitoring unstructured point cloud data.

## About

RFM methods are described in the paper *"Registration-Free Monitoring of Unstructured Point Cloud Data via Intrinsic Geometrical Properties"* by [Mariafrancesca Patalano](https://github.com/franci2312), Giovanna Capizzi and Kamran Paynabar.

This repository contains the code to reproduce the results presented in the manuscript available at [arxiv](https://arxiv.org/abs/2511.05623) and currently under review. 

## Repository Structure

- `utils.py` — Core implementation and utility functions
- `simulation-study/` — Experiments on simulated data
  - `Table_1.py` through `Table_6.py` — Scripts to reproduce Tables 1-6
  - `data/` — Precomputed feature vectors
- `case-study/` — Real data analysis
  - `eggshell.ipynb` — Case study notebook
  - `data/` — Precomputed feature vectors
- `demo/demo.ipynb` — End-to-end toy example
- `environment.yml` — Conda environment specification

## Getting Started

### Installation

Create and activate the conda environment:
```bash
conda env create --name meshenv -f environment.yml
conda activate meshenv
```

### Quick Start

For a brief end-to-end example, see `demo/demo.ipynb`.

### Reproducing Paper Results

Run the simulation study scripts:
```bash
python simulation-study/Table_1.py
# ... similarly for Table_2.py through Table_6.py
```

For the case study: `case-study/eggshell.ipynb`

## Reproducibility Notes

The pipeline consists of three steps:

1. **Data generation** — Generate synthetic point cloud data
2. **Feature learning** — Extract geometric features (computationally expensive; precomputed features provided in `data/` folders)
3. **Monitoring** — Apply RFM-RL and RFM-HM

Precomputed feature vectors are provided to facilitate reproduction without requiring high-performance computing (HPC) resources.

## Computational Environment

Computations were performed on a HPC cluster provided by the Partnership for an Advanced Computing Environment (PACE) at the Georgia Institute of Technology:
- OS: Red Hat Enterprise Linux 9.5
- Hardware: Dual Intel Xeon Gold 6226R processors (2.90GHz, 32 cores total), 187 GB RAM per node


## Acknowledgments

The authors thank Professor Bianca Maria Colosimo and Professor Marco Grasso from Politecnico di Milano for providing the data used in the case study. 

This research was supported in part through research cyberinfrastructure resources and services provided by the Partnership for an Advanced Computing Environment (PACE) at the Georgia Institute of Technology, Atlanta, Georgia, USA.


