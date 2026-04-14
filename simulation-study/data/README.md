# Precomputed Feature Vectors - Simulation Study

Precomputed feature vectors from the **feature learning** step related to the manuscript _Registration-Free Monitoring of Unstructured Point Cloud Data via Intrinsic Geometrical Properties_ (Simulation Study Section).

## Folder Structure

- `bunny/` — Stanford Bunny 3D model experiments
  - `out-heat/`, `out-rl/` — RFM-HM and RFM-RL feature vectors
  - `out-benchmarks/` — Benchmark methods (`gl`, `isomap`, `lle`, `tsne`, `hks`)  

- `valve/` — Aortic valve experiments
  - `01/`, `03/` — Two noise levels  
    - `out-heat/`, `out-rl/` — RFM-HM and RFM-RL feature vectors 
  - `aortic_valve.obj` — Nominal 3D model  


## Format

Each `.npy` file contains a numpy array of shape `(n_samples, n_features)` where:
- `n_samples` = number of point clouds
- `n_features` = dimension of learned feature vectors
 

## Usage

These precomputed features allow reproduction of Tables 1-6 without re-running the computationally expensive feature learning step. See the main repository README for instructions on running the simulation scripts.
