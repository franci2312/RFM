# Precomputed Feature Vectors - Case Study

Precomputed feature vectors from the **feature learning** step related to the manuscript _Registration-Free Monitoring of Unstructured Point Cloud Data via Intrinsic Geometrical Properties_ (Case Study Section).

## Folder Structure

- `out-heat/` — RFM-HM feature vectors
- `out-rl/` — RFM-RL feature vectors

## Format

Each `.npy` file contains a numpy array of shape `(n_samples, n_features)` where:
- `n_samples` = number of point clouds
- `n_features` = dimension of learned feature vectors
 

## Usage

The notebook `eggshell.ipynb` and these feature vectors allow reproduction of Figure 9. See the main repository README for instructions on running the simulation scripts.
