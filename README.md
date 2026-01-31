# QIB-Regularized Parametrized Quantum Circuits (PennyLane)

Reference implementation for a PQC classifier trained with a Quantum Information Bottleneck (QIB)-style regularization:

\[
\mathcal{L} = \mathcal{L}_{cls} + \alpha \mathcal{L}_{sep} + \beta \mathcal{L}_{comp},
\]
where
- \(\mathcal{L}_{sep} = -\|\mu_0 - \mu_1\|^2\) is class centroid separation in latent Bloch space (subsystem \(A\)),
- \(\mathcal{L}_{comp} = \mathbb{E}_x[\mathrm{Tr}(\rho_A(x)^2)]\) is subsystem purity (compression proxy).

This script runs a multi-seed **label-noise sweep**, produces **mean±std plots**, **sep–gap scatter plots**, and **PCA/t-SNE visualizations** of the learned latent representation, and dumps metrics to JSON.

---

## What this code does

- Generates a 2D synthetic dataset (two Gaussian blobs), standardizes and clips features.
- Splits into train/test with a fixed training size (`n_train=32`).
- Injects label noise at rates in `noise_grid = [0.0, 0.1, 0.2, 0.3]`.
- Trains two models per (noise, seed):
  - **baseline**: \(\alpha=0, \beta=0\)
  - **qib**: \(\alpha=\) `alpha_qib`, \(\beta=\) `beta_qib`
- Aggregates results across seeds and exports paper-ready figures.

---

## Requirements

Python ≥ 3.9

Core:
- `pennylane`
- `numpy`
- `matplotlib`
- `tqdm`
- `scikit-learn`

Install:
```bash
pip install pennylane numpy matplotlib tqdm scikit-learn
