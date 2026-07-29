# PINN-CD: Physics-Informed Neural Networks with Coordinate Dependence

Code repository for the paper *PINN-CD: Physics-Informed Neural Networks with Coordinate Dependence*.

## Overview

PINN-CD is a coordinate-dependence-based framework for dense solution-field learning in PDE-governed systems. It jointly encodes:

- **Between-coordinate dependence** via tensor decomposition (CP, Tensor-Train, Tucker)
- **Coordinate-wise dependence** via PDE-guided regularization applied to the reconstructed solution field

## Requirements

- Python 3.8+
- [JAX](https://github.com/google/jax) + Flax (for training notebooks)
- NumPy, SciPy, Matplotlib (for visualization scripts)

Install dependencies:
```bash
pip install jax flax numpy scipy matplotlib
```

## Repository Structure

| File | Description |
|------|-------------|
| `PINNCD_KG_Helmholtz.ipynb` | Training and evaluation for Klein-Gordon and Helmholtz benchmarks |
| `PINNCD_Resin_Flow.ipynb` | Resin flow case study (Tensor-PINN baseline) |
| `PINNCD_Resin_Flow_CD.ipynb` | Resin flow case study with PINN-CD (coordinate-wise regularization + Kendall adaptive weighting) |
| `KG_analytical_viz.py` | Visualization of the Klein-Gordon analytical solution |
| `Helmholtz_analytical_viz.py` | Visualization of the 3D Helmholtz analytical solution |
| `Helmholtz2D_viz.py` | Visualization of 2D coordinate-dependence examples (Bessel and anisotropic diffusion solutions) |
| `ResinFlow_solution_viz.py` | Numerical finite-difference solution and visualization for the resin flow PDE |

## Quick Start

### Visualization scripts (no training required)

```bash
python KG_analytical_viz.py          # Outputs KG_analytical_viz.png
python Helmholtz_analytical_viz.py   # Outputs Helmholtz_analytical_viz.png
python Helmholtz2D_viz.py            # Outputs Helmholtz2D_viz.png
python ResinFlow_solution_viz.py     # Outputs ResinFlow_solution_viz.png
```

### Training notebooks

Open and run the Jupyter notebooks in order:
1. `PINNCD_KG_Helmholtz.ipynb` — reproduces Tables 1–4 (Klein-Gordon and Helmholtz results)
2. `PINNCD_Resin_Flow_CD.ipynb` — reproduces Table 6 (resin flow results)

Training is implemented in JAX and is recommended to run on a GPU (Google Colab with GPU runtime is supported).

## Benchmark PDE Systems

### Simulation 1: (2+1)D Klein-Gordon
- Domain: $(x_1, x_2) \in [-1,1]^2$, $t \in [0,10]$
- Exact solution: $u = (x_1 + x_2)\cos(2t) + x_1 x_2 \sin(2t)$

### Simulation 2: 3D Helmholtz
- Domain: $(x_1, x_2, x_3) \in [-1,1]^3$
- Exact solution: $u = \sin(4\pi x_1)\sin(4\pi x_2)\sin(3\pi x_3)$

### Case Study: 1D Transverse Resin Flow
- Non-dimensional nonlinear diffusion PDE for void ratio $\hat{e}(\hat{X}, \hat{t})$
- Physical parameters from Lee et al. (2025)
- Performance metric: physics-informed loss $L_\text{phy}$ on a $100 \times 100$ testing grid

## Citation

If you use this code, please cite the paper (details to be added upon acceptance).
