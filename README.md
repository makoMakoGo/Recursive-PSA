# RPSA: Recursive Principal Skewness Analysis via Householder Orthogonal Elimination

Official MATLAB implementation of **Recursive Principal Skewness Analysis (RPSA)** and its momentum-accelerated counterpart **RMPSA**.

<p align="center">
  <img src="assets/fig_mechanism.png" width="96%" alt="Mechanism of RPSA vs FastPSA">
</p>

## Overview

Principal Skewness Analysis (PSA) precomputes the $L \times L \times L$ third-order coskewness tensor $\mathcal{S}$ once to decouple direction searches from sample count $N$. Recently, **FastPSA** showed that the $m$-th orthogonal direction resides in a reduced core tensor $\mathcal{T}_d \in \mathbb{R}^{d \times d \times d}$ ($d = L - m + 1$), lowering inner iterations to $\Theta(d^3)$ flops. However, FastPSA reconstructs every $\mathcal{T}_d$ from scratch from the ambient tensor $\mathcal{S}$ via SVD null-space decomposition and full three-mode contractions at $\Theta(d L^3)$ flops per stage ($\Theta(L^5)$ total for full extraction).

**RPSA** eliminates this global reconstruction bottleneck:
- **Exact Subspace Truncation**: Aligning each extracted direction $\mathbf{a} \in \mathbb{R}^d$ with $-\mathrm{sign}(a_d)\mathbf{e}_d$ via a single parameter-free Householder reflection forces the $d$-th coordinate on $\mathbf{a}^\perp$ to vanish, reducing deflation to $(d-1)^3$ subtensor truncation.
- **Fused Supersymmetric Rank-One Update**: Exploiting Householder rank-one structure together with third-order supersymmetry collapses all three mode contractions into a single $(d-1)\times(d-1)$ symmetric matrix $\mathbf{A}$ and an in-place $8d^3$-flop update—attaining the $\Omega(d^3)$ output-size lower bound.
- **Exact Solver Equivalence**: RPSA and RMPSA generate the exact same iterates in exact arithmetic as ambient PSA/MPSA and FastPSA/FastMPSA while maintaining $\lVert\mathbf{U}_p^T \mathbf{U}_p - \mathbf{I}_p\rVert_F = \mathcal{O}(L\epsilon _{\mathrm{mach}})$.

### Flop Complexity

Stage-wise flop counts for extracting $p \le L$ directions ($d = L - m + 1$), with full extraction ($p = L$) in brackets:

| Method | Projector / Basis $\mathbf{W}_d$ | Core Tensor $\mathcal{T}_d$ | Inner Solver Iterations |
| :--- | :--- | :--- | :--- |
| **PSA / MPSA** | $\Theta(p L^2)$ $[\Theta(L^3)]$ | $0$ | $\Theta\big(L^3 \sum _{m=1}^p p_m\big)$ $[\Theta(\bar{p} L^4)]$ |
| **FastPSA / FastMPSA** | $\Theta(p L^3)$ $[\Theta(L^4)]$ | $\Theta\big(\sum _{m=1}^{p-1} d L^3\big)$ $[\Theta(L^5)]$ | $\Theta\big(\sum _{m=1}^p p_m d^3\big)$ $[\Theta(\bar{p} L^4)]$ |
| **RPSA / RMPSA (Ours)** | **$\Theta\big(\sum _{m=1}^{p-1} L d\big)$ $[\Theta(L^3)]$** | **$\Theta\big(\sum _{m=1}^{p-1} d^3\big)$ $[\Theta(L^4)]$** | **$\Theta\big(\sum _{m=1}^p p_m d^3\big)$ $[\Theta(\bar{p} L^4)]$** |

---

## Quick Start

Requires MATLAB R2019b or later (no additional toolboxes required).

### 1. Zero-Dependency Verification (~3 Seconds)

Run [`demo_quickstart.m`](demo_quickstart.m) directly in MATLAB—no external dataset download needed:

```matlab
demo_quickstart
```

This script verifies:
1. Single-stage exactness of **Proposition 1** and **Theorem 1** ($\sim 10^{-16}$ relative residual);
2. Orthonormality ($\lVert\mathbf{U}^T\mathbf{U} - \mathbf{I}\rVert_F \sim 10^{-15}$) and skewness equivalence with PSA and FastPSA ($\sim 10^{-14}$);
3. Paired runtime speedups across `PSA`, `FastPSA`, `RPSA`, `MPSA`, `FastMPSA`, and `RMPSA`.

### 2. Standalone Function Usage (`rpsa.m`)

Drop [`rpsa.m`](rpsa.m) into your project to extract $p \le L$ orthogonal skewness directions and features from an $N \times L$ observation matrix `X` ($N$ pixels/samples by $L$ bands/features, $N \gt L$):

```matlab
% RPSA (standard HOPM inner solver)
[U, Y, gamma] = rpsa(X, p);

% RMPSA (momentum-accelerated inner solver)
[U, Y, gamma, info] = rpsa(X, p, Solver="momentum", Tol=1e-4);

% Directly from a precomputed L x L x L supersymmetric coskewness tensor S
[U, ~, gamma] = rpsa(S, p, Input="tensor", Solver="momentum");
```

---

## Reproducing AVIRIS Salinas Benchmarks

<p align="center">
  <img src="assets/fig_salinas.png" width="98%" alt="AVIRIS Salinas Runtime Benchmarks">
</p>

### Full-Extraction Stage-Wise Search Time

Stage-wise runtime on AVIRIS Salinas at $p = L = 200$, $N = 10^4$ (30-trial mean ± std):

| Method | Basis $\mathbf{W}_d$ (s) | Core Tensor $\mathcal{T}_d$ (s) | Inner Solver (s) | Total Search (s) | Speedup (vs. Amb. / Fast) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PSA | 0.05 | 0 | 136.04 | 136.09 ± 29.33 | 1.00× / — |
| FastPSA | 0.31 | 7.94 | 6.13 | 14.38 ± 4.38 | 9.46× / 1.00× |
| **RPSA (Ours)** | **0.02** | **1.19** | **5.93** | **7.14 ± 2.72** | **19.07× / 2.01×** |
| MPSA | 0.05 | 0 | 29.70 | 29.75 ± 6.35 | 1.00× / — |
| FastMPSA | 0.31 | 7.87 | 3.76 | 11.94 ± 3.09 | 2.49× / 1.00× |
| **RMPSA (Ours)** | **0.02** | **1.19** | **3.66** | **4.87 ± 1.42** | **6.10× / 2.45×** |

### Instant Figure & Table Reproduction (Pre-Aggregated 30-Trial Summary)

Pre-aggregated 30-trial benchmark summaries are included in [`benchmarks/salinas_summary.csv`](benchmarks/salinas_summary.csv) and [`benchmarks/salinas_cumulative_L200.csv`](benchmarks/salinas_cumulative_L200.csv). To print Table II and regenerate Figure 2 immediately:

```matlab
addpath('benchmarks');
plot_fig2_table2();
```

### Re-Running All 30 Salinas Trials From Scratch

1. Download the raw 224-band AVIRIS Salinas scene (`Salinas.mat`, $512 \times 217 \times 224$) from the [GIC Hyperspectral Remote Sensing Scenes repository](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) and place it at `data/Salinas.mat`.
2. Run the resumable benchmark suite in MATLAB:
   ```matlab
   addpath('benchmarks');
   run_salinas_timings();   % or run_salinas_timings('path/to/Salinas.mat')
   ```

---

## Repository Structure

```text
Recursive-PSA/
├── rpsa.m                              # Standalone RPSA / RMPSA implementation (Algorithm 1)
├── demo_quickstart.m                   # ~3s synthetic verification of theory & speedups
├── benchmarks/
│   ├── benchmark_rpsa.m                # Paired 6-method single-trial timing harness
│   ├── run_salinas.m                   # Paired single-trial Salinas runner
│   ├── run_salinas_timings.m           # Full 30-trial scaling benchmark suite
│   ├── plot_fig2_table2.m              # Reproduces Figure 2 and prints Table II
│   ├── salinas_summary.csv             # 30-trial mean/std summary across (L, N)
│   └── salinas_cumulative_L200.csv     # 30-trial cumulative curve at L = 200, N = 10^4
├── assets/
│   ├── fig_mechanism.png               # Star reconstruction vs. recursive Householder chain
│   └── fig_salinas.png                 # Salinas scaling and cumulative runtime results
├── LICENSE                             # MIT License
└── README.md
```

---

## Citation

If you find this repository useful in your research, please cite:

```bibtex
@article{rpsa2026,
  author  = {makoMako and Gao, Jingyu and Ji, Luyan and Geng, Xiurui},
  title   = {{RPSA}: Recursive Principal Skewness Analysis via Householder Orthogonal Elimination},
  journal = {IEEE Signal Processing Letters},
  year    = {2026},
  note    = {Submitted}
}
```

## License

Released under the [MIT License](LICENSE).
