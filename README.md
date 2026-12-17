
# Geometry-Aware Continuous Flow Operator for Two-Dimensional Shallow Water Equations

**Ronit Raj Baishya and Srinivasan Natesan**  
Department of Mathematics, Indian Institute of Technology Guwahati, India

## Overview

This repository develops a geometry-aware extension of the Continuous Flow Operator (CFO) framework for two-dimensional shallow water equations over variable bathymetry.

The research investigates how geometric and physical relationships can be incorporated into learned continuous-time dynamics while retaining their nonlinear representational capabilities.

The framework combines scientific machine learning, numerical analysis, and computational fluid dynamics to investigate the relationship between predictive accuracy and physical consistency.

## Research Contributions

- Geometry-conditioned U-Net-enhanced Fourier neural operator for the full conservative shallow water state.
- Physics-informed flow matching with bathymetry-dependent constraints and rollout fine-tuning.
- Counterfactual terrain-response learning.
- Equilibrium-preserving vector-field correction.
- Finite-volume-inspired physical tangent correction retaining the nonlinear neural remainder.
- Canonical-resolution evaluation of local architectural components.
- Numerical investigations of generalization, spatial-resolution consistency, and computational performance.

## Governing Equations

The two-dimensional shallow water equations are formulated in terms of the conservative state:

$$
\mathbf{q} = [h, hu, hv]^T.
$$

The governing system is

$$
\frac{\partial \mathbf{q}}{\partial t}
+\frac{\partial \mathbf{F}(\mathbf{q})}{\partial x}
+\frac{\partial \mathbf{G}(\mathbf{q})}{\partial y}
=\mathbf{S}(\mathbf{q},b),
$$

where $h$ is the water depth, $u$ and $v$ are velocity components, and $b$ represents spatially varying bathymetry.

The learned continuous-time vector field incorporates bathymetry and its spatial derivatives as geometric inputs.

## Model Formulations

| Model | Description |
|---|---|
| Bathy-CFO | Bathymetry-conditioned CFO baseline |
| Geo-CFO | Geometry-aware CFO with physical training constraints |
| WB-Geo-CFO | Equilibrium-preserving Geo-CFO |
| TC-Geo-CFO | Physical tangent-corrected Geo-CFO |

The Bathy-CFO baseline is an adaptation of the original CFO framework rather than an exact reproduction of its published shallow water implementation.

## Physical Corrections

### Equilibrium Preservation

The equilibrium-preserving formulation subtracts the learned vector field evaluated at the prescribed equilibrium:

$$
\mathcal{N}_{WB}(\mathbf{q})
=
\mathcal{N}(\mathbf{q})
-
\mathcal{N}(\mathbf{q}_{eq}).
$$

### Physical Tangent Consistency

The tangent-corrected formulation replaces the learned local linear response with a prescribed discrete physical tangent:

$$
\mathcal{N}_{TC}(\mathbf{q})
=
J_{FV}\delta\mathbf{q}
+
\mathcal{N}(\mathbf{q})
-
\mathcal{N}(\mathbf{q}_{eq})
-
J_{NN}\delta\mathbf{q},
$$

where

$$
\delta\mathbf{q}=\mathbf{q}-\mathbf{q}_{eq}.
$$

The correction preserves the nonlinear neural remainder without introducing additional trainable parameters.

## Numerical Experiments

The framework is evaluated using independently generated variable-bathymetry shallow water trajectories and numerical reference solutions.

The investigations include:

- In-distribution (ID) prediction.
- Prospective small-disturbance (PSD) prediction.
- Initial-condition generalization (ICG).
- Paired terrain-response experiments.
- Long-time lake-at-rest equilibrium preservation.
- Analytical and discrete physical tangent comparisons.
- Bathymetry derivative sensitivity.
- RK4 and SSPRK3 temporal integration.
- Spatial-resolution transfer from 64 × 64 to 128 × 128 and 256 × 256.
- Matched-budget coarse- and fine-grid training.
- Computational comparisons against PyClaw.

## Key Results

| Metric | Baseline | Modified formulation |
|---|---:|---:|
| Mean paired terrain-response error | 67.32% | 24.85% |
| ID instantaneous vector-field error | 19.92% | 12.69% |
| Mean analytical tangent error | 41.75% | 1.00% |
| Vector-field restriction discrepancy at 256 × 256 | 65.91% | 20.26% |

The first two comparisons evaluate Bathy-CFO against Geo-CFO. The tangent comparison evaluates Geo-CFO against TC-Geo-CFO, while the restriction comparison evaluates direct against canonical-resolution vector-field evaluation.

The equilibrium-corrected formulations preserve the prescribed lake-at-rest equilibrium through t = 20 with zero recorded drift.

### Regime-Dependent Predictive Accuracy

Mean relative full-state trajectory errors:

| Model | ID | PSD | ICG |
|---|---:|---:|---:|
| Bathy-CFO | 3.548% | 3.847% | 4.383% |
| Geo-CFO | 1.499% | 2.582% | 3.040% |
| WB-Geo-CFO | 1.857% | 2.550% | 2.985% |
| TC-Geo-CFO | 10.874% | 1.658% | 1.805% |

Physical tangent correction improves predictions in the tested small-disturbance and initial-condition generalization regimes but deteriorates in-distribution accuracy.

These observations distinguish local physical consistency from global nonlinear predictive accuracy.

### Computational Performance

Matched single-trajectory CPU benchmark:

| Method | Runtime (s) | Peak host RSS (GiB) |
|---|---:|---:|
| Bathy-CFO | 6.944 | 1.161 |
| Geo-CFO | 11.141 | 1.320 |
| WB-Geo-CFO | 16.073 | 1.658 |
| TC-Geo-CFO | 18.483 | 1.601 |
| PyClaw (64 × 64) | 0.056 | 0.230 |
| PyClaw (256 × 256) | 2.212 | 1.168 |

PyClaw remains computationally advantageous in the tested single-trajectory CPU workloads.

The principal contribution of this research is the incorporation of geometric and local physical structure into learned continuous-time dynamics rather than demonstrating general computational superiority over conventional numerical solvers.

## Limitations

- The investigation is restricted to smooth, stationary bathymetry and fully wet initial conditions.
- Equilibrium preservation does not establish general nonlinear stability, positivity, or conservation.
- Physical tangent correction does not guarantee improved finite-amplitude predictions.
- Improved vector-field restriction consistency does not guarantee accurate fine-scale reconstruction.
- Coarse-grid interpolation remains more accurate on several spatial-transfer metrics.
- The matched-budget training experiments do not establish fully converged fine-grid performance.

## Repository Structure

    Pi-CFO/
    ├── cfo.py
    ├── autoregressive.py
    ├── train.py
    ├── models/
    ├── utils/
    ├── scripts/
    │   └── pof_revision/
    ├── data/
    ├── requirements.txt
    ├── README.md
    └── LICENSE

The repository retains the original CFO implementation alongside the geometry-aware extensions, numerical experiment scripts, physical correction investigations, and scientific figure and table generation scripts.

## Dependencies and Reproducibility

The implementation builds on the JAX-based CFO framework and uses PyClaw for shallow water reference simulations.

The original framework requirements are provided in `requirements.txt`. Individual numerical experiments may require additional dependencies, datasets, trained checkpoints, and experiment-specific configurations.

Large datasets and model checkpoints are not necessarily distributed through this GitHub repository.

## Research Directions

Future investigations include:

- Nonlinear structure-preserving neural operators.
- Conservative and positivity-preserving learned dynamics.
- Wetting and drying processes.
- Time-dependent and nonsmooth bathymetry.
- Multiscale physical corrections.
- Inverse problems and uncertainty quantification.

## Citation

If you use this geometry-aware extension, please acknowledge the following work:

**Ronit Raj Baishya and Srinivasan Natesan.**  
*Geometry-Aware Continuous Flow Operator for Two-Dimensional Shallow Water Equations.*

Manuscript under review at Physics of Fluids.

## Original CFO Framework and Acknowledgments

This research builds upon the original Continuous Flow Operator framework developed by Xianglong Hou, Xinquan Huang, and Paris Perdikaris at the University of Pennsylvania.

Original paper:

[CFO: Learning Continuous-Time PDE Dynamics via Flow-Matched Neural Operators](https://arxiv.org/abs/2512.05297)

    @article{hou2025cfo,
      title={CFO: Learning Continuous-Time PDE Dynamics via Flow-Matched Neural Operators},
      author={Hou, Xianglong and Huang, Xinquan and Perdikaris, Paris},
      journal={arXiv preprint arXiv:2512.05297},
      year={2025}
    }

The original CFO implementation and its authors are acknowledged for providing the computational foundation of this research.

## License

MIT License. See [LICENSE](LICENSE).

The software license is separate from the copyright and licensing arrangements of the associated research manuscript.
