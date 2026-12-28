# DependenceMMD

**A Research Project on Dependence-Aware Two-Sample Testing**

## Overview

DependenceMMD investigates the reliability of nonparametric two-sample tests under serial dependence, focusing on **Maximum Mean Discrepancy (MMD)** and **Energy Distance**.

Although these methods are widely used for comparing distributions under independent observations, serial dependence can distort their statistical calibration and inflate Type I error rates.

The project aims to develop and evaluate practical diagnostic and calibration strategies for more reliable two-sample inference with dependent data.

## Research Scope

The research combines statistical methodology, simulation studies, and real-data experiments, focusing on:

- Dependence-aware diagnostics for detecting potential Type I error inflation.
- Automatic block-length selection using dependence information in reproducing kernel Hilbert spaces (RKHS).
- Comparison of bootstrap-based and resampling-free calibration methods.
- Evaluation under linear, nonlinear, heavy-tailed, and multivariate dependence structures.
- Investigation of performance on synthetic multichannel EEG data.

## Methodology

The experimental framework includes:

- Kernel MMD and Energy Distance.
- Dependent Wild Bootstrap (DWB).
- Recentered Block Bootstrap (RCBB) and related resampling methods.
- Two-Sample Self-Normalization (2S-SS-SN).
- Dependence diagnostics and adaptive block-length selection.

## Project Progress

The research follows a staged experimental roadmap.

- **Stage 1 — Dependence Diagnostics:** Completed, including diagnostic evaluation and Gate 1b validation.
- **Stage 2 — Block Selection & Calibration:** Completed, including selector comparisons, calibration experiments, and Gate 2b evaluation.
- **Stage 3 — Extended Experiments:** In progress, covering larger-scale simulations, power analysis, and synthetic EEG experiments.

The implementation includes reproducible random-number generation, pre-registered experimental protocols, automated testing, SHA-256-verified checkpoints, and resumable simulation pipelines.

## Repository Structure

```text
src/          Research implementation and experimental drivers
output/       Results, figures, audit reports, and preregistrations
notebooks/    Experimental notebooks
```

## Reproducibility

Experiments are implemented in Python using NumPy, SciPy, Pandas, and related scientific libraries. Simulation runs support deterministic seeding, checkpoint verification, and recovery from interrupted executions.

## Author

**Ali Taghizadeh**  
Computer Science Researcher