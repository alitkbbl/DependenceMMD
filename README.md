# Dependence-Aware Two-Sample Testing with Kernel MMD and Energy Distance

Code, results and manuscript sources for the paper:

> **Dependence-Aware Two-Sample Testing with Kernel MMD and Energy Distance: Pre-Test Diagnostics, Finite-Sample Bootstrap Corrections, and Empirical Validation on Multichannel EEG**
> Ali Taghizadeh, Department of Mathematics and Computer Science, Amirkabir University of Technology (Tehran Polytechnic)

## Why this project

Kernel MMD and energy distance are popular tools for asking whether two multivariate samples come from the same distribution. They are usually calibrated by random permutation, which assumes that observations are exchangeable. Time series such as EEG recordings or financial returns are not, and the test can then reject a true null hypothesis far more often than its nominal level suggests.

This project looks at three practical questions:

1. Is the dependence in a given data set strong enough to require a correction?
2. How should dependent bootstraps be tuned in finite samples?
3. Which test should be used, and when?

> 📄 **Full methodology, derivations, and discussion:** **[Read the complete manuscript →](https://www.google.com/search?q=paper%2Fjournal%2Fmain.pdf)**

## What is included

- **`tr_floor`**, a diagnostic that predicts the Type I error of the permutation test from lag autocovariances of the centered Gram matrix, without any resampling.
- **`DWB-ad` and `RCBB-ad`**, amended adaptive wild and block bootstraps. Block lengths are selected from each coordinate and its square (`PPW-X^2`), enlarged by a factor of 3 when dependence is detected, and combined with a variance correction for demeaning.
- **`2S-SS-SN`**, a two-sample, sample-splitting self-normalized test. It needs no resampling and handles unequal sample sizes and unequal dependence.
- **Baselines:** pooled permutation (`Perm`), a fixed-bandwidth dependent wild bootstrap (`DWB-20`) and a long-run Satterthwaite approximation (`LR-Sat`).
- **An EEG study** covering all 109 subjects of the PhysioNet EEG Motor Movement/Imagery data set (12,602 tests).

## Main findings

In short, no method wins everywhere. Self-normalization gives the most stable Type I error and is fast; the amended bootstraps are more powerful but less reliably calibrated.

### Type I error

Results over 246 core null configurations, with 1,000 replicates each and nominal level 0.05. "In band" means an empirical size between 0.025 and 0.075.

| Method | In band | Below 0.025 | Above 0.10 | Size RMSE | Maximum size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `2S-SS-SN` | 194 | 0 | 21 | 0.035 | 0.235 |
| `RCBB-ad` | 141 | 24 | 44 | 0.081 | 0.465 |
| `DWB-ad` | 131 | 28 | 44 | 0.069 | 0.402 |
| `LR-Sat` | 82 | 0 | 112 | 0.147 | 0.727 |
| `DWB-20` | 36 | 6 | 161 | 0.150 | 0.641 |
| `Perm` | 27 | 17 | 202 | 0.581 | 1.000 |

### Diagnostic

The predictions of `tr_floor` follow the observed permutation size closely (Spearman correlation 0.967, RMSE 0.082). No configuration was labelled safe while its observed size exceeded 0.10. This is a statement about configurations: individual data sets can still be misrouted, particularly under volatility clustering in small samples.

### Power and runtime

- In the 107 alternative configurations where both tests hold their level, mean size-adjusted power is 0.48 for `DWB-ad` and 0.38 for `2S-SS-SN`, a relative loss of about 21–22% for self-normalization.
- At n = 1000 and d = 5 on a single thread, `2S-SS-SN` takes 66.9 ms, about 4.4 times faster than `DWB-ad` (293 ms) and `RCBB-ad` (291 ms). The diagnostic takes 170 ms.

### EEG

All results below use 25 s segments at 40 Hz with a 1 Hz high-pass filter.

| | `Perm` | `DWB-ad` | `2S-SS-SN` |
| :--- | :---: | :---: | :---: |
| Rejections between two segments of the same resting run (19 channels) | 31.2–49.5% | 15.6–20.2% | 11.9–14.7% |
| Eyes open vs. eyes closed detected (Gaussian kernel, 19 channels) | 93.6% | 78.0% | 67.9% |

On stationary surrogate data (8, 19 and 64 channels), the dependence-aware tests behave much closer to the nominal level: 2.3–6.5% for `DWB-ad`, 2.8–7.0% for `RCBB-ad` and 5.0–6.9% for `2S-SS-SN`.

## Which test should I use?

1. **Run `tr_floor` first.** Ordinary permutation is reasonable only if the predicted size is at most 0.06, stationarity is plausible and there is no sign of strong negative dependence.
2. **Otherwise, choose according to your priority.**
   - Use `2S-SS-SN` when Type I error control matters most, when series are long and speed matters, or when you suspect strong persistence, volatility clustering, unequal dependence or high-dimensional negative dependence.
   - Use `DWB-ad` (or `RCBB-ad`) when power matters most, the sample size is moderate and dependence is positive and mild to moderate.
3. **Think about the kernel and preprocessing.** With heavy tails, prefer a Gaussian or Laplacian kernel to an energy kernel with q ≥ 1. For oscillatory signals, use segments that span many cycles, remove slow drift, and downsample only if the frequencies of interest are preserved.

> **Note:** Very short oscillatory signals and small samples with volatility clustering (GARCH) remain challenging for all methods. The paper discusses these and the other limitations in full.

## Repository layout

| Path | Contents |
| :--- | :--- |
| `src/shared/` | Python modules collected in one place |
| `src/stage_*/`, `src/twostage/` | Modules grouped by stage of the study |
| `notebooks/` | Colab notebooks for the experiments, grouped by stage |
| `oracles/` | Tabulated CDF of the self-normalization pivot (`sn_pivot_cdf.npz`) |
| `output/` | Summary tables, manifests and experimental outputs |
| `paper/journal/` | Manuscript and supplement sources, references and figures |
| `requirements.txt` | Python dependencies |

## Getting started

The experiments are written in Python and provided as Colab notebooks, with the underlying modules in `src/`. Saved outputs are available in `output/`, so you can inspect the results without rerunning anything.

### Installation

```bash
git clone https://github.com/alitkbbl/DependenceMMD.git
cd DependenceMMD
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Using the modules in `src/`

To import the modules from your own scripts, run the following from the repository root:

```bash
export PYTHONPATH="$PWD/src/shared:$PYTHONPATH"
python -c "import core_mmd_energy, calibration_methods, dgps"
```

The main building blocks are `core_mmd_energy.py`, `calibration_methods.py`, `block_selection.py` and `dgps.py`. The stage-specific modules (`stage*.py`, `gate2b.py` and `twostage_audit.py`) sit alongside them.

### Running the notebooks

| Folder in `notebooks/` | Notebooks |
| :--- | :--- |
| `stage_1/` | `Stage1_MMD_Energy_Colab.ipynb`, `Stage1b_Gate1b_Colab.ipynb` |
| `stage_2/` | `Stage2A_Selector_Audit_Colab.ipynb`, `Stage2B_Calibration_Lock_Colab.ipynb`, `Gate2b_Amendments_Colab.ipynb` |
| `stage_3/` | `stage3c_colab.ipynb` |
| `stage_4/` | `stage4_eeg_colab.ipynb`, `stage4b_colab.ipynb` |
| `twostage/` | `twostage_audit_colab.ipynb` |

**In Google Colab:** open a notebook through *File → Open notebook → GitHub*, then check the setup cells and file paths before running it.

**Locally:** start Jupyter from the repository root. The notebooks were written for Colab, so any Colab-specific cells or paths may need to be adjusted.

```bash
pip install jupyterlab
jupyter lab notebooks/
```

### Building the manuscript

You need a standard TeX Live installation (`pdflatex` and `bibtex`):

```bash
cd paper/journal
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
pdflatex supplement.tex && bibtex supplement && pdflatex supplement.tex && pdflatex supplement.tex
```

## Data

The EEG recordings come from the publicly available [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., 2004; Goldberger et al., 2000). Synthetic data are generated by the code from fixed random seeds.

## License and contact

See [LICENSE](https://www.google.com/search?q=LICENSE) for terms of use. Questions and feedback are welcome at `ali.taghizade@aut.ac.ir`.