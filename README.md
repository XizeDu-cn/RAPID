# RAPID: Modeling per-UMI read counts and gene-specific amplification enables calibrated depth recovery in single-cell RNA-seq

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9–3.12](https://img.shields.io/badge/python-3.9--3.12-3776AB.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

**RAPID** (*read-aware posterior inference and depth recovery*) is an empirical Bayes framework that models per-UMI amplification and read counts to infer undetected cDNA molecules and recover calibrated single-cell gene expression across droplet scRNA-seq, spatial transcriptomics, and single-cell long-read platforms.

Standard alignment pipelines (`Cell Ranger`, `STARsolo`, `Iso-Seq` / `Kinnex`, `EPI2ME`) record the number of sequencing reads supporting each unique molecular identifier (UMI) in `molecule_info.h5` or aligned BAM tags (`CB`/`UB`/`GX`), yet conventional count-matrix workflows discard these per-UMI read counts during deduplication. RAPID leverages this physical signal—or conserved chemistry-matched amplification profiles when alignment files are unavailable—through three coupled stages:

1. **Amplification-aware gene detection ($D_g(t)$ and $r_g$, Eqs. 1–2)**: Fits a 5-d.f. spline-regularized zero-truncated negative binomial (ZTNB) multiplicity model directly from observed per-UMI read counts to estimate each gene's cumulative detection curve and overall library saturation without requiring deeper reference runs.
2. **Self-supervised residual count posteriors ($X_{cg} = Y_{cg} + \Delta_{cg} \ge Y_{cg}$, Eqs. 3–6)**: Subsamples observed reads within the same library to train a variational encoder parameterizing conjugate negative binomial posteriors over missed molecules $\Delta_{cg}$, calibrated across 60 observable strata ($\tau_s$) so recovered counts never overwrite observed molecules and naturally converge to observed counts near saturation.
3. **Uncertainty propagation & experimental design (Eqs. 7–10)**: Combines $M = 10$ calibrated posterior count draws via Rubin's rules and Barnard–Rubin degrees of freedom for Welch, tie-exact Sen–DeLong–Brunner–Munzel Wilcoxon, multi-donor pseudobulk, unequal-depth cross-lane ($r_{g,\ell}$), and memory-constant streaming Chan–Golub–LeVeque differential expression, alongside closed-form target-zero probabilities ($\pi_{0,cg}$) and deeper resequencing yield forecasts.

---

## Contents

- [System Requirements](#system-requirements)
- [Installation Guide](#installation-guide)
- [Self-Contained Demo (Peer-Review Quickstart)](#self-contained-demo-peer-review-quickstart)
- [Instructions for Use](#instructions-for-use)
  - [1. Read-Aware Recovery & Calibrated DE (`Scanpy / AnnData`)](#1-read-aware-recovery--calibrated-de-scanpy--anndata)
  - [2. Count-Only Mode (Chemistry-Matched Amplification Profiles)](#2-count-only-mode-chemistry-matched-amplification-profiles)
  - [3. Unequal-Depth / Multi-Lane Cohorts & 100k-Cell Streaming DE](#3-unequal-depth--multi-lane-cohorts--100k-cell-streaming-de)
  - [4. Resequencing Yield Forecasting & Command-Line Interface](#4-resequencing-yield-forecasting--command-line-interface)
  - [5. R / `Seurat` Interoperability](#5-r--seurat-interoperability)
- [Bundled Profiles & Assets](#bundled-profiles--assets)
- [Repository Structure](#repository-structure)
- [Reproducing Manuscript Benchmarks & Figures](#reproducing-manuscript-benchmarks--figures)
- [License & Citation](#license--citation)

---

## System Requirements

### Operating Systems & Tested Environments
- **Operating systems**: Linux (Ubuntu 20.04 / 22.04, CentOS / Rocky 8+), macOS (13+ Intel & Apple Silicon), and Windows 10/11.
- **Python**: `3.9`, `3.10`, `3.11`, or `3.12` (tested primarily on Python `3.10` and `3.11`).
- **Core Python dependencies** (automatically resolved via `pip` or `conda`):
  - `numpy >= 1.23`, `scipy >= 1.10`, `pandas >= 1.5`, `torch >= 2.0`, `h5py >= 3.7`, `scikit-learn >= 1.2`
  - Optional ecosystem integrations: `anndata >= 0.9`, `scanpy >= 1.9`, `matplotlib >= 3.6`, `pysam >= 0.21`
- **Optional C / R components**:
  - Any standard C99 compiler (`gcc` or `clang` + `zlib`) compiles `rapid/csrc/bam_extract.c` automatically on first BAM access (`>10 million reads/s`), falling back transparently to `pysam` or pure-Python BGZF parsing if unavailable.
  - Optional R (`>= 4.2`) with `Seurat` (v4 or v5) and `reticulate` for [`r/rapid_seurat.R`](r/rapid_seurat.R).

### Hardware Requirements
- **No specialized hardware is required**: All demos, unit tests, and typical single-library analyses (`2,000–15,000` genes across `1,000–20,000` cells) run on a standard laptop CPU (`8–16 GB` RAM).
- **Optional GPU acceleration**: An NVIDIA CUDA GPU (`>= 8 GB` VRAM) accelerates variational encoder training and scales `100,000 cells × 15,000 genes` end-to-end recovery and 10-draw streaming differential expression to `< 9 min` (`<= 7.8 GiB` VRAM, `<= 13.9 GiB` host RAM on an NVIDIA A100).

---

## Installation Guide

### Option A: `pip` (Recommended)

```bash
git clone https://github.com/XizeDu-cn/RAPID.git
cd RAPID
pip install -e ".[all]"
```

For a minimal core installation without `scanpy` or `pysam`:

```bash
pip install -e .
```

### Option B: `conda` or `mamba`

```bash
git clone https://github.com/XizeDu-cn/RAPID.git
cd RAPID
conda env create -f environment.yml
conda activate rapid-sc
```

**Typical installation time**: `< 2 minutes` on a standard desktop or laptop with an existing Python/PyTorch environment (`3–5 minutes` when creating a fresh Conda environment from scratch).

---

## Self-Contained Demo (Peer-Review Quickstart)

A real-derived 10x Genomics Chromium 3′ v3 human PBMC mini dataset subsampled to a 10% read fraction (`examples/demo_data/pbmc_mini_p010.h5ad` and `pbmc_mini_p010_molecules.npz`, `432 KB` total) is bundled directly in the repository.

### Run the Test Suite and Four Self-Contained Demos

```bash
# 1. Automated unit & integration tests (12 tests covering Eqs. 1-10, BAM parser, streaming DE & CLI)
pytest -v

# 2. Demo 1: Read-aware recovery, strict x >= y verification, pi_0, and calibrated DE
python examples/01_quickstart_scanpy_and_de.py

# 3. Demo 2: Resequencing yield forecasting across 1x-10x depth multipliers (Eq. 9)
python examples/02_yield_budget_navigator.py

# 4. Demo 3: Count-only recovery using chemistry-matched amplification profiles
python examples/03_count_only_profile_transfer.py

# 5. Demo 4: Unequal-depth cross-lane shared-prior DE & O(batch*G) streaming Welch DE
python examples/04_unequal_depth_and_streaming.py
```

- **Expected runtime**:
  - Each demo script completes in **`3–8 seconds`** on a standard laptop CPU (`< 3 seconds` on CUDA GPU);
  - The full `pytest -v` test suite completes in **`~15–20 seconds`** on CPU.
- **Expected output (`01_quickstart_scanpy_and_de.py`)**:
  - Fits 5-d.f. spline-regularized ZTNB gene detection and the self-supervised residual posterior without external depth parameters (`mode='molecule_blind_capture'`);
  - Prints `Posterior count draws shape: (10, ...) | support violation rate: 0.000%`, verifying $X_{cg}^{(j)} \ge Y_{cg}$ across every cell, gene, and draw;
  - Outputs calibrated Barnard–Rubin differential expression tables (`qval`, `log2FC`, `df_barnard_rubin`, `fraction_missing_info`, `raw_qval`, `rescued_by_rapid`) recovering canonical immune lineage markers (`LYZ`, `S100A8`, `CD79A`, `MS4A1`, `NKG7`, `GNLY`).

---

## Instructions for Use

### 1. Read-Aware Recovery & Calibrated DE (`Scanpy / AnnData`)

```python
import anndata as ad
import rapid

adata = ad.read_h5ad("low_depth_sample.h5ad")

# Accepts 10x Cell Ranger `molecule_info.h5`, aligned BAM (`CB`/`UB`/`GX`), or `MoleculeTable`
model = rapid.fit_transform(
    adata,
    molecule_h5="molecule_info.h5",   # or bam_path="possorted_genome_bam.bam"
    n_draws=10,
)

# Outputs populated on `adata`:
# - adata.layers["rapid_mean"] : closed-form posterior expectation E[X | Y] (Eq. 5)
# - adata.layers["rapid_pi0"]  : closed-form posterior target-zero probability P(X = 0 | Y) (Eq. 8)
# - adata.uns["rapid_draws"]   : (10, n_cells, n_genes) integer count draws >= Y (Eq. 4)
# - adata.var["rapid_rg"]      : estimated per-gene detection probability r_g (Eq. 2)

# Calibrated multiple-imputation DE (Welch or tie-exact Sen-DeLong-Brunner-Munzel Wilcoxon, Eq. 7)
markers_welch = rapid.tl.de(adata, groupby="cell_type", method="welch")
markers_wilc  = rapid.tl.de(adata, groupby="cell_type", method="wilcoxon")

# Multi-donor cohort pseudobulk DE (prevents single-cell pseudoreplication)
cohort_de = rapid.tl.pseudobulk_de(
    adata,
    donor_col="donor_id",
    condition_col="condition",
    case_label="Stimulated",
    control_label="Control",
    celltype_col="lineage",
    celltype="B",
    paired=True,
)
```

### 2. Count-Only Mode (Chemistry-Matched Amplification Profiles)

When BAM or `molecule_info.h5` files are unavailable (e.g., public count matrices or cross-platform cohorts), count-only RAPID pairs bundled chemistry-matched amplification profiles with exact ZTNB saturation inversion ($S^{\mathrm{prof}}(\hat{p}) = S_{\mathrm{obs}}$) or UMI-ratio anchoring and zero-count concordance shrinkage:

```python
import rapid

print(rapid.list_dictionaries())
# ['10x_3p_v2_pbmc', '10x_3p_v31_mouse_brain', '10x_3p_v31_tumor',
#  '10x_3p_v3_pbmc', '10x_gemx_v4_pbmc', 'dropseq_human_pbmc2',
#  'drosophila_brain_10x_v2', 'human_pbmc_consensus_4553', 'mouse_neural_consensus_2457']

rapid.fit_transform(
    adata,
    dictionary="human_pbmc",          # chemistry-matched profile name or custom JSON path
    sequencing_saturation=0.32,       # optional scalar S_obs from QC report
    n_draws=10,
)
```

### 3. Unequal-Depth / Multi-Lane Cohorts & 100k-Cell Streaming DE

For biological groups sequenced across separate lanes or runs of unequal coverage, pass `lane_key` to estimate run-specific detection rates $\hat{r}_{g,\ell}$ (with molecule-bootstrap replicates across draws) while sharing a single neural prior. For large cohorts (`50,000–100,000+` cells), set `n_draws=0` and run `rapid.tl.streaming_de` to accumulate exact Chan–Golub–LeVeque sufficient statistics in $O(\text{batch} \cdot G)$ memory:

```python
model = rapid.fit_transform(
    adata,
    molecule_h5="pooled_screen_molecule_info.h5",
    lane_key="sequencing_lane",
    n_draws=0,                        # skip allocating 3D (M, N, G) draw tensor in RAM
)

de_large = rapid.tl.streaming_de(
    model,
    adata,
    groupby="perturbation",
    lane_key="sequencing_lane",
    n_draws=10,
    batch_size=512,
)
```

### 4. Resequencing Yield Forecasting & Command-Line Interface

Forecast non-double-counted cumulative cellular UMIs and detected genes per cell across deeper sequencing multiples $t > 1$ (Eq. 9) or second-flowcell molecule survival probabilities (Eq. 10):

```python
report = rapid.tl.predict_yield(
    molecule_h5="pilot_molecule_info.h5",
    fold_grid=(1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0),
)
print(report.recommendation_note)
rapid.tl.plot_yield_curve(report, out_path="pilot_yield_forecast.pdf")
```

Command-line interface (`rapid`):

```bash
rapid list-dicts
rapid yield --molecule-h5 pilot_molecule_info.h5 --out-csv yield.csv --out-plot yield.pdf
rapid recover -i pilot.h5ad -o recovered.h5ad --molecule-h5 pilot_molecule_info.h5
rapid de -i recovered.h5ad -o markers.csv --groupby cell_type
```

### 5. R / `Seurat` Interoperability

```r
source("r/rapid_seurat.R")

seurat_obj <- run_rapid_seurat(
  seurat_obj,
  molecule_h5 = "molecule_info.h5",   # omit to run count-only chemistry-profile mode
  dictionary  = "human_pbmc",
  n_draws     = 10L
)

markers <- find_rapid_markers(seurat_obj, groupby = "seurat_clusters", method = "welch")
```

---

## Bundled Profiles & Assets

| Asset | Path | Description |
| :--- | :--- | :--- |
| `human_pbmc_consensus_4553` | `rapid/assets/dictionaries/` | Consensus ZTNB amplification profile across 4 human PBMC 10x libraries (4,553 genes) |
| `mouse_neural_consensus_2457` | `rapid/assets/dictionaries/` | Consensus ZTNB amplification profile across mouse neural 10x libraries (2,457 genes) |
| `10x_3p_v2_pbmc`, `10x_3p_v3_pbmc`, `10x_gemx_v4_pbmc` | `rapid/assets/dictionaries/` | Chemistry-resolved human PBMC 10x Chromium 3′ v2, v3, and GEM-X v4 profiles |
| `10x_3p_v31_tumor`, `10x_3p_v31_mouse_brain` | `rapid/assets/dictionaries/` | Human A375 CRISPRi melanoma and mouse brain 10x Chromium 3′ v3.1 profiles |
| `dropseq_human_pbmc2` | `rapid/assets/dictionaries/` | Human PBMC2 Drop-seq amplification profile (12,871 genes; `GSE132044`) |
| `drosophila_brain_10x_v2` | `rapid/assets/dictionaries/` | Adult *Drosophila* whole-brain 10x 3′ v2 profile (`GSE228843`) |
| `human_pbmc_mlp` | `rapid/assets/pretrained/` | Reusable 2,000-HVG human PBMC neural prior (`RAPIDModel.from_pretrained("human_pbmc_mlp")`) |
| `pbmc_mini_p010` | `examples/demo_data/` | Self-contained 10x PBMC v3 ($p = 0.10$) mini dataset for `<10s` demos and CI tests |

---

## Repository Structure

```text
RAPID/
├── .github/workflows/ci.yml   # Automated CI (pytest + 4 demos on Ubuntu & macOS, Python 3.10-3.12)
├── rapid/                     # Core Python package (Equations 1-10, C99 BAM streamer, CLI, assets)
├── r/rapid_seurat.R           # Seurat v4/v5 wrapper via reticulate
├── examples/                  # 4 self-contained tutorials + bundled demo_data/
├── reproduce/                 # Manuscript benchmark drivers, manifests & all 18 figure scripts
│   ├── manifests/             # 15-task scoreboard CSV & 96-SRR GSE228843 run manifest
│   ├── benchmarks/            # Droplet, physical resequencing, smRNA FISH & unequal-depth drivers
│   └── figures/               # Exact scripts for Figs. 1-6, Extended Data Figs. 1-8 & Supp. Figs. 1-4
├── tests/                     # Unit & integration test suite
├── environment.yml            # Conda / Mamba environment specification
├── pyproject.toml             # PEP 621 package configuration
├── CITATION.cff               # Citation metadata
└── LICENSE                    # MIT License
```

---

## Reproducing Manuscript Benchmarks & Figures

All public dataset accessions across the 18 benchmark cohorts, step-by-step benchmark driver commands, run manifests, and instructions for rendering all 18 manuscript figures (`Figs. 1–6`, `Extended Data Figs. 1–8`, and `Supplementary Figs. 1–4`) are documented in [`reproduce/README.md`](reproduce/README.md).

---

## License & Citation

RAPID is released under the [MIT License](LICENSE). If you use RAPID in your research, please cite:

> Modeling per-UMI read counts and gene-specific amplification enables calibrated depth recovery in single-cell RNA-seq (2026).

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).
