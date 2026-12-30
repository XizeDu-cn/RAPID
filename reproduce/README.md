# Reproducing Manuscript Benchmarks and Figures

This directory provides benchmark drivers, accession manifests, and exact plotting scripts reproducing **Figures 1–6**, **Extended Data Figures 1–8**, and **Supplementary Figures 1–4** of:

> *Modeling per-UMI read counts and gene-specific amplification enables calibrated depth recovery in single-cell RNA-seq* (2026).

---

## 1. Public Datasets Across All 18 Evaluated Cohorts

All datasets analyzed in the study are publicly available (full sample metadata in `Supplementary Table 1`):

| Cohort | Species & Tissue / System | Assay / Chemistry | Public Accession / Source |
| :--- | :--- | :--- | :--- |
| **1–8. Primary 10x Droplet Benchmarks** (`PBMC 1k v3`, `PBMC 10k CITE-seq`, `PBMC 8k v2`, `PBMC 60k GEM-X`, `Human GBM v3`, `A375 dCas9-KRAB CRISPRi v3.1`, `Mouse Neural NextGEM`, `Mouse Neural GEM-X`) | Human PBMCs, glioblastoma, A375 melanoma; mouse E18 cortex | 10x Chromium 3′ v2, v3, v3.1 & GEM-X v4 (`molecule_info.h5`, 11 sample libraries) | 10x Genomics Public Datasets (`Supplementary Table 1`) |
| **9. Cross-Platform Short-Read Pairs** | Human PBMCs (3′ & 5′ barcode-matched pairs) | Paired Illumina NovaSeq vs Ultima Genomics / single-end Illumina | NCBI GEO: `GSE197452` |
| **10–11. Multi-Round Human PBMC2 Resequencing** | Human PBMCs (matched donor across assays) | 2-flowcell 10x 3′ v2, 3-round Drop-seq, Smart-seq2 (273 cells) & Bulk RNA-seq | NCBI GEO: `GSE132044` |
| **12. Multi-Round *Drosophila* Brain Resequencing** | *D. melanogaster* whole brain (`W1118CS`, `hPINK1`, `LRRK2`) | Eight 5-day 10x 3′ v2 + two 25-day 10x 3′ v3 libraries across all **96 SRA runs** (`773.0M` read pairs; manifest in [`manifests/gse228843_10samples_96srr_manifest.csv`](manifests/gse228843_10samples_96srr_manifest.csv)) | NCBI GEO: `GSE228843` |
| **13. Melanoma Drop-seq & smRNA FISH** | Human `WM989` melanoma (`8,498` Drop-seq cells; up to `88,040` FISH cells) | Drop-seq (`12,241` expressed genes) + 16-gene smRNA FISH | NCBI GEO: `GSE99330` |
| **14. Mouse Brain Spatial Transcriptomics** | *M. musculus* sagittal anterior brain (`2,695` spots, `14` domains) | 10x Visium (`molecule_info.h5`) + Allen Mouse Brain Atlas ISH | 10x Genomics & https://mouse.brain-map.org |
| **15. Parkinson's Disease Substantia Nigra Cohort** | Human post-mortem substantia nigra (`6` PD vs `6` controls, `52,124` nuclei) | 10x Chromium snRNA-seq (`5` random 0.55× half-splits per donor, `60` evaluations) | NCBI GEO: `GSE148434` |
| **16. Paired 8-Donor IFN-$\beta$ PBMC Cohort** | Human PBMCs (`8` donors ± IFN-$\beta$, `24,679` cells, `8` lineages) | 10x Chromium 3′ v2 | NCBI GEO: `GSE96583` |
| **17a. PacBio Revio Single-Cell Long-Read PBMCs** | Human PBMCs (`8,816` barcode-matched cells, `8` lineages) | Two PacBio Revio Kinnex SMRT Cells of the same cDNA library (`54.8M` + `53.7M` reads) | `https://downloads.pacbcloud.com/public/dataset/Kinnex-single-cell-RNA/` (`DATA-MAS-Revio-PBMC-1/2`) |
| **17b. ONT PromethION Single-Cell Long-Read HEK293T** | Human HEK293T (`1,555` barcode-matched cells) | Two ONT PromethION R10.4.1 flow cells of the same 10x GEM-X library (`85.2M` + `86.2M` reads) | `s3://ont-open-data/sc_gemx_2025.02/` |
| **18. LongBench Cross-Platform Mixture** | Eight human lung cancer cell lines (`4,864` barcode-matched cells) | Same 10x 3′ v3.1 cDNA pool sequenced by PacBio Kinnex, ONT & deep Illumina NovaSeq | NCBI GEO: `GSE303762` |

---

## 2. Bundled Reproducibility Manifests (`reproduce/manifests/`)

- [`manifests/fig6e_scoreboard_15tasks.csv`](manifests/fig6e_scoreboard_15tasks.csv): Complete unrounded 14-workflow × 15-task benchmark matrix underlying `Fig. 6e`, `Extended Data Fig. 8g`, and `Supplementary Table 4` (ranked with `scipy.stats.rankdata(..., method="min")`).
- [`manifests/gse228843_10samples_96srr_manifest.csv`](manifests/gse228843_10samples_96srr_manifest.csv): Per-run SRA accession manifest across all 96 runs of the 10 *Drosophila* brain libraries in `GSE228843` (10x chemistry version, UMI length, Read 2 length, shallow/deep run pairing, and spot counts).

---

## 3. Benchmark Drivers (`reproduce/benchmarks/`)

- [`benchmarks/run_droplet_benchmark.py`](benchmarks/run_droplet_benchmark.py): Performs read-disjoint binomial read partitioning ($p \in \{0.50, 0.25, 0.10\}$ vs $1 - p$ reference) on any 10x `molecule_info.h5` file and evaluates count CRPS, 95% credible-interval coverage, $x \ge y$ support conservation, and Barnard–Rubin differential expression (`Figs. 1–3`).
- [`benchmarks/run_blind_resequencing_benchmark.py`](benchmarks/run_blind_resequencing_benchmark.py): Evaluates standalone unknown-$p$ read-aware RAPID ($r_g = D_g(1)$) and count-only RAPID ($S^{\mathrm{prof}}(\hat{p}) = S_{\mathrm{obs}}$ and UMI-ratio anchoring) on multi-round physical resequencing libraries (`Figs. 1e, 3f`, `Extended Data Fig. 3a`).
- [`benchmarks/run_melanoma_smfish_validation.py`](benchmarks/run_melanoma_smfish_validation.py): Runs count-only RAPID with the independent `dropseq_human_pbmc2` profile on `GSE99330` WM989 melanoma Drop-seq counts and compares continuous latent Gamma rate draws ($\lambda_{cg} \mid Y_{cg}$, Eq. 3) against smRNA FISH (`Fig. 2b,c`, `Extended Data Fig. 3b`).
- [`benchmarks/run_unequal_depth_benchmark.py`](benchmarks/run_unequal_depth_benchmark.py): Evaluates shared-prior multi-lane RAPID (lane-specific $\hat{r}_{g,\ell}$ with molecule-bootstrap replicates across draws) and streaming Chan–Golub–LeVeque Welch DE under unequal sequencing depth (`Fig. 4a–c`, `Extended Data Fig. 6a,b`).

---

## 4. Rendering All 18 Manuscript Figures (`reproduce/figures/`)

Install the optional figure-plotting dependencies (`pip install -e ".[figures]"`), point `RAPID_SOURCE_DATA_DIR` to the extracted processed benchmark archive deposited on Zenodo, and execute any figure script directly:

```bash
export RAPID_SOURCE_DATA_DIR=/path/to/RAPID_Zenodo_SourceData
export RAPID_FIGURE_OUT_DIR=./rendered_figures

# Main Figures 1-6
for i in 1 2 3 4 5 6; do
    python reproduce/figures/fig${i}.py
done

# Extended Data Figures 1-8
for i in 1 2 3 4 5 6 7 8; do
    python reproduce/figures/edfig${i}.py
done

# Supplementary Figures 1-4
for i in 1 2 3 4; do
    python reproduce/figures/suppfig${i}.py
done
```

Each script writes vector `.pdf` and high-resolution `.png` panels to `$RAPID_FIGURE_OUT_DIR` alongside exact plotted summary statistics in `$RAPID_FIGURE_OUT_DIR/numbers/<figure>.json`.
