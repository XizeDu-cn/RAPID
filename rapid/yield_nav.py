"""Sequencing Yield & Budget Navigator for pilot single-cell and spatial libraries.

Predicts cumulative detected UMIs and detected genes per cell across deeper sequencing
multipliers via Equation (9) without double-counting already observed molecules, compares
against library-global ZTNB (NB-Lib) and naive linear scaling, identifies the diminishing-
returns saturation elbow, and generates a publication-ready diagnostic plot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from rapid.detection import fit_ztnb
from rapid.io import MoleculeTable, read_10x_molecule_h5, stream_bam_molecules
from rapid.model import RAPIDModel


@dataclass
class YieldForecastReport:
    """Structured output of ``rapid.tl.predict_yield``."""

    curve: pd.DataFrame
    pilot_reads_per_cell: float
    pilot_umis_per_cell: float
    pilot_genes_per_cell: float
    pilot_saturation: float
    estimated_capture_recovery: float
    estimated_cDNA_umis_per_cell: float
    recommended_fold: float
    recommendation_note: str


def _fit_global_ztnb_nblib(mol_reads: np.ndarray) -> tuple[float, float]:
    ks, cnts = np.unique(mol_reads.astype(np.int64), return_counts=True)
    return fit_ztnb(ks.astype(np.float64), cnts.astype(np.float64))


def predict_yield(
    molecules: MoleculeTable | None = None,
    molecule_h5: str | None = None,
    bam_path: str | None = None,
    adata=None,
    model: RAPIDModel | None = None,
    fold_grid: Sequence[float] = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0),
    n_samples: int = 10,
    max_epochs: int = 200,
    device: str = "auto",
    seed: int = 2026,
) -> YieldForecastReport:
    """Forecast per-cell UMI and detected-gene yield curves from a pilot sequencing run."""
    if molecules is None:
        if molecule_h5 is not None:
            bcs = list(adata.obs_names) if adata is not None else None
            molecules = read_10x_molecule_h5(molecule_h5, barcodes_keep=bcs)
        elif bam_path is not None and adata is not None:
            gids = adata.var["gene_ids"].astype(str).tolist() if "gene_ids" in adata.var.columns else list(adata.var_names)
            molecules = stream_bam_molecules(bam_path, list(adata.obs_names), gids, list(adata.var_names))
        else:
            raise ValueError("Provide `molecules`, `molecule_h5`, or (`bam_path` + `adata`).")

    if adata is not None:
        molecules = molecules.align_to_anndata(adata)

    y_csr = molecules.to_csr()
    n_cells = max(molecules.n_cells, 1)
    pilot_reads_per_cell = molecules.total_reads / n_cells
    pilot_umis_per_cell = float(np.asarray(y_csr.sum(axis=1)).mean())
    pilot_genes_per_cell = float(np.asarray((y_csr > 0).sum(axis=1)).mean())
    pilot_sat = molecules.sequencing_saturation

    if model is None:
        model = RAPIDModel(max_epochs=max_epochs, device=device, seed=seed)
        model.fit(counts=y_csr, molecules=molecules)

    # Library-global ZTNB (NB-Lib) reference curve for comparison
    m_glob, phi_glob = _fit_global_ztnb_nblib(molecules.mol_reads)
    r_cap_glob = float(np.clip(1.0 - (1.0 + m_glob / phi_glob) ** (-phi_glob), 0.01, 0.9999))
    total_cap_umis_glob = pilot_umis_per_cell / r_cap_glob

    full_draws = model.sample_posterior(counts=y_csr, n_samples=n_samples, seed=seed)
    cDNA_umis_rapid = float(full_draws.sum(axis=2).mean())
    cDNA_genes_rapid = float((full_draws >= 1).sum(axis=2).mean())

    rows = []
    folds_sorted = sorted(set([1.0] + [float(f) for f in fold_grid if float(f) >= 1.0]))
    for f_mult in folds_sorted:
        cum_draws = model.predict_cumulative_counts(f_mult, counts=y_csr, n_samples=n_samples, seed=seed)
        umis_cell = cum_draws.sum(axis=2)  # (M, N)
        genes_cell = (cum_draws >= 1).sum(axis=2)  # (M, N)

        r_glob_f = float(1.0 - (1.0 + f_mult * m_glob / phi_glob) ** (-phi_glob))
        umis_nblib = total_cap_umis_glob * r_glob_f

        rows.append(
            dict(
                fold_multiplier=f_mult,
                reads_per_cell=pilot_reads_per_cell * f_mult,
                rapid_umis_per_cell=float(umis_cell.mean()),
                rapid_umis_ci_lo=float(np.quantile(umis_cell.mean(axis=1), 0.05)),
                rapid_umis_ci_hi=float(np.quantile(umis_cell.mean(axis=1), 0.95)),
                rapid_detected_genes_per_cell=float(genes_cell.mean()),
                rapid_genes_ci_lo=float(np.quantile(genes_cell.mean(axis=1), 0.05)),
                rapid_genes_ci_hi=float(np.quantile(genes_cell.mean(axis=1), 0.95)),
                rapid_fraction_cDNA_umis=float(umis_cell.mean() / max(cDNA_umis_rapid, 1.0)),
                rapid_fraction_cDNA_genes=float(genes_cell.mean() / max(cDNA_genes_rapid, 1.0)),
                nblib_global_umis_per_cell=float(umis_nblib),
                naive_linear_umis_per_cell=float(pilot_umis_per_cell * f_mult),
            )
        )

    df = pd.DataFrame(rows)
    # Identify diminishing-returns elbow: largest fold achieving >= 75% of captured cDNA genes
    # while marginal gain exceeds 15% of initial slope (or first fold >= 80% cDNA gene recovery)
    cand = df[df["rapid_fraction_cDNA_genes"] >= 0.80]
    rec_fold = float(cand["fold_multiplier"].iloc[0]) if len(cand) > 0 else float(df["fold_multiplier"].iloc[-1])
    if model.p_hat_ >= 0.75:
        rec_fold = 1.0
        note = (
            f"Library already recovers ~{100 * model.p_hat_:.1f}% of captured cDNA molecules "
            f"(saturation {100 * pilot_sat:.1f}%); deeper sequencing of the same library yields minimal new genes. "
            "Allocate budget to more cells or biological replicates instead."
        )
    else:
        row_rec = df[df["fold_multiplier"] == rec_fold].iloc[0]
        note = (
            f"Pilot recovers ~{100 * model.p_hat_:.1f}% of captured cDNA molecules. "
            f"Top-up to {rec_fold:g}x ({row_rec['reads_per_cell']:,.0f} reads/cell) is projected to recover "
            f"{row_rec['rapid_detected_genes_per_cell']:,.0f} genes/cell "
            f"({100 * row_rec['rapid_fraction_cDNA_genes']:.1f}% of captured cDNA diversity)."
        )

    return YieldForecastReport(
        curve=df,
        pilot_reads_per_cell=pilot_reads_per_cell,
        pilot_umis_per_cell=pilot_umis_per_cell,
        pilot_genes_per_cell=pilot_genes_per_cell,
        pilot_saturation=pilot_sat,
        estimated_capture_recovery=model.p_hat_,
        estimated_cDNA_umis_per_cell=cDNA_umis_rapid,
        recommended_fold=rec_fold,
        recommendation_note=note,
    )


def plot_yield_curve(report: YieldForecastReport, out_path: str | None = None):
    """Render a clean two-panel UMI & detected-gene yield forecast figure."""
    import matplotlib.pyplot as plt

    df = report.curve
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=200)

    ax = axes[0]
    ax.plot(df["fold_multiplier"], df["rapid_umis_per_cell"], "-o", color="#2B5B84", lw=2.0, label="RAPID (per-gene ZTNB + posterior)")
    ax.fill_between(df["fold_multiplier"], df["rapid_umis_ci_lo"], df["rapid_umis_ci_hi"], color="#2B5B84", alpha=0.18)
    ax.plot(df["fold_multiplier"], df["nblib_global_umis_per_cell"], "--", color="#6C7A89", lw=1.4, label="Global ZTNB (NB-Lib)")
    ax.axhline(report.estimated_cDNA_umis_per_cell, ls=":", color="#B03A2E", lw=1.2, label="Captured cDNA ceiling")
    ax.axvline(report.recommended_fold, ls="-.", color="#1E8449", lw=1.2, label=f"Recommended ({report.recommended_fold:g}x)")
    ax.set_xlabel("Sequencing depth multiplier (x pilot reads)")
    ax.set_ylabel("Predicted UMIs per cell")
    ax.set_title("Cumulative Molecular Yield")
    ax.legend(frameon=False, fontsize=7.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    ax2.plot(df["fold_multiplier"], df["rapid_detected_genes_per_cell"], "-s", color="#1F618D", lw=2.0, label="RAPID detected genes/cell")
    ax2.fill_between(df["fold_multiplier"], df["rapid_genes_ci_lo"], df["rapid_genes_ci_hi"], color="#1F618D", alpha=0.18)
    ax2.axvline(report.recommended_fold, ls="-.", color="#1E8449", lw=1.2, label=f"Elbow ({report.recommended_fold:g}x)")
    ax2.set_xlabel("Sequencing depth multiplier (x pilot reads)")
    ax2.set_ylabel("Detected genes per cell (Y >= 1)")
    ax2.set_title("Single-Cell Gene Detection Forecast")
    ax2.legend(frameon=False, fontsize=7.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(report.recommendation_note, fontsize=8.5, y=1.02)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, bbox_inches="tight", dpi=250)
    return fig
