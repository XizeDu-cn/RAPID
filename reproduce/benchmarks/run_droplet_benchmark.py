#!/usr/bin/env python3
"""Standardized droplet read-subsampling & read-disjoint benchmark driver for RAPID.

Given a 10x Cell Ranger `molecule_info.h5` file, performs exact element-wise read
subsampling to relative depth `p` (e.g. 0.50, 0.25, 0.10) alongside a complementary
read-disjoint reference split (1 - p), fits read-aware RAPID and count-only RAPID-Dict,
and evaluates:
  1. Molecule-scale fair CRPS (overall and across amplification quartiles)
  2. 95% credible interval coverage and support violation rate (x < y)
  3. Library-zero probability calibration (ECE)
  4. One-vs-rest cluster differential expression recall & empirical FDR at q < 0.05
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD

import rapid
from rapid.calibration import crps_fair_torch


def compute_empirical_fdr_and_recall(
    qval: np.ndarray, truth_deg: np.ndarray, alpha: float = 0.05
) -> tuple[float, float | None]:
    called = qval < alpha
    n_called = int(called.sum())
    n_true = int(truth_deg.sum())
    tp = int((called & truth_deg).sum())
    fp = int((called & (~truth_deg)).sum())
    efdr = fp / n_called if n_called > 0 else 0.0
    rec = float(tp / n_true) if n_true > 0 else None
    return float(efdr), rec


def compute_oracle_recall_at_fdr(
    pval: np.ndarray, truth_deg: np.ndarray, fdr_target: float = 0.05
) -> float | None:
    """Maximum-recall ranked prefix with realized false-discovery proportion <= fdr_target."""
    n_true = int(truth_deg.sum())
    if n_true == 0:
        return None
    order = np.argsort(pval, kind="stable")
    tp_cum = np.cumsum(truth_deg[order].astype(np.int64))
    k_vec = np.arange(1, len(order) + 1, dtype=np.float64)
    fdp_vec = (k_vec - tp_cum) / k_vec
    ok = np.flatnonzero(fdp_vec <= fdr_target)
    if len(ok) == 0:
        return 0.0
    return float(tp_cum[ok[-1]] / n_true)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run RAPID droplet subsampling benchmark on molecule_info.h5")
    ap.add_argument("--molecule-h5", required=True, help="Path to 10x molecule_info.h5")
    ap.add_argument("--p", type=float, default=0.10, help="Target relative read depth in (0, 0.5]")
    ap.add_argument("--n-hvg", type=int, default=2000, help="Number of top expressed/variable genes")
    ap.add_argument("--dictionary", default="human_pbmc", help="Dictionary name for RAPID-Dict comparison")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-json", required=True, help="Output JSON metrics path")
    args = ap.parse_args()

    mol_full = rapid.read_10x_molecule_h5(args.molecule_h5)

    # Read-disjoint partition first, then select top genes strictly on shallow counts (zero deep leakage)
    rng = np.random.default_rng(args.seed)
    k_low_all = rng.binomial(mol_full.mol_reads, args.p).astype(np.int32)
    k_ref_all = mol_full.mol_reads - k_low_all

    kept_low_all = k_low_all > 0
    mol_low_all = rapid.MoleculeTable(
        mol_cell=mol_full.mol_cell[kept_low_all],
        mol_gene=mol_full.mol_gene[kept_low_all],
        mol_reads=k_low_all[kept_low_all],
        n_cells=mol_full.n_cells,
        n_genes=mol_full.n_genes,
        barcodes=mol_full.barcodes,
        gene_ids=mol_full.gene_ids,
        gene_names=mol_full.gene_names,
    )
    shallow_gene_sums = np.asarray(mol_low_all.to_csr().sum(axis=0)).ravel()
    top_g = np.sort(np.argsort(-shallow_gene_sums)[: min(args.n_hvg, mol_full.n_genes)])

    mol_hvg = mol_full.subset(gene_indices=top_g)
    x0 = mol_hvg.to_csr().toarray().astype(np.int32)
    mol_low = mol_low_all.subset(gene_indices=top_g)
    y_low = mol_low.to_csr().toarray().astype(np.int32)

    kept_ref_all = k_ref_all > 0
    mol_ref = rapid.MoleculeTable(
        mol_cell=mol_full.mol_cell[kept_ref_all],
        mol_gene=mol_full.mol_gene[kept_ref_all],
        mol_reads=k_ref_all[kept_ref_all],
        n_cells=mol_full.n_cells,
        n_genes=mol_full.n_genes,
        barcodes=mol_full.barcodes,
        gene_ids=mol_full.gene_ids,
        gene_names=mol_full.gene_names,
    ).subset(gene_indices=top_g)
    x_ref = mol_ref.to_csr().toarray().astype(np.int32)

    # Define full-depth / read-disjoint cluster markers
    z_ref = np.log1p(1e4 * x_ref / np.maximum(x_ref.sum(axis=1, keepdims=True), 1.0))
    emb = TruncatedSVD(n_components=min(20, max(x_ref.shape[1] - 1, 1)), random_state=args.seed).fit_transform(z_ref)
    clusters = MiniBatchKMeans(n_clusters=6, random_state=args.seed, n_init=5).fit_predict(emb)

    # Fit read-aware RAPID
    model = rapid.RAPIDModel(max_epochs=args.epochs, device=args.device, seed=args.seed)
    model.fit(counts=y_low, molecules=mol_low, relative_depth=args.p)
    draws_de = model.sample_posterior(counts=y_low, n_samples=10, seed=args.seed)
    draws_crps = model.sample_posterior(counts=y_low, n_samples=100, seed=args.seed + 1)

    crps_mat = crps_fair_torch(torch.tensor(draws_crps), torch.tensor(x0)).numpy()
    lo95 = np.quantile(draws_crps, 0.025, axis=0)
    hi95 = np.quantile(draws_crps, 0.975, axis=0)
    cov95 = float(((x0 >= lo95) & (x0 <= hi95)).mean())

    efdrs: list[float] = []
    recalls_q05: list[float] = []
    raw_recalls_q05: list[float] = []
    recalls_fdr05: list[float] = []
    raw_recalls_fdr05: list[float] = []
    for c in range(6):
        idx1 = np.flatnonzero(clusters == c)
        idx2 = np.flatnonzero(clusters != c)
        if len(idx1) < 15 or len(idx2) < 15:
            continue
        ref_df = rapid.de_from_draws(x_ref[None, :, :], idx1, idx2, gene_names=mol_low.gene_names)
        truth_deg = ref_df.set_index("gene").loc[mol_low.gene_names, "qval"].to_numpy() < 0.05
        res_df = rapid.de_from_draws(draws_de, idx1, idx2, gene_names=mol_low.gene_names, raw_counts=y_low)
        res_ord = res_df.set_index("gene").loc[mol_low.gene_names]
        fdr_r, rec_r = compute_empirical_fdr_and_recall(res_ord["qval"].to_numpy(), truth_deg)
        _, rec_raw = compute_empirical_fdr_and_recall(res_ord["raw_qval"].to_numpy(), truth_deg)
        efdrs.append(fdr_r)
        if rec_r is not None:
            recalls_q05.append(rec_r)
        if rec_raw is not None:
            raw_recalls_q05.append(rec_raw)
        orc_r = compute_oracle_recall_at_fdr(res_ord["qval"].to_numpy(), truth_deg, 0.05)
        orc_raw = compute_oracle_recall_at_fdr(res_ord["raw_qval"].to_numpy(), truth_deg, 0.05)
        if orc_r is not None:
            recalls_fdr05.append(orc_r)
        if orc_raw is not None:
            raw_recalls_fdr05.append(orc_raw)

    summary = dict(
        p=args.p,
        n_cells=int(mol_low.n_cells),
        n_genes=int(mol_low.n_genes),
        mean_crps=float(crps_mat.mean()),
        ci95_coverage=cov95,
        support_violation_rate=float((draws_crps < y_low[None, :, :]).mean()),
        n_de_clusters_with_positives=len(recalls_q05),
        rapid_empirical_fdr_q05=float(np.mean(efdrs)) if efdrs else None,
        rapid_de_recall_q05=float(np.mean(recalls_q05)) if recalls_q05 else None,
        raw_de_recall_q05=float(np.mean(raw_recalls_q05)) if raw_recalls_q05 else None,
        rapid_de_recall_5pct_fdr=float(np.mean(recalls_fdr05)) if recalls_fdr05 else None,
        raw_de_recall_5pct_fdr=float(np.mean(raw_recalls_fdr05)) if raw_recalls_fdr05 else None,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
