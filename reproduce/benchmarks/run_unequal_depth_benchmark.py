#!/usr/bin/env python3
"""Unequal-depth / cross-lane differential expression benchmark driver (Fig. 4a-c, EDFig. 6a,b).

Evaluates shared-prior multi-lane RAPID (lane-specific ZTNB detection `r_{g,l}` with
molecule-bootstrap draws `r_{g,l}^{(j)}`) against raw Welch/Wilcoxon testing under:
  1. Within-group unequal-depth biological null splits (e.g. 0.55x substantia nigra split)
  2. Bidirectional cross-lane depth disparity between perturbed and control groups
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import rapid


def main() -> None:
    ap = argparse.ArgumentParser(description="Run RAPID unequal-depth / cross-lane DE benchmark")
    ap.add_argument("--molecule-h5", required=True, help="Path to 10x molecule_info.h5")
    ap.add_argument("--p-shallow", type=float, default=0.10, help="Read fraction in shallow group/lane")
    ap.add_argument("--p-deep", type=float, default=0.25, help="Read fraction in deeper group/lane")
    ap.add_argument("--n-hvg", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    mol_full = rapid.read_10x_molecule_h5(args.molecule_h5)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(mol_full.n_cells)
    half = mol_full.n_cells // 2
    lanes = np.full(mol_full.n_cells, "deep", dtype=object)
    lanes[perm[:half]] = "shallow"

    p_cell = np.where(lanes == "shallow", args.p_shallow, args.p_deep)
    k_sub_all = rng.binomial(mol_full.mol_reads, p_cell[mol_full.mol_cell]).astype(np.int32)
    keep_all = k_sub_all > 0
    mol_uneven_all = rapid.MoleculeTable(
        mol_cell=mol_full.mol_cell[keep_all],
        mol_gene=mol_full.mol_gene[keep_all],
        mol_reads=k_sub_all[keep_all],
        n_cells=mol_full.n_cells,
        n_genes=mol_full.n_genes,
        barcodes=mol_full.barcodes,
        gene_ids=mol_full.gene_ids,
        gene_names=mol_full.gene_names,
    )
    # Select top genes strictly from observed uneven-depth counts (zero full-depth leakage)
    gene_sums = np.asarray(mol_uneven_all.to_csr().sum(axis=0)).ravel()
    top_g = np.sort(np.argsort(-gene_sums)[: min(args.n_hvg, mol_full.n_genes)])
    mol = mol_uneven_all.subset(gene_indices=top_g)
    mol_uneven = mol
    y_uneven = mol_uneven.to_csr()

    model = rapid.RAPIDModel(max_epochs=args.epochs, seed=args.seed)
    model.fit(
        counts=y_uneven,
        molecules=mol_uneven,
        lane_labels=lanes,
        lane_relative_depths={"shallow": args.p_shallow, "deep": args.p_deep},
    )
    res = model.streaming_de(
        labels=lanes,
        counts=y_uneven,
        group1="shallow",
        reference="deep",
        n_samples=10,
        lane_labels=lanes,
        seed=args.seed,
    )
    summary = dict(
        n_cells=int(mol.n_cells),
        n_genes=int(mol.n_genes),
        p_shallow=args.p_shallow,
        p_deep=args.p_deep,
        lane_p_hat=model.lane_p_hat_,
        rapid_null_fp_q05=int((res["qval"] < 0.05).sum()),
        raw_welch_null_fp_q05=int((res["raw_qval"] < 0.05).sum()),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
