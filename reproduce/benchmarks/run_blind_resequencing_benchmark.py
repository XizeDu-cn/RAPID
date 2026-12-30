#!/usr/bin/env python3
"""Blind standalone multi-round physical resequencing benchmark driver (Figs. 1e, 3f, EDFig. 3a).

Evaluates low-depth initial sequencing run A without access to deeper run B read totals:
  1. Read-aware RAPID in standalone capture mode (`r_g = D_g(1)` & self-consistent `R_lib`)
  2. Count-only RAPID with exact ZTNB saturation inversion `S^prof(p_hat) = S_obs`
  3. Count-only RAPID with UMI-ratio anchoring `R^prof(p_hat) = u_obs / u_ref`
"""
from __future__ import annotations

import argparse
import json

import anndata as ad
import numpy as np

import rapid


def _oracle_recall_at_fdr(pval: np.ndarray, truth: np.ndarray, fdr_target: float = 0.05) -> float | None:
    n_true = int(truth.sum())
    if n_true == 0:
        return None
    order = np.argsort(pval, kind="stable")
    tp_cum = np.cumsum(truth[order].astype(np.int64))
    k_vec = np.arange(1, len(order) + 1, dtype=np.float64)
    fdp_vec = (k_vec - tp_cum) / k_vec
    ok = np.flatnonzero(fdp_vec <= fdr_target)
    return float(tp_cum[ok[-1]] / n_true) if len(ok) > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind unknown-p multi-round resequencing evaluator")
    ap.add_argument("--run-a-h5ad", required=True, help="Low-depth run A AnnData (.h5ad)")
    ap.add_argument("--run-a-molecules", required=True, help="Low-depth run A MoleculeTable (.npz)")
    ap.add_argument("--run-b-h5ad", required=True, help="Independent deep run B AnnData (.h5ad) for evaluation only")
    ap.add_argument("--groupby", default="cell_type", help="Cell-type column in obs")
    ap.add_argument("--dictionary", default="human_pbmc", help="Reference dictionary for RAPID-Dict")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    ad_a = ad.read_h5ad(args.run_a_h5ad)
    ad_b_raw = ad.read_h5ad(args.run_b_h5ad)
    ad_b = ad_b_raw[ad_a.obs_names, ad_a.var_names].copy()
    mol_a = rapid.MoleculeTable.load_npz(args.run_a_molecules).align_to_anndata(ad_a)

    # 1. Blind Read-Aware RAPID (p=None -> r_g^cap)
    ad_rapid = ad_a.copy()
    rapid.fit_transform(ad_rapid, molecules=mol_a, relative_depth=None, max_epochs=args.epochs)

    # 2. Blind RAPID-Dict (exact S^dict(p_hat) = S_A inversion)
    ad_dict_s = ad_a.copy()
    rapid.fit_transform(
        ad_dict_s,
        dictionary=args.dictionary,
        sequencing_saturation=mol_a.sequencing_saturation,
        max_epochs=args.epochs,
    )

    # 3. Blind RAPID-Dict (pure count-only UMI-ratio anchoring)
    ad_dict_u = ad_a.copy()
    rapid.fit_transform(ad_dict_u, dictionary=args.dictionary, max_epochs=args.epochs)

    # Evaluate against independent deep run B markers (aligned on obs_names & var_names)
    xb = ad_b.X.toarray() if hasattr(ad_b.X, "toarray") else np.asarray(ad_b.X)
    labels = ad_a.obs[args.groupby].astype(str).to_numpy()
    gene_list = list(ad_a.var_names)
    results = {}
    for label_name, obj in [
        ("RAPID_blind_capture", ad_rapid),
        ("RAPID_Dict_S_to_R", ad_dict_s),
        ("RAPID_Dict_UMI_ratio", ad_dict_u),
    ]:
        recs_q05: list[float] = []
        recs_fdr05: list[float] = []
        fdrs: list[float] = []
        for grp in sorted(np.unique(labels)):
            idx1 = np.flatnonzero(labels == grp)
            idx2 = np.flatnonzero(labels != grp)
            if len(idx1) < 10 or len(idx2) < 10:
                continue
            ref = rapid.de_from_draws(xb[None, :, :], idx1, idx2, gene_names=gene_list)
            truth = ref.set_index("gene").loc[gene_list, "qval"].to_numpy() < 0.05
            de_m = rapid.tl.de(obj, groupby=args.groupby, group1=grp, reference="rest")
            de_ord = de_m.set_index("gene").loc[gene_list]
            q_m = de_ord["qval"].to_numpy()
            p_m = de_ord["pval"].to_numpy()
            called = q_m < 0.05
            if truth.sum() > 0:
                recs_q05.append(float((called & truth).sum() / truth.sum()))
                orc = _oracle_recall_at_fdr(p_m, truth, 0.05)
                if orc is not None:
                    recs_fdr05.append(orc)
            fdrs.append(float((called & (~truth)).sum() / max(int(called.sum()), 1)))
        results[label_name] = dict(
            info=obj.uns["rapid_info"],
            n_groups_with_ref_de=len(recs_q05),
            mean_recall_q05=float(np.mean(recs_q05)) if recs_q05 else None,
            mean_recall_5pct_fdr=float(np.mean(recs_fdr05)) if recs_fdr05 else None,
            mean_empirical_fdr_q05=float(np.mean(fdrs)) if fdrs else None,
        )

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
