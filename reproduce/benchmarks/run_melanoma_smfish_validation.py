#!/usr/bin/env python3
"""WM989 Melanoma Drop-seq vs Paired smRNA FISH Validation Driver (Fig. 2b,c, EDFig. 3b).

Follows SAVER's exact filtering protocol (Huang et al., Nat. Methods 2018; Torre et al.,
Cell Syst. 2018, GSE99330), running count-only RAPID with the independent human
Drop-seq amplification profile (`dropseq_human`) and evaluating continuous latent
Gamma expression rate draws (`sample_latent_rates`, Equation 3) against smRNA FISH on:
  1. Gene-level Gini coefficients across 15 GAPDH-normalized target genes
  2. Kolmogorov-Smirnov (KS) distribution distances (Poisson FISH-scale draws)
  3. Pairwise Pearson correlations across co-imaged gene pairs
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

import rapid


def gini_1d(x: np.ndarray) -> float:
    x = np.sort(np.maximum(np.asarray(x, dtype=np.float64), 0.0))
    n = len(x)
    s = x.sum()
    if n == 0 or s <= 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * s)) - (n + 1.0) / n)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate RAPID-Dict Gamma rate draws against smRNA FISH")
    ap.add_argument("--dropseq-dge", required=True, help="GSE99330 Drop-seq count matrix (genes x cells TSV/TXT.GZ)")
    ap.add_argument("--fish-table", required=True, help="fishSubset.txt from SAVER benchmark")
    ap.add_argument(
        "--relative-depth",
        type=float,
        default=None,
        help="Optional explicit relative depth p; default None solves p_hat via Drop-seq UMI-ratio anchoring",
    )
    ap.add_argument(
        "--max-genes",
        type=int,
        default=0,
        help="Maximum expressed genes to retain (default 0 = all expressed genes with mean > 0.01, 12,241 on GSE99330)",
    )
    ap.add_argument("--n-rate-draws", type=int, default=20, help="Posterior Gamma rate draws for co-imaged correlations")
    ap.add_argument("--calibrated", action="store_true", help="Apply finite-count 60-stratum discrete tau_s to Gamma draws")
    ap.add_argument("--min-coimaged-cells", type=int, default=50, help="Minimum jointly imaged smRNA FISH cells per pair")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    dge = pd.read_csv(args.dropseq_dge, sep=None, engine="python", index_col=0)
    fish = pd.read_csv(args.fish_table, sep=None, engine="python", index_col=0)

    # SAVER filtering (Huang et al., Nat. Methods 2018): retain genes with mean expression > 0.01
    keep_genes = dge.mean(axis=1) > 0.01
    dge = dge.loc[keep_genes]
    shared_genes = [g for g in fish.columns if g in dge.index]

    if args.max_genes and args.max_genes > 0 and len(dge) > args.max_genes:
        gene_var = dge.var(axis=1).sort_values(ascending=False)
        eval_genes = list(dict.fromkeys(shared_genes + list(gene_var.index[: args.max_genes])))[: args.max_genes]
    else:
        eval_genes = list(dge.index)
    Y = dge.loc[eval_genes].to_numpy(dtype=np.int32).T  # (cells, genes)

    model = rapid.RAPIDModel(max_epochs=args.epochs)
    model.fit(counts=Y, gene_names=eval_genes, dictionary="dropseq_human", relative_depth=args.relative_depth)
    n_draws = max(int(args.n_rate_draws), 1)
    rate_draws = model.sample_latent_rates(
        counts=Y,
        n_samples=n_draws,
        calibrated=bool(args.calibrated),
        seed=2026,
    )  # (M, cells, genes)
    rates = rate_draws[0]

    # Normalize single-gene distributions by GAPDH within 10th-90th GAPDH percentile cells (Huang et al., 2018)
    gene_to_idx = {g: ix for ix, g in enumerate(eval_genes)}
    gapdh_idx = gene_to_idx["GAPDH"]
    fish_gapdh = fish["GAPDH"].to_numpy(dtype=np.float64)
    valid_fg = fish_gapdh[np.isfinite(fish_gapdh)]
    f_lo, f_hi = np.quantile(valid_fg, [0.10, 0.90])
    fish_keep = np.isfinite(fish_gapdh) & (fish_gapdh >= f_lo) & (fish_gapdh <= f_hi) & (fish_gapdh > 0)

    r_gapdh = rates[:, gapdh_idx]
    r_lo, r_hi = np.quantile(r_gapdh, [0.10, 0.90])
    r_keep = (r_gapdh >= r_lo) & (r_gapdh <= r_hi) & (r_gapdh > 0)

    ks_vals, gini_errs = [], []
    rng = np.random.default_rng(2026)
    for g in shared_genes:
        if g == "GAPDH":
            continue
        fv_ser = fish.loc[fish_keep, g].dropna()
        if len(fv_ser) == 0:
            continue
        fv = fv_ser.to_numpy(dtype=np.float64)
        fg_sub = fish.loc[fv_ser.index, "GAPDH"].to_numpy(dtype=np.float64)
        f_ratio = fv / fg_sub

        gi = gene_to_idx[g]
        r_ratio = rates[r_keep, gi] / r_gapdh[r_keep]
        scale = float(fv.mean() / max(rates[r_keep, gi].mean(), 1e-8))
        sim_fish = rng.poisson(rates[r_keep, gi] * scale) / np.maximum(
            rng.poisson(r_gapdh[r_keep] * float(fg_sub.mean() / max(r_gapdh[r_keep].mean(), 1e-8))), 1
        )
        ks_vals.append(float(stats.ks_2samp(sim_fish, f_ratio).statistic))
        gini_errs.append(abs(gini_1d(r_ratio) - gini_1d(f_ratio)))

    # Physically co-imaged pairwise Pearson correlations (48 pairs on GSE99330, direct per-cell expression)
    min_pair_n = min(int(args.min_coimaged_cells), max(len(fish) // 2, 3))
    fish_pair_r, rapid_pair_r, raw_pair_r = [], [], []
    for i1 in range(len(shared_genes)):
        for i2 in range(i1 + 1, len(shared_genes)):
            g1, g2 = shared_genes[i1], shared_genes[i2]
            f1 = fish[g1].to_numpy(dtype=np.float64)
            f2 = fish[g2].to_numpy(dtype=np.float64)
            m12 = np.isfinite(f1) & np.isfinite(f2)
            if int(m12.sum()) < min_pair_n:
                continue
            if np.std(f1[m12]) <= 0 or np.std(f2[m12]) <= 0:
                continue
            j1, j2 = gene_to_idx[g1], gene_to_idx[g2]
            fish_pair_r.append(float(np.corrcoef(f1[m12], f2[m12])[0, 1]))
            draw_cors = []
            for d_ix in range(n_draws):
                v1, v2 = rate_draws[d_ix, :, j1], rate_draws[d_ix, :, j2]
                draw_cors.append(float(np.corrcoef(v1, v2)[0, 1]) if (np.std(v1) > 0 and np.std(v2) > 0) else 0.0)
            rapid_pair_r.append(float(np.mean(draw_cors)))
            y1, y2 = Y[:, j1].astype(np.float64), Y[:, j2].astype(np.float64)
            raw_pair_r.append(float(np.corrcoef(y1, y2)[0, 1]) if (np.std(y1) > 0 and np.std(y2) > 0) else 0.0)

    co_pearson_r: float | None = None
    co_rmse: float | None = None
    raw_co_rmse: float | None = None
    if len(fish_pair_r) >= 2:
        f_arr = np.asarray(fish_pair_r, dtype=np.float64)
        p_arr = np.asarray(rapid_pair_r, dtype=np.float64)
        rw_arr = np.asarray(raw_pair_r, dtype=np.float64)
        if np.std(f_arr) > 0 and np.std(p_arr) > 0:
            co_pearson_r = float(np.corrcoef(f_arr, p_arr)[0, 1])
        co_rmse = float(np.sqrt(np.mean((p_arr - f_arr) ** 2)))
        raw_co_rmse = float(np.sqrt(np.mean((rw_arr - f_arr) ** 2)))

    out = dict(
        n_cells_dropseq=int(Y.shape[0]),
        n_expressed_genes_fitted=int(Y.shape[1]),
        p_hat=float(model.p_hat_),
        n_shared_fish_genes=len(shared_genes),
        n_coimaged_pairs=len(fish_pair_r),
        mean_ks_distance=float(np.mean(ks_vals)) if ks_vals else None,
        mean_gini_abs_error=float(np.mean(gini_errs)) if gini_errs else None,
        coimaged_pearson_r=co_pearson_r,
        coimaged_rmse=co_rmse,
        raw_coimaged_rmse=raw_co_rmse,
    )
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
