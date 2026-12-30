"""Calibrated multiple-imputation differential expression via Rubin's rules and Barnard-Rubin df.

Implements Equation (7) for single-cell and donor-level pseudobulk differential expression:
  - Single-cell two-sample and one-vs-rest Welch testing across M = 10 posterior count draws
  - Single-cell Wilcoxon rank-sum z-statistic multiple-imputation testing
  - Donor-level pseudobulk multiple-imputation testing (aggregating each posterior count draw
    per biological replicate prior to donor-level Welch or paired t-testing + Barnard-Rubin df)
  - Optional pairing of calibrated RAPID q-values with unshrunk raw-count log2 fold changes
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.stats import false_discovery_control


def log1p_cp10k(counts: np.ndarray | sp.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """Normalize count matrix (N, G) to CP10k and log1p(CP10k)."""
    arr = counts.toarray().astype(np.float64) if sp.issparse(counts) else np.asarray(counts, dtype=np.float64)
    lib = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    cp10k = 1e4 * arr / lib
    return np.log1p(cp10k), cp10k


def welch_two_group_stats(X: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Welch t-test statistics (Q = mean_a - mean_b, U = s_a^2/n_a + s_b^2/n_b, df)."""
    n1, n2 = len(idx_a), len(idx_b)
    if n1 < 2 or n2 < 2:
        raise ValueError(f"Each comparison group requires >= 2 statistical units, got n1={n1}, n2={n2}.")
    v1 = X[idx_a].var(axis=0, ddof=1) / n1
    v2 = X[idx_b].var(axis=0, ddof=1) / n2
    Q = X[idx_a].mean(axis=0) - X[idx_b].mean(axis=0)
    U = v1 + v2
    den = (v1 ** 2) / (n1 - 1) + (v2 ** 2) / (n2 - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        df = np.where(den > 0, (U ** 2) / np.where(den > 0, den, 1.0), float(n1 + n2 - 2))
    return Q, U, df


def paired_two_group_stats(X_a: np.ndarray, X_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized paired t-test statistics across D matched donors (X_a, X_b each shape [D, G])."""
    if X_a.shape != X_b.shape or len(X_a) < 2:
        raise ValueError("Paired donor testing requires matched arrays with >= 2 donors.")
    D = len(X_a)
    diff = X_a - X_b
    Q = diff.mean(axis=0)
    U = diff.var(axis=0, ddof=1) / D
    df = np.full(X_a.shape[1], float(D - 1), dtype=np.float64)
    return Q, U, df


def wilcoxon_z_stats(X: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mann-Whitney / Wilcoxon rank-sum effect size and Sen-DeLong-Brunner-Munzel variance.

    Computes the sample-size-invariant Mann-Whitney stochastic superiority estimand
    ``Q_g = P_hat(X_a > X_b) + 0.5 * P_hat(X_a == X_b) - 0.5`` via exact tie-aware midrank
    placement values (Sen 1960; DeLong et al. 1988; Brunner & Munzel 2000), together with its
    within-draw sampling variance ``U_g = s_10^2 / n_1 + s_01^2 / n_2`` and Satterthwaite df,
    ensuring asymptotic validity when combined across draws via Rubin's rules (Equation 7).
    """
    n1, n2 = len(idx_a), len(idx_b)
    if n1 < 2 or n2 < 2:
        raise ValueError(f"Each comparison group requires >= 2 statistical units, got n1={n1}, n2={n2}.")
    N = n1 + n2
    xa = X[idx_a]
    xb = X[idx_b]
    sub = np.vstack([xa, xb])
    try:
        r_all = stats.rankdata(sub, method="average", axis=0)
        r_a = stats.rankdata(xa, method="average", axis=0)
        r_b = stats.rankdata(xb, method="average", axis=0)
    except TypeError:
        G = sub.shape[1]
        r_all = np.column_stack([stats.rankdata(sub[:, g], method="average") for g in range(G)])
        r_a = np.column_stack([stats.rankdata(xa[:, g], method="average") for g in range(G)])
        r_b = np.column_stack([stats.rankdata(xb[:, g], method="average") for g in range(G)])

    # Exact placement values under arbitrary ties:
    # V10_i = (1/n2) sum_j [I(xa_i > xb_j) + 0.5 I(xa_i == xb_j)] = (R_all_i - R_a_i) / n2
    # V01_j = (1/n1) sum_i [I(xa_i > xb_j) + 0.5 I(xa_i == xb_j)] = 1 - (R_all_{n1+j} - R_b_j) / n1
    v10 = (r_all[:n1] - r_a) / float(n2)
    v01 = 1.0 - (r_all[n1:] - r_b) / float(n1)

    Q = v10.mean(axis=0) - 0.5
    s1 = v10.var(axis=0, ddof=1) / float(n1)
    s2 = v01.var(axis=0, ddof=1) / float(n2)
    U = s1 + s2

    # Null tie-corrected variance floor solely for complete separation (|Q| == 0.5, U == 0) in small samples
    sep_mask = (U < 1e-15) & (np.abs(Q) > 1e-15)
    if np.any(sep_mask):
        for g in np.flatnonzero(sep_mask):
            _, tie_counts = np.unique(sub[:, g], return_counts=True)
            tie_term = float(np.sum(tie_counts.astype(np.float64) ** 3 - tie_counts.astype(np.float64)))
            var_u_null = (n1 * n2 / 12.0) * ((N + 1.0) - tie_term / max(N * (N - 1.0), 1.0))
            U[g] = max(var_u_null / float((n1 * n2) ** 2), 1e-12)

    den = (s1 ** 2) / max(n1 - 1, 1) + (s2 ** 2) / max(n2 - 1, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        df = np.where(den > 0, np.maximum((U ** 2) / np.where(den > 0, den, 1.0), 2.0), float(max(N - 2, 2)))
    return Q, U, df


def barnard_rubin_combine(
    Qs: np.ndarray,
    Us: np.ndarray,
    dfs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine M multiple-imputation statistics via Rubin's rules and Barnard-Rubin (1999) df (Eq. 7).

    Returns ``(pvals, Q_bar, T_total, nu_df)``.
    """
    M = Qs.shape[0]
    Qbar = Qs.mean(axis=0)
    if M == 1:
        T = Us[0]
        nu = dfs[0]
    else:
        Ubar = Us.mean(axis=0)
        B = Qs.var(axis=0, ddof=1)
        T = Ubar + (1.0 + 1.0 / M) * B
        nu_com = dfs.mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            lam = np.where(T > 0, (1.0 + 1.0 / M) * B / np.where(T > 0, T, 1.0), 0.0)
            nu_old = np.where(lam > 1e-12, (M - 1.0) / np.where(lam > 1e-12, lam, 1.0) ** 2, np.inf)
            nu_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * np.maximum(1.0 - lam, 1e-12)
            nu = np.where(np.isinf(nu_old), nu_obs, 1.0 / (1.0 / nu_old + 1.0 / np.maximum(nu_obs, 1e-12)))

    with np.errstate(invalid="ignore", divide="ignore"):
        t_stat = Qbar / np.sqrt(np.maximum(T, 1e-12))
    pvals = np.where(T <= 1e-18, 1.0, 2.0 * stats.t.sf(np.abs(t_stat), np.maximum(nu, 1e-6)))
    return pvals, Qbar, T, nu


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate adjustment."""
    clean = np.clip(np.where(np.isfinite(pvals), pvals, 1.0), 1e-300, 1.0)
    return false_discovery_control(clean, method="bh")


def de_from_draws(
    draws: np.ndarray,
    idx_group1: Sequence[int] | np.ndarray,
    idx_group2: Sequence[int] | np.ndarray,
    gene_names: Sequence[str] | None = None,
    method: str = "welch",
    raw_counts: np.ndarray | sp.spmatrix | None = None,
    pseudocount_lfc: float = 0.1,
) -> pd.DataFrame:
    """Run calibrated M-draw differential expression between ``idx_group1`` and ``idx_group2``.

    Parameters
    ----------
    draws : np.ndarray, shape (M, N, G)
        Posterior integer count draws from ``RAPIDModel.sample_posterior``.
    idx_group1, idx_group2 : array-like of int
        Row indices of target group (group 1) and reference group (group 2).
    gene_names : sequence of str, optional
        Gene identifiers/symbols of length ``G``.
    method : {'welch', 'wilcoxon'}, default='welch'
        Within-draw statistical test combined via Rubin's rules (Equation 7).
    raw_counts : array-like or sparse matrix, optional
        If provided, also reports unshrunk raw-count ``raw_log2FC`` and raw Welch ``raw_qval``
        alongside calibrated RAPID ``qval``, plus ``rescued_by_rapid`` marker flags.
    """
    if draws.ndim != 3:
        raise ValueError(f"draws must have shape (M, N, G), got {draws.shape}")
    M, _, G = draws.shape
    a = np.asarray(idx_group1, dtype=np.int64)
    b = np.asarray(idx_group2, dtype=np.int64)
    names = [str(g) for g in gene_names] if gene_names is not None else [f"Gene_{j}" for j in range(G)]

    Qs, Us, dfs, lfcs = [], [], [], []
    for m in range(M):
        z_log, z_cp = log1p_cp10k(draws[m])
        if method == "welch":
            q_m, u_m, df_m = welch_two_group_stats(z_log, a, b)
        elif method == "wilcoxon":
            q_m, u_m, df_m = wilcoxon_z_stats(z_log, a, b)
        else:
            raise ValueError(f"Unsupported method {method!r}; choose 'welch' or 'wilcoxon'.")
        Qs.append(q_m)
        Us.append(u_m)
        dfs.append(df_m)
        lfcs.append(np.log2((z_cp[a].mean(axis=0) + pseudocount_lfc) / (z_cp[b].mean(axis=0) + pseudocount_lfc)))

    pvals, Qbar, T_tot, nu_df = barnard_rubin_combine(np.stack(Qs), np.stack(Us), np.stack(dfs))
    qvals = bh_adjust(pvals)
    lfc_mean = np.mean(lfcs, axis=0)
    between_var = np.var(Qs, axis=0, ddof=1) if M > 1 else np.zeros(G)
    fmi = np.where(T_tot > 0, (1.0 + 1.0 / max(M, 1)) * between_var / np.maximum(T_tot, 1e-12), 0.0)

    df_out = pd.DataFrame(
        {
            "gene": names,
            "log2FC": lfc_mean,
            "stat": Qbar / np.sqrt(np.maximum(T_tot, 1e-18)),
            "pval": pvals,
            "qval": qvals,
            "df_barnard_rubin": nu_df,
            "fraction_missing_info": np.clip(fmi, 0.0, 1.0),
        }
    )

    if raw_counts is not None:
        raw_log, raw_cp = log1p_cp10k(raw_counts)
        rq, ru, rdf = welch_two_group_stats(raw_log, a, b)
        rp, _, _, _ = barnard_rubin_combine(rq[None, :], ru[None, :], rdf[None, :])
        rqval = bh_adjust(rp)
        raw_lfc = np.log2((raw_cp[a].mean(axis=0) + pseudocount_lfc) / (raw_cp[b].mean(axis=0) + pseudocount_lfc))
        df_out["raw_log2FC"] = raw_lfc
        df_out["raw_qval"] = rqval
        df_out["rescued_by_rapid"] = (df_out["qval"] < 0.05) & (df_out["raw_qval"] >= 0.05)

    return df_out.sort_values(["qval", "pval"], ascending=[True, True]).reset_index(drop=True)


def de(
    adata,
    groupby: str,
    group1: str | None = None,
    reference: str = "rest",
    method: str = "welch",
    draws_key: str = "rapid_draws",
    include_raw_comparison: bool = True,
) -> pd.DataFrame:
    """Scanpy / AnnData differential expression wrapper using RAPID multiple imputation.

    If ``group1`` is specified, tests ``group1`` vs ``reference`` (or all other cells when
    ``reference='rest'``). If ``group1`` is ``None``, runs one-vs-rest testing across every
    group in ``adata.obs[groupby]`` and returns a tidy concatenated DataFrame with ``group``.
    """
    if draws_key not in adata.uns:
        raise KeyError(f"{draws_key!r} not found in adata.uns. Run `rapid.fit_transform(adata, ...)` first.")
    draws = np.asarray(adata.uns[draws_key])
    labels = adata.obs[groupby].astype(str).to_numpy()
    raw_X = adata.X if include_raw_comparison else None

    if group1 is not None:
        idx1 = np.flatnonzero(labels == str(group1))
        idx2 = np.flatnonzero(labels != str(group1)) if reference == "rest" else np.flatnonzero(labels == str(reference))
        res = de_from_draws(draws, idx1, idx2, gene_names=list(adata.var_names), method=method, raw_counts=raw_X)
        res.insert(0, "group", str(group1))
        return res

    tables = []
    for grp in sorted(np.unique(labels)):
        idx1 = np.flatnonzero(labels == grp)
        idx2 = np.flatnonzero(labels != grp)
        if len(idx1) < 2 or len(idx2) < 2:
            continue
        sub = de_from_draws(draws, idx1, idx2, gene_names=list(adata.var_names), method=method, raw_counts=raw_X)
        sub.insert(0, "group", str(grp))
        tables.append(sub)
    if not tables:
        raise ValueError(f"No valid groups with >= 2 cells found in adata.obs[{groupby!r}].")
    out = pd.concat(tables, ignore_index=True)
    adata.uns["rapid_de"] = out
    return out


rank_genes_groups = de


class ChanGolubWelchAccumulator:
    """Streaming Chan-Golub-LeVeque sufficient-statistic accumulator for M-draw Rubin Welch DE.

    Accumulates per-group cell count ``n_k``, log1p-CP10k draw mean ``mu_k`` (shape ``[M, G]``),
    centered sum of squares ``m2_k`` (shape ``[M, G]``), CP10k mean ``cp_k`` (shape ``[M, G]``),
    and optional raw-count statistics in cell mini-batches of size ``B << N``, avoiding storage
    of three-dimensional ``(M, N, G)`` posterior draw tensors on 100,000-cell cohorts
    (Chan, Golub & LeVeque, Am. Stat. 1983; Methods, Equation 7).
    """

    def __init__(self, n_draws: int, n_genes: int, track_raw: bool = True) -> None:
        self.M = int(n_draws)
        self.G = int(n_genes)
        self.track_raw = bool(track_raw)
        self.n: dict[str, int] = {}
        self.mu: dict[str, np.ndarray] = {}
        self.m2: dict[str, np.ndarray] = {}
        self.cp_sum: dict[str, np.ndarray] = {}
        self.raw_mu: dict[str, np.ndarray] = {}
        self.raw_m2: dict[str, np.ndarray] = {}
        self.raw_cp_sum: dict[str, np.ndarray] = {}

    @staticmethod
    def _merge_pair(
        n_a: int, mu_a: np.ndarray, m2_a: np.ndarray,
        n_b: int, mu_b: np.ndarray, m2_b: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        if n_a == 0:
            return n_b, mu_b.copy(), m2_b.copy()
        if n_b == 0:
            return n_a, mu_a.copy(), m2_a.copy()
        n_tot = n_a + n_b
        delta = mu_b - mu_a
        mu_tot = mu_a + delta * (float(n_b) / float(n_tot))
        m2_tot = m2_a + m2_b + (delta * delta) * (float(n_a) * float(n_b) / float(n_tot))
        return n_tot, mu_tot, m2_tot

    def update(
        self,
        batch_draws: np.ndarray,
        batch_labels: Sequence[str] | np.ndarray,
        batch_raw: np.ndarray | sp.spmatrix | None = None,
    ) -> None:
        """Ingest one cell mini-batch of posterior integer draws ``(M, B, G)``."""
        if batch_draws.ndim != 3 or batch_draws.shape[0] != self.M or batch_draws.shape[2] != self.G:
            raise ValueError(f"Expected batch_draws of shape ({self.M}, B, {self.G}), got {batch_draws.shape}")
        B = batch_draws.shape[1]
        if B == 0:
            return
        lbl = np.asarray(batch_labels).astype(str)
        arr = batch_draws.astype(np.float64, copy=False)
        libs = np.maximum(arr.sum(axis=2, keepdims=True), 1.0)
        cp = 1e4 * arr / libs
        z = np.log1p(cp)

        raw_z, raw_cp = (None, None)
        if self.track_raw and batch_raw is not None:
            raw_z, raw_cp = log1p_cp10k(batch_raw)

        for grp in np.unique(lbl):
            idx = np.flatnonzero(lbl == grp)
            nb = len(idx)
            zb = z[:, idx, :]
            mu_b = zb.mean(axis=1)
            m2_b = ((zb - mu_b[:, None, :]) ** 2).sum(axis=1)
            cp_b = cp[:, idx, :].sum(axis=1)

            if grp not in self.n:
                self.n[grp] = nb
                self.mu[grp] = mu_b
                self.m2[grp] = m2_b
                self.cp_sum[grp] = cp_b
            else:
                n_new, mu_new, m2_new = self._merge_pair(
                    self.n[grp], self.mu[grp], self.m2[grp], nb, mu_b, m2_b
                )
                self.n[grp] = n_new
                self.mu[grp] = mu_new
                self.m2[grp] = m2_new
                self.cp_sum[grp] = self.cp_sum[grp] + cp_b

            if raw_z is not None and raw_cp is not None:
                rzb = raw_z[idx, :]
                rmu_b = rzb.mean(axis=0)
                rm2_b = ((rzb - rmu_b[None, :]) ** 2).sum(axis=0)
                rcp_b = raw_cp[idx, :].sum(axis=0)
                if grp not in self.raw_mu:
                    self.raw_mu[grp] = rmu_b
                    self.raw_m2[grp] = rm2_b
                    self.raw_cp_sum[grp] = rcp_b
                else:
                    _, rmu_new, rm2_new = self._merge_pair(
                        self.n[grp] - nb, self.raw_mu[grp], self.raw_m2[grp], nb, rmu_b, rm2_b
                    )
                    self.raw_mu[grp] = rmu_new
                    self.raw_m2[grp] = rm2_new
                    self.raw_cp_sum[grp] = self.raw_cp_sum[grp] + rcp_b

    def _combine_groups(self, groups: Sequence[str]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        n_acc = 0
        mu_acc = np.zeros((self.M, self.G), dtype=np.float64)
        m2_acc = np.zeros((self.M, self.G), dtype=np.float64)
        cp_acc = np.zeros((self.M, self.G), dtype=np.float64)
        for g in groups:
            n_acc, mu_acc, m2_acc = self._merge_pair(n_acc, mu_acc, m2_acc, self.n[g], self.mu[g], self.m2[g])
            cp_acc = cp_acc + self.cp_sum[g]
        return n_acc, mu_acc, m2_acc, cp_acc

    def _combine_raw_groups(self, groups: Sequence[str]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        n_acc = 0
        mu_acc = np.zeros(self.G, dtype=np.float64)
        m2_acc = np.zeros(self.G, dtype=np.float64)
        cp_acc = np.zeros(self.G, dtype=np.float64)
        for g in groups:
            n_acc, mu_acc, m2_acc = self._merge_pair(
                n_acc, mu_acc, m2_acc, self.n[g], self.raw_mu[g], self.raw_m2[g]
            )
            cp_acc = cp_acc + self.raw_cp_sum[g]
        return n_acc, mu_acc, m2_acc, cp_acc

    def finalize(
        self,
        gene_names: Sequence[str] | None = None,
        group1: str | None = None,
        reference: str = "rest",
        pseudocount_lfc: float = 0.1,
    ) -> pd.DataFrame:
        """Compute Barnard-Rubin pooled Welch DE table from accumulated sufficient statistics."""
        names = [str(g) for g in gene_names] if gene_names is not None else [f"Gene_{j}" for j in range(self.G)]
        all_grps = sorted(self.n.keys())
        targets = [str(group1)] if group1 is not None else all_grps
        tables = []

        for tgt in targets:
            if tgt not in self.n:
                raise KeyError(f"Target group {tgt!r} not found in accumulated groups {all_grps}.")
            ref_grps = [g for g in all_grps if g != tgt] if reference == "rest" else [str(reference)]
            n1 = self.n[tgt]
            mu1, m2_1, cp1 = self.mu[tgt], self.m2[tgt], self.cp_sum[tgt] / max(n1, 1)
            n2, mu2, m2_2, cp2_sum = self._combine_groups(ref_grps)
            if n1 < 2 or n2 < 2:
                if group1 is not None:
                    raise ValueError(f"Each comparison group requires >= 2 cells, got n1={n1}, n2={n2}.")
                continue
            cp2 = cp2_sum / float(n2)

            v1 = (m2_1 / float(n1 - 1)) / float(n1)
            v2 = (m2_2 / float(n2 - 1)) / float(n2)
            Qs = mu1 - mu2
            Us = v1 + v2
            den = (v1 ** 2) / float(n1 - 1) + (v2 ** 2) / float(n2 - 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                dfs = np.where(den > 0, (Us ** 2) / np.where(den > 0, den, 1.0), float(n1 + n2 - 2))

            pvals, Qbar, T_tot, nu_df = barnard_rubin_combine(Qs, Us, dfs)
            qvals = bh_adjust(pvals)
            lfc_mean = np.log2((cp1 + pseudocount_lfc) / (cp2 + pseudocount_lfc)).mean(axis=0)
            between_var = np.var(Qs, axis=0, ddof=1) if self.M > 1 else np.zeros(self.G)
            fmi = np.where(T_tot > 0, (1.0 + 1.0 / max(self.M, 1)) * between_var / np.maximum(T_tot, 1e-12), 0.0)

            sub = pd.DataFrame(
                {
                    "group": tgt,
                    "gene": names,
                    "log2FC": lfc_mean,
                    "stat": Qbar / np.sqrt(np.maximum(T_tot, 1e-12)),
                    "pval": pvals,
                    "qval": qvals,
                    "df_barnard_rubin": nu_df,
                    "fraction_missing_info": np.clip(fmi, 0.0, 1.0),
                }
            )

            if self.track_raw and tgt in self.raw_mu:
                rmu1, rm2_1, rcp1 = self.raw_mu[tgt], self.raw_m2[tgt], self.raw_cp_sum[tgt] / float(n1)
                _, rmu2, rm2_2, rcp2_sum = self._combine_raw_groups(ref_grps)
                rcp2 = rcp2_sum / float(n2)
                rv1 = (rm2_1 / float(n1 - 1)) / float(n1)
                rv2 = (rm2_2 / float(n2 - 1)) / float(n2)
                rq = rmu1 - rmu2
                ru = rv1 + rv2
                rden = (rv1 ** 2) / float(n1 - 1) + (rv2 ** 2) / float(n2 - 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rdf = np.where(rden > 0, (ru ** 2) / np.where(rden > 0, rden, 1.0), float(n1 + n2 - 2))
                rp, _, _, _ = barnard_rubin_combine(rq[None, :], ru[None, :], rdf[None, :])
                sub["raw_log2FC"] = np.log2((rcp1 + pseudocount_lfc) / (rcp2 + pseudocount_lfc))
                sub["raw_qval"] = bh_adjust(rp)
                sub["rescued_by_rapid"] = (sub["qval"] < 0.05) & (sub["raw_qval"] >= 0.05)

            tables.append(sub.sort_values(["qval", "pval"], ascending=[True, True]).reset_index(drop=True))

        if not tables:
            raise ValueError("No valid comparison groups with >= 2 cells.")
        return pd.concat(tables, ignore_index=True)


def pseudobulk_de(
    adata,
    donor_col: str,
    condition_col: str,
    case_label: str,
    control_label: str,
    celltype_col: str | None = None,
    celltype: str | None = None,
    paired: bool = False,
    draws_key: str = "rapid_draws",
) -> pd.DataFrame:
    """Donor-level pseudobulk multiple-imputation DE (Methods L168-L171).

    Aggregates each of RAPID's ``M`` posterior integer count draws within each donor
    (optionally restricted to ``celltype``) before donor-level log1p-CP10k Welch or paired
    t-testing and Barnard-Rubin degrees-of-freedom combination, preventing single-cell
    pseudoreplication while propagating low-depth recovery uncertainty.
    """
    if draws_key not in adata.uns:
        raise KeyError(f"{draws_key!r} not found in adata.uns. Run `rapid.fit_transform(adata, ...)` first.")
    draws = np.asarray(adata.uns[draws_key])  # (M, N, G)
    obs = adata.obs.copy()
    mask = np.ones(len(obs), dtype=bool)
    if celltype_col is not None and celltype is not None:
        mask &= obs[celltype_col].astype(str).to_numpy() == str(celltype)

    sub_obs = obs.loc[mask]
    cell_idx = np.flatnonzero(mask)
    donors = sub_obs[donor_col].astype(str).to_numpy()
    conds = sub_obs[condition_col].astype(str).to_numpy()

    if paired:
        case_donors = sorted(set(donors[conds == str(case_label)]) & set(donors[conds == str(control_label)]))
        if len(case_donors) < 2:
            raise ValueError("Paired pseudobulk DE requires >= 2 donors present in both conditions.")
        M, _, G = draws.shape
        Qs, Us, dfs, lfcs = [], [], [], []
        for m in range(M):
            dm = draws[m, cell_idx, :]
            pb_case = np.vstack([dm[(donors == d) & (conds == str(case_label))].sum(axis=0) for d in case_donors])
            pb_ctrl = np.vstack([dm[(donors == d) & (conds == str(control_label))].sum(axis=0) for d in case_donors])
            z_case, cp_case = log1p_cp10k(pb_case)
            z_ctrl, cp_ctrl = log1p_cp10k(pb_ctrl)
            qm, um, dfm = paired_two_group_stats(z_case, z_ctrl)
            Qs.append(qm)
            Us.append(um)
            dfs.append(dfm)
            lfcs.append(np.log2((cp_case.mean(axis=0) + 0.1) / (cp_ctrl.mean(axis=0) + 0.1)))
        pvals, Qbar, T_tot, nu_df = barnard_rubin_combine(np.stack(Qs), np.stack(Us), np.stack(dfs))
        return pd.DataFrame(
            {
                "gene": list(adata.var_names),
                "log2FC": np.mean(lfcs, axis=0),
                "stat": Qbar / np.sqrt(np.maximum(T_tot, 1e-18)),
                "pval": pvals,
                "qval": bh_adjust(pvals),
                "df_barnard_rubin": nu_df,
                "n_donors_paired": len(case_donors),
            }
        ).sort_values(["qval", "pval"]).reset_index(drop=True)

    # Unpaired case-control cohort (e.g. 6 PD patients vs 6 controls)
    case_d = sorted(set(donors[conds == str(case_label)]))
    ctrl_d = sorted(set(donors[conds == str(control_label)]))
    if len(case_d) < 2 or len(ctrl_d) < 2:
        raise ValueError(f"Unpaired pseudobulk DE requires >= 2 donors per group (got {len(case_d)} vs {len(ctrl_d)}).")
    all_groups = [(d, str(case_label)) for d in case_d] + [(d, str(control_label)) for d in ctrl_d]
    M, _, G = draws.shape
    pb_draws = np.zeros((M, len(all_groups), G), dtype=np.float64)
    for m in range(M):
        dm = draws[m, cell_idx, :]
        for k, (d, c) in enumerate(all_groups):
            pb_draws[m, k] = dm[(donors == d) & (conds == c)].sum(axis=0)
    idx_case = np.arange(len(case_d))
    idx_ctrl = np.arange(len(case_d), len(all_groups))
    return de_from_draws(pb_draws, idx_case, idx_ctrl, gene_names=list(adata.var_names), method="welch")
