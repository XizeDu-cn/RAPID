"""Regularized zero-truncated negative binomial (ZTNB) gene-specific detection estimator.

Implements Equations (1)-(2) from Methods:
  - Empirical per-gene read-multiplicity distribution K_tilde_g and conditional secondary
    retention r_cond,g(q) = 1 - E[(1 - q)^K' | K' >= 1]
  - Natural cubic spline empirical Bayes ZTNB estimator for per-gene (m_g = p * mu_g, phi_g)
  - Target-depth detection curve r_g(p) for user-specified relative depth p = 1 / M_tg (Eq. 2)
  - Reference-free cDNA capture detection rate r_g^cap = 1 - (1 + m_g / phi_g)^(-phi_g) and
    self-consistent library recovery p_cap when p is unknown (M_tg -> infinity, Methods L113)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln

LOG_PHI_BOUNDS = (-8.0, 10.0)
LOG_M_BOUNDS = (-12.0, 12.0)
K_MAX_DEFAULT = 50


def log_p0(m: np.ndarray | float, phi: np.ndarray | float) -> np.ndarray | float:
    """Log zero-read probability log P(K = 0) = phi * (log(phi) - log(phi + m)) under NB(m, phi)."""
    return phi * (np.log(phi) - np.log(phi + m))


def _log_p0_retention(m: np.ndarray | float, phi: np.ndarray | float) -> np.ndarray:
    """Cancellation-safe log P(K = 0) when m / phi < 1e-8 (near-Poisson large-phi regime)."""
    m_arr = np.asarray(m, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    x = m_arr / np.maximum(phi_arr, 1e-30)
    return np.where(x < 1e-8, -phi_arr * np.log1p(x), log_p0(m_arr, phi_arr))


def retention_ztnb(mu: np.ndarray, phi: np.ndarray, p: float | np.ndarray) -> np.ndarray:
    """Closed-form gene-specific detection probability r_g(p) under ZTNB(mu, phi) (Equation 2).

    r_g(p) = [1 - (1 + p * mu_g / phi_g)^(-phi_g)] / [1 - (1 + mu_g / phi_g)^(-phi_g)].
    Supports scalar ``p`` -> shape (G,) or 1D array ``p`` -> shape (len(p), G).
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    denom = np.maximum(-np.expm1(_log_p0_retention(mu_arr, phi_arr)), 1e-15)
    if np.ndim(p) == 0:
        p_scalar = float(p)
        if p_scalar >= 1.0 - 1e-12:
            return np.ones_like(mu_arr, dtype=np.float64)
        num = -np.expm1(_log_p0_retention(p_scalar * mu_arr, phi_arr))
        return np.clip(num / denom, 1e-5, 0.99999)
    p_vec = np.asarray(p, dtype=np.float64)[:, None]
    num = -np.expm1(_log_p0_retention(p_vec * mu_arr[None, :], phi_arr[None, :]))
    return np.where(p_vec >= 1.0 - 1e-12, 1.0, np.clip(num / denom[None, :], 1e-5, 0.99999))


def ztnb_nll(m: float, phi: float, ks: np.ndarray, cnt: np.ndarray) -> float:
    """Negative log-likelihood of zero-truncated NB(m, phi) over multiplicity histogram (ks, cnt)."""
    ll = (
        gammaln(ks + phi)
        - gammaln(phi)
        - gammaln(ks + 1.0)
        + phi * (np.log(phi) - np.log(phi + m))
        + ks * (np.log(m) - np.log(phi + m))
    )
    log_1mp0 = np.log(np.maximum(-np.expm1(_log_p0_retention(m, phi)), 1e-300))
    return float(-(cnt * ll).sum() + cnt.sum() * log_1mp0)


def fit_ztnb(ks: np.ndarray, cnt: np.ndarray) -> tuple[float, float]:
    """Two-parameter ZTNB maximum likelihood on log-parameter scale. Returns (m, phi)."""
    mean_obs = float((ks * cnt).sum() / max(cnt.sum(), 1.0))
    init = np.array([np.log(max(mean_obs - 0.5, 0.05)), 0.0], dtype=np.float64)
    res = minimize(
        lambda x: ztnb_nll(float(np.exp(x[0])), float(np.exp(x[1])), ks, cnt),
        init,
        method="L-BFGS-B",
        bounds=[LOG_M_BOUNDS, LOG_PHI_BOUNDS],
    )
    return float(np.exp(res.x[0])), float(np.exp(res.x[1]))


def fit_ztnb_mean(ks: np.ndarray, cnt: np.ndarray, phi: float) -> float:
    """Profile ZTNB maximum likelihood for mean parameter ``m`` given fixed dispersion ``phi``."""
    res = minimize_scalar(
        lambda lm: ztnb_nll(float(np.exp(lm)), float(phi), ks, cnt),
        bounds=LOG_M_BOUNDS,
        method="bounded",
        options={"xatol": 1e-8},
    )
    return float(np.exp(res.x))


def _z2tnb_nll(m: float, phi: float, ks2: np.ndarray, c2: np.ndarray) -> float:
    """Negative log-likelihood of two-truncated NB (K' >= 2) immune to uncollapsed singleton chimeras."""
    lp0 = phi * (np.log(phi) - np.log(phi + m))
    lp1 = lp0 + np.log(phi) + np.log(m) - np.log(phi + m)
    p_ge2 = max(1.0 - float(np.exp(lp0)) - float(np.exp(lp1)), 1e-300)
    ll = (
        gammaln(ks2 + phi)
        - gammaln(phi)
        - gammaln(ks2 + 1.0)
        + lp0
        + ks2 * (np.log(m) - np.log(phi + m))
    )
    return float(-(c2 * ll).sum() + c2.sum() * np.log(p_ge2))


def _fit_z2tnb(ks: np.ndarray, cnt: np.ndarray) -> tuple[float, float, float]:
    """Two-truncated NB (K' >= 2) MLE for profile ZTNB+1 chimeric-singleton BIC guard."""
    m2 = ks >= 2
    ks2, c2 = ks[m2], cnt[m2]
    n2 = float(c2.sum())
    if n2 < 20 or len(ks2) < 2:
        return float("nan"), float("nan"), float("inf")
    mean2 = float((ks2 * c2).sum() / n2)
    if mean2 <= 2.02:
        return float("nan"), float("nan"), float("inf")
    res = minimize(
        lambda x: _z2tnb_nll(float(np.exp(x[0])), float(np.exp(x[1])), ks2, c2),
        np.array([np.log(max(mean2 - 1.0, 0.2)), 0.5], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-8.0, 12.0), (-2.0, 10.0)],
    )
    return float(np.exp(res.x[0])), float(np.exp(res.x[1])), float(res.fun)


def _fit_z2tnb_mean(ks: np.ndarray, cnt: np.ndarray, phi: float) -> float:
    m2 = ks >= 2
    ks2, c2 = ks[m2], cnt[m2]
    res = minimize_scalar(
        lambda lm: _z2tnb_nll(float(np.exp(lm)), float(phi), ks2, c2),
        bounds=(-8.0, 12.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    return float(np.exp(res.x))


def gene_hist(mol_gene: np.ndarray, mol_reads: np.ndarray, n_genes: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build exact unclipped read-multiplicity histograms (ks, counts) for each gene 0..n_genes-1."""
    if len(mol_gene) == 0:
        return [(np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)) for _ in range(n_genes)]
    k_max = int(np.max(mol_reads))
    stride = k_max + 1
    key = mol_gene.astype(np.int64) * stride + mol_reads.astype(np.int64)
    u, c = np.unique(key, return_counts=True)
    g_of = u // stride
    k_of = (u % stride).astype(np.float64)
    out: list[tuple[np.ndarray, np.ndarray]] = [(np.zeros(0), np.zeros(0))] * n_genes
    bounds = np.searchsorted(g_of, np.arange(n_genes + 1))
    for g in range(n_genes):
        a, b = bounds[g], bounds[g + 1]
        out[g] = (k_of[a:b], c[a:b].astype(np.float64))
    return out


def ns_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis (Hastie, Tibshirani & Friedman Eq. 5.4-5.5) with ascending knots."""
    K = len(knots)
    if K < 3:
        return np.column_stack([np.ones_like(x), x])

    def _d(k: int) -> np.ndarray:
        denom = max(float(knots[K - 1] - knots[k]), 1e-12)
        return (np.maximum(x - knots[k], 0.0) ** 3 - np.maximum(x - knots[K - 1], 0.0) ** 3) / denom

    cols = [np.ones_like(x), x] + [_d(k) - _d(K - 2) for k in range(K - 2)]
    return np.stack(cols, axis=1)


def fit_kdist(
    mol_gene: np.ndarray,
    mol_reads: np.ndarray,
    n_genes: int,
    k_max: int = K_MAX_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Empirical per-gene read-count histogram capped at k_max. Returns (counts [G, k_max], n_g [G])."""
    if len(mol_gene) == 0:
        return np.zeros((n_genes, k_max), dtype=np.float64), np.zeros(n_genes, dtype=np.float64)
    k = np.clip(mol_reads.astype(np.int64), 1, k_max)
    counts = np.bincount(
        mol_gene.astype(np.int64) * k_max + (k - 1),
        minlength=n_genes * k_max,
    ).reshape(n_genes, k_max)
    return counts.astype(np.float64), counts.sum(axis=1).astype(np.float64)


def shrink_kdist(
    counts: np.ndarray,
    n_g: np.ndarray,
    n_bins: int = 10,
    n0: float = 200.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical Bayes decile shrinkage of observed read-multiplicity distributions."""
    G, k_max = counts.shape
    ks = np.arange(1, k_max + 1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_reads = (counts * ks[None, :]).sum(axis=1) / n_g
    order_key = np.where(n_g > 0, mean_reads, -np.inf)
    ranks = order_key.argsort(kind="stable").argsort(kind="stable")
    n_bins_eff = min(n_bins, max(G, 1))
    amp_bin = (ranks * n_bins_eff // max(G, 1)).astype(np.int64)

    k_tilde = np.empty_like(counts, dtype=np.float64)
    for b in range(n_bins_eff):
        sel = amp_bin == b
        pooled = counts[sel].sum(axis=0)
        psum = pooled.sum()
        if psum > 0:
            kbar = pooled / psum
        else:
            kbar = np.full(k_max, np.nan, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            khat = np.where(n_g[sel, None] > 0, counts[sel] / np.maximum(n_g[sel, None], 1.0), 0.0)
        k_tilde[sel] = (n_g[sel, None] * khat + n0 * kbar[None, :]) / (n_g[sel, None] + n0)

    empty = np.isnan(k_tilde).any(axis=1)
    if empty.any():
        nonempty_bins = [b for b in range(n_bins_eff) if counts[amp_bin == b].sum() > 0]
        if nonempty_bins:
            b_ok = min(nonempty_bins)
            pooled_ok = counts[amp_bin == b_ok].sum(axis=0)
            k_tilde[empty] = pooled_ok / pooled_ok.sum()
        else:
            fallback = np.zeros(k_max, dtype=np.float64)
            fallback[0] = 1.0
            k_tilde[empty] = fallback
    # Scale amp_bin onto 0..9 even if G < 10
    if n_bins_eff < 10 and G > 0:
        amp_bin = (ranks * 10 // G).astype(np.int64)
    return k_tilde, amp_bin, mean_reads


def cond_kdist(
    mol_gene: np.ndarray,
    mol_reads: np.ndarray,
    n_genes: int,
    k_max: int = K_MAX_DEFAULT,
    n0: float = 200.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute shrunk low-depth read multiplicity distribution K_tilde_shallow (G, k_max) and amp_bin."""
    counts, n_g = fit_kdist(mol_gene, mol_reads, n_genes, k_max=k_max)
    k_tilde, amp_bin, _ = shrink_kdist(counts, n_g, n_bins=10, n0=n0)
    return k_tilde, amp_bin, n_g


def empirical_retention(k_tilde: np.ndarray, q: float | np.ndarray) -> np.ndarray:
    """Compute 1 - sum_k K_tilde_g(k) (1 - q)^k for secondary retention or empirical thinning."""
    k_max = k_tilde.shape[1]
    ks = np.arange(1, k_max + 1, dtype=np.float64)
    q_arr = np.atleast_1d(np.asarray(q, dtype=np.float64))
    surv = (1.0 - q_arr)[:, None] ** ks[None, :]
    r = 1.0 - surv @ k_tilde.T
    return r[0] if np.ndim(q) == 0 else r


def fit_ztnb_trend(
    mol_gene: np.ndarray,
    mol_reads: np.ndarray,
    n_genes: int,
    p: float | None = None,
    n0_phi: float = 200.0,
    n0_m: float = 50.0,
) -> dict[str, np.ndarray | float | None]:
    """Fit regularized gene-specific ZTNB parameters (m_g, phi_g) from observed read multiplicities.

    Supports both:
      1) Finite target relative depth ``p in (0, 1]`` (target fold ``M_tg = 1 / p``):
         evaluates ``mu_g = m_g / p`` and ``r_g = retention_ztnb(mu_g, phi_g, p)`` (Equation 2).
      2) Standalone unknown-depth library (``p = None``, targeting the complete captured cDNA
         library ``M_tg -> infinity``, Methods L113): shrinks ``m_g`` with weight
         ``n_g / (n_g + 50)`` so singleton-only genes never collapse to ``0+``, returning
         ``r_g = 1 - (1 + m_g / phi_g)^(-phi_g)``.
    """
    pos = np.asarray(mol_gene, dtype=np.int32)
    k = np.asarray(mol_reads, dtype=np.int32)
    hist = gene_hist(pos, k, n_genes)
    n_g = np.array([c.sum() for _, c in hist], dtype=np.float64)
    has = n_g > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_reads = np.array([(kk * c).sum() for kk, c in hist], dtype=np.float64) / np.maximum(n_g, 1.0)

    if p is not None:
        # Exact parity with benchmarked fit_sext_trend when relative depth p is specified
        phi_hat = np.full(n_genes, np.nan, dtype=np.float64)
        for g in np.where(has)[0]:
            _, phi_hat[g] = fit_ztnb(hist[g][0], hist[g][1])
        if has.sum() >= 6:
            x = np.log(np.maximum(mean_reads[has], 1.0))
            raw_knots = np.r_[x.min(), np.quantile(x, [0.2, 0.4, 0.6, 0.8]), x.max()]
            knots = np.unique(np.round(raw_knots, 8))
            Bm = ns_basis(x, knots)
            sw = np.sqrt(n_g[has])
            coef = np.linalg.lstsq(Bm * sw[:, None], np.log(phi_hat[has]) * sw, rcond=None)[0]
            trend = np.full(n_genes, np.nan, dtype=np.float64)
            trend[has] = Bm @ coef
            trend[~has] = float((ns_basis(np.array([x.min()]), knots) @ coef)[0])
        else:
            knots = np.array([0.0, 1.0])
            coef = np.array([0.0, 0.0])
            med_lp = float(np.nanmedian(np.log(phi_hat))) if np.isfinite(phi_hat).any() else 0.0
            trend = np.full(n_genes, med_lp, dtype=np.float64)

        w = n_g / (n_g + n0_phi)
        log_phi = np.where(has, w * np.nan_to_num(np.log(phi_hat)) + (1.0 - w) * trend, trend)
        phi = np.exp(np.clip(log_phi, LOG_PHI_BOUNDS[0], LOG_PHI_BOUNDS[1]))

        m = np.full(n_genes, np.nan, dtype=np.float64)
        for g in np.where(has)[0]:
            m[g] = fit_ztnb_mean(hist[g][0], hist[g][1], phi[g])
        if (~has).any():
            if has.any():
                x_has = np.log(np.maximum(mean_reads[has], 1.0))
                low = has & (np.log(np.where(has, np.maximum(mean_reads, 1.0), np.inf)) <= np.quantile(x_has, 0.1))
                m[~has] = float(np.median(m[low])) if low.any() else float(np.nanmedian(m))
            else:
                m[~has] = 0.2
        p_val = float(p)
        if not (0.0 < p_val <= 1.0):
            raise ValueError(f"p must lie in (0, 1], got {p_val}")
        mu = m / p_val
        if p_val >= 1.0 - 1e-12:
            r_g = np.ones(n_genes, dtype=np.float64)
        else:
            r_g = np.clip(retention_ztnb(mu, phi, p_val), 1e-4, 0.9999)
        return dict(
            n_g=n_g,
            mean_reads_shallow=mean_reads,
            phi_hat=phi_hat,
            log_phi_trend=trend,
            phi=phi,
            m=m,
            mu=mu,
            r_g=r_g,
            p=p_val,
            mode="target_p",
            knots=knots,
            spline_coef=coef,
        )

    # Reference-free standalone mode (unknown p, M_tg -> infinity, Methods L113):
    reads_g = np.array([(kk * c).sum() for kk, c in hist], dtype=np.float64)
    well_multi = []
    for g in np.where(has & (n_g >= 80) & (mean_reads >= 2.6))[0]:
        ks_g, c_g = hist[g]
        c2_mask = ks_g >= 2
        n2 = float(c_g[c2_mask].sum())
        if n2 < 50:
            continue
        mean2 = float((ks_g[c2_mask] * c_g[c2_mask]).sum() / n2)
        if mean2 < 2.8:
            continue
        m2, p2, _ = _fit_z2tnb(ks_g, c_g)
        if np.isfinite(m2) and np.isfinite(p2) and p2 > 0.25:
            lp0 = p2 * (np.log(p2) - np.log(p2 + m2))
            p0 = float(np.exp(lp0))
            p1 = p0 * p2 * m2 / (p2 + m2)
            p_ge2 = max(1.0 - p0 - p1, 1e-12)
            c1_obs = float(c_g[ks_g == 1].sum())
            c1_exp = n2 * (p1 / p_ge2)
            well_multi.append((c1_obs - c1_exp) / reads_g[g])
    eps_bg = float(np.clip(np.median(well_multi), 0.0, 0.020)) if len(well_multi) >= 15 else 0.0

    clean_hist: list[tuple[np.ndarray, np.ndarray]] = []
    bg_removed = np.zeros(n_genes, dtype=np.float64)
    for g in range(n_genes):
        ks_g, c_g = hist[g]
        if len(ks_g) == 0 or eps_bg <= 1e-6:
            clean_hist.append((ks_g, c_g))
            continue
        c_new = c_g.copy()
        idx1 = np.where(ks_g == 1)[0]
        if len(idx1) > 0:
            rem = min(eps_bg * reads_g[g], 0.85 * float(c_new[idx1[0]]))
            c_new[idx1[0]] = max(float(c_new[idx1[0]]) - rem, 0.0)
            bg_removed[g] = rem
        keep = c_new > 1e-6
        clean_hist.append((ks_g[keep], c_new[keep]))

    n_c = np.array([c.sum() for _, c in clean_hist], dtype=np.float64)
    has_c = n_c > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        mr_c = np.array([(kk * c).sum() for kk, c in clean_hist], dtype=np.float64) / np.maximum(n_c, 1.0)

    multi = has_c & (n_c >= 5) & (mr_c > 1.005)
    phi_hat = np.full(n_genes, np.nan, dtype=np.float64)
    chim_flag = np.zeros(n_genes, dtype=bool)
    for g in np.where(multi)[0]:
        ks_g, c_g = clean_hist[g]
        m1, p1 = fit_ztnb(ks_g, c_g)
        n2 = float(c_g[ks_g >= 2].sum())
        if n2 >= 20 and p1 < 0.5:
            m2, p2, nll2 = _fit_z2tnb(ks_g, c_g)
            if np.isfinite(p2) and p2 > p1:
                ntot = float(c_g.sum())
                c1 = float(c_g[ks_g == 1].sum())
                f1_emp = c1 / max(ntot, 1e-12)
                lp0_2 = p2 * (np.log(p2) - np.log(p2 + m2))
                p0_2 = float(np.exp(lp0_2))
                p1_nb2 = p0_2 * p2 * m2 / (p2 + m2)
                q1_2 = p1_nb2 / max(1.0 - p0_2, 1e-300)
                if f1_emp > q1_2 + 0.02:
                    ll_base = -ztnb_nll(m1, p1, ks_g, c_g)
                    ll_hurdle = (c1 * np.log(max(f1_emp, 1e-300)) + n2 * np.log(max(1.0 - f1_emp, 1e-300))) - nll2
                    if 2.0 * (ll_hurdle - ll_base) > np.log(max(ntot, 2.0)):
                        phi_hat[g] = p2
                        chim_flag[g] = True
                        continue
        phi_hat[g] = p1

    if multi.sum() >= 6:
        xm = np.log(mr_c[multi])
        raw_knots = np.r_[xm.min(), np.quantile(xm, [0.2, 0.4, 0.6, 0.8]), xm.max()]
        knots = np.unique(np.round(raw_knots, 8))
        Bm = ns_basis(xm, knots)
        sw = np.sqrt(n_c[multi])
        Bw = Bm * sw[:, None]
        yw = np.log(phi_hat[multi]) * sw
        coef = np.linalg.solve(Bw.T @ Bw + 1e-8 * np.eye(Bw.shape[1]), Bw.T @ yw)
        x_all = np.log(np.clip(np.where(has_c, mr_c, np.exp(xm.min())), np.exp(xm.min()), np.exp(xm.max())))
        trend = ns_basis(x_all, knots) @ coef
    else:
        knots = np.array([0.0, 1.0])
        coef = np.array([0.0, 0.0])
        med_lp = float(np.nanmedian(np.log(phi_hat))) if np.isfinite(phi_hat).any() else 0.5
        trend = np.full(n_genes, med_lp, dtype=np.float64)

    w_phi = np.where(multi, n_c / (n_c + n0_phi), 0.0)
    lp_comb = np.where(multi, w_phi * np.nan_to_num(np.log(phi_hat)) + (1.0 - w_phi) * trend, trend)
    phi_all = np.exp(np.clip(lp_comb, LOG_PHI_BOUNDS[0], LOG_PHI_BOUNDS[1]))

    m_raw = np.full(n_genes, np.nan, dtype=np.float64)
    for g in np.where(has_c & (mr_c > 1.0001))[0]:
        if chim_flag[g]:
            m_raw[g] = _fit_z2tnb_mean(clean_hist[g][0], clean_hist[g][1], phi_all[g])
        else:
            m_raw[g] = fit_ztnb_mean(clean_hist[g][0], clean_hist[g][1], phi_all[g])

    finite_m = np.isfinite(m_raw)
    if finite_m.any():
        well_obs = (n_c >= 50) & finite_m
        m_prior = float(np.median(m_raw[well_obs])) if well_obs.any() else float(np.nanmedian(m_raw))
        low_obs = has_c & finite_m & (mr_c <= np.quantile(mr_c[has_c & finite_m], 0.15))
        m_singleton_prior = float(np.median(m_raw[low_obs])) if low_obs.any() else m_prior * 0.25
    else:
        m_prior = 0.5
        m_singleton_prior = 0.15

    m_fill = np.where(finite_m, m_raw, m_singleton_prior)
    w_m = n_c / (n_c + n0_m)
    m_reg = w_m * m_fill + (1.0 - w_m) * m_prior
    r_cap = np.clip(-np.expm1(_log_p0_retention(m_reg, phi_all)), 0.02, 0.9999)

    return dict(
        n_g=n_g,
        mean_reads_shallow=mean_reads,
        phi_hat=phi_hat,
        log_phi_trend=trend,
        phi=phi_all,
        m=m_reg,
        mu=None,
        r_g=r_cap,
        p=None,
        mode="blind_capture",
        knots=knots,
        spline_coef=coef,
        eps_bg=eps_bg,
        bg_removed=bg_removed,
        clean_hist=clean_hist,
    )


def estimate_self_consistent_p_cap(
    y_colsum: np.ndarray,
    r_g_cap: np.ndarray,
    fit_res: dict | None = None,
) -> float:
    """Compute self-consistent library capture recovery p_cap (Methods L113).

    When ``fit_res`` from ``fit_ztnb_trend(..., p=None)`` is supplied, evaluates stratified
    20-quantile Horvitz-Thompson recovery on background-decontaminated molecule counts to
    eliminate small-count reciprocal (1 / r_g) Jensen bias.
    """
    ysum = np.asarray(y_colsum, dtype=np.float64)
    rcap = np.clip(np.asarray(r_g_cap, dtype=np.float64), 1e-4, 0.9999)
    if fit_res is not None and "clean_hist" in fit_res and "bg_removed" in fit_res:
        clean_hist = fit_res["clean_hist"]
        y_clean = np.maximum(ysum - np.asarray(fit_res["bg_removed"], dtype=np.float64), 0.0)
        n_c = np.array([c.sum() for _, c in clean_hist], dtype=np.float64)
        rc_reads = np.array([(kk * c).sum() for kk, c in clean_hist], dtype=np.float64)
        has_c = (n_c > 0) & (y_clean > 0)
        if int(has_c.sum()) >= 25:
            with np.errstate(invalid="ignore", divide="ignore"):
                mr_c = rc_reads / np.maximum(n_c, 1.0)
            expr_idx = np.where(has_c)[0]
            expr_sorted = expr_idx[np.argsort(mr_c[expr_idx], kind="stable")]
            n_strata = min(20, max(1, len(expr_sorted) // 25))
            denom_ht = 0.0
            num_ht = float(y_clean[has_c].sum())
            for s_genes in np.array_split(expr_sorted, n_strata):
                k_map: dict[int, float] = {}
                for g in s_genes:
                    for kv, cv in zip(clean_hist[g][0], clean_hist[g][1]):
                        k_map[int(kv)] = k_map.get(int(kv), 0.0) + float(cv)
                ks_s = np.array(sorted(k_map.keys()), dtype=np.float64)
                cnt_s = np.array([k_map[int(kv)] for kv in ks_s], dtype=np.float64)
                ys_sum = float(y_clean[s_genes].sum())
                if cnt_s.sum() >= 10 and (ks_s * cnt_s).sum() / cnt_s.sum() > 1.002:
                    _, ps = fit_ztnb(ks_s, cnt_s)
                    ps = float(np.clip(ps, 0.20, 50.0))
                    ms = fit_ztnb_mean(ks_s, cnt_s, ps)
                    rs = float(np.clip(1.0 - (1.0 + ms / ps) ** (-ps), 0.03, 0.9999))
                else:
                    rs = float(np.clip(np.median(rcap[s_genes]), 0.03, 0.9999))
                denom_ht += ys_sum / rs
            if denom_ht > 0:
                return float(np.clip(num_ht / denom_ht, 0.05, 0.99))
    denom = float(np.sum(ysum / rcap))
    if denom <= 0:
        return 0.25
    return float(np.clip(ysum.sum() / denom, 0.05, 0.98))


def ztnb_kdist_analytical(
    m_vec: np.ndarray,
    phi_vec: np.ndarray,
    k_max: int = K_MAX_DEFAULT,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical ZTNB(m_g, phi_g) read-multiplicity distribution (capped at ``k_max``) and ``amp_bin``.

    Used by ``RAPID-Dict`` so conditional secondary retention ``r_cond,g(q)`` matches the
    dictionary ZTNB parameters ``(p_hat * mu_g, phi_g)`` without Poisson approximation.
    """
    m = np.maximum(np.asarray(m_vec, dtype=np.float64), 1e-8)
    phi = np.maximum(np.asarray(phi_vec, dtype=np.float64), 1e-6)
    G = len(m)
    ks = np.arange(1, k_max, dtype=np.float64)[None, :]  # 1 .. k_max - 1
    lp0 = _log_p0_retention(m, phi)
    denom = np.maximum(-np.expm1(lp0), 1e-300)
    ll = (
        gammaln(ks + phi[:, None])
        - gammaln(phi[:, None])
        - gammaln(ks + 1.0)
        + lp0[:, None]
        + ks * (np.log(m[:, None]) - np.log(phi[:, None] + m[:, None]))
    )
    pmf_head = np.exp(ll - np.log(denom[:, None]))
    pmf_head = np.clip(pmf_head, 0.0, 1.0)
    head_sum = pmf_head.sum(axis=1)
    # Normalize if numerical sum exceeds 1 slightly; fold k >= k_max tail into final bin k_max
    over = head_sum > 1.0
    if np.any(over):
        pmf_head[over] /= head_sum[over, None]
        head_sum[over] = 1.0
    tail = np.maximum(1.0 - head_sum, 0.0)[:, None]
    k_tilde = np.hstack([pmf_head, tail])

    mean_ztnb = m / denom
    ranks = mean_ztnb.argsort(kind="stable").argsort(kind="stable")
    n_bins_eff = min(n_bins, max(G, 1))
    amp_bin = (ranks * n_bins_eff // max(G, 1)).astype(np.int64)
    if n_bins_eff < 10 and G > 0:
        amp_bin = (ranks * 10 // G).astype(np.int64)
    return k_tilde, amp_bin


def sample_ztnb_molecules(
    m_vec: np.ndarray,
    phi_vec: np.ndarray,
    mol_pos: np.ndarray,
    rng: np.random.Generator,
    k_table_max: int = 256,
) -> np.ndarray:
    """Sample exact integer per-UMI read multiplicities ``K' ~ ZTNB(m_g, phi_g)`` for ``RAPID-Dict``.

    Uses exact ZTNB cumulative distribution inversion on ``k = 1 .. k_table_max`` per gene,
    with exact Gamma-Poisson rejection for any rare extreme tail draws above ``k_table_max``.
    """
    n_mol = len(mol_pos)
    if n_mol == 0:
        return np.zeros(0, dtype=np.int32)
    m = np.maximum(np.asarray(m_vec, dtype=np.float64), 1e-8)
    phi = np.maximum(np.asarray(phi_vec, dtype=np.float64), 1e-6)
    ks = np.arange(1, k_table_max + 1, dtype=np.float64)[None, :]
    lp0 = _log_p0_retention(m, phi)
    denom = np.maximum(-np.expm1(lp0), 1e-300)
    ll = (
        gammaln(ks + phi[:, None])
        - gammaln(phi[:, None])
        - gammaln(ks + 1.0)
        + lp0[:, None]
        + ks * (np.log(m[:, None]) - np.log(phi[:, None] + m[:, None]))
    )
    pmf = np.clip(np.exp(ll - np.log(denom[:, None])), 0.0, 1.0)
    cdf = np.cumsum(pmf, axis=1)

    mol_k = np.ones(n_mol, dtype=np.int32)
    u_all = rng.random(n_mol)
    order = np.argsort(mol_pos, kind="stable")
    pos_sorted = mol_pos[order]
    uniq_g, starts, counts = np.unique(pos_sorted, return_index=True, return_counts=True)

    for g, st, ct in zip(uniq_g, starts, counts):
        idx = order[st : st + ct]
        u_g = u_all[idx]
        cdf_g = cdf[g]
        k_draw = np.searchsorted(cdf_g, u_g, side="right") + 1
        tail_mask = k_draw > k_table_max
        if np.any(tail_mask):
            n_tail = int(tail_mask.sum())
            draws_tail = np.zeros(n_tail, dtype=np.int32)
            rem = np.arange(n_tail)
            mg, phig = float(m[g]), float(phi[g])
            while len(rem) > 0:
                lam = rng.gamma(shape=phig, scale=mg / phig, size=len(rem))
                cand = rng.poisson(lam)
                ok = cand > k_table_max
                if np.any(ok):
                    draws_tail[rem[ok]] = np.minimum(cand[ok], 2_000_000_000).astype(np.int32)
                    rem = rem[~ok]
            k_draw[tail_mask] = draws_tail
        mol_k[idx] = k_draw.astype(np.int32)
    return mol_k
