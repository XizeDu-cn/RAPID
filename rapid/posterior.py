"""Conjugate Gamma-Poisson reverse thinning, library-zero probabilities, and resequencing predictors.

Implements exact posterior inference from Equations (3)-(5) and (8)-(10):
  - Eq. (4): Conjugate negative binomial count draws x = y + Delta >= y (with optional temperature tau_s)
  - Eq. (5): Exact posterior count expectation E[x | y]
  - Eq. (3): Latent Gamma expression rate draws lambda | y (for smRNA FISH continuous comparisons)
  - Eq. (8): Closed-form library-zero probability pi_0 = P(x = 0 | y = 0)
  - Eq. (9): Cumulative nested resequencing draws Y(p') = y + Binomial(X - y, (r(p') - r(p)) / (1 - r(p)))
  - Eq. (10): Standalone resequencing molecule survival probability p_surv,g(k)
"""
from __future__ import annotations

import numpy as np
import torch


def additive_nb(
    m: torch.Tensor,
    theta: torch.Tensor,
    y: torch.Tensor,
    r: torch.Tensor | float,
    tau: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Sample full-depth captured molecule counts x = y + Delta >= y (Equations 3-4).

    Parameters
    ----------
    m : torch.Tensor
        Full-depth prior expectation (..., G) or (S, B, G).
    theta : torch.Tensor
        Inverse dispersion parameter matching ``m``.
    y : torch.Tensor
        Observed low-depth integer UMI counts matching ``m``.
    r : torch.Tensor or float
        Per-gene (or cell-by-gene) molecule detection probability in (0, 1].
    tau : torch.Tensor or float, optional
        Stratum dispersion temperature ``tau_s``. Dividing both Gamma shape and rate
        by ``tau_s`` scales posterior variance by ``tau_s`` while preserving the exact
        posterior expectation identically.
    """
    shape = (theta + y).expand_as(m)
    if torch.is_tensor(r):
        r_t = r.to(device=m.device, dtype=m.dtype)
    else:
        r_t = float(r)
    rate = theta / torch.clamp(m, min=1e-12) + r_t
    if tau is not None:
        tau_t = tau.to(device=m.device, dtype=m.dtype) if torch.is_tensor(tau) else float(tau)
        shape = shape / tau_t
        rate = rate / tau_t
    lam = torch.distributions.Gamma(torch.clamp(shape, min=1e-8), torch.clamp(rate, min=1e-8)).sample()
    delta = torch.poisson(torch.clamp(1.0 - r_t, min=0.0) * lam)
    return y + delta


def sample_latent_gamma_rate(
    m: torch.Tensor,
    theta: torch.Tensor,
    y: torch.Tensor,
    r: torch.Tensor | float,
    tau: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Sample continuous latent Gamma rates lambda | y (Equation 3, for smRNA FISH comparison)."""
    shape = (theta + y).expand_as(m)
    r_t = r.to(device=m.device, dtype=m.dtype) if torch.is_tensor(r) else float(r)
    rate = theta / torch.clamp(m, min=1e-12) + r_t
    if tau is not None:
        tau_t = tau.to(device=m.device, dtype=m.dtype) if torch.is_tensor(tau) else float(tau)
        shape = shape / tau_t
        rate = rate / tau_t
    return torch.distributions.Gamma(torch.clamp(shape, min=1e-8), torch.clamp(rate, min=1e-8)).sample()


def posterior_mean_exact(
    m: torch.Tensor,
    theta: torch.Tensor,
    y: torch.Tensor,
    r: torch.Tensor | float,
) -> torch.Tensor:
    """Closed-form posterior count expectation E[x | y] (Equation 5).

    Note that temperature scaling ``tau_s`` cancels identically in E[x | y].
    """
    r_t = r.to(device=m.device, dtype=m.dtype) if torch.is_tensor(r) else float(r)
    rate = theta / torch.clamp(m, min=1e-12) + r_t
    return y + torch.clamp(1.0 - r_t, min=0.0) * (theta + y) / torch.clamp(rate, min=1e-12)


def library_zero_probability(
    m: torch.Tensor,
    theta: torch.Tensor,
    y: torch.Tensor,
    r: torch.Tensor | float,
    tau: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """Closed-form posterior library-zero probability pi_0 = P(x = 0 | y) (Equation 8).

    For any entry with observed count y > 0, P(x = 0 | y > 0) = 0 identically
    because x = y + Delta >= y >= 1. For y = 0:
        pi_0 = ((theta/m + r) / (theta/m + r + tau_s * (1 - r)))^(theta / tau_s).
    """
    r_t = r.to(device=m.device, dtype=m.dtype) if torch.is_tensor(r) else float(r)
    tau_t = tau.to(device=m.device, dtype=m.dtype) if torch.is_tensor(tau) else float(tau)
    a = theta / torch.clamp(m, min=1e-12) + r_t
    denom = a + tau_t * torch.clamp(1.0 - r_t, min=0.0)
    log_pi0 = (theta / tau_t) * (torch.log(torch.clamp(a, min=1e-12)) - torch.log(torch.clamp(denom, min=1e-12)))
    pi0 = torch.exp(torch.clamp(log_pi0, max=0.0))
    return torch.where(y > 0, torch.zeros_like(pi0), pi0)


def sample_cumulative_resequencing(
    x_draws: np.ndarray,
    y_obs: np.ndarray,
    r_p: np.ndarray,
    r_p_prime: np.ndarray,
    seed: int = 2026,
) -> np.ndarray:
    """Generate nested cumulative resequencing count draws Y(p') at p' in [p, 1] (Equation 9).

    Parameters
    ----------
    x_draws : np.ndarray, shape (M, N, G)
        Full-depth integer posterior count draws satisfying ``x_draws >= y_obs``.
    y_obs : np.ndarray, shape (N, G)
        Observed low-depth integer UMI counts at initial depth ``p``.
    r_p : np.ndarray, shape (G,)
        Per-gene detection probabilities at initial depth ``p``.
    r_p_prime : np.ndarray, shape (G,)
        Per-gene detection probabilities at cumulative target depth ``p' >= p``.
    seed : int
        Random seed for reproducible binomial thinning.
    """
    x_arr = np.asarray(x_draws, dtype=np.int64)
    y_arr = np.asarray(y_obs, dtype=np.int64)
    rp = np.asarray(r_p, dtype=np.float64)
    rpp = np.asarray(r_p_prime, dtype=np.float64)

    delta_full = np.maximum(x_arr - y_arr[None, :, :], 0)
    denom = np.maximum(1.0 - rp, 1e-12)
    cond_prob = np.clip((rpp - rp) / denom, 0.0, 1.0)
    prob_bcast = cond_prob[None, None, :] if cond_prob.ndim == 1 else cond_prob[None, :, :]
    rng = np.random.default_rng(seed)
    added = rng.binomial(delta_full, prob_bcast)
    return (y_arr[None, :, :] + added).astype(np.int32)


def standalone_molecule_survival_prob(
    k: np.ndarray,
    m_g: np.ndarray,
    phi_g: np.ndarray,
    read_ratio_mb: float,
) -> np.ndarray:
    """Probability that an observed run-A UMI with read multiplicity k is re-detected
    in an independent sequencing run B of read ratio M_B = R_B / R_A (Equation 10).
    """
    k_f = np.asarray(k, dtype=np.float64)
    m_f = np.asarray(m_g, dtype=np.float64)
    phi_f = np.asarray(phi_g, dtype=np.float64)
    ratio = (phi_f + m_f) / np.maximum(phi_f + (1.0 + float(read_ratio_mb)) * m_f, 1e-12)
    return np.clip(1.0 - np.power(ratio, phi_f + k_f), 0.0, 1.0)
