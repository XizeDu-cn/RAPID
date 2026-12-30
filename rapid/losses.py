"""Closed-form negative binomial transition and marginal likelihoods for RAPID.

Implements the variational objective components in Equations (3), (4), and (6):
  - Two-depth negative binomial transition loss -log P_NB(Delta | theta + y', q_tilde)
  - Marginal low-depth negative binomial log-likelihood log P_NB(y | theta, mean = r * m)
  - Standard Gaussian KL divergence KL(N(mu, sigma^2) || N(0, I))
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def delta_nb_nll(
    delta: torch.Tensor,
    y: torch.Tensor,
    log_m: torch.Tensor,
    log_theta: torch.Tensor,
    r: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Element-wise negative log-likelihood -log P_NB(delta | theta + y, q).

    Under Gamma(theta, theta / m) prior and conditional retention r = r_g(pq) / r_g(p)
    (with m scaled to the target depth), the unobserved count transition follows
    NB(theta + y, q) where q = (theta / m + r) / (theta / m + 1).
    """
    theta = torch.exp(log_theta)
    a = log_theta - log_m
    n = theta + y
    log_denom = F.softplus(a)
    log_q = torch.logaddexp(a, torch.log(torch.clamp(r, min=eps))) - log_denom
    log_1mq = torch.log(torch.clamp(1.0 - r, min=eps)) - log_denom
    ll = (
        torch.lgamma(delta + n)
        - torch.lgamma(n)
        - torch.lgamma(delta + 1.0)
        + n * log_q
        + delta * log_1mq
    )
    return -ll


def y_nb_loglik(
    y: torch.Tensor,
    log_m: torch.Tensor,
    log_theta: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    """Element-wise marginal log-likelihood log P_NB(y | theta, mean = r * m)."""
    theta = torch.exp(log_theta)
    log_rm = torch.log(torch.clamp(r, min=1e-12)) + log_m
    log_t_plus_rm = torch.logaddexp(log_theta, log_rm)
    return (
        torch.lgamma(y + theta)
        - torch.lgamma(theta)
        - torch.lgamma(y + 1.0)
        + theta * (log_theta - log_t_plus_rm)
        + y * (log_rm - log_t_plus_rm)
    )


def gaussian_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(N(mu, diag(exp(logvar))) || N(0, I)) summed over the last dimension."""
    return 0.5 * torch.sum(mu * mu + torch.exp(logvar) - 1.0 - logvar, dim=-1)
