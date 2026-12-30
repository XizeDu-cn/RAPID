"""Residual multilayer perceptron (RapidMLP) prior backbone for RAPID.

Implements the variational Gamma-Poisson prior network (Methods: Neural prior,
self-supervised training and count-splitting comparison):
  - Three 256-unit pre-activation / LayerNorm residual blocks in encoder and decoder
  - 10-dimensional Gaussian latent state z_c ~ q_phi(z_c | y_c, log p)
  - Softmax gene composition scaled by estimated full-depth library size L_hat_c
  - Empirical Bayes cell-by-gene inverse dispersion log theta_cg = log theta_g + h_theta,cg
    regularized toward gene-level dispersion theta_g with penalty lambda_theta = 0.01
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rapid.losses import delta_nb_nll, gaussian_kl


class ResBlock(nn.Module):
    """Residual linear block with LayerNorm and optional FiLM conditioning."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.lin = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        h: torch.Tensor,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        u = self.norm(self.lin(h))
        if gamma is not None and beta is not None:
            u = u * (1.0 + gamma) + beta
        return h + F.relu(u)


class RapidMLP(nn.Module):
    """Residual variational MLP outputting full-depth Gamma-Poisson prior (log m, log theta)."""

    def __init__(
        self,
        n_genes: int,
        latent: int = 10,
        width: int = 256,
        layers: int = 3,
        film: bool = False,
        sigma_cond: bool = False,
        lowrank_k: int = 0,
        theta_eb: bool = True,
        enc_ctx: str = "p",
    ) -> None:
        super().__init__()
        if enc_ctx not in ("Lp", "p", "none"):
            raise ValueError(f"enc_ctx must be one of ('Lp', 'p', 'none'), got {enc_ctx!r}")
        self.n_genes = int(n_genes)
        self.latent = int(latent)
        self.width = int(width)
        self.layers = int(layers)
        self.film = bool(film)
        self.sigma_cond = bool(sigma_cond)
        self.lowrank_k = int(lowrank_k)
        self.theta_eb = bool(theta_eb)
        self.enc_ctx = enc_ctx

        self.enc_in = nn.Linear(self.n_genes + 2, self.width)
        self.enc_blocks = nn.ModuleList([ResBlock(self.width) for _ in range(self.layers)])
        if self.film:
            self.film_net = nn.Sequential(
                nn.Linear(2, 64),
                nn.ReLU(),
                nn.Linear(64, 2 * self.width * self.layers),
            )
            nn.init.zeros_(self.film_net[2].weight)
            nn.init.zeros_(self.film_net[2].bias)

        n_lat = self.latent + self.lowrank_k
        self.mu_head = nn.Linear(self.width, n_lat)
        self.logvar_head = nn.Linear(self.width + (2 if self.sigma_cond else 0), n_lat)

        self.dec_in = nn.Linear(self.latent, self.width)
        self.dec_blocks = nn.ModuleList([ResBlock(self.width) for _ in range(self.layers)])
        self.gene_emb = nn.Linear(self.width, self.n_genes)
        self.log_theta = nn.Parameter(torch.zeros(self.n_genes))

        if self.lowrank_k > 0:
            self.lowrank_w = nn.Parameter(0.01 * torch.randn(self.n_genes, self.lowrank_k))
        if self.theta_eb:
            self.theta_head = nn.Linear(self.width, self.n_genes)
            nn.init.zeros_(self.theta_head.weight)
            nn.init.zeros_(self.theta_head.bias)

    def encode(
        self,
        y: torch.Tensor,
        log_p: torch.Tensor,
        log_L: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.enc_ctx != "Lp":
            log_L = torch.zeros_like(log_L)
            if self.enc_ctx == "none":
                log_p = torch.zeros_like(log_p)
        ctx = torch.stack([log_p, log_L], dim=1)
        h = F.relu(self.enc_in(torch.cat([torch.log1p(y), ctx], dim=1)))
        gb = self.film_net(ctx).view(len(y), self.layers, 2, self.width) if self.film else None
        for i, blk in enumerate(self.enc_blocks):
            h = blk(h, gb[:, i, 0], gb[:, i, 1]) if gb is not None else blk(h)
        mu = self.mu_head(h)
        logvar = self.logvar_head(torch.cat([h, ctx], dim=1) if self.sigma_cond else h)
        return mu, logvar.clamp(-30.0, 20.0)

    def decode(
        self,
        zfull: torch.Tensor,
        log_L: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        z = zfull[..., : self.latent]
        h = F.relu(self.dec_in(z))
        for blk in self.dec_blocks:
            h = blk(h)
        log_m = F.log_softmax(self.gene_emb(h), dim=-1) + log_L.unsqueeze(-1)
        if self.lowrank_k > 0:
            eps = zfull[..., self.latent :]
            w = self.lowrank_w
            log_m = log_m + eps @ w.T - 0.5 * (w * w).sum(dim=1)
        log_theta = self.log_theta.expand_as(log_m)
        h_theta: torch.Tensor | None = None
        if self.theta_eb:
            h_theta = self.theta_head(h)
            log_theta = (log_theta + h_theta).clamp(-15.0, 15.0)
        else:
            log_theta = log_theta.clamp(-15.0, 15.0)
        return log_m, log_theta, h_theta

    def forward(
        self,
        y: torch.Tensor,
        log_p: torch.Tensor,
        log_L: torch.Tensor,
        sample: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        mu, logvar = self.encode(y, log_p, log_L)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
        log_m, log_theta, h_theta = self.decode(z, log_L)
        return dict(mu=mu, logvar=logvar, z=z, log_m=log_m, log_theta=log_theta, h_theta=h_theta)

    def compute_loss(
        self,
        out: dict[str, torch.Tensor | None],
        delta: torch.Tensor,
        y: torch.Tensor,
        r: torch.Tensor,
        beta: float = 0.1,
        lambda_theta: float = 0.01,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert out["log_m"] is not None and out["log_theta"] is not None
        assert out["mu"] is not None and out["logvar"] is not None
        nll = delta_nb_nll(delta, y, out["log_m"], out["log_theta"], r).sum(dim=1)
        loss = nll + beta * gaussian_kl(out["mu"], out["logvar"])
        if out["h_theta"] is not None and lambda_theta > 0:
            loss = loss + lambda_theta * (out["h_theta"] ** 2).sum(dim=1)
        return loss.mean(), nll
