"""Self-supervised read-aware variational training, calibration, and posterior inference engine.

Provides ``RAPIDModel`` (scikit-learn / scvi-tools style estimator) and ``fit_transform``
for seamless AnnData / Scanpy integration across both GPU (CUDA) and CPU environments.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp
import torch

from rapid.backbones.mlp import RapidMLP
from rapid.backbones.perceiver import RapidPerceiver, nmf_program_logw
from rapid.calibration import (
    MIN_ENTRIES_PER_STRATUM,
    CalibHead,
    _get_rng_state,
    _set_rng_state,
    crps_fair_torch,
)
from rapid.de import ChanGolubWelchAccumulator
from rapid.detection import (
    cond_kdist,
    estimate_self_consistent_p_cap,
    fit_ztnb_trend,
    retention_ztnb,
    sample_ztnb_molecules,
    ztnb_kdist_analytical,
)
from rapid.dictionaries import (
    DetectionDictionary,
    apply_zero_concordance_guard,
    load_dictionary,
    solve_p_from_saturation,
    solve_p_from_umi_ratio,
)
from rapid.io import MoleculeTable, read_10x_molecule_h5, stream_bam_molecules
from rapid.losses import delta_nb_nll, gaussian_kl, y_nb_loglik
from rapid.posterior import (
    additive_nb,
    library_zero_probability,
    posterior_mean_exact,
    sample_cumulative_resequencing,
    sample_latent_gamma_rate,
)

Q_STAR = 0.5
PRETRAINED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "pretrained")


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``'auto'`` to ``cuda`` when available, otherwise ``cpu``."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def cond_retention_torch(k_tilde_shallow: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact empirical secondary retention r_cond(q) = 1 - sum_k K_tilde_p(k) (1 - q)^k."""
    ks = torch.arange(
        1,
        k_tilde_shallow.shape[1] + 1,
        device=k_tilde_shallow.device,
        dtype=k_tilde_shallow.dtype,
    )
    return 1.0 - ((1.0 - q.to(k_tilde_shallow.dtype))[:, None] ** ks[None, :]) @ k_tilde_shallow.T


class ShallowDiluter:
    """In-memory GPU/CPU secondary read-level binomial thinner for self-supervised training."""

    def __init__(
        self,
        mol_cell: np.ndarray,
        mol_gene: np.ndarray,
        mol_reads: np.ndarray,
        keep_rows: np.ndarray,
        n_total_cells: int,
        n_genes: int,
        device: torch.device,
        seed: int = 2026,
    ) -> None:
        lut = np.full(int(n_total_cells), -1, dtype=np.int64)
        lut[keep_rows] = np.arange(len(keep_rows), dtype=np.int64)
        r = lut[np.asarray(mol_cell, dtype=np.int64)]
        sel = r >= 0
        r = r[sel]
        pos = np.asarray(mol_gene, dtype=np.int64)[sel]
        k = np.asarray(mol_reads, dtype=np.float32)[sel]
        order = np.argsort(r, kind="stable")
        r, pos, k = r[order], pos[order], k[order]
        counts = np.bincount(r, minlength=len(keep_rows))

        self.G = int(n_genes)
        self.device = device
        self.offsets = torch.tensor(np.r_[0, np.cumsum(counts)[:-1]], dtype=torch.long, device=device)
        self.counts = torch.tensor(counts, dtype=torch.long, device=device)
        self.pos = torch.tensor(pos, dtype=torch.long, device=device)
        self.k = torch.tensor(k, dtype=torch.float32, device=device)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(seed))

    def sample(self, rows: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Subsample each observed molecule's reads by cell-specific factor ``q`` in (0, 1]."""
        B = len(rows)
        if B == 0:
            return torch.zeros((0, self.G), dtype=torch.float32, device=self.device)
        lens = self.counts[rows]
        total = int(lens.sum().item())
        if total == 0:
            return torch.zeros((B, self.G), dtype=torch.float32, device=self.device)
        starts = self.offsets[rows]
        seg = torch.repeat_interleave(torch.arange(B, device=self.device), lens)
        seg_start = torch.repeat_interleave(torch.cumsum(lens, dim=0) - lens, lens)
        idx = torch.repeat_interleave(starts, lens) + torch.arange(total, device=self.device) - seg_start
        kk = self.k[idx]
        if bool(torch.all(q == 1.0)):
            kept = torch.ones_like(kk)
        else:
            probs = q[seg].to(torch.float32).expand_as(kk).contiguous()
            kept = (torch.binomial(kk, probs, generator=self.gen) > 0).to(torch.float32)
        y = torch.zeros(B * self.G, dtype=torch.float32, device=self.device)
        y.index_add_(0, seg * self.G + self.pos[idx], kept)
        return y.view(B, self.G)


@torch.no_grad()
def _predict_batch_samples(
    model: torch.nn.Module,
    y_in: torch.Tensor,
    log_pctx: torch.Tensor,
    L: torch.Tensor,
    r_obs: torch.Tensor,
    r_cond: torch.Tensor,
    log_m_scale: torch.Tensor,
    n_samples: int,
    sir: bool = False,
    sir_candidates: int = 400,
    head: CalibHead | None = None,
    head_args: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    return_rates: bool = False,
) -> torch.Tensor:
    use_amp = isinstance(model, RapidPerceiver) and y_in.device.type == "cuda"
    b = len(y_in)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        mu, logvar = model.encode(y_in, log_pctx, torch.log(L))
        std = torch.exp(0.5 * logvar)
        if sir:
            cand = mu[None] + std[None] * torch.randn((sir_candidates,) + mu.shape, device=y_in.device)
            log_q = (-0.5 * ((cand - mu[None]) / std[None]) ** 2 - torch.log(std[None])).sum(dim=-1)
            log_prior = (-0.5 * cand ** 2).sum(dim=-1)
            log_lik = torch.empty((sir_candidates, b), device=y_in.device)
            for k0 in range(0, sir_candidates, 50):
                k1 = min(k0 + 50, sir_candidates)
                lm, lt, _ = model.decode(cand[k0:k1], torch.log(L)[None].expand(k1 - k0, b))
                log_lik[k0:k1] = y_nb_loglik(y_in[None], lm.float(), lt.float(), r_obs).sum(dim=-1)
            w = torch.softmax(log_lik + log_prior - log_q, dim=0)
            pick = torch.multinomial(w.T, n_samples, replacement=True).T
            z = torch.gather(cand, 0, pick[..., None].expand(-1, -1, cand.shape[-1]))
        else:
            z = mu[None] + std[None] * torch.randn((n_samples,) + mu.shape, device=y_in.device)
        lm, lt, _ = model.decode(z, torch.log(L)[None].expand(n_samples, b))

    m_t = torch.exp(lm.float() + log_m_scale)
    th = torch.exp(lt.float())
    yS = y_in[None].expand_as(m_t)
    if return_rates:
        tau_mat = head.stratum_tau_matrix(head_args[0]) if (head is not None and head_args is not None) else None
        return sample_latent_gamma_rate(m_t, th, yS, r_cond, tau=tau_mat)
    if head is None or head_args is None:
        return additive_nb(m_t, th, yS, r_cond)
    return head(m_t, th, yS, r_cond, head_args[0], head_args[1])


@torch.no_grad()
def _blind_crps(
    model: torch.nn.Module,
    yp_val: torch.Tensor,
    y_val: torch.Tensor,
    p: float,
    r: torch.Tensor,
    rc_star: torch.Tensor,
    sbar: torch.Tensor,
    sir: bool,
    n_samples: int = 100,
    batch_size: int = 32,
    seed: int = 2027,
) -> float:
    device = yp_val.device
    state = _get_rng_state(device)
    torch.manual_seed(seed)
    r_pq = r * rc_star
    denom = float((r_pq.double() * sbar.double()).sum().item())
    tot = 0.0
    for i in range(0, len(yp_val), batch_size):
        yp = yp_val[i : i + batch_size]
        L = torch.clamp(yp.sum(dim=1) / max(denom, 1e-8), min=1.0)
        lp = torch.full((len(yp),), float(np.log(max(p * Q_STAR, 1e-4))), device=device)
        smp = _predict_batch_samples(
            model, yp, lp, L, r_pq, rc_star, torch.log(torch.clamp(r, min=1e-6)), n_samples, sir=sir
        )
        tot += float(crps_fair_torch(smp, y_val[i : i + batch_size]).sum().item())
    _set_rng_state(device, state)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tot / max(int(yp_val.numel()), 1)


class RAPIDModel:
    """Read-aware posterior inference and depth recovery (RAPID & count-only RAPID).

    Parameters
    ----------
    backbone : {'mlp', 'perceiver'}, default='mlp'
        Variational neural prior architecture. ``'mlp'`` uses the three-block 256-unit
        residual LayerNorm network used across all manuscript benchmarks.
    latent_dim : int, default=10
        Gaussian latent bottleneck dimensionality (for ``backbone='mlp'``).
    hidden_width : int, default=256
        Hidden layer width (for ``backbone='mlp'``).
    n_layers : int, default=3
        Number of residual blocks in encoder and decoder.
    beta_kl : float, default=0.1
        KL divergence weight in Equation (6).
    lambda_theta : float, default=0.01
        L2 shrinkage penalty on cell-specific log-dispersion offsets ``h_theta,cg``.
    lr : float, default=1e-3
        AdamW learning rate.
    weight_decay : float, default=1e-4
        AdamW weight decay.
    batch_size : int, default=256
        Training mini-batch size.
    max_epochs : int, default=250
        Maximum self-supervised training epochs.
    patience : int, default=20
        Early-stopping patience on held-out two-depth validation CRPS.
    q_range : tuple[float, float], default=(0.2, 0.8)
        Log-uniform secondary read-subsampling interval ``[q_min, q_max]``.
    device : str or torch.device, default='auto'
        Compute device (``'auto'``, ``'cuda'``, or ``'cpu'``).
    seed : int, default=2026
        Random seed for full reproducibility.
    """

    def __init__(
        self,
        backbone: str = "mlp",
        latent_dim: int = 10,
        hidden_width: int = 256,
        n_layers: int = 3,
        beta_kl: float = 0.1,
        lambda_theta: float = 0.01,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 250,
        patience: int = 20,
        q_range: tuple[float, float] = (0.2, 0.8),
        device: str | torch.device = "auto",
        seed: int = 2026,
    ) -> None:
        if backbone not in ("mlp", "perceiver"):
            raise ValueError(f"backbone must be 'mlp' or 'perceiver', got {backbone!r}")
        self.backbone = backbone
        self.latent_dim = int(latent_dim)
        self.hidden_width = int(hidden_width)
        self.n_layers = int(n_layers)
        self.beta_kl = float(beta_kl)
        self.lambda_theta = float(lambda_theta)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.q_range = (float(q_range[0]), float(q_range[1]))
        self.device = resolve_device(device)
        self.seed = int(seed)

        # Fitted state
        self.network_: torch.nn.Module | None = None
        self.n_genes_: int = 0
        self.gene_names_: list[str] = []
        self.gene_ids_: list[str] = []
        self.r_g_: np.ndarray | None = None
        self.p_hat_: float = 0.25
        self.m_ztnb_: np.ndarray | None = None
        self.phi_ztnb_: np.ndarray | None = None
        self.mu_ztnb_: np.ndarray | None = None
        self.sbar_: np.ndarray | None = None
        self.amp_bin_: np.ndarray | None = None
        self.k_tilde_shallow_: np.ndarray | None = None
        self.tau_: np.ndarray | None = None
        self.u_bounds_: np.ndarray | None = None
        self.mode_: str = "unfitted"
        self.concordance_rho0_: float | None = None
        self.concordance_weight_: float | None = None
        self.history_: list[dict[str, float]] = []
        self._train_counts_csr: sp.csr_matrix | None = None
        self.lane_names_: list[str] | None = None
        self.lane_r_g_: dict[str, np.ndarray] | None = None
        self.lane_r_g_boot_: dict[str, np.ndarray] | None = None
        self.lane_p_hat_: dict[str, float] | None = None
        self.lane_m_ztnb_: dict[str, np.ndarray] | None = None
        self.lane_phi_ztnb_: dict[str, np.ndarray] | None = None
        self._train_lane_labels_: np.ndarray | None = None

    def _check_fitted(self) -> None:
        if self.network_ is None or self.r_g_ is None or self.sbar_ is None:
            raise RuntimeError("RAPIDModel has not been fitted yet. Call .fit(...) or .from_pretrained(...) first.")

    def fit(
        self,
        counts: sp.spmatrix | np.ndarray | None = None,
        molecules: MoleculeTable | None = None,
        gene_names: Sequence[str] | None = None,
        dictionary: str | DetectionDictionary | None = None,
        relative_depth: float | None = None,
        sequencing_saturation: float | None = None,
        lane_labels: Sequence[str] | np.ndarray | None = None,
        lane_relative_depths: dict[str, float] | None = None,
        n_bootstrap_rg: int = 10,
        val_fraction: float = 0.10,
        calibrate: bool = True,
        calib_samples: int = 100,
        verbose: bool = False,
    ) -> RAPIDModel:
        """Fit read-aware or count-only RAPID strictly on observed low-depth data.

        When ``lane_labels`` is supplied across biological groups sequenced in separate
        runs or lanes of unequal depth, RAPID fits lane-specific detection probabilities
        ``r_{g,l}`` (with optional molecule-bootstrap replicates ``r_{g,l}^{(j)}``) while
        training a single shared neural prior across all cells (Methods, Equation 7).
        """
        t0 = time.time()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.lane_names_ = None
        self.lane_r_g_ = None
        self.lane_r_g_boot_ = None
        self.lane_p_hat_ = None
        self.lane_m_ztnb_ = None
        self.lane_phi_ztnb_ = None
        self._train_lane_labels_ = None

        if molecules is not None:
            y_csr = (
                molecules.to_csr()
                if counts is None
                else (counts.tocsr().astype(np.int32) if sp.issparse(counts) else sp.csr_matrix(counts, dtype=np.int32))
            )
            n_cells, G = y_csr.shape
            self.n_genes_ = G
            self.gene_names_ = list(molecules.gene_names) if gene_names is None else [str(g) for g in gene_names]
            self.gene_ids_ = list(molecules.gene_ids)

            perm = rng.permutation(n_cells)
            n_val = min(max(int(round(val_fraction * n_cells)), 16), max(n_cells // 3, 1))
            val_rows = np.sort(perm[:n_val])
            fit_rows = np.sort(perm[n_val:]) if n_cells > n_val else np.arange(n_cells)
            is_fit_cell = np.zeros(n_cells, dtype=bool)
            is_fit_cell[fit_rows] = True

            mol_row = molecules.mol_cell.astype(np.int32)
            mol_pos = molecules.mol_gene.astype(np.int32)
            mol_k = molecules.mol_reads.astype(np.int32)
            mf = is_fit_cell[mol_row]

            fit_res = fit_ztnb_trend(
                mol_pos[mf],
                mol_k[mf],
                G,
                p=float(relative_depth) if relative_depth is not None else None,
            )
            r_g = np.asarray(fit_res["r_g"], dtype=np.float64)
            ysum = np.asarray(y_csr[fit_rows].sum(axis=0)).ravel().astype(np.float64)
            p_hat = (
                float(relative_depth)
                if relative_depth is not None
                else estimate_self_consistent_p_cap(ysum, r_g, fit_res=fit_res)
            )
            kt, amp_bin, _ = cond_kdist(mol_pos[mf], mol_k[mf], G)

            self.m_ztnb_ = np.asarray(fit_res["m"], dtype=np.float64)
            self.phi_ztnb_ = np.asarray(fit_res["phi"], dtype=np.float64)
            self.mu_ztnb_ = (
                np.asarray(fit_res["mu"], dtype=np.float64)
                if fit_res["mu"] is not None
                else self.m_ztnb_ / max(p_hat, 1e-4)
            )
            self.mode_ = "molecule_target_p" if relative_depth is not None else "molecule_blind_capture"
            tau_inflation = 1.0

            if lane_labels is not None:
                lanes_arr = np.asarray(lane_labels).astype(str)
                if len(lanes_arr) != n_cells:
                    raise ValueError(f"lane_labels length ({len(lanes_arr)}) must equal n_cells ({n_cells}).")
                self._train_lane_labels_ = lanes_arr
                uniq_lanes = sorted(np.unique(lanes_arr))
                self.lane_names_ = uniq_lanes
                self.lane_r_g_ = {}
                self.lane_r_g_boot_ = {}
                self.lane_p_hat_ = {}
                self.lane_m_ztnb_ = {}
                self.lane_phi_ztnb_ = {}
                lane_kts_list = []
                s_vec_lanes = np.zeros(G, dtype=np.float64)
                rng_boot = np.random.default_rng(self.seed + 7919)

                for lname in uniq_lanes:
                    l_cell_mask = is_fit_cell & (lanes_arr == lname)
                    if not np.any(l_cell_mask):
                        l_cell_mask = lanes_arr == lname
                    mf_l = l_cell_mask[mol_row]
                    p_l_arg = (
                        float(lane_relative_depths[lname])
                        if (lane_relative_depths is not None and lname in lane_relative_depths)
                        else (float(relative_depth) if relative_depth is not None else None)
                    )
                    fit_l = fit_ztnb_trend(mol_pos[mf_l], mol_k[mf_l], G, p=p_l_arg)
                    rg_l = np.asarray(fit_l["r_g"], dtype=np.float64)
                    ysum_l = np.asarray(y_csr[l_cell_mask].sum(axis=0)).ravel().astype(np.float64)
                    phat_l = p_l_arg if p_l_arg is not None else estimate_self_consistent_p_cap(ysum_l, rg_l, fit_res=fit_l)
                    kt_l, _, _ = cond_kdist(mol_pos[mf_l], mol_k[mf_l], G)

                    self.lane_r_g_[lname] = rg_l
                    self.lane_p_hat_[lname] = float(phat_l)
                    self.lane_m_ztnb_[lname] = np.asarray(fit_l["m"], dtype=np.float64)
                    self.lane_phi_ztnb_[lname] = np.asarray(fit_l["phi"], dtype=np.float64)
                    lane_kts_list.append(kt_l)
                    s_vec_lanes += np.maximum(ysum_l / np.maximum(rg_l, 1e-4), 0.0)

                    if n_bootstrap_rg > 0 and int(mf_l.sum()) > 0:
                        mp_l = mol_pos[mf_l]
                        mk_l = mol_k[mf_l]
                        boots = np.empty((int(n_bootstrap_rg), G), dtype=np.float64)
                        for b_idx in range(int(n_bootstrap_rg)):
                            w_b = rng_boot.poisson(1.0, size=len(mp_l))
                            keep_b = w_b > 0
                            if np.any(keep_b):
                                fb = fit_ztnb_trend(
                                    np.repeat(mp_l[keep_b], w_b[keep_b]),
                                    np.repeat(mk_l[keep_b], w_b[keep_b]),
                                    G,
                                    p=p_l_arg,
                                )
                                boots[b_idx] = np.asarray(fb["r_g"], dtype=np.float64)
                            else:
                                boots[b_idx] = rg_l
                        self.lane_r_g_boot_[lname] = boots
                    else:
                        self.lane_r_g_boot_[lname] = rg_l[None, :]
                self.mode_ = f"{self.mode_}_multilane"
        else:
            if counts is None:
                raise ValueError("Either `counts` or `molecules` must be provided to RAPIDModel.fit().")
            y_csr = counts.tocsr().astype(np.int32) if sp.issparse(counts) else sp.csr_matrix(counts, dtype=np.int32)
            n_cells, G = y_csr.shape
            self.n_genes_ = G
            self.gene_names_ = [str(g) for g in gene_names] if gene_names is not None else [f"Gene_{j}" for j in range(G)]
            self.gene_ids_ = list(self.gene_names_)

            perm = rng.permutation(n_cells)
            n_val = min(max(int(round(val_fraction * n_cells)), 16), max(n_cells // 3, 1))
            val_rows = np.sort(perm[:n_val])
            fit_rows = np.sort(perm[n_val:]) if n_cells > n_val else np.arange(n_cells)

            dict_obj = (
                dictionary
                if isinstance(dictionary, DetectionDictionary)
                else load_dictionary(dictionary or "human_pbmc")
            )
            mu_vec, phi_vec, _ = dict_obj.match_genes(self.gene_names_)
            ysum = np.asarray(y_csr[fit_rows].sum(axis=0)).ravel().astype(np.float64)
            u_obs = float(np.asarray(y_csr[fit_rows].sum(axis=1)).mean())

            if relative_depth is not None:
                p_hat = float(np.clip(relative_depth, 0.02, 1.0))
                rg_raw = retention_ztnb(mu_vec, phi_vec, p_hat)
                anchor_tag = "explicit_p"
            elif sequencing_saturation is not None:
                p_hat, rg_raw, _, _ = solve_p_from_saturation(mu_vec, phi_vec, ysum, float(sequencing_saturation))
                anchor_tag = "exact_S_to_R"
            else:
                p_hat, rg_raw, _, _ = solve_p_from_umi_ratio(
                    mu_vec, phi_vec, ysum, u_obs, dict_obj.effective_u_ref(self.gene_names_)
                )
                anchor_tag = "umi_ratio"

            obs_nz = np.asarray((y_csr[fit_rows] > 0).mean(axis=0)).ravel().astype(np.float64)
            r_g, w_conc, rho_0, tau_inflation = apply_zero_concordance_guard(
                obs_nz, rg_raw, dict_obj.prevalence, self.gene_names_
            )
            self.concordance_rho0_ = rho_0
            self.concordance_weight_ = w_conc
            self.mu_ztnb_ = mu_vec
            self.phi_ztnb_ = phi_vec
            self.m_ztnb_ = p_hat * mu_vec
            self.mode_ = f"rapid_dict_{anchor_tag}"

            # Sample per-UMI read multiplicities from exact dictionary ZTNB(p_hat * mu_g, phi_g)
            # and evaluate analytical ZTNB conditional secondary retention (Equation 2)
            y_coo = y_csr.tocoo()
            mr = np.repeat(y_coo.row.astype(np.int32), y_coo.data)
            mg = np.repeat(y_coo.col.astype(np.int32), y_coo.data)
            order = np.lexsort((mg, mr))
            mol_row = mr[order]
            mol_pos = mg[order]
            m_dict = np.maximum(p_hat * mu_vec, 1e-4)
            mol_k = sample_ztnb_molecules(m_dict, phi_vec, mol_pos, rng)
            kt, amp_bin = ztnb_kdist_analytical(m_dict, phi_vec)

        if self.lane_names_ is not None and self.lane_r_g_ is not None:
            s_vec = np.maximum(s_vec_lanes, 1e-8)
        else:
            s_vec = np.maximum(ysum / np.maximum(r_g, 1e-4), 1e-8)
        sbar = s_vec / s_vec.sum()

        self.r_g_ = r_g.astype(np.float64)
        self.p_hat_ = float(p_hat)
        self.sbar_ = sbar.astype(np.float64)
        self.amp_bin_ = amp_bin.astype(np.int64)
        self.k_tilde_shallow_ = kt.astype(np.float64)
        self._train_counts_csr = y_csr

        # Build held-out secondary subsampling validation pair (Y'_val -> Y_val at q* = 0.5)
        is_val = np.zeros(n_cells, dtype=bool)
        is_val[val_rows] = True
        vm = is_val[mol_row]
        rng_val = np.random.default_rng(self.seed + 1)
        kp_val = rng_val.binomial(mol_k[vm], Q_STAR).astype(np.int32)
        vmap = np.full(n_cells, -1, dtype=np.int32)
        vmap[val_rows] = np.arange(len(val_rows), dtype=np.int32)
        kv = kp_val > 0
        yp_val_csr = sp.csr_matrix(
            (np.ones(int(kv.sum()), dtype=np.int32), (vmap[mol_row[vm][kv]], mol_pos[vm][kv])),
            shape=(len(val_rows), G),
            dtype=np.int32,
        )
        yp_val_csr.sum_duplicates()

        dev = self.device
        y_fit_t = torch.tensor(y_csr[fit_rows].toarray(), dtype=torch.float32, device=dev)
        y_val_t = torch.tensor(y_csr[val_rows].toarray(), dtype=torch.float32, device=dev)
        yp_val_t = torch.tensor(yp_val_csr.toarray(), dtype=torch.float32, device=dev)
        r_t = torch.tensor(self.r_g_, dtype=torch.float32, device=dev)
        sbar_t = torch.tensor(self.sbar_, dtype=torch.float64, device=dev)
        kts_t = torch.tensor(self.k_tilde_shallow_, dtype=torch.float64, device=dev)
        rc_star_t = cond_retention_torch(kts_t, torch.tensor([Q_STAR], device=dev))[0].float()

        has_lanes = (
            self.lane_names_ is not None
            and self.lane_r_g_ is not None
            and self.lane_p_hat_ is not None
            and self._train_lane_labels_ is not None
        )
        if has_lanes:
            assert self.lane_names_ is not None and self.lane_r_g_ is not None and self.lane_p_hat_ is not None
            lane_to_idx = {ln: ix for ix, ln in enumerate(self.lane_names_)}
            fit_lane_idx_t = torch.tensor(
                [lane_to_idx[ln] for ln in self._train_lane_labels_[fit_rows]], dtype=torch.long, device=dev
            )
            r_lanes_t = torch.tensor(
                np.stack([self.lane_r_g_[ln] for ln in self.lane_names_]), dtype=torch.float32, device=dev
            )
            p_lanes_t = torch.tensor(
                [self.lane_p_hat_[ln] for ln in self.lane_names_], dtype=torch.float32, device=dev
            )
            kts_lanes_t = [torch.tensor(kt_l, dtype=torch.float64, device=dev) for kt_l in lane_kts_list]

        dil = ShallowDiluter(mol_row, mol_pos, mol_k, fit_rows, n_cells, G, dev, seed=self.seed)

        if self.backbone == "mlp":
            net: torch.nn.Module = RapidMLP(
                G,
                latent=self.latent_dim,
                width=self.hidden_width,
                layers=self.n_layers,
                theta_eb=True,
                enc_ctx="p",
            ).to(dev)
            sir = False
            betas = (0.9, 0.999)
        else:
            prog = nmf_program_logw(y_csr[fit_rows], n_tokens=16, seed=self.seed)
            net = RapidPerceiver(G, n_tokens=16, token_dim=8, program_logw=prog, theta_eb=True, enc_ctx="Lp").to(dev)
            net.output_bias_init(torch.log(torch.tensor(self.sbar_, dtype=torch.float32)).clamp(min=-30.0))
            sir = True
            betas = (0.9, 0.95)

        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, betas=betas, weight_decay=self.weight_decay)
        n_fit = len(fit_rows)
        batch_sz = min(self.batch_size, max(n_fit, 1))
        steps_per_epoch = max((n_fit + batch_sz - 1) // batch_sz, 1)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.max_epochs * steps_per_epoch, 1))
        gen = torch.Generator(device=dev)
        gen.manual_seed(self.seed + 1)
        use_amp = self.backbone == "perceiver" and dev.type == "cuda"

        log_q_lo, log_q_hi = math.log(self.q_range[0]), math.log(self.q_range[1])
        best_crps = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        bad_epochs = 0
        self.history_ = []

        for ep in range(self.max_epochs):
            net.train()
            perm_t = torch.randperm(n_fit, generator=gen, device=dev)
            ep_loss = 0.0
            for i in range(0, n_fit, batch_sz):
                rows = perm_t[i : i + batch_sz]
                y_b = y_fit_t[rows]
                u_rand = torch.rand(len(rows), generator=gen, device=dev)
                q = torch.exp(log_q_lo + u_rand * (log_q_hi - log_q_lo))
                yp = dil.sample(rows, q)
                if has_lanes:
                    l_rows = fit_lane_idx_t[rows]
                    r_row = r_lanes_t[l_rows]
                    p_row = p_lanes_t[l_rows]
                    rc = torch.empty((len(rows), G), dtype=torch.float32, device=dev)
                    for lid in range(len(kts_lanes_t)):
                        m_lid = l_rows == lid
                        if torch.any(m_lid):
                            rc[m_lid] = cond_retention_torch(kts_lanes_t[lid], q[m_lid]).float()
                    denom_b = ((r_row * rc).double() @ sbar_t).float().clamp(min=1e-8)
                    L_b = torch.clamp(yp.sum(dim=1) / denom_b, min=1.0)
                    pctx_b = torch.log(torch.clamp(p_row * q, min=1e-5))
                    log_r_prior = torch.log(torch.clamp(r_row, min=1e-6))
                else:
                    rc = cond_retention_torch(kts_t, q).float()
                    denom_b = ((r_t[None, :] * rc).double() @ sbar_t).float().clamp(min=1e-8)
                    L_b = torch.clamp(yp.sum(dim=1) / denom_b, min=1.0)
                    pctx_b = torch.log(torch.clamp(self.p_hat_ * q, min=1e-5))
                    log_r_prior = torch.log(torch.clamp(r_t, min=1e-6))

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = net(yp, pctx_b, torch.log(L_b))
                nll = delta_nb_nll(
                    y_b - yp,
                    yp,
                    out["log_m"].float() + log_r_prior,
                    out["log_theta"].float(),
                    rc,
                ).sum(dim=1)
                loss_vec = nll + self.beta_kl * gaussian_kl(out["mu"].float(), out["logvar"].float())
                if out["h_theta"] is not None and self.lambda_theta > 0:
                    loss_vec = loss_vec + self.lambda_theta * (out["h_theta"].float() ** 2).sum(dim=1)
                loss = loss_vec.mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.backbone == "perceiver":
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item()) * len(rows)

            net.eval()
            eval_bs = 8 if sir else min(64, max(len(yp_val_t), 1))
            val_crps = _blind_crps(
                net, yp_val_t, y_val_t, self.p_hat_, r_t, rc_star_t, sbar_t, sir=sir, n_samples=64, batch_size=eval_bs
            )
            rec = dict(epoch=float(ep), train_loss=ep_loss / n_fit, val_blind_crps=val_crps, sec=time.time() - t0)
            self.history_.append(rec)
            if verbose and (ep % 10 == 0 or ep == self.max_epochs - 1):
                print(
                    f"[RAPID] epoch={ep:03d} train_loss={rec['train_loss']:.2f} val_crps={val_crps:.5f} ({rec['sec']:.1f}s)"
                )

            if val_crps < best_crps:
                best_crps = val_crps
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        net.eval()
        self.network_ = net

        # 60-stratum two-depth temperature calibration (without accessing deeper data)
        u_bounds_apply = np.quantile(np.asarray(y_csr[val_rows].sum(axis=1)).ravel().astype(np.float64), [0.2, 0.4, 0.6, 0.8])
        self.u_bounds_ = u_bounds_apply
        if calibrate:
            u_bounds_fit = np.quantile(yp_val_t.sum(dim=1).cpu().numpy().astype(np.float64), [0.2, 0.4, 0.6, 0.8])
            min_ent = min(MIN_ENTRIES_PER_STRATUM, max(int(yp_val_t.numel()) // 30, 20))
            cal_head = CalibHead("fit", self.amp_bin_, u_bounds_fit, dev, min_entries=min_ent)
            r_obs_cal = r_t * rc_star_t
            denom_cal = float((r_obs_cal.double() * sbar_t).sum().item())
            lp_cal = float(np.log(max(self.p_hat_ * Q_STAR, 1e-5)))
            cal_bs = 8 if sir else 64
            for i in range(0, len(yp_val_t), cal_bs):
                yb = yp_val_t[i : i + cal_bs]
                Lb = torch.clamp(yb.sum(dim=1) / max(denom_cal, 1e-8), min=1.0)
                _predict_batch_samples(
                    net,
                    yb,
                    torch.full((len(yb),), lp_cal, device=dev),
                    Lb,
                    r_obs_cal,
                    rc_star_t,
                    torch.log(torch.clamp(r_t, min=1e-6)),
                    calib_samples,
                    sir=sir,
                    head=cal_head,
                    head_args=(yb, y_val_t[i : i + cal_bs]),
                )
            tau_fit = cal_head.acc.fit()["tau"]
            if tau_inflation > 1.0001:
                tau_fit = np.clip(tau_fit * tau_inflation, 0.5, 4.5)
            self.tau_ = tau_fit.astype(np.float64)
        else:
            self.tau_ = np.ones(60, dtype=np.float64)

        return self

    def _prepare_eval_matrix(self, counts: sp.spmatrix | np.ndarray | None) -> np.ndarray:
        self._check_fitted()
        if counts is None:
            if self._train_counts_csr is None:
                raise ValueError("`counts` must be passed when the model was loaded without training counts.")
            return self._train_counts_csr.toarray().astype(np.float32)
        if sp.issparse(counts):
            return counts.toarray().astype(np.float32)
        return np.asarray(counts, dtype=np.float32)

    def _resolve_eval_lanes(
        self, n_rows: int, lane_labels: Sequence[str] | np.ndarray | None
    ) -> np.ndarray | None:
        if lane_labels is not None:
            arr = np.asarray(lane_labels).astype(str)
            if len(arr) != n_rows:
                raise ValueError(f"lane_labels length ({len(arr)}) must match n_cells ({n_rows}).")
            return arr
        if self._train_lane_labels_ is not None and len(self._train_lane_labels_) == n_rows:
            return self._train_lane_labels_
        return None

    def _batch_posterior_draws(
        self,
        yb: torch.Tensor,
        batch_lanes: np.ndarray | None,
        n_samples: int,
        head: CalibHead | None,
        bootstrap_rg: bool = True,
        return_rates: bool = False,
    ) -> torch.Tensor:
        assert self.network_ is not None and self.r_g_ is not None and self.sbar_ is not None
        dev = self.device
        sir = isinstance(self.network_, RapidPerceiver)
        zero_scale = torch.zeros((), device=dev)

        if (
            batch_lanes is not None
            and self.lane_r_g_ is not None
            and self.lane_p_hat_ is not None
        ):
            B, G = yb.shape
            r_pt = np.stack([self.lane_r_g_[ln] for ln in batch_lanes])
            denom_vec = torch.tensor(r_pt @ self.sbar_, dtype=torch.float32, device=dev).clamp(min=1e-8)
            Lb = torch.clamp(yb.sum(dim=1) / denom_vec, min=1.0)
            lp_vec = torch.tensor(
                [np.log(max(self.lane_p_hat_[ln], 1e-5)) for ln in batch_lanes],
                dtype=torch.float32,
                device=dev,
            )
            r_obs_t = torch.tensor(r_pt, dtype=torch.float32, device=dev)
            if bootstrap_rg and self.lane_r_g_boot_ is not None:
                r_draw = np.empty((n_samples, B, G), dtype=np.float32)
                for c_ix, ln in enumerate(batch_lanes):
                    bpool = self.lane_r_g_boot_[ln]
                    for j in range(n_samples):
                        r_draw[j, c_ix] = bpool[j % len(bpool)]
                r_cond_t = torch.tensor(r_draw, dtype=torch.float32, device=dev)
            else:
                r_cond_t = r_obs_t[None, :, :]
            return _predict_batch_samples(
                self.network_,
                yb,
                lp_vec,
                Lb,
                r_obs_t,
                r_cond_t,
                zero_scale,
                n_samples,
                sir=sir,
                head=head,
                head_args=(yb, None),
                return_rates=return_rates,
            )

        r_t = torch.tensor(self.r_g_, dtype=torch.float32, device=dev)
        denom = float(np.sum(self.r_g_ * self.sbar_))
        Lb = torch.clamp(yb.sum(dim=1) / max(denom, 1e-8), min=1.0)
        lp_vec = torch.full((len(yb),), float(np.log(max(self.p_hat_, 1e-5))), device=dev)
        return _predict_batch_samples(
            self.network_,
            yb,
            lp_vec,
            Lb,
            r_t,
            r_t,
            zero_scale,
            n_samples,
            sir=sir,
            head=head,
            head_args=(yb, None),
            return_rates=return_rates,
        )

    @torch.no_grad()
    def sample_posterior(
        self,
        counts: sp.spmatrix | np.ndarray | None = None,
        n_samples: int = 10,
        calibrated: bool = True,
        lane_labels: Sequence[str] | np.ndarray | None = None,
        bootstrap_rg: bool = True,
        batch_size: int = 128,
        seed: int = 2026,
    ) -> np.ndarray:
        """Draw ``M = n_samples`` calibrated full-depth integer count matrices ``(M, N, G) >= Y``."""
        self._check_fitted()
        assert self.network_ is not None and self.r_g_ is not None and self.sbar_ is not None
        y_np = self._prepare_eval_matrix(counts)
        lanes = self._resolve_eval_lanes(len(y_np), lane_labels)
        dev = self.device
        torch.manual_seed(seed)
        sir = isinstance(self.network_, RapidPerceiver)
        bs = min(batch_size, 16) if sir else batch_size

        head = None
        if calibrated and self.tau_ is not None and self.amp_bin_ is not None and self.u_bounds_ is not None:
            head = CalibHead("apply", self.amp_bin_, self.u_bounds_, dev, tau=self.tau_)

        n, G = y_np.shape
        out = np.empty((n_samples, n, G), dtype=np.int32)
        for i in range(0, n, bs):
            yb = torch.tensor(y_np[i : i + bs], dtype=torch.float32, device=dev)
            bl = lanes[i : i + len(yb)] if lanes is not None else None
            smp = self._batch_posterior_draws(yb, bl, n_samples, head=head, bootstrap_rg=bootstrap_rg)
            out[:, i : i + len(yb), :] = smp.cpu().numpy().astype(np.int32)
        return out

    @torch.no_grad()
    def streaming_de(
        self,
        labels: Sequence[str] | np.ndarray,
        counts: sp.spmatrix | np.ndarray | None = None,
        group1: str | None = None,
        reference: str = "rest",
        n_samples: int = 10,
        calibrated: bool = True,
        lane_labels: Sequence[str] | np.ndarray | None = None,
        bootstrap_rg: bool = True,
        include_raw_comparison: bool = True,
        batch_size: int = 512,
        seed: int = 2026,
    ):
        """Run M-draw Barnard-Rubin Welch DE in O(batch_size * G) memory via streaming
        Chan-Golub-LeVeque sufficient statistics without allocating an (M, N, G) tensor.
        """
        self._check_fitted()
        assert self.network_ is not None and self.r_g_ is not None and self.sbar_ is not None
        if counts is None:
            if self._train_counts_csr is None:
                raise ValueError("`counts` must be passed when the model was loaded without training counts.")
            y_src: sp.spmatrix | np.ndarray = self._train_counts_csr
        else:
            y_src = counts

        n_cells, G = y_src.shape
        lbl_arr = np.asarray(labels).astype(str)
        if len(lbl_arr) != n_cells:
            raise ValueError(f"labels length ({len(lbl_arr)}) must match n_cells ({n_cells}).")
        lanes = self._resolve_eval_lanes(n_cells, lane_labels)

        dev = self.device
        torch.manual_seed(seed)
        sir = isinstance(self.network_, RapidPerceiver)
        bs = min(batch_size, 16) if sir else batch_size

        head = None
        if calibrated and self.tau_ is not None and self.amp_bin_ is not None and self.u_bounds_ is not None:
            head = CalibHead("apply", self.amp_bin_, self.u_bounds_, dev, tau=self.tau_)

        acc = ChanGolubWelchAccumulator(n_samples, G, track_raw=include_raw_comparison)
        for i in range(0, n_cells, bs):
            chunk = y_src[i : i + bs]
            yb_np = chunk.toarray().astype(np.float32) if sp.issparse(chunk) else np.asarray(chunk, dtype=np.float32)
            yb = torch.tensor(yb_np, dtype=torch.float32, device=dev)
            bl = lanes[i : i + len(yb)] if lanes is not None else None
            smp = self._batch_posterior_draws(yb, bl, n_samples, head=head, bootstrap_rg=bootstrap_rg)
            acc.update(smp.cpu().numpy(), lbl_arr[i : i + len(yb)], batch_raw=yb_np if include_raw_comparison else None)

        return acc.finalize(gene_names=self.gene_names_, group1=group1, reference=reference)

    @torch.no_grad()
    def sample_latent_rates(
        self,
        counts: sp.spmatrix | np.ndarray | None = None,
        n_samples: int = 10,
        calibrated: bool = True,
        batch_size: int = 128,
        seed: int = 2026,
    ) -> np.ndarray:
        """Draw continuous latent Gamma expression rates ``lambda | y`` of shape ``(M, N, G)``
        (Equation 3, used for smRNA FISH pre-capture distribution comparisons).
        """
        self._check_fitted()
        assert self.network_ is not None and self.r_g_ is not None and self.sbar_ is not None
        y_np = self._prepare_eval_matrix(counts)
        dev = self.device
        torch.manual_seed(seed)

        r_t = torch.tensor(self.r_g_, dtype=torch.float32, device=dev)
        denom = float(np.sum(self.r_g_ * self.sbar_))
        sir = isinstance(self.network_, RapidPerceiver)
        bs = min(batch_size, 16) if sir else batch_size

        head = None
        if calibrated and self.tau_ is not None and self.amp_bin_ is not None and self.u_bounds_ is not None:
            head = CalibHead("apply", self.amp_bin_, self.u_bounds_, dev, tau=self.tau_)

        n, G = y_np.shape
        out = np.empty((n_samples, n, G), dtype=np.float32)
        lp_val = float(np.log(max(self.p_hat_, 1e-5)))
        zero_scale = torch.zeros((), device=dev)
        for i in range(0, n, bs):
            yb = torch.tensor(y_np[i : i + bs], dtype=torch.float32, device=dev)
            Lb = torch.clamp(yb.sum(dim=1) / max(denom, 1e-8), min=1.0)
            rates = _predict_batch_samples(
                self.network_,
                yb,
                torch.full((len(yb),), lp_val, device=dev),
                Lb,
                r_t,
                r_t,
                zero_scale,
                n_samples,
                sir=sir,
                head=head,
                head_args=(yb, None),
                return_rates=True,
            )
            out[:, i : i + len(yb), :] = rates.cpu().numpy().astype(np.float32)
        return out

    @torch.no_grad()
    def posterior_mean(
        self,
        counts: sp.spmatrix | np.ndarray | None = None,
        n_latent_mc: int = 16,
        lane_labels: Sequence[str] | np.ndarray | None = None,
        batch_size: int = 256,
        seed: int = 2026,
    ) -> np.ndarray:
        """Compute closed-form posterior expectation E[x | y] (Equation 5) averaged over z ~ q_phi."""
        self._check_fitted()
        assert self.network_ is not None and self.r_g_ is not None and self.sbar_ is not None
        y_np = self._prepare_eval_matrix(counts)
        lanes = self._resolve_eval_lanes(len(y_np), lane_labels)
        dev = self.device
        torch.manual_seed(seed)

        r_t_global = torch.tensor(self.r_g_, dtype=torch.float32, device=dev)
        denom_global = float(np.sum(self.r_g_ * self.sbar_))
        lp_global = float(np.log(max(self.p_hat_, 1e-5)))
        n, G = y_np.shape
        out = np.empty((n, G), dtype=np.float32)
        for i in range(0, n, batch_size):
            yb = torch.tensor(y_np[i : i + batch_size], dtype=torch.float32, device=dev)
            if lanes is not None and self.lane_r_g_ is not None and self.lane_p_hat_ is not None:
                bl = lanes[i : i + len(yb)]
                r_pt = np.stack([self.lane_r_g_[ln] for ln in bl])
                Lb = torch.clamp(
                    yb.sum(dim=1) / torch.tensor(r_pt @ self.sbar_, dtype=torch.float32, device=dev).clamp(min=1e-8),
                    min=1.0,
                )
                lp_vec = torch.tensor(
                    [np.log(max(self.lane_p_hat_[ln], 1e-5)) for ln in bl], dtype=torch.float32, device=dev
                )
                r_use = torch.tensor(r_pt, dtype=torch.float32, device=dev)[None]
            else:
                Lb = torch.clamp(yb.sum(dim=1) / max(denom_global, 1e-8), min=1.0)
                lp_vec = torch.full((len(yb),), lp_global, device=dev)
                r_use = r_t_global
            mu, logvar = self.network_.encode(yb, lp_vec, torch.log(Lb))
            std = torch.exp(0.5 * logvar)
            z = mu[None] + std[None] * torch.randn((n_latent_mc,) + mu.shape, device=dev)
            lm, lt, _ = self.network_.decode(z, torch.log(Lb)[None].expand(n_latent_mc, len(yb)))
            pm = posterior_mean_exact(torch.exp(lm.float()), torch.exp(lt.float()), yb[None], r_use).mean(dim=0)
            out[i : i + len(yb)] = pm.cpu().numpy().astype(np.float32)
        return out

    @torch.no_grad()
    def library_zero_prob(
        self,
        counts: sp.spmatrix | np.ndarray | None = None,
        n_latent_mc: int = 16,
        calibrated: bool = True,
        lane_labels: Sequence[str] | np.ndarray | None = None,
        batch_size: int = 256,
        seed: int = 2026,
    ) -> np.ndarray:
        """Compute closed-form posterior target-zero probability pi_0 = P(x = 0 | y) (Equation 8)."""
        self._check_fitted()
        assert self.network_ is not None and self.r_g_ is not None and self.sbar_ is not None
        y_np = self._prepare_eval_matrix(counts)
        lanes = self._resolve_eval_lanes(len(y_np), lane_labels)
        dev = self.device
        torch.manual_seed(seed)

        r_t_global = torch.tensor(self.r_g_, dtype=torch.float32, device=dev)
        denom_global = float(np.sum(self.r_g_ * self.sbar_))
        lp_global = float(np.log(max(self.p_hat_, 1e-5)))
        head = None
        if calibrated and self.tau_ is not None and self.amp_bin_ is not None and self.u_bounds_ is not None:
            head = CalibHead("apply", self.amp_bin_, self.u_bounds_, dev, tau=self.tau_)

        n, G = y_np.shape
        out = np.empty((n, G), dtype=np.float32)
        for i in range(0, n, batch_size):
            yb = torch.tensor(y_np[i : i + batch_size], dtype=torch.float32, device=dev)
            if lanes is not None and self.lane_r_g_ is not None and self.lane_p_hat_ is not None:
                bl = lanes[i : i + len(yb)]
                r_pt = np.stack([self.lane_r_g_[ln] for ln in bl])
                Lb = torch.clamp(
                    yb.sum(dim=1) / torch.tensor(r_pt @ self.sbar_, dtype=torch.float32, device=dev).clamp(min=1e-8),
                    min=1.0,
                )
                lp_vec = torch.tensor(
                    [np.log(max(self.lane_p_hat_[ln], 1e-5)) for ln in bl], dtype=torch.float32, device=dev
                )
                r_use = torch.tensor(r_pt, dtype=torch.float32, device=dev)[None]
            else:
                Lb = torch.clamp(yb.sum(dim=1) / max(denom_global, 1e-8), min=1.0)
                lp_vec = torch.full((len(yb),), lp_global, device=dev)
                r_use = r_t_global
            mu, logvar = self.network_.encode(yb, lp_vec, torch.log(Lb))
            std = torch.exp(0.5 * logvar)
            z = mu[None] + std[None] * torch.randn((n_latent_mc,) + mu.shape, device=dev)
            lm, lt, _ = self.network_.decode(z, torch.log(Lb)[None].expand(n_latent_mc, len(yb)))
            tau_mat = head.stratum_tau_matrix(yb)[None] if head is not None else 1.0
            pi0 = library_zero_probability(torch.exp(lm.float()), torch.exp(lt.float()), yb[None], r_use, tau=tau_mat).mean(dim=0)
            out[i : i + len(yb)] = pi0.cpu().numpy().astype(np.float32)
        return out

    def predict_cumulative_counts(
        self,
        fold_multiplier: float,
        counts: sp.spmatrix | np.ndarray | None = None,
        n_samples: int = 10,
        lane_labels: Sequence[str] | np.ndarray | None = None,
        seed: int = 2026,
    ) -> np.ndarray:
        """Predict nested cumulative resequencing counts Y(p') at ``fold_multiplier >= 1.0`` (Equation 9)."""
        self._check_fitted()
        if fold_multiplier < 1.0:
            raise ValueError(f"fold_multiplier must be >= 1.0, got {fold_multiplier}")
        y_np = self._prepare_eval_matrix(counts).astype(np.int32)
        if fold_multiplier == 1.0:
            return np.repeat(y_np[None, :, :], n_samples, axis=0)
        assert self.r_g_ is not None and self.m_ztnb_ is not None and self.phi_ztnb_ is not None
        lanes = self._resolve_eval_lanes(len(y_np), lane_labels)
        x_draws = self.sample_posterior(counts=y_np, n_samples=n_samples, lane_labels=lanes, seed=seed)

        is_finite_target = self.mode_.startswith("molecule_target_p") or self.mode_.startswith("rapid_dict_")
        if (
            lanes is not None
            and self.lane_r_g_ is not None
            and self.lane_p_hat_ is not None
            and self.lane_m_ztnb_ is not None
            and self.lane_phi_ztnb_ is not None
        ):
            r_p_by_lane: dict[str, np.ndarray] = {}
            r_pp_by_lane: dict[str, np.ndarray] = {}
            for ln in np.unique(lanes):
                rp_l = self.lane_r_g_[ln]
                m_l = self.lane_m_ztnb_[ln]
                phi_l = self.lane_phi_ztnb_[ln]
                p_l = float(self.lane_p_hat_[ln])
                if is_finite_target:
                    p_prime_l = min(p_l * float(fold_multiplier), 1.0)
                    if p_prime_l >= 1.0 - 1e-9 or p_l >= 1.0 - 1e-9:
                        rpp_l = np.ones_like(rp_l)
                    else:
                        mu_l = m_l / max(p_l, 1e-6)
                        r_raw_p = retention_ztnb(mu_l, phi_l, p_l)
                        r_raw_pp = retention_ztnb(mu_l, phi_l, p_prime_l)
                        frac = np.clip((r_raw_pp - r_raw_p) / np.maximum(1.0 - r_raw_p, 1e-12), 0.0, 1.0)
                        rpp_l = rp_l + frac * (1.0 - rp_l)
                else:
                    m_prime_l = float(fold_multiplier) * m_l
                    rpp_l = np.clip(1.0 - np.power(1.0 + m_prime_l / phi_l, -phi_l), rp_l, 0.99999)
                r_p_by_lane[ln] = rp_l
                r_pp_by_lane[ln] = np.maximum(rpp_l, rp_l)
            r_p_mat = np.stack([r_p_by_lane[ln] for ln in lanes])
            r_pp_mat = np.stack([r_pp_by_lane[ln] for ln in lanes])
            if np.all(r_pp_mat >= 1.0 - 1e-12):
                return x_draws
            return sample_cumulative_resequencing(x_draws, y_np, r_p_mat, r_pp_mat, seed=seed + 17)

        r_p = self.r_g_
        if is_finite_target and self.mu_ztnb_ is not None:
            p_prime = min(self.p_hat_ * float(fold_multiplier), 1.0)
            if p_prime >= 1.0 - 1e-9 or self.p_hat_ >= 1.0 - 1e-9:
                return x_draws
            r_raw_p = retention_ztnb(self.mu_ztnb_, self.phi_ztnb_, self.p_hat_)
            r_raw_pp = retention_ztnb(self.mu_ztnb_, self.phi_ztnb_, p_prime)
            frac = np.clip((r_raw_pp - r_raw_p) / np.maximum(1.0 - r_raw_p, 1e-12), 0.0, 1.0)
            r_pp = r_p + frac * (1.0 - r_p)
        else:
            m_prime = float(fold_multiplier) * self.m_ztnb_
            r_pp = np.clip(1.0 - np.power(1.0 + m_prime / self.phi_ztnb_, -self.phi_ztnb_), r_p, 0.99999)
        return sample_cumulative_resequencing(x_draws, y_np, r_p, np.maximum(r_pp, r_p), seed=seed + 17)

    def save(self, directory: str) -> None:
        """Save trained weights, ZTNB operator parameters, and 60-stratum calibration table."""
        self._check_fitted()
        assert self.network_ is not None
        os.makedirs(directory, exist_ok=True)
        torch.save(self.network_.state_dict(), os.path.join(directory, "model.pt"))
        meta: dict[str, Any] = dict(
            backbone=self.backbone,
            latent_dim=self.latent_dim,
            hidden_width=self.hidden_width,
            n_layers=self.n_layers,
            n_genes=self.n_genes_,
            gene_names=self.gene_names_,
            gene_ids=self.gene_ids_,
            p_hat=self.p_hat_,
            mode=self.mode_,
            concordance_rho0=self.concordance_rho0_,
            concordance_weight=self.concordance_weight_,
            u_bounds=self.u_bounds_.tolist() if self.u_bounds_ is not None else None,
            tau=self.tau_.tolist() if self.tau_ is not None else None,
            lane_names=self.lane_names_,
            lane_p_hat=self.lane_p_hat_,
        )
        with open(os.path.join(directory, "rapid_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        op_arrays: dict[str, np.ndarray] = dict(
            r_g=self.r_g_,
            sbar=self.sbar_,
            amp_bin=self.amp_bin_,
            m_ztnb=self.m_ztnb_ if self.m_ztnb_ is not None else np.zeros(self.n_genes_),
            phi_ztnb=self.phi_ztnb_ if self.phi_ztnb_ is not None else np.ones(self.n_genes_),
            mu_ztnb=self.mu_ztnb_ if self.mu_ztnb_ is not None else np.ones(self.n_genes_),
        )
        if self.lane_names_ is not None and self.lane_r_g_ is not None:
            op_arrays["lane_r_g_mat"] = np.stack([self.lane_r_g_[ln] for ln in self.lane_names_])
            if self.lane_m_ztnb_ is not None and self.lane_phi_ztnb_ is not None:
                op_arrays["lane_m_mat"] = np.stack([self.lane_m_ztnb_[ln] for ln in self.lane_names_])
                op_arrays["lane_phi_mat"] = np.stack([self.lane_phi_ztnb_[ln] for ln in self.lane_names_])
            if self.lane_r_g_boot_ is not None:
                for ix, ln in enumerate(self.lane_names_):
                    if ln in self.lane_r_g_boot_:
                        op_arrays[f"lane_boot_{ix}"] = self.lane_r_g_boot_[ln]
        np.savez_compressed(os.path.join(directory, "rapid_operator.npz"), **op_arrays)

    @classmethod
    def load(cls, directory: str, device: str | torch.device = "auto") -> RAPIDModel:
        """Load a saved ``RAPIDModel`` checkpoint directory."""
        dev = resolve_device(device)
        with open(os.path.join(directory, "rapid_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        op = np.load(os.path.join(directory, "rapid_operator.npz"))
        inst = cls(
            backbone=meta["backbone"],
            latent_dim=meta["latent_dim"],
            hidden_width=meta["hidden_width"],
            n_layers=meta["n_layers"],
            device=dev,
        )
        G = int(meta["n_genes"])
        inst.n_genes_ = G
        inst.gene_names_ = list(meta["gene_names"])
        inst.gene_ids_ = list(meta.get("gene_ids", meta["gene_names"]))
        inst.p_hat_ = float(meta["p_hat"])
        inst.mode_ = str(meta["mode"])
        inst.concordance_rho0_ = meta.get("concordance_rho0")
        inst.concordance_weight_ = meta.get("concordance_weight")
        inst.u_bounds_ = np.array(meta["u_bounds"], dtype=np.float64) if meta.get("u_bounds") is not None else None
        inst.tau_ = np.array(meta["tau"], dtype=np.float64) if meta.get("tau") is not None else None
        inst.r_g_ = op["r_g"].astype(np.float64)
        inst.sbar_ = op["sbar"].astype(np.float64)
        inst.amp_bin_ = op["amp_bin"].astype(np.int64)
        inst.m_ztnb_ = op["m_ztnb"].astype(np.float64)
        inst.phi_ztnb_ = op["phi_ztnb"].astype(np.float64)
        inst.mu_ztnb_ = op["mu_ztnb"].astype(np.float64)
        if meta.get("lane_names") is not None and "lane_r_g_mat" in op:
            lnames = [str(x) for x in meta["lane_names"]]
            inst.lane_names_ = lnames
            if meta.get("lane_p_hat") is not None:
                inst.lane_p_hat_ = {str(k): float(v) for k, v in meta["lane_p_hat"].items()}
            rmat = op["lane_r_g_mat"].astype(np.float64)
            inst.lane_r_g_ = {ln: rmat[ix] for ix, ln in enumerate(lnames)}
            if "lane_m_mat" in op and "lane_phi_mat" in op:
                mmat = op["lane_m_mat"].astype(np.float64)
                pmat = op["lane_phi_mat"].astype(np.float64)
                inst.lane_m_ztnb_ = {ln: mmat[ix] for ix, ln in enumerate(lnames)}
                inst.lane_phi_ztnb_ = {ln: pmat[ix] for ix, ln in enumerate(lnames)}
            boots = {ln: op[f"lane_boot_{ix}"].astype(np.float64) for ix, ln in enumerate(lnames) if f"lane_boot_{ix}" in op}
            inst.lane_r_g_boot_ = boots if boots else {ln: rmat[ix : ix + 1] for ix, ln in enumerate(lnames)}

        state = torch.load(os.path.join(directory, "model.pt"), map_location=dev, weights_only=True)
        if inst.backbone == "mlp":
            net: torch.nn.Module = RapidMLP(
                G,
                latent=inst.latent_dim,
                width=inst.hidden_width,
                layers=inst.n_layers,
                theta_eb=("theta_head.weight" in state),
                enc_ctx="p",
            ).to(dev)
        else:
            prog = torch.zeros(G, 16) if "program_logw" in state else None
            net = RapidPerceiver(G, n_tokens=16, token_dim=8, program_logw=prog, theta_eb=("theta_head.weight" in state)).to(dev)
        net.load_state_dict(state)
        net.eval()
        inst.network_ = net
        return inst

    @classmethod
    def from_pretrained(
        cls,
        name: str = "human_pbmc_mlp",
        relative_depth: float = 0.10,
        device: str | torch.device = "auto",
    ) -> RAPIDModel:
        """Load the bundled reusable human PBMC prior checkpoint."""
        ckpt_dir = os.path.join(PRETRAINED_DIR, name)
        if not os.path.isdir(ckpt_dir):
            raise FileNotFoundError(f"Bundled pretrained checkpoint {name!r} not found in {PRETRAINED_DIR}.")
        model = cls.load(ckpt_dir, device=device)
        if model.mu_ztnb_ is not None and model.phi_ztnb_ is not None:
            p_clamped = float(np.clip(relative_depth, 0.02, 0.95))
            model.p_hat_ = p_clamped
            model.r_g_ = retention_ztnb(model.mu_ztnb_, model.phi_ztnb_, p_clamped)
            model.m_ztnb_ = p_clamped * model.mu_ztnb_
        return model


def fit_transform(
    adata,
    molecule_h5: str | None = None,
    bam_path: str | None = None,
    molecules: MoleculeTable | None = None,
    dictionary: str | DetectionDictionary | None = "human_pbmc",
    layer: str | None = None,
    relative_depth: float | None = None,
    sequencing_saturation: float | None = None,
    lane_key: str | None = None,
    lane_relative_depths: dict[str, float] | None = None,
    n_draws: int = 10,
    backbone: str = "mlp",
    max_epochs: int = 250,
    device: str | torch.device = "auto",
    seed: int = 2026,
    copy: bool = False,
    verbose: bool = False,
):
    """One-line Scanpy / AnnData entrypoint for read-aware and count-only RAPID.

    Populates:
      - ``adata.layers['rapid_mean']``: posterior count expectation E[x | y] (Eq. 5)
      - ``adata.layers['rapid_pi0']``: closed-form posterior target-zero probability (Eq. 8)
      - ``adata.uns['rapid_draws']``: ``(n_draws, n_cells, n_genes)`` integer posterior draws >= Y
        (skipped when ``n_draws == 0`` for large cohorts using ``model.streaming_de(...)``)
      - ``adata.var['rapid_rg']``: estimated per-gene detection probability ``r_g``
      - ``adata.uns['rapid_info']``: model summary (mode, ``p_hat``, concordance diagnostics)
    """
    if copy:
        adata = adata.copy()

    raw_X = adata.layers[layer] if layer is not None else adata.X
    mol_aligned: MoleculeTable | None = None
    if molecules is not None:
        mol_aligned = molecules.align_to_anndata(adata)
    elif molecule_h5 is not None:
        mol_raw = read_10x_molecule_h5(molecule_h5, barcodes_keep=list(adata.obs_names))
        mol_aligned = mol_raw.align_to_anndata(adata)
    elif bam_path is not None:
        gids = adata.var["gene_ids"].astype(str).tolist() if "gene_ids" in adata.var.columns else list(adata.var_names)
        mol_aligned = stream_bam_molecules(
            bam_path,
            barcodes=list(adata.obs_names),
            gene_ids=gids,
            gene_names=list(adata.var_names),
        )

    lanes = adata.obs[lane_key].astype(str).to_numpy() if lane_key is not None else None
    model = RAPIDModel(backbone=backbone, max_epochs=max_epochs, device=device, seed=seed)
    model.fit(
        counts=raw_X,
        molecules=mol_aligned,
        gene_names=list(adata.var_names),
        dictionary=dictionary if mol_aligned is None else None,
        relative_depth=relative_depth,
        sequencing_saturation=sequencing_saturation,
        lane_labels=lanes,
        lane_relative_depths=lane_relative_depths,
        verbose=verbose,
    )

    pmean = model.posterior_mean(counts=raw_X, lane_labels=lanes, seed=seed)
    pi0 = model.library_zero_prob(counts=raw_X, lane_labels=lanes, seed=seed)

    adata.layers["rapid_mean"] = pmean
    adata.layers["rapid_pi0"] = pi0
    if n_draws > 0:
        adata.uns["rapid_draws"] = model.sample_posterior(
            counts=raw_X, n_samples=n_draws, lane_labels=lanes, seed=seed
        )
    adata.var["rapid_rg"] = model.r_g_
    if model.lane_r_g_ is not None:
        for lname, rg_l in model.lane_r_g_.items():
            adata.var[f"rapid_rg_{lname}"] = rg_l
    adata.uns["rapid_info"] = dict(
        mode=model.mode_,
        p_hat=model.p_hat_,
        lane_p_hat=model.lane_p_hat_,
        n_draws=int(n_draws),
        backbone=backbone,
        concordance_rho0=model.concordance_rho0_,
        concordance_weight=model.concordance_weight_,
    )
    return adata if copy else model


def streaming_de(
    model: RAPIDModel,
    adata,
    groupby: str,
    group1: str | None = None,
    reference: str = "rest",
    layer: str | None = None,
    lane_key: str | None = None,
    n_draws: int = 10,
    batch_size: int = 512,
    seed: int = 2026,
):
    """Run O(batch_size * G) memory streaming Chan-Golub-LeVeque Welch DE on an AnnData object."""
    raw_X = adata.layers[layer] if layer is not None else adata.X
    lanes = adata.obs[lane_key].astype(str).to_numpy() if lane_key is not None else None
    out = model.streaming_de(
        labels=adata.obs[groupby].astype(str).to_numpy(),
        counts=raw_X,
        group1=group1,
        reference=reference,
        n_samples=n_draws,
        lane_labels=lanes,
        batch_size=batch_size,
        seed=seed,
    )
    adata.uns["rapid_de"] = out
    return out
