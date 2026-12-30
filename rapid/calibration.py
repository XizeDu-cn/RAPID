"""60-stratum posterior dispersion calibration via two-depth secondary read subsampling.

Implements stratified temperature calibration (Methods: Stratified calibration):
  - 60 observable strata: 4 observed count buckets {0, 1, 2-4, >=5} x 5 cellular UMI
    library-size quintiles x 3 gene amplification tertiles
  - Fair continuous ranked probability score (CRPS) minimization over tau_s in [0.5, 3.0]
    on held-out secondary read-subsampling validation cells without accessing deeper data
  - Automatic fallback to 12 merged (count bucket x amplification tertile) strata when a
    stratum has fewer than 2,000 entries
  - Works seamlessly on both CUDA GPUs and CPUs
"""
from __future__ import annotations

import numpy as np
import torch

from rapid.posterior import additive_nb

TAU_GRID: list[float] = [round(0.5 + 0.1 * k, 1) for k in range(26)]
N_BUCKET = 4
N_UQ = 5
N_AMP = 3
N_STRATA = N_BUCKET * N_UQ * N_AMP
MIN_ENTRIES_PER_STRATUM = 2000


def _get_rng_state(device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return torch.get_rng_state()


def _set_rng_state(device: torch.device, state: torch.Tensor) -> None:
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    else:
        torch.set_rng_state(state)


def amp_tertile(amp_bin: np.ndarray) -> np.ndarray:
    """Map decile amplification bins (0..9) into three tertiles: 0-2 -> 0, 3-6 -> 1, 7-9 -> 2."""
    b = np.asarray(amp_bin)
    return np.where(b <= 2, 0, np.where(b <= 6, 1, 2)).astype(np.int64)


def obs_bucket4(y: torch.Tensor) -> torch.Tensor:
    """Map observed counts y into 4 buckets: {0 -> 0, 1 -> 1, 2..4 -> 2, >=5 -> 3}."""
    return (y >= 1).long() + (y >= 2).long() + (y >= 5).long()


def stratum_index(
    y: torch.Tensor,
    u: torch.Tensor,
    u_bounds: np.ndarray,
    amp_t: torch.Tensor,
) -> torch.Tensor:
    """Compute stratum index in 0..59 for every (cell, gene) entry of batch matrix y (B, G)."""
    bounds_t = torch.as_tensor(u_bounds, dtype=u.dtype, device=u.device)
    uq = torch.bucketize(u, bounds_t, right=True)
    return obs_bucket4(y) * (N_UQ * N_AMP) + uq[:, None] * N_AMP + amp_t[None, :]


def merged_index(sidx: torch.Tensor) -> torch.Tensor:
    """Collapse 60 strata to 12 merged strata (count bucket x amplification tertile)."""
    return (sidx // (N_UQ * N_AMP)) * N_AMP + (sidx % N_AMP)


def crps_fair_torch(samp: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Exact unbiased sample CRPS (Gneiting & Raftery 2007) computed in float64.

    Parameters
    ----------
    samp : torch.Tensor, shape (S, ...)
        S independent predictive draws.
    truth : torch.Tensor, shape (...)
        Target count matrix.
    """
    S = samp.shape[0]
    s = samp.double()
    t1 = (s - truth.double()[None]).abs().mean(dim=0)
    if S <= 1:
        return t1
    srt = torch.sort(s, dim=0).values
    w = (2 * torch.arange(1, S + 1, device=s.device, dtype=torch.float64) - S - 1).view(
        (-1,) + (1,) * (s.dim() - 1)
    )
    t2 = (w * srt).sum(dim=0) * 2.0 / (S * (S - 1))
    return t1 - 0.5 * t2


class TauGridAccumulator:
    """Accumulates stratum-wise CRPS over TAU_GRID using common random numbers."""

    def __init__(self, device: torch.device, min_entries: int = MIN_ENTRIES_PER_STRATUM) -> None:
        self.device = device
        self.min_entries = int(min_entries)
        self.sum = torch.zeros(len(TAU_GRID), N_STRATA, dtype=torch.float64, device=device)
        self.cnt = torch.zeros(N_STRATA, dtype=torch.float64, device=device)
        self.crps_tau1 = 0.0

    def add(
        self,
        m: torch.Tensor,
        theta: torch.Tensor,
        yS: torch.Tensor,
        r: torch.Tensor,
        x_target: torch.Tensor,
        sidx: torch.Tensor,
        base_tau: float = 1.0,
    ) -> torch.Tensor:
        state = _get_rng_state(m.device)
        flat = sidx.reshape(-1)
        self.cnt += torch.bincount(flat, minlength=N_STRATA).double()
        for k, tau in enumerate(TAU_GRID):
            _set_rng_state(m.device, state)
            samp = additive_nb(m, theta, yS, r, tau=tau * base_tau)
            c = crps_fair_torch(samp, x_target)
            self.sum[k] += torch.bincount(flat, weights=c.reshape(-1), minlength=N_STRATA)
            if tau == 1.0:
                self.crps_tau1 += float(c.sum())
        _set_rng_state(m.device, state)
        return additive_nb(m, theta, yS, r)

    def fit(self) -> dict[str, np.ndarray]:
        s = self.sum.cpu().numpy()
        c = self.cnt.cpu().numpy()
        sidx = np.arange(N_STRATA)
        midx = merged_index(torch.as_tensor(sidx)).numpy()

        ms = np.zeros((len(TAU_GRID), N_BUCKET * N_AMP), dtype=np.float64)
        mc = np.zeros(N_BUCKET * N_AMP, dtype=np.float64)
        np.add.at(ms.T, midx, s.T)
        np.add.at(mc, midx, c)

        grid = np.array(TAU_GRID, dtype=np.float64)
        own = grid[np.argmin(s, axis=0)]
        merged = grid[np.argmin(ms, axis=0)]
        # If even a merged stratum has 0 entries (e.g. tiny synthetic test), default to tau = 1.0
        merged = np.where(mc > 0, merged, 1.0)
        use_own = c >= max(self.min_entries, 1)
        tau = np.where(use_own, own, merged[midx])
        return dict(
            tau=tau,
            source=np.where(use_own, "own", "merged"),
            n=c,
            own_tau=own,
            merged_tau=merged[midx],
            merged_n=mc[midx],
            crps_mean=s / np.maximum(c, 1.0)[None, :],
        )


class CalibHead:
    """Drop-in calibrated conjugate NB posterior head (mode='fit' or mode='apply')."""

    def __init__(
        self,
        mode: str,
        amp_bin: np.ndarray,
        u_bounds: np.ndarray | list[float],
        device: torch.device,
        tau: np.ndarray | list[float] | None = None,
        min_entries: int = MIN_ENTRIES_PER_STRATUM,
    ) -> None:
        if mode not in ("fit", "apply"):
            raise ValueError(f"mode must be 'fit' or 'apply', got {mode!r}")
        self.mode = mode
        self.device = device
        self.amp_t = torch.as_tensor(amp_tertile(amp_bin), dtype=torch.long, device=device)
        self.u_bounds = np.asarray(u_bounds, dtype=np.float64)
        self.acc = TauGridAccumulator(device, min_entries=min_entries) if mode == "fit" else None
        self.tau = (
            None
            if tau is None
            else torch.as_tensor(np.asarray(tau, dtype=np.float32), dtype=torch.float32, device=device)
        )

    def stratum_tau_matrix(self, y: torch.Tensor) -> torch.Tensor:
        """Return per-entry temperature tau_{c,g} of shape (B, G) for observed batch y."""
        if self.tau is None:
            return torch.ones_like(y, dtype=torch.float32)
        sidx = stratum_index(y, y.sum(dim=1).double(), self.u_bounds, self.amp_t)
        return self.tau[sidx]

    def __call__(
        self,
        m: torch.Tensor,
        theta: torch.Tensor,
        yS: torch.Tensor,
        r: torch.Tensor,
        y: torch.Tensor,
        x_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sidx = stratum_index(y, y.sum(dim=1).double(), self.u_bounds, self.amp_t)
        if self.mode == "fit":
            if x_target is None or self.acc is None:
                raise ValueError("x_target must be provided when CalibHead.mode == 'fit'")
            return self.acc.add(m, theta, yS, r, x_target, sidx)
        assert self.tau is not None
        return additive_nb(m, theta, yS, r, tau=self.tau[sidx])
