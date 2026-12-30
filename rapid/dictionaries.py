"""Pre-computed chemistry detection dictionaries and count-only RAPID-Dict calibration.

Implements every count-only anchor and diagnostic guard described in Methods (L114) and
Supplementary Figs. 3b-d and 5d:
  - Built-in consensus and chemistry-specific reference dictionaries:
      * ``human_pbmc`` (4,553 human PBMC consensus genes)
      * ``mouse_neural`` (2,457 mouse neural consensus genes)
      * ``10x_3p_v3_pbmc``, ``10x_3p_v2_pbmc``, ``10x_gemx_v4_pbmc``
      * ``10x_3p_v31_tumor``, ``10x_3p_v31_mouse_brain``
      * ``dropseq_human``, ``drosophila_brain_10x_v2``
  - Exact ZTNB saturation-to-recovery inversion ``S^dict(p_hat) = S_obs`` when alignment
    summaries report sequencing saturation ``S_obs = 1 - N_UMI / N_reads``
  - Count-only UMI-ratio anchoring ``R^dict(p_hat) = clip(u_obs / u_ref, 0.02, 0.95)``
  - Automatic zero-count concordance check ``rho_0 -> w`` shrinking dictionary log-odds
    toward the library mean and widening stratum temperatures when ``rho_0`` is low
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import os
from typing import Sequence

import numpy as np
from scipy import stats

from rapid.detection import _log_p0_retention, fit_ztnb_trend, retention_ztnb
from rapid.io import MoleculeTable

DICT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "dictionaries")

DICTIONARY_ALIASES: dict[str, str] = {
    "human_pbmc": "human_pbmc_consensus_4553",
    "pbmc": "human_pbmc_consensus_4553",
    "human_pbmc_consensus": "human_pbmc_consensus_4553",
    "mouse_neural": "mouse_neural_consensus_2457",
    "mouse_neurons": "mouse_neural_consensus_2457",
    "mouse_brain": "10x_3p_v31_mouse_brain",
    "10x_v3": "10x_3p_v3_pbmc",
    "10x_3p_v3": "10x_3p_v3_pbmc",
    "10x_v2": "10x_3p_v2_pbmc",
    "10x_3p_v2": "10x_3p_v2_pbmc",
    "10x_v4": "10x_gemx_v4_pbmc",
    "10x_gemx": "10x_gemx_v4_pbmc",
    "10x_gemx_v4": "10x_gemx_v4_pbmc",
    "human_tumor": "10x_3p_v31_tumor",
    "10x_v31_tumor": "10x_3p_v31_tumor",
    "dropseq": "dropseq_human_pbmc2",
    "dropseq_human": "dropseq_human_pbmc2",
    "drosophila": "drosophila_brain_10x_v2",
    "drosophila_brain": "drosophila_brain_10x_v2",
}


@dataclass
class DetectionDictionary:
    """Reference ZTNB amplification dictionary for count-only RAPID-Dict inference."""

    name: str
    species: str
    chemistry: str
    mu: dict[str, float]
    phi: dict[str, float]
    global_mu: float
    global_phi: float
    prevalence: dict[str, float]
    u_ref: float
    description: str = ""

    @property
    def n_genes(self) -> int:
        return len(self.mu)

    def match_genes(self, gene_symbols: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mu_vec, phi_vec, matched_mask) aligned to ``gene_symbols``."""
        syms = [str(s) for s in gene_symbols]
        upper_mu = {k.upper(): v for k, v in self.mu.items()}
        upper_phi = {k.upper(): v for k, v in self.phi.items()}

        mu_vec = np.empty(len(syms), dtype=np.float64)
        phi_vec = np.empty(len(syms), dtype=np.float64)
        matched = np.zeros(len(syms), dtype=bool)
        for i, s in enumerate(syms):
            if s in self.mu:
                mu_vec[i] = self.mu[s]
                phi_vec[i] = self.phi.get(s, self.global_phi)
                matched[i] = True
            elif s.upper() in upper_mu:
                su = s.upper()
                mu_vec[i] = upper_mu[su]
                phi_vec[i] = upper_phi.get(su, self.global_phi)
                matched[i] = True
            else:
                mu_vec[i] = self.global_mu
                phi_vec[i] = self.global_phi
        return mu_vec, phi_vec, matched

    def effective_u_ref(self, gene_symbols: Sequence[str]) -> float:
        """Return reference UMI total scaled to the matched gene panel when inputs are HVG-subsetted."""
        if not self.prevalence:
            return float(self.u_ref)
        tot_prev = float(sum(self.prevalence.values()))
        if tot_prev <= 1e-8:
            return float(self.u_ref)
        upper_prev = {k.upper(): v for k, v in self.prevalence.items()}
        seen: set[str] = set()
        sub_prev = 0.0
        for raw_s in gene_symbols:
            s = str(raw_s)
            su = s.upper()
            if su in seen:
                continue
            if s in self.prevalence:
                sub_prev += float(self.prevalence[s])
                seen.add(su)
            elif su in upper_prev:
                sub_prev += float(upper_prev[su])
                seen.add(su)
        # Only rescale when an explicit subset of the dictionary panel is supplied
        if len(seen) >= 0.85 * len(self.prevalence) or sub_prev <= 1e-8:
            return float(self.u_ref)
        frac = float(np.clip(sub_prev / tot_prev, 0.05, 1.0))
        return float(self.u_ref) * frac

    def save(self, path: str) -> None:
        payload = dict(
            name=self.name,
            species=self.species,
            chemistry=self.chemistry,
            description=self.description,
            global_mu=float(self.global_mu),
            global_phi=float(self.global_phi),
            u_ref=float(self.u_ref),
            mu=self.mu,
            phi=self.phi,
            prevalence=self.prevalence,
        )
        if path.endswith(".gz"):
            with gzip.open(path, "wt", encoding="utf-8") as f:
                json.dump(payload, f)
        else:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    @classmethod
    def from_file(cls, path: str) -> DetectionDictionary:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        mu = {str(k): float(v) for k, v in d["mu"].items()}
        phi = {str(k): float(v) for k, v in d["phi"].items()}
        g_mu = float(d.get("global_mu", d.get("g_mu", np.median(list(mu.values())))))
        g_phi = float(d.get("global_phi", d.get("g_phi", np.median(list(phi.values())))))
        prev = {str(k): float(v) for k, v in d.get("prevalence", d.get("lam", {})).items()}
        u_ref = float(d.get("u_ref", sum(prev.values()) if prev else 3500.0))
        return cls(
            name=str(d.get("name", os.path.basename(path).split(".")[0])),
            species=str(d.get("species", "unknown")),
            chemistry=str(d.get("chemistry", "unknown")),
            mu=mu,
            phi=phi,
            global_mu=g_mu,
            global_phi=g_phi,
            prevalence=prev,
            u_ref=u_ref,
            description=str(d.get("description", "")),
        )


def list_dictionaries() -> list[str]:
    """List built-in pre-computed detection dictionary names bundled with RAPID."""
    if not os.path.isdir(DICT_DIR):
        return []
    names = []
    for fn in sorted(os.listdir(DICT_DIR)):
        if fn.endswith(".json.gz"):
            names.append(fn[: -len(".json.gz")])
        elif fn.endswith(".json"):
            names.append(fn[: -len(".json")])
    return names


def load_dictionary(name_or_path: str) -> DetectionDictionary:
    """Load a built-in dictionary by name/alias or a custom JSON / JSON.GZ dictionary path."""
    if os.path.isfile(name_or_path):
        return DetectionDictionary.from_file(name_or_path)
    canon = DICTIONARY_ALIASES.get(name_or_path.lower(), name_or_path)
    for ext in (".json.gz", ".json"):
        cand = os.path.join(DICT_DIR, canon + ext)
        if os.path.isfile(cand):
            return DetectionDictionary.from_file(cand)
    avail = ", ".join(list_dictionaries())
    raise FileNotFoundError(
        f"Unknown detection dictionary {name_or_path!r}. Built-in dictionaries: [{avail}]"
    )


def build_dictionary_from_molecules(
    mol: MoleculeTable,
    name: str = "custom_dict",
    species: str = "custom",
    chemistry: str = "UMI",
    relative_depth: float = 1.0,
    min_molecules_per_gene: int = 15,
) -> DetectionDictionary:
    """Build a reusable RAPID-Dict reference dictionary from a MoleculeTable."""
    counts_mat = mol.to_csr()
    cnt_g = np.bincount(mol.mol_gene, minlength=mol.n_genes)
    expr_genes = np.flatnonzero(cnt_g >= min_molecules_per_gene)
    if len(expr_genes) == 0:
        raise ValueError(f"No genes have >= {min_molecules_per_gene} molecules.")
    sub = mol.subset(gene_indices=expr_genes)
    fit = fit_ztnb_trend(sub.mol_gene, sub.mol_reads, sub.n_genes, p=float(relative_depth))
    mu_arr = np.asarray(fit["mu"], dtype=np.float64)
    phi_arr = np.asarray(fit["phi"], dtype=np.float64)
    rg_arr = np.clip(np.asarray(fit["r_g"], dtype=np.float64), 1e-3, 0.9999)

    mean_obs = np.asarray(counts_mat[:, expr_genes].mean(axis=0)).ravel().astype(np.float64)
    lam_full = mean_obs / rg_arr
    u_ref = float(np.asarray(counts_mat.sum(axis=1)).mean() / max(float(np.mean(rg_arr)), 0.05))

    mu_map, phi_map, prev_map = {}, {}, {}
    for loc_j, orig_j in enumerate(expr_genes):
        sym = str(mol.gene_names[orig_j])
        if np.isfinite(mu_arr[loc_j]) and mu_arr[loc_j] > 0:
            mu_map[sym] = float(mu_arr[loc_j])
            phi_map[sym] = float(phi_arr[loc_j])
            prev_map[sym] = float(lam_full[loc_j])
    return DetectionDictionary(
        name=name,
        species=species,
        chemistry=chemistry,
        mu=mu_map,
        phi=phi_map,
        global_mu=float(np.median(list(mu_map.values()))),
        global_phi=float(np.median(list(phi_map.values()))),
        prevalence=prev_map,
        u_ref=u_ref,
    )


def ztnb_mean_at_p1(mu: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Exact expected reads per reference-detected UMI at p = 1: mu / (1 - (1 + mu/phi)^(-phi))."""
    p1_det = np.clip(-np.expm1(_log_p0_retention(mu, phi)), 1e-8, 1.0)
    return np.asarray(mu, dtype=np.float64) / p1_det


def dictionary_recovery_and_saturation(
    mu_vec: np.ndarray,
    phi_vec: np.ndarray,
    sbar: np.ndarray,
    p: float,
) -> tuple[float, float, np.ndarray]:
    """Evaluate composition-weighted molecular recovery R^dict(p) and saturation S^dict(p) (Methods L114)."""
    rg = retention_ztnb(mu_vec, phi_vec, float(p))
    R_val = float(np.sum(sbar * rg))
    mu_tilde = ztnb_mean_at_p1(mu_vec, phi_vec)
    denom = float(p) * float(np.sum(sbar * mu_tilde))
    S_val = float(np.clip(1.0 - R_val / max(denom, 1e-12), 0.0, 0.99999))
    return R_val, S_val, rg


def _invert_monotone_1d(fn, target: float, lo: float = 0.005, hi: float = 2.5, n_iter: int = 45) -> float:
    if target <= fn(lo):
        return lo
    if target >= fn(hi):
        return hi
    a, b = lo, hi
    for _ in range(n_iter):
        mid = 0.5 * (a + b)
        if fn(mid) < target:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def solve_p_from_saturation(
    mu_vec: np.ndarray,
    phi_vec: np.ndarray,
    y_colsum: np.ndarray,
    s_obs: float,
    clip_bounds: tuple[float, float] = (0.02, 0.95),
) -> tuple[float, np.ndarray, float, float]:
    """Invert S^dict(p_hat) = S_obs via 4 Horvitz-Thompson composition updates (Methods L114, SuppFig. 5d)."""
    ysum = np.asarray(y_colsum, dtype=np.float64)
    sbar = np.maximum(ysum, 1e-8)
    sbar = sbar / sbar.sum()
    p_hat = 0.25
    for _ in range(4):
        p_hat = _invert_monotone_1d(
            lambda p: dictionary_recovery_and_saturation(mu_vec, phi_vec, sbar, p)[1],
            float(s_obs),
        )
        rg = np.clip(retention_ztnb(mu_vec, phi_vec, p_hat), 1e-4, 0.9999)
        sbar = np.maximum(ysum / rg, 1e-8)
        sbar = sbar / sbar.sum()
    p_clipped = float(np.clip(p_hat, clip_bounds[0], clip_bounds[1]))
    R_hat, S_hat, rg_hat = dictionary_recovery_and_saturation(mu_vec, phi_vec, sbar, p_clipped)
    return p_clipped, rg_hat, R_hat, S_hat


def solve_p_from_umi_ratio(
    mu_vec: np.ndarray,
    phi_vec: np.ndarray,
    y_colsum: np.ndarray,
    u_obs: float,
    u_ref: float,
    clip_bounds: tuple[float, float] = (0.02, 0.95),
) -> tuple[float, np.ndarray, float, float]:
    """Invert R^dict(p_hat) = clip(u_obs / u_ref, 0.02, 0.95) for pure count-only matrices (Methods L114)."""
    r_target = float(np.clip(float(u_obs) / max(float(u_ref), 1.0), clip_bounds[0], clip_bounds[1]))
    ysum = np.asarray(y_colsum, dtype=np.float64)
    sbar = np.maximum(ysum, 1e-8)
    sbar = sbar / sbar.sum()
    p_hat = 0.25
    for _ in range(4):
        p_hat = _invert_monotone_1d(
            lambda p: dictionary_recovery_and_saturation(mu_vec, phi_vec, sbar, p)[0],
            r_target,
        )
        rg = np.clip(retention_ztnb(mu_vec, phi_vec, p_hat), 1e-4, 0.9999)
        sbar = np.maximum(ysum / rg, 1e-8)
        sbar = sbar / sbar.sum()
    p_clipped = float(np.clip(p_hat, clip_bounds[0], clip_bounds[1]))
    R_hat, S_hat, rg_hat = dictionary_recovery_and_saturation(mu_vec, phi_vec, sbar, p_clipped)
    return p_clipped, rg_hat, R_hat, S_hat


def apply_zero_concordance_guard(
    obs_nonzero_freq: np.ndarray,
    rg_dict: np.ndarray,
    prevalence: dict[str, float],
    gene_symbols: Sequence[str],
) -> tuple[np.ndarray, float, float | None, float]:
    """Automatic zero-count concordance check against dictionary mismatch (Methods L114, SuppFig. 3b-d).

    Computes Spearman rank correlation ``rho_0`` between observed gene non-zero frequencies
    and expected reference detection ``1 - exp(-lambda_ref * r_g^dict(p_hat))``. Shrinks
    dictionary log-odds toward the library mean with ``w = clip((rho_0 - 0.10) / 0.55, 0, 1)``
    and returns ``tau_inflation = 1 + 0.5 * (1 - w)`` to widen stratum dispersion under mismatch.
    """
    obs_nz = np.asarray(obs_nonzero_freq, dtype=np.float64)
    syms = [str(s) for s in gene_symbols]
    upper_prev = {k.upper(): v for k, v in prevalence.items()}

    lam_ref = np.zeros(len(syms), dtype=np.float64)
    has_ref = np.zeros(len(syms), dtype=bool)
    for i, s in enumerate(syms):
        if s in prevalence:
            lam_ref[i] = prevalence[s]
            has_ref[i] = True
        elif s.upper() in upper_prev:
            lam_ref[i] = upper_prev[s.upper()]
            has_ref[i] = True

    if int(has_ref.sum()) < 30:
        return np.clip(rg_dict, 1e-4, 0.9999), 1.0, None, 1.0

    pi_ref = 1.0 - np.exp(-lam_ref[has_ref] * rg_dict[has_ref])
    rho_0 = float(stats.spearmanr(obs_nz[has_ref], pi_ref).statistic)
    if not np.isfinite(rho_0):
        rho_0 = 0.0
    w = float(np.clip((rho_0 - 0.10) / 0.55, 0.0, 1.0))

    r_clip = np.clip(rg_dict, 1e-4, 1.0 - 1e-4)
    r_bar = float(np.clip(r_clip.mean(), 1e-4, 1.0 - 1e-4))
    logit_r = np.log(r_clip / (1.0 - r_clip))
    logit_bar = float(np.log(r_bar / (1.0 - r_bar)))
    logit_shrunk = w * logit_r + (1.0 - w) * logit_bar
    rg_shrunk = 1.0 / (1.0 + np.exp(-logit_shrunk))
    tau_inflation = 1.0 + 0.5 * (1.0 - w)
    return np.clip(rg_shrunk, 1e-4, 0.9999), w, rho_0, tau_inflation
