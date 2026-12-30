"""Portable data loader for RAPID manuscript figure reproduction scripts.

Set ``RAPID_SOURCE_DATA_DIR`` to the extracted Zenodo processed benchmark archive
before running figure scripts in ``reproduce/figures/``:

    export RAPID_SOURCE_DATA_DIR=/path/to/RAPID_Zenodo_SourceData
    export RAPID_FIGURE_OUT_DIR=./rendered_figures
    python reproduce/figures/fig1.py
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("RAPID_SOURCE_DATA_DIR", os.path.join(HERE, "source_data"))
OUT = os.environ.get("RAPID_FIGURE_OUT_DIR", os.path.join(HERE, "rendered_figures"))
NUM_DIR = os.environ.get("RAPID_NUMBERS_DIR", os.path.join(OUT, "numbers"))

LIBS = [
    "pbmc_1k_v3",
    "pbmc_10k_protein_v3",
    "pbmc8k",
    "pbmc60k_hashing_gemx",
    "human_gbm_3pv3_wta",
    "a375_crispr_rab1a_v31",
    "mouse_neurons_10k_nextgem",
    "mouse_neurons_10k_gemx",
]
LIB_SHORT = {
    "pbmc_1k_v3": "PBMC 1k",
    "pbmc_10k_protein_v3": "PBMC 10k CITE",
    "pbmc8k": "PBMC 8k",
    "pbmc60k_hashing_gemx": "PBMC 60k GEM-X",
    "human_gbm_3pv3_wta": "GBM",
    "a375_crispr_rab1a_v31": "A375 CRISPRi",
    "mouse_neurons_10k_nextgem": "Mouse neuron NextGEM",
    "mouse_neurons_10k_gemx": "Mouse neuron GEM-X",
}


def _resolve_subdir(canonical: str, glob_pat: str) -> str:
    cand = os.path.join(ROOT, canonical)
    if os.path.isdir(cand):
        return cand
    hits = sorted(glob.glob(os.path.join(ROOT, glob_pat)))
    return hits[0] if hits else cand


def load(pattern: str) -> pd.DataFrame:
    hits = glob.glob(os.path.join(ROOT, pattern))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"Could not uniquely resolve {pattern!r} under RAPID_SOURCE_DATA_DIR={ROOT!r} (matches: {hits})."
        )
    return pd.read_csv(hits[0])


def lib_mean(df: pd.DataFrame, keys: list[str], value: str):
    """Average within each library first, then average equally across libraries."""
    per_lib = df.groupby(keys + ["library"])[value].mean()
    return per_lib.groupby(keys).mean(), per_lib


def record(section: str, values: dict) -> None:
    """Write plotted numerical summaries to ``<RAPID_FIGURE_OUT_DIR>/numbers/<section>.json``."""
    os.makedirs(NUM_DIR, exist_ok=True)
    with open(os.path.join(NUM_DIR, f"{section}.json"), "w", encoding="utf-8") as f:
        json.dump(values, f, indent=2, ensure_ascii=False, default=float)


S60_ALL = os.path.join(ROOT, "s60_all.csv")
P8_DIR = _resolve_subdir("p8_benchmarks", "F_P8_*")
P10_DIR = _resolve_subdir("p10_physical_resequencing", "G_P10_*")
P11_DIR = _resolve_subdir("p11_scale_fairness", "H_P11_*")
P12_DIR = _resolve_subdir("p12_stress_and_cohorts", "I_P12_*")
P13_DIR = _resolve_subdir("p13_melanoma_smfish", "J_P13_*")
P14_DIR = _resolve_subdir("p14_comprehensive_audit", "J_P14_*")
P17_DIR = _resolve_subdir("p17_longread_pacbio_ont", "K_P17_*")
P17_LOCAL = os.path.join(NUM_DIR, "pacbio_revio")


def load_p17_np(rel_path: str):
    import numpy as np

    for base in (P17_DIR, P17_LOCAL, ROOT):
        p = os.path.join(base, rel_path)
        if os.path.exists(p):
            return np.load(p, allow_pickle=True)
    raise FileNotFoundError(rel_path)


def load_p17_json(rel_path: str):
    for base in (P17_DIR, P17_LOCAL, ROOT):
        p = os.path.join(base, rel_path)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(rel_path)


def load_p14(rel_path: str) -> pd.DataFrame:
    p = os.path.join(P14_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def load_p14_json(rel_path: str):
    p = os.path.join(P14_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_p13(rel_path: str) -> pd.DataFrame:
    p = os.path.join(P13_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def load_p13_np(rel_path: str):
    import numpy as np

    p = os.path.join(P13_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return np.load(p, allow_pickle=True)


def load_p12(rel_path: str) -> pd.DataFrame:
    p = os.path.join(P12_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def load_p11(rel_path: str) -> pd.DataFrame:
    p = os.path.join(P11_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def load_p10(rel_path: str) -> pd.DataFrame:
    p = os.path.join(P10_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def load_s60_unified(p: float = 0.1) -> pd.DataFrame:
    """Merge 60-stratum empirical coverage summaries across the 8 droplet datasets."""
    frames = []
    for f in sorted(glob.glob(os.path.join(ROOT, f"E_*/P6_8libs_extras/*/extras/a6_p{p}/s60_coverage_p{p}.csv"))):
        lib = f.split("/P6_8libs_extras/")[1].split("/")[0]
        d = pd.read_csv(f)
        d["library"] = lib
        frames.append(d)
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if p == 0.1 and os.path.exists(S60_ALL):
        old = pd.read_csv(S60_ALL)
        extra = old[~old["pool"].isin(merged["pool"].unique())] if len(merged) else old
        merged = pd.concat([merged, extra], ignore_index=True)
    return merged


def load_p8(rel_path: str) -> pd.DataFrame:
    p = os.path.join(P8_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def load_p8_np(rel_path: str):
    import numpy as np

    p = os.path.join(P8_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return np.load(p, allow_pickle=True)


def load_p8_json(rel_path: str):
    p = os.path.join(P8_DIR, rel_path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_np(pattern: str):
    import numpy as np

    hits = glob.glob(os.path.join(ROOT, pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{pattern}: {hits}")
    return np.load(hits[0], allow_pickle=True)


def load_json(pattern: str):
    hits = glob.glob(os.path.join(ROOT, pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{pattern}: {hits}")
    with open(hits[0], encoding="utf-8") as f:
        return json.load(f)
