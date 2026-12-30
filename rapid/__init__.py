"""RAPID: Read-aware posterior inference and depth recovery in single-cell RNA-seq."""
from rapid import tl
from rapid.de import ChanGolubWelchAccumulator, de, de_from_draws, pseudobulk_de, rank_genes_groups
from rapid.detection import (
    estimate_self_consistent_p_cap,
    fit_ztnb_trend,
    retention_ztnb,
)
from rapid.dictionaries import (
    DetectionDictionary,
    apply_zero_concordance_guard,
    build_dictionary_from_molecules,
    list_dictionaries,
    load_dictionary,
    solve_p_from_saturation,
    solve_p_from_umi_ratio,
)
from rapid.io import (
    MoleculeTable,
    downsample_molecules,
    read_10x_molecule_h5,
    stream_bam_molecules,
)
from rapid.model import RAPIDModel, fit_transform, streaming_de
from rapid.yield_nav import YieldForecastReport, plot_yield_curve, predict_yield

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "RAPIDModel",
    "fit_transform",
    "streaming_de",
    "ChanGolubWelchAccumulator",
    "MoleculeTable",
    "read_10x_molecule_h5",
    "stream_bam_molecules",
    "downsample_molecules",
    "DetectionDictionary",
    "list_dictionaries",
    "load_dictionary",
    "build_dictionary_from_molecules",
    "solve_p_from_saturation",
    "solve_p_from_umi_ratio",
    "apply_zero_concordance_guard",
    "fit_ztnb_trend",
    "retention_ztnb",
    "estimate_self_consistent_p_cap",
    "de",
    "de_from_draws",
    "rank_genes_groups",
    "pseudobulk_de",
    "predict_yield",
    "plot_yield_curve",
    "YieldForecastReport",
    "tl",
]
