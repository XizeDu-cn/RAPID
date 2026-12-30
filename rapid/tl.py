"""Scanpy-style ``rapid.tl`` tools namespace."""
from rapid.de import de, pseudobulk_de, rank_genes_groups
from rapid.model import fit_transform, streaming_de
from rapid.yield_nav import plot_yield_curve, predict_yield

__all__ = [
    "fit_transform",
    "de",
    "streaming_de",
    "rank_genes_groups",
    "pseudobulk_de",
    "predict_yield",
    "plot_yield_curve",
]
