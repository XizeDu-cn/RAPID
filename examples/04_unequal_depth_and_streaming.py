#!/usr/bin/env python3
"""Quickstart 4: Unequal-Depth Shared-Prior DE & Memory-Constant Streaming DE.

Demonstrates two cohort-scale capabilities of RAPID:
  1. Multi-lane / unequal-depth shared-prior recovery (`lane_key`), which estimates
     group-specific detection probabilities `r_{g,l}` (with molecule-bootstrap draws)
     while sharing a single neural prior across cells to suppress depth-driven false positives.
  2. Memory-constant streaming Chan-Golub-LeVeque Welch DE (`rapid.tl.streaming_de`),
     matching full-tensor 3D draw pooling to machine precision without storing `(M, N, G)`.
"""
import os
import anndata as ad
import numpy as np
import rapid

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_H5AD = os.path.join(HERE, "demo_data", "pbmc_mini_p010.h5ad")
DEMO_MOL = os.path.join(HERE, "demo_data", "pbmc_mini_p010_molecules.npz")


def main() -> None:
    adata = ad.read_h5ad(DEMO_H5AD)
    mol_base = rapid.MoleculeTable.load_npz(DEMO_MOL).align_to_anndata(adata)

    # 1. Verify exact numerical equivalence between full-tensor DE and streaming Chan-Golub DE
    model_std = rapid.fit_transform(adata, molecules=mol_base, n_draws=10, max_epochs=35, seed=2026)
    de_full = rapid.tl.de(adata, groupby="cell_type", group1="Monocyte", reference="rest", method="welch")
    de_stream = rapid.tl.streaming_de(
        model_std, adata, groupby="cell_type", group1="Monocyte", reference="rest", n_draws=10, batch_size=128, seed=2026
    )
    merged = de_full.set_index("gene").join(de_stream.set_index("gene"), lsuffix="_full", rsuffix="_stream")
    max_dq = float(np.max(np.abs(merged["qval_full"] - merged["qval_stream"])))
    print(f"Streaming Chan-Golub-LeVeque DE parity vs full 3D tensor: max |delta q| = {max_dq:.2e}")

    # 2. Simulate a 2.5-fold cross-lane read-depth disparity within T/NK cells ( biological null )
    rng = np.random.default_rng(2026)
    lanes = np.where(np.arange(adata.n_obs) % 2 == 0, "lane_deep", "lane_shallow")
    is_shallow_mol = lanes[mol_base.mol_cell] == "lane_shallow"
    k_uneven = mol_base.mol_reads.copy()
    k_uneven[is_shallow_mol] = rng.binomial(k_uneven[is_shallow_mol], 0.40)
    keep = k_uneven > 0
    mol_uneven = rapid.MoleculeTable(
        mol_cell=mol_base.mol_cell[keep],
        mol_gene=mol_base.mol_gene[keep],
        mol_reads=k_uneven[keep].astype(np.int32),
        n_cells=mol_base.n_cells,
        n_genes=mol_base.n_genes,
        barcodes=mol_base.barcodes,
        gene_ids=mol_base.gene_ids,
        gene_names=mol_base.gene_names,
    )

    ad_uneven = adata.copy()
    ad_uneven.X = mol_uneven.to_csr()
    ad_uneven.obs["lane"] = lanes
    rapid.fit_transform(
        ad_uneven,
        molecules=mol_uneven,
        lane_key="lane",
        lane_relative_depths={"lane_deep": 0.25, "lane_shallow": 0.10},
        n_draws=10,
        max_epochs=40,
        seed=2026,
    )
    tnk_deep = np.flatnonzero((ad_uneven.obs["cell_type"] == "T_NK") & (ad_uneven.obs["lane"] == "lane_deep"))
    tnk_shal = np.flatnonzero((ad_uneven.obs["cell_type"] == "T_NK") & (ad_uneven.obs["lane"] == "lane_shallow"))
    null_res = rapid.de_from_draws(
        ad_uneven.uns["rapid_draws"],
        tnk_shal,
        tnk_deep,
        gene_names=list(ad_uneven.var_names),
        raw_counts=ad_uneven.X,
    )
    rapid_fps = int((null_res["qval"] < 0.05).sum())
    raw_fps = int((null_res["raw_qval"] < 0.05).sum())
    print(f"Unequal-depth biological null (q < 0.05): RAPID FPs = {rapid_fps} vs Raw Welch FPs = {raw_fps}")


if __name__ == "__main__":
    main()
