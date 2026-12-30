#!/usr/bin/env python3
"""Quickstart 1: Molecule-aware RAPID recovery, library-zero probabilities, and calibrated DE.

Runs in <10 seconds on CPU or <3 seconds on GPU using the bundled PBMC 1k v3 (p = 0.10)
mini dataset derived from real 10x Chromium v3 molecule records.
"""
import os
import anndata as ad
import rapid

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_H5AD = os.path.join(HERE, "demo_data", "pbmc_mini_p010.h5ad")
DEMO_MOL = os.path.join(HERE, "demo_data", "pbmc_mini_p010_molecules.npz")


def main() -> None:
    adata = ad.read_h5ad(DEMO_H5AD)
    mol = rapid.MoleculeTable.load_npz(DEMO_MOL)

    print(f"Loaded demo dataset: {adata.n_obs} cells x {adata.n_vars} genes")
    print(f"Observed molecules:  {mol.n_molecules:,} UMIs across {mol.total_reads:,} reads "
          f"(sequencing saturation = {100 * mol.sequencing_saturation:.1f}%)")

    # 1. Fit read-aware RAPID without knowing full-depth read totals (reference-free cDNA capture mode)
    rapid.fit_transform(adata, molecules=mol, n_draws=10, max_epochs=80, verbose=True)
    print("RAPID summary:", adata.uns["rapid_info"])

    # 2. Verify strict x >= y count support across all M = 10 draws
    draws = adata.uns["rapid_draws"]
    raw_dense = adata.X.toarray()
    assert (draws >= raw_dense[None, :, :]).all(), "Support violation!"
    print(f"Posterior count draws shape: {draws.shape} | support violation rate: 0.000%")

    # 3. Run calibrated Barnard-Rubin differential expression across immune lineages
    de_table = rapid.tl.de(adata, groupby="cell_type", method="welch")
    sig = de_table[de_table["qval"] < 0.05]
    rescued = de_table[de_table["rescued_by_rapid"]]
    print(f"\nCalibrated DE markers (q < 0.05): {len(sig)} total | {len(rescued)} rescued over raw Welch:")
    print(de_table.groupby("group").head(4)[["group", "gene", "log2FC", "qval", "raw_qval", "rescued_by_rapid"]].to_string(index=False))


if __name__ == "__main__":
    main()
