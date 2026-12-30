#!/usr/bin/env python3
"""Quickstart 3: Count-only RAPID with Chemistry-Matched Amplification Profiles.

Demonstrates analyzing a deduplicated UMI count matrix when BAM / molecule_info.h5
files are unavailable, using bundled chemistry-matched ZTNB amplification profiles
(`human_pbmc`, 4,553 consensus genes), exact saturation-to-retention inversion, and
zero-count prevalence concordance shrinkage.
"""
import os
import anndata as ad
import rapid

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_H5AD = os.path.join(HERE, "demo_data", "pbmc_mini_p010.h5ad")
DEMO_MOL = os.path.join(HERE, "demo_data", "pbmc_mini_p010_molecules.npz")


def main() -> None:
    print("Bundled chemistry-matched amplification profiles:", rapid.list_dictionaries())
    adata = ad.read_h5ad(DEMO_H5AD)
    pilot_saturation = rapid.MoleculeTable.load_npz(DEMO_MOL).sequencing_saturation

    # Fit count-only RAPID anchored by scalar duplicate-read saturation S_obs
    rapid.fit_transform(
        adata,
        dictionary="human_pbmc",
        sequencing_saturation=pilot_saturation,
        n_draws=10,
        max_epochs=60,
    )
    print("Count-only RAPID fit summary:", adata.uns["rapid_info"])

    de_df = rapid.tl.de(adata, groupby="cell_type", group1="Monocyte", reference="rest")
    print("\nTop Monocyte markers from count-only RAPID:")
    print(de_df.head(8)[["gene", "log2FC", "qval", "raw_qval", "rescued_by_rapid"]].to_string(index=False))


if __name__ == "__main__":
    main()
