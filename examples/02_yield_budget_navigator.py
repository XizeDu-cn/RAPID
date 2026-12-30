#!/usr/bin/env python3
"""Quickstart 2: Pilot Sequencing Yield & Budget Navigator (`rapid.tl.predict_yield`).

Predicts cumulative detected UMIs and detected genes per cell across deeper sequencing
multipliers (1x to 10x) from a low-depth pilot library alone, without double-counting
already observed molecules (Equation 9).
"""
import os
import rapid

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_MOL = os.path.join(HERE, "demo_data", "pbmc_mini_p010_molecules.npz")


def main() -> None:
    mol = rapid.MoleculeTable.load_npz(DEMO_MOL)
    report = rapid.tl.predict_yield(
        molecules=mol,
        fold_grid=(1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0),
        n_samples=10,
        max_epochs=60,
    )
    print("\n=== RAPID Sequencing Yield & Budget Navigator ===")
    print(report.recommendation_note)
    print()
    print(
        report.curve[
            [
                "fold_multiplier",
                "reads_per_cell",
                "rapid_umis_per_cell",
                "rapid_detected_genes_per_cell",
                "rapid_fraction_cDNA_genes",
                "nblib_global_umis_per_cell",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
