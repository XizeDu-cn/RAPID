"""Command-line interface (``rapid``) for expression recovery, yield forecasting, DE, and BAM streaming."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from rapid.dictionaries import list_dictionaries, load_dictionary


def _cmd_list_dicts(_args: argparse.Namespace) -> int:
    rows = []
    for name in list_dictionaries():
        d = load_dictionary(name)
        rows.append(
            dict(
                name=d.name,
                file_key=name,
                species=d.species,
                chemistry=d.chemistry,
                n_genes=d.n_genes,
                global_mu=round(d.global_mu, 3),
                global_phi=round(d.global_phi, 3),
                u_ref=round(d.u_ref, 1),
            )
        )
    if not rows:
        print("No built-in dictionaries found.")
        return 0
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def _cmd_yield(args: argparse.Namespace) -> int:
    from rapid.io import MoleculeTable
    from rapid.yield_nav import plot_yield_curve, predict_yield

    mol = MoleculeTable.load_npz(args.molecules_npz) if args.molecules_npz else None
    folds = [float(x) for x in args.folds.split(",")]
    rep = predict_yield(
        molecules=mol,
        molecule_h5=args.molecule_h5,
        fold_grid=folds,
        n_samples=args.n_draws,
        max_epochs=args.epochs,
        device=args.device,
        seed=args.seed,
    )
    print(rep.recommendation_note)
    print(rep.curve.to_string(index=False))
    if args.out_csv:
        rep.curve.to_csv(args.out_csv, index=False)
    if args.out_plot:
        plot_yield_curve(rep, out_path=args.out_plot)
    return 0


def _cmd_recover(args: argparse.Namespace) -> int:
    import anndata as ad

    from rapid.io import MoleculeTable
    from rapid.model import fit_transform

    adata = ad.read_h5ad(args.input_h5ad)
    mol = MoleculeTable.load_npz(args.molecules_npz) if args.molecules_npz else None
    fit_transform(
        adata,
        molecule_h5=args.molecule_h5,
        bam_path=args.bam,
        molecules=mol,
        dictionary=args.dictionary,
        relative_depth=args.relative_depth,
        sequencing_saturation=args.saturation,
        n_draws=args.n_draws,
        backbone=args.backbone,
        max_epochs=args.epochs,
        device=args.device,
        seed=args.seed,
        verbose=True,
    )
    adata.write_h5ad(args.output_h5ad)
    print(json.dumps(adata.uns["rapid_info"], indent=2))
    return 0


def _cmd_de(args: argparse.Namespace) -> int:
    import anndata as ad

    from rapid.de import de

    adata = ad.read_h5ad(args.input_h5ad)
    res = de(
        adata,
        groupby=args.groupby,
        group1=args.group1,
        reference=args.reference,
        method=args.method,
    )
    res.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(res)} differential expression rows to {args.output_csv}")
    return 0


def _cmd_extract_bam(args: argparse.Namespace) -> int:
    from rapid.io import stream_bam_molecules

    barcodes = [l.strip() for l in open(args.barcodes) if l.strip()]
    genes_df = pd.read_csv(args.genes, sep="\t", header=None)
    gene_ids = genes_df.iloc[:, 0].astype(str).tolist()
    gene_names = genes_df.iloc[:, 1].astype(str).tolist() if genes_df.shape[1] >= 2 else gene_ids
    mol = stream_bam_molecules(
        args.bam,
        barcodes=barcodes,
        gene_ids=gene_ids,
        gene_names=gene_names,
        chemistry=args.chemistry,
    )
    mol.save_npz(args.output_npz)
    print(
        json.dumps(
            dict(
                n_cells=mol.n_cells,
                n_genes=mol.n_genes,
                n_molecules=mol.n_molecules,
                total_reads=mol.total_reads,
                sequencing_saturation=round(mol.sequencing_saturation, 4),
                output=args.output_npz,
            ),
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rapid",
        description="RAPID: Read-aware expression recovery and calibrated inference for UMI transcriptomics",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp_list = sub.add_parser("list-dicts", help="List bundled pre-computed detection dictionaries")
    sp_list.set_defaults(func=_cmd_list_dicts)

    sp_rec = sub.add_parser("recover", help="Run RAPID or RAPID-Dict on an AnnData (.h5ad) file")
    sp_rec.add_argument("-i", "--input-h5ad", required=True, help="Input low-depth .h5ad file")
    sp_rec.add_argument("-o", "--output-h5ad", required=True, help="Output .h5ad file with RAPID posteriors")
    sp_rec.add_argument("--molecule-h5", default=None, help="10x Cell Ranger molecule_info.h5 path")
    sp_rec.add_argument("--bam", default=None, help="Aligned BAM path (CB/CR, UB/UR, GX/GN tags)")
    sp_rec.add_argument("--molecules-npz", default=None, help="Pre-extracted MoleculeTable .npz path")
    sp_rec.add_argument("--dictionary", default="human_pbmc", help="Dictionary name or JSON path for RAPID-Dict")
    sp_rec.add_argument("--relative-depth", type=float, default=None, help="Optional target relative depth p in (0,1]")
    sp_rec.add_argument("--saturation", type=float, default=None, help="Optional scalar sequencing saturation S_obs")
    sp_rec.add_argument("--n-draws", type=int, default=10, help="Number of posterior count draws (default: 10)")
    sp_rec.add_argument("--backbone", default="mlp", choices=["mlp", "perceiver"])
    sp_rec.add_argument("--epochs", type=int, default=250)
    sp_rec.add_argument("--device", default="auto")
    sp_rec.add_argument("--seed", type=int, default=2026)
    sp_rec.set_defaults(func=_cmd_recover)

    sp_y = sub.add_parser("yield", help="Forecast top-up UMI and detected-gene curves from pilot molecules")
    sp_y.add_argument("--molecule-h5", default=None, help="10x Cell Ranger molecule_info.h5 path")
    sp_y.add_argument("--molecules-npz", default=None, help="Pre-extracted MoleculeTable .npz path")
    sp_y.add_argument("--folds", default="1,1.5,2,3,4,6,8,10", help="Comma-separated fold multipliers")
    sp_y.add_argument("--out-csv", default=None, help="Optional output CSV path for yield table")
    sp_y.add_argument("--out-plot", default=None, help="Optional output PNG/PDF path for diagnostic figure")
    sp_y.add_argument("--n-draws", type=int, default=10)
    sp_y.add_argument("--epochs", type=int, default=150)
    sp_y.add_argument("--device", default="auto")
    sp_y.add_argument("--seed", type=int, default=2026)
    sp_y.set_defaults(func=_cmd_yield)

    sp_de = sub.add_parser("de", help="Run Barnard-Rubin multiple-imputation differential expression")
    sp_de.add_argument("-i", "--input-h5ad", required=True, help="RAPID-processed .h5ad containing rapid_draws")
    sp_de.add_argument("-o", "--output-csv", required=True, help="Output CSV path")
    sp_de.add_argument("--groupby", required=True, help="Column in adata.obs defining groups")
    sp_de.add_argument("--group1", default=None, help="Target group (omit for all-clusters one-vs-rest)")
    sp_de.add_argument("--reference", default="rest", help="Reference group or 'rest'")
    sp_de.add_argument("--method", default="welch", choices=["welch", "wilcoxon"])
    sp_de.set_defaults(func=_cmd_de)

    sp_bam = sub.add_parser("extract-bam", help="Stream molecule read multiplicities from aligned BAM to .npz")
    sp_bam.add_argument("--bam", required=True, help="Input BAM path")
    sp_bam.add_argument("--barcodes", required=True, help="Filtered cell barcodes text file (one per line)")
    sp_bam.add_argument("--genes", required=True, help="Genes TSV file (gene_id [tab gene_symbol])")
    sp_bam.add_argument("--chemistry", default="10x_v3", help="Chemistry preset (10x_v3, 10x_v2, dropseq)")
    sp_bam.add_argument("-o", "--output-npz", required=True, help="Output MoleculeTable .npz path")
    sp_bam.set_defaults(func=_cmd_extract_bam)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
