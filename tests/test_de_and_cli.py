"""Tests for Barnard-Rubin calibrated DE, null FPR control, pseudobulk DE, Yield Navigator, and CLI."""
import os
import tempfile

import anndata as ad
import numpy as np
import pandas as pd

import rapid
from rapid.cli import main as cli_main

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_H5AD = os.path.join(REPO_ROOT, "examples", "demo_data", "pbmc_mini_p010.h5ad")
DEMO_MOL = os.path.join(REPO_ROOT, "examples", "demo_data", "pbmc_mini_p010_molecules.npz")


def test_calibrated_de_recovers_markers_and_controls_null_fpr():
    adata = ad.read_h5ad(DEMO_H5AD)
    mol = rapid.MoleculeTable.load_npz(DEMO_MOL)
    rapid.fit_transform(adata, molecules=mol, n_draws=10, max_epochs=30, seed=2026)

    # 1. Biological immune lineage DE (Monocyte vs rest)
    res_mono = rapid.tl.de(adata, groupby="cell_type", group1="Monocyte", reference="rest", method="welch")
    sig_genes = set(res_mono.loc[res_mono["qval"] < 0.05, "gene"])
    assert any(g in sig_genes for g in ("LYZ", "S100A8", "S100A9", "CST3", "FCN1"))

    # Wilcoxon MI-10 mode
    res_wilc = rapid.tl.de(adata, groupby="cell_type", group1="Monocyte", reference="rest", method="wilcoxon")
    assert len(res_wilc) == adata.n_vars

    # 2. Random within-lineage null split must control false positives (FPR <= 5%)
    t_idx = np.flatnonzero(adata.obs["cell_type"].to_numpy() == "T_NK")
    rng = np.random.default_rng(2026)
    perm = rng.permutation(t_idx)
    half = len(perm) // 2
    null_df = rapid.de_from_draws(
        adata.uns["rapid_draws"],
        perm[:half],
        perm[half : 2 * half],
        gene_names=list(adata.var_names),
        method="welch",
    )
    null_fpr = float((null_df["qval"] < 0.05).mean())
    assert null_fpr <= 0.05

    # 3. Donor-level pseudobulk DE (paired & unpaired)
    rng_d = np.random.default_rng(99)
    adata.obs["donor"] = rng_d.choice(["D1", "D2", "D3", "D4", "D5", "D6"], size=adata.n_obs)
    adata.obs["cond"] = np.where(adata.obs["donor"].isin(["D1", "D2", "D3"]), "case", "ctrl")
    pb_unpaired = rapid.tl.pseudobulk_de(adata, donor_col="donor", condition_col="cond", case_label="case", control_label="ctrl")
    assert len(pb_unpaired) == adata.n_vars
    assert float((pb_unpaired["qval"] < 0.05).mean()) <= 0.05


def test_cli_list_dicts_yield_recover_and_de():
    assert cli_main(["list-dicts"]) == 0

    with tempfile.TemporaryDirectory() as tmpd:
        yield_csv = os.path.join(tmpd, "yield.csv")
        yield_png = os.path.join(tmpd, "yield.png")
        assert (
            cli_main(
                [
                    "yield",
                    "--molecules-npz",
                    DEMO_MOL,
                    "--folds",
                    "1,2,4,8",
                    "--epochs",
                    "15",
                    "--out-csv",
                    yield_csv,
                    "--out-plot",
                    yield_png,
                ]
            )
            == 0
        )
        ydf = pd.read_csv(yield_csv)
        assert len(ydf) == 4
        assert os.path.isfile(yield_png)

        out_h5ad = os.path.join(tmpd, "recovered.h5ad")
        de_csv = os.path.join(tmpd, "de.csv")
        assert (
            cli_main(
                [
                    "recover",
                    "-i",
                    DEMO_H5AD,
                    "-o",
                    out_h5ad,
                    "--dictionary",
                    "human_pbmc",
                    "--saturation",
                    "0.28",
                    "--epochs",
                    "15",
                ]
            )
            == 0
        )
        assert cli_main(["de", "-i", out_h5ad, "-o", de_csv, "--groupby", "cell_type"]) == 0
        ddf = pd.read_csv(de_csv)
        assert {"group", "gene", "log2FC", "qval"}.issubset(ddf.columns)


def test_streaming_chan_golub_de_exact_parity_and_zero_variance_guard():
    adata = ad.read_h5ad(DEMO_H5AD)
    mol = rapid.MoleculeTable.load_npz(DEMO_MOL).align_to_anndata(adata)
    model = rapid.fit_transform(adata, molecules=mol, n_draws=10, max_epochs=25, seed=2026)

    # 1. Exact Chan-Golub-LeVeque chunked parity across prime mini-batches (batch_size=29) on identical draws,
    #    plus end-to-end streaming_de parity at matched RNG batch_size=128
    draws = adata.uns["rapid_draws"]
    labels = adata.obs["cell_type"].astype(str).to_numpy()
    raw_arr = adata.X.toarray()
    acc = rapid.ChanGolubWelchAccumulator(n_draws=draws.shape[0], n_genes=draws.shape[2], track_raw=True)
    for start in range(0, adata.n_obs, 29):
        acc.update(draws[:, start : start + 29, :], labels[start : start + 29], batch_raw=raw_arr[start : start + 29])
    chunk_2g = acc.finalize(gene_names=list(adata.var_names), group1="Monocyte", reference="rest")

    full_2g = rapid.tl.de(adata, groupby="cell_type", group1="Monocyte", reference="rest", method="welch")
    str_2g = rapid.tl.streaming_de(
        model, adata, groupby="cell_type", group1="Monocyte", reference="rest", n_draws=10, batch_size=128, seed=2026
    )
    mc = full_2g.set_index("gene").join(chunk_2g.set_index("gene"), lsuffix="_full", rsuffix="_chunk")
    assert np.allclose(mc["qval_full"].to_numpy(), mc["qval_chunk"].to_numpy(), atol=1e-13, rtol=1e-13)
    m2 = full_2g.set_index("gene").join(str_2g.set_index("gene"), lsuffix="_full", rsuffix="_str")
    assert np.allclose(m2["qval_full"].to_numpy(), m2["qval_str"].to_numpy(), atol=1e-13, rtol=1e-13)
    assert np.allclose(m2["log2FC_full"].to_numpy(), m2["log2FC_str"].to_numpy(), atol=1e-13, rtol=1e-13)

    # 2. All-group one-vs-rest single-pass parity across prime chunks (batch_size=29)
    full_ovr = rapid.tl.de(adata, groupby="cell_type", method="welch").set_index(["group", "gene"]).sort_index()
    chunk_ovr = acc.finalize(gene_names=list(adata.var_names)).set_index(["group", "gene"]).sort_index()
    assert np.allclose(full_ovr["qval"].to_numpy(), chunk_ovr["qval"].to_numpy(), atol=1e-13, rtol=1e-13)

    # 3. Zero-variance untestable gene guard (T_g == 0 -> pval == 1.0)
    zero_draws = np.zeros((5, 12, 3), dtype=np.int32)
    zero_draws[:, :6, 0] = 5
    zero_draws[:, 6:, 0] = 1
    zdf = rapid.de_from_draws(zero_draws, np.arange(6), np.arange(6, 12), gene_names=["DE", "ZeroA", "ZeroB"])
    zmap = zdf.set_index("gene")
    assert zmap.loc["ZeroA", "pval"] == 1.0
    assert zmap.loc["ZeroB", "pval"] == 1.0


def test_multilane_unequal_depth_shared_prior_and_bootstrap_rg():
    adata = ad.read_h5ad(DEMO_H5AD)
    mol_base = rapid.MoleculeTable.load_npz(DEMO_MOL).align_to_anndata(adata)

    rng = np.random.default_rng(2026)
    lanes = np.where(np.arange(adata.n_obs) % 2 == 0, "lane_deep", "lane_shallow")
    is_shal = lanes[mol_base.mol_cell] == "lane_shallow"
    k_uneven = mol_base.mol_reads.copy()
    k_uneven[is_shal] = rng.binomial(k_uneven[is_shal], 0.40)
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

    ad_u = adata.copy()
    ad_u.X = mol_uneven.to_csr()
    ad_u.obs["lane"] = lanes
    model = rapid.fit_transform(
        ad_u,
        molecules=mol_uneven,
        lane_key="lane",
        lane_relative_depths={"lane_deep": 0.25, "lane_shallow": 0.10},
        n_draws=10,
        max_epochs=25,
        seed=2026,
    )
    assert model.lane_r_g_ is not None
    assert float(model.lane_r_g_["lane_deep"].mean()) > float(model.lane_r_g_["lane_shallow"].mean())
    raw_dense = ad_u.X.toarray()
    assert (ad_u.uns["rapid_draws"] >= raw_dense[None, :, :]).all()

    tnk_deep = np.flatnonzero((ad_u.obs["cell_type"] == "T_NK") & (ad_u.obs["lane"] == "lane_deep"))
    tnk_shal = np.flatnonzero((ad_u.obs["cell_type"] == "T_NK") & (ad_u.obs["lane"] == "lane_shallow"))
    null_res = rapid.de_from_draws(
        ad_u.uns["rapid_draws"], tnk_shal, tnk_deep, gene_names=list(ad_u.var_names), raw_counts=ad_u.X
    )
    assert int((null_res["qval"] < 0.05).sum()) <= int((null_res["raw_qval"] < 0.05).sum())
