"""End-to-end tests for RAPIDModel, posteriors (Eqs. 3-5, 8-10), save/load, and pretrained weights."""
import os
import tempfile

import anndata as ad
import numpy as np
import pytest

import rapid
from rapid.posterior import standalone_molecule_survival_prob

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_H5AD = os.path.join(REPO_ROOT, "examples", "demo_data", "pbmc_mini_p010.h5ad")
DEMO_MOL = os.path.join(REPO_ROOT, "examples", "demo_data", "pbmc_mini_p010_molecules.npz")


def test_molecule_aware_rapid_model_support_pi0_rates_and_save_load():
    adata = ad.read_h5ad(DEMO_H5AD)
    mol = rapid.MoleculeTable.load_npz(DEMO_MOL)

    model = rapid.RAPIDModel(max_epochs=25, batch_size=64, seed=2026)
    model.fit(counts=adata.X, molecules=mol)

    y_dense = adata.X.toarray()
    draws = model.sample_posterior(n_samples=10)
    assert draws.shape == (10, adata.n_obs, adata.n_vars)
    # Strict count-conservation inequality x >= y (Eq. 4)
    assert (draws >= y_dense[None, :, :]).all()

    pmean = model.posterior_mean()
    assert pmean.shape == y_dense.shape
    assert (pmean >= y_dense - 1e-5).all()

    pi0 = model.library_zero_prob()
    assert pi0.shape == y_dense.shape
    assert np.all((pi0 >= 0.0) & (pi0 <= 1.0))
    # Entries with y > 0 must have exact library-zero probability 0
    assert np.all(pi0[y_dense > 0] == 0.0)

    rates = model.sample_latent_rates(n_samples=5)
    assert rates.shape == (5, adata.n_obs, adata.n_vars)
    assert np.all(np.isfinite(rates) & (rates > 0.0))

    # Nested cumulative resequencing draws (Eq. 9)
    cum1 = model.predict_cumulative_counts(1.0, n_samples=5)
    cum3 = model.predict_cumulative_counts(3.0, n_samples=5)
    assert np.array_equal(cum1, np.repeat(y_dense[None, :, :], 5, axis=0))
    assert (cum3 >= y_dense[None, :, :]).all()
    assert (cum3.mean() >= y_dense.mean()) and (cum3.mean() <= draws.mean() + 1.0)

    # Standalone resequencing survival probability (Eq. 10)
    psurv = standalone_molecule_survival_prob(
        k=np.array([1, 3, 10]),
        m_g=np.array([0.5, 0.5, 0.5]),
        phi_g=np.array([2.0, 2.0, 2.0]),
        read_ratio_mb=4.0,
    )
    assert psurv[0] < psurv[1] < psurv[2]

    # Checkpoint save & reload parity (weights_only=True)
    with tempfile.TemporaryDirectory() as tmpd:
        model.save(tmpd)
        reloaded = rapid.RAPIDModel.load(tmpd, device=model.device)
        draws2 = reloaded.sample_posterior(counts=adata.X, n_samples=10, seed=2026)
        assert np.array_equal(draws, draws2)


def test_pretrained_human_pbmc_checkpoint_zero_shot():
    pre = rapid.RAPIDModel.from_pretrained("human_pbmc_mlp", relative_depth=0.10, device="cpu")
    assert pre.n_genes_ == 2000
    rng = np.random.default_rng(7)
    y_test = rng.poisson(0.2, size=(16, 2000)).astype(np.int32)
    draws = pre.sample_posterior(counts=y_test, n_samples=4, seed=2026)
    assert draws.shape == (4, 16, 2000)
    assert (draws >= y_test[None, :, :]).all()


def test_multilane_roundtrip_gem_groups_and_finite_cumulative_endpoint():
    import h5py
    import rapid.detection as dt

    # 1. Exact identity r_g(1.0) == 1.0 at target relative depth p = 1.0
    g_arr = np.repeat(np.arange(12), 8)
    k_arr = g_arr + 1
    res_p1 = dt.fit_ztnb_trend(g_arr, k_arr, 12, p=1.0)
    assert np.all(res_p1["r_g"] == 1.0)

    with tempfile.TemporaryDirectory() as tmpd:
        # 2. Multi-gem_group 10x H5 barcode disambiguation + duplicate UMI collapse
        h5_fn = os.path.join(tmpd, "multi_gem.h5")
        with h5py.File(h5_fn, "w") as h:
            h["barcodes"] = [b"ACGT"]
            h["barcode_idx"] = [0, 0, 0]
            h["gem_group"] = [1, 2, 2]
            h["umi"] = [11, 22, 22]
            h["feature_idx"] = [0, 0, 0]
            h["count"] = [2, 3, 4]
            h["gene_names"] = [b"G0"]
            h["gene_ids"] = [b"G0"]
        mol_gem = rapid.read_10x_molecule_h5(h5_fn, filter_pass_cells=False)
        assert mol_gem.barcodes == ["ACGT-1", "ACGT-2"]
        assert mol_gem.to_csr().toarray().tolist() == [[1], [1]]
        assert mol_gem.mol_reads.tolist() == [2, 7]

        # 3. Multi-lane save/load roundtrip parity
        rng = np.random.default_rng(42)
        n_c, n_g = 48, 10
        cells = np.repeat(np.arange(n_c), 14)
        genes = rng.integers(n_g, size=len(cells))
        lanes = np.array(["A", "B"] * (n_c // 2))
        reads = 1 + rng.poisson(np.where(cells % 2 == 0, 0.2, 1.6))
        gnames = [f"g{i}" for i in range(n_g)]
        mol = rapid.MoleculeTable(cells, genes, reads, n_c, n_g, [str(i) for i in range(n_c)], gnames, gnames)
        y_csr = mol.to_csr()

        m_lane = rapid.RAPIDModel(device="cpu", max_epochs=2, hidden_width=32, n_layers=1)
        m_lane.fit(
            molecules=mol,
            lane_labels=lanes,
            lane_relative_depths={"A": 0.10, "B": 0.50},
            n_bootstrap_rg=3,
            calibrate=False,
        )
        pm_orig = m_lane.posterior_mean(counts=y_csr, lane_labels=lanes, seed=2026)
        draws_orig = m_lane.sample_posterior(counts=y_csr, n_samples=4, lane_labels=lanes, seed=2026)

        ckpt_dir = os.path.join(tmpd, "ckpt")
        m_lane.save(ckpt_dir)
        m_re = rapid.RAPIDModel.load(ckpt_dir, device="cpu")
        assert m_re.lane_r_g_ is not None and m_re.lane_p_hat_ == {"A": 0.10, "B": 0.50}
        assert np.allclose(pm_orig, m_re.posterior_mean(counts=y_csr, lane_labels=lanes, seed=2026), atol=1e-7)
        assert np.array_equal(draws_orig, m_re.sample_posterior(counts=y_csr, n_samples=4, lane_labels=lanes, seed=2026))

        # 4. Finite-target count-only cumulative resequencing endpoint identity (p = 0.25 -> 4x == sample_posterior)
        m_dict = rapid.RAPIDModel(device="cpu", max_epochs=2, hidden_width=32, n_layers=1)
        m_dict.fit(counts=y_csr, gene_names=gnames, dictionary="human_pbmc", relative_depth=0.25, calibrate=False)
        d_target = m_dict.sample_posterior(counts=y_csr, n_samples=8, seed=99)
        c_target = m_dict.predict_cumulative_counts(4.0, counts=y_csr, n_samples=8, seed=99)
        c_mid = m_dict.predict_cumulative_counts(2.0, counts=y_csr, n_samples=8, seed=99)
        assert np.array_equal(c_target, d_target)
        assert (c_mid >= y_csr.toarray()[None, :, :]).all() and (c_mid <= d_target).all()
