"""Unit tests for ZTNB detection estimation, exact S(p)->R(p) inversion, and dictionaries."""
import os
import tempfile

import numpy as np
import pytest

import rapid
from rapid.detection import (
    estimate_self_consistent_p_cap,
    fit_ztnb_trend,
    retention_ztnb,
)
from rapid.dictionaries import (
    apply_zero_concordance_guard,
    dictionary_recovery_and_saturation,
    list_dictionaries,
    load_dictionary,
    solve_p_from_saturation,
    solve_p_from_umi_ratio,
)
from rapid.io import MoleculeTable, downsample_molecules, get_compiled_bam_extractor


def test_retention_ztnb_monotonic_and_large_phi_stability():
    mu = np.array([0.8, 2.5, 6.0, 4.0])
    phi = np.array([0.5, 2.0, 10.0, 1e16])  # includes near-Poisson extreme phi
    r10 = retention_ztnb(mu, phi, 0.10)
    r25 = retention_ztnb(mu, phi, 0.25)
    r50 = retention_ztnb(mu, phi, 0.50)
    r100 = retention_ztnb(mu, phi, 1.00)
    assert np.all(np.isfinite(r10))
    assert np.all((0.0 < r10) & (r10 < r25) & (r25 < r50) & (r50 < r100))
    assert np.allclose(r100, 1.0, atol=1e-4)


def test_fit_ztnb_trend_target_p_and_blind_singleton_regularization():
    rng = np.random.default_rng(42)
    G = 30
    true_mu = np.linspace(1.0, 8.0, G)
    true_phi = np.full(G, 2.5)
    p_true = 0.20

    mol_g, mol_k = [], []
    for g in range(G - 2):
        # Simulate full-depth NB(mu, phi) then thin reads by p_true
        lam = rng.gamma(shape=true_phi[g], scale=true_mu[g] / true_phi[g], size=400)
        k_full = rng.poisson(lam)
        k_sub = rng.binomial(k_full, p_true)
        k_pos = k_sub[k_sub >= 1]
        mol_g.append(np.full(len(k_pos), g, dtype=np.int32))
        mol_k.append(k_pos.astype(np.int32))
    # Gene G-2: singleton-only edge case (all k == 1)
    mol_g.append(np.full(5, G - 2, dtype=np.int32))
    mol_k.append(np.ones(5, dtype=np.int32))
    # Gene G-1: zero detected molecules

    pos = np.concatenate(mol_g)
    k = np.concatenate(mol_k)

    fit_known = fit_ztnb_trend(pos, k, G, p=p_true)
    r_true = retention_ztnb(true_mu[: G - 2], true_phi[: G - 2], p_true)
    mae = float(np.abs(fit_known["r_g"][: G - 2] - r_true).mean())
    assert mae < 0.06

    fit_blind = fit_ztnb_trend(pos, k, G, p=None)
    rcap = fit_blind["r_g"]
    assert np.all(np.isfinite(rcap))
    # Singleton gene G-2 must NOT collapse to 0+ thanks to w_m = n_g / (n_g + 50) shrinkage
    assert rcap[G - 2] > 0.05
    p_cap = estimate_self_consistent_p_cap(np.bincount(pos, minlength=G), rcap)
    assert 0.05 <= p_cap <= 0.95


def test_bundled_dictionaries_and_saturation_inversion():
    dicts = list_dictionaries()
    assert "human_pbmc_consensus_4553" in dicts
    assert "mouse_neural_consensus_2457" in dicts

    hp = load_dictionary("human_pbmc")
    mn = load_dictionary("mouse_neural")
    assert hp.n_genes == 4553
    assert mn.n_genes == 2457

    genes = list(hp.mu.keys())[:200]
    mu_v, phi_v, matched = hp.match_genes(genes)
    assert matched.all()
    sbar = np.ones(len(genes), dtype=np.float64) / len(genes)

    R_true, S_true, rg_true = dictionary_recovery_and_saturation(mu_v, phi_v, sbar, 0.15)
    ysum = 10000.0 * sbar * rg_true
    p_inv, rg_inv, R_inv, S_inv = solve_p_from_saturation(mu_v, phi_v, ysum, S_true)
    assert abs(p_inv - 0.15) < 0.015
    assert abs(R_inv - R_true) < 0.015
    assert abs(S_inv - S_true) < 0.01

    p_umi, _, R_umi, _ = solve_p_from_umi_ratio(mu_v, phi_v, ysum, u_obs=hp.u_ref * R_true, u_ref=hp.u_ref)
    assert abs(R_umi - R_true) < 0.02

    # Mismatched random non-zero frequencies should trigger zero-concordance shrinkage (w < 0.5)
    rng = np.random.default_rng(0)
    rg_shrunk, w, rho0, tau_inf = apply_zero_concordance_guard(
        rng.uniform(0, 1, size=len(genes)), rg_true, hp.prevalence, genes
    )
    assert w < 0.5
    assert tau_inf > 1.2
    assert np.std(rg_shrunk) < np.std(rg_true)


def test_downsample_molecules_and_c_compiler():
    mol = MoleculeTable(
        mol_cell=np.array([0, 0, 1, 1, 2], dtype=np.int32),
        mol_gene=np.array([0, 1, 0, 2, 1], dtype=np.int32),
        mol_reads=np.array([10, 1, 5, 8, 3], dtype=np.int32),
        n_cells=3,
        n_genes=3,
        barcodes=["AAACCTGAGAAACCAT-1", "AAACCTGAGAAACCGC-1", "AAACCTGAGAAACCTA-1"],
        gene_ids=["G0", "G1", "G2"],
        gene_names=["LYZ", "CD3D", "MS4A1"],
    )
    sub = downsample_molecules(mol, 0.5, seed=123)
    assert sub.n_molecules <= mol.n_molecules
    assert (sub.to_csr().toarray() <= mol.to_csr().toarray()).all()

    with tempfile.TemporaryDirectory() as tmpd:
        p = os.path.join(tmpd, "m.npz")
        mol.save_npz(p)
        mol2 = MoleculeTable.load_npz(p)
        assert np.array_equal(mol.to_csr().toarray(), mol2.to_csr().toarray())

    exe = get_compiled_bam_extractor()
    if exe is not None:
        assert os.path.isfile(exe)


def test_stream_bam_molecules_c_and_python_parity():
    import gzip
    import struct
    from rapid.io import stream_bam_molecules

    def _make_bgzf_block(payload: bytes) -> bytes:
        comp = gzip.compress(payload)
        # Extract raw deflate body and CRC32/ISIZE from standard gzip frame
        raw_deflate = comp[10:-8]
        crc_isize = comp[-8:]
        bsize = 18 + len(raw_deflate) + 8 - 1
        hdr = struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize)
        return hdr + raw_deflate + crc_isize

    def _bam_record(cb: str, ub: str, gx: str, flag: int = 0) -> bytes:
        rname = b"r1\x00"
        aux = (
            b"CBZ" + cb.encode("ascii") + b"\x00"
            + b"UBZ" + ub.encode("ascii") + b"\x00"
            + b"GX Z"[:2] + b"Z" + gx.encode("ascii") + b"\x00"
        )
        core = struct.pack("<iiBBHHHiiii", 0, 100, len(rname), 60, 0, 0, flag, 0, -1, -1, 0)
        body = core + rname + aux
        return struct.pack("<I", len(body)) + body

    bcs = ["AAACCTGAGAAACCAT-1", "AAACCTGAGAAACCGC-1"]
    gids = ["ENSG000001", "ENSG000002"]
    gnms = ["LYZ", "CD3D"]

    bam_payload = (
        b"BAM\x01" + struct.pack("<i", 0) + struct.pack("<i", 1)
        + struct.pack("<i", 5) + b"chr1\x00" + struct.pack("<i", 10000)
        + _bam_record("AAACCTGAGAAACCAT-1", "ACGTACGTACGT", "ENSG000001")
        + _bam_record("AAACCTGAGAAACCAT-1", "ACGTACGTACGT", "ENSG000001")
        + _bam_record("AAACCTGAGAAACCAT-1", "ACGTACGTACGA", "ENSG000001")  # 1-mm directional merge -> 3 reads, 1 UMI!
        + _bam_record("AAACCTGAGAAACCGC-1", "TGCATGCATGCA", "ENSG000002")
        + _bam_record("AAACCTGAGAAACCGC-1", "AAAAAAAAAAAA", "ENSG000002")  # homopolymer filtered!
        + _bam_record("AAACCTGAGAAACCGC-1", "TGCATGCATGCA", "ENSG000002", flag=0x100)  # secondary filtered!
    )

    with tempfile.TemporaryDirectory() as tmpd:
        bam_p = os.path.join(tmpd, "mini.bam")
        with open(bam_p, "wb") as f:
            f.write(_make_bgzf_block(bam_payload) + _make_bgzf_block(b""))

        mol_c = stream_bam_molecules(bam_p, bcs, gids, gnms, chemistry="10x_v3", use_c_accelerator=True)
        mol_py = stream_bam_molecules(bam_p, bcs, gids, gnms, chemistry="10x_v3", use_c_accelerator=False)

        assert mol_c.n_molecules == 2
        assert mol_c.total_reads == 4
        assert np.array_equal(mol_c.to_csr().toarray(), np.array([[1, 0], [0, 1]], dtype=np.int32))
        assert np.array_equal(mol_c.mol_reads, np.array([3, 1], dtype=np.int32))
        assert np.array_equal(mol_c.mol_reads, mol_py.mol_reads)
        assert np.array_equal(mol_c.to_csr().toarray(), mol_py.to_csr().toarray())

