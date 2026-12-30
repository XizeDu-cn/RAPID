"""Molecule-level I/O: 10x molecule_info.h5 reader, streaming BAM tag extractor, and read subsampler.

Supports:
  - Direct loading of Cell Ranger ``molecule_info.h5`` (single-cell & Visium spatial)
  - High-throughput streaming BAM molecule extraction via auto-compiled C99+zlib binary
    (``rapid/csrc/bam_extract.c``) with automatic ``pysam`` / pure-Python BGZF fallback
  - Exact 1-mismatch directional UMI deduplication (matching STARsolo / UMI-tools)
  - Element-wise read-level binomial subsampling matching ``DropletUtils::downsampleReads``
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import os
import shutil
import struct
import subprocess
import tempfile
from typing import Sequence

import h5py
import numpy as np
import scipy.sparse as sp


@dataclass
class MoleculeTable:
    """In-memory representation of per-molecule read multiplicities aligned to (cells, genes).

    Attributes
    ----------
    mol_cell : np.ndarray, int32, shape (M,)
        Cell row index in ``0 .. n_cells - 1`` for each detected UMI molecule.
    mol_gene : np.ndarray, int32, shape (M,)
        Gene column index in ``0 .. n_genes - 1`` for each detected UMI molecule.
    mol_reads : np.ndarray, int32, shape (M,)
        Sequencing read multiplicity ``K >= 1`` originating from each molecule.
    n_cells : int
        Total number of cells / spots.
    n_genes : int
        Total number of genes.
    barcodes : list[str]
        Cell barcode strings of length ``n_cells``.
    gene_ids : list[str]
        Ensembl IDs or gene identifiers of length ``n_genes``.
    gene_names : list[str]
        Gene symbols of length ``n_genes``.
    """

    mol_cell: np.ndarray
    mol_gene: np.ndarray
    mol_reads: np.ndarray
    n_cells: int
    n_genes: int
    barcodes: list[str]
    gene_ids: list[str]
    gene_names: list[str]

    @property
    def n_molecules(self) -> int:
        return int(len(self.mol_reads))

    @property
    def total_reads(self) -> int:
        return int(self.mol_reads.astype(np.int64).sum())

    @property
    def sequencing_saturation(self) -> float:
        """Exact UMI sequencing saturation S = 1 - N_UMI / N_reads."""
        tot = self.total_reads
        if tot <= 0:
            return 0.0
        return float(np.clip(1.0 - self.n_molecules / tot, 0.0, 0.99999))

    def to_csr(self) -> sp.csr_matrix:
        """Aggregate detected molecules into an exact (n_cells, n_genes) UMI count matrix."""
        if self.n_molecules == 0:
            return sp.csr_matrix((self.n_cells, self.n_genes), dtype=np.int32)
        mat = sp.csr_matrix(
            (np.ones(self.n_molecules, dtype=np.int32), (self.mol_cell, self.mol_gene)),
            shape=(self.n_cells, self.n_genes),
            dtype=np.int32,
        )
        mat.sum_duplicates()
        return mat

    def subset(
        self,
        cell_indices: Sequence[int] | np.ndarray | None = None,
        gene_indices: Sequence[int] | np.ndarray | None = None,
    ) -> MoleculeTable:
        """Subset cells and/or genes in arbitrary order while remapping molecule indices."""
        if cell_indices is None:
            c_idx = np.arange(self.n_cells, dtype=np.int32)
        else:
            c_idx = np.asarray(cell_indices, dtype=np.int32)
        if gene_indices is None:
            g_idx = np.arange(self.n_genes, dtype=np.int32)
        else:
            g_idx = np.asarray(gene_indices, dtype=np.int32)

        c_lut = np.full(self.n_cells, -1, dtype=np.int32)
        c_lut[c_idx] = np.arange(len(c_idx), dtype=np.int32)
        g_lut = np.full(self.n_genes, -1, dtype=np.int32)
        g_lut[g_idx] = np.arange(len(g_idx), dtype=np.int32)

        mc = c_lut[self.mol_cell]
        mg = g_lut[self.mol_gene]
        keep = (mc >= 0) & (mg >= 0)
        mc, mg, mk = mc[keep], mg[keep], self.mol_reads[keep]
        order = np.lexsort((mg, mc))
        return MoleculeTable(
            mol_cell=mc[order].astype(np.int32),
            mol_gene=mg[order].astype(np.int32),
            mol_reads=mk[order].astype(np.int32),
            n_cells=len(c_idx),
            n_genes=len(g_idx),
            barcodes=[self.barcodes[i] for i in c_idx],
            gene_ids=[self.gene_ids[j] for j in g_idx],
            gene_names=[self.gene_names[j] for j in g_idx],
        )

    def align_to_anndata(self, adata) -> MoleculeTable:
        """Align MoleculeTable cell barcodes and gene identifiers/symbols to ``adata``."""
        def _strip_bc(b: str) -> str:
            return b.split("-")[0]

        bc_exact = {b: i for i, b in enumerate(self.barcodes)}
        bc_clean = {_strip_bc(b): i for i, b in enumerate(self.barcodes)}
        cell_idx = []
        for obs_bc in adata.obs_names:
            s = str(obs_bc)
            if s in bc_exact:
                cell_idx.append(bc_exact[s])
            elif _strip_bc(s) in bc_clean:
                cell_idx.append(bc_clean[_strip_bc(s)])
            else:
                raise KeyError(f"Cell barcode {s!r} from AnnData not found in MoleculeTable.")

        id_map = {gid: j for j, gid in enumerate(self.gene_ids)}
        nm_map: dict[str, int] = {}
        for j, nm in enumerate(self.gene_names):
            nm_map.setdefault(nm, j)

        gene_idx = []
        var_gene_ids = adata.var["gene_ids"].astype(str).tolist() if "gene_ids" in adata.var.columns else None
        for k, vname in enumerate(adata.var_names):
            vn = str(vname)
            if var_gene_ids is not None and var_gene_ids[k] in id_map:
                gene_idx.append(id_map[var_gene_ids[k]])
            elif vn in id_map:
                gene_idx.append(id_map[vn])
            elif vn in nm_map:
                gene_idx.append(nm_map[vn])
            else:
                raise KeyError(f"Gene {vn!r} from AnnData not found in MoleculeTable.")
        return self.subset(cell_indices=cell_idx, gene_indices=gene_idx)

    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            mol_cell=self.mol_cell,
            mol_gene=self.mol_gene,
            mol_reads=self.mol_reads,
            n_cells=self.n_cells,
            n_genes=self.n_genes,
            barcodes=np.array(self.barcodes, dtype=object),
            gene_ids=np.array(self.gene_ids, dtype=object),
            gene_names=np.array(self.gene_names, dtype=object),
        )

    @classmethod
    def load_npz(cls, path: str) -> MoleculeTable:
        d = np.load(path, allow_pickle=True)
        return cls(
            mol_cell=d["mol_cell"].astype(np.int32),
            mol_gene=d["mol_gene"].astype(np.int32),
            mol_reads=d["mol_reads"].astype(np.int32),
            n_cells=int(d["n_cells"]),
            n_genes=int(d["n_genes"]),
            barcodes=[str(x) for x in d["barcodes"].tolist()],
            gene_ids=[str(x) for x in d["gene_ids"].tolist()],
            gene_names=[str(x) for x in d["gene_names"].tolist()],
        )


def downsample_molecules(
    mol: MoleculeTable,
    prop: float,
    seed: int = 2026,
) -> MoleculeTable:
    """Element-wise binomial read thinning matching ``DropletUtils::downsampleReads``."""
    if not (0.0 < prop <= 1.0):
        raise ValueError(f"prop must be in (0, 1], got {prop}")
    if prop == 1.0:
        return mol
    rng = np.random.default_rng(seed)
    new_reads = rng.binomial(mol.mol_reads, float(prop)).astype(np.int32)
    kept = new_reads > 0
    return MoleculeTable(
        mol_cell=mol.mol_cell[kept].copy(),
        mol_gene=mol.mol_gene[kept].copy(),
        mol_reads=new_reads[kept],
        n_cells=mol.n_cells,
        n_genes=mol.n_genes,
        barcodes=list(mol.barcodes),
        gene_ids=list(mol.gene_ids),
        gene_names=list(mol.gene_names),
    )


def _decode_str_array(arr: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def read_10x_molecule_h5(
    h5_path: str,
    filter_pass_cells: bool = True,
    feature_type: str = "Gene Expression",
    barcodes_keep: Sequence[str] | None = None,
) -> MoleculeTable:
    """Read 10x Genomics Cell Ranger ``molecule_info.h5`` (v2, v3, v3.1, GEM-X v4, aggr, and Visium)."""
    with h5py.File(h5_path, "r") as f:
        raw_bcs = _decode_str_array(f["barcodes"][:])
        bc_idx = f["barcode_idx"][:].astype(np.int64)
        feat_idx = f["feature_idx"][:].astype(np.int32) if "feature_idx" in f else f["gene"][:].astype(np.int32)
        reads = f["count"][:].astype(np.int32) if "count" in f else f["reads"][:].astype(np.int32)
        umis = f["umi"][:].astype(np.int64) if "umi" in f else None
        has_gem = "gem_group" in f
        gem = f["gem_group"][:].astype(np.int64) if has_gem else None
        pf = (
            f["barcode_info"]["pass_filter"][:]
            if (filter_pass_cells and "barcode_info" in f and "pass_filter" in f["barcode_info"])
            else None
        )

        if "features" in f:
            fg = f["features"]
            gene_ids = _decode_str_array(fg["id"][:])
            gene_names = _decode_str_array(fg["name"][:])
            ftypes = _decode_str_array(fg["feature_type"][:]) if "feature_type" in fg else None
        else:
            gene_ids = _decode_str_array(f["gene_ids"][:])
            gene_names = _decode_str_array(f["gene_names"][:])
            ftypes = None

    if has_gem and gem is not None:
        gem_parts = [gem]
        if pf is not None and pf.ndim == 2 and pf.shape[1] >= 2:
            gem_parts.append(pf[:, 1].astype(np.int64))
        uniq_gems = np.unique(np.concatenate(gem_parts)) if any(len(p) > 0 for p in gem_parts) else np.array([1], dtype=np.int64)
        g_stride = int(len(uniq_gems))
        mol_gslot = np.searchsorted(uniq_gems, gem) if len(gem) > 0 else np.zeros(0, dtype=np.int64)
        mol_ckey = bc_idx * g_stride + mol_gslot
    else:
        uniq_gems = np.array([1], dtype=np.int64)
        g_stride = 1
        mol_ckey = bc_idx.copy()

    def _format_cell_barcode(b_i: int, g_slot: int) -> str:
        base = raw_bcs[b_i]
        if not has_gem:
            return base
        gg = int(uniq_gems[g_slot])
        if "-" in base:
            if g_stride == 1 or base.endswith(f"-{gg}"):
                return base
            return f"{base.split('-')[0]}-{gg}"
        return f"{base}-{gg}"

    if barcodes_keep is not None:
        clean_to_orig = {b.split("-")[0]: i for i, b in enumerate(raw_bcs)}
        exact_to_orig = {b: i for i, b in enumerate(raw_bcs)}
        gg_to_slot = {int(gg): s for s, gg in enumerate(uniq_gems)}
        obs_slots_by_bc: dict[int, list[int]] = {}
        if g_stride > 1 and len(mol_ckey) > 0:
            for ck_u in np.unique(mol_ckey):
                obs_slots_by_bc.setdefault(int(ck_u // g_stride), []).append(int(ck_u % g_stride))
        keep_ckeys_list: list[int] = []
        out_bcs: list[str] = []
        for b in barcodes_keep:
            bs = str(b)
            seq = bs.split("-")[0]
            suf = bs.rsplit("-", 1)[1] if "-" in bs else None
            if has_gem and suf is not None and suf.lstrip("-").isdigit() and int(suf) in gg_to_slot and seq in clean_to_orig:
                keep_ckeys_list.append(clean_to_orig[seq] * g_stride + gg_to_slot[int(suf)])
                out_bcs.append(bs)
            elif bs in exact_to_orig and g_stride == 1:
                keep_ckeys_list.append(exact_to_orig[bs] * g_stride)
                out_bcs.append(bs)
            elif seq in clean_to_orig:
                b_i = clean_to_orig[seq]
                slots = obs_slots_by_bc.get(b_i, [0])
                keep_ckeys_list.append(b_i * g_stride + slots[0])
                out_bcs.append(bs)
        keep_ckeys = np.array(keep_ckeys_list, dtype=np.int64)
        ckey_order = np.argsort(keep_ckeys, kind="stable")
        keep_ckeys_sorted = keep_ckeys[ckey_order]
        rank_to_cell = ckey_order.astype(np.int32)
    else:
        if pf is not None:
            if has_gem and pf.ndim == 2 and pf.shape[1] >= 2:
                pf_slot = np.searchsorted(uniq_gems, pf[:, 1].astype(np.int64))
                keep_ckeys_sorted = np.unique(pf[:, 0].astype(np.int64) * g_stride + pf_slot)
            else:
                keep_ckeys_sorted = np.unique(pf[:, 0].astype(np.int64) * g_stride)
        else:
            keep_ckeys_sorted = np.unique(mol_ckey)
        out_bcs = [_format_cell_barcode(int(ck // g_stride), int(ck % g_stride)) for ck in keep_ckeys_sorted]
        rank_to_cell = np.arange(len(keep_ckeys_sorted), dtype=np.int32)

    if ftypes is not None and feature_type:
        keep_g_arr = np.array([j for j, ft in enumerate(ftypes) if ft == feature_type], dtype=np.int32)
    else:
        keep_g_arr = np.arange(len(gene_ids), dtype=np.int32)

    g_lut = np.full(len(gene_ids), -1, dtype=np.int32)
    g_lut[keep_g_arr] = np.arange(len(keep_g_arr), dtype=np.int32)

    if len(keep_ckeys_sorted) == 0 or len(mol_ckey) == 0:
        mc = np.zeros(0, dtype=np.int32)
        mg = np.zeros(0, dtype=np.int32)
        mk = np.zeros(0, dtype=np.int32)
    else:
        pos = np.searchsorted(keep_ckeys_sorted, mol_ckey)
        pos_clipped = np.minimum(pos, len(keep_ckeys_sorted) - 1)
        in_cells = (pos < len(keep_ckeys_sorted)) & (keep_ckeys_sorted[pos_clipped] == mol_ckey)
        mg_all = g_lut[feat_idx]
        valid = in_cells & (mg_all >= 0) & (reads > 0)
        mc = rank_to_cell[pos_clipped[valid]]
        mg = mg_all[valid]
        mk = reads[valid]

        if umis is not None and len(mc) > 1:
            mu = umis[valid]
            order = np.lexsort((mu, mg, mc))
            mc, mg, mu, mk = mc[order], mg[order], mu[order], mk[order]
            dup = (mc[1:] == mc[:-1]) & (mg[1:] == mg[:-1]) & (mu[1:] == mu[:-1])
            if np.any(dup):
                starts = np.r_[0, np.flatnonzero(~dup) + 1]
                mc = mc[starts]
                mg = mg[starts]
                mk = np.add.reduceat(mk.astype(np.int64), starts).astype(np.int32)
        elif len(mc) > 1:
            order = np.lexsort((mg, mc))
            mc, mg, mk = mc[order], mg[order], mk[order]

    return MoleculeTable(
        mol_cell=mc.astype(np.int32),
        mol_gene=mg.astype(np.int32),
        mol_reads=mk.astype(np.int32),
        n_cells=len(out_bcs),
        n_genes=len(keep_g_arr),
        barcodes=out_bcs,
        gene_ids=[gene_ids[j] for j in keep_g_arr],
        gene_names=[gene_names[j] for j in keep_g_arr],
    )


def _encode_dna_2bit(seq: str, length: int) -> int | None:
    lut = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}
    code = 0
    if len(seq) < length:
        return None
    for i in range(length):
        b = lut.get(seq[i])
        if b is None:
            return None
        code = (code << 2) | b
    return code


def directional_dedup_umi_group(umis: np.ndarray, counts: np.ndarray, umi_len: int) -> int:
    """1-mismatch directional UMI adjacency deduplication (UMI-tools / STARsolo directional rule):
    UMI B is merged into UMI A iff Hamming(A, B) == 1 and count(A) >= 2 * count(B) - 1,
    returning total deduplicated molecules and updating ``counts`` in-place onto roots.
    """
    m = len(umis)
    if m <= 1:
        return m
    order = np.argsort(-counts, kind="stable")
    u_srt = umis[order]
    c_srt = counts[order].copy()
    code_to_pos = {int(u): idx for idx, u in enumerate(u_srt)}
    adj: list[list[int]] = [[] for _ in range(m)]
    for i in range(m):
        u = int(u_srt[i])
        ci = int(c_srt[i])
        for pos in range(umi_len):
            shift = 2 * pos
            orig = (u >> shift) & 3
            base = u & ~(3 << shift)
            for alt in range(4):
                if alt == orig:
                    continue
                nb = base | (alt << shift)
                j = code_to_pos.get(nb)
                if j is not None and j > i and ci >= 2 * int(c_srt[j]) - 1:
                    adj[i].append(j)

    visited = [False] * m
    roots: list[int] = []
    for i in range(m):
        if visited[i]:
            continue
        visited[i] = True
        stack = [i]
        total_c = 0
        while stack:
            cur = stack.pop()
            total_c += int(c_srt[cur])
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        c_srt[i] = total_c
        roots.append(i)
    counts[: len(roots)] = c_srt[roots]
    return len(roots)


def _collapse_raw_keys_directional(
    keys: np.ndarray,
    cnts: np.ndarray,
    umi_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse sorted 64-bit (cb << 40 | gene << 24 | umi) tuples via directional UMI dedup."""
    if len(keys) == 0:
        z = np.zeros(0, dtype=np.int32)
        return z, z, z
    cb_gene = keys >> 24
    umi_arr = (keys & 0xFFFFFF).astype(np.uint32)
    split_pts = np.flatnonzero(np.diff(cb_gene) != 0) + 1
    starts = np.r_[0, split_pts]
    ends = np.r_[split_pts, len(keys)]

    out_cell = []
    out_gene = []
    out_reads = []
    for s, e in zip(starts, ends):
        cbg = int(cb_gene[s])
        cid = int(cbg >> 16)
        gid = int(cbg & 0xFFFF)
        if e - s == 1:
            out_cell.append(cid)
            out_gene.append(gid)
            out_reads.append(int(cnts[s]))
        else:
            c_slice = cnts[s:e].copy()
            n_keep = directional_dedup_umi_group(umi_arr[s:e], c_slice, umi_len)
            for r_idx in range(n_keep):
                out_cell.append(cid)
                out_gene.append(gid)
                out_reads.append(int(c_slice[r_idx]))
    return (
        np.array(out_cell, dtype=np.int32),
        np.array(out_gene, dtype=np.int32),
        np.array(out_reads, dtype=np.int32),
    )


def get_compiled_bam_extractor() -> str | None:
    """Compile ``rapid/csrc/bam_extract.c`` on demand if a C compiler and zlib are available."""
    c_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
    c_src = os.path.join(c_dir, "bam_extract.c")
    if not os.path.exists(c_src):
        return None
    bin_path = os.path.join(c_dir, f"bam_extract_bin_{os.uname().sysname.lower()}_{os.uname().machine.lower()}")
    if os.path.exists(bin_path) and os.path.getmtime(bin_path) >= os.path.getmtime(c_src):
        return bin_path
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return None
    try:
        subprocess.run([cc, "-O3", c_src, "-lz", "-o", bin_path], check=True, capture_output=True)
        return bin_path
    except Exception:
        return None


def _stream_bam_python_fallback(
    bam_path: str,
    barcodes: list[str],
    gene_lookup: dict[str, int],
    bc_len: int,
    umi_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python BGZF/BAM parser fallback (uses pysam when available, else gzip+struct)."""
    bc_map = {b.split("-")[0][:bc_len]: i for i, b in enumerate(barcodes)}
    counts_dict: dict[int, int] = {}

    try:
        import pysam  # type: ignore

        with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as sam:
            for aln in sam.fetch(until_eof=True):
                if aln.flag & 0x904:
                    continue
                gx = aln.get_tag("GX") if aln.has_tag("GX") else (aln.get_tag("GN") if aln.has_tag("GN") else None)
                if not gx or gx == "-" or ";" in str(gx):
                    continue
                gid = gene_lookup.get(str(gx), -1)
                if gid < 0:
                    continue
                ub = aln.get_tag("UB") if aln.has_tag("UB") else (aln.get_tag("UR") if aln.has_tag("UR") else None)
                cb = aln.get_tag("CB") if aln.has_tag("CB") else (aln.get_tag("CR") if aln.has_tag("CR") else None)
                if not ub or not cb:
                    continue
                umi_s = str(ub)
                if len(umi_s) < umi_len or len(set(umi_s[:umi_len].upper())) == 1:
                    continue
                umi_int = _encode_dna_2bit(umi_s, umi_len)
                if umi_int is None:
                    continue
                cid = bc_map.get(str(cb).split("-")[0][:bc_len], -1)
                if cid < 0:
                    continue
                key = (int(cid) << 40) | (int(gid) << 24) | int(umi_int)
                counts_dict[key] = counts_dict.get(key, 0) + 1
    except ImportError:
        with gzip.open(bam_path, "rb") as gz:
            if gz.read(4) != b"BAM\x01":
                raise ValueError(f"{bam_path} is not a valid BAM file.")
            (l_text,) = struct.unpack("<i", gz.read(4))
            if l_text > 0:
                gz.read(l_text)
            (n_ref,) = struct.unpack("<i", gz.read(4))
            for _ in range(n_ref):
                (l_name,) = struct.unpack("<i", gz.read(4))
                gz.read(l_name + 4)
            type_sz = {b"A": 1, b"c": 1, b"C": 1, b"s": 2, b"S": 2, b"i": 4, b"I": 4, b"f": 4, b"d": 8}
            while True:
                hdr = gz.read(4)
                if not hdr:
                    break
                (block_sz,) = struct.unpack("<I", hdr)
                rec = gz.read(block_sz)
                if len(rec) < 32:
                    continue
                n_cigar, flag = struct.unpack_from("<HH", rec, 12)
                if flag & 0x904:
                    continue
                l_rn = rec[8]
                (l_seq,) = struct.unpack_from("<i", rec, 16)
                aux = 32 + l_rn + 4 * n_cigar + ((l_seq + 1) >> 1) + l_seq
                tags: dict[bytes, str] = {}
                while aux + 3 <= block_sz:
                    tag = rec[aux : aux + 2]
                    vt = rec[aux + 2 : aux + 3]
                    aux += 3
                    if vt in (b"Z", b"H"):
                        end = rec.find(b"\x00", aux)
                        if end < 0:
                            break
                        if vt == b"Z" and tag in (b"GX", b"GN", b"CB", b"CR", b"UB", b"UR"):
                            tags[tag] = rec[aux:end].decode("ascii", errors="ignore")
                        aux = end + 1
                    elif vt == b"B":
                        sub_t = rec[aux : aux + 1]
                        (cnt_b,) = struct.unpack_from("<I", rec, aux + 1)
                        aux += 5 + cnt_b * type_sz.get(sub_t, 1)
                    else:
                        esz = type_sz.get(vt, 0)
                        if esz == 0:
                            break
                        aux += esz
                gx = tags.get(b"GX") or tags.get(b"GN")
                if not gx or gx == "-" or ";" in gx:
                    continue
                gid = gene_lookup.get(gx, -1)
                if gid < 0:
                    continue
                ub = tags.get(b"UB") or tags.get(b"UR")
                cb = tags.get(b"CB") or tags.get(b"CR")
                if not ub or not cb or len(ub) < umi_len or len(set(ub[:umi_len].upper())) == 1:
                    continue
                umi_int = _encode_dna_2bit(ub, umi_len)
                if umi_int is None:
                    continue
                cid = bc_map.get(cb.split("-")[0][:bc_len], -1)
                if cid < 0:
                    continue
                key = (int(cid) << 40) | (int(gid) << 24) | int(umi_int)
                counts_dict[key] = counts_dict.get(key, 0) + 1

    if not counts_dict:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32)
    sorted_items = sorted(counts_dict.items(), key=lambda kv: kv[0])
    keys = np.array([k for k, _ in sorted_items], dtype=np.uint64)
    cnts = np.array([v for _, v in sorted_items], dtype=np.int32)
    return keys, cnts


def stream_bam_molecules(
    bam_path: str,
    barcodes: Sequence[str],
    gene_ids: Sequence[str],
    gene_names: Sequence[str] | None = None,
    chemistry: str = "10x_v3",
    umi_len: int | None = None,
    use_c_accelerator: bool = True,
) -> MoleculeTable:
    """Stream per-molecule read multiplicities directly from an aligned BAM file.

    Supports Cell Ranger ``possorted_genome_bam.bam`` and STARsolo BAMs, automatically
    compiling ``rapid/csrc/bam_extract.c`` (>10M reads/sec) when a C compiler is present
    and falling back to ``pysam`` / Python BGZF otherwise.
    """
    bc_list = [str(b) for b in barcodes]
    gid_list = [str(g) for g in gene_ids]
    gnm_list = [str(g) for g in gene_names] if gene_names is not None else list(gid_list)

    chem_low = chemistry.lower()
    is_dropseq = "dropseq" in chem_low or "drop-seq" in chem_low
    bc_len = 12 if is_dropseq else 16
    if umi_len is None:
        if is_dropseq:
            umi_len = 8
        elif "v2" in chem_low:
            umi_len = 10
        else:
            umi_len = 12

    bin_exe = get_compiled_bam_extractor() if use_c_accelerator else None
    valid_2bit_bcs = [_encode_dna_2bit(b.split("-")[0], bc_len) for b in bc_list]

    if bin_exe is not None and all(c is not None for c in valid_2bit_bcs) and len(gid_list) < 65535:
        with tempfile.TemporaryDirectory() as tmpd:
            genes_txt = os.path.join(tmpd, "genes.txt")
            codes_bin = os.path.join(tmpd, "codes.u32.bin")
            out_keys = os.path.join(tmpd, "keys.u64")
            out_cnts = os.path.join(tmpd, "cnts.i32")
            out_stats = os.path.join(tmpd, "stats.json")
            with open(genes_txt, "w") as fg:
                for gid in gid_list:
                    fg.write(f"{gid}\n")
            np.array(valid_2bit_bcs, dtype=np.uint32).tofile(codes_bin)
            mode_arg = "dropseq" if is_dropseq else "whitelist"
            subprocess.run(
                [bin_exe, bam_path, genes_txt, mode_arg, codes_bin, str(umi_len), out_keys, out_cnts, out_stats],
                check=True,
            )
            keys = np.fromfile(out_keys, dtype=np.uint64)
            cnts = np.fromfile(out_cnts, dtype=np.int32)
            # If BAM used gene symbols (GN:Z) rather than Ensembl IDs (GX:Z) and returned 0 reads, retry with gene_names
            stats_d = json.load(open(out_stats))
            if stats_d.get("exonic_gene_reads", 0) == 0 and gnm_list != gid_list:
                with open(genes_txt, "w") as fg:
                    for gnm in gnm_list:
                        fg.write(f"{gnm}\n")
                subprocess.run(
                    [bin_exe, bam_path, genes_txt, mode_arg, codes_bin, str(umi_len), out_keys, out_cnts, out_stats],
                    check=True,
                )
                keys = np.fromfile(out_keys, dtype=np.uint64)
                cnts = np.fromfile(out_cnts, dtype=np.int32)
    else:
        gene_lookup = {g: j for j, g in enumerate(gid_list)}
        for j, g in enumerate(gnm_list):
            gene_lookup.setdefault(g, j)
        keys, cnts = _stream_bam_python_fallback(bam_path, bc_list, gene_lookup, bc_len, umi_len)

    mc, mg, mk = _collapse_raw_keys_directional(keys, cnts, umi_len)
    order = np.lexsort((mg, mc))
    return MoleculeTable(
        mol_cell=mc[order],
        mol_gene=mg[order],
        mol_reads=mk[order],
        n_cells=len(bc_list),
        n_genes=len(gid_list),
        barcodes=bc_list,
        gene_ids=gid_list,
        gene_names=gnm_list,
    )
