#!/usr/bin/env python3
"""Render integrated Extended Data Fig. 7 (a–h, 180 x 222 mm) with v1 long-read cell × gene data."""
from __future__ import annotations

import json
import os
import sys

import marsilea as ma
import marsilea.plotter as mp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rapid_data as D
import astra_panels as LR
import rapid_style as S

S.setup()


pairs = D.load_p8("e5_perceiver_unify/p8_e5_cite14_mlp.csv")
facs = D.load("C_*/P6_posthoc_17表/table_12_citeseq_facs_gating_calibration.csv")
cz_cell = D.load("A_*/plotdata_fig5bc_credible_zeros_cells.csv.gz")
cal_all = D.load("B_*/wave0_directions/dir2_credible_zeros_calibration.csv")
vis_met = D.load_p8("e6_e7_realworld/p8_e7_visium_spatial_metrics.csv")
vis_null = D.load_p14("p15_visium_null_morans_fair.csv")


SELF = "Self-MLP+selfcalib"
C_SAVER = S.method_color("SAVER")
POOL_OF = {"SAVER": "SAVER-official-estimate", "scVI": "scVI-R0", "scPRINT": "scPRINT-native"}
LAB_OF = {"SAVER": "SAVER", "scVI": "scVI", "Sanity-MI": "Sanity (MI)"}

H = 222.0
nums = {}
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


# ==============================================================================
# Row 1 (a, b, c): 24-setting library-zero ECE (a), 10-marker CITE-seq ADT enrichment (b), 8-pop gating (c)
# ==============================================================================
CAL_ALL_SPECS = [
    ("RAPID-CredibleZero (Exact Calibrated)", "RAPID", S.C_SELF),
    ("SAVER (Poisson Exp(-lambda))", "SAVER", S.method_color("SAVER")),
    ("SAVER-MI (50-Draw Empirical)", "SAVER (MI)", S.method_color("SAVER-MI")),
    ("Sanity-MI (10-Draw Exp(-lambda))", "Sanity (MI)", S.method_color("Sanity-MI")),
    ("scVI (Exp(-lambda))", "scVI", S.method_color("scVI")),
    ("DCA (Exp(-lambda))", "DCA", S.method_color("DCA")),
    ("MAGIC (Exp(-lambda))", "MAGIC", S.method_color("MAGIC")),
    ("ALRA (Exp(-lambda))", "ALRA", S.method_color("ALRA")),
    ("RECODE (Exp(-lambda))", "RECODE", S.method_color("RECODE")),
    ("AutoClass (Exp(-lambda))", "AutoClass", S.method_color("AutoClass")),
    ("DeepImpute (Exp(-lambda))", "DeepImpute", S.method_color("DeepImpute")),
    ("Sanity (Exp(-lambda))", "Sanity", S.method_color("Sanity")),
    ("scImpute (Exp(-lambda))", "scImpute", S.method_color("scImpute")),
    ("scPRINT (Exp(-lambda))", "scPRINT", S.method_color("scPRINT")),
    ("scFoundation (Exp(-lambda))", "scFoundation", S.method_color("scFoundation")),
]
cal_avail = [(m, l, c) for m, l, c in CAL_ALL_SPECS if (cal_all.method == m).any()]
cal_med = {m: float(cal_all[cal_all.method == m].ece_10bin.median()) for m, _, _ in cal_avail}
cal_avail = sorted(cal_avail, key=lambda t: cal_med[t[0]])
ROW1_ED_Y = 8.0
ROW1_ED_LBL_Y = 1.0 - 5.2 / H
ax = ax_mm(21.5, ROW1_ED_Y, 19.5, 36.0)
for idx_c, (m_c, l_c, col_c) in enumerate(cal_avail):
    vv = cal_all[cal_all.method == m_c].ece_10bin.to_numpy()
    S.box(ax, idx_c, vv, col_c, width=0.66, log=True, horizontal=True, show_points=False)
ax.set_xscale("log")
ax.set_xlim(4e-4, 1.0)
ax.set_xticks([1e-3, 1e-2, 1e-1])
ax.set_xticklabels(["10$^{-3}$", "10$^{-2}$", "10$^{-1}$"], fontsize=S.FS_TICK)
ax.minorticks_off()
ax.set_yticks(range(len(cal_avail)))
ax.set_yticklabels([l_c for _, l_c, _ in cal_avail], fontsize=S.FS_TICK)
for tl, (_, l_c, _) in zip(ax.get_yticklabels(), cal_avail):
    tl.set_color(S.C_LABEL)
    if l_c == "RAPID":
        tl.set_fontweight("bold")
ax.set_ylim(len(cal_avail) - 0.4, -0.6)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Library-zero ECE (n = 24)", fontsize=S.FS_AXIS)
fig.text(3.5 / 180.0, ROW1_ED_LBL_Y, "a", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# Panel b: 10 valid surface markers
N_MIN = 10
C_PS = (0.25, 0.10)
rows = []
cell = cz_cell[cz_cell.panel == "Fig5b_CITEseq"]
for g in cell.gene_or_target.unique():
    for p in C_PS:
        s = cell[(cell.gene_or_target == g) & (cell.p == p)]
        lo = s[s.rapid_credible_zero_p0 < 0.80].orthogonal_value_log1p_protein
        hi = s[s.rapid_credible_zero_p0 >= 0.80].orthogonal_value_log1p_protein
        ok = len(lo) >= N_MIN
        rows.append({
            "gene": g, "p": p, "n_lo": int(len(lo)), "n_hi": int(len(hi)),
            "ratio": float(lo.mean() / hi.mean()) if ok else np.nan,
            "mwu_p": float(mannwhitneyu(lo, hi).pvalue) if ok else np.nan,
        })
cz = pd.DataFrame(rows)
cz_p10_valid = cz[(cz.p == 0.10) & cz.ratio.notna()].sort_values("ratio", ascending=False)
order = cz_p10_valid.gene.tolist()

ax = ax_mm(52.0, ROW1_ED_Y, 21.5, 36.0)
for y, g in enumerate(order):
    r25 = cz[(cz.gene == g) & (cz.p == 0.25)].iloc[0]
    r10 = cz[(cz.gene == g) & (cz.p == 0.10)].iloc[0]
    if np.isfinite(r25.ratio) and np.isfinite(r10.ratio):
        ax.plot([r25.ratio, r10.ratio], [y, y], color=S._mix(S.C_SELF, "white", 0.45), lw=0.75, zorder=2)
    for p, filled in ((0.25, False), (0.10, True)):
        r = cz[(cz.gene == g) & (cz.p == p)].iloc[0]
        if np.isfinite(r.ratio):
            ax.scatter(r.ratio, y, s=10.5, color=S.C_SELF if filled else "white",
                       edgecolor=S.C_SELF, lw=0.75, zorder=3)
S.ref_line(ax, x=1)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=S.FS_TICK, fontstyle="italic")
ax.set_ylim(len(order) - 0.4, -0.6)
ax.set_xscale("log")
ax.set_xlim(0.85, 5.6)
ax.set_xticks([1, 2, 4])
ax.set_xticklabels(["1", "2", "4"], fontsize=S.FS_TICK)
ax.minorticks_off()
ax.set_xlabel("Mean log(1 + ADT) ratio\n($\\pi_0 < 0.8$ / $\\geq 0.8$)", fontsize=S.FS_AXIS)
ax.scatter([], [], s=10, color="white", edgecolor=S.C_SELF, lw=0.70, label="25% reads")
ax.scatter([], [], s=10, color=S.C_SELF, edgecolor=S.C_SELF, lw=0.70, label="10% reads")
ax.legend(loc="lower right", handletextpad=0.15, borderaxespad=0.15, fontsize=S.FS_LEGEND)
fig.text(43.5 / 180.0, ROW1_ED_LBL_Y, "b", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# Panel c: 8-population protein-gating AUROC & Brier calibration loss
B_METHODS = [
    ("Truth_X0", "Full depth", S.C_TRUTH),
    ("Raw_Y", "Raw counts", S.C_RAW),
    (SELF, "RAPID", S.C_SELF),
    ("SAVER-official-sample", "SAVER (MI)", C_SAVER),
] + [(POOL_OF.get(m, m), LAB_OF.get(m, m), S.method_color(m)) for m in S.PUBLISHED]
f10 = facs[facs.p == 0.1]
for k, (col, ylab, ylim) in enumerate((
    ("auroc", "Gating AUROC (8 pop.)", (0.4, 1.06)),
    ("brier_calibration_loss", "Brier calibration loss", (0, 1.0)),
)):
    ax = ax_mm(81.0 + k * 51.8, ROW1_ED_Y, 44.8, 30.2)
    for i, (m, lab, c) in enumerate(B_METHODS):
        vv = f10[f10.method == m][col].values
        S.box(ax, i, vv, c, width=0.68, show_points=False)
    if k == 0:
        S.ref_line(ax, y=0.5)
    a_ = f10[f10.method == SELF].set_index("facs_population")[col]
    b_ = f10[f10.method == "Raw_Y"].set_index("facs_population")[col].reindex(a_.index)
    pw = float(wilcoxon(a_, b_).pvalue)
    if pw < 0.05:
        S.sig_bracket(ax, 1, 2, ylim[1] * 0.93 if col == "auroc" else max(a_.max(), b_.max()) * 1.06, pw, fontsize=S.FS_TICK)
    ax.set_xticks(range(len(B_METHODS)))
    ax.set_xticklabels([l for _, l, _ in B_METHODS], rotation=62, ha="right", fontsize=S.FS_TICK, rotation_mode="anchor")
    for t, (_, lab, _) in zip(ax.get_xticklabels(), B_METHODS):
        t.set_color(S.C_LABEL)
        if S.is_rapid(lab):
            t.set_fontweight("bold")
    ax.set_xlim(-0.65, len(B_METHODS) - 0.35)
    ax.tick_params(axis="y", labelsize=S.FS_TICK)
    ax.set_ylabel(ylab, fontsize=S.FS_AXIS)
    ax.set_ylim(*ylim)
    if k == 0:
        fig.text(73.5 / 180.0, ROW1_ED_LBL_Y, "c", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# ==============================================================================
# Row 2 (d): Spacious 14-protein Spearman correlation heatmap
# ==============================================================================
A_COLS = [
    ("Truth_X0", "Full depth"),
    ("Raw_Y", "Raw counts"),
    (SELF, "RAPID"),
    ("SAVER-official-sample", "SAVER (MI)"),
] + [(POOL_OF.get(m, m), LAB_OF.get(m, m)) for m in S.PUBLISHED]
p10 = pairs[pairs.p == 0.1]
prot_order = list(pairs.protein.drop_duplicates())
mat = p10.pivot_table(index="protein", columns="pool", values="spearman").reindex(prot_order)[[c for c, _ in A_COLS]]
gene_of = pairs.drop_duplicates("protein").set_index("protein").gene
_m = mat.values
ha = ma.Heatmap(_m, cmap=S.CMAP_DIV, vmin=-0.8, vmax=0.8, width=96.0 * S.MM, height=30.0 * S.MM, legend=False)
ha.group_cols(["ref"] + ["m"] * (len(A_COLS) - 1), order=["ref", "m"], spacing=0.022)
over_full = (_m - _m[:, [0]]) > 0.05
ha.add_layer(mp.MarkerMesh(over_full, color="none", marker="s", size=14, edgecolors=S.C_LABEL, linewidths=0.55))
ha.add_dendrogram("left", size=3.5 * S.MM, **S.DENDRO_KW)
ha.add_dendrogram("top", add_meta=False, size=2.6 * S.MM, **S.DENDRO_KW)
ha.add_right(mp.Labels([f"{p} / {gene_of[p]}" for p in mat.index], fontsize=S.FS_TICK, color=S.C_LABEL), pad=0.55 * S.MM)
ha.add_bottom(mp.Labels([l for _, l in A_COLS], fontsize=S.FS_TICK, color=S.C_LABEL, rotation=90), pad=0.45 * S.MM)
new_b = S.marsilea_into(fig, ha, 28.0, 56.5, H)
S.setup()
for a_ in new_b:
    for t_ in a_.texts:
        t_.set_color(S.C_LABEL)
        if S.is_rapid(t_.get_text()):
            t_.set_fontweight("bold")
fig.text(6.1 / 180.0, 1.0 - 55.5 / H, "d", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
S.ref_colorbar(fig, 63.0, 108.0, H, -0.8, 0.8, [-0.8, 0, 0.8], "Spearman ρ", cmap=S.CMAP_DIV, w_mm=34.0)

# ==============================================================================
# Row 3 (e, f): Spatial library-zero pi_0 ECE + Allen Brain Atlas ISH (e) & spot-permuted Moran's I (f)
# ==============================================================================
ax_sp_ece = ax_mm(22.0, 122.0, 37.5, 37.5)
v10_all_ed = vis_met[np.isclose(vis_met.p, 0.10)].copy()
v10_ece = v10_all_ed[(~v10_all_ed.method.isin(["Truth_Full", "Truth_Disjoint"])) & (~v10_all_ed.method.str.endswith("-MI"))].copy()
v10_ece_s = v10_ece.sort_values("pi0_ece_full_zero", ascending=True)
for idx_v, r_v in enumerate(v10_ece_s.itertuples()):
    m_v = r_v.method
    col_v = S.method_color(m_v) if m_v != "Raw_Y" else S.C_RAW
    ev_v = float(r_v.pi0_ece_full_zero)
    ax_sp_ece.barh(idx_v, ev_v, height=0.68, color=S._mix(col_v, "white", 0.14 if m_v != "RAPID" else 0.06),
                   edgecolor=S.stroke_color(col_v, 0.42), lw=0.45)
ax_sp_ece.set_yticks(range(len(v10_ece_s)))
ax_sp_ece.set_yticklabels([{"Raw_Y": "Raw"}.get(m, m) for m in v10_ece_s.method], fontsize=S.FS_TICK)
for tl, m_v in zip(ax_sp_ece.get_yticklabels(), v10_ece_s.method):
    tl.set_color(S.C_LABEL)
    if m_v == "RAPID":
        tl.set_fontweight("bold")
ax_sp_ece.set_ylim(len(v10_ece_s) - 0.4, -0.6)
ax_sp_ece.set_xlim(0, 0.44)
ax_sp_ece.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
ax_sp_ece.tick_params(axis="x", labelsize=S.FS_TICK)
ax_sp_ece.tick_params(axis="y", length=0)
ax_sp_ece.set_xlabel("Spatial library-zero $\\pi_0$ ECE", fontsize=S.FS_AXIS)
S.panel_label(fig, ax_sp_ece, "e", dx=-0.115, dy=0.020)

ax = ax_mm(73.5, 122.0, 47.0, 37.5)
v10 = vis_met[vis_met.p == 0.10].set_index("method")
E_METHODS = [
    ("RAPID", "RAPID", S.C_SELF, "o", True),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI"), "o", False),
    ("Raw_Y", "Raw", S.C_RAW, "o", True),
    ("SAVER", "SAVER", S.method_color("SAVER"), "o", True),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI"), "o", False),
    ("scVI", "scVI", S.method_color("scVI"), "o", True),
    ("Sanity", "Sanity", S.method_color("Sanity"), "o", True),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI"), "o", False),
    ("DCA", "DCA", S.method_color("DCA"), "o", True),
    ("MAGIC", "MAGIC", S.method_color("MAGIC"), "o", True),
    ("ALRA", "ALRA", S.method_color("ALRA"), "o", True),
    ("RECODE", "RECODE", S.method_color("RECODE"), "o", True),
    ("scImpute", "scImpute", S.method_color("scImpute"), "o", True),
    ("AutoClass", "AutoClass", S.method_color("AutoClass"), "o", True),
    ("DeepImpute", "DeepImpute", S.method_color("DeepImpute"), "o", True),
    ("scPRINT", "scPRINT", S.method_color("scPRINT"), "o", True),
    ("scFoundation", "scFoundation", S.method_color("scFoundation"), "o", True),
]
if "Truth_Disjoint" in v10.index:
    S.ref_line(ax, y=float(v10.loc["Truth_Disjoint", "allen_ish_regional_pearson_r"]), color=S.C_REF)
E_MANUAL_POS = {
    "RAPID": (0.165, 0.648, "left"), "scVI-MI": (0.210, 0.626, "left"), "SAVER-MI": (0.285, 0.584, "right"),
    "scImpute": (0.312, 0.556, "right"), "Sanity-MI": (0.335, 0.520, "right"), "MAGIC": (0.360, 0.654, "left"),
    "Raw_Y": (0.378, 0.632, "left"), "ALRA": (0.505, 0.652, "left"), "AutoClass": (0.505, 0.630, "left"),
    "DCA": (0.505, 0.608, "left"), "SAVER": (0.515, 0.586, "left"), "RECODE": (0.535, 0.564, "left"),
    "scVI": (0.535, 0.542, "left"), "scPRINT": (0.630, 0.526, "left"), "Sanity": (0.505, 0.510, "left"),
    "scFoundation": (0.635, 0.492, "left"), "DeepImpute": (0.730, 0.464, "right"),
}
for m_k, m_l, m_c, m_mk, m_fill in E_METHODS:
    if m_k not in v10.index:
        continue
    xv = float(v10.loc[m_k, "crps_disjoint_markers40"])
    yv = float(v10.loc[m_k, "allen_ish_regional_pearson_r"])
    if not (np.isfinite(xv) and np.isfinite(yv)):
        continue
    ax.scatter(xv, yv, s=22 if m_k == "RAPID" else 12, marker=m_mk, color=m_c if m_fill else "white",
               edgecolor=S.stroke_color(m_c, 0.45) if m_fill else m_c, lw=0.50 if m_fill else 0.80,
               zorder=5 if m_k == "RAPID" else 3)
    tx, ty, tha = E_MANUAL_POS.get(m_k, (xv + 0.015, yv, "left"))
    ax.plot([xv, tx - (0.008 if tha == "left" else -0.008)], [yv, ty], color="#9AA3AD", lw=0.28, zorder=2)
    ax.text(tx, ty, m_l, fontsize=S.FS_TICK, ha=tha, va="center",
            color=S.C_LABEL, fontweight="bold" if m_k == "RAPID" else "normal")
ax.set_xlim(0.11, 0.90)
ax.set_ylim(0.448, 0.672)
ax.tick_params(labelsize=S.FS_TICK)
ax.set_xlabel("40-marker read-split CRPS", fontsize=S.FS_AXIS)
ax.set_ylabel("Allen Brain Atlas ISH r", fontsize=S.FS_AXIS)

# Panel f: Spatial Moran's I null
ax = ax_mm(140.0, 122.0, 37.0, 37.5)
vn_sub = vis_null[vis_null["null_design"] == "multinomial_libsize_proportional"].copy()
vpiv = vn_sub.pivot_table(index="method", columns="p", values="morans_I_mean")
F_METHODS = [
    ("Sanity (native_ltq)", "Sanity", S.method_color("Sanity")),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI")),
    ("Raw_Y", "Raw", S.C_RAW),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI")),
    ("Sanity-MI (Poisson_count_draws_M10)", "Sanity (MI)", S.method_color("Sanity-MI")),
    ("RAPID", "RAPID", S.C_SELF),
    ("scImpute", "scImpute", S.method_color("scImpute")),
    ("SAVER", "SAVER", S.method_color("SAVER")),
    ("DeepImpute", "DeepImpute", S.method_color("DeepImpute")),
    ("RECODE", "RECODE", S.method_color("RECODE")),
    ("AutoClass", "AutoClass", S.method_color("AutoClass")),
    ("DCA", "DCA", S.method_color("DCA")),
    ("scVI", "scVI", S.method_color("scVI")),
    ("ALRA", "ALRA", S.method_color("ALRA")),
    ("MAGIC", "MAGIC", S.method_color("MAGIC")),
]
f_present = [(m_k, m_l, m_c) for m_k, m_l, m_c in F_METHODS if m_k in vpiv.index]
f_present.sort(key=lambda t: float(vpiv.loc[t[0], 0.10]))
S.ref_line(ax, x=0.0, color=S.C_REF, lw=0.5)
for yi, (m_k, m_l, m_c) in enumerate(f_present):
    i50 = float(vpiv.loc[m_k, 0.50]) if 0.50 in vpiv.columns else np.nan
    i10 = float(vpiv.loc[m_k, 0.10]) if 0.10 in vpiv.columns else np.nan
    ax.barh(yi - 0.18, i50, height=0.30, color="#C8CFD6", edgecolor=S.stroke_color("#8C959F", 0.38), lw=0.38, zorder=3)
    ax.barh(yi + 0.16, i10, height=0.30, color=S._mix(m_c, "white", 0.10), edgecolor=S.stroke_color(m_c, 0.42), lw=0.42, zorder=3)
ax.legend(handles=[
    mpl.patches.Patch(facecolor="#C8CFD6", edgecolor=S.stroke_color("#8C959F", 0.38), lw=0.38, label="50% reads"),
    mpl.patches.Patch(facecolor="#525B66", edgecolor=S.stroke_color("#525B66", 0.42), lw=0.42, label="10% reads"),
], loc="upper right", fontsize=S.FS_LEGEND, handlelength=0.9, handletextpad=0.3, borderaxespad=0.2)
ax.set_yticks(range(len(f_present)))
ax.set_yticklabels([m_l for _, m_l, _ in f_present], fontsize=S.FS_TICK)
for tl, (m_k, _, _) in zip(ax.get_yticklabels(), f_present):
    tl.set_color(S.C_LABEL)
    if m_k == "RAPID":
        tl.set_fontweight("bold")
ax.set_ylim(len(f_present) - 0.4, -0.6)
ax.set_xlim(-0.02, 0.72)
ax.set_xticks([0.0, 0.2, 0.4, 0.6])
ax.tick_params(axis="x", labelsize=S.FS_TICK)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Mean spatial Moran's I (null genes)", fontsize=S.FS_AXIS)
S.panel_label(fig, ax, "f", dx=-0.095, dy=0.020)

# ==============================================================================
# Row 4. Independent marker leakage and LongBench concordance.
nums["panels"] = list("abcdefgh")
nums["longread_gene_benchmark"] = dict(source=LR.source(), **LR.orthogonal(fig, ax_mm))
json.dumps(nums, allow_nan=False)
S.save(fig, os.path.join(D.OUT, "EDFig7"))
LR.finish("EDFig7")
D.record("edfig7", nums)
print("done EDFig7")
