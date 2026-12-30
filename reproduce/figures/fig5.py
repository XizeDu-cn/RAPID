#!/usr/bin/env python3
"""Render integrated Fig. 5 (a–j, 180 x 229.3 mm) with v1 long-read cell × gene data."""
from __future__ import annotations

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch, Rectangle
from scipy import stats
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rapid_data as D
import astra_panels as LR
import rapid_style as S

S.setup()
THR = 0.80


cal = D.load("B_*/wave0_directions/dir2_credible_zeros_calibration.csv")
cz = D.load("A_*/plotdata_fig5bc_credible_zeros_cells.csv.gz")
ps = D.load_p8("e5_perceiver_unify/protein_scatter_mlp.csv.gz")
pt5_all = D.load_p8("e5_perceiver_unify/p8_e5_cite14_mlp.csv")
cite_dp_m10 = D.load_p14("p15_cite_cd14_cd16_m10.csv").set_index("method")
vis_sum = D.load_p8("e6_e7_realworld/p8_e7_visium_spatial_metrics.csv")
vis_npz = D.load_p8_np("e6_e7_realworld/p8_e7_visium_spot_plotdata.npz")
vis_de_sota = D.load_p8("fig4g_5hj_sota/p8_fig5j_visium_domain_de_and_allen.csv")
vis_cur = D.load_p8("fig4g_5hj_sota/p8_fig5j_visium_fdr_curves.csv")



H = 222.0 * 2708 / 2622  # preserve original pixel coordinates at 300 dpi
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


nums = {"panels": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]}
LAB = {"Truth_X0": "Full depth", "RAPID-Self": "RAPID", "Raw_Y": "Raw counts", "Sanity-MI": "Sanity (MI)"}
POOL_05A = {"SAVER": "SAVER-official-estimate", "scVI": "scVI-R0", "scPRINT": "scPRINT-native"}

# ==============================================================================
# Row 1 (a, b): Closed-form pi_0 calibration (left) + CITE-seq surface-protein enrichment (right)
# ==============================================================================
CAL_M = {
    "RAPID-CredibleZero (Exact Calibrated)": ("RAPID", S.C_SELF, "o"),
    "MAGIC (Exp(-lambda))": ("MAGIC", S.method_color("MAGIC"), "o"),
    "SAVER (Poisson Exp(-lambda))": ("SAVER", S.method_color("SAVER"), "o"),
    "Sanity (Exp(-lambda))": ("Sanity", S.method_color("Sanity"), "o"),
    "scVI (Exp(-lambda))": ("scVI", S.method_color("scVI"), "o"),
    "ALRA (Exp(-lambda))": ("ALRA", S.method_color("ALRA"), "o"),
    "scImpute (Exp(-lambda))": ("scImpute", S.method_color("scImpute"), "o"),
    "scFoundation (Exp(-lambda))": ("scFoundation", S.method_color("scFoundation"), "o"),
}
CAL_M = {m: v for m, v in CAL_M.items() if (cal.method == m).any()}
ROW1_LBL_Y = 1.0 - 4.8 / H
fig.text(3.5 / 180.0, ROW1_LBL_Y, "a", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
for k, (col, lab) in enumerate([("ece_10bin", "Library-zero ECE"), ("auroc_true_zero", "Library-zero AUROC")]):
    ax = ax_mm(13.0 + k * 42.5, 6.8, 31.5, 26.8)
    for i, (m, (ml, c, mk)) in enumerate(CAL_M.items()):
        v = cal[cal.method == m][col].to_numpy()
        S.box(ax, i, v, c, width=0.62, log=(col == "ece_10bin"), show_points=False)
    ax.set_xticks(range(len(CAL_M)))
    ax.set_xticklabels([v[0] for v in CAL_M.values()], rotation=52, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
    for tl, (_, (ml, _, _)) in zip(ax.get_xticklabels(), CAL_M.items()):
        tl.set_color(S.C_LABEL)
        if ml == "RAPID":
            tl.set_fontweight("bold")
    if col == "ece_10bin":
        ax.set_yscale("log")
        ax.set_ylim(4e-4, 0.85)
        ax.set_yticks([0.001, 0.01, 0.1])
        ax.set_yticklabels(["0.001", "0.01", "0.1"])
        ax.minorticks_off()
    else:
        ax.set_ylim(0.48, 0.98)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
        ax.set_yticklabels(["0.5", "0.6", "0.7", "0.8", "0.9"])
    ax.tick_params(axis="y", labelsize=S.FS_TICK)
    ax.set_ylabel(lab, fontsize=S.FS_AXIS, labelpad=1.8)

# ---------- b: Orthogonal surface protein in RNA-zero CITE-seq PBMCs ----------
cite = cz[cz.panel == "Fig5b_CITEseq"].copy()
cite["call"] = np.where(cite.rapid_credible_zero_p0 < THR, "dropout", "zero")
markers = ["CD14", "CD3D", "CD19", "FCGR3A"]
C_ZERO_FILL = "#CFD5DC"
C_ZERO_EDGE = S.stroke_color("#737D87", 0.35)
C_ZERO_QUART = S.stroke_color("#737D87", 0.52)
C_DROP_FILL = S._mix(S.C_SELF, "white", 0.22)
C_DROP_EDGE = S.stroke_color(S.C_SELF, 0.35)
C_DROP_QUART = S.stroke_color(S.C_SELF, 0.55)

for k, p in enumerate((0.25, 0.10)):
    ax = ax_mm(96.5 + k * 41.5, 10.4, 38.5, 23.2)
    sub = cite[(cite.p == p) & cite.gene_or_target.isin(markers)].copy()
    sub["call"] = pd.Categorical(sub.call, ["zero", "dropout"])
    sns.violinplot(
        data=sub, x="gene_or_target", y="orthogonal_value_log1p_protein", hue="call",
        order=markers, split=True, inner="quart", cut=0, density_norm="width",
        width=0.84, linewidth=0.45, saturation=1.0, ax=ax,
        palette={"zero": C_ZERO_FILL, "dropout": C_DROP_FILL}, legend=False,
    )
    for idx_c, coll in enumerate(ax.collections):
        is_zero_half = (idx_c % 2 == 0)
        coll.set_facecolor(C_ZERO_FILL if is_zero_half else C_DROP_FILL)
        coll.set_edgecolor(C_ZERO_EDGE if is_zero_half else C_DROP_EDGE)
        coll.set_linewidth(0.45)
    for idx_l, ln in enumerate(ax.lines):
        in_gene = idx_l % 6
        is_zero_ln = in_gene < 3
        is_med_ln = in_gene in (1, 4)
        ln.set_color(C_ZERO_QUART if is_zero_ln else C_DROP_QUART)
        ln.set_linewidth(0.60 if is_med_ln else 0.45)
        ln.set_linestyle("--" if not is_med_ln else (0, (3.0, 1.4)))

    ymax = sub.orthogonal_value_log1p_protein.max()
    for i, g in enumerate(markers):
        z = sub[(sub.gene_or_target == g) & (sub.call == "zero")].orthogonal_value_log1p_protein
        d_ = sub[(sub.gene_or_target == g) & (sub.call == "dropout")].orthogonal_value_log1p_protein
        if len(d_) >= 3 and len(z) >= 3:
            pv = stats.mannwhitneyu(d_, z, alternative="two-sided").pvalue
            ax.text(i, ymax + 0.30, S.p_stars(pv), ha="center", va="bottom", fontsize=S.FS_TICK, color=S.C_LABEL)
    ax.set_ylim(-0.3, ymax + 1.65)
    ax.set_xlabel("")
    ax.set_xticks(range(len(markers)))
    ax.set_xticklabels(markers, style="italic", rotation=32, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
    ax.tick_params(axis="y", labelsize=S.FS_TICK)
    ax.set_title(f"{int(round(p * 100))}% reads", loc="center", pad=2.0, fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal")
    if k == 0:
        ax.set_ylabel("Protein log(1 + ADT)", fontsize=S.FS_AXIS, labelpad=2.0)
        fig.text(88.5 / 180.0, ROW1_LBL_Y, "b", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])

handles_b = [
    Patch(facecolor=C_ZERO_FILL, edgecolor=C_ZERO_EDGE, lw=0.45, label=f"$\\pi_0$ ≥ {THR:.2f} (library zero)"),
    Patch(facecolor=C_DROP_FILL, edgecolor=C_DROP_EDGE, lw=0.45, label=f"$\\pi_0$ < {THR:.2f} (dropout)"),
]
fig.legend(
    handles=handles_b, loc="upper center", bbox_to_anchor=(135.0 / 180.0, 1.0 - 1.2 / H),
    ncol=2, fontsize=S.FS_TICK, handlelength=1.05, handletextpad=0.32, columnspacing=0.90, frameon=False,
)

# ==============================================================================
# Row 2 (c, d): CITE-seq FACS monocyte gating (c) + Perturb-seq RAB1A pi_0 (d)
# ==============================================================================
ROW2_LBL_Y = 1.0 - 46.2 / H
fig.text(3.5 / 180.0, ROW2_LBL_Y, "c", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

g14, g16 = ps[ps.protein == "CD14"], ps[ps.protein == "CD16"]
GATE_SHOW = [
    ("Truth_X0", "Full depth"),
    ("Raw_Y", "10% raw"),
    ("RAPID-Self", "RAPID"),
    ("SAVER", "SAVER"),
    ("scVI", "scVI"),
    ("DCA", "DCA"),
]
PT_ADT = 1.5
a14 = g14[g14.method == "Truth_X0"].adt.to_numpy()
a16 = g16[g16.method == "Truth_X0"].adt.to_numpy()
pcls = np.where(
    (a14 > PT_ADT) & (a16 <= PT_ADT), "CD14",
    np.where((a16 > PT_ADT) & (a14 <= PT_ADT), "CD16",
             np.where((a14 > PT_ADT) & (a16 > PT_ADT), "both", "neg")),
)
PCOL = {"neg": "#D0D6DC", "CD14": "#D16B38", "CD16": "#2A8278", "both": "#7A4D8B"}
PORD = ["neg", "CD14", "CD16", "both"]

for k_g, (m_g, lab_g) in enumerate(GATE_SHOW):
    rg_i, cg_i = divmod(k_g, 3)
    ax_gt = ax_mm(13.5 + cg_i * 27.5, 49.4 + rg_i * 18.2, 24.0, 13.5)
    xg_v = g14[g14.method == m_g].rna_one.to_numpy()
    yg_v = g16[g16.method == m_g].rna_one.to_numpy()
    jr = np.random.default_rng(1)
    xj = xg_v + jr.normal(0, 0.038, len(xg_v))
    yj = yg_v + jr.normal(0, 0.038, len(yg_v))
    for cls_k in PORD:
        sel_k = (pcls == cls_k)
        ax_gt.scatter(
            xj[sel_k], yj[sel_k], s=1.30, lw=0, rasterized=True,
            color=PCOL[cls_k], alpha=0.82 if cls_k != "neg" else 0.45,
            zorder=2 if cls_k == "neg" else 3,
        )
    ax_gt.set_title(lab_g, loc="center", pad=1.8, fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal")
    for sp_g in ax_gt.spines.values():
        sp_g.set_visible(True)
        sp_g.set_linewidth(0.45)
        sp_g.set_color("#C8D0D8")

    ax_gt.axvline(0.5, color="#9AA6B2", lw=0.45, ls=(0, (2, 1.4)))
    ax_gt.axhline(0.5, color="#9AA6B2", lw=0.45, ls=(0, (2, 1.4)))
    ax_gt.set_xlim(-0.35, 5.25)
    ax_gt.set_ylim(-0.35, 5.85)
    ax_gt.set_xticks([0, 2, 4])
    ax_gt.set_yticks([0, 2, 4])
    ax_gt.tick_params(labelsize=S.FS_TICK, pad=1.2, length=1.6)
    if cg_i == 0:
        ax_gt.set_ylabel("FCGR3A", fontsize=S.FS_AXIS, style="italic", labelpad=1.5)
    else:
        ax_gt.set_yticklabels([])
    if rg_i == 1 and cg_i == 1:
        ax_gt.set_xlabel("CD14", fontsize=S.FS_AXIS, style="italic", labelpad=1.3)
    elif rg_i == 0:
        ax_gt.set_xticklabels([])

fig.legend(
    handles=[
        plt.Line2D([], [], marker="o", ls="", color=PCOL[c_], ms=3.3, label=l_)
        for c_, l_ in (("CD14", "ADT CD14+"), ("CD16", "ADT CD16+"), ("both", "Both"), ("neg", "Neither"))
    ],
    loc="upper center", bbox_to_anchor=(53.0 / 180.0, 1.0 - 87.2 / H),
    ncol=4, fontsize=S.FS_TICK, handletextpad=0.18, columnspacing=0.75, frameon=False,
)

# ---------- d: Posterior library-zero pi_0 for RAB1A in RNA-zero A375 Perturb-seq cells ----------
cr = cz[cz.panel == "Fig5c_CRISPR_RAB1A"].copy()
ax_c = ax_mm(106.0, 49.4, 70.5, 31.7)
CR_DEPTHS = [(0.50, "50"), (0.25, "25"), (0.10, "10")]
for i, (p, pct_s) in enumerate(CR_DEPTHS):
    sub = cr[cr.p == p]
    vals = {}
    for j_off, (gl, col_g) in zip((-0.38, 0.38), (("NT", S.C_RAW), ("KO", S.C_SELF))):
        v = sub[sub.group_label == gl].rapid_credible_zero_p0.to_numpy()
        vals[gl] = v
        S.box(ax_c, i * 2.2 + j_off, v, col_g, width=0.68, show_points=False)
    pv = float(stats.mannwhitneyu(vals["KO"], vals["NT"], alternative="two-sided").pvalue)
    top_pair = max(
        float(np.percentile(vals["NT"], 75) + 1.5 * (np.percentile(vals["NT"], 75) - np.percentile(vals["NT"], 25))),
        float(np.percentile(vals["KO"], 75) + 1.5 * (np.percentile(vals["KO"], 75) - np.percentile(vals["KO"], 25))),
    )
    yb_c = min(top_pair, max(float(vals["NT"].max()), float(vals["KO"].max()))) + 0.025
    S.sig_bracket(ax_c, i * 2.2 - 0.38, i * 2.2 + 0.38, yb_c, pv, h=0.024, fontsize=S.FS_TICK)

ax_c.set_xticks([i * 2.2 for i in range(len(CR_DEPTHS))])
ax_c.set_xticklabels([pct_s for _, pct_s in CR_DEPTHS], fontsize=S.FS_TICK)
ax_c.set_xlim(-1.05, (len(CR_DEPTHS) - 1) * 2.2 + 1.05)
ax_c.set_ylim(0.0, 1.25)
ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
ax_c.tick_params(axis="y", labelsize=S.FS_TICK)
ax_c.set_xlabel("Subsampled read fraction (%)", fontsize=S.FS_AXIS, labelpad=1.6)
ax_c.set_ylabel("Library-zero probability, $\\pi_0$", fontsize=S.FS_AXIS, labelpad=2.0)
handles_c = [
    S.box_handle(S.C_RAW, "NT guide"),
    S.box_handle(S.C_SELF, "$\\it{RAB1A}$ guide"),
]
ax_c.legend(handles=handles_c, loc="upper right", bbox_to_anchor=(1.00, 1.03), ncol=2, fontsize=S.FS_TICK,
            frameon=False, handlelength=1.0, handletextpad=0.30, columnspacing=0.80)
fig.text(96.5 / 180.0, ROW2_LBL_Y, "d", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# ==============================================================================
# Row 3 (e): Panoramic 6-method 10x Visium mouse brain Rorb (L4) & Wfs1 (CA1) spatial maps
# ==============================================================================
ROW3_LBL_Y = 1.0 - 96.4 / H
fig.text(3.5 / 180.0, ROW3_LBL_Y, "e", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

x_sp = vis_npz["x_px"].astype(float)
y_sp = vis_npz["y_px"].astype(float)
pm_list = [str(x) for x in vis_npz["plot_markers"]]
VIS_SHOW = [
    ("Truth_Disjoint", "Split truth"),
    ("Raw_Y", "10% raw"),
    ("RAPID", "RAPID"),
    ("SAVER", "SAVER"),
    ("scVI", "scVI"),
    ("MAGIC", "MAGIC"),
]
VIS_GENES = [("Rorb", "$\\it{Rorb}$ (L4)"), ("Wfs1", "$\\it{Wfs1}$ (CA1)")]
for r_g, (g_sym, g_lbl) in enumerate(VIS_GENES):
    g_idx = pm_list.index(g_sym)
    v_ref = vis_npz["expr_p0.1_Truth_Disjoint"][:, g_idx]
    vmax_sp = float(np.percentile(v_ref, 99.0))
    for c_m, (m_k, m_lbl) in enumerate(VIS_SHOW):
        ax_v = ax_mm(13.5 + c_m * 27.6, 99.6 + r_g * 17.8, 25.0, 16.4)
        vals_sp = vis_npz[f"expr_p0.1_{m_k}"][:, g_idx]
        order_sp = np.argsort(vals_sp)
        ax_v.scatter(x_sp[order_sp], y_sp[order_sp], c=vals_sp[order_sp], cmap=S.CMAP_EXPR,
                     vmin=0, vmax=max(vmax_sp, 0.5), s=1.60, lw=0, rasterized=True)
        ax_v.invert_yaxis()
        ax_v.set_aspect("equal", adjustable="datalim")
        ax_v.set_xticks([])
        ax_v.set_yticks([])
        for sp_b in ax_v.spines.values():
            sp_b.set_visible(True)
            sp_b.set_linewidth(0.45)
            sp_b.set_color("#C8D0D8")
        if r_g == 0:
            ax_v.set_title(m_lbl, loc="center", pad=2.0, fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal")
        if m_k == "Truth_Disjoint":
            if g_sym == "Rorb":
                ax_v.annotate("L4", xy=(7055, 3822), xytext=(2350, 3300),
                              fontsize=S.FS_TICK, fontweight="normal", color=S.C_LABEL, ha="center", va="center",
                              arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=S.C_LABEL, lw=0.50))
                ax_v.plot([1750, 1750 + 1627.0], [10050, 10050], color=S.C_LABEL, lw=1.0, solid_capstyle="butt")
                ax_v.text(1750 + 813.5, 9820, "1 mm", fontsize=S.FS_TICK, ha="center", va="bottom", color=S.C_LABEL)
            elif g_sym == "Wfs1":
                ax_v.annotate("CA1", xy=(8450, 5250), xytext=(2450, 3350),
                              fontsize=S.FS_TICK, fontweight="normal", color=S.C_LABEL, ha="center", va="center",
                              arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=S.C_LABEL, lw=0.50))
        if c_m == 0:
            ax_v.set_ylabel(g_lbl, fontsize=S.FS_AXIS, labelpad=2.2)

# ==============================================================================
# Row 4 (f, g): Cortical laminar depth profiles (f) + Visium 14-domain marker recall vs FDR (g)
# ==============================================================================
ROW4_LBL_Y = 1.0 - 143.0 / H
lam_genes = [str(g) for g in vis_npz["laminar_curve_markers"]]
bins_d = np.asarray(vis_npz["cortical_depth_bin_centers"], dtype=float)
LAM_SHOW = [
    ("Cux2", "$\\it{Cux2}$ (L2/3)", (0.06, 0.25)),
    ("Rorb", "$\\it{Rorb}$ (L4)", (0.25, 0.45)),
    ("Foxp2", "$\\it{Foxp2}$ (L6)", (0.76, 0.94)),
]
LAM_CURVES = [
    ("Raw_Y", "10% raw", "#737D87", "--", 0.90, 3.0),
    ("MAGIC", "MAGIC", "#C44D5E", ":", 0.95, 3.3),
    ("scFoundation", "scFoundation", "#7A4D8B", (0, (3.2, 1.3)), 0.90, 3.5),
    ("SAVER", "SAVER", "#D16B38", "-.", 0.95, 3.8),
    ("scVI", "scVI", "#2E8B75", (0, (4.2, 1.3, 1.0, 1.3)), 0.95, 4.1),
    ("RAPID", "RAPID", S.C_SELF, "-", 1.50, 5.5),
]
for k_l, (gn, glabel, (band_lo, band_hi)) in enumerate(LAM_SHOW):
    ax_lm = ax_mm(13.5 + k_l * 27.5, 151.0, 24.0, 21.8)
    gi_l = lam_genes.index(gn)
    ref_lv = np.asarray(vis_npz["laminar_curves_p0.1_Truth_Disjoint"], dtype=float)
    ref_raw = ref_lv[gi_l] if ref_lv.shape[0] == len(lam_genes) else ref_lv[:, gi_l]
    ref_max = max(float(np.nanmax(ref_raw)), 1e-8)
    ref_vec = ref_raw / ref_max

    ax_lm.axvspan(band_lo, band_hi, color="#F3F4F6", zorder=0.4, lw=0)
    ax_lm.axhline(1.0, color="#D0D6DC", lw=0.45, ls=":", zorder=0.8)
    ax_lm.fill_between(bins_d, 0, ref_vec, facecolor="#E4E7EB", edgecolor="none", alpha=0.45, lw=0, zorder=1.5)
    ax_lm.plot(bins_d, ref_vec, color=S.C_TRUTH, lw=1.00, zorder=5.9)

    for m_key, m_lab, m_col, m_ls, m_lw, m_z in LAM_CURVES:
        arr_k = f"laminar_curves_p0.1_{m_key}"
        if arr_k not in vis_npz:
            continue
        yy = np.asarray(vis_npz[arr_k], dtype=float)
        y_vec = yy[gi_l] if yy.shape[0] == len(lam_genes) else yy[:, gi_l]
        ax_lm.plot(bins_d, y_vec / ref_max, color=m_col, ls=m_ls, lw=m_lw, label=m_lab, zorder=m_z)
    ax_lm.set_title(glabel, loc="center", pad=1.8, fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal")
    ax_lm.set_xlim(0, 1)
    ax_lm.set_ylim(-0.04, 1.36)
    ax_lm.set_xticks([0, 0.5, 1.0])
    ax_lm.set_xticklabels(["L1", "L4", "L6b"], fontsize=S.FS_TICK)
    ax_lm.set_yticks([0.0, 0.5, 1.0])
    ax_lm.tick_params(axis="y", labelsize=S.FS_TICK)
    if k_l == 0:
        ax_lm.set_ylabel("Laminar expr. (rel. to truth)", fontsize=S.FS_AXIS, labelpad=1.8)
        fig.text(3.5 / 180.0, ROW4_LBL_Y, "f", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
    else:
        ax_lm.set_yticklabels([])
    if k_l == 1:
        ax_lm.set_xlabel("Cortical depth (pia → white matter)", fontsize=S.FS_AXIS, labelpad=1.6)

_lam_by_key = {mk: (mlab, mc, mls, mlw) for mk, mlab, mc, mls, mlw, _ in LAM_CURVES}
h_lm_list = [Patch(facecolor="#E4E7EB", edgecolor=S.C_TRUTH, lw=0.65, label="Split truth")] + [
    plt.Line2D([], [], color=_lam_by_key[k_ord][1], ls=_lam_by_key[k_ord][2], lw=_lam_by_key[k_ord][3], label=_lam_by_key[k_ord][0])
    for k_ord in ("RAPID", "Raw_Y", "SAVER", "scVI", "MAGIC", "scFoundation")
]
fig.legend(
    handles=h_lm_list, loc="upper center", bbox_to_anchor=(53.0 / 180.0, 1.0 - 139.6 / H),
    ncol=4, fontsize=S.FS_TICK, handlelength=1.10, handletextpad=0.25,
    columnspacing=0.65, labelspacing=0.18, frameon=False,
)

# ---------- g: Visium 14-domain spatial marker recall vs realized FDR ----------
ax_e1 = ax_mm(106.0, 144.8, 70.5, 28.0)
S.fdr_zone(ax_e1, xmax=5)
S.ref_line(ax_e1, x=5, color=S.C_ALERT, lw=0.65)
ax_e1.axhline(1.0, color=S.C_TRUTH, lw=0.95, ls="-", zorder=2.0, label="Disjoint deep")
vd10 = vis_de_sota[vis_de_sota.p == 0.10].copy()
vc10 = vis_cur[np.isclose(vis_cur.p, 0.10)].copy()
vc25_raw = vis_cur[np.isclose(vis_cur.p, 0.25) & (vis_cur.method == "Raw_Y")].sort_values("fdr_target")
if len(vc25_raw):
    fx25 = vc25_raw.fdr_target.to_numpy() * 100.0
    sel25 = fx25 <= 25.5
    ax_e1.plot(fx25[sel25], vc25_raw.recall_at_fdr.to_numpy()[sel25], color=S.C_TRUTH, ls=(0, (3.8, 1.5)),
               lw=1.15, zorder=5.6, label="Full raw")

leg_j_handles = [plt.Line2D([], [], color=S.C_TRUTH, lw=0.95, ls="-", label="Disjoint deep")]
if len(vc25_raw):
    leg_j_handles.append(plt.Line2D([], [], color=S.C_TRUTH, lw=1.15, ls=(0, (3.8, 1.5)), label="Full raw"))

HERO_5G_COLORS = {
    "RAPID": (S.C_SELF, "-", 1.60, 6.2),
    "Raw_Y": (S.C_RAW, "--", 1.15, 5.2),
    "SAVER": ("#D16B38", "-", 0.95, 4.4),
    "MAGIC": ("#C44D5E", "-", 0.95, 4.1),
    "scVI": ("#2E8B75", "-", 0.95, 4.3),
    "scFoundation": ("#7A4D8B", "-", 0.95, 4.2),
}
J_CURVE_SHOW = [
    ("RAPID", "RAPID"), ("Raw_Y", "Low-depth raw"), ("SAVER", "SAVER"),
    ("scVI", "scVI"), ("MAGIC", "MAGIC"), ("scFoundation", "scFoundation"),
    ("Raw + Wilcoxon", "Raw Wilc."), ("scImpute", "scImpute"), ("ALRA", "ALRA"),
    ("DCA", "DCA"), ("RECODE", "RECODE"), ("AutoClass", "AutoClass"),
    ("Sanity", "Sanity"), ("DeepImpute", "DeepImpute"), ("scPRINT", "scPRINT"),
]
vd_idx = vd10.set_index("method")
for m_v, lbl_v in J_CURVE_SHOW:
    sub_vc = vc10[vc10.method == m_v].sort_values("fdr_target")
    if len(sub_vc) == 0:
        continue
    is_hero = m_v in HERO_5G_COLORS
    is_rap = m_v == "RAPID"
    col_v, ls_v, lw_v, z_v = HERO_5G_COLORS[m_v] if is_hero else (S.C_BG_LINE, "-", 0.65, 1.8)
    fx = sub_vc.fdr_target.to_numpy() * 100.0
    fy = sub_vc.recall_at_fdr.to_numpy()
    sel = fx <= 25.5
    ax_e1.plot(fx[sel], fy[sel], color=col_v, ls=ls_v, lw=lw_v, alpha=1.0, zorder=z_v)
    has_mk_v = False
    if m_v in vd_idx.index:
        nf = float(vd_idx.loc[m_v, "disj_de_fdr_q05"] * 100.0)
        nr = float(np.interp(nf, fx, fy))
        if nf <= 25.0:
            has_mk_v = True
            ax_e1.scatter([nf], [nr], s=22.0 if is_rap else (11.0 if is_hero else 7.5), marker="o",
                          facecolor=col_v, edgecolor="white" if is_hero else "none",
                          lw=0.50 if is_rap else 0.35, zorder=z_v + 0.6)
    if is_hero:
        leg_j_handles.append(plt.Line2D([], [], color=col_v, ls=ls_v, lw=lw_v,
                                        marker="o" if has_mk_v else None, ms=3.2 if is_rap else 2.5,
                                        markerfacecolor=col_v if has_mk_v else None,
                                        markeredgecolor="white" if has_mk_v else None,
                                        markeredgewidth=0.45, label=lbl_v))
leg_j_handles.append(plt.Line2D([], [], color=S.C_BG_LINE, ls="-", lw=0.75, label="Other baselines"))

ax_e1.set_xlim(0, 25)
ax_e1.set_ylim(0, 1.05)
ax_e1.set_xticks([0, 5, 10, 15, 20, 25])
ax_e1.tick_params(axis="both", labelsize=S.FS_TICK)
ax_e1.set_xlabel("Realized FDR (%)", fontsize=S.FS_AXIS, labelpad=1.6)
ax_e1.set_ylabel("Spatial marker recall", fontsize=S.FS_AXIS, labelpad=2.0)
ax_e1.legend(handles=leg_j_handles, loc="lower right", ncol=2, fontsize=S.FS_TICK, frameon=False,
             handlelength=1.10, handletextpad=0.25, columnspacing=0.65, labelspacing=0.16)
fig.text(96.5 / 180.0, ROW4_LBL_Y, "g", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")


# ==============================================================================
# Row 5. Physical recovery, shallow-zero calibration and same-tube validation.
nums["longread_gene_benchmark"] = dict(source=LR.source(), **LR.validation(fig, ax_mm))
json.dumps(nums, allow_nan=False)
LR.save_print(fig, "Fig5", [LR.ZERO_LABEL])
D.record("fig5", nums)
print("done Fig5")
