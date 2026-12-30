"""Extended Data Fig. 6 | Unequal-depth benchmarks across clinical substantia nigra, multi-lane CRISPR and paired interferon-beta cohorts.
a, Within-donor 0.55x depth-confounded null false-positive count across all workflows on 12 human substantia nigra donors (52,124 nuclei).
b, Bidirectional uneven-lane RAB1A CRISPR sensitivity-FDR trajectories (KO 10% vs NT 25% reads and KO 25% vs NT 10% reads, left) and false-positive calls on uneven-depth non-targeting control splits (NT 25% vs 10% reads, right).
c, Same-donor unequal-depth null control (control 10% vs 50% counts) false-positive DE counts across all 8 immune lineages on the blind 2,000-HVG panel.
d, Lineage-resolved inter-donor IFN-beta response s.d. ratio (1.0 ideal, top) and across-donor response Pearson r (bottom) on the blind 2,000-HVG panel under fivefold uneven depth (stimulated 10% vs control 50% counts).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import rapid_style as S
import rapid_data as D

S.setup()

pd_aud = D.load_p14("p14_pd_spikein_full_audit.csv")
cr_bi = D.load_p14("p14_crispr_bidirectional_audit.csv")
kang = D.load_p14("p14_kang_clean_blind_ablation.csv")

H = 186.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


nums = {"panels": ["a", "b", "c", "d"]}

# ==============================================================================
# Row 1 (a, b): PD Substantia Nigra null FPs (a) & Uneven-lane RAB1A CRISPR (b)
# ==============================================================================
pd_orig = pd_aud[(pd_aud["spike_fold"] == 1.5) & (pd_aud["analysis_scope"] == "Pooled_MixedLineage_OriginalAudit")].set_index("method")
pd_cov15 = pd_aud[(pd_aud["spike_fold"] == 1.5) & (pd_aud["analysis_scope"] == "Lineage_Covariate_OLS")].set_index("method")
pd_pool20 = pd_aud[(pd_aud["spike_fold"] == 2.0) & (pd_aud["analysis_scope"] == "Pooled_MixedLineage")].set_index("method")
pd_cov20 = pd_aud[(pd_aud["spike_fold"] == 2.0) & (pd_aud["analysis_scope"] == "Lineage_Covariate_OLS")].set_index("method")

# Preserve spike-in JSON ledger key
pd_spike_summary = {}
for lbl_b, r15, r20 in [
    ("RAPID (cell-type adj.)", pd_cov15.loc["RAPID"], pd_cov20.loc["RAPID"]),
    ("RAPID (unadjusted)", pd_orig.loc["RAPID"], pd_pool20.loc["RAPID"]),
    ("Raw + $r_g$ off. (cell-type adj.)", pd_cov15.loc["Raw + r_g offset"], pd_cov20.loc["Raw + r_g offset"]),
    ("MAST (cell-type adj.)", pd_cov15.loc["Raw + Hurdle-CDR"], pd_cov20.loc["Raw + Hurdle-CDR"]),
    ("scVI (MI, cell-type adj.)", pd_cov15.loc["scVI-MI"], pd_cov20.loc["scVI-MI"]),
    ("Raw (cell-type adj.)", pd_cov15.loc["Raw_Y (Unimputed)"], pd_cov20.loc["Raw_Y (Unimputed)"]),
    ("scVI (cell-type adj.)", pd_cov15.loc["scVI"], pd_cov20.loc["scVI"]),
]:
    pd_spike_summary[lbl_b] = {
        "1.5x_fdr_q05_pct": round(float(r15["actual_fdr_q05"]) * 100.0, 2),
        "1.5x_rec_isofdr05_pct": round(float(r15["spike_rec_isofdr05"]) * 100.0, 2),
        "1.5x_nom_rec_q05_pct": round(float(r15["spike_recall_q05"]) * 100.0, 2),
        "2.0x_fdr_q05_pct": round(float(r20["actual_fdr_q05"]) * 100.0, 2),
        "2.0x_rec_isofdr05_pct": round(float(r20["spike_rec_isofdr05"]) * 100.0, 2),
        "2.0x_nom_rec_q05_pct": round(float(r20["spike_recall_q05"]) * 100.0, 2),
    }
nums["pd_spikein_tradeoff"] = pd_spike_summary

# Panel a: Within-donor 0.55x depth-confounded null FP count across workflows
A_PD_ROWS = [
    ("RAPID (unadjusted)", float(pd_orig.loc["RAPID", "null_fp_q05"]), S.C_SELF, True),
    ("RAPID (cell-type adj.)", float(pd_cov15.loc["RAPID", "null_fp_q05"]), S.C_MLP, True),
    ("Raw + $r_g$ off. (cell-type adj.)", float(pd_cov15.loc["Raw + r_g offset", "null_fp_q05"]), S.method_color("Raw + r_g offset"), False),
    ("Raw + $r_g$ off. (unadjusted)", float(pd_orig.loc["Raw + r_g offset", "null_fp_q05"]), S.method_color("Raw + r_g offset"), False),
    ("scVI (MI)", float(pd_orig.loc["scVI-MI", "null_fp_q05"]), S.method_color("scVI-MI"), False),
    ("Raw + MAST hurdle", float(pd_orig.loc["Raw + Hurdle-CDR", "null_fp_q05"]), S.method_color("Raw + Hurdle-CDR"), False),
    ("Raw (Welch)", float(pd_orig.loc["Raw_Y (Unimputed)", "null_fp_q05"]), S.C_RAW, False),
    ("scVI (MI, scaled)", float(pd_orig.loc["scVI-MI (L_hat-Scaled)", "null_fp_q05"]), "#3A8E7E", False),
    ("Raw + Wilcoxon", float(pd_orig.loc["Raw + Wilcoxon", "null_fp_q05"]), S.method_color("Raw + Wilcoxon"), False),
    ("scImpute", float(pd_orig.loc["scImpute", "null_fp_q05"]), S.method_color("scImpute"), False),
    ("SAVER (MI)", float(pd_orig.loc["SAVER-MI", "null_fp_q05"]), S.method_color("SAVER-MI"), False),
    ("MAGIC", float(pd_orig.loc["MAGIC", "null_fp_q05"]), S.method_color("MAGIC"), False),
    ("Sanity (MI)", float(pd_orig.loc["Sanity-MI", "null_fp_q05"]), S.method_color("Sanity-MI"), False),
    ("DCA", float(pd_orig.loc["DCA", "null_fp_q05"]), S.method_color("DCA"), False),
    ("SAVER", float(pd_orig.loc["SAVER", "null_fp_q05"]), S.method_color("SAVER"), False),
    ("scFoundation", float(pd_orig.loc["scFoundation", "null_fp_q05"]), S.method_color("scFoundation"), False),
    ("RECODE", float(pd_orig.loc["RECODE", "null_fp_q05"]), S.method_color("RECODE"), False),
    ("ALRA", float(pd_orig.loc["ALRA", "null_fp_q05"]), S.method_color("ALRA"), False),
    ("AutoClass", float(pd_orig.loc["AutoClass", "null_fp_q05"]), S.method_color("AutoClass"), False),
    ("DeepImpute", float(pd_orig.loc["DeepImpute", "null_fp_q05"]), S.method_color("DeepImpute"), False),
    ("scPRINT", float(pd_orig.loc["scPRINT", "null_fp_q05"]), S.method_color("scPRINT"), False),
    ("scVI", float(pd_orig.loc["scVI", "null_fp_q05"]), S.method_color("scVI"), False),
    ("Sanity", float(pd_orig.loc["Sanity", "null_fp_q05"]), S.method_color("Sanity"), False),
]

ax_a = ax_mm(34.5, 8.5, 45.5, 73.5)
for i_a, (lbl_a, fp_v, col_a, is_rap) in enumerate(A_PD_ROWS):
    ax_a.barh(i_a, fp_v, height=0.70, color=S._mix(col_a, "white", 0.08 if is_rap else 0.18),
              edgecolor=S.stroke_color(col_a, 0.42), lw=0.45, zorder=2)

ax_a.set_xscale("symlog", linthresh=1.0)
ax_a.set_xlim(0.0, 1800.0)
ax_a.set_xticks([0, 1, 10, 100, 1000])
ax_a.set_xticklabels(["0", "1", "10", "100", "1k"], fontsize=S.FS_TICK)
ax_a.minorticks_off()
ax_a.set_yticks(range(len(A_PD_ROWS)))
ax_a.set_yticklabels([x[0] for x in A_PD_ROWS], fontsize=S.FS_TICK)
for tl, (_, _, _, is_rap) in zip(ax_a.get_yticklabels(), A_PD_ROWS):
    tl.set_color(S.C_LABEL)
    if is_rap:
        tl.set_fontweight("bold")
ax_a.invert_yaxis()
ax_a.tick_params(axis="y", length=0, pad=1.4)
ax_a.set_xlabel("0.55× depth-null FPs (q < 0.05)", fontsize=S.FS_AXIS)
fig.text(2.6 / 180.0, 1.0 - 4.8 / H, "a", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
nums["pd_055x_null_fp"] = {k: round(v, 3) for k, v, _, _ in A_PD_ROWS}

# Panel b: Bidirectional uneven-lane RAB1A CRISPR variants (left) + NT uneven-depth null FPs (right)
cr_sh = cr_bi[cr_bi["panel"] == "Shared_2000_HVG"].copy()
ax_b1 = ax_mm(95.5, 8.5, 48.0, 73.5)
ax_b2 = ax_mm(159.5, 8.5, 17.5, 73.5)

S.fdr_zone(ax_b1, xmax=5.0)
S.ref_line(ax_b1, x=5.0, color=S.C_ALERT, lw=0.65)

BI_SPECS = [
    ("RAPID_LaneAware_JointPrior+BootRg (Known-p, CountDraws)", "welch", "RAPID (Welch)", S.C_SELF, "o"),
    ("RAPID_LaneAware_JointPrior+BootRg (Known-p, CountDraws)", "wilcoxon", "RAPID (Wilcoxon)", S.C_MLP, "o"),
    ("RAPID_LaneAware_PerLane (Known-p, CountDraws)", "welch", "RAPID (separate lane fits)", "#7BA3C7", "o"),
    ("Raw_Y", "welch", "Raw (Welch)", S.C_RAW, "o"),
    ("Raw_Y", "wilcoxon", "Raw (Wilc.)", "#525B66", "o"),
    ("Raw + Hurdle-CDR", "hurdle_cdr", "MAST hurdle", S.method_color("Raw + Hurdle-CDR"), "o"),
]
BI_LABEL_POS = {
    "RAPID (separate lane fits)": (14.5, 36.2, "left", "center"),
    "RAPID (Wilcoxon)": (14.5, 29.0, "left", "center"),
    "RAPID (Welch)": (14.5, 22.0, "left", "center"),
    "Raw (Welch)": (71.5, 16.5, "right", "center"),
    "Raw (Wilc.)": (71.5, 9.8, "right", "center"),
    "MAST hurdle": (71.5, 3.2, "right", "center"),
}

crispr_bi_rec = {}
for mk_b, eng_b, lbl_b, col_b, mkr_b in BI_SPECS:
    s_lo = cr_sh[(cr_sh["design"] == "KO_low_NT_deep") & (cr_sh["method"] == mk_b) & (cr_sh["test_engine"] == eng_b)].iloc[0]
    s_hi = cr_sh[(cr_sh["design"] == "KO_deep_NT_low") & (cr_sh["method"] == mk_b) & (cr_sh["test_engine"] == eng_b)].iloc[0]
    x_lo, y_lo = float(s_lo["fdr_q05"]) * 100.0, float(s_lo["rec_fdr05_Tq"]) * 100.0
    x_hi, y_hi = float(s_hi["fdr_q05"]) * 100.0, float(s_hi["rec_fdr05_Tq"]) * 100.0
    is_r = mk_b.startswith("RAPID")
    ax_b1.plot([x_lo, x_hi], [y_lo, y_hi], color=col_b, lw=0.95 if is_r else 0.72, ls="-", zorder=3)
    ax_b1.scatter([x_lo], [y_lo], s=18 if is_r else 13, marker=mkr_b, facecolor="white", edgecolor=col_b, lw=0.85, zorder=4)
    ax_b1.scatter([x_hi], [y_hi], s=22 if is_r else 16, marker=mkr_b, facecolor=col_b, edgecolor=S.stroke_color(col_b, 0.45), lw=0.45, zorder=5)
    tx_f, ty_f, ha_f, va_f = BI_LABEL_POS[lbl_b]
    anc_x, anc_y = (x_lo, y_lo) if lbl_b in ("RAPID (separate lane fits)", "Raw (Welch)", "Raw (Wilc.)") else (x_hi, y_hi)
    ax_b1.plot([anc_x, tx_f - (0.9 if ha_f == "left" else -0.9)], [anc_y, ty_f], color="#9AA3AD", lw=0.28, zorder=2)
    ax_b1.text(tx_f, ty_f, lbl_b, fontsize=S.FS_TICK, ha=ha_f, va=va_f,
               color=S.C_LABEL, fontweight="bold" if lbl_b in ("RAPID (Welch)", "RAPID (Wilcoxon)") else "normal", zorder=6)
    crispr_bi_rec[lbl_b] = {
        "KO010_NT025_rec_fdr05_pct": round(y_lo, 2),
        "KO010_NT025_nom_fdr_pct": round(x_lo, 2),
        "KO025_NT010_rec_fdr05_pct": round(y_hi, 2),
        "KO025_NT010_nom_fdr_pct": round(x_hi, 2),
    }

ax_b1.set_xlim(-2.0, 88.0)
ax_b1.set_ylim(-1.5, 51.0)
ax_b1.tick_params(labelsize=S.FS_TICK)
ax_b1.set_xlabel("Realized FDR at q < 0.05 (%)", fontsize=S.FS_AXIS)
ax_b1.set_ylabel("Recall at 5% FDR (%)", fontsize=S.FS_AXIS)
leg_b1 = [
    Line2D([0], [0], marker="o", ls="none", ms=3.8, mfc="white", mec=S.C_RAW, mew=0.85, label="KD 10% vs NT 25%"),
    Line2D([0], [0], marker="o", ls="none", ms=4.0, mfc=S.C_RAW, mec=S.stroke_color(S.C_RAW, 0.45), mew=0.45, label="KD 25% vs NT 10%"),
]
ax_b1.legend(handles=leg_b1, loc="upper right", fontsize=S.FS_LEGEND, frameon=False, handletextpad=0.25)
fig.text(84.2 / 180.0, 1.0 - 4.8 / H, "b", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
nums["crispr_bidirectional_uneven_2000hvg"] = crispr_bi_rec

cr_null = cr_sh[cr_sh["design"] == "Null_NT_0.25_vs_NT_0.10"]
ALL_NULL_SPECS = [
    ("RAPID_LaneAware_PerLane (Known-p, CountDraws)", "welch", "RAPID (Welch)", S.C_SELF, True),
    ("RAPID_LaneAware_PerLane (Known-p, CountDraws)", "wilcoxon", "RAPID (Wilc.)", S.C_MLP, True),
    ("RAPID_LaneAware_PerLane (Known-p, GammaRate)", "welch", "Gamma rate", S.C_RAPID_LIGHT, False),
    ("Raw_Y", "welch", "Raw (Welch)", S.C_RAW, False),
    ("RAPID_LaneAware_PerLane (Blind-pcap, CountDraws)", "welch", "Unanchored per-lane", "#8C959F", False),
    ("Raw_Y", "wilcoxon", "Raw (Wilc.)", "#525B66", False),
]
PLOT_NULL_SPECS = [
    ("RAPID_LaneAware_PerLane (Known-p, CountDraws)", "welch", "RAPID (Welch)", S.C_SELF, True),
    ("RAPID_LaneAware_PerLane (Known-p, CountDraws)", "wilcoxon", "RAPID (Wilc.)", S.C_MLP, True),
    ("Raw_Y", "welch", "Raw (Welch)", S.C_RAW, False),
    ("Raw_Y", "wilcoxon", "Raw (Wilc.)", "#525B66", False),
]
crispr_null_rec = {}
for mk_n, eng_n, lbl_n, _, _ in ALL_NULL_SPECS:
    fp_n = float(cr_null[(cr_null["method"] == mk_n) & (cr_null["test_engine"] == eng_n)]["fp_q05"].iloc[0])
    crispr_null_rec[lbl_n] = round(fp_n, 2)

for idx_n, (mk_n, eng_n, lbl_n, col_n, is_rap) in enumerate(PLOT_NULL_SPECS):
    fp_n = float(cr_null[(cr_null["method"] == mk_n) & (cr_null["test_engine"] == eng_n)]["fp_q05"].iloc[0])
    ax_b2.barh(idx_n, fp_n, height=0.52, color=S._mix(col_n, "white", 0.08 if is_rap else 0.18),
               edgecolor=S.stroke_color(col_n, 0.42), lw=0.45, zorder=2)

ax_b2.set_xscale("symlog", linthresh=1.0)
ax_b2.set_xlim(0.0, 1800.0)
ax_b2.set_xticks([0, 10, 1000])
ax_b2.set_xticklabels(["0", "10", "1k"], fontsize=S.FS_TICK)
ax_b2.minorticks_off()
ax_b2.set_yticks(range(len(PLOT_NULL_SPECS)))
ax_b2.set_yticklabels([x[2] for x in PLOT_NULL_SPECS], fontsize=S.FS_TICK)
for tl, (_, _, _, _, is_rap) in zip(ax_b2.get_yticklabels(), PLOT_NULL_SPECS):
    tl.set_color(S.C_LABEL)
    if is_rap:
        tl.set_fontweight("bold")
ax_b2.set_ylim(-0.65, len(PLOT_NULL_SPECS) - 0.35)
ax_b2.invert_yaxis()
ax_b2.tick_params(axis="y", length=0, pad=1.4)
ax_b2.set_xlabel("NT 25% vs 10%\nread FPs", fontsize=S.FS_AXIS)
nums["crispr_uneven_nt_null_fp"] = crispr_null_rec


# ==============================================================================
# Row 2 (c, d): Paired 8-Donor IFN-beta Cohort null FPs (c) & lineage heterogeneity (d)
# ==============================================================================
k_conf = kang[
    (kang["gene_panel"] == "Blind_2000HVG") &
    (kang["design"] == "Confounded_Stim0.10_Ctrl0.50") &
    (kang["lineage_scope"] == "All_8_Lineages")
].copy()
C_KANG_SPECS = [
    ("RAPID-Dict (blind)", "Paired_Donor_t", "RAPID", S.C_SELF, True),
    ("scVI-MI", "Paired_Donor_t", "scVI (MI)", S.method_color("scVI-MI"), False),
    ("Raw Pseudobulk", "Paired_Donor_t", "Raw pseudobulk ($t$)", S.C_RAW, False),
    ("r_g-offset edgeR", "Paired_Donor_edgeR_QLF", "$r_g$-offset edgeR", S.method_color("Raw + r_g offset"), False),
    ("SAVER-MI", "Paired_Donor_t", "SAVER (MI)", S.method_color("SAVER-MI"), False),
    ("Raw Pseudobulk", "Paired_Donor_edgeR_QLF", "Raw pseudobulk (edgeR)", S.method_color("Pseudobulk edgeR-QLF"), False),
    ("Raw Single-Cell (Welch)", "Single_Cell_Welch", "Raw Welch", S.C_RAW, False),
    ("Sanity-MI", "Paired_Donor_t", "Sanity (MI)", S.method_color("Sanity-MI"), False),
    ("Raw Single-Cell (Wilcoxon)", "Single_Cell_Wilcoxon", "Raw Wilcoxon", S.method_color("Raw + Wilcoxon"), False),
    ("MAGIC", "Paired_Donor_t", "MAGIC", S.method_color("MAGIC"), False),
    ("SAVER", "Paired_Donor_t", "SAVER", S.method_color("SAVER"), False),
    ("scVI", "Paired_Donor_t", "scVI", S.method_color("scVI"), False),
    ("ALRA", "Paired_Donor_t", "ALRA", S.method_color("ALRA"), False),
    ("DCA", "Paired_Donor_t", "DCA", S.method_color("DCA"), False),
    ("RECODE", "Paired_Donor_t", "RECODE", S.method_color("RECODE"), False),
    ("Sanity", "Paired_Donor_t", "Sanity", S.method_color("Sanity"), False),
]

ax_c = ax_mm(34.5, 100.0, 45.5, 73.5)
C_KANG_NULL = []
for mk_k, eng_k, lbl_k, col_k, is_rap in C_KANG_SPECS:
    s20 = k_conf[(k_conf["method"] == mk_k) & (k_conf["test_engine"] == eng_k)]
    fp_v = float(s20["samedonor_ctrl010_vs_ctrl050_fp_q05"].iloc[0])
    C_KANG_NULL.append((lbl_k, fp_v, col_k, is_rap))
C_KANG_NULL.sort(key=lambda t: (t[1], 0 if t[3] else 1))

for i_c, (lbl_c, fp_c, col_c, is_rap) in enumerate(C_KANG_NULL):
    ax_c.barh(i_c, fp_c, height=0.70, color=S._mix(col_c, "white", 0.08 if is_rap else 0.18),
              edgecolor=S.stroke_color(col_c, 0.42), lw=0.45, zorder=2)

ax_c.set_xscale("symlog", linthresh=1.0)
ax_c.set_xlim(0.0, 2200.0)
ax_c.set_xticks([0, 1, 10, 100, 1000])
ax_c.set_xticklabels(["0", "1", "10", "100", "1k"], fontsize=S.FS_TICK)
ax_c.minorticks_off()
ax_c.set_yticks(range(len(C_KANG_NULL)))
ax_c.set_yticklabels([x[0] for x in C_KANG_NULL], fontsize=S.FS_TICK)
for tl, (_, _, _, is_rap) in zip(ax_c.get_yticklabels(), C_KANG_NULL):
    tl.set_color(S.C_LABEL)
    if is_rap:
        tl.set_fontweight("bold")
ax_c.invert_yaxis()
ax_c.tick_params(axis="y", length=0, pad=1.4)
ax_c.set_xlabel("Control 10% vs 50% null FPs (q < 0.05)", fontsize=S.FS_AXIS)
fig.text(2.6 / 180.0, 1.0 - 95.5 / H, "c", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
nums["kang_ctrl010_vs_050_null_fp"] = {k: round(v, 3) for k, v, _, _ in C_KANG_NULL}

# Panel d: Per-lineage inter_donor_sd_ratio (1.0 ideal) & across-donor r on Blind_2000HVG panel
LINS_EVAL = [
    ("CD4 T cells", "CD4 T"),
    ("CD14+ Monocytes", "CD14 Mono"),
    ("B cells", "B"),
    ("CD8 T cells", "CD8 T"),
    ("NK cells", "NK"),
    ("FCGR3A+ Monocytes", "FCGR3A"),
    ("Dendritic cells", "DC"),
]
D_METH = [
    ("RAPID-Dict (blind)", "RAPID", S.C_SELF, "-", "o", 1.35),
    ("Raw Pseudobulk", "Raw pseudobulk", S.C_RAW, "--", "o", 0.90),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI"), "--", "o", 0.85),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI"), ":", "o", 0.85),
    ("MAGIC", "MAGIC", S.method_color("MAGIC"), "-", "o", 0.80),
    ("scVI", "scVI", S.method_color("scVI"), "-", "o", 0.80),
    ("ALRA", "ALRA", S.method_color("ALRA"), "-", "o", 0.80),
    ("RECODE", "RECODE", S.method_color("RECODE"), "-", "o", 0.80),
]

k_lin = kang[
    (kang["gene_panel"] == "Blind_2000HVG") &
    (kang["design"] == "Confounded_Stim0.10_Ctrl0.50") &
    (kang["lineage_scope"].isin([x[0] for x in LINS_EVAL] + ["All_8_Lineages"])) &
    (kang["test_engine"] == "Paired_Donor_t")
].copy()

ax_d1 = ax_mm(95.5, 102.0, 81.5, 32.5)
ax_d2 = ax_mm(95.5, 141.0, 81.5, 32.5)
xs_l = np.arange(len(LINS_EVAL))
x_all = float(len(LINS_EVAL))

piv_sd = k_lin.pivot_table(index="method", columns="lineage_scope", values="inter_donor_sd_ratio")
piv_r = k_lin.pivot_table(index="method", columns="lineage_scope", values="median_across_donor_r")

S.ref_line(ax_d1, y=1.0, color=S.C_ALERT, lw=0.65)
ax_d1.axvline(x_all - 0.5, color="#B8C0C8", lw=0.5, ls="--", zorder=1)
ax_d2.axvline(x_all - 0.5, color="#B8C0C8", lw=0.5, ls="--", zorder=1)

kang_8lin_het = {}
for mk_f, lb_f, cl_f, ls_f, mkr_f, lw_f in D_METH:
    if mk_f not in piv_sd.index:
        continue
    ys_sd = np.array([float(piv_sd.loc[mk_f, k]) for k, _ in LINS_EVAL], dtype=float)
    ys_r = np.array([float(piv_r.loc[mk_f, k]) for k, _ in LINS_EVAL], dtype=float)
    all_sd = float(piv_sd.loc[mk_f, "All_8_Lineages"])
    all_r = float(piv_r.loc[mk_f, "All_8_Lineages"])
    is_r = (lb_f == "RAPID")
    ax_d1.plot(xs_l, ys_sd, color=cl_f, ls=ls_f, marker=mkr_f, ms=3.2 if is_r else 2.5, lw=lw_f,
               zorder=5 if is_r else 3, label=lb_f)
    ax_d1.scatter([x_all], [all_sd], color=cl_f, marker=mkr_f, s=15 if is_r else 10,
                  edgecolor=S.stroke_color(cl_f, 0.45) if is_r else "none", lw=0.45, zorder=6 if is_r else 3.5)
    ax_d2.plot(xs_l, ys_r, color=cl_f, ls=ls_f, marker=mkr_f, ms=3.2 if is_r else 2.5, lw=lw_f,
               zorder=5 if is_r else 3, label=lb_f)
    ax_d2.scatter([x_all], [all_r], color=cl_f, marker=mkr_f, s=15 if is_r else 10,
                  edgecolor=S.stroke_color(cl_f, 0.45) if is_r else "none", lw=0.45, zorder=6 if is_r else 3.5)
    kang_8lin_het[lb_f] = {
        "mean_8lin_sd_ratio": round(all_sd, 4),
        "mean_8lin_across_donor_r": round(all_r, 4),
        "per_lineage_sd_ratio": {LINS_EVAL[i][1]: round(float(ys_sd[i]), 4) for i in range(len(LINS_EVAL))},
        "per_lineage_across_donor_r": {LINS_EVAL[i][1]: round(float(ys_r[i]), 4) for i in range(len(LINS_EVAL))},
    }

ax_d1.set_xticks(np.arange(len(LINS_EVAL) + 1))
ax_d1.set_xticklabels([])
ax_d1.set_xlim(-0.4, len(LINS_EVAL) + 0.45)
ax_d1.tick_params(axis="y", labelsize=S.FS_TICK)
ax_d1.set_ylim(0.0, 4.25)
ax_d1.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
ax_d1.set_ylabel("Inter-donor s.d. ratio", fontsize=S.FS_AXIS)
lg_d1 = ax_d1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, fontsize=S.FS_LEGEND, frameon=False,
                     handlelength=1.05, handletextpad=0.25, columnspacing=0.80, labelspacing=0.16)
for tf in lg_d1.get_texts():
    tf.set_color(S.C_LABEL)
    if tf.get_text() == "RAPID":
        tf.set_fontweight("bold")
fig.text(84.2 / 180.0, 1.0 - 95.5 / H, "d", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

ax_d2.set_xticks(np.arange(len(LINS_EVAL) + 1))
ax_d2.set_xticklabels([x[1] for x in LINS_EVAL] + ["Mean"], rotation=32, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
ax_d2.set_xlim(-0.4, len(LINS_EVAL) + 0.45)
ax_d2.tick_params(axis="y", labelsize=S.FS_TICK)
ax_d2.set_ylim(0.0, 0.90)
ax_d2.set_yticks([0.0, 0.4, 0.8])
ax_d2.set_ylabel("Across-donor Pearson r", fontsize=S.FS_AXIS)
nums["kang_8lineage_heterogeneity"] = kang_8lin_het

S.save(fig, os.path.join(D.OUT, "EDFig6"))
D.record("edfig6", nums)
print("done EDFig6")
