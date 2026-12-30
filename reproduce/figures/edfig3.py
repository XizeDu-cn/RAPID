"""Extended Data Fig. 3 | Multi-round physical resequencing, smRNA FISH, co-expression and pseudotime benchmarks.
a, Shared S_{A cap B} versus newly discovered Delta_AB UMI composition of standalone deep run B and four-cohort mean CRPS comparing Delta_AB with standalone Y_B across 15 workflows.
b, Full-transcriptome (12,241 expressed genes) count-only validation on human melanoma Drop-seq versus independent smRNA FISH (per-gene KS distances across 15 GAPDH-normalized genes and 48-pair correlation RMSE).
c, Spurious correlation rate on uncorrelated gene pairs (|r| > 0.2) versus co-expression AUPRC across 8 10x datasets at 10% subsampled reads and 12 physically resequenced libraries against standalone run B.
d, Mouse neural GEM-X diffusion pseudotime scatter (10% reads vs full depth) and 22-cluster within-cluster Spearman correlations.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import spearmanr, wilcoxon
import rapid_style as S
import rapid_data as D

S.setup()

# Physical multi-round resequencing tables
rg_sum = D.load_p10("tables/p10_rg_physical_summary.csv")
t2_ep_all = D.load_p10("tables/p10_three_endpoints_all_samples.csv")
t2_ep_coh = D.load_p10("tables/p10_three_endpoints_cohort_means.csv")
t2_ov = D.load_p10("tables/p10_shared_umi_overlap_audit.csv")
rg_fly1 = D.load_p10("rg_audit/W1118CS_5d_1_rg_physical_audit.csv")

# Orthogonal melanoma Drop-seq + smRNA FISH tables (GSE99330; unified 12,241 genes in P15)
f_sum = D.load_p14("p15_melanoma_12241genes_fish_fair.csv").set_index("method")
f_ks = D.load_p14("p15_melanoma_fish_ks_per_gene_12241.csv")

# Co-expression and mouse neurogenesis pseudotime tables
g5 = D.load("E_*/P6_figs/g5_by_type.csv")
t7 = D.load_p10("tables/coexpr_8libs_3depths_with_pr.csv")
p10_co = D.load_p10("tables/p10_physical_coexpr_12libs.csv")
cells = D.load_p8("e5_perceiver_unify/pseudotime_mlp.csv.gz")

SHORT_P10 = {
    "Raw Shallow A": "Raw",
    "RAPID": "RAPID",
    "RAPID-Dict": "RAPID (count-only)",
    "SAVER": "SAVER",
    "SAVER-MI": "SAVER (MI)",
    "Sanity": "Sanity",
    "Sanity-MI": "Sanity (MI)",
    "scImpute": "scImpute",
    "scVI": "scVI",
    "MAGIC": "MAGIC",
    "DCA": "DCA",
    "ALRA": "ALRA",
    "RECODE": "RECODE",
    "AutoClass": "AutoClass",
    "DeepImpute": "DeepImpute",
    "MCV-SVD": "MCV-SVD",
    "Noise2Self-AE": "Noise2Self",
    "scFoundation": "scFoundation",
    "scPRINT": "scPRINT",
}


def mcol_p10(m):
    return S.C_RAW if m == "Raw Shallow A" else S.method_color(m)


H = 136.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


X_LEFT_LBL = 2.6 / 180.0

# ==============================================================================
# Row 1 (a, b): 4-cohort shared/new UMI composition & Delta_AB / Y_B CRPS (a);
#               All-12,241-Gene Melanoma Drop-seq vs smRNA FISH Validation (b)
# ==============================================================================
ROW1_Y = 9.5
ROW1_H = 34.5
ROW1_LBL_Y = 1.0 - 5.2 / H

# a_left: Shared vs newly discovered UMI composition of standalone Run B across 4 cohorts
ax_a1 = ax_mm(12.0, ROW1_Y, 24.5, ROW1_H)
COH_C = [
    ("1C_Fly_Brain_25d_Steep", "Fly\n25d"),
    ("1B_Fly_Brain_5d_CaseControl", "Fly\n5d"),
    ("1A_Human_PBMC2_10x", "PBMC\n10x"),
    ("2_Human_PBMC2_DropSeq_3Round", "Drop-\nseq"),
]
sh_emp, nw_emp, sh_pred = [], [], []
for ck, _ in COH_C:
    sub_o = t2_ov[t2_ov["cohort"] == ck]
    s_f = float(sub_o["hvg_shared_frac_of_YB"].mean() * 100.0)
    p_f = float((sub_o["rapid_pred_shared_SAB_per_cell"] / sub_o["hvg_te_YB_per_cell"]).mean() * 100.0)
    sh_emp.append(s_f)
    nw_emp.append(100.0 - s_f)
    sh_pred.append(p_f)
xc = np.arange(len(COH_C))
ax_a1.bar(xc, sh_emp, width=0.56, color="#5C8EC4", edgecolor=S.stroke_color("#5C8EC4", 0.42),
          lw=0.45, label="Shared $S_{A\\cap B}$")
ax_a1.bar(xc, nw_emp, bottom=sh_emp, width=0.56, color="#24588E", edgecolor=S.stroke_color("#24588E", 0.42),
          lw=0.45, label="New $\\Delta_{AB}$")
ax_a1.scatter(xc, sh_pred, s=15, marker="D", facecolor="#D16B38", edgecolor="white",
              lw=0.45, zorder=5, label="Pred. $S_{A\\cap B}$")
ax_a1.set_xticks(xc)
ax_a1.set_xticklabels([l for _, l in COH_C], fontsize=S.FS_TICK)
ax_a1.tick_params(axis="y", labelsize=S.FS_TICK)
ax_a1.set_ylim(0, 168)
ax_a1.set_yticks([0, 50, 100])
ax_a1.spines["left"].set_bounds(0, 100)
ax_a1.set_ylabel("Deep-run UMIs (%)", fontsize=S.FS_AXIS)
ax_a1.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.05), ncol=1, fontsize=S.FS_TICK, frameon=False,
             handlelength=0.80, handletextpad=0.22, labelspacing=0.13)
fig.text(X_LEFT_LBL, ROW1_LBL_Y, "a", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# a_right: 4-cohort mean CRPS comparing Pure New Molecules (Delta_AB) vs Standalone Run B (Y_B)
ax_a2 = ax_mm(55.5, ROW1_Y - 0.5, 28.5, ROW1_H + 1.0)
pv_d = t2_ep_coh.pivot_table(index="method", columns="cohort", values="crps_delta_new_best")
pv_b = t2_ep_coh.pivot_table(index="method", columns="cohort", values="crps_standalone_B")
common_m = [m for m in pv_d.index if pv_d.loc[m].notna().sum() == 4]
common_m.sort(key=lambda m: float(pv_d.loc[m].mean()))
yc = np.arange(len(common_m))
d_means = [float(pv_d.loc[m].mean()) for m in common_m]
b_means = [float(pv_b.loc[m].mean()) for m in common_m]
for i_m, m in enumerate(common_m):
    ax_a2.plot([d_means[i_m], b_means[i_m]], [i_m, i_m], color=S.C_BG_LINE, lw=0.60, zorder=1)
ax_a2.scatter(d_means, yc, s=11.0, marker="o", facecolor=[mcol_p10(m) for m in common_m],
              edgecolor=[S.stroke_color(mcol_p10(m), 0.45) for m in common_m], lw=0.45, zorder=4, label="$\\Delta_{AB}$")
ax_a2.scatter(b_means, yc, s=11.0, marker="^", facecolor="white",
              edgecolor=[mcol_p10(m) for m in common_m], lw=0.60, zorder=3, label="$Y_B$")
ax_a2.set_yticks(yc)
ax_a2.set_yticklabels([SHORT_P10.get(m, m) for m in common_m], fontsize=S.FS_TICK)
for tl, m in zip(ax_a2.get_yticklabels(), common_m):
    tl.set_color(S.C_LABEL)
    if m == "RAPID":
        tl.set_fontweight("bold")
ax_a2.invert_yaxis()
ax_a2.tick_params(axis="y", length=0, pad=1.6)
ax_a2.tick_params(axis="x", labelsize=S.FS_TICK)
ax_a2.set_xlabel("4-cohort mean CRPS", fontsize=S.FS_AXIS)
ax_a2.legend(loc="upper right", fontsize=S.FS_TICK, frameon=False, handletextpad=0.18, labelspacing=0.16)

# b_left: Per-gene KS distances across 15 GAPDH-normalized genes (unified continuous Gamma rate posterior)
RAP_FISH_KEY = "RAPID-Dict (calibrated 60-stratum tau_s)"
RAP_TAU1_KEY = "RAPID-Dict (uncalibrated tau=1)"
ax_b1 = ax_mm(101.0, ROW1_Y, 29.5, ROW1_H)
ks_ord = f_ks.sort_values(RAP_TAU1_KEY, ascending=True).reset_index(drop=True)
yg_ks = np.arange(len(ks_ord))
raw_ks = ks_ord["Raw Drop-seq"].to_numpy()
sav_ks = ks_ord["SAVER"].to_numpy()
smi_ks = ks_ord["SAVER-MI"].to_numpy()
rap_ks = ks_ord[RAP_TAU1_KEY].to_numpy()

for i_g in range(len(ks_ord)):
    row_vals = [raw_ks[i_g], sav_ks[i_g], smi_ks[i_g], rap_ks[i_g]]
    ax_b1.plot([min(row_vals), max(row_vals)], [i_g, i_g], color=S.C_BG_LINE, lw=0.55, zorder=1)

sc_rap = ax_b1.scatter(rap_ks, yg_ks, s=13.0, marker="o", facecolor=S.C_SELF, edgecolor=S.stroke_color(S.C_SELF, 0.45), lw=0.45, zorder=5.0, label="RAPID")
sc_smi = ax_b1.scatter(smi_ks, yg_ks, s=11.0, marker="^", facecolor="white", edgecolor=S.method_color("SAVER-MI"), lw=0.65, zorder=3.5, label="SAVER (MI)")
sc_sav = ax_b1.scatter(sav_ks, yg_ks, s=10.5, marker="s", facecolor="white", edgecolor=S.method_color("SAVER"), lw=0.65, zorder=3.0, label="SAVER")
sc_raw = ax_b1.scatter(raw_ks, yg_ks, s=10.5, marker="o", facecolor="white", edgecolor=S.C_RAW, lw=0.65, zorder=2.5, label="Raw")

ax_b1.set_yticks(yg_ks)
ax_b1.set_yticklabels(ks_ord["gene"].tolist(), fontsize=S.FS_TICK, fontstyle="italic", color=S.C_LABEL)
ax_b1.invert_yaxis()
ax_b1.tick_params(axis="y", length=0, pad=1.6)
ax_b1.tick_params(axis="x", labelsize=S.FS_TICK)
ax_b1.set_xlim(-0.02, 1.04)
ax_b1.set_ylim(len(ks_ord) - 0.35, -0.65)
ax_b1.set_xticks([0.0, 0.5, 1.0])
ax_b1.set_xlabel("KS distance vs FISH", fontsize=S.FS_AXIS)
lg_b1 = ax_b1.legend(handles=[sc_rap, sc_smi, sc_sav, sc_raw],
                     loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=2,
                     fontsize=S.FS_TICK, frameon=False,
                     columnspacing=0.60, handletextpad=0.14, labelspacing=0.13)
for t_ in lg_b1.get_texts():
    t_.set_color(S.C_LABEL)
    if t_.get_text() == "RAPID":
        t_.set_fontweight("bold")
fig.text(88.0 / 180.0, ROW1_LBL_Y, "b", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# b_right: All-12,241-gene 48 co-imaged pair correlation RMSE vs smRNA FISH (unified with Fig. 2b)
ax_b2 = ax_mm(148.5, ROW1_Y, 28.5, ROW1_H)
E4_METH = [
    (RAP_TAU1_KEY, "RAPID", S.C_SELF),
    ("SAVER (cor.genes)", "SAVER cor.genes", S.method_color("SAVER (cor.genes)")),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI")),
    ("Raw Drop-seq", "Raw Drop-seq", S.C_RAW),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI")),
    ("SAVER", "SAVER", S.method_color("SAVER")),
    ("ALRA", "ALRA", S.method_color("ALRA")),
    ("Sanity", "Sanity", S.method_color("Sanity")),
    ("scVI (posterior draws)", "scVI (draws)", S.method_color("scVI-MI")),
    ("scVI (mean)", "scVI", S.method_color("scVI")),
    ("RECODE", "RECODE", S.method_color("RECODE")),
    ("MAGIC", "MAGIC", S.method_color("MAGIC")),
    ("DCA", "DCA", S.method_color("DCA")),
]
E4_METH = [t for t in E4_METH if t[0] in f_sum.index]
E4_METH.sort(key=lambda t: float(f_sum.loc[t[0], "cor_coimaged_rmse"]))
for i_e, (mk_e, lb_e, cl_e) in enumerate(E4_METH):
    v_rm = float(f_sum.loc[mk_e, "cor_coimaged_rmse"])
    ax_b2.barh(i_e, v_rm, height=0.68, color=S._mix(cl_e, "white", 0.08 if mk_e.startswith("RAPID") else 0.18),
               edgecolor=S.stroke_color(cl_e, 0.42), lw=0.45)
ax_b2.set_yticks(range(len(E4_METH)))
ax_b2.set_yticklabels([lb for _, lb, _ in E4_METH], fontsize=S.FS_TICK)
for tl, (mk_e, _, _) in zip(ax_b2.get_yticklabels(), E4_METH):
    tl.set_color(S.C_LABEL)
    if mk_e.startswith("RAPID"):
        tl.set_fontweight("bold")
ax_b2.invert_yaxis()
ax_b2.tick_params(axis="y", length=0, pad=1.5)
ax_b2.tick_params(axis="x", labelsize=S.FS_TICK)
ax_b2.set_xlim(0, 0.64)
ax_b2.set_xticks([0.0, 0.2, 0.4, 0.6])
ax_b2.set_xlabel("48-pair corr. RMSE", fontsize=S.FS_AXIS)


# ==============================================================================
# Row 2 (c): Full-width twin scatter plots of null gene pairs |r| > 0.2 vs co-expression AUPRC
# ==============================================================================
ROW2_Y = 58.5
ROW2_H = 31.5
ROW2_LBL_Y = 1.0 - 54.5 / H

P_C = 0.10
t7_c = t7[~((t7["method"] == "scFoundation") & t7["library"].str.startswith("mouse_"))].copy()
C_POOLS = [
    ("Raw_Y", "Raw counts", "Raw_Y", "o", True),
    ("RAPID", "RAPID", "RAPID", "^", True),
    ("RAPID (Post-Mean)", "RAPID (posterior mean)", "RAPID", "o", False),
    ("SAVER (cor.genes)", "SAVER cor.genes", "SAVER (cor.genes)", "o", True),
    ("SAVER-MI", "SAVER (MI)", "SAVER-MI", "^", True),
    ("SAVER", "SAVER", "SAVER", "o", True),
    ("MAGIC", "MAGIC", "MAGIC", "o", True),
    ("DCA", "DCA", "DCA", "o", True),
    ("ALRA", "ALRA", "ALRA", "o", True),
    ("scFoundation", "scFoundation", "scFoundation", "o", True),
    ("scPRINT", "scPRINT", "scPRINT", "o", True),
    ("scVI", "scVI", "scVI", "o", True),
    ("RECODE", "RECODE", "RECODE", "o", True),
    ("AutoClass", "AutoClass", "AutoClass", "o", True),
    ("DeepImpute", "DeepImpute", "DeepImpute", "o", True),
    ("Sanity", "Sanity", "Sanity", "o", True),
    ("Sanity-MI", "Sanity (MI)", "Sanity-MI", "^", True),
    ("scImpute", "scImpute", "scImpute", "o", True),
]

C1_POS = {
    "RAPID": (1.15, 0.635, "left", "center"),
    "RAPID (posterior mean)": (12.5, 0.580, "right", "center"),
    "Raw counts": (2.3, 0.475, "right", "center"),
    "scImpute": (10.5, 0.425, "left", "center"),
    "SAVER cor.genes": (2.0, 0.345, "right", "center"),
    "SAVER (MI)": (1.7, 0.225, "right", "center"),
    "scFoundation": (11.5, 0.125, "right", "center"),
    "Sanity (MI)": (20.0, 0.345, "center", "bottom"),
    "MAGIC": (52.0, 0.445, "center", "bottom"),
    "DCA": (108.0, 0.355, "right", "bottom"),
    "SAVER": (29.0, 0.130, "center", "top"),
    "scVI": (75.0, 0.130, "center", "top"),
}

t7_mean = t7_c[np.isclose(t7_c.p, P_C)].groupby("method")[["null_fp_rate_gt020", "coexpr_auprc"]].mean()
ax_c1 = ax_mm(13.5, ROW2_Y, 72.5, ROW2_H)
ax_c1.set_xscale("symlog", linthresh=1)
for pool, lab, cm, mk, filled in C_POOLS:
    if pool not in t7_mean.index:
        continue
    x, y = float(t7_mean.loc[pool, "null_fp_rate_gt020"] * 100), float(t7_mean.loc[pool, "coexpr_auprc"])
    col = S.method_color(cm)
    is_r = S.is_rapid(lab)
    ax_c1.scatter(x, y, s=18.0 if lab == "RAPID" else 12.5, marker=mk, facecolor=col if filled else "white",
                  edgecolor=S.stroke_color(col, 0.45) if filled else col,
                  lw=0.55 if filled else 0.75, zorder=5 if is_r else 3)
    if lab in C1_POS:
        tx_1, ty_1, ha_1, va_1 = C1_POS[lab]
        ax_c1.annotate(lab, xy=(x, y), xytext=(tx_1, ty_1), fontsize=S.FS_TICK, ha=ha_1, va=va_1,
                       color=S.C_LABEL, fontweight="bold" if is_r else "normal",
                       arrowprops=dict(arrowstyle="-", color=S.C_REF, lw=0.32, shrinkA=0.5, shrinkB=2.0), zorder=6)
ax_c1.set_xlim(-0.15, 118)
ax_c1.set_xticks([0, 1, 10, 100])
ax_c1.set_xticklabels(["0", "1", "10", "100"])
ax_c1.minorticks_off()
ax_c1.tick_params(labelsize=S.FS_TICK)
ax_c1.set_xlabel("Null gene pairs |r| > 0.2 (%)", fontsize=S.FS_AXIS)
ax_c1.set_ylabel("Co-expression AUPRC", fontsize=S.FS_AXIS)
ax_c1.set_ylim(0.06, 0.70)
ax_c1.set_title("10x subsampling", loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal")
fig.text(X_LEFT_LBL, ROW2_LBL_Y, "c", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

p10_sub = p10_co[(p10_co["reference"] == "Standalone_XB") & (p10_co["eval_scope"] == "heldout_test_20pct")]
p10_mean = p10_sub.groupby("method")[["null_fp_rate_gt020", "coexpr_auprc"]].mean()
P10_POOLS = [
    ("Raw Shallow A", "Raw counts", "Raw_Y", "o", True),
    ("RAPID", "RAPID", "RAPID", "^", True),
    ("RAPID (Post-Mean)", "RAPID (posterior mean)", "RAPID", "o", False),
    ("SAVER-MI", "SAVER (MI)", "SAVER-MI", "^", True),
    ("SAVER", "SAVER", "SAVER", "o", True),
    ("MAGIC", "MAGIC", "MAGIC", "o", True),
    ("DCA", "DCA", "DCA", "o", True),
    ("ALRA", "ALRA", "ALRA", "o", True),
    ("scVI", "scVI", "scVI", "o", True),
    ("RECODE", "RECODE", "RECODE", "o", True),
    ("AutoClass", "AutoClass", "AutoClass", "o", True),
    ("DeepImpute", "DeepImpute", "DeepImpute", "o", True),
    ("Sanity", "Sanity", "Sanity", "o", True),
    ("Sanity-MI", "Sanity (MI)", "Sanity-MI", "^", True),
    ("scImpute", "scImpute", "scImpute", "o", True),
]
C2_POS = {
    "RAPID": (0.35, 0.825, "left", "center"),
    "Raw counts": (0.85, 0.665, "center", "top"),
    "RAPID (posterior mean)": (9.5, 0.690, "center", "top"),
    "scVI": (62.0, 0.635, "right", "center"),
    "DCA": (108.0, 0.555, "right", "bottom"),
    "MAGIC": (28.0, 0.520, "right", "center"),
    "scImpute": (4.0, 0.430, "left", "center"),
    "RECODE": (66.0, 0.340, "right", "bottom"),
    "SAVER (MI)": (1.8, 0.220, "left", "center"),
    "SAVER": (16.0, 0.145, "right", "center"),
    "Sanity": (55.0, 0.145, "center", "center"),
}
ax_c2 = ax_mm(104.5, ROW2_Y, 72.5, ROW2_H)
ax_c2.set_xscale("symlog", linthresh=1)
for pool, lab, cm, mk, filled in P10_POOLS:
    if pool not in p10_mean.index:
        continue
    x, y = float(p10_mean.loc[pool, "null_fp_rate_gt020"] * 100), float(p10_mean.loc[pool, "coexpr_auprc"])
    col = S.method_color(cm)
    is_r = S.is_rapid(lab)
    ax_c2.scatter(x, y, s=18.0 if lab == "RAPID" else 12.5, marker=mk, facecolor=col if filled else "white",
                  edgecolor=S.stroke_color(col, 0.45) if filled else col,
                  lw=0.55 if filled else 0.75, zorder=5 if is_r else 3)
    if lab in C2_POS:
        tx_2, ty_2, ha_2, va_2 = C2_POS[lab]
        ax_c2.annotate(lab, xy=(x, y), xytext=(tx_2, ty_2), fontsize=S.FS_TICK, ha=ha_2, va=va_2,
                       color=S.C_LABEL, fontweight="bold" if is_r else "normal",
                       arrowprops=dict(arrowstyle="-", color=S.C_REF, lw=0.32, shrinkA=0.5, shrinkB=2.0), zorder=6)
ax_c2.set_xlim(-0.15, 118)
ax_c2.set_xticks([0, 1, 10, 100])
ax_c2.set_xticklabels(["0", "1", "10", "100"])
ax_c2.minorticks_off()
ax_c2.tick_params(labelsize=S.FS_TICK)
ax_c2.set_ylim(0.08, 0.89)
ax_c2.set_xlabel("Null gene pairs |r| > 0.2 (%)", fontsize=S.FS_AXIS)
ax_c2.set_ylabel("Co-expression AUPRC", fontsize=S.FS_AXIS)
ax_c2.set_title("Physical resequencing", loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal")
mk_h = [
    plt.scatter([], [], s=11.5, marker="o", facecolor=S.C_RAW, edgecolor=S.stroke_color(S.C_RAW, 0.45), lw=0.50),
    plt.scatter([], [], s=11.5, marker="^", facecolor=S.C_RAW, edgecolor=S.stroke_color(S.C_RAW, 0.45), lw=0.50),
    plt.scatter([], [], s=11.5, marker="o", facecolor="white", edgecolor=S.C_RAW, lw=0.70),
]
ax_c2.legend(mk_h, ["Point estimate", "Posterior draws", "Posterior mean"], loc="upper right",
             fontsize=S.FS_TICK, frameon=False, handletextpad=0.22, labelspacing=0.18)


# ==============================================================================
# Row 3 (d): Mouse neurogenesis cell-level DPT & 22-cluster within-cluster DPT
# ==============================================================================
ROW3_Y = 104.0
ROW3_H = 21.5
ROW3_LBL_Y = 1.0 - 100.2 / H

for k, (col_name, lab, col) in enumerate([("Raw_Y", "Raw counts", S.C_RAW), ("RAPID-Self", "RAPID", S.C_SELF)]):
    ax_d = ax_mm(13.5 + k * 29.5, ROW3_Y, 23.5, ROW3_H)
    ax_d.scatter(cells.Truth_X0, cells[col_name], s=0.70, color=col, alpha=0.38, lw=0, rasterized=True)
    ax_d.plot([0, 1], [0, 1], color=S.C_REF, ls=(0, (3, 2)), lw=0.5)
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, 1)
    ax_d.set_xticks([0, 0.5, 1])
    ax_d.set_yticks([0, 0.5, 1])
    ax_d.tick_params(labelsize=S.FS_TICK)
    ax_d.set_title(lab, loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal")
    ax_d.set_xlabel("Full-depth DPT", fontsize=S.FS_AXIS)
    if k == 0:
        ax_d.set_ylabel("DPT at 10% reads", fontsize=S.FS_AXIS)
        fig.text(X_LEFT_LBL, ROW3_LBL_Y, "d", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
    else:
        ax_d.set_yticklabels([])

J_M = [("RAPID-Self", "RAPID"), ("Raw_Y", "Raw")] + [
    (m, "Sanity (MI)" if m == "Sanity-MI" else m) for m in S.PUBLISHED if m in cells.columns
]
rho_c = {}
for t_, g_ in cells.groupby("type"):
    if len(g_) >= 20:
        rho_c[t_] = {m: spearmanr(g_.Truth_X0, g_[m])[0] for m, _ in J_M}
RC = pd.DataFrame(rho_c).T
J_ORD = sorted(J_M, key=lambda t: -RC[t[0]].median())
ax_db = ax_mm(82.5, ROW3_Y, 94.5, ROW3_H)
for i_, (m, l_) in enumerate(J_ORD):
    col = S.method_color(m) if m != "Raw_Y" else S.C_RAW
    S.box(ax_db, i_, RC[m].to_numpy(), col, width=0.62, show_points=False)
    if not S.is_rapid(m):
        pv_ = float(wilcoxon(RC["RAPID-Self"], RC[m]).pvalue)
        ax_db.text(i_, 1.05, S.p_stars(pv_), ha="center", va="bottom", fontsize=S.FS_TICK, color=S.C_LABEL)
S.ref_line(ax_db, y=0)
ax_db.set_ylim(-0.85, 1.38)
ax_db.set_yticks([-0.5, 0, 0.5, 1])
ax_db.tick_params(axis="y", labelsize=S.FS_TICK)
ax_db.set_xticks(range(len(J_ORD)))
ax_db.set_xticklabels([l_ for _, l_ in J_ORD], rotation=36, ha="right", fontsize=S.FS_TICK, rotation_mode="anchor")
for tl, (m, _) in zip(ax_db.get_xticklabels(), J_ORD):
    tl.set_color(S.C_LABEL)
    if S.is_rapid(m):
        tl.set_fontweight("bold")
ax_db.set_ylabel("Within-cluster $\\rho$", fontsize=S.FS_AXIS)

S.save(fig, os.path.join(D.OUT, "EDFig3"))

# Preserve complete ledger entries in numbers/edfig3.json
sub_fly = rg_fly1[rg_fly1["umi_sum_AB"] >= 30].copy()
emp_f = sub_fly["r_g_empirical_AB"].to_numpy()
pred_f = sub_fly["r_g_rapid_sext"].to_numpy()
r_f = float(stats.pearsonr(pred_f, emp_f).statistic)
mae_f = float(np.abs(pred_f - emp_f).mean())
mat_mae = rg_sum[["uniform_p_mae", "rapid_sext_mae"]].to_numpy()
pv_rg = float(stats.wilcoxon(mat_mae[:, 0] - mat_mae[:, 1]).pvalue)

fly_ep = t2_ep_all[t2_ep_all["cohort"].str.contains("Fly")].copy()
fly_piv = fly_ep.pivot(index="sample", columns="method", values="crps_delta_new_best")
fly_m_order = fly_piv.median().sort_values().index.tolist()
fly_rap_v = fly_piv["RAPID"].to_numpy()
fly_stats = {}
for m in fly_m_order:
    vals = fly_piv[m].to_numpy()
    if m == "RAPID":
        fly_stats[m] = {"median": round(float(np.median(vals)), 4), "mean": round(float(np.mean(vals)), 4)}
    else:
        pw_f = float(wilcoxon(fly_rap_v, vals).pvalue)
        fly_stats[m] = {
            "median": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "rapid_wins_of_10": int((fly_rap_v < vals).sum()),
            "wilcoxon_p_vs_rapid": pw_f,
        }

G5_ROWS = [("RAPID-Self", "RAPID"), ("Raw_Y", "Raw counts")] + [
    (m, "Sanity (MI)" if S.DISPLAY.get(m, m) == "Sanity-MI" else S.DISPLAY.get(m, m)) for m in S.PUBLISHED
]
types_ = sorted(g5.type.unique(), key=lambda t: int(t[1:]))
fpm = g5.pivot_table(index="method", columns="type", values="fp").reindex(index=[m for m, _ in G5_ROWS], columns=types_)
fpm["total_fp"] = fpm.sum(axis=1)

D.record("edfig3", {
    "panels": ["a", "b", "c", "d"],
    "fly_rg_pearson_r": round(r_f, 4),
    "fly_rg_mae": round(mae_f, 4),
    "reseq_12lib_uniform_mae_mean": round(float(mat_mae[:, 0].mean()), 4),
    "reseq_12lib_rapid_mae_mean": round(float(mat_mae[:, 1].mean()), 4),
    "reseq_12lib_wilcoxon_p": pv_rg,
    "fly_10brains_delta_ab_crps": fly_stats,
    "melanoma_rapid_variants": {
        "RAPID (tau=1)": {
            "ks_mean_15genes": round(float(f_sum.loc[RAP_TAU1_KEY, "ks_mean_15genes"]), 4),
            "gini_rmse": round(float(f_sum.loc[RAP_TAU1_KEY, "gini_rmse"]), 4),
            "cor_coimaged_pearson_r": round(float(f_sum.loc[RAP_TAU1_KEY, "cor_coimaged_pearson_r"]), 4),
            "cor_coimaged_rmse": round(float(f_sum.loc[RAP_TAU1_KEY, "cor_coimaged_rmse"]), 4),
            "r_BABAM1_LMNA": round(float(f_sum.loc[RAP_TAU1_KEY, "r_BABAM1_LMNA"]), 4),
            "weak_pairs_frac_gt05": round(float(f_sum.loc[RAP_TAU1_KEY, "weak_pairs_frac_gt05"]), 4),
        },
        "RAPID (+tau_s)": {
            "ks_mean_15genes": round(float(f_sum.loc[RAP_FISH_KEY, "ks_mean_15genes"]), 4),
            "gini_rmse": round(float(f_sum.loc[RAP_FISH_KEY, "gini_rmse"]), 4),
            "cor_coimaged_pearson_r": round(float(f_sum.loc[RAP_FISH_KEY, "cor_coimaged_pearson_r"]), 4),
            "cor_coimaged_rmse": round(float(f_sum.loc[RAP_FISH_KEY, "cor_coimaged_rmse"]), 4),
            "r_BABAM1_LMNA": round(float(f_sum.loc[RAP_FISH_KEY, "r_BABAM1_LMNA"]), 4),
            "weak_pairs_frac_gt05": round(float(f_sum.loc[RAP_FISH_KEY, "weak_pairs_frac_gt05"]), 4),
        },
    },
    "melanoma_12241genes_fish": {
        mk: {
            "n_genes": int(f_sum.loc[mk, "n_genes"]),
            "ks_mean_15genes": round(float(f_sum.loc[mk, "ks_mean_15genes"]), 4),
            "gini_rmse": round(float(f_sum.loc[mk, "gini_rmse"]), 4),
            "cor_coimaged_pearson_r": round(float(f_sum.loc[mk, "cor_coimaged_pearson_r"]), 4),
            "cor_coimaged_rmse": round(float(f_sum.loc[mk, "cor_coimaged_rmse"]), 4),
            "r_BABAM1_LMNA": round(float(f_sum.loc[mk, "r_BABAM1_LMNA"]), 4),
            "weak_pairs_frac_gt05": round(float(f_sum.loc[mk, "weak_pairs_frac_gt05"]), 4),
        }
        for mk in f_sum.index
    },
    "fish_BABAM1_LMNA_ref": 0.681,
    "homogeneous_pbmc8k_4cluster_null_fp": {k: int(v) for k, v in fpm["total_fp"].items()},
    "coexpr_8libs_p010_auprc": {k: round(float(v), 4) for k, v in t7_mean["coexpr_auprc"].items()},
    "coexpr_12libs_runB_auprc": {k: round(float(v), 4) for k, v in p10_mean["coexpr_auprc"].items()},
    "gemx_within_cluster_dpt_median": {m: round(float(RC[m].median()), 4) for m, _ in J_M},
})
print("done EDFig3")
