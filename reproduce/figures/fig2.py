"""Fig. 2 (Spacious 7-panel layout a–g):
a, Captured UMI scale recovery across sequencing depths and 99.3%-detected Drop-seq saturation safety brake.
b, Cross-modality all-12,241-gene Melanoma Drop-seq (8,498 cells) vs smRNA FISH (88,040 cells) benchmark.
c, Single-cell optical smRNA FISH vs Drop-seq cross-cell density curves for CCNA2 and LMNA.
d, 28-gene PBMC correlation chord networks (left) and 8-dataset co-expression precision–recall curves (right).
e, Pairwise correlation ridgelines across 5,000 uncorrelated gene pairs (|r| > 0.2).
f, Mouse cortical neurogenesis developmental trajectory UMAPs (left, 1,820 cells) and pseudotime transcriptional-cascade heatmaps across 16 canonical regulators (right, 928 dorsal cortical neurogenesis cells).
g, Preservation of 0.2% diluted rare cell states (10–11 cells; background marker leakage vs 5%-FDR recall).
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde, spearmanr, wilcoxon
import rapid_style as S
import rapid_data as D

S.setup()
ORACLE = {"Truth_X0", "scVI-全深"}

e1_co = D.load("B_*/wave2_baselines/wave2_baselines_E1_8lib.csv")
cx = D.load_np("E_*/P6_figs/coexpr.npz")
dp = D.load("E_*/P6_figs/dotplot.csv")
pt = D.load("C_*/P6_posthoc_17表/table_13_mouse_neurogenesis_pseudotime_ci.csv")
pt = pt[~pt.method.str.contains("Perceiver|P-th-anc", case=False, na=False)].copy()
cells_pt = D.load_p8("e5_perceiver_unify/pseudotime_mlp.csv.gz")
sat = D.load("B_*/wave0_directions/step0_cell_saturation_summary.csv")
npca = D.load("E_*/P6_figs/null_pca.csv.gz")
bstat = D.load("E_*/P6_figs/depth_bins_stat.csv").set_index("Unnamed: 0")

t2_ep = D.load_p10("tables/p10_three_endpoints_cohort_means.csv")
t2_ov = D.load_p10("tables/p10_shared_umi_overlap_audit.csv")
p13_fish = D.load_p13("p13_melanoma_fish_summary.csv")
p15_fish = D.load_p14("p15_melanoma_12241genes_fish_fair.csv")
f_npz = np.load(os.path.join(D.P14_DIR, "p15_melanoma_fish_plotdata_12241.npz"), allow_pickle=True)
neuro_cas_npz = np.load(os.path.join(D.P14_DIR, "p15_neurogenesis_cascade_plotdata.npz"), allow_pickle=True)
neuro_cas_df = D.load_p14("p15_neurogenesis_cascade_metrics.csv")
rare_strip_npz = np.load(os.path.join(D.P14_DIR, "p15_rare_02pct_10cells_strip.npz"), allow_pickle=True)
e3 = D.load_p8("e3_e4_theory/p8_e3_mcv_noise2self_8lib.csv")
p12_pbmc = D.load_p12("p12_indep_lib_pbmc2_cross_protocol.csv")
dil = D.load_p12("p12_rare_state_dilution.csv")
co8_df = D.load_p10("tables/coexpr_8libs_3depths_with_pr.csv")
p10_co = D.load_p10("tables/p10_physical_coexpr_12libs.csv")
with open(os.path.join(D.P10_DIR, "tables/coexpr_pr_curves_all.json")) as _jf:
    co_pr_json = json.load(_jf)

H = 185.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


def short(m):
    return {
        "Raw_Y": "Raw",
        "Raw Shallow A": "Raw",
        "RAPID-Self": "RAPID",
        "Sanity-MI": "Sanity (MI)",
        "SAVER-MI": "SAVER (MI)",
        "scFoundation": "scFoundation",
    }.get(m, m)


nums = {"panels": ["a", "b", "c", "d", "e", "f", "g"]}

X_LEFT_LBL = 2.6 / 180.0

# ==============================================================================
# Row 1 (a, b, c): UMI scale & safety brake (a) + Melanoma FISH benchmark (b) + CCNA2/LMNA densities (c)
# ==============================================================================
ROW1_Y = 7.5
ROW1_H = 34.5
ROW1_LBL_Y = 1.0 - 6.0 / H

pv_ex = t2_ep.pivot_table(index="method", columns="cohort", values="crps_delta_new_best")
pv_ex_b = t2_ep.pivot_table(index="method", columns="cohort", values="crps_standalone_B")
nums["p10_physical_delta_new_cohorts"] = pv_ex.round(4).to_dict()
nums["p10_physical_standalone_B_cohorts"] = pv_ex_b.round(4).to_dict()
nums["p10_shared_umi_overlap"] = {
    "hvg_shared_frac_min": round(float(t2_ov["hvg_shared_frac_of_YB"].min()), 4),
    "hvg_shared_frac_median": round(float(t2_ov["hvg_shared_frac_of_YB"].median()), 4),
    "hvg_shared_frac_max": round(float(t2_ov["hvg_shared_frac_of_YB"].max()), 4),
    "rapid_surv_pearson_min": round(float(t2_ov["rapid_surv_gene_pearson_r"].min()), 4),
}

# ---------- a: Captured UMI scale recovery & 99.3%-detected Drop-seq safety brake ----------
ax_a = ax_mm(12.5, ROW1_Y, 45.5, ROW1_H)
xs_b = np.array([0, 1, 2, 3], dtype=float)
sat_sub = p12_pbmc[p12_pbmc.analysis_mode == "Saturated_LowCapture_SelfBraking_DropSeq_704M"].set_index("method")
e3_mol = e3.groupby(["p", "method"])["mol_ratio_overall"].mean().unstack("p")


def get_mol_curve(e3_name, sat_name):
    v = [float(e3_mol.loc[e3_name, pp]) for pp in (0.10, 0.25, 0.50)]
    v.append(float(sat_sub.loc[sat_name, "total_umi_inflation_vs_input"]) if sat_name in sat_sub.index else 1.0)
    return np.array(v, dtype=float)


ax_a.axhline(1.0, color=S.C_TRUTH, lw=0.80, ls=(0, (3, 1.8)), zorder=2)

for m_e3, m_sat, lbl_b, col_b, ls_b, lw_b, z_b in [
    ("RAPID", "RAPID (Molecule Self-Braking, p=0.9)", "RAPID", S.C_SELF, "-", 1.65, 6),
    ("Raw_Y", "Observed Saturated Drop-seq (99.3% sat)", "Low-depth raw", S.C_RAW, "--", 1.20, 4),
    ("SAVER-MI", "SAVER", "SAVER", S.method_color("SAVER"), ":", 1.05, 3.5),
    ("MCV-SVD", None, "Count split", S.method_color("MCV-SVD"), "-", 1.00, 3),
]:
    yb = get_mol_curve(m_e3, m_sat) if m_sat else np.array([float(e3_mol.loc[m_e3, pp]) for pp in (0.10, 0.25, 0.50)] + [1.0])
    ax_a.plot(xs_b, yb, color=col_b, ls=ls_b, lw=lw_b, marker="o", ms=3.4 if m_e3 == "RAPID" else 2.7,
              mec="white", mew=0.40, zorder=z_b, label=lbl_b)

scf_3 = [float(e3_mol.loc["scFoundation", pp]) for pp in (0.10, 0.25, 0.50)]
scf_sat_t4 = float(sat_sub.loc["scFoundation (t4=10k target)", "total_umi_inflation_vs_input"])
scf_plot = np.array(scf_3 + [3.44])
col_scf = S.method_color("scFoundation")
ax_a.plot(xs_b[:3], scf_plot[:3], color=col_scf, lw=1.10, marker="o", ms=2.9,
          mec="white", mew=0.35, zorder=4, label="scFoundation")
ax_a.plot([2, 3], [scf_plot[2], scf_plot[3]], color=col_scf, lw=0.85, ls=":", zorder=4)
ax_a.scatter([3], [3.44], marker="^", s=24, color=col_scf, edgecolor=S.stroke_color(col_scf, 0.45), lw=0.50,
             zorder=5, clip_on=False, label="scFoundation (10k)")
ax_a.text(3.04, 3.56, f"↑ {scf_sat_t4:.1f}×", fontsize=S.FS_ANNOT, color=S.C_LABEL,
          ha="center", va="bottom", clip_on=False, zorder=6)
ax_a.axvline(2.52, color=S.C_REF, lw=0.55, ls="--", zorder=1)

ax_a.set_xlim(-0.26, 3.42)
ax_a.set_ylim(0.15, 3.82)
ax_a.set_xticks(xs_b)
ax_a.set_xticklabels(["10% reads", "25% reads", "50% reads", "99.3% sat.\nDrop-seq"], fontsize=S.FS_TICK)
ax_a.set_yticks([0.5, 1.0, 2.0, 3.0])
ax_a.set_yticklabels(["0.5×", "1.0×", "2.0×", "3.0×"], fontsize=S.FS_TICK)
ax_a.set_ylabel("Recovered / true UMIs", fontsize=S.FS_AXIS)
leg_a = ax_a.legend(loc="upper left", bbox_to_anchor=(0.31, 1.05), fontsize=S.FS_LEGEND,
                    handlelength=0.85, handletextpad=0.22, labelspacing=0.12, frameon=False)
leg_a.set_zorder(7.0)
fig.text(X_LEFT_LBL, ROW1_LBL_Y, "a", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

nums["molecule_scale_and_selfbraking"] = {
    "rapid_mol_ratio_8lib": {str(pp): float(e3_mol.loc["RAPID", pp]) for pp in (0.10, 0.25, 0.50)},
    "raw_mol_ratio_8lib": {str(pp): float(e3_mol.loc["Raw_Y", pp]) for pp in (0.10, 0.25, 0.50)},
    "mcv_mol_ratio_8lib": {str(pp): float(e3_mol.loc["MCV-SVD", pp]) for pp in (0.10, 0.25, 0.50)},
    "saturated_dropseq_704M_inflation": sat_sub["total_umi_inflation_vs_input"].round(4).to_dict(),
    "saturated_dropseq_704M_zero_fill": sat_sub["zero_entry_fill_fraction"].round(6).to_dict(),
}

# ---------- b: All-12,241-gene Melanoma Drop-seq vs smRNA FISH (88,040 cells) ----------
ax_b = ax_mm(71.0, ROW1_Y, 47.0, ROW1_H)
pf_idx = p15_fish.set_index("method")
FISH_SHOW = [
    ("RAPID-Dict (uncalibrated tau=1)", "RAPID", S.C_SELF, 36),
    ("SAVER", "SAVER", S.method_color("SAVER"), 22),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI"), 22),
    ("scVI (posterior draws)", "scVI (draws)", S.method_color("scVI-MI"), 22),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI"), 22),
    ("Raw Drop-seq", "Raw", S.C_RAW, 22),
    ("ALRA", "ALRA", S.method_color("ALRA"), 22),
    ("RECODE", "RECODE", S.method_color("RECODE"), 22),
    ("MAGIC", "MAGIC", S.method_color("MAGIC"), 22),
    ("scVI (mean)", "scVI", S.method_color("scVI"), 22),
    ("Sanity", "Sanity", S.method_color("Sanity"), 22),
    ("DCA", "DCA", S.method_color("DCA"), 22),
]
FISH_POS = {
    "RAPID-Dict (uncalibrated tau=1)": (0.205, 0.772, "left", "center"),
    "SAVER-MI": (0.262, 0.710, "left", "center"),
    "SAVER": (0.380, 0.658, "left", "center"),
    "scVI (posterior draws)": (0.090, 0.630, "left", "bottom"),
    "Sanity-MI": (0.094, 0.450, "left", "top"),
    "ALRA": (0.260, 0.578, "left", "bottom"),
    "scVI (mean)": (0.286, 0.460, "left", "top"),
    "Sanity": (0.415, 0.502, "left", "top"),
    "MAGIC": (0.432, 0.584, "left", "center"),
    "RECODE": (0.198, 0.354, "center", "top"),
    "DCA": (0.368, 0.326, "left", "center"),
    "Raw Drop-seq": (0.658, 0.676, "center", "bottom"),
}
fish_nums = {}
for m_k, r_f in pf_idx.iterrows():
    fish_nums[m_k] = {
        "ks_15": round(float(r_f["ks_mean_15genes"]), 4),
        "ks_median_15": round(float(r_f["ks_median_15genes"]), 4),
        "ks_CCNA2": round(float(r_f["ks_CCNA2"]), 4),
        "ks_LMNA": round(float(r_f["ks_LMNA"]), 4),
        "gini_rmse": round(float(r_f["gini_rmse"]), 4),
        "cor_48_r": round(float(r_f["cor_48pairs_r"]), 4),
        "cor_48_rmse": round(float(r_f["cor_coimaged_rmse"]), 4),
        "r_BABAM1_LMNA": round(float(r_f["r_BABAM1_LMNA"]), 4),
        "weak_pairs_frac_gt05": round(float(r_f["weak_pairs_frac_gt05"]), 4),
    }
for m_k, m_lbl, col_f, sz_f in FISH_SHOW:
    if m_k not in pf_idx.index:
        continue
    r_f = pf_idx.loc[m_k]
    kx = float(r_f["ks_mean_15genes"])
    cy = float(r_f["cor_48pairs_r"])
    is_rap = m_k.startswith("RAPID")
    is_mi_draw = m_k in ("scVI (posterior draws)", "Sanity-MI", "SAVER-MI")
    ax_b.scatter([kx], [cy], s=sz_f, marker="o",
                 facecolor="white" if is_mi_draw else col_f,
                 edgecolor=col_f if is_mi_draw else (S.stroke_color(col_f, 0.45) if is_rap else "white"),
                 lw=1.00 if is_mi_draw else (0.60 if is_rap else 0.45),
                 zorder=6 if is_rap else (4 if is_mi_draw else 3))
    if m_k in FISH_POS:
        tx, ty, tha, tva = FISH_POS[m_k]
        ax_b.annotate(
            m_lbl, xy=(kx, cy), xytext=(tx, ty),
            fontsize=S.FS_ANNOT,
            color=S.C_LABEL,
            fontweight="bold" if is_rap else "normal",
            ha=tha, va=tva,
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.36, shrinkA=0.5, shrinkB=1.8),
            zorder=7 if is_rap else 5,
        )
ax_b.set_xlim(0.080, 0.742)
ax_b.set_ylim(0.26, 0.83)
ax_b.set_xticks([0.1, 0.3, 0.5, 0.7])
ax_b.set_yticks([0.3, 0.5, 0.7])
ax_b.tick_params(axis="both", labelsize=S.FS_TICK)
ax_b.set_xlabel("Mean KS distance vs smRNA FISH (15 genes)", fontsize=S.FS_AXIS)
ax_b.set_ylabel("Co-imaged gene-pair r", fontsize=S.FS_AXIS)
fig.text(61.5 / 180.0, ROW1_LBL_Y, "b", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
nums["melanoma_smrna_fish"] = fish_nums
nums["melanoma_smrna_fish_2000hvg_p13"] = {
    m_k: {
        "ks_15": round(float(r_f["ks_mean_15genes"]), 4),
        "cor_48_r": round(float(r_f["cor_coimaged_pearson_r"]), 4),
    }
    for m_k, r_f in p13_fish.set_index("method").iterrows()
}
nums["kbar_umi_spearman"] = {
    str(pp): [float(sat[sat.p == pp].spearman_u_vs_kbar.min()), float(sat[sat.p == pp].spearman_u_vs_kbar.max())]
    for pp in (0.5, 0.25, 0.1)
}

# ---------- c: Optical smRNA FISH vs Drop-seq single-cell densities (CCNA2 top, LMNA bottom) ----------
C_FISH_FILL = "#E8ECEF"
C_FISH_EDGE = S.C_TRUTH

showcase_nums = {}
for idx_g, (g_nm, xmax_g, xticks_g, ymax_g, bw_f) in enumerate([
    ("CCNA2", 52.0, [0, 25, 50], 0.158, 0.28),
    ("LMNA", 440.0, [0, 200, 400], 0.0128, 0.22),
]):
    ax_cg = ax_mm(130.5, ROW1_Y + idx_g * 19.5, 46.5, 15.0)
    xg = np.linspace(0, xmax_g, 280)
    f_arr_full = f_npz[f"fish_{g_nm}"]
    f_arr_full = f_arr_full[np.isfinite(f_arr_full)]
    f_arr = f_arr_full[(f_arr_full >= 0) & (f_arr_full <= xmax_g * 1.4)]
    yf = gaussian_kde(f_arr, bw_method=bw_f)(xg)

    ax_cg.fill_between(xg, 0, yf, facecolor=C_FISH_FILL, edgecolor=C_FISH_EDGE,
                       alpha=0.90, lw=0.60, zorder=1.5, label="smRNA FISH")
    ax_cg.plot(xg, yf, color=C_FISH_EDGE, lw=0.95, zorder=5.9)

    g_q_dict = {
        "smRNA_FISH": {
            "n_cells": int(len(f_arr_full)),
            "q25": round(float(np.percentile(f_arr_full, 25)), 2),
            "median": round(float(np.median(f_arr_full)), 2),
            "q75": round(float(np.percentile(f_arr_full, 75)), 2),
            "zero_frac": round(float((f_arr_full == 0).mean()), 4),
        }
    }

    for k_npz, lbl_d, col_d, ls_d, lw_d, z_d in [
        (f"Raw_Drop_seq_{g_nm}", "Raw", S.C_RAW, "--", 0.85, 3.0),
        (f"MAGIC_{g_nm}", "MAGIC", S.method_color("MAGIC"), "-.", 0.92, 3.6),
        (f"DCA_{g_nm}", "DCA", S.method_color("DCA"), (0, (3, 1.4)), 0.90, 3.9),
        (f"SAVER_{g_nm}", "SAVER", S.method_color("SAVER"), ":", 1.05, 4.2),
        (f"Sanity_{g_nm}", "Sanity", S.method_color("Sanity"), (0, (4.2, 1.4, 1.0, 1.4)), 0.90, 4.5),
        (f"RAPID_Dict_gamma_tau1_{g_nm}", "RAPID", S.C_SELF, "-", 1.75, 5.5),
    ]:
        arr_full = f_npz[k_npz]
        arr_full = arr_full[np.isfinite(arr_full)]
        arr_m = arr_full[(arr_full >= 0) & (arr_full <= xmax_g * 1.5)]
        ym = gaussian_kde(arr_m, bw_method=bw_f)(xg)
        ax_cg.plot(xg, ym, color=col_d, ls=ls_d, lw=lw_d, zorder=z_d, label=lbl_d)
        g_q_dict[lbl_d] = {
            "n_cells": int(len(arr_full)),
            "q25": round(float(np.percentile(arr_full, 25)), 2),
            "median": round(float(np.median(arr_full)), 2),
            "q75": round(float(np.percentile(arr_full, 75)), 2),
            "zero_frac": round(float((arr_full == 0).mean()), 4),
        }
    showcase_nums[g_nm] = g_q_dict

    ax_cg.set_xlim(0, xmax_g)
    ax_cg.set_ylim(0, ymax_g)
    ax_cg.set_yticks([])
    ax_cg.set_xticks(xticks_g)
    ax_cg.tick_params(axis="x", labelsize=S.FS_TICK, pad=1.2)
    ax_cg.set_ylabel("Density", fontsize=S.FS_AXIS, labelpad=2.2)

    if idx_g == 0:
        ax_cg.text(0.98, 0.25, g_nm, transform=ax_cg.transAxes, ha="right", va="bottom",
                   fontsize=S.FS_ANNOT, fontstyle="italic", fontweight="bold", color=S.C_LABEL)
        leg_c = ax_cg.legend(loc="upper right", bbox_to_anchor=(1.04, 1.20), ncol=2,
                             fontsize=S.FS_LEGEND, frameon=False,
                             handlelength=0.82, columnspacing=0.48, handletextpad=0.22, labelspacing=0.11, borderpad=0.05)
        leg_c.set_zorder(7.0)
        fig.text(123.5 / 180.0, ROW1_LBL_Y, "c", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
    else:
        ax_cg.text(0.98, 0.88, g_nm, transform=ax_cg.transAxes, ha="right", va="top",
                   fontsize=S.FS_ANNOT, fontstyle="italic", fontweight="bold", color=S.C_LABEL)
        ax_cg.set_xlabel("GAPDH-norm. molecule count", fontsize=S.FS_AXIS)

nums["smfish_ccna2_lmna_showcase"] = showcase_nums

# Preserve homogeneous-cell PCA & depth-bins ledger numbers in JSON
ALL_M = ["Truth_X0", "Raw_Y", "RAPID-Self"] + S.PUBLISHED + S.REFERENCE_METHODS
nums["null_pca_pc1_var"] = {m: float(npca[npca.method == m].v1.iloc[0]) for m in ALL_M if (npca.method == m).any()}
nums["null_pca_abs_rho_pc1_depth"] = {m: float(npca[npca.method == m].r1.iloc[0]) for m in ALL_M if (npca.method == m).any()}
nums["null_pca_n_cells"] = int((npca.method == "Truth_X0").sum())
nums["depth_bins_frac_trend"] = {m: float(bstat.loc[m, "frac_abs_r_gt_07"]) for m in ALL_M if m in bstat.index}


# ==============================================================================
# Row 2 (d, e): 28-gene PBMC networks + 8-dataset PR curves (d); 5,000 uncorrelated pairs (e)
# ==============================================================================
ROW2_Y = 56.5
ROW2_H = 39.5
ROW2_LBL_Y = 1.0 - 54.6 / H

CX = [
    ("Truth_X0", "Full depth"), ("Raw_Y", "Raw counts"), ("RAPID-Self", "RAPID"),
    ("SAVER", "SAVER"), ("MAGIC", "MAGIC"), ("DCA", "DCA"),
]
n_mod = int(cx["n_mod"])
n_g = len(cx["genes"])
ang = np.concatenate([np.linspace(105, 255, n_mod), np.linspace(-75, 75, n_g - n_mod)]) * np.pi / 180
pos = np.c_[np.cos(ang), np.sin(ang)]
iu = np.triu_indices(n_g, 1)
EDGE_R = 0.2
truth_edge = np.abs(cx["mod_" + "Truth_X0"][iu]) > EDGE_R
net_nums = {}
for k, (m, lab) in enumerate(CX):
    r_c, c_c = divmod(k, 3)
    ax_n = ax_mm(7.5 + c_c * 18.6, 59.5 + r_c * 21.5, 14.0, 14.0)
    e = np.abs(cx["mod_" + m][iu]) > EDGE_R
    keep, extra = e & truth_edge, e & ~truth_edge
    true_edge_col = S.C_TRUTH if m == "Truth_X0" else (S.C_SELF if m == "RAPID-Self" else S.C_RAW)
    false_edge_col = "#C44D5E"
    for sel, col, lw, z in ((keep, true_edge_col, 0.36, 1), (extra, false_edge_col, 0.30, 2)):
        for i_, j_ in zip(iu[0][sel], iu[1][sel]):
            p0, p2 = pos[i_], pos[j_]
            p1 = (p0 + p2) / 2 * 0.35
            tt = np.linspace(0, 1, 20)[:, None]
            cv = (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * p1 + tt ** 2 * p2
            ax_n.plot(cv[:, 0], cv[:, 1], color=col, lw=lw, alpha=0.78, zorder=z, solid_capstyle="round")
    node_col = S.method_color(m) if m != "Raw_Y" else S.C_RAW
    ax_n.scatter(pos[:n_mod, 0], pos[:n_mod, 1], s=4.5, color=node_col,
                 edgecolor="white", lw=0.25, zorder=3)
    ax_n.scatter(pos[n_mod:, 0], pos[n_mod:, 1], s=4.5, color="white",
                 edgecolor=node_col, lw=0.45, zorder=3)
    ax_n.set_xlim(-1.15, 1.15)
    ax_n.set_ylim(-1.15, 1.15)
    ax_n.set_aspect("equal")
    ax_n.axis("off")
    ax_n.set_title(lab, color=S.C_LABEL, fontweight="normal", fontsize=S.FS_TITLE, pad=1.0)
    n_keep, n_extra = int(keep.sum()), int(extra.sum())
    net_nums[m] = {"true_edges_kept": n_keep, "spurious_edges": n_extra, "true_edges_total": int(truth_edge.sum())}
    if k == 0:
        fig.text(X_LEFT_LBL, ROW2_LBL_Y, "d", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
for m in S.PUBLISHED:
    if m not in net_nums and "mod_" + m in cx:
        e_ = np.abs(cx["mod_" + m][iu]) > EDGE_R
        net_nums[m] = {
            "true_edges_kept": int((e_ & truth_edge).sum()), "spurious_edges": int((e_ & ~truth_edge).sum()),
            "true_edges_total": int(truth_edge.sum()), "shown": False,
        }
nums["coexpr_network"] = {"edge_threshold_abs_r": EDGE_R, "methods": net_nums}

# d (right): 8-dataset co-expression Precision–Recall curves (p = 0.10, native workflows)
ax_pr = ax_mm(71.0, ROW2_Y, 40.5, ROW2_H)
r_grid = np.asarray(co_pr_json["recall_grid"], dtype=float)
sim_pr = co_pr_json["sim_8libs"]
LIBS_8_ORDER = [
    "pbmc_1k_v3", "human_gbm_3pv3_wta", "pbmc_10k_protein_v3", "pbmc8k",
    "mouse_neurons_10k_nextgem", "a375_crispr_rab1a_v31", "mouse_neurons_10k_gemx", "pbmc60k_hashing_gemx",
]
co8_p10 = co8_df[np.isclose(co8_df["p"], 0.10)].copy()
co8_p10_clean = co8_p10[~((co8_p10["method"] == "scFoundation") & co8_p10["library"].str.startswith("mouse_"))].copy()
auprc_8_mean = co8_p10_clean.groupby("method")["coexpr_auprc"].mean().to_dict()

BG_NATIVE = ["ALRA", "DeepImpute", "RECODE", "AutoClass", "Sanity", "scPRINT", "DCA", "scFoundation"]
FG_NATIVE = [
    ("scVI", "scVI", S.method_color("scVI"), "-", 1.00, 4),
    ("MAGIC", "MAGIC", S.method_color("MAGIC"), "-", 1.00, 5),
    ("SAVER", "SAVER", S.method_color("SAVER"), ":", 1.05, 5),
    ("scImpute", "scImpute", S.method_color("scImpute"), "-", 1.05, 6),
    ("Raw_Y", "Raw counts", S.C_RAW, "--", 1.20, 7),
    ("RAPID", "RAPID", S.C_SELF, "-", 1.65, 9),
]
for m_bg in BG_NATIVE:
    libs_use = [
        lb for lb in LIBS_8_ORDER
        if (m_bg in sim_pr.get(f"{lb}|0.10", {})) and not (m_bg == "scFoundation" and lb.startswith("mouse_"))
    ]
    if libs_use:
        c_bg = np.mean([sim_pr[f"{lb}|0.10"][m_bg] for lb in libs_use], axis=0)
        ax_pr.plot(r_grid, c_bg, color=S.C_BG_LINE, lw=0.62, alpha=0.90, zorder=2)

pr_leg_handles = [plt.Line2D([0], [0], color=S.C_BG_LINE, lw=0.80, label="Other baselines")]
for m_key, m_disp, col_p, ls_p, lw_p, z_p in FG_NATIVE:
    libs_use = [
        lb for lb in LIBS_8_ORDER
        if (m_key in sim_pr.get(f"{lb}|0.10", {})) and not (m_key == "scFoundation" and lb.startswith("mouse_"))
    ]
    arrs = np.asarray([sim_pr[f"{lb}|0.10"][m_key] for lb in libs_use], dtype=float)
    mn_c = arrs.mean(axis=0)
    if m_key == "RAPID":
        se_c = arrs.std(axis=0, ddof=1) / np.sqrt(len(arrs))
        ax_pr.fill_between(r_grid, np.clip(mn_c - se_c, 0, 1), np.clip(mn_c + se_c, 0, 1),
                           color=S.C_RAPID_FILL, alpha=0.95, lw=0, zorder=8)
    ln_p, = ax_pr.plot(r_grid, mn_c, color=col_p, ls=ls_p, lw=lw_p, zorder=z_p, label=m_disp)
    pr_leg_handles.append(ln_p)

ax_pr.set_xlim(0.0, 1.0)
ax_pr.set_ylim(0.0, 1.03)
ax_pr.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax_pr.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=S.FS_TICK)
ax_pr.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax_pr.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=S.FS_TICK)
ax_pr.set_xlabel("Recall", fontsize=S.FS_AXIS)
ax_pr.set_ylabel("Precision", fontsize=S.FS_AXIS)
leg_pr = ax_pr.legend(handles=pr_leg_handles[::-1], loc="upper right", bbox_to_anchor=(1.02, 1.02),
                      fontsize=S.FS_LEGEND, handlelength=0.85, handletextpad=0.24, labelspacing=0.14, borderpad=0.10,
                      frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)
leg_pr.set_zorder(11)

p10_te_xb = p10_co[(p10_co["reference"] == "Standalone_XB") & (p10_co["eval_scope"] == "heldout_test_20pct")]
nums["coexpr_auprc_8libs_p010"] = {k: round(float(v), 4) for k, v in auprc_8_mean.items()}
nums["coexpr_auprc_12reseq_XB_test"] = p10_te_xb.groupby("method")["coexpr_auprc"].mean().round(4).to_dict()

# ---------- e: 5,000 uncorrelated gene pairs correlation ridgelines (9 core representative workflows) ----------
ax_e = ax_mm(130.5, ROW2_Y, 46.5, ROW2_H)
ctr = np.linspace(-1, 1, 400)


def _frac_null(m):
    v_ = cx["null_" + m]
    v_ = v_[np.isfinite(v_)]
    return float((np.abs(v_) > 0.2).mean())


PUB_NAT = [m for m in S.PUBLISHED if not m.endswith("-MI")]
D_ORDER = ["Truth_X0", "Raw_Y", "RAPID-Self"] + sorted([m for m in PUB_NAT if "null_" + m in cx], key=_frac_null)
D_LAB = {"Truth_X0": "Full depth", "Raw_Y": "Raw", "RAPID-Self": "RAPID"}

# Record all 15 workflows identically in JSON ledger while plotting the 9 core representative workflows
null_nums = {}
for m in D_ORDER:
    v = cx["null_" + m]
    v = v[np.isfinite(v)]
    null_nums[m] = {"sd": float(v.std()), "frac_abs_gt_0.2": float((np.abs(v) > 0.2).mean())}

CORE_E_SET = {"Truth_X0", "Raw_Y", "RAPID-Self", "scImpute", "scFoundation", "SAVER", "Sanity", "scVI", "MAGIC"}
PLOT_E_ORDER = [m for m in D_ORDER if m in CORE_E_SET]

for i, m in enumerate(PLOT_E_ORDER):
    v = cx["null_" + m]
    v = v[np.isfinite(v)]
    h_ = gaussian_kde(v, bw_method=0.2)(ctr)
    base = -i * 1.0
    yy = base + h_ / h_.max() * 0.84
    col = S.method_color(m) if m != "Raw_Y" else S.C_RAW
    ax_e.fill_between(ctr, base, yy, color=col, alpha=0.30, lw=0, zorder=40 - 2 * i)
    ax_e.plot(ctr, yy, color=col, lw=1.05 if S.is_rapid(m) else 0.75, zorder=41 - 2 * i)

ax_e.axvline(-0.2, color=S.C_REF, lw=0.55, ls=(0, (2.5, 1.8)), zorder=1)
ax_e.axvline(0.2, color=S.C_REF, lw=0.55, ls=(0, (2.5, 1.8)), zorder=1)
ax_e.set_yticks([-i * 1.0 + 0.22 for i in range(len(PLOT_E_ORDER))])
ax_e.set_yticklabels([D_LAB.get(m, m) for m in PLOT_E_ORDER], fontsize=S.FS_TICK)
for tl, m in zip(ax_e.get_yticklabels(), PLOT_E_ORDER):
    tl.set_color(S.C_LABEL)
    if S.is_rapid(m):
        tl.set_fontweight("bold")
ax_e.tick_params(axis="y", length=0, pad=2.5)
ax_e.tick_params(axis="x", labelsize=S.FS_TICK)
ax_e.spines["left"].set_visible(False)
ax_e.set_xlim(-1.0, 1.0)
ax_e.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax_e.set_xticklabels(["−1.0", "−0.5", "0", "0.5", "1.0"], fontsize=S.FS_TICK)
ax_e.set_ylim(-len(PLOT_E_ORDER) + 0.82, 1.12)
ax_e.set_xlabel("Unrelated gene-pair correlation, r", fontsize=S.FS_AXIS)
fig.text(115.2 / 180.0, ROW2_LBL_Y, "e", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
nums["null_pairs"] = null_nums
nums["coexpr_example"] = {
    "library": "pbmc8k", "p": 0.1, "cell_type": str(cx["type"]), "n_cells": int(cx["n_cells"]),
    "rapid_pool": "Self-MLP+selfcalib, 10 posterior draws",
}

e_sub = e1_co[~e1_co.method.isin(ORACLE | {"RAPID-Self(单份)", "Sanity-MI (Rubin-MI)", "SAVER (cor.genes)"})]
co_nums = {}
for pp in (0.25, 0.10):
    mm, _ = D.lib_mean(e_sub[e_sub.p == pp], ["method"], "mae")
    ss, _ = D.lib_mean(e_sub[e_sub.p == pp], ["method"], "slope")
    rr, _ = D.lib_mean(e_sub[e_sub.p == pp], ["method"], "recovered")
    co_nums[str(pp)] = {m: {"mae": float(mm[m]), "slope": float(ss[m]), "recovered": float(rr[m])} for m in mm.index}
nums["coexpr"] = co_nums


# ==============================================================================
# Row 3 (f, g):
#   f: Mouse cortical neurogenesis UMAP quartet (left) + 16-gene pseudotime cascade heatmap (right)
#   g: 0.2% (10–11 cells) rare cell state preservation
# ==============================================================================
ROW3_Y = 114.5
ROW3_LBL_Y = 1.0 - 109.8 / H

# ---------- f (left): Mouse cortical neurogenesis trajectory UMAPs (2×2 quartet) ----------
UMAP_SPECS = [
    ("X0", "Truth_X0", "Full depth", False),
    ("Raw_Y", "Raw_Y", "10% raw", False),
    ("RAPID-Self", "RAPID-Self", "RAPID", True),
    ("MAGIC", "MAGIC", "MAGIC", False),
]
neuro_showcase_nums = {"library": "mouse_neurons_10k_gemx", "p": 0.10, "n_cells": int(len(cells_pt)), "methods": {}}

t_truth_oriented = 1.0 - cells_pt["Truth_X0"].to_numpy()

for idx_u, (u_key, dpt_col, u_title, _) in enumerate(UMAP_SPECS):
    ru, cu = divmod(idx_u, 2)
    ax_u = ax_mm(6.5 + cu * 24.0, ROW3_Y + ru * 27.2, 21.8, 21.8)
    ux = cells_pt[f"u1_{u_key}"].to_numpy()
    uy = cells_pt[f"u2_{u_key}"].to_numpy()
    # Orient pseudotime 0 (radial glia progenitor) -> 1 (mature neuron); Spearman rho is sign-invariant
    udpt = 1.0 - cells_pt[dpt_col].to_numpy()

    ax_u.scatter(ux, uy, c=udpt, cmap=S.CMAP_PSEUDOTIME, vmin=0.0, vmax=1.0,
                 s=1.85, alpha=0.88, lw=0, rasterized=True, zorder=2)
    ax_u.set_xlim(-6.7, 17.2)
    ax_u.set_ylim(-4.8, 18.5)
    ax_u.set_xticks([])
    ax_u.set_yticks([])
    for sp_obj in ax_u.spines.values():
        sp_obj.set_visible(True)
        sp_obj.set_color("#B8C2CC")
        sp_obj.set_linewidth(0.45)

    ax_u.set_title(
        u_title,
        fontsize=S.FS_TITLE,
        pad=2.0,
        color=S.C_LABEL,
        fontweight="normal",
    )

    if dpt_col == "Truth_X0":
        rho_val = 1.0
    else:
        rho_val = float(spearmanr(t_truth_oriented, udpt)[0])

    neuro_showcase_nums["methods"][dpt_col] = {
        "dpt_spearman_rho_vs_full_depth": round(rho_val, 4),
        "dpt_median": round(float(np.median(udpt)), 4),
    }
    if idx_u == 0:
        fig.text(X_LEFT_LBL, ROW3_LBL_Y, "f", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
    if idx_u == 2:
        ax_u.annotate("", xy=(0.0, 13.0), xytext=(-5.6, 13.0),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=S.C_LABEL, lw=0.50))
        ax_u.annotate("", xy=(-5.6, 17.7), xytext=(-5.6, 13.0),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=S.C_LABEL, lw=0.50))
        ax_u.text(-2.8, 12.2, "UMAP1", fontsize=S.FS_TICK, ha="center", va="top", color=S.C_LABEL)
        ax_u.text(-4.8, 15.6, "UMAP2", fontsize=S.FS_TICK, ha="left", va="center", color=S.C_LABEL)

cax_u = ax_mm(11.5, 168.8, 35.8, 1.55)
cb_u = fig.colorbar(plt.cm.ScalarMappable(cmap=S.CMAP_PSEUDOTIME, norm=plt.Normalize(0.0, 1.0)),
                    cax=cax_u, orientation="horizontal", ticks=[0.0, 0.5, 1.0])
cb_u.ax.set_xticklabels(["0 (progenitor)", "0.5", "1 (neuron)"], fontsize=S.FS_TICK)
cb_u.outline.set_linewidth(0.35)
cb_u.outline.set_edgecolor("#737D87")
cb_u.ax.tick_params(length=1.4, width=0.40, pad=1.2, labelsize=S.FS_TICK)
cb_u.set_label("Normalized diffusion pseudotime", fontsize=S.FS_TICK, labelpad=1.4, color=S.C_LABEL)

# ---------- f (right): Cortical neurogenesis pseudotime transcriptional-cascade heatmap ----------
cas_genes = [str(g) for g in neuro_cas_npz["genes"]]
cas_stages = [str(s) for s in neuro_cas_npz["stages"]]
n_cas_genes = len(cas_genes)
pt_grid_cas = np.asarray(neuro_cas_npz["pt_grid"], dtype=float)
n_pt_grid = len(pt_grid_cas)

# Empirical 10%-read cellular UMI scale ratios on mouse_neurons_10k_gemx (from e3 benchmark)
_e3_gemx = e3[(e3["library"] == "mouse_neurons_10k_gemx") & (e3["p"] == 0.10)].set_index("method")
_raw_mol_scale = float(_e3_gemx.loc["MAGIC", "mol_ratio_overall"])   # 0.2015 (empirical low-depth UMI retention)
_rap_mol_scale = float(_e3_gemx.loc["RAPID", "mol_ratio_overall"])   # 0.9885 (recovered full-depth UMI scale)
BW_CAS = 0.032


def _build_oriented_cascade(m_key: str):
    """Orient DPT from radial-glia progenitors (0) to mature neurons (1) via canonical marker contrast,
    and evaluate local pseudotime trend on physical captured-molecule scale."""
    sc_arr = np.asarray(neuro_cas_npz[f"{m_key}__sc_ord"], dtype=float)
    t_arr = np.asarray(neuro_cas_npz[f"{m_key}__t_ord"], dtype=float)
    pn_contrast = sc_arr[:5].mean(axis=0) - sc_arr[12:].mean(axis=0)
    flipped = bool(np.corrcoef(t_arr, pn_contrast)[0, 1] > 0)
    if flipped:
        t_arr = 1.0 - t_arr
    t_arr = (t_arr - t_arr.min()) / max(float(t_arr.max() - t_arr.min()), 1e-8)

    cp_arr = np.expm1(sc_arr)
    if m_key == "Raw_Y":
        cp_arr = cp_arr * _raw_mol_scale
    elif m_key.startswith("RAPID"):
        cp_arr = cp_arr * _rap_mol_scale
    mol_arr = np.log1p(cp_arr)

    diff_pt = pt_grid_cas[:, None] - t_arr[None, :]
    w_pt = np.exp(-0.5 * (diff_pt / BW_CAS) ** 2)
    w_pt /= np.maximum(w_pt.sum(axis=1, keepdims=True), 1e-12)
    return mol_arr @ w_pt.T, t_arr, flipped


ref_trend, ref_t_dorsal, _ = _build_oriented_cascade("Truth_X0")
gene_hi = np.maximum(ref_trend.max(axis=1, keepdims=True), 0.35)

CASCADE_COLS = [
    ("Truth_X0", "Full depth", False),
    ("Raw_Y", "10% raw", False),
    ("RAPID_draw", "RAPID", True),
    ("MAGIC", "MAGIC", False),
]

X0_CAS = 68.2
W_CAS_COL = 12.2
GAP_CAS = 1.30
Y_CAS_STRIP = ROW3_Y
H_CAS_STRIP = 1.30
Y_CAS_HM = ROW3_Y + 1.90
H_CAS_HM = 47.1  # bottom = 163.5, matching lower UMAP bottom (114.5 + 27.2 + 21.8 = 163.5)

# Left stage color bar harmonized with S.CMAP_PSEUDOTIME (RG -> IPC -> NB -> Neuron)
STAGE_META = [
    ("RG", 0, 4, "#2C3E55"),
    ("IPC", 4, 9, "#3A7D7C"),
    ("NB", 9, 12, "#8AB17D"),
    ("Neuron", 12, 16, "#D16B38"),
]
ax_stg = ax_mm(X0_CAS - 1.25, Y_CAS_HM, 0.85, H_CAS_HM)
ax_stg.set_xlim(0, 1)
ax_stg.set_ylim(n_cas_genes, 0)
ax_stg.axis("off")
for stg_lbl, r0, r1, stg_col in STAGE_META:
    ax_stg.add_patch(Rectangle((0.0, r0 + 0.06), 1.0, (r1 - r0) - 0.12,
                               facecolor=stg_col, edgecolor="none", clip_on=False))

pt_grad = np.linspace(0.0, 1.0, n_pt_grid)[None, :]
cascade_summary_nums = {}

for ci, (m_npz, m_hdr, _) in enumerate(CASCADE_COLS):
    xc = X0_CAS + ci * (W_CAS_COL + GAP_CAS)

    # Top editorial pseudotime bar + method header
    ax_ptb = ax_mm(xc, Y_CAS_STRIP, W_CAS_COL, H_CAS_STRIP)
    ax_ptb.imshow(pt_grad, aspect="auto", cmap=S.CMAP_PSEUDOTIME, vmin=0.0, vmax=1.0, interpolation="bicubic")
    ax_ptb.set_xticks([])
    ax_ptb.set_yticks([])
    for sp_p in ax_ptb.spines.values():
        sp_p.set_visible(True)
        sp_p.set_linewidth(0.35)
        sp_p.set_edgecolor("#B8C2CC")
    ax_ptb.text(0.5, 1.38, m_hdr, transform=ax_ptb.transAxes, ha="center", va="bottom",
                fontsize=S.FS_TITLE,
                color=S.C_LABEL,
                fontweight="normal")

    # Main 16-gene continuous-pseudotime transcriptional cascade heatmap
    ax_ch = ax_mm(xc, Y_CAS_HM, W_CAS_COL, H_CAS_HM)
    raw_tr, _, was_flipped = _build_oriented_cascade(m_npz)
    mat_disp = np.clip(raw_tr / gene_hi, 0.0, 1.0)
    ax_ch.imshow(mat_disp, aspect="auto", cmap=S.CMAP_EXPR, vmin=0.0, vmax=1.0,
                 interpolation="bicubic", rasterized=True)
    for boundary_y in (3.5, 8.5, 11.5):
        ax_ch.axhline(boundary_y, color="white", lw=0.55, alpha=0.92, zorder=3)
    for sp_h in ax_ch.spines.values():
        sp_h.set_visible(True)
        sp_h.set_linewidth(0.45)
        sp_h.set_edgecolor("#B8C2CC")
    ax_ch.set_xticks([])
    if ci == 0:
        ax_ch.set_yticks(np.arange(n_cas_genes))
        ax_ch.set_yticklabels(cas_genes, fontsize=S.FS_TICK, fontstyle="italic", color=S.C_LABEL)
        ax_ch.tick_params(axis="y", length=0, pad=5.4)
    else:
        ax_ch.set_yticks([])

    per_g_r = {cas_genes[gi]: round(float(np.corrcoef(ref_trend[gi], raw_tr[gi])[0, 1]), 4) for gi in range(n_cas_genes)}
    r_vals = list(per_g_r.values())
    rel_rmse = float(np.mean([np.sqrt(np.mean(((raw_tr[gi] - ref_trend[gi]) / gene_hi[gi, 0]) ** 2)) for gi in range(n_cas_genes)]))
    sub_m = neuro_cas_df[neuro_cas_df["method"] == m_npz]
    cascade_summary_nums[m_npz] = {
        "display_label": m_hdr,
        "polarity_calibrated_flipped": was_flipped,
        "global_1820_dpt_spearman_rho": round(float(sub_m["global_1820_dpt_spearman_rho"].iloc[0]), 4),
        "cascade_trend_pearson_r_mean": round(float(np.mean(r_vals)), 4),
        "cascade_trend_pearson_r_median": round(float(np.median(r_vals)), 4),
        "cascade_rel_rmse": round(rel_rmse, 4),
        "per_gene_cascade_r": per_g_r,
    }

for extra_m in ("RAPID_mean", "SAVER", "scVI"):
    if f"{extra_m}__sc_ord" in neuro_cas_npz:
        ex_tr, _, ex_fl = _build_oriented_cascade(extra_m)
        ex_rs = [float(np.corrcoef(ref_trend[gi], ex_tr[gi])[0, 1]) for gi in range(n_cas_genes)]
        ex_rmse = float(np.mean([np.sqrt(np.mean(((ex_tr[gi] - ref_trend[gi]) / gene_hi[gi, 0]) ** 2)) for gi in range(n_cas_genes)]))
        sub_e = neuro_cas_df[neuro_cas_df["method"] == extra_m]
        cascade_summary_nums[extra_m] = {
            "polarity_calibrated_flipped": ex_fl,
            "global_1820_dpt_spearman_rho": round(float(sub_e["global_1820_dpt_spearman_rho"].iloc[0]), 4) if len(sub_e) else None,
            "cascade_trend_pearson_r_mean": round(float(np.mean(ex_rs)), 4),
            "cascade_trend_pearson_r_median": round(float(np.median(ex_rs)), 4),
            "cascade_rel_rmse": round(ex_rmse, 4),
        }

cax_cas = ax_mm(78.8, 168.8, 31.5, 1.55)
cb_cas = fig.colorbar(plt.cm.ScalarMappable(cmap=S.CMAP_EXPR, norm=plt.Normalize(0.0, 1.0)),
                      cax=cax_cas, orientation="horizontal", ticks=[0.0, 0.5, 1.0])
cb_cas.ax.set_xticklabels(["0", "0.5", "1"], fontsize=S.FS_TICK)
cb_cas.outline.set_linewidth(0.35)
cb_cas.outline.set_edgecolor("#737D87")
cb_cas.ax.tick_params(length=1.4, width=0.40, pad=1.2, labelsize=S.FS_TICK)
cb_cas.set_label("Relative expression", fontsize=S.FS_TICK, labelpad=1.4, color=S.C_LABEL)

neuro_showcase_nums["dorsal_cascade_16genes"] = {
    "n_dorsal_cells": int(neuro_cas_npz["n_dorsal_cells"]),
    "genes": cas_genes,
    "stages": cas_stages,
    "methods": cascade_summary_nums,
}
nums["neurogenesis_umap_showcase"] = neuro_showcase_nums

# Preserve full pseudotime & dotplot JSON entries for ledger completeness
PT_NAME = {"SAVER": "SAVER-official-estimate", "scVI": "scVI-R0", "scPRINT": "scPRINT-native"}
_pt_g = pt[(pt.library == "mouse_neurons_10k_gemx") & (pt.p == 0.10)].set_index("method").spearman_rho_to_x0
_pt_pub = sorted([m for m in PUB_NAT if PT_NAME.get(m, m) in _pt_g.index], key=lambda m: -_pt_g[PT_NAME.get(m, m)])
PT_METH = [("Self-MLP+selfcalib", "RAPID"), ("Raw_Y", "Raw counts")] + [(PT_NAME.get(m, m), short(m)) for m in _pt_pub]
pt_nums = {}
for lib in ("mouse_neurons_10k_gemx", "mouse_neurons_10k_nextgem"):
    for m, disp_m in PT_METH + [("SAVER-official-sample", "SAVER (MI)"), ("Sanity-MI", "Sanity (MI)")]:
        sub = pt[(pt.library == lib) & (pt.method == m)].set_index("p")
        if len(sub):
            pt_nums[f"{lib}|{m}"] = {str(pp): float(v) for pp, v in zip(sub.index, sub.spearman_rho_to_x0)}
            pt_nums[f"{lib}|{disp_m}"] = {str(pp): float(v) for pp, v in zip(sub.index, sub.spearman_rho_to_x0)}
nums["pseudotime"] = pt_nums

DP_METH = [("Truth_X0", "Full depth"), ("Raw_Y", "Raw counts"), ("RAPID-Self", "RAPID"),
           ("SAVER", "SAVER"), ("MAGIC", "MAGIC"), ("DCA", "DCA")]
tr_dp = dp[dp.method == "Truth_X0"].set_index(["type", "gene"])
nums["dotplot_default"] = {
    m: {
        "median_pct_gt0_where_truth_lt5pct": float(dp[dp.method == m].set_index(["type", "gene"]).reindex(tr_dp.index).pct[tr_dp.pct_pos < 0.05].median()),
        "mae_pct_gt0": float((dp[dp.method == m].set_index(["type", "gene"]).reindex(tr_dp.index).pct - tr_dp.pct).abs().mean()),
    }
    for m, _ in DP_METH
}
I_METH = ["RAPID-Self", "Raw_Y"] + [m for m in S.PUBLISHED if (dp.method == m).any()]
dp_nums = {}
for m in I_METH:
    x_ = dp[dp.method == m].set_index(["type", "gene"]).reindex(tr_dp.index)
    dp_nums[m] = {
        "mae_pct_pos": float((x_.pct_pos - tr_dp.pct_pos).abs().mean()),
        "mae_mean": float((x_["mean"] - tr_dp["mean"]).abs().mean()),
        "mae_pct_gt0": float((x_.pct - tr_dp.pct).abs().mean()),
    }
_err = {m: (dp[dp.method == m].set_index(["type", "gene"]).pct_pos.reindex(tr_dp.index) - tr_dp.pct_pos).abs() for m in I_METH}
nums["dotplot_tests"] = {m: float(wilcoxon(_err["RAPID-Self"], _err[m]).pvalue) for m in I_METH if m != "RAPID-Self"}
nums["dotplot"] = {
    "library": "pbmc8k", "p": 0.1, "threshold": ">=0.5", "rapid_pool": "Self-MLP+selfcalib, one posterior draw",
    "methods": dp_nums,
}

# ---------- g: 0.2% (10–11 cells) rare cell state preservation (top 10-cell strip + bottom 4-lineage scatter) ----------
dil["tier"] = dil["dilution_label"].map(lambda x: "Native" if str(x).startswith("Native") else str(x))
RARE_STYLE = [
    ("RAPID", "RAPID", S.C_SELF, False),
    ("Raw (p=0.10)", "Low-depth raw", S.C_RAW, False),
    ("scVI", "scVI", S.method_color("scVI"), False),
    ("SAVER", "SAVER", S.method_color("SAVER"), False),
    ("RECODE", "RECODE", S.method_color("RECODE"), False),
    ("ALRA", "ALRA", S.method_color("ALRA"), False),
    ("MAGIC", "MAGIC", S.method_color("MAGIC"), False),
    ("DCA", "DCA", S.method_color("DCA"), False),
    ("scFoundation (f=1/p)", "scFoundation", S.method_color("scFoundation"), False),
    ("scFoundation (t4)", "scFoundation (10k)", S.method_color("scFoundation (t4)"), True),
]

fig.text(124.8 / 180.0, ROW3_LBL_Y, "g", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

n_bg_o = int(rare_strip_npz["Oligodendrocyte__n_bg"])
n_rr_o = int(rare_strip_npz["Oligodendrocyte__n_rare"])  # 10 rare oligodendrocytes
RARE_MK_IDX = [0, 1, 2, 3]  # All 4 canonical myelin markers: MBP, PLP1, MOG, CLDN11
ABUND_MK_IDX = [4, 5, 6]    # Abundant GBM background markers: EGFR, GFAP, PTPRZ1

tr_oligo_arr = np.asarray(rare_strip_npz["Oligodendrocyte__Truth_X0"], dtype=float)[n_bg_o:]
tr_myelin_10 = np.expm1(tr_oligo_arr[:, RARE_MK_IDX].mean(axis=1))
ord_oligo = np.argsort(-tr_myelin_10)
ref_myelin_hi = float(tr_myelin_10[ord_oligo][0])
LEAK_HI_CP10K = 35.0

STRIP_ROWS = [
    ("Truth_X0", "Full depth"),
    ("Raw_Y", "10% raw"),
    ("RAPID_mean", "RAPID"),
    ("scVI", "scVI"),
    ("DCA", "DCA"),
    ("scFoundation", "scFoundation"),
]
strip_left_cp, strip_right_cp = [], []
strip_norm_rows = []
for sk, _ in STRIP_ROWS:
    arr_o = np.asarray(rare_strip_npz[f"Oligodendrocyte__{sk}"], dtype=float)[n_bg_o:][ord_oligo]
    my_cp = np.expm1(arr_o[:, RARE_MK_IDX].mean(axis=1))
    lk_cp = np.expm1(arr_o[:, ABUND_MK_IDX]).mean(axis=1)
    strip_left_cp.append(my_cp)
    strip_right_cp.append(lk_cp)
    strip_norm_rows.append(np.concatenate([
        np.clip(my_cp / max(ref_myelin_hi, 1e-6), 0.0, 1.0),
        np.clip(lk_cp / LEAK_HI_CP10K, 0.0, 1.0),
    ]))
strip_norm = np.vstack(strip_norm_rows)

ax_gs = ax_mm(139.5, ROW3_Y - 1.0, 37.5, 14.5)
ax_gs.imshow(strip_norm, aspect="auto", cmap=S.CMAP_EXPR, vmin=0.0, vmax=1.0,
             interpolation="nearest", rasterized=True)
ax_gs.axvline(n_rr_o - 0.5, color=S.C_TRUTH, lw=0.75, zorder=4)
for r_div in np.arange(0.5, len(STRIP_ROWS) - 0.5, 1.0):
    ax_gs.axhline(r_div, color="white", lw=0.45, zorder=3)
for sp_s in ax_gs.spines.values():
    sp_s.set_visible(True)
    sp_s.set_linewidth(0.45)
    sp_s.set_edgecolor("#B8C2CC")
ax_gs.set_xticks([])
ax_gs.set_yticks(np.arange(len(STRIP_ROWS)))
ax_gs.set_yticklabels([sl for _, sl in STRIP_ROWS], fontsize=S.FS_TICK, color=S.C_LABEL)
for tl_s, (sk, _) in zip(ax_gs.get_yticklabels(), STRIP_ROWS):
    tl_s.set_color(S.C_LABEL)
    if sk.startswith("RAPID"):
        tl_s.set_fontweight("bold")
ax_gs.tick_params(axis="y", length=0, pad=2.0)
ax_gs.text(n_rr_o / 2.0 - 0.65, -0.82, "Myelin markers", ha="center", va="bottom",
           fontsize=S.FS_TICK, fontweight="normal", color=S.C_LABEL)
ax_gs.text(n_rr_o + n_rr_o / 2.0 - 0.35, -0.82, "Leaked tumor genes",
           ha="center", va="bottom", fontsize=S.FS_TICK, fontweight="normal", color=S.C_LABEL)
ax_gs.set_xlabel("10 diluted oligodendrocytes (0.2%)", fontsize=S.FS_TICK, labelpad=2.2, color=S.C_LABEL)

# Bottom of g: 4-lineage 0.2% rare-state recall vs background leakage scatter
ax_g = ax_mm(139.5, 135.2, 37.5, 33.8)
sub_02 = dil[dil["tier"] == "0.2%"].groupby("method")[
    ["excess_abundant_leakage_cp10k", "rare_up_de_recall_fdr05", "marker_lfc_retention_ratio"]
].mean()
S.ref_line(ax_g, x=0.0, color=S.C_REF, lw=0.60)
RARE_POS = {
    "RAPID": (5.4, 0.440, "left", "center"),
    "Raw (p=0.10)": (-1.6, 0.336, "right", "top"),
    "scVI": (9.6, 0.228, "left", "bottom"),
    "SAVER": (5.6, 0.148, "right", "top"),
    "RECODE": (19.0, 0.198, "center", "bottom"),
    "ALRA": (-16.8, 0.172, "left", "bottom"),
    "MAGIC": (11.5, 0.104, "left", "bottom"),
    "DCA": (18.2, 0.016, "right", "top"),
    "scFoundation (t4)": (-18.2, 0.052, "left", "bottom"),
    "scFoundation (f=1/p)": (-18.0, -0.024, "left", "top"),
}
rare_02_nums = {}
for m_k, m_lbl, col_m, is_hollow in RARE_STYLE:
    if m_k not in sub_02.index:
        continue
    lx = float(sub_02.loc[m_k, "excess_abundant_leakage_cp10k"])
    ry = float(sub_02.loc[m_k, "rare_up_de_recall_fdr05"])
    is_rap = (m_k == "RAPID")
    ax_g.scatter([lx], [ry],
                 s=34 if is_rap else (25 if is_hollow else 16),
                 marker="o",
                 facecolor="white" if is_hollow else col_m,
                 edgecolor=col_m if is_hollow else (S.stroke_color(col_m, 0.45) if is_rap else "white"),
                 lw=0.95 if is_hollow else (0.60 if is_rap else 0.40),
                 zorder=6 if is_rap else (3.5 if is_hollow else 4))
    rare_02_nums[m_k] = {
        "excess_leakage_cp10k": round(lx, 3),
        "rare_de_recall_fdr05": round(ry, 4),
        "lfc_retention": round(float(sub_02.loc[m_k, "marker_lfc_retention_ratio"]), 4),
    }
    if m_k in RARE_POS:
        tx_r, ty_r, ha_r, va_r = RARE_POS[m_k]
        ax_g.annotate(
            m_lbl, xy=(lx, ry), xytext=(tx_r, ty_r),
            fontsize=S.FS_ANNOT,
            color=S.C_LABEL,
            fontweight="bold" if is_rap else "normal",
            ha=ha_r, va=va_r,
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.36, shrinkA=0.5, shrinkB=1.8),
            zorder=7 if is_rap else 5,
        )
ax_g.set_xlim(-19.8, 26.8)
ax_g.set_ylim(-0.075, 0.50)
ax_g.set_xticks([-10, 0, 10, 20])
ax_g.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
ax_g.tick_params(axis="both", labelsize=S.FS_TICK)
ax_g.set_xlabel("Excess background (ΔCP10k)", fontsize=S.FS_AXIS)
ax_g.set_ylabel("Rare-lineage recall (5% FDR)", fontsize=S.FS_AXIS)
nums["rare_dilution_fig2j"] = {
    "at_0p2pct": rare_02_nums,
    "gbm_oligo_10cell_strip": {
        sk: {
            "rare_myelin_geomean_cp10k": round(float(strip_left_cp[idx_s].mean()), 3),
            "rare_myelin_r_vs_truth": round(float(np.corrcoef(strip_left_cp[0], strip_left_cp[idx_s])[0, 1]), 4),
            "tumor_leak_mean_cp10k": round(float(strip_right_cp[idx_s].mean()), 3),
        }
        for idx_s, (sk, _) in enumerate(STRIP_ROWS)
    },
}

S.save(fig, os.path.join(D.OUT, "Fig2"))
D.record("fig2", nums)
print("done Fig2")
