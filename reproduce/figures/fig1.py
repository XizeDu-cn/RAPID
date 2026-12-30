"""Fig. 1 (4-row 8-panel layout a–h):
a, Overview vector schematic of RAPID.
b, Empirical UMI retention ECDF across 8 10x libraries (10% and 25% reads) and 12 resequenced libraries.
c, Regulatory gene dropout at 10% reads in human PBMC 10k (transcription factors and ligand–receptors vs other HVGs).
d, Paired per-gene retention MAE (Linear depth scaling vs RAPID) across 8 10x datasets (10% reads) and 12 resequenced libraries.
e, Standalone reference-free estimates of library molecules detected from per-UMI read counts across 57 subsampled and resequenced runs.
f, Observed-anchored single-cell posterior for GNLY (observed y = 5 at 10% reads vs count-scaled baseline point estimates).
g, Empirical 95% credible-interval coverage across 60 observable strata at 10% subsampled reads (RAPID vs SAVER and scVI).
h, Relative count CRPS (scaled to 10%-read or shallow-run raw counts = 1.0) across RAPID, raw counts and 14 baseline
   workflows on 8 10x libraries at 10%, 25% and 50% subsampled reads and on 12 physically resequenced libraries.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import wilcoxon
import rapid_style as S
import rapid_data as D
from fig1_schematic import save_fig1_with_vector_overview

S.setup()

atlas = D.load("B_*/wave0_directions/dir3_blindspot_gene_atlas.csv")
emp_3d = D.load_p12("per_gene_empirical_3depths_8libs.csv")
abl = D.load("A_*/stageB_read_operator_ablation.csv")
abl["arm"] = abl.ablation_arm.str.split(" ").str[0].str.split("_").str[0]
p14_ex_all = D.load_p14_json("p14_fig1d_count_scale_examples.json")
ex = p14_ex_all["best_per_requested_marker_gene"]["GNLY"]
s60 = D.load_s60_unified(0.1)
e3 = D.load_p8("e3_e4_theory/p8_e3_mcv_noise2self_8lib.csv")
rg_sum = D.load_p10("tables/p10_rg_physical_summary.csv")
rg_pbmc10x = D.load_p10("rg_audit/PBMC2_10x_rg_physical_audit.csv")
paired_blind = D.load_p10("tables/paired_shallow_deep_blind_recovery.csv")

H = 205.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


# ---------- a: Vector overview schematic (y_top = 0.5..61.5 mm, composited losslessly) ----------

# ==============================================================================
# Shared data preparation for Rows 2 & 3
# ==============================================================================
with open(os.path.join(D.P12_DIR, "fig1c_gene_curves.json")) as _fc:
    c_curves = json.load(_fc)

a10_sub = atlas[np.isclose(atlas.p, 0.10)]
mae_8_u_ser = a10_sub.assign(err=np.abs(a10_sub.r_g_oracle - 0.10)).groupby("library")["err"].mean().reindex(D.LIBS)
mae_8_r_ser = a10_sub.assign(err=np.abs(a10_sub.r_g_oracle - a10_sub.r_g_sext)).groupby("library")["err"].mean().reindex(D.LIBS)
mae_8_u = float(mae_8_u_ser.mean())
mae_8_r = float(mae_8_r_ser.mean())
pv_8 = float(stats.wilcoxon(mae_8_u_ser - mae_8_r_ser).pvalue)

mae_12_u_arr = rg_sum["uniform_p_mae"].to_numpy()
mae_12_r_arr = rg_sum["rapid_sext_mae"].to_numpy()
mae_12_u = float(mae_12_u_arr.mean())
mae_12_r = float(mae_12_r_arr.mean())
pv_12 = float(stats.wilcoxon(mae_12_u_arr - mae_12_r_arr).pvalue)

sub_rg = rg_pbmc10x[rg_pbmc10x["umi_sum_AB"] >= 30].copy()
r_i = float(stats.pearsonr(sub_rg["r_g_rapid_sext"], sub_rg["r_g_empirical_AB"]).statistic)
mae_i = float(np.abs(sub_rg["r_g_rapid_sext"] - sub_rg["r_g_empirical_AB"]).mean())

C_RESEQ_PLUM = "#7A4D8B"
C_RESEQ_LIGHT = "#BBA2C7"

rg_stats = {
    str(p): {
        "emp_median": float(atlas.loc[atlas.p == p, "r_g_oracle"].median()),
        "emp_min": float(atlas.loc[atlas.p == p, "r_g_oracle"].min()),
        "emp_max": float(atlas.loc[atlas.p == p, "r_g_oracle"].max()),
        "sext_median": float(atlas.loc[atlas.p == p, "r_g_sext"].median()),
        "sext_min": float(atlas.loc[atlas.p == p, "r_g_sext"].min()),
        "sext_max": float(atlas.loc[atlas.p == p, "r_g_sext"].max()),
    }
    for p in (0.10, 0.25)
}

# Strict 3-column horizontal alignment grid (13.0 mm gutters; left spine 12.5 mm, right edge 177.0 mm)
X_COL1, W_COL1 = 12.5, 46.5
X_COL2, W_COL2 = 72.0, 46.0
X_COL3, W_COL3 = 131.0, 46.0
X_LBL1, X_LBL2, X_LBL3 = 2.6 / 180.0, 62.2 / 180.0, 121.5 / 180.0

# ==============================================================================
# Row 2 (b, c, d): Equal-height 3-panel row (y_top = 69.0 mm, h = 31.5 mm)
# ==============================================================================
ROW2_Y = 69.0
ROW2_H = 31.5
ROW2_LBL_Y = 1.0 - 67.6 / H

# ---------- b: Empirical UMI retention ECDFs ----------
ax_b = ax_mm(X_COL1, ROW2_Y, W_COL1, ROW2_H)
for lib_k in D.LIBS:
    v_lib = np.sort(atlas.loc[(atlas.p == 0.10) & (atlas.library == lib_k), "r_g_oracle"].to_numpy()) * 100.0
    ax_b.plot(v_lib, np.arange(1, len(v_lib) + 1) / len(v_lib), color="#7BA3C7", lw=0.48, alpha=0.36, zorder=1.8)
real_all = []
for smp_r in rg_sum["sample"].astype(str):
    df_r = D.load_p10(f"rg_audit/{smp_r}_rg_physical_audit.csv")
    vr = np.sort(df_r.loc[df_r["umi_sum_AB"] >= 30, "r_g_empirical_AB"].to_numpy()) * 100.0
    real_all.append(vr)
    ax_b.plot(vr, np.arange(1, len(vr) + 1) / len(vr), color=C_RESEQ_LIGHT, lw=0.48, alpha=0.38, zorder=2.1)
for p, col, rlbl in (
    (0.10, S.C_SELF, "8 10x (10% reads)"),
    (0.25, S.C_DICT, "8 10x (25% reads)"),
):
    v = np.sort(atlas.loc[atlas.p == p, "r_g_oracle"].to_numpy()) * 100.0
    ax_b.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.45 if p == 0.10 else 1.30,
              label=rlbl, zorder=3.6 if p == 0.10 else 3.2)
    S.ref_line(ax_b, x=p * 100.0, color=col, lw=0.55)
v_real = np.sort(np.concatenate(real_all))
ax_b.plot(v_real, np.arange(1, len(v_real) + 1) / len(v_real), color=C_RESEQ_PLUM, lw=1.45,
          label="12 resequenced", zorder=4.0)
ax_b.set_xlim(0, 100)
ax_b.set_ylim(0, 1)
ax_b.set_xticks([0, 25, 50, 75, 100])
ax_b.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=S.FS_TICK)
ax_b.tick_params(axis="y", labelsize=S.FS_TICK)
ax_b.set_xlabel("Empirical UMI retention (%)", fontsize=S.FS_AXIS)
ax_b.set_ylabel("Fraction of genes", fontsize=S.FS_AXIS)
ax_b.plot([], [], color="#8C959F", lw=0.60, alpha=0.75, label="Individual libraries")
ax_b.plot([], [], color=S.C_RAW, lw=0.58, ls=(0, (3, 2)), label="Linear (read %)")
leg_b = ax_b.legend(loc="lower right", bbox_to_anchor=(1.05, -0.01), handlelength=0.85, fontsize=S.FS_LEGEND,
                    handletextpad=0.25, labelspacing=0.14, frameon=True, facecolor="white",
                    edgecolor="none", framealpha=0.88, borderpad=0.10)
leg_b.set_zorder(6.0)
fig.text(X_LBL1, ROW2_LBL_Y, "b", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# ---------- c: Regulatory gene dropout at 10% reads (Human PBMC 10k) ----------
ax_c = ax_mm(X_COL2, ROW2_Y, W_COL2, ROW2_H)
pbmc_emp = emp_3d[(emp_3d["library"] == "pbmc_10k_protein_v3") & (emp_3d["full_depth_umis"] >= 30)].copy()
pbmc_atl = atlas[atlas["library"] == "pbmc_10k_protein_v3"][["gene", "is_TF", "is_LR"]].drop_duplicates("gene")
pbmc_reg = pbmc_emp.merge(pbmc_atl, on="gene", how="left")
pbmc_reg["is_TF"] = pbmc_reg["is_TF"].fillna(False).astype(bool)
pbmc_reg["is_LR"] = pbmc_reg["is_LR"].fillna(False).astype(bool)

C_TF = "#D16B38"
C_LR = "#7A4D8B"
C_BG_GENE = "#D8DEE4"

S.ref_line(ax_c, y=10.0, color=S.C_REF, lw=0.55, z=1.1)

m_bg_reg = ~(pbmc_reg["is_TF"] | pbmc_reg["is_LR"])
m_lr_reg = pbmc_reg["is_LR"] & ~pbmc_reg["is_TF"]
m_tf_reg = pbmc_reg["is_TF"]

ax_c.scatter(pbmc_reg.loc[m_bg_reg, "mean_reads_per_umi"], pbmc_reg.loc[m_bg_reg, "emp_p010"] * 100.0,
             s=3.5, color=C_BG_GENE, alpha=0.55, lw=0, zorder=1.8, rasterized=True, label="Other HVGs")
ax_c.scatter(pbmc_reg.loc[m_lr_reg, "mean_reads_per_umi"], pbmc_reg.loc[m_lr_reg, "emp_p010"] * 100.0,
             s=7.5, color=C_LR, alpha=0.84, edgecolor="white", lw=0.22, zorder=3.1, label="Ligand–receptor")
ax_c.scatter(pbmc_reg.loc[m_tf_reg, "mean_reads_per_umi"], pbmc_reg.loc[m_tf_reg, "emp_p010"] * 100.0,
             s=7.5, color=C_TF, alpha=0.86, edgecolor="white", lw=0.22, zorder=3.3, label="Transcription factor")

REG_ANNOT = [
    ("MIF", (1.27, 14.8), "left", "center"),
    ("KIR3DL1", (1.27, 27.5), "left", "bottom"),
    ("S100A8", (2.44, 7.6), "center", "top"),
    ("BCL6", (2.32, 35.8), "center", "bottom"),
    ("AHR", (3.55, 15.6), "left", "top"),
    ("LYZ", (4.85, 25.8), "left", "center"),
    ("GNLY", (5.55, 49.0), "center", "bottom"),
]
reg_idx = pbmc_reg.set_index("gene")
annot_stats = {}
for g_sym, (tx_c, ty_c), ha_c, va_c in REG_ANNOT:
    if g_sym not in reg_idx.index:
        continue
    r_g_row = reg_idx.loc[g_sym]
    gx = float(r_g_row["mean_reads_per_umi"])
    gy_frac = float(r_g_row["emp_p010"])
    gy = gy_frac * 100.0
    g_col = C_TF if bool(r_g_row["is_TF"]) else (C_LR if bool(r_g_row["is_LR"]) else "#525B66")
    ax_c.scatter([gx], [gy], s=15.0, facecolor=g_col, edgecolor=S.stroke_color(g_col, 0.50), lw=0.55, zorder=4.8)
    ax_c.annotate(
        g_sym, xy=(gx, gy), xytext=(tx_c, ty_c),
        fontsize=S.FS_ANNOT, fontstyle="italic", fontweight="normal", color=S.C_LABEL,
        ha=ha_c, va=va_c, zorder=5.5,
        arrowprops=dict(arrowstyle="-", color="#8C959F", lw=0.40, shrinkA=0.5, shrinkB=1.8),
    )
    annot_stats[g_sym] = {
        "mean_reads_per_umi": round(gx, 4),
        "emp_p010": round(gy_frac, 4),
        "full_depth_umis": int(r_g_row["full_depth_umis"]),
        "is_TF": bool(r_g_row["is_TF"]),
        "is_LR": bool(r_g_row["is_LR"]),
    }

ax_c.set_xscale("log")
ax_c.set_xlim(1.22, 8.2)
ax_c.set_xticks([1.5, 2, 3, 5, 7])
ax_c.set_xticklabels(["1.5", "2", "3", "5", "7"], fontsize=S.FS_TICK)
ax_c.minorticks_off()
ax_c.set_ylim(0.0, 62.0)
ax_c.set_yticks([0, 20, 40, 60])
ax_c.tick_params(axis="y", labelsize=S.FS_TICK)
ax_c.set_xlabel("Mean reads per UMI", fontsize=S.FS_AXIS)
ax_c.set_ylabel("UMI retention at 10% reads (%)", fontsize=S.FS_AXIS)

leg_c_handles = [
    plt.Line2D([0], [0], marker="o", ls="none", ms=3.4, mfc=C_TF, mec="white", mew=0.25, label="TF"),
    plt.Line2D([0], [0], marker="o", ls="none", ms=3.4, mfc=C_LR, mec="white", mew=0.25, label="Ligand–receptor"),
    plt.Line2D([0], [0], marker="o", ls="none", ms=2.8, mfc=C_BG_GENE, mec="none", alpha=0.9, label="Other HVGs"),
    plt.Line2D([0], [0], color=S.C_REF, lw=0.58, ls=(0, (3, 2)), label="Linear (10%)"),
]
leg_c = ax_c.legend(handles=leg_c_handles, loc="upper left", bbox_to_anchor=(0.00, 1.02),
                    fontsize=S.FS_LEGEND, handlelength=0.85, handletextpad=0.24, labelspacing=0.14, borderpad=0.10,
                    frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)
leg_c.set_zorder(6.0)
fig.text(X_LBL2, ROW2_LBL_Y, "c", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

blindspot_nums = {
    "library": "pbmc_10k_protein_v3",
    "n_genes_umis_ge_30": int(len(pbmc_reg)),
    "n_TF": int(pbmc_reg["is_TF"].sum()),
    "n_LR": int(pbmc_reg["is_LR"].sum()),
    "spearman_rpu_vs_emp_p010": round(float(stats.spearmanr(pbmc_reg["mean_reads_per_umi"], pbmc_reg["emp_p010"]).statistic), 4),
    "frac_below_0p25_overall": round(float((pbmc_reg["emp_p010"] < 0.25).mean()), 4),
    "frac_below_0p25_TF": round(float((pbmc_reg.loc[pbmc_reg["is_TF"], "emp_p010"] < 0.25).mean()), 4),
    "frac_below_0p25_LR": round(float((pbmc_reg.loc[pbmc_reg["is_LR"], "emp_p010"] < 0.25).mean()), 4),
    "median_emp_p010_TF": round(float(pbmc_reg.loc[pbmc_reg["is_TF"], "emp_p010"].median()), 4),
    "median_emp_p010_LR": round(float(pbmc_reg.loc[pbmc_reg["is_LR"], "emp_p010"].median()), 4),
    "annotated_genes": annot_stats,
}

# ---------- d: Paired per-gene MAE across 8 10x and 12 resequenced libraries ----------
ax_d = ax_mm(X_COL3, ROW2_Y, W_COL3, ROW2_H)
u8, r8 = mae_8_u_ser.to_numpy(), mae_8_r_ser.to_numpy()
u12, r12 = mae_12_u_arr, mae_12_r_arr
for y0_, y1_ in zip(u8, r8):
    ax_d.plot([0.0, 0.86], [y0_, y1_], color="#C5CCD3", lw=0.45, alpha=0.70, zorder=1.2)
for y0_, y1_ in zip(u12, r12):
    ax_d.plot([2.20, 3.06], [y0_, y1_], color="#C5CCD3", lw=0.45, alpha=0.70, zorder=1.2)

S.box(ax_d, 0.0, u8, S.C_RAW, width=0.54, seed=11)
S.box(ax_d, 0.86, r8, S.C_SELF, width=0.54, seed=12)
S.box(ax_d, 2.20, u12, S.C_RAW, width=0.54, seed=13)
S.box(ax_d, 3.06, r12, S.C_SELF, width=0.54, seed=14)

ax_d.set_xlim(-0.58, 3.64)
ax_d.set_ylim(0.0, 0.64)
S.sig_bracket(ax_d, 0.0, 0.86, 0.495, pv_8, h=0.022, fontsize=S.FS_ANNOT, lw=0.55)
S.sig_bracket(ax_d, 2.20, 3.06, 0.515, pv_12, h=0.022, fontsize=S.FS_ANNOT, lw=0.55)

ax_d.set_yticks([0.0, 0.2, 0.4, 0.6])
ax_d.tick_params(axis="y", labelsize=S.FS_TICK)
ax_d.set_xticks([0.43, 2.63])
ax_d.set_xticklabels(["8 10x\n(10% reads)", "12 reseq.\nlibraries"], fontsize=S.FS_TICK)
ax_d.set_ylabel("Per-gene retention MAE", fontsize=S.FS_AXIS)
leg_d_handles = [
    S.box_handle(S.C_RAW, "Linear (read %)"),
    S.box_handle(S.C_SELF, "RAPID"),
]
ax_d.legend(handles=leg_d_handles, loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=2,
            fontsize=S.FS_LEGEND, handlelength=0.85, handletextpad=0.25, columnspacing=0.65, frameon=False)
fig.text(X_LBL3, ROW2_LBL_Y, "d", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")


# ==============================================================================
# Row 3 (e, f, g): Equal-height 3-panel row (y_top = 114.5 mm, h = 31.5 mm)
# ==============================================================================
ROW3_Y = 114.5
ROW3_H = 31.5
ROW3_LBL_Y = 1.0 - 110.2 / H

# ---------- e: Standalone library molecule detection across 57 runs ----------
ax_e = ax_mm(X_COL1, ROW3_Y, W_COL1, ROW3_H)
phys_df_e = paired_blind[paired_blind["domain"] == "Physical_Resequencing_12Libs"].copy()
phys_st_e = phys_df_e[phys_df_e["run_stage"].isin(["Shallow_Run_A", "Deep_Run_B", "Deep_Run_C"])].copy()
tenx_df_e = paired_blind[paired_blind["domain"] == "10x_8Benchmarks_4Depths"].copy()

for _, grp in tenx_df_e.groupby("library", sort=False):
    grp_s = grp.sort_values("R_true_tube_GT")
    ax_e.plot(grp_s["R_true_tube_GT"] * 100.0, grp_s["RAPID_blind_pcap"] * 100.0,
              color=S.C_DEEP, lw=0.55, alpha=0.45, zorder=2.6)
    ax_e.scatter(grp_s["R_true_tube_GT"] * 100.0, grp_s["RAPID_blind_pcap"] * 100.0,
                 marker="o", s=12.0, color=S.C_DEEP, edgecolor="white", lw=0.30, alpha=0.90, zorder=3.2)
for _, grp in phys_st_e.groupby("library", sort=False):
    grp_s = grp.sort_values("R_true_tube_GT")
    ax_e.plot(grp_s["R_true_tube_GT"] * 100.0, grp_s["RAPID_blind_pcap"] * 100.0,
              color=S.C_SELF, lw=0.70, alpha=0.50, zorder=2.8)
    ax_e.scatter(grp_s["R_true_tube_GT"] * 100.0, grp_s["RAPID_blind_pcap"] * 100.0,
                 marker="D", s=12.5, color=S.C_SELF, edgecolor="white", lw=0.32, alpha=0.94, zorder=3.9)

ax_e.plot([0.0, 102.0], [0.0, 102.0], color=S.C_TRUTH, lw=0.60, ls=(0, (3, 2)), zorder=1.6)
ax_e.set_xlim(0.0, 103.0)
ax_e.set_ylim(0.0, 106.0)
ax_e.set_xticks([0, 25, 50, 75, 100])
ax_e.set_yticks([0, 50, 100])
ax_e.tick_params(labelsize=S.FS_TICK)
ax_e.set_xlabel("Empirical UMIs detected (%)", fontsize=S.FS_AXIS)
ax_e.set_ylabel("Estimated UMIs detected (%)", fontsize=S.FS_AXIS)
leg_e_handles = [
    plt.Line2D([0], [0], marker="D", color=S.C_SELF, lw=0.7, markersize=3.2,
               mfc=S.C_SELF, mec="white", mew=0.30, label="12 reseq. (25 runs)"),
    plt.Line2D([0], [0], marker="o", color=S.C_DEEP, lw=0.6, markersize=3.2,
               mfc=S.C_DEEP, mec="white", mew=0.30, label="8 10x (32 runs)"),
]
ax_e.legend(handles=leg_e_handles, loc="upper left", bbox_to_anchor=(-0.01, 1.02), fontsize=S.FS_LEGEND,
            handlelength=0.90, handletextpad=0.22, labelspacing=0.16, frameon=False)
fig.text(X_LBL1, ROW3_LBL_Y, "e", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# ---------- f: Observed-anchored single-cell posterior (GNLY, cell 583, observed y = 5) ----------
ax_f = ax_mm(X_COL2, ROW3_Y, W_COL2, ROW3_H)
draws = np.asarray(ex["rapid_draws_100"], dtype=int)
xs = np.arange(0, 14)
pmf = np.array([(draws == k).mean() for k in xs])
ax_f.axvspan(-0.5, ex["y"] - 0.5, color="#F3F4F6", zorder=0, lw=0)
ax_f.axvline(ex["y"] - 0.5, color="#D0D6DC", lw=0.50, zorder=0.5)
ax_f.bar(xs, pmf, width=0.74, color=S.C_SELF, edgecolor="none", lw=0, zorder=2)
ax_f.axvline(ex["x0"], color=S.C_TRUTH, lw=0.95, ls=(0, (2.4, 1.5)), zorder=3)
lo95, hi95 = np.percentile(draws, [2.5, 97.5])
ax_f.plot([lo95, hi95], [0.268, 0.268], color=S.C_SELF, lw=1.0, zorder=3.5)
for xx in (lo95, hi95):
    ax_f.plot([xx, xx], [0.260, 0.276], color=S.C_SELF, lw=1.0, zorder=3.5)
pts = ex["exact_count_scale_prop_times_Yc_div_phat"]
marks = [
    ("MAGIC", "MAGIC", -0.60),
    ("DCA", "DCA", 0.12),
    ("ALRA", "ALRA", 0.20),
    ("scVI", "scVI", -0.02),
    ("SAVER", "SAVER", -0.04),
]
base_handles_f = []
for k, lab, _ in marks:
    v = float(pts[k])
    mc_k = S.method_color(k)
    ax_f.scatter(v, 0.304, marker="v", s=18.0, facecolor=mc_k,
                 edgecolor=S.stroke_color(mc_k, 0.45), lw=0.45, zorder=4.5)
    base_handles_f.append(
        plt.Line2D([0], [0], marker="v", ls="none", ms=3.8, mfc=mc_k,
                   mec=S.stroke_color(mc_k, 0.45), mew=0.45, label=lab)
    )
ax_f.set_xlim(-0.5, 13.5)
ax_f.set_xticks([0, 2, 5, 8, 11, 13])
ax_f.tick_params(axis="both", labelsize=S.FS_TICK)
ax_f.set_ylim(0, 0.328)
ax_f.set_yticks([0.0, 0.1, 0.2, 0.3])
ax_f.set_xlabel(f"$\\it{{{ex['gene']}}}$ molecules (observed $\\it{{y}}$ = {ex['y']})", fontsize=S.FS_AXIS)
ax_f.set_ylabel("Posterior probability", fontsize=S.FS_AXIS)

top_handles_f = [
    plt.Rectangle((0, 0), 0, 0, facecolor=S.C_SELF, edgecolor="none", label="Posterior"),
    plt.Line2D([0], [0], color=S.C_SELF, lw=1.0, marker="|", ms=3.5, mew=0.9, label="95% CrI"),
    plt.Line2D([0], [0], color=S.C_TRUTH, lw=0.95, ls=(0, (2.4, 1.5)), label="Full depth"),
]
leg_f_top = ax_f.legend(handles=top_handles_f, loc="lower left", bbox_to_anchor=(-0.03, 1.02),
                        ncol=3, fontsize=S.FS_LEGEND, handlelength=0.80, handletextpad=0.22,
                        columnspacing=0.52, frameon=False)
ax_f.add_artist(leg_f_top)
leg_f_base = ax_f.legend(handles=base_handles_f, loc="upper right", bbox_to_anchor=(1.02, 1.00),
                         fontsize=S.FS_LEGEND, handlelength=0.70, handletextpad=0.22, labelspacing=0.14,
                         borderpad=0.10, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)
leg_f_base.set_zorder(6.0)
fig.text(X_LBL2, ROW3_LBL_Y, "f", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# ---------- g: Empirical 95% interval coverage across 60 observable strata ----------
ax_g = ax_mm(X_COL3, ROW3_Y, W_COL3, ROW3_H)
cov = s60.groupby(["pool", "stratum"]).cov95.mean().unstack(0)
E_POOLS = [
    ("Self-MLP+selfcalib", "RAPID (94.2%)", S.C_SELF),
    ("SAVER-official-sample", "SAVER (83.8%)", S.method_color("SAVER")),
    ("scVI-R0", "scVI (42.1%)", S.method_color("scVI")),
]
q25 = s60.groupby(["pool", "stratum"]).cov95.quantile(0.25).unstack(0)
q75 = s60.groupby(["pool", "stratum"]).cov95.quantile(0.75).unstack(0)
for k, lab, col in E_POOLS:
    disp_lab = lab.split(" (")[0]
    ax_g.fill_between(cov.index, q25[k], q75[k], color=col, alpha=0.16, lw=0, zorder=1)
    ax_g.plot(cov.index, cov[k], color=col, lw=1.50 if disp_lab == "RAPID" else 1.10,
              label=disp_lab, zorder=3 if disp_lab == "RAPID" else 2)
S.ref_line(ax_g, y=0.95, color=S.C_RAW, lw=0.60)
ax_g.set_ylim(0, 1.03)
ax_g.set_xlim(-1, 60)
ax_g.set_xticks([0, 15, 30, 45, 60])
ax_g.tick_params(axis="both", labelsize=S.FS_TICK)
for xb in (14.5, 29.5, 44.5):
    ax_g.axvline(xb, color="#D0D6DC", lw=0.50, ls=(0, (2, 1.5)), zorder=0.5)
for xc, lb in ((7.25, "y = 0"), (22.25, "y = 1"), (37.25, "y = 2–4"), (52.25, "y ≥ 5")):
    ax_g.text(xc, -0.158, lb, transform=ax_g.get_xaxis_transform(),
              ha="center", va="top", fontsize=S.FS_TICK, color=S.C_LABEL, clip_on=False)
ax_g.set_xlabel("Observable stratum (60 strata)", fontsize=S.FS_AXIS, labelpad=11.0)
ax_g.set_ylabel("95% CrI coverage", fontsize=S.FS_AXIS)
ax_g.legend(loc="lower left", handletextpad=0.25, ncol=3, columnspacing=0.65,
            bbox_to_anchor=(-0.02, 1.02), handlelength=0.90, labelspacing=0.14,
            fontsize=S.FS_LEGEND, frameon=False)
fig.text(X_LBL3, ROW3_LBL_Y, "g", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# Retain component ablation Wilcoxon tests in JSON ledger (visual panel resides in EDFig. 2a)
f_tests = {"all|0.1": {}, "low|0.1": {}}
p_abl = 0.10
pv_a = abl[(abl.p == p_abl) & abl.arm.isin(["B6", "B3", "B2", "B0"])].pivot_table(index="library", columns="arm", values="count_crps")
pv_e = e3[(e3.p == p_abl) & e3.method.isin(["MCV-SVD", "Noise2Self-AE-MI", "RAPID"])].pivot_table(index="library", columns="method", values="crps_overall")
pv_low = abl[(abl.p == p_abl) & abl.arm.isin(["B3", "B2", "B0"])].pivot_table(index="library", columns="arm", values="count_crps_low_rg")
for km, ser in [("MCV-SVD", pv_e["MCV-SVD"]), ("Noise2Self-AE-MI", pv_e["Noise2Self-AE-MI"]), ("B6", pv_a["B6"]), ("B3", pv_a["B3"])]:
    ref_s = (pv_e["RAPID"] if km in ("MCV-SVD", "Noise2Self-AE-MI") else pv_a["B0"]).reindex(D.LIBS)
    cur_s = ser.reindex(D.LIBS)
    ok = ref_s.notna() & cur_s.notna()
    f_tests["all|0.1"][km] = {"p": float(wilcoxon(ref_s[ok] - cur_s[ok]).pvalue), "n": int(ok.sum())}
for km in ("B3", "B2"):
    f_tests["low|0.1"][km] = {"p": float(wilcoxon(pv_low["B0"] - pv_low[km]).pvalue)}


# ==============================================================================
# Row 4 (h): Relative count CRPS across 10%, 25% & 50% reads (10% raw = 1) + 12 resequenced libraries
# ==============================================================================
p11_crps = D.load_p11("p11_crps_quartiles_all_methods.csv")
c10 = p11_crps[np.isclose(p11_crps.p, 0.10)].copy()
p10_ep = D.load_p10("tables/p10_three_endpoints_all_samples.csv")
piv_p10_cum = p10_ep.pivot_table(index="sample", columns="method", values="crps_cum_AB")
piv_p10_ci = p10_ep.pivot_table(index="sample", columns="method", values="ci95_cum_AB")

ALL_H_METH = [
    ("SAVER", "SAVER", "SAVER"),
    ("scVI", "scVI", "scVI"),
    ("DCA", "DCA", "DCA"),
    ("MAGIC", "MAGIC", "MAGIC"),
    ("ALRA", "ALRA", "ALRA"),
    ("RECODE", "RECODE", "RECODE"),
    ("AutoClass", "AutoClass", "AutoClass"),
    ("DeepImpute", "DeepImpute", "DeepImpute"),
    ("Sanity", "Sanity", "Sanity"),
    ("scImpute", "scImpute", "scImpute"),
    ("Raw_Y", "Raw counts", "Raw Shallow A"),
    ("scPRINT", "scPRINT", "scPRINT"),
    ("scFoundation", "scFoundation", "scFoundation"),
    ("MCV-SVD", "MCV-SVD", "MCV-SVD"),
    ("Noise2Self-AE-MI", "Noise2Self", "Noise2Self-AE"),
]

# Keep Q1-Q4 10%-read quartile ledger intact for Supplementary Data 1 & backwards compatibility
Q_COLS_P11 = ["crps_sext_Q1", "crps_sext_Q2", "crps_sext_Q3", "crps_sext_Q4"]
rows_h_q = []
for lib in D.LIBS:
    sub_l = c10[c10.library == lib].set_index("method")
    for q in range(4):
        qc = Q_COLS_P11[q]
        raw_v = float(sub_l.loc["Raw_Y", qc])
        r_ = {"lib": lib, "q": int(q), "RAPID": float(sub_l.loc["RAPID", qc]) / raw_v}
        for m, _, _ in ALL_H_METH:
            if m == "Raw_Y":
                continue
            r_[m] = float(sub_l.loc[m, qc]) / raw_v if m in sub_l.index and pd.notna(sub_l.loc[m, qc]) else np.nan
        rows_h_q.append(r_)
hq = pd.DataFrame(rows_h_q)

# Multi-depth count CRPS across 10%, 25% and 50% subsampled reads (fixed per-library 10% raw denominator = 1.0)
DEPTHS_H = [0.10, 0.25, 0.50]
raw10_denom = c10[c10.method == "Raw_Y"].set_index("library")["crps_overall"].to_dict()
rows_depth = []
rows_depth_abs = []
for lib in D.LIBS:
    denom_lib = float(raw10_denom[lib])
    for d_idx, p_val in enumerate(DEPTHS_H):
        sub_lp = p11_crps[(p11_crps.library == lib) & np.isclose(p11_crps.p, p_val)].set_index("method")
        r_rel = {"lib": lib, "d_idx": d_idx, "p": p_val, "RAPID": float(sub_lp.loc["RAPID", "crps_overall"]) / denom_lib}
        r_abs = {"lib": lib, "d_idx": d_idx, "p": p_val, "RAPID": float(sub_lp.loc["RAPID", "crps_overall"])}
        for m, _, _ in ALL_H_METH:
            if m in sub_lp.index and pd.notna(sub_lp.loc[m, "crps_overall"]):
                val_m = float(sub_lp.loc[m, "crps_overall"])
                r_rel[m] = val_m / denom_lib
                r_abs[m] = val_m
            else:
                r_rel[m] = np.nan
                r_abs[m] = np.nan
        rows_depth.append(r_rel)
        rows_depth_abs.append(r_abs)
hdepth = pd.DataFrame(rows_depth)
hdepth_abs = pd.DataFrame(rows_depth_abs)

rows_real = []
for smp in rg_sum["sample"].astype(str):
    raw_rv = float(piv_p10_cum.loc[smp, "Raw Shallow A"])
    r_ = {"sample": smp, "RAPID": float(piv_p10_cum.loc[smp, "RAPID"]) / raw_rv}
    for m, _, ck in ALL_H_METH:
        r_[m] = float(piv_p10_cum.loc[smp, ck]) / raw_rv if ck in piv_p10_cum.columns and pd.notna(piv_p10_cum.loc[smp, ck]) else np.nan
    rows_real.append(r_)
hreal = pd.DataFrame(rows_real)


def _score_m(item):
    m = item[0]
    return float(np.mean([np.median(hdepth.loc[hdepth.d_idx == d, m].dropna()) for d in range(3)]))


PLOT_METH = [("RAPID", "RAPID", "RAPID")] + sorted(ALL_H_METH, key=_score_m)

ROW4_Y = 161.0
ROW4_H = 34.0
ROW4_LBL_Y = 1.0 - 156.6 / H
ax_h = ax_mm(X_COL1, ROW4_Y, 164.5, ROW4_H)

DEPTH_SLATE = [
    ("#24588E", "10% reads"),
    ("#5886B4", "25% reads"),
    ("#9BBAD9", "50% reads"),
]
C_REAL12 = "#7A4D8B"

OFF_D = [-0.285, -0.105, 0.075]
OFF_REAL = 0.280
BOX_W = 0.162

for k, (m, lab, ck) in enumerate(PLOT_METH):
    if k > 0:
        ax_h.axvline(k - 0.5, color="#ECEFF3", lw=0.38, zorder=0.5)

    for d_idx in range(3):
        vals_d = hdepth.loc[hdepth.d_idx == d_idx, m].dropna().to_numpy()
        S.box(ax_h, k + OFF_D[d_idx], vals_d, DEPTH_SLATE[d_idx][0], width=BOX_W, log=True, show_points=False, z=2.6)

    vals_real = hreal[m].dropna().to_numpy()
    xr = k + OFF_REAL
    if len(vals_real) >= 5:
        S.box(ax_h, xr, vals_real, C_REAL12, width=0.165, log=True, show_points=False, z=2.7)
    elif len(vals_real) > 0:
        med_r = float(np.median(vals_real))
        sc_real = S.stroke_color(C_REAL12, 0.45)
        ax_h.plot([xr, xr], [vals_real.min(), vals_real.max()], color=sc_real, lw=0.70, zorder=2.8)
        ax_h.plot([xr - 0.055, xr + 0.055], [med_r, med_r], color=S.stroke_color(C_REAL12, 0.68), lw=1.10, zorder=3.2)
        ax_h.scatter(np.full(len(vals_real), xr), vals_real, s=10.0,
                     facecolor=S._mix(C_REAL12, "white", 0.14), edgecolor=sc_real, lw=0.45, zorder=3.5)

comp_m_keys = [m for m, _, _ in ALL_H_METH]
nonraw_m_keys = [m for m, _, _ in ALL_H_METH if m != "Raw_Y"]
wins_q = int((hq[nonraw_m_keys].min(axis=1) > hq["RAPID"]).sum())
wins_depth = int((hdepth[comp_m_keys].min(axis=1) > hdepth["RAPID"]).sum())
wins_real = int((hreal[comp_m_keys].min(axis=1) > hreal["RAPID"]).sum())

raw50_med_rel = float(hdepth.loc[hdepth.d_idx == 2, "Raw_Y"].median())

ax_h.set_yscale("log")
ax_h.set_ylim(0.068, 18.5)
ax_h.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10])
ax_h.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"], fontsize=S.FS_TICK)
ax_h.minorticks_off()
ax_h.set_xlim(-0.5, len(PLOT_METH) - 0.5)

x_pos = np.arange(len(PLOT_METH))
x_labs = [lab for _, lab, _ in PLOT_METH]
ax_h.set_xticks(x_pos)
ax_h.set_xticklabels(x_labs, fontsize=S.FS_TICK, color=S.C_LABEL, rotation=28, ha="right", rotation_mode="anchor")
ax_h.get_xticklabels()[0].set_fontweight("bold")
ax_h.get_xticklabels()[0].set_color(S.C_LABEL)
ax_h.tick_params(axis="x", length=2.0, pad=1.5, width=0.55)
ax_h.set_ylabel("Relative count CRPS", fontsize=S.FS_AXIS)

leg_handles = [S.box_handle(d_col, d_lbl) for d_col, d_lbl in DEPTH_SLATE]
leg_handles.append(S.box_handle(C_REAL12, "12 resequenced libraries"))

ax_h.legend(handles=leg_handles, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4,
            fontsize=S.FS_LEGEND, handlelength=0.95, handletextpad=0.32, columnspacing=1.0, frameon=False)
fig.text(X_LBL1, ROW4_LBL_Y, "h", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

h_nums = {
    "n_cells_lib_quartile": int(len(hq)),
    "rapid_lowest": f"{wins_q}/{len(hq)}",
    "n_lib_depths": int(len(hdepth)),
    "rapid_lowest_depths": f"{wins_depth}/{len(hdepth)}",
    "rapid_lowest_real12": f"{wins_real}/{len(hreal)}",
    "rapid_abs_crps_mean_by_depth": {
        "10pct": float(hdepth_abs.loc[hdepth_abs.d_idx == 0, "RAPID"].mean()),
        "25pct": float(hdepth_abs.loc[hdepth_abs.d_idx == 1, "RAPID"].mean()),
        "50pct": float(hdepth_abs.loc[hdepth_abs.d_idx == 2, "RAPID"].mean()),
    },
    "rapid_rel10_crps_median_by_depth": {
        "10pct": float(hdepth.loc[hdepth.d_idx == 0, "RAPID"].median()),
        "25pct": float(hdepth.loc[hdepth.d_idx == 1, "RAPID"].median()),
        "50pct": float(hdepth.loc[hdepth.d_idx == 2, "RAPID"].median()),
    },
    "raw_rel10_crps_median_by_depth": {
        "10pct": 1.0,
        "25pct": float(hdepth.loc[hdepth.d_idx == 1, "Raw_Y"].median()),
        "50pct": raw50_med_rel,
    },
    "real12_ci95_rapid_mean": float(piv_p10_ci["RAPID"].mean()),
    "real12_ci95_rapid_range": [float(piv_p10_ci["RAPID"].min()), float(piv_p10_ci["RAPID"].max())],
    "real12_ci95_saver_mean": float(piv_p10_ci["SAVER-MI"].mean()),
    "rapid_pool": "Self-MLP+selfcalib",
    "p": [0.10, 0.25, 0.50],
}

save_fig1_with_vector_overview(fig, H, os.path.join(D.OUT, "Fig1"))

g = abl.groupby(["p", "arm"])
D.record("fig1", {
    "panels": ["a", "b", "c", "d", "e", "f", "g", "h"],
    "rg_stats": rg_stats,
    "pbmc10k_tf_lr_blindspot": blindspot_nums,
    "p10_rg_summary": {
        "pbmc2_10x_pearson_r": r_i, "pbmc2_10x_mae": mae_i,
        "all12_rapid_mae_mean": mae_12_r, "all12_uniform_mae_mean": mae_12_u,
        "all12_mae_reduction_pct": float((1.0 - mae_12_r / mae_12_u) * 100.0), "all12_wilcoxon_p": pv_12,
        "sim8_rapid_mae_mean": mae_8_r, "sim8_uniform_mae_mean": mae_8_u,
        "sim8_wilcoxon_p": pv_8,
    },
    "crps_all": {f"{p}_{a}": float(v) for (p, a), v in g.count_crps.mean().items()},
    "crps_low_rg": {f"{p}_{a}": float(v) for (p, a), v in g.count_crps_low_rg.mean().items()},
    "example": {
        "library": ex["library"],
        "p": float(ex["p_read_fraction"]),
        "p_hat_umi_retention": float(ex["p_hat_umi_retention_meta"]),
        "cell_test_idx": int(ex["cell_test_idx"]),
        "cell_barcode": ex["cell_barcode"],
        "cell_type": ex["cell_type"],
        "gene": ex["gene"],
        "r_g_sext": float(ex["r_g_sext"]),
        "y": int(ex["y"]),
        "x0": int(ex["x0"]),
        "cell_hvg_umi_shallow_Yc": float(ex["cell_hvg_umi_shallow_Yc"]),
        "cell_hvg_umi_fulldepth_X0c": float(ex["cell_hvg_umi_fulldepth_X0c"]),
        "L_hat_Yc_div_phat": float(ex["L_hat_Yc_div_phat_FIG1G_EXACT"]),
        "rapid_mean": float(draws.mean()),
        "rapid_median": float(np.median(draws)),
        "rapid_min": int(draws.min()),
        "rapid_max": int(draws.max()),
        "rapid_ci95": [float(lo95), float(hi95)],
        "scale_definition": "prop_2000hvg * (Y_c / p_hat)",
        "points": {k: round(float(pts[k]), 4) for k, _, _ in marks},
        "all_count_scale_points": {k: round(float(v), 4) for k, v in pts.items()},
    },
    "s60_median_cov95": {lab: float(cov[k].median()) for k, lab, _ in E_POOLS},
    "per_gene_crps": h_nums,
    "ablation_tests": f_tests,
})
print("done Fig1")
