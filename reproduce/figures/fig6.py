"""Fig. 6 (Symmetric 5-panel layout a–e: yield forecasting, 100k × 15k scaling & 15-task scoreboard):
a, Absolute relative error in predicted UMIs per cell from 10% subsampled reads across n = 8 10x datasets and n = 13 physical resequencing steps.
b, Predicted vs observed detected genes per cell across 8 10x datasets and 13 physical resequencing steps (with marginal relative error density).
c, Median wall-clock runtime at 10^4 cells (2,000 variable genes) vs mean 5%-FDR recall at 10% reads (n = 8 datasets).
d, End-to-end wall-clock runtime scaling from 5,000 to 100,000 cells across 15,000 expressed genes (including streaming M = 10 Rubin Welch DE for RAPID).
e, Enlarged, high-legibility 14-workflow × 15-task summary benchmark ordered by 15-task mean rank (1.00 for RAPID across all 15 tasks vs 4.13 scImpute and 4.33 Raw counts).
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon, rankdata
from plottable import Table, ColumnDefinition
import rapid_style as S
import rapid_data as D
import astra_panels as LR
import addon_panels as K

S.setup()

nav = D.load("B_*/wave0_directions/dir1_budget_navigation.csv")

H = 220.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


nums = {"panels": ["a", "b", "c", "d", "e"]}
PUB = [m for m in S.PUBLISHED if not m.endswith("-MI")]


def disp(m):
    return S.DISPLAY.get(m, m)


# ==============================================================================
# Row 1 (a, b): UMI yield relative error (left) + Predicted vs observed detected genes (right)
# ==============================================================================
# ---------- a: UMI yield relative error from 10% reads across 8 10x & 13 physical resequencing steps ----------
t1_real = D.load_p10("tables/p10_track1_yield_all_samples.csv")
ROW1_LBL_Y = 1.0 - 4.8 / H
ax_a = ax_mm(13.5, 6.2, 74.5, 33.0)
targets = [0.25, 0.5, 1.0]
NAV = {
    "RAPID-BudgetNav (S-ext + Posterior)": ("RAPID", S.C_SELF),
    "Good-Turing / Preseq Extrapolation": ("Good–Turing", "#C88A3B"),
    "Linear / Proportional Scaling": ("Linear", "#737D87"),
}
for k, (m, (lab, c)) in enumerate(NAV.items()):
    pv_ = nav[nav.method == m].pivot_table(index="library", columns="target_p", values="total_umi_rel_err", aggfunc="mean").abs() * 100
    pv_ = pv_[targets]
    for i_, t_ in enumerate(targets):
        S.box(ax_a, i_ + (k - 1) * 0.25, pv_[t_].to_numpy(), c, width=0.28, log=True, point_size=3.6)
    real_v = t1_real[t1_real["method"] == m]["umi_abs_rel_err"].to_numpy() * 100.0
    S.box(ax_a, 3 + (k - 1) * 0.25, real_v, c, width=0.28, log=True, point_size=3.6, seed=90 + k)
ax_a.axvline(2.5, color="#B8C0C8", lw=0.55, ls="--", zorder=1)
ax_a.set_yscale("log")
ax_a.set_ylim(0.05, 3200)
ax_a.set_yticks([0.1, 1, 10, 100, 1000])
ax_a.set_yticklabels(["0.1", "1", "10", "100", "1,000"], fontsize=S.FS_TICK)
ax_a.minorticks_off()
ax_a.set_xticks(range(4))
ax_a.set_xticklabels(["25% reads", "50% reads", "100% reads", "13 physical\nreseq. steps"], fontsize=S.FS_TICK, linespacing=1.45)
ax_a.tick_params(axis="y", labelsize=S.FS_TICK)
ax_a.set_xlim(-0.55, 3.55)
ax_a.set_xlabel("Target depth / multi-round resequencing", fontsize=S.FS_AXIS, labelpad=4.0)
ax_a.set_ylabel("|Error|, UMIs per cell (%)", fontsize=S.FS_AXIS, labelpad=2.0)
ax_a.legend(handles=[S.box_handle(c, lab) for lab, c in NAV.values()], loc="upper left", ncol=3,
            fontsize=S.FS_TICK, columnspacing=0.65, handletextpad=0.28, frameon=False)
fig.text(3.5 / 180.0, ROW1_LBL_Y, "a", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
nums["nav_total_umi_err"] = {
    NAV[m][0]: {str(t): float(nav[(nav.method == m) & (nav.target_p == t)].total_umi_rel_err.abs().mean()) for t in targets}
    for m in NAV
}
nums["nav_real_topup_13_umi_err_median_pct"] = {
    NAV[m][0]: float(t1_real[t1_real["method"] == m]["umi_abs_rel_err"].median() * 100.0)
    for m in NAV
}

# ---------- b: Predicted vs observed detected genes per cell + marginal error density ----------
ax_b = ax_mm(102.0, 6.2, 57.5, 33.0)
bx_ = ax_mm(160.7, 6.2, 9.8, 33.0)
nav["det_rel"] = (nav.pred_detected_genes_per_cell / nav.true_detected_genes_per_cell - 1) * 100
t1_real["det_rel"] = t1_real["detected_genes_rel_err"] * 100.0
lim0 = np.array([75.0, 3200.0])
ax_b.fill_between(lim0, lim0 * 0.85, lim0 * 1.15, color="#F2F4F7", lw=0, zorder=0)
for m in ["Linear / Proportional Scaling", "Good-Turing / Preseq Extrapolation", "RAPID-BudgetNav (S-ext + Posterior)"]:
    s_ = nav[nav.method == m].dropna(subset=["pred_detected_genes_per_cell"])
    r_real = t1_real[t1_real["method"] == m].dropna(subset=["pred_detected_genes_per_cell"])
    for _, g_ in s_.groupby("library"):
        g_ = g_.groupby("target_p")[["true_detected_genes_per_cell", "pred_detected_genes_per_cell"]].mean().sort_index()
        ax_b.plot(g_.true_detected_genes_per_cell, g_.pred_detected_genes_per_cell, color=NAV[m][1], lw=0.58, alpha=0.55, zorder=1)
    ax_b.scatter(
        s_.true_detected_genes_per_cell, s_.pred_detected_genes_per_cell, s=12.0,
        color=NAV[m][1], edgecolor="white", lw=0.36, label=NAV[m][0], zorder=2.5 if m.startswith("RAPID") else 2,
    )
    ax_b.scatter(
        r_real.true_detected_genes_per_cell, np.minimum(r_real.pred_detected_genes_per_cell, 3100.0),
        s=16.5, marker="D", color=NAV[m][1], edgecolor=S.C_LABEL, lw=0.45,
        zorder=4.0 if m.startswith("RAPID") else 3.2,
    )
    all_err = np.concatenate([s_.det_rel.to_numpy(), r_real.det_rel.to_numpy()])
    sns.kdeplot(y=np.clip(all_err, -60, 260), ax=bx_, color=NAV[m][1], fill=True, alpha=0.30, lw=0.85, bw_adjust=0.8, cut=0)
ax_b.scatter([], [], s=14, marker="D", facecolor="white", edgecolor=S.C_LABEL, lw=0.50, label="13 reseq. steps")
ax_b.plot(lim0, lim0, color=S.C_REF, lw=0.60, ls=(0, (3, 2)))
ax_b.set_xscale("log")
ax_b.set_yscale("log")
ax_b.set_xlim(75, 3200)
ax_b.set_ylim(75, 3400)
ticks = [100, 300, 1000, 3000]
ax_b.set_xticks(ticks)
ax_b.set_yticks(ticks)
ax_b.set_xticklabels(["100", "300", "1k", "3k"], fontsize=S.FS_TICK)
ax_b.set_yticklabels(["100", "300", "1k", "3k"], fontsize=S.FS_TICK)
ax_b.minorticks_off()
ax_b.set_xlabel("Observed detected genes per cell", fontsize=S.FS_AXIS, labelpad=2.0)
ax_b.set_ylabel("Predicted detected genes per cell", fontsize=S.FS_AXIS, labelpad=2.0)
ax_b.legend(loc="upper left", fontsize=S.FS_TICK, handletextpad=0.22, labelspacing=0.18, frameon=False)
fig.text(92.5 / 180.0, ROW1_LBL_Y, "b", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
S.ref_line(bx_, y=0, color=S.C_RAW)
bx_.set_xlim(0, bx_.get_xlim()[1] * 1.35)
bx_.set_xticks([])
bx_.set_xlabel("")
bx_.set_ylabel("Error (%)", fontsize=S.FS_AXIS, labelpad=1.8)
bx_.yaxis.set_label_position("right")
bx_.yaxis.tick_right()
bx_.tick_params(axis="y", labelsize=S.FS_TICK, length=1.6, pad=1.2)
bx_.spines["left"].set_visible(False)
bx_.spines["right"].set_visible(True)
bx_.grid(False)
nav["det_err"] = nav.det_rel.abs() / 100
nums["nav_detected_err"] = {
    NAV[m][0]: {str(t): float(nav[(nav.method == m) & (nav.target_p == t)].det_err.mean()) for t in targets}
    for m in NAV
}
nums["nav_detected_rel_median"] = {
    NAV[m][0]: (float(nav[nav.method == m].det_rel.dropna().median()) if len(nav[nav.method == m].det_rel.dropna()) else None)
    for m in NAV
}
nums["nav_real_topup_13_detected_err_median_pct"] = {
    NAV[m][0]: float(t1_real[t1_real["method"] == m]["detected_genes_rel_err"].abs().median() * 100.0)
    for m in NAV
}

# Retain effective depth multiplier numbers in fig6.json as well (visual panel in EDFig. 8b)
curve_c6 = D.load("A_*/stageC_multi_fdr_curve_8lib.csv")
piv_c6 = curve_c6.groupby(["library", "p", "method"]).rec_fdr05_Tq.mean().unstack("method")
w2_c6 = D.load("B_*/wave2_baselines/wave2_baselines_DE_8lib.csv")
piv_w2_c6 = w2_c6[w2_c6.stratum == "All"].groupby(["library", "p", "method"]).rec_fdr05_Tq.mean().unstack("method")
C_METH_6 = [
    ("RAPID-Self", "RAPID", S.C_SELF),
    ("scImpute", "scImpute", S.method_color("scImpute")),
    ("MAGIC", "MAGIC", S.method_color("MAGIC")),
    ("SAVER", "SAVER", S.method_color("SAVER")),
    ("scVI", "scVI", S.method_color("scVI")),
    ("scFoundation", "scFound.", S.method_color("scFoundation")),
]
eff_depth_nums = {}
for p_c in (0.25, 0.10):
    mult_by_m = {}
    for m_k, m_lab, _ in C_METH_6:
        vals_m = []
        for lib in D.LIBS:
            ps_grid = np.array([0.0, 0.10, 0.25, 0.50, 1.00])
            raw_grid = np.maximum.accumulate([
                0.0, float(piv_c6.loc[(lib, 0.10), "Raw_Y"]), float(piv_c6.loc[(lib, 0.25), "Raw_Y"]),
                float(piv_c6.loc[(lib, 0.50), "Raw_Y"]), 1.0,
            ])
            v_m = piv_c6.loc[(lib, p_c), m_k] if m_k in piv_c6.columns else (
                piv_w2_c6.loc[(lib, p_c), m_k] if ((lib, p_c) in piv_w2_c6.index and m_k in piv_w2_c6.columns) else np.nan
            )
            if pd.notna(v_m):
                vals_m.append(float(np.interp(float(v_m), raw_grid, ps_grid)) / p_c)
        mult_by_m[m_k] = np.array(vals_m)
        eff_depth_nums[f"{m_lab}|p={p_c}"] = {
            "mean": float(mult_by_m[m_k].mean()), "median": float(np.median(mult_by_m[m_k])),
            "min": float(mult_by_m[m_k].min()), "max": float(mult_by_m[m_k].max()),
        }
    eff_depth_nums[f"wilcoxon_p={p_c}"] = float(wilcoxon(mult_by_m["RAPID-Self"] - mult_by_m["scImpute"]).pvalue)
nums["effective_depth_multiplier"] = eff_depth_nums


# ==============================================================================
# Row 2 (c, d): Symmetric 2-column scalability & speed–accuracy row
#   c: Speed–accuracy Pareto (runtime at 10,000 cells vs mean 5%-FDR recall at 10% reads)
#   d: End-to-end full-transcriptome scaling (5,000 -> 100,000 cells x 15,000 expressed genes)
# ==============================================================================
rt15 = D.load_p14("p15_runtime_2k_and_15k_fair.csv")
rt6c = rt15[rt15.section == "fig6c_median_10k_cells_2k_hvg"].set_index("method")
de15 = D.load_p14("p15_readsplit_de_all3depths_8lib.csv")
de15_p10 = de15[np.isclose(de15.p, 0.10)].groupby("method")["disjoint_rec_fdr05_Tq"].mean()
scal_14 = D.load_p14("p15_scalability_100k_15kgenes_parallel_ztnb.csv")

PARETO_M = [
    ("RAPID", "RAPID-Self"),
    ("SAVER", "SAVER"),
    ("scVI", "scVI"),
    ("MAGIC", "MAGIC"),
    ("DCA", "DCA"),
    ("ALRA", "ALRA"),
    ("scFoundation", "scFoundation"),
    ("scPRINT", "scPRINT"),
    ("AutoClass", "AutoClass"),
    ("DeepImpute", "DeepImpute"),
    ("RECODE", "RECODE"),
    ("Sanity", "Sanity"),
    ("scImpute", "scImpute"),
]

# ---------- c: Speed–accuracy Pareto (runtime at 10,000 cells vs mean 5%-FDR recall) ----------
ROW2_LBL_Y = 1.0 - 52.0 / H
ax_c = ax_mm(13.5, 53.5, 74.5, 35.5)
PARETO_POS = {
    "RAPID": (215.0, 0.582, "left", "center", False),
    "scImpute": (5328.0, 0.422, "center", "bottom", False),
    "MAGIC": (10.8, 0.335, "left", "bottom", False),
    "ALRA": (22.5, 0.255, "left", "center", False),
    "DCA": (108.4, 0.270, "center", "bottom", False),
    "SAVER": (1580.0, 0.274, "left", "center", False),
    "AutoClass": (245.0, 0.224, "left", "bottom", True),
    "scFoundation": (530.0, 0.176, "left", "center", True),
    "scVI": (470.0, 0.114, "left", "center", True),
    "Sanity": (27.0, 0.136, "right", "center", False),
    "RECODE": (84.0, 0.094, "left", "center", False),
    "DeepImpute": (118.0, 0.046, "left", "center", True),
    "scPRINT": (118.0, -0.026, "left", "center", True),
}
pareto_nums = {}
for m_disp, de_k in PARETO_M:
    if m_disp not in rt6c.index or de_k not in de15_p10.index:
        continue
    r_rt = rt6c.loc[m_disp]
    t_s = float(r_rt["sec_scaled_10k_m10_draws_est"])
    rec_v = float(de15_p10[de_k])
    if not np.isfinite(t_s):
        continue
    is_r = m_disp == "RAPID"
    col_p = S.C_SELF if is_r else S.method_color(m_disp)
    ax_c.scatter([t_s], [rec_v], s=36.0 if is_r else 18.0, marker="o",
                 color=col_p, edgecolor="#183B61" if is_r else "white", lw=0.60 if is_r else 0.40,
                 zorder=6 if is_r else 4)
    if m_disp in PARETO_POS:
        tx_p, ty_p, ha_p, va_p, use_leader = PARETO_POS[m_disp]
        ax_c.annotate(
            m_disp, xy=(t_s, rec_v), xytext=(tx_p, ty_p),
            fontsize=S.FS_TICK,
            fontweight="bold" if is_r else "normal",
            color=S.C_LABEL,
            ha=ha_p, va=va_p,
            arrowprops=(dict(arrowstyle="-", color="#9AA6B2", lw=0.35, shrinkA=0.8, shrinkB=2.0) if use_leader else None),
            zorder=7 if is_r else 5,
        )
    pareto_nums[m_disp] = {
        "sec_at_10k": round(t_s, 3),
        "min_at_10k": round(t_s / 60.0, 3),
        "sec_at_10k_s100": round(float(r_rt["sec_scaled_10k_cells"]), 3),
        "count_only_m10_sec": round(float(r_rt["count_only_m10_wall_sec"]), 3),
        "rec_fdr05": round(rec_v, 4),
    }

ax_c.set_xscale("log")
ax_c.set_xlim(4.0, 1.4e4)
ax_c.set_xticks([10, 100, 1000, 10000])
ax_c.set_xticklabels(["10", "100", "1k", "10k"], fontsize=S.FS_TICK)
ax_c.minorticks_off()
ax_c.set_ylim(-0.06, 0.70)
ax_c.set_yticks([0.0, 0.2, 0.4, 0.6])
ax_c.tick_params(axis="both", labelsize=S.FS_TICK)
for xv in (60, 3600):
    S.ref_line(ax_c, x=xv)
ax_c.set_xlabel("Runtime at 10,000 cells (s)", fontsize=S.FS_AXIS, labelpad=2.0)
ax_c.set_ylabel("Mean DE recall (5% FDR)", fontsize=S.FS_AXIS, labelpad=2.0)
fig.text(3.5 / 180.0, ROW2_LBL_Y, "c", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")
nums["speed_accuracy_pareto_10k"] = pareto_nums

# ---------- d: End-to-end wall-clock runtime scaling (5k -> 100k cells x 15,000 expressed genes) ----------
ax_d = ax_mm(102.0, 53.5, 74.5, 35.5)
sc15 = scal_14[(scal_14["n_genes"] == 15000) & scal_14["total_wall_min"].notna()].copy()
SC15_SPECS = [
    ("RAPID (MLP)", "RAPID", S.C_SELF, "-", "o", 1.65, "total_wall_min"),
    ("RAPID (MLP)", "RAPID (count-only)", S.C_DICT, "--", "D", 1.15, "count_only_wall_min"),
    ("scVI", "scVI", "#2E8B75", "-", "o", 1.10, "total_wall_min"),
    ("Sanity (14 CPU threads)", "Sanity (14 thr.)", "#B89230", "--", "o", 1.10, "total_wall_min"),
    ("MAGIC", "MAGIC", "#C44D5E", "-", "o", 1.05, "total_wall_min"),
    ("ALRA", "ALRA", "#A86478", "-", "o", 1.05, "total_wall_min"),
]
scal_15k_rec = {}
for mk_d, lbl_d, col_d, ls_d, mkr_d, lw_d, ycol_d in SC15_SPECS:
    sub_d = sc15[sc15["method"] == mk_d].sort_values("n_cells")
    if len(sub_d) == 0:
        continue
    xs_n = sub_d["n_cells"].to_numpy(dtype=float) / 1000.0
    ys_m = sub_d[ycol_d].to_numpy(dtype=float)
    is_r = (lbl_d == "RAPID")
    is_rco = (lbl_d == "RAPID (count-only)")
    plot_lbl_d = "Sanity" if lbl_d == "Sanity (14 thr.)" else lbl_d
    ax_d.plot(xs_n, ys_m, color=col_d, ls=ls_d, marker=mkr_d,
              ms=3.8 if is_r else (3.0 if is_rco else 3.0),
              mfc="white" if is_rco else col_d,
              mec="#183B61" if is_r else (col_d if is_rco else "white"),
              mew=0.50 if is_r else (0.65 if is_rco else 0.35),
              lw=lw_d, zorder=6 if is_r else (5.5 if is_rco else 3.5), label=plot_lbl_d)
    if lbl_d == "ALRA":
        ax_d.plot([xs_n[-1]], [ys_m[-1]], marker="x", ms=4.4, mew=0.95, color=col_d, zorder=4.2)
    scal_15k_rec[lbl_d] = {
        int(r.n_cells): {
            "wall_min": round(float(getattr(r, ycol_d)), 3),
            "wall_sec": round(float(r.count_only_wall_sec if is_rco else r.total_wall_sec), 2),
            "ztnb_8core_sec": round(float(r.ztnb_fit_sec), 2) if not is_rco else 0.0,
            "peak_gpu_alloc_gib": round(float(r.peak_gpu_alloc_gib), 3) if pd.notna(r.peak_gpu_alloc_gib) else None,
            "peak_rss_gib": round(float(r.peak_rss_gib), 3) if pd.notna(r.peak_rss_gib) else None,
            "stream_de_sec": round(float(r.stream_infer_pm_mi10de_sec), 2),
        }
        for r in sub_d.itertuples()
    }

ax_d.set_xscale("log")
ax_d.set_xlim(4.2, 122.0)
ax_d.set_xticks([5, 10, 25, 50, 100])
ax_d.set_xticklabels(["5k", "10k", "25k", "50k", "100k"], fontsize=S.FS_TICK)
ax_d.minorticks_off()
ax_d.set_ylim(0.0, 22.0)
ax_d.set_yticks([0, 5, 10, 15, 20])
ax_d.tick_params(axis="y", labelsize=S.FS_TICK)
ax_d.set_xlabel("Cells processed (× 15,000 expressed genes)", fontsize=S.FS_AXIS, labelpad=2.0)
ax_d.set_ylabel("End-to-end wall-clock runtime (min)", fontsize=S.FS_AXIS, labelpad=2.0)
ax_d.legend(loc="upper left", fontsize=S.FS_TICK, frameon=False, handlelength=1.30,
            handletextpad=0.30, labelspacing=0.16)
fig.text(92.5 / 180.0, ROW2_LBL_Y, "d", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

nums["scalability_100k_15k_curves"] = scal_15k_rec
nums["scalability_100k_15k_p14"] = [
    {
        "method": str(r_s.method),
        "n_cells": int(r_s.n_cells),
        "n_genes": int(r_s.n_genes),
        "total_wall_sec": round(float(r_s.total_wall_sec), 2) if pd.notna(r_s.total_wall_sec) else None,
        "total_wall_min": round(float(r_s.total_wall_min), 3) if pd.notna(r_s.total_wall_min) else None,
        "peak_gpu_gib": round(float(r_s.peak_gpu_gib), 3) if pd.notna(r_s.peak_gpu_gib) else None,
        "peak_rss_gib": round(float(r_s.peak_rss_gib), 3) if pd.notna(r_s.peak_rss_gib) else None,
    }
    for r_s in scal_14.itertuples()
]


# ==============================================================================
# Row 3 (e): Nature Methods scIB-style 14-workflow × 15-task summary benchmark scoreboard
# ==============================================================================
e1_fair = D.load_p8("e1_e2_fairde/p8_e1_fair_de_8lib.csv")
cxz = D.load_np("E_*/P6_figs/coexpr.npz")
psd = D.load_p8("e5_perceiver_unify/protein_scatter_mlp.csv.gz")
sim = D.load_p8("e6_e7_realworld/simmons_independent_run_de_benchmark.csv")
e2b = D.load_p8("e1_e2_fairde/p8_e2b_denovo_shallow_pipeline.csv")
pd14_f = D.load_p14("p14_pd_spikein_full_audit.csv")
cr14_f = D.load_p14("p14_crispr_bidirectional_audit.csv")
cr_sum = D.load_p8("fig4g_5hj_sota/p8_fig5h_crispr_summary.csv")
vis_de = D.load_p8("fig4g_5hj_sota/p8_fig5j_visium_domain_de_and_allen.csv")
p11_crps = D.load_p11("p11_crps_quartiles_all_methods.csv")
t2_expr = D.load_p10("tables/p10_three_endpoints_cohort_means.csv")
t2_de = D.load_p10("tables/p10_track2_de_cohort_means.csv")
ortho_e = D.load_p10("tables/p10_pbmc2_orthogonal_validation.csv")
p15_fish_e = D.load_p14("p15_melanoma_12241genes_fish_fair.csv").set_index("method")
p13_fish_e = D.load_p13("p13_melanoma_fish_summary.csv").set_index("method")
dp15 = D.load_p14("p15_cite_cd14_cd16_m10.csv").set_index("method")

ROWS = [("Raw_Y", "Raw counts"), ("RAPID-Self", "RAPID")] + [(m, disp(m)) for m in PUB]
DISJ_KEY = {
    "Raw_Y": "Raw + Welch t",
    "RAPID-Self": "RAPID (MI-10 Welch)",
    "SAVER": "SAVER (Point-Mean Welch)",
    "scVI": "scVI (Point-Mean Welch)",
    "Sanity": "Sanity (Point-Mean Welch)",
}
SIM_KEY = {"Raw_Y": "Raw_RunB", "RAPID-Self": "RAPID-Dict"}
P10_KEY = {"Raw_Y": "Raw Shallow A", "RAPID-Self": "RAPID"}
DENOVO_KEY = {
    "Raw_Y": "Raw_Y (Scanpy Leiden + Wilcoxon)",
    "RAPID-Self": "RAPID (PostMean Count -> Leiden + MI-10 Welch)",
    "SAVER": "SAVER (Estimate -> Leiden + Welch)",
    "scVI": "scVI-R0 (Latent z -> Leiden + Native-DE)",
    "scFoundation": "scFoundation (Leiden + Welch)",
    "scPRINT": "scPRINT (Leiden + Welch)",
    "Sanity": "Sanity (Mean -> Leiden + Welch)",
    "MAGIC": "MAGIC (Leiden + Welch)",
    "DCA": "DCA (Leiden + Welch)",
    "ALRA": "ALRA (Leiden + Welch)",
    "RECODE": "RECODE (Leiden + Welch)",
    "scImpute": "scImpute (Leiden + Welch)",
    "AutoClass": "AutoClass (Leiden + Welch)",
    "DeepImpute": "DeepImpute (Leiden + Welch)",
}
PD_KEY = {"Raw_Y": "Raw_Y (Unimputed)", "RAPID-Self": "RAPID"}
VIS_KEY = {"Raw_Y": "Raw_Y", "RAPID-Self": "RAPID"}

c10_sim = p11_crps[np.isclose(p11_crps.p, 0.10)].groupby("method")[["crps_sext_Q1", "crps_sext_Q2", "crps_sext_Q3", "crps_sext_Q4"]].mean().mean(axis=1)
disj10_fair = e1_fair[np.isclose(e1_fair.p, 0.10)].groupby("method").disjoint_rec_fdr05_Tq.mean()
denovo_g = e2b[e2b.p == 0.10].groupby("pipeline").disjoint_rec_fdr05_Tq.mean()

cr_ko = cr_sum[cr_sum.design == "KO_low_NT_deep"].set_index("method")["rec_fdr05_Tq"].to_dict()
cr_ko["RAPID-Self"] = float(
    cr14_f[(cr14_f.design == "KO_low_NT_deep") & (cr14_f.panel == "Shared_2000_HVG")
           & (cr14_f.method == "RAPID_LaneAware_JointPrior+BootRg (Known-p, CountDraws)")
           & (cr14_f.test_engine == "welch")]["rec_fdr05_Tq"].iloc[0]
)
cr_ko["Raw_Y"] = float(
    cr14_f[(cr14_f.design == "KO_low_NT_deep") & (cr14_f.panel == "Shared_2000_HVG")
           & (cr14_f.method == "Raw_Y") & (cr14_f.test_engine == "welch")]["rec_fdr05_Tq"].iloc[0]
)

vis_rec = vis_de[np.isclose(vis_de.p, 0.10)].set_index("method")["disj_de_rec_fdr05"]
pv_ex_e = t2_expr.pivot_table(index="method", columns="cohort", values="crps_delta_new_best")
pv_de_e = t2_de[t2_de.kind == "CellType_DE_vs_HeldOut_B"].pivot_table(index="method", columns="cohort", values="recall_at_fdr05")
ss2_e = ortho_e[(ortho_e["eval_type"] == "CrossChemistry_DE_vs_SmartSeq2") & (~ortho_e["method"].str.contains("Upper Bound"))].groupby("method")["auprc"].mean()
simg = sim[sim.regime == "Shallow_RunB_p0.10"].groupby("method").rec_fdr05_Tq.mean()
pd_g = pd14_f[(pd14_f.spike_fold == 1.5) & (pd14_f.analysis_scope == "Pooled_MixedLineage_OriginalAudit")].set_index("method")["actual_fdr_q05"] * 100.0

p14_cd, p16_cd = psd[psd.protein == "CD14"], psd[psd.protein == "CD16"]


def both(m):
    x = p14_cd[p14_cd.method == m].rna_one.to_numpy()
    y = p16_cd[p16_cd.method == m].rna_one.to_numpy()
    return float(((x > 0.5) & (y > 0.5)).mean())


both_t = both("Truth_X0")


def get_pd(m):
    mk = PD_KEY.get(m, m)
    return float(pd_g.loc[mk]) if mk in pd_g.index else np.nan


cal_e = D.load("B_*/wave0_directions/dir2_credible_zeros_calibration.csv")
cal_med_e = cal_e.groupby("method").ece_10bin.median()
CAL_KEY_E = {
    "Raw_Y": "Naive Gene-Cell Rate",
    "RAPID-Self": "RAPID-CredibleZero (Exact Calibrated)",
    "SAVER": "SAVER (Poisson Exp(-lambda))",
    "Sanity-MI": "Sanity-MI (10-Draw Exp(-lambda))",
    "Sanity": "Sanity (Exp(-lambda))",
    "scVI": "scVI (Exp(-lambda))",
    "DCA": "DCA (Exp(-lambda))",
    "MAGIC": "MAGIC (Exp(-lambda))",
    "ALRA": "ALRA (Exp(-lambda))",
    "RECODE": "RECODE (Exp(-lambda))",
    "AutoClass": "AutoClass (Exp(-lambda))",
    "DeepImpute": "DeepImpute (Exp(-lambda))",
    "scImpute": "scImpute (Exp(-lambda))",
    "scPRINT": "scPRINT (Exp(-lambda))",
    "scFoundation": "scFoundation (Exp(-lambda))",
}
pd_gate_e = D.load_p8("e6_e7_realworld/pd_unified/gse148434_internal_downsampling_gate.csv")
pd_6lin_e = pd_gate_e[(pd_gate_e.stratum == "All") & np.isclose(pd_gate_e.p, 0.10)].groupby("method").rec_fdr05_Tq.mean()


def get_pi0_ece_pct(m):
    mk = CAL_KEY_E.get(m, m)
    return float(cal_med_e.loc[mk] * 100.0) if mk in cal_med_e.index else np.nan


def get_pd_6lin_de(m):
    mk = "RAPID" if m == "RAPID-Self" else m
    return float(pd_6lin_e.loc[mk]) if mk in pd_6lin_e.index else np.nan


def get_pbmc_phys_crps(m):
    mk = P10_KEY.get(m, m)
    if mk not in pv_ex_e.index:
        return np.nan
    return float(pv_ex_e.loc[mk, ["1A_Human_PBMC2_10x", "2_Human_PBMC2_DropSeq_3Round"]].mean())


def get_pbmc_phys_de(m):
    mk = P10_KEY.get(m, m)
    if mk not in pv_de_e.index:
        return np.nan
    return float(pv_de_e.loc[mk, ["1A_Human_PBMC2_10x", "2_Human_PBMC2_DropSeq_3Round"]].mean())


def get_smfish_ks(m):
    mk15 = {
        "Raw_Y": "Raw Drop-seq",
        "RAPID-Self": "RAPID-Dict (uncalibrated tau=1)",
        "scVI": "scVI (mean)",
    }.get(m, m)
    if mk15 in p15_fish_e.index:
        return float(p15_fish_e.loc[mk15, "ks_mean_15genes"])
    mk13 = {"Raw_Y": "Raw Drop-seq", "RAPID-Self": "RAPID-Dict"}.get(m, m)
    return float(p13_fish_e.loc[mk13, "ks_mean_15genes"]) if mk13 in p13_fish_e.index else np.nan


COLS = [
    ("Count\nCRPS", False, lambda m: float(c10_sim.get("RAPID" if m == "RAPID-Self" else m, np.nan)), "Count_CRPS (Lower is Better)", "sim"),
    ("Disjoint\nDE", True, lambda m: float(disj10_fair.get(DISJ_KEY.get(m, m), np.nan)), "Disjoint_DE_Recall_5pctFDR (Higher is Better)", "sim"),
    ("De novo\nDE", True, lambda m: float(denovo_g.get(DENOVO_KEY.get(m, m), np.nan)), "De_Novo_DE_Recall_5pctFDR (Higher is Better)", "sim"),
    ("Spurious\ncorr. (%)", False, lambda m: float((np.abs(cxz["null_" + m][np.isfinite(cxz["null_" + m])]) > 0.2).mean() * 100), "Spurious_Null_Corr_Pct (Lower is Better)", "sim"),
    ("π$_0$ calib.\nECE (%)", False, get_pi0_ece_pct, "Pi0_Calib_ECE_Pct (Lower is Better)", "sim"),
    ("False\nCD14+16+", False, lambda m: float(dp15.loc[m, "abs_dp_err_pct"]), "False_CD14_CD16_DoublePos_Pct (Lower is Better)", "sim"),
    ("CRISPRi\nDE", True, lambda m: float(cr_ko.get(m, np.nan)), "CRISPRi_RAB1A_DE_Recall_5pctFDR (Higher is Better)", "sim"),
    ("Visium\ndomain", True, lambda m: float(vis_rec.get(VIS_KEY.get(m, m), np.nan)), "Visium_14Domain_DE_Recall_5pctFDR (Higher is Better)", "sim"),
    ("New UMI\nCRPS", False, get_pbmc_phys_crps, "Reseq_New_UMI_CRPS (Lower is Better)", "real"),
    ("Run B\nDE rec.", True, get_pbmc_phys_de, "Reseq_RunB_DE_Recall_5pctFDR (Higher is Better)", "real"),
    ("smFISH\nKS err.*", False, get_smfish_ks, "Melanoma_smFISH_KS_Error (Lower is Better)", "real"),
    ("Smart-\nseq2 DE", True, lambda m: float(ss2_e.get(P10_KEY.get(m, m), np.nan)), "Matched_SmartSeq2_DE_AUPRC (Higher is Better)", "real"),
    ("Ill.→Ult.\nreseq.*", True, lambda m: float(simg.get(SIM_KEY.get(m, m), np.nan)), "CrossSeq_Illumina_Ultima_DE_Recall (Higher is Better)", "real"),
    ("PD cohort\nFDR (%)", False, get_pd, "PD_Cohort_Empirical_FDR_Pct (Lower is Better)", "real"),
    ("PD brain\nDE rec.", True, get_pd_6lin_de, "PD_6Lineage_DE_Recall_5pctFDR (Higher is Better)", "real"),
]
assert len(COLS) == 15, f"Expected strictly 15 benchmark tasks, got {len(COLS)}"

GROUPS = {
    "sim": ("Controlled subsampling benchmarks (8 tasks)", plt.cm.PRGn),
    "real": ("Physical resequencing, smRNA FISH and clinical cohorts (7 tasks)", plt.cm.PRGn),
}

M = np.full((len(ROWS), len(COLS)), np.nan)
for j, (_, hi, fn, _, _) in enumerate(COLS):
    for i, (m, _) in enumerate(ROWS):
        try:
            M[i, j] = fn(m)
        except (KeyError, IndexError):
            M[i, j] = np.nan

rank_ = np.full_like(M, np.nan)
R = np.full_like(M, np.nan)
SC = np.full_like(M, np.nan)
for j, (_, hi, _, _, _) in enumerate(COLS):
    ok = np.isfinite(M[:, j])
    vals = -M[ok, j] if hi else M[ok, j]
    rk = rankdata(vals, method="min")
    rank_[ok, j] = rk
    R[ok, j] = (rk - 1) / max(ok.sum() - 1, 1)
    v = M[ok, j]
    rng_ = v.max() - v.min()
    SC[ok, j] = ((v - v.min()) if hi else (v.max() - v)) / (rng_ if rng_ > 0 else 1)

mean_rank = np.nanmean(rank_, axis=1)
avg_scaled = np.nanmean(SC, axis=1)
order_r = np.argsort(mean_rank, kind="mergesort")

EXPECTED_15_RANKS = {
    "RAPID": 1.00, "scImpute": 4.13, "Raw counts": 4.33, "MAGIC": 6.07,
    "DCA": 6.93, "SAVER": 7.13, "scVI": 7.53, "ALRA": 8.13,
    "scFoundation": 8.27, "AutoClass": 8.40, "RECODE": 8.93, "Sanity": 9.53,
    "scPRINT": 11.53, "DeepImpute": 11.60,
}
for idx_r in order_r:
    wf_nm = ROWS[idx_r][1]
    assert round(float(mean_rank[idx_r]), 2) == EXPECTED_15_RANKS[wf_nm], (
        f"15-task rank mismatch for {wf_nm}: got {mean_rank[idx_r]:.4f}, expected {EXPECTED_15_RANKS[wf_nm]}"
    )

csv_rows = []
for idx_r in order_r:
    row_dict = {"Workflow": ROWS[idx_r][1]}
    for j, col_def in enumerate(COLS):
        row_dict[col_def[3]] = round(float(M[idx_r, j]), 6) if np.isfinite(M[idx_r, j]) else np.nan
    row_dict["Mean_Rank"] = round(float(mean_rank[idx_r]), 4)
    csv_rows.append(row_dict)
df_export = pd.DataFrame(csv_rows)

export_targets = [os.path.join(D.P14_DIR, "fig6e_scoreboard_15tasks.csv")]
ws_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
repo_data_dir = os.path.join(ws_root, "16_RAPID_开源仓库/RAPID/reproduce/data")
if os.path.isdir(os.path.join(ws_root, "16_RAPID_开源仓库")):
    export_targets.append(os.path.join(repo_data_dir, "fig6e_scoreboard_15tasks.csv"))
for out_csv in export_targets:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_export.to_csv(out_csv, index=False)

nR, nC = len(ROWS), len(COLS)
col_keys = [f"c{j}" for j in range(nC)]
# Store exact sorted-row index 0..nR-1 in tdf cells so plot_fn looks up M and SC unambiguously
tdf = pd.DataFrame(np.tile(np.arange(nR, dtype=float)[:, None], (1, nC)), columns=col_keys)
tdf.insert(0, "Method", [ROWS[i][1] for i in order_r])
tdf["MeanRank"] = mean_rank[order_r]
tdf = tdf.set_index("Method")
cmap_sc = plt.cm.PRGn


def make_fmt(j):
    return lambda v: "–" if not np.isfinite(v) else (f"{v:.2f}" if abs(v) < 10 else (f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"))


def make_circle_fn(j):
    fmt_fn = make_fmt(j)

    def _plot_circle(ax_in, r_idx_val):
        r_pos = int(round(float(r_idx_val)))
        i_orig = int(order_r[r_pos])
        raw_v = float(M[i_orig, j])
        sc_v = float(SC[i_orig, j])
        is_rap_row = S.is_rapid(ROWS[i_orig][0])
        ax_in.set_xlim(-0.5, 0.5)
        ax_in.set_ylim(-0.5, 0.5)
        ax_in.set_aspect("equal")
        ax_in.axis("off")
        if not np.isfinite(raw_v) or not np.isfinite(sc_v):
            ax_in.text(0.0, 0.0, "–", ha="center", va="center", fontsize=S.FS_TICK, color=S.C_RAW)
            return
        c_rgba = cmap_sc(0.08 + 0.84 * np.clip(sc_v, 0.0, 1.0))
        circ = mpl.patches.Circle((0.0, 0.0), radius=0.475, facecolor=c_rgba, edgecolor="none", clip_on=False, zorder=2)
        ax_in.add_patch(circ)
        is_dark = (sc_v > 0.72 or sc_v < 0.24)
        txt_col = "#FFFFFF" if is_dark else S.C_LABEL
        ax_in.text(
            0.0, -0.01, fmt_fn(raw_v),
            ha="center", va="center",
            fontsize=5.0,
            fontweight="bold" if (is_rap_row or is_dark) else "normal",
            color=txt_col, zorder=3,
        )

    return _plot_circle


def plot_mean_rank_bar(ax_in, val):
    bar_len = float(nR + 1.0 - val)
    is_best = val < 1.5
    col_bar = S.C_SELF if is_best else S.C_SUMMARY
    ax_in.barh(0.5, bar_len, height=0.64, facecolor=col_bar, edgecolor="none", zorder=2)
    ax_in.text(bar_len + 0.48, 0.5, f"{val:.2f}", ha="left", va="center",
               fontsize=S.FS_TICK, fontweight="bold" if is_best else "normal",
               color=S.C_LABEL, zorder=3)
    ax_in.set_xlim(0, nR + 5.8)
    ax_in.set_ylim(0, 1)
    ax_in.axis("off")


GROUP_NAME = {k: g for k, (g, _) in GROUPS.items()}
DISP_COL_TITLE = {
    "π$_0$ calib.\nECE (%)": "$\\pi_0$ calib.\nECE (%)",
    "Run B\nDE rec.": "Reseq.\nDE rec.",
    "Ill.→Ult.\nreseq.*": "Illumina–\nUltima*",
}
cdefs = [ColumnDefinition("Method", title="Workflow", width=1.48, textprops={"ha": "left", "fontsize": S.FS_TICK, "color": S.C_LABEL})]
for j, c in enumerate(COLS):
    cdefs.append(ColumnDefinition(
        col_keys[j], title=DISP_COL_TITLE.get(c[0], c[0]), width=0.77,
        plot_fn=make_circle_fn(j),
        textprops={"ha": "center", "fontsize": S.FS_TICK, "color": S.C_LABEL},
        group=GROUP_NAME[c[4]], border="left" if (j == 0 or COLS[j][4] != COLS[j - 1][4]) else None,
    ))
cdefs.append(ColumnDefinition(
    "MeanRank", title="Mean rank\n(1 = best)", width=1.68, border="left",
    textprops={"fontsize": S.FS_TICK, "color": S.C_LABEL},
    plot_fn=plot_mean_rank_bar,
))

ax_e = ax_mm(2.2, 101.0, 175.6, 110.0)
tab = Table(
    tdf, ax=ax_e, column_definitions=cdefs, row_dividers=True, footer_divider=True,
    textprops={"fontsize": S.FS_TICK, "fontweight": "normal", "color": S.C_LABEL},
    row_divider_kw={"linewidth": 0.45, "linestyle": (0, (1.2, 2.0)), "color": "#B8C0C8"},
    col_label_divider_kw={"linewidth": 0.75, "linestyle": "-", "color": S.C_LABEL},
    footer_divider_kw={"linewidth": 0.75, "linestyle": "-", "color": S.C_LABEL},
    column_border_kw={"linewidth": 0.55, "linestyle": "-", "color": "#8C959F"},
)

for grp_cell in tab.col_group_cells.values():
    grp_cell.text.set_fontsize(S.FS_AXIS)
    grp_cell.text.set_fontweight("bold")
    grp_cell.text.set_color(S.C_LABEL)

for c_idx, col_cell in enumerate(tab.col_label_row.cells):
    col_cell.text.set_fontsize(S.FS_TICK)
    col_cell.text.set_fontweight("bold" if c_idx in (0, len(tab.col_label_row.cells) - 1) else "normal")
    col_cell.text.set_color(S.C_LABEL)

for r_, row_ in enumerate(tab.rows.values()):
    i = order_r[r_]
    m = ROWS[i][0]
    is_rap_row = S.is_rapid(m)
    lab = row_.cells[0].text
    lab.set_fontsize(S.FS_TICK)
    lab.set_color(S.C_LABEL)
    lab.set_fontweight("bold" if is_rap_row else "normal")

fig.text(2.5 / 180.0, 1.0 - 102.0 / H, "e", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom")
cax = ax_mm(54.0, 212.6, 34.0, 1.7)
cmap_bar = mpl.colors.LinearSegmentedColormap.from_list("prgn_trim", cmap_sc(np.linspace(0.08, 0.92, 256)))
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap_bar, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal")
cb.set_ticks([0, 0.5, 1])
cb.ax.tick_params(labelsize=S.FS_TICK, length=1.6, width=0.45, pad=1.0, colors=S.C_LABEL)
cb.outline.set_linewidth(0.45)
cb.outline.set_edgecolor("#737D87")
cb.set_label("Relative column performance (worst → best)", fontsize=S.FS_TICK, labelpad=1.3, color=S.C_LABEL)
fig.text(177.2 / 180.0, 1.0 - 212.8 / H, "*Count-only benchmarks (chemistry-matched profile)",
         fontsize=S.FS_TICK, ha="right", va="top", color=S.C_LABEL)

nums["scoreboard"] = {
    "n_tasks": int(len(COLS)),
    "columns": [c[0].replace("\n", " ") for c in COLS],
    "csv_columns": [c[3] for c in COLS],
    "sorted_rows": [ROWS[i][1] for i in order_r],
    "sorted_mean_rank": [round(float(mean_rank[i]), 4) for i in order_r],
    "mean_rank_by_method": {ROWS[i][1]: round(float(mean_rank[i]), 4) for i in order_r},
    "mean_rank": [float(v) for v in mean_rank],
    "avg_scaled": [float(v) for v in avg_scaled],
    "rows": [r[1] for r in ROWS],
    "values": np.where(np.isfinite(M), np.round(M, 4), None).tolist(),
    "rapid_best_or_tied": int(sum(rank_[1, j] == 1 for j in range(len(COLS)) if np.isfinite(rank_[1, j]))),
    "rapid_rank": [
        None if not np.isfinite(rank_[1, j]) else int(rank_[1, j])
        for j in range(len(COLS))
    ],
}

S.save(fig, os.path.join(D.OUT, "Fig6"))
LR.finish("Fig6")
D.record("fig6", nums)
print("done Fig6")
