"""Extended Data Fig. 8 | Library-global yield comparison, effective sequencing-depth recovery, memory scaling and 15-task benchmark sensitivity (panels a–e).
a, Library-global NB-Lib yield error comparison (per-cell detected-gene error & gene-resolved Delta UMI 1 - r across 8 10x datasets and 13 physical resequencing steps when extrapolating from 10% reads).
b, Effective raw sequencing-depth multiplier matching 5%-FDR DE recall across 8 10x datasets at 25% and 10% reads.
c, Full-transcriptome memory scalability (5,000 -> 100,000 cells x 15,000 expressed genes): peak allocated GPU memory and host resident RAM alongside scVI, Sanity, MAGIC and ALRA.
d, Candid runtime and memory comparison on PBMC 60k (39,449 cells, 2,000 variable genes & 15,000 expressed genes) across lightweight, probabilistic and foundation-model workflows.
e, 15-task summary benchmark leave-one-task-out jackknife and subsampling-vs-physical/cohort (8 vs 7) split sensitivity across both 15-task mean rank (1 = best) and min-max normalized score (1 = best).
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, rankdata
import rapid_style as S
import rapid_data as D
import astra_panels as LR
import addon_panels as K

S.setup()

nav = D.load("B_*/wave0_directions/dir1_budget_navigation.csv")
t1_real = D.load_p10("tables/p10_track1_yield_all_samples.csv")
scal = D.load_p14("p15_scalability_100k_15kgenes_parallel_ztnb.csv")
rt_fair = D.load_p14("p15_runtime_2k_and_15k_fair.csv")
rs_de = D.load_p14("p15_readsplit_de_all3depths_8lib.csv")


def load_15task_scoreboard():
    """Compute exact 15-task benchmark scoreboard aligned with P15 fair CITE-seq M=10 and 12,241-gene smRNA FISH tables."""
    e1_fair = D.load_p8("e1_e2_fairde/p8_e1_fair_de_8lib.csv")
    cxz = D.load_np("E_*/P6_figs/coexpr.npz")
    cite_m10 = D.load_p14("p15_cite_cd14_cd16_m10.csv").set_index("method")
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
    cal_e = D.load("B_*/wave0_directions/dir2_credible_zeros_calibration.csv")
    pd_gate_e = D.load_p8("e6_e7_realworld/pd_unified/gse148434_internal_downsampling_gate.csv")

    PUB = [m for m in S.PUBLISHED if m != "Sanity-MI"]
    ROWS = [("Raw_Y", "Raw counts"), ("RAPID-Self", "RAPID")] + [(m, m) for m in PUB]
    DISJ_KEY = {
        "Raw_Y": "Raw + Welch t", "RAPID-Self": "RAPID (MI-10 Welch)",
        "SAVER": "SAVER (Point-Mean Welch)", "scVI": "scVI (Point-Mean Welch)", "Sanity": "Sanity (Point-Mean Welch)",
    }
    SIM_KEY = {"Raw_Y": "Raw_RunB", "RAPID-Self": "RAPID-Dict"}
    P10_KEY = {"Raw_Y": "Raw Shallow A", "RAPID-Self": "RAPID"}
    DENOVO_KEY = {
        "Raw_Y": "Raw_Y (Scanpy Leiden + Wilcoxon)", "RAPID-Self": "RAPID (PostMean Count -> Leiden + MI-10 Welch)",
        "SAVER": "SAVER (Estimate -> Leiden + Welch)", "scVI": "scVI-R0 (Latent z -> Leiden + Native-DE)",
        "scFoundation": "scFoundation (Leiden + Welch)", "scPRINT": "scPRINT (Leiden + Welch)",
        "Sanity": "Sanity (Mean -> Leiden + Welch)", "MAGIC": "MAGIC (Leiden + Welch)",
        "DCA": "DCA (Leiden + Welch)", "ALRA": "ALRA (Leiden + Welch)", "RECODE": "RECODE (Leiden + Welch)",
        "scImpute": "scImpute (Leiden + Welch)", "AutoClass": "AutoClass (Leiden + Welch)",
        "DeepImpute": "DeepImpute (Leiden + Welch)",
    }
    CAL_KEY_E = {
        "Raw_Y": "Naive Gene-Cell Rate", "RAPID-Self": "RAPID-CredibleZero (Exact Calibrated)",
        "SAVER": "SAVER (Poisson Exp(-lambda))", "Sanity": "Sanity (Exp(-lambda))",
        "scVI": "scVI (Exp(-lambda))", "DCA": "DCA (Exp(-lambda))", "MAGIC": "MAGIC (Exp(-lambda))",
        "ALRA": "ALRA (Exp(-lambda))", "RECODE": "RECODE (Exp(-lambda))", "AutoClass": "AutoClass (Exp(-lambda))",
        "DeepImpute": "DeepImpute (Exp(-lambda))", "scImpute": "scImpute (Exp(-lambda))",
        "scPRINT": "scPRINT (Exp(-lambda))", "scFoundation": "scFoundation (Exp(-lambda))",
    }
    c10_sim = p11_crps[np.isclose(p11_crps.p, 0.10)].groupby("method")[["crps_sext_Q1", "crps_sext_Q2", "crps_sext_Q3", "crps_sext_Q4"]].mean().mean(axis=1)
    disj10_fair = e1_fair[np.isclose(e1_fair.p, 0.10)].groupby("method").disjoint_rec_fdr05_Tq.mean()
    denovo_g = e2b[e2b.p == 0.10].groupby("pipeline").disjoint_rec_fdr05_Tq.mean()
    cr_ko = cr_sum[cr_sum.design == "KO_low_NT_deep"].set_index("method")["rec_fdr05_Tq"].to_dict()
    cr_ko["RAPID-Self"] = float(cr14_f[(cr14_f.design == "KO_low_NT_deep") & (cr14_f.panel == "Shared_2000_HVG") & (cr14_f.method == "RAPID_LaneAware_JointPrior+BootRg (Known-p, CountDraws)") & (cr14_f.test_engine == "welch")]["rec_fdr05_Tq"].iloc[0])
    cr_ko["Raw_Y"] = float(cr14_f[(cr14_f.design == "KO_low_NT_deep") & (cr14_f.panel == "Shared_2000_HVG") & (cr14_f.method == "Raw_Y") & (cr14_f.test_engine == "welch")]["rec_fdr05_Tq"].iloc[0])
    vis_rec = vis_de[np.isclose(vis_de.p, 0.10)].set_index("method")["disj_de_rec_fdr05"]
    pv_ex_e = t2_expr.pivot_table(index="method", columns="cohort", values="crps_delta_new_best")
    pv_de_e = t2_de[t2_de.kind == "CellType_DE_vs_HeldOut_B"].pivot_table(index="method", columns="cohort", values="recall_at_fdr05")
    ss2_e = ortho_e[(ortho_e["eval_type"] == "CrossChemistry_DE_vs_SmartSeq2") & (~ortho_e["method"].str.contains("Upper Bound"))].groupby("method")["auprc"].mean()
    simg = sim[sim.regime == "Shallow_RunB_p0.10"].groupby("method").rec_fdr05_Tq.mean()
    pd_g = pd14_f[(pd14_f.spike_fold == 1.5) & (pd14_f.analysis_scope == "Pooled_MixedLineage_OriginalAudit")].set_index("method")["actual_fdr_q05"] * 100.0
    cal_med_e = cal_e.groupby("method").ece_10bin.median()
    pd_6lin_e = pd_gate_e[(pd_gate_e.stratum == "All") & np.isclose(pd_gate_e.p, 0.10)].groupby("method").rec_fdr05_Tq.mean()

    def get_smfish_ks(m):
        mk15 = {"Raw_Y": "Raw Drop-seq", "RAPID-Self": "RAPID-Dict (calibrated 60-stratum tau_s)", "scVI": "scVI (mean)"}.get(m, m)
        if mk15 in p15_fish_e.index:
            return float(p15_fish_e.loc[mk15, "ks_mean_15genes"])
        mk13 = {"Raw_Y": "Raw Drop-seq", "RAPID-Self": "RAPID-Dict"}.get(m, m)
        return float(p13_fish_e.loc[mk13, "ks_mean_15genes"]) if mk13 in p13_fish_e.index else np.nan

    COLS = [
        ("Count_CRPS (Lower is Better)", lambda m: float(c10_sim.get("RAPID" if m == "RAPID-Self" else m, np.nan))),
        ("Disjoint_DE_Recall_5pctFDR (Higher is Better)", lambda m: float(disj10_fair.get(DISJ_KEY.get(m, m), np.nan))),
        ("De_Novo_DE_Recall_5pctFDR (Higher is Better)", lambda m: float(denovo_g.get(DENOVO_KEY.get(m, m), np.nan))),
        ("Spurious_Null_Corr_Pct (Lower is Better)", lambda m: float((np.abs(cxz["null_" + m][np.isfinite(cxz["null_" + m])]) > 0.2).mean() * 100)),
        ("Pi0_Calib_ECE_Pct (Lower is Better)", lambda m: float(cal_med_e.loc[CAL_KEY_E.get(m, m)] * 100.0)),
        ("False_CD14_CD16_DoublePos_Pct (Lower is Better)", lambda m: float(cite_m10.loc[m, "abs_dp_err_pct"])),
        ("CRISPRi_RAB1A_DE_Recall_5pctFDR (Higher is Better)", lambda m: float(cr_ko.get(m, np.nan))),
        ("Visium_14Domain_DE_Recall_5pctFDR (Higher is Better)", lambda m: float(vis_rec.get("RAPID" if m == "RAPID-Self" else m, np.nan))),
        ("Reseq_New_UMI_CRPS (Lower is Better)", lambda m: float(pv_ex_e.loc[P10_KEY.get(m, m), ["1A_Human_PBMC2_10x", "2_Human_PBMC2_DropSeq_3Round"]].mean())),
        ("Reseq_RunB_DE_Recall_5pctFDR (Higher is Better)", lambda m: float(pv_de_e.loc[P10_KEY.get(m, m), ["1A_Human_PBMC2_10x", "2_Human_PBMC2_DropSeq_3Round"]].mean())),
        ("Melanoma_smFISH_KS_Error (Lower is Better)", get_smfish_ks),
        ("Matched_SmartSeq2_DE_AUPRC (Higher is Better)", lambda m: float(ss2_e.get(P10_KEY.get(m, m), np.nan))),
        ("CrossSeq_Illumina_Ultima_DE_Recall (Higher is Better)", lambda m: float(simg.get(SIM_KEY.get(m, m), np.nan))),
        ("PD_Cohort_Empirical_FDR_Pct (Lower is Better)", lambda m: float(pd_g.loc[{"Raw_Y": "Raw_Y (Unimputed)", "RAPID-Self": "RAPID"}.get(m, m)])),
        ("PD_6Lineage_DE_Recall_5pctFDR (Higher is Better)", lambda m: float(pd_6lin_e.loc["RAPID" if m == "RAPID-Self" else m])),
    ]
    out = []
    for mk, ml in ROWS:
        rd = {"Workflow": ml}
        for cname, fn in COLS:
            rd[cname] = fn(mk)
        out.append(rd)
    return pd.DataFrame(out)


W_MM, H_MM = 180.0, 235.0
fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM))


def ax_mm(l_mm, t_mm, w_mm, h_mm):
    return fig.add_axes([l_mm / W_MM, (H_MM - t_mm - h_mm) / H_MM, w_mm / W_MM, h_mm / H_MM])


nums = {"panels": ["a", "b", "c", "d", "e"]}

# ==============================================================================
# Row 1 (a, b): Library-global NB-Lib yield comparison (a) & Effective raw depth multiplier (b)
# ==============================================================================
NAV = {
    "RAPID-BudgetNav (S-ext + Posterior)": ("RAPID", S.C_SELF),
    "NB-Lib (Global ZTNB)": ("Global ZTNB", S.method_color("NB-Lib")),
    "Good-Turing / Preseq Extrapolation": ("Good–Turing", S.method_color("Good-Turing")),
    "Linear / Proportional Scaling": ("Linear", S.C_RAW),
}
targets = [0.25, 0.5, 1.0]

# Panel a: Per-cell detected-gene relative error vs library-global NB-Lib and Good-Turing
ax_a1 = ax_mm(14.0, 8.5, 72.5, 33.5)
nav["det_abs_pct"] = (nav.pred_detected_genes_per_cell / nav.true_detected_genes_per_cell - 1.0).abs() * 100.0
t1_real["det_abs_pct"] = t1_real["detected_genes_rel_err"].abs() * 100.0

long_errors = K.budget("genes")
for k4, (m, (lab, c)) in enumerate(NAV.items()):
    pv_d = nav[nav.method == m].pivot_table(index="library", columns="target_p", values="det_abs_pct", aggfunc="mean")[targets]
    for i_, t_ in enumerate(targets):
        S.box(ax_a1, i_ + (k4 - 1.5) * 0.20, pv_d[t_].to_numpy(), c, width=0.20, log=True, point_size=2.4, seed=10 + k4)
    rv = t1_real[t1_real["method"] == m]["det_abs_pct"].to_numpy()
    S.box(ax_a1, 3.15 + (k4 - 1.5) * 0.20, rv, c, width=0.20, log=True, point_size=2.4, seed=30 + k4)
    lv = long_errors[lab.replace("–", "-")]["values_pct"]
    S.box(ax_a1, 4.30 + (k4 - 1.5) * 0.20, lv, c, width=0.20, log=True, point_size=2.4, seed=50+k4)

for i_, t_ in enumerate(targets):
    r_arr = nav[(nav.method == "RAPID-BudgetNav (S-ext + Posterior)") & (nav.target_p == t_)].sort_values("library").det_abs_pct.to_numpy()
    n_arr = nav[(nav.method == "NB-Lib (Global ZTNB)") & (nav.target_p == t_)].sort_values("library").det_abs_pct.to_numpy()
    pw = float(wilcoxon(r_arr, n_arr).pvalue)
    nums[f"det_wilcoxon_p_{t_}"] = round(pw, 5)
    if pw < 0.05:
        y_top_s = max(float(r_arr.max()), float(n_arr.max())) * 1.25
        ax_a1.text(i_ - 0.20, y_top_s, S.p_stars(pw), ha="center", va="bottom", fontsize=S.FS_TICK, color=S.C_LABEL)

r_lr = np.asarray(long_errors["RAPID"]["values_pct"], float)
n_lr = np.asarray(long_errors["Global ZTNB"]["values_pct"], float)
nums["det_wins_longread_14steps"] = int((r_lr < n_lr).sum())

ax_a1.axvline(2.55, color="#B8C0C8", lw=0.6, ls="--", zorder=1)
ax_a1.axvline(3.72, color="#B8C0C8", lw=0.55, ls="--", zorder=1)
ax_a1.set_yscale("log")
ax_a1.set_ylim(min(0.03, min(min(v["values_pct"]) for v in long_errors.values())*0.7), 1800.0)
ax_a1.set_yticks([0.1, 1, 10, 100, 1000])
ax_a1.set_yticklabels(["0.1", "1", "10", "100", "1k"])
ax_a1.minorticks_off()
ax_a1.set_xticks([0, 1, 2, 3.15, 4.30])
ax_a1.set_xticklabels(["25% reads", "50% reads", "100% reads", "13 reseq.", "14 LR\nreseq."], fontsize=S.FS_TICK)
ax_a1.tick_params(axis="y", labelsize=S.FS_TICK)
ax_a1.set_xlim(-0.55, 4.87)
ax_a1.set_xlabel("Target depth / resequencing", fontsize=S.FS_AXIS, labelpad=1.5)
ax_a1.set_ylabel("|Error|, genes / cell (%)", fontsize=S.FS_AXIS)
lg_a1 = ax_a1.legend(handles=[S.box_handle(c, lab) for lab, c in NAV.values()], loc="upper left", ncol=2,
                     fontsize=S.FS_LEGEND, handlelength=0.85, handletextpad=0.28, columnspacing=0.65, labelspacing=0.36, frameon=False)
for t_ in lg_a1.get_texts():
    t_.set_color(S.C_LABEL)
    if S.is_rapid(t_.get_text()):
        t_.set_fontweight("bold")
S.panel_label(fig, ax_a1, "a", dx=-0.060, dy=0.02)

nav["one_minus_r"] = (1.0 - nav["delta_umi_pearson_r"]).clip(lower=1e-5) * 100.0
t1_real["one_minus_r"] = (1.0 - t1_real["delta_umi_pearson_r"]).clip(lower=1e-5) * 100.0

nums["nblib_yield_summary"] = {
    lab: {
        "sim_det_err_median_pct": round(float(nav[nav.method == m]["det_abs_pct"].dropna().median()), 3) if nav[nav.method == m]["det_abs_pct"].notna().any() else None,
        "real13_det_err_median_pct": round(float(t1_real[t1_real.method == m]["det_abs_pct"].dropna().median()), 3) if t1_real[t1_real.method == m]["det_abs_pct"].notna().any() else None,
        "real13_gene_1_minus_r_median_pct": round(float(t1_real[t1_real.method == m]["one_minus_r"].dropna().median()), 4) if t1_real[t1_real.method == m]["one_minus_r"].notna().any() else None,
    }
    for m, (lab, _) in NAV.items()
}

# Panel d: Non-overlapping read-split effective raw sequencing-depth multiplier at 25% and 10% reads
ax_b1 = ax_mm(103.5, 59.5, 73.5, 35.0)
C_METH_6 = [
    ("RAPID-Self", "RAPID", S.C_SELF),
    ("scImpute", "scImpute", S.method_color("scImpute")),
    ("MAGIC", "MAGIC", S.method_color("MAGIC")),
    ("SAVER", "SAVER", S.method_color("SAVER")),
    ("scVI", "scVI", S.method_color("scVI")),
    ("scFoundation", "scFound.*", S.method_color("scFoundation")),
]
PS_6 = [0.25, 0.10]
bw_6c = 0.132
eff_depth_nums = {}
for i_c, p_c in enumerate(PS_6):
    mult_by_m = {}
    for j_c, (m_k, m_lab, m_col) in enumerate(C_METH_6):
        sub_rs = rs_de[np.isclose(rs_de["p"], p_c) & (rs_de["method"] == m_k)].sort_values("library")
        vals_m = sub_rs["eff_depth_multiplier"].dropna().to_numpy(dtype=float)
        mult_by_m[m_k] = vals_m
        xpos_c = i_c + (j_c - 2.5) * bw_6c
        S.box(ax_b1, xpos_c, vals_m, m_col, width=bw_6c * 0.85, show_points=True, point_size=2.6, seed=40 + i_c * 6 + j_c)
        eff_depth_nums[f"{m_lab}|{int(round(p_c * 100))}%_reads"] = {
            "n_libraries": int(len(vals_m)),
            "mean": round(float(vals_m.mean()), 4),
            "median": round(float(np.median(vals_m)), 4),
            "min": round(float(vals_m.min()), 4),
            "max": round(float(vals_m.max()), 4),
        }
    pw_c6 = float(wilcoxon(mult_by_m["RAPID-Self"] - mult_by_m["scImpute"]).pvalue)
    eff_depth_nums[f"wilcoxon_{int(round(p_c * 100))}pct_reads"] = round(pw_c6, 6)
    y_max_r = float(mult_by_m["RAPID-Self"].max())
    if pw_c6 < 0.05:
        S.sig_bracket(ax_b1, i_c - 2.5 * bw_6c, i_c - 1.5 * bw_6c, y_max_r + 0.18, pw_c6, h=0.09, fontsize=S.FS_TICK)
S.ref_line(ax_b1, y=1.0, color=S.C_RAW)
ax_b1.set_xticks([0, 1])
ax_b1.set_xticklabels(["25% reads", "10% reads"], fontsize=S.FS_TICK)
ax_b1.tick_params(axis="y", labelsize=S.FS_TICK)
ax_b1.set_xlabel("Read fraction (*n = 6 human)", fontsize=S.FS_AXIS)
ax_b1.set_ylabel("Effective raw depth (×)", fontsize=S.FS_AXIS)
ax_b1.set_ylim(0.0, 6.8)
ax_b1.set_yticks([0, 2, 4, 6])
ax_b1.set_xlim(-0.52, 1.52)
lg_c6 = ax_b1.legend(handles=[S.box_handle(c, lab) for _, lab, c in C_METH_6], loc="upper left",
                     ncol=2, fontsize=S.FS_LEGEND, handlelength=0.80, handletextpad=0.25, columnspacing=0.42, labelspacing=0.36)
for t_ in lg_c6.get_texts():
    t_.set_color(S.C_LABEL)
    t_.set_fontweight("bold" if S.is_rapid(t_.get_text()) else "normal")
S.panel_label(fig, ax_b1, "d", dx=-0.055, dy=0.02)
nums["effective_depth_multiplier"] = eff_depth_nums


# ==============================================================================
# Row 2 (c, d): 5k -> 100k x 15,000 Peak Memory Scaling (c) & Candid PBMC 60k Runtime/Memory (d)
# ==============================================================================
sc15 = scal[(scal["n_genes"] == 15000) & scal["total_wall_min"].notna()].copy()

SC15_SPECS = [
    ("RAPID (MLP)", "RAPID (15k)", S.C_SELF, "-", "o", 1.45),
    ("scVI", "scVI (15k)", S.method_color("scVI"), "-", "o", 1.00),
    ("Sanity (14 CPU threads)", "Sanity (14 thr.)", S.method_color("Sanity"), "--", "o", 0.95),
    ("MAGIC", "MAGIC (15k)", S.method_color("MAGIC"), "-", "o", 0.90),
    ("ALRA", "ALRA (15k)", S.method_color("ALRA"), "-", "o", 0.90),
]

ax_c = ax_mm(13.0, 110.0, 52.5, 42.0)

scal_15k_rec = {}
for mk_c, lbl_c, col_c, ls_c, mkr_c, lw_c in SC15_SPECS:
    sub_c = sc15[sc15["method"] == mk_c].sort_values("n_cells")
    if len(sub_c) == 0:
        continue
    xs_n = sub_c["n_cells"].to_numpy(dtype=float) / 1000.0
    is_r = mk_c.startswith("RAPID")

    ys_rss = sub_c["peak_rss_gib"].to_numpy(dtype=float)
    if is_r:
        ys_gpu = sub_c["peak_gpu_alloc_gib"].to_numpy(dtype=float)
        ax_c.plot(xs_n, ys_gpu, color=S.C_SELF, ls="-", marker="o", ms=3.8, lw=1.50,
                  zorder=6, label="RAPID GPU")
    ax_c.plot(xs_n, ys_rss, color=col_c, ls="--" if is_r else ls_c, marker=mkr_c,
              mfc="white" if is_r else col_c, mec=col_c, mew=0.8 if is_r else 0,
              ms=3.2 if is_r else 2.7, lw=1.10 if is_r else 0.90,
              zorder=4 if is_r else 3, label="RAPID RAM" if is_r else f"{lbl_c.split()[0]} RAM")
    if mk_c == "ALRA":
        ax_c.plot([xs_n[-1]], [ys_rss[-1]], marker="x", ms=4.2, mew=0.90, color=col_c, zorder=4.2)

    scal_15k_rec[lbl_c] = {
        int(r.n_cells): {
            "wall_min": round(float(r.total_wall_min), 3),
            "wall_sec": round(float(r.total_wall_sec), 2),
            "count_only_wall_min": round(float(r.count_only_wall_min), 3) if pd.notna(r.count_only_wall_min) else None,
            "count_only_wall_sec": round(float(r.count_only_wall_sec), 2) if pd.notna(r.count_only_wall_sec) else None,
            "peak_gpu_alloc_gib": round(float(r.peak_gpu_alloc_gib), 3),
            "peak_rss_gib": round(float(r.peak_rss_gib), 3),
            "stream_de_sec": round(float(r.stream_infer_pm_mi10de_sec), 2),
        }
        for r in sub_c.itertuples()
    }

ax_c.set_xscale("log")
ax_c.set_xlim(4.0, 125.0)
ax_c.set_xticks([5, 10, 25, 50, 100])
ax_c.set_xticklabels(["5k", "10k", "25k", "50k", "100k"], fontsize=S.FS_TICK)
ax_c.minorticks_off()
ax_c.set_ylim(0.0, 49.0)
ax_c.set_yticks([0, 10, 20, 30, 40])
ax_c.tick_params(axis="y", labelsize=S.FS_TICK)
ax_c.set_xlabel("Cells processed (× 15,000 genes)", fontsize=S.FS_AXIS)
ax_c.set_ylabel("Peak GPU memory / host RAM (GiB)", fontsize=S.FS_AXIS)
lg_c = ax_c.legend(loc="upper left", ncol=2, fontsize=S.FS_LEGEND, frameon=False, handlelength=1.0,
                   handletextpad=0.25, columnspacing=0.45, labelspacing=0.36)
for tc in lg_c.get_texts():
    tc.set_color(S.C_LABEL)
    if "RAPID GPU" in tc.get_text():
        tc.set_fontweight("bold")
S.panel_label(fig, ax_c, "e", dx=-0.060, dy=0.02)
nums["scalability_100k_15k_curves"] = scal_15k_rec

# Panel f: Uncontended runtime & peak memory on all 39,449 PBMC 60k cells (two linked horizontal bar subplots)
ax_d1 = ax_mm(102.5, 110.0, 36.5, 42.0)
ax_d2 = ax_mm(142.5, 110.0, 34.5, 42.0)

r_rap15 = sc15[(sc15["method"] == "RAPID (MLP)") & (sc15["n_cells"] == 39449)].iloc[0]
r_scvi15 = sc15[(sc15["method"] == "scVI") & (sc15["n_cells"] == 39449)].iloc[0]
r_mag15 = sc15[(sc15["method"] == "MAGIC") & (sc15["n_cells"] == 39449)].iloc[0]
r_san15 = sc15[(sc15["method"] == "Sanity (14 CPU threads)") & (sc15["n_cells"] == 39449)].iloc[0]

rt_2k_60k = rt_fair[(rt_fair["section"] == "2k_hvg_per_library_p010") & (rt_fair["library"] == "pbmc60k_hashing_gemx")].set_index("method")
rt_10k_med = rt_fair[rt_fair["section"] == "fig6c_median_10k_cells_2k_hvg"].set_index("method")

D_CANDID = [
    ("ALRA (2k HVGs)", float(rt_2k_60k.loc["ALRA", "total_wall_sec"]),
     float(rt_2k_60k.loc["ALRA", "peak_rss_gib"]), float(rt_2k_60k.loc["ALRA", "peak_gpu_gib"]),
     "51.9 s (6.2G RAM; OOM >46G at 15k)", S.method_color("ALRA"), False),
    ("scPRINT (2k HVGs)", float(rt_2k_60k.loc["scPRINT", "total_wall_sec"]),
     float(rt_2k_60k.loc["scPRINT", "peak_rss_gib"]), float(rt_2k_60k.loc["scPRINT", "peak_gpu_gib"]),
     "2.1 min (3.9G GPU; >60m, 39.4G GPU at 15k)", S.method_color("scPRINT"), False),
    ("MAGIC (15k genes)", float(r_mag15["total_wall_sec"]),
     float(r_mag15["peak_rss_gib"]), float(r_mag15["peak_gpu_alloc_gib"]),
     "2.4 min (17.9G RAM)", S.method_color("MAGIC"), False),
    ("RAPID (count-only, 15k)", float(r_rap15["count_only_wall_sec"]),
     float(r_rap15["peak_rss_gib"]), float(r_rap15["peak_gpu_alloc_gib"]),
     "4.1 min (6.9G GPU, 7.5G RAM)", S.C_DICT, True),
    ("RAPID (15k genes)", float(r_rap15["total_wall_sec"]),
     float(r_rap15["peak_rss_gib"]), float(r_rap15["peak_gpu_alloc_gib"]),
     "4.3 min (6.9G GPU, 7.5G RAM)", S.C_SELF, True),
    ("DCA (2k HVGs)", float(rt_2k_60k.loc["DCA", "total_wall_sec"]),
     float(rt_2k_60k.loc["DCA", "peak_rss_gib"]), float(rt_2k_60k.loc["DCA", "peak_gpu_gib"]),
     "5.1 min (0.8G GPU, 3.4G RAM)", S.method_color("DCA"), False),
    ("scVI (15k genes)", float(r_scvi15["total_wall_sec"]),
     float(r_scvi15["peak_rss_gib"]), float(r_scvi15["peak_gpu_alloc_gib"]),
     "5.9 min (0.5G GPU, 3.1G RAM)", S.method_color("scVI"), False),
    ("Sanity (15k genes)", float(r_san15["total_wall_sec"]),
     float(r_san15["peak_rss_gib"]), float(r_san15["peak_gpu_alloc_gib"]),
     "16.0 min (14 CPU thr., 0.07G RAM)", S.method_color("Sanity"), False),
    ("scFoundation (19.3k genes)", float(rt_2k_60k.loc["scFoundation", "total_wall_sec"]),
     float(rt_2k_60k.loc["scFoundation", "peak_rss_gib"]), float(rt_2k_60k.loc["scFoundation", "peak_gpu_gib"]),
     "24.4 min (42.7G GPU)", S.method_color("scFoundation"), False),
    ("SAVER (2k HVGs)", float(rt_2k_60k.loc["SAVER", "total_wall_sec"]),
     float(rt_2k_60k.loc["SAVER", "peak_rss_gib"]), float(rt_2k_60k.loc["SAVER", "peak_gpu_gib"]),
     "88.4 min (53.9G RAM)", S.method_color("SAVER"), False),
]

C_HOST_RAM = "#8C959F"
C_GPU_MEM = "#2E8B75"
pbmc60k_rec = {}
for yi, (lbl_d, sec_d, rss_d, gpu_d, mem_txt, col_d, is_rap) in enumerate(D_CANDID):
    ax_d1.barh(yi, sec_d, height=0.66, color=S._mix(col_d, "white", 0.06 if is_rap else 0.18),
               edgecolor=S.stroke_color(col_d, 0.42), lw=0.45, zorder=2)
    if np.isfinite(rss_d) and rss_d > 0:
        ax_d2.barh(yi - 0.16, rss_d, height=0.31, color=S._mix(C_HOST_RAM, "white", 0.12),
                   edgecolor=S.stroke_color(C_HOST_RAM, 0.42), lw=0.40, zorder=2)
    if np.isfinite(gpu_d) and gpu_d > 0:
        ax_d2.barh(yi + 0.16, gpu_d, height=0.31, color=S._mix(C_GPU_MEM, "white", 0.10),
                   edgecolor=S.stroke_color(C_GPU_MEM, 0.42), lw=0.40, zorder=3)
    pbmc60k_rec[lbl_d] = {"wall_sec": round(sec_d, 2), "wall_min": round(sec_d / 60.0, 2), "note": mem_txt}

S.ref_line(ax_d1, x=60.0, color=S.C_REF, lw=0.55)
S.ref_line(ax_d1, x=600.0, color=S.C_REF, lw=0.55)
ax_d1.set_xscale("log")
ax_d1.set_xlim(10.0, 8200.0)
ax_d1.set_xticks([10, 60, 600, 3600])
ax_d1.set_xticklabels(["10 s", "1 min", "10 min", "1 h"], fontsize=S.FS_TICK)
ax_d1.minorticks_off()
ax_d1.set_yticks(range(len(D_CANDID)))
ax_d1.set_yticklabels([x[0] for x in D_CANDID], fontsize=S.FS_TICK)
for tl, (*_, is_rap) in zip(ax_d1.get_yticklabels(), D_CANDID):
    tl.set_color(S.C_LABEL)
    if is_rap:
        tl.set_fontweight("bold")
ax_d1.invert_yaxis()
ax_d1.tick_params(axis="y", length=0, pad=1.2)
ax_d1.set_xlabel("Wall time on PBMC 60k", fontsize=S.FS_AXIS)
S.panel_label(fig, ax_d1, "f", dx=-0.195, dy=0.02)

ax_d2.set_xscale("symlog", linthresh=1.0)
ax_d2.set_xlim(0.0, 72.0)
ax_d2.set_xticks([0, 1, 10, 50])
ax_d2.set_xticklabels(["0", "1", "10", "50"], fontsize=S.FS_TICK)
ax_d2.minorticks_off()
ax_d2.set_yticks(range(len(D_CANDID)))
ax_d2.set_yticklabels([])
ax_d2.invert_yaxis()
ax_d2.tick_params(axis="y", length=0)
ax_d2.set_xlabel("Peak memory (GiB)", fontsize=S.FS_AXIS)
ax_d2.legend(handles=[
    mpl.patches.Patch(facecolor=S._mix(C_HOST_RAM, "white", 0.12), edgecolor=S.stroke_color(C_HOST_RAM, 0.42), lw=0.40, label="Host RAM"),
    mpl.patches.Patch(facecolor=S._mix(C_GPU_MEM, "white", 0.10), edgecolor=S.stroke_color(C_GPU_MEM, 0.42), lw=0.40, label="GPU memory"),
], loc="lower right", bbox_to_anchor=(1.02, 1.015), ncol=2, columnspacing=0.9, fontsize=S.FS_LEGEND, frameon=False,
   handlelength=0.85, handletextpad=0.25, labelspacing=0.36, borderaxespad=0.15)
nums["pbmc60k_candid_runtime_memory"] = pbmc60k_rec
nums["median_10k_cells_2k_hvg_fair"] = {
    m_r: {
        "wall_sec": round(float(r_m.total_wall_sec), 2),
        "wall_min": round(float(r_m.total_wall_min), 3),
        "count_only_wall_sec": round(float(r_m.count_only_wall_sec), 2) if pd.notna(r_m.count_only_wall_sec) else None,
        "m10_draws_wall_sec": round(float(r_m.total_wall_m10_draws_est_sec), 2) if pd.notna(r_m.total_wall_m10_draws_est_sec) else None,
    }
    for m_r, r_m in rt_10k_med.iterrows()
}


# ==============================================================================
# Row 3 (e): 15-Task Scoreboard Leave-One-Task-Out & Subsampling-vs-Physical/Cohort Split Audit
# ==============================================================================
f6_df = load_15task_scoreboard()
task_cols = [
    c for c in f6_df.columns
    if c not in ("Workflow", "Mean_Rank", "Mean Column Rank (Lower is Better)", "Average")
    and ("Higher is Better" in c or "Lower is Better" in c)
]
assert len(task_cols) == 15, f"Expected strictly 15 benchmark task columns, got {len(task_cols)}: {task_cols}"

raw_M = f6_df[task_cols].to_numpy(dtype=float)
n_wf = len(f6_df)
RK_m = np.zeros_like(raw_M)
SC_m = np.zeros_like(raw_M)

for j, cname in enumerate(task_cols):
    hi = "Higher is Better" in cname
    v = raw_M[:, j]
    RK_m[:, j] = rankdata(-v if hi else v, method="min")
    rng_v = v.max() - v.min()
    SC_m[:, j] = ((v - v.min()) if hi else (v.max() - v)) / (rng_v if rng_v > 0 else 1.0)

mean_rk = RK_m.mean(axis=1)
ord_e = np.argsort(mean_rk, kind="mergesort")
wfs = [f6_df["Workflow"].iloc[i] for i in ord_e]
RK_m = RK_m[ord_e]
SC_m = SC_m[ord_e]

full_rk = RK_m.mean(axis=1)
sim8_rk = RK_m[:, :8].mean(axis=1)
real7_rk = RK_m[:, 8:].mean(axis=1)
loo_rk_min = np.array([min(np.delete(RK_m, j, axis=1).mean(axis=1)[i] for j in range(15)) for i in range(n_wf)])
loo_rk_max = np.array([max(np.delete(RK_m, j, axis=1).mean(axis=1)[i] for j in range(15)) for i in range(n_wf)])

full_sc = SC_m.mean(axis=1)
sim8_sc = SC_m[:, :8].mean(axis=1)
real7_sc = SC_m[:, 8:].mean(axis=1)
loo_sc_min = np.array([min(np.delete(SC_m, j, axis=1).mean(axis=1)[i] for j in range(15)) for i in range(n_wf)])
loo_sc_max = np.array([max(np.delete(SC_m, j, axis=1).mean(axis=1)[i] for j in range(15)) for i in range(n_wf)])

assert (
    wfs[0] == "RAPID"
    and round(float(full_rk[0]), 2) == 1.00
    and round(float(sim8_rk[0]), 2) == 1.00
    and round(float(real7_rk[0]), 2) == 1.00
    and round(float(full_sc[0]), 2) == 1.00
)

yw = np.arange(n_wf)

# Panel e left: Mean rank across 15 tasks (1 = best, matching Fig. 6e)
ax_e1 = ax_mm(22.5, 166.0, 71.0, 60.0)
for idx_w, w in enumerate(wfs):
    is_r_w = (w == "RAPID")
    ax_e1.barh(idx_w, full_rk[idx_w], height=0.64,
               color=S.C_SELF if is_r_w else "#D5DCE2",
               edgecolor=S.stroke_color(S.C_SELF, 0.42) if is_r_w else "#8C959F",
               lw=0.45, label="All 15 tasks mean" if idx_w == 1 else None)
ax_e1.errorbar(full_rk, yw, xerr=[full_rk - loo_rk_min, loo_rk_max - full_rk],
               fmt="none", ecolor=S.C_LABEL, elinewidth=0.65, capsize=1.4,
               label="LOO min–max (14 tasks)")
ax_e1.scatter(sim8_rk, yw - 0.14, s=14, color="#2E8B75", marker="o", edgecolor="white", lw=0.35, zorder=4,
              label="8 subsampling tasks")
ax_e1.scatter(real7_rk, yw + 0.14, s=14, color="#7A4D8B", marker="D", edgecolor="white", lw=0.35, zorder=4,
              label="7 physical / cohort tasks")

ax_e1.set_yticks(yw)
ax_e1.set_yticklabels(wfs, fontsize=S.FS_TICK)
for tl in ax_e1.get_yticklabels():
    tl.set_color(S.C_LABEL)
ax_e1.get_yticklabels()[0].set_fontweight("bold")
ax_e1.set_ylim(n_wf - 0.4, -0.6)
ax_e1.set_xlim(0.0, 14.8)
ax_e1.set_xticks([1, 4, 7, 10, 14])
ax_e1.tick_params(axis="x", labelsize=S.FS_TICK)
ax_e1.tick_params(axis="y", length=0)
ax_e1.set_xlabel("15-task mean rank (1 = best)", fontsize=S.FS_AXIS)
ax_e1.legend(loc="upper right", fontsize=S.FS_LEGEND, frameon=False,
             labelspacing=0.36, handletextpad=0.28)
S.panel_label(fig, ax_e1, "g", dx=-0.115, dy=0.015)

# Panel g right: Min-max normalized score across the exact same 15 tasks (1 = best)
ax_e2 = ax_mm(104.5, 166.0, 72.5, 60.0)
for idx_w, w in enumerate(wfs):
    is_r_w = (w == "RAPID")
    ax_e2.barh(idx_w, full_sc[idx_w], height=0.64,
               color=S.C_SELF if is_r_w else "#D5DCE2",
               edgecolor=S.stroke_color(S.C_SELF, 0.42) if is_r_w else "#8C959F",
               lw=0.45)
ax_e2.errorbar(full_sc, yw, xerr=[full_sc - loo_sc_min, loo_sc_max - full_sc],
               fmt="none", ecolor=S.C_LABEL, elinewidth=0.65, capsize=1.4)
ax_e2.scatter(sim8_sc, yw - 0.14, s=14, color="#2E8B75", marker="o", edgecolor="white", lw=0.35, zorder=4)
ax_e2.scatter(real7_sc, yw + 0.14, s=14, color="#7A4D8B", marker="D", edgecolor="white", lw=0.35, zorder=4)

ax_e2.set_yticks(yw)
ax_e2.set_yticklabels([])
ax_e2.set_ylim(n_wf - 0.4, -0.6)
ax_e2.set_xlim(0.0, 1.05)
ax_e2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax_e2.tick_params(axis="x", labelsize=S.FS_TICK)
ax_e2.tick_params(axis="y", length=0)
ax_e2.set_xlabel("Min–max normalized score (1 = best)", fontsize=S.FS_AXIS)

nums["scoreboard_15task_sensitivity"] = {
    "n_tasks_strict": int(len(task_cols)),
    "task_columns": task_cols,
    "workflows": {
        wfs[i]: {
            "mean_rank_15": round(float(full_rk[i]), 4),
            "loo_rank_min": round(float(loo_rk_min[i]), 4),
            "loo_rank_max": round(float(loo_rk_max[i]), 4),
            "sim8_mean_rank": round(float(sim8_rk[i]), 4),
            "real7_mean_rank": round(float(real7_rk[i]), 4),
            "norm_score_15": round(float(full_sc[i]), 4),
            "loo_score_min": round(float(loo_sc_min[i]), 4),
            "loo_score_max": round(float(loo_sc_max[i]), 4),
            "sim8_norm_score": round(float(sim8_sc[i]), 4),
            "real7_norm_score": round(float(real7_sc[i]), 4),
        }
        for i in range(n_wf)
    },
}

nums["panels"] = list("abcdefg")
nums["long_read"] = dict(source=LR.source(), **K.navigation(fig, ax_mm))
S.save(fig, os.path.join(D.OUT, "EDFig8"))
LR.finish("EDFig8")
D.record("edfig8", nums)
print("done EDFig8")
