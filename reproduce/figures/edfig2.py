"""Extended Data Fig. 2 | Benchmarking and calibration of full-depth count recovery.
a, Normalized count CRPS comparing RAPID (gene-specific r_g), global-r_bar RAPID and y/r_g scaling across 2,000 HVGs (left) and Q1 low-r_g genes (right) over 8 10x libraries at 50%, 25% and 10% reads.
b, Normalized count CRPS comparing standalone reference-free RAPID against posterior multiple-imputation (MI) baselines across 8 10x datasets (10% reads, left) and 12 physically resequenced libraries (right).
c, Symmetric held-out 60-stratum temperature calibration (tau_s) across 8 10x libraries (10% reads): uncalibrated (tau = 1) versus calibrated (+tau_s) 95% CI coverage (left) and calibrated count CRPS (right).
d, Full-transcriptome (15,283–20,621 expressed genes, mean 17,343 genes) normalized count CRPS stratified by all expressed genes, 2,000 HVGs, 13.3k–18.6k non-HVGs and Q1 low-r_g genes (10% reads).
e, Normalized new-UMI CRPS across all HVGs and low-retention genes on two long-read platforms.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon
import rapid_style as S
import rapid_data as D
import astra_panels as LR

S.setup()

tr = D.load("A_*/stageB_training_read_ablation_multiseed.csv")
tr["arm"] = tr.training_inference_arm.str[:2]
abl = D.load("A_*/stageB_read_operator_ablation.csv")
abl["arm"] = abl.ablation_arm.str.split(" ").str[0].str.split("_").str[0]
e3 = D.load_p8("e3_e4_theory/p8_e3_mcv_noise2self_8lib.csv")
ref_free = D.load_p14("p15_edfig2c_fair_ref_free.csv")
k4_abl = D.load_p14("p15_k4_orthogonal_ablation_8lib_3depths.csv")
rg_sum_mi = D.load_p10("tables/p10_rg_physical_summary.csv")
sym_all = D.load_p14("p14_symmetric_60stratum_calib_8lib.csv")
sym = sym_all[sym_all["library"] != "MEAN_8LIBS"].copy()
ftx = D.load_p14("p14_10x_full_transcriptome_benchmark.csv")

H = 122.0 * 2100 / 1440  # extend the original 300 dpi grid
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


def star(ax, x, y, p):
    if p < 0.05:
        ax.text(x, y, S.p_stars(p), ha="center", va="bottom", fontsize=S.FS_TICK, color=S.C_LABEL)


# Preserve e3_mol_summary in JSON ledger
e3_mol_summary = {}
for m_key in ["RAPID", "MCV-SVD", "Noise2Self-AE-Mean", "Raw_Y"]:
    sub = e3[e3.method == m_key]
    piv = sub.pivot_table(index="library", columns="p", values="mol_ratio_overall")[[0.50, 0.25, 0.10]]
    e3_mol_summary[m_key] = {str(p): float(piv[p].mean()) for p in [0.50, 0.25, 0.10]}


# ==============================================================================
# Row 1 (a, b): Orthogonal deletion benchmark across 8 libraries x 3 depths (a) + Reference-free posteriors (b)
# ==============================================================================
ax_a1 = ax_mm(13.5, 11.5, 31.0, 35.5)
ax_a2 = ax_mm(48.0, 11.5, 31.0, 35.5)
t0 = tr[tr.arm == "T0"].set_index(["library", "p", "seed"]).count_crps
tr["crps_rel_T0"] = tr.count_crps.to_numpy() / t0.loc[list(zip(tr.library, tr.p, tr.seed))].to_numpy()

C_RBAR = "#5C8A9E"
C_BF_SCALE = "#C97A53"
tests = {}
k4_summary = {}
xpos_groups = [(0.50, 0.0, "50%"), (0.25, 1.35, "25%"), (0.10, 2.70, "10%")]

for sub_idx, (ax_cur, col_val, sub_title, tag_key) in enumerate([
    (ax_a1, "count_crps", "2,000 HVGs", "all_hvgs"),
    (ax_a2, "count_crps_low_rg", "Q1 low-$r_g$", "q1_low_rg"),
]):
    for pv_d, x_center, _ in xpos_groups:
        sub_k4 = k4_abl[np.isclose(k4_abl.p, pv_d)]
        piv_cur = sub_k4.pivot(index="library", columns="method", values=col_val).reindex(D.LIBS)
        denom_cur = piv_cur["Raw (y / r_bar)"].to_numpy()
        v_rap = piv_cur["RAPID (gene r_g)"].to_numpy() / denom_cur
        v_rbar = piv_cur["RAPID (global r_bar, mol-wt)"].to_numpy() / denom_cur
        v_bf = piv_cur["BUTTERFLY (y / r_g)"].to_numpy() / denom_cur

        xs = [x_center - 0.35, x_center, x_center + 0.35]
        for yr, yrb, ybf in zip(v_rap, v_rbar, v_bf):
            ax_cur.plot([xs[0], xs[1]], [yr, yrb], color=S.C_BG_LINE, lw=0.38, alpha=0.75, zorder=1)
            ax_cur.plot([xs[1], xs[2]], [yrb, ybf], color=S.C_BG_LINE, lw=0.32, alpha=0.55, zorder=1)

        S.box(ax_cur, xs[0], v_rap, S.C_SELF, width=0.25, log=False, point_size=2.6, seed=21 + sub_idx * 10)
        S.box(ax_cur, xs[1], v_rbar, C_RBAR, width=0.25, log=False, point_size=2.6, seed=22 + sub_idx * 10)
        S.box(ax_cur, xs[2], v_bf, C_BF_SCALE, width=0.25, log=False, point_size=2.6, seed=23 + sub_idx * 10)

        p_rbar = float(wilcoxon(piv_cur["RAPID (gene r_g)"] - piv_cur["RAPID (global r_bar, mol-wt)"]).pvalue)
        p_bf = float(wilcoxon(piv_cur["RAPID (gene r_g)"] - piv_cur["BUTTERFLY (y / r_g)"]).pvalue)
        if sub_idx == 0:
            tests[f"crps_{pv_d}_global_rbar_vs_RAPID"] = p_rbar
            tests[f"crps_{pv_d}_butterfly_scale_vs_RAPID"] = p_bf
            piv_low_tmp = sub_k4.pivot(index="library", columns="method", values="count_crps_low_rg").reindex(D.LIBS)
            denom_low_tmp = piv_low_tmp["Raw (y / r_bar)"].to_numpy()
            k4_summary[f"p_{pv_d}"] = {
                "norm_crps_median_RAPID": round(float(np.median(v_rap)), 4),
                "norm_crps_median_global_rbar": round(float(np.median(v_rbar)), 4),
                "norm_crps_median_butterfly_scale": round(float(np.median(v_bf)), 4),
                "low_rg_norm_crps_median_RAPID": round(float(np.median(piv_low_tmp["RAPID (gene r_g)"].to_numpy() / denom_low_tmp)), 4),
                "low_rg_norm_crps_median_global_rbar": round(float(np.median(piv_low_tmp["RAPID (global r_bar, mol-wt)"].to_numpy() / denom_low_tmp)), 4),
                "low_rg_norm_crps_median_butterfly_scale": round(float(np.median(piv_low_tmp["BUTTERFLY (y / r_g)"].to_numpy() / denom_low_tmp)), 4),
                "low_rg_rel_increase_global_rbar_pct": round(float(np.median((piv_low_tmp["RAPID (global r_bar, mol-wt)"] - piv_low_tmp["RAPID (gene r_g)"]) / piv_low_tmp["RAPID (gene r_g)"]) * 100.0), 2),
                "all_rel_increase_butterfly_pct": round(float(np.median((piv_cur["BUTTERFLY (y / r_g)"] - piv_cur["RAPID (gene r_g)"]) / piv_cur["RAPID (gene r_g)"]) * 100.0), 2),
            }
        else:
            tests[f"crps_low_rg_{pv_d}_global_rbar_vs_RAPID"] = p_rbar
            tests[f"crps_low_rg_{pv_d}_butterfly_scale_vs_RAPID"] = p_bf

        y_b1 = max(float(v_rap.max()), float(v_rbar.max())) + 0.045
        ax_cur.plot([xs[0], xs[1]], [y_b1, y_b1], color=S.C_LABEL, lw=0.50)
        ax_cur.text(0.5 * (xs[0] + xs[1]), y_b1 + 0.008, S.p_stars(p_rbar), ha="center", va="bottom", fontsize=S.FS_TICK, color=S.C_LABEL)

        y_b2 = max(float(v_bf.max()), y_b1 + 0.095) + 0.040
        ax_cur.plot([xs[0], xs[2]], [y_b2, y_b2], color=S.C_LABEL, lw=0.50)
        ax_cur.text(0.5 * (xs[0] + xs[2]), y_b2 + 0.008, S.p_stars(p_bf), ha="center", va="bottom", fontsize=S.FS_TICK, color=S.C_LABEL)

    S.ref_line(ax_cur, y=1.0, color=S.C_RAW, lw=0.55)
    ax_cur.set_ylim(0.38, 1.32)
    ax_cur.set_yticks([0.5, 0.75, 1.0, 1.25])
    if sub_idx == 0:
        ax_cur.set_yticklabels(["0.5", "0.75", "1.0", "1.25"], fontsize=S.FS_TICK)
        ax_cur.set_ylabel("Norm. count CRPS", fontsize=S.FS_AXIS)
    else:
        ax_cur.set_yticklabels([])
    ax_cur.set_xlim(-0.66, 3.36)
    ax_cur.set_xticks([0.0, 1.35, 2.70])
    ax_cur.set_xticklabels(["50%", "25%", "10%"], fontsize=S.FS_TICK)
    ax_cur.set_title(sub_title, loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=2.5)

fig.text((13.5 + 32.75) / 180.0, 1.0 - 52.8 / H, "Subsampled reads", ha="center", va="top", fontsize=S.FS_AXIS, color=S.C_LABEL)
ax_a1.legend(
    handles=[
        S.box_handle(S.C_SELF, "RAPID (gene $r_g$)"),
        S.box_handle(C_RBAR, "RAPID (global $\\bar{r}$)"),
        S.box_handle(C_BF_SCALE, "$y / r_g$ scaling"),
    ],
    loc="lower left", bbox_to_anchor=(-0.06, 1.13), ncol=3, fontsize=S.FS_TICK,
    frameon=False, handlelength=0.85, handletextpad=0.22, columnspacing=0.65, labelspacing=0.14,
)
fig.text(2.6 / 180.0, 1.0 - 4.8 / H, "a", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

# ---------- b: Standalone reference-free posteriors ----------
e3_10 = e3[np.isclose(e3.p, 0.10)].copy()
rf_10x = ref_free[ref_free["domain"] == "10x_8Datasets_p010"].copy()
rf_12 = ref_free[ref_free["domain"] == "Reseq_12Libs"].copy()
C_KNOWN_P = "#1B436E"

ax_b1 = ax_mm(95.5, 11.5, 36.0, 35.5)
B_10X_ARMS_ALL = [
    ("RAPID (target fold)", "RAPID (target fold)", C_KNOWN_P, "p15"),
    ("RAPID (reference-free)", "RAPID (reference-free)", S.C_SELF, "p15"),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI"), "p15"),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI"), "e3"),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI"), "e3"),
]
B_10X_PLOT = [
    ("RAPID (reference-free)", "RAPID", S.C_SELF, "p15"),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI"), "p15"),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI"), "e3"),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI"), "e3"),
]
e3_raw_ov = e3_10[e3_10.method == "Raw_Y"].set_index("library").reindex(D.LIBS)["crps_overall"].astype(float)
known_10x_df = rf_10x[rf_10x.method == "RAPID (target fold)"].set_index("library").reindex(D.LIBS)
blind_10x_df = rf_10x[rf_10x.method == "RAPID (reference-free)"].set_index("library").reindex(D.LIBS)
rap_10x_ov = known_10x_df["norm_crps_unscaled"].astype(float)
blind_10x_ov = blind_10x_df["norm_crps_unscaled"].astype(float)

b1_pvals_vs_blind = {}
b1_wins_vs_blind = {}
b1_medians = {}
b1_means = {}
for mk_g, lbl_g, _, src_g in B_10X_ARMS_ALL:
    if src_g == "p15":
        s_g = rf_10x[rf_10x.method == mk_g].set_index("library").reindex(D.LIBS)["norm_crps_unscaled"].astype(float)
    else:
        s_g = e3_10[e3_10.method == mk_g].set_index("library").reindex(D.LIBS)["crps_overall"].astype(float) / e3_raw_ov
    vals_g = s_g.dropna().to_numpy()
    b1_medians[lbl_g] = round(float(np.median(vals_g)), 4)
    b1_means[lbl_g] = round(float(np.mean(vals_g)), 4)

for j_g, (mk_g, lbl_g, col_g, src_g) in enumerate(B_10X_PLOT):
    if src_g == "p15":
        s_g = rf_10x[rf_10x.method == mk_g].set_index("library").reindex(D.LIBS)["norm_crps_unscaled"].astype(float)
    else:
        s_g = e3_10[e3_10.method == mk_g].set_index("library").reindex(D.LIBS)["crps_overall"].astype(float) / e3_raw_ov
    vals_g = s_g.dropna().to_numpy()
    S.box(ax_b1, j_g, vals_g, col_g, width=0.46, log=True, point_size=4.0, seed=211 + j_g)
    if mk_g != "RAPID (reference-free)":
        pv_g = float(wilcoxon(blind_10x_ov.to_numpy(), vals_g).pvalue)
        b1_pvals_vs_blind[lbl_g] = pv_g
        b1_wins_vs_blind[lbl_g] = int((blind_10x_ov.to_numpy() < vals_g).sum())
        star(ax_b1, j_g, float(vals_g.max()) * 1.09, pv_g)

S.ref_line(ax_b1, y=1.0, color=S.C_RAW, lw=0.55)
ax_b1.set_yscale("log")
ax_b1.set_ylim(0.16, 2.55)
ax_b1.set_yticks([0.2, 0.5, 1.0, 2.0])
ax_b1.set_yticklabels(["0.2", "0.5", "1", "2"], fontsize=S.FS_TICK)
ax_b1.minorticks_off()
ax_b1.set_xlim(-0.58, len(B_10X_PLOT) - 0.42)
ax_b1.set_xticks(range(len(B_10X_PLOT)))
ax_b1.set_xticklabels([x[1] for x in B_10X_PLOT], rotation=32, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
ax_b1.get_xticklabels()[0].set_color(S.C_LABEL)
ax_b1.get_xticklabels()[0].set_fontweight("bold")
ax_b1.set_ylabel("Norm. count CRPS", fontsize=S.FS_AXIS)
ax_b1.set_title("10x subsampling", loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=2.5)
fig.text(83.2 / 180.0, 1.0 - 4.8 / H, "b", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

ax_b2 = ax_mm(140.5, 11.5, 36.0, 35.5)
B_REAL_ARMS_ALL = [
    ("RAPID (target fold)", "RAPID (target fold)", C_KNOWN_P),
    ("RAPID (reference-free)", "RAPID (reference-free)", S.C_SELF),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI")),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI")),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI")),
]
B_REAL_PLOT = [
    ("RAPID (reference-free)", "RAPID", S.C_SELF),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI")),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI")),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI")),
]
smps_12 = rg_sum_mi["sample"].astype(str)
known_r12_df = rf_12[rf_12.method == "RAPID (target fold)"].set_index("library").reindex(smps_12)
blind_r12_df = rf_12[rf_12.method == "RAPID (reference-free)"].set_index("library").reindex(smps_12)
rap_r12 = known_r12_df["norm_crps_unscaled"].astype(float)
blind_r12 = blind_r12_df["norm_crps_unscaled"].astype(float)

b2_pvals_vs_blind = {}
b2_wins_vs_blind = {}
b2_medians = {}
b2_means = {}
max_b2_y = 2.0
for mk_r, lbl_r, _ in B_REAL_ARMS_ALL:
    s_r = rf_12[rf_12.method == mk_r].set_index("library").reindex(smps_12)["norm_crps_unscaled"].astype(float)
    vals_r = s_r.dropna().to_numpy()
    b2_medians[lbl_r] = round(float(np.median(vals_r)), 4)
    b2_means[lbl_r] = round(float(np.mean(vals_r)), 4)

for j_r, (mk_r, lbl_r, col_r) in enumerate(B_REAL_PLOT):
    s_r = rf_12[rf_12.method == mk_r].set_index("library").reindex(smps_12)["norm_crps_unscaled"].astype(float)
    vals_r = s_r.dropna().to_numpy()
    max_b2_y = max(max_b2_y, float(vals_r.max()))
    S.box(ax_b2, j_r, vals_r, col_r, width=0.46, log=True, point_size=4.0, seed=231 + j_r)
    if mk_r != "RAPID (reference-free)":
        pv_r = float(wilcoxon(blind_r12.to_numpy(), vals_r).pvalue)
        b2_pvals_vs_blind[lbl_r] = pv_r
        b2_wins_vs_blind[lbl_r] = int((blind_r12.to_numpy() < vals_r).sum())
        star(ax_b2, j_r, float(vals_r.max()) * 1.08, pv_r)

S.ref_line(ax_b2, y=1.0, color=S.C_RAW, lw=0.55)
ax_b2.set_yscale("log")
ax_b2.set_ylim(0.42, max(3.85, max_b2_y * 1.38))
ax_b2.set_yticks([0.5, 1.0, 2.0, 3.0])
ax_b2.set_yticklabels(["0.5", "1", "2", "3"], fontsize=S.FS_TICK)
ax_b2.minorticks_off()
ax_b2.set_xlim(-0.58, len(B_REAL_PLOT) - 0.42)
ax_b2.set_xticks(range(len(B_REAL_PLOT)))
ax_b2.set_xticklabels([x[1] for x in B_REAL_PLOT], rotation=32, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
ax_b2.get_xticklabels()[0].set_color(S.C_LABEL)
ax_b2.get_xticklabels()[0].set_fontweight("bold")
ax_b2.set_title("Physical resequencing", loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=2.5)


# ==============================================================================
# Row 2 (c, d): Symmetric 60-stratum calibration (c) + Full-transcriptome CRPS (d)
# ==============================================================================
SYM_PAIRS = [
    ("RAPID", "Uncalibrated MI-10", "+ Symmetric 60-Stratum tau_s (CRPS) MI-10", "RAPID", S.C_SELF),
    ("SAVER-MI", "Uncalibrated MI-10", "+ Symmetric 60-Stratum tau_s (CRPS) MI-10", "SAVER (MI, scaled)", S.method_color("SAVER-MI")),
    ("scVI-MI", "Uncalibrated L_hat-Scaled MI-10", "+ Symmetric 60-Stratum tau_s (CRPS, L_hat) MI-10", "scVI (MI, scaled)", S.method_color("scVI-MI")),
    ("Sanity-MI", "Uncalibrated MI-10", "+ Symmetric 60-Stratum tau_s (CRPS) MI-10", "Sanity (MI, scaled)", S.method_color("Sanity-MI")),
    ("scVI-MI", "Uncalibrated Native Shallow MI-10", "+ Symmetric 60-Stratum tau_s (Cov95-Bisect, Shallow) MI-10", "scVI (MI, native)", S.method_color("scVI")),
]

ax_c1 = ax_mm(27.0, 68.0, 28.0, 41.0)
ax_c2 = ax_mm(58.5, 68.0, 20.5, 41.0)
ys_c = np.arange(len(SYM_PAIRS))
sym_summary = {}

for i_r, (bm, ca_u, ca_c, lbl_c, col_c) in enumerate(SYM_PAIRS):
    sub_u = sym[(sym["base_method"] == bm) & (sym["calibration_arm"] == ca_u)]
    sub_c = sym[(sym["base_method"] == bm) & (sym["calibration_arm"] == ca_c)]
    cov_u = float(sub_u["mean_60stratum_cov95"].mean()) * 100.0
    cov_c = float(sub_c["mean_60stratum_cov95"].mean()) * 100.0
    se_c = float(sub_c["mean_60stratum_cov95"].sem()) * 100.0
    m_crps = float(sub_c["norm_count_crps"].mean())
    se_crps = float(sub_c["norm_count_crps"].sem())

    if abs(cov_c - cov_u) > 0.3:
        ax_c1.plot([cov_u, cov_c], [i_r, i_r], color=col_c, lw=1.0, zorder=2.5)
    ax_c1.scatter([cov_u], [i_r], s=19, marker="o", facecolor="white", edgecolor=col_c, lw=0.85, zorder=3.5)
    ax_c1.errorbar([cov_c], [i_r], xerr=[se_c], fmt="none", ecolor=S.stroke_color(col_c, 0.65),
                   elinewidth=0.55, capsize=1.1, zorder=3.8)
    ax_c1.scatter([cov_c], [i_r], s=21, marker="o", facecolor=col_c,
                  edgecolor=S.stroke_color(col_c, 0.45), lw=0.50, zorder=4.2)

    is_rap = bm == "RAPID"
    ax_c2.barh(i_r, m_crps, height=0.56, color=S._mix(col_c, "white", 0.08 if is_rap else 0.16),
               edgecolor=S.stroke_color(col_c, 0.42), lw=0.45, xerr=se_crps,
               error_kw=dict(lw=0.50, capsize=1.0, capthick=0.50, ecolor=S.stroke_color(col_c, 0.65)), zorder=2.5)

    sym_summary[lbl_c] = {
        "uncalib_cov95_pct": round(cov_u, 2),
        "calib_cov95_pct": round(cov_c, 2),
        "calib_norm_count_crps": round(m_crps, 4),
    }

S.ref_line(ax_c1, x=95.0, color=S.C_ALERT, lw=0.65)
ax_c1.set_yticks(ys_c)
ax_c1.set_yticklabels([r[3] for r in SYM_PAIRS], fontsize=S.FS_TICK)
ax_c1.get_yticklabels()[0].set_color(S.C_LABEL)
ax_c1.get_yticklabels()[0].set_fontweight("bold")
ax_c1.invert_yaxis()
ax_c1.tick_params(axis="y", length=0, pad=1.8)
ax_c1.tick_params(axis="x", labelsize=S.FS_TICK)
ax_c1.set_xlim(52.0, 99.0)
ax_c1.set_xticks([55, 75, 95])
ax_c1.set_xlabel("95% CrI coverage (%)", fontsize=S.FS_AXIS)
leg_c = [
    Line2D([0], [0], marker="o", ls="none", ms=3.6, mfc="white", mec=S.C_RAW, mew=0.80, label="Uncalib."),
    Line2D([0], [0], marker="o", ls="none", ms=3.6, mfc=S.C_RAW, mec=S.stroke_color(S.C_RAW, 0.50), mew=0.50, label="Calib."),
]
ax_c1.legend(handles=leg_c, loc="upper left", bbox_to_anchor=(-0.02, 0.42), fontsize=S.FS_TICK, frameon=False,
             handletextpad=0.22, labelspacing=0.20)
fig.text(2.6 / 180.0, 1.0 - 63.0 / H, "c", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

S.ref_line(ax_c2, x=1.0, color=S.C_RAW, lw=0.55)
ax_c2.set_yticks(ys_c)
ax_c2.set_yticklabels([])
ax_c2.invert_yaxis()
ax_c2.tick_params(axis="y", length=0)
ax_c2.tick_params(axis="x", labelsize=S.FS_TICK)
ax_c2.set_xlim(0.0, 1.22)
ax_c2.set_xticks([0.0, 0.5, 1.0])
ax_c2.set_xlabel("Norm. CRPS", fontsize=S.FS_AXIS)

# ---------- d: Full-transcriptome count CRPS across 15,283–20,621 expressed genes ----------
FTX_CRPS_METHODS = [
    ("RAPID", "RAPID", S.C_SELF),
    ("Sanity", "Sanity", S.method_color("Sanity")),
    ("scVI (posterior draws)", "scVI (draws)", S.method_color("scVI-MI")),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI")),
    ("RECODE", "RECODE", S.method_color("RECODE")),
    ("DCA", "DCA", S.method_color("DCA")),
    ("scVI (mean)", "scVI", S.method_color("scVI")),
    ("MAGIC", "MAGIC", S.method_color("MAGIC")),
    ("ALRA", "ALRA", S.method_color("ALRA")),
]
STRATA_D = [
    ("norm_crps_all", "All genes"),
    ("norm_crps_hvg2000", "2,000 HVGs"),
    ("norm_crps_nonhvg", "Non-HVGs"),
    ("norm_crps_Q1_low_rg", "Q1 low-$r_g$"),
]

ax_d = ax_mm(95.5, 68.0, 81.0, 41.0)
series_d = []
ftx_crps_summary = {}
for m_k, m_lbl, m_col in FTX_CRPS_METHODS:
    sub_m = ftx[ftx["method"] == m_k]
    vals = [float(sub_m[col].mean()) for col, _ in STRATA_D]
    errs = [float(sub_m[col].sem()) for col, _ in STRATA_D]
    series_d.append((m_lbl, m_col, vals, errs))
    ftx_crps_summary[m_k] = {col: round(float(sub_m[col].mean()), 4) for col, _ in STRATA_D}

S.grouped_bars(ax_d, len(STRATA_D), series_d, width=0.80)
S.ref_line(ax_d, y=1.0, color=S.C_RAW, lw=0.65)
ax_d.set_xticklabels([lbl for _, lbl in STRATA_D], fontsize=S.FS_TICK)
ax_d.tick_params(axis="y", labelsize=S.FS_TICK)
ax_d.set_ylim(0.0, 2.08)
ax_d.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
ax_d.set_ylabel("Norm. count CRPS (10% reads)", fontsize=S.FS_AXIS)
rap_cov_all = float(ftx[ftx["method"] == "RAPID"]["pi95_cov_all"].mean()) * 100.0
leg_d = ax_d.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=5, fontsize=S.FS_TICK,
                    handlelength=0.85, handletextpad=0.25, columnspacing=0.65, labelspacing=0.18, frameon=False)
for t_ in leg_d.get_texts():
    t_.set_color(S.C_LABEL)
    if t_.get_text() == "RAPID":
        t_.set_fontweight("bold")
fig.text(83.2 / 180.0, 1.0 - 63.0 / H, "d", fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")

long_ablation = LR.ablation(fig, ax_mm)
LR.save_print(fig, "EDFig2", [LR.SCALE_LABEL, *LR.ABLATION_GROUPS])

gm = tr.groupby(["p", "arm"])
D.record("edfig2", {
    "panels": list("abcde"),
    "long_read": dict(source=LR.source(), ablation=long_ablation),
    "train_crps_rel_T0_median": {f"{p}_{a}": float(v) for (p, a), v in gm.crps_rel_T0.median().items()},
    "k4_orthogonal_8lib_3depth": k4_summary,
    "paired_wilcoxon_p": tests,
    "e3_mol_ratio_overall": e3_mol_summary,
    "blind_vs_known_10x": {
        "known_median": round(float(rap_10x_ov.median()), 4),
        "known_cov95_mean": round(float(known_10x_df["ci95_cov"].mean()), 4),
        "blind_median": round(float(blind_10x_ov.median()), 4),
        "blind_cov95_mean": round(float(blind_10x_df["ci95_cov"].mean()), 4),
        "arm_medians": b1_medians,
        "arm_means": b1_means,
        "wins_vs_blind": b1_wins_vs_blind,
        "pvals_vs_blind": b1_pvals_vs_blind,
    },
    "blind_vs_known_reseq12": {
        "known_median": round(float(rap_r12.median()), 4),
        "known_cov95_mean": round(float(known_r12_df["ci95_cov"].mean()), 4),
        "blind_median": round(float(blind_r12.median()), 4),
        "blind_cov95_mean": round(float(blind_r12_df["ci95_cov"].mean()), 4),
        "arm_medians": b2_medians,
        "arm_means": b2_means,
        "wins_vs_blind": b2_wins_vs_blind,
        "pvals_vs_blind": b2_pvals_vs_blind,
    },
    "symmetric_60stratum_calib_8lib": sym_summary,
    "full_transcriptome_n_genes_range": [
        int(ftx["n_genes_expressed"].min()),
        int(ftx["n_genes_expressed"].max()),
    ],
    "full_transcriptome_n_genes_mean": round(float(ftx[["library", "n_genes_expressed"]].drop_duplicates()["n_genes_expressed"].mean()), 1),
    "full_transcriptome_rapid_cov95_pct": round(rap_cov_all, 2),
    "full_transcriptome_crps": ftx_crps_summary,
})
print("done EDFig2")
