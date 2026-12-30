"""Fig. 4 (Clinical & functional genomics cohort centerpiece layout a–e):
Row 1 (a, b) — Parkinson's disease substantia nigra snRNA-seq cohort (GSE148434, n = 12 brains, 52,124 nuclei; 1.8× PD/Ctrl read ratio):
  a, 12-brain clinical cohort cell-lineage composition and per-nucleus read depth (left), unspiked gene log2FC vs Δr_g under 0.55× depth split in donor NOSN03 (center), and |slope of LFC on Δr_g| across n = 12 donors (right).
  b, Within-donor 1.5× -> 2.0× spike-in recall at 5% FDR vs realized FDR at nominal q < 0.05 under lineage-covariate adjustment.
Row 2 (c, d) — Bidirectional uneven-lane CRISPR Perturb-seq & paired 8-donor human PBMC IFN-beta cohort:
  c, Bidirectional uneven-lane RAB1A CRISPR Perturb-seq mirror volcano plots (KO 10% vs NT 25% top, KO 25% vs NT 10% bottom, left) and 5%-FDR recall / realized FDR dumbbell comparison across both orientations (right).
  d, Multi-lineage donor IFN-beta response fidelity dot-matrix (across-donor Pearson r as dot size, inter-donor response s.d. ratio as diverging color) across immune lineages and the 8-lineage cohort mean (GSE96583, n = 8 paired donors, 24,679 cells), zooming B cells into e.
Row 3 (e) — Donor-resolved IFN-beta response deviations:
  e, Full-width B-cell 8-donor × 10-gene IFN-beta response deviation heatmaps across Full depth, Uneven raw, RAPID, SAVER, scVI and MAGIC.
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import wilcoxon
import rapid_style as S
import rapid_data as D

S.setup()

audit = D.load("B_*/wave1_pd_gse148434/gse148434_donor_depth_audit.csv")
sf = D.load_p8("e6_e7_realworld/p8_e6_pd_spikein_complete.csv")
pd14 = D.load_p14("p14_pd_spikein_full_audit.csv")
pd_runs = D.load_p14("p14_pd_spikein_donor_runs_detail.csv")
pd_cur = D.load_p8("fig4g_5hj_sota/p8_fig4g_pd_gate_fdr_curves.csv")

vol_sum_sota = D.load_p8("fig4g_5hj_sota/p8_fig5h_crispr_summary.csv")
cr14 = D.load_p14("p14_crispr_bidirectional_audit.csv")
cr_npz = np.load(os.path.join(D.P14_DIR, "p15_crispr_bidirectional_2000hvg_genes.npz"), allow_pickle=True)

k14 = D.load_p14("p14_kang_clean_blind_ablation.csv")
kl14 = D.load_p14("p14_kang_clean_per_lineage.csv")
k15_npz = np.load(os.path.join(D.P14_DIR, "p15_kang_bcell_10isg_fair.npz"), allow_pickle=True)
k15_met = D.load_p14("p15_kang_bcell_10isg_metrics.csv")
pd_cloud_npz = np.load(os.path.join(D.P14_DIR, "p15_pd_sn_lfc_vs_deltarg_cloud.npz"), allow_pickle=True)


def pick_m(avail, *cands):
    for c in cands:
        if c in avail:
            return c
    return None


sf_avail = set(sf.method.unique())
RAPID_SF = pick_m(sf_avail, "RAPID", "RAPID-Self")
RAW_SF = pick_m(sf_avail, "Raw_Y (Unimputed)", "Raw_Y")

CAND_ARMS = [
    (RAW_SF, "Raw", S.C_RAW),
    ("Raw + r_g offset", "Raw + $r_g$ off.", S.method_color("Raw + r_g offset")),
    ("Raw + Wilcoxon", "Raw Wilc.", S.method_color("Raw + Wilcoxon")),
    ("Raw + Hurdle-CDR", "Raw Hurdle", S.method_color("Raw + Hurdle-CDR")),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI")),
    ("SAVER-MI", "SAVER (MI)", S.method_color("SAVER-MI")),
    ("SAVER", "SAVER", S.method_color("SAVER")),
    ("Sanity", "Sanity", S.method_color("Sanity")),
    ("MAGIC", "MAGIC", S.method_color("MAGIC")),
    ("ALRA", "ALRA", S.method_color("ALRA")),
    ("RECODE", "RECODE", S.method_color("RECODE")),
    ("scVI", "scVI", S.method_color("scVI")),
    ("scFoundation", "scFoundation", S.method_color("scFoundation")),
    ("scPRINT", "scPRINT", S.method_color("scPRINT")),
    ("DCA", "DCA", S.method_color("DCA")),
    ("AutoClass", "AutoClass", S.method_color("AutoClass")),
    ("DeepImpute", "DeepImpute", S.method_color("DeepImpute")),
    ("scImpute", "scImpute", S.method_color("scImpute")),
    ("RAPID-Constant-rbar (B3)", "RAPID (global $\\bar{r}$)", "#5C8A9E"),
    (RAPID_SF, "RAPID", S.C_SELF),
]
pd14_orig15 = pd14[(pd14.spike_fold == 1.5) & (pd14.analysis_scope == "Pooled_MixedLineage_OriginalAudit")].set_index("method")
ARM_SPECS = [(m, l, c) for m, l, c in CAND_ARMS if m is not None and (m in sf_avail or m in pd14_orig15.index)]
ARMS = [m for m, _, _ in ARM_SPECS]
ARM_LAB = {m: l for m, l, _ in ARM_SPECS}

H = 186.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))

X_LET_L = 2.6
X_LET_R = 109.0


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


def put_letter(x_mm, y_base_mm, letter):
    fig.text(x_mm / 180.0, 1.0 - y_base_mm / H, letter,
             fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")


d_tests = {}
nums = {"panels": ["a", "b", "c", "d", "e"]}

# Retain PD donor audit summary in JSON ledger
g_dx = audit.groupby("diagnosis")
reads_ctrl = float(g_dx.mean_reads_per_nuc.mean()["Control"])
reads_pd = float(g_dx.mean_reads_per_nuc.mean()["PD"])
nums["audit"] = {
    "reads_ctrl": reads_ctrl,
    "reads_pd": reads_pd,
    "pd_over_ctrl_reads_ratio": round(reads_pd / reads_ctrl, 3),
    "kbar_ctrl": float(g_dx.overall_kbar.mean()["Control"]),
    "kbar_pd": float(g_dx.overall_kbar.mean()["PD"]),
    "n_nuclei": int(audit.n_qc_nuclei.sum()),
}

# ==============================================================================
# Row 1 (a, b):
#   a: 4-part unified Substantia Nigra Clinical Cohort Showcase (12 brains, 52,124 nuclei)
#   b: Within-donor 1.5x -> 2.0x depth-confounded spike-in DE Pareto trajectories
# ==============================================================================
audit_ord = pd.concat([
    audit[audit.diagnosis == "Control"].sort_values("donor"),
    audit[audit.diagnosis == "PD"].sort_values("donor"),
], ignore_index=True)

# Editorial non-blue qualitative palette for the 6 brain lineages
BRAIN_LINS = [
    ("n_Oligo", "Oligo", "#6B8E6E"),
    ("n_Ast", "Astro", "#2A8278"),
    ("n_Micro", "Micro", "#D16B38"),
    ("n_OPC", "OPC", "#CFA46B"),
    ("n_NigralN", "Neuron", "#7A4D8B"),
    ("n_Endo_Peri", "Vasc.", "#9AA6B2"),
]
lin_mat = audit_ord[[c for c, _, _ in BRAIN_LINS]].to_numpy(dtype=float)
lin_prop = lin_mat / np.maximum(lin_mat.sum(axis=1, keepdims=True), 1.0)
reads_k = audit_ord["mean_reads_per_nuc"].to_numpy(dtype=float) / 1000.0
short_dn = [f"C{i + 1}" for i in range(6)] + [f"PD{i + 1}" for i in range(6)]

nums["pd_donor_lineage_composition"] = {
    str(r_a.donor): {
        "short_id": short_dn[idx_a],
        "diagnosis": str(r_a.diagnosis),
        "n_qc_nuclei": int(r_a.n_qc_nuclei),
        "mean_reads_per_nuc": round(float(r_a.mean_reads_per_nuc), 1),
        **{bl_lbl: round(float(lin_prop[idx_a, ci_b] * 100.0), 2) for ci_b, (_, bl_lbl, _) in enumerate(BRAIN_LINS)},
    }
    for idx_a, r_a in enumerate(audit_ord.itertuples())
}

Y_ROW1 = 6.5
H_ROW1 = 37.5

# ---------- a (left): 12-brain clinical cohort track (6 brain lineages + per-nucleus read depth) ----------
ax_ac = ax_mm(12.6, Y_ROW1, 13.4, H_ROW1)
ax_ad = ax_mm(29.2, Y_ROW1, 11.6, H_ROW1)

y_rows = np.arange(12)
left_acc = np.zeros(12)
for ci_b, (_, bl_lbl, bl_col) in enumerate(BRAIN_LINS):
    w_vec = lin_prop[:, ci_b]
    ax_ac.barh(y_rows, w_vec, left=left_acc, height=0.74, color=bl_col, edgecolor="white", lw=0.25)
    left_acc += w_vec

C_CTRL_TRACK = "#8C959F"
C_PD_TRACK = "#B85A4C"

ax_ac.add_patch(Rectangle((-0.52, -0.37), 0.055, 5.74, facecolor=C_CTRL_TRACK, edgecolor="none", clip_on=False))
ax_ac.add_patch(Rectangle((-0.52, 5.63), 0.055, 5.74, facecolor=C_PD_TRACK, edgecolor="none", clip_on=False))
ax_ac.text(-0.60, 2.5, "Control", rotation=90, fontsize=S.FS_TICK, fontweight="normal", color=S.C_LABEL,
           ha="right", va="center", clip_on=False)
ax_ac.text(-0.60, 8.5, "PD", rotation=90, fontsize=S.FS_TICK, fontweight="normal", color=S.C_LABEL,
           ha="right", va="center", clip_on=False)

ax_ac.axhline(5.5, color=S.C_LABEL, lw=0.55, ls="-", zorder=5)
ax_ac.set_xlim(0, 1.0)
ax_ac.set_ylim(11.6, -0.6)
ax_ac.set_yticks(y_rows)
ax_ac.set_yticklabels(short_dn, fontsize=S.FS_TICK, color=S.C_LABEL)
ax_ac.tick_params(axis="y", length=0, pad=1.6)
ax_ac.set_xticks([0, 0.5, 1.0])
ax_ac.set_xticklabels(["0", "50", "100"], fontsize=S.FS_TICK)
ax_ac.tick_params(axis="x", labelsize=S.FS_TICK, length=1.6, pad=1.2)
ax_ac.set_xlabel("Nuclei (%)", fontsize=S.FS_AXIS, labelpad=1.8)
for sp in ("top", "right", "left"):
    ax_ac.spines[sp].set_visible(False)

h_blin = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none", label=l) for _, l, c in BRAIN_LINS]
fig.legend(handles=h_blin, loc="upper left", bbox_to_anchor=(6.8 / 180.0, 1.0 - 52.0 / H),
           ncol=3, fontsize=S.FS_LEGEND, frameon=False, handlelength=0.80, handleheight=0.68,
           handletextpad=0.25, columnspacing=0.65, labelspacing=0.20)

bar_cols_d = [C_CTRL_TRACK] * 6 + [C_PD_TRACK] * 6
ax_ad.barh(y_rows, reads_k, height=0.74, color=bar_cols_d, alpha=0.92, edgecolor="none")
ax_ad.axhline(5.5, color=S.C_LABEL, lw=0.55, ls="-", zorder=5)
ctrl_mean_k = float(reads_k[:6].mean())
pd_mean_k = float(reads_k[6:].mean())
ax_ad.plot([ctrl_mean_k, ctrl_mean_k], [-0.5, 5.4], color="#525B66", lw=0.75, ls="--", zorder=4)
ax_ad.plot([pd_mean_k, pd_mean_k], [5.6, 11.5], color="#8A3D32", lw=0.75, ls="--", zorder=4)
ax_ad.set_xlim(0, 36.5)
ax_ad.set_ylim(11.6, -0.6)
ax_ad.set_yticks([])
ax_ad.set_xticks([0, 15, 30])
ax_ad.tick_params(axis="x", labelsize=S.FS_TICK, length=1.6, pad=1.2)
ax_ad.set_xlabel("Reads/nuc (k)", fontsize=S.FS_AXIS, labelpad=1.8)
for sp in ("top", "right"):
    ax_ad.spines[sp].set_visible(False)

put_letter(X_LET_L, 5.4, "a")

# ---------- a (center): Unperturbed gene LFC vs delta r_g cloud (NOSN03, 11,236 nuclei) ----------
ax_a0 = ax_mm(51.4, Y_ROW1, 21.4, H_ROW1)
dn_show = "NOSN03"
drg_c = np.asarray(pd_cloud_npz[f"{dn_show}__delta_rg"], dtype=float)
lfc_raw_c = np.asarray(pd_cloud_npz[f"{dn_show}__lfc_raw"], dtype=float)
q_raw_c = np.asarray(pd_cloud_npz[f"{dn_show}__q_raw"], dtype=float)
lfc_rap_c = np.asarray(pd_cloud_npz[f"{dn_show}__lfc_rapid"], dtype=float)
q_rap_c = np.asarray(pd_cloud_npz[f"{dn_show}__q_rapid"], dtype=float)
sl_raw_c, ic_raw_c = np.asarray(pd_cloud_npz[f"{dn_show}__slope_raw"], dtype=float)
sl_rap_c, ic_rap_c = np.asarray(pd_cloud_npz[f"{dn_show}__slope_rapid"], dtype=float)

S.ref_line(ax_a0, y=0.0, color=S.C_LABEL, lw=0.55)
fp_raw_m = q_raw_c < 0.05
ax_a0.scatter(drg_c[~fp_raw_m], lfc_raw_c[~fp_raw_m], s=1.2, color="#CBD2D9", alpha=0.25, lw=0, rasterized=True, zorder=1)
ax_a0.scatter(drg_c[fp_raw_m], lfc_raw_c[fp_raw_m], s=1.7, color=S.C_SMOOTH, alpha=0.45, lw=0, rasterized=True, zorder=2)
ax_a0.scatter(drg_c, lfc_rap_c, s=1.3, color=S.C_SELF, alpha=0.24, lw=0, rasterized=True, zorder=2.5)

q_edges = np.quantile(drg_c, np.linspace(0.0, 1.0, 7))
bx_m, by_raw_m, by_rap_m = [], [], []
for bi_q in range(len(q_edges) - 1):
    m_q = (drg_c >= q_edges[bi_q]) & (drg_c <= q_edges[bi_q + 1] if bi_q == len(q_edges) - 2 else drg_c < q_edges[bi_q + 1])
    if m_q.sum() >= 5:
        bx_m.append(float(drg_c[m_q].mean()))
        by_raw_m.append(float(lfc_raw_c[m_q].mean()))
        by_rap_m.append(float(lfc_rap_c[m_q].mean()))

xs_fit = np.linspace(float(np.percentile(drg_c, 0.5)), float(np.percentile(drg_c, 99.5)), 60)
raw_edge_c = S.stroke_color(S.C_SMOOTH, 0.45)
ax_a0.plot(xs_fit, sl_raw_c * xs_fit + ic_raw_c, color=S.C_SMOOTH, lw=1.20, ls="--", zorder=5)
ax_a0.scatter(bx_m, by_raw_m, s=10.0, facecolor=S.C_SMOOTH, edgecolor=raw_edge_c, lw=0.45, zorder=5.5)
ax_a0.plot(xs_fit, sl_rap_c * xs_fit + ic_rap_c, color=S.C_SELF, lw=1.40, ls="-", zorder=6)
ax_a0.scatter(bx_m, by_rap_m, s=11.0, facecolor=S.C_SELF, edgecolor="white", lw=0.45, zorder=6.5)

h_a0 = [
    Line2D([0], [0], color=S.C_SMOOTH, lw=1.15, ls="--", marker="o", ms=3.1,
           mfc=S.C_SMOOTH, mec=raw_edge_c, mew=0.40, label="Raw"),
    Line2D([0], [0], color=S.C_SELF, lw=1.35, ls="-", marker="o", ms=3.2,
           mfc=S.C_SELF, mec="white", mew=0.40, label="RAPID"),
]
ax_a0.legend(handles=h_a0, loc="upper left", fontsize=S.FS_LEGEND, frameon=False,
             handlelength=1.20, handletextpad=0.25, labelspacing=0.20, borderaxespad=0.25)
ax_a0.set_xlim(0.105, 0.205)
ax_a0.set_ylim(-0.52, 0.56)
ax_a0.set_xticks([0.12, 0.16, 0.20])
ax_a0.set_yticks([-0.4, 0.0, 0.4])
ax_a0.tick_params(axis="both", labelsize=S.FS_TICK, pad=1.2)
ax_a0.set_xlabel("Detection gap, Δ$r_g$", fontsize=S.FS_AXIS)
ax_a0.set_ylabel("Unspiked $\\log_2$ FC", fontsize=S.FS_AXIS, labelpad=1.2)

nums["pd_gene_cloud_showcase"] = {
    "donor": dn_show,
    "n_nuclei": int(pd_cloud_npz[f"{dn_show}__n_cells"]),
    "raw_slope": round(float(sl_raw_c), 4),
    "raw_null_fp_q05": int(fp_raw_m.sum()),
    "rapid_slope": round(float(sl_rap_c), 4),
    "rapid_null_fp_q05": int((q_rap_c < 0.05).sum()),
}

# ---------- a (right): Cohort |Slope of LFC on delta r_g| across n = 12 donors ----------
ax_a = ax_mm(79.6, Y_ROW1, 27.2, H_ROW1)
per_donor = sf.groupby(["method", "donor_id"]).agg(
    abs_slope=("lfc_vs_delta_rg_slope", lambda v: np.abs(v).mean()),
    slope=("lfc_vs_delta_rg_slope", "mean"),
)
pd_runs_orig15 = pd_runs[
    (pd_runs.spike_fold == 1.5) & (pd_runs.analysis_scope == "Pooled_MixedLineage_OriginalAudit")
]
runs_avail = set(pd_runs_orig15.method.unique())
per_donor_runs = pd_runs_orig15.groupby(["method", "donor_id"]).agg(
    abs_slope=("lfc_vs_delta_rg_slope", lambda v: np.abs(v).mean()),
    slope=("lfc_vs_delta_rg_slope", "mean"),
)

SHOW_A_SPECS = [
    (RAW_SF, "Raw", S.C_RAW),
    ("Raw + r_g offset", "$r_g$ offset", S.method_color("Raw + r_g offset")),
    ("Raw + Hurdle-CDR", "MAST", S.method_color("Raw + Hurdle-CDR")),
    ("scVI-MI", "scVI (MI)", S.method_color("scVI-MI")),
    ("SAVER", "SAVER", S.method_color("SAVER")),
    ("Sanity", "Sanity", S.method_color("Sanity")),
    ("MAGIC", "MAGIC", S.method_color("MAGIC")),
    ("ALRA", "ALRA", S.method_color("ALRA")),
    ("scVI", "scVI", S.method_color("scVI")),
    ("DCA", "DCA", S.method_color("DCA")),
    ("RAPID-Constant-rbar (B3)", "RAPID (global $\\bar{r}$)", "#5C8A9E"),
    (RAPID_SF, "RAPID", S.C_SELF),
]
vals_b = []
for i_a, (m_a, lbl_a, col_a) in enumerate(SHOW_A_SPECS):
    v = per_donor.loc[m_a, "abs_slope"].to_numpy() if m_a in sf_avail else per_donor_runs.loc[m_a, "abs_slope"].to_numpy()
    vals_b.append(v)
    S.box(ax_a, i_a, v, col_a, width=0.64, show_points=False)

ax_a.set_xticks(range(len(SHOW_A_SPECS)))
ax_a.set_xticklabels([l for _, l, _ in SHOW_A_SPECS], rotation=50, ha="right", rotation_mode="anchor",
                     fontsize=S.FS_TICK, color=S.C_LABEL)
for tl, (m_a, _, _) in zip(ax_a.get_xticklabels(), SHOW_A_SPECS):
    if m_a == RAPID_SF:
        tl.set_color(S.C_LABEL)
        tl.set_fontweight("bold")
ax_a.set_xlim(-0.6, len(SHOW_A_SPECS) - 0.4)
ax_a.tick_params(axis="y", labelsize=S.FS_TICK)
ax_a.set_ylabel("|Slope of LFC on Δ$r_g$|", fontsize=S.FS_AXIS, labelpad=1.2)
r_sl = per_donor.loc[RAPID_SF, "abs_slope"]
w_sl = per_donor.loc[RAW_SF, "abs_slope"].reindex(r_sl.index)
b3_sl = per_donor.loc["RAPID-Constant-rbar (B3)", "abs_slope"].reindex(r_sl.index)
pv_sl = float(wilcoxon(r_sl - w_sl).pvalue)
pv_b3 = float(wilcoxon(r_sl - b3_sl).pvalue)
top_b = max(np.max(v) for v in vals_b)
ax_a.set_ylim(-0.2, top_b * 1.24)
S.sig_bracket(ax_a, 0, len(SHOW_A_SPECS) - 1, top_b * 1.09, pv_sl, h=top_b * 0.03, fontsize=S.FS_TICK)
y_b3_brk = max(float(np.max(b3_sl)), float(np.max(r_sl))) + top_b * 0.06
S.sig_bracket(ax_a, len(SHOW_A_SPECS) - 2, len(SHOW_A_SPECS) - 1, y_b3_brk, pv_b3, h=top_b * 0.025, fontsize=S.FS_TICK)
d_tests["abs_slope"] = {"p": pv_sl, "n_donors": int(len(r_sl)), "rapid_better": int(((r_sl - w_sl) < 0).sum())}
d_tests["abs_slope_vs_global_rbar"] = {"p": pv_b3, "n_donors": int(len(r_sl)), "rapid_better": int(((r_sl - b3_sl) < 0).sum())}

nums["slope"] = {}
for m in ARMS:
    if m in sf_avail:
        d_abs = per_donor.loc[m, "abs_slope"].to_numpy()
        nums["slope"][ARM_LAB[m]] = {
            "abs_mean_rounds": float(sf[sf.method == m].lfc_vs_delta_rg_slope.abs().mean()),
            "abs_median_donors": float(np.median(d_abs)),
            "signed_mean": float(sf[sf.method == m].lfc_vs_delta_rg_slope.mean()),
            "n_donors": int(len(d_abs)),
        }
    elif m in runs_avail:
        d_abs = per_donor_runs.loc[m, "abs_slope"].to_numpy()
        nums["slope"][ARM_LAB[m]] = {
            "abs_mean_rounds": float(pd_runs_orig15[pd_runs_orig15.method == m].lfc_vs_delta_rg_slope.abs().mean()),
            "abs_median_donors": float(np.median(d_abs)),
            "signed_mean": float(pd_runs_orig15[pd_runs_orig15.method == m].lfc_vs_delta_rg_slope.mean()),
            "n_donors": int(len(d_abs)),
        }
    else:
        nums["slope"][ARM_LAB[m]] = {
            "abs_mean_rounds": abs(float(pd14_orig15.loc[m, "lfc_vs_delta_rg_slope"])),
            "signed_mean": float(pd14_orig15.loc[m, "lfc_vs_delta_rg_slope"]),
            "n_donors": 1,
        }

# ---------- b: Within-donor 1.5x -> 2.0x Spike-in Recall (5% FDR) vs Realized FDR at q < 0.05 ----------
ax_b = ax_mm(119.5, Y_ROW1, 57.3, H_ROW1)
S.fdr_zone(ax_b, xmax=5.0)
S.ref_line(ax_b, x=5.0, color=S.C_ALERT, lw=0.60)

pd_lin15 = pd14[(pd14.spike_fold == 1.5) & (pd14.analysis_scope == "Lineage_Covariate_OLS")].set_index("method")
pd_lin20 = pd14[(pd14.spike_fold == 2.0) & (pd14.analysis_scope == "Lineage_Covariate_OLS")].set_index("method")
pd_pool15 = pd14[(pd14.spike_fold == 1.5) & (pd14.analysis_scope == "Pooled_MixedLineage_OriginalAudit")].set_index("method")

for mk_c, col_c in [
    ("RAPID", S.C_SELF),
    ("Raw + r_g offset", S.method_color("Raw + r_g offset")),
    ("scVI-MI", S.method_color("scVI-MI")),
    ("Raw_Y (Unimputed)", S.C_RAW),
    ("Raw + Hurdle-CDR", S.method_color("Raw + Hurdle-CDR")),
    ("scVI", S.method_color("scVI")),
]:
    x15, y15 = float(pd_lin15.loc[mk_c, "actual_fdr_q05"] * 100.0), float(pd_lin15.loc[mk_c, "spike_rec_isofdr05"] * 100.0)
    x20, y20 = float(pd_lin20.loc[mk_c, "actual_fdr_q05"] * 100.0), float(pd_lin20.loc[mk_c, "spike_rec_isofdr05"] * 100.0)
    is_rap = mk_c == "RAPID"
    ax_b.annotate("", xy=(x20, y20), xytext=(x15, y15),
                  arrowprops=dict(arrowstyle="-|>", color=col_c, lw=1.15 if is_rap else 0.78,
                                  mutation_scale=6.8 if is_rap else 5.4, shrinkA=2.4, shrinkB=2.6),
                  zorder=5 if is_rap else 3)
    ax_b.scatter([x15], [y15], s=24 if is_rap else 15, marker="o", facecolor="white", edgecolor=col_c,
                 lw=1.0 if is_rap else 0.80, zorder=6 if is_rap else 4)
    ax_b.scatter([x20], [y20], s=34 if is_rap else 19, marker="o", facecolor=col_c,
                 edgecolor=S.stroke_color(col_c, 0.45) if is_rap else "white",
                 lw=0.60 if is_rap else 0.40, zorder=7 if is_rap else 4.5)

# Unadjusted pooled 1.5x points (open diamonds 'D')
for mk_p, col_p in [
    ("RAPID", S.C_DICT),
    ("Raw + r_g offset", S.method_color("Raw + r_g offset")),
    ("scImpute", S.method_color("scImpute")),
]:
    ax_b.scatter([float(pd_pool15.loc[mk_p, "actual_fdr_q05"] * 100.0)],
                 [float(pd_pool15.loc[mk_p, "spike_rec_isofdr05"] * 100.0)],
                 s=15, marker="D", facecolor="white", edgecolor=col_p, lw=0.80, zorder=3.8)

# Point-estimate imputers clustered at (87-96% FDR, ~0% recall): neat neutral slate circles
for mk_b, df_b in [
    ("MAGIC", pd_lin15),
    ("DCA", pd_lin15),
    ("SAVER-MI", pd_lin15),
    ("Sanity-MI", pd_lin15),
    ("RECODE", pd_pool15),
    ("ALRA", pd_lin15),
    ("SAVER", pd_lin15),
    ("Sanity", pd_lin15),
]:
    ax_b.scatter([float(df_b.loc[mk_b, "actual_fdr_q05"] * 100.0)],
                 [float(df_b.loc[mk_b, "spike_rec_isofdr05"] * 100.0)],
                 s=14, marker="o", facecolor="white", edgecolor="#9AA6B2", lw=0.75, zorder=3.4)

for (xy_x, xy_y), (tx, ty), t_lbl, t_fw, tha in [
    ((2.22, 44.7), (7.0, 53.5), "RAPID", "bold", "left"),
    ((44.49, 69.2), (24.0, 74.8), "Raw + $r_g$ offset", "normal", "left"),
    ((38.17, 44.6), (45.0, 53.5), "$r_g$ offset (unadjusted)", "normal", "left"),
    ((12.29, 42.0), (15.5, 31.5), "scVI (MI)", "normal", "left"),
    ((43.8, 29.2), (50.5, 34.0), "Raw", "normal", "left"),
    ((93.55, 70.4), (88.5, 70.5), "scVI", "normal", "right"),
    ((69.33, 10.1), (53.5, 21.5), "scImpute (unadjusted)", "normal", "left"),
    ((85.5, 0.02), (85.5, 13.0), "MAST", "normal", "center"),
    ((88.0, 0.80), (79.2, 4.0), "Point-estimate imputers", "normal", "right"),
]:
    ax_b.annotate(t_lbl, xy=(xy_x, xy_y), xytext=(tx, ty),
                  fontsize=S.FS_TICK, color=S.C_LABEL, fontweight=t_fw,
                  ha=tha, va="center", linespacing=0.95,
                  arrowprops=dict(arrowstyle="-", color="#9AA6B2", lw=0.35, shrinkA=0.5, shrinkB=2.0),
                  zorder=8)

leg_c = [
    Line2D([0], [0], ls="none", marker="o", ms=3.8, mfc="white", mec=S.C_LABEL, mew=0.85, label="1.5× spike-in"),
    Line2D([0], [0], ls="none", marker="o", ms=4.2, mfc=S.C_LABEL, mec="white", mew=0.40, label="2.0× spike-in"),
    Line2D([0], [0], ls="none", marker="D", ms=3.5, mfc="white", mec="#737D87", mew=0.80, label="1.5× (unadjusted)"),
]
ax_b.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(0.52, 0.45), fontsize=S.FS_LEGEND, frameon=False,
            handletextpad=0.25, labelspacing=0.18)
ax_b.set_xlim(-3.0, 102.0)
ax_b.set_ylim(-4.0, 82.0)
ax_b.set_xticks([0, 5, 25, 50, 75, 100])
ax_b.set_yticks([0, 25, 50, 75])
ax_b.tick_params(axis="both", labelsize=S.FS_TICK)
ax_b.set_xlabel("Realized FDR at nominal q < 0.05 (%)", fontsize=S.FS_AXIS)
ax_b.set_ylabel("Spike-in recall at 5% FDR (%)", fontsize=S.FS_AXIS)
put_letter(X_LET_R, 5.4, "b")

r_fdr_don = sf[sf.method == RAPID_SF].groupby("donor_id").actual_fdr_q05.mean() * 100
w_fdr_don = sf[sf.method == RAW_SF].groupby("donor_id").actual_fdr_q05.mean().reindex(r_fdr_don.index) * 100
d_tests["actual_fdr"] = {
    "p": float(wilcoxon(r_fdr_don - w_fdr_don).pvalue),
    "n_donors": int(len(r_fdr_don)),
    "rapid_better": int(((r_fdr_don - w_fdr_don) < 0).sum()),
}
nums["paired_wilcoxon_tests"] = d_tests
nums["pd_spikein_full_audit_p14"] = {
    f"{sf_k}x|{sc_k}": {
        r_p.method: {
            "null_fp_q05": round(float(r_p.null_fp_q05), 4),
            "actual_fdr_q05_pct": round(float(r_p.actual_fdr_q05 * 100.0), 4),
            "spike_recall_q05_pct": round(float(r_p.spike_recall_q05 * 100.0), 4),
            "spike_rec_fdr05_pct": round(float(r_p.spike_rec_isofdr05 * 100.0), 4),
            "spike_auprc": round(float(r_p.spike_auprc), 4) if pd.notna(r_p.spike_auprc) else None,
            "lfc_vs_delta_rg_slope": round(float(r_p.lfc_vs_delta_rg_slope), 4),
        }
        for r_p in grp_p.itertuples()
    }
    for (sf_k, sc_k), grp_p in pd14.groupby(["spike_fold", "analysis_scope"])
}
nums["null"] = {
    ARM_LAB[m]: {
        "null_fp": float(pd14_orig15.loc[m, "null_fp_q05"]),
        "actual_fdr": float(pd14_orig15.loc[m, "actual_fdr_q05"]),
        "recall_q05": float(pd14_orig15.loc[m, "spike_recall_q05"]),
        "spike_rec_fdr05": float(pd14_orig15.loc[m, "spike_rec_isofdr05"]),
    }
    for m in ARMS if m in pd14_orig15.index
}

c10_f = pd_cur[np.isclose(pd_cur.p, 0.10)].copy()
g_curve_nums = {
    "deep_raw_p050_rec_fdr05": float(pd_cur[(np.isclose(pd_cur.p, 0.50)) & (pd_cur.method == "Raw_Y")].mean_rec_fdr05_Tq.iloc[0]),
    "deep_raw_p025_rec_fdr05": float(pd_cur[(np.isclose(pd_cur.p, 0.25)) & (pd_cur.method == "Raw_Y")].mean_rec_fdr05_Tq.iloc[0]),
}
for m_k in c10_f.method.unique():
    sub_c = c10_f[c10_f.method == m_k]
    g_curve_nums[m_k] = {
        "rec_fdr05": float(sub_c.mean_rec_fdr05_Tq.iloc[0]),
        "nominal_fdr_q05": float(sub_c.nominal_fdr_q05.iloc[0]),
    }
nums["pd_6lineage_curves_p010"] = g_curve_nums


# ==============================================================================
# Row 2 (c, d):
#   c: Bidirectional uneven-lane RAB1A CRISPR Perturb-seq Mirror Volcanos + Dumbbell
#   d: Multi-lineage Human Immune Donor Fidelity Dot-Matrix (zooming B cells -> 4e)
# ==============================================================================
sh_cr = cr14[cr14["panel"] == "Shared_2000_HVG"].copy()


def _get_crispr_row(design_k, method_k, engine_k=None):
    if method_k == "RAPID_JointPrior":
        q = sh_cr[(sh_cr.design == design_k) & (sh_cr.method == "RAPID_LaneAware_JointPrior+BootRg (Known-p, CountDraws)") & (sh_cr.test_engine == engine_k)]
        return q.iloc[0]
    if method_k == "RAPID_PerLane":
        q = sh_cr[(sh_cr.design == design_k) & (sh_cr.method == "RAPID_LaneAware_PerLane (Known-p, CountDraws)") & (sh_cr.test_engine == engine_k)]
        return q.iloc[0]
    if method_k in ("Raw_Y", "Raw + Hurdle-CDR"):
        q = sh_cr[(sh_cr.design == design_k) & (sh_cr.method == method_k)]
        if engine_k is not None:
            q = q[q.test_engine == engine_k]
        return q.iloc[0]
    q = vol_sum_sota[(vol_sum_sota.design == design_k) & (vol_sum_sota.method == method_k)]
    return q.iloc[0]


CRISPR_C_METHODS = [
    ("RAPID_JointPrior", "welch", "RAPID, shared prior (Welch)"),
    ("RAPID_JointPrior", "wilcoxon", "RAPID, shared prior (Wilc.)"),
    ("RAPID_PerLane", "welch", "RAPID, independent prior"),
    ("Raw_Y", "welch", "Raw"),
    ("Raw_Y", "wilcoxon", "Raw Wilc."),
    ("Raw + Hurdle-CDR", "hurdle_cdr", "MAST hurdle"),
    ("scImpute", None, "scImpute"),
    ("MAGIC", None, "MAGIC"),
    ("ALRA", None, "ALRA"),
    ("scVI", None, "scVI"),
    ("scFoundation", None, "scFound."),
    ("SAVER", None, "SAVER"),
    ("DCA", None, "DCA"),
    ("RECODE", None, "RECODE"),
    ("Sanity", None, "Sanity"),
    ("Sanity-MI", None, "Sanity (MI)"),
    ("AutoClass", None, "AutoClass"),
    ("DeepImpute", None, "DeepImpute"),
    ("scPRINT", None, "scPRINT"),
]
crispr_bidir_nums = {"KO_low_NT_deep": {}, "KO_deep_NT_low": {}}
for mk_e, eng_e, lbl_e in CRISPR_C_METHODS:
    r_fwd = _get_crispr_row("KO_low_NT_deep", mk_e, eng_e)
    r_rev = _get_crispr_row("KO_deep_NT_low", mk_e, eng_e)
    for dk_, rr_ in (("KO_low_NT_deep", r_fwd), ("KO_deep_NT_low", r_rev)):
        crispr_bidir_nums[dk_][lbl_e] = {
            "tp_q05": int(rr_["tp_q05"]),
            "fp_q05": int(rr_["fp_q05"]),
            "fdr_q05_pct": round(float(rr_["fdr_q05"] * 100.0), 3),
            "recall_q05": round(float(rr_["recall_q05"]), 4),
            "rec_fdr05_Tq": round(float(rr_["rec_fdr05_Tq"]), 4),
            "auprc_Tq": round(float(rr_["auprc_Tq"]), 4),
            "rab1a_called": bool(rr_["rab1a_called"]),
        }
nums["crispr_bidirectional_shared2000hvg"] = crispr_bidir_nums
nums["crispr_same_guide_null_nt025_vs_nt010"] = {
    f"{r_n.method}|{r_n.test_engine}": {"fp_q05": float(r_n.fp_q05), "fpr_q05": float(r_n.recall_q05)}
    for r_n in sh_cr[sh_cr.design == "Null_NT_0.25_vs_NT_0.10"].itertuples()
}

Y_ROW2 = 67.5
H_ROW2 = 36.8

# ---------- c (left): Bidirectional Mirror Volcanos on Shared 2,000 HVGs ----------
put_letter(X_LET_L, 64.5, "c")

genes_cr = np.asarray(cr_npz["genes"], dtype=str)
truth_cr = np.asarray(cr_npz["truth_Tq"], dtype=bool)
rab_idx = int(np.flatnonzero(genes_cr == "RAB1A")[0])

y_th_m = -np.log10(0.05)
mirror_audit = {}
for mi_c, (pref_m, m_hdr, is_rap_m) in enumerate([
    ("Raw", "Uneven raw", False),
    ("RAPID_JointPrior", "RAPID", True),
]):
    ax_mv = ax_mm(12.6 + mi_c * 24.4, Y_ROW2, 22.4, H_ROW2)
    lf_f = np.asarray(cr_npz[f"{pref_m}__KO_low_NT_deep__lfc"], dtype=float)
    q_f = np.asarray(cr_npz[f"{pref_m}__KO_low_NT_deep__q"], dtype=float)
    lf_r = np.asarray(cr_npz[f"{pref_m}__KO_deep_NT_low__lfc"], dtype=float)
    q_r = np.asarray(cr_npz[f"{pref_m}__KO_deep_NT_low__q"], dtype=float)

    ax_mv.set_yscale("symlog", linthresh=2.5, linscale=0.80)
    ax_mv.axhline(0.0, color=S.C_LABEL, lw=0.60, zorder=4.5)
    ax_mv.axhline(y_th_m, color=S.C_ALERT, ls=(0, (2.4, 1.4)), lw=0.50, zorder=4.2)
    ax_mv.axhline(-y_th_m, color=S.C_ALERT, ls=(0, (2.4, 1.4)), lw=0.50, zorder=4.2)
    ax_mv.axvline(0.0, color="#D0D6DC", ls=":", lw=0.45, zorder=0.8)

    for sgn, lf_vec, q_vec, d_tag in [(+1.0, lf_f, q_f, "KO_low_NT_deep"), (-1.0, lf_r, q_r, "KO_deep_NT_low")]:
        xp = np.clip(lf_vec, -4.3, 4.3)
        yp = sgn * np.minimum(-np.log10(np.maximum(q_vec, 1e-26)), 26.0)
        cal = q_vec < 0.05
        m_null = ~cal
        m_tp = cal & truth_cr
        m_fp = cal & (~truth_cr)
        ax_mv.scatter(xp[m_null], yp[m_null], s=1.6, color="#D8DEE4", alpha=0.55, lw=0, zorder=1, rasterized=True)
        ax_mv.scatter(xp[m_tp], yp[m_tp], s=3.0, color=S.C_SELF, alpha=0.85, lw=0, zorder=3.2, rasterized=True)
        if m_fp.any():
            ax_mv.scatter(xp[m_fp], yp[m_fp], s=3.0 if is_rap_m else 2.6, color=S.C_SMOOTH,
                          alpha=0.86 if is_rap_m else 0.78, lw=0, zorder=3.8, rasterized=True)

        ax_mv.scatter([xp[rab_idx]], [yp[rab_idx]], s=24, marker="*", facecolor="#E2B84B",
                      edgecolor=S.C_LABEL, lw=0.45, zorder=7)
        mirror_audit[f"{pref_m}|{d_tag}"] = {
            "tp_q05": int(m_tp.sum()),
            "fp_q05": int(m_fp.sum()),
            "rab1a_lfc": round(float(lf_vec[rab_idx]), 4),
            "rab1a_neglog10q": round(float(-np.log10(max(float(q_vec[rab_idx]), 1e-300))), 2),
        }

    ax_mv.set_title(m_hdr, loc="center", fontsize=S.FS_TITLE, pad=2.4, color=S.C_LABEL, fontweight="normal")
    for sp in ax_mv.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.45)
        sp.set_edgecolor("#C8D0D8")
    ax_mv.set_xlim(-4.6, 4.6)
    ax_mv.set_ylim(-38.0, 38.0)
    ax_mv.set_xticks([-3, 0, 3])
    ax_mv.set_xticklabels(["−3", "0", "3"], fontsize=S.FS_TICK)
    ax_mv.set_yticks([-20, -2, 0, 2, 20])
    if mi_c == 0:
        ax_mv.set_yticklabels(["20", "2", "0", "2", "20"], fontsize=S.FS_TICK)
        ax_mv.set_ylabel("KD 25% ← |$-\\log_{10} q$| → KD 10%", fontsize=S.FS_AXIS, labelpad=1.5)
        ax_mv.set_xlabel("$\\log_2$ FC (KD vs NT)", fontsize=S.FS_AXIS, x=1.04)
    else:
        ax_mv.set_yticklabels([])
    ax_mv.minorticks_off()
    ax_mv.tick_params(axis="both", length=1.6, pad=1.2)

nums["crispr_mirror_volcano_2000hvg"] = mirror_audit

# ---------- c (right): Compact Bidirectional Dumbbell Recall ----------
ax_cb = ax_mm(79.0, Y_ROW2, 27.3, H_ROW2)
eq25_raw = float(sh_cr[(sh_cr.design == "Equal_p0.25") & (sh_cr.method == "Raw_Y") & (sh_cr.test_engine == "welch")]["rec_fdr05_Tq"].iloc[0]) * 100.0

DUMB_ROWS = [
    ("RAPID_JointPrior", "welch", "RAPID (Welch)", S.C_SELF, True),
    ("RAPID_JointPrior", "wilcoxon", "RAPID (Wilc.)", S.C_MLP, True),
    ("Raw_Y", "welch", "Uneven raw", S.C_RAW, False),
    ("scImpute", None, "scImpute", S.method_color("scImpute"), False),
    ("Raw + Hurdle-CDR", "hurdle_cdr", "MAST", S.method_color("Raw + Hurdle-CDR"), False),
    ("scVI", None, "scVI", S.method_color("scVI"), False),
    ("SAVER", None, "SAVER", S.method_color("SAVER"), False),
    ("DCA", None, "DCA", S.method_color("DCA"), False),
    ("MAGIC", None, "MAGIC", S.method_color("MAGIC"), False),
    ("scFoundation", None, "scFound.", S.method_color("scFoundation"), False),
]
ax_cb.axvline(eq25_raw, color=S.C_TRUTH, lw=0.70, ls="--", zorder=1)
for ri_d, (mk_d, eng_d, lb_d, col_d, is_rap_d) in enumerate(DUMB_ROWS):
    f_row = _get_crispr_row("KO_low_NT_deep", mk_d, eng_d)
    r_row = _get_crispr_row("KO_deep_NT_low", mk_d, eng_d)
    rf_v, rr_v = float(f_row.rec_fdr05_Tq * 100.0), float(r_row.rec_fdr05_Tq * 100.0)
    ax_cb.plot([rf_v, rr_v], [ri_d, ri_d], color=col_d, lw=1.25 if is_rap_d else 0.85, zorder=3)
    ax_cb.scatter([rf_v], [ri_d], s=18 if is_rap_d else 11, facecolor=col_d, edgecolor="white", lw=0.35, zorder=4.5)
    ax_cb.scatter([rr_v], [ri_d], s=16 if is_rap_d else 10, facecolor="white", edgecolor=col_d, lw=0.85, zorder=4.2)

ax_cb.set_xlim(-2.0, 45.0)
ax_cb.set_ylim(len(DUMB_ROWS) - 0.4, -0.6)
ax_cb.set_yticks(range(len(DUMB_ROWS)))
ax_cb.set_yticklabels([x[2] for x in DUMB_ROWS], fontsize=S.FS_TICK, color=S.C_LABEL)
for ri_d, tl in enumerate(ax_cb.get_yticklabels()):
    if DUMB_ROWS[ri_d][4]:
        tl.set_color(S.C_LABEL)
        tl.set_fontweight("bold")
ax_cb.tick_params(axis="y", length=0, pad=1.8)
ax_cb.set_xticks([0, 20, 40])
ax_cb.tick_params(axis="x", labelsize=S.FS_TICK, length=1.6, pad=1.2)
ax_cb.set_xlabel("5%-FDR recall (%)", fontsize=S.FS_AXIS, labelpad=1.8)
for sp in ("top", "right"):
    ax_cb.spines[sp].set_visible(False)

h_c_leg = [
    Line2D([], [], ls="", marker="o", ms=3.5, mfc=S.C_LABEL, mec="white", mew=0.30, label="KD 10% / NT 25%"),
    Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=S.C_LABEL, mew=0.80, label="KD 25% / NT 10%"),
    Line2D([], [], ls="--", lw=0.75, color=S.C_TRUTH, label="Equal 25% raw"),
    Line2D([], [], ls="", marker="o", ms=3.4, mfc=S.C_SELF, mec="none", label="True pos."),
    Line2D([], [], ls="", marker="o", ms=3.4, mfc=S.C_SMOOTH, mec="none", label="False pos."),
    Line2D([], [], ls="", marker="*", ms=4.8, mfc="#E2B84B", mec=S.C_LABEL, mew=0.40, label="$\\it{RAB1A}$"),
]
fig.legend(handles=h_c_leg, loc="upper center", bbox_to_anchor=(55.5 / 180.0, 1.0 - 113.2 / H),
           ncol=6, fontsize=S.FS_LEGEND, frameon=False, handlelength=0.95, handletextpad=0.16, columnspacing=0.38)


# ---------- d: Multi-Lineage Human Immune Donor Response Fidelity Dot-Matrix ----------
KANG_METHODS = [
    "RAPID-Dict (blind)",
    "r_g-offset edgeR",
    "Raw Pseudobulk",
    "scVI-MI",
    "SAVER-MI",
    "SAVER",
    "scVI",
    "Sanity",
    "DCA",
    "MAGIC",
    "RECODE",
    "ALRA",
]
KANG_DISP = {
    "RAPID-Dict (blind)": "RAPID",
    "RAPID (uniform r=p_hat)": "RAPID (uniform r=p_hat)",
    "r_g-offset edgeR": "$r_g$-offset edgeR",
    "Raw Pseudobulk": "Raw pseudobulk",
    "scVI-MI": "scVI (MI)",
    "SAVER-MI": "SAVER (MI)",
    "SAVER": "SAVER",
    "scVI": "scVI",
    "Sanity": "Sanity",
    "DCA": "DCA",
    "MAGIC": "MAGIC",
    "RECODE": "RECODE",
    "ALRA": "ALRA",
}

k_blind_edger = k14[
    (k14.gene_panel == "Blind_2000HVG")
    & (k14.lineage_scope == "All_8_Lineages")
    & (k14.test_engine == "Paired_Donor_edgeR_QLF")
].copy()
k_all8590_edger = k14[
    (k14.gene_panel == "All_Expressed_8590")
    & (k14.lineage_scope == "All_8_Lineages")
    & (k14.test_engine == "Paired_Donor_edgeR_QLF")
].copy()

SINGLE_DESIGN_D = "Confounded_Stim0.10_Ctrl0.50"
ht_single = k_blind_edger[k_blind_edger.design == SINGLE_DESIGN_D].set_index("method")
ht_8590_single = k_all8590_edger[k_all8590_edger.design == SINGLE_DESIGN_D].set_index("method")
HET_DES = [
    ("Confounded_Stim0.10_Ctrl0.50", "Stim 0.10", "^"),
    ("Confounded_Stim0.50_Ctrl0.10", "Ctrl 0.10", "D"),
    ("Balanced_p0.10", "Bal. 0.10", "s"),
]
pv_hr = k_blind_edger.pivot_table(index="method", columns="design", values="median_across_donor_r", aggfunc="mean")
pv_hr["mean_3"] = pv_hr[[d for d, _, _ in HET_DES]].mean(axis=1)

kang_het_nums = {}
for m_k in KANG_METHODS:
    if m_k not in ht_single.index:
        continue
    sd_rat = float(ht_single.loc[m_k, "inter_donor_sd_ratio"])
    acr_r = float(ht_single.loc[m_k, "median_across_donor_r"])
    id_acc = float(ht_single.loc[m_k, "donor_top1_id_acc"] * 100.0)
    kang_het_nums[KANG_DISP[m_k]] = {
        "design": SINGLE_DESIGN_D,
        "n_lineages": 8,
        "inter_donor_sd_ratio_2000hvg": round(sd_rat, 4),
        "across_donor_pearson_r_2000hvg": round(acr_r, 4),
        "mean_3_designs_across_donor_r_2000hvg": round(float(pv_hr.loc[m_k, "mean_3"]), 4),
        "donor_top1_id_acc_pct_2000hvg": round(id_acc, 2),
        "inter_donor_sd_ratio_8590genes": round(float(ht_8590_single.loc[m_k, "inter_donor_sd_ratio"]), 4) if m_k in ht_8590_single.index else None,
        "donor_top1_id_acc_pct_8590genes": round(float(ht_8590_single.loc[m_k, "donor_top1_id_acc"] * 100.0), 2) if m_k in ht_8590_single.index else None,
    }

KANG_LINS = [
    ("CD4 T cells", "CD4 T"),
    ("CD8 T cells", "CD8 T"),
    ("NK cells", "NK"),
    ("B cells", "B cells"),
    ("CD14+ Monocytes", "CD14 Mono"),
    ("FCGR3A+ Monocytes", "FCGR3A Mono"),
    ("Dendritic cells", "DC"),
    ("All_8_Lineages", "Cohort mean"),
]
KANG_COLS = [
    ("RAPID-Dict (blind)", "RAPID", True),
    ("SAVER-MI", "SAVER (MI)", False),
    ("SAVER", "SAVER", False),
    ("Sanity", "Sanity", False),
    ("DCA", "DCA", False),
    ("MAGIC", "MAGIC", False),
    ("ALRA", "ALRA", False),
    ("scVI", "scVI", False),
    ("r_g-offset edgeR", "$r_g$-off. edgeR", False),
    ("Raw Pseudobulk", "Raw pseudobulk", False),
    ("scVI-MI", "scVI (MI)", False),
]

sub_kl = kl14[
    (kl14.gene_panel == "Blind_2000HVG")
    & (kl14.design == SINGLE_DESIGN_D)
    & (kl14.test_engine == "Paired_Donor_edgeR_QLF")
]
piv_sd = sub_kl.pivot(index="cell_type", columns="method", values="inter_donor_sd_ratio")
piv_r = sub_kl.pivot(index="cell_type", columns="method", values="median_across_donor_r")

n_kr, n_kc = len(KANG_LINS), len(KANG_COLS)
sd_mat, r_mat = np.zeros((n_kr, n_kc)), np.zeros((n_kr, n_kc))
per_lin_matrix_nums = {}
for ri, (lk, l_disp) in enumerate(KANG_LINS):
    per_lin_matrix_nums[l_disp] = {}
    for ci, (mk, m_disp, _) in enumerate(KANG_COLS):
        if lk == "All_8_Lineages":
            sd_v = float(ht_single.loc[mk, "inter_donor_sd_ratio"])
            r_v = float(ht_single.loc[mk, "median_across_donor_r"])
        else:
            sd_v = float(piv_sd.loc[lk, mk])
            r_v = float(piv_r.loc[lk, mk])
        sd_mat[ri, ci] = sd_v
        r_mat[ri, ci] = r_v
        per_lin_matrix_nums[l_disp][m_disp] = {"sd_ratio": round(sd_v, 4), "pearson_r": round(r_v, 4)}

ax_d = ax_mm(123.3, Y_ROW2, 53.5, H_ROW2)
ax_d.set_facecolor("#FFFFFF")
ax_d.axhline(n_kr - 1.5, color="#8C959F", lw=0.50, ls="-", zorder=2)

gx_k, gy_k = np.meshgrid(np.arange(n_kc), np.arange(n_kr))
log2_sd = np.clip(np.log2(np.maximum(sd_mat, 0.10)), -1.20, 1.20)
dot_sz_k = 6.0 + 48.0 * np.clip((r_mat - 0.08) / 0.72, 0.0, 1.0)
ax_d.scatter(gx_k.ravel(), gy_k.ravel(), s=dot_sz_k.ravel(), c=log2_sd.ravel(),
             cmap=S.CMAP_DIV, vmin=-1.20, vmax=1.20, edgecolor="#525B66", lw=0.55, zorder=3)

ax_d.set_xlim(-0.55, n_kc - 0.45)
ax_d.set_ylim(n_kr - 0.42, -0.58)
ax_d.set_yticks(range(n_kr))
ax_d.set_yticklabels([l for _, l in KANG_LINS], fontsize=S.FS_TICK, color=S.C_LABEL)
for ri, tl in enumerate(ax_d.get_yticklabels()):
    if ri == n_kr - 1:
        tl.set_fontweight("bold")
ax_d.set_xticks(range(n_kc))
ax_d.set_xticklabels([l for _, l, _ in KANG_COLS], rotation=42, ha="right", rotation_mode="anchor",
                     fontsize=S.FS_TICK, color=S.C_LABEL)
for ci, tl in enumerate(ax_d.get_xticklabels()):
    if ci == 0:
        tl.set_color(S.C_LABEL)
        tl.set_fontweight("bold")
ax_d.tick_params(axis="both", length=0, pad=1.8)
ax_d.grid(False)
for sp in ax_d.spines.values():
    sp.set_visible(True)
    sp.set_linewidth(0.45)
    sp.set_edgecolor("#C8D0D8")
put_letter(X_LET_R, 64.5, "d")

ax_dl = ax_mm(112.5, 118.2, 33.5, 3.8)
ax_dl.axis("off")
ax_dl.text(0.0, 0.5, "Donor r:", transform=ax_dl.transAxes, fontsize=S.FS_TICK, va="center", ha="left", color=S.C_LABEL)
for rv_i, xp_i in [(0.2, 0.34), (0.5, 0.57), (0.8, 0.82)]:
    sz_i = 6.0 + 48.0 * np.clip((rv_i - 0.08) / 0.72, 0.0, 1.0)
    ax_dl.scatter([xp_i], [0.52], s=sz_i, facecolor="#F7F7F7", edgecolor="#525B66", lw=0.55,
                  transform=ax_dl.transAxes, clip_on=False)
    ax_dl.text(xp_i + 0.055, 0.5, f"{rv_i:.1f}", transform=ax_dl.transAxes,
               fontsize=S.FS_TICK, va="center", ha="left", color=S.C_LABEL)

cax_d4 = ax_mm(151.8, 119.3, 25.0, 1.5)
cb_d4 = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-1.20, 1.20), cmap=S.CMAP_DIV),
                     cax=cax_d4, orientation="horizontal", ticks=[-1.0, 0.0, 1.0])
cb_d4.ax.set_xticklabels(["0.5×", "1.0×", "2.0×"], fontsize=S.FS_TICK)
cb_d4.ax.tick_params(labelsize=S.FS_TICK, length=1.3, pad=1.0, width=0.40)
cb_d4.outline.set_linewidth(0.35)
cb_d4.outline.set_edgecolor("#737D87")
cax_d4.text(0.5, 1.32, "Inter-donor s.d. ratio", transform=cax_d4.transAxes,
            fontsize=S.FS_TICK, ha="center", va="bottom", color=S.C_LABEL)

nums["kang_donor_heterogeneity"] = {
    "n_lineages": 8,
    "single_design_fig4d": SINGLE_DESIGN_D,
    "summary": kang_het_nums,
    "per_lineage_fidelity_matrix": per_lin_matrix_nums,
    "across_donor_r_by_design_2000hvg": pv_hr.rename(index=KANG_DISP).round(4).to_dict(),
    "all_designs_sd_and_id_2000hvg": {
        d_k: {
            KANG_DISP.get(r_h.method, r_h.method): {
                "inter_donor_sd_ratio": round(float(r_h.inter_donor_sd_ratio), 4),
                "donor_top1_id_acc_pct": round(float(r_h.donor_top1_id_acc * 100.0), 2),
                "median_across_donor_r": round(float(r_h.median_across_donor_r), 4),
            }
            for r_h in grp_h.itertuples()
        }
        for d_k, grp_h in k_blind_edger.groupby("design")
    },
}


# ==============================================================================
# Row 3 (e): Full-width B-cell 8-donor x 10-ISG IFN-beta response deviation heatmaps
# ==============================================================================
SHOW_GENES = [str(g) for g in k15_npz["Asym_10_25__genes"]]
donor_labels = [str(i + 1) for i in range(8)]
km_asym = k15_met[k15_met["panel_version"] == "Asym_10_25"].set_index("method")

G_SHOW_M = [
    ("Full_Truth", "Full_Truth", "Full depth"),
    ("Raw Pseudobulk", "Raw_Pseudobulk", "Uneven raw"),
    ("RAPID-Dict", "RAPID", "RAPID"),
    ("SAVER", "SAVER", "SAVER"),
    ("scVI", "scVI", "scVI"),
    ("MAGIC", "MAGIC", "MAGIC"),
]

hm_nums = {}
x0_e = 12.6
w_blk = 24.61
gap_blk = 3.31
y_e = 131.0
h_e = 38.8

for bi, (m_key, _, m_title) in enumerate(G_SHOW_M):
    npz_key = "RAPID_Dict" if m_key == "RAPID-Dict" else m_key.replace(" ", "_")
    ax_hm = ax_mm(x0_e + bi * (w_blk + gap_blk), y_e, w_blk, h_e)
    dev_m = np.asarray(k15_npz[f"Asym_10_25__{npz_key}__varmatched_dev"], dtype=float)
    r_row = km_asym.loc[m_key]
    sd_keep = float(r_row["per_draw_sd_retained_median_pct"])
    r_med = float(r_row["mean_r_vs_truth"])
    mae_m = float(r_row["dev_mae_varmatched"])
    hm_nums[m_title] = {
        "n_draws": int(r_row["n_draws"]),
        "median_sd_retained_pct": round(sd_keep, 1),
        "per_draw_sd_retained_mean_pct": round(float(r_row["per_draw_sd_retained_mean_pct"]), 1),
        "legacy_postmean_rb_sd_median_pct": round(float(r_row["legacy_postmean_rb_sd_median_pct"]), 1),
        "mean_r_vs_truth": round(r_med, 3),
        "median_r_vs_truth": round(float(r_row["median_r_vs_truth"]), 3),
        "dev_mae_varmatched": round(mae_m, 3),
        "dev_mae_postmean": round(float(r_row["dev_mae_postmean"]), 3),
    }

    ax_hm.imshow(dev_m, aspect="auto", cmap=S.CMAP_DIV, vmin=-1.20, vmax=1.20, interpolation="nearest")
    for sp_v in ax_hm.spines.values():
        sp_v.set_visible(True)
        sp_v.set_linewidth(0.45)
        sp_v.set_edgecolor("#8C959F")
    ax_hm.set_xticks(range(8))
    ax_hm.set_xticklabels(donor_labels, fontsize=S.FS_TICK, color=S.C_LABEL, rotation=0)
    ax_hm.tick_params(axis="x", length=1.5, pad=1.2)
    if bi == 0:
        ax_hm.set_yticks(range(len(SHOW_GENES)))
        ax_hm.set_yticklabels(SHOW_GENES, fontsize=S.FS_TICK, fontstyle="italic", color=S.C_LABEL)
        ax_hm.tick_params(axis="y", length=1.6, pad=1.5)
    else:
        ax_hm.set_yticks([])

    ax_hm.set_title(
        m_title,
        loc="center",
        fontsize=S.FS_TITLE,
        pad=2.6,
        color=S.C_LABEL,
        fontweight="normal",
    )

put_letter(X_LET_L, 128.0, "e")
fig.text(((x0_e + 176.8) * 0.5) / 180.0, 1.0 - (y_e + h_e + 4.2) / H, "Donor",
         fontsize=S.FS_AXIS, color=S.C_LABEL, ha="center", va="top")
S.ref_colorbar(fig, 140.8, y_e + h_e + 6.4, H, -1.20, 1.20, [-1.0, 0.0, 1.0],
               "Donor Δlog response shift", cmap=S.CMAP_DIV, w_mm=36.0, h_mm=1.6)

nums["donor_isg_heatmap_bcells"] = hm_nums
nums["donor_isg_heatmap_bcells_all_p15"] = {
    f"{pv_k}|{r_km.method}": {
        "n_draws": int(r_km.n_draws),
        "mean_r_vs_truth": round(float(r_km.mean_r_vs_truth), 4),
        "per_draw_sd_retained_median_pct": round(float(r_km.per_draw_sd_retained_median_pct), 2),
        "legacy_postmean_rb_sd_median_pct": round(float(r_km.legacy_postmean_rb_sd_median_pct), 2),
        "dev_mae_varmatched": round(float(r_km.dev_mae_varmatched), 4),
    }
    for pv_k, grp_km in k15_met.groupby("panel_version")
    for r_km in grp_km.itertuples()
}

S.save(fig, os.path.join(D.OUT, "Fig4"))
D.record("fig4", nums)
print("done Fig4")
