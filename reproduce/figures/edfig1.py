"""Extended Data Fig. 1 | Empirical molecule-detection variance, amplification curve fitting, reference-free library detection and cross-library conservation.
a, Empirical variance partition (25% and 10% reads) and ZTNB per-molecule read-count total variation distance across all eight benchmark 10x libraries (221.1 million transcripts).
b, Empirical UMI retention at 25% reads versus fitted pre-truncation read multiplicity mu_g across 16,000 gene-library pairs.
c, Standalone reference-free RAPID estimates of library molecules detected versus empirical detection across 57 physical and subsampled runs compared with duplicate-read saturation.
d, Genome-wide Pearson correlation of r_g across the six human datasets at 50%, 25% and 10% reads.
e, Cross-library r_g Pearson correlation summary across 15 human library pairs grouped by tissue and barcoding chemistry.
f, Per-gene |r_hat_g - r_g,emp| MAE across target-fold, reference-free and chemistry-profile RAPID modes versus uniform saturation over 18 LOLO settings and 11 physical 10x runs.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon, pearsonr
import marsilea as ma
import marsilea.plotter as mp
import rapid_style as S
import rapid_data as D
import astra_panels as LR

S.setup()

ds = D.load("C_*/03_P6_downsample_check_33组官方逐元素零差异核验.csv")
bam = D.load("B_*/wave0_directions/dir3b_bam_equivalence.csv").iloc[0]
cons = D.load("A_*/stageB_rg_cross_lib_conservation.csv")
atlas = D.load("B_*/wave0_directions/dir3_blindspot_gene_atlas.csv")
emp = D.load_p12("p12_misspec_real_empirical_audit_8libs.csv")
paired_blind = D.load_p10("tables/paired_shallow_deep_blind_recovery.csv")
sat_aud = D.load_p14("p15_edfig1f_chemistry_matched_audit.csv")

H = 166.0 * 2704 / 1960
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


# ==============================================================================
# Row 1 (a, b): Empirical two-way variance partition (a) + PCR amplification fit (b)
# ==============================================================================
ax = ax_mm(14.0, 9.5, 88.0, 35.5)
LIB_ORD = [
    "pbmc8k",
    "pbmc_1k_v3",
    "pbmc_10k_protein_v3",
    "human_gbm_3pv3_wta",
    "a375_crispr_rab1a_v31",
    "mouse_neurons_10k_nextgem",
    "pbmc60k_hashing_gemx",
    "mouse_neurons_10k_gemx",
]
LIB_NM = {
    "pbmc8k": "PBMC 8k (v2)",
    "pbmc_1k_v3": "PBMC 1k (v3)",
    "pbmc_10k_protein_v3": "PBMC 10k (v3)",
    "human_gbm_3pv3_wta": "Human GBM (v3)",
    "a375_crispr_rab1a_v31": "A375 (v3.1)",
    "mouse_neurons_10k_nextgem": "Mouse NextGEM",
    "pbmc60k_hashing_gemx": "PBMC 60k (GEM-X)",
    "mouse_neurons_10k_gemx": "Mouse GEM-X",
}
C_CELLTYPE = "#C25141"
xs_b = np.arange(len(LIB_ORD), dtype=float)
for k_p, (pv_d, dx_b, col_g, lbl_p) in enumerate([(0.25, -0.17, S.C_DICT, "25% reads"), (0.10, 0.17, S.C_SELF, "10% reads")]):
    sub_b = emp[np.isclose(emp.p_depth, pv_d)].set_index("library").reindex(LIB_ORD)
    fg = sub_b["var_frac_gene_identity"].to_numpy() * 100.0
    fc = sub_b["var_frac_celltype"].to_numpy() * 100.0
    ax.bar(xs_b + dx_b, fg, width=0.31, color=S._mix(col_g, "white", 0.06),
           edgecolor=S.stroke_color(col_g, 0.42), lw=0.45, label=f"Gene ({lbl_p})")
    ax.bar(xs_b + dx_b, fc, width=0.31, bottom=fg, color=S._mix(C_CELLTYPE, "white", 0.08),
           edgecolor=S.stroke_color(C_CELLTYPE, 0.42), lw=0.45,
           label="Cell type" if k_p == 1 else None)
long_anova = LR.anova(ax)
ax.set_xticks([*xs_b, 8.43])
ax.set_xticklabels(["PBMC\n8k (v2)", "PBMC\n1k (v3)", "PBMC\n10k (v3)", "GBM\n(v3)", "A375\n(v3.1)", "Mouse\nNextGEM", "PBMC\n60k\nGEM-X", "Mouse\nGEM-X", "PacBio\nRevio"], fontsize=S.FS_TICK, linespacing=1.8)
ax.tick_params(axis="y", labelsize=S.FS_TICK)
ax.set_xlim(-0.62, 9.36)
ax.set_ylim(0, 100)
ax.set_ylabel("Detection variance\nexplained (%)", fontsize=S.FS_AXIS, linespacing=1.5)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, columnspacing=0.85, handletextpad=0.30,
          fontsize=S.FS_TICK, frameon=False, handlelength=0.95)
S.panel_label(fig, ax, "a", dx=-0.060, dy=0.015 * 166/H)
fig.texts[-1].set_zorder(4)  # keep the panel letter independent of the adjacent panel


# ---------- b: Single-library read-level detection vs PCR amplification mu_g ----------
CMAP_HEX = LinearSegmentedColormap.from_list(
    "rapid_hex_teal_slate",
    ["#D8EAE6", "#7FB6B2", "#367887", "#1C4366"],
    N=256,
)
a25 = atlas[atlas.p == 0.25]
ax_b = ax_mm(119.5, 9.5, 46.5, 35.5)
hb = ax_b.hexbin(a25.sext_mu, a25.r_g_oracle * 100.0, xscale="log", gridsize=45, bins="log",
                 cmap=CMAP_HEX, mincnt=1, linewidths=0)
S.ref_line(ax_b, y=25.0, color=S.C_ALERT)
rho_e = float(a25[["sext_mu", "r_g_oracle"]].corr("spearman").iloc[0, 1])
r_sext_emp = float(a25[["r_g_sext", "r_g_oracle"]].corr("pearson").iloc[0, 1])
ax_b.set_xlabel("Pre-truncation multiplicity, $\\hspace{0.05}\\mu_{\\hspace{0.05}g}$", fontsize=S.FS_AXIS)
ax_b.set_ylabel("Empirical UMI retention\nat 25% reads (%)", fontsize=S.FS_AXIS, linespacing=1.35)
ax_b.set_ylim(0, 102)
ax_b.set_yticks([0, 25, 50, 75, 100])
ax_b.tick_params(labelsize=S.FS_TICK)
ax_b.legend(handles=[Line2D([0], [0], color=S.C_ALERT, ls=(0, (3, 2)), lw=0.7, label="Linear (25%)")],
            loc="upper left", fontsize=S.FS_TICK, frameon=False, handlelength=1.15, handletextpad=0.35)
cax_b = fig.add_axes([ax_b.get_position().x1 + 0.008, ax_b.get_position().y0, 0.010, ax_b.get_position().height])
cb_b = fig.colorbar(hb, cax=cax_b)
cb_b.set_label("Genes per bin", fontsize=S.FS_TICK, color=S.C_LABEL)
cb_b.ax.tick_params(labelsize=S.FS_TICK, width=0.45, length=1.6)
cb_b.outline.set_linewidth(0.4)
cb_b.outline.set_edgecolor("#737D87")
S.panel_label(fig, ax_b, "b", dx=-0.068, dy=0.015 * 166/H)

nums = {}
phys_df = paired_blind[paired_blind["domain"] == "Physical_Resequencing_12Libs"].copy()
phys_standalone = phys_df[phys_df["run_stage"].isin(["Shallow_Run_A", "Deep_Run_B", "Deep_Run_C"])].copy()
tenx_df = paired_blind[paired_blind["domain"] == "10x_8Benchmarks_4Depths"].copy()
r_phys_st, _ = pearsonr(phys_standalone["R_true_tube_GT"], phys_standalone["RAPID_blind_pcap"])
phys_lp_sub = phys_df[phys_df["run_stage"].isin(["Shallow_Run_A", "Deep_Run_B"])].copy()
r_phys_lp, _ = pearsonr(phys_lp_sub["R_true_tube_LP"], phys_lp_sub["RAPID_blind_pcap"])
mae_A = float(phys_df[phys_df["run_stage"] == "Shallow_Run_A"]["abs_err_RAPID_vs_GT"].mean())
mae_B = float(phys_df[phys_df["run_stage"] == "Deep_Run_B"]["abs_err_RAPID_vs_GT"].mean())
mae_phys_st = float(phys_standalone["abs_err_RAPID_vs_GT"].mean())
mae_sobs_st = float(phys_standalone["abs_err_Sobs_vs_GT"].mean())
pw_phys_st = float(wilcoxon(phys_standalone["abs_err_RAPID_vs_GT"], phys_standalone["abs_err_Sobs_vs_GT"]).pvalue)
r_10x, _ = pearsonr(tenx_df["R_true_tube_GT"], tenx_df["RAPID_blind_pcap"])
mae_10x = float(tenx_df["abs_err_RAPID_vs_GT"].mean())
mae_10x_sobs = float(tenx_df["abs_err_Sobs_vs_GT"].mean())
pw_10x = float(wilcoxon(tenx_df["abs_err_RAPID_vs_GT"], tenx_df["abs_err_Sobs_vs_GT"]).pvalue)

nums["panels"] = ["a", "b", "c", "d", "e"]
nums["blind_phys_standalone_n"] = int(len(phys_standalone))
nums["blind_phys_pearson_r_gt"] = round(float(r_phys_st), 4)
nums["blind_phys_pearson_r_lp"] = round(float(r_phys_lp), 4)
nums["blind_phys_shallow_A_mae"] = round(mae_A, 4)
nums["blind_phys_deep_B_mae"] = round(mae_B, 4)
nums["blind_phys_standalone_mae"] = round(mae_phys_st, 4)
nums["blind_phys_sobs_mae"] = round(mae_sobs_st, 4)
nums["blind_phys_wilcoxon_p_vs_sobs"] = pw_phys_st
nums["blind_10x_n"] = int(len(tenx_df))
nums["blind_10x_pearson_r"] = round(float(r_10x), 4)
nums["blind_10x_mae"] = round(mae_10x, 4)
nums["blind_10x_sobs_mae"] = round(mae_10x_sobs, 4)
nums["blind_10x_wilcoxon_p_vs_sobs"] = pw_10x


# ==============================================================================
# Row 2 (c, d): Cross-library correlation heatmaps (c) + 15-pair conservation boxplot (d)
# ==============================================================================
order = ["pbmc_1k_v3", "pbmc_10k_protein_v3", "pbmc8k", "pbmc60k_hashing_gemx", "human_gbm_3pv3_wta",
         "a375_crispr_rab1a_v31"]
chem_short = {"10x_3p_v3": "v3", "10x_3p_v2": "v2", "10x_3p_v3.1": "v3.1", "10x_3p_GEMX_v4": "GEM-X"}
chem = dict(zip(cons.lib_A, cons.chem_A)) | dict(zip(cons.lib_B, cons.chem_B))
short = {"pbmc_1k_v3": "PBMC 1k", "pbmc_10k_protein_v3": "PBMC 10k", "pbmc8k": "PBMC 8k",
         "pbmc60k_hashing_gemx": "PBMC 60k", "human_gbm_3pv3_wta": "GBM", "a375_crispr_rab1a_v31": "A375"}
labels_c = [f"{short[l]} ({chem_short[chem[l]]})" for l in order]
n = len(order)
mats_c = []
for p in (0.50, 0.25, 0.10):
    m = np.eye(n)
    for _, r in cons[cons.p == p].iterrows():
        i_, j_ = order.index(r.lib_A), order.index(r.lib_B)
        m[i_, j_] = m[j_, i_] = r.pearson_r
    mats_c.append(m)
link_c = S.nan_safe_linkage(np.hstack(mats_c))
cb_ = None
for k, (p, m) in enumerate(zip((0.50, 0.25, 0.10), mats_c)):
    h_ = ma.Heatmap(m[np.ix_(range(n), range(n))], name=f"hc{k}", cmap=S.CMAP_EXPR, vmin=0.0, vmax=1.0,
                    width=22.0 * S.MM, height=20.5 * S.MM, legend=False)
    h_.add_dendrogram("left", linkage=link_c, size=2.8 * S.MM, show=(k == 0), **{**S.DENDRO_KW, "method": None})
    h_.add_dendrogram("top", linkage=link_c, size=2.8 * S.MM, **{**S.DENDRO_KW, "method": None})
    h_.add_title(top=f"{int(round(p * 100))}% reads", fontsize=S.FS_AXIS)
    h_.add_bottom(mp.Labels(labels_c, fontsize=S.FS_TICK, rotation=36, ha="right", rotation_mode="anchor"), pad=0.5 * S.MM)
    if k == 2:
        h_.add_right(mp.Labels(labels_c, fontsize=S.FS_TICK), pad=0.7 * S.MM)
    cb_ = h_ if cb_ is None else cb_ + 4.5 * S.MM + h_
new_c = S.marsilea_into(fig, cb_, 12.5, 64.0, H)
S.setup()
S.panel_label(fig, min(new_c, key=lambda a_: a_.get_position().x0), "c", dx=-0.025, dy=0.028 * 166/H)
cax_d = ax_mm(95.5, 100.0, 20.0, 1.6)
cb_d = fig.colorbar(plt.cm.ScalarMappable(cmap=S.CMAP_EXPR, norm=plt.Normalize(0, 1)), cax=cax_d, orientation="horizontal")
cb_d.set_ticks([0.0, 0.5, 1.0])
cb_d.ax.tick_params(labelsize=S.FS_TICK, length=1.4, width=0.4, pad=1.0)
cb_d.outline.set_linewidth(0.35)
cb_d.outline.set_edgecolor("#737D87")
cb_d.set_label("Pearson r of $\\hspace{0.05}r_{\\hspace{0.05}g}$", fontsize=S.FS_TICK, labelpad=1.5, color=S.C_LABEL)


def grp_cons(r):
    if not r.same_chemistry_generation:
        return "Different\nchemistry"
    return "Same\ntissue" if r.same_tissue else "Other\ntissue"


cons["grp"] = cons.apply(grp_cons, axis=1)
cons_pair = cons.groupby(["lib_A", "lib_B", "grp"], as_index=False)["pearson_r"].mean()
E_G = ["Same\ntissue", "Other\ntissue", "Different\nchemistry"]
E_C = ["#2E8B75", "#7FA67A", "#9AA3AC"]
ax_e = ax_mm(132.5, 65.5, 42.0, 31.5)
for i, (g_, c_) in enumerate(zip(E_G, E_C)):
    S.box(ax_e, i, cons_pair[cons_pair.grp == g_].pearson_r.to_numpy(), c_, width=0.50, seed=40 + i)
S.ref_line(ax_e, y=0)
ax_e.set_xticks(range(3))
ax_e.set_xticklabels(E_G, fontsize=S.FS_TICK)
ax_e.tick_params(axis="y", labelsize=S.FS_TICK)
ax_e.set_ylabel("Cross-library $\\hspace{0.05}r_{\\hspace{0.05}g}$ Pearson r", fontsize=S.FS_AXIS)
ax_e.set_ylim(-0.14, 0.95)
S.panel_label(fig, ax_e, "d", dx=-0.068, dy=0.028 * 166/H)


# ==============================================================================
# Row 4 (f): Read-based RAPID & chemistry-profile RAPID vs Uniform saturation
# ==============================================================================
SAT_MODES = [
    ("Molecule_RAPID_TargetP", "RAPID\n(target fold)", "RAPID (target fold)", "#1B436E"),
    ("Molecule_RAPID_BlindCap", "RAPID", "RAPID (reference-free)", S.C_SELF),
    ("Dict_Exact_S_to_R", "RAPID\n(count-only)", "RAPID (count-only)", S.C_DICT),
    ("Uniform_r_eq_S", "Uniform\nsaturation", "Uniform saturation", S.C_RAW),
]
PLOT_SAT_MODES = SAT_MODES[1:]

sub_lolo = sat_aud[sat_aud["domain"].isin(["Human_3pv3_LOLO", "GEMX_v4_Homolog_LOLO"])].copy()
sub_reseq = sat_aud[sat_aud["domain"] == "Physical_Reseq_11Libs"].copy()

ax_f1 = ax_mm(14.0, 116.5, 72.5, 37.0)
ax_f2 = ax_mm(102.0, 116.5, 72.5, 37.0)

lolo_piv = sub_lolo.pivot(index=["dataset", "p_true"], columns="mode", values="rg_mae")
reseq_piv = sub_reseq.pivot(index="dataset", columns="mode", values="rg_mae")
plot_mode_keys = [m[0] for m in PLOT_SAT_MODES]

for _, row_v in lolo_piv[plot_mode_keys].iterrows():
    ax_f1.plot(np.arange(len(PLOT_SAT_MODES)), row_v.to_numpy(), color=S.C_BG_LINE, lw=0.45, alpha=0.75, zorder=1)
for _, row_v in reseq_piv[plot_mode_keys].iterrows():
    ax_f2.plot(np.arange(len(PLOT_SAT_MODES)), row_v.to_numpy(), color=S.C_BG_LINE, lw=0.50, alpha=0.80, zorder=1)

for m_key, _, _, _ in SAT_MODES:
    v_lolo = lolo_piv[m_key].to_numpy()
    v_reseq = reseq_piv[m_key].to_numpy()
    nums[f"sat_lolo_mae_mean_{m_key}"] = round(float(v_lolo.mean()), 4)
    nums[f"sat_lolo_mae_median_{m_key}"] = round(float(np.median(v_lolo)), 4)
    nums[f"sat_reseq_mae_mean_{m_key}"] = round(float(v_reseq.mean()), 4)
    nums[f"sat_reseq_mae_median_{m_key}"] = round(float(np.median(v_reseq)), 4)

for k, (m_key, m_xtick, m_lab, m_col) in enumerate(PLOT_SAT_MODES):
    v_lolo = lolo_piv[m_key].to_numpy()
    v_reseq = reseq_piv[m_key].to_numpy()
    S.box(ax_f1, float(k), v_lolo, m_col, width=0.40, log=False, point_size=4.0, seed=111 + k)
    S.box(ax_f2, float(k), v_reseq, m_col, width=0.40, log=False, point_size=4.0, seed=131 + k)

t_lolo = lolo_piv["Molecule_RAPID_TargetP"].to_numpy()
b_lolo = lolo_piv["Molecule_RAPID_BlindCap"].to_numpy()
s_lolo = lolo_piv["Dict_Exact_S_to_R"].to_numpy()
u_lolo = lolo_piv["Uniform_r_eq_S"].to_numpy()
pw_target_lolo = float(wilcoxon(t_lolo, u_lolo).pvalue)
pw_blind_lolo = float(wilcoxon(b_lolo, u_lolo).pvalue)
pw_prof_lolo = float(wilcoxon(s_lolo, u_lolo).pvalue)

t_res = reseq_piv["Molecule_RAPID_TargetP"].to_numpy()
b_res = reseq_piv["Molecule_RAPID_BlindCap"].to_numpy()
s_res = reseq_piv["Dict_Exact_S_to_R"].to_numpy()
u_res = reseq_piv["Uniform_r_eq_S"].to_numpy()
pw_target_res = float(wilcoxon(t_res, u_res).pvalue)
pw_blind_res = float(wilcoxon(b_res, u_res).pvalue)
pw_prof_res = float(wilcoxon(s_res, u_res).pvalue)
pw_known_vs_blind_res = float(wilcoxon(t_res, b_res).pvalue)

nums["sat_lolo_n"] = int(len(lolo_piv))
nums["sat_reseq_n"] = int(len(reseq_piv))
nums["sat_lolo_wins_vs_unif"] = {
    "target_fold": int((t_lolo < u_lolo).sum()),
    "reference_free": int((b_lolo < u_lolo).sum()),
    "chemistry_profile": int((s_lolo < u_lolo).sum()),
}
nums["sat_reseq_wins_vs_unif"] = {
    "target_fold": int((t_res < u_res).sum()),
    "reference_free": int((b_res < u_res).sum()),
    "chemistry_profile": int((s_res < u_res).sum()),
}
nums["wilcoxon_target_vs_unif_lolo"] = pw_target_lolo
nums["wilcoxon_blind_vs_unif_lolo"] = pw_blind_lolo
nums["wilcoxon_prof_vs_unif_lolo"] = pw_prof_lolo
nums["wilcoxon_target_vs_unif_reseq"] = pw_target_res
nums["wilcoxon_blind_vs_unif_reseq"] = pw_blind_res
nums["wilcoxon_prof_vs_unif_reseq"] = pw_prof_res
nums["wilcoxon_known_vs_blind_reseq"] = pw_known_vs_blind_res

ax_f1.set_ylim(0.0, 0.54)
S.sig_bracket(ax_f1, 1.0, 2.0, 0.435, pw_prof_lolo, h=0.010, fontsize=S.FS_TICK, lw=0.50)
S.sig_bracket(ax_f1, 0.0, 2.0, 0.482, pw_blind_lolo, h=0.010, fontsize=S.FS_TICK, lw=0.50)

ax_f2.set_ylim(0.0, 0.285)
S.sig_bracket(ax_f2, 1.0, 2.0, 0.220, pw_prof_res, h=0.0055, fontsize=S.FS_TICK, lw=0.50)
S.sig_bracket(ax_f2, 0.0, 2.0, 0.246, pw_blind_res, h=0.0055, fontsize=S.FS_TICK, lw=0.50)

for ax_f, ttl_f in [
    (ax_f1, "Leave-one-library-out"),
    (ax_f2, "Standalone libraries"),
]:
    ax_f.set_xlim(-0.52, 2.52)
    ax_f.set_xticks(range(len(PLOT_SAT_MODES)))
    ax_f.set_xticklabels([m[1] for m in PLOT_SAT_MODES], fontsize=S.FS_TICK)
    for idx_r in (0, 1):
        ax_f.get_xticklabels()[idx_r].set_color(S.C_LABEL)
        ax_f.get_xticklabels()[idx_r].set_fontweight("bold")
    ax_f.tick_params(axis="y", labelsize=S.FS_TICK)
    ax_f.set_title(ttl_f, loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal")

ax_f1.set_ylabel("Per-gene $|\\hspace{0.08}\\hat{r}_{\\hspace{0.05}g} - r_{g,\\mathrm{emp}}|$ MAE", fontsize=S.FS_AXIS)
ax_f2.set_ylabel("Per-gene $|\\hspace{0.08}\\hat{r}_{\\hspace{0.05}g} - r_{g,\\mathrm{emp}}|$ MAE", fontsize=S.FS_AXIS)
S.panel_label(fig, ax_f1, "e", dx=-0.060, dy=0.022 * 166/H)

nums["panels"].extend(["f", "g"])
nums["long_read"] = dict(a=long_anova, source=LR.source(), **LR.mechanism(fig, ax_mm, atlas, CMAP_HEX))
LR.save_print(fig, "EDFig1")
sub_emp10 = emp[np.isclose(emp.p_depth, 0.10)]
D.record("edfig1", {
    "downsample_max_diff": int(ds.n_elements_differ_official_vs_internal.max()),
    "downsample_n_matrices": int(len(ds)),
    "bam_reads": int(bam.n_reads_parsed),
    "bam_max_diff": float(bam.max_abs_diff_r_g),
    "bam_reads_per_sec": float(bam.reads_per_sec),
    "mu_rg_spearman_p025": rho_e,
    "sext_vs_emp_rg_pearson_p025": r_sext_emp,
    "emp_audit_8libs_total_umis": int(sub_emp10["n_hvg_umis"].sum()),
    "emp_audit_p010_gene_var_min": float(sub_emp10["var_frac_gene_identity"].min()),
    "emp_audit_p010_gene_var_med": float(sub_emp10["var_frac_gene_identity"].median()),
    "emp_audit_p010_gene_var_max": float(sub_emp10["var_frac_gene_identity"].max()),
    "emp_audit_p010_ct_var_max": float(sub_emp10["var_frac_celltype"].max()),
    "emp_audit_p010_tvd_min": float(sub_emp10["median_ztnb_pmf_tv_distance"].min()),
    "emp_audit_p010_tvd_max": float(sub_emp10["median_ztnb_pmf_tv_distance"].max()),
    **nums,
})
print("done EDFig1")
