"""Supplementary Fig. 4 | Multi-dataset and physical resequencing gene-gene co-expression Precision-Recall curves, per-library AUPRC matrices, and rare-lineage marker recall and transcriptome preservation down to 0.2% abundance."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rapid_style as S
import rapid_data as D

S.setup()

co8 = D.load_p10("tables/coexpr_8libs_3depths_with_pr.csv")
co10 = D.load_p10("tables/p10_physical_coexpr_12libs.csv")
with open(os.path.join(D.P10_DIR, "tables/coexpr_pr_curves_all.json")) as f:
    pr_json = json.load(f)
dil = D.load_p12("p12_rare_state_dilution.csv")

r_grid = np.asarray(pr_json["recall_grid"], dtype=float)
sim_pr = pr_json["sim_8libs"]
real_pr = pr_json["real_12libs"]

W_MM, H_MM = 180.0, 222.0
fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM))


def ax_mm(l_mm, t_mm, w_mm, h_mm):
    return fig.add_axes([l_mm / W_MM, (H_MM - t_mm - h_mm) / H_MM, w_mm / W_MM, h_mm / H_MM])


LIBS_8 = [
    ("pbmc_1k_v3", "PBMC 1k"),
    ("pbmc8k", "PBMC 8k"),
    ("pbmc_10k_protein_v3", "PBMC 10k"),
    ("pbmc60k_hashing_gemx", "PBMC 60k"),
    ("human_gbm_3pv3_wta", "GBM"),
    ("a375_crispr_rab1a_v31", "A375"),
    ("mouse_neurons_10k_nextgem", "Mouse NextG"),
    ("mouse_neurons_10k_gemx", "Mouse GEM-X"),
]

SAMPLES_12 = [
    ("PBMC2_10x", "PBMC2 10x"),
    ("PBMC2_DropSeq", "PBMC2 Drop"),
    ("W1118CS_5d_1", "WT 5d-1"),
    ("W1118CS_5d_2", "WT 5d-2"),
    ("W1118CS_5d_3", "WT 5d-3"),
    ("W1118CS_5d_4", "WT 5d-4"),
    ("hPINK_5d_1", "PINK1 5d-1"),
    ("hPINK_5d_2", "PINK1 5d-2"),
    ("hPINK_5d_3", "PINK1 5d-3"),
    ("hPINK_5d_4", "PINK1 5d-4"),
    ("LRRK_2__25d", "LRRK2 25d-1"),
    ("LRRK_3__25d", "LRRK2 25d-2"),
]

nums = {}
co8_clean = co8[~((co8["method"] == "scFoundation") & co8["library"].str.startswith("mouse_"))].copy()

# ==============================================================================
# Row 1 Left (a): 8 10x datasets PR curves across depths + MI & cor.genes variants
# ==============================================================================
ax_a = ax_mm(14.0, 7.5, 72.5, 45.0)
au8_10 = co8_clean[np.isclose(co8_clean.p, 0.10)].groupby("method")["coexpr_auprc"].mean().to_dict()
au8_25 = co8_clean[np.isclose(co8_clean.p, 0.25)].groupby("method")["coexpr_auprc"].mean().to_dict()

A_SERIES = [
    ("RAPID", 0.25, "RAPID, 25% reads", S.C_DICT, "--", 1.35, 9),
    ("Raw_Y", 0.25, "Raw, 25% reads", S.C_RAW, ":", 1.00, 6),
    ("RAPID", 0.10, "RAPID, 10% reads", S.C_SELF, "-", 1.70, 10),
    ("Raw_Y", 0.10, "Raw, 10% reads", "#525B66", "--", 1.15, 8),
    ("scImpute", 0.10, "scImpute", S.method_color("scImpute"), "-", 0.95, 7),
    ("SAVER (cor.genes)", 0.10, "SAVER cor.genes", S.method_color("SAVER"), "-.", 0.95, 6),
    ("DCA", 0.10, "DCA", S.method_color("DCA"), "-", 0.85, 5),
    ("SAVER-MI", 0.10, "SAVER (MI)", S.method_color("SAVER-MI"), ":", 0.95, 5),
    ("MAGIC", 0.10, "MAGIC", S.method_color("MAGIC"), "-", 0.85, 4),
    ("Sanity-MI", 0.10, "Sanity (MI)", S.method_color("Sanity-MI"), "-.", 0.85, 4),
    ("scFoundation", 0.10, "scFoundation", S.method_color("scFoundation"), "-", 0.80, 3),
    ("scVI", 0.10, "scVI", S.method_color("scVI"), "-", 0.80, 3),
]

for m_k, pv, lbl, col, ls, lw, z in A_SERIES:
    libs_ok = [
        lk for lk, _ in LIBS_8
        if m_k in sim_pr.get(f"{lk}|{pv:.2f}", {}) and not (m_k == "scFoundation" and lk.startswith("mouse_"))
    ]
    arrs = np.asarray([sim_pr[f"{lk}|{pv:.2f}"][m_k] for lk in libs_ok], dtype=float)
    mn = arrs.mean(axis=0)
    if m_k == "RAPID" and np.isclose(pv, 0.10):
        se = arrs.std(axis=0, ddof=1) / np.sqrt(len(arrs))
        ax_a.fill_between(r_grid, np.clip(mn - se, 0, 1), np.clip(mn + se, 0, 1), color=S.C_RAPID_FILL, alpha=0.80, lw=0, zorder=8)
    ax_a.plot(r_grid, mn, color=col, ls=ls, lw=lw, label=lbl, zorder=z)

ax_a.set_xlim(0.0, 1.0)
ax_a.set_ylim(0.0, 1.03)
ax_a.tick_params(labelsize=S.FS_TICK)
ax_a.set_xlabel("Recall", fontsize=S.FS_AXIS)
ax_a.set_ylabel("Precision", fontsize=S.FS_AXIS)
ax_a.set_title("10x subsampling (8 datasets)", loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=3.0)
leg_a = ax_a.legend(loc="upper left", bbox_to_anchor=(-0.06, -0.18), ncol=3, fontsize=S.FS_LEGEND,
                    handlelength=0.85, handletextpad=0.22, columnspacing=0.48, labelspacing=0.18, frameon=False)
for t_ in leg_a.get_texts():
    t_.set_color(S.C_LABEL)
    if t_.get_text().startswith("RAPID"):
        t_.set_fontweight("bold")
S.panel_label(fig, ax_a, "a", dx=-0.065, dy=0.015)
nums["coexpr_8libs_auprc_p010"] = {k: round(float(v), 4) for k, v in au8_10.items()}

# ==============================================================================
# Row 1 Right (b): 12 physical resequenced libraries PR curves (vs standalone Run B & combined Run AB)
# ==============================================================================
ax_b = ax_mm(102.0, 7.5, 73.5, 45.0)
sub_xb = co10[(co10.reference == "Standalone_XB") & (co10.eval_scope == "heldout_test_20pct")]
sub_xab = co10[(co10.reference == "Combined_XAB") & (co10.eval_scope == "heldout_test_20pct")]
au_xb = sub_xb.groupby("method")["coexpr_auprc"].mean().to_dict()
au_xab = sub_xab.groupby("method")["coexpr_auprc"].mean().to_dict()

B_SERIES = [
    ("RAPID", "Combined_XAB", "RAPID (combined ref.)", S.C_DICT, "--", 1.30, 9),
    ("RAPID", "Standalone_XB", "RAPID (deep ref.)", S.C_SELF, "-", 1.70, 10),
    ("Raw Shallow A", "Standalone_XB", "Low-depth raw", "#525B66", "--", 1.15, 8),
    ("Noise2Self-AE", "Standalone_XB", "Noise2Self", S.method_color("Noise2Self"), "-.", 0.90, 7),
    ("scVI", "Standalone_XB", "scVI", S.method_color("scVI"), "-", 0.90, 6),
    ("DCA", "Standalone_XB", "DCA", S.method_color("DCA"), "-", 0.85, 5),
    ("MAGIC", "Standalone_XB", "MAGIC", S.method_color("MAGIC"), "-", 0.85, 5),
    ("DeepImpute", "Standalone_XB", "DeepImpute", S.method_color("DeepImpute"), "-", 0.82, 4),
    ("scImpute", "Standalone_XB", "scImpute", S.method_color("scImpute"), "-", 0.82, 4),
    ("RECODE", "Standalone_XB", "RECODE", S.method_color("RECODE"), "-", 0.78, 3),
    ("Sanity-MI", "Standalone_XB", "Sanity (MI)", S.method_color("Sanity-MI"), "-.", 0.80, 3),
    ("SAVER-MI", "Standalone_XB", "SAVER (MI)", S.method_color("SAVER-MI"), ":", 0.85, 3),
    ("SAVER", "Standalone_XB", "SAVER", S.method_color("SAVER"), "-", 0.78, 2),
]

for m_k, ref_k, lbl, col, ls, lw, z in B_SERIES:
    arrs = np.asarray([real_pr[f"{sk}|{ref_k}|heldout_test_20pct"][m_k] for sk, _ in SAMPLES_12], dtype=float)
    mn = arrs.mean(axis=0)
    if m_k == "RAPID" and ref_k == "Standalone_XB":
        se = arrs.std(axis=0, ddof=1) / np.sqrt(len(arrs))
        ax_b.fill_between(r_grid, np.clip(mn - se, 0, 1), np.clip(mn + se, 0, 1), color=S.C_RAPID_FILL, alpha=0.80, lw=0, zorder=8)
    ax_b.plot(r_grid, mn, color=col, ls=ls, lw=lw, label=lbl, zorder=z)

ax_b.set_xlim(0.0, 1.0)
ax_b.set_ylim(-0.02, 1.03)
ax_b.tick_params(labelsize=S.FS_TICK)
ax_b.set_xlabel("Recall", fontsize=S.FS_AXIS)
ax_b.set_ylabel("Precision", fontsize=S.FS_AXIS)
ax_b.set_title("Physical resequencing (12 libraries)", loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=3.0)
leg_b = ax_b.legend(loc="upper left", bbox_to_anchor=(-0.06, -0.18), ncol=3, fontsize=S.FS_LEGEND,
                    handlelength=0.85, handletextpad=0.22, columnspacing=0.48, labelspacing=0.18, frameon=False)
leg_b.set_zorder(20)
for t_ in leg_b.get_texts():
    t_.set_color(S.C_LABEL)
    if t_.get_text().startswith("RAPID"):
        t_.set_fontweight("bold")
S.panel_label(fig, ax_b, "b", dx=-0.065, dy=0.015)
nums["coexpr_12libs_auprc_runB"] = {k: round(float(v), 4) for k, v in au_xb.items()}

# ==============================================================================
# Row 2 Left (c): Per-dataset Co-expression AUPRC matrix across all 8 10x datasets (p = 0.10)
# ==============================================================================
ax_c = ax_mm(23.5, 84.0, 63.0, 59.0)
M8_ROWS = [
    ("RAPID", "RAPID"),
    ("Raw_Y", "Raw counts"),
    ("scImpute", "scImpute"),
    ("SAVER (cor.genes)", "SAVER cor.genes"),
    ("DCA", "DCA"),
    ("SAVER-MI", "SAVER (MI)"),
    ("ALRA", "ALRA"),
    ("MAGIC", "MAGIC"),
    ("DeepImpute", "DeepImpute"),
    ("SAVER", "SAVER"),
    ("Sanity-MI", "Sanity (MI)"),
    ("scFoundation", "scFoundation*"),
    ("scVI", "scVI"),
    ("RECODE", "RECODE"),
    ("AutoClass", "AutoClass"),
    ("Sanity", "Sanity"),
    ("scPRINT", "scPRINT"),
]
piv8 = co8_clean[np.isclose(co8_clean.p, 0.10)].pivot(index="method", columns="library", values="coexpr_auprc")

mat8 = np.full((len(M8_ROWS), len(LIBS_8) + 1), np.nan)
for i_r, (mk, _) in enumerate(M8_ROWS):
    for j_c, (lk, _) in enumerate(LIBS_8):
        if mk in piv8.index and lk in piv8.columns:
            mat8[i_r, j_c] = piv8.loc[mk, lk]
    mat8[i_r, -1] = np.nanmean(mat8[i_r, :-1])

cmap_hm = S.CMAP_SCORE.copy()
cmap_hm.set_bad("#EFEFEF")
ax_c.imshow(np.ma.masked_invalid(mat8), aspect="auto", cmap=cmap_hm, vmin=0.0, vmax=1.0)
ax_c.axvline(len(LIBS_8) - 0.5, color="#737D87", lw=0.55)
ax_c.set_xticks(range(len(LIBS_8) + 1))
ax_c.set_xticklabels([lb for _, lb in LIBS_8] + ["Mean"], rotation=42, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
ax_c.set_yticks(range(len(M8_ROWS)))
ax_c.set_yticklabels([lb for _, lb in M8_ROWS], fontsize=S.FS_TICK)
for tl, (mk, _) in zip(ax_c.get_yticklabels(), M8_ROWS):
    tl.set_color(S.C_LABEL)
    if mk == "RAPID":
        tl.set_fontweight("bold")
ax_c.tick_params(length=0)
for sp in ax_c.spines.values():
    sp.set_visible(True)
    sp.set_edgecolor("#737D87")
    sp.set_linewidth(0.45)
S.panel_label(fig, ax_c, "c", dx=-0.115, dy=0.02)

# ==============================================================================
# Row 2 Right (d): Per-library Co-expression AUPRC across all 12 physical resequenced libraries
# ==============================================================================
ax_d = ax_mm(107.0, 84.0, 68.5, 59.0)
M12_ROWS = [
    ("RAPID", "RAPID"),
    ("Raw Shallow A", "Low-depth raw"),
    ("Noise2Self-AE", "Noise2Self"),
    ("scVI", "scVI"),
    ("DCA", "DCA"),
    ("MAGIC", "MAGIC"),
    ("DeepImpute", "DeepImpute"),
    ("scImpute", "scImpute"),
    ("RECODE", "RECODE"),
    ("Sanity-MI", "Sanity (MI)"),
    ("ALRA", "ALRA"),
    ("SAVER-MI", "SAVER (MI)"),
    ("MCV-SVD", "MCV-SVD"),
    ("Sanity", "Sanity"),
    ("SAVER", "SAVER"),
    ("AutoClass", "AutoClass"),
]
piv12 = sub_xb.pivot(index="method", columns="sample", values="coexpr_auprc")

mat12 = np.full((len(M12_ROWS), len(SAMPLES_12) + 1), np.nan)
for i_r, (mk, _) in enumerate(M12_ROWS):
    for j_c, (sk, _) in enumerate(SAMPLES_12):
        mat12[i_r, j_c] = piv12.loc[mk, sk]
    mat12[i_r, -1] = np.nanmean(mat12[i_r, :-1])

ax_d.imshow(mat12, aspect="auto", cmap=cmap_hm, vmin=0.0, vmax=1.0)
ax_d.axvline(len(SAMPLES_12) - 0.5, color="#737D87", lw=0.55)
ax_d.set_xticks(range(len(SAMPLES_12) + 1))
ax_d.set_xticklabels([lb for _, lb in SAMPLES_12] + ["Mean"], rotation=45, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
ax_d.set_yticks(range(len(M12_ROWS)))
ax_d.set_yticklabels([lb for _, lb in M12_ROWS], fontsize=S.FS_TICK)
for tl, (mk, _) in zip(ax_d.get_yticklabels(), M12_ROWS):
    tl.set_color(S.C_LABEL)
    if mk == "RAPID":
        tl.set_fontweight("bold")
ax_d.tick_params(length=0)
for sp in ax_d.spines.values():
    sp.set_visible(True)
    sp.set_edgecolor("#737D87")
    sp.set_linewidth(0.45)
S.ref_colorbar(fig, 146.5, 156.5, H_MM, 0.0, 1.0, [0.0, 0.5, 1.0], "Co-expression AUPRC", w_mm=26.0, cmap=cmap_hm)
S.panel_label(fig, ax_d, "d", dx=-0.088, dy=0.02)

# ==============================================================================
# Row 3 (e): Two-subpanel rare-state dilution benchmark down to 0.2% abundance
#   Left: Rare-lineage 5%-FDR marker recall (%)
#   Right: Rare-cell transcriptome correlation (Pearson r)
# ==============================================================================
ax_e1 = ax_mm(14.0, 166.0, 54.5, 44.5)
ax_e2 = ax_mm(82.5, 166.0, 54.5, 44.5)
R_DISP = {
    "RAPID": "RAPID",
    "Raw (p=0.10)": "Raw (10% reads)",
    "SAVER": "SAVER",
    "SAVER-MI": "SAVER (MI)",
    "scVI": "scVI",
    "scVI-MI": "scVI (MI)",
    "DCA": "DCA",
    "RECODE": "RECODE",
    "MAGIC": "MAGIC",
    "ALRA": "ALRA",
    "scFoundation (f=1/p)": "scFoundation (10× fold)",
    "scFoundation (t4)": "scFoundation (10k)",
}
R_STYLE = [
    ("RAPID", S.C_SELF, "-", "o", 1.65),
    ("Raw (p=0.10)", S.C_RAW, "--", "o", 0.95),
    ("SAVER-MI", S.method_color("SAVER-MI"), "--", "o", 0.95),
    ("SAVER", S.method_color("SAVER"), "-", "o", 0.90),
    ("scVI-MI", S.method_color("scVI-MI"), "--", "o", 0.95),
    ("scVI", S.method_color("scVI"), "-", "o", 0.90),
    ("DCA", S.method_color("DCA"), "-", "o", 0.90),
    ("RECODE", S.method_color("RECODE"), "-", "o", 0.90),
    ("MAGIC", S.method_color("MAGIC"), "-", "o", 0.90),
    ("ALRA", S.method_color("ALRA"), "-", "o", 0.90),
    ("scFoundation (f=1/p)", S.method_color("scFoundation"), "-", "o", 0.95),
    ("scFoundation (t4)", S.method_color("scFoundation (t4)"), ":", "o", 0.95),
]

dil["tier"] = dil["dilution_label"].map(lambda lbl: "Native" if str(lbl).startswith("Native") else str(lbl))
TIERS = [t for t in ["Native", "5.0%", "2.0%", "1.0%", "0.5%", "0.2%"] if t in set(dil["tier"])]
pv_rec = dil.groupby(["tier", "method"])["rare_up_de_recall_fdr05"].mean().unstack().reindex(TIERS)
pv_pcc = dil.groupby(["tier", "method"])["rare_cell_log_pcc"].mean().unstack().reindex(TIERS)
pv_lfc = dil.groupby(["tier", "method"])["marker_lfc_retention_ratio"].mean().unstack().reindex(TIERS)
xs_t = np.arange(len(TIERS), dtype=float)

e_rec_nums, e_pcc_nums, e_lfc_nums = {}, {}, {}
for m_k, col_m, ls_m, mk_m, lw_m in R_STYLE:
    if m_k not in pv_rec.columns:
        continue
    ys_rec = pv_rec[m_k].to_numpy(dtype=float) * 100.0
    ys_pcc = pv_pcc[m_k].to_numpy(dtype=float)
    ys_lfc = pv_lfc[m_k].to_numpy(dtype=float)
    msk_r = np.isfinite(ys_rec)
    msk_p = np.isfinite(ys_pcc)
    msk_l = np.isfinite(ys_lfc)
    is_rap = (m_k == "RAPID")
    ax_e1.plot(xs_t[msk_r], ys_rec[msk_r], color=col_m, ls=ls_m, marker=mk_m,
               markersize=3.8 if is_rap else 2.7, lw=lw_m,
               alpha=1.0 if is_rap else 0.85, zorder=6 if is_rap else 3, label=R_DISP[m_k])
    ax_e2.plot(xs_t[msk_p], ys_pcc[msk_p], color=col_m, ls=ls_m, marker=mk_m,
               markersize=3.8 if is_rap else 2.7, lw=lw_m,
               alpha=1.0 if is_rap else 0.85, zorder=6 if is_rap else 3, label=R_DISP[m_k])
    disp_k = R_DISP[m_k]
    e_rec_nums[disp_k] = {TIERS[i]: round(float(ys_rec[i]), 2) for i in range(len(TIERS)) if msk_r[i]}
    e_pcc_nums[disp_k] = {TIERS[i]: round(float(ys_pcc[i]), 4) for i in range(len(TIERS)) if msk_p[i]}
    e_lfc_nums[disp_k] = {TIERS[i]: round(float(ys_lfc[i]), 4) for i in range(len(TIERS)) if msk_l[i]}

ax_e1.set_xticks(xs_t)
ax_e1.set_xticklabels(TIERS, fontsize=S.FS_TICK)
ax_e1.set_ylim(-2.0, 76.0)
ax_e1.set_yticks([0, 20, 40, 60])
ax_e1.tick_params(axis="y", labelsize=S.FS_TICK)
ax_e1.set_xlabel("Rare cell-state abundance tier", fontsize=S.FS_AXIS)
ax_e1.set_ylabel("Rare-lineage 5%-FDR recall (%)", fontsize=S.FS_AXIS)
S.panel_label(fig, ax_e1, "e", dx=-0.068, dy=0.015)

ax_e2.set_xticks(xs_t)
ax_e2.set_xticklabels(TIERS, fontsize=S.FS_TICK)
ax_e2.set_ylim(0.45, 0.80)
ax_e2.set_yticks([0.5, 0.6, 0.7, 0.8])
ax_e2.tick_params(axis="y", labelsize=S.FS_TICK)
ax_e2.set_xlabel("Rare cell-state abundance tier", fontsize=S.FS_AXIS)
ax_e2.set_ylabel("Rare-cell transcriptome Pearson r", fontsize=S.FS_AXIS)
leg_e = ax_e2.legend(loc="center left", bbox_to_anchor=(1.03, 0.50), fontsize=S.FS_LEGEND, ncol=1, frameon=False,
                     markerscale=0.85, handlelength=1.0, handletextpad=0.25, labelspacing=0.22)
for te in leg_e.get_texts():
    te.set_color(S.C_LABEL)
    if te.get_text() == "RAPID":
        te.set_fontweight("bold")
nums["rare_marker_recall_fdr05_pct_by_tier"] = e_rec_nums
nums["rare_cell_log_pcc_by_tier"] = e_pcc_nums
nums["rare_lfc_retention_by_tier"] = e_lfc_nums

S.save(fig, os.path.join(D.OUT, "SuppFig4"))
D.record("suppfig4", nums)
print("done SuppFig4")
