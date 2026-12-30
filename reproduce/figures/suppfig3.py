"""Supplementary Fig. 3 | Separating sequencing read loss from library capture loss across independent biological libraries, 3x3 capture-by-sequencing designs, physical molecule-set partitions and read-length controls."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text

import rapid_style as S
import rapid_data as D

S.setup()

pbmc2 = D.load_p12("p12_indep_lib_pbmc2_cross_protocol.csv")
pbmc2_10x_fair = D.load_p14("p15_pbmc2_10x_chem_profile_blind.csv")
cross = D.load_p12("p12_capture_vs_seq_crossover.csv")
ov = D.load_p10("tables/p10_shared_umi_overlap_audit.csv")
lrrk_clip = D.load_p10("tables/p10_lrrk_r2_clip_ablation.csv")

W_MM, H_MM = 180.0, 184.0
fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM))


def ax_mm(l_mm, t_mm, w_mm, h_mm):
    return fig.add_axes([l_mm / W_MM, (H_MM - t_mm - h_mm) / H_MM, w_mm / W_MM, h_mm / H_MM])


DISP_1A = {
    "RAPID": "RAPID",
    "RAPID-Dict": "RAPID (count-only)",
    "Raw Shallow A": "Low-depth raw",
    "scImpute": "scImpute",
    "Noise2Self-AE": "Noise2Self",
    "Sanity-MI": "Sanity (MI)",
    "SAVER-MI": "SAVER (MI)",
    "Sanity": "Sanity",
    "AutoClass": "AutoClass",
    "DCA": "DCA",
    "scVI": "scVI",
    "RECODE": "RECODE",
    "MCV-SVD": "MCV-SVD",
    "SAVER": "SAVER",
    "scFoundation": "scFoundation",
    "scPRINT": "scPRINT",
    "DeepImpute": "DeepImpute",
    "MAGIC": "MAGIC",
    "ALRA": "ALRA",
}


def col_1a(m):
    if m == "RAPID":
        return S.C_SELF
    if m == "RAPID-Dict":
        return S.C_DICT
    if m == "Raw Shallow A":
        return S.C_RAW
    return S.method_color(m)


nums = {}

# ==============================================================================
# Row 1 (a, b): Independent biological libraries on same donor (GSE132044 PBMC2)
# ==============================================================================
for idx_s, (samp, p_lbl, x_left, w_ab, title_str) in enumerate([
    ("PBMC2_10x", "a", 30.5, 55.5, "PBMC2 10x Chromium v2"),
    ("PBMC2_DropSeq", "b", 117.0, 59.0, "PBMC2 Drop-seq"),
]):
    ax = ax_mm(x_left, 8.5, w_ab, 45.5)
    if samp == "PBMC2_10x":
        sub = pbmc2_10x_fair[
            (pbmc2_10x_fair["analysis_mode"] == "Shallow_to_Deep_Recovery") &
            (pbmc2_10x_fair["sample"] == "PBMC2_10x") &
            (pbmc2_10x_fair["method"].isin(DISP_1A.keys()))
        ].copy()
    else:
        sub = pbmc2[(pbmc2["analysis_mode"] == "Shallow_to_Deep_Recovery") & (pbmc2["sample"] == samp)].copy()
    sub = sub.sort_values("heldout_count_crps", ascending=True).reset_index(drop=True)
    raw_crps = float(sub[sub.method == "Raw Shallow A"].heldout_count_crps.iloc[0])
    S.ref_line(ax, x=raw_crps, color=S.C_RAW)

    for i_r, r in sub.iterrows():
        m_k = r.method
        cv = float(r.heldout_count_crps)
        c_m = col_1a(m_k)
        is_our = m_k in ("RAPID", "RAPID-Dict")
        ax.barh(i_r, cv, height=0.68, color=S._mix(c_m, "white", 0.06 if is_our else 0.18),
                edgecolor=S.stroke_color(c_m, 0.42), lw=0.45, zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(0.025, 100.0)
    ax.set_xticks([0.03, 0.1, 0.3, 1.0, 10.0, 100.0])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "10", "100"], fontsize=S.FS_TICK)
    ax.minorticks_off()
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels([DISP_1A.get(m, m) for m in sub.method], fontsize=S.FS_TICK)
    for tl, m_k in zip(ax.get_yticklabels(), sub.method):
        tl.set_color(S.C_LABEL)
        if m_k in ("RAPID", "RAPID-Dict"):
            tl.set_fontweight("bold")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Held-out deep-sequencing count CRPS", fontsize=S.FS_AXIS)
    ax.set_title(title_str, loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=3.0)
    S.panel_label(fig, ax, p_lbl, dx=-0.155, dy=0.015)
    nums[f"pbmc2_{samp}_crps"] = {DISP_1A.get(m, m): round(float(v), 5) for m, v in zip(sub.method, sub.heldout_count_crps)}

# ==============================================================================
# Row 2 (c, d): 3x3 capture x sequencing UMI ratio vs captured truth X_cap (c)
# + Severe compound loss (c_cap=0.25, p_seq=0.10) captured-library count CRPS (d)
# ==============================================================================
sat = pbmc2[pbmc2.analysis_mode == "Saturated_LowCapture_SelfBraking_DropSeq_704M"].copy()
SAT_DISP = {
    "Observed Saturated Drop-seq (99.3% sat)": "Observed (99.3% det.)",
    "RAPID (Molecule Self-Braking, p=0.9)": "RAPID (90% reads)",
    "RAPID (Molecule Self-Braking, even if asked for 10x reads p=0.1!)": "RAPID (forced 10% reads)",
    "SAVER": "SAVER",
    "SAVER-MI": "SAVER (MI)",
    "scVI": "scVI",
    "DCA": "DCA",
    "MAGIC": "MAGIC",
    "ALRA": "ALRA",
    "RECODE": "RECODE",
    "scFoundation (f=1.05)": "scFoundation (1.05× fold)",
    "scFoundation (t4=10k target)": "scFoundation (10k)",
}
nums["saturated_dropseq_self_braking"] = {
    SAT_DISP[r.method]: {
        "umi_inflation": round(float(r.total_umi_inflation_vs_input), 4),
        "pcc_vs_bulk": round(float(r.pcc_vs_bulk_tpm), 4),
        "crps": round(float(r.heldout_count_crps), 5),
        "zero_fill_pct": round(float(r.zero_entry_fill_fraction * 100), 3),
    }
    for _, r in sat.iterrows()
}

# ---------- c: 3x3 capture efficiency x sequencing depth UMI ratio vs captured truth X_cap ----------
ax = ax_mm(18.0, 69.0, 68.5, 44.5)
CROSS_DISP = {
    "RAPID (Zero-Ref Molecule Physics)": "RAPID",
    "Observed Y_obs": "Low-depth raw",
    "SAVER": "SAVER",
    "SAVER-MI": "SAVER (MI)",
    "scVI": "scVI",
    "scVI-MI": "scVI (MI)",
    "DCA": "DCA",
    "RECODE": "RECODE",
    "scFoundation (UMI-density f)": "scFoundation (10× fold)",
    "scFoundation (t4=10k target)": "scFoundation (10k)",
    "MAGIC": "MAGIC",
    "ALRA": "ALRA",
}


def col_cr(m):
    if m.startswith("RAPID"):
        return S.C_SELF
    if m.startswith("Observed"):
        return S.C_RAW
    if m == "scVI-MI":
        return S.method_color("scVI-MI")
    if "t4" in m and "scFoundation" in m:
        return S.method_color("scFoundation (t4)")
    if "scFoundation" in m:
        return S.method_color("scFoundation")
    return S.method_color(m)


p10_cr = cross[cross.seq_depth == 0.10].groupby(["capture_eff", "method"])["umi_ratio_vs_captured_truth"].mean().unstack()
caps = [1.0, 0.5, 0.25]
x_pos = np.array([0, 1, 2], dtype=float)
S.ref_line(ax, y=1.0, color=S.C_REF)

SHOW_LINES = [
    ("RAPID (Zero-Ref Molecule Physics)", "-", "o", 1.5),
    ("Observed Y_obs", "--", "o", 0.95),
    ("SAVER", "-", "o", 0.90),
    ("scVI", "-", "o", 0.90),
    ("RECODE", "-", "o", 0.85),
    ("scFoundation (UMI-density f)", "--", "o", 0.90),
    ("scFoundation (t4=10k target)", "-", "o", 1.00),
    ("MAGIC", "-", "o", 0.95),
    ("ALRA", "-", "o", 0.95),
]
for m_k, ls_m, mk_m, lw_m in SHOW_LINES:
    ys = np.array([float(p10_cr.loc[c, m_k]) if m_k in p10_cr.columns else np.nan for c in caps], dtype=float)
    msk = np.isfinite(ys)
    is_rap = m_k.startswith("RAPID")
    ax.plot(x_pos[msk], ys[msk], ls=ls_m, marker=mk_m, markersize=3.8 if is_rap else 2.8,
            lw=lw_m, color=col_cr(m_k), label=CROSS_DISP[m_k], zorder=6 if is_rap else 3)

ax.set_yscale("log")
ax.set_ylim(0.25, 220.0)
ax.set_yticks([0.3, 1.0, 3.0, 10.0, 30.0])
ax.set_yticklabels(["0.3×", "1.0×", "3×", "10×", "30×"], fontsize=S.FS_TICK)
ax.minorticks_off()
ax.set_xticks(x_pos)
ax.set_xticklabels(["$c_{\\mathrm{cap}} = 1.00$", "$c_{\\mathrm{cap}} = 0.50$", "$c_{\\mathrm{cap}} = 0.25$"], fontsize=S.FS_TICK)
ax.set_ylabel("UMI ratio $\\hat{Y} / X_{\\mathrm{cap}}$ (10% reads)", fontsize=S.FS_AXIS)
leg_d = ax.legend(loc="upper left", fontsize=S.FS_LEGEND, ncol=2, frameon=False, markerscale=0.80,
                  handlelength=0.95, handletextpad=0.22, columnspacing=0.45, labelspacing=0.14)
for t_d in leg_d.get_texts():
    t_d.set_color(S.C_LABEL)
    if t_d.get_text() == "RAPID":
        t_d.set_fontweight("bold")
S.panel_label(fig, ax, "c", dx=-0.088, dy=0.015)
nums["crossover_umi_ratio_p010"] = p10_cr.round(4).to_dict()

# ---------- d: Severe compound loss (c_cap=0.25, p_seq=0.10) captured-library count CRPS ----------
ax = ax_mm(117.0, 69.0, 59.0, 44.5)
sev = cross[(cross.capture_eff == 0.25) & (cross.seq_depth == 0.10)].groupby("method")[
    ["count_crps_vs_captured_lib", "uncaptured_zero_hallucination_rate", "ci95_cov_vs_captured_lib"]
].mean().sort_values("count_crps_vs_captured_lib", ascending=True)

raw_sev = float(sev.loc["Observed Y_obs", "count_crps_vs_captured_lib"])
S.ref_line(ax, x=raw_sev, color=S.C_RAW)

for i_m, (m_k, r) in enumerate(sev.iterrows()):
    cv = float(r.count_crps_vs_captured_lib)
    c_m = col_cr(m_k)
    is_rap = m_k.startswith("RAPID")
    ax.barh(i_m, cv, height=0.66, color=S._mix(c_m, "white", 0.06 if is_rap else 0.18),
            edgecolor=S.stroke_color(c_m, 0.42), lw=0.45, zorder=3)

ax.set_xscale("log")
ax.set_xlim(0.02, 7.5)
ax.set_xticks([0.03, 0.1, 0.3, 1.0, 3.0])
ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3"], fontsize=S.FS_TICK)
ax.minorticks_off()
ax.set_yticks(range(len(sev)))
ax.set_yticklabels([CROSS_DISP[m] for m in sev.index], fontsize=S.FS_TICK)
for tl, m_k in zip(ax.get_yticklabels(), sev.index):
    tl.set_color(S.C_LABEL)
    if m_k.startswith("RAPID"):
        tl.set_fontweight("bold")
ax.invert_yaxis()
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Captured-library count CRPS (10% reads)", fontsize=S.FS_AXIS)
S.panel_label(fig, ax, "d", dx=-0.155, dy=0.015)
nums["severe_compound_c025_p010"] = sev.round(5).to_dict()

# ==============================================================================
# Row 3 (e, f): 3x3 posterior SD scaling (e) & Read-length trimming control (f)
# ==============================================================================
ax = ax_mm(18.0, 129.5, 68.5, 42.0)
rap_cr = cross[cross.method == "RAPID (Zero-Ref Molecule Physics)"].groupby(["capture_eff", "seq_depth"])[
    ["posterior_rel_sd", "ci95_cov_vs_captured_lib", "umi_ratio_vs_captured_truth"]
].mean().reset_index()

SEQ_STYLES = [
    (0.90, "90% reads", "#9BBAD9"),
    (0.25, "25% reads", "#5C8EC4"),
    (0.10, "10% reads", "#24588E"),
]
bar_w = 0.25
for j_s, (sq, sq_lbl, col_s) in enumerate(SEQ_STYLES):
    sub_s = rap_cr[rap_cr.seq_depth == sq].set_index("capture_eff").reindex(caps)
    xs_b = x_pos + (j_s - 1) * bar_w
    ys_sd = sub_s["posterior_rel_sd"].to_numpy() * 100.0
    ax.bar(xs_b, ys_sd, width=bar_w * 0.88, color=S._mix(col_s, "white", 0.08),
           edgecolor=S.stroke_color(col_s, 0.42), lw=0.45, label=sq_lbl, zorder=3)

ax.set_xticks(x_pos)
ax.set_xticklabels(["$c_{\\mathrm{cap}} = 1.00$", "$c_{\\mathrm{cap}} = 0.50$", "$c_{\\mathrm{cap}} = 0.25$"], fontsize=S.FS_TICK)
ax.tick_params(axis="y", labelsize=S.FS_TICK)
ax.set_ylim(0, 14.0)
ax.set_ylabel("RAPID posterior relative s.d. (%)", fontsize=S.FS_AXIS)
ax.legend(loc="upper right", fontsize=S.FS_LEGEND, frameon=False)
S.panel_label(fig, ax, "e", dx=-0.088, dy=0.015)
nums["rapid_3x3_uncertainty_and_ci95"] = rap_cr.round(5).to_dict(orient="records")

SMP_ORD = [
    "PBMC2_10x", "PBMC2_DropSeq",
    "W1118CS_5d_1", "W1118CS_5d_2", "W1118CS_5d_3", "W1118CS_5d_4",
    "hPINK_5d_1", "hPINK_5d_2", "hPINK_5d_3", "hPINK_5d_4",
    "LRRK_3__25d", "LRRK_2__25d",
]
ov_idx = ov.set_index("sample").reindex(SMP_ORD)
ya_only = ((ov_idx["allgene_YA_total"] - ov_idx["allgene_shared_SAB"]) / ov_idx["allgene_XAB_total"] * 100.0).to_numpy()
sab = (ov_idx["allgene_shared_SAB"] / ov_idx["allgene_XAB_total"] * 100.0).to_numpy()
delta_new = ((ov_idx["allgene_XAB_total"] - ov_idx["allgene_YA_total"]) / ov_idx["allgene_XAB_total"] * 100.0).to_numpy()
nums["molecule_partition_12libs_pct"] = {
    s: {"runA_only": round(float(ya_only[i]), 2), "shared_SAB": round(float(sab[i]), 2), "delta_AB": round(float(delta_new[i]), 2)}
    for i, s in enumerate(SMP_ORD)
}

ax_h = ax_mm(112.0, 129.5, 64.0, 42.0)
r_row = lrrk_clip.iloc[0]
vals_rl = [float(r_row["mean_umi_A_55bp"]), float(r_row["mean_umi_B_55bp_clipped"]), float(r_row["mean_umi_B_91bp"])]
cols_rl = ["#737D87", "#9AA6B2", "#525B66"]
for k_rl, (v_rl, c_rl) in enumerate(zip(vals_rl, cols_rl)):
    ax_h.bar(k_rl, v_rl, width=0.48, color=S._mix(c_rl, "white", 0.14),
             edgecolor=S.stroke_color(c_rl, 0.42), lw=0.45, zorder=2)
ax_h.set_xticks([0, 1, 2])
ax_h.set_xticklabels(["NextSeq\n(55 bp)", "NovaSeq\n(trimmed 55 bp)", "NovaSeq\n(91 bp)"], fontsize=S.FS_TICK)
ax_h.tick_params(axis="y", labelsize=S.FS_TICK)
ax_h.set_ylabel("Mean UMIs per cell", fontsize=S.FS_AXIS)
ax_h.set_ylim(0, 3200)
S.panel_label(fig, ax_h, "f", dx=-0.110, dy=0.015)
nums["read_length_control_lrrk2"] = {
    "mean_umi_A_55bp": round(vals_rl[0], 2),
    "mean_umi_B_55bp_clipped": round(vals_rl[1], 2),
    "mean_umi_B_91bp": round(vals_rl[2], 2),
    "pearson_rg_91_vs_55": round(float(r_row["empirical_rg_pearson_AB91_vs_AB55"]), 5),
}

S.save(fig, os.path.join(D.OUT, "SuppFig3"))
D.record("suppfig3", nums)
print("done SuppFig3")
