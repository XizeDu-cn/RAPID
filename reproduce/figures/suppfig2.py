"""Supplementary Fig. 2 | Self-supervised 60-stratum calibration and continuous model-misspecification stress curves across 13 methods.

Panels:
  a, Self-supervised stratum temperature tau_s adaptation and 60-stratum equal-weight (left) and worst-decile (right) 95% CI coverage across alpha in [0, 1].
  b, Regime 1 (Cell-type x gene amplification heterogeneity): held-out count CRPS across alpha in [0, 1].
  c, Regime 2 (High-copy PCR outlier mixture): held-out count CRPS across alpha in [0, 1].
  d, Regime 3 (Unmodeled 30%-gene post-PCR alignment loss): held-out count CRPS across alpha in [0, 1].
  e, Regime 4 (State-coupled capture shift under biological null): within-cluster null false positives (q < 0.05).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import rapid_style as S
import rapid_data as D

S.setup()

ms = D.load_p12("p12_misspec_stress_curves.csv")
mc60 = D.load_p14("p15_misspec_60stratum_cov.csv")

W_MM, H_MM = 180.0, 214.0
fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM))


def ax_mm(l_mm, t_mm, w_mm, h_mm):
    return fig.add_axes([l_mm / W_MM, (H_MM - t_mm - h_mm) / H_MM, w_mm / W_MM, h_mm / H_MM])


M_DISP = {
    "RAPID (calibrated tau_s)": "RAPID (calibrated)",
    "RAPID (uncalibrated tau=1)": "RAPID (uncalibrated)",
    "Raw (1/p scaled)": "Raw (10× scaled)",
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

M_STYLE = [
    ("RAPID (calibrated tau_s)", S.C_SELF, "-", "o", 1.55),
    ("RAPID (uncalibrated tau=1)", S.C_RAPID_LIGHT, "--", "o", 1.10),
    ("Raw (1/p scaled)", S.C_RAW, "--", "o", 0.95),
    ("SAVER-MI", S.method_color("SAVER-MI"), "--", "o", 0.95),
    ("SAVER", S.method_color("SAVER"), "-", "o", 0.90),
    ("scVI-MI", S.method_color("scVI-MI"), "--", "o", 0.95),
    ("scVI", S.method_color("scVI"), "-", "o", 0.90),
    ("DCA", S.method_color("DCA"), "-", "o", 0.85),
    ("RECODE", S.method_color("RECODE"), "-", "o", 0.85),
    ("MAGIC", S.method_color("MAGIC"), "-", "o", 0.90),
    ("ALRA", S.method_color("ALRA"), "-", "o", 0.85),
    ("scFoundation (f=1/p)", S.method_color("scFoundation"), "-", "o", 0.90),
    ("scFoundation (t4)", S.method_color("scFoundation (t4)"), ":", "o", 0.90),
]

nums = {}

# ==============================================================================
# Panel a: 3 horizontal single-axis panels (60-stratum 95% CI, worst-decile 95% CI, mean stratum tau_s)
# ==============================================================================
ax_a1 = ax_mm(15.0, 7.5, 44.0, 44.5)
ax_a2 = ax_mm(74.0, 7.5, 44.0, 44.5)
ax_a3 = ax_mm(133.0, 7.5, 43.0, 44.5)

COV_COL = "pit_obs60_60stratum_mean"
WORST_COL = "pit_obs60_worst_decile_6strata"

tau_df = mc60[mc60["method"] == "RAPID (calibrated tau_s)"].groupby("alpha")[["mean_tau_s", COV_COL, WORST_COL]].mean()
unc_df = mc60[mc60["method"] == "RAPID (uncalibrated tau=1)"].groupby("alpha")[[COV_COL, WORST_COL]].mean()
sv_df = mc60[mc60["method"] == "SAVER-MI"].groupby("alpha")[[COV_COL, WORST_COL]].mean()
scv_df = mc60[mc60["method"] == "scVI-MI"].groupby("alpha")[[COV_COL, WORST_COL]].mean()

als = tau_df.index.to_numpy()
S.ref_line(ax_a1, y=95.0, color=S.C_REF)
ax_a1.plot(als, tau_df[COV_COL].to_numpy() * 100.0, "-o", color=S.C_SELF, lw=1.55, markersize=3.6, label="RAPID (calibrated)", zorder=5)
ax_a1.plot(als, unc_df.loc[als, COV_COL].to_numpy() * 100.0, "--o", color=S.C_RAPID_LIGHT, lw=1.10, markersize=3.0, label="RAPID (uncalibrated)", zorder=4)
ax_a1.plot(als, scv_df.loc[als, COV_COL].to_numpy() * 100.0, "--o", color=S.method_color("scVI-MI"), lw=1.0, markersize=3.0, label="scVI (MI)", zorder=3.5)
if len(sv_df) > 0:
    sv_x = sv_df.index.to_numpy()
    ax_a1.plot(sv_x, sv_df[COV_COL].to_numpy() * 100.0, "--o", color=S.method_color("SAVER-MI"), lw=1.0, markersize=3.0, label="SAVER (MI)", zorder=3)

ax_a1.set_xlim(-0.04, 1.04)
ax_a1.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax_a1.tick_params(labelsize=S.FS_TICK)
ax_a1.set_ylim(71.0, 97.8)
ax_a1.set_yticks([75, 80, 85, 90, 95])
ax_a1.set_xlabel("Misspecification severity $\\alpha$", fontsize=S.FS_AXIS)
ax_a1.set_ylabel("60-stratum 95% CI coverage (%)", fontsize=S.FS_AXIS)
lg_a = ax_a1.legend(loc="lower left", ncol=1, fontsize=S.FS_LEGEND, frameon=False,
                    handlelength=1.0, handletextpad=0.28, labelspacing=0.18)
for ta in lg_a.get_texts():
    ta.set_color(S.C_LABEL)
    if "(calibrated)" in ta.get_text():
        ta.set_fontweight("bold")
S.panel_label(fig, ax_a1, "a", dx=-0.068, dy=0.015)

S.ref_line(ax_a2, y=95.0, color=S.C_REF)
ax_a2.plot(als, tau_df[WORST_COL].to_numpy() * 100.0, "-o", color=S.C_SELF, lw=1.55, markersize=3.6, zorder=5)
ax_a2.plot(als, unc_df.loc[als, WORST_COL].to_numpy() * 100.0, "--o", color=S.C_RAPID_LIGHT, lw=1.10, markersize=3.0, zorder=4)
ax_a2.plot(als, scv_df.loc[als, WORST_COL].to_numpy() * 100.0, "--o", color=S.method_color("scVI-MI"), lw=1.0, markersize=3.0, zorder=3.5)
if len(sv_df) > 0:
    ax_a2.plot(sv_df.index.to_numpy(), sv_df[WORST_COL].to_numpy() * 100.0, "--o", color=S.method_color("SAVER-MI"), lw=1.0, markersize=3.0, zorder=3)

ax_a2.set_xlim(-0.04, 1.04)
ax_a2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax_a2.tick_params(labelsize=S.FS_TICK)
ax_a2.set_ylim(44.0, 98.0)
ax_a2.set_yticks([50, 65, 80, 95])
ax_a2.set_xlabel("Misspecification severity $\\alpha$", fontsize=S.FS_AXIS)
ax_a2.set_ylabel("Worst-decile 95% CI coverage (%)", fontsize=S.FS_AXIS)

S.ref_line(ax_a3, y=1.0, color=S.C_REF)
ax_a3.plot(als, tau_df["mean_tau_s"].to_numpy(), "-o", color=S.C_SELF, lw=1.55, markersize=3.6, zorder=5)
ax_a3.set_xlim(-0.04, 1.04)
ax_a3.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax_a3.tick_params(labelsize=S.FS_TICK)
ax_a3.set_ylim(0.95, 1.42)
ax_a3.set_yticks([1.0, 1.1, 1.2, 1.3, 1.4])
ax_a3.set_xlabel("Misspecification severity $\\alpha$", fontsize=S.FS_AXIS)
ax_a3.set_ylabel("Mean stratum temperature, $\\tau_s$", fontsize=S.FS_AXIS)

nums["tau_and_60stratum_ci95_across_alpha"] = {
    "rapid_cal": {str(a): {"mean_tau_s": round(float(r.mean_tau_s), 4),
                           "cov95_60stratum_pct": round(float(r[COV_COL]) * 100.0, 2),
                           "cov95_worst_decile_pct": round(float(r[WORST_COL]) * 100.0, 2)}
                  for a, r in tau_df.iterrows()},
    "rapid_uncal": {str(a): {"cov95_60stratum_pct": round(float(r[COV_COL]) * 100.0, 2),
                             "cov95_worst_decile_pct": round(float(r[WORST_COL]) * 100.0, 2)}
                    for a, r in unc_df.iterrows()},
    "scvi_mi": {str(a): {"cov95_60stratum_pct": round(float(r[COV_COL]) * 100.0, 2),
                         "cov95_worst_decile_pct": round(float(r[WORST_COL]) * 100.0, 2)}
                for a, r in scv_df.iterrows()},
    "saver_mi": {str(a): {"cov95_60stratum_pct": round(float(r[COV_COL]) * 100.0, 2),
                          "cov95_worst_decile_pct": round(float(r[WORST_COL]) * 100.0, 2)}
                 for a, r in sv_df.iterrows()},
}

# ==============================================================================
# Panels b, c, d, e: 4 misspecification stress regimes across all 13 methods
# ==============================================================================
REG_PANELS = [
    ("CellType_Amp_Het", "count_crps", True, "b", 16.5, 81.5,
     "Cell-type × gene amplification heterogeneity", "Held-out count CRPS"),
    ("Bimodal_NonZTNB", "count_crps", True, "c", 104.5, 81.5,
     "High-copy PCR outlier mixture (non-ZTNB)", "Held-out count CRPS"),
    ("Unmodeled_Align_Loss", "count_crps", True, "d", 16.5, 149.5,
     "Unmodeled 30%-gene post-PCR alignment loss", "Held-out count CRPS"),
    ("State_Coupled_Null_Shift", "null_fp_q05", False, "e", 104.5, 149.5,
     "State-coupled capture shift under biological null", "False-positive DE genes (q < 0.05)"),
]

shared_handles = []
for reg_k, met_k, use_log, p_ltr, lx, ty, ttl, ylbl in REG_PANELS:
    ax = ax_mm(lx, ty, 68.0 if lx > 50 else 69.5, 51.0)
    sub_r = ms[ms["regime"] == reg_k].groupby(["alpha", "method"])[met_k].mean().unstack()
    reg_num = {}
    for m_k, col_m, ls_m, mk_m, lw_m in M_STYLE:
        if m_k not in sub_r.columns:
            continue
        ser = sub_r[m_k].dropna()
        if len(ser) == 0:
            continue
        xs_m = ser.index.to_numpy()
        ys_m = ser.to_numpy()
        if use_log:
            ys_m = np.maximum(ys_m, 1e-3)
        is_rap = (m_k == "RAPID (calibrated tau_s)")
        ln, = ax.plot(xs_m, ys_m, color=col_m, ls=ls_m, marker=mk_m,
                      markersize=3.6 if is_rap else 2.6, lw=lw_m,
                      alpha=1.0 if is_rap else 0.85,
                      zorder=6 if is_rap else 3, label=M_DISP[m_k])
        if p_ltr == "b":
            shared_handles.append(ln)
        reg_num[m_k] = {str(round(float(k), 2)): round(float(v), 4) for k, v in ser.items()}

    if use_log:
        ax.set_yscale("log")
        ax.set_yticks([0.1, 1.0])
        ax.set_yticklabels(["0.1", "1"])
        ax.minorticks_off()
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.tick_params(labelsize=S.FS_TICK)
    ax.set_xlabel("Misspecification severity $\\alpha$", fontsize=S.FS_AXIS)
    ax.set_ylabel(ylbl, fontsize=S.FS_AXIS)
    ax.set_title(ttl, loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=3.2)
    S.panel_label(fig, ax, p_ltr, dx=-0.082, dy=0.015)
    nums[f"stress_{reg_k}_{met_k}"] = reg_num

lg_shared = fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.50, 1 - 63.0 / H_MM),
                       ncol=7, fontsize=S.FS_LEGEND, frameon=False, markerscale=0.9,
                       handlelength=1.1, handletextpad=0.25, columnspacing=0.65, labelspacing=0.22)
for tc in lg_shared.get_texts():
    tc.set_color(S.C_LABEL)
    if "cal." in tc.get_text():
        tc.set_fontweight("bold")

S.save(fig, os.path.join(D.OUT, "SuppFig2"))
D.record("suppfig2", nums)
print("done SuppFig2")
