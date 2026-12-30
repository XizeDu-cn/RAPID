"""Supplementary Fig. 1 | Decomposed empirical retention ECDFs, unbiased 32-gene detection-curve atlas across all eight 10x datasets and complete 60-stratum calibration matrices."""
import glob
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import pearsonr
import rapid_style as S
import rapid_data as D

S.setup()

atlas = D.load("B_*/wave0_directions/dir3_blindspot_gene_atlas.csv")
rg_sum = D.load_p10("tables/p10_rg_physical_summary.csv")
rule32 = D.load_p14_json("p14_rule32_gene_curves_8libs.json")
paired_blind = D.load_p10("tables/paired_shallow_deep_blind_recovery.csv")

s60_files = sorted(glob.glob(os.path.join(D.ROOT, "E_*/P6_8libs_extras/*/extras/a6_p0.1/s60_coverage_p0.1.csv")))
s60 = pd.concat([pd.read_csv(f).assign(library=f.split(os.sep)[-4]) for f in s60_files], ignore_index=True)

W_MM, H_MM = 180.0, 228.0
fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM))


def ax_mm(l_mm, t_mm, w_mm, h_mm):
    return fig.add_axes([l_mm / W_MM, (H_MM - t_mm - h_mm) / H_MM, w_mm / W_MM, h_mm / H_MM])


nums = {}

# ==============================================================================
# Row 1 (a): Decomposed ECDF panels (10x 10% reads, 10x 25% reads, 12 Real Resequenced)
# ==============================================================================
x_grid = np.linspace(0, 1, 201)
ecdf_specs = [
    ("10% reads", "10x_010", S.C_SELF, 0.10),
    ("25% reads", "10x_025", S.C_DICT, 0.25),
    ("Physical resequencing", "real_12", "#2E8B75", None),
]
for idx, (ttl, mode, col, p_ref) in enumerate(ecdf_specs):
    ax = ax_mm(13.0 + idx * 56.0, 9.0, 48.5, 32.0)
    curves = []
    pooled = []
    if mode.startswith("10x"):
        pv = 0.10 if mode.endswith("010") else 0.25
        for lk in D.LIBS:
            v = np.sort(atlas.loc[(np.isclose(atlas.p, pv)) & (atlas.library == lk), "r_g_oracle"].to_numpy())
            pooled.append(v)
            yc = np.searchsorted(v, x_grid, side="right") / len(v)
            curves.append(yc)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=0.45, alpha=0.35, zorder=2)
        ax.axvline(pv, color=S.C_ALERT, ls=(0, (3, 2)), lw=0.65, zorder=1.5, label="Linear ref.")
    else:
        p_vals = []
        for smp in rg_sum["sample"].astype(str):
            dfr = D.load_p10(f"rg_audit/{smp}_rg_physical_audit.csv")
            v = np.sort(dfr.loc[dfr["umi_sum_AB"] >= 30, "r_g_empirical_AB"].to_numpy())
            p_vals.append(float(dfr["p_AB_global"].iloc[0]))
            pooled.append(v)
            yc = np.searchsorted(v, x_grid, side="right") / len(v)
            curves.append(yc)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=0.45, alpha=0.35, zorder=2)
        ax.axvline(min(p_vals), color=S.C_ALERT, ls=(0, (3, 2)), lw=0.60, zorder=1.5)
        ax.axvline(max(p_vals), color=S.C_ALERT, ls=(0, (3, 2)), lw=0.60, zorder=1.5)
        nums["phys_p_AB_range"] = [round(min(p_vals), 4), round(max(p_vals), 4)]
    c_mat = np.vstack(curves)
    ax.fill_between(x_grid, c_mat.min(axis=0), c_mat.max(axis=0),
                    color=col, alpha=0.14, lw=0, label="Library range")
    ax.plot(x_grid, c_mat.mean(axis=0), color=col, lw=1.35, label="Mean ECDF", zorder=4)
    vp = np.sort(np.concatenate(pooled))
    ax.plot(vp, np.arange(1, len(vp) + 1) / len(vp), color=S.C_TRUTH, ls="--", lw=0.85, label="Pooled ECDF", zorder=4.2)
    nums[f"ecdf_{mode}_median"] = round(float(np.median(vp)), 4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.tick_params(labelsize=S.FS_TICK)
    ax.set_xlabel("Empirical UMI retention (%)", fontsize=S.FS_AXIS)
    if idx == 0:
        ax.set_ylabel("Cumulative gene fraction", fontsize=S.FS_AXIS)
        S.panel_label(fig, ax, "a", dx=-0.062, dy=0.015)
    ax.set_title(ttl, loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=2.5)
    if idx == 0:
        ax.legend(loc="lower right", fontsize=S.FS_LEGEND, frameon=False, handlelength=0.95,
                  handletextpad=0.25, labelspacing=0.16)

# ==============================================================================
# Row 2 & 3 (b): Unbiased 32-gene detection curve atlas (8 datasets x 4 quantiles)
# ==============================================================================
LIB_SHORT = {
    "pbmc_1k_v3": "PBMC 1k v3",
    "pbmc8k": "PBMC 8k v2",
    "pbmc_10k_protein_v3": "PBMC 10k CITE-seq",
    "pbmc60k_hashing_gemx": "PBMC 60k Hashing",
    "human_gbm_3pv3_wta": "Human Glioblastoma",
    "a375_crispr_rab1a_v31": "A375 CRISPR Screen",
    "mouse_neurons_10k_nextgem": "Mouse Neurons NextGEM",
    "mouse_neurons_10k_gemx": "Mouse Neurons GEM-X",
}
Q_COLS = {"Min": "#D16B38", "T1": "#7A4D8B", "T2": "#2E8B75", "Max": S.C_SELF}

for i_lib, lk in enumerate(D.LIBS):
    r_i, c_i = divmod(i_lib, 4)
    ax = ax_mm(13.0 + c_i * 41.8, 56.5 + r_i * 42.0, 35.8, 31.0)
    sub_c = [d for d in rule32 if d["library"] == lk]
    ax.plot([0, 1], [0, 1], ls=":", lw=0.55, color=S.C_REF, zorder=1)
    for item in sub_c:
        qt = item["quantile_tier"]
        col = Q_COLS[qt]
        ax.plot(item["p_grid"], item["r_fit_grid"], color=col, lw=1.0, zorder=3,
                label=f"{qt}: {item['gene']}")
        ax.scatter(item["p_obs"], item["r_obs"], s=9, facecolor="white", edgecolor=col, lw=0.75, zorder=4)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.03)
    ax.set_xticks([0.1, 0.5, 1.0])
    ax.set_xticklabels(["10", "50", "100"])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(labelsize=S.FS_TICK)
    ax.set_title(LIB_SHORT[lk], loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=2.2)
    ax.legend(loc="lower right", fontsize=S.FS_LEGEND, frameon=False, handlelength=0.80,
              handletextpad=0.22, labelspacing=0.12, borderaxespad=0.10)
    if c_i == 0:
        ax.set_ylabel("Detection prob., $r_g$", fontsize=S.FS_AXIS)
    if r_i == 1:
        ax.set_xlabel("Read fraction (%)", fontsize=S.FS_AXIS)
    if i_lib == 0:
        S.panel_label(fig, ax, "b", dx=-0.062, dy=0.015)

# ==============================================================================
# Row 4 (c, d): Complete 60-stratum entry count & before/after calibration maps
# ==============================================================================
raw_60 = s60[s60.pool == "Self-MLP"].groupby("stratum").agg(n_mean=("n", "mean"), cov_mean=("cov95", "mean"), n_sum=("n", "sum"))
cal_60 = s60[s60.pool == "Self-MLP+selfcalib"].groupby("stratum").agg(n_mean=("n", "mean"), cov_mean=("cov95", "mean"), n_sum=("n", "sum"))

s_cal_all = s60[s60.pool == "Self-MLP+selfcalib"]
eq_cov = float(s_cal_all[s_cal_all.n >= 2000].cov95.mean()) * 100.0
wt_cov = float((s_cal_all.cov95 * s_cal_all.n).sum() / s_cal_all.n.sum()) * 100.0
s_raw_all = s60[s60.pool == "Self-MLP"]
eq_raw = float(s_raw_all[s_raw_all.n >= 2000].cov95.mean()) * 100.0
nums["s60_uncal_eq_cov_pct"] = round(eq_raw, 2)
nums["s60_cal_eq_cov_pct"] = round(eq_cov, 2)
nums["s60_cal_wt_cov_pct"] = round(wt_cov, 2)

mat_n = np.zeros((4, 15))
mat_raw = np.zeros((4, 15))
mat_cal = np.zeros((4, 15))
for st in range(60):
    cb_i = st // 15
    rem_i = st % 15
    mat_n[cb_i, rem_i] = np.log10(max(float(cal_60.loc[st, "n_mean"]), 1.0)) if st in cal_60.index else 0.0
    mat_raw[cb_i, rem_i] = float(raw_60.loc[st, "cov_mean"]) * 100.0 if st in raw_60.index else np.nan
    mat_cal[cb_i, rem_i] = float(cal_60.loc[st, "cov_mean"]) * 100.0 if st in cal_60.index else np.nan

x_lbls_15 = [f"Q{q+1}·T{t+1}" for q in range(5) for t in range(3)]
y_lbls_4 = ["y = 0", "y = 1", "y = 2–4", "y ≥ 5"]

ax_c = ax_mm(13.5, 148.0, 68.0, 23.0)
im_c = ax_c.imshow(mat_n, aspect="auto", cmap=S.CMAP_SCORE, vmin=2.0, vmax=6.0)
for sp in ax_c.spines.values():
    sp.set_visible(True)
    sp.set_edgecolor("#737D87")
    sp.set_linewidth(0.45)
ax_c.set_xticks(range(15))
ax_c.set_xticklabels(x_lbls_15, rotation=48, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
ax_c.set_yticks(range(4))
ax_c.set_yticklabels(y_lbls_4, fontsize=S.FS_TICK)
cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.026, pad=0.02, ticks=[2, 4, 6])
cb_c.outline.set_linewidth(0.4)
cb_c.outline.set_edgecolor("#737D87")
cb_c.ax.tick_params(labelsize=S.FS_TICK)
cb_c.set_label("$\\log_{10}$(entries)", fontsize=S.FS_AXIS, color=S.C_LABEL)
S.panel_label(fig, ax_c, "c", dx=-0.050, dy=0.015)

norm_cov = TwoSlopeNorm(vmin=85.0, vcenter=95.0, vmax=100.0)
for j_idx, (mat_cov, ttl_d, x_d, y_top_d, w_d, h_d) in enumerate([
    (mat_raw, "Uncalibrated ($\\tau = 1$)", 99.0, 148.0, 66.5, 23.0),
    (mat_cal, "Calibrated ($\\tau_s$)", 13.5, 187.5, 95.5, 28.5),
]):
    ax_d = ax_mm(x_d, y_top_d, w_d, h_d)
    im_d = ax_d.imshow(mat_cov, aspect="auto", cmap=S.CMAP_DIV, norm=norm_cov)
    for sp in ax_d.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#737D87")
        sp.set_linewidth(0.45)
    ax_d.set_xticks(range(15))
    ax_d.set_xticklabels(x_lbls_15, rotation=48, ha="right", rotation_mode="anchor", fontsize=S.FS_TICK)
    ax_d.set_yticks(range(4))
    ax_d.set_yticklabels(y_lbls_4, fontsize=S.FS_TICK)
    ax_d.set_title(ttl_d, loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=2.5)
    if j_idx == 1:
        for r_ in range(4):
            for c_ in range(15):
                if np.isfinite(mat_cov[r_, c_]):
                    val_c = mat_cov[r_, c_]
                    ax_d.text(c_, r_, f"{val_c:.1f}", ha="center", va="center", fontsize=S.FS_TICK,
                              color="white" if (val_c < 88.0 or val_c > 98.8) else S.C_LABEL)
    cb_d = fig.colorbar(im_d, ax=ax_d, fraction=0.026 if j_idx == 0 else 0.020, pad=0.02, ticks=[85, 90, 95, 100])
    cb_d.outline.set_linewidth(0.4)
    cb_d.outline.set_edgecolor("#737D87")
    cb_d.ax.tick_params(labelsize=S.FS_TICK)
    cb_d.set_label("95% CI cov. (%)", fontsize=S.FS_AXIS, color=S.C_LABEL)
    if j_idx == 0:
        S.panel_label(fig, ax_d, "d", dx=-0.050, dy=0.015)

# ==============================================================================
# Row 5 Right (e): Continuous UMI retention curves in PBMC 10k fitted from 10% reads
# ==============================================================================
ax_e = ax_mm(130.5, 184.5, 45.5, 31.5)
with open(os.path.join(D.P12_DIR, "fig1c_gene_curves.json")) as _fc:
    c_curves = json.load(_fc)
p_grid = np.asarray(c_curves["p_grid"]) * 100.0
p_pts = np.asarray(c_curves["p_pts"]) * 100.0
ax_e.plot([0, 100], [0, 100], color=S.C_REF, lw=0.65, ls=(0, (3, 2)), zorder=1.5)
ax_e.axvline(10.0, color=S.C_RAW, lw=0.55, ls=":", zorder=1.6)
GENE_CURVE_STYLE = [
    ("NKG7", "#2E8B75"),
    ("LYZ", "#24588E"),
    ("S100A8", "#7A4D8B"),
    ("CRIP1", "#D16B38"),
]
leg_e_handles = []
for gs, gcol in GENE_CURVE_STYLE:
    gd = c_curves["genes"][gs]
    ln_g, = ax_e.plot(p_grid, np.asarray(gd["curve_pred"]) * 100.0, color=gcol, lw=1.35, zorder=3.0, label=gs)
    leg_e_handles.append(ln_g)
    ax_e.scatter(p_pts, np.asarray(gd["pts_emp"]) * 100.0, s=12.5, facecolor="white", edgecolor=gcol, lw=0.90, zorder=4.2)
leg_e_handles.extend([
    Line2D([0], [0], marker="o", ls="none", ms=3.3, mfc="white", mec=S.C_LABEL, mew=0.80, label="Observed"),
    Line2D([0], [0], color=S.C_REF, lw=0.65, ls=(0, (3, 2)), label="Linear"),
])
ax_e.set_xlim(0.0, 100.0)
ax_e.set_ylim(0.0, 103.0)
ax_e.set_xticks([0, 25, 50, 75, 100])
ax_e.set_yticks([0, 50, 100])
ax_e.tick_params(labelsize=S.FS_TICK)
ax_e.set_xlabel("Subsampled read fraction (%)", fontsize=S.FS_AXIS)
ax_e.set_ylabel("UMI retention (%)", fontsize=S.FS_AXIS)
leg_e = ax_e.legend(handles=leg_e_handles, loc="lower right", bbox_to_anchor=(1.03, -0.01), ncol=2,
                    handlelength=0.82, fontsize=S.FS_LEGEND, handletextpad=0.22, labelspacing=0.14,
                    columnspacing=0.55, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, borderpad=0.10)
for txt in leg_e.get_texts():
    if txt.get_text() in {gs for gs, _ in GENE_CURVE_STYLE}:
        txt.set_fontstyle("italic")
leg_e.set_zorder(6.0)
S.panel_label(fig, ax_e, "e", dx=-0.068, dy=0.015)

S.save(fig, os.path.join(D.OUT, "SuppFig1"))
D.record("suppfig1", nums)
print("done SuppFig1")
