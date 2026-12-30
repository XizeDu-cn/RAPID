"""Extended Data Fig. 5 | Fold-change fidelity, count-only profile transfer, cross-platform resequencing and matched-donor bulk validation.
a, Pearson correlation of estimated log2 fold changes against full-depth values across three subsampled read fractions (left) and regression slope versus Pearson correlation across 16 evaluated workflows at 10% reads (right).
b, Leave-one-library-out recall at 5% empirical FDR against fold-change filtered truth across four human PBMC and two mouse neural datasets at 25% and 10% reads.
c, Cross-sequencer paired PBMC resequencing (GSE197452): realized FDR at q < 0.05 versus recall at 5% empirical FDR across native (100%), 25% and 10% matched-run depths.
d, Matched-donor bulk RNA-seq unexpressed-gene false-positive rate versus pseudobulk Pearson correlation on human PBMC2 10x run A (GSE132044).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
import rapid_style as S
import rapid_data as D

S.setup()

SELF = "Self-MLP+selfcalib"
tr = D.load("B_*/wave0_directions/dir3b_dict_transfer.csv")
shr = D.load_p14("p15_readsplit_lfc_8lib.csv")
bench = D.load("B_*/wave3_simmons_paired/simmons_independent_run_de_benchmark.csv")
nbt = D.load("B_*/wave3_simmons_paired/simmons_per_gene_nonbinomial_test.csv")
ortho = D.load_p10("tables/p10_pbmc2_orthogonal_validation.csv")

PAIRS = ["3p_PBMC_Ill_vs_Ult", "5p_PBMC_IllPE_vs_IllSE", "5p_PBMC_IllPE_vs_Ult"]
REGIMES = ["Native_RunB", "Shallow_RunB_p0.25", "Shallow_RunB_p0.10"]
REG_LAB = {
    "Native_RunB": "100% matched run",
    "Shallow_RunB_p0.25": "25% matched run",
    "Shallow_RunB_p0.10": "10% matched run",
}

H = 158.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


# ==============================================================================
# Row 1 (a, b): log2FC Pearson r & slope-vs-r scatter (a); LOLO filtered-truth recall (b)
# ==============================================================================
libs_b = sorted(shr.library.unique())
ps = [0.50, 0.25, 0.10]
b_methods = [("Raw_Y", "Raw counts", S.C_RAW), (SELF, "RAPID", S.C_SELF)]
b_tests = {}
for col in ("log2fc_retention_slope", "log2fc_pearson_r"):
    for p in ps:
        v_raw = shr[(shr.method == "Raw_Y") & (shr.p == p)].set_index("library")[col].reindex(libs_b)
        v_rap = shr[(shr.method == SELF) & (shr.p == p)].set_index("library")[col].reindex(libs_b)
        ok = pd.concat({"Raw_Y": v_raw, SELF: v_rap}, axis=1).dropna()
        b_tests[f"{col}_p{p}"] = float(wilcoxon(ok[SELF] - ok["Raw_Y"]).pvalue)

ax = ax_mm(13.5, 10.0, 33.5, 33.0)
ylim_b1 = (0.815, 1.008)
a_lfc_summary = {}
for i, p in enumerate(ps):
    vv = {}
    for j, (m, lab, c) in enumerate(b_methods):
        v = shr[(shr.method == m) & (shr.p == p)].set_index("library")["log2fc_pearson_r"].reindex(libs_b)
        vv[m] = v
        S.box(ax, i + (j - 0.5) * 0.38, v.to_numpy(), c, width=0.34, seed=10 + i * 2 + j)
    ok = pd.concat(vv, axis=1).dropna()
    for _, rw in ok.iterrows():
        ax.plot([i - 0.19, i + 0.19], [rw["Raw_Y"], rw[SELF]], color="#B0B8C1", lw=0.4, alpha=0.35, zorder=1.5)
    pw = b_tests[f"log2fc_pearson_r_p{p}"]
    med_rap = float(np.median(ok[SELF]))
    med_raw = float(np.median(ok["Raw_Y"]))
    a_lfc_summary[str(p)] = {
        "rapid_median_r": round(med_rap, 4),
        "rapid_mean_r": round(float(ok[SELF].mean()), 4),
        "raw_median_r": round(med_raw, 4),
        "raw_mean_r": round(float(ok["Raw_Y"].mean()), 4),
        "wilcoxon_p_r": pw,
    }
    if pw < 0.05 and med_rap > med_raw:
        top = ylim_b1[1] - (ylim_b1[1] - ylim_b1[0]) * 0.090
        S.sig_bracket(ax, i - 0.19, i + 0.19, top, pw, h=(ylim_b1[1] - ylim_b1[0]) * 0.022, fontsize=S.FS_TICK)
ax.set_xticks(range(3))
ax.set_xticklabels(["50", "25", "10"], fontsize=S.FS_TICK)
ax.tick_params(axis="y", labelsize=S.FS_TICK)
ax.set_xlabel("Subsampled read fraction (%)", fontsize=S.FS_AXIS)
ax.set_ylabel("Read-split log$_2$FC Pearson r", fontsize=S.FS_AXIS)
ax.set_ylim(*ylim_b1)
ax.set_xlim(-0.6, 2.6)
lg_a1 = ax.legend(
    handles=[S.box_handle(c, lab) for _, lab, c in b_methods],
    loc="lower left",
    bbox_to_anchor=(-0.05, 1.02),
    ncol=2,
    fontsize=S.FS_LEGEND,
    handlelength=0.95,
    handletextpad=0.3,
    columnspacing=0.6,
)
for t_ in lg_a1.get_texts():
    t_.set_color(S.C_LABEL)
    if S.is_rapid(t_.get_text()):
        t_.set_fontweight("bold")
S.panel_label(fig, ax, "a", dx=-0.058, dy=0.022)

B_ALL16 = [
    (SELF, "RAPID", S.C_SELF, "o", True),
    ("Raw_Y", "Raw", S.C_RAW, "o", True),
    ("SAVER-official-estimate", "SAVER", S.method_color("SAVER"), "o", True),
    ("SAVER-official-sample", "SAVER (MI)", S.method_color("SAVER-MI"), "o", False),
    ("scImpute", "scImpute", S.method_color("scImpute"), "o", True),
    ("DCA", "DCA", S.method_color("DCA"), "o", True),
    ("MAGIC", "MAGIC", S.method_color("MAGIC"), "o", True),
    ("ALRA", "ALRA", S.method_color("ALRA"), "o", True),
    ("scVI-R0", "scVI", S.method_color("scVI"), "o", True),
    ("scFoundation", "scFoundation", S.method_color("scFoundation"), "o", True),
    ("scPRINT-native", "scPRINT", S.method_color("scPRINT"), "o", True),
    ("AutoClass", "AutoClass", S.method_color("AutoClass"), "o", True),
    ("RECODE", "RECODE", S.method_color("RECODE"), "o", True),
    ("Sanity", "Sanity", S.method_color("Sanity"), "o", True),
    ("DeepImpute", "DeepImpute", S.method_color("DeepImpute"), "o", True),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI"), "o", False),
]
A2_POS = {
    "ALRA": (0.810, 1.185, "right"),
    "Raw": (0.875, 1.080, "right"),
    "scImpute": (0.835, 0.985, "right"),
    "RAPID": (0.960, 0.925, "left"),
    "MAGIC": (0.760, 0.895, "right"),
    "scFoundation": (0.665, 0.785, "right"),
    "DCA": (0.945, 0.810, "left"),
    "SAVER (MI)": (0.945, 0.700, "left"),
    "AutoClass": (0.695, 0.650, "right"),
    "scVI": (0.790, 0.565, "right"),
    "SAVER": (0.945, 0.585, "left"),
    "RECODE": (0.680, 0.460, "right"),
    "DeepImpute": (0.555, 0.355, "right"),
    "Sanity": (0.725, 0.270, "left"),
    "Sanity (MI)": (0.595, 0.140, "left"),
    "scPRINT": (0.340, 0.065, "left"),
}
ax = ax_mm(59.0, 10.0, 44.5, 33.0)
S.ref_line(ax, y=1.0)
shr10 = shr[np.isclose(shr.p, 0.10)]
a_16wf_p010 = {}
for m_k, lbl_b, col_b, mk_b, fill_b in B_ALL16:
    sub_b = shr10[shr10.method == m_k]
    if len(sub_b) == 0:
        continue
    xm, xse = float(sub_b.log2fc_pearson_r.mean()), float(sub_b.log2fc_pearson_r.sem())
    ym, yse = float(sub_b.log2fc_retention_slope.mean()), float(sub_b.log2fc_retention_slope.sem())
    a_16wf_p010[lbl_b] = {"pearson_r_mean": round(xm, 4), "slope_mean": round(ym, 4)}
    S.crosshair(ax, xm, ym, xse, yse, col_b, s=20 if m_k == SELF else 10, marker=mk_b, filled=fill_b, z=4 if m_k == SELF else 3)
    tx, ty, tha = A2_POS[lbl_b]
    ax.plot([xm, tx - (0.012 if tha == "left" else -0.012)], [ym, ty], color="#9AA3AD", lw=0.30, zorder=2)
    ax.text(tx, ty, lbl_b, fontsize=S.FS_TICK, ha=tha, va="center", color=S.C_LABEL,
            fontweight="bold" if m_k == SELF else "normal", zorder=5)
ax.set_xlim(0.18, 1.18)
ax.set_ylim(-0.02, 1.27)
ax.tick_params(labelsize=S.FS_TICK)
ax.set_xlabel("log$_2$FC Pearson r (10% reads)", fontsize=S.FS_AXIS)
ax.set_ylabel("Read-split log$_2$FC slope", fontsize=S.FS_AXIS)

# ---------- b: Leave-one-library-out profile transfer recall (filtered truth) ----------
ARMS = [
    ("Raw_Y", "Raw counts", S.C_RAW),
    ("RAPID-Dict (Count-Only)", "RAPID (count-only)", S.C_DICT),
    ("RAPID-Self (Molecule-Info)", "RAPID", S.C_SELF),
]
pts = tr.pivot_table(index=["target_library", "p"], columns="method", values="rec_fdr05_Ts")
libs_a = [
    "pbmc_1k_v3",
    "pbmc_10k_protein_v3",
    "pbmc8k",
    "pbmc60k_hashing_gemx",
    "mouse_neurons_10k_nextgem",
    "mouse_neurons_10k_gemx",
]
for r_, p in enumerate((0.25, 0.10)):
    ax = ax_mm(117.0, 10.0 + r_ * 19.0, 60.0, 14.0)
    for i, lib in enumerate(libs_a):
        for j, (m, lab, c_) in enumerate(ARMS):
            ax.bar(
                i + (j - 1) * 0.26,
                pts.loc[(lib, p), m],
                width=0.23,
                color=S._mix(c_, "white", 0.10),
                edgecolor=S.stroke_color(c_, 0.42),
                lw=0.45,
                label=lab if (i == 0 and r_ == 0) else None,
                zorder=2,
            )
    ax.axvline(3.5, color=S.C_GRID, lw=0.6, zorder=0)
    ax.set_xlim(-0.6, len(libs_a) - 0.4)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(axis="y", labelsize=S.FS_TICK)
    ax.set_xticks(range(len(libs_a)))
    ax.set_title(
        f"{int(round(p * 100))}% reads",
        loc="center",
        fontsize=S.FS_AXIS,
        color=S.C_LABEL,
        fontweight="normal",
        pad=2.2,
    )
    if r_ == 1:
        ax.set_xticklabels(
            ["PBMC\n1k", "PBMC\n10k", "PBMC\n8k", "PBMC\n60k", "Neuron\nNextG", "Neuron\nGEM-X"],
            fontsize=S.FS_TICK,
        )
    else:
        ax.set_xticklabels([])
        lg_a = ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.00, 1.24),
            ncol=3,
            fontsize=S.FS_LEGEND,
            handlelength=0.80,
            handletextpad=0.20,
            columnspacing=0.38,
            borderaxespad=0,
        )
        for t_ in lg_a.get_texts():
            t_.set_color(S.C_LABEL)
            t_.set_fontweight("bold" if S.is_rapid(t_.get_text()) else "normal")
        S.panel_label(fig, ax, "b", dx=-0.065, dy=0.032)
    if r_ == 0:
        ax.set_ylabel("Recall at 5% FDR\n(filtered truth)", y=-0.18, fontsize=S.FS_AXIS)

# Preserve JSON ledger computations from cross-platform cluster/non-binomial audits
pv_gain = bench.pivot_table(index=["pair_name", "regime", "cluster"], columns="method", values="rec_fdr05_Tq")
tests = {
    f"c_gain_{reg}": float(wilcoxon(pv_gain.xs(reg, level="regime")["RAPID-Dict"], pv_gain.xs(reg, level="regime")["Raw_RunB"]).pvalue)
    for reg in REGIMES
}
nb_nums = {}
for pr in PAIRS[1:]:
    q = nbt[nbt.pair_name == pr].copy()
    q["lm"] = np.log10(q.mean_runA)
    q["lr"] = np.log2(q.mean_runB / q.expected_mean_cellmatched_binom)
    q = q.replace([np.inf, -np.inf], np.nan).dropna(subset=["lm", "lr"])
    sig = q.log1p_cp10k_vs_cellbinom_test_q_bh < 0.05
    top = q[sig].assign(a_=q.lr.abs()).nlargest(8, "a_")
    nb_nums[pr] = {
        "frac_sig_test_q05": float(sig.mean()),
        "median_log2": float(q.lr.median()),
        "frac_abs_log2_gt_0.5": float((q.lr.abs() > 0.5).mean()),
        "labelled": top.gene_symbol.tolist(),
    }
_F_CANDS = [
    "RAPID-Dict", "Raw_RunB", "Raw + Wilcoxon", "Raw + Hurdle-CDR",
    "scImpute", "DCA", "scVI", "MAGIC", "ALRA", "SAVER",
    "scFoundation", "scPRINT", "RECODE", "AutoClass", "Sanity", "Sanity-MI", "DeepImpute",
]
_bench_avail = set(bench.method.unique())
F_M_KEYS = [m for m in _F_CANDS if m in _bench_avail]
f_nums = {}
for rg in ("Shallow_RunB_p0.25", "Shallow_RunB_p0.10"):
    mt = bench[bench.regime == rg].pivot_table(index="method", columns=["pair_name", "cluster"], values="rec_fdr05_Tq")
    mt = mt.reindex(index=F_M_KEYS)[[(p, c) for p in PAIRS for c in range(6)]]
    win = {m: int((mt.loc["RAPID-Dict"] > mt.loc[m]).sum()) for m in F_M_KEYS if m != "RAPID-Dict"}
    f_nums[rg] = {"mean_recall": {m: float(mt.loc[m].mean()) for m in F_M_KEYS}, "rapid_higher_of_18": win}

# ==============================================================================
# Row 2 (c): Empirical FDR vs 5%-FDR recall across 3 matched-run depth tiers
# ==============================================================================
nums = {"bench": {}}
keep = bench[~bench.method.str.startswith("Truth") & (bench.method != "RAPID-Dict q+Raw FC")]
g = keep.groupby(["regime", "pair_name", "method"])[["rec_fdr05_Tq", "fdr_Tq"]].mean().reset_index()
_xmax_c = max(45.0, float(g.groupby(["regime", "method"]).fdr_Tq.mean().max() * 100) * 1.12)
for i, rg in enumerate(REGIMES):
    ax = ax_mm(13.5 + i * 56.5, 59.5, 47.0, 28.5)
    sub = g[g.regime == rg]
    mean = sub.groupby("method")[["rec_fdr05_Tq", "fdr_Tq"]].mean()
    sem = sub.groupby("method")[["rec_fdr05_Tq", "fdr_Tq"]].sem()
    S.fdr_zone(ax)
    for m, row in mean.iterrows():
        is_rap_c = m == "RAPID-Dict"
        is_raw_c = m == "Raw_RunB"
        is_core = is_rap_c or is_raw_c
        mm = "RAPID" if is_rap_c else S.DISPLAY.get(m, m)
        filled = mm != "Sanity (MI)"
        col_e_m = S.C_DICT if is_rap_c else (S.C_RAW if is_raw_c else S.method_color(m))
        mk_c = "D" if is_rap_c else "o"
        S.crosshair(
            ax,
            row.fdr_Tq * 100,
            row.rec_fdr05_Tq,
            sem.loc[m, "fdr_Tq"] * 100,
            sem.loc[m, "rec_fdr05_Tq"],
            col_e_m,
            s=24 if is_core else 12,
            marker=mk_c,
            filled=filled,
            z=4.6 if is_rap_c else (4.2 if is_raw_c else 3),
        )
        if is_core:
            off_xy = (4, 4) if is_rap_c else ((5, -10) if i == 0 else ((5, -8) if i == 1 else (5, 4)))
            ax.annotate(
                "RAPID (count-only)" if is_rap_c else "Matched-run raw",
                (row.fdr_Tq * 100, row.rec_fdr05_Tq),
                xytext=off_xy,
                textcoords="offset points",
                fontsize=S.FS_TICK,
                color=S.C_LABEL,
                fontweight="bold" if is_rap_c else "normal",
            )
    S.ref_line(ax, x=5, color=S.C_ALERT)
    ax.set_xlim(0, _xmax_c)
    ax.set_ylim(0, 0.94)
    ax.tick_params(labelsize=S.FS_TICK)
    ax.set_xlabel("Realized FDR at q < 0.05 (%)", fontsize=S.FS_AXIS)
    ax.set_title(REG_LAB[rg], loc="center", fontsize=S.FS_AXIS, color=S.C_LABEL, fontweight="normal", pad=2.5)
    if i == 0:
        ax.set_ylabel("Recall at 5% empirical FDR", fontsize=S.FS_AXIS)
        S.panel_label(fig, ax, "c", dx=-0.058, dy=0.025)
    else:
        ax.set_yticklabels([])
    ext = [m for m in mean.index if m not in ("RAPID-Dict", "Raw_RunB")]
    per_pair = sub.pivot(index="pair_name", columns="method", values="rec_fdr05_Tq")
    per_pair_fdr = sub.pivot(index="pair_name", columns="method", values="fdr_Tq")
    nums["bench"][rg] = {
        "rapid_by_pair": {k: float(v) for k, v in per_pair["RAPID-Dict"].items()},
        "raw_by_pair": {k: float(v) for k, v in per_pair["Raw_RunB"].items()},
        "rapid_fdr_by_pair": {k: float(v) for k, v in per_pair_fdr["RAPID-Dict"].items()},
        "raw_fdr_by_pair": {k: float(v) for k, v in per_pair_fdr["Raw_RunB"].items()},
        "rapid_rank1_pairs": int((per_pair.idxmax(axis=1) == "RAPID-Dict").sum()),
        "ext_fdr_range": [float(mean.loc[ext, "fdr_Tq"].min()), float(mean.loc[ext, "fdr_Tq"].max())],
        "ext_best": [mean.loc[ext, "rec_fdr05_Tq"].idxmax(), float(mean.loc[ext, "rec_fdr05_Tq"].max())],
    }

# ==============================================================================
# Row 3 (d): Matched-donor PBMC2 Bulk RNA-seq concordance vs unexpressed-gene FPR
#            + clean 2-column shared baseline legend on the right
# ==============================================================================
SHORT_P10 = {
    "Held-Out Deep 10x B (Upper Bound)": "Deep 10x ref.",
    "Raw Shallow A": "Low-depth raw",
    "RAPID": "RAPID",
    "RAPID-Dict": "RAPID (count-only)",
    "SAVER": "SAVER",
    "SAVER-MI": "SAVER (MI)",
    "Sanity": "Sanity",
    "Sanity-MI": "Sanity (MI)",
    "scImpute": "scImpute",
    "scVI": "scVI",
    "MAGIC": "MAGIC",
    "DCA": "DCA",
    "ALRA": "ALRA",
    "RECODE": "RECODE",
    "AutoClass": "AutoClass",
    "DeepImpute": "DeepImpute",
    "scFoundation": "scFoundation",
    "scPRINT": "scPRINT",
}
ax_d = ax_mm(13.5, 106.5, 92.0, 41.5)
pb_ortho = ortho[
    (ortho["eval_type"] == "Pseudobulk_Concordance")
    & (~ortho["method"].isin(["MCV-SVD", "Noise2Self-AE"]))
].copy()
ub_row = pb_ortho[pb_ortho["method"].str.contains("Upper Bound")].iloc[0]
x_ub = float(ub_row["silent_gene_hallucination_rate"]) * 100.0
y_ub = float(ub_row["pcc_vs_bulk_tpm"])
ax_d.axhline(y_ub, color=S.C_REF, ls=(0, (3, 2)), lw=0.55, zorder=1.2)
ax_d.axvline(x_ub, color=S.C_REF, ls=(0, (3, 2)), lw=0.55, zorder=1.2)

# Clean non-crowded callouts (no 10-line spiderweb in top-left; baselines identified in right legend)
D_CALLOUTS = {
    "RAPID-Dict": (3.8, 0.825, "left"),
    "Held-Out Deep 10x B (Upper Bound)": (5.8, 0.774, "left"),
    "RAPID": (4.5, 0.654, "left"),
    "Raw Shallow A": (4.0, 0.602, "left"),
    "DeepImpute": (3.8, 0.458, "left"),
    "Sanity": (19.8, 0.810, "left"),
    "DCA": (13.0, 0.632, "center"),
    "ALRA": (17.2, 0.390, "left"),
    "AutoClass": (29.5, 0.785, "center"),
    "SAVER": (36.5, 0.778, "center"),
    "RECODE": (42.8, 0.768, "center"),
    "scPRINT": (46.5, 0.435, "center"),
}
for _, r_ in pb_ortho.iterrows():
    m = r_["method"]
    xv = float(r_["silent_gene_hallucination_rate"]) * 100.0
    yv = float(r_["pcc_vs_bulk_tpm"])
    is_ub = "Upper Bound" in m
    if is_ub:
        ax_d.scatter([xv], [yv], s=26, marker="o", color=S.C_TRUTH, edgecolor="white", lw=0.45, zorder=5)
    elif m == "RAPID-Dict":
        ax_d.scatter([xv], [yv], s=26, marker="D", color=S.C_DICT, edgecolor=S.stroke_color(S.C_DICT, 0.45), lw=0.50, zorder=5.2)
    else:
        filled = m not in ("Sanity-MI", "SAVER-MI")
        col_e = S.C_RAW if m == "Raw Shallow A" else S.method_color(m)
        ax_d.scatter(
            [xv],
            [yv],
            s=26 if m == "RAPID" else 14,
            marker="o",
            color=col_e if filled else "white",
            edgecolor=(S.stroke_color(col_e, 0.45) if m == "RAPID" else "white") if filled else col_e,
            lw=0.50 if m == "RAPID" else (0.38 if filled else 0.75),
            zorder=5.1 if m == "RAPID" else 3,
        )
    if m in D_CALLOUTS:
        tx, ty, ha_d = D_CALLOUTS[m]
        ax_d.annotate(
            SHORT_P10.get(m, m),
            xy=(xv, yv),
            xytext=(tx, ty),
            fontsize=S.FS_TICK,
            fontweight="bold" if S.is_rapid(m) else "normal",
            color=S.C_LABEL,
            va="center",
            ha=ha_d,
            arrowprops=dict(arrowstyle="-", color="#9AA3AD", lw=0.32, shrinkA=0.5, shrinkB=2.0),
            zorder=5.5,
        )
ax_d.set_xlim(-2.0, 54.0)
ax_d.set_ylim(0.34, 0.86)
ax_d.tick_params(labelsize=S.FS_TICK)
ax_d.set_xlabel("FPR on bulk-unexpressed genes (%)", fontsize=S.FS_AXIS)
ax_d.set_ylabel("Pseudobulk Pearson r vs bulk", fontsize=S.FS_AXIS)
S.panel_label(fig, ax_d, "d", dx=-0.058, dy=0.022)

# Clean shared method legend for panels c & d positioned neatly at right of Row 3
LEG_CD_ITEMS = [
    ("RAPID (count-only)", S.C_DICT, "D", True, True),
    ("RAPID", S.C_SELF, "o", True, True),
    ("Deep 10x ref.", S.C_TRUTH, "o", True, False),
    ("Low-depth raw", S.C_RAW, "o", True, False),
    ("Raw + Wilcoxon", S.method_color("Raw + Wilcoxon"), "o", True, False),
    ("Raw + MAST hurdle", S.method_color("Raw + Hurdle-CDR"), "o", True, False),
    ("SAVER", S.method_color("SAVER"), "o", True, False),
    ("SAVER (MI)", S.method_color("SAVER-MI"), "o", False, False),
    ("scVI", S.method_color("scVI"), "o", True, False),
    ("scVI (MI)", S.method_color("scVI-MI"), "o", True, False),
    ("Sanity", S.method_color("Sanity"), "o", True, False),
    ("Sanity (MI)", S.method_color("Sanity-MI"), "o", False, False),
    ("scImpute", S.method_color("scImpute"), "o", True, False),
    ("MAGIC", S.method_color("MAGIC"), "o", True, False),
    ("ALRA", S.method_color("ALRA"), "o", True, False),
    ("RECODE", S.method_color("RECODE"), "o", True, False),
    ("DCA", S.method_color("DCA"), "o", True, False),
    ("AutoClass", S.method_color("AutoClass"), "o", True, False),
    ("DeepImpute", S.method_color("DeepImpute"), "o", True, False),
    ("scFoundation", S.method_color("scFoundation"), "o", True, False),
    ("scPRINT", S.method_color("scPRINT"), "o", True, False),
]
leg_cd_handles = [
    plt.Line2D(
        [],
        [],
        marker=mk_,
        ls="",
        ms=3.8 if is_b else 3.4,
        label=lbl_,
        markerfacecolor=col_ if fl_ else "white",
        markeredgecolor=S.stroke_color(col_, 0.45) if (is_b and fl_) else col_,
        markeredgewidth=0.45 if (is_b and fl_) else (0 if fl_ else 0.75),
    )
    for lbl_, col_, mk_, fl_, is_b in LEG_CD_ITEMS
]
lg_cd = fig.legend(
    handles=leg_cd_handles,
    loc="upper left",
    bbox_to_anchor=(112.5 / 180.0, 1.0 - 107.0 / H),
    ncol=2,
    fontsize=S.FS_LEGEND,
    frameon=False,
    handletextpad=0.22,
    columnspacing=0.90,
    labelspacing=0.30,
)
for t_ in lg_cd.get_texts():
    t_.set_color(S.C_LABEL)
    if S.is_rapid(t_.get_text()):
        t_.set_fontweight("bold")

S.save(fig, os.path.join(D.OUT, "EDFig5"))
ss2_ortho = ortho[
    (ortho["eval_type"] == "CrossChemistry_DE_vs_SmartSeq2")
    & (~ortho["method"].str.contains("Upper Bound"))
]
ss2_auprc = ss2_ortho.groupby("method")["auprc"].mean().round(4).to_dict()
ss2_rec = ss2_ortho.groupby("method")["recall_at_fdr05"].mean().round(4).to_dict()
pb_silent_fpr = pb_ortho.set_index("method")["silent_gene_hallucination_rate"].round(5).to_dict()
pb_bulk_pcc = pb_ortho.set_index("method")["pcc_vs_bulk_tpm"].round(4).to_dict()
D.record("edfig5", {
    "panels": ["a", "b", "c", "d"],
    "a_log2fc_wilcoxon_p": b_tests,
    "a_readsplit_lfc_summary": a_lfc_summary,
    "a_readsplit_lfc_16workflows_p010": a_16wf_p010,
    "paired_wilcoxon_p": tests,
    "e_bench": nums.get("bench"),
    "f_cluster_heatmap": f_nums,
    "d_nonbinomial": nb_nums,
    "pbmc2_bulk_pcc": pb_bulk_pcc,
    "pbmc2_silent_gene_null_fpr": pb_silent_fpr,
    "pbmc2_smartseq2_auprc": ss2_auprc,
    "pbmc2_smartseq2_rec_fdr05": ss2_rec,
})
print("done EDFig5")
