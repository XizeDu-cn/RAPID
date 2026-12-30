"""Fig. 3 (4 × 2 symmetric 8-panel biological DE & orthogonal validation showcase a–h):
a, Non-overlapping read-split 5%-FDR recall vs realized FDR at nominal q < 0.05 across n = 8 datasets (10% reads).
b, Relative recall gain of RAPID over raw counts stratified by r_g tertile, TF and LR genes (left) and read-split 5%-FDR recall across 50%, 25% and 10% subsampled reads (right).
c, Surface-protein-gated human CD19+ B vs CD56+ NK differential expression volcanos (10% reads): Low-depth raw, RAPID and MAGIC.
d, Canonical human immune lineage marker 6x12 DotPlots comparing Full depth, Raw (10% reads), RAPID and MAGIC.
e, Count-only RAPID Illumina–Ultima cross-sequencer 5%-FDR recall across 3 paired PBMC libraries.
f, Multi-round physical resequencing 5%-FDR recall against standalone deep run B across 4 human & Drosophila cohorts (n = 12 libraries).
g, Matched-donor human PBMC2 Smart-seq2 orthogonal differential expression validation.
h, Drosophila hPINK1 vs WT Parkinsonism brains differential expression validation.
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.legend_handler import HandlerTuple
from scipy.stats import wilcoxon
import rapid_style as S
import rapid_data as D

S.setup()
ORACLE = {"Truth_X0", "scVI-全深"}

abl = D.load("A_*/stageB_read_operator_ablation.csv")
abl["arm"] = abl.ablation_arm.str.split(" ").str[0].str.split("_").str[0]
disj = D.load("A_*/stageC_disjoint_reads_truth_8lib.csv")
curve = D.load("A_*/stageC_multi_fdr_curve_8lib.csv")
e1_fair = D.load_p8("e1_e2_fairde/p8_e1_fair_de_8lib.csv")
w_mi_exact = D.load_p14("p14_wilcoxon_mi_exact_8lib.csv")
_w_new = w_mi_exact[w_mi_exact["method"] == "RAPID (MI-10 Wilcoxon) [New_Exact_DeLong_BM]"].copy()
_w_new["method"] = "RAPID (MI-10 Wilcoxon)"
_w_new["disjoint_rec_fdr05_Tq"] = _w_new["disjoint_truth_rec_fdr05_Tq"]
_w_new["disjoint_emp_fdr_Tq"] = _w_new["disjoint_truth_fdr_q05"]
e1_fair = pd.concat([
    e1_fair[e1_fair["method"] != "RAPID (MI-10 Wilcoxon)"],
    _w_new[["library", "p", "method", "disjoint_rec_fdr05_Tq", "disjoint_emp_fdr_Tq"]],
], ignore_index=True)
e2a = D.load_p8("e1_e2_fairde/p8_e2a_crosstest_truth_matrix.csv")
_e2a_wilc = _w_new[["library", "p", "disjoint_e2a_wilc_rec_fdr05"]].rename(columns={"disjoint_e2a_wilc_rec_fdr05": "rec_fdr05_Tq"}).copy()
_e2a_wilc["method"] = "RAPID (MI-10 Wilcoxon)"
_e2a_wilc["truth_definition"] = "ReadDisjoint_Wilcoxon"
e2a = pd.concat([
    e2a[e2a["method"] != "RAPID (MI-10 Wilcoxon)"],
    _e2a_wilc,
], ignore_index=True)
e2b = D.load_p8("e1_e2_fairde/p8_e2b_denovo_shallow_pipeline.csv")

audit = D.load("B_*/wave3_simmons_paired/simmons_real_vs_binomial_audit.csv")
bench = D.load("B_*/wave3_simmons_paired/simmons_independent_run_de_benchmark.csv")
tr = D.load("B_*/wave0_directions/dir3b_dict_transfer.csv")
cite = D.load("B_*/wave0_directions/step0_citeseq_cell_strata.csv")

t2_de = D.load_p10("tables/p10_track2_de_cohort_means.csv")
t2_all = D.load_p10("tables/p10_track2_de_all_samples.csv")
ortho = D.load_p10("tables/p10_pbmc2_orthogonal_validation.csv")
fly_cc = D.load_p10("tables/p10_fly_5d_case_control_de.csv")

pbmc10k_genes = D.load("E_*/pbmc10k_all21methods_per_gene_de_p01.csv.gz")
dp = D.load("E_*/P6_figs/dotplot.csv")
st_8lib = D.load("B_*/wave0_8lib/ALL_8lib_DE_stratified.csv")

PAIRS = ["3p_PBMC_Ill_vs_Ult", "5p_PBMC_IllPE_vs_IllSE", "5p_PBMC_IllPE_vs_Ult"]

H = 195.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))

X_LET_L = 2.6
X_LET_R = 92.5


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


def put_letter(x_mm, y_base_mm, letter):
    fig.text(x_mm / 180.0, 1.0 - y_base_mm / H, letter,
             fontsize=S.FS_PANEL, fontweight="bold", color=S.C_LABEL, va="bottom", ha="left")


def short(m):
    return {
        "Raw_Y": "Raw",
        "RAPID-Self": "RAPID",
        "RAPID (MI-10 Welch)": "RAPID (Welch)",
        "RAPID (MI-10 Wilcoxon)": "RAPID (Wilcoxon)",
        "Raw + Scanpy Wilcoxon": "Raw Wilcoxon",
        "Raw + Hurdle-CDR (MAST-type)": "MAST",
        "Raw + r_g offset": "Raw + $r_g$ offset",
        "Raw + Welch t": "Raw Welch",
        "SAVER-MI (M=10)": "SAVER (MI)",
        "SAVER (Point-Mean Welch)": "SAVER",
        "scVI-Native-DE": "scVI native",
        "scVI-R0 (MI-10)": "scVI (MI)",
        "scVI (Point-Mean Welch)": "scVI",
        "Sanity-MI (M=10)": "Sanity (MI)",
        "Sanity-Posterior-Z": "Sanity z",
        "Sanity (Point-Mean Welch)": "Sanity",
    }.get(m, m)


nums = {"panels": ["a", "b", "c", "d", "e", "f", "g", "h"]}

# Retain all JSON ledger entries from full benchmark tables (including Rubin MI stats moved to EDFig. 4c)
disjA = disj[disj.p == 0.10]
tab = disjA.groupby(["library", "method"]).disjoint_truth_rec_fdr05_Tq.mean().unstack()
f10_piv = e1_fair[e1_fair.p == 0.10].pivot_table(index="library", columns="method", values="disjoint_rec_fdr05_Tq")
for extra_m, alias_m in [
    ("Raw + Scanpy Wilcoxon", "Raw + Wilcoxon"),
    ("Raw + Hurdle-CDR (MAST-type)", "Raw + Hurdle-CDR"),
    ("SAVER-MI (M=10)", "SAVER-MI"),
    ("scVI-Native-DE", "scVI-Native-DE"),
]:
    if extra_m in f10_piv.columns:
        tab[alias_m] = f10_piv[extra_m]
cand_a = ["RAPID-Self", "Raw + Wilcoxon", "Raw + Hurdle-CDR", "Raw_Y", "SAVER-MI", "scVI-Native-DE"] + [
    m for m in S.PUBLISHED if m in tab.columns and m not in ("SAVER-MI", "scVI-Native-DE")
]
seen_a = [m for i, m in enumerate(cand_a) if m in tab.columns and m not in cand_a[:i]]
seen_a = sorted(seen_a, key=lambda m: -float(tab[m].mean()))
A_LAB = {"RAPID-Self": "RAPID", "Raw_Y": "Raw Welch", "Raw + Wilcoxon": "Raw Wilc.", "Raw + Hurdle-CDR": "Raw Hurdle", "scVI-Native-DE": "scVI-Native"}
best_a = {
    str(p): f"{int((disj[disj.p == p].groupby(['library', 'method']).disjoint_truth_rec_fdr05_Tq.mean().unstack()[[m for m in disj.method.unique() if m not in ORACLE]].idxmax(axis=1) == 'RAPID-Self').sum())}/8"
    for p in (0.25, 0.10)
}
nums["per_library_disjoint"] = {
    "p": 0.1,
    "mean_by_method": {A_LAB.get(m, m): float(tab[m].mean()) for m in seen_a},
    "n_libs_by_method": {A_LAB.get(m, m): int(tab[m].notna().sum()) for m in seen_a},
    "values": tab[seen_a].round(4).to_dict(),
    "rapid_best_libs": best_a,
}

g_tests_a = {}
for p in (0.50, 0.25, 0.10):
    pvg = abl[abl.p == p].pivot_table(index="library", columns="arm", values="de_nominal_fdr_Tq")
    for o in ("Raw", "B5a"):
        dd = (pvg.B0 - 0.05).abs() - (pvg[o] - 0.05).abs()
        g_tests_a[f"{p}|{o}"] = {"p": float(wilcoxon(dd).pvalue), "b0_closer": int((dd < 0).sum())}
nums["rubin_mi_fdr_calibration"] = {
    "means_pct": {f"{p}_{a}": float(v * 100) for (p, a), v in abl.groupby(["p", "arm"]).de_nominal_fdr_Tq.mean().items()},
    "tests": g_tests_a,
}

F_LEV = [("rec_fdr01_Tq", 1), ("rec_fdr02_Tq", 2), ("rec_fdr05_Tq", 5), ("rec_fdr10_Tq", 10), ("rec_fdr20_Tq", 20)]
cv = curve.groupby(["p", "method", "library"])[[c for c, _ in F_LEV]].mean().groupby(["p", "method"]).mean()
pub_a = [m for m in S.PUBLISHED if not m.endswith("-MI") and m in cv.index.get_level_values("method").unique()]
best_pub = max(pub_a, key=lambda m: cv.loc[(0.10, m), "rec_fdr05_Tq"])
nums["multi_fdr"] = {
    "best_published": best_pub,
    "values": {
        f"{p_rec}|{m}": [float(x) for x in cv.loc[(p_rec, m), [c for c, _ in F_LEV]].to_numpy()]
        for p_rec in (0.50, 0.25, 0.10) for m in pub_a + ["Raw_Y", "RAPID-Self"] if (p_rec, m) in cv.index
    },
}

st_10 = st_8lib[(st_8lib["p"] == 0.10) & (st_8lib["stratum"].isin(["r_g_Low", "TF", "LR"]))]
piv_st = st_10.groupby(["library", "stratum", "method"])["rec_fdr05_Tq"].mean().groupby(["stratum", "method"]).mean().unstack("stratum")
nums["stratified_tf_lr_p010"] = {
    ml: {"r_g_Low": round(float(piv_st.loc[mk, "r_g_Low"]), 4), "TF": round(float(piv_st.loc[mk, "TF"]), 4), "LR": round(float(piv_st.loc[mk, "LR"]), 4)}
    for mk, ml in [("RAPID-Self", "RAPID"), ("Raw_Y", "Low-depth raw"), ("MAGIC", "MAGIC"), ("ALRA", "ALRA"),
                   ("DCA", "DCA"), ("SAVER", "SAVER"), ("scVI", "scVI"), ("scPRINT", "scPRINT")]
}

sub_c5 = pbmc10k_genes[pbmc10k_genes["comparison"] == "G8_type_c5"].copy()
tr_c5 = sub_c5[sub_c5["method"] == "Disjoint_Xcomp_Welch"][["gene", "called", "lfc"]].rename(columns={"called": "is_true", "lfc": "lfc_true"})
sub_c5 = sub_c5.merge(tr_c5, on="gene")
raw_c5_set = set(sub_c5[(sub_c5["method"] == "Raw + Welch t") & sub_c5["called"]]["gene"])
scat_nums = {}
for m_k, title_lbl in [("Raw + Welch t", "Low-depth raw"), ("RAPID (MI-10 Welch)", "RAPID"), ("SAVER", "SAVER"),
                       ("MAGIC", "MAGIC"), ("DCA", "DCA"), ("scFoundation", "scFoundation")]:
    d = sub_c5[sub_c5["method"] == m_k].copy()
    called = d["called"].to_numpy(dtype=bool)
    is_tr = d["is_true"].to_numpy(dtype=bool)
    in_raw = d["gene"].isin(raw_c5_set).to_numpy(dtype=bool)
    slope = float(np.polyfit(d["lfc_true"], d["lfc"], 1)[0])
    fp_err = called & (~is_tr)
    fdr_v = float(fp_err.sum() / max(called.sum(), 1) * 100)
    scat_nums[title_lbl] = {
        "slope": round(slope, 3), "tp": int((called & is_tr).sum()),
        "rescued_over_raw": int((called & is_tr & (~in_raw)).sum()), "fp": int(fp_err.sum()), "fdr_pct": round(fdr_v, 2),
    }
nums["pbmc10k_c5_gene_scatter"] = scat_nums


# ==============================================================================
# Row 1 (a, b): Read-split DE across statistical engines (a) + Stratified r_g/TF/LR recall gain & depth recall (b)
# ==============================================================================
B_SHOW = [
    "RAPID (MI-10 Welch)", "RAPID (MI-10 Wilcoxon)",
    "scVI-R0 (MI-10)", "SAVER-MI (M=10)", "Sanity-MI (M=10)",
    "Raw + r_g offset", "Raw + Scanpy Wilcoxon",
    "Raw + Hurdle-CDR (MAST-type)", "Raw + Welch t",
    "SAVER (Point-Mean Welch)", "scVI-Native-DE", "scVI (Point-Mean Welch)",
    "Sanity-Posterior-Z", "Sanity (Point-Mean Welch)", "scFoundation", "scPRINT",
    "MAGIC", "DCA", "ALRA", "RECODE", "scImpute",
]
for p_rec in (0.25, 0.10):
    sub_b = e1_fair[(e1_fair.p == p_rec) & (e1_fair.method.isin(B_SHOW))]
    rec_r = sub_b.groupby("method").disjoint_rec_fdr05_Tq.mean()
    fdr_r = sub_b.groupby("method").disjoint_emp_fdr_Tq.mean() * 100
    nums[f"fair_de_p{p_rec}"] = {
        m: {"disjoint_rec": float(rec_r[m]), "disjoint_emp_fdr_pct": float(fdr_r[m])} for m in rec_r.index
    }
nums["wilcoxon_mi_exact_p14"] = {
    f"p={p_w}": {
        m_w: {
            "disjoint_rec_fdr05": float(rw["disjoint_truth_rec_fdr05_Tq"]),
            "disjoint_emp_fdr_pct": float(rw["disjoint_truth_fdr_q05"] * 100.0),
            "disjoint_wilc_truth_rec_fdr05": float(rw["disjoint_wilc_rec_fdr05_Tq"]),
        }
        for m_w, rw in w_mi_exact[w_mi_exact["p"] == p_w].groupby("method")[
            ["disjoint_truth_rec_fdr05_Tq", "disjoint_truth_fdr_q05", "disjoint_wilc_rec_fdr05_Tq"]
        ].mean().iterrows()
    }
    for p_w in (0.10, 0.25)
}

# ---------- a: Non-overlapping read-split 5%-FDR recall vs realized FDR across engines (n = 8, 10% reads) ----------
ax_a = ax_mm(13.5, 7.5, 73.0, 30.2)
sub_a = e1_fair[(e1_fair.p == 0.10) & (e1_fair.method.isin(B_SHOW))]
rec = sub_a.groupby("method").disjoint_rec_fdr05_Tq.mean()
fdr = sub_a.groupby("method").disjoint_emp_fdr_Tq.mean() * 100
rec_se = sub_a.groupby("method").disjoint_rec_fdr05_Tq.sem()
fdr_se = sub_a.groupby("method").disjoint_emp_fdr_Tq.sem() * 100

A_DIRECT_POS = {
    "RAPID (MI-10 Welch)": (8.0, 0.658, "left", "center"),
    "RAPID (MI-10 Wilcoxon)": (9.2, 0.568, "left", "center"),
    "scVI-R0 (MI-10)": (5.8, 0.498, "left", "center"),
    "Raw + Welch t": (12.8, 0.452, "left", "center"),
    "scImpute": (18.8, 0.392, "left", "center"),
    "SAVER-MI (M=10)": (21.8, 0.326, "left", "center"),
    "Raw + Scanpy Wilcoxon": (5.55, 0.270, "left", "center"),
    "Raw + Hurdle-CDR (MAST-type)": (14.4, 0.175, "left", "center"),
    "Sanity-MI (M=10)": (2.45, 0.172, "center", "bottom"),
    # Prominent exemplars in the right-hand high-FDR point-estimate cluster
    "MAGIC": (41.6, 0.340, "left", "center"),
    "SAVER (Point-Mean Welch)": (34.2, 0.280, "right", "center"),
    "DCA": (42.8, 0.233, "left", "center"),
    "scVI (Point-Mean Welch)": (42.8, 0.147, "left", "center"),
}

for m in rec.index:
    col_ = S.method_color(short(m)) if not m.startswith("Raw + Welch") else S.C_RAW
    is_rap = m.startswith("RAPID")
    filled = m not in ("Sanity-MI (M=10)", "RAPID (MI-10 Wilcoxon)", "scVI-R0 (MI-10)", "SAVER-MI (M=10)")
    S.crosshair(ax_a, fdr[m], rec[m], fdr_se.get(m, 0), rec_se.get(m, 0), col_,
                s=28 if is_rap else 15.0, marker="o", filled=filled, z=5 if is_rap else 3)
    if m in A_DIRECT_POS:
        tx, ty, tha, tva = A_DIRECT_POS[m]
        disp_a = "Sanity\n(MI)" if m == "Sanity-MI (M=10)" else ("Raw\nWilcoxon" if m == "Raw + Scanpy Wilcoxon" else short(m))
        ax_a.annotate(
            disp_a, xy=(fdr[m], rec[m]), xytext=(tx, ty),
            fontsize=S.FS_TICK,
            color=S.C_LABEL,
            fontweight="bold" if is_rap else "normal",
            ha=tha, va=tva, linespacing=0.92,
            arrowprops=dict(arrowstyle="-", color="#9AA6B2", lw=0.35, shrinkA=0.5, shrinkB=2.0),
            zorder=6 if is_rap else 4,
        )

# Compact neutral group label for remaining minor high-FDR point-estimate imputers
ax_a.text(42.2, 0.052, "Other point\nimputers", fontsize=S.FS_TICK, color=S.C_LABEL,
          ha="left", va="center", linespacing=0.92, zorder=4)

S.fdr_zone(ax_a)
S.ref_line(ax_a, x=5, color=S.C_ALERT, lw=0.60)
ax_a.set_xlim(0, 53.5)
ax_a.set_ylim(-0.04, 0.72)
ax_a.set_xticks([0, 5, 10, 20, 30, 40, 50])
ax_a.tick_params(axis="both", labelsize=S.FS_TICK)
ax_a.set_xlabel("Realized FDR at nominal q < 0.05 (%)", fontsize=S.FS_AXIS)
ax_a.set_ylabel("Disjoint-read recall (5% FDR)", fontsize=S.FS_AXIS)
put_letter(X_LET_L, 6.2, "a")

# ---------- b: Stratified recall gain over raw (left) + Read-split 5%-FDR recall across depths (right) ----------
st_sub = st_8lib[st_8lib.method.isin(["Raw_Y", "RAPID-Self"])]
_, pl_ = D.lib_mean(st_sub, ["p", "stratum", "method"], "rec_fdr05_Tq")
pl_ = pl_.unstack("method")
order_b1 = ["r_g_Low", "r_g_Mid", "r_g_High", "TF", "LR"]
lab_b1 = {"r_g_Low": "Low $r_g$", "r_g_Mid": "Mid $r_g$", "r_g_High": "High $r_g$", "TF": "TF", "LR": "LR"}

ax_b1 = ax_mm(103.0, 7.5, 34.5, 30.2)
b1_gain_stats = {}
for j, p in enumerate((0.25, 0.10)):
    col = S.C_SELF if p == 0.10 else S.C_DICT
    for i_, k in enumerate(order_b1):
        sub_ = pl_.loc[(p, k)]
        v = ((sub_["RAPID-Self"] / sub_["Raw_Y"] - 1) * 100).replace([np.inf, -np.inf], np.nan).dropna()
        S.box(ax_b1, i_ + (j - 0.5) * 0.36, v.to_numpy(), col, width=0.30, show_points=False)
        ok = sub_[["RAPID-Self", "Raw_Y"]].dropna()
        pw = float(wilcoxon(ok["RAPID-Self"] - ok["Raw_Y"]).pvalue)
        b1_gain_stats[f"p={p}|{k}"] = {
            "median_gain_pct": round(float(v.median()), 2),
            "iqr_gain_pct": [round(float(np.percentile(v, 25)), 2), round(float(np.percentile(v, 75)), 2)],
            "wilcoxon_p": round(pw, 6),
        }
        if pw < 0.05:
            q1, q3 = np.percentile(v, [25, 75])
            top = min(v.max(), q3 + 1.5 * (q3 - q1))
            ax_b1.text(i_ + (j - 0.5) * 0.36, top + 2.8, S.p_stars(pw), ha="center", va="bottom",
                       fontsize=S.FS_TICK, color=S.C_LABEL)
ax_b1.axhline(0, color=S.C_LABEL, lw=0.50)
ax_b1.set_xlim(-0.62, len(order_b1) - 0.38)
ax_b1.set_ylim(-12, 212)
ax_b1.set_yticks([0, 50, 100, 150, 200])
ax_b1.tick_params(axis="y", labelsize=S.FS_TICK)
ax_b1.set_xticks(np.arange(len(order_b1)))
ax_b1.set_xticklabels([lab_b1[k] for k in order_b1], fontsize=S.FS_TICK, rotation=28, ha="right", rotation_mode="anchor")
ax_b1.set_ylabel("Recall gain over raw (%)", fontsize=S.FS_AXIS)
ax_b1.legend(
    handles=[S.box_handle(S.C_DICT, "25% reads"), S.box_handle(S.C_SELF, "10% reads")],
    loc="lower left", bbox_to_anchor=(-0.04, 1.015), ncol=2,
    handletextpad=0.25, fontsize=S.FS_LEGEND, handlelength=0.85, columnspacing=0.55, frameon=False,
)
put_letter(X_LET_R, 6.2, "b")

_, pld = D.lib_mean(disj, ["p", "method"], "disjoint_truth_rec_fdr05_Tq")
pld = pld.unstack("method")
ax_b2 = ax_mm(149.0, 7.5, 27.5, 30.2)
b2_depth_stats = {}
for i, p in enumerate((0.50, 0.25, 0.10)):
    sub_ = pld.loc[p]
    S.box(ax_b2, i - 0.18, sub_["Raw_Y"].to_numpy(), S.C_RAW, width=0.32, show_points=False)
    S.box(ax_b2, i + 0.18, sub_["RAPID-Self"].to_numpy(), S.C_SELF, width=0.32, show_points=False)
    pw = float(wilcoxon(sub_["RAPID-Self"] - sub_["Raw_Y"]).pvalue)
    b2_depth_stats[f"p={p}"] = {
        "raw_median": round(float(sub_["Raw_Y"].median()), 4),
        "rapid_median": round(float(sub_["RAPID-Self"].median()), 4),
        "wilcoxon_p": round(pw, 6),
    }
    if pw < 0.05:
        S.sig_bracket(
            ax_b2, i - 0.18, i + 0.18,
            max(sub_["RAPID-Self"].max(), sub_["Raw_Y"].max()) + 0.03,
            pw, h=0.018, fontsize=S.FS_TICK,
        )
ax_b2.set_xticks([0, 1, 2])
ax_b2.set_xticklabels(["50", "25", "10"], fontsize=S.FS_TICK)
ax_b2.set_xlim(-0.55, 2.55)
ax_b2.set_ylim(0.18, 1.05)
ax_b2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax_b2.tick_params(axis="y", labelsize=S.FS_TICK)
ax_b2.set_xlabel("Subsampled read fraction (%)", fontsize=S.FS_AXIS)
ax_b2.set_ylabel("Read-split recall (5% FDR)", fontsize=S.FS_AXIS)
ax_b2.legend(
    handles=[S.box_handle(S.C_RAW, "Raw"), S.box_handle(S.C_SELF, "RAPID")],
    loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2,
    handletextpad=0.25, fontsize=S.FS_LEGEND, handlelength=0.85, columnspacing=0.55, frameon=False,
)
nums["stratified_recall_gain_3b"] = {"gain_over_raw": b1_gain_stats, "read_split_across_depths": b2_depth_stats}

TRUTHS_C = [
    ("ReadDisjoint_Wilcoxon", "Disj.\nWilc."), ("ReadDisjoint_Welch", "Disj.\nWelch"),
    ("FullDepth_Wilcoxon", "Full\nWilc."), ("FullDepth_Welch", "Full\nWelch"),
    ("Orthogonal_CITEseq_Protein_Gated_Wilc", "ADT\nWilc."), ("Orthogonal_CITEseq_Protein_Gated", "ADT\nWelch"),
]
METH_C = [
    ("RAPID (MI-10 Welch)", "RAPID Welch"), ("RAPID (MI-10 Wilcoxon)", "RAPID Wilc."),
    ("Raw + Scanpy Wilcoxon", "Raw Wilc."), ("Raw + Welch t", "Raw Welch"),
    ("Raw + Hurdle-CDR (MAST-type)", "Raw Hurdle"), ("SAVER-MI (M=10)", "SAVER (MI)"),
    ("scVI-Native-DE", "scVI native"), ("Sanity-MI (M=10)", "Sanity (MI)"),
    ("scFoundation", "scFoundation"), ("MAGIC", "MAGIC"),
]
a10 = e2a[e2a.p == 0.10]
nums["e2a_6truth_p010"] = {
    f"{ml}|{tl}": float(a10[(a10.method == mk_) & (a10.truth_definition == tk_)].rec_fdr05_Tq.mean())
    for mk_, ml in METH_C for tk_, tl in TRUTHS_C
    if len(a10[(a10.method == mk_) & (a10.truth_definition == tk_)]) > 0
}
b10 = e2b[e2b.p == 0.10]
nums["e2b_denovo_p010"] = {
    pk_: float(b10[b10.pipeline == pk_].disjoint_rec_fdr05_Tq.mean())
    for pk_ in b10.pipeline.unique()
}


# ==============================================================================
# Row 2 (c, d): BIOLOGICAL DE SHOWCASE ROW
#   c: Asymmetric Master–Detail Volcano Showcase (10% reads, CD19+ B vs CD56+ NK)
#   d: Canonical Human Immune Lineage 6x12 Marker DotPlots (Full, 10% raw, RAPID, MAGIC)
# ==============================================================================
sub_bnk = pbmc10k_genes[pbmc10k_genes["comparison"] == "ADT_ADT_CD19_B_vs_ADT_CD56_NK"].copy()
tr_bnk = sub_bnk[sub_bnk["method"] == "Disjoint_Xcomp_Welch"].set_index("gene")
true_de_map = (tr_bnk["q"] < 0.05).to_dict()
n_true_bnk = int(sum(true_de_map.values()))
raw_bnk_called = set(sub_bnk[(sub_bnk["method"] == "Raw + Welch t") & (sub_bnk["q"] < 0.05)]["gene"])

# Editorial harmonized dual-lineage volcano palette (zero RAPID-blue collision)
C_NK_RESC = "#2A8278"     # Deep sage-turquoise: NK markers rescued by RAPID
C_NK_BASE = "#98C9C2"     # Soft sage-turquoise: NK true markers already detected in raw
C_B_RESC = "#7A4D8B"      # Deep plum: B-cell markers rescued by RAPID
C_B_BASE = "#C5B0CD"      # Soft lavender-plum: B-cell true markers already detected in raw
C_FP = "#C44D5E"          # Dusty carmine: false discoveries
C_MISSED = "#9AA6B2"      # Cool slate: missed true markers (q >= 0.05)
C_NULL = "#E5E9EE"        # Subtle light gray: true nulls

RAPID_CALLOUTS_NK = {
    "SH2D1A": (-7.7, 3.30, "right", "center"),
    "B3GAT1": (-7.7, 2.22, "right", "center"),
    "NCAM1": (-7.7, 0.94, "right", "center"),
    "NCR3": (-1.55, 5.30, "center", "bottom"),
    "PRDM1": (-6.9, 0.35, "right", "center"),
}
RAPID_CALLOUTS_B = {
    "BTK": (1.55, 5.30, "center", "bottom"),
    "HLA-DOA": (7.7, 3.05, "left", "center"),
    "CXCR5": (7.7, 2.08, "left", "center"),
    "IGHG2": (8.3, 0.45, "left", "center"),
}

volc_nums = {"comparison": "ADT_ADT_CD19_B_vs_ADT_CD56_NK", "n_genes": int(len(tr_bnk)), "n_true_de": n_true_bnk, "methods": {}}
y_thresh = -np.log10(0.05)
raw_tp_count = len(raw_bnk_called & {g for g, v in true_de_map.items() if v})

VOLC_LAYOUT = [
    ("RAPID (MI-10 Welch)", "RAPID", 13.5, 52.4, 46.5, 34.4, True),
    ("Raw + Welch t", "Low-depth raw", 66.2, 52.4, 23.3, 14.4, False),
    ("MAGIC", "MAGIC", 66.2, 72.4, 23.3, 14.4, False),
]

for idx_v, (m_key, m_title, xv0, yv0, wv, hv, is_hero) in enumerate(VOLC_LAYOUT):
    ax_v = ax_mm(xv0, yv0, wv, hv)

    dv = sub_bnk[sub_bnk["method"] == m_key].copy()
    dv["is_true"] = dv["gene"].map(true_de_map).astype(bool)
    dv["is_called"] = (dv["q"] < 0.05).astype(bool)
    dv["is_resc"] = dv["is_true"] & dv["is_called"] & (~dv["gene"].isin(raw_bnk_called))
    dv["x_plot"] = np.clip(dv["lfc"].to_numpy(dtype=float), -12.8, 12.8)
    dv["y_plot"] = np.minimum(-np.log10(np.maximum(dv["q"].to_numpy(dtype=float), 1e-30)), 30.0)

    m_tn = (~dv["is_true"]) & (~dv["is_called"])
    m_fn = dv["is_true"] & (~dv["is_called"])
    m_tp = dv["is_true"] & dv["is_called"]
    m_fp = (~dv["is_true"]) & dv["is_called"]

    m_tp_nk_base = m_tp & (dv["x_plot"] < 0) & (~dv["is_resc"] if is_hero else True)
    m_tp_b_base = m_tp & (dv["x_plot"] >= 0) & (~dv["is_resc"] if is_hero else True)
    m_tp_nk_resc = m_tp & (dv["x_plot"] < 0) & dv["is_resc"]
    m_tp_b_resc = m_tp & (dv["x_plot"] >= 0) & dv["is_resc"]

    tp_n = int(m_tp.sum())
    fp_n = int(m_fp.sum())
    fn_n = int(m_fn.sum())
    fdr_pct_v = fp_n / max(tp_n + fp_n, 1) * 100.0
    resc_n = int(dv["is_resc"].sum())
    net_gain_n = tp_n - raw_tp_count
    volc_nums["methods"][m_title] = {
        "method_key": m_key,
        "tp": tp_n,
        "fp": fp_n,
        "fn": fn_n,
        "fdr_pct": round(fdr_pct_v, 2),
        "net_tp_gain_over_raw": net_gain_n,
        "rescued_over_raw": resc_n,
    }

    ax_v.set_yscale("symlog", linthresh=3.0, linscale=0.85)
    sz_scale = 1.0 if is_hero else 0.68

    ax_v.scatter(dv.loc[m_tn, "x_plot"], dv.loc[m_tn, "y_plot"], s=2.2 * sz_scale, color=C_NULL, alpha=0.65, lw=0, zorder=1, rasterized=True)
    ax_v.scatter(dv.loc[m_fn, "x_plot"], dv.loc[m_fn, "y_plot"], s=3.1 * sz_scale, color=C_MISSED, alpha=0.70, lw=0, zorder=2, rasterized=True)

    ax_v.scatter(dv.loc[m_tp_nk_base, "x_plot"], dv.loc[m_tp_nk_base, "y_plot"],
                 s=4.2 * sz_scale, color=C_NK_BASE if is_hero else C_NK_RESC, alpha=0.78, lw=0, zorder=3, rasterized=True)
    ax_v.scatter(dv.loc[m_tp_b_base, "x_plot"], dv.loc[m_tp_b_base, "y_plot"],
                 s=4.2 * sz_scale, color=C_B_BASE if is_hero else C_B_RESC, alpha=0.78, lw=0, zorder=3, rasterized=True)

    if is_hero:
        ax_v.scatter(dv.loc[m_tp_nk_resc, "x_plot"], dv.loc[m_tp_nk_resc, "y_plot"],
                     s=9.5, facecolor=C_NK_RESC, edgecolor="white", lw=0.32, alpha=0.96, zorder=4.4, rasterized=True)
        ax_v.scatter(dv.loc[m_tp_b_resc, "x_plot"], dv.loc[m_tp_b_resc, "y_plot"],
                     s=9.5, facecolor=C_B_RESC, edgecolor="white", lw=0.32, alpha=0.96, zorder=4.4, rasterized=True)

    if fp_n > 0:
        ax_v.scatter(dv.loc[m_fp, "x_plot"], dv.loc[m_fp, "y_plot"],
                     s=(5.0 if is_hero else 3.0), color=C_FP, alpha=0.84, lw=0, zorder=4.0, rasterized=True)

    ax_v.axhline(y_thresh, color=S.C_ALERT, ls=(0, (2.6, 1.6)), lw=0.58 if is_hero else 0.48, zorder=4.6)
    ax_v.axvline(0.0, color="#D0D6DC", ls=":", lw=0.45, zorder=0.8)

    dv_idx = dv.set_index("gene")
    txt_pad_kw = dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88)

    if is_hero:
        for call_dict, col_c in ((RAPID_CALLOUTS_NK, C_NK_RESC), (RAPID_CALLOUTS_B, C_B_RESC)):
            for g_c, (tx_c, ty_c, ha_c, va_c) in call_dict.items():
                if g_c in dv_idx.index:
                    gx, gy = float(dv_idx.loc[g_c, "x_plot"]), float(dv_idx.loc[g_c, "y_plot"])
                    ax_v.scatter([gx], [gy], s=15.0, facecolor=col_c, edgecolor=S.C_LABEL, lw=0.45, zorder=6)
                    ax_v.annotate(
                        g_c, xy=(gx, gy), xytext=(tx_c, ty_c),
                        fontsize=S.FS_TICK, fontstyle="italic", fontweight="normal",
                        color=S.C_LABEL, ha=ha_c, va=va_c,
                        bbox=txt_pad_kw,
                        arrowprops=dict(arrowstyle="-", color="#737D87", lw=0.36, shrinkA=0.4, shrinkB=1.5),
                        zorder=6.5,
                    )

    ax_v.set_title(
        m_title,
        fontsize=S.FS_TITLE,
        pad=2.2,
        color=S.C_LABEL,
        fontweight="normal",
    )

    ax_v.set_xlim(-13.6, 13.6)
    ax_v.set_ylim(-0.22, 48.0)
    ax_v.set_xticks([-10, -5, 0, 5, 10] if is_hero else [-10, 0, 10])
    if is_hero:
        ax_v.set_xticklabels(["−10", "−5", "0", "5", "10"], fontsize=S.FS_TICK)
        ax_v.set_yticks([0, 1, 3, 10, 30])
        ax_v.set_yticklabels(["0", "1", "3", "10", "≥30"], fontsize=S.FS_TICK)
        ax_v.set_ylabel("$-\\log_{10} q$ (BH-adjusted)", fontsize=S.FS_AXIS)
        ax_v.set_xlabel("$\\log_2$ fold change (CD56$^+$ NK vs CD19$^+$ B)", fontsize=S.FS_AXIS, labelpad=2.0)
    else:
        if m_title == "MAGIC":
            ax_v.set_xticklabels(["−10", "0", "10"], fontsize=S.FS_TICK)
            ax_v.set_xlabel("$\\log_2$ FC", fontsize=S.FS_AXIS, labelpad=1.8)
        else:
            ax_v.set_xticklabels([])
        ax_v.set_yticks([0, 3, 30])
        ax_v.set_yticklabels(["0", "3", "≥30"], fontsize=S.FS_TICK)
    ax_v.minorticks_off()
    ax_v.tick_params(axis="both", length=1.8, pad=1.4)

put_letter(X_LET_L, 50.8, "c")

h_sh_nk = plt.Line2D([], [], ls="", marker="o", ms=3.3, markerfacecolor=C_NK_BASE, markeredgecolor="none")
h_sh_b = plt.Line2D([], [], ls="", marker="o", ms=3.3, markerfacecolor=C_B_BASE, markeredgecolor="none")
leg_v_handles = [
    plt.Line2D([], [], ls="", marker="o", ms=3.9, markerfacecolor=C_NK_RESC, markeredgecolor=S.C_LABEL, markeredgewidth=0.35),
    plt.Line2D([], [], ls="", marker="o", ms=3.9, markerfacecolor=C_B_RESC, markeredgecolor=S.C_LABEL, markeredgewidth=0.35),
    (h_sh_nk, h_sh_b),
    plt.Line2D([], [], ls="", marker="o", ms=3.4, markerfacecolor=C_MISSED, markeredgecolor="none"),
    plt.Line2D([], [], ls="", marker="o", ms=3.6, markerfacecolor=C_FP, markeredgecolor="none"),
]
leg_v_labels = ["NK (rescued)", "B (rescued)", "Shared with raw", "Missed DE", "False discovery"]
fig.legend(
    leg_v_handles, leg_v_labels,
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.18)},
    loc="upper center", bbox_to_anchor=(51.5 / 180.0, 1.0 - 94.6 / H),
    ncol=5, fontsize=S.FS_LEGEND, frameon=False, handletextpad=0.18, columnspacing=0.52,
)
nums["pbmc10k_bnk_volcano_showcase"] = volc_nums

# ---------- d: Canonical Human Immune Lineage 6x12 Multi-Module DotPlots (2x2 Quartet) ----------
DOT_LINEAGES = [
    ("c0", "CD4 T", "#6B8E6E"),
    ("c8", "CD8 T", "#3D8E84"),
    ("c3", "NK", "#2A8278"),
    ("c6", "B", "#7A4D8B"),
    ("c1", "CD14 Mono", "#D16B38"),
    ("c10", "CD16 Mono", "#A85432"),
]
DOT_GENES = [
    "CD3D", "CD3E", "IL7R",
    "CD8A", "NKG7", "GNLY",
    "MS4A1", "CD79A",
    "CD14", "S100A8", "LYZ", "FCGR3A",
]
DOT_MODULES = [
    ("T", 0, 3, "#6B8E6E"),
    ("CTL/NK", 3, 6, "#2A8278"),
    ("B", 6, 8, "#7A4D8B"),
    ("Mono", 8, 12, "#D16B38"),
]
DOT_PANELS = [
    ("Truth_X0", "Full depth", 0, 0, False),
    ("Raw_Y", "10% raw", 0, 1, False),
    ("RAPID-Self", "RAPID", 1, 0, True),
    ("MAGIC", "MAGIC", 1, 1, False),
]

lin_keys = [k for k, _, _ in DOT_LINEAGES]
lin_labels = [lbl for _, lbl, _ in DOT_LINEAGES]
lin_cols = [c for _, _, c in DOT_LINEAGES]
n_dg = len(DOT_GENES)
n_dl = len(DOT_LINEAGES)

tr_sub_dp = dp[(dp["method"] == "Truth_X0") & (dp["type"].isin(lin_keys)) & (dp["gene"].isin(DOT_GENES))]
tr_gene_max = tr_sub_dp.groupby("gene")["mean"].max().reindex(DOT_GENES).to_numpy(dtype=float)
tr_pct_mat = tr_sub_dp.pivot(index="type", columns="gene", values="pct").loc[lin_keys, DOT_GENES].to_numpy(dtype=float)
on_mask = tr_pct_mat >= 0.50
off_mask = tr_pct_mat < 0.10

dot_showcase_nums = {"lineages": [(k, l) for k, l, _ in DOT_LINEAGES], "genes": DOT_GENES, "methods": {}}

d_axes = {}
for m_dp, lbl_dp, r_i, c_i, is_rap_d in DOT_PANELS:
    xd0 = 110.5 + c_i * 34.5
    yd0 = 52.4 + r_i * 20.0
    ax_dp = ax_mm(xd0, yd0, 31.5, 14.4)
    d_axes[(r_i, c_i)] = ax_dp
    ax_dp.set_facecolor("#FFFFFF")

    sub_m = dp[(dp["method"] == m_dp) & (dp["type"].isin(lin_keys)) & (dp["gene"].isin(DOT_GENES))]
    mat_pct = sub_m.pivot(index="type", columns="gene", values="pct").loc[lin_keys, DOT_GENES].to_numpy(dtype=float)
    mat_mean = sub_m.pivot(index="type", columns="gene", values="mean").loc[lin_keys, DOT_GENES].to_numpy(dtype=float)
    mat_norm = np.clip(mat_mean / np.maximum(tr_gene_max[None, :], 1e-6), 0.0, 1.0)

    dot_showcase_nums["methods"][lbl_dp] = {
        "method_key": m_dp,
        "true_module_mean_pct": round(float(mat_pct[on_mask].mean() * 100.0), 2),
        "off_module_mean_pct": round(float(mat_pct[off_mask].mean() * 100.0), 2),
        "pct_mae_pct": round(float(np.abs(mat_pct - tr_pct_mat).mean() * 100.0), 2),
    }

    for x_div in (2.5, 5.5, 7.5):
        ax_dp.axvline(x_div, color="#E6EAEE", lw=0.45, zorder=1)

    gx_grid, gy_grid = np.meshgrid(np.arange(n_dg), np.arange(n_dl))
    mask_vis = mat_pct >= 0.02
    sizes = np.where(mask_vis, 1.8 + 21.5 * mat_pct, 0.0)
    ax_dp.scatter(
        gx_grid[mask_vis], gy_grid[mask_vis],
        s=sizes[mask_vis], c=mat_norm[mask_vis], cmap=S.CMAP_EXPR, vmin=0.0, vmax=1.0,
        edgecolor="#64574D", lw=0.28, zorder=3,
    )

    for sp_ in ("top", "right", "left", "bottom"):
        ax_dp.spines[sp_].set_visible(True)
        ax_dp.spines[sp_].set_linewidth(0.45)
        ax_dp.spines[sp_].set_color("#C8D0D8")
    ax_dp.set_xlim(-0.62, n_dg - 0.38)
    ax_dp.set_ylim(n_dl - 0.38, -0.62)
    ax_dp.set_xticks(range(n_dg))
    ax_dp.set_yticks(range(n_dl))

    if c_i == 0:
        ax_dp.set_yticklabels(lin_labels, fontsize=S.FS_TICK, color=S.C_LABEL)
        ax_dp.tick_params(axis="y", length=0, pad=3.2)
        for yi, lcol in enumerate(lin_cols):
            ax_dp.add_patch(mpl.patches.Rectangle(
                (-1.05, yi - 0.34), 0.24, 0.68,
                facecolor=lcol, edgecolor="none", clip_on=False, zorder=4,
            ))
    else:
        ax_dp.set_yticklabels([])
        ax_dp.tick_params(axis="y", length=0)

    if r_i == 1:
        ax_dp.set_xticklabels(DOT_GENES, rotation=54, ha="right", rotation_mode="anchor",
                              fontsize=S.FS_TICK, fontstyle="italic", color=S.C_LABEL)
        ax_dp.tick_params(axis="x", length=0, pad=2.5)
        for _, m_c0, m_c1, m_col in DOT_MODULES:
            ax_dp.add_patch(mpl.patches.Rectangle(
                (m_c0 - 0.40, n_dl - 0.20), (m_c1 - m_c0) - 0.20, 0.22,
                facecolor=m_col, edgecolor="none", clip_on=False, zorder=4,
            ))
    else:
        ax_dp.set_xticklabels([])
        ax_dp.tick_params(axis="x", length=0)

    ax_dp.grid(False)
    ax_dp.set_title(lbl_dp, fontsize=S.FS_TITLE, pad=2.2, color=S.C_LABEL, fontweight="normal")

put_letter(X_LET_R, 50.8, "d")

ax_dleg = ax_mm(106.5, 95.0, 35.0, 3.6)
ax_dleg.axis("off")
ax_dleg.text(0.0, 0.48, "% expr.:", transform=ax_dleg.transAxes, fontsize=S.FS_TICK, va="center", ha="left", color=S.C_LABEL)
for pct_v, x_pos in [(0.25, 0.34), (0.50, 0.56), (1.00, 0.79)]:
    ax_dleg.scatter([x_pos], [0.50], s=1.8 + 21.5 * pct_v, facecolor="#DF7A4E", edgecolor="#64574D",
                    lw=0.28, transform=ax_dleg.transAxes, clip_on=False)
    ax_dleg.text(x_pos + 0.048, 0.48, f"{int(pct_v * 100)}", transform=ax_dleg.transAxes,
                 fontsize=S.FS_TICK, va="center", ha="left", color=S.C_LABEL)

cax_d = ax_mm(155.5, 95.9, 21.0, 1.5)
cb_d = fig.colorbar(
    mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0.0, 1.0), cmap=S.CMAP_EXPR),
    cax=cax_d, orientation="horizontal", ticks=[0.0, 0.5, 1.0],
)
cb_d.ax.set_xticklabels(["0", "0.5", "1"], fontsize=S.FS_TICK)
cb_d.ax.tick_params(labelsize=S.FS_TICK, length=1.3, pad=1.0, width=0.4)
cb_d.outline.set_linewidth(0.35)
cb_d.outline.set_edgecolor("#737D87")
cax_d.text(-0.08, 0.48, "Rel. expr.", transform=cax_d.transAxes, fontsize=S.FS_TICK, va="center", ha="right", color=S.C_LABEL)
nums["immune_dotplot_showcase"] = dot_showcase_nums


# ==============================================================================
# Row 3 (e, f): Cross-sequencer Illumina–Ultima (left) + 12 physical resequencing libraries (right)
# ==============================================================================
pvt = tr.pivot_table(index=["target_library", "p"], columns="method", values="rec_fdr05_Tq")
F_ARMS = [
    ("Raw_Y", "Raw counts", S.C_RAW),
    ("RAPID-Dict (Count-Only)", "RAPID (count-only)", S.C_DICT),
    ("RAPID-Self (Molecule-Info)", "RAPID (reads)", S.C_SELF),
]
p_dr = float(wilcoxon(pvt["RAPID-Dict (Count-Only)"] - pvt["Raw_Y"]).pvalue)
p_ds = float(wilcoxon(pvt["RAPID-Dict (Count-Only)"] - pvt["RAPID-Self (Molecule-Info)"]).pvalue)
_r = pvt["RAPID-Dict (Count-Only)"] / pvt["RAPID-Self (Molecule-Info)"]
nums["dict_transfer"] = {
    "dict_over_self_pct": [float(_r.min() * 100), float(_r.median() * 100), float(_r.max() * 100)],
    "means": {m: float(pvt[m].mean()) for m, _, _ in F_ARMS},
    "dict_vs_raw": {"p": p_dr, "dict_higher": int((pvt["RAPID-Dict (Count-Only)"] > pvt["Raw_Y"]).sum()), "n": int(len(pvt))},
    "dict_vs_self": {"p": p_ds, "dict_higher": int((pvt["RAPID-Dict (Count-Only)"] > pvt["RAPID-Self (Molecule-Info)"]).sum())},
}
nums["audit"] = {
    pr: {a: float(v) for a, v in audit[audit.pair_name == pr].set_index("comparison_arm").de_rec_fdr05_Tq_vs_RunA.items()}
    for pr in PAIRS
}


def draw_castle_radar(ax, spoke_labels, r_max, r_rings, r_label_deg=20.0, label_r_pad=1.085, fs_spoke=S.FS_TICK):
    """Exact vector Cartesian circular radar frame modeled after CASTLE Fig. 4e."""
    ax.set_aspect("equal")
    lim = r_max * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axis("off")

    n_sp = len(spoke_labels)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_sp, endpoint=False)

    ax.add_patch(mpl.patches.Circle((0.0, 0.0), r_max, facecolor="#FFFFFF", edgecolor="none", zorder=0.5))
    for rk in r_rings:
        ax.add_patch(mpl.patches.Circle((0.0, 0.0), rk, fill=False, edgecolor="#C2CAD2", lw=0.45, zorder=1.0))

    for th in thetas:
        ax.plot([0.0, r_max * np.sin(th)], [0.0, r_max * np.cos(th)], color="#C2CAD2", lw=0.45, zorder=1.0)

    ax.add_patch(mpl.patches.Circle((0.0, 0.0), r_max, fill=False, edgecolor=S.C_LABEL, lw=0.75, zorder=4.8))

    th_rl = np.deg2rad(r_label_deg)
    stroke = [pe.withStroke(linewidth=1.6, foreground="white")]
    for rk in r_rings:
        lbl_r = f"{rk:.2f}".rstrip("0").rstrip(".")
        ax.text(rk * np.sin(th_rl), rk * np.cos(th_rl), lbl_r,
                fontsize=S.FS_TICK, color=S.C_LABEL, ha="center", va="center",
                path_effects=stroke, zorder=6.5)

    for th, s_lbl in zip(thetas, spoke_labels):
        deg = (np.rad2deg(th)) % 360.0
        rl = r_max * label_r_pad
        lx, ly = rl * np.sin(th), rl * np.cos(th)
        if deg < 12.0 or deg > 348.0:
            ha, va = "center", "bottom"
        elif 168.0 < deg < 192.0:
            ha, va = "center", "top"
        elif deg <= 168.0:
            ha = "left"
            va = "bottom" if deg < 55.0 else ("top" if deg > 125.0 else "center")
        else:
            ha = "right"
            va = "top" if deg < 235.0 else ("bottom" if deg > 305.0 else "center")
        ax.text(lx, ly, s_lbl, fontsize=fs_spoke, color=S.C_LABEL, ha=ha, va=va,
                linespacing=0.92, clip_on=False, zorder=6.0)
    return thetas


def plot_radar_poly(ax, thetas, vals, color, lw=0.72, ls="-", alpha=0.88, fill_alpha=0.0,
                    marker=None, ms=2.4, mec="white", mew=0.35, z=2.5):
    vals = np.asarray(vals, dtype=float)
    ok = np.isfinite(vals)
    if not ok.any():
        return
    if ok.all():
        th_c = np.append(thetas, thetas[0])
        v_c = np.append(vals, vals[0])
        xs, ys = v_c * np.sin(th_c), v_c * np.cos(th_c)
        if fill_alpha > 0.0:
            ax.fill(xs, ys, facecolor=color, alpha=fill_alpha, edgecolor="none", zorder=z - 0.4)
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=alpha, zorder=z, solid_joinstyle="round")
        if marker is not None:
            ax.scatter(xs[:-1], ys[:-1], s=ms ** 2, marker=marker, facecolor=color,
                       edgecolor=mec, lw=mew, zorder=z + 0.3)
    else:
        idx = np.where(ok)[0]
        xs, ys = vals[idx] * np.sin(thetas[idx]), vals[idx] * np.cos(thetas[idx])
        if len(idx) >= 2:
            ax.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=alpha, zorder=z)
        if marker is not None:
            ax.scatter(xs, ys, s=ms ** 2, marker=marker, facecolor=color,
                       edgecolor=mec, lw=mew, zorder=z + 0.3)


RADAR_HEROES = {
    "scImpute": ("#CFA46B", 0.90, 3.1),
    "SAVER": ("#D16B38", 0.90, 3.3),
    "scVI": ("#2E8B75", 0.90, 3.4),
    "MAGIC": ("#C44D5E", 0.90, 3.2),
}

# ---------- e: Count-only RAPID cross-sequencer Illumina–Ultima recovery (9-spoke radar) ----------
keep = bench[~bench.method.str.startswith("Truth") & ~bench.method.str.endswith("-MI") & ~bench.method.isin(["RAPID-Dict q+Raw FC", "Raw + Wilcoxon", "Raw + Hurdle-CDR"])]

SPOKES_E = [
    ("3p_PBMC_Ill_vs_Ult", "Shallow_RunB_p0.10", "3′ Ultima 10%"),
    ("3p_PBMC_Ill_vs_Ult", "Shallow_RunB_p0.25", "3′ Ultima 25%"),
    ("3p_PBMC_Ill_vs_Ult", "Native_RunB", "3′ Ultima 100%"),
    ("5p_PBMC_IllPE_vs_IllSE", "Shallow_RunB_p0.10", "5′ Ill. SE 10%"),
    ("5p_PBMC_IllPE_vs_IllSE", "Shallow_RunB_p0.25", "5′ Ill. SE 25%"),
    ("5p_PBMC_IllPE_vs_IllSE", "Native_RunB", "5′ Ill. SE 100%"),
    ("5p_PBMC_IllPE_vs_Ult", "Shallow_RunB_p0.10", "5′ Ultima 10%"),
    ("5p_PBMC_IllPE_vs_Ult", "Shallow_RunB_p0.25", "5′ Ultima 25%"),
    ("5p_PBMC_IllPE_vs_Ult", "Native_RunB", "5′ Ultima 100%"),
]
p9_e = keep.groupby(["method", "pair_name", "regime"])["rec_fdr05_Tq"].mean()

ax_e = ax_mm(31.5, 103.5, 37.0, 37.0)
th_e = draw_castle_radar(ax_e, [lbl for _, _, lbl in SPOKES_E], r_max=0.86, r_rings=[0.2, 0.4, 0.6, 0.8],
                         r_label_deg=20.0, label_r_pad=1.105, fs_spoke=S.FS_TICK)

meth_all_g = sorted(keep.method.unique())
for m in meth_all_g:
    if m in ("RAPID-Dict", "Raw_RunB") or m in RADAR_HEROES:
        continue
    ys_m = [float(p9_e.get((m, pr_, rg_), np.nan)) for pr_, rg_, _ in SPOKES_E]
    plot_radar_poly(ax_e, th_e, ys_m, color=S.C_BG_LINE, lw=0.55, alpha=0.88, z=1.8)

for m, (col_h, lw_h, z_h) in RADAR_HEROES.items():
    if m in meth_all_g:
        ys_m = [float(p9_e.get((m, pr_, rg_), np.nan)) for pr_, rg_, _ in SPOKES_E]
        plot_radar_poly(ax_e, th_e, ys_m, color=col_h, lw=lw_h, alpha=0.95, z=z_h)

y_raw_e = [float(p9_e.get(("Raw_RunB", pr_, rg_), np.nan)) for pr_, rg_, _ in SPOKES_E]
y_rd_e = [float(p9_e.get(("RAPID-Dict", pr_, rg_), np.nan)) for pr_, rg_, _ in SPOKES_E]
plot_radar_poly(ax_e, th_e, y_raw_e, color=S.C_RAW, lw=1.15, ls=(0, (2.6, 1.4)), alpha=0.96, z=4.2)
plot_radar_poly(ax_e, th_e, y_rd_e, color=S.C_DICT, lw=1.50, ls="-", alpha=1.0,
                marker="D", ms=2.3, mec=S.C_LABEL, mew=0.38, z=5.2)

fig.text(50.0 / 180.0, 1.0 - 143.0 / H, "5%-FDR recall vs deep Illumina", fontsize=S.FS_AXIS,
         color=S.C_LABEL, ha="center", va="top")
put_letter(X_LET_L, 103.5, "e")

# ---------- f: Multi-round physical resequencing across 12 libraries (12-spoke radar) ----------
pv_de10 = t2_de[t2_de.kind == "CellType_DE_vs_HeldOut_B"].pivot_table(index="method", columns="cohort", values="recall_at_fdr05")
pv_de12 = t2_all[t2_all.kind == "CellType_DE_vs_HeldOut_B"].pivot_table(index="method", columns="sample", values="recall_at_fdr05")

SPOKES_F = [
    ("PBMC2_10x", "PBMC2 10x"),
    ("PBMC2_DropSeq", "PBMC2 Drop-seq"),
    ("hPINK_5d_1", "hPINK1 5d-1"),
    ("hPINK_5d_2", "hPINK1 5d-2"),
    ("hPINK_5d_3", "hPINK1 5d-3"),
    ("hPINK_5d_4", "hPINK1 5d-4"),
    ("LRRK_2__25d", "LRRK2 25d-1"),
    ("LRRK_3__25d", "LRRK2 25d-2"),
    ("W1118CS_5d_4", "WT 5d-4"),
    ("W1118CS_5d_3", "WT 5d-3"),
    ("W1118CS_5d_2", "WT 5d-2"),
    ("W1118CS_5d_1", "WT 5d-1"),
]
smp_k = [s for s, _ in SPOKES_F]

ax_f = ax_mm(119.5, 103.5, 37.0, 37.0)
th_f = draw_castle_radar(ax_f, [lbl for _, lbl in SPOKES_F], r_max=0.55, r_rings=[0.15, 0.30, 0.45],
                         r_label_deg=165.0, label_r_pad=1.105, fs_spoke=S.FS_TICK)

PUB_DE10 = [
    "ALRA", "AutoClass", "DCA", "DeepImpute", "MAGIC", "MCV-SVD", "RECODE",
    "Raw + MAST", "Raw + Wilcoxon", "SAVER", "Sanity",
    "scFoundation", "scImpute", "scPRINT", "scVI", "scVI-Native-DE",
]
for m in PUB_DE10:
    if m not in pv_de12.index or m in RADAR_HEROES:
        continue
    ym = np.array([pv_de12.loc[m, s] if s in pv_de12.columns else np.nan for s in smp_k], dtype=float)
    plot_radar_poly(ax_f, th_f, ym, color=S.C_BG_LINE, lw=0.55, alpha=0.88, z=1.8)

for m, (col_h, lw_h, z_h) in RADAR_HEROES.items():
    if m in pv_de12.index:
        ym = np.array([pv_de12.loc[m, s] if s in pv_de12.columns else np.nan for s in smp_k], dtype=float)
        plot_radar_poly(ax_f, th_f, ym, color=col_h, lw=lw_h, alpha=0.95, z=z_h)

y_raw12 = np.array([pv_de12.loc["Raw Shallow A", s] for s in smp_k], dtype=float)
y_rap12 = np.array([pv_de12.loc["RAPID", s] for s in smp_k], dtype=float)
plot_radar_poly(ax_f, th_f, y_raw12, color=S.C_RAW, lw=1.15, ls=(0, (2.6, 1.4)), alpha=0.96, z=4.2)
plot_radar_poly(ax_f, th_f, y_rap12, color=S.C_SELF, lw=1.65, alpha=1.0, z=5.4)
if "RAPID-Dict" in pv_de12.index:
    y_rd12 = np.array([pv_de12.loc["RAPID-Dict", s] if s in pv_de12.columns else np.nan for s in smp_k], dtype=float)
    plot_radar_poly(ax_f, th_f, y_rd12, color=S.C_DICT, lw=1.50, ls="-", alpha=1.0,
                    marker="D", ms=2.3, mec=S.C_LABEL, mew=0.38, z=5.5)

fig.text(138.0 / 180.0, 1.0 - 143.0 / H, "5%-FDR recall vs deep reference", fontsize=S.FS_AXIS,
         color=S.C_LABEL, ha="center", va="top")
put_letter(X_LET_R, 103.5, "f")
nums["p10_physical_de_cohorts"] = pv_de10.round(4).to_dict()

# Shared single-row 5.5 pt legend for 3e & 3f
leg_radar_handles = [
    plt.Line2D([], [], color=S.C_SELF, lw=1.65, ls="-", label="RAPID"),
    plt.Line2D([], [], color=S.C_DICT, lw=1.50, ls="-", marker="D", ms=2.6,
               markerfacecolor=S.C_DICT, markeredgecolor=S.C_LABEL, markeredgewidth=0.35,
               label="RAPID (count-only)"),
    plt.Line2D([], [], color=S.C_RAW, lw=1.15, ls=(0, (2.6, 1.4)), label="Low-depth raw"),
    plt.Line2D([], [], color="#CFA46B", lw=1.00, ls="-", label="scImpute"),
    plt.Line2D([], [], color="#D16B38", lw=1.00, ls="-", label="SAVER"),
    plt.Line2D([], [], color="#2E8B75", lw=1.00, ls="-", label="scVI"),
    plt.Line2D([], [], color="#C44D5E", lw=1.00, ls="-", label="MAGIC"),
    plt.Line2D([], [], color=S.C_BG_LINE, lw=0.80, ls="-", label="Other baselines"),
]
fig.legend(
    handles=leg_radar_handles, loc="upper center", bbox_to_anchor=(0.50, 1.0 - 147.8 / H),
    ncol=8, fontsize=S.FS_LEGEND, frameon=False, handlelength=1.25,
    handletextpad=0.28, columnspacing=0.72,
)


# ==============================================================================
# Row 4 (g, h): Orthogonal non-UMI & mutant validation — Smart-seq2 (g) + Fly hPINK1 (h)
# ==============================================================================
SHORT_P10 = {
    "Raw Shallow A": "Low-depth raw",
    "RAPID": "RAPID",
    "RAPID-Dict": "RAPID (count-only)",
    "SAVER": "SAVER", "SAVER-MI": "SAVER (MI)", "Sanity": "Sanity", "Sanity-MI": "Sanity (MI)",
    "scImpute": "scImpute", "scVI": "scVI", "MAGIC": "MAGIC", "DCA": "DCA", "ALRA": "ALRA",
    "RECODE": "RECODE", "AutoClass": "AutoClass", "DeepImpute": "DeepImpute",
    "MCV-SVD": "MCV-SVD", "Noise2Self-AE": "Noise2Self", "scFoundation": "scFoundation",
    "scPRINT": "scPRINT", "Raw + Wilcoxon": "Wilcoxon", "Raw + MAST": "MAST",
}


def mcol_p10(m):
    if m == "Raw Shallow A":
        return S.C_RAW
    if m == "Raw + MAST":
        return S.METHOD_COLOR["Raw + Hurdle-CDR"]
    return S.method_color(m)


# ---------- g: Matched-donor Smart-seq2 (PBMC2) ----------
ax_g = ax_mm(13.5, 156.5, 73.0, 30.8)
ss2_all = ortho[ortho["eval_type"] == "CrossChemistry_DE_vs_SmartSeq2"].copy()
ss2_agg_all = ss2_all.groupby("method", as_index=False)[["recall_at_fdr05", "strict_null_fdr", "f1", "auprc"]].mean()
ub_row = ss2_agg_all[ss2_agg_all["method"].str.contains("Upper Bound")]
ub_auprc = float(ub_row["auprc"].iloc[0]) if len(ub_row) else np.nan
ss2_agg = ss2_agg_all[~ss2_agg_all["method"].str.contains("Upper Bound")].copy()
raw_ss2_auprc = float(ss2_agg.loc[ss2_agg["method"] == "Raw Shallow A", "auprc"].iloc[0])

S.fdr_zone(ax_g, xmax=5.0)
S.ref_line(ax_g, x=5.0, color=S.C_ALERT, lw=0.60)
if np.isfinite(ub_auprc):
    ln_ub = ax_g.axhline(ub_auprc, color=S.C_TRUTH, lw=0.80, ls=(0, (3, 1.8)), zorder=2, label="Deep 10x reference")
    ax_g.legend(handles=[ln_ub], loc="upper right", bbox_to_anchor=(1.00, 1.02),
                fontsize=S.FS_LEGEND, handlelength=1.25, handletextpad=0.25, frameon=False)

DIRECT_G = {
    "RAPID-Dict": (5.6, 0.848, "left", "center"),
    "RAPID": (5.6, 0.798, "left", "center"),
    "scImpute": (8.4, 0.738, "left", "center"),
    "Raw Shallow A": (5.6, 0.648, "left", "center"),
    "scFoundation": (16.2, 0.678, "right", "center"),
    "scVI": (20.1, 0.728, "left", "center"),
    "SAVER": (22.6, 0.640, "left", "center"),
    "MAGIC": (23.2, 0.502, "center", "center"),
}

for _, r_ in ss2_agg.iterrows():
    m = r_["method"]
    if m == "RAPID (q + Raw FC)" or m.endswith("-MI"):
        continue
    xv = float(r_["strict_null_fdr"]) * 100.0
    yv = float(r_["auprc"])
    is_rap_g = S.is_rapid(m)
    mk = "D" if m == "RAPID-Dict" else "o"
    sz = 28 if is_rap_g else 15.0
    col_g = mcol_p10(m)
    ax_g.scatter([xv], [yv], s=sz, marker=mk, color=col_g,
                 edgecolor=S.stroke_color(col_g, 0.45) if is_rap_g else "white",
                 lw=0.55 if is_rap_g else 0.40, zorder=5 if is_rap_g else 3)
    if m in DIRECT_G:
        tx, ty, tha, tva = DIRECT_G[m]
        ax_g.annotate(
            SHORT_P10.get(m, m), xy=(xv, yv), xytext=(tx, ty),
            fontsize=S.FS_TICK, color=S.C_LABEL,
            fontweight="bold" if is_rap_g else "normal",
            ha=tha, va=tva,
            arrowprops=dict(arrowstyle="-", color="#9AA6B2", lw=0.35, shrinkA=0.5, shrinkB=2.0),
            zorder=6,
        )

ax_g.set_xlim(-0.4, 27.0)
ax_g.set_ylim(0.33, 0.89)
ax_g.set_xticks([0, 5, 10, 15, 20, 25])
ax_g.tick_params(axis="both", labelsize=S.FS_TICK)
ax_g.set_xlabel("Null FDR on bulk-unexpressed genes (%)", fontsize=S.FS_AXIS)
ax_g.set_ylabel("DE AUPRC vs Smart-seq2", fontsize=S.FS_AXIS)
put_letter(X_LET_L, 155.2, "g")
nums["p10_pbmc2_smartseq2_de"] = ss2_agg_all.set_index("method").to_dict(orient="index")

# ---------- h: Drosophila hPINK1 Parkinsonism DE (diverging horizontal butterfly chart) ----------
ax_h = ax_mm(110.5, 156.5, 66.0, 30.8)
cc_sub = fly_cc[fly_cc["kind"] == "CaseControl_hPINK1_vs_WT"].copy()
wt_null_sub = fly_cc[fly_cc["comparison"] == "WT_Rep12_vs_WT_Rep34_Null"].set_index("method")["empirical_fdr"].to_dict()
target_comps = ["Cholinergic_Neurons_hPINK1_vs_WT", "WholeBrain_hPINK1_vs_WT"]
cc_focus = cc_sub[cc_sub["comparison"].isin(target_comps)].groupby("method", as_index=False)[
    ["recall_at_fdr05", "strict_null_fdr", "f1", "auprc"]
].mean()
cc_idx = cc_focus.set_index("method")
raw_fly_rec = float(cc_idx.loc["Raw Shallow A", "recall_at_fdr05"]) * 100.0

FLY_BUTTERFLY = [
    ("RAPID", "RAPID"),
    ("Raw Shallow A", "Low-depth raw"),
    ("scVI", "scVI"),
    ("DCA", "DCA"),
    ("MAGIC", "MAGIC"),
    ("Sanity", "Sanity"),
    ("SAVER", "SAVER"),
    ("scImpute", "scImpute"),
    ("RECODE", "RECODE"),
    ("ALRA", "ALRA"),
]
FLY_BUTTERFLY = [(m, lbl) for m, lbl in FLY_BUTTERFLY if m in cc_idx.index]

ax_h.axvline(0.0, color=S.C_LABEL, lw=0.60, zorder=4)
ax_h.axvline(-5.0, color=S.C_ALERT, lw=0.55, ls=(0, (2.4, 1.5)), zorder=2)
ax_h.axvline(raw_fly_rec, color=S.C_RAW, lw=0.60, ls="--", zorder=2)

fp_fill = S._mix("#C44D5E", "white", 0.16)
fp_edge = S.stroke_color("#C44D5E", 0.40)

for yi, (m_b, lbl_b) in enumerate(FLY_BUTTERFLY):
    fpr_v = float(wt_null_sub.get(m_b, cc_idx.loc[m_b, "strict_null_fdr"])) * 100.0
    rec_v = float(cc_idx.loc[m_b, "recall_at_fdr05"]) * 100.0
    is_rap_b = (m_b == "RAPID")

    if fpr_v > 0.2:
        ax_h.barh(yi, -fpr_v, height=0.68, color=fp_fill,
                  edgecolor=fp_edge, lw=0.45, zorder=3)

    base_c = S.C_SELF if is_rap_b else (S.C_RAW if m_b == "Raw Shallow A" else mcol_p10(m_b))
    r_fill = base_c if is_rap_b else S._mix(base_c, "white", 0.14)
    r_edge = S.stroke_color(base_c, 0.42)
    ax_h.barh(yi, rec_v, height=0.68, color=r_fill,
              edgecolor=r_edge, lw=0.48, zorder=3.5 if is_rap_b else 3)

ax_h.set_yticks(range(len(FLY_BUTTERFLY)))
ax_h.set_yticklabels([lbl for _, lbl in FLY_BUTTERFLY], fontsize=S.FS_TICK, color=S.C_LABEL)
for tl, (m_b, _) in zip(ax_h.get_yticklabels(), FLY_BUTTERFLY):
    if m_b == "RAPID":
        tl.set_color(S.C_LABEL)
        tl.set_fontweight("bold")
ax_h.invert_yaxis()
ax_h.tick_params(axis="y", length=0, pad=2.2)
ax_h.set_xlim(-90.0, 105.0)
ax_h.set_xticks([-80, -40, 0, 50, 100])
ax_h.set_xticklabels(["80", "40", "0", "50", "100"], fontsize=S.FS_TICK)
ax_h.tick_params(axis="x", length=1.8, pad=1.4)
ax_h.set_xlabel("WT replicate FPR (%)   |   5%-FDR recall vs NovaSeq (%)", fontsize=S.FS_AXIS)
put_letter(X_LET_R, 155.2, "h")

nums["p10_fly_hpink1_de_focus"] = {
    m_fl: {
        **{k_fl: float(v_fl) for k_fl, v_fl in r_fl.items()},
        "wt_rep_null_fpr": float(wt_null_sub[m_fl]) if m_fl in wt_null_sub and pd.notna(wt_null_sub[m_fl]) else None,
    }
    for m_fl, r_fl in cc_focus.set_index("method").to_dict(orient="index").items()
}
nums["p10_fly_wt_rep_null_fpr"] = {k: float(v) for k, v in wt_null_sub.items() if pd.notna(v)}

cp = cite[cite.p == 0.10].pivot_table(index="cell_stratum", columns="method", values="spearman_mae_vs_x0")
cr_s = cite[cite.p == 0.10].pivot_table(index="cell_stratum", columns="method", values="mean_spearman_r")
nums["cite_strata_p0.1_supp"] = {"mae_vs_full": cp.round(4).to_dict(), "spearman": cr_s.round(4).to_dict()}

S.save(fig, os.path.join(D.OUT, "Fig3"))
D.record("fig3", nums)
print("done Fig3")
