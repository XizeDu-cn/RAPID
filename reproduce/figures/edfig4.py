"""Extended Data Fig. 4 | Per-dataset read-split differential expression recall, posterior draw pooling, statistical engines, full-transcriptome sensitivity, de novo Leiden discovery and donor pseudobulk comparison.
a, Per-dataset, per-depth 5%-FDR recall heatmap against non-overlapping full-depth reference markers (q < 0.05) across 8 10x datasets and 3 subsampled read fractions (50%, 25% and 10%).
b, Realized FDR at nominal q < 0.05 across unimputed counts, a single posterior draw and RAPID pooling ten posterior draws over 50%, 25% and 10% subsampled reads.
c, Read-split DE comparison across 27 workflows at 10% subsampled reads, including exact Sen–DeLong–Brunner–Munzel placement-value Wilcoxon MI.
d, Full-transcriptome (15,283–20,621 expressed genes, mean 17,343 genes) read-split 5%-FDR DE recall across all expressed genes and non-HVGs at 10% subsampled reads.
e, End-to-end de novo Leiden clustering ARI against full-depth clusters versus read-split 5%-FDR DE recall across 18 pipelines at 10% subsampled reads.
f, Four-donor PBMC 60k donor-level pseudobulk edgeR-QLF versus single-cell Wilcoxon and RAPID across common (>=5% cells) and rare (<5% cells) populations at 10% subsampled reads.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import wilcoxon
import marsilea as ma
import marsilea.plotter as mp
import rapid_style as S
import rapid_data as D

S.setup()

de = D.load_p14("p15_readsplit_de_all3depths_8lib.csv")
de["rec_fdr05_Tq"] = de["disjoint_rec_fdr05_Tq"]
de["rec_fdr05_Ts"] = de["disjoint_rec_fdr05_Ts"]
e1_fair = D.load_p8("e1_e2_fairde/p8_e1_fair_de_8lib.csv")
w_exact = D.load_p14("p14_wilcoxon_mi_exact_8lib.csv")
e1_pb = D.load_p8("e1_e2_fairde/p8_e1_pbmc60k_pseudobulk_de.csv")
scf_scale = D.load_p11("p11_scfoundation_scale_audit_6human.csv")
abl = D.load("A_*/stageB_read_operator_ablation.csv")
abl["arm"] = abl.ablation_arm.str.split(" ").str[0].str.split("_").str[0]
ftx = D.load_p14("p14_10x_full_transcriptome_benchmark.csv")

clu = D.load("C_*/P6_posthoc_17表/table_10_latent_vs_count_clustering_ari.csv")
clu = clu[~clu.method.str.contains("Perceiver|P-th-anc", case=False, na=False)].copy()
ci = D.load("C_*/P6_posthoc_17表/table_10b_latent_clustering_paired_ci_summary.csv")
ci = ci[~ci.method.str.contains("Perceiver|P-th-anc", case=False, na=False)].copy()
e2b = D.load_p8("e1_e2_fairde/p8_e2b_denovo_shallow_pipeline.csv")

ORACLE = {"scVI-全深", "Truth_X0"}
DUPLICATE = {"RAPID q+Raw FC"}
NAME = {
    "RAPID-Self": "RAPID",
    "RAPID-Dict (Count-Only)": "RAPID (count-only)",
    "Raw_Y": "Raw counts",
    "SAVER (cor.genes)": "SAVER cor.genes",
    "SAVER-MI": "SAVER (MI)",
    "Sanity-MI": "Sanity (MI)",
}


def disp(m):
    return NAME.get(m, m)


H = 182.0
fig = plt.figure(figsize=(S.FULL_W, H * S.MM))


def ax_mm(x, y_top, w, h):
    return fig.add_axes([x / 180.0, (H - y_top - h) / H, w / 180.0, h / H])


# Preserve summary ledger computation for all 3 depths across scopes
_deA0 = de[~de.method.isin(ORACLE | DUPLICATE)].copy()
_, _per = D.lib_mean(_deA0, ["method", "p"], "rec_fdr05_Tq")
_per = _per.reset_index()
_common = sorted(set.intersection(*[set(g.library) for _, g in _per.groupby("method")]))
_human = [l for l in _common if not l.startswith("mouse")]
_rows = []
for (m_, p_), g in _per.groupby(["method", "p"]):
    g = g.set_index("library").rec_fdr05_Tq
    _rows += [
        (m_, p_, "Available_Libraries", g.mean()),
        (m_, p_, "Common_All", g.reindex(_common).mean()),
        (m_, p_, "Common_Human", g.reindex(_human).mean()),
        (m_, p_, "All_8_Libraries", g.reindex(D.LIBS).fillna(0).mean()),
    ]
cd = pd.DataFrame(_rows, columns=["method", "p", "scope", "rec_fdr05_Tq"])
order = (
    cd[(cd.scope == "All_8_Libraries") & (cd.p == 0.25)]
    .set_index("method")
    .rec_fdr05_Tq.sort_values(ascending=True)
    .index.tolist()
)

# ==============================================================================
# Row 1 (a): Per-dataset, per-depth 5%-FDR recall heatmap (8 datasets x 3 depths)
# ==============================================================================
deA = de[~de.method.isin(ORACLE | DUPLICATE)].copy()
order_a = [m for m in order[::-1] if m in set(deA.method)]
cols = [(lib, p) for lib in D.LIBS for p in (0.50, 0.25, 0.10)]
cmap = S.CMAP_EXPR.copy()
cmap.set_bad("#E6EAEE")
LIB_CHUNK = {
    "pbmc_1k_v3": "PBMC 1k",
    "pbmc_10k_protein_v3": "PBMC 10k",
    "pbmc8k": "PBMC 8k",
    "pbmc60k_hashing_gemx": "PBMC 60k",
    "human_gbm_3pv3_wta": "GBM",
    "a375_crispr_rab1a_v31": "A375",
    "mouse_neurons_10k_nextgem": "Mouse\nNextGEM",
    "mouse_neurons_10k_gemx": "Mouse\nGEM-X",
}
_, per_lib_q = D.lib_mean(deA, ["method", "p"], "rec_fdr05_Tq")
heat_q = per_lib_q.unstack(["library", "p"]).reindex(
    index=order_a, columns=pd.MultiIndex.from_tuples(cols)
)
link_a = S.nan_safe_linkage(heat_q.to_numpy())

ha_board = ma.Heatmap(
    np.ma.masked_invalid(heat_q.to_numpy()),
    name="a0",
    cmap=cmap,
    vmin=0,
    vmax=1,
    width=102.0 * S.MM,
    height=32.0 * S.MM,
    legend=False,
)
ha_board.group_cols([D.LIBS.index(l) for l, _ in cols], order=list(range(len(D.LIBS))), spacing=0.012)
ha_board.add_dendrogram("left", linkage=link_a, size=3.8 * S.MM, **{**S.DENDRO_KW, "method": None})
ha_board.add_top(
    mp.Chunk(
        [LIB_CHUNK[l] for l in D.LIBS],
        fill_colors="white",
        props={"fontsize": S.FS_TICK, "linespacing": 0.96, "color": S.C_LABEL},
    ),
    size=4.8 * S.MM,
    pad=0.018,
)
ha_board.add_bottom(
    mp.Labels([f"{int(round(p_ * 100))}%" for _, p_ in cols], fontsize=S.FS_TICK, rotation=90),
    pad=0.018,
)
ha_board.add_right(mp.Labels([disp(x) for x in order_a], fontsize=S.FS_TICK), pad=0.022)

new_a = S.marsilea_into(fig, ha_board, 6.0, 6.0, H)
S.setup()
for a_ in new_a:
    for t_ in a_.texts:
        t_.set_color(S.C_LABEL)
        if S.is_rapid(t_.get_text()):
            t_.set_fontweight("bold")
fig.text(
    2.8 / 180.0,
    max(a_.get_position().y1 for a_ in new_a) + 0.004,
    "a",
    fontsize=S.FS_PANEL,
    fontweight="bold",
    color=S.C_LABEL,
    va="top",
)
S.ref_colorbar(
    fig,
    154.5,
    24.0,
    H,
    0,
    1,
    [0, 0.5, 1],
    "Recall at 5% FDR",
    w_mm=18.0,
    h_mm=1.6,
    cmap=cmap,
)

# ==============================================================================
# Row 2 (b, c, d): Draw pooling (b), 27 DE workflows (c), Full-transcriptome DE (d)
# ==============================================================================
ax_b = ax_mm(11.5, 58.0, 38.5, 55.0)
G_ARMS = [
    ("Raw", "Unimputed counts", S.C_RAW),
    ("B5a", "Single draw", S.ARM_COLOR["B5a"]),
    ("B0", "RAPID (10 draws)", S.C_SELF),
]
for i, p in enumerate((0.50, 0.25, 0.10)):
    for j, (a, lab, col) in enumerate(G_ARMS):
        x = i * 4 + j
        v = abl[(abl.p == p) & (abl.arm == a)].de_nominal_fdr_Tq.to_numpy() * 100
        S.raincloud(ax_b, x, v, col, width=0.82, s=6.5, seed=i * 3 + j)
g_tests_c = {}
for i, p in enumerate((0.50, 0.25, 0.10)):
    pvg = abl[abl.p == p].pivot_table(index="library", columns="arm", values="de_nominal_fdr_Tq")
    for o in ("Raw", "B5a"):
        dd = (pvg.B0 - 0.05).abs() - (pvg[o] - 0.05).abs()
        g_tests_c[f"{p}|{o}"] = {"p": float(wilcoxon(dd).pvalue), "b0_closer": int((dd < 0).sum())}
    if p == 0.10:
        topg = pvg[["Raw", "B5a", "B0"]].max().max() * 100
        S.sig_bracket(ax_b, i * 4 + 1, i * 4 + 2, topg + 1.2, g_tests_c[f"{p}|B5a"]["p"], h=0.65, fontsize=S.FS_TICK)
        S.sig_bracket(ax_b, i * 4, i * 4 + 2, topg + 3.9, g_tests_c[f"{p}|Raw"]["p"], h=0.65, fontsize=S.FS_TICK)
S.ref_line(ax_b, y=5, color=S.C_ALERT, lw=0.65)
ax_b.set_xticks([1, 5, 9])
ax_b.set_xticklabels(["50%", "25%", "10%"], fontsize=S.FS_TICK)
ax_b.tick_params(axis="y", labelsize=S.FS_TICK)
ax_b.set_xlabel("Subsampled read fraction", fontsize=S.FS_AXIS)
ax_b.set_ylabel("Realized FDR at q < 0.05 (%)", fontsize=S.FS_AXIS)
ax_b.set_xlim(-0.8, 11.0)
ax_b.set_ylim(-0.5, 30.5)
ax_b.legend(
    handles=[S.box_handle(col, lab) for _, lab, col in G_ARMS],
    loc="upper left",
    handletextpad=0.30,
    fontsize=S.FS_TICK,
    frameon=False,
)
S.panel_label(fig, ax_b, "b", dx=-0.052, dy=0.014)

# Panel c: Clean 27 read-split DE workflows
ax_c = ax_mm(84.5, 58.0, 34.0, 55.0)
w10 = w_exact[np.isclose(w_exact.p, 0.10)].copy()
f10 = e1_fair[np.isclose(e1_fair.p, 0.10)].copy()

D_ENTRIES = []


def add_w14(m_key, label, col):
    sub = w10[w10["method"] == m_key]
    if len(sub):
        D_ENTRIES.append({
            "key": m_key,
            "label": label,
            "col": col,
            "rec": float(sub["disjoint_truth_rec_fdr05_Tq"].mean()),
            "sem": float(sub["disjoint_truth_rec_fdr05_Tq"].sem()),
            "fdr": float(sub["disjoint_truth_fdr_q05"].mean()) * 100.0,
        })


def add_e1(m_key, label, col):
    sub = f10[f10["method"] == m_key]
    if len(sub):
        D_ENTRIES.append({
            "key": m_key,
            "label": label,
            "col": col,
            "rec": float(sub["disjoint_rec_fdr05_Tq"].mean()),
            "sem": float(sub["disjoint_rec_fdr05_Tq"].sem()),
            "fdr": float(sub["disjoint_emp_fdr_Tq"].mean()) * 100.0,
        })


add_w14("RAPID (MI-10 Welch)", "RAPID (Welch)", S.C_SELF)
add_w14("RAPID (MI-10 Wilcoxon) [New_Exact_DeLong_BM]", "RAPID (Wilcoxon)", S.C_MLP)
add_w14("scVI-R0 (MI-10) [Welch]", "scVI (10 draws, Welch, scaled)", S.method_color("scVI-MI"))
add_w14("scVI-R0 (MI-10) [Wilcoxon New_Exact_DeLong_BM]", "scVI (10 draws, Wilc., scaled)", S.method_color("scVI"))
add_w14("Raw + Welch t", "Raw + Welch t", S.C_RAW)
add_e1("Raw + r_g offset", "Raw + $r_g$ offset", S.method_color("Raw + r_g offset"))
add_e1("scImpute", "scImpute", S.method_color("scImpute"))
add_e1("SAVER-MI (M=50)", "SAVER (50 draws)", S.method_color("SAVER-MI"))
add_w14("SAVER-MI (M=10) [Welch]", "SAVER (10 draws, Welch)", S.method_color("SAVER-MI"))
add_w14("Raw + Scanpy Wilcoxon", "Raw + Wilcoxon", S.method_color("Raw + Scanpy Wilcoxon"))
add_w14("SAVER-MI (M=10) [Wilcoxon New_Exact_DeLong_BM]", "SAVER (10 draws, Wilc.)", S.method_color("SAVER"))
add_e1("MAGIC", "MAGIC", S.method_color("MAGIC"))
add_e1("SAVER (Point-Mean Welch)", "SAVER (mean)", S.method_color("SAVER"))
add_e1("ALRA", "ALRA", S.method_color("ALRA"))
add_e1("DCA", "DCA", S.method_color("DCA"))
add_e1("AutoClass", "AutoClass", S.method_color("AutoClass"))
add_e1("Raw + Hurdle-CDR (MAST-type)", "Raw + MAST hurdle", S.method_color("Raw + Hurdle-CDR"))
add_e1("scFoundation", "scFoundation", S.method_color("scFoundation"))
add_e1("scVI (Point-Mean Welch)", "scVI (mean)", S.method_color("scVI"))
add_e1("Sanity (Point-Mean Welch)", "Sanity (mean)", S.method_color("Sanity"))
add_e1("Sanity-Posterior-Z", "Sanity (posterior z)", S.method_color("Sanity"))
add_w14("Sanity-MI (M=10) [Welch]", "Sanity (10 draws, Welch)", S.method_color("Sanity-MI"))
add_w14("Sanity-MI (M=10) [Wilcoxon New_Exact_DeLong_BM]", "Sanity (10 draws, Wilc.)", S.method_color("Sanity-MI"))
add_e1("RECODE", "RECODE", S.method_color("RECODE"))
add_e1("scVI-Native-DE", "scVI (Bayes factor)", S.method_color("scVI-Native-DE"))
add_e1("DeepImpute", "DeepImpute", S.method_color("DeepImpute"))
add_e1("scPRINT", "scPRINT", S.method_color("scPRINT"))

D_ENTRIES.sort(key=lambda x: x["rec"], reverse=True)
for i, ent in enumerate(D_ENTRIES):
    is_rap = ent["key"].startswith("RAPID")
    ax_c.barh(
        i,
        ent["rec"],
        height=0.70,
        color=S._mix(ent["col"], "white", 0.06 if is_rap else 0.16),
        edgecolor=S.stroke_color(ent["col"], 0.42),
        lw=0.45,
        xerr=ent["sem"],
        error_kw=dict(lw=0.45, capsize=0.8, capthick=0.45, ecolor=S.stroke_color(ent["col"], 0.65)),
    )

ax_c.set_yticks(range(len(D_ENTRIES)))
ax_c.set_yticklabels([e["label"] for e in D_ENTRIES], fontsize=S.FS_TICK)
for tl, ent in zip(ax_c.get_yticklabels(), D_ENTRIES):
    tl.set_color(S.C_LABEL)
    if ent["key"].startswith("RAPID"):
        tl.set_fontweight("bold")
ax_c.set_ylim(len(D_ENTRIES) - 0.38, -0.62)
ax_c.set_xlim(0, 0.72)
ax_c.set_xticks([0, 0.2, 0.4, 0.6])
ax_c.tick_params(axis="x", labelsize=S.FS_TICK)
ax_c.tick_params(axis="y", length=0, pad=1.6)
ax_c.set_xlabel("Read-split 5%-FDR recall", fontsize=S.FS_AXIS)
S.panel_label(fig, ax_c, "c", dx=-0.160, dy=0.014)

# Panel d: Full-transcriptome read-split DE recall
FTX_DE_METHODS = [
    ("RAPID", "RAPID (Welch)", S.C_SELF),
    ("RAPID (MI-10 Wilcoxon)", "RAPID (Wilcoxon)", S.C_MLP),
    ("scVI (posterior draws)", "scVI (draws)", S.method_color("scVI-MI")),
    ("Raw (Welch)", "Raw (Welch)", S.C_RAW),
    ("Raw (Wilcoxon)", "Raw (Wilcoxon)", S.method_color("Raw + Scanpy Wilcoxon")),
    ("Sanity", "Sanity", S.method_color("Sanity")),
    ("MAGIC", "MAGIC", S.method_color("MAGIC")),
    ("scVI (mean)", "scVI (mean)", S.method_color("scVI")),
    ("DCA", "DCA", S.method_color("DCA")),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI")),
    ("ALRA", "ALRA", S.method_color("ALRA")),
    ("RECODE", "RECODE", S.method_color("RECODE")),
]
ax_d = ax_mm(146.0, 58.0, 31.0, 55.0)
ys_ftx = np.arange(len(FTX_DE_METHODS))
ftx_de_summary = {}
for i_f, (mk_f, lbl_f, col_f) in enumerate(FTX_DE_METHODS):
    sub_f = ftx[ftx["method"] == mk_f]
    r_all = float(sub_f["de_disjoint_rec_fdr05_Tq"].mean()) * 100.0
    r_nhvg = float(sub_f["de_disjoint_rec_fdr05_nonhvg"].mean()) * 100.0
    is_rap = mk_f.startswith("RAPID")
    ax_d.barh(
        i_f - 0.17,
        r_all,
        height=0.33,
        color=S._mix(col_f, "white", 0.05 if is_rap else 0.15),
        edgecolor=S.stroke_color(col_f, 0.45),
        lw=0.45,
        zorder=3,
    )
    ax_d.barh(
        i_f + 0.17,
        r_nhvg,
        height=0.33,
        color=S._mix(col_f, "white", 0.60),
        edgecolor=S.stroke_color(col_f, 0.35),
        lw=0.45,
        zorder=2.5,
    )
    ftx_de_summary[mk_f] = {"rec_fdr05_all_pct": round(r_all, 2), "rec_fdr05_nonhvg_pct": round(r_nhvg, 2)}

ax_d.set_yticks(ys_ftx)
ax_d.set_yticklabels([x[1] for x in FTX_DE_METHODS], fontsize=S.FS_TICK)
for tl, (mk_f, _, _) in zip(ax_d.get_yticklabels(), FTX_DE_METHODS):
    tl.set_color(S.C_LABEL)
    if mk_f.startswith("RAPID"):
        tl.set_fontweight("bold")
ax_d.invert_yaxis()
ax_d.tick_params(axis="y", length=0, pad=1.6)
ax_d.tick_params(axis="x", labelsize=S.FS_TICK)
ax_d.set_xlim(0.0, 27.5)
ax_d.set_xticks([0, 10, 20])
ax_d.set_xlabel("Read-split 5%-FDR recall (%)", fontsize=S.FS_AXIS)
leg_ftx = [
    Patch(facecolor=S._mix(S.C_RAW, "white", 0.06), edgecolor=S.stroke_color(S.C_RAW, 0.45), lw=0.45, label="All genes"),
    Patch(facecolor=S._mix(S.C_RAW, "white", 0.62), edgecolor=S.stroke_color(S.C_RAW, 0.35), lw=0.45, label="Non-HVGs"),
]
ax_d.legend(handles=leg_ftx, loc="lower right", fontsize=S.FS_TICK, frameon=False, handlelength=1.0)
S.panel_label(fig, ax_d, "d", dx=-0.130, dy=0.014)

# ==============================================================================
# Row 3 (e, f): End-to-end de novo Leiden DE (e); 4-donor PBMC 60k pseudobulk vs RAPID (f)
# ==============================================================================
SCVI_REF = "scVI-R0-zinb (Latent z, R0)"
ROWS_CLU_BASE = [
    ("Self-MLP+selfcalib", "RAPID (post. mean)", S.C_DICT, "o", True),
    ("Raw_Y", "Raw counts", S.C_RAW, "o", True),
    ("MAGIC", "MAGIC", S.method_color("MAGIC"), "o", True),
    ("SAVER-official-estimate", "SAVER", S.method_color("SAVER"), "o", True),
    ("DCA", "DCA", S.method_color("DCA"), "o", True),
    ("ALRA", "ALRA", S.method_color("ALRA"), "o", True),
    ("scVI-R0", "scVI (count)", S.method_color("scVI"), "o", True),
    ("RECODE", "RECODE", S.method_color("RECODE"), "o", True),
    ("AutoClass", "AutoClass", S.method_color("AutoClass"), "o", True),
    ("DeepImpute", "DeepImpute", S.method_color("DeepImpute"), "o", True),
    ("Sanity", "Sanity", S.method_color("Sanity"), "o", True),
    ("Sanity-MI", "Sanity (MI)", S.method_color("Sanity-MI"), "o", True),
    ("scImpute", "scImpute", S.method_color("scImpute"), "o", True),
    ("scFoundation", "scFoundation", S.method_color("scFoundation"), "o", True),
    ("scPRINT-native", "scPRINT", S.method_color("scPRINT"), "o", True),
    ("Self-MLP (Latent z, R0)", "RAPID (MLP latent)", S.C_SELF, "o", False),
    (SCVI_REF, "scVI latent", S.method_color("scVI"), "o", False),
    ("scVI-R0-nb (Latent z, R0)", "scVI latent (NB)", S.method_color("scVI"), "o", False),
]
ci_idx = ci.set_index(["p", "method"])
b10 = e2b[np.isclose(e2b.p, 0.10)]
cons_eval_v = (
    b10[b10.pipeline == "RAPID (Rubin Consensus -> Leiden + MI-10 Welch)"]
    .set_index("library")
    .reindex(D.LIBS)["ari_vs_eval_type"]
    .to_numpy()
)
_rng_clu = np.random.default_rng(42)
_cons_boots = np.mean(_rng_clu.choice(cons_eval_v, size=(10000, len(cons_eval_v)), replace=True), axis=1)
cons_mean = float(cons_eval_v.mean())
cons_lo, cons_hi = float(np.percentile(_cons_boots, 2.5)), float(np.percentile(_cons_boots, 97.5))

ROWS_CLU = [("RAPID_CONSENSUS", "RAPID (consensus)", S.C_SELF, "o", True)] + [
    r for r in ROWS_CLU_BASE if (0.1, r[0]) in ci_idx.index
]
clu_summary = {}
for m, lab, _, _, _ in ROWS_CLU:
    if m == "RAPID_CONSENSUS":
        m_v, lo_v, hi_v = cons_mean, cons_lo, cons_hi
    else:
        r = ci_idx.loc[(0.1, m)]
        m_v = float(r.primary_ari_vs_eval_type_mean)
        lo_v = float(r.primary_ari_vs_eval_type_ci_lo)
        hi_v = float(r.primary_ari_vs_eval_type_ci_hi)
    clu_summary[lab] = {"mean": round(m_v, 4), "ci_lo": round(lo_v, 4), "ci_hi": round(hi_v, 4)}

ax_e = ax_mm(11.5, 130.0, 76.5, 41.5)
E2B_PIPES = [
    ("RAPID (Rubin Consensus -> Leiden + MI-10 Welch)", "RAPID (consensus)", S.C_SELF, "o", True),
    ("RAPID (PostMean Count -> Leiden + MI-10 Welch)", "RAPID (posterior mean)", S.C_DICT, "o", False),
    ("Raw_Y (Scanpy Leiden + Wilcoxon)", "Raw Wilc.", S.method_color("Raw + Scanpy Wilcoxon"), "o", True),
    ("Raw_Y (Scanpy Leiden + Welch)", "Raw Welch", S.C_RAW, "o", True),
    ("Raw_Y (Scanpy Leiden + Hurdle-CDR)", "Raw Hurdle", S.method_color("Raw + Hurdle-CDR"), "o", True),
    ("scVI-R0 (Latent z -> Leiden + MI-10 Welch)", "scVI (MI)", S.method_color("scVI"), "o", False),
    ("scVI-R0 (Latent z -> Leiden + Native-DE)", "scVI native", S.method_color("scVI-Native-DE"), "o", True),
    ("SAVER (Estimate -> Leiden + SAVER-MI M=10)", "SAVER (MI)", S.method_color("SAVER-MI"), "o", True),
    ("scFoundation (Leiden + Welch)", "scFoundation", S.method_color("scFoundation"), "o", True),
    ("scPRINT (Leiden + Welch)", "scPRINT", S.method_color("scPRINT"), "o", True),
    ("Sanity (Mean -> Leiden + Sanity-MI M=10)", "Sanity (MI)", S.method_color("Sanity-MI"), "o", False),
    ("MAGIC (Leiden + Welch)", "MAGIC", S.method_color("MAGIC"), "o", True),
    ("DCA (Leiden + Welch)", "DCA", S.method_color("DCA"), "o", True),
    ("ALRA (Leiden + Welch)", "ALRA", S.method_color("ALRA"), "o", True),
    ("RECODE (Leiden + Welch)", "RECODE", S.method_color("RECODE"), "o", True),
    ("AutoClass (Leiden + Welch)", "AutoClass", S.method_color("AutoClass"), "o", True),
    ("DeepImpute (Leiden + Welch)", "DeepImpute", S.method_color("DeepImpute"), "o", True),
    ("scImpute (Leiden + Welch)", "scImpute", S.method_color("scImpute"), "o", True),
]
LABEL_E2B_POS = {
    "RAPID (consensus)": (0.715, 0.550, "center", "bottom"),
    "RAPID (posterior mean)": (0.555, 0.515, "right", "center"),
    "scVI (MI)": (0.560, 0.435, "right", "center"),
    "Raw Welch": (0.715, 0.410, "left", "center"),
    "scImpute": (0.535, 0.352, "right", "center"),
    "Raw Wilc.": (0.715, 0.315, "left", "center"),
    "MAGIC": (0.445, 0.285, "right", "center"),
    "SAVER (MI)": (0.690, 0.250, "left", "center"),
    "ALRA": (0.690, 0.188, "left", "center"),
    "scFoundation": (0.680, 0.115, "left", "center"),
    "Sanity (MI)": (0.352, 0.118, "center", "bottom"),
}
denovo_summary = {}
for p_key, lbl, col_, mk_, fill_ in E2B_PIPES:
    sub_b = b10[b10.pipeline == p_key]
    if len(sub_b) == 0:
        continue
    xm, xse = float(sub_b.ari_vs_full_leiden.mean()), float(sub_b.ari_vs_full_leiden.sem())
    ym, yse = float(sub_b.disjoint_rec_fdr05_Tq.mean()), float(sub_b.disjoint_rec_fdr05_Tq.sem())
    denovo_summary[lbl] = {"ari_mean": round(xm, 4), "disjoint_rec_fdr05_mean": round(ym, 4)}
    is_cons = p_key == "RAPID (Rubin Consensus -> Leiden + MI-10 Welch)"
    S.crosshair(
        ax_e,
        xm,
        ym,
        xse,
        yse,
        col_,
        s=24 if is_cons else (17 if p_key.startswith("RAPID") else 12),
        marker=mk_,
        filled=fill_,
        z=5 if is_cons else (4 if p_key.startswith("RAPID") else 3),
    )
    if lbl in LABEL_E2B_POS:
        tx_f, ty_f, ha_f, va_f = LABEL_E2B_POS[lbl]
        ax_e.annotate(
            lbl,
            xy=(xm, ym),
            xytext=(tx_f, ty_f),
            fontsize=S.FS_TICK,
            ha=ha_f,
            va=va_f,
            color=S.C_LABEL,
            fontweight="bold" if p_key.startswith("RAPID") else "normal",
            arrowprops=dict(arrowstyle="-", color=S.C_REF, lw=0.34, shrinkA=1.0, shrinkB=2.2),
            zorder=7,
        )
ax_e.set_xlim(0.28, 0.85)
ax_e.set_ylim(-0.02, 0.60)
ax_e.tick_params(labelsize=S.FS_TICK)
ax_e.set_xlabel("De novo Leiden ARI vs full depth", fontsize=S.FS_AXIS)
ax_e.set_ylabel("Read-split 5%-FDR recall", fontsize=S.FS_AXIS)
S.panel_label(fig, ax_e, "e", dx=-0.052, dy=0.014)

# Preserve scFoundation target-count audit summary in JSON ledger
SCF_MODES = [
    ("RAPID", "RAPID", S.C_SELF),
    ("Raw + Welch t", "Raw Welch", S.C_RAW),
    ("SAVER-MI (M=10)", "SAVER (MI)", S.method_color("SAVER-MI")),
    ("Raw + Scanpy Wilcoxon", "Raw Wilc.", S.method_color("Raw + Scanpy Wilcoxon")),
    ("scFoundation (f_oracle)", "scF ($f_{\\mathrm{full}}$)", S.method_color("scFoundation (f_oracle)")),
    ("scFoundation (f_est)", "scF ($f_{\\mathrm{est}}$)", S.method_color("scFoundation (f_est)")),
    ("scFoundation (t4)", "scF (t4)", S.method_color("scFoundation (t4)")),
    ("scFoundation (f = 1/p)", "scF (10× fold)", S.method_color("scFoundation (f = 1/p)")),
]
scf10 = scf_scale[np.isclose(scf_scale.p, 0.10)]
scf_summary = {}
for m_key, _, _ in SCF_MODES:
    if (scf10.method == m_key).any():
        sub_s = scf10[scf10.method == m_key]
        scf_summary[m_key] = {
            "disj_rec_fdr05": round(float(sub_s.disj_rec_fdr05_Tq.mean()), 4),
            "disj_emp_fdr_pct": round(float(sub_s.disj_emp_fdr_Tq.mean() * 100), 2),
        }

# Panel f: PBMC 60k 4-donor pseudobulk vs single-cell RAPID across common and rare states
ax_f = ax_mm(109.0, 130.0, 68.0, 41.5)
pb10 = e1_pb[e1_pb.regime == "Standard_Depth_p0.1"].copy()
PB_METHODS = [
    ("Pseudobulk edgeR-QLF (4 donors)", "Pseudobulk edgeR", "#A89078"),
    ("Raw + Scanpy Wilcoxon", "Single-cell Raw Wilc.", S.C_RAW),
    ("RAPID (MI-10 Welch)", "Single-cell RAPID", S.C_SELF),
]


def _match_pb_row(df_s, target_m):
    if (df_s.method == target_m).any():
        return df_s[df_s.method == target_m].iloc[0]
    prefix = target_m.split(" (")[0].split(" + ")[0]
    return df_s[df_s.method.str.contains(prefix, regex=False, na=False)].iloc[0]


STRATA = [("Common (>=5% cells)", "Common (≥5% cells)"), ("Rare (<5% cells)", "Rare (<5% cells)")]
bw_pb = 0.23
pb60k_summary = {}
for s_i, (st_key, _) in enumerate(STRATA):
    sub_s = pb10[pb10.abundance_stratum == st_key]
    for m_i, (m_k, _, c_m) in enumerate(PB_METHODS):
        r_pb = _match_pb_row(sub_s, m_k)
        v_pb = float(r_pb.rec_fdr05_Tq)
        pb60k_summary[f"{st_key}|{m_k}"] = round(v_pb, 4)
        xx = s_i + (m_i - 1) * bw_pb
        ax_f.bar(
            xx,
            v_pb,
            width=bw_pb * 0.86,
            color=S._mix(c_m, "white", 0.08),
            edgecolor=S.stroke_color(c_m, 0.42),
            lw=0.45,
        )
ax_f.set_xticks([0, 1])
ax_f.set_xticklabels([lbl for _, lbl in STRATA], fontsize=S.FS_TICK)
ax_f.set_xlim(-0.55, 1.55)
ax_f.set_ylim(0, 1.18)
ax_f.set_yticks([0, 0.5, 1.0])
ax_f.spines["left"].set_bounds(0, 1.0)
ax_f.tick_params(axis="y", labelsize=S.FS_TICK)
ax_f.set_xlabel("Cell abundance (4-donor PBMC 60k)", fontsize=S.FS_AXIS)
ax_f.set_ylabel("Read-split 5%-FDR recall", fontsize=S.FS_AXIS)
lg_f = ax_f.legend(
    handles=[S.box_handle(c_m, m_l) for _, m_l, c_m in PB_METHODS],
    loc="upper right",
    bbox_to_anchor=(1.00, 1.03),
    fontsize=S.FS_TICK,
    frameon=False,
    handlelength=0.90,
    handletextpad=0.30,
    labelspacing=0.25,
)
for t_ in lg_f.get_texts():
    t_.set_color(S.C_LABEL)
    if S.is_rapid(t_.get_text()):
        t_.set_fontweight("bold")
S.panel_label(fig, ax_f, "f", dx=-0.058, dy=0.014)

S.save(fig, os.path.join(D.OUT, "EDFig4"))

readsplit_4a_summary = {}
for p_v in (0.50, 0.25, 0.10):
    sub_p = cd[np.isclose(cd.p, p_v)]
    readsplit_4a_summary[str(p_v)] = {
        disp(m_k): {
            sc_k: round(float(sub_p[(sub_p.method == m_k) & (sub_p.scope == sc_k)]["rec_fdr05_Tq"].iloc[0]), 4)
            for sc_k in ["All_8_Libraries", "Available_Libraries", "Common_Human"]
        }
        for m_k in order
    }

D.record("edfig4", {
    "panels": ["a", "b", "c", "d", "e", "f"],
    "readsplit_de_all3depths_8lib": readsplit_4a_summary,
    "rubin_mi_fdr_calibration": {
        "means_pct": {f"{p}_{a}": float(v * 100) for (p, a), v in abl.groupby(["p", "arm"]).de_nominal_fdr_Tq.mean().items()},
        "tests": g_tests_c,
    },
    "wilcoxon_mi_exact_8lib_p010": {
        m: {
            "disjoint_truth_rec_fdr05": round(float(w10[w10["method"] == m]["disjoint_truth_rec_fdr05_Tq"].mean()), 4),
            "disjoint_truth_fdr_q05": round(float(w10[w10["method"] == m]["disjoint_truth_fdr_q05"].mean()), 4),
            "g5_depth_fp_total_mean": round(float(w10[w10["method"] == m]["g5_depth_fp_total_q05"].mean()), 3),
        }
        for m in w10["method"].unique()
    },
    "fair_de_27_workflows_p010": {e["label"]: {"rec_fdr05": round(e["rec"], 4), "nom_fdr_pct": round(e["fdr"], 2)} for e in D_ENTRIES},
    "full_transcriptome_de": ftx_de_summary,
    "clustering_ari_vs_celltypes_p010": clu_summary,
    "denovo_leiden_de_p010": denovo_summary,
    "scfoundation_target_counts_6human": scf_summary,
    "pbmc60k_4donor_pseudobulk": pb60k_summary,
})
print("done EDFig4")
