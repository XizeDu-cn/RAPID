"""Gene-level long-read panels. All positions are mm from top left."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from scipy.stats import gaussian_kde
import rapid_style as S
import rapid_data as D

root = Path(D.NUM_DIR)
master, base, detail, points = [
    root / ("v1_lr_gene_" + f)
    for f in (
        "master_results.json",
        "plotdata.npz",
        "plotdata_extra.json",
        "plotdata_extra.npz",
    )
]
data = json.loads(master.read_text())
extra = json.loads(detail.read_text())
z = np.load(base)
zp = np.load(points)
cohorts = {"pb": data["pacbio_pbmc_2cell"], "ont": data["ont_r10_2flowcell"]}
platform = {"pb": "PacBio Revio", "ont": "ONT R10.4.1"}
bench = {"pb": "PacBio_Revio", "ont": "ONT_PromethION"}
selected = {"pb": "20pctA_to_AB", "ont": "A_to_AB"}
blue, grey, red, ink = S.C_SELF, S.C_RAW, "#C25141", S.C_LABEL
glob = "RAPID (global r_bar)"


def source():
    return dict(
        rendered_utc=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable, sys.argv[0]],
        sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (master, base, detail, points, Path(__file__), Path(sys.argv[0]))
        },
    )


def txt(fig, x, y, s, fs=S.FS_ANNOT, b=False, ha="center", **kw):
    return fig.text(
        x / 180,
        1 - y / (fig.get_figheight() * 25.4),
        s,
        ha=ha,
        va="center",
        color=ink,
        fontsize=fs,
        fontweight="bold" if b else "normal",
        **kw,
    )


def letter(fig, x, y, s):
    txt(fig, x, y, s, S.FS_PANEL, b=True, ha="left")


def key(fig, x, y, items, cols=None, **kw):
    return fig.legend(
        handles=items,
        loc="center",
        bbox_to_anchor=(x / 180, 1 - y / (fig.get_figheight() * 25.4)),
        ncol=cols or len(items),
        frameon=False,
        borderpad=0,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=0.9,
        **kw,
    )


def line(s, col, m="", ls="-", lw=1):
    return Line2D([], [], color=col, marker=m, ms=3.2, ls=ls, lw=lw, label=s)


GENE_LABELS = [
    ("JUNB", "TF", 1.14, 55),
    ("ZBTB32", "TF", 1.48, 9),
    ("EPHA2", "LR", 2.55, 11),
    ("THBS1", "LR", 1.63, 77),
    ("AIRE", "TF", 2.32, 86),
    ("CX3CR1", "LR", 3.27, 72),
]


def anova(ax):
    vals = cohorts["pb"]["anova"]
    ax.axvline(7.55, ls=(0, (3, 2)), lw=0.6, c="#A4B1BC")
    for i, (nm, col) in enumerate(
        zip(("sub_25pct", "sub_10pct", "physical_A_to_AB"), (S.C_DICT, S.C_SELF, blue))
    ):
        r = vals[nm]
        x = 7.98 + i * 0.45
        ax.bar(
            x,
            100 * r["eta2_gene"],
            0.35,
            color=col,
            ec=S.stroke_color(col),
            lw=0.45,
            label="Gene (Cell 1 → 1 + 2)" if i == 2 else None,
        )
        ax.bar(
            x,
            100 * r["eta2_cell_type"],
            0.35,
            bottom=100 * r["eta2_gene"],
            color=red,
            ec=red,
            lw=0.45,
        )
    return {k: vals[k] for k in ("sub_25pct", "sub_10pct", "physical_A_to_AB")}


def mechanism(fig, ax, atlas, cmap):
    letter(fig, 3, 169, "f")
    letter(fig, 92, 169, "g")
    txt(fig, 49, 169, "PacBio Revio (25% reads)", 6.5)
    txt(fig, 139, 169, "PacBio Revio (SMRT Cell 1 → Cell 2)", S.FS_TITLE)
    a = ax(14, 177, 72, 41)
    x = z["pb_sub_25pct_rpu"]
    y = 100 * z["pb_sub_25pct_emp_rg"]
    names = zp["pb_names"]
    assert len(x) == len(y) == len(names) == 14751
    a.hexbin(
        x,
        y,
        xscale="log",
        gridsize=(47, 26),
        bins="log",
        mincnt=1,
        cmap=cmap,
        lw=0.12,
        edgecolors="face",
    )
    a.axhline(25, c=red, ls=(0, (3, 2)), lw=0.8)
    med = np.array(
        [[np.median(x[g]), np.median(y[g])] for g in np.array_split(np.argsort(x), 30)]
    )
    a.plot(*med.T, c="white", lw=2, zorder=4)
    a.plot(*med.T, c=ink, lw=1, zorder=4)
    rec = dict(n=len(x), trend_medians=med.tolist(), highlights={})
    human = atlas[atlas.species == "human"]
    handles = []
    for tag, col, label in [
        ("TF", "#D16B38", "TF"),
        ("LR", "#7A4D8B", "Ligand–receptor"),
    ]:
        mask = np.isin(names, human.loc[human["is_" + tag], "gene"].unique())
        rec[tag] = int(mask.sum())
        a.scatter(x[mask], y[mask], c=col, s=3, alpha=0.37, linewidths=0, zorder=3)
        handles.append(line(label, col, "o", ""))
    for name, tag, xx, yy in GENE_LABELS:
        (i,) = np.flatnonzero(names == name)
        assert name in set(human.loc[human["is_" + tag], "gene"])
        col = "#D16B38" if tag == "TF" else "#7A4D8B"
        a.scatter(x[i], y[i], s=13, c=col, ec="white", lw=0.35, zorder=6)
        a.annotate(
            name,
            (x[i], y[i]),
            (xx, yy),
            fontsize=S.FS_ANNOT,
            fontstyle="italic",
            color=ink,
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="-", color=S.C_REF, lw=0.45, shrinkA=1, shrinkB=2),
            zorder=7,
        )
        rec["highlights"][name] = [tag, float(x[i]), float(y[i])]
    key(
        fig,
        49,
        174,
        handles + [line("Median", ink), line("Linear depth", red, ls="--")],
    )
    a.set(
        xlim=(1, 3.75),
        ylim=(0, 102),
        yticks=[0, 25, 50, 75, 100],
        xlabel="Mean reads per UMI",
        ylabel="Empirical UMI retention (%)",
    )
    ticks = [1, 1.25, 1.5, 2, 2.5, 3, 3.5]
    a.set_xticks(ticks, labels=list(map(str, ticks)))
    a.xaxis.set_minor_locator(NullLocator())
    pb = cohorts["pb"]
    surv = pb["eq10_survival"]
    k = np.arange(5)
    n, obs, pred = [
        np.array([v[f] for v in surv.values()]) for f in ("n_umis", "emp", "pred")
    ]
    ref = 100 * pb["reads_B"] / (pb["reads_A"] + pb["reads_B"])
    b = ax(103, 177, 72, 41)
    b.set(xlim=(-0.25, 4.25), ylim=(38, 92), yticks=[40, 60, 80],
          xlabel="SMRT Cell 1 reads per UMI, k", ylabel="SMRT Cell 2 re-detection (%)")
    b.set_xticks(k, labels=list(surv))
    b.axhline(ref, c=S.C_RAW, ls="--", lw=0.75, label="Uniform read")
    for v, col, label in [(obs, S.C_TRUTH, "Observed"), (pred, S.C_SELF, "RAPID (Eq. 10)")]:
        b.plot(k, v * 100, "o-", color=col, ms=3.1, lw=1.15, label=label)
    b.legend(loc="lower right", ncol=3, columnspacing=0.85, handletextpad=0.4,
             borderpad=0.5, frameon=False)


    return dict(
        f=rec,
        g=dict(
            strata=surv,
            n=int(n.sum()),
            uniform_pct=ref,
            error_pred_minus_obs_pp=((pred - obs) * 100).tolist(),
        ),
    )


def save_print(fig, name, math_labels=None):
    """Keep subscripts at 5.5 pt without resizing math in locked panels."""
    from matplotlib import _mathtext
    from matplotlib.mathtext import MathTextParser

    original_parse = _mathtext.Parser.parse
    def parse(parser, string, fonts, fontsize, dpi):
        factor = _mathtext.SHRINK_FACTOR
        try:
            if math_labels is None or string in math_labels:
                _mathtext.SHRINK_FACTOR = S.FS_TICK / fontsize
            return original_parse(parser, string, fonts, fontsize, dpi)
        finally:
            _mathtext.SHRINK_FACTOR = factor

    MathTextParser._parse_cached.cache_clear()
    _mathtext.Parser.parse = parse
    try:
        S.save(fig, str(Path(D.OUT) / name))
    finally:
        _mathtext.Parser.parse = original_parse
        MathTextParser._parse_cached.cache_clear()
    finish(name)


LOW_RG = r"Q1 low-$r_{\hspace{0.08}g}$"
SCALE_LABEL = r"$y/\hspace{0.08}r_{\hspace{0.08}g}$ scaling"
ABLATION_GROUPS = [f"{p} ({t})" for p in ["PacBio", "ONT"] for t in ["All HVGs", LOW_RG]]


def gene_scores(p, methods, q1=False):
    """Normalize each gene by the Raw mean of this platform and stratum."""
    prefix = f"{p}_{selected[p]}_"
    rg = z[prefix + "rg"]
    assert rg.shape == (2000,) and np.isfinite(rg).all()
    keep = rg <= np.quantile(rg, 0.25) if q1 else np.ones(rg.shape, dtype=bool)
    n = int(keep.sum())
    assert n == (500 if q1 else 2000)
    denom = float(z[prefix + "delta_pg_Raw"][keep].mean(dtype=float))
    rows = cohorts[p]["resequencing_tasks"][selected[p]]["methods"]
    metric = "norm_delta_q1_low_rg" if q1 else "norm_delta_crps"
    stats = {}
    for m in methods:
        values = z[prefix + "delta_pg_" + m][keep].astype(float) / denom
        assert np.isfinite(values).all() and np.isclose(values.mean(), rows[m][metric])
        stats[m] = dict(mean=values.mean(), sem=values.std(ddof=1) / np.sqrt(n))
    return dict(task=selected[p], n_genes=n, raw_mean=denom, methods=stats)


def crps_bars(a, groups, series, labels):
    span = 0.80
    step = span / len(series)
    for j, (m, label, col) in enumerate(series):
        xs = np.arange(len(groups)) + (j - (len(series) - 1) / 2) * step
        vals = [g["methods"][m] for g in groups]
        a.bar(xs, [v["mean"] for v in vals], width=step * 0.90, label=label,
              color=col, edgecolor=S.stroke_color(col), lw=0.45,
              yerr=[v["sem"] for v in vals],
              error_kw=dict(ecolor=ink, elinewidth=0.5, capsize=1.2, capthick=0.5))
    a.axhline(1.0, color=S.C_REF, ls=(0, (3, 2)), lw=0.6)
    a.text(len(groups) - 0.48, 0.96, "Raw", va="top", ha="right", fontsize=S.FS_ANNOT)
    a.set(xlim=(-0.55, len(groups) - 0.45), ylim=(0, 1.08),
          yticks=[0, 0.5, 1], ylabel="Normalized new-UMI CRPS")
    a.set_xticks(range(len(groups)), labels=labels)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=len(series),
             handlelength=0.85, handletextpad=0.3, borderpad=0, columnspacing=0.8)


def ablation(fig, ax):
    letter(fig, 2.6, 124, "e")
    series = [
        ("RAPID", "RAPID", blue),
        (glob, r"RAPID (global $\bar{r}$)", "#5C8A9E"),
        ("SAVER (draws)", "SAVER (MI)", S.method_color("SAVER-MI")),
        ("scVI (draws)", "scVI (MI)", S.method_color("scVI-MI")),
        ("SAVER", "SAVER", S.method_color("SAVER")),
        ("y/r_g scaling", SCALE_LABEL, "#C97A53"),
    ]
    methods = [s[0] for s in series]
    out = {p: {name: gene_scores(p, methods, q1) for name, q1 in
               [("all", False), ("q1_low_rg", True)]} for p in platform}
    groups = [g for strata in out.values() for g in strata.values()]
    a = ax(13.5, 128, 163, 41)
    crps_bars(a, groups, series, ABLATION_GROUPS)
    return out


ZERO_LABEL = r"Predicted gene $\hspace{0.05}\pi_{\hspace{0.08}0}$"


def validation(fig, ax):
    out = dict(h={}, i={}, j={}, LongBench_protocol=(
        "10% UMIs, cluster-macro BH scan against sign-matched Illumina markers; "
        "points at q < 0.05 for RAPID and raw."))
    letter(fig, 3, 183, "h")
    letter(fig, 63, 183, "i")
    letter(fig, 109, 183, "j")
    methods = ["RAPID", "SAVER", "DCA", "scVI", "MAGIC"]
    out["h"] = {p: gene_scores(p, methods) for p in platform}
    a = ax(13.5, 190, 46.5, 30)
    crps_bars(a, list(out["h"].values()), [(m, m, S.method_color(m)) for m in methods],
              list(platform.values()))

    a = ax(74, 190, 30, 30)
    a.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal",
          xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], ylabel="Observed zero fraction")
    a.set_xlabel(ZERO_LABEL, labelpad=3.5)
    a.plot([0, 1], [0, 1], ls="--", lw=0.6, color=S.C_REF)
    for p, m, label, col, ls, lw in [
        ("pb", "scVI", "scVI", S.method_color("scVI"), "--", 0.85),
        ("pb", "MAGIC", "MAGIC", S.method_color("MAGIC"), ":", 1.0),
        ("pb", "SAVER", "SAVER", S.method_color("SAVER"), "-.", 0.85),
        ("ont", "RAPID", "RAPID (ONT)", S.C_DICT, "--", 1.25),
        ("pb", "RAPID", "RAPID (PacBio)", S.C_SELF, "-", 1.4),
    ]:
        rows = cohorts[p]["resequencing_tasks"]["A_to_AB"]["methods"]
        v = rows[m]["pi0_calib"]["shallow_zero"]
        out["i"].setdefault(p, {})[m] = v
        ok = np.asarray(v["bin_counts"]) > 0
        x, y = [np.asarray(v[f], float)[ok] for f in ("pred_bins", "true_bins")]
        a.plot(x, y, color=col, lw=lw, ls=ls, label=label, zorder=4 if p == "ont" else 3)
    a.legend(loc="lower right", frameon=False, handlelength=1.25, handletextpad=0.35,
             labelspacing=0.35, borderpad=0.25, alignment="right", markerfirst=False)

    core = {"Full long-read": ink, "RAPID": blue, "Raw": S.C_RAW,
            **{m: S.method_color(m) for m in ["DCA", "MAGIC", "SAVER"]}}
    other = ["ALRA", "scVI", "scVI (MI)", "SAVER (MI)"]
    def style(m):
        return dict(color=core.get(m, S.C_BG_LINE),
                    lw={"RAPID": 1.35, "Raw": 0.95, "Full long-read": 0.9}.get(
                        m, 0.75 if m in core else 0.5),
                    ls="--" if m in ("Full long-read", "Raw") else "-")
    handles = [Line2D([], [], label="10% raw" if m == "Raw" else m, **style(m))
               for m in [*core, "Other baselines"]]
    handles.append(line("q < 0.05", ink, "o", ""))
    key(fig, 146, 184.2, handles, 4, labelspacing=0.55)
    for j, p in enumerate(platform):
        a = ax(119 + j * 31, 192, 26.5, 28)
        a.set(xlim=(0, 50), ylim=(0, 105), xticks=[0, 25, 50], yticks=[0, 50, 100])
        a.set_title(["PacBio (10%)", "ONT (10%)"][j], color=ink)
        if j:
            a.tick_params(labelleft=False)
        else:
            a.set_ylabel("Illumina marker recall (%)")
        coords = {}
        for m in [*other, "DCA", "MAGIC", "SAVER", "Full long-read", "Raw", "RAPID"]:
            s = "lb_" + bench[p] + "__" + m
            path = zp[s + "__curve"][:, 1:] * 100
            q = np.array(extra[s]["q05"]) * 100
            assert np.isclose(path, q).all(1).any()
            coords[m] = dict(q05_FDP_recall_pct=q.tolist(), vertices=len(path))
            a.plot(*path.T, **style(m))
            if m in ["Raw", "RAPID"]:
                a.scatter(*q, s=17, c=core[m], ec="white", lw=0.35, zorder=6)
        out["j"][p] = dict(methods=coords, threshold="BH q < 0.05")
    txt(fig, 147.75, 226, "Realized FDP (%)", S.FS_AXIS)
    return out


def orthogonal(fig, ax):
    letter(fig, 4, 172, "g")
    txt(fig, 48, 172, "PacBio Revio (20% Cell 1 vs Cell 2)", S.FS_TITLE)
    leak = cohorts["pb"]["resequencing_tasks"]["20pctA_to_AB"]["leakage_by_marker"]
    markers = ["MS4A1", "CD79A", "CD14", "FCGR3A", "GNLY", "NKG7", "CD3D"]
    methods = ["Raw", "RAPID", glob, "ALRA", "SAVER", "DCA", "scVI"]
    mat = np.array([[leak[m][k] for k in markers] for m in methods])
    out = dict(g={m: dict(markers=leak[m], mean=float(mat[i].mean()))
                  for i, m in enumerate(methods)}, h={})
    a = ax(21.5, 184, 43, 29)
    heat = a.imshow(mat, aspect="auto", cmap=S.CMAP_EXPR, interpolation="nearest",
                    norm=colors.PowerNorm(0.5, vmin=0, vmax=2.2))
    a.set_yticks(range(7), labels=[r"RAPID (global $\bar{r}$)" if m == glob else m for m in methods])
    a.set_xticks(range(7), labels=markers, fontstyle="italic", rotation=68,
                 rotation_mode="anchor", ha="left")
    a.tick_params(axis="x", top=True, labeltop=True, labelbottom=False, pad=2)
    a.tick_params(length=0)
    a.spines[:].set_visible(False)
    cax = ax(21.5, 216, 19, 1.4)
    cb = fig.colorbar(heat, cax=cax, orientation="horizontal", ticks=[0, 0.5, 2])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.3, pad=1)
    txt(fig, 43, 217, "Leakage (CP10k)", S.FS_AXIS, ha="left")
    b = ax(68, 184, 18.5, 29)
    b.barh(range(7), mat.mean(1), height=0.66,
           color=[grey, blue, "#5C8A9E", *map(S.method_color, methods[3:])])
    b.set(ylim=(6.5, -0.5), xlim=(0, 0.9), yticks=[], xticks=[0, 0.4, 0.8],
          xlabel="Mean leakage (CP10k)")

    from addon_panels import null_and_budget
    out["h"] = null_and_budget(fig, ax)
    return out


def finish(name):
    # The PowerPoint overview embeds the original Arial programs with display names.
    # Use the verified PostScript name of each program in the PDF font dictionaries.
    import pymupdf, io
    from fontTools.ttLib import TTFont

    path = Path(D.OUT) / (name + ".pdf")
    with pymupdf.open(path) as doc:
        page = doc[0]
        for xref, _, _, family, *_ in page.get_fonts():
            if family not in ["Arial Regular", "Arial Bold", "Arial Italic"]:
                continue
            face = TTFont(io.BytesIO(doc.extract_font(xref)[3]))
            ps = face["name"].getDebugName(6)
            assert ps in ["ArialMT", "Arial-BoldMT", "Arial-ItalicMT"]
            doc.xref_set_key(xref, "BaseFont", "/" + ps)
        box = page.mediabox
        box.x1 = 180 * 72 / 25.4
        page.set_mediabox(box)
        doc.save(path.with_suffix(".new.pdf"), deflate=True)
    path.with_suffix(".new.pdf").replace(path)
