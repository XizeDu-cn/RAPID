"""A100 V1 paired-chip and orthogonal reference panels in publication coordinates."""

from pathlib import Path
import hashlib, json
from functools import lru_cache
import numpy as np
import matplotlib as mpl
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde
import rapid_style as S
import rapid_data as D
from astra_panels import txt, letter, line, key, platform, glob

INK = S.C_LABEL
styles = {
    "RAPID": (S.C_SELF, "-"),
    "Global ZTNB": (S.method_color("NB-Lib"), "-."),
    "Good-Turing": (S.method_color("Good-Turing"), "--"),
    "Linear": (S.C_RAW, ":"),
}
methods = list(styles)

LR_STEPS = [
    (p, orig, t)
    for p in platform
    for orig, tlist in [("20", ["50", "100", "150", "200"]), ("50", ["200"]), ("100", ["150", "200"])]
    for t in tlist
]


def label(m):
    return m.replace("Good-Turing", "Good–Turing")


@lru_cache(None)
def load():
    stem = Path(D.NUM_DIR) / "v1_lr_gene_killer_addons"
    js = stem.with_suffix(".json")
    npz = stem.with_suffix(".npz")
    d = json.loads(js.read_text())
    sha = {
        q.name: hashlib.sha256(q.read_bytes()).hexdigest()
        for q in [js, npz, Path(__file__)]
    }
    assert d["npz_sha256"] == sha[npz.name]
    return d, np.load(npz), sha


def budget(metric="genes"):
    d = load()[0]["A"]
    out = {}
    for m in methods:
        values = [
            float(d[f"{p}_{orig}"]["targets"][t]["nominal"][m][metric]["cell_mape_pct"])
            for p, orig, t in LR_STEPS
        ]
        assert min(values) > 0
        out[m] = dict(
            values_pct=values,
            median_pct=float(np.median(values)),
            mean_pct=float(np.mean(values)),
            n_steps=len(values),
        )
    return out


def null_and_budget(fig, ax):
    """EDFig. 7h: Low-budget 3% LongBench (PacBio Revio + ONT R10.4.1) clustering ARI & DE Pareto vs Illumina NovaSeq."""
    d, _, sha = load()
    lb = d["B2"]
    raw_methods = [
        ("RAPID (count-only)", "RAPID", S.C_SELF, True),
        ("DCA", "DCA", S.method_color("DCA"), True),
        ("ALRA", "ALRA", S.method_color("ALRA"), True),
        ("scVI (MI)", "scVI (MI)", S.method_color("scVI-MI"), False),
        ("scVI", "scVI", S.method_color("scVI"), True),
        ("SAVER", "SAVER", S.method_color("SAVER"), True),
        ("SAVER (MI)", "SAVER (MI)", S.method_color("SAVER-MI"), False),
        ("MAGIC", "MAGIC", S.method_color("MAGIC"), True),
        ("Raw", "Raw", S.C_RAW, True),
    ]
    # Sort top-to-bottom by mean ARI across PacBio and ONT
    ari_rows = []
    for mk, mlab, mcol, mfill in raw_methods:
        ari_pb = float(lb["pb"]["methods"][mk]["ari"])
        ari_ont = float(lb["ont"]["methods"][mk]["ari"])
        rec_mean = float(np.mean([lb[p]["methods"][mk]["recall_pct"] for p in ("pb", "ont")]))
        fdp_mean = float(np.mean([lb[p]["methods"][mk]["fdp_pct"] for p in ("pb", "ont")]))
        lfc_mean = float(np.mean([lb[p]["methods"][mk]["lfc_r"] for p in ("pb", "ont")]))
        ari_rows.append((mk, mlab, mcol, mfill, 0.5 * (ari_pb + ari_ont), ari_pb, ari_ont, rec_mean, fdp_mean, lfc_mean))
    ari_rows.sort(key=lambda r: -r[4])

    letter(fig, 90, 172, "h")
    txt(fig, 134, 172, "LongBench (3% depth vs Illumina NovaSeq)", S.FS_TITLE)
    key(
        fig,
        120.5,
        179.2,
        [
            Line2D([], [], marker="o", ls="none", ms=3.2, mfc="#4E5965", mec="white", mew=0.35, label="PacBio"),
            Line2D([], [], marker="D", ls="none", ms=3.2, mfc="#C88A3B", mec="white", mew=0.35, label="ONT"),
        ],
    )

    # Left subpanel: Clustering recovery (ARI vs Illumina)
    a = ax(106.5, 184, 28.0, 29.0)
    ys = np.arange(len(ari_rows))
    for yi, (mk, mlab, mcol, mfill, ari_m, ari_pb, ari_ont, *_) in enumerate(ari_rows):
        is_r = (mlab == "RAPID")
        a.barh(
            yi, ari_m, height=0.64,
            color=S.C_SELF if is_r else "#D5DCE2",
            edgecolor=S.stroke_color(S.C_SELF, 0.42) if is_r else "#8C959F",
            lw=0.45, zorder=2,
        )
        a.scatter([ari_pb], [yi - 0.14], s=11, marker="o", color=S.C_SELF if is_r else "#4E5965",
                  edgecolor="white", lw=0.35, zorder=4)
        a.scatter([ari_ont], [yi + 0.14], s=11, marker="D", color="#C88A3B",
                  edgecolor="white", lw=0.35, zorder=4)
    a.set_yticks(ys, labels=[r[1] for r in ari_rows])
    for tl, r in zip(a.get_yticklabels(), ari_rows):
        tl.set_color(INK)
        if r[1] == "RAPID":
            tl.set_fontweight("bold")
    a.set_ylim(len(ari_rows) - 0.4, -0.6)
    a.set_xlim(0.45, 0.84)
    a.set_xticks([0.5, 0.65, 0.8])
    a.tick_params(axis="x", labelsize=S.FS_TICK)
    a.tick_params(axis="y", length=0, pad=2)
    a.set_xlabel("Clustering ARI vs Illumina", fontsize=S.FS_AXIS)

    # Right subpanel: DE Recall (5% FDR) vs Realized FDP (q < 0.05) Pareto scatter
    b = ax(146.5, 184, 30.5, 29.0)
    manual_pos = {
        "RAPID": (26.5, 31.4, "center"),
        "DCA": (38.2, 32.0, "right"),
        "scVI": (42.8, 27.6, "left"),
        "MAGIC": (38.3, 22.8, "right"),
        "SAVER": (48.4, 15.6, "center"),
        "Raw": (31.6, 17.8, "right"),
        "ALRA": (41.4, 10.8, "center"),
        "scVI (MI)": (22.2, 10.6, "center"),
        "SAVER (MI)": (33.0, 6.2, "right"),
    }
    for mk, mlab, mcol, mfill, _, _, _, rec_m, fdp_m, _ in ari_rows:
        is_r = (mlab == "RAPID")
        b.scatter(
            [fdp_m], [rec_m],
            s=26 if is_r else 14,
            marker="o",
            color=mcol if mfill else "white",
            edgecolor=S.stroke_color(mcol, 0.45) if mfill else mcol,
            lw=0.55 if mfill else 0.85,
            zorder=6 if is_r else 4,
        )
        tx, ty, tha = manual_pos[mlab]
        dx_line = -0.8 if tha == "left" else (0.8 if tha == "right" else 0.0)
        dy_line = -1.1 if ty > rec_m + 1.2 else (1.1 if ty < rec_m - 1.2 else 0.0)
        b.plot([fdp_m, tx + dx_line], [rec_m, ty + dy_line], color="#9AA3AD", lw=0.30, zorder=2)
        b.text(
            tx, ty, mlab,
            fontsize=S.FS_TICK, ha=tha, va="center", color=INK,
            fontweight="bold" if is_r else "normal",
        )
    b.set_xlim(15, 53)
    b.set_ylim(3, 35)
    b.set_xticks([20, 35, 50])
    b.set_yticks([10, 20, 30])
    b.tick_params(labelsize=S.FS_TICK)
    b.set_xlabel("Realized FDP at q < 0.05 (%)", fontsize=S.FS_AXIS)
    b.set_ylabel("5%-FDR marker recall (%)", fontsize=S.FS_AXIS)

    return dict(
        sha256=sha,
        longbench_3pct_summary={
            r[1]: dict(
                ari_mean=round(r[4], 4),
                ari_pacbio=round(r[5], 4),
                ari_ont=round(r[6], 4),
                recall_5fdr_mean_pct=round(r[7], 2),
                fdp_q05_mean_pct=round(r[8], 2),
                lfc_r_mean=round(r[9], 4),
            )
            for r in ari_rows
        },
        longbench_by_platform={
            p: {
                m: {k: v for k, v in s.items() if k != "groups"}
                for m, s in lb[p]["methods"].items()
            }
            for p in platform
        },
    )


def navigation(fig, ax):
    """EDFig. 8b, c: Per-cell detected-gene error trajectory from 20% Chip 1 (b) and Chip 1 -> Chips 1+2 single-cell forecast (c)."""
    data, z, sha = load()
    letter(fig, 93, 6.2, "b")
    letter(fig, 3, 55.2, "c")
    txt(fig, 138, 6.2, "Per-cell detected-gene error from 20% of Chip 1", S.FS_TITLE)
    txt(fig, 47, 55.2, "Detected genes per cell (Chip 1 to Chips 1 + 2)", S.FS_TITLE)

    def handle(m, with_marker=False):
        c, ls = styles[m]
        return Line2D(
            [], [], label=label(m), color=c, ls=ls,
            lw=1.25 if m == "RAPID" else 0.95,
            marker="o" if with_marker else "None",
            ms=2.8 if with_marker else 0.0,
            mfc=c, mec="white" if m == "RAPID" else c, mew=0.3 if m == "RAPID" else 0.0,
        )

    key(fig, 138, 10.4, [handle(m, with_marker=True) for m in methods])
    key(
        fig,
        47,
        59.4,
        [handle(m) for m in methods] + [line("1:1", S.C_RAW, ls="--")],
    )

    out = dict(
        sha256=sha,
        b={},
        c={},
        a=budget("genes"),
        mode="nominal",
    )
    density = colors.LinearSegmentedColormap.from_list(
        "ocean", ["#A6BEDA", "#5F9BB0", "#246089", "#102F58"]
    )
    for i, p in enumerate(platform):
        # Panel b (Row 1 right): Per-cell detected-gene error (MAPE, %) trajectory from 20% of Chip 1 -> 0.5, 1.0, 1.5, 2.0 chips
        left_g = 105 + 40 * i
        txt(fig, left_g + 15.25, 14.4, platform[p], S.FS_TITLE)
        g = ax(left_g, 18.0, 30.5, 24)
        targets = ("50", "100", "150", "200")
        depths = [0.5, 1.0, 1.5, 2.0]
        rec_g = {}
        for m in reversed(methods):
            c, ls = styles[m]
            is_r = (m == "RAPID")
            err_curve = [
                float(data["A"][f"{p}_20"]["targets"][t]["nominal"][m]["genes"]["cell_mape_pct"])
                for t in targets
            ]
            rec_g[m] = err_curve
            g.plot(
                depths,
                err_curve,
                c=c,
                lw=1.35 if is_r else 0.95,
                ls=ls,
                marker="o",
                ms=3.2 if is_r else 2.5,
                mfc=c,
                mec="white" if is_r else c,
                mew=0.35 if is_r else 0.0,
                zorder=6 if is_r else 3,
            )
        g.set_yscale("log")
        g.set_ylim(4.0, 280.0)
        g.set_yticks([5, 10, 30, 100, 200])
        g.set_yticklabels(["5", "10", "30", "100", "200"], fontsize=S.FS_TICK)
        g.minorticks_off()
        g.set_xlim(0.38, 2.12)
        g.set_xticks(depths, labels=["0.5", "1", "1.5", "2"])
        g.tick_params(axis="x", labelsize=S.FS_TICK)
        g.set_xlabel("Target depth (chips)", fontsize=S.FS_AXIS)
        if not i:
            g.set_ylabel("Detected-gene error (%)", fontsize=S.FS_AXIS)
        out["b"][p] = dict(depths_chips=depths, cell_mape_pct=rec_g)

        # Panel c (Row 2 left): Chip 1 (100%) -> Chips 1 + 2 (200%) per-cell detected genes scatter + marginal error KDE
        prefix100 = "A_" + p + "_100_"
        left = 10.7 + i * 43.7
        x = z[prefix100 + "t200_truth"][1].astype(float)
        ys = {m: z[prefix100 + "t200_nominal_" + m][1] for m in methods}
        y = ys["RAPID"]
        assert (x > 0).all()
        txt(fig, left + 16, 63.4, platform[p] + f" (n = {len(x):,})", S.FS_TITLE)
        a = ax(left, 67.0, 24, 24)
        pts = np.array([x, y]) / 1000.0
        kde = gaussian_kde(pts)(pts)
        idx = kde.argsort()
        a.scatter(
            *pts[:, idx],
            c=kde[idx],
            s=2.1,
            norm=colors.PowerNorm(0.35),
            cmap=density,
            lw=0,
            rasterized=True,
        )
        lim = pts.max() * 1.05
        ticks = MaxNLocator(3, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(0, lim)
        ticks = ticks[ticks <= lim]
        a.set(xlim=(0, lim), ylim=(0, lim), xticks=ticks, yticks=ticks, aspect="equal")
        a.plot([0, lim], [0, lim], ls="--", c=S.C_RAW, lw=0.65, zorder=1)
        corr = float(np.corrcoef(x, y)[0, 1])
        mape_f = float(np.mean(np.abs(y / x - 1.0)) * 100.0)
        a.text(
            0.055,
            0.89,
            f"r = {corr:.3f}",
            transform=a.transAxes,
            color=INK,
            fontsize=S.FS_TICK,
        )
        if not i:
            a.set_ylabel("Predicted (thousands)", fontsize=S.FS_AXIS)
        txt(fig, left + 12, 96.4, "Observed (thousands)", S.FS_AXIS)

        b = ax(left + 26, 67.0, 5.3, 24)
        b.yaxis.tick_right()
        b.spines["left"].set_visible(False)
        b.spines["right"].set_visible(True)
        b.spines["bottom"].set_visible(False)
        b.tick_params(length=1.5, pad=1, labelsize=S.FS_TICK)
        errors = {m: 100.0 * (ys[m] / x - 1.0) for m in methods}
        rec = out["c"][p] = dict(n=len(x), r=corr, rapid_mape_pct=round(mape_f, 3))
        lo_w, hi_w = -25.0, 80.0
        grid = np.linspace(lo_w, hi_w, 600)
        b.axhline(0, ls="--", lw=0.5, c=S.C_RAW)
        for m in reversed(methods):
            e = np.clip(errors[m], lo_w, hi_w)
            c, ls = styles[m]
            bw = max(1.0, 0.9 * min(e.std(ddof=1), max(np.subtract(*np.percentile(e, [75, 25])) / 1.349, 0.5)) * len(e) ** (-0.2))
            pdf = gaussian_kde(e, bw_method=bw / max(e.std(ddof=1), 1e-6))(grid)
            pdf = pdf / max(pdf.max(), 1e-8)
            b.plot(pdf, grid, c=c, lw=1.15 if m == "RAPID" else 0.85, ls=ls, zorder=5 if m == "RAPID" else 3)
            rec[m] = dict(
                median_pct=float(np.median(errors[m])),
                mape_pct=float(np.abs(errors[m]).mean()),
            )
        b.set(xticks=[], ylim=(lo_w, hi_w), xlim=(0, 1.12))
        b.set_yticks([-20, 0, 30, 60], labels=["−20", "0", "30", "60"])
        txt(fig, left + 30.5, 96.4, "Error (%)", S.FS_AXIS)
    return out
