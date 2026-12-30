"""全文统一的画图样式（Nature Methods / Nature Biotechnology 顶刊美术编辑级规范）。

核心铁律（来自 14_顶刊图表结构语法与RAPID配图违和感全量诊断.md）：
1. 唯一无衬线字族：全局 Arial / Helvetica（含 mathtext 数学公式斜体，杜绝 DejaVuSans 混血）。
2. 三档离散字号阶梯：分图字母 8.0 pt Bold、轴标题/小倍数标题 6.5 pt、刻度/图例/注释 5.5 pt（红线 ≥ 5.0 pt）。
3. 纯白净空坐标区：全局关闭背景灰横网格线（axes.grid = False）与浅蓝背景色块，所有标题与坐标轴文字统一炭黑 #1E242B。
4. 四级角色配色板：
   - 第一级（RAPID 独占主色）：普鲁士油墨蓝 #24588E（count-only 同源钢青蓝 #5C8EC4，置信带 #DCE8F5），非 RAPID 元素严禁撞蓝色；
   - 第二级（真值与未插补基线）：印刷炭黑 #1E242B（Truth/FISH）、中石板灰 #737D87 与暖铅灰系（Raw 统计检验）；
   - 第三级（竞争方法三大流派）：经验贝叶斯暖琥珀/芥末金系、深度生成/大模型松石绿&梅子紫系、邻域平滑/低秩胭脂红/干燥玫瑰系；多曲线次要基线退为 #D0D6DC 银灰；
   - 第四级（全篇统一 3 套连续色带）：CMAP_EXPR（暖米白→杏橙→深胭脂褐）、CMAP_DIV（松石青→暖白→赭红）、CMAP_SCORE（浅暖灰→冰石板蓝→普鲁士深蓝）。
5. 柔和同色系细描边：箱线/柱图/小提琴去除生硬 #1A1A1A 死黑粗框，改用同色系深一度细描边（0.45 pt）；散点默认圆点。
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4  # matplotlib 用英寸，期刊尺寸用毫米
FULL_W = 180 * MM
HALF_W = 88 * MM

# 离散三档字号常量
FS_PANEL = 8.0
FS_AXIS = 6.5
FS_TITLE = 6.5
FS_TICK = 5.5
FS_LEGEND = 5.5
FS_ANNOT = 5.5

# ==============================================================================
# 四级角色配色体系
# ==============================================================================
# 第一级：自家方法 RAPID（全篇唯一垄断普鲁士油墨蓝）
C_SELF = "#24588E"          # Prussian / Nordic Slate Ink Blue（与 Fig. 1a 完全同源）
C_MLP = "#3D73A8"
C_DICT = "#5C8EC4"          # Steel Periwinkle（count-only / chemistry profile）
C_RAPID_LIGHT = "#9BBAD9"   # 其他 RAPID 消融/变体
C_RAPID_FILL = "#DCE8F5"    # RAPID ± s.e.m. 误差带填充

# 第二级：真值与未插补原始数据（纯粹黑白灰无彩系）
C_TRUTH = "#1E242B"         # Editorial Ink Black
C_LABEL = "#1E242B"         # 所有面板标题、坐标轴文字、方法标签统一炭黑
C_RAW = "#737D87"           # Slate Ash Gray
C_BG_LINE = "#D0D6DC"       # 多曲线面板次要基线退灰
C_GRID = "#E6EAEE"
C_REF = "#8C959F"           # 参考虚线
C_ALERT = "#B84A39"         # 阈值参考虚线（沉稳赭石红，不刺眼）
C_SUMMARY = "#9AA6B2"       # 总榜/侧栏非主角汇总柱灰蓝

# 第三级：竞争对手三大方法学流派
C_SMOOTH = "#C44D5E"        # 流派 3：邻域图平滑与低秩重构（灰调胭脂红）
C_STAT = "#D16B38"          # 流派 1：经验贝叶斯与计数统计（陶土琥珀橙）
C_DEEP = "#2E8B75"          # 流派 2：深度生成与基础大模型（深松石鼠尾草绿）

METHOD_FAMILY = {
    "MAGIC": "smooth", "ALRA": "smooth", "MCV-SVD": "smooth", "Noise2Self-AE": "smooth", "Noise2Self": "smooth",
    "SAVER": "stat", "SAVER-MI": "stat", "scImpute": "stat", "Sanity": "stat", "Sanity-MI": "stat", "RECODE": "stat",
    "scVI": "deep", "scVI-Native-DE": "deep", "DCA": "deep", "AutoClass": "deep", "DeepImpute": "deep",
    "scFoundation": "deep", "scFoundation-RDE": "deep", "scFoundation (t4)": "deep", "scPRINT": "deep",
}
FAMILY_COLOR = {"smooth": C_SMOOTH, "stat": C_STAT, "deep": C_DEEP}
FAMILY_LABEL = {"smooth": "Smoothing / low-rank", "stat": "Count-statistical", "deep": "Deep generative"}

ARM_COLOR = {
    "B0": C_SELF, "B2": "#7A4D8B", "B3": "#C44D5E", "B6": "#8C857B",
    "B5a": "#D16B38", "Raw": C_RAW, "MCV": "#C88A98", "N2S": "#D6A692",
}

DISPLAY = {
    "RAPID-Self": "RAPID", "RAPID-MLP": "RAPID",
    "RAPID-Dict (Count-Only)": "RAPID (count-only)", "Raw_Y": "Raw counts",
    "Sanity-MI": "Sanity (MI)", "SAVER-MI": "SAVER (MI)", "scVI-MI": "scVI (MI)",
    "Raw + Hurdle-CDR": "Raw + MAST hurdle",
}

METHOD_COLOR = {
    # 流派 1：经验贝叶斯与计数统计类（暖琥珀橙 / 古典芥末金系）
    "SAVER": "#D16B38", "SAVER-MI": "#B55727", "SAVER (MI)": "#B55727",
    "SAVER (cor.genes)": "#C4602F", "Good-Turing": "#C88A3B",
    "Sanity": "#B89230", "Sanity-MI": "#967522", "Sanity (MI)": "#967522",
    "scImpute": "#CFA46B", "RECODE": "#DEC08F",
    # 流派 2：深度生成与基础大模型类（深松石鼠尾草绿 & 深梅子紫系，零纯蓝！）
    "scVI": "#2E8B75", "scVI-MI": "#216B59", "scVI (MI)": "#216B59",
    "scVI-Native-DE": "#216B59", "scVI-Native": "#216B59", "NB-Lib": "#3A8E7E",
    "DCA": "#6B8E6E", "AutoClass": "#88B09A", "DeepImpute": "#A3B899",
    "scFoundation": "#7A4D8B", "scFoundation-RDE": "#633B73", "scFoundation (t4)": "#9368A3",
    "scFoundation (f_est)": "#8B5E9C", "scFoundation (f_oracle)": "#5E376D",
    "scFoundation (f_full)": "#5E376D", "scFoundation (f = 1/p)": "#7A4D8B",
    "scPRINT": "#9B74AA",
    # 流派 3：邻域图平滑与低秩重构类（灰调胭脂红 / 干燥玫瑰系）
    "MAGIC": "#C44D5E", "ALRA": "#A86478",
    "MCV-SVD": "#C88A98", "Noise2Self-AE": "#D6A692", "Noise2Self": "#D6A692",
    # 未插补原始计数统计基线（无彩暖铅灰 / 石板灰系）
    "Raw + Wilcoxon": "#525B66", "Raw + Scanpy Wilcoxon": "#525B66",
    "Raw + Hurdle-CDR": "#8C857B", "Raw + r_g offset": "#9DA7B0",
    "Pseudobulk edgeR-QLF": "#5A636C",
}

# 告别 15 种几何符号杂货铺：默认统一圆点 'o'（仅 count-only RAPID 在同台出现时可用 'D'）
METHOD_MARKER = {m: "o" for m in METHOD_COLOR}
METHOD_HATCH = {}

# 第四级：全篇统一 3 套连续色带
CMAP_EXPR = LinearSegmentedColormap.from_list(
    "rapid_expr_warm",
    ["#FAF7F2", "#F3C892", "#DF7A4E", "#A63440", "#4A1222"],
    N=256,
)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "rapid_div_teal_ochre",
    ["#2A8278", "#8EC3BC", "#F7F7F7", "#E39B8F", "#C25141"],
    N=256,
)
CMAP_SCORE = LinearSegmentedColormap.from_list(
    "rapid_score_slate",
    ["#F3F4F6", "#D6E4F0", "#7BA3C7", "#24588E"],
    N=256,
)
CMAP_PSEUDOTIME = LinearSegmentedColormap.from_list(
    "rapid_pseudotime_editorial",
    ["#2C3E55", "#3A7D7C", "#8AB17D", "#E2B86B", "#D16B38"],
    N=256,
)

PUB_CORE = ["SAVER", "scVI", "MAGIC", "DCA", "ALRA", "scFoundation", "scPRINT"]
PUB_WAVE2 = ["RECODE", "AutoClass", "DeepImpute", "Sanity", "Sanity-MI", "scImpute"]
PUBLISHED = PUB_CORE + PUB_WAVE2
REFERENCE_METHODS = ["scVI-全深"]

# 主图多曲线面板默认着色的核心代表方法集合（其余次要曲线可退为 C_BG_LINE 浅银灰）
HERO_COMPETITORS = {"SAVER", "SAVER-MI", "SAVER (MI)", "scVI", "scVI-MI", "scVI (MI)", "MAGIC", "DCA", "Sanity", "scFoundation"}


def _mix(color, other, t):
    import matplotlib.colors as mc
    c1, c2 = mc.to_rgb(color), mc.to_rgb(other)
    return tuple(c1[i] * (1 - t) + c2[i] * t for i in range(3))


def stroke_color(color, dark=0.38):
    """同色系深一度细描边颜色（替代生硬 #1A1A1A 纯黑粗框）。"""
    return _mix(color, "#1E242B", dark)


def method_color(m):
    s = str(m)
    if s.startswith("RAPID-Dict") or "chemistry profile" in s or "count-only" in s.lower() and s.startswith("RAPID"):
        return C_DICT
    if s.startswith("RAPID-MLP"):
        return C_MLP
    if s.startswith("RAPID"):
        return C_SELF
    if s in METHOD_COLOR:
        return METHOD_COLOR[s]
    if s.startswith("Raw + Wilcoxon") or ("Wilcoxon" in s and s.startswith("Raw")) or s == "Wilcoxon":
        return METHOD_COLOR["Raw + Wilcoxon"]
    if "Hurdle" in s or "MAST" in s:
        return METHOD_COLOR["Raw + Hurdle-CDR"]
    if "r_g" in s and ("offset" in s or "off" in s):
        return METHOD_COLOR["Raw + r_g offset"]
    if "Pseudobulk" in s or "edgeR" in s:
        return METHOD_COLOR["Pseudobulk edgeR-QLF"]
    if s.startswith("Raw") or "Low-depth raw" in s or "Ultima raw" in s or s.startswith("Observed"):
        return C_RAW
    if s.startswith("Truth") or s.startswith("Full depth") or s.startswith("Split truth") or "FISH" in s:
        return C_TRUTH
    s2 = DISPLAY.get(s, s)
    if s2 in METHOD_COLOR:
        return METHOD_COLOR[s2]
    if s2.startswith("scVI-Native") or "native" in s2.lower() and s2.startswith("scVI"):
        return METHOD_COLOR["scVI-Native-DE"]
    if s2.startswith("scVI"):
        return METHOD_COLOR["scVI"]
    if s2.startswith("SAVER-MI") or ("sample" in s2.lower() and s2.startswith("SAVER")) or "SAVER (MI)" in s2:
        return METHOD_COLOR["SAVER-MI"]
    if s2.startswith("SAVER"):
        return METHOD_COLOR["SAVER"]
    if s2.startswith("Sanity-MI") or "Sanity (MI)" in s2:
        return METHOD_COLOR["Sanity-MI"]
    if s2.startswith("Sanity"):
        return METHOD_COLOR["Sanity"]
    if s2.startswith("scFoundation (t4)"):
        return METHOD_COLOR["scFoundation (t4)"]
    if s2.startswith("scFoundation"):
        return METHOD_COLOR["scFoundation"]
    if s2.startswith("scPRINT"):
        return METHOD_COLOR["scPRINT"]
    if s2.startswith("MCV"):
        return METHOD_COLOR["MCV-SVD"]
    if s2.startswith("Noise2Self"):
        return METHOD_COLOR["Noise2Self-AE"]
    return METHOD_COLOR.get(s2, C_REF)


def setup():
    mpl.rcParams.update({
        # 唯一无衬线字族（含数学公式斜体，彻底消灭 DejaVuSans 回退）
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.cal": "Arial:italic",
        "mathtext.default": "it",
        # 严格三档字号体系：8.0 pt (panel) / 6.5 pt (axis & facet title) / 5.5 pt (ticks & legend)
        "font.size": FS_TICK,
        "axes.titlesize": FS_TITLE,
        "axes.labelsize": FS_AXIS,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        # 线条与开放 L 型纯白坐标区
        "text.color": C_LABEL,
        "axes.labelcolor": C_LABEL,
        "axes.edgecolor": C_LABEL,
        "xtick.color": C_LABEL,
        "ytick.color": C_LABEL,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.titleweight": "normal",
        "axes.titlepad": 3.0,
        "axes.labelpad": 2.5,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.4,
        # 纯白绘图区：全局关闭背景灰横网格线
        "axes.grid": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.handlelength": 1.25,
        "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "figure.dpi": 150,
    })


def panel_label(fig, ax, letter, dx=-0.045, dy=0.0):
    """小写粗体分图字母（8.0 pt Bold 炭黑），按 figure 坐标放在分图左上角外侧。"""
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, letter, fontsize=FS_PANEL, fontweight="bold",
             color=C_LABEL, va="bottom", ha="left")


def ref_line(ax, y=None, x=None, color=C_REF, ls=(0, (3, 2)), lw=0.55, z=1.5):
    if y is not None:
        ax.axhline(y, color=color, ls=ls, lw=lw, zorder=z)
    if x is not None:
        ax.axvline(x, color=color, ls=ls, lw=lw, zorder=z)


def _grid_off_where_meaningless(fig):
    """确保全图所有坐标轴关闭背景网格线。"""
    for ax in fig.axes:
        ax.grid(False)


def save(fig, out_stem):
    _grid_off_where_meaningless(fig)
    fig.savefig(f"{out_stem}.pdf")
    fig.savefig(f"{out_stem}.png", dpi=300)
    plt.close(fig)


def box(ax, x, v, color, width=0.45, log=False, z=2, horizontal=False, show_points=True, point_size=None, seed=None):
    """期刊级柔和描边箱线图：半饱和填充 + 同色系深一度细描边（0.45 pt）、深色中位线、1.5×IQR 须。"""
    import numpy as np
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return
    w = width * 0.72
    face = _mix(color, "white", 0.24 if (show_points and len(v) <= 24) else 0.14)
    edge = stroke_color(color, 0.42)
    med_col = stroke_color(color, 0.68)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    P = (lambda a, b: (b, a)) if horizontal else (lambda a, b: (a, b))

    def line(xs, ys, **kw):
        xx, yy = (ys, xs) if horizontal else (xs, ys)
        ax.plot(xx, yy, **kw)

    if np.ptp(v) == 0 or (q3 - q1) <= 1e-9 * max(abs(med), 1e-12):
        line([x - w * 0.45, x + w * 0.45], [med, med], color=med_col, lw=1.25, zorder=z + 1, solid_capstyle="round")
        ax.scatter(*P([x], [med]), marker="o", s=14, color=face, edgecolor=edge, lw=0.5, zorder=z + 2)
        return
    if log:
        vp = v[v > 0]
        if len(vp) == 0:
            return
        lv = np.log10(vp)
        l1, l3 = np.log10(max(q1, vp.min())), np.log10(max(q3, vp.min()))
        lo = 10 ** max(lv.min(), l1 - 1.5 * (l3 - l1))
        hi = 10 ** min(lv.max(), l3 + 1.5 * (l3 - l1))
    else:
        iqr = q3 - q1
        lo, hi = max(v.min(), q1 - 1.5 * iqr), min(v.max(), q3 + 1.5 * iqr)
    if horizontal:
        ax.add_patch(mpl.patches.Rectangle((q1, x - w / 2), q3 - q1, w, facecolor=face, edgecolor=edge, lw=0.48, zorder=z))
    else:
        ax.add_patch(mpl.patches.Rectangle((x - w / 2, q1), w, q3 - q1, facecolor=face, edgecolor=edge, lw=0.48, zorder=z))
    line([x - w / 2, x + w / 2], [med, med], color=med_col, lw=1.05, zorder=z + 1.2, solid_capstyle="butt")
    for a_, b_ in ((lo, q1), (q3, hi)):
        line([x, x], [a_, b_], color=edge, lw=0.48, zorder=z - 0.5)
    for y_ in (lo, hi):
        line([x - w / 4, x + w / 4], [y_, y_], color=edge, lw=0.48, zorder=z - 0.5)
    if show_points and len(v) <= 24:
        seed_val = int(abs(round(float(x) * 997 + float(med) * 131))) if seed is None else int(seed)
        rng = np.random.default_rng(seed_val)
        jit = rng.uniform(-w * 0.28, w * 0.28, size=len(v))
        ps = point_size if point_size is not None else (5.0 if w < 0.22 else (7.0 if w < 0.36 else 9.0))
        ax.scatter(*P(x + jit, v), s=ps, color=color, edgecolor="white", lw=0.30, alpha=0.86, zorder=z + 1.5)


def box_handle(color, label, hatch=None):
    """图例里的箱体/柱体色块，采用柔和同色系深一度细描边。"""
    return mpl.patches.Patch(
        facecolor=_mix(color, "white", 0.16),
        edgecolor=stroke_color(color, 0.42),
        lw=0.48,
        hatch=hatch,
        label=label,
    )


def raincloud(ax, x, v, color, width=0.55, s=9, seed=0, side="left", box_=True, log=False, **kw):
    """半小提琴核密度 + 四分位箱体 + 逐样本抖动散点。"""
    import numpy as np
    from scipy.stats import gaussian_kde
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return
    if width < 0.42 or len(v) < 6 or np.ptp(v) <= 1e-9 * max(abs(np.median(v)), 1e-12):
        box(ax, x, v, color, width=width * 0.72, log=log, show_points=True, point_size=max(5.0, s * 0.75), seed=seed)
        return
    sgn = -1.0 if side == "left" else 1.0
    vals = np.log10(v[v > 0]) if log else v
    if len(vals) >= 6 and np.ptp(vals) > 1e-9:
        grid = np.linspace(vals.min(), vals.max(), 64)
        try:
            dens = gaussian_kde(vals, bw_method=0.42)(grid)
            dens = dens / max(dens.max(), 1e-12) * (width * 0.38)
            yg = (10 ** grid) if log else grid
            ax.fill_betweenx(yg, x, x + sgn * dens, facecolor=_mix(color, "white", 0.30),
                             edgecolor=stroke_color(color, 0.35), lw=0.48, alpha=0.88, zorder=1.8)
        except Exception:
            pass
    box(ax, x, v, color, width=width * 0.28, log=log, show_points=False, z=2.5)
    rng = np.random.default_rng(int(seed))
    jit = x - sgn * rng.uniform(width * 0.11, width * 0.30, size=len(v))
    ax.scatter(jit, v, s=max(5.5, s * 0.8), color=color, edgecolor="white", lw=0.32, alpha=0.86, zorder=3)


def paired_dots(ax, xs, mat_2d, colors, connect_alpha=0.22, s=11, log=False, z=2):
    """配对多库对比图：浅灰连线连接同一文库跨条件轨迹，叠加逐库散点与中位数/IQR 横杠。"""
    import numpy as np
    mat = np.asarray(mat_2d, dtype=float)
    xs = np.asarray(xs, dtype=float)
    for row in mat:
        ok = np.isfinite(row)
        if ok.sum() >= 2:
            ax.plot(xs[ok], row[ok], color="#B0B8C1", lw=0.45, alpha=connect_alpha, zorder=z - 0.5)
    for j, (xj, col) in enumerate(zip(xs, colors)):
        v = mat[:, j]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        sc = stroke_color(col, 0.55)
        ax.plot([xj, xj], [q1, q3], color=sc, lw=1.15, zorder=z + 1, solid_capstyle="round")
        ax.plot([xj - 0.16, xj + 0.16], [med, med], color=sc, lw=1.25, zorder=z + 1.2)
        ax.scatter(np.full(len(v), xj), v, s=s, color=col, edgecolor="white", lw=0.35, alpha=0.9, zorder=z + 0.5)


def forest_lollipop(ax, ys, vals, lo=None, hi=None, colors=None, baseline=0.0, s=20, lw=1.05, z=3):
    """水平棒棒糖/森林点图。"""
    import numpy as np
    ys = np.asarray(ys, dtype=float)
    vals = np.asarray(vals, dtype=float)
    if colors is None:
        colors = [C_SELF] * len(ys)
    for idx, (y, val, col) in enumerate(zip(ys, vals, colors)):
        if not np.isfinite(val):
            continue
        if baseline is not None:
            ax.plot([baseline, val], [y, y], color=_mix(col, "white", 0.25), lw=lw, zorder=z - 1, solid_capstyle="round")
        if lo is not None and hi is not None and np.isfinite(lo[idx]) and np.isfinite(hi[idx]):
            ax.plot([lo[idx], hi[idx]], [y, y], color=stroke_color(col, 0.55), lw=0.70, zorder=z - 0.2)
        ax.scatter([val], [y], s=s, color=col, edgecolor=stroke_color(col, 0.45), lw=0.45, zorder=z)


def crosshair(ax, x, y, xerr, yerr, color, s=22, marker="o", filled=True, z=3):
    """均值点加 ±1 s.e.m. 横竖误差线。"""
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=color, elinewidth=0.60, capsize=0, zorder=z - 1, alpha=0.82)
    ax.scatter(x, y, s=s, marker=marker, color=color if filled else "white",
               edgecolor=color if not filled else "white",
               lw=0.75 if not filled else 0.40, zorder=z)


def fdr_zone(ax, xmax=5):
    """纯白绘图区规范：不再涂抹浅蓝背景色块，仅由阈值虚线标示名义 5% FDR。"""
    return


def marsilea_into(fig, board, x_mm, y_top_mm, fig_h_mm):
    """把 marsilea 复合图画进主图的指定位置（左上角 x_mm, y_top_mm，单位毫米）。"""
    import marsilea.layout as ml
    board.set_margin(0)
    W, Hh = FULL_W, fig_h_mm * MM
    w_in, h_in = board.layout.get_figure_size() if not hasattr(board, "get_figure_size") else board.get_figure_size()
    ox, oy = x_mm * MM, Hh - y_top_mm * MM - h_in
    orig_rect, orig_set = ml.get_axes_rect, fig.set_size_inches
    ml.get_axes_rect = lambda rect, figsize: ((rect[0] + ox) / W, (rect[1] + oy) / Hh, rect[2] / W, rect[3] / Hh)
    fig.set_size_inches = lambda *a, **k: None
    before = set(fig.axes)
    try:
        board.render(figure=fig)
    finally:
        ml.get_axes_rect, fig.set_size_inches = orig_rect, orig_set
    new = [a for a in fig.axes if a not in before]
    top = max(a.get_position().y1 for a in new)
    left = min(a.get_position().x0 for a in new)
    dy = (1 - y_top_mm / fig_h_mm) - top
    dx = x_mm / 180 - left
    for a in new:
        p = a.get_position()
        a.set_position([p.x0 + dx, p.y0 + dy, p.width, p.height])
    return new


def is_rapid(m):
    return str(m).startswith("RAPID")


def label_color(m):
    """所有方法文字、标题和刻度统一使用印刷炭黑 #1E242B（禁止单独把 RAPID 染成亮蓝色字）。"""
    return C_LABEL


def summary_color(m):
    return C_SELF if is_rapid(m) else C_SUMMARY


def title_strip(ax, text, color="none", fontsize=FS_TITLE, text_color=C_LABEL, height=0.14, fontweight="normal"):
    """分面纯文字简洁标题（无灰色背景条，统一炭黑正体）。"""
    ax.text(0.5, 1.03, text, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=fontsize, color=C_LABEL, zorder=6, fontweight="normal", linespacing=1.0)


def p_stars(p):
    return "ns" if p >= 0.05 else ("*" if p >= 0.01 else ("**" if p >= 0.001 else "***"))


def sig_bracket(ax, x1, x2, y, p, h=None, fontsize=FS_ANNOT, lw=0.55):
    """两组之间的显著性括号；p 必须是实际算出的检验 p 值。"""
    if h is None:
        lo, hi = ax.get_ylim()
        h = (hi - lo) * 0.025
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=C_LABEL, lw=lw, clip_on=False)
    ax.text((x1 + x2) / 2, y + h, p_stars(p), ha="center", va="bottom", fontsize=fontsize, color=C_LABEL)


HEAT_CMAP = CMAP_EXPR
DENDRO_KW = dict(method="average", colors=C_LABEL, linewidth=0.45)


def ref_colorbar(fig, x_mm, y_top_mm, fig_h_mm, vmin, vmax, ticks, label, w_mm=12.0, h_mm=1.5, cmap=HEAT_CMAP):
    cax = fig.add_axes([x_mm / 180, (fig_h_mm - y_top_mm - h_mm) / fig_h_mm, w_mm / 180, h_mm / fig_h_mm])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax)), cax=cax,
                      orientation="horizontal", ticks=ticks)
    cb.outline.set_linewidth(0.35)
    cb.outline.set_edgecolor("#737D87")
    cb.ax.tick_params(labelsize=FS_TICK, length=1.4, width=0.4, pad=1.0)
    cb.set_label(label, fontsize=FS_TICK, labelpad=1.5, color=C_LABEL)
    return cb


def nan_safe_linkage(m, axis=0):
    import numpy as np
    from scipy.cluster.hierarchy import linkage
    a = np.asarray(m, dtype=float)
    a = a if axis == 0 else a.T
    a = np.where(np.isfinite(a), a, np.nanmean(a, axis=1, keepdims=True))
    a = np.where(np.isfinite(a), a, 0.0)
    return linkage(a, method="average", metric="euclidean")


def grouped_bars(ax, n_groups, series, width=0.78, log=False, label_zero=True, err_kw=None):
    """分组柱图：柔和填充 + 同色系深一度细描边（0.45 pt），去除粗黑外框。"""
    import numpy as np
    k = len(series)
    w = width / k
    for j, (lab, col, vals, err) in enumerate(series):
        xs = np.arange(n_groups) - width / 2 + w * (j + 0.5)
        vals = np.asarray(vals, dtype=float)
        face = _mix(col, "white", 0.10)
        edge = stroke_color(col, 0.40)
        ax.bar(xs, vals, width=w * 0.90, color=face, edgecolor=edge, lw=0.45, label=lab, zorder=2)
        if err is not None:
            ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor=stroke_color(col, 0.65),
                        elinewidth=0.5, capsize=1.2, capthick=0.5, zorder=3)
        if label_zero and not log:
            vmax = np.nanmax(np.abs(np.concatenate([np.asarray(sr[2], dtype=float) for sr in series])))
            small = np.isfinite(vals) & (np.abs(vals) < 0.02 * vmax)
            if small.any():
                ax.scatter(xs[small], vals[small], s=8, color=face, edgecolor=edge, lw=0.4, zorder=4, clip_on=False)
    ax.set_xticks(range(n_groups))
    ax.set_xlim(-0.6, n_groups - 0.4)
