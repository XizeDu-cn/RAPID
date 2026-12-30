"""将 100% 原生可编辑 PPT 导出的矢量方法总览图（Fig1a_overview.pdf / .png）无损嵌入 Fig. 1 顶栏。
- Fig1.pdf：通过 PyMuPDF show_pdf_page 直接叠加纯矢量 PDF（100% 矢量路径与可选中 Arial 字体，零位图栅格化）。
- Fig1.png：通过 600 dpi 超采样位图等比渲染至 300 dpi 主图画布。
"""
import colorsys
import os
import re
import subprocess
import pymupdf
import numpy as np
import matplotlib.pyplot as plt
import rapid_style as S

OVERVIEW_Y_TOP_MM = 0.5
OVERVIEW_W_MM = 180.0
OVERVIEW_H_MM = 180.0 * 366.0 / 1080.0  # 61.0 mm（严格 1080:366 = 2.95:1 顶刊全景横幅比例，零拉伸）
_ARIAL_FONTS = {
    (False, False): ("ArialReg", "/System/Library/Fonts/Supplemental/Arial.ttf"),
    (True, False): ("ArialBold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    (False, True): ("ArialItal", "/System/Library/Fonts/Supplemental/Arial Italic.ttf"),
    (True, True): ("ArialBoldItal", "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"),
}
_RGB_OP_RE = re.compile(
    r"(?<![0-9.])([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+(rg|RG)\b"
)


def _remap_overview_rgb(r, g, b, is_text=False):
    """将 PPT 导出的电光皇家蓝 (#2E6BE6 / #1F4BA8) 平滑映射至全文统一的普鲁士墨蓝 (#24588E)，
    同时保留所有中性石板灰、青绿、珊瑚橙与琥珀色不变。"""
    hx = "#{:02X}{:02X}{:02X}".format(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
    if is_text:
        if hx in ("#000000", "#1F242B", "#1E242B"):
            return (0x1E / 255.0, 0x24 / 255.0, 0x2B / 255.0)
        if hx in ("#1F4BA8", "#2E6BE6", "#24588E"):
            return (0x24 / 255.0, 0x58 / 255.0, 0x8E / 255.0)
    if (b - r) <= 0.105 or b <= g:
        return (r, g, b)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hd = h * 360.0
    if not (213.5 <= hd <= 242.0):
        return (r, g, b)
    th = 210.6 / 360.0
    w = min(1.0, max(0.0, (s - 0.10) / 0.70))
    ns = s * (0.933 if s >= 0.5 else 0.90)
    nv = v * (1.0 - 0.382 * (w ** 1.35))
    return colorsys.hsv_to_rgb(th, min(1.0, ns), min(1.0, max(0.0, nv)))


def ensure_conceptual_overview_assets(fig_dir=None):
    """确保概念总览图满足全刊统一标准（幂等执行）：
    1. 左侧主标题统一为 'Amplification-dependent detection'，右下角概念标签使用 'Rare state'；
    2. 全部嵌入字族无损替换为原生矢量 Arial；
    3. 电光蓝渐变与高亮色统一映射至全刊主色普鲁士墨蓝 (#24588E)，并同步重渲 600 dpi PNG。"""
    if fig_dir is None:
        fig_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
    ov_pdf = os.path.join(fig_dir, "Fig1a_overview.pdf")
    ov_png = os.path.join(fig_dir, "Fig1a_overview.png")
    if not os.path.exists(ov_pdf):
        raise FileNotFoundError(f"Missing vector overview PDF: {ov_pdf}")

    doc = pymupdf.open(ov_pdf)
    page = doc[0]
    has_non_arial = any("Arial" not in (f[3] or "") for f in page.get_fonts())
    cs_raw = page.read_contents().decode("latin1")
    has_electric_blue = (".18039216 .41960786 .9019608" in cs_raw) or (".12156863 .29411767 .65882357" in cs_raw)
    txt_all = page.get_text("text")
    has_old_rare = ("0.2% rare" in txt_all)
    has_old_hdr = ("Gene" in txt_all and "specific" in txt_all and "detection" in txt_all)
    has_old_prior_m = ("(m," in txt_all.replace("\xa0", " "))
    have_all_arial = all(os.path.exists(fp) for _, fp in _ARIAL_FONTS.values())

    if (has_non_arial or has_electric_blue or has_old_rare or has_old_hdr or has_old_prior_m) and have_all_arial:
        font_objs = {k: pymupdf.Font(fontfile=fp) for k, (_, fp) in _ARIAL_FONTS.items()}
        saved_spans = []
        for blk in page.get_text("dict").get("blocks", []):
            for ln in blk.get("lines", []):
                d = tuple(round(x, 4) for x in ln.get("dir", (1.0, 0.0)))
                sps = [sp for sp in ln.get("spans", []) if sp.get("text", "")]
                line_norm = "".join(s_.get("text", "") for s_ in sps).replace("\xa0", " ")
                cum_dx = 0.0
                for idx, sp in enumerate(sps):
                    raw_t = sp["text"]
                    norm_t = raw_t.replace("\xad", "-").replace("\xa0", " ")
                    if "0.2% rare" in norm_t:
                        txt = "Rare state"
                    elif "Gene-specific detection" in norm_t:
                        txt = "Amplification-dependent detection"
                    elif "(m," in line_norm and raw_t == "m":
                        txt = "ν"
                    else:
                        txt = raw_t
                    fn_orig = sp.get("font", "")
                    flags = int(sp.get("flags", 0))
                    is_bold = ("Bold" in fn_orig) or bool(flags & 16)
                    is_ital = ("Ital" in fn_orig) or bool(flags & 2)
                    c_int = int(sp.get("color", 0))
                    r0 = ((c_int >> 16) & 255) / 255.0
                    g0 = ((c_int >> 8) & 255) / 255.0
                    b0 = (c_int & 255) / 255.0
                    ox, oy = float(sp["origin"][0]), float(sp["origin"][1])
                    sz = float(sp["size"])
                    if d == (1.0, 0.0):
                        ox_adj = ox + cum_dx
                        if idx + 1 < len(sps):
                            if txt == " ":
                                cum_dx = 0.0
                            else:
                                adv_orig = float(sps[idx + 1]["origin"][0]) - ox
                                adv_arial = font_objs[(is_bold, is_ital)].text_length(txt, fontsize=sz)
                                if abs(adv_arial - adv_orig) < 1.2:
                                    cum_dx += (adv_arial - adv_orig)
                    else:
                        ox_adj = ox
                    saved_spans.append({
                        "text": txt,
                        "origin": (ox_adj, oy),
                        "size": sz,
                        "bold": is_bold,
                        "ital": is_ital,
                        "dir": d,
                        "rgb": _remap_overview_rgb(r0, g0, b0, is_text=True),
                    })

        page.add_redact_annot(page.rect, fill=False)
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        )

        cs_clean = page.read_contents().decode("latin1")
        if has_electric_blue:
            def _repl(m):
                r, g, b = float(m.group(1)), float(m.group(2)), float(m.group(3))
                nr, ng, nb = _remap_overview_rgb(r, g, b, is_text=False)
                return f"{nr:.6f} {ng:.6f} {nb:.6f} {m.group(4)}"
            cs_clean = _RGB_OP_RE.sub(_repl, cs_clean)
            doc.update_stream(page.get_contents()[0], cs_clean.encode("latin1"))

        for sp in saved_spans:
            fname, fpath = _ARIAL_FONTS[(sp["bold"], sp["ital"])]
            rot = 90 if sp["dir"] == (0.0, -1.0) else (270 if sp["dir"] == (0.0, 1.0) else 0)
            page.insert_text(
                pymupdf.Point(*sp["origin"]),
                sp["text"],
                fontsize=sp["size"],
                fontname=fname,
                fontfile=fpath,
                color=sp["rgb"],
                rotate=rot,
            )

        tmp_out = f"{ov_pdf}._patched.pdf"
        doc.save(tmp_out, deflate=True, garbage=4)
        doc.close()
        os.replace(tmp_out, ov_pdf)

        stem = os.path.splitext(ov_png)[0]
        subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", ov_pdf, stem], check=True)
    else:
        doc.close()
    return ov_pdf, ov_png


def _print_overview(doc, target_width):
    """Apply print typography to the embedded copy, leaving the PPT export intact."""
    from fontTools.ttLib import TTFont
    import io

    page = doc[0]
    for xref, _, _, name, *_ in page.get_fonts():
        if name in ("Arial Regular", "Arial Italic", "Arial Bold"):
            face = TTFont(io.BytesIO(doc.extract_font(xref)[3]))
            ps = face["name"].getDebugName(6)
            assert ps in ("ArialMT", "Arial-ItalicMT", "Arial-BoldMT")
            doc.xref_set_key(xref, "BaseFont", "/" + ps)

    # Each original text run has an independent Tm. Reflow touching runs as
    # one expression, retaining its centre and the original subscript baselines.
    runs = page.get_texttrace()
    scale = page.rect.width / target_width
    rgb = ' '.join(f'{v / 255:.8f}' for v in bytes.fromhex(S.C_LABEL[1:]))
    positions = {}
    group = []
    def place_group():
        if not group:
            return
        left, right = group[0][0], group[-1][2]
        x = (left + right - sum(r[3] for r in group) - 0.18 * (len(group) - 1)) / 2
        for x0, y0, _, width, size, text in group:
            y = y0
            if text in {"Variational", "Calibrated", "Differential", "Depth",
                        "Resequencing", "Spatial &", "Prior", "Count-only"}:
                y -= 1.0
            positions[round(x0, 2), round(page.rect.height-y0, 2)] = (x, page.rect.height-y, size)
            x += width + 0.18
        group.clear()

    for r in runs:
        x, y = r["chars"][0][2]
        right = r["bbox"][2]
        text = ''.join(chr(c[0]) for c in r["chars"]).replace("\xa0", " ").replace("\xad", "-")
        fs = r["size"]
        size = (S.FS_PANEL if fs >= 7.5 else S.FS_TITLE if fs >= 6 else S.FS_ANNOT) * scale
        if group and (abs(group[-1][2]-x) > 0.4 or abs(group[-1][1]-y) > 2):
            place_group()
        group.append((x, y, right, (right-x)*size/fs, size, text.strip()))
    place_group()

    def typeset(match):
        run = match.group()
        tm = re.search(r"1 0 0 1 ([.\d]+) ([.\d]+) Tm", run)
        if not tm:
            return run
        k = tuple(round(float(v), 2) for v in tm.groups())
        x, y, size = positions[k]
        run = run.replace(tm[0], f"1 0 0 1 {x:.6f} {y:.6f} Tm")
        run = re.sub(r"(/Arial\w+) [.\d]+ Tf", lambda m: f"{m[1]} {size:.7f} Tf", run)
        return re.sub(r"(?:[.\d]+ ){3}(rg|RG)\b", lambda m: rgb + ' ' + m[1], run)

    page.wrap_contents()
    for xref in page.get_contents():
        content = doc.xref_stream(xref).decode("latin1")
        if "BT" in content:
            content = re.sub(r"\bBT\b.*?\bET\b", typeset, content, flags=re.S)
            doc.update_stream(xref, content.encode("latin1"))
    return page.get_pixmap(dpi=600, alpha=False)


def save_fig1_with_vector_overview(fig, H, out_stem):
    """先保存纯矢量 b–h 并嵌入纯矢量 Fig1a_overview.pdf 生成 100% 矢量 Fig1.pdf，
    将同一份矢量总览以 600 dpi 渲染后嵌入 300 dpi Fig1.png。"""
    fig_dir = os.path.dirname(os.path.abspath(out_stem))
    ov_pdf, _ = ensure_conceptual_overview_assets(fig_dir)

    S._grid_off_where_meaningless(fig)
    # The original short-read legend rows need room for the Arial descenders.
    for axis in fig.axes:
        legend = axis.get_legend()
        if legend and legend.labelspacing < 0.30:
            for column in legend._legend_handle_box.get_children():
                column.sep = 0.36 * S.FS_LEGEND

    # 1) 纯矢量 PDF 合成（零位图）
    pdf_path = f"{out_stem}.pdf"
    tmp_pdf = f"{out_stem}._base_tmp.pdf"
    fig.savefig(tmp_pdf)
    base_doc = pymupdf.open(tmp_pdf)
    src_doc = pymupdf.open(ov_pdf)
    page = base_doc[0]
    box = page.mediabox
    box.x1 = 180 * 72 / 25.4
    page.set_mediabox(box)
    pw, ph = page.rect.width, page.rect.height
    overview = _print_overview(src_doc, pw)
    sr = src_doc[0].rect
    y0_pt = (OVERVIEW_Y_TOP_MM / H) * ph
    h_pt = pw * (sr.height / sr.width)
    page.show_pdf_page(pymupdf.Rect(0.0, y0_pt, pw, y0_pt + h_pt), src_doc, 0)
    base_doc.save(pdf_path, deflate=True)
    src_doc.close()
    base_doc.close()
    os.remove(tmp_pdf)

    # 2) 300 dpi PNG 导出（从 600 dpi 源图 Lanczos 超采样下采样，严格保持 2124 × round(H/25.4*300) px）
    ax_a = fig.add_axes([0.0, (H - OVERVIEW_Y_TOP_MM - OVERVIEW_H_MM) / H, 1.0, OVERVIEW_H_MM / H])
    im = np.frombuffer(overview.samples, dtype=np.uint8).reshape(overview.height, overview.width, 3)
    ax_a.imshow(im, interpolation="lanczos", aspect="auto")
    ax_a.axis("off")
    ax_a.grid(False)
    fig.savefig(f"{out_stem}.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    ensure_conceptual_overview_assets()
    print("done Fig1a_overview")
