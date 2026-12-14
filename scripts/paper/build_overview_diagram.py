"""Build a spacious, visual-first, fully editable PowerPoint overview &
LocalAMR architecture diagram combining Nano Banana BioRender-style assets
with crisp native PowerPoint shapes, graphs, and large typography (>= 9 pt).

Outputs:
  paper/figures/fig_overview_localamr.pptx
  paper/figures/fig_overview_localamr.pdf
  paper/figures/fig_overview_localamr.png
"""
from __future__ import annotations

import time
from pathlib import Path

import fitz  # PyMuPDF
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
FIGDIR = ROOT / "paper" / "figures"
ASSETS = FIGDIR / "assets"
FIGDIR.mkdir(parents=True, exist_ok=True)

OUT_PPTX = FIGDIR / "fig_overview_localamr.pptx"
OUT_PDF = FIGDIR / "fig_overview_localamr.pdf"
OUT_PNG = FIGDIR / "fig_overview_localamr.png"

C = {
    "bg": RGBColor(0xFF, 0xFF, 0xFF),
    "border_main": RGBColor(0x5A, 0x62, 0x6A),
    "border_sub": RGBColor(0xD4, 0xDC, 0xE3),
    "hairline": RGBColor(0xE1, 0xE7, 0xED),
    "text": RGBColor(0x1E, 0x24, 0x2B),
    "muted": RGBColor(0x55, 0x60, 0x6C),
    "teal": RGBColor(0x1F, 0x6F, 0x73),
    "teal_soft": RGBColor(0xE8, 0xF4, 0xF3),
    "teal_mid": RGBColor(0x88, 0xBC, 0xBE),
    "blue": RGBColor(0x4E, 0x73, 0x98),
    "blue_ice": RGBColor(0xDC, 0xE9, 0xF5),
    "blue_top": RGBColor(0xEE, 0xF5, 0xFB),
    "blue_side": RGBColor(0xB8, 0xCF, 0xE5),
    "blue_soft": RGBColor(0xF6, 0xF9, 0xFC),
    "cyan": RGBColor(0x5A, 0x9E, 0xA6),
    "green": RGBColor(0x5B, 0x8F, 0x6C),
    "green_soft": RGBColor(0xEE, 0xF7, 0xF1),
    "green_border": RGBColor(0x96, 0xBC, 0xA4),
    "ochre": RGBColor(0xC4, 0x9A, 0x52),
    "amber": RGBColor(0xD9, 0x9B, 0x38),
    "ochre_soft": RGBColor(0xFB, 0xF5, 0xE9),
    "rust": RGBColor(0xB9, 0x68, 0x4F),
    "rust_soft": RGBColor(0xFD, 0xF3, 0xF0),
    "rust_border": RGBColor(0xDB, 0x9E, 0x8F),
    "purple": RGBColor(0x75, 0x68, 0x8C),
    "purple_soft": RGBColor(0xF2, 0xEE, 0xF7),
    "grey": RGBColor(0x6E, 0x76, 0x82),
    "lightgrey": RGBColor(0xEB, 0xEE, 0xF2),
    "white": RGBColor(0xFF, 0xFF, 0xFF),
}

FONT_SERIF = "Georgia"
FONT_SANS = "Arial"


# ---------------------------------------------------------------------------
# Low-level python-pptx / DrawingML helpers
# ---------------------------------------------------------------------------

def no_shadow(shape):
    shape.shadow.inherit = False
    return shape


def set_shape_style(shape, fill=None, line_color=None, line_pt=1.0, radius=None):
    no_shadow(shape)
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_pt)
    if radius is not None and hasattr(shape, "adjustments") and len(shape.adjustments) > 0:
        shape.adjustments[0] = radius
    return shape


def add_rect(slide, x, y, w, h, fill=None, line_color=None, line_pt=1.0, rounded=False, radius=0.06):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    return set_shape_style(shp, fill=fill, line_color=line_color, line_pt=line_pt, radius=radius if rounded else None)


def add_oval(slide, x, y, w, h, fill=None, line_color=None, line_pt=0.8):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h))
    return set_shape_style(shp, fill=fill, line_color=line_color, line_pt=line_pt)


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text,
    font_name=FONT_SANS,
    size=9.5,
    bold=False,
    italic=False,
    color=None,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    word_wrap=True,
    margin=0.02,
    line_spacing=1.05,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    no_shadow(tb)
    tf = tb.text_frame
    tf.word_wrap = word_wrap
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin * 0.4)
    tf.margin_bottom = Inches(margin * 0.4)
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color if color is not None else C["text"]
    return tb


def add_pill(
    slide,
    x,
    y,
    w,
    h,
    text,
    fill,
    line_color,
    text_color=None,
    size=9.0,
    bold=True,
    font_name=FONT_SANS,
    line_pt=1.0,
    radius=0.45,
):
    shp = add_rect(slide, x, y, w, h, fill=fill, line_color=line_color, line_pt=line_pt, rounded=True, radius=radius)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = text_color if text_color is not None else C["text"]
    return shp


def _set_ln_extras(shape, dashed=None, head_arrow=False, tail_arrow=False, arrow_w="med", arrow_len="med"):
    spPr = shape._element.spPr
    ln = spPr.find(qn("a:ln"))
    if ln is None:
        ln = etree.SubElement(spPr, qn("a:ln"))
    for tag in ("a:prstDash", "a:round", "a:headEnd", "a:tailEnd"):
        el = ln.find(qn(tag))
        if el is not None:
            ln.remove(el)
    if dashed:
        pd = etree.SubElement(ln, qn("a:prstDash"))
        pd.set("val", dashed)
    etree.SubElement(ln, qn("a:round"))
    if head_arrow:
        he = etree.SubElement(ln, qn("a:headEnd"))
        he.set("type", "triangle")
        he.set("w", arrow_w)
        he.set("len", arrow_len)
    if tail_arrow:
        te = etree.SubElement(ln, qn("a:tailEnd"))
        te.set("type", "triangle")
        te.set("w", arrow_w)
        te.set("len", arrow_len)


def add_line(
    slide,
    x1,
    y1,
    x2,
    y2,
    color=None,
    width_pt=1.2,
    dashed=None,
    head_arrow=False,
    tail_arrow=False,
    arrow_w="med",
    arrow_len="med",
):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    no_shadow(conn)
    conn.line.color.rgb = color if color is not None else C["border_main"]
    conn.line.width = Pt(width_pt)
    _set_ln_extras(
        conn,
        dashed=dashed,
        head_arrow=head_arrow,
        tail_arrow=tail_arrow,
        arrow_w=arrow_w,
        arrow_len=arrow_len,
    )
    return conn


def add_polyline(slide, pts, color, width_pt=1.5, dashed=None, close=False, fill=None):
    builder = slide.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
    builder.add_line_segments([(Inches(px), Inches(py)) for px, py in pts[1:]], close=close)
    shp = builder.convert_to_shape()
    set_shape_style(shp, fill=fill if close else None, line_color=color, line_pt=width_pt)
    if dashed:
        _set_ln_extras(shp, dashed=dashed)
    return shp


def add_polygon(slide, pts, fill, line_color=None, line_pt=0.9):
    return add_polyline(slide, pts, color=line_color, width_pt=line_pt, close=True, fill=fill)


def add_icon(slide, name, cx, cy, max_w, max_h):
    """Place a transparent Nano Banana PNG icon preserving exact aspect ratio."""
    path = ASSETS / f"{name}_clean.png"
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(cx - w / 2), Inches(cy - h / 2), width=Inches(w), height=Inches(h))
    no_shadow(pic)
    return pic


# ---------------------------------------------------------------------------
# Vector Diagram Primitives (spectra, 3D slabs, GNN graph, AST grid, memory)
# ---------------------------------------------------------------------------

def draw_spectrum(slide, x, y, w, h, trace_color=None, second_color=None, shift_x=0.0):
    tc = trace_color or C["blue"]
    ax_x0 = x + 0.04
    ax_y0 = y + h - 0.05
    ax_w = w - 0.08
    ax_h = h - 0.08
    add_line(slide, ax_x0, ax_y0, ax_x0 + ax_w, ax_y0, color=C["text"], width_pt=1.0)
    add_line(slide, ax_x0, ax_y0, ax_x0, y + 0.03, color=C["text"], width_pt=1.0)

    profile = [
        (0.00, 0.02), (0.08, 0.04), (0.12, 0.42), (0.16, 0.05),
        (0.24, 0.03), (0.28, 0.70), (0.32, 0.06), (0.40, 0.04),
        (0.45, 0.94), (0.50, 0.08), (0.60, 0.04), (0.65, 0.78),
        (0.70, 0.06), (0.79, 0.03), (0.84, 0.48), (0.89, 0.04),
        (1.00, 0.02),
    ]
    pts1 = [(ax_x0 + px * ax_w, ax_y0 - py * ax_h) for px, py in profile]
    add_polyline(slide, pts1, color=tc, width_pt=1.5)
    if second_color is not None:
        pts2 = [(min(ax_x0 + ax_w, ax_x0 + px * ax_w + shift_x), ax_y0 - py * ax_h * 0.92) for px, py in profile]
        add_polyline(slide, pts2, color=second_color, width_pt=1.4)


def draw_3d_slab(slide, x, y, w, h, dx=0.08, dy=-0.06):
    top_pts = [(x, y), (x + dx, y + dy), (x + w + dx, y + dy), (x + w, y)]
    add_polygon(slide, top_pts, fill=C["blue_top"], line_color=C["blue"], line_pt=1.0)
    side_pts = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    add_polygon(slide, side_pts, fill=C["blue_side"], line_color=C["blue"], line_pt=1.0)
    add_rect(slide, x, y, w, h, fill=C["blue_ice"], line_color=C["blue"], line_pt=1.05)


def draw_lineage_graph(slide, x, y, w, h):
    """Clean GNN-style node-and-edge cluster graph."""
    src_nodes = [(0.18, 0.28), (0.31, 0.19), (0.36, 0.36), (0.22, 0.46), (0.14, 0.38)]
    src_edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 3), (1, 3)]
    tgt_nodes = [
        (0.68, 0.22, C["ochre"]), (0.82, 0.16, C["ochre"]), (0.87, 0.34, C["ochre"]), (0.72, 0.38, C["ochre"]),
        (0.58, 0.68, C["rust"]), (0.72, 0.62, C["rust"]), (0.82, 0.78, C["rust"]), (0.64, 0.84, C["rust"]),
        (0.24, 0.76, C["purple"]), (0.37, 0.72, C["purple"]), (0.32, 0.88, C["purple"]),
    ]
    tgt_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0), (0, 2),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (8, 9), (9, 10), (10, 8),
        (3, 5), (9, 4),
    ]
    add_line(slide, x + src_nodes[2][0] * w, y + src_nodes[2][1] * h, x + tgt_nodes[0][0] * w, y + tgt_nodes[0][1] * h, color=C["border_sub"], width_pt=0.9, dashed="dash")
    add_oval(slide, x + 0.06 * w, y + 0.08 * h, 0.38 * w, 0.48 * h, fill=C["teal_soft"], line_color=C["teal"], line_pt=0.9)

    for i, j in src_edges:
        add_line(slide, x + src_nodes[i][0] * w, y + src_nodes[i][1] * h, x + src_nodes[j][0] * w, y + src_nodes[j][1] * h, color=C["teal_mid"], width_pt=0.9)
    for i, j in tgt_edges:
        add_line(slide, x + tgt_nodes[i][0] * w, y + tgt_nodes[i][1] * h, x + tgt_nodes[j][0] * w, y + tgt_nodes[j][1] * h, color=C["border_sub"], width_pt=0.9)
    nr = 0.068
    for nx, ny in src_nodes:
        add_oval(slide, x + nx * w - nr / 2, y + ny * h - nr / 2, nr, nr, fill=C["teal"], line_color=C["white"], line_pt=0.6)
    for nx, ny, col in tgt_nodes:
        add_oval(slide, x + nx * w - nr / 2, y + ny * h - nr / 2, nr, nr, fill=col, line_color=C["white"], line_pt=0.6)


def draw_panel_grid(slide, x, y, w, h):
    """Crisp color-coded 3x4 R/S AST matrix."""
    rows = [
        ("EC", ["R", "S", "R", "S"]),
        ("KP", ["S", "R", "R", "·"]),
        ("SA", ["R", "S", "·", "·"]),
    ]
    cw = 0.25
    ch = 0.25
    gx = x + 0.38
    gy = y + 0.04
    for r_i, (sp, vals) in enumerate(rows):
        ry = gy + r_i * (ch + 0.05)
        add_text(slide, x, ry, 0.35, ch, sp, size=9.0, bold=True, color=C["text"], valign=MSO_ANCHOR.MIDDLE, margin=0.0)
        for c_i, v in enumerate(vals):
            cx = gx + c_i * (cw + 0.04)
            if v == "R":
                fc, bc, tc = C["rust_soft"], C["rust"], C["rust"]
            elif v == "S":
                fc, bc, tc = C["teal_soft"], C["teal"], C["teal"]
            else:
                fc, bc, tc = C["lightgrey"], C["border_sub"], C["muted"]
            box = add_rect(slide, cx, ry, cw, ch, fill=fc, line_color=bc, line_pt=0.8, rounded=True, radius=0.18)
            tf = box.text_frame
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            run = p.add_run()
            run.text = v
            run.font.name = FONT_SANS
            run.font.size = Pt(9.0)
            run.font.bold = True
            run.font.color.rgb = tc


# ---------------------------------------------------------------------------
# Panel Builders
# ---------------------------------------------------------------------------

def build_panel_a(slide, x, y, w, h):
    add_rect(slide, x, y, w, h, fill=C["white"], line_color=C["border_main"], line_pt=1.8, rounded=True, radius=0.035)
    add_text(slide, x + 0.12, y + 0.10, w - 0.24, 0.34, "Evaluation Hygiene", font_name=FONT_SERIF, size=15.5, bold=True, align=PP_ALIGN.CENTER)

    ix = x + 0.15
    iw = w - 0.30

    # Zone 1: Hospitals & Pathogens -> MALDI-TOF
    add_text(slide, ix, y + 0.50, iw, 0.22, "DRIAMS · 4 Hospitals · 54k Isolates", size=9.2, bold=True, color=C["muted"], align=PP_ALIGN.CENTER, margin=0.0)
    add_icon(slide, "hospital_source", ix + 0.62, y + 1.08, 1.06, 0.64)
    add_line(slide, ix + 1.24, y + 1.08, ix + 1.72, y + 1.08, color=C["teal"], width_pt=1.6, dashed="dash", tail_arrow=True, arrow_w="med", arrow_len="med")
    add_icon(slide, "hospital_target", ix + 2.36, y + 1.08, 1.08, 0.64)
    add_text(slide, ix + 0.14, y + 1.42, 0.96, 0.22, "A '17", size=9.2, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)
    add_text(slide, ix + 1.78, y + 1.42, 1.16, 0.22, "B / C / D '18", size=9.2, bold=True, color=C["rust"], align=PP_ALIGN.CENTER, margin=0.0)

    # Pathogens -> Spectrum
    add_icon(slide, "bacteria_ecoli", ix + 0.42, y + 2.00, 0.78, 0.46)
    add_icon(slide, "bacteria_saureus", ix + 1.08, y + 2.00, 0.52, 0.50)
    add_line(slide, ix + 1.42, y + 2.00, ix + 1.68, y + 2.00, color=C["border_main"], width_pt=1.4, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    draw_spectrum(slide, ix + 1.74, y + 1.70, 1.24, 0.52, trace_color=C["blue"])
    add_text(slide, ix + 1.70, y + 2.22, 1.32, 0.22, "6,000 m/z", size=9.0, bold=True, color=C["muted"], align=PP_ALIGN.CENTER, margin=0.0)

    # Hairline divider
    add_line(slide, ix, y + 2.50, ix + iw, y + 2.50, color=C["hairline"], width_pt=1.0)

    # Zone 2: Split Protocol Audit
    add_text(slide, ix, y + 2.58, iw, 0.25, "Site-Leakage Audit", font_name=FONT_SERIF, size=11.0, bold=True, align=PP_ALIGN.CENTER, margin=0.0)

    mw = (iw - 0.14) / 2
    my = y + 2.89
    mh = 1.28

    # Left: Mixed Split
    add_rect(slide, ix, my, mw, mh, fill=C["rust_soft"], line_color=C["rust_border"], line_pt=1.1, rounded=True, radius=0.06)
    add_text(slide, ix + 0.04, my + 0.06, mw - 0.08, 0.24, "✗ Mixed Split", size=9.5, bold=True, color=C["rust"], align=PP_ALIGN.CENTER, margin=0.0)
    for idx_d, dc in enumerate([C["teal"], C["ochre"], C["cyan"], C["rust"]]):
        add_oval(slide, ix + 0.24 + idx_d * 0.26, my + 0.38, 0.13, 0.13, fill=dc, line_color=C["white"], line_pt=0.6)
    add_text(slide, ix + 0.04, my + 0.60, mw - 0.08, 0.34, "0.764", size=14.0, bold=True, color=C["rust"], align=PP_ALIGN.CENTER, margin=0.0)
    add_text(slide, ix + 0.04, my + 0.96, mw - 0.08, 0.24, "+0.115 leak", size=9.2, bold=True, color=C["rust"], align=PP_ALIGN.CENTER, margin=0.0)

    # Right: Site-Isolated
    rx = ix + mw + 0.14
    add_rect(slide, rx, my, mw, mh, fill=C["green_soft"], line_color=C["green_border"], line_pt=1.1, rounded=True, radius=0.06)
    add_text(slide, rx + 0.04, my + 0.06, mw - 0.08, 0.24, "✓ Isolated", size=9.5, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)
    add_oval(slide, rx + 0.24, my + 0.38, 0.13, 0.13, fill=C["teal"], line_color=C["white"], line_pt=0.6)
    add_oval(slide, rx + 0.42, my + 0.38, 0.13, 0.13, fill=C["teal"], line_color=C["white"], line_pt=0.6)
    add_line(slide, rx + mw * 0.50, my + 0.34, rx + mw * 0.50, my + 0.55, color=C["text"], width_pt=1.4)
    add_oval(slide, rx + 0.84, my + 0.38, 0.13, 0.13, fill=C["ochre"], line_color=C["white"], line_pt=0.6)
    add_oval(slide, rx + 1.02, my + 0.38, 0.13, 0.13, fill=C["rust"], line_color=C["white"], line_pt=0.6)
    add_text(slide, rx + 0.04, my + 0.60, mw - 0.08, 0.34, "0.648", size=14.0, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)
    add_text(slide, rx + 0.04, my + 0.96, mw - 0.08, 0.24, "Honest", size=9.2, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)

    # Hairline divider
    add_line(slide, ix, y + 4.28, ix + iw, y + 4.28, color=C["hairline"], width_pt=1.0)

    # Zone 3: Label-Free AUROC Bars
    add_text(slide, ix, y + 4.36, iw, 0.25, "Label-Free AUROC", font_name=FONT_SERIF, size=11.0, bold=True, align=PP_ALIGN.CENTER, margin=0.0)

    bx0 = ix + 0.90
    bw_max = iw - 0.96
    by0 = y + 4.70
    rh = 0.28
    rg = 0.10

    def val_to_x(v):
        return bx0 + ((v - 0.38) / 0.56) * bw_max

    rx50 = val_to_x(0.50)
    add_line(slide, rx50, by0 - 0.03, rx50, by0 + 3 * rh + 2 * rg + 0.03, color=C["grey"], width_pt=0.9, dashed="dash")

    bars = [
        ("Pooled", 0.880, C["rust"], "0.88"),
        ("Per-task", 0.515, C["grey"], "0.52"),
        ("Baselines", 0.633, C["teal"], "0.63"),
    ]
    for i, (lbl, val, col, vtxt) in enumerate(bars):
        ry_b = by0 + i * (rh + rg)
        add_text(slide, ix, ry_b, 0.84, rh, lbl, size=9.2, bold=(i == 2), color=C["text"], align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE, margin=0.0)
        bw = max(0.10, val_to_x(val) - bx0)
        add_rect(slide, bx0, ry_b + 0.02, bw, rh - 0.04, fill=col, rounded=True, radius=0.22)
        if i == 0:
            add_text(slide, bx0 + 0.04, ry_b, bw - 0.10, rh, vtxt, size=9.2, bold=True, color=C["white"], align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE, margin=0.0)
        else:
            add_text(slide, bx0 + bw + 0.06, ry_b, 0.62, rh, vtxt, size=9.2, bold=True, color=col, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, margin=0.0)

    add_text(slide, ix, y + 5.76, iw, 0.24, "22 methods plateau ≤ 0.633", size=9.2, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)


def build_panel_b(slide, x, y, w, h):
    add_rect(slide, x, y, w, h, fill=C["white"], line_color=C["border_main"], line_pt=1.8, rounded=True, radius=0.035)
    add_text(slide, x + 0.12, y + 0.10, w - 0.24, 0.34, "Transfer Failure", font_name=FONT_SERIF, size=15.5, bold=True, align=PP_ALIGN.CENTER)

    ix = x + 0.15
    iw = w - 0.30

    # Band 1: Spectral Shift
    b1_y = y + 0.56
    add_text(slide, ix, b1_y, iw, 0.25, "1. Spectral Shift", font_name=FONT_SERIF, size=11.0, bold=True, color=C["text"], margin=0.0)
    draw_spectrum(slide, ix + 0.02, b1_y + 0.36, 1.62, 1.05, trace_color=C["blue"], second_color=C["amber"], shift_x=0.085)
    add_line(slide, ix + 0.14, b1_y + 0.35, ix + 0.36, b1_y + 0.35, color=C["blue"], width_pt=2.0)
    add_text(slide, ix + 0.40, b1_y + 0.25, 0.45, 0.22, "A17", size=9.0, bold=True, color=C["blue"], margin=0.0)
    add_line(slide, ix + 0.90, b1_y + 0.35, ix + 1.12, b1_y + 0.35, color=C["amber"], width_pt=2.0)
    add_text(slide, ix + 1.16, b1_y + 0.25, 0.45, 0.22, "B18", size=9.0, bold=True, color=C["amber"], margin=0.0)

    add_text(slide, ix + 1.72, b1_y + 0.34, 1.32, 0.34, "Δ ≈ 1 bin", size=12.5, bold=True, color=C["text"], align=PP_ALIGN.CENTER, margin=0.0)
    add_pill(slide, ix + 1.72, b1_y + 0.78, 1.32, 0.56, "Shift fix:\nKP −0.092", fill=C["rust_soft"], line_color=C["rust_border"], text_color=C["rust"], size=9.2, radius=0.18)

    add_line(slide, ix, y + 2.28, ix + iw, y + 2.28, color=C["hairline"], width_pt=1.0)

    # Band 2: Clonal Turnover
    b2_y = y + 2.38
    add_text(slide, ix, b2_y, iw, 0.25, "2. Clonal Turnover", font_name=FONT_SERIF, size=11.0, bold=True, color=C["text"], margin=0.0)
    draw_lineage_graph(slide, ix + 0.02, b2_y + 0.28, 1.62, 1.22)
    add_text(slide, ix + 0.02, b2_y + 1.48, 0.74, 0.22, "A17", size=9.0, bold=True, color=C["teal"], margin=0.0)
    add_text(slide, ix + 0.78, b2_y + 1.48, 0.90, 0.22, "B/C/D", size=9.0, bold=True, color=C["rust"], align=PP_ALIGN.RIGHT, margin=0.0)

    add_text(slide, ix + 1.72, b2_y + 0.36, 1.32, 0.36, "2–6%", size=14.0, bold=True, color=C["text"], align=PP_ALIGN.CENTER, margin=0.0)
    add_text(slide, ix + 1.72, b2_y + 0.72, 1.32, 0.22, "overlap", size=9.2, color=C["muted"], align=PP_ALIGN.CENTER, margin=0.0)
    add_pill(slide, ix + 1.72, b2_y + 1.04, 1.32, 0.56, "Clone ID\n0.503", fill=C["ochre_soft"], line_color=C["ochre"], text_color=C["text"], size=9.2, radius=0.18)

    add_line(slide, ix, y + 4.24, ix + iw, y + 4.24, color=C["hairline"], width_pt=1.0)

    # Band 3: Ecology Shift
    b3_y = y + 4.34
    add_text(slide, ix, b3_y, iw, 0.25, "3. Ecology Shift", font_name=FONT_SERIF, size=11.0, bold=True, color=C["text"], margin=0.0)
    add_icon(slide, "bacteria_plasmid_s", ix + 0.62, b3_y + 0.62, 1.16, 0.56)
    add_text(slide, ix + 1.24, b3_y + 0.44, 0.56, 0.34, "≈", size=16.0, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)
    add_icon(slide, "bacteria_plasmid_r", ix + 2.42, b3_y + 0.62, 1.16, 0.56)

    add_text(slide, ix + 0.04, b3_y + 0.96, 1.20, 0.22, "Hosp. A (S)", size=9.0, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)
    add_text(slide, ix + 1.80, b3_y + 0.96, 1.20, 0.22, "Hosp. D (R)", size=9.0, bold=True, color=C["rust"], align=PP_ALIGN.CENTER, margin=0.0)

    pw_b = (iw - 0.14) / 2
    add_pill(slide, ix, b3_y + 1.26, pw_b, 0.36, "r = −0.42", fill=C["rust_soft"], line_color=C["rust_border"], text_color=C["rust"], size=9.2, radius=0.30)
    add_pill(slide, ix + pw_b + 0.14, b3_y + 1.26, pw_b, 0.36, "0.72 → 0.61", fill=C["lightgrey"], line_color=C["grey"], text_color=C["text"], size=9.2, radius=0.30)


def build_panel_c(slide, x, y, w, h):
    add_rect(slide, x, y, w, h, fill=C["white"], line_color=C["border_main"], line_pt=1.8, rounded=True, radius=0.035)
    add_text(slide, x + 0.12, y + 0.10, w - 0.24, 0.34, "LocalAMR", font_name=FONT_SERIF, size=15.5, bold=True, align=PP_ALIGN.CENTER)

    ix = x + 0.16
    iw = w - 0.32

    # ======================================================================
    # Stage I: Multi-Task Base (A2017 · 3.55M)
    # ======================================================================
    s1_y, s1_h = y + 0.54, 2.34
    add_rect(slide, ix, s1_y, iw, s1_h, fill=C["blue_soft"], line_color=C["blue"], line_pt=1.1, rounded=True, radius=0.04)
    add_text(slide, ix + 0.12, s1_y + 0.06, 3.20, 0.26, "Base Model (A2017 · 3.55M)", font_name=FONT_SERIF, size=10.8, bold=True, color=C["blue"], margin=0.0)

    # Track 1: Spectrum -> 3D slabs
    t1_y = s1_y + 0.38
    draw_spectrum(slide, ix + 0.10, t1_y, 0.96, 0.54, trace_color=C["blue"])
    add_text(slide, ix + 0.06, t1_y + 0.54, 1.04, 0.22, "6,000 m/z", size=9.0, bold=True, color=C["text"], align=PP_ALIGN.CENTER, margin=0.0)
    add_line(slide, ix + 1.10, t1_y + 0.28, ix + 1.32, t1_y + 0.28, color=C["blue"], width_pt=1.3, tail_arrow=True, arrow_w="sm", arrow_len="sm")

    slab_specs = [
        (ix + 1.36, t1_y + 0.04, 0.24, 0.48),
        (ix + 1.72, t1_y + 0.10, 0.22, 0.36),
        (ix + 2.06, t1_y + 0.16, 0.19, 0.24),
    ]
    for sx, sy, sw, sh in slab_specs:
        draw_3d_slab(slide, sx, sy, sw, sh, dx=0.07, dy=-0.05)
    add_text(slide, ix + 1.30, t1_y + 0.54, 1.10, 0.22, "MLP (256-d)", size=9.0, bold=True, color=C["blue"], align=PP_ALIGN.CENTER, margin=0.0)

    # Track 2: Antibiotic Mol -> Drug (128-d)
    t2_y = s1_y + 1.20
    add_icon(slide, "antibiotic_mol", ix + 0.58, t2_y + 0.24, 0.88, 0.46)
    add_line(slide, ix + 1.10, t2_y + 0.24, ix + 1.34, t2_y + 0.24, color=C["teal"], width_pt=1.3, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    add_pill(slide, ix + 1.36, t2_y + 0.04, 1.02, 0.40, "Drug (128)", fill=C["teal_soft"], line_color=C["teal"], text_color=C["teal"], size=9.2, radius=0.22)

    # Track 3: Species -> Species (32-d)
    t3_y = s1_y + 1.76
    add_icon(slide, "bacteria_ecoli", ix + 0.36, t3_y + 0.22, 0.56, 0.34)
    add_icon(slide, "bacteria_saureus", ix + 0.86, t3_y + 0.22, 0.38, 0.36)
    add_line(slide, ix + 1.10, t3_y + 0.22, ix + 1.34, t3_y + 0.22, color=C["purple"], width_pt=1.3, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    add_pill(slide, ix + 1.36, t3_y + 0.02, 1.02, 0.40, "Species (32)", fill=C["purple_soft"], line_color=C["purple"], text_color=C["purple"], size=9.2, radius=0.22)

    # Segmented Concat Bar (416-d)
    cx_bar = ix + 2.74
    cy_bar = s1_y + 0.46
    bw_bar = 0.36
    add_rect(slide, cx_bar, cy_bar, bw_bar, 0.72, fill=C["blue"], line_color=C["white"], line_pt=1.0)
    add_text(slide, cx_bar, cy_bar, bw_bar, 0.72, "256", size=9.0, bold=True, color=C["white"], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.0)
    add_rect(slide, cx_bar, cy_bar + 0.72, bw_bar, 0.44, fill=C["teal"], line_color=C["white"], line_pt=1.0)
    add_text(slide, cx_bar, cy_bar + 0.72, bw_bar, 0.44, "128", size=9.0, bold=True, color=C["white"], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.0)
    add_rect(slide, cx_bar, cy_bar + 1.16, bw_bar, 0.30, fill=C["purple"], line_color=C["white"], line_pt=1.0)
    add_text(slide, cx_bar, cy_bar + 1.16, bw_bar, 0.30, "32", size=9.0, bold=True, color=C["white"], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.0)
    add_text(slide, cx_bar - 0.16, cy_bar + 1.50, bw_bar + 0.32, 0.24, "416-d", size=9.2, bold=True, color=C["text"], align=PP_ALIGN.CENTER, margin=0.0)

    add_line(slide, ix + 2.34, t1_y + 0.28, cx_bar - 0.02, cy_bar + 0.36, color=C["blue"], width_pt=1.2, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    add_line(slide, ix + 2.38, t2_y + 0.24, cx_bar - 0.02, cy_bar + 0.94, color=C["teal"], width_pt=1.2, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    add_line(slide, ix + 2.38, t3_y + 0.22, cx_bar - 0.02, cy_bar + 1.31, color=C["purple"], width_pt=1.2, tail_arrow=True, arrow_w="sm", arrow_len="sm")

    # Shared Head -> p(R)
    hx_h = cx_bar + bw_bar + 0.22
    add_line(slide, cx_bar + bw_bar, cy_bar + 0.72, hx_h - 0.02, cy_bar + 0.72, color=C["border_main"], width_pt=1.3, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    add_pill(slide, hx_h, cy_bar + 0.42, 0.92, 0.60, "Shared\nHead", fill=C["white"], line_color=C["blue"], text_color=C["text"], size=9.5, radius=0.16)

    px_o = hx_h + 1.12
    add_line(slide, hx_h + 0.92, cy_bar + 0.72, px_o - 0.02, cy_bar + 0.72, color=C["border_main"], width_pt=1.3, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    add_pill(slide, px_o, cy_bar + 0.42, 0.78, 0.60, "P(R)\nθ₀", fill=C["teal_soft"], line_color=C["teal"], text_color=C["teal"], size=10.0, radius=0.18)

    # ======================================================================
    # Stage Transition
    # ======================================================================
    s2_y = s1_y + s1_h + 0.34
    s2_h = (y + h - 0.14) - s2_y
    mid_x = ix + iw * 0.50
    add_line(slide, mid_x, s1_y + s1_h, mid_x, s2_y - 0.01, color=C["teal"], width_pt=2.0, tail_arrow=True, arrow_w="med", arrow_len="med")
    add_pill(slide, mid_x + 0.12, s1_y + s1_h + 0.04, 1.05, 0.26, "Init θ₀", fill=C["teal_soft"], line_color=C["teal"], text_color=C["teal"], size=9.5)

    # ======================================================================
    # Stage II: Local Panel Adaptation (EventFormer-inspired)
    # ======================================================================
    add_rect(slide, ix, s2_y, iw, s2_h, fill=C["green_soft"], line_color=C["green"], line_pt=1.1, rounded=True, radius=0.04)
    add_text(slide, ix + 0.12, s2_y + 0.06, 4.40, 0.26, "Local Panel Adaptation (k = 25–200 / species)", font_name=FONT_SERIF, size=10.8, bold=True, color=C["teal"], margin=0.0)

    col_y = s2_y + 0.40
    col_h = s2_h - 0.50

    # Col 1: Target Hospital + Petri AST + 3x4 Grid
    c1x, c1w = ix + 0.12, 1.56
    add_icon(slide, "hospital_target", c1x + 0.42, col_y + 0.26, 0.78, 0.48)
    add_icon(slide, "petri_ast", c1x + 1.16, col_y + 0.26, 0.52, 0.52)
    draw_panel_grid(slide, c1x + 0.02, col_y + 0.60, c1w - 0.04, 0.94)
    add_pill(slide, c1x + 0.06, col_y + col_h - 0.34, c1w - 0.12, 0.30, "60% Test Locked", fill=C["white"], line_color=C["grey"], text_color=C["text"], size=9.0, radius=0.25)

    # Arrow Col 1 -> Col 2
    c2x, c2w = c1x + c1w + 0.20, 1.72
    add_line(slide, c1x + c1w, col_y + 0.96, c2x - 0.02, col_y + 0.96, color=C["teal"], width_pt=1.5, tail_arrow=True, arrow_w="sm", arrow_len="sm")

    # Col 2: Memory Bank + Update
    add_rect(slide, c2x, col_y, c2w, 1.16, fill=C["white"], line_color=C["border_main"], line_pt=1.2, rounded=True, radius=0.06)
    add_text(slide, c2x, col_y + 0.04, c2w, 0.24, "Memory", font_name=FONT_SERIF, size=11.0, bold=True, color=C["text"], align=PP_ALIGN.CENTER, margin=0.0)
    add_rect(slide, c2x + 0.12, col_y + 0.34, c2w - 0.24, 0.34, fill=C["teal"], rounded=True, radius=0.20)
    add_text(slide, c2x + 0.12, col_y + 0.34, c2w - 0.24, 0.34, "70% Local", size=9.5, bold=True, color=C["white"], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.0)
    add_rect(slide, c2x + 0.12, col_y + 0.74, c2w - 0.24, 0.32, fill=C["blue"], rounded=True, radius=0.20)
    add_text(slide, c2x + 0.12, col_y + 0.74, c2w - 0.24, 0.32, "30% A2017", size=9.5, bold=True, color=C["white"], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.0)

    add_line(slide, c2x + c2w / 2, col_y + 1.16, c2x + c2w / 2, col_y + 1.32, color=C["teal"], width_pt=1.3, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    add_pill(slide, c2x, col_y + 1.33, c2w, 0.32, "Full FT · No PL", fill=C["ochre_soft"], line_color=C["ochre"], text_color=C["text"], size=9.2, radius=0.25)
    add_pill(slide, c2x + 0.08, col_y + col_h - 0.36, c2w - 0.16, 0.34, "LocalAMR (θ*)", fill=C["teal"], line_color=C["teal"], text_color=C["white"], size=10.0, radius=0.25)

    # Arrow Col 2 -> Col 3
    c3x, c3w = c2x + c2w + 0.20, (ix + iw - 0.12) - (c2x + c2w + 0.20)
    add_line(slide, c2x + c2w, col_y + 1.00, c3x - 0.02, col_y + 1.00, color=C["teal"], width_pt=1.5, tail_arrow=True, arrow_w="sm", arrow_len="sm")

    # Col 3: Minimalist Dual Sparklines & Bold Metrics
    add_rect(slide, c3x, col_y, c3w, col_h, fill=C["white"], line_color=C["border_sub"], line_pt=1.0, rounded=True, radius=0.06)
    xs_k = [c3x + 0.24, c3x + c3w * 0.50, c3x + c3w - 0.24]

    # Top sparkline: ΔAUC +0.059
    add_text(slide, c3x + 0.06, col_y + 0.06, c3w - 0.12, 0.24, "ΔAUC +0.059", size=10.5, bold=True, color=C["green"], align=PP_ALIGN.CENTER, margin=0.0)
    ys_a = [col_y + 0.72, col_y + 0.56, col_y + 0.36]
    add_polyline(slide, list(zip(xs_k, ys_a)), color=C["green"], width_pt=2.0)
    for kx, ky in zip(xs_k, ys_a):
        add_oval(slide, kx - 0.045, ky - 0.045, 0.09, 0.09, fill=C["green"], line_color=C["white"], line_pt=0.7)

    # Bottom sparkline: ECE -45%
    add_text(slide, c3x + 0.06, col_y + 0.92, c3w - 0.12, 0.24, "ECE −45%", size=10.5, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)
    ys_e = [col_y + 1.24, col_y + 1.44, col_y + 1.56]
    add_polyline(slide, list(zip(xs_k, ys_e)), color=C["teal"], width_pt=2.0)
    for kx, ky in zip(xs_k, ys_e):
        add_oval(slide, kx - 0.045, ky - 0.045, 0.09, 0.09, fill=C["teal"], line_color=C["white"], line_pt=0.7)

    add_text(slide, c3x + 0.04, col_y + 1.62, c3w - 0.08, 0.20, "k = 25 → 200", size=9.0, bold=True, color=C["muted"], align=PP_ALIGN.CENTER, margin=0.0)
    add_pill(slide, c3x + 0.08, col_y + col_h - 0.34, c3w - 0.16, 0.30, "Site +0.076", fill=C["teal_soft"], line_color=C["teal"], text_color=C["teal"], size=9.5, radius=0.25)


def build_panel_d(slide, x, y, w, h):
    add_rect(slide, x, y, w, h, fill=C["white"], line_color=C["border_main"], line_pt=1.8, rounded=True, radius=0.035)
    add_text(slide, x + 0.12, y + 0.10, w - 0.24, 0.34, "Boundaries", font_name=FONT_SERIF, size=15.5, bold=True, align=PP_ALIGN.CENTER)

    ix = x + 0.15
    iw = w - 0.30

    # 1. Reverse & Multi-Year
    t1_y = y + 0.56
    add_text(slide, ix, t1_y, iw, 0.24, "1. Reverse & Multi-Year", font_name=FONT_SERIF, size=10.8, bold=True, margin=0.0)
    add_icon(slide, "hospital_target", ix + 0.34, t1_y + 0.62, 0.62, 0.42)
    add_line(slide, ix + 0.68, t1_y + 0.62, ix + 1.00, t1_y + 0.62, color=C["teal"], width_pt=1.4, head_arrow=True, tail_arrow=True, arrow_w="sm", arrow_len="sm")
    add_icon(slide, "hospital_source", ix + 1.34, t1_y + 0.62, 0.62, 0.42)
    add_text(slide, ix + 0.04, t1_y + 0.90, 1.56, 0.20, "D ⇄ A/B/C", size=9.0, bold=True, color=C["muted"], align=PP_ALIGN.CENTER, margin=0.0)
    add_text(slide, ix + 1.72, t1_y + 0.36, 1.24, 0.34, "+0.042", size=13.5, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)
    add_text(slide, ix + 1.66, t1_y + 0.74, 1.32, 0.24, "A15–17: 0.63", size=9.0, bold=True, color=C["muted"], align=PP_ALIGN.CENTER, margin=0.0)

    add_line(slide, ix, y + 1.76, ix + iw, y + 1.76, color=C["hairline"], width_pt=1.0)

    # 2. Cluster Sampling
    t2_y = y + 1.84
    add_text(slide, ix, t2_y, iw, 0.24, "2. Cluster Sampling", font_name=FONT_SERIF, size=10.8, bold=True, margin=0.0)
    add_oval(slide, ix + 0.26, t2_y + 0.34, 0.64, 0.60, fill=C["ochre_soft"], line_color=C["ochre"], line_pt=1.1)
    for dx, dy in [(0.16, 0.14), (0.36, 0.12), (0.26, 0.28), (0.42, 0.32), (0.18, 0.42)]:
        add_oval(slide, ix + 0.26 + dx, t2_y + 0.34 + dy, 0.09, 0.09, fill=C["ochre"], line_color=C["white"], line_pt=0.5)
    add_oval(slide, ix + 1.02, t2_y + 0.46, 0.36, 0.36, fill=C["blue_ice"], line_color=C["blue"], line_pt=1.0)
    add_text(slide, ix + 1.72, t2_y + 0.34, 1.24, 0.34, "+0.050", size=13.5, bold=True, color=C["teal"], align=PP_ALIGN.CENTER, margin=0.0)
    add_text(slide, ix + 1.68, t2_y + 0.72, 1.30, 0.24, "13/13 pos", size=9.0, bold=True, color=C["muted"], align=PP_ALIGN.CENTER, margin=0.0)

    add_line(slide, ix, y + 2.90, ix + iw, y + 2.90, color=C["hairline"], width_pt=1.0)

    # 3. Mechanism (k=200)
    t3_y = y + 2.98
    add_text(slide, ix, t3_y, iw, 0.24, "3. Mechanism (k = 200)", font_name=FONT_SERIF, size=10.8, bold=True, margin=0.0)
    bx0 = ix + 0.94
    bw_max = iw - 1.56
    by0 = t3_y + 0.32
    rh = 0.23
    rg = 0.07
    mech_rows = [
        ("Prior/Clone", 0.001, C["grey"], "~0.00"),
        ("Gate", 0.014, C["cyan"], "+0.014"),
        ("XGB", 0.023, C["blue"], "+0.023"),
        ("Full FT", 0.059, C["teal"], "+0.059"),
    ]
    add_line(slide, bx0, by0 - 0.02, bx0, by0 + 4 * rh + 3 * rg + 0.02, color=C["text"], width_pt=1.0)
    for i, (lbl, val, col, vtxt) in enumerate(mech_rows):
        ry_m = by0 + i * (rh + rg)
        is_last = i == 3
        add_text(slide, ix, ry_m, 0.88, rh, lbl, size=9.0, bold=is_last, color=col if is_last else C["text"], align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE, margin=0.0)
        bw = max(0.05, (val / 0.062) * bw_max)
        add_rect(slide, bx0, ry_m + 0.02, bw, rh - 0.04, fill=col, rounded=True, radius=0.20)
        add_text(slide, bx0 + bw + 0.06, ry_m, 0.60, rh, vtxt, size=9.0, bold=is_last, color=col, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, margin=0.0)

    # 4. Clinical Limit (Caution Box)
    t4_y = y + 4.58
    t4_h = (y + h - 0.14) - t4_y
    add_rect(slide, ix, t4_y, iw, t4_h, fill=C["rust_soft"], line_color=C["rust"], line_pt=1.4, rounded=True, radius=0.06)
    add_text(slide, ix + 0.10, t4_y + 0.08, iw - 0.20, 0.26, "4. Clinical Limit (Youden)", font_name=FONT_SERIF, size=10.8, bold=True, color=C["rust"], align=PP_ALIGN.CENTER, margin=0.0)

    # Split bar: Sens 0.25 | VME 0.75
    sb_x, sb_y, sb_w, sb_h = ix + 0.12, t4_y + 0.42, iw - 0.24, 0.30
    s_w = sb_w * 0.30  # slight visual minimum so 9 pt text fits cleanly
    v_w = sb_w - s_w
    add_rect(slide, sb_x, sb_y, s_w, sb_h, fill=C["teal"], line_color=C["white"], line_pt=0.8)
    add_text(slide, sb_x, sb_y, s_w, sb_h, "Sens 0.25", size=9.0, bold=True, color=C["white"], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.0)
    add_rect(slide, sb_x + s_w, sb_y, v_w, sb_h, fill=C["rust"], line_color=C["white"], line_pt=0.8)
    add_text(slide, sb_x + s_w, sb_y, v_w, sb_h, "VME (False-S) 0.75", size=9.0, bold=True, color=C["white"], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.0)

    pw_c = (iw - 0.30) / 2
    py_c = t4_y + 0.84
    ph_c = t4_h - 0.94
    add_pill(slide, ix + 0.10, py_c, pw_c, ph_c, "✓ Ranking", fill=C["green_soft"], line_color=C["green"], text_color=C["teal"], size=9.5, radius=0.28)
    add_pill(slide, ix + 0.20 + pw_c, py_c, pw_c, ph_c, "✗ Replace AST", fill=C["white"], line_color=C["rust"], text_color=C["rust"], size=9.5, radius=0.28)


# ---------------------------------------------------------------------------
# Main assembly & COM export
# ---------------------------------------------------------------------------

def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(16.8)
    prs.slide_height = Inches(6.8)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = C["bg"]

    panels = [
        ("a", 0.22, 3.30, build_panel_a),
        ("b", 3.78, 3.35, build_panel_b),
        ("c", 7.39, 5.65, build_panel_c),
        ("d", 13.30, 3.28, build_panel_d),
    ]
    top_y = 0.18
    panel_h = 6.08

    for lbl, px, pw, fn in panels:
        fn(slide, px, top_y, pw, panel_h)
        add_text(
            slide,
            px,
            top_y + panel_h + 0.06,
            pw,
            0.34,
            f"({lbl})",
            font_name=FONT_SANS,
            size=14.0,
            bold=True,
            color=C["text"],
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
            margin=0.0,
        )

    arrow_y = top_y + panel_h / 2
    for gx1, gx2 in [(3.52, 3.78), (7.13, 7.39), (13.04, 13.30)]:
        add_line(
            slide,
            gx1 + 0.02,
            arrow_y,
            gx2 - 0.02,
            arrow_y,
            color=C["border_main"],
            width_pt=2.2,
            tail_arrow=True,
            arrow_w="med",
            arrow_len="med",
        )

    prs.save(str(OUT_PPTX))
    print(f"Saved PPTX: {OUT_PPTX}")


def export_pdf_and_png(dpi: int = 300):
    import win32com.client

    abs_pptx = str(OUT_PPTX.resolve())
    abs_pdf = str(OUT_PDF.resolve())

    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = None
    try:
        pres = app.Presentations.Open(abs_pptx, ReadOnly=True, Untitled=False, WithWindow=False)
        pres.SaveAs(abs_pdf, 32)
    finally:
        if pres is not None:
            pres.Close()
        app.Quit()
        time.sleep(0.5)

    doc = fitz.open(abs_pdf)
    try:
        page = doc[0]
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        pix.save(str(OUT_PNG))
        print(f"Saved PDF: {OUT_PDF}")
        print(f"Saved PNG: {OUT_PNG} ({pix.width}x{pix.height} px)")
    finally:
        doc.close()


if __name__ == "__main__":
    build_presentation()
    export_pdf_and_png(dpi=300)
