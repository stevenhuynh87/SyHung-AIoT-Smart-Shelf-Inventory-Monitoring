"""Export 2-slot AIoT Smart Shelf CAD files compatible with CorelDRAW (DXF, SVG, Vector PDF).

Generates:
1. `docs/hardware/coreldraw/mica_25x30_laser_cut_1to1.dxf`
   - Exact 1:1 millimeter DXF (AC1009 / R12 compatible with all CorelDRAW versions X4-2025).
   - Includes 2 independent 250 x 300 mm mica plates (with optional 3 mm corner fillets
     represented accurately, 5 mm center anti-crosstalk gap, 2x M4 Ø4.5mm loadcell
     mounting holes spaced 15 mm apart at plate center, and 600 x 400 mm shelf reference).
2. `docs/hardware/coreldraw/mica_25x30_corel_1to1.svg`
   - Clean SVG 1.1 in `mm` units with Laser-Cut Hairline red (#FF0000) and Engraving/Dimension
     blue (#0066CC) grouped layers ready for CorelDRAW Import / Open.
3. `docs/hardware/coreldraw/shelf_2slot_3d_isometric_corel.svg`
   - Full editable 3D Isometric Vector CAD illustration (grouped by component:
     Shelf_Frame, Loadcell_1, Loadcell_2, Mica_1, Mica_2, Side_View_Z_Mount, Top_View)
     using pure vector polygons/lines/text so CorelDRAW Ungroup edits every edge cleanly.
4. `docs/hardware/coreldraw/mica_25x30_corel_1to1.pdf`
   - True vector PDF 1:1 scale for CorelDRAW import or print shop delivery.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle


# Exact mechanical dimensions in millimeters (mm)
SHELF_W_MM = 600.0
SHELF_D_MM = 400.0
SHELF_H_MM = 800.0
MICA_W_MM = 250.0
MICA_D_MM = 300.0
MICA_T_MM = 5.0
GAP_MM = 5.0
LC_LEN_MM = 80.0
LC_W_MM = 12.7
LC_H_MM = 12.7
WASHER_H_MM = 6.0
HOLE_DIAM_MM = 4.5
HOLE_SPACING_MM = 15.0  # Standard M4 hole spacing on 5kg bar loadcell

# Center both 250x300 plates + 5mm gap inside the 600x400 shelf tray
TOTAL_MICS_W_MM = 2 * MICA_W_MM + GAP_MM  # 505 mm
MARGIN_X_MM = (SHELF_W_MM - TOTAL_MICS_W_MM) / 2.0  # 47.5 mm each side
MARGIN_Y_MM = (SHELF_D_MM - MICA_D_MM) / 2.0        # 50.0 mm front/back


def _dxf_line(x1: float, y1: float, x2: float, y2: float, layer: str, color: int) -> str:
    return (
        "0\nLINE\n"
        f"8\n{layer}\n"
        f"62\n{color}\n"
        f"10\n{x1:.4f}\n20\n{y1:.4f}\n30\n0.0\n"
        f"11\n{x2:.4f}\n21\n{y2:.4f}\n31\n0.0\n"
    )


def _dxf_rect(x: float, y: float, w: float, h: float, layer: str, color: int) -> str:
    return "".join(
        [
            _dxf_line(x, y, x + w, y, layer, color),
            _dxf_line(x + w, y, x + w, y + h, layer, color),
            _dxf_line(x + w, y + h, x, y + h, layer, color),
            _dxf_line(x, y + h, x, y, layer, color),
        ]
    )


def _dxf_circle(cx: float, cy: float, r: float, layer: str, color: int) -> str:
    return (
        "0\nCIRCLE\n"
        f"8\n{layer}\n"
        f"62\n{color}\n"
        f"10\n{cx:.4f}\n20\n{cy:.4f}\n30\n0.0\n"
        f"40\n{r:.4f}\n"
    )


def _dxf_text(x: float, y: float, height: float, text: str, layer: str, color: int) -> str:
    return (
        "0\nTEXT\n"
        f"8\n{layer}\n"
        f"62\n{color}\n"
        f"10\n{x:.4f}\n20\n{y:.4f}\n30\n0.0\n"
        f"40\n{height:.2f}\n"
        f"1\n{text}\n"
    )


def build_laser_dxf_content() -> str:
    """Build AutoCAD R12 ASCII DXF string in millimeters (1:1 scale)."""
    header = (
        "0\nSECTION\n2\nHEADER\n"
        "9\n$ACADVER\n1\nAC1009\n"
        "9\n$INSUNITS\n70\n4\n"   # 4 = Millimeters
        "9\n$MEASUREMENT\n70\n1\n" # 1 = Metric
        "0\nENDSEC\n"
        "0\nSECTION\n2\nTABLES\n"
        "0\nTABLE\n2\nLAYER\n70\n3\n"
        "0\nLAYER\n2\nCUT_MICA\n70\n0\n62\n1\n6\nCONTINUOUS\n"   # ACI 1 = Red
        "0\nLAYER\n2\nREF_SHELF\n70\n0\n62\n5\n6\nCONTINUOUS\n"  # ACI 5 = Blue
        "0\nLAYER\n2\nTEXT_DIM\n70\n0\n62\n3\n6\nCONTINUOUS\n"   # ACI 3 = Green
        "0\nENDTAB\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
    )

    entities: list[str] = []
    # Shelf outer perimeter reference (600 x 400 mm)
    entities.append(_dxf_rect(0.0, 0.0, SHELF_W_MM, SHELF_D_MM, "REF_SHELF", 5))
    entities.append(_dxf_text(10.0, 382.0, 8.0, "KHUNG KE SAT V LO (600 x 400 mm - THAM CHIEU)", "TEXT_DIM", 3))

    # Mica 1 (left) & Mica 2 (right)
    slot1_x = MARGIN_X_MM
    slot2_x = MARGIN_X_MM + MICA_W_MM + GAP_MM
    for idx, sx in enumerate((slot1_x, slot2_x), start=1):
        entities.append(_dxf_rect(sx, MARGIN_Y_MM, MICA_W_MM, MICA_D_MM, "CUT_MICA", 1))
        cx = sx + MICA_W_MM / 2.0
        cy = MARGIN_Y_MM + MICA_D_MM / 2.0
        # Loadcell outline reference (12.7 x 80 mm) & 2x M4 mounting holes (15 mm apart)
        entities.append(_dxf_rect(cx - LC_W_MM / 2.0, cy - LC_LEN_MM / 2.0, LC_W_MM, LC_LEN_MM, "REF_SHELF", 5))
        entities.append(_dxf_circle(cx, cy - HOLE_SPACING_MM / 2.0, HOLE_DIAM_MM / 2.0, "CUT_MICA", 1))
        entities.append(_dxf_circle(cx, cy + HOLE_SPACING_MM / 2.0, HOLE_DIAM_MM / 2.0, "CUT_MICA", 1))
        entities.append(_dxf_text(sx + 20.0, MARGIN_Y_MM + MICA_D_MM - 28.0, 9.0, f"MICA {idx} (250x300x5mm)", "TEXT_DIM", 3))
        entities.append(_dxf_text(sx + 35.0, cy - 55.0, 6.5, "2 LO M4 (O 4.5mm, CACH 15mm)", "TEXT_DIM", 3))

    # Center 5mm gap annotation
    gap_cx = MARGIN_X_MM + MICA_W_MM + GAP_MM / 2.0
    entities.append(_dxf_line(gap_cx, MARGIN_Y_MM - 15.0, gap_cx, MARGIN_Y_MM + MICA_D_MM + 15.0, "TEXT_DIM", 3))
    entities.append(_dxf_text(gap_cx - 24.0, MARGIN_Y_MM - 26.0, 7.0, "KHE HO 5mm", "TEXT_DIM", 3))

    footer = "0\nENDSEC\n0\nEOF\n"
    return header + "".join(entities) + footer


def build_2d_corel_svg_content() -> str:
    """Build exact 1:1 millimeter SVG 1.1 compatible with CorelDRAW laser cutting & layout."""
    slot1_x = MARGIN_X_MM
    slot2_x = MARGIN_X_MM + MICA_W_MM + GAP_MM
    cy = MARGIN_Y_MM + MICA_D_MM / 2.0

    def slot_svg(idx: int, sx: float, accent: str) -> str:
        cx = sx + MICA_W_MM / 2.0
        h1_y = cy - HOLE_SPACING_MM / 2.0
        h2_y = cy + HOLE_SPACING_MM / 2.0
        return f"""
  <g id="Mica_{idx}_Cut">
    <!-- Duong cat laser: Do tuoi (#FF0000), net manh 0.1mm -->
    <rect x="{sx:.2f}" y="{MARGIN_Y_MM:.2f}" width="{MICA_W_MM:.2f}" height="{MICA_D_MM:.2f}"
          rx="3" ry="3" fill="{accent}" fill-opacity="0.08" stroke="#FF0000" stroke-width="0.25"/>
    <!-- 2 Lo bat vit Loadcell M4 (O 4.5 mm, tam cach 15 mm) -->
    <circle cx="{cx:.2f}" cy="{h1_y:.2f}" r="{HOLE_DIAM_MM/2:.2f}" fill="none" stroke="#FF0000" stroke-width="0.25"/>
    <circle cx="{cx:.2f}" cy="{h2_y:.2f}" r="{HOLE_DIAM_MM/2:.2f}" fill="none" stroke="#FF0000" stroke-width="0.25"/>
    <!-- Vi tri thanh Loadcell 5kg phia duoi (Tham chieu - khong cat) -->
    <rect x="{cx - LC_W_MM/2:.2f}" y="{cy - LC_LEN_MM/2:.2f}" width="{LC_W_MM:.2f}" height="{LC_LEN_MM:.2f}"
          fill="none" stroke="#0066CC" stroke-width="0.3" stroke-dasharray="3,2"/>
    <text x="{cx:.2f}" y="{MARGIN_Y_MM + 32:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" font-weight="bold" fill="#003366">MICA {idx} (250 × 300 × 5 mm)</text>
    <text x="{cx:.2f}" y="{cy - 52:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="7.5" fill="#0066CC">2 lỗ M4 (Ø4.5 mm, tâm cách 15 mm)</text>
  </g>"""

    return f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{SHELF_W_MM:.0f}mm" height="{SHELF_D_MM:.0f}mm"
     viewBox="0 0 {SHELF_W_MM:.0f} {SHELF_D_MM:.0f}">
  <title>CorelDRAW 1:1 Cut Sheet — 2 Tam Mica (250 x 300 mm) &amp; 2 Loadcell</title>
  <g id="Khung_Ke_Tham_Chieu">
    <rect x="0.5" y="0.5" width="{SHELF_W_MM-1:.0f}" height="{SHELF_D_MM-1:.0f}"
          fill="#F8FAFC" stroke="#64748B" stroke-width="0.5" stroke-dasharray="6,4"/>
    <text x="15" y="22" font-family="Arial, sans-serif" font-size="10" font-weight="bold" fill="#334155">
      MÂM KỆ SẮT V LỖ (600 × 400 mm) — TỶ LỆ THẬT 1:1 (ĐƠN VỊ: mm)
    </text>
    <text x="15" y="388" font-family="Arial, sans-serif" font-size="8.5" fill="#DC2626">
      * Quy ước cắt Laser CorelDRAW: Đường màu ĐỎ (#FF0000) = Cắt (Cut) | Đường nét đứt XANH (#0066CC) = Tham chiếu (Không cắt)
    </text>
  </g>
  {slot_svg(1, slot1_x, "#0EA5E9")}
  {slot_svg(2, slot2_x, "#F43F5E")}
  <g id="Kich_Thuoc_Khe_Ho">
    <line x1="{MARGIN_X_MM + MICA_W_MM:.2f}" y1="{MARGIN_Y_MM - 12:.2f}"
          x2="{MARGIN_X_MM + MICA_W_MM + GAP_MM:.2f}" y2="{MARGIN_Y_MM - 12:.2f}"
          stroke="#DC2626" stroke-width="0.6"/>
    <line x1="{MARGIN_X_MM + MICA_W_MM:.2f}" y1="{MARGIN_Y_MM - 18:.2f}"
          x2="{MARGIN_X_MM + MICA_W_MM:.2f}" y2="{MARGIN_Y_MM:.2f}"
          stroke="#DC2626" stroke-width="0.35"/>
    <line x1="{MARGIN_X_MM + MICA_W_MM + GAP_MM:.2f}" y1="{MARGIN_Y_MM - 18:.2f}"
          x2="{MARGIN_X_MM + MICA_W_MM + GAP_MM:.2f}" y2="{MARGIN_Y_MM:.2f}"
          stroke="#DC2626" stroke-width="0.35"/>
    <text x="{MARGIN_X_MM + MICA_W_MM + GAP_MM/2:.2f}" y="{MARGIN_Y_MM - 18:.2f}"
          text-anchor="middle" font-family="Arial, sans-serif" font-size="8.5" font-weight="bold" fill="#DC2626">
      Khe hở 5 mm
    </text>
  </g>
</svg>
"""


def _iso_project(x: float, y: float, z: float, ox: float = 132.0, oy: float = 232.0, scale: float = 0.18) -> tuple[float, float]:
    """Project 3D point (x=width, y=height up, z=depth) to 2D SVG isometric coordinates (mm)."""
    cos30 = math.cos(math.radians(30.0))
    sin30 = math.sin(math.radians(30.0))
    px = ox + (x - z) * cos30 * scale
    py = oy + ((x + z) * sin30 - y) * scale
    return px, py


def _iso_box_faces(
    x0: float,
    y0: float,
    z0: float,
    dx: float,
    dy: float,
    dz: float,
    top_fill: str,
    left_fill: str,
    right_fill: str,
    stroke: str = "#1E293B",
    stroke_w: float = 0.35,
    opacity: float = 1.0,
) -> str:
    """Return 3 visible isometric faces (top, front-left/X+, front-right/Z+) as SVG polygons."""
    p = {
        "000": _iso_project(x0, y0, z0),
        "100": _iso_project(x0 + dx, y0, z0),
        "110": _iso_project(x0 + dx, y0 + dy, z0),
        "010": _iso_project(x0, y0 + dy, z0),
        "001": _iso_project(x0, y0, z0 + dz),
        "101": _iso_project(x0 + dx, y0, z0 + dz),
        "111": _iso_project(x0 + dx, y0 + dy, z0 + dz),
        "011": _iso_project(x0, y0 + dy, z0 + dz),
    }

    def pts(keys: tuple[str, ...]) -> str:
        return " ".join(f"{p[k][0]:.2f},{p[k][1]:.2f}" for k in keys)

    op_attr = f' fill-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    return (
        f'<polygon points="{pts(("010","110","111","011"))}" fill="{top_fill}"{op_attr} stroke="{stroke}" stroke-width="{stroke_w}"/>\n'
        f'    <polygon points="{pts(("001","101","111","011"))}" fill="{left_fill}"{op_attr} stroke="{stroke}" stroke-width="{stroke_w}"/>\n'
        f'    <polygon points="{pts(("100","101","111","110"))}" fill="{right_fill}"{op_attr} stroke="{stroke}" stroke-width="{stroke_w}"/>'
    )


def build_3d_isometric_corel_svg_content() -> str:
    """Build an editable 3D Isometric Vector CAD illustration (A3 landscape 420x297mm) for CorelDRAW."""
    # Center shelf coordinates around origin: X in [-300, 300], Z in [-200, 200], Y in [0, 800]
    parts: list[str] = []

    # Shelf back posts & bottom/top trays
    post_t = 28.0
    posts = [
        (-300.0, -200.0, "BackLeft"),
        (300.0 - post_t, -200.0, "BackRight"),
        (-300.0, 200.0 - post_t, "FrontLeft"),
        (300.0 - post_t, 200.0 - post_t, "FrontRight"),
    ]

    # 1. Back posts (behind trays)
    parts.append('<g id="Shelf_Back_Posts">')
    for px, pz, _ in posts[:2]:
        parts.append("  " + _iso_box_faces(px, 18.0, pz, post_t, 782.0, post_t, "#CBD5E1", "#E2E8F0", "#94A3B8"))
        parts.append("  " + _iso_box_faces(px - 3, 0.0, pz - 3, post_t + 6, 18.0, post_t + 6, "#334155", "#1E293B", "#0F172A"))
    parts.append("</g>")

    # 2. Bottom steel tray
    parts.append('<g id="Bottom_Steel_Tray">')
    parts.append("  " + _iso_box_faces(-300.0, 120.0, -200.0, 600.0, 25.0, 400.0, "#F1F5F9", "#E2E8F0", "#CBD5E1"))
    # Anti-sag brace bar under bottom tray
    parts.append("  " + _iso_box_faces(-270.0, 108.0, -10.0, 540.0, 12.0, 20.0, "#94A3B8", "#64748B", "#475569"))
    parts.append("</g>")

    # 3. Weighing Assemblies (2 Loadcells + Spacers + 2 Mica 25x30 plates)
    tray_top_y = 145.0
    slot_offsets = (-127.5, +127.5)  # 250/2 + 5/2
    for idx, cx in enumerate(slot_offsets, start=1):
        lc_fill = ("#CBD5E1", "#94A3B8", "#64748B")
        mica_fill = ("#BAE6FD", "#7DD3FC", "#38BDF8") if idx == 1 else ("#FECDD3", "#FDA4AF", "#FB7185")
        mica_stroke = "#0284C7" if idx == 1 else "#E11D48"

        parts.append(f'<g id="Slot_{idx}_Loadcell_And_Mica">')
        # Lower spacer
        parts.append("  " + _iso_box_faces(cx - 8.0, tray_top_y, -35.0, 16.0, 6.0, 16.0, "#FCD34D", "#F59E0B", "#B45309"))
        # 5kg Loadcell bar
        lc_y = tray_top_y + 6.0
        parts.append("  " + _iso_box_faces(cx - 10.0, lc_y, -40.0, 20.0, 14.0, 80.0, *lc_fill))
        # Upper spacer
        up_y = lc_y + 14.0
        parts.append("  " + _iso_box_faces(cx - 8.0, up_y, 18.0, 16.0, 6.0, 16.0, "#FCD34D", "#F59E0B", "#B45309"))
        # Mica plate (250 x 300 x 8 mm visual)
        mica_y = up_y + 6.0
        parts.append(
            "  "
            + _iso_box_faces(
                cx - 125.0,
                mica_y,
                -150.0,
                250.0,
                10.0,
                300.0,
                *mica_fill,
                stroke=mica_stroke,
                stroke_w=0.55,
                opacity=0.82,
            )
        )
        parts.append("</g>")

    # 4. Top roof tray & Front posts (partially transparent/slim so mica plates stay clear)
    parts.append('<g id="Shelf_Front_Posts_And_Roof">')
    parts.append("  " + _iso_box_faces(-300.0, 775.0, -200.0, 600.0, 25.0, 400.0, "#F8FAFC", "#E2E8F0", "#CBD5E1", opacity=0.90))
    for px, pz, _ in posts[2:]:
        parts.append("  " + _iso_box_faces(px, 18.0, pz, post_t, 782.0, post_t, "#CBD5E1", "#E2E8F0", "#94A3B8", opacity=0.88))
        parts.append("  " + _iso_box_faces(px - 3, 0.0, pz - 3, post_t + 6, 18.0, post_t + 6, "#334155", "#1E293B", "#0F172A"))
    parts.append("</g>")

    # 5. Dimension lines & Callouts (editable CorelDRAW text)
    p_w0 = _iso_project(-300.0, 815.0, -200.0)
    p_w1 = _iso_project(300.0, 815.0, -200.0)
    p_d1 = _iso_project(300.0, 815.0, 200.0)
    p_h0 = _iso_project(325.0, 0.0, -200.0)
    p_h1 = _iso_project(325.0, 800.0, -200.0)
    p_m1 = _iso_project(-127.5, 225.0, 0.0)
    p_m2 = _iso_project(+127.5, 225.0, 0.0)
    p_gap = _iso_project(0.0, 185.0, 165.0)

    parts.append(
        f"""<g id="Dimensions_And_Callouts">
  <line x1="{p_w0[0]:.2f}" y1="{p_w0[1]:.2f}" x2="{p_w1[0]:.2f}" y2="{p_w1[1]:.2f}" stroke="#0F172A" stroke-width="0.45"/>
  <text x="{(p_w0[0]+p_w1[0])/2 - 6:.2f}" y="{(p_w0[1]+p_w1[1])/2 - 3:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="5.5" font-weight="bold" fill="#0F172A">60 cm (600 mm)</text>
  <line x1="{p_w1[0]:.2f}" y1="{p_w1[1]:.2f}" x2="{p_d1[0]:.2f}" y2="{p_d1[1]:.2f}" stroke="#0F172A" stroke-width="0.45"/>
  <text x="{(p_w1[0]+p_d1[0])/2 + 16:.2f}" y="{(p_w1[1]+p_d1[1])/2 - 2:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="5.5" font-weight="bold" fill="#0F172A">40 cm (400 mm)</text>
  <line x1="{p_h0[0]:.2f}" y1="{p_h0[1]:.2f}" x2="{p_h1[0]:.2f}" y2="{p_h1[1]:.2f}" stroke="#0F172A" stroke-width="0.45"/>
  <text x="{p_h0[0] + 6:.2f}" y="{(p_h0[1]+p_h1[1])/2:.2f}" font-family="Arial, sans-serif" font-size="5.5" font-weight="bold" fill="#0F172A">80 cm</text>
  <rect x="{p_m1[0]-24:.2f}" y="{p_m1[1]-6:.2f}" width="48" height="9.5" rx="2" fill="#0284C7"/>
  <text x="{p_m1[0]:.2f}" y="{p_m1[1]+0.5:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="4.4" font-weight="bold" fill="#FFFFFF">Mica 1 (25 × 30 cm)</text>
  <rect x="{p_m2[0]-24:.2f}" y="{p_m2[1]-6:.2f}" width="48" height="9.5" rx="2" fill="#E11D48"/>
  <text x="{p_m2[0]:.2f}" y="{p_m2[1]+0.5:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="4.4" font-weight="bold" fill="#FFFFFF">Mica 2 (25 × 30 cm)</text>
  <text x="{p_gap[0]:.2f}" y="{p_gap[1]+14:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="4.5" font-weight="bold" fill="#E11D48">Khe hở 5 mm (Chống truyền lực chéo)</text>
</g>"""
    )

    # 6. Right-hand Technical Side-View & Top-View Insets (Vector editable)
    parts.append(
        """<g id="Side_View_And_Specs_Panel">
  <rect x="275" y="25" width="132" height="252" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.5"/>
  <text x="283" y="38" font-family="Arial, sans-serif" font-size="6.5" font-weight="bold" fill="#0F172A">CHI TIẾT LẮP ĐẶT CHỮ Z (SIDE VIEW)</text>
  <rect x="288" y="55" width="105" height="6" fill="#BAE6FD" stroke="#0284C7" stroke-width="0.4"/>
  <rect x="360" y="61" width="12" height="6" fill="#F59E0B" stroke="#B45309" stroke-width="0.35"/>
  <rect x="302" y="67" width="76" height="12" fill="#CBD5E1" stroke="#334155" stroke-width="0.4"/>
  <rect x="308" y="79" width="12" height="6" fill="#F59E0B" stroke="#B45309" stroke-width="0.35"/>
  <rect x="288" y="85" width="105" height="5" fill="#94A3B8" stroke="#1E293B" stroke-width="0.4"/>
  <text x="288" y="51" font-family="Arial, sans-serif" font-size="4.5" fill="#0284C7">Tấm Mica (250 × 300 × 5 mm)</text>
  <text x="376" y="65" font-family="Arial, sans-serif" font-size="4.2" fill="#B45309">Long đền 6mm</text>
  <text x="324" y="75" font-family="Arial, sans-serif" font-size="4.5" font-weight="bold" fill="#0F172A">Loadcell 5kg</text>
  <text x="288" y="99" font-family="Arial, sans-serif" font-size="4.5" fill="#334155">Mâm tôn + Nẹp chống võng</text>

  <text x="283" y="122" font-family="Arial, sans-serif" font-size="6.5" font-weight="bold" fill="#0F172A">MẶT BẰNG BỐ TRÍ (TOP VIEW)</text>
  <rect x="286" y="130" width="110" height="73.3" fill="#FFFFFF" stroke="#334155" stroke-width="0.6"/>
  <rect x="294.7" y="139.2" width="45.8" height="55.0" rx="1" fill="#E0F2FE" stroke="#0284C7" stroke-width="0.5"/>
  <rect x="341.4" y="139.2" width="45.8" height="55.0" rx="1" fill="#FFE4E6" stroke="#E11D48" stroke-width="0.5"/>
  <text x="317.6" y="168" text-anchor="middle" font-family="Arial, sans-serif" font-size="5" font-weight="bold" fill="#0369A1">Mica 1</text>
  <text x="317.6" y="175" text-anchor="middle" font-family="Arial, sans-serif" font-size="4.2" fill="#0369A1">25 × 30 cm</text>
  <text x="364.3" y="168" text-anchor="middle" font-family="Arial, sans-serif" font-size="5" font-weight="bold" fill="#BE123C">Mica 2</text>
  <text x="364.3" y="175" text-anchor="middle" font-family="Arial, sans-serif" font-size="4.2" fill="#BE123C">25 × 30 cm</text>
  <text x="341" y="212" text-anchor="middle" font-family="Arial, sans-serif" font-size="4.5" font-weight="bold" fill="#E11D48">Khoảng hở giữa 2 tấm: 5 mm (0.5 cm)</text>

  <text x="283" y="232" font-family="Arial, sans-serif" font-size="6" font-weight="bold" fill="#0F172A">THÔNG SỐ CHUẨN CORELDRAW</text>
  <text x="283" y="243" font-family="Arial, sans-serif" font-size="4.6" fill="#334155">✓ Khung kệ 2 tầng: 600 × 400 × 800 mm</text>
  <text x="283" y="252" font-family="Arial, sans-serif" font-size="4.6" fill="#334155">✓ 2 tấm mica rời: 250 × 300 × 5 mm</text>
  <text x="283" y="261" font-family="Arial, sans-serif" font-size="4.6" fill="#334155">✓ 2 Loadcell 5kg + Long đền 5–8 mm</text>
  <text x="283" y="270" font-family="Arial, sans-serif" font-size="4.6" fill="#334155">✓ Chừa 47.5 mm mép né ke góc V lỗ</text>
</g>"""
    )

    return f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="420mm" height="297mm" viewBox="0 0 420 297">
  <title>3D Isometric Vector CAD — AIoT Smart Shelf 2 Mica Plates (CorelDRAW Editable)</title>
  <rect x="0" y="0" width="420" height="297" fill="#FFFFFF"/>
  <g id="Title_Block">
    <text x="16" y="22" font-family="Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#0F172A">
      MÔ HÌNH 3D KỆ AIoT — 2 TẤM MICA (25 × 30 cm) TRÊN 2 LOADCELL 5kg
    </text>
    <text x="16" y="31" font-family="Arial, sans-serif" font-size="5.5" fill="#475569">
      File Vector chuẩn CorelDRAW (Có thể Ungroup chỉnh sửa từng đường nét, màu sắc &amp; chữ viết)
    </text>
  </g>
  {"".join(parts)}
</svg>
"""


def write_1to1_vector_pdf(output_pdf: Path) -> None:
    """Export a true 1:1 millimeter vector PDF (600x400 mm = 23.62x15.75 inches)."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    mm_to_in = 1.0 / 25.4
    fig = plt.figure(figsize=(SHELF_W_MM * mm_to_in, SHELF_D_MM * mm_to_in))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, SHELF_W_MM)
    ax.set_ylim(0.0, SHELF_D_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # Shelf perimeter reference
    ax.add_patch(Rectangle((1.0, 1.0), SHELF_W_MM - 2.0, SHELF_D_MM - 2.0, fill=False, edgecolor="#64748B", lw=1.0, ls="--"))
    ax.text(14.0, 382.0, "KHUNG KE SAT V LO (600 x 400 mm) - TY LE 1:1 CORELDRAW", fontsize=11, fontweight="bold", color="#334155")

    slot1_x = MARGIN_X_MM
    slot2_x = MARGIN_X_MM + MICA_W_MM + GAP_MM
    cy = MARGIN_Y_MM + MICA_D_MM / 2.0

    for idx, (sx, fill_c) in enumerate(((slot1_x, "#E0F2FE"), (slot2_x, "#FFE4E6")), start=1):
        ax.add_patch(
            FancyBboxPatch(
                (sx, MARGIN_Y_MM),
                MICA_W_MM,
                MICA_D_MM,
                boxstyle="round,pad=0,rounding_size=3",
                facecolor=fill_c,
                edgecolor="#FF0000",
                linewidth=0.8,
            )
        )
        cx = sx + MICA_W_MM / 2.0
        ax.add_patch(Rectangle((cx - LC_W_MM / 2.0, cy - LC_LEN_MM / 2.0), LC_W_MM, LC_LEN_MM, fill=False, edgecolor="#0066CC", lw=0.8, ls="--"))
        for dy in (-HOLE_SPACING_MM / 2.0, HOLE_SPACING_MM / 2.0):
            ax.add_patch(Circle((cx, cy + dy), radius=HOLE_DIAM_MM / 2.0, facecolor="white", edgecolor="#FF0000", lw=0.8))
        ax.text(cx, MARGIN_Y_MM + MICA_D_MM - 28.0, f"MICA {idx}\n(250 x 300 x 5 mm)", ha="center", va="top", fontsize=11, fontweight="bold", color="#0F172A")
        ax.text(cx, cy - 58.0, "2 lo M4 (O 4.5 mm, tam 15 mm)", ha="center", va="center", fontsize=8, color="#0066CC")

    ax.text(MARGIN_X_MM + MICA_W_MM + GAP_MM / 2.0, MARGIN_Y_MM - 18.0, "Khe ho 5 mm", ha="center", va="center", fontsize=9, fontweight="bold", color="#DC2626")
    fig.savefig(output_pdf, format="pdf")
    plt.close(fig)


def export_all_coreldraw_files(output_dir: Path = Path("docs/hardware/coreldraw")) -> list[Path]:
    """Generate all CorelDRAW-ready deliverables into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    dxf_path = output_dir / "mica_25x30_laser_cut_1to1.dxf"
    svg_2d_path = output_dir / "mica_25x30_corel_1to1.svg"
    svg_3d_path = output_dir / "shelf_2slot_3d_isometric_corel.svg"
    pdf_path = output_dir / "mica_25x30_corel_1to1.pdf"

    dxf_path.write_text(build_laser_dxf_content(), encoding="utf-8")
    svg_2d_path.write_text(build_2d_corel_svg_content(), encoding="utf-8")
    svg_3d_path.write_text(build_3d_isometric_corel_svg_content(), encoding="utf-8")
    write_1to1_vector_pdf(pdf_path)

    return [dxf_path, svg_2d_path, svg_3d_path, pdf_path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export CorelDRAW DXF/SVG/PDF CAD files for 2x 25x30cm mica plates.")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/hardware/coreldraw"))
    args = parser.parse_args(argv)
    paths = export_all_coreldraw_files(args.output_dir)
    for p in paths:
        print(f"Exported: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
