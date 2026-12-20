"""Tests verifying CorelDRAW CAD exports (DXF, 1:1 SVG, 3D Isometric SVG, and Vector PDF)."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import pypdf

from scripts.export_coreldraw_cad import (
    export_all_coreldraw_files,
    main as corel_export_main,
)


def test_export_all_coreldraw_files_valid_dimensions(tmp_path: Path) -> None:
    paths = export_all_coreldraw_files(tmp_path)
    assert len(paths) == 4
    dxf_path, svg_2d_path, svg_3d_path, pdf_path = paths
    for p in paths:
        assert p.exists() and p.stat().st_size > 0

    # 1. Verify DXF contains millimeter units ($INSUNITS = 4), CUT_MICA layer, and 4x M4 circles (radius 2.25mm)
    dxf_text = dxf_path.read_text(encoding="utf-8")
    assert "$INSUNITS\n70\n4" in dxf_text
    assert "CUT_MICA" in dxf_text
    assert "40\n2.2500" in dxf_text

    # 2. Verify 2D SVG is valid XML with exact 600mm x 400mm canvas and two 250x300 plates
    root_2d = ET.fromstring(svg_2d_path.read_text(encoding="utf-8"))
    assert root_2d.attrib["width"] == "600mm"
    assert root_2d.attrib["height"] == "400mm"
    assert 'width="250.00" height="300.00"' in svg_2d_path.read_text(encoding="utf-8")

    # 3. Verify 3D Isometric SVG is valid XML A3 landscape with grouped CorelDRAW layers
    svg_3d_text = svg_3d_path.read_text(encoding="utf-8")
    root_3d = ET.fromstring(svg_3d_text)
    assert root_3d.attrib["width"] == "420mm"
    assert root_3d.attrib["height"] == "297mm"
    for group_id in ("Shelf_Back_Posts", "Bottom_Steel_Tray", "Slot_1_Loadcell_And_Mica", "Slot_2_Loadcell_And_Mica", "Dimensions_And_Callouts"):
        assert f'id="{group_id}"' in svg_3d_text

    # 4. Verify Vector PDF is 600mm x 400mm (1:1 scale)
    reader = pypdf.PdfReader(str(pdf_path))
    assert len(reader.pages) == 1
    mb = reader.pages[0].mediabox
    assert abs(float(mb.width) * 25.4 / 72.0 - 600.0) < 0.2
    assert abs(float(mb.height) * 25.4 / 72.0 - 400.0) < 0.2


def test_corel_export_cli_runs_cleanly(tmp_path: Path) -> None:
    rc = corel_export_main(["--output-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "mica_25x30_laser_cut_1to1.dxf").exists()
