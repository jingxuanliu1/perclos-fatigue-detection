from __future__ import annotations

"""Build a 3-slide PowerPoint explaining the current PERCLOS rules.

This script creates a lightweight PPTX directly from XML so it does not require
the python-pptx package. It also extracts example images from the generated demo
videos so the slides contain real outputs from the current model.
"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import html
import os

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
ASSET_DIR = PROJECT_ROOT / "models" / "ppt_rule_images"
OUTPUT_PPTX = PROJECT_ROOT / "PERCLOS_Rules_3_Slides.pptx"

SLIDE_W = 13_333_333
SLIDE_H = 7_500_000


def emu(inches: float) -> int:
    return int(inches * 914400)


def extract_frame(video_path: Path, timestamp_sec: float, output_path: Path) -> None:
    """Save one frame from a demo MP4 as a PNG image."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(timestamp_sec * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame at {timestamp_sec}s from {video_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), frame)


def crop_image(input_path: Path, output_path: Path, x1_ratio: float, y1_ratio: float, x2_ratio: float, y2_ratio: float) -> None:
    """Crop part of a saved screenshot for slide focus."""
    image = cv2.imread(str(input_path))
    if image is None:
        raise RuntimeError(f"Could not read image: {input_path}")
    h, w = image.shape[:2]
    x1, x2 = int(w * x1_ratio), int(w * x2_ratio)
    y1, y2 = int(h * y1_ratio), int(h * y2_ratio)
    crop = image[y1:y2, x1:x2]
    cv2.imwrite(str(output_path), crop)


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def solid_fill(color: str) -> str:
    return f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'


def no_line() -> str:
    return '<a:ln><a:noFill/></a:ln>'


def text_box(
    shape_id: int,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    font_size: int = 20,
    color: str = "FFFFFF",
    bold: bool = False,
    fill: str | None = None,
) -> str:
    """Create a PowerPoint textbox shape."""
    tx = emu(x)
    ty = emu(y)
    tw = emu(w)
    th = emu(h)
    safe = esc(text)
    fill_xml = solid_fill(fill) if fill else "<a:noFill/>"
    bold_xml = ' b="1"' if bold else ""
    return f"""
    <p:sp>
      <p:nvSpPr><p:cNvPr id="{shape_id}" name="Text {shape_id}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{tx}" y="{ty}"/><a:ext cx="{tw}" cy="{th}"/></a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        {fill_xml}
        {no_line()}
      </p:spPr>
      <p:txBody>
        <a:bodyPr wrap="square" lIns="80000" tIns="50000" rIns="80000" bIns="50000"/>
        <a:lstStyle/>
        <a:p>
          <a:r>
            <a:rPr lang="en-US" sz="{font_size * 100}"{bold_xml}>{solid_fill(color)}<a:latin typeface="Aptos"/></a:rPr>
            <a:t>{safe}</a:t>
          </a:r>
        </a:p>
      </p:txBody>
    </p:sp>
    """


def rect(shape_id: int, x: float, y: float, w: float, h: float, fill: str, line: str = "FFFFFF") -> str:
    return f"""
    <p:sp>
      <p:nvSpPr><p:cNvPr id="{shape_id}" name="Box {shape_id}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>
        <a:prstGeom prst="roundRect"><a:avLst/></a:prstGeom>
        {solid_fill(fill)}
        <a:ln w="10000"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>
      </p:spPr>
    </p:sp>
    """


def picture(shape_id: int, rel_id: str, x: float, y: float, w: float, h: float) -> str:
    return f"""
    <p:pic>
      <p:nvPicPr><p:cNvPr id="{shape_id}" name="Picture {shape_id}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
      <p:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
      <p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
    </p:pic>
    """


def slide_xml(shapes: list[str], bg: str = "111827") -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr>{solid_fill(bg)}<a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {''.join(shapes)}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def rels_xml(image_rel: str | None = None, image_target: str | None = None) -> str:
    rels = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
    ]
    if image_rel and image_target:
        rels.append(
            f'<Relationship Id="{image_rel}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{image_target}"/>'
        )
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>"""


def build_deck(images: dict[str, Path]) -> None:
    """Assemble a three-slide PPTX from XML parts and image media."""
    slides = []

    slides.append(
        slide_xml(
            [
                text_box(2, 0.45, 0.30, 12.2, 0.55, "PERCLOS Rule Pipeline", 25, "FFFFFF", True),
                text_box(3, 0.55, 0.95, 4.4, 0.42, "Where the rules are defined", 14, "93C5FD", True),
                text_box(
                    4,
                    0.55,
                    1.35,
                    4.6,
                    2.65,
                    "File: src/realtime_perclos_demo_eyes.py\n\nRule functions:\n1. predict_single_eye()\n2. decide_eye_state()\n3. apply_left_eye_consistency()\n4. apply_two_eye_strong_closed_rule()\n5. combine_eye_states()\n6. calculate_perclos()",
                    13,
                    "E5E7EB",
                ),
                text_box(5, 0.55, 4.35, 4.6, 1.15, "Pipeline: video/webcam -> eye crops -> MobileNetV3 C score + EAR E score -> H rule result -> frame state -> PERCLOS.", 13, "FDE68A", False, "1F2937"),
                picture(6, "rId2", 5.25, 1.05, 7.55, 5.55),
            ]
        )
    )

    slides.append(
        slide_xml(
            [
                text_box(2, 0.45, 0.30, 12.2, 0.55, "Eye-Level Rule Values", 25, "FFFFFF", True),
                picture(3, "rId2", 0.65, 1.05, 5.55, 4.20),
                rect(4, 6.55, 1.05, 5.95, 4.85, "111827", "334155"),
                text_box(5, 6.75, 1.25, 5.45, 0.45, "What H, C, E, D mean", 18, "93C5FD", True),
                text_box(
                    6,
                    6.75,
                    1.82,
                    5.35,
                    3.35,
                    "C = MobileNetV3 closed probability\n  low C -> open, high C -> closed\n\nE = EAR landmark openness\n  lower E -> more closed\n  higher E -> more open\n\nD = dark-center/pupil helper score\n  used only as a safety clue\n\nH = final hybrid closed probability\n  after C + E + rule corrections",
                    14,
                    "E5E7EB",
                ),
                text_box(7, 0.65, 5.70, 11.85, 0.55, "Important: open 0.50 means the final label is open, and 0.50 is the displayed closed-probability debug value.", 13, "111827", False, "FDE68A"),
            ]
        )
    )

    slides.append(
        slide_xml(
            [
                text_box(2, 0.45, 0.30, 12.2, 0.55, "From Eye Rules To PERCLOS", 25, "FFFFFF", True),
                picture(3, "rId2", 0.65, 1.05, 5.7, 4.35),
                rect(4, 6.65, 0.95, 5.75, 1.05, "1F2937", "38BDF8"),
                text_box(5, 6.85, 1.12, 5.30, 0.50, "Frame-level decision", 17, "FFFFFF", True),
                text_box(6, 6.85, 1.62, 5.35, 0.35, "Both eyes closed -> frame closed. Any valid eye open -> frame open.", 11, "CBD5E1"),
                rect(7, 6.65, 2.25, 5.75, 1.15, "1F2937", "FBBF24"),
                text_box(8, 6.85, 2.42, 5.30, 0.50, "Sliding-window PERCLOS", 17, "FFFFFF", True),
                text_box(9, 6.85, 2.92, 5.35, 0.35, "Closed valid samples / all valid samples in the last 30 seconds.", 11, "CBD5E1"),
                rect(10, 6.65, 3.65, 5.75, 1.30, "1F2937", "FB7185"),
                text_box(11, 6.85, 3.82, 5.30, 0.50, "Known limitation", 17, "FFFFFF", True),
                text_box(12, 6.85, 4.32, 5.35, 0.45, "Narrow but still-open eyes can be misclassified if the recovery rule treats narrow EAR as closed.", 11, "CBD5E1"),
                text_box(13, 0.65, 5.82, 11.80, 0.55, "Next accuracy step: collect hard examples where the rule is wrong, label them, and retrain MobileNetV3.", 13, "111827", False, "BFDBFE"),
            ]
        )
    )

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
  <Override PartName="/ppt/slides/slide2.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
  <Override PartName="/ppt/slides/slide3.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
</Types>"""

    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

    presentation = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>
    <p:sldId id="256" r:id="rId2"/>
    <p:sldId id="257" r:id="rId3"/>
    <p:sldId id="258" r:id="rId4"/>
  </p:sldIdLst>
  <p:sldSz cx="13333333" cy="7500000" type="wide"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>"""

    presentation_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide2.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide3.xml"/>
  <Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>
</Relationships>"""

    master = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
  <p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles>
</p:sldMaster>"""

    master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""

    layout = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">
  <p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>
</p:sldLayout>"""

    theme = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="PERCLOS Theme">
  <a:themeElements>
    <a:clrScheme name="PERCLOS"><a:dk1><a:srgbClr val="111827"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="1F2937"/></a:dk2><a:lt2><a:srgbClr val="E5E7EB"/></a:lt2><a:accent1><a:srgbClr val="38BDF8"/></a:accent1><a:accent2><a:srgbClr val="FBBF24"/></a:accent2><a:accent3><a:srgbClr val="22C55E"/></a:accent3><a:accent4><a:srgbClr val="EF4444"/></a:accent4><a:accent5><a:srgbClr val="A78BFA"/></a:accent5><a:accent6><a:srgbClr val="14B8A6"/></a:accent6><a:hlink><a:srgbClr val="38BDF8"/></a:hlink><a:folHlink><a:srgbClr val="A78BFA"/></a:folHlink></a:clrScheme>
    <a:fontScheme name="Aptos"><a:majorFont><a:latin typeface="Aptos Display"/></a:majorFont><a:minorFont><a:latin typeface="Aptos"/></a:minorFont></a:fontScheme>
    <a:fmtScheme name="PERCLOS"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="10000"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme>
  </a:themeElements>
</a:theme>"""

    core = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>PERCLOS Rules</dc:title><dc:creator>Codex</dc:creator>
</cp:coreProperties>"""

    app = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft PowerPoint</Application><Slides>3</Slides></Properties>"""

    with ZipFile(OUTPUT_PPTX, "w", ZIP_DEFLATED) as pptx:
        pptx.writestr("[Content_Types].xml", content_types)
        pptx.writestr("_rels/.rels", root_rels)
        pptx.writestr("docProps/core.xml", core)
        pptx.writestr("docProps/app.xml", app)
        pptx.writestr("ppt/presentation.xml", presentation)
        pptx.writestr("ppt/_rels/presentation.xml.rels", presentation_rels)
        pptx.writestr("ppt/slideMasters/slideMaster1.xml", master)
        pptx.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
        pptx.writestr("ppt/slideLayouts/slideLayout1.xml", layout)
        pptx.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels_xml())
        pptx.writestr("ppt/theme/theme1.xml", theme)
        media = [
            ("rule_overview.png", images["overview"]),
            ("rule_eye_panel.png", images["eye_panel"]),
            ("rule_perclos_panel.png", images["perclos_panel"]),
        ]
        for idx, (name, path) in enumerate(media, start=1):
            pptx.write(path, f"ppt/media/{name}")
            pptx.writestr(f"ppt/slides/slide{idx}.xml", slides[idx - 1])
            pptx.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", rels_xml("rId2", name))


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    overview = ASSET_DIR / "rule_overview.png"
    eye_panel = ASSET_DIR / "rule_eye_panel.png"
    perclos_panel = ASSET_DIR / "rule_perclos_panel.png"

    source_video = MODELS_DIR / "mobilenetv3_12_full.mp4"
    extract_frame(source_video, 492.4, overview)
    crop_image(overview, eye_panel, 0.50, 0.05, 0.99, 0.70)
    crop_image(overview, perclos_panel, 0.50, 0.42, 0.99, 0.98)

    build_deck({"overview": overview, "eye_panel": eye_panel, "perclos_panel": perclos_panel})
    print(OUTPUT_PPTX)


if __name__ == "__main__":
    main()
