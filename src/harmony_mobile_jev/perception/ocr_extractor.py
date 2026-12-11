"""Local OCR-based virtual UI tree extractor for zero-tree apps (Flutter / Games).

Path 1 of the Pure-Screenshot Architecture:
  Screenshot -> Local OCR (Apple Vision on macOS / RapidOCR cross-platform)
             -> Virtual NormalizedScreen ([0..N] OcrText elements with exact bounds)
             -> Jev System One (`Choice`) selects next index at low latency/cost
             -> Escalates to `grid_vlm` only when OCR yields no targets, low conf, or stuck.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..core.models import Bounds, NormalizedScreen, SanitizerAlert, UIElement
from .ui_normalizer import sanitize_ui_text

_JXA_VISION_OCR_SCRIPT = r'''
ObjC.import("Foundation");
ObjC.import("Vision");

function run(argv) {
    if (!argv || argv.length === 0) {
        return JSON.stringify([]);
    }
    var url = $.NSURL.fileURLWithPath(argv[0]);
    var req = $.VNRecognizeTextRequest.alloc.init;
    req.recognitionLanguages = $.NSArray.arrayWithArray(["zh-Hans", "en-US"]);
    req.usesLanguageCorrection = true;
    var handler = $.VNImageRequestHandler.alloc.initWithURLOptions(url, $.NSDictionary.dictionary);
    var err = Ref();
    var ok = handler.performRequestsError($.NSArray.arrayWithObject(req), err);
    var out = [];
    if (ok && req.results) {
        var results = req.results;
        for (var i = 0; i < results.count; i++) {
            var obs = results.objectAtIndex(i);
            var cands = obs.topCandidates(1);
            if (!cands || cands.count === 0) continue;
            var cand = cands.objectAtIndex(0);
            var b = obs.boundingBox;
            out.push({
                text: cand.string.js,
                confidence: cand.confidence,
                x: b.origin.x,
                y: b.origin.y,
                w: b.size.width,
                h: b.size.height
            });
        }
    }
    return JSON.stringify(out);
}
'''


@dataclass
class OcrBox:
    text: str
    confidence: float
    bounds: Bounds


class OcrBackend(Protocol):
    def recognize(self, image_path: Path, width: int, height: int) -> list[OcrBox]:
        ...


class MacVisionOcrBackend:
    """Zero-dependency macOS Apple Vision OCR via JXA (`osascript -l JavaScript`)."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or (Path(tempfile.gettempdir()) / "harmony-mobile-jev")
        self._script_path = self.cache_dir / "hmjev_vision_ocr.js"

    def _ensure_script(self) -> Path:
        if not self._script_path.is_file():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._script_path.write_text(_JXA_VISION_OCR_SCRIPT, encoding="utf-8")
        return self._script_path

    def recognize(self, image_path: Path, width: int, height: int) -> list[OcrBox]:
        osascript_bin = shutil.which("osascript") or "/usr/bin/osascript"
        script_path = self._ensure_script()
        proc = subprocess.run(
            [osascript_bin, "-l", "JavaScript", str(script_path), str(image_path.resolve())],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Vision OCR failed: {proc.stderr.strip()}")
        raw_items = json.loads((proc.stdout or "").strip() or "[]")
        boxes: list[OcrBox] = []
        for item in raw_items:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            # Vision normalized bbox has origin at bottom-left
            nx = float(item["x"])
            ny = float(item["y"])
            nw = float(item["w"])
            nh = float(item["h"])
            left = max(0, int(round(nx * width)))
            right = min(width, int(round((nx + nw) * width)))
            top = max(0, int(round((1.0 - ny - nh) * height)))
            bottom = min(height, int(round((1.0 - ny) * height)))
            if right > left and bottom > top:
                boxes.append(
                    OcrBox(
                        text=text,
                        confidence=float(item.get("confidence", 0.9)),
                        bounds=Bounds(left=left, top=top, right=right, bottom=bottom),
                    )
                )
        return boxes


class RapidOcrBackend:
    """Optional cross-platform RapidOCR backend (`pip install rapidocr-onnxruntime`)."""

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
        self._engine = RapidOCR()

    def recognize(self, image_path: Path, width: int, height: int) -> list[OcrBox]:
        result, _ = self._engine(str(image_path))
        boxes: list[OcrBox] = []
        for entry in result or []:
            poly, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
            if not text:
                continue
            xs = [int(round(pt[0])) for pt in poly]
            ys = [int(round(pt[1])) for pt in poly]
            left, right = max(0, min(xs)), min(width, max(xs))
            top, bottom = max(0, min(ys)), min(height, max(ys))
            if right > left and bottom > top:
                boxes.append(OcrBox(text=text, confidence=conf, bounds=Bounds(left, top, right, bottom)))
        return boxes


def build_default_ocr_backend() -> OcrBackend:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return RapidOcrBackend()
    except ImportError:
        pass
    if platform.system() == "Darwin":
        return MacVisionOcrBackend()
    raise RuntimeError(
        "No local OCR backend available. Install `rapidocr-onnxruntime` "
        "or run on macOS with Apple Vision."
    )


def ocr_image_to_screen(
    image_path: Path,
    backend: OcrBackend,
    *,
    foreground_bundle: str = "visual_ocr",
    min_confidence: float = 0.35,
    max_elements: int = 80,
) -> NormalizedScreen:
    """Run local OCR on a screenshot and return a Jev-ready NormalizedScreen."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "ocr_image_to_screen requires Pillow (`pip install pillow`)."
        ) from exc

    with Image.open(image_path) as img:
        width, height = img.size

    raw_boxes = backend.recognize(image_path, width, height)
    # Filter status-bar clock/battery noise at very top 4% of screen
    top_cutoff = int(height * 0.04)
    filtered = [
        b for b in raw_boxes
        if b.confidence >= min_confidence and b.bounds.bottom > top_cutoff
    ]
    filtered.sort(key=lambda b: (b.bounds.top // 28, b.bounds.left))

    elements: list[UIElement] = []
    all_alerts: list[SanitizerAlert] = []
    for idx, box in enumerate(filtered[:max_elements]):
        clean_text, was_san, alerts = sanitize_ui_text(box.text, element_index=idx)
        all_alerts.extend(alerts)
        elements.append(
            UIElement(
                index=idx,
                node_type="OcrText",
                text=clean_text,
                element_id="",
                description="",
                bounds=box.bounds,
                clickable=True,
                scrollable=False,
                editable=False,
                enabled=True,
                bundle_name=foreground_bundle,
                raw_text_sanitized=was_san,
            )
        )

    fp_parts = [f"{e.text}:{e.bounds.top // 40}" for e in elements[:30]]
    fingerprint = hashlib.sha256("|".join(fp_parts).encode("utf-8")).hexdigest()[:16]

    fallback_reasons: list[str] = []
    if not elements:
        fallback_reasons.append("OCR detected 0 text elements on screen")

    return NormalizedScreen(
        elements=elements,
        fingerprint=fingerprint,
        foreground_bundle=foreground_bundle,
        foreground_ability="",
        screen_width=width,
        screen_height=height,
        needs_visual_fallback=bool(fallback_reasons),
        visual_fallback_reasons=fallback_reasons,
        sanitizer_alerts=all_alerts,
        total_raw_nodes=len(raw_boxes),
    )
