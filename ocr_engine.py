"""Cross-platform OpenCV + Tesseract/EasyOCR Sudoku detection & symbol recognition engine.

Engine priority:
1. `pytesseract` (uses system `tesseract` via `shutil.which("tesseract")` on Linux/macOS/cloud;
   on Windows, also checks standard install locations or an optional custom path if not on PATH).
2. `easyocr` fallback (if installed locally — optional on Streamlit Community Cloud to stay within
   free ~1 GB RAM limits).

Pipeline:
1. Grayscale conversion, Gaussian blur, adaptive thresholding.
2. Largest 4-point contour detection and perspective transform (warp to top-down square).
3. Grid slicing into N×N cells with border stripping.
4. Empty-cell filtering using ink density and largest interior contour area ratio.
5. Whitelist/allowlist-constrained OCR per non-empty cell.
"""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

try:
    import pytesseract  # type: ignore
except ImportError:
    pytesseract = None  # type: ignore

try:
    import easyocr  # type: ignore
except ImportError:
    easyocr = None  # type: ignore


_EASYOCR_READER_CACHE = None


@dataclass
class OCRStatus:
    """Availability report for cross-platform vision and OCR dependencies."""

    opencv_available: bool
    pytesseract_available: bool
    tesseract_binary: Optional[str]
    easyocr_available: bool

    @property
    def can_preprocess(self) -> bool:
        return self.opencv_available

    @property
    def can_ocr(self) -> bool:
        return self.opencv_available and (
            (self.pytesseract_available and bool(self.tesseract_binary))
            or self.easyocr_available
        )

    @property
    def active_engine(self) -> Optional[str]:
        if self.pytesseract_available and self.tesseract_binary:
            return "pytesseract"
        if self.easyocr_available:
            return "easyocr"
        return None


@dataclass
class OCRResult:
    """Result returned by extract_sudoku_from_image()."""

    success: bool
    grid: List[List[str]]
    warped_image: Optional[Image.Image] = None
    grid_overlay_image: Optional[Image.Image] = None
    debug_images: Dict[str, Image.Image] = field(default_factory=dict)
    warped_from_contour: bool = False
    detected_clues: int = 0
    blank_cells: int = 0
    engine_used: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None


def _windows_tesseract_candidates() -> List[str]:
    """Build standard Windows Tesseract install locations dynamically (never used on Linux/macOS)."""
    candidates: List[str] = []
    for env_var, sub_parts in (
        ("ProgramFiles", ("Tesseract-OCR", "tesseract.exe")),
        ("ProgramFiles(x86)", ("Tesseract-OCR", "tesseract.exe")),
        ("LOCALAPPDATA", ("Programs", "Tesseract-OCR", "tesseract.exe")),
        ("LOCALAPPDATA", ("Tesseract-OCR", "tesseract.exe")),
    ):
        base = os.environ.get(env_var)
        if base:
            candidates.append(os.path.join(base, *sub_parts))
    return candidates


def find_tesseract_binary(custom_path: Optional[str] = None) -> Optional[str]:
    """Locate the Tesseract executable cross-platform without failing on non-Windows hosts.

    Resolution order:
    1. Explicit `custom_path` argument (or `TESSERACT_CMD` env var) if it points to an existing file.
    2. System PATH via `shutil.which("tesseract")` (Linux / Streamlit Community Cloud / macOS / Windows).
    3. On Windows only, standard install locations derived from environment variables.
    """
    override = (custom_path or os.environ.get("TESSERACT_CMD") or "").strip().strip('"')
    if override:
        return override if os.path.isfile(override) else None

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    if platform.system() == "Windows":
        for path in _windows_tesseract_candidates():
            if os.path.isfile(path):
                return path

    return None


def get_ocr_status(custom_tesseract_path: Optional[str] = None) -> OCRStatus:
    """Check which vision and OCR libraries/binaries are available in this environment."""
    return OCRStatus(
        opencv_available=cv2 is not None,
        pytesseract_available=pytesseract is not None,
        tesseract_binary=find_tesseract_binary(custom_tesseract_path),
        easyocr_available=easyocr is not None,
    )


def get_easyocr_reader(gpu: bool = False):
    """Lazily initialize and cache the EasyOCR Reader singleton."""
    global _EASYOCR_READER_CACHE
    if easyocr is None:
        raise RuntimeError(
            "EasyOCR is not installed. Uncomment `easyocr` in requirements.txt or install it locally."
        )
    if _EASYOCR_READER_CACHE is None:
        _EASYOCR_READER_CACHE = easyocr.Reader(["en"], gpu=gpu, verbose=False)
    return _EASYOCR_READER_CACHE


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def _find_largest_quad(binary_inv: np.ndarray, image_area: float) -> Optional[np.ndarray]:
    """Find the largest convex 4-point contour covering at least 15% of the image area."""
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    min_area = 0.15 * image_area

    for contour in contours[:10]:
        area = cv2.contourArea(contour)
        if area < min_area:
            break
        peri = cv2.arcLength(contour, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(contour, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return approx.reshape(4, 2).astype("float32")

    return None


def _draw_grid_overlay(
    warped_bgr: np.ndarray, grid_size: int, box_r: int, box_c: int
) -> np.ndarray:
    """Draw expected N×N slicing grid overlay onto the warped image for verification."""
    overlay = warped_bgr.copy()
    h, w = overlay.shape[:2]
    for i in range(grid_size + 1):
        y = int(round(i * h / grid_size))
        x = int(round(i * w / grid_size))
        y_thickness = 3 if i % box_r == 0 else 1
        x_thickness = 3 if i % box_c == 0 else 1
        y_color = (16, 185, 129) if i % box_r == 0 else (59, 130, 246)
        x_color = (16, 185, 129) if i % box_c == 0 else (59, 130, 246)
        cv2.line(overlay, (0, y), (w, y), y_color, y_thickness)
        cv2.line(overlay, (x, 0), (x, h), x_color, x_thickness)
    return overlay


def preprocess_and_warp(
    pil_image: Image.Image,
    grid_size: int = 9,
    box_r: int = 3,
    box_c: int = 3,
) -> Tuple[np.ndarray, bool, Dict[str, Image.Image], np.ndarray]:
    """Run grayscale -> adaptive threshold -> 4-point contour detection -> perspective warp.

    Returns (warped_gray, warped_from_contour, debug_images, grid_overlay_bgr).
    """
    if cv2 is None:
        raise RuntimeError("opencv-python-headless is not installed.")

    rgb = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Mild Gaussian blur suppresses paper grain while keeping grid lines sharp
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2,
    )

    h, w = gray.shape[:2]
    quad = _find_largest_quad(thresh, float(h * w))

    # Fallback pass with slight morphological dilation to reconnect faint outer borders
    if quad is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        quad = _find_largest_quad(dilated, float(h * w))

    target_side = min(1800, max(540, grid_size * 64))
    contour_vis = bgr.copy()

    if quad is not None:
        ordered = _order_corners(quad)
        cv2.polylines(
            contour_vis, [ordered.astype(np.int32)], isClosed=True, color=(16, 185, 129), thickness=4
        )
        for pt in ordered:
            cv2.circle(contour_vis, (int(pt[0]), int(pt[1])), 8, (239, 68, 68), -1)

        dst = np.array(
            [
                [0, 0],
                [target_side - 1, 0],
                [target_side - 1, target_side - 1],
                [0, target_side - 1],
            ],
            dtype="float32",
        )
        matrix = cv2.getPerspectiveTransform(ordered, dst)
        warped_bgr = cv2.warpPerspective(bgr, matrix, (target_side, target_side))
        warped_gray = cv2.warpPerspective(gray, matrix, (target_side, target_side))
        warped_from_contour = True
    else:
        warped_bgr = cv2.resize(bgr, (target_side, target_side), interpolation=cv2.INTER_AREA)
        warped_gray = cv2.resize(gray, (target_side, target_side), interpolation=cv2.INTER_AREA)
        warped_from_contour = False

    grid_overlay_bgr = _draw_grid_overlay(warped_bgr, grid_size, box_r, box_c)

    debug_images = {
        "Original": pil_image.convert("RGB"),
        "Grayscale": Image.fromarray(gray),
        "Adaptive Threshold": Image.fromarray(thresh),
        "Detected Contour": Image.fromarray(cv2.cvtColor(contour_vis, cv2.COLOR_BGR2RGB)),
        "Warped Grid": Image.fromarray(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)),
        "Grid Slice Overlay": Image.fromarray(
            cv2.cvtColor(grid_overlay_bgr, cv2.COLOR_BGR2RGB)
        ),
    }

    return warped_gray, warped_from_contour, debug_images, grid_overlay_bgr


def _clear_border_noise(cell_bin: np.ndarray, border_frac: float = 0.08) -> np.ndarray:
    """Remove connected foreground components that touch the extreme edges (grid lines)."""
    h, w = cell_bin.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cell_bin, connectivity=8)
    cleaned = np.zeros_like(cell_bin)
    margin_x = max(1, int(w * border_frac))
    margin_y = max(1, int(h * border_frac))

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        cw = stats[label, cv2.CC_STAT_WIDTH]
        ch = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        if area < max(6, int(0.004 * h * w)):
            continue

        touches_edge = (
            x <= margin_x
            or y <= margin_y
            or (x + cw) >= (w - margin_x)
            or (y + ch) >= (h - margin_y)
        )
        aspect = max(cw / max(ch, 1), ch / max(cw, 1))
        if touches_edge and (cw > 0.78 * w or ch > 0.78 * h or aspect > 5.0):
            continue

        cleaned[labels == label] = 255

    return cleaned


def _prepare_cell_for_ocr(
    cell_gray: np.ndarray,
    inner_crop_frac: float = 0.11,
    ink_density_threshold: float = 0.015,
    contour_area_ratio_threshold: float = 0.025,
) -> Tuple[Optional[np.ndarray], bool]:
    """Check if a cell contains a symbol and return a clean centered canvas for OCR.

    Returns (prepared_image_black_on_white, is_blank).
    """
    h, w = cell_gray.shape[:2]
    pad_y = max(2, int(round(h * inner_crop_frac)))
    pad_x = max(2, int(round(w * inner_crop_frac)))
    cropped = cell_gray[pad_y : h - pad_y, pad_x : w - pad_x]
    if cropped.size == 0:
        return None, True

    # Guard against uniform blank cells before Otsu (Otsu amplifies flat noise)
    blurred = cv2.GaussianBlur(cropped, (3, 3), 0)
    if float(np.std(blurred)) < 12.0:
        return None, True

    _, cell_bin = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cell_bin = _clear_border_noise(cell_bin)

    ch, cw = cell_bin.shape[:2]
    total_area = float(ch * cw)
    if total_area <= 0:
        return None, True

    ink_density = float(cv2.countNonZero(cell_bin)) / total_area
    if ink_density < ink_density_threshold:
        return None, True

    # Contour area ratio check prevents specks from being misread as '1', 'I', or '|'
    contours, _ = cv2.findContours(cell_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, True

    sig_boxes = []
    max_contour_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > max_contour_area:
            max_contour_area = area
        if area >= max(4.0, 0.004 * total_area):
            sig_boxes.append(cv2.boundingRect(cnt))

    if not sig_boxes:
        return None, True

    x0 = min(b[0] for b in sig_boxes)
    y0 = min(b[1] for b in sig_boxes)
    x1 = max(b[0] + b[2] for b in sig_boxes)
    y1 = max(b[1] + b[3] for b in sig_boxes)
    bbox_area_ratio = float((x1 - x0) * (y1 - y0)) / total_area

    if max_contour_area / total_area < contour_area_ratio_threshold and bbox_area_ratio < 0.06:
        return None, True

    glyph = cell_bin[y0:y1, x0:x1]
    gh, gw = glyph.shape[:2]
    if gh < 4 or gw < 2:
        return None, True

    # Center glyph inside a padded 96×96 white canvas with black text
    canvas_size = 96
    max_glyph_dim = 60
    scale = min(max_glyph_dim / float(gw), max_glyph_dim / float(gh))
    new_w = max(1, int(round(gw * scale)))
    new_h = max(1, int(round(gh * scale)))
    resized = cv2.resize(
        glyph,
        (new_w, new_h),
        interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
    )
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    off_x = (canvas_size - new_w) // 2
    off_y = (canvas_size - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized

    return cv2.bitwise_not(canvas), False


def _build_ocr_allowlist(symbols: Sequence[str]) -> Tuple[str, bool, int]:
    """Return (char_whitelist, has_multi_char_symbols, tesseract_psm) tuned to the symbol set."""
    has_multi_char = any(len(s) > 1 for s in symbols)
    if has_multi_char:
        unique_chars = sorted({ch for s in symbols for ch in s.upper()})
        return "".join(unique_chars), True, 7
    unique_chars = sorted({s.upper() for s in symbols})
    return "".join(unique_chars), False, 10


def _clean_ocr_token(raw_text: str, allowed_set: set[str], has_multi_char: bool) -> str:
    """Sanitize raw OCR output and keep only valid symbols from the active set."""
    cleaned = "".join(ch for ch in raw_text.upper() if ch.isalnum())
    if not cleaned:
        return ""
    if cleaned in allowed_set:
        return cleaned
    if not has_multi_char:
        for ch in cleaned:
            if ch in allowed_set:
                return ch
    return ""


def _pick_best_easyocr_symbol(
    results: Sequence,
    allowed_set: set[str],
    has_multi_char: bool,
    min_confidence: float = 0.15,
) -> str:
    """Pick the highest-confidence valid symbol from EasyOCR `detail=1` output."""
    best_sym = ""
    best_conf = -1.0
    for item in results:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        text, conf = str(item[1]), float(item[2])
        if conf < min_confidence:
            continue
        candidate = _clean_ocr_token(text, allowed_set, has_multi_char)
        if candidate and conf > best_conf:
            best_sym = candidate
            best_conf = conf
    return best_sym


def extract_sudoku_from_image(
    pil_image: Image.Image,
    grid_size: int,
    box_r: int,
    box_c: int,
    symbols: Sequence[str],
    custom_tesseract_path: Optional[str] = None,
    inner_crop_frac: float = 0.11,
    ink_density_threshold: float = 0.015,
    min_confidence: float = 0.15,
) -> OCRResult:
    """Detect a Sudoku grid from an image and OCR every non-empty cell.

    Uses `pytesseract` when the Tesseract binary is available (default on Streamlit Community Cloud
    via `packages.txt`), otherwise falls back to `easyocr` if installed.
    """
    blank_grid = [["" for _ in range(grid_size)] for _ in range(grid_size)]
    status = get_ocr_status(custom_tesseract_path)

    if not status.opencv_available:
        return OCRResult(
            success=False,
            grid=blank_grid,
            error=(
                "OpenCV (`opencv-python-headless`) is not installed. "
                "Install dependencies with `pip install -r requirements.txt` to enable Image Upload OCR."
            ),
        )

    try:
        warped_gray, warped_from_contour, debug_images, _ = preprocess_and_warp(
            pil_image, grid_size=grid_size, box_r=box_r, box_c=box_c
        )
    except Exception as exc:
        return OCRResult(
            success=False,
            grid=blank_grid,
            error=f"Image preprocessing failed: {exc}",
        )

    warnings: List[str] = []
    if not warped_from_contour:
        warnings.append(
            "No clear outer 4-point Sudoku border was detected; using the full image as the grid. "
            "For best results, crop closer to the puzzle or use even lighting."
        )

    if not status.can_ocr:
        return OCRResult(
            success=False,
            grid=blank_grid,
            warped_image=debug_images.get("Warped Grid"),
            grid_overlay_image=debug_images.get("Grid Slice Overlay"),
            debug_images=debug_images,
            warped_from_contour=warped_from_contour,
            warnings=warnings,
            error=(
                "No OCR engine is available. Install the `tesseract-ocr` binary "
                "(automatic on Streamlit Community Cloud via `packages.txt`) with `pytesseract`, "
                "or install the optional `easyocr` package. You can still use Mode B (Manual Grid Builder) immediately."
            ),
        )

    engine = status.active_engine
    reader = None
    if engine == "pytesseract" and status.tesseract_binary:
        pytesseract.pytesseract.tesseract_cmd = status.tesseract_binary
    elif engine == "easyocr":
        try:
            reader = get_easyocr_reader(gpu=False)
        except Exception as exc:
            return OCRResult(
                success=False,
                grid=blank_grid,
                warped_image=debug_images.get("Warped Grid"),
                grid_overlay_image=debug_images.get("Grid Slice Overlay"),
                debug_images=debug_images,
                warped_from_contour=warped_from_contour,
                warnings=warnings,
                error=f"Failed to initialize EasyOCR fallback: {exc}",
            )

    allowlist, has_multi_char, psm = _build_ocr_allowlist(symbols)
    allowed_set = {s.upper() for s in symbols}
    tess_config = f"--oem 3 --psm {psm} -c tessedit_char_whitelist={allowlist}"

    h, w = warped_gray.shape[:2]
    cell_h = h / float(grid_size)
    cell_w = w / float(grid_size)

    detected_grid = [["" for _ in range(grid_size)] for _ in range(grid_size)]
    detected_clues = 0
    blank_cells = 0

    for r in range(grid_size):
        y0 = int(round(r * cell_h))
        y1 = int(round((r + 1) * cell_h))
        for c in range(grid_size):
            x0 = int(round(c * cell_w))
            x1 = int(round((c + 1) * cell_w))
            cell_gray = warped_gray[y0:y1, x0:x1]

            prepared, is_blank = _prepare_cell_for_ocr(
                cell_gray,
                inner_crop_frac=inner_crop_frac,
                ink_density_threshold=ink_density_threshold,
            )
            if is_blank or prepared is None:
                blank_cells += 1
                continue

            symbol = ""
            try:
                if engine == "pytesseract":
                    raw_text = pytesseract.image_to_string(prepared, config=tess_config)
                    symbol = _clean_ocr_token(raw_text, allowed_set, has_multi_char)
                elif engine == "easyocr" and reader is not None:
                    results = reader.readtext(
                        prepared,
                        detail=1,
                        allowlist=allowlist,
                        paragraph=False,
                        mag_ratio=1.5,
                        contrast_ths=0.1,
                        adjust_contrast=0.5,
                        text_threshold=0.4,
                        low_text=0.3,
                    )
                    symbol = _pick_best_easyocr_symbol(
                        results,
                        allowed_set=allowed_set,
                        has_multi_char=has_multi_char,
                        min_confidence=min_confidence,
                    )
            except Exception as exc:
                warnings.append(f"OCR error at R{r+1}C{c+1}: {exc}")
                symbol = ""

            if symbol:
                detected_grid[r][c] = symbol
                detected_clues += 1
            else:
                blank_cells += 1

    return OCRResult(
        success=True,
        grid=detected_grid,
        warped_image=debug_images.get("Warped Grid"),
        grid_overlay_image=debug_images.get("Grid Slice Overlay"),
        debug_images=debug_images,
        warped_from_contour=warped_from_contour,
        detected_clues=detected_clues,
        blank_cells=blank_cells,
        engine_used=engine,
        warnings=warnings,
    )
