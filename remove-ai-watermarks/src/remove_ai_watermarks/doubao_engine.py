"""Doubao visible watermark detector/localizer.

Doubao (ByteDance) stamps every generated image with a visible "豆包AI生成"
(Doubao AI generated) text strip in the bottom-right corner -- the explicit AIGC
label mandated by China's TC260 standard, a near-white semi-transparent overlay.

Detection matches the bundled glyph silhouette against the corner candidate; removal
is the shared **localize -> fill** (the glyph-bbox :meth:`footprint_mask` feeds
``region_eraser``), NOT reverse-alpha. This is one of the three text-mark engines that
share :class:`remove_ai_watermarks._text_mark_engine.TextMarkEngine`; this module
supplies only Doubao's tuned :class:`TextMarkConfig` (bottom-right corner,
``assets/doubao_alpha.png`` -- the detection silhouette, rebuilt by
``scripts/visible_alpha_solve.py``). Arbitrary-region inpainting still lives in
``region_eraser`` / the ``erase`` command.
"""
# The module-level _alpha_template / _glyph_silhouette / _template_match_score below
# are thin test-facing shims (imported by tests/), so pyright's src-only pass sees them
# as unused; the use is cross-module.
# pyright: reportUnusedFunction=false

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from remove_ai_watermarks import _text_mark_engine
from remove_ai_watermarks._text_mark_engine import TextMarkConfig, TextMarkDetection, TextMarkEngine

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

# Locate geometry as a fraction of image WIDTH (the mark scales with width, anchored
# bottom-right). The box is GENEROUSLY wider than the mark and reaches close to the
# corner so a per-image re-rasterization shift stays inside the NCC alignment search.
WM_WIDTH_FRAC = 0.22
WM_HEIGHT_FRAC = 0.075
MARGIN_RIGHT_FRAC = 0.004
MARGIN_BOTTOM_FRAC = 0.004

# Glyph appearance: a light, low-saturation gray rendered brighter than the local
# background (white top-hat), so a white-paper document is left untouched.
MAX_SATURATION = 55  # max channel spread to count a pixel as "grayish"
LOGO_MIN_LUMA = 150  # glyphs are at least this bright in absolute terms
TOPHAT_DELTA = 12  # glyph must exceed the local background by this many levels

# Shape-consistent detection: match the bundled alpha glyph silhouette against the
# corner candidate via TM_CCOEFF_NORMED (keys on glyph SHAPE, not coverage; #23).
DETECT_MIN_COVERAGE = 0.04
DETECT_NCC_THRESHOLD = 0.4

# Detection-silhouette geometry, emitted by scripts/visible_alpha_solve.py at the
# captured width. Sizes the glyph silhouette for the TM_CCOEFF_NORMED detection match
# (removal is the template-free glyph-bbox footprint mask, not this template).
_ALPHA_NATIVE_WIDTH = 2048
_ALPHA_WIDTH_FRAC = 0.1636  # asset width / image width -- sizes the detection silhouette
_ALPHA_HEIGHT_FRAC = 0.0405

_CONFIG = TextMarkConfig(
    name="Doubao",
    asset_name="doubao_alpha.png",
    corner="br",
    margin_floor=4,
    width_frac=WM_WIDTH_FRAC,
    height_frac=WM_HEIGHT_FRAC,
    margin_x_frac=MARGIN_RIGHT_FRAC,
    margin_bottom_frac=MARGIN_BOTTOM_FRAC,
    max_saturation=MAX_SATURATION,
    logo_min_luma=LOGO_MIN_LUMA,
    tophat_delta=TOPHAT_DELTA,
    morph_open_size=5,
    detect_min_coverage=DETECT_MIN_COVERAGE,
    detect_ncc_threshold=DETECT_NCC_THRESHOLD,
    alpha_width_frac=_ALPHA_WIDTH_FRAC,
    alpha_height_frac=_ALPHA_HEIGHT_FRAC,
    min_gw=8,
)

# Doubao-specific aliases for the shared detection result/engine.
DoubaoDetection = TextMarkDetection


def _alpha_template() -> NDArray[Any] | None:
    """The bundled Doubao alpha template (float [0,1]), or None."""
    return _text_mark_engine.load_alpha_template(_CONFIG.asset_name)


def _glyph_silhouette() -> NDArray[Any] | None:
    """Binary "豆包AI生成" silhouette (255 = glyph) from the alpha map, or None."""
    return _text_mark_engine.glyph_silhouette(_CONFIG.asset_name)


def _template_match_score(box_mask: NDArray[Any], image_width: int) -> float:
    """TM_CCOEFF_NORMED of the Doubao glyph silhouette against ``box_mask``."""
    return _text_mark_engine.template_match_score(box_mask, image_width, _CONFIG)


class DoubaoEngine(TextMarkEngine):
    """Detect/localize the visible Doubao "豆包AI生成" watermark (locate -> mask; mask feeds the fill)."""

    def __init__(self) -> None:
        super().__init__(_CONFIG)

    def _best_scaled_match(
        self, image: NDArray[Any]
    ) -> tuple[float, tuple[int, int, int, int], NDArray[Any] | None, float]:
        """Match both the legacy and the newer, smaller Doubao wordmark.

        Doubao currently exports at least two visible-label sizes.  The original
        captured asset occupied ~16.4% of image width, while newer landscape
        exports use ~11%.  A single fixed-size NCC template therefore scored the
        real smaller mark below the provenance-relaxed gate, especially when a
        large white poster caption also crossed the corner ROI.

        Search a bounded family of scales and return the strongest alignment.  The
        search remains bottom-right-only and shape-based, so it does not turn the
        detector into a generic "bright text in the corner" heuristic.
        """
        loc = self.locate(image)
        candidate = self.extract_mask(image, loc)
        silhouette = self._glyph_silhouette()
        if silhouette is None or candidate.size == 0:
            return 0.0, loc.bbox, None, 0.0

        image_width = image.shape[1]
        best_score = 0.0
        best_region = loc.bbox
        best_template: NDArray[Any] | None = None
        best_coverage = 0.0
        aspect = silhouette.shape[0] / max(1, silhouette.shape[1])

        # 8%..18% brackets the current 11% export and the legacy 16.36% export.
        for frac in np.linspace(0.08, 0.18, 21):
            gw = max(self.config.min_gw, round(float(frac) * image_width))
            gh = max(4, round(gw * aspect))
            if gw >= candidate.shape[1] or gh >= candidate.shape[0]:
                continue
            template = cv2.resize(silhouette, (gw, gh), interpolation=cv2.INTER_NEAREST)
            response = cv2.matchTemplate(candidate, template, cv2.TM_CCOEFF_NORMED)
            _min_score, score, _min_pt, point = cv2.minMaxLoc(response)
            if score <= best_score:
                continue
            px, py = point
            local = candidate[py : py + gh, px : px + gw]
            best_score = float(score)
            best_region = (loc.x + px, loc.y + py, gw, gh)
            best_template = template
            best_coverage = float(np.count_nonzero(local)) / float(max(1, gw * gh))
        return best_score, best_region, best_template, best_coverage

    def detect(self, image: NDArray[Any], *, provenance: bool = False) -> TextMarkDetection:
        if image is None or image.size == 0 or min(image.shape[:2]) < 200:
            return TextMarkDetection()
        score, region, _template, coverage = self._best_scaled_match(image)
        threshold = DETECT_NCC_THRESHOLD * (0.7 if provenance else 1.0)
        return TextMarkDetection(
            detected=coverage >= DETECT_MIN_COVERAGE and score >= threshold,
            confidence=score,
            region=region,
            coverage=coverage,
        )

    def footprint_mask(
        self, image: NDArray[Any], *, force: bool = False, dilate: int | None = None
    ) -> NDArray[Any] | None:
        """Return the enclosing box at the best multi-scale alignment.

        Filling only the bright glyph pixels can leave a dark, letter-shaped echo
        after learned inpainting.  The regular (non-overlap) path therefore keeps
        the text-engine contract and erases the enclosing box.  Poster captions
        that overlap the label are handled separately by
        :meth:`restore_caption_overlap`, which protects the larger connected text.
        """
        image = _text_mark_engine.image_io.to_bgr(image)
        score, region, template, coverage = self._best_scaled_match(image)
        relaxed_threshold = DETECT_NCC_THRESHOLD * 0.7
        if template is None or score < relaxed_threshold or coverage < DETECT_MIN_COVERAGE:
            return super().footprint_mask(image, force=force, dilate=dilate) if force else None

        x, y, gw, gh = region
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[y : y + gh, x : x + gw] = 255
        radius = 2 if dilate is None else max(0, dilate)
        if radius:
            side = radius * 2 + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
        return mask

    def restore_caption_overlap(
        self, image: NDArray[Any], region: tuple[int, int, int, int]
    ) -> NDArray[Any] | None:
        """Remove a label that crosses a larger, pre-existing white caption.

        A rectangular neural fill destroys the caption, while a sparse glyph fill
        tends to reproduce a dark echo of ``豆包AI生成``.  For this specific
        collision, find bright components that continue well above the label (the
        poster caption), protect those pixels and their antialiased edge, then
        replace the rest of the small label band with a locally opened background.

        ``None`` means no crossing caption was found and the caller should use the
        normal inpaint backend.
        """
        image = _text_mark_engine.image_io.to_bgr(image)
        height, width = image.shape[:2]
        x, y, gw, gh = region
        if gw <= 0 or gh <= 0:
            return None

        expand = max(6, round(gh * 0.14))
        x0, y0 = max(0, x - expand), max(0, y - expand)
        x1, y1 = min(width, x + gw + expand), min(height, y + gh + expand)
        context_top = max(0, y0 - max(60, round(gh * 1.55)))
        context_left = max(0, x0 - 20)
        context_right = min(width, x1 + 20)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        bright = (gray[context_top : y1 + min(5, height - y1), context_left:context_right] > 205).astype(
            np.uint8
        )
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(bright, 8)
        protected = np.zeros_like(bright)
        label_row = y - context_top
        reach_above = max(8, round(gh * 0.17))
        min_area = max(30, round(gw * gh * 0.002))
        for component in range(1, count):
            top = int(stats[component, cv2.CC_STAT_TOP])
            area = int(stats[component, cv2.CC_STAT_AREA])
            if top < label_row - reach_above and area >= min_area:
                protected[labels == component] = 255

        protect_roi = protected[
            y0 - context_top : y1 - context_top,
            x0 - context_left : x1 - context_left,
        ]
        label_slice = protect_roi[y - y0 : y + gh - y0, x - x0 : x + gw - x0]
        if np.count_nonzero(label_slice) < min_area:
            return None

        # Carry the caption's immediate antialiasing edge with the bright core,
        # without also preserving detached strokes from the smaller wordmark.
        protect_side = max(5, round(gh * 0.10))
        if protect_side % 2 == 0:
            protect_side += 1
        protect_roi = cv2.dilate(
            protect_roi,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (protect_side, protect_side)),
        )

        # Opening removes the smaller bright wordmark while retaining the broad
        # luminance/shadow field underneath.  Use an odd, resolution-scaled kernel.
        open_side = max(21, round(gh * 0.44))
        if open_side % 2 == 0:
            open_side += 1
        background = cv2.morphologyEx(
            image,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_side, open_side)),
        )

        rh, rw = y1 - y0, x1 - x0
        padded = np.pad(np.full((rh, rw), 255, np.uint8), 1, constant_values=0)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
        feather = max(8, round(gh * 0.17))
        alpha = np.clip(distance / float(feather), 0.0, 1.0).astype(np.float32)
        alpha[protect_roi > 0] = 0.0

        result = image.copy()
        original_roi = result[y0:y1, x0:x1].astype(np.float32)
        background_roi = background[y0:y1, x0:x1].astype(np.float32)
        blend = alpha[:, :, None]
        result[y0:y1, x0:x1] = np.clip(
            original_roi * (1.0 - blend) + background_roi * blend, 0, 255
        ).astype(np.uint8)
        return result


def load_image_bgr(path: str | Path) -> NDArray[Any]:
    """Read an image as BGR ndarray (helper for scripts/tests)."""
    from remove_ai_watermarks import image_io

    img = image_io.imread(path)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img
