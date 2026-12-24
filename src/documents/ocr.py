"""OCR Engine abstraction — pluggable backends with zero-intrusion switching.

Usage:
    engine = get_ocr_engine()
    results = engine.recognize(img)  # [(bbox, text, confidence), ...]

Switch via env var OCR_ENGINE:
    OCR_ENGINE=easyocr   → EasyOCR (PyTorch CRNN, high accuracy, slow)
    OCR_ENGINE=rapidocr  → RapidOCR (ONNX Runtime, 3-5× faster, good accuracy)
    unset / any other    → auto-detect, preferring RapidOCR if available

Adding a new engine requires:
    1. subclass OCRBase and implement recognize() + preload()
    2. register with ENGINE_REGISTRY in this file
    That's it — parser.py never changes.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Output format: list of (bbox, text, confidence) — same as EasyOCR
# ═══════════════════════════════════════════════════════════════════════


class OCRBase(ABC):
    """Minimal interface for OCR engines.

    Subclass only needs recognize() + preload().
    VLM enhancement strategy is engine-specific via needs_vlm() + vlm_threshold.
    """

    # ── VLM enhancement strategy (override per engine) ──

    @property
    def vlm_threshold(self) -> float:
        """Confidence < this → candidate for VLM enhancement."""
        return 0.5

    @staticmethod
    def _has_formula_artifacts(text: str) -> bool:
        """Detect unrendered LaTeX / math / table symbols in OCR output."""
        import re
        # LaTeX commands
        if re.search(
            r'\\frac|\\sum|\\int|\\sqrt|\\alpha|\\beta|\\gamma|\\delta|'
            r'\\begin\{|\\end\{|\\over|\\cdot|\\times|\\div|\\pm|\\to|'
            r'\\infty|\\partial|\\nabla|\\forall|\\exists|\\in\b|\\notin|'
            r'\\subset|\\subseteq|\\cup|\\cap|\\land|\\lor|\\neg|'
            r'\\rightarrow|\\leftarrow|\\Rightarrow|\\Leftrightarrow',
            text,
        ):
            return True
        # High density of math/special chars
        _math_chars = set('{}^_\\' + '∫∏∑√∂∞≈≠≤≥±×÷→←↑↓|/\\')
        special = sum(1 for c in text if c in _math_chars)
        if special > 2 and special / max(len(text), 1) > 0.15:
            return True
        return False

    def needs_vlm(self, text: str, confidence: float) -> bool:
        """Should this OCR region be sent to VLM for enhancement?

        Default: confidence-only check. Override per engine.
        """
        return confidence < self.vlm_threshold

    # ── Core interface ──

    @abstractmethod
    def recognize(self, img) -> list[tuple]:
        """Recognize text in a BGR image (numpy array).

        Returns:
            List of (bbox, text, confidence) tuples.
            bbox: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            text: str
            confidence: float 0.0-1.0
        """
        ...

    def preload(self):
        """Optional: pre-load model (called once before batch processing)."""
        pass


# ═══════════════════════════════════════════════════════════════════════
# EasyOCR backend (PyTorch CRNN — high accuracy)
# ═══════════════════════════════════════════════════════════════════════

class EasyOCREngine(OCRBase):
    __name__ = "easyocr"

    def __init__(self):
        self._reader = None

    def preload(self):
        if self._reader is not None:
            return
        import easyocr
        logger.info("[OCR] EasyOCR engine loading (PyTorch CRNN) ...")
        self._reader = easyocr.Reader(["ch_sim"], gpu=False)
        logger.info("[OCR] EasyOCR engine ready")

    def recognize(self, img) -> list[tuple]:
        self.preload()
        return self._reader.readtext(img)


# ═══════════════════════════════════════════════════════════════════════
# RapidOCR backend (ONNX Runtime — fast)
# ═══════════════════════════════════════════════════════════════════════

class RapidOCREngine(OCRBase):
    __name__ = "rapidocr"

    # RapidOCR confidence is inflated (often 0.95+ even for garbled formulas).
    # High threshold + formula heuristic catches what confidence misses.
    @property
    def vlm_threshold(self) -> float:
        return 0.85

    def needs_vlm(self, text: str, confidence: float) -> bool:
        if confidence < self.vlm_threshold:
            return True
        if self._has_formula_artifacts(text):
            return True
        return False

    def __init__(self):
        self._engine = None

    def preload(self):
        if self._engine is not None:
            return
        logger.info("[OCR] RapidOCR engine loading (ONNX Runtime) ...")
        try:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
            logger.info("[OCR] RapidOCR engine ready")
        except ImportError:
            raise ImportError(
                "RapidOCR not installed. Run: pip install rapidocr-onnxruntime"
            )

    def recognize(self, img) -> list[tuple]:
        self.preload()
        # RapidOCR returns (bbox, text, confidence) natively
        raw, _ = self._engine(img)
        return raw if raw else []


# ═══════════════════════════════════════════════════════════════════════
# Engine registry & factory
# ═══════════════════════════════════════════════════════════════════════

ENGINE_REGISTRY: dict[str, type[OCRBase]] = {
    "easyocr": EasyOCREngine,
    "rapidocr": RapidOCREngine,
}

_ocr_engine: OCRBase | None = None


def get_ocr_engine(name: str | None = None) -> OCRBase:
    """Get or create the OCR engine singleton.

    Args:
        name: "easyocr" | "rapidocr" | None.
              None → reads OCR_ENGINE env var → auto-detect.
    """
    global _ocr_engine

    if _ocr_engine is not None:
        return _ocr_engine

    if name is None:
        name = os.environ.get("OCR_ENGINE", "").strip().lower()

    # Auto-detect: prefer RapidOCR if installed, else EasyOCR
    if not name:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            name = "rapidocr"
        except ImportError:
            name = "easyocr"

    engine_cls = ENGINE_REGISTRY.get(name)
    if engine_cls is None:
        logger.warning("[OCR] unknown engine '%s', falling back to easyocr", name)
        engine_cls = EasyOCREngine

    _ocr_engine = engine_cls()
    logger.info("[OCR] selected engine: %s", engine_cls.__name__)
    return _ocr_engine


def reset_ocr_engine():
    """Reset the singleton (for testing)."""
    global _ocr_engine
    _ocr_engine = None
