"""PaddleOCR as a library: PP-OCRv5 mobile OCR on the CPU, PaddleOCR-VL on a GPU (untested).

Public names: :data:`BUILDS`, :data:`DEFAULT_BUILD`, :func:`download`, :class:`OcrResult`,
:class:`PaddleOcr`.
"""

from __future__ import annotations

from .download import BUILDS, DEFAULT_BUILD, download
from .ocr import OcrResult, PaddleOcr

__all__ = ["BUILDS", "DEFAULT_BUILD", "download", "OcrResult", "PaddleOcr"]
