"""The PaddleOCR engine: a CPU build (PP-OCRv5 mobile) and a GPU build (PaddleOCR-VL).

Ported from the LocalRouter paddle worker and the old OCR_Paddle_Model service. The CPU build
uses the worker's PaddleOCR arguments exactly (every auto-downloading sub-model off and
``enable_mkldnn=False``) and keeps the worker's input limits and 0..100 confidence scale. The
``paddleocr-vl`` build needs an NVIDIA GPU; it has been run once on Windows 11 with an RTX 4050 Laptop (6 GB), on one clean page.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUILDS = ("ppocrv5-cpu", "paddleocr-vl")
DEFAULT_BUILD = "ppocrv5-cpu"

# The same hard limits as the LocalRouter paddle worker.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000

# The model files under folder/ppocrv5-cpu/{det,rec} that must be present to load.
CPU_FOLDER_FILES = {
    "det": ("config.json", "inference.json", "inference.pdiparams", "inference.yml"),
    "rec": ("config.json", "inference.json", "inference.pdiparams", "inference.yml"),
}


@dataclass(frozen=True)
class OcrResult:
    """The text of one recognition run and a confidence on a 0..100 scale.

    ``confidence`` is ``None`` when no scored lines were found, or always for the
    ``paddleocr-vl`` build.
    """

    text: str
    confidence: float | None


def _validate_image(data: bytes) -> Any:
    """One static PNG, JPEG or WebP image under the pixel limit (the worker's checks)."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"The image exceeds {MAX_PIXELS:,} pixels")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Send one static PNG, JPEG or WebP image")
            image.load()
            return image.copy()
    except ValueError:
        raise
    except (OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Send a valid PNG, JPEG or WebP image") from exc


def _check_weights(directory: Path, build: str) -> None:
    """The weight folders for ``build`` are present and readable; otherwise FileNotFoundError."""
    if build == "ppocrv5-cpu":
        for folder, names in CPU_FOLDER_FILES.items():
            for name in names:
                path = directory / folder / name
                try:
                    with path.open("rb") as handle:
                        if not handle.read(1):
                            raise FileNotFoundError(f"PaddleOCR {build}/{folder}/{name} is empty")
                except FileNotFoundError:
                    raise FileNotFoundError(f"PaddleOCR {build} weights are missing under {directory}") from None
                except OSError as exc:
                    raise RuntimeError(f"PaddleOCR {build} weights are unreadable under {directory}") from exc
    else:
        if not (directory / "PP-DocLayoutV2").is_dir():
            raise FileNotFoundError(
                f"PaddleOCR {build} layout weights (PP-DocLayoutV2/) are missing under {directory}"
            )


def _build_cpu(directory: Path) -> Any:
    """PP-OCRv5 mobile det + rec from local folders on the CPU, with every model that would
    download on its own switched off, exactly as the worker builds it."""
    from paddleocr import PaddleOCR

    return PaddleOCR(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_detection_model_dir=str(directory / "det"),
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        text_recognition_model_dir=str(directory / "rec"),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        enable_mkldnn=False,  # Paddle 3.x oneDNN fails on these models
    )


def _add_nvidia_dll_folders() -> None:
    """On Windows, NVIDIA's pip packages (nvidia-cudnn-cu12, ...) keep their DLLs where Paddle does not look."""
    if os.name != "nt":
        return
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations if spec else None) or ():
        for folder in Path(root).glob("*/bin"):
            if str(folder) not in os.environ["PATH"].split(os.pathsep):
                os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
                os.add_dll_directory(str(folder))


def _build_vl(directory: Path) -> Any:
    """The PaddleOCR-VL pipeline in this process on an NVIDIA GPU, from local folders.

    It needs ``paddlepaddle-gpu``; with the CPU package there is no GPU device and ``load`` fails.
    """
    _add_nvidia_dll_folders()
    import paddle

    try:
        device = paddle.device.get_device()
    except Exception:
        device = "cpu"
    if not str(device).startswith("gpu"):
        raise RuntimeError("The paddleocr-vl build needs an NVIDIA GPU; none is available")

    from paddleocr import PaddleOCRVL

    try:
        return PaddleOCRVL(
            pipeline_version="v1",  # the pinned weights; PaddleOCR defaults to a newer one
            vl_rec_model_dir=str(directory),
            layout_detection_model_dir=str(directory / "PP-DocLayoutV2"),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load PaddleOCR-VL: {exc}") from exc


def _recognize_cpu(predictor: Any, image: Any) -> tuple[str, float | None]:
    """One PP-OCRv5 pass; line scores (0..1) are averaged and scaled to the 0..100 scale."""
    import numpy as np

    array = np.ascontiguousarray(np.array(image.convert("RGB"))[:, :, ::-1])  # BGR, the OpenCV convention
    try:
        results = list(predictor.predict(array))
    except Exception as exc:
        raise RuntimeError("PaddleOCR recognition failed") from exc

    lines: list[str] = []
    scores: list[float] = []
    for result in results:
        for text, score in zip(result.get("rec_texts", ()), result.get("rec_scores", ())):
            line = str(text or "").strip()
            if not line:
                continue
            lines.append(line)
            try:
                value = float(score)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                scores.append(min(max(value, 0.0), 1.0))
    confidence = sum(scores) / len(scores) * 100.0 if scores else None
    return "\n".join(lines), confidence


def _recognize_vl(predictor: Any, image: Any) -> tuple[str, None]:
    """One PaddleOCR-VL pass; layout + markdown, no confidence (always None)."""
    import numpy as np

    array = np.ascontiguousarray(np.array(image.convert("RGB"))[:, :, ::-1])
    try:
        results = list(predictor.predict(array))
    except Exception as exc:
        raise RuntimeError("PaddleOCR-VL recognition failed") from exc

    text = "\n\n".join(
        result.markdown["markdown_texts"] for result in results if hasattr(result, "markdown")
    )
    return text, None


class PaddleOcr:
    """One loaded PaddleOCR model.

    ``ppocrv5-cpu`` (the default) runs PP-OCRv5 mobile detection + recognition on the CPU with the
    worker's exact PaddleOCR arguments and returns plain text lines with a confidence on a 0..100
    scale. ``paddleocr-vl`` runs PaddleOCR-VL on an NVIDIA GPU and its confidence is always ``None``.

    Calls on one instance run one at a time.
    """

    def __init__(self, predictor: Any, build: str) -> None:
        self._predictor = predictor
        self._build = build
        self._loaded = True
        self._lock = asyncio.Lock()

    @classmethod
    async def load(cls, folder: str | Path, build: str = DEFAULT_BUILD) -> "PaddleOcr":
        """Load the ``build`` weights under ``folder`` into a new :class:`PaddleOcr`.

        Raises ``ValueError`` for an unknown build, ``FileNotFoundError`` when the weights are
        missing, and ``RuntimeError`` when the engine cannot start (including no GPU for the
        ``paddleocr-vl`` build).
        """
        if build not in BUILDS:
            raise ValueError(f"Unknown build {build!r}; expected one of {BUILDS!r}")
        directory = Path(folder) / build
        await asyncio.to_thread(_check_weights, directory, build)
        builder = _build_cpu if build == "ppocrv5-cpu" else _build_vl
        try:
            predictor = await asyncio.to_thread(builder, directory)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"PaddleOCR failed to load the {build} build") from exc
        return cls(predictor, build)

    async def recognize(self, image: bytes) -> OcrResult:
        """Recognize one PNG, JPEG or WebP page image and return its text and confidence.

        Raises ``ValueError`` for a bad image, ``RuntimeError`` when nothing is loaded or the
        engine fails. Runs one recognition at a time.
        """
        if not isinstance(image, (bytes, bytearray, memoryview)):
            raise ValueError("image must be bytes")
        data = bytes(image)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("The image exceeds 10 MiB")
        if not self._loaded:
            raise RuntimeError("PaddleOcr has not been loaded; call PaddleOcr.load first")
        async with self._lock:
            text, confidence = await asyncio.to_thread(self._run_sync, data)
        return OcrResult(text, confidence)

    async def unload(self) -> None:
        """Drop the loaded model. ``recognize`` on this instance raises ``RuntimeError`` after it."""
        self._predictor = None
        self._loaded = False

    def _run_sync(self, data: bytes) -> tuple[str, float | None]:
        image = _validate_image(data)
        if self._build == "ppocrv5-cpu":
            return _recognize_cpu(self._predictor, image)
        return _recognize_vl(self._predictor, image)
