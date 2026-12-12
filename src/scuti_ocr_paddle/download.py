"""Downloading PaddleOCR weights for a build into a folder.

Ported from the LocalRouter paddle worker and the old OCR_Paddle_Model service. Each build's
Hugging Face repositories are fetched with ``huggingface_hub.snapshot_download`` into
``folder/<build>/`` (GPU-library rule: no ``client`` argument).
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

BUILDS = ("ppocrv5-cpu", "paddleocr-vl")
DEFAULT_BUILD = "ppocrv5-cpu"

# Build -> (repo, subfolder of folder/<build>, revision, files). The layout is what PaddleOcr.load reads.
_CPU_FILES = ("config.json", "inference.json", "inference.pdiparams", "inference.yml")
_BUILD_REPOS = {
    "ppocrv5-cpu": [
        ("PaddlePaddle/PP-OCRv5_mobile_det", "det", None, _CPU_FILES),
        ("PaddlePaddle/PP-OCRv5_mobile_rec", "rec", None, _CPU_FILES),
    ],
    "paddleocr-vl": [  # model files at the top, the layout model in PP-DocLayoutV2/
        ("PaddlePaddle/PaddleOCR-VL", "", "967022274027de13da6925a6ea615ac60c298aa8", ("*", "PP-DocLayoutV2/**")),
    ],
}


async def download(folder: str | os.PathLike, build: str = DEFAULT_BUILD) -> Path:
    """Download the weights of ``build`` into ``folder/<build>/`` and return ``Path(folder)``,
    which is what :meth:`PaddleOcr.load` takes.

    Files already downloaded are skipped. Raises ``ValueError`` for an unknown build and
    ``RuntimeError`` when a download fails.
    """
    if build not in BUILDS:
        raise ValueError(f"Unknown build {build!r}; expected one of {BUILDS!r}")

    from huggingface_hub import snapshot_download

    for repo, subfolder, revision, patterns in _BUILD_REPOS[build]:
        target = Path(folder) / build / subfolder
        kwargs = dict(repo_id=repo, local_dir=str(target), allow_patterns=list(patterns))
        if revision is not None:
            kwargs["revision"] = revision
        try:
            target.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(snapshot_download, **kwargs)
        except Exception as exc:
            raise RuntimeError(f"Failed to download PaddleOCR weights for build {build!r} ({repo})") from exc
    return Path(folder)
