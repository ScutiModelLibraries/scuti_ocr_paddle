# scuti_ocr_paddle

PaddleOCR as a library: **PP-OCRv5 mobile OCR on the CPU** and **PaddleOCR-VL on an NVIDIA GPU**.

Ported from the `OCR_Paddle_Model` service (git tag `service-final`) and its LocalRouter paddle worker into the `scuti_ocr_paddle` library. No web server, no tokens, no settings files, no Docker: install it and call it.

## Install

```bash
uv add "scuti-ocr-paddle @ git+https://github.com/ScutiModelLibraries/scuti_ocr_paddle.git"
```

## Builds

- `ppocrv5-cpu` (default): PP-OCRv5 mobile detection + recognition on the CPU. Plain text lines with a confidence on a 0..100 scale.
- `paddleocr-vl`: PaddleOCR-VL (version 1 weights, about 2.1 GB) on an NVIDIA GPU; see the setup below. `load()` raises `RuntimeError` when no GPU is available. Its confidence is always `None`. It has been run once on Windows 11 with an RTX 4050 Laptop (6 GB), on one clean page.

```python
from scuti_ocr_paddle import BUILDS, DEFAULT_BUILD, download, PaddleOcr

await download("/path/to/weights")                 # ppocrv5-cpu weights
ocr = await PaddleOcr.load("/path/to/weights")     # ppocrv5-cpu
result = await ocr.recognize(image_bytes)          # OcrResult(text, confidence)
await ocr.unload()
```

## PaddleOCR-VL setup

The GPU package of PaddlePaddle has to replace the CPU one. Add this to the **installing** project's
`pyproject.toml` (it does not carry over from a library):

```toml
[tool.uv]
override-dependencies = ["paddlepaddle ; sys_platform == 'never'"]

[tool.uv.sources]
paddlepaddle-gpu = { index = "paddle-cu126" }

[[tool.uv.index]]
name = "paddle-cu126"
url = "https://www.paddlepaddle.org.cn/packages/stable/cu126/"
explicit = true
```

Then install with the `vl` extra:

```bash
uv add "scuti-ocr-paddle[vl] @ git+https://github.com/ScutiModelLibraries/scuti_ocr_paddle.git" "paddlepaddle-gpu>=3.2"
```

On Windows the extra brings NVIDIA's cuDNN package, and `load()` puts its DLLs on the process search path.

## System libraries (Linux)

PaddlePaddle's `libpaddle.so` needs OpenMP, and PaddleX pulls OpenCV (not headless), so install:

- `libgl1`
- `libglib2.0-0`
- `libgomp1`

## Dependencies

`paddleocr`, `paddlepaddle`, `pillow>=10`, `numpy`, `huggingface-hub`.

## Example

```python
import asyncio
from pathlib import Path

from scuti_ocr_paddle import DEFAULT_BUILD, download, PaddleOcr


async def main() -> None:
    weights = Path("/path/to/weights")
    await download(weights, DEFAULT_BUILD)
    ocr = await PaddleOcr.load(weights, DEFAULT_BUILD)
    try:
        image = Path("page.png").read_bytes()
        result = await ocr.recognize(image)
        print(result.text)
        print("confidence:", result.confidence)
    finally:
        await ocr.unload()


asyncio.run(main())
```

## Notes

- The CPU build keeps the worker's limits: one static PNG/JPEG/WEBP image, at most 10 MiB and 16,000,000 pixels, one recognition at a time.
- `paddleocr-vl` has had one trial run. Check its output on your own pages before relying on it.
- Importing `scuti_ocr_paddle` stays fast: PaddlePaddle and PaddleOCR are imported inside functions.
