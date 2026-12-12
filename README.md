# scuti_ocr_paddle

PaddleOCR as a library: **PP-OCRv5 mobile OCR on the CPU** and **PaddleOCR-VL on an NVIDIA GPU (untested)**.

Ported from the `OCR_Paddle_Model` service (git tag `service-final`) and its LocalRouter paddle worker into the `scuti_ocr_paddle` library. No web server, no tokens, no settings files, no Docker: install it and call it.

## Install

```bash
uv add "scuti-ocr-paddle @ git+https://github.com/ScutiModelLibraries/scuti_ocr_paddle.git"
```

## Builds

- `ppocrv5-cpu` (default): PP-OCRv5 mobile detection + recognition on the CPU. Plain text lines with a confidence on a 0..100 scale.
- `paddleocr-vl` — **untested**: PaddleOCR-VL on an NVIDIA GPU. It needs a GPU and `paddlepaddle-gpu` in place of `paddlepaddle`; `load()` raises `RuntimeError` when none is available. Its confidence is always `None`. It has never been run against the real models.

```python
from scuti_ocr_paddle import BUILDS, DEFAULT_BUILD, download, PaddleOcr

await download("/path/to/weights")                 # ppocrv5-cpu weights
ocr = await PaddleOcr.load("/path/to/weights")     # ppocrv5-cpu
result = await ocr.recognize(image_bytes)          # OcrResult(text, confidence)
await ocr.unload()
```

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
- `paddleocr-vl` is UNTESTED. Say so before using it on real data; it needs an NVIDIA GPU and its PaddleOCR arguments come from Baidu's docs without a GPU host to verify them.
- Importing `scuti_ocr_paddle` stays fast: PaddlePaddle and PaddleOCR are imported inside functions.
