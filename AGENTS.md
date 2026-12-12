# scuti_ocr_paddle

PaddleOCR as a library: PP-OCRv5 mobile OCR on the CPU (`ppocrv5-cpu`, the default) and PaddleOCR-VL on an NVIDIA GPU (`paddleocr-vl`). No web server, no tokens, no settings files, no Docker.

## Layout

- `pyproject.toml`: hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src layout.
- `src/scuti_ocr_paddle/__init__.py`: exports `BUILDS`, `DEFAULT_BUILD`, `download`, `OcrResult`, `PaddleOcr`.
- `src/scuti_ocr_paddle/ocr.py`: `OcrResult`, `PaddleOcr`, and the CPU and VL engines.
- `src/scuti_ocr_paddle/download.py`: `download(folder, build)` via `huggingface_hub.snapshot_download`.
- `README.md`, `AGENTS.md`, `CLAUDE.md`, `CHANGELOG.md`, `LICENSE`, `.gitignore` stay as they are.

## Rules

- Importing the package stays fast: `paddleocr`, `paddlepaddle` are imported inside functions.
- Public calls that load, infer or download are `async`; blocking work runs with `asyncio.to_thread`.
- One `asyncio.Lock` guards inference on each instance: one recognition at a time.
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights or model, `RuntimeError` the engine failed.
- `paddleocr-vl` needs an NVIDIA GPU, confidence is `None`; run once on Windows 11 with an RTX 4050 Laptop (6 GB), on one clean page. It asks for `pipeline_version="v1"` to match the pinned weights: change both together.
- Do not write or run tests, commit, create a branch or worktree, or touch files outside this folder.
