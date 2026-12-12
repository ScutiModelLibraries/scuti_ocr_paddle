# Changelog

## 0.1.0

- Requires `paddleocr` 3.x: an install could pick 2.10, where every `recognize()` failed.

The PaddleOCR service became a library. `OCR_Paddle_Model` (at git tag `service-final`) was ported into `scuti_ocr_paddle`: the web server, tokens, admin page, Docker, and settings are gone; what remains is `download(folder, build)`, the `OcrResult` dataclass, and the `PaddleOcr` class.

- Two builds: `ppocrv5-cpu` (default, PP-OCRv5 mobile detection + recognition on the CPU, the worker's exact PaddleOCR arguments with every auto-downloading sub-model off and `enable_mkldnn=False`) and `paddleocr-vl` (PaddleOCR-VL on an NVIDIA GPU, confidence `None`).
- `paddleocr-vl` is UNTESTED: it has never been run against the real models, needs an NVIDIA GPU, and its PaddleOCR arguments come from Baidu's docs without a GPU host to verify them.
- CPU build keeps the worker's limits: one static PNG/JPEG/WEBP image, at most 10 MiB and 16,000,000 pixels, one recognition at a time, confidence on a 0..100 scale.
- Weights download with `huggingface_hub.snapshot_download`: `PaddlePaddle/PP-OCRv5_mobile_{det,rec}` for `ppocrv5-cpu`, `PaddlePaddle/PaddleOCR-VL` (pinned revision) for `paddleocr-vl`.
- Linux needs `libgl1`, `libglib2.0-0`, and `libgomp1` (OpenCV not headless, PaddlePaddle OpenMP).
