import asyncio
import importlib.util
import io
import os
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from scuti_ocr_paddle import PaddleOcr, download, ocr


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    seen = {}

    def snapshot_download(*, repo_id, local_dir, allow_patterns, **kw):
        names = [n for n in allow_patterns if "*" not in n] or ["model.safetensors", "PP-DocLayoutV2/inference.yml"]
        for name in names:
            target = Path(local_dir) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")

    class PaddleOCR:
        def __init__(self, **kw):
            assert kw["device"] == "cpu" and kw["enable_mkldnn"] is False

        def predict(self, array):
            return [{"rec_texts": ["Hi", " ", "there"], "rec_scores": [0.9, 0.1, 0.7]}]

    class PaddleOCRVL:
        def __init__(self, **kw):
            seen.update(kw)

        def predict(self, array):
            return [types.SimpleNamespace(markdown={"markdown_texts": "# Page"})]

    paddle = types.SimpleNamespace(device=types.SimpleNamespace(get_device=lambda: "gpu:0"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR, PaddleOCRVL=PaddleOCRVL))
    monkeypatch.setitem(sys.modules, "paddle", paddle)
    return seen


def _png():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, "PNG")
    return buffer.getvalue()


def test_cpu_download_then_recognize(tmp_path):
    async def go():
        with pytest.raises(FileNotFoundError):
            await PaddleOcr.load(tmp_path)
        folder = await download(tmp_path)
        engine = await PaddleOcr.load(folder)  # what download returns is what load takes
        result = await engine.recognize(_png())
        assert result.text == "Hi\nthere" and result.confidence == pytest.approx(80)
        for bad in (b"nope", b"x" * (10 * 1024 * 1024 + 1)):
            with pytest.raises(ValueError):
                await engine.recognize(bad)
        await engine.unload()
        with pytest.raises(RuntimeError):
            await engine.recognize(_png())

    asyncio.run(go())


def test_vl_uses_the_downloaded_weights(fakes, tmp_path):
    async def go():
        folder = await download(tmp_path, "paddleocr-vl")
        engine = await PaddleOcr.load(folder, "paddleocr-vl")
        assert (await engine.recognize(_png())).text == "# Page"
        assert (Path(fakes["vl_rec_model_dir"]) / "model.safetensors").is_file()
        assert Path(fakes["layout_detection_model_dir"]).is_dir()
        assert fakes["pipeline_version"] == "v1"

    asyncio.run(go())


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_nvidia_dll_folders_go_on_the_path_once(monkeypatch, tmp_path):
    bin_folder = tmp_path / "cudnn" / "bin"
    bin_folder.mkdir(parents=True)
    added = []
    spec = types.SimpleNamespace(submodule_search_locations=[str(tmp_path)])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    monkeypatch.setattr(os, "add_dll_directory", added.append)
    monkeypatch.setenv("PATH", "x")
    ocr._add_nvidia_dll_folders()
    ocr._add_nvidia_dll_folders()
    assert os.environ["PATH"] == f"{bin_folder}{os.pathsep}x" and added == [str(bin_folder)]
