"""The PC model download's file selection (model_download.py).  Run:  .venv\\Scripts\\python.exe -m pytest tests -q"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_download as md  # noqa: E402

FILES = md.parse(json.dumps({"files": [
    {"path": "birefnet-general-lite-dc.onnx", "size": 180, "sha256": "A", "set": "shared"},
    {"path": "portable/tokenizer/vocab.json", "size": 1, "sha256": "b", "set": "shared"},
    {"path": "npu/X1E/unet_npu/unet_384x512.npu_ctx.onnx", "size": 2, "sha256": "c", "set": "npu/X1E"},
    {"path": "npu/X1E/unet_npu/unet_384x512.npu_ctx_qnn.bin", "size": 1900, "sha256": "d", "set": "npu/X1E"},
    {"path": "cpu/portable/unet.onnx", "size": 900, "sha256": "e", "set": "cpu"},
]}))


def test_x_elite_with_npu_gets_npu_programs_at_their_local_paths():
    s = md.set_for(FILES, "X1E", npu=True)
    assert s == "npu/X1E"
    need = md.needed(FILES, s)
    assert [p for _, p in need] == ["portable/tokenizer/vocab.json", "birefnet-general-lite-dc.onnx",
                                    "unet_npu/unet_384x512.npu_ctx.onnx", "unet_npu/unet_384x512.npu_ctx_qnn.bin"]


def test_cpu_set_without_programs_or_npu():
    for chip, npu in (("X1P", True), ("X1E", False), (None, False)):
        s = md.set_for(FILES, chip, npu)
        assert s == "cpu"
        assert "portable/unet.onnx" in [p for _, p in md.needed(FILES, s)]


def test_checksums_are_lower_case():
    assert FILES[0]["sha256"] == "a"
