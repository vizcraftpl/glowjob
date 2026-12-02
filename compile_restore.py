"""Compiles the Denoise and Low-light fix models (models/restore/, export_restore_models.py) into Hexagon NPU programs
for every supported chip, with the same cross-device prepare as compile_for_phone.py:

  x1e       Snapdragon X Elite / Plus PCs (Hexagon v73)   -> models/pc_npu/X1E/restore_npu/
  flip6     Snapdragon 8 Gen 3 phones (SM8650, v75)       -> models/phone_npu/SM8650/restore_npu/
  motorola  Snapdragon 8 Gen 5 phones (SM8845, v81)       -> models/phone_npu/SM8845/restore_npu/
  sd7gen4   Snapdragon 7 Gen 4 phones (SM7750, v73, int8) -> models/phone_npu/SM7750/restore_npu/
            (compiles models/int8/restore_npu/ from quantize_midrange.py: that NPU has no fp16)

Usage:  python compile_restore.py                 (all targets)
        python compile_restore.py --target x1e
"""
import argparse
from pathlib import Path

import onnxruntime as ort
import onnxruntime_qnn as qnn

import compile_for_phone as cfp

SRC = Path(__file__).resolve().parent / "models" / "restore"
MODELS = ("lowlight_curves_256.onnx", "nafnet_denoise_1024.onnx")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--target", choices=sorted(cfp.TARGETS), action="append")
    targets = a.parse_args().target or sorted(cfp.TARGETS)
    ort.set_default_logger_severity(3)
    ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
    dev = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"
           and d.device.type == ort.OrtHardwareDeviceType.NPU]
    for t in targets:
        cfp.use_target(t)   # (the X1E program's label, SC8380XP, is checked through cfp.LABEL)
        print(f"target {t}: {cfp.SOC_NAME}, Hexagon v{cfp.HTP_ARCH}, {cfp.PRECISION} -> {cfp.OUT / 'restore_npu'}",
              flush=True)
        for m in MODELS:
            cfp.compile_one(f"restore_npu/{m}", SRC / m, dev)
    print("All done", flush=True)


if __name__ == "__main__":
    main()
