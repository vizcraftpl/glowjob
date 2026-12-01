"""Compiles the Denoise and Low-light fix models (models/restore/, export_restore_models.py) into Hexagon NPU programs
for every supported chip, with the same cross-device prepare as compile_for_phone.py:

  x1e       Snapdragon X Elite / Plus PCs (Hexagon v73)   -> models/pc_npu/X1E/restore_npu/
  flip6     Snapdragon 8 Gen 3 phones (SM8650, v75)       -> models/phone_npu/SM8650/restore_npu/
  motorola  Snapdragon 8 Gen 5 phones (SM8845, v81)       -> models/phone_npu/SM8845/restore_npu/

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
        cfp.SOC_NAME, cfp.SOC_MODEL, cfp.HTP_ARCH = cfp.TARGETS[t]
        cfp.OUT = cfp.BASE / "models" / ("pc_npu" if t == "x1e" else "phone_npu") / cfp.SOC_NAME
        if t == "x1e":   # the program's label names the SoC, SC8380XP, not the folder name
            cfp.SOC_NAME = "SC8380XP"
        print(f"target {t}: {cfp.SOC_NAME}, Hexagon v{cfp.HTP_ARCH} -> {cfp.OUT / 'restore_npu'}", flush=True)
        for m in MODELS:
            cfp.compile_one(f"restore_npu/{m}", SRC / m, dev)
    print("All done", flush=True)


if __name__ == "__main__":
    main()
