"""8-bit (or 16-bit activation) QDQ version of the NPU cut-out, for a faster Hexagon NPU program.

The fp16 program (birefnet-general-lite-npu.onnx) runs fully on the NPU but is only a bit faster than the
CPU on Snapdragon X. HTP is much faster in integer math, so this calibrates the model on real photos and writes
a QDQ model that QNN compiles to int8 (or int16 activations, int8 weights).

  python quantize_birefnet_npu.py PHOTO_DIR                      -> models/birefnet-general-lite-npu-a8w8.onnx
  python quantize_birefnet_npu.py PHOTO_DIR --act u16            -> models/birefnet-general-lite-npu-a16w8.onnx
  then:  python test_cutout_npu.py --model models/birefnet-general-lite-npu-a8w8.onnx --ep npu --strict PHOTOS...
         python compile_for_phone.py --target x1e --only birefnet-general-lite-npu.onnx --cutout-src <that model>

Calibration uses up to --max photos (jpg/png) with exactly the app's preprocessing (1024 px, ImageNet mean/std).
NVIDIA keeps using the float model (TensorRT fp16 is already 0.13 s).
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

BASE = Path(__file__).resolve().parent
SRC = BASE / "models" / "birefnet-general-lite-npu.onnx"


def prep(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("RGB").resize((1024, 1024), Image.LANCZOS), dtype=np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return np.transpose(a, (2, 0, 1))[None].astype(np.float32)


class Photos(CalibrationDataReader):
    def __init__(self, files, input_name):
        self.files, self.name, self.i = files, input_name, 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        f = self.files[self.i]
        self.i += 1
        print(f"  calibrating {self.i}/{len(self.files)}: {f.name}", flush=True)
        return {self.name: prep(f)}

    def rewind(self):
        self.i = 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("photos", type=Path, help="folder with calibration photos (people, objects, pets...)")
    a.add_argument("--act", choices=("u8", "u16"), default="u8", help="activation type (u16 = better quality, slower)")
    a.add_argument("--max", type=int, default=24)
    a.add_argument("--per-tensor", action="store_true", help="uint8 per-tensor weights instead of int8 per-channel")
    a.add_argument("--ln", choices=("u8", "float"), default="u8",
                   help="LayerNorm: uint8 gamma (QNN HTP rejects int8 gamma) or left unquantized (fp16 on the NPU)")
    a.add_argument("--method", choices=("minmax", "entropy", "percentile"), default="minmax")
    a.add_argument("--src", type=Path, default=SRC)
    a.add_argument("--out", type=Path)
    args = a.parse_args()

    files = sorted(p for p in args.photos.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:args.max]
    if not files:
        raise SystemExit(f"no photos in {args.photos}")
    out = args.out or args.src.with_name(f"{args.src.stem}-a{args.act[1:]}w8{'-lnf' if args.ln == 'float' else ''}.onnx")
    pre = out.with_name(out.stem + ".pre.onnx")
    print(f"preprocessing {args.src.name} for QNN ...", flush=True)
    changed = qnn_preprocess_model(str(args.src), str(pre), fuse_layernorm=True)
    model = pre if changed else args.src

    import onnx
    g = onnx.load(str(model), load_external_data=False).graph
    name = g.input[0].name
    # sampling positions stay 16-bit: 8 bits over -1..1 would be a whole pixel off at 256 px feature maps
    grids = {n.input[1] for n in g.node if n.op_type == "GridSample"}
    overrides = {t: [{"quant_type": QuantType.QUInt16}] for t in grids}
    # QNN HTP's LayerNorm takes a uint8 gamma only (int8 per-tensor gamma: every Swin LayerNorm rejected, error 3110)
    lns = [n for n in g.node if n.op_type == "LayerNormalization"]
    exclude = None
    if args.ln == "u8":
        overrides.update({n.input[1]: [{"quant_type": QuantType.QUInt8}] for n in lns})
    else:
        exclude = [n.name for n in lns]
    act = QuantType.QUInt16 if args.act == "u16" else QuantType.QUInt8
    method = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
              "percentile": CalibrationMethod.Percentile}[args.method]
    wt = QuantType.QUInt8 if args.per_tensor else QuantType.QInt8
    print(f"{len(grids)} GridSample grids kept at 16 bits", flush=True)
    print(f"calibrating on {len(files)} photos, activations {act.name}, weights {wt.name} "
          f"{'per-tensor' if args.per_tensor else 'per-channel'}, {args.method}", flush=True)
    cfg = get_qnn_qdq_config(str(model), Photos(files, name), calibrate_method=method, activation_type=act,
                             weight_type=wt, per_channel=not args.per_tensor,
                             init_overrides=overrides or None, nodes_to_exclude=exclude)
    quantize(str(model), str(out), cfg)
    pre.unlink(missing_ok=True)
    print(f"wrote {out} ({out.stat().st_size / 2**20:.0f} MB)", flush=True)
