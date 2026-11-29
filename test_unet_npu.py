"""Compiles the exported UNet for the NPU (cached as an EP-context model) and benchmarks one step."""
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as qnn

src = Path(sys.argv[1])
ctx = src.with_name(src.stem + ".npu_ctx.onnx")
target = sys.argv[2] if len(sys.argv) > 2 else "npu"

ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
want = ort.OrtHardwareDeviceType.NPU if target == "npu" else ort.OrtHardwareDeviceType.GPU
dev = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider" and d.device.type == want]

so = ort.SessionOptions()
so.log_severity_level = 2
opts = {"htp_performance_mode": "burst", "enable_htp_fp16_precision": "1"} if target == "npu" else {}
if ctx.exists() and target == "npu":
    model = ctx
else:
    model = src
    if target == "npu":
        so.add_session_config_entry("ep.context_enable", "1")
        so.add_session_config_entry("ep.context_file_path", str(ctx))
        so.add_session_config_entry("ep.context_embed_mode", "0")
so.add_provider_for_devices(dev, opts)

print(f"RESULT compiling {model.name} for {target}", flush=True)
t = time.time()
s = ort.InferenceSession(str(model), so)
print(f"RESULT session ready in {time.time() - t:.0f}s", flush=True)

feeds = {}
for i in s.get_inputs():
    shape = [d if isinstance(d, int) else 1 for d in i.shape]
    dt = np.float16 if "float16" in i.type else np.float32
    feeds[i.name] = (np.random.rand(*shape) * (500 if i.name == "timestep" else 1)).astype(dt)
for k in range(3):
    t = time.time()
    out = s.run(None, feeds)[0]
    print(f"RESULT step {k}: {time.time() - t:.2f}s  out {out.shape} finite={np.isfinite(out).all()}", flush=True)
