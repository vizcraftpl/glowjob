"""Makes BiRefNet-lite runnable on NPUs and TensorRT: every DeformConv becomes GridSample + 1x1 Convs.

The Hexagon NPU (QNN) has no deformable convolution, so birefnet-general-lite-dc.onnx ran on the CPU only.
A deformable conv is "sample the input at shifted points, then a plain conv". This rewrites it exactly that way,
with ops QNN HTP and TensorRT both support:

  for each kernel row i:   grid  = base positions + learned offsets (normalised to -1..1)
                           s     = GridSample(x, grid, bilinear, zeros, align_corners=1) * mask
                           acc  += Conv1x1(s, W[:, :, i, :])
  out = acc + bias

Same weights, so the same masks (up to fp16 rounding). One kernel row at a time keeps the sampled tensor at
C x kW x H x W (59 MB fp16 for the biggest one) instead of C x kH*kW x H x W (~400 MB).
The input is fixed to 1x3x1024x1024 (NPU programs need static shapes). Pure graph edit, no model code is run.

Usage:  python patch_birefnet_npu.py   models/birefnet-general-lite-dc.onnx -> models/birefnet-general-lite-npu.onnx
        python patch_birefnet_npu.py SRC DST
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

BASE = Path(__file__).resolve().parent
SRC = BASE / "models" / "birefnet-general-lite-dc.onnx"
DST = BASE / "models" / "birefnet-general-lite-npu.onnx"
SIZE = 1024


def _init(m, name):
    for i in m.graph.initializer:
        if i.name == name:
            return numpy_helper.to_array(i)
    for n in m.graph.node:
        if n.op_type == "Constant" and n.output[0] == name:
            return numpy_helper.to_array(n.attribute[0].t)
    raise KeyError(name)


def _shapes(m) -> dict:
    inf = shape_inference.infer_shapes(m, data_prop=True)
    out = {}
    for vi in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output):
        dims = [d.dim_value if d.HasField("dim_value") else None for d in vi.type.tensor_type.shape.dim]
        out[vi.name] = dims
    return out


def fix_input(m, size=SIZE):
    for inp in m.graph.input:
        if inp.name in {i.name for i in m.graph.initializer}:
            continue
        dims = inp.type.tensor_type.shape.dim
        for d, v in zip(dims, (1, 3, size, size)):
            d.ClearField("dim_param")
            d.dim_value = v


class Rewriter:
    def __init__(self, m):
        self.m = m
        self.inits = []
        self.const_cache = {}

    def const(self, name, arr):
        arr = np.ascontiguousarray(arr)
        key = (arr.dtype.str, arr.shape, arr.tobytes()) if arr.size <= 4096 else None
        if key is not None and key in self.const_cache:
            return self.const_cache[key]
        self.inits.append(numpy_helper.from_array(arr, name))
        if key is not None:
            self.const_cache[key] = name
        return name

    def deform(self, n, shapes):
        """Nodes replacing one DeformConv(x, W, offset, B, mask)."""
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        x, w_name, off = n.input[0], n.input[1], n.input[2]
        b_name = n.input[3] if len(n.input) > 3 and n.input[3] else ""
        mask = n.input[4] if len(n.input) > 4 and n.input[4] else ""
        W = _init(self.m, w_name).astype(np.float32)
        O, C, kh, kw = W.shape
        assert a.get("group", 1) == 1, "grouped DeformConv not supported"
        og = a.get("offset_group", 1)
        sh, sw = a.get("strides", [1, 1])
        dh, dw = a.get("dilations", [1, 1])
        pt, pl, _, _ = a.get("pads", [0, 0, 0, 0])
        _, _, H, Wd = shapes[x]
        _, _, oH, oW = shapes[off]
        assert None not in (H, Wd, oH, oW), f"{n.name}: needs static shapes"
        K, Cg, P = kh * kw, C // og, n.name.replace("/", "_") or f"dc{id(n)}"
        nodes = []

        def node(op, ins, attrs=None, out=None):
            out = out or f"{P}_{op}_{len(nodes)}"
            nodes.append(helper.make_node(op, ins, [out], name=out, **(attrs or {})))
            return out

        # grid in normalised coords (align_corners=1: pixel p <-> -1 + 2p/(size-1)); offsets are (dy, dx) per tap
        oy = (np.arange(oH) * sh - pt).astype(np.float32)
        ox = (np.arange(oW) * sw - pl).astype(np.float32)
        base = np.zeros((1, K * 2, oH, oW), np.float32)
        for i in range(kh):
            for j in range(kw):
                k = i * kw + j
                base[0, 2 * k] = (oy[:, None] + i * dh) * (2.0 / max(H - 1, 1)) - 1.0
                base[0, 2 * k + 1] = (ox[None, :] + j * dw) * (2.0 / max(Wd - 1, 1)) - 1.0
        scale = np.tile(np.array([2.0 / max(H - 1, 1), 2.0 / max(Wd - 1, 1)], np.float32), K).reshape(1, K * 2, 1, 1)
        g = node("Reshape", [off, self.const(f"{P}_s0", np.array([og, K * 2, oH, oW], np.int64))])
        g = node("Mul", [g, self.const(f"{P}_scale", scale)])
        g = node("Add", [g, self.const(f"{P}_base", base)])
        g = node("Reshape", [g, self.const(f"{P}_s1", np.array([og * K, 2, oH, oW], np.int64))])
        g = node("Gather", [g, self.const(f"{P}_yx", np.array([1, 0], np.int64))], {"axis": 1})   # (dy,dx)->(x,y)
        g = node("Transpose", [g], {"perm": [0, 2, 3, 1]})                                         # og*K,oH,oW,2
        xg = node("Reshape", [x, self.const(f"{P}_s2", np.array([og, Cg, H, Wd], np.int64))]) if og > 1 else x
        if mask:
            mk = node("Reshape", [mask, self.const(f"{P}_s3", np.array([og, K, oH, oW], np.int64))])
        acc = None
        for i in range(kh):    # one kernel row at a time
            gi = node("Slice", [g, self.const(f"{P}_b{i}", np.array([i * kw], np.int64)),
                                self.const(f"{P}_e{i}", np.array([(i + 1) * kw], np.int64)),
                                self.const(f"{P}_ax0", np.array([0], np.int64))]) if og == 1 else None
            if og > 1:
                gi = node("Reshape", [g, self.const(f"{P}_s4", np.array([og, K, oH, oW, 2], np.int64))])
                gi = node("Slice", [gi, self.const(f"{P}_b{i}", np.array([i * kw], np.int64)),
                                    self.const(f"{P}_e{i}", np.array([(i + 1) * kw], np.int64)),
                                    self.const(f"{P}_ax1", np.array([1], np.int64))])
            gi = node("Reshape", [gi, self.const(f"{P}_s5", np.array([og, kw * oH, oW, 2], np.int64))])
            s = node("GridSample", [xg, gi], {"mode": "bilinear", "padding_mode": "zeros", "align_corners": 1})
            # s: og, Cg, kw*oH, oW
            if mask:
                mi = node("Slice", [mk, self.const(f"{P}_b{i}", np.array([i * kw], np.int64)),
                                    self.const(f"{P}_e{i}", np.array([(i + 1) * kw], np.int64)),
                                    self.const(f"{P}_ax1", np.array([1], np.int64))])
                mi = node("Reshape", [mi, self.const(f"{P}_s6", np.array([og, 1, kw * oH, oW], np.int64))])
                s = node("Mul", [s, mi])
            s = node("Reshape", [s, self.const(f"{P}_s7", np.array([1, C * kw, oH, oW], np.int64))])  # ch = c*kw+j
            wi = W[:, :, i, :].reshape(O, C * kw, 1, 1)
            ins = [s, self.const(f"{P}_w{i}", wi)]
            if acc is None and b_name:
                ins.append(b_name)
            y = node("Conv", ins, {"kernel_shape": [1, 1]}, out=n.output[0] if kh == 1 else None)
            acc = y if acc is None else node("Add", [acc, y], out=n.output[0] if i == kh - 1 else None)
        return nodes


def patch(m) -> int:
    # birefnet-general-lite-dc.onnx still has its five 1x1 deformable convs (aspp1) spelled out as GatherND
    # chains, which QNN rejects: turn them into DeformConv first, then everything below rewrites them too
    import patch_birefnet_deformconv
    if any(n.op_type == "GatherND" for n in m.graph.node):
        print(f"{patch_birefnet_deformconv.patch(m, only_aspp_deforms=False)} more deformable convs -> DeformConv")
    fix_input(m)
    shapes = _shapes(m)
    rw = Rewriter(m)
    out, count = [], 0
    for n in m.graph.node:
        if n.op_type == "DeformConv":
            out.extend(rw.deform(n, shapes))
            count += 1
        else:
            out.append(n)
    del m.graph.node[:]
    m.graph.node.extend(out)
    m.graph.initializer.extend(rw.inits)
    used = {i for n in m.graph.node for i in n.input}
    inits = [i for i in m.graph.initializer if i.name in used]
    del m.graph.initializer[:]
    m.graph.initializer.extend(inits)
    del m.graph.value_info[:]
    return count


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else DST
    m = onnx.load(str(src))
    n = patch(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    print(f"replaced {n} DeformConvs -> {dst.name} ({dst.stat().st_size / 2**20:.0f} MB)")
