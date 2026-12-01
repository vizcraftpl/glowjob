"""Replaces BiRefNet-lite's expanded deformable convolutions with the native ONNX DeformConv op.

The public ONNX (rembg's BiRefNet-general-lite) spells each of its 15 deformable convs out as bilinear gathers on
64 x 49 x 256 x 256 tensors (~784 MB each, several alive at once): ~5.7 GB peak RAM, which gets the Android app
killed. Each block (offset_conv, modulator = 2*sigmoid(modulator_conv), gather/reshape chain, stride-k Conv, bias
Add) becomes one DeformConv(x, W, offset, B, mask). Pure graph edit, no model code is run.
Usage:  python patch_birefnet_deformconv.py   ->  models/birefnet-general-lite-dc.onnx
"""
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, version_converter

BASE = Path(__file__).resolve().parent
SRC = BASE / "models" / "birefnet-general-lite.onnx"
DST = BASE / "models" / "birefnet-general-lite-dc.onnx"


def const_value(m, name):
    for i in m.graph.initializer:
        if i.name == name:
            return numpy_helper.to_array(i)
    for n in m.graph.node:
        if n.op_type == "Constant" and n.output[0] == name:
            return numpy_helper.to_array(n.attribute[0].t)
    raise KeyError(name)


def patch(m, only_aspp_deforms=True):
    """only_aspp_deforms=False also takes the 1x1 deformable convs (aspp1/atrous_conv) and skips blocks that are
    already DeformConv, so it can finish a model this script made earlier (patch_birefnet_npu.py does that)."""
    nodes = list(m.graph.node)
    byname = {n.name: n for n in nodes}
    consumers = {}
    for n in nodes:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    prefixes = sorted({re.match(r"(.*/atrous_conv/)", n.name).group(1) for n in nodes
                       if (not only_aspp_deforms or "aspp_deforms" in n.name) and "/atrous_conv/" in n.name})
    prefixes = [P for P in prefixes if P + "Conv" in byname and P + "offset_conv/Conv" in byname
                and P + "DeformConv" not in byname]
    keep_suffix = ("offset_conv/Conv", "modulator_conv/Conv", "Sigmoid")
    remove, new_nodes = set(), []
    for P in prefixes:
        inP = lambda n: n.name.startswith(P)
        off = byname[P + "offset_conv/Conv"]
        sig = byname[P + "Sigmoid"]
        mul = [c for c in consumers[sig.output[0]] if c.op_type == "Mul" and inP(c)][0]
        two = float(const_value(m, [i for i in mul.input if i != sig.output[0]][0]))
        assert abs(two - 2.0) < 1e-6, two
        fin = byname[P + "Conv"]
        adds = [c for c in consumers[fin.output[0]] if c.op_type == "Add" and inP(c)]
        w0 = const_value(m, fin.input[1])
        if adds:
            add = adds[0]
            bias = const_value(m, [i for i in add.input if i != fin.output[0]][0]).reshape(-1).astype(np.float32)
        else:   # conv without bias: the DeformConv takes the final Conv's place
            add, bias = fin, np.zeros(w0.shape[0], np.float32)
        attrs = {a.name: helper.get_attribute_value(a) for a in off.attribute}
        k = attrs["kernel_shape"][0]
        w = const_value(m, fin.input[1])
        og = const_value(m, off.input[1]).shape[0] // (2 * k * k)
        bname = P + "deform_bias"
        m.graph.initializer.append(numpy_helper.from_array(bias, bname))
        new_nodes.append((add, helper.make_node(
            "DeformConv", [off.input[0], fin.input[1], off.output[0], bname, mul.output[0]], [add.output[0]],
            name=P + "DeformConv", kernel_shape=[k, k], pads=attrs.get("pads", [0, 0, 0, 0]), strides=[1, 1], dilations=[1, 1],
            group=1, offset_group=og)))
        for n in nodes:
            if inP(n) and n.op_type != "Constant" and not n.name.endswith(keep_suffix) and n is not mul:
                remove.add(n.name)
        print(f"{P}  k={k} C={w.shape[0]} offset_group={og}")
    # rebuild node list in order, DeformConv where the bias Add was
    repl = {a.name: d for a, d in new_nodes}
    out = []
    for n in nodes:
        if n.name in repl:
            out.append(repl[n.name])
        elif n.name not in remove:
            out.append(n)
    del m.graph.node[:]
    m.graph.node.extend(out)
    # drop constants/initializers nothing uses any more
    used = {i for n in m.graph.node for i in n.input} | {o.name for o in m.graph.output}
    live = [n for n in m.graph.node if n.op_type != "Constant" or n.output[0] in used]
    del m.graph.node[:]
    m.graph.node.extend(live)
    used = {i for n in m.graph.node for i in n.input}
    inits = [i for i in m.graph.initializer if i.name in used]
    del m.graph.initializer[:]
    m.graph.initializer.extend(inits)
    return len(prefixes)


if __name__ == "__main__":
    m = onnx.load(str(SRC))
    m = version_converter.convert_version(m, 19)
    n = patch(m)
    del m.graph.value_info[:]
    onnx.checker.check_model(m)
    onnx.save(m, str(DST))
    print(f"replaced {n} deformable convs -> {DST.name} ({DST.stat().st_size / 2**20:.0f} MB)")
    sys.exit(0)
