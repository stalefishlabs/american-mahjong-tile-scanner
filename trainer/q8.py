# Weight-only 8-bit: each half-precision weight that feeds a Cast becomes int8 + one scale per output channel,
# and the Cast becomes DequantizeLinear. Math still runs in float, so only the stored weights are rounded.
# Works only on shrink.py's output, since it looks for those Casts.   q8.py <in.onnx> <out.onnx> [bits, default 8]
# Live: q8.py f2_half-640.onnx finder.onnx   and   q8.py n3_scan_half.onnx namer.onnx
import onnx, numpy as np, sys
from onnx import numpy_helper as nh, helper as h
src, dst, bits = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8
m = onnx.load(src); g = m.graph
init = {t.name: t for t in g.initializer}
done = 0; kept = 0
for node in list(g.node):
    if node.op_type != 'Cast' or node.input[0] not in init: continue
    t = init[node.input[0]]; w = nh.to_array(t).astype(np.float32)
    if w.ndim < 2 or w.size < 256: kept += 1; continue
    qmax = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1)
    sc = np.abs(flat).max(1) / qmax; sc[sc == 0] = 1e-8
    q = np.clip(np.round(flat / sc[:, None]), -qmax, qmax).astype(np.int8).reshape(w.shape)
    g.initializer.remove(t)
    g.initializer.extend([nh.from_array(q, t.name), nh.from_array(sc.astype(np.float32), t.name + '_s'),
                          nh.from_array(np.zeros(w.shape[0], np.int8), t.name + '_z')])
    i = list(g.node).index(node)
    g.node.remove(node)
    g.node.insert(i, h.make_node('DequantizeLinear', [t.name, t.name + '_s', t.name + '_z'], list(node.output), axis=0, name=node.name + '_dq'))
    done += 1
onnx.checker.check_model(m); onnx.save(m, dst)
print(dst, 'quantized', done, 'kept', kept)
