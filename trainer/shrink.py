# Half-size weights: every big number list is stored at 16 bits and widened back when the model loads, so the math itself is unchanged.
#   shrink.py <in.onnx> <out.onnx>
# Live: shrink.py f2_strict-640.onnx f2_half-640.onnx   and   shrink.py n3_strict_scan.onnx n3_scan_half.onnx   (then q8.py on each)
import sys, os, numpy as np, onnx
from onnx import numpy_helper as nh, helper as H, TensorProto as T
m=onnx.load(sys.argv[1]); g=m.graph; new=[]; keep=[]
for t in g.initializer:
    a=nh.to_array(t)
    if a.dtype==np.float32 and a.size>64 and np.abs(a).max()<6e4 and np.abs(a.astype(np.float16).astype(np.float32)-a).sum()<1e-3*np.abs(a).sum():
        keep.append(nh.from_array(a.astype(np.float16),t.name+'_h')); new.append(H.make_node('Cast',[t.name+'_h'],[t.name],to=T.FLOAT,name='widen_'+t.name))
    else: keep.append(t)
nodes=list(g.node); del g.initializer[:]; g.initializer.extend(keep); del g.node[:]; g.node.extend(new+nodes); onnx.checker.check_model(m); onnx.save(m,sys.argv[2]); print(os.path.basename(sys.argv[2]),os.path.getsize(sys.argv[1]),'->',os.path.getsize(sys.argv[2]))
