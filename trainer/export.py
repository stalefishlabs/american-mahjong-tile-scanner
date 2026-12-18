# The namer for the scanner: the same weights, giving both its probabilities (p) and each tile's fingerprint (e, 1024 numbers,
# centered and scaled to length 1), which the scanner uses to remember a set.   export.py <run>
# Reads <out>/<run>.pt from namer.py, writes <out>/<run>_scan.onnx. Live: export.py n3_strict
# Importing namer opens the invented-set files on disk (it doesn't read them into memory), so <data>/namer must be in place.
import sys,os,torch,torch.nn as nn; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import namer as n
class Two(nn.Module):
    def __init__(s,m): super().__init__(); s.m=m; s.register_buffer('a',n.MEAN); s.register_buffer('b',n.STD)
    def forward(s,x):
        f=s.m.avgpool(s.m.features((x-s.a)/s.b)).flatten(1); h=s.m.classifier[:2](f); e=h-h.mean(1,keepdim=True); return torch.softmax(s.m.classifier[3](h),1),e/(e*e).sum(1,keepdim=True).sqrt().clamp(min=1e-6)
m=n.net(); m.load_state_dict(torch.load(f'{n.OUT}/{sys.argv[1]}.pt',map_location='cpu')); w=Two(m.eval()).eval()
torch.onnx.export(w,torch.zeros(1,3,128,96),f'{n.OUT}/{sys.argv[1]}_scan.onnx',input_names=['x'],output_names=['p','e'],dynamic_axes={k:{0:'n'} for k in'xpe'},opset_version=17,dynamo=False)
