# The namer: one tile's picture in, one of 36 codes (or "not a tile", class 36) out.   namer.py <run> [passes]
# torchvision's MobileNetV3-small (BSD) with its stock ImageNet start. Every training picture is bent, lit and blurred afresh.
# Learns from the three invented-set files (facegen*.py), real.npz and hk_x/hk_y.npy (realcrops.py), all in <data>/namer.
# The live namer: namer.py n3_strict 14   (14 passes, not the default 16: the pass count sets the learning-rate schedule)
#   about 2.5 minutes a pass on an M2 Max, 37 minutes in all. Writes <out>/<run>.pt and <out>/<run>.onnx (probabilities only);
#   export.py then makes the scanner's copy with the fingerprint output too.
# Trains on Apple's GPU ('mps' below). For an NVIDIA card change it to 'cuda', or 'cpu' for none. num_workers=9 was set for a 12-core M2 Max.
import sys, os, math, time, json, random
import numpy as np, cv2, torch, torch.nn as nn, torchvision
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from tables import table, clutter
from paths import DATA, OUT
D=DATA+'/namer/'; IW,IH=96,128
class Two:   # sets 0-2499 the traditional maker's, 2500-4999 the modern one's, 5000-7499 those where the number or word is the clue
    a=[np.load(D+f,mmap_mode='r') for f in('invented.npy','invented2.npy','invented3.npy')]
    def __getitem__(s,k): return s.a[k[0]//2500][k[0]%2500,k[1]]
F=Two()
pick=lambda r: int(r.integers(0,2400))+2500*int(r.choice(3,p=[.25,.33,.42]))
HX=np.load(D+'hk_x.npy',mmap_mode='r')   # read from disk by every helper, never copied to them
def load(n): z=np.load(D+n+'.npz'); return z['x'],z['y']
def aug(face,r,body,nbrs,hk):
    # a tile as a finder would cut it out of a photo: seen at an angle, its side showing, neighbours at the edges
    h,w=face.shape[:2]; P=70; cv=np.empty((h+2*P,w+2*P,3),np.float32); cv[:]=r.integers(0,256,3) if r.random()<.8 else body
    if r.random()<.35: cv+=cv2.resize(r.normal(0,30,(12,12,3)).astype(np.float32),(w+2*P,h+2*P),interpolation=cv2.INTER_CUBIC)
    if hk: P0=12   # real photo cut-outs already carry their surroundings
    if not hk:
        g=int(r.integers(0,14))
        for side,nb in zip((-1,1),nbrs):
            if r.random()<.55:
                x=P+side*(w+g); a,b=max(0,x),min(w+2*P,x+w); cv[P:P+h,a:b]=nb[:,a-x:b-x]
        if r.random()<.75:   # the tile's thickness, above or below or beside
            dx,dy=int(r.integers(-16,17)),int(r.integers(-30,31)); sh=r.uniform(.55,1.02); m=np.array([[P,P],[P+w,P],[P+w,P+h],[P,P+h]],np.int32)
            hull=cv2.convexHull(np.vstack([m,m+[dx,dy]])); cv2.fillConvexPoly(cv,hull,[float(v*sh) for v in body])
        mask=np.zeros((h,w),np.uint8); rad=int(r.integers(2,16)); cv2.rectangle(mask,(rad,0),(w-rad-1,h-1),255,-1); cv2.rectangle(mask,(0,rad),(w-1,h-rad-1),255,-1)
        for X in(rad,w-rad-1):
            for Y in(rad,h-rad-1): cv2.circle(mask,(X,Y),rad,255,-1)
        ins=r.uniform(.8,1.0) if r.random()<.5 else 1.; f=face.astype(np.float32)
        if ins<1: q=np.empty_like(f); q[:]=body; a,b=int(w*ins),int(h*ins); ox,oy=int(r.integers(0,w-a+1)),int(r.integers(0,h-b+1)); q[oy:oy+b,ox:ox+a]=cv2.resize(f,(a,b),interpolation=cv2.INTER_AREA); f=q
        s=cv[P:P+h,P:P+w]; k=mask[:,:,None]/255.; s[:]=s*(1-k)+f*k
        src=np.array([[P,P],[P+w,P],[P+w,P+h],[P,P+h]],np.float32)
    else:
        cv[P:P+h,P:P+w]=face; e=.10; src=np.array([[P+w*e,P+h*e],[P+w*(1-e),P+h*e],[P+w*(1-e),P+h*(1-e)],[P+w*e,P+h*(1-e)]],np.float32)
    # view: turn, lean, squash
    t=math.radians(r.normal(0,7) if r.random()<.85 else r.uniform(-35,35)); sx,sy=1,r.uniform(.5,1.1) if r.random()<.6 else 1; sk=r.normal(0,.12); A=np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])@np.array([[sx,sk],[0,sy]])
    c=src.mean(0); dst=((src-c)@A.T).astype(np.float32); dst+=r.normal(0,3.5,(4,2)).astype(np.float32); lo,hi=dst.min(0),dst.max(0); sz=hi-lo; j=r.uniform(-.08,.10,4); lo2=lo-sz*j[:2]; hi2=hi+sz*j[2:]
    out=((dst-lo2)/(hi2-lo2)*[IW,IH]).astype(np.float32); x=cv2.warpPerspective(cv,cv2.getPerspectiveTransform(src,out),(IW,IH),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)
    if r.random()<.75:   # few pixels: a rack is a strip of the photo
        k=r.uniform(.2,.9); x=cv2.resize(cv2.resize(x,(max(16,int(IW*k)),max(20,int(IH*k))),interpolation=cv2.INTER_AREA),(IW,IH),interpolation=cv2.INTER_LINEAR)
    if r.random()<.4: x=cv2.GaussianBlur(x,(0,0),r.uniform(.4,1.8))
    if r.random()<.12: n=int(r.integers(3,8)); ker=np.zeros((n,n),np.float32); ker[n//2]=1/n; x=cv2.filter2D(x,-1,ker if r.random()<.5 else ker.T)
    x*=r.uniform(.35,1.25); x*=1+r.normal(0,.08,3); x=(x-128)*r.uniform(.6,1.25)+128
    if r.random()<.35: yy,xx=np.mgrid[0:IH,0:IW]; a=r.uniform(0,6.3); g=(np.cos(a)*xx/IW+np.sin(a)*yy/IH); x*=(1+r.uniform(-.5,.5)*(g-g.mean()))[:,:,None]
    if r.random()<.2: gl=np.zeros((IH,IW),np.float32); cv2.ellipse(gl,(int(r.integers(0,IW)),int(r.integers(0,IH))),(int(r.integers(6,40)),int(r.integers(4,25))),float(r.uniform(0,180)),0,360,1,-1); x+=cv2.GaussianBlur(gl,(0,0),6)[:,:,None]*r.uniform(40,160)
    x+=r.normal(0,r.uniform(0,9),x.shape); x=np.clip(x,0,255).astype(np.uint8)
    if r.random()<.5: x=cv2.imdecode(cv2.imencode('.jpg',x,[1,int(r.integers(35,95))])[1],1)
    return x
class Set(torch.utils.data.Dataset):
    def __init__(s,n):
        s.n=n; s.rx,s.ry=load('real'); s.hy=np.load(D+'hk_y.npy'); s.ep=0
        s.by=[np.where(s.ry==c)[0] for c in range(36)]; s.hb=[np.where(s.hy==c)[0] for c in range(36)]
    def __len__(s): return s.n
    def __getitem__(s,i):
        r=np.random.default_rng((s.ep*s.n+i)*7+11); u=r.random(); c=int(r.integers(0,36)) if r.random()<.72 else [9,9,34,34,35,35,31,32,33][int(r.integers(0,9))];   # the picture tiles vary most, so they come up more
        fl=False
        if u<.10:   # not a tile: bare table, a rack with nothing on it, a blank side, the join between two tiles, or two tiles' halves run together
            k=r.random(); a=F[pick(r),int(r.integers(0,36))]
            if k<.55:
                q=r.uniform(.5,2.2); W,H=int(112*q*3),int(152*q*3); g=table(r,W,H); g=clutter(g,r,q) if r.random()<.75 else g; x,y=int(r.integers(0,W-int(112*q)+1)),int(r.integers(0,H-int(152*q)+1)); f=cv2.resize(g[y:y+int(152*q),x:x+int(112*q)].astype(np.float32),(112,152),interpolation=cv2.INTER_AREA).astype(np.uint8)
            elif k<.65: f=np.empty((152,112,3),np.float32); f[:]=r.integers(150,255); yy=np.mgrid[0:152,0:112][0]; f*=np.where(yy<r.integers(20,130),1,r.uniform(.5,.9))[:,:,None]; f=f.astype(np.uint8)
            elif k<.85: b=F[pick(r),int(r.integers(0,36))]; q=int(r.integers(45,68)); f=np.concatenate([a[:,q:],b[:,:q]],1)
            else: g=r.permutation(3)[:2]; z=pick(r); a,b=F[z,int(g[0]*9+r.integers(1,9))],F[z if r.random()<.6 else pick(r),int(g[1]*9+r.integers(1,9))]; q=int(r.integers(66,86)); f=np.concatenate([a[:q],b[q:]],0)   # always two different suits: two craks' halves make a real crak
            return torch.from_numpy(aug(f,r,np.array([235.,235,230]),(a,a),True).transpose(2,0,1).copy()),36
        if u<.72 or(u>=.86 and len(s.hb[c])==0): z=pick(r); f=F[z,c]; nb=(F[z,int(r.integers(0,36))],F[z,int(r.integers(0,36))])
        elif u<.86: f=s.rx[r.choice(s.by[c])]; nb=(s.rx[int(r.integers(0,len(s.rx)))],)*2
        else: f=HX[r.choice(s.hb[c])]; nb=(f,f); fl=True
        body=np.median(f[3:8].reshape(-1,3),0).astype(np.float32); return torch.from_numpy(aug(f,r,body,nb,fl).transpose(2,0,1).copy()),c
def net(): 
    m=torchvision.models.mobilenet_v3_small(weights='IMAGENET1K_V1'); m.classifier[3]=nn.Linear(1024,37); return m
MEAN=torch.tensor([123.7,116.3,103.5]).view(1,3,1,1); STD=torch.tensor([58.4,57.1,57.4]).view(1,3,1,1)
class Whole(nn.Module):   # takes 0-255 RGB, gives probabilities: nothing for the page to get wrong
    def __init__(s,m): super().__init__(); s.m=m; s.register_buffer('a',MEAN); s.register_buffer('b',STD)
    def forward(s,x): return torch.softmax(s.m((x-s.a)/s.b),1)
if __name__=='__main__':
    run=sys.argv[1]; E=int(sys.argv[2]) if len(sys.argv)>2 else 16; N=120000; B=256; dev='mps'; torch.manual_seed(1); os.makedirs(OUT,exist_ok=True)
    ds=Set(N); m=net().to(dev); o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=.02); T=E*(N//B); sch=torch.optim.lr_scheduler.OneCycleLR(o,2.5e-3,total_steps=T,pct_start=.15); L=nn.CrossEntropyLoss(label_smoothing=.05); a,b=MEAN.to(dev),STD.to(dev)
    # a check that is not the test: invented sets never trained on
    r=np.random.default_rng(5); v=lambda i: (2500*(i%3)+2400+(i//3)%100,(i//3)%36); VX=torch.from_numpy(np.stack([aug(F[v(i)],r,np.median(F[v(i)][3:8].reshape(-1,3),0).astype(np.float32),(F[v(i)[0],3],F[v(i)[0],20]),False) for i in range(7200)]).transpose(0,3,1,2)); VY=torch.tensor([v(i)[1] for i in range(7200)])
    for e in range(E):
        ds.ep=e; t=time.time(); m.train(); tl=0; dl=torch.utils.data.DataLoader(ds,B,shuffle=True,num_workers=9,drop_last=True)
        for x,y in dl: l=L(m((x.to(dev).float()-a)/b),y.to(dev)); o.zero_grad(); l.backward(); o.step(); sch.step(); tl+=l.detach()
        m.eval()
        with torch.no_grad(): p=torch.cat([m((VX[i:i+400].to(dev).float()-a)/b).argmax(1).cpu() for i in range(0,7200,400)]); ok=(p==VY).float()
        print(f'{run} pass {e+1}/{E} loss {float(tl)/len(dl):.3f} unseen invented: traditional {100*ok[0::3].mean():.1f}% modern {100*ok[1::3].mean():.1f}% number-only {100*ok[2::3].mean():.1f}% {time.time()-t:.0f}s',flush=True)
    torch.save(m.state_dict(),f'{OUT}/{run}.pt'); w=Whole(m.cpu()).eval(); torch.onnx.export(w,torch.zeros(1,3,IH,IW),f'{OUT}/{run}.onnx',input_names=['x'],output_names=['p'],dynamic_axes={'x':{0:'n'},'p':{0:'n'}},opset_version=17,dynamo=False); print('saved',os.path.getsize(f'{OUT}/{run}.onnx'))
