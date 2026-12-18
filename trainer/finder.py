# The finder: where the tiles are, whatever is printed on them. Our own small network on torchvision's MobileNetV3-large (BSD):
# one score and one box a cell at 1/8 size. Learns from invented racks and tables (scene below) plus the Hong Kong photos (CC BY 4.0).
#   finder.py <run> [passes]        finder.py sample <out.jpg>   (12 invented scenes with their boxes, to check by eye)
# The live finder: finder.py f2_strict 14   (14 passes, not the default 12: the pass count sets the learning-rate schedule)
#   about 7 minutes a pass on an M2 Max, 98 minutes in all. Saves <out>/<run>.pt after every pass and <out>/<run>-640.onnx at the end.
# Reads the invented sets, real.npz (only its first 86 faces, the two Euro grids) and the 1,600 photos in <data>/hk36s.
# Trains on Apple's GPU ('mps' below). For an NVIDIA card change it to 'cuda', or 'cpu' for none. num_workers=9 was set for a 12-core M2 Max.
import sys, os, math, time, glob, random
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as fn, torchvision
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from tables import table, clutter
from paths import DATA, OUT
D=DATA+'/namer/'; SZ=640; ST=8
class Two:
    a=[np.load(D+f,mmap_mode='r') for f in('invented.npy','invented2.npy','invented3.npy')]
    def __getitem__(s,k): return s.a[k//2500][k%2500]
F=Two()
def ground(r,W,H):
    if r.random()<.6: g=table(r,W,H); return (clutter(g,r) if r.random()<.5 else g).astype(np.float32)
    k=r.random(); g=np.empty((H,W,3),np.float32); g[:]=r.integers(15,245,3) if k<.6 else r.integers(120,235)*np.array([1.,.93,.82])*r.uniform(.8,1.05)
    for s in(6,24,90):
        if r.random()<.6: g+=cv2.resize(r.normal(0,r.uniform(3,20),(s,s,1 if r.random()<.7 else 3)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC).reshape(H,W,-1)
    if r.random()<.35:
        for _ in range(int(r.integers(2,14))):
            c=[float(v) for v in r.integers(0,255,3)]; p=r.integers(0,[W,H],(int(r.integers(3,6)),2)).astype(np.int32)
            if r.random()<.5: cv2.fillConvexPoly(g,cv2.convexHull(p),c)
            else: cv2.line(g,tuple(map(int,p[0])),tuple(map(int,p[1])),c,int(r.integers(1,14)))
    if r.random()<.3:   # things that look a little like tiles and are not: plain cards, windows, bricks
        for _ in range(int(r.integers(1,10))): x,y,a,b=int(r.integers(0,W)),int(r.integers(0,H)),int(r.integers(15,120)),int(r.integers(15,160)); cv2.rectangle(g,(x,y),(x+a,y+b),[float(v) for v in r.integers(60,255,3)],-1 if r.random()<.5 else 3)
    return g
def scene(r,real=None):
    W=H=SZ; L=1000; tw=100; th=int(tw*r.uniform(1.25,1.42)); z=int(r.integers(0,2400))+2500*int(r.choice(3,p=[.35,.35,.3])); fs=F[z]
    if real is not None and r.random()<.2: fs=real[r.integers(0,len(real))]
    body=np.median(fs[0][3:8].reshape(-1,3),0).astype(np.float32); kind=r.random(); q=[]          # tiles on a flat table, in table units: x,y,angle
    gap=lambda: r.uniform(0,6) if r.random()<.6 else r.uniform(5,110)
    if kind<.62:   # a rack, sometimes with tiles up on its top, sometimes others about
        n=int(r.integers(5,15)); x=0.
        for i in range(n): q.append([x,r.normal(0,1.5),r.normal(0,1)]); x+=tw+gap()
        if r.random()<.4:
            m=int(r.integers(1,7)); x=r.uniform(0,max(1,x-m*tw))
            for i in range(m): q.append([x,-th*r.uniform(.5,1.15),r.normal(0,1)]); x+=tw+r.uniform(0,5)
        if r.random()<.35:
            for i in range(int(r.integers(1,14))): q.append([r.uniform(-200,1500),(-1 if r.random()<.5 else 1)*r.uniform(1.6,6)*th,r.uniform(-180,180)])
        rack=True
    elif kind<.85:   # laid flat in rows
        for j in range(int(r.integers(1,7))):
            g=gap()*.5; x=r.uniform(0,60)
            for i in range(int(r.integers(3,14))): q.append([x,j*(th+g)+r.normal(0,3),r.normal(0,2.5)]); x+=tw+g
        rack=False
    else:
        for i in range(int(r.integers(3,40))): q.append([r.uniform(0,1200),r.uniform(0,900),r.uniform(-180,180)])
        rack=False
    cs=[]; keep=[]
    for x,y,a in q:
        t=math.radians(a); R=np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]]); c=np.array([[0,0],[tw,0],[tw,th],[0,th]],float)-[tw/2,th/2]; c=c@R.T+[x,y]
        if all(np.hypot(*(c.mean(0)-o.mean(0)))>(tw*.92 if abs(a)<15 else th*1.05) for o in cs): cs.append(c)
    P=np.stack(cs); P-=P.reshape(-1,2).mean(0)
    tilt=math.radians(r.uniform(0,38) if rack else r.uniform(0,66) if r.random()<.6 else r.uniform(0,20)); rot=math.radians(r.normal(0,8) if r.random()<.8 else r.uniform(-60,60)); f=r.uniform(1.2,2.6)*1500
    Rz=np.array([[math.cos(rot),-math.sin(rot),0],[math.sin(rot),math.cos(rot),0],[0,0,1]]); ya=math.radians(r.normal(0,10)); Ry=np.array([[math.cos(ya),0,math.sin(ya)],[0,1,0],[-math.sin(ya),0,math.cos(ya)]]); Rx=np.array([[1,0,0],[0,math.cos(tilt),-math.sin(tilt)],[0,math.sin(tilt),math.cos(tilt)]]); R=Rx@Ry@Rz
    def proj(p,zz): v=np.concatenate([p,np.full(p.shape[:-1]+(1,),zz)],-1)@R.T; return v[...,:2]*(f/(f+v[...,2:]))
    top=proj(P,0); dep=tw*r.uniform(.35,.75); bot=proj(P,dep)
    lo,hi=top.reshape(-1,2).min(0),top.reshape(-1,2).max(0); sp=hi-lo; fill=r.uniform(.8,1.0) if r.random()<.55 else r.uniform(.45,.95); k=min(W*fill/sp[0],H*fill/sp[1]); k=min(k,r.uniform(60,150)/tw*1.0 if len(P)<9 else 9)
    off=np.array([r.uniform(0,max(1,W-sp[0]*k)),r.uniform(0,max(1,H-sp[1]*k))])
    if r.random()<.25: k*=r.uniform(1.05,1.5); off-=r.uniform(0,.2,2)*W
    top=(top-lo)*k+off; bot=(bot-lo)*k+off; im=ground(r,W,H)
    if rack and r.random()<.8:   # the rack itself: a long bar, often see-through color, with ridges
        a,b=P[:,0,0].min()-r.uniform(10,300),P[:,0,0].max()+r.uniform(110,500); c=r.integers(10,255,3).astype(float); al=r.uniform(.45,1)
        for y0,y1,m in((-r.uniform(.2,1.4)*th,th*r.uniform(.2,.7),1),(-.2*th,0,r.uniform(.6,1.3)),(th*.35,th*.62,r.uniform(.6,1.2))):
            v=(proj(np.array([[a,y0],[b,y0],[b,y1],[a,y1]]),dep*.3)-lo)*k+off; lay=im.copy(); cv2.fillConvexPoly(lay,v.astype(np.int32),[float(min(255,x*m)) for x in c]); im=im*(1-al)+lay*al
    if r.random()<.6:   # shadows
        sh=np.zeros((H,W),np.float32); s=r.uniform(-.5,.5,2)*tw*k
        for b in bot: cv2.fillConvexPoly(sh,(b+s).astype(np.int32),1.)
        im*=(1-r.uniform(.2,.65)*cv2.GaussianBlur(sh,(0,0),r.uniform(1,9)))[:,:,None]
    B=[]; order=np.argsort(top.mean(1)[:,1]); vis=[]
    for i in order:
        t,b=top[i].astype(np.float32),bot[i].astype(np.float32); cv2.fillConvexPoly(im,cv2.convexHull(np.vstack([t,b])).astype(np.int32),[float(v) for v in body*r.uniform(.55,.98)])
        fc=fs[int(r.integers(0,36))]; rep=1; xs=t[:,0].min(),t[:,0].max(); ys=t[:,1].min(),t[:,1].max(); w,h=xs[1]-xs[0],ys[1]-ys[0]
        if xs[1]<0 or ys[1]<0 or xs[0]>W or ys[0]>H or w<4: continue
        s=min(1,max(w/112,.12)*1.4); fc=cv2.resize(fc,None,fx=s,fy=s,interpolation=cv2.INTER_AREA) if s<1 else fc; fh,fw=fc.shape[:2]
        x0,y0=int(max(0,xs[0]-2)),int(max(0,ys[0]-2)); x1,y1=int(min(W,xs[1]+3)),int(min(H,ys[1]+3))
        if x1-x0<3 or y1-y0<3: continue
        M=cv2.getPerspectiveTransform(np.array([[0,0],[fw,0],[fw,fh],[0,fh]],np.float32),t-np.array([x0,y0],np.float32)); wp=cv2.warpPerspective(fc,M,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); mk=cv2.warpPerspective(np.full((fh,fw),255,np.uint8),M,(x1-x0,y1-y0))[:,:,None]/255.
        im[y0:y1,x0:x1]=im[y0:y1,x0:x1]*(1-mk)+wp*mk; cx0,cy0,cx1,cy1=max(0,xs[0]),max(0,ys[0]),min(W,xs[1]),min(H,ys[1])
        if (cx1-cx0)*(cy1-cy0)>.55*w*h: B.append((cx0,cy0,cx1,cy1))
    im=photo(im,r); return im,np.array(B,np.float32).reshape(-1,4)
def bare(r): return photo(clutter(table(r,SZ,SZ),r),r),np.zeros((0,4),np.float32)   # nothing to find
def photo(im,r):
    H,W=im.shape[:2]; im=im*r.uniform(.35,1.2)*(1+r.normal(0,.07,3))
    if r.random()<.5: yy,xx=np.mgrid[0:H,0:W].astype(np.float32); a=r.uniform(0,6.3); g=(np.cos(a)*xx/W+np.sin(a)*yy/H); im*=(1+r.uniform(-.7,.7)*(g-g.mean()))[:,:,None]
    if r.random()<.35:
        gl=np.zeros((H//8,W//8),np.float32)
        for _ in range(int(r.integers(1,4))): cv2.ellipse(gl,(int(r.integers(0,W//8)),int(r.integers(0,H//8))),(int(r.integers(2,20)),int(r.integers(2,12))),float(r.uniform(0,180)),0,360,1,-1)
        im+=cv2.resize(cv2.GaussianBlur(gl,(0,0),2.5),(W,H))[:,:,None]*r.uniform(30,150)
    if r.random()<.5: im=cv2.GaussianBlur(im,(0,0),r.uniform(.4,1.5))
    im=np.clip(im+r.normal(0,r.uniform(0,8),im.shape),0,255).astype(np.uint8); return cv2.imdecode(cv2.imencode('.jpg',im,[1,int(r.integers(45,95))])[1],1)
HK=sorted(glob.glob(DATA+'/hk36s/images/train/*'))
def hk(r,i):
    p=HK[i]; im=cv2.imread(p)[:,:,::-1]; h,w=im.shape[:2]; L=np.loadtxt(DATA+'/hk36s/labels/train/'+os.path.splitext(os.path.basename(p))[0]+'.txt',ndmin=2).reshape(-1,5); b=np.stack([(L[:,1]-L[:,3]/2)*w,(L[:,2]-L[:,4]/2)*h,(L[:,1]+L[:,3]/2)*w,(L[:,2]+L[:,4]/2)*h],1)
    k=SZ/max(h,w)*r.uniform(.7,1.5); ox,oy=r.uniform(min(0,SZ-w*k),max(0,SZ-w*k)),r.uniform(min(0,SZ-h*k),max(0,SZ-h*k)); out=cv2.warpAffine(im,np.array([[k,0,ox],[0,k,oy]],np.float32),(SZ,SZ),flags=cv2.INTER_AREA,borderValue=(114,)*3)
    b=b*k+[ox,oy,ox,oy]; c=np.clip(b,0,SZ); v=((c[:,2]-c[:,0])*(c[:,3]-c[:,1]))>.55*(b[:,2]-b[:,0])*(b[:,3]-b[:,1]); out=np.clip(out*r.uniform(.5,1.2),0,255).astype(np.uint8); return out,c[v].astype(np.float32)
def target(B):
    n=SZ//ST; hm=np.zeros((n,n),np.float32); bx=np.zeros((4,n,n),np.float32); wt=np.zeros((n,n),np.float32)
    for b in B[:200]:
        cx,cy=(b[0]+b[2])/2/ST,(b[1]+b[3])/2/ST; w,h=(b[2]-b[0])/ST,(b[3]-b[1])/ST; sx,sy=max(.6,w*.16),max(.6,h*.16); x0,x1,y0,y1=int(max(0,cx-3*sx)),int(min(n,cx+3*sx+1)),int(max(0,cy-3*sy)),int(min(n,cy+3*sy+1))
        if x1<=x0 or y1<=y0: continue
        yy,xx=np.mgrid[y0:y1,x0:x1]; g=np.exp(-((xx+.5-cx)**2/(2*sx*sx)+(yy+.5-cy)**2/(2*sy*sy))); ix,iy=min(n-1,int(cx)),min(n-1,int(cy)); old=hm[y0:y1,x0:x1]; better=g>old; hm[y0:y1,x0:x1]=np.maximum(old,g); hm[iy,ix]=1
        near=better&(g>.45); near[min(y1-y0-1,max(0,iy-y0)),min(x1-x0-1,max(0,ix-x0))]=True; Y,X=yy[near],xx[near]
        bx[0,Y,X]=X+.5-b[0]/ST; bx[1,Y,X]=Y+.5-b[1]/ST; bx[2,Y,X]=b[2]/ST-X-.5; bx[3,Y,X]=b[3]/ST-Y-.5; wt[Y,X]=1
    return hm,bx,wt
class Set(torch.utils.data.Dataset):
    def __init__(s,n):
        s.n=n; s.ep=0; R=np.load(D+'real.npz')['x'][:86].reshape(2,43,152,112,3)   # the two Euro grids, used as two whole sets
        s.real=[np.stack([x[i%43] for i in range(36)]) for x in R]
    def __len__(s): return s.n
    def __getitem__(s,i):
        r=np.random.default_rng((s.ep*s.n+i)*13+5); im,B=hk(r,int(r.integers(0,len(HK)))) if r.random()<.22 else (bare(r) if r.random()<.07 else scene(r,s.real)); return (torch.from_numpy(im.transpose(2,0,1).copy()),)+tuple(map(torch.from_numpy,target(B)))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); f=torchvision.models.mobilenet_v3_large(weights='IMAGENET1K_V2').features; s.a,s.b,s.c=f[:7],f[7:13],f[13:16]; C=96
        cb=lambda i,o,k=1,g=1: nn.Sequential(nn.Conv2d(i,o,k,padding=k//2,groups=g,bias=False),nn.BatchNorm2d(o),nn.Hardswish()); dw=lambda: nn.Sequential(cb(C,C,5,C),cb(C,C))
        s.l=nn.ModuleList([cb(40,C),cb(112,C),cb(160,C)]); s.s=nn.ModuleList([dw(),dw(),dw()]); s.h=nn.Sequential(dw(),dw()); s.hm=nn.Conv2d(C,1,1); s.bx=nn.Conv2d(C,4,1); nn.init.constant_(s.hm.bias,-4.)
        s.register_buffer('m',torch.tensor([123.7,116.3,103.5]).view(1,3,1,1)); s.register_buffer('d',torch.tensor([58.4,57.1,57.4]).view(1,3,1,1))
    def forward(s,x):
        a=s.a((x-s.m)/s.d); b=s.b(a); c=s.c(b); p=s.s[2](s.l[2](c)); p=s.s[1](s.l[1](b)+fn.interpolate(p,scale_factor=2.,mode='nearest')); p=s.h(s.s[0](s.l[0](a)+fn.interpolate(p,scale_factor=2.,mode='nearest'))); return s.hm(p),fn.softplus(s.bx(p))*4
def loss(o,hm,bx,wt):
    p=o[0][:,0].float(); b=o[1].float(); q=torch.sigmoid(p).clamp(1e-5,1-1e-5); pos=(hm==1).float(); n=pos.sum().clamp(min=1)
    L=-(pos*(1-q)**2*torch.log(q)+(1-pos)*(1-hm)**4*q**2*torch.log(1-q)).sum()/n
    iw=torch.minimum(b[:,0],bx[:,0])+torch.minimum(b[:,2],bx[:,2]); ih=torch.minimum(b[:,1],bx[:,1])+torch.minimum(b[:,3],bx[:,3]); I=iw*ih; U=(b[:,0]+b[:,2])*(b[:,1]+b[:,3])+(bx[:,0]+bx[:,2])*(bx[:,1]+bx[:,3])-I
    ew=torch.maximum(b[:,0],bx[:,0])+torch.maximum(b[:,2],bx[:,2]); eh=torch.maximum(b[:,1],bx[:,1])+torch.maximum(b[:,3],bx[:,3]); G=I/(U+1e-6)-(ew*eh-U)/(ew*eh+1e-6); return L+2*((1-G)*wt).sum()/wt.sum().clamp(min=1)
class Out(nn.Module):   # 0-255 RGB in; [1,5,N] out: cx,cy,w,h,score in input pixels, peaks only
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x):
        h,b=s.m(x); h=torch.sigmoid(h); h=h*(h>=fn.max_pool2d(h,3,1,1)).float(); H,W=h.shape[2:]; yy=(torch.arange(H).float()+.5).view(1,1,H,1).expand(1,1,H,W); xx=(torch.arange(W).float()+.5).view(1,1,1,W).expand(1,1,H,W); l,t,r,d=b[:,:1],b[:,1:2],b[:,2:3],b[:,3:4]
        return (torch.cat([(xx+(r-l)/2)*ST,(yy+(d-t)/2)*ST,(l+r)*ST,(t+d)*ST,h],1)).flatten(2)
if __name__=='__main__':
    if sys.argv[1]=='sample':
        ds=Set(10); t=time.time(); O=[]
        for i in range(12): r=np.random.default_rng(i+40); im,B=scene(r,ds.real); im=im.copy(); [cv2.rectangle(im,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(255,140,0),1) for b in B]; O.append(im)
        print('ms',(time.time()-t)/12*1000); cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+4]) for i in(0,4,8)])[:,:,::-1]); sys.exit()
    run=sys.argv[1]; E=int(sys.argv[2]) if len(sys.argv)>2 else 12; N=12000; B=16; dev='mps'; torch.manual_seed(1); os.makedirs(OUT,exist_ok=True); ds=Set(N); m=Net().to(dev); o=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(o,1.5e-3,total_steps=E*(N//B),pct_start=.12)
    for e in range(E):
        ds.ep=e; t=time.time(); m.train(); tl=0; dl=torch.utils.data.DataLoader(ds,B,shuffle=True,num_workers=9,drop_last=True)
        for x,h,b,w in dl: l=loss(m(x.to(dev).float()),h.to(dev),b.to(dev),w.to(dev)); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),10.); o.step(); sch.step(); tl+=l.detach()
        print(f'{run} pass {e+1}/{E} loss {float(tl)/len(dl):.3f} {time.time()-t:.0f}s',flush=True); torch.save(m.state_dict(),f'{OUT}/{run}.pt')
    torch.onnx.export(Out(m.cpu().eval()),torch.zeros(1,3,SZ,SZ),f'{OUT}/{run}-640.onnx',input_names=['x'],output_names=['o'],opset_version=17,dynamo=False); print('saved',os.path.getsize(f'{OUT}/{run}-640.onnx'))
