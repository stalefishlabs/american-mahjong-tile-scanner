# Bare tables and see-through racks, all invented: stone with veins and fossils, wood grain, cloth, granite, shadows, glare.
# For teaching what is not a tile. Imported by namer.py and finder.py, which draw new ones every step.
#   tables.py <out.jpg>     24 of them in one picture, to check by eye
import sys, math, numpy as np, cv2
def noise(r,W,H,n,a,c=1): return cv2.resize(r.normal(0,a,(max(2,int(n)),max(2,int(n*W/H)),c)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC).reshape(H,W,-1)
def table(r,W,H):
    k=r.choice(['stone','stone','granite','wood','cloth','plain']); base=np.array(r.choice([(214,196,168),(190,170,140),(120,100,80),(90,60,40),(60,62,66),(235,232,226),(40,90,62),(150,60,50),(70,90,130),(200,190,180)]),float)*r.uniform(.6,1.1); g=np.empty((H,W,3),np.float32); g[:]=base
    if k in('stone','granite'):
        z=noise(r,W,H,r.integers(8,26),1)+noise(r,W,H,r.integers(26,70),.6); t=r.uniform(-.4,.8); lay=1/(1+np.exp(-(z-t)*r.uniform(3,14))); g+=lay*(np.array(r.normal(0,1,3))*8+r.choice([-1,1])*r.uniform(10,48))
        if k=='granite':
            for _ in range(int(r.integers(2,5))): z=noise(r,W,H,r.integers(60,190),1); g+=(z>r.uniform(.7,1.6))*(r.choice([-1,1],p=[.65,.35])*r.uniform(25,90)+r.normal(0,10,3))
        for _ in range(int(r.integers(0,14))):   # veins
            p=r.uniform(0,[W,H]); a=r.uniform(0,6.3); pts=[p.copy()]
            for _ in range(int(r.integers(5,40))): a+=r.normal(0,.35); p=p+[math.cos(a)*9,math.sin(a)*9]; pts.append(p.copy())
            cv2.polylines(g,[np.array(pts,np.int32)],False,[float(max(0,v*r.uniform(.35,.85))) for v in base],int(r.integers(1,4)),cv2.LINE_AA)
        for _ in range(int(r.integers(0,40))): cv2.circle(g,(int(r.integers(0,W)),int(r.integers(0,H))),int(r.integers(1,5)),[float(v*r.uniform(.2,.7)) for v in base],-1,cv2.LINE_AA)
        for _ in range(int(r.integers(0,9))):   # fossils: small ribbed ovals
            x,y,q,a=int(r.integers(0,W)),int(r.integers(0,H)),r.uniform(8,38),r.uniform(0,180); c=[float(v*r.uniform(.5,.9)) for v in base]; cv2.ellipse(g,(x,y),(int(q),int(q*r.uniform(.4,.8))),a,0,int(r.integers(180,361)),c,int(r.integers(1,3)),cv2.LINE_AA)
            for i in range(int(r.integers(0,9))): b=math.radians(a)+i*.4; cv2.line(g,(x,y),(int(x+q*.8*math.cos(b)),int(y+q*.5*math.sin(b))),c,1,cv2.LINE_AA)
    elif k=='wood':
        yy,xx=np.mgrid[0:H,0:W].astype(np.float32); t=r.uniform(-.3,.3) if r.random()<.7 else r.uniform(0,3.1); v=xx*math.sin(t)+yy*math.cos(t)+noise(r,W,H,r.integers(3,8),r.uniform(5,30))[:,:,0]; f=r.uniform(.03,.25); g+=(np.sin(v*f)*r.uniform(4,18)+np.sin(v*f*3.7+1)*r.uniform(2,10))[:,:,None]
        for _ in range(int(r.integers(0,4))): x,y=int(r.integers(0,W)),int(r.integers(0,H)); [cv2.ellipse(g,(x,y),(int(q*1.5),int(q)),0,0,360,[float(v*r.uniform(.5,.9)) for v in base],2,cv2.LINE_AA) for q in range(4,int(r.integers(8,36)),6)]
    elif k=='cloth':
        yy,xx=np.mgrid[0:H,0:W].astype(np.float32); f=r.uniform(.5,2.2); g+=((np.sin(xx*f)+np.sin(yy*f))*r.uniform(2,9))[:,:,None]+noise(r,W,H,r.integers(4,12),r.uniform(5,25))
        if r.random()<.4: [cv2.circle(g,(int(r.integers(0,W)),int(r.integers(0,H))),int(r.integers(4,30)),[float(v) for v in r.integers(30,240,3)],-1 if r.random()<.6 else 2,cv2.LINE_AA) for _ in range(int(r.integers(5,40)))]
    g+=noise(r,W,H,r.integers(2,6),r.uniform(0,16)); g+=r.normal(0,r.uniform(0,5),(H,W,1)); return np.clip(g,0,255)
def clutter(g,r,k=1.):
    """rack ends, ridges, clips, soft shadows and glare on the bare table: things a finder might take for a tile"""
    H,W=g.shape[:2]
    if r.random()<.6:
        y,hh=r.uniform(0,H*.8),r.uniform(.08,.3)*H; a=r.uniform(-.25,.25); c=r.integers(20,255,3).astype(float); P=lambda x,q:(int(x),int(q+a*x)); lay=g.copy(); x0,x1=(0,W) if r.random()<.5 else (r.uniform(0,W*.4),r.uniform(W*.6,W)); cv2.fillConvexPoly(lay,np.array([P(x0,y),P(x1,y),P(x1,y+hh),P(x0,y+hh)]),list(c))
        for f in r.uniform(0,1,int(r.integers(1,5))): cv2.line(lay,P(x0,y+hh*f),P(x1,y+hh*f),[float(min(255,v*r.uniform(.5,1.7))) for v in c],int(r.integers(1,5)),cv2.LINE_AA)
        for _ in range(int(r.integers(0,7))): x=r.uniform(x0,x1); q=r.uniform(6,26)*k; z=[float(min(255,v*r.uniform(.5,1.6))) for v in c]; cv2.polylines(lay,[np.array([P(x,y+hh*.1),P(x+q*.4,y+hh*.5),P(x+q,y+hh*.5),P(x+q*1.4,y+hh*.1)])],False,z,int(r.integers(1,4)),cv2.LINE_AA)
        if r.random()<.6: x=x0+r.uniform(0,20); q=r.uniform(20,60)*k; cv2.rectangle(lay,P(x,y+hh*.1),P(x+q,y+hh*.1+q*1.1),[float(min(255,v*1.25)) for v in c],int(r.integers(1,5))); cv2.circle(lay,P(x+q/2,y+hh*.1+q/2),int(q*.25),[float(min(255,v*.8)) for v in c],int(r.integers(1,4)),cv2.LINE_AA)
        al=r.uniform(.3,.95); g=g*(1-al)+lay*al
    if r.random()<.6:
        sh=np.zeros((H,W),np.float32); x,y,tw=r.uniform(0,W*.5),r.uniform(0,H),r.uniform(25,90)*k
        for _ in range(int(r.integers(2,13))): cv2.fillConvexPoly(sh,np.array([(x,y),(x+tw,y+r.uniform(-4,4)),(x+tw*1.1,y+tw*1.2),(x+tw*.1,y+tw*1.2)],np.int32),1.); x+=tw*r.uniform(1.05,1.7)
        g=g*(1-r.uniform(.15,.55)*cv2.GaussianBlur(sh,(0,0),r.uniform(1,8)))[:,:,None]
    if r.random()<.35: gl=np.zeros((H,W),np.float32); cv2.ellipse(gl,(int(r.integers(0,W)),int(r.integers(0,H))),(int(r.integers(8,60)),int(r.integers(6,60))),float(r.uniform(0,180)),0,360,1,-1); g=g+cv2.GaussianBlur(gl,(0,0),9)[:,:,None]*r.uniform(40,170)
    return np.clip(g,0,255).astype(np.float32)
if __name__=='__main__':
    O=[clutter(table(np.random.default_rng(i),400,300),np.random.default_rng(i+99)) if i%2 else table(np.random.default_rng(i),400,300) for i in range(24)]; cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+6]) for i in range(0,24,6)])[:,:,::-1])
