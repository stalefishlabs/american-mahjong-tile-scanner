# Real tile pictures, cut to 112x152 and stored as arrays the trainers read.   realcrops.py [more_faces_folder ...]
#   <data>/namer/real.npz        faces cut from Wikimedia Commons pictures, in this order (the finder relies on the first 86):
#                                the two Euro grids (prep.py faces, 43 each), Western_mahjong_tiles_eg (16), the upper eight flowers
#                                of American_Mahjong_flowers (8), the 1923 bamboo set (42). Then any folders named on the command line.
#   <data>/namer/hk_x.npy, hk_y.npy   every tile cut from the 1,600 Hong Kong photos in <data>/hk36s, with a 12% margin (22,211 tiles)
#   <data>/namer/real_preview.jpg     the Commons grid cuts, to check by eye
# Your own labeled set: a folder of tile pictures named <code>__<anything>.png (or .jpg), one tile each, with codes from NAMES below,
# e.g. 5d__1.png or F__spring.png. Name the folder on the command line and its tiles join real.npz, which only the namer learns from.
# Run with no folders to rebuild exactly what the live models learned from.
import sys, cv2, numpy as np, glob, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from paths import DATA as S
O=S+'/namer/'; W,H=112,152; os.makedirs(O,exist_ok=True)
NAMES='1k,2k,3k,4k,5k,6k,7k,8k,9k,1b,2b,3b,4b,5b,6b,7b,8b,9b,1d,2d,3d,4d,5d,6d,7d,8d,9d,N,E,W,S,R,G,O,F,J'.split(','); ix={n:i for i,n in enumerate(NAMES)}
rs=lambda a: cv2.cvtColor(cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
def save(n,X,Y): np.savez(O+n,x=np.stack(X),y=np.array(Y)); print(n,len(Y))
def folder(sets):
    X,Y=[],[]
    for s in sets:
        for f in sorted(glob.glob(f'{S}/faces/{s}/*.png')): X.append(rs(cv2.imread(f))); Y.append(ix[os.path.basename(f).split('__')[0]])
    return X,Y
X,Y=folder(['eu1','eu2'])
def grid(p,box,cols,rows,codes,inset=.02):
    im=cv2.imread(p); h,w=im.shape[:2]; x0,y0,x1,y1=box[0]*w,box[1]*h,box[2]*w,box[3]*h; cw,ch=(x1-x0)/cols,(y1-y0)/rows
    for i,c in enumerate(codes):
        if not c: continue
        a,b=x0+(i%cols)*cw,y0+(i//cols)*ch; X.append(rs(im[int(b+ch*inset):int(b+ch*(1-inset)),int(a+cw*inset):int(a+cw*(1-inset))])); Y.append(ix[c])
n0=len(Y); C=S+'/commons/'
grid(C+'Western_mahjong_tiles_eg.jpg',(.035,.03,.968,.972),4,4,'1d 5d 9d R 1b 5b 9b G 1k 5k 9k O E S W N'.split())
grid(C+'American_Mahjong_flowers.jpg',(.047,.032,.948,.45),4,2,['F']*8)
grid(C+'1923-Mah-Jongg-tiles.jpg',(.021,.012,.985,.727),9,5,[f'{i}k' for i in range(1,10)]+[f'{i}d' for i in range(1,10)]+[f'{i}b' for i in range(1,10)]+['E','S','W','N','R','G','O','','']+['F']*8+[''],.04)
n1=len(Y); cv2.imwrite(O+'real_preview.jpg',cv2.cvtColor(np.vstack([np.hstack((X[n0:n1]+[X[0]*0]*20)[r*15:r*15+15]) for r in range(5)]),cv2.COLOR_RGB2BGR))
for d in sys.argv[1:]:   # your own sets, after everything the live models used
    fs=sorted(f for f in glob.glob(os.path.join(d,'*')) if f.lower().endswith(('.png','.jpg','.jpeg')))
    bad=[f for f in fs if os.path.basename(f).split('__')[0] not in ix or '__' not in os.path.basename(f)]
    if bad: sys.exit(f'not named <code>__n.png with a known code: {bad[:5]}')
    for f in fs: X.append(rs(cv2.imread(f))); Y.append(ix[os.path.basename(f).split('__')[0]])
    print(d,len(fs))
save('real',X,Y)
X,Y=[],[]; m=.12
for p in sorted(glob.glob(S+'/hk36s/images/train/*')):
    im=cv2.imread(p); h,w=im.shape[:2]
    for l in open(S+'/hk36s/labels/train/'+os.path.splitext(os.path.basename(p))[0]+'.txt'):
        c,x,y,bw,bh=map(float,l.split()); a=im[int(max(0,(y-bh*(.5+m))*h)):int((y+bh*(.5+m))*h),int(max(0,(x-bw*(.5+m))*w)):int((x+bw*(.5+m))*w)]
        if min(a.shape[:2])>=18: X.append(rs(a)); Y.append(int(c))
np.save(O+'hk_x.npy',np.stack(X)); np.save(O+'hk_y.npy',np.array(Y)); print('hk',len(Y))   # two plain files, so the namer can read them from disk without loading them
