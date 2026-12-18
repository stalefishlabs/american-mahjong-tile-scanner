# Invented tile sets, third kind: sets where the number or the word is the clue, because the pictures alone can't be trusted:
# number-only craks, sticks and dots that wander or run together, jokers that could be a picture of anything but say JOKER, and
# green dragons that are nearly black. Half the sets start from facegen.py's styles, half from facegen2.py's.
#   facegen3.py <sets> <out prefix> [seed]     facegen3.py sheet <n> <out.jpg> [seed]
# The live models used: facegen3.py 2500 data/namer/invented3 5000   (set order in the file varies, as with facegen.py, and the
# modern-style sets carry facegen2.py's hash()-placed dragon stripes, so their R and G faces can differ between runs)
import sys, os, math, random
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from facegen2 import *
import facegen2 as g2
ANY=[c for c in dict.fromkeys(BIRD+FLW+SCENE+JOK+BLOOM+WHO+JOK2+MASK) if ord(c)>0x2000 and c not in '️‍']
lum=lambda c: .3*c[0]+.59*c[1]+.11*c[2]
def ink(s,r,P):   # a color that stands off the tile
    for _ in range(20):
        c=r.choice(P)
        if abs(lum(c)-lum(s['body']))>55: return c
    return s['blk']
def num(im,s,n,c,big=1.):
    u,v=s['at3']; glyph(im,str(n),s['nf3'],w*u,h*v,w*s['nz3']*big,c)
def clue(code,s,r):
    im=Image.new('RGB',(w,h),s['body']); n=int(code[0]) if code[0].isdigit() else 0; su=code[-1] if n else None; P=s['p3']; sc=s['scale']
    if su=='k':
        k=s['k3']; c=ink(s,r,P) if s['many'] else s['kc3']; c2=s['wc3']
        if k=='wan': glyph(im,s['w3'],s['cjk'],w*s['kx'],h*.62,w*s['kz3']*sc,c); num(im,s,n,c2,1.15)
        elif k=='frame': frame(im,s['fk'],c2,c,r); glyph(im,s['w3'],s['cjk'],w*.54,h*.58,w*.42*sc,c); num(im,s,n,c2)
        elif k=='word': num(im,s,n,c2,1.1); z=w*.26; b=font(s['nf3'],z).getbbox('CRAK'); z*=min(1.6,w*.72/max(1,b[2]-b[0])); glyph(im,s['ck'],s['nf3'],w*.5,h*s['ky'],z,c)
        else: glyph(im,str(n),s['nf3'],w*.5,h*.3,w*.42*sc,c2); glyph(im,s['w3'],s['cjk'],w*.5,h*.72,w*.46*sc,c)   # the number big, where the numeral would be
    elif su=='d':
        L=list(DP[n]) if n>1 else [(.5,.55)]; j=s['jig3']; L=[(u+r.uniform(-j,j),v+r.uniform(-j,j)) for u,v in L]; R=w*.8*sc*{1:.4,2:.22,3:.2,4:.19,5:.18,6:.17,7:.15,8:.145,9:.14}[n]*s['dz3']; d=ImageDraw.Draw(im)
        for u,v in L:
            X,Y=w*(.54+(u-.5)*.72*sc),h*(.56+(v-.5)*.68*sc); c=ink(s,r,P) if s['many'] else s['dc3']
            if s['dk']=='old': s['_c']=c; dotmark(d,s,X,Y,R,'_c',False,r)
            else: bloom(im,s,X,Y,R,c,s['facc'] if s['facc']!=c else s['body'],s['dk']); d=ImageDraw.Draw(im)
        num(im,s,n,s['nc3'])
    elif su=='b' and n>1:
        j=s['jig3']*1.2; T=w*(.12 if n<6 else .09)*sc; old=s['lay3']=='grid'
        for i in range(n):   # a clump of canes side by side at different heights, or a loose grid
            if old: m=3 if n>4 else 2; row,col=divmod(i,m); rows=(n+m-1)//m; u,v=(col+.5)/m,(row+.5)/rows; H2=h*.7/rows*.95
            else: u,v=(i+.5)/n,.5+r.uniform(-.14,.14); H2=h*r.uniform(.42,.66)*sc
            X,Y=w*(.54+(u+r.uniform(-j,j)*.5-.5)*.74*sc),h*(.57+(v-.5+(r.uniform(-j,j) if old else 0))*.66*sc); c=ink(s,r,P) if s['many'] else s['bc3']
            if s['bk']=='old': s['_c']=c; stick(im,s,X,Y,H2,T*1.2,'_c',r.uniform(-6,6)*s['lean3'])
            else: cane(im,s,X,Y,H2,T,c,r,r.uniform(-9,9)*s['lean3'])
        if s['leaf3']: [glyph(im,r.choice('🌿🍃🌾'),'NotoEmoji-var',w*r.uniform(.2,.85),h*r.uniform(.3,.85),w*r.uniform(.16,.32),s['bc3'] if r.random()<.6 else ink(s,r,P),rot=r.choice([0,40,-40,90,180])) for _ in range(r.randint(1,4))]
        num(im,s,n,s['nc3'])
    elif code=='J':
        g=r.choice(s['ja3']); c=ink(s,r,P); p=s['jp3']; Y={'top':.6,'bot':.4,'mid':.5,'diag':.6,'side':.6}[p]; X=.5 if p!='side' else .36
        glyph(im,g,'NotoEmoji-var',w*X,h*Y,w*s['jz3']*sc,c,outline=s['jout'])
        if r.random()<.6:
            t=Image.new('RGB',(w,h),s['body']); glyph(t,g,'NotoEmoji-var',w*X,h*Y,w*s['jz3']*sc,ink(s,r,P),outline=s['jout']); cut=int(h*(Y+r.uniform(-.12,.12))); im.paste(t.crop((0,cut,w,h)),(0,cut))
        if r.random()<.25: glyph(im,r.choice(ANY),'NotoEmoji-var',w*r.uniform(.25,.75),h*r.uniform(.3,.75),w*.25,ink(s,r,P))
        T=s['jt3']; z=w*.26; b=font(s['jf3'],z).getbbox(T); z*=min(1.7,w*s['jl3']/max(1,b[2]-b[0])); glyph(im,T,s['jf3'],w*(.5 if p!='diag' else .62),h*{'top':.14,'bot':.85,'mid':.5,'diag':.26,'side':.14}[p],z,s['jw3'],rot={'diag':-r.uniform(15,40)}.get(p,0))
    else: return None
    if s['edge']: ImageDraw.Draw(im).rectangle((3,3,w-4,h-4),outline=s['nc3'],width=3)
    return np.asarray(im.resize((W,H),Image.LANCZOS))
def one3(seed):
    r=random.Random(seed*17+3); trad=r.random()<.5
    if trad:
        s=style(r); s.update(pal=[s['red'],s['grn'],s['blu'],s['blk']],many=False,fk=r.randrange(6),facc=s['red'],dk='old',bk='old',dem='🌸'); s['idx']=True
    else: s=style2(r)
    if r.random()<.5:   # green that is nearly black, as engraved and enameled sets often are; only where the tile is light
        if lum(s['body'])>150: s['grn']=jig(r.choice([(16,52,38),(22,44,36),(12,38,30),(24,60,44)]),r,8); s['gc']=s['grn']
    P=s['p3']=[c for c in s['pal'] if abs(lum(c)-lum(s['body']))>55] or [s['blk']]; q=lambda: r.choice(P)
    s['k3']=r.choices(['wan','big','frame','word','no'],[38,14,14,12,22])[0]; s['w3']=r.choice('萬萬萬万'); s['kc3']=s['red'] if trad and r.random()<.8 else q(); s['wc3']=r.choice([s['red'],s['blk'],q()]) if trad else q(); s['kx']=r.choice([.5,.54,.58]); s['kz3']=r.uniform(.42,.64); s['ky']=r.uniform(.5,.75); s['ck']=r.choice(['CRAK','CRAK','Crak','crak','CRACK'])
    s['nf3']=r.choice(LAT); s['nz3']=r.uniform(.15,.3); s['at3']=r.choice([(.14,.13)]*6+[(.86,.13),(.18,.2)]); s['nc3']=r.choice([q(),q(),s['red'] if trad else q()])
    s['jig3']=r.choice([0,.04,.09]); s['dz3']=r.uniform(.85,1.25); s['dc3']=q(); s['bc3']=s['grn'] if trad else q(); s['lay3']=r.choice(['clump','clump','grid']); s['lean3']=r.choice([0,1,1]); s['leaf3']=r.random()<.6
    s['ja3']=[r.choice(ANY) for _ in range(r.choice([1,1,2]))]; s['jp3']=r.choices(['top','bot','mid','diag','side'],[34,34,10,14,8])[0]; s['jz3']=r.uniform(.4,.7); s['jt3']=r.choice(['JOKER']*4+['Joker','Joker','joker']); s['jf3']=r.choice(LAT+['Lobster-Regular']*3); s['jl3']=r.uniform(.5,.84); s['jw3']=q()
    for k in('nc3','wc3','jw3','kc3','bc3','dc3'):
        if abs(lum(s[k])-lum(s['body']))<=55: s[k]=s['blk']
    use={'k':s['k3']!='no','b':r.random()<(.45 if trad else .75),'d':r.random()<(.35 if trad else .7),'J':True}; old=(lambda c:face(c,s,r)) if trad else (lambda c:face2(c,s,r)); A=[]
    for c in NAMES:
        g=c[-1] if c[0].isdigit() else c; f=clue(c,s,r) if use.get(g) else None; A.append(old(c) if f is None else f)
    return np.stack(A)
if __name__=='__main__':
    if sys.argv[1]=='sheet':
        n=int(sys.argv[2]); sd=int(sys.argv[4]) if len(sys.argv)>4 else 0; a=np.vstack([np.hstack(list(one3(sd+i))) for i in range(n)]); Image.fromarray(a).resize((a.shape[1]//2,a.shape[0]//2),Image.LANCZOS).save(sys.argv[3],quality=88)
    else:
        from multiprocessing import Pool
        n=int(sys.argv[1]); sd=int(sys.argv[3]) if len(sys.argv)>3 else 1000; os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])),exist_ok=True); out=np.lib.format.open_memmap(sys.argv[2]+'.npy','w+',np.uint8,(n,36,H,W,3))
        with Pool(9) as p:
            for i,a in enumerate(p.imap_unordered(one3,range(sd,sd+n),8)): out[i]=a
        out.flush(); print('sets',n)
