# Invented tile sets, first kind: traditional styles. Each "set" is one style drawn once and used for all 36 codes, as a maker would.
# Everything is drawn here or comes from SIL OFL fonts (<data>/fonts), so the pictures are ours to release.
#   facegen.py <how many sets> <out.npy prefix> [seed]      writes <prefix>.npy (N,36,H,W,3) uint8, seeds seed..seed+N-1
#   facegen.py sheet <n> <out.jpg> [seed]                    a look at n sets
# The live models used: facegen.py 2500 data/namer/invented   (seed 1000, the default). About 4.6 GB.
# Sets land in the file in the order the 9 workers finish them, so the order (and with it which 100 sets the namer holds back
# for its check, numbers 2400-2499) changes from run to run. The faces of a given seed are the same every time.
import sys, os, math, random, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from paths import DATA
FD=DATA+'/fonts/'
NAMES='1k,2k,3k,4k,5k,6k,7k,8k,9k,1b,2b,3b,4b,5b,6b,7b,8b,9b,1d,2d,3d,4d,5d,6d,7d,8d,9d,N,E,W,S,R,G,O,F,J'.split(',')
W,H=112,152; Q=2; w,h=W*Q,H*Q
CJK=['ChocolateClassicalSans-Regular','DotGothic16-Regular','KaiseiOpti-Bold','LXGWWenKaiTC-Bold','NotoSansSC-var','NotoSerifHK-var','PottaOne-Regular','ReggaeOne-Regular','RocknRollOne-Regular','YujiBoku-Regular','YujiSyuku-Regular','ZCOOLQingKeHuangYou-Regular']
BRUSH=['KaiseiOpti-Bold','LXGWWenKaiTC-Bold','NotoSerifHK-var','YujiBoku-Regular','YujiSyuku-Regular','ReggaeOne-Regular']
LAT=['AbrilFatface-Regular','AlfaSlabOne-Regular','ArchivoBlack-Regular','Baloo2-var','BebasNeue-Regular','Bungee-Regular','Cinzel-var','CourierPrime-Bold','LibreBaskerville-var','Limelight-Regular','Lobster-Regular','Oswald-var','PlayfairDisplay-var','PoiretOne-Regular','Righteous-Regular','Rye-Regular','NotoSansSC-var','NotoSerifHK-var']
BIRD='🐦🦚🦜🦅🦆🦢🦉🦩🐓🐤'; DRG='🐉🐲'; FLW='🌸🌹🌺🌻🌼🌷💐🏵🪷🪻🌿🍀🌾🌱🍁🌳🌴🎋🎍'; SCENE='⛵🏯🎣👴🏠🏮🧧🍑🦋🐟⛩🌊🦌🏔👵👘🍵🐞🐝'; JOK='🃏🤡👑⭐🎭🎪🎩💎🎲🌟🔥🐉🐲🦁🐯🎉☀🌙🦄🐒🐼💃🗽'
_f={}
def font(n,s):
    s=max(6,int(s)); k=(n,s)
    if k not in _f:
        f=ImageFont.truetype(FD+n+'.ttf',s)
        if n.endswith('-var'):
            try: f.set_variation_by_axes([700 if n not in('NotoEmoji-var',) else 700])
            except Exception: pass
        if len(_f)>1500: _f.clear()
        _f[k]=f
    return _f[k]
def glyph(im,ch,f,cx,cy,size,col,rot=0,sx=1,outline=0):
    # any text centred by its ink, scaled so the ink fits size x size*sx
    ft=font(f,size); b=ft.getbbox(ch); bw,bh=b[2]-b[0],b[3]-b[1]
    if bw<1 or bh<1: return
    g=Image.new('L',(bw+8,bh+8),0); d=ImageDraw.Draw(g); d.text((4-b[0],4-b[1]),ch,font=ft,fill=255)
    if outline:
        from PIL import ImageFilter, ImageChops
        g=ImageChops.subtract(g,g.filter(ImageFilter.MinFilter(3 if outline==1 else 5)))
    k=size/max(bw,bh) if len(ch)==1 else 1; g=g.resize((max(1,int(g.width*k*sx)),max(1,int(g.height*k))),Image.BILINEAR)
    if rot: g=g.rotate(rot,expand=True,resample=Image.BILINEAR)
    im.paste(Image.new('RGB',g.size,col),(int(cx-g.width/2),int(cy-g.height/2)),g)
def jig(c,r,a=22): return tuple(max(0,min(255,v+r.randint(-a,a))) for v in c)
RED,GRN,BLU,BLK=(185,28,38),(20,110,62),(28,52,130),(24,26,30)
def style(r):
    s={}; s['red'],s['grn'],s['blu'],s['blk']=[jig(c,r) for c in(RED,GRN,BLU,BLK)]
    if r.random()<.12: s['grn']=s['blk'] if r.random()<.4 else jig((0,140,140),r)
    b=r.random(); s['body']=jig((246,244,238),r,9) if b<.6 else jig((238,226,190),r,14) if b<.85 else jig((222,170,90),r,24) if b<.95 else jig((215,228,225),r,14)
    s['idx']=r.random()<.88; s['pos']=r.choices(['tl','tr','tlbr','tltr','top'],[46,26,14,8,6])[0]; s['lat']=r.choice(LAT); s['ls']=r.uniform(.15,.3)
    s['icol']=r.choices(['red','blk','blu','grn'],[55,25,12,8])[0]; s['word']=r.random()<.3; s['wpos']=r.choice(['bot','bot','top'])
    s['cjk']=r.choice(BRUSH if r.random()<.7 else CJK); s['wan']=r.choice('萬萬萬万'); s['ccol']=r.choice(['blk','blk','blu','blk','red']); s['wcol']=r.choices(['red','blk','grn','blu'],[80,8,6,6])[0]; s['five']=r.choice('伍五'); s['craknum']=r.random()<.93
    s['dot']=r.randrange(7); s['dpal']=r.choice([('grn','red','blu'),('blk','red','grn'),('grn','red','blk'),('blu','red','grn'),('blk','red','blk'),('blu','grn','red'),('blk','blk','blk')]); s['dcol']=r.random()<.75
    s['bam']=r.randrange(5); s['bpal']=r.choice([('grn','red','blu'),('grn','red','grn'),('blk','red','blk'),('grn','red','blk'),('blu','red','grn'),('grn','grn','grn')]); s['b8']=r.random()<.75
    s['bird']=r.choice(BIRD) if r.random()<.93 else None; s['bcol']=r.choice(['grn','red','blk','blu','mix','mix']); s['bout']=r.choice([0,0,1,2])
    s['wind']=r.choice(['cjk','cjk','cjk','big']); s['wword']=r.random()<.22; s['windcol']=r.choices(['blk','blu','grn','red'],[60,26,9,5])[0]
    s['drg']=r.choice(['cjk','art','art','big']); s['dart']=r.choice(DRG); s['dword']=r.choice(['','','','col','let','dragon']); s['dout']=r.choice([0,0,1,2]); s['dflip']=r.random()<.5
    s['soap']=r.choice(['frame','frame','double','orn','orn','blank','word','zero','art','frameB']); s['scol']=r.choices(['blk','blu','grn','red'],[45,35,14,6])[0]
    s['fset']=[r.choice(FLW if r.random()<.72 else SCENE) for _ in range(16)]; s['fout']=r.choice([0,0,1,2]); s['fnum']=r.random()<.8; s['ftxt']=r.choice(['','cjk','cjk','short','word','F']); s['fcol']=r.choice(['mix','mix','one'])
    s['jart']=r.choice(JOK); s['jword']=r.choices(['arc','top','bot','vert','big','none','diag'],[26,24,18,9,10,6,7])[0]; s['jcol']=r.choice(['red','blk','grn','blu','mix']); s['jring']=r.random()<.35; s['jout']=r.choice([0,0,1,2]); s['jlat']=r.choice(LAT)
    s['edge']=r.random()<.1; s['scale']=r.uniform(.84,1.06); return s
def dotmark(d,s,x,y,R,col,big=False,r=None):
    k=s['dot']; c=s[col]; lw=max(2,int(R*.16)); e=lambda q,**a: d.ellipse((x-q,y-q,x+q,y+q),**a)
    if k==0: e(R,outline=c,width=lw); e(R*.55,outline=c,width=lw); e(R*.18,fill=c)
    elif k==1: e(R,fill=c); e(R*.62,outline=s['body'],width=max(1,lw//2)); e(R*.22,fill=s['body'])
    elif k==2: e(R,outline=c,width=int(R*.38)); e(R*.28,fill=c)
    elif k==3:
        e(R,outline=c,width=lw)
        for i in range(8 if not big else 16): a=i*math.pi/(4 if not big else 8); d.line((x+R*.25*math.cos(a),y+R*.25*math.sin(a),x+R*.8*math.cos(a),y+R*.8*math.sin(a)),fill=c,width=max(1,lw//2+1))
        e(R*.2,fill=c)
    elif k==4:
        e(R,outline=c,width=lw)
        for i in range(6): a=i*math.pi/3; q=R*.22; X,Y=x+R*.45*math.cos(a),y+R*.45*math.sin(a); d.ellipse((X-q,Y-q,X+q,Y+q),fill=c)
        e(R*.2,fill=c)
    elif k==5: e(R,fill=c)
    else: e(R,outline=c,width=lw)
    if big:
        c2=s['red']; n=12
        for i in range(n): a=i*2*math.pi/n; q=R*.1; X,Y=x+R*.72*math.cos(a),y+R*.72*math.sin(a); d.ellipse((X-q,Y-q,X+q,Y+q),fill=c2 if k!=1 else s['body'])
        e(R*.3,fill=c2); e(R*.12,fill=s['body'])
DP={2:[(.5,.26),(.5,.74)],3:[(.24,.2),(.5,.5),(.76,.8)],4:[(.27,.26),(.73,.26),(.27,.74),(.73,.74)],5:[(.25,.22),(.75,.22),(.5,.5),(.25,.78),(.75,.78)],6:[(.28,.16),(.72,.16),(.28,.53),(.72,.53),(.28,.84),(.72,.84)],7:[(.2,.1),(.5,.2),(.8,.3),(.3,.58),(.7,.58),(.3,.86),(.7,.86)],8:[(x,y) for y in(.13,.38,.63,.88) for x in(.3,.7)],9:[(x,y) for y in(.17,.5,.83) for x in(.2,.5,.8)]}
DC={2:'ab',3:'aba' ,4:'acca',5:'acbca',6:'aabbbb',7:'aaabbbb',8:'cccccccc',9:'aaabbbccc'}
def stick(im,s,x,y,L,T,col,ang=0):
    c=s[col]; k=s['bam']; g=Image.new('L',(int(T*2)+4,int(L)+4),0); d=ImageDraw.Draw(g); X=g.width/2; 
    if k==0: d.rounded_rectangle((X-T*.32,2,X+T*.32,L),T*.3,fill=255); [d.rounded_rectangle((X-T*.6,q-T*.17,X+T*.6,q+T*.17),T*.15,fill=255) for q in(T*.2+2,L/2,L-T*.2)]
    elif k==1:
        for a,b in((2,L*.48),(L*.52,L)): d.rounded_rectangle((X-T*.45,a,X+T*.45,b),T*.4,fill=255); d.line((X,a+T*.5,X,b-T*.5),fill=0,width=max(1,int(T*.16)))
    elif k==2: d.rectangle((X-T*.3,2,X+T*.3,L),fill=255); d.rectangle((X-T*.3,L*.46,X+T*.3,L*.54),fill=0)
    elif k==3: d.rounded_rectangle((X-T*.45,2,X+T*.45,L),T*.2,outline=255,width=max(2,int(T*.18))); d.line((X-T*.45,L/2,X+T*.45,L/2),fill=255,width=max(2,int(T*.18)))
    else: [d.ellipse((X-T*.5,a,X+T*.5,b),fill=255) for a,b in((2,L*.36),(L*.32,L*.68),(L*.64,L))]
    if ang: g=g.rotate(ang,expand=True,resample=Image.BILINEAR)
    im.paste(Image.new('RGB',g.size,c),(int(x-g.width/2),int(y-g.height/2)),g)
BP={2:[[1],[1]],3:[[1],[1,1]],4:[[1,1],[1,1]],5:None,6:[[1]*3,[1]*3],7:[[1],[1]*3,[1]*3],9:[[1]*3]*3}
def face(code,s,r):
    im=Image.new('RGB',(w,h),s['body']); d=ImageDraw.Draw(im); C=lambda k: s[k]; idx=''; word=''; sc=s['scale']
    x0,x1,y0,y1=w*.1,w*.9,h*.1,h*.92
    if s['word'] and code[-1] in 'kbd' and len(code)==2:
        word={'k':r.choice(['CRAK'])if 1 else'','b':'BAM','d':'DOT'}[code[1]]
        if s['wpos']=='bot': y1=h*.8
        else: y0=h*.24
    n=int(code[0]) if code[0].isdigit() else 0
    if n: idx=str(n)
    if n and s['idx'] and code[1]!='k' and s['pos'] in('top','tltr'): y0=max(y0,h*.2)
    bx=lambda u,v:(x0+(x1-x0)*(.5+(u-.5)*sc),y0+(y1-y0)*(.5+(v-.5)*sc))
    if code[-1]=='k' and n:
        ch='一二三四五六七八九'[n-1]; ch=s['five'] if n==5 else ch; z=min(w*.5,(y1-y0)*.45)*sc
        X,Y=bx(.52,.27); glyph(im,ch,s['cjk'],X,Y,z*(.95 if n>1 else .9),C(s['ccol'])); X,Y=bx(.52,.74); glyph(im,s['wan'],s['cjk'],X,Y,z,C(s['wcol']))
    elif code[-1]=='d' and n:
        if n==1: X,Y=bx(.5,.52); dotmark(d,s,X,Y,min(w,h)*.36*sc,s['dpal'][0],True,r)
        else:
            R={2:.19,3:.15,4:.17,5:.145,6:.14,7:.12,8:.12,9:.125}[n]*w*sc
            for (u,v),t in zip(DP[n],DC[n]): X,Y=bx(u if not(n==3 and s['dflip']) else 1-u,v); dotmark(d,s,X,Y,R,s['dpal']['abc'.index(t)] if s['dcol'] else s['dpal'][0])
    elif code[-1]=='b' and n:
        if n==1:
            X,Y=bx(.52,.55)
            if s['bird']:
                c=s[s['bcol']] if s['bcol']!='mix' else C('grn'); glyph(im,s['bird'],'NotoEmoji-var',X,Y,w*.72*sc,c,outline=s['bout'],rot=r.choice([0,0,0]))
                if s['bcol']=='mix':   # the lower half in a second colour, as engraved birds are
                    t=Image.new('RGB',(w,h),s['body']); glyph(t,s['bird'],'NotoEmoji-var',X,Y,w*.72*sc,C('red'),outline=s['bout']); cut=int(Y); im.paste(t.crop((0,cut,w,h)),(0,cut))
            else: stick(im,s,X,Y,h*.6*sc,w*.2,'grn')
        elif n==8 and s['b8']:
            L=(y1-y0)*.4*sc; T=w*.1
            for v,up in((.27,1),(.73,-1)):
                for u,a in((.16,0),(.38,32*up),(.62,-32*up),(.84,0)): X,Y=bx(u,v); stick(im,s,X,Y,L*(.95 if a==0 else .8),T,s['bpal'][0] if v<.5 else s['bpal'][2],a)
        elif n==8:
            for j,v in enumerate((.17,.5,.83)):
                for u in((.2,.5,.8) if j!=1 else(.33,.67)): X,Y=bx(u,v); stick(im,s,X,Y,(y1-y0)*.28*sc,w*.12,s['bpal'][j])
        elif n==5:
            for u,v,c in((.22,.26,0),(.78,.26,2),(.5,.5,1),(.22,.75,2),(.78,.75,0)): X,Y=bx(u,v); stick(im,s,X,Y,(y1-y0)*.42*sc,w*.14,s['bpal'][c])
        else:
            rows=BP[n]
            for j,row in enumerate(rows):
                m=len(row); L=(y1-y0)/len(rows)*.86*sc
                for i in range(m):
                    u=.5 if m==1 else((.27,.73)[i] if m==2 else(.18,.5,.82)[i]); c=s['bpal'][1] if(n==7 and j==0)or(n==9 and i==1)or(n==3 and j==0 and s['dcol']) else s['bpal'][0 if i!=2 else 2]
                    X,Y=bx(u,(j+.5)/len(rows)); stick(im,s,X,Y,L,w*(.15 if m<3 else .13),c)
    elif code in('N','E','W','S'):
        idx=code; ch={'N':'北','E':'東','W':'西','S':'南'}[code]; full={'N':'NORTH','E':'EAST','W':'WEST','S':'SOUTH'}[code]; c=C(s['windcol'])
        if s['wind']=='big': glyph(im,code,s['lat'],w*.5,h*.5,w*.7*sc,c); idx='' if r.random()<.5 else code
        else: glyph(im,ch,s['cjk'],w*.52,h*.57,w*.72*sc,c)
        if s['wword']: word=full; idx=''
    elif code in('R','G'):
        c=C('red') if code=='R' else(C('grn') if s['grn']!=s['blk'] else jig((20,90,60),r,12)); ch='中' if code=='R' else '發'; top=s['dword'] in('col','dragon')
        Y=h*(.57 if top else .52)
        if s['drg']=='cjk': glyph(im,ch,s['cjk'],w*.5,Y,w*.76*sc,c)
        elif s['drg']=='big': glyph(im,code if r.random()<.5 else ch,s['lat'] if 0 else s['cjk'],w*.5,Y,w*.8*sc,c)
        else:
            g=Image.new('RGB',(w,h),s['body']); glyph(g,s['dart'],'NotoEmoji-var',w*.5,Y,w*.84*sc,c,rot=r.choice([0]),outline=s['dout']); im=g.transpose(Image.FLIP_LEFT_RIGHT) if s['dflip'] else g; d=ImageDraw.Draw(im)
        if s['dword']=='col': word='RED' if code=='R' else 'GREEN'; s2='top'
        elif s['dword']=='dragon': word='DRAGON'
        idx={'let':'C' if code=='R' else 'F'}.get(s['dword'],'')
        if idx=='F': idx='G' if r.random()<.5 else 'F'
    elif code=='O':
        c=C(s['scol']); k=s['soap']; a,b=w*.15,h*.13; lw=int(w*.035)+1; idx=''
        box=lambda q,l: d.rectangle((a+q,b+q,w-a-q,h-b-q),outline=c,width=l)
        if k in('frame','frameB'): box(0,lw*(1 if k=='frame' else 3))
        elif k=='double': box(0,lw); box(w*.08,max(2,lw//2))
        elif k=='orn':
            box(0,max(2,lw//2)); box(w*.12,max(2,lw//2)); m=w*.06
            for t in range(9):
                f=t/8
                for X,Y in((a+m+(w-2*a-2*m)*f,b+m),(a+m+(w-2*a-2*m)*f,h-b-m),(a+m,b+m+(h-2*b-2*m)*f),(w-a-m,b+m+(h-2*b-2*m)*f)): q=w*.03; d.ellipse((X-q,Y-q,X+q,Y+q),fill=c) if s['dflip'] else d.rectangle((X-q,Y-q,X+q,Y+q),outline=c,width=2)
        elif k=='word': word=r.choice(['WHITE','SOAP','WHITE DRAGON'.split()[0]]); box(0,lw) if s['dflip'] else None
        elif k=='zero': glyph(im,'0',s['lat'],w*.5,h*.5,w*.6,c); box(0,lw) if s['dflip'] else None
        elif k=='art': glyph(im,s['dart'],'NotoEmoji-var',w*.5,h*.5,w*.55,c,outline=2); box(0,lw)
        if k in('frame','double') and r.random()<.15: idx=r.choice('B0P')
    elif code=='F':
        i=r.randrange(16); g=s['fset'][i]; num=i%4; cols=[C('red'),C('grn'),C('blu'),C('blk')]; c=r.choice(cols) if s['fcol']=='mix' else C('blk'); t=s['ftxt']
        Y=h*(.6 if t!='word' else .5); glyph(im,g,'NotoEmoji-var',w*.5,Y,w*.74*sc,c,outline=s['fout'])
        if s['fcol']=='mix':
            t2=Image.new('RGB',(w,h),s['body']); glyph(t2,g,'NotoEmoji-var',w*.5,Y,w*.74*sc,r.choice(cols),outline=s['fout']); cut=int(Y+r.uniform(-.1,.15)*h); im.paste(t2.crop((0,cut,w,h)),(0,cut))
            if r.random()<.4: glyph(im,r.choice(FLW),'NotoEmoji-var',w*r.uniform(.25,.75),h*r.uniform(.45,.85),w*.3,r.choice(cols),outline=s['fout'])
        idx=str(num+1) if s['fnum'] else ''
        if t=='cjk': glyph(im,'春夏秋冬梅蘭菊竹福祿壽貴春夏秋冬'[i],s['cjk'],w*r.choice([.5,.72]),h*.17,w*.26,r.choice(cols))
        elif t=='short': glyph(im,['SPR','SUM','AUT','WIN'][num],s['lat'],w*.6,h*.14,w*.2,r.choice(cols))
        elif t=='word': word=['SPRING','SUMMER','AUTUMN','WINTER','PLUM','ORCHID','MUM','BAMBOO'][i%8]
        elif t=='F' and not s['fnum']: idx='F'
    else:
        cols=[C('red'),C('grn'),C('blu'),C('blk')]; c=C(s['jcol']) if s['jcol']!='mix' else r.choice(cols); cw=C(r.choice(['red','blk'])) if s['jcol']=='mix' else c; k=s['jword']; Y=h*{'arc':.6,'top':.6,'bot':.42,'vert':.52,'big':.5,'none':.5,'diag':.5}[k]; X=w*(.6 if k=='vert' else .5)
        if k!='big': glyph(im,s['jart'],'NotoEmoji-var',X,Y,w*(.66 if not s['jring'] else .48)*sc,c,outline=s['jout'])
        if s['jring'] and k!='big': q=w*.36*sc; d.ellipse((X-q,Y-q,X+q,Y+q),outline=c,width=5)
        f=s['jlat']; T='JOKER'
        def wid(z): b=font(f,z).getbbox(T); return b[2]-b[0]
        if k in('top','bot','big','diag'):
            z=w*.3*(.78*w/max(1,wid(w*.3))); glyph(im,T,f,w*.5,h*{'top':.15,'bot':.86,'big':.5,'diag':.5}[k],z,cw,rot=45 if k=='diag' else 0)
        elif k=='arc':
            for i,ch in enumerate(T): a=(i-2)*23; R=w*.44; glyph(im,ch,f,w*.5+R*math.sin(math.radians(a)),h*.55-R*math.cos(math.radians(a))*1.0,w*.15,cw,rot=-a*.8)
        elif k=='vert':
            for i,ch in enumerate(T): glyph(im,ch,f,w*.15,h*(.18+.16*i),w*.15,cw)
        idx=''
    d=ImageDraw.Draw(im)
    if word:
        z=w*.18; b=font(s['lat'],z).getbbox(word); z*=min(1.4,w*.8/max(1,b[2]-b[0])); glyph(im,word,s['lat'],w*.5,h*(.89 if(s['wpos']=='bot') else .12),z,C(s['icol']))
    if idx and(s['idx'] or not n) and not(n and code[1]=='k' and not s['craknum']):
        z=w*s['ls']; c=C(s['icol']); P={'tl':[(.12,.11)],'tr':[(.88,.11)],'tlbr':[(.12,.11),(.88,.89)],'tltr':[(.12,.11),(.88,.11)],'top':[(.5,.1)]}[s['pos']]
        for j,(u,v) in enumerate(P): glyph(im,idx,s['lat'],w*u,h*v,z*(.75 if 1 else 1),c,rot=180 if s['pos']=='tlbr' and j else 0)
    if s['edge']: d.rectangle((3,3,w-4,h-4),outline=C(s['icol']),width=3)
    return np.asarray(im.resize((W,H),Image.LANCZOS))
def one(seed): r=random.Random(seed); s=style(r); return np.stack([face(c,s,r) for c in NAMES])
if __name__=='__main__':
    if sys.argv[1]=='sheet':
        n=int(sys.argv[2]); sd=int(sys.argv[4]) if len(sys.argv)>4 else 0; rows=[np.hstack(list(one(sd+i))) for i in range(n)]; a=np.vstack(rows); Image.fromarray(a).resize((a.shape[1]//2,a.shape[0]//2),Image.LANCZOS).save(sys.argv[3],quality=88)
    else:
        from multiprocessing import Pool
        n=int(sys.argv[1]); sd=int(sys.argv[3]) if len(sys.argv)>3 else 1000; os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])),exist_ok=True); out=np.lib.format.open_memmap(sys.argv[2]+'.npy','w+',np.uint8,(n,36,H,W,3))
        with Pool(9) as p:
            for i,a in enumerate(p.imap_unordered(one,range(sd,sd+n),8)): out[i]=a
        out.flush(); print('sets',n,out.shape)
