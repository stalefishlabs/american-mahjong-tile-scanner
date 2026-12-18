# Invented tile sets, second kind: modern and boutique styles. Any color, plain craks, frames on anything, staircase and pyramid layouts,
# dots that are blooms on a branch, leafy or knotted bams, ornate wind letters, two-color dragons, two jokers in a set.
# Written after looking at pictures of modern sets (ideas only: every mark is drawn here or from an open font).
#   facegen2.py <sets> <out prefix> [seed]     facegen2.py sheet <n> <out.jpg> [seed]
# The live models used: facegen2.py 2500 data/namer/invented2 5000
# As with facegen.py, the order of sets in the file depends on which worker finishes first. Also, the stripes on two-color dragons
# are placed with Python's hash() of a string, which changes per process unless PYTHONHASHSEED is set, so those two faces (R, G)
# can differ between runs in sets that use them.
import sys, os, math, random
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from facegen import *
HUE=[(214,30,105),(232,110,160),(245,150,185),(20,140,80),(120,185,50),(60,185,175),(70,170,225),(60,90,190),(110,95,200),(170,130,215),(240,120,100),(235,165,40),(195,30,45),(30,60,90),(25,28,34),(90,150,120),(150,40,140),(45,130,150)]
BLOOM='🌸🌺🌼🌷🌹🪷🪻💐🏵💮🌻🥀🌿🪴🌾🍃'; WHO='👸🧙🤴👲👵👴🧑👘'; JOK2='🪭👒🦋👑🤡🃏🧘🎭🎐🎩🦚🧞🎠🤹🥳🍸🐉🦄💃🎎🪄⭐🎪💎'; MASK='👹👺🐲🐉🐉🐲'
D2={3:[[(.5,.75),(.28,.3),(.72,.3)],[(.5,.25),(.28,.7),(.72,.7)],[(.76,.22),(.5,.5),(.24,.78)]],4:[[(.28,.42),(.72,.42),(.28,.78),(.72,.78)]],5:[[(.68,.2),(.35,.5),(.68,.5),(.35,.8),(.68,.8)]],
 7:[[(.22,.28),(.5,.24),(.78,.2),(.36,.54),(.68,.54),(.36,.82),(.68,.82)],[(.5,.14),(.32,.38),(.68,.38),(.32,.62),(.68,.62),(.32,.86),(.68,.86)]],9:[[(.8,.16),(.52,.39),(.8,.39),(.24,.62),(.52,.62),(.8,.62),(.24,.85),(.52,.85),(.8,.85)]]}
B2={2:[[(.35,.62),(.65,.38)],[(.5,.28),(.5,.72)]],3:[[(.25,.65),(.5,.35),(.75,.65)]],4:[[(.5,.2,90),(.5,.8,90),(.2,.5),(.8,.5)],[(.22,.68),(.4,.4),(.6,.68),(.78,.4)],[(.38,.28),(.62,.28),(.25,.7),(.75,.7)]],5:[[(.5,.16,90),(.5,.84,90),(.18,.5),(.82,.5),(.5,.5,35)],[(.35,.3),(.65,.3),(.22,.72),(.5,.72),(.78,.72)],[(.5,.2),(.22,.4),(.78,.4),(.38,.75),(.62,.75)]],
 6:[[(.38,.22),(.62,.22),(.16,.5),(.84,.5),(.38,.78),(.62,.78)]],7:[[(.35,.2),(.65,.2),(.18,.5),(.5,.5),(.82,.5),(.35,.8),(.65,.8)],[(.3,.28),(.5,.28),(.7,.28),(.2,.74),(.4,.74),(.6,.74),(.8,.74)]],
 8:[[(.28,.2),(.5,.2),(.72,.2),(.16,.5),(.84,.5),(.28,.8),(.5,.8),(.72,.8)],[(x,y) for y in(.28,.74) for x in(.2,.4,.6,.8)],[(.5,.17),(.8,.17)]+[(x,y) for y in(.5,.83) for x in(.2,.5,.8)]],9:[[(.38,.2),(.62,.2),(.26,.5),(.5,.5),(.74,.5),(.14,.8),(.38,.8),(.62,.8),(.86,.8)]]}
BIRD2='🐦🦚🦜🦅🦆🦢🦉🦩🐓🐤🐔🐣🐥🕊🦃🐧🦤🪿'+'🦚🦚🦢🦩🦜'
def style2(r):
    s=style(r); n=r.randint(2,6); s['pal']=[jig(c,r,14) for c in r.sample(HUE,n)]; s['many']=r.random()<.65; s['body']=jig((247,246,243),r,7) if r.random()<.8 else s['body']
    P=s['pal']; s['sc']={k:r.choice(P) for k in 'kbdwFJO'}; s['trad']=r.random()<.35                # some keep red, green and blue
    if s['trad']: s['pal']=P=[s['red'],s['grn'],s['blu'],s['blk']][:r.randint(2,4)]; s['sc']={k:r.choice(P) for k in 'kbdwFJO'}
    s['num']=r.choice(LAT); s['ns']=r.uniform(.10,.27); s['ncol']=r.choice(['suit','suit','blk','one']); s['nc']=r.choice(P); s['corner']=r.choice([(.12,.11)]*5+[(.88,.11)]*2+[(.16,.2)]); s['wander']=r.random()<.18
    s['wan']=None if r.random()<.6 else r.choice('萬万'); s['kz']=r.uniform(.38,.62); s['kcol']=r.random()<.45
    s['frames']={k for k in('k','w','D','F','J','1b','b','d') if r.random()<(.4 if k not in 'bd' else .06)} if r.random()<.6 else set(); s['fk']=r.randrange(6); s['fr2']=r.randrange(6); s['fcol2']=r.choice(P); s['facc']=r.choice(P)
    s['dk']=r.choice(['old','old','petal','petal','clover','daisy','coin','emoji']); s['dem']=r.choice('🌸🌼🏵💮🌺🌻❄⭐🪙🍀'); s['branch']=r.random()<(.55 if s['dk'] in('petal','daisy','emoji') else .03); s['dl']={k:r.choice(v+[DP[k]]) for k,v in D2.items()}; s['drow']=r.random()<.6; s['dsz']=r.uniform(.8,1.1)
    s['bk']=r.choice(['old','leaf','leaf','leaf','knot','bar']); s['bl']={k:r.choice(v) for k,v in B2.items()}; s['boldlay']=r.random()<.35; s['bl2']=r.random()<.5
    s['w2']=r.choice(['let','let','let','both','both','cjk']); s['wfont']=r.choice(LAT); s['wfl']=r.choice(BLOOM) if r.random()<.6 else None; s['wmany']=r.random()<.5
    s['d2']=r.choice(['art','art','art+ch','ch','swap','swap']); s['dem2']=r.choice(MASK); s['rc']=jig(r.choice([(195,30,45),(214,30,105),(225,60,80)]),r,14); s['gc']=jig(r.choice([(20,130,75),(30,150,130),(90,150,110),(90,165,50)]),r,14)
    s['fb']=[r.choice(BLOOM if r.random()<.85 else WHO) for _ in range(8)]; s['fscroll']=r.random()<.35; s['fnum']=r.random()<.45; s['fch']=r.random()<.2
    s['j2']=[r.choice(JOK2) for _ in range(r.choice([1,1,2]))]; s['jf']=r.choice(LAT+['Lobster-Regular']*3); s['jw']=r.choice(['JOKER','JOKER','JOKER','Joker','Joker']); s['jp']=r.choices(['bot','top','arc','vert'],[60,20,12,8])[0]; s['vine']=r.random()<.15
    s['b1']=r.choice(BIRD2); s['bz']=r.uniform(.58,.84); s['brot']=r.choice([0,0,0,r.uniform(-25,25)]); s['bleaf']=r.random()<.4
    s['full']=r.random()<.25
    if r.random()<.08: s['corner']=(.5,.1)
    if r.random()<.38:   # colored tiles: the ink has to stand off the body, as a maker would make sure it does
        s['body']=jig(r.choice([(28,50,110),(95,52,32),(38,36,40),(40,150,70),(245,215,50),(245,170,185),(90,150,225),(200,185,230),(130,50,120),(60,160,160),(20,90,70),(230,120,80),(190,30,50),(250,200,160),(170,210,190)]),r,16)
        lum=lambda c: .3*c[0]+.59*c[1]+.11*c[2]; L=lum(s['body'])
        def off(c):
            c=tuple(c)
            for _ in range(12):
                if abs(lum(c)-L)>=62: break
                c=tuple(int(v+(255-v)*.25) for v in c) if L<135 else tuple(int(v*.78) for v in c)
            return c
        for k in('red','grn','blu','blk','nc','fcol2','facc','rc','gc'): s[k]=off(s[k])
        if L<90: s['blk']=r.choice([(245,243,235),(235,215,150),(225,225,230)])
        P=s['pal']=[off(c) for c in s['pal']]; s['sc']={k:off(c) for k,c in s['sc'].items()}
    s['dw']=r.choices(['','suit','name','DRAGON'],[68,16,12,4])[0]; s['wc']=r.random()<.35; s['tone']=r.random()<.2; s['arrow']=r.random()<.3   # words on dragons, a small character beside a wind letter, split colors
    return s
def bloom(im,s,x,y,R,c,c2,k):
    d=ImageDraw.Draw(im); e=lambda X,Y,q,**a: d.ellipse((X-q,Y-q,X+q,Y+q),**a)
    if k=='petal':
        for i in range(8): a=i*math.pi/4; e(x+R*.62*math.cos(a),y+R*.62*math.sin(a),R*.36,fill=c)
        e(x,y,R*.36,fill=c2)
    elif k=='daisy':
        for i in range(14): a=i*math.pi/7; d.line((x+R*.3*math.cos(a),y+R*.3*math.sin(a),x+R*math.cos(a),y+R*math.sin(a)),fill=c,width=max(2,int(R*.26)))
        e(x,y,R*.32,fill=c2)
    elif k=='clover':
        e(x,y,R,outline=c,width=max(2,int(R*.16)))
        for i in range(4): a=i*math.pi/2+math.pi/4; e(x+R*.4*math.cos(a),y+R*.4*math.sin(a),R*.33,fill=c)
        e(x,y,R*.14,fill=s['body'])
    elif k=='coin': e(x,y,R,fill=c); q=R*.36; d.polygon([(x,y-q*1.5),(x+q*1.5,y),(x,y+q*1.5),(x-q*1.5,y)],fill=s['body']); e(x,y,q*.6,fill=c2)
    else: glyph(im,s['dem'],'NotoEmoji-var',x,y,R*2,c)
def cane(im,s,x,y,L,T,c,r,lean=0):
    k=s['bk']; g=Image.new('L',(int(T*4)+6,int(L)+6),0); d=ImageDraw.Draw(g); X=g.width/2
    if k=='leaf':
        for a,b in((3,L*.48),(L*.52,L)): d.rounded_rectangle((X-T*.38,a,X+T*.38,b),T*.12,fill=255)
        for q in(3+T*.1,L*.5,L-T*.1): d.rounded_rectangle((X-T*.55,q-T*.16,X+T*.55,q+T*.16),T*.1,fill=255)
        for sd in r.choice([(1,),(-1,),(1,-1)]): q=L*r.choice([.36,.62]); d.polygon([(X+sd*T*.3,q),(X+sd*T*1.7,q-T*.75),(X+sd*T*.9,q+T*.1)],fill=255); d.polygon([(X+sd*T*.3,q),(X+sd*T*1.6,q+T*.45),(X+sd*T*.8,q-T*.15)],fill=255)
    elif k=='knot':
        lw=max(2,int(T*.22)); [d.ellipse((X-T*.3,a*L+3,X+T*.3,b*L),outline=255,width=lw) for a,b in((0,.3),(.7,1))]; [d.ellipse((X+dx*T-T*.32,L*.5+dy*T-T*.32,X+dx*T+T*.32,L*.5+dy*T+T*.32),outline=255,width=lw) for dx in(-.35,.35) for dy in(-.6,0,.6)]
    else: d.line((X,3,X,L),fill=255,width=max(2,int(T*.3))); [d.arc((X-T*.8,a,X+T*.8,a+T),0 if a<L/2 else 180,180 if a<L/2 else 360,fill=255,width=max(2,int(T*.25))) for a in(3,L-T)]; [d.line((X-T*.4,q*L,X+T*.4,q*L),fill=255,width=2) for q in(.35,.5,.65)]
    if lean: g=g.rotate(lean,expand=True,resample=Image.BILINEAR)
    im.paste(Image.new('RGB',g.size,c),(int(x-g.width/2),int(y-g.height/2)),g)
def frame(im,k,c,c2,r,m=.07):
    d=ImageDraw.Draw(im); a,b,x,y=w*m,h*m,w*(1-m),h*(1-m); lw=max(2,int(w*.018)); e=lambda X,Y,q,C: d.ellipse((X-q,Y-q,X+q,Y+q),fill=C)
    if k==0: d.rounded_rectangle((a,b,x,y),w*.1,outline=c,width=lw); d.rounded_rectangle((a+w*.04,b+w*.04,x-w*.04,y-w*.04),w*.07,outline=c2,width=max(1,lw//2))
    elif k==1:
        q=w*.12; d.line([(a+q,b),(x-q,b)],fill=c,width=lw); d.line([(a+q,y),(x-q,y)],fill=c,width=lw); d.line([(a,b+q),(a,y-q)],fill=c,width=lw); d.line([(x,b+q),(x,y-q)],fill=c,width=lw)
        for X,Y,s1,s2 in((a,b,1,1),(x,b,-1,1),(a,y,1,-1),(x,y,-1,-1)): d.line([(X,Y+s2*q),(X+s1*q*.5,Y+s2*q),(X+s1*q*.5,Y+s2*q*.5),(X+s1*q,Y+s2*q*.5),(X+s1*q,Y)],fill=c2,width=lw)
    elif k==2:   # leafy garland
        for i in range(11):
            f=i/10
            for X,Y in((a+(x-a)*f,b),(a+(x-a)*f,y),(a,b+(y-b)*f),(x,b+(y-b)*f)): t=r.uniform(0,3.14); q=w*.045; d.line((X-q*math.cos(t),Y-q*math.sin(t),X+q*math.cos(t),Y+q*math.sin(t)),fill=c,width=max(2,int(w*.025)))
        for X,Y in((w/2,b),(w/2,y),(a,h/2),(x,h/2)): e(X,Y,w*.05,c2)
    elif k==3:   # curls in the corners, sides open
        for X,Y,s1,s2 in((a,b,1,1),(x,b,-1,1),(a,y,1,-1),(x,y,-1,-1)):
            for q in(w*.1,w*.18,w*.26): d.arc((X+s1*w*.02-q,Y-q,X+s1*w*.02+q,Y+q),0,360,fill=None); d.arc((min(X,X+s1*2*q),min(Y,Y+s2*2*q),max(X,X+s1*2*q),max(Y,Y+s2*2*q)),{(1,1):180,(-1,1):270,(-1,-1):0,(1,-1):90}[(s1,s2)],{(1,1):270,(-1,1):360,(-1,-1):90,(1,-1):180}[(s1,s2)],fill=c if q<w*.2 else c2,width=lw)
            e(X+s1*w*.05,Y+s2*w*.05,w*.035,c2)
        e(a,h/2,w*.05,c2); e(x,h/2,w*.05,c2)
    elif k==4:   # vine at two corners
        for X,Y,s1,s2 in((a,y,1,-1),(x,b,-1,1)):
            d.line([(X+s1*w*.45,Y),(X+s1*w*.15,Y+s2*h*.06),(X,Y+s2*h*.45)],fill=c,width=lw)
            for f in(.15,.4,.65,.9): px,py=X+s1*w*.45*(1-f),Y+s2*h*.42*f; d.line((px,py,px+s1*w*.07,py+s2*h*.05),fill=c,width=lw*2)
            e(X+s1*w*.06,Y+s2*h*.05,w*.06,c2)
    else: d.rectangle((a,b,x,y),outline=c,width=lw*2)
def face2(code,s,r):
    im=Image.new('RGB',(w,h),s['body']); d=ImageDraw.Draw(im); P=s['pal']; sc=s['scale']; n=int(code[0]) if code[0].isdigit() else 0; su=code[-1] if n else None
    grp=su if n else 'w' if code in 'NEWS' else 'D' if code in 'RG' else code; fr=(grp in s['frames']) or(code=='1b' and '1b' in s['frames']); ins=.8 if fr else 1; sc*=ins
    if fr: frame(im,s['fk'],s['fcol2'] if s['many'] else s['sc'].get(grp,P[0]),s['facc'],r); d=ImageDraw.Draw(im)
    low=.04 if s['corner'][1]<.15 and n else 0; bx=lambda u,v:(w*(.5+(u-.5)*.8*sc),h*(.52+low+(v-.5)*.78*sc)); col=lambda g: r.choice(P) if s['many'] else s['sc'][g]
    if su=='k':
        ch='一二三四五六七八九'[n-1]; c=col('k') if s['kcol'] else s['sc']['k']
        if s['wan']: z=w*.46*sc; X,Y=bx(.54,.26); glyph(im,ch,s['cjk'],X,Y,z*.92,c); X,Y=bx(.54,.74); glyph(im,s['wan'],s['cjk'],X,Y,z,s['red'] if s['trad'] else s['facc'])
        else: glyph(im,s['five'] if n==5 else ch,s['cjk'],w*.53,h*.56,w*s['kz']*(1.15 if n<4 else 1)*sc,c)
    elif su=='d':
        L=[(.5,.5)] if n==1 else s['dl'].get(n,DP[n]) if n in D2 else DP[n]; R=w*.8*sc*s['dsz']*{1:.42,2:.23,3:.2,4:.185,5:.17,6:.165,7:.135,8:.135,9:.13}[n]; rc={}
        pts=[bx(*q) for q in L]
        if s['branch'] and n>1:
            b=(w*.52,h*.95); bc=jig((60,45,40),r) if r.random()<.6 else s['gc']; [d.line([b,((b[0]+X)/2,(b[1]+Y)/2+h*.04),(X,Y)],fill=bc,width=4) for X,Y in pts]
        for (u,v),(X,Y) in zip(L,pts):
            c=rc.setdefault(round(v,1),col('d')) if s['drow'] else s['sc']['d']
            if s['dk']=='old': s['_c']=c; dotmark(d,s,X,Y,R,'_c',n==1,r)
            else: bloom(im,s,X,Y,R,c,s['facc'] if s['facc']!=c else s['body'],s['dk']); d=ImageDraw.Draw(im)
    elif su=='b':
        if n==1:
            # a 1 and any bird at all: two or three colors, either way round, often with leaves, water or a branch
            g=s['b1']; X,Y=w*.52,h*.55; z=w*s['bz']*sc; o=s['bout']
            lay=lambda q: glyph(q[0],g,'NotoEmoji-var',X,Y,z,q[1],outline=o,rot=s['brot'])
            base=Image.new('RGB',(w,h),s['body']); lay((base,col('b'))); A=np.asarray(base).copy(); m=np.abs(A.astype(int)-np.array(s['body'])).sum(2)>30
            for q in range(r.choice([0,1,1,2])):
                t=r.uniform(0,6.28); yy,xx=np.mgrid[0:h,0:w]; f=(xx-X)*math.cos(t)+(yy-Y)*math.sin(t)>z*r.uniform(-.15,.25); A[m&f]=r.choice(P)
            if s['dflip']: A=A[:,::-1]; m=m[:,::-1]
            D=np.asarray(im).copy()
            if s['bleaf']:
                t=Image.fromarray(D); [glyph(t,r.choice('🌿🍃🌾🪷🌸🌊'),'NotoEmoji-var',w*r.uniform(.2,.85),h*r.choice([.82,.86,.35]),w*r.uniform(.2,.4),r.choice(P),rot=r.choice([0,0,30,-30,180])) for _ in range(r.randint(1,4))]; D=np.asarray(t).copy()
            D[m]=A[m]; im=Image.fromarray(D); d=ImageDraw.Draw(im)
        else:
            if s['boldlay'] and n!=8 and BP.get(n): rows=BP[n]; L=[((.5 if len(q)==1 else(.28,.72)[i] if len(q)==2 else(.18,.5,.82)[i]),(j+.5)/len(rows)) for j,q in enumerate(rows) for i in range(len(q))]
            else: L=s['bl'][n]
            ny=len({round(q[1],1) for q in L}); H2=h*.78*sc*(.46 if ny<=2 else .3); H2=H2*1.15 if n==2 else H2; T=w*(.13 if n<6 else .105)*sc; alt=[col('b'),r.choice(P)] if s['bl2'] else [s['sc']['b']]*2
            for i,q in enumerate(L):
                u,v=q[:2]; ang=q[2] if len(q)>2 else 0; X,Y=bx(u,v); c=alt[i%2]
                if s['bk']=='old': s['_c']=c; stick(im,s,X,Y,H2,T*1.2,'_c',ang)
                else: cane(im,s,X,Y,H2,T,c,r,ang)
    elif code in 'NEWS':
        c=r.choice(P) if s['wmany'] else s['sc']['w']; ch={'N':'北','E':'東','W':'西','S':'南'}[code]
        if s['w2']=='let': glyph(im,code,s['wfont'],w*.5,h*.52,w*.66*sc,c); 
        elif s['w2']=='both': up=r.random()<.5; glyph(im,ch,s['cjk'],w*.52,h*(.44 if s['dflip'] else .6),w*.56*sc,c); glyph(im,code,s['num'],w*(.5 if s['dflip'] else .2),h*(.82 if s['dflip'] else .17),w*.17,s['nc'])
        else: glyph(im,ch,s['cjk'],w*.5,h*.52,w*.7*sc,c)
        if s['wfl'] and s['w2']=='let': glyph(im,s['wfl'],'NotoEmoji-var',w*r.choice([.28,.72]),h*r.choice([.28,.74]),w*.2,r.choice(P))
    elif code in 'RG':
        c,o=(s['rc'],s['gc']) if code=='R' else(s['gc'],s['rc']); ch='中' if code=='R' else '發'; k=s['d2']
        if k=='ch': glyph(im,ch,s['cjk'],w*.5,h*(.5 if not s['dw'] else .58),w*.62*sc,c)
        else:
            X,Y=(w*.5,h*(.5 if not s['dw'] else .6)) if k!='art+ch' else(w*.5,h*(.44 if not s['dw'] else .52)); sc=sc*(.85 if s['dw'] else 1); glyph(im,s['dem2'],'NotoEmoji-var',X,Y,w*.8*sc,c,outline=s['dout'])
            if k=='art+ch': glyph(im,ch,s['cjk'],w*(.74 if code=='R' else .24),h*.82,w*.27,c)
            if k=='swap' or s['vine']:   # the other color takes the smaller share, and the pair swaps it
                A=np.asarray(im).copy(); m=np.abs(A.astype(int)-np.array(s['body'])).sum(2)>60; yy=np.arange(h)[:,None]*np.ones((1,w)); f=random.Random(hash(s['dem2'])%97+int(s['scale']*1e4)); ph=f.uniform(0,6); wl=f.uniform(h*.1,h*.3); st=np.sin(yy/wl*6.28+ph)>.45; A[m&st]=o; im=Image.fromarray(A)
                if s['vine']: [glyph(im,'🌿','NotoEmoji-var',w*u,h*v,w*.28,o,rot=q) for u,v,q in((.8,.25,0),(.2,.75,180))]
    elif code=='O':
        if s['fr2']==5 and r.random()<.3: pass
        else: frame(im,s['fr2'],s['sc']['O'],s['facc'],r,r.choice([.07,.1,.14]))
        if r.random()<.1: glyph(im,r.choice(['B','P','0']),s['num'],w*.5,h*.5,w*.25,s['facc'])
    elif code=='F':
        i=r.randrange(8); g=s['fb'][i]; c,c2=r.choice(P),r.choice(P); Y=h*(.5 if not s['fscroll'] else .4); glyph(im,g,'NotoEmoji-var',w*.5,Y,w*(.78 if not s['fscroll'] else .55)*sc,c,outline=s['fout'])
        if r.random()<.6: A=np.asarray(im).copy(); t=Image.new('RGB',(w,h),s['body']); glyph(t,g,'NotoEmoji-var',w*.5,Y,w*(.78 if not s['fscroll'] else .55)*sc,c2,outline=s['fout']); B=np.asarray(t); m=np.abs(B.astype(int)-np.array(s['body'])).sum(2)>30; m[:int(Y+h*r.uniform(-.05,.12))]=False; A[m]=B[m]; im=Image.fromarray(A)
        d=ImageDraw.Draw(im)
        if s['fscroll']:
            for q in range(6): X=w*r.uniform(.2,.8); z=w*r.uniform(.1,.25); d.arc((X-z,h*.58,X+z,h*.58+2*z*1.3),r.choice([90,180,270]),r.choice([360,400,450]),fill=c2,width=5); 
            for q in range(3): glyph(im,g,'NotoEmoji-var',w*r.uniform(.2,.8),h*r.uniform(.15,.6),w*.24,r.choice(P))
        elif r.random()<.4: [glyph(im,r.choice(['🌿','🍃',g]),'NotoEmoji-var',w*u,h*v,w*.3,c2,rot=r.choice([0,90,180])) for u,v in((.25,.75),(.75,.78))]
        if s['fnum']: glyph(im,str(i%4+1),s['num'],w*s['corner'][0],h*max(.1,s['corner'][1]),w*s['ns'],r.choice(P))
        if s['fch']: glyph(im,'春夏秋冬梅蘭菊竹'[i],s['cjk'],w*.84,h*.13,w*.2,r.choice(P))
    else:
        g=r.choice(s['j2']); c=r.choice(P); k=s['jp']; Y=h*{'bot':.42,'top':.6,'arc':.6,'vert':.5}[k]; X=w*(.6 if k=='vert' else .5); glyph(im,g,'NotoEmoji-var',X,Y,w*.66*sc,c,outline=s['jout'])
        if s['many']: t=Image.new('RGB',(w,h),s['body']); glyph(t,g,'NotoEmoji-var',X,Y,w*.66*sc,r.choice(P),outline=s['jout']); A=np.asarray(im).copy(); B=np.asarray(t); m=np.abs(B.astype(int)-np.array(s['body'])).sum(2)>30; m[:,:int(w*r.uniform(.35,.65))]=False; A[m]=B[m]; im=Image.fromarray(A)
        T=s['jw']; cw=r.choice(P) if s['many'] else s['nc']
        if k in('bot','top'): z=w*.22; b=font(s['jf'],z).getbbox(T); z*=min(1.5,w*r.uniform(.55,.78)/max(1,b[2]-b[0])); glyph(im,T,s['jf'],w*.5,h*(.84 if k=='bot' else .14+(.04 if fr else 0)),z,cw)
        elif k=='arc': [glyph(im,q,s['jf'],w*.5+w*.42*math.sin(math.radians((i-2)*23)),h*.55-w*.44*math.cos(math.radians((i-2)*23)),w*.14,cw,rot=-(i-2)*18) for i,q in enumerate(T.upper())]
        else: [glyph(im,q,s['jf'],w*.15,h*(.18+.16*i),w*.14,cw) for i,q in enumerate(T.upper())]
    if n:
        u,v=s['corner']; u,v=(r.choice([(.12,.11),(.88,.11),(.14,.3),(.5,.12),(.5,.5)]) if s['wander'] and su!='k' else(u,v)); c={'suit':s['sc'][su],'blk':s['blk'],'one':s['nc']}[s['ncol']]; glyph(im,str(n),s['num'],w*u,h*v,w*s['ns'],c)
    if s['dw'] and code in 'RGO' and not(code=='O' and s['dw']=='DRAGON'):
        T={'suit':{'R':'CRAK','G':'BAM','O':'DOT'},'name':{'R':'RED','G':'GREEN','O':'WHITE' if s['dflip'] else 'SOAP'}}.get(s['dw'],{}).get(code,'DRAGON'); z=w*.2; b=font(s['num'],z).getbbox(T); z*=min(1.2,w*.62/max(1,b[2]-b[0])); glyph(im,T,s['num'],w*.5,h*(.14 if code!='O' else .3),z,s['blk'] if s['ncol']=='blk' else s['nc'])
    if code in 'NEWS' and s['w2']=='let':
        if s['full']: T={'N':'NORTH','E':'EAST','W':'WEST','S':'SOUTH'}[code]; z=w*.17; b=font(s['num'],z).getbbox(T); z*=min(1.2,w*.6/max(1,b[2]-b[0])); glyph(im,T,s['num'],w*.5,h*.12,z,r.choice(P))
        elif s['wc']: glyph(im,{'N':'北','E':'東','W':'西','S':'南'}[code],s['cjk'],w*.17,h*.14,w*.2,s['blk'])
        if s['arrow'] and not s['full']: X,Y,q=w*.82,h*.14,w*.07; ImageDraw.Draw(im).polygon([(X+q*a,Y+q*b) for a,b in {'N':((0,-1),(1,1),(-1,1)),'S':((0,1),(1,-1),(-1,-1)),'E':((1,0),(-1,1),(-1,-1)),'W':((-1,0),(1,1),(1,-1))}[code]],fill=s['blk'])
        if s['tone']: A=np.asarray(im).copy(); m=np.abs(A.astype(int)-np.array(s['body'])).sum(2)>60; m[:int(h*.24)]=False; m[:,:w//2]=False; A[m]=s['facc']; im=Image.fromarray(A)
    return np.asarray(im.resize((W,H),Image.LANCZOS))
def one2(seed): r=random.Random(seed*31+7); s=style2(r); return np.stack([face2(c,s,r) for c in NAMES])
if __name__=='__main__':
    if sys.argv[1]=='sheet':
        n=int(sys.argv[2]); sd=int(sys.argv[4]) if len(sys.argv)>4 else 0; a=np.vstack([np.hstack(list(one2(sd+i))) for i in range(n)]); Image.fromarray(a).resize((a.shape[1]//2,a.shape[0]//2),Image.LANCZOS).save(sys.argv[3],quality=88)
    else:
        from multiprocessing import Pool
        n=int(sys.argv[1]); sd=int(sys.argv[3]) if len(sys.argv)>3 else 1000; os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])),exist_ok=True); out=np.lib.format.open_memmap(sys.argv[2]+'.npy','w+',np.uint8,(n,36,H,W,3))
        with Pool(6) as p:
            for i,a in enumerate(p.imap_unordered(one2,range(sd,sd+n),8)): out[i]=a
        out.flush(); print('sets',n)
