# Builds the training folders from the downloaded sources (see get_data.md).   prep.py hk | faces
#   hk:    Jon Chan's Hong Kong-style photo set (via Andy8647/MahjongVis, labeled CC BY 4.0 by its uploader) relabeled to the 36 codes
#          the scanner uses, into <data>/hk36. Then the fixed 1,600 training photos (and 150 checking photos) the models learned
#          from, picked once with seed 7, linked into <data>/hk36s. Nothing is copied: both folders hold links to the originals.
#   faces: one picture per face cut from the two Euro grids on Wikimedia Commons (CC BY-SA 4.0), into <data>/faces/<set>/<code>__n.png
import sys, os, glob, random, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA as S
NAMES = '1k,2k,3k,4k,5k,6k,7k,8k,9k,1b,2b,3b,4b,5b,6b,7b,8b,9b,1d,2d,3d,4d,5d,6d,7d,8d,9d,N,E,W,S,R,G,O,F,J'.split(',')
HK = ['1B','1C','1D','1F','1S','2B','2C','2D','2F','2S','3B','3C','3D','3F','3S','4B','4C','4D','4F','4S','5B','5C','5D','6B','6C','6D','7B','7C','7D','8B','8C','8D','9B','9C','9D','EW','GD','NW','RD','SW','WD','WW']
def code(h):
    if h in ('EW', 'SW', 'WW', 'NW'): return h[0]
    if h in ('RD', 'GD'): return h[0]
    if h == 'WD': return 'O'
    if h[1] in 'FS': return 'F'
    return h[0] + {'B': 'b', 'C': 'k', 'D': 'd'}[h[1]]
if sys.argv[1] == 'hk':
    src = S + '/MahjongVis/YOLO'; out = S + '/hk36'
    for a, b in (('train', 'train'), ('valid', 'val'), ('test', 'test')):
        os.makedirs(f'{out}/images/{b}', exist_ok=True); os.makedirs(f'{out}/labels/{b}', exist_ok=True)
        for p in glob.glob(f'{src}/{a}/images/*'):
            stem = os.path.splitext(os.path.basename(p))[0]; d = f'{out}/images/{b}/{os.path.basename(p)}'
            if not os.path.exists(d): os.symlink(os.path.abspath(p), d)
            L = [l.split() for l in open(f'{src}/{a}/labels/{stem}.txt') if l.strip()]
            open(f'{out}/labels/{b}/{stem}.txt', 'w').write(''.join(f'{NAMES.index(code(HK[int(l[0])]))} {" ".join(l[1:5])}\n' for l in L))
    print('hk36 written')
    # the fixed half: 1,600 of the 3,150 training photos, then 150 of the 370 checking photos, from one shuffle stream
    r = random.Random(7); small = S + '/hk36s'
    for b, k in (('train', 1600), ('val', 150)):
        fs = sorted(f for f in os.listdir(f'{out}/images/{b}') if not f.startswith('.')); r.shuffle(fs)
        os.makedirs(f'{small}/images/{b}', exist_ok=True); os.makedirs(f'{small}/labels/{b}', exist_ok=True)
        for f in fs[:k]:
            stem = os.path.splitext(f)[0]
            for a, d in ((os.path.realpath(f'{out}/images/{b}/{f}'), f'{small}/images/{b}/{f}'), (f'{out}/labels/{b}/{stem}.txt', f'{small}/labels/{b}/{stem}.txt')):
                if not os.path.exists(d): os.symlink(a, d)
    print('hk36s written', len(os.listdir(small + '/images/train')))
else:
    rows = [[f'{n}d' for n in range(1, 10)], [f'{n}b' for n in range(1, 10)], [f'{n}k' for n in range(1, 10)], ['E', 'S', 'W', 'N', 'R', 'G', 'O', None, None], ['F'] * 8 + ['J']]
    for name, f in (('eu1', 'Mahjong_eg_Euro.jpg'), ('eu2', 'Mahjong_eg_Euro_A.jpg')):
        im = cv2.imread(f'{S}/commons/{f}'); H, W = im.shape[:2]; ch, cw = H / 5, W / 9; os.makedirs(f'{S}/faces/{name}', exist_ok=True)
        for r in range(5):
            for c in range(9):
                if rows[r][c] is None: continue
                y1, y2, x1, x2 = int(r * ch + ch * 0.012), int((r + 1) * ch - ch * 0.012), int(c * cw + cw * 0.015), int((c + 1) * cw - cw * 0.015)
                cv2.imwrite(f'{S}/faces/{name}/{rows[r][c]}__{r}{c}.png', im[y1:y2, x1:x2])
        print(name, len(os.listdir(f'{S}/faces/{name}')))
