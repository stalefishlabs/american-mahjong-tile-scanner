# Model card: American mahjong tile scanner, model version 1

Two small networks that read a photo of an American mahjong rack on the phone that took it.

- **Finder:** where the tiles are. A MobileNetV3-large backbone with a small feature pyramid; one score and one box for each
  cell of an 80 × 80 grid over a 640 × 640 picture. 2.9 million weights.
- **Namer:** what one tile is. MobileNetV3-small; a 96 × 128 tile picture in, 36 tile codes plus "not a tile" out, and a
  1024-number fingerprint the reader uses to recognize tiles from a set it has been shown. 1.5 million weights.

Both are ONNX files with 8-bit weights (one scale per output channel). The math runs at full precision. Together they're 4.7 MB.
They run with the standard `onnxruntime-web` build.

## What it reads

American sets: craks, bams and dots 1 to 9, the four winds, the three dragons, flowers and jokers, which comes to 36
kinds. It doesn't know riichi or Hong Kong sets, which have no jokers and draw their flowers differently. The finder
will often box their tiles, but the namer can't name them reliably.

## How well

Scored on one set the models never saw in training: 21 photos of real racks, 13 tiles each, 273 tiles in all, taken on a phone at
a kitchen table. The scorecard is `score/score.html`. The photos aren't released.

| | Tiles named right | Named wrong | Left blank | Racks all right |
|---|---|---|---|---|
| Set never seen | 247 | 3 | 27 | 5 of 21 |
| Shown the whole set once | 270 | 0 | 6 | 18 of 21 |
| Shown once, rebuilt from kept pictures only | 270 | 0 | 6 | 18 of 21 |

About 1.2 seconds a photo in a Chromium browser on an Apple-silicon Mac. Phones are slower. When the reader isn't sure, it leaves a
tile blank instead of guessing. On a set it hasn't seen, nearly every blank is a picture tile (a dragon, flower or joker),
since those are the tiles each maker draws in its own way. Number tiles and winds are rarely the problem.

**One held-out set is thin evidence.** The bar for calling this version good is two more sets it has never seen, three
racks each, with at most one tile named wrong.

## What it learned from

| Source | Used by | License | Credit |
|---|---|---|---|
| 7,500 invented tile sets drawn by `trainer/facegen*.py` (270,000 faces) | both | ours (MIT, with the code) | none |
| 36 fonts used to draw them | both | SIL Open Font License 1.1 | see `trainer/get_data.md` |
| Backgrounds and clutter drawn by `trainer/tables.py` and `trainer/finder.py` | finder | ours | none |
| Tile pictures from Wikimedia Commons: `Mahjong eg Euro.jpg`, `Mahjong eg Euro A.jpg`, `Western mahjong tiles eg.jpg`, `American Mahjong flowers.jpg` (first 8 faces) | namer; the Euro grids also the finder | CC BY-SA 4.0 | Cangjie6 |
| `1923-Mah-Jongg-tiles.jpg`, Wikimedia Commons (42 faces) | namer | CC BY-SA 4.0 | Albertomos |
| "Mahjong" photo set by Jon Chan on Roboflow Universe (`jon-chan-gnsoa/mahjong-baq4s`): 1,600 photos, 22,211 tiles, relabeled to the 36 codes | both | CC BY 4.0 as the uploader states it | Jon Chan |
| ImageNet starting weights from torchvision (`mobilenet_v3_large` IMAGENET1K_V2, `mobilenet_v3_small` IMAGENET1K_V1) | both | torchvision BSD-3; ImageNet's own terms | torchvision |

**About the Roboflow set.** It's the only real photographs the finder has learned from. Its license is the uploader's
label on the set as a whole, and many of its pictures look collected from the web: 261 have Facebook-style file names,
126 are screenshots, and some look like shop banners. They aren't redistributed here, and nothing in this repo contains them.
Tiles that people send through the scanner at stalefishlabs.com will add real photos to later versions. Those pictures
stay private too.

## License of the weights

**CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/). Some of the training pictures are CC BY-SA, and it's
unsettled whether share-alike reaches a model trained on them. This takes the cautious reading. Anyone can use the
models, in any app, commercial or not, with credit. If you change the weights and share them, share them under the same
terms. The code that runs them is MIT (`LICENSE`).

Credit line: *American mahjong tile scanner by Stalefish Labs, trained on invented tile sets drawn with SIL OFL fonts;
tile pictures from Wikimedia Commons by Cangjie6 and Albertomos (CC BY-SA 4.0); and Jon Chan's "Mahjong" photo set on
Roboflow Universe (CC BY 4.0). Starting weights from torchvision's ImageNet models.*

## Known limits

- It has been scored on one real set. Sets with unusual art may leave many tiles blank until the reader is shown them.
- Photos taken from far off, in dim light or with tiles lying flat on the rail are harder. The reader takes a second, closer
  look when tiles seem to be missing.
- It won't name more of a tile than a set has (four of most, eight flowers, ten jokers), but it doesn't check whether a
  hand is legal.
- Scored in a Chromium browser on a Mac. Not yet scored on phones, and not yet tried on Android at all.
