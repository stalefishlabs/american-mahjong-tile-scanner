# Getting the training inputs

None of these files are in this repo. Fonts, photos and the pictures cut from them belong to their makers and are licensed
separately, so each one is fetched from its source into the data folder: `trainer/data/` by default, or wherever `TILE_DATA`
points. `trainer/.gitignore` keeps that folder out of git.

When everything below is in place, the folder looks like this before any script runs:

```
data/
  fonts/        29 .ttf files (36 in the original folder; 7 are never used)
  commons/      5 pictures from Wikimedia Commons
  MahjongVis/   a clone of Andy8647/MahjongVis, for the Hong Kong photo set
```

The scripts then add `hk36/`, `hk36s/`, `faces/`, `namer/` and `weights/`.

The ImageNet starting weights for the two networks (torchvision's `mobilenet_v3_small` IMAGENET1K_V1 and `mobilenet_v3_large`
IMAGENET1K_V2) download by themselves the first time `namer.py` or `finder.py` runs, into torch's cache folder. torchvision's code is
BSD-3; ImageNet's own terms cover the pictures those weights were trained on.

## 1. Fonts

The invented tile sets (`facegen.py`, `facegen2.py`, `facegen3.py`) are drawn with these fonts. All are Google Fonts families, at
[fonts.google.com](https://fonts.google.com) or in [github.com/google/fonts](https://github.com/google/fonts) under `ofl/`. Every
one says in its own license field (name table ID 13) that it is under the SIL Open Font License, Version 1.1; the URL in ID 14 is
`scripts.sil.org/OFL` or `openfontlicense.org`. The OFL allows using the fonts to draw pictures, and the pictures aren't bound by it.

Save each as the file name in the first column. Google ships variable fonts with names like `Baloo2[wght].ttf`; rename those to the
`-var.ttf` name shown. For variable fonts the code asks for weight 700.

The version column is what the live models were drawn with, read from name table ID 5. A different version can draw slightly
different shapes, which changes the invented sets a little and the trained models with them.

| File | Family | Version | Used |
|---|---|---|---|
| AbrilFatface-Regular.ttf | Abril Fatface | 1.001 | yes |
| AlfaSlabOne-Regular.ttf | Alfa Slab One | 2.000 | yes |
| ArchivoBlack-Regular.ttf | Archivo Black | 1.006 | yes |
| Baloo2-var.ttf | Baloo 2 (variable, wght) | 1.700 | yes |
| BebasNeue-Regular.ttf | Bebas Neue | 2.000 | yes |
| Bungee-Regular.ttf | Bungee | 2.000 | yes |
| ChocolateClassicalSans-Regular.ttf | Chocolate Classical Sans | 1.005 | yes |
| Cinzel-var.ttf | Cinzel (variable, wght) | 2.000 | yes |
| CourierPrime-Bold.ttf | Courier Prime, Bold | 3.018 | yes |
| DotGothic16-Regular.ttf | DotGothic16 | 1.100 | yes |
| KaiseiOpti-Bold.ttf | Kaisei Opti, Bold | 5.003 | yes |
| LXGWWenKaiTC-Bold.ttf | LXGW WenKai TC, Bold | 1.330 | yes |
| LibreBaskerville-var.ttf | Libre Baskerville (variable, wght) | 2.005 | yes |
| Limelight-Regular.ttf | Limelight | 1.002 | yes |
| LiuJianMaoCao-Regular.ttf | Liu Jian Mao Cao | 1.003 | no |
| Lobster-Regular.ttf | Lobster | 2.100 | yes |
| LongCang-Regular.ttf | Long Cang | 2.001 | no |
| MaShanZheng-Regular.ttf | Ma Shan Zheng | 2.003 | no |
| NotoEmoji-var.ttf | Noto Emoji (variable, wght) | 3.002 | yes |
| NotoSansSC-var.ttf | Noto Sans SC (variable, wght) | 2.004 | yes |
| NotoSansSymbols2-Regular.ttf | Noto Sans Symbols 2 | 2.008 | no |
| NotoSerifHK-var.ttf | Noto Serif HK (variable, wght) | 2.003 | yes |
| Oswald-var.ttf | Oswald (variable, wght) | 4.103 | yes |
| PlayfairDisplay-var.ttf | Playfair Display (variable, wght) | 1.203 | yes |
| PoiretOne-Regular.ttf | Poiret One | 1.101 | yes |
| PottaOne-Regular.ttf | Potta One | 1.000 | yes |
| ReggaeOne-Regular.ttf | Reggae One | 1.100 | yes |
| Righteous-Regular.ttf | Righteous | 1.000 | yes |
| RocknRollOne-Regular.ttf | RocknRoll One | 1.100 | yes |
| Rye-Regular.ttf | Rye | 1.001 | yes |
| YujiBoku-Regular.ttf | Yuji Boku | 3.002 | yes |
| YujiSyuku-Regular.ttf | Yuji Syuku | 3.002 | yes |
| ZCOOLKuaiLe-Regular.ttf | ZCOOL KuaiLe | 2.001 | no |
| ZCOOLQingKeHuangYou-Regular.ttf | ZCOOL QingKe HuangYou | 1.000 | yes |
| ZCOOLXiaoWei-Regular.ttf | ZCOOL XiaoWei | 1.000 | no |
| ZhiMangXing-Regular.ttf | Zhi Mang Xing | 2.001 | no |

"No" means the font sat in the original folder but no script names it, so it never drew anything. You can skip those seven.

## 2. Wikimedia Commons pictures

Five pictures, all CC BY-SA 4.0. Save each into `data/commons/` under the name in the first column. Download the original file from
its page ("Original file"), except the 1923 set, which was used at 1,280 pixels wide.

| Save as | Commons page | Author | Size used | What the scripts take from it |
|---|---|---|---|---|
| Mahjong_eg_Euro.jpg | [File:Mahjong eg Euro.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_Euro.jpg) | Cangjie6 | 2811 x 2109 | 43 faces (`prep.py faces`, set eu1) |
| Mahjong_eg_Euro_A.jpg | [File:Mahjong eg Euro A.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_Euro_A.jpg) | Cangjie6 | 2811 x 2109 | 43 faces (eu2) |
| Western_mahjong_tiles_eg.jpg | [File:Western mahjong tiles eg.jpg](https://commons.wikimedia.org/wiki/File:Western_mahjong_tiles_eg.jpg) | Cangjie6 | 2309 x 3096 | 16 faces (`realcrops.py`) |
| American_Mahjong_flowers.jpg | [File:American Mahjong flowers.jpg](https://commons.wikimedia.org/wiki/File:American_Mahjong_flowers.jpg) | Cangjie6 | 2304 x 3412 | the upper eight flowers |
| 1923-Mah-Jongg-tiles.jpg | [File:1923-Mah-Jongg-tiles.jpg](https://commons.wikimedia.org/wiki/File:1923-Mah-Jongg-tiles.jpg) | Albertomos | 1280 x 1306 | 42 faces of a 1923 bamboo set |

For the 1923 picture, `https://commons.wikimedia.org/wiki/Special:FilePath/1923-Mah-Jongg-tiles.jpg?width=1280` gives the 1,280-pixel
copy. The cuts are placed by fractions of the picture, so another size still works, but the shrunk faces won't match the live run's
pixel for pixel.

To check you have the same files the live models used (SHA-256):

```
23079eb7e99e001e7f0304ed666ae274bc55575f8ed56198f0d704c655e94ff1  Mahjong_eg_Euro.jpg
0176f2efec603860101392327cb2a4eeb802a1de272ea6f4985c49d895335da8  Mahjong_eg_Euro_A.jpg
445f3fefa6c5f02f7ec4ab7896efd0d56b6e8931bb7c5b67cf61259e48970e3d  Western_mahjong_tiles_eg.jpg
e15d0999022ae78ed160289610684b261006d237d2b97ef11d3ed10aa8738119  American_Mahjong_flowers.jpg
ad92c8c42a55abe5c7cc7407990c6e75dc97132e4432175c904954fb518d7695  1923-Mah-Jongg-tiles.jpg
```

Credit, as the license asks: tile pictures from Wikimedia Commons by Cangjie6 and Albertomos, CC BY-SA 4.0.

Two more Commons grids by Cangjie6, `Mahjong eg USA.jpg` and `Mahjong eg USA A.jpg`, and the lower eight flowers of
`American Mahjong flowers.jpg`, were held out of the live models on purpose, to keep a test set of that design honest. The scripts here
don't use them.

## 3. The Hong Kong photo set

Jon Chan's "Mahjong" set on Roboflow Universe, `jon-chan-gnsoa/mahjong-baq4s`
([universe.roboflow.com/jon-chan-gnsoa/mahjong-baq4s](https://universe.roboflow.com/jon-chan-gnsoa/mahjong-baq4s)): photos of
Hong Kong-style tiles with a box and one of 42 names on every tile. The uploader labels it CC BY 4.0.

The live models used the copy inside the GitHub repo
[Andy8647/MahjongVis](https://github.com/Andy8647/MahjongVis) (its code is MIT), at commit `983491f30e88be28863c3df7edcd2e7a55fab105`:

```
git clone https://github.com/Andy8647/MahjongVis trainer/data/MahjongVis
git -C trainer/data/MahjongVis checkout 983491f30e88be28863c3df7edcd2e7a55fab105
```

`prep.py hk` reads `MahjongVis/YOLO/{train,valid,test}` (3,150, 370 and 193 photos), renames the 42 classes to the scanner's 36 codes,
and picks the same 1,600 training photos the live models learned from.

**It isn't redistributed here, and you should know what's in it.** The CC BY 4.0 label is the uploader's, and many of the photos look
collected from the web rather than taken by the uploader: of the 1,600 used, 261 have Facebook-style file names, 126 are screenshots,
and others are named like shop banners or blog pictures. The models learned from them; the photos can't be recovered from the weights,
but they aren't ours to share, and they aren't part of any release.

Credit: Jon Chan's "Mahjong" photo set on Roboflow Universe (CC BY 4.0), via Andy8647/MahjongVis.
