# American mahjong tile scanner

Take a photo of an American mahjong rack and this names the tiles. It runs in the browser on the phone that took the
photo, and the photo goes nowhere. Show it a set once, or fix a few of its blanks, and it learns that set's art.

Try it at [stalefishlabs.com/use/tile-scanner](https://stalefishlabs.com/use/tile-scanner/).

We built it for Wise Joker, a game that teaches American mahjong. A teacher has to see your hand, and a photo is the
easiest way to show it. We couldn't find a tile reader for American sets, with their jokers and flowers and every
maker's own dragons, so we trained one small enough for a phone.

## What's here

| | |
|---|---|
| `src/reader.js` | The reader: finds the tiles, names them, remembers a set. An ES module, MIT. |
| `models/v1/manifest.json` | Model version 1: which files, their sizes and checksums. The models themselves are attached to the GitHub release. |
| `trainer/` | Everything that made the models, from drawing invented tile sets to the 8-bit export. |
| `score/score.html` | The scorecard: the reader against your own labeled rack photos. |
| `example/` | A bare page that reads one photo. |
| `MODEL_CARD.md` | What the models read, how well, what they learned from, and their license. |

## Use it

```bash
npm install github:stalefishlabs/american-mahjong-tile-scanner#v1.0.1 onnxruntime-web
```

Copy `onnxruntime-web`'s `dist/*.wasm` files and the model files from the
[v1.0.1 release](https://github.com/stalefishlabs/american-mahjong-tile-scanner/releases/tag/v1.0.1) (`finder.onnx`,
`namer.onnx`, and `manifest.json`) to wherever your app serves static files. Then:

```js
import * as ort from 'onnxruntime-web';
import { createReader, loadModels } from 'american-mahjong-tile-scanner';

ort.env.wasm.wasmPaths = '/ort/';
const reader = await createReader({ ort, ...(await loadModels('/models/v1/', { cache: 'tile-scanner' })) });

const { tiles } = await reader.read(photo, memory);   // photo: an <img>, ImageBitmap or canvas
// tiles[i].code is a name like '5d', 'N' or 'J', or null where it isn't sure. tiles[i].guess is its best guess anyway.
```

Codes: `1k`–`9k` craks, `1b`–`9b` bams, `1d`–`9d` dots, `N` `E` `W` `S` winds, `R` `G` `O` dragons (red, green, white),
`F` flower, `J` joker.

**Teaching it a set.** After the player fixes a read, `reader.learn(memory, tiles)` adds the checked tiles to that set's
memory, and the next read uses it. `reader.readSet(photo)` reads a photo of a whole set laid out in rows (craks, bams,
dots, then N E W S R G O, with flowers and jokers below), so one photo teaches all of it.

**Keeping a set across model updates.** A memory is fingerprints from one model version, and a new model can't use
them. Keep small pictures as well: `reader.trim(reader.snapshot(read.im, tiles))` gives a few per tile, about 230 KB
for a whole set as JPEGs. After an update, `await reader.relearn(pictures)` rebuilds the memory. On our test set, a
memory rebuilt this way reads exactly as well as the original.

Pin the version you use. A new model changes what your players see, so take it on purpose, after scoring it on your
own photos.

## Score it on your photos

Put rack photos in a folder with a `labels.json` (file name → tiles left to right, or `{"tiles": [...]}` in any order),
serve the repo over http, and open
`score/score.html?racks=<folder>&set=<whole-set photo>&models=../models/v1/&mode=taught` (or `cold`, or `relearned`).

## Train it

`trainer/README.md` has the steps, and `trainer/get_data.md` says where each input comes from. Training runs on an
Apple-silicon Mac as written.

## Help it read more sets

The best help is tiles from sets it hasn't seen. Scan your rack at
[stalefishlabs.com/use/tile-scanner](https://stalefishlabs.com/use/tile-scanner/), fix its blanks, and tap
"Help it learn my set". It sends the cut-out tiles and their names, never the photo. Misreads and bugs are welcome as
issues here, ideally with the tile pictures.

## License

Code: MIT (`LICENSE`). Model weights: CC BY-SA 4.0, with the credits in `MODEL_CARD.md`.
