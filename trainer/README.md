# Trainer

The code that made the scanner's two models:

- **finder.onnx** finds the tiles in a 640 x 640 photo. A small detector on MobileNetV3-large that gives one score and one box per
  8 x 8 cell.
- **namer.onnx** names one tile from a 96 x 128 picture: 36 tile codes plus "not a tile", and a 1,024-number fingerprint the scanner
  uses to remember a set. MobileNetV3-small.

Both learn mostly from tile sets the code invents and draws itself, laid out on invented tables, bent and lit like phone photos.
Real pictures are a smaller part: faces cut from five Wikimedia Commons pictures and 1,600 photos from a Hong Kong-style set.

The commands below, in order, rebuild the models the scanner ships. Each script's first lines say what it does.

## Before you start

- Python 3.9 and the packages in `requirements.txt`: `python -m venv .venv && .venv/bin/pip install -r trainer/requirements.txt`
- About 16 GB free: the three invented-set files are 4.6 GB each, and the Hong Kong tile cut-outs 1.1 GB.
- The inputs in `get_data.md`: fonts, five Commons pictures, the MahjongVis clone.

Everything reads from and writes to `trainer/data/` unless you set `TILE_DATA` (inputs and intermediate files) or `TILE_OUT` (weights
and models, default `<TILE_DATA>/weights`). Run the commands from the repo root.

## The recipe

Times are from an Apple M2 Max (12 cores, 2026). The names `n3_strict` and `f2_strict` are the run names the live models were trained
under; any name works.

1. **Fetch the inputs** in `get_data.md`.

2. **Relabel the Hong Kong photos and pick the 1,600** (seconds):

   ```
   python trainer/prep.py hk
   ```

3. **Cut faces from the two Euro grids** (seconds):

   ```
   python trainer/prep.py faces
   ```

4. **Cut every real tile into arrays** (under a minute). Writes `data/namer/real.npz`, `hk_x.npy`, `hk_y.npy`, and
   `real_preview.jpg` to check by eye:

   ```
   python trainer/realcrops.py
   ```

5. **Draw 7,500 invented sets**, 2,500 of each kind (a few minutes each; 16 sets take about 2 seconds). The seeds matter:

   ```
   python trainer/facegen.py  2500 trainer/data/namer/invented
   python trainer/facegen2.py 2500 trainer/data/namer/invented2 5000
   python trainer/facegen3.py 2500 trainer/data/namer/invented3 5000
   ```

   To look before committing to the full run: `python trainer/facegen2.py sheet 4 look.jpg 5000`.

6. **Train the namer**, 14 passes (about 37 minutes, 2.5 a pass):

   ```
   python trainer/namer.py n3_strict 14
   ```

   Each pass prints how many invented sets it has never seen it names right, by kind. The live run ended at 99.2% traditional,
   97.6% modern and 93.4% number-only.

7. **Export the namer for the scanner**, with the fingerprint output (seconds):

   ```
   python trainer/export.py n3_strict
   ```

8. **Train the finder**, 14 passes (about 98 minutes, 7 a pass). It exports `f2_strict-640.onnx` itself when done. The live run's
   loss went from 1.55 to 0.185.

   ```
   python trainer/finder.py f2_strict 14
   ```

   `python trainer/finder.py sample look.jpg` draws 12 of its training scenes with their boxes, without training.

9. **Store the weights at half precision** (seconds):

   ```
   cd trainer/data/weights
   python ../../shrink.py n3_strict_scan.onnx n3_scan_half.onnx
   python ../../shrink.py f2_strict-640.onnx f2_half-640.onnx
   ```

10. **Store them as 8-bit numbers**, one scale per channel, with the math still in float (seconds). These are the release files:

    ```
    python ../../q8.py n3_scan_half.onnx namer.onnx
    python ../../q8.py f2_half-640.onnx finder.onnx
    ```

Steps 6 and 8 don't depend on each other and can run one after the other in either order. Both need steps 2 to 5.

## Training on something other than a Mac

`namer.py` and `finder.py` train on Apple's GPU through PyTorch's `mps` device, as written: `dev='mps'` in each file's last block.

- **NVIDIA:** change it to `dev='cuda'`.
- **No GPU:** `dev='cpu'`. It works, slowly.
- Both start 9 helper processes to draw pictures (`num_workers=9`). Set that near your machine's core count.
- If PyTorch stops on an operation the Mac GPU doesn't have, run with `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## How close a rerun comes

Steps 2 to 4 rebuild the live run's data exactly: checked against the original files byte for byte, along with a sample of the
training pictures both trainers draw from them. Steps 7, 9 and 10, run on the live weights, give the released files byte for byte.

A rerun from scratch won't give the same weights bit for bit, for reasons already in the original recipe:

- The three `facegen` scripts store sets in the order their worker processes finish, so set positions in each file differ per run. The
  namer keeps sets 2400 to 2499 of each file out of training as its check, so which sets those are changes too. Each seed's faces are
  the same every time.
- `facegen2.py` places the stripes on two-color dragons with Python's `hash()` of a string, which changes per process. In sets that use
  them, the red and green dragon faces differ between runs. `facegen3.py` inherits this. Setting `PYTHONHASHSEED=0` makes future runs
  repeatable but won't match the live one.
- Training on a GPU isn't bit-exact from run to run, and different versions of Pillow, OpenCV or the fonts draw slightly different pixels.

## Adding your own set

The namer can learn a set you have pictures of. Put one picture per tile in a folder, named `<code>__<anything>.png` (or `.jpg`), with
codes from this list:

```
1k-9k craks   1b-9b bams   1d-9d dots   N E W S winds   R G dragons   O soap   F flower   J joker
```

For example `5d__1.png`, `F__spring.png`, `J__a.png`. Then name the folder when you cut the real tiles, and train the namer again:

```
python trainer/realcrops.py path/to/my-set
python trainer/namer.py my_run 14
```

Its tiles join `real.npz` after everything else, so the finder, which reads only the first 86 faces, is unchanged. About 14% of the
namer's training pictures come from `real.npz`, spread across all of it, so a single set is a small push. Teaching the finder a new set
would mean drawing it into the invented scenes, which isn't built.

## Files

| File | What it does |
|---|---|
| `paths.py` | Where the data folder and the output folder are |
| `prep.py` | Relabels the Hong Kong photos and picks the 1,600; cuts faces from the Euro grids |
| `realcrops.py` | Cuts every real tile into the arrays the trainers read; takes your own sets too |
| `facegen.py` | Invented sets, traditional styles |
| `facegen2.py` | Invented sets, modern and boutique styles |
| `facegen3.py` | Invented sets where only the number or the word tells the tile apart |
| `tables.py` | Invented bare tables and racks, for teaching what isn't a tile |
| `namer.py` | Trains the namer |
| `export.py` | Exports the namer with its fingerprint output |
| `finder.py` | Trains and exports the finder |
| `shrink.py` | Stores weights at 16 bits |
| `q8.py` | Stores weights at 8 bits |
| `get_data.md` | Where every input comes from, and its license |
