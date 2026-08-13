# Data-capture guide: the `small_toy` hard-avoid class

The curated Open Images pull covers most of the taxonomy, but one class is worth
capturing yourself: **`small_toy`** — a small *hard* toy such as a building block
(LEGO), a toy car, a small action figure, or a marble. It is the clean, relatable
object to demo with (hold one up to the camera), and it makes a sharper point than
a generic "toy":

> A large soft toy — a teddy bear, a ball — you simply steer around. A small hard
> toy is small enough to be **ingested and jam the brush roll, or get damaged**, so
> it earns the `hard_avoid` tier (stop / reverse / wide berth). Same everyday
> category, different policy driven by ingestion risk.

Why capture your own rather than pull it from a dataset: open datasets have "Toy"
as a broad, mostly *eye-level, well-lit* label. Your robot sees small objects from
a **low, floor-level angle**, often motion-blurred, under house lighting, against
carpet and hardwood. A few hundred images that match *your* camera geometry beat
thousands of mismatched web images. This is the long-tail/domain-gap point.

---

## 1. How many, and how varied

Target **~250–400 labeled images** to start (enough to show real signal; you can
grow later). Variety matters far more than raw count — deliberately spread across:

- **Floor surface:** hardwood, tile, low carpet, a patterned rug, a dark floor.
- **Lighting:** bright daylight, warm lamp light, dim evening, mixed shadows.
- **Distance:** from right in front of the lens out to ~1.5 m.
- **Angle / pose:** the toy upright, on its side, partly under a couch lip.
- **Occlusion:** partly hidden behind a chair leg or another object.
- **Clutter & negatives:** include frames with a shoe/cord/pet nearby, and
  **~10–15% "background" frames with no toy at all** — these teach the model not
  to hallucinate the class on empty floor.
- **Instances:** 2–3 different physical toys (colors/shapes), a few frames with
  more than one in view.

Rule of thumb: if every image looks the same, the model learns the room, not the
object.

---

## 2. Capture protocol (robot's-eye view)

The single most important thing: **shoot from the robot's viewpoint**, not
standing over it. Put the phone/webcam ~6–10 cm off the floor, tilted slightly
down, and move it along the floor toward each toy.

- Easiest: take a few short **videos** crawling the camera toward the toy across
  each surface/lighting combo, then sample frames (below). Video gives you natural
  motion blur and distance variation for free.
- Keep the toy roughly in the lower/near-field of the frame for some shots (that's
  where the controller's near-field band lives) and farther up for others.
- If you can, capture with the **same camera you'll demo with** so the geometry
  matches.

Sample frames from videos (1 frame every ~0.4 s keeps them diverse, not near-dupes):

```bash
mkdir -p raw/small_toy
# one command per clip; -vf fps=2.5 => ~2.5 frames/sec
ffmpeg -i clip1.mp4 -vf fps=2.5 raw/small_toy/clip1_%03d.jpg
ffmpeg -i clip2.mp4 -vf fps=2.5 raw/small_toy/clip2_%03d.jpg
```

Then cull obvious near-duplicates and blurry throwaways by eye.

---

## 3. Labeling

Draw one tight bounding box per visible toy, class label `small_toy`. Any of
these export YOLO format directly:

- **Roboflow** (browser, fastest for a few hundred images; auto-exports YOLO + a
  `data.yaml`).
- **CVAT** (browser/self-host, good for sampling from video directly).
- **LabelImg** (local desktop app, dead simple): set format to "YOLO".

YOLO label format — one `.txt` per image, one line per box, **normalized**:

```
<class_id> <x_center> <y_center> <width> <height>
# e.g.  7 0.512 0.804 0.090 0.115
```

`class_id` must match the index of `small_toy` in your dataset's class list (see
step 4). Boxes should be **tight** — sloppy boxes on a small object hurt a small
model most.

Labeling tips that matter for a tiny object: box the toy, not its shadow; if it's
half-occluded, box only the visible part; be consistent about whether tiny
fragments (a single stray block) count — decide once and stick to it.

---

## 4. Merge into the training set

`src/data/prepare_dataset.py` produces `datasets/floor/` with `images/{train,val}`,
`labels/{train,val}`, and a `dataset.yaml` listing class names in order. To add
`small_toy`:

1. **Append the class** so its id is stable. Open `datasets/floor/dataset.yaml`
   and add `small_toy` as the **last** name (highest index) — appending, not
   inserting, means existing labels keep their ids:

   ```yaml
   names:
     0: cord
     1: shoe
     2: sock
     3: pet_bowl
     4: toy
     5: pet
     6: small_toy      # <- appended; use THIS index in your .txt files
   ```

2. **Split ~85/15** and copy files in, keeping image/label basenames identical:

   ```
   datasets/floor/images/train/small_toy_0001.jpg
   datasets/floor/labels/train/small_toy_0001.txt   # class_id = 6
   datasets/floor/images/val/small_toy_0200.jpg
   datasets/floor/labels/val/small_toy_0200.txt
   ```

   A tiny helper (adjust the split fraction) if you don't want to sort by hand:

   ```bash
   python - <<'PY'
   import glob, os, shutil, random
   random.seed(0)
   imgs = sorted(glob.glob("raw/small_toy/*.jpg"))
   for i, img in enumerate(imgs):
       split = "val" if i % 7 == 0 else "train"          # ~1/7 to val
       base = os.path.splitext(os.path.basename(img))[0]
       lbl = os.path.join("raw/small_toy", base + ".txt")
       shutil.copy(img, f"datasets/floor/images/{split}/{base}.jpg")
       if os.path.exists(lbl):
           shutil.copy(lbl, f"datasets/floor/labels/{split}/{base}.txt")
   print("copied", len(imgs), "images")
   PY
   ```

3. **Watch class balance.** If `small_toy` has far fewer images than the pulled
   classes, either cap the others in `prepare_dataset.py --max-per-class` or
   oversample `small_toy` (duplicate-with-augment). Training aug (mosaic, scale,
   flip) is already on in `src/train/train.py`.

---

## 5. Retrain, then check the *right* metric

```bash
python src/train/train.py --data datasets/floor/dataset.yaml --epochs 60
python src/eval/benchmark.py \
    --weights runs/detect/floor_obstacles/weights/best.pt \
    --data datasets/floor/dataset.yaml
```

For a hard-avoid class, **recall on `small_toy` is the number that matters**, not
overall mAP — a missed small toy is the failure the policy exists to prevent.
`benchmark.py` prints per-class mAP50; if `small_toy` recall lags, add more
images of the conditions where it misses (usually dim light or heavy occlusion),
not just more images in general.

No control-logic changes are needed: `small_toy` is already in the controller's
`hard_avoid` tier and in `configs/obstacles.yaml`. Once the weights exist, the
live demo picks it up automatically:

```bash
python src/infer/live_demo.py --weights runs/detect/floor_obstacles/weights/best.pt
# hold up a LEGO brick near the floor -> STOP / REVERSE, wide berth
```

---

## 6. A minimal data-collection pass

For a quick validation dataset:

1. One toy, ~80 quick photos across 2 floors and 2 lighting conditions + ~15 empty-floor frames.
2. Label in Roboflow (15 min), export YOLO.
3. Append class, drop files in, retrain for 30–40 epochs.
4. Confirm it fires in `live_demo.py`, record a 20-second clip.

Record the achieved recall and use targeted collection to close gaps rather than
relying on a broad pretrained metric.
