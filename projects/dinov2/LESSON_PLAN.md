# Eodino — A Beginner's Lesson Plan

> **⚠️ Partly out of date (2026-12-05).** Evaluation changed from "split each scene's patches into
> train / test, with an `mlp` / `logreg` / `kmeans` head and k-fold CV" to **leave-one-scene-out
> with the road decoder only**, over the 13 road benchmarks. The retired code is in
> [`Old/`](Old/). Lessons **0, 1, 2, 3, 4, 5, 6, 9 and 10c** still apply. These still describe the
> RETIRED design and have not been rewritten: **Lesson 4b Steps 2-3** (per-patch labels, split, CV
> folds), **Lesson 7** (the `--labels` / `--head` / `--split` options and the scoring step), **Lesson 8**
> (the three heads and `evaluate_folds`), **10a-10b** (the old 7-scene list; the workbook is now one
> row per validation scene plus a MEAN row) and **10d-10e** (`run_benchmark.sh` options, tests). For the
> current design read [README.md](README.md), [src/eodino/README.md](src/eodino/README.md) and the
> docstrings of `road_decoder.py` and `scripts/infer.py`.

> **Who this is for:** you, reading your own project with fresh eyes, treating
> yourself as a beginner. We ignore `import` lines (they just pull in tools) and
> focus on **what each file does, how it's run, and how the files talk to each
> other.**
>
> **How the lessons are ordered:** we start with the simplest file you can run and
> build up. Each lesson is a little more detailed than the last. By Lesson 9 you'll
> be reading the hardest file in the repo (a program that re-launches itself) and it
> will make sense; Lesson 10 then shows how everything is run as one experiment.

---

## Lesson 0 — Orientation: the two kinds of files

Every file in this project is one of two things. Getting this distinction is 80% of
understanding the whole repo.

### Scripts — files you *run*

A **script** is a file you type a command to run, like:

```bash
python scripts/infer.py --data data/pca_tiles
```

Python reads a script **top to bottom**. At the very bottom of every script you'll
see this line:

```python
if __name__ == "__main__":
    main()
```

Think of that line as the **"START HERE" button**. It means: *"If someone ran this
file directly, call the `main()` function."* Everything above it is just definitions
(functions waiting to be called); this line is what actually kicks things off.

All the scripts live in [scripts/](projects/dinov2/scripts/).

### Modules — files you *import*

A **module** is a file full of reusable tools (functions and classes). You never run
it directly. Instead, a script says `from eodino import backbone` and borrows its
tools. Modules are the project's **toolbox**; scripts are the **projects you build
with the tools.**

All the modules live in [src/eodino/](projects/dinov2/src/eodino/). "eodino" =
**E**arth **O**bservation + **DINO**v2 (the AI model this project uses).

### The big picture — what the project actually does

The goal: take satellite/aerial images, run them through an AI vision model
(DINOv2), and measure **how well its numbers separate the real-world classes** (crops,
roads, water, …) — plus draw pictures so you can see what it "sees." The model itself is
never changed by the labels: it is *frozen*, and a small separate "head" is trained on top.
Here's the whole pipeline, in two tracks:

```
   images: a local folder, or the S3 cloud bucket
        │   (sync_pca_tiles.py copies tiles down; prepare_hs_benchmarks.py
        │    builds the labeled benchmark scenes)
        ▼
   images on disk
        │
        ├──► Track 1 (optional): give DINOv2 extra practice on UNLABELED tiles
        │        pretrain_ssl.py  →  new weights ("checkpoint")
        │                │
        ▼                ▼
   Track 2: infer.py with Meta's weights  (or with Track 1's weights)
        │
        ├─ every patch of every scene → one vector (an "embedding")
        ├─ patches split into TRAIN and TEST (or into cross-validation folds)
        ├─ a small head (mlp / logreg / kmeans) learns from the TRAIN patches
        └─ it is scored on the TEST patches
                │
                ▼
   summarize_trial.py  →  ONE Excel workbook per run  (push_results.py uploads it, optional)
```

The two tracks let you ask: *"Does giving the model extra practice on our own images make
its embeddings separate the classes better than Meta's stock weights?"* Track 2 with Meta's
weights is the baseline; run it again with Track 1's weights and compare the workbooks.

> 🧠 **Concept — "tile" in this project.** A *tile* is one **patch**: the small square
> (14×14 pixels for the official weights) that DINOv2 turns into one vector. One tile = one
> embedding = one label = one train-or-test assignment. Lesson 4b explains how a scene is
> cropped into a whole number of tiles.

### Every file at a glance

| File | Run it or import it? | One-line job |
|---|---|---|
| [scripts/train_one_image.py](projects/dinov2/scripts/train_one_image.py) | **run** | Tiny "does the stack even work?" test |
| [scripts/sync_pca_tiles.py](projects/dinov2/scripts/sync_pca_tiles.py) | **run** | Download the image tiles from the cloud |
| [scripts/prepare_hs_benchmarks.py](projects/dinov2/scripts/prepare_hs_benchmarks.py) | **run** | Turn raw science data into cropped images + answer keys |
| [scripts/infer.py](projects/dinov2/scripts/infer.py) | **run** | The main event: embed, split, train a head, score it, draw pictures |
| [scripts/pretrain_ssl.py](projects/dinov2/scripts/pretrain_ssl.py) | **run** | (Optional) train the model more on our unlabeled tiles |
| [scripts/push_results.py](projects/dinov2/scripts/push_results.py) | **run** | Upload results back to the cloud (optional) |
| [scripts/summarize_trial.py](projects/dinov2/scripts/summarize_trial.py) | **run** | Gather every scene's scores into ONE Excel workbook |
| [scripts/run_benchmark.sh](projects/dinov2/scripts/run_benchmark.sh) | **run** | One command that runs the steps above in order |
| [tests/](projects/dinov2/tests/) | **run** | Offline checks that the code still does what it should |
| [src/eodino/aws.py](projects/dinov2/src/eodino/aws.py) | import | Talk to cloud storage (download/upload) |
| [src/eodino/pca_dataset.py](projects/dinov2/src/eodino/pca_dataset.py) | import | Find & fetch the tile dataset |
| [src/eodino/tiling.py](projects/dinov2/src/eodino/tiling.py) | import | Crop to whole patches, label patches, split train/test, make CV folds |
| [src/eodino/dataset.py](projects/dinov2/src/eodino/dataset.py) | import | Hand images to the model one at a time, at native size |
| [src/eodino/backbone.py](projects/dinov2/src/eodino/backbone.py) | import | Load the DINOv2 model, get features out |
| [src/eodino/feature_pca.py](projects/dinov2/src/eodino/feature_pca.py) | import | Turn features into pictures (colour overlay, KMeans mask) |
| [src/eodino/metrics.py](projects/dinov2/src/eodino/metrics.py) | import | The three heads, train/test scoring, the report |
| [src/eodino/ssl_dataset.py](projects/dinov2/src/eodino/ssl_dataset.py) | import | Feed our tiles into the training code |

There is also [REMOVED_CODE.txt](projects/dinov2/REMOVED_CODE.txt): every piece of code deleted
during the last cleanup, each with the reason, kept for bookkeeping.

Keep this table nearby. We now walk the files roughly in order of difficulty.

---

## Lesson 1 — The simplest program you can run

**File:** [scripts/train_one_image.py](projects/dinov2/scripts/train_one_image.py)

This is the "hello world" of the project. It doesn't touch the cloud, doesn't use any
`eodino` tools, and runs on a plain laptop CPU. Its only purpose is to **prove the
machinery works end to end**: load the model, push an image through, and run one
round of learning.

> **▶ How you run it**
> ```bash
> python scripts/train_one_image.py
> ```

### What happens, top to bottom

Remember, Python reads a script top to bottom. This script has no `main()` function —
the code just runs straight down the page.

1. **Load the model.** `torch.hub.load(...)` builds the DINOv2 ViT-S/14 model from a
   local copy of DINOv2's code (the `external/dinov2` folder). ViT-S is the *small*
   version — perfect for a quick test. It prints how many million parameters it has.

2. **Add a tiny "head."** `head = nn.Linear(384, 2)` is a one-layer classifier glued
   on top. The model turns an image into 384 numbers (an *embedding*); the head turns
   those 384 numbers into 2 scores (think "class A vs class B").

   > 🧠 **Concept — forward pass.** Pushing data *through* a model to get an output is
   > called a *forward pass*. Here: image → backbone → 384 numbers → head → 2 scores.

3. **Make a fake dataset of exactly one image.** `image = torch.randn(1, 3, 224, 224)`
   is a single random 224×224 color image, and `label = 1` is its pretend answer.
   (Why 224? Because 224 = 16 × 14, and this model needs image sizes that divide
   evenly by 14. That "divisible by 14" rule comes back in later lessons.)

4. **The training loop** — the heart of all machine learning. It repeats 15 times:

   ```python
   opt.zero_grad()          # forget last round's corrections
   feats = backbone(image)  # forward pass
   logits = head(feats)
   loss = loss_fn(logits, label)   # how wrong were we?
   loss.backward()          # figure out which direction to nudge each number
   opt.step()               # nudge them
   ```

   > 🧠 **Concept — the universal training loop.** Every model in this repo (and
   > almost everywhere) learns with this same four-beat rhythm:
   > **zero_grad → forward → loss → backward → step.** You'll see it again, buried
   > inside bigger code, in Lesson 9. If you remember one thing from this lesson,
   > remember these four beats.

5. **Check it learned.** After 15 steps it predicts the label and prints whether the
   loss went down. Because there's only one image, the model can easily "memorize" it —
   which is exactly the point: if the loss *doesn't* drop, something is broken.

> **🔗 How it connects:** It doesn't — this file is a standalone island. That's
> deliberate. It's the one file you can run before anything else works.

---

## Lesson 2 — What a "library" is: touring `src/eodino/`

**File:** [src/eodino/__init__.py](projects/dinov2/src/eodino/__init__.py)

Now we meet the toolbox. The `src/eodino/` folder is a **package** — a bundle of
related modules. The special file `__init__.py` is what tells Python "this folder is a
package you can import from."

> 🧠 **Concept — package vs module vs import.** A *module* is one `.py` file of tools.
> A *package* is a folder of modules with an `__init__.py` inside. `import` is how one
> file borrows another's tools: `from eodino import backbone` means "give me the
> backbone toolbox."

Open [`__init__.py`](projects/dinov2/src/eodino/__init__.py) and you'll find it's
almost entirely a comment (a *docstring*) explaining the pipeline, plus this list:

```python
__all__ = [
    "aws", "pca_dataset", "tiling", "dataset",
    "backbone", "feature_pca", "metrics", "ssl_dataset",
]
```

`__all__` is just a tidy, official list of the modules this package offers. Think of it
as the **table of contents** for the toolbox.

### Who imports whom (the dependency map)

The modules aren't all equal — some are built *on top of* others. Here's the pecking
order (an arrow means "uses"):

```
   aws.py          ← the foundation: raw cloud download/upload
     ▲
     │
   pca_dataset.py  ← "where are the tiles?" (asks aws to fetch them)
     ▲
     │
   tiling.py       ← pure arithmetic: crop to whole patches, split, folds (no model, no cloud)
     ▲
     │
   dataset.py      ← hands images to the model (uses pca_dataset to sync, tiling to crop)

   backbone.py     ─┐
   feature_pca.py   ├─ three independent toolboxes (don't depend on each other)
   metrics.py      ─┘

   ssl_dataset.py  ← a special bridge, used only during training (Lesson 9)
```

**Why this matters for a beginner:** when you read a file and see it `import`s another
`eodino` module, you now know you're looking "down" the stack at a lower-level tool.
We'll climb this map from the bottom (`aws`) upward.

> **🔗 How it connects:** Every script in Lessons 7, 9, and 10 starts by importing some
> of these modules. This file is the directory of the whole toolbox. (The vendored
> `external/dinov2` folder is Meta's own code and is not part of `eodino`.)

---

## Lesson 3 — Getting the data: `aws.py`, `pca_dataset.py`, and the sync script

The model needs images. The images live in cloud storage (Amazon S3). This lesson
covers the three files that get them onto the machine.

### 3a. The foundation: [src/eodino/aws.py](projects/dinov2/src/eodino/aws.py)

This module is pure "talk to the cloud" plumbing. Two ideas worth slowing down for:

**A config dataclass.** Near the top:

```python
@dataclass(frozen=True)
class AwsConfig:
    bucket: str = "..."
    prefix: str = "crh6108/"
    region: str = "us-gov-west-1"
    ...
```

> 🧠 **Concept — a dataclass.** A *class* is a template for bundling related data
> together. A *dataclass* is Python's shortcut for making a class that's basically
> just a named bag of settings. `AwsConfig` bundles "which bucket, which folder, which
> region" into one object so functions can take a single `cfg` instead of five loose
> arguments. `frozen=True` means once created, it can't be changed by accident.

**Settings come from the environment, not hard-coded secrets.** The
`AwsConfig.from_env()` method reads values like `EODINO_ARL_BUCKET` from environment
variables, falling back to sensible defaults. Notice there are **no passwords
anywhere** — the comment stresses this. The AWS library figures out credentials on its
own from the machine it's running on.

The rest of the file is a handful of helper functions, each doing one small cloud job:
- `download(...)` — pull one file down.
- `upload(...)` — push one file up.
- `list_uris(...)` — list what's in a cloud folder.
- `sync_prefix(...)` — copy a whole cloud folder down, **skipping files already
  present** (so re-running is cheap). This is the workhorse the dataset uses.
- `upload_dir(...)` — the reverse: push a whole local folder up (used in Lesson 10). It
  re-uses **one** cloud connection for every file, and can skip files by name
  (`exclude=("*.pth",)` keeps the big weight file out).
- `files_to_push(...)` — the list of files `upload_dir` *would* send, so a dry run shows
  exactly what a real run would do.
- `resolve_labels(spec)` — turns the `--labels` option into a local path: an ordinary
  path is returned untouched (no cloud needed), while an `s3://…` address is downloaded
  first.

> 🧠 **Concept — local or cloud.** Nothing in the project *requires* the cloud. Every
> cloud step is optional: point `--data` and `--labels` at folders on your disk and skip
> `push_results.py` (or run the benchmark script with `--no-push`). The cloud code only runs
> when you hand it an `s3://` address or ask it to upload. `tests/test_aws_offline.py` checks
> this logic against a *fake* cloud, so it can be tested with no network at all.

### 3b. The thin wrapper: [src/eodino/pca_dataset.py](projects/dinov2/src/eodino/pca_dataset.py)

This module is tiny — three short functions. It knows **where** the tiles live and
leans entirely on `aws.py` to do the fetching:

- `source_uri()` — returns the cloud address of the tile folder.
- `sync(...)` — "copy the tiles down here," which just calls `aws.sync_prefix`.
- `list_tiles()` — "what tiles are up there?", which just calls `aws.list_uris`.

> 🧠 **Concept — the thin-wrapper pattern.** `pca_dataset` doesn't re-implement cloud
> logic; it just gives `aws`'s generic functions a friendly, project-specific name.
> This is extremely common: a small layer that says "for *our* use, call the general
> tool like *this*." It keeps the "where are our tiles" knowledge in one obvious place.

### 3c. The script that drives them: [scripts/sync_pca_tiles.py](projects/dinov2/scripts/sync_pca_tiles.py)

Finally, a file you actually run. Its whole job is to call `pca_dataset.sync()`.

> **▶ How you run it**
> ```bash
> python scripts/sync_pca_tiles.py            # fetch everything
> python scripts/sync_pca_tiles.py --list     # just list, don't download
> ```

Look at its `parse_args()` function. This is your first look at **argparse**:

> 🧠 **Concept — argparse.** `argparse` is Python's standard way to accept
> command-line options. Each `p.add_argument("--local", ...)` line defines a flag you
> can type after the script name. When you run with `--list`, that becomes
> `args.list == True` inside the code. It's how a single script can behave differently
> depending on what you type.

The `main()` function is short: print the source, then either list the tiles (if
`--list`) or sync them down. That's the whole script — a thin runnable shell around the
`pca_dataset` tool.

> **🔗 How it connects:** `sync_pca_tiles.py` → `pca_dataset.sync` → `aws.sync_prefix`
> → the cloud. Three layers, each simpler than the one below it. This is the shape of
> a well-organized program.

---

## Lesson 4 — Feeding the network: `dataset.py`

**File:** [src/eodino/dataset.py](projects/dinov2/src/eodino/dataset.py)

A model can't eat a whole folder at once. It needs images handed to it **one at a
time, in a standard shape**. That's what a PyTorch `Dataset` is for, and this file
defines ours: `PCATileDataset`.

> 🧠 **Concept — a PyTorch Dataset.** It's a class that answers two questions:
> *"How many items do you have?"* (`__len__`) and *"Give me item number `i`."*
> (`__getitem__`). Any code that needs to loop over data knows it can always ask those
> two questions. It's a universal contract.

Look at the class and find those two methods:

```python
def __len__(self):          # how many tiles?
    return len(self.paths)

def __getitem__(self, i):   # give me image #i, ready for the model
    arr = load_tile(path)                                # read the file → (H, W, 3) numbers
    crop = tiling.crop_box(H, W, self.patch_size)        # how to trim to a patch multiple
    arr = crop.apply(arr)                                # trim a few border rows/columns
    tensor = self.transform(arr)                         # scale to 0–1 + normalize
    return tensor, {"path": ..., "name": ..., "image": arr, "crop": crop}
```

So asking the dataset for item `i` gives you back a model-ready `tensor` *and* a little
dictionary of info: where it came from, its name, the cropped picture itself (so nobody
has to read the file a second time), and the `Crop` record that says how many border
pixels were trimmed (Lesson 4b). Later code uses the name to label the output pictures.

Notice what is **not** here: no resizing. The image reaches the model at its real
size, just trimmed so its height and width divide by the patch size.

### The supporting cast in the same file

- **`load_tile(path)`** — reads one tile no matter what file format it's in (`.npy`,
  `.png`, `.tif`, …) and always returns the same thing: a grid of height × width × 3
  color values. One shared reader means every part of the project reads images
  identically.
- **`find_tiles(root)`** — lists every tile file in a folder.
- **`default_transform()`** — the standard prep: scale colors to a 0–1 range, then
  "normalize" using the specific numbers DINOv2 expects. That is all — **no resizing**.
  (The "divisible by 14" rule from Lesson 1 still applies: DINOv2 chops images into
  14-pixel patches, so the height and width must fit a whole number of patches. The
  dataset guarantees that by cropping, which is Lesson 4b.)

**One clever detail:** when you create a `PCATileDataset` and the local folder is
empty, it *automatically* syncs the tiles from the cloud first (calling the Lesson 3
tools). So you often don't even need to run `sync_pca_tiles.py` separately — the
dataset does it on demand.

> **🔗 How it connects:** `dataset.py` sits on top of `pca_dataset`/`aws` (to fetch
> tiles) and is itself used by `infer.py` (Lesson 7), which loops over it to feed the
> model.

---

## Lesson 4b — Cutting a scene into tiles: `tiling.py`

**File:** [src/eodino/tiling.py](projects/dinov2/src/eodino/tiling.py)

Before the model can score anything, we have to decide what one **example** is. In this
project the answer is simple: **one tile = one patch.** DINOv2 already chops every image into
a grid of little squares (14×14 pixels for the official weights) and writes one vector of
numbers per square. We treat each square as one example with its own embedding, its own
answer-key label, and its own "train" or "test" assignment.

> 🧠 **Concept — pure-number code.** `tiling.py` only uses `numpy` (no model, no cloud). That
> makes it the easiest file in the toolbox to test: you can check it on a laptop in a
> fraction of a second. See `tests/test_tiling.py`.

### Step 1 — crop so the image divides into whole patches

A scene is rarely an exact multiple of 14 pixels. Salinas is 512 × 217. The model needs whole
patches, so `crop_box(h, w, patch)` trims a few border rows and columns:

```python
extra_h, extra_w = h % patch, w % patch      # % = the remainder after dividing
top, left = extra_h // 2, extra_w // 2       # take half off each end ...
return Crop(h, w, patch, top, extra_h - top, left, extra_w - left)   # ... odd one goes bottom/right
```

For Salinas: `512 % 14 = 8` → 4 rows off the top, 4 off the bottom. `217 % 14 = 7` → 3 columns off
the left, 4 off the right. The result is **504 × 210**, a **36 × 15 grid = 540 tiles**, and
5,264 pixels (about 4.7%) were removed. Nothing is resized, stretched, or invented.

The answer `Crop` is a small *dataclass* (Lesson 3's idea again). Its `.apply(array)` method
trims **any** array the same way, which is how the picture and its answer key stay perfectly
lined up. Its `.to_dict()` is what gets saved as `tiling.json`, and later shows up in the
workbook as "pixels removed."

### Step 2 — one label per patch

The answer key labels *pixels*, but the model works in *patches*. `patch_labels(gt, patch,
class_ids)` gives each patch the **most common class among its labeled pixels** (a tie goes to
the lowest class number). Two safeguards:

- A patch needs at least half its pixels labeled (`MIN_LABELED_FRAC = 0.5`), otherwise it is
  marked `-1` = "unlabeled" and ignored by training and scoring.
- It also returns the patch's **purity**: the share of labeled pixels that belong to the
  winning class. A patch straddling a field edge has purity < 1, and no model can be
  100% right about a patch that is genuinely two things. The workbook reports the average.

The grouping trick is one line of numpy: `reshape(gh, patch, gw, patch)` stacks the pixels of
each patch together, and summing over those axes counts a class's pixels per patch.

### Step 3 — train/test split and cross-validation folds

> 🧠 **Concept — train vs test.** If you grade a student on the very questions they studied,
> the grade means nothing. So we hide some tiles (the **test** set), let the model learn only
> from the rest (the **train** set), and grade it on the hidden ones.

`split_patches(n, train, test, seed)` shuffles the tile numbers randomly and cuts them at the
ratio you asked for. With `--split 70 30` and Salinas's 540 tiles you get **378 train and 162
test**. If the ratio doesn't divide evenly, a close call goes to the **test** side (5 tiles at
70:30 = 1.5 test → 2 test, 3 train), and each side always gets at least one tile.

> 🧠 **Concept — a random seed.** "Random" shuffles on a computer are really a recipe that
> starts from a number, the *seed*. Same seed → same shuffle, so a result can be reproduced
> exactly. `--seed` sets it.

`make_folds(n, train, test, cv, seed)` is the one function `infer.py` calls:

- `cv = 0` → one split, as above.
- `cv = 1` → **cross-validation**: the tiles are shuffled once and cut into *k* equal-ish
  parts, where `k = round(1 / test share)` (70:30 → `1/0.3` → **3 folds**). Each part takes
  one turn as the test set while the other parts train. Every tile is tested **exactly once**,
  and you get *k* scores whose spread shows how stable the result is.

### Why crop instead of resize?

The old pipeline squashed every picture to 518 × 518. Cropping is simpler and more honest:
one patch is exactly one 14 × 14 block of the real data, so labels line up with embeddings.
The price is that a 14-pixel patch is coarse on a small scene (a field only 10 pixels wide
will share patches with its neighbour), which lowers the best reachable score; `label_purity_mean`
in the workbook tells you how much.

> **🔗 How it connects:** `dataset.py` calls `crop_box` on every image it loads (so the model
> never sees a size it can't divide). `prepare_hs_benchmarks.py` (Lesson 10) uses it to crop
> the benchmark scenes and report the loss. `infer.py` (Lesson 7) calls `patch_labels` and
> `make_folds`, and `summarize_trial.py` (Lesson 10) puts the "pixels removed" numbers in the
> workbook.

---

## Lesson 5 — The brain: `backbone.py`

**File:** [src/eodino/backbone.py](projects/dinov2/src/eodino/backbone.py)

The "backbone" is the DINOv2 vision model itself — the thing that looks at an image
and produces meaningful numbers. This module is about **loading** that model and
**getting features out** of it.

### Loading the model two ways

The function `load_backbone(name, checkpoint=None, ...)` has one switch, `checkpoint`:

1. **No checkpoint — Meta's official model.** It downloads Meta's pretrained DINOv2
   weights. This is the stock, off-the-shelf brain, and the baseline for every comparison.
   (It needs internet.)
2. **A `checkpoint=` file — weights from a file.** It builds the empty model from the
   local copy of Meta's code and loads the file into it. The file can be Meta's weights
   you staged on a machine with no internet, or weights *you* produced by training more
   (Lesson 9).

The model is **frozen** in this project — it is only ever used to turn pixels into
numbers, never trained on the labels. Either way it ends with `.to(device).eval()`:

> 🧠 **Concept — eval mode and device.** `.eval()` puts the model in "just answer
> questions, don't learn" mode (some layers behave differently while training vs. while
> being used). `.to(device)` moves the model onto the GPU if there's one, else the CPU.
> `device_auto()` at the top of the file picks automatically.

### Getting features out

```python
@torch.no_grad()
def patch_features(model, x):
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=x.is_cuda):
        feats = model.get_intermediate_layers(x, n=1, reshape=False)[0]
    return feats.float()  # (B, Np, C)
```

This runs the forward pass and returns one feature vector **per image patch**. If a
scene is cropped to 504 × 210 pixels, it is a 36 × 15 grid of 14-pixel patches, so you
get 36 × 15 = 540 feature vectors, each a list of numbers (1024 for the large model)
describing that little patch. Those per-patch vectors are what Lesson 7 splits into
train and test, and what Lesson 8 scores.

`@torch.no_grad()` is a note to PyTorch: "we're not training here, so don't waste memory
tracking how to learn." The `autocast` line runs the math in half precision on a GPU,
which roughly halves the memory a big scene needs; the result is converted back to
ordinary precision straight afterwards. `grid_shape(...)` is a tiny helper that computes
the patch grid size (e.g. 504÷14 = 36 rows, 210÷14 = 15 columns).

### The "glue" helpers (don't panic)

The file also has helpers with scary names: `_extract_backbone`,
`_flatten_block_chunks`, `interp_pos_embed`, `interp_patch_embed`. You do **not** need
to understand their internals as a beginner. Here's all they do, in one sentence each:

- `_extract_backbone` — a saved checkpoint is a big bag of named numbers; this pulls out
  just the backbone's numbers (and prefers the "teacher" copy, which is more stable).
- `_flatten_block_chunks` — renames some numbers so a model trained one way can be loaded
  into a model built a slightly different way.
- `interp_pos_embed` / `interp_patch_embed` — gently resize some numbers when the
  training image size differed from the inference image size. These two have no leading
  underscore because `pretrain_ssl.py` (Lesson 9) now shares them instead of keeping its
  own copy.

> 🧠 **Concept — why these exist at all.** When you save a model and reload it later,
> the saved numbers have to line up *exactly* with the slots in the model you're loading
> them into. These helpers smooth over small mismatches so loading doesn't crash. Think
> of them as adapters between two plugs that are almost — but not quite — the same shape.

> **🔗 How it connects:** `infer.py` (Lesson 7) and `pretrain_ssl.py` (Lesson 9) both
> call `load_backbone`. `infer.py` also calls `patch_features` on every tile.

---

## Lesson 6 — Turning numbers into pictures: `feature_pca.py`

**File:** [src/eodino/feature_pca.py](projects/dinov2/src/eodino/feature_pca.py)

Lesson 5 gave us a pile of numbers per patch. Those numbers mean something to the model
but nothing to our eyes. This module's job is to **turn them into something you can
look at** — a colored overlay and a cluster mask. These pictures are for *looking*; the
accuracy numbers come from `metrics.py` (Lesson 8).

### Two concepts you'll meet here

> 🧠 **Concept — PCA (Principal Component Analysis).** Each patch has, say, 1024
> numbers. That's way too many to color a pixel (which needs just 3: red, green, blue).
> PCA is a math trick that **squashes many numbers down to a few** while keeping the
> most important variation. Here it squashes 1024 → 3, so each patch becomes an RGB
> color. Patches that are similar end up similar colors.

> 🧠 **Concept — KMeans clustering.** Clustering means "sort these items into `k`
> groups by similarity, without being told what the groups are." KMeans is the classic
> algorithm. Here we cluster patches into groups — e.g. `k=2` ("road-ish" vs
> "everything else"). The computer finds the groups; *you* eyeball which group is road.

### The functions, roughly in the order `infer.py` uses them

- **`foreground_patch_mask(...)`** — the satellite tiles have big black borders (empty
  space outside the camera swath). This marks which patches are *real data* vs black
  border, so the border never pollutes the analysis.
- **`feature_pca(tokens, n=3, fg=...)`** — the PCA squash (1024 → 3), computed only over
  real-data patches.
- **`to_overlay(...)`** — turns those 3 PCA numbers into colors, stretches them to look
  good, scales them up to the image size, and blends them over the original tile. This
  is the pretty "false-color" middle panel.
- **`road_mask(...)`** — runs KMeans with `k=2` and calls the smaller group "road"
  (roads are usually a small fraction of a scene). Produces a black-and-white mask.
- **`cluster_colormap(...)`** — when you use more than 2 groups, this colors each group
  differently so you can see them all and decide which is road.
- **`save_panel(image, overlay, mask, path)`** — glues the three images side by side —
  `[ original | color overlay | road mask ]` — and saves one PNG. This 3-up panel is the
  picture you get for each scene.

(An older helper, `cluster_labels`, used to feed the per-tile scoring. Scoring no longer
works that way — see Lesson 8 — so it was removed.)

> **🔗 How it connects:** Everything here is called by `infer.py` (Lesson 7), once per
> tile. It uses the per-patch features from `backbone.patch_features` (Lesson 5) as its
> raw input.

---

## Lesson 7 — Putting it all together: `infer.py`

**File:** [scripts/infer.py](projects/dinov2/scripts/infer.py)

This is the payoff. `infer.py` is the main program, and it wires together everything from
Lessons 3–6 and 8. If you understand this file, you understand the project.

It does two jobs for each scene:

1. **Pictures** — a side-by-side panel per image: `[ original | colour overlay | KMeans mask ]`.
2. **Numbers** (when you pass `--labels`) — train a small *head* on some patches and score it
   on the rest.

> 🧠 **Concept — a frozen backbone and a head.** The DINOv2 model (the *backbone*) is never
> changed here; it only turns every patch into a vector of numbers (an *embedding*). A small
> separate model, the *head*, then learns to map those vectors to class labels. If a tiny head
> can label validation patches correctly, the embeddings must already separate the classes —
> that is exactly what we are measuring.

> **▶ How you run it**
> ```bash
> # Meta's official weights (downloads them; needs internet):
> python scripts/infer.py --data data/hs_bench/Salinas/tiles \
>     --labels data/hs_bench/Salinas/labels --out outputs/salinas
>
> # Staged / your own weights (air-gapped box, or Lesson 9's output):
> python scripts/infer.py --data data/hs_bench/Salinas/tiles \
>     --labels data/hs_bench/Salinas/labels \
>     --checkpoint checkpoints/dinov2_vitl14_pretrain.pth \
>     --head mlp --split 70 30 1 --out outputs/salinas
> ```

### The options, grouped

| Group | Flags | What they do |
|---|---|---|
| inputs | `--data`, `--labels`, `--s3-prefix`, `--limit` | where images and answer keys are. A local folder or file works with no cloud; `--labels s3://…` downloads first |
| model | `--model`, `--checkpoint`, `--patch-size` | no `--checkpoint` = Meta's official weights; a path = those weights instead. The patch size is also the tile size |
| scoring | `--head`, `--mlp-hidden`, `--split`, `--seed` | `--head mlp` (default) / `logreg` / `kmeans`. `--split TRAIN TEST CV`, e.g. `70 30 1` |
| pictures | `--kmeans-k`, `--bg-threshold`, `--road-cluster` | the panel mask. `--kmeans-k` defaults to the number of classes |
| output | `--out` | where everything lands |

`--split 70 30 1` reads: 70 parts train, 30 parts test, **1** = do cross-validation (`0` = a
single split). Lesson 4b explains the folds.

### Reading `main()` as a recipe

1. **Check the options first, before anything slow.** A typo in `--split` should fail in a
   blink, not after the model has taken a minute to load.
2. **Build the dataset** — `dataset.PCATileDataset(...)` (Lesson 4). Each image comes back
   already cropped to a whole number of patches (Lesson 4b).
3. **Load the answer keys** (if `--labels`) and list the class ids found in them.
4. **Load the model** — `backbone.load_backbone(...)` (Lesson 5).
5. **The loop — one pass per image:**
   ```
   get image + its Crop from the dataset         (Lessons 4, 4b)
   → embed: the WHOLE image through the model     (Lesson 5)  → one vector per patch
   → foreground mask → feature_pca → overlay      (Lesson 6)
   → KMeans mask → save_panel  (write the PNG)    (Lesson 6)
   → if labels: crop the answer key the same way,
     patch_labels → one label per patch           (Lesson 4b)
     keep the embeddings + labels for scoring
   ```
6. **After the loop — score once.** Stack all patches together, `tiling.make_folds` splits
   them, `metrics.evaluate_folds` trains and tests the head (Lesson 8), `metrics.save_report`
   writes the files. It also saves `split.json` — enough to rebuild exactly which tiles were
   test tiles — and prints one summary line with the accuracy and the pixels cropped.

Files written per scene: the picture panel(s), `metrics.json`, `metrics.png`, `split.json`.

> 🧠 **Concept — one pass over the whole scene.** The image goes through the model **once**,
> and each patch's vector is read from that one result. The patches *aren't* fed in
> separately, because a lone 14×14 square has no surroundings for the model to use. The
> consequence is stated honestly in Lesson 8: test patches' *pixels* (never their labels) were
> visible to the model as context.

Two practical guards in the file: the model runs in half precision on a GPU (Lesson 5) to save
memory, and a GPU out-of-memory error is caught and turned into a message, because the
biggest scene (Houston18, about 7,000 patches) is the one that can overflow a 15 GB card.

That's it. `infer.py` is mostly `argparse` setup and this loop — all the real work lives in the
toolbox modules. **This is the reward for organizing code into modules:** the top-level script
reads like a plain-English recipe.

> **🔗 How it connects:** This is the hub. It imports `aws`, `backbone`, `dataset`,
> `feature_pca`, `metrics` and `tiling` — six of the eight modules. It's called by a human
> directly, and also by the bash orchestrator in Lesson 10.

---

## Lesson 8 — Grading the output: `metrics.py`

**File:** [src/eodino/metrics.py](projects/dinov2/src/eodino/metrics.py)

Pretty pictures are nice, but *how good* are the embeddings? With answer keys, this module
produces hard numbers. It is the most "algorithmic" module, so we go a bit deeper.

### The question it answers

*"If a small model is shown the embeddings of some labeled patches, can it correctly label
the embeddings of patches it has never seen?"* The patches come pre-split into **train** and
**test** (Lesson 4b); this module fits a *head* on the train patches and grades it on the test
patches.

### Three heads, chosen with `--head`

| Head | What it is | Notes |
|---|---|---|
| `mlp` (default) | a small neural network, `MLPClassifier` with hidden layers 512 and 128 | `--mlp-hidden` changes the sizes |
| `logreg` | logistic regression: one straight-line decision per class | the old "linear" probe, renamed |
| `kmeans` | KMeans groups, each *named* after a class | unsupervised clustering, made fair (below) |

`build_head(name, ...)` hands back a **brand-new, untrained** head each time it's called, so one
fold can never reuse what another fold learned.

> 🧠 **Concept — naming clusters fairly (`KMeansHead`).** KMeans (Lesson 6) sorts patches into
> groups but doesn't know what the groups *mean*. To score it we must say which cluster is
> which class. The old code did that using the answer key of the very tiles it then graded,
> which flatters the result. `KMeansHead` instead does the naming **on the train patches
> only**, using the *Hungarian algorithm* (`linear_sum_assignment`: the one-to-one pairing of
> clusters and classes with the biggest overlap), and then the test patches are simply sent to
> the nearest cluster and take its name. The test labels are never consulted.

### `evaluate_folds` — the heart of the file

It takes every patch's embedding `X`, every patch's class `y` (or `-1` = unlabeled), and the
list of folds. For each fold it does these steps:

1. Keep only the **labeled** patches on each side.
2. **Scale** the numbers (subtract the average, divide by the spread) using the *train*
   patches only — the MLP and logreg need this; the test patches must not influence it.
3. Fit a fresh head on the train patches; predict the test patches.
4. Count the results in a **confusion matrix** (below).
5. Record this fold's two scores and its tile counts. If a fold's train side has fewer than two
   classes it can't be fitted, so it is recorded as *skipped* (with the reason) instead of
   crashing the run.

> 🧠 **Concept — the confusion matrix.** A grid: **rows** are the true class, **columns** are
> what the head guessed. The diagonal means "got it right." One neat counting trick makes it:
> ```python
> g, p = lut[y[te]], lut[pred]                 # true / predicted, as 0..k-1
> cm = np.bincount(g * k + p, minlength=k * k).reshape(k, k)
> ```
> The pair (true=1, guess=2) becomes the single number `1*k + 2`; `bincount` counts how often
> each number occurs; `reshape` folds the counts back into a square. (`lut` just converts
> class ids like 3, 7, 12 into row numbers 0, 1, 2.)

Two headline scores come out of a confusion matrix:

- **OA, overall accuracy** — the share of all test patches that were labeled correctly
  (diagonal total ÷ everything).
- **AA, average accuracy** — each class's own accuracy (its diagonal cell ÷ its row), then the
  average of those. A rare class counts as much as a common one, so a model can't hide behind
  the big classes.

With cross-validation the reported OA/AA are the **mean over folds**, with a standard
deviation (the "±") that shows how much the folds disagreed. A single split has no spread to
report, so that field is left empty. The per-class accuracies and the confusion matrix are
pooled over all folds.

Every fold also records which classes were **missing** from its train or test side, since a
random patch split can occasionally leave a rare class out.

### The rest of the file

- **`MseAccumulator`** — the old stateful "tally counter" class, now with a single job: it
  tracks how well the 3 PCA colours reconstruct the input picture (an error called MSE). It
  needs no labels.
- **`load_labels` / `find_label_files`** — read answer keys in whatever format they come in.
- **`save_report(summary, out_dir, title)`** — writes `metrics.json` (every number) and
  `metrics.png` (a one-page figure: headline scores, the confusion matrix as a heatmap, and a
  per-class bar chart). One function now covers both a single split and cross-validation.

> ⚠️ **Honesty note.** Read these scores as a *comparison between runs*, not an absolute
> grade. The model saw the whole scene at once, so the test patches' **pixels** (never their
> labels) were visible to it as context, and neighbouring patches tend to look alike. That is
> the standard way to test embeddings this way, but it makes the numbers somewhat optimistic.
> Also, the scores are **not comparable** with the old per-tile Hungarian OA (which flattered
> the model) or with runs that resized images to 518×518.

> **🔗 How it connects:** Used by `infer.py` (Lesson 7) when you pass `--labels`. Its
> `metrics.json` output is later gathered into the workbook by `summarize_trial.py` (Lesson 10).
> `tests/test_metrics.py` checks all three heads, the fold bookkeeping, and the report.

---

## Lesson 9 — Training your own model: `pretrain_ssl.py` + `ssl_dataset.py`

This is the hardest pair of files in the repo. We've saved it for now because it uses
every concept so far plus two new, advanced ones. Take it slowly.

**Goal (Track 1, optional):** take the stock DINOv2 model and give it *extra practice* on
our own **unlabeled** tiles (this is "continued pretraining"), producing a new checkpoint
that `infer.py` can then score in place of Meta's weights.

It reads `data/pca_tiles` only. The labeled benchmark scenes are deliberately *not* mixed
in (an earlier version could do that), so those scenes stay completely unseen until
`infer.py` tests on them. Do the comparison with a fair split: run Lesson 7 once with
Meta's weights and once with this checkpoint, and compare the two workbooks.

> 🧠 **Concept — SSL (self-supervised learning).** The model learns from the images
> *alone*, with no labels — by playing a game of "look at two crops of the same image
> and make their features agree." That's why it's called *self*-supervised: the images
> supervise themselves. It's the same idea DINOv2 was originally trained with.

### 9a. The bridge: [src/eodino/ssl_dataset.py](projects/dinov2/src/eodino/ssl_dataset.py)

The actual training engine is a big vendored codebase in `external/dinov2` (Meta's
official code). It expects data in *its* format, not ours. Rather than rewrite it, this
file quietly teaches it to accept our tiles.

> 🧠 **Concept — monkeypatching.** Replacing a function inside someone else's code *at
> runtime*, without editing their files. Look at `register()`: it grabs upstream's
> `_parse_dataset_str` function and swaps in our own `patched` version that recognizes
> the name `EODinoTiles`. The upstream code never knows it was changed. This is powerful
> but sharp-edged — use it exactly where you can't (or shouldn't) edit the original.

So after `register()` runs, a config file can say `dataset_path: EODinoTiles:root=...`
and the upstream trainer will happily load our tiles through our `load_tile` reader
(Lesson 4).

### 9b. The script: [scripts/pretrain_ssl.py](projects/dinov2/scripts/pretrain_ssl.py)

> **▶ How you run it (needs a beefy GPU)**
> ```bash
> python scripts/pretrain_ssl.py \
>     --tiles data/pca_tiles --fraction 0.3 \
>     --output outputs/ssl_vitl14 --gpus 1
> ```

This script has a mind-bending twist: **it runs itself twice.**

> 🧠 **Concept — a subprocess, and re-launching yourself.** GPU training is normally
> started by a special launcher called `torchrun` that sets up the GPU(s). Rather than
> make you type a long `torchrun` command, this script sets things up and then
> **launches a fresh copy of itself** through `torchrun` (using Python's `subprocess`).
> A hidden flag `--_run` is how the second copy knows "I'm the child; skip setup and go
> straight to training."

Here's the two-pass flow:

**First pass (you run it — the "parent"):**
1. `make_subset(...)` — pick a random fraction of the tiles (e.g. 30%) and link them into
   `data/ssl_subset`, so training is quicker.
2. `export_official_weights(...)` / `remap_local_weights(...)` — take the stock DINOv2
   weights (downloaded, or a staged file for a machine with no internet) and reshape them
   into the "student + teacher" layout the SSL trainer expects. SSL uses two copies of
   the model; the shared `interp_pos_embed` / `interp_patch_embed` helpers from Lesson 5
   resize the positional numbers to the training crop size. This is the **warm start** —
   training begins from the good stock model instead of from scratch.
3. Build a `torchrun` command that re-runs this very file with `--_run`, and launch it
   with `subprocess.run(...)`.

**Second pass (the child, under `torchrun`):**
1. `run_training(...)` calls `ssl_dataset.register("EODinoTiles")` (9a) to wire in our
   tiles.
2. Hands off to upstream's `dinov2.train.train.main(...)` — Meta's real training loop.
   That loop is the four-beat rhythm from Lesson 1 (zero_grad → forward → loss →
   backward → step), just vastly bigger and spread across the GPU.

When it finishes, you have a checkpoint (`model_final.rank_0.pth`) in `outputs/ssl_vitl14/`.
Feed that to `infer.py --checkpoint ...` and you've completed Track 1 → Track 2.
(`run_benchmark.sh --ssl`, Lesson 10, does both steps for you.)

**Training from scratch.** Add `--from-scratch` and step 2 above is skipped entirely: Meta's
weights are never downloaded or loaded, and the model starts from the random numbers its
constructor gave it (upstream logs "No checkpoint found. Initializing model from scratch").
This mode uses a much longer schedule (`configs/ssl_scratch_vitl14.yaml`: 10,000 iterations
instead of ~500) because a random ViT-L learns almost nothing in 500. `run_benchmark.sh
--scratch` does it and then scores the new weights in the same run. Downstream nothing
changes: `infer.py` loads the checkpoint, freezes the backbone, and trains the head on its
patch embeddings as usual.

> ⚠️ A from-scratch model trained on a few hundred tiles will not match Meta's weights. The
> useful question is how much SSL on *your* tiles adds over a random backbone, so run all
> three (Meta's, warm-started, scratch) and compare the workbooks.

> **🔗 How it connects:** uses `dataset.find_tiles` (Lesson 4) and `ssl_dataset`
> (9a); produces the checkpoint that `backbone.load_backbone` (Lesson 5) loads inside
> `infer.py` (Lesson 7).

---

## Lesson 10 — Automating a whole experiment: the benchmark scripts

The final lesson is about **tying individual programs together into one unattended run**,
and about the small safety net (tests) that lets you change code without fear. Five things
cooperate.

### 10a. Make the test data: [scripts/prepare_hs_benchmarks.py](projects/dinov2/scripts/prepare_hs_benchmarks.py)

It takes raw scientific hyperspectral data files (`.mat` files — think "images with hundreds
of colour channels instead of 3") and turns each scene into the same kind of 3-colour PCA
image the rest of the pipeline expects, plus a matching answer-key raster.

> **▶ How you run it**
> ```bash
> python scripts/prepare_hs_benchmarks.py --raw data/hs_raw --out data/hs_bench --patch-size 14
> ```

Per scene: read the data cube → PCA-squash hundreds of channels down to 3
(`cube_to_pca_rgb`) → **crop** to a whole number of patches (`tiling.crop_box`, Lesson 4b) →
save. Three files per scene:

```
data/hs_bench/Salinas/tiles/Salinas.png     the cropped picture
data/hs_bench/Salinas/labels/Salinas.npy    the answer key, cropped identically
data/hs_bench/Salinas/tiling.json           what was cropped: sizes, pixels removed per side, labeled pixels lost
```

The image and the label share a file stem, which is what `infer.py --labels` matches on. At
the end it prints a table of every scene's original size, kept size, tile count and percent
removed.

> 🧠 **Concept — "why was the old tiling so large?"** The old version cut each scene into
> `round(long side ÷ short side)` pieces, so most scenes became only 1–6 huge tiles, which
> were then squashed to 518×518. That made a train/test split of tiles meaningless (you can't
> split 1 tile). Now the *patches* are the tiles, so Salinas gives 540 examples instead of 2.

### 10b. Gather the scores: [scripts/summarize_trial.py](projects/dinov2/scripts/summarize_trial.py)

It reads every `<scene>/metrics.json` under a run folder and writes **one Excel workbook**,
`<run>/<run>.xlsx`, with an `Overall` sheet (one row per benchmark) and **one sheet per
benchmark** — a single file to download and pan through. Every score that has a spread is
written as `mean ± std` in one cell (e.g. `0.8123 ± 0.0123`, std across the CV folds), so those
cells are text; a single split has no spread and shows the bare mean.

> **▶ How you run it**
> ```bash
> python scripts/summarize_trial.py outputs/ots_mlp_ps14_v1
> ```

| Sheet | Holds |
|---|---|
| `Overall` | one row per benchmark: head, **OA, AA, Precision, Recall, F1** (each `mean ± std`), reconstruction MSE, **train / test tile counts**, original and kept size, **pixels removed** (per side, total, %), labeled pixels lost, label purity — plus notes explaining the metrics and the cropping |
| `<Scene>` (`IndianPines`, `Houston13`, `Salinas`, …) | that benchmark alone: headline metrics, a **per-class table** (support, Recall, Precision, F1, each `mean ± std`, plus pooled recall), the confusion matrix, and one row per fold (tile counts, scores, missing classes, skip reasons) |
| `run_info` | model, weights, head, split, seed, patch size |

> 🧠 **Concept — precision, recall, F1.** *Recall* asks "of the tiles that really are
> class X, how many did the head find?" *Precision* asks "of the tiles the head *called*
> class X, how many really are?" *F1* is their harmonic mean, so it is only high when both
> are. The workbook uses the **macro** average (every class counts equally, so a rare class
> matters as much as a common one). Macro recall is the same number as AA, and the micro
> versions of all three equal OA, which is why only the macro ones get their own columns.

If the `XlsxWriter` package isn't installed, it writes the same tables to one stacked CSV (the
first column is the sheet name) and tells you so, rather than failing.

> 🧠 **Concept — `sys.argv`.** This script reads its one argument from `sys.argv[1]` instead
> of using `argparse`. `sys.argv` is the raw list of words you typed. It's the bare-bones way
> to read an argument — fine for a one-argument script, whereas `argparse` (Lesson 3) is nicer
> when you have many options.

### 10c. Upload the results: [scripts/push_results.py](projects/dinov2/scripts/push_results.py)

Training/inference usually runs on a rented machine whose disk is wiped on shutdown. This
pushes a run folder to permanent cloud storage under `results/<run>/`. It is a thin wrapper
around `aws.upload_dir` (Lesson 3).

> **▶ How you run it**
> ```bash
> python scripts/push_results.py --local outputs/myrun --exclude "*.pth"   # results only
> python scripts/push_results.py --local outputs/myrun --list              # preview, no upload
> ```

`--exclude "*.pth"` keeps the huge weight file out of the results upload (it goes to
`weights/<run>/` separately, only if you ask), and `--list` is a dry run. Everything is
optional: a purely local run simply never calls this script.

### 10d. The conductor: [scripts/run_benchmark.sh](projects/dinov2/scripts/run_benchmark.sh)

A **bash script** (one file now; it replaced four near-identical ones):

> 🧠 **Concept — a shell script.** A list of terminal commands run in order, plus a little
> logic (loops, `if`s), so you don't babysit the keyboard.

> **▶ How you run it**
> ```bash
> # Meta's weights, MLP head, 70:30 cross-validation, results kept local:
> bash scripts/run_benchmark.sh ots_mlp_ps14_v1 \
>     --ckpt checkpoints/dinov2_vitl14_pretrain.pth --no-push
>
> # Track 1 first (SSL on unlabeled tiles), then score the new weights, then push:
> bash scripts/run_benchmark.sh ssl_mlp_ps14_v1 --ssl --ckpt checkpoints/dinov2_vitl14_pretrain.pth
> ```

Options: `--head`, `--split "TRAIN TEST CV"`, `--patch`, `--seed`, `--ssl`, `--no-push`,
`--push-weights`. The pipeline it chains:

```
prepare_hs_benchmarks.py             # 10a — crop scenes, write tiling.json
   │
   ▼  (only with --ssl)
pretrain_ssl.py                      # Lesson 9 — continue SSL on UNLABELED tiles
   │
   ▼
for each scene:
    infer.py                         # Lessons 7 + 8 — embed, split, train head, score
   │
   ▼
summarize_trial.py                   # 10b — one workbook for the whole run
   │
   ▼  (unless --no-push)
push_results.py                      # 10c — upload to results/<run>/
```

One command, and the machine runs an entire experiment unattended. A scene that fails is
reported at the end but doesn't stop the others. A scene with no answer key (KSC) still gets
its picture panels.

### 10e. The safety net: [tests/](projects/dinov2/tests/)

> 🧠 **Concept — a test.** A tiny program that runs your code on a case where you already know
> the right answer, and shouts if the code disagrees. Change something later, rerun the tests,
> and you instantly learn if you broke it.

```bash
python tests/test_tiling.py       # crop, labels, split, folds (the Salinas 504×210 / 378-162 example)
python tests/test_metrics.py      # the three heads and the fold scoring
python tests/test_pipeline.py     # prepare → infer → workbook, using a tiny stand-in for DINOv2
python tests/test_aws_offline.py  # the upload/download helpers against a FAKE cloud (no network)
```

None need a GPU, the real weights, or internet. What they **can't** prove: that the real
DINOv2 fits in your GPU's memory, and that real S3 permissions work — try those on the EC2 box.

> **🔗 How it connects:** this is the top of the pyramid — every file in the project,
> orchestrated, with each layer doing exactly the small job you learned in the earlier
> lessons.

---

## Where to go next

- **Read along in the code.** Every link above (`file.py`) opens the real file. Pick a
  lesson, open the file beside it, and match the prose to the lines.
- **Run the ladder.** In order of safety: `train_one_image.py` (Lesson 1) →
  `sync_pca_tiles.py` (Lesson 3) → `infer.py` (Lesson 7). Each one builds on the last.
- **Trace one tile.** The single most clarifying exercise: pick one tile and follow it
  from `dataset.__getitem__` → `backbone.patch_features` → `feature_pca` →
  `save_panel`. That path *is* the project.
