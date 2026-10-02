# Eodino — A Beginner's Lesson Plan

> **Who this is for:** you, reading your own project with fresh eyes, treating
> yourself as a beginner. We ignore `import` lines (they just pull in tools) and
> focus on **what each file does, how it's run, and how the files talk to each
> other.**
>
> **How the lessons are ordered:** we start with the simplest file you can run and
> build up. Each lesson is a little more detailed than the last. By Lesson 10 you'll
> be reading the hardest file in the repo (a program that re-launches itself) and it
> will make sense.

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
(DINOv2), and highlight structure like **roads** — without anyone hand-labeling the
images. Here's the whole pipeline:

```
   S3 cloud bucket  (someone else already turned raw hyperspectral
                     images into tidy 3-color "PCA tiles" and parked
                     them in the cloud)
        │
        │   sync_pca_tiles.py  →  copy the tiles down to this machine
        ▼
   local tiles on disk
        │
        ├─────────────► Variant 1: run DINOv2 as-is
        │                   infer.py  →  output pictures + score
        │
        └─────────────► Variant 2: train DINOv2 a bit more first
                            pretrain_ssl.py  →  a new "checkpoint"
                                     │
                                     ▼
                            infer.py (with that checkpoint)  →  pictures + score
```

The two variants let you ask: *"Does giving the model extra practice on our own
images make its road-finding better than the stock model?"*

### Every file at a glance

| File | Run it or import it? | One-line job |
|---|---|---|
| [scripts/train_one_image.py](projects/dinov2/scripts/train_one_image.py) | **run** | Tiny "does the stack even work?" test |
| [scripts/sync_pca_tiles.py](projects/dinov2/scripts/sync_pca_tiles.py) | **run** | Download the image tiles from the cloud |
| [scripts/prepare_hs_benchmarks.py](projects/dinov2/scripts/prepare_hs_benchmarks.py) | **run** | Turn raw science data into tiles + answer keys |
| [scripts/infer.py](projects/dinov2/scripts/infer.py) | **run** | The main event: run the model, make pictures, score them |
| [scripts/pretrain_ssl.py](projects/dinov2/scripts/pretrain_ssl.py) | **run** | Train the model more on our own tiles |
| [scripts/push_results.py](projects/dinov2/scripts/push_results.py) | **run** | Upload results back to the cloud |
| [scripts/summarize_trial.py](projects/dinov2/scripts/summarize_trial.py) | **run** | Gather scores into one spreadsheet |
| [scripts/run_hs_benchmarks.sh](projects/dinov2/scripts/run_hs_benchmarks.sh) | **run** | One command that runs several of the above in order |
| [src/eodino/aws.py](projects/dinov2/src/eodino/aws.py) | import | Talk to cloud storage (download/upload) |
| [src/eodino/pca_dataset.py](projects/dinov2/src/eodino/pca_dataset.py) | import | Find & fetch the tile dataset |
| [src/eodino/dataset.py](projects/dinov2/src/eodino/dataset.py) | import | Hand tiles to the model one at a time |
| [src/eodino/backbone.py](projects/dinov2/src/eodino/backbone.py) | import | Load the DINOv2 model, get features out |
| [src/eodino/feature_pca.py](projects/dinov2/src/eodino/feature_pca.py) | import | Turn features into road masks & pictures |
| [src/eodino/metrics.py](projects/dinov2/src/eodino/metrics.py) | import | Score the output against answer keys |
| [src/eodino/ssl_dataset.py](projects/dinov2/src/eodino/ssl_dataset.py) | import | Feed our tiles into the training code |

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
> conda run -n dinov2 python scripts/train_one_image.py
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
    "aws", "pca_dataset", "dataset",
    "backbone", "feature_pca", "ssl_dataset",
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
   dataset.py      ← hands tiles to the model (asks pca_dataset to sync first)

   backbone.py     ─┐
   feature_pca.py   ├─ three independent toolboxes (don't depend on each other)
   metrics.py      ─┘

   ssl_dataset.py  ← a special bridge, used only during training (Lesson 9)
```

**Why this matters for a beginner:** when you read a file and see it `import`s another
`eodino` module, you now know you're looking "down" the stack at a lower-level tool.
We'll climb this map from the bottom (`aws`) upward.

> **🔗 How it connects:** Every script in Lesson 7, 9, and 10 starts by importing some
> of these modules. This file is the directory of the whole toolbox.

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
- `upload_dir(...)` — the reverse: push a whole local folder up (used in Lesson 10).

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
> conda run -n dinov2 python scripts/sync_pca_tiles.py            # fetch everything
> conda run -n dinov2 python scripts/sync_pca_tiles.py --list     # just list, don't download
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

def __getitem__(self, i):   # give me tile #i, ready for the model
    arr = load_tile(path)       # read the image file → (H, W, 3) numbers
    tensor = self.transform(arr)  # resize + normalize into model-ready form
    return tensor, {"path": ..., "name": ...}
```

So asking the dataset for item `i` gives you back a model-ready `tensor` *and* a little
dictionary of info (where it came from, its name). Later code uses that name to label
the output pictures.

### The supporting cast in the same file

- **`load_tile(path)`** — reads one tile no matter what file format it's in (`.npy`,
  `.png`, `.tif`, …) and always returns the same thing: a grid of height × width × 3
  color values. One shared reader means every part of the project reads images
  identically.
- **`find_tiles(root)`** — lists every tile file in a folder.
- **`default_transform(image_size=518)`** — the standard prep: resize to a square,
  scale colors to a 0–1 range, and "normalize" using the specific numbers DINOv2
  expects. Note the check: `image_size` **must divide by 14**. (That rule from
  Lesson 1 again — DINOv2 chops images into 14-pixel patches, so the size has to fit a
  whole number of patches.)
- **`split(dataset, fraction)`** — deterministically carves off a chunk of the data
  (e.g. 30%), used in Lesson 9 to train on a subset.

**One clever detail:** when you create a `PCATileDataset` and the local folder is
empty, it *automatically* syncs the tiles from the cloud first (calling the Lesson 3
tools). So you often don't even need to run `sync_pca_tiles.py` separately — the
dataset does it on demand.

> **🔗 How it connects:** `dataset.py` sits on top of `pca_dataset`/`aws` (to fetch
> tiles) and is itself used by `infer.py` (Lesson 7), which loops over it to feed the
> model.

---

## Lesson 5 — The brain: `backbone.py`

**File:** [src/eodino/backbone.py](projects/dinov2/src/eodino/backbone.py)

The "backbone" is the DINOv2 vision model itself — the thing that looks at an image
and produces meaningful numbers. This module is about **loading** that model and
**getting features out** of it.

### Loading the model two ways

The function `load_backbone(...)` can produce the model in two situations:

1. **Variant 1 — the official model.** With `source="hub"`, it downloads
   Facebook/Meta's official pretrained DINOv2 weights. This is the stock, off-the-shelf
   brain.
2. **Variant 2 — your own trained model.** With a `checkpoint=` path, it loads weights
   *you* produced by training more (Lesson 9).

Either way it ends with `.to(device).eval()`:

> 🧠 **Concept — eval mode and device.** `.eval()` puts the model in "just answer
> questions, don't learn" mode (some layers behave differently while training vs. while
> being used). `.to(device)` moves the model onto the GPU if there's one, else the CPU.
> `device_auto()` at the top of the file picks automatically.

### Getting features out

```python
@torch.no_grad()
def patch_features(model, x):
    feats = model.get_intermediate_layers(x, n=1, reshape=False)[0]
    return feats  # (B, Np, C)
```

This runs the forward pass and returns one feature vector **per image patch**. If an
image is cut into a 37×37 grid of patches, you get 37×37 = 1369 feature vectors, each a
list of numbers describing that little patch. Those per-patch features are what the
*next* lesson turns into road maps.

`@torch.no_grad()` is a note to PyTorch: "we're not training here, so don't waste memory
tracking how to learn." `grid_shape(...)` is a tiny helper that computes that patch grid
size (e.g. 518÷14 = 37).

### The "glue" helpers (don't panic)

The file also has helpers with scary names: `_extract_backbone`,
`_flatten_block_chunks`, `_interp_pos_embed`, `_interp_patch_embed`. You do **not** need
to understand their internals as a beginner. Here's all they do, in one sentence each:

- `_extract_backbone` — a saved checkpoint is a big bag of named numbers; this pulls out
  just the backbone's numbers (and prefers the "teacher" copy, which is more stable).
- `_flatten_block_chunks` — renames some numbers so a model trained one way can be loaded
  into a model built a slightly different way.
- `_interp_pos_embed` / `_interp_patch_embed` — gently resize some numbers when the
  training image size differed from the inference image size.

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
look at** — a road mask and a colored overlay. This is the project's actual output.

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
  deliverable for each tile.

> **🔗 How it connects:** Everything here is called by `infer.py` (Lesson 7), once per
> tile. It uses the per-patch features from `backbone.patch_features` (Lesson 5) as its
> raw input.

---

## Lesson 7 — Putting it all together: `infer.py`

**File:** [scripts/infer.py](projects/dinov2/scripts/infer.py)

This is the payoff. `infer.py` is the main program, and it wires together everything
from Lessons 3–6. If you understand this file, you understand the project.

> **▶ How you run it**
> ```bash
> # Variant 1 — stock model:
> conda run -n dinov2 python scripts/infer.py \
>     --data data/pca_tiles --model dinov2_vitl14 --source hub \
>     --out outputs/offtheshelf
>
> # Variant 2 — your trained checkpoint:
> conda run -n dinov2 python scripts/infer.py \
>     --data data/pca_tiles --source local \
>     --checkpoint checkpoints/ssl_vitl14/last.pth \
>     --out outputs/ssl
> ```

### Reading `main()` as a recipe

Find `main()` near the bottom and read it as a sequence of steps — each step is a tool
from an earlier lesson:

1. **Check the flags make sense** (e.g. image size must divide by patch size — the
   "divisible by 14" rule once more).
2. **Build the dataset** — `dataset.PCATileDataset(...)` (Lesson 4). This also
   auto-syncs tiles from the cloud if needed (Lesson 3).
3. **Load the model** — `backbone.load_backbone(...)` (Lesson 5), stock or from a
   checkpoint depending on `--source`.
4. **(Optional) set up scoring** — if you passed `--labels`, it loads the answer keys
   and creates a `MetricsAccumulator` (Lesson 8).
5. **The main loop** — for each tile:
   ```
   get tile from dataset                 (Lesson 4)
   → patch_features through the model     (Lesson 5)
   → foreground_patch_mask                (Lesson 6)
   → feature_pca  → to_overlay            (Lesson 6)
   → road_mask or cluster_colormap        (Lesson 6)
   → save_panel  (write the PNG)          (Lesson 6)
   → if scoring: add this tile's result to the accumulator (Lesson 8)
   ```
6. **Finish** — if scoring, print the final numbers and save a report
   (`metrics.save_report`, Lesson 8).

That's it. `infer.py` itself is mostly `argparse` setup and this loop — all the real
work lives in the toolbox modules. **This is the reward for organizing code into
modules:** the top-level script reads like a plain-English recipe.

> **🔗 How it connects:** This is the hub. It imports and uses `aws`, `backbone`,
> `dataset`, `feature_pca`, and `metrics` — five of the eight modules. It's called by a
> human directly, and also by the bash orchestrator in Lesson 10.

---

## Lesson 8 — Grading the output: `metrics.py`

**File:** [src/eodino/metrics.py](projects/dinov2/src/eodino/metrics.py)

Pretty pictures are nice, but *how good* is the model? When you have answer keys
(ground-truth labels), this module produces hard numbers. This is the most
"algorithmic" module, so we go a bit deeper.

### The core challenge it solves

KMeans (Lesson 6) sorts patches into groups but **doesn't know what the groups mean** —
"group 0" in one tile might be roads, but "group 0" in the next tile might be water. The
group numbers are arbitrary. So before you can compare to an answer key, you must figure
out *which cluster corresponds to which real class*. That matching is the clever part.

### A stateful accumulator class

> 🧠 **Concept — a class with state.** Unlike the plain functions we've seen, a *class*
> can **remember things between calls**. You create one `MetricsAccumulator`, then feed
> it tiles one by one; it keeps a running tally inside itself. At the end you ask it for
> the summary. (Compare: a tally counter you click once per person entering a room.)

The flow:
- `acc = MetricsAccumulator(class_ids)` — create the tally, told which classes exist.
- `acc.add_classification(pred, gt, valid)` — for one tile: compare the model's clusters
  to the answer key and update the running confusion matrix.
- `acc.add_reconstruction(...)` — also tracks a secondary "how well do the PCA colors
  reconstruct the input" error (MSE).
- `acc.summary()` — at the end, compute overall accuracy, per-class accuracy, etc.

### The two pieces of real math

- **Confusion matrix** — a grid: rows are the true class, columns are what the model
  guessed. The diagonal is "got it right." Everything is accumulated across all tiles.
- **Hungarian matching** (`linear_sum_assignment`) — this is the algorithm that solves
  the "which cluster = which class?" problem. It finds the cluster→class pairing that
  makes the model look as good as possible.

> ⚠️ **Honesty note (straight from the file's own comment):** because the matching picks
> the *best possible* labeling after peeking at the answer key, the accuracy it reports
> is an **upper bound** — a "best case," not a score you'd get in real deployment. The
> code is upfront about this, which is good science.

Finally, `save_report(summary, out_dir)` writes two files: `metrics.json` (the raw
numbers) and `metrics.png` (a nice figure with the headline accuracy, the confusion
matrix as a heatmap, and a per-class bar chart).

> **🔗 How it connects:** Used only by `infer.py` (Lesson 7), and only when you pass
> `--labels`. Its `metrics.json` output is later gathered by `summarize_trial.py`
> (Lesson 10).

---

## Lesson 9 — Training your own model: `pretrain_ssl.py` + `ssl_dataset.py`

This is the hardest pair of files in the repo. We've saved it for now because it uses
every concept so far plus two new, advanced ones. Take it slowly.

**Goal:** take the stock DINOv2 model and give it *extra practice* on our own tiles
(this is "continued pretraining"), producing a new checkpoint that `infer.py` can then
use as Variant 2.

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
> conda run -n dinov2 python scripts/pretrain_ssl.py \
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
1. `make_subset(...)` — pick a fraction of the tiles (e.g. 30%) and link them into
   `data/ssl_subset`, so training is quicker.
2. `export_official_weights(...)` / `remap_local_weights(...)` — take the stock DINOv2
   weights and reshape them into the "student + teacher" layout the SSL trainer expects
   (SSL uses two copies of the model; the helpers from Lesson 5's cousins resize the
   positional numbers to the training crop size). This is the **warm start** — training
   begins from the good stock model instead of from scratch.
3. Build a `torchrun` command that re-runs this very file with `--_run`, and launch it
   with `subprocess.run(...)`.

**Second pass (the child, under `torchrun`):**
1. `run_training(...)` calls `ssl_dataset.register("EODinoTiles")` (9a) to wire in our
   tiles.
2. Hands off to upstream's `dinov2.train.train.main(...)` — Meta's real training loop.
   That loop is the four-beat rhythm from Lesson 1 (zero_grad → forward → loss →
   backward → step), just vastly bigger and spread across the GPU.

When it finishes, you have a checkpoint in `outputs/ssl_vitl14/`. Feed that to
`infer.py --checkpoint ...` and you've completed Variant 2.

> **🔗 How it connects:** uses `dataset.find_tiles` (Lesson 4) and `ssl_dataset`
> (9a); produces the checkpoint that `backbone.load_backbone` (Lesson 5) loads inside
> `infer.py` (Lesson 7).

---

## Lesson 10 — Automating a whole experiment: the benchmark scripts

The final lesson is about **tying individual programs together into one unattended
run.** Four files cooperate, coordinated by a shell script.

### 10a. Make the test data: [scripts/prepare_hs_benchmarks.py](projects/dinov2/scripts/prepare_hs_benchmarks.py)

Standalone, no `eodino` imports. It takes raw scientific hyperspectral data files
(`.mat` files — think "images with hundreds of color channels instead of 3") and turns
each one into the same kind of 3-color PCA tiles the rest of the pipeline expects, plus
matching answer-key crops.

> **▶ How you run it**
> ```bash
> python scripts/prepare_hs_benchmarks.py --raw data/hs_raw --out data/hs_bench
> ```

Key steps per scene: read the data cube → PCA-squash hundreds of channels down to 3
(`cube_to_pca_rgb`) → slice the big image into near-square tiles (`tile_slices`) → save
each tile and its label crop. The label files are named to match the tile names, which
is exactly what `infer.py --labels` looks for.

### 10b. The tiniest script: [scripts/summarize_trial.py](projects/dinov2/scripts/summarize_trial.py)

This is the shortest file in the project — a good one to read in full. It gathers every
`metrics.json` that `infer.py` produced (one per scene) and collapses them into one
`summary.csv` spreadsheet.

> **▶ How you run it**
> ```bash
> python scripts/summarize_trial.py outputs/inf_patchsize14_kmeans2_trial1
> ```

> 🧠 **Concept — `sys.argv`.** Notice this script uses `sys.argv[1]` instead of
> `argparse`. `sys.argv` is the raw list of words you typed; `sys.argv[1]` is the first
> one after the script name. It's the bare-bones way to read a command-line argument —
> fine for a quick one-argument script like this, whereas `argparse` (Lesson 3) is nicer
> when you have many options.

### 10c. Upload the results: [scripts/push_results.py](projects/dinov2/scripts/push_results.py)

The training/inference usually runs on a rented cloud machine whose disk gets wiped when
you shut it down. This script pushes your `outputs/` folder back up to permanent cloud
storage so your work survives. It's a thin runnable wrapper around `aws.upload_dir`
(Lesson 3) — the mirror image of `sync_pca_tiles.py`.

> **▶ How you run it**
> ```bash
> conda run -n dinov2 python scripts/push_results.py --local outputs/offtheshelf
> ```

### 10d. The conductor: [scripts/run_hs_benchmarks.sh](projects/dinov2/scripts/run_hs_benchmarks.sh)

This is a **bash script**, not Python — but the idea is simple:

> 🧠 **Concept — a shell script.** It's just a list of terminal commands run in order,
> plus a little logic (loops, `if`s). It automates "do this, then this, then this" so
> you don't babysit the keyboard.

> **▶ How you run it**
> ```bash
> bash scripts/run_hs_benchmarks.sh inf_patchsize14_kmeans2_trial1 14 2
> ```

Read it top to bottom and you'll see it chain the whole pipeline:

```
prepare_hs_benchmarks.py       # 10a — build tiles + answer keys
   │
   ▼
for each scene:
    infer.py (with --labels)   # Lesson 7 + 8 — run model, make panels, score
   │
   ▼
summarize_trial.py             # 10b — gather all scores into summary.csv
   │
   ▼
push_results.py                # 10c — upload everything to the cloud
```

One command, and the machine does an entire experiment unattended. **This is the top of
the pyramid** — every file in the project, orchestrated, with each layer doing exactly
the small job you learned in the earlier lessons.

> **🔗 How it connects:** this one file touches almost the whole repo. It's the clearest
> demonstration of why the code was split up the way it was: small, single-purpose
> pieces snap together into a big automated workflow.

---

## Where to go next

- **Read along in the code.** Every link above (`file.py`) opens the real file. Pick a
  lesson, open the file beside it, and match the prose to the lines.
- **Run the ladder.** In order of safety: `train_one_image.py` (Lesson 1) →
  `sync_pca_tiles.py` (Lesson 3) → `infer.py` (Lesson 7). Each one builds on the last.
- **Trace one tile.** The single most clarifying exercise: pick one tile and follow it
  from `dataset.__getitem__` → `backbone.patch_features` → `feature_pca` →
  `save_panel`. That path *is* the project.
